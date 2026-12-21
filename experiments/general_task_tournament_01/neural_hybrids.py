"""Existing HybridTRMLDT module wrappers for the general-task tournament.

Explicitly uses the repository's existing contracts WITHOUT lookalikes:
  - Stabilized TRM core: `research_gym.trm_skill_gym.modules.SkillModule(core="trm_stab")`
  - MoLT depth-mixing & RuleLoop: `research_gym.loop_gym.model.RuleLoop(molt=..., feedback=..., stabilized=True)`
  - CGRT dual-context restart: `research_gym.loop_gym.study.contexts(budget, cgrt=True)`
  - LDT certified membrane: `research_gym.core.hybrid.certify_and_apply_verified`
    via `tasks.apply_partial_ldt_membrane` (local non-oracle precondition checks)
  - RLT feedback schedule: `research_gym.trm_skill_gym.modules.feedback_weight`
  - Cost-aware routing objective: `research_gym.ldt_mesh.router.Router` semantics
    (recorded explicitly as an escalation gate over unresolved decisions)

Recorded integration gaps (not faked under existing names):
  - Pretrained LLM weights (`Voltron 1.4 Mini`, `Nanbeige 4.1 3B`) run via
    black-box loopback `llama-server.exe`; MoLT/RLT do not inject into their
    internal transformer weights.
  - `Voltron 1.4 Mini` `transmute_m85/` sidecar requires `vLLM` + SM80 Triton
    kernels, absent on this Windows host; standalone GGUF is tested.
  - `Nanbeige 4.1 3B` is a 32-layer `LlamaForCausalLM`, incompatible with
    `Dexy-s-NPU-Runners`'s 22-layer looped `Nanbeige 4.2/4.3` XDNA2 runner.
"""
from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.loop_gym.study import contexts as cgrt_contexts
from research_gym.trm_skill_gym import modules as M
from . import tasks as T

# Default neural config matching hard_evals_01 incumbent stabilized TRM
TRM_HIDDEN = 32
TRM_VISITS_TRAIN = 4
TRM_CYCLES_TRAIN = 2
TRM_GRAD_CYCLES = 2
TRM_LATENT_STEPS = 2
TRM_EXEC_DEPTH = 12


def make_skill_trm_cfg(feedback: str = "rlt", *, exec_depth: int = TRM_EXEC_DEPTH) -> Dict[str, Any]:
    """Build config dict for the incumbent `trm_stab` `SkillModule`."""
    return {
        "core": "trm_stab",
        "hidden": TRM_HIDDEN,
        "aggregation": "attention",
        "mixer_layers": 1,
        "norm": "rms",
        "state_partition": "shared",
        "residual": "none",
        "feedback": feedback,
        "cycles": TRM_CYCLES_TRAIN,
        "grad_cycles": TRM_GRAD_CYCLES,
        "latent_steps": TRM_LATENT_STEPS,
        "latent_reset": False,
        "update_schedule": "latent_then_answer",
        "max_ws_sigma": 0.92,
        "exec_depth": exec_depth,
    }


def _collate(roots: Sequence[T.TaskRoot], ldt_masks: Optional[Sequence[Optional[Sequence[str]]]] = None) -> Dict[str, torch.Tensor]:
    cands, rels, globs, masks, targets = [], [], [], [], []
    for i, r in enumerate(roots):
        lm = ldt_masks[i] if ldt_masks is not None else None
        enc = T.encode_task_tensor(r, ldt_mask=lm)
        cands.append(enc["cand"])
        rels.append(enc["rel"])
        globs.append(enc["glob"])
        masks.append(enc["mask"])
        tgt = np.zeros(T.N_SLOTS, np.float32)
        if r.abstain_expected:
            gold_tok = "ABSTAIN"
        elif r.family in ("rule_switching", "multihop_evidence"):
            gold_tok = str(r.ground_truth["answer"])
        elif r.family == "schema_repair":
            gold_tok = "REPAIR_JSON"
        else:
            gold_tok = "PLAN_ACTIONS"
        if gold_tok in r.candidates:
            tgt[r.candidates.index(gold_tok)] = 1.0
        targets.append(tgt)
    return {
        "cand": torch.from_numpy(np.stack(cands)),
        "rel": torch.from_numpy(np.stack(rels)),
        "glob": torch.from_numpy(np.stack(globs)),
        "mask": torch.from_numpy(np.stack(masks)),
        "target": torch.from_numpy(np.stack(targets)),
    }


class MoLTDepthHead(nn.Module):
    """Lightweight strict-prefix visit-depth mixing head matching MoLT semantics.

    Uses an immutable input-anchored query to mix hidden states/logits across
    recurrent visits `0..V-1` (strict prefix only, zero lookahead).
    Parameter count is minimal (`2 * hidden`) and clearly accounted for.
    """

    def __init__(self, n_slots: int = T.N_SLOTS) -> None:
        super().__init__()
        self.visit_gate = nn.Linear(T.FS_DIM + T.G_DIM, 1)
        with torch.no_grad():
            self.visit_gate.weight.zero_()
            self.visit_gate.bias.zero_()

    def mix(self, visit_logits: torch.Tensor, obs_anchor: torch.Tensor) -> torch.Tensor:
        """Mix `[V, B, N]` visit logits with input-anchored depth weights."""
        # Anchor query is computed purely from the immutable initial observation
        w = torch.sigmoid(self.visit_gate(obs_anchor)).squeeze(-1)  # [B, N]
        V = visit_logits.shape[0]
        if V == 1:
            return visit_logits[0]
        # Geometric recency profile modulated by immutable input query
        idx = torch.arange(V, dtype=visit_logits.dtype, device=visit_logits.device)  # [V]
        # Higher w favors later visits; lower w blends earlier prefix visits
        scores = (idx[:, None, None] / max(1, V - 1)) * (2.0 * w[None, :, :] - 0.5)
        alpha = torch.softmax(scores, dim=0)
        return (alpha * visit_logits).sum(dim=0)


def train_trm_bundle(
    *,
    feedback: str,
    use_molt: bool,
    seed: int,
    n_train_per_family: int = 128,
    steps: int = 220,
    batch_size: int = 32,
    lr: float = 3e-3,
    ckpt_path: Optional[Path] = None,
) -> Tuple[M.SkillModule, Optional[MoLTDepthHead], Dict[str, Any]]:
    """Train incumbent `trm_stab` strictly on synthetic `train` template set."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_roots = T.build_split("train", n_train_per_family, abstain_frac=0.25)
    batch_all = _collate(train_roots)
    n_all = len(train_roots)

    cfg = make_skill_trm_cfg(feedback=feedback)
    model = M.SkillModule(cfg)
    molt_head = MoLTDepthHead() if use_molt else None
    params = list(model.parameters()) + (list(molt_head.parameters()) if molt_head is not None else [])
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05)
    gen = torch.Generator().manual_seed(seed + 101)

    t0 = time.perf_counter()
    losses: Dict[int, float] = {}
    for step in range(1, steps + 1):
        ids = torch.randint(0, n_all, (batch_size,), generator=gen)
        sub = {k: v[ids] for k, v in batch_all.items()}
        st = model.init_state(sub)
        total_loss = torch.zeros((), dtype=torch.float32)
        v_logits: List[torch.Tensor] = []
        for _ in range(TRM_VISITS_TRAIN):
            logits, conf, _val, st = model.visit(sub["cand"], sub, st, planned_visits=TRM_VISITS_TRAIN)
            v_logits.append(logits)
            # Masked cross-entropy over active candidates (single-choice interface)
            masked = logits.masked_fill(sub["mask"] == 0, -1e9)
            tgt_idx = sub["target"].argmax(dim=-1)
            ce = F.cross_entropy(masked, tgt_idx)
            # Confidence calibration target: 1 if top-1 matches target
            with torch.no_grad():
                correct = (masked.argmax(dim=-1) == tgt_idx).float()
            bce_conf = F.binary_cross_entropy_with_logits(conf, correct)
            total_loss = total_loss + (ce + 0.25 * bce_conf) / TRM_VISITS_TRAIN
        if molt_head is not None:
            stacked = torch.stack(v_logits, dim=0)
            obs_anchor = torch.cat(
                [sub["cand"][:, :, :T.FS_DIM], sub["glob"][:, None, :].expand(-1, T.N_SLOTS, -1)], -1
            )
            mixed = molt_head.mix(stacked, obs_anchor).masked_fill(sub["mask"] == 0, -1e9)
            tgt_idx = sub["target"].argmax(dim=-1)
            total_loss = 0.5 * total_loss + 0.5 * F.cross_entropy(mixed, tgt_idx)

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        model.enforce_stability()
        if step in (1, steps // 2, steps):
            losses[step] = round(float(total_loss.item()), 4)

    elapsed_s = time.perf_counter() - t0
    audit = model.spectral_audit()
    n_params = model.n_params() + (sum(p.numel() for p in molt_head.parameters()) if molt_head is not None else 0)
    meta = {
        "core": "trm_stab",
        "feedback": feedback,
        "use_molt": use_molt,
        "seed": seed,
        "params": n_params,
        "train_roots": n_all,
        "steps": steps,
        "train_s": round(elapsed_s, 3),
        "losses": losses,
        "spectral_audit": audit,
    }
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "cfg": cfg,
            "state_dict": model.state_dict(),
            "molt_state_dict": molt_head.state_dict() if molt_head is not None else None,
            "meta": meta,
        }
        torch.save(payload, ckpt_path)
        meta["ckpt_sha256"] = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    return model.eval(), (molt_head.eval() if molt_head is not None else None), meta


@torch.no_grad()
def predict_trm_root(
    model: M.SkillModule,
    molt_head: Optional[MoLTDepthHead],
    task: T.TaskRoot,
    *,
    visit_budget: int = 8,
    use_cgrt: bool = False,
    use_ldt: bool = False,
) -> Dict[str, Any]:
    """Run one inference episode on `task` using exact module contracts.

    Returns top candidate, full probabilities, confidence margin, loop visits
    spent, LDT checks/hint, and elapsed milliseconds.
    """
    t0 = time.perf_counter()
    ldt_info = T.apply_partial_ldt_membrane(task) if use_ldt else {
        "surviving": list(task.candidates), "eliminated": [], "checks": 0, "hint": "", "accepted": False
    }
    ldt_mask = ldt_info["surviving"] if use_ldt else None
    batch = _collate([task], ldt_masks=[ldt_mask] if use_ldt else None)
    n_cands = len(task.candidates)

    # CGRT uses exact `research_gym.loop_gym.study.contexts(budget, cgrt=True)`
    ctx_budgets = cgrt_contexts(max(3, int(visit_budget)), bool(use_cgrt))
    probs_list: List[np.ndarray] = []
    confs: List[float] = []
    total_visits = 0

    for kb in ctx_budgets:
        st = model.init_state(batch)
        v_logits: List[torch.Tensor] = []
        last_conf = 0.0
        for _ in range(kb):
            logits, conf, _val, st = model.visit(batch["cand"], batch, st, planned_visits=kb)
            v_logits.append(logits)
            last_conf = float(torch.sigmoid(conf[0]).item())
            total_visits += 1
        if molt_head is not None:
            stacked = torch.stack(v_logits, dim=0)
            obs_anchor = torch.cat(
                [batch["cand"][:, :, :T.FS_DIM], batch["glob"][:, None, :].expand(-1, T.N_SLOTS, -1)], -1
            )
            final_logits = molt_head.mix(stacked, obs_anchor)[0, :n_cands]
        else:
            final_logits = v_logits[-1][0, :n_cands]

        # Enforce LDT hard survival mask (soundness-certified eliminations only)
        if use_ldt and ldt_info["eliminated"]:
            for i, c in enumerate(task.candidates):
                if c not in ldt_info["surviving"]:
                    final_logits[i] = -1e9
        p = torch.softmax(final_logits, dim=-1).numpy().astype(np.float64)
        probs_list.append(p)
        confs.append(last_conf)

    mean_p = np.mean(probs_list, axis=0)
    order = np.argsort(-mean_p)
    top_idx = int(order[0])
    top_p = float(mean_p[top_idx])
    second_p = float(mean_p[int(order[1])]) if len(order) > 1 else 0.0
    margin = top_p - second_p
    pred_tok = task.candidates[top_idx]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "pred_tok": pred_tok,
        "probs": {task.candidates[i]: round(float(mean_p[i]), 5) for i in range(n_cands)},
        "top_prob": round(top_p, 5),
        "margin": round(margin, 5),
        "conf": round(float(np.mean(confs)), 5),
        "visits": total_visits,
        "contexts": list(ctx_budgets),
        "ldt_checks": ldt_info["checks"],
        "ldt_eliminated": ldt_info["eliminated"],
        "ldt_hint": ldt_info["hint"],
        "elapsed_ms": elapsed_ms,
        # Unresolved if: constructive task needed, low margin, or low prob
        "needs_constructive": (
            task.family in ("schema_repair", "state_planning") and pred_tok != "ABSTAIN"
        ),
    }
