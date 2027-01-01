"""Compact Rectified Looped Transformer (RLT) Defect Coordinator & Trainer for C17.

Coordinates small Lean 4 proof specialists (`flat-100k`, `loop-100k`, `flat-1m`)
behind the non-oracle `LDTGoalMembrane` using a tiny shared-weight recurrent
transformer controller (`DefectRLTController`, ~18K params, K in {1, 4} visits):
  - Inputs (STRICTLY public, zero oracle):
      * 15-dim `GoalSignature` features from `goals_before[0]`
      * 14-dim one-hot last `TypedDefect` code
      * 4-dim previous action/specialist state (depth/budget progress, stalled flag,
        model_entropy_proxy, had_syntax_error)
  - Shared-weight recurrent transition (applied K times with optional LDT clamp):
      h_{t+1} = LayerNorm(h_t + F_theta(h_t, ctx_tokens))   for t = 1..K
  - Heads:
      * tactic_class logits (8 classes: decide, omega, grind, simp, rfl, constructor, intros, split)
      * specialist logits (3 specialists: flat_100k, loop_100k, flat_1m)
      * abstain_logit (binary: continue search vs ABSTAIN on unprovable/missing-premise traps)

Note: ZERO eval leakage. Training uses ONLY `soak03-real-tlm` TRAIN rows (real
verified Lean 4 InfoTree `(goal, tactic)` steps from disjoint train repos) plus
synthetically constructed unprovable-goal feature perturbations (disjoint from
`ABSTAIN_TRAP_ROOTS`!) so the RLT controller and Coordinator/Trainer never see
any eval theorem statement, file, or trap.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ldt_membrane import (
    DEFECT_CODES,
    DEFECT_TO_IDX,
    extract_goal_signature,
)

TACTIC_CLASSES: Tuple[str, ...] = (
    "decide",
    "omega",
    "grind",
    "simp",
    "rfl",
    "constructor",
    "intros",
    "split",
)
TAC_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(TACTIC_CLASSES)}
SPECIALISTS: Tuple[str, ...] = ("flat_100k", "loop_100k", "flat_1m")

GOAL_DIM = 15
DEFECT_DIM = len(DEFECT_CODES)
STATE_DIM = 4
IN_DIM = GOAL_DIM + DEFECT_DIM + STATE_DIM  # 33


@dataclass
class RLTConfig:
    d_model: int = 48
    n_heads: int = 4
    d_ff: int = 96
    k_visits: int = 4
    dropout: float = 0.0
    use_visit_embed: bool = True
    use_ldt_clamp: bool = True


class SharedRecurrentBlock(nn.Module):
    """Single shared-weight transformer-like refinement block revisited K times."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        # Identity-centered contractive residual dial (inspired by LCGRT-v3B stability)
        self.step_scale = nn.Parameter(torch.tensor(0.5))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        s = torch.tanh(self.step_scale)
        q = self.ln1(h)
        a_out, _ = self.attn(q, q, q, need_weights=False)
        h = h + s * a_out
        h = h + s * self.ff(self.ln2(h))
        return h


class DefectRLTController(nn.Module):
    """Compact Rectified Looped Transformer (RLT) coordinating specialists + LDT."""

    def __init__(self, cfg: RLTConfig):
        super().__init__()
        self.cfg = cfg
        # Factor the public vector into 3 typed tokens (goal, defect, budget/history)
        # so self-attention explicitly routes across state components across K visits.
        self.goal_proj = nn.Linear(GOAL_DIM, cfg.d_model)
        self.defect_proj = nn.Linear(DEFECT_DIM, cfg.d_model)
        self.state_proj = nn.Linear(STATE_DIM, cfg.d_model)
        self.token_type = nn.Embedding(3, cfg.d_model)
        self.visit_embed = nn.Embedding(16, cfg.d_model) if cfg.use_visit_embed else None
        self.block = SharedRecurrentBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
        self.ln_out = nn.LayerNorm(cfg.d_model)
        self.tactic_head = nn.Linear(cfg.d_model, len(TACTIC_CLASSES))
        self.spec_head = nn.Linear(cfg.d_model, len(SPECIALISTS))
        self.abstain_head = nn.Linear(cfg.d_model, 1)

    def encode_tokens(
        self, goal_x: torch.Tensor, defect_x: torch.Tensor, state_x: torch.Tensor
    ) -> torch.Tensor:
        tok_ids = torch.arange(3, device=goal_x.device)
        te = self.token_type(tok_ids).unsqueeze(0)  # [1, 3, d]
        t0 = self.goal_proj(goal_x)
        t1 = self.defect_proj(defect_x)
        t2 = self.state_proj(state_x)
        return torch.stack([t0, t1, t2], dim=1) + te  # [B, 3, d]

    def forward(
        self,
        goal_x: torch.Tensor,
        defect_x: torch.Tensor,
        state_x: torch.Tensor,
        *,
        k_override: int | None = None,
    ) -> Dict[str, torch.Tensor]:
        K = self.cfg.k_visits if k_override is None else k_override
        h = self.encode_tokens(goal_x, defect_x, state_x)
        for t in range(K):
            if self.visit_embed is not None:
                ve = self.visit_embed(torch.tensor(min(t, 15), device=h.device))
                h = h + 0.1 * ve
            h = self.block(h)
            if self.cfg.use_ldt_clamp:
                # Contractive radial norm clamp (LDT inter-pass bounded state projection)
                nrm = h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                h = h * torch.clamp(math.sqrt(self.cfg.d_model) * 1.25 / nrm, max=1.0)
        z = self.ln_out(h.mean(dim=1))
        return {
            "tactic_logits": self.tactic_head(z),
            "spec_logits": self.spec_head(z),
            "abstain_logit": self.abstain_head(z).squeeze(-1),
            "hidden_norm": h.norm(dim=-1).mean(),
        }


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def _canonical_tactic_class(tac: str) -> int | None:
    head = tac.strip().split()[0] if tac.strip() else ""
    if head in ("intro", "intros"):
        return TAC_TO_IDX["intros"]
    if head in TAC_TO_IDX:
        return TAC_TO_IDX[head]
    return None


def build_train_samples_from_real_tlm(
    train_rows: Sequence[Dict[str, Any]],
    *,
    seed: int = 17,
    max_samples: int = 8000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly train-split supervised tuples for `DefectRLTController`.

    Never touches any eval theorem, MathCan, TwinGoldFqt, or ABSTAIN_TRAP_ROOTS.
    Returns `(goal_x, defect_x, state_x, tac_y, spec_y, abs_y)`.
    """
    rng = random.Random(seed)
    goal_list, def_list, st_list, ty_list, sy_list, ay_list = [], [], [], [], [], []
    # Map tactic class to preferred specialist role (empirical PR #516 strengths):
    #   flat_100k (0): breadth / omega / grind / general unseen
    #   loop_100k (1): multi-step simp -> decide / Bool / structural chains
    #   flat_1m   (2): rfl / constructor / split / exact fluency
    class_to_spec = {
        TAC_TO_IDX["decide"]: 0,
        TAC_TO_IDX["omega"]: 0,
        TAC_TO_IDX["grind"]: 0,
        TAC_TO_IDX["simp"]: 1,
        TAC_TO_IDX["rfl"]: 2,
        TAC_TO_IDX["constructor"]: 2,
        TAC_TO_IDX["intros"]: 2,
        TAC_TO_IDX["split"]: 1,
    }
    pool = list(train_rows)
    rng.shuffle(pool)
    for r in pool:
        if len(goal_list) >= max_samples:
            break
        gb = r.get("goals_before") or []
        if not gb:
            continue
        cls = _canonical_tactic_class(r.get("tactic", ""))
        if cls is None:
            continue
        sig = extract_goal_signature(gb[0])
        gvec = sig.to_feature_vec()

        # 1. Clean initial state (NO_ERROR, budget=0.0)
        dvec = [0.0] * DEFECT_DIM
        dvec[DEFECT_TO_IDX["NO_ERROR"]] = 1.0
        svec = [0.0, 0.0, 0.3, 0.0]
        goal_list.append(gvec)
        def_list.append(dvec)
        st_list.append(svec)
        ty_list.append(cls)
        sy_list.append(class_to_spec[cls])
        ay_list.append(0.0)

        # 2. Simulated prior-defect recovery sample (public defect != target class)
        if rng.random() < 0.45 and len(goal_list) < max_samples:
            wrong_def = rng.choice(["DECIDE_FAILED", "OMEGA_FAILED", "SIMP_NO_PROGRESS", "GRIND_FAILED", "UNSOLVED_GOALS"])
            # Avoid contradicting the true label
            if (wrong_def == "DECIDE_FAILED" and cls == TAC_TO_IDX["decide"]) or (
                wrong_def == "OMEGA_FAILED" and cls == TAC_TO_IDX["omega"]
            ) or (wrong_def == "SIMP_NO_PROGRESS" and cls == TAC_TO_IDX["simp"]) or (
                wrong_def == "GRIND_FAILED" and cls == TAC_TO_IDX["grind"]
            ):
                continue
            dvec2 = [0.0] * DEFECT_DIM
            dvec2[DEFECT_TO_IDX[wrong_def]] = 1.0
            svec2 = [rng.uniform(0.15, 0.65), rng.choice([0.0, 1.0]), rng.uniform(0.2, 0.8), 0.0]
            goal_list.append(gvec)
            def_list.append(dvec2)
            st_list.append(svec2)
            ty_list.append(cls)
            sy_list.append(1 if wrong_def == "UNSOLVED_GOALS" else class_to_spec[cls])
            ay_list.append(0.0)

        # 3. Synthetic stall/unprovable-budget-exhaustion feature sample -> ABSTAIN=1
        # (Pure abstract defect/budget feature training; zero overlap with Lean trap statements!)
        if rng.random() < 0.20 and len(goal_list) < max_samples:
            dvec3 = [0.0] * DEFECT_DIM
            hard_d = rng.choice(["DECIDE_FAILED", "OMEGA_FAILED", "GRIND_FAILED", "TIMEOUT", "MISSING_DEPENDENCY"])
            dvec3[DEFECT_TO_IDX[hard_d]] = 1.0
            # Late budget + stalled + high uncertainty -> abstain
            svec3 = [rng.uniform(0.80, 1.00), 1.0, rng.uniform(0.75, 1.00), rng.choice([0.0, 1.0])]
            goal_list.append(gvec)
            def_list.append(dvec3)
            st_list.append(svec3)
            ty_list.append(cls)
            sy_list.append(0)
            ay_list.append(1.0)

    return (
        np.array(goal_list, dtype=np.float32),
        np.array(def_list, dtype=np.float32),
        np.array(st_list, dtype=np.float32),
        np.array(ty_list, dtype=np.int64),
        np.array(sy_list, dtype=np.int64),
        np.array(ay_list, dtype=np.float32),
    )


def train_rlt_controller(
    arrays: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    *,
    cfg: RLTConfig,
    epochs: int = 35,
    batch_size: int = 128,
    lr: float = 3e-3,
    seed: int = 17,
    shuffle_labels_sham: bool = False,
) -> Tuple[DefectRLTController, Dict[str, Any]]:
    """Train `DefectRLTController` strictly on CPU from train-only arrays."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gx, dx, sx, ty, sy, ay = arrays
    n = len(gx)
    if shuffle_labels_sham:
        perm = np.random.default_rng(seed + 999).permutation(n)
        ty = ty[perm]
        sy = sy[perm]
        ay = ay[perm]

    # Split 90/10 internal train/val strictly within train arrays
    idx = np.random.default_rng(seed).permutation(n)
    split = int(0.9 * n)
    tr_i, va_i = idx[:split], idx[split:]

    model = DefectRLTController(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    G_tr, D_tr, S_tr = torch.from_numpy(gx[tr_i]), torch.from_numpy(dx[tr_i]), torch.from_numpy(sx[tr_i])
    TY_tr, SY_tr, AY_tr = torch.from_numpy(ty[tr_i]), torch.from_numpy(sy[tr_i]), torch.from_numpy(ay[tr_i])
    G_va, D_va, S_va = torch.from_numpy(gx[va_i]), torch.from_numpy(dx[va_i]), torch.from_numpy(sx[va_i])
    TY_va, SY_va, AY_va = torch.from_numpy(ty[va_i]), torch.from_numpy(sy[va_i]), torch.from_numpy(ay[va_i])

    # Class-balanced tactic cross-entropy prevents majority-class (`omega`) collapse
    counts = np.bincount(ty[tr_i], minlength=len(TACTIC_CLASSES)).astype(np.float32)
    w_tac = np.where(counts > 0, (counts.sum() / (len(TACTIC_CLASSES) * np.maximum(counts, 1.0))), 0.0)
    w_tac = np.clip(w_tac, 0.2, 4.0)
    w_tac_t = torch.from_numpy(w_tac)

    last_loss = 0.0
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(tr_i))
        tot_l = 0.0
        nb = 0
        for start in range(0, len(tr_i), batch_size):
            b = order[start : start + batch_size]
            out = model(G_tr[b], D_tr[b], S_tr[b])
            non_abs = AY_tr[b] < 0.5
            l_tac = F.cross_entropy(out["tactic_logits"][non_abs], TY_tr[b][non_abs], weight=w_tac_t) if non_abs.any() else torch.tensor(0.0)
            l_spec = F.cross_entropy(out["spec_logits"][non_abs], SY_tr[b][non_abs]) if non_abs.any() else torch.tensor(0.0)
            l_abs = F.binary_cross_entropy_with_logits(out["abstain_logit"], AY_tr[b])
            loss = l_tac + 0.5 * l_spec + 0.8 * l_abs
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_l += float(loss.item())
            nb += 1
        sched.step()
        last_loss = tot_l / max(1, nb)

    model.eval()
    with torch.no_grad():
        vo = model(G_va, D_va, S_va)
        na = AY_va < 0.5
        tac_acc = float((vo["tactic_logits"][na].argmax(-1) == TY_va[na]).float().mean().item()) if na.any() else 0.0
        spec_acc = float((vo["spec_logits"][na].argmax(-1) == SY_va[na]).float().mean().item()) if na.any() else 0.0
        abs_acc = float(((torch.sigmoid(vo["abstain_logit"]) >= 0.5).float() == AY_va).float().mean().item())
        h_norm = float(vo["hidden_norm"].item())

    stats = {
        "n_params": count_params(model),
        "n_train": len(tr_i),
        "n_val": len(va_i),
        "k_visits": cfg.k_visits,
        "use_ldt_clamp": cfg.use_ldt_clamp,
        "shuffle_labels_sham": shuffle_labels_sham,
        "final_train_loss": round(last_loss, 4),
        "val_tactic_acc": round(tac_acc, 4),
        "val_spec_acc": round(spec_acc, 4),
        "val_abstain_acc": round(abs_acc, 4),
        "val_hidden_norm": round(h_norm, 4),
    }
    return model, stats


def predict_controller(
    model: DefectRLTController,
    goal: str,
    last_defect: str = "NO_ERROR",
    *,
    budget_frac: float = 0.0,
    stalled: bool = False,
    uncertainty: float = 0.3,
    had_syntax_err: bool = False,
    k_override: int | None = None,
) -> Dict[str, Any]:
    """Run zero-oracle inference of `DefectRLTController` on public state."""
    sig = extract_goal_signature(goal)
    gvec = torch.tensor([sig.to_feature_vec()], dtype=torch.float32)
    dvec = torch.zeros((1, DEFECT_DIM), dtype=torch.float32)
    dvec[0, DEFECT_TO_IDX.get(last_defect, DEFECT_TO_IDX["OTHER_ERROR"])] = 1.0
    svec = torch.tensor(
        [[float(budget_frac), float(stalled), float(uncertainty), float(had_syntax_err)]],
        dtype=torch.float32,
    )
    with torch.no_grad():
        out = model(gvec, dvec, svec, k_override=k_override)
        tp = F.softmax(out["tactic_logits"][0], dim=-1).tolist()
        sp = F.softmax(out["spec_logits"][0], dim=-1).tolist()
        ap = float(torch.sigmoid(out["abstain_logit"][0]).item())
    ranked_tacs = [TACTIC_CLASSES[i] for i in np.argsort(tp)[::-1]]
    ranked_specs = [SPECIALISTS[i] for i in np.argsort(sp)[::-1]]
    return {
        "ranked_tactics": ranked_tacs,
        "tactic_probs": {TACTIC_CLASSES[i]: round(tp[i], 4) for i in range(len(TACTIC_CLASSES))},
        "ranked_specialists": ranked_specs,
        "abstain_prob": round(ap, 4),
    }
