"""Device-Agnostic Stagecraft Closed-Loop Rollout, FLOP-Billed Validation & Causal Evaluators.

Provides exact parity with `research_gym.stagecraft_trm_compact` while supporting both CPU
(`OMP_NUM_THREADS=1`, `OMP_WAIT_POLICY=PASSIVE`) and CUDA (`vramorama`-leased RTX 5080),
and explicitly counting every forward-pass batch executed during closed-loop rollouts so
validation triggers in Arm 5 are billed with exact executed FLOPs.
"""

from __future__ import annotations

import random
import time
from collections import defaultdict
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM
from research_gym.stagecraft_trm_compact.trajectory_env import (
    NUM_GATES,
    SEQ_LEN,
    SUPERVISED_POSITIONS,
    SUPERVISED_SLOTS,
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    EvalPuzzleCase,
    StagecraftSearchEnv,
    StagecraftTransitionSample,
    collate_transition_samples,
    summarize_rollout_records,
)

from .accounting import estimate_forward_flops


@torch.no_grad()
def evaluate_transition_panel_device(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, Any]:
    model.eval()
    total = 0
    action_ok = 0
    full_ok = 0
    assign_ok = 0
    oblig_ok = 0
    halt_ok = 0
    total_flops = 0
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_w: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long, device=device)
    t0 = time.perf_counter()
    for i in range(0, len(panel), batch_size):
        chunk = panel[i : i + batch_size]
        batch = collate_transition_samples(chunk)
        x = batch["input_ids"].to(device)
        tids = batch["task_ids"].to(device)
        tgts_all = batch["target_ids"].to(device)
        total_flops += estimate_forward_flops(model, len(chunk), SEQ_LEN)["forward_total_flops"]

        out = model(x, task_ids=tids)
        logits = out.final_logits[:, pos_idx, :]
        preds = logits.argmax(dim=-1)
        tgts = tgts_all[:, pos_idx]
        halt_pred = out.halt_logits_per_step[-1] > 0.0

        for b_idx, samp in enumerate(chunk):
            total += 1
            p_row = preds[b_idx]
            t_row = tgts[b_idx]
            a_hit = int(p_row[0].item() == t_row[0].item())
            f_hit = int(bool((p_row == t_row).all().item()))
            as_hit = int(bool((p_row[4:10] == t_row[4:10]).all().item()))
            ob_hit = int(bool((p_row[10:SUPERVISED_SLOTS] == t_row[10:SUPERVISED_SLOTS]).all().item()))
            action_ok += a_hit
            full_ok += f_hit
            assign_ok += as_hit
            oblig_ok += ob_hit
            halt_ok += int(bool(halt_pred[b_idx].item()) == bool(f_hit))
            by_kind[samp.action_kind][0] += a_hit
            by_kind[samp.action_kind][1] += 1
            by_w[samp.width_w][0] += a_hit
            by_w[samp.width_w][1] += 1

    wall_s = time.perf_counter() - t0
    return {
        "n_transitions": total,
        "action_acc": round(action_ok / max(1, total), 5),
        "full_transition_26slot_exact": round(full_ok / max(1, total), 5),
        "next_assign_exact": round(assign_ok / max(1, total), 5),
        "next_oblig_exact": round(oblig_ok / max(1, total), 5),
        "halt_calibration_acc": round(halt_ok / max(1, total), 5),
        "executed_flops": int(total_flops),
        "wall_seconds": round(wall_s, 4),
        "by_action_kind": {
            k: {"acc": round(v[0] / max(1, v[1]), 5), "n": v[1]} for k, v in sorted(by_kind.items())
        },
        "by_width": {
            f"W{w}": {"acc": round(v[0] / max(1, v[1]), 5), "n": v[1]} for w, v in sorted(by_w.items())
        },
    }


@torch.no_grad()
def evaluate_closed_loop_rollouts_device(
    model: CompactFaithfulTRM,
    cases: list[EvalPuzzleCase],
    *,
    device: torch.device,
    max_steps_by_w: dict[int, int] | None = None,
    batch_size: int = 32,
    supervision_steps_override: int | None = None,
) -> dict[str, Any]:
    """Closed-loop batched rollout verified independently by StagecraftOracle.verify(),
    returning exact executed forward FLOPs alongside exact solve statistics."""
    model.eval()
    step_caps = max_steps_by_w or {1: 24, 2: 64, 3: 160, 4: 340}
    per_case_records: list[dict[str, Any]] = []
    total_forward_samples = 0
    total_flops = 0
    t_total_start = time.perf_counter()

    # Preserve input case ordering cleanly by indexing original positions
    indexed_by_w: dict[int, list[tuple[int, EvalPuzzleCase]]] = defaultdict(list)
    for orig_idx, c in enumerate(cases):
        indexed_by_w[c.width_w].append((orig_idx, c))

    results_by_orig_idx: dict[int, dict[str, Any]] = {}

    for W, w_items in sorted(indexed_by_w.items()):
        cap = int(step_caps.get(W, 240))
        for start in range(0, len(w_items), batch_size):
            chunk_items = w_items[start : start + batch_size]
            chunk = [c for _, c in chunk_items]
            envs = [StagecraftSearchEnv(c.public_puzzle) for c in chunk]
            task_ids_all = [(4 if e.is_repair else 0) + (e.W - 1) for e in envs]
            active_idxs = list(range(len(envs)))

            for _step in range(cap):
                if not active_idxs:
                    break
                obs_batch = [envs[i].encode_observation()[0] for i in active_idxs]
                x = torch.tensor(obs_batch, dtype=torch.long, device=device)
                tids = torch.tensor([task_ids_all[i] for i in active_idxs], dtype=torch.long, device=device)
                total_forward_samples += len(active_idxs)
                total_flops += estimate_forward_flops(
                    model, len(active_idxs), SEQ_LEN, supervision_steps=supervision_steps_override
                )["forward_total_flops"]

                out = model(x, task_ids=tids, supervision_steps=supervision_steps_override)
                act_logits = out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]
                pred_acts = act_logits.argmax(dim=-1).tolist()

                next_active: list[int] = []
                for idx_in_batch, env_i in enumerate(active_idxs):
                    act_tok = TOK_ACT_ASSIGN_BASE + int(pred_acts[idx_in_batch])
                    envs[env_i].step(act_tok)
                    if not envs[env_i].done:
                        next_active.append(env_i)
                active_idxs = next_active

            for (orig_idx, c), env in zip(chunk_items, envs):
                if env.done and env.terminal_proposal is not None and env.illegal_reason is None:
                    ver = sce.StagecraftOracle.verify(c.public_puzzle, env.terminal_proposal)
                    hard_pass = bool(ver["hard_floor_pass"])
                    proposal_type = ver["proposal_type"]
                    quality = float(ver["verified_staging_quality"])
                else:
                    hard_pass = False
                    proposal_type = "ILLEGAL" if env.illegal_reason else "TIMEOUT"
                    quality = 0.0

                min_edit_exact = None
                if c.is_repair and c.manifest.get("repair_possible"):
                    if hard_pass and isinstance(env.terminal_proposal, list):
                        cut = int(c.manifest["cut_gate"])
                        base_t = c.manifest["base_trajectory"]
                        dist = sum(1 for g in range(cut, NUM_GATES) if env.terminal_proposal[g] != base_t[g])
                        min_edit_exact = int(dist == int(c.manifest["min_hamming_distance"]))
                    else:
                        min_edit_exact = 0

                results_by_orig_idx[orig_idx] = {
                    "case_id": c.case_id,
                    "root_index": c.root_index,
                    "structure_id": c.structure_id,
                    "width_w": c.width_w,
                    "K": c.K,
                    "mode": c.mode,
                    "is_repair": c.is_repair,
                    "hard_floor_pass": int(hard_pass),
                    "min_edit_exact": min_edit_exact,
                    "proposal_type": proposal_type,
                    "illegal_reason": env.illegal_reason,
                    "steps_taken": env.steps_taken,
                    "backtracks_taken": env.backtracks_taken,
                    "verified_quality": round(quality, 5),
                }

    # Reassemble in exact original root order for exact paired bootstrapping!
    per_case_records = [results_by_orig_idx[i] for i in range(len(cases))]
    wall_s = time.perf_counter() - t_total_start
    summary = summarize_rollout_records(per_case_records, wall_s=wall_s)
    summary["forward_samples_executed"] = int(total_forward_samples)
    summary["executed_flops"] = int(total_flops)
    return summary


@torch.no_grad()
def evaluate_yz_causal_fidelity_device(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    *,
    device: torch.device,
    n_pairs: int = 64,
    seed: int = 7001,
) -> dict[str, Any]:
    """Device-agnostic counterfactual (y, z) causal patching vs norm-matched sham control."""
    model.eval()
    rng = random.Random(seed)
    by_act: dict[int, list[StagecraftTransitionSample]] = {}
    for s in panel:
        by_act.setdefault(s.target_ids[0], []).append(s)
    acts = sorted(by_act.keys())
    if len(acts) < 3:
        return {"error": "insufficient_action_diversity", "causal_fidelity": 0.0, "nk_gdl_mirage_detected": True}

    pairs_a: list[StagecraftTransitionSample] = []
    pairs_b: list[StagecraftTransitionSample] = []
    pairs_sham: list[StagecraftTransitionSample] = []
    for _ in range(n_pairs):
        a_act = rng.choice(acts)
        b_act = rng.choice([x for x in acts if x != a_act])
        s_act = rng.choice([x for x in acts if x != a_act and x != b_act])
        pairs_a.append(rng.choice(by_act[a_act]))
        pairs_b.append(rng.choice(by_act[b_act]))
        pairs_sham.append(rng.choice(by_act[s_act]))

    ba = collate_transition_samples(pairs_a)
    bb = collate_transition_samples(pairs_b)
    bs = collate_transition_samples(pairs_sham)
    xa, ta = ba["input_ids"].to(device), ba["task_ids"].to(device)
    xb, tb = bb["input_ids"].to(device), bb["task_ids"].to(device)
    xs, ts = bs["input_ids"].to(device), bs["task_ids"].to(device)
    tgt_b = bb["target_ids"][:, 0].to(device) - TOK_ACT_ASSIGN_BASE

    out_a = model(xa, task_ids=ta, record_trace=True, capture_states=True)
    out_b = model(xb, task_ids=tb, record_trace=True, capture_states=True)
    out_s = model(xs, task_ids=ts, record_trace=True, capture_states=True)

    tr_b = next((t for t in out_b.traces if t.sup_step == 1 and t.kind == "y_update"), out_b.traces[0])
    tr_s = next((t for t in out_s.traces if t.sup_step == 1 and t.kind == "y_update"), out_s.traces[0])
    patch_step_y = tr_b.step_idx
    patch_step_z = max(0, patch_step_y - 1)

    y_b = tr_b.y_state.to(device)
    z_b = tr_b.z_state.to(device)
    y_s = tr_s.y_state.to(device)
    z_s = tr_s.z_state.to(device)
    y_sham = y_s * (y_b.norm(dim=(1, 2), keepdim=True) / y_s.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6))
    z_sham = z_s * (z_b.norm(dim=(1, 2), keepdim=True) / z_s.norm(dim=(1, 2), keepdim=True).clamp_min(1e-6))

    def _probs(out) -> torch.Tensor:
        return F.softmax(out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1)

    p_clean = _probs(out_a)
    p_clean_b = p_clean[torch.arange(n_pairs, device=device), tgt_b]

    def _run_patch(mode: str, y_src: torch.Tensor, z_src: torch.Tensor) -> tuple[float, float]:
        def _ifn(sid: int, kind: str, state: torch.Tensor) -> torch.Tensor:
            if mode in ("z", "yz") and kind == "z" and sid == patch_step_z:
                return z_src
            if mode in ("y", "yz") and kind == "y" and sid == patch_step_y:
                return y_src
            return state

        o = model(xa, task_ids=ta, intervention_fn=_ifn)
        pr = _probs(o)
        pb = pr[torch.arange(n_pairs, device=device), tgt_b]
        swap_acc = float((pr.argmax(dim=-1) == tgt_b).float().mean().item())
        return float((pb - p_clean_b).mean().item()), swap_acc

    z_shift, z_swap = _run_patch("z", y_b, z_b)
    z_sham_shift, z_sham_swap = _run_patch("z", y_sham, z_sham)
    y_shift, y_swap = _run_patch("y", y_b, z_b)
    y_sham_shift, y_sham_swap = _run_patch("y", y_sham, z_sham)
    yz_shift, yz_swap = _run_patch("yz", y_b, z_b)
    yz_sham_shift, yz_sham_swap = _run_patch("yz", y_sham, z_sham)

    margin_z = z_shift - z_sham_shift
    margin_y = y_shift - y_sham_shift
    margin_yz = yz_shift - yz_sham_shift
    causal_fid = float(
        max(0.0, min(1.0, 0.5 * max(0.0, margin_yz) + 0.3 * max(0.0, margin_z) + 0.2 * max(0.0, yz_swap - yz_sham_swap)))
    )
    return {
        "n_pairs": n_pairs,
        "z_prob_shift": round(z_shift, 5),
        "z_sham_prob_shift": round(z_sham_shift, 5),
        "z_causal_margin": round(margin_z, 5),
        "z_swap_acc": round(z_swap, 5),
        "y_prob_shift": round(y_shift, 5),
        "y_sham_prob_shift": round(y_sham_shift, 5),
        "y_causal_margin": round(margin_y, 5),
        "y_swap_acc": round(y_swap, 5),
        "yz_prob_shift": round(yz_shift, 5),
        "yz_sham_prob_shift": round(yz_sham_shift, 5),
        "yz_causal_margin": round(margin_yz, 5),
        "yz_swap_acc": round(yz_swap, 5),
        "yz_sham_swap_acc": round(yz_sham_swap, 5),
        "causal_fidelity": round(causal_fid, 5),
        "nk_gdl_mirage_detected": bool(margin_yz <= 0.05),
    }


@torch.no_grad()
def measure_b1_step_latency_ms(
    model: CompactFaithfulTRM,
    *,
    device: torch.device,
    n_warmup: int = 5,
    n_iters: int = 30,
) -> dict[str, Any]:
    """Measure clean B=1 forward step latency (ms) on the active device with proper sync."""
    model.eval()
    x = torch.zeros((1, SEQ_LEN), dtype=torch.long, device=device)
    t = torch.zeros((1,), dtype=torch.long, device=device)
    for _ in range(n_warmup):
        _ = model(x, task_ids=t)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    times_ms: list[float] = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        _ = model(x, task_ids=t)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return {
        "device": str(device),
        "n_iters": n_iters,
        "mean_step_ms": round(float(np.mean(times_ms)), 4),
        "median_step_ms": round(float(np.median(times_ms)), 4),
        "p95_step_ms": round(float(np.percentile(times_ms, 95)), 4),
    }
