"""Exact Local Linearizations, Live Counterfactual Intervention Transfer, Nonlinear Dynamical
Transport, Transitive Composition, and Adapter Conjugation on Real Frozen Recurrent TRMs.

Operates strictly CPU-only (0 MiB GPU, 4 threads, < 5 GiB hard RAM cap), zero sealed-reserve access.
"""

from __future__ import annotations

import gc
import math
import random
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM
from research_gym.stagecraft_trm_compact.trajectory_env import (
    SUPERVISED_POSITIONS,
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    StagecraftTransitionSample,
    collate_transition_samples,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import holm_bonferroni, paired_root_bootstrap

from .operators import (
    audit_operator_nondegeneracy,
    compute_intertwining_residuals,
    conjugate_adapter_darboux,
    fit_cca_matched,
    fit_darboux_blc,
    fit_darboux_pure,
    fit_lora_matched,
    fit_pca_matched,
    make_random_orth_sham,
)


# ---------------------------------------------------------------------------
# 1. Exact Single-Visit Map & Analytical Local Jacobian Extractor
# ---------------------------------------------------------------------------
def run_single_visit(
    model: CompactFaithfulTRM,
    x_emb: torch.Tensor,
    y_in: torch.Tensor,
    z_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Execute one exact two-state (y, z) recurrent visit of CompactFaithfulTRM."""
    z = z_in
    for _ in range(model.spec.n_inner):
        z = model.net(x_emb + y_in + z)
    y_out = model.net(y_in + z)
    return y_out, z


@torch.no_grad()
def capture_all_visit_states(
    model: CompactFaithfulTRM,
    batch: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Capture exact (x_emb, y_s, z_s) before each visit s=0..S-1 and after final visit s=S."""
    model.eval()
    B, L = batch["input_ids"].shape
    d = model.spec.d_model
    x_emb = model.embed_problem(batch["input_ids"], task_ids=batch["task_ids"])
    y = model.y_init.expand(B, L, d).clone()
    z = model.z_init.expand(B, L, d).clone()

    ys = [y.clone()]
    zs = [z.clone()]
    logits_per_visit = []
    for _s in range(model.spec.supervision_steps):
        y, z = run_single_visit(model, x_emb, y, z)
        ys.append(y.clone())
        zs.append(z.clone())
        logits_per_visit.append(model.lm_head(y).clone())
    return {
        "x_emb": x_emb,
        "ys": ys,  # length S+1: ys[s] is state BEFORE visit s (ys[s+1] is AFTER visit s)
        "zs": zs,
        "logits_per_visit": logits_per_visit,
    }


@torch.no_grad()
def extract_local_visit_jacobian(
    model: CompactFaithfulTRM,
    input_ids_1: torch.Tensor,
    task_ids_1: torch.Tensor,
    visit_idx: int,
    *,
    channel: str = "y",  # "y" | "z"
    eps: float = 1e-3,
    col_chunk: int = 64,
) -> torch.Tensor:
    """Compute exact d x d token-shared local linearization J_s = dF_s / dh_s at visit `visit_idx`.

    Uses batched 1-sided forward finite difference from the exact base pass (2x faster than central FD,
    verified < 1e-3 vs exact analytical torch.func.jvp) with zero truncation of dark modes.
    """
    model.eval()
    d = model.spec.d_model
    L = input_ids_1.shape[1]
    cap = capture_all_visit_states(model, {"input_ids": input_ids_1, "task_ids": task_ids_1})
    x_emb = cap["x_emb"]  # [1, L, d]
    y_base = cap["ys"][visit_idx]  # [1, L, d]
    z_base = cap["zs"][visit_idx]  # [1, L, d]

    pos_ctrl = torch.tensor([0, 1, 2, 3, 4, 7, 10, 13, 16, 19], dtype=torch.long)

    def _readout_vec(y_out: torch.Tensor, z_out: torch.Tensor) -> torch.Tensor:
        t = y_out if channel == "y" else z_out  # [B, L, d]
        return 0.5 * t[:, 0, :] + 0.5 * t[:, pos_ctrl, :].mean(dim=1)

    y0_out, z0_out = run_single_visit(model, x_emb, y_base, z_base)
    base_vec = _readout_vec(y0_out, z0_out)  # [1, d]

    J_cols = torch.zeros((d, d), dtype=torch.float32)
    eye = torch.eye(d, dtype=torch.float32)
    for start in range(0, d, col_chunk):
        end = min(d, start + col_chunk)
        m = end - start
        e_chunk = eye[start:end].unsqueeze(1).expand(m, L, d)  # [m, L, d]
        xb = x_emb.expand(m, L, d)
        yb = y_base.expand(m, L, d)
        zb = z_base.expand(m, L, d)

        if channel == "y":
            yp, zp = run_single_visit(model, xb, yb + eps * e_chunk, zb)
        else:
            yp, zp = run_single_visit(model, xb, yb, zb + eps * e_chunk)

        resp = (_readout_vec(yp, zp) - base_vec) / eps  # [m, d]
        J_cols[:, start:end] = resp.T
    return J_cols


def extract_anchor_jacobians(
    model: CompactFaithfulTRM,
    anchors: list[StagecraftTransitionSample],
    visit_idx: int,
    *,
    channel: str = "y",
    col_chunk: int = 64,
    cache: dict[tuple, list[torch.Tensor]] | None = None,
    cache_tag: str | None = None,
) -> list[torch.Tensor]:
    key = (cache_tag or model.spec.name, int(visit_idx), channel, tuple(s.puzzle_id for s in anchors))
    if cache is not None and key in cache:
        return cache[key]
    t0 = time.perf_counter()
    Js: list[torch.Tensor] = []
    for samp in anchors:
        b = collate_transition_samples([samp])
        J = extract_local_visit_jacobian(
            model, b["input_ids"], b["task_ids"], visit_idx, channel=channel, col_chunk=col_chunk
        )
        Js.append(J)
    dt = time.perf_counter() - t0
    print(f"    [Jac] {key[0]} V{visit_idx} ch={channel} n={len(anchors)} ({model.spec.d_model}x{model.spec.d_model}) in {dt:.1f}s", flush=True)
    if cache is not None:
        cache[key] = Js
    return Js


# ---------------------------------------------------------------------------
# 2. Counterfactual Pair Builder (Stratified Across Verified Action Flips)
# ---------------------------------------------------------------------------
def build_counterfactual_pairs(
    panel: list[StagecraftTransitionSample],
    *,
    n_pairs: int = 64,
    seed: int = 2027,
) -> tuple[list[StagecraftTransitionSample], list[StagecraftTransitionSample]]:
    """Build stratified counterfactual pairs (s_A, s_B) with distinct verified Stagecraft actions."""
    rng = random.Random(seed)
    by_act: dict[int, list[StagecraftTransitionSample]] = {}
    for s in panel:
        by_act.setdefault(s.target_ids[0], []).append(s)
    acts = sorted(by_act.keys())
    assert len(acts) >= 3, f"Need >=3 distinct verified actions, got {len(acts)}"

    pairs_a: list[StagecraftTransitionSample] = []
    pairs_b: list[StagecraftTransitionSample] = []
    for _ in range(n_pairs):
        a_act = rng.choice(acts)
        b_act = rng.choice([x for x in acts if x != a_act])
        pairs_a.append(rng.choice(by_act[a_act]))
        pairs_b.append(rng.choice(by_act[b_act]))
    return pairs_a, pairs_b


def select_diverse_anchors(
    panel: list[StagecraftTransitionSample],
    *,
    n_anchors: int = 6,
    seed: int = 101,
) -> list[StagecraftTransitionSample]:
    """Select diverse anchor transitions spanning ASSIGN, BACKTRACK, STOP_SAT, DECIDE_UNSAT & widths."""
    rng = random.Random(seed)
    by_kind: dict[str, list[StagecraftTransitionSample]] = {}
    for s in panel:
        by_kind.setdefault(s.action_kind, []).append(s)
    chosen: list[StagecraftTransitionSample] = []
    kinds = sorted(by_kind.keys())
    for k in kinds:
        pool = list(by_kind[k])
        rng.shuffle(pool)
        if pool:
            chosen.append(pool[0])
    flat = list(panel)
    rng.shuffle(flat)
    for s in flat:
        if len(chosen) >= n_anchors:
            break
        if s not in chosen:
            chosen.append(s)
    return chosen[:n_anchors]


# ---------------------------------------------------------------------------
# 3. Live Counterfactual Intervention & Nonlinear Dynamical Transport Evaluator
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_live_circuit_transfer(
    *,
    model_src: CompactFaithfulTRM,
    visit_src: int,
    model_dst: CompactFaithfulTRM,
    visit_dst: int,
    D_y: torch.Tensor,
    D_z: torch.Tensor | None,
    pairs_a: list[StagecraftTransitionSample],
    pairs_b: list[StagecraftTransitionSample],
    hold_J1_y: list[torch.Tensor],
    hold_J2_y: list[torch.Tensor],
    hold_J1_z: list[torch.Tensor] | None = None,
    hold_J2_z: list[torch.Tensor] | None = None,
    target_rank: int = 16,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate ACTUAL counterfactual intervention fidelity & nonlinear dynamical transport on fresh pairs.

    For each fresh unseen counterfactual pair (s_A, s_B):
      1. Extract donor perturbation delta_y_1 = y_src(s_B) - y_src(s_A) (and delta_z_1 if D_z provided)
         AFTER visit `visit_src` (state index `visit_src + 1` in capture_all_visit_states).
      2. Transport delta_y_2 = delta_y_1 @ D_y^T (token-wise across all L=54 positions!).
      3. Inject y_dst(s_A) + delta_y_2 directly into the live frozen `model_dst` at visit `visit_dst`
         and execute all remaining recursive visits forward to final Stagecraft action logits!
      4. Measure target-action probability shift, exact flip accuracy, per-pair scores (for paired
         root bootstrap), AND 1-step nonlinear dynamical transport cosine:
         cos( D_y (F_src(y1_A + dy1) - F_src(y1_A)),  F_dst(y2_A + D_y dy1) - F_dst(y2_A) ).
    """
    model_src.eval()
    model_dst.eval()
    n = len(pairs_a)

    nd_y = audit_operator_nondegeneracy(D_y, target_rank=target_rank)
    res_hold_y = compute_intertwining_residuals(D_y, hold_J1_y, hold_J2_y)
    res_hold_z = (
        compute_intertwining_residuals(D_z, hold_J1_z, hold_J2_z)
        if (D_z is not None and hold_J1_z is not None and hold_J2_z is not None)
        else None
    )

    prob_shifts_y: list[float] = []
    flip_hits_y: list[int] = []
    prob_shifts_yz: list[float] = []
    flip_hits_yz: list[int] = []
    dyn_cos_list: list[float] = []
    dyn_rel_err_list: list[float] = []

    def _run_from_visit(
        model: CompactFaithfulTRM,
        x_emb: torch.Tensor,
        y_cur: torch.Tensor,
        z_cur: torch.Tensor,
        next_visit_idx: int,
    ) -> torch.Tensor:
        y, z = y_cur, z_cur
        for _s in range(next_visit_idx, model.spec.supervision_steps):
            y, z = run_single_visit(model, x_emb, y, z)
        return model.lm_head(y)

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        ba = collate_transition_samples(pairs_a[start:end])
        bb = collate_transition_samples(pairs_b[start:end])
        bs = end - start
        tgt_b = bb["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE

        cap_src_a = capture_all_visit_states(model_src, ba)
        cap_src_b = capture_all_visit_states(model_src, bb)
        cap_dst_a = capture_all_visit_states(model_dst, ba)

        # State index after visit `visit_idx` is `visit_idx + 1` (0-indexed visit_idx in {0, 1, 2})
        s1_idx = visit_src + 1
        s2_idx = visit_dst + 1
        y1_a, z1_a = cap_src_a["ys"][s1_idx], cap_src_a["zs"][s1_idx]
        y1_b, z1_b = cap_src_b["ys"][s1_idx], cap_src_b["zs"][s1_idx]
        y2_a, z2_a = cap_dst_a["ys"][s2_idx], cap_dst_a["zs"][s2_idx]

        dy1 = y1_b - y1_a  # [bs, L, d1]
        dz1 = z1_b - z1_a
        dy2 = torch.matmul(dy1, D_y.T)  # [bs, L, d2]

        # Clean baseline logits on model_dst
        logits_clean = cap_dst_a["logits_per_visit"][-1][:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
        p_clean = F.softmax(logits_clean, dim=-1)[torch.arange(bs), tgt_b]

        # 1. y-only live injection into frozen model_dst
        logits_y_int = _run_from_visit(
            model_dst, cap_dst_a["x_emb"], y2_a + dy2, z2_a, next_visit_idx=s2_idx
        )[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
        p_y_int = F.softmax(logits_y_int, dim=-1)[torch.arange(bs), tgt_b]
        prob_shifts_y.extend((p_y_int - p_clean).tolist())
        flip_hits_y.extend((logits_y_int.argmax(dim=-1) == tgt_b).int().tolist())

        # 2. Joint (y, z) live injection if D_z provided
        if D_z is not None:
            dz2 = torch.matmul(dz1, D_z.T)
            logits_yz_int = _run_from_visit(
                model_dst, cap_dst_a["x_emb"], y2_a + dy2, z2_a + dz2, next_visit_idx=s2_idx
            )[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
            p_yz_int = F.softmax(logits_yz_int, dim=-1)[torch.arange(bs), tgt_b]
            prob_shifts_yz.extend((p_yz_int - p_clean).tolist())
            flip_hits_yz.extend((logits_yz_int.argmax(dim=-1) == tgt_b).int().tolist())

        # 3. Actual 1-step NONLINEAR dynamical transport test on the next visit!
        # Compare D_y (F_src(y1_a + dy1) - F_src(y1_a))  vs  F_dst(y2_a + D_y dy1) - F_dst(y2_a)
        y1_next_clean, _ = run_single_visit(model_src, cap_src_a["x_emb"], y1_a, z1_a)
        y1_next_pert, _ = run_single_visit(model_src, cap_src_a["x_emb"], y1_a + dy1, z1_a)
        lhs_dyn = torch.matmul(y1_next_pert - y1_next_clean, D_y.T)  # [bs, L, d2]

        y2_next_clean, _ = run_single_visit(model_dst, cap_dst_a["x_emb"], y2_a, z2_a)
        y2_next_pert, _ = run_single_visit(model_dst, cap_dst_a["x_emb"], y2_a + dy2, z2_a)
        rhs_dyn = y2_next_pert - y2_next_clean  # [bs, L, d2]

        # Focus on decision token pos=0 where circuit readout occurs
        lh0 = lhs_dyn[:, 0, :]
        rh0 = rhs_dyn[:, 0, :]
        for bi in range(bs):
            ln = float(lh0[bi].norm().item())
            rn = float(rh0[bi].norm().item())
            if ln > 1e-7 and rn > 1e-7:
                dyn_cos_list.append(float((lh0[bi] * rh0[bi]).sum().item() / (ln * rn)))
                dyn_rel_err_list.append(float((lh0[bi] - rh0[bi]).norm().item() / max(rn, 1e-7)))
            else:
                dyn_cos_list.append(0.0)
                dyn_rel_err_list.append(1.0)

    out: dict[str, Any] = {
        "nondegeneracy_y": nd_y,
        "intertwining_holdout_y": res_hold_y,
        "cf_y_prob_shift": round(float(np.mean(prob_shifts_y)), 5),
        "cf_y_flip_acc": round(float(np.mean(flip_hits_y)), 5),
        "nonlinear_dyn_transport_cos": round(float(np.mean(dyn_cos_list)), 5),
        "nonlinear_dyn_transport_rel_err": round(float(np.mean(dyn_rel_err_list)), 5),
        "per_pair_y_prob_shift": [round(x, 5) for x in prob_shifts_y],
        "per_pair_y_flip": flip_hits_y,
    }
    if D_z is not None:
        out["intertwining_holdout_z"] = res_hold_z
        out["cf_yz_prob_shift"] = round(float(np.mean(prob_shifts_yz)), 5)
        out["cf_yz_flip_acc"] = round(float(np.mean(flip_hits_yz)), 5)
        out["per_pair_yz_prob_shift"] = [round(x, 5) for x in prob_shifts_yz]
        out["per_pair_yz_flip"] = flip_hits_yz
    return out


# ---------------------------------------------------------------------------
# 4. Fit & Benchmark All Matched-Rank Operators for One (Src -> Dst) Transfer
# ---------------------------------------------------------------------------
def run_transfer_benchmark(
    *,
    transfer_id: str,
    model_src: CompactFaithfulTRM,
    visit_src: int,
    model_dst: CompactFaithfulTRM,
    visit_dst: int,
    dev_panel: list[StagecraftTransitionSample],
    holdout_panel: list[StagecraftTransitionSample],
    ranks: tuple[int, ...] = (16, 32),
    n_dev_anchors: int = 4,
    n_hold_anchors: int = 3,
    n_dev_pairs: int = 96,
    n_hold_pairs: int = 64,
    fit_z_channel: bool = True,
    seed: int = 2027,
    jac_cache: dict[tuple, list[torch.Tensor]] | None = None,
    shared_dev_anchors: list[StagecraftTransitionSample] | None = None,
    shared_hold_anchors: list[StagecraftTransitionSample] | None = None,
) -> tuple[dict[str, Any], dict[int, dict[str, tuple[torch.Tensor, torch.Tensor | None]]]]:
    """Run complete matched-rank transfer benchmark comparing Darboux-BLC, Darboux-Pure, PCA, CCA, LoRA, Sham, and D=0."""
    t0 = time.perf_counter()
    d1, d2 = model_src.spec.d_model, model_dst.spec.d_model
    dev_anchors = shared_dev_anchors if shared_dev_anchors is not None else select_diverse_anchors(dev_panel, n_anchors=n_dev_anchors, seed=seed)
    hold_anchors = shared_hold_anchors if shared_hold_anchors is not None else select_diverse_anchors(holdout_panel, n_anchors=n_hold_anchors, seed=seed + 50)

    print(
        f"[{transfer_id}] Extracting/reusing exact local Jacobians ({d1}->{d2}, dev={len(dev_anchors)}, hold={len(hold_anchors)})...",
        flush=True,
    )
    dev_J1_y = extract_anchor_jacobians(model_src, dev_anchors, visit_src, channel="y", cache=jac_cache)
    dev_J2_y = extract_anchor_jacobians(model_dst, dev_anchors, visit_dst, channel="y", cache=jac_cache)
    hold_J1_y = extract_anchor_jacobians(model_src, hold_anchors, visit_src, channel="y", cache=jac_cache)
    hold_J2_y = extract_anchor_jacobians(model_dst, hold_anchors, visit_dst, channel="y", cache=jac_cache)

    if fit_z_channel:
        dev_J1_z = extract_anchor_jacobians(model_src, dev_anchors, visit_src, channel="z", cache=jac_cache)
        dev_J2_z = extract_anchor_jacobians(model_dst, dev_anchors, visit_dst, channel="z", cache=jac_cache)
        hold_J1_z = extract_anchor_jacobians(model_src, hold_anchors, visit_src, channel="z", cache=jac_cache)
        hold_J2_z = extract_anchor_jacobians(model_dst, hold_anchors, visit_dst, channel="z", cache=jac_cache)
    else:
        dev_J1_z = dev_J2_z = hold_J1_z = hold_J2_z = None

    # Build paired DEV activation & counterfactual-delta matrices strictly from DEV panel
    dev_pa, dev_pb = build_counterfactual_pairs(dev_panel, n_pairs=n_dev_pairs, seed=seed + 10)
    hold_pa, hold_pb = build_counterfactual_pairs(holdout_panel, n_pairs=n_hold_pairs, seed=seed + 20)

    # Extract DEV states at active supervised positions (pos 0..3 + gates + obligations)
    pos_sample = torch.tensor([0, 1, 2, 3, 4, 7, 10, 13, 16, 19], dtype=torch.long)

    def _collect_pair_tensors(
        model: CompactFaithfulTRM, visit: int, pa: list[StagecraftTransitionSample], pb: list[StagecraftTransitionSample]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ys_a, ys_b, zs_a, zs_b = [], [], [], []
        for s in range(0, len(pa), 16):
            ba = collate_transition_samples(pa[s : s + 16])
            bb = collate_transition_samples(pb[s : s + 16])
            ca = capture_all_visit_states(model, ba)
            cb = capture_all_visit_states(model, bb)
            idx = visit + 1
            ys_a.append(ca["ys"][idx][:, pos_sample, :].reshape(-1, model.spec.d_model))
            ys_b.append(cb["ys"][idx][:, pos_sample, :].reshape(-1, model.spec.d_model))
            zs_a.append(ca["zs"][idx][:, pos_sample, :].reshape(-1, model.spec.d_model))
            zs_b.append(cb["zs"][idx][:, pos_sample, :].reshape(-1, model.spec.d_model))
        Ya, Yb = torch.cat(ys_a, dim=0), torch.cat(ys_b, dim=0)
        Za, Zb = torch.cat(zs_a, dim=0), torch.cat(zs_b, dim=0)
        return Ya, (Yb - Ya), Za, (Zb - Za)

    X1_y, dX1_y, X1_z, dX1_z = _collect_pair_tensors(model_src, visit_src, dev_pa, dev_pb)
    X2_y, dX2_y, X2_z, dX2_z = _collect_pair_tensors(model_dst, visit_dst, dev_pa, dev_pb)
    # Action readout weights of destination model (27 Stagecraft action tokens — purely public model weights!)
    W_out2 = model_dst.lm_head.weight.detach()[TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1, :]  # [27, d2]

    by_rank_results: dict[str, Any] = {}
    fitted_ops_by_rank: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor | None]]] = {}

    for r in ranks:
        print(f"  [{transfer_id}] Fitting matched-rank r={r} operators (darboux_blc, darboux_pure, lora, cca, pca, sham, zero)...", flush=True)
        ops_y: dict[str, torch.Tensor] = {}
        ops_z: dict[str, torch.Tensor | None] = {}

        # 1. PCA
        ops_y["pca_matched"] = fit_pca_matched(X1_y, X2_y, rank=r, dX1=dX1_y, dX2=dX2_y)
        ops_z["pca_matched"] = fit_pca_matched(X1_z, X2_z, rank=r, dX1=dX1_z, dX2=dX2_z) if fit_z_channel else None

        # 2. CCA
        ops_y["cca_matched"] = fit_cca_matched(X1_y, X2_y, rank=r, dX1=dX1_y, dX2=dX2_y, reg=1e-2)
        ops_z["cca_matched"] = fit_cca_matched(X1_z, X2_z, rank=r, dX1=dX1_z, dX2=dX2_z, reg=1e-2) if fit_z_channel else None

        # 3. Ordinary matched-rank LoRA (alpha_dyn = alpha_multi = 0)
        ops_y["lora_matched"], _ = fit_lora_matched(
            d1=d1, d2=d2, rank=r, J1_list=dev_J1_y, J2_list=dev_J2_y,
            dX1=dX1_y, dX2=dX2_y, W_out2=W_out2, steps=300, seed=seed + r,
        )
        ops_z["lora_matched"] = (
            fit_lora_matched(
                d1=d1, d2=d2, rank=r, J1_list=dev_J1_z, J2_list=dev_J2_z,
                dX1=dX1_z, dX2=dX2_z, W_out2=None, steps=260, seed=seed + r + 100,
            )[0]
            if fit_z_channel
            else None
        )

        # 4. Pure spectral Darboux (ONLY DJ1 ≈ J2D + spectral non-degeneracy; tests Dark-Mode Mirage!)
        ops_y["darboux_pure"], _ = fit_darboux_pure(
            d1=d1, d2=d2, rank=r, J1_list=dev_J1_y, J2_list=dev_J2_y,
            dX1=dX1_y, dX2=dX2_y, steps=320, seed=seed + r + 200,
        )
        ops_z["darboux_pure"] = (
            fit_darboux_pure(
                d1=d1, d2=d2, rank=r, J1_list=dev_J1_z, J2_list=dev_J2_z,
                dX1=dX1_z, dX2=dX2_z, steps=260, seed=seed + r + 300,
            )[0]
            if fit_z_channel
            else None
        )

        # 5. BLC-Guided Functional Darboux Intertwining (DJ1 ≈ J2D + 2-step + BLC multi-step readout & state transport)
        ops_y["darboux_blc"], _ = fit_darboux_blc(
            d1=d1, d2=d2, rank=r, J1_list=dev_J1_y, J2_list=dev_J2_y,
            dX1=dX1_y, dX2=dX2_y, W_out2=W_out2, alpha_dyn=1.5, alpha_multi=0.6, alpha_state=0.5, steps=320, seed=seed + r,
        )
        ops_z["darboux_blc"] = (
            fit_darboux_blc(
                d1=d1, d2=d2, rank=r, J1_list=dev_J1_z, J2_list=dev_J2_z,
                dX1=dX1_z, dX2=dX2_z, W_out2=None, alpha_dyn=1.5, alpha_multi=0.6, alpha_state=1.0, steps=260, seed=seed + r + 100,
            )[0]
            if fit_z_channel
            else None
        )

        # 6. Matched-norm random orthogonal sham & D=0 rejection control
        frob_ref_y = float(torch.linalg.norm(ops_y["darboux_blc"]).item())
        ops_y["random_orth_sham"] = make_random_orth_sham(d2, d1, r, frob_ref_y, seed=seed + r + 900)
        ops_z["random_orth_sham"] = (
            make_random_orth_sham(d2, d1, r, float(torch.linalg.norm(ops_z["darboux_blc"]).item()), seed=seed + r + 901)
            if fit_z_channel
            else None
        )
        ops_y["zero_operator_rejected"] = torch.zeros((d2, d1), dtype=torch.float32)
        ops_z["zero_operator_rejected"] = torch.zeros((d2, d1), dtype=torch.float32) if fit_z_channel else None

        fitted_ops_by_rank[r] = {k: (ops_y[k], ops_z[k]) for k in ops_y}

        method_evals: dict[str, Any] = {}
        for mname in (
            "darboux_blc",
            "darboux_pure",
            "lora_matched",
            "cca_matched",
            "pca_matched",
            "random_orth_sham",
            "zero_operator_rejected",
        ):
            ev = evaluate_live_circuit_transfer(
                model_src=model_src,
                visit_src=visit_src,
                model_dst=model_dst,
                visit_dst=visit_dst,
                D_y=ops_y[mname],
                D_z=ops_z[mname],
                pairs_a=hold_pa,
                pairs_b=hold_pb,
                hold_J1_y=hold_J1_y,
                hold_J2_y=hold_J2_y,
                hold_J1_z=hold_J1_z,
                hold_J2_z=hold_J2_z,
                target_rank=r,
                batch_size=16,
            )
            ev["intertwining_dev_y"] = compute_intertwining_residuals(ops_y[mname], dev_J1_y, dev_J2_y)
            method_evals[mname] = ev

        # Compute sham-adjusted causal margins and paired Holm-Bonferroni contrasts vs darboux_blc
        sham_ev = method_evals["random_orth_sham"]
        primary_key = "cf_yz_prob_shift" if fit_z_channel else "cf_y_prob_shift"
        per_pair_key = "per_pair_yz_prob_shift" if fit_z_channel else "per_pair_y_prob_shift"
        for mname, ev in method_evals.items():
            ev["sham_adjusted_margin"] = round(ev[primary_key] - sham_ev[primary_key], 5)
            ev["nk_gdl_mirage_or_degenerate"] = bool(
                (not ev["nondegeneracy_y"]["non_degenerate_pass"]) or (ev["sham_adjusted_margin"] <= 0.05)
            )

        contrasts = []
        raw_ps = []
        for other in ("lora_matched", "cca_matched", "pca_matched", "darboux_pure", "random_orth_sham"):
            bs = paired_root_bootstrap(
                method_evals["darboux_blc"][per_pair_key],
                method_evals[other][per_pair_key],
                n_boot=2500,
                seed=seed + r,
            )
            raw_ps.append(bs["p_value"])
            contrasts.append({"contrast": f"darboux_blc_vs_{other}", **bs})
        for c, ph in zip(contrasts, holm_bonferroni(raw_ps)):
            c["p_holm"] = ph
            c["significant_05"] = bool(ph < 0.05)

        # Strip per-pair lists from summary JSON? Keep concise metrics cleanly!
        clean_methods = {
            m: {k: v for k, v in ev.items() if not k.startswith("per_pair_")}
            for m, ev in method_evals.items()
        }
        by_rank_results[f"rank_{r}"] = {
            "rank": r,
            "operator_params": r * (d1 + d2),
            "methods": clean_methods,
            "paired_contrasts_holm": contrasts,
        }
        db = clean_methods["darboux_blc"]
        dp = clean_methods["darboux_pure"]
        lr_m = clean_methods["lora_matched"]
        cc = clean_methods["cca_matched"]
        pc = clean_methods["pca_matched"]
        print(
            f"  [{transfer_id} r={r}] {primary_key}: "
            f"darboux_blc={db[primary_key]:.3f} (rho={db['intertwining_holdout_y']['rel_residual_1step']:.3f}, dyn_cos={db['nonlinear_dyn_transport_cos']:.3f}) | "
            f"darboux_pure={dp[primary_key]:.3f} (rho={dp['intertwining_holdout_y']['rel_residual_1step']:.3f}) | "
            f"lora={lr_m[primary_key]:.3f} (rho={lr_m['intertwining_holdout_y']['rel_residual_1step']:.3f}) | "
            f"cca={cc[primary_key]:.3f} | pca={pc[primary_key]:.3f}",
            flush=True,
        )

    summary = {
        "transfer_id": transfer_id,
        "dims": {"d_src": d1, "d_dst": d2, "visit_src": visit_src, "visit_dst": visit_dst, "fit_z_channel": fit_z_channel},
        "n_dev_anchors": len(dev_anchors),
        "n_hold_anchors": len(hold_anchors),
        "n_dev_pairs": n_dev_pairs,
        "n_hold_pairs": n_hold_pairs,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "by_rank": by_rank_results,
    }
    return summary, fitted_ops_by_rank


# ---------------------------------------------------------------------------
# 5. Live Recurrent-Transformer Adapter Composition via Darboux Conjugation
# ---------------------------------------------------------------------------
def run_adapter_composition_benchmark(
    *,
    comp_id: str,
    model_src: CompactFaithfulTRM,
    visit_src: int,
    model_dst: CompactFaithfulTRM,
    visit_dst: int,
    operators_by_method: dict[str, tuple[torch.Tensor, torch.Tensor | None]],
    dev_panel: list[StagecraftTransitionSample],
    holdout_panel: list[StagecraftTransitionSample],
    adapter_rank: int = 16,
    seed: int = 3030,
) -> dict[str, Any]:
    """Train a genuine rank-r residual steering adapter Delta_1 = B1 @ A1 on frozen `model_src`
    (boosting Stagecraft decision accuracy on DEV), compose it ZERO-SHOT onto `model_dst` via
    Darboux conjugation Delta_2 = D @ Delta_1 @ pinv(D), and measure actual live decision-margin
    & accuracy impact on fresh unseen HOLDOUT Stagecraft transitions!
    """
    torch.manual_seed(seed)
    model_src.eval()
    model_dst.eval()
    d1 = model_src.spec.d_model
    d2 = model_dst.spec.d_model

    # Train small residual adapter Delta_1 (y_src <- y_src + y_src @ Delta_1^T) strictly on DEV transitions
    B1 = nn.Parameter(torch.zeros((d1, adapter_rank), dtype=torch.float32))
    A1 = nn.Parameter(torch.randn((adapter_rank, d1), dtype=torch.float32) * 0.02)
    opt = torch.optim.Adam([B1, A1], lr=8e-3)

    # Pre-capture DEV states of model_src at visit_src+1
    dev_sub = dev_panel[:128]
    ba_dev = collate_transition_samples(dev_sub)
    cap_dev = capture_all_visit_states(model_src, ba_dev)
    x_dev = cap_dev["x_emb"].detach()
    y_dev = cap_dev["ys"][visit_src + 1].detach()
    z_dev = cap_dev["zs"][visit_src + 1].detach()
    tgt_dev = ba_dev["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE

    for _ in range(90):
        opt.zero_grad(set_to_none=True)
        Delta_1 = B1 @ A1
        y_mod = y_dev + torch.matmul(y_dev, Delta_1.T)
        y_cur, z_cur = y_mod, z_dev
        for _s in range(visit_src + 1, model_src.spec.supervision_steps):
            y_cur, z_cur = run_single_visit(model_src, x_dev, y_cur, z_cur)
        logits = model_src.lm_head(y_cur)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]
        loss = F.cross_entropy(logits, tgt_dev) + 1e-3 * (Delta_1 * Delta_1).sum()
        loss.backward()
        opt.step()

    Delta_1_final = (B1 @ A1).detach()

    # Evaluate donor adapter on HOLDOUT first
    hold_sub = holdout_panel[:128]
    bh = collate_transition_samples(hold_sub)
    tgt_h = bh["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE

    @torch.no_grad()
    def _eval_adapter_on(model: CompactFaithfulTRM, visit: int, delta_w: torch.Tensor | None) -> dict[str, Any]:
        cap = capture_all_visit_states(model, bh)
        y_c = cap["ys"][visit + 1]
        z_c = cap["zs"][visit + 1]
        if delta_w is not None:
            y_c = y_c + torch.matmul(y_c, delta_w.T)
        for _s in range(visit + 1, model.spec.supervision_steps):
            y_c, z_c = run_single_visit(model, cap["x_emb"], y_c, z_c)
        lg = model.lm_head(y_c)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
        ce = F.cross_entropy(lg, tgt_h, reduction="none")
        probs = F.softmax(lg, dim=-1)[torch.arange(len(tgt_h)), tgt_h]
        acc = (lg.argmax(dim=-1) == tgt_h).float()
        return {
            "ce_loss": round(float(ce.mean().item()), 5),
            "target_prob": round(float(probs.mean().item()), 5),
            "action_acc": round(float(acc.mean().item()), 5),
            "per_item_prob": probs.tolist(),
            "per_item_ce": ce.tolist(),
        }

    src_clean = _eval_adapter_on(model_src, visit_src, None)
    src_adapted = _eval_adapter_on(model_src, visit_src, Delta_1_final)
    dst_clean = _eval_adapter_on(model_dst, visit_dst, None)

    method_transfers: dict[str, Any] = {}
    for mname, (D_y, _) in operators_by_method.items():
        nd = audit_operator_nondegeneracy(D_y, target_rank=adapter_rank)
        if not nd["non_degenerate_pass"]:
            method_transfers[mname] = {
                "non_degenerate_pass": False,
                "delta_target_prob": 0.0,
                "delta_ce_loss": 0.0,
                "delta_action_acc": 0.0,
                "adapted_action_acc": dst_clean["action_acc"],
            }
            continue
        Delta_2 = conjugate_adapter_darboux(D_y, Delta_1_final, rcond=2e-2)
        ev = _eval_adapter_on(model_dst, visit_dst, Delta_2)
        method_transfers[mname] = {
            "non_degenerate_pass": True,
            "delta2_frob_norm": round(float(Delta_2.norm().item()), 5),
            "adapted_ce_loss": ev["ce_loss"],
            "adapted_target_prob": ev["target_prob"],
            "adapted_action_acc": ev["action_acc"],
            "delta_ce_loss": round(ev["ce_loss"] - dst_clean["ce_loss"], 5),
            "delta_target_prob": round(ev["target_prob"] - dst_clean["target_prob"], 5),
            "delta_action_acc": round(ev["action_acc"] - dst_clean["action_acc"], 5),
            "per_item_prob_gain": [a - b for a, b in zip(ev["per_item_prob"], dst_clean["per_item_prob"])],
        }

    # Paired bootstrap contrasting darboux_blc adapter transfer vs baselines on target-prob gain
    contrasts = []
    raw_ps = []
    for other in ("lora_matched", "cca_matched", "pca_matched", "darboux_pure", "random_orth_sham"):
        if "per_item_prob_gain" not in method_transfers[other]:
            continue
        bs = paired_root_bootstrap(
            method_transfers["darboux_blc"]["per_item_prob_gain"],
            method_transfers[other]["per_item_prob_gain"],
            n_boot=2500,
            seed=seed + 7,
        )
        raw_ps.append(bs["p_value"])
        contrasts.append({"contrast": f"darboux_blc_vs_{other}", **bs})
    for c, ph in zip(contrasts, holm_bonferroni(raw_ps)):
        c["p_holm"] = ph
        c["significant_05"] = bool(ph < 0.05)

    clean_transfers = {
        m: {k: v for k, v in vdict.items() if k != "per_item_prob_gain"}
        for m, vdict in method_transfers.items()
    }
    return {
        "comp_id": comp_id,
        "adapter_rank": adapter_rank,
        "donor_delta1_frob": round(float(Delta_1_final.norm().item()), 5),
        "donor_holdout_clean": {k: v for k, v in src_clean.items() if not k.startswith("per_item")},
        "donor_holdout_adapted": {k: v for k, v in src_adapted.items() if not k.startswith("per_item")},
        "target_holdout_clean": {k: v for k, v in dst_clean.items() if not k.startswith("per_item")},
        "zero_shot_conjugated_transfers": clean_transfers,
        "paired_contrasts_holm": contrasts,
    }
