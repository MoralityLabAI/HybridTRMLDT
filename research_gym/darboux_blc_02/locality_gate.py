"""Regime 1: Per-Layer / Per-Visit / Multi-Visit JVP Energy Curves, Live Subspace Causal
Retention Ablations, Preregistered Locality Capacity Gate, and Gated vs Global Transport.

Operates strictly CPU-only (0 MiB GPU VRAM, 4 threads, < 5 GiB hard RAM cap), zero sealed access.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.darboux_blc.operators import (
    audit_operator_nondegeneracy,
    compute_intertwining_residuals,
    fit_darboux_blc,
    fit_darboux_pure,
    fit_lora_matched,
    fit_pca_matched,
    make_random_orth_sham,
)
from research_gym.darboux_blc.trm_intertwining import (
    build_counterfactual_pairs,
    capture_all_visit_states,
    run_single_visit,
    select_diverse_anchors,
)
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM
from research_gym.stagecraft_trm_compact.trajectory_env import (
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    StagecraftTransitionSample,
    collate_transition_samples,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import holm_bonferroni, paired_root_bootstrap

POS_CTRL = (0, 1, 2, 3, 4, 7, 10, 13, 16, 19)
RANKS_AUDITED = (4, 8, 16, 32, 64)

# Preregistered Locality Capacity Gate thresholds (frozen in PREREGISTRATION.json before execution)
GATE_RANK = 16
GATE_MIN_E_CAUSAL = 0.70
GATE_MIN_LIVE_MARGIN = 0.25


def _pool_ctrl(t: torch.Tensor) -> torch.Tensor:
    """Shared token-pooled state readout matching DARBOUX-BLC-01."""
    idx = torch.tensor(POS_CTRL, dtype=torch.long, device=t.device)
    return 0.5 * t[:, 0, :] + 0.5 * t[:, idx, :].mean(dim=1)


def _action_readout_matrix(model: CompactFaithfulTRM) -> torch.Tensor:
    return model.lm_head.weight[TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].detach().float()


def _spectral_energy_curve(svals: torch.Tensor, ranks: tuple[int, ...] = RANKS_AUDITED) -> dict[str, Any]:
    s2 = (svals.detach().double() ** 2).clamp_min(0.0)
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return {
            "frob_norm": 0.0,
            "effective_rank": 0.0,
            "by_rank": {f"r{r}": 0.0 for r in ranks},
        }
    p = (s2 / tot).clamp_min(1e-15)
    erank = float(math.exp(float(-(p * torch.log(p)).sum().item())))
    by_r = {f"r{r}": round(float(p[: min(r, len(p))].sum().item()), 5) for r in ranks}
    return {
        "frob_norm": round(math.sqrt(tot), 5),
        "effective_rank": round(erank, 3),
        "by_rank": by_r,
    }


def _fit_pca_basis(X: torch.Tensor, max_rank: int = 64) -> torch.Tensor:
    """Fit orthonormal static activation PCA basis Q in R^{d x r} strictly on DEV states."""
    xf = X.detach().to(dtype=torch.float64)
    xc = xf - xf.mean(dim=0, keepdim=True)
    _, _, vt = torch.linalg.svd(xc, full_matrices=False)
    r = min(max_rank, vt.shape[0], vt.shape[1])
    return vt[:r, :].T.to(dtype=torch.float32)  # [d, r]


# ---------------------------------------------------------------------------
# 1. Unified Scope Descriptor across Per-Layer, Per-Visit, and Multi-Visit Depth
# ---------------------------------------------------------------------------
SCOPE_SPECS: list[dict[str, Any]] = [
    {"scope_id": "L0_1blk", "kind": "layer_block", "eff_layers": 1, "visit_anchor": 1, "k_visits": 0, "label": "L0 Block (1L)"},
    {"scope_id": "L1_1blk", "kind": "layer_block", "eff_layers": 1, "visit_anchor": 1, "k_visits": 0, "label": "L1 Block (1L)"},
    {"scope_id": "Core_2blk", "kind": "core_2blk", "eff_layers": 2, "visit_anchor": 1, "k_visits": 0, "label": "2L Core (2L)"},
    {"scope_id": "V0_1vis", "kind": "x_to_kvis", "eff_layers": 6, "visit_anchor": 0, "k_visits": 1, "label": "V0 Single Visit (6L)"},
    {"scope_id": "V1_1vis", "kind": "y_kvis", "eff_layers": 6, "visit_anchor": 1, "k_visits": 1, "label": "V1 Single Visit (6L)"},
    {"scope_id": "V2_1vis", "kind": "y_kvis", "eff_layers": 6, "visit_anchor": 2, "k_visits": 1, "label": "V2 Single Visit (6L)"},
    {"scope_id": "V3_1vis", "kind": "y_kvis", "eff_layers": 6, "visit_anchor": 3, "k_visits": 1, "label": "V3 Single Visit (6L)"},
    {"scope_id": "V2_2vis", "kind": "y_kvis", "eff_layers": 12, "visit_anchor": 2, "k_visits": 2, "label": "V2->V4 2-Visit (12L)"},
    {"scope_id": "V1_3vis", "kind": "y_kvis", "eff_layers": 18, "visit_anchor": 1, "k_visits": 3, "label": "V1->V4 3-Visit (18L)"},
    {"scope_id": "V0_4vis_global", "kind": "x_to_kvis", "eff_layers": 24, "visit_anchor": 0, "k_visits": 4, "label": "Global 4-Visit (24L)"},
    {"scope_id": "V0_6vis_global", "kind": "x_to_kvis", "eff_layers": 36, "visit_anchor": 0, "k_visits": 6, "label": "Global 6-Visit (36L)"},
]


def _ensure_v1_inner_cache(model: CompactFaithfulTRM, cap: dict[str, Any]) -> None:
    """Cache V1 inner-loop state z1_inner and L0 output h_mid ONCE on cap (zero redundant passes)."""
    if "z1_inner" in cap:
        return
    with torch.no_grad():
        x_emb = cap["x_emb"]
        y1 = cap["ys"][1]
        z_cur = cap["zs"][1]
        for _ in range(model.spec.n_inner):
            z_cur = model.net(x_emb + y1 + z_cur)
        cap["z1_inner"] = z_cur.detach()
        cap["h_in_v1"] = (y1 + z_cur).detach()
        cap["h_mid_v1"] = model.net.blocks[0](cap["h_in_v1"]).detach()


def _scope_forward_and_continuation(
    model: CompactFaithfulTRM,
    cap: dict[str, Any],
    scope_id: str,
    dh: torch.Tensor,
    *,
    need_logits: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Given base capture `cap` (batch B) and input perturbation `dh` ([B, L, d]), return:
       (scope_out_state [B, L, d], final_action_logits [B, 27] or None if need_logits=False)
    with full autograd support when gradients are enabled!
    """
    x_emb = cap["x_emb"]
    B = dh.shape[0]
    if x_emb.shape[0] == 1 and B > 1:
        x_emb = x_emb.expand(B, -1, -1)

    def _expand(t: torch.Tensor) -> torch.Tensor:
        return t.expand(B, -1, -1) if (t.shape[0] == 1 and B > 1) else t

    def _tail_visits(y_cur: torch.Tensor, z_cur: torch.Tensor, start_visit: int) -> torch.Tensor:
        for _s in range(start_visit, model.spec.supervision_steps):
            y_cur, z_cur = run_single_visit(model, x_emb, y_cur, z_cur)
        return model.lm_head(y_cur)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]

    if scope_id == "L0_1blk":
        _ensure_v1_inner_cache(model, cap)
        h_in = _expand(cap["h_in_v1"]) + dh
        h_mid = model.net.blocks[0](h_in)
        if not need_logits:
            return h_mid, None
        y2 = model.net.out_norm(model.net.blocks[1](h_mid))
        return h_mid, _tail_visits(y2, _expand(cap["z1_inner"]), 2)

    if scope_id == "L1_1blk":
        _ensure_v1_inner_cache(model, cap)
        h_mid = _expand(cap["h_mid_v1"]) + dh
        y2 = model.net.out_norm(model.net.blocks[1](h_mid))
        if not need_logits:
            return y2, None
        return y2, _tail_visits(y2, _expand(cap["z1_inner"]), 2)

    if scope_id == "Core_2blk":
        _ensure_v1_inner_cache(model, cap)
        y2 = model.net(_expand(cap["h_in_v1"]) + dh)
        if not need_logits:
            return y2, None
        return y2, _tail_visits(y2, _expand(cap["z1_inner"]), 2)

    if scope_id in ("V0_1vis", "V0_4vis_global", "V0_6vis_global"):
        k_vis = {"V0_1vis": 1, "V0_4vis_global": 4, "V0_6vis_global": 6}[scope_id]
        y_cur = _expand(cap["ys"][0])
        z_cur = _expand(cap["zs"][0])
        x_pert = x_emb + dh
        for _ in range(k_vis):
            y_cur, z_cur = run_single_visit(model, x_pert, y_cur, z_cur)
        if not need_logits:
            return y_cur, None
        if k_vis < model.spec.supervision_steps:
            y_fin, z_fin = y_cur, z_cur
            for _ in range(k_vis, model.spec.supervision_steps):
                y_fin, z_fin = run_single_visit(model, x_pert, y_fin, z_fin)
            logits = model.lm_head(y_fin)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]
        else:
            logits = model.lm_head(y_cur)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]
        return y_cur, logits

    # Visit-indexed y-channel scopes: V1_1vis, V2_1vis, V3_1vis, V2_2vis, V1_3vis
    spec_map = {
        "V1_1vis": (1, 1),
        "V2_1vis": (2, 1),
        "V3_1vis": (3, 1),
        "V2_2vis": (2, 2),
        "V1_3vis": (1, 3),
    }
    sv, kv = spec_map[scope_id]
    y_cur = _expand(cap["ys"][sv]) + dh
    z_cur = _expand(cap["zs"][sv])
    for _ in range(kv):
        y_cur, z_cur = run_single_visit(model, x_emb, y_cur, z_cur)
    if not need_logits:
        return y_cur, None
    logits = _tail_visits(y_cur, z_cur, sv + kv)
    return y_cur, logits


@torch.no_grad()
def _capture_scope_in_out_states(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    scope_id: str,
    batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Capture pooled input & output states [N, d] for `scope_id` across `panel`."""
    ins: list[torch.Tensor] = []
    outs: list[torch.Tensor] = []
    for i in range(0, len(panel), batch_size):
        b = collate_transition_samples(panel[i : i + batch_size])
        cap = capture_all_visit_states(model, b)
        x_emb = cap["x_emb"]
        B, L, d = x_emb.shape
        zero_dh = torch.zeros((B, L, d), dtype=torch.float32)

        if scope_id in ("L0_1blk", "Core_2blk"):
            _ensure_v1_inner_cache(model, cap)
            h_in = cap["h_in_v1"]
        elif scope_id == "L1_1blk":
            _ensure_v1_inner_cache(model, cap)
            h_in = cap["h_mid_v1"]
        elif scope_id in ("V0_1vis", "V0_4vis_global", "V0_6vis_global"):
            h_in = x_emb
        else:
            sv = {"V1_1vis": 1, "V2_1vis": 2, "V3_1vis": 3, "V2_2vis": 2, "V1_3vis": 1}[scope_id]
            h_in = cap["ys"][sv]

        h_out, _ = _scope_forward_and_continuation(model, cap, scope_id, zero_dh, need_logits=False)
        ins.append(_pool_ctrl(h_in))
        outs.append(_pool_ctrl(h_out))
    return torch.cat(ins, dim=0), torch.cat(outs, dim=0)


def extract_exact_causal_vjp_jacobian(
    model: CompactFaithfulTRM,
    samp: StagecraftTransitionSample,
    scope_id: str,
) -> torch.Tensor:
    """Exact reverse-mode VJP of the 27-class action logit continuation w.r.t. token-shared dh in R^d!

    Computes all 27 Jacobian rows in ONE single batched forward+backward pass via diagonal batching
    (`delta` shape [27, 1, d], `loss = logits.diagonal().sum()`), with frozen model weights so zero
    weight gradients are computed!
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    b = collate_transition_samples([samp])
    with torch.no_grad():
        cap = capture_all_visit_states(model, b)
        _ensure_v1_inner_cache(model, cap)
    d = model.spec.d_model
    L = b["input_ids"].shape[1]
    n_act = TOK_ACT_DECIDE_UNSAT - TOK_ACT_ASSIGN_BASE + 1  # 27

    delta = torch.zeros((n_act, 1, d), dtype=torch.float32, requires_grad=True)
    dh = delta.expand(n_act, L, d)
    _, logits = _scope_forward_and_continuation(model, cap, scope_id, dh, need_logits=True)
    assert logits is not None
    # Batch element c depends strictly on delta[c], so d(sum_c logits[c,c])/d(delta[c]) == exact row c!
    diag_sum = logits.diagonal().sum()
    g = torch.autograd.grad(diag_sum, delta, retain_graph=False, create_graph=False)[0]
    return g[:, 0, :].detach().clone()  # [27, d]


@torch.no_grad()
def extract_probe_jvp_matrix(
    model: CompactFaithfulTRM,
    samp: StagecraftTransitionSample,
    scope_id: str,
    Q_in: torch.Tensor,
    *,
    eps: float = 1e-3,
    col_chunk: int = 32,
) -> torch.Tensor:
    """Compute exact directional JVP matrix Y = J_scope @ Q_in in R^{d x k} (zero tail continuation)."""
    model.eval()
    b = collate_transition_samples([samp])
    cap = capture_all_visit_states(model, b)
    _ensure_v1_inner_cache(model, cap)
    d, k = Q_in.shape
    L = b["input_ids"].shape[1]

    base_out, _ = _scope_forward_and_continuation(model, cap, scope_id, torch.zeros((1, L, d)), need_logits=False)
    base_vec = _pool_ctrl(base_out)  # [1, d]

    Y = torch.zeros((d, k), dtype=torch.float32)
    Qt = Q_in.T.contiguous()  # [k, d]
    for st in range(0, k, col_chunk):
        en = min(k, st + col_chunk)
        m = en - st
        dh = (eps * Qt[st:en]).unsqueeze(1).expand(m, L, d)
        out_p, _ = _scope_forward_and_continuation(model, cap, scope_id, dh, need_logits=False)
        resp = (_pool_ctrl(out_p) - base_vec) / eps  # [m, d]
        Y[:, st:en] = resp.T
    return Y


@torch.no_grad()
def evaluate_live_subspace_causal_retention(
    model: CompactFaithfulTRM,
    scope_id: str,
    pairs_a: list[StagecraftTransitionSample],
    pairs_b: list[StagecraftTransitionSample],
    bases_by_name: dict[str, torch.Tensor],  # each [d, max_r] orthonormal columns
    ranks: tuple[int, ...] = RANKS_AUDITED,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Directly test whether a small rank-r subspace actually carries the LIVE nonlinear causal effect!

    Injects full counterfactual perturbation dh_full = h(s_B) - h(s_A) vs rank-r projected
    perturbation dh_r = (U_r U_r^T) dh_full at `scope_id`'s input and measures retained target-action
    probability shift & exact action-flip retention on fresh unseen Stagecraft counterfactual pairs.
    """
    model.eval()
    n = len(pairs_a)
    d = model.spec.d_model

    # Pre-capture base states and counterfactual input perturbations
    caps_a: list[dict[str, Any]] = []
    dhs_full: list[torch.Tensor] = []
    tgt_b_all: list[torch.Tensor] = []
    base_prob_b: list[float] = []
    full_prob_b: list[float] = []
    full_flips: list[int] = []

    def _get_scope_in(cap: dict[str, Any]) -> torch.Tensor:
        if scope_id in ("L0_1blk", "Core_2blk"):
            _ensure_v1_inner_cache(model, cap)
            return cap["h_in_v1"]
        if scope_id == "L1_1blk":
            _ensure_v1_inner_cache(model, cap)
            return cap["h_mid_v1"]
        if scope_id in ("V0_1vis", "V0_4vis_global", "V0_6vis_global"):
            return cap["x_emb"]
        sv = {"V1_1vis": 1, "V2_1vis": 2, "V3_1vis": 3, "V2_2vis": 2, "V1_3vis": 1}[scope_id]
        return cap["ys"][sv]

    for i in range(0, n, batch_size):
        ba = collate_transition_samples(pairs_a[i : i + batch_size])
        bb = collate_transition_samples(pairs_b[i : i + batch_size])
        ca = capture_all_visit_states(model, ba)
        cb = capture_all_visit_states(model, bb)
        h_a = _get_scope_in(ca)
        h_b = _get_scope_in(cb)
        dh_full = h_b - h_a  # [m, L, d]
        tgt_b = bb["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE

        _, lg_clean = _scope_forward_and_continuation(model, ca, scope_id, torch.zeros_like(dh_full))
        _, lg_full = _scope_forward_and_continuation(model, ca, scope_id, dh_full)
        idx_m = torch.arange(len(tgt_b))
        p_clean = F.softmax(lg_clean.float(), dim=-1)[idx_m, tgt_b]
        p_full = F.softmax(lg_full.float(), dim=-1)[idx_m, tgt_b]
        fl_full = (lg_full.argmax(dim=-1) == tgt_b).int()

        caps_a.append(ca)
        dhs_full.append(dh_full)
        tgt_b_all.append(tgt_b)
        base_prob_b.extend(p_clean.tolist())
        full_prob_b.extend(p_full.tolist())
        full_flips.extend(fl_full.tolist())

    full_shift = float(np.mean([f - c for f, c in zip(full_prob_b, base_prob_b)]))
    full_flip_rate = float(np.mean(full_flips))

    curves: dict[str, dict[str, Any]] = {}
    for bname, U_full in bases_by_name.items():
        by_r: dict[str, Any] = {}
        for r in ranks:
            r_eff = min(r, U_full.shape[1])
            Ur = U_full[:, :r_eff].to(dtype=torch.float32)  # [d, r]
            shifts: list[float] = []
            flips: list[int] = []
            offset = 0
            for ca, dh_full, tgt_b in zip(caps_a, dhs_full, tgt_b_all):
                m = len(tgt_b)
                # Project perturbation onto top-r subspace U_r across every token position
                dh_proj = (dh_full @ Ur) @ Ur.T
                _, lg_p = _scope_forward_and_continuation(model, ca, scope_id, dh_proj)
                p_p = F.softmax(lg_p.float(), dim=-1)[torch.arange(m), tgt_b].tolist()
                fl_p = (lg_p.argmax(dim=-1) == tgt_b).int().tolist()
                for j in range(m):
                    shifts.append(p_p[j] - base_prob_b[offset + j])
                    flips.append(fl_p[j])
                offset += m
            mean_shift = float(np.mean(shifts))
            ret_ratio = mean_shift / max(full_shift, 1e-6) if full_shift > 1e-4 else 0.0
            by_r[f"r{r}"] = {
                "prob_shift": round(mean_shift, 5),
                "retention_ratio": round(ret_ratio, 5),
                "flip_acc": round(float(np.mean(flips)), 5),
                "per_pair_shift": shifts,
            }
        curves[bname] = by_r

    return {
        "scope_id": scope_id,
        "n_pairs": n,
        "full_cf_prob_shift": round(full_shift, 5),
        "full_cf_flip_acc": round(full_flip_rate, 5),
        "curves": curves,
    }


# ---------------------------------------------------------------------------
# 2. Full Regime 1 Runner: Locality Energy Curves + Capacity Gate + Gated vs Global D
# ---------------------------------------------------------------------------
def _fit_d_adapter_style_pca_intertwiner(
    J1_proj: list[torch.Tensor],
    J2_proj: list[torch.Tensor],
    *,
    Q1: torch.Tensor,
    Q2: torch.Tensor,
    rank: int,
    steps: int = 180,
) -> torch.Tensor:
    """D-ADAPTER-01 style global rank-k intertwiner inside frozen-base PCA probe basis:
    minimizes ||D J1_proj - J2_proj D||_F^2 with Burg noncollapse barrier on D in R^{k x k},
    then lifts back to ambient space as Q2 @ D @ Q1^T.
    """
    k = min(rank, Q1.shape[1], Q2.shape[1])
    J1_np = np.stack([j[:k, :k].detach().cpu().numpy().astype(np.float64) for j in J1_proj], axis=0)
    J2_np = np.stack([j[:k, :k].detach().cpu().numpy().astype(np.float64) for j in J2_proj], axis=0)
    scale = 0.5 * float(np.sum(J1_np * J1_np) + np.sum(J2_np * J2_np)) + 1e-12
    D = np.eye(k, dtype=np.float64)
    m = np.zeros_like(D)
    v = np.zeros_like(D)
    for t in range(1, steps + 1):
        R = np.einsum("ij,njl->nil", D, J1_np) - np.einsum("nij,jl->nil", J2_np, D)
        g_int = (2.0 / scale) * (np.einsum("nil,njl->ij", R, J1_np) - np.einsum("nji,njl->il", J2_np, R))
        u, s, vt = np.linalg.svd(D, full_matrices=False)
        s_safe = np.maximum(s, 1e-5)
        g_nc = (2.0 / float(k)) * ((u * (s_safe - 1.0 / s_safe)[None, :]) @ vt)
        g = g_int + 0.05 * g_nc
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * (g * g)
        lr = 0.05 * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (t - 1) / steps)))
        D = D - lr * (m / (1.0 - 0.9**t)) / (np.sqrt(v / (1.0 - 0.999**t)) + 1e-8)
        u2, s2, vt2 = np.linalg.svd(D, full_matrices=False)
        rms = float(np.sqrt(np.mean(s2 * s2))) + 1e-12
        s_p = np.clip(s2 / rms, 0.5, 2.0)
        D = (u2 * s_p[None, :]) @ vt2
    D_t = torch.from_numpy(D.astype(np.float32))
    return (Q2[:, :k] @ D_t @ Q1[:, :k].T).to(dtype=torch.float32)


def run_regime1_locality_capacity_gate(
    model_5m: CompactFaithfulTRM,
    model_mag2x: CompactFaithfulTRM,
    dev_panel: list[StagecraftTransitionSample],
    holdout_panel: list[StagecraftTransitionSample],
    *,
    n_anchors: int = 4,
    n_dev_pairs: int = 48,
    n_hold_pairs: int = 64,
    seed: int = 2027,
) -> dict[str, Any]:
    """Run Regime 1:
      Part 1A: Full depth-ladder JVP energy curves (E_PCA_probe, E_raw_probe, E_causal_VJP)
               AND live nonlinear counterfactual subspace retention across all 11 scopes (1L -> 36L).
      Part 1B: Evaluate preregistered Locality Capacity Gate G(scope, r=16) strictly on DEV.
      Part 1C: Prospective held-out transport validation on 2 gate-passing local scopes vs
               2 deeper / global scopes (including D-ADAPTER-01 style PCA global D AND
               coordinate-rotated shuffled_dir_d killer control!).
    """
    t0 = time.perf_counter()
    dev_anchors = select_diverse_anchors(dev_panel, n_anchors=n_anchors, seed=seed + 11)
    dev_pa, dev_pb = build_counterfactual_pairs(dev_panel, n_pairs=n_dev_pairs, seed=seed + 21)
    hold_pa, hold_pb = build_counterfactual_pairs(holdout_panel, n_pairs=n_hold_pairs, seed=seed + 31)

    d = model_5m.spec.d_model
    g_rand = torch.Generator().manual_seed(seed + 99)
    Q_rand, _ = torch.linalg.qr(torch.randn((d, 64), generator=g_rand))

    # ------------------------------------------------------------------
    # Part 1A & 1B: Per-Layer / Per-Visit / Multi-Visit Depth Ladder
    # ------------------------------------------------------------------
    print("\n=== REGIME 1A: PER-LAYER / PER-VISIT / MULTI-VISIT JVP ENERGY & CAUSAL RETENTION LADDER ===", flush=True)
    scope_reports: list[dict[str, Any]] = []
    cached_bases: dict[str, dict[str, torch.Tensor]] = {}
    cached_dev_states: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    for sp in SCOPE_SPECS:
        sid = sp["scope_id"]
        ts = time.perf_counter()

        # 1. Static DEV activation PCA bases (Q_in, Q_out)
        X_in_dev, X_out_dev = _capture_scope_in_out_states(model_5m, dev_panel[:96], sid)
        cached_dev_states[sid] = (X_in_dev, X_out_dev)
        Q_in = _fit_pca_basis(X_in_dev, max_rank=64)
        Q_out = _fit_pca_basis(X_out_dev, max_rank=64)

        # Static activation PCA variance curve
        xc = X_in_dev.double() - X_in_dev.double().mean(dim=0, keepdim=True)
        act_pca_curve = _spectral_energy_curve(torch.linalg.svdvals(xc))

        # 2. Exact reverse-mode BLC causal VJP Jacobian J_causal in R^{27 x d} across DEV anchors
        J_causal_list = [extract_exact_causal_vjp_jacobian(model_5m, a, sid) for a in dev_anchors[:3]]
        J_causal_stack = torch.cat(J_causal_list, dim=0)  # [27*m, d]
        _, s_c_stack, vt_c_stack = torch.linalg.svd(J_causal_stack.double(), full_matrices=False)
        U_blc = vt_c_stack[: min(64, vt_c_stack.shape[0]), :].T.to(dtype=torch.float32)

        # Average per-anchor causal energy curve (matches per-trace energy expectation)
        per_anc_causal_r = {f"r{r}": [] for r in RANKS_AUDITED}
        per_anc_er_c = []
        for jc in J_causal_list:
            ec = _spectral_energy_curve(torch.linalg.svdvals(jc))
            per_anc_er_c.append(ec["effective_rank"])
            for r in RANKS_AUDITED:
                per_anc_causal_r[f"r{r}"].append(ec["by_rank"][f"r{r}"])
        causal_energy_mean = {k: round(float(np.mean(v)), 5) for k, v in per_anc_causal_r.items()}
        causal_erank_mean = round(float(np.mean(per_anc_er_c)), 3)

        # 3. Exact D-ADAPTER-01 PCA-probe JVP energy capture ||Q_out^T (J Q_in)||_F^2 / ||J Q_in||_F^2
        n_probe_anc = 2
        Y_probes = [extract_probe_jvp_matrix(model_5m, a, sid, Q_in) for a in dev_anchors[:n_probe_anc]]
        pca_probe_capture: dict[str, float] = {}
        raw_probe_svd_energy: dict[str, float] = {}
        for r in RANKS_AUDITED:
            caps_r = []
            svds_r = []
            Qor = Q_out[:, :r]
            for Y in Y_probes:
                Yr = Y[:, :r]
                num = float(((Qor.T @ Yr) ** 2).sum().item())
                den = float((Yr ** 2).sum().item()) + 1e-12
                caps_r.append(num / den)
                sv = torch.linalg.svdvals(Y)
                s2 = (sv ** 2) / ((sv ** 2).sum() + 1e-12)
                svds_r.append(float(s2[: min(r, len(s2))].sum().item()))
            pca_probe_capture[f"r{r}"] = round(float(np.mean(caps_r)), 5)
            raw_probe_svd_energy[f"r{r}"] = round(float(np.mean(svds_r)), 5)

        # Raw JVP right-singular basis inside Q_in span
        Y_stack = torch.cat(Y_probes, dim=0).double()  # [d*n, 64]
        _, _, vt_y = torch.linalg.svd(Y_stack, full_matrices=False)
        U_jvp_raw = (Q_in.double() @ vt_y.T).to(dtype=torch.float32)

        bases = {
            "blc_causal_vjp": U_blc,
            "static_act_pca": Q_in,
            "raw_jvp_pca": U_jvp_raw,
            "random_orth_sham": Q_rand,
        }
        cached_bases[sid] = bases

        # 4. Live nonlinear counterfactual causal retention on DEV (for Gate!) & fresh HOLDOUT (validation!)
        dev_live = evaluate_live_subspace_causal_retention(model_5m, sid, dev_pa[:16], dev_pb[:16], bases, ranks=(16, 32), batch_size=16)
        hold_live = evaluate_live_subspace_causal_retention(model_5m, sid, hold_pa[:24], hold_pb[:24], bases, ranks=(16, 32), batch_size=24)

        e_causal_16 = causal_energy_mean[f"r{GATE_RANK}"]
        dev_ret_blc_16 = dev_live["curves"]["blc_causal_vjp"][f"r{GATE_RANK}"]["retention_ratio"]
        dev_ret_pca_16 = dev_live["curves"]["static_act_pca"][f"r{GATE_RANK}"]["retention_ratio"]
        dev_ret_rand_16 = dev_live["curves"]["random_orth_sham"][f"r{GATE_RANK}"]["retention_ratio"]
        dev_margin_16 = round(dev_ret_blc_16 - dev_ret_rand_16, 5)
        gate_pass = bool((e_causal_16 >= GATE_MIN_E_CAUSAL) and (dev_margin_16 >= GATE_MIN_LIVE_MARGIN))

        hold_ret_blc_16 = hold_live["curves"]["blc_causal_vjp"][f"r{GATE_RANK}"]["retention_ratio"]
        hold_ret_pca_16 = hold_live["curves"]["static_act_pca"][f"r{GATE_RANK}"]["retention_ratio"]
        hold_ret_rand_16 = hold_live["curves"]["random_orth_sham"][f"r{GATE_RANK}"]["retention_ratio"]

        # Strip per-pair lists before JSON serialization
        def _strip(ld: dict[str, Any]) -> dict[str, Any]:
            return {
                "scope_id": ld["scope_id"],
                "n_pairs": ld["n_pairs"],
                "full_cf_prob_shift": ld["full_cf_prob_shift"],
                "full_cf_flip_acc": ld["full_cf_flip_acc"],
                "curves": {
                    bn: {rk: {k: v for k, v in rv.items() if k != "per_pair_shift"} for rk, rv in bc.items()}
                    for bn, bc in ld["curves"].items()
                },
            }

        rec = {
            **sp,
            "act_pca_energy": act_pca_curve,
            "pca_probe_jvp_capture": pca_probe_capture,
            "raw_probe_svd_energy": raw_probe_svd_energy,
            "blc_causal_vjp_energy": causal_energy_mean,
            "blc_causal_erank": causal_erank_mean,
            "dev_live_retention": _strip(dev_live),
            "holdout_live_retention": _strip(hold_live),
            "capacity_gate_r16": {
                "E_causal_r16": e_causal_16,
                "E_pca_probe_r16": pca_probe_capture["r16"],
                "dev_live_ret_blc_r16": dev_ret_blc_16,
                "dev_live_ret_pca_r16": dev_ret_pca_16,
                "dev_live_ret_rand_r16": dev_ret_rand_16,
                "dev_live_margin_over_rand": dev_margin_16,
                "holdout_live_ret_blc_r16": hold_ret_blc_16,
                "holdout_live_ret_pca_r16": hold_ret_pca_16,
                "holdout_live_ret_rand_r16": hold_ret_rand_16,
                "gate_pass": gate_pass,
            },
            "wall_s": round(time.perf_counter() - ts, 2),
        }
        scope_reports.append(rec)
        print(
            f"  [{sid:14s} | {sp['eff_layers']:2d}L] E_pca_probe(16)={pca_probe_capture['r16']:.3f} "
            f"| E_causal(16)={e_causal_16:.3f} (er={causal_erank_mean:4.1f}) "
            f"| LiveRet_BLC(16) dev={dev_ret_blc_16:.3f} hold={hold_ret_blc_16:.3f} "
            f"(PCA={hold_ret_pca_16:.3f}, rand={hold_ret_rand_16:.3f}) "
            f"| GATE={'PASS' if gate_pass else 'FAIL'} ({rec['wall_s']:.1f}s)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Part 1C: Prospective Gate Validation — Local vs Global Transport + Shuffled-Dir Control
    # ------------------------------------------------------------------
    print("\n=== REGIME 1C: PROSPECTIVE GATED LOCAL vs UNGATED GLOBAL TRANSPORT (+ SHUFFLED_DIR_D) ===", flush=True)
    # Compare 3 concrete transfer regimes at matched rank r=16:
    #   1. local_L0_to_L1 (1L -> 1L inside V1 core)
    #   2. local_V1_to_V2 (6L -> 6L single-visit recurrent step, 5M)
    #   3. deep_global_4vis_5m_to_mag2x (24L full 4-visit stack: 5M -> Mag 2x rectangular 448->320!)
    # On each, compare:
    #   - darboux_blc (BLC-anchored local/global transport)
    #   - d_adapter_pca_global_d (D-ADAPTER-01 style Q2 D Q1^T fitted inside static PCA probe basis)
    #   - shuffled_dir_d (coordinate-rotated R J2 R^T control before fitting darboux_blc!)
    #   - lora_matched (static supervised rank-16)
    #   - pca_matched (static PCA Procrustes rank-16)
    #   - darboux_pure (unanchored spectral Darboux)
    #   - random_orth_sham & zero_operator_rejected
    transfer_specs = [
        ("local_L0_to_L1_1L", model_5m, "L0_1blk", model_5m, "L1_1blk"),
        ("local_V1_to_V2_6L", model_5m, "V1_1vis", model_5m, "V2_1vis"),
        ("global_4vis_24L_5m_to_mag2x", model_5m, "V0_4vis_global", model_mag2x, "V0_4vis_global"),
    ]
    gate_lookup = {r["scope_id"]: r["capacity_gate_r16"] for r in scope_reports}
    transport_validations: list[dict[str, Any]] = []

    for tid, m_src, sid_src, m_dst, sid_dst in transfer_specs:
        tt = time.perf_counter()
        d1, d2 = m_src.spec.d_model, m_dst.spec.d_model
        W_out2 = _action_readout_matrix(m_dst)
        r = GATE_RANK

        # Capture paired DEV states & counterfactual deltas
        X1_dev, _ = _capture_scope_in_out_states(m_src, dev_panel[:96], sid_src)
        X2_dev, _ = _capture_scope_in_out_states(m_dst, dev_panel[:96], sid_dst)
        X1_a, _ = _capture_scope_in_out_states(m_src, dev_pa, sid_src)
        X1_b, _ = _capture_scope_in_out_states(m_src, dev_pb, sid_src)
        X2_a, _ = _capture_scope_in_out_states(m_dst, dev_pa, sid_dst)
        X2_b, _ = _capture_scope_in_out_states(m_dst, dev_pb, sid_dst)
        dX1_dev = X1_b - X1_a
        dX2_dev = X2_b - X2_a

        Q1_pca = _fit_pca_basis(X1_dev, max_rank=64)
        Q2_pca = _fit_pca_basis(X2_dev, max_rank=64)

        # Extract exact probe-projected Jacobians J_proj = Q^T J Q (for D-ADAPTER-01 style global D)
        # AND full-rank-64 subspace-embedded Jacobians J_hat = Y @ Q^T (fast O(64) probes instead of 448!)
        # Wait: for 1L and 6L we can extract exact full d x d Jacobians on 2 DEV + 2 HOLD anchors,
        # and for 24L global we extract exact 64-dim PCA+BLC joint probe Jacobians (rank-64 exact JVP)!
        J1_dev_list: list[torch.Tensor] = []
        J2_dev_list: list[torch.Tensor] = []
        J1_pca_proj_list: list[torch.Tensor] = []
        J2_pca_proj_list: list[torch.Tensor] = []
        J1_hold_list: list[torch.Tensor] = []
        J2_hold_list: list[torch.Tensor] = []

        # Build joint orthonormal probe basis combining top-32 static PCA + top-32 BLC causal VJP!
        Jc1_stack = torch.cat([extract_exact_causal_vjp_jacobian(m_src, a, sid_src) for a in dev_anchors[:3]], dim=0)
        Jc2_stack = torch.cat([extract_exact_causal_vjp_jacobian(m_dst, a, sid_dst) for a in dev_anchors[:3]], dim=0)
        _, _, vt1_c = torch.linalg.svd(Jc1_stack.double(), full_matrices=False)
        _, _, vt2_c = torch.linalg.svd(Jc2_stack.double(), full_matrices=False)
        B1_joint, _ = torch.linalg.qr(torch.cat([Q1_pca[:, :32], vt1_c[:27, :].T.float()], dim=1))
        B2_joint, _ = torch.linalg.qr(torch.cat([Q2_pca[:, :32], vt2_c[:27, :].T.float()], dim=1))

        hold_anchors = select_diverse_anchors(holdout_panel, n_anchors=2, seed=seed + 77)
        for a in dev_anchors[:3]:
            Y1 = extract_probe_jvp_matrix(m_src, a, sid_src, B1_joint)
            Y2 = extract_probe_jvp_matrix(m_dst, a, sid_dst, B2_joint)
            J1_dev_list.append(Y1 @ B1_joint.T)
            J2_dev_list.append(Y2 @ B2_joint.T)
            # D-ADAPTER-01 style projection into static top-16 PCA basis
            Y1_p = extract_probe_jvp_matrix(m_src, a, sid_src, Q1_pca[:, :r])
            Y2_p = extract_probe_jvp_matrix(m_dst, a, sid_dst, Q2_pca[:, :r])
            J1_pca_proj_list.append(Q1_pca[:, :r].T @ Y1_p)
            J2_pca_proj_list.append(Q2_pca[:, :r].T @ Y2_p)

        for a in hold_anchors:
            Y1h = extract_probe_jvp_matrix(m_src, a, sid_src, B1_joint)
            Y2h = extract_probe_jvp_matrix(m_dst, a, sid_dst, B2_joint)
            J1_hold_list.append(Y1h @ B1_joint.T)
            J2_hold_list.append(Y2h @ B2_joint.T)

        # Shuffled-direction control: random orthogonal coordinate rotation R J2 R^T
        g_rot = torch.Generator().manual_seed(seed + 404)
        R_rot, _ = torch.linalg.qr(torch.randn((d2, d2), generator=g_rot))
        J2_dev_rot = [R_rot @ j @ R_rot.T for j in J2_dev_list]

        # Fit all operators at matched rank r=16
        D_pca = fit_pca_matched(X1_dev, X2_dev, r, dX1=dX1_dev, dX2=dX2_dev)
        D_lora, _ = fit_lora_matched(d1=d1, d2=d2, rank=r, J1_list=J1_dev_list, J2_list=J2_dev_list, dX1=dX1_dev, dX2=dX2_dev, W_out2=W_out2, steps=260, seed=seed)
        D_blc, _ = fit_darboux_blc(d1=d1, d2=d2, rank=r, J1_list=J1_dev_list, J2_list=J2_dev_list, dX1=dX1_dev, dX2=dX2_dev, W_out2=W_out2, steps=300, seed=seed)
        D_shuf_dir, _ = fit_darboux_blc(d1=d1, d2=d2, rank=r, J1_list=J1_dev_list, J2_list=J2_dev_rot, dX1=dX1_dev, dX2=dX2_dev, W_out2=W_out2, steps=300, seed=seed + 1)
        D_pure, _ = fit_darboux_pure(d1=d1, d2=d2, rank=r, J1_list=J1_dev_list, J2_list=J2_dev_list, dX1=dX1_dev, dX2=dX2_dev, steps=260, seed=seed)
        D_dadapter_pca = _fit_d_adapter_style_pca_intertwiner(J1_pca_proj_list, J2_pca_proj_list, Q1=Q1_pca, Q2=Q2_pca, rank=r)
        D_sham = make_random_orth_sham(d2, d1, r, float(D_blc.norm().item()), seed=seed + 777)
        D_zero = torch.zeros((d2, d1), dtype=torch.float32)

        ops = {
            "darboux_blc": D_blc,
            "shuffled_dir_d": D_shuf_dir,
            "d_adapter_pca_d": D_dadapter_pca,
            "lora_matched": D_lora,
            "pca_matched": D_pca,
            "darboux_pure": D_pure,
            "random_orth_sham": D_sham,
            "zero_operator_rejected": D_zero,
        }

        # Evaluate ACTUAL live counterfactual intervention transfer on fresh HOLDOUT pairs
        # Pre-capture source perturbation & target clean continuation on holdout
        def _get_scope_in_m(mdl: CompactFaithfulTRM, cap: dict[str, Any], sid: str) -> torch.Tensor:
            xe = cap["x_emb"]
            if sid in ("L0_1blk", "Core_2blk"):
                y1, z1 = cap["ys"][1], cap["zs"][1]
                for _ in range(mdl.spec.n_inner):
                    z1 = mdl.net(xe + y1 + z1)
                return y1 + z1
            if sid == "L1_1blk":
                y1, z1 = cap["ys"][1], cap["zs"][1]
                for _ in range(mdl.spec.n_inner):
                    z1 = mdl.net(xe + y1 + z1)
                return mdl.net.blocks[0](y1 + z1)
            if sid in ("V0_1vis", "V0_4vis_global", "V0_6vis_global"):
                return xe
            sv = {"V1_1vis": 1, "V2_1vis": 2, "V3_1vis": 3, "V2_2vis": 2, "V1_3vis": 1}[sid]
            return cap["ys"][sv]

        src_dhs: list[torch.Tensor] = []
        dst_caps_a: list[dict[str, Any]] = []
        dst_tgts_b: list[torch.Tensor] = []
        dst_clean_pb: list[float] = []
        with torch.no_grad():
            for i in range(0, len(hold_pa), 16):
                ba = collate_transition_samples(hold_pa[i : i + 16])
                bb = collate_transition_samples(hold_pb[i : i + 16])
                ca_s = capture_all_visit_states(m_src, ba)
                cb_s = capture_all_visit_states(m_src, bb)
                src_dhs.append(_get_scope_in_m(m_src, cb_s, sid_src) - _get_scope_in_m(m_src, ca_s, sid_src))
                ca_d = capture_all_visit_states(m_dst, ba)
                tgt_b = bb["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE
                _, lg0 = _scope_forward_and_continuation(m_dst, ca_d, sid_dst, torch.zeros_like(_get_scope_in_m(m_dst, ca_d, sid_dst)))
                pb0 = F.softmax(lg0.float(), dim=-1)[torch.arange(len(tgt_b)), tgt_b]
                dst_caps_a.append(ca_d)
                dst_tgts_b.append(tgt_b)
                dst_clean_pb.extend(pb0.tolist())

        method_evals: dict[str, Any] = {}
        for mname, D_op in ops.items():
            nd = audit_operator_nondegeneracy(D_op, target_rank=r)
            res_h = compute_intertwining_residuals(D_op, J1_hold_list, J2_hold_list)
            shifts: list[float] = []
            flips: list[int] = []
            off = 0
            with torch.no_grad():
                for dh1, ca_d, tgt_b in zip(src_dhs, dst_caps_a, dst_tgts_b):
                    m = len(tgt_b)
                    dh2 = torch.matmul(dh1, D_op.T)
                    _, lg_t = _scope_forward_and_continuation(m_dst, ca_d, sid_dst, dh2)
                    pbt = F.softmax(lg_t.float(), dim=-1)[torch.arange(m), tgt_b].tolist()
                    flt = (lg_t.argmax(dim=-1) == tgt_b).int().tolist()
                    for j in range(m):
                        shifts.append(pbt[j] - dst_clean_pb[off + j])
                        flips.append(flt[j])
                    off += m
            method_evals[mname] = {
                "nondegeneracy": nd,
                "intertwining_holdout": res_h,
                "cf_prob_shift": round(float(np.mean(shifts)), 5),
                "cf_flip_acc": round(float(np.mean(flips)), 5),
                "per_pair_shift": shifts,
            }

        # Paired Holm-Bonferroni contrasts: darboux_blc vs every baseline including shuffled_dir_d!
        contrasts = []
        raw_ps = []
        for other in ("shuffled_dir_d", "d_adapter_pca_d", "lora_matched", "pca_matched", "darboux_pure", "random_orth_sham"):
            bs = paired_root_bootstrap(
                method_evals["darboux_blc"]["per_pair_shift"],
                method_evals[other]["per_pair_shift"],
                n_boot=2500,
                seed=seed + 13,
            )
            raw_ps.append(bs["p_value"])
            contrasts.append({"contrast": f"darboux_blc_vs_{other}", **bs})
        for c, ph in zip(contrasts, holm_bonferroni(raw_ps)):
            c["p_holm"] = ph
            c["significant_05"] = bool(ph < 0.05)

        src_gate = gate_lookup.get(sid_src, {})
        dst_gate = gate_lookup.get(sid_dst, {})
        pair_gate_pass = bool(src_gate.get("gate_pass", False) and dst_gate.get("gate_pass", False))

        clean_ev = {m: {k: v for k, v in ev.items() if k != "per_pair_shift"} for m, ev in method_evals.items()}
        rec_t = {
            "transfer_id": tid,
            "src_scope": sid_src,
            "dst_scope": sid_dst,
            "dims": {"d_src": d1, "d_dst": d2, "rank": r},
            "capacity_gate_decision": "FIT_TRANSPORT" if pair_gate_pass else "ABSTAIN_GATE_FAILED_FORCED_CONTROL",
            "pair_gate_pass": pair_gate_pass,
            "src_E_pca_probe_r16": src_gate.get("E_pca_probe_r16"),
            "src_E_causal_r16": src_gate.get("E_causal_r16"),
            "src_dev_live_margin": src_gate.get("dev_live_margin_over_rand"),
            "methods": clean_ev,
            "paired_contrasts_holm": contrasts,
            "wall_s": round(time.perf_counter() - tt, 2),
        }
        transport_validations.append(rec_t)
        db = clean_ev["darboux_blc"]
        sd = clean_ev["shuffled_dir_d"]
        da = clean_ev["d_adapter_pca_d"]
        lr = clean_ev["lora_matched"]
        pc = clean_ev["pca_matched"]
        p_sd = next(c["p_holm"] for c in contrasts if c["contrast"] == "darboux_blc_vs_shuffled_dir_d")
        print(
            f"  [{tid:28s} | gate={'PASS' if pair_gate_pass else 'FAIL'}] "
            f"blc={db['cf_prob_shift']:+.3f}({db['cf_flip_acc']:.2f}) | "
            f"shuf_dir={sd['cf_prob_shift']:+.3f}(pH={p_sd:.4f}) | "
            f"d_adapt_pca={da['cf_prob_shift']:+.3f} | lora={lr['cf_prob_shift']:+.3f} | pca={pc['cf_prob_shift']:+.3f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 4th Prospective Control: Coupled Two-State (y, z) Local V1 -> V2 (6L)
    # Tests whether restoring the coupled (y, z) carrier passes the Capacity Gate AND beats shuffled_dir_d!
    # ------------------------------------------------------------------
    tt_yz = time.perf_counter()
    r = GATE_RANK
    W_out_5m = _action_readout_matrix(model_5m)
    with torch.no_grad():
        cap_dev96 = capture_all_visit_states(model_5m, collate_transition_samples(dev_panel[:96]))
        Y1_d, Y2_d = _pool_ctrl(cap_dev96["ys"][2]), _pool_ctrl(cap_dev96["ys"][3])
        Z1_d, Z2_d = _pool_ctrl(cap_dev96["zs"][2]), _pool_ctrl(cap_dev96["zs"][3])
        Q1_y, Q2_y = _fit_pca_basis(Y1_d, max_rank=48), _fit_pca_basis(Y2_d, max_rank=48)
        Q1_z, Q2_z = _fit_pca_basis(Z1_d, max_rank=48), _fit_pca_basis(Z2_d, max_rank=48)

        ca_dp = capture_all_visit_states(model_5m, collate_transition_samples(dev_pa))
        cb_dp = capture_all_visit_states(model_5m, collate_transition_samples(dev_pb))
        dY1_dev = _pool_ctrl(cb_dp["ys"][2] - ca_dp["ys"][2])
        dY2_dev = _pool_ctrl(cb_dp["ys"][3] - ca_dp["ys"][3])
        dZ1_dev = _pool_ctrl(cb_dp["zs"][2] - ca_dp["zs"][2])
        dZ2_dev = _pool_ctrl(cb_dp["zs"][3] - ca_dp["zs"][3])

        # Coupled (y, z) DEV live retention gate at V1 (injecting projected dy AND dz at V1+1 -> V2 -> V3)
        def _run_from_v2(cap_a: dict[str, Any], dy: torch.Tensor, dz: torch.Tensor) -> torch.Tensor:
            yc = cap_a["ys"][2] + dy
            zc = cap_a["zs"][2] + dz
            for _s in range(2, model_5m.spec.supervision_steps):
                yc, zc = run_single_visit(model_5m, cap_a["x_emb"], yc, zc)
            return model_5m.lm_head(yc)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()

        ca_g = capture_all_visit_states(model_5m, collate_transition_samples(dev_pa[:24]))
        cb_g = capture_all_visit_states(model_5m, collate_transition_samples(dev_pb[:24]))
        tb_g = collate_transition_samples(dev_pb[:24])["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE
        idx_g = torch.arange(len(tb_g))
        dy_full_g = cb_g["ys"][2] - ca_g["ys"][2]
        dz_full_g = cb_g["zs"][2] - ca_g["zs"][2]
        p0_g = F.softmax(_run_from_v2(ca_g, torch.zeros_like(dy_full_g), torch.zeros_like(dz_full_g)), dim=-1)[idx_g, tb_g]
        pf_g = F.softmax(_run_from_v2(ca_g, dy_full_g, dz_full_g), dim=-1)[idx_g, tb_g]
        full_yz_shift = float((pf_g - p0_g).mean().item())
        p_pca_g = F.softmax(_run_from_v2(ca_g, (dy_full_g @ Q1_y[:, :r]) @ Q1_y[:, :r].T, (dz_full_g @ Q1_z[:, :r]) @ Q1_z[:, :r].T), dim=-1)[idx_g, tb_g]
        p_rnd_g = F.softmax(_run_from_v2(ca_g, (dy_full_g @ Q_rand[:, :r]) @ Q_rand[:, :r].T, (dz_full_g @ Q_rand[:, :r]) @ Q_rand[:, :r].T), dim=-1)[idx_g, tb_g]
        yz_dev_ret = float((p_pca_g - p0_g).mean().item()) / max(full_yz_shift, 1e-6)
        yz_rnd_ret = float((p_rnd_g - p0_g).mean().item()) / max(full_yz_shift, 1e-6)
        yz_gate_margin = round(yz_dev_ret - yz_rnd_ret, 5)
        yz_e_causal = gate_lookup["V1_1vis"]["E_causal_r16"]
        yz_gate_pass = bool((yz_e_causal >= GATE_MIN_E_CAUSAL) and (yz_gate_margin >= GATE_MIN_LIVE_MARGIN))

    # Extract 32-probe local Jacobians for y and z at V1 & V2 (3 DEV + 2 HOLD anchors)
    def _extract_visit_ch_probe_j(anc: StagecraftTransitionSample, visit_idx: int, Q_b: torch.Tensor, ch: str) -> torch.Tensor:
        b1 = collate_transition_samples([anc])
        with torch.no_grad():
            c1 = capture_all_visit_states(model_5m, b1)
            xe, yv, zv = c1["x_emb"], c1["ys"][visit_idx], c1["zs"][visit_idx]
            y0o, z0o = run_single_visit(model_5m, xe, yv, zv)
            bvec = _pool_ctrl(y0o if ch == "y" else z0o)
            k_c = Q_b.shape[1]
            L1 = b1["input_ids"].shape[1]
            Y_out = torch.zeros((d, k_c), dtype=torch.float32)
            Qt = Q_b.T.contiguous()
            dh = (1e-3 * Qt).unsqueeze(1).expand(k_c, L1, d)
            if ch == "y":
                yo, zo = run_single_visit(model_5m, xe.expand(k_c, -1, -1), yv.expand(k_c, -1, -1) + dh, zv.expand(k_c, -1, -1))
            else:
                yo, zo = run_single_visit(model_5m, xe.expand(k_c, -1, -1), yv.expand(k_c, -1, -1), zv.expand(k_c, -1, -1) + dh)
            Y_out = ((_pool_ctrl(yo if ch == "y" else zo) - bvec) / 1e-3).T
            return Y_out @ Q_b.T

    hold_anc_yz = select_diverse_anchors(holdout_panel, n_anchors=2, seed=seed + 77)
    J1y_dev = [_extract_visit_ch_probe_j(a, 1, Q1_y[:, :32], "y") for a in dev_anchors[:3]]
    J2y_dev = [_extract_visit_ch_probe_j(a, 2, Q2_y[:, :32], "y") for a in dev_anchors[:3]]
    J1z_dev = [_extract_visit_ch_probe_j(a, 1, Q1_z[:, :32], "z") for a in dev_anchors[:3]]
    J2z_dev = [_extract_visit_ch_probe_j(a, 2, Q2_z[:, :32], "z") for a in dev_anchors[:3]]
    J1y_h = [_extract_visit_ch_probe_j(a, 1, Q1_y[:, :32], "y") for a in hold_anc_yz]
    J2y_h = [_extract_visit_ch_probe_j(a, 2, Q2_y[:, :32], "y") for a in hold_anc_yz]

    g_ryz = torch.Generator().manual_seed(seed + 505)
    R_yz, _ = torch.linalg.qr(torch.randn((d, d), generator=g_ryz))
    J2y_rot = [R_yz @ j @ R_yz.T for j in J2y_dev]
    J2z_rot = [R_yz @ j @ R_yz.T for j in J2z_dev]

    Dy_blc, _ = fit_darboux_blc(d1=d, d2=d, rank=r, J1_list=J1y_dev, J2_list=J2y_dev, dX1=dY1_dev, dX2=dY2_dev, W_out2=W_out_5m, steps=300, seed=seed)
    Dz_blc, _ = fit_darboux_blc(d1=d, d2=d, rank=r, J1_list=J1z_dev, J2_list=J2z_dev, dX1=dZ1_dev, dX2=dZ2_dev, W_out2=None, steps=300, seed=seed + 1)
    Dy_shuf, _ = fit_darboux_blc(d1=d, d2=d, rank=r, J1_list=J1y_dev, J2_list=J2y_rot, dX1=dY1_dev, dX2=dY2_dev, W_out2=W_out_5m, steps=300, seed=seed + 2)
    Dz_shuf, _ = fit_darboux_blc(d1=d, d2=d, rank=r, J1_list=J1z_dev, J2_list=J2z_rot, dX1=dZ1_dev, dX2=dZ2_dev, W_out2=None, steps=300, seed=seed + 3)
    Dy_lora, _ = fit_lora_matched(d1=d, d2=d, rank=r, J1_list=J1y_dev, J2_list=J2y_dev, dX1=dY1_dev, dX2=dY2_dev, W_out2=W_out_5m, steps=260, seed=seed)
    Dz_lora, _ = fit_lora_matched(d1=d, d2=d, rank=r, J1_list=J1z_dev, J2_list=J2z_dev, dX1=dZ1_dev, dX2=dZ2_dev, W_out2=None, steps=260, seed=seed + 1)
    Dy_pca = fit_pca_matched(Y1_d, Y2_d, r, dX1=dY1_dev, dX2=dY2_dev)
    Dz_pca = fit_pca_matched(Z1_d, Z2_d, r, dX1=dZ1_dev, dX2=dZ2_dev)
    Dy_pure, _ = fit_darboux_pure(d1=d, d2=d, rank=r, J1_list=J1y_dev, J2_list=J2y_dev, dX1=dY1_dev, dX2=dY2_dev, steps=260, seed=seed)
    Dz_pure, _ = fit_darboux_pure(d1=d, d2=d, rank=r, J1_list=J1z_dev, J2_list=J2z_dev, dX1=dZ1_dev, dX2=dZ2_dev, steps=260, seed=seed + 1)
    Dy_dap = _fit_d_adapter_style_pca_intertwiner([Q1_y[:, :r].T @ j @ Q1_y[:, :r] for j in J1y_dev], [Q2_y[:, :r].T @ j @ Q2_y[:, :r] for j in J2y_dev], Q1=Q1_y, Q2=Q2_y, rank=r)
    Dz_dap = _fit_d_adapter_style_pca_intertwiner([Q1_z[:, :r].T @ j @ Q1_z[:, :r] for j in J1z_dev], [Q2_z[:, :r].T @ j @ Q2_z[:, :r] for j in J2z_dev], Q1=Q1_z, Q2=Q2_z, rank=r)
    Dy_sham = make_random_orth_sham(d, d, r, float(Dy_blc.norm().item()), seed=seed + 777)
    Dz_sham = make_random_orth_sham(d, d, r, float(Dz_blc.norm().item()), seed=seed + 778)

    yz_ops = {
        "darboux_blc": (Dy_blc, Dz_blc),
        "shuffled_dir_d": (Dy_shuf, Dz_shuf),
        "d_adapter_pca_d": (Dy_dap, Dz_dap),
        "lora_matched": (Dy_lora, Dz_lora),
        "pca_matched": (Dy_pca, Dz_pca),
        "darboux_pure": (Dy_pure, Dz_pure),
        "random_orth_sham": (Dy_sham, Dz_sham),
        "zero_operator_rejected": (torch.zeros((d, d)), torch.zeros((d, d))),
    }

    # Evaluate live coupled (y, z) transfer on fresh HOLDOUT n=64 pairs (inject at V2+1 -> V3)
    yz_ev: dict[str, Any] = {}
    with torch.no_grad():
        ca_h_list, cb_h_list, tb_h_list, clean_pb_h = [], [], [], []
        for i in range(0, len(hold_pa), 16):
            ba = collate_transition_samples(hold_pa[i : i + 16])
            bb = collate_transition_samples(hold_pb[i : i + 16])
            ca_h = capture_all_visit_states(model_5m, ba)
            cb_h = capture_all_visit_states(model_5m, bb)
            tb_h = bb["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE
            lg0 = ca_h["logits_per_visit"][-1][:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
            clean_pb_h.extend(F.softmax(lg0, dim=-1)[torch.arange(len(tb_h)), tb_h].tolist())
            ca_h_list.append(ca_h)
            cb_h_list.append(cb_h)
            tb_h_list.append(tb_h)

        for mname, (Dyo, Dzo) in yz_ops.items():
            shifts, flips, off = [], [], 0
            for ca_h, cb_h, tb_h in zip(ca_h_list, cb_h_list, tb_h_list):
                m = len(tb_h)
                dy1 = cb_h["ys"][2] - ca_h["ys"][2]
                dz1 = cb_h["zs"][2] - ca_h["zs"][2]
                yc = ca_h["ys"][3] + torch.matmul(dy1, Dyo.T)
                zc = ca_h["zs"][3] + torch.matmul(dz1, Dzo.T)
                for _s in range(3, model_5m.spec.supervision_steps):
                    yc, zc = run_single_visit(model_5m, ca_h["x_emb"], yc, zc)
                lgt = model_5m.lm_head(yc)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
                pbt = F.softmax(lgt, dim=-1)[torch.arange(m), tb_h].tolist()
                flt = (lgt.argmax(dim=-1) == tb_h).int().tolist()
                for j in range(m):
                    shifts.append(pbt[j] - clean_pb_h[off + j])
                    flips.append(flt[j])
                off += m
            yz_ev[mname] = {
                "nondegeneracy": audit_operator_nondegeneracy(Dyo, target_rank=r),
                "intertwining_holdout": compute_intertwining_residuals(Dyo, J1y_h, J2y_h),
                "cf_prob_shift": round(float(np.mean(shifts)), 5),
                "cf_flip_acc": round(float(np.mean(flips)), 5),
                "per_pair_shift": shifts,
            }

    yz_contrasts, yz_ps = [], []
    for other in ("shuffled_dir_d", "d_adapter_pca_d", "lora_matched", "pca_matched", "darboux_pure", "random_orth_sham"):
        bs = paired_root_bootstrap(yz_ev["darboux_blc"]["per_pair_shift"], yz_ev[other]["per_pair_shift"], n_boot=2500, seed=seed + 19)
        yz_ps.append(bs["p_value"])
        yz_contrasts.append({"contrast": f"darboux_blc_vs_{other}", **bs})
    for c, ph in zip(yz_contrasts, holm_bonferroni(yz_ps)):
        c["p_holm"] = ph
        c["significant_05"] = bool(ph < 0.05)

    clean_yz = {m: {k: v for k, v in ev.items() if k != "per_pair_shift"} for m, ev in yz_ev.items()}
    rec_yz = {
        "transfer_id": "local_coupled_yz_V1_to_V2_6L",
        "src_scope": "V1_coupled_yz",
        "dst_scope": "V2_coupled_yz",
        "dims": {"d_src": d, "d_dst": d, "rank": r, "coupled_channels": 2},
        "capacity_gate_decision": "FIT_TRANSPORT" if yz_gate_pass else "ABSTAIN_GATE_FAILED_FORCED_CONTROL",
        "pair_gate_pass": yz_gate_pass,
        "src_E_pca_probe_r16": gate_lookup["V1_1vis"]["E_pca_probe_r16"],
        "src_E_causal_r16": yz_e_causal,
        "src_dev_live_margin": yz_gate_margin,
        "coupled_yz_dev_ret_r16": round(yz_dev_ret, 5),
        "coupled_yz_rand_ret_r16": round(yz_rnd_ret, 5),
        "methods": clean_yz,
        "paired_contrasts_holm": yz_contrasts,
        "wall_s": round(time.perf_counter() - tt_yz, 2),
    }
    transport_validations.append(rec_yz)
    p_sd_yz = next(c["p_holm"] for c in yz_contrasts if c["contrast"] == "darboux_blc_vs_shuffled_dir_d")
    p_lr_yz = next(c["p_holm"] for c in yz_contrasts if c["contrast"] == "darboux_blc_vs_lora_matched")
    print(
        f"  [{'local_coupled_yz_V1_to_V2_6L':28s} | gate={'PASS' if yz_gate_pass else 'FAIL'} (ret={yz_dev_ret:.3f})] "
        f"blc={clean_yz['darboux_blc']['cf_prob_shift']:+.3f}({clean_yz['darboux_blc']['cf_flip_acc']:.2f}) | "
        f"shuf_dir={clean_yz['shuffled_dir_d']['cf_prob_shift']:+.3f}(pH={p_sd_yz:.4f}) | "
        f"d_adapt_pca={clean_yz['d_adapter_pca_d']['cf_prob_shift']:+.3f} | "
        f"lora={clean_yz['lora_matched']['cf_prob_shift']:+.3f}(pH={p_lr_yz:.4f}) | "
        f"pca={clean_yz['pca_matched']['cf_prob_shift']:+.3f}",
        flush=True,
    )

    return {
        "regime": "locality_capacity_gate_and_depth_ladder",
        "gate_thresholds_preregistered": {
            "rank": GATE_RANK,
            "min_E_causal_r16": GATE_MIN_E_CAUSAL,
            "min_dev_live_margin_over_rand": GATE_MIN_LIVE_MARGIN,
        },
        "depth_ladder_scopes": scope_reports,
        "prospective_transport_validations": transport_validations,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
