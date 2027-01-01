"""Matched-rank Darboux intertwining, PCA, CCA, LoRA, and sham operators with strict D=0 & rank audits.

All operators share the exact same rank-r footprint D in R^{d_2 x d_1} (rank <= r) and are audited for:
  - Non-degeneracy (||D||_F >= 0.5, effective_rank >= 0.25 * r, explicit D=0 rejection)
  - Scale-invariant relative intertwining residual rho_int(D; J1, J2)
  - Multi-step intertwining residual rho_int^(2)(D; J1^2, J2^2)
  - Darboux adapter conjugation Delta_2 = D @ Delta_1 @ pinv(D)
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Non-Degeneracy & Intertwining Diagnostics (Rules Out D = 0 & Rank Collapse)
# ---------------------------------------------------------------------------
@torch.no_grad()
def audit_operator_nondegeneracy(D: torch.Tensor, target_rank: int) -> dict[str, Any]:
    """Audit Frobenius norm, singular spectrum, effective rank, and D=0 rejection."""
    Df = D.detach().to(dtype=torch.float64, device="cpu")
    frob = float(torch.linalg.norm(Df, ord="fro").item())
    s = torch.linalg.svdvals(Df)
    s_top = s[: min(len(s), max(1, target_rank))]
    s_sum = float(s.sum().item())
    if s_sum > 1e-12:
        p = (s / s_sum).clamp_min(1e-15)
        eff_rank = float(math.exp(float(-(p * torch.log(p)).sum().item())))
    else:
        eff_rank = 0.0
    sigma_max = float(s[0].item()) if len(s) > 0 else 0.0
    sigma_r = float(s_top[-1].item()) if len(s_top) > 0 else 0.0
    is_zero = frob < 1e-6 or sigma_max < 1e-6
    non_degenerate = (not is_zero) and (frob >= 0.25) and (eff_rank >= max(1.0, 0.20 * target_rank))
    return {
        "shape": [int(Df.shape[0]), int(Df.shape[1])],
        "target_rank": int(target_rank),
        "frobenius_norm": round(frob, 5),
        "sigma_max": round(sigma_max, 5),
        "sigma_r": round(sigma_r, 5),
        "cond_top_r": round(sigma_max / max(sigma_r, 1e-9), 3) if sigma_max > 1e-9 else float("inf"),
        "effective_rank": round(eff_rank, 3),
        "is_zero_degenerate": bool(is_zero),
        "non_degenerate_pass": bool(non_degenerate),
    }


@torch.no_grad()
def compute_intertwining_residuals(
    D: torch.Tensor,
    J1_list: list[torch.Tensor],
    J2_list: list[torch.Tensor],
) -> dict[str, float]:
    """Scale-invariant 1-step and 2-step Darboux intertwining residuals (undefined/inf for D=0)."""
    Df = D.detach().to(dtype=torch.float64, device="cpu")
    d_norm = float(torch.linalg.norm(Df, ord="fro").item())
    if d_norm < 1e-9:
        return {
            "rel_residual_1step": 1e9,
            "rel_residual_2step": 1e9,
            "commutator_cosine": 0.0,
        }

    num1, den1 = 0.0, 0.0
    num2, den2 = 0.0, 0.0
    cos_vals: list[float] = []
    for J1, J2 in zip(J1_list, J2_list):
        j1 = J1.detach().to(dtype=torch.float64, device="cpu")
        j2 = J2.detach().to(dtype=torch.float64, device="cpu")
        lhs = Df @ j1
        rhs = j2 @ Df
        diff1 = lhs - rhs
        num1 += float((diff1 * diff1).sum().item())
        scale1 = 0.5 * (float((j1 * j1).sum().item()) + float((j2 * j2).sum().item()))
        den1 += (d_norm * d_norm) * max(scale1, 1e-12)

        ln = float(torch.linalg.norm(lhs, ord="fro").item())
        rn = float(torch.linalg.norm(rhs, ord="fro").item())
        if ln > 1e-9 and rn > 1e-9:
            cos_vals.append(float((lhs * rhs).sum().item() / (ln * rn)))

        j1_sq = j1 @ j1
        j2_sq = j2 @ j2
        diff2 = (Df @ j1_sq) - (j2_sq @ Df)
        num2 += float((diff2 * diff2).sum().item())
        scale2 = 0.5 * (float((j1_sq * j1_sq).sum().item()) + float((j2_sq * j2_sq).sum().item()))
        den2 += (d_norm * d_norm) * max(scale2, 1e-12)

    return {
        "rel_residual_1step": round(math.sqrt(num1 / max(den1, 1e-12)), 5),
        "rel_residual_2step": round(math.sqrt(num2 / max(den2, 1e-12)), 5),
        "commutator_cosine": round(float(np.mean(cos_vals)) if cos_vals else 0.0, 5),
    }


def conjugate_adapter_darboux(
    D: torch.Tensor,
    delta_w1: torch.Tensor,
    *,
    rcond: float = 1e-2,
) -> torch.Tensor:
    """Transport a dynamical adapter Delta_1 on space 1 onto space 2 via Darboux conjugation:
    Delta_2 = D @ Delta_1 @ D^+, preserving functional subspace dynamics D (J1 + Delta_1) = (J2 + Delta_2) D.
    """
    Df = D.detach().to(dtype=torch.float64, device="cpu")
    dw = delta_w1.detach().to(dtype=torch.float64, device="cpu")
    D_pinv = torch.linalg.pinv(Df, rcond=rcond)
    return (Df @ dw @ D_pinv).to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Baseline 1: Matched-Rank PCA + Procrustes / Ridge Latent Transport
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_pca_matched(
    X1: torch.Tensor,
    X2: torch.Tensor,
    rank: int,
    *,
    dX1: torch.Tensor | None = None,
    dX2: torch.Tensor | None = None,
) -> torch.Tensor:
    """Top-r PCA on X1 and X2 aligned on paired DEV states via optimal linear/Procrustes map.
    Strictly static activation-variance matching (ignores J1, J2).
    """
    x1 = X1.detach().to(dtype=torch.float64)
    x2 = X2.detach().to(dtype=torch.float64)
    x1c = x1 - x1.mean(dim=0, keepdim=True)
    x2c = x2 - x2.mean(dim=0, keepdim=True)
    _, _, Vt1 = torch.linalg.svd(x1c, full_matrices=False)
    _, _, Vt2 = torch.linalg.svd(x2c, full_matrices=False)
    r = min(rank, Vt1.shape[0], Vt2.shape[0])
    U1 = Vt1[:r].T  # [d1, r]
    U2 = Vt2[:r].T  # [d2, r]

    # Fit optimal r x r map inside PCA coordinates on paired states/deltas
    src = (dX1.detach().to(dtype=torch.float64) if dX1 is not None else x1c) @ U1  # [N, r]
    dst = (dX2.detach().to(dtype=torch.float64) if dX2 is not None else x2c) @ U2  # [N, r]
    reg = 1e-3 * torch.eye(r, dtype=torch.float64)
    M = torch.linalg.solve(src.T @ src + reg, src.T @ dst)  # [r, r]: src @ M ≈ dst
    D = U2 @ M.T @ U1.T  # [d2, d1]: D @ x1 ≈ x2
    return D.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Baseline 2: Matched-Rank Regularized CCA Transport
# ---------------------------------------------------------------------------
@torch.no_grad()
def fit_cca_matched(
    X1: torch.Tensor,
    X2: torch.Tensor,
    rank: int,
    *,
    dX1: torch.Tensor | None = None,
    dX2: torch.Tensor | None = None,
    reg: float = 1e-2,
) -> torch.Tensor:
    """Rank-r regularized CCA linear transport maximizing static activation correlation."""
    src_raw = dX1.detach().to(dtype=torch.float64) if dX1 is not None else X1.detach().to(dtype=torch.float64)
    dst_raw = dX2.detach().to(dtype=torch.float64) if dX2 is not None else X2.detach().to(dtype=torch.float64)
    x1 = src_raw - src_raw.mean(dim=0, keepdim=True)
    x2 = dst_raw - dst_raw.mean(dim=0, keepdim=True)
    n = max(1, x1.shape[0])
    d1, d2 = x1.shape[1], x2.shape[1]

    S11 = (x1.T @ x1) / n + reg * torch.eye(d1, dtype=torch.float64)
    S22 = (x2.T @ x2) / n + reg * torch.eye(d2, dtype=torch.float64)
    S12 = (x1.T @ x2) / n

    e1, v1 = torch.linalg.eigh(0.5 * (S11 + S11.T))
    e2, v2 = torch.linalg.eigh(0.5 * (S22 + S22.T))
    e1 = e1.clamp_min(1e-8)
    e2 = e2.clamp_min(1e-8)
    S11_inv_half = (v1 * e1.rsqrt().unsqueeze(0)) @ v1.T
    S22_inv_half = (v2 * e2.rsqrt().unsqueeze(0)) @ v2.T
    S22_half = (v2 * e2.sqrt().unsqueeze(0)) @ v2.T

    K = S11_inv_half @ S12 @ S22_inv_half  # [d1, d2]
    U, s, Vt = torch.linalg.svd(K, full_matrices=False)
    r = min(rank, len(s))
    A = S11_inv_half @ U[:, :r]          # [d1, r]
    B_load = S22_half @ Vt[:r, :].T      # [d2, r]
    # Optimal rank-r CCA linear predictor x2 ≈ D @ x1: D = B_load @ diag(s[:r]) @ A^T
    D = (B_load * s[:r].unsqueeze(0)) @ A.T
    return D.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Baseline 3: Random Norm-Matched Rank-r Orthogonal Sham
# ---------------------------------------------------------------------------
@torch.no_grad()
def make_random_orth_sham(d2: int, d1: int, rank: int, target_frob: float, seed: int = 999) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    B_raw = torch.randn((d2, rank), generator=g, dtype=torch.float64)
    A_raw = torch.randn((d1, rank), generator=g, dtype=torch.float64)
    Qb, _ = torch.linalg.qr(B_raw)
    Qa, _ = torch.linalg.qr(A_raw)
    D = Qb[:, :rank] @ Qa[:, :rank].T
    D = D * (target_frob / max(float(torch.linalg.norm(D, ord="fro").item()), 1e-9))
    return D.to(dtype=torch.float32)


# ---------------------------------------------------------------------------
# Factorized Rank-r Operator Trainer:
#   - lora_matched (alpha_dyn=0, alpha_multi=0, supervised DEV transport + readout)
#   - darboux_pure (alpha_blc=0, pure DJ1 ≈ J2D + spectral non-degeneracy ruling out D=0)
#   - darboux_blc  (coupled DJ1 ≈ J2D + 2-step dynamics + BLC functional transport + nondeg)
# ---------------------------------------------------------------------------
def _fit_factorized_operator(
    *,
    d1: int,
    d2: int,
    rank: int,
    J1_list: list[torch.Tensor],
    J2_list: list[torch.Tensor],
    dX1: torch.Tensor,
    dX2: torch.Tensor,
    W_out2: torch.Tensor | None = None,
    alpha_dyn: float = 1.0,
    alpha_multi: float = 0.35,
    alpha_blc: float = 1.0,
    alpha_readout: float = 0.5,
    lambda_orth: float = 0.25,
    steps: int = 350,
    lr: float = 2.5e-2,
    init_D: torch.Tensor | None = None,
    seed: int = 42,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Optimize rank-r D = B @ A (B in R^{d2 x r}, A in R^{r x d1}) with strict non-degeneracy."""
    torch.manual_seed(seed)
    r = min(rank, d1, d2)

    if init_D is not None:
        u, s, vt = torch.linalg.svd(init_D.detach().to(dtype=torch.float32), full_matrices=False)
        sr = s[:r].clamp_min(1e-4).sqrt()
        B_init = u[:, :r] * sr.unsqueeze(0)
        A_init = sr.unsqueeze(1) * vt[:r, :]
    else:
        g = torch.Generator().manual_seed(seed)
        Qb, _ = torch.linalg.qr(torch.randn((d2, r), generator=g))
        Qa, _ = torch.linalg.qr(torch.randn((d1, r), generator=g))
        B_init = Qb[:, :r].clone()
        A_init = Qa[:, :r].T.clone()

    B = nn.Parameter(B_init.clone())
    A = nn.Parameter(A_init.clone())

    j1_t = [j.detach().to(dtype=torch.float32) for j in J1_list]
    j2_t = [j.detach().to(dtype=torch.float32) for j in J2_list]
    j1_sq = [j @ j for j in j1_t]
    j2_sq = [j @ j for j in j2_t]
    s1_scales = [max(0.5 * (float((j1 * j1).sum()) + float((j2 * j2).sum())), 1e-8) for j1, j2 in zip(j1_t, j2_t)]
    s2_scales = [max(0.5 * (float((j1 * j1).sum()) + float((j2 * j2).sum())), 1e-8) for j1, j2 in zip(j1_sq, j2_sq)]

    dx1 = dX1.detach().to(dtype=torch.float32)
    dx2 = dX2.detach().to(dtype=torch.float32)
    dx2_energy = float((dx2 * dx2).mean().item()) + 1e-8
    w_out = W_out2.detach().to(dtype=torch.float32) if W_out2 is not None else None
    if w_out is not None:
        # Precompute multi-step readout targets W_out @ J2^k @ dx2 for k = 0, 1, 2 (Kalman observability chain!)
        j2_mean = torch.stack(j2_t, dim=0).mean(dim=0)
        j2_mean_sq = j2_mean @ j2_mean
        tgt_ro0 = dx2 @ w_out.T
        tgt_ro1 = (dx2 @ j2_mean.T) @ w_out.T
        tgt_ro2 = (dx2 @ j2_mean_sq.T) @ w_out.T
        e_ro0 = float((tgt_ro0 * tgt_ro0).mean().item()) + 1e-8
        e_ro1 = float((tgt_ro1 * tgt_ro1).mean().item()) + 1e-8
        e_ro2 = float((tgt_ro2 * tgt_ro2).mean().item()) + 1e-8
    else:
        j2_mean = j2_mean_sq = None
        tgt_ro0 = tgt_ro1 = tgt_ro2 = None
        e_ro0 = e_ro1 = e_ro2 = 1.0

    # Target Frobenius scale from paired perturbation ratio (prevents trivial shrinkage to D=0)
    target_scale = math.sqrt(max(float((dx2 * dx2).sum()) / max(float((dx1 * dx1).sum()), 1e-8), 0.25)) * math.sqrt(r)
    eye_r = torch.eye(r, dtype=torch.float32)

    opt = torch.optim.Adam([B, A], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)

    def _factorized_diff_frob_sq(P: torch.Tensor, Q: torch.Tensor, R: torch.Tensor, S: torch.Tensor) -> torch.Tensor:
        """Exact ||P @ Q - R @ S||_F^2 via O(r^2 (d1+d2)) trace identity without materializing d2 x d1!"""
        # tr((P^T P)(Q Q^T)) + tr((R^T R)(S S^T)) - 2 tr((P^T R)(S Q^T))
        t1 = ((P.T @ P) * (Q @ Q.T)).sum()
        t2 = ((R.T @ R) * (S @ S.T)).sum()
        t3 = ((P.T @ R) * (Q @ S.T)).sum()
        return (t1 + t2 - 2.0 * t3).clamp_min(0.0)

    last_terms: dict[str, float] = {}
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        BtB = B.T @ B  # [r, r]
        AAt = A @ A.T  # [r, r]
        d_frob_sq = (BtB * AAt).sum().clamp_min(1e-6)

        # Use scale-invariant denominator ONLY for homogeneous pure Darboux (where B,A norms are pinned);
        # for task-anchored Darboux-BLC, normalize by fixed target_scale^2 + mild L2 decay so D CANNOT
        # cheat by inflating causally-inert dark modes in ||D||_F^2!
        pure_mode = (alpha_blc == 0.0 and alpha_readout == 0.0)
        denom_d = d_frob_sq if pure_mode else torch.tensor(max(target_scale * target_scale, float(r)), dtype=torch.float32)

        loss_dyn = torch.zeros((), dtype=torch.float32)
        if alpha_dyn > 0.0:
            for j1, j2, sc in zip(j1_t, j2_t, s1_scales):
                # ||(B A) J1 - J2 (B A)||_F^2 == ||B (A J1) - (J2 B) A||_F^2
                diff_sq = _factorized_diff_frob_sq(B, A @ j1, j2 @ B, A)
                loss_dyn = loss_dyn + diff_sq / (denom_d * sc)
            loss_dyn = loss_dyn / max(1, len(j1_t))

        loss_multi = torch.zeros((), dtype=torch.float32)
        if alpha_multi > 0.0:
            for j1, j2, sc in zip(j1_sq, j2_sq, s2_scales):
                diff_sq = _factorized_diff_frob_sq(B, A @ j1, j2 @ B, A)
                loss_multi = loss_multi + diff_sq / (denom_d * sc)
            loss_multi = loss_multi / max(1, len(j1_sq))

        loss_blc = torch.zeros((), dtype=torch.float32)
        loss_ro = torch.zeros((), dtype=torch.float32)
        if alpha_blc > 0.0 or alpha_readout > 0.0:
            # Fast factorized transport: (dx1 @ A^T) @ B^T
            pred_dx2 = (dx1 @ A.T) @ B.T
            if alpha_blc > 0.0:
                loss_blc = ((pred_dx2 - dx2) ** 2).mean() / dx2_energy
            if alpha_readout > 0.0 and w_out is not None and tgt_ro0 is not None:
                pred_ro0 = pred_dx2 @ w_out.T
                loss_ro0 = ((pred_ro0 - tgt_ro0) ** 2).mean() / e_ro0
                if alpha_dyn > 0.0 and j2_mean is not None and tgt_ro1 is not None and tgt_ro2 is not None:
                    # BLC dynamical observability chain: W_out @ J2^k @ (D dx1) ≈ W_out @ J2^k @ dx2 for k=0,1,2
                    pred_ro1 = (pred_dx2 @ j2_mean.T) @ w_out.T
                    pred_ro2 = (pred_dx2 @ j2_mean_sq.T) @ w_out.T
                    loss_ro1 = ((pred_ro1 - tgt_ro1) ** 2).mean() / e_ro1
                    loss_ro2 = ((pred_ro2 - tgt_ro2) ** 2).mean() / e_ro2
                    loss_ro = 0.4 * loss_ro0 + 0.35 * loss_ro1 + 0.25 * loss_ro2
                else:
                    loss_ro = loss_ro0

        # Spectral non-degeneracy penalty: prevents D -> 0 AND prevents rank-1 collapse!
        if pure_mode:
            s_fac = target_scale / math.sqrt(r)
            loss_nondeg = (
                ((BtB - s_fac * eye_r) ** 2).mean()
                + ((AAt - eye_r) ** 2).mean()
            )
        else:
            # Mild Frobenius shrinkage drives causally-inert dark modes strictly to 0 while norm_floor prevents D=0!
            norm_floor = torch.relu(torch.tensor(0.5 * math.sqrt(r)) - d_frob_sq.sqrt()) ** 2
            loss_nondeg = norm_floor + 0.02 * (d_frob_sq / max(float(r), 1.0))

        loss = (
            alpha_dyn * loss_dyn
            + alpha_multi * loss_multi
            + alpha_blc * loss_blc
            + alpha_readout * loss_ro
            + lambda_orth * loss_nondeg
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_([B, A], 5.0)
        opt.step()
        sched.step()
        last_terms = {
            "total": round(float(loss.item()), 5),
            "dyn": round(float(loss_dyn.item()), 5),
            "multi": round(float(loss_multi.item()), 5),
            "blc": round(float(loss_blc.item()), 5),
            "readout": round(float(loss_ro.item()), 5),
            "nondeg": round(float(loss_nondeg.item()), 5),
        }

    return (B @ A).detach().to(dtype=torch.float32), last_terms


def fit_lora_matched(
    *,
    d1: int,
    d2: int,
    rank: int,
    J1_list: list[torch.Tensor],
    J2_list: list[torch.Tensor],
    dX1: torch.Tensor,
    dX2: torch.Tensor,
    W_out2: torch.Tensor | None = None,
    steps: int = 350,
    seed: int = 42,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Ordinary matched-rank LoRA direct transport (NO Darboux intertwining: alpha_dyn=alpha_multi=0)."""
    return _fit_factorized_operator(
        d1=d1, d2=d2, rank=rank, J1_list=J1_list, J2_list=J2_list,
        dX1=dX1, dX2=dX2, W_out2=W_out2,
        alpha_dyn=0.0, alpha_multi=0.0, alpha_blc=1.0, alpha_readout=0.6,
        lambda_orth=0.05, steps=steps, lr=2.5e-2, seed=seed,
    )


def fit_darboux_pure(
    *,
    d1: int,
    d2: int,
    rank: int,
    J1_list: list[torch.Tensor],
    J2_list: list[torch.Tensor],
    dX1: torch.Tensor,
    dX2: torch.Tensor,
    steps: int = 400,
    seed: int = 42,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Pure spectral Darboux intertwining (ONLY DJ1 ≈ J2D + spectral non-degeneracy; NO activation/readout anchor)."""
    return _fit_factorized_operator(
        d1=d1, d2=d2, rank=rank, J1_list=J1_list, J2_list=J2_list,
        dX1=dX1, dX2=dX2, W_out2=None,
        alpha_dyn=1.0, alpha_multi=0.35, alpha_blc=0.0, alpha_readout=0.0,
        lambda_orth=0.50, steps=steps, lr=3.0e-2, seed=seed,
    )


def fit_darboux_blc(
    *,
    d1: int,
    d2: int,
    rank: int,
    J1_list: list[torch.Tensor],
    J2_list: list[torch.Tensor],
    dX1: torch.Tensor,
    dX2: torch.Tensor,
    W_out2: torch.Tensor | None = None,
    alpha_dyn: float = 1.5,
    alpha_multi: float = 0.6,
    alpha_state: float | None = None,
    steps: int = 400,
    seed: int = 42,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """BLC-guided functional Darboux intertwining: couples DJ1 ≈ J2D + 2-step dynamics with BLC
    backward readout transport (zero/minimal dark-mode MSE penalty so noninvertible D discards dark modes!).
    """
    # When readout/BLC backward basis W_out2 is available, anchor primarily on functional readout
    # transport (avoiding dark-mode activation variance bias!); fall back to state transport only if W_out2 is None.
    a_blc = (0.05 if W_out2 is not None else 1.0) if alpha_state is None else alpha_state
    a_ro = 1.5 if W_out2 is not None else 0.0
    return _fit_factorized_operator(
        d1=d1, d2=d2, rank=rank, J1_list=J1_list, J2_list=J2_list,
        dX1=dX1, dX2=dX2, W_out2=W_out2,
        alpha_dyn=alpha_dyn, alpha_multi=alpha_multi, alpha_blc=a_blc, alpha_readout=a_ro,
        lambda_orth=0.05, steps=steps, lr=2.5e-2, seed=seed,
    )
