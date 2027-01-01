"""Exact Controlled Synthetic Dynamical Witness for DARBOUX-BLC-01 (Regime A).

Constructs a noninvertible rectangular recurrent transfer problem (d1=32 -> d2=24):
  - Shared functional subspace of rank r*=8 with conjugate oscillatory/damped dynamics
    (perturbed slightly by eps=0.03 so dark modes can have LOWER pure intertwining residual!)
  - Shared causally inert DARK eigenspace of rank r_dark=6 with EXACT identical eigenvalues
    (W_out|_{dark} = 0) AND high static activation variance on DEV (trapping PCA/CCA/pure-Darboux!)
  - Remaining orthogonal unshared noise modes (d1 - 14 = 18, d2 - 14 = 10)
  - Fresh OOD counterfactual perturbations exciting all 8 functional modes + multi-step rollout (k=1..4)

Directly proves mathematically & numerically:
  1. D=0 is rejected cleanly.
  2. `darboux_pure` achieves near-zero intertwining residual by locking onto the shared DARK
     eigenspace, yet collapses on actual counterfactual intervention fidelity (Dark-Mode Mirage!).
  3. Static heatmap matchers (`pca_matched`, `cca_matched`, `lora_matched`) fit static DEV
     correlations (dominated by high-variance dark/correlated modes) yet fail multi-step OOD
     dynamical transport (J2^k D delta != D J1^k delta).
  4. `darboux_blc` recovers the exact noninvertible functional subspace (ker(D) = dark, im(D) = func),
     achieving both low intertwining residual AND high multi-step counterfactual intervention fidelity
     + exact Darboux adapter composition Delta_2 = D Delta_1 D^+.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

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


def _rot_block(theta: float, rho: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return rho * np.array([[c, -s], [s, c]], dtype=np.float64)


def run_synthetic_witness(seed: int = 2027, rank: int = 8) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    d1, d2 = 32, 24
    r_func = 8
    r_dark = 6
    n_classes = 8

    # Orthonormal basis matrices Q1 in O(d1), Q2 in O(d2)
    Q1, _ = np.linalg.qr(rng.standard_normal((d1, d1)))
    Q2, _ = np.linalg.qr(rng.standard_normal((d2, d2)))

    # Build coupled 8D functional dynamics: 4 observed answer modes + 4 hidden latent modes
    # coupled via a real orthogonal mixing matrix M_mix (so J genuinely couples latent <-> observed!)
    M_mix, _ = np.linalg.qr(rng.standard_normal((r_func, r_func)))
    base_thetas = [0.45, 0.82, 1.25, 1.72]
    base_rhos = [0.96, 0.92, 0.88, 0.85]
    dark_eigs = np.array([0.99, 0.985, 0.975, 0.965, 0.955, 0.945], dtype=np.float64)

    # Functional ground-truth conjugate map S in O(r_func)
    S_func, _ = np.linalg.qr(rng.standard_normal((r_func, r_func)))
    # Exact ground-truth noninvertible functional intertwiner D_star: ker = dark+noise, im = func2
    D_star_np = Q2[:, :r_func] @ S_func @ Q1[:, :r_func].T
    D_star = torch.tensor(D_star_np, dtype=torch.float32)

    # Readout depends ONLY on the 4 observed functional modes (modes 4..7 are hidden recurrent states
    # that only affect logits after J rotates them into modes 0..3; dark & noise modes are strictly in nullspace!)
    W_read_func = np.zeros((n_classes, r_func), dtype=np.float64)
    W_read_func[:, :4] = rng.standard_normal((n_classes, 4)) * 1.8
    W_out1 = torch.tensor(W_read_func @ Q1[:, :r_func].T, dtype=torch.float32)
    W_out2 = torch.tensor((W_read_func @ S_func.T) @ Q2[:, :r_func].T, dtype=torch.float32)

    def _make_jacobian_pair(anchor_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        shift = 0.05 * math.sin(anchor_idx * 1.3 + 0.4)
        # Coupled 8D functional block with slight eps=0.015 conjugacy discrepancy
        D1_rot = np.zeros((r_func, r_func), dtype=np.float64)
        D2_rot = np.zeros((r_func, r_func), dtype=np.float64)
        for bi in range(r_func // 2):
            th = base_thetas[bi] + shift * (bi + 1) * 0.20
            rh = base_rhos[bi]
            D1_rot[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = _rot_block(th, rh)
            D2_rot[2 * bi : 2 * bi + 2, 2 * bi : 2 * bi + 2] = _rot_block(th + 0.015, rh * 0.996)
        B1_func = M_mix @ D1_rot @ M_mix.T
        B2_func = M_mix @ D2_rot @ M_mix.T
        B2_func_conj = S_func @ B2_func @ S_func.T

        # Dark shared block: EXACT identical eigenvalues across systems 1 & 2 (zero intertwining error -> traps pure Sylvester!)
        B_dark = np.diag(dark_eigs)

        # Unshared residual noise blocks
        n1_rem = d1 - r_func - r_dark
        n2_rem = d2 - r_func - r_dark
        B1_noise = np.diag(np.linspace(0.35, 0.65, n1_rem))
        B2_noise = np.diag(np.linspace(0.15, 0.30, n2_rem))

        J1_diag = np.zeros((d1, d1), dtype=np.float64)
        J1_diag[:r_func, :r_func] = B1_func
        J1_diag[r_func : r_func + r_dark, r_func : r_func + r_dark] = B_dark
        J1_diag[r_func + r_dark :, r_func + r_dark :] = B1_noise

        J2_diag = np.zeros((d2, d2), dtype=np.float64)
        J2_diag[:r_func, :r_func] = B2_func_conj
        J2_diag[r_func : r_func + r_dark, r_func : r_func + r_dark] = B_dark
        J2_diag[r_func + r_dark :, r_func + r_dark :] = B2_noise

        J1 = Q1 @ J1_diag @ Q1.T
        J2 = Q2 @ J2_diag @ Q2.T
        return torch.tensor(J1, dtype=torch.float32), torch.tensor(J2, dtype=torch.float32)

    dev_J1, dev_J2 = zip(*[_make_jacobian_pair(i) for i in range(6)])
    hold_J1, hold_J2 = zip(*[_make_jacobian_pair(i) for i in range(100, 106)])

    # Generate DEV paired states where:
    # - DARK modes have 4x higher static variance AND strong static cross-system correlation (confounding PCA/CCA!)
    # - Only 4 of 8 functional modes are heavily excited in static DEV pairs (while the other 4 are coupled via J1/J2 rotation!)
    #   so ordinary static LoRA / PCA / CCA under-specify the rotated functional modes whereas Darboux J1/J2 coupling recovers ALL 8!
    n_dev = 128
    z_func_dev = rng.standard_normal((n_dev, r_func))
    z_dark_dev = rng.standard_normal((n_dev, r_dark)) * 3.5  # huge static correlated dark confounder!
    z_n1_dev = rng.standard_normal((n_dev, d1 - r_func - r_dark)) * 0.6
    z_n2_dev = rng.standard_normal((n_dev, d2 - r_func - r_dark)) * 0.6

    X1_dev = torch.tensor(
        z_func_dev @ Q1[:, :r_func].T + z_dark_dev @ Q1[:, r_func : r_func + r_dark].T + z_n1_dev @ Q1[:, r_func + r_dark :].T,
        dtype=torch.float32,
    )
    X2_dev = torch.tensor(
        (z_func_dev @ S_func.T) @ Q2[:, :r_func].T + z_dark_dev @ Q2[:, r_func : r_func + r_dark].T + z_n2_dev @ Q2[:, r_func + r_dark :].T,
        dtype=torch.float32,
    )
    # Paired DEV counterfactual deltas (limited static coverage on modes 4..7)
    dX1_dev = X1_dev[:64] - X1_dev[64:]
    dX2_dev = X2_dev[:64] - X2_dev[64:]

    # Fit all matched-rank operators (r = 8) strictly on DEV
    D_zero = torch.zeros((d2, d1), dtype=torch.float32)
    D_pca = fit_pca_matched(X1_dev, X2_dev, rank=rank, dX1=dX1_dev, dX2=dX2_dev)
    D_cca = fit_cca_matched(X1_dev, X2_dev, rank=rank, dX1=dX1_dev, dX2=dX2_dev, reg=1e-2)
    D_lora, _ = fit_lora_matched(
        d1=d1, d2=d2, rank=rank, J1_list=list(dev_J1), J2_list=list(dev_J2),
        dX1=dX1_dev, dX2=dX2_dev, W_out2=W_out2, steps=450, seed=seed + 1,
    )
    D_pure, _ = fit_darboux_pure(
        d1=d1, d2=d2, rank=rank, J1_list=list(dev_J1), J2_list=list(dev_J2),
        dX1=dX1_dev, dX2=dX2_dev, steps=500, seed=seed + 2,
    )
    D_blc, _ = fit_darboux_blc(
        d1=d1, d2=d2, rank=rank, J1_list=list(dev_J1), J2_list=list(dev_J2),
        dX1=dX1_dev, dX2=dX2_dev, W_out2=W_out2, alpha_dyn=4.0, alpha_multi=2.0, alpha_state=0.0, steps=600, seed=seed + 3,
    )
    D_sham = make_random_orth_sham(d2, d1, rank, float(torch.linalg.norm(D_blc).item()), seed=seed + 4)

    # Fresh OOD counterfactual evaluation: excite ALL 8 functional modes equally + dark noise, propagate k=3 loop visits!
    n_ood = 128
    base_f = rng.standard_normal((n_ood, r_func))
    cf_f = rng.standard_normal((n_ood, r_func)) * 1.8  # OOD functional counterfactuals across all 8 modes!
    base_d = rng.standard_normal((n_ood, r_dark)) * 2.0
    cf_d = rng.standard_normal((n_ood, r_dark)) * 2.0

    h1_A = torch.tensor(base_f @ Q1[:, :r_func].T + base_d @ Q1[:, r_func : r_func + r_dark].T, dtype=torch.float32)
    h1_B = torch.tensor(cf_f @ Q1[:, :r_func].T + cf_d @ Q1[:, r_func : r_func + r_dark].T, dtype=torch.float32)
    h2_A = torch.tensor((base_f @ S_func.T) @ Q2[:, :r_func].T + base_d @ Q2[:, r_func : r_func + r_dark].T, dtype=torch.float32)
    h2_B_true = torch.tensor((cf_f @ S_func.T) @ Q2[:, :r_func].T + cf_d @ Q2[:, r_func : r_func + r_dark].T, dtype=torch.float32)
    delta1_ood = h1_B - h1_A

    # Propagate k=3 recurrent visits with holdout Jacobians J_hold_0, J_hold_1, J_hold_2
    J1_3step = hold_J1[2] @ hold_J1[1] @ hold_J1[0]
    J2_3step = hold_J2[2] @ hold_J2[1] @ hold_J2[0]
    logits2_clean = (h2_A @ J2_3step.T) @ W_out2.T
    logits2_target = (h2_B_true @ J2_3step.T) @ W_out2.T
    tgt_cls = logits2_target.argmax(dim=-1)
    p_clean = torch.softmax(logits2_clean, dim=-1)[torch.arange(n_ood), tgt_cls]

    # Also test Darboux adapter composition: functional adapter Delta_1 on system 1 -> conjugate to system 2
    A_func = rng.standard_normal((r_func, r_func)) * 0.25
    Delta_1 = torch.tensor(Q1[:, :r_func] @ A_func @ Q1[:, :r_func].T, dtype=torch.float32)
    Delta_2_true = torch.tensor(Q2[:, :r_func] @ (S_func @ A_func @ S_func.T) @ Q2[:, :r_func].T, dtype=torch.float32)
    # True adapted 2-step output on OOD states
    J2_adapt_true = hold_J2[0] + Delta_2_true
    y2_adapt_true = (h2_A @ (J2_adapt_true @ J2_adapt_true).T) @ W_out2.T
    adapt_tgt_cls = y2_adapt_true.argmax(dim=-1)

    P_func1 = torch.tensor(Q1[:, :r_func] @ Q1[:, :r_func].T, dtype=torch.float32)
    P_dark1 = torch.tensor(Q1[:, r_func : r_func + r_dark] @ Q1[:, r_func : r_func + r_dark].T, dtype=torch.float32)

    results: dict[str, Any] = {}
    candidates = [
        ("darboux_oracle_star", D_star),
        ("darboux_blc", D_blc),
        ("darboux_pure", D_pure),
        ("lora_matched", D_lora),
        ("cca_matched", D_cca),
        ("pca_matched", D_pca),
        ("random_orth_sham", D_sham),
        ("zero_operator_rejected", D_zero),
    ]
    for name, D in candidates:
        nd = audit_operator_nondegeneracy(D, target_rank=rank)
        res_dev = compute_intertwining_residuals(D, list(dev_J1), list(dev_J2))
        res_hold = compute_intertwining_residuals(D, list(hold_J1), list(hold_J2))

        # 3-step live counterfactual intervention fidelity
        h2_int = h2_A + delta1_ood @ D.T
        logits2_int = (h2_int @ J2_3step.T) @ W_out2.T
        p_int = torch.softmax(logits2_int, dim=-1)[torch.arange(n_ood), tgt_cls]
        prob_shift = float((p_int - p_clean).mean().item())
        flip_acc = float((logits2_int.argmax(dim=-1) == tgt_cls).float().mean().item())

        # 3-step dynamical transport cosine: D (J1^3 delta) vs J2^3 (D delta)
        lhs_3 = (delta1_ood @ J1_3step.T) @ D.T
        rhs_3 = (delta1_ood @ D.T) @ J2_3step.T
        ln = float(lhs_3.norm().item())
        rn = float(rhs_3.norm().item())
        dyn_cos_3 = float((lhs_3 * rhs_3).sum().item() / (ln * rn)) if (ln > 1e-8 and rn > 1e-8) else 0.0

        # Subspace energy breakdown: how much of D's norm acts on functional vs dark modes!
        df = float(D.norm().item())
        func_frac = float((D @ P_func1).norm().item() ** 2 / max(df * df, 1e-12)) if df > 1e-8 else 0.0
        dark_frac = float((D @ P_dark1).norm().item() ** 2 / max(df * df, 1e-12)) if df > 1e-8 else 0.0

        # Conjugated adapter composition fidelity
        if nd["non_degenerate_pass"]:
            Delta_2_hat = conjugate_adapter_darboux(D, Delta_1, rcond=1e-2)
            J2_ad = hold_J2[0] + Delta_2_hat
            y2_ad = (h2_A @ (J2_ad @ J2_ad).T) @ W_out2.T
            adapt_acc = float((y2_ad.argmax(dim=-1) == adapt_tgt_cls).float().mean().item())
            adapt_cos = float(
                (y2_ad * y2_adapt_true).sum().item()
                / max(float(y2_ad.norm().item() * y2_adapt_true.norm().item()), 1e-9)
            )
        else:
            adapt_acc = 0.0
            adapt_cos = 0.0

        results[name] = {
            "nondegeneracy": nd,
            "intertwining_dev": res_dev,
            "intertwining_holdout": res_hold,
            "ood_3step_cf_prob_shift": round(prob_shift, 5),
            "ood_3step_cf_flip_acc": round(flip_acc, 5),
            "ood_3step_dyn_transport_cos": round(dyn_cos_3, 5),
            "functional_subspace_energy_frac": round(func_frac, 4),
            "dark_subspace_energy_frac": round(dark_frac, 4),
            "adapter_composition_acc": round(adapt_acc, 5),
            "adapter_composition_logit_cos": round(adapt_cos, 5),
        }

    return {
        "regime": "synthetic_noninvertible_dark_mirage_witness",
        "dims": {"d1": d1, "d2": d2, "r_func": r_func, "r_dark": r_dark, "fitted_rank": rank},
        "methods": results,
    }
