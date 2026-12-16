"""BPD Mechanistic Instrumentation & Geometry Primitives for TRM & LDT Benches.

Implements:
1. Exact FP64 spherical tangent steering (``fp64_sphere_steer``, ``GeometryCertificate``)
2. Differentiable spherical tangent steering (``diff_sphere_steer``) for training-time aux loss
3. Sign-canonicalized physical SVD projection (``canonical_svd_project``) — gauge-invariant
   per CAPSPIKE-06, plus exact Frobenius-dose-matched random rank-r subspace sham
4. Post-training BPD mechanistic diagnostic suite (``evaluate_bpd_diagnostics``):
   - ``z_excess`` (latent reasoning causal margin shift minus 3 matched-chord random shams)
   - ``y_or_a_excess`` (TRM readout ``y`` or LDT explicit lattice ``a`` causal margin shift)
   - RP04 Selectivity: targeted donor shift on ``target_mask`` vs collateral KL/flip on ``unaffected_mask``
   - CGC-02 / BPD-DT01 Cross-Depth Alignment: pass-1 vs pass-4/pass-8 subspace principal cosine
     and cross-depth donor survival at unseen depth ``S=8``
   - Weight spectral concentration & top-4 SVD ablation vs exact-energy-matched random ablation
5. EvalMath v1/v2 strict-preflight pilot JSON emitter (``build_evalmath_pilot_spec``).
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import torch
import torch.nn.functional as F

from research_gym.trm_foundry.datasets import ReasoningExample

from .models import BaseBenchModel, LDTBenchModel
from .tasks import DonorPairBatch, build_targeted_donor_pairs, collate_to_device, evaluate_predictions_exact


@dataclass
class GeometryCertificate:
    radius_max_err: float
    chord_max_err: float
    mean_delivered_chord: float
    mean_recipient_norm: float
    admitted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def donor_chord_cap(x: torch.Tensor, donor: torch.Tensor, max_angle_rad: float = math.pi / 2.0) -> torch.Tensor:
    """Per-token spherical chord from ``x`` toward ``donor`` capped at ``max_angle_rad``."""
    xf = x.detach().to(dtype=torch.float64)
    df = donor.detach().to(dtype=torch.float64)
    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = F.cosine_similarity(xf, df, dim=-1, eps=1e-12).clamp(-1.0, 1.0).unsqueeze(-1)
    angle = torch.acos(cos).clamp(max=max_angle_rad)
    return 2.0 * r * torch.sin(angle / 2.0)


def fp64_sphere_steer(
    x: torch.Tensor,
    target_or_dir: torch.Tensor,
    chord: torch.Tensor,
) -> tuple[torch.Tensor, GeometryCertificate]:
    """Exact per-token spherical tangent rotation in FP64 preserving ||x|| and chord."""
    xf = x.detach().to(dtype=torch.float64)
    tf = target_or_dir.detach().to(dtype=torch.float64)
    cf = chord.detach().to(dtype=torch.float64)

    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    u = xf / r
    direction = tf - (tf * u).sum(dim=-1, keepdim=True) * u
    dnorm = direction.norm(dim=-1, keepdim=True)

    fallback = torch.roll(u, shifts=1, dims=-1)
    fallback = fallback - (fallback * u).sum(dim=-1, keepdim=True) * u
    fallback = fallback / fallback.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    tangent = torch.where(dnorm > 1e-12, direction / dnorm.clamp_min(1e-12), fallback)

    max_chord = 2.0 * r
    c_clamped = cf.clamp(min=0.0).minimum(max_chord)
    angle = 2.0 * torch.asin((c_clamped / max_chord.clamp_min(1e-30)).clamp(0.0, 1.0))
    out64 = r * (torch.cos(angle) * u + torch.sin(angle) * tangent)
    out64 = torch.where(c_clamped > 0.0, out64, xf)

    out = out64.to(dtype=x.dtype)
    out_check = out.detach().to(dtype=torch.float64)
    rad_err = float((out_check.norm(dim=-1, keepdim=True) - r).abs().max().item())
    actual_chord = (out_check - xf).norm(dim=-1, keepdim=True)
    chord_err = float((actual_chord - c_clamped).abs().max().item())
    scale_tol = 1e-4 * max(float(r.max().item()), 1.0)
    cert = GeometryCertificate(
        radius_max_err=rad_err,
        chord_max_err=chord_err,
        mean_delivered_chord=float(actual_chord.mean().item()),
        mean_recipient_norm=float(r.mean().item()),
        admitted=(rad_err <= scale_tol and chord_err <= scale_tol),
    )
    return out, cert


def diff_sphere_steer(
    x: torch.Tensor,
    target_dir: torch.Tensor,
    angle_frac: float = 0.65,
    max_angle_rad: float = math.pi / 2.0,
) -> torch.Tensor:
    """Differentiable per-token spherical tangent rotation toward ``target_dir``.

    Preserves ``||x||_2`` along the exact geodesic circle while keeping clean gradients
    through both ``x`` and ``target_dir`` (with safe epsilon guarding near zero tangent).
    """
    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u = x / r
    proj = (target_dir * u).sum(dim=-1, keepdim=True) * u
    tang = target_dir - proj
    tnorm = tang.norm(dim=-1, keepdim=True)
    t_hat = tang / tnorm.clamp_min(1e-6)

    # Compute geodesic angle smoothly from detached cosine to avoid asin slope singularity
    with torch.no_grad():
        cos_val = F.cosine_similarity(x.detach(), target_dir.detach(), dim=-1, eps=1e-6).clamp(-0.9999, 0.9999)
        angle = (torch.acos(cos_val).clamp(max=max_angle_rad) * float(angle_frac)).unsqueeze(-1)
        valid = (tnorm > 1e-5).to(dtype=x.dtype)
    steered = r * (torch.cos(angle) * u + torch.sin(angle) * t_hat)
    return valid * steered + (1.0 - valid) * x


def canonical_svd_project(
    delta: torch.Tensor,
    rank: int,
    *,
    preserve_frobenius_norm: bool = False,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Sign-canonicalized physical SVD low-rank projection of a 2D weight update ``delta``.

    Sign-canonicalization fixes each singular pair ``(u_i, v_i)`` by orienting the largest-magnitude
    entry of ``u_i`` positively, ensuring gauge-invariant basis representation (CAPSPIKE-06).
    If ``preserve_frobenius_norm=True``, rescales the projected rank-r update to exact ``||delta||_F``.
    """
    orig_dtype = delta.dtype
    w = delta.detach().float()
    full_norm = float(w.norm().item())
    if full_norm <= 1e-12 or rank <= 0:
        return torch.zeros_like(delta), {"energy_captured": 0.0, "full_norm": full_norm, "proj_norm": 0.0}

    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    k = min(int(rank), int(s.numel()))
    # Sign-canonicalize top-k singular vectors (gauge invariance check)
    u_k = u[:, :k]
    vh_k = vh[:k, :]
    s_k = s[:k]
    max_idx = u_k.abs().argmax(dim=0)
    signs = torch.sign(u_k[max_idx, torch.arange(k, device=w.device)])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    u_k = u_k * signs.unsqueeze(0)
    vh_k = vh_k * signs.unsqueeze(1)

    proj = (u_k * s_k.unsqueeze(0)) @ vh_k
    energy = float((s_k.pow(2).sum() / s.pow(2).sum().clamp_min(1e-12)).item())
    proj_norm = float(proj.norm().item())
    if preserve_frobenius_norm and proj_norm > 1e-12:
        proj = proj * (full_norm / proj_norm)
        proj_norm = full_norm
    return proj.to(dtype=orig_dtype), {
        "energy_captured": energy,
        "full_norm": full_norm,
        "proj_norm": proj_norm,
    }


def random_subspace_project(
    delta: torch.Tensor,
    rank: int,
    *,
    generator: torch.Generator | None = None,
    match_target_norm: float | None = None,
) -> torch.Tensor:
    """Matched-rank random orthonormal subspace projection (sham control for ``canonical_svd_project``).

    Projects ``delta`` onto a Haar-random left rank-``r`` orthonormal basis ``Q Q^T delta``
    and optionally matches ``match_target_norm`` (or ``||delta||_F``) in physical Frobenius metric.
    """
    orig_dtype = delta.dtype
    w = delta.detach().float()
    m, n = w.shape
    k = min(int(rank), m, n)
    if k <= 0 or float(w.norm().item()) <= 1e-12:
        return torch.zeros_like(delta)

    g = torch.randn((m, k), device=w.device, dtype=torch.float32, generator=generator)
    q, _ = torch.linalg.qr(g, mode="reduced")
    proj = q @ (q.T @ w)
    pnorm = float(proj.norm().item())
    target_norm = float(w.norm().item()) if match_target_norm is None else float(match_target_norm)
    if pnorm > 1e-12 and target_norm > 0.0:
        proj = proj * (target_norm / pnorm)
    return proj.to(dtype=orig_dtype)


def _effective_and_stable_rank(s: torch.Tensor) -> tuple[float, float, float]:
    s_sum = float(s.sum().item())
    s_sq = float(s.pow(2).sum().item())
    if s_sum <= 1e-12 or s_sq <= 1e-12:
        return 0.0, 0.0, 0.0
    p = (s / s_sum).clamp_min(1e-12)
    eff = float(math.exp(float(-(p * torch.log(p)).sum().item())))
    stable = float(s_sq / (float(s[0].item()) ** 2 + 1e-12))
    top4 = float(s[:4].pow(2).sum().item() / s_sq)
    return eff, stable, top4


def subspace_principal_cosine(a_mat: torch.Tensor, b_mat: torch.Tensor, k: int = 8) -> float:
    """Mean top-k principal cosine similarity between row-spaces of two activation matrices ``[N, D]``."""
    a = a_mat.detach().float()
    b = b_mat.detach().float()
    a = a - a.mean(dim=0, keepdim=True)
    b = b - b.mean(dim=0, keepdim=True)
    if float(a.norm().item()) < 1e-8 or float(b.norm().item()) < 1e-8:
        return 0.0
    _, _, vha = torch.linalg.svd(a, full_matrices=False)
    _, _, vhb = torch.linalg.svd(b, full_matrices=False)
    r = min(int(k), vha.shape[0], vhb.shape[0])
    s = torch.linalg.svdvals(vha[:r] @ vhb[:r].T)
    return float(s.clamp(0.0, 1.0).mean().item())


def _bounded_donor_margin_shift(
    clean_logits: torch.Tensor,
    steered_logits: torch.Tensor,
    rec_targets: torch.Tensor,
    don_targets: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-example bounded donor margin shift in ``[-1, 1]`` and exact donor flip rate on ``mask``."""
    # Gather logits for donor vs recipient target tokens at masked positions
    c_don = clean_logits.gather(-1, don_targets.unsqueeze(-1)).squeeze(-1)
    c_rec = clean_logits.gather(-1, rec_targets.unsqueeze(-1)).squeeze(-1)
    s_don = steered_logits.gather(-1, don_targets.unsqueeze(-1)).squeeze(-1)
    s_rec = steered_logits.gather(-1, rec_targets.unsqueeze(-1)).squeeze(-1)

    # Bounded logistic margin shift: sigmoid(s_don - s_rec) - sigmoid(c_don - c_rec) in [-1, 1]
    p_clean = torch.sigmoid(c_don - c_rec)
    p_steer = torch.sigmoid(s_don - s_rec)
    shift = p_steer - p_clean

    denom = mask.sum(dim=-1).clamp_min(1.0)
    per_ex_shift = (shift * mask).sum(dim=-1) / denom

    s_pred = steered_logits.argmax(dim=-1)
    donor_hit = ((s_pred == don_targets).float() * mask).sum(dim=-1) / denom
    return per_ex_shift, donor_hit


def _unaffected_collateral_metrics(
    clean_logits: torch.Tensor,
    steered_logits: torch.Tensor,
    rec_targets: torch.Tensor,
    unaffected_mask: torch.Tensor,
) -> tuple[float, float]:
    """Measure collateral KL divergence and accuracy corruption on ``unaffected_mask`` cells (RP04)."""
    denom = float(unaffected_mask.sum().item())
    if denom < 0.5:
        return 0.0, 0.0
    p_clean = F.softmax(clean_logits.float(), dim=-1)
    log_p_steer = F.log_softmax(steered_logits.float(), dim=-1)
    kl_tok = torch.where(p_clean > 1e-12, p_clean * (p_clean.clamp_min(1e-12).log() - log_p_steer), torch.zeros_like(p_clean)).sum(dim=-1)
    mean_kl = float(((kl_tok * unaffected_mask).sum() / denom).item())

    clean_ok = (clean_logits.argmax(dim=-1) == rec_targets) & (unaffected_mask > 0.5)
    n_clean_ok = float(clean_ok.sum().item())
    if n_clean_ok < 0.5:
        return mean_kl, 0.0
    corrupted = clean_ok & (steered_logits.argmax(dim=-1) != rec_targets)
    return mean_kl, float(corrupted.sum().item() / n_clean_ok)


@torch.no_grad()
def evaluate_depth_extrapolation(
    model: BaseBenchModel,
    examples: list[ReasoningExample],
    *,
    depths: tuple[int, ...] = (1, 2, 4, 6, 8, 12),
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Evaluate exact accuracy, cell accuracy, and LDT lattice entropy across trained & unseen depths."""
    model.eval()
    dev = torch.device(device)
    batch = collate_to_device(examples, dev)
    max_d = max(depths)
    out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        supervision_steps=max_d,
        capture_states=False,
    )
    by_depth: dict[str, Any] = {}
    for d in depths:
        logits_d = out.logits_per_step[d - 1]
        preds_d = logits_d.argmax(dim=-1)
        res = evaluate_predictions_exact(examples, preds_d)
        by_depth[str(d)] = {
            "exact_acc": res["exact_acc"],
            "cell_acc": res["cell_acc"],
            "tier_exact": res["tier_exact"],
            "per_example_exact": res["per_example_exact"],
        }

    # For LDT: also compute lattice entropy contraction across steps
    lattice_diag: dict[str, Any] = {}
    if isinstance(model, LDTBenchModel) and out.lattice_probs_per_step:
        mask = batch["loss_mask"]  # [B, L]
        denom = mask.sum().clamp_min(1.0)
        entropies: list[float] = []
        gold_masses: list[float] = []
        tgt = batch["target_ids"]
        for a_s in out.lattice_probs_per_step:
            ent = -(a_s.clamp_min(1e-8) * a_s.clamp_min(1e-8).log()).sum(dim=-1)
            entropies.append(float(((ent * mask).sum() / denom).item()))
            gm = a_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
            gold_masses.append(float(((gm * mask).sum() / denom).item()))
        lattice_diag = {
            "entropy_step_0": entropies[0],
            "entropy_step_train": entropies[min(model.spec.supervision_steps - 1, len(entropies) - 1)],
            "entropy_step_max": entropies[-1],
            "entropy_drop_train": entropies[0] - entropies[min(model.spec.supervision_steps - 1, len(entropies) - 1)],
            "gold_mass_step_train": gold_masses[min(model.spec.supervision_steps - 1, len(gold_masses) - 1)],
            "gold_mass_step_max": gold_masses[-1],
        }

    return {
        "by_depth": by_depth,
        "train_depth": model.spec.supervision_steps,
        "exact_at_train_depth": by_depth[str(model.spec.supervision_steps)]["exact_acc"],
        "exact_at_depth_8": by_depth["8"]["exact_acc"] if "8" in by_depth else None,
        "exact_at_depth_12": by_depth["12"]["exact_acc"] if "12" in by_depth else None,
        "extrap_drop_4_to_8": (
            by_depth["8"]["exact_acc"] - by_depth[str(model.spec.supervision_steps)]["exact_acc"]
            if "8" in by_depth
            else 0.0
        ),
        "extrap_drop_4_to_12": (
            by_depth["12"]["exact_acc"] - by_depth[str(model.spec.supervision_steps)]["exact_acc"]
            if "12" in by_depth
            else 0.0
        ),
        "lattice_diag": lattice_diag,
    }


@torch.no_grad()
def evaluate_bpd_diagnostics(
    model: BaseBenchModel,
    examples: list[ReasoningExample],
    *,
    device: torch.device | str = "cpu",
    n_pairs: int = 64,
    n_shams: int = 3,
    patch_step: int = 1,
    seed: int = 20261216,
    run_weight_ablation: bool = True,
) -> dict[str, Any]:
    """Comprehensive post-training BPD mechanistic diagnostic suite.

    Measures:
    1. Exact FP64 spherical ``z``-channel causal steering vs 3 matched-chord orthogonal shams
       (``z_excess``, ``z_targeted_shift``, ``z_unaffected_kl``, ``z_unaffected_corruption``).
    2. Secondary channel (``y`` for TRM, explicit lattice ``a`` for LDT) causal steering vs shams.
    3. Cross-depth subspace stability (principal cosine between pass 1, pass 3, unseen pass 7)
       and cross-depth steering survival at unseen ``S=8``.
    4. Weight concentration (``stable_rank``, ``eff_rank``) & top-4 SVD ablation vs matched-energy random.
    """
    model.eval()
    dev = torch.device(device)
    pairs: DonorPairBatch = build_targeted_donor_pairs(examples, n_pairs=n_pairs, device=dev)
    rec = pairs.recipient_batch
    don = pairs.donor_batch
    t_mask = pairs.target_mask
    u_mask = pairs.unaffected_mask
    S_train = model.spec.supervision_steps
    p_step = min(max(int(patch_step), 0), S_train - 1)

    # Clean forward passes on recipient & donor at depth 8 (gives both S_train and unseen S=8!)
    S_max = max(S_train, 8)
    out_rec = model(
        rec["input_ids"],
        task_ids=rec["task_ids"],
        attn_mask=rec["attn_mask"],
        constraint_mask=rec.get("constraint_mask"),
        supervision_steps=S_max,
        capture_states=True,
    )
    out_don = model(
        don["input_ids"],
        task_ids=don["task_ids"],
        attn_mask=don["attn_mask"],
        constraint_mask=don.get("constraint_mask"),
        supervision_steps=S_max,
        capture_states=True,
    )

    clean_logits_train = out_rec.logits_per_step[S_train - 1]
    clean_logits_d8 = out_rec.logits_per_step[7]
    rec_z_p = out_rec.z_states[p_step]
    don_z_p = out_don.z_states[p_step]
    chord_z = donor_chord_cap(rec_z_p, don_z_p, max_angle_rad=math.pi / 2.0)

    # 1. Exact donor spherical tangent patch on `z` at pass `p_step`
    steered_z_cache: dict[str, Any] = {}

    def _run_z_patch(target_tensor: torch.Tensor, chord_tensor: torch.Tensor, depth: int) -> tuple[torch.Tensor, GeometryCertificate]:
        cert_holder: list[GeometryCertificate] = []

        def hook(s: int, kind: str, h: torch.Tensor) -> torch.Tensor:
            if s == p_step and kind == "z":
                # Only patch on positions present in batch
                steered, cert = fp64_sphere_steer(h, target_tensor, chord_tensor)
                cert_holder.append(cert)
                return steered
            return h

        o = model(
            rec["input_ids"],
            task_ids=rec["task_ids"],
            attn_mask=rec["attn_mask"],
            constraint_mask=rec.get("constraint_mask"),
            supervision_steps=depth,
            capture_states=False,
            intervention_fn=hook,
        )
        return o.logits_per_step[depth - 1], cert_holder[0]

    z_don_logits_train, z_cert = _run_z_patch(don_z_p, chord_z, S_train)
    z_don_logits_d8, _ = _run_z_patch(don_z_p, chord_z, 8)

    z_shift_vec, z_hit_vec = _bounded_donor_margin_shift(
        clean_logits_train, z_don_logits_train, rec["target_ids"], don["target_ids"], t_mask
    )
    z_shift_d8_vec, _ = _bounded_donor_margin_shift(
        clean_logits_d8, z_don_logits_d8, rec["target_ids"], don["target_ids"], t_mask
    )
    z_u_kl, z_u_corrupt = _unaffected_collateral_metrics(
        clean_logits_train, z_don_logits_train, rec["target_ids"], u_mask
    )

    # Matched-chord orthogonal random shams on `z`
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    z_sham_shifts_per_root: list[list[float]] = [[] for _ in range(rec["input_ids"].shape[0])]
    z_sham_means: list[float] = []
    all_certs_ok = z_cert.admitted
    for sh in range(n_shams):
        rand_dir = torch.randn(rec_z_p.shape, device=dev, dtype=rec_z_p.dtype, generator=gen)
        sh_logits, sh_cert = _run_z_patch(rand_dir, chord_z, S_train)
        all_certs_ok = all_certs_ok and sh_cert.admitted
        sh_shift, _ = _bounded_donor_margin_shift(
            clean_logits_train, sh_logits, rec["target_ids"], don["target_ids"], t_mask
        )
        z_sham_means.append(float(sh_shift.mean().item()))
        for idx, val in enumerate(sh_shift.detach().cpu().tolist()):
            z_sham_shifts_per_root[idx].append(float(val))

    z_mean_shift = float(z_shift_vec.mean().item())
    z_mean_sham = sum(z_sham_means) / max(1, len(z_sham_means))
    z_excess = z_mean_shift - z_mean_sham
    z_per_root_shift = [float(v) for v in z_shift_vec.detach().cpu().tolist()]
    z_per_root_excess = [
        z_per_root_shift[i] - (sum(z_sham_shifts_per_root[i]) / max(1, len(z_sham_shifts_per_root[i])))
        for i in range(len(z_per_root_shift))
    ]
    steered_z_cache = {
        "mean_donor_shift": z_mean_shift,
        "mean_donor_shift_d8": float(z_shift_d8_vec.mean().item()),
        "mean_donor_flip_rate": float(z_hit_vec.mean().item()),
        "mean_sham_shift": z_mean_sham,
        "z_excess": z_excess,
        "unaffected_kl": z_u_kl,
        "unaffected_corruption": z_u_corrupt,
        "selectivity_score": z_mean_shift - z_u_corrupt,
        "geometry_admitted": bool(all_certs_ok),
        "geometry_cert": z_cert.to_dict(),
        "per_root_shift": z_per_root_shift,
        "per_root_sham_shifts": z_sham_shifts_per_root,
        "per_root_excess": z_per_root_excess,
    }

    # 2. Secondary channel (`y` for TRM, explicit lattice `a` for LDT)
    sec_kind = "a" if isinstance(model, LDTBenchModel) else "y"
    rec_sec_p = out_rec.y_or_a_states[p_step]
    don_sec_p = out_don.y_or_a_states[p_step]
    if sec_kind == "y":
        chord_sec = donor_chord_cap(rec_sec_p, don_sec_p, max_angle_rad=math.pi / 2.0)

        def _run_sec_patch(target_tensor: torch.Tensor) -> tuple[torch.Tensor, GeometryCertificate]:
            cert_holder: list[GeometryCertificate] = []

            def hook(s: int, kind: str, h: torch.Tensor) -> torch.Tensor:
                if s == p_step and kind == "y":
                    st, ct = fp64_sphere_steer(h, target_tensor, chord_sec)
                    cert_holder.append(ct)
                    return st
                return h

            o = model(
                rec["input_ids"],
                task_ids=rec["task_ids"],
                attn_mask=rec["attn_mask"],
                constraint_mask=rec.get("constraint_mask"),
                supervision_steps=S_train,
                capture_states=False,
                intervention_fn=hook,
            )
            return o.logits_per_step[S_train - 1], cert_holder[0]

        sec_don_logits, sec_cert = _run_sec_patch(don_sec_p)
        sec_shift_vec, _ = _bounded_donor_margin_shift(
            clean_logits_train, sec_don_logits, rec["target_ids"], don["target_ids"], t_mask
        )
        sec_u_kl, sec_u_corrupt = _unaffected_collateral_metrics(
            clean_logits_train, sec_don_logits, rec["target_ids"], u_mask
        )
        sec_sham_vals = []
        for _ in range(n_shams):
            rd = torch.randn(rec_sec_p.shape, device=dev, dtype=rec_sec_p.dtype, generator=gen)
            sl, _ = _run_sec_patch(rd)
            sv, _ = _bounded_donor_margin_shift(
                clean_logits_train, sl, rec["target_ids"], don["target_ids"], t_mask
            )
            sec_sham_vals.append(float(sv.mean().item()))
        sec_mean_shift = float(sec_shift_vec.mean().item())
        sec_mean_sham = sum(sec_sham_vals) / max(1, len(sec_sham_vals))
        sec_summary = {
            "channel": "y",
            "mean_donor_shift": sec_mean_shift,
            "mean_sham_shift": sec_mean_sham,
            "excess": sec_mean_shift - sec_mean_sham,
            "unaffected_kl": sec_u_kl,
            "unaffected_corruption": sec_u_corrupt,
            "geometry_admitted": sec_cert.admitted,
        }
    else:
        # LDT explicit log-lattice channel `a`: blend log_a toward donor on allowed valid positions
        # Compare against matched-L2 random log-lattice perturbation on allowed positions!
        def _run_a_patch(delta_a: torch.Tensor) -> torch.Tensor:
            def hook(s: int, kind: str, h: torch.Tensor) -> torch.Tensor:
                if s == p_step and kind == "a":
                    return h + delta_a
                return h

            o = model(
                rec["input_ids"],
                task_ids=rec["task_ids"],
                attn_mask=rec["attn_mask"],
                constraint_mask=rec.get("constraint_mask"),
                supervision_steps=S_train,
                capture_states=False,
                intervention_fn=hook,
            )
            return o.logits_per_step[S_train - 1]

        # Compute clean donor direction in clamped log-lattice space (avoid -1e4 mask spikes)
        c_rec_a = rec_sec_p.clamp(min=-12.0)
        c_don_a = don_sec_p.clamp(min=-12.0)
        delta_don = 0.5 * (c_don_a - c_rec_a)
        dose_norm = delta_don.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        sec_don_logits = _run_a_patch(delta_don)
        sec_shift_vec, _ = _bounded_donor_margin_shift(
            clean_logits_train, sec_don_logits, rec["target_ids"], don["target_ids"], t_mask
        )
        sec_u_kl, sec_u_corrupt = _unaffected_collateral_metrics(
            clean_logits_train, sec_don_logits, rec["target_ids"], u_mask
        )
        sec_sham_vals = []
        for _ in range(n_shams):
            rd = torch.randn(delta_don.shape, device=dev, dtype=delta_don.dtype, generator=gen)
            rd = rd / rd.norm(dim=-1, keepdim=True).clamp_min(1e-6) * dose_norm
            sl = _run_a_patch(rd)
            sv, _ = _bounded_donor_margin_shift(
                clean_logits_train, sl, rec["target_ids"], don["target_ids"], t_mask
            )
            sec_sham_vals.append(float(sv.mean().item()))
        sec_mean_shift = float(sec_shift_vec.mean().item())
        sec_mean_sham = sum(sec_sham_vals) / max(1, len(sec_sham_vals))
        sec_summary = {
            "channel": "a_lattice",
            "mean_donor_shift": sec_mean_shift,
            "mean_sham_shift": sec_mean_sham,
            "excess": sec_mean_shift - sec_mean_sham,
            "unaffected_kl": sec_u_kl,
            "unaffected_corruption": sec_u_corrupt,
            "geometry_admitted": True,
        }

    # 3. Cross-depth subspace stability (principal cosines of `z` across passes 0, 1, 3, 7)
    def _flat_z(step_i: int) -> torch.Tensor:
        z_t = out_rec.z_states[step_i]
        m = rec["loss_mask"] > 0.5
        return z_t[m] if m.any() else z_t.reshape(-1, z_t.shape[-1])

    z_p1 = _flat_z(min(1, len(out_rec.z_states) - 1))
    z_p3 = _flat_z(min(S_train - 1, len(out_rec.z_states) - 1))
    z_p7 = _flat_z(min(7, len(out_rec.z_states) - 1))
    cos_1_to_3 = subspace_principal_cosine(z_p1, z_p3, k=8)
    cos_3_to_7 = subspace_principal_cosine(z_p3, z_p7, k=8)
    cos_1_to_7 = subspace_principal_cosine(z_p1, z_p7, k=8)

    s_z3 = torch.linalg.svdvals((z_p3 - z_p3.mean(0, keepdim=True)).float())
    z_eff_rank, z_stable_rank, _ = _effective_and_stable_rank(s_z3)

    # 4. Shared weight spectral concentration & optional top-4 SVD ablation vs matched-energy random
    weight_eff_ranks: list[float] = []
    weight_stable_ranks: list[float] = []
    weight_top4_energies: list[float] = []
    for _name, p in model.shared_core_weight_matrices():
        sv = torch.linalg.svdvals(p.detach().float())
        er, sr, t4 = _effective_and_stable_rank(sv)
        weight_eff_ranks.append(er)
        weight_stable_ranks.append(sr)
        weight_top4_energies.append(t4)

    ablation_summary: dict[str, Any] = {}
    if run_weight_ablation:
        clean_res = evaluate_predictions_exact(examples, clean_logits_train.argmax(dim=-1))
        clean_ex = clean_res["exact_acc"]

        # Top-4 SVD removal across shared core weight matrices
        orig_weights = [(name, p, p.detach().clone()) for name, p in model.shared_core_weight_matrices()]
        top4_removed_norms: dict[str, float] = {}
        for name, p, w0 in orig_weights:
            top4, info = canonical_svd_project(w0, rank=4, preserve_frobenius_norm=False)
            p.copy_(w0 - top4)
            top4_removed_norms[name] = info["proj_norm"]
        out_top4 = model(
            rec["input_ids"],
            task_ids=rec["task_ids"],
            attn_mask=rec["attn_mask"],
            constraint_mask=rec.get("constraint_mask"),
            supervision_steps=S_train,
        )
        top4_res = evaluate_predictions_exact(examples, out_top4.final_logits.argmax(dim=-1))

        # Matched-energy random rank-4 subspace removal
        for name, p, w0 in orig_weights:
            rand_rem = random_subspace_project(w0, rank=4, generator=gen, match_target_norm=top4_removed_norms[name])
            p.copy_(w0 - rand_rem)
        out_rand4 = model(
            rec["input_ids"],
            task_ids=rec["task_ids"],
            attn_mask=rec["attn_mask"],
            constraint_mask=rec.get("constraint_mask"),
            supervision_steps=S_train,
        )
        rand4_res = evaluate_predictions_exact(examples, out_rand4.final_logits.argmax(dim=-1))

        # Restore exact weights
        for _name, p, w0 in orig_weights:
            p.copy_(w0)

        ablation_summary = {
            "clean_exact": clean_ex,
            "top4_svd_ablation_exact": top4_res["exact_acc"],
            "top4_svd_ablation_drop": clean_ex - top4_res["exact_acc"],
            "matched_energy_random_exact": rand4_res["exact_acc"],
            "matched_energy_random_drop": clean_ex - rand4_res["exact_acc"],
            "svd_vs_random_necessity_gap": (clean_ex - top4_res["exact_acc"]) - (clean_ex - rand4_res["exact_acc"]),
        }

    # v2c active components if applicable
    v2c_active = {
        name: mod.active_component_count() for name, mod in model.bpd_factor_sites() if mod.use_v2c
    }

    return {
        "z_channel": steered_z_cache,
        "secondary_channel": sec_summary,
        "cross_depth": {
            "z_cos_p1_p3": cos_1_to_3,
            "z_cos_p3_p7": cos_3_to_7,
            "z_cos_p1_p7": cos_1_to_7,
            "z_eff_rank_p3": z_eff_rank,
            "z_stable_rank_p3": z_stable_rank,
        },
        "weights": {
            "mean_eff_rank": sum(weight_eff_ranks) / max(1, len(weight_eff_ranks)),
            "mean_stable_rank": sum(weight_stable_ranks) / max(1, len(weight_stable_ranks)),
            "mean_top4_energy": sum(weight_top4_energies) / max(1, len(weight_top4_energies)),
        },
        "weight_ablation": ablation_summary,
        "v2c_active_components": v2c_active,
    }


def _fmt_frac(val: float, places: int = 6) -> str:
    clipped = max(-1.0, min(1.0, float(val)))
    return f"{clipped:.{places}f}"


def build_evalmath_pilot_spec(
    *,
    experiment_id: str,
    independent_unit: str,
    unit_ids: list[str],
    paired_effects: list[float],
    sham_effects_per_unit: list[list[float]],
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.10",
    measurement_resolution: str = "0.001",
    planned_comparisons: int = 1,
    confirm_units_planned: int = 64,
    units_independent: bool = True,
) -> dict[str, Any]:
    """Emit a schema-version-1 EvalMath preflight pilot JSON payload."""
    assert len(unit_ids) == len(paired_effects) == len(sham_effects_per_unit)
    pilot_rows = [
        {
            "unit_id": uid,
            "paired_effect": _fmt_frac(eff),
            "sham_effects": [_fmt_frac(s) for s in shams],
        }
        for uid, eff, shams in zip(unit_ids, paired_effects, sham_effects_per_unit)
    ]
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": bool(units_independent),
        "alpha": "0.05",
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot": pilot_rows,
    }
