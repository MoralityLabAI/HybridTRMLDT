"""Lightweight BPD longitudinal mechanistic instrumentation for TRM-FOUNDRY-01.

Implements:
- FDN-06 exact FP64 spherical tangent steering with GeometryCertificate verification
- Gradient covariance and low-rank update geometry
- Layer-local PCA and weight SVD across checkpoints
- Injection projection sensitivity (PCA vs weight-SVD vs matched random)
- Answer-state (y) vs reasoning-state (z) causal activation patching vs matched random shams
- Weight-component SVD ablations vs Frobenius-norm-matched random subspace ablations
- Cross-checkpoint direction transportability & emergence-before-accuracy diagnostics
- EvalMath-ready paired root-level causal contrast + matched sham pilot JSON emitter
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

import torch
import torch.nn.functional as F

from .datasets import ReasoningExample, collate_examples, verify_prediction
from .engine import compute_foundry_loss
from .models import BaseFoundryModel
from .registry import TrainingRecipe


@dataclass
class GeometryCertificate:
    radius_max_err: float
    chord_max_err: float
    mean_delivered_chord: float
    mean_recipient_norm: float
    mean_donor_norm: float
    admitted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fp64_sphere_steer(
    x: torch.Tensor,
    target_or_dir: torch.Tensor,
    chord: torch.Tensor,
    *,
    is_point: bool = True,
) -> tuple[torch.Tensor, GeometryCertificate]:
    """Exact per-token spherical tangent rotation in FP64 preserving ||x|| and matching chord."""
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
        mean_donor_norm=float(tf.norm(dim=-1).mean().item()),
        admitted=(rad_err <= scale_tol and chord_err <= scale_tol),
    )
    return out, cert


def donor_chord_cap(x: torch.Tensor, donor: torch.Tensor, max_angle_rad: float = math.pi / 2.0) -> torch.Tensor:
    """Compute per-token spherical chord from x toward donor capped at max_angle_rad."""
    xf = x.detach().to(dtype=torch.float64)
    df = donor.detach().to(dtype=torch.float64)
    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = F.cosine_similarity(xf, df, dim=-1, eps=1e-12).clamp(-1.0, 1.0).unsqueeze(-1)
    angle = torch.acos(cos).clamp(max=max_angle_rad)
    return 2.0 * r * torch.sin(angle / 2.0)


def _effective_rank_from_svals(s: torch.Tensor) -> tuple[float, float, float]:
    s_sum = float(s.sum().item())
    s_sq = float((s * s).sum().item())
    if s_sum <= 1e-12 or s_sq <= 1e-12:
        return 0.0, 0.0, 0.0
    p = (s / s_sum).clamp_min(1e-12)
    eff_rank = float(math.exp(float(-(p * torch.log(p)).sum().item())))
    stable_rank = float(s_sq / (float(s[0].item()) ** 2 + 1e-12))
    top4 = float((s[:4] * s[:4]).sum().item() / s_sq)
    return eff_rank, stable_rank, top4


def analyze_gradient_covariance(
    model: BaseFoundryModel,
    examples: list[ReasoningExample],
    recipe: TrainingRecipe,
    *,
    n_batches: int = 8,
    batch_size: int = 8,
    supervision_target_mode: str = "final",
) -> dict[str, Any]:
    """Measure low-rank update / gradient covariance geometry across independent minibatches."""
    model.eval()
    target_params = [
        (name, p)
        for name, p in model.named_parameters()
        if p.requires_grad and p.ndim == 2 and ("net.blocks" in name or "mixer" in name or "gru_cell" in name)
    ][:6]
    if not target_params:
        target_params = [(name, p) for name, p in model.named_parameters() if p.requires_grad and p.ndim == 2][:4]

    per_param_grads: dict[str, list[torch.Tensor]] = {n: [] for n, _ in target_params}
    usable = min(n_batches, max(1, len(examples) // max(1, batch_size)))

    for b_idx in range(usable):
        chunk = examples[b_idx * batch_size : (b_idx + 1) * batch_size]
        if not chunk:
            break
        batch = collate_examples(chunk)
        model.zero_grad(set_to_none=True)
        out = model(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=batch["attn_mask"],
            constraint_mask=batch.get("constraint_mask"),
        )
        loss, _ = compute_foundry_loss(out, batch, recipe, supervision_target_mode)
        loss.backward()
        for name, p in target_params:
            if p.grad is not None:
                per_param_grads[name].append(p.grad.detach().float().reshape(-1).clone())
    model.zero_grad(set_to_none=True)

    layer_stats: dict[str, dict[str, Any]] = {}
    eff_ranks: list[float] = []
    top1_shares: list[float] = []
    for name, vecs in per_param_grads.items():
        if len(vecs) < 2:
            continue
        mat = torch.stack(vecs, dim=0)  # [M, P]
        # Gram matrix M x M avoids huge SVD when P is millions of params!
        gram = mat @ mat.T
        eigvals = torch.linalg.eigvalsh(gram).clamp_min(0.0).flip(0)
        svals = torch.sqrt(eigvals.clamp_min(0.0))
        er, sr, top4 = _effective_rank_from_svals(svals)
        top1_var = float(eigvals[0].item() / eigvals.sum().clamp_min(1e-12).item())
        layer_stats[name] = {
            "n_samples": len(vecs),
            "effective_rank": round(er, 3),
            "stable_rank": round(sr, 3),
            "top1_variance_ratio": round(top1_var, 4),
            "top4_energy_ratio": round(top4, 4),
            "mean_grad_norm": round(float(mat.norm(dim=-1).mean().item()), 5),
        }
        eff_ranks.append(er)
        top1_shares.append(top1_var)

    return {
        "n_batches": usable,
        "mean_grad_effective_rank": round(sum(eff_ranks) / max(len(eff_ranks), 1), 3),
        "mean_top1_variance_ratio": round(sum(top1_shares) / max(len(top1_shares), 1), 4),
        "per_layer": layer_stats,
    }


@torch.no_grad()
def analyze_activation_pca(
    model: BaseFoundryModel,
    examples: list[ReasoningExample],
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Compute layer-local PCA/SVD on y and z states across recursion steps, returning summary + bases."""
    model.eval()
    batch = collate_examples(examples)
    out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        record_trace=True,
        capture_states=True,
    )
    traces = out.traces
    mid_idx = len(traces) // 2
    fin_idx = len(traces) - 1

    summary: dict[str, Any] = {}
    bases: dict[str, torch.Tensor] = {}
    for label, tr in (("mid", traces[mid_idx]), ("final", traces[fin_idx])):
        for st_name, tensor in (("y", tr.y_state), ("z", tr.z_state)):
            if tensor is None:
                continue
            mat = tensor.float().reshape(-1, tensor.shape[-1])
            mat_c = mat - mat.mean(dim=0, keepdim=True)
            _, s, vh = torch.linalg.svd(mat_c, full_matrices=False)
            er, sr, top4 = _effective_rank_from_svals(s)
            key = f"{label}_{st_name}"
            summary[key] = {
                "step_idx": int(tr.step_idx),
                "effective_rank": round(er, 3),
                "stable_rank": round(sr, 3),
                "top4_energy_ratio": round(top4, 4),
                "mean_norm": round(float(mat.norm(dim=-1).mean().item()), 4),
            }
            bases[key] = vh[: min(16, vh.shape[0])].detach().cpu()  # [k, D]

    # Alignment between y and z top subspaces at final step
    if "final_y" in bases and "final_z" in bases:
        k = min(8, bases["final_y"].shape[0], bases["final_z"].shape[0])
        s_align = torch.linalg.svdvals(bases["final_y"][:k] @ bases["final_z"][:k].T)
        summary["yz_top8_mean_principal_cos"] = round(float(s_align.mean().item()), 4)
    return summary, bases


@torch.no_grad()
def analyze_injection_sensitivity(
    model: BaseFoundryModel,
    examples: list[ReasoningExample],
    pca_bases: dict[str, torch.Tensor],
    *,
    dose_angle_rad: float = 0.25,
    seed: int = 101,
) -> dict[str, Any]:
    """Measure logit and verifier sensitivity to equal-chord injections along PCA vs random directions."""
    model.eval()
    batch = collate_examples(examples)
    clean_out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        record_trace=True,
        capture_states=True,
    )
    traces = clean_out.traces
    cut_trace = traces[len(traces) // 2]
    cut_step = cut_trace.step_idx
    clean_logits = clean_out.final_logits.float()

    results: dict[str, dict[str, float]] = {}
    D = model.spec.d_model
    gen = torch.Generator().manual_seed(seed)

    for state_name in ("y", "z"):
        basis = pca_bases.get(f"mid_{state_name}")
        if basis is None or basis.shape[0] == 0:
            continue
        pca_dir = basis[0].view(1, 1, D)
        rand_vec = torch.randn((1, 1, D), generator=gen)
        rand_vec = rand_vec / rand_vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        for mode_label, direction in (("pca_top1", pca_dir), ("random_matched", rand_vec)):
            certs_ok = True

            def _hook(step_id: int, sname: str, tensor: torch.Tensor) -> torch.Tensor:
                nonlocal certs_ok
                if step_id == cut_step and sname == state_name:
                    r = tensor.detach().float().norm(dim=-1, keepdim=True)
                    chord = 2.0 * r * math.sin(dose_angle_rad / 2.0)
                    steered, cert = fp64_sphere_steer(tensor, direction.expand_as(tensor), chord, is_point=False)
                    certs_ok = certs_ok and cert.admitted
                    return steered
                return tensor

            pert_out = model(
                batch["input_ids"],
                task_ids=batch["task_ids"],
                attn_mask=batch["attn_mask"],
                constraint_mask=batch.get("constraint_mask"),
                intervention_fn=_hook,
            )
            diff = (pert_out.final_logits.float() - clean_logits).norm(dim=-1).mean().item()
            kl = F.kl_div(
                F.log_softmax(pert_out.final_logits.float(), dim=-1),
                F.softmax(clean_logits, dim=-1),
                reduction="batchmean",
            ).item()
            results[f"{state_name}_{mode_label}"] = {
                "mean_logit_l2_shift": round(float(diff), 5),
                "mean_kl": round(float(kl), 5),
                "geometry_admitted": bool(certs_ok),
            }
    return results


def _score_panel_cells(
    examples: list[ReasoningExample],
    logits: torch.Tensor,
    target_override: list[list[int]] | None = None,
) -> tuple[list[int], list[list[bool]], list[float]]:
    preds = logits.argmax(dim=-1)
    solved: list[int] = []
    cell_flags: list[list[bool]] = []
    margins: list[float] = []
    for i, ex in enumerate(examples):
        L = len(ex.target_ids)
        pseq = preds[i, :L].tolist()
        tgt = target_override[i] if target_override is not None else ex.target_ids
        scored = [p for p, m in enumerate(ex.loss_mask) if m > 0] or list(range(L))
        flags = [pseq[p] == tgt[p] for p in scored]
        cell_flags.append(flags)
        if target_override is None:
            solved.append(1 if verify_prediction(ex, pseq)["solved"] else 0)
        else:
            solved.append(1 if all(flags) else 0)
        # Mean logit of target token minus best rival logit
        m_vals = []
        for p in scored:
            row = logits[i, p].float()
            t_val = float(row[tgt[p]].item())
            masked = row.clone()
            masked[tgt[p]] = -1e9
            m_vals.append(t_val - float(masked.max().item()))
        margins.append(sum(m_vals) / max(len(m_vals), 1))
    return solved, cell_flags, margins


@torch.no_grad()
def run_yz_causal_patching(
    model: BaseFoundryModel,
    recipients: list[ReasoningExample],
    donors: list[ReasoningExample],
    *,
    max_angle_rad: float = math.pi / 2.0,
    sham_seeds: tuple[int, ...] = (11, 23, 37),
    subspace_basis: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """FDN-06 spherical causal patching comparing y-only, z-only, y+z, and equal-chord random shams.

    Each (recipient[i], donor[i]) corresponds to an independent dev root i, enabling direct
    EvalMath root-level paired causal contrast and matched-sham calibration!
    """
    assert len(recipients) == len(donors) and len(recipients) >= 4
    model.eval()
    rec_batch = collate_examples(recipients)
    don_batch = collate_examples(donors)

    rec_clean = model(
        rec_batch["input_ids"],
        task_ids=rec_batch["task_ids"],
        attn_mask=rec_batch["attn_mask"],
        constraint_mask=rec_batch.get("constraint_mask"),
        record_trace=True,
        record_inner_traces=True,
        capture_states=True,
    )
    don_clean = model(
        don_batch["input_ids"],
        task_ids=don_batch["task_ids"],
        attn_mask=don_batch["attn_mask"],
        constraint_mask=don_batch.get("constraint_mask"),
        record_trace=True,
        record_inner_traces=True,
        capture_states=True,
    )

    # Identify a mid-trajectory z_update and its immediately following y_update
    y_traces = [t for t in rec_clean.traces if t.kind in ("y_update", "h_update")]
    z_traces = [t for t in rec_clean.traces if t.kind == "z_update"]
    mid_y_idx = len(y_traces) // 2
    y_cut_step = y_traces[mid_y_idx].step_idx
    if z_traces:
        # Pick the z_update right before mid_y_idx
        z_before = [t for t in z_traces if t.step_idx < y_cut_step]
        z_cut_trace_rec = z_before[-1] if z_before else z_traces[len(z_traces) // 2]
        z_cut_step = z_cut_trace_rec.step_idx
        z_don_state = next(t.z_state for t in don_clean.traces if t.step_idx == z_cut_step)
    else:
        z_cut_step = y_cut_step
        z_don_state = next(t.z_state for t in don_clean.traces if t.step_idx == y_cut_step)
    y_don_state = next(t.y_state for t in don_clean.traces if t.step_idx == y_cut_step)
    assert y_don_state is not None and z_don_state is not None

    rec_solved_0, rec_cells_0, rec_margin_0 = _score_panel_cells(recipients, rec_clean.final_logits)
    donor_targets = [d.target_ids for d in donors]
    _, don_cells_0, don_margin_0 = _score_panel_cells(recipients, rec_clean.final_logits, target_override=donor_targets)

    def _run_condition(
        patch_y: bool,
        patch_z: bool,
        random_sham_seed: int | None = None,
        basis_override: dict[str, torch.Tensor] | None = None,
    ) -> dict[str, Any]:
        certs: list[GeometryCertificate] = []
        gen = torch.Generator().manual_seed(random_sham_seed) if random_sham_seed is not None else None

        def _hook(step_id: int, sname: str, tensor: torch.Tensor) -> torch.Tensor:
            target_don: torch.Tensor | None = None
            if patch_y and step_id == y_cut_step and sname == "y":
                target_don = y_don_state
            elif patch_z and step_id == z_cut_step and sname == "z":
                target_don = z_don_state
            if target_don is None:
                return tensor

            chord = donor_chord_cap(tensor, target_don, max_angle_rad=max_angle_rad)
            if random_sham_seed is not None:
                assert gen is not None
                rand_dir = torch.randn(tensor.shape, generator=gen, dtype=tensor.dtype)
                steered, cert = fp64_sphere_steer(tensor, rand_dir, chord, is_point=False)
            elif basis_override is not None and sname in basis_override:
                # Project donor-recipient delta onto provided basis (cross-checkpoint transport!)
                B_mat = basis_override[sname].to(dtype=torch.float64)  # [k, D]
                delta = (target_don.detach().to(dtype=torch.float64) - tensor.detach().to(dtype=torch.float64))
                proj = (delta @ B_mat.T) @ B_mat
                # Keep exact same delivered chord as native direction for fair physical-dose match
                steered, cert = fp64_sphere_steer(tensor, proj.to(dtype=tensor.dtype), chord, is_point=False)
            else:
                steered, cert = fp64_sphere_steer(tensor, target_don, chord, is_point=True)
            certs.append(cert)
            return steered

        out = model(
            rec_batch["input_ids"],
            task_ids=rec_batch["task_ids"],
            attn_mask=rec_batch["attn_mask"],
            constraint_mask=rec_batch.get("constraint_mask"),
            intervention_fn=_hook,
        )
        _, rec_cells_1, rec_margin_1 = _score_panel_cells(recipients, out.final_logits)
        don_solved_1, don_cells_1, don_margin_1 = _score_panel_cells(
            recipients, out.final_logits, target_override=donor_targets
        )

        # Compute per-root bounded donor-steering effect in [-1, 1]:
        # donor cell match gain (fraction of scored tokens shifted to donor answer!)
        per_root_donor_gain: list[float] = []
        per_root_margin_shift: list[float] = []
        rec_recovery_num = rec_recovery_den = 0
        rec_corrupt_num = rec_corrupt_den = 0

        for i in range(len(recipients)):
            dc0 = sum(don_cells_0[i]) / max(len(don_cells_0[i]), 1)
            dc1 = sum(don_cells_1[i]) / max(len(don_cells_1[i]), 1)
            per_root_donor_gain.append(dc1 - dc0)
            # Bounded logit margin transfer toward donor
            dm = don_margin_1[i] - don_margin_0[i]
            per_root_margin_shift.append(math.tanh(dm / 4.0))

            for ok0, ok1 in zip(rec_cells_0[i], rec_cells_1[i]):
                if not ok0:
                    rec_recovery_den += 1
                    if ok1:
                        rec_recovery_num += 1
                else:
                    rec_corrupt_den += 1
                    if not ok1:
                        rec_corrupt_num += 1

        return {
            "mean_donor_cell_gain": round(sum(per_root_donor_gain) / len(per_root_donor_gain), 5),
            "mean_bounded_donor_margin_shift": round(sum(per_root_margin_shift) / len(per_root_margin_shift), 5),
            "donor_exact_match_rate": round(sum(don_solved_1) / len(don_solved_1), 5),
            "recipient_recovery_rate": round(rec_recovery_num / rec_recovery_den, 5) if rec_recovery_den else 0.0,
            "recipient_corruption_rate": round(rec_corrupt_num / rec_corrupt_den, 5) if rec_corrupt_den else 0.0,
            "geometry_all_admitted": all(c.admitted for c in certs) if certs else False,
            "mean_delivered_chord": round(sum(c.mean_delivered_chord for c in certs) / max(len(certs), 1), 5),
            "per_root_donor_gain": per_root_donor_gain,
            "per_root_margin_shift": per_root_margin_shift,
        }

    arms: dict[str, dict[str, Any]] = {
        "patch_y_only": _run_condition(True, False),
        "patch_z_only": _run_condition(False, True),
        "patch_yz_both": _run_condition(True, True),
    }
    if subspace_basis is not None:
        arms["transport_y_subspace"] = _run_condition(True, False, basis_override=subspace_basis)
        arms["transport_z_subspace"] = _run_condition(False, True, basis_override=subspace_basis)

    sham_runs: dict[str, list[dict[str, Any]]] = {"y": [], "z": [], "yz": []}
    for s in sham_seeds:
        sham_runs["y"].append(_run_condition(True, False, random_sham_seed=s))
        sham_runs["z"].append(_run_condition(False, True, random_sham_seed=s))
        sham_runs["yz"].append(_run_condition(True, True, random_sham_seed=s))

    sham_summary = {}
    for k, runs in sham_runs.items():
        sham_summary[f"sham_{k}"] = {
            "mean_donor_cell_gain": round(sum(r["mean_donor_cell_gain"] for r in runs) / len(runs), 5),
            "mean_bounded_donor_margin_shift": round(
                sum(r["mean_bounded_donor_margin_shift"] for r in runs) / len(runs), 5
            ),
            "recipient_corruption_rate": round(sum(r["recipient_corruption_rate"] for r in runs) / len(runs), 5),
            "geometry_all_admitted": all(r["geometry_all_admitted"] for r in runs),
        }

    return {
        "n_pairs": len(recipients),
        "y_cut_step": int(y_cut_step),
        "z_cut_step": int(z_cut_step),
        "clean_recipient_exact": round(sum(rec_solved_0) / len(rec_solved_0), 5),
        "arms": {
            name: {k: v for k, v in data.items() if not k.startswith("per_root_")}
            for name, data in arms.items()
        },
        "shams": sham_summary,
        "raw_per_root": {
            "root_ids": [ex.root_id for ex in recipients],
            "patch_y_margin": arms["patch_y_only"]["per_root_margin_shift"],
            "patch_z_margin": arms["patch_z_only"]["per_root_margin_shift"],
            "patch_yz_margin": arms["patch_yz_both"]["per_root_margin_shift"],
            "sham_y_margins": [r["per_root_margin_shift"] for r in sham_runs["y"]],
            "sham_z_margins": [r["per_root_margin_shift"] for r in sham_runs["z"]],
            "sham_yz_margins": [r["per_root_margin_shift"] for r in sham_runs["yz"]],
            "patch_y_donor_gain": arms["patch_y_only"]["per_root_donor_gain"],
            "patch_z_donor_gain": arms["patch_z_only"]["per_root_donor_gain"],
            "patch_yz_donor_gain": arms["patch_yz_both"]["per_root_donor_gain"],
            "sham_yz_donor_gains": [r["per_root_donor_gain"] for r in sham_runs["yz"]],
        },
    }


@torch.no_grad()
def run_weight_svd_ablation(
    model: BaseFoundryModel,
    examples: list[ReasoningExample],
    *,
    ranks: tuple[int, ...] = (4, 16),
    seed: int = 77,
) -> dict[str, Any]:
    """Compare removing top-k weight SVD components vs bottom-k vs norm-matched random rank-k."""
    model.eval()
    batch = collate_examples(examples)
    clean_logits = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
    ).final_logits
    clean_solved, clean_cells, _ = _score_panel_cells(examples, clean_logits)
    clean_exact = sum(clean_solved) / len(clean_solved)

    target_weights = [
        (name, p)
        for name, p in model.named_parameters()
        if p.ndim == 2 and ("net.blocks" in name or "mixer" in name or "post_mlp" in name)
    ]
    orig_state = {name: p.detach().clone() for name, p in target_weights}
    out: dict[str, Any] = {"clean_exact": round(clean_exact, 5), "ablations": {}}

    for r in ranks:
        for mode in ("top_svd", "bottom_svd", "random_norm_matched"):
            gen = torch.Generator().manual_seed(seed + r)
            total_removed_energy = 0.0
            total_orig_energy = 0.0

            for name, p in target_weights:
                w = orig_state[name].float()
                u, s, vh = torch.linalg.svd(w, full_matrices=False)
                k = min(r, s.numel() // 2)
                if k < 1:
                    continue
                if mode == "top_svd":
                    rem = (u[:, :k] * s[:k]) @ vh[:k, :]
                elif mode == "bottom_svd":
                    rem = (u[:, -k:] * s[-k:]) @ vh[-k:, :]
                else:
                    # Frobenius-norm matched to top_svd removal on a random rank-k subspace
                    top_norm = float((s[:k] ** 2).sum().sqrt().item())
                    q_l, _ = torch.linalg.qr(torch.randn((w.shape[0], k), generator=gen), mode="reduced")
                    q_r, _ = torch.linalg.qr(torch.randn((w.shape[1], k), generator=gen), mode="reduced")
                    proj = q_l @ (q_l.T @ w @ q_r) @ q_r.T
                    pnorm = float(proj.norm().item())
                    rem = proj * (top_norm / max(pnorm, 1e-12))
                p.copy_((w - rem).to(dtype=p.dtype))
                total_removed_energy += float((rem ** 2).sum().item())
                total_orig_energy += float((w ** 2).sum().item())

            pert_logits = model(
                batch["input_ids"],
                task_ids=batch["task_ids"],
                attn_mask=batch["attn_mask"],
                constraint_mask=batch.get("constraint_mask"),
            ).final_logits
            pert_solved, pert_cells, _ = _score_panel_cells(examples, pert_logits)
            pert_exact = sum(pert_solved) / len(pert_solved)

            cor_num = cor_den = rec_num = rec_den = 0
            for c0, c1 in zip(clean_cells, pert_cells):
                for ok0, ok1 in zip(c0, c1):
                    if ok0:
                        cor_den += 1
                        if not ok1:
                            cor_num += 1
                    else:
                        rec_den += 1
                        if ok1:
                            rec_num += 1

            out["ablations"][f"r{r}_{mode}"] = {
                "rank": r,
                "mode": mode,
                "exact_acc": round(pert_exact, 5),
                "exact_drop": round(clean_exact - pert_exact, 5),
                "cell_corruption_rate": round(cor_num / cor_den, 5) if cor_den else 0.0,
                "cell_recovery_rate": round(rec_num / rec_den, 5) if rec_den else 0.0,
                "removed_energy_ratio": round(total_removed_energy / max(total_orig_energy, 1e-12), 5),
            }
            # Restore weights cleanly
            for name, p in target_weights:
                p.copy_(orig_state[name])

    return out


def build_evalmath_preflight_spec(
    *,
    experiment_id: str,
    independent_unit: str,
    root_ids: list[str],
    paired_effects: list[float],
    sham_effects_per_root: list[list[float]],
    scientific_min_effect: str = "0.05",
    target_effect: str = "0.20",
    measurement_resolution: str = "0.01",
    planned_comparisons: int = 3,
    confirm_units_planned: int = 64,
    alpha: str = "0.05",
) -> dict[str, Any]:
    """Emit a strict EvalMath/mechinterp-power preflight JSON spec using exact decimal strings."""
    pilot_rows = []
    for rid, eff, shams in zip(root_ids, paired_effects, sham_effects_per_root):
        e_clamped = max(-1.0, min(1.0, float(eff)))
        s_clamped = [f"{max(-1.0, min(1.0, float(z))):.6f}" for z in shams]
        pilot_rows.append({
            "unit_id": str(rid),
            "paired_effect": f"{e_clamped:.6f}",
            "sham_effects": s_clamped,
        })
    return {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": independent_unit,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "alpha": alpha,
        "scientific_min_effect": scientific_min_effect,
        "target_effect": target_effect,
        "measurement_resolution": measurement_resolution,
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": int(planned_comparisons),
        "confirm_units_planned": int(confirm_units_planned),
        "pilot": pilot_rows,
    }


def compute_subspace_alignment(basis_a: torch.Tensor, basis_b: torch.Tensor, k: int = 8) -> float:
    """Mean cosine of principal angles between two top-k orthonormal bases."""
    ka = min(k, basis_a.shape[0], basis_b.shape[0])
    if ka < 1:
        return 0.0
    s = torch.linalg.svdvals(basis_a[:ka].float() @ basis_b[:ka].float().T)
    return round(float(s.mean().item()), 5)
