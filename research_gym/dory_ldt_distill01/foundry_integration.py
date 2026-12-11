"""Phase F: TRM Foundry trace export, 5-20M width scaling, trajectory capture, and BPD/PCA/TinyLoRA analysis.

Exports strictly host-verified training traces (zero dev/sealed leakage), benchmarks
student widths 1088, 1280, 1664, and 2176 on CPU, captures checkpoints/minibatches/
y-z trajectories/gradients, and studies resulting circuits via exact FP64 spherical
BPD steering (with GeometryCertificate + EvalMath preflight), PCA, and TinyLoRA SVD.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
import copy
import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

try:
    from . import gym, noncanonical_gym as ng, student
except ImportError:
    import gym
    import noncanonical_gym as ng
    import student

FOUNDRY_WIDTHS = (1088, 1280, 1664, 2176)
EVALMATH_PREFLIGHT = Path(
    r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath\skills\evalmath-mechinterp-power\scripts\preflight.py"
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _effective_and_stable_rank(svals: torch.Tensor) -> dict[str, float]:
    s = svals.detach().float()
    if s.numel() == 0 or float(s.sum().item()) <= 1e-12:
        return {"effective_rank": 0.0, "stable_rank": 0.0, "top1_var": 0.0, "top4_var": 0.0, "top8_var": 0.0}
    s_sq = s * s
    tot_sq = float(s_sq.sum().item())
    p = (s / s.sum()).clamp_min(1e-12)
    eff_rank = float(math.exp(float(-(p * torch.log(p)).sum().item())))
    stable_rank = float(tot_sq / (float(s[0].item()) ** 2 + 1e-12))
    return {
        "effective_rank": round(eff_rank, 4),
        "stable_rank": round(stable_rank, 4),
        "top1_var": round(float(s_sq[:1].sum().item() / tot_sq), 4),
        "top4_var": round(float(s_sq[:4].sum().item() / tot_sq), 4),
        "top8_var": round(float(s_sq[:8].sum().item() / tot_sq), 4),
    }


# ---------------------------------------------------------------------------
# 1. Verifier-approved TRM Foundry & DataGoblin-compatible trace export
# ---------------------------------------------------------------------------


def export_foundry_traces(
    *,
    out_dir: Path,
    canonical_sources: list[dict[str, Any]],
    noncanonical_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    """Re-verify and export train-only accepted teacher traces for TRM Foundry."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    foundry_path = out_dir / "foundry_verified_traces.jsonl"
    dg_path = out_dir / "datagoblin_compatible_episodes.jsonl"

    foundry_rows: list[dict[str, Any]] = []
    dg_rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    counts_by_lane: dict[str, int] = {}

    for src in canonical_sources:
        roster_p = Path(src["roster"])
        harvest_p = Path(src["harvest"])
        manifest_p = harvest_p.with_suffix(".manifest.json")
        rows = json.loads(roster_p.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        good, repaired, is_fixture = gym.accepted(rows, harvest_p)
        if is_fixture:
            raise ValueError("Refusing to export fixture traces into live Foundry bundle")
        by_id = {r["id"]: r for r in rows if r["split"] == "train"}
        h_sha = gym.sha(harvest_p)
        ident = manifest.get("identity") or {}
        lane = src.get("lane") or f"canonical_l{ident.get('operator_reported_loops', 'unk')}"
        for rid, cert in sorted(good.items()):
            r = by_id[rid]
            if r["split"] != "train":
                continue
            dedup_key = f"{lane}::{rid}"
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            # Re-verify strictly before export
            v = gym.verify(r, json.dumps(cert))
            if not v["valid"]:
                raise ValueError(f"Re-verification failed on {rid}")
            ana = gym.solve(r)
            rec = {
                "schema": "trm_foundry.dory_teacher_trace.v1",
                "id": f"dory-ldt-distill-01::{lane}::{rid[:16]}",
                "query_id": rid,
                "world": r["world"],
                "family": r["family"],
                "lane": lane,
                "split": "train_only",
                "verified": True,
                "repaired": rid in repaired,
                "canonical_match": cert == ana,
                "program_length": len(cert["states"]),
                "input_spec": {"table": r["table"], "spec": r["spec"], "start": r["start"], "depth": r["depth"]},
                "certificate": cert,
                "provenance": {
                    "model_sha256": ident.get("model_sha256"),
                    "runtime_revision": ident.get("runtime_revision"),
                    "teacher_loops": ident.get("operator_reported_loops"),
                    "cache": ident.get("cache"),
                    "harvest_sha256": h_sha,
                },
            }
            foundry_rows.append(rec)
            counts_by_lane[lane] = counts_by_lane.get(lane, 0) + 1
            dg_rows.append(
                {
                    "schema": "datagoblin.research_model_training.v1",
                    "id": rec["id"],
                    "family": f"dory_canonical_{r['family']}",
                    "source": "HybridTRMLDT/research_gym/dory_ldt_distill01",
                    "split": "open_development_train_only",
                    "soundness_type": "env_sound_dead",
                    "input_state": rec["input_spec"],
                    "operation": {"kind": "teacher_verified_trace", "teacher_loops": ident.get("operator_reported_loops"), "repaired": rec["repaired"]},
                    "output_state": cert,
                    "label": "verified_accept",
                    "metadata": {"claimed_evidence": "environment_verified", "hard_promoted": False, "sealed_heldout_untouched": True},
                }
            )

    for src in noncanonical_sources:
        roster_p = Path(src["roster"])
        harvest_p = Path(src["harvest"])
        manifest_p = harvest_p.with_suffix(".manifest.json")
        rows = json.loads(roster_p.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        if manifest.get("fixture"):
            raise ValueError("Refusing to export fixture noncanonical traces into live Foundry bundle")
        by_id = {r["id"]: r for r in rows if r["split"] == "train"}
        h_sha = gym.sha(harvest_p)
        ident = manifest.get("identity") or {}
        lane = src.get("lane") or f"noncanonical_l{ident.get('operator_reported_loops', 'unk')}"
        accepted_ids: set[str] = set()
        for line in harvest_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            rid = item["id"]
            if rid not in by_id or rid in accepted_ids:
                continue
            r = by_id[rid]
            v = ng.verify(r, item["raw"])
            if item.get("finish") == "length" or not v["valid"]:
                continue
            accepted_ids.add(rid)
            cert = ng._extract_json_strict(item["raw"])
            ana = ng.solve_analytical(r)
            rec = {
                "schema": "trm_foundry.dory_teacher_trace.v1",
                "id": f"dory-ldt-distill-01::{lane}::{rid[:16]}",
                "query_id": rid,
                "world": r["world"],
                "family": r["family"],
                "subfamily": r["subfamily"],
                "lane": lane,
                "split": "train_only",
                "verified": True,
                "repaired": int(item.get("attempt", 0)) == 1,
                "canonical_match": ng.canonical(cert) == ng.canonical(ana),
                "program_length": int(v["length"]),
                "ast_nodes": int(v["ast_nodes"]),
                "certificate": cert,
                "analytical_reference": ana,
                "provenance": {
                    "model_sha256": ident.get("model_sha256"),
                    "runtime_revision": ident.get("runtime_revision"),
                    "teacher_loops": ident.get("operator_reported_loops"),
                    "cache": ident.get("cache"),
                    "harvest_sha256": h_sha,
                },
            }
            foundry_rows.append(rec)
            counts_by_lane[lane] = counts_by_lane.get(lane, 0) + 1
            dg_rows.append(
                {
                    "schema": "datagoblin.research_model_training.v1",
                    "id": rec["id"],
                    "family": f"dory_noncanon_{r['family']}",
                    "source": "HybridTRMLDT/research_gym/dory_ldt_distill01",
                    "split": "open_development_train_only",
                    "soundness_type": "env_sound_dead",
                    "input_state": {"world": r["world"], "family": r["family"], "subfamily": r["subfamily"]},
                    "operation": {"kind": "teacher_noncanonical_program", "teacher_loops": ident.get("operator_reported_loops"), "noncanonical": not rec["canonical_match"]},
                    "output_state": cert,
                    "label": "verified_accept",
                    "metadata": {"claimed_evidence": "environment_verified", "hard_promoted": False, "sealed_heldout_untouched": True},
                }
            )

    foundry_path.write_text("\n".join(_canonical_json(r) for r in foundry_rows) + ("\n" if foundry_rows else ""), encoding="utf-8")
    dg_path.write_text("\n".join(_canonical_json(r) for r in dg_rows) + ("\n" if dg_rows else ""), encoding="utf-8")

    manifest = {
        "schema": "trm_foundry.dory_export_manifest.v1",
        "total_exported_traces": len(foundry_rows),
        "counts_by_lane": counts_by_lane,
        "sealed_heldout_untouched": True,
        "dev_excluded": True,
        "files": {
            foundry_path.name: {"bytes": foundry_path.stat().st_size, "sha256": gym.sha(foundry_path)},
            dg_path.name: {"bytes": dg_path.stat().st_size, "sha256": gym.sha(dg_path)},
        },
    }
    gym.dump(out_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# 2. Student width scaling benchmark (1088, 1280, 1664, 2176)
# ---------------------------------------------------------------------------


def benchmark_foundry_widths(
    roster_path: Path,
    *,
    widths: tuple[int, ...] = FOUNDRY_WIDTHS,
    batch_size: int = 4,
    timed_steps: int = 3,
    threads: int = 2,
) -> list[dict[str, Any]]:
    """Measure exact parameter counts, CPU step wall time, memory footprint, and checkpoint sizes."""
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    rows = [r for r in json.loads(Path(roster_path).read_text(encoding="utf-8")) if r["split"] == "train"]
    x_all = student.inputs(rows[: max(batch_size, 8)])
    y_all, z_all = student.labels(rows[: max(batch_size, 8)])
    proc = psutil.Process()
    results = []

    for w in widths:
        gc.collect()
        avail_gb = psutil.virtual_memory().available / (1024**3)
        if avail_gb < 2.0:
            results.append({"width": w, "status": "skipped_low_ram", "host_avail_gib": round(avail_gb, 3)})
            continue
        rss_before = proc.memory_info().rss
        torch.manual_seed(17)
        m = student.Student(w)
        n_params = sum(p.numel() for p in m.parameters())
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4)

        def _one_step() -> tuple[float, float]:
            xx = x_all[:batch_size]
            yy = zz = torch.zeros(batch_size, w)
            opt.zero_grad()
            losses = []
            for t in range(gym.MAX_DEPTH):
                yy, zz, yl, zl = m.visit(xx, yy, zz)
                l = F.cross_entropy(yl, y_all[:batch_size])
                tgt = z_all[:batch_size, t]
                act = tgt != -100
                if act.any():
                    l = l + 0.5 * F.cross_entropy(zl[act], tgt[act])
                (l / gym.MAX_DEPTH).backward()
                losses.append(float(l.detach().item()))
                yy, zz = yy.detach(), zz.detach()
            gn = float(nn.utils.clip_grad_norm_(m.parameters(), 1.0))
            opt.step()
            return sum(losses) / len(losses), gn

        # Warmup 1 step so AdamW buffers allocate
        _one_step()
        rss_peak = proc.memory_info().rss
        step_times = []
        last_loss = last_gn = 0.0
        for _ in range(timed_steps):
            t0 = time.perf_counter()
            last_loss, last_gn = _one_step()
            step_times.append((time.perf_counter() - t0) * 1000.0)
            rss_peak = max(rss_peak, proc.memory_info().rss)

        rss_after = proc.memory_info().rss
        weights_mib = n_params * 4.0 / (1024**2)
        ckpt_est_mib = weights_mib * 3.0  # FP32 weights + AdamW m + v
        mean_ms = float(np.mean(step_times))
        results.append(
            {
                "width": w,
                "status": "ok",
                "params": n_params,
                "params_millions": round(n_params / 1e6, 3),
                "fp32_weights_mib": round(weights_mib, 2),
                "est_model_plus_adamw_ckpt_mib": round(ckpt_est_mib, 2),
                "cpu_threads": threads,
                "batch_size": batch_size,
                "mean_step_ms": round(mean_ms, 2),
                "min_step_ms": round(float(np.min(step_times)), 2),
                "examples_per_sec": round(batch_size / (mean_ms / 1000.0), 3),
                "recursive_visits_per_sec": round((batch_size * gym.MAX_DEPTH) / (mean_ms / 1000.0), 2),
                "rss_before_mib": round(rss_before / (1024**2), 2),
                "rss_peak_mib": round(rss_peak / (1024**2), 2),
                "delta_rss_mib": round((rss_peak - rss_before) / (1024**2), 2),
                "host_avail_gib_after": round(psutil.virtual_memory().available / (1024**3), 3),
                "final_loss": round(last_loss, 4),
                "final_grad_norm": round(last_gn, 4),
            }
        )
        del m, opt
        gc.collect()
    return results


# ---------------------------------------------------------------------------
# 3. BPD exact FP64 spherical steering, PCA, and TinyLoRA circuit analysis
# ---------------------------------------------------------------------------


def fp64_sphere_steer(
    x: torch.Tensor,
    target_or_dir: torch.Tensor,
    chord: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact FP64 spherical tangent rotation preserving ||x|| and matching chord (FDN-06)."""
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
    out_chk = out.detach().to(dtype=torch.float64)
    rad_err = float((out_chk.norm(dim=-1, keepdim=True) - r).abs().max().item())
    actual_chord = (out_chk - xf).norm(dim=-1, keepdim=True)
    chord_err = float((actual_chord - c_clamped).abs().max().item())
    tol = 1e-4 * max(float(r.max().item()), 1.0)
    cert = {
        "radius_max_err": rad_err,
        "chord_max_err": chord_err,
        "mean_delivered_chord": float(actual_chord.mean().item()),
        "mean_recipient_norm": float(r.mean().item()),
        "admitted": bool(rad_err <= tol and chord_err <= tol),
    }
    return out, cert


def donor_chord_cap(x: torch.Tensor, donor: torch.Tensor, max_angle_rad: float = math.pi / 3.0) -> torch.Tensor:
    xf = x.detach().to(dtype=torch.float64)
    df = donor.detach().to(dtype=torch.float64)
    r = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos = F.cosine_similarity(xf, df, dim=-1, eps=1e-12).clamp(-1.0, 1.0).unsqueeze(-1)
    angle = torch.acos(cos).clamp(max=max_angle_rad)
    return 2.0 * r * torch.sin(angle / 2.0)


@torch.no_grad()
def capture_yz_trajectories(model: student.Student, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Capture full [MAX_DEPTH, B, W] y-state and z-state trajectories + final logits."""
    model.eval()
    x = student.inputs(rows)
    B = len(rows)
    y = z = torch.zeros(B, model.w)
    ys, zs, y_logits_all, z_logits_all = [], [], [], []
    for _ in range(gym.MAX_DEPTH):
        y, z, yl, zl = model.visit(x, y, z)
        ys.append(y.clone())
        zs.append(z.clone())
        y_logits_all.append(yl.clone())
        z_logits_all.append(zl.clone())
    return {
        "y_traj": torch.stack(ys, dim=0),  # [R, B, W]
        "z_traj": torch.stack(zs, dim=0),  # [R, B, W]
        "y_logits": torch.stack(y_logits_all, dim=0),
        "z_logits": torch.stack(z_logits_all, dim=0),
    }


def analyze_pca_and_svd(model: student.Student, traj: dict[str, Any]) -> dict[str, Any]:
    """Layer-local PCA on y/z trajectories + y-vs-z subspace alignment + weight SVD."""
    y_traj = traj["y_traj"].float()  # [R, B, W]
    z_traj = traj["z_traj"].float()
    R = y_traj.shape[0]

    def _pca_stats(mat: torch.Tensor) -> tuple[dict[str, float], torch.Tensor]:
        centered = mat - mat.mean(dim=0, keepdim=True)
        _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        return _effective_and_stable_rank(S), Vh

    y_by_step = {}
    z_by_step = {}
    yz_subspace_align = {}
    for t in (0, 3, R - 1):
        ys, Vy = _pca_stats(y_traj[t])
        zs, Vz = _pca_stats(z_traj[t])
        y_by_step[f"visit_{t+1}"] = ys
        z_by_step[f"visit_{t+1}"] = zs
        k = min(4, Vy.shape[0], Vz.shape[0])
        # Principal angle mean cosine between top-k y and z PCA subspaces
        sv = torch.linalg.svdvals(Vy[:k] @ Vz[:k].T)
        yz_subspace_align[f"visit_{t+1}"] = round(float(sv.clamp(0.0, 1.0).mean().item()), 4)

    # Full-trajectory PCA across all visits x examples
    y_all_pca, _ = _pca_stats(y_traj.reshape(-1, y_traj.shape[-1]))
    z_all_pca, _ = _pca_stats(z_traj.reshape(-1, z_traj.shape[-1]))

    # Weight SVD
    weight_svd = {}
    for name, p in model.named_parameters():
        if p.ndim == 2:
            weight_svd[name] = _effective_and_stable_rank(torch.linalg.svdvals(p.detach().float()))

    return {
        "y_pca_all_visits": y_all_pca,
        "z_pca_all_visits": z_all_pca,
        "y_pca_by_visit": y_by_step,
        "z_pca_by_visit": z_by_step,
        "yz_top4_subspace_alignment": yz_subspace_align,
        "weight_svd": weight_svd,
    }


def _eval_loss_and_acc(model: student.Student, x: torch.Tensor, ans: torch.Tensor, zs: torch.Tensor) -> dict[str, float]:
    with torch.no_grad():
        B = x.shape[0]
        y = z = torch.zeros(B, model.w)
        losses = []
        for t in range(gym.MAX_DEPTH):
            y, z, yl, zl = model.visit(x, y, z)
            l = F.cross_entropy(yl, ans)
            tgt = zs[:, t]
            act = tgt != -100
            if act.any():
                l = l + 0.5 * F.cross_entropy(zl[act], tgt[act])
            losses.append(float(l.item()))
        exact = float((yl.argmax(-1) == ans).float().mean().item())
        return {"loss": sum(losses) / len(losses), "exact": exact}


def analyze_tinylora_delta(
    w_before: dict[str, torch.Tensor],
    w_after: dict[str, torch.Tensor],
    grad_before: dict[str, torch.Tensor],
    width: int,
    dev_rows: list[dict[str, Any]],
    *,
    ranks: tuple[int, ...] = (1, 2, 4, 8),
    seed: int = 17,
) -> dict[str, Any]:
    """Compare full delta_W vs TinyLoRA rank-r SVD, -grad, and matched-Frobenius random updates."""
    x_dev = student.inputs(dev_rows)
    a_dev, z_dev = student.labels(dev_rows)
    m = student.Student(width)
    m.load_state_dict(w_before)
    base = _eval_loss_and_acc(m, x_dev, a_dev, z_dev)

    delta_full = {k: (w_after[k].float() - w_before[k].float()) for k in w_before}
    m.load_state_dict(w_after)
    full_eval = _eval_loss_and_acc(m, x_dev, a_dev, z_dev)
    full_dloss = full_eval["loss"] - base["loss"]

    def _apply_and_score(d_map: dict[str, torch.Tensor]) -> dict[str, Any]:
        patched = {k: (w_before[k].float() + d_map[k]).to(dtype=w_before[k].dtype) for k in w_before}
        m.load_state_dict(patched)
        ev = _eval_loss_and_acc(m, x_dev, a_dev, z_dev)
        dloss = ev["loss"] - base["loss"]
        return {
            "loss": round(ev["loss"], 6),
            "delta_loss": round(dloss, 6),
            "exact": round(ev["exact"], 4),
            "delta_exact": round(ev["exact"] - base["exact"], 4),
            "loss_gain_capture_ratio": round(dloss / full_dloss, 4) if abs(full_dloss) > 1e-8 else None,
        }

    # TinyLoRA rank-r SVD projections on all 2D matrices (1D biases kept intact or zeroed — keep 1D biases as in LoRA+bias / isolate 2D!)
    tinylora_results = {}
    for r in ranks:
        d_r: dict[str, torch.Tensor] = {}
        frob_cap_num = frob_cap_den = 0.0
        for k, d in delta_full.items():
            if d.ndim == 2:
                U, S, Vh = torch.linalg.svd(d, full_matrices=False)
                rr = min(r, S.numel())
                approx = (U[:, :rr] * S[:rr]) @ Vh[:rr, :]
                d_r[k] = approx
                frob_cap_num += float((approx * approx).sum().item())
                frob_cap_den += float((d * d).sum().item())
            else:
                d_r[k] = torch.zeros_like(d)
        res = _apply_and_score(d_r)
        res["frob_energy_captured_2d"] = round(frob_cap_num / max(frob_cap_den, 1e-12), 4)
        tinylora_results[f"rank_{r}"] = res

    # Gradient-aligned update (-grad matched to per-tensor Frobenius norm of delta_full)
    d_grad = {}
    for k, d in delta_full.items():
        g = grad_before.get(k)
        if g is not None and float(g.norm().item()) > 1e-12:
            d_grad[k] = -g.float() * (float(d.norm().item()) / float(g.norm().item()))
        else:
            d_grad[k] = torch.zeros_like(d)
    grad_res = _apply_and_score(d_grad)

    # Matched-Frobenius random Gaussian update (mean over 5 seeds)
    rand_dlosses = []
    rand_exacts = []
    for s_idx in range(5):
        gen = torch.Generator().manual_seed(seed + 100 + s_idx)
        d_rnd = {}
        for k, d in delta_full.items():
            nrm = float(d.norm().item())
            if nrm > 1e-12:
                noise = torch.randn(d.shape, generator=gen)
                d_rnd[k] = noise * (nrm / float(noise.norm().item() + 1e-12))
            else:
                d_rnd[k] = torch.zeros_like(d)
        rr = _apply_and_score(d_rnd)
        rand_dlosses.append(rr["delta_loss"])
        rand_exacts.append(rr["delta_exact"])

    # SVD spectrum of net.1 and net.3 delta_W
    delta_svd = {
        k: _effective_and_stable_rank(torch.linalg.svdvals(d))
        for k, d in delta_full.items()
        if d.ndim == 2
    }

    return {
        "base_loss": round(base["loss"], 6),
        "base_exact": round(base["exact"], 4),
        "full_delta": {
            "loss": round(full_eval["loss"], 6),
            "delta_loss": round(full_dloss, 6),
            "exact": round(full_eval["exact"], 4),
            "delta_exact": round(full_eval["exact"] - base["exact"], 4),
        },
        "tinylora": tinylora_results,
        "grad_aligned_matched_norm": grad_res,
        "random_matched_norm_mean5": {
            "mean_delta_loss": round(float(np.mean(rand_dlosses)), 6),
            "std_delta_loss": round(float(np.std(rand_dlosses)), 6),
            "mean_delta_exact": round(float(np.mean(rand_exacts)), 4),
        },
        "delta_weight_svd": delta_svd,
    }


@torch.no_grad()
def analyze_bpd_spherical_steering(
    model: student.Student,
    dev_rows: list[dict[str, Any]],
    *,
    donor_model: student.Student | None = None,
    steer_visit: int = 3,
    max_angle_rad: float = math.pi / 3.0,
    n_sham_seeds: int = 5,
    seed: int = 17,
) -> dict[str, Any]:
    """FDN-06 exact FP64 spherical steering on y-state vs z-state with matched-chord orthogonal shams."""
    model.eval()
    src_model = model if donor_model is None else donor_model
    src_model.eval()

    x = student.inputs(dev_rows)
    answers = [gym.solve(r)["answer"] for r in dev_rows]
    B = len(dev_rows)

    # Capture donor states from src_model and recipient baseline logits from model
    src_traj = capture_yz_trajectories(src_model, dev_rows)
    base_traj = capture_yz_trajectories(model, dev_rows)
    base_final_logits = base_traj["y_logits"][-1]  # [B, N]

    # Pair each recipient i with a donor j from a DIFFERENT world with a DIFFERENT answer!
    pairs: list[tuple[int, int]] = []
    for i in range(B):
        for offset in range(1, B):
            j = (i + offset) % B
            if dev_rows[j]["world"] != dev_rows[i]["world"] and answers[j] != answers[i]:
                pairs.append((i, j))
                break

    def _run_steered(state_kind: str, steer_targets: torch.Tensor, chords: torch.Tensor, rec_idx: list[int]) -> tuple[torch.Tensor, dict[str, Any]]:
        xr = x[rec_idx]
        yr = zr = torch.zeros(len(rec_idx), model.w)
        cert_out = {}
        for t in range(gym.MAX_DEPTH):
            yr, zr, yl, zl = model.visit(xr, yr, zr)
            if t == steer_visit:
                if state_kind == "y":
                    yr, cert_out = fp64_sphere_steer(yr, steer_targets, chords)
                else:
                    zr, cert_out = fp64_sphere_steer(zr, steer_targets, chords)
        return yl, cert_out

    rec_idx = [p[0] for p in pairs]
    don_idx = [p[1] for p in pairs]

    def _bounded_transfer(logits_after: torch.Tensor, logits_before: torch.Tensor, don_ans: list[int], rec_ans: list[int]) -> list[float]:
        out = []
        for k, (da, ra) in enumerate(zip(don_ans, rec_ans)):
            m0 = float(logits_before[k, da].item() - logits_before[k, ra].item())
            m1 = float(logits_after[k, da].item() - logits_after[k, ra].item())
            out.append(math.tanh((m1 - m0) / 4.0))
        return out

    don_ans = [answers[j] for j in don_idx]
    rec_ans = [answers[i] for i in rec_idx]
    base_rec_logits = base_final_logits[rec_idx]

    lane_reports = {}
    for state_kind in ("y", "z"):
        rec_state = base_traj[f"{state_kind}_traj"][steer_visit, rec_idx]
        don_state = src_traj[f"{state_kind}_traj"][steer_visit, don_idx]
        chords = donor_chord_cap(rec_state, don_state, max_angle_rad=max_angle_rad)

        donor_logits, donor_cert = _run_steered(state_kind, don_state, chords, rec_idx)
        donor_vals = _bounded_transfer(donor_logits, base_rec_logits, don_ans, rec_ans)
        donor_flips = [int(int(donor_logits[k].argmax().item()) == don_ans[k]) for k in range(len(rec_idx))]

        # Matched-chord random orthogonal shams (n_sham_seeds per query)
        sham_by_seed = []
        sham_certs_ok = True
        for s_i in range(n_sham_seeds):
            gen = torch.Generator().manual_seed(seed + 500 + s_i)
            rnd_dir = torch.randn(rec_state.shape, generator=gen)
            s_logits, s_cert = _run_steered(state_kind, rnd_dir, chords, rec_idx)
            sham_certs_ok = sham_certs_ok and bool(s_cert["admitted"])
            sham_by_seed.append(_bounded_transfer(s_logits, base_rec_logits, don_ans, rec_ans))

        # Group by independent development world (EvalMath independent unit!)
        world_donor: dict[str, list[float]] = {}
        world_sham_mean: dict[str, list[float]] = {}
        world_sham_worst: dict[str, list[float]] = {}
        world_sham_seeds: dict[str, list[list[float]]] = {}
        for k, ri in enumerate(rec_idx):
            w = dev_rows[ri]["world"]
            world_donor.setdefault(w, []).append(donor_vals[k])
            s_k = [sham_by_seed[s_i][k] for s_i in range(n_sham_seeds)]
            world_sham_mean.setdefault(w, []).append(float(np.mean(s_k)))
            world_sham_worst.setdefault(w, []).append(float(max(s_k, key=abs)))
            seed_lists = world_sham_seeds.setdefault(w, [[] for _ in range(n_sham_seeds)])
            for s_i in range(n_sham_seeds):
                seed_lists[s_i].append(s_k[s_i])

        worlds_sorted = sorted(world_donor)
        root_donor_means = [float(np.mean(world_donor[w])) for w in worlds_sorted]
        root_sham_means = [float(np.mean(world_sham_mean[w])) for w in worlds_sorted]
        root_sham_worsts = [float(np.mean(world_sham_worst[w])) for w in worlds_sorted]
        root_sham_by_seed = [
            [round(float(np.mean(vals)), 6) for vals in world_sham_seeds[w]]
            for w in worlds_sorted
        ]
        root_paired = [d - s for d, s in zip(root_donor_means, root_sham_means)]

        lane_reports[state_kind] = {
            "n_independent_worlds": len(worlds_sorted),
            "n_steered_queries": len(rec_idx),
            "steer_visit": steer_visit + 1,
            "max_angle_rad": round(max_angle_rad, 4),
            "geometry_certificate": donor_cert,
            "all_sham_certs_admitted": sham_certs_ok,
            "mean_donor_transfer": round(float(np.mean(root_donor_means)), 5),
            "mean_sham_transfer": round(float(np.mean(root_sham_means)), 5),
            "mean_paired_contrast": round(float(np.mean(root_paired)), 5),
            "max_abs_sham_world": round(float(max((abs(v) for v in root_sham_worsts), default=0.0)), 5),
            "donor_flip_rate": round(float(np.mean(donor_flips)), 4),
            "root_ids": worlds_sorted,
            "root_paired_effects": [round(v, 6) for v in root_paired],
            "root_sham_effects": [round(v, 6) for v in root_sham_worsts],
            "root_sham_effects_by_seed": root_sham_by_seed,
        }
    return lane_reports


def _fmt_unit_frac(v: float) -> str:
    clipped = max(-0.999999, min(0.999999, float(v)))
    return f"{clipped:.6f}"


def run_evalmath_preflight(bpd_lane: dict[str, Any], out_dir: Path, label: str) -> dict[str, Any]:
    """Run pinned EvalMath preflight --strict --report on world-level paired BPD contrasts."""
    pilot_path = out_dir / f"evalmath_pilot_{label}.json"
    out_path = out_dir / f"evalmath_preflight_{label}.json"
    root_ids = bpd_lane["root_ids"]
    paired = bpd_lane["root_paired_effects"]
    shams_by_seed = bpd_lane.get("root_sham_effects_by_seed")
    if not shams_by_seed:
        shams_by_seed = [[s] for s in bpd_lane["root_sham_effects"]]

    pilot_rows = []
    for uid, pe, sh_list in zip(root_ids, paired, shams_by_seed):
        pilot_rows.append(
            {
                "unit_id": str(uid),
                "paired_effect": _fmt_unit_frac(pe),
                "sham_effects": [_fmt_unit_frac(s) for s in sh_list],
            }
        )

    pilot = {
        "schema_version": 1,
        "experiment_id": f"dory-ldt-distill-01-bpd-{label}",
        "independent_unit": "independent_world",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.20",
        "measurement_resolution": "0.01",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": max(len(root_ids), 16),
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot_rows,
    }
    gym.dump(pilot_path, pilot)
    if not EVALMATH_PREFLIGHT.is_file():
        return {"status": "evalmath_script_not_found", "pilot": str(pilot_path)}
    proc = subprocess.run(
        [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(pilot_path), "--strict", "--report"],
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = None
    try:
        parsed = json.loads(proc.stdout)
    except ValueError:
        parsed = {"raw_stdout": proc.stdout[:1000], "raw_stderr": proc.stderr[:500]}
    # Note: EvalMath preflight --strict exits 2 when statistical_gate == BLOCKED and 0 when READY_FOR_REVIEW.
    receipt = {
        "exit_code": proc.returncode,
        "strict_gate_status": "READY_FOR_REVIEW" if proc.returncode == 0 else ("BLOCKED" if proc.returncode == 2 else "ERROR"),
        "result": parsed,
    }
    gym.dump(out_path, receipt)
    return receipt


# ---------------------------------------------------------------------------
# 4. Full instrumented training run with checkpoint/trajectory/circuit capture
# ---------------------------------------------------------------------------


def run_instrumented_study(
    roster_path: Path,
    harvest_path: Path,
    out_dir: Path,
    *,
    width: int = 128,
    updates: int = 40,
    batch_size: int = 4,
    seed: int = 17,
) -> dict[str, Any]:
    """Train a recurrent student on live verified traces capturing checkpoints, minibatches, y/z trajectories, gradients, BPD, PCA, TinyLoRA."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    rows = json.loads(Path(roster_path).read_text(encoding="utf-8"))
    good, _, is_fixture = gym.accepted(rows, harvest_path)
    train_rows = [r for r in rows if r["split"] == "train" and r["id"] in good]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    if not train_rows or not dev_rows:
        raise ValueError("Empty admitted train or dev cohort for instrumented study")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    torch.manual_seed(seed)
    m = student.Student(width)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed + 1)

    x_tr = student.inputs(train_rows)
    a_tr, z_tr = student.labels(train_rows, good)
    ckpt_steps = sorted({0, 1, min(10, updates), min(25, updates), updates})
    saved_states: dict[int, dict[str, torch.Tensor]] = {}
    ckpt_manifest: list[dict[str, Any]] = []
    pca_by_step: dict[str, Any] = {}
    grad_summaries: list[dict[str, Any]] = []
    prev_flat_grad: torch.Tensor | None = None
    step10_grad: dict[str, torch.Tensor] = {}
    step10_w_before: dict[str, torch.Tensor] = {}
    step10_w_after: dict[str, torch.Tensor] = {}

    def _record_ckpt(step: int) -> None:
        cp = ckpt_dir / f"ckpt-step-{step:03d}.pt"
        sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        saved_states[step] = sd
        traj = capture_yz_trajectories(m, dev_rows)
        torch.save(
            {
                "step": step,
                "width": width,
                "model": sd,
                "optimizer": opt.state_dict(),
                "y_traj": traj["y_traj"],
                "z_traj": traj["z_traj"],
                "dev_ids": [r["id"] for r in dev_rows],
            },
            cp,
        )
        ev = _eval_loss_and_acc(m, student.inputs(dev_rows), *student.labels(dev_rows))
        pca_by_step[f"step_{step}"] = analyze_pca_and_svd(m, traj)
        ckpt_manifest.append(
            {
                "step": step,
                "file": cp.name,
                "bytes": cp.stat().st_size,
                "sha256": gym.sha(cp),
                "dev_loss": round(ev["loss"], 5),
                "dev_exact": round(ev["exact"], 4),
            }
        )

    _record_ckpt(0)
    mb_log = out_dir / "minibatches_and_gradients.jsonl"
    mid_step = min(10, updates)

    with mb_log.open("w", encoding="utf-8") as mf:
        for step in range(1, updates + 1):
            ix = torch.randint(len(train_rows), (batch_size,), generator=gen)
            xx = x_tr[ix]
            yy = zz = torch.zeros(batch_size, width)
            if step == mid_step:
                step10_w_before = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            opt.zero_grad()
            losses = []
            for t in range(gym.MAX_DEPTH):
                yy, zz, yl, zl = m.visit(xx, yy, zz)
                l = F.cross_entropy(yl, a_tr[ix])
                tgt = z_tr[ix, t]
                act = tgt != -100
                if act.any():
                    l = l + 0.5 * F.cross_entropy(zl[act], tgt[act])
                (l / gym.MAX_DEPTH).backward()
                losses.append(float(l.detach().item()))
                yy, zz = yy.detach(), zz.detach()

            layer_gnorms = {
                n: round(float(p.grad.detach().norm().item()), 5)
                for n, p in m.named_parameters()
                if p.grad is not None
            }
            flat_g = torch.cat([p.grad.detach().reshape(-1) for p in m.parameters() if p.grad is not None])
            g_cos = (
                round(float(F.cosine_similarity(flat_g.unsqueeze(0), prev_flat_grad.unsqueeze(0)).item()), 5)
                if prev_flat_grad is not None
                else None
            )
            prev_flat_grad = flat_g.clone()
            if step == mid_step:
                step10_grad = {n: p.grad.detach().cpu().clone() for n, p in m.named_parameters() if p.grad is not None}

            total_gn = float(nn.utils.clip_grad_norm_(m.parameters(), 1.0))
            opt.step()
            if step == mid_step:
                step10_w_after = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

            grec = {
                "step": step,
                "loss": round(sum(losses) / len(losses), 5),
                "total_grad_norm": round(total_gn, 5),
                "grad_cosine_vs_prev": g_cos,
                "layer_grad_norms": layer_gnorms,
                "minibatch_ids": [train_rows[int(i)]["id"] for i in ix.tolist()],
                "minibatch_worlds": [train_rows[int(i)]["world"][:12] for i in ix.tolist()],
                "minibatch_families": [train_rows[int(i)]["family"] for i in ix.tolist()],
            }
            grad_summaries.append(grec)
            mf.write(json.dumps(grec) + "\n")
            if step in ckpt_steps:
                _record_ckpt(step)

    # TinyLoRA on both: (a) single optimizer step at mid_step, and (b) cumulative trajectory W_final - W_0!
    tinylora_single = analyze_tinylora_delta(step10_w_before, step10_w_after, step10_grad, width, dev_rows, seed=seed)
    tinylora_cumulative = analyze_tinylora_delta(saved_states[0], saved_states[updates], step10_grad, width, dev_rows, seed=seed)

    # BPD spherical steering on final checkpoint + cross-checkpoint transport (mid_step donor -> final recipient)
    m_final = student.Student(width)
    m_final.load_state_dict(saved_states[updates])
    m_mid = student.Student(width)
    m_mid.load_state_dict(saved_states[mid_step])

    bpd_final = analyze_bpd_spherical_steering(m_final, dev_rows, steer_visit=3, seed=seed)
    bpd_transport = analyze_bpd_spherical_steering(m_final, dev_rows, donor_model=m_mid, steer_visit=3, seed=seed)

    evalmath_y = run_evalmath_preflight(bpd_final["y"], out_dir, f"w{width}_y_final")
    evalmath_z = run_evalmath_preflight(bpd_final["z"], out_dir, f"w{width}_z_final")

    # Summary of gradient trajectory
    gnorms = [g["total_grad_norm"] for g in grad_summaries]
    gcos_vals = [g["grad_cosine_vs_prev"] for g in grad_summaries if g["grad_cosine_vs_prev"] is not None]
    report = {
        "schema": "trm_foundry.circuit_study.v1",
        "evidence": "engineering_only" if is_fixture else "development_only",
        "confirmation_authorized": False,
        "theta_included": False,
        "theta_rationale": "Theta omitted per protocol; single-architecture Dory->student circuitry must clear sham floor before cross-architecture Theta comparisons.",
        "width": width,
        "params": sum(p.numel() for p in m_final.parameters()),
        "updates": updates,
        "batch_size": batch_size,
        "admitted_train_queries": len(train_rows),
        "dev_queries": len(dev_rows),
        "dev_independent_worlds": len({r["world"] for r in dev_rows}),
        "checkpoints": ckpt_manifest,
        "gradient_summary": {
            "mean_grad_norm": round(float(np.mean(gnorms)), 5),
            "max_grad_norm": round(float(np.max(gnorms)), 5),
            "final_grad_norm": gnorms[-1],
            "mean_consecutive_grad_cosine": round(float(np.mean(gcos_vals)), 5) if gcos_vals else None,
        },
        "pca_and_svd_by_checkpoint": pca_by_step,
        "tinylora_single_step_mid": tinylora_single,
        "tinylora_cumulative_0_to_final": tinylora_cumulative,
        "bpd_final_checkpoint": bpd_final,
        "bpd_cross_checkpoint_transport_mid_to_final": bpd_transport,
        "evalmath_preflight": {"y_state": evalmath_y, "z_state": evalmath_z},
    }
    gym.dump(out_dir / "circuit_report.json", report)
    return report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("bench-widths")
    b.add_argument("--roster", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--widths", nargs="+", type=int, default=list(FOUNDRY_WIDTHS))
    b.add_argument("--batch", type=int, default=4)
    b.add_argument("--steps", type=int, default=3)

    c = sub.add_parser("study-circuits")
    c.add_argument("--roster", type=Path, required=True)
    c.add_argument("--harvest", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--width", type=int, default=128)
    c.add_argument("--updates", type=int, default=40)
    c.add_argument("--batch", type=int, default=4)
    c.add_argument("--seed", type=int, default=17)

    e = sub.add_parser("export-traces")
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--canonical", action="append", default=[], help="lane=roster::harvest or roster::harvest")
    e.add_argument("--noncanonical", action="append", default=[], help="lane=roster::harvest or roster::harvest")

    a = p.parse_args()
    if a.cmd == "bench-widths":
        res = benchmark_foundry_widths(a.roster, widths=tuple(a.widths), batch_size=a.batch, timed_steps=a.steps)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        gym.dump(a.out, {"schema": "trm_foundry.width_scaling.v1", "results": res})
        print(json.dumps(res, indent=2))
        return 0

    if a.cmd == "export-traces":
        def _parse_src(spec: str) -> dict[str, Any]:
            lane = None
            rest = spec
            if "=" in spec and "::" in spec and spec.index("=") < spec.index("::"):
                lane, rest = spec.split("=", 1)
            roster_s, harvest_s = rest.split("::", 1)
            d: dict[str, Any] = {"roster": roster_s, "harvest": harvest_s}
            if lane:
                d["lane"] = lane
            return d

        man = export_foundry_traces(
            out_dir=a.out,
            canonical_sources=[_parse_src(s) for s in a.canonical],
            noncanonical_sources=[_parse_src(s) for s in a.noncanonical],
        )
        print(json.dumps(man, indent=2))
        return 0

    rep = run_instrumented_study(a.roster, a.harvest, a.out, width=a.width, updates=a.updates, batch_size=a.batch, seed=a.seed)
    print(json.dumps({"width": rep["width"], "params": rep["params"], "checkpoints": rep["checkpoints"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
