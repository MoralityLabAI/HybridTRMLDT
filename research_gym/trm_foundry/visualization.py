"""Publication-grade matplotlib visualization suite for TRM-FOUNDRY-01."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig: plt.Figure, out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_hardware_and_scaling(
    thread_bench: dict[str, Any],
    scaling_bench: list[dict[str, Any]],
    out_path: Path,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel A: Thread scaling & host CPU%
    rows = thread_bench.get("benchmarks", [])
    if rows:
        th = [r["threads"] for r in rows]
        sps = [r["steps_per_sec"] for r in rows]
        cpu = [r["host_cpu_pct"] for r in rows]
        ax = axes[0]
        bars = ax.bar([str(t) for t in th], sps, color="#2563eb", alpha=0.85, label="Steps/sec")
        ax.set_xlabel("PyTorch CPU Threads")
        ax.set_ylabel("Optimizer Steps / sec", color="#2563eb")
        ax.set_title("CPU Thread Scaling vs Host Contention")
        ax2 = ax.twinx()
        ax2.plot([str(t) for t in th], cpu, color="#dc2626", marker="o", linewidth=2, label="Host CPU %")
        ax2.axhline(82.0, color="#dc2626", linestyle="--", alpha=0.5)
        ax2.set_ylabel("Host CPU % (incl. THETA-03)", color="#dc2626")
        ax2.set_ylim(0, 105)
        for b, v in zip(bars, sps):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    # Panel B: 5M-20M Scaling Throughput & Peak RSS
    if scaling_bench:
        names = [r["name"] for r in scaling_bench]
        params_m = [r["actual_trainable_params"] / 1e6 for r in scaling_bench]
        ms_step = [r["ms_per_step"] for r in scaling_bench]
        rss = [r["peak_incremental_rss_mb"] for r in scaling_bench]
        ax = axes[1]
        x = np.arange(len(names))
        ax.bar(x - 0.18, ms_step, width=0.36, color="#0f766e", label="ms / fwd+bwd step")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{n}\n({p:.1f}M)" for n, p in zip(names, params_m)], fontsize=8)
        ax.set_ylabel("Latency (ms / step)", color="#0f766e")
        ax.set_title("Model Scale Throughput & Incremental RAM")
        ax2 = ax.twinx()
        ax2.bar(x + 0.18, rss, width=0.36, color="#d97706", alpha=0.8, label="Peak Inc. RSS (MB)")
        ax2.set_ylabel("Peak Incremental RSS (MB)", color="#d97706")

    fig.suptitle("TRM-FOUNDRY-01: CPU Hardware Calibration & 5M-20M Scaling Profile", fontsize=12, fontweight="bold")
    fig.subplots_adjust(wspace=0.45, top=0.86)
    return _save(fig, out_path)


def plot_recipe_tournament(recipe_rows: list[dict[str, Any]], out_path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    ordered = sorted(recipe_rows, key=lambda r: r.get("final_dev_metrics", {}).get("exact_acc", 0.0), reverse=True)
    names = [r["recipe"]["name"] for r in ordered]
    exacts = [r.get("final_dev_metrics", {}).get("exact_acc", 0.0) for r in ordered]
    cells = [r.get("final_dev_metrics", {}).get("cell_acc", 0.0) for r in ordered]
    eps = [r.get("examples_per_sec", 0.0) for r in ordered]

    y = np.arange(len(names))
    axes[0].barh(y, exacts, color="#2563eb", alpha=0.85, label="Exact Acc")
    axes[0].barh(y, cells, color="#93c5fd", alpha=0.45, label="Cell Acc")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Dev Accuracy")
    axes[0].set_xlim(0, 1.05)
    axes[0].set_title("Recipe Tournament: Dev Exact & Cell Accuracy")
    axes[0].legend(fontsize=8)

    axes[1].scatter(eps, exacts, c="#0f766e", s=65, alpha=0.85)
    for n, x_v, y_v in zip(names, eps, exacts):
        axes[1].annotate(n.split("_")[0], (x_v, y_v), fontsize=7.5, xytext=(4, 3), textcoords="offset points")
    axes[1].set_xlabel("Training Throughput (examples / sec)")
    axes[1].set_ylabel("Dev Exact Accuracy")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].set_title("Pareto Frontier: Exact Accuracy vs CPU Throughput")
    axes[1].grid(alpha=0.3)

    fig.suptitle("TRM-FOUNDRY-01: Section 4 Training Recipe Tournament", fontsize=12, fontweight="bold")
    return _save(fig, out_path)


def plot_curation_and_architecture(
    curation_summary: dict[str, Any],
    arch_rows: list[dict[str, Any]],
    out_path: Path,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

    arms = curation_summary.get("arms", [])
    if arms:
        names = [a["arm"] for a in arms]
        means = [a["mean_exact_acc"] for a in arms]
        stds = [a.get("std_exact_acc", 0.0) for a in arms]
        colors = ["#dc2626" if "ctrl" in n else "#2563eb" for n in names]
        x = np.arange(len(names))
        axes[0].bar(x, means, yerr=stds, capsize=3, color=colors, alpha=0.85)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        axes[0].set_ylabel("Dev Exact Accuracy (mean +/- sd)")
        axes[0].set_ylim(0, 1.05)
        axes[0].set_title("Data Curation Tournament (Red = Controls)")
        axes[0].grid(axis="y", alpha=0.3)

    if arch_rows:
        anames = [f"{r['arch_family']}\n({r['trainable_params']/1e6:.2f}M)" for r in arch_rows]
        aex = [r["final_dev_metrics"]["exact_acc"] for r in arch_rows]
        acell = [r["final_dev_metrics"]["cell_acc"] for r in arch_rows]
        x = np.arange(len(anames))
        axes[1].bar(x - 0.18, aex, width=0.35, color="#0f766e", label="Exact Acc")
        axes[1].bar(x + 0.18, acell, width=0.35, color="#f59e0b", label="Cell Acc")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(anames, fontsize=8)
        axes[1].set_ylabel("Dev Accuracy")
        axes[1].set_ylim(0, 1.05)
        axes[1].set_title("Parameter-Matched Architecture Comparison")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("TRM-FOUNDRY-01: Curation Policies & Architecture Families", fontsize=12, fontweight="bold")
    return _save(fig, out_path)


def plot_2d_learning_atlas(atlas: dict[str, Any], out_path: Path, title_suffix: str = "") -> str:
    ckpts = atlas["checkpoint_steps"]
    recs = atlas["recursion_steps"]
    mats = atlas["matrices"]

    panels = [
        ("exact_acc", "Exact Solve Accuracy", "viridis", 0.0, 1.0),
        ("mean_violations", "Mean Verifier Violations", "magma_r", None, None),
        ("correct_cell_recovery_rate", "Correct-Cell Recovery Rate", "YlGn", 0.0, None),
        ("y_rel_displacement", "Answer State Relative Displacement", "plasma", 0.0, None),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (key, title, cmap, vmin, vmax) in zip(axes.flat, panels):
        arr = np.array(mats[key], dtype=float)
        im = ax.imshow(arr, aspect="auto", origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(recs)))
        ax.set_xticklabels([str(r) for r in recs], fontsize=8)
        ax.set_yticks(range(len(ckpts)))
        ax.set_yticklabels([str(c) for c in ckpts], fontsize=8)
        ax.set_xlabel("Recursive Computation Step (y-update index)")
        ax.set_ylabel("Training Checkpoint Step")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    onset = atlas.get("recursion_benefit_onset_step")
    if onset is None:
        for row in atlas.get("per_checkpoint_summaries", []):
            if row.get("dynamics_regime") == "genuine_reasoning_progress":
                onset = f"{row['checkpoint_step']} (+{100.0 * row.get('recursion_exact_gain', 0.0):.1f} pp)"
                break
    fig.suptitle(
        f"TRM-FOUNDRY-01: 2D Longitudinal Learning Atlas {title_suffix} (Progress Onset: step {onset})",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, out_path)


def plot_bpd_longitudinal(bpd_series: list[dict[str, Any]], out_path: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    steps = [r["checkpoint_step"] for r in bpd_series]
    clean_acc = [r["patching"]["clean_recipient_exact"] for r in bpd_series]
    y_eff = [r["patching"]["arms"]["patch_y_only"]["mean_bounded_donor_margin_shift"] for r in bpd_series]
    z_eff = [r["patching"]["arms"]["patch_z_only"]["mean_bounded_donor_margin_shift"] for r in bpd_series]
    yz_eff = [r["patching"]["arms"]["patch_yz_both"]["mean_bounded_donor_margin_shift"] for r in bpd_series]
    sham_yz = [r["patching"]["shams"]["sham_yz"]["mean_bounded_donor_margin_shift"] for r in bpd_series]

    ax = axes[0]
    x = np.arange(len(steps))
    ax.plot(x, clean_acc, marker="s", color="#111827", linestyle="--", label="Dev Exact Acc")
    ax.plot(x, yz_eff, marker="o", color="#2563eb", linewidth=2, label="Patch y+z (donor shift)")
    ax.plot(x, y_eff, marker="^", color="#0f766e", label="Patch y-only")
    ax.plot(x, z_eff, marker="v", color="#d97706", label="Patch z-only")
    ax.plot(x, sham_yz, marker="x", color="#dc2626", linestyle=":", label="Equal-chord random sham")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in steps])
    ax.set_xlabel("Training Checkpoint Step")
    ax.set_ylabel("Accuracy / Bounded Causal Donor Shift")
    ax.set_title("Emergence of y & z Causal Circuits vs Accuracy")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.3)

    # Panel B: Final checkpoint weight SVD ablation
    fin_ab = bpd_series[-1].get("weight_ablation", {}).get("ablations", {})
    if fin_ab:
        labels = list(fin_ab.keys())
        drops = [fin_ab[k]["exact_drop"] for k in labels]
        corrs = [fin_ab[k]["cell_corruption_rate"] for k in labels]
        xb = np.arange(len(labels))
        axes[1].bar(xb - 0.18, drops, width=0.35, color="#dc2626", alpha=0.85, label="Exact Acc Drop")
        axes[1].bar(xb + 0.18, corrs, width=0.35, color="#7c3aed", alpha=0.85, label="Cell Corruption")
        axes[1].set_xticks(xb)
        axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        axes[1].set_ylabel("Degradation")
        axes[1].set_title(f"Final Checkpoint (step {steps[-1]}) Weight SVD Ablations")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("TRM-FOUNDRY-01: Longitudinal BPD Causal Instrumentation", fontsize=12, fontweight="bold")
    return _save(fig, out_path)


def plot_step_influence(influence_reports: list[dict[str, Any]], out_path: Path) -> str:
    if not influence_reports:
        return ""
    # Prefer an active mid-training circuit-formation step (nonzero exact acc, unsaturated loss)
    active = [
        r for r in influence_reports
        if r["panel_baseline"]["exact_acc"] > 0.0 and r["panel_baseline"]["loss"] > 0.01
    ]
    rep = active[-1] if active else max(
        influence_reports,
        key=lambda r: abs(r["comparisons"]["actual_update"]["delta_loss"]),
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    # Panel A: Actual vs Grad vs PCA vs Random vs TinyLoRA
    labels = ["actual", "grad_aligned", "pca_top1", "random_sham"]
    vals = [
        -rep["comparisons"]["actual_update"]["delta_loss"],
        -rep["comparisons"].get("grad_aligned_matched_dose", {}).get("delta_loss", 0.0),
        -rep["comparisons"]["pca_top1_matched_dose"]["delta_loss"],
        -rep["comparisons"]["random_matched_dose_mean"]["delta_loss"],
    ]
    for rk, rv in sorted(rep["tinylora"].items()):
        labels.append(f"TinyLoRA\n{rk}")
        vals.append(-rv["delta_loss"])
    x = np.arange(len(labels))
    colors = ["#2563eb" if v >= 0 else "#dc2626" for v in vals]
    axes[0].bar(x, vals, color=colors, alpha=0.85)
    axes[0].axhline(0.0, color="black", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Diagnostic Loss Reduction (-delta_loss)")
    axes[0].set_title(f"Step {rep['step']}: Actual delta_W vs Approximations")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel B: Counterfactual minibatch replays from identical checkpoint & optimizer state
    replays = rep.get("counterfactual_replays", {})
    if replays:
        r_names = list(replays.keys())
        r_gain = [-replays[k]["delta_loss"] for k in r_names]
        r_rec = [replays[k]["cells_recovered_rate"] - replays[k]["cells_corrupted_rate"] for k in r_names]
        xr = np.arange(len(r_names))
        axes[1].bar(xr - 0.18, r_gain, width=0.35, color="#0f766e", label="Loss Reduction")
        axes[1].bar(xr + 0.18, r_rec, width=0.35, color="#f59e0b", label="Net Cell Recovery")
        axes[1].axhline(0.0, color="black", linewidth=0.8)
        axes[1].set_xticks(xr)
        axes[1].set_xticklabels(r_names, rotation=20, ha="right", fontsize=8)
        axes[1].set_ylabel("Diagnostic Panel Gain")
        axes[1].set_title(f"Step {rep['step']}: Counterfactual Minibatch Replays")
        axes[1].legend(fontsize=8)
        axes[1].grid(axis="y", alpha=0.3)

    fig.suptitle("TRM-FOUNDRY-01: Step-Level Weight Influence & Curation Feedback", fontsize=12, fontweight="bold")
    fig.subplots_adjust(wspace=0.35, top=0.86)
    return _save(fig, out_path)
