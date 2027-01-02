"""Publication-Grade Figure Generator for DENDRITE-TRM-01."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
FIG_DIR = EXP_DIR / "figures"

ARM_LABELS = {
    "frozen_base": "Arm 0: Frozen 5M",
    "continued_adamw": "Arm 1: Cont. AdamW",
    "matched_budget_lora": "Arm 2: LoRA (Frozen)",
    "frozen_base_dendritic": "Arm 2b: Dendrite (Frozen)",
    "conventional_width_growth": "Arm 3: Width Growth",
    "fixed_capacity_dendritic": "Arm 4: Fixed Dendrite",
    "progressive_open_dendritic": "Arm 5: Prog. Dendrite",
    "extra_recurrence_matched_flops": "Arm 6: Extra Rec. (S=5)",
}

ARM_COLORS = {
    "frozen_base": "#4d4d4d",
    "continued_adamw": "#1f77b4",
    "matched_budget_lora": "#ff7f0e",
    "frozen_base_dendritic": "#d62728",
    "conventional_width_growth": "#8c564b",
    "fixed_capacity_dendritic": "#2ca02c",
    "progressive_open_dendritic": "#9467bd",
    "extra_recurrence_matched_flops": "#17becf",
}

ALL_ARMS = list(ARM_LABELS.keys())
TRAINED_ARMS = [a for a in ALL_ARMS if a != "frozen_base"]


def _interp_curves(curves: list[list[dict[str, Any]]], y_key: str, grid_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ys = []
    for c in curves:
        xs = np.array([pt["cum_billed_tflops"] for pt in c], dtype=np.float64)
        vs = np.array([pt[y_key] for pt in c], dtype=np.float64)
        # Ensure monotonic x for interpolation
        order = np.argsort(xs)
        xs, vs = xs[order], vs[order]
        ys.append(np.interp(grid_x, xs, vs))
    arr = np.vstack(ys)
    mean = arr.mean(axis=0)
    sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0]) if arr.shape[0] > 1 else np.zeros_like(mean)
    return mean, sem


def plot_fig1_learning_curves(train_rec: dict[str, Any]) -> None:
    seeds = train_rec["seeds"]
    budget = float(train_rec["budget_tflops"])
    grid_x = np.linspace(0.0, budget, 66)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    for ax, y_key, title, ylabel in [
        (axes[0], "dev_exact_solve", "DEV Closed-Loop Exact Solve Rate vs Billed FLOPs", "DEV Exact Solve Rate (Oracle Verify)"),
        (axes[1], "dev_retention", "DEV Retention Rate (Base-Solved Slice) vs Billed FLOPs", "DEV Retention Rate"),
    ]:
        for arm in TRAINED_ARMS:
            curves = [train_rec["runs"][f"{arm}__seed{s}"]["learning_curve"] for s in seeds]
            m, sem = _interp_curves(curves, y_key, grid_x)
            lw = 2.4 if "dendritic" in arm else 1.7
            ls = "-" if "dendritic" in arm or arm == "continued_adamw" else "--"
            ax.plot(grid_x, m, label=ARM_LABELS[arm], color=ARM_COLORS[arm], linewidth=lw, linestyle=ls)
            ax.fill_between(grid_x, np.clip(m - sem, 0, 1), np.clip(m + sem, 0, 1), color=ARM_COLORS[arm], alpha=0.12)

        # Mark average growth transition TFLOPs for Arm 5
        grow_xs = []
        for s in seeds:
            evs = train_rec["runs"][f"progressive_open_dendritic__seed{s}"]["budget_ledger"].get("events", [])
            for ev in evs:
                if ev["kind"] == "dendrite_growth_transition":
                    grow_xs.append(ev["cum_billed_flops"] / 1e12)
        if grow_xs:
            # Show median transition milestones by stage
            stage_x: dict[int, list[float]] = {}
            for s in seeds:
                for ev in train_rec["runs"][f"progressive_open_dendritic__seed{s}"]["budget_ledger"].get("events", []):
                    if ev["kind"] == "dendrite_growth_transition":
                        stage_x.setdefault(ev["stage_after"], []).append(ev["cum_billed_flops"] / 1e12)
            for st, vals in sorted(stage_x.items()):
                xm = float(np.mean(vals))
                ax.axvline(xm, color=ARM_COLORS["progressive_open_dendritic"], linestyle=":", alpha=0.45, linewidth=1.1)
                ax.text(xm + 0.5, 0.04 + 0.05 * st, f"k={st}", fontsize=8, color=ARM_COLORS["progressive_open_dendritic"])

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Cumulative Total Billed Compute (TFLOPs, incl. Val Probes & Restarts)", fontsize=9.5)
        ax.set_ylabel(ylabel, fontsize=9.5)
        ax.set_xlim(0, budget)
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, alpha=0.25)

    axes[0].legend(fontsize=8, loc="lower right", frameon=True)
    fig.suptitle("DENDRITE-TRM-01: Equal-Total-Cost Learning Curves (3 Seeds Mean ± SEM)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_learning_curves_equal_flops.png", dpi=180)
    plt.close(fig)


def plot_fig2_fresh_holdout_scorecard(eval_rec: dict[str, Any]) -> None:
    aggs = eval_rec["arm_aggregates"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=180)

    # Left: Overall fresh K=3 exact solve rate with individual seed markers
    ax = axes[0]
    xs = np.arange(len(ALL_ARMS))
    means = [aggs[a]["fresh_k3_mean"] for a in ALL_ARMS]
    stds = [aggs[a]["fresh_k3_std"] for a in ALL_ARMS]
    colors = [ARM_COLORS[a] for a in ALL_ARMS]
    bars = ax.bar(xs, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="#222222", linewidth=0.7)

    for i, a in enumerate(ALL_ARMS):
        per_s = aggs[a].get("fresh_k3_per_seed", [aggs[a]["fresh_k3_mean"]])
        jitter = np.linspace(-0.14, 0.14, len(per_s)) if len(per_s) > 1 else [0.0]
        ax.scatter([i + j for j in jitter], per_s, color="#111111", s=20, zorder=5)
        ax.text(i, means[i] + stds[i] + 0.015, f"{means[i]:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.axhline(aggs["frozen_base"]["fresh_k3_mean"], color="#4d4d4d", linestyle="--", linewidth=1.1, alpha=0.7)
    zs = eval_rec.get("frozen_base_eval", {}).get("zeroshot_extra_recurrence", {})
    if zs:
        ax.axhline(zs["S5_fresh_k3_exact_solve"], color="#17becf", linestyle=":", linewidth=1.1, label=f"Frozen ZS S=5 ({zs['S5_fresh_k3_exact_solve']:.3f})")
        ax.legend(fontsize=8, loc="lower right")
    ax.set_xticks(xs)
    ax.set_xticklabels([ARM_LABELS[a] for a in ALL_ARMS], rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Exact Solve Rate (StagecraftOracle.verify, n=204)", fontsize=9.5)
    ax.set_title("Primary Fresh Untouched K=3 Held-Out Exact Solve Rate", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.0, min(1.05, max(means) + 0.14))
    ax.grid(True, axis="y", alpha=0.25)

    # Right: Grouped breakdown across Seen Nav, OOD Automaton, OOD Repair, Retention, Residual Recovery
    ax2 = axes[1]
    metrics = [
        ("seen_nav_mean", "Seen Nav\n(n=108)"),
        ("ood_automaton_mean", "OOD Topo\n(n=48)"),
        ("ood_repair_mean", "OOD Repair\n(n=48)"),
        ("retention_mean", "Retention\n(Base=1)"),
        ("residual_recovery_mean", "Res. Recov.\n(Base=0)"),
    ]
    x_m = np.arange(len(metrics))
    width = 0.095
    for idx_a, a in enumerate(ALL_ARMS):
        vals = [aggs[a][mk] for mk, _ in metrics]
        offset = (idx_a - (len(ALL_ARMS) - 1) / 2.0) * width
        ax2.bar(x_m + offset, vals, width=width, color=ARM_COLORS[a], label=ARM_LABELS[a], alpha=0.88)

    ax2.set_xticks(x_m)
    ax2.set_xticklabels([lbl for _, lbl in metrics], fontsize=8.8)
    ax2.set_ylabel("Exact Rate (3-Seed Mean)", fontsize=9.5)
    ax2.set_title("Cohort Breakdown: Transfer, Retention & Residual Recovery", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.0, 1.24)
    ax2.grid(True, axis="y", alpha=0.25)
    ax2.legend(fontsize=7.4, ncol=4, loc="upper center", frameon=True)

    fig.suptitle("DENDRITE-TRM-01: Strictly Fresh Untouched Held-Out Evaluation (n = 204 K=3 Roots)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_fresh_holdout_scorecard_and_slices.png", dpi=180)
    plt.close(fig)


def plot_fig3_pareto_and_cis(eval_rec: dict[str, Any]) -> None:
    aggs = eval_rec["arm_aggregates"]
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.4), dpi=180)

    # Left: Pareto frontier over Forward FLOPs (GFLOPs/step) vs Fresh K=3 Solve Rate
    ax = axes[0]
    p_flops = eval_rec["pareto_frontier"]["solve_vs_flops_2d_pareto_arms"]
    custom_offsets = {
        "frozen_base": (8, -4),
        "continued_adamw": (4, -28),
        "matched_budget_lora": (10, 6),
        "frozen_base_dendritic": (10, -6),
        "conventional_width_growth": (12, 6),
        "fixed_capacity_dendritic": (12, -20),
        "progressive_open_dendritic": (10, -18),
        "extra_recurrence_matched_flops": (-108, -22),
    }
    pts_pf = []
    for a in ALL_ARMS:
        ag = aggs[a]
        gf = ag["fwd_flops_b1"] / 1e9
        sr = ag["fresh_k3_mean"]
        ret = ag["retention_mean"]
        is_pf = a in p_flops
        marker = "*" if is_pf else "o"
        sz = 230 if is_pf else 105
        ax.scatter(gf, sr, s=sz, c=ARM_COLORS[a], marker=marker, edgecolors="#111111", linewidths=1.0, zorder=5)
        ox, oy = custom_offsets.get(a, (6, 4))
        ax.annotate(
            f"{ARM_LABELS[a].split(': ')[1]}\n(P={ag['unique_params']/1e6:.2f}M, ret={ret:.2f})",
            (gf, sr),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.6,
            color="#222222",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6} if abs(oy) >= 16 else None,
        )
        if is_pf:
            pts_pf.append((gf, sr))
    pts_pf.sort(key=lambda t: t[0])
    if len(pts_pf) >= 2:
        ax.plot([t[0] for t in pts_pf], [t[1] for t in pts_pf], linestyle="--", color="#222222", linewidth=1.3, label="2D Pareto Frontier (*)")
        ax.legend(fontsize=8.5, loc="lower right")
    ax.set_xlim(6.48, 8.42)
    ax.set_ylim(0.49, 0.84)
    ax.set_xlabel("Executed Forward Compute per Step (GFLOPs, B=1)", fontsize=9.5)
    ax.set_ylabel("Fresh K=3 Exact Solve Rate (n=204)", fontsize=9.5)
    ax.set_title("Pareto Frontier: Solve Rate vs Executed FLOPs & Params", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.25)

    # Right: Forest plot of preregistered Gate A & Gate B contrasts (Root-Cluster Bootstrap 95% CIs + Holm p)
    ax2 = axes[1]
    key_order = [
        "fixed_dend_vs_continued_adamw",
        "fixed_dend_vs_width_growth",
        "fixed_dend_vs_extra_recurrence",
        "prog_dend_vs_continued_adamw",
        "prog_dend_vs_width_growth",
        "prog_dend_vs_extra_recurrence",
        "prog_dend_vs_fixed_dend",
        "frozen_dend_vs_matched_lora",
        "continued_adamw_vs_frozen_base",
        "fixed_dend_vs_frozen_base",
    ]
    by_name = {c["contrast"]: c for c in eval_rec["paired_contrasts_holm"]}
    rows = [by_name[k] for k in key_order if k in by_name]
    ys = np.arange(len(rows))[::-1]
    for y, r in zip(ys, rows):
        d = r["delta"]
        lo, hi = r["ci95"]
        sig = r["significant_05"]
        col = "#2ca02c" if (sig and d > 0) else ("#d62728" if (sig and d < 0) else "#555555")
        ax2.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=col, capsize=4, markersize=6, linewidth=1.6)
        ax2.text(hi + 0.008, y, f"{d:+.3f} (pH={r['p_holm']:.4f})", va="center", fontsize=7.8, color=col)

    ax2.axvline(0.0, color="#111111", linestyle="-", linewidth=1.0)
    ax2.axvline(0.02, color="#2ca02c", linestyle="--", linewidth=1.0, alpha=0.65, label="Gate Win Floor (+0.020)")
    ax2.set_xlim(-0.24, 0.50)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([r["contrast"].replace("_", " ") for r in rows], fontsize=8.0)
    ax2.set_xlabel("Root-Cluster Paired Delta (Mean A − Mean B, 95% Bootstrap CI)", fontsize=9.2)
    ax2.set_title("Preregistered Contrasts & Holm-Bonferroni Significance", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="x", alpha=0.25)
    ax2.legend(fontsize=8, loc="upper left")

    fig.suptitle("DENDRITE-TRM-01: Pareto Frontier & Root-Cluster Paired Inference", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_pareto_frontier_and_paired_cis.png", dpi=180)
    plt.close(fig)


def plot_fig4_conditional_or_diagnostics(train_rec: dict[str, Any], eval_rec: dict[str, Any]) -> None:
    loc_path = RECEIPTS_DIR / "phase4_conditional_causal_localization.json"
    c2x_path = RECEIPTS_DIR / "phase3_conditional_2x_compact.json"

    if loc_path.exists() and c2x_path.exists():
        loc = json.loads(loc_path.read_text(encoding="utf-8"))
        c2x = json.loads(c2x_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=180)

        # Left: BAE/BPD causal visit localization (mean across 3 seeds)
        ax = axes[0]
        seeds_k = sorted(loc["by_seed"].keys())
        visits = ["V0", "V1", "V2", "V3"]
        ab_drops = []
        sh_drops = []
        for vi in range(len(visits)):
            ab_drops.append(np.mean([loc["by_seed"][sk]["per_visit_localization"][vi]["ablation_prob_drop"] for sk in seeds_k]))
            sh_drops.append(np.mean([loc["by_seed"][sk]["per_visit_localization"][vi]["dose_matched_sham_prob_drop"] for sk in seeds_k]))
        x = np.arange(len(visits))
        ax.bar(x - 0.18, ab_drops, width=0.35, label="Visit-Selective Dendrite Ablation", color="#2ca02c")
        ax.bar(x + 0.18, sh_drops, width=0.35, label="Dose-Matched Orthogonal Sham", color="#888888")
        cat_drop = np.mean([loc["by_seed"][sk]["caterpillar_comparison"]["reuse_V1_delta_on_V2_V3_panel_prob_drop"] for sk in seeds_k])
        ax.axhline(cat_drop, color="#9467bd", linestyle="--", linewidth=1.4, label=f"Caterpillar Reuse V1->V2/V3 Drop ({cat_drop:+.3f})")
        ax.set_xticks(x)
        ax.set_xticklabels(visits)
        ax.set_ylabel("Target Action Prob Drop (Fresh Panel)", fontsize=9.5)
        ax.set_title(f"BAE/BPD Visit Localization ({loc['localized_arm']})", fontsize=10.5, fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.25)

        # Right: 2x Compact shared-lineage replication
        ax2 = axes[1]
        a2x = c2x["arms"]
        names2 = list(a2x.keys())
        vals2 = [a2x[n]["fresh_k3_mean"] for n in names2]
        errs2 = [a2x[n].get("fresh_k3_std", 0.0) for n in names2]
        x2 = np.arange(len(names2))
        ax2.bar(x2, vals2, yerr=errs2, capsize=4, color=[ARM_COLORS.get(n, "#4d4d4d") for n in names2], alpha=0.88)
        ax2.set_xticks(x2)
        ax2.set_xticklabels([ARM_LABELS.get(n, n) for n in names2], rotation=22, ha="right", fontsize=8.5)
        ax2.set_ylabel("Fresh K=3 Exact Solve Rate (n=204)", fontsize=9.5)
        ax2.set_title("Conditional 2× Compact Replication (mag_uniform_2x)", fontsize=10.5, fontweight="bold")
        ax2.set_ylim(0.0, 1.05)
        ax2.grid(True, axis="y", alpha=0.25)

        fig.suptitle("DENDRITE-TRM-01: Conditional BAE/BPD Visit Localization & 2× Compact Replication", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "fig4_conditional_localization_and_2x.png", dpi=180)
        plt.close(fig)
        return

    # Otherwise plot Width Scaling (W1-W4) & Compute Cost Breakdown / Counterfactual Survival
    aggs = eval_rec["arm_aggregates"]
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), dpi=180)

    # Left: Seen Nav Width Scaling W1 -> W4
    ax = axes[0]
    ws = ["W1", "W2", "W3", "W4"]
    xw = np.arange(len(ws))
    for a in ALL_ARMS:
        vals = [aggs[a]["seen_by_width"][w] for w in ws]
        lw = 2.3 if "dendritic" in a else 1.6
        ax.plot(xw, vals, marker="o", label=ARM_LABELS[a], color=ARM_COLORS[a], linewidth=lw)
    ax.set_xticks(xw)
    ax.set_xticklabels(ws)
    ax.set_ylabel("Fresh Seen-Nav Exact Solve Rate", fontsize=9.5)
    ax.set_xlabel("Primal Treewidth (W1 → W4)", fontsize=9.5)
    ax.set_title("Width Scaling on Fresh Seen-Topology Puzzles (n=108)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, ncol=2, loc="lower left")

    # Right: Stacked Billed Compute Breakdown (Train vs Val Probes vs Growth) + Causal Fidelity
    ax2 = axes[1]
    seeds = train_rec["seeds"]
    train_tf = []
    val_tf = []
    grow_tf = []
    for a in TRAINED_ARMS:
        train_tf.append(np.mean([train_rec["runs"][f"{a}__seed{s}"]["budget_ledger"]["train_flops"] / 1e12 for s in seeds]))
        val_tf.append(np.mean([train_rec["runs"][f"{a}__seed{s}"]["budget_ledger"]["algorithm_val_flops"] / 1e12 for s in seeds]))
        grow_tf.append(np.mean([train_rec["runs"][f"{a}__seed{s}"]["budget_ledger"]["growth_transition_flops"] / 1e12 for s in seeds]))
    xa = np.arange(len(TRAINED_ARMS))
    ax2.bar(xa, train_tf, label="Training Steps FLOPs", color="#1f77b4", alpha=0.88)
    ax2.bar(xa, val_tf, bottom=train_tf, label="Algorithm Val Probes FLOPs", color="#ff7f0e", alpha=0.92)
    ax2.bar(xa, grow_tf, bottom=np.array(train_tf) + np.array(val_tf), label="Growth/Restart FLOPs", color="#9467bd", alpha=0.92)
    ax2.axhline(float(train_rec["budget_tflops"]), color="#111111", linestyle="--", linewidth=1.1, label="Equal Budget Ceiling (65 TF)")
    ax2.set_xticks(xa)
    ax2.set_xticklabels([ARM_LABELS[a].split(": ")[1] for a in TRAINED_ARMS], rotation=26, ha="right", fontsize=8.3)
    ax2.set_ylabel("Billed Total Compute (TFLOPs)", fontsize=9.5)
    ax2.set_title("Strict Equal-Total-Cost Compute Ledger Breakdown", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(True, axis="y", alpha=0.25)

    fig.suptitle("DENDRITE-TRM-01: Treewidth Scaling & Honest Total-Cost Billing Audit", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_width_scaling_and_cost_audit.png", dpi=180)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train_rec = json.loads((RECEIPTS_DIR / "phase1_train_5m.json").read_text(encoding="utf-8"))
    eval_rec = json.loads((RECEIPTS_DIR / "phase2_eval_5m.json").read_text(encoding="utf-8"))
    plot_fig1_learning_curves(train_rec)
    plot_fig2_fresh_holdout_scorecard(eval_rec)
    plot_fig3_pareto_and_cis(eval_rec)
    plot_fig4_conditional_or_diagnostics(train_rec, eval_rec)
    print(f"[PLOTS DONE] Generated 4 figures in {FIG_DIR.name}/", flush=True)


if __name__ == "__main__":
    main()
