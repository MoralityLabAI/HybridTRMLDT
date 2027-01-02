"""Generate 4 publication-grade PNG figures for WIDTH-AIR-TRM-01 from sealed JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
FIG_DIR = EXP_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
    }
)

ARM_LABELS = {
    "frozen_base": "Frozen Base (5.16M)",
    "adamw_new_only": "AdamW New-Only",
    "adamw_replay_ce": "AdamW + Replay-CE",
    "adamw_air": "AdamW + AIR",
    "lora_air": "LoRA (+5.1%) + AIR",
    "width_growth_new_only": "Width Growth New-Only",
    "width_growth_replay_ce": "Width Growth + Replay-CE",
    "width_growth_air": "Width Growth + AIR",
    "width_growth_frozen_core_air": "Width Frozen-Core + AIR",
}

ARM_COLORS = {
    "frozen_base": "#6c757d",
    "adamw_new_only": "#c0392b",
    "adamw_replay_ce": "#e67e22",
    "adamw_air": "#d35400",
    "lora_air": "#8e44ad",
    "width_growth_new_only": "#e74c3c",
    "width_growth_replay_ce": "#2980b9",
    "width_growth_air": "#1b7837",
    "width_growth_frozen_core_air": "#16a085",
}


def plot_fig1_track1_retention_vs_acquisition(t1_eval: dict) -> None:
    """Fig 1: Track 1 — Base K=3 Retention vs New-Domain K=4 & Combined-240 Non-Compensatory Frontier."""
    agg = t1_eval["arm_aggregates"]
    arms = list(ARM_LABELS.keys())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6))

    # Left: Base K=3 Retention (x) vs New-Domain K=4 Exact Solve (y), clean non-overlapping callouts
    offsets = {
        "adamw_replay_ce": (8, -6),
        "width_growth_replay_ce": (8, -14),
        "adamw_new_only": (8, -4),
        "adamw_air": (8, 5),
        "width_growth_new_only": (-62, -24),
        "width_growth_air": (8, -10),
        "width_growth_frozen_core_air": (8, -5),
        "lora_air": (-40, 10),
        "frozen_base": (-68, 12),
    }
    for arm in arms:
        d = agg[arm]
        x = d["base_k3_retention_mean"] * 100.0
        y = d["k4_36_mean"] * 100.0
        w = d["worst_slice_mean"] * 100.0
        ms = 145 if arm == "width_growth_air" else (95 if arm == "width_growth_replay_ce" else 80)
        marker = "*" if arm == "width_growth_air" else ("D" if arm == "width_growth_replay_ce" else "o")
        ax1.scatter(x, y, s=ms, c=ARM_COLORS[arm], marker=marker, edgecolors="black", linewidth=0.8, zorder=4)
        dx, dy = offsets[arm]
        ax1.annotate(
            f"{ARM_LABELS[arm]}\n(C240={d['combined_240_mean']*100:.1f}%, W={w:.1f}%)",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color="#1f1f1f",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6} if abs(dx) > 20 or abs(dy) > 12 else None,
        )
    ax1.set_xlim(76.5, 102.5)
    ax1.set_ylim(14.5, 28.5)
    ax1.set_xlabel("Base K=3 Retention Rate (%)  [Higher = Less Forgetting]")
    ax1.set_ylabel("New-Domain K=4 Exact Solve Rate (%)")
    ax1.set_title("A. Retention vs. New-Domain K=4 Tradeoff\n(240 Fresh Untouched Roots, 65.0 TFLOPs Cold Budget)")

    # Right: Grouped horizontal bar chart with legend placed cleanly above plot
    order = sorted(arms, key=lambda a: agg[a]["combined_240_mean"])
    y_pos = np.arange(len(order))
    h = 0.27
    c240 = [agg[a]["combined_240_mean"] * 100.0 for a in order]
    wst = [agg[a]["worst_slice_mean"] * 100.0 for a in order]
    ret = [agg[a]["base_k3_retention_mean"] * 100.0 for a in order]

    ax2.barh(y_pos + h, c240, height=h, color="#1f77b4", label="Combined-240 Exact Solve")
    ax2.barh(y_pos, wst, height=h, color="#1b7837", label="Worst-Slice (OOD K=4)")
    ax2.barh(y_pos - h, ret, height=h, color="#ff7f0e", alpha=0.85, label="Base K=3 Retention")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([ARM_LABELS[a] for a in order], fontsize=8.5)
    ax2.set_xlabel("Verified Exact Rate (%)")
    ax2.set_xlim(0, 112)
    ax2.set_title("B. Non-Compensatory Track 1 Tournament Summary\n(3 Seeds, Exact StagecraftOracle.verify())")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, framealpha=0.95, fontsize=8.0)
    for i, (vc, vw, vr) in enumerate(zip(c240, wst, ret)):
        ax2.text(vc + 0.9, y_pos[i] + h, f"{vc:.1f}%", va="center", fontsize=7.4)
        ax2.text(vw + 0.9, y_pos[i], f"{vw:.1f}%", va="center", fontsize=7.4)
        ax2.text(vr + 0.9, y_pos[i] - h, f"{vr:.1f}%", va="center", fontsize=7.4)

    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / "fig1_track1_retention_vs_acquisition.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_track1_slices_and_pareto(t1_eval: dict) -> None:
    """Fig 2: Slice-by-slice heatmap (seen_nav, OOD automaton, OOD repair, OOD K=4) + Latency Pareto."""
    agg = t1_eval["arm_aggregates"]
    arms = [
        "frozen_base",
        "adamw_new_only",
        "adamw_replay_ce",
        "adamw_air",
        "lora_air",
        "width_growth_new_only",
        "width_growth_replay_ce",
        "width_growth_air",
        "width_growth_frozen_core_air",
    ]
    slices = ["seen_nav_mean", "ood_automaton_mean", "ood_repair_mean", "k4_36_mean", "base_k3_retention_mean"]
    slice_names = ["Seen Nav\n(K=3, n=108)", "OOD Automaton\n(K=3, n=48)", "OOD Repair\n(K=3, n=48)", "OOD K=4\n(n=36)", "Base K=3\nRetention"]
    mat = np.array([[agg[a][s] * 100.0 for s in slices] for a in arms])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.6), gridspec_kw={"width_ratios": [1.28, 1.05]})
    im = ax1.imshow(mat, cmap="YlGn", vmin=15, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(slice_names)))
    ax1.set_xticklabels(slice_names, fontsize=8.4)
    ax1.set_yticks(np.arange(len(arms)))
    ax1.set_yticklabels([ARM_LABELS[a] for a in arms], fontsize=8.5)
    ax1.set_title("A. Per-Slice Exact Solve & Base Retention (%)\n(AIR Boosts OOD Automaton +11 to +14 pp)")
    for i in range(len(arms)):
        for j in range(len(slices)):
            val = mat[i, j]
            col = "white" if val > 72 else "black"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", color=col, fontsize=8.4, fontweight="bold")
    fig.colorbar(im, ax=ax1, fraction=0.04, pad=0.03, label="Verified Rate (%)")

    # Right: Clean non-overlapping B=1 latency vs Combined-240 Pareto scatter
    pareto_2d = set(t1_eval["pareto_frontiers"]["2d_solve_vs_latency"])
    p_offsets = {
        "width_growth_frozen_core_air": (8, -6),
        "width_growth_air": (-72, 8),
        "width_growth_new_only": (-78, -18),
        "adamw_replay_ce": (10, 14),
        "width_growth_replay_ce": (12, -4),
        "adamw_air": (10, -18),
        "adamw_new_only": (8, 8),
        "lora_air": (-65, -24),
        "frozen_base": (-20, 14),
    }
    for a in arms:
        d = agg[a]
        x = d["b1_step_ms"]
        y = d["combined_240_mean"] * 100.0
        is_p = a in pareto_2d
        ax2.scatter(
            x,
            y,
            s=150 if is_p else 75,
            c=ARM_COLORS[a],
            marker="*" if is_p else "o",
            edgecolors="black",
            linewidth=1.0 if is_p else 0.6,
            zorder=4,
        )
        dx, dy = p_offsets[a]
        ax2.annotate(
            f"{ARM_LABELS[a]}\n({x:.1f}ms, {d['unique_params']/1e6:.2f}M)",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.6},
        )
    p_sorted = sorted(pareto_2d, key=lambda a: agg[a]["b1_step_ms"])
    if len(p_sorted) >= 2:
        ax2.plot(
            [agg[a]["b1_step_ms"] for a in p_sorted],
            [agg[a]["combined_240_mean"] * 100.0 for a in p_sorted],
            linestyle="--",
            color="#333333",
            linewidth=1.3,
            label="2D Solve-Latency Pareto",
        )
        ax2.legend(loc="lower left", framealpha=0.95)
    ax2.set_xlim(74, 114)
    ax2.set_ylim(45.0, 64.0)
    ax2.set_xlabel("B=1 Forward Step Latency (ms)  [Lower = Faster]")
    ax2.set_ylabel("Combined-240 Exact Solve Rate (%)")
    ax2.set_title("B. Inference Latency vs. Accuracy Frontier\n(Dense Width Merge Eliminates LoRA Wrapper Tax)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_track1_slices_and_pareto.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_track1_learning_curves(t1_train: dict) -> None:
    """Fig 3: Track 1 DEV Learning Curves vs. Billed Cold TFLOPs (Mean across 3 Seeds)."""
    runs = t1_train["runs"]
    focus_arms = [
        "adamw_new_only",
        "adamw_replay_ce",
        "adamw_air",
        "lora_air",
        "width_growth_new_only",
        "width_growth_replay_ce",
        "width_growth_air",
        "width_growth_frozen_core_air",
    ]
    seeds = t1_train["seeds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2))
    for arm in focus_arms:
        curves = [runs[f"{arm}__seed{s}"]["learning_curve"] for s in seeds]
        n_pts = min(len(c) for c in curves)
        xs = [float(np.mean([c[i]["cum_billed_tflops"] for c in curves])) for i in range(n_pts)]
        k3_ret = [float(np.mean([c[i]["dev_k3_retention"] for c in curves])) * 100.0 for i in range(n_pts)]
        k4_sol = [float(np.mean([c[i]["dev_k4_solve"] for c in curves])) * 100.0 for i in range(n_pts)]
        lw = 2.5 if arm in ("width_growth_air", "width_growth_replay_ce") else 1.5
        ls = "--" if "new_only" in arm else ("-." if "frozen_core" in arm else "-")
        ax1.plot(xs, k3_ret, label=ARM_LABELS[arm], color=ARM_COLORS[arm], linewidth=lw, linestyle=ls, marker="o", markersize=4.5)
        ax2.plot(xs, k4_sol, label=ARM_LABELS[arm], color=ARM_COLORS[arm], linewidth=lw, linestyle=ls, marker="s", markersize=4.5)

    ax1.set_xlabel("Cumulative Cold Billed Compute (TFLOPs, incl. 5.06 TF Teacher Pass)")
    ax1.set_ylabel("DEV Base K=3 Retention (%)")
    ax1.set_title("A. Base K=3 Retention Trajectory Under Equal Cold Budget")
    ax1.set_ylim(60, 104)
    ax1.legend(loc="lower left", fontsize=7.8, ncol=2, framealpha=0.92)

    ax2.set_xlabel("Cumulative Cold Billed Compute (TFLOPs, incl. 5.06 TF Teacher Pass)")
    ax2.set_ylabel("DEV New-Domain K=4 Exact Solve (%)")
    ax2.set_title("B. New-Domain K=4 Acquisition Trajectory Under Equal Cold Budget")
    ax2.set_ylim(-2, 34)
    ax2.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_track1_learning_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_track2_16pair_composition(t2_rec: dict) -> None:
    """Fig 4: Track 2 — Scaled 16-Pair Multi-Specialist Composition Tournament (10.0 TF Cold/Pair)."""
    summ = t2_rec["summary_by_method"]
    order = [
        "frozen_base",
        "naive_linear_blend",
        "lora_joint_sft",
        "lora_replay_ce",
        "lora_air",
        "width_growth_replay_ce",
        "width_growth_air",
    ]
    labels = [
        "Frozen Base",
        "Naive 50/50 Blend",
        "LoRA Joint SFT\n(No Retain)",
        "LoRA + Replay-CE\n(Matched Data)",
        "LoRA + AIR\n(PR#87 Incumbent)",
        "Width Growth\n+ Replay-CE",
        "Width Growth\n+ AIR",
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))

    x = np.arange(len(order))
    w = 0.25
    worst = [summ[m]["mean_worst_slice_acc"] * 100.0 for m in order]
    ret = [summ[m]["mean_acc_slice_retain"] * 100.0 for m in order]
    ro = [summ[m]["mean_closed_loop_rollout"] * 100.0 for m in order]

    ax1.bar(x - w, worst, width=w, color="#1b7837", label="Worst-Slice Action Acc")
    ax1.bar(x, ret, width=w, color="#ff7f0e", label="Base Retention Slice Acc")
    ax1.bar(x + w, ro, width=w, color="#1f77b4", label="Closed-Loop Rollout (n=192)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.2)
    ax1.set_ylabel("Held-Out Score (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("A. 16-Pair Composition Tournament (2x PR#87 Pilot)\nMatched Data & 10.0 TFLOPs Cold Budget per Pair")
    ax1.legend(loc="upper left", fontsize=8.2)
    for i, (vw, vr) in enumerate(zip(worst, ro)):
        ax1.text(x[i] - w, vw + 1.0, f"{vw:.1f}", ha="center", va="bottom", fontsize=7.0)
        ax1.text(x[i] + w, vr + 1.0, f"{vr:.1f}", ha="center", va="bottom", fontsize=7.0)

    recs = t2_rec["per_pair_records"]
    la_w = [r["methods"]["lora_air"]["worst_slice_acc"] * 100.0 for r in recs]
    wa_w = [r["methods"]["width_growth_air"]["worst_slice_acc"] * 100.0 for r in recs]
    la_r = [r["methods"]["lora_air"]["closed_loop_rollout_pass"] * 100.0 for r in recs]
    wa_r = [r["methods"]["width_growth_air"]["closed_loop_rollout_pass"] * 100.0 for r in recs]

    ax2.plot([20, 100], [20, 100], linestyle="--", color="#555555", linewidth=1.1, label="Parity Line (y = x)")
    ax2.scatter(la_w, wa_w, s=65, color="#1b7837", alpha=0.88, edgecolors="black", label="Worst-Slice Acc (16 pairs)")
    ax2.scatter(la_r, wa_r, s=65, color="#1f77b4", marker="s", alpha=0.82, edgecolors="black", label="Closed-Loop Rollout (16 pairs)")
    wins_w = sum(1 for a, b in zip(wa_w, la_w) if a > b + 1e-9)
    wins_r = sum(1 for a, b in zip(wa_r, la_r) if a > b + 1e-9)
    ax2.set_xlabel("LoRA (+5.1%) + AIR Score (%)")
    ax2.set_ylabel("Width Growth (+5.1%) + AIR Score (%)")
    ax2.set_xlim(22, 100)
    ax2.set_ylim(22, 100)
    ax2.set_title(
        f"B. Paired 16-Pair Head-to-Head: Width+AIR vs LoRA+AIR\n"
        f"(Width+AIR wins {wins_w}/16 worst-slice, {wins_r}/16 rollout)"
    )
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_track2_16pair_composition.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t1_train = json.loads((RECEIPTS_DIR / "phase1_track1_train.json").read_text(encoding="utf-8"))
    t1_eval = json.loads((RECEIPTS_DIR / "phase2_track1_eval.json").read_text(encoding="utf-8"))
    t2_rec = json.loads((RECEIPTS_DIR / "phase3_track2_composition.json").read_text(encoding="utf-8"))
    plot_fig1_track1_retention_vs_acquisition(t1_eval)
    plot_fig2_track1_slices_and_pareto(t1_eval)
    plot_fig3_track1_learning_curves(t1_train)
    plot_fig4_track2_16pair_composition(t2_rec)
    print("Generated 4 polished figures in", FIG_DIR, flush=True)


if __name__ == "__main__":
    main()
