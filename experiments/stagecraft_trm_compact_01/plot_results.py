"""Publication-grade figure generator for STAGECRAFT-TRM-COMPACT-01."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS = EXP_DIR / "receipts"
FIGURES = EXP_DIR / "figures"

COLORS = {
    "foundry_5m_stagecraft": "#1f4e79",
    "blc_compact_2x": "#0b8a5f",
    "blc_compact_4x": "#2ca02c",
    "mag_uniform_2x": "#d97706",
    "mag_uniform_4x": "#f59e0b",
    "scratch_2x": "#7c3aed",
    "scratch_4x": "#a855f7",
    "blc_compact_2x_a0": "#64748b",
    "blc_compact_4x_a0": "#94a3b8",
    "symbolic_oracle": "#111827",
}


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def plot_fig1_learning_curves(p1: dict[str, Any], p2: dict[str, Any], p3: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: 5M 3-Stage Curriculum Learning Curve
    ax = axes[0]
    curve = p1["result"]["curve"]
    steps = [e["step"] for e in curve]
    act = [e["dev_action_acc"] for e in curve]
    f26 = [e["dev_full20_exact"] for e in curve]
    roll = [e["dev_rollout_correct"] for e in curve]

    ax.plot(steps, act, "-o", color="#1f4e79", lw=2.2, label="Dev Step Action Acc")
    ax.plot(steps, f26, "-s", color="#0b8a5f", lw=2.0, label="Dev 26-Slot Verified Transition Exact")
    ax.plot(steps, roll, "-^", color="#dc2626", lw=2.4, label="Dev Closed-Loop Rollout (W1-W4)")

    for st in p1["curriculum"][:-1]:
        ax.axvline(st["end_step"], color="#6b7280", ls="--", lw=1.1, alpha=0.8)
    s_bounds = [0] + [st["end_step"] for st in p1["curriculum"]]
    s_labels = ["S1:\nW1-W2", "S2:\nW3-W4", "S3:\nFresh", "S4:\nMRV Cryst."]
    for idx in range(len(p1["curriculum"])):
        mid = 0.5 * (s_bounds[idx] + s_bounds[idx + 1])
        lbl = s_labels[idx] if idx < len(s_labels) else f"S{idx+1}"
        ax.text(mid, 0.96, lbl, ha="center", va="top", fontsize=8.0, color="#374151",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.75))

    ax.set_title("A. 5M Two-State TRM (R14 Full BPTT) Streamed Curriculum", fontsize=11, fontweight="bold")
    ax.set_xlabel("Optimizer Steps (FP32 CPU, 4 Threads)")
    ax.set_ylabel("Accuracy / Full-Trajectory Correctness")
    ax.set_ylim(-0.02, 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel B: 5M vs Matched Scratch 2x/4x & BLC Compact A0->A1 Calibration
    ax = axes[1]
    ax.plot(steps, roll, "-o", color=COLORS["foundry_5m_stagecraft"], lw=2.3, label="5M Teacher (R14)")
    for sid, label in [("scratch_2x", "Scratch 2x (Matched)"), ("scratch_4x", "Scratch 4x (Matched)")]:
        sc_c = p3["models"][sid]["curve"]
        ax.plot([e["step"] for e in sc_c], [e["dev_rollout_correct"] for e in sc_c], "--s", color=COLORS[sid], lw=1.9, label=label)
    for cid, label in [("blc_compact_2x", "BLC Compact 2x (A0->A1)"), ("blc_compact_4x", "BLC Compact 4x (A0->A1)")]:
        cc = p2["variants"][cid]["track_a1_calibrated"]["curve"]
        ax.plot([e["step"] for e in cc], [e["dev_rollout_correct"] for e in cc], "-^", color=COLORS[cid], lw=2.1, label=label)

    ax.set_title("B. Dev Closed-Loop Rollout: 5M vs Compact (A0->A1) vs Scratch", fontsize=11, fontweight="bold")
    ax.set_xlabel("Optimizer Steps (Own Run Budget)")
    ax.set_ylabel("Dev Closed-Loop Trajectory Correctness")
    ax.set_ylim(-0.02, 1.06)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    out = FIGURES / "fig1_learning_curve_5m_and_scratch.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig2_width_and_ood(p4: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)
    models = p4["models"]
    oracle = p4["symbolic_oracle"]
    show_ids = [
        ("foundry_5m_stagecraft", "5M TRM (1x)"),
        ("blc_compact_2x", "BLC Compact 2x"),
        ("mag_uniform_2x", "Mag Uniform 2x"),
        ("scratch_2x", "Scratch 2x"),
        ("blc_compact_4x", "BLC Compact 4x"),
        ("mag_uniform_4x", "Mag Uniform 4x"),
        ("scratch_4x", "Scratch 4x"),
    ]
    ws = ["W1", "W2", "W3", "W4"]
    x = np.arange(len(ws))

    # Panel A: Holdout Seen Topologies by Width
    ax = axes[0]
    ax.plot(x, [oracle["holdout_seen_nav"]["by_width"][w]["hard_floor_rate"] for w in ws], "k:", lw=2.2, label="Symbolic Oracle")
    for mid, lbl in show_ids:
        bw = models[mid]["holdout_seen_nav"]["by_width"]
        ls = "-" if ("blc" in mid or "5m" in mid) else "--"
        ax.plot(x, [bw[w]["hard_floor_rate"] for w in ws], ls + "o", color=COLORS[mid], lw=1.9, label=lbl)
    ax.set_xticks(x, ws)
    ax.set_ylim(-0.03, 1.07)
    ax.set_title("A. Held-Out Seen Topologies (n=72)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Verified Full-Trajectory Correctness")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.6, loc="lower left")

    # Panel B: Permanent OOD Unseen Topology (`automaton_promptbook`)
    ax = axes[1]
    ax.plot(x, [oracle["ood_fresh_topology_automaton"]["by_width"][w]["hard_floor_rate"] for w in ws], "k:", lw=2.2, label="Symbolic Oracle")
    for mid, lbl in show_ids:
        bw = models[mid]["ood_fresh_topology_automaton"]["by_width"]
        ls = "-" if ("blc" in mid or "5m" in mid) else "--"
        ax.plot(x, [bw[w]["hard_floor_rate"] for w in ws], ls + "s", color=COLORS[mid], lw=1.9, label=lbl)
    ax.set_xticks(x, ws)
    ax.set_ylim(-0.03, 1.07)
    ax.set_title("B. OOD Unseen Topology: automaton_promptbook (n=36)", fontsize=10.5, fontweight="bold")
    ax.grid(alpha=0.25)

    # Panel C: OOD Counterfactual Repair (n=48) & OOD K=4 Domain Expansion (n=36)
    ax = axes[2]
    bar_ids = [m[0] for m in show_ids] + ["symbolic_oracle"]
    bar_lbls = [m[1] for m in show_ids] + ["Oracle"]
    rep_vals = [models[m]["ood_repair"]["full_trajectory_correctness"] for m, _ in show_ids] + [
        oracle["ood_repair"]["full_trajectory_correctness"]
    ]
    k4_vals = [models[m]["ood_domain_k4"]["full_trajectory_correctness"] for m, _ in show_ids] + [
        oracle["ood_domain_k4"]["full_trajectory_correctness"]
    ]
    y = np.arange(len(bar_ids))
    h = 0.36
    ax.barh(y - h / 2, rep_vals, height=h, color="#0b8a5f", alpha=0.9, label="OOD Repair (W1-W4, n=48)")
    ax.barh(y + h / 2, k4_vals, height=h, color="#2563eb", alpha=0.85, label="OOD K=4 Expansion (W1-W3, n=36)")
    ax.set_yticks(y, bar_lbls, fontsize=8.5)
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Verified Hard-Floor Trajectory Correctness")
    ax.set_title("C. OOD Counterfactual Repair & K=4 Expansion", fontsize=10.5, fontweight="bold")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right")

    fig.tight_layout()
    out = FIGURES / "fig2_width_scaling_and_ood_repair.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig3_blc_specialists_and_causality(p2: dict[str, Any], p4: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: 2x8 Attention Head BLC Specialist Heatmap + Preserved Head Markers
    ax = axes[0]
    recs = p2["blc_decomposition"]["head_records"]
    mat = np.zeros((2, 8), dtype=float)
    for r in recs:
        mat[int(r["layer"]), int(r["head"])] = float(r["blc_combined_score"])
    im = ax.imshow(mat, cmap="YlGnBu", aspect="auto", vmin=0.0, vmax=max(1.0, float(mat.max())))
    kept_2x = p2["variants"]["blc_compact_2x"]["excision"]["kept_heads_per_layer"]
    kept_4x = p2["variants"]["blc_compact_4x"]["excision"]["kept_heads_per_layer"]
    for l in range(2):
        for h in range(8):
            tag = "4x" if h in kept_4x[l] else ("2x" if h in kept_2x[l] else "X")
            txt = f"{mat[l, h]:.2f}\n[{tag}]"
            color = "white" if mat[l, h] > 0.55 * float(mat.max()) else "#111827"
            ax.text(h, l, txt, ha="center", va="center", fontsize=8.5, fontweight="bold", color=color)
    ax.set_yticks([0, 1], ["Layer 0", "Layer 1"])
    ax.set_xticks(range(8), [f"H{i}" for i in range(8)])
    ax.set_title("A. BLC Causal Head Scores ([4x]=kept@4x, [2x]=kept@2x, [X]=excised)", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax, shrink=0.82, label="BLC Causal Score (DEV)")

    # Panel B: Two-State (y, z) Counterfactual Causal Patching vs Norm-Matched Sham
    ax = axes[1]
    order = [
        ("foundry_5m_stagecraft", "5M (1x)"),
        ("blc_compact_2x", "BLC 2x"),
        ("mag_uniform_2x", "Mag 2x"),
        ("scratch_2x", "Scratch 2x"),
        ("blc_compact_4x", "BLC 4x"),
        ("mag_uniform_4x", "Mag 4x"),
        ("scratch_4x", "Scratch 4x"),
    ]
    xs = np.arange(len(order))
    w = 0.25
    zm = [p4["models"][m]["yz_causal_fidelity"]["z_causal_margin"] for m, _ in order]
    ym = [p4["models"][m]["yz_causal_fidelity"]["y_causal_margin"] for m, _ in order]
    yzm = [p4["models"][m]["yz_causal_fidelity"]["yz_causal_margin"] for m, _ in order]
    ax.bar(xs - w, zm, width=w, color="#0b8a5f", label="z-only Causal Margin")
    ax.bar(xs, ym, width=w, color="#2563eb", label="y-only Causal Margin")
    ax.bar(xs + w, yzm, width=w, color="#1f4e79", label="Joint (y,z) Causal Margin")
    ax.axhline(0.05, color="#dc2626", ls="--", lw=1.2, label="NK-GDL-01 Mirage Floor (0.05)")
    ax.set_xticks(xs, [lbl for _, lbl in order], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylabel("Sham-Adjusted Target Action Prob Shift")
    ax.set_title("B. Held-Out Two-State (y, z) Counterfactual Patching (n=64 pairs)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    out = FIGURES / "fig3_blc_specialist_decomposition_and_causality.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig4_zaxis_mdl_latency(p4: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)

    # Panel A: 3D Z-Axis Frontier Family Hypervolumes (Param vs Canonical zstd-19 MDL)
    ax = axes[0]
    fams = [
        ("blc_specialist_compact_a1", "BLC Specialist\n(2x+4x A1)"),
        ("mag_uniform_compact_a1", "Mag Uniform\n(2x+4x A1)"),
        ("matched_scratch_trm", "Matched Scratch\n(2x+4x R14)"),
        ("blc_specialist_zero_sgd_a0", "BLC Zero-SGD\n(2x+4x A0)"),
    ]
    xs = np.arange(len(fams))
    w = 0.35
    hvp = [p4["family_3d_zaxis_frontiers"][k]["hv3d_param"] for k, _ in fams]
    hvm = [p4["family_3d_zaxis_frontiers"][k]["hv3d_mdl"] for k, _ in fams]
    b1 = ax.bar(xs - w / 2, hvp, width=w, color="#0b8a5f", label="HV_3D (Z_param)")
    b2 = ax.bar(xs + w / 2, hvm, width=w, color="#1f4e79", label="HV_3D (Z_MDL zstd-19)")
    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs, [lbl for _, lbl in fams], fontsize=8.8)
    ax.set_ylabel("3D Dominated Hypervolume (Utility x Causal x Z)")
    ax.set_title("A. CB26 3D Compactness Z-Axis Frontier (K=3 n=156)", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, max(hvp + hvm + [0.15]) * 1.22)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel B: MDL Size (MiB) & B=1 Per-Step Latency vs Utility
    ax = axes[1]
    pts = [
        ("foundry_5m_stagecraft", "5M (1x)"),
        ("blc_compact_2x", "BLC 2x"),
        ("mag_uniform_2x", "Mag 2x"),
        ("scratch_2x", "Scratch 2x"),
        ("blc_compact_4x", "BLC 4x"),
        ("mag_uniform_4x", "Mag 4x"),
        ("scratch_4x", "Scratch 4x"),
    ]
    for mid, lbl in pts:
        m = p4["models"][mid]
        mdl_mb = m["mdl"]["mdl_zstd19_bytes"] / (1024 * 1024)
        util = m["combined_k3_trajectory_correctness"]
        lat = m["b1_latency"]["overall_mean_step_ms"]
        ax.scatter(mdl_mb, util, s=max(45, lat * 0.9), color=COLORS[mid], edgecolors="black", alpha=0.9, zorder=4)
        ax.annotate(f"{lbl}\n({mdl_mb:.1f} MiB, {lat:.0f}ms)", (mdl_mb, util), xytext=(5, 4), textcoords="offset points", fontsize=7.6)

    # Also plot Exact Symbolic Oracle reference
    o_mb = p4["symbolic_oracle"]["mdl"]["mdl_zstd19_bytes"] / (1024 * 1024)
    ax.scatter(o_mb, 1.0, s=110, marker="*", color="black", zorder=5)
    ax.annotate(f"Symbolic Oracle\n({o_mb*1024:.1f} KiB)", (o_mb, 1.0), xytext=(8, -14), textcoords="offset points", fontsize=8.0, fontweight="bold")

    ax.set_xlabel("Canonical zstd-19 MDL Size (MiB)")
    ax.set_ylabel("Combined K=3 Full-Trajectory Correctness (n=156)")
    ax.set_title("B. Utility vs Canonical MDL Size (Marker Size = B=1 Step ms)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.8, 22.8)
    ax.set_ylim(-0.04, 1.12)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out = FIGURES / "fig4_zaxis_3d_frontier_mdl_latency.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    p1 = _load("phase1_train_5m.json")
    p2 = _load("phase2_compaction.json")
    p3 = _load("phase3_scratch_baselines.json")
    p4 = _load("phase4_full_eval.json")
    paths = [
        plot_fig1_learning_curves(p1, p2, p3),
        plot_fig2_width_and_ood(p4),
        plot_fig3_blc_specialists_and_causality(p2, p4),
        plot_fig4_zaxis_mdl_latency(p4),
    ]
    for p in paths:
        print(f"Rendered {p.name} ({p.stat().st_size/1024:.1f} KiB)")


if __name__ == "__main__":
    main()
