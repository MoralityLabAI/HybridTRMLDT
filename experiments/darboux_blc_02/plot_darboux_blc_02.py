"""Publication-grade figure renderer for DARBOUX-BLC-02 (4 crisp 2-panel figures)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
FIG_DIR = EXP_DIR / "figures"

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 160,
    }
)


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPTS_DIR / name).read_text(encoding="utf-8"))


def plot_fig1_locality_energy_and_causal_retention(r1: dict[str, Any]) -> None:
    scopes = r1["depth_ladder_scopes"]
    labels = [s["scope_id"].replace("_global", "\n(global)").replace("_", "\n") for s in scopes]
    x = np.arange(len(scopes))

    e_pca = [s["pca_probe_jvp_capture"]["r16"] for s in scopes]
    e_causal = [s["blc_causal_vjp_energy"]["r16"] for s in scopes]
    live_blc = [s["capacity_gate_r16"]["holdout_live_ret_blc_r16"] for s in scopes]
    live_pca = [s["capacity_gate_r16"]["holdout_live_ret_pca_r16"] for s in scopes]
    live_rand = [s["capacity_gate_r16"]["holdout_live_ret_rand_r16"] for s in scopes]
    gates = [s["capacity_gate_r16"]["gate_pass"] for s in scopes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))

    ax1.plot(x, e_causal, "o-", color="#0F7B5F", lw=2.2, ms=6, label="BLC Causal VJP Energy E_causal(r=16)")
    ax1.plot(x, e_pca, "s--", color="#D94B43", lw=2.0, ms=5.5, label="Static PCA-Probe JVP Capture E_pca(r=16)")
    ax1.axhline(0.70, color="#0F7B5F", ls=":", lw=1.2, alpha=0.8, label="Gate Floor E_causal >= 0.70")
    ax1.axhline(0.057, color="#8B1E1E", ls="-.", lw=1.2, alpha=0.8, label="D-ADAPTER-01 Global 34L (5.7%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_ylabel("Rank-16 Energy Fraction")
    ax1.set_title("A. Per-Layer / Per-Visit / Multi-Visit JVP Energy Curves (1L -> 36L)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.92)

    ax2.plot(x, live_blc, "o-", color="#0F7B5F", lw=2.2, ms=6, label="Top-16 BLC Causal Subspace (Holdout)")
    ax2.plot(x, live_pca, "^--", color="#7B42BC", lw=1.8, ms=5.5, label="Top-16 Static Activation PCA (Holdout)")
    ax2.plot(x, live_rand, "x:", color="#707B8C", lw=1.6, ms=5.5, label="Random Rank-16 Subspace Sham")
    for xi, (lb, gp) in enumerate(zip(live_blc, gates)):
        col = "#0F7B5F" if gp else "#C0392B"
        txt = "PASS" if gp else "FAIL"
        ax2.annotate(txt, (xi, max(lb, 0.02)), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=6.8, fontweight="bold", color=col)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    y_hi = max(1.12, max(live_blc + live_pca + [0.5]) + 0.18)
    ax2.set_ylim(-0.08, y_hi)
    ax2.set_ylabel("Retained Fraction of Full Live CF Shift")
    ax2.set_title("B. Live Nonlinear Counterfactual Retention & Capacity Gate")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.92)

    plt.tight_layout()
    out = FIG_DIR / "fig1_locality_energy_and_causal_retention.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Rendered {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def plot_fig2_gated_local_vs_global_and_shuffle(r1: dict[str, Any]) -> None:
    vals = r1["prospective_transport_validations"]
    methods = [
        ("darboux_blc", "Darboux-BLC", "#0F7B5F"),
        ("shuffled_dir_d", "Shuffled-Dir D", "#E07A22"),
        ("d_adapter_pca_d", "D-Adapter PCA-D", "#D94B43"),
        ("lora_matched", "LoRA (Matched)", "#2563EB"),
        ("pca_matched", "PCA (Matched)", "#7B42BC"),
        ("darboux_pure", "Darboux-Pure", "#A63603"),
        ("random_orth_sham", "Random Sham", "#707B8C"),
    ]
    x = np.arange(len(vals))
    w = 0.115

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.6))
    for i, (mk, ml, col) in enumerate(methods):
        shifts = [v["methods"][mk]["cf_prob_shift"] for v in vals]
        flips = [v["methods"][mk]["cf_flip_acc"] for v in vals]
        off = (i - (len(methods) - 1) / 2.0) * w
        ax1.bar(x + off, shifts, width=w, color=col, edgecolor="#222", linewidth=0.5, label=ml)
        ax2.bar(x + off, flips, width=w, color=col, edgecolor="#222", linewidth=0.5, label=ml)

    short_names = {
        "local_L0_to_L1_1L": "Local L0->L1\n(1L, y-only)",
        "local_V1_to_V2_6L": "Local V1->V2\n(6L, y-only)",
        "global_4vis_24L_5m_to_mag2x": "Global 4-Vis 24L\n(5M->Mag2x)",
        "local_coupled_yz_V1_to_V2_6L": "Local V1->V2 (6L)\nCoupled (y,z) Q32",
    }
    xlabels = [
        f"{short_names.get(v['transfer_id'], v['transfer_id'])}\n[Gate: {'PASS' if v['pair_gate_pass'] else 'FAIL'}]"
        for v in vals
    ]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=7.8)
    ax1.set_ylim(-0.02, 0.38)
    ax1.set_ylabel("Fresh Held-Out CF Prob Shift (n=64)")
    ax1.set_title("A. Live Intervention Shift: Local vs Global + Shuffled-Dir")
    ax1.axhline(0.0, color="#222", lw=0.8)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True, framealpha=0.95)

    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=7.8)
    ax2.set_ylabel("Exact Counterfactual Action Flip Acc")
    ax2.set_title("B. Exact Flip Fidelity Across Capacity Gate Outcomes")
    ax2.set_ylim(0.0, max(0.50, max(v["methods"]["lora_matched"]["cf_flip_acc"] for v in vals) + 0.08))

    plt.tight_layout()
    out = FIG_DIR / "fig2_gated_local_vs_global_and_shuffle.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Rendered {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def plot_fig3_cheap_screening_vs_global_d_arena(r2: dict[str, Any]) -> None:
    methods = [
        ("ordinary_adapter_sim", "LoRA Sim\n(0 fwd)", "#0F7B5F"),
        ("cheap_pca_act_screen", "PCA Act\n(0 JVP)", "#2563EB"),
        ("cheap_cca_act_screen", "CCA Act\n(0 JVP)", "#7B42BC"),
        ("local_gated_jvp_screen", "Local JVP\n(1-vis)", "#1B6B93"),
        ("ungated_global_d", "Global D\n(4-vis 24L)", "#D94B43"),
        ("shuffled_dir_d", "Shuf-Dir D\n(R J2 R^T)", "#E07A22"),
        ("shuffled_pred_null", "Random\nNull", "#707B8C"),
    ]
    lb_acc = r2["screening_leaderboard"]["arena_action_acc"]["methods"]
    lb_nll = r2["screening_leaderboard"]["arena_gold_nll_gain"]["methods"]
    lb_ro = r2["screening_leaderboard"]["arena_closed_loop_pass"]["methods"]
    comp = r2["screening_compute_seconds"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 4.8))
    x = np.arange(len(methods))
    w = 0.26
    ax1.bar(x - w, [lb_acc[m[0]]["spearman_rho"] for m in methods], width=w, color="#0F7B5F", edgecolor="#222", lw=0.5, label="Verified Action Acc rho")
    ax1.bar(x, [lb_ro[m[0]]["spearman_rho"] for m in methods], width=w, color="#2563EB", edgecolor="#222", lw=0.5, label="Closed-Loop Rollout rho")
    ax1.bar(x + w, [lb_nll[m[0]]["spearman_rho"] for m in methods], width=w, color="#E07A22", edgecolor="#222", lw=0.5, label="Gold-NLL Gain rho")
    ax1.axhline(0.0, color="#222", lw=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in methods], fontsize=7.8)
    ax1.set_ylabel("Fresh 28-Pair Spearman rho")
    ax1.set_title("A. Pre-Committed 28-Pair Screening Leaderboard (Zero Leakage)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94)

    # Panel B: Compute cost vs Top-3 mean regret (Action Acc)
    pts_methods = [
        ("ordinary_adapter_sim", "Ordinary LoRA Sim (0.11s, reg=0.008)", "#0F7B5F", (12, 16)),
        ("local_gated_jvp_screen", "Local 1-Vis JVP (48.9s, reg=0.011)", "#1B6B93", (-150, 34)),
        ("ungated_global_d", "Ungated Global D (151.9s, reg=0.014)", "#D94B43", (-185, 8)),
        ("cheap_pca_act_screen", "Cheap PCA Act (137s, reg=0.197)", "#2563EB", (-180, -4)),
        ("cheap_cca_act_screen", "Cheap CCA Act (137s, reg=0.481)", "#7B42BC", (-180, -14)),
    ]
    for mk, lbl, col, offset in pts_methods:
        sec = max(float(comp.get(mk, 0.001)), 0.001)
        reg3 = lb_acc[mk]["regret"]["top3"]["mean_topk_regret"]
        ax2.scatter([sec], [reg3], s=115, color=col, edgecolor="#111", linewidth=0.9, zorder=4)
        ax2.annotate(
            lbl,
            (sec, reg3),
            xytext=offset,
            textcoords="offset points",
            fontsize=7.9,
            fontweight="bold" if mk in ("ordinary_adapter_sim", "local_gated_jvp_screen", "ungated_global_d") else "normal",
            arrowprops={"arrowstyle": "->", "color": "#555", "lw": 0.75},
        )
    ax2.set_xscale("log")
    ax2.set_xlim(0.06, 320.0)
    ax2.set_ylim(-0.03, 0.54)
    ax2.set_xlabel("Screening Compute Wall Time (s, Log Scale)")
    ax2.set_ylabel("Top-3 Mean Combination Regret (Lower = Better)")
    ax2.set_title("B. Screening Cost-Regret Frontier (Cheap Screening vs Global D)")

    plt.tight_layout()
    out = FIG_DIR / "fig3_cheap_screening_vs_global_d_arena.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Rendered {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def plot_fig4_anti_interference_retention_frontier(r3: dict[str, Any]) -> None:
    summ = r3["summary_by_method"]
    order = [
        ("frozen_base", "Frozen\nBase", "#707B8C"),
        ("naive_linear_blend", "Naive\nBlend", "#D94B43"),
        ("zero_shot_local_orth_conj", "Zero-Shot\nOrth/Conj", "#E07A22"),
        ("naive_joint_sft", "Naive Joint\nSFT (No Ret)", "#7B42BC"),
        ("anti_interference_retention_sft", "Anti-Interf +\nRetention SFT", "#0F7B5F"),
        ("gated_local_d_plus_retention_sft", "Gated Local +\nRetention SFT", "#1B6B93"),
    ]
    x = np.arange(len(order))
    w = 0.20

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.7))
    ax1.bar(x - 1.5 * w, [summ[m[0]]["mean_acc_slice_a"] for m in order], width=w, color="#2563EB", edgecolor="#222", lw=0.5, label="Specialist A Slice")
    ax1.bar(x - 0.5 * w, [summ[m[0]]["mean_acc_slice_b"] for m in order], width=w, color="#1B6B93", edgecolor="#222", lw=0.5, label="Specialist B Slice")
    ax1.bar(x + 0.5 * w, [summ[m[0]]["mean_acc_slice_retain"] for m in order], width=w, color="#0F7B5F", edgecolor="#222", lw=0.5, label="Base Retention Slice")
    ax1.bar(x + 1.5 * w, [summ[m[0]]["mean_worst_slice_acc"] for m in order], width=w, color="#D94B43", edgecolor="#222", lw=0.5, label="Non-Compensatory Min Slice")
    ax1.axhline(summ["frozen_base"]["mean_acc_slice_retain"], color="#0F7B5F", ls=":", lw=1.1, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in order], fontsize=8.0)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("Verified Stagecraft Action Accuracy")
    ax1.set_title("A. Non-Compensatory 3-Slice Frontier Across 8 Specialist Pairs")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: Closed-Loop StagecraftOracle Rollout Pass Rate & Zero-Regression Pass Rate
    w2 = 0.34
    ro_vals = [summ[m[0]]["mean_closed_loop_rollout"] for m in order]
    zr_vals = [summ[m[0]]["zero_regression_pass_rate"] for m in order]
    b1 = ax2.bar(x - w2 / 2, ro_vals, width=w2, color="#0F7B5F", edgecolor="#222", lw=0.5, label="Closed-Loop Oracle Rollout Pass")
    b2 = ax2.bar(x + w2 / 2, zr_vals, width=w2, color="#2563EB", edgecolor="#222", lw=0.5, label="Zero-Regression Pair Pass Rate")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in order], fontsize=8.0)
    ax2.set_ylim(0.0, 1.15)
    ax2.set_ylabel("Verified Pass Rate")
    ax2.set_title("B. Closed-Loop Oracle Rollouts & Zero-Regression Pass Rate")
    ax2.legend(loc="upper left", frameon=True)

    plt.tight_layout()
    out = FIG_DIR / "fig4_anti_interference_retention_frontier.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Rendered {out.name} ({out.stat().st_size / 1024:.1f} KiB)")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    r1 = _load("regime1_locality_capacity_gate.json")
    r2 = _load("regime2_cheap_screening_arena.json")
    r3 = _load("regime3_anti_interference_retention.json")
    plot_fig1_locality_energy_and_causal_retention(r1)
    plot_fig2_gated_local_vs_global_and_shuffle(r1)
    plot_fig3_cheap_screening_vs_global_d_arena(r2)
    plot_fig4_anti_interference_retention_frontier(r3)


if __name__ == "__main__":
    main()
