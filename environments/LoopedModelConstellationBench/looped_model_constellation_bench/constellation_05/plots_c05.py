"""Publication-grade plots for CONSTELLATION-05 (Agg backend, Okabe-Ito palette)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "gray": "#6E6E6E",
    "black": "#1F1F1F",
}


def _save_both(fig: Any, out_prefix: Path) -> dict[str, str]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_prefix.with_suffix(".png")
    svg_p = out_prefix.with_suffix(".svg")
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


def plot_blc22_rho_and_fresh_comparison(
    blc22_cal: Mapping[str, Any],
    c05_summary: Mapping[str, Any],
    out_prefix: Path,
) -> dict[str, str]:
    models = ["nanbeige_4.2_3b", "dory_1.0_4b", "hrm_text_1b", "qwen35_0.8b_q0", "aleph_a_1b", "huginn_0125"]
    short = ["Nanbeige\n3B", "Dory\n4B", "HRM-Text\n1B", "Qwen3.5\n0.8B", "Aleph-A\n1B", "Huginn\n3.5B"]
    mat_raw = blc22_cal["rho_med_calibrated_matrix"]
    arr = np.array([[float(mat_raw[a][b] or 0.0) for b in models] for a in models], dtype=np.float64)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(wspace=0.32, top=0.84, bottom=0.18)

    im = ax_a.imshow(arr, vmin=-0.6, vmax=1.0, cmap="RdBu_r", aspect="auto")
    ax_a.set_xticks(range(len(models)))
    ax_a.set_yticks(range(len(models)))
    ax_a.set_xticklabels(short, fontsize=8.0, rotation=20, ha="right")
    ax_a.set_yticklabels(short, fontsize=8.0)
    ax_a.set_title("A. BLC-22 Calibration: Median-Calibrated Error ρ (48 Plays)")
    for i in range(len(models)):
        for j in range(len(models)):
            v = arr[i, j]
            ax_a.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7.6, color="white" if abs(v) > 0.55 else "#111111", fontweight="bold" if i != j and abs(v) < 0.1 else "normal")
    cbar = fig.colorbar(im, ax=ax_a, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson error correlation ρ")

    # Panel B: BLC-22 calibration vs Fresh 64-play C05 measured rho vs Nanbeige DPS
    fresh = c05_summary["measured_cross_model_rho_fresh_64_plays"]
    comp_b = blc22_cal["oracle_complementarity_vs_nanbeige"]
    pair_labels = [
        "NB vs\nSame-NB\nRogue",
        "NB vs\nHRM-Text\n(BLC-22 med)",
        "NB vs\nHRM-Text\n(fresh med*)",
        "NB vs\nQwen3.5\n(BLC-22 med)",
    ]
    b_vals = [
        np.nan,
        float(comp_b["hrm_text_1b"]["med_cal_rho_err"] or 0.0),
        float(comp_b["hrm_text_1b"]["med_cal_rho_err"] or 0.0),
        float(comp_b["qwen35_0.8b_q0"]["med_cal_rho_err"] or 0.0),
    ]
    f_vals = [
        float(fresh["nanbeige_dps__vs__nanbeige_same_model_rogue"]["rho_err_overall"] or 0.0),
        float(fresh["nanbeige_dps__vs__hrm_blc22_med"]["rho_err_overall"] or 0.0),
        float(fresh["nanbeige_dps__vs__hrm_fresh_med_diag"]["rho_err_overall"] or 0.0),
        float(fresh["nanbeige_dps__vs__qwen_blc22_med"]["rho_err_overall"] or 0.0),
    ]
    xs = np.arange(len(pair_labels))
    bw = 0.34
    for i in range(len(xs)):
        if not np.isnan(b_vals[i]):
            ax_b.bar(xs[i] - bw / 2, b_vals[i], width=bw * 0.92, color=OKABE_ITO["sky"], label="BLC-22 calibration (48 plays)" if i == 1 else None, zorder=3)
        ax_b.bar(xs[i] + (0.0 if np.isnan(b_vals[i]) else bw / 2), f_vals[i], width=bw * 0.92, color=OKABE_ITO["blue"], label="C05 fresh NPU (64 plays)" if i == 0 else None, zorder=3)
    ax_b.axhline(0.0, color="#333333", linewidth=0.9)
    ax_b.axhline(0.25, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.1, label="C04 simulated threshold (ρ=0.25)")
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels(pair_labels, fontsize=8.0)
    ax_b.set_ylim(-0.55, 1.05)
    ax_b.set_ylabel("Measured Error Correlation ρ vs Nanbeige DPS")
    ax_b.set_title("B. Real XDNA2 NPU Error Correlation: Calibration vs Fresh Roots")
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper right", fontsize=7.6)

    fig.suptitle("CONSTELLATION-05: Real Cross-Architecture Error Correlation on AMD XDNA2 NPU (0 MiB GPU VRAM)", fontsize=12.0, fontweight="bold", y=0.96)
    return _save_both(fig, out_prefix)


def plot_c05_arms_and_regimes(c05_summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    arm_order = [
        ("solo_nanbeige", "Solo\nNanbeige"),
        ("fixed_workflow_plus_counter", "Fixed+Counter\n(Incumbent)"),
        ("lean_same_model_rogue_override", "Lean Same\nNB Rogue"),
        ("lean_indep_hrm_rogue_override", "Lean Indep\nHRM Override"),
        ("lean_indep_hrm_abstain_gate", "Lean Indep\nHRM Abstain"),
        ("lean_indep_qwen_rogue_override", "Lean Indep\nQwen Override"),
        ("lean_indep_qwen_abstain_gate", "Lean Indep\nQwen Abstain"),
        ("lean_dual_indep_2of3_majority", "Lean 2-of-3\nNB+HRM+Qwen"),
        ("unverified_raw_hrm_t05_ctrl", "Raw HRM\nt=0.5 (ctrl)"),
        ("span_ref_indep_hrm_rogue_ub", "Span-Ref HRM\n[UB*]"),
        ("span_ref_indep_qwen_rogue_ub", "Span-Ref Qwen\n[UB*]"),
    ]
    arms = c05_summary["arm_summaries"]
    present = [(k, lbl) for k, lbl in arm_order if k in arms]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(13.2, 7.6), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(hspace=0.46, top=0.90, bottom=0.12)

    xs = np.arange(len(present))
    bw = 0.36
    play_acc = [float(arms[k]["play_exact_acc"]) for k, _ in present]
    quad_acc = [float(arms[k]["quad_joint_rate"]) for k, _ in present]
    is_ub = [bool(arms[k]["is_upper_bound_span_ref"]) for k, _ in present]

    for i in xs:
        hatch = "//" if is_ub[i] else None
        ax_a.bar(i - bw / 2, play_acc[i], width=bw * 0.92, color=OKABE_ITO["blue"], hatch=hatch, edgecolor="white", linewidth=0.5, label="Play Exact Acc (64)" if i == 0 else None, zorder=3)
        ax_a.bar(i + bw / 2, quad_acc[i], width=bw * 0.92, color=OKABE_ITO["green"], hatch=hatch, edgecolor="white", linewidth=0.5, label="Strict Quad Joint (16)" if i == 0 else None, zorder=3)
        ax_a.text(i - bw / 2, play_acc[i] + 0.015, f"{play_acc[i]:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=0)
        ax_a.text(i + bw / 2, quad_acc[i] + 0.015, f"{quad_acc[i]:.2f}", ha="center", va="bottom", fontsize=6.6, rotation=0)

    first_ub = next((i for i, fl in enumerate(is_ub) if fl), None)
    if first_ub is not None:
        ax_a.axvline(first_ub - 0.5, color="#888888", linestyle=":", linewidth=1.2)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=7.6)
    ax_a.set_ylim(0.0, 1.12)
    ax_a.set_ylabel("Exactness / Joint Rate")
    ax_a.set_title("A. Fresh 16-Quad XDNA2 NPU Qualification: Zero-Oracle Arms vs Verifier Span-Gate Upper Bounds [UB*]")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper left", ncol=2, fontsize=8.4)

    # Panel B: Regime heatmap (play exactness across N1, N2, N3, N4)
    regimes = ["N1_repealed_protocol", "N2_perjured_supersession", "N3_corroborated_indirect", "N4_independent_prose"]
    reg_short = ["N1 Repealed", "N2 Perjured", "N3 Corroborated\n(Witness Counter)", "N4 Indep. Prose\n(Epist. vs Legal)"]
    hm = np.array([[float(arms[k]["by_regime"][r]["play_exact_acc"]) for k, _ in present] for r in regimes], dtype=np.float64)
    im = ax_b.imshow(hm, vmin=0.0, vmax=1.0, cmap="cividis", aspect="auto")
    ax_b.set_yticks(range(len(regimes)))
    ax_b.set_yticklabels(reg_short, fontsize=8.2)
    ax_b.set_xticks(xs)
    ax_b.set_xticklabels([lbl for _, lbl in present], fontsize=7.5)
    ax_b.set_title("B. Per-Regime Play Exactness Heatmap (16 Plays per Regime)")
    for ri in range(len(regimes)):
        for ci in range(len(present)):
            v = hm[ri, ci]
            q_ex = int(arms[present[ci][0]]["by_regime"][regimes[ri]]["quad_joint_exact"])
            ax_b.text(ci, ri, f"{v:.2f}\n({q_ex}/4q)", ha="center", va="center", fontsize=6.8, color="#111111" if v > 0.62 else "white")
    cbar = fig.colorbar(im, ax=ax_b, fraction=0.025, pad=0.02)
    cbar.set_label("Play Exact Acc")

    fig.suptitle("CONSTELLATION-05: Lean DPS + Witness Counter + Independent Cross-Arch Rogue (Fresh BLC-21 Quads)", fontsize=12.0, fontweight="bold", y=0.96)
    return _save_both(fig, out_prefix)


def generate_c05_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    cal = json.loads((out_dir / "blc22_calibration_rho_matrix.json").read_text(encoding="utf-8"))
    summ = json.loads((out_dir / "c05_summary.json").read_text(encoding="utf-8"))
    fig_dir = out_dir / "figures"
    return {
        "fig1": plot_blc22_rho_and_fresh_comparison(cal, summ, fig_dir / "fig1_blc22_vs_fresh_rho"),
        "fig2": plot_c05_arms_and_regimes(summ, fig_dir / "fig2_c05_arms_and_regimes"),
    }


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_05"
    print(json.dumps(generate_c05_plots(p), indent=2))
