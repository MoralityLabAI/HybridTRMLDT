"""Publication-grade plots for CONSTELLATION-11 (Agg backend, Okabe-Ito palette)."""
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
}

ARM_ORDER = [
    ("tier0_m7_only", "Tier-0\nM7 Only"),
    ("m7_nb42_logit_legacy", "M7 +\nNB Logit"),
    ("m7_nb42_k4_only", "M7 +\nNB k=4"),
    ("m7_dory_only_no_nb", "M7 +\nDory CTD"),
    ("optimal_hybrid_m7_dory_sel_nb", "Optimal Hybrid\nM7+Dory->NB"),
    ("m7_ungrounded_veto_ablation", "Ungrounded\nVeto (Abl)"),
]


def _save_both(fig: Any, out_prefix: Path) -> dict[str, str]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_p = out_prefix.with_suffix(".png")
    svg_p = out_prefix.with_suffix(".svg")
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


def _plot_stratum_panel(ax: Any, stratum: Mapping[str, Any], title: str) -> None:
    arms = stratum["arm_summaries"]
    present = [(k, lbl) for k, lbl in ARM_ORDER if k in arms]
    xs = np.arange(len(present))
    bw = 0.25

    play_acc = [float(arms[k]["play_exact_acc"]) for k, _ in present]
    evid_acc = [float(arms[k]["evid_checked_play_acc"]) for k, _ in present]
    q_rates = [float(arms[k]["quad_evid_joint_rate"]) for k, _ in present]
    q_lo = [max(0.0, float(arms[k]["quad_evid_joint_rate"]) - float(arms[k]["quad_joint_wilson95"]["lb95"])) for k, _ in present]
    q_hi = [max(0.0, float(arms[k]["quad_joint_wilson95"]["ub95"]) - float(arms[k]["quad_evid_joint_rate"])) for k, _ in present]

    ax.bar(xs - bw, play_acc, width=bw * 0.90, color=OKABE_ITO["sky"], label="Play Exact Acc", zorder=3)
    ax.bar(xs, evid_acc, width=bw * 0.90, color=OKABE_ITO["blue"], label="Evid-Checked Play Acc", zorder=3)
    ax.bar(
        xs + bw,
        q_rates,
        width=bw * 0.90,
        color=OKABE_ITO["green"],
        yerr=[q_lo, q_hi],
        capsize=3.0,
        error_kw={"elinewidth": 1.0, "ecolor": "#222222", "zorder": 4},
        label="Strict Quad Evid-Joint (Wilson 95% CI)",
        zorder=3,
    )
    ax.axhline(0.70, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.2, label="Wilson 95% LB Floor (0.70)", zorder=2)

    for i, (k, _) in enumerate(present):
        n_g = sum(1 for v in arms[k]["hard_gates"]["gates"].values() if v == "PASS")
        tag = f"{n_g}/5"
        color = OKABE_ITO["green"] if n_g == 5 else OKABE_ITO["vermilion"]
        y_top = min(1.09, max(play_acc[i], float(arms[k]["quad_joint_wilson95"]["ub95"])) + 0.03)
        ax.text(i, y_top, tag, ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color)

    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in present], fontsize=8.5)
    ax.set_ylim(0.0, 1.22)
    ax.set_ylabel("Rate / Accuracy")
    ax.set_title(title, pad=10)
    ax.grid(axis="y", linestyle=":", alpha=0.5)


def plot_c11_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.4, 6.2), sharey=True)
    fig.subplots_adjust(wspace=0.10, top=0.84, bottom=0.22)

    _plot_stratum_panel(
        ax_a,
        summary["strata"]["N1_N4_prospective_24q"],
        "A. Prospective Disjoint N1-N4 (24 quads / 96 plays)",
    )
    _plot_stratum_panel(
        ax_b,
        summary["strata"]["A1_contested_abstain_12q"],
        "B. Unpooled Contested Authority A1 (12 quads / 48 plays)",
    )

    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=4, fontsize=8.8)
    fig.suptitle(
        "CONSTELLATION-11: Prospective 5/5 Non-Compensatory Gate Certification on AMD XDNA2 NPU (0 MiB GPU VRAM; Labels = Gates Passed)",
        fontsize=11.6,
        fontweight="bold",
        y=0.95,
    )
    return _save_both(fig, out_prefix)


def generate_c11_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c11_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c11_results(summ, out_dir / "figures" / "fig1_c11_prospective_certification")}


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_11"
    print(json.dumps(generate_c11_plots(p), indent=2))
