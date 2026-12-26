"""Publication-grade Okabe-Ito plots for CONSTELLATION-13 (typed witness vs old gate vs ungated Dory)."""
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


def _save_both(fig: Any, out_prefix: Path) -> dict[str, str]:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_p, svg_p = out_prefix.with_suffix(".png"), out_prefix.with_suffix(".svg")
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


def plot_c13_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    strata = summary["strata"]
    order = [
        ("S1_tier0_sanity", "S1 Tier-0\n(16p/4q)"),
        ("S5_n4_stagecraft_control", "S5 N4\n(16p/4q)"),
        ("S2_unfamiliar_freeform_policy", "S2 Freeform\n(24p/6q)"),
        ("S3_semantic_bait_paraphrase", "S3 Sem-Bait\n(24p/6q)"),
        ("S4_multi_hop_implicit_conflict", "S4 Multi-Hop\n(24p/6q)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in strata]
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(19.2, 6.2))
    fig.subplots_adjust(wspace=0.28, top=0.82, bottom=0.24)

    xs = np.arange(len(present))
    bw = 0.21

    # Panel A: Evid-Checked Play Accuracy (Old Gate Mode A vs Old Gate Mode B vs Typed Witness Mode B vs Lazy Hybrid)
    a_vals = [float(strata[k]["arms"]["old_gate_dory_modeA"]["evid_checked_play_acc"]) for k, _ in present]
    b_vals = [float(strata[k]["arms"]["old_gate_on_modeB_union"]["evid_checked_play_acc"]) for k, _ in present]
    c_vals = [float(strata[k]["arms"]["typed_witness_dory_modeB"]["evid_checked_play_acc"]) for k, _ in present]
    d_vals = [float(strata[k]["arms"]["typed_witness_lazy_hybrid_all_open"]["evid_checked_play_acc"]) for k, _ in present]

    ax_a.bar(xs - 1.5 * bw, a_vals, width=bw * 0.9, color=OKABE_ITO["gray"], label="Old Gate (C12 Mode A)", zorder=3)
    ax_a.bar(xs - 0.5 * bw, b_vals, width=bw * 0.9, color=OKABE_ITO["orange"], label="Old Gate (Mode B Union)", zorder=3)
    ax_a.bar(xs + 0.5 * bw, c_vals, width=bw * 0.9, color=OKABE_ITO["blue"], label="Typed Witness (Dory Solo)", zorder=3)
    ax_a.bar(xs + 1.5 * bw, d_vals, width=bw * 0.9, color=OKABE_ITO["green"], label="Typed Witness + Lazy NB", zorder=3)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=7.8)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Evid-Checked Play Accuracy")
    ax_a.set_title("A. Gate Recovery & Specialist Lift", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6)

    # Panel B: False Vetoes on S2-S5 (Old Gate Mode B vs Typed Witness Mode B)
    non_t0 = [(k, lbl) for k, lbl in present if k != "S1_tier0_sanity"]
    nx = np.arange(len(non_t0))
    fv_old = [int(strata[k]["arms"]["old_gate_on_modeB_union"]["false_vetoes"]) for k, _ in non_t0]
    fv_new = [int(strata[k]["arms"]["typed_witness_dory_modeB"]["false_vetoes"]) for k, _ in non_t0]
    sw_new = [int(strata[k]["arms"]["typed_witness_dory_modeB"]["silent_wrongs"]) for k, _ in non_t0]
    bw2 = 0.25
    ax_b.bar(nx - bw2, fv_old, width=bw2 * 0.9, color=OKABE_ITO["vermilion"], label="False Vetoes (Old Gate)", zorder=3)
    ax_b.bar(nx, fv_new, width=bw2 * 0.9, color=OKABE_ITO["sky"], label="False Vetoes (Typed Witness)", zorder=3)
    ax_b.bar(nx + bw2, sw_new, width=bw2 * 0.9, color=OKABE_ITO["purple"], label="Silent Wrongs (Typed Witness)", zorder=3)
    for i in nx:
        ax_b.text(i - bw2, fv_old[i] + 0.4, str(fv_old[i]), ha="center", va="bottom", fontsize=7.2)
        ax_b.text(i, fv_new[i] + 0.4, str(fv_new[i]), ha="center", va="bottom", fontsize=7.2)
        ax_b.text(i + bw2, sw_new[i] + 0.4, str(sw_new[i]), ha="center", va="bottom", fontsize=7.2)
    ax_b.set_xticks(nx)
    ax_b.set_xticklabels([lbl for _, lbl in non_t0], fontsize=7.8)
    ax_b.set_ylabel("Play Count")
    ax_b.set_title("B. False Vetoes vs Silent Wrongs (Same Mode B Outputs)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=7.8)

    # Panel C: Total Charged Latency (s) across S2-S4
    hard = [(k, lbl) for k, lbl in present if k in ("S2_unfamiliar_freeform_policy", "S3_semantic_bait_paraphrase", "S4_multi_hop_implicit_conflict")]
    hx = np.arange(len(hard))
    l_dory = [float(strata[k]["arms"]["typed_witness_dory_modeB"]["total_charged_latency_s"]) for k, _ in hard]
    l_sel = [float(strata[k]["arms"]["typed_witness_selective_multihop_bait"]["total_charged_latency_s"]) for k, _ in hard]
    l_hyb = [float(strata[k]["arms"]["typed_witness_lazy_hybrid_all_open"]["total_charged_latency_s"]) for k, _ in hard]
    l_ao = [float(strata[k]["arms"]["always_on_triad_majority_exact"]["total_charged_latency_s"]) for k, _ in hard]
    bw3 = 0.20
    ax_c.bar(hx - 1.5 * bw3, l_dory, width=bw3 * 0.9, color=OKABE_ITO["blue"], label="Dory Solo (Typed)", zorder=3)
    ax_c.bar(hx - 0.5 * bw3, l_sel, width=bw3 * 0.9, color=OKABE_ITO["sky"], label="Selective Routed", zorder=3)
    ax_c.bar(hx + 0.5 * bw3, l_hyb, width=bw3 * 0.9, color=OKABE_ITO["green"], label="Lazy Hybrid All-Open", zorder=3)
    ax_c.bar(hx + 1.5 * bw3, l_ao, width=bw3 * 0.9, color=OKABE_ITO["gray"], label="Always-On Triad", zorder=3)
    ax_c.set_xticks(hx)
    ax_c.set_xticklabels([lbl for _, lbl in hard], fontsize=8.0)
    ax_c.set_ylabel("Total Charged Latency (s)")
    ax_c.set_title("C. Total Charged Latency by Routing Policy", pad=10)
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=7.6)

    fig.suptitle(
        "CONSTELLATION-13: Typed Obligation/Authority Witness vs Old Gate vs Ungated Dory (AMD XDNA2 NPU, 0 MiB GPU)",
        fontsize=11.4,
        fontweight="bold",
        y=0.95,
    )
    return _save_both(fig, out_prefix)


def generate_c13_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c13_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c13_results(summ, out_dir / "figures" / "fig1_c13_typed_witness_vs_old_gate")}


if __name__ == "__main__":
    print(json.dumps(generate_c13_plots(Path(__file__).resolve().parents[2] / "fixtures" / "constellation_13"), indent=2))
