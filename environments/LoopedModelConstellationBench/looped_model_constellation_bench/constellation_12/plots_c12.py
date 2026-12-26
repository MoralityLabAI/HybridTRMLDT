"""Publication-grade Okabe-Ito plots for CONSTELLATION-12 (tier funnel & specialist economics)."""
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


def plot_c12_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    strata = summary["strata"]
    order = [
        ("S1_tier0_sanity", "S1 Tier-0\nSanity (48)"),
        ("S5_n4_stagecraft_control", "S5 N4\nControl (16)"),
        ("S2_unfamiliar_freeform_policy", "S2 Freeform\n4-Dom (32)"),
        ("S3_semantic_bait_paraphrase", "S3 Sem-Bait\n7-Span (32)"),
        ("S4_multi_hop_implicit_conflict", "S4 Multi-Hop\nImplicit (24)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in strata]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.6, 6.2))
    fig.subplots_adjust(wspace=0.26, top=0.83, bottom=0.23)

    # Panel A: Dory Solo vs Gate-Only Fallback vs Proposed Optimal Hybrid per unpooled stratum
    xs = np.arange(len(present))
    bw = 0.25
    d_vals = [float(strata[k]["arms"]["dory_solo_proof_gated"]["evid_checked_play_acc"]) for k, _ in present]
    g_vals = [float(strata[k]["arms"]["dory_plus_nb42_reject_only"]["evid_checked_play_acc"]) for k, _ in present]
    o_vals = [float(strata[k]["arms"]["optimal_hybrid_arch"]["evid_checked_play_acc"]) for k, _ in present]

    ax_a.bar(xs - bw, d_vals, width=bw * 0.90, color=OKABE_ITO["sky"], label="Tier-1 Dory Solo (Proof-Gated)", zorder=3)
    ax_a.bar(xs, g_vals, width=bw * 0.90, color=OKABE_ITO["orange"], label="Dory + NB4.2 (Gate-Reject Only)", zorder=3)
    ax_a.bar(xs + bw, o_vals, width=bw * 0.90, color=OKABE_ITO["green"], label="Proposed Optimal Hybrid (Lazy 5-Tier)", zorder=3)
    for i in xs:
        ax_a.text(i - bw, d_vals[i] + 0.018, f"{d_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.6)
        ax_a.text(i + bw, o_vals[i] + 0.018, f"{o_vals[i]:.2f}", ha="center", va="bottom", fontsize=6.6)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=8.0)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Evid-Checked Play Accuracy")
    ax_a.set_title("A. Unpooled Per-Stratum Evid-Checked Accuracy", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=8.0)

    # Panel B: Specialist Marginal Economics — P(rescue | Dory wrong) vs P(harm | Dory right) on hard S2-S4
    hard_keys = [(k, lbl) for k, lbl in present if k in ("S2_unfamiliar_freeform_policy", "S3_semantic_bait_paraphrase", "S4_multi_hop_implicit_conflict")]
    hx = np.arange(len(hard_keys))
    hb = 0.25
    resc = [float(strata[k]["specialist_economics"]["nb42_rescue_given_dory_wrong"]["wilson95"]["rate"]) for k, _ in hard_keys]
    harm = [float(strata[k]["specialist_economics"]["nb42_harm_given_dory_right"]["wilson95"]["rate"]) for k, _ in hard_keys]
    dis_ok = [float(strata[k]["specialist_economics"]["nb43_p_maj3_right_on_disagree"]["rate"]) for k, _ in hard_keys]
    ax_b.bar(hx - hb, resc, width=hb * 0.90, color=OKABE_ITO["blue"], label="NB4.2 Rescue | Dory Wrong", zorder=3)
    ax_b.bar(hx, harm, width=hb * 0.90, color=OKABE_ITO["vermilion"], label="NB4.2 Harm | Dory Right", zorder=3)
    ax_b.bar(hx + hb, dis_ok, width=hb * 0.90, color=OKABE_ITO["purple"], label="NB4.3 Maj3 Acc | Dory!=NB4.2", zorder=3)
    for i in hx:
        ax_b.text(i - hb, resc[i] + 0.018, f"{resc[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax_b.text(i, harm[i] + 0.018, f"{harm[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax_b.text(i + hb, dis_ok[i] + 0.018, f"{dis_ok[i]:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax_b.set_xticks(hx)
    ax_b.set_xticklabels([lbl for _, lbl in hard_keys], fontsize=8.4)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_ylabel("Conditional Probability")
    ax_b.set_title("B. Where Specialists Earn Compute (Hard Unfamiliar Strata)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=1, fontsize=8.0)

    fig.suptitle(
        "CONSTELLATION-12: Executable Pruned Optimal Hybrid Architecture & Specialist Marginal Economics (AMD XDNA2 NPU, 0 MiB GPU)",
        fontsize=11.4,
        fontweight="bold",
        y=0.95,
    )
    return _save_both(fig, out_prefix)


def generate_c12_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c12_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c12_results(summ, out_dir / "figures" / "fig1_c12_optimal_arch_economics")}


if __name__ == "__main__":
    print(json.dumps(generate_c12_plots(Path(__file__).resolve().parents[2] / "fixtures" / "constellation_12"), indent=2))
