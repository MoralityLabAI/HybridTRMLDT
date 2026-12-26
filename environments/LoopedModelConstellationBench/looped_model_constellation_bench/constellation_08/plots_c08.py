"""Publication-grade plots for CONSTELLATION-08 (Agg backend, Okabe-Ito palette)."""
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
    png_p = out_prefix.with_suffix(".png")
    svg_p = out_prefix.with_suffix(".svg")
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


def plot_c08_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    arms = summary["arm_summaries"]
    order = [
        ("c05_logit_fixed_plus_counter", "C05 Logit"),
        ("c06_string_fixed_plus_counter_raw", "C06 Str\nRaw"),
        ("c06_string_fixed_plus_counter_strict", "C06 Str\nStrict"),
        ("c07_sid_fixed_plus_counter_strict", "C07 SID\nStrict"),
        ("solo_nanbeige_ctd_raw", "Solo NB\nCTD Raw"),
        ("fixed_ctd_plus_counter_raw", "Fixed+Ctr\nCTD Raw"),
        ("fixed_ctd_plus_counter_strict", "Fixed+Ctr\nCTD Strict"),
        ("lean_ctd_counter_dory_strict_proof", "Dory R.\nCTD"),
        ("lean_ctd_counter_qwen_strict_proof", "Qwen R.\nCTD"),
        ("lean_ctd_counter_3arch_majority_strict", "3-Arch\nMaj."),
        ("twostage_dory_spans_to_nanbeige_t05", "Dory->NB\nt=0.5"),
        ("twostage_dory_spans_to_nanbeige_blc22", "Dory->NB\nBLC22"),
        ("twostage_nb_spans_to_nanbeige_t05", "NB->NB\nt=0.5"),
        ("twostage_nb_spans_to_hrm_blc22", "NB->HRM\nBLC22"),
        ("twostage_dory_spans_to_hrm_blc22", "Dory->HRM\nBLC22"),
        ("twostage_dory_nb_hrm_consensus_or_abstain", "Dory:NB&\nHRM Cons."),
        ("twostage_dory_hrm_if_nb_ctd_disagrees", "Routed:\nCTD+HRM"),
    ]
    present = [(k, lbl) for k, lbl in order if k in arms]
    ub_ref = summary["c05_reference_anchors"]["span_ref_indep_hrm_rogue_ub"]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(16.2, 9.2), gridspec_kw={"height_ratios": [1.1, 0.95]})
    fig.subplots_adjust(hspace=0.64, top=0.90, bottom=0.14)

    xs = np.arange(len(present))
    bw = 0.27
    p_acc = [float(arms[k]["play_exact_acc"]) for k, _ in present]
    ev_acc = [float(arms[k]["evid_checked_play_acc"]) for k, _ in present]
    q_acc = [float(arms[k]["quad_joint_rate"]) for k, _ in present]

    ax_a.bar(xs - bw, p_acc, width=bw * 0.92, color=OKABE_ITO["blue"], label="Play Exact Acc (64)", zorder=3)
    ax_a.bar(xs, ev_acc, width=bw * 0.92, color=OKABE_ITO["sky"], label="Evidence-Checked Play Acc (64)", zorder=3)
    ax_a.bar(xs + bw, q_acc, width=bw * 0.92, color=OKABE_ITO["green"], label="Strict Quad Joint (16)", zorder=3)
    ax_a.axhline(float(ub_ref["play_exact_acc"]), color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.1, label=f"C05 [UB*] Play ({ub_ref['play_exact_acc']:.2f})")
    ax_a.axhline(float(ub_ref["quad_joint_rate"]), color=OKABE_ITO["orange"], linestyle=":", linewidth=1.2, label=f"C05 [UB*] Quad ({ub_ref['quad_joint_rate']:.2f})")
    for i in xs:
        ax_a.text(i - bw, p_acc[i] + 0.015, f"{p_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.3)
        ax_a.text(i + bw, q_acc[i] + 0.015, f"{q_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.3)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=6.6)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Accuracy / Joint Rate")
    ax_a.set_title("A. Cite-Then-Decide & Two-Stage Span-Locator -> Logit Verdict Arms vs C05/C06/C07 & [UB*]", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, fontsize=7.6)

    # Panel B: C07 vs C08 Stage-1 quality + de-anchoring comparison
    q8 = summary["per_model_stage1_quality"]
    q7 = summary["c07_reference_anchors"]["per_model_extraction_quality"]
    mks = [k for k in ("nanbeige_4.2_3b", "dory_1.0_4b", "qwen35_0.8b_q0") if k in q8]
    mk_labels = {
        "nanbeige_4.2_3b": "Nanbeige 4.2-3B\n(DPS)",
        "dory_1.0_4b": "Dory 1.0-4B\n(Indep. Rogue A)",
        "qwen35_0.8b_q0": "Qwen3.5-0.8B Q0\n(Indep. Rogue B)",
    }
    bars = [
        ("c07_evid", "C07 Evid-Checked\nExact", OKABE_ITO["gray"]),
        ("c08_key", "C08 Cite-First\nKey Order", OKABE_ITO["blue"]),
        ("c08_ids", "C08 All IDs\nValid", OKABE_ITO["sky"]),
        ("c08_raw", "C08 Raw Status\nAcc", OKABE_ITO["purple"]),
        ("c08_evid", "C08 Evid-Checked\nExact", OKABE_ITO["green"]),
        ("c08_ph", "C08 Post-Hoc\nAnchor Hit", OKABE_ITO["orange"]),
    ]
    mx = np.arange(len(mks))
    mw = 0.135
    for bi, (bkey, blabel, bcol) in enumerate(bars):
        vals = []
        for mk in mks:
            d8, d7 = q8[mk], q7[mk]
            n = float(d8["n_plays"])
            if bkey == "c07_evid":
                vals.append(float(d7["strict_evid_checked_correct"]) / float(d7["n_plays"]))
            elif bkey == "c08_key":
                vals.append(float(d8["cite_first_key_order_rate"]))
            elif bkey == "c08_ids":
                vals.append(float(d8["all_ids_valid_rate"]))
            elif bkey == "c08_raw":
                vals.append(float(d8["raw_status_acc"]))
            elif bkey == "c08_evid":
                vals.append(float(d8["strict_evid_checked_correct"]) / n)
            else:
                vals.append(float(d8["post_hoc_anchor_hit_count"]) / n)
        pos = mx + (bi - (len(bars) - 1) / 2.0) * mw
        ax_b.bar(pos, vals, width=mw * 0.92, color=bcol, label=blabel, zorder=3)
        for px, v in zip(pos, vals):
            ax_b.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)

    ax_b.set_xticks(mx)
    ax_b.set_xticklabels([mk_labels[k] for k in mks], fontsize=9.0)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_ylabel("Fraction of 64 Unseen Plays")
    ax_b.set_title("B. C07 (Decide-First, Anchored) vs C08 (Cite-First, De-Anchored, Balanced) Stage-1 Funnel", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=6, fontsize=7.2)

    fig.suptitle(
        "CONSTELLATION-08: De-Anchored Cite-Then-Decide & Two-Stage Calibrated Verdict on AMD XDNA2 NPU (0 MiB GPU VRAM)",
        fontsize=12.0, fontweight="bold", y=0.97,
    )
    return _save_both(fig, out_prefix)


def generate_c08_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c08_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c08_results(summ, out_dir / "figures" / "fig1_c08_cite_then_decide_and_twostage")}


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_08"
    print(json.dumps(generate_c08_plots(p), indent=2))
