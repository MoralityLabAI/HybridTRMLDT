"""Publication-grade plots for CONSTELLATION-07 (Agg backend, Okabe-Ito palette)."""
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


def plot_c07_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    arms = summary["arm_summaries"]
    order = [
        ("c05_logit_fixed_plus_counter", "C05 Logit\nFixed+Ctr"),
        ("c06_string_fixed_plus_counter_raw", "C06 String\nRaw"),
        ("c06_string_fixed_plus_counter_strict", "C06 String\nStrict"),
        ("solo_nanbeige_sid_raw", "Solo NB\nSID Raw"),
        ("solo_nanbeige_sid_strict", "Solo NB\nSID Strict"),
        ("fixed_sid_plus_counter_raw", "Fixed+Ctr\nSID Raw"),
        ("fixed_sid_plus_counter_strict", "Fixed+Ctr\nSID Strict"),
        ("fixed_sid_plus_counter_no_dump_guard", "Fixed+Ctr\nNo-Dump"),
        ("lean_sid_counter_dory_unverified_ctrl", "Dory Rogue\nUnver."),
        ("lean_sid_counter_dory_strict_proof", "Dory Rogue\nStrict"),
        ("lean_sid_counter_qwen_unverified_ctrl", "Qwen Rogue\nUnver."),
        ("lean_sid_counter_qwen_strict_proof", "Qwen Rogue\nStrict"),
        ("lean_sid_counter_3arch_majority_strict", "3-Arch\nMajority"),
        ("hybrid_sid_strict_else_logit_counter", "Hybrid SID\n+Logit FB"),
    ]
    present = [(k, lbl) for k, lbl in order if k in arms]
    ub_ref = summary["c05_reference_anchors"]["span_ref_indep_hrm_rogue_ub"]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(15.0, 9.0), gridspec_kw={"height_ratios": [1.08, 1.0]})
    fig.subplots_adjust(hspace=0.62, top=0.90, bottom=0.14)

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
        ax_a.text(i - bw, p_acc[i] + 0.015, f"{p_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.6)
        ax_a.text(i + bw, q_acc[i] + 0.015, f"{q_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.6)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=6.9)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Accuracy / Joint Rate")
    ax_a.set_title("A. Zero-Oracle Span-ID Arms vs C05 Logit, C06 Free-Form String & [UB*] Reference", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=5, fontsize=7.5)

    # Panel B: C06 String vs C07 Span-ID per-model extraction funnel
    qual7 = summary["per_model_extraction_quality"]
    qual6 = summary["c06_reference_anchors"]["per_model_extraction_quality"]
    mks = [k for k in ("nanbeige_4.2_3b", "dory_1.0_4b", "qwen35_0.8b_q0") if k in qual7]
    mk_labels = {
        "nanbeige_4.2_3b": "Nanbeige 4.2-3B\n(DPS)",
        "dory_1.0_4b": "Dory 1.0-4B\n(Indep. Rogue A)",
        "qwen35_0.8b_q0": "Qwen3.5-0.8B Q0\n(Indep. Rogue B)",
    }
    bars = [
        ("c06_evid", "C06 String:\nEvid-Checked Exact", OKABE_ITO["gray"]),
        ("c07_json", "C07 SID:\nJSON Valid", OKABE_ITO["blue"]),
        ("c07_ids", "C07 SID:\nAll IDs Valid", OKABE_ITO["sky"]),
        ("c07_raw", "C07 SID:\nRaw Status Acc", OKABE_ITO["purple"]),
        ("c07_evid", "C07 SID:\nEvid-Checked Exact", OKABE_ITO["green"]),
        ("c07_ph_hit", "C07 SID (Post-Hoc):\nAnchor Hit Rate", OKABE_ITO["orange"]),
    ]
    mx = np.arange(len(mks))
    mw = 0.135
    for bi, (bkey, blabel, bcol) in enumerate(bars):
        vals = []
        for mk in mks:
            q7 = qual7[mk]
            q6 = qual6[mk]
            n = float(q7["n_plays"])
            if bkey == "c06_evid":
                vals.append(float(q6["strict_evid_checked_correct"]) / float(q6["n_plays"]))
            elif bkey == "c07_json":
                vals.append(float(q7["json_valid_rate"]))
            elif bkey == "c07_ids":
                vals.append(float(q7["all_ids_valid_rate"]))
            elif bkey == "c07_raw":
                vals.append(float(q7["raw_status_acc"]))
            elif bkey == "c07_evid":
                vals.append(float(q7["strict_evid_checked_correct"]) / n)
            else:
                vals.append(float(q7["post_hoc_anchor_hit_count"]) / n)
        pos = mx + (bi - (len(bars) - 1) / 2.0) * mw
        ax_b.bar(pos, vals, width=mw * 0.92, color=bcol, label=blabel, zorder=3)
        for px, v in zip(pos, vals):
            ax_b.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6)

    ax_b.set_xticks(mx)
    ax_b.set_xticklabels([mk_labels[k] for k in mks], fontsize=9.0)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_ylabel("Fraction of 64 Unseen Plays")
    ax_b.set_title("B. C06 Free-Form String vs C07 Closed-Vocabulary Span-ID Funnel by Architecture", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=6, fontsize=7.2)

    fig.suptitle(
        "CONSTELLATION-07: Closed-Vocabulary Span-ID Citations on AMD XDNA2 NPU (0 MiB GPU VRAM)",
        fontsize=12.0, fontweight="bold", y=0.97,
    )
    return _save_both(fig, out_prefix)


def generate_c07_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c07_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c07_results(summ, out_dir / "figures" / "fig1_c07_span_id_results")}


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_07"
    print(json.dumps(generate_c07_plots(p), indent=2))
