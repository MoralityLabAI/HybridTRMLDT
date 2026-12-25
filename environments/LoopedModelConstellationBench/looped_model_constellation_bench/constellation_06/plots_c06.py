"""Publication-grade plots for CONSTELLATION-06 (Agg backend, Okabe-Ito palette)."""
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


def plot_c06_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    arms = summary["arm_summaries"]
    order = [
        ("c05_logit_fixed_plus_counter", "C05 Logit\nFixed+Ctr"),
        ("solo_nanbeige_json_raw", "Solo NB\nJSON Raw"),
        ("solo_nanbeige_json_strict_span", "Solo NB\nStrict Span"),
        ("fixed_json_plus_counter_raw", "Fixed+Ctr\nJSON Raw"),
        ("fixed_json_plus_counter_strict", "Fixed+Ctr\nStrict Span"),
        ("fixed_json_plus_counter_ellipsis_diag", "Fixed+Ctr\nEllipsis Diag"),
        ("lean_json_counter_dory_unverified_ctrl", "Dory Rogue\nUnver. (ctrl)"),
        ("lean_json_counter_dory_strict_proof", "Dory Rogue\nStrict Proof"),
        ("lean_json_counter_qwen_unverified_ctrl", "Qwen Rogue\nUnver. (ctrl)"),
        ("lean_json_counter_qwen_strict_proof", "Qwen Rogue\nStrict Proof"),
        ("hybrid_json_strict_else_logit_counter", "Hybrid Strict\n+Logit FB"),
    ]
    present = [(k, lbl) for k, lbl in order if k in arms]
    ub_ref = summary["c05_reference_anchors"]["span_ref_indep_hrm_rogue_ub"]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(13.6, 8.6), gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(hspace=0.58, top=0.90, bottom=0.14)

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
        ax_a.text(i - bw, p_acc[i] + 0.015, f"{p_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.9)
        ax_a.text(i + bw, q_acc[i] + 0.015, f"{q_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.9)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=7.2)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Accuracy / Joint Rate")
    ax_a.set_title("A. Zero-Oracle Autonomous Verbatim Proof-Span Arms vs C05 Incumbent & [UB*] Reference", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=5, fontsize=7.5)

    # Panel B: Per-model extraction quality funnel
    qual = summary["per_model_extraction_quality"]
    mks = [k for k in ("nanbeige_4.2_3b", "dory_1.0_4b", "qwen35_0.8b_q0") if k in qual]
    mk_labels = {"nanbeige_4.2_3b": "Nanbeige 4.2-3B\n(DPS)", "dory_1.0_4b": "Dory 1.0-4B\n(Indep. Rogue A)", "qwen35_0.8b_q0": "Qwen3.5-0.8B Q0\n(Indep. Rogue B)"}
    metrics = [
        ("json_valid_rate", "JSON Valid", OKABE_ITO["blue"]),
        ("raw_status_acc", "Raw Status Acc", OKABE_ITO["purple"]),
        ("strict_verbatim_rate", "Strict Verbatim", OKABE_ITO["sky"]),
        ("strict_evid_checked", "Evid-Checked Exact\n(Strict)", OKABE_ITO["green"]),
        ("ellipsis_evid_checked", "Evid-Checked Exact\n(Ellipsis-OK)", OKABE_ITO["orange"]),
    ]
    mx = np.arange(len(mks))
    mw = 0.16
    for mi, (mkey, mlabel, mcol) in enumerate(metrics):
        vals = []
        for mk in mks:
            q = qual[mk]
            if mkey == "strict_evid_checked":
                vals.append(float(q["strict_evid_checked_correct"]) / float(q["n_plays"]))
            elif mkey == "ellipsis_evid_checked":
                vals.append(float(q["ellipsis_evid_checked_correct"]) / float(q["n_plays"]))
            else:
                vals.append(float(q[mkey]))
        pos = mx + (mi - (len(metrics) - 1) / 2.0) * mw
        ax_b.bar(pos, vals, width=mw * 0.92, color=mcol, label=mlabel, zorder=3)
        for px, v in zip(pos, vals):
            ax_b.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0)

    ax_b.set_xticks(mx)
    ax_b.set_xticklabels([mk_labels[k] for k in mks], fontsize=9.0)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_ylabel("Fraction of 64 Unseen Plays")
    ax_b.set_title("B. Autonomous Proof-Span Extraction Funnel by Architecture (Zero Prompt Tuning)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=5, fontsize=7.6)

    fig.suptitle("CONSTELLATION-06: Autonomous Verbatim Proof-Span Extraction on AMD XDNA2 NPU (0 MiB GPU VRAM)", fontsize=12.0, fontweight="bold", y=0.97)
    return _save_both(fig, out_prefix)


def generate_c06_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c06_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c06_results(summ, out_dir / "figures" / "fig1_c06_proof_span_results")}


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_06"
    print(json.dumps(generate_c06_plots(p), indent=2))
