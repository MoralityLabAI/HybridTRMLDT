"""Publication-grade plots for CONSTELLATION-10 (Agg backend, Okabe-Ito palette)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = {"blue": "#0072B2", "sky": "#56B4E9", "green": "#009E73", "orange": "#E69F00", "vermilion": "#D55E00", "purple": "#CC79A7", "gray": "#6E6E6E"}


def plot_c10_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    arms = summary["arm_summaries"]
    keys = [k for k in arms]
    n_plays = int(arms[keys[0]]["n_plays"])
    n_quads = int(arms[keys[0]]["n_quads"])
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(15.0, 9.8), gridspec_kw={"height_ratios": [1.08, 0.95]})
    fig.subplots_adjust(hspace=0.70, top=0.90, bottom=0.14)

    xs = np.arange(len(keys))
    bw = 0.27
    p_acc = [float(arms[k]["play_exact_acc"]) for k in keys]
    q_ev = [float(arms[k]["quad_evid_joint_rate"]) for k in keys]
    r_w = [float(arms[k]["R_worst"]) for k in keys]
    ax_a.bar(xs - bw, p_acc, width=bw * 0.92, color=OKABE_ITO["blue"], label=f"Play Exact Acc ({n_plays})", zorder=3)
    ax_a.bar(xs, q_ev, width=bw * 0.92, color=OKABE_ITO["green"], label=f"Strict Root Evid-Joint ({n_quads})", zorder=3)
    ax_a.bar(xs + bw, r_w, width=bw * 0.92, color=OKABE_ITO["orange"], label="Worst-Domain R_worst", zorder=3)
    for i in xs:
        ax_a.text(i - bw, p_acc[i] + 0.015, f"{p_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.8)
    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=6.1)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Accuracy / Joint / Worst-Domain")
    ax_a.set_title("A. Multi-Domain Tournament: Stagecraft U1 + Annotation Provenance + Doc Amendments + Semantic Bait", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, fontsize=8.0)

    # Panel B: Per-domain breakdown for key arms
    show = [k for k in ("cb24_bm25_plus_rule_only", "cb24_bm25_plus_dory_fallback", "fixed_dory_ctd_plus_tier0", "always_on_triad_proof_quality", "selective_hybrid_triad_relevance_gated", "selective_hybrid_triad_disagree_arch3") if k in arms]
    doms = ("stagecraft_u1_unfamiliar", "annotation_provenance", "doc_retrieval_amendments", "semantic_bait_paraphrase")
    dcols = (OKABE_ITO["blue"], OKABE_ITO["purple"], OKABE_ITO["green"], OKABE_ITO["vermilion"])
    dlbls = ("Stagecraft U1", "Annotation Prov.", "Doc Amendments", "Semantic Bait")
    dx = np.arange(len(show))
    dw = 0.20
    for di, (dm, col, lbl) in enumerate(zip(doms, dcols, dlbls)):
        if dm not in arms[show[0]]["by_domain"]:
            continue
        vals = [float(arms[k]["by_domain"][dm]["acc"]) for k in show]
        pos = dx + (di - 1.5) * dw
        ax_b.bar(pos, vals, width=dw * 0.92, color=col, label=lbl, zorder=3)
        for px, v in zip(pos, vals):
            ax_b.text(px, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax_b.set_xticks(dx)
    ax_b.set_xticklabels([k.replace("_", "\n") for k in show], fontsize=7.0)
    ax_b.set_ylim(0.0, 1.15)
    ax_b.set_ylabel("Domain Play Exact Accuracy")
    ax_b.set_title("B. Per-Domain Robustness Across Retrieval-First, Single-Model & Hybrid Triads", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=4, fontsize=8.0)

    fig.suptitle("CONSTELLATION-10: Multi-Domain Mechanism-Design & Hybrid Triad Stress Suite (AMD XDNA2 NPU, 0 MiB GPU)", fontsize=11.8, fontweight="bold", y=0.97)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png_p, svg_p = out_prefix.with_suffix(".png"), out_prefix.with_suffix(".svg")
    fig.savefig(png_p, dpi=160, bbox_inches="tight")
    fig.savefig(svg_p, bbox_inches="tight")
    plt.close(fig)
    return {"png": str(png_p), "svg": str(svg_p)}


def generate_c10_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c10_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c10_results(summ, out_dir / "figures" / "fig1_c10_multidomain_mechanisms")}


if __name__ == "__main__":
    print(json.dumps(generate_c10_plots(Path(__file__).resolve().parents[2] / "fixtures" / "constellation_10"), indent=2))
