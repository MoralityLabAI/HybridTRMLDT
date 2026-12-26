"""Publication-grade plots for CONSTELLATION-09 (Agg backend, Okabe-Ito palette)."""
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


def plot_c09_results(summary: Mapping[str, Any], out_prefix: Path) -> dict[str, str]:
    main = summary["strata"]["N1_N4_prospective_24q"]
    arms = main["arm_summaries"]
    order = [
        ("tier0_code_only", "Tier-0\nCode Only"),
        ("legacy_c05_nb_logit_plus_n3", "Legacy C05\nLogit+N3"),
        ("solo_dory_ctd_no_counter", "Solo Dory\n(no T0)"),
        ("solo_nanbeige_ctd_no_counter", "Solo NB\n(no T0)"),
        ("fixed_dory_ctd_plus_tier0", "Dory CTD\n+Tier-0"),
        ("fixed_nanbeige_ctd_plus_tier0_k3", "NB k=3\n+Tier-0"),
        ("fixed_nanbeige_ctd_plus_tier0_k4", "NB k=4\n+Tier-0"),
        ("fixed_arch3_ctd_plus_tier0", "Arch3\n+Tier-0"),
        ("always_on_triad_majority", "Always-On\nMaj."),
        ("always_on_triad_proof_quality", "Always-On\nProofQ"),
        ("selective_hybrid_dory_escalate_nb", "Sel. Dory\n->NB"),
        ("selective_hybrid_triad_relevance_gated", "Sel. Triad\n(Rel-Gate)"),
        ("selective_hybrid_triad_disagree_arch3", "Sel. Triad\n(Disagree)"),
        ("ablation_ungrounded_role_veto_triad", "Ungrounded\nVeto (Abl)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in arms]

    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(15.4, 9.4), gridspec_kw={"height_ratios": [1.15, 0.9]})
    fig.subplots_adjust(hspace=0.62, top=0.90, bottom=0.14)

    xs = np.arange(len(present))
    bw = 0.27
    p_acc = [float(arms[k]["play_exact_acc"]) for k, _ in present]
    q_ev = [float(arms[k]["quad_evid_joint_rate"]) for k, _ in present]
    r_w = [float(arms[k]["R_worst"]) for k, _ in present]

    ax_a.bar(xs - bw, p_acc, width=bw * 0.92, color=OKABE_ITO["blue"], label="Play Exact Acc (96)", zorder=3)
    ax_a.bar(xs, q_ev, width=bw * 0.92, color=OKABE_ITO["green"], label="Strict Quad Evid-Joint (24)", zorder=3)
    ax_a.bar(xs + bw, r_w, width=bw * 0.92, color=OKABE_ITO["orange"], label="Worst-Slice R_worst", zorder=3)
    ax_a.axhline(0.70, color=OKABE_ITO["vermilion"], linestyle="--", linewidth=1.1, label="Wilson LB Target (0.70)")
    for i in xs:
        ax_a.text(i - bw, p_acc[i] + 0.015, f"{p_acc[i]:.2f}", ha="center", va="bottom", fontsize=5.5)
        ax_a.text(i, q_ev[i] + 0.015, f"{q_ev[i]:.2f}", ha="center", va="bottom", fontsize=5.5)

    ax_a.set_xticks(xs)
    ax_a.set_xticklabels([lbl for _, lbl in present], fontsize=6.9)
    ax_a.set_ylim(0.0, 1.15)
    ax_a.set_ylabel("Accuracy / Joint / Worst-Slice")
    ax_a.set_title("A. Prospective 24-Quad (96-Play) Hybrid Triad Tournament — Unseen Disjoint Worlds", pad=10)
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=7.8)

    # Panel B: Exact 4-player Shapley attribution on U_play & Q_quad_evid_joint
    sh_u = main["shapley_evid_play_U"]
    sh_q = main["shapley_quad_evid_joint_Q"]
    pls = list(sh_u["players"])
    px = np.arange(len(pls))
    pw = 0.34
    vu = [float(sh_u["shapley"][p]) for p in pls]
    vq = [float(sh_q["shapley"][p]) for p in pls]
    ax_b.bar(px - pw / 2, vu, width=pw * 0.92, color=OKABE_ITO["sky"], label="Shapley phi(U_evid_play)", zorder=3)
    ax_b.bar(px + pw / 2, vq, width=pw * 0.92, color=OKABE_ITO["purple"], label="Shapley phi(Q_quad_evid_joint)", zorder=3)
    for i in px:
        ax_b.text(i - pw / 2, vu[i] + (0.01 if vu[i] >= 0 else -0.04), f"{vu[i]:.3f}", ha="center", va="bottom", fontsize=8.0)
        ax_b.text(i + pw / 2, vq[i] + (0.01 if vq[i] >= 0 else -0.04), f"{vq[i]:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax_b.axhline(0.0, color="#333333", linewidth=0.8)
    ax_b.set_xticks(px)
    m3_name = next((k.split("__vs__")[1] for k in main["pairwise_error_rho"] if k.startswith("nanbeige_4.2_3b__vs__")), "Arch3")
    ax_b.set_xticklabels(["Tier-0 Code\n(Witness+Deadlock)", "Tier-1 DPS\n(Dory 1.0-4B)", "Tier-2 Rogue\n(Nanbeige 4.2-3B)", f"Tier-3 Adj.\n({m3_name})"], fontsize=8.8)
    ax_b.set_ylabel("Exact Shapley Attribution")
    ax_b.set_title("B. Exact 4-Player Shapley Marginal Contributions (Grand Coalition Proof-Quality Triad)", pad=10)
    ax_b.grid(axis="y", linestyle=":", alpha=0.5)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.2)

    fig.suptitle(
        "CONSTELLATION-09: Multi-Benchmark Certified Optimal Hybrid Triad Tournament on AMD XDNA2 NPU (0 MiB GPU VRAM)",
        fontsize=12.0, fontweight="bold", y=0.97,
    )
    return _save_both(fig, out_prefix)


def generate_c09_plots(out_dir: Path) -> dict[str, dict[str, str]]:
    summ = json.loads((out_dir / "c09_summary.json").read_text(encoding="utf-8"))
    return {"fig1": plot_c09_results(summ, out_dir / "figures" / "fig1_c09_hybrid_triads_and_shapley")}


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[2] / "fixtures" / "constellation_09"
    print(json.dumps(generate_c09_plots(p), indent=2))
