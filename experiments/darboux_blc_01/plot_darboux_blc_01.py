"""Publication-grade figure generator for DARBOUX-BLC-01."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS = EXP_DIR / "receipts"
FIGURES = EXP_DIR / "figures"

METHOD_ORDER = [
    ("darboux_blc", "Darboux-BLC", "#0b8a5f"),
    ("lora_matched", "LoRA (Matched)", "#2563eb"),
    ("cca_matched", "CCA (Matched)", "#d97706"),
    ("pca_matched", "PCA (Matched)", "#7c3aed"),
    ("darboux_pure", "Darboux-Pure", "#dc2626"),
    ("random_orth_sham", "Random Sham", "#64748b"),
]


def _load(name: str) -> dict[str, Any]:
    return json.loads((RECEIPTS / name).read_text(encoding="utf-8"))


def plot_fig1_synthetic_dark_mirage(ra: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6), dpi=160)
    m = ra["methods"]

    # Panel A: Intertwining Residual vs Actual 3-Step Counterfactual Intervention Flip Acc (Dark-Mode Mirage!)
    ax = axes[0]
    show = [("darboux_oracle_star", "Oracle D*", "#111827")] + METHOD_ORDER
    offsets = {
        "darboux_oracle_star": (8, -16),
        "darboux_blc": (8, 8),
        "darboux_pure": (8, 8),
        "cca_matched": (-42, 10),
        "pca_matched": (-24, 14),
        "lora_matched": (-48, 12),
        "random_orth_sham": (-54, -18),
    }
    for key, lbl, col in show:
        v = m[key]
        rho = v["intertwining_holdout"]["rel_residual_1step"]
        flip = v["ood_3step_cf_flip_acc"]
        mk = "*" if "oracle" in key else "o"
        sz = 160 if "oracle" in key else 95
        ax.scatter(rho, flip, s=sz, marker=mk, color=col, edgecolors="black", zorder=4)
        dx, dy = offsets.get(key, (6, 6))
        ax.annotate(f"{lbl}\n(flip={flip:.2f})", (rho, flip), xytext=(dx, dy), textcoords="offset points", fontsize=7.8)

    ax.annotate(
        "Dark-Mode Mirage:\nlow residual, 0% functional!",
        xy=(m["darboux_pure"]["intertwining_holdout"]["rel_residual_1step"], m["darboux_pure"]["ood_3step_cf_flip_acc"]),
        xytext=(0.06, 0.08),
        arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
        fontsize=8.2,
        color="#b91c1c",
        fontweight="bold",
    )
    ax.set_xlabel("Held-Out Intertwining Residual ||D J1 - J2 D|| / (||D|| ||J||) (Lower = Better)")
    ax.set_ylabel("OOD 3-Step Counterfactual Flip Accuracy")
    ax.set_title("A. Synthetic Noninvertible Witness (32->24, r*=8, r_dark=6)", fontsize=10.5, fontweight="bold")
    ax.set_xlim(-0.01, 0.22)
    ax.set_ylim(-0.02, 1.12)
    ax.grid(alpha=0.25)

    # Panel B: Functional vs Dark Subspace Energy & Conjugated Adapter Composition Acc
    ax = axes[1]
    xs = np.arange(len(METHOD_ORDER))
    w = 0.26
    func_e = [m[k]["functional_subspace_energy_frac"] for k, _, _ in METHOD_ORDER]
    dark_e = [m[k]["dark_subspace_energy_frac"] for k, _, _ in METHOD_ORDER]
    adapt = [m[k]["adapter_composition_acc"] for k, _, _ in METHOD_ORDER]
    ax.bar(xs - w, func_e, width=w, color="#0b8a5f", label="Functional Subspace Energy")
    ax.bar(xs, dark_e, width=w, color="#dc2626", alpha=0.8, label="Dark Subspace Leakage")
    ax.bar(xs + w, adapt, width=w, color="#1f4e79", label="Conjugated Adapter Acc")
    ax.set_xticks(xs, [lbl for _, lbl, _ in METHOD_ORDER], rotation=18, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel("Fraction / Accuracy")
    ax.set_title("B. Noninvertible Subspace Recovery & Adapter Composition", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    out = FIGURES / "fig1_synthetic_dark_mode_mirage.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig2_real_cross_visit_and_transitive(rb: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), dpi=160)
    r_key = sorted(rb["v0_to_v1"]["by_rank"].keys(), key=lambda s: int(s.split("_")[1]))[0]
    r_num = int(r_key.split("_")[1])

    panels = [
        ("A. 5M Cross-Visit: V0 -> V1 (r=%d)" % r_num, rb["v0_to_v1"]["by_rank"][r_key]["methods"]),
        ("B. 5M Cross-Visit: V1 -> V2 (r=%d)" % r_num, rb["v1_to_v2"]["by_rank"][r_key]["methods"]),
        ("C. Zero-Shot Transitive D21@D10 (V0->V2)", rb["v0_to_v2_transitive_composed"]["methods"]),
    ]

    for ax, (title, mdict) in zip(axes, panels):
        xs = np.arange(len(METHOD_ORDER))
        w = 0.34
        shifts = [mdict[k]["cf_yz_prob_shift"] for k, _, _ in METHOD_ORDER]
        flips = [mdict[k]["cf_yz_flip_acc"] for k, _, _ in METHOD_ORDER]
        b1 = ax.bar(xs - w / 2, shifts, width=w, color="#0b8a5f", label="CF (y,z) Prob Shift")
        b2 = ax.bar(xs + w / 2, flips, width=w, color="#1f4e79", label="CF Exact Flip Acc")
        for bars in (b1, b2):
            for rect in bars:
                v = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(xs, [lbl for _, lbl, _ in METHOD_ORDER], rotation=22, ha="right", fontsize=8.0)
        ax.set_ylim(min(-0.08, min(shifts) - 0.06), max(0.75, max(shifts + flips) + 0.14))
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(title, fontsize=10.0, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if ax is axes[0]:
            ax.set_ylabel("Fresh Unseen Counterfactual Fidelity (n=64)")
            ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    out = FIGURES / "fig2_real_5m_cross_visit_transfer.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig3_real_cross_model_rectangular(rc: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=160)
    transfers = [
        ("5m_to_scratch_2x_indep", "A. 5M (448) -> Indep. Scratch 2x (320)"),
        ("5m_to_mag_uniform_2x", "B. 5M (448) -> Compact Mag 2x (320)"),
        ("5m_to_mag_uniform_4x", "C. 5M (448) -> Compact Mag 4x (224)"),
    ]
    for ax, (tid, title) in zip(axes, transfers):
        tr = rc["transfers"][tid]["by_rank"]
        r_keys = sorted(tr.keys(), key=lambda s: int(s.split("_")[1]))
        r_lo, r_hi = r_keys[0], r_keys[-1]
        xs = np.arange(len(METHOD_ORDER))
        w = 0.35
        v_lo = [tr[r_lo]["methods"][k]["cf_yz_prob_shift"] for k, _, _ in METHOD_ORDER]
        v_hi = [tr[r_hi]["methods"][k]["cf_yz_prob_shift"] for k, _, _ in METHOD_ORDER]
        b1 = ax.bar(xs - w / 2, v_lo, width=w, color="#0b8a5f", label=f"Rank r={tr[r_lo]['rank']}")
        b2 = ax.bar(xs + w / 2, v_hi, width=w, color="#2563eb", label=f"Rank r={tr[r_hi]['rank']}")
        for bars in (b1, b2):
            for rect in bars:
                v = rect.get_height()
                ax.text(rect.get_x() + rect.get_width() / 2, max(v, 0) + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7.2)
        ax.set_xticks(xs, [lbl for _, lbl, _ in METHOD_ORDER], rotation=22, ha="right", fontsize=8.0)
        ax.set_ylim(min(-0.08, min(v_lo + v_hi) - 0.06), max(0.65, max(v_lo + v_hi) + 0.14))
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        if ax is axes[0]:
            ax.set_ylabel("Cross-Model CF (y,z) Prob Shift (n=64)")
            ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout()
    out = FIGURES / "fig3_real_cross_model_rectangular.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_fig4_residual_vs_fidelity_and_adapters(rb: dict[str, Any], rc: dict[str, Any], rd: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), dpi=160)

    # Panel A: Held-Out Intertwining Residual vs Actual CF Intervention Fidelity across Real TRM Transfers (r=16)
    ax = axes[0]
    r_key = "rank_16"
    sources = [
        ("5M V1->V2", rb["v1_to_v2"]["by_rank"][r_key]["methods"], "o"),
        ("5M->Scratch2x", rc["transfers"]["5m_to_scratch_2x_indep"]["by_rank"][r_key]["methods"], "s"),
        ("5M->Mag4x", rc["transfers"]["5m_to_mag_uniform_4x"]["by_rank"][r_key]["methods"], "^"),
    ]
    for s_lbl, mdict, mk in sources:
        for key, lbl, col in METHOD_ORDER:
            v = mdict[key]
            rho = v["intertwining_holdout_y"]["rel_residual_1step"]
            cf = v["cf_yz_prob_shift"]
            ax.scatter(rho, cf, s=85, marker=mk, color=col, edgecolors="black", alpha=0.88)

    # Custom legend for colors (methods) & markers (transfers)
    for key, lbl, col in METHOD_ORDER:
        ax.scatter([], [], s=75, color=col, edgecolors="black", label=lbl)
    for s_lbl, _, mk in sources:
        ax.scatter([], [], s=75, marker=mk, color="white", edgecolors="black", label=s_lbl)
    ax.axhline(0.05, color="#dc2626", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Held-Out Local Jacobian Intertwining Residual rho_int (Lower = Tighter)")
    ax.set_ylabel("Actual Live CF (y,z) Prob Shift on Fresh Holdout (n=64)")
    ax.set_title("A. Real TRM: Intertwining Residual vs Live Intervention Fidelity (r=16)", fontsize=10.0, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.3, ncol=2, loc="best")

    # Panel B: Zero-Shot Conjugated Adapter Transfer (Delta_2 = D Delta_1 D^+)
    ax = axes[1]
    a_v12 = rd["adapter_5m_v1_to_v2"]["zero_shot_conjugated_transfers"]
    a_sc2 = rd["adapter_5m_to_scratch_2x"]["zero_shot_conjugated_transfers"]
    xs = np.arange(len(METHOD_ORDER))
    w = 0.35
    g1 = [a_v12[k]["delta_target_prob"] for k, _, _ in METHOD_ORDER]
    g2 = [a_sc2[k]["delta_target_prob"] for k, _, _ in METHOD_ORDER]
    b1 = ax.bar(xs - w / 2, g1, width=w, color="#0b8a5f", label="5M V1 -> V2 Zero-Shot Adapter")
    b2 = ax.bar(xs + w / 2, g2, width=w, color="#1f4e79", label="5M -> Scratch 2x Zero-Shot Adapter")
    ax.axhline(0.0, color="black", lw=0.9)
    ymax = max(0.008, max(g1 + g2) * 1.35)
    ymin = min(-0.016, min(g1 + g2) * 1.35)
    ax.set_ylim(ymin, ymax)
    span = ymax - ymin
    for bars in (b1, b2):
        for rect in bars:
            v = rect.get_height()
            va = "bottom" if v >= 0 else "top"
            off = 0.025 * span if v >= 0 else -0.025 * span
            ax.text(rect.get_x() + rect.get_width() / 2, v + off, f"{v:+.3f}", ha="center", va=va, fontsize=6.9)
    ax.set_xticks(xs, [lbl for _, lbl, _ in METHOD_ORDER], rotation=20, ha="right", fontsize=8.3)
    ax.set_ylabel("Zero-Shot Held-Out Target-Action Prob Gain")
    ax.set_title("B. Zero-Shot Adapter Composition via Conjugation D Delta_1 D^+", fontsize=10.0, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="best")

    fig.tight_layout()
    out = FIGURES / "fig4_residual_vs_fidelity_and_adapters.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    ra = _load("regime_a_synthetic_witness.json")
    rb = _load("regime_b_cross_visit_5m.json")
    rc = _load("regime_c_cross_model_transfer.json")
    rd = _load("regime_d_adapter_composition.json")
    for p in [
        plot_fig1_synthetic_dark_mirage(ra),
        plot_fig2_real_cross_visit_and_transitive(rb),
        plot_fig3_real_cross_model_rectangular(rc),
        plot_fig4_residual_vs_fidelity_and_adapters(rb, rc, rd),
    ]:
        print(f"Rendered {p.name} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
