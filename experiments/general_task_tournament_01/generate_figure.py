"""Publication-grade figure generator for general_task_tournament_01."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def _palette() -> Dict[str, str]:
    return {
        "trm": "#64748b",
        "neural": "#0ea5e9",
        "voltron": "#f59e0b",
        "nanbeige": "#8b5cf6",
        "dyad": "#ec4899",
        "hybrid": "#10b981",
        "ablation": "#ef4444",
    }


def _color_for(arm: str, locked: str = "") -> str:
    pal = _palette()
    if arm == locked:
        return pal["hybrid"]
    if arm.endswith("__with_checker"):
        return "#0d9488"
    if arm.endswith("__swapped_proposer"):
        return "#eab308"
    if "__no_" in arm or "__swapped" in arm:
        return pal["ablation"]
    if arm.startswith("hybrid"):
        return pal["hybrid"]
    if arm.startswith("dyad"):
        return pal["dyad"]
    if "voltron" in arm:
        return pal["voltron"]
    if "nanbeige" in arm:
        return pal["nanbeige"]
    if arm == "trm_stab":
        return pal["trm"]
    return pal["neural"]


def _short(name: str) -> str:
    return (
        name.replace("hybrid_single_nan__with_checker", "Hyb N+V (chk)")
        .replace("hybrid_single_nan__swapped_proposer", "Hyb+V (swap)")
        .replace("hybrid_single_nan__no_ldt", "Hyb+N −LDT")
        .replace("hybrid_single_nan__no_molt", "Hyb+N −MoLT")
        .replace("trm_stab_molt_cgrt_ldt_rlt", "+MoLT+CGRT+LDT+RLT")
        .replace("trm_stab_molt_cgrt_ldt", "+MoLT+CGRT+LDT")
        .replace("trm_stab_molt_ldt", "TRM+MoLT+LDT")
        .replace("trm_stab_molt_cgrt", "+MoLT+CGRT")
        .replace("trm_stab_molt", "TRM+MoLT")
        .replace("trm_stab_cgrt", "TRM+CGRT")
        .replace("trm_stab_ldt", "TRM+LDT")
        .replace("trm_stab_rlt", "TRM+RLT")
        .replace("trm_stab", "TRM_stab")
        .replace("_standalone", "")
        .replace("dyad_nan_to_vol", "Dyad N→V")
        .replace("dyad_vol_to_nan", "Dyad V→N")
        .replace("hybrid_single_nan", "Hyb+N (locked)")
        .replace("hybrid_single_vol", "Hyb+V")
        .replace("hybrid_nan_to_vol", "Hyb N→V")
        .replace("hybrid_vol_to_nan", "Hyb V→N")
        .replace("voltron", "Voltron1.4")
        .replace("nanbeige", "Nanbeige4.1")
    )


def build_figure(dev_path: Path, confirm_path: Path | None, out_prefix: Path) -> None:
    dev = json.loads(dev_path.read_text(encoding="utf-8"))
    conf = json.loads(confirm_path.read_text(encoding="utf-8")) if (confirm_path and confirm_path.exists()) else None

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.6), dpi=180)
    fig.subplots_adjust(hspace=0.38, wspace=0.40, top=0.89, bottom=0.09, left=0.14, right=0.97)

    # Panel A: Dev one-change-at-a-time neural/hybrid ladder
    ax = axes[0, 0]
    dev_sum = dev["summaries"]
    ladder = [a for a in [
        "trm_stab", "trm_stab_rlt", "trm_stab_molt", "trm_stab_cgrt",
        "trm_stab_ldt", "trm_stab_molt_cgrt", "trm_stab_molt_ldt",
        "trm_stab_molt_cgrt_ldt", "trm_stab_molt_cgrt_ldt_rlt",
    ] if a in dev_sum]
    vals = [dev_sum[a]["exact_pct"] for a in ladder]
    colors = [_color_for(a) for a in ladder]
    y = np.arange(len(ladder))
    bars = ax.barh(y, vals, color=colors, height=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(a) for a in ladder], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Exact Task Success (%)")
    ax.set_title("A. Dev Neural Ladder (48 roots, 0 LLM tokens)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, v in zip(bars, vals):
        ax.text(min(101, v + 1.5), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontsize=7.2)

    # Panel B: Sealed Confirm Exact Success & Bad Stops / Bad Guesses
    ax = axes[0, 1]
    src = conf if conf is not None else dev
    src_sum = src["summaries"]
    locked = src.get("lock", {}).get("locked_arm", "") if conf else ""
    arms_b: List[str] = list(src_sum.keys())
    if conf is None:
        arms_b = [a for a in [
            "trm_stab", "trm_stab_molt_ldt", "voltron_standalone", "nanbeige_standalone",
            "dyad_nan_to_vol", "dyad_vol_to_nan", "hybrid_single_nan", "hybrid_single_vol",
            "hybrid_nan_to_vol", "hybrid_vol_to_nan",
        ] if a in src_sum]
    exact_b = [src_sum[a]["exact_pct"] for a in arms_b]
    colors_b = [_color_for(a, locked) for a in arms_b]
    y = np.arange(len(arms_b))
    bars = ax.barh(y, exact_b, color=colors_b, height=0.68, edgecolor="#1e293b", linewidth=0.5)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(a) for a in arms_b], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Exact Task Success (%)")
    ax.set_title("B. Sealed Confirm (96 roots) + Leave-One-Out" if conf else "B. Dev Full Comparison (48 roots)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    for bar, a, v in zip(bars, arms_b, exact_b):
        bs = src_sum[a]["bad_stops"]
        bg = src_sum[a]["bad_guesses"]
        ax.text(min(104, v + 1.2), bar.get_y() + bar.get_height() / 2, f"{v:.1f}% (bs={bs}/bg={bg})", va="center", fontsize=6.6)

    # Panel C: Per-family breakdown on key arms
    ax = axes[1, 0]
    fams = ["rule_switching", "multihop_evidence", "schema_repair", "state_planning"]
    fam_labels = ["Rule\nSwitch", "Multi-Hop\nEvidence", "Schema\nRepair", "State\nPlan"]
    key_arms = [a for a in ["trm_stab", "voltron_standalone", "nanbeige_standalone", "dyad_nan_to_vol", locked or "hybrid_nan_to_vol"] if a and a in src_sum]
    if not key_arms:
        key_arms = arms_b[:4]
    w = 0.8 / max(1, len(key_arms))
    x = np.arange(len(fams))
    for i, a in enumerate(key_arms):
        fv = [src_sum[a]["by_family_pct"].get(f, 0.0) for f in fams]
        ax.bar(x + (i - (len(key_arms) - 1) / 2) * w, fv, width=w * 0.92, label=_short(a), color=_color_for(a, locked), edgecolor="#1e293b", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(fam_labels, fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Exact Task Success (%)")
    ax.set_title("C. Per-Family Breakdown (Confirm)" if conf else "C. Per-Family Breakdown (Dev)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(fontsize=6.6, ncol=2, loc="upper right", frameon=True)

    # Panel D: Pareto — Exact Success vs Measured p95 Latency (log scale)
    ax = axes[1, 1]
    offsets = {
        "trm_stab": (7, -2),
        "trm_stab_molt_ldt": (7, 2),
        "voltron_standalone": (-62, -11),
        "nanbeige_standalone": (6, -11),
        "dyad_nan_to_vol": (6, 4),
        "dyad_vol_to_nan": (-58, 5),
        "hybrid_single_nan": (-88, 12),
        "hybrid_single_nan__no_ldt": (-75, -13),
        "hybrid_single_nan__no_molt": (7, -2),
        "hybrid_single_nan__with_checker": (7, 5),
        "hybrid_single_nan__swapped_proposer": (-78, 2),
    }
    for a in arms_b:
        s = src_sum[a]
        ms = max(1.0, float(s["p95_ms"]))
        ex = float(s["exact_pct"])
        sz = 105 if a == locked else 58
        ax.scatter(ms, ex, s=sz, color=_color_for(a, locked), edgecolor="#0f172a", linewidth=0.7, zorder=4)
        dx, dy = offsets.get(a, (5, 3))
        ax.annotate(
            _short(a),
            (ms, ex),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.6,
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.55} if abs(dx) > 15 or abs(dy) > 8 else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(95, 190000)
    ax.set_xlabel("p95 Wall-Clock Latency per Root (ms, log scale)")
    ax.set_ylabel("Exact Task Success (%)")
    ax.set_ylim(5, 58)
    ax.set_title("D. Accuracy vs p95 Latency Tradeoff")
    ax.grid(True, which="both", alpha=0.22, linestyle="--")

    title_tag = "Sealed Confirmation (96 roots, disjoint templates)" if conf else "Dev Panel (48 roots)"
    fig.suptitle(f"HybridTRMLDT General-Task Tournament — Voltron 1.4 Mini & Nanbeige 4.1 3B ({title_tag})", fontsize=11.5, fontweight="bold")
    fig.savefig(out_prefix.with_suffix(".svg"))
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"Wrote {out_prefix.with_suffix('.svg')} and {out_prefix.with_suffix('.png')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=str(OUT_DIR / "summary_dev.json"))
    ap.add_argument("--confirm", default=str(OUT_DIR / "summary_confirm.json"))
    ap.add_argument("--out", default=str(OUT_DIR / "fig_tournament"))
    args = ap.parse_args()
    cp = Path(args.confirm)
    build_figure(Path(args.dev), cp if cp.exists() else None, Path(args.out))


if __name__ == "__main__":
    main()
