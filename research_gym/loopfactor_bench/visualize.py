"""Publication figure generators for LoopFactor-Bench v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def generate_all_figures(
    *,
    public_report_path: Path | None,
    loopfactor_report_path: Path | None,
    basil_report_path: Path | None,
    out_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Campaign A: Aggregated 8-Family Public + Internal Suite Comparison
    if public_report_path and public_report_path.exists():
        pub = json.loads(public_report_path.read_text(encoding="utf-8"))
        fams = list(pub["per_family"].keys())
        archs = ("non_looped", "trm", "ldt")
        labels = ("NonLooped (S=1, 532K)", "TRM (S=8, 424K)", "LDT-Clean (S=8, 441K)")
        colors = ("#6b7280", "#2563eb", "#059669")

        x = np.arange(len(fams))
        width = 0.25
        fig, ax = plt.subplots(figsize=(12.6, 4.9), dpi=160)
        for i, (arch, lbl, col) in enumerate(zip(archs, labels, colors, strict=True)):
            means = [pub["per_family"][f]["archs"][arch]["exact_s8"]["mean"] for f in fams]
            sds = [pub["per_family"][f]["archs"][arch]["exact_s8"]["sd"] for f in fams]
            ax.bar(x + (i - 1) * width, means, width, yerr=sds, capsize=3, label=lbl, color=col, alpha=0.92)

        ax.set_xticks(x)
        ax.set_xticklabels([f.replace("_", "\n") for f in fams], fontsize=8.5)
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Dev Exact-Match Accuracy (S=8)")
        ax.set_title("Campaign A: Aggregated Public & Internal TRM / LDT / dLLM Suite (8 Families, n=3 Seeds)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, loc="upper left")
        fig.tight_layout()
        p1 = out_dir / "fig1_public_suite_comparison.png"
        fig.savefig(p1)
        plt.close(fig)
        written.append(p1.name)

    # 2. Campaign B: Utilization (U) vs Meta-Learning (M) Factorization Quadrant + 2x2 Cell Bars
    if loopfactor_report_path and loopfactor_report_path.exists():
        lf = json.loads(loopfactor_report_path.read_text(encoding="utf-8"))
        arm_order = [
            a
            for a in ("NonLooped_S1", "TRM_S0_baseline", "TRM_BPD_late_svd", "LDT_S0_baseline", "LDT_BPD_late_svd")
            if a in lf["arms"]
        ]
        palette = {
            "NonLooped_S1": "#6b7280",
            "TRM_S0_baseline": "#2563eb",
            "TRM_BPD_late_svd": "#1e3a8a",
            "LDT_S0_baseline": "#10b981",
            "LDT_BPD_late_svd": "#065f46",
        }
        markers = {
            "NonLooped_S1": "s",
            "TRM_S0_baseline": "o",
            "TRM_BPD_late_svd": "^",
            "LDT_S0_baseline": "D",
            "LDT_BPD_late_svd": "P",
        }

        fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=160)
        # Left: Pure Peak Loop Utilization U_peak|fixed vs Partial-CSP & ICL Meta-Learning (Full-Corridor Exact)
        ax = axes[0]
        ax.axhline(0.0, color="#9ca3af", ls="--", lw=0.9)
        ax.axvline(0.0, color="#9ca3af", ls="--", lw=0.9)
        for name in arm_order:
            sm = lf["arms"][name].get("summary_trace", lf["arms"][name]["summary"])
            ux_k = "U_loop_peak_fixed" if "U_loop_peak_fixed" in sm else "U_loop_fixed"
            ux, uxe = sm[ux_k]["mean"], sm[ux_k]["sd"]
            my, mye = sm["M_partial_csp"]["mean"], sm["M_partial_csp"]["sd"]
            ax.errorbar(
                ux,
                my,
                xerr=uxe,
                yerr=mye,
                fmt=markers.get(name, "o"),
                color=palette.get(name, "#111827"),
                markersize=8.5,
                capsize=3,
                label=name,
            )
        ax.set_xlabel("Peak Recurrent Compute Utilization  U_peak|fixed (Full-Corridor Exact)")
        ax.set_ylabel("Structural Rule-Completion Meta-Learning  M_partial_csp")
        ax.set_title("Factorized Capability Plane (Utilization vs Structural Meta-Learning, n=5)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, frameon=False, loc="lower right")

        # Right: 4-cell full-corridor exact accuracy (peak for deep cells, S=12 for shallow)
        ax2 = axes[1]
        cell_specs = (
            ("fixed_shallow", "Fixed Shallow\n(D=2,4)", "#94a3b8"),
            ("fixed_deep_peak", "Fixed Deep Peak\n(D=12..15)", "#3b82f6"),
            ("novel_shallow", "Novel Shallow\n(OOD Rules)", "#f59e0b"),
            ("novel_deep_peak", "Novel Deep Peak\n(OOD x Deep)", "#ef4444"),
        )
        x = np.arange(len(arm_order))
        w = 0.19
        for ci, (ckey, clbl, col) in enumerate(cell_specs):
            vals = [
                lf["arms"][a].get("summary_trace", lf["arms"][a]["summary"])[ckey]["mean"]
                for a in arm_order
            ]
            errs = [
                lf["arms"][a].get("summary_trace", lf["arms"][a]["summary"])[ckey]["sd"]
                for a in arm_order
            ]
            ax2.bar(x + (ci - 1.5) * w, vals, w, yerr=errs, capsize=2, label=clbl, color=col, alpha=0.92)
        ax2.set_xticks(x)
        ax2.set_xticklabels([a.replace("_", "\n") for a in arm_order], fontsize=7.8)
        ax2.set_ylim(0, 1.24)
        ax2.set_ylabel("Full-Corridor Exact Accuracy (16/16 Cells)")
        ax2.set_title("LoopFactor-2x2: Fixed vs Unseen Rules x Shallow vs Unseen Deep")
        ax2.grid(axis="y", alpha=0.25)
        ax2.legend(fontsize=7.6, frameon=False, loc="upper center", ncol=2)

        fig.tight_layout()
        p2 = out_dir / "fig2_utilization_vs_metalearning_quadrant.png"
        fig.savefig(p2)
        plt.close(fig)
        written.append(p2.name)

        # 3. Test-Time Loop Scaling Curves (Fixed Deep vs Novel Deep + Live Basil-1B XDNA2 NPU)
        n_panels = 3 if (basil_report_path and basil_report_path.exists()) else 2
        fig, axes = plt.subplots(1, n_panels, figsize=(5.3 * n_panels, 4.5), dpi=160)
        depths = [int(d) for d in lf["eval_depths"]]

        for panel_i, (cell_key, title) in enumerate(
            (
                ("fixed_deep", "Campaign B: Fixed Rule, Unseen Deep (D=12..15)\nPure Recurrent Loop Utilization"),
                ("novel_deep", "Campaign B: Unseen OOD Rules, Unseen Deep\nCompositional Utilization x Meta-Learning"),
            )
        ):
            ax = axes[panel_i]
            for name in arm_order:
                curves = lf["arms"][name].get("loop_curves_trace", lf["arms"][name]["loop_curves"])
                curve = curves[cell_key]
                ys = [curve[str(s)]["mean"] for s in depths]
                es = [curve[str(s)]["sd"] for s in depths]
                ax.errorbar(
                    depths,
                    ys,
                    yerr=es,
                    marker=markers.get(name, "o"),
                    color=palette.get(name, "#111827"),
                    capsize=3,
                    lw=1.9,
                    label=name,
                )
            ax.set_xlabel("Test-Time Recurrent Steps S")
            ax.set_ylabel("Full-Corridor Exact Accuracy")
            ax.set_ylim(0.35, 1.05)
            ax.set_xticks(depths)
            ax.set_title(title, fontsize=9.2)
            ax.grid(alpha=0.25)
            if panel_i == 0:
                ax.legend(fontsize=7.5, frameon=False, loc="lower right")

        if n_panels == 3 and basil_report_path is not None:
            basil = json.loads(basil_report_path.read_text(encoding="utf-8"))
            ax3 = axes[2]
            bl = [int(k) for k in basil["loops_swept"]]
            for cname, col, mk in (
                ("fixed_shallow", "#94a3b8", "o"),
                ("fixed_deep", "#3b82f6", "s"),
                ("novel_shallow", "#f59e0b", "^"),
                ("novel_deep", "#ef4444", "D"),
            ):
                ys = [basil["by_cell_and_loop"][cname][str(k)]["final_hop_exact"] for k in bl]
                ax3.plot(bl, ys, marker=mk, color=col, lw=1.9, label=cname)
            ax3.axhline(0.25, color="#9ca3af", ls=":", lw=1.1, label="chance (0.25)")
            ax3.set_xlabel("Elastic NPU Core Loops (n_loops)")
            ax3.set_ylabel("Exact Final-State Accuracy")
            ax3.set_ylim(0.0, 0.55)
            ax3.set_xticks(bl)
            ax3.set_title("Campaign C: Live Basil-1B on AMD XDNA2 NPU\n(0 MiB GPU VRAM, Elastic Loops)", fontsize=9.2)
            ax3.grid(alpha=0.25)
            ax3.legend(fontsize=7.3, frameon=False, loc="upper left")

        fig.tight_layout()
        p3 = out_dir / "fig3_loop_scaling_and_coupling.png"
        fig.savefig(p3)
        plt.close(fig)
        written.append(p3.name)

    return written


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", type=Path, default=None)
    ap.add_argument("--loopfactor", type=Path, default=None)
    ap.add_argument("--basil", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    written = generate_all_figures(
        public_report_path=args.public,
        loopfactor_report_path=args.loopfactor,
        basil_report_path=args.basil,
        out_dir=args.out,
    )
    print(json.dumps({"figures": written}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
