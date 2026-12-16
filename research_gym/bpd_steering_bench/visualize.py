"""Publication-grade figure generation for TRM & LDT BPD Steering Bench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_LABELS = {
    "S0_baseline": "S0 Baseline",
    "S1_naive_donor_steer": "S1 Naive Donor\n(RP03/NCG02)",
    "S2_protected_bpd_steer": "S2 Protected\nBPD Steer",
    "S2_ctrl_rotated_sham": "S2c Rotated\nSham",
    "S3a_svd_denoise_update": "S3a Phys-SVD\nDenoise",
    "S3b_svd_dose_matched": "S3b Phys-SVD\nDose-Match",
    "S3_ctrl_random_lowrank": "S3c Random\nLow-Rank",
    "S4_transported_stability": "S4 Transported\nStability",
    "S4_ctrl_visit_local": "S4c Visit-Local\nControl",
    "S5_v2c_sparse_dict": "S5 v2c Sparse\nDict",
    "S5_ctrl_v2c_unpenalized": "S5c v2c\nUnpenalized",
}

ARM_SHORT = {
    "S0_baseline": "S0",
    "S1_naive_donor_steer": "S1",
    "S2_protected_bpd_steer": "S2",
    "S2_ctrl_rotated_sham": "S2c",
    "S3a_svd_denoise_update": "S3a",
    "S3b_svd_dose_matched": "S3b",
    "S3_ctrl_random_lowrank": "S3c",
    "S4_transported_stability": "S4",
    "S4_ctrl_visit_local": "S4c",
    "S5_v2c_sparse_dict": "S5",
    "S5_ctrl_v2c_unpenalized": "S5c",
}

ARM_COLORS = {
    "S0_baseline": "#4B5563",
    "S1_naive_donor_steer": "#DC2626",
    "S2_protected_bpd_steer": "#2563EB",
    "S2_ctrl_rotated_sham": "#93C5FD",
    "S3a_svd_denoise_update": "#059669",
    "S3b_svd_dose_matched": "#10B981",
    "S3_ctrl_random_lowrank": "#6EE7B7",
    "S4_transported_stability": "#7C3AED",
    "S4_ctrl_visit_local": "#C4B5FD",
    "S5_v2c_sparse_dict": "#D97706",
    "S5_ctrl_v2c_unpenalized": "#FCD34D",
}


def generate_figures(out_dir: Path) -> list[str]:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []

    c1_path = out_dir / "campaign1_summary.json"
    if c1_path.exists():
        c1 = json.loads(c1_path.read_text(encoding="utf-8"))
        tasks = list(c1["table"].keys())
        arms = list(c1["table"][tasks[0]]["trm"].keys())

        # Figure 1: Depth-4 & Unseen Depth-8 Exact Accuracy across all 11 arms (TRM vs LDT)
        fig, axes = plt.subplots(len(tasks), 2, figsize=(15.5, 4.5 * len(tasks)), sharey="row")
        if len(tasks) == 1:
            axes = np.array([axes])
        x = np.arange(len(arms))
        w = 0.38
        for r, task in enumerate(tasks):
            for c, arch in enumerate(("trm", "ldt")):
                ax = axes[r, c]
                tab = c1["table"][task][arch]
                d4 = [tab[a]["exact_d4_mean"] for a in arms]
                d4_sd = [tab[a]["exact_d4_sd"] for a in arms]
                d8 = [tab[a]["exact_d8_mean"] for a in arms]
                d8_sd = [tab[a]["exact_d8_sd"] for a in arms]
                ax.bar(x - w / 2, d4, w, yerr=d4_sd, capsize=2, label="Train Depth (S=4)", color="#2563EB", alpha=0.88)
                ax.bar(x + w / 2, d8, w, yerr=d8_sd, capsize=2, label="Unseen Depth (S=8)", color="#7C3AED", alpha=0.82)
                ax.axhline(tab["S0_baseline"]["exact_d4_mean"], color="#1E3A8A", ls="--", lw=1.0, alpha=0.65)
                ax.axhline(tab["S0_baseline"]["exact_d8_mean"], color="#5B21B6", ls=":", lw=1.1, alpha=0.65)
                arch_note = "LDT (Default Sound Mask)" if arch == "ldt" else "TRM (Faithful y,z)"
                ax.set_title(f"{task} — {arch_note} (n={tab['S0_baseline']['n_seeds']} roots)", fontsize=10.5, fontweight="bold")
                ax.set_ylim(0.0, 1.05 if task == "sudoku_4x4" else 0.42)
                ax.set_ylabel("Exact Solve Rate")
                ax.set_xticks(x)
                ax.set_xticklabels([ARM_LABELS.get(a, a) for a in arms], fontsize=7.5, rotation=22, ha="right")
                ax.grid(axis="y", alpha=0.25)
                if r == 0 and c == 1:
                    ax.legend(loc="upper right", fontsize=8.5)
        plt.tight_layout()
        p1 = fig_dir / "fig1_trm_vs_ldt_steering_tournament.png"
        fig.savefig(p1, dpi=170)
        plt.close(fig)
        generated.append(str(p1))

        # Figure 2: Task-Stratified BPD Mechanistic Selectivity Frontier (2x2: tasks x archs)
        fig, axes = plt.subplots(len(tasks), 2, figsize=(13.5, 4.4 * len(tasks)))
        if len(tasks) == 1:
            axes = np.array([axes])
        for r, task in enumerate(tasks):
            for c, arch in enumerate(("trm", "ldt")):
                ax = axes[r, c]
                tab = c1["table"][task][arch]
                for a in arms:
                    mz = float(tab[a]["bpd"]["z_excess_mean"])
                    mc = float(tab[a]["bpd"]["unaffected_corruption_mean"])
                    md8 = float(tab[a]["exact_d8_mean"])
                    ax.scatter(
                        mc,
                        mz,
                        s=140 + 420 * md8,
                        color=ARM_COLORS.get(a, "#374151"),
                        edgecolor="black",
                        lw=0.8,
                        alpha=0.9,
                    )
                    ax.annotate(
                        ARM_SHORT.get(a, a),
                        (mc, mz),
                        xytext=(5, 4),
                        textcoords="offset points",
                        fontsize=8.2,
                        fontweight="bold",
                    )
                ax.set_xlabel("Collateral Corruption on Unaffected Cells (Lower = Better, RP04)")
                ax.set_ylabel("BPD z_excess (Donor - Sham)")
                ax.set_title(f"{task} — {arch.upper()} Selectivity Frontier (area ~ S=8 Acc)", fontsize=10, fontweight="bold")
                ax.grid(alpha=0.25)
        plt.tight_layout()
        p2 = fig_dir / "fig2_bpd_selectivity_frontier.png"
        fig.savefig(p2, dpi=170)
        plt.close(fig)
        generated.append(str(p2))

        # Figure 3: Unseen Depth Extrapolation Profiles (S = 4 -> 8 -> 12) for Key Mechanisms
        key_arms = [
            "S0_baseline",
            "S1_naive_donor_steer",
            "S2_protected_bpd_steer",
            "S2_ctrl_rotated_sham",
            "S3a_svd_denoise_update",
            "S3_ctrl_random_lowrank",
            "S4_transported_stability",
            "S5_v2c_sparse_dict",
        ]
        fig, axes = plt.subplots(len(tasks), 2, figsize=(14.0, 4.0 * len(tasks)), sharey="row")
        if len(tasks) == 1:
            axes = np.array([axes])
        depths = [4, 8, 12]
        for r, task in enumerate(tasks):
            for c, arch in enumerate(("trm", "ldt")):
                ax = axes[r, c]
                tab = c1["table"][task][arch]
                for a in key_arms:
                    if a not in tab:
                        continue
                    ys = [tab[a]["exact_d4_mean"], tab[a]["exact_d8_mean"], tab[a]["exact_d12_mean"]]
                    ls = "--" if "_ctrl_" in a else "-"
                    ax.plot(
                        depths,
                        ys,
                        marker="o",
                        lw=2.1,
                        ls=ls,
                        color=ARM_COLORS.get(a, "#333"),
                        label=ARM_LABELS.get(a, a).replace("\n", " "),
                    )
                ax.set_xticks(depths)
                ax.set_xticklabels(["S=4 (train)", "S=8 (2x)", "S=12 (3x)"])
                ax.set_ylim(0.0, 0.95 if task == "sudoku_4x4" else 0.34)
                ax.set_ylabel("Exact Solve Rate")
                ax.set_title(f"{task} — {arch.upper()} Unseen-Depth Extrapolation", fontsize=10, fontweight="bold")
                ax.grid(alpha=0.25)
                if r == 0 and c == 1:
                    ax.legend(fontsize=7.3, loc="upper right", ncol=2)
        plt.tight_layout()
        p3 = fig_dir / "fig3_depth_extrapolation_curves.png"
        fig.savefig(p3, dpi=170)
        plt.close(fig)
        generated.append(str(p3))

        # Figure 5: Symbolic-Mask Shortcut Paradox & LDT Membrane Ablations
        abls = c1.get("ldt_membrane_ablations", {})
        if abls:
            fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
            var_order = [
                ("trm_ref", "TRM S0\n(Reference)"),
                ("ldt_gated_revision", "LDT Gated\nRevision"),
                ("ldt_monotone_soft", "LDT Monotone\nSoft"),
                ("ldt_identity_no_proj", "LDT Identity\nNo-Proj"),
                ("ldt_uninformed_init", "LDT Uninformed\nInit (No Mask)"),
            ]
            for c, task in enumerate(tasks[:2]):
                ax = axes[c]
                ax2 = ax.twinx()
                t_abls = abls.get(task, {})
                trm_s0 = c1["table"][task]["trm"]["S0_baseline"]
                labels, d4s, d8s, zs = [], [], [], []
                for key, lbl in var_order:
                    if key == "trm_ref":
                        v = trm_s0
                    elif key in t_abls:
                        v = t_abls[key]
                    else:
                        continue
                    labels.append(lbl)
                    d4s.append(v["exact_d4_mean"])
                    d8s.append(v["exact_d8_mean"])
                    zs.append(v["bpd"]["z_excess_mean"])
                xi = np.arange(len(labels))
                bw = 0.32
                b1 = ax.bar(xi - bw / 2, d4s, bw, label="S=4 Exact Acc", color="#2563EB", alpha=0.88)
                b2 = ax.bar(xi + bw / 2, d8s, bw, label="S=8 Unseen Acc", color="#7C3AED", alpha=0.82)
                l1 = ax2.plot(xi, zs, color="#DC2626", marker="D", lw=2.3, ms=7, label="BPD z_excess")
                ax.set_xticks(xi)
                ax.set_xticklabels(labels, fontsize=8.5)
                ax.set_ylim(0.0, 1.0 if task == "sudoku_4x4" else 0.36)
                ax2.set_ylim(-0.02, 0.62 if task == "sudoku_4x4" else 0.24)
                ax.set_ylabel("Exact Solve Rate")
                ax2.set_ylabel("BPD z_excess (Causal Latent Signal)", color="#B91C1C")
                ax2.tick_params(axis="y", labelcolor="#B91C1C")
                ax.set_title(
                    f"{task}: Symbolic-Mask Paradox & Membrane Geometry",
                    fontsize=10.5,
                    fontweight="bold",
                )
                ax.grid(axis="y", alpha=0.25)
                if c == 0:
                    handles = [b1, b2, l1[0]]
                    ax.legend(handles, ["S=4 Exact Acc", "S=8 Unseen Acc", "BPD z_excess"], loc="upper left", fontsize=8.2)
            plt.tight_layout()
            p5 = fig_dir / "fig5_ldt_membrane_shortcut_paradox.png"
            fig.savefig(p5, dpi=170)
            plt.close(fig)
            generated.append(str(p5))

    # Figure 4: Campaign 2 64-Root EvalMath Paired Distributions (Accuracy Tax vs Steerability Gain)
    c2_files = sorted(out_dir.glob("campaign2_*_summary.json"))
    if c2_files:
        c2 = json.loads(c2_files[0].read_text(encoding="utf-8"))
        fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
        metrics = [
            ("d12", "Unseen S=12 Exact Accuracy Gain vs S0", "Early-Steering Accuracy Tax (S=12)"),
            ("sec_ex", "Secondary-Channel Steerability Gain vs S0 (y / a_lattice)", "Steerability Gain (p=0.00024)"),
        ]
        for r, (mkey, xlabel, mtitle) in enumerate(metrics):
            for c, arch in enumerate(("trm", "ldt")):
                ax = axes[r, c]
                if arch not in c2["by_arch"]:
                    continue
                rows = c2["by_arch"][arch]["rows"]
                d_treat = [x[f"treat_{mkey}"] - x[f"base_{mkey}"] for x in rows]
                d_sham = [x[f"sham_{mkey}"] - x[f"base_{mkey}"] for x in rows]
                lo = min(d_treat + d_sham) - 0.01
                hi = max(d_treat + d_sham) + 0.01
                bins = np.linspace(lo, hi, 22)
                ax.hist(d_sham, bins=bins, alpha=0.55, color="#9CA3AF", label=f"Matched Sham (mean={np.mean(d_sham):+.4f})")
                ax.hist(d_treat, bins=bins, alpha=0.72, color="#2563EB", label=f"S2 Protected (mean={np.mean(d_treat):+.4f})")
                ax.axvline(float(np.mean(d_treat)), color="#1D4ED8", lw=2.1, ls="--")
                ax.axvline(float(np.mean(d_sham)), color="#4B5563", lw=1.9, ls=":")
                ax.axvline(0.0, color="black", lw=1.0)
                arch_lbl = "LDT-Clean" if arch == "ldt" else "TRM"
                ax.set_title(f"64-Root {c2['task_family']} ({arch_lbl}): {mtitle}", fontsize=10, fontweight="bold")
                ax.set_xlabel(xlabel)
                ax.set_ylabel("Independent Training Roots")
                ax.legend(fontsize=8.2)
                ax.grid(alpha=0.25)
        plt.tight_layout()
        p4 = fig_dir / "fig4_64root_evalmath_distributions.png"
        fig.savefig(p4, dpi=170)
        plt.close(fig)
        generated.append(str(p4))

    # Figure 6: Campaign 3 — Phase-Gated Steering, Adaptive Curriculum & 5M GPU Scale Check
    c3_files = sorted(out_dir.glob("campaign3_*_summary.json"))
    if c3_files:
        c3 = json.loads(c3_files[0].read_text(encoding="utf-8"))
        fig, axes = plt.subplots(2, 2, figsize=(15.0, 9.2))

        # Top row: Phase-Gated Steering & Composition (TRM left, LDT-Clean right)
        phase_labels = {
            "S0_baseline": "S0 Base",
            "S1_naive_early15": "S1 Naive\n(step 15)",
            "S2_protected_early15": "S2 Prot\n(step 15)",
            "S2_protected_late100": "S2 Prot\n(step 100)",
            "S2_ctrl_rot_late100": "S2c Sham\n(step 100)",
            "S2_protected_late100_lowg": "S2 Prot\ng=0.10@100",
            "S3a_svd_late100": "S3a SVD\n(step 100)",
            "S7_late_svd_plus_protected": "S7 SVD+S2\n(step 100)",
            "S7_late_protected_plus_v2c": "S7 S2+v2c\n(step 100)",
        }
        for c, arch in enumerate(("trm", "ldt")):
            ax = axes[0, c]
            comp = c3.get("composition", {}).get(arch, {})
            if comp:
                keys = list(comp.keys())
                xi = np.arange(len(keys))
                bw = 0.27
                d4 = [comp[k]["exact_d4_mean"] for k in keys]
                d8 = [comp[k]["exact_d8_mean"] for k in keys]
                d12 = [comp[k]["exact_d12_mean"] for k in keys]
                ax.bar(xi - bw, d4, bw, label="S=4", color="#2563EB", alpha=0.88)
                ax.bar(xi, d8, bw, label="S=8", color="#7C3AED", alpha=0.84)
                ax.bar(xi + bw, d12, bw, label="S=12", color="#059669", alpha=0.82)
                ax.axhline(comp["S0_baseline"]["exact_d8_mean"], color="#5B21B6", ls=":", lw=1.2, alpha=0.7)
                ax.set_xticks(xi)
                ax.set_xticklabels([phase_labels.get(k, k) for k in keys], fontsize=7.6, rotation=18, ha="right")
                ax.set_ylim(0.0, 1.02)
                ax.set_ylabel("Exact Solve Rate")
                arch_lbl = "LDT-Clean" if arch == "ldt" else "TRM"
                ax.set_title(f"Campaign 3B: Phase-Gated Steering & Composition — {arch_lbl} (n=6)", fontsize=10, fontweight="bold")
                ax.grid(axis="y", alpha=0.25)
                if c == 1:
                    ax.legend(fontsize=8.2, loc="lower right")

        # Bottom-left: Adaptive Curriculum (TF-02E) TRM vs LDT-Clean
        ax = axes[1, 0]
        adapt = c3.get("adaptive_curriculum", {})
        c_arms = ["S0_baseline", "S6_bpd_adaptive_curr", "S6_ctrl_loss_adaptive", "S6_ctrl_shuffled_sched"]
        c_lbls = ["S0 Uniform", "S6 BPD Adaptive\n(z_excess>=0.35)", "S6c Loss Adaptive", "S6c Shuffled\nExact-Multiset"]
        xi = np.arange(len(c_arms))
        bw = 0.34
        if "trm" in adapt and "ldt" in adapt:
            trm_d8 = [adapt["trm"][a]["exact_d8_mean"] for a in c_arms]
            trm_sd = [adapt["trm"][a]["exact_d8_sd"] for a in c_arms]
            ldt_d8 = [adapt["ldt"][a]["exact_d8_mean"] for a in c_arms]
            ldt_sd = [adapt["ldt"][a]["exact_d8_sd"] for a in c_arms]
            ax.bar(xi - bw / 2, trm_d8, bw, yerr=trm_sd, capsize=3, label="TRM (S=8 Exact)", color="#2563EB", alpha=0.88)
            ax.bar(xi + bw / 2, ldt_d8, bw, yerr=ldt_sd, capsize=3, label="LDT-Clean (S=8 Exact)", color="#059669", alpha=0.86)
            ax.set_xticks(xi)
            ax.set_xticklabels(c_lbls, fontsize=8.3)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Unseen S=8 Exact Solve Rate")
            ax.set_title("Campaign 3A: Closed-Loop BPD Adaptive Curriculum (n=6)", fontsize=10, fontweight="bold")
            ax.legend(fontsize=8.3)
            ax.grid(axis="y", alpha=0.25)

        # Bottom-right: 5M-Parameter GPU Scale Check (TRM-5M vs LDT-Clean-5M)
        ax = axes[1, 1]
        sc = c3.get("scale_check_5m", {})
        s_arms = ["S0_baseline", "S1_naive_early15", "S2_protected_early15", "S2_protected_late100", "S3a_svd_late100_r16"]
        s_lbls = ["S0 Base", "S1 Naive\n(step 15)", "S2 Prot\n(step 15)", "S2 Prot\n(step 100)", "S3a SVD r16\n(step 100)"]
        xi = np.arange(len(s_arms))
        bw = 0.34
        if "trm" in sc and "ldt" in sc:
            trm_5m = [sc["trm"][a]["exact_d8_mean"] for a in s_arms if a in sc["trm"]]
            trm_5m_sd = [sc["trm"][a]["exact_d8_sd"] for a in s_arms if a in sc["trm"]]
            ldt_5m = [sc["ldt"][a]["exact_d8_mean"] for a in s_arms if a in sc["ldt"]]
            ldt_5m_sd = [sc["ldt"][a]["exact_d8_sd"] for a in s_arms if a in sc["ldt"]]
            ax.bar(xi - bw / 2, trm_5m, bw, yerr=trm_5m_sd, capsize=3, label="TRM-5M (d=448, S=8)", color="#2563EB", alpha=0.88)
            ax.bar(xi + bw / 2, ldt_5m, bw, yerr=ldt_5m_sd, capsize=3, label="LDT-Clean-5M (d=448, S=8)", color="#059669", alpha=0.86)
            ax.set_xticks(xi)
            ax.set_xticklabels(s_lbls, fontsize=8.3)
            ax.set_ylim(0.0, 1.05)
            ax.set_ylabel("Unseen S=8 Exact Solve Rate")
            ax.set_title("Campaign 3C: ~5M-Param GPU Scale Check (n=3)", fontsize=10, fontweight="bold")
            ax.legend(fontsize=8.3)
            ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()
        p6 = fig_dir / "fig6_campaign3_phase_gated_adaptive_5m.png"
        fig.savefig(p6, dpi=170)
        plt.close(fig)
        generated.append(str(p6))

    # Figure 7: Campaign 3D — Causal Proof of LDT Integrator Overwrite Destabilization (445K & 5.03M)
    c3d_path = out_dir / "campaign3d_ldt_membrane_invariance.json"
    if c3d_path.exists():
        c3d = json.loads(c3d_path.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7))
        arm_keys = ["S0_baseline", "S2_late100_z_plus_loga", "S2_late100_z_only", "S2_late100_z_only_lowg"]
        arm_lbls = ["S0 Baseline", "S2 Late100\nz+log_a (g=0.25)", "S2 Late100\nz-only (g=0.25)", "S2 Late100\nz-only (g=0.10)"]
        for idx, (skey, stitle) in enumerate([("scale_445k", "LDT-Clean 445K (n=6 roots)"), ("scale_5m", "LDT-Clean 5.03M (n=3 roots)")]):
            ax = axes[idx]
            ax2 = ax.twinx()
            block = c3d[skey]
            xi = np.arange(len(arm_keys))
            bw = 0.26
            d4 = [block[k]["exact_d4_mean"] for k in arm_keys]
            d8 = [block[k]["exact_d8_mean"] for k in arm_keys]
            d12 = [block[k]["exact_d12_mean"] for k in arm_keys]
            c37 = [block[k]["bpd"]["z_cos_p3_p7_mean"] for k in arm_keys]
            b1 = ax.bar(xi - bw, d4, bw, label="S=4 Exact", color="#2563EB", alpha=0.88)
            b2 = ax.bar(xi, d8, bw, label="S=8 Unseen", color="#7C3AED", alpha=0.84)
            b3 = ax.bar(xi + bw, d12, bw, label="S=12 Unseen", color="#059669", alpha=0.84)
            l1 = ax2.plot(xi, c37, color="#DC2626", marker="D", lw=2.3, ms=7, label="Cross-Depth cos(p3,p7)")
            ax.set_xticks(xi)
            ax.set_xticklabels(arm_lbls, fontsize=8.4)
            ax.set_ylim(0.0, 1.05)
            ax2.set_ylim(0.50, 1.03)
            ax.set_ylabel("Exact Solve Rate")
            ax2.set_ylabel("Cross-Depth Subspace Cosine c37", color="#B91C1C")
            ax2.tick_params(axis="y", labelcolor="#B91C1C")
            ax.set_title(f"Campaign 3D: {stitle}", fontsize=10.5, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)
            if idx == 0:
                ax.legend([b1, b2, b3, l1[0]], ["S=4", "S=8", "S=12", "cos(p3,p7)"], loc="lower left", fontsize=8.2)
        plt.tight_layout()
        p7 = fig_dir / "fig7_ldt_integrator_overwrite_ablation.png"
        fig.savefig(p7, dpi=170)
        plt.close(fig)
        generated.append(str(p7))

    return generated
