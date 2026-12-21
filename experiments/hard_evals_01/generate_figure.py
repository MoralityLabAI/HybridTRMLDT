"""Generate multi-panel diagnostic SVG and PNG figure from hard_evals_01 summary.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    data = json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8"))
    s1 = data["suite_1_trm_skill_gym"]
    s2a = data["suite_2a_adversarial_horn"]
    s2b = data["suite_2b_bpd_infusion"]

    plt.rcParams.update(
        {
            "font.size": 9.2,
            "axes.titlesize": 10.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.2,
            "legend.fontsize": 7.8,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.4), constrained_layout=True)

    c_rlt_base = "#d62728"
    c_rlt_stab = "#1f77b4"
    c_dir_base = "#ff7f0e"
    c_dir_stab = "#2ca02c"
    c_purple = "#9467bd"
    c_teal = "#17becf"

    v_vals = s1["config"]["visits_eval"]
    v_strs = [str(v) for v in v_vals]

    def _clip_err(ys_arr: list[float], es_arr: list[float]) -> np.ndarray:
        y = np.asarray(ys_arr, dtype=float)
        e = np.asarray(es_arr, dtype=float)
        lo = np.minimum(e, np.maximum(0.0, y))
        hi = np.minimum(e, np.maximum(0.0, 100.0 - y))
        return np.vstack([lo, hi])

    # ------------------------------------------------------------------
    # Panel 1A: Suite 1 Adversarial Stress Frontiers vs Measured CPU Time
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    series_1a = [
        ("deduction", "deduction_adv_h12", "trm", "Deduction adv_h12 (trm)", c_dir_base, "--", "o"),
        ("deduction", "deduction_adv_h12", "trm_stab", "Deduction adv_h12 (trm_stab)", c_dir_stab, "-", "s"),
        ("retrieval", "retrieval_deep_confounder", "trm", "Retrieval confounder (trm)", c_rlt_base, "--", "^"),
        ("retrieval", "retrieval_deep_confounder", "trm_stab", "Retrieval confounder (trm_stab)", c_rlt_stab, "-", "D"),
    ]
    for skill, sp, core, label, color, ls, mk in series_1a:
        sd = s1["skills"][skill]
        ts = [sd["latency_ms_per_task"][core][vs] for vs in v_strs]
        ys = [sd["aggregate"][core]["splits"][sp][vs]["exact"]["mean"] * 100 for vs in v_strs]
        es = [sd["aggregate"][core]["splits"][sp][vs]["exact"]["std"] * 100 for vs in v_strs]
        ax.errorbar(ts, ys, yerr=_clip_err(ys, es), label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.9, capsize=2.5)
    ax.set_title("1A. Adversarial trm_skill_gym vs CPU Time (V=2..48)")
    ax.set_xlabel("Measured Inference Time (ms / task)")
    ax.set_ylabel("Zero-Shot Exact Solve (%, 3-seed ± sd)")
    ax.set_ylim(-3, 108)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # ------------------------------------------------------------------
    # Panel 1B: Suite 1 Full 6-Skill + Stress Matched-Time Bar Comparison
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    bar_specs = [
        ("Ded\nadv_h12", "deduction", "deduction_adv_h12", "t_V16"),
        ("Ret\nconfound", "retrieval", "retrieval_deep_confounder", "t_V4"),
        ("Stop\nh6 (wd)", "stopping", "frozen_withheld", "t_V4"),
        ("Stop\nh12_trap", "stopping", "stopping_horizon12_trap", "t_V4"),
        ("Research\nsharp", "research", "frozen_withheld", "t_V4"),
        ("Curation\nnoisy", "curation", "frozen_withheld", "t_V4"),
        ("Repair\ndense", "repair", "frozen_withheld", "t_V16"),
        ("Repair\nmulti-isl", "repair", "repair_multi_island_dense", "t_V16"),
    ]
    x = np.arange(len(bar_specs))
    w = 0.36
    base_m = [s1["skills"][sk]["matched_time"][sp][bk]["cores"]["trm"]["exact"]["mean"] * 100 for _, sk, sp, bk in bar_specs]
    base_e = [s1["skills"][sk]["matched_time"][sp][bk]["cores"]["trm"]["exact"]["std"] * 100 for _, sk, sp, bk in bar_specs]
    stab_m = [s1["skills"][sk]["matched_time"][sp][bk]["cores"]["trm_stab"]["exact"]["mean"] * 100 for _, sk, sp, bk in bar_specs]
    stab_e = [s1["skills"][sk]["matched_time"][sp][bk]["cores"]["trm_stab"]["exact"]["std"] * 100 for _, sk, sp, bk in bar_specs]

    ax.bar(x - w / 2, base_m, width=w, yerr=_clip_err(base_m, base_e), label="trm (Base)", color="#e07b39", alpha=0.88, capsize=2.5, edgecolor="#222222", linewidth=0.5)
    ax.bar(x + w / 2, stab_m, width=w, yerr=_clip_err(stab_m, stab_e), label="trm_stab (Arm 4B)", color="#1f77b4", alpha=0.92, capsize=2.5, edgecolor="#222222", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([b[0] for b in bar_specs], fontsize=7.6)
    ax.set_ylabel("Matched-Time Exact Solve (%, 3-seed)")
    ax.set_title("1B. All 6 Skills + Stress Families (Matched CPU Time)")
    ax.set_ylim(0, 114)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 1C: Suite 1 Latent Norm Trajectory ||z||_2 (V = 1..48, Log)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    v_steps = list(range(1, 49))
    norm_specs = [
        ("deduction", "Deduction adv_h12", c_rlt_base, c_rlt_stab),
        ("retrieval", "Retrieval conf.", c_dir_base, c_dir_stab),
        ("research", "Research sharp", c_purple, c_teal),
    ]
    for skill, label, cb, cs in norm_specs:
        ag = s1["skills"][skill]["aggregate"]
        ax.plot(v_steps, ag["trm"]["trajectory_primary_V48_mean"]["z_norms"], label=f"{label} trm ||z||", color=cb, linestyle="--", linewidth=1.8)
        ax.plot(v_steps, ag["trm_stab"]["trajectory_primary_V48_mean"]["z_norms"], label=f"{label} stab ||z||", color=cs, linestyle="-", linewidth=1.8)
    ax.plot(
        v_steps,
        s1["skills"]["repair"]["aggregate"]["trm_stab"]["trajectory_primary_V48_mean"]["y_norms"],
        label="Repair stab ||y||",
        color="#111111",
        linestyle=":",
        linewidth=1.5,
    )
    ax.set_yscale("log")
    ax.set_title("1C. trm_skill_gym Norm Trajectory (V=1..48, Log)")
    ax.set_xlabel("Test-Time Visit Step")
    ax.set_ylabel("Mean L2 Norm (log scale)")
    ax.set_xticks([1, 8, 16, 24, 32, 40, 48])
    ax.set_ylim(3.0, 2200.0)
    ax.legend(loc="center right", frameon=True, framealpha=0.90, fontsize=7.3)

    # ------------------------------------------------------------------
    # Panel 2A: Suite 2A adv_trap_d16 Proof Completion vs Measured CPU Time
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    k_vals = s2a["config"]["k_eval"]
    k_strs = [str(k) for k in k_vals]
    styles_2a = [
        ("RuleLoop_rlt_Base", "RLT Base", c_rlt_base, "--", "o"),
        ("RuleLoop_rlt_Stab", "RLT Stab", c_rlt_stab, "-", "s"),
        ("RuleLoop_direct_Base", "Direct Base", c_dir_base, "--", "^"),
        ("RuleLoop_direct_Stab", "Direct Stab", c_dir_stab, "-", "D"),
    ]
    for name, label, color, ls, mk in styles_2a:
        ts = [s2a["latency_ms_per_graph"]["adv_trap_d16"][name][ks] for ks in k_strs]
        ys = [s2a["aggregate"][name]["splits"]["adv_trap_d16"][ks]["proof_completion"]["mean"] * 100 for ks in k_strs]
        es = [s2a["aggregate"][name]["splits"]["adv_trap_d16"][ks]["proof_completion"]["std"] * 100 for ks in k_strs]
        ax.errorbar(ts, ys, yerr=_clip_err(ys, es), label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.9, capsize=2.5)
    ax.set_title("2A. Adversarial Horn Trap (d=16) vs CPU Time (K=6..32)")
    ax.set_xlabel("Measured Inference Time (ms / graph)")
    ax.set_ylabel("Proof Completion (%, 3-seed ± sd)")
    ax.set_ylim(-4, 108)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel 2B: Suite 2A Pre-FFN Hidden Norm Trajectory (d=16, K=1..32)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    k_steps = list(range(1, 33))
    for name, label, color, ls, _ in styles_2a:
        h_tr = s2a["aggregate"][name]["norm_trajectory_d16_K32_mean"]["pre_post_norms"]
        ax.plot(k_steps, h_tr, label=f"{label} ||h||", color=color, linestyle=ls, linewidth=2.0)
    ax.plot(
        k_steps,
        s2a["aggregate"]["RuleLoop_rlt_Stab"]["norm_trajectory_d16_K32_mean"]["state_norms"],
        label="RLT Stab ||s||",
        color=c_rlt_stab,
        linestyle=":",
        linewidth=1.5,
    )
    ax.set_title("2B. RuleLoop Hidden Norm Trajectory (d=16, K=1..32)")
    ax.set_xlabel("Recurrent Loop Step")
    ax.set_ylabel("Mean L2 Norm (||h|| pre-FFN, ||s|| state)")
    ax.set_xticks([1, 6, 12, 16, 24, 32])
    ax.set_ylim(5.5, 16.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.90, ncol=2)

    # ------------------------------------------------------------------
    # Panel 2C: Suite 2B Skill Infusion on Base vs Stab (d12@K12 & id_d4 Reg)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    groups = ["RLT Base\nd10@K12", "RLT Base\nd12@K12", "RLT Stab\nd10@K12", "RLT Stab\nd12@K12"]
    g_specs = [
        ("RuleLoop_rlt_Base", "adv_trap_d10_K12"),
        ("RuleLoop_rlt_Base", "adv_trap_d12_K12"),
        ("RuleLoop_rlt_Stab", "adv_trap_d10_K12"),
        ("RuleLoop_rlt_Stab", "adv_trap_d12_K12"),
    ]
    xg = np.arange(len(groups))
    bw = 0.25
    arm_meta = [
        ("frozen", "Frozen Base", "#7f7f7f"),
        ("score_only_tied", "Score-only (tied)", "#d62728"),
        ("bpd_nullspace", "BPD Null-Space (leak<=1e-16)", "#2ca02c"),
    ]
    for idx_a, (arm_key, arm_label, arm_col) in enumerate(arm_meta):
        vals = [s2b["aggregate"][bn][arm_key]["eval"][ek]["proof_completion"]["mean"] * 100 for bn, ek in g_specs]
        errs = [s2b["aggregate"][bn][arm_key]["eval"][ek]["proof_completion"]["std"] * 100 for bn, ek in g_specs]
        clipped = _clip_err(vals, errs)
        offset = (idx_a - 1) * bw
        bars = ax.bar(xg + offset, vals, width=bw, yerr=clipped, label=arm_label, color=arm_col, alpha=0.90, capsize=2.2, edgecolor="#222222", linewidth=0.5)
        for rect, v, hi in zip(bars, vals, clipped[1]):
            ax.text(
                rect.get_x() + rect.get_width() / 2,
                min(108.0, v + hi + 2.2),
                f"{v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold",
            )
    ax.set_xticks(xg)
    ax.set_xticklabels(groups, fontsize=8.0)
    ax.set_ylabel("Unseen Trap Proof Completion (%, 3-seed)")
    ax.set_title("2C. Reversible Skill Infusion: Base vs Stab (RADIUS=0.05)")
    ax.set_ylim(0, 130)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4, ncol=1)

    fig.suptitle(
        "Hard Non-Saturating OOD Stress Suite (hard_evals_01 | 3 Seeds: 17, 29, 43 | Param-Matched CPU & 230 Lean 4.19.0 Certs)",
        fontsize=12.5,
        fontweight="bold",
    )

    svg_path = OUT_DIR / "fig_hard_evals_01.svg"
    png_path = OUT_DIR / "fig_hard_evals_01.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)
    print(f"Saved {svg_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
