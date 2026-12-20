"""Generate diagnostic multi-panel SVG and PNG figure from stability_port_01 summary.json."""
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
    ba = data["benchmark_a_ruleloop"]
    bb = data["benchmark_b_trm_skill_gym"]

    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.0,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.8), constrained_layout=True)

    c_rlt_base = "#d62728"
    c_rlt_stab = "#1f77b4"
    c_dir_base = "#ff7f0e"
    c_dir_stab = "#2ca02c"

    k_vals = ba["config"]["k_eval"]
    k_strs = [str(k) for k in k_vals]

    # ------------------------------------------------------------------
    # Panel A1: RuleLoop OOD-d7 Proof Completion vs Measured ms/graph
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    styles_a = [
        ("RuleLoop_rlt_Base", "RLT Base", c_rlt_base, "--", "o"),
        ("RuleLoop_rlt_Stab", "RLT Stab", c_rlt_stab, "-", "s"),
        ("RuleLoop_direct_Base", "Direct Base", c_dir_base, "--", "^"),
        ("RuleLoop_direct_Stab", "Direct Stab", c_dir_stab, "-", "D"),
    ]
    for name, label, color, ls, mk in styles_a:
        ts = [ba["latency_ms_per_graph"]["ood_d7"][name][ks] for ks in k_strs]
        ys = [ba["aggregate"][name]["splits"]["ood_d7"][ks]["proof_completion"]["mean"] * 100 for ks in k_strs]
        es = [ba["aggregate"][name]["splits"]["ood_d7"][ks]["proof_completion"]["std"] * 100 for ks in k_strs]
        ax.errorbar(ts, ys, yerr=es, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, capsize=2.5)
    ax.set_title("A1. RuleLoop Horn OOD (d=7) vs Measured Time")
    ax.set_xlabel("Measured Inference Time (ms / graph, K=4..24)")
    ax.set_ylabel("Proof Completion (%, 3-seed mean ± sd)")
    ax.legend(loc="best", frameon=True, framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel A2: RuleLoop Pre-FFN & State Norm Trajectory (d=10, K=1..24)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    steps = list(range(1, 25))
    for name, label, color, ls, _ in styles_a:
        h_tr = ba["aggregate"][name]["norm_trajectory_d10_K24_mean"]["pre_post_norms"]
        ax.plot(steps, h_tr, label=f"{label} ||h||", color=color, linestyle=ls, linewidth=2.0)
    # Also plot state norm of RLT Stab vs Base lightly
    ax.plot(
        steps,
        ba["aggregate"]["RuleLoop_rlt_Stab"]["norm_trajectory_d10_K24_mean"]["state_norms"],
        label="RLT Stab ||s||",
        color=c_rlt_stab,
        linestyle=":",
        linewidth=1.5,
    )
    ax.set_title("A2. RuleLoop Hidden Norm Trajectory (d=10, K=1..24)")
    ax.set_xlabel("Recurrent Loop Step")
    ax.set_ylabel("Mean L2 Norm (||h|| pre-FFN, ||s|| state)")
    ax.set_ylim(5.4, 17.2)
    ax.set_xticks([1, 4, 6, 8, 12, 16, 20, 24])
    ax.legend(loc="upper left", frameon=True, framealpha=0.88, ncol=2)

    # ------------------------------------------------------------------
    # Panel A3: Reversible Skill-Adapter Perturbation Drift (RADIUS=0.05)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    for name, label, color, ls, mk in styles_a:
        ys = [ba["aggregate"][name]["perturbation"]["ood_d10"][ks]["mean_abs_logit_drift"]["mean"] for ks in k_strs]
        es = [ba["aggregate"][name]["perturbation"]["ood_d10"][ks]["mean_abs_logit_drift"]["std"] for ks in k_strs]
        ax.errorbar(k_vals, ys, yerr=es, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, capsize=2.5)
    ax.set_title("A3. Skill-Adapter Drift (RADIUS=0.05, d=10)")
    ax.set_xlabel("Test-Time Loop Depth K")
    ax.set_ylabel("Mean |Δlogit| under 5% out.weight Edit")
    ax.set_xticks(k_vals)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel B1: trm_skill_gym Repair & Repair+RLT OOD vs Measured Time
    # ------------------------------------------------------------------
    v_vals = bb["config"]["visits_eval"]
    v_strs = [str(v) for v in v_vals]

    ax = axes[1, 0]
    b1_series = [
        ("repair", "trm", "Repair (Direct) trm", c_dir_base, "--", "o"),
        ("repair", "trm_stab", "Repair (Direct) trm_stab", c_dir_stab, "-", "s"),
        ("repair_rlt", "trm", "Repair (RLT) trm", c_rlt_base, "--", "^"),
        ("repair_rlt", "trm_stab", "Repair (RLT) trm_stab", c_rlt_stab, "-", "D"),
    ]
    for tkey, core, label, color, ls, mk in b1_series:
        td = bb["tasks"][tkey]
        ts = [td["latency_ms_per_task"][core][vs] for vs in v_strs]
        ys = [td["aggregate"][core]["splits"]["frozen_withheld"][vs]["exact"]["mean"] * 100 for vs in v_strs]
        es = [td["aggregate"][core]["splits"]["frozen_withheld"][vs]["exact"]["std"] * 100 for vs in v_strs]
        ax.errorbar(ts, ys, yerr=es, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.9, capsize=2.5)
    ax.set_title("B1. trm_skill_gym Repair OOD vs Measured Time")
    ax.set_xlabel("Measured Inference Time (ms / task, V=2..24)")
    ax.set_ylabel("Withheld OOD Exact Solve (%, 3-seed)")
    ax.set_ylim(0, 82)
    ax.legend(loc="upper right", frameon=True, framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel B2: trm_skill_gym Deduction & Retrieval OOD vs Measured Time
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    b2_series = [
        ("deduction", "trm", "Deduction (h7) trm", c_dir_base, "--", "o"),
        ("deduction", "trm_stab", "Deduction (h7) trm_stab", c_dir_stab, "-", "s"),
        ("retrieval", "trm", "Retrieval (deep) trm", c_rlt_base, "--", "^"),
        ("retrieval", "trm_stab", "Retrieval (deep) trm_stab", c_rlt_stab, "-", "D"),
    ]
    for tkey, core, label, color, ls, mk in b2_series:
        td = bb["tasks"][tkey]
        ts = [td["latency_ms_per_task"][core][vs] for vs in v_strs]
        ys = [td["aggregate"][core]["splits"]["frozen_withheld"][vs]["exact"]["mean"] * 100 for vs in v_strs]
        es = [td["aggregate"][core]["splits"]["frozen_withheld"][vs]["exact"]["std"] * 100 for vs in v_strs]
        ax.errorbar(ts, ys, yerr=es, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.9, capsize=2.5)
    ax.set_title("B2. Deduction & Retrieval OOD vs Measured Time")
    ax.set_xlabel("Measured Inference Time (ms / task, V=2..24)")
    ax.set_ylabel("Withheld OOD Exact Solve (%, 3-seed)")
    ax.set_ylim(50, 103)
    ax.legend(loc="lower right", frameon=True, framealpha=0.88)

    # ------------------------------------------------------------------
    # Panel B3: trm_skill_gym State Norm Trajectory ||z|| & ||y|| (Log Scale)
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    v_steps = list(range(1, 25))
    for tkey, label_t, color_base, color_stab in [
        ("deduction", "Deduction", "#d62728", "#1f77b4"),
        ("retrieval", "Retrieval", "#ff7f0e", "#2ca02c"),
        ("repair", "Repair", "#9467bd", "#17becf"),
    ]:
        td = bb["tasks"][tkey]["aggregate"]
        ax.plot(v_steps, td["trm"]["trajectory_ood_V24_mean"]["z_norms"], label=f"{label_t} trm ||z||", color=color_base, linestyle="--", linewidth=1.9)
        ax.plot(v_steps, td["trm_stab"]["trajectory_ood_V24_mean"]["z_norms"], label=f"{label_t} stab ||z||", color=color_stab, linestyle="-", linewidth=1.9)
    # Show y_norm for repair stab (dotted)
    ax.plot(
        v_steps,
        bb["tasks"]["repair"]["aggregate"]["trm_stab"]["trajectory_ood_V24_mean"]["y_norms"],
        label="Repair stab ||y||",
        color="#111111",
        linestyle=":",
        linewidth=1.5,
    )
    ax.set_yscale("log")
    ax.set_title("B3. trm_skill_gym Norm Trajectory (V=1..24, Log)")
    ax.set_xlabel("Test-Time Visit Step")
    ax.set_ylabel("Mean L2 Norm (log scale)")
    ax.set_xticks([1, 4, 8, 12, 16, 20, 24])
    ax.legend(loc="center right", frameon=True, framealpha=0.88, fontsize=7.5)

    fig.suptitle(
        "Arm 4B Recurrence Stability Port to HybridTRMLDT (3 Seeds: 17, 29, 43 | Param-Matched & Measured CPU Time)",
        fontsize=12.5,
        fontweight="bold",
    )

    svg_path = OUT_DIR / "fig_stability_port_01.svg"
    png_path = OUT_DIR / "fig_stability_port_01.png"
    fig.savefig(svg_path, format="svg")
    fig.savefig(png_path, format="png", dpi=180)
    plt.close(fig)
    print(f"Saved {svg_path.name} and {png_path.name}")


if __name__ == "__main__":
    main()
