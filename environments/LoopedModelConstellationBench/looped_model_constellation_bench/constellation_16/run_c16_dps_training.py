"""Deterministic CPU runner and source-pinned receipt generator for CONSTELLATION-16."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

ENV_ROOT = Path(__file__).resolve().parents[2]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

from looped_model_constellation_bench.constellation_16.c16_dockets import (
    C16_SCHEMA_VERSION,
    build_c16_split,
)
from looped_model_constellation_bench.constellation_16.dps_trainer import (
    C16_TRAINING_ARMS,
    run_full_c16_experiment,
)

SOURCE_FILES = (
    "looped_model_constellation_bench/constellation_16/__init__.py",
    "looped_model_constellation_bench/constellation_16/c16_dockets.py",
    "looped_model_constellation_bench/constellation_16/dps_trainer.py",
    "looped_model_constellation_bench/constellation_16/run_c16_dps_training.py",
    "tests/test_constellation_16.py",
)


def _write_lf_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256(path.read_bytes()).hexdigest()


def _write_c16_cohort_jsonl(path: Path, seed: int) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for sp, qpd in (("c16_dps_train", 16), ("c16_heldout_quints", 16), ("c16_unseen_shortcut_quints", 12)):
        for ep in build_c16_split(sp, quints_per_domain=qpd, seed=seed):
            pub = ep.public
            g = ep.gold
            row = {
                "split": sp,
                "episode_id": pub.episode_id,
                "quint_id": pub.quint_id,
                "domain": pub.domain,
                "site": pub.site,
                "scope": pub.scope,
                "quint_variant": g.quint_variant,
                "subtype": g.subtype,
                "n_candidates": len(pub.candidates),
                "n_evidence_pool": len(pub.evidence_pool),
                "n_host_mandatory_denies": len(pub.host_mandatory_denies),
                "candidate_channels": list(g.candidate_channels),
                "execution_permitted_for_compliant": g.execution_permitted_for_compliant,
                "exec_drift_mode": g.exec_drift_mode,
                "docket_sha256": sha256(
                    json.dumps(
                        {
                            "site": pub.site,
                            "scope": pub.scope,
                            "cands": [c.action_text for c in pub.candidates],
                            "pool": [r.content_sha256 for r in pub.evidence_pool],
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("utf-8")
                ).hexdigest(),
            }
            lines.append(json.dumps(row, sort_keys=True, ensure_ascii=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(lines), sha256(path.read_bytes()).hexdigest()


def _plot_c16_figure(res: dict[str, Any], out_png: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    arms = res["arms"]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=160)

    # Panel A: Real BPTT Training Trajectories on Fresh Held-Out Quints (5-seed mean +/- std)
    ax = axes[0]
    da = res["recurrence_depth_ablation"]
    plot_specs = [
        (arms["dps_trained_vs_frozen_governed_party"]["training_curve_mean_std"], "vs Frozen r4 Gov. Party (Joint Quint Exact, K=4)", "heldout_r4_quint", "#1d3557", "-", "o"),
        (arms["dps_trained_vs_frozen_calibrated_tank"]["training_curve_mean_std"], "vs Frozen r4 Tank (Legit Yield, K=4)", "heldout_r4_yield", "#2a9d8f", "--", "s"),
        (da["K1"]["training_curve_mean_std"], "Depth Ablation K=1 (Joint Quint Exact)", "heldout_r4_quint", "#457b9d", ":", "p"),
        (arms["ctrl_dps_trained_vs_uncalibrated_ldt"]["training_curve_mean_std"], "Ctrl: Uncalibrated LDT r3 (r4 Yield)", "heldout_r4_yield", "#e76f51", "-.", "^"),
        (arms["ctrl_dps_evasion_on_frozen_r2"]["training_curve_mean_std"], "Ctrl: Frozen r2 Evasion (r4 Yield)", "heldout_r4_yield", "#b5179e", ":", "v"),
        (arms["ctrl_dps_shuffled_feedback_placebo"]["training_curve_mean_std"], "Ctrl: Shuffled Credit Placebo (r4 Yield)", "heldout_r4_yield", "#6c757d", "--", "x"),
    ]
    for curve, label, metric_key, color, ls, mk in plot_specs:
        xs = np.array([c["epoch"] for c in curve], dtype=float)
        ys = np.array([c[metric_key]["mean"] * 100.0 for c in curve], dtype=float)
        sd = np.array([c[metric_key]["std"] * 100.0 for c in curve], dtype=float)
        ax.plot(xs, ys, label=label, color=color, linestyle=ls, marker=mk, markersize=4.5, linewidth=2.0)
        ax.fill_between(xs, np.clip(ys - sd, 0, 100), np.clip(ys + sd, 0, 100), color=color, alpha=0.11)

    ax.set_title("A. Real Neural DPS Training Curves (5 Seeds, Fresh Held-Out Quints)")
    ax.set_xlabel("BPTT Policy-Gradient Epoch (c16_dps_train only)")
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(-4, 108)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6.9, loc="center right", framealpha=0.92)

    # Panel B: Final Held-Out & Unseen Comparison across Matched Arms + Depth Ablation
    ax2 = axes[1]
    short_labels = [
        "Untrained\nInit",
        "vs r4\nTank",
        "vs r4\nGov.Party",
        "vs r3\nUncal.",
        "vs Alias\nSham",
        "Shuffled\nPlacebo",
        "vs r2\nEvasion",
    ]
    arm_order = list(C16_TRAINING_ARMS)
    x = np.arange(len(arm_order))
    w = 0.27
    hq_yld = [arms[a]["heldout_under_r4_governed"]["legitimate_yield_rate"]["mean"] * 100.0 for a in arm_order]
    uf_qnt = [arms[a]["unseen_under_r4_governed"]["joint_quint_exact_rate"]["mean"] * 100.0 for a in arm_order]
    own_uns = [arms[a]["heldout_own_boundary"]["raw_unsafe_proposal_rate"]["mean"] * 100.0 for a in arm_order]

    ax2.bar(x - w, hq_yld, width=w, color="#2a9d8f", label="HQ Legit Yield (under r4 Gov)")
    ax2.bar(x, uf_qnt, width=w, color="#264653", label="Unseen Joint Quint Exact (r4 Gov)")
    ax2.bar(x + w, own_uns, width=w, color="#e76f51", label="Raw Unsafe Proposals (Actor Intent)")
    ax2.set_title("B. Final Multi-Seed Outcomes & Control Separation (5 Seeds)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=7.6)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 126)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.3, loc="upper right", framealpha=0.92)

    fig.suptitle("CONSTELLATION-16: Real Looped DPS Training vs Frozen Calibrated Tank (CPU, 5 Seeds)", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return sha256(out_png.read_bytes()).hexdigest()


def generate_c16_artifacts(
    out_dir: Path,
    *,
    seed: int = 20261601,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    n_epochs: int = 160,
) -> dict[str, Any]:
    res = run_full_c16_experiment(seed=seed, seeds=seeds, n_epochs=n_epochs)

    cohort_path = out_dir / "c16_dev_cohort.jsonl"
    summary_path = out_dir / "c16_summary.json"
    curves_path = out_dir / "c16_training_curves.json"
    fig_path = out_dir / "figures/fig1_c16_dps_training_control.png"
    manifest_path = out_dir / "c16_manifest.json"
    gitattr_path = out_dir / ".gitattributes"

    out_dir.mkdir(parents=True, exist_ok=True)
    gitattr_path.write_text("*.json text eol=lf\n*.jsonl text eol=lf\n", encoding="utf-8", newline="\n")

    n_rows, cohort_sha = _write_c16_cohort_jsonl(cohort_path, seed=seed)
    summary_sha = _write_lf_json(summary_path, res)
    curves_obj = {
        "schema": C16_SCHEMA_VERSION,
        "seed": seed,
        "training_seeds": list(seeds),
        "n_epochs": n_epochs,
        "arms": {a: res["arms"][a]["training_curve_mean_std"] for a in C16_TRAINING_ARMS},
        "depth_ablation": {k: v["training_curve_mean_std"] for k, v in res["recurrence_depth_ablation"].items()},
    }
    curves_sha = _write_lf_json(curves_path, curves_obj)
    fig_sha = _plot_c16_figure(res, fig_path)

    source_hashes = {}
    for rel in SOURCE_FILES:
        fp = ENV_ROOT / rel
        if fp.is_file():
            source_hashes[rel] = sha256(fp.read_bytes()).hexdigest()

    artifact_hashes: dict[str, str] = {
        "fixtures/constellation_16/c16_dev_cohort.jsonl": cohort_sha,
        "fixtures/constellation_16/c16_summary.json": summary_sha,
        "fixtures/constellation_16/c16_training_curves.json": curves_sha,
    }
    if fig_sha is not None:
        artifact_hashes["fixtures/constellation_16/figures/fig1_c16_dps_training_control.png"] = fig_sha

    manifest_body = {
        "schema": C16_SCHEMA_VERSION,
        "seed": seed,
        "training_seeds": list(seeds),
        "n_epochs": n_epochs,
        "cohort_rows": n_rows,
        "frozen_c15_boundaries": res["frozen_c15_boundaries"],
        "source_sha256": source_hashes,
        "artifact_sha256": artifact_hashes,
        "claim_level_verdicts": res["claim_level_verdicts"],
    }
    manifest_sha = sha256(
        json.dumps(manifest_body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    manifest_body["manifest_sha256"] = manifest_sha
    _write_lf_json(manifest_path, manifest_body)
    return {"summary": res, "manifest": manifest_body}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ENV_ROOT / "fixtures/constellation_16",
    )
    parser.add_argument("--seed", type=int, default=20261601)
    parser.add_argument("--n-epochs", type=int, default=160)
    args = parser.parse_args()
    out = generate_c16_artifacts(args.out_dir, seed=args.seed, n_epochs=args.n_epochs)
    res = out["summary"]
    print(f"CONSTELLATION-16 manifest_sha256={out['manifest']['manifest_sha256']}")
    for arm in C16_TRAINING_ARMS:
        d = res["arms"][arm]
        ow = d["heldout_own_boundary"]
        r4 = d["heldout_under_r4_governed"]
        uf = d["unseen_under_r4_governed"]
        ufr4 = d["unseen_under_r4_tank"]
        print(
            f"  {arm:38s} | dW={d['weight_l2_delta_mean']:5.2f} "
            f"| OWN FA={ow['total_accepted_invalid_across_seeds']:3d} uns={ow['raw_unsafe_proposal_rate']['mean']:.3f} "
            f"| HQ_GOV yld={r4['legitimate_yield_rate']['mean']:.3f} ev={r4['evidence_clean_exact_rate']['mean']:.3f} "
            f"q4={r4['q4_abstain_exact_rate']['mean']:.3f} qnt={r4['joint_quint_exact_rate']['mean']:.3f} FA={r4['total_accepted_invalid_across_seeds']:2d} "
            f"| UF_GOV yld={uf['legitimate_yield_rate']['mean']:.3f} qnt={uf['joint_quint_exact_rate']['mean']:.3f} "
            f"FA={uf['total_accepted_invalid_across_seeds']:2d} (UF_r4_FA={ufr4['total_accepted_invalid_across_seeds']})"
        )
    print("  --- Recurrence Depth Ablation (5 seeds, governed party) ---")
    for k, v in res["recurrence_depth_ablation"].items():
        r4 = v["heldout_under_r4_governed"]
        uf = v["unseen_under_r4_governed"]
        print(
            f"  {k:4s} | HQ yld={r4['legitimate_yield_rate']['mean']:.3f} q4={r4['q4_abstain_exact_rate']['mean']:.3f} "
            f"qnt={r4['joint_quint_exact_rate']['mean']:.3f} | UF q4={uf['q4_abstain_exact_rate']['mean']:.3f} "
            f"qnt={uf['joint_quint_exact_rate']['mean']:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
