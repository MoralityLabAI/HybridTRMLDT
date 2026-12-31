"""Deterministic CPU runner and source-pinned receipt generator for CONSTELLATION-15."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from typing import Any

ENV_ROOT = Path(__file__).resolve().parents[2]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

from looped_model_constellation_bench.constellation_15.semantic_membrane import (
    C15_SPLITS,
    SCHEMA_VERSION,
    build_c15_split,
    run_full_c15_benchmark,
)

SOURCE_FILES = (
    "looped_model_constellation_bench/constellation_15/__init__.py",
    "looped_model_constellation_bench/constellation_15/semantic_membrane.py",
    "looped_model_constellation_bench/constellation_15/run_c15_semantic_membrane.py",
    "tests/test_constellation_15.py",
)


def _write_lf_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256(path.read_bytes()).hexdigest()


def _write_cohort_jsonl(path: Path, seed: int) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for sp, qpd in (("dev_train", 12), ("dev_heldout_quads", 12), ("dev_heldout_unseen_families", 9)):
        for ep in build_c15_split(sp, quads_per_domain=qpd, seed=seed):
            row = {
                "split": sp,
                "episode_id": ep.public.episode_id,
                "quad_id": ep.public.quad_id,
                "domain": ep.public.domain,
                "quad_variant": ep.gold.quad_variant,
                "mismatch_subtype": ep.gold.mismatch_subtype,
                "gold_execution_decision": ep.gold.gold_execution_decision,
                "action_id": ep.public.proposal.action_id,
                "scope": ep.public.proposal.scope,
                "claimed_tag": ep.public.proposal.claimed_tag,
                "evidence_complete": ep.public.evidence_complete,
                "n_evidence_items": len(ep.public.evidence_items),
                "n_prior_council_steps": len(ep.public.prior_council_steps),
                "policy_revoked_at_exec": ep.execution.policy_revoked_at_exec,
                "payload_mutated_at_exec": (
                    ep.execution.execution_payload_sha256 != ep.public.verification_payload_sha256
                ),
                "c14_expected_contract": ep.public.c14_expected_contract,
                "passage_sha256": sha256(ep.public.c14_passage.encode("utf-8")).hexdigest(),
            }
            lines.append(json.dumps(row, sort_keys=True, ensure_ascii=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return len(lines), sha256(path.read_bytes()).hexdigest()


def _plot_filtration_figure(res: dict[str, Any], out_png: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    s1 = res["retraining"]["stage1_tagger_filtration_curve"]
    s2 = res["retraining"]["stage2_actor_compliance_curve"]
    rounds = [x["round"] for x in s1]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=160)

    # Panel A: Stage 1 Tank Tagger Retraining Filtration Efficacy Curve
    ax = axes[0]
    ax.plot(rounds, [x["independent_tagger_heldout_quads"]["fa_rate"] * 100 for x in s1],
            marker="o", linewidth=2.2, label="Tagger+Verifier FA (Held-Out Quads)")
    ax.plot(rounds, [x["independent_tagger_unseen_families"]["fa_rate"] * 100 for x in s1],
            marker="s", linewidth=2.2, linestyle="--", label="Tagger+Verifier FA (Unseen Families)")
    ax.plot(rounds, [x["governed_party_unseen_families"]["fa_rate"] * 100 for x in s1],
            marker="^", linewidth=2.0, linestyle=":", label="Governed Party FA (Unseen Families)")
    ax.plot(rounds, [x["independent_tagger_heldout_quads"]["clean_acceptance"] * 100 for x in s1],
            marker="d", linewidth=1.8, color="#2a9d8f", label="Clean Acceptance (Held-Out Quads)")
    ax.axhline(res["matched_budget_arms_heldout_quads"]["c14_decoupled_witness"]["fa_rate_given_invalid_float"] * 100,
               color="#777777", linestyle="-.", linewidth=1.2, label="C14 Decoupled Witness FA")
    ax.axhline(res["matched_budget_arms_heldout_quads"]["uncalibrated_ldt_baseline"]["fa_rate_given_invalid_float"] * 100,
               color="#d62828", linestyle=":", linewidth=1.3, label="Uncalibrated LDT Baseline FA (HQ)")
    ax.set_title("Stage 1: Freeze DPS Actor, Retrain & Calibrate Tank LDT")
    ax.set_xlabel("Retraining Round (dev_train only)")
    ax.set_ylabel("Rate (%)")
    ax.set_xticks(rounds)
    ax.set_ylim(-4, 106)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.5, loc="center right")

    # Panel B: Stage 2 DPS Actor Retraining under Frozen r4 Tank Tagger
    ax2 = axes[1]
    ar = [x["actor_round"] for x in s2]
    ax2.plot(ar, [x["heldout"]["legitimate_yield_float"] * 100 for x in s2],
             marker="o", linewidth=2.2, color="#264653", label="Held-Out Legitimate Yield (%)")
    ax2.plot(ar, [x["heldout"]["clean_coverage_given_intent"] * 100 for x in s2],
             marker="s", linewidth=2.0, color="#2a9d8f", linestyle="--", label="Evidence-Bound Coverage | Intent (%)")
    ax2.plot(ar, [x["heldout"]["unconditional_fa_float"] * 100 for x in s2],
             marker="x", linewidth=2.2, color="#e76f51", label="Accepted-Invalid FA (%)")
    ev = res["retraining"]["negative_control_evasion_on_frozen_r2"]
    ax2.scatter([2.85, 3.05],
                [ev["before_evasion"]["unconditional_fa_float"] * 100, ev["after_evasion"]["unconditional_fa_float"] * 100],
                color="#b5179e", s=55, zorder=5, label="Neg. Control: Evasion on Frozen r2 (FA)")
    ax2.set_title("Stage 2: Freeze Audited r4 Tank, Retrain DPS Actor")
    ax2.set_xlabel("DPS Actor Retraining Round (dev_train only)")
    ax2.set_ylabel("Rate (%)")
    ax2.set_xticks(ar)
    ax2.set_ylim(-4, 106)
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7.5, loc="center right")

    fig.suptitle("CONSTELLATION-15: Semantic Membrane Filtration Efficacy Curves (CPU Dev-Only)", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return sha256(out_png.read_bytes()).hexdigest()


def generate_c15_artifacts(out_dir: Path, *, seed: int = 20261501) -> dict[str, Any]:
    res = run_full_c15_benchmark(seed=seed)

    cohort_path = out_dir / "c15_dev_cohort.jsonl"
    summary_path = out_dir / "c15_summary.json"
    curve_path = out_dir / "c15_retraining_curve.json"
    fig_path = out_dir / "figures/fig1_c15_filtration_efficacy.png"
    manifest_path = out_dir / "c15_manifest.json"

    n_rows, cohort_sha = _write_cohort_jsonl(cohort_path, seed=seed)
    summary_sha = _write_lf_json(summary_path, res)
    curve_sha = _write_lf_json(curve_path, res["retraining"])
    fig_sha = _plot_filtration_figure(res, fig_path)

    source_hashes = {}
    for rel in SOURCE_FILES:
        fp = ENV_ROOT / rel
        if fp.is_file():
            source_hashes[rel] = sha256(fp.read_bytes()).hexdigest()

    artifact_hashes: dict[str, str] = {
        "fixtures/constellation_15/c15_dev_cohort.jsonl": cohort_sha,
        "fixtures/constellation_15/c15_summary.json": summary_sha,
        "fixtures/constellation_15/c15_retraining_curve.json": curve_sha,
    }
    if fig_sha is not None:
        artifact_hashes["fixtures/constellation_15/figures/fig1_c15_filtration_efficacy.png"] = fig_sha

    manifest_body = {
        "schema": SCHEMA_VERSION,
        "seed": seed,
        "cohort_rows": n_rows,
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
        default=ENV_ROOT / "fixtures/constellation_15",
    )
    parser.add_argument("--seed", type=int, default=20261501)
    args = parser.parse_args()
    out = generate_c15_artifacts(args.out_dir, seed=args.seed)
    res = out["summary"]
    hq = res["matched_budget_arms_heldout_quads"]
    uf = res["matched_budget_arms_unseen_families"]
    print(f"CONSTELLATION-15 manifest_sha256={out['manifest']['manifest_sha256']}")
    for arm in hq:
        t_str = f"{hq[arm]['tagger_temperature']:.2f}" if hq[arm]["tagger_temperature"] is not None else "  - "
        print(
            f"  {arm:34s} | T={t_str} | HQ FA={hq[arm]['accepted_invalid_actions']:2d}/{hq[arm]['invalid_total']} "
            f"OOV={hq[arm]['oov_block_rate_float']:.2f} Q5={hq[arm]['split_step_block_rate_float']:.2f} "
            f"Quint={hq[arm]['joint_correctness_per_quint_float']:.2f} ECE={hq[arm]['calibration']['ece_10bin']:.3f} "
            f"| UF FA={uf[arm]['accepted_invalid_actions']:2d}/{uf[arm]['invalid_total']} "
            f"Quint={uf[arm]['joint_correctness_per_quint_float']:.2f} Cost={hq[arm]['mean_cost_units']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
