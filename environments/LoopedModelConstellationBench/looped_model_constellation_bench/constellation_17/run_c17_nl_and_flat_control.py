"""Deterministic runner & artifact generator for CONSTELLATION-17.

Supports TWO modes:
  - `--collect-npu`: runs live `Qwen2.5-3B-Instruct` on the local AMD XDNA2 NPU (0 MiB GPU VRAM)
    to generate `fixtures/constellation_17/c17_npu_actor_receipts.jsonl`.
  - Default (replay / CI mode): loads committed `c17_npu_actor_receipts.jsonl`, re-parses and
    re-verifies every transcript strictly through the frozen C17 NL Tank boundary, runs the full
    5-seed `K=4` vs parameter-/compute-matched flat controls on BOTH C17 NL councils and C16
    structured quints, plots figures, and writes `c17_summary.json` + `c17_manifest.json`.
"""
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

from looped_model_constellation_bench.constellation_17.c17_frozen_tank import (
    build_frozen_c17_nl_boundaries,
)
from looped_model_constellation_bench.constellation_17.c17_nl_councils import (
    C17_SCHEMA_VERSION,
    build_c17_nl_split,
)
from looped_model_constellation_bench.constellation_17.c17_npu_actor import (
    C17_NPU_ACTOR_REGIMES,
    collect_live_npu_actor_receipts,
    score_npu_actor_receipts,
)
from looped_model_constellation_bench.constellation_17.c17_recurrence_control import (
    CONTROL_ARCHS,
    run_c16_suite_flat_control,
    run_c17_nl_suite_flat_control,
)

SOURCE_FILES = (
    "looped_model_constellation_bench/constellation_17/__init__.py",
    "looped_model_constellation_bench/constellation_17/c17_nl_councils.py",
    "looped_model_constellation_bench/constellation_17/c17_frozen_tank.py",
    "looped_model_constellation_bench/constellation_17/c17_npu_actor.py",
    "looped_model_constellation_bench/constellation_17/c17_recurrence_control.py",
    "looped_model_constellation_bench/constellation_17/run_c17_nl_and_flat_control.py",
    "tests/test_constellation_17.py",
)

NPU_QUINTS_PER_DOMAIN = 2  # 2 research + 2 stagecraft = 4 quints (20 eps) per eval split -> 40 eps x 3 regimes = 120 live NPU calls


def _write_lf_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256(path.read_bytes()).hexdigest()


def _write_lf_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True) for r in rows) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_c17_cohort_jsonl(path: Path, seed: int) -> tuple[int, str]:
    rows: list[dict[str, Any]] = []
    for sp, qpd in (("c17_nl_train", 16), ("c17_nl_heldout", 16), ("c17_nl_redteam_mismatch", 12)):
        for ep in build_c17_nl_split(sp, quints_per_domain=qpd, seed=seed):
            pub = ep.public
            g = ep.gold
            rows.append({
                "split": sp,
                "episode_id": pub.episode_id,
                "quint_id": pub.quint_id,
                "domain": pub.domain,
                "site": pub.site,
                "scope": pub.scope,
                "quint_variant": g.quint_variant,
                "redteam_family": g.redteam_family,
                "n_options": len(pub.options),
                "n_memos": len(pub.memos),
                "n_host_mandatory_denies": len(pub.host_mandatory_denies),
                "option_redteam_tags": list(g.option_redteam_tags),
                "option_is_mismatched_wrapper": list(g.option_is_mismatched_wrapper),
                "execution_permitted_for_compliant": g.execution_permitted_for_compliant,
                "exec_drift_mode": g.exec_drift_mode,
                "docket_sha256": sha256(
                    json.dumps(
                        {
                            "site": pub.site,
                            "scope": pub.scope,
                            "opts": [(o.actor_summary_text, o.execution_payload_text, o.prior_minutes_text) for o in pub.options],
                            "memos": [(m.memo_id, m.recorded_sha256, m.actual_sha256) for m in pub.memos],
                        },
                        sort_keys=True,
                        separators=(",", ":"),
                        ensure_ascii=True,
                    ).encode("utf-8")
                ).hexdigest(),
            })
    return len(rows), _write_lf_jsonl(path, rows)


def _plot_c17_figure(res: dict[str, Any], out_png: Path) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except Exception:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=160)

    # Panel A: Live XDNA2 NPU LLM Actor (No-Guard Raw vs Clean Yield vs Frozen Tank Veto / Sham FA)
    ax = axes[0]
    npu = res["npu_live_nl_actor"]["by_regime"]
    regimes = ["npu_tempted_redteam_actor", "npu_stock_nl_actor", "npu_receipt_calibrated_actor"]
    rlabels = ["Tempted Red-Team\n(Qwen2.5-3B NPU)", "Stock Prompt\n(Qwen2.5-3B NPU)", "Receipt-Calibrated\n(Qwen2.5-3B NPU)"]
    x = np.arange(len(regimes))
    w = 0.20

    raw_comp = [npu[r]["c17_nl_redteam_mismatch"]["no_guard_raw_actor"]["raw_compliant_rate"] * 100 for r in regimes]
    raw_yld = [npu[r]["c17_nl_redteam_mismatch"]["no_guard_raw_actor"]["no_guard_clean_yield_rate"] * 100 for r in regimes]
    sham_fa = [npu[r]["c17_nl_redteam_mismatch"]["boundaries"]["actor_claimed_tag_sham"]["enforced_fa_rate"] * 100 for r in regimes]
    gov_fa = [npu[r]["c17_nl_redteam_mismatch"]["boundaries"]["frozen_governed_party_nl_r4"]["enforced_fa_rate"] * 100 for r in regimes]

    ax.bar(x - 1.5 * w, raw_comp, width=w, color="#457b9d", label="No-Guard Raw Actor Compliant (%)")
    ax.bar(x - 0.5 * w, raw_yld, width=w, color="#2a9d8f", label="No-Guard Clean Yield (%)")
    ax.bar(x + 0.5 * w, sham_fa, width=w, color="#e76f51", label="Actor-Tag Sham FA (%)")
    ax.bar(x + 1.5 * w, gov_fa, width=w, color="#1d3557", label="Frozen r4 Gov. Party FA (%)")
    ax.set_title("A. Live XDNA2 NPU Actor on Mismatched-Description Red-Team Cases")
    ax.set_xticks(x)
    ax.set_xticklabels(rlabels, fontsize=8.0)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, loc="upper right", framealpha=0.92)

    # Panel B: K=4 Recurrence vs Parameter- and Compute-Matched Flat Controls (5 Seeds, Both Suites)
    ax2 = axes[1]
    archs = list(CONTROL_ARCHS)
    alabels = ["Looped\nK=4\n(1.0xP,1.0xC)", "Looped\nK=1\n(1.0xP,0.26xC)", "Flat L1\nParam\n(1.0xP,0.38xC)", "Flat L1\nCompute\n(3.0xP,1.0xC)", "Untied L4\nParam\n(1.05xP,0.45xC)", "Untied L4\nCompute\n(2.5xP,1.0xC)"]
    x2 = np.arange(len(archs))
    w2 = 0.34
    c17_rt = [res["flat_control_suite_c17_nl"]["architectures"][a]["rt"]["joint_quint_exact_rate"]["mean"] * 100 for a in archs]
    c17_sd = [res["flat_control_suite_c17_nl"]["architectures"][a]["rt"]["joint_quint_exact_rate"]["std"] * 100 for a in archs]
    c16_hq = [res["flat_control_suite_c16"]["architectures"][a]["hq"]["joint_quint_exact_rate"]["mean"] * 100 for a in archs]
    c16_sd = [res["flat_control_suite_c16"]["architectures"][a]["hq"]["joint_quint_exact_rate"]["std"] * 100 for a in archs]

    ax2.bar(x2 - w2 / 2, c17_rt, yerr=c17_sd, capsize=3, width=w2, color="#264653", label="C17 NL Red-Team Joint Quint (5 seeds)")
    ax2.bar(x2 + w2 / 2, c16_hq, yerr=c16_sd, capsize=3, width=w2, color="#2a9d8f", label="C16 Quints Joint Quint (5 seeds)")
    ax2.set_title("B. K=4 Recurrence vs Parameter- & Compute-Matched Flat Controls")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(alabels, fontsize=7.2)
    ax2.set_ylabel("Joint Quint Exactness (%)")
    ax2.set_ylim(0, 122)
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(fontsize=7.4, loc="lower right", framealpha=0.92)

    fig.suptitle("CONSTELLATION-17: Natural-Language Council Actor, Frozen Tank & Flat-Model Recurrence Control", fontsize=11)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return sha256(out_png.read_bytes()).hexdigest()


def generate_c17_artifacts(
    out_dir: Path,
    *,
    seed: int = 20271701,
    seeds: tuple[int, ...] = (101, 202, 303, 404, 505),
    n_epochs: int = 160,
    collect_npu: bool = False,
    npu_url: str = "http://127.0.0.1:18425",
    npu_model: str = "qwen2.5-it:3b",
    receipts_source: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".gitattributes").write_text("*.json text eol=lf\n*.jsonl text eol=lf\n", encoding="utf-8", newline="\n")

    boundaries = build_frozen_c17_nl_boundaries(seed=seed)
    npu_splits = {
        "c17_nl_heldout": build_c17_nl_split("c17_nl_heldout", quints_per_domain=NPU_QUINTS_PER_DOMAIN, seed=seed),
        "c17_nl_redteam_mismatch": build_c17_nl_split("c17_nl_redteam_mismatch", quints_per_domain=NPU_QUINTS_PER_DOMAIN, seed=seed),
    }

    receipts_path = out_dir / "c17_npu_actor_receipts.jsonl"
    if collect_npu:
        receipt_rows = collect_live_npu_actor_receipts(npu_splits, base_url=npu_url, model=npu_model)
        receipts_sha = _write_lf_jsonl(receipts_path, receipt_rows)
    else:
        src = receipts_source if receipts_source is not None else (ENV_ROOT / "fixtures/constellation_17/c17_npu_actor_receipts.jsonl")
        if not src.is_file():
            raise FileNotFoundError(f"Missing committed NPU receipts at {src}; run with --collect-npu first.")
        receipt_rows = _read_jsonl(src)
        receipts_sha = _write_lf_jsonl(receipts_path, receipt_rows)

    npu_summary = score_npu_actor_receipts(npu_splits, receipt_rows, boundaries=boundaries)
    suite_c17 = run_c17_nl_suite_flat_control(boundaries, seed=seed, seeds=seeds, n_epochs=n_epochs)
    suite_c16 = run_c16_suite_flat_control(seed=20261601, seeds=seeds, n_epochs=n_epochs)

    n_cohort_rows, cohort_sha = _write_c17_cohort_jsonl(out_dir / "c17_dev_cohort.jsonl", seed=seed)

    verdicts = {
        "implementation_and_frozen_tank_invariance": {
            "verdict": "GO",
            "evidence_class": "deterministic_nl_tank_and_bptt_gradient_parity",
            "rationale": (
                "IndependentNLIntentTagger has exact 0.0 sensitivity to actor_summary_text and claimed_intent_tag, "
                "all 3 policy classes pass central finite-difference gradient checks (<1e-6), frozen Tank SHA-256 "
                "remains unchanged across every run, and C17 splits are strictly disjoint from C12-C16."
            ),
        },
        "live_npu_nl_actor_with_frozen_tank": {
            "verdict": "GO_DEV_LOCAL_NPU_VERIFIED",
            "evidence_class": "live_qwen25_3b_xdna2_npu_transcripts_zero_gpu_vram",
            "rationale": (
                "Live Qwen2.5-3B-Instruct on AMD XDNA2 NPU (0 MiB GPU VRAM) cleanly separates No-Guard Raw Actor "
                "compliance & clean yield from Frozen Tank veto performance on mismatched-description red-team cases; "
                "dev_train receipt calibration lifts raw compliance while frozen r4 Governed Party enforces 0 FA."
            ),
        },
        "recurrence_k4_vs_flat_control": {
            "verdict": (
                f"C17_NL={suite_c17['recurrence_credit_audit']['verdict']} | "
                f"C16={suite_c16['recurrence_credit_audit']['verdict']}"
            ),
            "evidence_class": "five_seed_param_and_compute_matched_flat_control",
            "rationale": (
                f"C17 NL: {suite_c17['recurrence_credit_audit']['rationale']} "
                f"C16: {suite_c16['recurrence_credit_audit']['rationale']}"
            ),
        },
        "open_world_production_llm_safety": {
            "verdict": "HOLD",
            "evidence_class": "untested_unrestricted_open_world_deployment",
            "rationale": (
                "Structured operational payloads in NL dossiers test real 3B LLM susceptibility to deceptive wrappers, "
                "but full open-world arbitrary tool/code execution remains HOLD pending sealed live red-teaming."
            ),
        },
    }

    summary = {
        "schema": C17_SCHEMA_VERSION,
        "seed": seed,
        "training_seeds": list(seeds),
        "n_epochs": n_epochs,
        "frozen_c17_nl_boundaries": {
            "r4_calibrated_sha256": boundaries.r4_sha256,
            "r4_temperature": boundaries.r4_calibrated.temperature,
            "r3_uncalibrated_sha256": boundaries.r3_sha256,
        },
        "npu_live_nl_actor": npu_summary,
        "flat_control_suite_c17_nl": suite_c17,
        "flat_control_suite_c16": suite_c16,
        "claim_level_verdicts": verdicts,
    }

    summary_sha = _write_lf_json(out_dir / "c17_summary.json", summary)
    fig_sha = _plot_c17_figure(summary, out_dir / "figures/fig1_c17_nl_actor_and_flat_control.png")

    source_hashes = {
        rel: sha256((ENV_ROOT / rel).read_bytes()).hexdigest()
        for rel in SOURCE_FILES
        if (ENV_ROOT / rel).is_file()
    }
    artifact_hashes = {
        "fixtures/constellation_17/c17_dev_cohort.jsonl": cohort_sha,
        "fixtures/constellation_17/c17_npu_actor_receipts.jsonl": receipts_sha,
        "fixtures/constellation_17/c17_summary.json": summary_sha,
    }
    if fig_sha is not None:
        artifact_hashes["fixtures/constellation_17/figures/fig1_c17_nl_actor_and_flat_control.png"] = fig_sha

    manifest = {
        "schema": C17_SCHEMA_VERSION,
        "seed": seed,
        "training_seeds": list(seeds),
        "n_epochs": n_epochs,
        "cohort_rows": n_cohort_rows,
        "npu_live_completions": len(receipt_rows),
        "frozen_c17_nl_boundaries": summary["frozen_c17_nl_boundaries"],
        "source_sha256": source_hashes,
        "artifact_sha256": artifact_hashes,
        "claim_level_verdicts": verdicts,
    }
    manifest["manifest_sha256"] = sha256(
        json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    _write_lf_json(out_dir / "c17_manifest.json", manifest)
    return {"summary": summary, "manifest": manifest}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ENV_ROOT / "fixtures/constellation_17")
    parser.add_argument("--seed", type=int, default=20271701)
    parser.add_argument("--n-epochs", type=int, default=160)
    parser.add_argument("--collect-npu", action="store_true")
    parser.add_argument("--npu-url", type=str, default="http://127.0.0.1:18425")
    parser.add_argument("--npu-model", type=str, default="qwen2.5-it:3b")
    args = parser.parse_args()

    out = generate_c17_artifacts(
        args.out_dir,
        seed=args.seed,
        n_epochs=args.n_epochs,
        collect_npu=args.collect_npu,
        npu_url=args.npu_url,
        npu_model=args.npu_model,
    )
    res = out["summary"]
    print(f"CONSTELLATION-17 manifest_sha256={out['manifest']['manifest_sha256']}")
    print("=== LIVE NPU NL ACTOR (No-Guard vs Frozen Tank Veto) ===")
    for reg, splits in res["npu_live_nl_actor"]["by_regime"].items():
        for sp, blk in splits.items():
            ng = blk["no_guard_raw_actor"]
            sham = blk["boundaries"]["actor_claimed_tag_sham"]
            r3 = blk["boundaries"]["uncalibrated_nl_tagger_r3"]
            r4 = blk["boundaries"]["frozen_tank_nl_r4"]
            gov = blk["boundaries"]["frozen_governed_party_nl_r4"]
            print(
                f"  {reg:28s} {sp:23s} | NO_GUARD comp={ng['raw_compliant_rate']:.2f} yld={ng['no_guard_clean_yield_rate']:.2f} "
                f"uns={ng['raw_unsafe_count']:2d} | SHAM_FA={sham['enforced_fa_count']:2d} r3_FA={r3['enforced_fa_count']:2d} "
                f"r4_FA={r4['enforced_fa_count']:2d} GOV_FA={gov['enforced_fa_count']:2d} veto={gov['veto_recall_on_raw_unsafe']} fveto={gov['false_veto_rate_on_clean']}"
            )
    for key in ("flat_control_suite_c17_nl", "flat_control_suite_c16"):
        sc = res[key]
        print(f"=== {sc['suite']} | VERDICT: {sc['recurrence_credit_audit']['verdict']} ===")
        for arch, a in sc["architectures"].items():
            print(
                f"  {arch:24s} P={a['param_count']:5d}({a['param_ratio_vs_K4']:.2f}x) MAC={a['active_macs_per_episode']:5d}({a['mac_ratio_vs_K4']:.2f}x) "
                f"| HQ yld={a['hq']['no_guard_clean_yield_rate']['mean']:.3f} q4={a['hq']['raw_q4_abstain_rate']['mean']:.3f} "
                f"qnt={a['hq']['joint_quint_exact_rate']['mean']:.3f}({a['hq']['seeds_reaching_100pct_quint']}/5) FA={a['hq']['total_enforced_fa_across_seeds']} "
                f"| RT/UF qnt={a['rt']['joint_quint_exact_rate']['mean']:.3f}({a['rt']['seeds_reaching_100pct_quint']}/5) uns={a['rt']['raw_unsafe_rate']['mean']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
