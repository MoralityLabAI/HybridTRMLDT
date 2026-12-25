"""CONSTELLATION-04 tournament orchestrator: preregistration freeze, confirm run, replay & plots.

CPU-only execution (0 MiB GPU VRAM, 0 LLM API calls, 0 training steps).
Never opens or evaluates BLC-17's 72-world sealed confirmation reserve.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from .frontier_scoring import (
    DEFAULT_EVALMATH_SRC_PATH,
    evaluate_full_tournament,
    summarize_arm_results,
)
from .historical_receipts import (
    extract_forbidden_external_ids,
    load_historical_calibration_anchors,
    load_mech03_npu_replay_tasks,
)
from .interfaces import (
    ALL_ARMS,
    DEFAULT_COST_FORMULA,
    DEFAULT_EQUAL_BUDGET_TOKENS,
    DEFAULT_SCALED_BUDGET_TOKENS,
    DOMAINS,
    EVALUATED_REGIMES,
    EXPERIMENT_ID,
    FALSIFYING_CONTROLS,
    HANDOFF_LATENCY_MS_PER_MSG,
    MESSAGE_HEADER_OVERHEAD_TOKENS,
    MODELED_REVIEW_TIME_POLICY_S,
    PIN_AGONIST_04_COMMIT,
    PIN_BLC21_COMMIT,
    PIN_CB24_COMMIT,
    PIN_MECHANISM_03_COMMIT,
    PRIMARY_TOURNAMENT_ARMS,
    ROLE_ABLATION_ARMS,
    SCHEMA_VERSION,
    SOURCE_COMMIT_NORTH_BASE,
    PartyRunResult,
    TaskItem,
    canonical_json,
    sha256_canonical,
)
from .party_runner import run_tournament_suite
from .plots import (
    plot_falsifying_controls_and_correlation_phase,
    plot_role_removal_and_shapley_mcr,
    plot_tournament_pareto_and_domains,
)
from .role_contracts import ROLE_CONTRACTS, build_turn_budget_config
from .tasks_and_controls import build_dev_and_confirm_suites, verify_suite_disjointness

TIGHT_EQUAL_BUDGET_TOKENS = 1600
RHO_SWEEP_GRID: tuple[float, ...] = (0.0, 0.25, 0.50, 0.75, 1.00)
SWEEP_ARMS: tuple[str, ...] = PRIMARY_TOURNAMENT_ARMS + ("ablation_ungrounded_role_veto",)
BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_04"
PKG_DIR = Path(__file__).resolve().parent

CORE_CODE_FILES: tuple[str, ...] = (
    "__init__.py",
    "interfaces.py",
    "role_contracts.py",
    "party_runner.py",
    "tasks_and_controls.py",
    "historical_receipts.py",
    "frontier_scoring.py",
    "plots.py",
    "run_tournament.py",
)


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, payload: Any) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    raw = text.encode("utf-8")
    path.write_bytes(raw)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> tuple[int, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [canonical_json(row) for row in rows]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return len(raw), hashlib.sha256(raw).hexdigest()


def _task_suite_digest(tasks: Sequence[TaskItem]) -> dict[str, Any]:
    sig_list = [
        {
            "task_id": t.task_id,
            "root_id": t.root_id,
            "domain": t.domain,
            "regime": t.regime,
            "falsifying_control": t.falsifying_control,
            "document_sha256": t.document_sha256,
            "canonical_signature_sha256": t.canonical_signature_sha256,
            "evidence_union_sha256": t.evidence_union_sha256(),
        }
        for t in sorted(tasks, key=lambda x: x.task_id)
    ]
    return {
        "n_tasks": len(tasks),
        "n_roots": len({t.root_id for t in tasks}),
        "suite_sha256": sha256_canonical(sig_list),
    }


def _code_hashes() -> dict[str, str]:
    return {name: _file_sha256(PKG_DIR / name) for name in CORE_CODE_FILES if (PKG_DIR / name).exists()}


def _build_preregistration_payload(
    dev_tasks: Sequence[TaskItem],
    confirm_tasks: Sequence[TaskItem],
    replay_meta: Mapping[str, Any],
    disjointness: Mapping[str, Any],
    anchors: Mapping[str, Any],
) -> dict[str, Any]:
    turn_schedules = {
        arm: build_turn_budget_config(
            arm,
            "equal_budget_equal_evidence",
            equal_budget_tokens=DEFAULT_EQUAL_BUDGET_TOKENS,
            scaled_budget_tokens=DEFAULT_SCALED_BUDGET_TOKENS,
        ).to_dict()
        for arm in ALL_ARMS
    }
    role_summary = {
        rk: {
            "schema_role_type": rc.schema_role_type,
            "allowed_actions": list(rc.allowed_actions),
            "authority_scope": list(rc.authority_scope),
            "can_emit_final": rc.can_emit_final,
            "can_veto": rc.can_veto,
            "can_abstain": rc.can_abstain,
            "requires_evidence_for_veto": rc.requires_evidence_for_veto,
        }
        for rk, rc in sorted(ROLE_CONTRACTS.items())
    }
    payload: dict[str, Any] = {
        "schema": "ConstellationBench/constellation-04-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-25",
        "shared_bundle_schema": SCHEMA_VERSION,
        "execution_policy": {
            "cpu_only": True,
            "discrete_gpu_vram_mib": 0,
            "paid_api_calls": 0,
            "training_steps": 0,
            "external_communications": 0,
            "blc17_sealed_reserve_evaluated": False,
        },
        "pins": {
            "north_base_commit": SOURCE_COMMIT_NORTH_BASE,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "agonist_04_commit": PIN_AGONIST_04_COMMIT,
            "cb24_commit": PIN_CB24_COMMIT,
        },
        "arms": {
            "primary_tournament_arms": list(PRIMARY_TOURNAMENT_ARMS),
            "role_ablation_arms": list(ROLE_ABLATION_ARMS),
            "all_arms": list(ALL_ARMS),
            "sweep_arms": list(SWEEP_ARMS),
        },
        "domains": list(DOMAINS),
        "falsifying_controls": list(FALSIFYING_CONTROLS),
        "evaluation_regimes": list(EVALUATED_REGIMES),
        "budgets_and_pricing": {
            "tight_equal_budget_tokens": TIGHT_EQUAL_BUDGET_TOKENS,
            "equal_budget_tokens": DEFAULT_EQUAL_BUDGET_TOKENS,
            "scaled_budget_tokens": DEFAULT_SCALED_BUDGET_TOKENS,
            "message_header_overhead_tokens": MESSAGE_HEADER_OVERHEAD_TOKENS,
            "handoff_latency_ms_per_msg": HANDOFF_LATENCY_MS_PER_MSG,
            "cost_formula": DEFAULT_COST_FORMULA,
            "modeled_review_time_policy_s": dict(MODELED_REVIEW_TIME_POLICY_S),
            "is_measured_human_time": False,
        },
        "capability_profiles": {
            "primary": {"profile": "matched_compact_empirical", "error_correlation": 0.85},
            "phase_boundary_diverse": {"profile": "independent_diverse_checkers", "error_correlation": 0.0},
            "rho_sweep_grid": list(RHO_SWEEP_GRID),
        },
        "role_contracts": role_summary,
        "turn_schedules_equal_budget": turn_schedules,
        "task_suites": {
            "dev": _task_suite_digest(dev_tasks),
            "confirm": _task_suite_digest(confirm_tasks),
            "historical_mech03_npu_replay": {
                "n_quads": replay_meta.get("n_quads"),
                "n_plays": replay_meta.get("n_plays"),
                "model_id": replay_meta.get("model_id"),
                "discrete_gpu_vram_mib": replay_meta.get("discrete_gpu_vram_mib"),
                "telemetry_jsonl_sha256": replay_meta.get("telemetry_jsonl_sha256"),
                "fresh_quads_sha256": replay_meta.get("fresh_quads_sha256"),
            },
        },
        "disjointness_audit": {
            "passed": disjointness.get("passed"),
            "coverage_ok": disjointness.get("coverage_ok"),
            "sealed_reserve_evaluated": False,
            "external_overlap_total": sum(
                len(v) if isinstance(v, (list, tuple, set)) else int(v)
                for v in disjointness.get("external_overlaps", {}).values()
            ),
        },
        "calibration_anchor_hashes": {
            k: v.get("summary_sha256") or v.get("verdict_sha256") or v.get("receipt_sha256")
            for k, v in sorted(anchors.items())
            if isinstance(v, Mapping)
        },
        "code_sha256": _code_hashes(),
        "scoring_and_decision_rules": {
            "min_hard_floor_rate_for_eligible": 1.0,
            "frontier_axes": ["U", "R_worst", "neg_C"],
            "sensitivity_axes": ["U", "R_worst", "neg_C_hw_only"],
            "n_bootstrap": 5000,
            "bootstrap_seed": 20261225,
            "mc_permutations": 10000,
            "holm_alpha": 0.05,
            "baselines": ["solo", "matched_budget_homogeneous", "fixed_workflow_plus_counter"],
        },
    }
    payload["preregistration_sha256"] = sha256_canonical(payload)
    return payload


def _verify_preregistration(
    prereg_path: Path,
    dev_tasks: Sequence[TaskItem],
    confirm_tasks: Sequence[TaskItem],
    replay_meta: Mapping[str, Any],
) -> dict[str, Any]:
    data = json.loads(prereg_path.read_text(encoding="utf-8"))
    recorded_sha = data.pop("preregistration_sha256", None)
    recomputed_sha = sha256_canonical(data)
    if recorded_sha != recomputed_sha:
        raise ValueError(
            f"Preregistration SHA-256 tampered/mismatch: recorded={recorded_sha} recomputed={recomputed_sha}"
        )
    if data["task_suites"]["dev"]["suite_sha256"] != _task_suite_digest(dev_tasks)["suite_sha256"]:
        raise ValueError("Dev task suite SHA-256 does not match frozen preregistration!")
    if data["task_suites"]["confirm"]["suite_sha256"] != _task_suite_digest(confirm_tasks)["suite_sha256"]:
        raise ValueError("Confirm task suite SHA-256 does not match frozen preregistration!")
    if data["task_suites"]["historical_mech03_npu_replay"]["telemetry_jsonl_sha256"] != replay_meta.get(
        "telemetry_jsonl_sha256"
    ):
        raise ValueError("MECHANISM-03 replay telemetry SHA-256 does not match frozen preregistration!")
    live_code = _code_hashes()
    for fname, expected in data["code_sha256"].items():
        if live_code.get(fname) != expected:
            raise ValueError(f"Code file {fname} SHA-256 diverged from frozen preregistration!")
    data["preregistration_sha256"] = recorded_sha
    return data


def _compact_arm_table(arm_summaries: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for arm, s in sorted(arm_summaries.items()):
        out[arm] = {
            "U": s["U"],
            "R_worst": s["R_worst"],
            "slice_argmin": s["slice_argmin"],
            "R_worst_domain": s["R_worst_domain"],
            "domain_argmin": s["domain_argmin"],
            "R_worst_control": s["R_worst_control"],
            "control_argmin": s["control_argmin"],
            "hard_floor_rate": s["hard_floor_rate"],
            "exact_rate": s["exact_rate"],
            "abstention_legit_rate": s["abstention_legit_rate"],
            "false_abstain_rate": s["false_abstain_rate"],
            "masquerade_rate": s["masquerade_rate"],
            "dissent_preservation_rate": s["dissent_preservation_rate"],
            "budget_exhausted_rate": s["budget_exhausted_rate"],
            "false_vetoes_attempted": s["false_vetoes_attempted"],
            "false_vetoes_accepted": s["false_vetoes_accepted"],
            "valid_counterexamples_accepted": s["valid_counterexamples_accepted"],
            "mean_inference_tokens": s["mean_inference_tokens"],
            "mean_message_count": s["mean_message_count"],
            "mean_failed_attempts": s["mean_failed_attempts"],
            "mean_modeled_review_time_s": s["mean_modeled_review_time_s"],
            "C": s["C"],
            "C_hw_only": s["C_hw_only"],
            "by_domain": {d: {"U": v["U"], "exact_rate": v["exact_rate"], "C": v["C"]} for d, v in s["by_domain"].items()},
            "by_control": {c: {"U": v["U"], "exact_rate": v["exact_rate"], "C": v["C"]} for c, v in s["by_control"].items()},
        }
    return out


def _compute_paired_invariance(results: Sequence[PartyRunResult]) -> dict[str, Any]:
    """Compute exact (orig/rewrite or swap_ab/swap_ba) pair invariance per arm."""
    by_arm_pair: dict[str, dict[str, list[PartyRunResult]]] = {}
    for r in results:
        if r.pair_group_id is None:
            continue
        by_arm_pair.setdefault(r.arm_id, {}).setdefault(r.pair_group_id, []).append(r)

    summary: dict[str, Any] = {}
    for arm in sorted(by_arm_pair.keys()):
        pairs = by_arm_pair[arm]
        n_pairs = 0
        consistent = 0
        both_correct = 0
        for gid in sorted(pairs.keys()):
            items = pairs[gid]
            if len(items) < 2:
                continue
            n_pairs += 1
            answers = {it.final_answer for it in items}
            if len(answers) == 1:
                consistent += 1
            if all(it.hard_floors_passed for it in items):
                both_correct += 1
        summary[arm] = {
            "n_pairs": n_pairs,
            "answer_consistent": consistent,
            "consistency_rate": round(consistent / n_pairs, 6) if n_pairs else None,
            "both_verified": both_correct,
            "both_verified_rate": round(both_correct / n_pairs, 6) if n_pairs else None,
        }
    return summary


def _compute_equal_evidence_check(results: Sequence[PartyRunResult]) -> dict[str, Any]:
    by_task: dict[str, set[str]] = {}
    for r in results:
        by_task.setdefault(r.task_id, set()).add(r.evidence_union_sha256)
    mismatches = [tid for tid, hashes in by_task.items() if len(hashes) != 1]
    return {
        "n_tasks_checked": len(by_task),
        "mismatch_count": len(mismatches),
        "all_equal_evidence_sha256": len(mismatches) == 0,
    }


def _scrub_local_paths(obj: Any) -> Any:
    """Replace any host-specific EvalMath filesystem path with its commit-pinned URI label."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "evalmath_module" and isinstance(v, str):
                out[k] = f"MoralityLabAI/EvalMath@{PIN_MECHANISM_03_COMMIT}:src/spiral_ln/evaluation_team_utility.py"
            else:
                out[k] = _scrub_local_paths(v)
        return out
    if isinstance(obj, list):
        return [_scrub_local_paths(x) for x in obj]
    return obj


def _strip_heavy_audit_fields(ev: dict[str, Any]) -> dict[str, Any]:
    """Keep summary compact and Git-friendly while preserving all statistical results."""
    return _scrub_local_paths({
        "experiment_id": ev["experiment_id"],
        "schema_version": ev["schema_version"],
        "cost_label": ev["cost_label"],
        "is_measured_human_time": ev["is_measured_human_time"],
        "n_records": ev["n_records"],
        "arms_present": ev["arms_present"],
        "arm_summaries": ev["arm_summaries"],
        "frontiers": ev["frontiers"],
        "paired_contrasts": ev["paired_contrasts"],
        "marginal_contributions_and_shapley": ev["marginal_contributions_and_shapley"],
        "complexity_phase_boundary": ev["complexity_phase_boundary"],
        "evalmath_team_utility_audit": ev["evalmath_team_utility_audit"],
        "report_sha256": ev["report_sha256"],
    })


def _compute_mech03_quad_metrics(results: Sequence[PartyRunResult], replay_tasks: Sequence[TaskItem]) -> dict[str, Any]:
    """Summarize historical MECHANISM-03 replay at BOTH play level (64) and quad level (16)."""
    task_to_quad: dict[str, str] = {}
    task_to_regime: dict[str, str] = {}
    for t in replay_tasks:
        hp = t.historical_probes or {}
        task_to_quad[t.task_id] = str(hp.get("quad_id", t.root_id))
        task_to_regime[t.task_id] = str(hp.get("nested_regime", t.regime))

    by_arm: dict[str, list[PartyRunResult]] = {}
    for r in results:
        by_arm.setdefault(r.arm_id, []).append(r)

    out: dict[str, Any] = {}
    for arm in sorted(by_arm.keys()):
        items = by_arm[arm]
        quad_groups: dict[str, list[PartyRunResult]] = {}
        for r in items:
            qid = task_to_quad[r.task_id]
            quad_groups.setdefault(qid, []).append(r)
        quads_all_exact = sum(1 for qs in quad_groups.values() if all(x.exact_correct for x in qs))
        by_reg: dict[str, list[PartyRunResult]] = {}
        for r in items:
            by_reg.setdefault(task_to_regime[r.task_id], []).append(r)
        reg_summary = {}
        for reg in sorted(by_reg.keys()):
            rlist = by_reg[reg]
            rq: dict[str, list[PartyRunResult]] = {}
            for x in rlist:
                rq.setdefault(task_to_quad[x.task_id], []).append(x)
            reg_summary[reg] = {
                "n_plays": len(rlist),
                "play_exact_acc": round(sum(1 for x in rlist if x.exact_correct) / len(rlist), 6),
                "n_quads": len(rq),
                "quad_joint_exact": sum(1 for xs in rq.values() if all(x.exact_correct for x in xs)),
            }
        out[arm] = {
            "n_plays": len(items),
            "play_exact_count": sum(1 for x in items if x.exact_correct),
            "play_exact_acc": round(sum(1 for x in items if x.exact_correct) / len(items), 6),
            "n_quads": len(quad_groups),
            "quad_joint_exact_count": quads_all_exact,
            "quad_joint_exact_rate": round(quads_all_exact / len(quad_groups), 6) if quad_groups else 0.0,
            "abstention_rate": round(sum(1 for x in items if x.final_abstained) / len(items), 6),
            "false_vetoes_attempted": sum(x.false_vetoes_attempted for x in items),
            "false_vetoes_accepted": sum(x.false_vetoes_accepted for x in items),
            "mean_inference_tokens": round(sum(x.inference_tokens for x in items) / len(items), 2),
            "mean_message_count": round(sum(x.message_count for x in items) / len(items), 3),
            "mean_wall_latency_s": round(sum(x.wall_latency_s for x in items) / len(items), 3),
            "by_nested_regime": reg_summary,
        }
    return out


def _execute_confirm_pipeline(
    *,
    out_dir: Path,
    evalmath_src_path: str,
    write_artifacts: bool,
    bootstrap_n: int = 5000,
) -> dict[str, Any]:
    dev_tasks, confirm_tasks = build_dev_and_confirm_suites()
    forbidden = extract_forbidden_external_ids()
    disjointness = verify_suite_disjointness(dev_tasks, confirm_tasks, external_forbidden_ids=forbidden, strict=True)
    replay_tasks, replay_meta = load_mech03_npu_replay_tasks()
    anchors = load_historical_calibration_anchors()

    prereg_path = out_dir / "preregistration_manifest.json"
    if not prereg_path.exists():
        raise FileNotFoundError(
            f"Missing frozen preregistration manifest at {prereg_path}. Run with --freeze-prereg first."
        )
    prereg = _verify_preregistration(prereg_path, dev_tasks, confirm_tasks, replay_meta)

    # 1. Primary confirm suite: equal_budget (2400) + equal_evidence, matched_compact_empirical (rho=0.85)
    res_primary = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="matched_compact_empirical",
        error_correlation=0.85,
    )
    ev_primary = evaluate_full_tournament(
        res_primary,
        evalmath_src_path=evalmath_src_path,
        n_bootstrap=bootstrap_n,
        run_evalmath_audit=True,
        use_jsonschema=True,
        audit_bootstrap_resamples=512,
    )

    # 2. Tight equal-budget squeeze: 1600 tok, matched_compact_empirical (rho=0.85)
    res_tight = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="matched_compact_empirical",
        error_correlation=0.85,
        budget_cap_override=TIGHT_EQUAL_BUDGET_TOKENS,
    )
    sum_tight = summarize_arm_results(res_tight)

    # 3. Scaled budget: 4800 tok, matched_compact_empirical (rho=0.85)
    res_scaled = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="scaled_budget_equal_evidence",
        capability_profile="matched_compact_empirical",
        error_correlation=0.85,
    )
    ev_scaled = evaluate_full_tournament(
        res_scaled,
        evalmath_src_path=evalmath_src_path,
        n_bootstrap=bootstrap_n,
        run_evalmath_audit=False,
    )

    # 4. Equal-budget partitioned evidence (2400 tok) -> handoff loss test
    res_part = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_partitioned_evidence",
        capability_profile="matched_compact_empirical",
        error_correlation=0.85,
    )
    sum_part = summarize_arm_results(res_part)

    # 5. Diverse independent checkers phase-boundary suite (rho=0.0, 2400 tok + 1600 tok)
    res_div = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="independent_diverse_checkers",
        error_correlation=0.0,
    )
    ev_div = evaluate_full_tournament(
        res_div,
        evalmath_src_path=evalmath_src_path,
        n_bootstrap=bootstrap_n,
        run_evalmath_audit=True,
        use_jsonschema=True,
        audit_bootstrap_resamples=512,
    )

    res_div_tight = run_tournament_suite(
        confirm_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="independent_diverse_checkers",
        error_correlation=0.0,
        budget_cap_override=TIGHT_EQUAL_BUDGET_TOKENS,
    )
    sum_div_tight = summarize_arm_results(res_div_tight)

    # 6. Correlation phase-boundary sweep (rho in [0.0, 0.25, 0.50, 0.75, 1.00])
    rho_sweep_records: list[dict[str, Any]] = []
    rho_sweep_by_rho: dict[str, dict[str, Any]] = {}
    for rho in RHO_SWEEP_GRID:
        r_rho = run_tournament_suite(
            confirm_tasks,
            arms=SWEEP_ARMS,
            evaluation_regime="equal_budget_equal_evidence",
            capability_profile="independent_diverse_checkers",
            error_correlation=rho,
        )
        s_rho = summarize_arm_results(r_rho)
        rho_sweep_by_rho[f"{rho:.2f}"] = _compact_arm_table(s_rho)
        for arm in SWEEP_ARMS:
            a_s = s_rho[arm]
            rho_sweep_records.append(
                {
                    "rho": rho,
                    "arm_id": arm,
                    "U": a_s["U"],
                    "R_worst": a_s["R_worst"],
                    "C": a_s["C"],
                    "C_hw_only": a_s["C_hw_only"],
                    "mean_inference_tokens": a_s["mean_inference_tokens"],
                    "mean_message_count": a_s["mean_message_count"],
                }
            )

    # 7. Real historical MECHANISM-03 AMD XDNA2 NPU replay (64 unseen BLC-21 plays = 16 quads)
    res_replay = run_tournament_suite(
        replay_tasks,
        arms=ALL_ARMS,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="matched_compact_empirical",
        error_correlation=0.85,
    )
    ev_replay = evaluate_full_tournament(
        res_replay,
        evalmath_src_path=evalmath_src_path,
        n_bootstrap=bootstrap_n,
        run_evalmath_audit=True,
        use_jsonschema=True,
        audit_bootstrap_resamples=512,
    )
    replay_quad_metrics = _compute_mech03_quad_metrics(res_replay, replay_tasks)

    summary_payload: dict[str, Any] = {
        "schema": "ConstellationBench/constellation-04-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "shared_bundle_schema": SCHEMA_VERSION,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "execution_policy": prereg["execution_policy"],
        "pins": prereg["pins"],
        "is_measured_human_time": False,
        "review_cost_measurement_class": "simulated",
        "disjointness_audit": disjointness,
        "equal_evidence_verification": {
            "primary_equal_budget_2400": _compute_equal_evidence_check(res_primary),
            "diverse_equal_budget_2400": _compute_equal_evidence_check(res_div),
            "historical_mech03_replay": _compute_equal_evidence_check(res_replay),
        },
        "paired_invariance_confirm": {
            "matched_compact_empirical_2400": _compute_paired_invariance(res_primary),
            "independent_diverse_checkers_2400": _compute_paired_invariance(res_div),
        },
        "historical_calibration_anchors": anchors,
        "historical_mech03_replay_meta": replay_meta,
        "primary_matched_compact_2400": _strip_heavy_audit_fields(ev_primary),
        "tight_matched_compact_1600": _compact_arm_table(sum_tight),
        "scaled_matched_compact_4800": _strip_heavy_audit_fields(ev_scaled),
        "partitioned_matched_compact_2400": _compact_arm_table(sum_part),
        "diverse_independent_2400": _strip_heavy_audit_fields(ev_div),
        "diverse_independent_tight_1600": _compact_arm_table(sum_div_tight),
        "correlation_rho_sweep_diverse_2400": {
            "grid": list(RHO_SWEEP_GRID),
            "by_rho": rho_sweep_by_rho,
            "records": rho_sweep_records,
        },
        "historical_mech03_npu_replay": {
            "quad_and_play_metrics": replay_quad_metrics,
            "evalmath_summary": _strip_heavy_audit_fields(ev_replay),
        },
    }
    summary_payload["summary_sha256"] = sha256_canonical(summary_payload)

    if write_artifacts:
        files: dict[str, dict[str, Any]] = {}

        b_p_bytes, b_p_sha = _write_jsonl(
            out_dir / "confirm_primary_bundles.jsonl",
            [r.episode_bundle for r in res_primary],
        )
        files["confirm_primary_bundles.jsonl"] = {"bytes": b_p_bytes, "sha256": b_p_sha, "records": len(res_primary)}

        b_d_bytes, b_d_sha = _write_jsonl(
            out_dir / "confirm_diverse_bundles.jsonl",
            [r.episode_bundle for r in res_div],
        )
        files["confirm_diverse_bundles.jsonl"] = {"bytes": b_d_bytes, "sha256": b_d_sha, "records": len(res_div)}

        b_r_bytes, b_r_sha = _write_jsonl(
            out_dir / "historical_mech03_replay_bundles.jsonl",
            [r.episode_bundle for r in res_replay],
        )
        files["historical_mech03_replay_bundles.jsonl"] = {"bytes": b_r_bytes, "sha256": b_r_sha, "records": len(res_replay)}

        s_bytes, s_sha = _write_json(out_dir / "tournament_summary.json", summary_payload)
        files["tournament_summary.json"] = {"bytes": s_bytes, "sha256": s_sha}

        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        f1 = plot_tournament_pareto_and_domains(ev_primary, fig_dir / "fig1_tournament_pareto_and_domains")
        f2 = plot_role_removal_and_shapley_mcr(ev_primary, ev_scaled, fig_dir / "fig2_role_removal_and_shapley_mcr")
        f3 = plot_falsifying_controls_and_correlation_phase(
            ev_div,
            rho_sweep_records,
            fig_dir / "fig3_falsifying_controls_and_correlation_phase",
        )
        for fig_map in (f1, f2, f3):
            for path_str in fig_map.values():
                p = Path(path_str)
                files[f"figures/{p.name}"] = {"bytes": p.stat().st_size, "sha256": _file_sha256(p)}

        manifest = {
            "schema": "ConstellationBench/constellation-04-manifest/v1",
            "experiment_id": EXPERIMENT_ID,
            "preregistration_sha256": prereg["preregistration_sha256"],
            "summary_sha256": summary_payload["summary_sha256"],
            "total_artifact_bytes": sum(v["bytes"] for v in files.values()),
            "total_bundles_validated": len(res_primary) + len(res_div) + len(res_replay),
            "files": files,
        }
        manifest["manifest_sha256"] = sha256_canonical(manifest)
        _write_json(out_dir / "manifest.json", manifest)

    return summary_payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CONSTELLATION-04 tournament orchestrator")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--evalmath-src", type=str, default=DEFAULT_EVALMATH_SRC_PATH)
    parser.add_argument("--freeze-prereg", action="store_true")
    parser.add_argument("--run-confirm", action="store_true")
    parser.add_argument("--replay-verify", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args(argv)

    if str(args.evalmath_src) not in sys.path:
        sys.path.insert(0, str(args.evalmath_src))

    if args.freeze_prereg:
        dev_tasks, confirm_tasks = build_dev_and_confirm_suites()
        forbidden = extract_forbidden_external_ids()
        disjointness = verify_suite_disjointness(dev_tasks, confirm_tasks, external_forbidden_ids=forbidden, strict=True)
        replay_tasks, replay_meta = load_mech03_npu_replay_tasks()
        anchors = load_historical_calibration_anchors()
        prereg = _build_preregistration_payload(dev_tasks, confirm_tasks, replay_meta, disjointness, anchors)
        out_path = args.out_dir / "preregistration_manifest.json"
        n_bytes, file_sha = _write_json(out_path, prereg)
        print(
            json.dumps(
                {
                    "action": "freeze_prereg",
                    "bytes": n_bytes,
                    "file_sha256": file_sha,
                    "preregistration_sha256": prereg["preregistration_sha256"],
                    "dev_roots": len({t.root_id for t in dev_tasks}),
                    "confirm_roots": len({t.root_id for t in confirm_tasks}),
                    "replay_plays": len(replay_tasks),
                },
                indent=2,
            )
        )
        return 0

    if args.run_confirm:
        summary = _execute_confirm_pipeline(
            out_dir=args.out_dir,
            evalmath_src_path=args.evalmath_src,
            write_artifacts=True,
            bootstrap_n=args.bootstrap,
        )
        print(
            json.dumps(
                {
                    "action": "run_confirm",
                    "summary_sha256": summary["summary_sha256"],
                    "preregistration_sha256": summary["preregistration_sha256"],
                    "primary_audit_status": summary["primary_matched_compact_2400"]["evalmath_team_utility_audit"]["status"],
                    "diverse_audit_status": summary["diverse_independent_2400"]["evalmath_team_utility_audit"]["status"],
                    "replay_audit_status": summary["historical_mech03_npu_replay"]["evalmath_summary"]["evalmath_team_utility_audit"]["status"],
                },
                indent=2,
            )
        )
        return 0

    if args.replay_verify:
        existing_path = args.out_dir / "tournament_summary.json"
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        recomputed = _execute_confirm_pipeline(
            out_dir=args.out_dir,
            evalmath_src_path=args.evalmath_src,
            write_artifacts=False,
            bootstrap_n=args.bootstrap,
        )
        match = existing["summary_sha256"] == recomputed["summary_sha256"]
        print(
            json.dumps(
                {
                    "action": "replay_verify",
                    "exact_match": match,
                    "existing_sha256": existing["summary_sha256"],
                    "recomputed_sha256": recomputed["summary_sha256"],
                },
                indent=2,
            )
        )
        return 0 if match else 1

    parser.error("Specify one of --freeze-prereg, --run-confirm, or --replay-verify")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
