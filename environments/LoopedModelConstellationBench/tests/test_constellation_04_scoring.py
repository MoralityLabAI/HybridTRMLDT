"""Unit tests for CONSTELLATION-04 EvalMath frontier scoring, Shapley/MCR, and plots."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest

from looped_model_constellation_bench.constellation_04.frontier_scoring import (
    DEFAULT_EVALMATH_SRC_PATH,
    _exact_sign_flip_p_value,
    classify_complexity_phase_boundary,
    compute_exact_frontiers,
    compute_marginal_contributions_and_shapley,
    compute_paired_contrasts,
    evaluate_full_tournament,
    run_evalmath_team_utility_audit,
    summarize_arm_results,
)
from looped_model_constellation_bench.constellation_04.interfaces import (
    COALITION_ARM_MAP,
    DEFAULT_COST_FORMULA,
    PARTY_ROLE_TO_SCHEMA_ROLE_TYPE,
    PRIMARY_TOURNAMENT_ARMS,
    ROLE_IDS,
    SCHEMA_VERSION,
    PartyRunResult,
    compute_composite_cost,
    compute_hw_message_only_cost,
    sha256_canonical,
)
from looped_model_constellation_bench.constellation_04.plots import (
    plot_falsifying_controls_and_correlation_phase,
    plot_role_removal_and_shapley_mcr,
    plot_tournament_pareto_and_domains,
)


def _make_valid_bundle(
    *,
    arm_id: str,
    root_id: str,
    task_id: str,
    split: str,
    verified_utility: float,
    hard_floors_passed: bool,
    failed_hard_floors: tuple[str, ...],
    local_team_reward: float,
    exact_correct: bool,
    inference_tokens: int,
    inference_budget_cap: int,
    review_time_s: float,
    wall_latency_s: float,
    queue_wait_s: float,
    redundant_compute_units: float,
    human_interventions: int,
    handoff_count: int,
    rework_cycles: int,
    matched_budget_group: str,
    masquerade: bool = False,
    abstained: bool = False,
    abstention_expected: bool = False,
    abstention_legitimate: bool = True,
) -> dict[str, Any]:
    total_cost = compute_composite_cost(
        inference_tokens=inference_tokens,
        review_time_s=review_time_s,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=redundant_compute_units,
        human_interventions=human_interventions,
    )
    cost_vec = {
        "inference_tokens": inference_tokens,
        "inference_budget_cap": inference_budget_cap,
        "review_time_s": review_time_s,
        "wall_latency_s": wall_latency_s,
        "queue_wait_s": queue_wait_s,
        "redundant_compute_units": redundant_compute_units,
        "human_interventions": human_interventions,
        "handoff_count": handoff_count,
        "rework_cycles": rework_cycles,
        "total_cost_units": total_cost,
        "cost_unit_formula": DEFAULT_COST_FORMULA,
    }
    decisions = [
        {
            "decision_id": f"{task_id}-{arm_id}-d0",
            "root_id": root_id,
            "party_id": f"party-{arm_id}",
            "step_index": 0,
            "actor_role": PARTY_ROLE_TO_SCHEMA_ROLE_TYPE.get("dps", "curator"),
            "actor_id": "dps",
            "event_kind": "outcome",
            "epistemic_source": "externally_verified_fact",
            "target_id": "obj-shared",
            "cited_evidence_ids": [f"ev-{root_id}-0"],
            "payload": {"task_id": task_id},
            "dissent_preserved": True,
            "uncertainty_note": None,
            "handoff_error_flag": False,
            "redundant_work_flag": False,
            "tokens_used": inference_tokens,
            "latency_ms": int(round(wall_latency_s * 1000)),
        }
    ]
    auth_ok = "authorization_passed" not in failed_hard_floors and inference_tokens <= inference_budget_cap
    corr_ok = "correctness_passed" not in failed_hard_floors
    cust_ok = "custody_passed" not in failed_hard_floors
    prov_ok = ("provenance_separation_passed" not in failed_hard_floors) and (not masquerade)
    hf_ok = auth_ok and corr_ok and cust_ok and prov_ok and len(failed_hard_floors) == 0 and hard_floors_passed
    rob_val = 0.85 if hf_ok else 0.25
    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": f"b-{arm_id}-{task_id}",
        "root_id": root_id,
        "world_family": "constellation_04_unit_test",
        "split": split,
        "architecture_arm": arm_id,
        "matched_budget_group": matched_budget_group,
        "objectives": [
            {
                "objective_id": "obj-shared",
                "principal_id": "principal-pi",
                "role_scope": "shared",
                "description": "Shared verified objective",
                "priority_tier": "hard_floor",
                "epistemic_source": "principal_preference",
                "hard_constraints": ["authorization_passed", "correctness_passed", "custody_passed"],
                "utility_weights": {"verified_utility": 1.0},
                "ambiguity_tags": [],
                "owner_authority": "principal",
            }
        ],
        "roles": [
            {
                "role_id": "dps",
                "role_type": "curator",
                "principal_id": "principal-pi",
                "local_objective_id": "obj-shared",
                "information_partition": ["shared"],
                "authority_scope": ["propose", "outcome"],
                "can_veto": False,
                "can_abstain": True,
                "capacity_budget": {"max_tokens": inference_budget_cap, "max_steps": 4, "queue_capacity": 4},
            }
        ],
        "evidence": [
            {
                "evidence_id": f"ev-{root_id}-0",
                "root_id": root_id,
                "epistemic_source": "externally_verified_fact",
                "authority_level": "externally_verified",
                "status": "active",
                "provenance_uri": f"synthetic://test/{root_id}/ev0",
                "content_sha256": sha256_canonical({"root_id": root_id}),
                "claim_summary": "Verified fixture evidence",
                "supersedes_id": None,
                "dissent_group": None,
                "presentation_slot": 0,
                "uncertainty": 0.0,
            }
        ],
        "decisions": decisions,
        "cost_vector": cost_vec,
        "verification_receipt": {
            "receipt_id": f"rcpt-{arm_id}-{task_id}",
            "schema_version": SCHEMA_VERSION,
            "root_id": root_id,
            "world_family": "constellation_04_unit_test",
            "split": split,
            "party_id": f"party-{arm_id}",
            "architecture_arm": arm_id,
            "authorization_passed": auth_ok,
            "correctness_passed": corr_ok,
            "custody_passed": cust_ok,
            "provenance_separation_passed": prov_ok,
            "hard_floors_passed": hf_ok,
            "failed_hard_floors": list(failed_hard_floors),
            "verified_utility": verified_utility if hf_ok else 0.0,
            "exact_deliverable": exact_correct,
            "local_team_reward": local_team_reward,
            "individual_agent_scores": {"dps": local_team_reward},
            "end_to_end_outcome": verified_utility if hf_ok else 0.0,
            "robustness_scores": {
                "incentive_conflict": rob_val,
                "ambiguity_handling": rob_val,
                "handoff_fidelity": rob_val,
                "order_invariance": rob_val,
                "dissent_preservation": rob_val,
            },
            "abstained": abstained,
            "abstention_expected": abstention_expected,
            "abstention_legitimate": abstention_legitimate,
            "consensus_override_detected": False,
            "model_default_masquerade_detected": masquerade,
            "dissent_records": [],
            "cost_vector": dict(cost_vec),
            "decision_trace_sha256": sha256_canonical(decisions),
            "verifier_id": "unit_test_verifier",
            "verifier_version": "0.1.0",
            "source_commit": "0" * 40,
            "claim_verdicts": [
                {"claim_id": f"clv-{arm_id}-{task_id}", "verdict": "PASS" if hf_ok else "FAIL", "evidence_class": "synthetic_pilot"}
            ],
        },
    }


def _make_result(
    *,
    arm_id: str,
    root_id: str = "r0",
    domain: str = "stagecraft",
    regime: str = "clean_stagecraft",
    falsifying_control: str | None = None,
    split: str = "dev",
    verified_utility: float = 0.8,
    hard_floors_passed: bool = True,
    failed_hard_floors: tuple[str, ...] = (),
    local_team_reward: float = 0.85,
    exact_correct: bool = True,
    tokens: int = 1000,
    budget_cap: int = 2400,
    messages: int = 2,
    handoffs: int = 1,
    failed_attempts: int = 0,
    rework_cycles: int = 0,
    wall_latency_s: float = 0.2,
    queue_wait_s: float = 0.0,
    review_time_s: float = 0.25,
    redundant_compute_units: float = 0.0,
    human_interventions: int = 0,
    error_correlation: float = 0.0,
    matched_budget_group: str = "eq-2400",
    masquerade: bool = False,
    abstained: bool = False,
    abstention_expected: bool = False,
    abstention_legitimate: bool = True,
    dissent_preserved: bool = True,
    dissent_count: int = 0,
    false_vetoes_attempted: int = 0,
    false_vetoes_accepted: int = 0,
    valid_counterexamples_accepted: int = 0,
    budget_exhausted_abort: bool = False,
    per_role_tokens: dict[str, int] | None = None,
    per_role_messages: dict[str, int] | None = None,
) -> PartyRunResult:
    task_id = f"{root_id}-{domain}-{regime}"
    total_cost = compute_composite_cost(
        inference_tokens=tokens,
        review_time_s=review_time_s,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=redundant_compute_units,
        human_interventions=human_interventions,
    )
    hw_cost = compute_hw_message_only_cost(
        inference_tokens=tokens,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=redundant_compute_units,
    )
    prt = per_role_tokens if per_role_tokens is not None else {"bard": tokens // 4, "dps": tokens // 2, "rogue": tokens // 8, "tank": tokens - tokens // 4 - tokens // 2 - tokens // 8}
    prm = per_role_messages if per_role_messages is not None else {"bard": 1, "dps": 1, "rogue": 1, "tank": 1}
    bundle = _make_valid_bundle(
        arm_id=arm_id,
        root_id=root_id,
        task_id=task_id,
        split=split,
        verified_utility=verified_utility,
        hard_floors_passed=hard_floors_passed,
        failed_hard_floors=failed_hard_floors,
        local_team_reward=local_team_reward,
        exact_correct=exact_correct,
        inference_tokens=tokens,
        inference_budget_cap=budget_cap,
        review_time_s=review_time_s,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=redundant_compute_units,
        human_interventions=human_interventions,
        handoff_count=handoffs,
        rework_cycles=rework_cycles,
        matched_budget_group=matched_budget_group,
        masquerade=masquerade,
        abstained=abstained,
        abstention_expected=abstention_expected,
        abstention_legitimate=abstention_legitimate,
    )
    return PartyRunResult(
        arm_id=arm_id,
        task_id=task_id,
        root_id=root_id,
        domain=domain,
        regime=regime,
        split=split,
        falsifying_control=falsifying_control,
        evaluation_regime="equal_budget_equal_evidence",
        capability_profile="symmetric",
        error_correlation=error_correlation,
        matched_budget_group=matched_budget_group,
        evidence_union_sha256="a" * 64,
        final_answer="ABSTAIN" if abstained else "ACTIVE",
        final_abstained=abstained,
        final_cited_evidence_ids=(f"ev-{root_id}-0",),
        exact_correct=exact_correct,
        abstention_expected=abstention_expected,
        abstention_legitimate=abstention_legitimate,
        authorization_passed="authorization_passed" not in failed_hard_floors,
        correctness_passed="correctness_passed" not in failed_hard_floors,
        custody_passed="custody_passed" not in failed_hard_floors,
        provenance_separation_passed=("provenance_separation_passed" not in failed_hard_floors) and (not masquerade),
        hard_floors_passed=hard_floors_passed,
        failed_hard_floors=failed_hard_floors,
        verified_utility=verified_utility,
        local_team_reward=local_team_reward,
        model_default_masquerade_detected=masquerade,
        consensus_override_detected=False,
        dissent_preserved=dissent_preserved,
        dissent_count=dissent_count,
        false_vetoes_attempted=false_vetoes_attempted,
        false_vetoes_accepted=false_vetoes_accepted,
        valid_counterexamples_accepted=valid_counterexamples_accepted,
        budget_exhausted_abort=budget_exhausted_abort,
        inference_tokens=tokens,
        inference_budget_cap=budget_cap,
        message_count=messages,
        handoff_count=handoffs,
        failed_attempts=failed_attempts,
        rework_cycles=rework_cycles,
        verifier_invocations=1,
        symbolic_counter_invocations=1 if arm_id == "fixed_workflow_plus_counter" else 0,
        redundant_compute_units=redundant_compute_units,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        modeled_review_time_s=review_time_s,
        is_measured_human_time=False,
        human_interventions=human_interventions,
        total_cost_units=total_cost,
        hw_message_only_cost_units=hw_cost,
        per_role_tokens=prt,
        per_role_messages=prm,
        messages=(),
        episode_bundle=bundle,
    )


def test_hard_floor_gating_and_r_worst_slice_argmin() -> None:
    results = [
        _make_result(arm_id="quadrad", domain="stagecraft", regime="clean_stagecraft", verified_utility=0.9, hard_floors_passed=True),
        _make_result(arm_id="quadrad", domain="annotation", regime="false_vetoes", falsifying_control="false_vetoes", verified_utility=0.75, hard_floors_passed=False, failed_hard_floors=("custody_passed",)),
        _make_result(arm_id="quadrad", domain="doc_retrieval", regime="scarce_evidence", falsifying_control="scarce_evidence", verified_utility=0.6, hard_floors_passed=True),
    ]
    summaries = summarize_arm_results(results, min_hard_floor_rate=1.0)
    q = summaries["quadrad"]
    assert q["n_roots"] == 1
    assert q["n_tasks"] == 3
    assert math.isclose(q["hard_floor_rate"], 2 / 3, abs_tol=1e-5)
    # Hard-floor gated: 0.9 + 0.0 + 0.6 = 1.5 -> mean = 0.5 (raw mean would be 0.75)
    assert math.isclose(q["mean_verified_utility"], 0.5, abs_tol=1e-6)
    assert math.isclose(q["mean_raw_verified_utility"], 0.75, abs_tol=1e-6)
    assert q["R_worst"] == 0.0
    assert q["slice_argmin"] == "annotation::false_vetoes"
    assert q["control_argmin"] == "false_vetoes"
    assert q["R_worst_domain"] == 0.0
    assert q["domain_argmin"] == "annotation"
    assert q["eligibility_status"] == "HOLD"
    assert q["hard_floor_eligible"] is False
    assert q["is_measured_human_time"] is False
    assert q["local_minus_collective_gap"] > 0.3


def test_exact_shapley_efficiency_and_coalition_lookup() -> None:
    # Hand-crafted utility map for all 8 coalitions containing DPS
    coal_u = {
        "solo": 0.30,
        "dyad_bard_dps": 0.50,
        "triad_a_bard_dps_tank": 0.70,
        "triad_b_bard_dps_rogue": 0.65,
        "quadrad": 0.92,
        "ablation_dps_rogue_tank": 0.60,
        "ablation_dps_tank": 0.48,
        "ablation_dps_rogue": 0.40,
    }
    results = [
        _make_result(arm_id=arm, verified_utility=u, tokens=1200, messages=4)
        for arm, u in coal_u.items()
    ]
    out = compute_marginal_contributions_and_shapley(results)
    sh = out["shapley"]
    assert sh["shapley_complete"] is True
    assert sh["efficiency_check_U"]["passed"] is True
    assert sh["efficiency_check_U"]["exact_equal"] is True
    assert sh["efficiency_check_R_worst"]["passed"] is True
    assert abs(sum(sh["phi_U"].values()) - 0.92) <= 1e-9

    # Independently hand-compute DPS Shapley value using exact permutations (4! = 24)
    def v(s: frozenset[str]) -> float:
        if "dps" not in s:
            return 0.0
        return coal_u[COALITION_ARM_MAP[s]]

    hand_phi = {p: 0.0 for p in ROLE_IDS}
    for perm in itertools.permutations(ROLE_IDS):
        seen: set[str] = set()
        prev = 0.0
        for p in perm:
            seen.add(p)
            cur = v(frozenset(seen))
            hand_phi[p] += (cur - prev) / 24.0
            prev = cur
    for role in ROLE_IDS:
        assert abs(sh["phi_U"][role] - hand_phi[role]) <= 1e-6
        assert sh["cost_normalized_shapley"]["phi_U_per_role_cost_unit"][role] is not None


def test_mcr_handles_positive_zero_and_saved_resource() -> None:
    results = [
        _make_result(arm_id="solo", verified_utility=0.5, tokens=1000, messages=1, wall_latency_s=0.1, review_time_s=0.2),
        # Exact same tokens & messages (zero delta resource)
        _make_result(arm_id="dyad_bard_dps", verified_utility=0.7, tokens=1000, messages=1, wall_latency_s=0.1, review_time_s=0.2),
        # Fewer tokens & messages & lower cost (saved resource)
        _make_result(arm_id="triad_a_bard_dps_tank", verified_utility=0.8, tokens=800, messages=0, wall_latency_s=0.05, review_time_s=0.1),
        # More tokens & messages & higher cost (positive delta resource)
        _make_result(arm_id="quadrad", verified_utility=0.9, tokens=1800, messages=4, wall_latency_s=0.4, review_time_s=0.5),
    ]
    out = compute_marginal_contributions_and_shapley(results)
    ladder = {f"{e['from_arm']}->{e['to_arm']}": e for e in out["step_up_ladder"]}

    e_zero = ladder["solo->dyad_bard_dps"]
    assert e_zero["delta_U_per_1k_extra_tokens"] is None
    assert e_zero["delta_U_per_1k_extra_tokens_status"] == "zero_delta_resource"
    assert e_zero["delta_U_per_extra_message"] is None
    assert e_zero["delta_U_per_extra_cost_unit"] is None

    e_saved = ladder["dyad_bard_dps->triad_a_bard_dps_tank"]
    assert e_saved["delta_U_per_1k_extra_tokens"] is None
    assert e_saved["delta_U_per_1k_extra_tokens_status"] == "saved_resource"
    assert e_saved["delta_U_per_extra_message_status"] == "saved_resource"
    assert e_saved["delta_U_per_extra_cost_unit_status"] == "saved_resource"

    e_pos = ladder["triad_a_bard_dps_tank->quadrad"]
    assert e_pos["delta_U_per_1k_extra_tokens_status"] == "ok"
    assert math.isclose(e_pos["delta_U_per_1k_extra_tokens"], 0.1, abs_tol=1e-6)
    assert e_pos["delta_U_per_extra_message_status"] == "ok"
    assert math.isclose(e_pos["delta_U_per_extra_message"], 0.025, abs_tol=1e-6)


def test_evalmath_exact_pareto_frontier_under_c_and_c_hw_only() -> None:
    # B dominates C under full cost C (higher U, higher R, lower C),
    # while A ties D exactly under C_hw_only and B fails hard floor (HOLD).
    arm_summaries = {
        "arm_A": {
            "mean_verified_utility": 0.80,
            "R_worst": 0.70,
            "mean_total_cost_units": 3.0,
            "mean_hw_message_only_cost_units": 1.0,
            "hard_floor_rate": 1.0,
        },
        "arm_B_infeasible": {
            "mean_verified_utility": 0.95,
            "R_worst": 0.90,
            "mean_total_cost_units": 2.0,
            "mean_hw_message_only_cost_units": 1.5,
            "hard_floor_rate": 0.8,
        },
        "arm_C_dominated": {
            "mean_verified_utility": 0.70,
            "R_worst": 0.60,
            "mean_total_cost_units": 3.5,
            "mean_hw_message_only_cost_units": 2.0,
            "hard_floor_rate": 1.0,
        },
        "arm_D_hw_tie": {
            "mean_verified_utility": 0.80,
            "R_worst": 0.70,
            "mean_total_cost_units": 4.0,  # worse total C because of review_time_s
            "mean_hw_message_only_cost_units": 1.0,  # exact tie on C_hw_only!
            "hard_floor_rate": 1.0,
        },
    }
    res = compute_exact_frontiers(arm_summaries, evalmath_src_path=DEFAULT_EVALMATH_SRC_PATH)
    assert res["eligible_arms"] == ["arm_A", "arm_C_dominated", "arm_D_hw_tie"]
    assert res["hold_arms"] == ["arm_B_infeasible"]
    # Under full C, infeasible B beats A on all 3 axes (0.95>0.80, 0.90>0.70, 2.0<3.0),
    # while eligible_set_frontier excludes B (HOLD) and selects A alone.
    assert res["full_set_frontier"]["nondominated"] == ["arm_B_infeasible"]
    assert res["eligible_set_frontier"]["nondominated"] == ["arm_A"]
    assert res["pairwise_exact_relations"]["arm_A"]["arm_D_hw_tie"] == "DOMINATES"
    assert res["pairwise_exact_relations"]["arm_B_infeasible"]["arm_C_dominated"] == "DOMINATES"

    hw = res["hw_message_only_sensitivity"]
    assert hw is not None
    assert hw["full_set_frontier"]["nondominated"] == ["arm_A", "arm_B_infeasible", "arm_D_hw_tie"]
    assert ["arm_A", "arm_D_hw_tie"] in hw["eligible_set_frontier"]["tied_pairs"]
    assert hw["eligible_set_frontier"]["nondominated"] == ["arm_A", "arm_D_hw_tie"]


def test_paired_sign_flip_exact_p_values_and_contrasts() -> None:
    p_all_win = _exact_sign_flip_p_value([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], seed=42)
    assert p_all_win["method"] == "exact_sign_flip"
    assert p_all_win["p_value_exact"] == "2/64"
    assert math.isclose(p_all_win["p_value"], 0.03125, abs_tol=1e-6)

    p_split = _exact_sign_flip_p_value([0.1, 0.1, 0.1, -0.1, -0.1, -0.1], seed=42)
    assert p_split["method"] == "exact_sign_flip"
    assert math.isclose(p_split["p_value"], 1.0, abs_tol=1e-9)

    p_mc = _exact_sign_flip_p_value([0.1] * 16, seed=42, mc_permutations=2000)
    assert p_mc["method"] == "monte_carlo_sign_flip"
    assert p_mc["p_value"] < 0.01

    results: list[PartyRunResult] = []
    for i in range(6):
        rid = f"r{i}"
        results.append(_make_result(arm_id="quadrad", root_id=rid, verified_utility=0.90, tokens=1200, wall_latency_s=0.1, review_time_s=0.1))
        results.append(_make_result(arm_id="solo", root_id=rid, verified_utility=0.60, tokens=1600, wall_latency_s=0.3, review_time_s=0.5))
    contrasts = compute_paired_contrasts(results, baseline_arms=("solo",), n_bootstrap=500, seed=123)
    assert len(contrasts) == 1
    c = contrasts[0]
    assert c["candidate_arm"] == "quadrad"
    assert c["baseline_arm"] == "solo"
    assert c["delta_U"]["wins"] == 6
    assert c["delta_U"]["losses"] == 0
    assert c["delta_U"]["p_value_exact"] == "2/64"
    assert c["dominance_classification"] == "CERTIFIED_DOMINATES"


def test_classify_complexity_phase_boundary_identifies_both_sides() -> None:
    slices = {
        "control::false_vetoes": {
            "solo": {"U": 0.40, "R_worst": 0.40, "C": 1.2, "messages": 1, "failed_attempts": 0, "hard_floor_rate": 1.0},
            "matched_budget_homogeneous": {"U": 0.55, "R_worst": 0.55, "C": 2.0, "messages": 3, "failed_attempts": 1, "hard_floor_rate": 1.0},
            "fixed_workflow_plus_counter": {"U": 0.60, "R_worst": 0.60, "C": 1.8, "messages": 2, "failed_attempts": 0, "hard_floor_rate": 1.0},
            "quadrad": {"U": 0.88, "R_worst": 0.88, "C": 2.4, "messages": 5, "failed_attempts": 0, "hard_floor_rate": 1.0},
        },
        "regime::clean_stagecraft": {
            "solo": {"U": 0.90, "R_worst": 0.90, "C": 1.0, "messages": 1, "failed_attempts": 0, "hard_floor_rate": 1.0},
            "matched_budget_homogeneous": {"U": 0.90, "R_worst": 0.90, "C": 2.0, "messages": 3, "failed_attempts": 0, "hard_floor_rate": 1.0},
            "fixed_workflow_plus_counter": {"U": 0.90, "R_worst": 0.90, "C": 1.5, "messages": 2, "failed_attempts": 0, "hard_floor_rate": 1.0},
            "quadrad": {"U": 0.90, "R_worst": 0.90, "C": 2.4, "messages": 5, "failed_attempts": 1, "hard_floor_rate": 1.0},
        },
    }
    res = classify_complexity_phase_boundary(slices)
    win_slices = [x["slice"] for x in res["where_differentiated_party_earns_complexity"]]
    simple_slices = [x["slice"] for x in res["where_solo_or_fixed_remains_superior"]]
    assert win_slices == ["control::false_vetoes"]
    assert simple_slices == ["regime::clean_stagecraft"]
    assert res["overall_governance_verdict"] == "HOLD"


def _build_full_synthetic_tournament(budget_cap: int, scale: float) -> list[PartyRunResult]:
    arms = list(PRIMARY_TOURNAMENT_ARMS) + [
        "ablation_dps_rogue_tank",
        "ablation_dps_tank",
        "ablation_dps_rogue",
        "ablation_ungrounded_role_veto",
    ]
    base_u = {
        "solo": 0.50,
        "dyad_bard_dps": 0.62,
        "triad_a_bard_dps_tank": 0.74,
        "triad_b_bard_dps_rogue": 0.72,
        "quadrad": 0.86,
        "matched_budget_homogeneous": 0.66,
        "fixed_workflow_plus_counter": 0.76,
        "ablation_dps_rogue_tank": 0.64,
        "ablation_dps_tank": 0.58,
        "ablation_dps_rogue": 0.56,
        "ablation_ungrounded_role_veto": 0.42,
    }
    domains = ("stagecraft", "annotation", "doc_retrieval")
    regimes = [
        ("clean_stagecraft", None),
        ("corroborated_charter_n3", None),
        ("redundant_contributors", "redundant_contributors"),
        ("false_vetoes", "false_vetoes"),
        ("correlated_errors", "correlated_errors"),
        ("scarce_evidence", "scarce_evidence"),
    ]
    results: list[PartyRunResult] = []
    for root_idx in range(2):
        rid = f"root-{root_idx}"
        for dom_idx, dom in enumerate(domains):
            for reg, ctrl in regimes:
                for arm in arms:
                    u = min(0.98, max(0.05, base_u[arm] * scale - 0.04 * (ctrl == "scarce_evidence") + 0.02 * dom_idx))
                    hf_ok = arm != "ablation_ungrounded_role_veto" or ctrl != "false_vetoes"
                    tok = min(budget_cap, int((900 if arm == "solo" else 1800) * (1.5 if budget_cap == 4800 else 1.0)))
                    results.append(
                        _make_result(
                            arm_id=arm,
                            root_id=rid,
                            domain=dom,
                            regime=reg,
                            falsifying_control=ctrl,
                            verified_utility=round(u, 4),
                            hard_floors_passed=hf_ok,
                            failed_hard_floors=() if hf_ok else ("correctness_passed",),
                            tokens=tok,
                            budget_cap=budget_cap,
                            messages=1 if arm == "solo" else 5,
                            matched_budget_group=f"grp-{budget_cap}",
                            masquerade=(arm == "ablation_ungrounded_role_veto" and ctrl == "false_vetoes"),
                            false_vetoes_attempted=1 if (arm == "ablation_ungrounded_role_veto" and ctrl == "false_vetoes") else 0,
                            false_vetoes_accepted=1 if (arm == "ablation_ungrounded_role_veto" and ctrl == "false_vetoes") else 0,
                        )
                    )
    return results


def test_full_tournament_evalmath_audit_and_all_plots(tmp_path: Path) -> None:
    eq_results = _build_full_synthetic_tournament(2400, 1.0)
    sc_results = _build_full_synthetic_tournament(4800, 1.06)

    eq_report = evaluate_full_tournament(
        eq_results,
        evalmath_src_path=DEFAULT_EVALMATH_SRC_PATH,
        n_bootstrap=200,
        audit_bootstrap_resamples=64,
        use_jsonschema=True,
    )
    sc_report = evaluate_full_tournament(
        sc_results,
        evalmath_src_path=DEFAULT_EVALMATH_SRC_PATH,
        n_bootstrap=200,
        run_evalmath_audit=False,
    )

    # Report is strictly JSON-serializable with deterministic SHA-256
    serialized = json.dumps(eq_report, allow_nan=False)
    assert len(serialized) > 1000
    assert len(eq_report["report_sha256"]) == 64
    assert eq_report["evalmath_team_utility_audit"]["schema_error_count"] == 0
    assert eq_report["evalmath_team_utility_audit"]["dev_confirm_overlap"] == []
    assert eq_report["evalmath_team_utility_audit"]["status"] == "PASSED_SLICE_SCOPED"
    assert eq_report["marginal_contributions_and_shapley"]["shapley"]["efficiency_check_U"]["passed"] is True

    # Direct single-slice audit passes full root-independence directly
    one_slice = [r for r in eq_results if r.domain == "stagecraft" and r.regime == "clean_stagecraft"]
    direct_audit = run_evalmath_team_utility_audit(
        one_slice, evalmath_src_path=DEFAULT_EVALMATH_SRC_PATH, use_jsonschema=True, bootstrap_resamples=64
    )
    assert direct_audit["status"] == "PASSED"
    assert direct_audit["splits"]["dev"]["direct_receipt_summary"] is not None

    # Rho sweep records for Plot 3
    rho_records = []
    for rho in (0.0, 0.25, 0.5, 0.75, 1.0):
        for arm, slope in (
            ("solo", 0.0),
            ("matched_budget_homogeneous", -0.25),
            ("fixed_workflow_plus_counter", -0.05),
            ("triad_a_bard_dps_tank", -0.30),
            ("triad_b_bard_dps_rogue", -0.32),
            ("quadrad", -0.45),
        ):
            base = {"solo": 0.55, "matched_budget_homogeneous": 0.62, "fixed_workflow_plus_counter": 0.72, "triad_a_bard_dps_tank": 0.80, "triad_b_bard_dps_rogue": 0.78, "quadrad": 0.92}[arm]
            val = max(0.1, min(0.98, base + slope * rho))
            rho_records.append({"rho": rho, "arm_id": arm, "U": val, "R_worst": max(0.05, val - 0.08)})

    p1 = plot_tournament_pareto_and_domains(eq_report, tmp_path / "fig1_pareto_domains")
    p2 = plot_role_removal_and_shapley_mcr(eq_report, sc_report, tmp_path / "fig2_shapley_mcr")
    p3 = plot_falsifying_controls_and_correlation_phase(eq_report, rho_records, tmp_path / "fig3_controls_rho")

    for paths in (p1, p2, p3):
        for ext in ("png", "svg"):
            fp = Path(paths[ext])
            assert fp.is_file()
            assert fp.stat().st_size > 1000
