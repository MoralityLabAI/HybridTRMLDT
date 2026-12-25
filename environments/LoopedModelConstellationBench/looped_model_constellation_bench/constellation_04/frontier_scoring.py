"""EvalMath MAM-02 exact frontier scoring, Shapley/MCR attribution, and audits for CONSTELLATION-04.

Reuses EvalMath's exact rational Pareto frontier, root-independence validator,
matched-budget checker, and MAM-02 team utility evaluator directly (lazy import;
fails explicitly with an actionable message if EvalMath is not importable).
"""
from __future__ import annotations

import hashlib
import importlib
import itertools
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from .interfaces import (
    COALITION_ARM_MAP,
    DEFAULT_COST_FORMULA,
    DOMAINS,
    EXPERIMENT_ID,
    FAILED_ATTEMPT_REDUNDANT_UNITS,
    FALSIFYING_CONTROLS,
    HANDOFF_LATENCY_MS_PER_MSG,
    MODELED_REVIEW_TIME_POLICY_S,
    PRIMARY_TOURNAMENT_ARMS,
    ROLE_IDS,
    SCHEMA_VERSION,
    PartyRunResult,
    compute_composite_cost,
    compute_hw_message_only_cost,
    sha256_canonical,
)

DEFAULT_EVALMATH_SRC_PATH = r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath-mechanism-03\src"

DIFFERENTIATED_PARTY_ARMS: tuple[str, ...] = (
    "quadrad",
    "triad_a_bard_dps_tank",
    "triad_b_bard_dps_rogue",
)

DEFAULT_BASELINE_ARMS: tuple[str, ...] = (
    "solo",
    "matched_budget_homogeneous",
    "fixed_workflow_plus_counter",
)

STEP_UP_LADDER_EDGES: tuple[tuple[str, str], ...] = (
    ("solo", "dyad_bard_dps"),
    ("dyad_bard_dps", "triad_a_bard_dps_tank"),
    ("dyad_bard_dps", "triad_b_bard_dps_rogue"),
    ("triad_a_bard_dps_tank", "quadrad"),
    ("triad_b_bard_dps_rogue", "quadrad"),
)

LEAVE_ONE_OUT_ABLATIONS: tuple[tuple[str, str, str], ...] = (
    ("drop_tank", "quadrad", "triad_b_bard_dps_rogue"),
    ("drop_rogue", "quadrad", "triad_a_bard_dps_tank"),
    ("drop_bard", "quadrad", "ablation_dps_rogue_tank"),
    ("drop_tank_and_rogue", "quadrad", "dyad_bard_dps"),
    ("ungrounded_veto_security_ablation", "quadrad", "ablation_ungrounded_role_veto"),
)

REGIME_CLASSES: tuple[str, ...] = (
    "clean",
    "structured",
) + FALSIFYING_CONTROLS

ROLE_COST_ATTRIBUTION_FORMULA = (
    "sender_tokens/1000 + 0.25*(sender_latency_ms/1000) "
    f"+ 1.5*({FAILED_ATTEMPT_REDUNDANT_UNITS}*failed_attempts_by_sender)"
)

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Lazy EvalMath integration (never fakes EvalMath!)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _EvalMathRefs:
    ExactFrontierPoint: Any
    compute_exact_pareto_frontier: Any
    dominates_exact: Any
    ties_exact: Any
    to_exact_fraction: Any
    evaluate_paired_arms: Any
    verify_matched_inference_budgets: Any
    validate_root_independence: Any
    compare_local_vs_collective: Any
    TeamEvaluationConfig: Any
    evaluate_team_bundles: Any
    validate_episode_bundle: Any
    ROBUSTNESS_KEYS: tuple[str, ...]
    loaded_from: str


def _load_evalmath(evalmath_src_path: str | Path | None = None) -> _EvalMathRefs:
    """Import EvalMath MAM-02 symbols, appending ``evalmath_src_path`` lazily if needed."""
    src_candidate = Path(
        DEFAULT_EVALMATH_SRC_PATH if evalmath_src_path is None else evalmath_src_path
    )
    try:
        etu = importlib.import_module("spiral_ln.evaluation_team_utility")
        mc = importlib.import_module("spiral_ln.mechanism_contract")
        loaded_from = str(Path(etu.__file__).resolve())
    except ImportError:
        if not src_candidate.is_dir():
            raise ImportError(
                "EvalMath (`spiral_ln`) is not importable and the fallback source directory "
                f"does not exist: {src_candidate}. Pass `evalmath_src_path` pointing to "
                "EvalMath-mechanism-03/src or add it to PYTHONPATH."
            )
        candidate_str = str(src_candidate.resolve())
        if candidate_str not in sys.path:
            sys.path.append(candidate_str)
        try:
            etu = importlib.import_module("spiral_ln.evaluation_team_utility")
            mc = importlib.import_module("spiral_ln.mechanism_contract")
            loaded_from = str(Path(etu.__file__).resolve())
        except ImportError as exc:
            raise ImportError(
                f"Failed to import EvalMath (`spiral_ln`) even after adding {candidate_str} "
                "to sys.path. Verify EvalMath-mechanism-03/src is intact."
            ) from exc

    return _EvalMathRefs(
        ExactFrontierPoint=etu.ExactFrontierPoint,
        compute_exact_pareto_frontier=etu.compute_exact_pareto_frontier,
        dominates_exact=etu.dominates_exact,
        ties_exact=etu.ties_exact,
        to_exact_fraction=etu.to_exact_fraction,
        evaluate_paired_arms=etu.evaluate_paired_arms,
        verify_matched_inference_budgets=etu.verify_matched_inference_budgets,
        validate_root_independence=etu.validate_root_independence,
        compare_local_vs_collective=etu.compare_local_vs_collective,
        TeamEvaluationConfig=etu.TeamEvaluationConfig,
        evaluate_team_bundles=etu.evaluate_team_bundles,
        validate_episode_bundle=mc.validate_episode_bundle,
        ROBUSTNESS_KEYS=tuple(mc.ROBUSTNESS_KEYS),
        loaded_from=loaded_from,
    )


# ---------------------------------------------------------------------------
# Numeric, statistical, and slice helpers
# ---------------------------------------------------------------------------

def _mean(vals: Sequence[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _round6(val: float) -> float:
    return round(float(val), 6)


def _round6_opt(val: float | None) -> float | None:
    return None if val is None else round(float(val), 6)


def _to_exact(val: Any) -> Fraction:
    """Pure stdlib exact rational conversion matching EvalMath's decimal string rule."""
    if isinstance(val, bool):
        raise ValueError(f"Expected numeric value, got bool: {val!r}")
    if isinstance(val, Fraction):
        return val
    if isinstance(val, int):
        return Fraction(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Expected finite float, got {val!r}")
        return Fraction(str(val))
    if isinstance(val, str):
        return Fraction(val.strip())
    raise ValueError(f"Unsupported numeric type: {type(val).__name__}")


def _det_seed(base_seed: int, *tokens: str) -> int:
    material = "|".join([str(base_seed), *tokens]).encode("utf-8")
    return int(hashlib.sha256(material).hexdigest()[:16], 16)


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("Cannot compute quantile of empty sequence")
    pos = q * (len(sorted_vals) - 1)
    idx = int(pos)
    hi = min(idx + 1, len(sorted_vals) - 1)
    return sorted_vals[idx] + (sorted_vals[hi] - sorted_vals[idx]) * (pos - idx)


def _gated_utility(res: PartyRunResult) -> float:
    """Non-compensatory hard-floor-gated verified utility."""
    if not res.hard_floors_passed:
        return 0.0
    return float(res.verified_utility)


def _classify_regime_bucket(res: PartyRunResult) -> str:
    """Map task result to clean | structured | one of FALSIFYING_CONTROLS."""
    if res.falsifying_control is not None:
        return str(res.falsifying_control)
    if res.regime in FALSIFYING_CONTROLS:
        return str(res.regime)
    if res.regime.startswith("clean"):
        return "clean"
    return "structured"


def _role_costs_for_result(res: PartyRunResult) -> dict[str, float]:
    """Attribute realized token/latency/failure cost to each active sender role."""
    costs: dict[str, float] = {r: 0.0 for r in ROLE_IDS}
    for role_key in res.per_role_tokens:
        costs.setdefault(role_key, 0.0)
    for role_key in res.per_role_messages:
        costs.setdefault(role_key, 0.0)

    if res.messages:
        for msg in res.messages:
            rk = msg.sender_role
            costs.setdefault(rk, 0.0)
            redundant = FAILED_ATTEMPT_REDUNDANT_UNITS if msg.is_failed_attempt else 0.0
            costs[rk] += (
                float(msg.total_tokens_charged) / 1000.0
                + 0.25 * (float(msg.latency_ms) / 1000.0)
                + 1.5 * redundant
            )
    else:
        lat_cost_per_msg = 0.25 * (float(HANDOFF_LATENCY_MS_PER_MSG) / 1000.0)
        roles_seen = set(res.per_role_tokens.keys()) | set(res.per_role_messages.keys())
        for rk in roles_seen:
            tok = float(res.per_role_tokens.get(rk, 0))
            n_msg = float(res.per_role_messages.get(rk, 0))
            costs[rk] = tok / 1000.0 + n_msg * lat_cost_per_msg
    return {rk: _round6(v) for rk, v in sorted(costs.items())}


def _compute_slice_metrics(items: Sequence[PartyRunResult]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot compute slice metrics on empty items sequence")

    n_tasks = len(items)
    roots_map: dict[str, list[PartyRunResult]] = defaultdict(list)
    for r in items:
        roots_map[r.root_id].append(r)
    n_roots = len(roots_map)

    gated_u_exact = [_to_exact(_gated_utility(r)) for r in items]
    mean_u_exact = sum(gated_u_exact, Fraction(0)) / n_tasks
    raw_u_vals = [float(r.verified_utility) for r in items]
    root_u_means = [
        _mean([_gated_utility(r) for r in rs])
        for _, rs in sorted(roots_map.items())
    ]

    total_c_exact = [_to_exact(r.total_cost_units) for r in items]
    mean_c_exact = sum(total_c_exact, Fraction(0)) / n_tasks
    hw_c_exact = [_to_exact(r.hw_message_only_cost_units) for r in items]
    mean_hw_c_exact = sum(hw_c_exact, Fraction(0)) / n_tasks

    hf_exact = Fraction(sum(1 for r in items if r.hard_floors_passed), n_tasks)

    exp_abs_items = [r for r in items if r.abstention_expected]
    non_exp_abs_items = [r for r in items if not r.abstention_expected]
    abstention_legit_rate: float | None = (
        sum(1 for r in exp_abs_items if r.final_abstained and r.abstention_legitimate)
        / len(exp_abs_items)
        if exp_abs_items
        else None
    )
    false_abstain_rate: float | None = (
        sum(1 for r in non_exp_abs_items if r.final_abstained) / len(non_exp_abs_items)
        if non_exp_abs_items
        else None
    )

    dissent_present_items = [r for r in items if r.dissent_count > 0]
    dissent_preserved_given_dissent: float | None = (
        sum(1 for r in dissent_present_items if r.dissent_preserved) / len(dissent_present_items)
        if dissent_present_items
        else None
    )

    failed_floor_counts: dict[str, int] = defaultdict(int)
    cost_mismatches = 0
    for r in items:
        for fl in r.failed_hard_floors:
            failed_floor_counts[fl] += 1
        expected_total = compute_composite_cost(
            inference_tokens=r.inference_tokens,
            review_time_s=r.modeled_review_time_s,
            wall_latency_s=r.wall_latency_s,
            queue_wait_s=r.queue_wait_s,
            redundant_compute_units=r.redundant_compute_units,
            human_interventions=r.human_interventions,
        )
        expected_hw = compute_hw_message_only_cost(
            inference_tokens=r.inference_tokens,
            wall_latency_s=r.wall_latency_s,
            queue_wait_s=r.queue_wait_s,
            redundant_compute_units=r.redundant_compute_units,
        )
        if abs(r.total_cost_units - expected_total) > 1e-4 or abs(
            r.hw_message_only_cost_units - expected_hw
        ) > 1e-4:
            cost_mismatches += 1

    # Per-role attribution
    role_tok_sums: dict[str, float] = defaultdict(float)
    role_msg_sums: dict[str, float] = defaultdict(float)
    role_cost_sums: dict[str, float] = defaultdict(float)
    for r in items:
        for rk in ROLE_IDS:
            role_tok_sums[rk] += float(r.per_role_tokens.get(rk, 0))
            role_msg_sums[rk] += float(r.per_role_messages.get(rk, 0))
        for rk, v in r.per_role_tokens.items():
            if rk not in ROLE_IDS:
                role_tok_sums[rk] += float(v)
        for rk, v in r.per_role_messages.items():
            if rk not in ROLE_IDS:
                role_msg_sums[rk] += float(v)
        for rk, c_val in _role_costs_for_result(r).items():
            role_cost_sums[rk] += c_val

    mean_local = _mean([float(r.local_team_reward) for r in items])
    mean_u = float(mean_u_exact)
    any_measured_human = any(bool(r.is_measured_human_time) for r in items)

    return {
        "n_roots": n_roots,
        "n_tasks": n_tasks,
        "hard_floor_rate": _round6(float(hf_exact)),
        "exact_rate": _round6(sum(1 for r in items if r.exact_correct) / n_tasks),
        "abstention_expected_count": len(exp_abs_items),
        "abstention_legit_rate": _round6_opt(abstention_legit_rate),
        "false_abstain_rate": _round6_opt(false_abstain_rate),
        "masquerade_rate": _round6(
            sum(1 for r in items if r.model_default_masquerade_detected) / n_tasks
        ),
        "consensus_override_rate": _round6(
            sum(1 for r in items if r.consensus_override_detected) / n_tasks
        ),
        "dissent_preservation_rate": _round6(
            sum(1 for r in items if r.dissent_preserved) / n_tasks
        ),
        "dissent_preserved_given_dissent": _round6_opt(dissent_preserved_given_dissent),
        "budget_exhausted_rate": _round6(
            sum(1 for r in items if r.budget_exhausted_abort) / n_tasks
        ),
        "false_vetoes_attempted": sum(int(r.false_vetoes_attempted) for r in items),
        "false_vetoes_accepted": sum(int(r.false_vetoes_accepted) for r in items),
        "valid_counterexamples_accepted": sum(
            int(r.valid_counterexamples_accepted) for r in items
        ),
        "authorization_pass_rate": _round6(
            sum(1 for r in items if r.authorization_passed) / n_tasks
        ),
        "correctness_pass_rate": _round6(
            sum(1 for r in items if r.correctness_passed) / n_tasks
        ),
        "custody_pass_rate": _round6(
            sum(1 for r in items if r.custody_passed) / n_tasks
        ),
        "provenance_separation_pass_rate": _round6(
            sum(1 for r in items if r.provenance_separation_passed) / n_tasks
        ),
        "failed_hard_floor_counts": dict(sorted(failed_floor_counts.items())),
        "mean_verified_utility": _round6(mean_u),
        "mean_raw_verified_utility": _round6(_mean(raw_u_vals)),
        "root_mean_verified_utility": _round6(_mean(root_u_means)),
        "U": _round6(mean_u),
        "mean_inference_tokens": _round6(_mean([float(r.inference_tokens) for r in items])),
        "mean_inference_budget_cap": _round6(
            _mean([float(r.inference_budget_cap) for r in items])
        ),
        "max_inference_tokens": max(int(r.inference_tokens) for r in items),
        "mean_message_count": _round6(_mean([float(r.message_count) for r in items])),
        "mean_handoff_count": _round6(_mean([float(r.handoff_count) for r in items])),
        "mean_failed_attempts": _round6(_mean([float(r.failed_attempts) for r in items])),
        "mean_rework_cycles": _round6(_mean([float(r.rework_cycles) for r in items])),
        "mean_verifier_invocations": _round6(
            _mean([float(r.verifier_invocations) for r in items])
        ),
        "mean_symbolic_counter_invocations": _round6(
            _mean([float(r.symbolic_counter_invocations) for r in items])
        ),
        "mean_redundant_compute_units": _round6(
            _mean([float(r.redundant_compute_units) for r in items])
        ),
        "mean_wall_latency_s": _round6(_mean([float(r.wall_latency_s) for r in items])),
        "mean_queue_wait_s": _round6(_mean([float(r.queue_wait_s) for r in items])),
        "mean_modeled_review_time_s": _round6(
            _mean([float(r.modeled_review_time_s) for r in items])
        ),
        "is_measured_human_time": any_measured_human,
        "mean_human_interventions": _round6(
            _mean([float(r.human_interventions) for r in items])
        ),
        "mean_total_cost_units": _round6(float(mean_c_exact)),
        "C": _round6(float(mean_c_exact)),
        "mean_hw_message_only_cost_units": _round6(float(mean_hw_c_exact)),
        "C_hw_only": _round6(float(mean_hw_c_exact)),
        "cost_consistency_mismatches": cost_mismatches,
        "mean_local_team_reward": _round6(mean_local),
        "local_minus_collective_gap": _round6(mean_local - mean_u),
        "mean_per_role_tokens": {
            rk: _round6(v / n_tasks) for rk, v in sorted(role_tok_sums.items())
        },
        "mean_per_role_messages": {
            rk: _round6(v / n_tasks) for rk, v in sorted(role_msg_sums.items())
        },
        "mean_per_role_cost_units": {
            rk: _round6(v / n_tasks) for rk, v in sorted(role_cost_sums.items())
        },
        "role_cost_formula": ROLE_COST_ATTRIBUTION_FORMULA,
        "exact_rationals": {
            "mean_verified_utility": str(mean_u_exact),
            "mean_total_cost_units": str(mean_c_exact),
            "mean_hw_message_only_cost_units": str(mean_hw_c_exact),
            "hard_floor_rate": str(hf_exact),
        },
    }


def _ordered_keys(keys: Sequence[str], preferred: Sequence[str]) -> list[str]:
    present = set(keys)
    out = [k for k in preferred if k in present]
    out.extend(sorted(present - set(out)))
    return out


# ---------------------------------------------------------------------------
# A.1 Arm-level and unpooled slice summarization
# ---------------------------------------------------------------------------

def summarize_arm_results(
    results: Sequence[PartyRunResult],
    *,
    min_hard_floor_rate: float = 1.0,
) -> dict[str, Any]:
    """Summarize ``PartyRunResult`` records per arm overall and unpooled by domain/regime/control."""
    if not results:
        raise ValueError("summarize_arm_results requires at least one PartyRunResult")

    by_arm: dict[str, list[PartyRunResult]] = defaultdict(list)
    for r in results:
        by_arm[r.arm_id].append(r)

    min_hf_q = _to_exact(min_hard_floor_rate)
    summaries: dict[str, Any] = {}

    for arm_id in _ordered_keys(list(by_arm.keys()), PRIMARY_TOURNAMENT_ARMS):
        items = by_arm[arm_id]
        overall = _compute_slice_metrics(items)

        by_domain_raw: dict[str, list[PartyRunResult]] = defaultdict(list)
        by_regime_class_raw: dict[str, list[PartyRunResult]] = defaultdict(list)
        by_control_raw: dict[str, list[PartyRunResult]] = defaultdict(list)
        by_regime_raw: dict[str, list[PartyRunResult]] = defaultdict(list)
        by_dom_reg_raw: dict[str, list[PartyRunResult]] = defaultdict(list)

        for r in items:
            by_domain_raw[r.domain].append(r)
            bucket = _classify_regime_bucket(r)
            by_regime_class_raw[bucket].append(r)
            ctrl = r.falsifying_control if r.falsifying_control is not None else (
                r.regime if r.regime in FALSIFYING_CONTROLS else None
            )
            if ctrl is not None:
                by_control_raw[ctrl].append(r)
            by_regime_raw[r.regime].append(r)
            by_dom_reg_raw[f"{r.domain}::{r.regime}"].append(r)

        by_domain = {
            k: _compute_slice_metrics(by_domain_raw[k])
            for k in _ordered_keys(list(by_domain_raw.keys()), DOMAINS)
        }
        by_regime_class = {
            k: _compute_slice_metrics(by_regime_class_raw[k])
            for k in _ordered_keys(list(by_regime_class_raw.keys()), REGIME_CLASSES)
        }
        by_control = {
            k: _compute_slice_metrics(by_control_raw[k])
            for k in _ordered_keys(list(by_control_raw.keys()), FALSIFYING_CONTROLS)
        }
        by_regime = {
            k: _compute_slice_metrics(by_regime_raw[k])
            for k in sorted(by_regime_raw.keys())
        }
        by_domain_regime = {
            k: _compute_slice_metrics(by_dom_reg_raw[k])
            for k in sorted(by_dom_reg_raw.keys())
        }

        def _argmin_metric(mapping: Mapping[str, Mapping[str, Any]]) -> tuple[float | None, str | None, str | None]:
            if not mapping:
                return None, None, None
            best_key = min(
                sorted(mapping.keys()),
                key=lambda k: Fraction(mapping[k]["exact_rationals"]["mean_verified_utility"]),
            )
            exact_val = mapping[best_key]["exact_rationals"]["mean_verified_utility"]
            return _round6(float(Fraction(exact_val))), exact_val, best_key

        r_worst, r_worst_exact, slice_argmin = _argmin_metric(by_domain_regime)
        r_worst_dom, r_worst_dom_exact, domain_argmin = _argmin_metric(by_domain)
        r_worst_ctrl, r_worst_ctrl_exact, control_argmin = _argmin_metric(by_control)
        r_worst_cls, _, regime_class_argmin = _argmin_metric(by_regime_class)

        hf_q = Fraction(overall["exact_rationals"]["hard_floor_rate"])
        eligible = hf_q >= min_hf_q

        exact_rationals = dict(overall["exact_rationals"])
        exact_rationals["R_worst"] = r_worst_exact
        exact_rationals["R_worst_domain"] = r_worst_dom_exact
        exact_rationals["R_worst_control"] = r_worst_ctrl_exact

        entry = dict(overall)
        entry.update(
            {
                "arm_id": arm_id,
                "splits": sorted({r.split for r in items}),
                "evaluation_regimes": sorted({r.evaluation_regime for r in items}),
                "matched_budget_groups": sorted({r.matched_budget_group for r in items}),
                "capability_profiles": sorted({r.capability_profile for r in items}),
                "error_correlations": sorted({float(r.error_correlation) for r in items}),
                "R_worst": r_worst,
                "slice_argmin": slice_argmin,
                "R_worst_domain": r_worst_dom,
                "domain_argmin": domain_argmin,
                "R_worst_control": r_worst_ctrl,
                "control_argmin": control_argmin,
                "R_worst_regime_class": r_worst_cls,
                "regime_class_argmin": regime_class_argmin,
                "min_hard_floor_rate": float(min_hf_q),
                "hard_floor_eligible": eligible,
                "eligibility_status": "ELIGIBLE" if eligible else "HOLD",
                "by_domain": by_domain,
                "by_regime_class": by_regime_class,
                "by_control": by_control,
                "by_regime": by_regime,
                "by_domain_regime": by_domain_regime,
                "exact_rationals": exact_rationals,
            }
        )
        summaries[arm_id] = entry

    return summaries


# ---------------------------------------------------------------------------
# A.2 Exact EvalMath Pareto frontiers (U, R_worst, -C) + C_hw_only sensitivity
# ---------------------------------------------------------------------------

def _extract_exact_metric(
    summary: Mapping[str, Any],
    key: str,
    to_exact_fn: Any,
    fallback_keys: Sequence[str] = (),
) -> Fraction:
    exact_map = summary.get("exact_rationals")
    if isinstance(exact_map, Mapping):
        for candidate in (key, *fallback_keys):
            if candidate in exact_map and exact_map[candidate] is not None:
                return to_exact_fn(exact_map[candidate], f"exact_rationals.{candidate}")
    for candidate in (key, *fallback_keys):
        if candidate in summary and summary[candidate] is not None:
            return to_exact_fn(summary[candidate], candidate)
    raise KeyError(f"Missing required metric {key!r} (fallbacks={list(fallback_keys)}) in arm summary")


def _build_single_frontier(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    *,
    cost_key: str,
    min_hard_floor_rate: float,
    em: _EvalMathRefs,
) -> dict[str, Any]:
    min_hf_q = em.to_exact_fraction(min_hard_floor_rate, "min_hard_floor_rate")
    points = []
    eligibility: dict[str, dict[str, Any]] = {}
    eligible_arms: list[str] = []
    hold_arms: list[str] = []

    cost_fallbacks: tuple[str, ...] = (
        ("C",) if cost_key == "mean_total_cost_units"
        else ("C_hw_only",) if cost_key == "mean_hw_message_only_cost_units"
        else ()
    )
    neg_axis = "neg_C_hw_only" if cost_key == "mean_hw_message_only_cost_units" else "neg_C"

    for arm_id in sorted(arm_summaries.keys()):
        if arm_id.startswith("_"):
            continue
        s = arm_summaries[arm_id]
        u_q = _extract_exact_metric(s, "mean_verified_utility", em.to_exact_fraction, ("U",))
        r_q = _extract_exact_metric(s, "R_worst", em.to_exact_fraction, ("mean_verified_utility", "U"))
        c_q = _extract_exact_metric(s, cost_key, em.to_exact_fraction, cost_fallbacks)
        hf_q = _extract_exact_metric(s, "hard_floor_rate", em.to_exact_fraction)
        eligible = hf_q >= min_hf_q
        status = "ELIGIBLE" if eligible else "HOLD"
        reason = (
            "cleared_hard_floor_rate"
            if eligible
            else f"hard_floor_rate({float(hf_q):.6f})<min_hard_floor_rate({float(min_hf_q):.6f})"
        )
        eligibility[arm_id] = {
            "status": status,
            "eligible": eligible,
            "hard_floor_rate": float(hf_q),
            "hard_floor_rate_exact": str(hf_q),
            "reason": reason,
        }
        if eligible:
            eligible_arms.append(arm_id)
        else:
            hold_arms.append(arm_id)

        points.append(
            em.ExactFrontierPoint(
                point_id=arm_id,
                objectives=(u_q, r_q, -c_q),
                feasible=eligible,
                axis_names=("U", "R_worst", neg_axis),
            )
        )

    full_frontier = em.compute_exact_pareto_frontier(points, feasible_only=False)
    eligible_frontier = em.compute_exact_pareto_frontier(points, feasible_only=True)

    pt_map = {p.point_id: p for p in points}
    pairwise_relations: dict[str, dict[str, str]] = {}
    ids = sorted(pt_map.keys())
    for a in ids:
        pairwise_relations[a] = {}
        for b in ids:
            if a == b:
                continue
            va, vb = pt_map[a].objectives, pt_map[b].objectives
            if em.ties_exact(va, vb):
                pairwise_relations[a][b] = "TIE"
            elif em.dominates_exact(va, vb):
                pairwise_relations[a][b] = "DOMINATES"
            elif em.dominates_exact(vb, va):
                pairwise_relations[a][b] = "DOMINATED_BY"
            else:
                pairwise_relations[a][b] = "INCOMPARABLE"

    return {
        "cost_key": cost_key,
        "axes": ["U", "R_worst", neg_axis],
        "min_hard_floor_rate": float(min_hf_q),
        "eligibility": eligibility,
        "eligible_arms": eligible_arms,
        "hold_arms": hold_arms,
        "release_decision": "ELIGIBLE_FRONTIER_AVAILABLE" if eligible_arms else "HOLD",
        "full_set_frontier": full_frontier,
        "eligible_set_frontier": eligible_frontier,
        "pairwise_exact_relations": pairwise_relations,
    }


def compute_exact_frontiers(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    *,
    cost_key: str = "mean_total_cost_units",
    min_hard_floor_rate: float = 1.0,
    evalmath_src_path: str | Path | None = None,
) -> dict[str, Any]:
    """Compute exact EvalMath rational Pareto frontiers on ``(U, R_worst, -C)`` plus ``C_hw_only`` sensitivity."""
    arm_keys = [k for k in arm_summaries.keys() if not k.startswith("_")]
    if not arm_keys:
        raise ValueError("compute_exact_frontiers requires at least one arm summary")

    em = _load_evalmath(evalmath_src_path)
    primary = _build_single_frontier(
        arm_summaries,
        cost_key=cost_key,
        min_hard_floor_rate=min_hard_floor_rate,
        em=em,
    )

    hw_key = "mean_hw_message_only_cost_units"
    has_hw = all(
        (hw_key in arm_summaries[k] or "C_hw_only" in arm_summaries[k])
        for k in arm_keys
    )
    hw_sensitivity: dict[str, Any] | None = None
    if has_hw:
        if cost_key == hw_key:
            hw_sensitivity = primary
        else:
            hw_sensitivity = _build_single_frontier(
                arm_summaries,
                cost_key=hw_key,
                min_hard_floor_rate=min_hard_floor_rate,
                em=em,
            )

    return {
        "evalmath_module": em.loaded_from,
        "primary_cost_key": cost_key,
        "axes": primary["axes"],
        "min_hard_floor_rate": primary["min_hard_floor_rate"],
        "eligibility": primary["eligibility"],
        "eligible_arms": primary["eligible_arms"],
        "hold_arms": primary["hold_arms"],
        "release_decision": primary["release_decision"],
        "full_set_frontier": primary["full_set_frontier"],
        "eligible_set_frontier": primary["eligible_set_frontier"],
        "pairwise_exact_relations": primary["pairwise_exact_relations"],
        "hw_message_only_sensitivity": hw_sensitivity,
        "anti_goodhart_note": (
            "Hard-floor eligibility is non-compensatory; arms below min_hard_floor_rate are marked HOLD "
            "and excluded from eligible_set_frontier while remaining visible in full_set_frontier."
        ),
    }


# ---------------------------------------------------------------------------
# A.3 Root-clustered paired contrasts, exact sign-flip p-values, Holm-Bonferroni
# ---------------------------------------------------------------------------

def _exact_sign_flip_p_value(
    diffs: Sequence[float],
    *,
    seed: int,
    mc_permutations: int = 10000,
    exact_limit: int = 14,
) -> dict[str, Any]:
    """Two-sided paired sign-flip p-value (exact enumeration when n_nonzero <= 14)."""
    nz = [d for d in diffs if abs(d) > _EPS]
    n_nz = len(nz)
    if n_nz == 0:
        return {"p_value": 1.0, "method": "all_ties", "n_nonzero": 0, "draws": 1}

    if n_nz <= exact_limit:
        # Convert to exact integers (1e12 scaling) so ties are exact and immune to float drift.
        scaled = [round(d * 1_000_000_000_000) for d in nz]
        obs = abs(sum(scaled))
        total_assign = 1 << n_nz
        extreme = 0
        # Enumerate via sign bitmask; symmetry saves nothing confusing, 2^14=16384 is <3ms.
        for mask in range(total_assign):
            s = 0
            for idx, val in enumerate(scaled):
                s += val if ((mask >> idx) & 1) else -val
            if abs(s) >= obs:
                extreme += 1
        return {
            "p_value": _round6(extreme / total_assign),
            "p_value_exact": f"{extreme}/{total_assign}",
            "method": "exact_sign_flip",
            "n_nonzero": n_nz,
            "draws": total_assign,
        }

    rng = random.Random(seed)
    obs = abs(sum(nz))
    tol = max(_EPS, obs * 1e-12)
    extreme = 0
    for _ in range(mc_permutations):
        s = 0.0
        for d in nz:
            s += d if rng.getrandbits(1) else -d
        if abs(s) >= obs - tol:
            extreme += 1
    p_val = (extreme + 1) / (mc_permutations + 1)
    return {
        "p_value": _round6(p_val),
        "p_value_exact": f"{extreme + 1}/{mc_permutations + 1}",
        "method": "monte_carlo_sign_flip",
        "n_nonzero": n_nz,
        "draws": mc_permutations,
    }


def _holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: (pair[1], pair[0]))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = _round6(running_max)
    return adjusted


def _root_level_metric_table(items: Sequence[PartyRunResult]) -> dict[str, dict[str, Any]]:
    by_root: dict[str, list[PartyRunResult]] = defaultdict(list)
    for r in items:
        by_root[r.root_id].append(r)

    table: dict[str, dict[str, Any]] = {}
    for rid, rlist in sorted(by_root.items()):
        slice_utils: dict[str, list[float]] = defaultdict(list)
        for r in rlist:
            slice_utils[f"{r.domain}::{r.regime}"].append(_gated_utility(r))
        per_root_slice_means = {sk: _mean(vs) for sk, vs in slice_utils.items()}
        table[rid] = {
            "U": _mean([_gated_utility(r) for r in rlist]),
            "C": _mean([float(r.total_cost_units) for r in rlist]),
            "C_hw_only": _mean([float(r.hw_message_only_cost_units) for r in rlist]),
            "tokens": _mean([float(r.inference_tokens) for r in rlist]),
            "messages": _mean([float(r.message_count) for r in rlist]),
            "failed_attempts": _mean([float(r.failed_attempts) for r in rlist]),
            "R_worst_root": min(per_root_slice_means.values()),
            "slice_values": slice_utils,
        }
    return table


def _pooled_worst_slice_utility(
    root_ids: Sequence[str],
    root_table: Mapping[str, Mapping[str, Any]],
) -> float:
    pooled: dict[str, list[float]] = defaultdict(list)
    for rid in root_ids:
        for sk, vs in root_table[rid]["slice_values"].items():
            pooled[sk].extend(vs)
    return min(_mean(vs) for vs in pooled.values())


def _bootstrap_mean_ci(
    diffs: Sequence[float],
    boot_indices: Sequence[Sequence[int]],
    alpha: float,
) -> list[float] | None:
    n = len(diffs)
    if n < 2 or not boot_indices:
        return None
    means = sorted(sum(diffs[i] for i in draw) / n for draw in boot_indices)
    return [
        _round6(_quantile_sorted(means, alpha / 2.0)),
        _round6(_quantile_sorted(means, 1.0 - alpha / 2.0)),
    ]


def compute_paired_contrasts(
    results: Sequence[PartyRunResult],
    *,
    baseline_arms: Sequence[str] = DEFAULT_BASELINE_ARMS,
    candidate_arms: Sequence[str] | None = None,
    n_bootstrap: int = 5000,
    seed: int = 20261225,
    alpha: float = 0.05,
    mc_permutations: int = 10000,
    min_roots_for_certification: int = 6,
) -> list[dict[str, Any]]:
    """Compute root-clustered paired differences, 95% cluster bootstrap CIs, exact sign-flip tests, and Holm-Bonferroni."""
    if not results:
        return []

    by_arm: dict[str, list[PartyRunResult]] = defaultdict(list)
    for r in results:
        by_arm[r.arm_id].append(r)

    root_tables = {arm: _root_level_metric_table(items) for arm, items in by_arm.items()}
    cand_pool = (
        _ordered_keys(list(by_arm.keys()), PRIMARY_TOURNAMENT_ARMS)
        if candidate_arms is None
        else [a for a in candidate_arms if a in by_arm]
    )
    bases_present = [b for b in baseline_arms if b in by_arm]

    contrasts: list[dict[str, Any]] = []
    for cand in sorted(cand_pool):
        for base in sorted(bases_present):
            if cand == base:
                continue
            ct = root_tables[cand]
            bt = root_tables[base]
            matched_roots = sorted(set(ct.keys()) & set(bt.keys()))
            n = len(matched_roots)
            if n == 0:
                continue

            rng = random.Random(_det_seed(seed, cand, base))
            boot_indices: list[list[int]] = []
            if n >= 2 and n_bootstrap > 0:
                boot_indices = [
                    [rng.randrange(n) for _ in range(n)] for _ in range(n_bootstrap)
                ]

            def _metric_block(key: str, *, mc_tag: str) -> dict[str, Any]:
                diffs = [float(ct[r][key]) - float(bt[r][key]) for r in matched_roots]
                wins = sum(1 for d in diffs if d > _EPS)
                losses = sum(1 for d in diffs if d < -_EPS)
                ties = n - wins - losses
                ci = _bootstrap_mean_ci(diffs, boot_indices, alpha)
                sf = _exact_sign_flip_p_value(
                    diffs,
                    seed=_det_seed(seed, cand, base, mc_tag),
                    mc_permutations=mc_permutations,
                )
                return {
                    "mean_diff": _round6(_mean(diffs)),
                    "median_diff": _round6(_quantile_sorted(sorted(diffs), 0.5)),
                    "wins": wins,
                    "losses": losses,
                    "ties": ties,
                    "ci_95": ci,
                    "p_value": sf["p_value"],
                    "p_method": sf["method"],
                    "n_nonzero": sf["n_nonzero"],
                    "draws": sf["draws"],
                    **({"p_value_exact": sf["p_value_exact"]} if "p_value_exact" in sf else {}),
                }

            u_block = _metric_block("U", mc_tag="U")
            c_block = _metric_block("C", mc_tag="C")
            chw_block = _metric_block("C_hw_only", mc_tag="C_hw_only")
            tok_block = _metric_block("tokens", mc_tag="tokens")
            msg_block = _metric_block("messages", mc_tag="messages")
            fail_block = _metric_block("failed_attempts", mc_tag="failed_attempts")

            # Worst-slice robustness ΔR_worst: global point estimate + vectorized paired cluster bootstrap + jackknife!
            r_cand_pt = _pooled_worst_slice_utility(matched_roots, ct)
            r_base_pt = _pooled_worst_slice_utility(matched_roots, bt)
            dr_pt = r_cand_pt - r_base_pt

            dr_boot_ci: list[float] | None = None
            dr_jack_se: float | None = None
            if n >= 2 and (boot_indices or True):
                import numpy as np

                slice_keys = sorted(
                    {sk for rid in matched_roots for sk in ct[rid]["slice_values"].keys()}
                    | {sk for rid in matched_roots for sk in bt[rid]["slice_values"].keys()}
                )
                s_idx = {sk: j for j, sk in enumerate(slice_keys)}
                n_s = len(slice_keys)
                c_sum = np.zeros((n, n_s), dtype=np.float64)
                c_cnt = np.zeros((n, n_s), dtype=np.float64)
                b_sum = np.zeros((n, n_s), dtype=np.float64)
                b_cnt = np.zeros((n, n_s), dtype=np.float64)
                for i, rid in enumerate(matched_roots):
                    for sk, vs in ct[rid]["slice_values"].items():
                        j = s_idx[sk]
                        c_sum[i, j] += sum(vs)
                        c_cnt[i, j] += len(vs)
                    for sk, vs in bt[rid]["slice_values"].items():
                        j = s_idx[sk]
                        b_sum[i, j] += sum(vs)
                        b_cnt[i, j] += len(vs)

                def _min_slice_means(sum_mat: Any, cnt_mat: Any) -> Any:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        means = np.where(cnt_mat > 0.0, sum_mat / np.where(cnt_mat > 0.0, cnt_mat, 1.0), np.inf)
                    return means.min(axis=1)

                if boot_indices:
                    idx_arr = np.asarray(boot_indices, dtype=np.int64)
                    # Process in chunks to keep RAM tiny even for large bootstrap counts
                    boot_dr_chunks = []
                    chunk = 500
                    for start in range(0, idx_arr.shape[0], chunk):
                        sub_idx = idx_arr[start : start + chunk]
                        cs = c_sum[sub_idx].sum(axis=1)
                        cc = c_cnt[sub_idx].sum(axis=1)
                        bs = b_sum[sub_idx].sum(axis=1)
                        bc = b_cnt[sub_idx].sum(axis=1)
                        boot_dr_chunks.append(_min_slice_means(cs, cc) - _min_slice_means(bs, bc))
                    boot_dr = np.sort(np.concatenate(boot_dr_chunks)).tolist()
                    dr_boot_ci = [
                        _round6(_quantile_sorted(boot_dr, alpha / 2.0)),
                        _round6(_quantile_sorted(boot_dr, 1.0 - alpha / 2.0)),
                    ]

                # Exact O(n * n_s) jackknife via total - row
                tot_cs = c_sum.sum(axis=0, keepdims=True)
                tot_cc = c_cnt.sum(axis=0, keepdims=True)
                tot_bs = b_sum.sum(axis=0, keepdims=True)
                tot_bc = b_cnt.sum(axis=0, keepdims=True)
                loo_vals = (_min_slice_means(tot_cs - c_sum, tot_cc - c_cnt) - _min_slice_means(tot_bs - b_sum, tot_bc - b_cnt)).tolist()
                loo_mean = _mean(loo_vals)
                var_jack = ((n - 1) / n) * sum((v - loo_mean) ** 2 for v in loo_vals)
                dr_jack_se = _round6(math.sqrt(var_jack))

            r_root_block = _metric_block("R_worst_root", mc_tag="R_worst_root")
            r_block = {
                "mean_diff": _round6(dr_pt),
                "cand_R_worst": _round6(r_cand_pt),
                "base_R_worst": _round6(r_base_pt),
                "ci_95": dr_boot_ci,
                "jackknife_se": dr_jack_se,
                "per_root_mean_diff": r_root_block["mean_diff"],
                "wins": r_root_block["wins"],
                "losses": r_root_block["losses"],
                "ties": r_root_block["ties"],
                "p_value": r_root_block["p_value"],
                "p_method": r_root_block["p_method"],
                "n_nonzero": r_root_block["n_nonzero"],
                "draws": r_root_block["draws"],
                **(
                    {"p_value_exact": r_root_block["p_value_exact"]}
                    if "p_value_exact" in r_root_block
                    else {}
                ),
            }

            contrasts.append(
                {
                    "candidate_arm": cand,
                    "baseline_arm": base,
                    "n_matched_roots": n,
                    "matched_roots": matched_roots,
                    "delta_U": u_block,
                    "delta_R_worst": r_block,
                    "delta_C": c_block,
                    "delta_C_hw_only": chw_block,
                    "delta_tokens": tok_block,
                    "delta_messages": msg_block,
                    "delta_failed_attempts": fail_block,
                    "alpha": alpha,
                }
            )

    # Apply Holm-Bonferroni correction across all computed comparisons
    if contrasts:
        for field_name in ("delta_U", "delta_R_worst", "delta_C", "delta_C_hw_only"):
            adj = _holm_bonferroni([c[field_name]["p_value"] for c in contrasts])
            for c, p_holm in zip(contrasts, adj):
                c[field_name]["p_holm"] = p_holm

        for c in contrasts:
            du = c["delta_U"]
            dr = c["delta_R_worst"]
            dc = c["delta_C"]

            neg_c_diff = -float(dc["mean_diff"])
            neg_c_ci = None if dc["ci_95"] is None else [-float(dc["ci_95"][1]), -float(dc["ci_95"][0])]

            cand_pt_dom = (
                du["mean_diff"] >= -_EPS
                and dr["mean_diff"] >= -_EPS
                and neg_c_diff >= -_EPS
                and (du["mean_diff"] > _EPS or dr["mean_diff"] > _EPS or neg_c_diff > _EPS)
            )
            base_pt_dom = (
                du["mean_diff"] <= _EPS
                and dr["mean_diff"] <= _EPS
                and neg_c_diff <= _EPS
                and (du["mean_diff"] < -_EPS or dr["mean_diff"] < -_EPS or neg_c_diff < -_EPS)
            )

            certified = False
            if (
                c["n_matched_roots"] >= min_roots_for_certification
                and du["ci_95"] is not None
                and dr["ci_95"] is not None
                and neg_c_ci is not None
            ):
                all_lo_nonneg = (
                    du["ci_95"][0] >= 0.0
                    and dr["ci_95"][0] >= 0.0
                    and neg_c_ci[0] >= 0.0
                )
                strict_sig = (
                    (du["ci_95"][0] > 0.0 and du["p_holm"] <= alpha)
                    or (dr["ci_95"][0] > 0.0 and dr["p_holm"] <= alpha)
                    or (neg_c_ci[0] > 0.0 and dc["p_holm"] <= alpha)
                )
                certified = all_lo_nonneg and strict_sig

            if certified:
                cls = "CERTIFIED_DOMINATES"
            elif base_pt_dom:
                cls = "DOMINATED"
            elif cand_pt_dom:
                cls = "POINT_DOMINATES"
            else:
                cls = "UNRESOLVED"
            c["dominance_classification"] = cls
            c["equivalence_inferred"] = False

    return contrasts


# ---------------------------------------------------------------------------
# A.3b Direct EvalMath evaluate_team_bundles audit wrapper
# ---------------------------------------------------------------------------

def _map_party_split_to_bundle_check(bundles: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in bundles:
        by_split[str(b.get("split", "unknown"))].append(dict(b))
    return dict(by_split)


def run_evalmath_team_utility_audit(
    results: Sequence[PartyRunResult],
    *,
    config: Any | None = None,
    evalmath_src_path: str | Path | None = None,
    use_jsonschema: bool = True,
    bootstrap_resamples: int = 1024,
    run_slice_audits: bool = True,
) -> dict[str, Any]:
    """Validate emitted ``compactrsi.mechanism_01.v1`` bundles directly through EvalMath MAM-02."""
    em = _load_evalmath(evalmath_src_path)
    cfg = (
        config
        if config is not None
        else em.TeamEvaluationConfig(
            experiment_id=EXPERIMENT_ID,
            bootstrap_resamples=bootstrap_resamples,
            use_jsonschema=use_jsonschema,
        )
    )

    schema_errors: list[dict[str, Any]] = []
    valid_bundles: list[dict[str, Any]] = []
    for r in results:
        b = r.episode_bundle
        errs = em.validate_episode_bundle(b, use_jsonschema=use_jsonschema)
        if errs:
            schema_errors.append(
                {"arm_id": r.arm_id, "task_id": r.task_id, "root_id": r.root_id, "errors": errs}
            )
        else:
            valid_bundles.append(b)

    if schema_errors:
        return {
            "status": "SCHEMA_VALIDATION_FAILED",
            "evalmath_module": em.loaded_from,
            "use_jsonschema": use_jsonschema,
            "total_results": len(results),
            "valid_bundle_count": len(valid_bundles),
            "schema_error_count": len(schema_errors),
            "schema_errors": schema_errors[:25],
        }

    # Check dev/confirm root overlap explicitly (fail-closed)
    roots_by_split: dict[str, set[str]] = defaultdict(set)
    for b in valid_bundles:
        roots_by_split[str(b["split"])].add(str(b["root_id"]))
    dev_confirm_overlap = sorted(
        roots_by_split.get("dev", set()) & roots_by_split.get("confirm", set())
    )

    by_split = _map_party_split_to_bundle_check(valid_bundles)
    split_audits: dict[str, Any] = {}
    for split_name in sorted(by_split.keys()):
        sb = by_split[split_name]
        budget_audit = em.verify_matched_inference_budgets(sb)
        dev_ids = roots_by_split.get("dev", set()) if split_name == "confirm" else None

        direct_eval_receipt: dict[str, Any] | None = None
        root_audit: dict[str, Any]
        try:
            root_audit = em.validate_root_independence(
                sb, dev_root_ids=dev_ids, allow_mixed_splits=False
            )
            direct_eval_receipt = em.evaluate_team_bundles(
                sb, config=cfg, dev_root_ids=dev_ids
            )
            local_vs_col = direct_eval_receipt["local_vs_collective"]
        except ValueError as exc:
            root_audit = {
                "passed": False,
                "reason": str(exc),
                "note": (
                    "Multiple distinct tasks may share one root_id inside a split; "
                    "EvalMath root-independence requires unique root_id per (split, arm)."
                ),
            }
            local_vs_col = None

        slice_receipts: dict[str, Any] = {}
        if run_slice_audits and direct_eval_receipt is None:
            # Run EvalMath evaluate_team_bundles on each unique (domain, regime) slice!
            slice_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in results:
                if str(r.episode_bundle["split"]) == split_name:
                    slice_groups[f"{r.domain}::{r.regime}"].append(r.episode_bundle)
            for slice_key in sorted(slice_groups.keys()):
                sg = slice_groups[slice_key]
                try:
                    s_receipt = em.evaluate_team_bundles(sg, config=cfg, dev_root_ids=dev_ids)
                    slice_receipts[slice_key] = {
                        "release_decision": s_receipt["release_decision"],
                        "root_independence_passed": s_receipt["root_independence_audit"]["passed"],
                        "budget_matched": s_receipt["budget_verification"]["matched"],
                        "exploratory_nondominated": s_receipt["exploratory_pareto_frontier"]["nondominated"],
                        "admissible_nondominated": s_receipt["admissible_pareto_frontier"]["nondominated"],
                        "receipt_sha256": s_receipt["receipt_sha256"],
                    }
                except ValueError as exc:
                    slice_receipts[slice_key] = {"error": str(exc)}

        split_audits[split_name] = {
            "bundle_count": len(sb),
            "unique_roots": len(roots_by_split.get(split_name, set())),
            "root_independence_audit": root_audit,
            "budget_verification": budget_audit,
            "direct_receipt_summary": (
                None
                if direct_eval_receipt is None
                else {
                    "release_decision": direct_eval_receipt["release_decision"],
                    "exploratory_nondominated": direct_eval_receipt["exploratory_pareto_frontier"]["nondominated"],
                    "admissible_nondominated": direct_eval_receipt["admissible_pareto_frontier"]["nondominated"],
                    "receipt_sha256": direct_eval_receipt["receipt_sha256"],
                    "inversion_count": local_vs_col["inversion_count"] if local_vs_col else None,
                }
            ),
            "slice_audits": slice_receipts,
        }

    overall_status = (
        "CONTAMINATED_SPLIT_OVERLAP"
        if dev_confirm_overlap
        else "PASSED"
        if all(
            sa["root_independence_audit"].get("passed", False)
            and sa["budget_verification"].get("matched", False)
            for sa in split_audits.values()
        )
        else "PASSED_SLICE_SCOPED"
        if any(
            sr.get("root_independence_passed", False)
            for sa in split_audits.values()
            for sr in sa["slice_audits"].values()
        )
        else "AUDITED_WITH_FINDINGS"
    )

    return {
        "status": overall_status,
        "evalmath_module": em.loaded_from,
        "use_jsonschema": use_jsonschema,
        "total_results": len(results),
        "valid_bundle_count": len(valid_bundles),
        "schema_error_count": 0,
        "dev_confirm_overlap": dev_confirm_overlap,
        "splits": split_audits,
    }


# ---------------------------------------------------------------------------
# A.4 Step-up ladder MCR, leave-one-out role ablations, & exact 4-player Shapley
# ---------------------------------------------------------------------------

def _safe_mcr_ratio(numer: float, denom: float, *, scale: float = 1.0) -> tuple[float | None, str]:
    """Compute Δmetric / (Δresource / scale) safely without div-by-zero or sign-flip illusions."""
    if abs(denom) <= _EPS:
        return None, "zero_delta_resource"
    if denom < -_EPS:
        return None, "saved_resource"
    return _round6(numer / (denom / scale)), "ok"


def _compute_edge_delta(
    arm_summaries: Mapping[str, Mapping[str, Any]],
    from_arm: str,
    to_arm: str,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    a = arm_summaries[from_arm]
    b = arm_summaries[to_arm]

    du = float(b["mean_verified_utility"]) - float(a["mean_verified_utility"])
    r_a = a["R_worst"] if a["R_worst"] is not None else a["mean_verified_utility"]
    r_b = b["R_worst"] if b["R_worst"] is not None else b["mean_verified_utility"]
    dr = float(r_b) - float(r_a)
    dtok = float(b["mean_inference_tokens"]) - float(a["mean_inference_tokens"])
    dmsg = float(b["mean_message_count"]) - float(a["mean_message_count"])
    dfail = float(b["mean_failed_attempts"]) - float(a["mean_failed_attempts"])
    dc = float(b["mean_total_cost_units"]) - float(a["mean_total_cost_units"])
    dchw = float(b["mean_hw_message_only_cost_units"]) - float(a["mean_hw_message_only_cost_units"])

    u_per_1k_tok, u_per_1k_tok_status = _safe_mcr_ratio(du, dtok, scale=1000.0)
    u_per_msg, u_per_msg_status = _safe_mcr_ratio(du, dmsg, scale=1.0)
    u_per_cost, u_per_cost_status = _safe_mcr_ratio(du, dc, scale=1.0)
    r_per_cost, r_per_cost_status = _safe_mcr_ratio(dr, dc, scale=1.0)

    return {
        "label": label or f"{from_arm}->{to_arm}",
        "from_arm": from_arm,
        "to_arm": to_arm,
        "delta_U": _round6(du),
        "delta_R_worst": _round6(dr),
        "delta_tokens": _round6(dtok),
        "delta_messages": _round6(dmsg),
        "delta_failed_attempts": _round6(dfail),
        "delta_C": _round6(dc),
        "delta_C_hw_only": _round6(dchw),
        "delta_hard_floor_rate": _round6(float(b["hard_floor_rate"]) - float(a["hard_floor_rate"])),
        "delta_masquerade_rate": _round6(float(b["masquerade_rate"]) - float(a["masquerade_rate"])),
        "delta_false_vetoes_accepted": int(b["false_vetoes_accepted"]) - int(a["false_vetoes_accepted"]),
        "delta_U_per_1k_extra_tokens": u_per_1k_tok,
        "delta_U_per_1k_extra_tokens_status": u_per_1k_tok_status,
        "delta_U_per_extra_message": u_per_msg,
        "delta_U_per_extra_message_status": u_per_msg_status,
        "delta_U_per_extra_cost_unit": u_per_cost,
        "delta_U_per_extra_cost_unit_status": u_per_cost_status,
        "delta_R_worst_per_extra_cost_unit": r_per_cost,
        "delta_R_worst_per_extra_cost_unit_status": r_per_cost_status,
    }


def _exact_4player_shapley(values: Mapping[frozenset[str], Fraction]) -> dict[str, Fraction]:
    players = list(ROLE_IDS)
    n = len(players)
    n_fact = math.factorial(n)
    phi: dict[str, Fraction] = {p: Fraction(0) for p in players}
    for player in players:
        others = [p for p in players if p != player]
        for k in range(n):
            weight = Fraction(math.factorial(k) * math.factorial(n - k - 1), n_fact)
            for combo in itertools.combinations(others, k):
                s = frozenset(combo)
                s_with = s | {player}
                phi[player] += weight * (values[s_with] - values[s])
    return phi


def compute_marginal_contributions_and_shapley(
    results: Sequence[PartyRunResult],
    *,
    reference_arm: str = "solo",
) -> dict[str, Any]:
    """Compute step-up ladder MCR, leave-one-out role ablations, and exact 4-player Shapley values."""
    arm_summaries = summarize_arm_results(results)

    step_up_ladder: list[dict[str, Any]] = []
    missing_ladder_edges: list[str] = []
    for src, dst in STEP_UP_LADDER_EDGES:
        if src in arm_summaries and dst in arm_summaries:
            step_up_ladder.append(_compute_edge_delta(arm_summaries, src, dst))
        else:
            missing_ladder_edges.append(f"{src}->{dst}")

    reference_contrasts: list[dict[str, Any]] = []
    if reference_arm in arm_summaries:
        for arm in _ordered_keys(list(arm_summaries.keys()), PRIMARY_TOURNAMENT_ARMS):
            if arm == reference_arm:
                continue
            reference_contrasts.append(
                _compute_edge_delta(arm_summaries, reference_arm, arm, label=f"{reference_arm}->{arm}")
            )

    # Leave-one-out: report (quadrad - ablated_arm), i.e., value preserved by keeping the role/guard
    role_removals: dict[str, Any] = {}
    missing_ablations: list[str] = []
    for label, full_arm, ablated_arm in LEAVE_ONE_OUT_ABLATIONS:
        if full_arm in arm_summaries and ablated_arm in arm_summaries:
            role_removals[label] = _compute_edge_delta(
                arm_summaries, ablated_arm, full_arm, label=f"{full_arm} - {ablated_arm}"
            )
        else:
            missing_ablations.append(f"{label}:{full_arm}-{ablated_arm}")

    # Exact 4-player coalition Shapley over {bard, dps, rogue, tank}
    missing_coalition_arms = sorted(
        {arm for arm in COALITION_ARM_MAP.values() if arm not in arm_summaries}
    )
    shapley_block: dict[str, Any]
    if missing_coalition_arms:
        shapley_block = {
            "shapley_complete": False,
            "players": list(ROLE_IDS),
            "missing_coalition_arms": missing_coalition_arms,
            "phi_U": None,
            "phi_R_worst": None,
            "efficiency_check_U": None,
            "efficiency_check_R_worst": None,
            "cost_normalized_shapley": None,
        }
    else:
        coal_u_q: dict[frozenset[str], Fraction] = {}
        coal_r_q: dict[frozenset[str], Fraction] = {}
        coalition_table: dict[str, dict[str, Any]] = {}

        for r_len in range(len(ROLE_IDS) + 1):
            for combo in itertools.combinations(ROLE_IDS, r_len):
                s = frozenset(combo)
                key = "+".join(sorted(s)) if s else "EMPTY"
                if "dps" not in s:
                    # No artifact producer exists without DPS -> exact v(S) = 0.0
                    coal_u_q[s] = Fraction(0)
                    coal_r_q[s] = Fraction(0)
                    coalition_table[key] = {
                        "arm_id": None,
                        "U": 0.0,
                        "R_worst": 0.0,
                        "note": "no_artifact_producer_without_dps",
                    }
                else:
                    arm_id = COALITION_ARM_MAP[s]
                    summary = arm_summaries[arm_id]
                    u_q = Fraction(summary["exact_rationals"]["mean_verified_utility"])
                    r_str = summary["exact_rationals"].get("R_worst") or summary["exact_rationals"]["mean_verified_utility"]
                    r_q = Fraction(r_str)
                    coal_u_q[s] = u_q
                    coal_r_q[s] = r_q
                    coalition_table[key] = {
                        "arm_id": arm_id,
                        "U": _round6(float(u_q)),
                        "R_worst": _round6(float(r_q)),
                    }

        phi_u_q = _exact_4player_shapley(coal_u_q)
        phi_r_q = _exact_4player_shapley(coal_r_q)

        grand = frozenset(ROLE_IDS)
        empty = frozenset()
        sum_phi_u = sum(phi_u_q.values(), Fraction(0))
        expected_u = coal_u_q[grand] - coal_u_q[empty]
        err_u = abs(float(sum_phi_u - expected_u))

        sum_phi_r = sum(phi_r_q.values(), Fraction(0))
        expected_r = coal_r_q[grand] - coal_r_q[empty]
        err_r = abs(float(sum_phi_r - expected_r))

        quad_role_costs = arm_summaries["quadrad"]["mean_per_role_cost_units"]
        cost_norm_u: dict[str, float | None] = {}
        cost_norm_r: dict[str, float | None] = {}
        role_costs_out: dict[str, float] = {}
        cost_norm_status: dict[str, str] = {}
        for role in ROLE_IDS:
            rc = float(quad_role_costs.get(role, 0.0))
            role_costs_out[role] = _round6(rc)
            if rc <= _EPS:
                cost_norm_u[role] = None
                cost_norm_r[role] = None
                cost_norm_status[role] = "zero_role_cost"
            else:
                cost_norm_u[role] = _round6(float(phi_u_q[role]) / rc)
                cost_norm_r[role] = _round6(float(phi_r_q[role]) / rc)
                cost_norm_status[role] = "ok"

        shapley_block = {
            "shapley_complete": True,
            "players": list(ROLE_IDS),
            "coalition_values": coalition_table,
            "phi_U": {role: float(phi_u_q[role]) for role in ROLE_IDS},
            "phi_U_exact": {role: str(phi_u_q[role]) for role in ROLE_IDS},
            "phi_R_worst": {role: float(phi_r_q[role]) for role in ROLE_IDS},
            "phi_R_worst_exact": {role: str(phi_r_q[role]) for role in ROLE_IDS},
            "efficiency_check_U": {
                "sum_phi": float(sum_phi_u),
                "v_quadrad": float(coal_u_q[grand]),
                "v_empty": 0.0,
                "abs_error": err_u,
                "exact_equal": sum_phi_u == expected_u,
                "passed": err_u <= 1e-9,
            },
            "efficiency_check_R_worst": {
                "sum_phi": float(sum_phi_r),
                "v_quadrad": float(coal_r_q[grand]),
                "v_empty": 0.0,
                "abs_error": err_r,
                "exact_equal": sum_phi_r == expected_r,
                "passed": err_r <= 1e-9,
            },
            "quadrad_mean_role_cost_units": role_costs_out,
            "role_cost_formula": ROLE_COST_ATTRIBUTION_FORMULA,
            "cost_normalized_shapley": {
                "phi_U_per_role_cost_unit": cost_norm_u,
                "phi_R_worst_per_role_cost_unit": cost_norm_r,
                "status": cost_norm_status,
            },
        }

    return {
        "reference_arm": reference_arm,
        "step_up_ladder": step_up_ladder,
        "missing_ladder_edges": missing_ladder_edges,
        "reference_contrasts": reference_contrasts,
        "leave_one_out_role_removals": role_removals,
        "missing_ablations": missing_ablations,
        "shapley": shapley_block,
    }


# ---------------------------------------------------------------------------
# A.5 Complexity phase-boundary classification
# ---------------------------------------------------------------------------

def _extract_arm_slice_metrics(raw: Mapping[str, Any]) -> dict[str, float]:
    u = raw["mean_verified_utility"] if "mean_verified_utility" in raw else raw["U"]
    r_w = raw.get("R_worst")
    if r_w is None:
        r_w = u
    c = raw["mean_total_cost_units"] if "mean_total_cost_units" in raw else raw.get("C", 0.0)
    msgs = raw.get("mean_message_count", raw.get("messages", 0.0))
    fails = raw.get("mean_failed_attempts", raw.get("failed_attempts", 0.0))
    hf = raw.get("hard_floor_rate", 1.0)
    return {
        "U": float(u),
        "R_worst": float(r_w),
        "C": float(c),
        "messages": float(msgs),
        "failed_attempts": float(fails),
        "hard_floor_rate": float(hf),
    }


def _strictly_beats_on_quality(a: Mapping[str, float], b: Mapping[str, float], tol: float) -> bool:
    return (
        (a["U"] > b["U"] + tol and a["R_worst"] >= b["R_worst"] - tol)
        or (a["R_worst"] > b["R_worst"] + tol and a["U"] >= b["U"] - tol)
    )


def _ties_or_beats_at_lower_or_equal_cost(
    base: Mapping[str, float],
    party: Mapping[str, float],
    tol: float,
) -> bool:
    quality_ge = base["U"] >= party["U"] - tol and base["R_worst"] >= party["R_worst"] - tol
    cost_le = (
        base["C"] <= party["C"] + tol
        and base["messages"] <= party["messages"] + tol
        and base["failed_attempts"] <= party["failed_attempts"] + tol
    )
    return quality_ge and cost_le


def classify_complexity_phase_boundary(
    results_by_slice: Mapping[str, Any],
    *,
    min_hard_floor_rate: float = 1.0,
    tie_tol: float = 1e-9,
    paired_contrasts: Sequence[Mapping[str, Any]] | None = None,
    frontiers: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Quantitatively classify where differentiated parties earn complexity vs where solo/fixed/homogeneous win."""
    where_party_earns: list[dict[str, Any]] = []
    where_solo_or_fixed_superior: list[dict[str, Any]] = []
    where_homogeneous: list[dict[str, Any]] = []
    unresolved_slices: list[dict[str, Any]] = []

    for slice_name in sorted(results_by_slice.keys()):
        raw_slice = results_by_slice[slice_name]
        if isinstance(raw_slice, (list, tuple)):
            slice_arms = summarize_arm_results(raw_slice, min_hard_floor_rate=min_hard_floor_rate)
        else:
            slice_arms = raw_slice

        metrics = {
            arm: _extract_arm_slice_metrics(m)
            for arm, m in slice_arms.items()
            if not str(arm).startswith("_") and isinstance(m, Mapping)
        }
        party_present = [a for a in DIFFERENTIATED_PARTY_ARMS if a in metrics]
        req_baselines = [b for b in DEFAULT_BASELINE_ARMS if b in metrics]
        if not party_present or not req_baselines:
            continue

        # 1. Check differentiated party earnings vs ALL present baselines (solo, fixed+counter, homogeneous)
        winning_parties: list[dict[str, Any]] = []
        for p_arm in party_present:
            pm = metrics[p_arm]
            if pm["hard_floor_rate"] + tie_tol < min_hard_floor_rate:
                continue
            if all(_strictly_beats_on_quality(pm, metrics[b], tie_tol) for b in req_baselines):
                margins: dict[str, dict[str, Any]] = {}
                for b in req_baselines:
                    bm = metrics[b]
                    du = pm["U"] - bm["U"]
                    dr = pm["R_worst"] - bm["R_worst"]
                    dc = pm["C"] - bm["C"]
                    price_u, price_status = _safe_mcr_ratio(dc, du) if du > tie_tol else (None, "no_delta_U")
                    margins[b] = {
                        "delta_U": _round6(du),
                        "delta_R_worst": _round6(dr),
                        "delta_C": _round6(dc),
                        "delta_messages": _round6(pm["messages"] - bm["messages"]),
                        "delta_failed_attempts": _round6(pm["failed_attempts"] - bm["failed_attempts"]),
                        "extra_cost_per_U_gain": price_u,
                        "extra_cost_per_U_gain_status": price_status,
                    }
                winning_parties.append({"arm_id": p_arm, "margins_vs_baselines": margins})

        # 2. Check solo / fixed_workflow_plus_counter superiority vs best differentiated party
        best_party_arm = max(
            party_present,
            key=lambda a: (metrics[a]["U"], metrics[a]["R_worst"], -metrics[a]["C"]),
        )
        best_pm = metrics[best_party_arm]
        superior_simple: list[dict[str, Any]] = []
        for s_arm in ("solo", "fixed_workflow_plus_counter"):
            if s_arm not in metrics:
                continue
            sm = metrics[s_arm]
            beats_strict = _strictly_beats_on_quality(sm, best_pm, tie_tol)
            ties_cheaper = _ties_or_beats_at_lower_or_equal_cost(sm, best_pm, tie_tol)
            if beats_strict or ties_cheaper:
                superior_simple.append(
                    {
                        "arm_id": s_arm,
                        "reason": "strictly_higher_quality" if beats_strict else "ties_or_beats_lower_or_equal_cost",
                        "delta_U_vs_best_party": _round6(sm["U"] - best_pm["U"]),
                        "delta_R_worst_vs_best_party": _round6(sm["R_worst"] - best_pm["R_worst"]),
                        "delta_C_vs_best_party": _round6(sm["C"] - best_pm["C"]),
                        "delta_messages_vs_best_party": _round6(sm["messages"] - best_pm["messages"]),
                        "delta_failed_attempts_vs_best_party": _round6(
                            sm["failed_attempts"] - best_pm["failed_attempts"]
                        ),
                    }
                )

        if winning_parties:
            where_party_earns.append(
                {
                    "slice": slice_name,
                    "winning_party_arms": winning_parties,
                }
            )
        if superior_simple:
            where_solo_or_fixed_superior.append(
                {
                    "slice": slice_name,
                    "compared_against_party": best_party_arm,
                    "superior_simple_arms": superior_simple,
                }
            )
        if not winning_parties and not superior_simple:
            unresolved_slices.append(
                {
                    "slice": slice_name,
                    "best_party_arm": best_party_arm,
                    "party_U": _round6(best_pm["U"]),
                    "party_R_worst": _round6(best_pm["R_worst"]),
                    "baselines": {
                        b: {"U": _round6(metrics[b]["U"]), "R_worst": _round6(metrics[b]["R_worst"]), "C": _round6(metrics[b]["C"])}
                        for b in req_baselines
                    },
                }
            )

        # 3. Quadrad vs matched_budget_homogeneous
        if "quadrad" in metrics and "matched_budget_homogeneous" in metrics:
            qm = metrics["quadrad"]
            hm = metrics["matched_budget_homogeneous"]
            if _strictly_beats_on_quality(qm, hm, tie_tol):
                outcome = "homogeneous_fails_quadrad_wins"
            elif _strictly_beats_on_quality(hm, qm, tie_tol) or _ties_or_beats_at_lower_or_equal_cost(
                hm, qm, tie_tol
            ):
                outcome = "homogeneous_suffices_or_wins"
            else:
                outcome = "tradeoff_incomparable"
            where_homogeneous.append(
                {
                    "slice": slice_name,
                    "outcome": outcome,
                    "delta_U_quadrad_minus_homog": _round6(qm["U"] - hm["U"]),
                    "delta_R_worst_quadrad_minus_homog": _round6(qm["R_worst"] - hm["R_worst"]),
                    "delta_C_quadrad_minus_homog": _round6(qm["C"] - hm["C"]),
                }
            )

    # Governance verdict (strict HOLD unless hard floors + certified dominance pass)
    admissible_frontier_arms: list[str] = []
    verdict_reasons: list[str] = []
    if frontiers is not None:
        admissible_frontier_arms = list(
            frontiers.get("eligible_set_frontier", {}).get("nondominated", [])
        )
        hold_arms = list(frontiers.get("hold_arms", []))
        if not admissible_frontier_arms:
            verdict_reasons.append("no_eligible_arms_cleared_hard_floors")
        elif hold_arms:
            verdict_reasons.append(f"hold_arms_excluded:{hold_arms}")
    else:
        verdict_reasons.append("no_frontier_audit_supplied")

    certified_party_arms: list[str] = []
    if paired_contrasts is not None:
        by_cand: dict[str, dict[str, str]] = defaultdict(dict)
        for row in paired_contrasts:
            by_cand[row["candidate_arm"]][row["baseline_arm"]] = row["dominance_classification"]
        for p_arm in DIFFERENTIATED_PARTY_ARMS:
            cls_map = by_cand.get(p_arm, {})
            if (
                all(b in cls_map and cls_map[b] == "CERTIFIED_DOMINATES" for b in DEFAULT_BASELINE_ARMS)
                and (frontiers is None or p_arm in admissible_frontier_arms)
            ):
                certified_party_arms.append(p_arm)
        if not certified_party_arms:
            verdict_reasons.append("no_differentiated_party_certified_dominates_all_baselines")
    else:
        verdict_reasons.append("no_paired_contrasts_supplied_for_certification")

    if admissible_frontier_arms and certified_party_arms:
        overall_verdict = "CERTIFIED_COMPLEXITY_EARNED"
        verdict_reasons.append(f"certified_party_arms:{certified_party_arms}")
    else:
        overall_verdict = "HOLD"

    return {
        "where_differentiated_party_earns_complexity": where_party_earns,
        "where_solo_or_fixed_remains_superior": where_solo_or_fixed_superior,
        "where_homogeneous_suffices_or_fails": where_homogeneous,
        "unresolved_slices": unresolved_slices,
        "overall_governance_verdict": overall_verdict,
        "admissible_frontier_arms": admissible_frontier_arms,
        "certified_party_arms": certified_party_arms,
        "verdict_reasons": verdict_reasons,
    }


# ---------------------------------------------------------------------------
# A.6 Top-level tournament evaluator
# ---------------------------------------------------------------------------

def _build_slices_for_phase_boundary(
    results: Sequence[PartyRunResult],
    arm_summaries: Mapping[str, Mapping[str, Any]],
) -> dict[str, Mapping[str, Mapping[str, Any]]]:
    slices: dict[str, dict[str, Mapping[str, Any]]] = {}
    slices["overall"] = dict(arm_summaries)

    for arm_id, summary in arm_summaries.items():
        for dom, sm in summary["by_domain"].items():
            slices.setdefault(f"domain::{dom}", {})[arm_id] = sm
        for ctrl, sm in summary["by_control"].items():
            slices.setdefault(f"control::{ctrl}", {})[arm_id] = sm
        for reg, sm in summary["by_regime"].items():
            slices.setdefault(f"regime::{reg}", {})[arm_id] = sm
        for dr, sm in summary["by_domain_regime"].items():
            slices.setdefault(f"domain_regime::{dr}", {})[arm_id] = sm

    unique_rhos = sorted({round(float(r.error_correlation), 6) for r in results})
    if len(unique_rhos) > 1:
        by_rho: dict[float, list[PartyRunResult]] = defaultdict(list)
        for r in results:
            by_rho[round(float(r.error_correlation), 6)].append(r)
        for rho, items in by_rho.items():
            slices[f"rho::{rho:.3f}"] = summarize_arm_results(items)

    return slices


def evaluate_full_tournament(
    results: Sequence[PartyRunResult],
    *,
    cost_label: str = "simulated",
    evalmath_src_path: str | Path | None = None,
    min_hard_floor_rate: float = 1.0,
    baseline_arms: Sequence[str] = DEFAULT_BASELINE_ARMS,
    n_bootstrap: int = 5000,
    seed: int = 20261225,
    run_evalmath_audit: bool = True,
    use_jsonschema: bool = True,
    audit_bootstrap_resamples: int = 1024,
) -> dict[str, Any]:
    """Run the full CONSTELLATION-04 EvalMath frontier, contrast, Shapley, MCR, and phase-boundary audit."""
    if not results:
        raise ValueError("evaluate_full_tournament requires at least one PartyRunResult")

    arm_summaries = summarize_arm_results(results, min_hard_floor_rate=min_hard_floor_rate)
    frontiers = compute_exact_frontiers(
        arm_summaries,
        cost_key="mean_total_cost_units",
        min_hard_floor_rate=min_hard_floor_rate,
        evalmath_src_path=evalmath_src_path,
    )
    paired_contrasts = compute_paired_contrasts(
        results,
        baseline_arms=baseline_arms,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    marginal_and_shapley = compute_marginal_contributions_and_shapley(
        results,
        reference_arm="solo",
    )
    results_by_slice = _build_slices_for_phase_boundary(results, arm_summaries)
    phase_boundary = classify_complexity_phase_boundary(
        results_by_slice,
        min_hard_floor_rate=min_hard_floor_rate,
        paired_contrasts=paired_contrasts,
        frontiers=frontiers,
    )

    evalmath_audit: dict[str, Any] | None = None
    if run_evalmath_audit:
        evalmath_audit = run_evalmath_team_utility_audit(
            results,
            evalmath_src_path=evalmath_src_path,
            use_jsonschema=use_jsonschema,
            bootstrap_resamples=audit_bootstrap_resamples,
        )

    any_measured_human = any(bool(r.is_measured_human_time) for r in results)
    report: dict[str, Any] = {
        "experiment_id": EXPERIMENT_ID,
        "schema_version": SCHEMA_VERSION,
        "cost_label": cost_label,
        "cost_formula": DEFAULT_COST_FORMULA,
        "is_measured_human_time": any_measured_human,
        "modeled_review_time_policy_s": dict(MODELED_REVIEW_TIME_POLICY_S),
        "n_records": len(results),
        "arms_present": list(arm_summaries.keys()),
        "arm_summaries": arm_summaries,
        "frontiers": frontiers,
        "paired_contrasts": paired_contrasts,
        "marginal_contributions_and_shapley": marginal_and_shapley,
        "complexity_phase_boundary": phase_boundary,
        "evalmath_team_utility_audit": evalmath_audit,
    }
    report["report_sha256"] = sha256_canonical(report)
    return report
