"""EvalMath Mechanistic-Power Protocol & Paired-Root Statistical Evaluator.

Faithfully implements the EvalMath/mechinterp-power-preflight/v1 planning gate
(provenance: BPD mechinterp/bpd/theory/cq06_nonlinear_feedback/evalmath_preflight.py)
plus prospective confirmation paired-root evaluation with:
  - Generator root as the independent statistical unit (never repeated formulas).
  - Prospectively registered minimum meaningful effect >= 5% mean CPU saving over
    the strongest independently tuned static comparator.
  - Declared tail-latency noninferiority margin (p95 <= 1.05x strongest static).
  - Zero verified-correctness / certificate loss requirement.
  - Familywise error control (Bonferroni + Holm-Bonferroni) across planned comparisons.
  - Calibrated 95%/95% upper-quantile sham floor.
"""
from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction as F
from math import comb
from statistics import NormalDist, stdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats


def _fraction(v: Any, key: str, signed: bool = False) -> F:
    if isinstance(v, bool) or not isinstance(v, (str, int, F)):
        raise ValueError(f"{key}: use rational/decimal strings")
    x = F(v)
    if not ((-1 if signed else 0) <= x <= 1):
        raise ValueError(f"{key}: outside range [{-1 if signed else 0}, 1], got {x}")
    return x


def upper_quantile(shams: Sequence[F], q: F = F(95, 100), confidence: F = F(95, 100)) -> Tuple[Optional[F], Optional[int]]:
    """Smallest order statistic with >= confidence coverage of population q-quantile."""
    n = len(shams)
    for k in range(1, n + 1):
        cdf = sum((F(comb(n, j)) * (q ** j) * ((1 - q) ** (n - j)) for j in range(k)), F(0))
        if cdf >= confidence:
            return sorted(shams)[k - 1], k
    return None, None


def evalmath_preflight(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Exact EvalMath/mechinterp-power-preflight/v1 decision function."""
    if spec.get("schema_version") != 1:
        raise ValueError("schema_version must be 1")
    for field in ("experiment_id", "independent_unit"):
        if not isinstance(spec.get(field), str) or not spec[field].strip():
            raise ValueError(f"{field} required")
    alpha = _fraction(spec.get("alpha"), "alpha")
    min_effect = _fraction(spec.get("scientific_min_effect"), "scientific_min_effect")
    target = _fraction(spec.get("target_effect"), "target_effect")
    resolution = _fraction(spec.get("measurement_resolution"), "measurement_resolution")
    quantile = _fraction(spec.get("sham_quantile"), "sham_quantile")
    confidence = _fraction(spec.get("sham_confidence"), "sham_confidence")
    if not (0 < alpha < 1 and 0 < quantile < 1 and 0 < confidence < 1):
        raise ValueError("invalid probability")
    m = spec.get("planned_comparisons")
    g = spec.get("confirm_units_planned")
    if type(m) is not int or m < 1 or type(g) is not int or g < 2:
        raise ValueError("invalid comparisons or confirmation units")
    rows = spec.get("pilot")
    if not isinstance(rows, list) or not rows:
        raise ValueError("pilot worlds required")

    ids = set()
    effects: List[F] = []
    shams: List[F] = []
    for row in rows:
        rid = row.get("unit_id")
        if not isinstance(rid, str) or not rid or rid in ids:
            raise ValueError("unique pilot unit_id required")
        ids.add(rid)
        effects.append(_fraction(row.get("paired_effect"), "paired_effect", signed=True))
        null = row.get("sham_effects")
        if not isinstance(null, list) or not null:
            raise ValueError("matched shams required per independent world")
        shams.append(max(abs(_fraction(z, "sham", signed=True)) for z in null))

    floor, rank = upper_quantile(shams, quantile, confidence)
    external = spec.get("external_sham_floor")
    if external is not None:
        if not isinstance(spec.get("external_sham_source"), str) or not spec["external_sham_source"].strip():
            raise ValueError("external_sham_source required")
        floor = max(floor or F(0), _fraction(external, "external_sham_floor"))

    variation = max(min_effect, resolution, floor or F(0))
    sigma = stdev(map(float, effects)) if len(effects) >= 2 else None
    delta = float(target - variation)
    z = NormalDist().inv_cdf(1 - float(alpha) / (2 * m)) + NormalDist().inv_cdf(0.80)
    required = max(2, math.ceil((z * sigma / delta) ** 2)) if (sigma is not None and sigma > 0 and delta > 0) else (2 if sigma == 0 and delta > 0 else None)
    mde = float(variation) + z * sigma / math.sqrt(g) if sigma is not None else None

    reasons: List[str] = []
    if spec.get("pilot_from_development_only") is not True:
        reasons.append("development_pilot_unverified")
    if spec.get("heldout_sealed") is not True:
        reasons.append("heldout_unsealed")
    if spec.get("units_independent") is not True:
        reasons.append("independence_unverified")
    if floor is None:
        reasons.append("sham_quantile_uncalibrated")
    if len(effects) < 8:
        reasons.append("too_few_pilot_worlds")
    if delta <= 0:
        reasons.append("target_below_mechanistic_variation_floor")
    if required is None or required > g:
        reasons.append("confirmation_underpowered")

    return {
        "schema": "EvalMath/mechinterp-power-preflight/v1",
        "experiment_id": spec["experiment_id"],
        "decision": "REDESIGN_OR_PILOT_ONLY" if reasons else "READY_FOR_CONFIRMATION",
        "reasons": reasons,
        "independent_unit": spec["independent_unit"],
        "pilot_worlds": len(effects),
        "planned_confirmation_worlds": g,
        "mean_pilot_effect": float(sum(effects, F(0)) / len(effects)),
        "pilot_world_sigma": sigma,
        "observed_worst_sham": float(max(shams)),
        "upper_sham_quantile": float(floor) if floor is not None else None,
        "order_statistic_rank": rank,
        "mechanistic_variation_floor": float(variation),
        "target_effect": float(target),
        "planned_comparisons": m,
        "approx_worlds_for_80pct_power": required,
        "approx_resolvable_effect": mde,
        "limits": (
            "Normal-based power is planning only. Root and sham independence, symmetry, "
            "readout sealing, and the scientific effect floor require independent audits. "
            "Repeated outcomes within a root are never additional worlds."
        ),
    }


def paired_root_analysis(
    root_baseline_ms: Dict[str, float],
    root_policy_ms: Dict[str, float],
    *,
    min_relative_saving: float = 0.05,
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 20261201,
) -> Dict[str, Any]:
    """Paired root-level comparison: relative saving = (baseline - policy) / baseline per root."""
    roots = sorted(set(root_baseline_ms) & set(root_policy_ms))
    if len(roots) < 2:
        raise ValueError("Need at least 2 paired independent roots")

    base_arr = np.array([root_baseline_ms[r] for r in roots], dtype=np.float64)
    pol_arr = np.array([root_policy_ms[r] for r in roots], dtype=np.float64)
    diff_ms = base_arr - pol_arr  # positive means policy is faster
    rel_saving = diff_ms / np.maximum(base_arr, 1e-9)

    n = len(roots)
    mean_base = float(np.mean(base_arr))
    mean_pol = float(np.mean(pol_arr))
    agg_rel_saving = float((mean_base - mean_pol) / max(mean_base, 1e-9))
    mean_root_rel = float(np.mean(rel_saving))
    sd_root_rel = float(np.std(rel_saving, ddof=1))
    se_root_rel = sd_root_rel / math.sqrt(n)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    ci_t = [mean_root_rel - t_crit * se_root_rel, mean_root_rel + t_crit * se_root_rel]

    # One-sided t-test for H1: mean_root_rel > min_relative_saving and H1: mean_root_rel > 0
    if se_root_rel > 0:
        t_gt0 = mean_root_rel / se_root_rel
        p_gt0 = float(1.0 - stats.t.cdf(t_gt0, df=n - 1))
        t_gt_min = (mean_root_rel - min_relative_saving) / se_root_rel
        p_gt_min = float(1.0 - stats.t.cdf(t_gt_min, df=n - 1))
    else:
        t_gt0 = float("inf") if mean_root_rel > 0 else float("-inf")
        p_gt0 = 0.0 if mean_root_rel > 0 else 1.0
        t_gt_min = float("inf") if mean_root_rel > min_relative_saving else float("-inf")
        p_gt_min = 0.0 if mean_root_rel > min_relative_saving else 1.0

    # Paired bootstrap CI over roots
    rng = np.random.default_rng(seed)
    boot_rel = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        boot_rel[b] = float(np.mean(rel_saving[idx]))
    ci_boot = [float(np.percentile(boot_rel, 2.5)), float(np.percentile(boot_rel, 97.5))]

    return {
        "n_roots": n,
        "mean_baseline_ms": mean_base,
        "mean_policy_ms": mean_pol,
        "mean_diff_ms": float(np.mean(diff_ms)),
        "aggregate_rel_saving": agg_rel_saving,
        "mean_root_rel_saving": mean_root_rel,
        "sd_root_rel_saving": sd_root_rel,
        "ci95_t_rel_saving": ci_t,
        "ci95_boot_rel_saving": ci_boot,
        "root_wins": int(np.sum(diff_ms > 0)),
        "root_losses": int(np.sum(diff_ms < 0)),
        "p_one_sided_gt0": p_gt0,
        "p_one_sided_gt_min_effect": p_gt_min,
        "per_root": [
            {
                "root_id": r,
                "baseline_ms": float(root_baseline_ms[r]),
                "policy_ms": float(root_policy_ms[r]),
                "diff_ms": float(root_baseline_ms[r] - root_policy_ms[r]),
                "rel_saving": float((root_baseline_ms[r] - root_policy_ms[r]) / max(root_baseline_ms[r], 1e-9)),
            }
            for r in roots
        ],
    }


def holm_bonferroni(pvals: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for familywise error control."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: Dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, (m - idx) * float(p))
        running_max = max(running_max, val)
        adj[k] = running_max
    return adj


def summarize_policy_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Rich diagnostic summary (never scalar reward alone!)."""
    if not records:
        return {"n": 0}
    cpus = np.array([r["cpu_ns"] / 1e6 for r in records], dtype=np.float64)
    flips = np.array([r["used_flips"] for r in records], dtype=np.float64)
    sat_recs = [r for r in records if r["status"] == "SAT"]
    unsat_recs = [r for r in records if r["status"] == "UNSAT"]
    unk_recs = [r for r in records if r["status"] == "UNKNOWN"]
    return {
        "n": len(records),
        "completed": sum(int(r["completed"]) for r in records),
        "completion_rate": float(np.mean([r["completed"] for r in records])),
        "mean_cpu_ms": float(np.mean(cpus)),
        "std_cpu_ms": float(np.std(cpus)),
        "p50_cpu_ms": float(np.percentile(cpus, 50)),
        "p95_cpu_ms": float(np.percentile(cpus, 95)),
        "p99_cpu_ms": float(np.percentile(cpus, 99)),
        "sat_count": len(sat_recs),
        "sat_mean_cpu_ms": float(np.mean([r["cpu_ns"] / 1e6 for r in sat_recs])) if sat_recs else None,
        "unsat_count": len(unsat_recs),
        "unsat_mean_cpu_ms": float(np.mean([r["cpu_ns"] / 1e6 for r in unsat_recs])) if unsat_recs else None,
        "unknown_count": len(unk_recs),
        "mean_flips": float(np.mean(flips)),
        "fallback_rate": float(np.mean([1 if r["used_fallback"] else 0 for r in records])),
        "abstain_rate": float(np.mean([1 if r["abstained"] else 0 for r in records])),
        "timeout_count": sum(1 for r in records if r["timed_out"]),
        "oom_count": sum(1 for r in records if r["oom_killed"]),
        "verified_sat_count": sum(int(r["verified_sat"]) for r in records),
        "verified_unsat_drat_count": sum(int(r["verified_unsat_drat"]) for r in records),
        "trusted_unsat_count": sum(int(r["trusted_unsat_verdict"]) for r in records),
        "proof_export_eligible_count": sum(1 for r in records if r["proof_export_eligible"]),
        "mean_controller_cpu_ms": float(np.mean([r.get("controller_cpu_ns", 0) / 1e6 for r in records])),
        "mean_verify_cpu_ms": float(np.mean([r.get("verify_cpu_ns", 0) / 1e6 for r in records])),
        "mean_reward": float(np.mean([r["reward"] for r in records])),
        "max_rss_kib": max(int(r.get("peak_rss_kib", 0)) for r in records),
    }


def make_prospective_registration(
    *,
    frozen_manifest_sha256: str,
    preflight_result: Dict[str, Any],
    confirm_roots: Sequence[int],
    families: Sequence[str],
) -> Dict[str, Any]:
    """Create immutable prospective registration record locked BEFORE confirmation evaluation."""
    reg = {
        "schema": "TRMP-LDT-FALLBACK-GYM-01/prospective_registration/v1",
        "experiment_id": "TRMP-LDT-FALLBACK-GYM-01-STAGE-D",
        "frozen_controller_manifest_sha256": frozen_manifest_sha256,
        "independent_unit": "generator_root",
        "confirm_root_indices": list(confirm_roots),
        "confirm_seed_base": 8_000_000,
        "reserved_sealed_seeds_untouched": "610000..610063",
        "arg03n_seal_untouched": True,
        "families": list(families),
        "primary_comparator": "tuned_static",
        "secondary_comparators": ["frozen_14c_static", "direct_exact", "progress_control", "portfolio_control", "random_control"],
        "preregistered_gate": {
            "min_mean_cpu_relative_saving": 0.05,
            "max_p95_cpu_ratio_vs_strongest_static": 1.05,
            "max_verified_correctness_loss": 0.0,
            "require_zero_invalid_certificates": True,
            "alpha_familywise": 0.05,
            "familywise_method": "holm_bonferroni",
            "preflight_required_for_confirmation_claim": "READY_FOR_CONFIRMATION",
        },
        "evalmath_preflight_summary": {
            "decision": preflight_result["decision"],
            "reasons": preflight_result["reasons"],
            "pilot_worlds": preflight_result["pilot_worlds"],
            "mean_pilot_effect": preflight_result["mean_pilot_effect"],
            "mechanistic_variation_floor": preflight_result["mechanistic_variation_floor"],
            "approx_worlds_for_80pct_power": preflight_result["approx_worlds_for_80pct_power"],
        },
    }
    blob = json.dumps(reg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    reg["registration_sha256"] = hashlib.sha256(blob).hexdigest()
    return reg
