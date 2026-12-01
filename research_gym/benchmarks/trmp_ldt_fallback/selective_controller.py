"""TRMP-LDT-FALLBACK-GYM-02 Selective-Deliberation Controller & Comparators.

Design principles:
  1. Preserves `tuned_static` as the deployment reference baseline.
  2. Defaults strictly to static dispatch on fast structural regimes
     (`binary_heavy_cnf`, `mixed_wide_cnf`, `mixed_general_cnf`, `pure_3cnf_high`,
     and small formulas `n < 96`) with zero learned intervention.
  3. On the high-variance deliberation regime (`pure_3cnf_low` / `pure_3cnf_mid`,
     `n >= 96`), fits three separate well-conditioned models on development-only
     counterfactuals:
       - Head 1: Conditional search success probability P(solve | x_t) (K=5 fold ensemble)
       - Head 2: Log-space continuation search chunk CPU cost c_cont(x_t)
       - Head 3: Log-space residual exact fallback CPU cost c_exact(x_t) (K=5 fold ensemble)
  4. Applies conservative uncertainty thresholds (upper bound for early-abort,
     lower bound for selective-extension) and explicitly permits NO INTERVENTION.
  5. No phase hints and no unrestricted raw-millisecond ridge VOI controller.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from controller import (
    CHUNKS,
    _CalExactProxyBackend,
    _objective_ms,
    _public_regime_bucket,
    extract_state_vector,
    run_direct_exact,
    run_progress_control,
    run_static_candidate_policy,
    run_tuned_static,
)
from families import CNFInstance, FAMILIES
from ldt_env import LDTFallbackEpisode

ELIGIBLE_DELIBERATION_BUCKETS = frozenset({"pure_3cnf_low", "pure_3cnf_mid"})
MIN_DELIBERATION_N = 96
CHECKPOINT_FLIPS: Tuple[int, ...] = (256, 512, 1024, 2048, 4096)


def is_eligible_for_deliberation(obs: Dict[str, Any]) -> bool:
    """Public-only gate: fast structural regimes & small instances default strictly to tuned_static."""
    bucket = _public_regime_bucket(obs)
    return (bucket in ELIGIBLE_DELIBERATION_BUCKETS) and (int(obs["n"]) >= MIN_DELIBERATION_N)


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-min(z, 60.0)))
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


# ---------------- Development-Only Selective Counterfactual Collection ----------------

def collect_selective_dev_counterfactuals(
    dev_instances: Sequence[CNFInstance],
    backend: Any,
    *,
    default_noise: float = 0.55,
    max_flips: int = 8192,
) -> Dict[str, Any]:
    """Collect dev-only counterfactual trajectories strictly on the eligible deliberation regime.

    Records (state x_t, conditional solve indicator, continuation chunk ms, residual exact ms)
    at every checkpoint boundary without ever exposing oracle labels at inference.
    """
    t0 = time.process_time_ns()
    rows: List[Dict[str, Any]] = []
    n_eligible_insts = 0

    for inst in dev_instances:
        with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep_chk:
            obs0 = ep_chk.observe()
            eligible = is_eligible_for_deliberation(obs0)
        if not eligible:
            continue
        n_eligible_insts += 1

        # Exact fallback timing on this dev instance
        with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep_ex:
            ep_ex.step({"action": "fallback", "phase": "none"})
            exact_ms = ep_ex.receipt()["cpu_ns"] / 1e6

        # Run full single-candidate trajectory across CHECKPOINT_FLIPS
        with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep:
            ep.step({"action": "start", "noise": default_noise})
            step_data: List[Tuple[np.ndarray, float, int, bool]] = []
            for ch in CHECKPOINT_FLIPS:
                if ep.done or ep.max_flips - ep.used_flips < ch:
                    break
                obs_b = ep.observe()
                x_t = extract_state_vector(obs_b, ch)
                c0 = ep.total_cpu_ns
                ep.step({"action": "advance", "candidate": 0, "flips": ch})
                ch_ms = (ep.total_cpu_ns - c0) / 1e6
                step_data.append((x_t, ch_ms, ch, ep.done))
                if ep.done:
                    break

            # Label each checkpoint with conditional next-chunk & remaining-horizon success
            solved_rem = False
            rem_ms = 0.0
            for idx in range(len(step_data) - 1, -1, -1):
                x_t, ch_ms, ch, solved_here = step_data[idx]
                if solved_here:
                    solved_rem = True
                    rem_ms = ch_ms
                else:
                    rem_ms = ch_ms + rem_ms
                rows.append(
                    {
                        "root_index": inst.root_index,
                        "instance_id": inst.instance_id,
                        "chunk_flips": ch,
                        "x": x_t.tolist(),
                        "solved_next": int(solved_here),
                        "solved_rem": int(solved_rem),
                        "chunk_ms": float(ch_ms),
                        "rem_search_ms": float(rem_ms),
                        "residual_exact_ms": float(exact_ms),
                    }
                )

    collect_cpu_ns = time.process_time_ns() - t0
    return {
        "rows": rows,
        "n_eligible_instances": n_eligible_insts,
        "n_total_dev_instances": len(dev_instances),
        "collect_cpu_ns": int(collect_cpu_ns),
    }


# ---------------- Selective-Deliberation Controller ----------------

@dataclass
class SelectiveDeliberationController:
    """Three-head conservative selective-deliberation controller anchored to tuned_static."""

    x_mean: List[float]
    x_std: List[float]
    # Head 1: K-fold conditional search success probability P(solve_rem | x_t)
    psolve_weights: List[List[float]]
    psolve_intercepts: List[float]
    # Head 2: Log-space continuation search chunk CPU cost log1p(chunk_ms)
    cont_weight: List[float]
    cont_intercept: float
    # Head 3: K-fold log-space residual exact fallback CPU cost log1p(exact_ms)
    exact_weights: List[List[float]]
    exact_intercepts: List[float]
    # Conservative uncertainty gating parameters (tuned strictly on calibration split)
    z_unc: float = 1.5
    tau_abort_ms: float = 1.0
    tau_extend_ms: float = 5.0
    allow_abort: bool = True
    allow_extend: bool = True
    no_intervention_mode: bool = False
    # Accounting
    fit_cpu_ns: int = 0
    calibration_cpu_ns: int = 0

    def __post_init__(self) -> None:
        self._xm = np.asarray(self.x_mean, dtype=np.float64)
        self._xs = np.maximum(np.asarray(self.x_std, dtype=np.float64), 1e-6)
        self._pw = np.asarray(self.psolve_weights, dtype=np.float64)
        self._pb = np.asarray(self.psolve_intercepts, dtype=np.float64)
        self._cw = np.asarray(self.cont_weight, dtype=np.float64)
        self._ew = np.asarray(self.exact_weights, dtype=np.float64)
        self._eb = np.asarray(self.exact_intercepts, dtype=np.float64)

    def _norm(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self._xm) / self._xs, -6.0, 6.0)

    def predict_components(self, obs: Dict[str, Any], next_chunk: int) -> Dict[str, float]:
        """Predict conditional search success, continuation cost, and residual exact cost separately."""
        x = extract_state_vector(obs, next_chunk)
        xn = self._norm(x)

        # Head 1: conditional search success probability + epistemic std across dev folds
        logits = self._pw @ xn + self._pb
        probs = np.array([_sigmoid(float(z)) for z in logits], dtype=np.float64)
        p_mean = float(np.mean(probs))
        p_std = float(np.std(probs))

        # Head 2: continuation chunk CPU cost (log-space -> ms)
        log_cont = float(np.dot(self._cw, xn) + self.cont_intercept)
        c_cont = max(0.01, math.expm1(min(max(log_cont, 0.0), 8.0)))

        # Head 3: residual exact fallback cost (log-space ensemble -> lower/mean/upper ms)
        log_ex = self._ew @ xn + self._eb
        mu_ex = float(np.mean(log_ex))
        sd_ex = float(np.std(log_ex))
        c_ex_mean = max(0.05, math.expm1(min(max(mu_ex, 0.0), 10.0)))
        c_ex_lo = max(0.05, math.expm1(min(max(mu_ex - self.z_unc * sd_ex, 0.0), 10.0)))
        c_ex_hi = max(0.05, math.expm1(min(max(mu_ex + self.z_unc * sd_ex, 0.0), 10.0)))

        p_lo = max(0.0, p_mean - self.z_unc * p_std)
        p_hi = min(1.0, p_mean + self.z_unc * p_std)

        lcb_net_saving = p_lo * c_ex_lo - c_cont
        ucb_net_saving = p_hi * c_ex_hi - c_cont
        return {
            "p_solve_mean": p_mean,
            "p_solve_std": p_std,
            "p_lo": p_lo,
            "p_hi": p_hi,
            "c_cont_ms": c_cont,
            "c_exact_mean_ms": c_ex_mean,
            "c_exact_lo_ms": c_ex_lo,
            "c_exact_hi_ms": c_ex_hi,
            "lcb_net_saving_ms": lcb_net_saving,
            "ucb_net_saving_ms": ucb_net_saving,
        }

    def run_episode(
        self,
        ep: LDTFallbackEpisode,
        tuned_baselines: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Execute selective deliberation; defaults strictly to tuned_static outside eligible regime."""
        t0 = time.process_time_ns()
        obs0 = ep.observe()
        eligible = is_eligible_for_deliberation(obs0)
        bucket = _public_regime_bucket(obs0)
        static_cfg = tuned_baselines["tuned_static_buckets"].get(
            bucket, tuned_baselines["tuned_static_global_default"]
        )
        ep.charge_controller_cpu(time.process_time_ns() - t0)

        # Fast structural regimes OR explicit no-intervention mode -> direct tuned_static dispatch!
        if (not eligible) or self.no_intervention_mode or int(static_cfg["cap"]) == 0:
            rec = run_static_candidate_policy(
                ep, static_cfg["cap"], static_cfg["noise"], static_cfg["num_candidates"]
            )
            return rec, {"eligible": eligible, "intervention": "none_static_dispatch"}

        static_cap = min(int(static_cfg["cap"]), ep.max_flips)
        noise = float(static_cfg["noise"])
        num_cands = max(1, min(int(static_cfg["num_candidates"]), ep.max_candidates))

        # Run initial probe up to 256 flips on candidate 0 before deliberating
        ep.step({"action": "start", "noise": noise})
        if ep.done:
            return ep.receipt(), {"eligible": True, "intervention": "none_solved_at_start"}

        intervention_taken = "none"
        probe_chunk = min(256, static_cap, ep.max_flips - ep.used_flips)
        if probe_chunk > 0:
            ep.step({"action": "advance", "candidate": 0, "flips": probe_chunk})
        if ep.done:
            return ep.receipt(), {"eligible": True, "intervention": "none_solved_in_probe"}

        # Phase 1 (within static_cap): check conservative early-abort before spending remaining static budget
        rem_static = static_cap - ep.used_flips
        if rem_static > 0 and not ep.done:
            t_d1 = time.process_time_ns()
            obs = ep.observe()
            comp = self.predict_components(obs, rem_static)
            do_abort = self.allow_abort and (comp["ucb_net_saving_ms"] < -self.tau_abort_ms)
            ep.charge_controller_cpu(time.process_time_ns() - t_d1)
            if do_abort:
                intervention_taken = "early_abort"
                ep.step({"action": "fallback", "phase": "none"})
                return ep.receipt(), {"eligible": True, "intervention": intervention_taken}

            # Otherwise execute the remaining tuned_static budget (preserving multi-candidate parity!)
            if num_cands == 1:
                fl = min(rem_static, ep.max_flips - ep.used_flips)
                if fl > 0:
                    ep.step({"action": "advance", "candidate": 0, "flips": fl})
            else:
                per_c = max(1, static_cap // num_cands)
                fl0 = min(max(0, per_c - ep.used_flips), ep.max_flips - ep.used_flips)
                if fl0 > 0:
                    ep.step({"action": "advance", "candidate": 0, "flips": fl0})
                for cid in range(1, num_cands):
                    if ep.done or ep.used_flips >= static_cap:
                        break
                    ep.step({"action": "start", "noise": noise})
                    if ep.done:
                        break
                    fl = min(per_c if cid < num_cands - 1 else (static_cap - ep.used_flips), ep.max_flips - ep.used_flips)
                    if fl > 0:
                        ep.step({"action": "advance", "candidate": cid, "flips": fl})

        if ep.done:
            return ep.receipt(), {"eligible": True, "intervention": "none_solved_in_static_cap"}

        # Phase 2 (at static_cap): check conservative selective-extension (up to 2 extra 1024-flip chunks)
        for _ext_step in range(2):
            ext_chunk = 1024
            if ep.done or ep.max_flips - ep.used_flips < ext_chunk:
                break
            t_d2 = time.process_time_ns()
            obs = ep.observe()
            comp = self.predict_components(obs, ext_chunk)
            do_extend = self.allow_extend and (comp["lcb_net_saving_ms"] > self.tau_extend_ms)
            ep.charge_controller_cpu(time.process_time_ns() - t_d2)
            if not do_extend:
                break
            intervention_taken = "selective_extend"
            best_cid = int(min(obs["candidates"], key=lambda c: c["best_unsatisfied"])["id"])
            ep.step({"action": "advance", "candidate": best_cid, "flips": ext_chunk})

        if not ep.done:
            if ep.soft_cpu_ns is not None and ep.total_cpu_ns >= ep.soft_cpu_ns:
                ep.step({"action": "abstain"})
            else:
                ep.step({"action": "fallback", "phase": "none"})
        return ep.receipt(), {"eligible": True, "intervention": intervention_taken}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "TRMP-LDT-FALLBACK-GYM-02/selective_deliberation_controller/v1",
            "eligible_buckets": sorted(ELIGIBLE_DELIBERATION_BUCKETS),
            "min_deliberation_n": MIN_DELIBERATION_N,
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "psolve_weights": self.psolve_weights,
            "psolve_intercepts": self.psolve_intercepts,
            "cont_weight": self.cont_weight,
            "cont_intercept": self.cont_intercept,
            "exact_weights": self.exact_weights,
            "exact_intercepts": self.exact_intercepts,
            "z_unc": self.z_unc,
            "tau_abort_ms": self.tau_abort_ms,
            "tau_extend_ms": self.tau_extend_ms,
            "allow_abort": self.allow_abort,
            "allow_extend": self.allow_extend,
            "no_intervention_mode": self.no_intervention_mode,
            "fit_cpu_ns": self.fit_cpu_ns,
            "calibration_cpu_ns": self.calibration_cpu_ns,
        }

    def manifest_sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SelectiveDeliberationController":
        return cls(
            x_mean=d["x_mean"],
            x_std=d["x_std"],
            psolve_weights=d["psolve_weights"],
            psolve_intercepts=d["psolve_intercepts"],
            cont_weight=d["cont_weight"],
            cont_intercept=float(d["cont_intercept"]),
            exact_weights=d["exact_weights"],
            exact_intercepts=d["exact_intercepts"],
            z_unc=float(d["z_unc"]),
            tau_abort_ms=float(d["tau_abort_ms"]),
            tau_extend_ms=float(d["tau_extend_ms"]),
            allow_abort=bool(d["allow_abort"]),
            allow_extend=bool(d["allow_extend"]),
            no_intervention_mode=bool(d["no_intervention_mode"]),
            fit_cpu_ns=int(d.get("fit_cpu_ns", 0)),
            calibration_cpu_ns=int(d.get("calibration_cpu_ns", 0)),
        )


def fit_selective_controller(dev_data: Dict[str, Any]) -> SelectiveDeliberationController:
    """Fit the three separate models strictly on dev-only eligible counterfactual rows."""
    t0 = time.process_time_ns()
    rows = dev_data["rows"]
    if len(rows) < 10:
        raise ValueError(f"Insufficient eligible dev rows ({len(rows)}) to fit selective controller")

    X = np.asarray([r["x"] for r in rows], dtype=np.float64)
    y_sol = np.asarray([r["solved_rem"] for r in rows], dtype=np.int32)
    y_cont = np.log1p(np.asarray([max(0.0, r["chunk_ms"]) for r in rows], dtype=np.float64))
    y_ex = np.log1p(np.asarray([max(0.0, r["residual_exact_ms"]) for r in rows], dtype=np.float64))
    roots = np.asarray([r["root_index"] for r in rows], dtype=np.int32)

    x_mean = np.mean(X, axis=0)
    x_std = np.maximum(np.std(X, axis=0), 1e-6)
    Xn = np.clip((X - x_mean) / x_std, -6.0, 6.0)

    unique_roots = sorted(set(int(r) for r in roots))
    n_folds = min(5, max(2, len(unique_roots)))

    psolve_weights: List[List[float]] = []
    psolve_intercepts: List[float] = []
    exact_weights: List[List[float]] = []
    exact_intercepts: List[float] = []

    for k in range(n_folds):
        hold = set(unique_roots[k::n_folds])
        mask = np.array([int(r) not in hold for r in roots], dtype=bool)
        if not np.any(mask) or len(set(y_sol[mask].tolist())) < 2:
            mask = np.ones(len(roots), dtype=bool)

        # Head 1: calibrated L2 logistic for P(solve_rem | x_t)
        if len(set(y_sol[mask].tolist())) >= 2:
            clf = LogisticRegression(C=0.5, max_iter=500)
            clf.fit(Xn[mask], y_sol[mask])
            psolve_weights.append(clf.coef_[0].tolist())
            psolve_intercepts.append(float(clf.intercept_[0]))
        else:
            psolve_weights.append([0.0] * X.shape[1])
            psolve_intercepts.append(0.0)

        # Head 3: log-space Ridge for residual exact fallback cost
        reg_ex = Ridge(alpha=15.0)
        reg_ex.fit(Xn[mask], y_ex[mask])
        exact_weights.append(reg_ex.coef_.tolist())
        exact_intercepts.append(float(reg_ex.intercept_))

    # Head 2: log-space Ridge for continuation chunk search cost
    reg_cont = Ridge(alpha=5.0)
    reg_cont.fit(Xn, y_cont)

    fit_cpu_ns = int(dev_data.get("collect_cpu_ns", 0)) + (time.process_time_ns() - t0)
    return SelectiveDeliberationController(
        x_mean=x_mean.tolist(),
        x_std=x_std.tolist(),
        psolve_weights=psolve_weights,
        psolve_intercepts=psolve_intercepts,
        cont_weight=reg_cont.coef_.tolist(),
        cont_intercept=float(reg_cont.intercept_),
        exact_weights=exact_weights,
        exact_intercepts=exact_intercepts,
        fit_cpu_ns=fit_cpu_ns,
    )


# ---------------- Family-Routed Static & Matched Randomized Intervention ----------------

def tune_family_routed_static(
    cal_instances: Sequence[CNFInstance],
    proxy: _CalExactProxyBackend,
) -> Dict[str, Dict[str, Any]]:
    """Independently tune static (cap, noise, num_candidates) per true constraint family."""
    by_fam: Dict[str, List[CNFInstance]] = {f: [] for f in FAMILIES}
    for inst in cal_instances:
        by_fam.setdefault(inst.family, []).append(inst)

    grid = [
        (0, 0.35, 1),
        (256, 0.55, 1),
        (1024, 0.55, 1),
        (2048, 0.55, 1),
        (2048, 0.55, 2),
        (4096, 0.55, 2),
    ]
    table: Dict[str, Dict[str, Any]] = {}
    for fam, insts in sorted(by_fam.items()):
        if not insts:
            table[fam] = {"cap": 0, "noise": 0.35, "num_candidates": 1, "cal_obj_ms": 0.0, "cal_n": 0}
            continue
        best_cfg = (0, 0.35, 1)
        best_obj = 1e18
        for cap, ns, kc in grid:
            cpus = []
            for inst in insts:
                proxy.set_current(inst.formula_sha256)
                with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                    r = run_static_candidate_policy(ep, cap, ns, kc)
                cpus.append(r["cpu_ns"] / 1e6)
            obj = _objective_ms(cpus)
            if obj < best_obj:
                best_obj = obj
                best_cfg = (cap, ns, kc)
        table[fam] = {
            "cap": best_cfg[0],
            "noise": best_cfg[1],
            "num_candidates": best_cfg[2],
            "cal_obj_ms": round(best_obj, 4),
            "cal_n": len(insts),
        }
    return table


def run_family_routed_static(
    ep: LDTFallbackEpisode,
    family: str,
    family_table: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cfg = family_table.get(family, {"cap": 0, "noise": 0.35, "num_candidates": 1})
    return run_static_candidate_policy(ep, cfg["cap"], cfg["noise"], cfg["num_candidates"])


def run_matched_random_intervention(
    ep: LDTFallbackEpisode,
    tuned_baselines: Dict[str, Any],
    *,
    p_abort: float,
    p_extend: float,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Matched randomized intervention control: intervenes ONLY on the eligible deliberation regime
    with the EXACT empirical abort and extend probabilities of SelectiveDeliberationController.
    """
    obs0 = ep.observe()
    eligible = is_eligible_for_deliberation(obs0)
    bucket = _public_regime_bucket(obs0)
    static_cfg = tuned_baselines["tuned_static_buckets"].get(
        bucket, tuned_baselines["tuned_static_global_default"]
    )
    if (not eligible) or int(static_cfg["cap"]) == 0:
        rec = run_static_candidate_policy(
            ep, static_cfg["cap"], static_cfg["noise"], static_cfg["num_candidates"]
        )
        return rec, {"eligible": eligible, "intervention": "none_static_dispatch"}

    rng = random.Random(ep.seed + 88421)
    static_cap = min(int(static_cfg["cap"]), ep.max_flips)
    noise = float(static_cfg["noise"])
    num_cands = max(1, min(int(static_cfg["num_candidates"]), ep.max_candidates))

    ep.step({"action": "start", "noise": noise})
    if ep.done:
        return ep.receipt(), {"eligible": True, "intervention": "none_solved_at_start"}

    probe = min(256, static_cap, ep.max_flips - ep.used_flips)
    if probe > 0:
        ep.step({"action": "advance", "candidate": 0, "flips": probe})
    if ep.done:
        return ep.receipt(), {"eligible": True, "intervention": "none_solved_in_probe"}

    rem_static = static_cap - ep.used_flips
    if rem_static > 0 and rng.random() < p_abort:
        ep.step({"action": "fallback", "phase": "none"})
        return ep.receipt(), {"eligible": True, "intervention": "early_abort"}

    # Finish static cap
    if rem_static > 0:
        if num_cands == 1:
            ep.step({"action": "advance", "candidate": 0, "flips": min(rem_static, ep.max_flips - ep.used_flips)})
        else:
            per_c = max(1, static_cap // num_cands)
            fl0 = min(max(0, per_c - ep.used_flips), ep.max_flips - ep.used_flips)
            if fl0 > 0:
                ep.step({"action": "advance", "candidate": 0, "flips": fl0})
            for cid in range(1, num_cands):
                if ep.done or ep.used_flips >= static_cap:
                    break
                ep.step({"action": "start", "noise": noise})
                if ep.done:
                    break
                fl = min(per_c if cid < num_cands - 1 else (static_cap - ep.used_flips), ep.max_flips - ep.used_flips)
                if fl > 0:
                    ep.step({"action": "advance", "candidate": cid, "flips": fl})

    if ep.done:
        return ep.receipt(), {"eligible": True, "intervention": "none_solved_in_static_cap"}

    intervention = "none"
    if ep.max_flips - ep.used_flips >= 1024 and rng.random() < p_extend:
        intervention = "selective_extend"
        obs = ep.observe()
        best_cid = int(min(obs["candidates"], key=lambda c: c["best_unsatisfied"])["id"])
        ep.step({"action": "advance", "candidate": best_cid, "flips": 1024})

    if not ep.done:
        ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt(), {"eligible": True, "intervention": intervention}


# ---------------- Calibration of Selective Controller + All GYM-02 Baselines ----------------

def calibrate_gym02_policies(
    cal_instances: Sequence[CNFInstance],
    backend: Any,
    sel_ctrl: SelectiveDeliberationController,
) -> Dict[str, Any]:
    """Tune tuned_static, family_routed_static, progress_control, and conservative
    selective-deliberation thresholds (explicitly permitting NO INTERVENTION!) strictly
    on calibration instances.
    """
    t0 = time.process_time_ns()

    exact_cache: Dict[str, Any] = {}
    for inst in cal_instances:
        exact_cache[inst.formula_sha256] = backend.solve(inst.n, inst.clauses, None)
    proxy = _CalExactProxyBackend(exact_cache)

    # 1. Tune public-bucket tuned_static (deployment reference)
    buckets: Dict[str, List[CNFInstance]] = {}
    for inst in cal_instances:
        proxy.set_current(inst.formula_sha256)
        with LDTFallbackEpisode.from_instance(inst, proxy) as ep_tmp:
            b = _public_regime_bucket(ep_tmp.observe())
        buckets.setdefault(b, []).append(inst)

    static_grid = [
        (0, 0.35, 1),
        (256, 0.55, 1),
        (1024, 0.55, 1),
        (2048, 0.55, 1),
        (2048, 0.55, 2),
        (4096, 0.55, 2),
    ]
    tuned_static_buckets: Dict[str, Dict[str, Any]] = {}
    for b_name, b_insts in sorted(buckets.items()):
        best_cfg = (0, 0.35, 1)
        best_obj = 1e18
        for cap, ns, kc in static_grid:
            cpus = []
            for inst in b_insts:
                proxy.set_current(inst.formula_sha256)
                with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                    r = run_static_candidate_policy(ep, cap, ns, kc)
                cpus.append(r["cpu_ns"] / 1e6)
            obj = _objective_ms(cpus)
            if obj < best_obj:
                best_obj = obj
                best_cfg = (cap, ns, kc)
        tuned_static_buckets[b_name] = {
            "cap": best_cfg[0],
            "noise": best_cfg[1],
            "num_candidates": best_cfg[2],
            "cal_obj_ms": round(best_obj, 4),
            "cal_n": len(b_insts),
        }

    tuned_baselines: Dict[str, Any] = {
        "tuned_static_buckets": tuned_static_buckets,
        "tuned_static_global_default": {"cap": 1024, "noise": 0.55, "num_candidates": 1},
    }

    # 2. Tune family-routed static (strong family-oracle static comparator)
    family_routed_table = tune_family_routed_static(cal_instances, proxy)
    tuned_baselines["family_routed_static"] = family_routed_table

    # 3. Tune progress heuristic
    best_prog = {"noise": 0.55, "max_stall": 1, "max_unsat_ratio": 0.06, "max_chunks": 6}
    best_pobj = 1e18
    for ns in (0.35, 0.55):
        for ms in (0, 1):
            for ur in (0.04, 0.10):
                cpus = []
                for inst in cal_instances:
                    proxy.set_current(inst.formula_sha256)
                    with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                        r = run_progress_control(ep, noise=ns, max_stall=ms, max_unsat_ratio=ur, max_chunks=6)
                    cpus.append(r["cpu_ns"] / 1e6)
                obj = _objective_ms(cpus)
                if obj < best_pobj:
                    best_pobj = obj
                    best_prog = {"noise": ns, "max_stall": ms, "max_unsat_ratio": ur, "max_chunks": 6}
    tuned_baselines["progress_control"] = {**best_prog, "cal_obj_ms": round(best_pobj, 4)}

    # 4. Tune conservative selective-deliberation thresholds strictly on eligible calibration formulas,
    #    EXPLICITLY including no_intervention_mode=True as a first-class candidate!
    t_sel0 = time.process_time_ns()
    eligible_cal = []
    for inst in cal_instances:
        proxy.set_current(inst.formula_sha256)
        with LDTFallbackEpisode.from_instance(inst, proxy) as ep_tmp:
            if is_eligible_for_deliberation(ep_tmp.observe()):
                eligible_cal.append(inst)

    # Evaluate explicit NO-INTERVENTION baseline on eligible calibration instances
    static_elig_cpus = []
    for inst in eligible_cal:
        proxy.set_current(inst.formula_sha256)
        with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
            r = run_tuned_static(ep, tuned_baselines)
        static_elig_cpus.append(r["cpu_ns"] / 1e6)
    no_interv_obj = _objective_ms(static_elig_cpus) if static_elig_cpus else 0.0

    # Candidate conservative grid (including explicit no_intervention!)
    candidates_grid = [
        # (no_interv, z_unc, tau_abort, tau_extend, allow_abort, allow_extend)
        (True, 2.0, 10.0, 100.0, False, False),
        (False, 0.5, 0.25, 1.0, True, True),
        (False, 0.5, 1.0, 2.5, True, True),
        (False, 1.0, 0.5, 2.0, True, True),
        (False, 1.0, 1.5, 4.0, True, True),
        (False, 1.5, 0.5, 3.0, True, True),
        (False, 1.5, 2.0, 6.0, True, True),
        (False, 1.0, 0.5, 999.0, True, False),   # abort-only
        (False, 1.0, 999.0, 2.0, False, True),   # extend-only
        (False, 0.5, 999.0, 1.0, False, True),   # extend-only aggressive
    ]

    best_tuple = candidates_grid[0]
    best_obj = no_interv_obj
    best_rates = {"p_abort": 0.0, "p_extend": 0.0}
    grid_trace: List[Dict[str, Any]] = []

    for cand in candidates_grid:
        no_iv, zu, ta, te, aa, ae = cand
        sel_ctrl.no_intervention_mode = no_iv
        sel_ctrl.z_unc = zu
        sel_ctrl.tau_abort_ms = ta
        sel_ctrl.tau_extend_ms = te
        sel_ctrl.allow_abort = aa
        sel_ctrl.allow_extend = ae

        cpus = []
        aborts = 0
        extends = 0
        for inst in eligible_cal:
            proxy.set_current(inst.formula_sha256)
            with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                r, info = sel_ctrl.run_episode(ep, tuned_baselines)
            cpus.append(r["cpu_ns"] / 1e6)
            if info["intervention"] == "early_abort":
                aborts += 1
            elif info["intervention"] == "selective_extend":
                extends += 1
        obj = _objective_ms(cpus) if cpus else 0.0
        n_el = max(1, len(eligible_cal))
        p_ab = aborts / n_el
        p_ex = extends / n_el
        grid_trace.append(
            {
                "no_intervention": no_iv,
                "z_unc": zu,
                "tau_abort_ms": ta,
                "tau_extend_ms": te,
                "allow_abort": aa,
                "allow_extend": ae,
                "cal_elig_obj_ms": round(obj, 4),
                "p_abort": round(p_ab, 4),
                "p_extend": round(p_ex, 4),
            }
        )
        # Require at least a tiny real improvement over pure no-intervention to activate interventions
        margin = 0.0 if no_iv else 0.05
        if obj + margin < best_obj:
            best_obj = obj
            best_tuple = cand
            best_rates = {"p_abort": p_ab, "p_extend": p_ex}

    (
        sel_ctrl.no_intervention_mode,
        sel_ctrl.z_unc,
        sel_ctrl.tau_abort_ms,
        sel_ctrl.tau_extend_ms,
        sel_ctrl.allow_abort,
        sel_ctrl.allow_extend,
    ) = best_tuple
    sel_ctrl.calibration_cpu_ns = time.process_time_ns() - t_sel0

    # Also record the best *active* (non-trivial) selective config if no-intervention won,
    # so the pilot can still transparently report matched random vs active selective diagnostics!
    active_candidates = [g for g in grid_trace if not g["no_intervention"] and (g["p_abort"] > 0 or g["p_extend"] > 0)]
    best_active_trace = min(active_candidates, key=lambda g: g["cal_elig_obj_ms"]) if active_candidates else None

    tuned_baselines["selective_calibration"] = {
        "selected_no_intervention_mode": sel_ctrl.no_intervention_mode,
        "z_unc": sel_ctrl.z_unc,
        "tau_abort_ms": sel_ctrl.tau_abort_ms,
        "tau_extend_ms": sel_ctrl.tau_extend_ms,
        "allow_abort": sel_ctrl.allow_abort,
        "allow_extend": sel_ctrl.allow_extend,
        "cal_no_intervention_obj_ms": round(no_interv_obj, 4),
        "cal_selected_obj_ms": round(best_obj, 4),
        "matched_random_rates": best_rates,
        "best_active_candidate": best_active_trace,
        "eligible_cal_count": len(eligible_cal),
        "grid_trace": grid_trace,
    }
    tuned_baselines["total_calibration_cpu_ns"] = int(time.process_time_ns() - t0)
    return tuned_baselines
