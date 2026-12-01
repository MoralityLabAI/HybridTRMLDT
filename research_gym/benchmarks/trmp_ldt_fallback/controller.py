"""Stage C Lightweight Metareasoning Controller & Independently Tuned Baselines.

All models, thresholds, and static/heuristic baselines are fitted strictly on
development roots and calibrated on separate calibration roots, using ONLY
public formula features and live local-search diagnostics (never oracle verdicts,
planted assignments, family ground truth, or future traces).

Full cost accounting: controller inference CPU is measured and charged via
episode.charge_controller_cpu(). Fitting and calibration CPU are recorded in
the frozen policy manifest for amortization reporting.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge

from families import CNFInstance, PUBLIC_STATIC_FEATURE_NAMES
from ldt_env import LDTFallbackEpisode, NOISES

CHUNKS: Tuple[int, ...] = (64, 192, 512, 1024, 2048, 4096)
CHUNK_CUMULATIVE: Tuple[int, ...] = (64, 256, 768, 1792, 3840, 7936)
STATE_DIM = len(PUBLIC_STATIC_FEATURE_NAMES) + 18


def extract_state_vector(obs: Dict[str, Any], next_chunk_flips: int) -> np.ndarray:
    """Build 34-dim public-only state vector from episode observation."""
    static = np.asarray(obs["public_features"], dtype=np.float64)
    m = max(1.0, float(obs["m"]))
    n = max(1.0, float(obs["n"]))
    cands = obs.get("candidates", [])
    used_flips = float(obs.get("used_flips", 0))
    rem_flips = float(obs.get("remaining_flips", 0))
    max_flips = max(1.0, used_flips + rem_flips)
    num_cands = len(cands)
    rem_cands = int(obs.get("remaining_candidates", 0))
    max_cands = max(1, num_cands + rem_cands)

    if cands:
        best_c = min(cands, key=lambda c: c["best_unsatisfied"])
        has_cand = 1.0
        best_unsat = float(best_c["best_unsatisfied"])
        cur_unsat = float(best_c["current_unsatisfied"])
        last_imp = float(best_c["last_improvement"])
        cur_stall = float(best_c["stall"])
        min_stall = float(min(c["stall"] for c in cands))
        active_noise = float(best_c["noise"])
        cand_used = max(1.0, float(best_c["used"]))
    else:
        has_cand = 0.0
        best_unsat = m * 0.125  # expected random 3-SAT unsat prior
        cur_unsat = best_unsat
        last_imp = 0.0
        cur_stall = 0.0
        min_stall = 0.0
        active_noise = 0.35
        cand_used = 1.0

    best_ratio = best_unsat / m
    cur_ratio = cur_unsat / m
    imp_ratio = last_imp / max(1.0, best_unsat + last_imp)
    gap_ratio = max(0.0, cur_unsat - best_unsat) / m
    elapsed_ms = float(obs.get("cpu_ns", 0)) / 1e6
    density = float(obs.get("density", m / n))
    log_n = math.log1p(n)
    frac_binary = float(static[4]) if len(static) > 4 else 0.0
    log_chunk = math.log1p(next_chunk_flips)
    best_per_var = best_unsat / n

    dyn = np.array(
        [
            has_cand,
            num_cands / float(max_cands),
            used_flips / max_flips,
            math.log1p(used_flips),
            best_ratio,
            cur_ratio,
            math.log1p(best_unsat),
            best_per_var,
            cur_stall,
            min_stall,
            imp_ratio,
            gap_ratio,
            active_noise,
            elapsed_ms,
            log_chunk,
            density * best_ratio,
            log_n * best_ratio,
            (cur_stall + 1.0) * best_ratio + frac_binary * best_ratio,
        ],
        dtype=np.float64,
    )
    return np.concatenate([static, dyn])


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        e = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + e)
    e = math.exp(max(z, -60.0))
    return e / (1.0 + e)


# ---------------- Counterfactual Trajectory Collection (Dev-Only) ----------------

def collect_dev_counterfactuals(
    dev_instances: Sequence[CNFInstance],
    backend: Any,
    *,
    max_flips: int = 8192,
) -> Dict[str, Any]:
    """Collect development-only counterfactual rollouts for Bellman VOI training.

    For each dev instance:
      - Measures direct exact fallback CPU (`exact_cpu_ms`).
      - Runs full single-candidate counterfactual trajectories for each noise in NOISES
        across CHUNKS, recording exact public state x_t and chunk CPU at every boundary.
      - Runs a multi-candidate restart counterfactual (switching to a fresh candidate
        when stalled after chunk 1 or 2) to learn start-new-hypothesis VOI.
    """
    t0 = time.process_time_ns()
    adv_records: List[Dict[str, Any]] = []
    restart_records: List[Dict[str, Any]] = []
    start0_records: List[Dict[str, Any]] = []
    exact_records: List[Dict[str, Any]] = []
    # Also retain per-instance exact + search trace for baseline tuning on dev
    instance_traces: List[Dict[str, Any]] = []

    for inst in dev_instances:
        # 1. Measure direct exact fallback cost
        with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep_ex:
            obs0 = ep_ex.observe()
            ep_ex.step({"action": "fallback", "phase": "none"})
            rec_ex = ep_ex.receipt()
        exact_ms = rec_ex["cpu_ns"] / 1e6
        exact_records.append(
            {
                "root_index": inst.root_index,
                "x_static": obs0["public_features"],
                "exact_ms": exact_ms,
                "status": rec_ex["status"],
            }
        )

        # 2. Single-candidate counterfactual trajectories across all 3 noises
        noise_traces: Dict[float, Dict[str, Any]] = {}
        for noise in NOISES:
            with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep:
                s0 = ep.observe()
                x0 = extract_state_vector(s0, CHUNKS[0])
                c_start_before = ep.total_cpu_ns
                ep.step({"action": "start", "noise": noise})
                start_ms = (ep.total_cpu_ns - c_start_before) / 1e6

                step_states: List[Tuple[np.ndarray, float, int, bool]] = []
                # If solved immediately at start (rare):
                if ep.done:
                    step_states.append((x0, start_ms, 0, True))
                else:
                    for ch_idx, ch in enumerate(CHUNKS):
                        if ep.done or ep.max_flips - ep.used_flips < ch:
                            break
                        obs_before = ep.observe()
                        x_t = extract_state_vector(obs_before, ch)
                        c_before = ep.total_cpu_ns
                        ep.step({"action": "advance", "candidate": 0, "flips": ch})
                        ch_ms = (ep.total_cpu_ns - c_before) / 1e6
                        if ch_idx == 0:
                            ch_ms += start_ms
                        step_states.append((x_t, ch_ms, ch, ep.done))
                        if ep.done:
                            break

                # Backward Bellman backup: exact counterfactual optimal continuation cost
                v_next = exact_ms
                solved_future = False
                for idx in range(len(step_states) - 1, -1, -1):
                    x_t, ch_ms, ch_flips, solved_here = step_states[idx]
                    if solved_here:
                        v_cont = ch_ms
                        solved_future = True
                    else:
                        v_cont = ch_ms + v_next
                    delta_voi = exact_ms - v_cont
                    adv_records.append(
                        {
                            "root_index": inst.root_index,
                            "instance_id": inst.instance_id,
                            "noise": noise,
                            "chunk_flips": ch_flips,
                            "x": x_t.tolist(),
                            "solved_here": int(solved_here),
                            "solved_future": int(solved_future),
                            "chunk_ms": ch_ms,
                            "exact_ms": exact_ms,
                            "delta_voi": delta_voi,
                        }
                    )
                    v_next = min(exact_ms, v_cont)

                # Initial decision at t=0: start this noise vs immediate fallback
                start0_records.append(
                    {
                        "root_index": inst.root_index,
                        "noise": noise,
                        "x0": x0.tolist(),
                        "delta_voi": exact_ms - v_next,
                        "solved_any": int(ep.done),
                    }
                )
                noise_traces[noise] = {
                    "solved": ep.done,
                    "used_flips": ep.used_flips,
                    "search_ms": ep.total_cpu_ns / 1e6,
                    "v_opt_ms": min(exact_ms, v_next),
                }

        # 3. Restart counterfactual: start cand 0 (noise=0.35), advance 256, then compare
        #    continuing cand 0 for 1024 flips vs starting fresh cand 1 (noise=0.55) for 1024 flips!
        with LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep_a, \
             LDTFallbackEpisode.from_instance(inst, backend, max_flips=max_flips) as ep_b:
            ep_a.step({"action": "start", "noise": 0.35})
            ep_b.step({"action": "start", "noise": 0.35})
            if not ep_a.done:
                ep_a.step({"action": "advance", "candidate": 0, "flips": 256})
                ep_b.step({"action": "advance", "candidate": 0, "flips": 256})
            if not ep_a.done:
                obs_mid = ep_a.observe()
                x_mid = extract_state_vector(obs_mid, 1024)
                # Arm A: continue candidate 0
                ca0 = ep_a.total_cpu_ns
                ep_a.step({"action": "advance", "candidate": 0, "flips": 1024})
                cost_a = (ep_a.total_cpu_ns - ca0) / 1e6 + (0.0 if ep_a.done else exact_ms)
                # Arm B: start fresh candidate 1 (noise 0.55) and advance 1024
                cb0 = ep_b.total_cpu_ns
                ep_b.step({"action": "start", "noise": 0.55})
                if not ep_b.done:
                    ep_b.step({"action": "advance", "candidate": 1, "flips": 1024})
                cost_b = (ep_b.total_cpu_ns - cb0) / 1e6 + (0.0 if ep_b.done else exact_ms)
                # Restart advantage (> 0 means restart beats continuing cand 0)
                restart_records.append(
                    {
                        "root_index": inst.root_index,
                        "x": x_mid.tolist(),
                        "restart_advantage_ms": cost_a - cost_b,
                        "restart_voi_vs_fallback_ms": exact_ms - cost_b,
                    }
                )

        instance_traces.append(
            {
                "instance_id": inst.instance_id,
                "root_index": inst.root_index,
                "family": inst.family,
                "stratum": inst.stratum,
                "n": inst.n,
                "m": len(inst.clauses),
                "exact_ms": exact_ms,
                "status": rec_ex["status"],
                "noise_traces": noise_traces,
            }
        )

    collect_cpu_ns = time.process_time_ns() - t0
    return {
        "adv_records": adv_records,
        "restart_records": restart_records,
        "start0_records": start0_records,
        "exact_records": exact_records,
        "instance_traces": instance_traces,
        "collect_cpu_ns": int(collect_cpu_ns),
    }


# ---------------- Lightweight Pure-NumPy VOI Metareasoner ----------------

@dataclass
class VOIController:
    """Ultra-lightweight pure-NumPy metareasoning controller with fold uncertainty."""

    x_mean: List[float]
    x_std: List[float]
    static_mean: List[float]
    static_std: List[float]
    # Ensemble of K=5 dev-root-fold Ridge models for delta_voi (gives mean + uncertainty sigma!)
    voi_weights: List[List[float]]
    voi_intercepts: List[float]
    # Logistic model for P(solve_future | x)
    psolve_weight: List[float]
    psolve_intercept: float
    # Exact fallback cost predictor (log1p(ms))
    exact_weight: List[float]
    exact_intercept: float
    # Chunk search cost predictor (ms)
    chunk_weight: List[float]
    chunk_intercept: float
    # Start-0 per-noise expected VOI models
    start0_weights: Dict[str, List[float]]
    start0_intercepts: Dict[str, float]
    # Restart advantage model (fresh candidate vs continuing current candidate)
    restart_weight: List[float]
    restart_intercept: float
    # Tuned decision thresholds (calibrated strictly on calibration split)
    tau_voi: float = 0.0
    lambda_unc: float = 0.25
    tau_start0: float = 0.0
    tau_restart: float = 0.15
    alpha_blend: float = 0.5
    abstain_ratio: float = 0.92
    fit_cpu_ns: int = 0
    calibration_cpu_ns: int = 0

    def __post_init__(self) -> None:
        self._xm = np.asarray(self.x_mean, dtype=np.float64)
        self._xs = np.maximum(np.asarray(self.x_std, dtype=np.float64), 1e-6)
        self._sm = np.asarray(self.static_mean, dtype=np.float64)
        self._ss = np.maximum(np.asarray(self.static_std, dtype=np.float64), 1e-6)
        self._vw = np.asarray(self.voi_weights, dtype=np.float64)  # (K, D)
        self._vb = np.asarray(self.voi_intercepts, dtype=np.float64)  # (K,)
        self._pw = np.asarray(self.psolve_weight, dtype=np.float64)
        self._ew = np.asarray(self.exact_weight, dtype=np.float64)
        self._cw = np.asarray(self.chunk_weight, dtype=np.float64)
        self._rw = np.asarray(self.restart_weight, dtype=np.float64)
        self._s0w = {k: np.asarray(v, dtype=np.float64) for k, v in self.start0_weights.items()}

    def _norm_x(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self._xm) / self._xs, -6.0, 6.0)

    def _norm_s(self, s: np.ndarray) -> np.ndarray:
        return np.clip((s - self._sm) / self._ss, -6.0, 6.0)

    def predict_exact_ms(self, obs: Dict[str, Any]) -> float:
        s = np.asarray(obs["public_features"], dtype=np.float64)
        sn = self._norm_s(s)
        pred_log = float(np.dot(self._ew, sn) + self.exact_intercept)
        return max(0.05, math.expm1(min(max(pred_log, 0.0), 10.0)))

    def score_state(self, obs: Dict[str, Any], next_chunk: int, *, feature_override: Optional[np.ndarray] = None) -> Dict[str, float]:
        x = feature_override if feature_override is not None else extract_state_vector(obs, next_chunk)
        xn = self._norm_x(x)
        # Fold ensemble VOI predictions -> mean & epistemic std
        fold_preds = self._vw @ xn + self._vb
        voi_direct_mean = float(np.mean(fold_preds))
        voi_sigma = float(np.std(fold_preds))

        p_solve = _sigmoid(float(np.dot(self._pw, xn) + self.psolve_intercept))
        exact_ms = self.predict_exact_ms(obs)
        chunk_ms = max(0.01, float(np.dot(self._cw, xn) + self.chunk_intercept))
        voi_analytic = p_solve * exact_ms - chunk_ms

        blended_voi = self.alpha_blend * voi_direct_mean + (1.0 - self.alpha_blend) * voi_analytic
        net_voi = blended_voi - self.lambda_unc * voi_sigma
        restart_adv = float(np.dot(self._rw, xn) + self.restart_intercept)
        return {
            "net_voi": net_voi,
            "voi_direct": voi_direct_mean,
            "voi_analytic": voi_analytic,
            "voi_sigma": voi_sigma,
            "p_solve": p_solve,
            "pred_exact_ms": exact_ms,
            "pred_chunk_ms": chunk_ms,
            "restart_adv": restart_adv,
        }

    def choose_start_noise(self, obs: Dict[str, Any], *, feature_override: Optional[np.ndarray] = None) -> Tuple[Optional[float], float]:
        x0 = feature_override if feature_override is not None else extract_state_vector(obs, CHUNKS[0])
        xn = self._norm_x(x0)
        best_noise = None
        best_score = -1e9
        for noise in NOISES:
            key = f"{noise:.2f}"
            sc = float(np.dot(self._s0w[key], xn) + self.start0_intercepts[key])
            if sc > best_score:
                best_score = sc
                best_noise = noise
        return best_noise, best_score

    def run_episode(
        self,
        ep: LDTFallbackEpisode,
        *,
        phase: str = "none",
        sham_obs_source: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute actual online metareasoning policy on an episode, charging all controller CPU."""
        # Step 0: decide whether to start local search, fallback directly, or abstain
        t0 = time.process_time_ns()
        obs = ep.observe()
        score_obs = sham_obs_source if sham_obs_source is not None else obs
        if ep.soft_cpu_ns is not None:
            rem_ms = max(0.0, (ep.soft_cpu_ns - ep.total_cpu_ns) / 1e6)
            if self.predict_exact_ms(score_obs) > rem_ms * self.abstain_ratio and rem_ms < 0.5:
                ep.charge_controller_cpu(time.process_time_ns() - t0)
                ep.step({"action": "abstain"})
                return ep.receipt()

        best_noise, start_score = self.choose_start_noise(score_obs)
        sc0 = self.score_state(score_obs, CHUNKS[0])
        ep.charge_controller_cpu(time.process_time_ns() - t0)

        if max(start_score, sc0["net_voi"]) <= self.tau_start0 or ep.max_flips < CHUNKS[0]:
            ep.step({"action": "fallback", "phase": "none"})
            return ep.receipt()

        # Start initial candidate
        used_noises = [best_noise]
        ep.step({"action": "start", "noise": best_noise})
        if ep.done:
            return ep.receipt()

        # Iterative chunk allocation with continuation / restart / fallback / abstain
        for ch_idx, ch in enumerate(CHUNKS):
            if ep.done:
                break
            if ep.max_flips - ep.used_flips < ch:
                break
            t_dec = time.process_time_ns()
            obs = ep.observe()
            # Soft CPU guard -> abstain cleanly if budget almost exhausted
            if ep.soft_cpu_ns is not None and ep.total_cpu_ns >= ep.soft_cpu_ns:
                ep.charge_controller_cpu(time.process_time_ns() - t_dec)
                ep.step({"action": "abstain"})
                return ep.receipt()

            eval_obs = sham_obs_source if sham_obs_source is not None else obs
            sc = self.score_state(eval_obs, ch)
            cands = obs["candidates"]
            best_c = min(cands, key=lambda c: c["best_unsatisfied"])
            cid = int(best_c["id"])

            # Check whether to allocate computation to a new hypothesis (candidate)
            should_restart = (
                ch_idx >= 1
                and obs["remaining_candidates"] > 0
                and best_c["stall"] >= 1
                and sc["restart_adv"] > self.tau_restart
                and (sc["net_voi"] + sc["restart_adv"]) > self.tau_voi
            )
            should_continue = sc["net_voi"] > self.tau_voi
            ep.charge_controller_cpu(time.process_time_ns() - t_dec)

            if should_restart:
                next_noise = next((ns for ns in (0.55, 0.35, 0.15) if ns not in used_noises), 0.55)
                used_noises.append(next_noise)
                ep.step({"action": "start", "noise": next_noise})
                if ep.done:
                    break
                new_cid = len(ep.candidates) - 1
                ep.step({"action": "advance", "candidate": new_cid, "flips": ch})
            elif should_continue:
                ep.step({"action": "advance", "candidate": cid, "flips": ch})
            else:
                break

        if not ep.done:
            # Check soft budget before fallback -> abstain if soft budget hit
            if ep.soft_cpu_ns is not None and ep.total_cpu_ns >= ep.soft_cpu_ns:
                ep.step({"action": "abstain"})
            else:
                ep.step({"action": "fallback", "phase": phase if ep.candidates else "none"})
        return ep.receipt()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": "TRMP-LDT-FALLBACK-GYM-01/voi_controller/v1",
            "state_dim": len(self.x_mean),
            "chunks": list(CHUNKS),
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "static_mean": self.static_mean,
            "static_std": self.static_std,
            "voi_weights": self.voi_weights,
            "voi_intercepts": self.voi_intercepts,
            "psolve_weight": self.psolve_weight,
            "psolve_intercept": self.psolve_intercept,
            "exact_weight": self.exact_weight,
            "exact_intercept": self.exact_intercept,
            "chunk_weight": self.chunk_weight,
            "chunk_intercept": self.chunk_intercept,
            "start0_weights": self.start0_weights,
            "start0_intercepts": self.start0_intercepts,
            "restart_weight": self.restart_weight,
            "restart_intercept": self.restart_intercept,
            "tau_voi": self.tau_voi,
            "lambda_unc": self.lambda_unc,
            "tau_start0": self.tau_start0,
            "tau_restart": self.tau_restart,
            "alpha_blend": self.alpha_blend,
            "abstain_ratio": self.abstain_ratio,
            "fit_cpu_ns": self.fit_cpu_ns,
            "calibration_cpu_ns": self.calibration_cpu_ns,
        }

    def manifest_sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VOIController":
        return cls(
            x_mean=d["x_mean"],
            x_std=d["x_std"],
            static_mean=d["static_mean"],
            static_std=d["static_std"],
            voi_weights=d["voi_weights"],
            voi_intercepts=d["voi_intercepts"],
            psolve_weight=d["psolve_weight"],
            psolve_intercept=float(d["psolve_intercept"]),
            exact_weight=d["exact_weight"],
            exact_intercept=float(d["exact_intercept"]),
            chunk_weight=d["chunk_weight"],
            chunk_intercept=float(d["chunk_intercept"]),
            start0_weights=d["start0_weights"],
            start0_intercepts={k: float(v) for k, v in d["start0_intercepts"].items()},
            restart_weight=d["restart_weight"],
            restart_intercept=float(d["restart_intercept"]),
            tau_voi=float(d["tau_voi"]),
            lambda_unc=float(d["lambda_unc"]),
            tau_start0=float(d["tau_start0"]),
            tau_restart=float(d["tau_restart"]),
            alpha_blend=float(d["alpha_blend"]),
            abstain_ratio=float(d["abstain_ratio"]),
            fit_cpu_ns=int(d.get("fit_cpu_ns", 0)),
            calibration_cpu_ns=int(d.get("calibration_cpu_ns", 0)),
        )


def fit_voi_controller(dev_data: Dict[str, Any]) -> VOIController:
    """Fit VOIController strictly on development counterfactual trajectories."""
    t0 = time.process_time_ns()
    adv = dev_data["adv_records"]
    X = np.asarray([r["x"] for r in adv], dtype=np.float64)
    y_voi = np.asarray([r["delta_voi"] for r in adv], dtype=np.float64)
    y_sol = np.asarray([r["solved_future"] for r in adv], dtype=np.int32)
    y_chk = np.asarray([r["chunk_ms"] for r in adv], dtype=np.float64)
    roots = np.asarray([r["root_index"] for r in adv], dtype=np.int32)

    x_mean = np.mean(X, axis=0)
    x_std = np.maximum(np.std(X, axis=0), 1e-6)
    Xn = np.clip((X - x_mean) / x_std, -6.0, 6.0)

    # K=5 root-grouped fold ensemble for epistemic uncertainty
    unique_roots = sorted(set(int(r) for r in roots))
    n_folds = min(5, max(2, len(unique_roots)))
    voi_weights: List[List[float]] = []
    voi_intercepts: List[float] = []
    # Clip extreme outlier VOI targets for numerical stability in Ridge
    y_voi_clip = np.clip(y_voi, -20.0, 50.0)
    for k in range(n_folds):
        hold_roots = set(unique_roots[k::n_folds])
        mask = np.array([int(r) not in hold_roots for r in roots], dtype=bool)
        if not np.any(mask):
            mask = np.ones(len(roots), dtype=bool)
        reg = Ridge(alpha=15.0)
        reg.fit(Xn[mask], y_voi_clip[mask])
        voi_weights.append(reg.coef_.tolist())
        voi_intercepts.append(float(reg.intercept_))

    # Logistic regression for P(solve_future | x)
    if len(set(y_sol.tolist())) >= 2:
        clf = LogisticRegression(C=0.5, max_iter=500)
        clf.fit(Xn, y_sol)
        pw = clf.coef_[0].tolist()
        pb = float(clf.intercept_[0])
    else:
        pw = [0.0] * X.shape[1]
        pb = 0.0

    # Chunk CPU predictor
    reg_chk = Ridge(alpha=10.0)
    reg_chk.fit(Xn, np.clip(y_chk, 0.0, 20.0))

    # Exact fallback cost predictor from static public features
    ex_recs = dev_data["exact_records"]
    S = np.asarray([r["x_static"] for r in ex_recs], dtype=np.float64)
    y_ex = np.log1p(np.asarray([max(0.0, r["exact_ms"]) for r in ex_recs], dtype=np.float64))
    s_mean = np.mean(S, axis=0)
    s_std = np.maximum(np.std(S, axis=0), 1e-6)
    Sn = np.clip((S - s_mean) / s_std, -6.0, 6.0)
    reg_ex = Ridge(alpha=10.0)
    reg_ex.fit(Sn, y_ex)

    # Per-noise start-0 VOI predictors
    start0_weights: Dict[str, List[float]] = {}
    start0_intercepts: Dict[str, float] = {}
    for noise in NOISES:
        key = f"{noise:.2f}"
        sub = [r for r in dev_data["start0_records"] if abs(r["noise"] - noise) < 1e-6]
        X0 = np.clip((np.asarray([r["x0"] for r in sub], dtype=np.float64) - x_mean) / x_std, -6.0, 6.0)
        y0 = np.clip(np.asarray([r["delta_voi"] for r in sub], dtype=np.float64), -20.0, 50.0)
        reg0 = Ridge(alpha=20.0)
        reg0.fit(X0, y0)
        start0_weights[key] = reg0.coef_.tolist()
        start0_intercepts[key] = float(reg0.intercept_)

    # Restart advantage predictor
    rst = dev_data["restart_records"]
    if len(rst) >= 10:
        Xr = np.clip((np.asarray([r["x"] for r in rst], dtype=np.float64) - x_mean) / x_std, -6.0, 6.0)
        yr = np.clip(np.asarray([r["restart_advantage_ms"] for r in rst], dtype=np.float64), -20.0, 20.0)
        reg_r = Ridge(alpha=25.0)
        reg_r.fit(Xr, yr)
        rw = reg_r.coef_.tolist()
        rb = float(reg_r.intercept_)
    else:
        rw = [0.0] * X.shape[1]
        rb = -1.0

    fit_cpu_ns = int(dev_data.get("collect_cpu_ns", 0)) + (time.process_time_ns() - t0)
    return VOIController(
        x_mean=x_mean.tolist(),
        x_std=x_std.tolist(),
        static_mean=s_mean.tolist(),
        static_std=s_std.tolist(),
        voi_weights=voi_weights,
        voi_intercepts=voi_intercepts,
        psolve_weight=pw,
        psolve_intercept=pb,
        exact_weight=reg_ex.coef_.tolist(),
        exact_intercept=float(reg_ex.intercept_),
        chunk_weight=reg_chk.coef_.tolist(),
        chunk_intercept=float(reg_chk.intercept_),
        start0_weights=start0_weights,
        start0_intercepts=start0_intercepts,
        restart_weight=rw,
        restart_intercept=rb,
        fit_cpu_ns=fit_cpu_ns,
    )


# ---------------- Independently Tuned Baseline Policies ----------------

def run_direct_exact(ep: LDTFallbackEpisode) -> Dict[str, Any]:
    ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt()


def run_frozen_14c_static(ep: LDTFallbackEpisode, frozen_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Reference 14C frozen static policy mapped via public (n, density) only."""
    strata = frozen_cfg["strata"]
    # Nearest stratum in normalized (n, density) space using public observation
    obs = ep.observe()
    n, d = obs["n"], obs["density"]
    best_j = min(
        range(len(strata)),
        key=lambda j: ((strata[j][0] - n) / 96.0) ** 2 + ((strata[j][1] - d) / 0.5) ** 2,
    )
    cap, noise = frozen_cfg["choices"]["plain"][str(best_j)]
    cap = min(int(cap), ep.max_flips)
    if cap > 0:
        ep.step({"action": "start", "noise": float(noise)})
        if not ep.done:
            ep.step({"action": "advance", "candidate": 0, "flips": cap})
    if not ep.done:
        ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt()


def run_static_candidate_policy(
    ep: LDTFallbackEpisode,
    cap: int,
    noise: float,
    num_candidates: int = 1,
    phase: str = "none",
) -> Dict[str, Any]:
    """Static prepass with configurable cap, noise, and 1/2/4 candidates."""
    cap = min(int(cap), ep.max_flips)
    k_cands = max(1, min(int(num_candidates), ep.max_candidates))
    if cap > 0:
        per_cand = max(1, cap // k_cands)
        rem = cap
        for i in range(k_cands):
            if ep.done or rem <= 0:
                break
            ep.step({"action": "start", "noise": float(noise)})
            if ep.done:
                break
            fl = min(per_cand if i < k_cands - 1 else rem, ep.max_flips - ep.used_flips)
            if fl > 0:
                ep.step({"action": "advance", "candidate": i, "flips": fl})
                rem -= fl
    if not ep.done:
        ep.step({"action": "fallback", "phase": phase if ep.candidates else "none"})
    return ep.receipt()


def run_progress_control(
    ep: LDTFallbackEpisode,
    *,
    noise: float = 0.55,
    max_stall: int = 1,
    max_unsat_ratio: float = 0.08,
    max_chunks: int = 6,
) -> Dict[str, Any]:
    """Progress/stall-based heuristic controller."""
    ep.step({"action": "start", "noise": float(noise)})
    if ep.done:
        return ep.receipt()
    for ch in CHUNKS[:max_chunks]:
        if ep.done or ep.max_flips - ep.used_flips < ch:
            break
        ep.step({"action": "advance", "candidate": 0, "flips": ch})
        if ep.done:
            break
        obs = ep.observe()
        c0 = obs["candidates"][0]
        ratio = c0["best_unsatisfied"] / max(1.0, float(obs["m"]))
        if c0["stall"] > max_stall and ratio > max_unsat_ratio:
            break
    if not ep.done:
        ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt()


def run_portfolio_control(
    ep: LDTFallbackEpisode,
    *,
    num_candidates: int = 3,
    cap: int = 2048,
) -> Dict[str, Any]:
    """Multi-candidate round-robin portfolio across diverse noise settings."""
    noises = (0.55, 0.35, 0.15, 0.55)[: min(num_candidates, ep.max_candidates)]
    cap = min(int(cap), ep.max_flips)
    for ns in noises:
        if ep.done:
            break
        ep.step({"action": "start", "noise": ns})
    quanta = (64, 192, 512)
    for q in quanta:
        if ep.done or ep.used_flips >= cap:
            break
        for cid in range(len(ep.candidates)):
            if ep.done or ep.used_flips >= cap:
                break
            fl = min(q, cap - ep.used_flips, ep.max_flips - ep.used_flips)
            if fl > 0:
                ep.step({"action": "advance", "candidate": cid, "flips": fl})
    if not ep.done:
        ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt()


def run_random_control(
    ep: LDTFallbackEpisode,
    *,
    p_start: float = 0.75,
    p_continue: float = 0.55,
) -> Dict[str, Any]:
    """Randomized stopping control (deterministic given episode seed)."""
    rng = random.Random(ep.seed + 31337)
    if rng.random() < p_start:
        noise = rng.choice(NOISES)
        ep.step({"action": "start", "noise": noise})
        for ch in CHUNKS:
            if ep.done or ep.max_flips - ep.used_flips < ch:
                break
            ep.step({"action": "advance", "candidate": 0, "flips": ch})
            if ep.done or rng.random() > p_continue:
                break
    if not ep.done:
        ep.step({"action": "fallback", "phase": "none"})
    return ep.receipt()


# ---------------- Calibration (Strictly on Calibration Split) ----------------

def _objective_ms(cpu_ms_list: Sequence[float]) -> float:
    arr = np.asarray(cpu_ms_list, dtype=np.float64)
    return float(np.mean(arr) + 0.05 * np.percentile(arr, 95))


def _public_regime_bucket(obs: Dict[str, Any]) -> str:
    """Public-only structural bucket derived purely from clause widths & density (no family label)."""
    sf = obs["public_features"]
    frac_ternary = sf[5]
    frac_binary = sf[4]
    frac_wide = sf[6]
    density = obs["density"]
    if frac_ternary > 0.99:
        if density < 4.1:
            return "pure_3cnf_low"
        if density <= 4.45:
            return "pure_3cnf_mid"
        return "pure_3cnf_high"
    if frac_wide > 0.05:
        return "mixed_wide_cnf"
    if frac_binary > 0.50:
        return "binary_heavy_cnf"
    return "mixed_general_cnf"


class _CalExactProxyBackend:
    """Calibration-only exact solver proxy caching the measured single live exact run per calibration formula.
    Used strictly during calibration hyperparameter grid search; never used in pilot or confirmation evaluation.
    """

    def __init__(self, exact_cache: Dict[str, Any]):
        self._cache = exact_cache
        self._cur_key: Optional[str] = None
        self.mode = "cal_proxy"
        self.setup_cpu_ns = 0

    def set_current(self, formula_sha256: str) -> None:
        self._cur_key = formula_sha256

    def solve(self, n: int, clauses: Sequence[Sequence[int]], hint: Optional[np.ndarray] = None) -> Any:
        assert self._cur_key is not None
        return self._cache[self._cur_key]


def tune_all_policies_on_calibration(
    cal_instances: Sequence[CNFInstance],
    backend: Any,
    voi_ctrl: VOIController,
) -> Dict[str, Any]:
    """Independently tune tuned_static (per public structural bucket & 1/2/4 candidates),
    progress_control, portfolio_control, random_control, and voi_metareasoner thresholds
    strictly on calibration roots.
    """
    t0 = time.process_time_ns()

    # Measure live exact fallback once per calibration formula so grid search is fast and exact
    exact_cache: Dict[str, Any] = {}
    for inst in cal_instances:
        exact_cache[inst.formula_sha256] = backend.solve(inst.n, inst.clauses, None)
    proxy = _CalExactProxyBackend(exact_cache)

    # 1. Tune strongest static comparator per public structural bucket over (cap, noise, k_cands in {1,2,4})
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
        (4096, 0.55, 4),
    ]
    tuned_static_table: Dict[str, Dict[str, Any]] = {}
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
        tuned_static_table[b_name] = {
            "cap": best_cfg[0],
            "noise": best_cfg[1],
            "num_candidates": best_cfg[2],
            "cal_obj_ms": round(best_obj, 4),
            "cal_n": len(b_insts),
        }

    # Global fallback default for any unseen bucket
    best_global_static = (1024, 0.55, 1)
    best_gobj = 1e18
    for cap, ns, kc in [(0, 0.35, 1), (1024, 0.55, 1), (2048, 0.55, 2)]:
        cpus = []
        for inst in cal_instances:
            proxy.set_current(inst.formula_sha256)
            with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                r = run_static_candidate_policy(ep, cap, ns, kc)
            cpus.append(r["cpu_ns"] / 1e6)
        obj = _objective_ms(cpus)
        if obj < best_gobj:
            best_gobj = obj
            best_global_static = (cap, ns, kc)

    # 2. Tune progress control
    best_prog = {"noise": 0.55, "max_stall": 1, "max_unsat_ratio": 0.05, "max_chunks": 6}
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

    # 3. Tune portfolio control
    best_port = {"num_candidates": 2, "cap": 1024}
    best_port_obj = 1e18
    for kc in (2, 3, 4):
        for cap in (1024, 2048):
            cpus = []
            for inst in cal_instances:
                proxy.set_current(inst.formula_sha256)
                with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                    r = run_portfolio_control(ep, num_candidates=kc, cap=cap)
                cpus.append(r["cpu_ns"] / 1e6)
            obj = _objective_ms(cpus)
            if obj < best_port_obj:
                best_port_obj = obj
                best_port = {"num_candidates": kc, "cap": cap}

    # 4. Tune random control
    best_rand = {"p_start": 0.75, "p_continue": 0.5}
    best_rand_obj = 1e18
    for ps in (0.5, 0.8):
        for pc in (0.3, 0.65):
            cpus = []
            for inst in cal_instances:
                proxy.set_current(inst.formula_sha256)
                with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                    r = run_random_control(ep, p_start=ps, p_continue=pc)
                cpus.append(r["cpu_ns"] / 1e6)
            obj = _objective_ms(cpus)
            if obj < best_rand_obj:
                best_rand_obj = obj
                best_rand = {"p_start": ps, "p_continue": pc}

    # 5. Tune VOI metareasoner thresholds strictly on calibration split
    t_voi_cal0 = time.process_time_ns()
    best_voi_params = (0.0, 0.25, 0.0, 0.15, 0.65)
    best_vobj = 1e18
    for tau_v in (-0.25, 0.0, 0.25, 0.6):
        for lam in (0.0, 0.35):
            for tau_s0 in (-0.15, 0.20):
                voi_ctrl.tau_voi = tau_v
                voi_ctrl.lambda_unc = lam
                voi_ctrl.tau_start0 = tau_s0
                voi_ctrl.alpha_blend = 0.65
                cpus = []
                for inst in cal_instances:
                    proxy.set_current(inst.formula_sha256)
                    with LDTFallbackEpisode.from_instance(inst, proxy) as ep:
                        r = voi_ctrl.run_episode(ep)
                    cpus.append(r["cpu_ns"] / 1e6)
                obj = _objective_ms(cpus)
                if obj < best_vobj:
                    best_vobj = obj
                    best_voi_params = (tau_v, lam, tau_s0, 0.15, 0.65)

    (
        voi_ctrl.tau_voi,
        voi_ctrl.lambda_unc,
        voi_ctrl.tau_start0,
        voi_ctrl.tau_restart,
        voi_ctrl.alpha_blend,
    ) = best_voi_params
    voi_ctrl.calibration_cpu_ns = time.process_time_ns() - t_voi_cal0
    total_cal_cpu_ns = time.process_time_ns() - t0

    return {
        "tuned_static_buckets": tuned_static_table,
        "tuned_static_global_default": {
            "cap": best_global_static[0],
            "noise": best_global_static[1],
            "num_candidates": best_global_static[2],
            "cal_obj_ms": round(best_gobj, 4),
        },
        "progress_control": {**best_prog, "cal_obj_ms": round(best_pobj, 4)},
        "portfolio_control": {**best_port, "cal_obj_ms": round(best_port_obj, 4)},
        "random_control": {**best_rand, "cal_obj_ms": round(best_rand_obj, 4)},
        "voi_metareasoner_cal": {
            "tau_voi": voi_ctrl.tau_voi,
            "lambda_unc": voi_ctrl.lambda_unc,
            "tau_start0": voi_ctrl.tau_start0,
            "tau_restart": voi_ctrl.tau_restart,
            "alpha_blend": voi_ctrl.alpha_blend,
            "cal_obj_ms": round(best_vobj, 4),
        },
        "total_calibration_cpu_ns": int(total_cal_cpu_ns),
    }


def run_tuned_static(ep: LDTFallbackEpisode, tuned_baselines: Dict[str, Any]) -> Dict[str, Any]:
    obs = ep.observe()
    b = _public_regime_bucket(obs)
    cfg = tuned_baselines["tuned_static_buckets"].get(b, tuned_baselines["tuned_static_global_default"])
    return run_static_candidate_policy(ep, cfg["cap"], cfg["noise"], cfg["num_candidates"])
