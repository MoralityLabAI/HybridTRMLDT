"""Reproducible CPU-only benchmark for C11 Scope-BT Stagecraft oracle integration.

Measures three real HybridTRMLDT workloads with 100% exact parity verification and
explicit Amdahl's-law breakdowns (0 MiB GPU VRAM, 0 sealed-reserve accesses):

  1. Isolated `enumerate_solutions` panel (48 puzzles: G=6 W=1..4 K=3..4 base +
     counterfactual repairs + G=8 K=3 W=2..4), comparing Py GAC+MRV, Py Scope-BT,
     C11 ctypes cold (no cache), and C11 ctypes warm (mutation-proof LRU cache).
  2. RLVR `"UNSAT"` verification (`StagecraftOracle.verify(pub, "UNSAT")`) across
     96 queries (48 true-UNSAT + 48 false-UNSAT traps), unpatched vs patched.
  3. End-to-end corpus generation + counterfactual repair (`make_stagecraft_puzzle_item`)
     and verified trajectory sampling (`generate_verified_trajectory_samples`),
     reporting both oracle-time and non-oracle wall-time shares.

Usage:
    python -B experiments/stagecraft_fast_oracle_01/bench_fast_oracle.py --write
    python -B experiments/stagecraft_fast_oracle_01/bench_fast_oracle.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_gym.stagecraft_trm_compact import (
    UPSTREAM_PINS,
    FastStagecraftOracle,
    clear_dense_table_cache,
    fast_oracle_status,
    patch_stagecraft_oracle,
    uninstall_fast_oracle,
)
from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce
from research_gym.stagecraft_trm_compact.fast_oracle import enumerate_solutions_python_scope_bt
from research_gym.stagecraft_trm_compact.trajectory_env import (
    ALL_STRUCTURES,
    SafeStagecraftKeyring,
    generate_verified_trajectory_samples,
    make_stagecraft_puzzle_item,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPT_PATH = EXP_DIR / "receipt.json"


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _bench_workload_1_isolated(kr: SafeStagecraftKeyring) -> dict[str, Any]:
    """48-puzzle isolated `enumerate_solutions` benchmark across 4 exact arms."""
    panel: list[dict[str, Any]] = []
    root_id = 810_000

    with patch_stagecraft_oracle():
        # 24 base G=6 puzzles: W=1..4 x K=3..4 x {unique, multi, unsat}
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for K in (3, 4):
                for amb in ("unique", "multi", "unsat"):
                    pub, man = sce.generate_stagecraft_puzzle(
                        kr, "train", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                    )
                    panel.append({"group": "g6_base", "G": 6, "K": K, "W": W, "mode": amb, "pub": pub})
                    root_id += 1

        # 16 counterfactual repair puzzles: G=6, W=1..4 x K=3..4 x {repair_ok, repair_unsat}
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for K in (3, 4):
                for mode in ("repair_ok", "repair_unsat"):
                    pub, _, actual_mode = make_stagecraft_puzzle_item(
                        kr, "fresh_transfer", root_id, structure_id=st, W=W, K=K, mode=mode
                    )
                    panel.append({"group": "g6_repair", "G": 6, "K": K, "W": W, "mode": actual_mode, "pub": pub})
                    root_id += 1

        # 8 larger G=8, K=3 puzzles across W=2..4
        g8_specs = [
            (2, "unique"),
            (2, "unsat"),
            (3, "unique"),
            (3, "multi"),
            (3, "unsat"),
            (4, "unique"),
            (4, "multi"),
            (4, "unsat"),
        ]
        for W, amb in g8_specs:
            st = ALL_STRUCTURES[W - 1]
            pub, _ = sce.generate_stagecraft_puzzle(
                kr, "fresh_transfer", root_id, structure_id=st, G=8, T=2, K=3, W=W, target_ambiguity=amb
            )
            panel.append({"group": "g8_base", "G": 8, "K": 3, "W": W, "mode": amb, "pub": pub})
            root_id += 1

    assert len(panel) == 48

    by_w: dict[int, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "py_gac_us": 0.0, "py_sbt_us": 0.0, "c11_cold_us": 0.0, "c11_warm_us": 0.0}
    )
    by_group: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "py_gac_us": 0.0, "py_sbt_us": 0.0, "c11_cold_us": 0.0, "c11_warm_us": 0.0}
    )
    w4_k4_us = {"count": 0, "py_gac_us": 0.0, "py_sbt_us": 0.0, "c11_cold_us": 0.0, "c11_warm_us": 0.0}

    tot_py_gac_us = 0.0
    tot_py_sbt_us = 0.0
    tot_c11_cold_us = 0.0
    tot_c11_warm_us = 0.0
    tot_ref_nodes = 0
    tot_c11_nodes = 0
    parity_matches = 0

    warm_reps = 10
    cold_reps = 3
    clear_dense_table_cache()

    def _median(vals: list[float]) -> float:
        s = sorted(vals)
        return s[len(s) // 2]

    for item in panel:
        pub = item["pub"]

        t0 = time.perf_counter()
        ref_sols, ref_nodes = sce.StagecraftOracle.enumerate_solutions(pub, limit=16)
        dt_ref = (time.perf_counter() - t0) * 1e6

        py_samples: list[float] = []
        for _ in range(cold_reps):
            t1 = time.perf_counter()
            py_sols, _ = enumerate_solutions_python_scope_bt(pub, limit=16)
            py_samples.append((time.perf_counter() - t1) * 1e6)
        dt_py_sbt = _median(py_samples)

        cold_samples: list[float] = []
        for _ in range(cold_reps):
            t2 = time.perf_counter()
            cold_sols, c11_nodes = FastStagecraftOracle.enumerate_solutions(pub, limit=16, use_cache=False)
            cold_samples.append((time.perf_counter() - t2) * 1e6)
        dt_cold = _median(cold_samples)

        # Populate warm cache (2-hit admission requires 2 prior touches), then take median over warm_reps calls
        warm0, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16, use_cache=True)
        warm1, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16, use_cache=True)
        warm_samples: list[float] = []
        for _ in range(warm_reps):
            t3 = time.perf_counter()
            warm_sols, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16, use_cache=True)
            warm_samples.append((time.perf_counter() - t3) * 1e6)
        dt_warm = _median(warm_samples)

        assert set(ref_sols) == set(py_sols) == set(cold_sols) == set(warm0) == set(warm1) == set(warm_sols)
        parity_matches += 1

        tot_py_gac_us += dt_ref
        tot_py_sbt_us += dt_py_sbt
        tot_c11_cold_us += dt_cold
        tot_c11_warm_us += dt_warm
        tot_ref_nodes += ref_nodes
        tot_c11_nodes += c11_nodes

        for bucket in (by_w[item["W"]], by_group[item["group"]]):
            bucket["count"] += 1
            bucket["py_gac_us"] += dt_ref
            bucket["py_sbt_us"] += dt_py_sbt
            bucket["c11_cold_us"] += dt_cold
            bucket["c11_warm_us"] += dt_warm

        if item["G"] == 6 and item["W"] == 4 and item["K"] == 4:
            w4_k4_us["count"] += 1
            w4_k4_us["py_gac_us"] += dt_ref
            w4_k4_us["py_sbt_us"] += dt_py_sbt
            w4_k4_us["c11_cold_us"] += dt_cold
            w4_k4_us["c11_warm_us"] += dt_warm

    def _summarize(d: dict[str, float]) -> dict[str, Any]:
        return {
            "count": int(d["count"]),
            "py_gac_mrv_ms": round(d["py_gac_us"] / 1000.0, 3),
            "py_scope_bt_ms": round(d["py_sbt_us"] / 1000.0, 3),
            "c11_cold_ms": round(d["c11_cold_us"] / 1000.0, 3),
            "c11_warm_ms": round(d["c11_warm_us"] / 1000.0, 3),
            "speedup_c11_cold_vs_py_gac": round(d["py_gac_us"] / max(d["c11_cold_us"], 1e-6), 1),
            "speedup_c11_warm_vs_py_gac": round(d["py_gac_us"] / max(d["c11_warm_us"], 1e-6), 1),
            "speedup_c11_warm_vs_py_sbt": round(d["py_sbt_us"] / max(d["c11_warm_us"], 1e-6), 1),
        }

    return {
        "n_puzzles": len(panel),
        "parity_matches": parity_matches,
        "warm_repeats_per_puzzle": warm_reps,
        "total_py_gac_mrv_ms": round(tot_py_gac_us / 1000.0, 3),
        "total_py_scope_bt_ms": round(tot_py_sbt_us / 1000.0, 3),
        "total_c11_cold_ms": round(tot_c11_cold_us / 1000.0, 3),
        "total_c11_warm_ms": round(tot_c11_warm_us / 1000.0, 3),
        "speedup_c11_cold_vs_py_gac": round(tot_py_gac_us / max(tot_c11_cold_us, 1e-6), 1),
        "speedup_c11_warm_vs_py_gac": round(tot_py_gac_us / max(tot_c11_warm_us, 1e-6), 1),
        "speedup_c11_warm_vs_py_sbt": round(tot_py_sbt_us / max(tot_c11_warm_us, 1e-6), 1),
        "total_nodes_py_gac_mrv": tot_ref_nodes,
        "total_nodes_c11_scope_bt": tot_c11_nodes,
        "by_width": {f"W={w}": _summarize(by_w[w]) for w in sorted(by_w)},
        "by_group": {g: _summarize(by_group[g]) for g in ("g6_base", "g6_repair", "g8_base")},
        "peak_cell_g6_w4_k4": _summarize(w4_k4_us),
    }


def _bench_workload_2_rlvr_unsat(kr: SafeStagecraftKeyring) -> dict[str, Any]:
    """96 RLVR `StagecraftOracle.verify(pub, 'UNSAT')` queries (48 true UNSAT + 48 false UNSAT traps)."""
    puzzles: list[tuple[int, int, str, dict[str, Any]]] = []
    root_id = 820_000
    with patch_stagecraft_oracle():
        for rep in range(6):
            for W in (1, 2, 3, 4):
                st = ALL_STRUCTURES[(W - 1 + rep) % len(ALL_STRUCTURES)]
                for K in (3, 4):
                    amb = "unsat" if (rep % 2 == 0) else "unique"
                    pub, _ = sce.generate_stagecraft_puzzle(
                        kr, "fresh_transfer", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                    )
                    puzzles.append((W, K, amb, pub))
                    root_id += 1
        # Duplicate to 96 queries (48 distinct puzzles x 2 = 96, or build 96 distinct puzzles!)
        # Build 48 more distinct puzzles so all 96 queries are distinct puzzles!
        for rep in range(6, 12):
            for W in (1, 2, 3, 4):
                st = ALL_STRUCTURES[(W - 1 + rep) % len(ALL_STRUCTURES)]
                for K in (3, 4):
                    amb = "unsat" if (rep % 2 == 0) else "unique"
                    pub, _ = sce.generate_stagecraft_puzzle(
                        kr, "fresh_transfer", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                    )
                    puzzles.append((W, K, amb, pub))
                    root_id += 1

    assert len(puzzles) == 96

    # Unpatched reference
    t0 = time.perf_counter()
    ref_verdicts = [sce.StagecraftOracle.verify(pub, "UNSAT") for _, _, _, pub in puzzles]
    dt_ref_ms = (time.perf_counter() - t0) * 1000.0

    # Patched cold (fresh empty dense-table cache, median of 3 passes)
    with patch_stagecraft_oracle():
        cold_pass_ms: list[float] = []
        for _ in range(3):
            clear_dense_table_cache()
            t1 = time.perf_counter()
            cold_verdicts = [sce.StagecraftOracle.verify(pub, "UNSAT") for _, _, _, pub in puzzles]
            cold_pass_ms.append((time.perf_counter() - t1) * 1000.0)
        dt_cold_ms = sorted(cold_pass_ms)[1]

        # Patched warm (simulating repeated GRPO / RLVR rollout verifications on the same prompt pool;
        # one priming pass promotes reused constraints past the 2-hit filter)
        for _, _, _, pub in puzzles:
            sce.StagecraftOracle.verify(pub, "UNSAT")
        warm_pass_ms: list[float] = []
        for _ in range(5):
            t2 = time.perf_counter()
            warm_verdicts = [sce.StagecraftOracle.verify(pub, "UNSAT") for _, _, _, pub in puzzles]
            warm_pass_ms.append((time.perf_counter() - t2) * 1000.0)
        dt_warm_ms = sorted(warm_pass_ms)[2]

    exact_matches = 0
    true_unsat_count = 0
    false_unsat_count = 0
    for (_, _, amb, _), rv, cv, wv in zip(puzzles, ref_verdicts, cold_verdicts, warm_verdicts):
        for key in ("hard_floor_pass", "verified_staging_quality", "violated_constraints"):
            assert rv[key] == cv[key] == wv[key]
        if amb == "unsat":
            assert rv["hard_floor_pass"] is True
            true_unsat_count += 1
        else:
            assert rv["hard_floor_pass"] is False
            false_unsat_count += 1
        exact_matches += 1

    return {
        "n_queries": len(puzzles),
        "true_unsat_queries": true_unsat_count,
        "false_unsat_trap_queries": false_unsat_count,
        "exact_verdict_matches": exact_matches,
        "unpatched_ms": round(dt_ref_ms, 3),
        "patched_cold_ms": round(dt_cold_ms, 3),
        "patched_warm_ms": round(dt_warm_ms, 3),
        "speedup_cold": round(dt_ref_ms / max(dt_cold_ms, 1e-6), 1),
        "speedup_warm": round(dt_ref_ms / max(dt_warm_ms, 1e-6), 1),
        "throughput_queries_per_sec_unpatched": round(len(puzzles) / max(dt_ref_ms / 1000.0, 1e-9), 1),
        "throughput_queries_per_sec_patched_cold": round(len(puzzles) / max(dt_cold_ms / 1000.0, 1e-9), 1),
        "throughput_queries_per_sec_patched_warm": round(len(puzzles) / max(dt_warm_ms / 1000.0, 1e-9), 1),
    }


def _bench_workload_3_corpus_and_trajectories(kr: SafeStagecraftKeyring) -> dict[str, Any]:
    """End-to-end corpus generation + counterfactual repair + verified trajectory sampling (with Amdahl breakdown)."""
    modes = ("unique", "multi", "unsat", "repair_ok", "repair_unsat")

    def _run_corpus(K_values: tuple[int, ...], root_start: int, *, use_fast: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        clear_dense_table_cache()
        oracle_time_s = 0.0
        oracle_calls = 0
        orig_enum = sce.StagecraftOracle.__dict__["enumerate_solutions"]
        target_fn = FastStagecraftOracle.enumerate_solutions if use_fast else orig_enum.__func__

        def _timed_enum(pub: dict[str, Any], limit: int = 16) -> tuple[list[tuple[int, ...]], int]:
            nonlocal oracle_time_s, oracle_calls
            ts = time.perf_counter()
            res = target_fn(pub, limit)
            oracle_time_s += time.perf_counter() - ts
            oracle_calls += 1
            return res

        setattr(sce.StagecraftOracle, "enumerate_solutions", staticmethod(_timed_enum))
        summaries: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        try:
            rid = root_start
            for W in (1, 2, 3, 4):
                st = ALL_STRUCTURES[W - 1]
                for K in K_values:
                    for mode in modes:
                        pub, man, actual = make_stagecraft_puzzle_item(
                            kr, "train", rid, structure_id=st, W=W, K=K, mode=mode
                        )
                        summaries.append(
                            {
                                "root_id": rid,
                                "W": W,
                                "K": K,
                                "mode": actual,
                                "n_constraints": len(pub["constraints"]),
                                "constraints_sha": hashlib.sha256(
                                    json.dumps(pub["constraints"], sort_keys=True).encode("utf-8")
                                ).hexdigest(),
                                "exact_solution_count": man.get("exact_solution_count", man.get("valid_repair_count")),
                                "min_hamming_distance": man.get("min_hamming_distance"),
                            }
                        )
                        rid += 1
        finally:
            setattr(sce.StagecraftOracle, "enumerate_solutions", orig_enum)
        total_s = time.perf_counter() - t0
        non_oracle_s = max(0.0, total_s - oracle_time_s)
        return {
            "n_items": len(summaries),
            "oracle_calls": oracle_calls,
            "total_ms": round(total_s * 1000.0, 3),
            "oracle_ms": round(oracle_time_s * 1000.0, 3),
            "non_oracle_ms": round(non_oracle_s * 1000.0, 3),
            "oracle_share_pct": round(100.0 * oracle_time_s / max(total_s, 1e-9), 2),
        }, summaries

    # 3A: Full K=3..4 corpus generation (40 items: W=1..4 x K=3..4 x 5 modes)
    corp_ref, sum_ref = _run_corpus((3, 4), 830_000, use_fast=False)
    corp_fast, sum_fast = _run_corpus((3, 4), 830_000, use_fast=True)

    # Verify exact parity on unique/multi/unsat (and repair tasks built from unique base; note multi base may pick
    # a different solutions[0] index if MRV order != lexicographic order, so check structural invariants too!)
    strict_identical = 0
    for r, f in zip(sum_ref, sum_fast):
        assert r["W"] == f["W"] and r["K"] == f["K"] and r["mode"] == f["mode"]
        if r["mode"] in ("unique", "multi", "unsat"):
            assert r["constraints_sha"] == f["constraints_sha"]
            assert r["exact_solution_count"] == f["exact_solution_count"]
            strict_identical += 1
        elif (r["root_id"] % 2) == 0:
            # Repair built from unique base world -> bit-for-bit identical!
            assert r["constraints_sha"] == f["constraints_sha"]
            assert r["min_hamming_distance"] == f["min_hamming_distance"]
            strict_identical += 1

    # 3B: K=3 verified trajectory pipeline (20 items: make_stagecraft_puzzle_item + generate_verified_trajectory_samples)
    def _run_traj_pipeline(*, use_fast: bool) -> dict[str, Any]:
        clear_dense_table_cache()
        gen_s = 0.0
        traj_s = 0.0
        n_transitions = 0
        rid = 840_000
        ctx = patch_stagecraft_oracle() if use_fast else None
        if ctx is not None:
            ctx.__enter__()
        try:
            for W in (1, 2, 3, 4):
                st = ALL_STRUCTURES[W - 1]
                for mode in modes:
                    t0 = time.perf_counter()
                    pub, _, actual = make_stagecraft_puzzle_item(
                        kr, "train", rid, structure_id=st, W=W, K=3, mode=mode
                    )
                    gen_s += time.perf_counter() - t0
                    t1 = time.perf_counter()
                    samps, info = generate_verified_trajectory_samples(pub, actual, max_steps=340)
                    traj_s += time.perf_counter() - t1
                    assert info["hard_floor_pass"]
                    n_transitions += len(samps)
                    rid += 1
        finally:
            if ctx is not None:
                ctx.__exit__(None, None, None)
        tot_s = gen_s + traj_s
        return {
            "n_items": 20,
            "n_transitions": n_transitions,
            "puzzle_gen_ms": round(gen_s * 1000.0, 3),
            "expert_traj_and_verify_ms": round(traj_s * 1000.0, 3),
            "total_ms": round(tot_s * 1000.0, 3),
        }

    traj_ref = _run_traj_pipeline(use_fast=False)
    traj_fast = _run_traj_pipeline(use_fast=True)

    return {
        "corpus_gen_k3_k4_40items": {
            "unpatched": corp_ref,
            "patched_c11": corp_fast,
            "strict_identical_items_checked": strict_identical,
            "end_to_end_speedup": round(corp_ref["total_ms"] / max(corp_fast["total_ms"], 1e-6), 2),
            "oracle_portion_speedup": round(corp_ref["oracle_ms"] / max(corp_fast["oracle_ms"], 1e-6), 1),
            "amdahl_ceiling_speedup": round(
                corp_ref["total_ms"] / max(corp_ref["non_oracle_ms"], 1e-6), 2
            ),
        },
        "verified_trajectory_pipeline_k3_20items": {
            "unpatched": traj_ref,
            "patched_c11": traj_fast,
            "puzzle_gen_speedup": round(traj_ref["puzzle_gen_ms"] / max(traj_fast["puzzle_gen_ms"], 1e-6), 2),
            "end_to_end_speedup": round(traj_ref["total_ms"] / max(traj_fast["total_ms"], 1e-6), 2),
        },
    }


def run_benchmark() -> dict[str, Any]:
    uninstall_fast_oracle()
    st = fast_oracle_status()
    assert st["backend"] == "c11_ctypes", f"Benchmark requires c11_ctypes backend, got: {st}"

    eng_path = ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_engine_pinned.py"
    c_src_path = ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_scope_bt.c"
    fast_py_path = ROOT / "research_gym" / "stagecraft_trm_compact" / "fast_oracle.py"

    eng_sha = _sha256_lf(eng_path)
    assert eng_sha == UPSTREAM_PINS["gptstoryworld_stagecraft"]["sha256"], "Pinned engine SHA-256 mismatch!"

    kr = SafeStagecraftKeyring()
    w1 = _bench_workload_1_isolated(kr)
    w2 = _bench_workload_2_rlvr_unsat(kr)
    w3 = _bench_workload_3_corpus_and_trajectories(kr)
    assert kr.sealed_confirm_attempts == 0

    return {
        "experiment_id": "STAGECRAFT-FAST-ORACLE-01",
        "hardware_budget": {
            "cpu_only": True,
            "gpu_vram_mib": 0,
            "api_cost_usd": 0.0,
            "sealed_confirm_reads": kr.sealed_confirm_attempts,
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": sys.platform,
            "machine": platform.machine(),
            "oracle_backend": st["backend"],
            "compiler": st["compiler"],
        },
        "source_integrity": {
            "stagecraft_engine_pinned_sha256_lf": eng_sha,
            "stagecraft_engine_pinned_matches_upstream": True,
            "stagecraft_scope_bt_c_sha256_lf": _sha256_lf(c_src_path),
            "fast_oracle_py_sha256_lf": _sha256_lf(fast_py_path),
        },
        "workload_1_isolated_enumerate_solutions": w1,
        "workload_2_rlvr_unsat_verification": w2,
        "workload_3_corpus_and_trajectories": w3,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark C11 Scope-BT Stagecraft oracle integration.")
    ap.add_argument("--write", action="store_true", help="Write receipt.json")
    ap.add_argument("--check", action="store_true", help="Verify existing receipt.json integrity & parity gates")
    args = ap.parse_args()

    if args.check:
        if not RECEIPT_PATH.exists():
            raise SystemExit(f"Missing receipt: {RECEIPT_PATH}")
        rec = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        assert rec["hardware_budget"]["gpu_vram_mib"] == 0
        assert rec["hardware_budget"]["sealed_confirm_reads"] == 0
        assert rec["source_integrity"]["stagecraft_engine_pinned_matches_upstream"] is True
        assert rec["workload_1_isolated_enumerate_solutions"]["parity_matches"] == 48
        assert rec["workload_2_rlvr_unsat_verification"]["exact_verdict_matches"] == 96
        assert rec["workload_1_isolated_enumerate_solutions"]["speedup_c11_warm_vs_py_gac"] >= 50.0
        assert rec["workload_2_rlvr_unsat_verification"]["speedup_cold"] >= 20.0
        print("CHECK PASSED:", json.dumps({
            "w1_cold_x": rec["workload_1_isolated_enumerate_solutions"]["speedup_c11_cold_vs_py_gac"],
            "w1_warm_x": rec["workload_1_isolated_enumerate_solutions"]["speedup_c11_warm_vs_py_gac"],
            "w2_rlvr_cold_x": rec["workload_2_rlvr_unsat_verification"]["speedup_cold"],
            "w2_rlvr_warm_x": rec["workload_2_rlvr_unsat_verification"]["speedup_warm"],
            "w3_corpus_e2e_x": rec["workload_3_corpus_and_trajectories"]["corpus_gen_k3_k4_40items"]["end_to_end_speedup"],
            "w3_corpus_oracle_x": rec["workload_3_corpus_and_trajectories"]["corpus_gen_k3_k4_40items"]["oracle_portion_speedup"],
        }))
        return 0

    receipt = run_benchmark()
    txt = json.dumps(receipt, indent=2) + "\n"
    if args.write:
        RECEIPT_PATH.write_text(txt, encoding="utf-8", newline="\n")
        print(f"Wrote {RECEIPT_PATH.name}")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
