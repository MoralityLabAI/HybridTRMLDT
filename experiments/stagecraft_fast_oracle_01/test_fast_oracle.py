"""Exhaustive parity, safety, and integration tests for the C11 Scope-BT Stagecraft oracle."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_gym.stagecraft_trm_compact import (
    UPSTREAM_PINS,
    FastStagecraftOracle,
    clear_dense_table_cache,
    dense_table_cache_stats,
    fast_oracle_status,
    install_fast_oracle,
    is_fast_oracle_installed,
    patch_stagecraft_oracle,
    uninstall_fast_oracle,
)
from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce
from research_gym.stagecraft_trm_compact.fast_oracle import enumerate_solutions_python_scope_bt
from research_gym.stagecraft_trm_compact.trajectory_env import (
    ALL_STRUCTURES,
    SafeStagecraftKeyring,
    build_eval_suite,
    evaluate_symbolic_oracle_on_cases,
    generate_verified_trajectory_samples,
    make_stagecraft_puzzle_item,
)


def _mk_constraint(cid: str, scope: list[int], allowed: list[list[int]]) -> dict:
    return {
        "constraint_id": cid,
        "kind": "unit_test",
        "scope": scope,
        "arity": len(scope),
        "allowed_tuples": allowed,
        "theatrical_rule": f"synthetic rule {cid}",
    }


def _assert_solution_parity(
    tc: unittest.TestCase,
    pub: dict,
    limit: int,
    ref_sols: list[tuple[int, ...]],
    cand_sols: list[tuple[int, ...]],
    label: str,
) -> None:
    if len(ref_sols) < limit:
        tc.assertEqual(set(cand_sols), set(ref_sols), f"{label}: exhaustive set mismatch")
        tc.assertEqual(len(cand_sols), len(ref_sols), f"{label}: duplicate or missing solution")
    else:
        tc.assertEqual(len(cand_sols), limit, f"{label}: truncated count mismatch")
        tc.assertEqual(len(set(cand_sols)), limit, f"{label}: duplicate solutions returned")
        for sol in cand_sols:
            ver = sce.StagecraftOracle.verify(pub, sol)
            tc.assertTrue(ver["hard_floor_pass"], f"{label}: invalid solution {sol}: {ver}")


class TestStagecraftFastOracle(unittest.TestCase):
    def tearDown(self) -> None:
        uninstall_fast_oracle()

    def test_01_pinned_engine_unmodified_c11_active_and_sealed_firewall(self) -> None:
        eng_path = ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_engine_pinned.py"
        got_sha = hashlib.sha256(eng_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(got_sha, UPSTREAM_PINS["gptstoryworld_stagecraft"]["sha256"])

        st = fast_oracle_status()
        self.assertEqual(st["backend"], "c11_ctypes", f"C11 shared library did not load: {st}")
        self.assertTrue(st["c11_active"])
        self.assertIsNone(st["error"])
        self.assertFalse(is_fast_oracle_installed())

        kr = SafeStagecraftKeyring()
        with self.assertRaises(PermissionError):
            kr.derive_root_key("sealed_confirm", 0)
        self.assertEqual(kr.sealed_confirm_attempts, 1)

    def test_02_exhaustive_enumerate_solutions_parity_grid(self) -> None:
        kr = SafeStagecraftKeyring()
        cases: list[tuple[str, dict]] = []

        # G=6 across all 4 topologies, W=1..4, K=3..4, unique/multi/unsat
        root_id = 710_000
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for K in (3, 4):
                for amb in ("unique", "multi", "unsat"):
                    with patch_stagecraft_oracle():
                        pub, _ = sce.generate_stagecraft_puzzle(
                            kr, "train", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                        )
                    cases.append((f"G6_W{W}_K{K}_{amb}_{st}", pub))
                    root_id += 1

        # G=8, K=3 across W=2..4
        for W in (2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for amb in ("unique", "multi", "unsat"):
                with patch_stagecraft_oracle():
                    pub, _ = sce.generate_stagecraft_puzzle(
                        kr, "fresh_transfer", root_id, structure_id=st, G=8, T=2, K=3, W=W, target_ambiguity=amb
                    )
                cases.append((f"G8_W{W}_K3_{amb}_{st}", pub))
                root_id += 1

        for label, pub in cases:
            before_json = json.dumps(pub, sort_keys=True)
            for limit in (1, 4, 16, 64):
                ref_sols, _ = sce.StagecraftOracle.enumerate_solutions(pub, limit=limit)
                py_sols, py_nodes = enumerate_solutions_python_scope_bt(pub, limit=limit)
                cold_sols, cold_nodes = FastStagecraftOracle.enumerate_solutions(pub, limit=limit, use_cache=False)
                warm_sols, warm_nodes = FastStagecraftOracle.enumerate_solutions(pub, limit=limit, use_cache=True)
                warm2_sols, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=limit, use_cache=True)

                _assert_solution_parity(self, pub, limit, ref_sols, py_sols, f"{label}/py/lim{limit}")
                _assert_solution_parity(self, pub, limit, ref_sols, cold_sols, f"{label}/c11_cold/lim{limit}")
                _assert_solution_parity(self, pub, limit, ref_sols, warm_sols, f"{label}/c11_warm/lim{limit}")
                self.assertEqual(cold_sols, warm_sols)
                self.assertEqual(warm_sols, warm2_sols)
                self.assertEqual(cold_nodes, warm_nodes)
                self.assertGreaterEqual(py_nodes, 1)
                self.assertGreaterEqual(cold_nodes, 1)
            self.assertEqual(json.dumps(pub, sort_keys=True), before_json, f"{label}: public_puzzle mutated!")

    def test_03_counterfactual_repair_and_edge_cases(self) -> None:
        kr = SafeStagecraftKeyring()
        root_id = 720_000
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for K in (3, 4):
                for mode in ("repair_ok", "repair_unsat"):
                    with patch_stagecraft_oracle():
                        pub, man, _ = make_stagecraft_puzzle_item(
                            kr, "fresh_transfer", root_id, structure_id=st, W=W, K=K, mode=mode
                        )
                    root_id += 1
                    ref_sols, _ = sce.StagecraftOracle.enumerate_solutions(pub, limit=16)
                    c11_sols, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
                    py_sols, _ = enumerate_solutions_python_scope_bt(pub, limit=16)
                    _assert_solution_parity(self, pub, 16, ref_sols, c11_sols, f"rep_W{W}_K{K}_{mode}_c11")
                    _assert_solution_parity(self, pub, 16, ref_sols, py_sols, f"rep_W{W}_K{K}_{mode}_py")
                    self.assertEqual(len(c11_sols) > 0, bool(man["repair_possible"]))

        # Edge cases: locked == forbidden, all forbidden, out-of-range lock, empty constraints,
        # empty allowed_tuples, arity=0, G=0, repeated gate in scope, limit<=0, K>SC_MAX_K fallback
        edge_puzzles: list[tuple[str, dict, int]] = [
            (
                "locked_also_forbidden",
                {"G": 3, "K": 3, "constraints": [], "locked_gates": {"1": 2}, "forbidden_candidates": {"1": [2]}},
                16,
            ),
            (
                "all_forbidden",
                {"G": 3, "K": 3, "constraints": [], "locked_gates": {}, "forbidden_candidates": {"0": [0, 1, 2]}},
                16,
            ),
            (
                "out_of_range_lock_with_constraint",
                {
                    "G": 2,
                    "K": 3,
                    "constraints": [_mk_constraint("c0", [0, 1], [[0, 1], [1, 2]])],
                    "locked_gates": {"0": 9},
                    "forbidden_candidates": {},
                },
                16,
            ),
            (
                "out_of_range_forbidden_ignored",
                {
                    "G": 2,
                    "K": 3,
                    "constraints": [_mk_constraint("c0", [0, 1], [[0, 1], [2, 2]])],
                    "locked_gates": {},
                    "forbidden_candidates": {"0": [-1, 99, 0]},
                },
                16,
            ),
            (
                "empty_constraints_truncated",
                {"G": 3, "K": 3, "constraints": [], "locked_gates": {"0": 1}, "forbidden_candidates": {}},
                5,
            ),
            (
                "empty_allowed_tuples",
                {"G": 2, "K": 3, "constraints": [_mk_constraint("c0", [0, 1], [])]},
                16,
            ),
            (
                "repeated_gate_in_scope",
                {
                    "G": 2,
                    "K": 3,
                    "constraints": [_mk_constraint("c0", [0, 0], [[1, 1], [0, 2]])],
                },
                16,
            ),
            (
                "unary_constraint_folding",
                {
                    "G": 3,
                    "K": 4,
                    "constraints": [
                        _mk_constraint("c0", [1], [[2], [3]]),
                        _mk_constraint("c1", [1, 2], [[2, 0], [1, 1], [3, 3]]),
                    ],
                },
                16,
            ),
            (
                "k_exceeds_c11_cap_fallback",
                {
                    "G": 2,
                    "K": 9,
                    "constraints": [_mk_constraint("c0", [0, 1], [[0, 8], [7, 7], [8, 0]])],
                },
                16,
            ),
            (
                "limit_zero",
                {"G": 2, "K": 3, "constraints": []},
                0,
            ),
        ]

        for name, pub, lim in edge_puzzles:
            ref_sols, _ = sce.StagecraftOracle.enumerate_solutions(pub, limit=lim)
            c11_sols, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=lim)
            py_sols, _ = enumerate_solutions_python_scope_bt(pub, limit=lim)
            if lim <= 0:
                self.assertEqual(c11_sols, [], name)
                self.assertEqual(py_sols, [], name)
            elif len(ref_sols) < lim:
                self.assertEqual(set(c11_sols), set(ref_sols), f"{name} c11")
                self.assertEqual(set(py_sols), set(ref_sols), f"{name} py")
            else:
                self.assertEqual(len(c11_sols), lim, f"{name} c11 len")
                self.assertEqual(len(py_sols), lim, f"{name} py len")

        # G=0 and arity=0 edge cases (C11 + Python fallback consistency)
        for pub0, expected in [
            ({"G": 0, "K": 3, "constraints": []}, [()]),
            ({"G": 0, "K": 3, "constraints": [{"scope": [], "allowed_tuples": [[]]}]}, [()]),
            ({"G": 0, "K": 3, "constraints": [{"scope": [], "allowed_tuples": []}]}, []),
        ]:
            c_sols, _ = FastStagecraftOracle.enumerate_solutions(pub0, limit=4)
            p_sols, _ = enumerate_solutions_python_scope_bt(pub0, limit=4)
            self.assertEqual(c_sols, expected)
            self.assertEqual(p_sols, expected)

    def test_04_mutation_proof_dense_table_cache(self) -> None:
        clear_dense_table_cache()
        pub = {
            "G": 3,
            "K": 3,
            "constraints": [
                _mk_constraint("c0", [0, 1], [[0, 1], [1, 2]]),
                _mk_constraint("c1", [1, 2], [[1, 0], [2, 1]]),
            ],
        }
        # 1st call: 1-shot cold fast path (records in 2-hit admission filter)
        s1, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
        self.assertEqual(s1, [(0, 1, 0), (1, 2, 1)])
        st1 = dense_table_cache_stats()
        self.assertEqual(st1["misses"], 2)
        self.assertEqual(st1["entries"], 0)

        # 2nd call: promotes reused constraints into bounded warm cache
        s2, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
        self.assertEqual(s2, s1)
        st2 = dense_table_cache_stats()
        self.assertEqual(st2["entries"], 2)

        # 3rd call: warm cache hit
        s2b, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
        self.assertEqual(s2b, s1)
        st2b = dense_table_cache_stats()
        self.assertEqual(st2b["hits"], 2)

        # In-place append (same list id, new length — mirrors generate_counterfactual_repair_task)
        pub["constraints"][0]["allowed_tuples"].append([2, 1])
        s3, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
        ref3, _ = sce.StagecraftOracle.enumerate_solutions(pub, limit=16)
        self.assertEqual(set(s3), set(ref3))
        self.assertIn((2, 1, 0), s3)

        # In-place inner element mutation (same list id AND same length!)
        pub["constraints"][1]["allowed_tuples"][0][1] = 2
        s4, _ = FastStagecraftOracle.enumerate_solutions(pub, limit=16)
        ref4, _ = sce.StagecraftOracle.enumerate_solutions(pub, limit=16)
        self.assertEqual(set(s4), set(ref4))
        self.assertIn((0, 1, 2), s4)
        self.assertNotIn((0, 1, 0), s4)

    def test_05_bit_for_bit_corpus_and_repair_generation_parity(self) -> None:
        kr = SafeStagecraftKeyring()
        root_id = 730_000
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            # Test K=3 across all W=1..4 and K=4 across W=1..3 (keeps unit test < 5s)
            k_list = (3, 4) if W <= 3 else (3,)
            for K in k_list:
                for amb in ("unique", "multi", "unsat"):
                    pub_ref, man_ref = sce.generate_stagecraft_puzzle(
                        kr, "train", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                    )
                    with patch_stagecraft_oracle():
                        pub_fast, man_fast = sce.generate_stagecraft_puzzle(
                            kr, "train", root_id, structure_id=st, G=6, T=2, K=K, W=W, target_ambiguity=amb
                        )
                    self.assertEqual(pub_fast["constraints"], pub_ref["constraints"])
                    self.assertEqual(pub_fast["measured_primal_treewidth"], pub_ref["measured_primal_treewidth"])
                    self.assertEqual(man_fast["exact_solution_count"], man_ref["exact_solution_count"])
                    self.assertEqual(man_fast["is_satisfiable"], man_ref["is_satisfiable"])
                    self.assertEqual(man_fast["best_verified_quality"], man_ref["best_verified_quality"])
                    self.assertEqual(man_fast["gac_surviving_candidates"], man_ref["gac_surviving_candidates"])
                    self.assertEqual(
                        {tuple(s) for s in man_fast["solutions"]},
                        {tuple(s) for s in man_ref["solutions"]},
                    )
                    if amb in ("unique", "unsat"):
                        self.assertEqual(man_fast["solutions"], man_ref["solutions"])

                    # Test counterfactual repair generation parity given the exact same base world
                    if amb == "unique":
                        rk = kr.derive_root_key("train", root_id + 50_000_000)
                        for expect_rep in (True, False):
                            rpub_ref, rman_ref = sce.generate_counterfactual_repair_task(
                                pub_ref, man_ref, rk, expect_repairable=expect_rep
                            )
                            with patch_stagecraft_oracle():
                                rpub_fast, rman_fast = sce.generate_counterfactual_repair_task(
                                    pub_ref, man_ref, rk, expect_repairable=expect_rep
                                )
                            self.assertEqual(rpub_fast["constraints"], rpub_ref["constraints"])
                            self.assertEqual(rpub_fast["forbidden_candidates"], rpub_ref["forbidden_candidates"])
                            self.assertEqual(rman_fast["repair_possible"], rman_ref["repair_possible"])
                            self.assertEqual(rman_fast["valid_repair_count"], rman_ref["valid_repair_count"])
                            self.assertEqual(rman_fast["min_hamming_distance"], rman_ref["min_hamming_distance"])
                            self.assertEqual(
                                {tuple(s) for s in rman_fast["optimal_repairs"]},
                                {tuple(s) for s in rman_ref["optimal_repairs"]},
                            )
                    root_id += 1

    def test_06_rlvr_verify_patching_and_trajectory_env_integration(self) -> None:
        kr = SafeStagecraftKeyring()

        # Reentrant context manager & exception safety
        self.assertFalse(is_fast_oracle_installed())
        with patch_stagecraft_oracle() as st1:
            self.assertTrue(st1["installed"])
            self.assertTrue(is_fast_oracle_installed())
            with patch_stagecraft_oracle():
                self.assertTrue(is_fast_oracle_installed())
            self.assertTrue(is_fast_oracle_installed())
        self.assertFalse(is_fast_oracle_installed())

        try:
            with patch_stagecraft_oracle():
                self.assertTrue(is_fast_oracle_installed())
                raise ValueError("intentional")
        except ValueError:
            pass
        self.assertFalse(is_fast_oracle_installed())

        install_fast_oracle()
        self.assertTrue(is_fast_oracle_installed())
        uninstall_fast_oracle()
        self.assertFalse(is_fast_oracle_installed())

        # Verify parity on valid, invalid, true-UNSAT, and false-UNSAT proposals
        with patch_stagecraft_oracle():
            pub_sat, man_sat = sce.generate_stagecraft_puzzle(kr, "train", 740_001, G=6, K=4, W=3, target_ambiguity="unique")
            pub_unsat, _ = sce.generate_stagecraft_puzzle(kr, "train", 740_002, G=6, K=4, W=3, target_ambiguity="unsat")

        good_sol = man_sat["solutions"][0]
        bad_sol = list(good_sol)
        bad_sol[0] = (bad_sol[0] + 1) % 4

        for pub, prop in [
            (pub_sat, good_sol),
            (pub_sat, bad_sol),
            (pub_sat, [0, 1]),
            (pub_sat, "UNSAT"),
            (pub_unsat, "UNSAT"),
            (pub_unsat, [0, 0, 0, 0, 0, 0]),
        ]:
            ref_v = sce.StagecraftOracle.verify(pub, prop)
            fast_direct_v = FastStagecraftOracle.verify(pub, prop)
            with patch_stagecraft_oracle():
                patched_v = sce.StagecraftOracle.verify(pub, prop)
            for key in (
                "proposal_type",
                "hard_floor_pass",
                "legality_ok",
                "reachability_ok",
                "global_consistency_ok",
                "verified_staging_quality",
                "violated_constraints",
            ):
                self.assertEqual(fast_direct_v[key], ref_v[key], f"direct verify mismatch on {key}")
                self.assertEqual(patched_v[key], ref_v[key], f"patched verify mismatch on {key}")

        # Full trajectory_env integration across W=1..4 x all 5 modes
        with patch_stagecraft_oracle():
            cases = build_eval_suite(
                kr,
                cohort="fast_oracle_unit",
                root_start=745_000,
                structures=ALL_STRUCTURES[:2],
                widths=(1, 2, 3, 4),
                modes=("unique", "multi", "unsat", "repair_ok", "repair_unsat"),
                n_per_cell=1,
                K=3,
            )
            res = evaluate_symbolic_oracle_on_cases(cases)
            self.assertEqual(res["full_trajectory_correctness"], 1.0)
            samps, info = generate_verified_trajectory_samples(cases[-1].public_puzzle, cases[-1].mode, max_steps=340)
            self.assertTrue(info["hard_floor_pass"])
            self.assertGreater(len(samps), 0)

    def test_07_thread_safety_concurrent_c11_oracle(self) -> None:
        kr = SafeStagecraftKeyring()
        puzzles: list[tuple[dict, set[tuple[int, ...]]]] = []
        root_id = 750_000
        with patch_stagecraft_oracle():
            for W in (1, 2, 3, 4):
                for K in (3, 4):
                    for amb in ("unique", "multi", "unsat"):
                        pub, man = sce.generate_stagecraft_puzzle(
                            kr, "train", root_id, G=6, T=2, K=K, W=W, target_ambiguity=amb
                        )
                        puzzles.append((pub, {tuple(s) for s in man["solutions"]}))
                        root_id += 1

        clear_dense_table_cache()

        def _worker(tid: int) -> int:
            checked = 0
            for rnd in range(4):
                use_cache = (rnd % 2) == 1
                for idx in range(len(puzzles)):
                    pub, expected = puzzles[(idx + tid * 3) % len(puzzles)]
                    sols, nodes = FastStagecraftOracle.enumerate_solutions(pub, limit=16, use_cache=use_cache)
                    if set(sols) != expected or nodes < 1:
                        raise AssertionError(f"Thread {tid} mismatch on idx={idx}: {sols} vs {expected}")
                    checked += 1
            return checked

        with ThreadPoolExecutor(max_workers=8) as pool:
            counts = list(pool.map(_worker, range(8)))
        self.assertEqual(sum(counts), 8 * 4 * len(puzzles))

    def test_08_artifacts_no_local_path_or_secret_leaks(self) -> None:
        exp_dir = ROOT / "experiments" / "stagecraft_fast_oracle_01"
        forbidden = [
            "C:\\" + "Users\\",
            "/Us" + "ers/",
            "/ho" + "me/",
            "hf" + "_",
            "ghp" + "_",
        ]
        for fname in ("REPORT.md", "receipt.json", "SHA256SUMS.txt"):
            fpath = exp_dir / fname
            if not fpath.exists():
                continue
            txt = fpath.read_text(encoding="utf-8")
            for bad in forbidden:
                self.assertNotIn(bad, txt, f"Leak marker found in {fname}")


if __name__ == "__main__":
    unittest.main()
