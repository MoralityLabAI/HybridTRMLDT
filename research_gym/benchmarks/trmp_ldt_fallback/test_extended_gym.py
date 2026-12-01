"""Comprehensive Contract, Custody, DRAT, EvalMath, GDK/MCP, DataGoblin & Adapter Test Suite."""
from __future__ import annotations

import itertools
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from bpd_trmp_adapter import make_matched_interventions, run_matched_intervention_audit
from controller import VOIController, extract_state_vector, fit_voi_controller, collect_dev_counterfactuals
from datagoblin_export import export_dataset
from evalmath_protocol import evalmath_preflight, holm_bonferroni, paired_root_analysis
from families import (
    FAMILIES,
    assert_seed_custody,
    build_root_suite,
    canonical_formula_hash,
    generate_circuit_equiv,
    generate_exact_cover,
    generate_graph_coloring,
    pack_csr,
)
from gdk_recipe import handle_mcp_request, run_gdk_episode, run_gdk_smoke
from ldt_env import LDTFallbackEpisode
from solver_backends import (
    HardLimitedSubprocessBackend,
    KSearchCandidate,
    ProofProducingExactBackend,
    Z3NativeExactBackend,
    verify_cnf_sat,
    verify_drat_proof,
)


class TestExtendedGym(unittest.TestCase):
    def test_seed_custody_and_arg03n_sealed(self) -> None:
        for bad in (610000, 610032, 610063, 12345, 5110000):
            with self.assertRaises(ValueError):
                assert_seed_custody(bad, "test")
        with self.assertRaises(ValueError):
            assert_seed_custody(6_000_100, "ARG-03-N_probe")
        assert_seed_custody(6_000_100, "dev_root_000")

    def test_canonical_hashing_and_split_disjointness(self) -> None:
        h1 = canonical_formula_hash(3, [[2, -1, 3], [-3, 1, -2]])
        h2 = canonical_formula_hash(3, [[-2, 1, -3], [-1, 2, 3]])
        self.assertEqual(h1, h2)
        dev = build_root_suite("dev", [0], include_unseen=False)
        cal = build_root_suite("calibration", [0], include_unseen=False)
        conf = build_root_suite("synthetic_custody_test", [0], include_unseen=True)
        with self.assertRaises(ValueError):
            build_root_suite("confirm_v2", [0], include_unseen=True)
        with self.assertRaises(ValueError):
            build_root_suite("confirm_v2", [1], include_unseen=True)
        with self.assertRaises(ValueError):
            build_root_suite("confirm", [0], include_unseen=True)
        self.assertEqual({x.family for x in conf}, set(FAMILIES))
        self.assertTrue({x.formula_sha256 for x in dev}.isdisjoint({x.formula_sha256 for x in cal}))
        self.assertTrue({x.formula_sha256 for x in dev}.isdisjoint({x.formula_sha256 for x in conf}))
        self.assertTrue({x.formula_sha256 for x in cal}.isdisjoint({x.formula_sha256 for x in conf}))

    def test_ksearch_invariants_across_structured_families(self) -> None:
        samples = [
            generate_circuit_equiv(6_000_201, 8, 10, inject_fault=True),
            generate_exact_cover(6_000_202, 14, 28, feasible=True),
            generate_graph_coloring(6_000_203, 16, 3, colorable=True),
        ]
        for n, cl in samples:
            off, lits = pack_csr(cl)
            cand = KSearchCandidate(n, off, lits, 42, 0.35)
            try:
                for _ in range(4):
                    cand.advance(32)
                    self.assertTrue(cand.check_invariant())
            finally:
                cand.close()

    def test_drat_proof_verification_and_tamper_rejection(self) -> None:
        # Unsatisfiable 3-variable complete 3-CNF + structured circuit equivalence UNSAT
        unsat_3 = [tuple(int(x) for x in row) for row in (np.array(list(itertools.product((-1, 1), repeat=3)), np.int32) * np.arange(1, 4, dtype=np.int32))]
        sat_3 = unsat_3[:-1]
        n_circ, cl_circ = generate_circuit_equiv(6_000_301, 8, 12, inject_fault=False)

        for solver_name in ("cadical195", "glucose42"):
            with ProofProducingExactBackend(solver_name, verify_proofs=True, retain_proof_lines=True) as pb:
                r_u = pb.solve(3, unsat_3)
                self.assertEqual(r_u.status, "UNSAT")
                self.assertEqual(r_u.evidence, "verified_unsat_drat_proof")
                self.assertTrue(r_u.proof_export_eligible)
                self.assertIsNotNone(r_u.drat_proof_lines)

                r_c = pb.solve(n_circ, cl_circ)
                self.assertEqual(r_c.status, "UNSAT")
                self.assertEqual(r_c.evidence, "verified_unsat_drat_proof")

                # Tamper checks: truncated proof & bogus empty clause on SAT
                ok_trunc, _ = verify_drat_proof(n_circ, cl_circ, r_c.drat_proof_lines[:-1])
                self.assertFalse(ok_trunc)
                ok_bogus, _ = verify_drat_proof(3, sat_3, ["0"])
                self.assertFalse(ok_bogus)

    def test_ldt_membrane_epistemic_separation_and_budget_enforcement(self) -> None:
        unsat_3 = [tuple(int(x) for x in row) for row in (np.array(list(itertools.product((-1, 1), repeat=3)), np.int32) * np.arange(1, 4, dtype=np.int32))]
        with Z3NativeExactBackend("qffd_reset") as zb:
            with LDTFallbackEpisode(3, unsat_3, 6_000_401, zb, max_flips=5, max_candidates=1) as ep:
                ep.step({"action": "start", "noise": 0.35})
                with self.assertRaises(ValueError):
                    ep.step({"action": "start", "noise": 0.35})
                with self.assertRaises(ValueError):
                    ep.step({"action": "advance", "candidate": 0, "flips": 6})
                ep.step({"action": "advance", "candidate": 0, "flips": 5})
                # Failed local search is NEVER UNSAT
                self.assertEqual(ep.status, "UNKNOWN")
                self.assertFalse(ep.done)
                ep.step({"action": "fallback", "phase": "none"})
                rec = ep.receipt()
                self.assertEqual(rec["status"], "UNSAT")
                self.assertEqual(rec["evidence"], "trusted_solver_verdict")
                self.assertTrue(rec["trusted_unsat_verdict"])
                self.assertFalse(rec["proof_export_eligible"])
                # Membrane must NOT accept trusted_solver_verdict as hard env_sound_dead
                self.assertFalse(rec["membrane_events"][-1]["membrane_accepted_hard_env_sound"])
                with self.assertRaises(RuntimeError):
                    ep.step({"action": "abstain"})

    def test_hard_subprocess_timeout_returns_explicit_unknown(self) -> None:
        n, cl = generate_exact_cover(6_000_501, 18, 40, feasible=False)
        tight = HardLimitedSubprocessBackend("pysat:cadical195", timeout_s=0.0005, max_rss_mb=512)
        with LDTFallbackEpisode(n, cl, 6_000_501, tight) as ep:
            ep.step({"action": "fallback", "phase": "none"})
            rec = ep.receipt()
        self.assertEqual(rec["status"], "UNKNOWN")
        self.assertEqual(rec["evidence"], "hard_timeout")
        self.assertTrue(rec["timed_out"])
        self.assertFalse(rec["proof_export_eligible"])

    def test_voi_controller_fit_roundtrip_and_no_oracle_leakage(self) -> None:
        dev = build_root_suite("dev", [0, 1], include_unseen=False)[:10]
        with ProofProducingExactBackend("cadical195", verify_proofs=True) as pb:
            data = collect_dev_counterfactuals(dev, pb)
            ctrl = fit_voi_controller(data)
            d = ctrl.to_dict()
            ctrl2 = VOIController.from_dict(d)
            self.assertEqual(ctrl.manifest_sha256(), ctrl2.manifest_sha256())
            with LDTFallbackEpisode.from_instance(dev[0], pb) as ep:
                obs = ep.observe()
                self.assertNotIn("truth", obs)
                self.assertNotIn("assignment", obs)
                x = extract_state_vector(obs, 64)
                self.assertEqual(len(x), len(ctrl2.x_mean))
                rec = ctrl2.run_episode(ep)
                self.assertIn(rec["status"], ("SAT", "UNSAT", "UNKNOWN"))

    def test_evalmath_preflight_and_holm(self) -> None:
        # Underpowered / too few pilot worlds -> REDESIGN_OR_PILOT_ONLY
        spec_small = {
            "schema_version": 1,
            "experiment_id": "test_small",
            "independent_unit": "generator_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": "0.10",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 5,
            "confirm_units_planned": 16,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": [{"unit_id": f"r{i}", "paired_effect": "0.10", "sham_effects": ["0.01"]} for i in range(6)],
        }
        r_small = evalmath_preflight(spec_small)
        self.assertEqual(r_small["decision"], "REDESIGN_OR_PILOT_ONLY")
        self.assertIn("sham_quantile_uncalibrated", r_small["reasons"])
        self.assertIn("too_few_pilot_worlds", r_small["reasons"])

        # Calibrated 60-root strong signal -> READY_FOR_CONFIRMATION
        spec_ok = dict(spec_small)
        spec_ok["pilot"] = [
            {"unit_id": f"r{i}", "paired_effect": f"{0.18 + (i % 3) * 0.01:.3f}", "sham_effects": ["0.005"]}
            for i in range(60)
        ]
        spec_ok["target_effect"] = "0.18"
        r_ok = evalmath_preflight(spec_ok)
        self.assertEqual(r_ok["decision"], "READY_FOR_CONFIRMATION")
        self.assertEqual(r_ok["order_statistic_rank"], 60)

        hb = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
        self.assertAlmostEqual(hb["a"], 0.03)
        self.assertAlmostEqual(hb["b"], 0.08)

        pa = paired_root_analysis({"r0": 10.0, "r1": 12.0, "r2": 11.0}, {"r0": 8.0, "r1": 9.5, "r2": 8.8})
        self.assertEqual(pa["root_wins"], 3)
        self.assertGreater(pa["aggregate_rel_saving"], 0.15)

    def test_gdk_mcp_stdio_end_to_end(self) -> None:
        # In-process handler check + live subprocess stdio JSON-RPC pipe check
        init_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["protocolVersion"], "2025-06-18")
        tools_resp = handle_mcp_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tools_resp["result"]["tools"]}
        self.assertIn("trmp_fallback_smoke", names)
        self.assertIn("trmp_fallback_episode", names)

        # Subprocess stdio JSON-RPC pipe test
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "trmp_fallback_episode", "arguments": {"family": "circuit_equiv", "seed": 6000101, "policy": "direct_exact"}}},
            # Forbidden reserved seed must return isError=True
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "trmp_fallback_episode", "arguments": {"family": "circuit_equiv", "seed": 610010, "policy": "direct_exact"}}},
        ]
        stdin_payload = "".join(json.dumps(r) + "\n" for r in reqs)
        proc = subprocess.run(
            [sys.executable, str(HERE / "gdk_recipe.py"), "serve-mcp"],
            input=stdin_payload,
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
        lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines()]
        self.assertEqual(len(lines), 3)
        self.assertFalse(lines[1]["result"]["isError"])
        ep_out = json.loads(lines[1]["result"]["content"][0]["text"])
        self.assertIn(ep_out["receipt"]["status"], ("SAT", "UNSAT"))
        self.assertTrue(lines[2]["result"]["isError"])

    def test_datagoblin_export_strict_certificate_separation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            manifest = export_dataset(out, train_roots=(0,), eval_roots=(0,), max_per_root=10)
            self.assertEqual(manifest["custody"]["trusted_unsat_in_training_candidates"], 0)
            self.assertEqual(manifest["custody"]["unknown_in_training_candidates"], 0)
            self.assertEqual(manifest["custody"]["cross_split_formula_overlap"], 0)
            train_rows = [json.loads(l) for l in (out / "verifier_backed_training_candidates.jsonl").read_text().splitlines() if l]
            route_rows = [json.loads(l) for l in (out / "routing_eval_records.jsonl").read_text().splitlines() if l]
            self.assertGreater(len(train_rows), 0)
            self.assertTrue(all(r["outcome"]["eligible_for_proof_training"] for r in train_rows))
            # Routing eval must include separately labeled trusted UNSAT and UNKNOWN
            route_labels = {r["outcome"]["epistemic_label"] for r in route_rows}
            self.assertTrue(any(lb.startswith("unknown_outcome:") for lb in route_labels))
            self.assertIn("trusted_unsat_verdict_no_proof", route_labels)

    def test_bpd_trmp_adapter_matched_intervention_controls(self) -> None:
        ivs = make_matched_interventions(32, epsilon=0.35)
        self.assertAlmostEqual(ivs["active_bpd_direction"].l2_norm, ivs["matched_norm_orthogonal_sham"].l2_norm, places=9)
        self.assertAlmostEqual(ivs["active_bpd_direction"].l2_norm, ivs["matched_norm_sign_flipped"].l2_norm, places=9)
        insts = build_root_suite("dev", [0], include_unseen=False)[:6]
        with ProofProducingExactBackend("cadical195", verify_proofs=True) as pb:
            audit = run_matched_intervention_audit(insts, pb, epsilon=0.35)
        self.assertTrue(audit["evidence_boundaries"]["trmp_recurrent_adapter_executed"])
        self.assertFalse(audit["evidence_boundaries"]["native_bpd_trainer_checkpoint_executed"])
        self.assertTrue(audit["evidence_boundaries"]["verdict_consistency_across_all_interventions"])
        self.assertEqual(set(audit["arms"].keys()), set(ivs.keys()))


if __name__ == "__main__":
    unittest.main()
