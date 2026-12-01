"""TRMP-LDT-FALLBACK-GYM-02 Closeout & Selective-Deliberation Contract Test Suite."""
from __future__ import annotations

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from datagoblin_export import export_dataset, replay_verify_exported_dataset
from evalmath_protocol import evalmath_preflight
from families import build_root_suite, clauses_to_dimacs, dimacs_to_clauses, generate_circuit_equiv
from gdk_recipe import DEPLOYMENT_REFERENCE_POLICY, handle_mcp_request, run_gdk_episode
from ldt_env import LDTFallbackEpisode
from run_campaign import EvalMathPreflightBlockedError, enforce_evalmath_preflight_gate
from selective_controller import (
    SelectiveDeliberationController,
    calibrate_gym02_policies,
    collect_selective_dev_counterfactuals,
    fit_selective_controller,
    is_eligible_for_deliberation,
    run_matched_random_intervention,
)
from solver_backends import ProofProducingExactBackend


class TestGym02Closeout(unittest.TestCase):
    def test_evalmath_hard_gate_blocks_confirmation_on_failure(self) -> None:
        failed_pf = evalmath_preflight(
            {
                "schema_version": 1,
                "experiment_id": "test_block",
                "independent_unit": "generator_root",
                "alpha": "0.05",
                "scientific_min_effect": "0.05",
                "target_effect": "0.05",
                "measurement_resolution": "0.005",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "planned_comparisons": 5,
                "confirm_units_planned": 16,
                "pilot_from_development_only": True,
                "heldout_sealed": True,
                "units_independent": True,
                "pilot": [{"unit_id": f"r{i}", "paired_effect": "0.01", "sham_effects": ["0.08"]} for i in range(60)],
            }
        )
        self.assertEqual(failed_pf["decision"], "REDESIGN_OR_PILOT_ONLY")
        with self.assertRaises(EvalMathPreflightBlockedError):
            enforce_evalmath_preflight_gate(failed_pf)

    def test_reclassified_gym01_confirm_roots_blocked_for_fresh_confirm(self) -> None:
        for r in (0, 7, 15):
            with self.assertRaises(ValueError):
                build_root_suite("confirm", [r], include_unseen=True)
        # Accessible explicitly as exposed_gym01_diagnostic
        diag = build_root_suite("exposed_gym01_diagnostic", [0], include_unseen=False)
        self.assertGreater(len(diag), 0)
        # Test disjointness with synthetic data only; never generate confirmation formulas.
        v2 = build_root_suite("synthetic_custody_test", [0], include_unseen=False)
        with self.assertRaises(ValueError):
            build_root_suite("confirm_v2", [0], include_unseen=False)
        with self.assertRaises(ValueError):
            build_root_suite("confirm_v2", [1], include_unseen=False)
        with self.assertRaises(ValueError):
            generate_circuit_equiv(9_010_100, 8, 10, inject_fault=False)
        with self.assertRaises(ValueError):
            run_gdk_episode(family="circuit_equiv", seed=9_010_100)
        self.assertTrue({x.formula_sha256 for x in diag}.isdisjoint({x.formula_sha256 for x in v2}))

    def test_dimacs_roundtrip_and_cas_replay_fails_closed_on_tamper(self) -> None:
        n, cl = generate_circuit_equiv(6_000_701, 8, 10, inject_fault=False)
        text = clauses_to_dimacs(n, cl)
        n2, cl2 = dimacs_to_clauses(text)
        self.assertEqual(n, n2)
        self.assertEqual(cl, cl2)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            manifest = export_dataset(out, train_roots=(0,), eval_roots=(0,), max_per_root=12)
            self.assertTrue(manifest["post_serialization_replay"]["passed"])
            self.assertGreater(manifest["post_serialization_replay"]["sat_witnesses_replayed"], 0)
            self.assertGreater(manifest["post_serialization_replay"]["drat_proofs_replayed"], 0)
            self.assertFalse(manifest["supervision_semantics"]["is_optimal_action_label"])

            # Verify excerpts are strictly separate from authoritative proof artifacts
            train_rows = [json.loads(l) for l in (out / "verifier_backed_training_candidates.jsonl").read_text().splitlines() if l]
            for r in train_rows:
                self.assertIn("cnf_artifact", r)
                self.assertIn("proof_artifact", r)
                self.assertTrue(r["display_excerpt"]["is_excerpt_only"])
                self.assertFalse(r["action_supervision"]["is_optimal_action_label"])

            # Tamper with a serialized CAS DRAT proof -> independent replay MUST fail closed!
            drat_row = next(r for r in train_rows if r["outcome"]["epistemic_label"] == "verified_unsat_drat_proof")
            drat_file = out / drat_row["proof_artifact"]["relpath"]
            drat_file.write_bytes(gzip.compress(b"0\n"))
            with self.assertRaises(RuntimeError):
                replay_verify_exported_dataset(out)

    def test_selective_controller_defaults_static_on_fast_regimes_and_permits_no_intervention(self) -> None:
        dev = build_root_suite("dev_v2", [0, 1], include_unseen=False)
        cal = build_root_suite("dev_v2", [2], include_unseen=False)
        with ProofProducingExactBackend("cadical195", verify_proofs=True) as pb:
            data = collect_selective_dev_counterfactuals(dev, pb)
            ctrl = fit_selective_controller(data)
            tuned = calibrate_gym02_policies(cal, pb, ctrl)

            # Fast structural circuit_equiv MUST NOT be eligible for learned deliberation
            circ = next(x for x in cal if x.family == "circuit_equiv")
            with LDTFallbackEpisode.from_instance(circ, pb) as ep_c:
                self.assertFalse(is_eligible_for_deliberation(ep_c.observe()))
                rec_c, info_c = ctrl.run_episode(ep_c, tuned)
                self.assertEqual(info_c["intervention"], "none_static_dispatch")
                self.assertIn(rec_c["status"], ("SAT", "UNSAT"))

            # Round-trip serialization & explicit no-intervention mode
            ctrl.no_intervention_mode = True
            ctrl2 = SelectiveDeliberationController.from_dict(ctrl.to_dict())
            self.assertEqual(ctrl.manifest_sha256(), ctrl2.manifest_sha256())
            elig = next(x for x in cal if x.family == "random_3sat" and x.n >= 96)
            with LDTFallbackEpisode.from_instance(elig, pb) as ep_e:
                _r, info_e = ctrl2.run_episode(ep_e, tuned)
                self.assertEqual(info_e["intervention"], "none_static_dispatch")

            # Matched random intervention executes cleanly
            with LDTFallbackEpisode.from_instance(elig, pb) as ep_mr:
                rec_mr, _ = run_matched_random_intervention(ep_mr, tuned, p_abort=0.2, p_extend=0.2)
                self.assertIn(rec_mr["status"], ("SAT", "UNSAT"))

    def test_gdk_recipe_defaults_tuned_static_and_flags_experimental_policy(self) -> None:
        self.assertEqual(DEPLOYMENT_REFERENCE_POLICY, "tuned_static")
        ep_def = run_gdk_episode(family="circuit_equiv", seed=6_000_801)
        self.assertEqual(ep_def["policy"], "tuned_static")
        self.assertEqual(ep_def["policy_status"], "deployment_reference")

        ep_exp = run_gdk_episode(family="circuit_equiv", seed=6_000_802, policy="selective_deliberation")
        self.assertEqual(ep_exp["policy_status"], "experimental_only")

        tools = handle_mcp_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        names = {t["name"] for t in tools["result"]["tools"]}
        self.assertIn("trmp_fallback_replay_verify", names)


if __name__ == "__main__":
    unittest.main()
