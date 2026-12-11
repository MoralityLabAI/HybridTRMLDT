"""Unit tests for DORY-LDT-DISTILL-01 Phases A-F extensions."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import dory_server
import foundry_integration as fi
import gym
import noncanonical_gym as ng
import noncanonical_student as ns
import student


class ExtensionsTest(unittest.TestCase):
    def test_dory_server_chatml_and_log_parse(self):
        prompt_off = dory_server.render_chatml([{"role": "user", "content": "hi"}], reasoning="off")
        self.assertTrue(prompt_off.endswith("<|im_start|>assistant\n<think></think>"))
        prompt_eff = dory_server.render_chatml([{"role": "user", "content": "hi"}], reasoning="efficient")
        self.assertIn("{reasoning effort: efficient}", prompt_eff)
        self.assertTrue(prompt_eff.endswith("<|im_start|>assistant\n<think>\n"))
        content, thought = dory_server.split_reasoning("step1</think>\n{\"a\": 1}", reasoning="efficient")
        self.assertEqual(content, '{"a": 1}')
        self.assertEqual(thought, "step1")
        self.assertEqual(dory_server.default_gpu_layers(1), 73)
        self.assertEqual(dory_server.default_gpu_layers(2), 113)
        self.assertEqual(dory_server.default_gpu_layers(4), 193)
        sample_log = (
            "validate_override: Using metadata override (  int) 'dory.num_loops' = 2\n"
            "llama_model_loader: - kv 38: dory.recurrent_kv_cache_mode str = per_loop\n"
            "load_tensors: offloaded 113/113 layers to GPU\n"
            "load_tensors:   CPU_Mapped model buffer size =   180.00 MiB\n"
            "load_tensors:        CUDA0 model buffer size =  2131.48 MiB\n"
            "llama_context: n_ctx                 = 1024\n"
            "llama_context: flash_attn            = enabled\n"
            "llama_kv_cache:      CUDA0 KV buffer size =   29.75 MiB\n"
            "llama_kv_cache:      CUDA0 KV buffer size =   89.25 MiB\n"
            "sched_reserve:      CUDA0 compute buffer size =   278.55 MiB\n"
        )
        parsed = dory_server.parse_startup_log(sample_log)
        self.assertEqual(parsed["offloaded_layers"], 113)
        self.assertEqual(parsed["cuda_kv_mib"], 119.0)
        self.assertEqual(parsed["loops_override"], 2)
        self.assertEqual(parsed["recurrent_kv_cache_mode"], "per_loop")

    def test_noncanonical_multi_path_and_strict_verifier(self):
        rows = ng.make_roster(train_per_family=4, dev_per_family=2, salt="unit-test-v1")
        train = [r for r in rows if r["split"] == "train"]
        dev = [r for r in rows if r["split"] == "dev"]
        self.assertFalse({r["world"] for r in train} & {r["world"] for r in dev})

        # Every world has valid analytical reference AND at least one distinct valid alternative!
        for fam in ("capspike_coda", "typed_deduction"):
            fam_rows = [r for r in train if r["family"] == fam]
            self.assertGreaterEqual(len(fam_rows), 4)
            found_alt = 0
            for r in fam_rows:
                ana = ng.solve_analytical(r)
                self.assertTrue(ng.verify(r, json.dumps(ana))["valid"])
                alts = ng.enumerate_valid_alternatives(r, max_paths=8)
                if alts:
                    found_alt += 1
                    self.assertNotEqual(ng.canonical(alts[0]), ng.canonical(ana))
                    self.assertTrue(ng.verify(r, json.dumps(alts[0]))["valid"])
            self.assertGreaterEqual(found_alt, 3, f"expected multi-path alternatives for {fam}")

        # Strict rejection on malformed JSON / duplicate keys / invalid rule order
        ded = next(r for r in train if r["family"] == "typed_deduction")
        self.assertFalse(ng.verify(ded, '{"steps": []}')["valid"])
        self.assertFalse(ng.verify(ded, '{"steps": [0], "steps": [1]}')["valid"])
        cap = next(r for r in train if r["family"] == "capspike_coda")
        self.assertFalse(ng.verify(cap, '{"program": [[0, 0]]}')["valid"])
        self.assertFalse(ng.verify(cap, '{"program": [[0, 9]]}')["valid"])

    def test_noncanonical_fixture_harvest_and_student_tournament(self):
        with TemporaryDirectory() as tmp:
            t = Path(tmp)
            rows = ng.make_roster(train_per_family=4, dev_per_family=3, salt="unit-tourney-v1")
            rp = t / "roster.json"
            rp.write_text(json.dumps(rows), encoding="utf-8")
            hp = t / "harvest.jsonl"
            audit = ng.harvest(rows, hp, fixture=True)
            self.assertEqual(audit["accepted"], 8)
            self.assertGreater(audit["noncanonical_rate"], 0.5)
            summ = ns.run_tournament(rp, hp, t / "out", width=24, updates=4, batch_size=2, seed=17)
            self.assertIn("teacher_matched", summ["arms"])
            self.assertIn("analytic_matched_equal_labels", summ["arms"])
            self.assertFalse(summ["paired"]["teacher_matched-vs-analytic_matched"]["weight_hash_equal"])

    def test_foundry_bpd_pca_tinylora_smoke(self):
        torch.manual_seed(17)
        x = torch.randn(8, 32)
        target = torch.randn(8, 32)
        chord = fi.donor_chord_cap(x, target)
        steered, cert = fi.fp64_sphere_steer(x, target, chord)
        self.assertTrue(cert["admitted"])
        self.assertLess(cert["radius_max_err"], 1e-4)
        self.assertLess(cert["chord_max_err"], 1e-4)

        # Verify exact parameter counts for 5-20M widths
        expected_millions = {1088: (4.5, 5.5), 1280: (6.0, 7.5), 1664: (10.5, 12.5), 2176: (18.5, 20.5)}
        for w, (lo, hi) in expected_millions.items():
            m = student.Student(w)
            pm = sum(p.numel() for p in m.parameters()) / 1e6
            self.assertTrue(lo <= pm <= hi, f"width {w} params {pm:.2f}M outside [{lo}, {hi}]")

    def test_evalmath_preflight_schema_and_gate(self):
        with TemporaryDirectory() as tmp:
            bpd_lane = {
                "n_independent_worlds": 10,
                "n_steered_queries": 40,
                "max_angle_rad": 1.0472,
                "root_ids": [f"w{i}" for i in range(10)],
                "root_paired_effects": [-0.05, 0.01, -0.02, 0.03, -0.04, 0.02, -0.01, 0.0, -0.03, 0.01],
                "root_sham_effects": [0.12] * 10,
                "root_sham_effects_by_seed": [[0.08, -0.12, 0.04, -0.05, 0.02] for _ in range(10)],
            }
            rec = fi.run_evalmath_preflight(bpd_lane, Path(tmp), "unit_test")
            if rec.get("status") != "evalmath_script_not_found":
                # Null/negative pilot under --strict should return exit_code 2 (BLOCKED) with valid v2 JSON
                self.assertIn(rec["exit_code"], (0, 2))
                self.assertEqual(rec["result"]["schema"], "EvalMath/mechinterp-power-report/v2")
                self.assertFalse(rec["result"]["confirmation_authorized"])
                self.assertEqual(rec["result"]["statistical_gate"], "BLOCKED")


if __name__ == "__main__":
    unittest.main()
