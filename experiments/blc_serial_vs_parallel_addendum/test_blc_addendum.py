"""Unit tests for BLC-ADDENDUM Layer-Balanced Serial BLC Allocation Objective."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

torch.set_num_threads(4)

from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    allocate_layer_balanced_blc,
    compact_faithful_trm,
    compute_blc_specialist_profile,
    compute_serial_capacity_imbalance,
    make_foundry_5m_stagecraft_spec,
    measure_serial_layer_plasticity,
    select_blc_compaction_policy,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    SafeStagecraftKeyring,
    build_eval_suite,
    build_transition_panel,
)


class TestBLCAddendum(unittest.TestCase):
    def test_01_discrete_concave_global_optimality_vs_brute_force(self) -> None:
        """Verify allocate_layer_balanced_blc matches brute-force global optimum on skewed serial layers."""
        scores = [
            [0.95, 0.88, 0.72, 0.65, 0.51, 0.42, 0.30, 0.25],  # Layer 0 (heavy specialists)
            [0.40, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04, 0.02],  # Layer 1 (lower raw BLC mass)
        ]
        all_v = [v for row in scores for v in row]
        mean_v = sum(all_v) / len(all_v)
        norm_scores = [[v / mean_v for v in row] for row in scores]
        sorted_ns = [sorted(row, reverse=True) for row in norm_scores]

        for total_keep in (8, 12):
            for beta in (0.0, 0.5, 1.0, 2.0):
                kept, diag = allocate_layer_balanced_blc(
                    scores, total_keep=total_keep, beta=beta, min_per_layer=2
                )
                self.assertEqual(sum(len(k) for k in kept), total_keep)
                # Brute-force over all feasible (c0, c1) with c0 + c1 == total_keep, 2 <= c_l <= 8
                best_obj = -1e18
                best_c = None
                for c0 in range(2, min(8, total_keep - 2) + 1):
                    c1 = total_keep - c0
                    if c1 < 2 or c1 > 8:
                        continue
                    blc_sum = sum(sorted_ns[0][:c0]) + sum(sorted_ns[1][:c1])
                    imb = compute_serial_capacity_imbalance([c0, c1])["am_gm_log_imbalance"]
                    obj = blc_sum - beta * total_keep * imb
                    if obj > best_obj + 1e-12:
                        best_obj = obj
                        best_c = [c0, c1]
                self.assertEqual(diag["counts_per_layer"], best_c, f"Suboptimal at total={total_keep}, beta={beta}")

        # Verify monotonicity: higher beta strictly reduces or preserves layer imbalance
        _, d0 = allocate_layer_balanced_blc(scores, total_keep=8, beta=0.0, min_per_layer=2)
        _, d1 = allocate_layer_balanced_blc(scores, total_keep=8, beta=1.5, min_per_layer=2)
        _, dinf = allocate_layer_balanced_blc(scores, total_keep=8, beta=float("inf"), min_per_layer=4, floor_frac=0.5)
        self.assertGreaterEqual(d0["am_gm_log_imbalance"], d1["am_gm_log_imbalance"])
        self.assertEqual(dinf["counts_per_layer"], [4, 4])
        self.assertEqual(dinf["am_gm_log_imbalance"], 0.0)

    def test_02_exact_parameter_budget_parity_and_plasticity_probe(self) -> None:
        torch.manual_seed(17)
        kr = SafeStagecraftKeyring()
        cases = build_eval_suite(
            kr, cohort="dev_unit", root_start=940_000, structures=("venetian_clockwork",),
            widths=(1, 2), modes=("unique", "unsat"), n_per_cell=1, K=3
        )
        panel = build_transition_panel(cases, max_samples_per_case=6, seed=17)
        teacher = CompactFaithfulTRM(make_foundry_5m_stagecraft_spec())
        prof = compute_blc_specialist_profile(teacher, panel, batch_size=8, max_samples=16)

        for ratio, expected_params in ((2.0, 2_580_481), (4.0, 1_290_465)):
            m_unres, meta_u = compact_faithful_trm(teacher, prof, target_ratio=ratio, method="blc_specialist")
            m_floor, meta_f = compact_faithful_trm(teacher, prof, target_ratio=ratio, method="blc_per_layer_floor")
            m_bar, meta_b = compact_faithful_trm(
                teacher, prof, target_ratio=ratio, method="blc_log_barrier", balance_beta=1.0, floor_frac=0.35
            )
            m_mag, meta_m = compact_faithful_trm(teacher, prof, target_ratio=ratio, method="magnitude_uniform")

            for m, meta in ((m_unres, meta_u), (m_floor, meta_f), (m_bar, meta_b), (m_mag, meta_m)):
                self.assertEqual(m.count_trainable_parameters(), expected_params)
                self.assertEqual(meta["compact_params"], expected_params)

            # Equal floor must match magnitude_uniform layer counts (up to +/-1 odd-remainder tie-break)!
            self.assertEqual(sorted(m_floor.spec.n_heads_per_layer), sorted(m_mag.spec.n_heads_per_layer))
            self.assertEqual(sorted(m_floor.spec.ffn_dims_per_layer), sorted(m_mag.spec.ffn_dims_per_layer))

        plast = measure_serial_layer_plasticity(m_floor, panel, batch_size=8)
        self.assertEqual(plast["n_layers"], 2)
        self.assertGreater(plast["grad_norm_per_layer"][0], 0.0)
        self.assertGreater(plast["grad_norm_per_layer"][1], 0.0)
        self.assertGreater(plast["activation_eff_rank_per_layer"][1], 1.0)

    def test_03_topology_conditioned_compaction_policy(self) -> None:
        p_ser_cal = select_blc_compaction_policy(
            topology="serial_recursive_stack", calibration_steps=100, n_serial_layers=2
        )
        self.assertEqual(p_ser_cal.recommended_method, "blc_per_layer_floor")
        self.assertEqual(p_ser_cal.floor_frac, 0.5)
        self.assertFalse(p_ser_cal.universal_blc_rule)

        p_ser_a0 = select_blc_compaction_policy(
            topology="serial_recursive_stack", calibration_steps=0, n_serial_layers=2
        )
        self.assertEqual(p_ser_a0.recommended_method, "blc_specialist")
        self.assertEqual(p_ser_a0.beta, 0.0)
        self.assertFalse(p_ser_a0.universal_blc_rule)

        p_par = select_blc_compaction_policy(
            topology="parallel_expert_bank",
            calibration_steps=100,
            n_serial_layers=2,
            exact_symbolic_oracle_available=True,
        )
        self.assertEqual(p_par.recommended_method, "blc_specialist")
        self.assertIsNone(p_par.floor_frac)
        self.assertTrue(p_par.inside_expert_serial_floor)
        self.assertTrue(p_par.exact_symbolic_oracle_preferred)
        self.assertFalse(p_par.universal_blc_rule)

        with self.assertRaises(ValueError):
            select_blc_compaction_policy(topology="unknown_topology")


if __name__ == "__main__":
    unittest.main()
