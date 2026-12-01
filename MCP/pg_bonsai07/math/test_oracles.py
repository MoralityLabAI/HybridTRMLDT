import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from MCP.pg_bonsai07.math.oracles import (
    causal_vs_spurious_probe_counterexample,
    counterfactual_patch_restoration_check,
    research_taste_delayed_value_enum,
    selective_repair_vs_full_reset_oracle,
    selfmodel_bellman_regret_bound,
)


class TestPg07Oracles(unittest.TestCase):
    def test_selective_repair_advantage(self):
        r = selective_repair_vs_full_reset_oracle(3)
        self.assertGreater(r["repair_savings"], 0.0)
        self.assertEqual(r["collateral_subgoals_lost_selective"], 0.0)
        self.assertEqual(r["collateral_subgoals_lost_reset"], 2.0)

    def test_selfmodel_bellman_regret(self):
        b = selfmodel_bellman_regret_bound(0.02, 16, 0.95)
        self.assertLess(b["finite_horizon_bound"], b["asymptotic_bound"])
        self.assertGreater(b["finite_horizon_bound"], 0.0)

    def test_research_taste_delayed_value(self):
        res = research_taste_delayed_value_enum()
        self.assertGreater(res["valid_theorem"]["optimal_return"], 0.5)
        self.assertGreater(res["flawed_theorem"]["optimal_return"], 0.5)
        self.assertEqual(res["flawed_theorem"]["optimal_seq"][0], 0)  # must check_derivation before publishing counterexample

    def test_counterfactual_restoration_exact(self):
        r = counterfactual_patch_restoration_check()
        self.assertAlmostEqual(r["restoration_l2_err"], 0.0, places=8)
        self.assertAlmostEqual(r["unaffected_err"], 0.0, places=8)

    def test_spurious_probe_dissociation(self):
        r = causal_vs_spurious_probe_counterexample()
        self.assertEqual(r["probe_corr_both"], 1.0)
        self.assertEqual(r["spurious_flip_rate"], 0.0)
        self.assertEqual(r["causal_flip_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
