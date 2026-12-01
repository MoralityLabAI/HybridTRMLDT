import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from MCP.pg_bonsai06.math.oracles import (
    aliased_history_max_memoryless_acc,
    erasure_unrecoverable_by_recurrence,
    exact_small_world_bellman_enum,
    myopic_vs_delayed_value_oracle,
    numerical_vs_workflow_history_counterexample,
    quotient_regret_bound,
)


class TestPg06Oracles(unittest.TestCase):
    def test_aliased_memory_lower_bound(self):
        memless, pers = aliased_history_max_memoryless_acc()
        self.assertLessEqual(memless, 0.5)
        self.assertEqual(pers, 1.0)

    def test_myopic_loses_to_delayed(self):
        res = myopic_vs_delayed_value_oracle()
        self.assertGreater(res["delayed_return"], res["myopic_return"])

    def test_numerical_conceals_invalid_history(self):
        res = numerical_vs_workflow_history_counterexample()
        self.assertEqual(res["valid_total"], res["invalid_total"])
        self.assertTrue(res["valid_ok"])
        self.assertFalse(res["invalid_ok"])

    def test_erasure_not_recovered_by_recurrence(self):
        for k in (1, 4, 8, 32):
            res = erasure_unrecoverable_by_recurrence(k)
            self.assertEqual(res["mi_bits_erased"], 0.0)
            self.assertEqual(res["acc_erased"], 0.5)

    def test_bellman_enum_and_regret_bound(self):
        b = exact_small_world_bellman_enum(4)
        self.assertAlmostEqual(b["optimal_return"], 0.7, places=4)
        self.assertGreater(quotient_regret_bound(0.05, 0.05, 0.9), 0.0)


if __name__ == "__main__":
    unittest.main()
