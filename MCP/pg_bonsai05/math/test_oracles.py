import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from MCP.pg_bonsai05.math.oracles import (
    fano_lower_bound_bits,
    minimal_hitting_sets,
    pairwise_projection_separable,
    revoke_source,
    select_correlated_obligations,
    workflow_exec,
)


class TestOracles(unittest.TestCase):
    def test_hypergraph_and_pairwise_counterexample(self):
        # 3-way conflict where all pairs are consistent
        edges = [frozenset({"a", "b", "c"})]
        self.assertTrue(pairwise_projection_separable(edges))
        hs = minimal_hitting_sets(edges)
        self.assertEqual(set(hs), {frozenset({"a"}), frozenset({"b"}), frozenset({"c"})})

    def test_revocation_soundness(self):
        ledger = [
            {"source": "s1", "rev": 1, "val": "old"},
            {"source": "s1", "rev": 2, "val": "new"},
            {"source": "s2", "rev": 1, "val": "other"},
        ]
        after = revoke_source(ledger, "s1", 1)
        self.assertEqual(len(after), 2)
        self.assertTrue(all(not (c["source"] == "s1" and c["rev"] <= 1) for c in after))

    def test_noncommuting_workflow(self):
        self.assertEqual(workflow_exec(["auth", "write"]), (True, "OK"))
        self.assertEqual(workflow_exec(["write", "auth"]), (False, "E_UNAUTH"))

    def test_correlated_obligations(self):
        # o1 and o2 fail identically on scenarios 0,1,2; o3 catches scenario 3
        scenarios = [
            frozenset({"o1", "o2"}),
            frozenset({"o1", "o2"}),
            frozenset({"o1", "o2"}),
            frozenset({"o3"}),
        ]
        picked = select_correlated_obligations(scenarios, {"o1": 1.0, "o2": 1.0, "o3": 1.0}, budget=2.0)
        self.assertEqual(picked, ["o1", "o3"])

    def test_fano_bound(self):
        self.assertGreater(fano_lower_bound_bits(4.0, 1.0, 8), 0.5)
        self.assertEqual(fano_lower_bound_bits(2.0, 4.0, 8), 0.0)


if __name__ == "__main__":
    unittest.main()
