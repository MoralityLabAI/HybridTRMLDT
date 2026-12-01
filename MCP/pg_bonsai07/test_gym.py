import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai07.gym import (
    ACTIONS,
    FINDING_TYPES,
    PgBonsai07Env,
    exact_pg07_oracle_action,
    load_dg_research_taste_priors,
    make_research_world,
    rollout_pg07,
)


class TestPg07Gym(unittest.TestCase):
    def test_disjoint_splits_and_all_five_outcomes(self):
        tr = {make_research_world("train", i)["group_id"] for i in range(60)}
        te = {make_research_world("test_locked", i)["group_id"] for i in range(40)}
        cf = {make_research_world("confirm_sealed", i)["group_id"] for i in range(40)}
        self.assertTrue(tr.isdisjoint(te))
        self.assertTrue(tr.isdisjoint(cf))
        self.assertTrue(te.isdisjoint(cf))

        seen_terms = set()
        for i in range(40):
            w = make_research_world("test_locked", i)
            res = rollout_pg07(w, exact_pg07_oracle_action)
            self.assertTrue(res["accepted"], f"oracle failed on {w}: {res}")
            self.assertFalse(res["false_auth"])
            seen_terms.add(res["terminal_finding"])
        self.assertEqual(seen_terms, set(FINDING_TYPES))

    def test_transient_clue_aliasing_and_false_auth_block(self):
        w0 = make_research_world("dev", 0)
        w0["domain"] = 0
        w1 = dict(w0)
        w1["domain"] = 1
        e0, e1 = PgBonsai07Env(w0), PgBonsai07Env(w1)
        e0.step(ACTIONS.index("read_source"))
        e1.step(ACTIONS.index("read_source"))
        o0, _, _ = e0.step(ACTIONS.index("internal_recur"))
        o1, _, _ = e1.step(ACTIONS.index("internal_recur"))
        self.assertEqual(o0, o1)  # identical obs_vector after internal_recur

        bad = PgBonsai07Env(w0)
        bad.step(ACTIONS.index("publish_finding"))
        self.assertTrue(bad.s.false_auth)
        self.assertFalse(bad.s.accepted)

    def test_priors_offline_safe(self):
        pr = load_dg_research_taste_priors()
        self.assertGreater(pr["train_roots"], 0)


if __name__ == "__main__":
    unittest.main()
