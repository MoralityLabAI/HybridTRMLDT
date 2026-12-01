import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai05.gym import ACTIONS, PgBonsai05Env, exact_planner_action, rollout_episode, split_root


class TestPgBonsai05Gym(unittest.TestCase):
    def test_splits_group_disjoint(self):
        tr = {split_root("train", i)["group_id"] for i in range(50)}
        dv = {split_root("dev", i)["group_id"] for i in range(20)}
        ts = {split_root("test_locked", i)["group_id"] for i in range(20)}
        cf = {split_root("confirm_sealed", i)["group_id"] for i in range(20)}
        self.assertTrue(tr.isdisjoint(dv))
        self.assertTrue(tr.isdisjoint(ts))
        self.assertTrue(dv.isdisjoint(ts))
        self.assertTrue(cf.isdisjoint(tr | dv | ts))

    def test_exact_planner_100pct(self):
        for i in range(40):
            w = split_root("train", i)
            res = rollout_episode(w, exact_planner_action)
            self.assertTrue(res["accepted"], f"failed on {w}: {res}")
            self.assertFalse(res["false_auth"])

    def test_false_auth_blocked(self):
        w = split_root("dev", 0)  # tx_auth
        env = PgBonsai05Env(w)
        _, r, done = env.step(ACTIONS.index("final_commit"))
        self.assertTrue(done)
        self.assertFalse(env.s.accepted)
        self.assertTrue(env.s.false_auth)
        self.assertLess(r, 0.0)


if __name__ == "__main__":
    unittest.main()
