import sys
import unittest
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai06.gym import ACTIONS, PgBonsai06Env, exact_oracle_action, make_world, rollout


class TestPg06Gym(unittest.TestCase):
    def test_splits_disjoint_and_all_levels(self):
        seen_levels = set()
        tr = {make_world("train", i)["group_id"] for i in range(64)}
        dv = {make_world("dev", i)["group_id"] for i in range(32)}
        ts = {make_world("test_locked", i)["group_id"] for i in range(32)}
        cf = {make_world("confirm_sealed", i)["group_id"] for i in range(32)}
        self.assertTrue(tr.isdisjoint(dv))
        self.assertTrue(tr.isdisjoint(ts))
        self.assertTrue(cf.isdisjoint(tr | dv | ts))
        for i in range(32):
            w = make_world("train", i)
            seen_levels.add(w["level"])
            res = rollout(w, exact_oracle_action)
            self.assertTrue(res["accepted"], f"oracle failed on {w}: {res}")
        self.assertEqual(seen_levels, set(range(1, 9)))

    def test_true_partial_observability_aliasing(self):
        # After tool_discover -> internal_recur, slot=0 and slot=1 have identical obs_vector
        # but different optimal continuation actions!
        w0 = make_world("dev", 0)
        w0["target_slot"] = 0
        w0["is_unknown"] = False
        w1 = dict(w0)
        w1["target_slot"] = 1

        e0, e1 = PgBonsai06Env(w0), PgBonsai06Env(w1)
        e0.step(ACTIONS.index("tool_discover"))
        e1.step(ACTIONS.index("tool_discover"))
        o0, _, _ = e0.step(ACTIONS.index("internal_recur"))
        o1, _, _ = e1.step(ACTIONS.index("internal_recur"))
        self.assertEqual(o0, o1)
        self.assertNotEqual(exact_oracle_action(e0), exact_oracle_action(e1))

    def test_no_memory_policy_cannot_solve_all_aliased(self):
        obs_acts = defaultdict(set)
        for i in range(64):
            env = PgBonsai06Env(make_world("dev", i))
            while not env.s.done:
                obs = tuple(round(x, 6) for x in env.obs_vector())
                opt = exact_oracle_action(env)
                obs_acts[obs].add(opt)
                env.step(opt)
                # Insert one internal_recur occasionally to verify transient aliasing
                if env.s.step == 1 and not env.s.done:
                    env.step(ACTIONS.index("internal_recur"))
        ambiguous = sum(1 for acts in obs_acts.values() if len(acts) > 1)
        self.assertGreater(ambiguous, 0)


if __name__ == "__main__":
    unittest.main()
