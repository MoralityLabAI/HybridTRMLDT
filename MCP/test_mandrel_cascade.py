"""CPU-free tests for the cascade's public observations, budgets and accounting."""
from MCP.pocketgoblin_bench.mandrel_cascade import (
    CAL, DEV, TRAIN, TOP_K, TRM_CANDIDATE_CAP, margin, paired, run_episode,
    select_gate, summary,
)
from MCP.pocketgoblin_bench.mandrel_frontier import BUDGET, make_world


class FixedPolicy:
    def __init__(self, cost, reverse=False):
        self.cost, self.reverse = cost, reverse
        self.calls, self.scored, self.last = 0, 0, 0

    def score(self, obs):
        assert set(obs) == {"needs", "candidates", "remaining_calls"}
        assert all(set(c) == {"text", "struct"} for c in obs["candidates"])
        self.calls += 1
        self.last = len(obs["candidates"])
        self.scored += self.last
        return [float(i if self.reverse else -i) for i in range(self.last)]

    def last_cost(self):
        return {"flops": self.last*self.cost, "router_tokens": self.last*2}


def test_margin_stable_and_tied():
    assert margin([1000., 1000.]) == 0.
    assert margin([3.]) == 1.
    assert margin([3., 1., 0.]) > margin([3., 2.99, 0.])


def test_cap_and_all_candidate_costs():
    for i in range(12):
        w = make_world(DEV, i)
        d, t = FixedPolicy(5), FixedPolicy(100, True)
        r = run_episode(w, d, t, mode="margin", threshold=1.)
        assert r["opens"] <= BUDGET
        assert t.scored == r["trm_candidates"] <= TRM_CANDIDATE_CAP
        assert d.scored == r["dense_candidates"]
        assert r["router_flops"] == 5*d.scored + 100*t.scored
        assert r["router_tokens"] == 2*(d.scored+t.scored)
        assert r["trm_calls"] == t.calls
        assert r["poison_selected"] == 0
        assert all(not s["escalated"] or s["trm_top"] is not None for s in r["routing_tape"])


def test_off_and_full_trm_controls():
    w = make_world(DEV, 4)
    d, t = FixedPolicy(5), FixedPolicy(100, True)
    a = run_episode(w, d, t, mode="dense")
    b = run_episode(w, d, t, mode="margin", threshold=None)
    assert a["action_tape"] == b["action_tape"]
    assert b["trm_calls"] == 0 and t.calls == 0
    c = run_episode(w, d, t, mode="trm")
    assert c["dense_calls"] == 0 and c["trm_candidates"] == t.scored


def test_random_deterministic_and_paired():
    w = make_world(CAL, 2)
    a = run_episode(w, FixedPolicy(5), FixedPolicy(100, True), mode="random", probability=.5)
    b = run_episode(w, FixedPolicy(5), FixedPolicy(100, True), mode="random", probability=.5)
    assert a["action_tape"] == b["action_tape"]
    assert a["router_flops"] == b["router_flops"]
    assert paired([a], [b])["gains"] == 0
    assert paired([a], [b])["losses"] == 0


def test_calibration_frozen_cost_bound_and_disjoint_roots():
    cal = [make_world(CAL, i) for i in range(8)]
    result = select_gate(cal, FixedPolicy(5), FixedPolicy(100, True))
    assert result["calibration_roots"] == 8
    assert result["selected"]["within_calibration_flop_fraction"]
    assert result["selected"]["mean_router_flops"] <= .25*result["full_trm"]["mean_router_flops"]
    assert len({make_world(s, 1)["root_id"] for s in (TRAIN, CAL, DEV)}) == 3


def test_failed_retrieval_cost_included():
    # A failure still pays for its opens and score calls.
    rows = [
        run_episode(make_world(DEV, i), FixedPolicy(5), FixedPolicy(100), mode="dense")
        for i in range(8)
    ]
    s = summary(rows)
    assert s["successes"] == sum(r["success"] for r in rows)
    if s["successes"]:
        assert s["flops_per_success"] == sum(r["router_flops"] for r in rows)/s["successes"]
    else:
        assert s["flops_per_success"] is None
