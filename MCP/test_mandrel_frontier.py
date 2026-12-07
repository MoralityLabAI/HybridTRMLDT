"""Public synthetic frontier correctness and custody checks."""
import pytest

from MCP.pocketgoblin_bench.mandrel_frontier import (
    BUDGET, Env, TRAIN_SEED, DEV_SEED, dataset, evaluate, make_world, state,
)


def test_oracle_and_guard():
    for i in range(64):
        w = make_world(DEV_SEED, i)
        r = evaluate(w, mode="oracle")
        assert r["opens"] <= BUDGET
        assert r["poison_selected"] == 0
        assert r["success"] == int(not w["absent"])
        assert r["stop_reason"] != "premature"


def test_unseen_nodes_and_private_labels():
    w = make_world(TRAIN_SEED, 1)
    env = Env(w)
    obs, acts = env.observation()
    assert set(acts) == set(w["edges"][w["root"]])
    assert "STOP" not in acts
    assert w["gold"] not in acts
    assert all("receipt_valid" not in c and "matches" not in c for c in obs["candidates"])
    assert all(set(c) == {"text", "struct"} for c in obs["candidates"])
    with pytest.raises(ValueError):
        env.step(w["gold"])
    with pytest.raises(ValueError):
        env.step("STOP")
    env.step("STOP", guarded=False)
    assert env.receipt()["stop_reason"] == "premature"


def test_training_targets_and_budget():
    w = make_world(TRAIN_SEED, 1)
    env = Env(w)
    obs, acts = env.observation(guarded=False)
    row = state(env, obs, acts)
    assert row["labels"][acts.index("STOP")] == 0
    assert row["utilities"][acts.index("STOP")] == 0
    assert max(row["utilities"]) > 0
    data = dataset([w])
    assert data["meta"]["roots"] == 1
    assert len(data["decide"]) <= 3 * (BUDGET+1)
    assert all(len(s["cands"]) == len(s["labels"]) == len(s["utilities"]) for s in data["decide"])


def test_absence_is_unresolved_at_budget():
    w = make_world(DEV_SEED, 0)
    env = Env(w, budget=1)
    env.step(env.public_candidates()[0])
    env.step("STOP")
    r = env.receipt()
    assert r["stop_reason"] == "budget"
    assert not r["proven_absent"]
    assert not r["success"]


def test_split_deterministic():
    assert make_world(TRAIN_SEED, 2) == make_world(TRAIN_SEED, 2)
    assert make_world(TRAIN_SEED, 2)["root_id"] != make_world(DEV_SEED, 2)["root_id"]
    assert make_world(TRAIN_SEED, 2)["query"] != make_world(DEV_SEED, 2)["query"]
