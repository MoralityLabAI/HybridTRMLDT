"""Offline adapter guards; no credentials, network, model or hidden evaluation."""
import json

import pytest

from MCP.pocketgoblin_bench.mandrel_memory import Graph, normalize_thread, record_digest, train_dataset


def sample():
    def node(i, kind, receipt=None):
        return {"id": i, "project": "p", "kind": kind, "session": "s", "time": 1,
                "text": "proof task artifact " + i, "receipt": receipt}
    return {"project": "p", "query": "proof task", "anchor": "a",
            "nodes": [node("a", "task"), node("b", "decision"), node("c", "evidence", "proof1"),
                      node("z", "evidence", "proof1")],
            "edges": [{"from": "a", "to": "b", "type": "depends_on"},
                      {"from": "b", "to": "c", "type": "produced_outcome"},
                      {"from": "a", "to": "z", "type": "related_to"},
                      {"from": "z", "to": "c", "type": "supersedes"}]}


def test_receipt_binding_and_untrusted_supersession():
    snap = sample()
    binding = ("p", "proof1", "c", record_digest("p", snap["nodes"][2]))
    graph = Graph(snap, project="p", receipt_bindings=[binding])
    assert graph.verified == {"c"}
    assert graph.stale == set()
    assert Graph(snap, project="p", receipt_bindings=[binding],
                 hard_edges=[("p", "z", "c")]).stale == {"c"}
    snap["nodes"][2]["text"] += " modified"
    assert Graph(snap, project="p", receipt_bindings=[binding]).verified == set()


def test_scope_and_bad_edges():
    snap = sample()
    snap["nodes"][0]["project"] = "other"
    with pytest.raises(ValueError):
        Graph(snap, project="p")
    snap = sample()
    snap["edges"][0]["to"] = "missing"
    with pytest.raises(ValueError):
        Graph(snap, project="p")


def test_budget_and_verified_packet():
    snap = sample()
    binding = ("p", "proof1", "c", record_digest("p", snap["nodes"][2]))
    g = Graph(snap, project="p", receipt_bindings=[binding])
    result = g.control("verified_graph", budget_bytes=2048)
    assert result["answer"] == "c"
    records = json.loads(result["packet"])["records"]
    assert result["packet_bytes"] == len(result["packet"].encode("utf-8"))
    assert result["packet_bytes"] <= 2048
    assert next(r for r in records if r["id"] == "z")["receipt_verified"] is False
    assert "receipt_id" not in next(r for r in records if r["id"] == "z")
    assert g.pack(["c"] * 5, 128)["packet_bytes"] <= 128


def test_training_split_and_observation():
    snap = sample()
    row = dict(snap, rootId="p", split="train", route=["a", "b", "c"],
               gold="c", trustedReceipts=[], stale=[], poison=["z"])
    data = train_dataset([row])
    assert len(data["decide"]) == 3
    assert all(sum(s["labels"]) == 1 for s in data["decide"])
    with pytest.raises(ValueError):
        train_dataset([dict(row, split="dev")])
    obs, actions = Graph(snap, project="p").observation("a", {"a"}, 0)
    assert "gold" not in obs and "route" not in obs
    assert len(actions) == len(obs["candidates"])


def test_treewalker_import_claims_remain_unverified():
    raw = {"altitude": "full", "anchor": "t", "nodes": [
        {"id": "t", "type": "task", "title": "work", "trust": {"proven": True}},
        {"id": "e", "type": "context", "content": "claim",
         "gateOutcome": "0 GREEN", "trust": {"proven": True}}],
        "edges": [{"from": "t", "to": "e", "type": "produced_outcome"}]}
    snap = normalize_thread(raw, "p", "work")
    assert snap["nodes"][1]["kind"] == "evidence"
    assert Graph(snap, project="p").verified == set()
    with pytest.raises(ValueError):
        normalize_thread(dict(raw, altitude="summary"), "p", "work")


def test_router_path_accounting():
    g = Graph(sample(), project="p")
    class Scripted:
        def score(self, obs):
            self.calls = getattr(self, "calls", 0) + 1
            want = ["depends_on", "produced_outcome", "stop"][self.calls - 1]
            return [float(("relation " + want + " ") in c["text"]) for c in obs["candidates"]]
        def last_cost(self):
            return {"flops": 12, "router_tokens": 4}
    r = g.retrieve(Scripted())
    assert r["answer"] == "c" and r["tool_calls"] == 3
    assert r["router_flops"] == 36 and r["router_tokens"] == 12
