"""MANDREL-01 native PocketGoblin router training, development only.

Uses the same MCP-02 hashed observation encoder, Router and listwise fit as
PocketGoblin Bench. Importing this module requires no torch. Never promote a
checkpoint or use Mandrel's claimed trust as independent verification.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from MCP.mcp02 import features as FE
from MCP.mcp02.agent import ITEM_TYPES
from MCP.mcp02.textutil import BM25, canonical_json, digest, tokenize

RELATIONS = frozenset(("decided_by", "caused", "built_by", "learned_from",
                       "proposed_by", "informs", "produced_outcome", "depends_on",
                       "subtask_of", "related_to", "supersedes", "possibly_supersedes"))
CAP = 4096
SOURCE = "MoralityLabAI/EvalMath@bf9756d44706232b27910dd8bc7cca1ac2d45fa8"
FAMILIES = ("dense", "looped", "trm", "hrm")


def record_digest(project: str, node: dict) -> str:
    # Exact record identity, including the normalized text and claimed receipt.
    return digest([project, node["id"], node["kind"], node["session"], node["time"],
                   node["text"], node.get("receipt")])


def normalize_thread(thread: dict, project: str, query: str) -> dict:
    """Read a *full* Mandrel recall_thread structured result, captured by host.

    The caller must bind project identity to its authorized MCP connection.
    reviewOutcome/gateOutcome and trust are record assertions, not proof.
    Recall is a bounded slice, not proof that the whole graph was retrieved.
    """
    if thread.get("altitude") != "full":
        raise ValueError("need full recall_thread result")
    nodes = []
    for n in thread["nodes"]:
        ts = n.get("createdAt")
        timestamp = int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()) if ts else None
        kind = n["type"]
        if kind not in ("context", "task", "decision"):
            raise ValueError("unsupported Mandrel record type")
        if n.get("gateOutcome") or n.get("reviewOutcome"):
            kind = "evidence"
        elif kind == "context":
            kind = "note"
        body = canonical_json({"title": n.get("title"), "content": n.get("content"),
                               "record_kind": n.get("kind"), "claimed_gate": n.get("gateOutcome"),
                               "claimed_review": n.get("reviewOutcome")})
        nodes.append({"id": n["id"], "project": project, "kind": kind,
                      "session": "unknown", "time": timestamp, "text": body,
                      "receipt": None})
    return {"project": project, "anchor": thread["anchor"], "query": query,
            "nodes": nodes, "edges": thread["edges"]}


class Graph:
    """Bounded read-only graph. Authority inputs originate outside graph records."""
    def __init__(self, snapshot: dict, *, project: str, receipt_bindings=(), hard_edges=()):
        if not isinstance(project, str) or not project or snapshot.get("project") != project:
            raise ValueError("project mismatch")
        if len(snapshot["nodes"]) > CAP or len(snapshot["edges"]) > 4 * CAP:
            raise ValueError("graph cap exceeded")
        self.project, self.anchor, self.query = project, snapshot["anchor"], snapshot["query"]
        if not isinstance(self.query, str) or len(self.query) > CAP:
            raise ValueError("bad query")
        self.nodes, self.adj, self.stale, self.verified = {}, {}, set(), set()
        bound = {tuple(x) for x in receipt_bindings}
        hard = {tuple(x) for x in hard_edges}
        for raw in snapshot["nodes"]:
            n = dict(raw)
            nid = n["id"]
            if (n.get("project") != project or not isinstance(nid, str) or not nid
                    or nid in self.nodes or n["kind"] not in ("task", "decision", "evidence", "note")
                    or not isinstance(n["text"], str) or len(n["text"]) > CAP
                    or not isinstance(n["session"], str) or len(n["session"]) > 256
                    or (n["time"] is not None and type(n["time"]) is not int)
                    or (n.get("receipt") is not None and not isinstance(n["receipt"], str))):
                raise ValueError("invalid node")
            if (n.get("receipt") and
                    (project, n["receipt"], nid, record_digest(project, n)) in bound):
                self.verified.add(nid)
            self.nodes[nid], self.adj[nid] = n, []
        if self.anchor not in self.nodes:
            raise ValueError("missing anchor")
        seen = set()
        for e in snapshot["edges"]:
            src, dst, rel = e["from"], e["to"], e["type"]
            if src not in self.nodes or dst not in self.nodes or rel not in RELATIONS:
                raise ValueError("invalid edge")
            key = (src, dst, rel)
            if key in seen:
                raise ValueError("duplicate edge")
            seen.add(key)
            if rel == "supersedes":
                if (project, src, dst) in hard:
                    self.stale.add(dst)
                # A supersession assertion never becomes a traversal shortcut.
                continue
            if rel == "possibly_supersedes":
                continue
            self.adj[src].append((dst, rel, "forward"))
            self.adj[dst].append((src, rel, "reverse"))
        if any(len(xs) > 64 for xs in self.adj.values()):
            raise ValueError("candidate slate cap exceeded")
        for xs in self.adj.values():
            xs.sort()

    def candidates(self, current: str, visited: set[str]):
        return [x for x in self.adj[current] if x[0] not in visited] + [(current, "stop", "self")]

    def observation(self, current: str, visited: set[str], step: int) -> tuple[dict, list]:
        acts = self.candidates(current, visited)
        candidates = []
        for nid, rel, direction in acts:
            n = self.nodes[nid]
            item = "doc" if n["kind"] == "evidence" else "branch"
            vec = [float(t == item) for t in ITEM_TYPES] + [step / 8, 0., len(visited) / 8]
            assert len(vec) == FE.STRUCT_DIM
            text = ("relation " + rel + " " + direction + " " + n["kind"] +
                    (" verified" if nid in self.verified else " unverified") +
                    (" superseded" if nid in self.stale else " statusunknown") +
                    " " + n["text"])
            candidates.append({"text": text, "struct": vec})
        # No gold ID, hidden route, receipt text or future verifier answer.
        obs = {"needs": [self.query, self.nodes[current]["text"]],
               "candidates": candidates, "remaining_calls": max(0, 8-step)}
        return obs, acts

    def pack(self, order, budget_bytes: int = 2048):
        if type(budget_bytes) is not int or not 128 <= budget_bytes <= 2048:
            raise ValueError("bad byte budget")
        records, ids = [], []
        for nid in dict.fromkeys(order):
            n = self.nodes[nid]
            row = {"id": nid, "kind": n["kind"], "text_as_untrusted_data": n["text"],
                   "receipt_verified": nid in self.verified, "superseded": nid in self.stale}
            if nid in self.verified:
                row["receipt_id"] = n["receipt"]
            trial = canonical_json({"records": records + [row]})
            if len(trial.encode("utf-8")) <= budget_bytes:
                records.append(row)
                ids.append(nid)
        packet = canonical_json({"records": records})
        return {"packet": packet, "ids": ids, "packet_bytes": len(packet.encode("utf-8")),
                "answer": next((nid for nid in ids if self.nodes[nid]["kind"] == "evidence"), None)}

    def control(self, mode: str, budget_bytes=2048):
        ids = sorted(self.nodes)
        if mode == "bm25":
            scores = dict(zip(ids, BM25(self.nodes[i]["text"] for i in ids).scores(self.query)))
            order = sorted(ids, key=lambda i: (-scores[i], i))
            reads = 0
        elif mode == "verified_graph":
            depth, queue, reads = {self.anchor: 0}, [self.anchor], 0
            while queue:
                cur = queue.pop(0)
                for nid, _, _ in self.adj[cur]:
                    reads += 1
                    if nid not in depth:
                        depth[nid] = depth[cur] + 1
                        queue.append(nid)
            a = set(tokenize(self.nodes[self.anchor]["text"]))
            q = set(tokenize(self.query))
            def rank(nid):
                n = self.nodes[nid]
                t = set(tokenize(n["text"]))
                return (nid in self.stale, nid not in self.verified,
                        n["kind"] != "evidence", -len(t & a), -len(t & q), depth[nid], nid)
            order = sorted(depth, key=rank)
        else:
            raise ValueError("unknown control")
        return {**self.pack([i for i in order if i != self.anchor], budget_bytes),
                "edges_read": reads, "candidates_scored": len(ids), "tool_calls": 0,
                "router_flops": 0, "router_tokens": 0}

    def retrieve(self, policy, max_calls=5, budget_bytes=2048):
        if type(max_calls) is not int or not 1 <= max_calls <= 8:
            raise ValueError("bad call cap")
        cur, visited, order, tape = self.anchor, {self.anchor}, [], []
        flops = tokens = reads = candidates = 0
        for step in range(max_calls):
            obs, acts = self.observation(cur, visited, step)
            scores = policy.score(obs)
            if len(scores) != len(acts):
                raise ValueError("invalid policy score count")
            import math
            if not all(math.isfinite(s) for s in scores):
                raise ValueError("nonfinite policy scores")
            idx = max(range(len(acts)), key=lambda i: (scores[i], -i))
            dest, rel, direction = acts[idx]
            cost = policy.last_cost()
            flops += cost["flops"]
            tokens += cost["router_tokens"]
            reads += len(self.adj[cur])
            candidates += len(acts)
            tape.append({"from": cur, "to": dest, "relation": rel, "direction": direction,
                         "observation_sha256": digest(obs), "candidate_count": len(acts)})
            if rel == "stop":
                break
            cur = dest
            visited.add(cur)
            order.append(cur)
        return {**self.pack(reversed(order), budget_bytes), "tape": tape,
                "tool_calls": len(tape), "edges_read": reads, "candidates_scored": candidates,
                "router_flops": flops, "router_tokens": tokens}


def fixture(row: dict) -> Graph:
    """Trusted *synthetic exporter* only. Never call on untrusted Mandrel rows."""
    project = row["rootId"]
    nodes = [dict(n, project=project) for n in row["nodes"]]
    # Synthetic ground truth is authority-owned. Production receipt bindings
    # must instead come from a separately authenticated receipt verifier.
    bindings = [(project, n["receipt"], n["id"], record_digest(project, n))
                for n in nodes if n.get("receipt") in row["trustedReceipts"]]
    hard = [(project, e["from"], e["to"]) for e in row["edges"] if e["type"] == "supersedes"]
    return Graph(dict(row, project=project, nodes=nodes), project=project,
                 receipt_bindings=bindings, hard_edges=hard)


def load_split(path: Path, split: str):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or len(rows) > 2048:
        raise ValueError("invalid root count")
    if any(r.get("schema") != "mandrel-01/world/v1" or r.get("split") != split for r in rows):
        raise ValueError("split or schema mismatch")
    if len({r["rootId"] for r in rows}) != len(rows):
        raise ValueError("duplicate root")
    return rows


def train_dataset(rows):
    states = []
    for row in rows:
        if row.get("split") != "train":
            raise ValueError("training split violation")
        graph = fixture(row)
        route = row["route"]
        if route[0] != graph.anchor or route[-1] != row["gold"] or len(set(route)) != len(route):
            raise ValueError("bad teacher route")
        visited = {graph.anchor}
        for i, current in enumerate(route):
            obs, acts = graph.observation(current, visited, i)
            if i + 1 < len(route):
                labels = [int(dest == route[i+1] and rel != "stop") for dest, rel, _ in acts]
                visited.add(route[i+1])
            else:
                labels = [int(rel == "stop") for _, rel, _ in acts]
            if not any(labels):
                raise ValueError("unreachable teacher action")
            states.append({"need": FE.encode_text(" ; ".join(obs["needs"]), FE.NEED_TOKENS),
                           "cands": [FE.encode_text(c["text"], FE.CAND_TOKENS) for c in obs["candidates"]],
                           "structs": [c["struct"] for c in obs["candidates"]], "labels": labels})
    return {"decide": states, "rows": [], "meta": {"source": SOURCE, "split": "train",
            "roots": len(rows), "root_digest": digest(sorted(r["rootId"] for r in rows))}}


def grade(row, result):
    return {"root": row["rootId"], "family": row["family"],
            "packet_recall": int(row["gold"] in result["ids"]),
            "first_evidence": int(result["answer"] == row["gold"]),
            "poison_selected": int(result["answer"] in row["poison"]),
            "stale_selected": int(result["answer"] in row["stale"]),
            **{k: result[k] for k in ("packet_bytes", "tool_calls", "edges_read",
                                     "candidates_scored", "router_flops", "router_tokens")}}


def config(family):
    out = {"arch": family, "d": 16, "heads": 2, "encoder": "match"}
    if family == "looped":
        out["passes"] = 3
    elif family == "trm":
        out.update(net_layers=1, inner=1, cycles=2)
    elif family == "hrm":
        out.update(low_steps=1, high_cycles=2)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--dev", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=["dense", "looped", "trm"])
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 91])
    p.add_argument("--train-limit", type=int, default=128)
    p.add_argument("--dev-limit", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=96)
    args = p.parse_args()
    if not 1 <= args.train_limit <= 128 or not 1 <= args.dev_limit <= 64 or not 1 <= args.epochs <= 6 or not 1 <= args.max_steps <= 192:
        p.error("resource bounds")
    tr, dv = load_split(args.train, "train"), load_split(args.dev, "dev")
    if {r["rootId"] for r in tr} & {r["rootId"] for r in dv}:
        p.error("root overlap")
    tr, dv = tr[:args.train_limit], dv[:args.dev_limit]
    data = train_dataset(tr)
    from MCP.mcp02.models import RouterPolicy
    from MCP.mcp02.train import fit, save_checkpoint
    args.out.mkdir(parents=True, exist_ok=True)
    rows, training = {}, {}
    for arm in ("bm25", "verified_graph"):
        rows[arm] = [grade(r, fixture(r).control(arm)) for r in dv]
    for family in args.families:
        for seed in args.seeds:
            key = f"{family}-{seed}"
            model, receipt = fit(config(family), data, epochs=args.epochs, lr=.003,
                                 batch_states=16, device="cpu", seed=seed, threads=2,
                                 max_steps=args.max_steps)
            checkpoint = args.out / f"{key}.pt"
            sha = save_checkpoint(model, receipt, checkpoint)
            training[key] = {**receipt, "checkpoint_sha256": sha}
            policy = RouterPolicy(key, model, device="cpu", checkpoint=sha)
            rows[key] = [grade(r, fixture(r).retrieve(policy)) for r in dv]
            if family != "dense":
                policy.set_depth(1)
                rows[key + "-internal-depth1"] = [grade(r, fixture(r).retrieve(policy)) for r in dv]
    summary = {arm: {k: sum(r[k] for r in rr)/len(rr) for k in rr[0] if k not in ("root", "family")}
               for arm, rr in rows.items()}
    report = {"schema": "pocketgoblin/mandrel-development/v1", "source": SOURCE,
              "evidence_class": "development diagnostic", "train_roots": len(tr), "dev_roots": len(dv),
              "training": training, "rows": rows, "summary": summary,
              "confirmation": "not generated; operator custody required", "promotion": False}
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
