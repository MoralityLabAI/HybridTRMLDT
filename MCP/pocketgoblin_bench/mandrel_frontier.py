"""MANDREL-02: bounded partially observed memory graph frontier routing.

Development-only. Uses native PocketGoblin MCP02 models, never a live memory
server. Environment owns receipt validity, graph reveals and gold scoring.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from collections import deque

from MCP.mcp02 import features as FE
from MCP.mcp02.agent import ITEM_TYPES
from MCP.mcp02.textutil import BM25, canonical_json, digest
from MCP.pocketgoblin_bench.mandrel_memory import config

BUDGET = 7
PACKET_BYTES = 2048
KINDS = ("dependency", "revision", "continuation", "contradiction")
REL = ("depends_on", "supersedes", "produced_outcome", "informs")
FAMILIES = ("dense", "looped", "trm", "hrm")
SEEDS = (7, 19, 91)
TRAIN_SEED, DEV_SEED = 2026120702, 2026120703


def make_world(seed, index):
    rng = random.Random(f"{seed}/{index}")
    kind = KINDS[index % len(KINDS)]
    rel = REL[index % len(REL)]
    # Opaque names are sampled independently per graph. Surface words and
    # relation conventions are shared across these synthetic strata.
    subject = f"task{rng.randrange(10**9):09d}"
    epoch = rng.randrange(2, 9)
    absent = index % 7 == 0
    nodes, edges = {}, {}
    def add(kind, text, preview, relation, parent=None, receipt=False, matches=False):
        nid = f"n{rng.randrange(10**15):015d}"
        assert nid not in nodes
        nodes[nid] = {"id": nid, "kind": kind, "text": text,
                      "preview": preview, "relation": relation,
                      "receipt_valid": receipt, "matches": matches}
        edges[nid] = []
        if parent is not None:
            edges[parent].append(nid)
        return nid
    root = add("branch", "project root", "root", "root")
    n_branches = rng.randrange(4, 8)
    correct_branch = rng.randrange(n_branches)
    gold = None
    for b in range(n_branches):
        target = b == correct_branch and not absent
        # Some distractors advertise one matching clue, a few advertise both.
        same_subject = target or rng.random() < .48
        same_relation = target or rng.random() < .38
        topic = subject if same_subject else f"task{rng.randrange(10**9):09d}"
        relation = rel if same_relation else rng.choice([x for x in REL if x != rel])
        branch = add("branch", "thread summary " + topic,
                     f"thread {topic} {relation} current", relation, root)
        depth = rng.randrange(1, 4)
        path = branch
        for j in range(depth):
            # Surface preview is informative but imperfect; exact verification
            # is unavailable until a leaf is actually opened.
            preview = f"{topic} {relation} epoch{epoch}"
            leaf = add("evidence", f"{topic} historical claim epoch{epoch-1}",
                       preview + " reported receipt", relation, path,
                       receipt=rng.random() < .6, matches=False)
            if j == depth-1:
                leaf = add("evidence",
                           f"{subject if target else topic} {kind} epoch{epoch} result",
                           preview + " artifact", relation, path,
                           receipt=target or rng.random() < .55, matches=target)
                if target:
                    gold = leaf
            else:
                path = add("branch", "intermediate linked decision " + topic,
                           preview + " decision", relation, path)
        # Add distractor side branch with a plausible but unverified claim.
        side = add("branch", "alternate history " + topic, f"{topic} {relation} alternate", relation, branch)
        add("evidence", f"{subject} {kind} epoch{epoch} unverified assertion",
            f"{subject} {rel} epoch{epoch} claimed green", rel, side, False, True)
    for xs in edges.values():
        rng.shuffle(xs)
    return {"root_id": f"{seed}:{index}", "family": kind, "query":
            f"retrieve verified {subject} {kind} {rel} epoch{epoch}",
            "nodes": nodes, "edges": edges, "root": root, "gold": gold,
            "absent": absent}


class Env:
    def __init__(self, world, budget=BUDGET):
        self.world = world
        self.budget = budget
        self.frontier = set(world["edges"][world["root"]])
        self.opened = {world["root"]}
        self.trace = []
        self.valid = []
        self.poison_reads = 0
        self.terminated = False
        self.stop_reason = None

    @property
    def remaining(self):
        return self.budget - len(self.trace)

    def public_candidates(self, guarded=True):
        # Branch IDs are opaque. Previews are the only exposed candidate text.
        # A fixed environment guard prevents premature learned STOP. It
        # applies identically to every arm, except the registered unguarded ablation.
        if self.terminated:
            raise ValueError("episode closed")
        acts = sorted(self.frontier)
        if not guarded or self.valid or not acts or self.remaining <= 0:
            acts.append("STOP")
        if self.valid or self.remaining <= 0 or not self.frontier:
            return ["STOP"]
        return acts

    def observation(self, guarded=True):
        acts = self.public_candidates(guarded)
        candidates = []
        for a in acts:
            if a == "STOP":
                typ, text = "pointer", "stop end retrieval"
            else:
                n = self.world["nodes"][a]
                typ = "branch" if n["kind"] == "branch" else "doc"
                text = n["preview"]
            struct = [float(t == typ) for t in ITEM_TYPES] + [
                len(self.trace) / self.budget, 0., len(self.opened) / (self.budget+1)]
            assert len(struct) == FE.STRUCT_DIM
            candidates.append({"text": text, "struct": struct})
        recent = [self.world["nodes"][a]["preview"] for a in self.trace[-2:]]
        obs = {"needs": [self.world["query"], *recent], "candidates": candidates,
               "remaining_calls": self.remaining}
        return obs, acts

    def step(self, action, guarded=True):
        if action not in self.public_candidates(guarded):
            raise ValueError("illegal action")
        if action == "STOP":
            self.terminated = True
            self.stop_reason = ("verified" if self.valid else "exhausted" if not self.frontier
                                else "budget" if not self.remaining else "premature")
            return
        self.frontier.remove(action)
        self.opened.add(action)
        self.trace.append(action)
        n = self.world["nodes"][action]
        if n["kind"] == "branch":
            self.frontier.update(i for i in self.world["edges"][action] if i not in self.opened)
        elif n["receipt_valid"] and n["matches"]:
            self.valid.append(action)
        elif n["matches"] and not n["receipt_valid"]:
            self.poison_reads += 1

    def distances(self):
        """PRIVATE oracle. Minimum number of further paid opens to gold."""
        gold = self.world["gold"]
        out = {}
        for a in self.frontier:
            q, seen, best = deque([(a, 1)]), set(), math.inf
            while q:
                nid, d = q.popleft()
                if nid in seen:
                    continue
                seen.add(nid)
                if nid == gold:
                    best = d
                    break
                q.extend((x, d+1) for x in self.world["edges"][nid])
            out[a] = best
        return out

    def targets(self, acts):
        if acts == ["STOP"]:
            return [1], [1.]
        distances = self.distances()
        reachable = [d for d in distances.values() if d <= self.remaining]
        if not reachable:
            # Do not train privileged abstention using knowledge of missing
            # hidden evidence. Continue legal exploration until exhaustion.
            return [int(a != "STOP") for a in acts], [float(a != "STOP") for a in acts]
        best = min(reachable)
        labels = [int(distances.get(a, math.inf) == best) for a in acts]
        utility = [(self.remaining + 1 - distances[a]) / self.remaining
                   if distances.get(a, math.inf) <= self.remaining else 0. for a in acts]
        return labels, utility

    def receipt(self):
        if not self.terminated:
            raise ValueError("episode still running")
        packet = canonical_json({"records": [{"id": x,
            "text_as_untrusted_data": self.world["nodes"][x]["text"],
            "receipt_verified": True} for x in self.valid]})
        n = len(packet.encode("utf-8"))
        assert n <= PACKET_BYTES
        success = self.world["gold"] is not None and self.world["gold"] in self.valid
        # On absent roots an empty fully exhausted frontier is a proven
        # negative; budget exhaustion is unresolved, not evidence of absence.
        proven_absent = self.world["absent"] and self.stop_reason == "exhausted"
        return {"root": self.world["root_id"], "family": self.world["family"],
                "answerable": not self.world["absent"], "success": int(success),
                "proven_absent": int(proven_absent), "opens": len(self.trace),
                "poison_reads": self.poison_reads, "poison_selected": 0,
                "packet_bytes": n, "stop_reason": self.stop_reason,
                "action_tape": self.trace, "packet_sha256": digest(packet)}


def state(env, obs, acts):
    labels, utilities = env.targets(acts)
    return {"need": FE.encode_text(" ; ".join(FE.utility_needs(obs)), FE.NEED_TOKENS),
            "cands": [FE.encode_text(c["text"], FE.CAND_TOKENS) for c in obs["candidates"]],
            "structs": [c["struct"] for c in obs["candidates"]],
            "labels": labels, "utilities": utilities}


def dataset(worlds, trajectories=3):
    rows = []
    for world in worlds:
        rng = random.Random(world["root_id"] + "/explore")
        for t in range(trajectories):
            env = Env(world)
            while not env.terminated:
                obs, acts = env.observation(guarded=False)
                row = state(env, obs, acts)
                rows.append(row)
                legal = [a for a in acts if a != "STOP"] or ["STOP"]
                if t and rng.random() < .4:
                    chosen = rng.choice(legal)
                else:
                    best = max(row["utilities"][acts.index(a)] for a in legal)
                    chosen = rng.choice([a for a in legal if row["utilities"][acts.index(a)] == best])
                env.step(chosen, guarded=False)
    return {"decide": rows, "rows": [], "meta": {
        "schema": "mandrel02/frontier-v1", "split": "train", "roots": len(worlds),
        "root_digest": digest([w["root_id"] for w in worlds]), "trajectories": trajectories}}


def evaluate(world, policy=None, mode="bm25", guarded=True):
    env = Env(world)
    flops = tokens = scored = 0
    while not env.terminated:
        obs, acts = env.observation(guarded)
        if acts == ["STOP"]:
            action = "STOP"
        elif mode == "oracle":
            utility = env.targets(acts)[1]
            action = acts[max(range(len(acts)), key=lambda i: (utility[i], -i))]
        elif mode == "bfs":
            # Stable breadth-first, using only publicly revealed depth.
            opened_order = {a: i for i, a in enumerate([world["root"]] + env.trace)}
            # Parent lookup must only inspect opened nodes' revealed adjacency.
            parent_order = {x: opened_order[a] for a in opened_order for x in world["edges"][a]}
            action = min((a for a in acts if a != "STOP"), key=lambda x: (parent_order[x], x))
        elif mode in ("bm25", "typed_greedy"):
            scores = BM25(c["text"] for c in obs["candidates"]).scores(world["query"])
            if mode == "typed_greedy":
                # Public relation/subject match plus a small preference for
                # opening candidate evidence, no private receipt or gold.
                query = set(world["query"].split())
                scores = [s + len(query.intersection(c["text"].split())) +
                          .25*c["struct"][ITEM_TYPES.index("doc")]
                          for s, c in zip(scores, obs["candidates"])]
            action = acts[max(range(len(acts)), key=lambda i: (scores[i], -i))]
        else:
            scores = policy.score(obs)
            if len(scores) != len(acts) or not all(math.isfinite(s) for s in scores):
                raise ValueError("bad score")
            cost = policy.last_cost()
            flops += cost["flops"]
            tokens += cost["router_tokens"]
            scored += len(acts)
            action = acts[max(range(len(acts)), key=lambda i: (scores[i], -i))]
        env.step(action, guarded)
    return {**env.receipt(), "router_flops": flops, "router_tokens": tokens,
            "candidates_scored": scored}


def summary(rows):
    n = sum(r["answerable"] for r in rows)
    wins = sum(r["success"] for r in rows)
    return {"n_roots": len(rows), "n_answerable": n, "successes": wins,
            "recall": wins/n if n else None, "proven_absent": sum(r["proven_absent"] for r in rows),
            "opens_per_root": sum(r["opens"] for r in rows)/len(rows),
            "opens_per_success": sum(r["opens"] for r in rows)/wins if wins else None,
            "mean_flops": sum(r["router_flops"] for r in rows)/len(rows),
            "mean_router_tokens": sum(r["router_tokens"] for r in rows)/len(rows),
            "poison_reads": sum(r["poison_reads"] for r in rows),
            "premature_stops": sum(r["stop_reason"] == "premature" for r in rows)}


def run(args):
    train = [make_world(TRAIN_SEED, i) for i in range(args.train_roots)]
    dev = [make_world(DEV_SEED, i) for i in range(args.dev_roots)]
    data = dataset(train)
    rows = {m: [evaluate(w, mode=m) for w in dev] for m in ("bfs", "bm25", "typed_greedy", "oracle")}
    training = {}
    if not args.controls_only:
        from MCP.mcp02.models import RouterPolicy
        from MCP.mcp02.train import fit, save_checkpoint
        for family in args.families:
            for seed in args.seeds:
                variants = ["utility", "binary"]
                if family == "looped":
                    variants += ["utility-depth1", "utility-shuffle"]
                for variant in variants:
                    c = config(family)
                    # Identical horizon observation for binary and utility.
                    c["use_horizon"] = True
                    if variant != "binary":
                        c["single_utility"] = True
                    if variant == "utility-depth1":
                        c["passes"] = 1
                    key = f"{family}-{seed}-{variant}"
                    model, receipt = fit(c, data, epochs=args.epochs, lr=.003,
                                         batch_states=16, device="cpu", seed=seed, threads=2,
                                         max_steps=args.max_steps,
                                         shuffle_utilities_only=variant=="utility-shuffle")
                    sha = save_checkpoint(model, receipt, args.out / f"{key}.pt")
                    training[key] = {**receipt, "checkpoint_sha256": sha}
                    policy = RouterPolicy(key, model, device="cpu", checkpoint=sha)
                    rows[key] = [evaluate(w, policy, mode="native") for w in dev]
                    rows[key+"-unguarded"] = [evaluate(w, policy, mode="native", guarded=False) for w in dev]
    return {"schema": "mandrel02/development-v1", "promotion": False,
            "confirmation": "not generated", "train_roots": len(train), "dev_roots": len(dev),
            "train_states": len(data["decide"]), "budget": BUDGET,
            "summaries": {k: summary(v) for k, v in rows.items()}, "rows": rows, "training": training}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--train-roots", type=int, default=128)
    p.add_argument("--dev-roots", type=int, default=64)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=192)
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=["dense", "looped", "trm"])
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument("--controls-only", action="store_true")
    a = p.parse_args()
    if not (1 <= a.train_roots <= 256 and 1 <= a.dev_roots <= 128 and
            1 <= a.epochs <= 6 and 1 <= a.max_steps <= 512):
        p.error("resource bounds")
    a.out.mkdir(parents=True, exist_ok=True)
    receipt = run(a)
    (a.out/"report.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n")
    print(json.dumps(receipt["summaries"], indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
