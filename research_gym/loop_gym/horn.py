"""Fresh, layered Horn proofs. The public graph has no teacher or depth features."""
from __future__ import annotations

import hashlib
import heapq
import math
import random
from dataclasses import dataclass

from research_gym.benchmarks.molt_hybrid.prefix_memory import validate
from research_gym.core.hybrid import CandidateState, HybridProposal, certify_and_apply_verified
from research_gym.core.typed_soundness import SoundnessType


@dataclass(frozen=True)
class Rule:
    head: int
    premises: tuple[int, ...] = ()


@dataclass(frozen=True)
class Graph:
    rules: tuple[Rule, ...]
    goal: int

    def producers(self) -> dict[int, list[int]]:
        by_head = {}
        for i, rule in enumerate(self.rules):
            by_head.setdefault(rule.head, []).append(i)
        return by_head

    def dependencies(self):
        by_head = self.producers()
        edges = [[by_head.get(p, []) for p in r.premises] for r in self.rules]
        validate([[i for group in row for i in group] for row in edges])
        return edges


def teacher(graph: Graph) -> list[float]:
    """Minimum proof tree sizes by rule, for sampling, supervision and audit only."""
    lengths = []
    best = {}
    for r in graph.rules:
        size = 1 + sum(best.get(p, math.inf) for p in r.premises)
        lengths.append(size)
        best[r.head] = min(best.get(r.head, math.inf), size)
    return lengths


def signature(graph: Graph) -> str:
    """Order/renaming invariant digest of unfolded rule trees, including distractors."""
    atoms = {}
    for rule in graph.rules:
        children = sorted(tuple(sorted(atoms.get(p, ()))) for p in rule.premises)
        label = hashlib.sha256(repr(children).encode()).hexdigest()
        atoms.setdefault(rule.head, []).append(label)
    shapes = sorted((a == graph.goal, sorted(labels)) for a, labels in atoms.items())
    return hashlib.sha256(repr(shapes).encode()).hexdigest()


def generate(root: str, depth: int) -> Graph:
    """Three competing tactics at the root, both live and dead. No cap conditioning."""
    rng = random.Random(f"hybrid-horn-v1/{root}/{depth}")
    width = 6
    for _ in range(1000):
        ids = list(range(depth * width + 1))
        rng.shuffle(ids)
        prev = ids[:width]
        rules = [Rule(a) for a in rng.sample(prev, 3)]
        for level in range(1, depth + 1):
            layer = ids[level * width:(level + 1) * width]
            heads = layer + rng.sample(layer, 2) if level < depth else layer * 3
            rng.shuffle(heads)
            for a in heads:
                premises = tuple(rng.sample(prev, 1 + int(rng.random() < 0.35)))
                rules.append(Rule(a, premises))
            prev = layer
        graph = Graph(tuple(rules), ids[-1])
        viable = [math.isfinite(n) for n in teacher(graph)[-3:]]
        if any(viable) and not all(viable):
            return graph
    raise RuntimeError(f"could not generate {root}")


def verify_refinement(proposal, context):
    """Check each requested deletion against the *previous* domain, independently."""
    graph, before = context
    after = proposal.proposed_state
    if not after.is_refinement_of(before):
        return None
    old = before.domains["rules"]
    available = {graph.rules[int(i)].head for i in old}
    for i in old - after.domains["rules"]:
        if all(p in available for p in graph.rules[int(i)].premises):
            return None
    return SoundnessType.ENV_SOUND_DEAD


def project(graph: Graph, rounds: int) -> tuple[frozenset[int], int]:
    """Bounded LDT. No change is committed on a missing or failed certificate."""
    if rounds < 0:
        raise ValueError("negative projection budget")
    edges = graph.dependencies()
    active = frozenset(range(len(edges)))
    checks = 0
    for _ in range(rounds):
        kept = frozenset(i for i in active if all(active.intersection(g) for g in edges[i]))
        if active == kept:
            break
        before = CandidateState({"rules": frozenset(map(str, active))})
        after = CandidateState({"rules": frozenset(map(str, kept))})
        proposal = HybridProposal(after, SoundnessType.UNKNOWN)
        decision = certify_and_apply_verified(
            before, proposal, provenance_verifier=verify_refinement, verifier_context=(graph, before)
        )
        checks += 1
        if not decision.accepted:
            raise RuntimeError(decision.reason)
        active = frozenset(map(int, decision.after.domains["rules"]))
    return active, checks


def proof_term(graph: Graph, path: tuple[int, ...]) -> str:
    """Independent replay of a preorder sequence of hypothesis applications."""
    pending = [graph.goal]
    pieces = []
    for i in path:
        if not pending or not 0 <= i < len(graph.rules):
            raise ValueError("invalid proof step")
        rule = graph.rules[i]
        if pending.pop() != rule.head:
            raise ValueError("wrong conclusion")
        pending.extend(reversed(rule.premises))
        pieces.append((f"h{i}", len(rule.premises)))
    if pending:
        raise ValueError("unfinished proof")
    stack = []
    for name, arity in reversed(pieces):
        args = " ".join(stack.pop() for _ in range(arity))
        stack.append(f"({name} {args})" if args else name)
    return stack.pop()


def lean_theorem(graph: Graph, path: tuple[int, ...], index: int) -> str:
    term = proof_term(graph, path)
    atoms = {graph.goal}
    hypotheses = []
    for i, rule in enumerate(graph.rules):
        types = (*rule.premises, rule.head)
        atoms.update(types)
        ty = " → ".join(f"a{p}" for p in types)
        hypotheses.append(f"(h{i} : {ty})")
    binders = " ".join(f"a{p}" for p in sorted(atoms))
    return f"theorem proof_{index} ({binders} : Prop) {' '.join(hypotheses)} : a{graph.goal} := {term}\n"


def search(graph: Graph, costs: list[float], active: frozenset[int], cap: int):
    """One shared best-first frontier. Charge each popped nonterminal, even dead ends."""
    if cap < 1 or len(costs) != len(graph.rules) or any(
        not math.isfinite(c) or c < 0 for c in costs
    ):
        raise ValueError("invalid search budget or costs")
    by_head = graph.producers()
    queue = [(0.0, (), (graph.goal,))]
    for used in range(1, cap + 1):
        if not queue:
            break
        cost, path, goals = heapq.heappop(queue)
        for i in by_head.get(goals[0], ()):
            if i not in active:
                continue
            child = graph.rules[i].premises + goals[1:]
            steps = path + (i,)
            if not child:
                proof_term(graph, steps)
                return steps, used
            heapq.heappush(queue, (cost + costs[i], steps, child))
    return (), cap
