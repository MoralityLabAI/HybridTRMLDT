"""Prioritize one verification request per graph. Authority stays with the host."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import subprocess
import tempfile

from research_gym.core.hybrid import CandidateState, HybridProposal, certify_and_apply_verified
from research_gym.core.typed_soundness import SoundnessType
from research_gym.loop_gym import horn


def cut(graph: horn.Graph, bad: int):
    """Restrict LDT proposals to the proposed action's premise cone, one tick at a time."""
    if graph.rules[bad].head != graph.goal:
        raise ValueError("need a goal action")
    edges = graph.dependencies()
    cone = {bad}
    for i in reversed(range(bad + 1)):
        if i in cone:
            for group in edges[i]:
                cone.update(group)
    active = frozenset(range(len(edges)))
    ticks = 0
    while bad in active:
        removed = {i for i in cone & active if any(active.isdisjoint(group) for group in edges[i])}
        if not removed:
            break
        before = CandidateState({"rules": frozenset(map(str, active))})
        proposal = HybridProposal(before.eliminate("rules", set(map(str, removed))), SoundnessType.UNKNOWN)
        checked = certify_and_apply_verified(
            before, proposal, provenance_verifier=horn.verify_refinement, verifier_context=(graph, before)
        )
        if not checked.accepted:
            raise RuntimeError(checked.reason)
        active = frozenset(map(int, checked.after.domains["rules"]))
        ticks += 1
    return active, ticks


def gap(triple):
    b, p, s = triple
    return abs(p - b) - abs(s - b)


@dataclass(frozen=True)
class Pair:
    path: tuple[int, ...]
    bad: int
    world: tuple[int, ...]
    head: int
    readings: tuple[int, int, int]


def attempt(graph, costs, bad, triples, cap):
    """CGRT proposes costs. LDT checks a rival. Search sees only surviving actions."""
    active, ticks = cut(graph, bad)
    stats = dict(checks=ticks, removed=len(graph.rules) - len(active), expansions=0)
    if bad in active:
        return None, dict(stats, status="unrefuted")
    path, used = horn.search(graph, costs, active, cap)
    stats["expansions"] = used
    if not path:
        return None, dict(stats, status="no_proof")
    head = max(range(2), key=lambda h: gap(triples[h]))
    world = tuple(sorted({graph.rules[i].head for i in active}))
    pair = Pair(path, bad, world, head, tuple(triples[head]))
    return pair, dict(stats, status="contrast" if gap(pair.readings) >= 14 else "weak")


def statement(graph: horn.Graph, pair: Pair, index: int, require_contrast: bool):
    """Only trusted syntax and integers from the host are emitted to Lean."""
    if pair.path[0] == pair.bad or graph.rules[pair.bad].head != graph.goal:
        raise ValueError("positive and rejected actions must be distinct goal rules")
    proof = horn.lean_theorem(graph, tuple(pair.path), index)
    rules = [(r.head, list(r.premises)) for r in graph.rules]
    proof += f"""
def rs{index} : Rules := {rules}
theorem dead_{index} : ¬ (∀ p ∈ (rs{index}[{pair.bad}]!).2, Derives rs{index} p) :=
  reject (w := {list(pair.world)}) (r := rs{index}[{pair.bad}]!) (by decide) (by decide)
"""
    if require_contrast:
        b, p, s = pair.readings
        proof += f"theorem probe_{index} : Robust ({b}) ({p}) ({s}) := robust (by decide)\n"
    return proof


def certificate_source(batches):
    """Share identical statements across policies, never across different readings."""
    prelude = Path(__file__).with_name("Certificates.lean").read_text()
    source = prelude + "\nopen Infusion\nset_option linter.unusedVariables false\n"
    seen = set()
    for batch, contrast in batches:
        if not batch:
            raise ValueError("empty curriculum")
        for graph, pair in batch:
            key = (graph, pair, contrast)
            if key not in seen:
                source += statement(graph, pair, len(seen), contrast)
                seen.add(key)
    return source


def certify(batches, lean):
    """Compile the complete round before any gradient step. No partial admissions."""
    source = certificate_source(batches)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Batch.lean"
        path.write_bytes(source.encode())
        subprocess.run([lean, "-j1", str(path)], check=True)
    return hashlib.sha256(source.encode()).hexdigest()
