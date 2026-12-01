"""Executable finite oracles and explicit counterexamples for PG-BONSAI-05 theory."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable


def minimal_hitting_sets(hyperedges: list[frozenset[str]]) -> list[frozenset[str]]:
    """Exact minimal hitting sets of a finite conflict hypergraph."""
    if not hyperedges:
        return [frozenset()]
    nodes = sorted({v for e in hyperedges for v in e})
    minimal: list[frozenset[str]] = []
    for r in range(1, len(nodes) + 1):
        for comb in combinations(nodes, r):
            cand = frozenset(comb)
            if any(m.issubset(cand) for m in minimal):
                continue
            if all(cand & e for e in hyperedges):
                minimal.append(cand)
    return minimal


def pairwise_projection_separable(hyperedges: list[frozenset[str]]) -> bool:
    """Counterexample detector: True iff 2-projections miss a 3+-way conflict."""
    pairs = {e for e in hyperedges if len(e) <= 2}
    return len(pairs) == 0 and any(len(e) >= 3 for e in hyperedges)


def revoke_source(ledger: list[dict], source: str, max_rev_to_revoke: int) -> list[dict]:
    """Source-dependent revocation: remove stale/revoked claims without touching newer/other sources."""
    return [c for c in ledger if not (c["source"] == source and c["rev"] <= max_rev_to_revoke)]


def workflow_exec(ops: Iterable[str], initial_auth: bool = False) -> tuple[bool, str]:
    """Noncommuting workflow oracle: 'auth' before 'write' succeeds; 'write' before 'auth' fails."""
    auth = initial_auth
    written = False
    for op in ops:
        if op == "auth":
            auth = True
        elif op == "revoke":
            auth = False
        elif op == "write":
            if not auth:
                return False, "E_UNAUTH"
            written = True
        else:
            return False, f"E_UNKNOWN_OP:{op}"
    return written, "OK" if written else "NO_WRITE"


def select_correlated_obligations(
    failure_scenarios: list[frozenset[str]],
    costs: dict[str, float],
    budget: float,
) -> list[str]:
    """Greedy submodular obligation selector under correlated failure scenarios."""
    uncovered = list(range(len(failure_scenarios)))
    chosen: list[str] = []
    spent = 0.0
    remaining_obs = sorted(costs)
    while remaining_obs and uncovered:
        best_o = None
        best_ratio = -1.0
        for o in remaining_obs:
            if spent + costs[o] > budget:
                continue
            gain = sum(1 for idx in uncovered if o in failure_scenarios[idx])
            ratio = gain / max(costs[o], 1e-9)
            if ratio > best_ratio:
                best_ratio = ratio
                best_o = o
        if best_o is None or best_ratio <= 0:
            break
        chosen.append(best_o)
        spent += costs[best_o]
        remaining_obs.remove(best_o)
        uncovered = [idx for idx in uncovered if best_o not in failure_scenarios[idx]]
    return chosen


def fano_lower_bound_bits(target_entropy_bits: float, workspace_bits: float, n_actions: int) -> float:
    """Information-theoretic lower bound on error probability when workspace < continuation entropy."""
    if n_actions <= 1 or workspace_bits >= target_entropy_bits:
        return 0.0
    import math
    denom = math.log2(n_actions)
    return max(0.0, min(1.0, (target_entropy_bits - workspace_bits - 1.0) / denom))
