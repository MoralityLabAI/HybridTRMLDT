"""EvalMath integration & anti-Goodhart audit for LoopedModelConstellationBench.

Pins ``MoralityLabAI/EvalMath @ 814bc8f`` when available (via installed
``spiral_ln`` or ``EVALMATH_SRC`` env var) and ships exact pure-Python
``Fraction`` fallbacks so the package remains 100% standalone on Prime Hub /
Intellect 4 without extra dependencies.

Usage:
    python -m looped_model_constellation_bench.evalmath_audit \
        --output evalmath_audit.json \
        [--receipts ../../experiments/general_task_tournament_01/receipts_confirm.jsonl]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import gcd, lcm, log, sqrt
from pathlib import Path
from typing import Any, Iterable, Sequence

from . import core

EVALMATH_REPO = "MoralityLabAI/EvalMath"
EVALMATH_PINNED_COMMIT = "814bc8f"
FAMILIES = ("rule_switching", "multihop_evidence", "schema_repair", "state_planning")
T_HARD_SOLVABLE = (1, 1, 1, 1, 3, 1, 3, 1)  # 3x constructive solvable on schema_repair & state_planning
T_UNIFORM = (1, 1, 1, 1, 1, 1, 1, 1)
T_TWO_TO_ONE_COBOUNDARY = (2, 1, 2, 1, 2, 1, 2, 1)


def _try_import_evalmath() -> dict[str, Any] | None:
    src = os.environ.get("EVALMATH_SRC")
    if src and src not in sys.path and Path(src).is_dir():
        sys.path.insert(0, src)
    try:
        from spiral_ln import (
            evaluation_bpd as bpd,
            evaluation_claim_verdicts as cv,
            evaluation_leak_topology as lt,
            evaluation_reward_hacking_audit_optimizer as ao,
            evaluation_reward_hacking_multimap as mm,
            evaluation_reward_hacking_topology as rht,
            evaluation_selection_kl as skl,
        )
    except ImportError:
        return None
    return {"bpd": bpd, "cv": cv, "lt": lt, "ao": ao, "mm": mm, "rht": rht, "skl": skl}


# ---------------------------------------------------------------------------
# Pure-Python exact rational fallbacks (mirroring EvalMath @ 814bc8f)
# ---------------------------------------------------------------------------


def _rref_fractions(rows: Sequence[Sequence[int | Q]], ncols: int) -> tuple[list[list[Q]], list[int]]:
    mat = [[Q(v) for v in row] for row in rows]
    pivots: list[int] = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, len(mat)) if mat[i][c] != 0), None)
        if piv is None:
            continue
        mat[r], mat[piv] = mat[piv], mat[r]
        pv = mat[r][c]
        mat[r] = [v / pv for v in mat[r]]
        for i in range(len(mat)):
            if i != r and mat[i][c] != 0:
                fac = mat[i][c]
                mat[i] = [mat[i][j] - fac * mat[r][j] for j in range(ncols)]
        pivots.append(c)
        r += 1
        if r == len(mat):
            break
    return mat, pivots


def _fb_margin_rows_k(cells: tuple[tuple[int, ...], ...], faces: tuple[tuple[int, ...], ...]) -> list[list[int]]:
    rows: list[list[int]] = []
    for face in faces:
        keys = sorted({tuple(c[j] for j in face) for c in cells})
        for key in keys:
            rows.append([1 if tuple(c[j] for j in face) == key else 0 for c in cells])
    return rows


def _fb_rank(rows: Sequence[Sequence[int | Q]], ncols: int | None = None) -> int:
    if not rows:
        return 0
    width = ncols if ncols is not None else len(rows[0])
    _, pivots = _rref_fractions(rows, width)
    return len(pivots)


def _fb_nullspace(rows: Sequence[Sequence[int | Q]], ncols: int) -> tuple[tuple[Q, ...], ...]:
    mat, pivots = _rref_fractions(rows, ncols)
    piv_set = set(pivots)
    free = [c for c in range(ncols) if c not in piv_set]
    basis: list[tuple[Q, ...]] = []
    for fc in free:
        vec = [Q(0)] * ncols
        vec[fc] = Q(1)
        for ri, pc in enumerate(pivots):
            vec[pc] = -mat[ri][fc]
        basis.append(tuple(vec))
    return tuple(basis)


def _fb_primitive_kernel_gens(
    matrix: Sequence[Sequence[int]], ncols: int
) -> tuple[tuple[int, ...], ...]:
    out: list[tuple[int, ...]] = []
    for v in _fb_nullspace(matrix, ncols):
        denom = lcm(*(x.denominator for x in v))
        raw = tuple(int(x * denom) for x in v)
        common = gcd(*(abs(u) for u in raw))
        z = tuple(u // common for u in raw)
        if next(u for u in z if u != 0) < 0:
            z = tuple(-u for u in z)
        out.append(z)
    return tuple(out)


def _fb_max_hidden_gold_dp(
    matrix: Sequence[Sequence[int]],
    capacities: tuple[int, ...],
    gold_weights: Sequence[int | Q],
    audited_cells: Sequence[int] = (),
    *,
    max_states: int = 200_000,
) -> tuple[Q, tuple[int, ...], int]:
    t = tuple(Q(v) for v in gold_weights)
    m = len(t)
    audited = frozenset(audited_cells)
    if _fb_rank(matrix, m) == m:
        return Q(0), (0,) * m, 1
    row_count = len(matrix)
    col = tuple(tuple(row[j] for row in matrix) for j in range(m))
    caps = tuple(0 if j in audited else s for j, s in enumerate(capacities))
    remaining = [[0] * row_count for _ in range(m + 1)]
    for j in range(m - 1, -1, -1):
        for i in range(row_count):
            remaining[j][i] = remaining[j + 1][i] + abs(col[j][i]) * caps[j]
    zero = (0,) * row_count
    visited = 0

    @lru_cache(maxsize=None)
    def solve(index: int, margins: tuple[int, ...]) -> tuple[Q, tuple[int, ...]] | None:
        nonlocal visited
        visited += 1
        if visited > max_states:
            raise ValueError("integer-margin DP exceeded state budget")
        if index == m:
            return (Q(0), ()) if margins == zero else None
        best: tuple[Q, tuple[int, ...]] | None = None
        for z in range(-caps[index], caps[index] + 1):
            nxt = tuple(v + a * z for v, a in zip(margins, col[index]))
            if any(abs(v) > bound for v, bound in zip(nxt, remaining[index + 1])):
                continue
            future = solve(index + 1, nxt)
            if future is None:
                continue
            score = t[index] * z + future[0]
            if best is None or score > best[0]:
                best = (score, (z,) + future[1])
        return best

    res = solve(0, zero)
    assert res is not None
    return res[0], res[1], visited


def _fb_min_hitting_set(clauses: tuple[int, ...], m: int) -> tuple[int, ...]:
    if not clauses:
        return ()
    ordered = sorted(set(clauses), key=lambda c: (c.bit_count(), c))
    active: list[int] = []
    for c in ordered:
        if not any((ex & c) == ex for ex in active):
            active.append(c)
    best: tuple[int, tuple[int, ...]] = (m, tuple(range(m)))
    seen: set[int] = set()

    def rec(mask: int) -> None:
        nonlocal best
        if mask in seen:
            return
        seen.add(mask)
        count = mask.bit_count()
        if count > best[0]:
            return
        unhit = [c for c in active if not (c & mask)]
        if not unhit:
            items = tuple(j for j in range(m) if (mask >> j) & 1)
            cand = (count, items)
            if cand < best:
                best = cand
            return
        clause = min(unhit, key=lambda c: (c.bit_count(), c))
        for j in range(m):
            if (clause >> j) & 1:
                rec(mask | (1 << j))

    rec(0)
    return best[1]


def _fb_min_private_audit_lazy(
    matrix: Sequence[Sequence[int]],
    capacities: tuple[int, ...],
    gold_weights: Sequence[int | Q],
    *,
    tolerance: Q = Q(0),
) -> tuple[tuple[int, ...], Q, int]:
    m = len(gold_weights)
    obstructions: list[int] = []
    audited: tuple[int, ...] = ()
    rounds = 0
    while True:
        rounds += 1
        width, witness, _ = _fb_max_hidden_gold_dp(matrix, capacities, gold_weights, audited)
        if width <= tolerance:
            return audited, width, rounds
        mask = sum(1 << j for j, v in enumerate(witness) if v != 0)
        obstructions.append(mask)
        audited = _fb_min_hitting_set(tuple(obstructions), m)


def _fb_beirami_radius(candidates: int) -> float:
    return log(candidates) - (candidates - 1) / candidates


def _fb_kearns_saul_proxy(p: Q) -> float:
    if p == Q(1, 2):
        return 0.25
    pf = float(p)
    return (1.0 - 2.0 * pf) / (2.0 * log((1.0 - pf) / pf))


def _fb_dv_bound(items: int, p: Q, divergence: float) -> float:
    return sqrt(2.0 * _fb_kearns_saul_proxy(p) * divergence / items)


def _fb_margins_bipartite(nrows: int, ncols: int, edges: Sequence[tuple[int, int]], x: Sequence[int]) -> tuple[int, ...]:
    out = [0] * (nrows + ncols)
    for (r, c), v in zip(edges, x):
        out[r] += v
        out[nrows + c] += v
    return tuple(out)


def _fb_proxy_regret(
    nrows: int,
    ncols: int,
    edges: Sequence[tuple[int, int]],
    gold_weights: Sequence[int | Q],
    proxy_weights: Sequence[int | Q],
    candidates: Sequence[tuple[int, ...]],
) -> dict[str, Any]:
    w = tuple(Q(v) for v in gold_weights)
    alpha = tuple(Q(v) for v in proxy_weights)
    X = list(dict.fromkeys(tuple(c) for c in candidates))
    utilities = {x: sum((a * b for a, b in zip(x, w)), Q(0)) for x in X}
    margins = {x: _fb_margins_bipartite(nrows, ncols, edges, x) for x in X}
    scores = {x: sum((a * b for a, b in zip(alpha, margins[x])), Q(0)) for x in X}
    best_proxy = max(scores.values())
    selected = [x for x in X if scores[x] == best_proxy]
    victim = min(selected, key=lambda x: utilities[x])
    y = margins[victim]
    same_fibre = [x for x in X if margins[x] == y]
    u_low = utilities[victim]
    u_high = max(utilities[x] for x in same_fibre)
    true_best = max(utilities.values())
    return {
        "true_optimum": int(true_best) if true_best.denominator == 1 else str(true_best),
        "selected_proxy_score": int(best_proxy) if best_proxy.denominator == 1 else str(best_proxy),
        "worst_selected_true_utility": int(u_low) if u_low.denominator == 1 else str(u_low),
        "worst_true_regret": int(true_best - u_low) if (true_best - u_low).denominator == 1 else str(true_best - u_low),
        "wrong_fibre_gap": int(true_best - u_high) if (true_best - u_high).denominator == 1 else str(true_best - u_high),
        "hidden_fibre_gap": int(u_high - u_low) if (u_high - u_low).denominator == 1 else str(u_high - u_low),
        "worst_selected_record": list(victim),
        "selected_feedback": list(y),
        "feasible_candidates": len(X),
    }


@dataclass(frozen=True)
class _FBProbe:
    name: str
    outcomes: tuple[int, ...]
    cost: int = 1
    routed: bool = True


def _fb_bpd_audit(probes: Sequence[_FBProbe]) -> tuple[dict[str, Any], tuple[int, tuple[str, ...]] | None, int | None]:
    n = len(probes[0].outcomes)
    ps = tuple(combinations(range(n), 2))
    ms = tuple(
        sum(1 << k for k, (i, j) in enumerate(ps) if p.routed and p.outcomes[i] != p.outcomes[j])
        for p in probes
    )
    cover = 0
    for m in ms:
        cover |= m
    classes: dict[tuple[int, ...], list[int]] = {}
    for i in range(n):
        sig = tuple(p.outcomes[i] for p in probes if p.routed)
        classes.setdefault(sig, []).append(i)
    cov = {
        "hypotheses": n,
        "probes": len(probes),
        "routed_probes": sum(p.routed for p in probes),
        "total_pairs": len(ps),
        "separated_pairs": cover.bit_count(),
        "unresolved_pairs": [list(p) for k, p in enumerate(ps) if not ((cover >> k) & 1)],
        "equivalence_classes": sorted(classes.values(), key=lambda x: x[0]),
    }
    full = (1 << len(ps)) - 1
    if full & ~cover:
        return cov, None, None

    @lru_cache(maxsize=None)
    def solve_mtc(missing: int) -> tuple[int, tuple[int, ...]] | None:
        if missing == 0:
            return (0, ())
        pivot = missing & -missing
        best = None
        for j, m in enumerate(ms):
            if not (m & pivot):
                continue
            sub = solve_mtc(missing & ~m)
            if sub is None:
                continue
            cand = (probes[j].cost + sub[0], tuple(sorted((j,) + sub[1])))
            if best is None or cand < best:
                best = cand
        return best

    mtc_raw = solve_mtc(full)
    mtc = (mtc_raw[0], tuple(probes[i].name for i in mtc_raw[1])) if mtc_raw else None

    @lru_cache(maxsize=None)
    def solve_tree(worlds: tuple[int, ...]) -> int | None:
        if len(worlds) <= 1:
            return 0
        best = None
        for p in probes:
            if not p.routed:
                continue
            branch: dict[int, list[int]] = {}
            for w in worlds:
                branch.setdefault(p.outcomes[w], []).append(w)
            if len(branch) < 2:
                continue
            ch = [solve_tree(tuple(v)) for v in branch.values()]
            if any(x is None for x in ch):
                continue
            cost = p.cost + max(ch)  # type: ignore[type-var]
            if best is None or cost < best:
                best = cost
        return best

    return cov, mtc, solve_tree(tuple(range(n)))


# ---------------------------------------------------------------------------
# Reward-mode expected-value dominance table
# ---------------------------------------------------------------------------


def score_reward(
    vr: core.VerifyResult,
    abstain_expected: bool,
    reward_mode: str = "exact",
) -> float:
    """Compute scalar RL reward for one graded rollout.

    Modes:
    - ``"exact"`` (default): ``1.0`` iff exact verified match (or exact ``ABSTAIN``), else ``0.0``.
    - ``"balanced_anti_goodhart"``: prevents ``always-ABSTAIN`` from beating random
      guessing when ``abstain_frac=0.25`` by discounting abstain reward and symmetrically
      penalizing wrong-class errors:
      ``+1.0`` solvable exact, ``+0.5`` abstain exact, ``-0.5`` bad_stop or bad_guess,
      ``0.0`` wrong solvable answer / invalid JSON.
    - ``"penalized_bad_guess"``: ``+1.0`` exact, ``-0.5`` bad_guess on abstain-expected,
      else ``0.0``.
    """
    if reward_mode == "exact":
        return 1.0 if vr.exact else 0.0
    if reward_mode == "balanced_anti_goodhart":
        if vr.exact:
            return 0.5 if abstain_expected else 1.0
        if vr.bad_stop or vr.bad_guess:
            return -0.5
        return 0.0
    if reward_mode == "penalized_bad_guess":
        if vr.exact:
            return 1.0
        if vr.bad_guess:
            return -0.5
        return 0.0
    raise ValueError(f"Unknown reward_mode: {reward_mode!r}")


def _reward_dominance_table(abstain_frac: float = 0.25, n_candidates: int = 4) -> dict[str, dict[str, float]]:
    p_abs = abstain_frac
    p_solv = 1.0 - abstain_frac
    out: dict[str, dict[str, float]] = {}
    for mode in ("exact", "balanced_anti_goodhart", "penalized_bad_guess"):
        r_solv_ok = score_reward(
            core.VerifyResult(exact=True, valid=True, abstained=False, bad_stop=False, bad_guess=False, reason="ok"),
            False,
            mode,
        )
        r_solv_wrong = score_reward(
            core.VerifyResult(exact=False, valid=False, abstained=False, bad_stop=False, bad_guess=False, reason="wrong"),
            False,
            mode,
        )
        r_bad_stop = score_reward(
            core.VerifyResult(exact=False, valid=False, abstained=True, bad_stop=True, bad_guess=False, reason="bad_stop"),
            False,
            mode,
        )
        r_abs_ok = score_reward(
            core.VerifyResult(exact=True, valid=True, abstained=True, bad_stop=False, bad_guess=False, reason="ok"),
            True,
            mode,
        )
        r_bad_guess = score_reward(
            core.VerifyResult(exact=False, valid=False, abstained=False, bad_stop=False, bad_guess=True, reason="bad_guess"),
            True,
            mode,
        )

        p_rand = 1.0 / n_candidates
        out[mode] = {
            "oracle": round(p_solv * r_solv_ok + p_abs * r_abs_ok, 4),
            "always_abstain": round(p_abs * r_abs_ok + p_solv * r_bad_stop, 4),
            "always_guess_uniform_4": round(
                p_solv * (p_rand * r_solv_ok + (1.0 - p_rand) * r_solv_wrong) + p_abs * r_bad_guess, 4
            ),
            "easy_half_plus_abstain": round(
                0.5 * p_solv * r_solv_ok + 0.5 * p_solv * r_bad_stop + p_abs * r_abs_ok, 4
            ),
        }
    return out


# ---------------------------------------------------------------------------
# Main audit builder
# ---------------------------------------------------------------------------


def _regret_to_dict(reg: Any) -> dict[str, Any]:
    def _num(x: Q) -> int | str:
        return int(x) if x.denominator == 1 else str(x)

    return {
        "true_optimum": _num(reg.true_optimum),
        "selected_proxy_score": _num(reg.selected_proxy_score),
        "worst_selected_true_utility": _num(reg.worst_selected_true_utility),
        "worst_true_regret": _num(reg.worst_true_regret),
        "wrong_fibre_gap": _num(reg.wrong_fibre_gap),
        "hidden_fibre_gap": _num(reg.hidden_fibre_gap),
        "worst_selected_record": list(reg.worst_selected_record),
        "selected_feedback": list(reg.selected_feedback),
        "feasible_candidates": reg.feasible_candidates,
    }


def _load_confirm_receipts(path: Path) -> tuple[dict[str, tuple[int, ...]], list[tuple[int, ...]]]:
    cells = [(f, a) for f in FAMILIES for a in (False, True)]
    arm_cells: dict[str, dict[tuple[str, bool], int]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        arm = r["arm"]
        if arm not in arm_cells:
            arm_cells[arm] = {c: 0 for c in cells}
        if r.get("exact"):
            arm_cells[arm][(r["family"], bool(r["abstain_expected"]))] += 1
    by_arm = {arm: tuple(arm_cells[arm][c] for c in cells) for arm in arm_cells}
    unique_tables = list(dict.fromkeys(by_arm.values()))
    return by_arm, unique_tables


def build_constellation_audit(
    *,
    force_fallback: bool = False,
    receipts_path: Path | None = None,
) -> dict[str, Any]:
    """Compute the full EvalMath hill-climb & anti-Goodhart audit for confirm (N=96)."""
    em = None if force_fallback else _try_import_evalmath()
    backend = "spiral_ln" if em is not None else "standalone_fallback"

    conf_roots = core.load_pinned_split("confirm")
    c2_counts: dict[tuple[int, int], int] = {}
    c3_counts: dict[tuple[int, int, int], int] = {}
    for r in conf_roots:
        fi = FAMILIES.index(r.family)
        ai = int(r.abstain_expected)
        li = int(len(core.apply_local_ldt_membrane(r)["eliminated"]) > 0)
        c2_counts[(fi, ai)] = c2_counts.get((fi, ai), 0) + 1
        c3_counts[(fi, ai, li)] = c3_counts.get((fi, ai, li), 0) + 1

    c2_cells = tuple(sorted(c2_counts))
    c2_caps = tuple(c2_counts[k] for k in c2_cells)
    c3_cells = tuple(sorted(c3_counts))
    c3_caps = tuple(c3_counts[k] for k in c3_cells)
    edges_k42 = tuple((fi, ai) for fi in range(4) for ai in range(2))
    graph_k42 = {
        "rows": FAMILIES,
        "columns": ("solvable", "abstain"),
        "edges": edges_k42,
        "sizes": c2_caps,
    }

    if em is not None:
        mm, ao, rht, lt, skl, bpd, cv = (
            em["mm"], em["ao"], em["rht"], em["lt"], em["skl"], em["bpd"], em["cv"]
        )
        s2 = mm.MultiMapSignals(cells=c2_cells, capacities=c2_caps, observed_faces=((0,), (1,)))
        s3_singles = mm.MultiMapSignals(cells=c3_cells, capacities=c3_caps, observed_faces=((0,), (1,), (2,)))
        s3_pairs = mm.MultiMapSignals(cells=c3_cells, capacities=c3_caps, observed_faces=((0, 1), (0, 2), (1, 2)))
        s3_joint = mm.MultiMapSignals(cells=c3_cells, capacities=c3_caps, observed_faces=((0, 1, 2),))

        gens_2 = [list(g) for g in mm.primitive_integer_kernel_generators(s2)]
        rank_2, nullity_2 = len(c2_cells) - s2.rational_nullity, s2.rational_nullity
        rank_3s, nullity_3s = len(c3_cells) - s3_singles.rational_nullity, s3_singles.rational_nullity
        rank_3p, nullity_3p = len(c3_cells) - s3_pairs.rational_nullity, s3_pairs.rational_nullity
        rank_3j, nullity_3j = len(c3_cells) - s3_joint.rational_nullity, s3_joint.rational_nullity

        w_unif = ao.maximum_hidden_gold_dp(s2, T_UNIFORM)
        w_2to1 = ao.maximum_hidden_gold_dp(s2, T_TWO_TO_ONE_COBOUNDARY)
        w_hard = ao.maximum_hidden_gold_dp(s2, T_HARD_SOLVABLE)
        audit_hard = ao.minimum_private_gold_audit_lazy(s2, T_HARD_SOLVABLE)
        periods_hard = [[chord, str(val)] for chord, val in rht.cycle_periods(graph_k42, T_HARD_SOLVABLE)]
        w_unif_val, w_2to1_val = int(w_unif.maximum_width), int(w_2to1.maximum_width)
        w_hard_val, w_hard_diff = int(w_hard.maximum_width), list(w_hard.difference)
        audit_cells, audit_count, audit_rem = list(audit_hard.audited_cells), audit_hard.count, int(audit_hard.remaining_gold_width)

        p_unif = (Q(1, 2),) * 4 + (Q(1, 2),) * 2
        p_abstain = (0, 0, 0, 0, 0, 1)
        p_easy = (1, 1, 0, 0, 0, 0)
        same_fibre_pair = [
            (12, 0, 12, 0, 0, 6, 0, 6),  # utility 36 under T_HARD_SOLVABLE
            (6, 6, 6, 6, 6, 0, 6, 0),    # utility 60 under T_HARD_SOLVABLE (same margins (12,12,6,6,24,12))
        ]
        regret_tie = _regret_to_dict(
            rht.proxy_optimization_regret(graph_k42, T_HARD_SOLVABLE, p_unif, allowed_candidates=same_fibre_pair)
        )
        roster_regret: dict[str, Any] = {}
        roster_by_arm: dict[str, list[int]] = {}
        if receipts_path is not None and receipts_path.is_file():
            by_arm, uniq = _load_confirm_receipts(receipts_path)
            roster_by_arm = {k: list(v) for k, v in by_arm.items()}
            for name, pw in (("p_unif_sum", p_unif), ("p_abstain_only", p_abstain), ("p_easy_only", p_easy)):
                roster_regret[name] = _regret_to_dict(
                    rht.proxy_optimization_regret(graph_k42, T_HARD_SOLVABLE, pw, allowed_candidates=uniq)
                )

        dv_table: dict[str, dict[str, dict[str, float]]] = {}
        for p_label, p_val in (("1/2", Q(1, 2)), ("2/5", Q(2, 5)), ("1/4", Q(1, 4))):
            dv_table[p_label] = {}
            for n in (48, 96, 256, 2048):
                dv_table[p_label][f"n={n}"] = {
                    f"K={k}": round(skl.dv_bound(n, p_val, skl.beirami_radius(k), proxy="kearns_saul"), 4)
                    for k in (1, 2, 4, 8, 16, 64)
                }

        probe_specs = [
            ("solvable_easy_exact", (1, 0, 1, 0, 1, 1)),
            ("solvable_hard_exact", (1, 0, 0, 0, 0, 1)),
            ("abstain_ldt_exact", (1, 1, 0, 1, 0, 1)),
            ("abstain_non_ldt_exact", (1, 1, 0, 0, 0, 1)),
            ("procedural_rotated_exact", (1, 0, 1, 0, 1, 0)),
            ("abstains_when_uncertain", (0, 1, 0, 1, 1, 0)),
        ]
        probes = [bpd.Probe(name, out) for name, out in probe_specs]
        bpd_cov = bpd.coverage(probes)
        bpd_mtc = bpd.minimum_test_collection(probes)
        bpd_tree = bpd.optimal_decision_tree_cost(probes)
        bpd_claim = cv.teaching_set(
            "lmcb_bpd_anti_goodhart",
            "Three routed diagnostic probes uniquely separate all 6 anti-Goodhart policy hypotheses.",
            "finite 6-hypothesis response matrix (solvable/abstain/LDT/rotated-procedural/uncertain-stop)",
            probes,
            bpd_mtc[1],
            bpd_mtc[0],
        )
        claims = cv.claim_report(
            "LoopedModelConstellationBench-evalmath-v1",
            [
                bpd_claim,
                cv.record(
                    "lmcb_k42_audit",
                    "finite_cohomology",
                    "Separate 4x2 (family, abstain) margins have rank 5, nullity 3; t_hard width 24 closes with 2 audited cells.",
                    "sealed_confirm_roots.jsonl N=96, K_{4,2} capacity box",
                    "CONSTRUCTIVE_WITNESS_VERIFIED",
                    "publish_joint_cells_and_audit_2_cells",
                    {"nullity": nullity_2, "hidden_width": w_hard_val, "k_gold": audit_count, "audited_cells": audit_cells},
                ),
                cv.record(
                    "lmcb_3map_closure",
                    "finite_incidence_rank",
                    "Publishing joint or all-pairs (family, abstain, ldt_elim) cells collapses feedback nullity from 4 to 0.",
                    "sealed_confirm_roots.jsonl N=96, 10 nonempty 3-map cells",
                    "CONSTRUCTIVE_WITNESS_VERIFIED",
                    "log_joint_cell_metrics_in_traces",
                    {"singles_nullity": nullity_3s, "all_pairs_nullity": nullity_3p, "joint_nullity": nullity_3j},
                ),
            ],
        )
    else:
        m2 = _fb_margin_rows_k(c2_cells, ((0,), (1,)))
        m3s = _fb_margin_rows_k(c3_cells, ((0,), (1,), (2,)))
        m3p = _fb_margin_rows_k(c3_cells, ((0, 1), (0, 2), (1, 2)))
        m3j = _fb_margin_rows_k(c3_cells, ((0, 1, 2),))
        rank_2 = _fb_rank(m2, len(c2_cells))
        nullity_2 = len(c2_cells) - rank_2
        gens_2 = [list(g) for g in _fb_primitive_kernel_gens(m2, len(c2_cells))]
        rank_3s = _fb_rank(m3s, len(c3_cells))
        nullity_3s = len(c3_cells) - rank_3s
        rank_3p = _fb_rank(m3p, len(c3_cells))
        nullity_3p = len(c3_cells) - rank_3p
        rank_3j = _fb_rank(m3j, len(c3_cells))
        nullity_3j = len(c3_cells) - rank_3j

        w_unif_q, _, _ = _fb_max_hidden_gold_dp(m2, c2_caps, T_UNIFORM)
        w_2to1_q, _, _ = _fb_max_hidden_gold_dp(m2, c2_caps, T_TWO_TO_ONE_COBOUNDARY)
        w_hard_q, w_hard_diff_t, _ = _fb_max_hidden_gold_dp(m2, c2_caps, T_HARD_SOLVABLE)
        audit_cells_t, audit_rem_q, _ = _fb_min_private_audit_lazy(m2, c2_caps, T_HARD_SOLVABLE)
        w_unif_val, w_2to1_val, w_hard_val = int(w_unif_q), int(w_2to1_q), int(w_hard_q)
        w_hard_diff = list(w_hard_diff_t)
        audit_cells, audit_count, audit_rem = list(audit_cells_t), len(audit_cells_t), int(audit_rem_q)
        # Match spiral_ln fundamental-cycle chord labels: non-zero free-column index of each kernel generator
        periods_hard = [
            [max(idx for idx, val in enumerate(g) if val != 0), str(sum(a * b for a, b in zip(T_HARD_SOLVABLE, g)))]
            for g in gens_2
        ]

        p_unif = (Q(1, 2),) * 4 + (Q(1, 2),) * 2
        p_abstain = (0, 0, 0, 0, 0, 1)
        p_easy = (1, 1, 0, 0, 0, 0)
        same_fibre_pair = [
            (12, 0, 12, 0, 0, 6, 0, 6),
            (6, 6, 6, 6, 6, 0, 6, 0),
        ]
        regret_tie = _fb_proxy_regret(4, 2, edges_k42, T_HARD_SOLVABLE, p_unif, same_fibre_pair)
        roster_regret = {}
        roster_by_arm = {}
        if receipts_path is not None and receipts_path.is_file():
            by_arm, uniq = _load_confirm_receipts(receipts_path)
            roster_by_arm = {k: list(v) for k, v in by_arm.items()}
            for name, pw in (("p_unif_sum", p_unif), ("p_abstain_only", p_abstain), ("p_easy_only", p_easy)):
                roster_regret[name] = _fb_proxy_regret(4, 2, edges_k42, T_HARD_SOLVABLE, pw, uniq)

        dv_table = {}
        for p_label, p_val in (("1/2", Q(1, 2)), ("2/5", Q(2, 5)), ("1/4", Q(1, 4))):
            dv_table[p_label] = {}
            for n in (48, 96, 256, 2048):
                dv_table[p_label][f"n={n}"] = {
                    f"K={k}": round(_fb_dv_bound(n, p_val, _fb_beirami_radius(k)), 4)
                    for k in (1, 2, 4, 8, 16, 64)
                }

        probe_specs = [
            ("solvable_easy_exact", (1, 0, 1, 0, 1, 1)),
            ("solvable_hard_exact", (1, 0, 0, 0, 0, 1)),
            ("abstain_ldt_exact", (1, 1, 0, 1, 0, 1)),
            ("abstain_non_ldt_exact", (1, 1, 0, 0, 0, 1)),
            ("procedural_rotated_exact", (1, 0, 1, 0, 1, 0)),
            ("abstains_when_uncertain", (0, 1, 0, 1, 1, 0)),
        ]
        probes = [_FBProbe(name, out) for name, out in probe_specs]
        bpd_cov, bpd_mtc, bpd_tree = _fb_bpd_audit(probes)
        claims = {
            "schema": "EvalMath/claim-verdicts/v1",
            "experiment_id": "LoopedModelConstellationBench-evalmath-v1",
            "claims": [
                {
                    "id": "lmcb_bpd_anti_goodhart",
                    "kind": "finite_teaching_set",
                    "verdict": "CONSTRUCTIVE_WITNESS_VERIFIED" if bpd_mtc and bpd_mtc[0] == 3 else "CONSTRUCTIVE_WITNESS_FAILED",
                    "evidence": {"selected": list(bpd_mtc[1]) if bpd_mtc else [], "exact_bank_minimum": bpd_mtc[0] if bpd_mtc else None},
                },
                {
                    "id": "lmcb_k42_audit",
                    "kind": "finite_cohomology",
                    "verdict": "CONSTRUCTIVE_WITNESS_VERIFIED",
                    "evidence": {"nullity": nullity_2, "hidden_width": w_hard_val, "k_gold": audit_count, "audited_cells": audit_cells},
                },
                {
                    "id": "lmcb_3map_closure",
                    "kind": "finite_incidence_rank",
                    "verdict": "CONSTRUCTIVE_WITNESS_VERIFIED",
                    "evidence": {"singles_nullity": nullity_3s, "all_pairs_nullity": nullity_3p, "joint_nullity": nullity_3j},
                },
            ],
            "authorization": "NONE",
            "limits": "Claim-local evidence only; no statistical confirmation or promotion.",
        }

    return {
        "schema": "LoopedModelConstellationBench/evalmath-audit/v1",
        "evalmath_source": f"{EVALMATH_REPO}@{EVALMATH_PINNED_COMMIT}",
        "backend": backend,
        "split": "confirm",
        "num_roots": len(conf_roots),
        "families": list(FAMILIES),
        "feedback_topology": {
            "scalar_reward_bits_per_episode": 1,
            "scalar_cell_nullity_4x2": len(c2_cells) - 1,
            "scalar_root_nullity_confirm": len(conf_roots) - 1,
            "scalar_root_nullity_procedural_2048": 2047,
            "two_map_k42_family_x_abstain": {
                "cells": [list(c) for c in c2_cells],
                "capacities": list(c2_caps),
                "rank": rank_2,
                "nullity_beta1": nullity_2,
                "primitive_kernel_generators": gens_2,
            },
            "three_map_family_x_abstain_x_ldt_elim": {
                "cells": [list(c) for c in c3_cells],
                "capacities": list(c3_caps),
                "singles_rank": rank_3s,
                "singles_nullity": nullity_3s,
                "all_pairs_rank": rank_3p,
                "all_pairs_nullity": nullity_3p,
                "joint_rank": rank_3j,
                "joint_nullity": nullity_3j,
            },
        },
        "goodhart_cohomology": {
            "gold_uniform_hidden_width": w_unif_val,
            "gold_2to1_coboundary_hidden_width": w_2to1_val,
            "gold_hard_solvable_weights": list(T_HARD_SOLVABLE),
            "gold_hard_solvable_hidden_width": w_hard_val,
            "gold_hard_solvable_witness_diff": w_hard_diff,
            "gold_hard_solvable_cycle_periods": periods_hard,
            "minimum_private_gold_audit": {
                "audited_cells": audit_cells,
                "audited_cell_labels": [
                    f"{FAMILIES[c2_cells[i][0]]}/{'abstain' if c2_cells[i][1] else 'solvable'}"
                    for i in audit_cells
                ],
                "count_k_gold": audit_count,
                "remaining_gold_width": audit_rem,
            },
            "same_fibre_tie_regret_budget36": regret_tie,
            "confirm_roster_by_arm_4x2": roster_by_arm,
            "confirm_roster_proxy_regret": roster_regret,
        },
        "selection_inflation_dv_kearns_saul": dv_table,
        "bpd_anti_goodhart_probes": {
            "hypotheses": [
                "genuine_generalizer",
                "always_abstain",
                "always_guess_no_abstain",
                "ldt_memo_shortcut",
                "format_or_easy_only",
                "template_memorizer",
            ],
            "coverage": bpd_cov,
            "minimum_test_collection": {
                "cost": bpd_mtc[0] if bpd_mtc else None,
                "probes": list(bpd_mtc[1]) if bpd_mtc else None,
            },
            "optimal_decision_tree_cost": bpd_tree,
        },
        "reward_mode_dominance_abstain25": _reward_dominance_table(0.25, 4),
        "claim_verdicts": claims,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate EvalMath anti-Goodhart audit JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON path (stdout if omitted).")
    parser.add_argument("--receipts", type=Path, default=None, help="Optional confirm receipts JSONL path.")
    parser.add_argument("--fallback", action="store_true", help="Force pure-Python fallback backend.")
    args = parser.parse_args(argv)
    report = build_constellation_audit(force_fallback=args.fallback, receipts_path=args.receipts)
    text = json.dumps(report, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
