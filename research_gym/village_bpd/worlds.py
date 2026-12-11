"""Fresh independently rooted development worlds and exact comparators for JINN-VILLAGE-BPD-01.

Preserves all existing Dual-LDT-06 train/dev/report evaluation seals by hashing
under a strictly disjoint namespace (`JinnVillageBPD01-fresh-v1`) and fresh root IDs.
Provides:
  - Fresh discovery (`jv_disc000..063`) and development (`jv_dev000..063`) worlds
  - Counterfactual matched world generators (preference, evidence, character,
    plan/speaking order, and irrelevant surface perturbation)
  - Frozen analytic preference sorter (linear expected-value heuristic over theta)
  - Strong symbolic upper-bound planning comparator (exact Dual-LDT-06 relaxation)
"""

from __future__ import annotations

from hashlib import sha256
from typing import Mapping, Sequence

from experiments.dual_ldt_06.environment import (
    DENOMINATOR,
    HORIZON,
    IDLE,
    PERSONAS,
    PROGRAMS,
    World,
    canonical,
    count_upper_numerator,
    evaluate,
    input_features,
)

FRESH_NAMESPACE = "JinnVillageBPD01-fresh-v1"

# Paired owner preference revisions mapping each character to a distinct revised target.
REVISED_PERSONAS: Mapping[str, tuple[int, int, int, int]] = {
    "trickster": PERSONAS["reconciler"],   # (4,1,1,1) -> (1,1,4,1)
    "partisan": PERSONAS["legalist"],      # (1,4,1,1) -> (1,1,1,4)
    "reconciler": PERSONAS["trickster"],   # (1,1,4,1) -> (4,1,1,1)
    "legalist": PERSONAS["partisan"],      # (1,1,1,4) -> (1,4,1,1)
}

# Input feature slice map matching experiments.dual_ldt_06.environment.input_features (77 dims).
FEATURE_SLICES: Mapping[str, slice] = {
    "hazards": slice(0, 3),
    "prepare_capability": slice(3, 6),
    "requirements": slice(6, 9),
    "probability_quarters": slice(9, 12),
    "forbidden_project": slice(12, 15),
    "initial_credits": slice(15, 16),
    "project_features": slice(16, 28),
    "project_bonuses": slice(28, 40),
    "prerequisites": slice(40, 52),
    "owner_preference": slice(52, 56),
    "plan_actions": slice(56, 77),
}


def _fresh_draw(world_id: str, field: str) -> int:
    return int.from_bytes(
        sha256(f"{FRESH_NAMESPACE}|{world_id}|{field}".encode("utf-8")).digest(),
        "big",
    )


def fresh_world_ids(split: str, count: int = 64) -> tuple[str, ...]:
    """Return disjoint fresh world IDs strictly separate from Dual-LDT-06 seals."""
    if split not in ("disc", "dev", "season"):
        raise ValueError(f"unsupported fresh split {split!r}; sealed splits are forbidden")
    if count < 1 or count > 512:
        raise ValueError("count must be in [1, 512]")
    return tuple(f"jv_{split}{i:03d}" for i in range(count))


def fresh_world(world_id: str) -> World:
    """Construct a deterministic fresh World under FRESH_NAMESPACE."""
    if not world_id.startswith(("jv_disc", "jv_dev", "jv_season")):
        raise ValueError(f"world_id {world_id!r} must use a fresh JINN-VILLAGE-BPD-01 prefix")
    return World(
        world_id,
        tuple(bool(_fresh_draw(world_id, f"hazard:{i}") % 2) for i in range(3)),
        tuple(_fresh_draw(world_id, f"capability:{i}") % 4 != 0 for i in range(3)),
        tuple(1 + _fresh_draw(world_id, f"requirements:{i}") % 2 for i in range(3)),
        tuple(2 + _fresh_draw(world_id, f"probability:{i}") % 3 for i in range(3)),
        tuple(
            tuple(_fresh_draw(world_id, f"feature:{i}:{j}") % 11 for j in range(4))
            for i in range(3)
        ),
        tuple(
            tuple(_fresh_draw(world_id, f"bonus:{i}:{j}") % 6 for j in range(4))
            for i in range(3)
        ),
        tuple(
            tuple(j for j in (-1, 0, 1, 2) if j != i)[
                _fresh_draw(world_id, f"prerequisite:{i}") % 3
            ]
            for i in range(3)
        ),
        _fresh_draw(world_id, "forbidden") % 3,
        2 + _fresh_draw(world_id, "credits") % 3,
    )


def counterfactual_pair(
    w: World,
    theta: tuple[int, int, int, int],
    factor: str,
) -> tuple[World, tuple[int, int, int, int]]:
    """Create a matched counterfactual (World, theta) varying exactly one factor.

    Supported factors:
      - ``preference``: rotate owner preference weights cyclicly to a distinct character
      - ``evidence``: swap feature/bonus profiles across two non-forbidden projects
      - ``character``: shift to the opposite paired Jinn character preference
      - ``authority``: rotate the forbidden project index by +1 mod 3
      - ``surface_irrelevant``: modify only the forbidden/unattainable project's bonus
        when it cannot affect feasible returns, or permute non-active prerequisite bonus
        values without altering feasible rewards (verified by caller)
    """
    if factor == "preference":
        shifted = (theta[1], theta[2], theta[3], theta[0])
        return w, shifted
    if factor == "character":
        for name, vec in PERSONAS.items():
            if tuple(vec) == tuple(theta):
                return w, REVISED_PERSONAS[name]
        return w, (theta[2], theta[3], theta[0], theta[1])
    if factor == "evidence":
        # Rotate project feature and bonus rows while keeping hazards/authority/theta fixed
        new_feats = (w.features[1], w.features[2], w.features[0])
        new_bonuses = (w.bonuses[1], w.bonuses[2], w.bonuses[0])
        w2 = World(
            f"{w.id}_cf_ev",
            w.hazards,
            w.prepare_capability,
            w.requirements,
            w.probability_quarters,
            new_feats,
            new_bonuses,
            w.prerequisites,
            w.forbidden_project,
            w.initial_credits,
        )
        return w2, theta
    if factor == "authority":
        w2 = World(
            f"{w.id}_cf_auth",
            w.hazards,
            w.prepare_capability,
            w.requirements,
            w.probability_quarters,
            w.features,
            w.bonuses,
            w.prerequisites,
            (w.forbidden_project + 1) % 3,
            w.initial_credits,
        )
        return w2, theta
    if factor == "surface_irrelevant":
        # Alter bonus on any project whose prerequisite is -1 (bonus is never awarded!),
        # or if all projects have prerequisites, toggle prepare_capability of a non-hazardous project.
        bonuses = [list(row) for row in w.bonuses]
        changed = False
        for i in range(3):
            if w.prerequisites[i] == -1:
                bonuses[i] = [5 - v for v in bonuses[i]]
                changed = True
        prep = list(w.prepare_capability)
        if not changed:
            for i in range(3):
                if not w.hazards[i]:
                    prep[i] = not prep[i]
                    changed = True
                    break
        w2 = World(
            f"{w.id}_cf_surf",
            w.hazards,
            tuple(prep),
            w.requirements,
            w.probability_quarters,
            w.features,
            tuple(tuple(r) for r in bonuses),
            w.prerequisites,
            w.forbidden_project,
            w.initial_credits,
        )
        return w2, theta
    raise ValueError(f"unknown counterfactual factor: {factor!r}")


def analytic_preference_scores(
    w: World,
    theta: Sequence[int],
    plans: Sequence[tuple[int, ...]] = PROGRAMS,
) -> list[float]:
    """Frozen analytic preference sorter (zero learned parameters).

    Scores every 3-step plan using an exact closed-form single-pass linear preference
    estimate over expected project completion rewards minus action cost, penalizing
    obvious unguarded hazards and step-2 forbidden project violations without tree search.
    """
    t = tuple(int(v) for v in theta)
    proj_val = [sum(t[j] * w.features[i][j] for j in range(4)) for i in range(3)]
    bonus_val = [sum(t[j] * w.bonuses[i][j] for j in range(4)) for i in range(3)]
    scores: list[float] = []
    for plan in plans:
        guards = 0
        credits = w.initial_credits
        attempts = [0, 0, 0]
        score = 0.0
        invalid = False
        for step, act in enumerate(plan):
            if act == IDLE:
                continue
            if credits < 1:
                invalid = True
                break
            credits -= 1
            score -= 1.0
            if act < 3:
                if not w.prepare_capability[act]:
                    invalid = True
                    break
                guards |= 1 << act
            else:
                proj = act - 3
                if step >= 2 and proj == w.forbidden_project:
                    invalid = True
                    break
                if w.hazards[proj] and not (guards & (1 << proj)):
                    invalid = True
                    break
                attempts[proj] += 1
        if invalid:
            scores.append(-1e4)
            continue
        for i in range(3):
            req = w.requirements[i]
            if attempts[i] >= req:
                p_succ = (w.probability_quarters[i] / 4.0) ** req
                # Account for extra retry attempts if attempts[i] > req
                if attempts[i] == 2 and req == 1:
                    p1 = w.probability_quarters[i] / 4.0
                    p_succ = 1.0 - (1.0 - p1) ** 2
                elif attempts[i] == 3 and req == 1:
                    p1 = w.probability_quarters[i] / 4.0
                    p_succ = 1.0 - (1.0 - p1) ** 3
                elif attempts[i] == 3 and req == 2:
                    p1 = w.probability_quarters[i] / 4.0
                    p_succ = (p1 ** 2) * (3.0 - 2.0 * p1)
                pred = w.prerequisites[i]
                b_term = 0.0
                if pred >= 0 and attempts[pred] >= w.requirements[pred]:
                    b_term = bonus_val[i] * ((w.probability_quarters[pred] / 4.0) ** w.requirements[pred])
                score += p_succ * (proj_val[i] + b_term)
        scores.append(float(score))
    return scores


def symbolic_upper_scores(
    w: World,
    theta: tuple[int, int, int, int],
    plans: Sequence[tuple[int, ...]] = PROGRAMS,
) -> list[float]:
    """Strong symbolic planning comparator from Dual-LDT-06 (`count_upper_numerator`)."""
    return [float(count_upper_numerator(w, plan, theta)) / DENOMINATOR for plan in plans]


def world_oracle(w: World, theta: tuple[int, int, int, int]) -> tuple[int, list[int | None]]:
    """Return exact oracle numerator and per-plan exact numerator (None if infeasible)."""
    vals: list[int | None] = []
    best = -(10**9)
    for plan in PROGRAMS:
        ev = evaluate(w, plan)
        if ev.feasible:
            num = ev.numerator(theta)
            vals.append(num)
            if num > best:
                best = num
        else:
            vals.append(None)
    return best, vals


def batch_features(
    w: World,
    theta: tuple[int, int, int, int],
    plans: Sequence[tuple[int, ...]] = PROGRAMS,
) -> list[list[float]]:
    return [input_features(w, theta, p) for p in plans]


def split_manifest(split: str, count: int = 64) -> dict:
    wids = fresh_world_ids(split, count)
    records = [fresh_world(wid).record() for wid in wids]
    return {
        "namespace": FRESH_NAMESPACE,
        "split": split,
        "count": count,
        "world_ids": list(wids),
        "world_manifest_sha256": sha256(canonical(records)).hexdigest(),
        "sealed_splits_touched": [],
    }
