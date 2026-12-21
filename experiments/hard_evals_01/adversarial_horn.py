"""Adversarial deep-trap Horn DAG generator for RuleLoop depth extrapolation & BPD infusion.

Each adversarial graph at depth ``d`` (``d in {10, 12, 16}``) strictly satisfies:
  1. Valid acyclic Horn DAG in strict topological rule order (compatible with
     ``horn.teacher``, ``horn.search``, ``horn.project``, ``horn.lean_theorem``,
     ``model.encode``, and ``skill_infusion.probe``).
  2. Exactly 3 terminal root rules (the final 3 rules in ``graph.rules``)
     producing ``graph.goal``:
       - Exactly ONE provable live root rule backed by a mixed binary/unary
         derivation of exact depth ``d`` and proof tree size
         ``d + 2 <= T_live <= 2 * d + 1`` (provable within standard cap ``2*d + 1``).
       - Exactly TWO tempting low-arity (unary / near-unary) decoy root rules
         whose unprovable leaf contradiction sits at depth ``d - 1`` (missing
         level-0 axiom).
  3. Mathematical depth-trap invariant verified via symbolic LDT ``horn.project``:
       - After ``d - 1`` bottom-up rounds, BOTH dead decoy roots remain active
         (impossible for any local < (d - 1)-hop mechanism to refute them).
       - After ``d`` rounds, BOTH dead decoy roots are eliminated while the
         live root survives.
  4. Chasing a decoy root down to its dead leaf consumes >= ``d`` expansions,
     mathematically guaranteeing budget exhaustion under cap ``2 * d + 1``.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Set, Tuple

from research_gym.loop_gym import horn


def min_proof_depth(graph: horn.Graph) -> List[float]:
    """Compute exact minimum derivation depth (max edge length to axiom) for each rule."""
    rule_depths: List[float] = []
    atom_best: Dict[int, float] = {}
    for r in graph.rules:
        if not r.premises:
            d = 0.0
        else:
            d = 1.0 + max(atom_best.get(p, math.inf) for p in r.premises)
        rule_depths.append(d)
        if d < atom_best.get(r.head, math.inf):
            atom_best[r.head] = d
    return rule_depths


def _verify_trap_invariants(graph: horn.Graph, depth: int) -> None:
    """Assert every structural & depth-trap invariant on a generated graph."""
    graph.dependencies()
    if len(graph.rules) < 3:
        raise AssertionError("Graph has fewer than 3 rules")
    producers = graph.producers()
    goal_rules = producers.get(graph.goal, [])
    if goal_rules != [len(graph.rules) - 3, len(graph.rules) - 2, len(graph.rules) - 1]:
        raise AssertionError(f"Expected final 3 rules to be sole goal producers, got {goal_rules}")

    sizes = horn.teacher(graph)
    depths = min_proof_depth(graph)
    live_roots = [i for i in goal_rules if math.isfinite(sizes[i])]
    dead_roots = [i for i in goal_rules if not math.isfinite(sizes[i])]
    if len(live_roots) != 1 or len(dead_roots) != 2:
        raise AssertionError(f"Expected 1 live + 2 dead roots, got {len(live_roots)} live / {len(dead_roots)} dead")

    live_idx = live_roots[0]
    t_live = int(sizes[live_idx])
    cap = 2 * depth + 1
    if not (2 * depth - 3 <= t_live <= cap - 1):
        raise AssertionError(f"Live proof size {t_live} outside [{2 * depth - 3}, {cap - 1}]")
    if int(depths[live_idx]) != depth:
        raise AssertionError(f"Expected live root depth {depth}, got {depths[live_idx]}")

    # Symbolic LDT depth-trap check: dead roots must survive d-1 rounds and die at round d
    active_dm1, _ = horn.project(graph, depth - 1)
    active_d, _ = horn.project(graph, depth)
    for bad in dead_roots:
        if bad not in active_dm1:
            raise AssertionError(f"Decoy root {bad} died before round {depth - 1}")
        if bad in active_d:
            raise AssertionError(f"Decoy root {bad} survived round {depth}")
    if live_idx not in active_d:
        raise AssertionError("Live root was eliminated by LDT")


def _choose_extra_merge_levels(rng: random.Random, target_extra: int, max_lv: int) -> Set[int]:
    """Select distinct levels lv in 1..max_lv whose unary aux sizes sum to exactly target_extra.

    Because aux live[lv - 1][1] is a unary chain of proof size ``lv``, making live[lv][0]
    binary with ``(live[lv - 1][0], live[lv - 1][1])`` adds exactly ``lv`` to T_live.
    """
    chosen: Set[int] = set()
    rem = target_extra
    # Randomized greedy partition into distinct integers in [1, max_lv]
    candidates = list(range(1, max_lv + 1))
    for _ in range(200):
        chosen.clear()
        rem = target_extra
        pool = candidates.copy()
        rng.shuffle(pool)
        # Prefer moderate sizes so we get 2-4 mixed binary merges along the spine
        pool.sort(key=lambda x: (x > max(5, max_lv // 2), rng.random()))
        for v in sorted(pool, reverse=True):
            if v <= rem and (rem - v) != v:
                chosen.add(v)
                rem -= v
            if rem == 0:
                return chosen
    # Deterministic greedy fallback (always succeeds since 1+2+...+max_lv >= target_extra)
    chosen.clear()
    rem = target_extra
    for v in range(max_lv, 0, -1):
        if v <= rem:
            chosen.add(v)
            rem -= v
    if rem != 0:
        raise AssertionError(f"Could not partition extra={target_extra} with max_lv={max_lv}")
    return chosen


def generate_adversarial_horn(root: str, depth: int, *, verify: bool = False) -> horn.Graph:
    """Generate one adversarial deep-trap Horn DAG at depth ``d >= 6``."""
    if depth < 6:
        raise ValueError(f"Adversarial deep-trap Horn graphs require depth >= 6, got {depth}")
    rng = random.Random(f"adv-horn-trap-v2/{root}/{depth}")
    width = 6  # 3 live atoms + 3 dead atoms per level, matching standard horn.generate width

    ids = list(range(depth * width + 1))
    rng.shuffle(ids)
    layers = [ids[lv * width : (lv + 1) * width] for lv in range(depth)]
    goal = ids[depth * width]

    live = [layer[:3] for layer in layers]  # live[lv][0] = primary live spine, [1..2] = aux live
    dead = [layer[3:] for layer in layers]  # dead[lv][0] = decoy 1 spine, [1] = decoy 2 spine, [2] = aux dead

    rules: List[horn.Rule] = []

    # Level 0: axiom facts for live[0] ONLY; dead[0] atoms have NO axioms (unprovable leaves!)
    l0_axioms = [horn.Rule(a) for a in live[0]]
    rng.shuffle(l0_axioms)
    rules.extend(l0_axioms)

    # Mix trap styles so no shallow arity-flipping shortcut works:
    #   ~60% arity-decoy (live root binary, decoy 1 unary, decoy 2 unary/binary)
    #   ~40% symmetric-arity (live root unary with binary spine merges, decoys unary/binary)
    live_root_binary = rng.random() < 0.60

    # Target tight live proof tree size T_live in {2*d - 2, 2*d - 1, 2*d} (cap = 2*d + 1).
    # Leaves 1-3 spare expansions if the model picks the live root first, while chasing a
    # decoy subtree at the top immediately consumes >= 3-4 expansions and blows the cap!
    target_t_live = int(rng.choice([2 * depth - 2, 2 * depth - 1, 2 * depth]))
    base_spine_size = depth + 1
    root_branch_extra = 2 if live_root_binary else 0  # live[1][1] has exact size 2
    spine_extra = target_t_live - base_spine_size - root_branch_extra
    merge_levels = _choose_extra_merge_levels(rng, spine_extra, min(depth - 1, max(4, depth - 2)))

    # Intermediate levels lv = 1 .. depth - 1
    for lv in range(1, depth):
        lv_rules: List[horn.Rule] = []

        # 1. Primary live spine live[lv][0]: mixed binary/unary with exact T_live = target_t_live
        if lv in merge_levels:
            pair_spine = [live[lv - 1][0], live[lv - 1][1]]
            rng.shuffle(pair_spine)
            lv_rules.append(horn.Rule(live[lv][0], tuple(pair_spine)))
        else:
            lv_rules.append(horn.Rule(live[lv][0], (live[lv - 1][0],)))

        # Auxiliary live atoms: live[lv][1] stays a pure unary chain of exact proof size (lv + 1)
        # so merge_levels gives exact deterministic control over T_live!
        lv_rules.append(horn.Rule(live[lv][1], (live[lv - 1][1],)))
        if lv == 1:
            lv_rules.append(horn.Rule(live[lv][2], (live[0][2],)))
        else:
            if rng.random() < 0.35:
                pair_l = [live[lv - 1][1], live[lv - 1][2]]
                rng.shuffle(pair_l)
                lv_rules.append(horn.Rule(live[lv][2], tuple(pair_l)))
            else:
                lv_rules.append(horn.Rule(live[lv][2], (live[lv - 1][2],)))

        # Optional dead decoy alternative for live[lv][0] (does not alter live provability, adds internal trap!)
        if lv >= 2 and rng.random() < 0.45:
            lv_rules.append(horn.Rule(live[lv][0], (dead[lv - 1][2],)))

        # 2. Decoy 1 spine dead[lv][0]: pure tempting UNARY chain to unprovable dead[0][0]
        lv_rules.append(horn.Rule(dead[lv][0], (dead[lv - 1][0],)))

        # 3. Decoy 2 spine dead[lv][1]: near-unary tempting chain (mostly unary, occasional live co-premise)
        if lv in (2, depth // 2) and rng.random() < 0.65:
            pair = [dead[lv - 1][1], rng.choice(live[lv - 1])]
            rng.shuffle(pair)
            lv_rules.append(horn.Rule(dead[lv][1], tuple(pair)))
        else:
            lv_rules.append(horn.Rule(dead[lv][1], (dead[lv - 1][1],)))

        # 4. Auxiliary dead atom dead[lv][2]: depends on dead[lv-1][2] (sometimes + live co-premise)
        if rng.random() < 0.40:
            pair = [dead[lv - 1][2], rng.choice(live[lv - 1])]
            rng.shuffle(pair)
            lv_rules.append(horn.Rule(dead[lv][2], tuple(pair)))
        else:
            lv_rules.append(horn.Rule(dead[lv][2], (dead[lv - 1][2],)))

        # Top-of-decoy unary trap branching: at lv == depth - 1 and depth - 2, give decoys a
        # second unary dead producer so chasing either decoy immediately wastes >= 3-4 expansions
        # before the frontier can backtrack!
        if lv >= depth - 2:
            lv_rules.append(horn.Rule(dead[lv][0], (dead[lv - 1][2],)))
            lv_rules.append(horn.Rule(dead[lv][1], (dead[lv - 1][2],)))
        elif lv >= 3 and rng.random() < 0.35:
            target_d = dead[lv][0] if rng.random() < 0.5 else dead[lv][1]
            lv_rules.append(horn.Rule(target_d, (dead[lv - 1][2],)))

        rng.shuffle(lv_rules)
        rules.extend(lv_rules)

    # Level depth: EXACTLY 3 root rules producing goal (1 live + 2 deep decoys), shuffled!
    if live_root_binary:
        live_prems = [live[depth - 1][0], live[1][1]]
        rng.shuffle(live_prems)
        r_live = horn.Rule(goal, tuple(live_prems))
    else:
        r_live = horn.Rule(goal, (live[depth - 1][0],))

    # Decoy root 1: ALWAYS tempting unary depth-(d-1) trap!
    r_decoy1 = horn.Rule(goal, (dead[depth - 1][0],))

    # Decoy root 2: unary (50%) or binary with short live co-premise (50%)
    if rng.random() < 0.50:
        r_decoy2 = horn.Rule(goal, (dead[depth - 1][1],))
    else:
        d2_prems = [dead[depth - 1][1], live[1][2]]
        rng.shuffle(d2_prems)
        r_decoy2 = horn.Rule(goal, tuple(d2_prems))

    root_rules = [r_live, r_decoy1, r_decoy2]
    rng.shuffle(root_rules)
    rules.extend(root_rules)

    graph = horn.Graph(tuple(rules), goal)
    if verify:
        _verify_trap_invariants(graph, depth)
    return graph


def build_adversarial_horn_split(
    namespace: str,
    depth: int,
    count: int,
    seen: Set[str],
    *,
    verify: bool = False,
) -> List[horn.Graph]:
    """Generate ``count`` signature-deduplicated adversarial Horn DAGs disjoint from ``seen``."""
    rows: List[horn.Graph] = []
    for i in range(count):
        for retry in range(1000):
            root = f"{namespace}/d{depth}/{i}/{retry}"
            g = generate_adversarial_horn(root, depth, verify=verify)
            sig = horn.signature(g)
            if sig not in seen:
                seen.add(sig)
                rows.append(g)
                break
        else:
            raise RuntimeError(f"Failed to generate unique adversarial Horn graph for {namespace}/{i}")
    return rows
