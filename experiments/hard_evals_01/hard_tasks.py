"""Adversarial zero-shot OOD stress task families for trm_skill_gym.

All four stress families adhere strictly to the canonical ``tasks.py`` tensor
contract (``[N=16, FC=24, G=8, A=8]``) and are verified by the unmodified
host-owned ``tasks.verify``, ``tasks.exact``, and ``tasks.certify`` functions
without mutating ``research_gym/trm_skill_gym/tasks.py``.

Families:
  1. ``deduction_adv_h12`` (skill: ``deduction``)
     Depth 10-12 causal dominance chains with a shallow false-positive decoy
     branch and inverted local tail hints.
  2. ``repair_multi_island_dense`` (skill: ``repair``)
     Connected dense bipartite graph (p ~= 0.65) with 2-3 simultaneously
     disconnected flipped conflict islands and a unique minimum flip set.
  3. ``retrieval_deep_confounder`` (skill: ``retrieval``)
     Depth 6-8 prerequisite DAG buried inside high-degree reverse-bridged
     structural distractors whose lexical features mimic real ancestors.
  4. ``stopping_horizon12_trap`` (skill: ``stopping``)
     Extended horizon 10-12 exact-Bellman optimal-stopping instances where
     early local-peak decoys (optimal at b=2 and b=4) lose to a late optimum.
"""
from __future__ import annotations

from collections import deque
from typing import Dict, List, Tuple

import numpy as np
import torch

from research_gym.trm_skill_gym import tasks as T

HARD_FAMILIES: Dict[str, str] = {
    "deduction": "deduction_adv_h12",
    "repair": "repair_multi_island_dense",
    "retrieval": "retrieval_deep_confounder",
    "stopping": "stopping_horizon12_trap",
}

# Disjoint root range for stress evaluation (outside train/dev_eval/frozen_eval).
STRESS_ROOT_OFFSET = 2_000_000


def _rng(skill: str, family: str, root: int) -> np.random.Generator:
    key = sum((i + 1) * ord(c) for i, c in enumerate(f"hard_evals_01/{skill}/{family}"))
    return np.random.default_rng([int(root), key])


def _dag_longest_path_edges(rel: np.ndarray) -> Tuple[int, np.ndarray]:
    """Return (max_edges, per_node_depth) for a DAG where rel[i, j] == 1 means j -> i."""
    n = rel.shape[0]
    indeg = (rel > 0).sum(axis=1).astype(np.int64)
    depth = np.zeros(n, dtype=np.int64)
    q = deque(int(i) for i in range(n) if indeg[i] == 0)
    visited = 0
    while q:
        u = q.popleft()
        visited += 1
        for v in np.nonzero(rel[:, u] > 0)[0]:
            v = int(v)
            if depth[u] + 1 > depth[v]:
                depth[v] = depth[u] + 1
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if visited != n:
        raise AssertionError("Graph contains a cycle")
    return int(depth.max()) if n else 0, depth


def _dag_kernel(rel: np.ndarray) -> np.ndarray:
    """Compute the unique kernel (alive nodes) of a dominance DAG in topological order."""
    n = rel.shape[0]
    indeg = (rel > 0).sum(axis=1).astype(np.int64)
    q = deque(int(i) for i in range(n) if indeg[i] == 0)
    order: List[int] = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in np.nonzero(rel[:, u] > 0)[0]:
            v = int(v)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        raise AssertionError("Dominance graph must be acyclic")
    alive = np.zeros(n, dtype=bool)
    for i in order:
        doms = np.nonzero(rel[i] > 0)[0]
        alive[i] = not any(alive[j] for j in doms)
    return alive


def _gen_deduction_adv_h12(rng: np.random.Generator) -> T.Instance:
    """Depth 10-12 dominance chain + shallow false-positive decoy branch."""
    n = T.N  # 16
    # Chain length L in {10, 11, 12} nodes -> L-1 edges; confluence node adds 1 edge -> max depth L in [10, 12].
    chain_len = int(rng.integers(10, 13))
    m_decoy = n - chain_len  # 4, 5, or 6 decoy/confluence nodes

    # Build in canonical topological indices first, then randomly permute slots.
    # Slots 0..chain_len-1: main parity chain c_0 -> c_1 -> ... -> c_{L-1}
    # Slots chain_len..n-1: decoy source d_0 -> dead d_1, plus deep confluence traps
    rel_canon = np.zeros((n, n), dtype=np.float32)
    for t in range(1, chain_len):
        rel_canon[t, t - 1] = 1.0  # c_{t-1} dominates c_t

    d0 = chain_len          # shallow decoy source (alive=True)
    d1 = chain_len + 1      # shallow dead decoy (alive=False, dominated by d0)
    rel_canon[d1, d0] = 1.0

    # Dead decoy d1 sends non-blocking decoy edges into the deep chain tail (does not alter parity
    # because alive[d1] == False, creating shallow local false-positive/false-negative confusion).
    rel_canon[chain_len - 2, d1] = 1.0
    rel_canon[chain_len - 3, d1] = 1.0

    # Confluence trap node d2: dominated by dead d1 AND deep tail c_{L-1} -> exact depth == chain_len in [10, 12].
    d2 = chain_len + 2
    rel_canon[d2, chain_len - 1] = 1.0
    rel_canon[d2, d1] = 1.0

    # Extra decoy/confluence nodes depending on m_decoy in {4, 5, 6}
    if m_decoy >= 4:
        d3 = chain_len + 3
        # Secondary deep confluence tied to c_{L-2} and dead d1
        rel_canon[d3, chain_len - 2] = 1.0
        rel_canon[d3, d1] = 1.0
    if m_decoy >= 5:
        d4 = chain_len + 4
        # Another dead decoy off d0 feeding into c_{L-1} and d2 (still alive[d4] == False)
        rel_canon[d4, d0] = 1.0
        rel_canon[chain_len - 1, d4] = 1.0
        rel_canon[d2, d4] = 1.0
    if m_decoy >= 6:
        d5 = chain_len + 5
        # Deep sibling branch off c_{L-3} and dead d1
        rel_canon[d5, chain_len - 3] = 1.0
        rel_canon[d5, d1] = 1.0

    # Random slot permutation so position never encodes depth
    perm = rng.permutation(n)
    rel = rel_canon[np.ix_(perm, perm)]

    max_depth, depths = _dag_longest_path_edges(rel)
    if not (10 <= max_depth <= 12):
        raise AssertionError(f"Expected depth in [10, 12], got {max_depth}")
    alive = _dag_kernel(rel)

    # Local prior feature: standard weak correlation on shallow nodes, adversarially flipped on deep tail (>= 6)
    prior_mean = np.where(
        depths >= 6,
        np.where(alive, 0.42, 0.58),
        np.where(alive, 0.55, 0.45),
    )
    inst = T._empty()
    inst.mask[:n] = 1.0
    inst.rel[:n, :n] = rel
    inst.label[:n] = alive.astype(np.float32)
    inst.cand[:n, 0] = np.clip(rng.normal(prior_mean, 0.22), 0.0, 1.0)
    inst.cand[:n, 1] = rel.sum(1) / 3.0
    inst.cand[:n, 2] = rel.sum(0) / 3.0
    inst.cand[:n, 3] = (rel.sum(1) == 0).astype(np.float32)
    inst.cand[:n, 4:12] = rng.normal(0.0, 1.0, (n, 8))
    inst.glob[0] = n / T.N
    return inst


def _connected_components(adj: np.ndarray, nodes: List[int]) -> int:
    """Count connected components in the induced subgraph on ``nodes``."""
    node_set = set(nodes)
    seen = set()
    comps = 0
    for start in nodes:
        if start in seen:
            continue
        comps += 1
        q = deque([start])
        seen.add(start)
        while q:
            u = q.popleft()
            for v in np.nonzero(adj[u] > 0)[0]:
                v = int(v)
                if v in node_set and v not in seen:
                    seen.add(v)
                    q.append(v)
    return comps


def _gen_repair_multi_island_dense(rng: np.random.Generator) -> T.Instance:
    """Dense connected bipartite graph (p ~= 0.65) with 2-3 disconnected flipped islands."""
    n = T.N  # 16
    half = n // 2  # 8 per bipartition side
    perm = rng.permutation(n)
    part_a = perm[:half].tolist()
    part_b = perm[half:].tolist()
    col = np.zeros(n, dtype=np.int64)
    col[part_b] = 1

    # Choose 2 or 3 disconnected islands with total flipped nodes strictly < n/2 (4..7)
    n_islands = int(rng.choice([2, 3]))
    if n_islands == 2:
        island_specs = [(1, 1), (1, 1)]
        choice = int(rng.integers(0, 3))
        if choice == 1:
            island_specs = [(1, 1), (2, 1)]
        elif choice == 2:
            island_specs = [(2, 1), (1, 2)]
    else:
        choice = int(rng.integers(0, 2))
        island_specs = [(1, 1), (1, 1), (1, 1)] if choice == 0 else [(1, 1), (1, 1), (2, 1)]

    a_idx = 0
    b_idx = 0
    islands: List[Tuple[List[int], List[int]]] = []
    island_of: Dict[int, int] = {}
    for idx_i, (na, nb) in enumerate(island_specs):
        ia = part_a[a_idx : a_idx + na]
        ib = part_b[b_idx : b_idx + nb]
        a_idx += na
        b_idx += nb
        islands.append((ia, ib))
        for u in ia + ib:
            island_of[u] = idx_i

    unflipped_a = part_a[a_idx:]
    unflipped_b = part_b[b_idx:]
    flipped_nodes = [u for ia, ib in islands for u in (ia + ib)]
    assert 4 <= len(flipped_nodes) <= 7

    adj = np.zeros((n, n), dtype=np.float32)

    # 1. Make each island internally connected (complete bipartite inside each 2- or 3-node island)
    for ia, ib in islands:
        for u in ia:
            for v in ib:
                adj[u, v] = adj[v, u] = 1.0

    # 2. Build a connected bipartite spanning tree over unflipped nodes (U_A and U_B both have >= 4 nodes)
    ua_shuf = list(unflipped_a)
    ub_shuf = list(unflipped_b)
    rng.shuffle(ua_shuf)
    rng.shuffle(ub_shuf)
    # Chain alternating U_A and U_B, then connect any remaining nodes
    min_len = min(len(ua_shuf), len(ub_shuf))
    for i in range(min_len):
        u, v = ua_shuf[i], ub_shuf[i]
        adj[u, v] = adj[v, u] = 1.0
        if i + 1 < min_len:
            u2 = ua_shuf[i + 1]
            adj[u2, v] = adj[v, u2] = 1.0
    for u in ua_shuf[min_len:]:
        v = int(rng.choice(ub_shuf))
        adj[u, v] = adj[v, u] = 1.0
    for v in ub_shuf[min_len:]:
        u = int(rng.choice(ua_shuf))
        adj[u, v] = adj[v, u] = 1.0

    # 3. Connect every island to the unflipped backbone (guaranteeing full-graph connectivity)
    for ia, ib in islands:
        u = ia[0]
        v = int(rng.choice(ub_shuf))
        adj[u, v] = adj[v, u] = 1.0
        v2 = ib[0]
        u2 = int(rng.choice(ua_shuf))
        adj[u2, v2] = adj[v2, u2] = 1.0

    # 4. Fill remaining legal bipartite edges (forbidding inter-island edges) to exact density p ~= 0.65 (42/64)
    target_edges = round(0.65 * (half * half))  # 42 out of 64 bipartite edges
    current_edges = int(adj.sum() // 2)
    legal_candidates: List[Tuple[int, int]] = []
    for u in part_a:
        for v in part_b:
            if adj[u, v] > 0:
                continue
            iu = island_of.get(u, -1)
            iv = island_of.get(v, -1)
            if iu >= 0 and iv >= 0 and iu != iv:
                continue  # keep islands strictly disconnected from each other
            legal_candidates.append((u, v))
    rng.shuffle(legal_candidates)
    need = max(0, target_edges - current_edges)
    for u, v in legal_candidates[:need]:
        adj[u, v] = adj[v, u] = 1.0

    # Sanity invariants
    if _connected_components(adj, list(range(n))) != 1:
        raise AssertionError("Repair graph must be connected")
    if _connected_components(adj, flipped_nodes) != n_islands:
        raise AssertionError("Flipped islands must remain strictly disconnected")

    flip = np.zeros(n, dtype=np.float32)
    flip[flipped_nodes] = 1.0
    cand_col = (col + flip.astype(np.int64)) % 2
    same = (cand_col[:, None] == cand_col[None, :]).astype(np.float32) * adj
    conf = same.sum(1)
    deg = adj.sum(1)

    inst = T._empty()
    inst.mask[:n] = 1.0
    inst.rel[:n, :n] = adj
    inst.label[:n] = flip
    inst.cand[:n, 0] = cand_col
    inst.cand[:n, 1] = conf / np.maximum(deg, 1.0)
    inst.cand[:n, 2] = deg / 6.0
    inst.cand[:n, 3] = (conf > 0).astype(np.float32)
    inst.cand[:n, 4:12] = rng.normal(0.0, 1.0, (n, 8))
    inst.glob[0] = n / T.N
    inst.glob[1] = conf.sum() / max(float(adj.sum()), 1.0)
    inst.aux[:n, 0] = cand_col
    inst.aux[:n, 1] = deg
    return inst


def _gen_retrieval_deep_confounder(rng: np.random.Generator) -> T.Instance:
    """Depth 6-8 prerequisite DAG buried inside high-degree reverse-bridged confounders."""
    n = T.N  # 16
    depth = int(rng.integers(6, 9))  # 6, 7, or 8 hops from query to deepest ancestor
    n_true = depth + 1               # t_0 (deepest) .. t_depth (query q)
    n_conf = n - n_true              # 7, 8, or 9 high-degree confounders

    rel_canon = np.zeros((n, n), dtype=np.float32)
    # True prerequisite spine: t_k directly depends on t_{k-1} (rel[t_k, t_{k-1}] = 1)
    for k in range(1, n_true):
        rel_canon[k, k - 1] = 1.0
    q_canon = n_true - 1

    # Confounder nodes occupy indices n_true..n-1 with topological levels 1..depth
    conf_levels = np.sort(rng.integers(1, depth + 1, size=n_conf))
    for idx_c in range(n_conf):
        c_node = n_true + idx_c
        lv = int(conf_levels[idx_c])
        # High-degree edges among confounders (strictly acyclic: earlier confounder indices)
        earlier_c = [n_true + j for j in range(idx_c) if conf_levels[j] < lv]
        if earlier_c:
            k_c = min(len(earlier_c), int(rng.integers(2, 4)))
            for target in rng.choice(earlier_c, size=k_c, replace=False):
                rel_canon[c_node, int(target)] = 1.0
        # Reverse-facing bridges: confounder depends on 2-3 true ancestors (including near-query & deep)
        # Never add rel[true, confounder], so confounders are unreachable from q yet tightly coupled in rel.T!
        true_pool = list(range(0, min(n_true, lv + 1)))
        k_t = min(len(true_pool), int(rng.integers(2, 4)))
        for target in rng.choice(true_pool, size=k_t, replace=False):
            rel_canon[c_node, int(target)] = 1.0
        # Ensure every confounder has at least one edge into the true spine (same undirected component)
        if rel_canon[c_node, :n_true].sum() == 0:
            rel_canon[c_node, int(rng.integers(0, n_true))] = 1.0

    # Random slot permutation
    perm = rng.permutation(n)
    inv_perm = np.empty(n, dtype=np.int64)
    inv_perm[perm] = np.arange(n)
    rel = rel_canon[np.ix_(perm, perm)]
    q = int(inv_perm[q_canon])

    # Compute exact reachability & shortest-path distances from q
    dist = np.full(n, -1, dtype=np.int64)
    dist[q] = 0
    dq = deque([q])
    while dq:
        u = dq.popleft()
        for v in np.nonzero(rel[u] > 0)[0]:
            v = int(v)
            if dist[v] < 0:
                dist[v] = dist[u] + 1
                dq.append(v)
    reach = dist > 0
    if int(dist.max()) != depth:
        raise AssertionError(f"Expected retrieval depth {depth}, got {int(dist.max())}")
    if int(reach.sum()) != depth:
        raise AssertionError("Confounders leaked into reachable set")

    # Adversarial lexical feature: confounders mimic high-similarity ancestors; deep true nodes look dissimilar
    lex = np.empty(n, dtype=np.float32)
    for i in range(n):
        if i == q:
            lex[i] = float(rng.normal(0.5, 0.2))
        elif reach[i]:
            if dist[i] >= depth - 2:
                lex[i] = float(rng.normal(0.36, 0.18))  # deep true ancestors look low-similarity
            else:
                lex[i] = float(rng.normal(0.55, 0.20))
        else:
            lex[i] = float(rng.normal(0.74, 0.15))      # confounders strongly mimic ancestors
    lex = np.clip(lex, 0.0, 1.0)

    inst = T._empty()
    inst.mask[:n] = 1.0
    inst.rel[:n, :n] = rel
    inst.label[:n] = reach.astype(np.float32)
    inst.cand[q, 0] = 1.0
    inst.cand[:n, 1] = lex
    inst.cand[:n, 2:10] = rng.normal(0.0, 1.0, (n, 8))
    inst.cand[:n, 10] = rel.sum(1) / 4.0
    inst.cand[:n, 11] = rel.sum(0) / 4.0
    inst.glob[0] = n / T.N
    inst.aux[:n, 0] = 0.0
    inst.aux[q, 0] = 1.0
    return inst


def _stop_value_fast(
    c0: float,
    b0: int,
    retrieved0: bool,
    p: Dict[str, float],
) -> Tuple[float, List[float]]:
    """Exact memoized finite-horizon Bellman value for tasks._stop_value up to b=12."""
    R = p["R"]
    g_r = p["g_r"]
    delta = p["delta"]
    g_t = p["g_t"]
    k_r = p["k_r"]
    k_t = p["k_t"]
    k_v = p["k_v"]
    c_rej = p["c_rej"]
    g_pows = [g_r * (delta ** k) for k in range(b0 + 1)]
    c_rej_key = round(c_rej * 1e9)
    cache: Dict[Tuple[int, int, int, bool], float] = {}

    def val(c_key: int, c_val: float, b: int, k: int, ret: bool) -> float:
        if b == 0:
            return c_val * R
        state = (c_key, b, k, ret)
        hit = cache.get(state)
        if hit is not None:
            return hit
        best = c_val * R
        c1 = c_val + g_pows[k] * (1.0 - c_val)
        v1 = -k_r + val(round(c1 * 1e9), c1, b - 1, k + 1, ret)
        if v1 > best:
            best = v1
        if not ret:
            c2 = c_val + g_t * (1.0 - c_val)
            v2 = -k_t + val(round(c2 * 1e9), c2, b - 1, k, True)
            if v2 > best:
                best = v2
        v3 = -k_v + c_val * R + (1.0 - c_val) * val(c_rej_key, c_rej, b - 1, k, ret)
        if v3 > best:
            best = v3
        cache[state] = best
        return best

    vals = [c0 * R, -1e9, -1e9, -1e9]
    if b0 > 0:
        c1 = c0 + g_pows[0] * (1.0 - c0)
        vals[1] = -k_r + val(round(c1 * 1e9), c1, b0 - 1, 1, retrieved0)
        if not retrieved0:
            c2 = c0 + g_t * (1.0 - c0)
            vals[2] = -k_t + val(round(c2 * 1e9), c2, b0 - 1, 0, True)
        vals[3] = -k_v + c0 * R + (1.0 - c0) * val(c_rej_key, c_rej, b0 - 1, 0, retrieved0)
    return max(vals), vals


def _gen_stopping_horizon12_trap(rng: np.random.Generator) -> T.Instance:
    """Horizon 10-12 optimal-stopping traps where early-horizon decoys fail vs late optimum."""
    for _ in range(500):
        b = int(rng.integers(10, 13))  # horizon 10, 11, or 12
        p = {
            "R": 1.0,
            "g_r": float(rng.uniform(0.06, 0.36)),
            "delta": float(rng.uniform(0.80, 0.98)),
            "g_t": float(rng.uniform(0.08, 0.65)),
            "k_r": float(rng.uniform(0.004, 0.065)),
            "k_t": float(rng.uniform(0.02, 0.20)),
            "k_v": float(rng.uniform(0.008, 0.14)),
            "c_rej": float(rng.uniform(0.05, 0.45)),
        }
        c = float(rng.uniform(0.15, 0.85))
        retrieved = bool(rng.random() < 0.25)

        _, vals_deep = _stop_value_fast(c, b, retrieved, p)
        _, vals_b2 = _stop_value_fast(c, 2, retrieved, p)
        _, vals_b4 = _stop_value_fast(c, 4, retrieved, p)

        arr_deep = np.array(vals_deep, dtype=np.float64)
        arr_b2 = np.array(vals_b2, dtype=np.float64)
        arr_b4 = np.array(vals_b4, dtype=np.float64)

        best_deep = int(np.argmax(arr_deep))
        best_b2 = int(np.argmax(arr_b2))
        best_b4 = int(np.argmax(arr_b4))

        # Require genuine early local-peak decoy: optimal action at BOTH b=2 and b=4 disagrees with b=10..12
        if best_deep == best_b2 or best_deep == best_b4:
            continue
        sorted_deep = np.sort(arr_deep)
        if float(sorted_deep[-1] - sorted_deep[-2]) < 0.01:
            continue
        if float(arr_b2[best_b2] - arr_b2[best_deep]) < 0.005:
            continue

        inst = T._empty()
        inst.mask[:4] = 1.0
        if retrieved:
            inst.mask[2] = 0.0
        inst.label[best_deep] = 1.0
        for a in range(4):
            inst.cand[a, a] = 1.0
        gains = [0.0, p["g_r"], p["g_t"], 1.0 - p["c_rej"]]
        costs = [0.0, p["k_r"], p["k_t"], p["k_v"]]
        inst.cand[:4, 4] = costs
        inst.cand[:4, 5] = gains
        inst.cand[:4, 6] = c
        inst.cand[:4, 7] = b / 6.0
        inst.cand[:4, 8] = p["delta"]
        inst.cand[:4, 9] = p["c_rej"]
        inst.cand[:4, 10] = float(retrieved)
        inst.glob[:7] = [c, b / 6.0, p["g_r"], p["delta"], p["g_t"], p["c_rej"], float(retrieved)]
        finite = np.where(arr_deep > -1e8, arr_deep, np.nan)
        inst.aux[:4, 0] = np.nan_to_num(finite, nan=-1.0).astype(np.float32)
        inst.auxg[0] = float(np.nanmax(finite))
        inst.auxg[1] = float(np.nanmax(finite) - np.nanmin(finite) + 1e-6)
        return inst
    raise RuntimeError("Failed to sample stopping_horizon12_trap instance within 500 draws")


_HARD_GENERATORS = {
    "deduction_adv_h12": ("deduction", _gen_deduction_adv_h12),
    "repair_multi_island_dense": ("repair", _gen_repair_multi_island_dense),
    "retrieval_deep_confounder": ("retrieval", _gen_retrieval_deep_confounder),
    "stopping_horizon12_trap": ("stopping", _gen_stopping_horizon12_trap),
}


def make_hard_instance(family: str, root: int) -> T.Instance:
    if family not in _HARD_GENERATORS:
        raise KeyError(f"Unknown adversarial stress family: {family!r}")
    skill, fn = _HARD_GENERATORS[family]
    return fn(_rng(skill, family, root))


def make_hard_batch(family: str, start: int, count: int) -> Dict[str, torch.Tensor]:
    """Build deterministic adversarial OOD stress batch compatible with tasks.verify/exact."""
    insts = [make_hard_instance(family, STRESS_ROOT_OFFSET + start + i) for i in range(count)]
    return T.stack(insts)
