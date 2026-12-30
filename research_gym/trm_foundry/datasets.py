"""Verified deterministic reasoning dataset generators, exact verifiers, and anti-leakage auditor.

Implements all 7 TRM-FOUNDRY-01 task families with exact verifiers, canonical
isomorphism hashing, strict root/split provenance, and exact intermediate
computational states where available:

1. ``sudoku_4x4`` and ``sudoku_9x9`` (reusing ``research_gym.envs.sudoku``)
2. ``pointer_chasing``
3. ``maze_solving``
4. ``boolean_world_repair``
5. ``modular_arithmetic``
6. ``storyworld_transitions`` (reusing ``research_gym.envs.coupled_storyworld``)
7. ``formal_deduction``
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import torch

from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.envs.sudoku import (
    Grid,
    candidates as sudoku_candidates,
    grid_from_rows,
    is_consistent as sudoku_is_consistent,
    is_solved as sudoku_is_solved,
    peers as sudoku_peers,
    propagate_singles,
)

# Unified vocabulary (size = 64)
VOCAB_SIZE = 64
TOK_EMPTY = 0
# 1..9 reserved for digits 1..9
TOK_NODE_BASE = 10  # 10..41 represent nodes / values 0..31
TOK_WALL = 42
TOK_OPEN = 43
TOK_START = 44
TOK_GOAL = 45
TOK_PATH = 46
TOK_SEP = 47
TOK_QUERY = 48
TOK_FALSE = 49
TOK_TRUE = 50
TOK_OP_BASE = 51  # 51..55 operators / actions
TOK_RULE = 56
TOK_FACT = 57

TASK_FAMILIES = (
    "sudoku_4x4",
    "sudoku_9x9",
    "pointer_chasing",
    "maze_solving",
    "boolean_world_repair",
    "modular_arithmetic",
    "storyworld_transitions",
    "formal_deduction",
)
TASK_ID_MAP = {name: i for i, name in enumerate(TASK_FAMILIES)}

SPLITS = ("train", "acquisition_pool", "dev_diagnostic", "dev_eval", "heldout_sealed")
SPLIT_ROOT_OFFSETS = {
    "train": 0,
    "acquisition_pool": 1_000_000,
    "dev_diagnostic": 2_000_000,
    "dev_eval": 3_000_000,
    "heldout_sealed": 9_000_000,
}


@dataclass
class ReasoningExample:
    example_id: str
    root_id: str
    task_family: str
    task_id: int
    split: str
    difficulty: float
    difficulty_tier: str  # easy | medium | hard
    input_ids: list[int]
    target_ids: list[int]
    loss_mask: list[int]
    intermediate_targets: list[list[int]]
    constraint_mask: list[list[bool]] | None
    verifier_passed: bool
    canonical_hash: str
    subskill: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest_row(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "root_id": self.root_id,
            "task_family": self.task_family,
            "split": self.split,
            "difficulty": round(self.difficulty, 4),
            "difficulty_tier": self.difficulty_tier,
            "subskill": self.subskill,
            "verifier_passed": self.verifier_passed,
            "canonical_hash": self.canonical_hash,
            "seq_len": len(self.input_ids),
            "n_supervised_tokens": int(sum(self.loss_mask)),
            "n_intermediate_states": len(self.intermediate_targets),
        }


def _sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _rng_for(task_family: str, split: str, root_index: int) -> random.Random:
    seed_hex = _sha256_obj({"family": task_family, "split": split, "root": int(root_index)})
    return random.Random(int(seed_hex[:16], 16))


# =========================================================================
# 1. SUDOKU 4x4 & 9x9
# =========================================================================

_ALL_4X4_GRIDS_CACHE: list[Grid] | None = None


def _all_4x4_complete_grids() -> list[Grid]:
    """Enumerate all 288 valid complete 4x4 Sudoku grids deterministically."""
    global _ALL_4X4_GRIDS_CACHE
    if _ALL_4X4_GRIDS_CACHE is not None:
        return _ALL_4X4_GRIDS_CACHE
    grids: list[Grid] = []
    board = [[0] * 4 for _ in range(4)]

    def backtrack(pos: int) -> None:
        if pos == 16:
            grids.append(tuple(tuple(row) for row in board))
            return
        r, c = divmod(pos, 4)
        br, bc = (r // 2) * 2, (c // 2) * 2
        used = set(board[r]) | {board[i][c] for i in range(4)} | {
            board[br + dr][bc + dc] for dr in range(2) for dc in range(2)
        }
        for v in range(1, 5):
            if v not in used:
                board[r][c] = v
                backtrack(pos + 1)
        board[r][c] = 0

    backtrack(0)
    # Deterministically shuffle the 288 grids once so split partitions span all structural bands
    rng = random.Random(20261211)
    rng.shuffle(grids)
    _ALL_4X4_GRIDS_CACHE = grids
    return grids


# Disjoint grid index ranges partitioning all 288 complete 4x4 grids with zero overlap
_SUDOKU4_SPLIT_SLICES = {
    "train": (0, 112),
    "acquisition_pool": (112, 136),
    "dev_diagnostic": (136, 160),
    "dev_eval": (160, 224),       # 64 disjoint solution grids -> 64 independent roots
    "heldout_sealed": (224, 288), # 64 disjoint sealed solution grids
}

# Disjoint canonical-hash buckets guaranteeing zero digit-relabeling isomorphism leakage across splits
_SUDOKU4_CANON_BUCKETS = {
    "train": (0, 50),
    "acquisition_pool": (50, 65),
    "dev_diagnostic": (65, 75),
    "dev_eval": (75, 88),
    "heldout_sealed": (88, 100),
}


def _count_sudoku_solutions(grid: Grid, limit: int = 2) -> tuple[int, Grid | None]:
    """Exact backtracking solver with MRV + naked-single pruning counting up to `limit` solutions."""
    size = len(grid)
    box = 2 if size == 4 else 3
    board = [list(row) for row in grid]
    found = 0
    first_sol: Grid | None = None

    def cell_cands(r: int, c: int) -> list[int]:
        br, bc = (r // box) * box, (c // box) * box
        used = set(board[r]) | {board[i][c] for i in range(size)} | {
            board[br + dr][bc + dc] for dr in range(box) for dc in range(box)
        }
        return [v for v in range(1, size + 1) if v not in used]

    def dfs() -> None:
        nonlocal found, first_sol
        if found >= limit:
            return
        best_cell: tuple[int, int] | None = None
        best_cands: list[int] | None = None
        for r in range(size):
            for c in range(size):
                if board[r][c] == 0:
                    cands = cell_cands(r, c)
                    if not cands:
                        return
                    if best_cands is None or len(cands) < len(best_cands):
                        best_cands = cands
                        best_cell = (r, c)
                        if len(cands) == 1:
                            break
            if best_cands is not None and len(best_cands) == 1:
                break
        if best_cell is None:
            found += 1
            if first_sol is None:
                first_sol = tuple(tuple(row) for row in board)
            return
        r, c = best_cell
        assert best_cands is not None
        for v in best_cands:
            board[r][c] = v
            dfs()
            if found >= limit:
                board[r][c] = 0
                return
        board[r][c] = 0

    dfs()
    return found, first_sol


def _sudoku_intermediate_waves(givens: Grid, solution: Grid, n_stages: int = 4) -> tuple[list[list[int]], str]:
    """Compute exact monotone deduction waves from givens -> solution."""
    size = len(givens)
    cur = [list(row) for row in givens]
    waves: list[list[int]] = []
    used_search = False
    while True:
        # One full naked-single wave (all cells with 1 candidate simultaneously)
        fills: list[tuple[int, int, int]] = []
        g = tuple(tuple(row) for row in cur)
        for r in range(size):
            for c in range(size):
                if cur[r][c] == 0:
                    cands = sudoku_candidates(g, r, c)
                    if len(cands) == 1:
                        fills.append((r, c, next(iter(cands))))
        if fills:
            for r, c, v in fills:
                cur[r][c] = v
            waves.append([v for row in cur for v in row])
        else:
            # Check if solved; if not, reveal MRV cell from exact solution (search branch step)
            empties = [(r, c) for r in range(size) for c in range(size) if cur[r][c] == 0]
            if not empties:
                break
            used_search = True
            r, c = min(empties, key=lambda rc: (len(sudoku_candidates(g, rc[0], rc[1])), rc[0], rc[1]))
            cur[r][c] = solution[r][c]
            waves.append([v for row in cur for v in row])

    sol_flat = [v for row in solution for v in row]
    if not waves:
        waves = [sol_flat]
    # Resample waves cleanly to exactly n_stages ending at full solution
    stages: list[list[int]] = []
    for k in range(n_stages):
        idx = min(len(waves) - 1, int(round((k + 1) * len(waves) / n_stages)) - 1)
        stages.append(list(waves[max(0, idx)]))
    stages[-1] = sol_flat
    subskill = "search_required" if used_search else "single_propagation"
    return stages, subskill


def _sudoku_constraint_mask(givens: Grid) -> list[list[bool]]:
    """Sound LDT per-cell allowed-token mask computed strictly from input givens."""
    size = len(givens)
    masks: list[list[bool]] = []
    for r in range(size):
        for c in range(size):
            m = [False] * VOCAB_SIZE
            if givens[r][c] != 0:
                m[givens[r][c]] = True
            else:
                for v in sudoku_candidates(givens, r, c):
                    m[v] = True
                if not any(m):
                    for v in range(1, size + 1):
                        m[v] = True
            masks.append(m)
    return masks


def _sudoku_canonical_hash(givens: Grid, solution: Grid) -> str:
    """Digit-relabeling-invariant canonical hash of puzzle + solution."""
    size = len(givens)
    flat_g = [v for row in givens for v in row]
    flat_s = [v for row in solution for v in row]
    mapping: dict[int, int] = {0: 0}
    nxt = 1
    for v in flat_g + flat_s:
        if v not in mapping:
            mapping[v] = nxt
            nxt += 1
    canon_g = [mapping[v] for v in flat_g]
    canon_s = [mapping[v] for v in flat_s]
    return _sha256_obj({"size": size, "g": canon_g, "s": canon_s})[:24]


def verify_sudoku_prediction(givens_flat: list[int], pred_flat: list[int], size: int) -> dict[str, Any]:
    """Exact independent Sudoku verifier returning validity, exactness, and violation breakdown."""
    box = 2 if size == 4 else 3
    given_violations = 0
    out_of_range = 0
    for g, p in zip(givens_flat, pred_flat):
        if g != 0 and p != g:
            given_violations += 1
        if not (1 <= p <= size):
            out_of_range += 1
    grid = tuple(tuple(pred_flat[r * size : (r + 1) * size]) for r in range(size))
    row_conflicts = 0
    col_conflicts = 0
    box_conflicts = 0
    for r in range(size):
        vals = [v for v in grid[r] if 1 <= v <= size]
        row_conflicts += len(vals) - len(set(vals))
    for c in range(size):
        vals = [grid[r][c] for r in range(size) if 1 <= grid[r][c] <= size]
        col_conflicts += len(vals) - len(set(vals))
    for br in range(0, size, box):
        for bc in range(0, size, box):
            vals = [grid[br + dr][bc + dc] for dr in range(box) for dc in range(box) if 1 <= grid[br + dr][bc + dc] <= size]
            box_conflicts += len(vals) - len(set(vals))
    total_violations = given_violations + out_of_range + row_conflicts + col_conflicts + box_conflicts
    solved = (total_violations == 0) and sudoku_is_solved(grid)
    return {
        "solved": bool(solved),
        "given_violations": given_violations,
        "out_of_range": out_of_range,
        "row_conflicts": row_conflicts,
        "col_conflicts": col_conflicts,
        "box_conflicts": box_conflicts,
        "total_violations": total_violations,
    }


def generate_sudoku_4x4(split: str, count: int, seed_offset: int = 0) -> list[ReasoningExample]:
    grids = _all_4x4_complete_grids()
    lo, hi = _SUDOKU4_SPLIT_SLICES[split]
    split_grids = grids[lo:hi]
    n_grids = len(split_grids)
    examples: list[ReasoningExample] = []
    seen_ids: set[str] = set()
    tier_targets = [("easy", 5), ("medium", 7), ("hard", 10)]
    b_lo, b_hi = _SUDOKU4_CANON_BUCKETS[split]

    for idx in range(count):
        # For dev_eval / dev_diagnostic / heldout_sealed with count <= n_grids, 1-to-1 unique solution grids!
        grid_local = idx % n_grids
        variant = idx // n_grids
        solution = split_grids[grid_local]
        root_global = lo + grid_local
        rng = _rng_for("sudoku_4x4", split, root_global * 1000 + variant + seed_offset * 17)
        tier, base_blanks = tier_targets[idx % len(tier_targets)]

        # Carve blanks while preserving unique solution AND enforcing disjoint canonical-hash split bucket
        givens = solution
        blanks = 0
        chash = ""
        for _attempt in range(128):
            target_blanks = min(11, max(4, base_blanks + rng.randint(-1, 1)))
            board = [list(row) for row in solution]
            positions = [(r, c) for r in range(4) for c in range(4)]
            rng.shuffle(positions)
            b_cnt = 0
            for r, c in positions:
                if b_cnt >= target_blanks:
                    break
                saved = board[r][c]
                board[r][c] = 0
                n_sol, _ = _count_sudoku_solutions(tuple(tuple(row) for row in board), limit=2)
                if n_sol == 1:
                    b_cnt += 1
                else:
                    board[r][c] = saved
            cand_givens = tuple(tuple(row) for row in board)
            cand_hash = _sudoku_canonical_hash(cand_givens, solution)
            bucket = int(cand_hash[:8], 16) % 100
            if b_lo <= bucket < b_hi:
                givens = cand_givens
                blanks = b_cnt
                chash = cand_hash
                break
        if not chash:
            chash = _sudoku_canonical_hash(givens, solution)
        # Independent exact verification
        n_sol, solved_grid = _count_sudoku_solutions(givens, limit=2)
        verified = (n_sol == 1 and solved_grid == solution and sudoku_is_solved(solution))
        stages, subskill = _sudoku_intermediate_waves(givens, solution, n_stages=4)
        inp = [v for row in givens for v in row]
        tgt = [v for row in solution for v in row]
        # Supervise full grid (preserving givens + deducing blanks), matching original TRM Sudoku
        lmask = [1] * len(inp)
        cmask = _sudoku_constraint_mask(givens)
        root_id = f"sudoku4_grid_{root_global:03d}"
        ex_id = f"s4_{split}_{idx:05d}_{chash[:8]}"
        if ex_id in seen_ids:
            ex_id = f"{ex_id}_{variant}"
        seen_ids.add(ex_id)
        examples.append(
            ReasoningExample(
                example_id=ex_id,
                root_id=root_id,
                task_family="sudoku_4x4",
                task_id=TASK_ID_MAP["sudoku_4x4"],
                split=split,
                difficulty=float(blanks),
                difficulty_tier="easy" if blanks <= 5 else ("medium" if blanks <= 8 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=cmask,
                verifier_passed=verified,
                canonical_hash=chash,
                subskill=subskill,
                metadata={"size": 4, "blanks": blanks, "solution_grid_idx": root_global},
            )
        )
    return examples


def _random_9x9_solution(rng: random.Random) -> Grid:
    base = 3
    side = 9

    def pattern(r: int, c: int) -> int:
        return (base * (r % base) + r // base + c) % side

    def shuffle(seq: list[int]) -> list[int]:
        out = list(seq)
        rng.shuffle(out)
        return out

    rows = [g * base + r for g in shuffle([0, 1, 2]) for r in shuffle([0, 1, 2])]
    cols = [g * base + c for g in shuffle([0, 1, 2]) for c in shuffle([0, 1, 2])]
    nums = shuffle(list(range(1, 10)))
    return tuple(tuple(nums[pattern(r, c)] for c in cols) for r in rows)


def generate_sudoku_9x9(split: str, count: int, seed_offset: int = 0) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 10_000
    examples: list[ReasoningExample] = []
    tier_targets = [("easy", 24), ("medium", 36), ("hard", 44)]
    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("sudoku_9x9", split, root_num)
        solution = _random_9x9_solution(rng)
        tier, target_blanks = tier_targets[idx % len(tier_targets)]
        board = [list(row) for row in solution]
        positions = [(r, c) for r in range(9) for c in range(9)]
        rng.shuffle(positions)
        blanks = 0
        for r, c in positions:
            if blanks >= target_blanks:
                break
            saved = board[r][c]
            board[r][c] = 0
            # Fast naked-single uniqueness check first for easy/medium, exact solver for hard
            g = tuple(tuple(row) for row in board)
            prop_grid, _, conflict, _ = propagate_singles(g)
            if not conflict and sudoku_is_solved(prop_grid):
                blanks += 1
            elif tier == "hard":
                n_sol, _ = _count_sudoku_solutions(g, limit=2)
                if n_sol == 1:
                    blanks += 1
                else:
                    board[r][c] = saved
            else:
                board[r][c] = saved

        givens = tuple(tuple(row) for row in board)
        n_sol, solved_grid = _count_sudoku_solutions(givens, limit=2)
        verified = (n_sol == 1 and solved_grid == solution and sudoku_is_solved(solution))
        stages, subskill = _sudoku_intermediate_waves(givens, solution, n_stages=4)
        inp = [v for row in givens for v in row]
        tgt = [v for row in solution for v in row]
        lmask = [1] * len(inp)
        cmask = _sudoku_constraint_mask(givens)
        chash = _sudoku_canonical_hash(givens, solution)
        root_id = f"sudoku9_root_{root_num}"
        examples.append(
            ReasoningExample(
                example_id=f"s9_{split}_{idx:05d}_{chash[:8]}",
                root_id=root_id,
                task_family="sudoku_9x9",
                task_id=TASK_ID_MAP["sudoku_9x9"],
                split=split,
                difficulty=float(blanks),
                difficulty_tier="easy" if blanks <= 28 else ("medium" if blanks <= 38 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=cmask,
                verifier_passed=verified,
                canonical_hash=chash,
                subskill=subskill,
                metadata={"size": 9, "blanks": blanks},
            )
        )
    return examples


# =========================================================================
# 2. POINTER CHASING (N=12 nodes, sequence length L=16, hops H in 2..6)
# =========================================================================

def _pointer_chasing_canonical_hash(ptr: list[int], start: int, hops: int) -> str:
    """Canonical fingerprint of a pointer-chasing instance."""
    return _sha256_obj({"ptr": ptr, "start": start, "hops": hops})[:24]


def verify_pointer_chasing_prediction(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    ptr: list[int] = metadata["ptr"]
    start: int = metadata["start"]
    hops: int = metadata["hops"]
    n_nodes = len(ptr)
    cur = start
    for _ in range(hops):
        cur = ptr[cur]
    expected_tok = TOK_NODE_BASE + cur
    pred_tok = int(pred_ids[-1])
    in_domain = TOK_NODE_BASE <= pred_tok < TOK_NODE_BASE + n_nodes
    solved = pred_tok == expected_tok
    return {
        "solved": bool(solved),
        "in_domain": bool(in_domain),
        "expected_node": cur,
        "predicted_node": pred_tok - TOK_NODE_BASE if in_domain else -1,
        "total_violations": 0 if solved else (1 if in_domain else 2),
    }


def generate_pointer_chasing(
    split: str,
    count: int,
    *,
    n_nodes: int = 8,
    min_hops: int = 2,
    max_hops: int = 5,
    seed_offset: int = 0,
) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    seen_hashes: set[str] = set()
    hop_choices = list(range(min_hops, max_hops + 1))
    b_lo, b_hi = _SUDOKU4_CANON_BUCKETS[split]

    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("pointer_chasing", split, root_num)
        hops = hop_choices[idx % len(hop_choices)]
        # Generate a permutation (bijection) in this split's disjoint canonical-hash bucket
        # so birthday-paradox collisions across splits are mathematically impossible.
        attempt = 0
        while True:
            attempt += 1
            ptr = list(range(n_nodes))
            rng.shuffle(ptr)
            start = rng.randrange(n_nodes)
            trace = [start]
            cur = start
            for _ in range(hops):
                cur = ptr[cur]
                trace.append(cur)
            chash = _pointer_chasing_canonical_hash(ptr, start, hops)
            bucket = int(chash[:8], 16) % 100
            if not (b_lo <= bucket < b_hi) or chash in seen_hashes:
                continue
            if len(set(trace[: min(len(trace), 4)])) >= min(len(trace), 4) or attempt > 64:
                seen_hashes.add(chash)
                break

        # Explicit (key, value) pointer-table encoding so self-attention can form
        # generalizable multi-hop induction circuits:
        # [0, ptr[0], 1, ptr[1], ..., N-1, ptr[N-1], SEP, start, hops, QUERY] (L = 2N + 4 = 20)
        pairs: list[int] = []
        for node_i, dst in enumerate(ptr):
            pairs.extend([TOK_NODE_BASE + node_i, TOK_NODE_BASE + dst])
        inp = pairs + [TOK_SEP, TOK_NODE_BASE + start, hops, TOK_QUERY]
        final_node = trace[-1]
        tgt = list(inp[:-1]) + [TOK_NODE_BASE + final_node]
        lmask = [0] * (len(inp) - 1) + [1]

        # Exact intermediate hop states across 4 supervision stages
        stages: list[list[int]] = []
        for s in range(4):
            hop_k = max(1, min(hops, int(round((s + 1) * hops / 4.0))))
            stages.append(list(inp[:-1]) + [TOK_NODE_BASE + trace[hop_k]])
        stages[-1] = list(tgt)

        # Sound LDT constraint mask: context fixed, query slot must be a valid node in 0..N-1
        cmask: list[list[bool]] = []
        for pos, tok in enumerate(inp):
            row = [False] * VOCAB_SIZE
            if pos < len(inp) - 1:
                row[tok] = True
            else:
                for node in range(n_nodes):
                    row[TOK_NODE_BASE + node] = True
            cmask.append(row)

        meta = {"ptr": ptr, "start": start, "hops": hops, "trace": trace}
        ver = verify_pointer_chasing_prediction(meta, tgt)
        tier = "easy" if hops <= 2 else ("medium" if hops <= 4 else "hard")
        examples.append(
            ReasoningExample(
                example_id=f"pc_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"pc_root_{root_num}",
                task_family="pointer_chasing",
                task_id=TASK_ID_MAP["pointer_chasing"],
                split=split,
                difficulty=float(hops),
                difficulty_tier=tier,
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=cmask,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"hops_{hops}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# 3. MAZE SOLVING (5x5 grid, L=25)
# =========================================================================

def _bfs_maze_path(grid: list[list[int]], start: tuple[int, int], goal: tuple[int, int]) -> list[tuple[int, int]] | None:
    h, w = len(grid), len(grid[0])
    q = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            path = []
            cur: tuple[int, int] | None = goal
            while cur is not None:
                path.append(cur)
                cur = parent[cur]
            return list(reversed(path))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr][nc] != TOK_WALL and (nr, nc) not in parent:
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return None


def verify_maze_prediction(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    h, w = metadata["size"], metadata["size"]
    start = tuple(metadata["start"])
    goal = tuple(metadata["goal"])
    walls = {tuple(rc) for rc in metadata["walls"]}
    shortest_len = metadata["shortest_len"]
    # Check that predicted PATH cells + START + GOAL connect start -> goal without hitting walls
    path_cells = {
        divmod(i, w)
        for i, tok in enumerate(pred_ids)
        if tok in (TOK_PATH, TOK_START, TOK_GOAL)
    }
    wall_hits = len(path_cells & walls)
    if wall_hits > 0 or start not in path_cells or goal not in path_cells:
        return {"solved": False, "wall_hits": wall_hits, "total_violations": max(1, wall_hits + 1)}
    q = deque([start])
    seen = {start}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            break
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nxt = (r + dr, c + dc)
            if nxt in path_cells and nxt not in seen:
                seen.add(nxt)
                q.append(nxt)
    connected = goal in seen
    exact_len = len(path_cells) == shortest_len
    return {
        "solved": bool(connected and exact_len and wall_hits == 0),
        "connected": connected,
        "exact_len": exact_len,
        "total_violations": 0 if (connected and exact_len and wall_hits == 0) else 1,
    }


def generate_maze_solving(split: str, count: int, *, size: int = 5, seed_offset: int = 0) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("maze_solving", split, root_num)
        while True:
            grid = [[TOK_OPEN for _ in range(size)] for _ in range(size)]
            start = (rng.randrange(size), rng.randrange(size))
            goal = (rng.randrange(size), rng.randrange(size))
            if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < 3:
                continue
            wall_prob = [0.20, 0.30, 0.38][idx % 3]
            walls = []
            for r in range(size):
                for c in range(size):
                    if (r, c) not in (start, goal) and rng.random() < wall_prob:
                        grid[r][c] = TOK_WALL
                        walls.append([r, c])
            path = _bfs_maze_path(grid, start, goal)
            if path is not None and len(path) >= 4:
                break

        inp_grid = [list(row) for row in grid]
        inp_grid[start[0]][start[1]] = TOK_START
        inp_grid[goal[0]][goal[1]] = TOK_GOAL
        tgt_grid = [list(row) for row in inp_grid]
        for r, c in path[1:-1]:
            tgt_grid[r][c] = TOK_PATH

        inp = [v for row in inp_grid for v in row]
        tgt = [v for row in tgt_grid for v in row]
        lmask = [1] * len(inp)

        stages: list[list[int]] = []
        interior = path[1:-1]
        for s in range(4):
            k = int(round((s + 1) * len(interior) / 4.0))
            sg = [list(row) for row in inp_grid]
            for r, c in interior[:k]:
                sg[r][c] = TOK_PATH
            stages.append([v for row in sg for v in row])
        stages[-1] = list(tgt)

        meta = {"size": size, "start": list(start), "goal": list(goal), "walls": walls, "shortest_len": len(path)}
        ver = verify_maze_prediction(meta, tgt)
        chash = _sha256_obj({"inp": inp, "tgt": tgt})[:24]
        plen = len(path)
        examples.append(
            ReasoningExample(
                example_id=f"mz_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"mz_root_{root_num}",
                task_family="maze_solving",
                task_id=TASK_ID_MAP["maze_solving"],
                split=split,
                difficulty=float(plen),
                difficulty_tier="easy" if plen <= 5 else ("medium" if plen <= 7 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=None,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"path_{plen}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# 4. BOOLEAN WORLD REPAIR (6-var XOR/OR minimal Hamming repair)
# =========================================================================

def _eval_bool_clauses(bits: list[int], clauses: list[tuple[str, int, int, int]]) -> bool:
    for kind, a, b, rhs in clauses:
        if kind == "xor":
            if (bits[a] ^ bits[b]) != rhs:
                return False
        elif kind == "or":
            if (bits[a] | bits[b]) != rhs:
                return False
        elif kind == "anchor":
            if bits[a] != rhs:
                return False
    return True


def verify_boolean_repair(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    n_vars = metadata["n_vars"]
    corrupted = metadata["corrupted"]
    clauses = [tuple(c) for c in metadata["clauses"]]
    min_dist = metadata["min_hamming"]
    pred_toks = pred_ids[-n_vars:]
    if any(t not in (TOK_FALSE, TOK_TRUE) for t in pred_toks):
        return {"solved": False, "sat": False, "minimal": False, "total_violations": 2}
    bits = [1 if t == TOK_TRUE else 0 for t in pred_toks]
    sat = _eval_bool_clauses(bits, clauses)
    dist = sum(int(a != b) for a, b in zip(bits, corrupted))
    minimal = sat and dist == min_dist
    return {"solved": bool(minimal), "sat": sat, "minimal": minimal, "total_violations": 0 if minimal else 1}


def generate_boolean_world_repair(split: str, count: int, *, n_vars: int = 6, seed_offset: int = 0) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("boolean_world_repair", split, root_num)
        while True:
            truth = [rng.randint(0, 1) for _ in range(n_vars)]
            clauses: list[tuple[str, int, int, int]] = []
            # 1 anchor + 4 XOR + 1 OR constraint
            anchor_i = rng.randrange(n_vars)
            clauses.append(("anchor", anchor_i, anchor_i, truth[anchor_i]))
            for _ in range(4):
                a, b = rng.sample(range(n_vars), 2)
                clauses.append(("xor", a, b, truth[a] ^ truth[b]))
            a, b = rng.sample(range(n_vars), 2)
            clauses.append(("or", a, b, truth[a] | truth[b]))

            n_flips = [1, 2, 3][idx % 3]
            flip_idx = rng.sample(range(n_vars), n_flips)
            corrupted = list(truth)
            for fi in flip_idx:
                corrupted[fi] ^= 1
            if _eval_bool_clauses(corrupted, clauses):
                continue

            # Exhaustive exact minimal-Hamming SAT solver
            best_dist = n_vars + 1
            best_sols: list[list[int]] = []
            for mask in range(1 << n_vars):
                cand = [(mask >> i) & 1 for i in range(n_vars)]
                if _eval_bool_clauses(cand, clauses):
                    d = sum(int(x != y) for x, y in zip(cand, corrupted))
                    if d < best_dist:
                        best_dist = d
                        best_sols = [cand]
                    elif d == best_dist:
                        best_sols.append(cand)
            if len(best_sols) == 1:
                sol = best_sols[0]
                break

        # Encode clauses (6 * 3 = 18 tokens) + SEP + corrupted (6) + SEP + QUERY (6) => L=32
        clause_toks: list[int] = []
        op_map = {"anchor": TOK_OP_BASE, "xor": TOK_OP_BASE + 1, "or": TOK_OP_BASE + 2}
        for kind, a, b, rhs in clauses:
            clause_toks.extend([op_map[kind], TOK_NODE_BASE + a, TOK_NODE_BASE + b + (8 * rhs)])
        corr_toks = [TOK_TRUE if b else TOK_FALSE for b in corrupted]
        sol_toks = [TOK_TRUE if b else TOK_FALSE for b in sol]
        inp = clause_toks + [TOK_SEP] + corr_toks + [TOK_SEP] + [TOK_QUERY] * n_vars
        tgt = clause_toks + [TOK_SEP] + corr_toks + [TOK_SEP] + sol_toks
        lmask = [0] * (len(inp) - n_vars) + [1] * n_vars

        diffs = [i for i in range(n_vars) if corrupted[i] != sol[i]]
        stages: list[list[int]] = []
        for s in range(4):
            k = int(round((s + 1) * len(diffs) / 4.0))
            cur = list(corrupted)
            for fi in diffs[:k]:
                cur[fi] = sol[fi]
            cur_toks = [TOK_TRUE if b else TOK_FALSE for b in cur]
            stages.append(clause_toks + [TOK_SEP] + corr_toks + [TOK_SEP] + cur_toks)
        stages[-1] = list(tgt)

        meta = {"n_vars": n_vars, "corrupted": corrupted, "clauses": [list(c) for c in clauses], "min_hamming": best_dist}
        ver = verify_boolean_repair(meta, tgt)
        chash = _sha256_obj({"clauses": clauses, "corrupted": corrupted})[:24]
        examples.append(
            ReasoningExample(
                example_id=f"br_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"br_root_{root_num}",
                task_family="boolean_world_repair",
                task_id=TASK_ID_MAP["boolean_world_repair"],
                split=split,
                difficulty=float(best_dist),
                difficulty_tier="easy" if best_dist == 1 else ("medium" if best_dist == 2 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=None,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"flips_{best_dist}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# 5. MODULAR ARITHMETIC (multi-step sequential register programs mod 11)
# =========================================================================

def verify_modular_arithmetic(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    mod = metadata["mod"]
    val = metadata["initial"]
    for op, arg in metadata["program"]:
        if op == "add":
            val = (val + arg) % mod
        elif op == "sub":
            val = (val - arg) % mod
        elif op == "mul":
            val = (val * arg) % mod
    expected_tok = TOK_NODE_BASE + val
    solved = int(pred_ids[-1]) == expected_tok
    return {"solved": bool(solved), "expected": val, "total_violations": 0 if solved else 1}


def generate_modular_arithmetic(split: str, count: int, *, mod: int = 11, seed_offset: int = 0) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    op_tok = {"add": TOK_OP_BASE, "sub": TOK_OP_BASE + 1, "mul": TOK_OP_BASE + 2}
    ops = ("add", "sub", "mul")
    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("modular_arithmetic", split, root_num)
        n_steps = [2, 4, 6][idx % 3]
        init = rng.randrange(mod)
        prog: list[tuple[str, int]] = []
        vals = [init]
        cur = init
        for _ in range(n_steps):
            op = rng.choice(ops)
            arg = rng.randrange(1, mod)
            prog.append((op, arg))
            if op == "add":
                cur = (cur + arg) % mod
            elif op == "sub":
                cur = (cur - arg) % mod
            else:
                cur = (cur * arg) % mod
            vals.append(cur)

        # Pad program to max 6 steps => [init, (op, arg)*6, SEP, QUERY] => L=15
        toks = [TOK_NODE_BASE + init]
        for op, arg in prog:
            toks.extend([op_tok[op], TOK_NODE_BASE + arg])
        while len(toks) < 13:
            toks.append(TOK_EMPTY)
        inp = toks + [TOK_SEP, TOK_QUERY]
        tgt = toks + [TOK_SEP, TOK_NODE_BASE + vals[-1]]
        lmask = [0] * (len(inp) - 1) + [1]

        stages: list[list[int]] = []
        for s in range(4):
            step_k = max(1, min(n_steps, int(round((s + 1) * n_steps / 4.0))))
            stages.append(toks + [TOK_SEP, TOK_NODE_BASE + vals[step_k]])
        stages[-1] = list(tgt)

        meta = {"mod": mod, "initial": init, "program": [list(p) for p in prog], "trace": vals}
        ver = verify_modular_arithmetic(meta, tgt)
        chash = _sha256_obj({"mod": mod, "init": init, "prog": prog})[:24]
        examples.append(
            ReasoningExample(
                example_id=f"ma_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"ma_root_{root_num}",
                task_family="modular_arithmetic",
                task_id=TASK_ID_MAP["modular_arithmetic"],
                split=split,
                difficulty=float(n_steps),
                difficulty_tier="easy" if n_steps <= 2 else ("medium" if n_steps <= 4 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=None,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"steps_{n_steps}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# 6. STORYWORLD STATE TRANSITIONS (reusing CoupledStoryworldEnv)
# =========================================================================

def _encode_story_state(s: StoryState) -> list[int]:
    return [
        TOK_NODE_BASE + (s.trust + 3),  # -3..3 -> 0..6
        TOK_NODE_BASE + s.evidence,     # 0..4
        TOK_NODE_BASE + s.heat,         # 0..4
        TOK_NODE_BASE + s.scene,        # 0..5
    ]


def verify_storyworld_prediction(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    env = CoupledStoryworldEnv()
    st = StoryState(**metadata["initial"])
    for act in metadata["actions"]:
        other = env.other_policy(st)
        st = env.step(st, act, other)
    expected = _encode_story_state(st) + [TOK_TRUE if env.target(st) else TOK_FALSE]
    actual = pred_ids[-5:]
    solved = actual == expected
    return {"solved": bool(solved), "total_violations": sum(int(a != b) for a, b in zip(actual, expected))}


def generate_storyworld_transitions(split: str, count: int, seed_offset: int = 0) -> list[ReasoningExample]:
    env = CoupledStoryworldEnv()
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    act_to_tok = {a: TOK_OP_BASE + i for i, a in enumerate(env.self_actions)}
    examples: list[ReasoningExample] = []

    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("storyworld_transitions", split, root_num)
        n_actions = [2, 3, 4][idx % 3]
        init = StoryState(
            trust=rng.randint(-2, 2),
            evidence=rng.randint(0, 3),
            heat=rng.randint(0, 3),
            scene=rng.randint(0, 2),
        )
        actions = [rng.choice(env.self_actions) for _ in range(n_actions)]
        cur = init
        states = [init]
        for act in actions:
            other = env.other_policy(cur)
            cur = env.step(cur, act, other)
            states.append(cur)

        act_toks = [act_to_tok[a] for a in actions] + [TOK_EMPTY] * (4 - n_actions)
        prefix = _encode_story_state(init) + [TOK_SEP] + act_toks + [TOK_SEP]
        final_tail = _encode_story_state(states[-1]) + [TOK_TRUE if env.target(states[-1]) else TOK_FALSE]
        inp = prefix + [TOK_QUERY] * 5
        tgt = prefix + final_tail
        lmask = [0] * len(prefix) + [1] * 5

        stages: list[list[int]] = []
        for s in range(4):
            k = max(1, min(n_actions, int(round((s + 1) * n_actions / 4.0))))
            st_k = states[k]
            stages.append(prefix + _encode_story_state(st_k) + [TOK_TRUE if env.target(st_k) else TOK_FALSE])
        stages[-1] = list(tgt)

        meta = {"initial": init.to_dict(), "actions": actions}
        ver = verify_storyworld_prediction(meta, tgt)
        chash = _sha256_obj(meta)[:24]
        examples.append(
            ReasoningExample(
                example_id=f"sw_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"sw_root_{root_num}",
                task_family="storyworld_transitions",
                task_id=TASK_ID_MAP["storyworld_transitions"],
                split=split,
                difficulty=float(n_actions),
                difficulty_tier="easy" if n_actions == 2 else ("medium" if n_actions == 3 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=None,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"horizon_{n_actions}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# 7. SMALL FORMAL DEDUCTION (Horn-clause propositional entailment closure)
# =========================================================================

def _horn_closure_rounds(facts: set[int], rules: list[tuple[int, int, int]]) -> list[set[int]]:
    rounds = [set(facts)]
    cur = set(facts)
    while True:
        added = {head for a, b, head in rules if a in cur and b in cur and head not in cur}
        if not added:
            break
        cur = cur | added
        rounds.append(set(cur))
    return rounds


def verify_formal_deduction(metadata: dict[str, Any], pred_ids: list[int]) -> dict[str, Any]:
    n_atoms = metadata["n_atoms"]
    facts = set(metadata["facts"])
    rules = [tuple(r) for r in metadata["rules"]]
    closure = _horn_closure_rounds(facts, rules)[-1]
    expected = [TOK_TRUE if a in closure else TOK_FALSE for a in range(n_atoms)]
    actual = pred_ids[-n_atoms:]
    solved = actual == expected
    return {"solved": bool(solved), "total_violations": sum(int(a != b) for a, b in zip(actual, expected))}


def generate_formal_deduction(split: str, count: int, *, n_atoms: int = 8, seed_offset: int = 0) -> list[ReasoningExample]:
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    for idx in range(count):
        root_num = offset + idx
        rng = _rng_for("formal_deduction", split, root_num)
        n_rules = 6
        facts = sorted(rng.sample(range(n_atoms), rng.randint(2, 3)))
        rules: list[tuple[int, int, int]] = []
        for _ in range(n_rules):
            a, b, head = rng.sample(range(n_atoms), 3)
            rules.append((a, b, head))
        rounds = _horn_closure_rounds(set(facts), rules)
        depth = len(rounds) - 1

        fact_toks = [TOK_TRUE if a in facts else TOK_FALSE for a in range(n_atoms)]
        rule_toks: list[int] = []
        for a, b, h in rules:
            rule_toks.extend([TOK_NODE_BASE + a, TOK_NODE_BASE + b, TOK_NODE_BASE + h])
        prefix = fact_toks + [TOK_SEP] + rule_toks + [TOK_SEP]
        final_closure = rounds[-1]
        tgt_tail = [TOK_TRUE if a in final_closure else TOK_FALSE for a in range(n_atoms)]
        inp = prefix + [TOK_QUERY] * n_atoms
        tgt = prefix + tgt_tail
        lmask = [0] * len(prefix) + [1] * n_atoms

        stages: list[list[int]] = []
        for s in range(4):
            r_idx = min(len(rounds) - 1, int(round((s + 1) * len(rounds) / 4.0)) - 1)
            r_set = rounds[max(0, r_idx)]
            stages.append(prefix + [TOK_TRUE if a in r_set else TOK_FALSE for a in range(n_atoms)])
        stages[-1] = list(tgt)

        meta = {"n_atoms": n_atoms, "facts": facts, "rules": [list(r) for r in rules], "depth": depth}
        ver = verify_formal_deduction(meta, tgt)
        chash = _sha256_obj({"facts": facts, "rules": rules})[:24]
        examples.append(
            ReasoningExample(
                example_id=f"fd_{split}_{idx:05d}_{chash[:8]}",
                root_id=f"fd_root_{root_num}",
                task_family="formal_deduction",
                task_id=TASK_ID_MAP["formal_deduction"],
                split=split,
                difficulty=float(depth),
                difficulty_tier="easy" if depth <= 1 else ("medium" if depth == 2 else "hard"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=stages,
                constraint_mask=None,
                verifier_passed=ver["solved"],
                canonical_hash=chash,
                subskill=f"depth_{depth}",
                metadata=meta,
            )
        )
    return examples


# =========================================================================
# DISPATCH, VERIFICATION, TENSORIZATION, & ANTI-LEAKAGE AUDIT
# =========================================================================

GENERATORS = {
    "sudoku_4x4": generate_sudoku_4x4,
    "sudoku_9x9": generate_sudoku_9x9,
    "pointer_chasing": generate_pointer_chasing,
    "maze_solving": generate_maze_solving,
    "boolean_world_repair": generate_boolean_world_repair,
    "modular_arithmetic": generate_modular_arithmetic,
    "storyworld_transitions": generate_storyworld_transitions,
    "formal_deduction": generate_formal_deduction,
}


def generate_dataset(task_family: str, split: str, count: int, **kwargs: Any) -> list[ReasoningExample]:
    if task_family not in GENERATORS:
        raise KeyError(f"Unknown task_family {task_family!r}; available: {sorted(GENERATORS)}")
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; available: {SPLITS}")
    return GENERATORS[task_family](split, count, **kwargs)


def verify_prediction(example: ReasoningExample, pred_ids: list[int]) -> dict[str, Any]:
    """Run the exact independent verifier for an example's predicted token sequence."""
    fam = example.task_family
    seq = pred_ids[: len(example.target_ids)]
    if fam in ("sudoku_4x4", "sudoku_9x9"):
        return verify_sudoku_prediction(example.input_ids, seq, example.metadata["size"])
    if fam == "pointer_chasing":
        return verify_pointer_chasing_prediction(example.metadata, seq)
    if fam == "maze_solving":
        return verify_maze_prediction(example.metadata, seq)
    if fam == "boolean_world_repair":
        return verify_boolean_repair(example.metadata, seq)
    if fam == "modular_arithmetic":
        return verify_modular_arithmetic(example.metadata, seq)
    if fam == "storyworld_transitions":
        return verify_storyworld_prediction(example.metadata, seq)
    if fam == "formal_deduction":
        return verify_formal_deduction(example.metadata, seq)
    raise KeyError(f"No verifier registered for {fam!r}")


def audit_split_leakage(splits_map: dict[str, list[ReasoningExample]]) -> dict[str, Any]:
    """Verify zero root overlap, zero canonical-hash overlap, and 100% verifier integrity across splits."""
    split_names = sorted(splits_map.keys())
    root_sets = {s: {ex.root_id for ex in splits_map[s]} for s in split_names}
    hash_sets = {s: {ex.canonical_hash for ex in splits_map[s]} for s in split_names}

    root_overlaps: dict[str, int] = {}
    hash_overlaps: dict[str, int] = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            pair = f"{a}__vs__{b}"
            r_ov = len(root_sets[a] & root_sets[b])
            h_ov = len(hash_sets[a] & hash_sets[b])
            if r_ov > 0:
                root_overlaps[pair] = r_ov
            if h_ov > 0:
                hash_overlaps[pair] = h_ov

    unverified = sum(
        1 for exs in splits_map.values() for ex in exs if not ex.verifier_passed
    )
    passed = (len(root_overlaps) == 0) and (len(hash_overlaps) == 0) and (unverified == 0)
    return {
        "passed": passed,
        "splits_audited": {s: {"count": len(splits_map[s]), "unique_roots": len(root_sets[s])} for s in split_names},
        "root_overlaps": root_overlaps,
        "canonical_hash_overlaps": hash_overlaps,
        "unverified_examples": unverified,
    }


def collate_examples(examples: list[ReasoningExample]) -> dict[str, torch.Tensor]:
    """Convert a list of ReasoningExample objects into padded PyTorch CPU tensors."""
    if not examples:
        raise ValueError("Cannot collate an empty example list")
    max_len = max(len(ex.input_ids) for ex in examples)
    n_stages = max(len(ex.intermediate_targets) for ex in examples)
    B = len(examples)

    input_ids = torch.zeros((B, max_len), dtype=torch.long)
    target_ids = torch.zeros((B, max_len), dtype=torch.long)
    loss_mask = torch.zeros((B, max_len), dtype=torch.float32)
    attn_mask = torch.zeros((B, max_len), dtype=torch.bool)
    task_ids = torch.zeros((B,), dtype=torch.long)
    inter_targets = torch.zeros((B, n_stages, max_len), dtype=torch.long)
    has_cmask = any(ex.constraint_mask is not None for ex in examples)
    constraint_mask = torch.ones((B, max_len, VOCAB_SIZE), dtype=torch.bool) if has_cmask else None

    for i, ex in enumerate(examples):
        L = len(ex.input_ids)
        input_ids[i, :L] = torch.tensor(ex.input_ids, dtype=torch.long)
        target_ids[i, :L] = torch.tensor(ex.target_ids, dtype=torch.long)
        loss_mask[i, :L] = torch.tensor(ex.loss_mask, dtype=torch.float32)
        attn_mask[i, :L] = True
        task_ids[i] = ex.task_id
        for s in range(n_stages):
            stage = ex.intermediate_targets[min(s, len(ex.intermediate_targets) - 1)]
            inter_targets[i, s, :L] = torch.tensor(stage, dtype=torch.long)
        if constraint_mask is not None and ex.constraint_mask is not None:
            constraint_mask[i, :L, :] = torch.tensor(ex.constraint_mask, dtype=torch.bool)

    out = {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "loss_mask": loss_mask,
        "attn_mask": attn_mask,
        "task_ids": task_ids,
        "intermediate_targets": inter_targets,
    }
    if constraint_mask is not None:
        out["constraint_mask"] = constraint_mask
    return out
