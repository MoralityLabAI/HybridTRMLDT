"""Aggregated Public + Internal TRM / LDT / dLLM Reasoning Benchmark Suite.

Unifies 8 exact-verifier families into the shared ``VOCAB_SIZE = 64`` ``ReasoningExample``
schema with zero train/dev canonical-hash leakage and type-domain-only initial lattices
(BPD Steering Law 1: no solution-eliminating masks during training):

External public TRM / dLLM / LDT benchmark anchors:
  1. ``sudoku_4x4``           — TRM / HRM / d1 Sudoku constraint propagation
  2. ``maze_solving``         — TRM Maze-Hard 2D shortest-path BFS propagation
  3. ``countdown_arith``      — d1 / diffu-GRPO exact arithmetic operator synthesis
  4. ``pencil_nonogram_csp``  — Pencil Puzzle Bench / PTRM unique-solution line-clue CSP
  5. ``arc_fewshot_grid``     — ARC-AGI / TRM / STRM 2-shot grid rule induction (0 puzzle-ID)

Internal HybridTRMLDT / DataGoblin benchmark anchors:
  6. ``horn_lattice``         — BPD Steering Bench multi-hop forward-chaining Horn closure
  7. ``pointer_chasing``      — TRM-Foundry sequential indirect graph traversal
  8. ``datacuration_audit_v1``— DataCuration-Bench v1 CompactRSI + Cleanroom Lean 4 triage
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from research_gym.bpd_steering_bench.tasks import generate_horn_lattice
from research_gym.trm_foundry.datasets import (
    SPLIT_ROOT_OFFSETS,
    TOK_EMPTY,
    TOK_FALSE,
    TOK_NODE_BASE,
    TOK_OP_BASE,
    TOK_QUERY,
    TOK_SEP,
    TOK_TRUE,
    VOCAB_SIZE,
    ReasoningExample,
    audit_split_leakage,
    generate_dataset,
    verify_prediction,
)

PUBLIC_SUITE_FAMILIES: tuple[str, ...] = (
    "sudoku_4x4",
    "maze_solving",
    "horn_lattice",
    "pointer_chasing",
    "countdown_arith",
    "pencil_nonogram_csp",
    "arc_fewshot_grid",
    "datacuration_audit_v1",
)

PUBLIC_SUITE_REGISTRY: dict[str, dict[str, Any]] = {
    "sudoku_4x4": {
        "provenance": "TRM / HRM / d1 (Samsung SAIL, Sapient, d1)",
        "primary_axis": "utilization_csp",
        "seq_len": 16,
        "notes": "4x4 Sudoku with type-domain-only initial mask {1..4} (no symbolic shortcut).",
    },
    "maze_solving": {
        "provenance": "TRM Maze-Hard (Samsung SAIL)",
        "primary_axis": "utilization_depth",
        "seq_len": 25,
        "notes": "5x5 grid shortest-path BFS propagation.",
    },
    "horn_lattice": {
        "provenance": "HybridTRMLDT bpd_steering_bench_01",
        "primary_axis": "utilization_depth",
        "seq_len": 46,
        "notes": "Multi-hop forward-chaining Horn-clause closure (depth >= 2).",
    },
    "pointer_chasing": {
        "provenance": "HybridTRMLDT TRM-FOUNDRY-01",
        "primary_axis": "utilization_depth",
        "seq_len": 35,
        "notes": "Sequential indirect pointer hops over random permutations.",
    },
    "countdown_arith": {
        "provenance": "d1 / diffu-GRPO (LLaDA / Dream RLVR)",
        "primary_axis": "utilization_search",
        "seq_len": 12,
        "notes": "Find 3 binary operators in {+, -, *} on 4 operands hitting exact target T.",
    },
    "pencil_nonogram_csp": {
        "provenance": "Pencil Puzzle Bench / PTRM (2026)",
        "primary_axis": "utilization_csp",
        "seq_len": 34,
        "notes": "4x4 binary Nonogram CSP with provably unique solution via exact 2^16 sweep.",
    },
    "arc_fewshot_grid": {
        "provenance": "ARC-AGI-1/2 / TRM / STRM (0 puzzle-ID)",
        "primary_axis": "meta_learning_icl",
        "seq_len": 57,
        "notes": "2-shot 3x3 grid rule induction with strictly disjoint train vs dev/ood rule IDs.",
    },
    "datacuration_audit_v1": {
        "provenance": "DataGoblin DataCuration-Bench v1",
        "primary_axis": "meta_policy_triage",
        "seq_len": 20,
        "notes": "CompactRSI + Cleanroom Lean 4 multi-predicate disposition & reason-bit triage.",
    },
}

_SPLIT_BUCKETS: dict[str, tuple[int, int]] = {
    "train": (0, 50),
    "acquisition_pool": (50, 65),
    "dev_diagnostic": (65, 75),
    "dev_eval": (75, 88),
    "heldout_sealed": (88, 100),
}

_FAMILY_TASK_IDS: dict[str, int] = {name: i for i, name in enumerate(PUBLIC_SUITE_FAMILIES)}


def _sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _in_bucket(canonical_hash: str, split: str) -> bool:
    lo, hi = _SPLIT_BUCKETS[split]
    bucket = int(canonical_hash[:8], 16) % 100
    return lo <= bucket < hi


def _domain_mask(seq_len: int, loss_mask: list[int], allowed_tokens: tuple[int, ...]) -> list[list[bool]]:
    """Build a strict type-domain-only initial lattice (no solution-eliminating shortcuts)."""
    mask: list[list[bool]] = []
    allowed_set = set(allowed_tokens)
    for pos in range(seq_len):
        if loss_mask[pos]:
            mask.append([v in allowed_set for v in range(VOCAB_SIZE)])
        else:
            mask.append([True] * VOCAB_SIZE)
    return mask


# =========================================================================
# 5. COUNTDOWN ARITHMETIC (d1 / diffu-GRPO family)
# =========================================================================

_OPS = ("+", "-", "*")
_OP_TO_TOK = {"+": TOK_OP_BASE, "-": TOK_OP_BASE + 1, "*": TOK_OP_BASE + 2}
_TOK_TO_OP = {v: k for k, v in _OP_TO_TOK.items()}


def _eval_countdown(nums: tuple[int, int, int, int], ops: tuple[str, str, str]) -> int:
    acc = nums[0]
    for op, nxt in zip(ops, nums[1:], strict=True):
        if op == "+":
            acc += nxt
        elif op == "-":
            acc -= nxt
        else:
            acc *= nxt
    return acc


def generate_countdown_arith(split: str, count: int, *, seed_offset: int = 0) -> list[ReasoningExample]:
    """Generate exact d1-style Countdown operator-synthesis problems.

    Layout (L = 12):
      [n0, n1, n2, n3, SEP, target_tok, SEP, QUERY, QUERY, QUERY, SEP, EMPTY]
      target_ids at positions 7, 8, 9 are operator tokens in {51 (+), 52 (-), 53 (*)}.
    """
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    out: list[ReasoningExample] = []
    seen: set[str] = set()
    tid = _FAMILY_TASK_IDS["countdown_arith"]
    attempt_idx = 0

    while len(out) < count:
        root_num = offset + attempt_idx
        attempt_idx += 1
        seed_hex = _sha256_obj({"fam": "countdown_arith", "split": split, "r": root_num})
        rng = random.Random(int(seed_hex[:16], 16))

        nums = (rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9), rng.randint(1, 9))
        ops = (rng.choice(_OPS), rng.choice(_OPS), rng.choice(_OPS))
        target = _eval_countdown(nums, ops)
        if not (1 <= target <= 31):
            continue
        # Reject trivial all-same-op if desired? Keep balanced mix, require >= 2 distinct ops for non-triviality.
        if len(set(ops)) < 2:
            continue

        ch = _sha256_obj({"fam": "countdown_arith", "nums": nums, "target": target})
        if ch in seen or not _in_bucket(ch, split):
            continue

        # Count number of valid operator triples (difficulty proxy: fewer valid triples = harder!)
        n_sols = 0
        for o1 in _OPS:
            for o2 in _OPS:
                for o3 in _OPS:
                    if _eval_countdown(nums, (o1, o2, o3)) == target:
                        n_sols += 1
        if n_sols > 4:
            continue

        seen.add(ch)
        inp = [
            nums[0],
            nums[1],
            nums[2],
            nums[3],
            TOK_SEP,
            TOK_NODE_BASE + target,
            TOK_SEP,
            TOK_QUERY,
            TOK_QUERY,
            TOK_QUERY,
            TOK_SEP,
            TOK_EMPTY,
        ]
        tgt = list(inp)
        tgt[7] = _OP_TO_TOK[ops[0]]
        tgt[8] = _OP_TO_TOK[ops[1]]
        tgt[9] = _OP_TO_TOK[ops[2]]
        lmask = [0] * 12
        lmask[7] = lmask[8] = lmask[9] = 1
        cmask = _domain_mask(12, lmask, (TOK_OP_BASE, TOK_OP_BASE + 1, TOK_OP_BASE + 2))
        diff = round(1.0 - (n_sols - 1) / 4.0, 4)
        tier = "hard" if n_sols == 1 else ("medium" if n_sols == 2 else "easy")

        out.append(
            ReasoningExample(
                example_id=f"countdown_arith:{split}:{len(out):05d}",
                root_id=f"countdown_arith:root:{root_num}",
                task_family="countdown_arith",
                task_id=tid,
                split=split,
                difficulty=diff,
                difficulty_tier=tier,
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=[],
                constraint_mask=cmask,
                verifier_passed=True,
                canonical_hash=ch,
                subskill=f"sols_{n_sols}",
                metadata={"nums": list(nums), "target": target, "gold_ops": list(ops), "n_solutions": n_sols},
            )
        )
    return out


# =========================================================================
# 6. PENCIL PUZZLE BENCH: 4x4 UNIQUE-SOLUTION NONOGRAM CSP (PTRM 2026)
# =========================================================================

_NONOGRAM_ALL_GRIDS_CACHE: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] | None = None


def _line_runs(bits: tuple[int, int, int, int]) -> tuple[int, int]:
    """Return fixed-width 2-slot run-length clue for a 4-cell binary line (0 means unused)."""
    runs: list[int] = []
    cur = 0
    for b in bits:
        if b:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    if cur:
        runs.append(cur)
    if not runs:
        return (0, 0)
    if len(runs) == 1:
        return (runs[0], 0)
    return (runs[0], runs[1])


def _all_unique_4x4_nonograms() -> list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]]:
    """Enumerate all 4x4 binary Nonogram puzzles with provably unique solution & non-trivial coupling."""
    global _NONOGRAM_ALL_GRIDS_CACHE
    if _NONOGRAM_ALL_GRIDS_CACHE is not None:
        return _NONOGRAM_ALL_GRIDS_CACHE

    clue_to_grids: dict[tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]], list[tuple[int, ...]]] = {}
    for mask in range(1 << 16):
        bits = tuple((mask >> i) & 1 for i in range(16))
        tot = sum(bits)
        if tot < 4 or tot > 12:
            continue
        r_clues = tuple(_line_runs((bits[4 * r], bits[4 * r + 1], bits[4 * r + 2], bits[4 * r + 3])) for r in range(4))
        c_clues = tuple(_line_runs((bits[c], bits[4 + c], bits[8 + c], bits[12 + c])) for c in range(4))
        key = (r_clues, c_clues)
        clue_to_grids.setdefault(key, []).append(bits)

    unique: list[tuple[tuple[int, ...], tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]] = []
    for (r_clues, c_clues), grids in clue_to_grids.items():
        if len(grids) != 1:
            continue
        # Exclude trivial puzzles where every row is uniquely determined without column constraints
        # (e.g. run=(4,0), (0,0), (1,2), (2,1)). Require >= 2 ambiguous rows AND >= 2 ambiguous cols!
        triv = {(0, 0), (4, 0), (1, 2), (2, 1)}
        amb_r = sum(1 for rc in r_clues if rc not in triv)
        amb_c = sum(1 for cc in c_clues if cc not in triv)
        if amb_r >= 2 and amb_c >= 2:
            unique.append((grids[0], r_clues, c_clues))
    _NONOGRAM_ALL_GRIDS_CACHE = unique
    return unique


def generate_pencil_nonogram_csp(split: str, count: int, *, seed_offset: int = 0) -> list[ReasoningExample]:
    """Generate unique-solution 4x4 Nonogram CSP problems (Pencil Puzzle Bench / PTRM family).

    Layout (L = 42):
      [r0_a, r0_b, r1_a, r1_b, r2_a, r2_b, r3_a, r3_b, SEP,
       c0_a, c0_b, c1_a, c1_b, c2_a, c2_b, c3_a, c3_b, SEP,
       16 QUERY cells (positions 18..33 -> target TOK_FALSE/TOK_TRUE), SEP, 7 EMPTY pad? No: compact L=34!]
    """
    pool = _all_unique_4x4_nonograms()
    bucket_pool = [
        item
        for item in pool
        if _in_bucket(_sha256_obj({"fam": "pencil_nonogram_csp", "r": item[1], "c": item[2]}), split)
    ]
    rng = random.Random(int(_sha256_obj({"fam": "pencil_nonogram_csp", "split": split, "so": seed_offset})[:16], 16))
    order = list(bucket_pool)
    rng.shuffle(order)

    tid = _FAMILY_TASK_IDS["pencil_nonogram_csp"]
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    out: list[ReasoningExample] = []

    for idx, (bits, r_clues, c_clues) in enumerate(order[:count]):
        ch = _sha256_obj({"fam": "pencil_nonogram_csp", "r": r_clues, "c": c_clues})
        inp: list[int] = []
        for a, b in r_clues:
            inp.extend([TOK_NODE_BASE + a, TOK_NODE_BASE + b])
        inp.append(TOK_SEP)
        for a, b in c_clues:
            inp.extend([TOK_NODE_BASE + a, TOK_NODE_BASE + b])
        inp.append(TOK_SEP)
        cell_start = len(inp)  # 18
        inp.extend([TOK_QUERY] * 16)
        tgt = list(inp)
        lmask = [0] * len(inp)
        for j, bit in enumerate(bits):
            tgt[cell_start + j] = TOK_TRUE if bit else TOK_FALSE
            lmask[cell_start + j] = 1
        cmask = _domain_mask(len(inp), lmask, (TOK_FALSE, TOK_TRUE))
        amb = sum(1 for rc in (*r_clues, *c_clues) if rc not in {(0, 0), (4, 0), (1, 2), (2, 1)})
        tier = "hard" if amb >= 7 else ("medium" if amb >= 5 else "easy")
        out.append(
            ReasoningExample(
                example_id=f"pencil_nonogram_csp:{split}:{idx:05d}",
                root_id=f"pencil_nonogram_csp:root:{offset + idx}",
                task_family="pencil_nonogram_csp",
                task_id=tid,
                split=split,
                difficulty=round(amb / 8.0, 4),
                difficulty_tier=tier,
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=[],
                constraint_mask=cmask,
                verifier_passed=True,
                canonical_hash=ch,
                subskill=f"amb_{amb}",
                metadata={"row_clues": [list(x) for x in r_clues], "col_clues": [list(x) for x in c_clues]},
            )
        )
    return out


# =========================================================================
# 7. ARC-AGI FEW-SHOT GRID INDUCTION (DISJOINT RULES, ZERO PUZZLE-ID!)
# =========================================================================

def _all_arc_rules() -> list[tuple[str, Any]]:
    """Construct 64 disjoint deterministic 3x3 grid transformation rules (spatial x color)."""
    import itertools

    spatial_ops: list[tuple[str, Any]] = [
        ("id", lambda g: list(g)),
        ("rot90", lambda g: [g[6], g[3], g[0], g[7], g[4], g[1], g[8], g[5], g[2]]),
        ("rot180", lambda g: list(reversed(g))),
        ("rot270", lambda g: [g[2], g[5], g[8], g[1], g[4], g[7], g[0], g[3], g[6]]),
        ("flip_h", lambda g: [g[2], g[1], g[0], g[5], g[4], g[3], g[8], g[7], g[6]]),
        ("flip_v", lambda g: [g[6], g[7], g[8], g[3], g[4], g[5], g[0], g[1], g[2]]),
        ("transpose", lambda g: [g[0], g[3], g[6], g[1], g[4], g[7], g[2], g[5], g[8]]),
        ("antitrans", lambda g: [g[8], g[5], g[2], g[7], g[4], g[1], g[6], g[3], g[0]]),
    ]
    # 24 color permutations of {1,2,3,4} -> pick 8 diverse permutations -> 8 * 8 = 64 distinct rules
    perms = list(itertools.permutations((1, 2, 3, 4)))[::3][:8]
    rules: list[tuple[str, Any]] = []
    for s_name, s_fn in spatial_ops:
        for p_idx, perm in enumerate(perms):
            cmap = {i + 1: perm[i] for i in range(4)}

            def _apply(g: list[int], _s=s_fn, _m=cmap) -> list[int]:
                return [_m[v] for v in _s(g)]

            rules.append((f"{s_name}_p{p_idx}", _apply))
    return rules


def generate_arc_fewshot_grid(split: str, count: int, *, seed_offset: int = 0) -> list[ReasoningExample]:
    """Generate 2-shot 3x3 ARC-style grid rule induction problems with STRICTLY DISJOINT rules per split.

    Layout (L = 57):
      [sup1_in(9), SEP, sup1_out(9), SEP, sup2_in(9), SEP, sup2_out(9), SEP, qry_in(9), QUERY, qry_out(9)]
    """
    all_rules = _all_arc_rules()
    lo, hi = _SPLIT_BUCKETS[split]
    split_rules = [
        (r_name, r_fn)
        for r_name, r_fn in all_rules
        if lo <= (int(_sha256_obj({"arc_rule": r_name})[:8], 16) % 100) < hi
    ]
    if not split_rules:
        split_rules = all_rules[:4]

    tid = _FAMILY_TASK_IDS["arc_fewshot_grid"]
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    out: list[ReasoningExample] = []

    for idx in range(count):
        root_num = offset + idx
        rng = random.Random(int(_sha256_obj({"fam": "arc_fewshot_grid", "split": split, "r": root_num})[:16], 16))
        r_name, r_fn = split_rules[idx % len(split_rules)]
        # Guarantee the two support grids cover all 4 colors so the rule is uniquely identifiable!
        while True:
            s1 = [rng.randint(1, 4) for _ in range(9)]
            s2 = [rng.randint(1, 4) for _ in range(9)]
            if len(set(s1) | set(s2)) == 4 and len(set(s1)) >= 3 and len(set(s2)) >= 3:
                break
        q_in = [rng.randint(1, 4) for _ in range(9)]
        s1_out = r_fn(s1)
        s2_out = r_fn(s2)
        q_out = r_fn(q_in)

        inp = [*s1, TOK_SEP, *s1_out, TOK_SEP, *s2, TOK_SEP, *s2_out, TOK_SEP, *q_in, TOK_QUERY, *([TOK_QUERY] * 9)]
        q_start = len(inp) - 9
        tgt = list(inp)
        lmask = [0] * len(inp)
        for j, val in enumerate(q_out):
            tgt[q_start + j] = val
            lmask[q_start + j] = 1
        cmask = _domain_mask(len(inp), lmask, (1, 2, 3, 4))
        ch = _sha256_obj({"fam": "arc_fewshot_grid", "rule": r_name, "s1": s1, "s2": s2, "q": q_in})
        out.append(
            ReasoningExample(
                example_id=f"arc_fewshot_grid:{split}:{idx:05d}",
                root_id=f"arc_fewshot_grid:root:{root_num}",
                task_family="arc_fewshot_grid",
                task_id=tid,
                split=split,
                difficulty=0.75,
                difficulty_tier="hard",
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=[],
                constraint_mask=cmask,
                verifier_passed=True,
                canonical_hash=ch,
                subskill=r_name,
                metadata={"rule_name": r_name},
            )
        )
    return out


# =========================================================================
# 8. DATACURATION AUDIT V1 (DataGoblin DataCuration-Bench v1 compact port)
# =========================================================================

def _eval_datacuration_predicates(feats: list[int]) -> tuple[int, list[int]]:
    """Exact CompactRSI + Cleanroom Lean 4 custody triage rules over 8 binary/ordinal predicate flags.

    Input flags ``feats`` (len 8):
      f0: random_legal_rate_bucket (0=valid<=0.5, 1=saturated>0.5, 2=invalid_NaN/bool)
      f1: has_relational_features (1=yes, 0=missing -> QUARANTINE)
      f2: cond_tax_without_info_gain (1=yes -> QUARANTINE)
      f3: separatrix_foldback_risk (1=yes -> REJECT)
      f4: auto_implicit_or_unregistered_axiom (1=yes -> REJECT)
      f5: compiler_trust_or_historical_receipt (1=yes -> QUARANTINE)
      f6: vacuity_or_mutation_failed (1=yes -> REJECT)
      f7: root_split_collision (1=yes -> REJECT)

    Output:
      disposition in {1=admitted, 2=quarantined, 3=rejected}
      6 reason bits [r_sat, r_rel_cond, r_sep, r_lean_rej, r_lean_quar, r_custody] in {0, 1}
    """
    r_sat = 1 if feats[0] >= 1 else 0
    r_rel_cond = 1 if (feats[1] == 0 or feats[2] == 1) else 0
    r_sep = 1 if feats[3] == 1 else 0
    r_lean_rej = 1 if (feats[4] == 1 or feats[6] == 1) else 0
    r_lean_quar = 1 if feats[5] == 1 else 0
    r_custody = 1 if feats[7] == 1 else 0

    any_reject = (feats[0] == 2) or r_sep or r_lean_rej or r_custody
    any_quar = (feats[0] == 1) or r_rel_cond or r_lean_quar
    disp = 3 if any_reject else (2 if any_quar else 1)
    return disp, [r_sat, r_rel_cond, r_sep, r_lean_rej, r_lean_quar, r_custody]


def generate_datacuration_audit_v1(split: str, count: int, *, seed_offset: int = 0) -> list[ReasoningExample]:
    """Generate exact CompactRSI + Cleanroom Lean 4 multi-predicate triage tasks (L = 17)."""
    tid = _FAMILY_TASK_IDS["datacuration_audit_v1"]
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    out: list[ReasoningExample] = []
    seen: set[str] = set()
    attempt = 0

    while len(out) < count:
        root_num = offset + attempt
        attempt += 1
        rng = random.Random(int(_sha256_obj({"fam": "dc_v1", "split": split, "r": root_num})[:16], 16))
        # Balance admitted / quarantined / rejected (~30/35/35) with non-trivial multi-flag interactions
        target_cls = attempt % 3
        if target_cls == 0:
            feats = [0, 1, 0, 0, 0, 0, 0, 0]
            # Add distinct harmless salt via extra metadata? No — use 4 extra benign telemetry flags!
            benign = [rng.randint(0, 3) for _ in range(4)]
        elif target_cls == 1:
            feats = [rng.choice([0, 1]), rng.choice([0, 1]), rng.choice([0, 1]), 0, 0, rng.choice([0, 1]), 0, 0]
            if feats[0] == 0 and feats[1] == 1 and feats[2] == 0 and feats[5] == 0:
                feats[rng.choice([0, 2, 5])] = 1
            benign = [rng.randint(0, 3) for _ in range(4)]
        else:
            feats = [
                rng.choice([0, 1, 2]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
                rng.choice([0, 1]),
            ]
            if not (feats[0] == 2 or feats[3] or feats[4] or feats[6] or feats[7]):
                feats[rng.choice([3, 4, 6, 7])] = 1
            benign = [rng.randint(0, 3) for _ in range(4)]

        ch = _sha256_obj({"fam": "datacuration_audit_v1", "feats": feats, "benign": benign})
        if ch in seen or not _in_bucket(ch, split):
            continue
        seen.add(ch)

        disp, rbits = _eval_datacuration_predicates(feats)
        inp = [
            *(TOK_NODE_BASE + f for f in feats),
            *(TOK_NODE_BASE + 10 + b for b in benign),
            TOK_SEP,
            TOK_QUERY,
            *([TOK_QUERY] * 6),
        ]
        q_pos = 13
        tgt = list(inp)
        tgt[q_pos] = disp  # 1, 2, or 3
        lmask = [0] * len(inp)
        lmask[q_pos] = 1
        for j, rb in enumerate(rbits):
            tgt[q_pos + 1 + j] = TOK_TRUE if rb else TOK_FALSE
            lmask[q_pos + 1 + j] = 1
        # Exact per-position type-domain mask (disp in {1,2,3}, reason bits in {FALSE, TRUE})
        cmask: list[list[bool]] = []
        for pos in range(len(inp)):
            if pos == q_pos:
                cmask.append([v in {1, 2, 3} for v in range(VOCAB_SIZE)])
            elif pos > q_pos:
                cmask.append([v in {TOK_FALSE, TOK_TRUE} for v in range(VOCAB_SIZE)])
            else:
                cmask.append([True] * VOCAB_SIZE)

        fired = sum(rbits)
        out.append(
            ReasoningExample(
                example_id=f"datacuration_audit_v1:{split}:{len(out):05d}",
                root_id=f"datacuration_audit_v1:root:{root_num}",
                task_family="datacuration_audit_v1",
                task_id=tid,
                split=split,
                difficulty=round(min(1.0, fired / 4.0), 4),
                difficulty_tier="hard" if fired >= 3 else ("medium" if fired >= 1 else "easy"),
                input_ids=inp,
                target_ids=tgt,
                loss_mask=lmask,
                intermediate_targets=[],
                constraint_mask=cmask,
                verifier_passed=True,
                canonical_hash=ch,
                subskill=f"disp_{disp}",
                metadata={"feats": feats, "gold_disp": disp, "gold_rbits": rbits},
            )
        )
    return out


# =========================================================================
# UNIFIED PUBLIC SUITE DISPATCH & EXACT VERIFIER
# =========================================================================

def generate_public_family(
    family: str,
    split: str,
    count: int,
    *,
    seed_offset: int = 0,
) -> list[ReasoningExample]:
    """Generate verified examples for any of the 8 aggregated public + internal families."""
    if family == "sudoku_4x4":
        exs = generate_dataset("sudoku_4x4", split, count, seed_offset=seed_offset)
        # Apply Law 1 (type-domain-only initial lattice {1..4} on blank cells, zero symbolic shortcut!)
        for ex in exs:
            ex.task_id = _FAMILY_TASK_IDS["sudoku_4x4"]
            ex.constraint_mask = _domain_mask(len(ex.input_ids), ex.loss_mask, (1, 2, 3, 4))
        return exs
    if family == "maze_solving":
        exs = generate_dataset("maze_solving", split, count, seed_offset=seed_offset)
        for ex in exs:
            ex.task_id = _FAMILY_TASK_IDS["maze_solving"]
        return exs
    if family == "pointer_chasing":
        exs = generate_dataset("pointer_chasing", split, count, seed_offset=seed_offset)
        for ex in exs:
            ex.task_id = _FAMILY_TASK_IDS["pointer_chasing"]
        return exs
    if family == "horn_lattice":
        exs = generate_horn_lattice(split, count, seed_offset=seed_offset)
        for ex in exs:
            ex.task_family = "horn_lattice"
            ex.task_id = _FAMILY_TASK_IDS["horn_lattice"]
            ex.constraint_mask = _domain_mask(len(ex.input_ids), ex.loss_mask, (TOK_FALSE, TOK_TRUE))
        return exs
    if family == "countdown_arith":
        return generate_countdown_arith(split, count, seed_offset=seed_offset)
    if family == "pencil_nonogram_csp":
        return generate_pencil_nonogram_csp(split, count, seed_offset=seed_offset)
    if family == "arc_fewshot_grid":
        return generate_arc_fewshot_grid(split, count, seed_offset=seed_offset)
    if family == "datacuration_audit_v1":
        return generate_datacuration_audit_v1(split, count, seed_offset=seed_offset)
    raise ValueError(f"Unknown public suite family: {family!r}; valid={PUBLIC_SUITE_FAMILIES}")


def verify_public_example(ex: ReasoningExample, pred_ids: list[int]) -> bool:
    """Exact independent verifier for all 8 aggregated families (including non-unique Countdown!)."""
    if len(pred_ids) != len(ex.target_ids):
        return False
    if ex.task_family == "countdown_arith":
        op_toks = (pred_ids[7], pred_ids[8], pred_ids[9])
        if not all(t in _TOK_TO_OP for t in op_toks):
            return False
        nums = tuple(int(x) for x in ex.metadata["nums"])
        ops = (_TOK_TO_OP[op_toks[0]], _TOK_TO_OP[op_toks[1]], _TOK_TO_OP[op_toks[2]])
        return _eval_countdown(nums, ops) == int(ex.metadata["target"])
    if ex.task_family == "pencil_nonogram_csp":
        bits = tuple(1 if pred_ids[18 + j] == TOK_TRUE else (0 if pred_ids[18 + j] == TOK_FALSE else -1) for j in range(16))
        if -1 in bits:
            return False
        r_clues = tuple(_line_runs((bits[4 * r], bits[4 * r + 1], bits[4 * r + 2], bits[4 * r + 3])) for r in range(4))
        c_clues = tuple(_line_runs((bits[c], bits[4 + c], bits[8 + c], bits[12 + c])) for c in range(4))
        exp_r = tuple(tuple(x) for x in ex.metadata["row_clues"])
        exp_c = tuple(tuple(x) for x in ex.metadata["col_clues"])
        return r_clues == exp_r and c_clues == exp_c
    if ex.task_family in {"arc_fewshot_grid", "datacuration_audit_v1"}:
        return all(pred_ids[i] == ex.target_ids[i] for i, m in enumerate(ex.loss_mask) if m)
    if ex.task_family == "horn_lattice":
        return all(pred_ids[i] == ex.target_ids[i] for i, m in enumerate(ex.loss_mask) if m)
    ver = verify_prediction(ex, pred_ids)
    return bool(ver.get("solved", False)) if isinstance(ver, dict) else bool(ver)


def audit_public_suite(train_count: int = 256, dev_count: int = 64) -> dict[str, Any]:
    """Run zero-leakage and oracle-parity audit across all 8 aggregated families."""
    summary: dict[str, Any] = {}
    for fam in PUBLIC_SUITE_FAMILIES:
        tr = generate_public_family(fam, "train", train_count)
        dv = generate_public_family(fam, "dev_eval", dev_count)
        leak = audit_split_leakage({"train": tr, "dev_eval": dv})
        oracle_ok = sum(1 for ex in dv if verify_public_example(ex, ex.target_ids))
        summary[fam] = {
            "train_n": len(tr),
            "dev_n": len(dv),
            "seq_len": len(dv[0].input_ids) if dv else 0,
            "oracle_parity": round(oracle_ok / max(1, len(dv)), 4),
            "leakage_clean": bool(leak.get("passed", False)),
            "provenance": PUBLIC_SUITE_REGISTRY[fam]["provenance"],
        }
    return summary
