"""LoopFactor-2x2: Orthogonally Factoring Recurrent Compute Utilization from Meta-Learning.

Uses the exact 256-rule 16-color complementary-pair 1D Corridor Reachability domain (M = 16 cells):
  - Terrain alphabet: 16 colors grouped into 8 complementary pairs {(2k, 2k+1)}.
  - Every rule theta in {0, 1}^16 satisfies rule[2k+1] = 1 - rule[2k], so every rule has
    EXACTLY 8 passable and 8 blocked colors (2^8 = 256 strictly disjoint balanced rules):
        {theta_0}   : 1 fixed anchor rule
        Theta_train : 180 meta-training rules
        Theta_dev   : 38 held-out development rules
        Theta_ood   : 37 strictly unseen OOD evaluation rules
  - Training sees ONLY corridor spans D in {2, 4, 6, 8} at random offsets p0 in [0, 15 - D]
    (guaranteeing uniform supervision gradients across all 16 corridor positions!) on
    {theta_0} U Theta_train, with 15% partial-support examples (4 masked pair-bits, 100%
    uniquely recoverable via the complementary-pair CSP invariant).
  - Evaluation forms an exact 2x2 factorial design at unified seq_len = 33 (ZERO puzzle-ID):
        1. fixed_shallow : theta_0,             D in {2, 4}           (baseline floor A_00)
        2. fixed_deep    : theta_0,             D in {12, 13, 14, 15} (pure Utilization U)
        3. novel_shallow : Theta_ood (unseen),  D in {2, 4}           (pure Meta-Learning M)
        4. novel_deep    : Theta_ood (unseen),  D in {12, 13, 14, 15} (Coupling I_{UxM} & rho_U)
    plus K=0 zero-support controls (exact 50.0% chance baseline), partial-support CSP
    rule-completion controls (4 masked complementary pair-bits), and 15-step Test-Time
    Training (TTT) meta-adaptation episodes + fixed-rule retention.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any

from research_gym.trm_foundry.datasets import (
    TOK_EMPTY,
    TOK_FALSE,
    TOK_GOAL,
    TOK_NODE_BASE,
    TOK_SEP,
    TOK_START,
    TOK_TRUE,
    VOCAB_SIZE,
    ReasoningExample,
)

N_PAIRS = 8
N_COLORS = 16
CORRIDOR_LEN = 16
LOOPFACTOR_SEQ_LEN = N_COLORS + 1 + CORRIDOR_LEN  # 33

TRAIN_DEPTHS: tuple[int, ...] = (2, 4, 6, 8)
SHALLOW_DEPTHS: tuple[int, ...] = (2, 4)
DEEP_DEPTHS: tuple[int, ...] = (12, 13, 14, 15)

CELL_NAMES: tuple[str, ...] = (
    "fixed_shallow",
    "fixed_deep",
    "novel_shallow",
    "novel_deep",
)

_ALL_RULES_CACHE: list[tuple[int, ...]] | None = None


def _sha256_obj(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def enumerate_color_rules() -> list[tuple[int, ...]]:
    """Deterministically enumerate all 256 balanced complementary-pair 16-color rules."""
    global _ALL_RULES_CACHE
    if _ALL_RULES_CACHE is not None:
        return _ALL_RULES_CACHE
    rules: list[tuple[int, ...]] = []
    for bits in range(1 << N_PAIRS):
        vec: list[int] = []
        for k in range(N_PAIRS):
            b = (bits >> k) & 1
            vec.extend((b, 1 - b))
        rules.append(tuple(vec))
    assert len(rules) == 256
    _ALL_RULES_CACHE = rules
    return rules


def partition_color_rules() -> dict[str, Any]:
    """Deterministically partition all 256 rules into strictly disjoint fixed/train/dev/ood sets."""
    all_rules = enumerate_color_rules()
    theta_0 = all_rules[0b10101100]
    rest = [r for r in all_rules if r != theta_0]
    rest.sort(key=lambda r: _sha256_obj({"color_rule_v2": list(r)}))
    train_rules = rest[:180]
    dev_rules = rest[180:218]
    ood_rules = rest[218:]
    assert len(train_rules) == 180 and len(dev_rules) == 38 and len(ood_rules) == 37
    assert len({theta_0, *train_rules, *dev_rules, *ood_rules}) == 256
    return {
        "fixed": theta_0,
        "train": train_rules,
        "dev": dev_rules,
        "ood": ood_rules,
    }


def evaluate_corridor_reachability(
    corridor: list[int] | tuple[int, ...],
    rule: tuple[int, ...] | list[int],
    start_pos: int,
) -> list[int]:
    """Exact 1D reachability closure from ``start_pos`` through ``rule``-passable terrain colors."""
    m = len(corridor)
    reach = [0] * m
    reach[start_pos] = 1
    for i in range(start_pos + 1, m):
        tok = int(corridor[i])
        if tok == TOK_GOAL:
            reach[i] = 1
            break
        if TOK_NODE_BASE <= tok < TOK_NODE_BASE + N_COLORS and int(rule[tok - TOK_NODE_BASE]) == 1:
            reach[i] = 1
        else:
            break
    for i in range(start_pos - 1, -1, -1):
        tok = int(corridor[i])
        if tok == TOK_GOAL:
            reach[i] = 1
            break
        if TOK_NODE_BASE <= tok < TOK_NODE_BASE + N_COLORS and int(rule[tok - TOK_NODE_BASE]) == 1:
            reach[i] = 1
        else:
            break
    return reach


def _sample_corridor_instance(
    rule: tuple[int, ...],
    depth: int,
    rng: random.Random,
) -> tuple[int, int, bool, list[int], list[int]]:
    """Sample a balanced (50/50) 1D color-rule corridor with matched passable-cell counts."""
    pass_c = [c for c in range(N_COLORS) if rule[c] == 1]
    blk_c = [c for c in range(N_COLORS) if rule[c] == 0]
    p0 = rng.randint(0, CORRIDOR_LEN - 1 - depth)
    goal = p0 + depth
    is_pos = rng.randint(0, 1) == 1

    corr = [TOK_NODE_BASE + rng.choice(pass_c if rng.random() < 0.5 else blk_c) for _ in range(CORRIDOR_LEN)]
    corr[p0] = TOK_START
    corr[goal] = TOK_GOAL
    for i in range(p0 + 1, goal):
        corr[i] = TOK_NODE_BASE + rng.choice(pass_c)
    if not is_pos:
        brk = rng.randint(p0 + 1, goal - 1)
        corr[brk] = TOK_NODE_BASE + rng.choice(blk_c)
        # Match total passable-color count outside [p0..goal] so global color counting gives zero shortcut!
        out_blk = [
            i for i in range(CORRIDOR_LEN) if (i < p0 or i > goal) and (corr[i] - TOK_NODE_BASE) in blk_c
        ]
        if out_blk:
            corr[rng.choice(out_blk)] = TOK_NODE_BASE + rng.choice(pass_c)

    reach = evaluate_corridor_reachability(corr, rule, p0)
    assert reach[goal] == (1 if is_pos else 0)
    return p0, goal, is_pos, corr, reach


def _build_example(
    *,
    example_id: str,
    root_id: str,
    split: str,
    cell: str,
    rule_id: str,
    rule: tuple[int, ...],
    p0: int,
    goal: int,
    is_pos: bool,
    corridor: list[int],
    reach: list[int],
    support_mode: str = "full",  # "full" | "partial" | "none"
    rng: random.Random,
) -> ReasoningExample:
    depth = goal - p0
    if support_mode == "full":
        r_toks = [TOK_TRUE if b else TOK_FALSE for b in rule]
    elif support_mode == "none":
        r_toks = [TOK_EMPTY] * N_COLORS
    elif support_mode == "partial":
        # Mask 1 bit from each of 4 random complementary pairs (4 bits total) — 100% uniquely recoverable
        # from the visible twin via rule[2k+1] = 1 - rule[2k]!
        r_toks = [TOK_TRUE if b else TOK_FALSE for b in rule]
        chosen_pairs = rng.sample(range(N_PAIRS), 4)
        for k in chosen_pairs:
            r_toks[2 * k + rng.randint(0, 1)] = TOK_EMPTY
    else:
        raise ValueError(f"Unknown support_mode={support_mode!r}")

    inp = [*r_toks, TOK_SEP, *corridor]
    assert len(inp) == LOOPFACTOR_SEQ_LEN

    tgt = list(inp)
    lmask = [0] * LOOPFACTOR_SEQ_LEN
    for j in range(CORRIDOR_LEN):
        pos = N_COLORS + 1 + j
        tgt[pos] = TOK_TRUE if reach[j] else TOK_FALSE
        lmask[pos] = 1

    # Strict type-domain-only initial lattice: {TOK_FALSE, TOK_TRUE} on supervised corridor slots (Law 1)
    cmask: list[list[bool]] = []
    for pos in range(LOOPFACTOR_SEQ_LEN):
        if lmask[pos]:
            cmask.append([v in (TOK_FALSE, TOK_TRUE) for v in range(VOCAB_SIZE)])
        else:
            cmask.append([True] * VOCAB_SIZE)

    ch = _sha256_obj(
        {
            "fam": "loopfactor_2x2_corridor",
            "rule_id": rule_id,
            "corridor": corridor,
            "support_mode": support_mode,
        }
    )
    return ReasoningExample(
        example_id=example_id,
        root_id=root_id,
        task_family="loopfactor_2x2",
        task_id=0,  # ZERO puzzle-ID cheating: constant task_id=0 for every rule and cell!
        split=split,
        difficulty=round(depth / float(CORRIDOR_LEN - 1), 4),
        difficulty_tier="hard" if depth >= 12 else ("medium" if depth >= 6 else "easy"),
        input_ids=inp,
        target_ids=tgt,
        loss_mask=lmask,
        intermediate_targets=[],
        constraint_mask=cmask,
        verifier_passed=True,
        canonical_hash=ch,
        subskill=cell,
        metadata={
            "cell": cell,
            "rule_id": rule_id,
            "rule": list(rule),
            "start_pos": p0,
            "goal_pos": goal,
            "depth": depth,
            "is_pos": is_pos,
            "corridor": list(corridor),
            "reach": list(reach),
            "final_hop_pos": N_COLORS + 1 + goal,
            "final_hop_target": TOK_TRUE if is_pos else TOK_FALSE,
            "support_mode": support_mode,
        },
    )


def verify_loopfactor_example(ex: ReasoningExample, pred_ids: list[int]) -> dict[str, bool]:
    """Independent exact verifier returning both goal-cell exactness and full 16-cell corridor exactness."""
    rule = tuple(int(v) for v in ex.metadata["rule"])
    corridor = [int(v) for v in ex.metadata["corridor"]]
    start_pos = int(ex.metadata["start_pos"])
    goal_pos = int(ex.metadata["goal_pos"])
    gold_reach = evaluate_corridor_reachability(corridor, rule, start_pos)
    if len(pred_ids) != LOOPFACTOR_SEQ_LEN:
        return {"final_hop_exact": False, "trace_exact": False}
    off = N_COLORS + 1
    gold_toks = [TOK_TRUE if r else TOK_FALSE for r in gold_reach]
    pred_toks = [int(pred_ids[off + j]) for j in range(CORRIDOR_LEN)]
    return {
        "final_hop_exact": pred_toks[goal_pos] == gold_toks[goal_pos],
        "trace_exact": pred_toks == gold_toks,
    }


@dataclass
class LoopFactorBundle:
    """Complete zero-leakage LoopFactor-2x2 training, evaluation, control, and TTT bundle."""

    train: list[ReasoningExample]
    eval_cells: dict[str, list[ReasoningExample]]
    zero_support_controls: dict[str, list[ReasoningExample]]
    partial_support_controls: dict[str, list[ReasoningExample]]
    ttt_episodes: list[dict[str, Any]]
    rule_partition_counts: dict[str, int] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)


def build_loopfactor_bundle(
    *,
    train_size: int = 4800,
    eval_per_cell: int = 128,
    n_ttt_rules: int = 12,
    ttt_support_n: int = 32,
    ttt_query_n: int = 16,
    seed: int = 20261217,
) -> LoopFactorBundle:
    """Build deterministic, zero-leakage LoopFactor-2x2 bundle factoring Utilization vs Meta-Learning."""
    parts = partition_color_rules()
    theta_0: tuple[int, ...] = parts["fixed"]
    train_rules: list[tuple[int, ...]] = parts["train"]
    ood_rules: list[tuple[int, ...]] = parts["ood"]

    rng = random.Random(seed)
    seen_train_corridors: set[tuple[str, tuple[int, ...]]] = set()

    def _fixed_bucket(corr: tuple[int, ...]) -> int:
        return int(_sha256_obj({"fixed_corr": list(corr)})[:8], 16) % 100

    # 1. Training set: 25% fixed anchor rule theta_0 (bucket < 55 on shallow depths) + 75% Theta_train,
    #    ONLY at D in {2, 4, 6, 8}! Include 15% partial-support examples on Theta_train.
    train_examples: list[ReasoningExample] = []
    for idx in range(train_size):
        is_fixed = (idx % 4) == 0
        depth = TRAIN_DEPTHS[idx % len(TRAIN_DEPTHS)]
        if is_fixed:
            rule = theta_0
            r_id = "fixed_theta0"
            cell = "train_fixed"
            sup_mode = "full"
            while True:
                p0, goal, is_pos, corr, reach = _sample_corridor_instance(rule, depth, rng)
                if depth not in SHALLOW_DEPTHS or _fixed_bucket(tuple(corr)) < 55:
                    break
        else:
            r_idx = rng.randrange(len(train_rules))
            rule = train_rules[r_idx]
            r_id = f"train_rule_{r_idx:03d}"
            cell = "train_meta"
            sup_mode = "partial" if rng.random() < 0.15 else "full"
            p0, goal, is_pos, corr, reach = _sample_corridor_instance(rule, depth, rng)

        seen_train_corridors.add((r_id, tuple(corr)))
        train_examples.append(
            _build_example(
                example_id=f"lf:train:{idx:05d}",
                root_id=f"lf:train_root:{idx:05d}",
                split="train",
                cell=cell,
                rule_id=r_id,
                rule=rule,
                p0=p0,
                goal=goal,
                is_pos=is_pos,
                corridor=corr,
                reach=reach,
                support_mode=sup_mode,
                rng=rng,
            )
        )

    # 2. 2x2 Evaluation Cells (disjoint corridors on theta_0 bucket >= 55; disjoint rules Theta_ood on novel!)
    def _sample_cell(
        cell: str,
        rules: list[tuple[str, tuple[int, ...]]],
        depths: tuple[int, ...],
        n_items: int,
        support_mode: str,
    ) -> list[ReasoningExample]:
        items: list[ReasoningExample] = []
        used_local: set[tuple[str, tuple[int, ...]]] = set()
        attempt = 0
        while len(items) < n_items:
            attempt += 1
            r_id, rule = rules[len(items) % len(rules)]
            depth = depths[len(items) % len(depths)]
            p0, goal, is_pos, corr, reach = _sample_corridor_instance(rule, depth, rng)
            sig = (r_id, tuple(corr))
            if r_id == "fixed_theta0" and depth in SHALLOW_DEPTHS and _fixed_bucket(tuple(corr)) < 55:
                continue
            if (sig in seen_train_corridors or sig in used_local) and attempt < n_items * 80:
                continue
            used_local.add(sig)
            items.append(
                _build_example(
                    example_id=f"lf:{cell}:{support_mode}:{len(items):04d}",
                    root_id=f"lf:eval_root:{cell}:{support_mode}:{len(items):04d}",
                    split="dev_eval",
                    cell=cell,
                    rule_id=r_id,
                    rule=rule,
                    p0=p0,
                    goal=goal,
                    is_pos=is_pos,
                    corridor=corr,
                    reach=reach,
                    support_mode=support_mode,
                    rng=rng,
                )
            )
        return items

    fixed_list = [("fixed_theta0", theta_0)]
    ood_list = [(f"ood_rule_{i:03d}", r) for i, r in enumerate(ood_rules)]

    eval_cells = {
        "fixed_shallow": _sample_cell("fixed_shallow", fixed_list, SHALLOW_DEPTHS, eval_per_cell, "full"),
        "fixed_deep": _sample_cell("fixed_deep", fixed_list, DEEP_DEPTHS, eval_per_cell, "full"),
        "novel_shallow": _sample_cell("novel_shallow", ood_list, SHALLOW_DEPTHS, eval_per_cell, "full"),
        "novel_deep": _sample_cell("novel_deep", ood_list, DEEP_DEPTHS, eval_per_cell, "full"),
    }

    # 3. K=0 zero-support controls (exact 50.0% chance floor for novel_shallow_k0, weight-mem test for fixed_deep_k0)
    zero_support_controls = {
        "fixed_deep_k0": _sample_cell("fixed_deep_k0", fixed_list, DEEP_DEPTHS, eval_per_cell, "none"),
        "novel_shallow_k0": _sample_cell("novel_shallow_k0", ood_list, SHALLOW_DEPTHS, eval_per_cell, "none"),
    }

    # 4. Partial-support CSP controls (4 masked complementary pair-bits -> uniquely recoverable via twin rule!)
    partial_support_controls = {
        "novel_shallow_partial": _sample_cell("novel_shallow_partial", ood_list, SHALLOW_DEPTHS, eval_per_cell, "partial"),
        "novel_deep_partial": _sample_cell("novel_deep_partial", ood_list, DEEP_DEPTHS, eval_per_cell, "partial"),
    }

    # 5. Test-Time Training (TTT) Meta-Adaptation Episodes on unseen OOD rules (K=0 forces weight-space rule learning!)
    ttt_episodes: list[dict[str, Any]] = []
    for e_idx in range(min(n_ttt_rules, len(ood_list))):
        r_id, rule = ood_list[e_idx]
        sup_sigs: set[tuple[int, ...]] = set()
        sup_exs: list[ReasoningExample] = []
        while len(sup_exs) < ttt_support_n:
            d = SHALLOW_DEPTHS[len(sup_exs) % len(SHALLOW_DEPTHS)]
            p0, goal, is_pos, corr, reach = _sample_corridor_instance(rule, d, rng)
            if tuple(corr) in sup_sigs:
                continue
            sup_sigs.add(tuple(corr))
            sup_exs.append(
                _build_example(
                    example_id=f"lf:ttt_sup:{e_idx}:{len(sup_exs):03d}",
                    root_id=f"lf:ttt_sup_root:{e_idx}:{len(sup_exs):03d}",
                    split="dev_diagnostic",
                    cell="ttt_support",
                    rule_id=r_id,
                    rule=rule,
                    p0=p0,
                    goal=goal,
                    is_pos=is_pos,
                    corridor=corr,
                    reach=reach,
                    support_mode="none",
                    rng=rng,
                )
            )
        qry_shallow: list[ReasoningExample] = []
        qry_deep: list[ReasoningExample] = []
        for q_i in range(ttt_query_n):
            while True:
                p0, goal, is_pos, corr, reach = _sample_corridor_instance(
                    rule, SHALLOW_DEPTHS[q_i % len(SHALLOW_DEPTHS)], rng
                )
                if tuple(corr) not in sup_sigs:
                    break
            qry_shallow.append(
                _build_example(
                    example_id=f"lf:ttt_qsh:{e_idx}:{q_i:03d}",
                    root_id=f"lf:ttt_qsh_root:{e_idx}:{q_i:03d}",
                    split="dev_eval",
                    cell="ttt_query_shallow",
                    rule_id=r_id,
                    rule=rule,
                    p0=p0,
                    goal=goal,
                    is_pos=is_pos,
                    corridor=corr,
                    reach=reach,
                    support_mode="none",
                    rng=rng,
                )
            )
            p0_d, goal_d, is_pos_d, corr_d, reach_d = _sample_corridor_instance(
                rule, DEEP_DEPTHS[q_i % len(DEEP_DEPTHS)], rng
            )
            qry_deep.append(
                _build_example(
                    example_id=f"lf:ttt_qdp:{e_idx}:{q_i:03d}",
                    root_id=f"lf:ttt_qdp_root:{e_idx}:{q_i:03d}",
                    split="dev_eval",
                    cell="ttt_query_deep",
                    rule_id=r_id,
                    rule=rule,
                    p0=p0_d,
                    goal=goal_d,
                    is_pos=is_pos_d,
                    corridor=corr_d,
                    reach=reach_d,
                    support_mode="none",
                    rng=rng,
                )
            )
        ttt_episodes.append(
            {
                "rule_id": r_id,
                "support": sup_exs,
                "query_shallow": qry_shallow,
                "query_deep": qry_deep,
            }
        )

    # Zero-leakage & oracle parity audit
    tr_hashes = {ex.canonical_hash for ex in train_examples}
    ev_hashes = {ex.canonical_hash for lst in eval_cells.values() for ex in lst}
    overlap = len(tr_hashes & ev_hashes)
    tr_rule_set = {ex.metadata["rule_id"] for ex in train_examples}
    novel_rule_set = {
        ex.metadata["rule_id"]
        for c_name in ("novel_shallow", "novel_deep")
        for ex in eval_cells[c_name]
    }
    rule_overlap = len(tr_rule_set & novel_rule_set)
    oracle_ok = all(
        verify_loopfactor_example(ex, ex.target_ids)["trace_exact"]
        for lst in eval_cells.values()
        for ex in lst
    )

    return LoopFactorBundle(
        train=train_examples,
        eval_cells=eval_cells,
        zero_support_controls=zero_support_controls,
        partial_support_controls=partial_support_controls,
        ttt_episodes=ttt_episodes,
        rule_partition_counts={
            "fixed": 1,
            "train": len(train_rules),
            "dev": len(parts["dev"]),
            "ood": len(ood_rules),
        },
        audit={
            "train_eval_hash_overlap": overlap,
            "train_novel_rule_overlap": rule_overlap,
            "oracle_parity": oracle_ok,
            "clean": overlap == 0 and rule_overlap == 0 and oracle_ok,
        },
    )


# =========================================================================
# TEXT-PROMPT ALGEBRAIC PROBE HELPERS (USED BY LIVE BASIL-1B XDNA2 NPU CAMPAIGN C)
# =========================================================================

def evaluate_latin_chain(table: tuple[int, ...], c0: int, controls: list[int] | tuple[int, ...]) -> list[int]:
    """Roll 4x4 Latin-square chain c_t = f_theta(c_{t-1}, u_t) for LLM text probing."""
    state = int(c0)
    trace: list[int] = []
    for u in controls:
        state = int(table[(state - 1) * 4 + (int(u) - 1)])
        trace.append(state)
    return trace


def build_text_latin_probe_cases(per_cell: int = 16, seed: int = 20261217) -> dict[str, list[tuple[str, int]]]:
    """Build deterministic ~85-token text prompts for live Basil-1B NPU elastic-loop probing.

    Compares familiar modular arithmetic (``known_mod``) vs unseen 4x4 Latin-square Cayley
    tables (``table``) across shallow (D=2,3) vs deep (D=5..8) sequential compositions.
    """
    rng = random.Random(seed)
    mod_table = tuple(((a + b) % 4) + 1 for a in range(4) for b in range(4))
    # Deterministic set of non-commutative 4x4 Latin squares via cyclic row shifts + column permutations
    base_sq = [
        (2, 1, 4, 3, 1, 4, 3, 2, 4, 3, 2, 1, 3, 2, 1, 4),
        (3, 4, 1, 2, 4, 1, 2, 3, 2, 3, 4, 1, 1, 2, 3, 4),
        (4, 3, 2, 1, 2, 1, 4, 3, 1, 4, 3, 2, 3, 2, 1, 4),
        (2, 3, 4, 1, 3, 1, 2, 4, 4, 2, 1, 3, 1, 4, 3, 2),
    ]

    def _render(table: tuple[int, ...], c0: int, controls: list[int], mode: str) -> str:
        depth = len(controls)
        ctrl_str = ", ".join(str(u) for u in controls)
        if mode == "known_mod":
            return (
                "Rule: f(s, u) = ((s + u - 1) mod 4) + 1 (always in 1..4).\n"
                f"Start s0 = {c0}. Apply s_t = f(s_{{t-1}}, u_t) for u = [{ctrl_str}] ({depth} steps).\n"
                f"Return ONLY: ANSWER: <integer 1-4 for s_{depth}>"
            )
        rows = [f"s={r + 1}: " + " ".join(str(table[r * 4 + c]) for c in range(4)) for r in range(4)]
        return (
            f"Transition table f(s, u) for u=1,2,3,4: {' | '.join(rows)}\n"
            f"Start s0 = {c0}. Compute s_t = f(s_{{t-1}}, u_t) sequentially for u = [{ctrl_str}] ({depth} steps).\n"
            f"Return ONLY: ANSWER: <integer 1-4 for s_{depth}>"
        )

    out: dict[str, list[tuple[str, int]]] = {}
    for cell_key, depths, mode in (
        ("fixed_shallow", (2, 3), "known_mod"),
        ("fixed_deep", (5, 6, 7, 8), "known_mod"),
        ("novel_shallow", (2, 3), "table"),
        ("novel_deep", (5, 6, 7, 8), "table"),
    ):
        items: list[tuple[str, int]] = []
        for i in range(per_cell):
            d = depths[i % len(depths)]
            c0 = rng.randint(1, 4)
            ctrls = [rng.randint(1, 4) for _ in range(d)]
            tbl = mod_table if mode == "known_mod" else base_sq[i % len(base_sq)]
            gold = evaluate_latin_chain(tbl, c0, ctrls)[-1]
            items.append((_render(tbl, c0, ctrls, mode), gold))
        out[cell_key] = items
    return out
