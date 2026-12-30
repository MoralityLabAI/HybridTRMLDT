"""Verified Stagecraft Spool-Gate Navigation & Counterfactual-Repair Trajectory Engine.

Wraps the verbatim pinned Stagecraft engine (GPTStoryworld @ acda4eb9) with:
  1. Strict cryptographic sealed-reserve firewall (blocks `sealed_confirm` unconditionally).
  2. Exact zero-leakage public state machine (`StagecraftSearchEnv`) supporting:
     - Legal encounter selection (`ASSIGN(g, k)`)
     - Hypergraph obligation tracking across W1..W4
     - Complete chronological backtracking (`BACKTRACK`)
     - Exact verified completion (`STOP_SAT`) and certified unsatisfiability (`DECIDE_UNSAT`)
     - Counterfactual mid-show repair with immutable performed past gates
  3. Fixed-length L=42 lossless tokenization (`VOCAB_SIZE=208`) and 20-slot verified
     state-transition supervision (`action`, `decision_type`, `focus_gate`, `verdict`,
     `next_assign[0..5]`, `next_oblig_unassigned[0..9]`).
  4. Streaming trajectory generator for progressive curricula (W1-W2 -> W3-W4 ->
     fresh-world topology `red_proscenium`), keeping `automaton_promptbook` strictly
     held out as a permanent OOD constraint-graph topology.
  5. Closed-loop batched & B=1 latency rollout evaluator verified independently by
     `StagecraftOracle.verify(public_puzzle, proposal)`.
"""

from __future__ import annotations

import hashlib
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Iterator

import numpy as np
import torch

from . import stagecraft_engine_pinned as sce

# ---------------------------------------------------------------------------
# Constants & Token Vocabulary (L=54, VOCAB_SIZE=208, zero truncation for G=6, M<=16)
# ---------------------------------------------------------------------------
NUM_GATES = 6
MAX_TAKES = 4
MAX_OBLIGATIONS = 16
SEQ_LEN = 54
SUPERVISED_SLOTS = 26
VOCAB_SIZE = 208

# Input token ranges
TOK_PAD = 0
TOK_MODE_BASE = 1          # 1..4 = NAV W1..W4, 5..8 = REPAIR W1..W4
TOK_STACK_BASE = 9         # 9..15 = stack_depth 0..6
TOK_BT_NONE = 16           # 16 = no open branch, 17..22 = backtrack target gate 0..5
TOK_UNASSIGNED_BASE = 23   # 23..29 = unassigned count 0..6

TOK_G_OPEN = 30            # 30 = OPEN
TOK_G_LOCKED_BASE = 31     # 31..34 = LOCKED T0..T3 (also reused for target NEXT_ASSIGN T0..T3)
TOK_G_STACK_BASE = 35      # 35..58 = stack_pos p (0..5) * 4 + take k (0..3)

TOK_MASK_BASE = 59         # 59..74 = 4-bit legal mask 0..15
TOK_PREF_DEG_BASE = 75     # 75..94 = pref_idx (0..3=T0..3, 4=NONE) * 4 + deg_idx (0..3)

TOK_OBLIG_PAD = 95         # 95..100: PAD, SAT, VIOL, FORCED_1, OPEN_2, OPEN_3P
TOK_OBLIG_SAT = 96
TOK_OBLIG_VIOL = 97
TOK_OBLIG_FORCED1 = 98
TOK_OBLIG_OPEN2 = 99
TOK_OBLIG_OPEN3P = 100
TOK_SCOPE_BASE = 101       # 101..164 = 6-bit hyperedge scope mask 0..63

# Output supervised token ranges (disjoint from input except reused next-assign/oblig tokens)
TOK_ACT_ASSIGN_BASE = 165  # 165..188 = ASSIGN(g, k) = 165 + g*4 + k
TOK_ACT_BACKTRACK = 189
TOK_ACT_STOP_SAT = 190
TOK_ACT_DECIDE_UNSAT = 191

TOK_DTYPE_FORCED = 192
TOK_DTYPE_BRANCH = 193
TOK_DTYPE_REPAIR_KEEP = 194
TOK_DTYPE_BACKTRACK = 195
TOK_DTYPE_TERMINAL = 196

TOK_FOCUS_NONE = 197       # 197 = NONE, 198..203 = gate 0..5
TOK_VERDICT_CONTINUE = 204
TOK_VERDICT_BACKTRACK = 205
TOK_VERDICT_SAT = 206
TOK_VERDICT_UNSAT = 207

# Output target NEXT_OBLIG_UNASSIGNED tokens (positions 10..19)
TOK_NEXT_OBLIG_PAD = 95
TOK_NEXT_OBLIG_0 = 96
TOK_NEXT_OBLIG_1 = 97
TOK_NEXT_OBLIG_2 = 98
TOK_NEXT_OBLIG_3P = 99

ACTION_TOKEN_IDS = list(range(TOK_ACT_ASSIGN_BASE, TOK_ACT_DECIDE_UNSAT + 1))

# Distinct storyworld topologies (from GPTStoryworld @ acda4eb9)
TRAIN_BASE_STRUCTURES = ("venetian_clockwork", "jacobean_alchemist")
CURRICULUM_FRESH_STRUCTURE = "red_proscenium"
HELD_OUT_OOD_STRUCTURE = "automaton_promptbook"
ALL_STRUCTURES = TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE)

# Strictly disjoint root-index bands (zero overlap; zero sealed_confirm access)
ROOT_BANDS = {
    "train_stream": (100_000, 499_999),
    "dev": (500_000, 599_999),
    "holdout": (600_000, 699_999),
    "ood": (700_000, 799_999),
}

# Position-aligned supervised target slots inside SEQ_LEN=54:
#   0..3: ACTION, DECISION_TYPE, FOCUS_GATE, ENGINE_VERDICT
#   4 + 3*g (g=0..5): NEXT_ASSIGN[g] aligned directly over GATE_ASSIGN_AND_ORDER[g]
#   22 + 2*m (m=0..15): NEXT_OBLIG_UNASSIGNED[m] aligned directly over OBLIG_STATUS[m]
GATE_NEXT_POSITIONS = [4 + 3 * g for g in range(NUM_GATES)]
OBLIG_NEXT_POSITIONS = [22 + 2 * m for m in range(MAX_OBLIGATIONS)]
SUPERVISED_POSITIONS = [0, 1, 2, 3] + GATE_NEXT_POSITIONS + OBLIG_NEXT_POSITIONS

# Slot loss weights aligned to SUPERVISED_POSITIONS
SLOT_LOSS_WEIGHTS = [
    4.0,  # pos 0: primary action (ASSIGN(g,k) / BACKTRACK / STOP_SAT / DECIDE_UNSAT)
    1.0,  # pos 1: decision type
    1.5,  # pos 2: focus / backtrack gate
    1.5,  # pos 3: post-transition engine verdict
    # pos 4 + 3*g: exact verified next_assign[0..5]
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    # pos 22 + 2*m: exact verified next_oblig_unassigned[0..15]
    0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
    0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75, 0.75,
]


# ---------------------------------------------------------------------------
# Sealed-Reserve Firewall Keyring
# ---------------------------------------------------------------------------
class SafeStagecraftKeyring:
    """Wraps StagecraftKeyring and unconditionally blocks `sealed_confirm`."""

    def __init__(self, secret_seed: str = "STAGECRAFT-TRM-COMPACT-01-OPEN-DEV") -> None:
        self._inner = sce.StagecraftKeyring.deterministic_for_dev_tests(secret_seed)
        self.sealed_confirm_attempts = 0
        self.issued_roots: set[tuple[str, int]] = set()

    def derive_root_key(
        self,
        split: str,
        root_index: int,
        unseal_attestation: dict[str, Any] | None = None,
    ) -> bytes:
        if split == "sealed_confirm":
            self.sealed_confirm_attempts += 1
            raise PermissionError("STAGECRAFT-TRM-COMPACT-01 forbids all sealed_confirm access.")
        mapped_split = "train" if split in ("train", "dev") else "fresh_transfer"
        self.issued_roots.add((mapped_split, int(root_index)))
        return self._inner.derive_root_key(mapped_split, root_index, unseal_attestation=None)


# ---------------------------------------------------------------------------
# Action Codec Helpers
# ---------------------------------------------------------------------------
def encode_action(kind: str, gate: int = -1, take: int = -1) -> int:
    if kind == "ASSIGN":
        return TOK_ACT_ASSIGN_BASE + gate * MAX_TAKES + take
    if kind == "BACKTRACK":
        return TOK_ACT_BACKTRACK
    if kind == "STOP_SAT":
        return TOK_ACT_STOP_SAT
    if kind == "DECIDE_UNSAT":
        return TOK_ACT_DECIDE_UNSAT
    raise ValueError(f"Unknown action kind: {kind!r}")


def decode_action(tok: int) -> tuple[str, int, int]:
    if TOK_ACT_ASSIGN_BASE <= tok < TOK_ACT_ASSIGN_BASE + NUM_GATES * MAX_TAKES:
        idx = tok - TOK_ACT_ASSIGN_BASE
        return "ASSIGN", idx // MAX_TAKES, idx % MAX_TAKES
    if tok == TOK_ACT_BACKTRACK:
        return "BACKTRACK", -1, -1
    if tok == TOK_ACT_STOP_SAT:
        return "STOP_SAT", -1, -1
    if tok == TOK_ACT_DECIDE_UNSAT:
        return "DECIDE_UNSAT", -1, -1
    return "INVALID", -1, -1


def puzzle_structural_fingerprint(public_puzzle: dict[str, Any]) -> str:
    """Canonical SHA-256 of puzzle constraint tables (for split-disjointness audit)."""
    h = hashlib.sha256()
    h.update(f"{public_puzzle['structure_id']}:{public_puzzle['G']}:{public_puzzle['K']}:{public_puzzle['target_width']}".encode())
    h.update(str(sorted((int(k), int(v)) for k, v in (public_puzzle.get("locked_gates") or {}).items())).encode())
    h.update(str(sorted((int(k), sorted(v)) for k, v in (public_puzzle.get("forbidden_candidates") or {}).items())).encode())
    for c in public_puzzle["constraints"]:
        h.update(str(c["scope"]).encode())
        h.update(str(c["allowed_tuples"]).encode())
    return h.hexdigest()[:24]


# ---------------------------------------------------------------------------
# Exact Zero-Leakage Stagecraft Spool-Gate Search Environment
# ---------------------------------------------------------------------------
class StagecraftSearchEnv:
    """Deterministic closed-loop search & repair environment driven purely by `public_puzzle`.

    Uses ONLY public constraints, public staging quality, locked past gates, forbidden
    disruption candidates, and the agent's own decision stack. Never inspects private
    manifests or solutions.
    """

    def __init__(self, public_puzzle: dict[str, Any]) -> None:
        self.puzzle = public_puzzle
        self.G = int(public_puzzle["G"])
        self.K = int(public_puzzle["K"])
        self.W = int(public_puzzle["target_width"])
        assert self.G == NUM_GATES, f"Expected G={NUM_GATES}, got {self.G}"
        assert 3 <= self.K <= MAX_TAKES, f"Unsupported K={self.K}"

        self.constraints = sce._attach_allowed_sets(public_puzzle["constraints"])
        assert len(self.constraints) <= MAX_OBLIGATIONS, (
            f"Puzzle has {len(self.constraints)} constraints > MAX_OBLIGATIONS={MAX_OBLIGATIONS}"
        )
        self.g_to_c: list[list[int]] = [[] for _ in range(self.G)]
        self.scope_masks: list[int] = []
        for cid, c in enumerate(self.constraints):
            m = 0
            for g in c["scope"]:
                self.g_to_c[g].append(cid)
                m |= 1 << g
            self.scope_masks.append(m)

        self.locked: dict[int, int] = {
            int(k): int(v) for k, v in (public_puzzle.get("locked_gates") or {}).items()
        }
        self.forbidden: dict[int, set[int]] = {
            int(k): {int(x) for x in v}
            for k, v in (public_puzzle.get("forbidden_candidates") or {}).items()
        }
        self.orig_traj: list[int] | None = (
            [int(x) for x in public_puzzle["original_trajectory"]]
            if public_puzzle.get("original_trajectory") is not None
            else None
        )
        self.is_repair = self.orig_traj is not None
        self.cut_gate = int(public_puzzle.get("disruption_gate", 0)) if self.is_repair else -1

        self.qualities: list[list[float]] = [
            [float(c["staging_quality"]) for c in public_puzzle["gates"][g]["candidates"]]
            for g in range(self.G)
        ]
        self.deg_buckets: list[int] = [min(4, max(1, len(self.g_to_c[g]))) - 1 for g in range(self.G)]
        self.reset()

    def reset(self) -> None:
        self.assign: list[int] = [self.locked.get(g, -1) for g in range(self.G)]
        self.stack: list[tuple[int, int]] = []  # (gate, take)
        self.stack_pos_by_gate: list[int] = [-1] * self.G
        self.dead_at_depth: list[dict[int, set[int]]] = [defaultdict(set)]
        self.done = False
        self.terminal_proposal: list[int] | str | None = None
        self.illegal_reason: str | None = None
        self.steps_taken = 0
        self.backtracks_taken = 0

    def clone(self) -> StagecraftSearchEnv:
        env = object.__new__(StagecraftSearchEnv)
        env.puzzle = self.puzzle
        env.G = self.G
        env.K = self.K
        env.W = self.W
        env.constraints = self.constraints
        env.g_to_c = self.g_to_c
        env.scope_masks = self.scope_masks
        env.locked = self.locked
        env.forbidden = self.forbidden
        env.orig_traj = self.orig_traj
        env.is_repair = self.is_repair
        env.cut_gate = self.cut_gate
        env.qualities = self.qualities
        env.deg_buckets = self.deg_buckets
        env.assign = list(self.assign)
        env.stack = list(self.stack)
        env.stack_pos_by_gate = list(self.stack_pos_by_gate)
        env.dead_at_depth = [
            defaultdict(set, {g: set(vs) for g, vs in d.items()}) for d in self.dead_at_depth
        ]
        env.done = self.done
        env.terminal_proposal = self.terminal_proposal
        env.illegal_reason = self.illegal_reason
        env.steps_taken = self.steps_taken
        env.backtracks_taken = self.backtracks_taken
        return env

    def _is_locally_consistent(self, gate: int, take: int, assign_vec: list[int]) -> bool:
        """Strictly 1-step local check: compatible with every constraint whose OTHER gates are assigned."""
        for cid in self.g_to_c[gate]:
            c = self.constraints[cid]
            scope = c["scope"]
            tup = []
            all_other_assigned = True
            for g in scope:
                if g == gate:
                    tup.append(take)
                else:
                    v = assign_vec[g]
                    if v < 0:
                        all_other_assigned = False
                        break
                    tup.append(v)
            if all_other_assigned and tuple(tup) not in c["_allowed_set"]:
                return False
        return True

    def _legal_takes_at_state(
        self,
        gate: int,
        assign_vec: list[int],
        dead_map: dict[int, set[int]],
    ) -> list[int]:
        if assign_vec[gate] >= 0:
            return []
        bans = self.forbidden.get(gate, set())
        dead = dead_map.get(gate, set())
        out: list[int] = []
        for k in range(self.K):
            if k in bans or k in dead:
                continue
            if self._is_locally_consistent(gate, k, assign_vec):
                out.append(k)
        return out

    def legal_mask(self, gate: int) -> int:
        if self.assign[gate] >= 0:
            return 0
        depth = len(self.stack)
        mask = 0
        for k in self._legal_takes_at_state(gate, self.assign, self.dead_at_depth[depth]):
            mask |= 1 << k
        return mask

    def _preferred_take_from_mask(self, gate: int, mask: int) -> int:
        if mask == 0:
            return -1
        cands = [k for k in range(self.K) if (mask >> k) & 1]
        if self.is_repair and self.orig_traj is not None and gate >= self.cut_gate:
            if self.orig_traj[gate] in cands:
                return self.orig_traj[gate]
        # Otherwise pick highest public staging_quality, breaking ties by lowest index
        return min(cands, key=lambda k: (-self.qualities[gate][k], k))

    def _find_backtrack_frame_index(self) -> int:
        """Return topmost stack index i where popping to depth i and banning stack[i][1]
        leaves >=1 untried locally-consistent alternative at gate stack[i][0]; else -1."""
        if not self.stack:
            return -1
        # Reconstruct prefix assignments incrementally (G <= 6 -> microseconds!)
        prefix = [self.locked.get(g, -1) for g in range(self.G)]
        best_i = -1
        for i, (g_i, k_i) in enumerate(self.stack):
            # At depth i, gate g_i is open; check if any take != k_i is still legal
            bans = self.forbidden.get(g_i, set())
            dead = self.dead_at_depth[i].get(g_i, set())
            has_alt = False
            for k in range(self.K):
                if k == k_i or k in bans or k in dead:
                    continue
                if self._is_locally_consistent(g_i, k, prefix):
                    has_alt = True
                    break
            if has_alt:
                best_i = i
            prefix[g_i] = k_i
        return best_i

    def obligation_statuses(self) -> tuple[list[int], list[int], bool]:
        """Compute public status token and unassigned-count bucket for each of the 10 obligation slots."""
        status_toks: list[int] = []
        unassigned_toks: list[int] = []
        any_violated = False
        for m in range(MAX_OBLIGATIONS):
            if m >= len(self.constraints):
                status_toks.append(TOK_OBLIG_PAD)
                unassigned_toks.append(TOK_NEXT_OBLIG_PAD)
                continue
            c = self.constraints[m]
            scope = c["scope"]
            unassigned = [g for g in scope if self.assign[g] < 0]
            nu = len(unassigned)
            if nu == 0:
                tup = tuple(self.assign[g] for g in scope)
                if tup in c["_allowed_set"]:
                    status_toks.append(TOK_OBLIG_SAT)
                else:
                    status_toks.append(TOK_OBLIG_VIOL)
                    any_violated = True
                unassigned_toks.append(TOK_NEXT_OBLIG_0)
            elif nu == 1:
                status_toks.append(TOK_OBLIG_FORCED1)
                unassigned_toks.append(TOK_NEXT_OBLIG_1)
            elif nu == 2:
                status_toks.append(TOK_OBLIG_OPEN2)
                unassigned_toks.append(TOK_NEXT_OBLIG_2)
            else:
                status_toks.append(TOK_OBLIG_OPEN3P)
                unassigned_toks.append(TOK_NEXT_OBLIG_3P)
        return status_toks, unassigned_toks, any_violated

    def encode_observation(self) -> tuple[list[int], dict[str, Any]]:
        """Encode current public state into exact L=42 token sequence (zero oracle leakage)."""
        bt_idx = self._find_backtrack_frame_index()
        bt_gate = self.stack[bt_idx][0] if bt_idx >= 0 else -1
        unassigned_count = sum(1 for v in self.assign if v < 0)

        toks: list[int] = [
            TOK_MODE_BASE + (4 if self.is_repair else 0) + (self.W - 1),
            TOK_STACK_BASE + min(self.G, len(self.stack)),
            TOK_BT_NONE if bt_gate < 0 else (TOK_BT_NONE + 1 + bt_gate),
            TOK_UNASSIGNED_BASE + unassigned_count,
        ]

        masks: list[int] = []
        prefs: list[int] = []
        any_wipeout = False
        for g in range(self.G):
            v = self.assign[g]
            if v < 0:
                state_tok = TOK_G_OPEN
                mask = self.legal_mask(g)
                if mask == 0:
                    any_wipeout = True
                pref = self._preferred_take_from_mask(g, mask)
            elif g in self.locked:
                state_tok = TOK_G_LOCKED_BASE + v
                mask = 0
                pref = -1
            else:
                sp = self.stack_pos_by_gate[g]
                state_tok = TOK_G_STACK_BASE + sp * MAX_TAKES + v
                mask = 0
                pref = -1
            masks.append(mask)
            prefs.append(pref)
            pref_idx = pref if pref >= 0 else 4
            toks.append(state_tok)
            toks.append(TOK_MASK_BASE + mask)
            toks.append(TOK_PREF_DEG_BASE + pref_idx * 4 + self.deg_buckets[g])

        oblig_status, oblig_unassigned, any_violated = self.obligation_statuses()
        for m in range(MAX_OBLIGATIONS):
            toks.append(oblig_status[m])
            scope_m = self.scope_masks[m] if m < len(self.scope_masks) else 0
            toks.append(TOK_SCOPE_BASE + scope_m)

        assert len(toks) == SEQ_LEN
        meta = {
            "bt_idx": bt_idx,
            "bt_gate": bt_gate,
            "unassigned_count": unassigned_count,
            "masks": masks,
            "prefs": prefs,
            "any_wipeout": any_wipeout,
            "any_violated": any_violated,
            "oblig_unassigned": oblig_unassigned,
        }
        return toks, meta

    def expert_action_and_metadata(self) -> tuple[int, int, int, int]:
        """Exact deterministic verified policy computable purely from the L=42 public state.

        Returns `(action_tok, dtype_tok, focus_tok, verdict_tok)`.
        """
        _, meta = self.encode_observation()
        dead_end = meta["any_wipeout"] or meta["any_violated"]
        if dead_end:
            if meta["bt_gate"] >= 0:
                return (
                    TOK_ACT_BACKTRACK,
                    TOK_DTYPE_BACKTRACK,
                    TOK_FOCUS_NONE + 1 + meta["bt_gate"],
                    TOK_VERDICT_BACKTRACK,
                )
            return (
                TOK_ACT_DECIDE_UNSAT,
                TOK_DTYPE_TERMINAL,
                TOK_FOCUS_NONE,
                TOK_VERDICT_UNSAT,
            )

        if meta["unassigned_count"] == 0:
            return (
                TOK_ACT_STOP_SAT,
                TOK_DTYPE_TERMINAL,
                TOK_FOCUS_NONE,
                TOK_VERDICT_SAT,
            )

        # Pick MRV gate (fewest legal takes), breaking ties by highest constraint degree, then lowest gate
        open_gates = [g for g in range(self.G) if self.assign[g] < 0]
        chosen_g = min(
            open_gates,
            key=lambda g: (bin(meta["masks"][g]).count("1"), -self.deg_buckets[g], g),
        )
        chosen_k = meta["prefs"][chosen_g]
        popcnt = bin(meta["masks"][chosen_g]).count("1")
        if popcnt == 1:
            dtype = TOK_DTYPE_FORCED
        elif (
            self.is_repair
            and self.orig_traj is not None
            and chosen_g >= self.cut_gate
            and chosen_k == self.orig_traj[chosen_g]
        ):
            dtype = TOK_DTYPE_REPAIR_KEEP
        else:
            dtype = TOK_DTYPE_BRANCH

        return (
            encode_action("ASSIGN", chosen_g, chosen_k),
            dtype,
            TOK_FOCUS_NONE + 1 + chosen_g,
            TOK_VERDICT_CONTINUE,
        )

    def step(self, action_tok: int) -> tuple[bool, str]:
        """Apply an action strictly validating legality (zero silent oracle repair)."""
        if self.done:
            return False, "already_done"
        self.steps_taken += 1
        kind, g, k = decode_action(action_tok)

        if kind == "ASSIGN":
            if not (0 <= g < self.G and 0 <= k < self.K):
                self.done = True
                self.illegal_reason = f"out_of_range_assign({g},{k})"
                return False, self.illegal_reason
            if g in self.locked:
                self.done = True
                self.illegal_reason = f"modified_locked_past_gate({g})"
                return False, self.illegal_reason
            if self.assign[g] >= 0:
                self.done = True
                self.illegal_reason = f"reassigned_non_open_gate({g})"
                return False, self.illegal_reason
            mask = self.legal_mask(g)
            if not ((mask >> k) & 1):
                self.done = True
                self.illegal_reason = f"illegal_encounter(g={g},k={k},mask={mask})"
                return False, self.illegal_reason
            self.stack_pos_by_gate[g] = len(self.stack)
            self.assign[g] = k
            self.stack.append((g, k))
            self.dead_at_depth.append(defaultdict(set))
            return True, "assigned"

        if kind == "BACKTRACK":
            bt_idx = self._find_backtrack_frame_index()
            if bt_idx < 0:
                self.done = True
                self.illegal_reason = "backtrack_with_no_open_branch"
                return False, self.illegal_reason
            # Unwind frames strictly above bt_idx
            while len(self.stack) - 1 > bt_idx:
                g_u, _ = self.stack.pop()
                self.assign[g_u] = -1
                self.stack_pos_by_gate[g_u] = -1
                self.dead_at_depth.pop()
            # Unwind bt_idx itself and mark its failed take dead at depth bt_idx
            g_bt, k_bt = self.stack.pop()
            self.assign[g_bt] = -1
            self.stack_pos_by_gate[g_bt] = -1
            self.dead_at_depth.pop()
            self.dead_at_depth[bt_idx][g_bt].add(k_bt)
            self.backtracks_taken += 1
            return True, "backtracked"

        if kind == "STOP_SAT":
            self.done = True
            self.terminal_proposal = list(self.assign)
            return True, "stop_sat"

        if kind == "DECIDE_UNSAT":
            self.done = True
            self.terminal_proposal = "UNSAT"
            return True, "decide_unsat"

        self.done = True
        self.illegal_reason = f"invalid_action_token({action_tok})"
        return False, self.illegal_reason

    def encode_post_transition_targets(
        self, action_tok: int, dtype_tok: int, focus_tok: int, verdict_tok: int
    ) -> list[int]:
        """Compute exact position-aligned 26-slot verified state-transition targets inside SEQ_LEN=54."""
        targets = [TOK_PAD] * SEQ_LEN
        targets[0] = action_tok
        targets[1] = dtype_tok
        targets[2] = focus_tok
        targets[3] = verdict_tok
        for g in range(NUM_GATES):
            v = self.assign[g]
            targets[GATE_NEXT_POSITIONS[g]] = TOK_G_OPEN if v < 0 else (TOK_G_LOCKED_BASE + v)
        _, next_oblig_unassigned, _ = self.obligation_statuses()
        for m in range(MAX_OBLIGATIONS):
            targets[OBLIG_NEXT_POSITIONS[m]] = next_oblig_unassigned[m]
        return targets


# ---------------------------------------------------------------------------
# Verified Transition Example & Streaming Curriculum Generator
# ---------------------------------------------------------------------------
@dataclass
class StagecraftTransitionSample:
    puzzle_id: str
    structure_id: str
    width_w: int
    is_repair: bool
    ambiguity: str
    step_idx: int
    action_kind: str
    input_ids: list[int]
    target_ids: list[int]
    task_id: int  # 0..3 = NAV W1..W4, 4..7 = REPAIR W1..W4


def generate_verified_trajectory_samples(
    public_puzzle: dict[str, Any],
    ambiguity: str,
    *,
    max_steps: int = 320,
    max_samples_per_puzzle: int | None = None,
    rng: random.Random | None = None,
) -> tuple[list[StagecraftTransitionSample], dict[str, Any]]:
    """Run exact verified search inside StagecraftSearchEnv and verify terminal outcome via StagecraftOracle."""
    env = StagecraftSearchEnv(public_puzzle)
    samples: list[StagecraftTransitionSample] = []
    task_id = (4 if env.is_repair else 0) + (env.W - 1)

    for step_idx in range(max_steps):
        obs_toks, _ = env.encode_observation()
        act_tok, dtype_tok, focus_tok, verdict_tok = env.expert_action_and_metadata()
        kind, _, _ = decode_action(act_tok)
        ok, _ = env.step(act_tok)
        assert ok, f"Expert step failed on {public_puzzle['puzzle_id']}: {env.illegal_reason}"
        tgt_toks = env.encode_post_transition_targets(act_tok, dtype_tok, focus_tok, verdict_tok)
        samples.append(
            StagecraftTransitionSample(
                puzzle_id=public_puzzle["puzzle_id"],
                structure_id=public_puzzle["structure_id"],
                width_w=env.W,
                is_repair=env.is_repair,
                ambiguity=ambiguity,
                step_idx=step_idx,
                action_kind=kind,
                input_ids=obs_toks,
                target_ids=tgt_toks,
                task_id=task_id,
            )
        )
        if env.done:
            break

    assert env.done and env.terminal_proposal is not None, (
        f"Expert did not terminate within {max_steps} steps on {public_puzzle['puzzle_id']} (W={env.W})"
    )
    ver = sce.StagecraftOracle.verify(public_puzzle, env.terminal_proposal)
    assert ver["hard_floor_pass"], (
        f"Expert proposal failed independent StagecraftOracle.verify on {public_puzzle['puzzle_id']}: {ver}"
    )

    if max_samples_per_puzzle is not None and len(samples) > max_samples_per_puzzle:
        # Stratified subsample preserving terminal step, backtracks, forced units, and branches!
        rr = rng or random.Random(0)
        must_keep = [samples[-1]]
        by_kind: dict[str, list[StagecraftTransitionSample]] = defaultdict(list)
        for s in samples[:-1]:
            by_kind[s.action_kind].append(s)
        chosen = list(must_keep)
        quota = max_samples_per_puzzle - len(chosen)
        kinds = sorted(by_kind.keys())
        per_k = max(1, quota // max(1, len(kinds)))
        leftover: list[StagecraftTransitionSample] = []
        for k in kinds:
            pool = list(by_kind[k])
            rr.shuffle(pool)
            chosen.extend(pool[:per_k])
            leftover.extend(pool[per_k:])
        if len(chosen) < max_samples_per_puzzle and leftover:
            rr.shuffle(leftover)
            chosen.extend(leftover[: max_samples_per_puzzle - len(chosen)])
        samples = chosen[:max_samples_per_puzzle]

    info = {
        "steps": env.steps_taken,
        "backtracks": env.backtracks_taken,
        "proposal_type": ver["proposal_type"],
        "hard_floor_pass": ver["hard_floor_pass"],
    }
    return samples, info


def make_stagecraft_puzzle_item(
    keyring: SafeStagecraftKeyring,
    split: str,
    root_index: int,
    *,
    structure_id: str,
    W: int,
    K: int = 3,
    mode: str = "unique",  # unique | multi | unsat | repair_ok | repair_unsat
) -> tuple[dict[str, Any], dict[str, Any], str]:
    """Generate a single Stagecraft navigation or counterfactual-repair puzzle."""
    if mode in ("unique", "multi", "unsat"):
        pub, man = sce.generate_stagecraft_puzzle(
            keyring,
            split,
            root_index,
            structure_id=structure_id,
            G=NUM_GATES,
            T=2,
            K=K,
            W=W,
            target_ambiguity=mode,
        )
        return pub, man, mode
    # Counterfactual mid-production repair from a satisfiable base world
    base_amb = "unique" if (root_index % 2 == 0) else "multi"
    pub, man = sce.generate_stagecraft_puzzle(
        keyring,
        split,
        root_index,
        structure_id=structure_id,
        G=NUM_GATES,
        T=2,
        K=K,
        W=W,
        target_ambiguity=base_amb,
    )
    rk = keyring.derive_root_key(split, root_index + 50_000_000)
    expect_rep = mode == "repair_ok"
    rpub, rman = sce.generate_counterfactual_repair_task(pub, man, rk, expect_repairable=expect_rep)
    actual_mode = "repair_ok" if rman["repair_possible"] else "repair_unsat"
    return rpub, rman, actual_mode


class StreamingStagecraftBatcher:
    """Memory-bounded on-the-fly streaming trajectory generator across progressive curricula.

    Maintains a tiny balanced reservoir (`<= 1024` transition samples, `< 2 MiB` RAM)
    so rare critical decisions (`STOP_SAT`, `DECIDE_UNSAT`, `BACKTRACK`, `REPAIR`) stay
    well-represented alongside high-frequency `ASSIGN` steps, without ever materializing
    a large dataset in RAM.
    """

    def __init__(
        self,
        keyring: SafeStagecraftKeyring,
        *,
        seed: int = 2026,
        K: int = 3,
        start_root_index: int = 100_000,
    ) -> None:
        self.keyring = keyring
        self.rng = random.Random(seed)
        self.K = K
        self.next_root = int(start_root_index)
        self.puzzles_generated = 0
        self.transitions_generated = 0
        self._buckets: dict[str, list[StagecraftTransitionSample]] = {
            "ASSIGN": [],
            "BACKTRACK": [],
            "STOP_SAT": [],
            "DECIDE_UNSAT": [],
        }
        self._max_per_bucket = 256

    def _push_sample(self, s: StagecraftTransitionSample) -> None:
        b = self._buckets[s.action_kind]
        if len(b) < self._max_per_bucket:
            b.append(s)
        else:
            idx = self.rng.randrange(len(b))
            b[idx] = s

    def refill(
        self,
        *,
        widths: tuple[int, ...],
        width_weights: tuple[float, ...],
        structures: tuple[str, ...],
        n_puzzles: int = 6,
    ) -> None:
        modes = ("unique", "multi", "unsat", "repair_ok", "repair_unsat")
        mode_weights = (0.26, 0.16, 0.22, 0.22, 0.14)
        for _ in range(n_puzzles):
            W = self.rng.choices(widths, weights=width_weights, k=1)[0]
            st = self.rng.choice(structures)
            mode = self.rng.choices(modes, weights=mode_weights, k=1)[0]
            root_idx = self.next_root
            self.next_root += 1
            split = "train" if st in TRAIN_BASE_STRUCTURES else "fresh_transfer"
            pub, _, actual_mode = make_stagecraft_puzzle_item(
                self.keyring,
                split,
                root_idx,
                structure_id=st,
                W=W,
                K=self.K,
                mode=mode,
            )
            samples, _ = generate_verified_trajectory_samples(
                pub,
                actual_mode,
                max_steps=340,
                max_samples_per_puzzle=18,
                rng=self.rng,
            )
            self.puzzles_generated += 1
            self.transitions_generated += len(samples)
            for s in samples:
                self._push_sample(s)

    def next_batch(
        self,
        batch_size: int,
        *,
        widths: tuple[int, ...],
        width_weights: tuple[float, ...],
        structures: tuple[str, ...],
        refill_puzzles: int = 4,
        action_mix: tuple[float, float, float, float] = (0.45, 0.25, 0.15, 0.15),
    ) -> dict[str, torch.Tensor]:
        # Always stream fresh puzzles every call so data is continuously streamed
        need_init = any(len(b) < 8 for b in self._buckets.values())
        self.refill(
            widths=widths,
            width_weights=width_weights,
            structures=structures,
            n_puzzles=16 if need_init else refill_puzzles,
        )
        w_assign, w_bt, w_sat, _w_unsat = action_mix
        plan = [
            ("ASSIGN", max(1, int(round(batch_size * w_assign)))),
            ("BACKTRACK", max(1, int(round(batch_size * w_bt)))),
            ("STOP_SAT", max(1, int(round(batch_size * w_sat)))),
        ]
        used = sum(c for _, c in plan)
        plan.append(("DECIDE_UNSAT", max(1, batch_size - used)))

        chosen: list[StagecraftTransitionSample] = []
        for kind, count in plan:
            pool = self._buckets[kind]
            if not pool:
                pool = self._buckets["ASSIGN"]
            for _ in range(count):
                chosen.append(pool[self.rng.randrange(len(pool))])
        chosen = chosen[:batch_size]
        self.rng.shuffle(chosen)
        return collate_transition_samples(chosen)


def collate_transition_samples(samples: list[StagecraftTransitionSample]) -> dict[str, torch.Tensor]:
    input_ids = torch.tensor([s.input_ids for s in samples], dtype=torch.long)
    target_ids = torch.tensor([s.target_ids for s in samples], dtype=torch.long)
    task_ids = torch.tensor([s.task_id for s in samples], dtype=torch.long)
    loss_mask = torch.zeros((len(samples), SEQ_LEN), dtype=torch.float32)
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long)
    slot_w = torch.tensor(SLOT_LOSS_WEIGHTS, dtype=torch.float32)
    loss_mask[:, pos_idx] = slot_w.unsqueeze(0)
    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "task_ids": task_ids,
        "loss_mask": loss_mask,
    }


# ---------------------------------------------------------------------------
# Fixed Disjoint Evaluation Suites & Closed-Loop Rollout Evaluator
# ---------------------------------------------------------------------------
@dataclass
class EvalPuzzleCase:
    case_id: str
    cohort: str
    structure_id: str
    width_w: int
    K: int
    mode: str
    is_repair: bool
    root_index: int
    public_puzzle: dict[str, Any]
    manifest: dict[str, Any]
    fingerprint: str


def build_eval_suite(
    keyring: SafeStagecraftKeyring,
    *,
    cohort: str,
    root_start: int,
    structures: tuple[str, ...],
    widths: tuple[int, ...] = (1, 2, 3, 4),
    modes: tuple[str, ...] = ("unique", "multi", "unsat"),
    n_per_cell: int = 2,
    K: int = 3,
) -> list[EvalPuzzleCase]:
    """Deterministically build a disjoint held-out evaluation cohort."""
    cases: list[EvalPuzzleCase] = []
    idx = root_start
    for W in widths:
        for st in structures:
            split = "dev" if cohort.startswith("dev") else ("train" if st in TRAIN_BASE_STRUCTURES else "fresh_transfer")
            for mode in modes:
                for rep in range(n_per_cell):
                    pub, man, actual_mode = make_stagecraft_puzzle_item(
                        keyring,
                        split,
                        idx,
                        structure_id=st,
                        W=W,
                        K=K,
                        mode=mode,
                    )
                    cases.append(
                        EvalPuzzleCase(
                            case_id=f"{cohort}_{st}_W{W}_{actual_mode}_{rep}_{idx}",
                            cohort=cohort,
                            structure_id=st,
                            width_w=W,
                            K=K,
                            mode=actual_mode,
                            is_repair=actual_mode.startswith("repair"),
                            root_index=idx,
                            public_puzzle=pub,
                            manifest=man,
                            fingerprint=puzzle_structural_fingerprint(pub),
                        )
                    )
                    idx += 1
    return cases


def build_transition_panel(
    cases: list[EvalPuzzleCase],
    *,
    max_samples_per_case: int = 12,
    seed: int = 1337,
) -> list[StagecraftTransitionSample]:
    """Extract verified ground-truth transitions across an eval suite (for step-level & BLC scoring)."""
    rng = random.Random(seed)
    panel: list[StagecraftTransitionSample] = []
    for c in cases:
        samps, _ = generate_verified_trajectory_samples(
            c.public_puzzle,
            c.mode,
            max_steps=340,
            max_samples_per_puzzle=max_samples_per_case,
            rng=rng,
        )
        panel.extend(samps)
    return panel


@torch.no_grad()
def evaluate_transition_panel(
    model: torch.nn.Module,
    panel: list[StagecraftTransitionSample],
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate exact action accuracy, 20-slot verified state-transition exactness, and halting."""
    model.eval()
    total = 0
    action_ok = 0
    full20_ok = 0
    assign_slot_ok = 0
    oblig_slot_ok = 0
    halt_ok = 0
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    by_w: dict[int, list[int]] = defaultdict(lambda: [0, 0])

    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long)
    for i in range(0, len(panel), batch_size):
        chunk = panel[i : i + batch_size]
        batch = collate_transition_samples(chunk)
        out = model(batch["input_ids"], task_ids=batch["task_ids"])
        logits = out.final_logits[:, pos_idx, :]
        preds = logits.argmax(dim=-1)
        tgts = batch["target_ids"][:, pos_idx]
        halt_pred = (out.halt_logits_per_step[-1] > 0.0)

        for b_idx, samp in enumerate(chunk):
            total += 1
            p_row = preds[b_idx]
            t_row = tgts[b_idx]
            a_hit = int(p_row[0].item() == t_row[0].item())
            f_hit = int(bool((p_row == t_row).all().item()))
            as_hit = int(bool((p_row[4:10] == t_row[4:10]).all().item()))
            ob_hit = int(bool((p_row[10:SUPERVISED_SLOTS] == t_row[10:SUPERVISED_SLOTS]).all().item()))
            action_ok += a_hit
            full20_ok += f_hit
            assign_slot_ok += as_hit
            oblig_slot_ok += ob_hit
            halt_ok += int(bool(halt_pred[b_idx].item()) == bool(f_hit))
            by_kind[samp.action_kind][0] += a_hit
            by_kind[samp.action_kind][1] += 1
            by_w[samp.width_w][0] += a_hit
            by_w[samp.width_w][1] += 1

    return {
        "n_transitions": total,
        "action_acc": round(action_ok / max(1, total), 5),
        "full_transition_20slot_exact": round(full20_ok / max(1, total), 5),
        "next_assign_exact": round(assign_slot_ok / max(1, total), 5),
        "next_oblig_exact": round(oblig_slot_ok / max(1, total), 5),
        "halt_calibration_acc": round(halt_ok / max(1, total), 5),
        "by_action_kind": {
            k: {"acc": round(v[0] / max(1, v[1]), 5), "n": v[1]} for k, v in sorted(by_kind.items())
        },
        "by_width": {
            f"W{w}": {"acc": round(v[0] / max(1, v[1]), 5), "n": v[1]} for w, v in sorted(by_w.items())
        },
    }


@torch.no_grad()
def evaluate_closed_loop_rollouts(
    model: torch.nn.Module,
    cases: list[EvalPuzzleCase],
    *,
    max_steps_by_w: dict[int, int] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Closed-loop batched rollout inside the real Stagecraft spool-gate engine.

    Zero oracle assistance: feeds ONLY the model's predicted action token (pos 0)
    into `StagecraftSearchEnv.step()`, then independently verifies the final trajectory
    or UNSAT decision with `StagecraftOracle.verify()`.
    """
    model.eval()
    step_caps = max_steps_by_w or {1: 24, 2: 64, 3: 160, 4: 340}
    per_case_records: list[dict[str, Any]] = []
    t_total_start = time.perf_counter()

    # Group by width so step caps align tightly in batched rollouts
    by_w_cases: dict[int, list[EvalPuzzleCase]] = defaultdict(list)
    for c in cases:
        by_w_cases[c.width_w].append(c)

    for W, w_cases in sorted(by_w_cases.items()):
        cap = int(step_caps.get(W, 240))
        for start in range(0, len(w_cases), batch_size):
            chunk = w_cases[start : start + batch_size]
            envs = [StagecraftSearchEnv(c.public_puzzle) for c in chunk]
            task_ids_all = [(4 if e.is_repair else 0) + (e.W - 1) for e in envs]
            active_idxs = list(range(len(envs)))

            for _step in range(cap):
                if not active_idxs:
                    break
                obs_batch = [envs[i].encode_observation()[0] for i in active_idxs]
                x = torch.tensor(obs_batch, dtype=torch.long)
                tids = torch.tensor([task_ids_all[i] for i in active_idxs], dtype=torch.long)
                out = model(x, task_ids=tids)
                # Restrict pos 0 argmax to the 27 valid action token IDs (no illegal non-action vocab)
                act_logits = out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]
                pred_acts = act_logits.argmax(dim=-1).tolist()

                next_active: list[int] = []
                for idx_in_batch, env_i in enumerate(active_idxs):
                    act_tok = TOK_ACT_ASSIGN_BASE + int(pred_acts[idx_in_batch])
                    envs[env_i].step(act_tok)
                    if not envs[env_i].done:
                        next_active.append(env_i)
                active_idxs = next_active

            # Independently verify every rollout with StagecraftOracle
            for c, env in zip(chunk, envs):
                if env.done and env.terminal_proposal is not None and env.illegal_reason is None:
                    ver = sce.StagecraftOracle.verify(c.public_puzzle, env.terminal_proposal)
                    hard_pass = bool(ver["hard_floor_pass"])
                    proposal_type = ver["proposal_type"]
                    quality = float(ver["verified_staging_quality"])
                else:
                    hard_pass = False
                    proposal_type = "ILLEGAL" if env.illegal_reason else "TIMEOUT"
                    quality = 0.0

                min_edit_exact = None
                if c.is_repair and c.manifest.get("repair_possible"):
                    if hard_pass and isinstance(env.terminal_proposal, list):
                        cut = int(c.manifest["cut_gate"])
                        base_t = c.manifest["base_trajectory"]
                        dist = sum(1 for g in range(cut, NUM_GATES) if env.terminal_proposal[g] != base_t[g])
                        min_edit_exact = int(dist == int(c.manifest["min_hamming_distance"]))
                    else:
                        min_edit_exact = 0

                per_case_records.append(
                    {
                        "case_id": c.case_id,
                        "root_index": c.root_index,
                        "structure_id": c.structure_id,
                        "width_w": c.width_w,
                        "K": c.K,
                        "mode": c.mode,
                        "is_repair": c.is_repair,
                        "hard_floor_pass": int(hard_pass),
                        "min_edit_exact": min_edit_exact,
                        "proposal_type": proposal_type,
                        "illegal_reason": env.illegal_reason,
                        "steps_taken": env.steps_taken,
                        "backtracks_taken": env.backtracks_taken,
                        "verified_quality": round(quality, 5),
                    }
                )

    wall_s = time.perf_counter() - t_total_start
    return summarize_rollout_records(per_case_records, wall_s=wall_s)


def evaluate_symbolic_oracle_on_cases(cases: list[EvalPuzzleCase]) -> dict[str, Any]:
    """Run exact symbolic Stagecraft BLC reference oracle & independent verification with timing."""
    per_case_records: list[dict[str, Any]] = []
    lat_by_w: dict[int, list[float]] = defaultdict(list)
    t_total_start = time.perf_counter()

    for c in cases:
        t0 = time.perf_counter()
        env = StagecraftSearchEnv(c.public_puzzle)
        while not env.done and env.steps_taken < 400:
            act_tok, _, _, _ = env.expert_action_and_metadata()
            env.step(act_tok)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat_by_w[c.width_w].append(dt_ms)

        ver = sce.StagecraftOracle.verify(c.public_puzzle, env.terminal_proposal)
        hard_pass = bool(ver["hard_floor_pass"])
        min_edit_exact = None
        if c.is_repair and c.manifest.get("repair_possible"):
            if hard_pass and isinstance(env.terminal_proposal, list):
                cut = int(c.manifest["cut_gate"])
                base_t = c.manifest["base_trajectory"]
                dist = sum(1 for g in range(cut, NUM_GATES) if env.terminal_proposal[g] != base_t[g])
                min_edit_exact = int(dist == int(c.manifest["min_hamming_distance"]))
            else:
                min_edit_exact = 0
        per_case_records.append(
            {
                "case_id": c.case_id,
                "root_index": c.root_index,
                "structure_id": c.structure_id,
                "width_w": c.width_w,
                "K": c.K,
                "mode": c.mode,
                "is_repair": c.is_repair,
                "hard_floor_pass": int(hard_pass),
                "min_edit_exact": min_edit_exact,
                "proposal_type": ver["proposal_type"],
                "illegal_reason": env.illegal_reason,
                "steps_taken": env.steps_taken,
                "backtracks_taken": env.backtracks_taken,
                "verified_quality": round(float(ver["verified_staging_quality"]), 5),
                "single_puzzle_latency_ms": round(dt_ms, 4),
            }
        )

    wall_s = time.perf_counter() - t_total_start
    out = summarize_rollout_records(per_case_records, wall_s=wall_s)
    out["b1_latency_ms_by_width"] = {
        f"W{w}": round(float(np.mean(vals)), 4) for w, vals in sorted(lat_by_w.items())
    }
    return out


@torch.no_grad()
def measure_b1_latency_by_width(
    model: torch.nn.Module,
    cases: list[EvalPuzzleCase],
    *,
    puzzles_per_width: int = 3,
    max_steps_by_w: dict[int, int] | None = None,
) -> dict[str, Any]:
    """Measure true B=1 per-step and full-trajectory latency on CPU across W1..W4."""
    model.eval()
    step_caps = max_steps_by_w or {1: 24, 2: 64, 3: 160, 4: 340}
    by_w: dict[int, list[EvalPuzzleCase]] = defaultdict(list)
    for c in cases:
        if len(by_w[c.width_w]) < puzzles_per_width:
            by_w[c.width_w].append(c)

    # Warmup 2 calls
    dummy_x = torch.zeros((1, SEQ_LEN), dtype=torch.long)
    dummy_t = torch.zeros((1,), dtype=torch.long)
    for _ in range(2):
        _ = model(dummy_x, task_ids=dummy_t)

    per_step_ms_all: list[float] = []
    by_width_summary: dict[str, Any] = {}
    for W, w_cases in sorted(by_w.items()):
        traj_ms: list[float] = []
        step_ms: list[float] = []
        steps_list: list[int] = []
        cap = int(step_caps.get(W, 200))
        for c in w_cases:
            env = StagecraftSearchEnv(c.public_puzzle)
            tid = torch.tensor([(4 if env.is_repair else 0) + (env.W - 1)], dtype=torch.long)
            t_traj0 = time.perf_counter()
            for _ in range(cap):
                obs, _ = env.encode_observation()
                x = torch.tensor([obs], dtype=torch.long)
                t_s0 = time.perf_counter()
                out = model(x, task_ids=tid)
                act_idx = int(
                    out.final_logits[0, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].argmax().item()
                )
                step_ms.append((time.perf_counter() - t_s0) * 1000.0)
                env.step(TOK_ACT_ASSIGN_BASE + act_idx)
                if env.done:
                    break
            traj_ms.append((time.perf_counter() - t_traj0) * 1000.0)
            steps_list.append(env.steps_taken)
        per_step_ms_all.extend(step_ms)
        by_width_summary[f"W{W}"] = {
            "n_puzzles": len(w_cases),
            "mean_step_ms": round(float(np.mean(step_ms)), 3) if step_ms else 0.0,
            "mean_trajectory_ms": round(float(np.mean(traj_ms)), 2) if traj_ms else 0.0,
            "mean_steps": round(float(np.mean(steps_list)), 2) if steps_list else 0.0,
        }

    return {
        "overall_mean_step_ms": round(float(np.mean(per_step_ms_all)), 3) if per_step_ms_all else 0.0,
        "by_width": by_width_summary,
    }


def summarize_rollout_records(records: list[dict[str, Any]], *, wall_s: float) -> dict[str, Any]:
    n = len(records)
    overall = sum(r["hard_floor_pass"] for r in records) / max(1, n)
    illegal = sum(1 for r in records if r["proposal_type"] == "ILLEGAL") / max(1, n)
    timeout = sum(1 for r in records if r["proposal_type"] == "TIMEOUT") / max(1, n)
    by_w: dict[str, Any] = {}
    for w in sorted({r["width_w"] for r in records}):
        sub = [r for r in records if r["width_w"] == w]
        by_w[f"W{w}"] = {
            "n": len(sub),
            "hard_floor_rate": round(sum(r["hard_floor_pass"] for r in sub) / max(1, len(sub)), 5),
            "mean_steps": round(sum(r["steps_taken"] for r in sub) / max(1, len(sub)), 2),
            "mean_backtracks": round(sum(r["backtracks_taken"] for r in sub) / max(1, len(sub)), 2),
            "illegal_rate": round(sum(1 for r in sub if r["proposal_type"] == "ILLEGAL") / max(1, len(sub)), 5),
        }
    by_mode: dict[str, Any] = {}
    for m in sorted({r["mode"] for r in records}):
        sub = [r for r in records if r["mode"] == m]
        entry = {
            "n": len(sub),
            "hard_floor_rate": round(sum(r["hard_floor_pass"] for r in sub) / max(1, len(sub)), 5),
            "mean_steps": round(sum(r["steps_taken"] for r in sub) / max(1, len(sub)), 2),
        }
        me = [r["min_edit_exact"] for r in sub if r["min_edit_exact"] is not None]
        if me:
            entry["min_edit_exact_rate"] = round(sum(me) / len(me), 5)
        by_mode[m] = entry
    by_struct: dict[str, Any] = {}
    for st in sorted({r["structure_id"] for r in records}):
        sub = [r for r in records if r["structure_id"] == st]
        by_struct[st] = {
            "n": len(sub),
            "hard_floor_rate": round(sum(r["hard_floor_pass"] for r in sub) / max(1, len(sub)), 5),
        }

    return {
        "n_cases": n,
        "full_trajectory_correctness": round(overall, 5),
        "illegal_rate": round(illegal, 5),
        "timeout_rate": round(timeout, 5),
        "mean_steps": round(sum(r["steps_taken"] for r in records) / max(1, n), 2),
        "mean_backtracks": round(sum(r["backtracks_taken"] for r in records) / max(1, n), 2),
        "wall_seconds": round(wall_s, 3),
        "by_width": by_w,
        "by_mode": by_mode,
        "by_structure": by_struct,
        "per_case_scores": [r["hard_floor_pass"] for r in records],
        "per_case_records": records,
    }
