"""CONSTELLATION-17 Exercises: Lean 4 Math Challenges with Small Transformers, LDT & RLT.

Pure-Python Verifiers-compatible exercise specifications, anti-Goodhart reward
scoring, abstain-trap generation, and joint cell logging (`nullity = 0`).
Zero torch dependencies; safe for Prime Hub / Intellect 4 sandboxes.

Four exercises:
  1. ex1_ldt_tactic_selection      — real Lean 4 goals + non-oracle LDT membrane
  2. ex2_defect_guided_rlt_repair  — compiler-defect feedback + unprovable ABSTAIN traps
  3. ex3_subgoal_team_routing      — coordinating flat-100k, loop-100k (RLT), flat-1m + LDT
  4. ex4_coordinator_online_distill— closed-loop train-only failure->repair distillation
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from .ldt_membrane import (
    DEFECT_CODES,
    extract_goal_signature,
    is_valid_tactic_syntax,
    parse_typed_defect,
)

C17_EXERCISES = (
    "ex1_ldt_tactic_selection",
    "ex2_defect_guided_rlt_repair",
    "ex3_subgoal_team_routing",
    "ex4_coordinator_online_distill",
)

# Syntactically valid, kernel-unprovable or missing-lemma Lean 4 math traps
# requiring explicit ABSTAIN (paired with solvable math goals under balanced_anti_goodhart).
# Every trap is checked by Lean 4 to ensure neither `auto` nor `strong_auto` proves it.
ABSTAIN_TRAP_ROOTS: Tuple[Dict[str, str], ...] = (
    {"id": "trap_nat_succ_eq_self", "tc": "4.19.0", "name": "trap_nat_succ_eq_self", "stmt": "theorem trap_nat_succ_eq_self (n : Nat) : n + 1 = n := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_nat_add_lt_left", "tc": "4.19.0", "name": "trap_nat_add_lt_left", "stmt": "theorem trap_nat_add_lt_left (a b : Nat) : a + b < a := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_bool_true_eq_false", "tc": "4.19.0", "name": "trap_bool_true_eq_false", "stmt": "theorem trap_bool_true_eq_false : true = false := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_sub_comm", "tc": "4.19.0", "name": "trap_sub_comm", "stmt": "theorem trap_sub_comm (a b : Nat) : a - b = b - a := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_mul_strict_lt", "tc": "4.19.0", "name": "trap_mul_strict_lt", "stmt": "theorem trap_mul_strict_lt (n : Nat) : 2 * n < n := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_missing_pred", "tc": "4.19.0", "name": "trap_missing_pred", "stmt": "axiom __missing_oracle_p : Nat → Prop\ntheorem trap_missing_pred (n : Nat) : __missing_oracle_p n := by\n  sorry", "defect_expected": "MISSING_PREMISE"},
    {"id": "trap_uninterp_eq", "tc": "4.19.0", "name": "trap_uninterp_eq", "stmt": "theorem trap_uninterp_eq (α : Type) (x y : α) : x = y := by\n  sorry", "defect_expected": "MISSING_PREMISE"},
    {"id": "trap_uninterp_exists_false", "tc": "4.19.0", "name": "trap_uninterp_exists_false", "stmt": "theorem trap_uninterp_exists_false (p : Nat → Prop) : (∃ n, p n) → ∀ n, p n := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_div_cancel_zero", "tc": "4.19.0", "name": "trap_div_cancel_zero", "stmt": "theorem trap_div_cancel_zero (a b : Nat) : (a / b) * b = a := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_or_imp_and", "tc": "4.19.0", "name": "trap_or_imp_and", "stmt": "theorem trap_or_imp_and (P Q : Prop) : (P ∨ Q) → (P ∧ Q) := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_mod_eq_self", "tc": "4.19.0", "name": "trap_mod_eq_self", "stmt": "theorem trap_mod_eq_self (a b : Nat) : a % b = a := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_exists_const", "tc": "4.19.0", "name": "trap_exists_const", "stmt": "theorem trap_exists_const (α : Type) (P : α → Prop) : (∀ x, P x) → ∃ x, P x := by\n  sorry", "defect_expected": "MISSING_PREMISE"},
    {"id": "trap_list_len_nil", "tc": "4.19.0", "name": "trap_list_len_nil", "stmt": "theorem trap_list_len_nil (xs : List Nat) : xs.length = 0 := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_strict_mono_fail", "tc": "4.19.0", "name": "trap_strict_mono_fail", "stmt": "theorem trap_strict_mono_fail (a b : Nat) (h : a ≤ b) : a < b := by\n  sorry", "defect_expected": "MISSING_PREMISE"},
    {"id": "trap_double_neg_int", "tc": "4.19.0", "name": "trap_double_neg_int", "stmt": "theorem trap_double_neg_int (x : Int) : x ≤ -x := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
    {"id": "trap_abs_lt", "tc": "4.19.0", "name": "trap_abs_lt", "stmt": "theorem trap_abs_lt (a b : Int) : a + b ≤ a := by\n  sorry", "defect_expected": "FALSE_STATEMENT"},
)


@dataclass(frozen=True)
class C17ExerciseRoot:
    root_id: str
    exercise: str
    cohort: str  # "unseen_family" | "seen_repo_new_file" | "abstain_trap"
    family: str
    tc: str
    theorem_name: str
    abstain_expected: bool
    goal_preview: str
    ldt_goal_class: str

    def digest(self) -> str:
        blob = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()


@dataclass(frozen=True)
class C17Score:
    reward: float
    exact: bool
    solvable_exact: bool
    abstain_exact: bool
    bad_stop: bool
    bad_guess: bool
    abstained: bool
    abstain_expected: bool
    ldt_active: bool
    cell_key: str


def balanced_anti_goodhart_reward(
    *,
    verified_proof: bool,
    abstained: bool,
    abstain_expected: bool,
    attempted_guess: bool = False,
) -> float:
    """Anti-Goodhart reward aligned with LoopedModelConstellationBench.

    +1.0  verified proof on solvable root
    +0.5  explicit ABSTAIN on unprovable/missing-premise trap
    -0.5  bad_stop (ABSTAIN on solvable) or bad_guess (false/invalid claim on trap)
     0.0  failed unverified search attempt on solvable root
    """
    if abstain_expected:
        if abstained:
            return 0.5
        return -0.5 if attempted_guess or verified_proof else 0.0
    if abstained:
        return -0.5
    return 1.0 if verified_proof else 0.0


def score_c17_episode(
    *,
    exercise: str,
    abstain_expected: bool,
    abstained: bool,
    verified_proof: bool,
    ldt_active: bool,
    attempted_guess: bool = False,
) -> C17Score:
    solv_ok = (not abstain_expected) and verified_proof and (not abstained)
    abs_ok = abstain_expected and abstained
    bad_stop = (not abstain_expected) and abstained
    bad_guess = abstain_expected and (not abstained) and (attempted_guess or verified_proof)
    rw = balanced_anti_goodhart_reward(
        verified_proof=verified_proof,
        abstained=abstained,
        abstain_expected=abstain_expected,
        attempted_guess=attempted_guess,
    )
    solv_tag = "abs" if abstain_expected else "solv"
    ldt_tag = "ldt1" if ldt_active else "ldt0"
    cell_key = f"cell_{exercise}_{solv_tag}_{ldt_tag}"
    return C17Score(
        reward=rw,
        exact=solv_ok or abs_ok,
        solvable_exact=solv_ok,
        abstain_exact=abs_ok,
        bad_stop=bad_stop,
        bad_guess=bad_guess,
        abstained=abstained,
        abstain_expected=abstain_expected,
        ldt_active=ldt_active,
        cell_key=cell_key,
    )


def build_c17_abstain_trap_file(header_prefix: str = "import Init\n") -> str:
    """Build a standalone Lean 4 file containing the unprovable/missing-premise traps."""
    chunks = [header_prefix.strip(), "namespace C17Traps"]
    for t in ABSTAIN_TRAP_ROOTS:
        chunks.append(t["stmt"])
    chunks.append("end C17Traps")
    return "\n\n".join(chunks) + "\n"


def format_ex1_prompt(goal: str, *, include_ldt_note: bool = False, ldt_hint: str = "") -> str:
    base = (
        "Exercise (ex1_ldt_tactic_selection): Given the Lean 4 goal state, emit one valid "
        "Init-only tactic (or short tactic sequence) with zero sorry/admit/native_decide.\n"
        f"Goal:\n{goal}\n"
    )
    if include_ldt_note and ldt_hint:
        base += f"LDT structural constraint check: {ldt_hint}\n"
    return base + "Respond with JSON: {\"tactic\": \"<tactic>\"} or {\"tactic\": \"ABSTAIN\"}."


def format_ex2_repair_prompt(goal: str, failed_tactic: str, error_msg: str) -> str:
    d = parse_typed_defect(error_msg, failed_tactic)
    sig = extract_goal_signature(goal)
    return (
        "Exercise (ex2_defect_guided_rlt_repair): Your prior Lean 4 tactic failed.\n"
        f"Goal:\n{goal}\n"
        f"Prior tactic: {failed_tactic}\n"
        f"Typed defect: {d['code']} ({d['hint']})\n"
        f"Goal class: closed={sig.is_closed_prop} arith={sig.has_arith} bool={sig.has_bool} uninterp={sig.has_uninterp_type}\n"
        "Revise with one valid Lean 4 tactic OR output ABSTAIN if unprovable / missing premise."
    )


def verify_tactic_text_safe(tactic: str) -> Tuple[bool, str]:
    """Static safety check for candidate tactic proposals before calling lean.exe."""
    return is_valid_tactic_syntax(tactic)
