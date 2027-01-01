"""Non-oracle LDT inter-pass constraint membrane & typed Lean 4 defect parser.

Implements the Looped Deduction Transformer (LDT) projection operator `Pi_LDT`
for compact Lean 4 proof specialists:
  1. Pure syntactic / public-view classification of `goals_before` (never reads
     ground-truth proofs, proof bodies, or future theorem declarations).
  2. UTF-8 degeneration sanitization (filters garbled byte-LM outputs such as
     PR #516's `exact ...` low-probability corruption).
  3. Soundness-safe precondition pruning (e.g., never waste Lean budget running
     `decide` on universally quantified uninterpreted type variables without
     decidable instances, or `omega` on pure `Bool`/function/Prop goals lacking
     `Nat`/`Int` structure).
  4. Structural-progress slot reservation (`constructor` on conjunctions, `intros`
     on leading `∀`/`→`, `split` on `if`/`match`, `ext`/`funext` on function
     equalities) so interleaving `model+auto` never starves multi-step proofs
     (as happened to `TheySingEvalProofs.p8_serial_safe` in PR #516).
  5. Typed Lean 4 compiler defect extraction (returns defect code + safe hint,
     never leaks a gold tactic or proof term).

Zero torch dependencies so Verifiers/Prime Hub sandboxes can import directly.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Mapping, Sequence, Tuple

FORBIDDEN_RE = re.compile(
    r"\b(sorry|admit|native_decide|unsafe|implemented_by|extern|run_tac|run_cmd|"
    r"run_meta|by_elab|set_option|ofReduceBool|trustCompiler)\b|#|IO\."
)

DEFECT_CODES = (
    "NO_ERROR",
    "UNKNOWN_IDENT",
    "TYPE_MISMATCH",
    "DECIDE_FAILED",
    "OMEGA_FAILED",
    "SIMP_NO_PROGRESS",
    "GRIND_FAILED",
    "UNSOLVED_GOALS",
    "TACTIC_PARSE_ERR",
    "INVALID_UTF8",
    "FORBIDDEN_TACTIC",
    "TIMEOUT",
    "MISSING_DEPENDENCY",
    "OTHER_ERROR",
)

DEFECT_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(DEFECT_CODES)}

# Control/generic tactics safe to check against public goal syntax
ARITH_TOKENS = re.compile(r"\b(Nat|Int|Fin|BitVec|UInt\d+|Int\d+)\b|[+\-*/<>=≤≥]")
BOOL_TOKENS = re.compile(r"\b(Bool|true|false|decide|xor|and|or|beq|bne)\b|&&|\|\||!")
HAS_BINDER_RE = re.compile(r"(∀|forall\s+[^,]+,|→)")
HAS_IF_MATCH_RE = re.compile(r"\b(if\b.*\bthen\b|match\b.*\bwith\b)")
HAS_AND_RE = re.compile(r"(∧|\bAnd\b)")
HAS_OR_RE = re.compile(r"(∨|\bOr\b)")
HAS_EXISTS_RE = re.compile(r"(∃|\bExists\b)")
HAS_IFF_RE = re.compile(r"(↔|\bIff\b)")
HAS_FUN_EQ_RE = re.compile(r"=\s*fun\b|fun\s+\S+\s*=>|\bPi\b")
UNINTERP_TYPE_VAR_RE = re.compile(r":\s*(Type|Sort)\b")
BAD_CHAR_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass(frozen=True)
class GoalSignature:
    """Public structural summary of the active Lean 4 main goal."""

    goal_len: int
    n_hypotheses: int
    has_forall_or_arrow: bool
    has_and: bool
    has_or: bool
    has_exists: bool
    has_iff: bool
    has_if_match: bool
    has_arith: bool
    has_bool: bool
    has_eq: bool
    has_le_lt: bool
    has_fun_eq: bool
    has_uninterp_type: bool
    is_closed_prop: bool

    def to_feature_vec(self) -> List[float]:
        """Fixed 15-dim normalized numeric vector for RLT/controller input."""
        return [
            min(self.goal_len / 384.0, 2.0),
            min(self.n_hypotheses / 12.0, 2.0),
            float(self.has_forall_or_arrow),
            float(self.has_and),
            float(self.has_or),
            float(self.has_exists),
            float(self.has_iff),
            float(self.has_if_match),
            float(self.has_arith),
            float(self.has_bool),
            float(self.has_eq),
            float(self.has_le_lt),
            float(self.has_fun_eq),
            float(self.has_uninterp_type),
            float(self.is_closed_prop),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_goal_signature(goal: str) -> GoalSignature:
    """Extract non-oracle syntactic features strictly from public `goals_before[0]`."""
    if "⊢" in goal:
        ctx, target = goal.split("⊢", 1)
    else:
        ctx, target = "", goal
    ctx_lines = [ln.strip() for ln in ctx.splitlines() if ":" in ln]
    tgt = target.strip()
    has_uninterp = bool(UNINTERP_TYPE_VAR_RE.search(ctx))
    has_arith = bool(ARITH_TOKENS.search(tgt) or re.search(r"\b(Nat|Int|Fin|BitVec)\b", ctx))
    has_bool = bool(BOOL_TOKENS.search(tgt) or re.search(r"\bBool\b", ctx))
    has_bind = bool(HAS_BINDER_RE.search(tgt))
    is_closed = (len(ctx_lines) == 0) and (not has_bind) and (not has_uninterp)
    return GoalSignature(
        goal_len=len(goal),
        n_hypotheses=len(ctx_lines),
        has_forall_or_arrow=has_bind,
        has_and=bool(HAS_AND_RE.search(tgt)),
        has_or=bool(HAS_OR_RE.search(tgt)),
        has_exists=bool(HAS_EXISTS_RE.search(tgt)),
        has_iff=bool(HAS_IFF_RE.search(tgt)),
        has_if_match=bool(HAS_IF_MATCH_RE.search(tgt)),
        has_arith=has_arith,
        has_bool=has_bool,
        has_eq=("=" in tgt and "==" not in tgt.replace("=", "") or "=" in tgt),
        has_le_lt=("≤" in tgt or "<" in tgt or "≥" in tgt or ">" in tgt or "<=" in tgt or ">=" in tgt),
        has_fun_eq=bool(HAS_FUN_EQ_RE.search(tgt)),
        has_uninterp_type=has_uninterp,
        is_closed_prop=is_closed,
    )


def parse_typed_defect(error_msg: str, tactic: str = "") -> Dict[str, Any]:
    """Classify a Lean 4 tactic error into a typed defect code without leaking a fix."""
    if not error_msg:
        return {"code": "NO_ERROR", "hint": ""}
    low = error_msg.lower()
    if tactic and FORBIDDEN_RE.search(tactic):
        return {"code": "FORBIDDEN_TACTIC", "hint": "forbidden keyword or metaprogramming"}
    if tactic and (BAD_CHAR_RE.search(tactic) or len(tactic) > 120):
        return {"code": "INVALID_UTF8", "hint": "malformed tactic token bytes"}
    if "timeout" in low or "deterministic timeout" in low or "heartbeat" in low:
        return {"code": "TIMEOUT", "hint": "search tactic exceeded heartbeat cap"}
    if "unknown identifier" in low or "unknown constant" in low or "unknown tactic" in low:
        return {"code": "UNKNOWN_IDENT", "hint": "referenced symbol not in pre-theorem environment"}
    if "failed to synthesize" in low and "decidable" in low:
        return {"code": "DECIDE_FAILED", "hint": "goal lacks decidable instance"}
    if "decide" in low and ("proved that the proposition" in low or "evaluated to false" in low or "failed" in low):
        return {"code": "DECIDE_FAILED", "hint": "decide could not reduce goal to true"}
    if "omega" in low and ("could not prove" in low or "no linear" in low or "failed" in low):
        return {"code": "OMEGA_FAILED", "hint": "goal is not solvable by linear integer arithmetic"}
    if "simp made no progress" in low or ("simp" in low and "no progress" in low):
        return {"code": "SIMP_NO_PROGRESS", "hint": "simp found no rewrite rule for current goal"}
    if "grind" in low and ("failed" in low or "could not" in low):
        return {"code": "GRIND_FAILED", "hint": "grind did not close the goal"}
    if "unsolved goals" in low:
        return {"code": "UNSOLVED_GOALS", "hint": "tactic transformed state without closing all goals"}
    if "type mismatch" in low or "application type mismatch" in low:
        return {"code": "TYPE_MISMATCH", "hint": "expression or hypothesis type mismatch"}
    if "expected token" in low or "unexpected token" in low or "parse" in low:
        return {"code": "TACTIC_PARSE_ERR", "hint": "invalid Lean 4 tactic syntax"}
    if "unknown package" in low or "object file" in low or "mathlib" in low:
        return {"code": "MISSING_DEPENDENCY", "hint": "external import unavailable"}
    return {"code": "OTHER_ERROR", "hint": "tactic rejected by Lean elaborator"}


def is_valid_tactic_syntax(tac: str) -> Tuple[bool, str]:
    """Reject empty, forbidden, control-char, or byte-corrupted tactic strings."""
    t = tac.strip()
    if not t:
        return False, "empty"
    if len(t) > 96:
        return False, "too_long"
    if FORBIDDEN_RE.search(t):
        return False, "forbidden"
    if BAD_CHAR_RE.search(t):
        return False, "invalid_utf8"
    # Reject runs of non-ASCII symbols atypical of Init tactics (garbled byte beam)
    non_ascii = sum(1 for ch in t if ord(ch) > 127)
    if non_ascii > 6 and non_ascii / max(1, len(t)) > 0.35:
        return False, "garbled_utf8"
    # Unbalanced delimiters
    if t.count("(") != t.count(")") or t.count("[") != t.count("]") or t.count("{") != t.count("}"):
        return False, "unbalanced_delim"
    return True, "ok"


def structural_openers(sig: GoalSignature, goal: str = "") -> List[str]:
    """Non-oracle structural progress tactics suggested by public goal shape."""
    out: List[str] = []
    if sig.has_and or sig.has_iff:
        out.append("constructor")
    if sig.has_if_match:
        out.append("split")
    if sig.has_forall_or_arrow:
        out.append("intros")
    if sig.has_fun_eq:
        out.append("funext")
    # Safe generic closers prioritized by goal class (never peeking proofs!)
    if sig.is_closed_prop:
        out.extend(["decide", "rfl", "omega", "simp", "grind", "constructor"])
    elif sig.has_uninterp_type:
        # Uninterpreted type vars: grind/intros/simp/rfl outperform decide
        out.extend(["intros", "grind", "simp", "rfl", "assumption", "omega", "decide"])
    elif sig.has_arith:
        out.extend(["omega", "decide", "grind", "simp", "rfl", "constructor"])
    elif sig.has_bool:
        out.extend(["decide", "simp", "grind", "rfl", "cases h"])
    else:
        out.extend(["grind", "simp", "decide", "omega", "rfl", "constructor", "trivial", "assumption"])
    # Deduplicate preserving order
    seen, dedup = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            dedup.append(t)
    return dedup


def apply_ldt_goal_membrane(
    goal: str,
    model_cands: Sequence[Tuple[str, float]],
    *,
    budget_k: int = 8,
    reserve_structural: int = 2,
    reserve_closers: int = 3,
    allow_elim_decide_uninterp: bool = True,
    allow_elim_omega_pure_bool: bool = True,
    extra_prior_cands: Sequence[str] = (),
) -> Dict[str, Any]:
    """Apply non-oracle LDT inter-pass projection `Pi_LDT` to tactic proposals.

    Returns projected `(tactic, score)` list of length `<= budget_k` plus exact
    audit counters (`eliminated_count`, `sanitized_utf8_count`,
    `structural_slots_added`, `sig`).
    """
    sig = extract_goal_signature(goal)
    sanitized_utf8 = 0
    eliminated = 0
    kept_model: List[Tuple[str, float]] = []
    seen: set[str] = set()

    for tac, lp in model_cands:
        t = re.sub(r"\s+", " ", tac.strip())
        ok, why = is_valid_tactic_syntax(t)
        if not ok:
            if why in ("invalid_utf8", "garbled_utf8"):
                sanitized_utf8 += 1
            else:
                eliminated += 1
            continue
        head = t.split()[0]
        # Soundness-safe type-precondition elimination (never eliminates valid closed numeric decide!)
        if (
            allow_elim_decide_uninterp
            and head == "decide"
            and sig.has_uninterp_type
            and not sig.is_closed_prop
            and not sig.has_bool
        ):
            eliminated += 1
            continue
        if (
            allow_elim_omega_pure_bool
            and head == "omega"
            and sig.has_bool
            and not sig.has_arith
            and not sig.has_le_lt
        ):
            eliminated += 1
            continue
        if t not in seen:
            seen.add(t)
            kept_model.append((t, float(lp)))

    # Assemble projected beam with guaranteed structural & closer coverage
    struct_cands = []
    if sig.has_and or sig.has_iff:
        struct_cands.append("constructor")
    if sig.has_if_match:
        struct_cands.append("split")
    if sig.has_forall_or_arrow:
        struct_cands.append("intros")

    # Never drop `constructor` / `split` on compound goals even if model is narrow
    openers = structural_openers(sig, goal)
    merged: List[Tuple[str, float]] = []
    used: set[str] = set()
    structural_slots_added = 0

    def _add(t: str, score: float, is_struct: bool = False) -> None:
        nonlocal structural_slots_added
        if t in used or len(merged) >= budget_k:
            return
        used.add(t)
        merged.append((t, score))
        if is_struct:
            structural_slots_added += 1

    # 1. Top model proposals (keeping non-degenerate lead)
    m_cap = max(1, budget_k - min(reserve_structural, len(struct_cands)) - min(reserve_closers, len(openers)))
    # Reserve explicit slot for `grind` / goal-appropriate opener so model bias cannot starve it
    for t, lp in kept_model[:m_cap]:
        _add(t, lp)
    # 2. Structural openers (`constructor`, `split`, `intros`)
    for t in struct_cands[:reserve_structural]:
        _add(t, -2.5, is_struct=True)
    # 3. Extra prior candidates (e.g. from RLT controller)
    for t in extra_prior_cands:
        ok, _ = is_valid_tactic_syntax(t)
        if ok:
            _add(t, -2.0)
    # 4. Remaining safe goal-matched closers (e.g., grind, decide, omega, simp, rfl)
    for t in openers:
        _add(t, -3.0)
    # 5. Any remaining clean model candidates
    for t, lp in kept_model:
        _add(t, lp)

    return {
        "candidates": merged,
        "sig": sig.to_dict(),
        "eliminated_count": eliminated,
        "sanitized_utf8_count": sanitized_utf8,
        "structural_slots_added": structural_slots_added,
        "hint": (
            f"goal_class={'closed' if sig.is_closed_prop else 'uninterp' if sig.has_uninterp_type else 'arith' if sig.has_arith else 'bool' if sig.has_bool else 'general'}; "
            f"struct={struct_cands}; filtered={eliminated + sanitized_utf8}"
        ),
    }


def apply_defect_repair_filter(
    last_defect: str,
    prev_tactics: Sequence[str],
    candidates: Sequence[Tuple[str, float]],
) -> List[Tuple[str, float]]:
    """LDT inter-pass state update: prune tactics refuted by typed Lean defect."""
    tried_heads = {t.strip() for t in prev_tactics}
    out: List[Tuple[str, float]] = []
    for t, lp in candidates:
        ts = t.strip()
        # Do not repeat identical failed tactic on the same state
        if ts in tried_heads:
            continue
        if last_defect == "DECIDE_FAILED" and ts == "decide":
            continue
        if last_defect == "OMEGA_FAILED" and ts == "omega":
            continue
        if last_defect == "GRIND_FAILED" and ts == "grind":
            continue
        if last_defect == "SIMP_NO_PROGRESS" and ts == "simp":
            continue
        if last_defect == "MISSING_DEPENDENCY":
            continue
        out.append((t, lp))
    return out
