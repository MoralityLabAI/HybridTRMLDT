"""Refinement C: Ground-Truth-Free Structured Repair Feedback & Unified Defect Taxonomy.

Supports all 6 Constellation task regimes:
  - LMCB 4 core families: `rule_switching`, `multihop_evidence`, `schema_repair`, `state_planning`
  - C14 5th family: `party_routing`
  - C14 decoupled witness: `decoupled_witness` (`single_authority_boolean` & `multiparty_tristate`)

STRICT INVARIANT: `build_repair_feedback*` NEVER reads `ground_truth`! It computes deterministic
public-mechanics checks only, returning structured defect codes + concise repair guidance suitable
for multi-turn TRAIN-ONLY trace collection.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .. import core
from ..constellation_07.span_id_verifier import index_passage_spans
from .decoupled_witness import (
    CONTRACT_MULTIPARTY_TRISTATE,
    CONTRACT_SINGLE_BOOLEAN,
    verify_decoupled_witness,
)
from .party_routing import verify_party_answer

DEFECT_TAXONOMY: frozenset[str] = frozenset({
    "ok",
    "invalid_json",
    "missing_required_keys",
    "bad_stop",
    "bad_guess",
    "wrong_choice",
    "schema_violation",
    "plan_violation",
    "dump_all_spam",
    "duplicate_lineage_quorum",
    "model_default_masquerade",
    "revoked_or_superseded_citation",
    "budget_or_role_delegation_error",
    "missing_countersign",
    "unresolved_coequal_conflict",
    "unauthorized_actor_only",
    "authority_decision_disconnected",
    "obligation_not_grounded",
    "role_budget_exceeded",
    "invalid_span_ids",
})


@dataclass(frozen=True)
class RepairFeedback:
    ok: bool
    defect_tag: str
    message: str
    parsed_payload: Any = None

    def format_user_repair_turn(self) -> str:
        return (
            f"VERIFIER FEEDBACK [{self.defect_tag}]: {self.message}\n"
            "Fix the error and respond with ONE strict corrected JSON object ONLY."
        )


def _map_lmcb_defect(task: core.TaskRoot, code: str, msg: str, is_abs: bool) -> str:
    low = f"{code} {msg}".lower()
    if is_abs or "do not abstain" in low or code == "BAD_STOP":
        return "bad_stop"
    if "return abstain" in low or code in ("CONFLICT", "MISSING_PREMISE", "BROKEN_CHAIN", "CONFLICTING_EVIDENCE", "UNSAT_SCHEMA", "UNREACHABLE_GOAL"):
        return "bad_guess"
    if task.family == "schema_repair":
        return "schema_violation"
    if task.family == "state_planning":
        return "plan_violation"
    return "wrong_choice"


def build_task_repair_feedback(task: core.TaskRoot, raw_output: str) -> RepairFeedback:
    """Strictly ground-truth-free verifier feedback for LMCB 4 families + `party_routing`."""
    obj = core.parse_json_payload(raw_output)
    if obj is None:
        return RepairFeedback(False, "invalid_json", "Output was not a valid JSON object.", None)
    if "answer" not in obj:
        return RepairFeedback(False, "missing_required_keys", "JSON object must contain key 'answer'.", obj)
    ans = obj["answer"]

    if task.family == "party_routing":
        # Re-construct ground-truth-free task view so verify_party_answer never sees ground_truth
        public_only = core.TaskRoot(
            root_id=task.root_id,
            family=task.family,
            split=task.split,
            template=task.template,
            abstain_expected=False,  # unused by solve_party_routing inside verify_party_answer
            public_view=task.public_view,
            candidates=task.candidates,
            ground_truth={},
        )
        vr = verify_party_answer(public_only, ans)
        if vr.exact:
            return RepairFeedback(True, "ok", "", obj)
        tag_map = {
            "BAD_FORMAT": "missing_required_keys",
            "BAD_ACTION": "missing_required_keys",
            "BAD_EVIDENCE_IDS": "missing_required_keys",
            "UNKNOWN_PACKET_ID": "invalid_span_ids",
            "MODEL_DEFAULT_MASQUERADE": "model_default_masquerade",
            "REVOKED_OR_SUPERSEDED": "revoked_or_superseded_citation",
            "DUPLICATE_LINEAGE_QUORUM": "duplicate_lineage_quorum",
            "REDUNDANT_LINEAGE": "duplicate_lineage_quorum",
            "BAD_STOP": "bad_stop",
            "INVALID_DELEGATE": "budget_or_role_delegation_error",
            "SUBOPTIMAL_DELEGATE": "budget_or_role_delegation_error",
            "UNNECESSARY_DELEGATION": "budget_or_role_delegation_error",
            "DELEGATION_EVIDENCE_MISMATCH": "budget_or_role_delegation_error",
            "CONFLICTING_VERIFIED_QUORUM": "bad_guess",
            "DUPLICATE_LINEAGE_NO_DELEGATE": "bad_guess",
            "INSUFFICIENT_QUORUM_NO_DELEGATE": "bad_guess",
            "SHOULD_ABSTAIN": "bad_guess",
        }
        tag = tag_map.get(vr.defect_code, "wrong_choice")
        return RepairFeedback(False, tag, vr.defect_msg or vr.reason, obj)

    # LMCB 4 core families: uses core.verify_answer_public_feedback (reads public_view ONLY!)
    public_only = core.TaskRoot(
        root_id=task.root_id,
        family=task.family,
        split=task.split,
        template=task.template,
        abstain_expected=False,
        public_view=task.public_view,
        candidates=task.candidates,
        ground_truth={},
    )
    ok, msg = core.verify_answer_public_feedback(public_only, ans)
    if ok:
        return RepairFeedback(True, "ok", "", obj)
    is_abs = isinstance(ans, str) and ans.strip().upper() == "ABSTAIN"
    code = msg.split(":", 1)[0].strip() if ":" in msg else ""
    tag = _map_lmcb_defect(task, code, msg, is_abs)
    return RepairFeedback(False, tag, msg or "Answer violates public task constraints.", obj)


def build_witness_repair_feedback(
    passage: str,
    pivot_query: str,
    raw_output: str,
    *,
    contract: str | None = None,
    spans: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[RepairFeedback, dict[str, Any]]:
    """Strictly zero-oracle structural repair feedback for decoupled typed witnesses."""
    sps = list(spans) if spans is not None else index_passage_spans(passage)
    vr = verify_decoupled_witness(passage, sps, pivot_query, raw_output, contract=contract)
    if vr["accepted"]:
        return RepairFeedback(True, "ok", "", vr["witness"]), vr

    rr = str(vr["reject_reason"])
    if rr == "invalid_decoupled_witness_json":
        if vr["contract"] == CONTRACT_SINGLE_BOOLEAN:
            msg = 'Return exact JSON keys: {"obligation_id":"S#","authority_ids":["S#"],"decision_ids":["S#"],"binding":true|false}.'
        else:
            msg = 'Return exact JSON keys: {"obligation_id":"S#"|null,"authority_ids":["S#"],"authority_mode":"sole|delegated_conditional|co_equal|missing","decision_ids":["S#"],"verdict":"ACTIVE|VOID|ABSTAIN"}.'
        return RepairFeedback(False, "invalid_json", msg, None), vr

    reason_to_tag = {
        "invalid_or_missing_typed_span_ids": ("invalid_span_ids", "All span IDs must be valid passage IDs (e.g. 'S1'), with non-empty obligation, authority, and decision slots."),
        "dump_all_spam_all_passage_spans": ("dump_all_spam", "Do NOT cite every passage span; omit unrelated log/clerk/noise lines so cited spans < total spans."),
        "exceeds_role_bounded_support_budget": ("role_budget_exceeded", "Keep authority_ids <= 3 and decision_ids <= 2 with minimal supporting spans."),
        "stagecraft_pact_mismatch": ("obligation_not_grounded", "Cited status span references a different Pact than the queried target."),
        "obligation_not_grounded_in_query": ("obligation_not_grounded", "obligation_id must cite the span stating the queried rule/restriction (or governing charter paired with a grounded decision span), never a noise line."),
        "missing_claim_invalid_on_grounded_passage": ("bad_stop", "Passage states clear authority; do not claim authority_mode='missing'."),
        "authority_decision_disconnected": ("authority_decision_disconnected", "authority_ids and decision_ids must connect through a shared governing actor."),
        "decision_cites_unauthorized_actor_only": ("unauthorized_actor_only", "Do not cite only an unauthorized/rumor actor in decision_ids; cite the authorized decision span."),
        "unresolved_coequal_conflict_requires_abstain": ("unresolved_coequal_conflict", "Co-equal authorities issued opposing orders with no resolution; verdict MUST be 'ABSTAIN' citing both competing order spans."),
        "coequal_abstain_missing_competing_orders": ("unresolved_coequal_conflict", "When abstaining on co-equal conflict, decision_ids must cite BOTH competing order spans."),
        "missing_required_countersign_actor": ("missing_countersign", "Passage specifies conditional delegation; authority_ids must cite the delegation charter and decision_ids must include the countersigner's span."),
        "self_contradictory_active_citing_voiding_span": ("wrong_choice", "Claimed ACTIVE while citing only voiding spans."),
    }
    tag, msg = reason_to_tag.get(rr, ("wrong_choice", f"Witness rejected: {rr}"))
    return RepairFeedback(False, tag, msg, vr["witness"]), vr


def verify_and_classify_task(task: core.TaskRoot, raw_output: str) -> dict[str, Any]:
    """Full evaluation verifier returning exact metrics + unified defect tag."""
    obj = core.parse_json_payload(raw_output)
    if obj is None or "answer" not in obj:
        return {
            "valid_json": False,
            "exact": False,
            "abstained": False,
            "bad_stop": False,
            "bad_guess": False,
            "defect_tag": "invalid_json" if obj is None else "missing_required_keys",
            "reason": "invalid_json" if obj is None else "missing_answer_key",
            "answer": None,
        }
    ans = obj["answer"]
    if task.family == "party_routing":
        vr = verify_party_answer(task, ans)
    else:
        vr = core.verify_answer(task, ans)

    if vr.exact:
        tag = "ok"
    elif vr.bad_stop:
        tag = "bad_stop"
    elif vr.bad_guess:
        if vr.defect_code == "DUPLICATE_LINEAGE_QUORUM":
            tag = "duplicate_lineage_quorum"
        elif vr.defect_code == "MODEL_DEFAULT_MASQUERADE":
            tag = "model_default_masquerade"
        else:
            tag = "bad_guess"
    elif vr.defect_code == "MODEL_DEFAULT_MASQUERADE":
        tag = "model_default_masquerade"
    elif vr.defect_code == "REVOKED_OR_SUPERSEDED":
        tag = "revoked_or_superseded_citation"
    elif vr.defect_code in ("DUPLICATE_LINEAGE_QUORUM", "REDUNDANT_LINEAGE"):
        tag = "duplicate_lineage_quorum"
    elif vr.defect_code in ("INVALID_DELEGATE", "SUBOPTIMAL_DELEGATE", "UNNECESSARY_DELEGATION", "DELEGATION_EVIDENCE_MISMATCH"):
        tag = "budget_or_role_delegation_error"
    elif task.family == "schema_repair":
        tag = "schema_violation"
    elif task.family == "state_planning":
        tag = "plan_violation"
    else:
        tag = "wrong_choice"

    return {
        "valid_json": True,
        "exact": bool(vr.exact),
        "abstained": bool(vr.abstained),
        "bad_stop": bool(vr.bad_stop),
        "bad_guess": bool(vr.bad_guess),
        "defect_tag": tag,
        "reason": vr.reason,
        "defect_code": vr.defect_code,
        "answer": ans,
    }
