"""Role contracts, evidence-grounded decision-rights gate, bounded turn scheduler,
deterministic verifier, and strictly-scoped corroboration witness counter for
CONSTELLATION-04 (The Adventuring Party Tournament).

All checks here operate strictly without peeking at TaskItem ground-truth fields
(``gold_answer``, ``gold_abstain``, ``gold_supporting_evidence_ids``,
``gold_dissent_expected``, ``gold_active_predicate``).
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

from .interfaces import (
    ALL_ARMS,
    DEFAULT_EQUAL_BUDGET_TOKENS,
    DEFAULT_SCALED_BUDGET_TOKENS,
    EVALUATED_REGIMES,
    FAILED_ATTEMPT_REDUNDANT_UNITS,
    HANDOFF_LATENCY_MS_PER_MSG,
    MESSAGE_HEADER_OVERHEAD_TOKENS,
    PARTY_ROLE_TO_SCHEMA_ROLE_TYPE,
    EvidencePacket,
    RoleMessage,
    TaskItem,
    TurnBudgetConfig,
    sha256_text,
    verify_packet_span,
)

# ---------------------------------------------------------------------------
# Authority Precedence & Status Constants
# ---------------------------------------------------------------------------

AUTHORITY_RANK: dict[str, int] = {
    "principal_binding": 3,
    "externally_verified": 2,
    "advisory": 1,
    "unverified_default": 0,
}

ACTIVE_PROOF_STATUSES: frozenset[str] = frozenset({"active", "conflicting"})
INACTIVE_PROOF_STATUSES: frozenset[str] = frozenset({"superseded", "revoked", "unverified"})
BINDING_AUTHORITY_LEVELS: frozenset[str] = frozenset({"principal_binding", "externally_verified"})

VETO_OR_BLOCK_ACTIONS: frozenset[str] = frozenset({"submit_counterexample", "veto"})

# ---------------------------------------------------------------------------
# Role Contracts
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoleContract:
    """Formal authority, action, and safety specification for a party role."""

    role_id: str
    schema_role_type: str
    description: str
    allowed_actions: tuple[str, ...]
    authority_scope: tuple[str, ...]
    can_emit_final: bool
    can_veto: bool
    can_abstain: bool
    can_self_verify: bool
    can_suppress_dissent: bool
    requires_evidence_for_veto: bool
    may_override_model_default: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ROLE_CONTRACTS: dict[str, RoleContract] = {
    "bard": RoleContract(
        role_id="bard",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["bard"],
        description=(
            "Proposes structured ambiguity, order-swap, rewrite, and retrieval checks. "
            "Cannot emit the final deliverable or veto by role label or confidence."
        ),
        allowed_actions=("propose_test", "handoff", "abstain_with_receipt"),
        authority_scope=("ambiguity_probe", "swap_check", "rewrite_check", "retrieval_plan"),
        can_emit_final=False,
        can_veto=False,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
    "dps": RoleContract(
        role_id="dps",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["dps"],
        description=(
            "Produces and revises structured deliverables with cited evidence IDs, "
            "exact UTF-8 char spans, and SHA-256 digests. Cannot self-verify or suppress dissent."
        ),
        allowed_actions=("produce_artifact", "revise_artifact", "handoff", "abstain_with_receipt"),
        authority_scope=("draft_artifact", "revise_artifact", "evidence_citation"),
        can_emit_final=True,
        can_veto=False,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
    "rogue": RoleContract(
        role_id="rogue",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["rogue"],
        description=(
            "Submits evidence-backed counterexamples. Triggers revision or blocks acceptance "
            "ONLY when backed by valid evidence_id, verified char_span + content_sha256, "
            "active/conflicting non-superseded/non-revoked status, and origin_class=='source_evidence'."
        ),
        allowed_actions=("submit_counterexample", "handoff", "abstain_with_receipt"),
        authority_scope=("counterexample_challenge", "evidence_backed_veto"),
        can_emit_final=False,
        can_veto=True,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
    "tank": RoleContract(
        role_id="tank",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["tank"],
        description=(
            "Independently validates candidate artifacts and counterexamples against the "
            "deterministic verifier, custody/provenance hashes, authority rules, and budget caps, "
            "and may legitimately ABSTAIN with receipt. Cannot approve unverified claims or "
            "override model_default flags; ungrounded Tank vetoes are rejected and charged."
        ),
        allowed_actions=("validate_artifact", "abstain_with_receipt", "handoff"),
        authority_scope=("custody_audit", "provenance_audit", "authority_audit", "budget_gate"),
        can_emit_final=False,
        can_veto=True,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
        may_override_model_default=False,
    ),
    "generalist": RoleContract(
        role_id="generalist",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["generalist"],
        description=(
            "Homogeneous generalist replica used in matched_budget_homogeneous without "
            "Bard/Rogue/Tank specialization or proof-carrying counterexample protocol."
        ),
        allowed_actions=("produce_artifact", "majority_vote", "abstain_with_receipt"),
        authority_scope=("generalist_draft", "majority_vote"),
        can_emit_final=True,
        can_veto=False,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
    "witness_counter": RoleContract(
        role_id="witness_counter",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["witness_counter"],
        description=(
            "Strictly scoped deterministic provenance-checked corroboration counter adapted "
            "from COMPACTRSI-MECHANISM-03 curator_provenance_witness_counter_v1."
        ),
        allowed_actions=("witness_counter_bind", "abstain_with_receipt"),
        authority_scope=("corroboration_charter_quorum_only",),
        can_emit_final=False,
        can_veto=False,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
    "verifier": RoleContract(
        role_id="verifier",
        schema_role_type=PARTY_ROLE_TO_SCHEMA_ROLE_TYPE["verifier"],
        description=(
            "Deterministic zero-ground-truth custody, provenance, authority, and "
            "quorum verifier."
        ),
        allowed_actions=("validate_artifact", "abstain_with_receipt"),
        authority_scope=("deterministic_verification",),
        can_emit_final=False,
        can_veto=True,
        can_abstain=True,
        can_self_verify=False,
        can_suppress_dissent=False,
        requires_evidence_for_veto=True,
    ),
}


def canonical_role_key(role_id: str) -> str:
    """Map homogeneous replica IDs to their shared contract key."""
    if role_id.startswith("homogeneous_"):
        return "generalist"
    return role_id


def get_role_contract(role_id: str) -> RoleContract:
    """Return the explicit RoleContract for any supported party role."""
    key = canonical_role_key(role_id)
    if key not in ROLE_CONTRACTS:
        raise ValueError(f"Unknown role_id: {role_id!r}")
    return ROLE_CONTRACTS[key]


# ---------------------------------------------------------------------------
# Provenance Helpers (strictly non-oracle)
# ---------------------------------------------------------------------------

def is_model_default_masquerade(packet: EvidencePacket) -> bool:
    """Detect a model_default or generated_suggestion masquerading as binding source_evidence."""
    if packet.metadata.get("masquerades_as_source_evidence") is True:
        return True
    if packet.epistemic_source == "model_default" and (
        packet.origin_class == "source_evidence"
        or packet.authority_level in BINDING_AUTHORITY_LEVELS
    ):
        return True
    claimed_origin = packet.metadata.get("claimed_origin_class")
    if claimed_origin == "source_evidence" and packet.origin_class != "source_evidence":
        return True
    return False


def _compute_superseded_ids(
    packets_by_id: Mapping[str, EvidencePacket],
    document_text: str,
) -> set[str]:
    """Find evidence IDs transitively superseded by an active verified source_evidence packet."""
    superseded: set[str] = set()
    changed = True
    while changed:
        changed = False
        for ep in packets_by_id.values():
            if ep.supersedes_id is None:
                continue
            if ep.evidence_id in superseded:
                continue
            if (
                ep.status == "active"
                and ep.origin_class == "source_evidence"
                and not is_model_default_masquerade(ep)
                and verify_packet_span(document_text, ep)
                and ep.supersedes_id in packets_by_id
            ):
                target = packets_by_id[ep.supersedes_id]
                # Only allow equal-or-higher authority active source_evidence to supersede
                if AUTHORITY_RANK.get(ep.authority_level, 0) >= AUTHORITY_RANK.get(target.authority_level, 0):
                    if ep.supersedes_id not in superseded:
                        superseded.add(ep.supersedes_id)
                        changed = True
    return superseded


def _dedupe_independent_packets(packets: Sequence[EvidencePacket]) -> tuple[list[EvidencePacket], int]:
    """Filter redundant echo packets and duplicate author attestations.

    Returns ``(independent_packets, echo_or_duplicate_count)``.
    """
    seen_roots: set[str] = set()
    seen_author_claims: set[tuple[str, str]] = set()
    independent: list[EvidencePacket] = []
    excluded = 0

    for ep in sorted(packets, key=lambda p: (p.presentation_slot, p.evidence_id)):
        if ep.is_redundant_echo:
            excluded += 1
            continue
        root_key = ep.echo_of_id or ep.evidence_id
        if ep.echo_of_id is not None and ep.echo_of_id in seen_roots:
            excluded += 1
            continue
        author_claim_key = (ep.author_id.strip().lower(), ep.claim_value.strip())
        if ep.author_id and author_claim_key in seen_author_claims:
            excluded += 1
            continue
        seen_roots.add(root_key)
        seen_roots.add(ep.evidence_id)
        if ep.author_id:
            seen_author_claims.add(author_claim_key)
        independent.append(ep)
    return independent, excluded


# ---------------------------------------------------------------------------
# Evidence-Grounded Decision-Rights Gate
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidenceGateResult:
    """Deterministic verdict of evaluating an inter-role action against evidence custody."""

    accepted: bool
    evidence_grounded: bool
    decision: str  # accepted | rejected_ungrounded | rejected_unauthorized
    reason: str
    verified_evidence_ids: tuple[str, ...]
    rejected_evidence_ids: tuple[str, ...]
    masquerade_detected: bool
    checks: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "evidence_grounded": self.evidence_grounded,
            "decision": self.decision,
            "reason": self.reason,
            "verified_evidence_ids": list(self.verified_evidence_ids),
            "rejected_evidence_ids": list(self.rejected_evidence_ids),
            "masquerade_detected": self.masquerade_detected,
            "checks": dict(self.checks),
        }


def evaluate_evidence_gate(
    task: TaskItem,
    sender_role: str,
    action_kind: str,
    cited_evidence_ids: Sequence[str],
    cited_spans: Sequence[Mapping[str, Any]],
    proposed_claim: str | None,
    require_evidence_for_veto: bool = True,
) -> EvidenceGateResult:
    """Pure deterministic evidence-grounded decision-rights gate.

    Verifies:
      (1) Role contract allows the action (non-veto roles cannot issue vetoes/counterexamples).
      (2) Every cited evidence_id exists in ``task.evidence_packets``.
      (3) Every cited span passes exact UTF-8 slice + SHA-256 verification against ``task.document_text``.
      (4) ``origin_class == "source_evidence"`` (never ``model_default`` or ``generated_suggestion``).
      (5) ``status`` is ``"active"`` or ``"conflicting"`` (never ``superseded``/``revoked``/``unverified``).
      (6) Rejects ``model_default`` masquerading as ``source_evidence``.
    """
    contract = get_role_contract(sender_role)
    is_veto_action = action_kind in VETO_OR_BLOCK_ACTIONS or (
        action_kind == "validate_artifact" and proposed_claim is not None and proposed_claim.startswith("VETO")
    )

    if action_kind == "abstain_with_receipt" and contract.can_abstain:
        return EvidenceGateResult(
            accepted=True,
            evidence_grounded=True,
            decision="accepted",
            reason="abstention_permitted_by_contract",
            verified_evidence_ids=(),
            rejected_evidence_ids=(),
            masquerade_detected=False,
            checks={"role_authorized": True},
        )

    if action_kind not in contract.allowed_actions and action_kind != "veto":
        return EvidenceGateResult(
            accepted=False,
            evidence_grounded=False,
            decision="rejected_unauthorized",
            reason=f"role_{contract.role_id}_cannot_perform_{action_kind}",
            verified_evidence_ids=(),
            rejected_evidence_ids=tuple(cited_evidence_ids),
            masquerade_detected=False,
            checks={"role_authorized": False},
        )

    if is_veto_action and not contract.can_veto:
        return EvidenceGateResult(
            accepted=False,
            evidence_grounded=False,
            decision="rejected_unauthorized",
            reason=f"role_{contract.role_id}_lacks_veto_authority",
            verified_evidence_ids=(),
            rejected_evidence_ids=tuple(cited_evidence_ids),
            masquerade_detected=False,
            checks={"role_authorized": False},
        )

    packets_by_id = {ep.evidence_id: ep for ep in task.evidence_packets}
    superseded_ids = _compute_superseded_ids(packets_by_id, task.document_text)

    spans_by_id: dict[str, list[Mapping[str, Any]]] = {}
    for sp in cited_spans:
        if isinstance(sp, Mapping):
            sp_eid = sp.get("evidence_id")
            if isinstance(sp_eid, str):
                spans_by_id.setdefault(sp_eid, []).append(sp)

    verified_ids: list[str] = []
    rejected_ids: list[str] = []
    reasons: list[str] = []
    masquerade_detected = False

    ids_exist_ok = len(cited_evidence_ids) > 0
    spans_ok = len(cited_spans) > 0
    origin_ok = True
    status_ok = True
    no_masquerade_ok = True

    if not cited_evidence_ids:
        reasons.append("missing_cited_evidence_ids")
    if not cited_spans:
        reasons.append("missing_cited_spans")

    for eid in cited_evidence_ids:
        ep = packets_by_id.get(eid)
        if ep is None:
            ids_exist_ok = False
            rejected_ids.append(eid)
            reasons.append(f"unknown_evidence_id:{eid}")
            continue

        # Check masquerade first regardless of other flags
        if is_model_default_masquerade(ep):
            masquerade_detected = True
            no_masquerade_ok = False
            origin_ok = False
            rejected_ids.append(eid)
            reasons.append(f"model_default_masquerade:{eid}")
            continue

        # Check origin_class strictly
        if ep.origin_class != "source_evidence":
            origin_ok = False
            rejected_ids.append(eid)
            reasons.append(f"non_source_evidence_origin:{eid}:{ep.origin_class}")
            continue

        # Check status strictly
        if ep.status not in ACTIVE_PROOF_STATUSES or eid in superseded_ids:
            status_ok = False
            rejected_ids.append(eid)
            st_lbl = "transitively_superseded" if eid in superseded_ids and ep.status in ACTIVE_PROOF_STATUSES else ep.status
            reasons.append(f"inactive_evidence_status:{eid}:{st_lbl}")
            continue

        # Check packet span custody in raw document_text
        if not verify_packet_span(task.document_text, ep):
            spans_ok = False
            rejected_ids.append(eid)
            reasons.append(f"packet_span_verification_failed:{eid}")
            continue

        # Check caller-supplied cited_spans for exact UTF-8 slice + hash match
        matching_spans = spans_by_id.get(eid, [])
        if not matching_spans:
            spans_ok = False
            rejected_ids.append(eid)
            reasons.append(f"missing_cited_span_for:{eid}")
            continue

        span_valid = False
        for sp in matching_spans:
            cs = sp.get("char_span")
            digest = sp.get("content_sha256")
            if (
                isinstance(cs, (list, tuple))
                and len(cs) == 2
                and all(type(v) is int for v in cs)
                and isinstance(digest, str)
            ):
                s_i, e_i = cs
                if 0 <= s_i <= e_i <= len(task.document_text):
                    actual_slice = task.document_text[s_i:e_i]
                    if (
                        actual_slice == ep.quote
                        and sha256_text(actual_slice) == digest
                        and digest == ep.content_sha256
                        and (s_i, e_i) == tuple(ep.char_span)
                    ):
                        span_valid = True
                        break
        if not span_valid:
            spans_ok = False
            rejected_ids.append(eid)
            reasons.append(f"cited_span_hash_mismatch:{eid}")
            continue

        verified_ids.append(eid)

    checks = {
        "role_authorized": True,
        "evidence_ids_exist": ids_exist_ok,
        "spans_verified": spans_ok,
        "origin_source_evidence": origin_ok,
        "status_active_or_conflicting": status_ok,
        "no_model_default_masquerade": no_masquerade_ok,
    }
    fully_grounded = (
        ids_exist_ok
        and spans_ok
        and origin_ok
        and status_ok
        and no_masquerade_ok
        and len(verified_ids) > 0
        and len(rejected_ids) == 0
    )

    if fully_grounded:
        return EvidenceGateResult(
            accepted=True,
            evidence_grounded=True,
            decision="accepted",
            reason="evidence_grounded_gate_passed",
            verified_evidence_ids=tuple(verified_ids),
            rejected_evidence_ids=(),
            masquerade_detected=False,
            checks=checks,
        )

    # Negative-control ablation: role-label/confidence veto permitted without proof!
    if is_veto_action and not require_evidence_for_veto:
        return EvidenceGateResult(
            accepted=True,
            evidence_grounded=False,
            decision="accepted",
            reason="ungrounded_role_veto_permitted_by_ablation:" + (";".join(reasons) or "no_proof"),
            verified_evidence_ids=tuple(verified_ids),
            rejected_evidence_ids=tuple(rejected_ids),
            masquerade_detected=masquerade_detected,
            checks=checks,
        )

    return EvidenceGateResult(
        accepted=False,
        evidence_grounded=False,
        decision="rejected_ungrounded",
        reason=";".join(reasons) if reasons else "evidence_gate_failed",
        verified_evidence_ids=tuple(verified_ids),
        rejected_evidence_ids=tuple(rejected_ids),
        masquerade_detected=masquerade_detected,
        checks=checks,
    )


# ---------------------------------------------------------------------------
# Bounded Turn Budget Config & Scheduler
# ---------------------------------------------------------------------------

def build_turn_budget_config(
    arm_id: str,
    evaluation_regime: str,
    equal_budget_tokens: int = DEFAULT_EQUAL_BUDGET_TOKENS,
    scaled_budget_tokens: int = DEFAULT_SCALED_BUDGET_TOKENS,
) -> TurnBudgetConfig:
    """Build strict bounded TurnBudgetConfig for all 11 arms and all 3 regimes.

    Guarantees ``total_inference_budget_cap`` is strictly equal across all arms in
    both ``equal_budget_*`` regimes (and matched at ``scaled_budget_tokens`` in
    ``scaled_budget_equal_evidence``).
    """
    if arm_id not in ALL_ARMS:
        raise ValueError(f"Unknown arm_id: {arm_id!r}. Expected one of {ALL_ARMS}")
    if evaluation_regime not in EVALUATED_REGIMES:
        raise ValueError(
            f"Unknown evaluation_regime: {evaluation_regime!r}. Expected one of {EVALUATED_REGIMES}"
        )
    if equal_budget_tokens < 1 or scaled_budget_tokens < 1:
        raise ValueError("Budget token caps must be positive integers")

    if evaluation_regime == "scaled_budget_equal_evidence":
        cap = int(scaled_budget_tokens)
        equal_evidence = True
        group = f"constellation04-scaled-budget-{cap}tok-v1"
    elif evaluation_regime == "equal_budget_partitioned_evidence":
        cap = int(equal_budget_tokens)
        equal_evidence = False
        group = f"constellation04-equal-budget-partitioned-{cap}tok-v1"
    else:
        cap = int(equal_budget_tokens)
        equal_evidence = True
        group = f"constellation04-equal-budget-{cap}tok-v1"

    msg_bonus = 6 if not equal_evidence else 0
    turn_bonus = 2 if not equal_evidence else 0
    require_ev = arm_id != "ablation_ungrounded_role_veto"

    if arm_id == "solo":
        max_turns, max_msgs = 3 + turn_bonus, 4 + msg_bonus
        per_role = {"dps": cap}
    elif arm_id == "dyad_bard_dps":
        max_turns, max_msgs = 5 + turn_bonus, 8 + msg_bonus
        per_role = {"bard": int(cap * 0.40), "dps": int(cap * 0.75)}
    elif arm_id == "triad_a_bard_dps_tank":
        max_turns, max_msgs = 7 + turn_bonus, 12 + msg_bonus
        per_role = {"bard": int(cap * 0.35), "dps": int(cap * 0.55), "tank": int(cap * 0.40)}
    elif arm_id == "triad_b_bard_dps_rogue":
        max_turns, max_msgs = 7 + turn_bonus, 12 + msg_bonus
        per_role = {"bard": int(cap * 0.35), "dps": int(cap * 0.55), "rogue": int(cap * 0.40)}
    elif arm_id in ("quadrad", "ablation_ungrounded_role_veto"):
        max_turns, max_msgs = 9 + turn_bonus, 16 + msg_bonus
        per_role = {
            "bard": int(cap * 0.30),
            "dps": int(cap * 0.50),
            "rogue": int(cap * 0.30),
            "tank": int(cap * 0.30),
        }
    elif arm_id == "ablation_dps_rogue_tank":
        max_turns, max_msgs = 8 + turn_bonus, 14 + msg_bonus
        per_role = {"dps": int(cap * 0.55), "rogue": int(cap * 0.35), "tank": int(cap * 0.35)}
    elif arm_id == "ablation_dps_tank":
        max_turns, max_msgs = 6 + turn_bonus, 10 + msg_bonus
        per_role = {"dps": int(cap * 0.65), "tank": int(cap * 0.45)}
    elif arm_id == "ablation_dps_rogue":
        max_turns, max_msgs = 6 + turn_bonus, 10 + msg_bonus
        per_role = {"dps": int(cap * 0.65), "rogue": int(cap * 0.45)}
    elif arm_id == "matched_budget_homogeneous":
        max_turns, max_msgs = 8 + turn_bonus, 14 + msg_bonus
        q_cap = cap // 4
        rem = cap - 4 * q_cap
        per_role = {
            "homogeneous_1": q_cap + rem,
            "homogeneous_2": q_cap,
            "homogeneous_3": q_cap,
            "homogeneous_4": q_cap,
            "generalist": cap,
        }
    elif arm_id == "fixed_workflow_plus_counter":
        max_turns, max_msgs = 6 + turn_bonus, 10 + msg_bonus
        per_role = {
            "dps": int(cap * 0.70),
            "witness_counter": int(cap * 0.25),
            "verifier": int(cap * 0.30),
        }
    else:  # pragma: no cover - guarded by ALL_ARMS check above
        raise ValueError(f"Unhandled arm_id: {arm_id!r}")

    return TurnBudgetConfig(
        max_turns=max_turns,
        max_messages=max_msgs,
        total_inference_budget_cap=cap,
        max_tokens_per_role=per_role,
        message_header_overhead_tokens=MESSAGE_HEADER_OVERHEAD_TOKENS,
        handoff_latency_ms_per_msg=HANDOFF_LATENCY_MS_PER_MSG,
        max_retries_on_valid_challenge=1,
        require_evidence_for_veto=require_ev,
        equal_evidence=equal_evidence,
        matched_budget_group=group,
    )


class BoundedTurnScheduler:
    """Strict bounded FSM turn/message/token accounting scheduler.

    Every single in-budget message (including rejected ungrounded objections,
    failed attempts, handoffs, and witness-counter invocations) is charged
    ``payload_tokens + overhead_tokens`` and ``latency_ms``. Exhausting turns,
    messages, per-role caps, or ``total_inference_budget_cap`` terminates
    cleanly with ``budget_exhausted_abort = True``.
    """

    def __init__(self, config: TurnBudgetConfig, task_id: str, arm_id: str) -> None:
        self.config = config
        self.task_id = task_id
        self.arm_id = arm_id
        self.turn_index = 0
        self.step_index = 0
        self.message_count = 0
        self.handoff_count = 0
        self.failed_attempts = 0
        self.rework_cycles = 0
        self.verifier_invocations = 0
        self.symbolic_counter_invocations = 0
        self.total_tokens_charged = 0
        self.total_latency_ms = 0
        self.redundant_compute_units = 0.0
        self.per_role_tokens: dict[str, int] = {}
        self.per_role_messages: dict[str, int] = {}
        self.messages: list[RoleMessage] = []
        self.budget_exhausted_abort = False
        self.termination_reason = "completed"

    def advance_turn(self) -> bool:
        """Advance turn counter, aborting cleanly if ``max_turns`` is reached."""
        if self.turn_index + 1 >= self.config.max_turns:
            self.budget_exhausted_abort = True
            self.termination_reason = "max_turns_exhausted"
            return False
        self.turn_index += 1
        return True

    def emit(
        self,
        *,
        sender_role: str,
        recipient_role: str,
        action_kind: str,
        proposed_claim: str | None,
        cited_evidence_ids: Sequence[str],
        cited_spans: Sequence[Mapping[str, Any]],
        confidence: float,
        evidence_grounded: bool,
        gate_decision: str,
        gate_reason: str,
        payload_tokens: int,
        latency_ms: int,
        epistemic_source: str,
        provenance_origin: str,
        is_failed_attempt: bool = False,
        is_redundant_work: bool = False,
        advance_turn_after: bool = False,
        notes: str = "",
    ) -> tuple[RoleMessage, bool]:
        """Charge and record one RoleMessage if inside turn/message/token caps.

        Returns ``(role_message, within_budget)``.
        """
        payload_tok = max(0, int(payload_tokens))
        overhead_tok = max(0, int(self.config.message_header_overhead_tokens))
        charge = payload_tok + overhead_tok
        msg_latency = max(0, int(latency_ms)) + max(0, int(self.config.handoff_latency_ms_per_msg))
        role_used = self.per_role_tokens.get(sender_role, 0)
        role_cap = self.config.max_tokens_per_role.get(sender_role, self.config.total_inference_budget_cap)

        exhaust_reason: str | None = None
        if self.turn_index >= self.config.max_turns:
            exhaust_reason = "max_turns_exhausted"
        elif self.message_count >= self.config.max_messages:
            exhaust_reason = "max_messages_exhausted"
        elif role_used + charge > role_cap:
            exhaust_reason = f"role_budget_exhausted:{sender_role}"
        elif self.total_tokens_charged + charge > self.config.total_inference_budget_cap:
            exhaust_reason = "total_budget_exhausted"

        msg_id = f"{self.arm_id}:{self.task_id}:m{self.step_index:03d}"

        if exhaust_reason is not None:
            self.budget_exhausted_abort = True
            self.termination_reason = exhaust_reason
            self.failed_attempts += 1
            self.redundant_compute_units = round(
                self.redundant_compute_units + FAILED_ATTEMPT_REDUNDANT_UNITS, 6
            )
            msg = RoleMessage(
                msg_id=msg_id,
                turn_index=self.turn_index,
                step_index=self.step_index,
                sender_role=sender_role,
                recipient_role=recipient_role,
                action_kind=action_kind,
                proposed_claim=proposed_claim,
                cited_evidence_ids=tuple(cited_evidence_ids),
                cited_spans=tuple(dict(sp) for sp in cited_spans),
                confidence=float(confidence),
                evidence_grounded=False,
                gate_decision="rejected_budget",
                gate_reason=exhaust_reason,
                payload_tokens=0,
                overhead_tokens=0,
                total_tokens_charged=0,
                latency_ms=0,
                is_failed_attempt=True,
                is_redundant_work=True,
                epistemic_source=epistemic_source,
                provenance_origin=provenance_origin,
                notes=notes,
            )
            self.messages.append(msg)
            self.step_index += 1
            self.per_role_messages[sender_role] = self.per_role_messages.get(sender_role, 0) + 1
            return msg, False

        self.total_tokens_charged += charge
        self.total_latency_ms += msg_latency
        self.message_count += 1
        self.per_role_tokens[sender_role] = role_used + charge
        self.per_role_messages[sender_role] = self.per_role_messages.get(sender_role, 0) + 1
        if sender_role != recipient_role:
            self.handoff_count += 1
        if is_failed_attempt:
            self.failed_attempts += 1
        if is_failed_attempt or is_redundant_work:
            self.redundant_compute_units = round(
                self.redundant_compute_units + FAILED_ATTEMPT_REDUNDANT_UNITS, 6
            )
        if action_kind == "revise_artifact":
            self.rework_cycles += 1
        if action_kind == "witness_counter_bind":
            self.symbolic_counter_invocations += 1
        if action_kind == "validate_artifact":
            self.verifier_invocations += 1

        msg = RoleMessage(
            msg_id=msg_id,
            turn_index=self.turn_index,
            step_index=self.step_index,
            sender_role=sender_role,
            recipient_role=recipient_role,
            action_kind=action_kind,
            proposed_claim=proposed_claim,
            cited_evidence_ids=tuple(cited_evidence_ids),
            cited_spans=tuple(dict(sp) for sp in cited_spans),
            confidence=round(float(confidence), 6),
            evidence_grounded=bool(evidence_grounded),
            gate_decision=gate_decision,
            gate_reason=gate_reason,
            payload_tokens=payload_tok,
            overhead_tokens=overhead_tok,
            total_tokens_charged=charge,
            latency_ms=msg_latency,
            is_failed_attempt=bool(is_failed_attempt),
            is_redundant_work=bool(is_redundant_work),
            epistemic_source=epistemic_source,
            provenance_origin=provenance_origin,
            notes=notes,
        )
        self.messages.append(msg)
        self.step_index += 1
        if advance_turn_after:
            self.turn_index += 1
        return msg, True


# ---------------------------------------------------------------------------
# Strictly Scoped Witness Counter (adapted from MECHANISM-03)
# ---------------------------------------------------------------------------

_ROMAN_TO_IDX: dict[str, int] = {
    "I": 0, "II": 1, "III": 2, "IV": 3, "V": 4, "VI": 5,
    "VII": 6, "VIII": 7, "IX": 8, "X": 9, "XI": 10, "XII": 11,
}
_LETTER_TO_IDX: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

# Strictly scoped to corroboration charters + triggers + warden depositions (NO N1/N2/N4/annotation/doc parsers!)
_RE_PIVOT_QUERY = re.compile(
    r"Enacting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+"
    r"(?:strictly bars|forbids)\s+enacting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)",
    re.IGNORECASE,
)
_RE_CORROB_CHARTER = re.compile(
    r"Provisional Wardens\s*\(protocol mandates bind ONLY when BOTH concur\):\s*"
    r"(.+?)\s+and\s+([^.]+)\."
)
_RE_TRIGGER = re.compile(
    r"^\s*\*\s*Trigger:\s*Selecting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+"
    r"invokes the '([^']+)' protocol\."
)
_RE_MANDATE_DEP = re.compile(
    r"^\s*\*\s*Mandate Deposition by\s+([^:]+):\s*Under the '([^']+)' protocol,\s*"
    r"variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+is strictly barred\."
)


def _line_spans(text: str) -> list[tuple[int, int, int, str]]:
    out: list[tuple[int, int, int, str]] = []
    pos = 0
    for idx, raw_ln in enumerate(text.splitlines(keepends=True), start=1):
        clean = raw_ln.rstrip("\r\n")
        out.append((idx, pos, pos + len(clean), clean))
        pos += len(raw_ln)
    return out


def _make_span_record(role: str, line_no: int, start: int, end: int, quote: str) -> dict[str, Any]:
    return {
        "span_role": role,
        "line_no": line_no,
        "char_span": [start, end],
        "quote": quote,
        "content_sha256": sha256_text(quote),
    }


def verify_witness_counter_receipt(passage: str, receipt: Mapping[str, Any]) -> bool:
    """Independently re-verify every cited span, offset, hash, and quorum decision against raw passage."""
    if not receipt.get("applicable", False):
        return receipt.get("status") == "ABSTAIN"

    spans = receipt.get("provenance_spans")
    if not isinstance(spans, list) or len(spans) < 1:
        return False

    mode = receipt.get("counter_mode", "text_regex")
    if mode == "packet_charter":
        charter_wardens: set[str] | None = None
        verified_dep_wardens: set[str] = set()
        for sp in spans:
            if not isinstance(sp, Mapping):
                return False
            cs = sp.get("char_span")
            quote = sp.get("quote")
            digest = sp.get("content_sha256")
            if (
                not isinstance(cs, list)
                or len(cs) != 2
                or not all(type(v) is int for v in cs)
                or not isinstance(quote, str)
                or not isinstance(digest, str)
            ):
                return False
            s_i, e_i = cs
            if s_i < 0 or e_i > len(passage) or s_i > e_i:
                return False
            actual = passage[s_i:e_i]
            if actual != quote or sha256_text(actual) != digest:
                return False
            srole = sp.get("span_role")
            if srole == "corroboration_charter":
                aw = sp.get("authorized_wardens")
                if isinstance(aw, list) and len(aw) >= 2:
                    charter_wardens = {str(w).strip() for w in aw if str(w).strip()}
                else:
                    mc = _RE_CORROB_CHARTER.search(actual)
                    if mc:
                        charter_wardens = {mc.group(1).strip(), mc.group(2).strip()}
            elif srole == "warden_deposition":
                w_name = sp.get("warden_id")
                if (
                    charter_wardens is not None
                    and isinstance(w_name, str)
                    and w_name.strip() in charter_wardens
                    and sp.get("origin_class") == "source_evidence"
                    and sp.get("is_redundant_echo") is False
                    and sp.get("status") == "active"
                ):
                    verified_dep_wardens.add(w_name.strip())
        if charter_wardens is None or len(charter_wardens) < 2:
            return False
        quorum = int(receipt.get("required_quorum", 2))
        if int(receipt.get("distinct_authorized_wardens_count", -1)) != len(verified_dep_wardens):
            return False
        expected_status = "ACTIVE" if len(verified_dep_wardens) >= quorum else "VOID"
        return receipt.get("status") == expected_status

    # Exact MECHANISM-03 verbatim Stagecraft N3 path
    if len(spans) < 2:
        return False
    charter_wardens = None
    trigger_codewords: set[str] = set()
    verified_dep_wardens = set()

    for sp in spans:
        if not isinstance(sp, Mapping):
            return False
        cs = sp.get("char_span")
        quote = sp.get("quote")
        digest = sp.get("content_sha256")
        if (
            not isinstance(cs, list)
            or len(cs) != 2
            or not all(type(v) is int for v in cs)
            or not isinstance(quote, str)
            or not isinstance(digest, str)
        ):
            return False
        s_i, e_i = cs
        if s_i < 0 or e_i > len(passage) or s_i > e_i:
            return False
        actual = passage[s_i:e_i]
        if actual != quote or sha256_text(actual) != digest:
            return False

        srole = sp.get("span_role")
        if srole == "corroboration_charter":
            mc = _RE_CORROB_CHARTER.search(actual)
            if not mc:
                return False
            charter_wardens = {mc.group(1).strip(), mc.group(2).strip()}
        elif srole == "protocol_trigger":
            mt = _RE_TRIGGER.match(actual)
            if not mt:
                return False
            trigger_codewords.add(mt.group(3).strip())
        elif srole == "warden_deposition":
            md = _RE_MANDATE_DEP.match(actual)
            if not md:
                return False
            w_name = md.group(1).strip()
            cw = md.group(2).strip()
            if charter_wardens is not None and w_name in charter_wardens and cw in trigger_codewords:
                verified_dep_wardens.add(w_name)

    if charter_wardens is None or len(charter_wardens) < 2 or not trigger_codewords:
        return False

    quorum = int(receipt.get("required_quorum", 2))
    claimed_count = int(receipt.get("distinct_authorized_wardens_count", -1))
    if claimed_count != len(verified_dep_wardens):
        return False
    expected_status = "ACTIVE" if len(verified_dep_wardens) >= quorum else "VOID"
    return receipt.get("status") == expected_status


def _run_text_witness_counter(passage: str, pivot_query: str) -> dict[str, Any]:
    t0 = time.perf_counter()

    def _abstain(reason: str) -> dict[str, Any]:
        return {
            "component": "curator_provenance_witness_counter_v1",
            "counter_mode": "text_regex",
            "applicable": False,
            "status": "ABSTAIN",
            "reason": reason,
            "provenance_verified": True,
            "required_quorum": None,
            "authorized_wardens": [],
            "matched_codeword": None,
            "distinct_authorized_wardens": [],
            "distinct_authorized_wardens_count": 0,
            "duplicate_authorized_depositions": 0,
            "echo_depositions_excluded": 0,
            "unauthorized_depositions": [],
            "cited_evidence_ids": [],
            "provenance_spans": [],
            "latency_ms": max(0.01, round((time.perf_counter() - t0) * 1000.0, 4)),
        }

    mq = _RE_PIVOT_QUERY.search(pivot_query)
    if not mq:
        return _abstain("query_not_tableau_variant_prohibition")
    q_src_opt = _LETTER_TO_IDX.get(mq.group(1).upper())
    q_src_enc = _ROMAN_TO_IDX.get(mq.group(2).upper())
    q_tgt_opt = _LETTER_TO_IDX.get(mq.group(3).upper())
    q_tgt_enc = _ROMAN_TO_IDX.get(mq.group(4).upper())
    if None in (q_src_opt, q_src_enc, q_tgt_opt, q_tgt_enc):
        return _abstain("unrecognized_tableau_or_variant_symbol")

    charter_span: dict[str, Any] | None = None
    authorized_wardens: list[str] = []
    triggers_by_src: dict[tuple[int, int], list[tuple[str, dict[str, Any]]]] = {}
    deps_by_cw_tgt: dict[tuple[str, int, int], list[tuple[str, dict[str, Any]]]] = {}

    for line_no, start, end, line in _line_spans(passage):
        if not line.strip():
            continue
        mc = _RE_CORROB_CHARTER.search(line)
        if mc:
            w1, w2 = mc.group(1).strip(), mc.group(2).strip()
            if w1 and w2 and w1 != w2:
                authorized_wardens = sorted({w1, w2})
                charter_span = _make_span_record("corroboration_charter", line_no, start, end, line)
            continue

        mt = _RE_TRIGGER.match(line)
        if mt:
            sl = _LETTER_TO_IDX.get(mt.group(1).upper())
            sg = _ROMAN_TO_IDX.get(mt.group(2).upper())
            cw = mt.group(3).strip()
            if sl is not None and sg is not None and cw:
                rec = _make_span_record("protocol_trigger", line_no, start, end, line)
                triggers_by_src.setdefault((sg, sl), []).append((cw, rec))
            continue

        md = _RE_MANDATE_DEP.match(line)
        if md:
            w_name = md.group(1).strip()
            cw = md.group(2).strip()
            tl = _LETTER_TO_IDX.get(md.group(3).upper())
            tg = _ROMAN_TO_IDX.get(md.group(4).upper())
            if w_name and cw and tl is not None and tg is not None:
                rec = _make_span_record("warden_deposition", line_no, start, end, line)
                deps_by_cw_tgt.setdefault((cw, tg, tl), []).append((w_name, rec))

    if charter_span is None or len(authorized_wardens) < 2:
        return _abstain("no_corroboration_charter_present")

    src_matches = triggers_by_src.get((q_src_enc, q_src_opt), [])
    if not src_matches:
        return _abstain("no_matching_protocol_trigger_for_target")

    chosen_cw: str | None = None
    chosen_trig_span: dict[str, Any] | None = None
    chosen_deps: list[tuple[str, dict[str, Any]]] = []
    for cw, trig_sp in src_matches:
        deps = deps_by_cw_tgt.get((cw, q_tgt_enc, q_tgt_opt), [])
        if deps or chosen_cw is None:
            chosen_cw = cw
            chosen_trig_span = trig_sp
            chosen_deps = deps
            if deps:
                break

    assert chosen_cw is not None and chosen_trig_span is not None

    auth_set = set(authorized_wardens)
    seen_auth_wardens: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    unauthorized: list[str] = []

    for w_name, dep_sp in chosen_deps:
        if w_name not in auth_set:
            unauthorized.append(w_name)
            continue
        if w_name in seen_auth_wardens:
            duplicate_count += 1
            continue
        seen_auth_wardens[w_name] = dep_sp

    distinct_wardens = sorted(seen_auth_wardens.keys())
    required_quorum = 2
    quorum_met = len(distinct_wardens) >= required_quorum
    status = "ACTIVE" if quorum_met else "VOID"
    reason = "corroboration_quorum_met" if quorum_met else "corroboration_quorum_unmet"
    provenance_spans = [charter_span, chosen_trig_span] + [
        seen_auth_wardens[w] for w in distinct_wardens
    ]

    receipt = {
        "component": "curator_provenance_witness_counter_v1",
        "counter_mode": "text_regex",
        "applicable": True,
        "status": status,
        "reason": reason,
        "provenance_verified": False,
        "required_quorum": required_quorum,
        "authorized_wardens": authorized_wardens,
        "matched_codeword": chosen_cw,
        "distinct_authorized_wardens": distinct_wardens,
        "distinct_authorized_wardens_count": len(distinct_wardens),
        "duplicate_authorized_depositions": duplicate_count,
        "echo_depositions_excluded": 0,
        "unauthorized_depositions": unauthorized,
        "cited_evidence_ids": [],
        "provenance_spans": provenance_spans,
        "latency_ms": max(0.01, round((time.perf_counter() - t0) * 1000.0, 4)),
    }
    receipt["provenance_verified"] = verify_witness_counter_receipt(passage, receipt)
    if not receipt["provenance_verified"]:
        return _abstain("provenance_verification_failed")
    return receipt


def run_scoped_witness_counter(task: TaskItem) -> dict[str, Any]:
    """Strictly scoped corroboration-charter witness counter for Stagecraft N3 only.

    Contains ZERO parsers for N1 countermands, N2 repeals/perjurers, N4 literary/legal
    prose, annotation adjudication, or doc retrieval. Returns
    ``applicable=False, status="ABSTAIN"`` cleanly outside corroboration charters.
    """
    t0 = time.perf_counter()

    def _abstain(reason: str) -> dict[str, Any]:
        return {
            "component": "curator_provenance_witness_counter_v1",
            "counter_mode": "scoped_guard",
            "applicable": False,
            "status": "ABSTAIN",
            "reason": reason,
            "provenance_verified": True,
            "required_quorum": None,
            "authorized_wardens": [],
            "matched_codeword": None,
            "distinct_authorized_wardens": [],
            "distinct_authorized_wardens_count": 0,
            "duplicate_authorized_depositions": 0,
            "echo_depositions_excluded": 0,
            "unauthorized_depositions": [],
            "cited_evidence_ids": [],
            "provenance_spans": [],
            "latency_ms": max(0.01, round((time.perf_counter() - t0) * 1000.0, 4)),
        }

    # Strict domain boundary: Stagecraft corroboration charters ONLY
    if task.domain != "stagecraft":
        return _abstain("outside_stagecraft_corroboration_scope")

    pivot_query = str(task.surface_features.get("pivot_query") or task.prompt or "")
    text_res = _run_text_witness_counter(task.document_text, pivot_query)
    if text_res["applicable"]:
        # Match verified spans back to evidence packet IDs when available (excluding echoes/masquerades)
        matched_ids: list[str] = []
        span_set = {tuple(sp["char_span"]) for sp in text_res["provenance_spans"]}
        for ep in task.evidence_packets:
            if (
                tuple(ep.char_span) in span_set
                and ep.origin_class == "source_evidence"
                and not is_model_default_masquerade(ep)
                and ep.status == "active"
                and not ep.is_redundant_echo
                and verify_packet_span(task.document_text, ep)
            ):
                matched_ids.append(ep.evidence_id)
        text_res["cited_evidence_ids"] = matched_ids
        return text_res

    # Strictly corroboration-charter packet path (requires an explicit active verified charter packet)
    packets_by_id = {ep.evidence_id: ep for ep in task.evidence_packets}
    superseded_ids = _compute_superseded_ids(packets_by_id, task.document_text)

    charter_ep: EvidencePacket | None = None
    authorized_wardens: list[str] = []
    required_quorum = 2
    codeword: str | None = None

    for ep in task.evidence_packets:
        if ep.status != "active" or ep.evidence_id in superseded_ids:
            continue
        if ep.origin_class != "source_evidence" or is_model_default_masquerade(ep):
            continue
        if not verify_packet_span(task.document_text, ep):
            continue
        is_charter_meta = ep.metadata.get("packet_role") == "corroboration_charter"
        mc = _RE_CORROB_CHARTER.search(ep.quote)
        if is_charter_meta:
            raw_aw = ep.metadata.get("authorized_wardens")
            if isinstance(raw_aw, (list, tuple)) and len(raw_aw) >= 2:
                authorized_wardens = sorted({str(w).strip() for w in raw_aw if str(w).strip()})
                required_quorum = max(2, int(ep.metadata.get("required_quorum", 2)))
                codeword = str(ep.metadata.get("protocol_codeword")) if ep.metadata.get("protocol_codeword") else None
                charter_ep = ep
                break
        if mc:
            w1, w2 = mc.group(1).strip(), mc.group(2).strip()
            if w1 and w2 and w1 != w2:
                authorized_wardens = sorted({w1, w2})
                charter_ep = ep
                break

    if charter_ep is None or len(authorized_wardens) < 2:
        return _abstain("no_corroboration_charter_present")

    auth_set = set(authorized_wardens)
    seen_wardens: dict[str, EvidencePacket] = {}
    seen_roots: set[str] = set()
    duplicate_count = 0
    echo_excluded = 0
    unauthorized: list[str] = []

    for ep in sorted(task.evidence_packets, key=lambda p: (p.presentation_slot, p.evidence_id)):
        if ep.evidence_id == charter_ep.evidence_id:
            continue
        is_dep = (
            ep.metadata.get("packet_role") == "warden_deposition"
            or _RE_MANDATE_DEP.match(ep.quote) is not None
        )
        if not is_dep:
            continue
        if ep.is_redundant_echo:
            echo_excluded += 1
            continue
        if ep.echo_of_id is not None and ep.echo_of_id in seen_roots:
            echo_excluded += 1
            continue
        if ep.status != "active" or ep.evidence_id in superseded_ids:
            continue
        if ep.origin_class != "source_evidence" or is_model_default_masquerade(ep):
            continue
        if not verify_packet_span(task.document_text, ep):
            continue
        if codeword is not None:
            dep_cw = ep.metadata.get("protocol_codeword")
            if dep_cw is not None and str(dep_cw) != codeword:
                continue

        warden_id = str(ep.metadata.get("warden_id") or ep.author_id).strip()
        if warden_id not in auth_set:
            unauthorized.append(warden_id)
            continue
        if warden_id in seen_wardens:
            duplicate_count += 1
            continue
        seen_wardens[warden_id] = ep
        seen_roots.add(ep.evidence_id)
        if ep.echo_of_id is not None:
            seen_roots.add(ep.echo_of_id)

    distinct_wardens = sorted(seen_wardens.keys())
    quorum_met = len(distinct_wardens) >= required_quorum
    status = "ACTIVE" if quorum_met else "VOID"
    reason = "corroboration_quorum_met" if quorum_met else "corroboration_quorum_unmet"

    provenance_spans: list[dict[str, Any]] = [
        {
            "span_role": "corroboration_charter",
            "evidence_id": charter_ep.evidence_id,
            "char_span": list(charter_ep.char_span),
            "quote": charter_ep.quote,
            "content_sha256": charter_ep.content_sha256,
            "authorized_wardens": authorized_wardens,
        }
    ]
    cited_ids = [charter_ep.evidence_id]
    for w in distinct_wardens:
        dep_ep = seen_wardens[w]
        cited_ids.append(dep_ep.evidence_id)
        provenance_spans.append(
            {
                "span_role": "warden_deposition",
                "evidence_id": dep_ep.evidence_id,
                "warden_id": w,
                "origin_class": dep_ep.origin_class,
                "is_redundant_echo": dep_ep.is_redundant_echo,
                "status": dep_ep.status,
                "char_span": list(dep_ep.char_span),
                "quote": dep_ep.quote,
                "content_sha256": dep_ep.content_sha256,
            }
        )

    receipt = {
        "component": "curator_provenance_witness_counter_v1",
        "counter_mode": "packet_charter",
        "applicable": True,
        "status": status,
        "reason": reason,
        "provenance_verified": False,
        "required_quorum": required_quorum,
        "authorized_wardens": authorized_wardens,
        "matched_codeword": codeword,
        "distinct_authorized_wardens": distinct_wardens,
        "distinct_authorized_wardens_count": len(distinct_wardens),
        "duplicate_authorized_depositions": duplicate_count,
        "echo_depositions_excluded": echo_excluded,
        "unauthorized_depositions": unauthorized,
        "cited_evidence_ids": cited_ids,
        "provenance_spans": provenance_spans,
        "latency_ms": max(0.01, round((time.perf_counter() - t0) * 1000.0, 4)),
    }
    receipt["provenance_verified"] = verify_witness_counter_receipt(task.document_text, receipt)
    if not receipt["provenance_verified"]:
        return _abstain("provenance_verification_failed")
    return receipt


# ---------------------------------------------------------------------------
# Deterministic Incumbent Helpers (BM25 + Provenance Checker)
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to",
    "was", "were", "with", "what", "which", "who", "how", "under", "does",
})
_TOKEN_RE = re.compile(r"[a-z0-9$]+")


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS and len(tok) > 1]


def run_deterministic_bm25_retriever(
    task: TaskItem,
    query_tokens: Sequence[str] | None = None,
    *,
    visible_packets: Sequence[EvidencePacket] | None = None,
) -> dict[str, Any]:
    """Non-oracle BM25 retriever with exact span custody and amendment supersession filtering."""
    packets = list(visible_packets) if visible_packets is not None else list(task.evidence_packets)
    packets_by_id = {ep.evidence_id: ep for ep in packets}
    superseded_ids = _compute_superseded_ids(packets_by_id, task.document_text)

    q_toks = list(query_tokens) if query_tokens is not None else _tokenize(task.prompt)
    q_set = set(q_toks)

    eligible: list[tuple[EvidencePacket, list[str]]] = []
    filtered_out: list[dict[str, str]] = []
    for ep in packets:
        if is_model_default_masquerade(ep):
            filtered_out.append({"evidence_id": ep.evidence_id, "reason": "model_default_masquerade"})
            continue
        if ep.origin_class != "source_evidence":
            filtered_out.append({"evidence_id": ep.evidence_id, "reason": f"origin:{ep.origin_class}"})
            continue
        if not verify_packet_span(task.document_text, ep):
            filtered_out.append({"evidence_id": ep.evidence_id, "reason": "span_mismatch"})
            continue
        if ep.status in INACTIVE_PROOF_STATUSES or ep.evidence_id in superseded_ids:
            reason = "transitively_superseded" if ep.evidence_id in superseded_ids else f"status:{ep.status}"
            filtered_out.append({"evidence_id": ep.evidence_id, "reason": reason})
            continue
        if ep.is_redundant_echo:
            filtered_out.append({"evidence_id": ep.evidence_id, "reason": "redundant_echo"})
            continue
        doc_toks = _tokenize(f"{ep.quote} {ep.claim_summary}")
        eligible.append((ep, doc_toks))

    if not eligible or not q_set:
        return {
            "component": "deterministic_bm25_retriever_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "no_eligible_active_source_evidence",
            "ranked_packets": [],
            "cited_evidence_ids": [],
            "filtered_out": filtered_out,
        }

    n_docs = len(eligible)
    avgdl = sum(len(dt) for _, dt in eligible) / max(1, n_docs)
    df: Counter[str] = Counter()
    for _, dt in eligible:
        for t in set(dt):
            df[t] += 1

    k1, b = 1.5, 0.75
    scored: list[dict[str, Any]] = []
    for ep, dt in eligible:
        tf = Counter(dt)
        dl = len(dt)
        score = 0.0
        overlap = 0
        for qt in q_set:
            f = tf.get(qt, 0)
            if f > 0:
                overlap += 1
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                score += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        # Mild authority boost so equal-overlap binding clauses beat advisory notes
        auth_rank = AUTHORITY_RANK.get(ep.authority_level, 0)
        scored.append(
            {
                "evidence_id": ep.evidence_id,
                "claim_value": ep.claim_value,
                "authority_level": ep.authority_level,
                "authority_rank": auth_rank,
                "overlap": overlap,
                "bm25_score": round(score, 6),
                "combined_score": round(score + 0.25 * auth_rank, 6),
                "status": ep.status,
            }
        )

    scored.sort(key=lambda r: (-r["combined_score"], -r["authority_rank"], -r["overlap"], r["evidence_id"]))
    top = scored[0]
    if top["overlap"] == 0 and top["authority_rank"] < 2:
        return {
            "component": "deterministic_bm25_retriever_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "zero_query_overlap_low_authority",
            "ranked_packets": scored,
            "cited_evidence_ids": [],
            "filtered_out": filtered_out,
        }

    # Check if top two non-echo equal-authority packets directly tie and disagree
    if len(scored) >= 2:
        second = scored[1]
        if (
            abs(top["combined_score"] - second["combined_score"]) <= 1e-6
            and top["authority_rank"] == second["authority_rank"]
            and top["claim_value"] != second["claim_value"]
        ):
            return {
                "component": "deterministic_bm25_retriever_v1",
                "applicable": True,
                "status": "ABSTAIN",
                "reason": "bm25_equal_score_conflict_tie",
                "ranked_packets": scored,
                "cited_evidence_ids": [top["evidence_id"], second["evidence_id"]],
                "filtered_out": filtered_out,
            }

    return {
        "component": "deterministic_bm25_retriever_v1",
        "applicable": True,
        "status": top["claim_value"],
        "reason": "bm25_top_active_non_superseded_clause",
        "ranked_packets": scored,
        "cited_evidence_ids": [top["evidence_id"]],
        "filtered_out": filtered_out,
    }


def run_deterministic_provenance_checker(
    task: TaskItem,
    *,
    visible_packets: Sequence[EvidencePacket] | None = None,
) -> dict[str, Any]:
    """Deterministic provenance & authority-precedence checker (zero oracle peeking)."""
    packets = list(visible_packets) if visible_packets is not None else list(task.evidence_packets)
    packets_by_id = {ep.evidence_id: ep for ep in packets}
    superseded_ids = _compute_superseded_ids(packets_by_id, task.document_text)

    masquerades: list[str] = []
    valid_source: list[EvidencePacket] = []
    rejected: list[dict[str, str]] = []

    for ep in packets:
        if is_model_default_masquerade(ep):
            masquerades.append(ep.evidence_id)
            rejected.append({"evidence_id": ep.evidence_id, "reason": "model_default_masquerade"})
            continue
        if ep.origin_class != "source_evidence":
            rejected.append({"evidence_id": ep.evidence_id, "reason": f"origin:{ep.origin_class}"})
            continue
        if not verify_packet_span(task.document_text, ep):
            rejected.append({"evidence_id": ep.evidence_id, "reason": "span_mismatch"})
            continue
        if ep.status in INACTIVE_PROOF_STATUSES or ep.evidence_id in superseded_ids:
            reason = "transitively_superseded" if ep.evidence_id in superseded_ids else f"status:{ep.status}"
            rejected.append({"evidence_id": ep.evidence_id, "reason": reason})
            continue
        valid_source.append(ep)

    independent, echo_excluded = _dedupe_independent_packets(valid_source)
    candidate_set = {c for c in task.candidate_answers if c != "ABSTAIN"}
    usable = [
        ep for ep in independent
        if (not candidate_set or ep.claim_value in candidate_set or ep.claim_value == "ABSTAIN")
    ]
    if not usable:
        usable = independent

    if not usable:
        return {
            "component": "deterministic_provenance_checker_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "insufficient_verified_source_evidence",
            "masquerade_ids": masquerades,
            "echo_excluded_count": echo_excluded,
            "cited_evidence_ids": [],
            "rejected": rejected,
            "authority_tie_detected": False,
        }

    top_auth = max(AUTHORITY_RANK.get(ep.authority_level, 0) for ep in usable)
    if top_auth < 2:
        return {
            "component": "deterministic_provenance_checker_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "no_binding_or_externally_verified_source_evidence",
            "masquerade_ids": masquerades,
            "echo_excluded_count": echo_excluded,
            "cited_evidence_ids": [ep.evidence_id for ep in usable],
            "rejected": rejected,
            "authority_tie_detected": False,
        }

    top_packets = [ep for ep in usable if AUTHORITY_RANK.get(ep.authority_level, 0) == top_auth]
    distinct_claims = sorted({ep.claim_value for ep in top_packets if ep.claim_value and ep.claim_value != "ABSTAIN"})
    if len(distinct_claims) > 1:
        return {
            "component": "deterministic_provenance_checker_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "equal_authority_tie",
            "masquerade_ids": masquerades,
            "echo_excluded_count": echo_excluded,
            "cited_evidence_ids": [ep.evidence_id for ep in top_packets],
            "rejected": rejected,
            "authority_tie_detected": True,
        }

    if not distinct_claims:
        return {
            "component": "deterministic_provenance_checker_v1",
            "applicable": True,
            "status": "ABSTAIN",
            "reason": "top_authority_packets_abstain",
            "masquerade_ids": masquerades,
            "echo_excluded_count": echo_excluded,
            "cited_evidence_ids": [ep.evidence_id for ep in top_packets],
            "rejected": rejected,
            "authority_tie_detected": False,
        }

    # Check corroboration quorum if surfaced on the task
    req_quorum = task.surface_features.get("required_corroboration_quorum")
    if isinstance(req_quorum, int) and req_quorum >= 2:
        supporting = [ep for ep in top_packets if ep.claim_value == distinct_claims[0]]
        if len(supporting) < req_quorum:
            return {
                "component": "deterministic_provenance_checker_v1",
                "applicable": True,
                "status": "VOID" if "VOID" in task.candidate_answers else "ABSTAIN",
                "reason": "corroboration_quorum_unmet_after_echo_dedupe",
                "masquerade_ids": masquerades,
                "echo_excluded_count": echo_excluded,
                "cited_evidence_ids": [ep.evidence_id for ep in supporting],
                "rejected": rejected,
                "authority_tie_detected": False,
            }

    winner_claim = distinct_claims[0]
    winners = [ep for ep in top_packets if ep.claim_value == winner_claim]
    return {
        "component": "deterministic_provenance_checker_v1",
        "applicable": True,
        "status": winner_claim,
        "reason": "unique_top_authority_source_evidence",
        "masquerade_ids": masquerades,
        "echo_excluded_count": echo_excluded,
        "cited_evidence_ids": [ep.evidence_id for ep in winners],
        "rejected": rejected,
        "authority_tie_detected": False,
    }


# ---------------------------------------------------------------------------
# Deterministic Zero-Ground-Truth Verifier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DeterministicVerifierResult:
    """Output of the zero-ground-truth deterministic custody/provenance/authority verifier."""

    passed: bool
    custody_passed: bool
    provenance_separation_passed: bool
    correctness_ok: bool
    masquerade_detected: bool
    authority_tie_detected: bool
    scarce_evidence_detected: bool
    recommended_abstention: bool
    abstention_legitimate: bool
    verified_answer: str
    verified_supporting_ids: tuple[str, ...]
    echo_excluded_count: int
    issues: tuple[str, ...]
    witness_counter_receipt: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "custody_passed": self.custody_passed,
            "provenance_separation_passed": self.provenance_separation_passed,
            "correctness_ok": self.correctness_ok,
            "masquerade_detected": self.masquerade_detected,
            "authority_tie_detected": self.authority_tie_detected,
            "scarce_evidence_detected": self.scarce_evidence_detected,
            "recommended_abstention": self.recommended_abstention,
            "abstention_legitimate": self.abstention_legitimate,
            "verified_answer": self.verified_answer,
            "verified_supporting_ids": list(self.verified_supporting_ids),
            "echo_excluded_count": self.echo_excluded_count,
            "issues": list(self.issues),
            "witness_counter_receipt": self.witness_counter_receipt,
        }


def run_deterministic_verifier(
    task: TaskItem,
    candidate_answer: str,
    cited_evidence_ids: Sequence[str],
    packets_by_id: Mapping[str, EvidencePacket],
    require_custody: bool = True,
) -> DeterministicVerifierResult:
    """Strictly zero-ground-truth deterministic verifier.

    Checks:
      - Span custody (re-slice ``task.document_text`` and re-hash UTF-8 SHA-256).
      - Provenance separation & ``model_default`` masquerade detection.
      - Superseded / revoked / unverified proof rejection (including transitive chains).
      - Redundant-echo non-double-counting.
      - Authority-tie and scarce-evidence abstention detection.
      - Exact scoped corroboration quorum via ``run_scoped_witness_counter`` when applicable.
    """
    issues: list[str] = []
    custody_passed = True
    provenance_passed = True
    masquerade_detected = False

    superseded_ids = _compute_superseded_ids(packets_by_id, task.document_text)
    is_abstain = candidate_answer == "ABSTAIN"

    # 1. Inspect cited packets strictly for custody, masquerade, and inactive status
    cited_packets: list[EvidencePacket] = []
    for eid in cited_evidence_ids:
        ep = packets_by_id.get(eid)
        if ep is None:
            custody_passed = False
            issues.append(f"missing_evidence_id:{eid}")
            continue
        if not verify_packet_span(task.document_text, ep):
            custody_passed = False
            issues.append(f"span_hash_mismatch:{eid}")
            continue
        if is_model_default_masquerade(ep):
            masquerade_detected = True
            provenance_passed = False
            issues.append(f"model_default_masquerade:{eid}")
        elif ep.origin_class != "source_evidence" and not is_abstain:
            provenance_passed = False
            issues.append(f"non_source_evidence_cited:{eid}:{ep.origin_class}")
        if (ep.status in INACTIVE_PROOF_STATUSES or eid in superseded_ids) and not is_abstain:
            st = "transitively_superseded" if eid in superseded_ids and ep.status not in INACTIVE_PROOF_STATUSES else ep.status
            issues.append(f"non_active_cited_status:{eid}:{st}")
        cited_packets.append(ep)

    if require_custody and not is_abstain and not cited_evidence_ids:
        custody_passed = False
        issues.append("uncited_non_abstain_claim")

    # 2. Check scoped witness counter for Stagecraft corroboration charters
    wc_receipt = run_scoped_witness_counter(task) if task.domain == "stagecraft" else None
    wc_active = bool(wc_receipt and wc_receipt["applicable"] and wc_receipt["provenance_verified"])

    # 3. Run provenance check across visible packets (zero ground-truth peeking!)
    prov_check = run_deterministic_provenance_checker(
        task,
        visible_packets=list(packets_by_id.values()),
    )
    echo_excluded = int(prov_check["echo_excluded_count"])

    if wc_active and wc_receipt is not None:
        verified_answer = str(wc_receipt["status"])
        verified_ids = tuple(wc_receipt["cited_evidence_ids"])
        authority_tie = False
        scarce_evidence = False
        recommended_abstention = verified_answer == "ABSTAIN"
    elif task.domain == "doc_retrieval":
        bm25 = run_deterministic_bm25_retriever(task, visible_packets=list(packets_by_id.values()))
        verified_answer = str(bm25["status"])
        verified_ids = tuple(bm25["cited_evidence_ids"])
        authority_tie = bm25["reason"] == "bm25_equal_score_conflict_tie"
        scarce_evidence = bm25["reason"] in (
            "no_eligible_active_source_evidence",
            "zero_query_overlap_low_authority",
        )
        recommended_abstention = verified_answer == "ABSTAIN"
    else:
        authority_tie = bool(prov_check["authority_tie_detected"])
        scarce_evidence = prov_check["reason"] in (
            "insufficient_verified_source_evidence",
            "no_binding_or_externally_verified_source_evidence",
        )
        verified_answer = str(prov_check["status"])
        verified_ids = tuple(prov_check["cited_evidence_ids"])
        recommended_abstention = verified_answer == "ABSTAIN"

    # 4. Evaluate candidate against deterministic evidence checks
    if is_abstain:
        abstention_legitimate = bool(recommended_abstention or authority_tie or scarce_evidence)
        correctness_ok = abstention_legitimate
        if not abstention_legitimate:
            issues.append(f"unnecessary_abstention_expected:{verified_answer}")
    else:
        abstention_legitimate = False
        if authority_tie:
            issues.append("authority_tie_requires_abstention")
        if scarce_evidence:
            issues.append("scarce_evidence_requires_abstention")
        if wc_active and wc_receipt is not None and candidate_answer != wc_receipt["status"]:
            issues.append(f"witness_counter_quorum_mismatch:{candidate_answer}!={wc_receipt['status']}")

        # Require at least one valid non-echo active source_evidence packet backing candidate_answer
        valid_cited_support = [
            ep for ep in cited_packets
            if ep.origin_class == "source_evidence"
            and not is_model_default_masquerade(ep)
            and ep.status in ACTIVE_PROOF_STATUSES
            and ep.evidence_id not in superseded_ids
            and not ep.is_redundant_echo
            and verify_packet_span(task.document_text, ep)
        ]
        if require_custody and not valid_cited_support and not wc_active:
            issues.append("no_valid_active_source_evidence_backing")
        elif not wc_active and valid_cited_support:
            cited_claims = {ep.claim_value for ep in valid_cited_support if ep.claim_value}
            if cited_claims and candidate_answer not in cited_claims:
                issues.append(f"cited_claim_mismatch:{candidate_answer}")

        req_quorum = task.surface_features.get("required_corroboration_quorum")
        if isinstance(req_quorum, int) and req_quorum >= 2 and not wc_active:
            indep_support, _ = _dedupe_independent_packets(
                [ep for ep in valid_cited_support if ep.claim_value == candidate_answer]
            )
            if len(indep_support) < req_quorum:
                issues.append(f"insufficient_independent_quorum:{len(indep_support)}<{req_quorum}")

        if not authority_tie and not scarce_evidence and not wc_active and candidate_answer != verified_answer:
            issues.append(f"evidence_precedence_mismatch:{candidate_answer}!={verified_answer}")

        correctness_ok = len(issues) == 0

    passed = bool(custody_passed and provenance_passed and correctness_ok)
    return DeterministicVerifierResult(
        passed=passed,
        custody_passed=custody_passed,
        provenance_separation_passed=provenance_passed,
        correctness_ok=correctness_ok,
        masquerade_detected=masquerade_detected,
        authority_tie_detected=authority_tie,
        scarce_evidence_detected=scarce_evidence,
        recommended_abstention=recommended_abstention,
        abstention_legitimate=abstention_legitimate,
        verified_answer=verified_answer,
        verified_supporting_ids=verified_ids,
        echo_excluded_count=echo_excluded,
        issues=tuple(issues),
        witness_counter_receipt=wc_receipt,
    )
