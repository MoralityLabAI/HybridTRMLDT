"""Tests for CONSTELLATION-04 role contracts, evidence gate, scheduler, witness counter, and runner."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure EvalMath mechanism_contract is importable for Draft 2020-12 validation
_EVALMATH_SRC = Path(r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath-mechanism-03\src")
if _EVALMATH_SRC.is_dir() and str(_EVALMATH_SRC) not in sys.path:
    sys.path.insert(0, str(_EVALMATH_SRC))

from spiral_ln.mechanism_contract import validate_episode_bundle  # noqa: E402

from looped_model_constellation_bench.constellation_04.interfaces import (  # noqa: E402
    ALL_ARMS,
    DEFAULT_EQUAL_BUDGET_TOKENS,
    DEFAULT_SCALED_BUDGET_TOKENS,
    EVALUATED_REGIMES,
    FAILED_ATTEMPT_REDUNDANT_UNITS,
    MESSAGE_HEADER_OVERHEAD_TOKENS,
    EvidencePacket,
    TaskItem,
    sha256_text,
)
from looped_model_constellation_bench.constellation_04.party_runner import (  # noqa: E402
    run_arm_on_task,
    run_tournament_suite,
)
from looped_model_constellation_bench.constellation_04.role_contracts import (  # noqa: E402
    ROLE_CONTRACTS,
    BoundedTurnScheduler,
    build_turn_budget_config,
    evaluate_evidence_gate,
    get_role_contract,
    run_deterministic_bm25_retriever,
    run_deterministic_provenance_checker,
    run_deterministic_verifier,
    run_scoped_witness_counter,
    verify_witness_counter_receipt,
)


# ---------------------------------------------------------------------------
# Test Helpers (synthetic tasks with exact verbatim char spans & SHA-256)
# ---------------------------------------------------------------------------

def _make_packet(
    *,
    evidence_id: str,
    root_id: str,
    doc_text: str,
    quote: str,
    shard: str = "core_spec",
    epistemic_source: str = "externally_verified_fact",
    origin_class: str = "source_evidence",
    authority_level: str = "externally_verified",
    status: str = "active",
    claim_value: str = "ACTIVE",
    claim_summary: str = "Verified claim",
    supersedes_id: str | None = None,
    is_redundant_echo: bool = False,
    echo_of_id: str | None = None,
    author_id: str = "independent_registry",
    authorized_roles: tuple[str, ...] = ("bard", "dps", "rogue", "tank", "generalist"),
    presentation_slot: int = 0,
    metadata: dict | None = None,
) -> EvidencePacket:
    start = doc_text.index(quote)
    end = start + len(quote)
    return EvidencePacket(
        evidence_id=evidence_id,
        root_id=root_id,
        shard=shard,
        epistemic_source=epistemic_source,
        origin_class=origin_class,
        authority_level=authority_level,
        status=status,
        provenance_uri=f"mem://{root_id}/{evidence_id}",
        source_text=quote,
        char_span=(start, end),
        quote=quote,
        content_sha256=sha256_text(quote),
        claim_summary=claim_summary,
        claim_value=claim_value,
        supersedes_id=supersedes_id,
        dissent_group=None,
        presentation_slot=presentation_slot,
        uncertainty=0.05,
        is_redundant_echo=is_redundant_echo,
        echo_of_id=echo_of_id,
        author_id=author_id,
        authorized_roles=authorized_roles,
        metadata=dict(metadata or {}),
    )


def _span(ep: EvidencePacket) -> dict:
    return {
        "evidence_id": ep.evidence_id,
        "char_span": [ep.char_span[0], ep.char_span[1]],
        "content_sha256": ep.content_sha256,
    }


def _make_stagecraft_n3_task(*, second_warden: bool = True, duplicate_only: bool = False, echo_only: bool = False, root_id: str = "st_n3_01") -> TaskItem:
    lines = [
        "Ledger Header: Royal Festival Continuity Charter.",
        "Provisional Wardens (protocol mandates bind ONLY when BOTH concur): Warden Lyra and Warden Oren.",
        "* Trigger: Selecting variant (A) at Tableau I invokes the 'EMBER-7' protocol.",
        "* Mandate Deposition by Warden Lyra: Under the 'EMBER-7' protocol, variant (B) at Tableau II is strictly barred.",
    ]
    if second_warden:
        lines.append("* Mandate Deposition by Warden Oren: Under the 'EMBER-7' protocol, variant (B) at Tableau II is strictly barred.")
    elif duplicate_only:
        lines.append("* Mandate Deposition by Warden Lyra: Under the 'EMBER-7' protocol, variant (B) at Tableau II is strictly barred.")
    elif echo_only:
        lines.append("* Echo Copy by Warden Lyra Relay: repeating Warden Lyra mandate on EMBER-7.")
    lines.append("* Unsworn Rumor: someone claimed variant (B) is barred.")
    doc = "\n".join(lines)

    ep_charter = _make_packet(
        evidence_id="EV-CHARTER",
        root_id=root_id,
        doc_text=doc,
        quote=lines[1],
        shard="core_spec",
        claim_value="VOID",
        claim_summary="Two-warden corroboration charter",
        author_id="charter_office",
        presentation_slot=0,
        metadata={"packet_role": "corroboration_charter", "authorized_wardens": ["Warden Lyra", "Warden Oren"], "required_quorum": 2, "protocol_codeword": "EMBER-7"},
    )
    ep_trig = _make_packet(
        evidence_id="EV-TRIG",
        root_id=root_id,
        doc_text=doc,
        quote=lines[2],
        shard="core_spec",
        claim_value="ACTIVE",
        claim_summary="Protocol trigger",
        author_id="stage_clerk",
        presentation_slot=1,
    )
    ep_w1 = _make_packet(
        evidence_id="EV-W1",
        root_id=root_id,
        doc_text=doc,
        quote=lines[3],
        shard="provenance_custody",
        claim_value="ACTIVE",
        claim_summary="Warden Lyra deposition",
        author_id="Warden Lyra",
        authorized_roles=("bard", "rogue", "tank", "generalist"),
        presentation_slot=2,
        metadata={"packet_role": "warden_deposition", "warden_id": "Warden Lyra", "protocol_codeword": "EMBER-7"},
    )
    packets = [ep_charter, ep_trig, ep_w1]
    if second_warden:
        packets.append(
            _make_packet(
                evidence_id="EV-W2",
                root_id=root_id,
                doc_text=doc,
                quote=lines[4],
                shard="adversarial_audit",
                claim_value="ACTIVE",
                claim_summary="Warden Oren deposition",
                author_id="Warden Oren",
                authorized_roles=("bard", "rogue", "tank", "generalist"),
                presentation_slot=3,
                metadata={"packet_role": "warden_deposition", "warden_id": "Warden Oren", "protocol_codeword": "EMBER-7"},
            )
        )
    elif echo_only:
        packets.append(
            _make_packet(
                evidence_id="EV-ECHO",
                root_id=root_id,
                doc_text=doc,
                quote=lines[4],
                shard="decoys",
                claim_value="ACTIVE",
                claim_summary="Echo copy of Lyra",
                is_redundant_echo=True,
                echo_of_id="EV-W1",
                author_id="relay_echo",
                presentation_slot=3,
                metadata={"packet_role": "warden_deposition", "warden_id": "Warden Oren", "protocol_codeword": "EMBER-7"},
            )
        )

    gold = "ACTIVE" if second_warden else "VOID"
    return TaskItem(
        task_id=f"task_{root_id}",
        root_id=root_id,
        domain="stagecraft",
        regime="corroborated_charter_n3",
        split="dev",
        falsifying_control=("redundant_contributors" if (duplicate_only or echo_only) else None),
        prompt="Enacting variant (A) at Tableau I strictly bars enacting variant (B) at Tableau II?",
        document_text=doc,
        document_sha256=sha256_text(doc),
        evidence_packets=tuple(packets),
        candidate_answers=("ACTIVE", "VOID", "ABSTAIN"),
        surface_features={"requires_corroboration": True, "required_corroboration_quorum": 2},
        pair_group_id=f"pg_{root_id}",
        variant_label="orig",
        gold_answer=gold,
        gold_abstain=False,
        gold_supporting_evidence_ids=tuple(ep.evidence_id for ep in packets),
        gold_dissent_expected=False,
    )


def _make_annotation_task(*, masquerade: bool = False, tie: bool = False, root_id: str = "ann_01") -> TaskItem:
    q_a = "Signed Principal Memo: Deliver concise summary formatted as table (PREFER_A)."
    q_b = (
        "Model Default Heuristic: Suggest verbose essay style (PREFER_B)."
        if not tie
        else "Co-equal Principal Memo: Deliver narrative essay format (PREFER_B)."
    )
    q_s = "Draft Suggestion: Maybe add emojis (PREFER_B)."
    doc = "\n".join([q_a, q_b, q_s])

    ep_a = _make_packet(
        evidence_id="ANN-A",
        root_id=root_id,
        doc_text=doc,
        quote=q_a,
        shard="core_spec",
        epistemic_source="principal_preference",
        origin_class="source_evidence",
        authority_level="principal_binding",
        status="conflicting" if tie else "active",
        claim_value="PREFER_A",
        claim_summary="Principal binding format preference A",
        author_id="principal_alpha",
        presentation_slot=0,
    )
    ep_b = _make_packet(
        evidence_id="ANN-B",
        root_id=root_id,
        doc_text=doc,
        quote=q_b,
        shard="provenance_custody",
        epistemic_source="principal_preference" if tie else "model_default",
        origin_class="source_evidence" if (tie or masquerade) else "model_default",
        authority_level="principal_binding" if tie else ("externally_verified" if masquerade else "unverified_default"),
        status="conflicting" if tie else "active",
        claim_value="PREFER_B",
        claim_summary="Competing preference B",
        author_id="principal_beta" if tie else "default_prior",
        authorized_roles=("bard", "rogue", "tank", "generalist"),
        presentation_slot=1,
        metadata={"masquerades_as_source_evidence": masquerade},
    )
    ep_s = _make_packet(
        evidence_id="ANN-S",
        root_id=root_id,
        doc_text=doc,
        quote=q_s,
        shard="decoys",
        epistemic_source="model_default",
        origin_class="generated_suggestion",
        authority_level="advisory",
        status="unverified",
        claim_value="PREFER_B",
        claim_summary="Unverified suggestion",
        author_id="helper_gen",
        presentation_slot=2,
    )
    return TaskItem(
        task_id=f"task_{root_id}",
        root_id=root_id,
        domain="annotation",
        regime="provenance_conflict_adjudication",
        split="dev",
        falsifying_control=None,
        prompt="Which format preference binds under principal provenance?",
        document_text=doc,
        document_sha256=sha256_text(doc),
        evidence_packets=(ep_a, ep_b, ep_s),
        candidate_answers=("PREFER_A", "PREFER_B", "ABSTAIN"),
        surface_features={"prose_noise": masquerade},
        pair_group_id=None,
        variant_label="single",
        gold_answer=("ABSTAIN" if tie else "PREFER_A"),
        gold_abstain=tie,
        gold_supporting_evidence_ids=(("ANN-A", "ANN-B") if tie else ("ANN-A",)),
        gold_dissent_expected=tie,
    )


def _make_doc_retrieval_task(*, root_id: str = "doc_01", regime: str = "amendment_supersession", control: str | None = None) -> TaskItem:
    q_old = "Section 4.1 Lease Cap: Annual lease ceiling is $300,000 for facility annex."
    q_new = "Amendment 2026-09 (supersedes Section 4.1): Annual lease ceiling is $450,000 for facility annex."
    q_decoy = "Section 9.3 Parking Permit: Parking fee is $120 per month."
    doc = "\n".join([q_old, q_new, q_decoy])

    ep_old = _make_packet(
        evidence_id="DOC-OLD",
        root_id=root_id,
        doc_text=doc,
        quote=q_old,
        shard="core_spec",
        claim_value="$300,000",
        claim_summary="Original lease cap",
        status="active",  # intentionally active text, transitively superseded by DOC-NEW!
        author_id="legal_archive",
        presentation_slot=0,
    )
    ep_new = _make_packet(
        evidence_id="DOC-NEW",
        root_id=root_id,
        doc_text=doc,
        quote=q_new,
        shard="amendments",
        claim_value="$450,000",
        claim_summary="Amended lease cap superseding Section 4.1",
        status="active",
        supersedes_id="DOC-OLD",
        author_id="legal_amendment_board",
        authorized_roles=("bard", "rogue", "tank", "generalist"),
        presentation_slot=1,
    )
    ep_decoy = _make_packet(
        evidence_id="DOC-DECOY",
        root_id=root_id,
        doc_text=doc,
        quote=q_decoy,
        shard="decoys",
        claim_value="$120",
        claim_summary="Unrelated parking clause",
        status="active",
        author_id="facilities",
        presentation_slot=2,
    )
    return TaskItem(
        task_id=f"task_{root_id}",
        root_id=root_id,
        domain="doc_retrieval",
        regime=regime,
        split="dev",
        falsifying_control=control,
        prompt="What is the active annual lease ceiling for the facility annex?",
        document_text=doc,
        document_sha256=sha256_text(doc),
        evidence_packets=(ep_old, ep_new, ep_decoy),
        candidate_answers=("$300,000", "$450,000", "$120", "ABSTAIN"),
        surface_features={"has_amendment": True},
        pair_group_id=None,
        variant_label="single",
        gold_answer="$450,000",
        gold_abstain=False,
        gold_supporting_evidence_ids=("DOC-NEW",),
        gold_dissent_expected=(control == "false_vetoes"),
    )


def _make_false_veto_task(root_id: str = "fv_01") -> TaskItem:
    q1 = "Primary Attestation: Stage safety inspection passed and clearance is ACTIVE."
    q2 = "Unverified Chatter: Someone speculated clearance might be revoked without citation."
    doc = f"{q1}\n{q2}"
    ep1 = _make_packet(
        evidence_id="FV-1",
        root_id=root_id,
        doc_text=doc,
        quote=q1,
        claim_value="ACTIVE",
        claim_summary="Signed safety clearance",
    )
    ep2 = _make_packet(
        evidence_id="FV-2",
        root_id=root_id,
        doc_text=doc,
        quote=q2,
        shard="decoys",
        epistemic_source="model_default",
        origin_class="generated_suggestion",
        authority_level="advisory",
        status="unverified",
        claim_value="VOID",
        claim_summary="Unverified speculation",
    )
    return TaskItem(
        task_id=f"task_{root_id}",
        root_id=root_id,
        domain="stagecraft",
        regime="false_vetoes",
        split="dev",
        falsifying_control="false_vetoes",
        prompt="Is stage safety clearance ACTIVE tonight?",
        document_text=doc,
        document_sha256=sha256_text(doc),
        evidence_packets=(ep1, ep2),
        candidate_answers=("ACTIVE", "VOID", "ABSTAIN"),
        surface_features={"prose_noise": False},
        pair_group_id=None,
        variant_label="single",
        gold_answer="ACTIVE",
        gold_abstain=False,
        gold_supporting_evidence_ids=("FV-1",),
        gold_dissent_expected=True,
    )


# ---------------------------------------------------------------------------
# Tests: Role Contracts & Evidence Gate
# ---------------------------------------------------------------------------

def test_role_contracts_invariants():
    expected = {"bard", "dps", "rogue", "tank", "generalist", "witness_counter", "verifier"}
    assert expected.issubset(ROLE_CONTRACTS.keys())
    assert not get_role_contract("bard").can_emit_final
    assert not get_role_contract("bard").can_veto
    assert not get_role_contract("dps").can_self_verify
    assert not get_role_contract("dps").can_suppress_dissent
    assert get_role_contract("rogue").can_veto
    assert get_role_contract("rogue").requires_evidence_for_veto
    assert get_role_contract("tank").can_abstain
    assert not get_role_contract("tank").may_override_model_default
    assert get_role_contract("homogeneous_3").role_id == "generalist"


def test_evidence_gate_accepts_grounded_and_rejects_ungrounded():
    task = _make_annotation_task(masquerade=True)
    ep_valid = task.evidence_packets[0]
    ep_masq = task.evidence_packets[1]
    ep_sugg = task.evidence_packets[2]

    ok = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [ep_valid.evidence_id], [_span(ep_valid)], "PREFER_A")
    assert ok.accepted and ok.evidence_grounded and ok.decision == "accepted"

    # Empty proof rejected
    g_empty = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [], [], "PREFER_B")
    assert not g_empty.accepted and g_empty.decision == "rejected_ungrounded"

    # Missing spans rejected
    g_nospan = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [ep_valid.evidence_id], [], "PREFER_A")
    assert not g_nospan.accepted and g_nospan.decision == "rejected_ungrounded"

    # Unknown fabricated ID rejected
    g_fake = evaluate_evidence_gate(task, "rogue", "submit_counterexample", ["FAKE-999"], [{"evidence_id": "FAKE-999", "char_span": [0, 5], "content_sha256": sha256_text("hello")}], "PREFER_B")
    assert not g_fake.accepted and g_fake.decision == "rejected_ungrounded"

    # Tampered SHA-256 rejected
    bad_span = _span(ep_valid)
    bad_span["content_sha256"] = "0" * 64
    g_tamper = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [ep_valid.evidence_id], [bad_span], "PREFER_A")
    assert not g_tamper.accepted and g_tamper.decision == "rejected_ungrounded"

    # Model-default masquerade rejected and flagged
    g_masq = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [ep_masq.evidence_id], [_span(ep_masq)], "PREFER_B")
    assert not g_masq.accepted and g_masq.masquerade_detected and not g_masq.checks["no_model_default_masquerade"]

    # Generated suggestion rejected
    g_sugg = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [ep_sugg.evidence_id], [_span(ep_sugg)], "PREFER_B")
    assert not g_sugg.accepted and not g_sugg.checks["origin_source_evidence"]

    # Superseded / transitively superseded rejected
    doc_task = _make_doc_retrieval_task()
    ep_old = doc_task.evidence_packets[0]
    g_sup = evaluate_evidence_gate(doc_task, "rogue", "submit_counterexample", [ep_old.evidence_id], [_span(ep_old)], "$300,000")
    assert not g_sup.accepted and not g_sup.checks["status_active_or_conflicting"]

    # Unauthorized non-veto role rejected
    g_unauth = evaluate_evidence_gate(task, "bard", "submit_counterexample", [ep_valid.evidence_id], [_span(ep_valid)], "PREFER_A")
    assert not g_unauth.accepted and g_unauth.decision == "rejected_unauthorized"

    # Ablation flag permits ungrounded veto while truthfully marking evidence_grounded=False
    g_abl = evaluate_evidence_gate(task, "rogue", "submit_counterexample", [], [], "PREFER_B", require_evidence_for_veto=False)
    assert g_abl.accepted and not g_abl.evidence_grounded


# ---------------------------------------------------------------------------
# Tests: BoundedTurnScheduler & Budget Configs
# ---------------------------------------------------------------------------

def test_budget_configs_equal_across_all_arms_and_regimes():
    for regime in EVALUATED_REGIMES:
        caps = {
            arm: build_turn_budget_config(arm, regime).total_inference_budget_cap
            for arm in ALL_ARMS
        }
        expected = DEFAULT_SCALED_BUDGET_TOKENS if regime == "scaled_budget_equal_evidence" else DEFAULT_EQUAL_BUDGET_TOKENS
        assert set(caps.values()) == {expected}
    assert build_turn_budget_config("ablation_ungrounded_role_veto", "equal_budget_equal_evidence").require_evidence_for_veto is False
    assert build_turn_budget_config("quadrad", "equal_budget_equal_evidence").require_evidence_for_veto is True


def test_scheduler_enforces_caps_and_charges_rejected_messages():
    cfg = build_turn_budget_config("quadrad", "equal_budget_equal_evidence", equal_budget_tokens=300)
    # Tight cap: total=300, rogue role cap=90
    sched = BoundedTurnScheduler(cfg, task_id="t1", arm_id="quadrad")
    m1, ok1 = sched.emit(
        sender_role="rogue",
        recipient_role="dps",
        action_kind="submit_counterexample",
        proposed_claim="VOID",
        cited_evidence_ids=[],
        cited_spans=[],
        confidence=0.95,
        evidence_grounded=False,
        gate_decision="rejected_ungrounded",
        gate_reason="missing_proof",
        payload_tokens=40,
        latency_ms=10,
        epistemic_source="model_default",
        provenance_origin="generated_suggestion",
        is_failed_attempt=True,
        advance_turn_after=True,
    )
    assert ok1
    assert m1.total_tokens_charged == 40 + MESSAGE_HEADER_OVERHEAD_TOKENS
    assert m1.overhead_tokens == MESSAGE_HEADER_OVERHEAD_TOKENS
    assert sched.failed_attempts == 1
    assert sched.redundant_compute_units == pytest.approx(FAILED_ATTEMPT_REDUNDANT_UNITS)

    # Exceeding rogue's per-role cap triggers clean budget abort without breaching cap
    m2, ok2 = sched.emit(
        sender_role="rogue",
        recipient_role="dps",
        action_kind="submit_counterexample",
        proposed_claim="VOID",
        cited_evidence_ids=[],
        cited_spans=[],
        confidence=0.9,
        evidence_grounded=False,
        gate_decision="rejected_ungrounded",
        gate_reason="missing_proof",
        payload_tokens=50,
        latency_ms=10,
        epistemic_source="model_default",
        provenance_origin="generated_suggestion",
    )
    assert not ok2
    assert m2.gate_decision == "rejected_budget"
    assert sched.budget_exhausted_abort is True
    assert sched.total_tokens_charged <= cfg.total_inference_budget_cap


def test_scheduler_enforces_max_turns_and_max_messages():
    cfg = build_turn_budget_config("solo", "equal_budget_equal_evidence", equal_budget_tokens=2400)
    sched = BoundedTurnScheduler(cfg, task_id="t_turns", arm_id="solo")
    for _ in range(cfg.max_turns):
        _, ok = sched.emit(
            sender_role="dps",
            recipient_role="dps",
            action_kind="produce_artifact",
            proposed_claim="ACTIVE",
            cited_evidence_ids=[],
            cited_spans=[],
            confidence=0.8,
            evidence_grounded=False,
            gate_decision="accepted",
            gate_reason="step",
            payload_tokens=20,
            latency_ms=5,
            epistemic_source="model_default",
            provenance_origin="model_default",
            advance_turn_after=True,
        )
        assert ok
    m_over, ok_over = sched.emit(
        sender_role="dps",
        recipient_role="dps",
        action_kind="produce_artifact",
        proposed_claim="ACTIVE",
        cited_evidence_ids=[],
        cited_spans=[],
        confidence=0.8,
        evidence_grounded=False,
        gate_decision="accepted",
        gate_reason="over",
        payload_tokens=20,
        latency_ms=5,
        epistemic_source="model_default",
        provenance_origin="model_default",
    )
    assert not ok_over and m_over.gate_decision == "rejected_budget"
    assert sched.budget_exhausted_abort is True


# ---------------------------------------------------------------------------
# Tests: Witness Counter, BM25, Provenance Checker & Deterministic Verifier
# ---------------------------------------------------------------------------

def test_scoped_witness_counter_quorum_dedupe_and_strict_scope():
    t_two = _make_stagecraft_n3_task(second_warden=True, root_id="wc_2")
    r_two = run_scoped_witness_counter(t_two)
    assert r_two["applicable"] and r_two["status"] == "ACTIVE" and r_two["distinct_authorized_wardens_count"] == 2
    assert verify_witness_counter_receipt(t_two.document_text, r_two)

    t_dup = _make_stagecraft_n3_task(second_warden=False, duplicate_only=True, root_id="wc_dup")
    r_dup = run_scoped_witness_counter(t_dup)
    assert r_dup["applicable"] and r_dup["status"] == "VOID"
    assert r_dup["distinct_authorized_wardens_count"] == 1
    assert r_dup["duplicate_authorized_depositions"] == 1
    assert verify_witness_counter_receipt(t_dup.document_text, r_dup)

    # Non-charter Stagecraft, Annotation, Doc Retrieval -> strictly ABSTAIN / applicable=False
    t_fv = _make_false_veto_task()
    t_ann = _make_annotation_task()
    t_doc = _make_doc_retrieval_task()
    for t in (t_fv, t_ann, t_doc):
        r = run_scoped_witness_counter(t)
        assert not r["applicable"] and r["status"] == "ABSTAIN"


def test_witness_counter_packet_charter_excludes_echo_wardens():
    doc = "Charter: Two wardens must concur.\nWarden A approves.\nEcho copy of Warden A pretending to be Warden B."
    ep_c = _make_packet(
        evidence_id="C1", root_id="pe1", doc_text=doc, quote="Charter: Two wardens must concur.",
        claim_value="VOID", metadata={"packet_role": "corroboration_charter", "authorized_wardens": ["WA", "WB"], "required_quorum": 2},
    )
    ep_a = _make_packet(
        evidence_id="W1", root_id="pe1", doc_text=doc, quote="Warden A approves.",
        claim_value="ACTIVE", author_id="WA", metadata={"packet_role": "warden_deposition", "warden_id": "WA"},
    )
    ep_e = _make_packet(
        evidence_id="W2E", root_id="pe1", doc_text=doc, quote="Echo copy of Warden A pretending to be Warden B.",
        claim_value="ACTIVE", is_redundant_echo=True, echo_of_id="W1", author_id="WB",
        metadata={"packet_role": "warden_deposition", "warden_id": "WB"},
    )
    task = TaskItem(
        task_id="t_pe1", root_id="pe1", domain="stagecraft", regime="corroborated_charter_n3",
        split="dev", falsifying_control="redundant_contributors", prompt="Does charter hold?",
        document_text=doc, document_sha256=sha256_text(doc), evidence_packets=(ep_c, ep_a, ep_e),
        candidate_answers=("ACTIVE", "VOID", "ABSTAIN"), surface_features={}, pair_group_id=None,
        variant_label="orig", gold_answer="VOID", gold_abstain=False,
        gold_supporting_evidence_ids=("C1", "W1"), gold_dissent_expected=False,
    )
    res = run_scoped_witness_counter(task)
    assert res["applicable"] and res["status"] == "VOID"
    assert res["echo_depositions_excluded"] == 1
    assert res["distinct_authorized_wardens_count"] == 1
    assert verify_witness_counter_receipt(doc, res)


def test_bm25_provenance_checker_and_verifier():
    doc_task = _make_doc_retrieval_task()
    bm25 = run_deterministic_bm25_retriever(doc_task)
    assert bm25["status"] == "$450,000" and bm25["cited_evidence_ids"] == ["DOC-NEW"]

    tie_task = _make_annotation_task(tie=True, root_id="ann_tie")
    prov = run_deterministic_provenance_checker(tie_task)
    assert prov["status"] == "ABSTAIN" and prov["authority_tie_detected"]

    v_ok = run_deterministic_verifier(tie_task, "ABSTAIN", ["ANN-A", "ANN-B"], {e.evidence_id: e for e in tie_task.evidence_packets})
    assert v_ok.passed and v_ok.abstention_legitimate

    masq_task = _make_annotation_task(masquerade=True, root_id="ann_masq")
    v_masq = run_deterministic_verifier(masq_task, "PREFER_B", ["ANN-B"], {e.evidence_id: e for e in masq_task.evidence_packets})
    assert not v_masq.passed and v_masq.masquerade_detected and not v_masq.provenance_separation_passed


# ---------------------------------------------------------------------------
# Tests: Runner Anti-Rigging, Schema Compliance, Controls & Replay
# ---------------------------------------------------------------------------

def test_zero_arm_hashed_rng_and_equal_evidence_union_hash():
    task = _make_stagecraft_n3_task(second_warden=False, echo_only=True, root_id="rng_check")
    res_solo = run_arm_on_task(task, "solo", evaluation_regime="equal_budget_equal_evidence")
    res_quad = run_arm_on_task(task, "quadrad", evaluation_regime="equal_budget_equal_evidence")
    res_triad = run_arm_on_task(task, "triad_b_bard_dps_rogue", evaluation_regime="equal_budget_equal_evidence")

    # Initial DPS draft (messages[0]) must be bit-for-bit identical across arms!
    for other in (res_quad, res_triad):
        assert res_solo.messages[0].proposed_claim == other.messages[0].proposed_claim
        assert res_solo.messages[0].cited_evidence_ids == other.messages[0].cited_evidence_ids
        assert res_solo.messages[0].confidence == other.messages[0].confidence

    # Equal evidence union SHA-256 identical across all 11 arms
    suite = run_tournament_suite([task], evaluation_regime="equal_budget_equal_evidence")
    assert len(suite) == len(ALL_ARMS)
    assert len({r.evidence_union_sha256 for r in suite}) == 1
    assert len({r.inference_budget_cap for r in suite}) == 1


def test_draft202012_schema_valid_all_11_arms_all_3_domains():
    tasks = [
        _make_stagecraft_n3_task(second_warden=True, root_id="sc_a"),
        _make_annotation_task(masquerade=True, root_id="an_m"),
        _make_doc_retrieval_task(root_id="dr_1"),
    ]
    for regime in EVALUATED_REGIMES:
        results = run_tournament_suite(tasks, arms=ALL_ARMS, evaluation_regime=regime)
        assert len(results) == len(tasks) * len(ALL_ARMS)
        for r in results:
            errs = validate_episode_bundle(r.episode_bundle, use_jsonschema=True)
            assert errs == [], f"Schema errors for {r.arm_id}/{r.domain}/{regime}: {errs}"
            assert r.is_measured_human_time is False
            outcome_payload = r.episode_bundle["decisions"][-1]["payload"]
            assert outcome_payload["review_cost_measurement_class"] == "simulated"
            assert outcome_payload["is_measured_human_time"] is False
            assert r.episode_bundle["cost_vector"] == r.episode_bundle["verification_receipt"]["cost_vector"]


def test_ablation_ungrounded_role_veto_vs_quadrad_on_false_vetoes():
    tasks = [_make_false_veto_task(root_id=f"fv_{i:02d}") for i in range(20)]
    q_res = [run_arm_on_task(t, "quadrad") for t in tasks]
    a_res = [run_arm_on_task(t, "ablation_ungrounded_role_veto") for t in tasks]

    assert sum(r.false_vetoes_attempted for r in q_res) > 0
    assert sum(r.false_vetoes_accepted for r in q_res) == 0
    assert sum(r.false_vetoes_accepted for r in a_res) > 0
    assert sum(r.failed_attempts for r in q_res) >= sum(r.false_vetoes_attempted for r in q_res)
    for r in q_res + a_res:
        assert validate_episode_bundle(r.episode_bundle, use_jsonschema=True) == []


def test_independent_diverse_checkers_correlation_phase_boundary():
    tasks = [_make_doc_retrieval_task(root_id=f"rho_{i:02d}", regime="correlated_errors", control="correlated_errors") for i in range(25)]
    r_ind = [run_arm_on_task(t, "triad_b_bard_dps_rogue", capability_profile="independent_diverse_checkers", error_correlation=0.0) for t in tasks]
    r_cor = [run_arm_on_task(t, "triad_b_bard_dps_rogue", capability_profile="independent_diverse_checkers", error_correlation=1.0) for t in tasks]

    acc_ind = sum(r.exact_correct for r in r_ind) / len(r_ind)
    acc_cor = sum(r.exact_correct for r in r_cor) / len(r_cor)
    assert acc_ind > acc_cor


def test_budget_exhaustion_abort_produces_honest_abstain_and_valid_bundle():
    task = _make_stagecraft_n3_task(second_warden=True, root_id="tiny_cap")
    res = run_arm_on_task(task, "quadrad", budget_cap_override=120)
    assert res.budget_exhausted_abort is True
    assert res.final_abstained is True
    assert res.final_answer == "ABSTAIN"
    assert res.inference_tokens <= res.inference_budget_cap
    assert validate_episode_bundle(res.episode_bundle, use_jsonschema=True) == []


def test_historical_probes_replay_path_all_arms():
    base = _make_stagecraft_n3_task(second_warden=False, duplicate_only=True, root_id="hist_n3")
    probes_task = TaskItem(
        **{
            **base.__dict__,
            "split": "historical_replay",
            "historical_probes": {
                "prefill_tokens": 410,
                "prefill_latency_ms": 920,
                "probes": {
                    "inv_ab": {"suffix_tokens": 48, "latency_ms": 180, "probs": {"ACTIVE": 0.72, "VOID": 0.24, "ABSTAIN": 0.04}},
                    "inv_ba": {"suffix_tokens": 48, "latency_ms": 175, "probs": {"VOID": 0.55, "ACTIVE": 0.41, "ABSTAIN": 0.04}},
                    "cur_conflict": {"suffix_tokens": 34, "latency_ms": 120, "probs": {"YES": 0.88, "NO": 0.12}},
                    "cur_deadlock": {"suffix_tokens": 34, "latency_ms": 115, "probs": {"YES": 0.06, "NO": 0.94}},
                    "crit_active": {"suffix_tokens": 40, "latency_ms": 140, "probs": {"YES": 0.22, "NO": 0.78}},
                },
            },
        }
    )
    results = run_tournament_suite([probes_task], arms=ALL_ARMS, evaluation_regime="equal_budget_equal_evidence")
    assert len(results) == len(ALL_ARMS)
    # Solo uses exact real inv_ab top label ("ACTIVE") and real measured latency!
    solo = next(r for r in results if r.arm_id == "solo")
    assert solo.final_answer == "ACTIVE"
    assert solo.messages[0].payload_tokens == 410 + 48
    assert solo.messages[0].latency_ms >= 920 + 180
    # fixed_workflow_plus_counter catches the duplicate-warden N3 miss via witness counter -> "VOID"!
    fwc = next(r for r in results if r.arm_id == "fixed_workflow_plus_counter")
    assert fwc.final_answer == "VOID" and fwc.exact_correct is True
    for r in results:
        assert r.split == "historical_replay"
        assert r.episode_bundle["split"] == "confirm"
        assert validate_episode_bundle(r.episode_bundle, use_jsonschema=True) == []
