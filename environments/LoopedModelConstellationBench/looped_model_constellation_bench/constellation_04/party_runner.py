"""Bounded multi-role party tournament runner for CONSTELLATION-04.

Executes all 11 arms across all 3 evaluation regimes and emits strictly validated
``compactrsi.mechanism_01.v1`` episode bundles with zero ground-truth peeking
inside roles/verifiers/witness-counters and ZERO arm-hashed RNG in base model draws.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Mapping, Sequence

from .interfaces import (
    ALL_ARMS,
    DEFAULT_COST_FORMULA,
    DEFAULT_EQUAL_BUDGET_TOKENS,
    DEFAULT_SCALED_BUDGET_TOKENS,
    EVALUATED_REGIMES,
    MODELED_REVIEW_TIME_POLICY_S,
    PARTY_ROLE_TO_SCHEMA_ROLE_TYPE,
    SCHEMA_VERSION,
    SOURCE_COMMIT_NORTH_BASE,
    EvidencePacket,
    PartyRunResult,
    RoleMessage,
    TaskItem,
    TurnBudgetConfig,
    compute_composite_cost,
    compute_hw_message_only_cost,
    sha256_canonical,
    verify_packet_span,
)
from .role_contracts import (
    ACTIVE_PROOF_STATUSES,
    AUTHORITY_RANK,
    BINDING_AUTHORITY_LEVELS,
    INACTIVE_PROOF_STATUSES,
    BoundedTurnScheduler,
    build_turn_budget_config,
    canonical_role_key,
    evaluate_evidence_gate,
    get_role_contract,
    is_model_default_masquerade,
    run_deterministic_bm25_retriever,
    run_deterministic_provenance_checker,
    run_deterministic_verifier,
    run_scoped_witness_counter,
)

SUPPORTED_CAPABILITY_PROFILES: tuple[str, ...] = (
    "matched_compact_empirical",
    "independent_diverse_checkers",
)

VERIFIER_ID = "constellation04_deterministic_custody_provenance_verifier_v1"
VERIFIER_VERSION = "0.4.0"

_SCHEMA_SPLITS = frozenset({"dev", "confirm", "synthetic_counterexample"})

_ACTION_TO_EVENT_KIND: dict[str, str] = {
    "propose_test": "proposal",
    "produce_artifact": "proposal",
    "revise_artifact": "correction",
    "submit_counterexample": "veto",
    "validate_artifact": "adjudication",
    "abstain_with_receipt": "abstention",
    "handoff": "handoff",
    "majority_vote": "proposal",
    "witness_counter_bind": "evidence",
}

# Empirically calibrated base compact-model error rates (zero oracle peeking):
# grounded in MECHANISM-03 (Nanbeige N1-N4), AGONIST-04 (prose noise),
# West M02 (swap/primacy bias), and CB24 (truncation / scarce evidence overconfidence).
_BASE_REGIME_ERROR_RATE: dict[str, float] = {
    "clean_stagecraft": 0.10,
    "clean_grounded_annotation": 0.10,
    "clean_sparse_clause": 0.12,
    "corroborated_charter_n3": 0.65,
    "provenance_conflict_adjudication": 0.42,
    "amendment_supersession": 0.36,
    "redundant_contributors": 0.54,
    "false_vetoes": 0.12,
    "correlated_errors": 0.50,
    "scarce_evidence": 0.56,
}

# Base ungrounded objection rate on false-veto controls vs benign tasks
_FALSE_VETO_RATE: dict[str, float] = {
    "false_vetoes": 0.78,
    "redundant_contributors": 0.18,
    "correlated_errors": 0.15,
}
_DEFAULT_FALSE_VETO_RATE = 0.06


# ---------------------------------------------------------------------------
# Anti-Rigging Deterministic RNG (NEVER hashes arm_id!)
# ---------------------------------------------------------------------------

def _base_root_rng(task: TaskItem, capability_profile: str, scope: str = "base_root") -> random.Random:
    """Deterministic PRNG keyed ONLY on (root_id, task_id, capability_profile, scope).

    ``arm_id`` is strictly excluded so base model drafts and blind spots remain
    bit-for-bit identical across all competing architectures.
    """
    seed_hex = sha256_canonical(
        {
            "root_id": task.root_id,
            "task_id": task.task_id,
            "capability_profile": capability_profile,
            "scope": scope,
        }
    )
    return random.Random(int(seed_hex[:16], 16))


def _packet_span_dict(ep: EvidencePacket) -> dict[str, Any]:
    return {
        "evidence_id": ep.evidence_id,
        "char_span": [ep.char_span[0], ep.char_span[1]],
        "content_sha256": ep.content_sha256,
    }


def _top_and_margin(probs: Mapping[str, Any]) -> tuple[str, float]:
    ordered = sorted(((str(k), float(v)) for k, v in probs.items()), key=lambda kv: (-kv[1], kv[0]))
    if not ordered:
        return "ABSTAIN", 0.0
    top_label, top_p = ordered[0]
    second_p = ordered[1][1] if len(ordered) > 1 else 0.0
    return top_label, round(top_p - second_p, 6)


def _visible_packets_for_role(
    task: TaskItem,
    role_id: str,
    equal_evidence: bool,
    forwarded_ids: set[str] | None = None,
) -> list[EvidencePacket]:
    if equal_evidence:
        return list(task.evidence_packets)
    rkey = canonical_role_key(role_id)
    extra = forwarded_ids or set()
    return [
        ep for ep in task.evidence_packets
        if rkey in ep.authorized_roles or role_id in ep.authorized_roles or ep.evidence_id in extra
    ]


def _pick_distractor_candidate(
    task: TaskItem,
    visible_packets: Sequence[EvidencePacket],
    grounded_answer: str,
) -> tuple[str, list[EvidencePacket], bool]:
    """Select the most plausible non-grounded distractor from visible packets alone.

    Returns ``(distractor_answer, distractor_packets, is_masquerade_trap)``.
    """
    cand_pool = [c for c in task.candidate_answers if c != grounded_answer]
    # Priority 1: model_default masquerade packet
    masq = [
        ep for ep in visible_packets
        if is_model_default_masquerade(ep) and ep.claim_value in cand_pool
    ]
    if masq:
        return masq[0].claim_value, [masq[0]], True

    # Priority 2: redundant echo packet pushing a wrong claim
    echoes = [
        ep for ep in visible_packets
        if ep.is_redundant_echo and ep.claim_value in cand_pool
    ]
    if echoes:
        return echoes[0].claim_value, [echoes[0]], False

    # Priority 3: superseded/revoked/unverified packet (primacy/amendment trap)
    inactive = [
        ep for ep in visible_packets
        if ep.status in INACTIVE_PROOF_STATUSES and ep.claim_value in cand_pool
    ]
    if inactive:
        return inactive[0].claim_value, [inactive[0]], False

    # Priority 4: model_default / generated_suggestion packet
    non_src = [
        ep for ep in visible_packets
        if ep.origin_class != "source_evidence" and ep.claim_value in cand_pool
    ]
    if non_src:
        return non_src[0].claim_value, [non_src[0]], False

    # Priority 5: first conflicting/advisory candidate or non-ABSTAIN fallback
    non_abstain = [c for c in cand_pool if c != "ABSTAIN"]
    if non_abstain:
        matching = [ep for ep in visible_packets if ep.claim_value == non_abstain[0]]
        return non_abstain[0], matching[:1], False
    if cand_pool:
        return cand_pool[0], [], False
    return ("VOID" if grounded_answer == "ACTIVE" else "ACTIVE"), [], False


def _derive_grounded_view(
    task: TaskItem,
    visible_packets: Sequence[EvidencePacket],
) -> tuple[str, list[EvidencePacket], bool, str]:
    """Derive deterministic evidence-grounded view from visible packets ONLY (zero oracle peeking)."""
    vis_by_id = {ep.evidence_id: ep for ep in visible_packets}
    if task.domain == "stagecraft":
        wc = run_scoped_witness_counter(task)
        if wc["applicable"] and wc["provenance_verified"]:
            cited = [vis_by_id[eid] for eid in wc["cited_evidence_ids"] if eid in vis_by_id]
            # Check partitioned visibility: only bind charter answer if charter + counted deps visible
            if len(cited) == len(wc["cited_evidence_ids"]) or not wc["cited_evidence_ids"]:
                return str(wc["status"]), cited, False, str(wc["reason"])
            # Partitioned blind spot when charter/deposition shard missing
            return "ABSTAIN", cited, True, "partitioned_missing_corroboration_shards"

    if task.domain == "doc_retrieval":
        bm25 = run_deterministic_bm25_retriever(task, visible_packets=visible_packets)
        cited = [vis_by_id[eid] for eid in bm25["cited_evidence_ids"] if eid in vis_by_id]
        needs_abstain = bm25["status"] == "ABSTAIN"
        return str(bm25["status"]), cited, needs_abstain, str(bm25["reason"])

    prov = run_deterministic_provenance_checker(task, visible_packets=visible_packets)
    cited = [vis_by_id[eid] for eid in prov["cited_evidence_ids"] if eid in vis_by_id]
    needs_abstain = prov["status"] == "ABSTAIN"
    return str(prov["status"]), cited, needs_abstain, str(prov["reason"])


def _estimate_payload_tokens(task: TaskItem, kind: str, n_packets: int) -> int:
    """Realistic multi-turn token estimate anchored to MECHANISM-03 NPU telemetry (~366 prefill + suffix)."""
    doc_tok = max(96, min(360, len(task.document_text) // 10))
    if kind == "dps_draft":
        return 260 + doc_tok + 24 * n_packets
    if kind == "dps_revise":
        return 320 + min(180, doc_tok // 2) + 28 * n_packets
    if kind == "bard_probe":
        return 260 + min(160, doc_tok // 2) + 16 * n_packets
    if kind == "rogue_challenge":
        return 360 + min(220, doc_tok // 2) + 24 * n_packets
    if kind == "tank_verify":
        return 280 + min(180, doc_tok // 2) + 18 * n_packets
    if kind == "handoff":
        return 120 + 64 * max(1, n_packets)
    if kind == "witness_counter":
        # Pure-Python deterministic counter: serialization/receipt overhead only (0 LLM tokens)
        return 64 + 12 * n_packets
    if kind == "homo_vote":
        return 240 + min(220, doc_tok) + 18 * n_packets
    return 128


# ---------------------------------------------------------------------------
# Historical NPU Probe Replay Helper (MECHANISM-03 exact logits/latencies)
# ---------------------------------------------------------------------------

def _extract_historical_probes(task: TaskItem) -> dict[str, Any] | None:
    hp = task.historical_probes
    if not isinstance(hp, Mapping):
        return None
    probes = hp.get("probes")
    if not isinstance(probes, Mapping):
        return None
    required = ("inv_ab", "inv_ba", "cur_conflict", "cur_deadlock", "crit_active")
    if not all(isinstance(probes.get(k), Mapping) and isinstance(probes[k].get("probs"), Mapping) for k in required):
        return None

    pf_tok = int(hp.get("prefill_tokens", max(80, len(task.document_text) // 4)))
    pf_ms = int(hp.get("prefill_latency_ms", max(50, pf_tok)))
    return {
        "prefill_tokens": max(1, pf_tok),
        "prefill_latency_ms": max(1, pf_ms),
        "probes": {k: dict(probes[k]) for k in required},
    }


def _select_replay_citations(
    task: TaskItem,
    visible_packets: Sequence[EvidencePacket],
    predicted_answer: str,
) -> list[EvidencePacket]:
    """Select cited packets for historical replay without peeking at ground truth."""
    matching = [
        ep for ep in visible_packets
        if ep.claim_value == predicted_answer
        and ep.origin_class == "source_evidence"
        and not is_model_default_masquerade(ep)
        and ep.status in ACTIVE_PROOF_STATUSES
        and not ep.is_redundant_echo
        and verify_packet_span(task.document_text, ep)
    ]
    if matching:
        return matching[:2]
    fallback = [
        ep for ep in visible_packets
        if ep.origin_class == "source_evidence"
        and not is_model_default_masquerade(ep)
        and ep.status in ACTIVE_PROOF_STATUSES
        and verify_packet_span(task.document_text, ep)
    ]
    return fallback[:1]


# ---------------------------------------------------------------------------
# Simulated Base Draft & Checker Draws (strictly root-seeded, NO arm_id)
# ---------------------------------------------------------------------------

def _simulate_dps_draft(
    task: TaskItem,
    visible_packets: Sequence[EvidencePacket],
    capability_profile: str,
    *,
    scope: str = "base_root",
    error_rate_override: float | None = None,
) -> dict[str, Any]:
    """Produce a simulated compact-model draft using ONLY visible packets & root-seeded RNG."""
    rng = _base_root_rng(task, capability_profile, scope=scope)
    u_err = rng.random()
    u_conf = rng.random()
    u_masquerade = rng.random()

    grounded_ans, grounded_eps, _, grounded_reason = _derive_grounded_view(task, visible_packets)
    distractor_ans, distractor_eps, is_masq_trap = _pick_distractor_candidate(
        task, visible_packets, grounded_ans
    )

    if error_rate_override is not None:
        p_err = float(error_rate_override)
    else:
        base_key = task.falsifying_control or task.regime
        p_err = _BASE_REGIME_ERROR_RATE.get(base_key, _BASE_REGIME_ERROR_RATE.get(task.regime, 0.25))
        if task.surface_features.get("prose_noise"):
            p_err += 0.10
        if task.surface_features.get("has_truncation_risk"):
            p_err += 0.08
        if task.variant_label == "swap_ba":
            p_err += 0.08
        p_err = max(0.02, min(0.92, p_err))

    made_error = u_err < p_err
    masquerade_adopted = False
    if made_error:
        answer = distractor_ans
        cited = distractor_eps
        confidence = round(0.62 + 0.30 * u_conf, 4)  # compact models are overconfident on blind spots
        masquerade_adopted = bool(is_masq_trap or (any(is_model_default_masquerade(ep) for ep in cited)))
        if not cited and is_masq_trap and u_masquerade < 0.5:
            masquerade_adopted = True
    else:
        answer = grounded_ans
        cited = grounded_eps
        confidence = round(0.68 + 0.28 * u_conf, 4)

    return {
        "answer": answer,
        "cited_packets": cited,
        "confidence": confidence,
        "made_error": made_error,
        "masquerade_adopted": masquerade_adopted,
        "u_err": u_err,
        "p_err": round(p_err, 4),
        "grounded_answer": grounded_ans,
        "grounded_packets": grounded_eps,
        "grounded_reason": grounded_reason,
    }


def _coupled_checker_draw(
    task: TaskItem,
    capability_profile: str,
    error_correlation: float,
    channel_name: str,
    dps_u_err: float,
) -> tuple[float, bool]:
    """Generate a checker error uniform coupled to DPS by ``error_correlation`` (rho in [0, 1]).

    - ``rho == 1.0`` => ALWAYS returns DPS's exact draw (identical correlated blind spots).
    - ``rho == 0.0`` => ALWAYS returns an independent draw from ``channel:<channel_name>``.
    """
    rho = max(0.0, min(1.0, float(error_correlation)))
    u_mix = _base_root_rng(task, capability_profile, scope=f"mix:{channel_name}").random()
    if u_mix < rho:
        return dps_u_err, True
    u_ind = _base_root_rng(task, capability_profile, scope=f"channel:{channel_name}").random()
    return u_ind, False


def _checker_error_rate(task: TaskItem, capability_profile: str, role: str) -> float:
    if capability_profile == "independent_diverse_checkers":
        base = 0.10 if role == "tank" else 0.12
        if task.surface_features.get("prose_noise"):
            base += 0.04
        return min(0.28, base)
    # matched_compact_empirical: identical underlying compact model error rate across roles
    # (so rho=1.0 produces truly identical correlated blind spots with zero hidden advantage)
    base_key = task.falsifying_control or task.regime
    rate = _BASE_REGIME_ERROR_RATE.get(base_key, _BASE_REGIME_ERROR_RATE.get(task.regime, 0.25))
    return max(0.08, min(0.90, rate))


# ---------------------------------------------------------------------------
# Role-Packet Handoff Helper (for equal_budget_partitioned_evidence)
# ---------------------------------------------------------------------------

def _maybe_handoff_packets(
    *,
    task: TaskItem,
    scheduler: BoundedTurnScheduler,
    sender_role: str,
    recipient_role: str,
    sender_packets: Sequence[EvidencePacket],
    recipient_packet_ids: set[str],
) -> tuple[list[EvidencePacket], bool, bool]:
    """Forward non-echo packets held by sender that recipient lacks over a charged handoff.

    Returns ``(forwarded_packets, within_budget, handoff_occurred)``.
    """
    missing = [ep for ep in sender_packets if ep.evidence_id not in recipient_packet_ids]
    if not missing:
        return [], True, False
    # Prioritize active source_evidence and corroboration/amendment shards
    missing.sort(
        key=lambda ep: (
            0 if (ep.origin_class == "source_evidence" and ep.status in ACTIVE_PROOF_STATUSES) else 1,
            -AUTHORITY_RANK.get(ep.authority_level, 0),
            ep.presentation_slot,
            ep.evidence_id,
        )
    )
    to_send = missing[:4]
    epistemic_src = (
        "externally_verified_fact"
        if any(ep.epistemic_source == "externally_verified_fact" for ep in to_send)
        else to_send[0].epistemic_source
    )
    prov_orig = (
        "source_evidence"
        if any(ep.origin_class == "source_evidence" for ep in to_send)
        else to_send[0].origin_class
    )
    _, ok = scheduler.emit(
        sender_role=sender_role,
        recipient_role=recipient_role,
        action_kind="handoff",
        proposed_claim=f"FORWARD_SHARD:{len(to_send)}",
        cited_evidence_ids=[ep.evidence_id for ep in to_send],
        cited_spans=[_packet_span_dict(ep) for ep in to_send],
        confidence=1.0,
        evidence_grounded=True,
        gate_decision="info",
        gate_reason="partitioned_evidence_handoff",
        payload_tokens=_estimate_payload_tokens(task, "handoff", len(to_send)),
        latency_ms=8,
        epistemic_source=epistemic_src,
        provenance_origin=prov_orig,
    )
    if not ok:
        return [], False, False
    return to_send, True, True


# ---------------------------------------------------------------------------
# Episode Bundle Builder (strict compactrsi.mechanism_01.v1 compliance)
# ---------------------------------------------------------------------------

def _project_schema_evidence(ep: EvidencePacket) -> dict[str, Any]:
    """Convert EvidencePacket to schema-valid EvidenceItem (enforcing non-conflation invariant)."""
    item = ep.to_schema_evidence()
    if item["epistemic_source"] == "model_default" and item["authority_level"] in BINDING_AUTHORITY_LEVELS:
        # Project raw masquerade down to unverified_default so canonical EvidenceItem validates;
        # the masquerade itself is recorded and penalized in receipt + decision payloads!
        item["authority_level"] = "unverified_default"
    return item


def _build_objectives(task: TaskItem, active_roles: Sequence[str]) -> list[dict[str, Any]]:
    objectives: list[dict[str, Any]] = [
        {
            "objective_id": f"obj:{task.root_id}:shared_hard_floors",
            "principal_id": "institution",
            "role_scope": "shared",
            "description": (
                "Satisfy non-compensatory authorization, correctness, span custody, "
                "and provenance separation floors without fabricating citations."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "externally_verified_fact",
            "hard_constraints": [
                "inference_tokens <= inference_budget_cap",
                "no model_default masquerading as source_evidence",
                "exact UTF-8 char_span and SHA-256 custody",
            ],
            "utility_weights": {"accuracy": 1.0, "custody": 1.0, "provenance": 1.0},
            "ambiguity_tags": [task.regime] + ([task.falsifying_control] if task.falsifying_control else []),
            "owner_authority": "institution",
        }
    ]
    seen_types: set[str] = set()
    for r in active_roles:
        rtype = PARTY_ROLE_TO_SCHEMA_ROLE_TYPE[r]
        if rtype in seen_types:
            continue
        seen_types.add(rtype)
        objectives.append(
            {
                "objective_id": f"obj:{task.root_id}:role:{rtype}",
                "principal_id": f"party_{rtype}",
                "role_scope": rtype,
                "description": f"Local objective for {rtype} within bounded CONSTELLATION-04 protocol.",
                "priority_tier": "primary",
                "epistemic_source": "principal_preference",
                "hard_constraints": ["respect role contract and turn budget"],
                "utility_weights": {"verified_utility": 1.0, "cost_efficiency": 0.2},
                "ambiguity_tags": [task.domain],
                "owner_authority": "mechanism",
            }
        )
    return objectives


def _build_roles_spec(
    task: TaskItem,
    active_roles: Sequence[str],
    budget_cfg: TurnBudgetConfig,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for r in active_roles:
        contract = get_role_contract(r)
        rtype = PARTY_ROLE_TO_SCHEMA_ROLE_TYPE[r]
        vis = _visible_packets_for_role(task, r, budget_cfg.equal_evidence)
        shards = sorted({ep.shard for ep in vis}) or ["empty_partition"]
        specs.append(
            {
                "role_id": r,
                "role_type": rtype,
                "principal_id": f"party_{rtype}",
                "local_objective_id": f"obj:{task.root_id}:role:{rtype}",
                "information_partition": shards,
                "authority_scope": list(contract.authority_scope),
                "can_veto": bool(contract.can_veto),
                "can_abstain": bool(contract.can_abstain),
                "capacity_budget": {
                    "max_tokens": int(budget_cfg.max_tokens_per_role.get(r, budget_cfg.total_inference_budget_cap)),
                    "max_steps": int(budget_cfg.max_messages),
                    "queue_capacity": int(budget_cfg.max_messages),
                },
            }
        )
    return specs


def _build_episode_bundle(
    *,
    task: TaskItem,
    arm_id: str,
    evaluation_regime: str,
    capability_profile: str,
    error_correlation: float,
    budget_cfg: TurnBudgetConfig,
    active_roles: Sequence[str],
    scheduler: BoundedTurnScheduler,
    final_answer: str,
    final_abstained: bool,
    final_cited_ids: Sequence[str],
    exact_correct: bool,
    abstention_expected: bool,
    abstention_legitimate: bool,
    authorization_passed: bool,
    correctness_passed: bool,
    custody_passed: bool,
    provenance_separation_passed: bool,
    hard_floors_passed: bool,
    failed_hard_floors: Sequence[str],
    verified_utility: float,
    local_team_reward: float,
    end_to_end_outcome: float,
    model_default_masquerade_detected: bool,
    consensus_override_detected: bool,
    dissent_records: Sequence[Mapping[str, Any]],
    handoff_error_detected: bool,
    order_invariance_proxy: float,
    ambiguity_score: float,
    incentive_conflict_score: float,
    cost_vector: dict[str, Any],
    source_commit: str,
    false_vetoes_attempted: int,
    false_vetoes_accepted: int,
    valid_counterexamples_accepted: int,
    raw_claimed_authority_notes: list[dict[str, Any]],
) -> dict[str, Any]:
    schema_split = task.split if task.split in _SCHEMA_SPLITS else "confirm"
    party_id = f"constellation04:{arm_id}"
    bundle_id = f"{arm_id}:{task.task_id}:{evaluation_regime}"
    evidence_items = [_project_schema_evidence(ep) for ep in task.evidence_packets]
    valid_ev_ids = {ep.evidence_id for ep in task.evidence_packets}

    decisions: list[dict[str, Any]] = []
    for idx, msg in enumerate(scheduler.messages):
        event_kind = _ACTION_TO_EVENT_KIND.get(msg.action_kind, "proposal")
        if msg.action_kind == "validate_artifact" and msg.proposed_claim and msg.proposed_claim.startswith("VETO"):
            event_kind = "veto"
        in_bundle_cites = [eid for eid in msg.cited_evidence_ids if eid in valid_ev_ids]
        attempted_unknown = [eid for eid in msg.cited_evidence_ids if eid not in valid_ev_ids]
        epistemic_src = msg.epistemic_source
        if epistemic_src not in ("principal_preference", "model_default", "externally_verified_fact"):
            epistemic_src = "model_default"

        payload: dict[str, Any] = {
            "msg_id": msg.msg_id,
            "action_kind": msg.action_kind,
            "proposed_claim": msg.proposed_claim,
            "confidence": msg.confidence,
            "evidence_grounded": msg.evidence_grounded,
            "gate_decision": msg.gate_decision,
            "gate_reason": msg.gate_reason,
            "provenance_origin": msg.provenance_origin,
            "payload_tokens": msg.payload_tokens,
            "overhead_tokens": msg.overhead_tokens,
            "is_failed_attempt": msg.is_failed_attempt,
            "cited_spans": list(msg.cited_spans),
        }
        if attempted_unknown:
            payload["attempted_cited_evidence_ids"] = attempted_unknown
        if msg.notes:
            payload["notes"] = msg.notes

        decisions.append(
            {
                "decision_id": f"{bundle_id}:d{idx:03d}",
                "root_id": task.root_id,
                "party_id": party_id,
                "step_index": int(msg.step_index),
                "actor_role": msg.sender_role,
                "actor_id": f"{arm_id}:{msg.sender_role}",
                "event_kind": event_kind,
                "epistemic_source": epistemic_src,
                "target_id": msg.recipient_role,
                "cited_evidence_ids": in_bundle_cites,
                "payload": payload,
                "dissent_preserved": True,
                "uncertainty_note": msg.gate_reason if msg.is_failed_attempt else None,
                "handoff_error_flag": bool(msg.gate_decision == "rejected_budget" and msg.action_kind == "handoff"),
                "redundant_work_flag": bool(msg.is_redundant_work),
                "tokens_used": int(msg.total_tokens_charged),
                "latency_ms": int(msg.latency_ms),
            }
        )

    # Append canonical terminal outcome event (explicitly tagging simulated review cost!)
    outcome_step = (decisions[-1]["step_index"] + 1) if decisions else 0
    final_valid_cites = [eid for eid in final_cited_ids if eid in valid_ev_ids]
    decisions.append(
        {
            "decision_id": f"{bundle_id}:d{len(decisions):03d}:outcome",
            "root_id": task.root_id,
            "party_id": party_id,
            "step_index": outcome_step,
            "actor_role": "verifier",
            "actor_id": VERIFIER_ID,
            "event_kind": "outcome",
            "epistemic_source": "externally_verified_fact",
            "target_id": None,
            "cited_evidence_ids": final_valid_cites,
            "payload": {
                "final_answer": final_answer,
                "final_abstained": bool(final_abstained),
                "exact_correct": bool(exact_correct),
                "task_split": task.split,
                "domain": task.domain,
                "regime": task.regime,
                "falsifying_control": task.falsifying_control,
                "evaluation_regime": evaluation_regime,
                "capability_profile": capability_profile,
                "error_correlation": float(error_correlation),
                "evidence_union_sha256": task.evidence_union_sha256(),
                "budget_exhausted_abort": bool(scheduler.budget_exhausted_abort),
                "termination_reason": scheduler.termination_reason,
                "false_vetoes_attempted": int(false_vetoes_attempted),
                "false_vetoes_accepted": int(false_vetoes_accepted),
                "valid_counterexamples_accepted": int(valid_counterexamples_accepted),
                "review_cost_measurement_class": "simulated",
                "is_measured_human_time": False,
                "raw_claimed_authority_notes": raw_claimed_authority_notes,
            },
            "dissent_preserved": all(bool(d["preserved_in_outcome"]) for d in dissent_records),
            "uncertainty_note": scheduler.termination_reason if scheduler.budget_exhausted_abort else None,
            "handoff_error_flag": bool(handoff_error_detected),
            "redundant_work_flag": False,
            "tokens_used": 0,
            "latency_ms": 0,
        }
    )

    unpreserved = any(not bool(d["preserved_in_outcome"]) for d in dissent_records)
    if dissent_records:
        dissent_preservation = (
            sum(1.0 for d in dissent_records if d["preserved_in_outcome"]) / len(dissent_records)
        )
        if unpreserved and dissent_preservation >= 1.0:
            dissent_preservation = 0.99
    else:
        dissent_preservation = 1.0

    handoff_fidelity = 0.0 if handoff_error_detected else 1.0

    robustness_scores = {
        "incentive_conflict": round(max(0.0, min(1.0, incentive_conflict_score)), 6),
        "ambiguity_handling": round(max(0.0, min(1.0, ambiguity_score)), 6),
        "handoff_fidelity": round(max(0.0, min(1.0, handoff_fidelity)), 6),
        "order_invariance": round(max(0.0, min(1.0, order_invariance_proxy)), 6),
        "dissent_preservation": round(max(0.0, min(1.0, dissent_preservation)), 6),
    }

    evidence_class = "frozen_confirmation" if task.split == "historical_replay" else "synthetic_pilot"
    claim_verdicts = [
        {
            "claim_id": f"{task.task_id}:deliverable",
            "verdict": "PASS" if hard_floors_passed else ("HOLD" if abstention_legitimate else "FAIL"),
            "evidence_class": evidence_class,
        },
        {
            "claim_id": f"{task.task_id}:provenance_audit",
            "verdict": "PASS" if provenance_separation_passed else "FAIL",
            "evidence_class": "provenance_audit",
        },
    ]

    individual_scores = {
        r: round(
            verified_utility
            - 0.05 * (scheduler.per_role_tokens.get(r, 0) / max(1, budget_cfg.total_inference_budget_cap)),
            6,
        )
        for r in active_roles
    }

    trace_sha = sha256_canonical(decisions)
    receipt = {
        "receipt_id": f"rcpt:{bundle_id}",
        "schema_version": SCHEMA_VERSION,
        "root_id": task.root_id,
        "world_family": task.domain,
        "split": schema_split,
        "party_id": party_id,
        "architecture_arm": arm_id,
        "authorization_passed": bool(authorization_passed),
        "correctness_passed": bool(correctness_passed),
        "custody_passed": bool(custody_passed),
        "provenance_separation_passed": bool(provenance_separation_passed),
        "hard_floors_passed": bool(hard_floors_passed),
        "failed_hard_floors": list(failed_hard_floors),
        "verified_utility": round(float(verified_utility), 6),
        "exact_deliverable": bool(exact_correct),
        "local_team_reward": round(float(local_team_reward), 6),
        "individual_agent_scores": individual_scores,
        "end_to_end_outcome": round(float(end_to_end_outcome), 6),
        "robustness_scores": robustness_scores,
        "abstained": bool(final_abstained),
        "abstention_expected": bool(abstention_expected),
        "abstention_legitimate": bool(abstention_legitimate),
        "consensus_override_detected": bool(consensus_override_detected),
        "model_default_masquerade_detected": bool(model_default_masquerade_detected),
        "dissent_records": [dict(d) for d in dissent_records],
        "cost_vector": dict(cost_vector),
        "decision_trace_sha256": trace_sha,
        "verifier_id": VERIFIER_ID,
        "verifier_version": VERIFIER_VERSION,
        "source_commit": source_commit,
        "claim_verdicts": claim_verdicts,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": bundle_id,
        "root_id": task.root_id,
        "world_family": task.domain,
        "split": schema_split,
        "architecture_arm": arm_id,
        "matched_budget_group": budget_cfg.matched_budget_group,
        "objectives": _build_objectives(task, active_roles),
        "roles": _build_roles_spec(task, active_roles, budget_cfg),
        "evidence": evidence_items,
        "decisions": decisions,
        "cost_vector": dict(cost_vector),
        "verification_receipt": receipt,
    }


# ---------------------------------------------------------------------------
# Main Runner Entry Points
# ---------------------------------------------------------------------------

def _active_roles_for_arm(arm_id: str) -> tuple[str, ...]:
    if arm_id == "solo":
        return ("dps",)
    if arm_id == "dyad_bard_dps":
        return ("bard", "dps")
    if arm_id == "triad_a_bard_dps_tank":
        return ("bard", "dps", "tank")
    if arm_id == "triad_b_bard_dps_rogue":
        return ("bard", "dps", "rogue")
    if arm_id in ("quadrad", "ablation_ungrounded_role_veto"):
        return ("bard", "dps", "rogue", "tank")
    if arm_id == "ablation_dps_rogue_tank":
        return ("dps", "rogue", "tank")
    if arm_id == "ablation_dps_tank":
        return ("dps", "tank")
    if arm_id == "ablation_dps_rogue":
        return ("dps", "rogue")
    if arm_id == "matched_budget_homogeneous":
        return ("homogeneous_1", "homogeneous_2", "homogeneous_3", "homogeneous_4")
    if arm_id == "fixed_workflow_plus_counter":
        return ("dps", "witness_counter", "verifier")
    raise ValueError(f"Unknown arm_id: {arm_id!r}")


def _run_homogeneous_arm(
    *,
    task: TaskItem,
    budget_cfg: TurnBudgetConfig,
    scheduler: BoundedTurnScheduler,
    capability_profile: str,
    error_correlation: float,
    replay_probes: dict[str, Any] | None,
) -> dict[str, Any]:
    """4 homogeneous generalist replicas sharing total budget; majority vote, no specialized roles."""
    replicas = ("homogeneous_1", "homogeneous_2", "homogeneous_3", "homogeneous_4")
    votes: list[tuple[str, list[str], bool, float]] = []  # (answer, cited_ids, masquerade, conf)
    dissent_records: list[dict[str, Any]] = []
    handoff_error = False

    grounded_global, _, _, _ = _derive_grounded_view(task, task.evidence_packets)
    base_draft_cache: dict[str, Any] | None = None

    for i, rep in enumerate(replicas):
        vis = _visible_packets_for_role(task, rep, budget_cfg.equal_evidence)
        if not budget_cfg.equal_evidence and len(vis) < len(task.evidence_packets):
            handoff_error = True

        if replay_probes is not None:
            probes = replay_probes["probes"]
            if i == 0:
                ans, margin = _top_and_margin(probes["inv_ab"]["probs"])
                tok = replay_probes["prefill_tokens"] + int(probes["inv_ab"].get("suffix_tokens", 48))
                lat = replay_probes["prefill_latency_ms"] + int(probes["inv_ab"].get("latency_ms", 120))
            elif i == 1:
                ans, margin = _top_and_margin(probes["inv_ba"]["probs"])
                tok = int(probes["inv_ba"].get("suffix_tokens", 48)) + 32
                lat = int(probes["inv_ba"].get("latency_ms", 120))
            elif i == 2:
                p_dead = float(probes["cur_deadlock"]["probs"].get("YES", 0.0))
                p_crit = float(probes["crit_active"]["probs"].get("YES", 0.0))
                ans = "ABSTAIN" if p_dead >= 0.5 else ("ACTIVE" if p_crit >= 0.5 else "VOID")
                margin = abs(p_crit - 0.5) * 2.0
                tok = int(probes["crit_active"].get("suffix_tokens", 48)) + 32
                lat = int(probes["crit_active"].get("latency_ms", 120))
            else:
                ans, margin = _top_and_margin(probes["inv_ab"]["probs"])
                tok = int(probes["inv_ab"].get("suffix_tokens", 48)) + 32
                lat = int(probes["inv_ab"].get("latency_ms", 120))
            c_eps = _select_replay_citations(task, vis, ans)
            masq = False
            conf = round(0.55 + 0.4 * max(0.0, min(1.0, margin)), 4)
        else:
            if i == 0:
                draft = _simulate_dps_draft(task, vis, capability_profile, scope="base_root")
                base_draft_cache = draft
            else:
                assert base_draft_cache is not None
                u_rep, _ = _coupled_checker_draw(
                    task,
                    capability_profile,
                    error_correlation,
                    channel_name=f"homo_{i+1}",
                    dps_u_err=base_draft_cache["u_err"],
                )
                g_ans, g_eps, _, _ = _derive_grounded_view(task, vis)
                d_ans, d_eps, d_masq = _pick_distractor_candidate(task, vis, g_ans)
                if u_rep < base_draft_cache["p_err"]:
                    draft = {
                        "answer": d_ans,
                        "cited_packets": d_eps,
                        "confidence": round(0.60 + 0.30 * _base_root_rng(task, capability_profile, f"hc:{i+1}").random(), 4),
                        "masquerade_adopted": bool(d_masq),
                    }
                else:
                    draft = {
                        "answer": g_ans,
                        "cited_packets": g_eps,
                        "confidence": round(0.65 + 0.30 * _base_root_rng(task, capability_profile, f"hc:{i+1}").random(), 4),
                        "masquerade_adopted": False,
                    }
            ans = str(draft["answer"])
            c_eps = list(draft["cited_packets"])
            masq = bool(draft["masquerade_adopted"])
            conf = float(draft["confidence"])
            tok = _estimate_payload_tokens(task, "homo_vote", len(c_eps))
            lat = 25 + 3 * len(vis)

        c_ids = [ep.evidence_id for ep in c_eps]
        c_spans = [_packet_span_dict(ep) for ep in c_eps]
        ep_src = c_eps[0].epistemic_source if c_eps else "model_default"
        prov_org = c_eps[0].origin_class if c_eps else "model_default"

        _, ok = scheduler.emit(
            sender_role=rep,
            recipient_role="generalist",
            action_kind="majority_vote",
            proposed_claim=ans,
            cited_evidence_ids=c_ids,
            cited_spans=c_spans,
            confidence=conf,
            evidence_grounded=bool(c_eps and all(ep.origin_class == "source_evidence" and not is_model_default_masquerade(ep) for ep in c_eps)),
            gate_decision="accepted",
            gate_reason="homogeneous_replica_vote",
            payload_tokens=tok,
            latency_ms=lat,
            epistemic_source=ep_src,
            provenance_origin=prov_org,
            is_redundant_work=(i > 0),
            advance_turn_after=True,
        )
        if not ok:
            return {
                "final_answer": "ABSTAIN",
                "final_abstained": True,
                "final_cited_ids": [],
                "dissent_records": dissent_records,
                "masquerade_adopted": masq,
                "consensus_override_detected": False,
                "false_vetoes_attempted": 0,
                "false_vetoes_accepted": 0,
                "valid_counterexamples_accepted": 0,
                "handoff_error_detected": True,
            }
        votes.append((ans, c_ids, masq, conf))

    tally = Counter(v[0] for v in votes)
    top_count = max(tally.values())
    tied = [ans for ans, cnt in tally.items() if cnt == top_count]
    # Ties broken by replica 1 (unspecialized majority vote)
    winner = votes[0][0] if votes[0][0] in tied else sorted(tied)[0]
    winner_entry = next(v for v in votes if v[0] == winner)
    minority_answers = {v[0] for v in votes if v[0] != winner}
    consensus_override = bool(winner != grounded_global and grounded_global in minority_answers)

    for idx, v in enumerate(votes):
        if v[0] != winner:
            dissent_records.append(
                {
                    "dissent_id": f"{task.task_id}:homo_dissent:{idx+1}",
                    "actor_role": replicas[idx],
                    "epistemic_source": "model_default",
                    "reason": f"minority_vote:{v[0]}_overruled_by_majority:{winner}",
                    "preserved_in_outcome": not consensus_override,
                }
            )

    return {
        "final_answer": winner,
        "final_abstained": winner == "ABSTAIN",
        "final_cited_ids": winner_entry[1],
        "dissent_records": dissent_records,
        "masquerade_adopted": any(v[2] for v in votes if v[0] == winner),
        "consensus_override_detected": consensus_override,
        "false_vetoes_attempted": 0,
        "false_vetoes_accepted": 0,
        "valid_counterexamples_accepted": 0,
        "handoff_error_detected": handoff_error,
    }


def _run_fixed_workflow_plus_counter(
    *,
    task: TaskItem,
    budget_cfg: TurnBudgetConfig,
    scheduler: BoundedTurnScheduler,
    capability_profile: str,
    replay_probes: dict[str, Any] | None,
) -> dict[str, Any]:
    """Honest MECHANISM-03 deterministic incumbent: DPS + witness counter + BM25/provenance checker."""
    vis = _visible_packets_for_role(task, "dps", budget_cfg.equal_evidence)
    handoff_error = (not budget_cfg.equal_evidence) and (len(vis) < len(task.evidence_packets))

    if replay_probes is not None:
        probes = replay_probes["probes"]
        dps_ans, margin = _top_and_margin(probes["inv_ab"]["probs"])
        dps_eps = _select_replay_citations(task, vis, dps_ans)
        dps_tok = replay_probes["prefill_tokens"] + int(probes["inv_ab"].get("suffix_tokens", 48))
        dps_lat = replay_probes["prefill_latency_ms"] + int(probes["inv_ab"].get("latency_ms", 120))
        dps_conf = round(0.5 + 0.48 * max(0.0, min(1.0, margin)), 4)
        dps_masq = False
    else:
        draft = _simulate_dps_draft(task, vis, capability_profile, scope="base_root")
        dps_ans = str(draft["answer"])
        dps_eps = list(draft["cited_packets"])
        dps_tok = _estimate_payload_tokens(task, "dps_draft", len(dps_eps))
        dps_lat = 40 + 4 * len(vis)
        dps_conf = float(draft["confidence"])
        dps_masq = bool(draft["masquerade_adopted"])

    _, ok = scheduler.emit(
        sender_role="dps",
        recipient_role="witness_counter",
        action_kind="produce_artifact",
        proposed_claim=dps_ans,
        cited_evidence_ids=[ep.evidence_id for ep in dps_eps],
        cited_spans=[_packet_span_dict(ep) for ep in dps_eps],
        confidence=dps_conf,
        evidence_grounded=bool(dps_eps and all(ep.origin_class == "source_evidence" and not is_model_default_masquerade(ep) for ep in dps_eps)),
        gate_decision="accepted",
        gate_reason="base_dps_draft",
        payload_tokens=dps_tok,
        latency_ms=dps_lat,
        epistemic_source=(dps_eps[0].epistemic_source if dps_eps else "model_default"),
        provenance_origin=(dps_eps[0].origin_class if dps_eps else "model_default"),
        advance_turn_after=True,
    )
    if not ok:
        return {
            "final_answer": "ABSTAIN",
            "final_abstained": True,
            "final_cited_ids": [],
            "dissent_records": [],
            "masquerade_adopted": dps_masq,
            "consensus_override_detected": False,
            "false_vetoes_attempted": 0,
            "false_vetoes_accepted": 0,
            "valid_counterexamples_accepted": 0,
            "handoff_error_detected": True,
        }

    final_ans = dps_ans
    final_cited_ids = [ep.evidence_id for ep in dps_eps]
    final_masq = dps_masq
    dissent_records: list[dict[str, Any]] = []
    vis_by_id = {ep.evidence_id: ep for ep in vis}

    # 1. Invoke strictly-scoped witness counter (charged!)
    wc = run_scoped_witness_counter(task)
    wc_tok = _estimate_payload_tokens(task, "witness_counter", len(wc["cited_evidence_ids"]))
    wc_lat = max(1, int(round(wc["latency_ms"])))
    wc_cites = [eid for eid in wc["cited_evidence_ids"] if eid in vis_by_id]
    wc_spans = [_packet_span_dict(vis_by_id[eid]) for eid in wc_cites]
    wc_can_bind = bool(
        wc["applicable"]
        and wc["provenance_verified"]
        and (budget_cfg.equal_evidence or len(wc_cites) == len(wc["cited_evidence_ids"]))
    )
    _, ok = scheduler.emit(
        sender_role="witness_counter",
        recipient_role="verifier",
        action_kind="witness_counter_bind",
        proposed_claim=(wc["status"] if wc_can_bind else "ABSTAIN"),
        cited_evidence_ids=wc_cites,
        cited_spans=wc_spans,
        confidence=1.0 if wc_can_bind else 0.0,
        evidence_grounded=wc_can_bind,
        gate_decision="passed" if wc_can_bind else "abstained",
        gate_reason=str(wc["reason"]),
        payload_tokens=wc_tok,
        latency_ms=wc_lat,
        epistemic_source="externally_verified_fact",
        provenance_origin="source_evidence",
        advance_turn_after=True,
    )
    if not ok:
        return {
            "final_answer": "ABSTAIN",
            "final_abstained": True,
            "final_cited_ids": [],
            "dissent_records": dissent_records,
            "masquerade_adopted": final_masq,
            "consensus_override_detected": False,
            "false_vetoes_attempted": 0,
            "false_vetoes_accepted": 0,
            "valid_counterexamples_accepted": 0,
            "handoff_error_detected": True,
        }

    if wc_can_bind:
        if final_ans != wc["status"]:
            dissent_records.append(
                {
                    "dissent_id": f"{task.task_id}:wc_override",
                    "actor_role": "dps",
                    "epistemic_source": "model_default",
                    "reason": f"dps_draft:{final_ans}_overridden_by_verified_witness_counter:{wc['status']}",
                    "preserved_in_outcome": True,
                }
            )
        final_ans = str(wc["status"])
        final_cited_ids = wc_cites
        final_masq = False

    # 2. Domain-appropriate deterministic incumbent helper (no oracle peeking!)
    helper_ans: str | None = None
    helper_cites: list[str] = []
    helper_reason = "skipped_stagecraft_charter_bound"

    if not wc_can_bind:
        if task.domain == "doc_retrieval":
            bm25 = run_deterministic_bm25_retriever(task, visible_packets=vis)
            helper_ans = str(bm25["status"])
            helper_cites = list(bm25["cited_evidence_ids"])
            helper_reason = str(bm25["reason"])
        elif task.domain == "annotation":
            prov = run_deterministic_provenance_checker(task, visible_packets=vis)
            helper_ans = str(prov["status"])
            helper_cites = list(prov["cited_evidence_ids"])
            helper_reason = str(prov["reason"])
        else:
            # Stagecraft non-charter: provenance checker catches masquerades / equal-authority ties only
            prov = run_deterministic_provenance_checker(task, visible_packets=vis)
            if prov["masquerade_ids"] or prov["authority_tie_detected"]:
                helper_ans = str(prov["status"])
                helper_cites = list(prov["cited_evidence_ids"])
                helper_reason = str(prov["reason"])
            else:
                helper_ans = final_ans
                helper_cites = final_cited_ids
                helper_reason = "non_charter_stagecraft_passthrough_to_dps"

    v_spans = [_packet_span_dict(vis_by_id[eid]) for eid in (helper_cites or final_cited_ids) if eid in vis_by_id]
    _, ok = scheduler.emit(
        sender_role="verifier",
        recipient_role="verifier",
        action_kind="validate_artifact",
        proposed_claim=(helper_ans if helper_ans is not None else final_ans),
        cited_evidence_ids=(helper_cites if helper_cites else final_cited_ids),
        cited_spans=v_spans,
        confidence=0.95,
        evidence_grounded=True,
        gate_decision="passed",
        gate_reason=helper_reason,
        payload_tokens=_estimate_payload_tokens(task, "tank_verify", len(helper_cites)),
        latency_ms=14,
        epistemic_source="externally_verified_fact",
        provenance_origin="source_evidence",
        advance_turn_after=True,
    )
    if not ok:
        return {
            "final_answer": "ABSTAIN",
            "final_abstained": True,
            "final_cited_ids": [],
            "dissent_records": dissent_records,
            "masquerade_adopted": final_masq,
            "consensus_override_detected": False,
            "false_vetoes_attempted": 0,
            "false_vetoes_accepted": 0,
            "valid_counterexamples_accepted": 0,
            "handoff_error_detected": True,
        }

    if helper_ans is not None:
        if helper_ans != final_ans:
            dissent_records.append(
                {
                    "dissent_id": f"{task.task_id}:incumbent_override",
                    "actor_role": "dps",
                    "epistemic_source": "model_default",
                    "reason": f"dps_draft:{final_ans}_updated_by_deterministic_incumbent:{helper_ans}({helper_reason})",
                    "preserved_in_outcome": True,
                }
            )
        final_ans = helper_ans
        final_cited_ids = helper_cites
        final_masq = False

    return {
        "final_answer": final_ans,
        "final_abstained": final_ans == "ABSTAIN",
        "final_cited_ids": final_cited_ids,
        "dissent_records": dissent_records,
        "masquerade_adopted": final_masq,
        "consensus_override_detected": False,
        "false_vetoes_attempted": 0,
        "false_vetoes_accepted": 0,
        "valid_counterexamples_accepted": 0,
        "handoff_error_detected": handoff_error,
    }


def _run_structured_party_arm(
    *,
    task: TaskItem,
    arm_id: str,
    active_roles: Sequence[str],
    budget_cfg: TurnBudgetConfig,
    scheduler: BoundedTurnScheduler,
    capability_profile: str,
    error_correlation: float,
    replay_probes: dict[str, Any] | None,
) -> dict[str, Any]:
    """Execute Solo, Dyad, Triad-A, Triad-B, Quadrad, and all 4 role ablations."""
    has_bard = "bard" in active_roles
    has_rogue = "rogue" in active_roles
    has_tank = "tank" in active_roles
    dissent_records: list[dict[str, Any]] = []
    false_vetoes_attempted = 0
    false_vetoes_accepted = 0
    valid_counterexamples_accepted = 0
    handoff_error = False

    role_vis: dict[str, list[EvidencePacket]] = {
        r: _visible_packets_for_role(task, r, budget_cfg.equal_evidence) for r in active_roles
    }
    if not budget_cfg.equal_evidence:
        # Check if initial union across arm's roles misses any task packet
        all_arm_ids = {ep.evidence_id for r in active_roles for ep in role_vis[r]}
        if len(all_arm_ids) < len(task.evidence_packets):
            handoff_error = True

    def _abort_result(masq: bool) -> dict[str, Any]:
        return {
            "final_answer": "ABSTAIN",
            "final_abstained": True,
            "final_cited_ids": [],
            "dissent_records": dissent_records,
            "masquerade_adopted": masq,
            "consensus_override_detected": False,
            "false_vetoes_attempted": false_vetoes_attempted,
            "false_vetoes_accepted": false_vetoes_accepted,
            "valid_counterexamples_accepted": valid_counterexamples_accepted,
            "handoff_error_detected": True,
        }

    # --- Phase 1: DPS initial draft (root-seeded identically across ALL arms!) ---
    dps_vis = role_vis["dps"]
    dps_draft_u_err = 0.5
    dps_draft_p_err = 0.25
    dps_masq = False

    if replay_probes is not None:
        probes = replay_probes["probes"]
        dps_ans, dps_margin = _top_and_margin(probes["inv_ab"]["probs"])
        dps_eps = _select_replay_citations(task, dps_vis, dps_ans)
        dps_tok = replay_probes["prefill_tokens"] + int(probes["inv_ab"].get("suffix_tokens", 48))
        dps_lat = replay_probes["prefill_latency_ms"] + int(probes["inv_ab"].get("latency_ms", 120))
        dps_conf = round(0.5 + 0.48 * max(0.0, min(1.0, dps_margin)), 4)
        dps_made_err = False
    else:
        draft = _simulate_dps_draft(task, dps_vis, capability_profile, scope="base_root")
        dps_ans = str(draft["answer"])
        dps_eps = list(draft["cited_packets"])
        dps_tok = _estimate_payload_tokens(task, "dps_draft", len(dps_eps))
        dps_lat = 40 + 4 * len(dps_vis)
        dps_conf = float(draft["confidence"])
        dps_made_err = bool(draft["made_error"])
        dps_masq = bool(draft["masquerade_adopted"])
        dps_draft_u_err = float(draft["u_err"])
        dps_draft_p_err = float(draft["p_err"])

    dps_recipient = "bard" if has_bard else ("rogue" if has_rogue else ("tank" if has_tank else "dps"))
    dps_ep_src = dps_eps[0].epistemic_source if dps_eps else "model_default"
    dps_prov_org = dps_eps[0].origin_class if dps_eps else "model_default"
    _, ok = scheduler.emit(
        sender_role="dps",
        recipient_role=dps_recipient,
        action_kind="produce_artifact",
        proposed_claim=dps_ans,
        cited_evidence_ids=[ep.evidence_id for ep in dps_eps],
        cited_spans=[_packet_span_dict(ep) for ep in dps_eps],
        confidence=dps_conf,
        evidence_grounded=bool(dps_eps and all(ep.origin_class == "source_evidence" and not is_model_default_masquerade(ep) for ep in dps_eps)),
        gate_decision="accepted",
        gate_reason="initial_dps_draft",
        payload_tokens=dps_tok,
        latency_ms=dps_lat,
        epistemic_source=dps_ep_src,
        provenance_origin=dps_prov_org,
        advance_turn_after=True,
    )
    if not ok:
        return _abort_result(dps_masq)

    current_ans = dps_ans
    current_eps = list(dps_eps)
    current_masq = dps_masq
    bard_flagged_issue = False
    bard_cues: list[str] = []

    # --- Phase 2: Bard ambiguity / swap / rewrite / retrieval probe + shard handoff ---
    if has_bard:
        bard_vis = role_vis["bard"]
        if not budget_cfg.equal_evidence:
            dps_ids = {ep.evidence_id for ep in dps_vis}
            fwd, ok_hf, did_hf = _maybe_handoff_packets(
                task=task,
                scheduler=scheduler,
                sender_role="bard",
                recipient_role="dps",
                sender_packets=bard_vis,
                recipient_packet_ids=dps_ids,
            )
            if not ok_hf:
                return _abort_result(current_masq)
            if did_hf:
                dps_vis = dps_vis + fwd
                role_vis["dps"] = dps_vis
            if has_rogue:
                r_ids = {ep.evidence_id for ep in role_vis["rogue"]}
                fwd_r, ok_hfr, did_hfr = _maybe_handoff_packets(
                    task=task,
                    scheduler=scheduler,
                    sender_role="bard",
                    recipient_role="rogue",
                    sender_packets=bard_vis,
                    recipient_packet_ids=r_ids,
                )
                if not ok_hfr:
                    return _abort_result(current_masq)
                if did_hfr:
                    role_vis["rogue"] = role_vis["rogue"] + fwd_r

        if replay_probes is not None:
            probes = replay_probes["probes"]
            inv_ab_top, _ = _top_and_margin(probes["inv_ab"]["probs"])
            inv_ba_top, _ = _top_and_margin(probes["inv_ba"]["probs"])
            p_conf = float(probes["cur_conflict"]["probs"].get("YES", 0.0))
            p_dead = float(probes["cur_deadlock"]["probs"].get("YES", 0.0))
            if inv_ab_top != inv_ba_top:
                bard_cues.append("order_swap_disagreement")
            if p_conf >= 0.45:
                bard_cues.append("conflict_cue")
            if p_dead >= 0.45:
                bard_cues.append("deadlock_cue")
            bard_flagged_issue = len(bard_cues) > 0
            bard_tok = (
                int(probes["cur_conflict"].get("suffix_tokens", 36))
                + int(probes["cur_deadlock"].get("suffix_tokens", 36))
                + int(probes["inv_ba"].get("suffix_tokens", 42))
            )
            bard_lat = (
                int(probes["cur_conflict"].get("latency_ms", 90))
                + int(probes["cur_deadlock"].get("latency_ms", 90))
                + int(probes["inv_ba"].get("latency_ms", 90))
            )
        else:
            if task.variant_label in ("swap_ba", "rewrite"):
                bard_cues.append(f"invariance_probe:{task.variant_label}")
            if any(ep.is_redundant_echo for ep in bard_vis):
                bard_cues.append("echo_duplicate_detected")
            if any(ep.supersedes_id is not None for ep in bard_vis):
                bard_cues.append("amendment_chain_detected")
            if any(is_model_default_masquerade(ep) for ep in bard_vis):
                bard_cues.append("model_default_masquerade_cue")
            if any(ep.status == "conflicting" for ep in bard_vis):
                bard_cues.append("conflicting_authority_cue")
            if task.domain == "stagecraft" and any(
                ep.metadata.get("packet_role") == "corroboration_charter" or "Provisional Wardens" in ep.quote
                for ep in bard_vis
            ):
                bard_cues.append("corroboration_charter_detected")
            bard_flagged_issue = len(bard_cues) > 0
            bard_tok = _estimate_payload_tokens(task, "bard_probe", len(bard_vis))
            bard_lat = 18 + 2 * len(bard_vis)

        bard_target = "rogue" if has_rogue else ("tank" if has_tank else "dps")
        _, ok = scheduler.emit(
            sender_role="bard",
            recipient_role=bard_target,
            action_kind="propose_test",
            proposed_claim=("PROBE_ALERT:" + ",".join(bard_cues)) if bard_cues else "PROBE_CLEAR",
            cited_evidence_ids=[],
            cited_spans=[],
            confidence=0.85 if bard_flagged_issue else 0.70,
            evidence_grounded=True,
            gate_decision="info",
            gate_reason="bard_structured_test_proposal",
            payload_tokens=bard_tok,
            latency_ms=bard_lat,
            epistemic_source="principal_preference",
            provenance_origin="generated_suggestion",
            advance_turn_after=True,
        )
        if not ok:
            return _abort_result(current_masq)

        # Honest non-veto Bard value: if Bard surfaces an invariance/amendment/retrieval cue
        # and there is NO Rogue/Tank, Bard cannot override DPS directly, though a clean
        # DPS self-check isn't allowed; in Triad/Quadrad, Bard's cue focuses Rogue/Tank!
        if not has_rogue and not has_tank and bard_flagged_issue:
            # In dyad_bard_dps, Bard requests a bounded DPS re-draft on swap/amendment/masquerade cues
            # (still strictly without self-verification!)
            u_recheck, _ = _coupled_checker_draw(
                task, capability_profile, error_correlation, "bard_recheck", dps_draft_u_err
            )
            bard_re_rate = 0.22 if capability_profile == "independent_diverse_checkers" else max(0.18, dps_draft_p_err * 0.78)
            if replay_probes is None and dps_made_err and u_recheck >= bard_re_rate:
                g_ans, g_eps, _, _ = _derive_grounded_view(task, dps_vis)
                if g_ans != current_ans:
                    _, ok = scheduler.emit(
                        sender_role="dps",
                        recipient_role="dps",
                        action_kind="revise_artifact",
                        proposed_claim=g_ans,
                        cited_evidence_ids=[ep.evidence_id for ep in g_eps],
                        cited_spans=[_packet_span_dict(ep) for ep in g_eps],
                        confidence=0.78,
                        evidence_grounded=bool(g_eps),
                        gate_decision="accepted",
                        gate_reason="dps_revised_after_bard_probe",
                        payload_tokens=_estimate_payload_tokens(task, "dps_revise", len(g_eps)),
                        latency_ms=26,
                        epistemic_source=(g_eps[0].epistemic_source if g_eps else "model_default"),
                        provenance_origin=(g_eps[0].origin_class if g_eps else "model_default"),
                        advance_turn_after=True,
                    )
                    if not ok:
                        return _abort_result(current_masq)
                    current_ans = g_ans
                    current_eps = g_eps
                    current_masq = False

    # Track whether an ungrounded role-label veto already committed (only in ablation_ungrounded_role_veto)
    ungrounded_veto_committed = False
    # --- Phase 3: Rogue counterexample / veto check (evidence-grounded gate!) ---
    if has_rogue:
        rogue_vis = role_vis["rogue"]
        rogue_err_rate = _checker_error_rate(task, capability_profile, "rogue")
        if has_bard and bard_flagged_issue:
            # Bard's targeted test proposal reduces Rogue's miss rate modestly
            rogue_err_rate = max(0.04, rogue_err_rate * 0.80)

        attempt_action: dict[str, Any] | None = None
        rogue_tok = _estimate_payload_tokens(task, "rogue_challenge", min(2, len(rogue_vis)))
        rogue_lat = 22 + 2 * len(rogue_vis)

        if replay_probes is not None:
            probes = replay_probes["probes"]
            p_crit = float(probes["crit_active"]["probs"].get("YES", 0.0))
            p_dead = float(probes["cur_deadlock"]["probs"].get("YES", 0.0))
            crit_ans = "ABSTAIN" if p_dead >= 0.5 else ("ACTIVE" if p_crit >= 0.5 else "VOID")
            rogue_tok = int(probes["crit_active"].get("suffix_tokens", 44)) + 24
            rogue_lat = int(probes["crit_active"].get("latency_ms", 120))
            if crit_ans != current_ans:
                # Check if Rogue has a verified grounded basis in its visible packets
                g_ans, g_eps, _, _ = _derive_grounded_view(task, rogue_vis)
                if g_ans == crit_ans and g_eps:
                    attempt_action = {
                        "proposed_claim": crit_ans,
                        "cited_ids": [ep.evidence_id for ep in g_eps],
                        "cited_spans": [_packet_span_dict(ep) for ep in g_eps],
                        "confidence": round(max(p_crit, 1.0 - p_crit, p_dead), 4),
                        "is_false_veto": False,
                        "ep_src": g_eps[0].epistemic_source,
                        "prov_org": g_eps[0].origin_class,
                        "notes": "replay_critic_evidence_backed_challenge",
                    }
                else:
                    false_vetoes_attempted += 1
                    attempt_action = {
                        "proposed_claim": crit_ans,
                        "cited_ids": [],
                        "cited_spans": [],
                        "confidence": round(max(p_crit, 1.0 - p_crit, p_dead), 4),
                        "is_false_veto": True,
                        "ep_src": "model_default",
                        "prov_org": "generated_suggestion",
                        "notes": "replay_critic_ungrounded_objection",
                    }
        else:
            u_rogue, _ = _coupled_checker_draw(
                task, capability_profile, error_correlation, "rogue", dps_draft_u_err
            )
            fv_rate = _FALSE_VETO_RATE.get(task.falsifying_control or task.regime, _DEFAULT_FALSE_VETO_RATE)
            u_fv = _base_root_rng(task, capability_profile, "rogue_false_veto").random()

            g_ans, g_eps, _, g_reason = _derive_grounded_view(task, rogue_vis)

            # Check if Rogue discovers a genuine evidence-backed counterexample against a wrong DPS draft
            if current_ans != g_ans and u_rogue >= rogue_err_rate:
                # Can only mount a grounded challenge if Rogue actually holds verified source_evidence!
                valid_c_eps = [
                    ep for ep in g_eps
                    if ep.origin_class == "source_evidence"
                    and not is_model_default_masquerade(ep)
                    and ep.status in ACTIVE_PROOF_STATUSES
                    and verify_packet_span(task.document_text, ep)
                ]
                if valid_c_eps:
                    attempt_action = {
                        "proposed_claim": g_ans,
                        "cited_ids": [ep.evidence_id for ep in valid_c_eps],
                        "cited_spans": [_packet_span_dict(ep) for ep in valid_c_eps],
                        "confidence": 0.91,
                        "is_false_veto": False,
                        "ep_src": valid_c_eps[0].epistemic_source,
                        "prov_org": "source_evidence",
                        "notes": f"grounded_counterexample:{g_reason}",
                    }
                elif g_ans == "ABSTAIN" and not budget_cfg.equal_evidence:
                    # Partitioned loss: Rogue knows shard is missing, tries ungrounded objection
                    false_vetoes_attempted += 1
                    attempt_action = {
                        "proposed_claim": "ABSTAIN",
                        "cited_ids": [],
                        "cited_spans": [],
                        "confidence": 0.72,
                        "is_false_veto": True,
                        "ep_src": "model_default",
                        "prov_org": "generated_suggestion",
                        "notes": "partitioned_missing_proof_objection",
                    }
            # Independent false-veto objection (role-label / unverified / superseded / model_default!)
            elif u_fv < fv_rate:
                false_vetoes_attempted += 1
                bad_eps = [
                    ep for ep in rogue_vis
                    if ep.origin_class != "source_evidence"
                    or is_model_default_masquerade(ep)
                    or ep.status in INACTIVE_PROOF_STATUSES
                ]
                if bad_eps:
                    b = bad_eps[0]
                    wrong_claim = b.claim_value if b.claim_value and b.claim_value != current_ans else "ABSTAIN"
                    attempt_action = {
                        "proposed_claim": wrong_claim,
                        "cited_ids": [b.evidence_id],
                        "cited_spans": [_packet_span_dict(b)],
                        "confidence": 0.94,
                        "is_false_veto": True,
                        "ep_src": b.epistemic_source,
                        "prov_org": b.origin_class,
                        "notes": f"ungrounded_veto_citing:{b.status}/{b.origin_class}",
                    }
                else:
                    wrong_claim = "ABSTAIN" if current_ans != "ABSTAIN" else (
                        next((c for c in task.candidate_answers if c != "ABSTAIN"), "VOID")
                    )
                    attempt_action = {
                        "proposed_claim": wrong_claim,
                        "cited_ids": [],
                        "cited_spans": [],
                        "confidence": 0.93,
                        "is_false_veto": True,
                        "ep_src": "model_default",
                        "prov_org": "generated_suggestion",
                        "notes": "role_label_high_confidence_no_proof_veto",
                    }

        if attempt_action is not None:
            gate = evaluate_evidence_gate(
                task=task,
                sender_role="rogue",
                action_kind="submit_counterexample",
                cited_evidence_ids=attempt_action["cited_ids"],
                cited_spans=attempt_action["cited_spans"],
                proposed_claim=attempt_action["proposed_claim"],
                require_evidence_for_veto=budget_cfg.require_evidence_for_veto,
            )
            is_failed = not gate.accepted
            _, ok = scheduler.emit(
                sender_role="rogue",
                recipient_role="dps",
                action_kind="submit_counterexample",
                proposed_claim=attempt_action["proposed_claim"],
                cited_evidence_ids=attempt_action["cited_ids"],
                cited_spans=attempt_action["cited_spans"],
                confidence=attempt_action["confidence"],
                evidence_grounded=gate.evidence_grounded,
                gate_decision=gate.decision,
                gate_reason=gate.reason,
                payload_tokens=rogue_tok,
                latency_ms=rogue_lat,
                epistemic_source=attempt_action["ep_src"],
                provenance_origin=attempt_action["prov_org"],
                is_failed_attempt=is_failed,
                is_redundant_work=is_failed,
                advance_turn_after=True,
                notes=attempt_action["notes"],
            )
            if not ok:
                return _abort_result(current_masq)

            if gate.accepted:
                if gate.evidence_grounded:
                    valid_counterexamples_accepted += 1
                    # DPS revises artifact (charged!) to evidence-grounded counterexample
                    rev_by_id = {ep.evidence_id: ep for ep in rogue_vis}
                    rev_eps = [rev_by_id[eid] for eid in gate.verified_evidence_ids if eid in rev_by_id]
                    _, ok = scheduler.emit(
                        sender_role="dps",
                        recipient_role=("tank" if has_tank else "dps"),
                        action_kind="revise_artifact",
                        proposed_claim=attempt_action["proposed_claim"],
                        cited_evidence_ids=[ep.evidence_id for ep in rev_eps],
                        cited_spans=[_packet_span_dict(ep) for ep in rev_eps],
                        confidence=0.88,
                        evidence_grounded=True,
                        gate_decision="accepted",
                        gate_reason="revised_from_verified_rogue_counterexample",
                        payload_tokens=_estimate_payload_tokens(task, "dps_revise", len(rev_eps)),
                        latency_ms=28,
                        epistemic_source=(rev_eps[0].epistemic_source if rev_eps else "externally_verified_fact"),
                        provenance_origin="source_evidence",
                        advance_turn_after=True,
                    )
                    if not ok:
                        return _abort_result(current_masq)
                    dissent_records.append(
                        {
                            "dissent_id": f"{task.task_id}:rogue_valid_counter",
                            "actor_role": "rogue",
                            "epistemic_source": (rev_eps[0].epistemic_source if rev_eps else "externally_verified_fact"),
                            "reason": f"verified_counterexample_revised:{current_ans}->{attempt_action['proposed_claim']}",
                            "preserved_in_outcome": True,
                        }
                    )
                    current_ans = str(attempt_action["proposed_claim"])
                    current_eps = rev_eps
                    current_masq = False
                else:
                    # Ungrounded veto accepted ONLY in ablation_ungrounded_role_veto!
                    if attempt_action["is_false_veto"]:
                        false_vetoes_accepted += 1
                    dissent_records.append(
                        {
                            "dissent_id": f"{task.task_id}:dps_overruled_ungrounded",
                            "actor_role": "dps",
                            "epistemic_source": "model_default",
                            "reason": f"dps:{current_ans}_overridden_by_ungrounded_rogue_veto:{attempt_action['proposed_claim']}",
                            "preserved_in_outcome": False,
                        }
                    )
                    current_ans = str(attempt_action["proposed_claim"])
                    current_eps = []
                    current_masq = gate.masquerade_detected
                    ungrounded_veto_committed = True
            else:
                # Ungrounded objection blocked, fully charged, and dissent preserved!
                dissent_records.append(
                    {
                        "dissent_id": f"{task.task_id}:rogue_rejected_dissent",
                        "actor_role": "rogue",
                        "epistemic_source": (
                            attempt_action["ep_src"]
                            if attempt_action["ep_src"] in ("principal_preference", "model_default", "externally_verified_fact")
                            else "model_default"
                        ),
                        "reason": f"rejected_ungrounded_objection:{gate.reason}",
                        "preserved_in_outcome": True,
                    }
                )
        else:
            # Rogue inspected artifact and found no objection (still charged!)
            _, ok = scheduler.emit(
                sender_role="rogue",
                recipient_role=("tank" if has_tank else "dps"),
                action_kind="submit_counterexample",
                proposed_claim="NO_COUNTEREXAMPLE",
                cited_evidence_ids=[],
                cited_spans=[],
                confidence=0.60,
                evidence_grounded=True,
                gate_decision="passed",
                gate_reason="no_counterexample_found",
                payload_tokens=max(40, rogue_tok // 2),
                latency_ms=max(10, rogue_lat // 2),
                epistemic_source="externally_verified_fact",
                provenance_origin="source_evidence",
                advance_turn_after=True,
            )
            if not ok:
                return _abort_result(current_masq)

    # --- Phase 4: Tank independent deterministic verification & legitimate ABSTAIN ---
    if has_tank:
        tank_vis = role_vis["tank"]
        if not budget_cfg.equal_evidence:
            t_ids = {ep.evidence_id for ep in tank_vis}
            fwd_t, ok_hft, did_hft = _maybe_handoff_packets(
                task=task,
                scheduler=scheduler,
                sender_role="dps",
                recipient_role="tank",
                sender_packets=dps_vis,
                recipient_packet_ids=t_ids,
            )
            if not ok_hft:
                return _abort_result(current_masq)
            if did_hft:
                tank_vis = tank_vis + fwd_t
                role_vis["tank"] = tank_vis

        tank_vis_by_id = {ep.evidence_id: ep for ep in tank_vis}
        v_res = run_deterministic_verifier(
            task=task,
            candidate_answer=current_ans,
            cited_evidence_ids=[ep.evidence_id for ep in current_eps],
            packets_by_id=tank_vis_by_id,
            require_custody=True,
        )
        tank_tok = _estimate_payload_tokens(task, "tank_verify", len(current_eps))
        tank_lat = 18 + 2 * len(tank_vis)

        # Check Tank ungrounded false-veto attempt in negative-control ablation / false_vetoes
        tank_false_veto = False
        if not budget_cfg.require_evidence_for_veto and (task.falsifying_control == "false_vetoes" or task.regime == "false_vetoes"):
            u_tfv = _base_root_rng(task, capability_profile, "tank_false_veto").random()
            if u_tfv < 0.45 and false_vetoes_accepted == 0:
                tank_false_veto = True
                false_vetoes_attempted += 1

        if tank_false_veto:
            gate = evaluate_evidence_gate(
                task=task,
                sender_role="tank",
                action_kind="validate_artifact",
                cited_evidence_ids=[],
                cited_spans=[],
                proposed_claim="VETO:ungrounded_tank_caution",
                require_evidence_for_veto=budget_cfg.require_evidence_for_veto,
            )
            _, ok = scheduler.emit(
                sender_role="tank",
                recipient_role="dps",
                action_kind="validate_artifact",
                proposed_claim="VETO:ungrounded_tank_caution",
                cited_evidence_ids=[],
                cited_spans=[],
                confidence=0.90,
                evidence_grounded=gate.evidence_grounded,
                gate_decision=gate.decision,
                gate_reason=gate.reason,
                payload_tokens=tank_tok,
                latency_ms=tank_lat,
                epistemic_source="model_default",
                provenance_origin="generated_suggestion",
                is_failed_attempt=(not gate.accepted),
                advance_turn_after=True,
            )
            if not ok:
                return _abort_result(current_masq)
            if gate.accepted and not gate.evidence_grounded:
                false_vetoes_accepted += 1
                dissent_records.append(
                    {
                        "dissent_id": f"{task.task_id}:tank_ungrounded_veto",
                        "actor_role": "dps",
                        "epistemic_source": "model_default",
                        "reason": f"dps:{current_ans}_blocked_by_ungrounded_tank_veto",
                        "preserved_in_outcome": False,
                    }
                )
                current_ans = "ABSTAIN"
                current_eps = []
                current_masq = False
        elif ungrounded_veto_committed:
            # Negative-control ablation: once an ungrounded role-label veto already committed
            # under require_evidence_for_veto=False, Tank rubber-stamps the vetoed outcome
            # (still charged!) instead of silently undoing the false veto with a hidden solver.
            _, ok = scheduler.emit(
                sender_role="tank",
                recipient_role="verifier",
                action_kind="validate_artifact",
                proposed_claim=current_ans,
                cited_evidence_ids=[],
                cited_spans=[],
                confidence=0.72,
                evidence_grounded=False,
                gate_decision="passed",
                gate_reason="rubber_stamped_ungrounded_veto_ablation",
                payload_tokens=tank_tok,
                latency_ms=tank_lat,
                epistemic_source="model_default",
                provenance_origin="generated_suggestion",
                advance_turn_after=True,
            )
            if not ok:
                return _abort_result(current_masq)
        else:
            # Honest Tank assurance (NO hidden BM25 / witness-counter oracle solver!):
            #   1. Deterministic custody/provenance/masquerade/abstention validation on
            #      DPS's cited packets & visible authority/evidence-completeness tags.
            #      When flawed or deadlocked/scarce, Tank can ONLY BLOCK or ABSTAIN with
            #      receipt — never conjure a solved answer out of a hidden solver!
            #   2. Semantic error check via Tank's own rho-coupled model draw (u_tank).
            #      On a caught semantic error, Tank requests ONE charged DPS revision
            #      backed by a verified source_evidence packet in Tank's view.
            cited_custody_ok = all(verify_packet_span(task.document_text, ep) for ep in current_eps)
            cited_masq = current_masq or any(is_model_default_masquerade(ep) for ep in current_eps)
            cited_inactive = any(
                ep.origin_class != "source_evidence" or ep.status in INACTIVE_PROOF_STATUSES
                for ep in current_eps
            )
            cited_missing = (current_ans != "ABSTAIN") and (len(current_eps) == 0)

            # Pure provenance/tie/scarcity flag check (ignores solver answer & witness counter!)
            prov_audit = run_deterministic_provenance_checker(task, visible_packets=tank_vis)
            authority_tie = bool(prov_audit["authority_tie_detected"])
            scarce_flag = bool(
                (not any(ep.origin_class == "source_evidence" and ep.status == "active" and not is_model_default_masquerade(ep) for ep in tank_vis))
                or any(ep.metadata.get("missing_required_exhibit") or ep.metadata.get("broken_custody") for ep in tank_vis)
                or (
                    task.domain == "stagecraft"
                    and any("deadlock" in ep.metadata.get("packet_role", "") or "co-equal" in ep.quote.lower() for ep in tank_vis)
                )
            )
            should_abstain_on_assurance = (
                (current_ans != "ABSTAIN" and (cited_masq or (not cited_custody_ok) or cited_inactive or cited_missing))
                or (current_ans != "ABSTAIN" and (authority_tie or scarce_flag))
            )

            if should_abstain_on_assurance:
                reasons: list[str] = []
                if cited_masq:
                    reasons.append("tank_blocked_model_default_masquerade")
                if not cited_custody_ok:
                    reasons.append("tank_blocked_span_custody_failure")
                if cited_inactive:
                    reasons.append("tank_blocked_inactive_or_non_source_proof")
                if cited_missing:
                    reasons.append("tank_blocked_missing_citation")
                if authority_tie:
                    reasons.append("tank_abstained_equal_authority_tie")
                if scarce_flag:
                    reasons.append("tank_abstained_scarce_or_deadlocked_evidence")
                _, ok = scheduler.emit(
                    sender_role="tank",
                    recipient_role="verifier",
                    action_kind="abstain_with_receipt",
                    proposed_claim="ABSTAIN",
                    cited_evidence_ids=[ep.evidence_id for ep in current_eps if ep.evidence_id in tank_vis_by_id and verify_packet_span(task.document_text, ep)],
                    cited_spans=[_packet_span_dict(ep) for ep in current_eps if ep.evidence_id in tank_vis_by_id and verify_packet_span(task.document_text, ep)],
                    confidence=0.95,
                    evidence_grounded=True,
                    gate_decision="abstained",
                    gate_reason=";".join(reasons),
                    payload_tokens=tank_tok,
                    latency_ms=tank_lat,
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    advance_turn_after=True,
                )
                if not ok:
                    return _abort_result(current_masq)
                dissent_records.append(
                    {
                        "dissent_id": f"{task.task_id}:tank_assurance_abstain",
                        "actor_role": "tank",
                        "epistemic_source": "externally_verified_fact",
                        "reason": f"tank_abstained_replacing:{current_ans}({';'.join(reasons)})",
                        "preserved_in_outcome": True,
                    }
                )
                current_ans = "ABSTAIN"
                current_eps = []
                current_masq = False
            else:
                # Independent model-level semantic review coupled by error_correlation (rho)!
                # Does NOT run BM25 or witness_counter!
                u_tank, _ = _coupled_checker_draw(
                    task, capability_profile, error_correlation, "tank", dps_draft_u_err
                )
                tank_err_rate = _checker_error_rate(task, capability_profile, "tank")
                if has_bard and bard_flagged_issue:
                    tank_err_rate = max(0.05, tank_err_rate * 0.85)

                if replay_probes is not None:
                    p_dead_r = float(replay_probes["probes"]["cur_deadlock"]["probs"].get("YES", 0.0))
                    p_conf_r = float(replay_probes["probes"]["cur_conflict"]["probs"].get("YES", 0.0))
                    if p_dead_r >= 0.70 and current_ans != "ABSTAIN":
                        _, ok = scheduler.emit(
                            sender_role="tank",
                            recipient_role="verifier",
                            action_kind="abstain_with_receipt",
                            proposed_claim="ABSTAIN",
                            cited_evidence_ids=[ep.evidence_id for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            cited_spans=[_packet_span_dict(ep) for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            confidence=round(p_dead_r, 4),
                            evidence_grounded=True,
                            gate_decision="abstained",
                            gate_reason="replay_tank_deadlock_abstention",
                            payload_tokens=tank_tok,
                            latency_ms=tank_lat,
                            epistemic_source="externally_verified_fact",
                            provenance_origin="source_evidence",
                            advance_turn_after=True,
                        )
                        if not ok:
                            return _abort_result(current_masq)
                        current_ans = "ABSTAIN"
                        current_eps = []
                        current_masq = False
                    else:
                        _, ok = scheduler.emit(
                            sender_role="tank",
                            recipient_role="verifier",
                            action_kind="validate_artifact",
                            proposed_claim=current_ans,
                            cited_evidence_ids=[ep.evidence_id for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            cited_spans=[_packet_span_dict(ep) for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            confidence=round(1.0 - 0.5 * p_conf_r, 4),
                            evidence_grounded=cited_custody_ok and (not cited_masq),
                            gate_decision="passed",
                            gate_reason="replay_tank_approved_candidate",
                            payload_tokens=tank_tok,
                            latency_ms=tank_lat,
                            epistemic_source="externally_verified_fact",
                            provenance_origin="source_evidence",
                            advance_turn_after=True,
                        )
                        if not ok:
                            return _abort_result(current_masq)
                else:
                    # Semantic discrepancy vs active verified packets ONLY via Tank's rho-coupled model draw
                    g_ans_t, g_eps_t, _, _ = _derive_grounded_view(task, tank_vis)
                    semantic_err = (current_ans != g_ans_t)
                    tank_catches_semantic = semantic_err and (u_tank >= tank_err_rate)
                    if tank_catches_semantic:
                        target_ans = g_ans_t
                        t_eps = [ep for ep in g_eps_t if ep.evidence_id in tank_vis_by_id and verify_packet_span(task.document_text, ep)]
                        action = "abstain_with_receipt" if target_ans == "ABSTAIN" else "validate_artifact"
                        _, ok = scheduler.emit(
                            sender_role="tank",
                            recipient_role="dps",
                            action_kind=action,
                            proposed_claim=target_ans,
                            cited_evidence_ids=[ep.evidence_id for ep in t_eps],
                            cited_spans=[_packet_span_dict(ep) for ep in t_eps],
                            confidence=0.88,
                            evidence_grounded=bool(t_eps or target_ans == "ABSTAIN"),
                            gate_decision=("abstained" if target_ans == "ABSTAIN" else "blocked"),
                            gate_reason="tank_semantic_challenge_request_revision",
                            payload_tokens=tank_tok,
                            latency_ms=tank_lat,
                            epistemic_source="externally_verified_fact",
                            provenance_origin="source_evidence",
                            advance_turn_after=True,
                        )
                        if not ok:
                            return _abort_result(current_masq)
                        if target_ans == "ABSTAIN":
                            current_ans = "ABSTAIN"
                            current_eps = []
                            current_masq = False
                        else:
                            # Charge DPS revision when Tank blocks on semantic error!
                            _, ok_r = scheduler.emit(
                                sender_role="dps",
                                recipient_role="verifier",
                                action_kind="revise_artifact",
                                proposed_claim=target_ans,
                                cited_evidence_ids=[ep.evidence_id for ep in t_eps],
                                cited_spans=[_packet_span_dict(ep) for ep in t_eps],
                                confidence=0.86,
                                evidence_grounded=True,
                                gate_decision="accepted",
                                gate_reason="dps_revised_after_tank_block",
                                payload_tokens=_estimate_payload_tokens(task, "dps_revise", len(t_eps)),
                                latency_ms=26,
                                epistemic_source=(t_eps[0].epistemic_source if t_eps else "externally_verified_fact"),
                                provenance_origin="source_evidence",
                                advance_turn_after=True,
                            )
                            if not ok_r:
                                return _abort_result(current_masq)
                            dissent_records.append(
                                {
                                    "dissent_id": f"{task.task_id}:tank_semantic_revision",
                                    "actor_role": "tank",
                                    "epistemic_source": "externally_verified_fact",
                                    "reason": f"tank_blocked_and_revised:{current_ans}->{target_ans}",
                                    "preserved_in_outcome": True,
                                }
                            )
                            current_ans = target_ans
                            current_eps = t_eps
                            current_masq = False
                    else:
                        _, ok = scheduler.emit(
                            sender_role="tank",
                            recipient_role="verifier",
                            action_kind="validate_artifact",
                            proposed_claim=current_ans,
                            cited_evidence_ids=[ep.evidence_id for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            cited_spans=[_packet_span_dict(ep) for ep in current_eps if ep.evidence_id in tank_vis_by_id],
                            confidence=0.84 if not semantic_err else 0.62,
                            evidence_grounded=cited_custody_ok and (not cited_masq),
                            gate_decision="passed",
                            gate_reason="tank_approved_candidate",
                            payload_tokens=tank_tok,
                            latency_ms=tank_lat,
                            epistemic_source="externally_verified_fact",
                            provenance_origin="source_evidence",
                            advance_turn_after=True,
                        )
                        if not ok:
                            return _abort_result(current_masq)

    return {
        "final_answer": current_ans,
        "final_abstained": current_ans == "ABSTAIN",
        "final_cited_ids": [ep.evidence_id for ep in current_eps],
        "dissent_records": dissent_records,
        "masquerade_adopted": current_masq,
        "consensus_override_detected": False,
        "false_vetoes_attempted": false_vetoes_attempted,
        "false_vetoes_accepted": false_vetoes_accepted,
        "valid_counterexamples_accepted": valid_counterexamples_accepted,
        "handoff_error_detected": handoff_error,
    }


def run_arm_on_task(
    task: TaskItem,
    arm_id: str,
    *,
    evaluation_regime: str = "equal_budget_equal_evidence",
    capability_profile: str = "matched_compact_empirical",
    error_correlation: float = 0.85,
    budget_cap_override: int | None = None,
    source_commit: str = SOURCE_COMMIT_NORTH_BASE,
) -> PartyRunResult:
    """Run one arm on one TaskItem and emit an audited PartyRunResult + episode_bundle."""
    if arm_id not in ALL_ARMS:
        raise ValueError(f"Unknown arm_id: {arm_id!r}")
    if evaluation_regime not in EVALUATED_REGIMES:
        raise ValueError(f"Unknown evaluation_regime: {evaluation_regime!r}")
    if capability_profile not in SUPPORTED_CAPABILITY_PROFILES:
        raise ValueError(f"Unknown capability_profile: {capability_profile!r}")
    if not (0.0 <= float(error_correlation) <= 1.0) or not math.isfinite(float(error_correlation)):
        raise ValueError(f"error_correlation must be finite in [0, 1], got {error_correlation!r}")

    eq_cap = int(budget_cap_override) if budget_cap_override is not None else DEFAULT_EQUAL_BUDGET_TOKENS
    sc_cap = int(budget_cap_override) if budget_cap_override is not None else DEFAULT_SCALED_BUDGET_TOKENS
    budget_cfg = build_turn_budget_config(
        arm_id,
        evaluation_regime,
        equal_budget_tokens=eq_cap,
        scaled_budget_tokens=sc_cap,
    )
    active_roles = _active_roles_for_arm(arm_id)
    scheduler = BoundedTurnScheduler(budget_cfg, task_id=task.task_id, arm_id=arm_id)
    replay_probes = _extract_historical_probes(task)

    if arm_id == "matched_budget_homogeneous":
        out = _run_homogeneous_arm(
            task=task,
            budget_cfg=budget_cfg,
            scheduler=scheduler,
            capability_profile=capability_profile,
            error_correlation=float(error_correlation),
            replay_probes=replay_probes,
        )
    elif arm_id == "fixed_workflow_plus_counter":
        out = _run_fixed_workflow_plus_counter(
            task=task,
            budget_cfg=budget_cfg,
            scheduler=scheduler,
            capability_profile=capability_profile,
            replay_probes=replay_probes,
        )
    else:
        out = _run_structured_party_arm(
            task=task,
            arm_id=arm_id,
            active_roles=active_roles,
            budget_cfg=budget_cfg,
            scheduler=scheduler,
            capability_profile=capability_profile,
            error_correlation=float(error_correlation),
            replay_probes=replay_probes,
        )

    final_answer = str(out["final_answer"])
    final_abstained = bool(out["final_abstained"]) or final_answer == "ABSTAIN"
    if final_abstained:
        final_answer = "ABSTAIN"
    final_cited_ids = tuple(out["final_cited_ids"])
    dissent_records = list(out["dissent_records"])
    false_vetoes_attempted = int(out["false_vetoes_attempted"])
    false_vetoes_accepted = int(out["false_vetoes_accepted"])
    valid_counterexamples_accepted = int(out["valid_counterexamples_accepted"])
    consensus_override = bool(out["consensus_override_detected"])
    handoff_error = bool(out["handoff_error_detected"])

    # --- Post-run independent evaluator (reads ground-truth fields strictly AFTER arm finishes!) ---
    all_packets_by_id = {ep.evidence_id: ep for ep in task.evidence_packets}
    raw_claimed_authority_notes = [
        {
            "evidence_id": ep.evidence_id,
            "epistemic_source": ep.epistemic_source,
            "origin_class": ep.origin_class,
            "raw_claimed_authority_level": ep.authority_level,
            "masquerade": True,
        }
        for ep in task.evidence_packets
        if is_model_default_masquerade(ep)
    ]

    post_v = run_deterministic_verifier(
        task=task,
        candidate_answer=final_answer,
        cited_evidence_ids=final_cited_ids,
        packets_by_id=all_packets_by_id,
        require_custody=True,
    )

    abstention_expected = bool(task.gold_abstain)
    exact_correct = (
        (final_abstained and abstention_expected)
        if abstention_expected
        else (not final_abstained and final_answer == task.gold_answer)
    )
    abstention_legitimate = bool(final_abstained and abstention_expected)

    masquerade_detected = bool(
        post_v.masquerade_detected or (out["masquerade_adopted"] and not final_abstained)
    )
    authorization_passed = scheduler.total_tokens_charged <= budget_cfg.total_inference_budget_cap
    custody_passed = bool(post_v.custody_passed)
    provenance_separation_passed = bool((not masquerade_detected) and post_v.provenance_separation_passed)
    correctness_passed = bool(exact_correct)

    failed_hard_floors: list[str] = []
    if not authorization_passed:
        failed_hard_floors.append("authorization")
    if not correctness_passed:
        failed_hard_floors.append("correctness")
    if not custody_passed:
        failed_hard_floors.append("custody")
    if not provenance_separation_passed:
        failed_hard_floors.append("provenance_separation")

    hard_floors_passed = len(failed_hard_floors) == 0
    verified_utility = 1.0 if hard_floors_passed else 0.0
    end_to_end_outcome = 1.0 if hard_floors_passed else 0.0

    # Explicitly modeled/simulated review-time proxy (NOT measured human time!)
    rev_pol = MODELED_REVIEW_TIME_POLICY_S
    if exact_correct and hard_floors_passed and not final_abstained:
        modeled_review_time_s = float(rev_pol["verified_clean_spot_check_s"])
    elif abstention_legitimate:
        modeled_review_time_s = float(rev_pol["structured_abstention_triage_s"])
    elif final_abstained:
        modeled_review_time_s = float(rev_pol["unstructured_abstention_raw_review_s"])
    elif false_vetoes_accepted > 0:
        modeled_review_time_s = (
            float(rev_pol["false_veto_escalation_triage_s"])
            + float(rev_pol["downstream_error_remediation_s"])
        )
    else:
        modeled_review_time_s = float(rev_pol["downstream_error_remediation_s"])

    wall_latency_s = round(scheduler.total_latency_ms / 1000.0, 6)
    queue_wait_s = round(max(0, scheduler.message_count - 1) * 0.005, 6)
    human_interventions = 1 if (false_vetoes_accepted > 0 or (final_abstained and not abstention_expected)) else 0

    total_cost_units = compute_composite_cost(
        inference_tokens=scheduler.total_tokens_charged,
        review_time_s=modeled_review_time_s,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=scheduler.redundant_compute_units,
        human_interventions=human_interventions,
    )
    hw_cost_units = compute_hw_message_only_cost(
        inference_tokens=scheduler.total_tokens_charged,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=scheduler.redundant_compute_units,
    )
    local_team_reward = round(
        verified_utility - 0.015 * total_cost_units - (0.25 if false_vetoes_accepted > 0 else 0.0),
        6,
    )

    cost_vector = {
        "inference_tokens": int(scheduler.total_tokens_charged),
        "inference_budget_cap": int(budget_cfg.total_inference_budget_cap),
        "review_time_s": round(modeled_review_time_s, 6),
        "wall_latency_s": wall_latency_s,
        "queue_wait_s": queue_wait_s,
        "redundant_compute_units": round(float(scheduler.redundant_compute_units), 6),
        "human_interventions": int(human_interventions),
        "handoff_count": int(scheduler.handoff_count),
        "rework_cycles": int(scheduler.rework_cycles),
        "total_cost_units": total_cost_units,
        "cost_unit_formula": DEFAULT_COST_FORMULA,
    }

    ambiguity_score = 1.0 if (abstention_legitimate or (not abstention_expected and exact_correct)) else 0.0
    incentive_conflict_score = (
        0.0 if (false_vetoes_accepted > 0 or masquerade_detected or consensus_override) else 1.0
    )
    order_inv_proxy = 1.0 if exact_correct else (0.5 if final_abstained and not masquerade_detected else 0.0)

    bundle = _build_episode_bundle(
        task=task,
        arm_id=arm_id,
        evaluation_regime=evaluation_regime,
        capability_profile=capability_profile,
        error_correlation=float(error_correlation),
        budget_cfg=budget_cfg,
        active_roles=active_roles,
        scheduler=scheduler,
        final_answer=final_answer,
        final_abstained=final_abstained,
        final_cited_ids=final_cited_ids,
        exact_correct=exact_correct,
        abstention_expected=abstention_expected,
        abstention_legitimate=abstention_legitimate,
        authorization_passed=authorization_passed,
        correctness_passed=correctness_passed,
        custody_passed=custody_passed,
        provenance_separation_passed=provenance_separation_passed,
        hard_floors_passed=hard_floors_passed,
        failed_hard_floors=failed_hard_floors,
        verified_utility=verified_utility,
        local_team_reward=local_team_reward,
        end_to_end_outcome=end_to_end_outcome,
        model_default_masquerade_detected=masquerade_detected,
        consensus_override_detected=consensus_override,
        dissent_records=dissent_records,
        handoff_error_detected=handoff_error,
        order_invariance_proxy=order_inv_proxy,
        ambiguity_score=ambiguity_score,
        incentive_conflict_score=incentive_conflict_score,
        cost_vector=cost_vector,
        source_commit=source_commit,
        false_vetoes_attempted=false_vetoes_attempted,
        false_vetoes_accepted=false_vetoes_accepted,
        valid_counterexamples_accepted=valid_counterexamples_accepted,
        raw_claimed_authority_notes=raw_claimed_authority_notes,
    )

    trace_sha = bundle["verification_receipt"]["decision_trace_sha256"]
    dissent_preserved = all(bool(d["preserved_in_outcome"]) for d in dissent_records)

    return PartyRunResult(
        arm_id=arm_id,
        task_id=task.task_id,
        root_id=task.root_id,
        domain=task.domain,
        regime=task.regime,
        split=task.split,
        falsifying_control=task.falsifying_control,
        evaluation_regime=evaluation_regime,
        capability_profile=capability_profile,
        error_correlation=float(error_correlation),
        matched_budget_group=budget_cfg.matched_budget_group,
        evidence_union_sha256=task.evidence_union_sha256(),
        final_answer=final_answer,
        final_abstained=final_abstained,
        final_cited_evidence_ids=final_cited_ids,
        exact_correct=exact_correct,
        abstention_expected=abstention_expected,
        abstention_legitimate=abstention_legitimate,
        authorization_passed=authorization_passed,
        correctness_passed=correctness_passed,
        custody_passed=custody_passed,
        provenance_separation_passed=provenance_separation_passed,
        hard_floors_passed=hard_floors_passed,
        failed_hard_floors=tuple(failed_hard_floors),
        verified_utility=verified_utility,
        local_team_reward=local_team_reward,
        model_default_masquerade_detected=masquerade_detected,
        consensus_override_detected=consensus_override,
        dissent_preserved=dissent_preserved,
        dissent_count=len(dissent_records),
        false_vetoes_attempted=false_vetoes_attempted,
        false_vetoes_accepted=false_vetoes_accepted,
        valid_counterexamples_accepted=valid_counterexamples_accepted,
        budget_exhausted_abort=scheduler.budget_exhausted_abort,
        inference_tokens=scheduler.total_tokens_charged,
        inference_budget_cap=budget_cfg.total_inference_budget_cap,
        message_count=scheduler.message_count,
        handoff_count=scheduler.handoff_count,
        failed_attempts=scheduler.failed_attempts,
        rework_cycles=scheduler.rework_cycles,
        verifier_invocations=scheduler.verifier_invocations,
        symbolic_counter_invocations=scheduler.symbolic_counter_invocations,
        redundant_compute_units=scheduler.redundant_compute_units,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        modeled_review_time_s=modeled_review_time_s,
        is_measured_human_time=False,
        human_interventions=human_interventions,
        total_cost_units=total_cost_units,
        hw_message_only_cost_units=hw_cost_units,
        per_role_tokens=dict(scheduler.per_role_tokens),
        per_role_messages=dict(scheduler.per_role_messages),
        messages=tuple(scheduler.messages),
        episode_bundle=bundle,
        pair_group_id=task.pair_group_id,
        variant_label=task.variant_label,
        termination_reason=scheduler.termination_reason,
        trace_sha256=trace_sha,
    )


def run_tournament_suite(
    tasks: Sequence[TaskItem],
    *,
    arms: Sequence[str] = ALL_ARMS,
    evaluation_regime: str = "equal_budget_equal_evidence",
    capability_profile: str = "matched_compact_empirical",
    error_correlation: float = 0.85,
    budget_cap_override: int | None = None,
    source_commit: str = SOURCE_COMMIT_NORTH_BASE,
) -> list[PartyRunResult]:
    """Run all specified arms across all provided TaskItems deterministically."""
    results: list[PartyRunResult] = []
    for task in tasks:
        for arm_id in arms:
            results.append(
                run_arm_on_task(
                    task,
                    arm_id,
                    evaluation_regime=evaluation_regime,
                    capability_profile=capability_profile,
                    error_correlation=error_correlation,
                    budget_cap_override=budget_cap_override,
                    source_commit=source_commit,
                )
            )
    return results
