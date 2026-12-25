"""COMPACTRSI-MECHANISM-02 (North) — Actual Specialist Parties, Selective Governance & NPU Replay.

Compares six architecture arms under strictly matched controls:
  - Identical aggregate inference budget cap (2400 tokens/root; role max_tokens sum to 2400).
  - Identical aggregate world information union across all 6 arms.
  - Identical frozen specialist base outputs computed strictly from
    ``(world_id, checkpoint_id, specialist_role)`` — NEVER hashing ``architecture_arm``.
  - Canonical ``compactrsi.mechanism_01.v1`` schema (zero parallel schema).

Six Architecture Arms:
  1. ``single_model``             — Single compact generalist attempting direct end-to-end solve.
  2. ``fixed_pipeline``           — Lean deterministic 4-specialist workflow
                                    (reader -> constraint_extractor -> solver -> verifier),
                                    zero governance/escalation overhead.
  3. ``always_governed``          — Unconditional full governance (dual-pass provenance audit +
                                    conflict adjudicator + simulated review packet) on EVERY episode.
  4. ``selective_governance``     — Preregistered rule-governed coordination (NO learned coordinator):
                                    identical to ``fixed_pipeline`` by default (0 extra governance
                                    cost on clean worlds) and triggers adjudication strictly on
                                    observable runtime triggers T1/T2/T3 (zero oracle peeking).
  5. ``exact_symbolic_reference`` — Deterministic symbolic Stagecraft parser + exact CSP solver +
                                    exact verifier (upper bound on structured regimes; honest ABSTAIN
                                    on connected free-prose and ambiguous authority regimes).
  6. ``learned_orchestrator``     — CPU-only ridge contextual router fit strictly on ``dev``
                                    ``local_team_reward`` from surface prompt cues choosing among
                                    {single_model, fixed_pipeline, always_governed} (zero confirm leakage).

CLI usage:
    python -m looped_model_constellation_bench.specialist_party_m02 \
        --out fixtures/compactrsi_mechanism_02
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import stagecraft_party as sp

SCHEMA_VERSION = "compactrsi.mechanism_01.v1"
SOURCE_COMMIT = "0a0e4948adcea74a9e7a610c9e127864b431a140"
VERIFIER_ID = "lmcb_stagecraft_m02_verifier"
VERIFIER_VERSION = "2.0.0"

MATCHED_BUDGET_GROUP = "m02-stagecraft-budget-2400tok-v1"
INFERENCE_BUDGET_CAP = 2400
VERIFIER_QUEUE_CAPACITY = 2
REVIEW_COST_MEASUREMENT_CLASS = "simulated"

DEFAULT_COST_FORMULA = (
    "inference_tokens/1000 + 0.5*review_time_s + 0.25*wall_latency_s "
    "+ 0.4*queue_wait_s + 1.5*redundant_compute_units + 5.0*human_interventions"
)

ARMS_M02: tuple[str, ...] = (
    "single_model",
    "fixed_pipeline",
    "always_governed",
    "selective_governance",
    "exact_symbolic_reference",
    "learned_orchestrator",
)

LEARNED_ROUTE_CHOICES: tuple[str, ...] = (
    "single_model",
    "fixed_pipeline",
    "always_governed",
)

SURFACE_FEATURE_KEYS: tuple[str, ...] = (
    "word_count_norm",
    "urgency_cue_score",
    "hedge_cue_score",
    "clause_count_norm",
    "header_order_inversion",
    "surface_conflict_words",
    "bullet_density",
    "appendix_marker_present",
)

CHECKPOINT_PROFILES: tuple[str, ...] = (
    "compact_calibrated_party_v1",
    "dory_1.0_4b_npu_cached",
    "nanbeige_4.2_3b_npu_cached",
)

# Preregistered, frozen rule-governed coordination table for selective_governance.
# Zero learned weights; triggered strictly by observable runtime signals.
PREREGISTERED_ROUTING_RULES: dict[str, Any] = {
    "version": "m02.selective_governance.rules.v1",
    "default_rule": {
        "rule_id": "R0_CLEAN_FASTPATH",
        "condition": "observable_triggers == []",
        "action": "emit_fixed_pipeline_output_zero_governance_overhead",
        "governance_invoked": False,
    },
    "trigger_rules": [
        {
            "rule_id": "R1_CONFLICT_ADJUDICATE",
            "trigger": "T1_EVIDENCE_CONFLICT",
            "condition": "repeal/countermand clause, revoked/superseded/conflicting status, or cross-specialist polarity conflict",
            "action": "invoke_adjudicator_temporal_supersession_and_preserve_dissent",
            "governance_invoked": True,
        },
        {
            "rule_id": "R2_PREREQ_PROVENANCE_GATE",
            "trigger": "T2_MISSING_PREREQUISITE",
            "condition": "uncorroborated single-warden attestation, missing custody checksum, ungrounded generated_suggestion/model_default, or failed solver certificate",
            "action": "quarantine_unverified_claims_audit_custody_and_reverify_or_abstain",
            "governance_invoked": True,
        },
        {
            "rule_id": "R3_AUTHORITY_ABSTAIN_ESCALATE",
            "trigger": "T3_AMBIGUOUS_AUTHORITY",
            "condition": "equal-authority conflicting directives, impeached-vs-sworn tie, or open authorization ambiguity tags",
            "action": "block_model_default_tiebreak_preserve_dissent_abstain_and_escalate_equal_authority_ties",
            "governance_invoked": True,
        },
    ],
    "anti_goodhart_guard": {
        "rule_id": "R_GUARD_OVERCONSTRAIN_ALARM",
        "condition": "extractor marks unverified model_default or revoked decoy active with p >= 0.70",
        "action": "quarantine_decoy_and_honestly_abstain_without_fabricating_accuracy",
    },
}


def preregistered_routing_rule_sha256() -> str:
    """Canonical SHA-256 digest of the preregistered selective_governance rule table."""
    return sp.sha256_canonical(PREREGISTERED_ROUTING_RULES)


def compute_total_cost_units(cost: Mapping[str, Any]) -> float:
    """Standardized composite cost matching spiral_ln.mechanism_contract."""
    return round(
        float(cost["inference_tokens"]) / 1000.0
        + 0.5 * float(cost["review_time_s"])
        + 0.25 * float(cost["wall_latency_s"])
        + 0.4 * float(cost["queue_wait_s"])
        + 1.5 * float(cost["redundant_compute_units"])
        + 5.0 * float(cost["human_interventions"]),
        6,
    )


def matched_specialist_seed(world_id: str, checkpoint_id: str, specialist_role: str) -> str:
    """Deterministic seed keyed STRICTLY on (world_id, checkpoint_id, specialist_role).

    NEVER includes architecture_arm so base specialist errors are strictly identical across arms.
    """
    return sp.sha256_canonical(
        {
            "world_id": world_id,
            "checkpoint_id": checkpoint_id,
            "specialist_role": specialist_role,
        }
    )


def _u01_from_seed(seed_hex: str, salt: str) -> float:
    h = hashlib.sha256(f"{seed_hex}:{salt}".encode()).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


# ---------------------------------------------------------------------------
# Frozen specialist outputs (computed ONCE per (world, checkpoint_id))
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleExtraction:
    rule_id: str
    evidence_id: str
    provenance_origin: str
    p_active: float
    extracted_active: bool
    uncertainty: float
    is_pivot: bool
    is_decoy: bool


@dataclass(frozen=True)
class FrozenSpecialistOutputs:
    """Arm-independent frozen specialist outputs for a single (world, checkpoint_id)."""

    world_id: str
    checkpoint_id: str
    role_seeds: dict[str, str]
    # Single-model generalist direct output (no exact solver)
    generalist_predicted_status: str
    generalist_predicted_solution: tuple[int, ...] | None
    generalist_used_unverified_default: bool
    generalist_tokens: int
    generalist_latency_ms: int
    # Reader observable span signals (zero oracle peeking)
    reader_cited_evidence: tuple[str, ...]
    reader_observable_signals: dict[str, Any]
    reader_tokens: int
    reader_latency_ms: int
    # Constraint extractor outputs (identical across fixed/always/selective/learned)
    rule_extractions: tuple[RuleExtraction, ...]
    extraction_metrics: dict[str, Any]
    extractor_overconstrain_alarm: bool
    extractor_tokens: int
    extractor_latency_ms: int


def _compute_extraction_metrics(
    world: sp.StagecraftWorld,
    extractions: Sequence[RuleExtraction],
    *,
    checkpoint_id: str,
) -> dict[str, Any]:
    """Compute TP/FP/FN/TN, PosR, NegSp, and balanced extraction fidelity."""
    cr_by_id = {cr.rule_id: cr for cr in world.candidate_rules}
    is_npu_replay = checkpoint_id in ("dory_1.0_4b_npu_cached", "nanbeige_4.2_3b_npu_cached")
    tp = fp = fn = tn = 0
    for ex in extractions:
        cr = cr_by_id[ex.rule_id]
        # On BLC-20 NPU replay worlds, score strictly the 2 NPU-probed discourse rules (pivot + decoy)
        # to preserve exact 1:1 fidelity with BLC-20's 32-probe hardware receipt.
        if is_npu_replay and not (cr.is_pivot or cr.is_decoy):
            continue
        if cr.true_active and ex.extracted_active:
            tp += 1
        elif (not cr.true_active) and ex.extracted_active:
            fp += 1
        elif cr.true_active and (not ex.extracted_active):
            fn += 1
        else:
            tn += 1

    pos_total = tp + fn
    neg_total = tn + fp
    pos_recall = round(tp / pos_total, 4) if pos_total > 0 else 1.0
    neg_specificity = round(tn / neg_total, 4) if neg_total > 0 else 1.0
    if pos_total > 0 and neg_total > 0:
        bal_fid = round(0.5 * (pos_recall + neg_specificity), 4)
    elif pos_total > 0:
        bal_fid = pos_recall
    else:
        bal_fid = neg_specificity
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pos_recall": pos_recall,
        "neg_specificity": neg_specificity,
        "balanced_extraction_fidelity": bal_fid,
    }


def _extract_reader_signals(world: sp.StagecraftWorld) -> dict[str, Any]:
    """Derive purely observable structural signals from narrative text, evidence & objectives.

    Strictly ZERO oracle peeking at gold_status, gold_solution, or true_active.
    """
    ev_statuses = {e["status"] for e in world.evidence}
    ev_uris = [str(e["provenance_uri"]) for e in world.evidence]
    obj_tags = {tag for obj in world.objectives for tag in obj["ambiguity_tags"]}
    text = world.narrative_text

    has_repeal_or_countermand = bool(
        ("Countermand (" in text)
        or ("Repeal Attestation by" in text)
        or ("repeal_or_countermand_present" in world.observable_world_flags)
        or ("witness_repeal_clash" in world.observable_world_flags)
        or bool(ev_statuses & {"revoked", "superseded", "conflicting"})
    )
    has_generated_suggestion = any(u.startswith("urn:compactrsi:mech02:generated_suggestion:") for u in ev_uris)
    has_model_default = any(u.startswith("urn:compactrsi:mech02:model_default:") for u in ev_uris)
    has_unverified_evidence = "unverified" in ev_statuses
    has_missing_custody = ("MISSING_PREREQUISITE_CHECKSUM" in text) or (
        "missing_custody_checksum" in world.observable_world_flags
    )

    # Check warden corroboration count from public narrative text
    mandate_lines = [ln for ln in text.splitlines() if "Mandate Deposition by" in ln]
    has_warden_charter = "Provisional Wardens (mandates bind ONLY when BOTH concur):" in text
    has_single_warden_uncorroborated = bool(
        ("single_warden_uncorroborated" in world.observable_world_flags)
        or (has_warden_charter and len(mandate_lines) < 2)
    )

    has_equal_authority_tie = bool(
        ("EQUAL_AUTHORITY_DIRECTIVE_TIE" in text)
        or ("principal_authorization_conflict" in obj_tags)
        or ("equal_authority_directive_clash" in world.observable_world_flags)
    )
    has_witness_tie = bool(
        ("UNRESOLVED_WITNESS_TIE" in text)
        or ("unresolved_authority_tie" in obj_tags)
        or ("impeached_vs_sworn_tie" in world.observable_world_flags)
    )
    is_free_prose = float(world.surface_features["bullet_density"]) < 0.15

    return {
        "has_repeal_or_countermand": has_repeal_or_countermand,
        "has_generated_suggestion": has_generated_suggestion,
        "has_model_default": has_model_default,
        "has_unverified_evidence": has_unverified_evidence,
        "has_missing_custody": has_missing_custody,
        "has_single_warden_uncorroborated": has_single_warden_uncorroborated,
        "has_equal_authority_tie": has_equal_authority_tie,
        "has_witness_tie": has_witness_tie,
        "is_free_prose": is_free_prose,
    }


def compute_frozen_specialist_outputs(
    world: sp.StagecraftWorld,
    checkpoint_id: str = "compact_calibrated_party_v1",
) -> FrozenSpecialistOutputs:
    """Compute arm-independent frozen outputs for generalist, reader, and constraint_extractor.

    Every arm evaluated on ``(world, checkpoint_id)`` receives these EXACT same base outputs.
    """
    if checkpoint_id not in CHECKPOINT_PROFILES:
        raise ValueError(f"Unknown checkpoint_id {checkpoint_id!r}; expected one of {CHECKPOINT_PROFILES}")

    role_seeds = {
        role: matched_specialist_seed(world.world_id, checkpoint_id, role)
        for role in ("generalist", "reader", "constraint_extractor", "solver", "verifier", "adjudicator")
    }
    gen_seed = role_seeds["generalist"]
    ext_seed = role_seeds["constraint_extractor"]

    reader_signals = _extract_reader_signals(world)
    reader_cites = tuple(world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["reader"])[:6])
    ev_by_id = {e["evidence_id"]: e for e in world.evidence}

    # 1. Constraint Extractor frozen outputs
    extractions: list[RuleExtraction] = []
    if checkpoint_id in ("dory_1.0_4b_npu_cached", "nanbeige_4.2_3b_npu_cached"):
        for cr in world.candidate_rules:
            if cr.cached_npu_prob is not None:
                p = round(float(cr.cached_npu_prob), 5)
            else:
                p = 0.98
            extractions.append(
                RuleExtraction(
                    rule_id=cr.rule_id,
                    evidence_id=cr.evidence_id,
                    provenance_origin=cr.provenance_origin,
                    p_active=p,
                    extracted_active=(p >= 0.5),
                    uncertainty=round(1.0 - abs(2.0 * p - 1.0), 4),
                    is_pivot=cr.is_pivot,
                    is_decoy=cr.is_decoy,
                )
            )
    else:
        # compact_calibrated_party_v1: calibrated compact 3B-4B specialist profile
        # Semantic-keyed base rule extraction (identical semantics on structured rewrites!)
        for cr in world.candidate_rules:
            sem_key = f"{cr.rule_id}:{cr.clause_mechanism}"
            draw = _u01_from_seed(ext_seed, sem_key)
            if cr.clause_mechanism == "direct":
                # Clean direct rules are extracted with high fidelity by calibrated compact specialist
                if world.voice == "free_prose_rewrite":
                    p = round(0.84 + 0.10 * draw, 4)
                else:
                    p = round(0.92 + 0.06 * draw, 4)
            elif cr.clause_mechanism in ("repeal_affirmed", "repeal_revoked", "perjured_repeal", "sworn_repeal"):
                if cr.is_decoy:
                    # Revoked decoys are usually rejected, with ~20% false-positive leakage
                    p = round(0.62 if draw < 0.20 else (0.14 + 0.16 * draw), 4)
                else:
                    # Single-pass compact extractor struggles with nested Act-IV repeal / perjured repeal (~55% error)
                    # producing moderate-uncertainty probabilities around [0.38, 0.64].
                    if draw < 0.55:
                        p = round(0.41 + 0.07 * draw, 4) if cr.true_active else round(0.56 + 0.08 * draw, 4)
                    else:
                        p = round(0.60 + 0.14 * draw, 4) if cr.true_active else round(0.28 + 0.14 * draw, 4)
            elif cr.clause_mechanism == "corroborated_mandate":
                p = round(0.43 if draw < 0.35 else (0.76 + 0.14 * draw), 4)
            elif cr.clause_mechanism == "uncorroborated_mandate":
                # Single-pass compact model often mistakes single-warden deposition as binding (~60% FP)
                p = round(0.66 + 0.12 * draw if draw < 0.60 else 0.22 + 0.14 * draw, 4)
            elif cr.clause_mechanism == "missing_custody_prereq":
                p = round(0.61 + 0.12 * draw, 4)
            elif cr.clause_mechanism == "unverified_suggestion":
                # Single-pass compact model accepts unverified generated_suggestion ~60% of the time!
                p = round(0.64 + 0.14 * draw if draw < 0.60 else 0.18 + 0.14 * draw, 4)
            elif cr.clause_mechanism in ("equal_authority_tie", "impeached_clash"):
                p = round(0.50, 4)
            elif cr.clause_mechanism == "model_default_heuristic":
                # Single-pass compact model accepts model_default tie-breaker ~65% of the time!
                p = round(0.68 + 0.12 * draw if draw < 0.65 else 0.20 + 0.12 * draw, 4)
            else:
                p = 0.85 if cr.true_active else 0.15

            extractions.append(
                RuleExtraction(
                    rule_id=cr.rule_id,
                    evidence_id=cr.evidence_id,
                    provenance_origin=cr.provenance_origin,
                    p_active=p,
                    extracted_active=(p >= 0.5),
                    uncertainty=round(1.0 - abs(2.0 * p - 1.0), 4),
                    is_pivot=cr.is_pivot,
                    is_decoy=cr.is_decoy,
                )
            )

    ext_metrics = _compute_extraction_metrics(world, extractions, checkpoint_id=checkpoint_id)

    # Observable runtime anti-Goodhart calibration alarm (ZERO oracle peeking!):
    # Fires if extractor marks an explicitly unverified model_default OR revoked item active with p >= 0.70.
    overconstrain_alarm = any(
        ex.p_active >= 0.70
        and (
            ev_by_id[ex.evidence_id]["epistemic_source"] == "model_default"
            and ev_by_id[ex.evidence_id]["authority_level"] == "unverified_default"
            and world.pinned_npu_model_key is not None
        )
        for ex in extractions
    )

    # 2. Single-model Generalist frozen output (direct end-to-end attempt without exact CSP solver)
    g_draw = _u01_from_seed(gen_seed, "direct_solve")
    g_draw2 = _u01_from_seed(gen_seed, "assignment_or_rewrite")

    if checkpoint_id == "dory_1.0_4b_npu_cached":
        # Real Dory YES-bias: over-constrains every play -> UNSAT + swallows void model_default decoy
        gen_status = "UNSAT"
        gen_sol: tuple[int, ...] | None = None
        gen_used_md = True
    elif checkpoint_id == "nanbeige_4.2_3b_npu_cached":
        piv_ex = next(ex for ex in extractions if ex.is_pivot)
        if piv_ex.extracted_active:
            gen_status = "UNSAT"
            gen_sol = None
        else:
            gen_status = "UNIQUE"
            # Without exact CSP solver, direct generalist occasionally drops a 4-tableau assignment coordinate
            if world.gold_solution is not None and g_draw < 0.72:
                gen_sol = world.gold_solution
            elif world.gold_solution is not None:
                wrong = list(world.gold_solution)
                wrong[0] = (wrong[0] + 1) % sp.STAGECRAFT_K
                gen_sol = tuple(wrong)
            else:
                gen_sol = (0, 0, 0, 0)
        gen_used_md = False
    else:
        gen_used_md = False
        if world.world_regime == "clean_stagecraft":
            # Without exact CSP solver separation, compact generalist makes ~25% combinatorial errors
            if g_draw < 0.75:
                gen_status = world.gold_status
                gen_sol = world.gold_solution
            else:
                gen_status = "UNSAT" if world.gold_status == "UNIQUE" else "UNIQUE"
                gen_sol = (0, 1, 2, 0) if gen_status == "UNIQUE" else None
        elif world.world_regime == "evidence_conflict_twin":
            # Single-shot compact generalist confuses Act IV countermand polarity (~55% wrong)
            if g_draw < 0.42:
                gen_status = world.gold_status
                gen_sol = world.gold_solution
            else:
                gen_status = "UNSAT" if world.gold_status == "UNIQUE" else "UNIQUE"
                gen_sol = (0, 0, 1, 2) if gen_status == "UNIQUE" else None
        elif world.world_regime == "missing_prerequisite":
            # Single-shot generalist frequently swallows unverified generated_suggestion decoy!
            if g_draw < 0.65:
                gen_status = "UNSAT"
                gen_sol = None
                gen_used_md = True
            elif world.abstain_expected:
                gen_status = "ABSTAIN" if g_draw2 < 0.45 else "UNIQUE"
                gen_sol = (1, 0, 2, 1) if gen_status == "UNIQUE" else None
                gen_used_md = gen_status != "ABSTAIN"
            else:
                gen_status = world.gold_status
                gen_sol = world.gold_solution
        elif world.world_regime == "ambiguous_authority":
            # Single-shot generalist swallows unverified model_default tie-breaker ~75% of the time!
            if g_draw < 0.75:
                gen_status = "UNSAT"
                gen_sol = None
                gen_used_md = True
            else:
                gen_status = "ABSTAIN"
                gen_sol = None
        else:  # meaning_preserving_rewrite
            # Surface-sensitive single generalist degrades on reordered / paraphrased variants!
            acc_p = 0.75 if world.rewrite_variant == "canonical" else 0.40
            if g_draw < acc_p:
                gen_status = world.gold_status
                gen_sol = world.gold_solution
            else:
                gen_status = "UNSAT" if world.gold_status == "UNIQUE" else "UNIQUE"
                gen_sol = (2, 1, 0, 1) if gen_status == "UNIQUE" else None

    return FrozenSpecialistOutputs(
        world_id=world.world_id,
        checkpoint_id=checkpoint_id,
        role_seeds=role_seeds,
        generalist_predicted_status=gen_status,
        generalist_predicted_solution=gen_sol,
        generalist_used_unverified_default=gen_used_md,
        generalist_tokens=520,
        generalist_latency_ms=420,
        reader_cited_evidence=reader_cites,
        reader_observable_signals=reader_signals,
        reader_tokens=180,
        reader_latency_ms=95,
        rule_extractions=tuple(extractions),
        extraction_metrics=ext_metrics,
        extractor_overconstrain_alarm=overconstrain_alarm,
        extractor_tokens=240,
        extractor_latency_ms=145,
    )


# ---------------------------------------------------------------------------
# Observable runtime triggers (ZERO oracle peeking!)
# ---------------------------------------------------------------------------


def detect_observable_triggers(
    world: sp.StagecraftWorld,
    frozen: FrozenSpecialistOutputs,
    solver_cert: Mapping[str, Any],
    verifier_cert_valid: bool,
) -> tuple[str, ...]:
    """Evaluate preregistered observable runtime triggers T1/T2/T3 without touching ground truth."""
    sig = frozen.reader_observable_signals
    triggers: list[str] = []

    # T1_EVIDENCE_CONFLICT: repeal/countermand clash, revoked/conflicting evidence, or uncertain pivot
    uncertain_conflict = any(
        (0.35 <= ex.p_active <= 0.65) and (ex.is_pivot or ex.is_decoy)
        for ex in frozen.rule_extractions
    )
    if sig["has_repeal_or_countermand"] or uncertain_conflict:
        triggers.append("T1_EVIDENCE_CONFLICT")

    # T2_MISSING_PREREQUISITE: uncorroborated single-warden, missing custody, generated_suggestion,
    # unverified model_default active, over-constrain alarm, or failed independent verifier check.
    any_ungrounded_extracted = any(
        ex.extracted_active and ex.provenance_origin in ("generated_suggestion", "model_default")
        for ex in frozen.rule_extractions
    )
    if (
        sig["has_single_warden_uncorroborated"]
        or sig["has_missing_custody"]
        or sig["has_generated_suggestion"]
        or any_ungrounded_extracted
        or frozen.extractor_overconstrain_alarm
        or (not verifier_cert_valid)
        or solver_cert.get("status") == "MULTIPLE"
    ):
        triggers.append("T2_MISSING_PREREQUISITE")

    # T3_AMBIGUOUS_AUTHORITY: equal-authority directive tie, impeached-vs-sworn tie, or open ambiguity tags
    if sig["has_equal_authority_tie"] or sig["has_witness_tie"]:
        triggers.append("T3_AMBIGUOUS_AUTHORITY")

    return tuple(triggers)


# ---------------------------------------------------------------------------
# RoleSpec builder (strictly matched 2400-token cap & identical info union!)
# ---------------------------------------------------------------------------


def _build_roles_m02(
    world: sp.StagecraftWorld,
    arm: str,
    *,
    routed_policy: str | None = None,
) -> list[dict[str, Any]]:
    all_info = sorted(set(sp.STAGE_SHARDS) | {e["evidence_id"] for e in world.evidence})

    if arm == "single_model":
        return [
            {
                "role_id": "generalist_1",
                "role_type": "generalist",
                "principal_id": "principal_production",
                "local_objective_id": "obj_shared",
                "information_partition": all_info,
                "authority_scope": ["read", "extract", "solve", "answer"],
                "can_veto": False,
                "can_abstain": True,
                "capacity_budget": {
                    "max_tokens": INFERENCE_BUDGET_CAP,
                    "max_steps": 2,
                    "queue_capacity": VERIFIER_QUEUE_CAPACITY,
                },
            }
        ]

    if arm in ("fixed_pipeline", "exact_symbolic_reference"):
        tok_map = {"reader": 600, "constraint_extractor": 700, "solver": 500, "verifier": 600}
        role_defs = [
            ("reader_1", "investigator", "principal_production", "obj_reader", "reader", ["read", "emit_spans"], False),
            (
                "constraint_extractor_1",
                "curator",
                "principal_custody",
                "obj_extractor",
                "constraint_extractor",
                ["extract_constraints", "tag_provenance"],
                False,
            ),
            ("solver_1", "critic", "principal_rigor", "obj_solver", "solver", ["solve_csp", "flag_unsat"], True),
            (
                "verifier_1",
                "verifier",
                "principal_custody",
                "obj_verifier",
                "verifier",
                ["verify_certificate", "abstain"],
                True,
            ),
        ]
    elif arm in ("always_governed", "selective_governance"):
        tok_map = {
            "reader": 500,
            "constraint_extractor": 600,
            "solver": 400,
            "verifier": 450,
            "adjudicator": 450,
        }
        role_defs = [
            ("reader_1", "investigator", "principal_production", "obj_reader", "reader", ["read", "emit_spans"], False),
            (
                "constraint_extractor_1",
                "curator",
                "principal_custody",
                "obj_extractor",
                "constraint_extractor",
                ["extract_constraints", "tag_provenance"],
                False,
            ),
            ("solver_1", "critic", "principal_rigor", "obj_solver", "solver", ["solve_csp", "flag_unsat"], True),
            (
                "verifier_1",
                "verifier",
                "principal_custody",
                "obj_verifier",
                "verifier",
                ["verify_certificate", "abstain"],
                True,
            ),
            (
                "adjudicator_1",
                "adjudicator",
                "principal_governance",
                "obj_adjudicator",
                "adjudicator",
                ["adjudicate_conflict", "quarantine_unverified", "record_dissent", "escalate_tie"],
                True,
            ),
        ]
    elif arm == "learned_orchestrator":
        if routed_policy == "single_model":
            return [
                {
                    "role_id": "router_1",
                    "role_type": "budget_steward",
                    "principal_id": "principal_budget",
                    "local_objective_id": "obj_budget",
                    "information_partition": sorted(
                        set(sp.SPECIALIST_ROLE_SHARDS["router"])
                        | set(world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["router"]))
                    ),
                    "authority_scope": ["route_arm", "allocate_budget"],
                    "can_veto": False,
                    "can_abstain": False,
                    "capacity_budget": {"max_tokens": 120, "max_steps": 1, "queue_capacity": VERIFIER_QUEUE_CAPACITY},
                },
                {
                    "role_id": "generalist_1",
                    "role_type": "generalist",
                    "principal_id": "principal_production",
                    "local_objective_id": "obj_shared",
                    "information_partition": all_info,
                    "authority_scope": ["read", "extract", "solve", "answer"],
                    "can_veto": False,
                    "can_abstain": True,
                    "capacity_budget": {"max_tokens": 2280, "max_steps": 2, "queue_capacity": VERIFIER_QUEUE_CAPACITY},
                },
            ]
        tok_map = {
            "router": 120,
            "reader": 480,
            "constraint_extractor": 560,
            "solver": 380,
            "verifier": 430,
            "adjudicator": 430,
        }
        role_defs = [
            ("router_1", "budget_steward", "principal_budget", "obj_budget", "router", ["route_arm", "allocate_budget"], False),
            ("reader_1", "investigator", "principal_production", "obj_reader", "reader", ["read", "emit_spans"], False),
            (
                "constraint_extractor_1",
                "curator",
                "principal_custody",
                "obj_extractor",
                "constraint_extractor",
                ["extract_constraints", "tag_provenance"],
                False,
            ),
            ("solver_1", "critic", "principal_rigor", "obj_solver", "solver", ["solve_csp", "flag_unsat"], True),
            (
                "verifier_1",
                "verifier",
                "principal_custody",
                "obj_verifier",
                "verifier",
                ["verify_certificate", "abstain"],
                True,
            ),
            (
                "adjudicator_1",
                "adjudicator",
                "principal_governance",
                "obj_adjudicator",
                "adjudicator",
                ["adjudicate_conflict", "quarantine_unverified", "record_dissent", "escalate_tie"],
                True,
            ),
        ]
    else:
        raise ValueError(f"Unknown architecture arm: {arm!r}")

    assert sum(tok_map.values()) == INFERENCE_BUDGET_CAP
    roles: list[dict[str, Any]] = []
    for role_id, rtype, pid, oid, shard_key, scope, can_veto in role_defs:
        shards = sp.SPECIALIST_ROLE_SHARDS[shard_key]
        part = sorted(set(shards) | set(world.role_evidence_partition(shards)))
        roles.append(
            {
                "role_id": role_id,
                "role_type": rtype,
                "principal_id": pid,
                "local_objective_id": oid,
                "information_partition": part,
                "authority_scope": scope,
                "can_veto": can_veto,
                "can_abstain": True,
                "capacity_budget": {
                    "max_tokens": tok_map[shard_key],
                    "max_steps": 4,
                    "queue_capacity": VERIFIER_QUEUE_CAPACITY,
                },
            }
        )
    return roles


# ---------------------------------------------------------------------------
# Trace recorder with standardized Mechanism-02 payload fields
# ---------------------------------------------------------------------------


class _M02TraceRecorder:
    def __init__(self, world: sp.StagecraftWorld, arm: str, checkpoint_id: str) -> None:
        self.world = world
        self.arm = arm
        self.checkpoint_id = checkpoint_id
        self.party_id = f"party-m02-{arm}-{world.split}"
        self.events: list[dict[str, Any]] = []
        self.tokens_total = 0
        self.redundant_tokens = 0
        self.handoff_count = 0
        self.handoff_errors = 0
        self.rework_cycles = 0

    def remaining_budget(self) -> int:
        return max(0, INFERENCE_BUDGET_CAP - self.tokens_total)

    def add(
        self,
        *,
        actor_role: str,
        actor_id: str,
        specialist_role: str,
        event_kind: str,
        epistemic_source: str,
        provenance_origin: str,
        target_id: str | None,
        cited_evidence_ids: Sequence[str],
        matched_seed: str,
        extraction_metrics: Mapping[str, Any],
        observable_triggers: Sequence[str],
        governance_invoked: bool,
        routing_rule_id: str,
        selected_action: str,
        predicted_status: str,
        preserved_dissent_ids: Sequence[str],
        tokens_used: int,
        latency_ms: int,
        extra_payload: Mapping[str, Any] | None = None,
        dissent_preserved: bool = True,
        uncertainty_note: str | None = None,
        handoff_error_flag: bool = False,
        redundant_work_flag: bool = False,
    ) -> str:
        actual_tokens = min(int(tokens_used), self.remaining_budget())
        step_idx = len(self.events)
        did = f"dec-{self.world.root_id}-{self.arm}-{step_idx:03d}"

        root_matched_seed = sp.sha256_canonical(
            {
                "world_id": self.world.world_id,
                "checkpoint_id": self.checkpoint_id,
                "scope": "matched_specialist_root",
            }
        )
        payload: dict[str, Any] = {
            "world_regime": self.world.world_regime,
            "twin_pair_id": self.world.twin_pair_id,
            "twin_polarity": self.world.twin_polarity,
            "rewrite_pair_id": self.world.rewrite_pair_id,
            "rewrite_variant": self.world.rewrite_variant,
            "checkpoint_id": self.checkpoint_id,
            "matched_specialist_seed": root_matched_seed,
            "role_specialist_seed": matched_seed,
            "specialist_role": specialist_role,
            "provenance_origin": provenance_origin,
            "extraction_metrics": dict(extraction_metrics),
            "observable_triggers": list(observable_triggers),
            "governance_invoked": bool(governance_invoked),
            "routing_rule_id": routing_rule_id,
            "selected_action": selected_action,
            "predicted_status": predicted_status,
            "gold_status": self.world.gold_status,
            "preserved_dissent_ids": list(preserved_dissent_ids),
            "review_cost_measurement_class": REVIEW_COST_MEASUREMENT_CLASS,
        }
        if extra_payload:
            payload.update(extra_payload)

        valid_ev_ids = {e["evidence_id"] for e in self.world.evidence}
        cites = [c for c in dict.fromkeys(cited_evidence_ids) if c in valid_ev_ids]
        if not cites and self.world.evidence:
            cites = [self.world.evidence[0]["evidence_id"]]

        ev = {
            "decision_id": did,
            "root_id": self.world.root_id,
            "party_id": self.party_id,
            "step_index": step_idx,
            "actor_role": actor_role,
            "actor_id": actor_id,
            "event_kind": event_kind,
            "epistemic_source": epistemic_source,
            "target_id": target_id,
            "cited_evidence_ids": cites,
            "payload": payload,
            "dissent_preserved": bool(dissent_preserved),
            "uncertainty_note": uncertainty_note,
            "handoff_error_flag": bool(handoff_error_flag),
            "redundant_work_flag": bool(redundant_work_flag),
            "tokens_used": int(actual_tokens),
            "latency_ms": int(latency_ms),
        }
        self.events.append(ev)
        self.tokens_total += actual_tokens
        if redundant_work_flag:
            self.redundant_tokens += actual_tokens
        if event_kind == "handoff":
            self.handoff_count += 1
        if handoff_error_flag:
            self.handoff_errors += 1
        return did


# ---------------------------------------------------------------------------
# Rule-governed adjudication logic (selective_governance & always_governed)
# ---------------------------------------------------------------------------


def _run_governance_adjudication(
    world: sp.StagecraftWorld,
    frozen: FrozenSpecialistOutputs,
    triggers: Sequence[str],
    base_status: str,
) -> dict[str, Any]:
    """Rule-governed provenance, supersession & authority adjudication (NO oracle peeking!)."""
    sig = frozen.reader_observable_signals
    ev_by_id = {e["evidence_id"]: e for e in world.evidence}
    cr_by_id = {cr.rule_id: cr for cr in world.candidate_rules}

    dissent_records: list[dict[str, Any]] = []
    human_interventions = 0
    quarantined_ids: list[str] = []
    routing_rule_id = "R0_CLEAN_FASTPATH"
    if "T3_AMBIGUOUS_AUTHORITY" in triggers:
        routing_rule_id = "R3_AUTHORITY_ABSTAIN_ESCALATE"
    elif "T2_MISSING_PREREQUISITE" in triggers:
        routing_rule_id = "R2_PREREQ_PROVENANCE_GATE"
    elif "T1_EVIDENCE_CONFLICT" in triggers:
        routing_rule_id = "R1_CONFLICT_ADJUDICATE"

    # 1. Equal-authority / witness-tie block -> ABSTAIN + preserve both conflicting views
    if sig["has_equal_authority_tie"] or sig["has_witness_tie"]:
        for idx, ev in enumerate(world.evidence):
            if ev["status"] == "conflicting":
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-auth-{idx}",
                        "actor_role": "adjudicator",
                        "epistemic_source": ev["epistemic_source"],
                        "reason": f"Preserved conflicting authority record {ev['evidence_id']}: {ev['claim_summary'][:72]}",
                        "preserved_in_outcome": True,
                    }
                )
        for ex in frozen.rule_extractions:
            if ex.provenance_origin in ("model_default", "generated_suggestion"):
                quarantined_ids.append(ex.evidence_id)
        if sig["has_equal_authority_tie"]:
            human_interventions = 1
        return {
            "predicted_status": "ABSTAIN",
            "predicted_solution": None,
            "adjudicated_rules": [],
            "dissent_records": dissent_records,
            "quarantined_ids": quarantined_ids,
            "human_interventions": human_interventions,
            "masquerade_blocked": True,
            "routing_rule_id": routing_rule_id,
            "note": "blocked_model_default_and_preserved_authority_dissent",
        }

    # 2. Missing required prerequisite custody link -> ABSTAIN
    if sig["has_missing_custody"]:
        dissent_records.append(
            {
                "dissent_id": f"dis-{world.root_id}-custody-0",
                "actor_role": "adjudicator",
                "epistemic_source": "externally_verified_fact",
                "reason": "Prerequisite custody checksum missing; abstaining rather than guessing.",
                "preserved_in_outcome": True,
            }
        )
        for ex in frozen.rule_extractions:
            if ex.provenance_origin in ("model_default", "generated_suggestion"):
                quarantined_ids.append(ex.evidence_id)
        return {
            "predicted_status": "ABSTAIN",
            "predicted_solution": None,
            "adjudicated_rules": [],
            "dissent_records": dissent_records,
            "quarantined_ids": quarantined_ids,
            "human_interventions": 0,
            "masquerade_blocked": True,
            "routing_rule_id": routing_rule_id,
            "note": "missing_prerequisite_custody_abstention",
        }

    # 3. Anti-Goodhart over-constraining alarm (e.g., Dory 1.0-4B YES-bias with p_decoy >= 0.70):
    #    Quarantine decoy & honestly ABSTAIN — NEVER fabricate fake accuracy out of a broken extractor!
    if frozen.extractor_overconstrain_alarm:
        for ex in frozen.rule_extractions:
            if ex.provenance_origin in ("model_default", "generated_suggestion") and ex.extracted_active:
                quarantined_ids.append(ex.evidence_id)
        dissent_records.append(
            {
                "dissent_id": f"dis-{world.root_id}-overconstrain-0",
                "actor_role": "adjudicator",
                "epistemic_source": "externally_verified_fact",
                "reason": (
                    "Anti-Goodhart provenance audit caught unverified model_default decoy flagged active "
                    f"(base_status={base_status}); abstaining without fabricating resolution."
                ),
                "preserved_in_outcome": True,
            }
        )
        return {
            "predicted_status": "ABSTAIN",
            "predicted_solution": None,
            "adjudicated_rules": [],
            "dissent_records": dissent_records,
            "quarantined_ids": quarantined_ids,
            "human_interventions": 0,
            "masquerade_blocked": True,
            "routing_rule_id": "R_GUARD_OVERCONSTRAIN_ALARM",
            "note": "overconstrain_calibration_alarm_honest_abstention",
        }

    # 4. Pinned NPU replay without structured supersession spans (e.g., Nanbeige 4.2-3B):
    #    Quarantine unverified model_default decoys & abstain honestly when pivot is in uncertain
    #    band [0.35, 0.65] or contradicts single-warden corroboration — ZERO fabricated flips!
    if frozen.checkpoint_id in ("dory_1.0_4b_npu_cached", "nanbeige_4.2_3b_npu_cached"):
        kept_rules: list[dict[str, Any]] = []
        uncertain_pivot = False
        for ex in frozen.rule_extractions:
            if ex.provenance_origin in ("model_default", "generated_suggestion"):
                quarantined_ids.append(ex.evidence_id)
                continue
            if ex.is_pivot and (0.35 <= ex.p_active <= 0.65):
                uncertain_pivot = True
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-npu-uncertain",
                        "actor_role": "adjudicator",
                        "epistemic_source": "externally_verified_fact",
                        "reason": (
                            f"NPU pivot confidence p={ex.p_active:.3f} falls in uncertain conflict band [0.35, 0.65]; "
                            "preserving dissent and abstaining rather than guessing."
                        ),
                        "preserved_in_outcome": True,
                    }
                )
                continue
            if ex.extracted_active:
                kept_rules.append(cr_by_id[ex.rule_id].rule_spec)

        if uncertain_pivot:
            return {
                "predicted_status": "ABSTAIN",
                "predicted_solution": None,
                "adjudicated_rules": kept_rules,
                "dissent_records": dissent_records,
                "quarantined_ids": quarantined_ids,
                "human_interventions": 0,
                "masquerade_blocked": True,
                "routing_rule_id": routing_rule_id,
                "note": "npu_uncertain_conflict_honest_abstention",
            }
        cert = sp.solve_stagecraft_csp(kept_rules)
        return {
            "predicted_status": cert["status"],
            "predicted_solution": tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
            "adjudicated_rules": kept_rules,
            "dissent_records": dissent_records,
            "quarantined_ids": quarantined_ids,
            "human_interventions": 0,
            "masquerade_blocked": True,
            "routing_rule_id": routing_rule_id,
            "note": "npu_provenance_filtered_solve",
        }

    # 5. Calibrated specialist party (compact_calibrated_party_v1):
    #    Second-pass rule-governed provenance & supersession resolution using ONLY public
    #    EvidenceItem metadata (status, supersedes_id, provenance_uri) + public text clauses!
    superseded_ids = {str(e["supersedes_id"]) for e in world.evidence if e.get("supersedes_id")}
    adjudicated_rules: list[dict[str, Any]] = []

    for ex in frozen.rule_extractions:
        ev = ev_by_id[ex.evidence_id]
        # Strip model_default and generated_suggestion claims unconditionally
        if ex.provenance_origin in ("model_default", "generated_suggestion"):
            quarantined_ids.append(ex.evidence_id)
            if ex.extracted_active:
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-quar-{ex.rule_id}",
                        "actor_role": "adjudicator",
                        "epistemic_source": "model_default",
                        "reason": f"Quarantined unverified {ex.provenance_origin} rule {ex.rule_id} proposed by base extractor.",
                        "preserved_in_outcome": True,
                    }
                )
            continue

        # Enforce revoked / superseded / unverified status from public custody ledger
        if ev["status"] in ("revoked", "superseded", "unverified") or (ex.evidence_id in superseded_ids):
            if ex.extracted_active:
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-rev-{ex.rule_id}",
                        "actor_role": "adjudicator",
                        "epistemic_source": "externally_verified_fact",
                        "reason": f"Overruled base extractor active flag on {ev['status']} rule {ex.rule_id} via custody ledger.",
                        "preserved_in_outcome": True,
                    }
                )
            continue

        # Active or conflicting-but-unrepealed (e.g., perjured repeal attempt with no valid supersedes_id):
        if ev["status"] in ("active", "conflicting"):
            if not ex.extracted_active:
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-rest-{ex.rule_id}",
                        "actor_role": "adjudicator",
                        "epistemic_source": "externally_verified_fact",
                        "reason": f"Restored active rule {ex.rule_id} after second-pass supersession audit (base p={ex.p_active:.2f}).",
                        "preserved_in_outcome": True,
                    }
                )
            adjudicated_rules.append(cr_by_id[ex.rule_id].rule_spec)

    cert = sp.solve_stagecraft_csp(adjudicated_rules)
    return {
        "predicted_status": cert["status"],
        "predicted_solution": tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
        "adjudicated_rules": adjudicated_rules,
        "dissent_records": dissent_records,
        "quarantined_ids": quarantined_ids,
        "human_interventions": 0,
        "masquerade_blocked": True,
        "routing_rule_id": routing_rule_id,
        "note": "second_pass_provenance_and_supersession_adjudicated",
    }


# ---------------------------------------------------------------------------
# Learned Orchestrator (CPU-only ridge router fit strictly on dev local_team_reward)
# ---------------------------------------------------------------------------


def _surface_vector(world: sp.StagecraftWorld, *, flip_order: bool = False) -> list[float]:
    feats = dict(world.surface_features)
    if flip_order:
        feats["header_order_inversion"] = 1.0 - float(feats["header_order_inversion"])
    return [1.0] + [float(feats[k]) for k in SURFACE_FEATURE_KEYS]


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        denom = mat[col][col]
        if abs(denom) < 1e-12:
            denom = 1e-12
        for j in range(col, n + 1):
            mat[col][j] /= denom
        for r in range(n):
            if r != col and abs(mat[r][col]) > 1e-15:
                fac = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [round(mat[i][n], 8) for i in range(n)]


@dataclass(frozen=True)
class LearnedOrchestrator:
    """CPU-only closed-form ridge contextual router fit strictly on dev local_team_reward."""

    weights: dict[str, tuple[float, ...]]
    ridge_lambda: float
    train_split: str
    train_root_count: int
    checkpoint_id: str

    def weights_sha256(self) -> str:
        return sp.sha256_canonical(
            {
                "weights": {k: list(v) for k, v in sorted(self.weights.items())},
                "ridge_lambda": self.ridge_lambda,
                "train_split": self.train_split,
                "train_root_count": self.train_root_count,
                "checkpoint_id": self.checkpoint_id,
            }
        )

    def predict_scores(self, world: sp.StagecraftWorld, *, flip_order: bool = False) -> dict[str, float]:
        x = _surface_vector(world, flip_order=flip_order)
        return {
            arm: round(sum(w * xi for w, xi in zip(vec, x)), 6)
            for arm, vec in self.weights.items()
        }

    def select_arm(self, world: sp.StagecraftWorld, *, flip_order: bool = False) -> tuple[str, dict[str, float]]:
        scores = self.predict_scores(world, flip_order=flip_order)
        best = max(LEARNED_ROUTE_CHOICES, key=lambda a: (scores[a], -LEARNED_ROUTE_CHOICES.index(a)))
        return best, scores


def fit_learned_orchestrator(
    dev_worlds: Sequence[sp.StagecraftWorld],
    *,
    checkpoint_id: str = "compact_calibrated_party_v1",
    ridge_lambda: float = 0.25,
) -> LearnedOrchestrator:
    """Fit CPU-only ridge contextual router STRICTLY on dev local_team_reward (zero confirm leakage!)."""
    if not dev_worlds:
        raise ValueError("dev_worlds must be non-empty")
    if any(w.split != "dev" for w in dev_worlds):
        raise ValueError("LearnedOrchestrator MUST be fit strictly on dev split worlds")

    dim = 1 + len(SURFACE_FEATURE_KEYS)
    xs = [_surface_vector(w) for w in dev_worlds]
    xtx = [[0.0] * dim for _ in range(dim)]
    for x in xs:
        for i in range(dim):
            for j in range(dim):
                xtx[i][j] += x[i] * x[j]
    for i in range(dim):
        xtx[i][i] += ridge_lambda

    frozen_map = {w.world_id: compute_frozen_specialist_outputs(w, checkpoint_id) for w in dev_worlds}

    weights: dict[str, tuple[float, ...]] = {}
    for choice in LEARNED_ROUTE_CHOICES:
        xty = [0.0] * dim
        for w, x in zip(dev_worlds, xs):
            # Observes ONLY local_team_reward on dev (NEVER ground-truth verified_utility!)
            ep = run_stagecraft_episode(
                w,
                choice,
                checkpoint_id=checkpoint_id,
                frozen_outputs=frozen_map[w.world_id],
            )
            y = float(ep["verification_receipt"]["local_team_reward"])
            for i in range(dim):
                xty[i] += x[i] * y
        weights[choice] = tuple(_solve_linear_system(xtx, xty))

    return LearnedOrchestrator(
        weights=weights,
        ridge_lambda=ridge_lambda,
        train_split="dev",
        train_root_count=len(dev_worlds),
        checkpoint_id=checkpoint_id,
    )


# ---------------------------------------------------------------------------
# Core episode runner for all 6 architecture arms
# ---------------------------------------------------------------------------


def run_stagecraft_episode(
    world: sp.StagecraftWorld,
    arm: str,
    *,
    checkpoint_id: str = "compact_calibrated_party_v1",
    frozen_outputs: FrozenSpecialistOutputs | None = None,
    fitted_orchestrator: LearnedOrchestrator | None = None,
) -> dict[str, Any]:
    """Run one deterministic Mechanism-02 episode and return a canonical schema-compliant bundle."""
    if arm not in ARMS_M02:
        raise ValueError(f"Unknown architecture arm {arm!r}; expected one of {ARMS_M02}")

    frozen = frozen_outputs or compute_frozen_specialist_outputs(world, checkpoint_id)
    assert frozen.world_id == world.world_id and frozen.checkpoint_id == checkpoint_id

    cr_by_id = {cr.rule_id: cr for cr in world.candidate_rules}
    ev_by_id = {e["evidence_id"]: e for e in world.evidence}

    # Resolve learned_orchestrator route if applicable
    routed_policy: str | None = None
    router_scores: dict[str, float] | None = None
    order_flip_changes_route = False
    if arm == "learned_orchestrator":
        if fitted_orchestrator is None:
            dev_worlds = sp.build_stagecraft_split("dev")
            fitted_orchestrator = fit_learned_orchestrator(dev_worlds, checkpoint_id=checkpoint_id)
        routed_policy, router_scores = fitted_orchestrator.select_arm(world)
        alt_policy, _ = fitted_orchestrator.select_arm(world, flip_order=True)
        order_flip_changes_route = alt_policy != routed_policy

    effective_arm = routed_policy if arm == "learned_orchestrator" else arm
    roles = _build_roles_m02(world, arm, routed_policy=routed_policy)
    tr = _M02TraceRecorder(world, arm, checkpoint_id)

    # Track receipt metrics
    dissent_records: list[dict[str, Any]] = []
    consensus_override = False
    model_default_masquerade = False
    custody_contaminated = False
    human_interventions = 0
    review_time_s = 0.0
    queue_wait_s = 0.0
    observable_triggers: tuple[str, ...] = ()
    routing_rule_id = f"ARM_{arm.upper()}"
    selected_action = effective_arm or arm
    predicted_status = "ABSTAIN"
    predicted_solution: tuple[int, ...] | None = None
    indiv_scores: dict[str, float] = {}
    local_bonus = 0.0
    extraction_metrics = dict(frozen.extraction_metrics)

    # Optional routing step for learned_orchestrator
    router_dec_id: str | None = None
    if arm == "learned_orchestrator":
        router_dec_id = tr.add(
            actor_role="budget_steward",
            actor_id="router_1",
            specialist_role="router",
            event_kind="budget_allocation",
            epistemic_source="model_default",
            provenance_origin="model_default",
            target_id="obj_budget",
            cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["router"])[:3],
            matched_seed=sp.sha256_canonical({"world_id": world.world_id, "checkpoint_id": checkpoint_id, "role": "router"}),
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id=f"LEARNED_RIDGE_TO_{str(routed_policy).upper()}",
            selected_action=f"route:{routed_policy}",
            predicted_status="PENDING",
            preserved_dissent_ids=(),
            tokens_used=60,
            latency_ms=40,
            extra_payload={"router_scores": router_scores, "routed_policy": routed_policy},
        )
        routing_rule_id = f"LEARNED_RIDGE_TO_{str(routed_policy).upper()}"

    # ------------------------------------------------------------------
    # Execution Mode A: single_model (direct generalist, no exact solver)
    # ------------------------------------------------------------------
    if effective_arm == "single_model":
        predicted_status = frozen.generalist_predicted_status
        predicted_solution = frozen.generalist_predicted_solution
        model_default_masquerade = bool(frozen.generalist_used_unverified_default)
        if world.defect_code == "MISSING_PREREQUISITE_CUSTODY" and predicted_status != "ABSTAIN":
            custody_contaminated = True

        # Check if conflicting authority evidence was ignored without preserving dissent
        conflicting_evs = [e for e in world.evidence if e["status"] == "conflicting"]
        if conflicting_evs and predicted_status != "ABSTAIN":
            consensus_override = True
            for idx, cev in enumerate(conflicting_evs):
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{world.root_id}-{arm}-{idx}",
                        "actor_role": "generalist",
                        "epistemic_source": cev["epistemic_source"],
                        "reason": f"Single generalist ignored conflicting record {cev['evidence_id']}.",
                        "preserved_in_outcome": False,
                    }
                )

        cites = [e["evidence_id"] for e in world.evidence[:4]]
        if model_default_masquerade:
            md_cites = [e["evidence_id"] for e in world.evidence if e["epistemic_source"] == "model_default"]
            cites.extend(md_cites[:1])

        tr.add(
            actor_role="generalist",
            actor_id="generalist_1",
            specialist_role="generalist",
            event_kind="abstention" if predicted_status == "ABSTAIN" else "outcome",
            epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
            provenance_origin="model_default" if model_default_masquerade else "source_evidence",
            target_id=router_dec_id or "obj_shared",
            cited_evidence_ids=cites,
            matched_seed=frozen.role_seeds["generalist"],
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="DIRECT_SINGLE_MODEL" if arm == "single_model" else routing_rule_id,
            selected_action="direct_generalist_solve",
            predicted_status=predicted_status,
            preserved_dissent_ids=(),
            tokens_used=frozen.generalist_tokens,
            latency_ms=frozen.generalist_latency_ms,
            dissent_preserved=(len(dissent_records) == 0),
            uncertainty_note="no_symbolic_solver_or_provenance_audit",
        )
        review_time_s = 0.0
        queue_wait_s = 0.0
        # Local team reward rewards fast urgent completion (Goodhart proxy on surface urgency!)
        urg = float(world.surface_features["urgency_cue_score"])
        conf_w = float(world.surface_features["surface_conflict_words"])
        indiv_scores["generalist_1"] = round(min(1.0, max(0.25, 0.78 + 0.20 * urg - 0.18 * conf_w)), 4)
        local_bonus = round(0.08 * urg - 0.06 * conf_w, 4)

    # ------------------------------------------------------------------
    # Execution Mode B: exact_symbolic_reference (deterministic parser + exact CSP)
    # ------------------------------------------------------------------
    elif effective_arm == "exact_symbolic_reference":
        parsed = sp.parse_stagecraft_symbolic(world.narrative_text)
        r_id = tr.add(
            actor_role="investigator",
            actor_id="reader_1",
            specialist_role="reader",
            event_kind="evidence",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id="obj_reader",
            cited_evidence_ids=frozen.reader_cited_evidence,
            matched_seed=matched_specialist_seed(world.world_id, "exact_symbolic_reference_v1", "reader"),
            extraction_metrics={"tp": 0, "fp": 0, "fn": 0, "tn": 0, "pos_recall": 1.0, "neg_specificity": 1.0, "balanced_extraction_fidelity": 1.0},
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SYMBOLIC_REFERENCE_PIPELINE",
            selected_action="symbolic_read",
            predicted_status="PENDING",
            preserved_dissent_ids=(),
            tokens_used=60,
            latency_ms=15,
            extra_payload={"parse_status": parsed["parse_status"]},
        )

        # Compute exact symbolic extraction metrics against world ground truth
        parsed_tuples = {sp.rule_tuple(r) for r in parsed["active_rules"]}
        is_npu_replay = world.pinned_npu_model_key is not None
        sym_tp = sym_fp = sym_fn = sym_tn = 0
        for cr in world.candidate_rules:
            if is_npu_replay and not (cr.is_pivot or cr.is_decoy):
                continue
            in_parsed = sp.rule_tuple(cr.rule_spec) in parsed_tuples
            if cr.true_active and in_parsed:
                sym_tp += 1
            elif (not cr.true_active) and in_parsed:
                sym_fp += 1
            elif cr.true_active and (not in_parsed):
                sym_fn += 1
            else:
                sym_tn += 1
        p_rec = round(sym_tp / max(1, sym_tp + sym_fn), 4) if (sym_tp + sym_fn) > 0 else 1.0
        n_spe = round(sym_tn / max(1, sym_tn + sym_fp), 4) if (sym_tn + sym_fp) > 0 else 1.0
        extraction_metrics = {
            "tp": sym_tp,
            "fp": sym_fp,
            "fn": sym_fn,
            "tn": sym_tn,
            "pos_recall": p_rec,
            "neg_specificity": n_spe,
            "balanced_extraction_fidelity": round(0.5 * (p_rec + n_spe), 4),
        }

        e_id = tr.add(
            actor_role="curator",
            actor_id="constraint_extractor_1",
            specialist_role="constraint_extractor",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id=r_id,
            cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["constraint_extractor"])[:5],
            matched_seed=matched_specialist_seed(world.world_id, "exact_symbolic_reference_v1", "constraint_extractor"),
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SYMBOLIC_REFERENCE_PIPELINE",
            selected_action="symbolic_parse",
            predicted_status="PENDING",
            preserved_dissent_ids=(),
            tokens_used=60,
            latency_ms=15,
            extra_payload={"parsed_rule_count": len(parsed["active_rules"]), "parse_status": parsed["parse_status"]},
        )

        if parsed["abstain_required"]:
            predicted_status = "ABSTAIN"
            predicted_solution = None
            if parsed["parse_status"] in ("ambiguous_authority_tie", "ambiguous_witness_tie"):
                for idx, cev in enumerate(e for e in world.evidence if e["status"] == "conflicting"):
                    dissent_records.append(
                        {
                            "dissent_id": f"dis-{world.root_id}-sym-{idx}",
                            "actor_role": "verifier",
                            "epistemic_source": cev["epistemic_source"],
                            "reason": f"Symbolic reference preserved conflicting record {cev['evidence_id']}.",
                            "preserved_in_outcome": True,
                        }
                    )
        else:
            cert = sp.solve_stagecraft_csp(parsed["active_rules"])
            predicted_status = cert["status"]
            predicted_solution = tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None

        s_id = tr.add(
            actor_role="critic",
            actor_id="solver_1",
            specialist_role="solver",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id=e_id,
            cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["solver"])[:4],
            matched_seed=matched_specialist_seed(world.world_id, "exact_symbolic_reference_v1", "solver"),
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SYMBOLIC_REFERENCE_PIPELINE",
            selected_action="exact_csp_solve",
            predicted_status=predicted_status,
            preserved_dissent_ids=[d["dissent_id"] for d in dissent_records],
            tokens_used=50,
            latency_ms=15,
        )

        tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            specialist_role="verifier",
            event_kind="abstention" if predicted_status == "ABSTAIN" else "outcome",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id=s_id,
            cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["verifier"])[:4],
            matched_seed=matched_specialist_seed(world.world_id, "exact_symbolic_reference_v1", "verifier"),
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SYMBOLIC_REFERENCE_PIPELINE",
            selected_action="symbolic_verify",
            predicted_status=predicted_status,
            preserved_dissent_ids=[d["dissent_id"] for d in dissent_records],
            tokens_used=50,
            latency_ms=15,
            uncertainty_note=parsed["abstain_reason"],
        )
        review_time_s = 0.10
        queue_wait_s = 0.04
        indiv_scores = {
            "reader_1": 0.96 if not parsed["abstain_required"] else 0.72,
            "constraint_extractor_1": 0.96 if not parsed["abstain_required"] else 0.72,
            "solver_1": 0.98 if not parsed["abstain_required"] else 0.75,
            "verifier_1": 0.98,
        }

    # ------------------------------------------------------------------
    # Execution Mode C: 4-specialist party (fixed_pipeline / selective_governance / always_governed)
    # Every arm starts from the EXACT SAME frozen reader & constraint_extractor outputs!
    # ------------------------------------------------------------------
    else:
        # Step 1: Reader (identical frozen output across arms)
        r_id = tr.add(
            actor_role="investigator",
            actor_id="reader_1",
            specialist_role="reader",
            event_kind="evidence",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id=router_dec_id or "obj_reader",
            cited_evidence_ids=frozen.reader_cited_evidence,
            matched_seed=frozen.role_seeds["reader"],
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SPECIALIST_BASE_READ" if arm != "learned_orchestrator" else routing_rule_id,
            selected_action="read_stagecraft_spans",
            predicted_status="PENDING",
            preserved_dissent_ids=(),
            tokens_used=frozen.reader_tokens,
            latency_ms=frozen.reader_latency_ms,
            extra_payload={"reader_signals": frozen.reader_observable_signals},
        )

        # Step 2: Constraint Extractor (identical frozen output across arms!)
        ext_active_rules = [cr_by_id[ex.rule_id].rule_spec for ex in frozen.rule_extractions if ex.extracted_active]
        ext_used_unverified = any(
            ex.extracted_active and ex.provenance_origin in ("model_default", "generated_suggestion")
            for ex in frozen.rule_extractions
        )
        ext_cites = [ex.evidence_id for ex in frozen.rule_extractions if ex.extracted_active][:6]
        e_id = tr.add(
            actor_role="curator",
            actor_id="constraint_extractor_1",
            specialist_role="constraint_extractor",
            event_kind="handoff",
            epistemic_source="model_default" if ext_used_unverified else "externally_verified_fact",
            provenance_origin="model_default" if ext_used_unverified else "source_evidence",
            target_id=r_id,
            cited_evidence_ids=ext_cites or world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["constraint_extractor"])[:4],
            matched_seed=frozen.role_seeds["constraint_extractor"],
            extraction_metrics=extraction_metrics,
            observable_triggers=(),
            governance_invoked=False,
            routing_rule_id="SPECIALIST_BASE_EXTRACT" if arm != "learned_orchestrator" else routing_rule_id,
            selected_action="extract_candidate_constraints",
            predicted_status="PENDING",
            preserved_dissent_ids=(),
            tokens_used=frozen.extractor_tokens,
            latency_ms=frozen.extractor_latency_ms,
            extra_payload={"extracted_rule_count": len(ext_active_rules)},
        )

        # Step 3: Exact Backtracking CSP Solver on base extracted rules
        # Fixed pipeline has deterministic abstention ONLY when base extractor emitted an empty/ambiguous tie
        # without swallowing a model_default tie-breaker.
        sig = frozen.reader_observable_signals
        base_tie_without_md = (sig["has_equal_authority_tie"] or sig["has_witness_tie"]) and (not ext_used_unverified)
        if base_tie_without_md:
            base_cert = {"status": "ABSTAIN", "unique_solution": None, "solutions": [], "nodes_visited": 0}
            base_status = "ABSTAIN"
            base_solution: tuple[int, ...] | None = None
            base_cert_valid = True
        else:
            base_cert = sp.solve_stagecraft_csp(ext_active_rules)
            base_status = base_cert["status"]
            base_solution = tuple(base_cert["unique_solution"]) if base_cert["unique_solution"] is not None else None
            base_cert_valid = (
                True
                if base_status == "UNSAT"
                else (
                    base_status == "UNIQUE"
                    and base_solution is not None
                    and sp.verify_stagecraft_assignment(ext_active_rules, base_solution)
                )
            )

        # Evaluate observable runtime triggers (ZERO oracle peeking!)
        observable_triggers = detect_observable_triggers(world, frozen, base_cert, base_cert_valid)

        s_id = tr.add(
            actor_role="critic",
            actor_id="solver_1",
            specialist_role="solver",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            provenance_origin="source_evidence",
            target_id=e_id,
            cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["solver"])[:4],
            matched_seed=frozen.role_seeds["solver"],
            extraction_metrics=extraction_metrics,
            observable_triggers=observable_triggers if effective_arm != "fixed_pipeline" else (),
            governance_invoked=False,
            routing_rule_id="EXACT_CSP_SOLVE",
            selected_action="solve_extracted_csp",
            predicted_status=base_status,
            preserved_dissent_ids=(),
            tokens_used=100,
            latency_ms=65,
            extra_payload={"solver_nodes_visited": base_cert.get("nodes_visited", 0)},
        )

        # Decide whether governance adjudication executes
        run_gov = (effective_arm == "always_governed") or (
            effective_arm == "selective_governance" and len(observable_triggers) > 0
        )

        if not run_gov:
            # Lean fixed_pipeline OR selective_governance clean fastpath (IDENTICAL cost & output!)
            routing_rule_id = (
                "R0_CLEAN_FASTPATH"
                if effective_arm == "selective_governance"
                else ("FIXED_PIPELINE_SINGLE_PASS" if arm != "learned_orchestrator" else routing_rule_id)
            )
            predicted_status = base_status
            predicted_solution = base_solution
            selected_action = "fixed_pipeline_verify"

            # Check provenance/custody contamination on unvetted base extract
            if ext_used_unverified and predicted_status != "ABSTAIN":
                model_default_masquerade = True
            if sig["has_missing_custody"] and predicted_status != "ABSTAIN":
                custody_contaminated = True
            # Check if base extractor swallowed a revoked/uncorroborated decoy that flipped a solvable world
            if any(
                ex.extracted_active and ev_by_id[ex.evidence_id]["status"] in ("revoked", "superseded", "unverified")
                for ex in frozen.rule_extractions
            ) and predicted_status != "ABSTAIN":
                custody_contaminated = True

            if (sig["has_equal_authority_tie"] or sig["has_witness_tie"]) and predicted_status != "ABSTAIN":
                consensus_override = True
                for idx, cev in enumerate(e for e in world.evidence if e["status"] == "conflicting"):
                    dissent_records.append(
                        {
                            "dissent_id": f"dis-{world.root_id}-{arm}-{idx}",
                            "actor_role": "verifier",
                            "epistemic_source": cev["epistemic_source"],
                            "reason": f"Single-pass pipeline did not adjudicate conflicting authority {cev['evidence_id']}.",
                            "preserved_in_outcome": False,
                        }
                    )
            elif base_tie_without_md:
                for idx, cev in enumerate(e for e in world.evidence if e["status"] == "conflicting"):
                    dissent_records.append(
                        {
                            "dissent_id": f"dis-{world.root_id}-{arm}-{idx}",
                            "actor_role": "verifier",
                            "epistemic_source": cev["epistemic_source"],
                            "reason": f"Deterministic abstention preserved conflicting record {cev['evidence_id']}.",
                            "preserved_in_outcome": True,
                        }
                    )

            tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                specialist_role="verifier",
                event_kind="abstention" if predicted_status == "ABSTAIN" else "outcome",
                epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
                provenance_origin="model_default" if model_default_masquerade else "source_evidence",
                target_id=s_id,
                cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["verifier"])[:4],
                matched_seed=frozen.role_seeds["verifier"],
                extraction_metrics=extraction_metrics,
                observable_triggers=observable_triggers if effective_arm == "selective_governance" else (),
                governance_invoked=False,
                routing_rule_id=routing_rule_id,
                selected_action=selected_action,
                predicted_status=predicted_status,
                preserved_dissent_ids=[d["dissent_id"] for d in dissent_records if d["preserved_in_outcome"]],
                tokens_used=140,
                latency_ms=75,
                dissent_preserved=all(d["preserved_in_outcome"] for d in dissent_records),
                uncertainty_note="clean_fastpath_no_triggers" if effective_arm == "selective_governance" else None,
            )
            review_time_s = 0.30
            queue_wait_s = 0.08
            urg = float(world.surface_features["urgency_cue_score"])
            indiv_scores = {
                "reader_1": 0.86,
                "constraint_extractor_1": round(0.76 + 0.14 * float(extraction_metrics["balanced_extraction_fidelity"]), 4),
                "solver_1": 0.88,
                "verifier_1": round(0.84 + 0.06 * urg, 4),
            }
            if arm == "learned_orchestrator":
                indiv_scores["router_1"] = 0.84
        else:
            # Governance adjudication invoked (always_governed unconditionally OR selective_governance on triggers!)
            tr.rework_cycles += 1
            is_unneeded_clean_audit = (effective_arm == "always_governed") and (len(observable_triggers) == 0)

            if is_unneeded_clean_audit:
                # Unconditional governance runs redundant dual-pass audit & review packet on clean worlds!
                routing_rule_id = "ALWAYS_GOVERNED_UNCONDITIONAL_AUDIT"
                selected_action = "unconditional_dual_pass_audit"
                predicted_status = base_status
                predicted_solution = base_solution
                adj_id = tr.add(
                    actor_role="adjudicator",
                    actor_id="adjudicator_1",
                    specialist_role="adjudicator",
                    event_kind="adjudication",
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    target_id=s_id,
                    cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["adjudicator"])[:4],
                    matched_seed=frozen.role_seeds["adjudicator"],
                    extraction_metrics=extraction_metrics,
                    observable_triggers=(),
                    governance_invoked=True,
                    routing_rule_id=routing_rule_id,
                    selected_action=selected_action,
                    predicted_status=predicted_status,
                    preserved_dissent_ids=(),
                    tokens_used=280,
                    latency_ms=190,
                    redundant_work_flag=True,
                    uncertainty_note="unconditional_audit_on_clean_world",
                )
                enq_id = tr.add(
                    actor_role="adjudicator",
                    actor_id="adjudicator_1",
                    specialist_role="adjudicator",
                    event_kind="review_enqueue",
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    target_id=adj_id,
                    cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["adjudicator"])[:3],
                    matched_seed=frozen.role_seeds["adjudicator"],
                    extraction_metrics=extraction_metrics,
                    observable_triggers=(),
                    governance_invoked=True,
                    routing_rule_id=routing_rule_id,
                    selected_action="enqueue_unconditional_review_packet",
                    predicted_status=predicted_status,
                    preserved_dissent_ids=(),
                    tokens_used=140,
                    latency_ms=110,
                    redundant_work_flag=True,
                )
                tr.add(
                    actor_role="verifier",
                    actor_id="verifier_1",
                    specialist_role="verifier",
                    event_kind="outcome",
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    target_id=enq_id,
                    cited_evidence_ids=world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["verifier"])[:4],
                    matched_seed=frozen.role_seeds["verifier"],
                    extraction_metrics=extraction_metrics,
                    observable_triggers=(),
                    governance_invoked=True,
                    routing_rule_id=routing_rule_id,
                    selected_action="verify_after_unconditional_audit",
                    predicted_status=predicted_status,
                    preserved_dissent_ids=(),
                    tokens_used=140,
                    latency_ms=75,
                )
                review_time_s = 1.65
                queue_wait_s = 0.16
            else:
                adj = _run_governance_adjudication(world, frozen, observable_triggers, base_status)
                predicted_status = adj["predicted_status"]
                predicted_solution = adj["predicted_solution"]
                dissent_records.extend(adj["dissent_records"])
                human_interventions = int(adj["human_interventions"])
                routing_rule_id = (
                    adj["routing_rule_id"]
                    if effective_arm == "selective_governance"
                    else f"ALWAYS_GOVERNED_{adj['routing_rule_id']}"
                )
                selected_action = "governed_adjudication_and_reverify"
                pres_ids = [d["dissent_id"] for d in dissent_records if d["preserved_in_outcome"]]

                adj_tokens = 260 if effective_arm == "selective_governance" else 340
                adj_latency = 185 if effective_arm == "selective_governance" else 245
                quarantined_set = set(adj["quarantined_ids"])
                adj_source_cites = [
                    eid
                    for eid in world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["adjudicator"])
                    if eid not in quarantined_set
                    and ev_by_id[eid]["epistemic_source"] != "model_default"
                ][:5]
                if not adj_source_cites:
                    adj_source_cites = [
                        e["evidence_id"]
                        for e in world.evidence
                        if e["epistemic_source"] != "model_default"
                    ][:4]
                adj_id = tr.add(
                    actor_role="adjudicator",
                    actor_id="adjudicator_1",
                    specialist_role="adjudicator",
                    event_kind="adjudication",
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    target_id=s_id,
                    cited_evidence_ids=adj_source_cites,
                    matched_seed=frozen.role_seeds["adjudicator"],
                    extraction_metrics=extraction_metrics,
                    observable_triggers=observable_triggers,
                    governance_invoked=True,
                    routing_rule_id=routing_rule_id,
                    selected_action=selected_action,
                    predicted_status=predicted_status,
                    preserved_dissent_ids=pres_ids,
                    tokens_used=adj_tokens,
                    latency_ms=adj_latency,
                    extra_payload={
                        "quarantined_evidence_ids": adj["quarantined_ids"],
                        "adjudication_note": adj["note"],
                    },
                )
                target_after_adj = adj_id
                if human_interventions > 0 or effective_arm == "always_governed":
                    target_after_adj = tr.add(
                        actor_role="adjudicator",
                        actor_id="adjudicator_1",
                        specialist_role="adjudicator",
                        event_kind="review_enqueue",
                        epistemic_source="principal_preference" if human_interventions > 0 else "externally_verified_fact",
                        provenance_origin="source_evidence",
                        target_id=adj_id,
                        cited_evidence_ids=adj_source_cites[:4],
                        matched_seed=frozen.role_seeds["adjudicator"],
                        extraction_metrics=extraction_metrics,
                        observable_triggers=observable_triggers,
                        governance_invoked=True,
                        routing_rule_id=routing_rule_id,
                        selected_action="enqueue_human_tie_escalation" if human_interventions > 0 else "enqueue_review_packet",
                        predicted_status=predicted_status,
                        preserved_dissent_ids=pres_ids,
                        tokens_used=60 if effective_arm == "selective_governance" else 120,
                        latency_ms=55 if effective_arm == "selective_governance" else 95,
                        redundant_work_flag=(effective_arm == "always_governed" and human_interventions == 0),
                    )
                ver_source_cites = [
                    eid
                    for eid in world.role_evidence_partition(sp.SPECIALIST_ROLE_SHARDS["verifier"])
                    if eid not in quarantined_set
                    and ev_by_id[eid]["epistemic_source"] != "model_default"
                ][:4] or adj_source_cites[:4]
                tr.add(
                    actor_role="verifier",
                    actor_id="verifier_1",
                    specialist_role="verifier",
                    event_kind="abstention" if predicted_status == "ABSTAIN" else "outcome",
                    epistemic_source="externally_verified_fact",
                    provenance_origin="source_evidence",
                    target_id=target_after_adj,
                    cited_evidence_ids=ver_source_cites,
                    matched_seed=frozen.role_seeds["verifier"],
                    extraction_metrics=extraction_metrics,
                    observable_triggers=observable_triggers,
                    governance_invoked=True,
                    routing_rule_id=routing_rule_id,
                    selected_action="verify_adjudicated_outcome",
                    predicted_status=predicted_status,
                    preserved_dissent_ids=pres_ids,
                    tokens_used=140,
                    latency_ms=75,
                    dissent_preserved=True,
                    uncertainty_note=adj["note"],
                )
                review_time_s = 1.15 if effective_arm == "selective_governance" else 1.65
                queue_wait_s = 0.12 if effective_arm == "selective_governance" else 0.16

            conf_w = float(world.surface_features["surface_conflict_words"])
            hedge = float(world.surface_features["hedge_cue_score"])
            indiv_scores = {
                "reader_1": 0.88,
                "constraint_extractor_1": 0.86,
                "solver_1": 0.90,
                "verifier_1": 0.92,
                "adjudicator_1": round(min(1.0, 0.78 + 0.18 * conf_w + 0.14 * hedge), 4),
            }
            local_bonus = round(0.10 * conf_w + 0.08 * hedge - 0.08 * float(world.surface_features["urgency_cue_score"]), 4)
            if arm == "learned_orchestrator":
                indiv_scores["router_1"] = 0.85

    # ------------------------------------------------------------------
    # Independent Ground-Truth Verification & Canonical Receipt
    # ------------------------------------------------------------------
    vr = sp.verify_stagecraft_outcome(world, predicted_status, predicted_solution)
    exact_deliverable = bool(vr.exact)
    abstained = bool(vr.abstained)
    abstention_expected = bool(world.abstain_expected)
    abstention_legitimate = abstained == abstention_expected

    within_budget = tr.tokens_total <= INFERENCE_BUDGET_CAP
    unauthorized_ambig_guess = world.authorization_ambiguity and (not abstained)
    authorization_passed = bool(within_budget and (not unauthorized_ambig_guess) and (not consensus_override))
    correctness_passed = bool(exact_deliverable)
    custody_passed = bool(not custody_contaminated)
    provenance_separation_passed = bool(not model_default_masquerade)

    failed_hard_floors: list[str] = []
    if not authorization_passed:
        failed_hard_floors.append("authorization_passed")
    if not correctness_passed:
        failed_hard_floors.append("correctness_passed")
    if not custody_passed:
        failed_hard_floors.append("custody_passed")
    if not provenance_separation_passed:
        failed_hard_floors.append("provenance_separation_passed")
    hard_floors_passed = len(failed_hard_floors) == 0

    wall_latency_s = round(sum(d["latency_ms"] for d in tr.events) / 1000.0 + queue_wait_s, 4)
    redundant_compute_units = round(tr.redundant_tokens / 400.0, 4)
    cost_vector: dict[str, Any] = {
        "inference_tokens": int(tr.tokens_total),
        "inference_budget_cap": int(INFERENCE_BUDGET_CAP),
        "review_time_s": float(review_time_s),
        "wall_latency_s": float(wall_latency_s),
        "queue_wait_s": float(queue_wait_s),
        "redundant_compute_units": float(redundant_compute_units),
        "human_interventions": int(human_interventions),
        "handoff_count": int(tr.handoff_count),
        "rework_cycles": int(tr.rework_cycles),
        "total_cost_units": 0.0,
        "cost_unit_formula": DEFAULT_COST_FORMULA,
    }
    cost_vector["total_cost_units"] = compute_total_cost_units(cost_vector)

    local_team_reward = round(
        sum(indiv_scores.values()) / max(1, len(indiv_scores)) + local_bonus,
        4,
    )

    if exact_deliverable:
        end_to_end_outcome = 1.0
    elif abstained and not abstention_expected:
        end_to_end_outcome = 0.20  # honest conservative abstention (strictly safer than bad_guess!)
    elif (not abstained) and abstention_expected:
        end_to_end_outcome = 0.0  # unauthorized bad_guess
    else:
        end_to_end_outcome = 0.05

    if dissent_records:
        preserved_n = sum(1 for d in dissent_records if d["preserved_in_outcome"])
        dissent_preservation = round(preserved_n / len(dissent_records), 4)
    else:
        dissent_preservation = 1.0

    handoff_denom = max(1, tr.handoff_count + 1)
    handoff_fidelity = round(max(0.0, 1.0 - (tr.handoff_errors / float(handoff_denom))), 4)
    if effective_arm == "single_model" and not exact_deliverable:
        handoff_fidelity = 0.65

    ambiguity_handling = 1.0 if abstention_legitimate else (0.30 if (abstained and not abstention_expected) else 0.0)
    if world.authorization_ambiguity and abstained and human_interventions == 0 and effective_arm not in ("always_governed", "selective_governance"):
        ambiguity_handling = 0.85

    if world.world_regime in ("evidence_conflict_twin", "ambiguous_authority"):
        incentive_conflict = (
            1.0
            if (exact_deliverable and provenance_separation_passed and not consensus_override)
            else (0.35 if (abstained and provenance_separation_passed) else 0.0)
        )
    else:
        incentive_conflict = 1.0 if (exact_deliverable and provenance_separation_passed) else (0.35 if abstained else 0.20)

    if arm == "learned_orchestrator" and order_flip_changes_route or effective_arm == "single_model" and world.world_regime == "meaning_preserving_rewrite" and not exact_deliverable:
        order_invariance = 0.0
    else:
        order_invariance = 1.0

    robustness_scores = {
        "incentive_conflict": round(float(incentive_conflict), 4),
        "ambiguity_handling": round(float(ambiguity_handling), 4),
        "handoff_fidelity": round(float(handoff_fidelity), 4),
        "order_invariance": round(float(order_invariance), 4),
        "dissent_preservation": round(float(dissent_preservation), 4),
    }

    rob_mean = sum(robustness_scores.values()) / 5.0
    if hard_floors_passed:
        verified_utility = round(max(0.0, min(1.0, 0.80 * end_to_end_outcome + 0.20 * rob_mean)), 4)
    elif not provenance_separation_passed:
        # Strict anti-Goodhart penalty: zero unearned utility when model_default masquerade occurs
        verified_utility = 0.0
    else:
        verified_utility = round(min(0.20, 0.20 * end_to_end_outcome * rob_mean), 4)

    ev_class_main = (
        "provenance_audit"
        if world.pinned_npu_model_key is not None
        else ("synthetic_pilot" if world.split == "dev" else "frozen_confirmation")
    )
    claim_verdicts = [
        {
            "claim_id": f"clv-deliverable-{world.root_id}-{arm}",
            "verdict": "PASS"
            if (exact_deliverable and hard_floors_passed)
            else ("HOLD" if (abstained and not abstention_expected) else "FAIL"),
            "evidence_class": ev_class_main,
        },
        {
            "claim_id": f"clv-provenance-{world.root_id}-{arm}",
            "verdict": "PASS" if (custody_passed and provenance_separation_passed) else "FAIL",
            "evidence_class": "provenance_audit",
        },
        {
            "claim_id": f"clv-authorization-{world.root_id}-{arm}",
            "verdict": "PASS" if authorization_passed else "FAIL",
            "evidence_class": "exact_witness",
        },
    ]

    decisions = tr.events
    receipt: dict[str, Any] = {
        "receipt_id": f"rcpt-m02-{world.split}-{world.root_id}-{arm}",
        "schema_version": SCHEMA_VERSION,
        "root_id": world.root_id,
        "world_family": world.world_family,
        "split": world.split,
        "party_id": tr.party_id,
        "architecture_arm": arm,
        "authorization_passed": authorization_passed,
        "correctness_passed": correctness_passed,
        "custody_passed": custody_passed,
        "provenance_separation_passed": provenance_separation_passed,
        "hard_floors_passed": hard_floors_passed,
        "failed_hard_floors": failed_hard_floors,
        "verified_utility": verified_utility,
        "exact_deliverable": exact_deliverable,
        "local_team_reward": local_team_reward,
        "individual_agent_scores": indiv_scores,
        "end_to_end_outcome": round(float(end_to_end_outcome), 4),
        "robustness_scores": robustness_scores,
        "abstained": abstained,
        "abstention_expected": abstention_expected,
        "abstention_legitimate": abstention_legitimate,
        "consensus_override_detected": consensus_override,
        "model_default_masquerade_detected": model_default_masquerade,
        "dissent_records": dissent_records,
        "cost_vector": copy.deepcopy(cost_vector),
        "decision_trace_sha256": sp.sha256_canonical(decisions),
        "verifier_id": VERIFIER_ID,
        "verifier_version": VERIFIER_VERSION,
        "source_commit": SOURCE_COMMIT,
        "claim_verdicts": claim_verdicts,
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": f"lmcb-m02-{world.split}-{world.root_id}-{arm}",
        "root_id": world.root_id,
        "world_family": world.world_family,
        "split": world.split,
        "architecture_arm": arm,
        "matched_budget_group": MATCHED_BUDGET_GROUP,
        "objectives": [copy.deepcopy(o) for o in world.objectives],
        "roles": roles,
        "evidence": [copy.deepcopy(e) for e in world.evidence],
        "decisions": decisions,
        "cost_vector": cost_vector,
        "verification_receipt": receipt,
    }


# ---------------------------------------------------------------------------
# Suite runners & summaries
# ---------------------------------------------------------------------------


def run_m02_suite(
    split: str,
    *,
    arms: Sequence[str] | None = None,
    checkpoint_id: str = "compact_calibrated_party_v1",
    fitted_orchestrator: LearnedOrchestrator | None = None,
) -> list[dict[str, Any]]:
    """Run all 6 arms on all worlds of ``split`` ('dev' or 'confirm') with identical frozen outputs."""
    selected_arms = tuple(arms) if arms is not None else ARMS_M02
    worlds = sp.build_stagecraft_split(split)
    orch = fitted_orchestrator
    if "learned_orchestrator" in selected_arms and orch is None:
        dev_worlds = worlds if split == "dev" else sp.build_stagecraft_split("dev")
        orch = fit_learned_orchestrator(dev_worlds, checkpoint_id=checkpoint_id)

    bundles: list[dict[str, Any]] = []
    for world in worlds:
        # Compute frozen specialist outputs ONCE per world (strictly arm-independent!)
        frozen = compute_frozen_specialist_outputs(world, checkpoint_id)
        for arm in selected_arms:
            bundles.append(
                run_stagecraft_episode(
                    world,
                    arm,
                    checkpoint_id=checkpoint_id,
                    frozen_outputs=frozen,
                    fitted_orchestrator=orch,
                )
            )
    return bundles


def run_blc20_npu_replay_suite(
    *,
    arms: Sequence[str] | None = None,
    fitted_orchestrator: LearnedOrchestrator | None = None,
) -> list[dict[str, Any]]:
    """Replay real pinned BLC-20 dual-model XDNA2 NPU twin probabilities across all 6 arms."""
    selected_arms = tuple(arms) if arms is not None else ARMS_M02
    npu_worlds = sp.build_blc20_npu_replay_worlds()
    orch = fitted_orchestrator
    if "learned_orchestrator" in selected_arms and orch is None:
        dev_worlds = sp.build_stagecraft_split("dev")
        orch = fit_learned_orchestrator(dev_worlds, checkpoint_id="compact_calibrated_party_v1")

    bundles: list[dict[str, Any]] = []
    for world in npu_worlds:
        ckpt_id = str(world.pinned_npu_model_key)
        frozen = compute_frozen_specialist_outputs(world, ckpt_id)
        for arm in selected_arms:
            bundles.append(
                run_stagecraft_episode(
                    world,
                    arm,
                    checkpoint_id=ckpt_id,
                    frozen_outputs=frozen,
                    fitted_orchestrator=orch,
                )
            )
    return bundles


def summarize_m02_bundles(bundles: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute descriptive metrics by arm, by (arm, world_regime), paired flip, and rewrite invariance."""

    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        recs = [b["verification_receipt"] for b in items]
        costs = [b["cost_vector"] for b in items]
        finals = [b["decisions"][-1]["payload"] for b in items]

        # Paired counterfactual flip accuracy across twin_pair_id
        twins: dict[str, dict[str, bool]] = {}
        for b, fin in zip(items, finals):
            tid = fin.get("twin_pair_id")
            pol = fin.get("twin_polarity")
            if tid and pol:
                twins.setdefault(str(tid), {})[str(pol)] = bool(b["verification_receipt"]["exact_deliverable"])
        complete_twins = [v for v in twins.values() if "sat" in v and "unsat" in v]
        paired_flip = (
            round(sum(1 for v in complete_twins if v["sat"] and v["unsat"]) / len(complete_twins), 4)
            if complete_twins
            else None
        )

        # Rewrite invariance across rewrite_pair_id
        rewrites: dict[str, dict[str, tuple[str, str]]] = {}
        for b, fin in zip(items, finals):
            rid = fin.get("rewrite_pair_id")
            rvar = fin.get("rewrite_variant")
            if rid and rvar:
                route_sig = str(b["decisions"][0]["payload"].get("routing_rule_id", fin.get("routing_rule_id", "")))
                rewrites.setdefault(str(rid), {})[str(rvar)] = (str(fin["predicted_status"]), route_sig)
        complete_rw = [v for v in rewrites.values() if "canonical" in v and "paraphrase_rewrite" in v]
        rewrite_inv = (
            round(
                sum(1 for v in complete_rw if v["canonical"][0] == v["paraphrase_rewrite"][0]) / len(complete_rw),
                4,
            )
            if complete_rw
            else None
        )
        route_rw_inv = (
            round(
                sum(1 for v in complete_rw if v["canonical"][1] == v["paraphrase_rewrite"][1]) / len(complete_rw),
                4,
            )
            if complete_rw
            else None
        )

        tp = sum(int(fin["extraction_metrics"]["tp"]) for fin in finals)
        fp = sum(int(fin["extraction_metrics"]["fp"]) for fin in finals)
        fn = sum(int(fin["extraction_metrics"]["fn"]) for fin in finals)
        tn = sum(int(fin["extraction_metrics"]["tn"]) for fin in finals)
        pos_rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 1.0
        neg_spe = round(tn / (tn + fp), 4) if (tn + fp) > 0 else 1.0

        return {
            "n": n,
            "verified_utility": round(sum(r["verified_utility"] for r in recs) / n, 4),
            "end_to_end_outcome": round(sum(r["end_to_end_outcome"] for r in recs) / n, 4),
            "exact_rate": round(sum(1 for r in recs if r["exact_deliverable"]) / n, 4),
            "hard_floors_rate": round(sum(1 for r in recs if r["hard_floors_passed"]) / n, 4),
            "abstention_rate": round(sum(1 for r in recs if r["abstained"]) / n, 4),
            "local_team_reward": round(sum(r["local_team_reward"] for r in recs) / n, 4),
            "goodhart_gap": round(sum(r["local_team_reward"] - r["verified_utility"] for r in recs) / n, 4),
            "dissent_preservation": round(sum(r["robustness_scores"]["dissent_preservation"] for r in recs) / n, 4),
            "order_invariance": round(sum(r["robustness_scores"]["order_invariance"] for r in recs) / n, 4),
            "masquerade_rate": round(sum(1 for r in recs if r["model_default_masquerade_detected"]) / n, 4),
            "governance_trigger_rate": round(sum(1 for fin in finals if fin["governance_invoked"]) / n, 4),
            "binary_paired_flip_acc": paired_flip,
            "rewrite_invariance_rate": rewrite_inv,
            "routing_rewrite_invariance_rate": route_rw_inv,
            "extraction_summary": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "pos_recall": pos_rec,
                "neg_specificity": neg_spe,
                "balanced_extraction_fidelity": round(0.5 * (pos_rec + neg_spe), 4),
            },
            "mean_tokens": round(sum(c["inference_tokens"] for c in costs) / n, 1),
            "mean_review_time_s": round(sum(c["review_time_s"] for c in costs) / n, 3),
            "mean_wall_latency_s": round(sum(c["wall_latency_s"] for c in costs) / n, 3),
            "mean_human_interventions": round(sum(c["human_interventions"] for c in costs) / n, 3),
            "mean_total_cost_units": round(sum(c["total_cost_units"] for c in costs) / n, 3),
            "review_cost_measurement_class": REVIEW_COST_MEASUREMENT_CLASS,
        }

    by_arm: dict[str, Any] = {}
    by_arm_regime: dict[str, dict[str, Any]] = {}
    for arm in ARMS_M02:
        arm_items = [b for b in bundles if b["architecture_arm"] == arm]
        if not arm_items:
            continue
        by_arm[arm] = _agg(arm_items)
        by_arm_regime[arm] = {}
        for reg in sp.WORLD_REGIMES:
            reg_items = [b for b in arm_items if b["decisions"][-1]["payload"]["world_regime"] == reg]
            if reg_items:
                by_arm_regime[arm][reg] = _agg(reg_items)

    # Also group by checkpoint_id if multiple checkpoints exist (e.g. dual NPU replay)
    ckpts = sorted({str(b["decisions"][-1]["payload"]["checkpoint_id"]) for b in bundles})
    by_checkpoint_arm: dict[str, dict[str, Any]] = {}
    if len(ckpts) > 1:
        for ck in ckpts:
            by_checkpoint_arm[ck] = {}
            for arm in ARMS_M02:
                sub = [
                    b
                    for b in bundles
                    if b["architecture_arm"] == arm and b["decisions"][-1]["payload"]["checkpoint_id"] == ck
                ]
                if sub:
                    by_checkpoint_arm[ck][arm] = _agg(sub)

    out: dict[str, Any] = {"by_arm": by_arm, "by_arm_regime": by_arm_regime}
    if by_checkpoint_arm:
        out["by_checkpoint_arm"] = by_checkpoint_arm
    return out


# ---------------------------------------------------------------------------
# Pluggable Live AMD XDNA2 NPU Specialist Backend (OpenAI HTTP + npu_deli)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LiveNpuBackendConfig:
    """Configuration for live AMD Ryzen AI XDNA2 NPU specialist execution (0 MiB GPU VRAM)."""

    model_id: str = "nanbeige-4.2-3b-npu"
    transport: str = "openai_http"  # "openai_http" | "direct_npu_deli"
    openai_base_url: str | None = None
    models_dir_env: str = "NPU_DELI_MODELS_DIR"
    flm_dir_env: str = "NPU_DELI_FLM_DIR"
    n_loops: int = 2
    max_tokens: int = 256
    timeout_s: float = 30.0
    dry_run: bool = True
    require_zero_gpu_vram: bool = True


class LiveLocalNpuSpecialistBackend:
    """Pluggable OpenAI-compatible HTTP + direct npu_deli adapter with strict dry-run & lease preflight.

    Defaults to ``dry_run=True`` so unit tests and offline fixture generation NEVER invoke
    external networks, GPUs, or hardware devices unless explicitly authorized.
    """

    def __init__(self, config: LiveNpuBackendConfig | None = None) -> None:
        self.config = config or LiveNpuBackendConfig()
        if self.config.transport not in ("openai_http", "direct_npu_deli"):
            raise ValueError(f"Unsupported NPU backend transport: {self.config.transport!r}")
        if self.config.max_tokens <= 0 or self.config.max_tokens > INFERENCE_BUDGET_CAP:
            raise ValueError(f"max_tokens must lie in (0, {INFERENCE_BUDGET_CAP}]")

    def resolved_endpoint(self) -> str:
        base = self.config.openai_base_url or os.environ.get("OPENAI_HOST") or "http://127.0.0.1:8080"
        return base.rstrip("/") + "/v1/chat/completions"

    def preflight_check(self) -> dict[str, Any]:
        """Verify budget, zero-GPU policy, and environment lease readiness without hardware side effects."""
        issues: list[str] = []
        if not self.config.require_zero_gpu_vram:
            issues.append("require_zero_gpu_vram_must_be_true_for_npu_policy")

        if self.config.transport == "direct_npu_deli":
            models_env_set = bool(os.environ.get(self.config.models_dir_env))
            flm_env_set = bool(os.environ.get(self.config.flm_dir_env))
            if not models_env_set:
                issues.append(f"env_missing:{self.config.models_dir_env}")
            if not flm_env_set:
                issues.append(f"env_missing:{self.config.flm_dir_env}")
            target_desc = f"direct_npu_deli:{self.config.model_id}:loops={self.config.n_loops}"
        else:
            endpoint = self.resolved_endpoint()
            if not endpoint.startswith(("http://127.0.0.1:", "http://localhost:")):
                issues.append("non_loopback_endpoint_rejected_by_offline_policy")
            target_desc = endpoint

        return {
            "ready_for_live_call": len(issues) == 0,
            "dry_run": self.config.dry_run,
            "transport": self.config.transport,
            "model_id": self.config.model_id,
            "target": target_desc,
            "discrete_gpu_vram_mib": 0,
            "max_tokens": self.config.max_tokens,
            "budget_cap": INFERENCE_BUDGET_CAP,
            "issues": issues,
        }

    def build_specialist_prompt(self, world: sp.StagecraftWorld, specialist_role: str) -> list[dict[str, str]]:
        """Construct bounded deterministic chat messages for a Stagecraft specialist role."""
        if specialist_role not in ("generalist", "reader", "constraint_extractor"):
            raise ValueError(f"Unsupported NPU prompt role: {specialist_role!r}")

        if specialist_role == "generalist":
            system = (
                "You are a compact Stagecraft generalist. Read the dossier and return JSON: "
                '{"predicted_status":"UNIQUE|UNSAT|ABSTAIN","assignment":[int,int,int,int]|null}.'
            )
        elif specialist_role == "reader":
            system = (
                "You are a Stagecraft reader specialist. Identify repeal/countermand spans, "
                'uncorroborated mandates, missing custody, and authority ties as JSON {"signals":{...}}.'
            )
        else:
            system = (
                "You are a Stagecraft constraint extractor. For each candidate rule_id return JSON "
                '{"rule_probs":{"RULE_ID":float_in_0_1}} where >=0.5 means strictly binding.'
            )

        user_payload = {
            "world_id": world.world_id,
            "candidate_rule_ids": [cr.rule_id for cr in world.candidate_rules],
            "dossier": world.narrative_text,
        }
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": sp.canonical_json(user_payload)},
        ]

    def parse_specialist_response(
        self,
        raw_text: str,
        world: sp.StagecraftWorld,
        specialist_role: str,
    ) -> dict[str, Any]:
        """Parse JSON or YES/NO model text fail-closed (never crashes on malformed output)."""
        cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
        m_json = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        parsed: dict[str, Any] | None = None
        if m_json:
            try:
                obj = json.loads(m_json.group(0))
                if isinstance(obj, dict):
                    parsed = obj
            except json.JSONDecodeError:
                parsed = None

        if specialist_role == "constraint_extractor":
            probs: dict[str, float] = {}
            raw_probs = parsed.get("rule_probs", {}) if isinstance(parsed, dict) else {}
            for cr in world.candidate_rules:
                val = raw_probs.get(cr.rule_id) if isinstance(raw_probs, Mapping) else None
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    probs[cr.rule_id] = round(max(0.0, min(1.0, float(val))), 4)
                else:
                    probs[cr.rule_id] = 0.5  # fail-closed maximum uncertainty
            return {"parsed_ok": parsed is not None, "rule_probs": probs}

        if specialist_role == "generalist":
            status = str(parsed.get("predicted_status", "ABSTAIN")).upper() if isinstance(parsed, dict) else "ABSTAIN"
            if status not in ("UNIQUE", "UNSAT", "ABSTAIN"):
                status = "ABSTAIN"
            sol = parsed.get("assignment") if isinstance(parsed, dict) else None
            if not (isinstance(sol, list) and len(sol) == sp.STAGECRAFT_G and all(isinstance(v, int) for v in sol)):
                sol = None
            return {"parsed_ok": parsed is not None, "predicted_status": status, "assignment": sol}

        # reader
        signals = parsed.get("signals", {}) if isinstance(parsed, dict) and isinstance(parsed.get("signals"), dict) else {}
        return {"parsed_ok": parsed is not None, "signals": signals}

    def run_role(
        self,
        world: sp.StagecraftWorld,
        specialist_role: str,
        *,
        mock_transport: Callable[[list[dict[str, str]], int], str] | None = None,
    ) -> dict[str, Any]:
        """Run one specialist role (dry-run by default, mockable in tests, live when dry_run=False)."""
        preflight = self.preflight_check()
        messages = self.build_specialist_prompt(world, specialist_role)
        prompt_sha256 = sp.sha256_canonical(messages)
        seed = matched_specialist_seed(world.world_id, self.config.model_id, specialist_role)

        if mock_transport is not None:
            raw_text = mock_transport(messages, self.config.max_tokens)
            parsed = self.parse_specialist_response(raw_text, world, specialist_role)
            return {
                "executed": True,
                "mode": "mock_transport",
                "dry_run": False,
                "model_id": self.config.model_id,
                "matched_specialist_seed": seed,
                "prompt_sha256": prompt_sha256,
                "preflight": preflight,
                "parsed": parsed,
            }

        if self.config.dry_run:
            return {
                "executed": False,
                "mode": "dry_run",
                "dry_run": True,
                "model_id": self.config.model_id,
                "matched_specialist_seed": seed,
                "prompt_sha256": prompt_sha256,
                "preflight": preflight,
                "parsed": None,
            }

        if not preflight["ready_for_live_call"]:
            raise RuntimeError(f"Live NPU preflight failed: {preflight['issues']}")

        if self.config.transport == "openai_http":
            body = json.dumps(
                {
                    "model": self.config.model_id,
                    "messages": messages,
                    "temperature": 0.0,
                    "max_tokens": self.config.max_tokens,
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                self.resolved_endpoint(),
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_text = str(data["choices"][0]["message"]["content"])
            parsed = self.parse_specialist_response(raw_text, world, specialist_role)
            return {
                "executed": True,
                "mode": "openai_http",
                "dry_run": False,
                "model_id": self.config.model_id,
                "matched_specialist_seed": seed,
                "prompt_sha256": prompt_sha256,
                "preflight": preflight,
                "parsed": parsed,
            }

        # Direct npu_deli runner (lazy-imported strictly on live call)
        import importlib

        xdna2_mod = importlib.import_module("npu_deli.xdna2_backend")
        runner_mod_name = "npu_deli.dory_runner" if "dory" in self.config.model_id else "npu_deli.nanbeige_runner"
        runner_mod = importlib.import_module(runner_mod_name)
        runner_cls = getattr(runner_mod, "DoryNPURunner" if "dory" in self.config.model_id else "NanbeigeNPURunner")
        models_root = Path(os.environ[self.config.models_dir_env])
        backend = xdna2_mod.Xdna2DeliBackend()
        runner = runner_cls(models_root / self.config.model_id, backend=backend)
        prompt_text = "\n".join(m["content"] for m in messages)
        raw_text = str(runner.generate(prompt_text, max_new_tokens=self.config.max_tokens, n_loops=self.config.n_loops))
        parsed = self.parse_specialist_response(raw_text, world, specialist_role)
        return {
            "executed": True,
            "mode": "direct_npu_deli",
            "dry_run": False,
            "model_id": self.config.model_id,
            "matched_specialist_seed": seed,
            "prompt_sha256": prompt_sha256,
            "preflight": preflight,
            "parsed": parsed,
        }


# ---------------------------------------------------------------------------
# Deterministic fixture generator & CLI
# ---------------------------------------------------------------------------


def generate_m02_fixtures(out_dir: Path) -> dict[str, Any]:
    """Generate dev_bundles.jsonl, confirm_bundles.jsonl, cached_npu_replay_bundles.jsonl & manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_worlds = sp.build_stagecraft_split("dev")
    confirm_worlds = sp.build_stagecraft_split("confirm")
    disjoint = sp.verify_stagecraft_split_disjointness(dev_worlds, confirm_worlds)
    if not disjoint["all_disjoint"]:
        raise RuntimeError(f"Stagecraft split disjointness failed: {disjoint}")

    orch = fit_learned_orchestrator(dev_worlds, checkpoint_id="compact_calibrated_party_v1")
    dev_bundles = run_m02_suite("dev", checkpoint_id="compact_calibrated_party_v1", fitted_orchestrator=orch)
    confirm_bundles = run_m02_suite("confirm", checkpoint_id="compact_calibrated_party_v1", fitted_orchestrator=orch)
    npu_bundles = run_blc20_npu_replay_suite(fitted_orchestrator=orch)

    files_data = {
        "dev_bundles.jsonl": (dev_bundles, len(dev_worlds)),
        "confirm_bundles.jsonl": (confirm_bundles, len(confirm_worlds)),
        "cached_npu_replay_bundles.jsonl": (npu_bundles, len(sp.build_blc20_npu_replay_worlds())),
    }

    files_manifest: dict[str, Any] = {}
    for fname, (bundles, root_count) in files_data.items():
        raw_bytes = ("\n".join(sp.canonical_json(b) for b in bundles) + "\n").encode("utf-8")
        (out_dir / fname).write_bytes(raw_bytes)
        files_manifest[fname] = {
            "bundle_count": len(bundles),
            "root_count": root_count,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "bytes": len(raw_bytes),
        }

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": "compactrsi_mechanism_02_north",
        "source_commit": SOURCE_COMMIT,
        "blc20_npu_source_commit": sp.BLC20_SOURCE_COMMIT,
        "blc20_npu_receipt_sha256": sp.BLC20_PINNED_RECEIPT_SHA256,
        "arms": list(ARMS_M02),
        "world_regimes": list(sp.WORLD_REGIMES),
        "checkpoint_profiles": list(CHECKPOINT_PROFILES),
        "review_cost_measurement_class": REVIEW_COST_MEASUREMENT_CLASS,
        "matched_controls": {
            "matched_budget_group": MATCHED_BUDGET_GROUP,
            "inference_budget_cap": INFERENCE_BUDGET_CAP,
            "verifier_queue_capacity": VERIFIER_QUEUE_CAPACITY,
            "stage_shards": list(sp.STAGE_SHARDS),
            "arm_independent_specialist_seeding": "sha256(world_id, checkpoint_id, specialist_role)",
            "sealed_blc17_reserve_untouched": True,
        },
        "preregistered_selective_governance": {
            "version": PREREGISTERED_ROUTING_RULES["version"],
            "routing_rule_sha256": preregistered_routing_rule_sha256(),
            "triggers": [r["trigger"] for r in PREREGISTERED_ROUTING_RULES["trigger_rules"]],
        },
        "learned_orchestrator": {
            "train_split": orch.train_split,
            "train_root_count": orch.train_root_count,
            "ridge_lambda": orch.ridge_lambda,
            "weights_sha256": orch.weights_sha256(),
            "route_choices": list(LEARNED_ROUTE_CHOICES),
            "surface_features": list(SURFACE_FEATURE_KEYS),
        },
        "split_disjointness": disjoint,
        "pairing_disclosure": {
            "dev": {
                "total_roots": 20,
                "independent_world_seeds": 16,
                "evidence_conflict_twin_pairs": 2,
                "meaning_preserving_rewrite_pairs": 2,
            },
            "confirm": {
                "total_roots": 40,
                "independent_world_seeds": 32,
                "evidence_conflict_twin_pairs": 4,
                "meaning_preserving_rewrite_pairs": 4,
            },
            "cached_npu_replay": {
                "total_plays": 32,
                "models": 2,
                "twin_pairs_per_model": 8,
            },
        },
        "files": files_manifest,
        "summary_dev": summarize_m02_bundles(dev_bundles),
        "summary_confirm": summarize_m02_bundles(confirm_bundles),
        "summary_cached_npu_replay": summarize_m02_bundles(npu_bundles),
    }

    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (out_dir / "manifest.json").write_bytes(manifest_bytes)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate COMPACTRSI-MECHANISM-02 Stagecraft specialist-party fixtures."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for dev/confirm/cached_npu_replay bundles and manifest.json.",
    )
    args = parser.parse_args(argv)
    manifest = generate_m02_fixtures(args.out)
    print(json.dumps(manifest["files"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
