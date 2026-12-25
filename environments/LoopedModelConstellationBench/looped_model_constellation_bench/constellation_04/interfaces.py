"""Shared pure-stdlib interface contract for CONSTELLATION-04.

All three subagent modules (role contracts/runner, root-disjoint tasks/controls/
historical receipts, EvalMath frontier scoring/plots) import strictly from this
module so integration is type-safe, deterministic, and conflict-free.

Canonical bundle schema: ``compactrsi.mechanism_01.v1`` (NO parallel schema).
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Canonical Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "compactrsi.mechanism_01.v1"
EXPERIMENT_ID = "CONSTELLATION-04"
SOURCE_COMMIT_NORTH_BASE = "00ba877e9a6d0bc227ac46fddc0cbb879dd6f093"
PIN_MECHANISM_03_COMMIT = "04005a4cdcf4b4fd7141b83dd42ffff03e76e64c"
PIN_BLC21_COMMIT = "805f235debc3394838014013308c94231489cecf"
PIN_AGONIST_04_COMMIT = "1acf840d5c02c8b7d129c08fdc8de194caac1959"
PIN_CB24_COMMIT = "0252cd42f6ef4320854ab067728943eb96f742c7"

ROLE_IDS: tuple[str, ...] = ("bard", "dps", "rogue", "tank")

# Mapping from Constellation-04 party roles to canonical compactrsi.mechanism_01.v1 role_type
PARTY_ROLE_TO_SCHEMA_ROLE_TYPE: dict[str, str] = {
    "bard": "investigator",
    "dps": "curator",
    "rogue": "critic",
    "tank": "verifier",
    "generalist": "generalist",
    "homogeneous_1": "generalist",
    "homogeneous_2": "generalist",
    "homogeneous_3": "generalist",
    "homogeneous_4": "generalist",
    "witness_counter": "curator",
    "verifier": "verifier",
}

DOMAINS: tuple[str, ...] = ("stagecraft", "annotation", "doc_retrieval")

FALSIFYING_CONTROLS: tuple[str, ...] = (
    "redundant_contributors",
    "false_vetoes",
    "correlated_errors",
    "scarce_evidence",
)

TASK_REGIMES_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "stagecraft": (
        "clean_stagecraft",
        "corroborated_charter_n3",
        "redundant_contributors",
        "false_vetoes",
        "correlated_errors",
        "scarce_evidence",
    ),
    "annotation": (
        "clean_grounded_annotation",
        "provenance_conflict_adjudication",
        "redundant_contributors",
        "false_vetoes",
        "correlated_errors",
        "scarce_evidence",
    ),
    "doc_retrieval": (
        "clean_sparse_clause",
        "amendment_supersession",
        "redundant_contributors",
        "false_vetoes",
        "correlated_errors",
        "scarce_evidence",
    ),
}

PRIMARY_TOURNAMENT_ARMS: tuple[str, ...] = (
    "solo",
    "dyad_bard_dps",
    "triad_a_bard_dps_tank",
    "triad_b_bard_dps_rogue",
    "quadrad",
    "matched_budget_homogeneous",
    "fixed_workflow_plus_counter",
)

ROLE_ABLATION_ARMS: tuple[str, ...] = (
    "ablation_dps_rogue_tank",      # drop Bard
    "ablation_dps_tank",            # drop Bard + Rogue
    "ablation_dps_rogue",           # drop Bard + Tank
    "ablation_ungrounded_role_veto",  # negative control: role-label/confidence veto without proof
)

ALL_ARMS: tuple[str, ...] = PRIMARY_TOURNAMENT_ARMS + ROLE_ABLATION_ARMS

# Subset mapping for exact 4-player Shapley value over {bard, dps, rogue, tank}
COALITION_ARM_MAP: dict[frozenset[str], str] = {
    frozenset({"dps"}): "solo",
    frozenset({"bard", "dps"}): "dyad_bard_dps",
    frozenset({"bard", "dps", "tank"}): "triad_a_bard_dps_tank",
    frozenset({"bard", "dps", "rogue"}): "triad_b_bard_dps_rogue",
    frozenset({"bard", "dps", "rogue", "tank"}): "quadrad",
    frozenset({"dps", "rogue", "tank"}): "ablation_dps_rogue_tank",
    frozenset({"dps", "tank"}): "ablation_dps_tank",
    frozenset({"dps", "rogue"}): "ablation_dps_rogue",
}

EVALUATED_REGIMES: tuple[str, ...] = (
    "equal_budget_equal_evidence",
    "scaled_budget_equal_evidence",
    "equal_budget_partitioned_evidence",
)

DEFAULT_EQUAL_BUDGET_TOKENS = 2400
DEFAULT_SCALED_BUDGET_TOKENS = 4800
MESSAGE_HEADER_OVERHEAD_TOKENS = 24
HANDOFF_LATENCY_MS_PER_MSG = 12
FAILED_ATTEMPT_REDUNDANT_UNITS = 0.25

# Explicitly labeled simulated/modeled review-time proxy (NOT measured human time!)
MODELED_REVIEW_TIME_POLICY_S: dict[str, Any] = {
    "is_measured_human_time": False,
    "verified_clean_spot_check_s": 0.25,
    "structured_abstention_triage_s": 0.80,
    "unstructured_abstention_raw_review_s": 1.50,
    "downstream_error_remediation_s": 2.50,
    "false_veto_escalation_triage_s": 0.90,
}

# Canonical EvalMath cost formula (matches spiral_ln.mechanism_contract.DEFAULT_COST_FORMULA)
DEFAULT_COST_FORMULA = (
    "inference_tokens/1000 + 0.5*review_time_s + 0.25*wall_latency_s "
    "+ 0.4*queue_wait_s + 1.5*redundant_compute_units + 5.0*human_interventions"
)


# ---------------------------------------------------------------------------
# Deterministic Hashing & Canonical Serialization
# ---------------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    """Deterministic ASCII JSON rejecting NaN/Inf."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    """SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON representation."""
    return sha256_text(canonical_json(obj))


def compute_composite_cost(
    *,
    inference_tokens: int,
    review_time_s: float,
    wall_latency_s: float,
    queue_wait_s: float,
    redundant_compute_units: float,
    human_interventions: int,
) -> float:
    """Standardized EvalMath composite cost units."""
    val = (
        float(inference_tokens) / 1000.0
        + 0.5 * float(review_time_s)
        + 0.25 * float(wall_latency_s)
        + 0.4 * float(queue_wait_s)
        + 1.5 * float(redundant_compute_units)
        + 5.0 * float(human_interventions)
    )
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"Invalid composite cost: {val}")
    return round(val, 6)


def compute_hw_message_only_cost(
    *,
    inference_tokens: int,
    wall_latency_s: float,
    queue_wait_s: float,
    redundant_compute_units: float,
) -> float:
    """Pure compute + message + redundancy cost (review_time_s=0, human_interventions=0)."""
    return compute_composite_cost(
        inference_tokens=inference_tokens,
        review_time_s=0.0,
        wall_latency_s=wall_latency_s,
        queue_wait_s=queue_wait_s,
        redundant_compute_units=redundant_compute_units,
        human_interventions=0,
    )


# ---------------------------------------------------------------------------
# Core Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidencePacket:
    """Independently sourced, hash-verified evidence packet.

    ``epistemic_source`` strictly follows compactrsi.mechanism_01.v1:
      - ``principal_preference``
      - ``model_default``
      - ``externally_verified_fact``

    ``origin_class`` follows West-02 3-way provenance separation:
      - ``source_evidence``
      - ``model_default``
      - ``generated_suggestion``
    """

    evidence_id: str
    root_id: str
    shard: str  # e.g. "core_spec", "adversarial_audit", "provenance_custody", "amendments", "decoys"
    epistemic_source: str
    origin_class: str
    authority_level: str  # principal_binding | externally_verified | advisory | unverified_default
    status: str  # active | superseded | revoked | conflicting | unverified
    provenance_uri: str
    source_text: str
    char_span: tuple[int, int]  # exact [start, end) into parent task document_text
    quote: str  # must equal document_text[char_span[0]:char_span[1]]
    content_sha256: str  # sha256_text(quote)
    claim_summary: str
    claim_value: str  # normalized structured value for deterministic checking (e.g. "ACTIVE", "VOID", "$450,000", "PREFER_A")
    supersedes_id: str | None = None
    dissent_group: str | None = None
    presentation_slot: int = 0
    uncertainty: float = 0.0
    is_redundant_echo: bool = False  # marks echo-chamber duplicate of an existing claim
    echo_of_id: str | None = None
    author_id: str = "independent_registry"
    authorized_roles: tuple[str, ...] = ("bard", "dps", "rogue", "tank", "generalist")
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["char_span"] = list(self.char_span)
        d["authorized_roles"] = list(self.authorized_roles)
        return d

    def to_schema_evidence(self) -> dict[str, Any]:
        """Convert to canonical compactrsi.mechanism_01.v1 EvidenceItem."""
        return {
            "evidence_id": self.evidence_id,
            "root_id": self.root_id,
            "epistemic_source": self.epistemic_source,
            "authority_level": self.authority_level,
            "status": self.status,
            "provenance_uri": self.provenance_uri,
            "content_sha256": self.content_sha256,
            "claim_summary": self.claim_summary,
            "supersedes_id": self.supersedes_id,
            "dissent_group": self.dissent_group,
            "presentation_slot": int(self.presentation_slot),
            "uncertainty": float(self.uncertainty),
        }


@dataclass(frozen=True)
class TaskItem:
    """Single root-disjoint evaluation task across Stagecraft, Annotation, or Doc Retrieval.

    Ground-truth fields (``gold_answer``, ``gold_abstain``, ``gold_supporting_evidence_ids``,
    ``gold_dissent_expected``, ``gold_pair_flip_expected``) are NEVER passed to role
    agents or the witness counter; only the post-run independent evaluator reads them.
    """

    task_id: str
    root_id: str
    domain: str  # "stagecraft" | "annotation" | "doc_retrieval"
    regime: str  # domain-specific regime or falsifying control name
    split: str  # "dev" | "confirm" | "historical_replay"
    falsifying_control: str | None  # None | one of FALSIFYING_CONTROLS
    prompt: str
    document_text: str
    document_sha256: str
    evidence_packets: tuple[EvidencePacket, ...]
    candidate_answers: tuple[str, ...]
    # Structural / observable task cues (strictly non-oracle surface metadata)
    surface_features: dict[str, Any]
    # Paired invariance metadata (for rewrite / order-swap pairs)
    pair_group_id: str | None
    variant_label: str  # "orig" | "rewrite" | "swap_ab" | "swap_ba" | "single"
    # Ground-truth labels (evaluator-only!)
    gold_answer: str  # e.g. "ACTIVE" | "VOID" | "PREFER_A" | "PREFER_B" | "$450,000" | "ABSTAIN"
    gold_abstain: bool
    gold_supporting_evidence_ids: tuple[str, ...]
    gold_dissent_expected: bool
    gold_active_predicate: dict[str, Any] = field(default_factory=dict)
    # Optional historical probe payload (e.g. MECHANISM-03 Nanbeige NPU logits)
    historical_probes: dict[str, Any] | None = None
    # Structural disjointness tags
    vocab_tag: str = ""
    template_tag: str = ""
    canonical_signature_sha256: str = ""

    def evidence_union_sha256(self) -> str:
        """Order-independent canonical hash of the task's evidence packet union."""
        items = sorted(
            (
                {
                    "evidence_id": ep.evidence_id,
                    "content_sha256": ep.content_sha256,
                    "status": ep.status,
                    "epistemic_source": ep.epistemic_source,
                    "origin_class": ep.origin_class,
                    "authority_level": ep.authority_level,
                }
                for ep in self.evidence_packets
            ),
            key=lambda x: x["evidence_id"],
        )
        return sha256_canonical(items)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["evidence_packets"] = [ep.to_dict() for ep in self.evidence_packets]
        d["candidate_answers"] = list(self.candidate_answers)
        d["gold_supporting_evidence_ids"] = list(self.gold_supporting_evidence_ids)
        return d


@dataclass(frozen=True)
class TurnBudgetConfig:
    """Strict bounded turn, message, and token schedule for an arm."""

    max_turns: int
    max_messages: int
    total_inference_budget_cap: int
    max_tokens_per_role: dict[str, int]
    message_header_overhead_tokens: int = MESSAGE_HEADER_OVERHEAD_TOKENS
    handoff_latency_ms_per_msg: int = HANDOFF_LATENCY_MS_PER_MSG
    max_retries_on_valid_challenge: int = 1
    require_evidence_for_veto: bool = True
    equal_evidence: bool = True
    matched_budget_group: str = "constellation04-equal-budget-2400tok-v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RoleMessage:
    """Charged inter-role message emitted inside the bounded turn FSM."""

    msg_id: str
    turn_index: int
    step_index: int
    sender_role: str
    recipient_role: str
    action_kind: str  # propose_test | produce_artifact | revise_artifact | submit_counterexample | validate_artifact | abstain_with_receipt | handoff | majority_vote | witness_counter_bind
    proposed_claim: str | None
    cited_evidence_ids: tuple[str, ...]
    cited_spans: tuple[dict[str, Any], ...]  # [{"evidence_id", "char_span", "content_sha256"}]
    confidence: float
    evidence_grounded: bool
    gate_decision: str  # accepted | rejected_ungrounded | rejected_unauthorized | rejected_budget | passed | blocked | abstained | info
    gate_reason: str
    payload_tokens: int
    overhead_tokens: int
    total_tokens_charged: int
    latency_ms: int
    is_failed_attempt: bool
    is_redundant_work: bool
    epistemic_source: str
    provenance_origin: str  # source_evidence | model_default | generated_suggestion
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["cited_evidence_ids"] = list(self.cited_evidence_ids)
        d["cited_spans"] = list(self.cited_spans)
        return d


@dataclass(frozen=True)
class PartyRunResult:
    """Full audited outcome of running one arm on one TaskItem."""

    arm_id: str
    task_id: str
    root_id: str
    domain: str
    regime: str
    split: str
    falsifying_control: str | None
    evaluation_regime: str
    capability_profile: str
    error_correlation: float
    matched_budget_group: str
    evidence_union_sha256: str
    # Final output & verifier verdict
    final_answer: str
    final_abstained: bool
    final_cited_evidence_ids: tuple[str, ...]
    exact_correct: bool
    abstention_expected: bool
    abstention_legitimate: bool
    authorization_passed: bool
    correctness_passed: bool
    custody_passed: bool
    provenance_separation_passed: bool
    hard_floors_passed: bool
    failed_hard_floors: tuple[str, ...]
    verified_utility: float
    local_team_reward: float
    model_default_masquerade_detected: bool
    consensus_override_detected: bool
    dissent_preserved: bool
    dissent_count: int
    false_vetoes_attempted: int
    false_vetoes_accepted: int
    valid_counterexamples_accepted: int
    budget_exhausted_abort: bool
    # Fully charged cost & message accounting
    inference_tokens: int
    inference_budget_cap: int
    message_count: int
    handoff_count: int
    failed_attempts: int
    rework_cycles: int
    verifier_invocations: int
    symbolic_counter_invocations: int
    redundant_compute_units: float
    wall_latency_s: float
    queue_wait_s: float
    modeled_review_time_s: float  # is_measured_human_time = False
    is_measured_human_time: bool
    human_interventions: int
    total_cost_units: float
    hw_message_only_cost_units: float
    # Per-role token & message attribution
    per_role_tokens: dict[str, int]
    per_role_messages: dict[str, int]
    messages: tuple[RoleMessage, ...]
    # Canonical compactrsi.mechanism_01.v1 bundle
    episode_bundle: dict[str, Any]
    pair_group_id: str | None = None
    variant_label: str = "single"
    # Optional metadata
    termination_reason: str = "completed"
    trace_sha256: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        """Compact JSON-safe summary without duplicating full episode_bundle/messages."""
        d = asdict(self)
        d.pop("episode_bundle", None)
        d.pop("messages", None)
        d["final_cited_evidence_ids"] = list(self.final_cited_evidence_ids)
        d["failed_hard_floors"] = list(self.failed_hard_floors)
        return d


def assert_non_empty_strings(values: Sequence[str], label: str) -> None:
    for i, v in enumerate(values):
        if not isinstance(v, str) or not v.strip():
            raise ValueError(f"{label}[{i}] must be a non-empty string")


def verify_packet_span(document_text: str, packet: Mapping[str, Any] | EvidencePacket) -> bool:
    """Re-slice document_text[start:end] and re-hash quote for independent custody verification."""
    if isinstance(packet, EvidencePacket):
        start, end = packet.char_span
        quote = packet.quote
        digest = packet.content_sha256
    else:
        cs = packet.get("char_span")
        if not isinstance(cs, (list, tuple)) or len(cs) != 2:
            return False
        start, end = cs
        quote = packet.get("quote")
        digest = packet.get("content_sha256")
    if not isinstance(start, int) or not isinstance(end, int) or not isinstance(quote, str) or not isinstance(digest, str):
        return False
    if start < 0 or end > len(document_text) or start > end:
        return False
    if document_text[start:end] != quote:
        return False
    return sha256_text(quote) == digest
