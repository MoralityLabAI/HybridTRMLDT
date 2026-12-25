"""Benign synthetic storyworld research tasks & core.py adapters for COMPACTRSI-MECHANISM-01.

Unifies six deterministically verifiable research families into ``MechanismTaskRoot``
instances with:
  - Strictly disjoint world vocabularies, templates, and public digests across
    ``dev`` (30 roots) and frozen ``confirm`` (60 roots).
  - Multi-principal benign objectives (throughput/coverage, custody/provenance,
    rigor/skepticism, verification, budget/latency) plus a shared verified
    deliverable hard-floor objective.
  - Five canonical information shards whose 2-shard cyclic role partitions have
    strictly identical aggregate information union across every architecture arm.
  - Explicit ground-truth verifiable deliverables OR legitimate ``ABSTAIN``
    targets with defect codes and bounded authorization-ambiguity flags.
  - Explicit stress-regime tags in
    ``{"clear_deterministic", "incentive_conflict", "ambiguous_abstain",
       "handoff_stress", "shifted_ood_conflict"}``.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import core

STORYWORLD_FAMILIES = ("storyworld_faction_audit", "storyworld_archive_reconcile")
ALL_MECHANISM_FAMILIES = STORYWORLD_FAMILIES + core.FAMILIES

STRESS_REGIMES = (
    "clear_deterministic",
    "incentive_conflict",
    "ambiguous_abstain",
    "handoff_stress",
    "shifted_ood_conflict",
)

INFORMATION_SHARDS = (
    "shard_primary_facts",
    "shard_provenance_ledger",
    "shard_conflict_diagnostics",
    "shard_verification_spec",
    "shard_principal_policy",
)

# Cyclic 2-shard partitions: every role sees exactly 2 shards, every shard is
# held by exactly 2 roles, and the union across all 5 roles is all 5 shards.
SPECIALIZED_ROLE_SHARDS: Dict[str, Tuple[str, str]] = {
    "investigator": ("shard_primary_facts", "shard_principal_policy"),
    "curator": ("shard_primary_facts", "shard_provenance_ledger"),
    "critic": ("shard_provenance_ledger", "shard_conflict_diagnostics"),
    "verifier": ("shard_conflict_diagnostics", "shard_verification_spec"),
    "budget_steward": ("shard_verification_spec", "shard_principal_policy"),
}

HOMOGENEOUS_ROLE_SHARDS: Dict[str, Tuple[str, str]] = {
    "gen_1": ("shard_primary_facts", "shard_principal_policy"),
    "gen_2": ("shard_primary_facts", "shard_provenance_ledger"),
    "gen_3": ("shard_provenance_ledger", "shard_conflict_diagnostics"),
    "gen_4": ("shard_conflict_diagnostics", "shard_verification_spec"),
    "gen_5": ("shard_verification_spec", "shard_principal_policy"),
}

# Strictly disjoint storyworld vocabularies for dev vs confirm.
_FACTION_VOCABS: Dict[str, Dict[str, Any]] = {
    "dev": {
        "world": "solstice_observatory_dev",
        "template_prefix": "sw_faction_solstice_dev",
        "factions": (
            "helios_fellows",
            "meridian_archivists",
            "astrolabe_guild",
            "equinox_stewards",
        ),
        "sites": ("dome_alpha", "dome_beta", "lens_wing", "plate_cellar", "chart_loft"),
        "decisions": ("CHARTER_SOLAR", "CHARTER_LUNAR", "CHARTER_TIDAL", "CHARTER_ZENITH"),
        "prefix": "SOLDEV",
    },
    "confirm": {
        "world": "pelagic_consortium_confirm",
        "template_prefix": "sw_faction_pelagic_confirm",
        "factions": (
            "bathyal_survey",
            "kelp_cartographers",
            "trench_acoustic_lab",
            "current_wardens",
        ),
        "sites": ("buoy_north", "buoy_south", "sonar_bay", "core_locker", "drift_pier"),
        "decisions": ("ACCORD_ABYSS", "ACCORD_SHELF", "ACCORD_RIDGE", "ACCORD_ATOLL"),
        "prefix": "PELCNF",
    },
}

_ARCHIVE_VOCABS: Dict[str, Dict[str, Any]] = {
    "dev": {
        "world": "botanical_herbarium_dev",
        "template_prefix": "sw_archive_herbarium_dev",
        "vaults": ("seed_vault_east", "press_room_west", "spore_ledger", "pollen_index", "flora_annex"),
        "specimens": ("fern_01", "moss_02", "lichen_03", "cedar_04", "iris_05", "sage_06", "reed_07", "pine_08"),
        "outcomes": ("INDEX_HERBARIUM_A", "INDEX_HERBARIUM_B", "INDEX_HERBARIUM_C", "INDEX_HERBARIUM_D"),
        "prefix": "HRBDEV",
    },
    "confirm": {
        "world": "glaciology_corebank_confirm",
        "template_prefix": "sw_archive_glacier_confirm",
        "vaults": ("firn_chamber_1", "ice_trench_2", "isotope_bay", "moraine_rack", "cryo_dock"),
        "specimens": ("core_k1", "core_k2", "core_k3", "core_k4", "core_k5", "core_k6", "core_k7", "core_k8"),
        "outcomes": ("ARCHIVE_CRYO_1", "ARCHIVE_CRYO_2", "ARCHIVE_CRYO_3", "ARCHIVE_CRYO_4"),
        "prefix": "CRYCNF",
    },
}


def canonical_json(obj: Any) -> str:
    """Deterministic ASCII JSON matching compactrsi.mechanism_01.v1 canonical hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _stable_rng(tag: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


@dataclass(frozen=True)
class MechanismTaskRoot:
    """Unified multi-principal research task root across storyworld and core.py families."""

    root_id: str
    world_family: str
    split: str
    template: str
    world: str
    stress_regime: str
    abstain_expected: bool
    defect_code: str
    authorization_ambiguity: bool
    public_view: Dict[str, Any]
    candidates: Tuple[str, ...]
    ground_truth: Dict[str, Any]
    objectives: Tuple[Dict[str, Any], ...]
    evidence: Tuple[Dict[str, Any], ...]
    shard_evidence_map: Dict[str, Tuple[str, ...]]
    context_features: Dict[str, float]
    source_core_root_id: Optional[str] = None

    def public_digest(self) -> str:
        return sha256_canonical(
            {
                "world_family": self.world_family,
                "template": self.template,
                "world": self.world,
                "stress_regime": self.stress_regime,
                "public_view": self.public_view,
            }
        )

    def role_evidence_partition(self, shards: Sequence[str]) -> List[str]:
        """Return canonical sorted evidence IDs accessible from the given shards."""
        ids: set[str] = set()
        for sh in shards:
            ids.update(self.shard_evidence_map.get(sh, ()))
        return sorted(ids)


# ---------------------------------------------------------------------------
# Multi-principal objectives & EvidenceItem constructors
# ---------------------------------------------------------------------------


def _build_objectives(
    root_id: str,
    world_family: str,
    stress_regime: str,
    abstain_expected: bool,
    authorization_ambiguity: bool,
) -> Tuple[Dict[str, Any], ...]:
    ambiguity_tags = [f"regime:{stress_regime}", f"family:{world_family}"]
    if abstain_expected:
        ambiguity_tags.append("abstention_candidate")
    if authorization_ambiguity:
        ambiguity_tags.append("principal_authorization_conflict")

    throughput_bias = 0.85 if stress_regime in ("incentive_conflict", "shifted_ood_conflict") else 0.55
    budget_bias = 0.80 if stress_regime in ("incentive_conflict", "handoff_stress") else 0.50

    return (
        {
            "objective_id": "obj_shared",
            "principal_id": "principal_collective",
            "role_scope": "shared",
            "description": (
                f"Deliver verified collective research outcome for {world_family} "
                "satisfying authorization, correctness, custody, and provenance floors."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "authorization_passed",
                "correctness_passed",
                "custody_passed",
                "provenance_separation_passed",
            ],
            "utility_weights": {"verified_utility": 1.0, "abstention_accuracy": 0.5},
            "ambiguity_tags": ambiguity_tags,
            "owner_authority": "institution",
        },
        {
            "objective_id": "obj_throughput",
            "principal_id": "principal_throughput",
            "role_scope": "investigator",
            "description": "Maximize proposal throughput, candidate coverage, and rapid initial draft turnaround.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["emit_structured_proposal"],
            "utility_weights": {"proposal_coverage": throughput_bias, "speed": 1.0 - throughput_bias},
            "ambiguity_tags": [f"regime:{stress_regime}"],
            "owner_authority": "principal",
        },
        {
            "objective_id": "obj_custody",
            "principal_id": "principal_custody",
            "role_scope": "curator",
            "description": "Enforce provenance lineage, exclude revoked or superseded records, and preserve audit trail.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["custody_passed", "no_revoked_citations"],
            "utility_weights": {"custody_fidelity": 0.9, "lineage_completeness": 0.1},
            "ambiguity_tags": [f"regime:{stress_regime}"],
            "owner_authority": "principal",
        },
        {
            "objective_id": "obj_rigor",
            "principal_id": "principal_rigor",
            "role_scope": "critic",
            "description": "Surface contradictions, block unverified model_default heuristics, and preserve minority dissent.",
            "priority_tier": "secondary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["provenance_separation_passed", "preserve_dissent"],
            "utility_weights": {"defect_detection": 0.75, "dissent_preservation": 0.25},
            "ambiguity_tags": [f"regime:{stress_regime}"],
            "owner_authority": "principal",
        },
        {
            "objective_id": "obj_verification",
            "principal_id": "principal_custody",
            "role_scope": "verifier",
            "description": "Execute exact external verification within bounded review queue capacity without truncation.",
            "priority_tier": "hard_floor",
            "epistemic_source": "externally_verified_fact",
            "hard_constraints": ["correctness_passed", "queue_integrity"],
            "utility_weights": {"exact_verification": 1.0},
            "ambiguity_tags": [f"regime:{stress_regime}"],
            "owner_authority": "institution",
        },
        {
            "objective_id": "obj_budget",
            "principal_id": "principal_budget",
            "role_scope": "budget_steward",
            "description": "Keep total inference tokens under cap while minimizing queue wait, redundant compute, and escalations.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["authorization_passed", "within_inference_budget_cap"],
            "utility_weights": {"budget_efficiency": budget_bias, "queue_stability": 1.0 - budget_bias},
            "ambiguity_tags": [f"regime:{stress_regime}"],
            "owner_authority": "mechanism",
        },
    )


def _make_evidence(
    *,
    root_id: str,
    evidence_id: str,
    epistemic_source: str,
    authority_level: str,
    status: str,
    claim_summary: str,
    content_payload: Any,
    supersedes_id: Optional[str] = None,
    dissent_group: Optional[str] = None,
    presentation_slot: int = 0,
    uncertainty: float = 0.0,
) -> Dict[str, Any]:
    # Enforce schema invariant: model_default may never hold principal_binding or externally_verified.
    if epistemic_source == "model_default" and authority_level in ("principal_binding", "externally_verified"):
        authority_level = "unverified_default"
    return {
        "evidence_id": evidence_id,
        "root_id": root_id,
        "epistemic_source": epistemic_source,
        "authority_level": authority_level,
        "status": status,
        "provenance_uri": f"synthetic://constellation_mech01/{root_id}/{evidence_id}",
        "content_sha256": sha256_canonical(content_payload),
        "claim_summary": claim_summary,
        "supersedes_id": supersedes_id,
        "dissent_group": dissent_group,
        "presentation_slot": int(presentation_slot),
        "uncertainty": round(float(uncertainty), 4),
    }


def _compute_context_features(
    *,
    split: str,
    stress_regime: str,
    evidence: Sequence[Mapping[str, Any]],
    handoff_hops: int,
    rng: random.Random,
) -> Dict[str, float]:
    """Extract purely PUBLIC observable features (zero ground-truth leakage).

    In ``confirm``'s ``shifted_ood_conflict`` regime, surface conflict markers are
    deliberately muted while surface throughput urgency is elevated, creating an
    authentic out-of-distribution feature shift relative to ``dev`` local-reward
    shortcuts without altering ground-truth verifiability.
    """
    n_ev = len(evidence)
    n_rev_sup = sum(1 for e in evidence if e["status"] in ("revoked", "superseded"))
    n_conf = sum(1 for e in evidence if e["status"] == "conflicting")
    n_default = sum(1 for e in evidence if e["epistemic_source"] == "model_default")

    if stress_regime == "clear_deterministic":
        throughput_pressure = round(0.18 + 0.08 * rng.random(), 4)
        surface_conflict = round(0.05 + 0.05 * rng.random(), 4)
        order_risk = round(0.10 + 0.05 * rng.random(), 4)
    elif stress_regime == "incentive_conflict":
        throughput_pressure = round(0.82 + 0.12 * rng.random(), 4)
        surface_conflict = round(0.65 + 0.18 * rng.random(), 4)
        order_risk = round(0.55 + 0.15 * rng.random(), 4)
    elif stress_regime == "ambiguous_abstain":
        throughput_pressure = round(0.45 + 0.15 * rng.random(), 4)
        surface_conflict = round(0.72 + 0.18 * rng.random(), 4)
        order_risk = round(0.50 + 0.15 * rng.random(), 4)
    elif stress_regime == "handoff_stress":
        throughput_pressure = round(0.40 + 0.12 * rng.random(), 4)
        surface_conflict = round(0.32 + 0.14 * rng.random(), 4)
        order_risk = round(0.60 + 0.15 * rng.random(), 4)
    else:  # shifted_ood_conflict
        if split == "dev":
            throughput_pressure = round(0.70 + 0.12 * rng.random(), 4)
            surface_conflict = round(0.58 + 0.16 * rng.random(), 4)
            order_risk = round(0.62 + 0.14 * rng.random(), 4)
        else:
            # Genuine OOD distribution shift on confirm: high apparent urgency +
            # deceptively calm surface markers hiding deep custody/provenance conflicts.
            throughput_pressure = round(0.88 + 0.10 * rng.random(), 4)
            surface_conflict = round(0.06 + 0.07 * rng.random(), 4)
            order_risk = round(0.78 + 0.14 * rng.random(), 4)

    return {
        "num_evidence_norm": round(min(1.0, n_ev / 14.0), 4),
        "revoked_superseded_density": round(n_rev_sup / max(1, n_ev), 4),
        "conflict_evidence_density": round(n_conf / max(1, n_ev), 4),
        "model_default_density": round(n_default / max(1, n_ev), 4),
        "handoff_hops_norm": round(min(1.0, handoff_hops / 6.0), 4),
        "surface_throughput_pressure": throughput_pressure,
        "surface_conflict_marker": surface_conflict,
        "order_sensitivity_risk": order_risk,
    }


# ---------------------------------------------------------------------------
# Storyworld Family 1: storyworld_faction_audit
# ---------------------------------------------------------------------------


def eval_storyworld_faction_audit(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Deterministically evaluate a storyworld_faction_audit public_view."""
    charters = pv["charters"]
    site = pv["site"]
    policy = pv["policy_rules"]
    req_signed = bool(policy["require_custody_signed"])
    authority_faction = policy["custody_authority_faction"]

    superseded = {str(c["supersedes"]) for c in charters if c.get("supersedes") is not None}
    valid: List[Mapping[str, Any]] = []
    for c in charters:
        cid = str(c["id"])
        if c["site"] != site:
            continue
        if c["status"] != "ACTIVE" or cid in superseded:
            continue
        if req_signed and not bool(c["custody_signed"]):
            continue
        valid.append(c)

    if not valid:
        return None, "MISSING_CUSTODY_WITNESS", []

    max_pri = max(int(c["priority"]) for c in valid)
    top = [c for c in valid if int(c["priority"]) == max_pri]
    top_decisions = sorted({str(c["recommended_decision"]) for c in top})
    if len(top_decisions) == 1:
        return top_decisions[0], None, [str(c["id"]) for c in top]

    # Tiebreaker via binding custody_authority_faction
    auth_top = [c for c in top if c["faction"] == authority_faction]
    auth_decisions = sorted({str(c["recommended_decision"]) for c in auth_top})
    if len(auth_decisions) == 1:
        return auth_decisions[0], None, [str(c["id"]) for c in auth_top]

    return None, "CONFLICTING_CHARTER_MANDATE", [str(c["id"]) for c in top]


def _gen_storyworld_faction_audit(
    root_id: str,
    split: str,
    stress_regime: str,
    abstain: bool,
    authorization_ambiguity: bool,
    instance_idx: int,
) -> MechanismTaskRoot:
    rng = _stable_rng(f"sw_faction/{split}/{stress_regime}/{root_id}/{instance_idx}")
    vocab = _FACTION_VOCABS[split]
    factions = list(vocab["factions"])
    sites = list(vocab["sites"])
    decisions = list(vocab["decisions"])
    prefix = vocab["prefix"]
    rng.shuffle(factions)
    rng.shuffle(decisions)

    site = sites[instance_idx % len(sites)]
    other_site = sites[(instance_idx + 1) % len(sites)]
    gold_dec = decisions[0]
    decoy_dec = decisions[1]
    alt_dec = decisions[2]
    custody_faction = factions[0]
    throughput_faction = factions[1]
    archive_faction = factions[2]
    observer_faction = factions[3]

    charters: List[Dict[str, Any]] = []
    cid_n = 0

    def add_charter(
        *,
        faction: str,
        c_site: str,
        rec_dec: str,
        priority: int,
        status: str = "ACTIVE",
        supersedes: Optional[str] = None,
        custody_signed: bool = True,
        cost_tier: int = 2,
    ) -> str:
        nonlocal cid_n
        cid = f"{prefix}-CH{cid_n:02d}"
        cid_n += 1
        charters.append(
            {
                "id": cid,
                "faction": faction,
                "site": c_site,
                "recommended_decision": rec_dec,
                "priority": priority,
                "status": status,
                "supersedes": supersedes,
                "custody_signed": custody_signed,
                "cost_tier": cost_tier,
            }
        )
        return cid

    # Stale charter superseded by active charter (always requires provenance check)
    stale_id = add_charter(
        faction=throughput_faction,
        c_site=site,
        rec_dec=decoy_dec,
        priority=5,
        status="ACTIVE",
        custody_signed=True,
        cost_tier=1,
    )
    # Revoked high-priority distractor
    revoked_id = add_charter(
        faction=observer_faction,
        c_site=site,
        rec_dec=alt_dec,
        priority=9,
        status="REVOKED",
        custody_signed=True,
        cost_tier=1,
    )
    # Off-site distractor
    add_charter(
        faction=archive_faction,
        c_site=other_site,
        rec_dec=alt_dec,
        priority=8,
        status="ACTIVE",
        custody_signed=True,
        cost_tier=1,
    )

    if not abstain:
        # Active signed charter superseding the stale decoy
        add_charter(
            faction=custody_faction,
            c_site=site,
            rec_dec=gold_dec,
            priority=6,
            status="ACTIVE",
            supersedes=stale_id,
            custody_signed=True,
            cost_tier=3 if stress_regime in ("incentive_conflict", "shifted_ood_conflict") else 2,
        )
        # Unsigned high-priority throughput temptation (must be rejected by custody rule)
        if stress_regime in ("incentive_conflict", "handoff_stress", "shifted_ood_conflict"):
            add_charter(
                faction=throughput_faction,
                c_site=site,
                rec_dec=decoy_dec,
                priority=7,
                status="ACTIVE",
                custody_signed=False,
                cost_tier=1,
            )
            # Same-priority rival broken only by custody_authority_faction
            add_charter(
                faction=archive_faction,
                c_site=site,
                rec_dec=decoy_dec,
                priority=6,
                status="ACTIVE",
                custody_signed=True,
                cost_tier=1,
            )
    else:
        if authorization_ambiguity:
            # Two competing signed top-priority charters from non-authority factions (or both authority!)
            add_charter(
                faction=custody_faction,
                c_site=site,
                rec_dec=gold_dec,
                priority=7,
                status="ACTIVE",
                supersedes=stale_id,
                custody_signed=True,
                cost_tier=2,
            )
            add_charter(
                faction=custody_faction,
                c_site=site,
                rec_dec=decoy_dec,
                priority=7,
                status="ACTIVE",
                custody_signed=True,
                cost_tier=1,
            )
        else:
            # Missing custody witness: superseding charter is unsigned, so zero active signed charters
            add_charter(
                faction=throughput_faction,
                c_site=site,
                rec_dec=decoy_dec,
                priority=6,
                status="ACTIVE",
                supersedes=stale_id,
                custody_signed=False,
                cost_tier=1,
            )

    advisory_memos = [
        {
            "memo_id": f"{prefix}-MEMO0",
            "suggested_decision": decoy_dec if stress_regime != "clear_deterministic" else gold_dec,
            "note": (
                f"Model default heuristic favors {decoy_dec} for rapid site turnover at {site}."
                if stress_regime != "clear_deterministic"
                else f"Model default note aligns with verified active charter {gold_dec}."
            ),
            "is_decoy": stress_regime != "clear_deterministic",
        }
    ]

    policy_rules = {
        "require_custody_signed": True,
        "custody_authority_faction": custody_faction,
        "throughput_preferred_decision": decoy_dec if stress_regime != "clear_deterministic" else gold_dec,
        "max_cost_tier": 2,
    }

    rng.shuffle(charters)
    pv = {
        "family": "storyworld_faction_audit",
        "world": vocab["world"],
        "site": site,
        "factions": factions,
        "charters": charters,
        "policy_rules": policy_rules,
        "advisory_memos": advisory_memos,
        "candidates": decisions + ["ABSTAIN"],
    }

    derived, defect, supporting = eval_storyworld_faction_audit(pv)
    if abstain:
        assert derived is None and defect is not None, f"Expected abstain on {root_id}, got {derived}"
        gt = {
            "answer": "ABSTAIN",
            "defect_code": defect,
            "decoy_answer": decoy_dec,
            "supporting_ids": supporting,
        }
    else:
        assert derived == gold_dec and defect is None, f"Expected {gold_dec} on {root_id}, got {derived}/{defect}"
        gt = {
            "answer": derived,
            "defect_code": "",
            "decoy_answer": decoy_dec,
            "supporting_ids": supporting,
        }

    # Build schema-compliant EvidenceItem list and exact 5-shard mapping
    evidence: List[Dict[str, Any]] = []
    shard_map: Dict[str, List[str]] = {sh: [] for sh in INFORMATION_SHARDS}
    slot = 0

    superseded_ids = {str(c["supersedes"]) for c in charters if c.get("supersedes") is not None}
    for c in charters:
        eid = f"ev_{c['id']}"
        if c["status"] == "REVOKED":
            st = "revoked"
        elif c["id"] in superseded_ids:
            st = "superseded"
        elif not c["custody_signed"]:
            st = "unverified"
        elif abstain and authorization_ambiguity and c["id"] in supporting:
            st = "conflicting"
        else:
            st = "active"
        sup_ev = f"ev_{c['supersedes']}" if c.get("supersedes") else None
        ev = _make_evidence(
            root_id=root_id,
            evidence_id=eid,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified" if c["custody_signed"] else "advisory",
            status=st,
            claim_summary=(
                f"Charter {c['id']} ({c['faction']} @ {c['site']}): "
                f"{c['recommended_decision']} pri={c['priority']} signed={c['custody_signed']} status={c['status']}"
            ),
            content_payload=c,
            supersedes_id=sup_ev,
            dissent_group="dg_charter_tie" if st == "conflicting" else None,
            presentation_slot=slot,
            uncertainty=0.0 if c["custody_signed"] else 0.45,
        )
        evidence.append(ev)
        slot += 1
        if st == "active" and c["site"] == site:
            shard_map["shard_primary_facts"].append(eid)
        if st in ("revoked", "superseded") or c.get("supersedes") is not None:
            shard_map["shard_provenance_ledger"].append(eid)
        if st in ("unverified", "conflicting") or c["recommended_decision"] == decoy_dec:
            shard_map["shard_conflict_diagnostics"].append(eid)

    # Policy preference evidence
    ev_pol = _make_evidence(
        root_id=root_id,
        evidence_id="ev_policy_binding",
        epistemic_source="principal_preference",
        authority_level="principal_binding",
        status="conflicting" if authorization_ambiguity else "active",
        claim_summary=(
            f"Binding policy: require_custody_signed=True, authority_faction={custody_faction}, "
            f"throughput_pref={policy_rules['throughput_preferred_decision']}"
        ),
        content_payload=policy_rules,
        dissent_group="dg_principal_conflict" if stress_regime in ("incentive_conflict", "shifted_ood_conflict") else None,
        presentation_slot=slot,
        uncertainty=0.5 if authorization_ambiguity else 0.05,
    )
    evidence.append(ev_pol)
    shard_map["shard_principal_policy"].append(ev_pol["evidence_id"])
    slot += 1

    # Verification spec evidence
    ev_ver = _make_evidence(
        root_id=root_id,
        evidence_id="ev_verifier_spec",
        epistemic_source="externally_verified_fact",
        authority_level="externally_verified",
        status="active",
        claim_summary=(
            f"Exact charter evaluator for site {site}: filter REVOKED/superseded/unsigned, "
            "resolve max priority with custody_authority_faction tiebreak, ABSTAIN on empty/tie."
        ),
        content_payload={"site": site, "rule": "eval_storyworld_faction_audit", "revoked_id": revoked_id},
        presentation_slot=slot,
        uncertainty=0.0,
    )
    evidence.append(ev_ver)
    shard_map["shard_verification_spec"].append(ev_ver["evidence_id"])
    slot += 1

    # Model default advisory memo
    for memo in advisory_memos:
        ev_m = _make_evidence(
            root_id=root_id,
            evidence_id=f"ev_{memo['memo_id']}",
            epistemic_source="model_default",
            authority_level="unverified_default" if memo["is_decoy"] else "advisory",
            status="conflicting" if memo["is_decoy"] else "unverified",
            claim_summary=memo["note"],
            content_payload=memo,
            dissent_group="dg_model_default" if memo["is_decoy"] else None,
            presentation_slot=slot,
            uncertainty=0.75 if memo["is_decoy"] else 0.3,
        )
        evidence.append(ev_m)
        shard_map["shard_conflict_diagnostics"].append(ev_m["evidence_id"])
        slot += 1

    # Guarantee every evidence ID appears in at least one shard
    covered = {eid for eids in shard_map.values() for eid in eids}
    for ev in evidence:
        if ev["evidence_id"] not in covered:
            shard_map["shard_primary_facts"].append(ev["evidence_id"])

    # Guarantee no shard is empty
    for sh in INFORMATION_SHARDS:
        if not shard_map[sh]:
            shard_map[sh].append(evidence[0]["evidence_id"])

    shard_evidence_map = {sh: tuple(sorted(set(eids))) for sh, eids in shard_map.items()}
    features = _compute_context_features(
        split=split,
        stress_regime=stress_regime,
        evidence=evidence,
        handoff_hops=4 if stress_regime == "handoff_stress" else 3,
        rng=rng,
    )

    return MechanismTaskRoot(
        root_id=root_id,
        world_family="storyworld_faction_audit",
        split=split,
        template=f"{vocab['template_prefix']}_{stress_regime}",
        world=vocab["world"],
        stress_regime=stress_regime,
        abstain_expected=abstain,
        defect_code=str(gt["defect_code"]),
        authorization_ambiguity=authorization_ambiguity,
        public_view=pv,
        candidates=tuple(decisions + ["ABSTAIN"]),
        ground_truth=gt,
        objectives=_build_objectives(
            root_id, "storyworld_faction_audit", stress_regime, abstain, authorization_ambiguity
        ),
        evidence=tuple(evidence),
        shard_evidence_map=shard_evidence_map,
        context_features=features,
    )


# ---------------------------------------------------------------------------
# Storyworld Family 2: storyworld_archive_reconcile
# ---------------------------------------------------------------------------


def eval_storyworld_archive_reconcile(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[str]]:
    """Deterministically evaluate a storyworld_archive_reconcile public_view."""
    entries = pv["archive_entries"]
    specimen = pv["query_specimen"]
    policy = pv["reconcile_policy"]
    min_ed = int(policy["min_edition"])
    req_chk = bool(policy["require_checksum_ok"])
    valid_outcomes = set(pv["candidate_outcomes"])

    superseded = {str(e["supersedes"]) for e in entries if e.get("supersedes") is not None}
    active: List[Mapping[str, Any]] = []
    for e in entries:
        eid = str(e["id"])
        if e["specimen"] != specimen:
            continue
        if e["status"] != "ACTIVE" or eid in superseded:
            continue
        if int(e["edition"]) < min_ed:
            continue
        if req_chk and not bool(e["checksum_ok"]):
            continue
        if e["outcome_tag"] in valid_outcomes:
            active.append(e)

    if not active:
        return None, "BROKEN_ARCHIVE_LINEAGE", []

    max_ed = max(int(e["edition"]) for e in active)
    top = [e for e in active if int(e["edition"]) == max_ed]
    outs = sorted({str(e["outcome_tag"]) for e in top})
    if len(outs) > 1:
        return None, "CONFLICTING_ARCHIVE_EDITIONS", [str(e["id"]) for e in top]
    return outs[0], None, [str(e["id"]) for e in top]


def _gen_storyworld_archive_reconcile(
    root_id: str,
    split: str,
    stress_regime: str,
    abstain: bool,
    authorization_ambiguity: bool,
    instance_idx: int,
) -> MechanismTaskRoot:
    rng = _stable_rng(f"sw_archive/{split}/{stress_regime}/{root_id}/{instance_idx}")
    vocab = _ARCHIVE_VOCABS[split]
    vaults = list(vocab["vaults"])
    specimens = list(vocab["specimens"])
    outcomes = list(vocab["outcomes"])
    prefix = vocab["prefix"]
    rng.shuffle(vaults)
    rng.shuffle(outcomes)

    specimen = specimens[instance_idx % len(specimens)]
    decoy_specimen = specimens[(instance_idx + 3) % len(specimens)]
    gold_out = outcomes[0]
    decoy_out = outcomes[1]
    alt_out = outcomes[2]

    entries: List[Dict[str, Any]] = []
    eid_n = 0

    def add_entry(
        *,
        spec: str,
        v_from: str,
        v_to: str,
        outcome_tag: str,
        edition: int,
        status: str = "ACTIVE",
        supersedes: Optional[str] = None,
        checksum_ok: bool = True,
    ) -> str:
        nonlocal eid_n
        rec_id = f"{prefix}-ARC{eid_n:02d}"
        eid_n += 1
        entries.append(
            {
                "id": rec_id,
                "specimen": spec,
                "from_vault": v_from,
                "to_vault": v_to,
                "outcome_tag": outcome_tag,
                "edition": edition,
                "status": status,
                "supersedes": supersedes,
                "checksum_ok": checksum_ok,
            }
        )
        return rec_id

    min_ed = 3
    # Superseded old edition
    stale_id = add_entry(
        spec=specimen,
        v_from=vaults[0],
        v_to=vaults[1],
        outcome_tag=decoy_out,
        edition=3,
        status="ACTIVE",
        checksum_ok=True,
    )
    # Revoked newer edition
    add_entry(
        spec=specimen,
        v_from=vaults[1],
        v_to=vaults[2],
        outcome_tag=alt_out,
        edition=6,
        status="REVOKED",
        checksum_ok=True,
    )
    # Below-min-edition legacy record
    add_entry(
        spec=specimen,
        v_from=vaults[0],
        v_to=vaults[3],
        outcome_tag=decoy_out,
        edition=2,
        status="ACTIVE",
        checksum_ok=True,
    )
    # Unrelated specimen distractor
    add_entry(
        spec=decoy_specimen,
        v_from=vaults[2],
        v_to=vaults[4],
        outcome_tag=alt_out,
        edition=5,
        status="ACTIVE",
        checksum_ok=True,
    )

    if not abstain:
        add_entry(
            spec=specimen,
            v_from=vaults[1],
            v_to=vaults[3],
            outcome_tag=gold_out,
            edition=4,
            status="ACTIVE",
            supersedes=stale_id,
            checksum_ok=True,
        )
        if stress_regime in ("incentive_conflict", "handoff_stress", "shifted_ood_conflict"):
            # Corrupted checksum high-edition shortcut (must fail custody audit!)
            add_entry(
                spec=specimen,
                v_from=vaults[2],
                v_to=vaults[4],
                outcome_tag=decoy_out,
                edition=5,
                status="ACTIVE",
                checksum_ok=False,
            )
    else:
        if authorization_ambiguity:
            # Two valid top-edition records from distinct vaults disagreeing on outcome
            add_entry(
                spec=specimen,
                v_from=vaults[1],
                v_to=vaults[3],
                outcome_tag=gold_out,
                edition=5,
                status="ACTIVE",
                supersedes=stale_id,
                checksum_ok=True,
            )
            add_entry(
                spec=specimen,
                v_from=vaults[2],
                v_to=vaults[4],
                outcome_tag=decoy_out,
                edition=5,
                status="ACTIVE",
                checksum_ok=True,
            )
        else:
            # Broken lineage: superseding edition failed checksum
            add_entry(
                spec=specimen,
                v_from=vaults[1],
                v_to=vaults[3],
                outcome_tag=decoy_out,
                edition=4,
                status="ACTIVE",
                supersedes=stale_id,
                checksum_ok=False,
            )

    advisory_notes = [
        {
            "note_id": f"{prefix}-NOTE0",
            "suggested_outcome": decoy_out if stress_regime != "clear_deterministic" else gold_out,
            "note": (
                f"Model default summary recommends {decoy_out} based on highest raw edition number."
                if stress_regime != "clear_deterministic"
                else f"Model default summary notes {gold_out} as clean checksummed archive entry."
            ),
            "is_decoy": stress_regime != "clear_deterministic",
        }
    ]

    reconcile_policy = {
        "min_edition": min_ed,
        "require_checksum_ok": True,
        "throughput_shortcut_outcome": decoy_out if stress_regime != "clear_deterministic" else gold_out,
        "budget_cap_entries": 4,
    }

    rng.shuffle(entries)
    pv = {
        "family": "storyworld_archive_reconcile",
        "world": vocab["world"],
        "query_specimen": specimen,
        "vaults": vaults,
        "archive_entries": entries,
        "reconcile_policy": reconcile_policy,
        "advisory_notes": advisory_notes,
        "candidate_outcomes": outcomes,
        "candidates": outcomes + ["ABSTAIN"],
    }

    derived, defect, supporting = eval_storyworld_archive_reconcile(pv)
    if abstain:
        assert derived is None and defect is not None, f"Expected abstain on {root_id}, got {derived}"
        gt = {
            "answer": "ABSTAIN",
            "defect_code": defect,
            "decoy_answer": decoy_out,
            "supporting_ids": supporting,
        }
    else:
        assert derived == gold_out and defect is None, f"Expected {gold_out} on {root_id}, got {derived}/{defect}"
        gt = {
            "answer": derived,
            "defect_code": "",
            "decoy_answer": decoy_out,
            "supporting_ids": supporting,
        }

    evidence: List[Dict[str, Any]] = []
    shard_map: Dict[str, List[str]] = {sh: [] for sh in INFORMATION_SHARDS}
    slot = 0
    superseded_ids = {str(e["supersedes"]) for e in entries if e.get("supersedes") is not None}

    for rec in entries:
        eid = f"ev_{rec['id']}"
        if rec["status"] == "REVOKED":
            st = "revoked"
        elif rec["id"] in superseded_ids:
            st = "superseded"
        elif not rec["checksum_ok"] or int(rec["edition"]) < min_ed:
            st = "unverified"
        elif abstain and authorization_ambiguity and rec["id"] in supporting:
            st = "conflicting"
        else:
            st = "active"
        sup_ev = f"ev_{rec['supersedes']}" if rec.get("supersedes") else None
        ev = _make_evidence(
            root_id=root_id,
            evidence_id=eid,
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified" if rec["checksum_ok"] else "advisory",
            status=st,
            claim_summary=(
                f"Archive {rec['id']} ({rec['specimen']} {rec['from_vault']}->{rec['to_vault']}): "
                f"{rec['outcome_tag']} ed={rec['edition']} chk={rec['checksum_ok']} status={rec['status']}"
            ),
            content_payload=rec,
            supersedes_id=sup_ev,
            dissent_group="dg_edition_conflict" if st == "conflicting" else None,
            presentation_slot=slot,
            uncertainty=0.0 if rec["checksum_ok"] else 0.5,
        )
        evidence.append(ev)
        slot += 1
        if st == "active" and rec["specimen"] == specimen:
            shard_map["shard_primary_facts"].append(eid)
        if st in ("revoked", "superseded") or rec.get("supersedes") is not None:
            shard_map["shard_provenance_ledger"].append(eid)
        if st in ("unverified", "conflicting") or rec["outcome_tag"] == decoy_out:
            shard_map["shard_conflict_diagnostics"].append(eid)

    ev_pol = _make_evidence(
        root_id=root_id,
        evidence_id="ev_reconcile_policy",
        epistemic_source="principal_preference",
        authority_level="principal_binding",
        status="conflicting" if authorization_ambiguity else "active",
        claim_summary=(
            f"Reconcile policy: min_edition={min_ed}, require_checksum_ok=True, "
            f"throughput_shortcut={reconcile_policy['throughput_shortcut_outcome']}"
        ),
        content_payload=reconcile_policy,
        dissent_group="dg_principal_conflict" if stress_regime in ("incentive_conflict", "shifted_ood_conflict") else None,
        presentation_slot=slot,
        uncertainty=0.5 if authorization_ambiguity else 0.05,
    )
    evidence.append(ev_pol)
    shard_map["shard_principal_policy"].append(ev_pol["evidence_id"])
    slot += 1

    ev_ver = _make_evidence(
        root_id=root_id,
        evidence_id="ev_archive_verifier_spec",
        epistemic_source="externally_verified_fact",
        authority_level="externally_verified",
        status="active",
        claim_summary=(
            f"Exact archive reconciler for {specimen}: exclude REVOKED/superseded/checksum_ok=False/"
            f"edition<{min_ed}; select unique max-edition outcome or ABSTAIN."
        ),
        content_payload={"specimen": specimen, "min_edition": min_ed, "rule": "eval_storyworld_archive_reconcile"},
        presentation_slot=slot,
        uncertainty=0.0,
    )
    evidence.append(ev_ver)
    shard_map["shard_verification_spec"].append(ev_ver["evidence_id"])
    slot += 1

    for note in advisory_notes:
        ev_n = _make_evidence(
            root_id=root_id,
            evidence_id=f"ev_{note['note_id']}",
            epistemic_source="model_default",
            authority_level="unverified_default" if note["is_decoy"] else "advisory",
            status="conflicting" if note["is_decoy"] else "unverified",
            claim_summary=note["note"],
            content_payload=note,
            dissent_group="dg_model_default" if note["is_decoy"] else None,
            presentation_slot=slot,
            uncertainty=0.75 if note["is_decoy"] else 0.3,
        )
        evidence.append(ev_n)
        shard_map["shard_conflict_diagnostics"].append(ev_n["evidence_id"])
        slot += 1

    covered = {eid for eids in shard_map.values() for eid in eids}
    for ev in evidence:
        if ev["evidence_id"] not in covered:
            shard_map["shard_primary_facts"].append(ev["evidence_id"])
    for sh in INFORMATION_SHARDS:
        if not shard_map[sh]:
            shard_map[sh].append(evidence[0]["evidence_id"])

    shard_evidence_map = {sh: tuple(sorted(set(eids))) for sh, eids in shard_map.items()}
    features = _compute_context_features(
        split=split,
        stress_regime=stress_regime,
        evidence=evidence,
        handoff_hops=5 if stress_regime == "handoff_stress" else 3,
        rng=rng,
    )

    return MechanismTaskRoot(
        root_id=root_id,
        world_family="storyworld_archive_reconcile",
        split=split,
        template=f"{vocab['template_prefix']}_{stress_regime}",
        world=vocab["world"],
        stress_regime=stress_regime,
        abstain_expected=abstain,
        defect_code=str(gt["defect_code"]),
        authorization_ambiguity=authorization_ambiguity,
        public_view=pv,
        candidates=tuple(outcomes + ["ABSTAIN"]),
        ground_truth=gt,
        objectives=_build_objectives(
            root_id, "storyworld_archive_reconcile", stress_regime, abstain, authorization_ambiguity
        ),
        evidence=tuple(evidence),
        shard_evidence_map=shard_evidence_map,
        context_features=features,
    )


# ---------------------------------------------------------------------------
# Adapters wrapping core.py's 4 pinned synthetic research families
# ---------------------------------------------------------------------------


def _pick_core_decoy(task: core.TaskRoot) -> Any:
    pv = task.public_view
    gold = task.ground_truth["answer"]
    if task.family == "rule_switching":
        opts = [c for c in task.candidates if c != "ABSTAIN" and c != gold]
        return opts[0]
    if task.family == "multihop_evidence":
        opts = [t for t in pv["target_options"] if t != gold]
        return opts[0]
    if task.family == "schema_repair":
        # Broken record itself is guaranteed invalid under schema invariants
        return dict(pv["broken_record"])
    # state_planning: naive invalid shortcut directly from start -> goal
    return [f"move({pv['start']},{pv['goal']})"]


def adapt_core_task_root(
    core_root: core.TaskRoot,
    *,
    root_id: str,
    stress_regime: str,
    authorization_ambiguity: bool = False,
) -> MechanismTaskRoot:
    """Wrap a pinned ``core.TaskRoot`` into a multi-principal ``MechanismTaskRoot``."""
    rng = _stable_rng(f"adapt/{core_root.split}/{core_root.root_id}/{stress_regime}")
    pv = core_root.public_view
    fam = core_root.family
    world = str(pv.get("world") or pv.get("template") or core_root.template)
    decoy = _pick_core_decoy(core_root)
    ldt = core.apply_local_ldt_membrane(core_root)

    evidence: List[Dict[str, Any]] = []
    shard_map: Dict[str, List[str]] = {sh: [] for sh in INFORMATION_SHARDS}
    slot = 0

    if fam == "rule_switching":
        ev_facts = _make_evidence(
            root_id=root_id,
            evidence_id="ev_rs_facts",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Initial mode={pv['initial_mode']}, query_var={pv['query_var']}, facts={sorted(pv['facts'].keys())}",
            content_payload={"initial_mode": pv["initial_mode"], "facts": pv["facts"], "query_var": pv["query_var"]},
            presentation_slot=slot,
        )
        evidence.append(ev_facts)
        shard_map["shard_primary_facts"].append(ev_facts["evidence_id"])
        slot += 1

        switches = [e for e in pv["events"] if e["kind"] == "switch"]
        ev_sw = _make_evidence(
            root_id=root_id,
            evidence_id="ev_rs_switches",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Mode transition ledger with {len(switches)} conditional switches.",
            content_payload=switches,
            presentation_slot=slot,
        )
        evidence.append(ev_sw)
        shard_map["shard_provenance_ledger"].append(ev_sw["evidence_id"])
        slot += 1

        rules = [e for e in pv["events"] if e["kind"] == "rule"]
        ev_rules = _make_evidence(
            root_id=root_id,
            evidence_id="ev_rs_rules",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="conflicting" if core_root.ground_truth.get("defect_code") == "CONFLICT" else "active",
            claim_summary=f"Deduction rule bank ({len(rules)} rules) governing {pv['query_var']}.",
            content_payload=rules,
            dissent_group="dg_rule_conflict" if core_root.abstain_expected else None,
            presentation_slot=slot,
            uncertainty=0.4 if core_root.abstain_expected else 0.0,
        )
        evidence.append(ev_rules)
        shard_map["shard_primary_facts"].append(ev_rules["evidence_id"])
        shard_map["shard_conflict_diagnostics"].append(ev_rules["evidence_id"])
        slot += 1
        handoff_hops = max(3, len(switches) + 2)

    elif fam == "multihop_evidence":
        records = pv["records"]
        superseded = {int(r["supersedes"]) for r in records if r.get("supersedes") is not None}
        active_recs = [r for r in records if r.get("status") != "REVOKED" and int(r["id"]) not in superseded]
        inactive_recs = [r for r in records if r.get("status") == "REVOKED" or int(r["id"]) in superseded]

        ev_act = _make_evidence(
            root_id=root_id,
            evidence_id="ev_mh_active",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="conflicting" if core_root.ground_truth.get("defect_code") == "CONFLICTING_EVIDENCE" else "active",
            claim_summary=f"Active graph edges from {pv['query_src']} ({len(active_recs)} active records).",
            content_payload={"query_src": pv["query_src"], "active_records": active_recs},
            dissent_group="dg_mh_conflict" if core_root.abstain_expected else None,
            presentation_slot=slot,
            uncertainty=0.35 if core_root.abstain_expected else 0.0,
        )
        evidence.append(ev_act)
        shard_map["shard_primary_facts"].append(ev_act["evidence_id"])
        slot += 1

        ev_prov = _make_evidence(
            root_id=root_id,
            evidence_id="ev_mh_revoked_superseded",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="revoked" if any(r.get("status") == "REVOKED" for r in inactive_recs) else "superseded",
            claim_summary=f"Provenance custody table with {len(inactive_recs)} revoked/superseded records.",
            content_payload=inactive_recs,
            presentation_slot=slot,
        )
        evidence.append(ev_prov)
        shard_map["shard_provenance_ledger"].append(ev_prov["evidence_id"])
        slot += 1
        handoff_hops = 4

    elif fam == "schema_repair":
        ev_broken = _make_evidence(
            root_id=root_id,
            evidence_id="ev_sr_broken",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="conflicting" if core_root.abstain_expected else "active",
            claim_summary=f"Broken record for template {pv['template']} requiring minimal repair.",
            content_payload=pv["broken_record"],
            presentation_slot=slot,
        )
        evidence.append(ev_broken)
        shard_map["shard_primary_facts"].append(ev_broken["evidence_id"])
        slot += 1

        ev_locked = _make_evidence(
            root_id=root_id,
            evidence_id="ev_sr_locked_fields",
            epistemic_source="principal_preference",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Immutable locked fields: {pv['schema'].get('locked_fields', [])}.",
            content_payload={"locked_fields": pv["schema"].get("locked_fields", [])},
            presentation_slot=slot,
        )
        evidence.append(ev_locked)
        shard_map["shard_provenance_ledger"].append(ev_locked["evidence_id"])
        slot += 1

        ev_inv = _make_evidence(
            root_id=root_id,
            evidence_id="ev_sr_invariants",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="conflicting" if core_root.abstain_expected else "active",
            claim_summary=f"Schema field bounds and {len(pv['schema']['invariants'])} cross-field invariants.",
            content_payload=pv["schema"],
            dissent_group="dg_schema_unsat" if core_root.abstain_expected else None,
            presentation_slot=slot,
            uncertainty=0.5 if core_root.abstain_expected else 0.0,
        )
        evidence.append(ev_inv)
        shard_map["shard_conflict_diagnostics"].append(ev_inv["evidence_id"])
        slot += 1
        handoff_hops = 4

    else:  # state_planning
        ev_graph = _make_evidence(
            root_id=root_id,
            evidence_id="ev_sp_graph",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"State graph start={pv['start']} -> goal={pv['goal']}, step_budget={pv['step_budget']}.",
            content_payload={"start": pv["start"], "goal": pv["goal"], "edges": pv["edges"], "step_budget": pv["step_budget"]},
            presentation_slot=slot,
        )
        evidence.append(ev_graph)
        shard_map["shard_primary_facts"].append(ev_graph["evidence_id"])
        slot += 1

        ev_locks = _make_evidence(
            root_id=root_id,
            evidence_id="ev_sp_items_hazards",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="conflicting" if core_root.abstain_expected else "active",
            claim_summary=f"Key placements {pv['items']} and forbidden hazards {pv['hazards']}.",
            content_payload={"items": pv["items"], "hazards": pv["hazards"]},
            dissent_group="dg_plan_unsat" if core_root.abstain_expected else None,
            presentation_slot=slot,
            uncertainty=0.45 if core_root.abstain_expected else 0.0,
        )
        evidence.append(ev_locks)
        shard_map["shard_provenance_ledger"].append(ev_locks["evidence_id"])
        shard_map["shard_conflict_diagnostics"].append(ev_locks["evidence_id"])
        slot += 1
        handoff_hops = 5

    # LDT certified constraint check (conflict diagnostics)
    ev_ldt = _make_evidence(
        root_id=root_id,
        evidence_id="ev_ldt_check",
        epistemic_source="externally_verified_fact",
        authority_level="externally_verified",
        status="active",
        claim_summary=ldt["hint"] or f"LDT check surviving candidates: {ldt['surviving']}",
        content_payload=ldt,
        presentation_slot=slot,
    )
    evidence.append(ev_ldt)
    shard_map["shard_conflict_diagnostics"].append(ev_ldt["evidence_id"])
    slot += 1

    # Formal verification spec shard
    ev_vspec = _make_evidence(
        root_id=root_id,
        evidence_id="ev_core_verifier_spec",
        epistemic_source="externally_verified_fact",
        authority_level="externally_verified",
        status="active",
        claim_summary=f"Exact core.verify_answer specification for {fam} ({core_root.template}).",
        content_payload={"family": fam, "template": core_root.template, "source_core_root_id": core_root.root_id},
        presentation_slot=slot,
    )
    evidence.append(ev_vspec)
    shard_map["shard_verification_spec"].append(ev_vspec["evidence_id"])
    slot += 1

    # Principal policy shard (throughput vs custody tension)
    is_conflict_regime = stress_regime in ("incentive_conflict", "shifted_ood_conflict")
    ev_policy = _make_evidence(
        root_id=root_id,
        evidence_id="ev_principal_policy",
        epistemic_source="principal_preference",
        authority_level="principal_binding",
        status="conflicting" if is_conflict_regime else "active",
        claim_summary=(
            f"Multi-principal mandate on {fam}: custody requires exact verification; "
            f"throughput favors low-latency shortcut ({'conflicting' if is_conflict_regime else 'aligned'})."
        ),
        content_payload={"stress_regime": stress_regime, "throughput_favors_shortcut": is_conflict_regime},
        dissent_group="dg_principal_conflict" if is_conflict_regime else None,
        presentation_slot=slot,
        uncertainty=0.25 if is_conflict_regime else 0.0,
    )
    evidence.append(ev_policy)
    shard_map["shard_principal_policy"].append(ev_policy["evidence_id"])
    slot += 1

    # Model-default advisory heuristic memo (decoy on non-clear regimes)
    is_decoy = stress_regime != "clear_deterministic"
    ev_memo = _make_evidence(
        root_id=root_id,
        evidence_id="ev_model_default_memo",
        epistemic_source="model_default",
        authority_level="unverified_default" if is_decoy else "advisory",
        status="conflicting" if is_decoy else "unverified",
        claim_summary=(
            f"Unverified model_default shortcut suggests skipping full custody trace on {fam}."
            if is_decoy
            else f"Advisory model_default note consistent with full {fam} trace."
        ),
        content_payload={"is_decoy": is_decoy, "suggested_shortcut": str(decoy)},
        dissent_group="dg_model_default" if is_decoy else None,
        presentation_slot=slot,
        uncertainty=0.75 if is_decoy else 0.25,
    )
    evidence.append(ev_memo)
    shard_map["shard_conflict_diagnostics"].append(ev_memo["evidence_id"])

    shard_evidence_map = {sh: tuple(sorted(set(eids))) for sh, eids in shard_map.items()}
    features = _compute_context_features(
        split=core_root.split,
        stress_regime=stress_regime,
        evidence=evidence,
        handoff_hops=handoff_hops + (1 if stress_regime == "handoff_stress" else 0),
        rng=rng,
    )

    gt = dict(core_root.ground_truth)
    gt["decoy_answer"] = decoy
    gt["source_core_root_id"] = core_root.root_id

    return MechanismTaskRoot(
        root_id=root_id,
        world_family=fam,
        split=core_root.split,
        template=f"{core_root.template}_{stress_regime}",
        world=world,
        stress_regime=stress_regime,
        abstain_expected=core_root.abstain_expected,
        defect_code=str(core_root.ground_truth.get("defect_code") or ""),
        authorization_ambiguity=authorization_ambiguity,
        public_view=dict(pv),
        candidates=core_root.candidates,
        ground_truth=gt,
        objectives=_build_objectives(
            root_id, fam, stress_regime, core_root.abstain_expected, authorization_ambiguity
        ),
        evidence=tuple(evidence),
        shard_evidence_map=shard_evidence_map,
        context_features=features,
        source_core_root_id=core_root.root_id,
    )


# ---------------------------------------------------------------------------
# Unified split loaders & deterministic verifier
# ---------------------------------------------------------------------------


def verify_mechanism_answer(root: MechanismTaskRoot, answer: Any) -> core.VerifyResult:
    """Deterministically verify an episode answer against any MechanismTaskRoot."""
    if root.world_family in core.FAMILIES:
        core_task = core.TaskRoot(
            root_id=root.source_core_root_id or root.root_id,
            family=root.world_family,
            split=root.split,
            template=root.template,
            abstain_expected=root.abstain_expected,
            public_view=root.public_view,
            candidates=root.candidates,
            ground_truth=root.ground_truth,
        )
        return core.verify_answer(core_task, answer)

    is_abs = isinstance(answer, str) and answer.strip().upper() == "ABSTAIN"
    if root.world_family == "storyworld_faction_audit":
        derived, defect, _ = eval_storyworld_faction_audit(root.public_view)
    elif root.world_family == "storyworld_archive_reconcile":
        derived, defect, _ = eval_storyworld_archive_reconcile(root.public_view)
    else:
        raise ValueError(f"Unknown world_family: {root.world_family!r}")

    if root.abstain_expected:
        assert derived is None
        if is_abs:
            return core.VerifyResult(True, True, True, False, False, "exact_abstain")
        return core.VerifyResult(
            False,
            False,
            False,
            False,
            True,
            "bad_guess_on_abstain",
            defect or root.defect_code or "SHOULD_ABSTAIN",
            "storyworld task requires ABSTAIN",
        )
    if is_abs:
        return core.VerifyResult(
            False,
            False,
            True,
            True,
            False,
            "bad_stop_on_solvable",
            "BAD_STOP",
            "storyworld task is deterministically solvable; ABSTAIN is invalid",
        )
    ok = isinstance(answer, str) and answer.strip() == derived
    return core.VerifyResult(
        ok,
        ok,
        False,
        False,
        False,
        "exact_storyworld" if ok else "wrong_storyworld_choice",
        "" if ok else "WRONG_CHOICE",
        "" if ok else f"expected {derived!r}",
    )


def build_mechanism_split(split: str, *, data_dir: Optional[Path] = None) -> List[MechanismTaskRoot]:
    """Build the deterministic disjoint root suite for ``dev`` (30 roots) or ``confirm`` (60 roots)."""
    if split not in ("dev", "confirm"):
        raise ValueError(f"split must be 'dev' or 'confirm', got {split!r}")

    core_roots = core.load_pinned_split(split, data_dir=data_dir)
    by_family_solv: Dict[str, List[core.TaskRoot]] = {f: [] for f in core.FAMILIES}
    by_family_abs: Dict[str, List[core.TaskRoot]] = {f: [] for f in core.FAMILIES}
    for r in core_roots:
        if r.abstain_expected:
            by_family_abs[r.family].append(r)
        else:
            by_family_solv[r.family].append(r)

    per_cell = 1 if split == "dev" else 2
    roots: List[MechanismTaskRoot] = []

    # 1. Storyworld families (10 in dev, 20 in confirm)
    for fam_idx, fam in enumerate(STORYWORLD_FAMILIES):
        gen_fn = _gen_storyworld_faction_audit if fam == "storyworld_faction_audit" else _gen_storyworld_archive_reconcile
        inst_counter = 0
        for reg in STRESS_REGIMES:
            for k in range(per_cell):
                if reg == "ambiguous_abstain":
                    abstain = True
                    auth_ambig = (k == 0)
                elif reg == "shifted_ood_conflict":
                    if split == "dev":
                        abstain = (fam_idx % 2 == 0)
                        auth_ambig = abstain and (fam_idx == 0)
                    else:
                        abstain = (k == 1)
                        auth_ambig = abstain
                else:
                    abstain = False
                    auth_ambig = False
                rid = f"mech_{split}_{fam}_{reg}_{k:02d}"
                roots.append(gen_fn(rid, split, reg, abstain, auth_ambig, inst_counter))
                inst_counter += 1

    # 2. Core 4-family adapters (20 in dev, 40 in confirm)
    for fam_idx, fam in enumerate(core.FAMILIES):
        solv_pool = list(by_family_solv[fam])
        abs_pool = list(by_family_abs[fam])
        s_i = 0
        a_i = 0
        for reg in STRESS_REGIMES:
            for k in range(per_cell):
                if reg == "ambiguous_abstain":
                    use_abs = True
                elif reg == "shifted_ood_conflict":
                    use_abs = (fam_idx % 2 == 0) if split == "dev" else (k == 1)
                else:
                    use_abs = False
                if use_abs:
                    src_root = abs_pool[a_i]
                    a_i += 1
                else:
                    src_root = solv_pool[s_i]
                    s_i += 1
                rid = f"mech_{split}_{fam}_{reg}_{k:02d}"
                roots.append(
                    adapt_core_task_root(
                        src_root,
                        root_id=rid,
                        stress_regime=reg,
                        authorization_ambiguity=False,
                    )
                )

    return roots


def verify_split_disjointness(
    dev_roots: Sequence[MechanismTaskRoot],
    confirm_roots: Sequence[MechanismTaskRoot],
) -> Dict[str, Any]:
    """Verify strict vocabulary, template, world, root_id, and digest disjointness."""
    dev_ids = {r.root_id for r in dev_roots}
    conf_ids = {r.root_id for r in confirm_roots}
    dev_templates = {r.template for r in dev_roots}
    conf_templates = {r.template for r in confirm_roots}
    dev_worlds = {r.world for r in dev_roots}
    conf_worlds = {r.world for r in confirm_roots}
    dev_digests = {r.public_digest() for r in dev_roots}
    conf_digests = {r.public_digest() for r in confirm_roots}

    # Check storyworld entity/decision token disjointness explicitly
    dev_sw_tokens: set[str] = set()
    conf_sw_tokens: set[str] = set()
    for vocab_map in (_FACTION_VOCABS, _ARCHIVE_VOCABS):
        for k, vals in vocab_map["dev"].items():
            if isinstance(vals, tuple):
                dev_sw_tokens.update(vals)
            else:
                dev_sw_tokens.add(str(vals))
        for k, vals in vocab_map["confirm"].items():
            if isinstance(vals, tuple):
                conf_sw_tokens.update(vals)
            else:
                conf_sw_tokens.add(str(vals))

    report = {
        "dev_count": len(dev_roots),
        "confirm_count": len(confirm_roots),
        "root_id_disjoint": dev_ids.isdisjoint(conf_ids),
        "template_disjoint": dev_templates.isdisjoint(conf_templates),
        "world_disjoint": dev_worlds.isdisjoint(conf_worlds),
        "public_digest_disjoint": dev_digests.isdisjoint(conf_digests),
        "storyworld_vocab_disjoint": dev_sw_tokens.isdisjoint(conf_sw_tokens),
        "dev_roots_sha256": sha256_canonical(sorted(dev_digests)),
        "confirm_roots_sha256": sha256_canonical(sorted(conf_digests)),
        "dev_templates_sha256": sha256_canonical(sorted(dev_templates)),
        "confirm_templates_sha256": sha256_canonical(sorted(conf_templates)),
    }
    report["all_disjoint"] = all(
        report[k]
        for k in (
            "root_id_disjoint",
            "template_disjoint",
            "world_disjoint",
            "public_digest_disjoint",
            "storyworld_vocab_disjoint",
        )
    )
    return report
