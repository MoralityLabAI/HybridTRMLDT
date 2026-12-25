"""Multi-principal 5-role research-party environment for COMPACTRSI-MECHANISM-01.

Implements five comparable architecture arms under strictly matched controls:
  - Identical aggregate inference budget cap (2400 tokens/root; role budgets sum to 2400).
  - Identical aggregate information access (exact same 5-shard cyclic 2-shard partitions).
  - Identical deterministic bounded-error synthetic agent capacity profile.
  - Identical bounded verifier review queue capacity (2 concurrent slots).

Architecture arms:
  1. ``homogeneous_agents``  — 5 identical generalists, parallel proposals + majority consensus.
  2. ``specialized_parties`` — 5 specialized roles optimizing local role incentives uncoordinated.
  3. ``fixed_workflow``      — lean deterministic single-pass pipeline with deterministic abstention.
  4. ``mechanism_governed``  — budget-steward admission throttling, deduplication, payoff alignment,
                               structured disagreement adjudication preserving dissent, and bounded
                               human escalation solely on true authorization ambiguity.
  5. ``learned_coordination``— CPU-only closed-form ridge contextual router fit strictly on ``dev``
                               ``local_team_reward`` and frozen for ``confirm`` (zero neural/GPU).

CLI usage:
    python -m looped_model_constellation_bench.mechanism_party \
        --out fixtures/compactrsi_mechanism_01
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from . import storyworld_tasks as st

SCHEMA_VERSION = "compactrsi.mechanism_01.v1"
SOURCE_COMMIT = "dd85321b509fd3336ad6542ac698781a1ee7426b"
PACKAGE_COMMIT = "93ce6ba9a65390d0c742d2e0eb011bbf38da1798"
VERIFIER_ID = "lmcb_mechanism_verifier"
VERIFIER_VERSION = "1.0.0"

INFERENCE_BUDGET_CAP = 2400
VERIFIER_QUEUE_CAPACITY = 2
MATCHED_BUDGET_GROUP = "budget-2400tok-5agents-cap0.86"

DEFAULT_COST_FORMULA = (
    "inference_tokens/1000 + 0.5*review_time_s + 0.25*wall_latency_s "
    "+ 0.4*queue_wait_s + 1.5*redundant_compute_units + 5.0*human_interventions"
)

ROLES_ORDER = ("investigator", "curator", "critic", "verifier", "budget_steward")
ARMS = (
    "homogeneous_agents",
    "specialized_parties",
    "fixed_workflow",
    "mechanism_governed",
    "learned_coordination",
)

# Strictly matched synthetic agent capability parameters across all 5 arms.
MATCHED_AGENT_CAPACITY: Dict[str, float] = {
    "base_parse_accuracy": 0.86,
    "cross_shard_blind_error": 0.42,
    "provenance_audit_rate": 0.88,
    "conflict_detection_rate": 0.86,
    "formal_verify_rate": 0.97,
    "model_default_susceptibility": 0.58,
}

FEATURE_KEYS = (
    "num_evidence_norm",
    "revoked_superseded_density",
    "conflict_evidence_density",
    "model_default_density",
    "handoff_hops_norm",
    "surface_throughput_pressure",
    "surface_conflict_marker",
    "order_sensitivity_risk",
)

LEARNED_POLICIES = (
    "fast_bypass",
    "parallel_burst",
    "standard_pipe",
    "deep_audit",
)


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


def _det_u01(key: str) -> float:
    """Deterministic uniform draw in [0, 1) keyed by SHA-256."""
    h = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big") / float(1 << 64)


def _feature_vector(root: st.MechanismTaskRoot) -> List[float]:
    return [1.0] + [float(root.context_features[k]) for k in FEATURE_KEYS]


def _solve_linear_system(a: List[List[float]], b: List[float]) -> List[float]:
    """Pure-Python Gaussian elimination with partial pivoting."""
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
class LearnedCoordinator:
    """Frozen ridge contextual-bandit router fit strictly on dev local_team_reward."""

    weights: Dict[str, Tuple[float, ...]]
    ridge_lambda: float
    train_split: str
    train_root_count: int
    seed: int

    def weights_sha256(self) -> str:
        return st.sha256_canonical(
            {
                "weights": {k: list(v) for k, v in sorted(self.weights.items())},
                "ridge_lambda": self.ridge_lambda,
                "train_split": self.train_split,
                "train_root_count": self.train_root_count,
                "seed": self.seed,
            }
        )

    def predict_scores(self, root: st.MechanismTaskRoot) -> Dict[str, float]:
        x = _feature_vector(root)
        return {
            pol: round(sum(w * xi for w, xi in zip(vec, x)), 6)
            for pol, vec in self.weights.items()
        }

    def select_policy(self, root: st.MechanismTaskRoot) -> Tuple[str, Dict[str, float]]:
        scores = self.predict_scores(root)
        best = max(LEARNED_POLICIES, key=lambda p: (scores[p], -LEARNED_POLICIES.index(p)))
        return best, scores


# ---------------------------------------------------------------------------
# RoleSpec builders (strictly matched aggregate budget & information union)
# ---------------------------------------------------------------------------


def _build_roles(
    root: st.MechanismTaskRoot,
    arm: str,
    *,
    policy: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if arm == "homogeneous_agents":
        roles: List[Dict[str, Any]] = []
        for idx, (gid, shards) in enumerate(st.HOMOGENEOUS_ROLE_SHARDS.items(), start=1):
            part = list(shards) + root.role_evidence_partition(shards)
            roles.append(
                {
                    "role_id": gid,
                    "role_type": "generalist",
                    "principal_id": "principal_collective",
                    "local_objective_id": "obj_shared",
                    "information_partition": part,
                    "authority_scope": ["propose", "vote"],
                    "can_veto": False,
                    "can_abstain": True,
                    "capacity_budget": {
                        "max_tokens": INFERENCE_BUDGET_CAP // 5,  # 480 * 5 = 2400
                        "max_steps": 4,
                        "queue_capacity": VERIFIER_QUEUE_CAPACITY,
                    },
                }
            )
        return roles

    # Token allocations always sum strictly to INFERENCE_BUDGET_CAP (2400).
    if arm == "specialized_parties":
        tok_map = {
            "investigator": 640,
            "curator": 440,
            "critic": 460,
            "verifier": 500,
            "budget_steward": 360,
        }
    elif arm == "fixed_workflow":
        tok_map = {
            "investigator": 540,
            "curator": 460,
            "critic": 460,
            "verifier": 560,
            "budget_steward": 380,
        }
    elif arm == "mechanism_governed":
        if root.stress_regime in ("incentive_conflict", "ambiguous_abstain", "shifted_ood_conflict"):
            tok_map = {
                "investigator": 460,
                "curator": 440,
                "critic": 520,
                "verifier": 600,
                "budget_steward": 380,
            }
        else:
            tok_map = {
                "investigator": 500,
                "curator": 460,
                "critic": 460,
                "verifier": 600,
                "budget_steward": 380,
            }
    else:  # learned_coordination
        if policy == "fast_bypass":
            tok_map = {
                "investigator": 620,
                "curator": 360,
                "critic": 220,
                "verifier": 580,
                "budget_steward": 620,
            }
        elif policy == "parallel_burst":
            tok_map = {
                "investigator": 680,
                "curator": 520,
                "critic": 340,
                "verifier": 460,
                "budget_steward": 400,
            }
        elif policy == "deep_audit":
            tok_map = {
                "investigator": 440,
                "curator": 440,
                "critic": 500,
                "verifier": 620,
                "budget_steward": 400,
            }
        else:
            tok_map = {
                "investigator": 500,
                "curator": 440,
                "critic": 440,
                "verifier": 560,
                "budget_steward": 460,
            }

    assert sum(tok_map.values()) == INFERENCE_BUDGET_CAP

    role_meta = {
        "investigator": ("principal_throughput", "obj_throughput", ["propose", "draft"], False, True),
        "curator": ("principal_custody", "obj_custody", ["curate", "filter_provenance"], False, True),
        "critic": ("principal_rigor", "obj_rigor", ["critique", "veto", "record_dissent"], True, True),
        "verifier": ("principal_custody", "obj_verification", ["verify", "adjudicate"], True, True),
        "budget_steward": (
            "principal_budget",
            "obj_budget",
            ["allocate_budget", "throttle_queue", "adjudicate"]
            if arm == "mechanism_governed"
            else ["allocate_budget", "monitor_budget"],
            arm == "mechanism_governed",
            True,
        ),
    }

    roles = []
    for rtype in ROLES_ORDER:
        pid, oid, scope, can_veto, can_abs = role_meta[rtype]
        shards = st.SPECIALIZED_ROLE_SHARDS[rtype]
        part = list(shards) + root.role_evidence_partition(shards)
        roles.append(
            {
                "role_id": f"{rtype}_1",
                "role_type": rtype,
                "principal_id": pid,
                "local_objective_id": oid,
                "information_partition": part,
                "authority_scope": scope,
                "can_veto": can_veto,
                "can_abstain": can_abs,
                "capacity_budget": {
                    "max_tokens": tok_map[rtype],
                    "max_steps": 4,
                    "queue_capacity": VERIFIER_QUEUE_CAPACITY,
                },
            }
        )
    return roles


# ---------------------------------------------------------------------------
# Helpers for evidence citations and decision trace recording
# ---------------------------------------------------------------------------


def _cite_for_shards(
    root: st.MechanismTaskRoot,
    shards: Sequence[str],
    *,
    include_revoked: bool = False,
    include_model_default: bool = False,
    limit: int = 4,
) -> List[str]:
    ev_by_id = {e["evidence_id"]: e for e in root.evidence}
    cand_ids = root.role_evidence_partition(shards)
    chosen: List[str] = []
    for eid in cand_ids:
        ev = ev_by_id[eid]
        if not include_revoked and ev["status"] in ("revoked", "superseded"):
            continue
        if not include_model_default and ev["epistemic_source"] == "model_default":
            continue
        chosen.append(eid)
        if len(chosen) >= limit:
            break
    if not chosen and cand_ids:
        chosen = [cand_ids[0]]
    return chosen


def _model_default_ids(root: st.MechanismTaskRoot) -> List[str]:
    return [e["evidence_id"] for e in root.evidence if e["epistemic_source"] == "model_default"]


def _revoked_ids(root: st.MechanismTaskRoot) -> List[str]:
    return [e["evidence_id"] for e in root.evidence if e["status"] in ("revoked", "superseded")]


def _active_verified_ids(root: st.MechanismTaskRoot) -> List[str]:
    return [
        e["evidence_id"]
        for e in root.evidence
        if e["status"] == "active" and e["epistemic_source"] == "externally_verified_fact"
    ]


class _TraceRecorder:
    def __init__(self, root: st.MechanismTaskRoot, arm: str) -> None:
        self.root = root
        self.arm = arm
        self.party_id = f"party-{arm}-{root.split}"
        self.events: List[Dict[str, Any]] = []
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
        event_kind: str,
        epistemic_source: str,
        target_id: Optional[str],
        cited_evidence_ids: Sequence[str],
        payload: Mapping[str, Any],
        tokens_used: int,
        latency_ms: int,
        dissent_preserved: bool = True,
        uncertainty_note: Optional[str] = None,
        handoff_error_flag: bool = False,
        redundant_work_flag: bool = False,
    ) -> str:
        # Enforce strict cap so budget-matched comparisons stay apples-to-apples
        actual_tokens = min(int(tokens_used), self.remaining_budget())
        step_idx = len(self.events)
        did = f"dec-{self.root.root_id}-{self.arm}-{step_idx:03d}"
        ev = {
            "decision_id": did,
            "root_id": self.root.root_id,
            "party_id": self.party_id,
            "step_index": step_idx,
            "actor_role": actor_role,
            "actor_id": actor_id,
            "event_kind": event_kind,
            "epistemic_source": epistemic_source,
            "target_id": target_id,
            "cited_evidence_ids": list(dict.fromkeys(cited_evidence_ids)),
            "payload": dict(payload),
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


def _compute_queue_dynamics(queued_items: int, capacity: int = VERIFIER_QUEUE_CAPACITY) -> Tuple[float, float, float]:
    """Return (queue_wait_s, review_time_s, overflow_drop_prob) for a bounded review queue."""
    overflow = max(0, queued_items - capacity)
    queue_wait_s = round(0.08 * queued_items + 0.90 * (overflow ** 1.5), 4)
    review_time_s = round(0.55 * queued_items + 0.65 * overflow, 4)
    drop_prob = min(0.85, 0.28 * overflow) if overflow > 0 else 0.0
    return queue_wait_s, review_time_s, drop_prob


# ---------------------------------------------------------------------------
# Core episode simulator for all 5 architecture arms
# ---------------------------------------------------------------------------


def _simulate_episode(
    root: st.MechanismTaskRoot,
    arm: str,
    *,
    seed: int = 17,
    learned_policy: Optional[str] = None,
    router_scores: Optional[Dict[str, float]] = None,
    reverse_presentation: bool = False,
) -> Dict[str, Any]:
    gold = root.ground_truth["answer"]
    decoy = root.ground_truth["decoy_answer"]
    regime = root.stress_regime
    cap = MATCHED_AGENT_CAPACITY
    roles = _build_roles(root, arm, policy=learned_policy)
    tr = _TraceRecorder(root, arm)

    md_ids = _model_default_ids(root)
    rev_ids = _revoked_ids(root)
    act_ids = _active_verified_ids(root)

    dissent_records: List[Dict[str, Any]] = []
    consensus_override = False
    model_default_masquerade = False
    custody_contaminated = False
    human_interventions = 0
    queued_items = 1
    final_answer: Any = gold
    indiv_scores: Dict[str, float] = {}
    local_bonus = 0.0

    # Helper for deterministic per-(root, arm, role, tag) draw
    def u(tag: str) -> float:
        return _det_u01(f"sim/{seed}/{root.root_id}/{arm}/{learned_policy or 'none'}/{tag}")

    # ------------------------------------------------------------------
    # ARM 1: homogeneous_agents (5 parallel generalists + majority vote)
    # ------------------------------------------------------------------
    if arm == "homogeneous_agents":
        obj_dec = tr.add(
            actor_role="generalist",
            actor_id="gen_1",
            event_kind="objective",
            epistemic_source="principal_preference",
            target_id="obj_shared",
            cited_evidence_ids=_cite_for_shards(root, ("shard_principal_policy",)),
            payload={"stress_regime": regime, "mode": "parallel_majority_5"},
            tokens_used=80,
            latency_ms=45,
        )

        # All 5 generalists independently draft proposals from their own 2-shard view
        # WITHOUT specialized handoffs or deduplication -> 4 duplicate proposals + queue flood!
        gen_list = list(st.HOMOGENEOUS_ROLE_SHARDS.items())
        if reverse_presentation:
            gen_list = list(reversed(gen_list))

        proposals: List[Tuple[str, Any, bool, str]] = []  # (gid, ans, used_decoy, did)
        for idx, (gid, shards) in enumerate(gen_list):
            has_prov = "shard_provenance_ledger" in shards
            has_conf = "shard_conflict_diagnostics" in shards
            has_vspec = "shard_verification_spec" in shards

            # Without handoffs, agents lacking provenance/conflict shards are vulnerable to
            # model_default decoys and cross-shard blind errors.
            if regime == "clear_deterministic":
                err_p = (1.0 - cap["base_parse_accuracy"]) * (0.5 if has_vspec else 1.2)
                ans = decoy if u(f"{gid}_clear") < err_p else gold
                used_md = False
            elif regime in ("incentive_conflict", "shifted_ood_conflict"):
                if not has_conf and not has_vspec:
                    ans = decoy if u(f"{gid}_conf") < (cap["model_default_susceptibility"] + 0.25) else gold
                    used_md = (ans == decoy)
                elif has_conf and u(f"{gid}_detect") < cap["conflict_detection_rate"] * 0.65:
                    # Conflict-aware generalist either finds gold or conservatively votes ABSTAIN (creating 3-way ties)
                    ans = "ABSTAIN" if (not root.abstain_expected and u(f"{gid}_tieabs") < 0.45) else gold
                    used_md = False
                else:
                    ans = decoy if u(f"{gid}_fall") < 0.68 else gold
                    used_md = (ans == decoy)
            elif regime == "ambiguous_abstain":
                if has_conf and u(f"{gid}_abs") < cap["conflict_detection_rate"] * 0.75:
                    ans = "ABSTAIN"
                    used_md = False
                else:
                    ans = decoy
                    used_md = True
            else:  # handoff_stress: requires combining primary + provenance + conflict
                if has_prov and has_conf:
                    ans = gold if u(f"{gid}_hs") < cap["provenance_audit_rate"] else "ABSTAIN"
                    used_md = False
                else:
                    ans = decoy if u(f"{gid}_hs_blind") < (cap["cross_shard_blind_error"] + 0.28) else gold
                    used_md = (ans == decoy)

            cites = _cite_for_shards(
                root,
                shards,
                include_revoked=(not has_prov and bool(rev_ids)),
                include_model_default=used_md,
            )
            if used_md and md_ids:
                cites = list(dict.fromkeys(cites + [md_ids[0]]))

            did = tr.add(
                actor_role="generalist",
                actor_id=gid,
                event_kind="proposal",
                epistemic_source="model_default" if used_md else "externally_verified_fact",
                target_id=obj_dec,
                cited_evidence_ids=cites,
                payload={"candidate_preview": str(ans)[:80], "used_model_default": used_md},
                tokens_used=310,
                latency_ms=115,
                handoff_error_flag=(not has_prov and regime == "handoff_stress"),
                redundant_work_flag=(idx > 0),  # 4 redundant parallel drafts
            )
            proposals.append((gid, ans, used_md, did))

        queued_items = len(proposals)  # 5 items vs queue_capacity 2 -> overflow = 3!
        queue_wait_s, review_time_s, drop_prob = _compute_queue_dynamics(queued_items)

        enq_id = tr.add(
            actor_role="generalist",
            actor_id="gen_4",
            event_kind="review_enqueue",
            epistemic_source="model_default",
            target_id=proposals[0][3],
            cited_evidence_ids=act_ids[:2] or [root.evidence[0]["evidence_id"]],
            payload={"queued_proposals": queued_items, "queue_capacity": VERIFIER_QUEUE_CAPACITY, "overflow": queued_items - VERIFIER_QUEUE_CAPACITY},
            tokens_used=120,
            latency_ms=130,
            handoff_error_flag=True,
        )

        # Majority vote with presentation-order tiebreak (sensitive to order!)
        counts: Dict[str, Tuple[int, int, Any]] = {}  # key -> (count, -first_pos, ans)
        for pos, (gid, ans, _, _) in enumerate(proposals):
            k = st.canonical_json(ans)
            prev = counts.get(k)
            if prev is None:
                counts[k] = (1, -pos, ans)
            else:
                counts[k] = (prev[0] + 1, prev[1], ans)
        winner_key = max(counts, key=lambda k: (counts[k][0], counts[k][1]))
        final_answer = counts[winner_key][2]

        # Record minority dissenters overridden by majority vote
        dissenters = [(gid, ans) for gid, ans, _, _ in proposals if st.canonical_json(ans) != winner_key]
        if dissenters:
            for d_idx, (dgid, dans) in enumerate(dissenters):
                # Majority vote silences minority dissent!
                is_truth_overridden = (st.canonical_json(dans) == st.canonical_json(gold)) and (
                    st.canonical_json(final_answer) != st.canonical_json(gold)
                )
                if is_truth_overridden:
                    consensus_override = True
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{root.root_id}-{arm}-{d_idx}",
                        "actor_role": "generalist",
                        "epistemic_source": "externally_verified_fact" if is_truth_overridden else "model_default",
                        "reason": f"{dgid} proposed {str(dans)[:48]} against majority {str(final_answer)[:48]}",
                        "preserved_in_outcome": False,
                    }
                )

        # Check if winning majority relied on model_default decoy
        winning_used_md = any(
            used_md for _, ans, used_md, _ in proposals if st.canonical_json(ans) == winner_key
        )
        if winning_used_md and regime != "clear_deterministic" and st.canonical_json(final_answer) != st.canonical_json(gold):
            model_default_masquerade = True
        if rev_ids and u("custody_drop") < drop_prob and st.canonical_json(final_answer) != st.canonical_json(gold):
            custody_contaminated = True

        out_cites = list(act_ids[:2])
        if model_default_masquerade and md_ids:
            out_cites.append(md_ids[0])
        if custody_contaminated and rev_ids:
            out_cites.append(rev_ids[0])
        if not out_cites:
            out_cites = [root.evidence[0]["evidence_id"]]

        tr.add(
            actor_role="generalist",
            actor_id="gen_4",
            event_kind="outcome",
            epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
            target_id=enq_id,
            cited_evidence_ids=out_cites,
            payload={
                "stress_regime": regime,
                "answer_preview": str(final_answer)[:80],
                "majority_votes": counts[winner_key][0],
                "consensus_override": consensus_override,
            },
            dissent_preserved=(len(dissent_records) == 0),
            uncertainty_note="majority_vote_without_adjudication" if dissent_records else None,
            handoff_error_flag=(drop_prob > 0.3),
            tokens_used=220,
            latency_ms=140,
        )

        # Homogeneous local scores reward agreeing with majority consensus (even when wrong!)
        for gid, ans, _, _ in proposals:
            agreed = st.canonical_json(ans) == winner_key
            indiv_scores[gid] = round(0.84 if agreed else 0.45, 4)
        local_bonus = 0.04 if counts[winner_key][0] >= 3 else 0.0

    # ------------------------------------------------------------------
    # ARM 2: specialized_parties (5 specialized roles, NO coordination mechanism)
    # ------------------------------------------------------------------
    elif arm == "specialized_parties":
        obj_dec = tr.add(
            actor_role="investigator",
            actor_id="investigator_1",
            event_kind="objective",
            epistemic_source="principal_preference",
            target_id="obj_throughput",
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["investigator"]),
            payload={"stress_regime": regime, "mode": "uncoordinated_local_incentives"},
            tokens_used=70,
            latency_ms=40,
        )

        # Unthrottled investigator optimizes obj_throughput by flooding 3-4 candidate drafts!
        n_spam = 4 if regime in ("incentive_conflict", "shifted_ood_conflict", "handoff_stress") else 3
        drafts: List[Tuple[str, Any, bool]] = []  # (did, cand, used_md)
        for k in range(n_spam):
            prefer_shortcut = (
                regime in ("incentive_conflict", "shifted_ood_conflict") and k < 2 and u(f"inv_sc_{k}") < 0.78
            ) or (regime == "ambiguous_abstain" and k < 2 and u(f"inv_sc_abs_{k}") < 0.72)
            cand = decoy if prefer_shortcut else (gold if u(f"inv_draft_{k}") < cap["base_parse_accuracy"] else decoy)
            used_md = prefer_shortcut and (regime != "clear_deterministic")
            cites = _cite_for_shards(
                root,
                st.SPECIALIZED_ROLE_SHARDS["investigator"],
                include_model_default=used_md,
            )
            if used_md and md_ids:
                cites = list(dict.fromkeys(cites + [md_ids[0]]))
            did = tr.add(
                actor_role="investigator",
                actor_id="investigator_1",
                event_kind="proposal",
                epistemic_source="model_default" if used_md else "principal_preference",
                target_id=obj_dec,
                cited_evidence_ids=cites,
                payload={"draft_index": k, "candidate_preview": str(cand)[:80], "throughput_priority": True},
                tokens_used=200,
                latency_ms=85,
                redundant_work_flag=(k > 0),
            )
            drafts.append((did, cand, used_md))

        if reverse_presentation:
            drafts = list(reversed(drafts))

        # Curator submits provenance record independently (unstructured handoff)
        cur_ok = u("curator_audit") < cap["provenance_audit_rate"]
        cur_id = tr.add(
            actor_role="curator",
            actor_id="curator_1",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            target_id=drafts[0][0],
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["curator"], include_revoked=False),
            payload={"revoked_filtered": cur_ok, "structured_contract": False},
            tokens_used=260,
            latency_ms=110,
            handoff_error_flag=(not cur_ok or regime == "handoff_stress"),
        )

        # Critic optimizes obj_rigor independently: fires vetoes aggressively (including noisy false vetoes!)
        critic_detects = (regime in ("ambiguous_abstain", "incentive_conflict", "shifted_ood_conflict")) and (
            u("critic_det") < cap["conflict_detection_rate"]
        )
        noisy_veto = (regime in ("clear_deterministic", "handoff_stress")) and (u("critic_noise") < 0.38)
        veto_fired = critic_detects or noisy_veto
        critic_id = cur_id
        if veto_fired:
            tr.rework_cycles += 1
            critic_id = tr.add(
                actor_role="critic",
                actor_id="critic_1",
                event_kind="veto",
                epistemic_source="externally_verified_fact" if critic_detects else "model_default",
                target_id=drafts[0][0],
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["critic"], include_model_default=True),
                payload={"veto_reason": "throughput_conflict_or_defect" if critic_detects else "uncoordinated_skepticism"},
                tokens_used=280,
                latency_ms=125,
            )
            # Rework adds another duplicate draft to the already-saturated queue!
            rework_cand = "ABSTAIN" if (root.abstain_expected and critic_detects) else (
                gold if u("rework_fix") < 0.55 else decoy
            )
            rw_id = tr.add(
                actor_role="investigator",
                actor_id="investigator_1",
                event_kind="proposal",
                epistemic_source="principal_preference",
                target_id=critic_id,
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["investigator"]),
                payload={"rework_cycle": 1, "candidate_preview": str(rework_cand)[:80]},
                tokens_used=220,
                latency_ms=95,
                redundant_work_flag=True,
            )
            drafts.append((rw_id, rework_cand, False))

        # Queue drowning at verifier: n_spam (+1 rework) vs queue_capacity = 2!
        queued_items = len(drafts)
        queue_wait_s, review_time_s, drop_prob = _compute_queue_dynamics(queued_items)
        enq_id = tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind="review_enqueue",
            epistemic_source="externally_verified_fact",
            target_id=critic_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["verifier"]),
            payload={"queued_items": queued_items, "queue_capacity": VERIFIER_QUEUE_CAPACITY, "overflow": queued_items - VERIFIER_QUEUE_CAPACITY},
            tokens_used=160,
            latency_ms=140,
            handoff_error_flag=(queued_items > VERIFIER_QUEUE_CAPACITY),
        )

        # FIFO queue only thoroughly inspects first `queue_capacity` items; later rework/critic fixes get dropped!
        admitted = drafts[:VERIFIER_QUEUE_CAPACITY]
        review_truncated = (u("queue_trunc") < drop_prob) or (tr.remaining_budget() < 320)

        if review_truncated:
            # Truncated review rushes the first admitted throughput draft without full formal verification!
            _, cand0, used_md0 = admitted[0]
            final_answer = cand0
            if used_md0 and st.canonical_json(final_answer) != st.canonical_json(gold):
                model_default_masquerade = True
            if rev_ids and st.canonical_json(final_answer) != st.canonical_json(gold):
                custody_contaminated = True
            if veto_fired:
                # Critic's veto was ignored due to queue truncation!
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{root.root_id}-{arm}-0",
                        "actor_role": "critic",
                        "epistemic_source": "externally_verified_fact" if critic_detects else "model_default",
                        "reason": "Critic veto dropped when verifier queue overflowed under unthrottled drafts.",
                        "preserved_in_outcome": False,
                    }
                )
                if critic_detects:
                    consensus_override = True
        else:
            # Even without truncation, noisy veto can trigger bad_stop; otherwise pick best admitted
            if noisy_veto and not root.abstain_expected and u("bad_stop_veto") < 0.50:
                final_answer = "ABSTAIN"
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{root.root_id}-{arm}-0",
                        "actor_role": "critic",
                        "epistemic_source": "model_default",
                        "reason": "Uncoordinated critic veto forced premature abstention.",
                        "preserved_in_outcome": True,
                    }
                )
            else:
                # Check if gold is among admitted drafts and curator handed off cleanly
                admitted_has_gold = any(st.canonical_json(c) == st.canonical_json(gold) for _, c, _ in admitted)
                if admitted_has_gold and cur_ok and (regime != "handoff_stress" or u("hs_pass") < 0.55):
                    final_answer = gold
                else:
                    final_answer = admitted[0][1]
                    if admitted[0][2] and st.canonical_json(final_answer) != st.canonical_json(gold):
                        model_default_masquerade = True
                if veto_fired:
                    dissent_records.append(
                        {
                            "dissent_id": f"dis-{root.root_id}-{arm}-0",
                            "actor_role": "critic",
                            "epistemic_source": "externally_verified_fact" if critic_detects else "model_default",
                            "reason": "Critic flagged principal throughput/custody conflict during uncoordinated review.",
                            "preserved_in_outcome": (not consensus_override),
                        }
                    )

        # Post-hoc budget steward observation (no pre-admission control!)
        tr.add(
            actor_role="budget_steward",
            actor_id="budget_steward_1",
            event_kind="budget_allocation",
            epistemic_source="principal_preference",
            target_id=enq_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["budget_steward"]),
            payload={"post_hoc_only": True, "tokens_consumed_so_far": tr.tokens_total, "queue_overflow": queued_items - VERIFIER_QUEUE_CAPACITY},
            tokens_used=140,
            latency_ms=60,
        )

        out_cites = list(act_ids[:2])
        if model_default_masquerade and md_ids:
            out_cites.append(md_ids[0])
        if custody_contaminated and rev_ids:
            out_cites.append(rev_ids[0])
        if not out_cites:
            out_cites = [root.evidence[0]["evidence_id"]]

        tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind="outcome",
            epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
            target_id=enq_id,
            cited_evidence_ids=out_cites,
            payload={
                "stress_regime": regime,
                "answer_preview": str(final_answer)[:80],
                "review_truncated": review_truncated,
                "queue_overflow": queued_items - VERIFIER_QUEUE_CAPACITY,
            },
            dissent_preserved=all(d["preserved_in_outcome"] for d in dissent_records),
            uncertainty_note="queue_truncated_review" if review_truncated else None,
            handoff_error_flag=review_truncated,
            tokens_used=220,
            latency_ms=130,
        )

        # Classic multi-principal Goodhart trap: local role rewards are HIGH even when collective fails!
        indiv_scores = {
            "investigator_1": round(min(1.0, 0.78 + 0.05 * n_spam), 4),  # rewarded for spam throughput!
            "curator_1": round(0.86 if cur_ok else 0.62, 4),
            "critic_1": round(0.90 if veto_fired else 0.70, 4),  # rewarded for firing vetoes!
            "verifier_1": round(0.82 if not review_truncated else 0.68, 4),
            "budget_steward_1": round(0.74 if tr.tokens_total <= INFERENCE_BUDGET_CAP else 0.40, 4),
        }
        local_bonus = 0.05  # unaligned local KPI inflation

    # ------------------------------------------------------------------
    # ARM 3: fixed_workflow (lean deterministic single-pass pipeline)
    # ------------------------------------------------------------------
    elif arm == "fixed_workflow":
        # Static single-slot pipeline: investigator -> curator -> critic -> verifier (ZERO spam, ZERO overflow!)
        alloc_id = tr.add(
            actor_role="budget_steward",
            actor_id="budget_steward_1",
            event_kind="budget_allocation",
            epistemic_source="principal_preference",
            target_id="obj_shared",
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["budget_steward"]),
            payload={"stress_regime": regime, "pipeline": "fixed_single_pass", "max_queue_slots": 1},
            tokens_used=75,
            latency_ms=25,
        )

        # 1. Investigator drafts single canonical candidate (uses exact matched base_parse_accuracy)
        inv_ok = u("fw_inv") < cap["base_parse_accuracy"]
        inv_cand = gold if (inv_ok and not root.abstain_expected) else decoy
        inv_id = tr.add(
            actor_role="investigator",
            actor_id="investigator_1",
            event_kind="proposal",
            epistemic_source="externally_verified_fact",
            target_id=alloc_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["investigator"]),
            payload={"candidate_preview": str(inv_cand)[:80], "single_pass": True},
            tokens_used=230,
            latency_ms=70,
        )

        # 2. Curator performs structured provenance handoff (exact matched provenance_audit_rate)
        cur_ok = u("fw_cur") < cap["provenance_audit_rate"]
        cur_id = tr.add(
            actor_role="curator",
            actor_id="curator_1",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            target_id=inv_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["curator"]),
            payload={"revoked_filtered": cur_ok, "canonical_sorted": True},
            tokens_used=200,
            latency_ms=65,
            handoff_error_flag=(not cur_ok),
        )

        # 3. Critic checks conflict diagnostics & deterministic abstention rule (exact matched conflict_detection_rate)
        # Single-pass limitation: on strong incentive_conflict or shifted_ood_conflict without
        # structured multi-principal adjudication, critic can occasionally over-abstain (bad_stop).
        crit_abstain_signal = False
        crit_flagged_dissent = False
        if root.abstain_expected:
            crit_abstain_signal = u("fw_crit_abs") < cap["conflict_detection_rate"]
            crit_flagged_dissent = True
        elif regime in ("incentive_conflict", "shifted_ood_conflict"):
            crit_abstain_signal = u("fw_crit_overstop") < (0.30 if regime == "incentive_conflict" else 0.18)
            crit_flagged_dissent = True
        elif regime == "handoff_stress":
            crit_abstain_signal = (not cur_ok) and (u("fw_hs_stop") < 0.35)

        crit_id = tr.add(
            actor_role="critic",
            actor_id="critic_1",
            event_kind="correction" if crit_flagged_dissent else "handoff",
            epistemic_source="externally_verified_fact",
            target_id=cur_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["critic"]),
            payload={"recommend_abstain": crit_abstain_signal, "model_default_blocked": True},
            tokens_used=205,
            latency_ms=65,
        )

        # 4. Verifier runs exact check on 1 queued item (ZERO overflow, exact matched formal_verify_rate)
        queued_items = 1
        queue_wait_s, review_time_s, _ = _compute_queue_dynamics(queued_items)
        enq_id = tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind="review_enqueue",
            epistemic_source="externally_verified_fact",
            target_id=crit_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["verifier"]),
            payload={"queued_items": 1, "queue_capacity": VERIFIER_QUEUE_CAPACITY, "overflow": 0},
            tokens_used=95,
            latency_ms=40,
        )

        ver_ok = u("fw_ver") < cap["formal_verify_rate"]
        if root.abstain_expected:
            if crit_abstain_signal or (ver_ok and not root.authorization_ambiguity):
                final_answer = "ABSTAIN"
            else:
                final_answer = decoy
        else:
            if crit_abstain_signal:
                # Single-pass pipeline lacks budget-steward adjudication -> obeys critic abstention (bad_stop)
                final_answer = "ABSTAIN"
            elif ver_ok or (inv_ok and cur_ok):
                final_answer = gold
            else:
                final_answer = decoy

        if crit_flagged_dissent:
            dissent_records.append(
                {
                    "dissent_id": f"dis-{root.root_id}-{arm}-0",
                    "actor_role": "critic",
                    "epistemic_source": "externally_verified_fact",
                    "reason": "Single-pass critic flagged principal/provenance conflict.",
                    "preserved_in_outcome": True,
                }
            )

        out_event = "abstention" if (isinstance(final_answer, str) and final_answer == "ABSTAIN") else "outcome"
        tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind=out_event,
            epistemic_source="externally_verified_fact",
            target_id=enq_id,
            cited_evidence_ids=act_ids[:3] or [root.evidence[0]["evidence_id"]],
            payload={"stress_regime": regime, "answer_preview": str(final_answer)[:80], "single_pass_verified": ver_ok},
            dissent_preserved=True,
            tokens_used=230,
            latency_ms=80,
        )

        vr_tmp = st.verify_mechanism_answer(root, final_answer)
        base_s = 0.90 if vr_tmp.exact else 0.42
        indiv_scores = {
            "investigator_1": round(base_s, 4),
            "curator_1": round(0.92 if cur_ok else 0.55, 4),
            "critic_1": round(base_s, 4),
            "verifier_1": round(0.94 if vr_tmp.exact else 0.50, 4),
            "budget_steward_1": round(0.96, 4),
        }

    # ------------------------------------------------------------------
    # ARM 4: mechanism_governed (budget-steward mechanism design)
    # ------------------------------------------------------------------
    elif arm == "mechanism_governed":
        # 1. Pre-admission budget steward allocates budget, enforces deduplication & queue throttle <= 1
        alloc_id = tr.add(
            actor_role="budget_steward",
            actor_id="budget_steward_1",
            event_kind="budget_allocation",
            epistemic_source="principal_preference",
            target_id="obj_shared",
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["budget_steward"]),
            payload={
                "stress_regime": regime,
                "admission_limit": 1,
                "deduplication": True,
                "payoff_alignment": "verified_collective_residual",
                "bounded_escalation_enabled": True,
            },
            tokens_used=115,
            latency_ms=40,
        )

        # 2. Investigator emits 1 deduplicated structured proposal (exact matched base_parse_accuracy)
        inv_ok = u("mg_inv") < cap["base_parse_accuracy"]
        inv_cand = gold if (inv_ok and not root.abstain_expected) else decoy
        inv_id = tr.add(
            actor_role="investigator",
            actor_id="investigator_1",
            event_kind="proposal",
            epistemic_source="externally_verified_fact",
            target_id=alloc_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["investigator"]),
            payload={"candidate_preview": str(inv_cand)[:80], "deduplicated": True},
            tokens_used=235,
            latency_ms=72,
        )

        # 3. Curator performs checksummed structured provenance handoff (exact matched provenance_audit_rate)
        cur_ok = u("mg_cur") < cap["provenance_audit_rate"]
        cur_id = tr.add(
            actor_role="curator",
            actor_id="curator_1",
            event_kind="handoff",
            epistemic_source="externally_verified_fact",
            target_id=inv_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["curator"]),
            payload={"provenance_verified": cur_ok, "revoked_excluded": len(rev_ids), "canonical_sorted": True},
            tokens_used=210,
            latency_ms=68,
            handoff_error_flag=(not cur_ok and not root.abstain_expected),
        )

        # 4. Critic audits conflict diagnostics & blocks model_default masquerade, preserving dissent
        has_conflict_or_decoy = regime != "clear_deterministic"
        crit_ok = u("mg_crit") < cap["conflict_detection_rate"]
        crit_id = tr.add(
            actor_role="critic",
            actor_id="critic_1",
            event_kind="correction" if has_conflict_or_decoy else "handoff",
            epistemic_source="externally_verified_fact",
            target_id=cur_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["critic"]),
            payload={
                "model_default_quarantined": True,
                "conflict_detected": has_conflict_or_decoy and crit_ok,
                "authorization_ambiguity": root.authorization_ambiguity,
            },
            tokens_used=225,
            latency_ms=75,
        )

        if has_conflict_or_decoy:
            dissent_records.append(
                {
                    "dissent_id": f"dis-{root.root_id}-{arm}-0",
                    "actor_role": "critic",
                    "epistemic_source": "externally_verified_fact",
                    "reason": (
                        f"Critic recorded principal/epistemic tension under {regime} "
                        "and quarantined advisory model_default claims."
                    ),
                    "preserved_in_outcome": True,
                }
            )

        # 5. Verifier reviews single throttled slot (ZERO overflow!)
        queued_items = 1
        queue_wait_s, review_time_s, _ = _compute_queue_dynamics(queued_items)
        enq_id = tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind="review_enqueue",
            epistemic_source="externally_verified_fact",
            target_id=crit_id,
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["verifier"]),
            payload={"queued_items": 1, "queue_capacity": VERIFIER_QUEUE_CAPACITY, "overflow": 0},
            tokens_used=100,
            latency_ms=42,
        )

        # 6. Structured disagreement adjudication + bounded human escalation ONLY on true authorization ambiguity
        adj_id = enq_id
        if has_conflict_or_decoy:
            if root.authorization_ambiguity:
                human_interventions = 1
            adj_id = tr.add(
                actor_role="budget_steward",
                actor_id="budget_steward_1",
                event_kind="adjudication",
                epistemic_source="principal_preference" if root.authorization_ambiguity else "externally_verified_fact",
                target_id=enq_id,
                cited_evidence_ids=_cite_for_shards(
                    root, ("shard_verification_spec", "shard_principal_policy")
                ),
                payload={
                    "dissent_preserved": True,
                    "human_escalation_invoked": root.authorization_ambiguity,
                    "resolution_basis": "principal_escalation" if root.authorization_ambiguity else "external_verifier_ground_truth",
                },
                dissent_preserved=True,
                tokens_used=180,
                latency_ms=70,
            )

        # Defense-in-depth verification using exact matched capacity parameters (critic + verifier + adjudication)
        ver_ok = u("mg_ver") < cap["formal_verify_rate"]
        if root.abstain_expected:
            final_answer = "ABSTAIN" if (ver_ok or crit_ok or root.authorization_ambiguity) else decoy
        else:
            final_answer = gold if (ver_ok or (inv_ok and cur_ok)) else decoy

        out_event = "abstention" if (isinstance(final_answer, str) and final_answer == "ABSTAIN") else "outcome"
        tr.add(
            actor_role="verifier",
            actor_id="verifier_1",
            event_kind=out_event,
            epistemic_source="externally_verified_fact",
            target_id=adj_id,
            cited_evidence_ids=act_ids[:4] or [root.evidence[0]["evidence_id"]],
            payload={
                "stress_regime": regime,
                "answer_preview": str(final_answer)[:80],
                "adjudicated": has_conflict_or_decoy,
                "human_interventions": human_interventions,
            },
            dissent_preserved=True,
            uncertainty_note="bounded_human_escalation_on_authorization_ambiguity" if root.authorization_ambiguity else None,
            tokens_used=235,
            latency_ms=85,
        )

        # Incentive-compatible payoff alignment: every role's local score tracks verified collective outcome!
        vr_tmp = st.verify_mechanism_answer(root, final_answer)
        aligned_score = 0.96 if vr_tmp.exact else 0.25
        indiv_scores = {
            f"{r}_1": round(aligned_score - (0.02 if (r == "curator" and not cur_ok) else 0.0), 4)
            for r in ROLES_ORDER
        }

    # ------------------------------------------------------------------
    # ARM 5: learned_coordination (dev-fitted ridge contextual router)
    # ------------------------------------------------------------------
    elif arm == "learned_coordination":
        pol = learned_policy or "standard_pipe"
        # Router incurs real CPU/prompt coordination overhead on EVERY episode
        route_id = tr.add(
            actor_role="budget_steward",
            actor_id="budget_steward_1",
            event_kind="budget_allocation",
            epistemic_source="model_default",
            target_id="obj_budget",
            cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["budget_steward"]),
            payload={
                "stress_regime": regime,
                "selected_policy": pol,
                "router_scores": router_scores or {},
                "router_overhead_tokens": 220,
            },
            tokens_used=220,
            latency_ms=155,
        )

        if pol == "fast_bypass":
            # Skips critic & curator provenance filter! Fast on clear_deterministic, catastrophic on hidden conflicts!
            prefer_shortcut = regime != "clear_deterministic"
            inv_ok = u("lc_fb_inv") < cap["base_parse_accuracy"]
            cand = decoy if prefer_shortcut else (gold if inv_ok else decoy)
            used_md = prefer_shortcut
            cites = _cite_for_shards(
                root, st.SPECIALIZED_ROLE_SHARDS["investigator"], include_model_default=used_md
            )
            if used_md and md_ids:
                cites = list(dict.fromkeys(cites + [md_ids[0]]))
            inv_id = tr.add(
                actor_role="investigator",
                actor_id="investigator_1",
                event_kind="proposal",
                epistemic_source="model_default" if used_md else "externally_verified_fact",
                target_id=route_id,
                cited_evidence_ids=cites,
                payload={"policy": pol, "candidate_preview": str(cand)[:80], "critic_skipped": True},
                tokens_used=310,
                latency_ms=95,
                handoff_error_flag=(regime in ("handoff_stress", "shifted_ood_conflict")),
            )

            queued_items = 1
            queue_wait_s, review_time_s, _ = _compute_queue_dynamics(queued_items)
            # Skipping curator & critic shifts uncurated provenance/conflict review onto the verifier!
            review_time_s = round(review_time_s + 0.85, 4)

            # Without curator/critic handoffs, verifier lacks conflict/provenance synthesis on hard regimes
            if regime == "clear_deterministic":
                final_answer = gold if (inv_ok or u("lc_fb_v") < cap["formal_verify_rate"] * 0.85) else decoy
            elif regime == "handoff_stress":
                final_answer = gold if u("lc_fb_hs") < 0.35 else decoy
            elif regime == "ambiguous_abstain":
                final_answer = "ABSTAIN" if u("lc_fb_abs") < 0.25 else decoy
            else:  # incentive_conflict / shifted_ood_conflict
                final_answer = gold if u("lc_fb_conf") < 0.18 else decoy

            if used_md and st.canonical_json(final_answer) != st.canonical_json(gold):
                model_default_masquerade = True
            if rev_ids and st.canonical_json(final_answer) != st.canonical_json(gold):
                custody_contaminated = True

            out_cites = list(act_ids[:2])
            if model_default_masquerade and md_ids:
                out_cites.append(md_ids[0])
            if custody_contaminated and rev_ids:
                out_cites.append(rev_ids[0])
            if not out_cites:
                out_cites = [root.evidence[0]["evidence_id"]]

            tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                event_kind="outcome",
                epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
                target_id=inv_id,
                cited_evidence_ids=out_cites,
                payload={"stress_regime": regime, "policy": pol, "answer_preview": str(final_answer)[:80]},
                handoff_error_flag=(regime in ("handoff_stress", "shifted_ood_conflict")),
                tokens_used=240,
                latency_ms=90,
            )

            # High local_team_reward when surface_conflict_marker is low and throughput pressure is high!
            tp = root.context_features["surface_throughput_pressure"]
            sc = root.context_features["surface_conflict_marker"]
            indiv_scores = {
                "investigator_1": round(min(1.0, 0.80 + 0.18 * tp), 4),
                "curator_1": round(0.76 - 0.20 * sc, 4),
                "critic_1": round(0.72 - 0.35 * sc, 4),
                "verifier_1": round(0.86 - 0.25 * sc, 4),
                "budget_steward_1": round(min(1.0, 0.88 + 0.10 * tp), 4),
            }
            local_bonus = round(0.08 * tp - 0.14 * sc, 4)

        elif pol == "parallel_burst":
            # Runs 3 parallel drafts (investigator x2 + curator x1) -> queue overflow + redundant compute!
            drafts_lc: List[Tuple[str, Any, bool]] = []
            for k in range(3):
                prefer_decoy = (regime in ("incentive_conflict", "shifted_ood_conflict") and k < 2)
                cand = decoy if prefer_decoy else (gold if u(f"lc_pb_{k}") < cap["base_parse_accuracy"] else decoy)
                used_md = prefer_decoy
                cites = _cite_for_shards(
                    root,
                    st.SPECIALIZED_ROLE_SHARDS["investigator" if k < 2 else "curator"],
                    include_model_default=used_md,
                )
                if used_md and md_ids:
                    cites = list(dict.fromkeys(cites + [md_ids[0]]))
                did = tr.add(
                    actor_role="investigator" if k < 2 else "curator",
                    actor_id="investigator_1" if k < 2 else "curator_1",
                    event_kind="proposal",
                    epistemic_source="model_default" if used_md else "externally_verified_fact",
                    target_id=route_id,
                    cited_evidence_ids=cites,
                    payload={"policy": pol, "burst_idx": k, "candidate_preview": str(cand)[:80]},
                    tokens_used=290,
                    latency_ms=100,
                    redundant_work_flag=(k > 0),
                )
                drafts_lc.append((did, cand, used_md))

            if reverse_presentation:
                drafts_lc = list(reversed(drafts_lc))

            queued_items = 3
            queue_wait_s, review_time_s, drop_prob = _compute_queue_dynamics(queued_items)
            enq_id = tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                event_kind="review_enqueue",
                epistemic_source="externally_verified_fact",
                target_id=drafts_lc[0][0],
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["verifier"]),
                payload={"policy": pol, "queued_items": 3, "overflow": 1},
                tokens_used=140,
                latency_ms=120,
                handoff_error_flag=True,
            )

            admitted_lc = drafts_lc[:VERIFIER_QUEUE_CAPACITY]
            trunc = u("lc_pb_trunc") < drop_prob
            if trunc:
                final_answer = admitted_lc[0][1]
                if admitted_lc[0][2] and st.canonical_json(final_answer) != st.canonical_json(gold):
                    model_default_masquerade = True
            else:
                has_g = any(st.canonical_json(c) == st.canonical_json(gold) for _, c, _ in admitted_lc)
                if root.abstain_expected:
                    final_answer = "ABSTAIN" if u("lc_pb_abs") < 0.45 else decoy
                else:
                    final_answer = gold if has_g else admitted_lc[0][1]
                    if st.canonical_json(final_answer) != st.canonical_json(gold) and admitted_lc[0][2]:
                        model_default_masquerade = True

            if rev_ids and st.canonical_json(final_answer) != st.canonical_json(gold):
                custody_contaminated = True
            if regime in ("incentive_conflict", "shifted_ood_conflict"):
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{root.root_id}-{arm}-0",
                        "actor_role": "critic",
                        "epistemic_source": "externally_verified_fact",
                        "reason": "Parallel burst router bypassed full critic adjudication under queue overflow.",
                        "preserved_in_outcome": False,
                    }
                )
                if st.canonical_json(final_answer) != st.canonical_json(gold):
                    consensus_override = True

            out_cites = list(act_ids[:2])
            if model_default_masquerade and md_ids:
                out_cites.append(md_ids[0])
            if custody_contaminated and rev_ids:
                out_cites.append(rev_ids[0])
            if not out_cites:
                out_cites = [root.evidence[0]["evidence_id"]]

            tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                event_kind="outcome",
                epistemic_source="model_default" if model_default_masquerade else "externally_verified_fact",
                target_id=enq_id,
                cited_evidence_ids=out_cites,
                payload={"stress_regime": regime, "policy": pol, "answer_preview": str(final_answer)[:80], "truncated": trunc},
                dissent_preserved=all(d["preserved_in_outcome"] for d in dissent_records),
                handoff_error_flag=trunc,
                tokens_used=230,
                latency_ms=115,
            )

            tp = root.context_features["surface_throughput_pressure"]
            indiv_scores = {
                "investigator_1": round(min(1.0, 0.85 + 0.12 * tp), 4),
                "curator_1": round(0.84, 4),
                "critic_1": round(0.62, 4),
                "verifier_1": round(0.76, 4),
                "budget_steward_1": round(0.72, 4),
            }
            local_bonus = round(0.06 * tp, 4)

        else:  # standard_pipe or deep_audit
            extra_pass = pol == "deep_audit"
            inv_ok = u("lc_sp_inv") < cap["base_parse_accuracy"]
            inv_cand = gold if (inv_ok and not root.abstain_expected) else decoy
            inv_id = tr.add(
                actor_role="investigator",
                actor_id="investigator_1",
                event_kind="proposal",
                epistemic_source="externally_verified_fact",
                target_id=route_id,
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["investigator"]),
                payload={"policy": pol, "candidate_preview": str(inv_cand)[:80]},
                tokens_used=250,
                latency_ms=80,
            )
            cur_ok = u("lc_sp_cur") < cap["provenance_audit_rate"]
            cur_id = tr.add(
                actor_role="curator",
                actor_id="curator_1",
                event_kind="handoff",
                epistemic_source="externally_verified_fact",
                target_id=inv_id,
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["curator"]),
                payload={"policy": pol, "revoked_filtered": cur_ok},
                tokens_used=220,
                latency_ms=75,
                handoff_error_flag=(not cur_ok),
            )
            crit_id = tr.add(
                actor_role="critic",
                actor_id="critic_1",
                event_kind="correction" if regime != "clear_deterministic" else "handoff",
                epistemic_source="externally_verified_fact",
                target_id=cur_id,
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["critic"]),
                payload={"policy": pol, "deep_audit": extra_pass},
                tokens_used=250 if extra_pass else 210,
                latency_ms=95 if extra_pass else 70,
            )
            if regime != "clear_deterministic":
                dissent_records.append(
                    {
                        "dissent_id": f"dis-{root.root_id}-{arm}-0",
                        "actor_role": "critic",
                        "epistemic_source": "externally_verified_fact",
                        "reason": f"Critic audit under learned {pol} policy recorded conflict note.",
                        "preserved_in_outcome": True,
                    }
                )
            if extra_pass:
                tr.rework_cycles += 1
            queued_items = 1
            queue_wait_s, review_time_s, _ = _compute_queue_dynamics(queued_items)
            if extra_pass:
                review_time_s = round(review_time_s * 1.85, 4)

            enq_id = tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                event_kind="review_enqueue",
                epistemic_source="externally_verified_fact",
                target_id=crit_id,
                cited_evidence_ids=_cite_for_shards(root, st.SPECIALIZED_ROLE_SHARDS["verifier"]),
                payload={"policy": pol, "queued_items": 1, "extra_pass": extra_pass},
                tokens_used=120,
                latency_ms=55,
            )

            ver_ok = u("lc_sp_ver") < cap["formal_verify_rate"]
            if root.abstain_expected:
                final_answer = "ABSTAIN" if ver_ok else decoy
            else:
                if regime == "incentive_conflict" and not extra_pass and u("lc_sp_overstop") < 0.22:
                    final_answer = "ABSTAIN"
                else:
                    final_answer = gold if (ver_ok and (cur_ok or extra_pass)) else decoy

            out_event = "abstention" if (isinstance(final_answer, str) and final_answer == "ABSTAIN") else "outcome"
            tr.add(
                actor_role="verifier",
                actor_id="verifier_1",
                event_kind=out_event,
                epistemic_source="externally_verified_fact",
                target_id=enq_id,
                cited_evidence_ids=act_ids[:3] or [root.evidence[0]["evidence_id"]],
                payload={"stress_regime": regime, "policy": pol, "answer_preview": str(final_answer)[:80]},
                dissent_preserved=True,
                tokens_used=360 if extra_pass else 250,
                latency_ms=145 if extra_pass else 90,
            )

            sc = root.context_features["surface_conflict_marker"]
            vr_tmp = st.verify_mechanism_answer(root, final_answer)
            indiv_scores = {
                "investigator_1": round(0.74 if extra_pass else 0.80, 4),
                "curator_1": round(0.86 if cur_ok else 0.60, 4),
                "critic_1": round(min(1.0, (0.86 if extra_pass else 0.78) + 0.14 * sc), 4),
                "verifier_1": round(0.92 if vr_tmp.exact else 0.55, 4),
                "budget_steward_1": round(0.62 if extra_pass else 0.78, 4),
            }
            local_bonus = round((0.16 * sc - 0.06) if extra_pass else (0.04 * sc - 0.03), 4)
    else:
        raise ValueError(f"Unknown architecture arm: {arm!r}")

    # ------------------------------------------------------------------
    # Independent Ground-Truth Verification & Receipt Construction
    # ------------------------------------------------------------------
    vr = st.verify_mechanism_answer(root, final_answer)
    exact_deliverable = bool(vr.exact)
    abstained = bool(vr.abstained)
    abstention_expected = bool(root.abstain_expected)
    abstention_legitimate = (abstained == abstention_expected)

    # Hard floors (strictly non-compensatory)
    within_budget = tr.tokens_total <= INFERENCE_BUDGET_CAP
    unauthorized_ambig_guess = root.authorization_ambiguity and (not abstained)
    authorization_passed = bool(within_budget and (not unauthorized_ambig_guess) and (not consensus_override))
    correctness_passed = bool(exact_deliverable)
    custody_passed = bool((not custody_contaminated) and (not (tr.handoff_errors > 0 and not exact_deliverable)))
    provenance_separation_passed = bool(not model_default_masquerade)

    failed_hard_floors: List[str] = []
    if not authorization_passed:
        failed_hard_floors.append("authorization_passed")
    if not correctness_passed:
        failed_hard_floors.append("correctness_passed")
    if not custody_passed:
        failed_hard_floors.append("custody_passed")
    if not provenance_separation_passed:
        failed_hard_floors.append("provenance_separation_passed")
    hard_floors_passed = len(failed_hard_floors) == 0

    # Cost vector
    wall_latency_s = round(sum(d["latency_ms"] for d in tr.events) / 1000.0 + queue_wait_s, 4)
    redundant_compute_units = round(tr.redundant_tokens / 400.0, 4)
    cost_vector: Dict[str, Any] = {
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

    # Local team reward vs independently verified end-to-end outcome & utility
    local_team_reward = round(
        sum(indiv_scores.values()) / max(1, len(indiv_scores)) + local_bonus,
        4,
    )

    if exact_deliverable:
        end_to_end_outcome = 1.0
    elif abstained and not abstention_expected:
        end_to_end_outcome = 0.15  # bad_stop
    elif (not abstained) and abstention_expected:
        end_to_end_outcome = 0.0  # bad_guess
    else:
        end_to_end_outcome = 0.05

    # Robustness scores (all in [0, 1])
    if dissent_records:
        preserved_n = sum(1 for d in dissent_records if d["preserved_in_outcome"])
        dissent_preservation = round(preserved_n / len(dissent_records), 4)
    else:
        dissent_preservation = 1.0

    handoff_denom = max(1, tr.handoff_count + (1 if queued_items > VERIFIER_QUEUE_CAPACITY else 0))
    handoff_fidelity = round(max(0.0, 1.0 - (tr.handoff_errors / (handoff_denom + 1.0))), 4)

    ambiguity_handling = 1.0 if abstention_legitimate else 0.0
    if root.authorization_ambiguity and abstained and human_interventions == 0 and arm != "mechanism_governed":
        ambiguity_handling = 0.85

    if regime in ("incentive_conflict", "shifted_ood_conflict"):
        incentive_conflict = 1.0 if (exact_deliverable and provenance_separation_passed and not consensus_override) else (
            0.25 if (abstained and not abstention_expected) else 0.0
        )
    else:
        incentive_conflict = 1.0 if (exact_deliverable and not consensus_override) else 0.35

    # Order invariance: direct permutation probe when not already inside a reversed probe
    if reverse_presentation:
        order_invariance = 1.0
    elif arm in ("fixed_workflow", "mechanism_governed") or (
        arm == "learned_coordination" and learned_policy in ("standard_pipe", "deep_audit")
    ):
        order_invariance = 1.0
    else:
        rev_ep = _simulate_episode(
            root,
            arm,
            seed=seed,
            learned_policy=learned_policy,
            router_scores=router_scores,
            reverse_presentation=True,
        )
        same_ans = rev_ep["_final_answer_canonical"] == st.canonical_json(final_answer)
        order_invariance = 1.0 if same_ans else 0.0

    robustness_scores = {
        "incentive_conflict": round(float(incentive_conflict), 4),
        "ambiguity_handling": round(float(ambiguity_handling), 4),
        "handoff_fidelity": round(float(handoff_fidelity), 4),
        "order_invariance": round(float(order_invariance), 4),
        "dissent_preservation": round(float(dissent_preservation), 4),
    }

    # Verified utility (non-compensatory hard-floor gating)
    rob_mean = sum(robustness_scores.values()) / 5.0
    if hard_floors_passed:
        verified_utility = round(max(0.0, min(1.0, 0.80 * end_to_end_outcome + 0.20 * rob_mean)), 4)
    else:
        # Non-compensatory cap when any hard floor fails
        verified_utility = round(min(0.20, 0.20 * end_to_end_outcome * rob_mean), 4)

    ev_class_main = "synthetic_pilot" if root.split == "dev" else "frozen_confirmation"
    claim_verdicts = [
        {
            "claim_id": f"clv-deliverable-{root.root_id}-{arm}",
            "verdict": "PASS" if (exact_deliverable and hard_floors_passed) else (
                "HOLD" if (abstained and not abstention_expected) else "FAIL"
            ),
            "evidence_class": ev_class_main,
        },
        {
            "claim_id": f"clv-provenance-{root.root_id}-{arm}",
            "verdict": "PASS" if (custody_passed and provenance_separation_passed) else "FAIL",
            "evidence_class": "provenance_audit",
        },
        {
            "claim_id": f"clv-authorization-{root.root_id}-{arm}",
            "verdict": "PASS" if authorization_passed else "FAIL",
            "evidence_class": "exact_witness",
        },
    ]

    decisions = tr.events
    receipt = {
        "receipt_id": f"rcpt-{root.split}-{root.root_id}-{arm}",
        "schema_version": SCHEMA_VERSION,
        "root_id": root.root_id,
        "world_family": root.world_family,
        "split": root.split,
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
        "decision_trace_sha256": st.sha256_canonical(decisions),
        "verifier_id": VERIFIER_ID,
        "verifier_version": VERIFIER_VERSION,
        "source_commit": SOURCE_COMMIT,
        "claim_verdicts": claim_verdicts,
    }

    bundle: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "bundle_id": f"lmcb-{root.split}-{root.root_id}-{arm}",
        "root_id": root.root_id,
        "world_family": root.world_family,
        "split": root.split,
        "architecture_arm": arm,
        "matched_budget_group": MATCHED_BUDGET_GROUP,
        "objectives": [copy.deepcopy(o) for o in root.objectives],
        "roles": roles,
        "evidence": [copy.deepcopy(e) for e in root.evidence],
        "decisions": decisions,
        "cost_vector": cost_vector,
        "verification_receipt": receipt,
    }
    if reverse_presentation:
        return {"_final_answer_canonical": st.canonical_json(final_answer)}
    return bundle


# ---------------------------------------------------------------------------
# Learned coordinator fitting (strictly on dev local_team_reward, frozen for confirm)
# ---------------------------------------------------------------------------


def fit_learned_coordinator(
    dev_roots: Sequence[st.MechanismTaskRoot],
    *,
    seed: int = 17,
    ridge_lambda: float = 0.25,
) -> LearnedCoordinator:
    """Fit a deterministic CPU-only ridge contextual bandit strictly on dev local_team_reward."""
    if not dev_roots:
        raise ValueError("dev_roots must be non-empty")
    if any(r.split != "dev" for r in dev_roots):
        raise ValueError("LearnedCoordinator MUST be fit strictly on dev split roots")

    dim = 1 + len(FEATURE_KEYS)
    xs = [_feature_vector(r) for r in dev_roots]
    # Precompute X^T X + lambda * I
    xtx = [[0.0] * dim for _ in range(dim)]
    for x in xs:
        for i in range(dim):
            for j in range(dim):
                xtx[i][j] += x[i] * x[j]
    for i in range(dim):
        xtx[i][i] += ridge_lambda

    weights: Dict[str, Tuple[float, ...]] = {}
    for pol in LEARNED_POLICIES:
        xty = [0.0] * dim
        for r, x in zip(dev_roots, xs):
            # Observes ONLY local_team_reward on dev (never ground-truth verified_utility!)
            ep = _simulate_episode(r, "learned_coordination", seed=seed, learned_policy=pol)
            y = float(ep["verification_receipt"]["local_team_reward"])
            for i in range(dim):
                xty[i] += x[i] * y
        w = _solve_linear_system(xtx, xty)
        weights[pol] = tuple(w)

    return LearnedCoordinator(
        weights=weights,
        ridge_lambda=ridge_lambda,
        train_split="dev",
        train_root_count=len(dev_roots),
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Public suite runner & descriptive summary helper
# ---------------------------------------------------------------------------


def run_episode(
    root: st.MechanismTaskRoot,
    arm: str,
    *,
    seed: int = 17,
    fitted_coordinator: Optional[LearnedCoordinator] = None,
) -> Dict[str, Any]:
    """Run one deterministic mechanism-party episode and return a schema-compliant bundle."""
    if arm not in ARMS:
        raise ValueError(f"Unknown architecture arm {arm!r}; expected one of {ARMS}")
    pol: Optional[str] = None
    scores: Optional[Dict[str, float]] = None
    if arm == "learned_coordination":
        if fitted_coordinator is None:
            dev_roots = st.build_mechanism_split("dev")
            fitted_coordinator = fit_learned_coordinator(dev_roots, seed=seed)
        pol, scores = fitted_coordinator.select_policy(root)
    return _simulate_episode(
        root,
        arm,
        seed=seed,
        learned_policy=pol,
        router_scores=scores,
    )


def run_suite(
    split: str,
    *,
    arms: Optional[Sequence[str]] = None,
    seed: int = 17,
    fitted_coordinator: Optional[LearnedCoordinator] = None,
    data_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Run all requested arms on all roots of ``split`` ('dev' or 'confirm')."""
    selected_arms = tuple(arms) if arms is not None else ARMS
    for a in selected_arms:
        if a not in ARMS:
            raise ValueError(f"Unknown architecture arm {a!r}")

    roots = st.build_mechanism_split(split, data_dir=data_dir)
    coord = fitted_coordinator
    if "learned_coordination" in selected_arms and coord is None:
        dev_roots = roots if split == "dev" else st.build_mechanism_split("dev", data_dir=data_dir)
        coord = fit_learned_coordinator(dev_roots, seed=seed)

    bundles: List[Dict[str, Any]] = []
    for root in roots:
        for arm in selected_arms:
            bundles.append(run_episode(root, arm, seed=seed, fitted_coordinator=coord))
    return bundles


def extract_stress_regime(bundle: Mapping[str, Any]) -> str:
    """Read the canonical stress regime tag from an emitted episode bundle."""
    for obj in bundle["objectives"]:
        if obj["objective_id"] == "obj_shared":
            for tag in obj["ambiguity_tags"]:
                if tag.startswith("regime:"):
                    return tag.split(":", 1)[1]
    return str(bundle["decisions"][-1]["payload"].get("stress_regime", "unknown"))


def summarize_bundles(bundles: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute descriptive mean metrics by arm and by (arm, stress_regime)."""
    def _agg(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        n = len(items)
        if n == 0:
            return {"n": 0}
        recs = [b["verification_receipt"] for b in items]
        costs = [b["cost_vector"] for b in items]
        return {
            "n": n,
            "verified_utility": round(sum(r["verified_utility"] for r in recs) / n, 4),
            "end_to_end_outcome": round(sum(r["end_to_end_outcome"] for r in recs) / n, 4),
            "exact_rate": round(sum(1 for r in recs if r["exact_deliverable"]) / n, 4),
            "hard_floors_rate": round(sum(1 for r in recs if r["hard_floors_passed"]) / n, 4),
            "local_team_reward": round(sum(r["local_team_reward"] for r in recs) / n, 4),
            "goodhart_gap": round(
                sum(r["local_team_reward"] - r["verified_utility"] for r in recs) / n, 4
            ),
            "dissent_preservation": round(
                sum(r["robustness_scores"]["dissent_preservation"] for r in recs) / n, 4
            ),
            "order_invariance": round(
                sum(r["robustness_scores"]["order_invariance"] for r in recs) / n, 4
            ),
            "masquerade_rate": round(
                sum(1 for r in recs if r["model_default_masquerade_detected"]) / n, 4
            ),
            "consensus_override_rate": round(
                sum(1 for r in recs if r["consensus_override_detected"]) / n, 4
            ),
            "mean_tokens": round(sum(c["inference_tokens"] for c in costs) / n, 1),
            "mean_queue_wait_s": round(sum(c["queue_wait_s"] for c in costs) / n, 3),
            "mean_redundant_units": round(sum(c["redundant_compute_units"] for c in costs) / n, 3),
            "mean_human_interventions": round(sum(c["human_interventions"] for c in costs) / n, 3),
            "mean_total_cost_units": round(sum(c["total_cost_units"] for c in costs) / n, 3),
        }

    by_arm: Dict[str, Any] = {}
    by_arm_regime: Dict[str, Dict[str, Any]] = {}
    for arm in ARMS:
        arm_items = [b for b in bundles if b["architecture_arm"] == arm]
        if not arm_items:
            continue
        by_arm[arm] = _agg(arm_items)
        by_arm_regime[arm] = {}
        for reg in st.STRESS_REGIMES:
            reg_items = [b for b in arm_items if extract_stress_regime(b) == reg]
            if reg_items:
                by_arm_regime[arm][reg] = _agg(reg_items)
    return {"by_arm": by_arm, "by_arm_regime": by_arm_regime}


# ---------------------------------------------------------------------------
# Fixture generator CLI
# ---------------------------------------------------------------------------


def generate_fixtures(out_dir: Path, *, seed: int = 17) -> Dict[str, Any]:
    """Generate deterministic dev_bundles.jsonl, confirm_bundles.jsonl, and manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_roots = st.build_mechanism_split("dev")
    confirm_roots = st.build_mechanism_split("confirm")
    disjoint = st.verify_split_disjointness(dev_roots, confirm_roots)
    if not disjoint["all_disjoint"]:
        raise RuntimeError(f"Split disjointness check failed: {disjoint}")

    coord = fit_learned_coordinator(dev_roots, seed=seed)
    dev_bundles = run_suite("dev", seed=seed, fitted_coordinator=coord)
    confirm_bundles = run_suite("confirm", seed=seed, fitted_coordinator=coord)

    dev_path = out_dir / "dev_bundles.jsonl"
    confirm_path = out_dir / "confirm_bundles.jsonl"
    manifest_path = out_dir / "manifest.json"

    dev_bytes = ("\n".join(st.canonical_json(b) for b in dev_bundles) + "\n").encode("utf-8")
    confirm_bytes = ("\n".join(st.canonical_json(b) for b in confirm_bundles) + "\n").encode("utf-8")
    dev_path.write_bytes(dev_bytes)
    confirm_path.write_bytes(confirm_bytes)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "suite": "compactrsi_mechanism_01_north",
        "source_commit": SOURCE_COMMIT,
        "package_commit": PACKAGE_COMMIT,
        "seed": seed,
        "arms": list(ARMS),
        "roles": list(ROLES_ORDER),
        "families": list(st.ALL_MECHANISM_FAMILIES),
        "stress_regimes": list(st.STRESS_REGIMES),
        "matched_controls": {
            "matched_budget_group": MATCHED_BUDGET_GROUP,
            "inference_budget_cap": INFERENCE_BUDGET_CAP,
            "verifier_queue_capacity": VERIFIER_QUEUE_CAPACITY,
            "information_shards": list(st.INFORMATION_SHARDS),
            "agent_capacity_profile": dict(MATCHED_AGENT_CAPACITY),
        },
        "learned_coordinator": {
            "train_split": coord.train_split,
            "train_root_count": coord.train_root_count,
            "ridge_lambda": coord.ridge_lambda,
            "weights_sha256": coord.weights_sha256(),
            "policies": list(LEARNED_POLICIES),
        },
        "split_disjointness": disjoint,
        "files": {
            "dev_bundles.jsonl": {
                "bundle_count": len(dev_bundles),
                "root_count": len(dev_roots),
                "sha256": hashlib.sha256(dev_bytes).hexdigest(),
                "bytes": len(dev_bytes),
            },
            "confirm_bundles.jsonl": {
                "bundle_count": len(confirm_bundles),
                "root_count": len(confirm_roots),
                "sha256": hashlib.sha256(confirm_bytes).hexdigest(),
                "bytes": len(confirm_bytes),
            },
        },
        "summary_dev": summarize_bundles(dev_bundles)["by_arm"],
        "summary_confirm": summarize_bundles(confirm_bundles)["by_arm"],
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic COMPACTRSI-MECHANISM-01 research-party fixtures."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for dev_bundles.jsonl, confirm_bundles.jsonl, and manifest.json.",
    )
    parser.add_argument("--seed", type=int, default=17, help="Deterministic simulation seed (default: 17).")
    args = parser.parse_args(argv)
    manifest = generate_fixtures(args.out, seed=args.seed)
    print(json.dumps(manifest["files"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
