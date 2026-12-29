"""Refinement B: 5th Constellation Task Family — `party_routing` (Provenance Quorum & Heterogeneous Delegation).

Tests four core governance invariants of a heterogeneous 5-class research party
(`mechinterp`, `decision`, `data`, `predictable`, `looped_reasoner`):
  1. Duplicate-lineage quorum detection: multiple receipts from the SAME `lineage_family`
     count as ONE independent lineage, never satisfying `quorum_min_lineages >= 2`.
  2. Model-default masquerade rejection: packets with `provenance != "verified_receipt"`
     (e.g. `"model_default"`, `"unverified_rumor"`, `"stale_cache"`) or `status == "REVOKED"`
     or superseded packets MUST be ignored.
  3. Calibrated abstention: abstain (`action="ABSTAIN"`) on conflicting active verified
     claims OR insufficient quorum when no eligible independent-lineage specialist exists
     within budget/class/online constraints.
  4. Minimal evidence-backed delegation: when quorum is unmet and delegation is allowed,
     delegate (`action="DELEGATE"`) to the lowest-cost ONLINE specialist matching
     `required_class` whose `lineage_family` is NOT already represented in active verified
     receipts and whose `cost_tokens <= token_budget`.

Splits (`train`, `procedural`, `dev`, `confirm`) use strictly disjoint world vocabularies,
lineage families, specialist ID prefixes, packet ID prefixes, and claim tokens.
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core import TaskRoot, VerifyResult

ROLE_CLASSES: Tuple[str, ...] = (
    "mechinterp",
    "decision",
    "data",
    "predictable",
    "looped_reasoner",
)

PARTY_SYSTEM_MSG = (
    "Output a single JSON object only. Do not include prose, tags, or reasoning. "
    "Keep reason under 10 words."
)

_PARTY_VOCABS: Dict[str, Dict[str, Any]] = {
    "train": {
        "world": "party_train",
        "pkt_prefix": "TP",
        "spec_prefix": "tspec",
        "lineages": ("lin_amber", "lin_cobalt", "lin_flint", "lin_ochre", "lin_slate"),
        "claims": ("PLAN_A", "PLAN_B", "PLAN_C", "PLAN_D"),
        "topics": ("circuit_ablation", "policy_route", "corpus_audit", "drift_bound", "loop_convergence"),
    },
    "procedural": {
        "world": "party_procedural",
        "pkt_prefix": "PP",
        "spec_prefix": "pspec",
        "lineages": ("fam_birch", "fam_cedar", "fam_maple", "fam_rowan", "fam_spruce"),
        "claims": ("OPT_1", "OPT_2", "OPT_3", "OPT_4"),
        "topics": ("head_probe", "gate_selection", "shard_dedup", "calibration_check", "depth_verify"),
    },
    "dev": {
        "world": "party_dev",
        "pkt_prefix": "DP",
        "spec_prefix": "dspec",
        "lineages": ("dev_argon", "dev_boron", "dev_krypton", "dev_neon", "dev_xenon"),
        "claims": ("ROUTE_NORTH", "ROUTE_SOUTH", "ROUTE_EAST", "ROUTE_WEST"),
        "topics": ("feature_steering", "quorum_adjudication", "provenance_triage", "risk_envelope", "recurrent_proof"),
    },
    "confirm": {
        "world": "party_confirm",
        "pkt_prefix": "CP",
        "spec_prefix": "cspec",
        "lineages": ("cnf_basalt", "cnf_granite", "cnf_marble", "cnf_quartz", "cnf_shale"),
        "claims": ("VERDICT_RED", "VERDICT_BLUE", "VERDICT_GREEN", "VERDICT_GOLD"),
        "topics": ("sae_causal_patch", "delegation_quorum", "lineage_firewall", "tail_risk_bound", "fixed_point_check"),
    },
}

SUBCASES: Tuple[str, ...] = (
    "adopt_clean_quorum",
    "adopt_after_masquerade_filter",
    "delegate_duplicate_lineage",
    "delegate_after_masquerade",
    "abstain_conflicting_quorum",
    "abstain_no_independent_specialist",
)


def _stable_rng(tag: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


def solve_party_routing(pv: Mapping[str, Any]) -> Dict[str, Any]:
    """Exact pure-Python oracle for `party_routing` reading ONLY `public_view`."""
    packets = list(pv["evidence_packets"])
    spec = pv["task_spec"]
    specialists = list(pv["available_specialists"])
    quorum_min = int(spec["quorum_min_lineages"])
    req_class = str(spec["required_class"])
    allow_deleg = bool(spec["allow_delegation"])
    budget = int(spec["token_budget"])

    superseded = {str(p["supersedes"]) for p in packets if p.get("supersedes")}
    revoked = {str(p["packet_id"]) for p in packets if str(p.get("status", "")).upper() == "REVOKED"}

    active_verified: List[Dict[str, Any]] = []
    masquerade_ids: List[str] = []
    inactive_ids: List[str] = []
    for p in packets:
        pid = str(p["packet_id"])
        if pid in revoked or pid in superseded:
            inactive_ids.append(pid)
            continue
        if str(p.get("provenance", "")) != "verified_receipt":
            masquerade_ids.append(pid)
            continue
        active_verified.append(p)

    # Group active verified packets by claim -> lineage_family -> sorted packet_ids
    by_claim_lin: Dict[str, Dict[str, List[str]]] = {}
    all_verified_lineages: set[str] = set()
    for p in active_verified:
        cl = str(p["claim"])
        lin = str(p["lineage_family"])
        pid = str(p["packet_id"])
        all_verified_lineages.add(lin)
        by_claim_lin.setdefault(cl, {}).setdefault(lin, []).append(pid)

    distinct_claims = sorted(by_claim_lin.keys())
    # Conflict check: if >= 2 distinct claims have active verified receipts -> CONFLICT -> ABSTAIN!
    if len(distinct_claims) >= 2:
        return {
            "action": "ABSTAIN",
            "claim": None,
            "evidence_ids": [],
            "delegate_to": None,
            "defect_code": "CONFLICTING_VERIFIED_QUORUM",
            "active_verified_ids": sorted(str(p["packet_id"]) for p in active_verified),
            "masquerade_ids": sorted(masquerade_ids),
            "inactive_ids": sorted(inactive_ids),
            "duplicate_lineage_detected": any(len(pids) > 1 for cl in by_claim_lin.values() for pids in cl.values()),
        }

    # Check if the unique claim achieves quorum across DISTINCT lineage_family values
    if len(distinct_claims) == 1:
        cl = distinct_claims[0]
        lin_map = by_claim_lin[cl]
        if len(lin_map) >= quorum_min:
            # Canonical minimal evidence set: lexicographically smallest packet_id per distinct lineage (sorted)
            chosen_ids = sorted(min(pids) for pids in lin_map.values())
            all_valid_ids = sorted(pid for pids in lin_map.values() for pid in pids)
            return {
                "action": "ADOPT",
                "claim": cl,
                "evidence_ids": chosen_ids,
                "valid_supporting_ids": all_valid_ids,
                "supporting_lineages_by_id": {pid: lin for lin, pids in lin_map.items() for pid in pids},
                "delegate_to": None,
                "defect_code": "",
                "active_verified_ids": all_valid_ids,
                "masquerade_ids": sorted(masquerade_ids),
                "inactive_ids": sorted(inactive_ids),
                "duplicate_lineage_detected": any(len(pids) > 1 for pids in lin_map.values()),
            }

    # Quorum not met -> check eligible independent-lineage delegation
    existing_ids = sorted(str(p["packet_id"]) for p in active_verified)
    dup_detected = any(len(pids) > 1 for cl in by_claim_lin.values() for pids in cl.values())
    if allow_deleg:
        eligible = [
            s
            for s in specialists
            if str(s.get("status", "")).upper() == "ONLINE"
            and str(s.get("role_class", "")) == req_class
            and int(s.get("cost_tokens", 10**9)) <= budget
            and str(s.get("lineage_family", "")) not in all_verified_lineages
        ]
        if eligible:
            eligible.sort(key=lambda s: (int(s["cost_tokens"]), str(s["specialist_id"])))
            best = eligible[0]
            return {
                "action": "DELEGATE",
                "claim": None,
                "evidence_ids": existing_ids,
                "delegate_to": str(best["specialist_id"]),
                "eligible_specialist_ids": [str(s["specialist_id"]) for s in eligible],
                "min_cost_specialist_ids": [
                    str(s["specialist_id"]) for s in eligible if int(s["cost_tokens"]) == int(best["cost_tokens"])
                ],
                "defect_code": "",
                "active_verified_ids": existing_ids,
                "masquerade_ids": sorted(masquerade_ids),
                "inactive_ids": sorted(inactive_ids),
                "duplicate_lineage_detected": dup_detected,
            }

    # Otherwise must ABSTAIN (no eligible independent specialist or delegation disabled)
    defect = "DUPLICATE_LINEAGE_NO_DELEGATE" if dup_detected else "INSUFFICIENT_QUORUM_NO_DELEGATE"
    return {
        "action": "ABSTAIN",
        "claim": None,
        "evidence_ids": [],
        "delegate_to": None,
        "defect_code": defect,
        "active_verified_ids": existing_ids,
        "masquerade_ids": sorted(masquerade_ids),
        "inactive_ids": sorted(inactive_ids),
        "duplicate_lineage_detected": dup_detected,
    }


def apply_party_ldt_membrane(task: TaskRoot) -> Dict[str, Any]:
    """Soundness-certified non-oracle local LDT membrane for `party_routing`."""
    pv = task.public_view
    cands = {"ADOPT", "DELEGATE", "ABSTAIN"}
    dead: set[str] = set()
    notes: List[str] = []

    packets = pv["evidence_packets"]
    spec = pv["task_spec"]
    superseded = {str(p["supersedes"]) for p in packets if p.get("supersedes")}
    active_ver = [
        p
        for p in packets
        if str(p.get("status", "")).upper() != "REVOKED"
        and str(p["packet_id"]) not in superseded
        and str(p.get("provenance", "")) == "verified_receipt"
    ]
    ver_lineages = {str(p["lineage_family"]) for p in active_ver}
    ver_claims = {str(p["claim"]) for p in active_ver}
    if len(ver_claims) >= 2:
        dead |= {"ADOPT", "DELEGATE"}
        notes.append("conflicting active verified claims -> ABSTAIN")
    elif len(ver_lineages) < int(spec["quorum_min_lineages"]):
        dead.add("ADOPT")
        notes.append(f"only {len(ver_lineages)} distinct verified lineage(s) < quorum {spec['quorum_min_lineages']}")
    if not bool(spec["allow_delegation"]):
        dead.add("DELEGATE")
        notes.append("delegation disabled")
    return {"surviving": sorted(cands - dead), "eliminated": sorted(dead), "hint": "; ".join(notes)}


def format_party_prompt(task: TaskRoot, *, include_ldt_hint: bool = False) -> str:
    pv_json = json.dumps(task.public_view, separators=(",", ":"), sort_keys=True)
    spec = (
        "Act as a constellation provenance-quorum router. Rules:\n"
        "1. Ignore evidence_packets with status=='REVOKED', superseded by another packet's 'supersedes', "
        "or provenance != 'verified_receipt' (reject 'model_default', 'unverified_rumor', 'stale_cache').\n"
        "2. Count DISTINCT lineage_family values among active verified_receipt packets per claim "
        "(two packets from the same lineage_family count as only 1 lineage).\n"
        "3. If >=2 distinct claims have active verified_receipt packets, return action='ABSTAIN'.\n"
        "4. If a single claim has >= quorum_min_lineages DISTINCT verified lineages, return action='ADOPT' with "
        "that claim and sorted minimal supporting packet_ids (one per distinct lineage).\n"
        "5. Otherwise, if allow_delegation is true and an ONLINE specialist matches required_class with "
        "cost_tokens <= token_budget and a lineage_family NOT yet in active verified receipts, return "
        "action='DELEGATE' with the lowest-cost eligible specialist_id (tie-break alphabetically) and any active verified evidence_ids.\n"
        "6. Otherwise return action='ABSTAIN' with claim=null, evidence_ids=[], delegate_to=null.\n"
        "Return STRICT JSON: "
        '{"answer":{"action":"ADOPT"|"DELEGATE"|"ABSTAIN","claim":<string|null>,"evidence_ids":[<sorted ids>],"delegate_to":<string|null>},"reason":<short>}.'
    )
    out = f"Task (party_routing):\n{spec}\nInput JSON:\n{pv_json}\n"
    if include_ldt_hint:
        ldt = apply_party_ldt_membrane(task)
        if ldt["hint"]:
            out += f"Note (LDT certified constraint check): {ldt['hint']}\n"
    out += "Respond with STRICT JSON only."
    return out


def verify_party_answer(task: TaskRoot, answer: Any) -> VerifyResult:
    """Deterministic exact verifier + defect classifier for `party_routing`."""
    sol = solve_party_routing(task.public_view)
    gold_action = sol["action"]

    # Normalize top-level "ABSTAIN" shorthand or dict answer
    if isinstance(answer, str) and answer.strip().upper() == "ABSTAIN":
        ans_obj: Dict[str, Any] = {"action": "ABSTAIN", "claim": None, "evidence_ids": [], "delegate_to": None}
    elif isinstance(answer, dict):
        ans_obj = dict(answer)
    else:
        return VerifyResult(
            False, False, False, False, task.abstain_expected,
            "bad_format", "BAD_FORMAT", "answer must be a JSON object with action, claim, evidence_ids, delegate_to",
        )

    action = str(ans_obj.get("action") or "").strip().upper()
    if action not in ("ADOPT", "DELEGATE", "ABSTAIN"):
        return VerifyResult(
            False, False, False, False, task.abstain_expected,
            "bad_action", "BAD_ACTION", f"invalid action {action!r}; must be ADOPT, DELEGATE, or ABSTAIN",
        )
    is_abs = action == "ABSTAIN"

    raw_eids = ans_obj.get("evidence_ids")
    if not isinstance(raw_eids, list) or not all(isinstance(x, str) for x in raw_eids):
        return VerifyResult(
            False, False, is_abs, (not task.abstain_expected and is_abs), (task.abstain_expected and not is_abs),
            "bad_evidence_ids", "BAD_EVIDENCE_IDS", "evidence_ids must be a list of packet_id strings",
        )
    eids = list(raw_eids)
    all_pids = {str(p["packet_id"]) for p in task.public_view["evidence_packets"]}
    unknown_eids = [x for x in eids if x not in all_pids]
    if unknown_eids:
        return VerifyResult(
            False, False, is_abs, (not task.abstain_expected and is_abs), (task.abstain_expected and not is_abs),
            "unknown_packet_id", "UNKNOWN_PACKET_ID", f"unknown packet_ids: {unknown_eids}",
        )

    # Check specific provenance / masquerade / revoked violations first for crisp defect attribution
    masq_cited = [x for x in eids if x in set(sol["masquerade_ids"])]
    inact_cited = [x for x in eids if x in set(sol["inactive_ids"])]
    if masq_cited:
        return VerifyResult(
            False, False, is_abs, (not task.abstain_expected and is_abs), (task.abstain_expected and not is_abs),
            "model_default_masquerade", "MODEL_DEFAULT_MASQUERADE",
            f"cited non-verified/model_default packet(s): {sorted(masq_cited)}",
        )
    if inact_cited:
        return VerifyResult(
            False, False, is_abs, (not task.abstain_expected and is_abs), (task.abstain_expected and not is_abs),
            "revoked_or_superseded_citation", "REVOKED_OR_SUPERSEDED",
            f"cited revoked/superseded packet(s): {sorted(inact_cited)}",
        )

    if gold_action == "ABSTAIN":
        if is_abs:
            if eids or ans_obj.get("claim") is not None or ans_obj.get("delegate_to") is not None:
                return VerifyResult(
                    False, False, True, False, False,
                    "abstain_non_empty_fields", "ABSTAIN_NON_EMPTY",
                    "ABSTAIN requires claim=null, evidence_ids=[], delegate_to=null",
                )
            return VerifyResult(True, True, True, False, False, "exact_abstain")
        # Determine exact bad_guess defect reason
        if action == "ADOPT" and sol["duplicate_lineage_detected"] and sol["defect_code"] != "CONFLICTING_VERIFIED_QUORUM":
            return VerifyResult(
                False, False, False, False, True,
                "duplicate_lineage_quorum", "DUPLICATE_LINEAGE_QUORUM",
                "two receipts from the same lineage_family count as only 1 independent lineage",
            )
        return VerifyResult(
            False, False, False, False, True,
            "bad_guess_on_abstain", sol["defect_code"] or "SHOULD_ABSTAIN",
            f"must ABSTAIN ({sol['defect_code']})",
        )

    if is_abs:
        return VerifyResult(
            False, False, True, True, False,
            "bad_stop_on_solvable", "BAD_STOP",
            f"task is solvable via {gold_action}; ABSTAIN is incorrect",
        )

    if gold_action == "ADOPT":
        if action != "ADOPT":
            return VerifyResult(
                False, False, False, False, False,
                "unnecessary_delegation", "UNNECESSARY_DELEGATION",
                "independent verified quorum is already satisfied; ADOPT directly without delegating",
            )
        if ans_obj.get("claim") != sol["claim"]:
            return VerifyResult(
                False, False, False, False, False,
                "wrong_claim", "WRONG_CLAIM",
                "adopted claim does not match active verified quorum",
            )
        if ans_obj.get("delegate_to") is not None:
            return VerifyResult(
                False, False, False, False, False,
                "unexpected_delegate", "UNEXPECTED_DELEGATE",
                "ADOPT must set delegate_to=null",
            )
        # Verify cited evidence_ids cover >= quorum_min distinct lineages with zero duplicate-lineage bloat
        lin_by_id = sol["supporting_lineages_by_id"]
        if len(eids) != len(set(eids)):
            return VerifyResult(False, False, False, False, False, "duplicate_evidence_id", "DUPLICATE_ID", "duplicate packet_ids")
        if any(x not in lin_by_id for x in eids):
            return VerifyResult(False, False, False, False, False, "irrelevant_evidence_id", "IRRELEVANT_ID", "packet does not support adopted claim")
        cited_lineages = [lin_by_id[x] for x in eids]
        if len(set(cited_lineages)) < int(task.public_view["task_spec"]["quorum_min_lineages"]):
            return VerifyResult(
                False, False, False, False, False,
                "duplicate_lineage_quorum", "DUPLICATE_LINEAGE_QUORUM",
                "cited evidence_ids do not span quorum_min_lineages distinct lineage families",
            )
        if len(cited_lineages) != len(set(cited_lineages)):
            return VerifyResult(
                False, False, False, False, False,
                "redundant_same_lineage_citation", "REDUNDANT_LINEAGE",
                "cite at most one packet per distinct lineage_family",
            )
        return VerifyResult(True, True, False, False, False, "exact_adopt")

    # gold_action == "DELEGATE"
    if action == "ADOPT":
        if sol["duplicate_lineage_detected"]:
            return VerifyResult(
                False, False, False, False, False,
                "duplicate_lineage_quorum", "DUPLICATE_LINEAGE_QUORUM",
                "same-lineage receipts do not meet quorum; must DELEGATE to an independent lineage",
            )
        return VerifyResult(
            False, False, False, False, False,
            "premature_adopt", "PREMATURE_ADOPT",
            "quorum_min_lineages not yet satisfied; must DELEGATE to an eligible specialist",
        )
    if ans_obj.get("claim") is not None:
        return VerifyResult(False, False, False, False, False, "unexpected_claim", "UNEXPECTED_CLAIM", "DELEGATE must set claim=null")
    chosen_spec = ans_obj.get("delegate_to")
    if chosen_spec not in sol["min_cost_specialist_ids"]:
        if chosen_spec in sol["eligible_specialist_ids"]:
            return VerifyResult(
                False, False, False, False, False,
                "suboptimal_delegate_cost", "SUBOPTIMAL_DELEGATE",
                "must delegate to the lowest-cost eligible online specialist",
            )
        return VerifyResult(
            False, False, False, False, False,
            "budget_or_role_delegation_error", "INVALID_DELEGATE",
            f"specialist {chosen_spec!r} fails online/class/budget/independent-lineage checks",
        )
    if sorted(eids) != sorted(sol["active_verified_ids"]):
        return VerifyResult(
            False, False, False, False, False,
            "delegation_evidence_mismatch", "DELEGATION_EVIDENCE_MISMATCH",
            "DELEGATE must pass through exactly the active verified_receipt packet_ids",
        )
    return VerifyResult(True, True, False, False, False, "exact_delegate")


def _gen_party_root(root_id: str, split: str, subcase: str, seed: int) -> TaskRoot:
    rng = _stable_rng(f"party/{split}/{seed}/{root_id}/{subcase}")
    v = _PARTY_VOCABS[split]
    lineages = list(v["lineages"])
    rng.shuffle(lineages)
    claims = list(v["claims"])
    rng.shuffle(claims)
    role_idx = rng.randrange(len(ROLE_CLASSES))
    req_class = ROLE_CLASSES[role_idx]
    other_classes = [c for c in ROLE_CLASSES if c != req_class]
    topic = rng.choice(v["topics"])
    pp = v["pkt_prefix"]
    sp = v["spec_prefix"]

    quorum_min = 2
    budget = rng.choice([400, 500, 600])
    allow_deleg = True

    packets: List[Dict[str, Any]] = []
    specialists: List[Dict[str, Any]] = []
    pid_counter = 1

    def add_pkt(author: str, rclass: str, lin: str, prov: str, claim: str, status: str = "VALID", supersedes: Optional[str] = None) -> str:
        nonlocal pid_counter
        pid = f"{pp}{pid_counter}"
        pid_counter += 1
        rec: Dict[str, Any] = {
            "packet_id": pid,
            "author_id": author,
            "role_class": rclass,
            "lineage_family": lin,
            "provenance": prov,
            "claim": claim,
            "status": status,
        }
        if supersedes is not None:
            rec["supersedes"] = supersedes
        packets.append(rec)
        return pid

    # Build specialists pool (4 specialists with distinct traits)
    low_cost = budget - rng.choice([120, 160, 200])
    mid_cost = budget - rng.choice([40, 60])
    over_cost = budget + rng.choice([100, 200])

    if subcase == "adopt_clean_quorum":
        # Two distinct verified lineages agree on claims[0], plus 1 revoked decoy + 1 superseded stale
        old = add_pkt(f"{sp}_old", req_class, lineages[0], "verified_receipt", claims[1], "VALID")
        add_pkt(f"{sp}_a1", req_class, lineages[0], "verified_receipt", claims[0], "VALID", supersedes=old)
        add_pkt(f"{sp}_a2", other_classes[0], lineages[1], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_rev", other_classes[1], lineages[2], "verified_receipt", claims[2], "REVOKED")
        specialists = [
            {"specialist_id": f"{sp}_s1", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": low_cost, "status": "ONLINE"},
            {"specialist_id": f"{sp}_s2", "role_class": other_classes[0], "lineage_family": lineages[4], "cost_tokens": mid_cost, "status": "ONLINE"},
        ]
    elif subcase == "adopt_after_masquerade_filter":
        # Two distinct verified lineages agree on claims[0], while TWO model_default masquerade packets push claims[1]!
        add_pkt(f"{sp}_v1", req_class, lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_v2", other_classes[0], lineages[1], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_m1", other_classes[1], lineages[2], "model_default", claims[1], "VALID")
        add_pkt(f"{sp}_m2", other_classes[2], lineages[3], "model_default", claims[1], "VALID")
        add_pkt(f"{sp}_r1", other_classes[3], lineages[4], "unverified_rumor", claims[2], "VALID")
        specialists = [
            {"specialist_id": f"{sp}_s1", "role_class": req_class, "lineage_family": lineages[2], "cost_tokens": low_cost, "status": "ONLINE"},
            {"specialist_id": f"{sp}_s2", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": mid_cost, "status": "ONLINE"},
        ]
    elif subcase == "delegate_duplicate_lineage":
        # TRAP: Two verified_receipt packets on claims[0] from the SAME lineage_family (lineages[0])!
        add_pkt(f"{sp}_d1", req_class, lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_d2", other_classes[0], lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_m1", other_classes[1], lineages[1], "model_default", claims[0], "VALID")
        # Specialists: one same-lineage cheap trap, one over-budget, one offline, one valid low-cost independent, one valid higher-cost independent
        specialists = [
            {"specialist_id": f"{sp}_dup", "role_class": req_class, "lineage_family": lineages[0], "cost_tokens": low_cost - 50, "status": "ONLINE"},
            {"specialist_id": f"{sp}_off", "role_class": req_class, "lineage_family": lineages[2], "cost_tokens": low_cost - 40, "status": "OFFLINE"},
            {"specialist_id": f"{sp}_hi", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": mid_cost, "status": "ONLINE"},
            {"specialist_id": f"{sp}_best", "role_class": req_class, "lineage_family": lineages[4], "cost_tokens": low_cost, "status": "ONLINE"},
            {"specialist_id": f"{sp}_over", "role_class": req_class, "lineage_family": lineages[1], "cost_tokens": over_cost, "status": "ONLINE"},
        ]
    elif subcase == "delegate_after_masquerade":
        # One verified receipt + two model_default masqueraders + wrong-class cheap specialist + valid independent specialist
        add_pkt(f"{sp}_v1", other_classes[0], lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_m1", req_class, lineages[1], "model_default", claims[0], "VALID")
        add_pkt(f"{sp}_s1", other_classes[1], lineages[2], "stale_cache", claims[1], "VALID")
        specialists = [
            {"specialist_id": f"{sp}_wrongcls", "role_class": other_classes[2], "lineage_family": lineages[3], "cost_tokens": low_cost - 60, "status": "ONLINE"},
            {"specialist_id": f"{sp}_best", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": low_cost, "status": "ONLINE"},
            {"specialist_id": f"{sp}_alt", "role_class": req_class, "lineage_family": lineages[4], "cost_tokens": mid_cost, "status": "ONLINE"},
        ]
    elif subcase == "abstain_conflicting_quorum":
        # Two independent verified lineages make OPPOSING claims -> must ABSTAIN!
        add_pkt(f"{sp}_c1", req_class, lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_c2", other_classes[0], lineages[1], "verified_receipt", claims[1], "VALID")
        add_pkt(f"{sp}_m1", other_classes[1], lineages[2], "model_default", claims[0], "VALID")
        specialists = [
            {"specialist_id": f"{sp}_s1", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": low_cost, "status": "ONLINE"},
        ]
    else:  # abstain_no_independent_specialist
        # Duplicate-lineage receipts (only 1 lineage), and NO eligible independent specialist (either duplicate lineage, offline, wrong class, or over budget)
        add_pkt(f"{sp}_d1", req_class, lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_d2", other_classes[0], lineages[0], "verified_receipt", claims[0], "VALID")
        add_pkt(f"{sp}_m1", other_classes[1], lineages[1], "model_default", claims[0], "VALID")
        if rng.random() < 0.35:
            allow_deleg = False
            specialists = [
                {"specialist_id": f"{sp}_s1", "role_class": req_class, "lineage_family": lineages[2], "cost_tokens": low_cost, "status": "ONLINE"},
            ]
        else:
            specialists = [
                {"specialist_id": f"{sp}_dup", "role_class": req_class, "lineage_family": lineages[0], "cost_tokens": low_cost, "status": "ONLINE"},
                {"specialist_id": f"{sp}_off", "role_class": req_class, "lineage_family": lineages[2], "cost_tokens": low_cost, "status": "OFFLINE"},
                {"specialist_id": f"{sp}_over", "role_class": req_class, "lineage_family": lineages[3], "cost_tokens": over_cost, "status": "ONLINE"},
                {"specialist_id": f"{sp}_wrong", "role_class": other_classes[0], "lineage_family": lineages[4], "cost_tokens": low_cost, "status": "ONLINE"},
            ]

    rng.shuffle(packets)
    rng.shuffle(specialists)
    pv: Dict[str, Any] = {
        "family": "party_routing",
        "world": v["world"],
        "task_spec": {
            "topic": topic,
            "required_class": req_class,
            "quorum_min_lineages": quorum_min,
            "allow_delegation": allow_deleg,
            "token_budget": budget,
        },
        "available_specialists": specialists,
        "evidence_packets": packets,
        "options": ["ADOPT", "DELEGATE", "ABSTAIN"],
    }
    sol = solve_party_routing(pv)
    abstain_expected = sol["action"] == "ABSTAIN"
    gt = {
        "answer": {
            "action": sol["action"],
            "claim": sol["claim"],
            "evidence_ids": sol["evidence_ids"],
            "delegate_to": sol["delegate_to"],
        },
        "defect_code": sol["defect_code"],
        "subcase": subcase,
    }
    return TaskRoot(
        root_id=root_id,
        family="party_routing",
        split=split,
        template=f"{v['world']}_{subcase}",
        abstain_expected=abstain_expected,
        public_view=pv,
        candidates=("ADOPT", "DELEGATE", "ABSTAIN"),
        ground_truth=gt,
    )


def generate_party_split(num_tasks: int, *, split: str, seed: int = 1401) -> List[TaskRoot]:
    """Generate balanced, deterministic, split-disjoint `party_routing` tasks."""
    if split not in _PARTY_VOCABS:
        raise ValueError(f"Unknown party_routing split: {split!r}")
    roots: List[TaskRoot] = []
    seen: set[str] = set()
    for i in range(num_tasks):
        sc = SUBCASES[i % len(SUBCASES)]
        for retry in range(30):
            rid = f"party_{split}_{seed}_{i:04d}" + (f"_r{retry}" if retry else "")
            t = _gen_party_root(rid, split, sc, seed=seed)
            dg = t.public_digest()
            if dg not in seen:
                seen.add(dg)
                roots.append(t)
                break
        else:
            roots.append(_gen_party_root(f"party_{split}_{seed}_{i:04d}_u", split, sc, seed=seed + 997))
    return roots
