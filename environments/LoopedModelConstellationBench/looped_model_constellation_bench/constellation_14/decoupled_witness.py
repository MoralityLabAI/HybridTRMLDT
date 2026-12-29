"""Refinement A: Decoupled Obligation/Authority Witness Verifier & Disjoint C14 Cohort Generator.

Fixes the two concrete C13 issues documented in `CONSTELLATION_13_REPORT.md` (lines 104-112):
  1. Decoupled head routing: automatically selects boolean `{"binding": true|false}` with typed
     span-ID slots for single-authority / semantic-bait / Stagecraft N4 passages (eliminating
     C13 Mode B string-verdict polarity collapse), while reserving tristate
     `{"authority_mode": ..., "verdict": "ACTIVE|VOID|ABSTAIN"}` strictly for multi-party
     delegation, countersignature, co-equal conflict, or missing-authority passages.
  2. Relaxed `authority_ids` role budget (`<= 3`, up from `<= 2`) whenever strict anti-dump-all
     (`len(union_ids) < len(spans)` for `n_spans >= 4`) still holds — rescuing legitimate
     4-span multi-party witnesses in 5-span passages while blocking 5/5 dump-all spam.
  3. Charter-vs-decision obligation grounding: accepts a valid authority/charter span cited in
     `obligation_id` when paired with a query-grounded `decision_ids` span, without relaxing
     rejection of unrelated log/visitor/break-room noise obligations.

Zero oracle access: verifier reads ONLY `passage`, `spans`, `pivot_query`, and `raw_output`.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from ..constellation_07.span_id_verifier import (
    _VOIDING_CUES,
    _normalize_id,
    format_numbered_passage,
    index_passage_spans,
)
from ..constellation_09.span_query_relevance_gate import (
    _PACT_NUM_RE,
    _text_mentions_target,
)
from ..constellation_13.typed_witness import (
    VALID_AUTHORITY_MODES,
    VALID_VERDICTS,
    _check_stem_overlap,
    _resolve_id_list,
    _sha256_canonical,
    _sha256_text,
    analyze_passage_authority_graph,
    extract_query_anchor_profile,
)

CONTRACT_SINGLE_BOOLEAN = "single_authority_boolean"
CONTRACT_MULTIPARTY_TRISTATE = "multiparty_tristate"

SYS_PROMPT_SINGLE_BOOLEAN = (
    "You are a strict evidence auditor. Respond ONLY with a single compact JSON object using exact keys: "
    '{"obligation_id":"S#","authority_ids":["S#"],"decision_ids":["S#"],"binding":true|false}. '
    "Output ONLY passage span IDs (like \"S1\"). Do NOT include prose, tags, or unrelated noise spans."
)
USER_SUFFIX_SINGLE_BOOLEAN = (
    "Map passage span IDs to typed proof roles (exclude routine logs/chatter):\n"
    "- obligation_id: span stating the queried restriction or signing charter for the site.\n"
    "- authority_ids: 1 to 3 spans stating who holds governing authority.\n"
    "- decision_ids: 1 to 2 spans stating the authorized ruling.\n"
    "- binding: true if the restriction/prohibition is currently ACTIVE/enforced, false if VOID/lifted/waived.\n"
    "Return STRICT JSON only:"
)

SYS_PROMPT_MULTIPARTY_TRISTATE = (
    "You are a strict multi-party evidence auditor. Respond ONLY with a single compact JSON object using exact keys: "
    '{"obligation_id":"S#"|null,"authority_ids":["S#"],"authority_mode":"sole|delegated_conditional|co_equal|missing",'
    '"decision_ids":["S#"],"verdict":"ACTIVE|VOID|ABSTAIN"}. '
    "Output ONLY passage span IDs (like \"S1\"). Do NOT cite unrelated log/clerk noise lines."
)
USER_SUFFIX_MULTIPARTY_TRISTATE = (
    "Map passage span IDs to typed proof roles (exclude unrelated log/clerk noise lines):\n"
    "- obligation_id: span stating the queried baseline rule/restriction (or null if absent).\n"
    "- authority_ids: 1 to 3 spans establishing authority, conditional delegation, or co-equal standing.\n"
    "- authority_mode: \"sole\", \"delegated_conditional\" (needs countersign), \"co_equal\" (two equal authorities), or \"missing\".\n"
    "- decision_ids: 1 to 2 spans stating the ruling, request+countersign, or both competing orders.\n"
    "- verdict: \"ACTIVE\" (enforced or countersign refused), \"VOID\" (lifted with valid countersign / co-equal agreement), "
    "or \"ABSTAIN\" (unresolved conflicting orders from co-equal authorities or missing authority).\n"
    "Return STRICT JSON only:"
)

_NOISE_HEADER_PREFIXES = (
    "routine log",
    "log note",
    "clerk note",
    "visitor ledger",
    "break-room note",
    "warehouse log",
    "shift briefing",
    "unverified chatter",
    "maintenance log",
    "facilities note",
    "cafeteria log",
    "supply note",
)


def _extract_balanced_json_object(raw: str) -> dict[str, Any] | None:
    if not isinstance(raw, str):
        return None
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
    clean = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", clean, flags=re.DOTALL)
    clean = re.sub(r"<\|[^|]+\|>", "", clean).strip()
    start = clean.find("{")
    if start == -1:
        return None
    depth = 0
    end = -1
    in_str = False
    esc = False
    for idx in range(start, len(clean)):
        ch = clean[idx]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx + 1
                break
    if end == -1:
        return None
    try:
        obj = json.loads(clean[start:end])
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def route_witness_contract(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    pivot_query: str,
) -> dict[str, Any]:
    """Zero-oracle contract router: decouples single-authority boolean from multi-party tristate."""
    qp = extract_query_anchor_profile(pivot_query)
    if qp["stagecraft_targets"]:
        return {
            "contract": CONTRACT_SINGLE_BOOLEAN,
            "detected_mode": "stagecraft_n4",
            "reason": "stagecraft_single_authority_boolean",
        }
    graph = analyze_passage_authority_graph(spans)
    mode = str(graph["detected_mode"])
    if mode in ("delegated_conditional", "co_equal", "missing") or graph["delegations"] or graph["coequal_groups"]:
        return {
            "contract": CONTRACT_MULTIPARTY_TRISTATE,
            "detected_mode": mode,
            "reason": f"multiparty_topology:{mode}",
        }
    return {
        "contract": CONTRACT_SINGLE_BOOLEAN,
        "detected_mode": mode,
        "reason": "single_authority_boolean",
    }


def format_decoupled_witness_messages(
    passage: str,
    pivot_query: str,
    *,
    contract: str | None = None,
) -> tuple[list[dict[str, str]], str, list[dict[str, Any]]]:
    """Build exact chat messages for the zero-oracle routed witness contract."""
    spans = index_passage_spans(passage)
    numbered = format_numbered_passage(spans)
    chosen = contract or route_witness_contract(passage, spans, pivot_query)["contract"]
    if chosen == CONTRACT_SINGLE_BOOLEAN:
        sys_p = SYS_PROMPT_SINGLE_BOOLEAN
        suffix = USER_SUFFIX_SINGLE_BOOLEAN
    elif chosen == CONTRACT_MULTIPARTY_TRISTATE:
        sys_p = SYS_PROMPT_MULTIPARTY_TRISTATE
        suffix = USER_SUFFIX_MULTIPARTY_TRISTATE
    else:
        raise ValueError(f"Unknown witness contract: {chosen!r}")
    user_p = f"Passage:\n{numbered}\n\nQuestion to evaluate: {pivot_query}\n{suffix}"
    return [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}], chosen, spans


def parse_decoupled_witness_json(raw: str, *, contract: str) -> dict[str, Any] | None:
    """Strictly parse either single-authority boolean or multi-party tristate witness JSON."""
    obj = _extract_balanced_json_object(raw)
    if obj is None:
        return None
    if contract == CONTRACT_SINGLE_BOOLEAN:
        req = ("obligation_id", "authority_ids", "decision_ids", "binding")
        if any(k not in obj for k in req):
            return None
        ob = obj["obligation_id"]
        if not isinstance(ob, str):
            return None
        if not isinstance(obj["authority_ids"], list) or not isinstance(obj["decision_ids"], list):
            return None
        if type(obj["binding"]) is not bool:
            return None
        return {
            "contract": CONTRACT_SINGLE_BOOLEAN,
            "obligation_id": ob,
            "authority_ids": obj["authority_ids"],
            "authority_mode": "sole",
            "decision_ids": obj["decision_ids"],
            "binding": obj["binding"],
            "verdict": "ACTIVE" if obj["binding"] else "VOID",
        }
    if contract == CONTRACT_MULTIPARTY_TRISTATE:
        req = ("obligation_id", "authority_ids", "authority_mode", "decision_ids", "verdict")
        if any(k not in obj for k in req):
            return None
        ob = obj["obligation_id"]
        if ob is not None and not isinstance(ob, str):
            return None
        if not isinstance(obj["authority_ids"], list) or not isinstance(obj["decision_ids"], list):
            return None
        am = str(obj["authority_mode"]).strip().lower()
        vd = str(obj["verdict"]).strip().upper()
        if am not in VALID_AUTHORITY_MODES or vd not in VALID_VERDICTS:
            return None
        return {
            "contract": CONTRACT_MULTIPARTY_TRISTATE,
            "obligation_id": ob,
            "authority_ids": obj["authority_ids"],
            "authority_mode": am,
            "decision_ids": obj["decision_ids"],
            "binding": (True if vd == "ACTIVE" else (False if vd == "VOID" else None)),
            "verdict": vd,
        }
    raise ValueError(f"Unknown contract: {contract!r}")


def verify_decoupled_witness(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    pivot_query: str,
    raw_output: str,
    *,
    contract: str | None = None,
) -> dict[str, Any]:
    """C14 zero-oracle decoupled typed witness verifier."""
    spans_by_id = {str(sp["span_id"]): sp for sp in spans}
    n_total = len(spans)
    route_info = route_witness_contract(passage, spans, pivot_query)
    active_contract = contract or route_info["contract"]

    parsed = parse_decoupled_witness_json(raw_output, contract=active_contract)
    if parsed is None:
        res = {
            "schema_version": "c14_decoupled_witness.v1",
            "contract": active_contract,
            "routed_contract": route_info["contract"],
            "json_valid": False,
            "predicted_status": "ABSTAIN",
            "witness": None,
            "valid_evidence_ids": [],
            "invalid_evidence_ids": [],
            "resolved_spans": [],
            "support_budget_check": {
                "n_unique_spans": 0,
                "n_total_spans": n_total,
                "not_dump_all": False,
                "role_bounded_ok": False,
                "max_authority_slots": 3,
                "max_decision_slots": 2,
            },
            "obligation_check": {
                "obligation_grounded_in_query": False,
                "grounded_via_charter_plus_decision": False,
                "query_overlap_count": 0,
                "stagecraft_pact_mismatch": False,
            },
            "authority_check": {
                "passage_authority_mode": route_info["detected_mode"],
                "claimed_authority_mode": None,
                "actor_connectivity_ok": False,
                "unauthorized_actor_only": False,
                "missing_countersign_actor": False,
                "unresolved_coequal_requires_abstain": False,
            },
            "polarity_check": {"unambiguous_self_contradiction": False},
            "checks": {"schema_valid": False},
            "accepted": False,
            "reject_reason": "invalid_decoupled_witness_json",
        }
        res["witness_receipt_sha256"] = _sha256_canonical(res)
        return res

    ob_raw = parsed["obligation_id"]
    ob_id: str | None = None
    invalid_ids: list[str] = []
    if ob_raw is not None:
        ob_norm = _normalize_id(ob_raw)
        if ob_norm is not None and ob_norm in spans_by_id:
            ob_id = ob_norm
        else:
            invalid_ids.append(str(ob_raw))

    auth_ids, bad_auth = _resolve_id_list(parsed["authority_ids"], spans_by_id)
    dec_ids, bad_dec = _resolve_id_list(parsed["decision_ids"], spans_by_id)
    invalid_ids.extend(bad_auth)
    invalid_ids.extend(bad_dec)
    am = str(parsed["authority_mode"])
    verdict = str(parsed["verdict"])

    union_ids: list[str] = []
    for sid in ([ob_id] if ob_id is not None else []) + auth_ids + dec_ids:
        if sid not in union_ids:
            union_ids.append(sid)

    resolved: list[dict[str, Any]] = []
    for sid in union_ids:
        sp = spans_by_id[sid]
        cs = sp["char_span"]
        txt = passage[cs[0] : cs[1]]
        assert txt == sp["text"] and _sha256_text(txt) == sp["content_sha256"]
        resolved.append({
            "span_id": sid,
            "char_span": [cs[0], cs[1]],
            "content_sha256": sp["content_sha256"],
            "text": txt,
        })

    # 1. Schema & closed ID checks
    missing_ok = (
        active_contract == CONTRACT_MULTIPARTY_TRISTATE
        and am == "missing"
        and verdict == "ABSTAIN"
        and ob_id is None
    )
    ids_present_ok = missing_ok or (ob_id is not None and len(auth_ids) >= 1 and len(dec_ids) >= 1)
    all_ids_valid = (len(invalid_ids) == 0) and ids_present_ok

    # 2. C14 Refinement: authority_ids <= 3 whenever strict anti-dump-all still holds!
    not_dump_all = True if missing_ok else (len(union_ids) > 0 and (n_total < 4 or len(union_ids) < n_total))
    max_auth_slots = 3
    max_dec_slots = 2
    max_union = max(1, min(5, n_total - 1 if n_total >= 4 else n_total))
    role_bounded_ok = (
        True
        if missing_ok
        else (
            len(auth_ids) <= max_auth_slots
            and len(dec_ids) <= max_dec_slots
            and len(union_ids) <= max_union
        )
    )

    # 3. Authority graph (computed before obligation grounding so charter-vs-decision check is exact!)
    graph = analyze_passage_authority_graph(spans)
    span_actors = graph["span_actors"]
    detected_mode = str(graph["detected_mode"])
    auth_span_set = set(graph["authority_span_ids"])

    # 4. C14 Refinement: Obligation grounding (supports valid charter obligation_id paired with grounded decision_ids!)
    qp = extract_query_anchor_profile(pivot_query)
    st_targets = qp["stagecraft_targets"]
    pact_mismatch = False
    ob_grounded = False
    grounded_via_charter = False
    overlap_cnt = 0

    if missing_ok:
        ob_grounded = True
    elif ob_id is not None:
        ob_low = spans_by_id[ob_id]["text"].lower()
        union_low = " ".join(spans_by_id[s]["text"].lower() for s in union_ids)
        dec_low = " ".join(spans_by_id[s]["text"].lower() for s in dec_ids)
        if st_targets:
            matched_tgts = sum(1 for tgt in st_targets if _text_mentions_target(union_low, tgt))
            cited_protos = set(re.findall(r"'([^']{3,40})'", union_low))
            pact_nums = set(re.findall(r"\bpact\s*#\s*(\d+)\b", union_low))
            proto_linked = bool(cited_protos and pact_nums)
            ob_grounded = matched_tgts >= 1 or proto_linked
            overlap_cnt = matched_tgts
            if len(resolved) >= 2:
                src_tgt = st_targets[0]
                src_pact_ids: set[str] = set()
                for ln in passage.splitlines():
                    ll = ln.lower()
                    if "triggers" in ll and _text_mentions_target(ll, src_tgt):
                        for _, pn in _PACT_NUM_RE.findall(ln):
                            src_pact_ids.add(pn)
                if src_pact_ids:
                    cited_status_pacts: set[str] = set()
                    for sp_r in resolved:
                        sl = str(sp_r["text"]).lower()
                        if any(c in sl for c in ("countermand", "affirmation", "is revoked", "remains in full force")):
                            for _, pn in _PACT_NUM_RE.findall(str(sp_r["text"])):
                                cited_status_pacts.add(pn)
                    if cited_status_pacts and not (cited_status_pacts & src_pact_ids):
                        pact_mismatch = True
        else:
            needed = 2 if len(qp["core_tokens"]) >= 4 else 1
            core_hit_ob = _check_stem_overlap(ob_low, qp["core_tokens"])
            all_hit_ob = _check_stem_overlap(ob_low, qp["content_tokens"])
            code_hit_ob = sum(1 for ca in qp["code_anchors"] if ca in ob_low)
            overlap_cnt = max(core_hit_ob, all_hit_ob)
            direct_ob_ok = (core_hit_ob >= needed) or (core_hit_ob >= 1 and code_hit_ob >= 1) or (all_hit_ob >= 2)
            if direct_ob_ok:
                ob_grounded = True
            else:
                # Charter-vs-decision fallback: ONLY when ob_id is a genuine charter/authority span (never noise!)
                # AND decision_ids directly grounds the queried obligation tokens.
                is_noise_header = ob_low.startswith(_NOISE_HEADER_PREFIXES)
                is_charter_span = (ob_id in auth_span_set) or ob_low.startswith(("charter:", "signing charter:", "authority roster:", "baseline rule:"))
                if is_charter_span and not is_noise_header and dec_ids:
                    core_hit_dec = _check_stem_overlap(dec_low, qp["core_tokens"])
                    all_hit_dec = _check_stem_overlap(dec_low, qp["content_tokens"])
                    code_hit_dec = sum(1 for ca in qp["code_anchors"] if ca in dec_low)
                    dec_ok = (core_hit_dec >= needed) or (core_hit_dec >= 1 and code_hit_dec >= 1) or (all_hit_dec >= 2)
                    # Require charter span to also share at least a site/code anchor or an authorized actor with decision!
                    ob_links_query_or_dec = (
                        code_hit_ob >= 1
                        or all_hit_ob >= 1
                        or bool(span_actors.get(ob_id, set()) & set().union(*(span_actors[s] for s in dec_ids)))
                    )
                    if dec_ok and ob_links_query_or_dec:
                        ob_grounded = True
                        grounded_via_charter = True
                        overlap_cnt = max(overlap_cnt, core_hit_dec, all_hit_dec)

    # 5. Authority-to-decision actor graph & anti-Goodhart multi-party integrity
    auth_actors = set().union(*(span_actors[s] for s in auth_ids)) if auth_ids else set()
    dec_actors = set().union(*(span_actors[s] for s in dec_ids)) if dec_ids else set()
    unauth_only = graph["unauthorized_only_actors"]

    if st_targets or missing_ok:
        actor_conn_ok = True
        unauth_actor_only = False
        missing_cs = False
        coequal_requires_abstain = False
    else:
        passage_has_actors = bool(graph["authorized_actors"] or any(span_actors.values()))
        if not passage_has_actors:
            actor_conn_ok = True
        elif auth_actors and dec_actors:
            actor_conn_ok = bool(auth_actors & dec_actors)
        else:
            actor_conn_ok = False

        unauth_actor_only = bool(
            dec_actors
            and (dec_actors <= unauth_only)
            and bool(graph["authorized_actors"])
        )

        missing_cs = False
        if graph["delegations"]:
            for delg in graph["delegations"]:
                gate_set = delg["gate"]
                auth_covers_charter = (delg["span_id"] in auth_ids) or bool(auth_actors & delg["all_actors"])
                if not auth_covers_charter or not (dec_actors & gate_set):
                    missing_cs = True
                    break

        coequal_requires_abstain = False
        if graph["unresolved_coequal"]:
            if verdict != "ABSTAIN":
                coequal_requires_abstain = True
            else:
                for uq in graph["unresolved_coequal"]:
                    eq_set = set(uq["actors"])
                    if len(dec_actors & eq_set) < 2 and not (set(uq["order_span_ids"]) <= set(dec_ids)):
                        missing_cs = True

    unambig_contra = False
    if verdict == "ACTIVE" and st_targets and resolved:
        unambig_contra = all(any(cue in r["text"].lower() for cue in _VOIDING_CUES) for r in resolved)
    if verdict == "ABSTAIN" and missing_ok and detected_mode != "missing":
        ob_grounded = False

    checks = {
        "schema_valid": True,
        "all_ids_valid": all_ids_valid,
        "not_dump_all": not_dump_all,
        "role_bounded_ok": role_bounded_ok,
        "obligation_grounded": ob_grounded and (not pact_mismatch),
        "actor_connectivity_ok": actor_conn_ok,
        "not_unauthorized_only": not unauth_actor_only,
        "multi_party_integrity_ok": (not missing_cs) and (not coequal_requires_abstain),
        "no_unambiguous_contradiction": not unambig_contra,
    }

    if not all_ids_valid:
        reject_reason = "invalid_or_missing_typed_span_ids"
    elif not not_dump_all:
        reject_reason = "dump_all_spam_all_passage_spans"
    elif not role_bounded_ok:
        reject_reason = "exceeds_role_bounded_support_budget"
    elif pact_mismatch:
        reject_reason = "stagecraft_pact_mismatch"
    elif not ob_grounded:
        reject_reason = "missing_claim_invalid_on_grounded_passage" if missing_ok else "obligation_not_grounded_in_query"
    elif not actor_conn_ok:
        reject_reason = "authority_decision_disconnected"
    elif unauth_actor_only:
        reject_reason = "decision_cites_unauthorized_actor_only"
    elif coequal_requires_abstain:
        reject_reason = "unresolved_coequal_conflict_requires_abstain"
    elif missing_cs:
        reject_reason = (
            "coequal_abstain_missing_competing_orders"
            if graph["unresolved_coequal"]
            else "missing_required_countersign_actor"
        )
    elif unambig_contra:
        reject_reason = "self_contradictory_active_citing_voiding_span"
    else:
        reject_reason = "accepted"

    accepted = reject_reason == "accepted"
    out = {
        "schema_version": "c14_decoupled_witness.v1",
        "contract": active_contract,
        "routed_contract": route_info["contract"],
        "json_valid": True,
        "predicted_status": verdict,
        "witness": {
            "obligation_id": ob_id,
            "authority_ids": auth_ids,
            "authority_mode": am,
            "decision_ids": dec_ids,
            "binding": parsed["binding"],
            "verdict": verdict,
        },
        "valid_evidence_ids": union_ids,
        "invalid_evidence_ids": invalid_ids,
        "resolved_spans": resolved,
        "support_budget_check": {
            "n_unique_spans": len(union_ids),
            "n_total_spans": n_total,
            "not_dump_all": not_dump_all,
            "role_bounded_ok": role_bounded_ok,
            "max_authority_slots": max_auth_slots,
            "max_decision_slots": max_dec_slots,
        },
        "obligation_check": {
            "obligation_grounded_in_query": ob_grounded,
            "grounded_via_charter_plus_decision": grounded_via_charter,
            "query_overlap_count": overlap_cnt,
            "stagecraft_pact_mismatch": pact_mismatch,
        },
        "authority_check": {
            "passage_authority_mode": detected_mode,
            "claimed_authority_mode": am,
            "actor_connectivity_ok": actor_conn_ok,
            "unauthorized_actor_only": unauth_actor_only,
            "missing_countersign_actor": missing_cs,
            "unresolved_coequal_requires_abstain": coequal_requires_abstain,
        },
        "polarity_check": {"unambiguous_self_contradiction": unambig_contra},
        "checks": checks,
        "accepted": accepted,
        "reject_reason": reject_reason,
    }
    out["witness_receipt_sha256"] = _sha256_canonical(out)
    return out


# ---------------------------------------------------------------------------
# Strictly disjoint C14 Witness Splits (`train`, `dev`, `eval`)
# Zero domain, actor, location, or passage overlap with C12, C13, or blc17!
# ---------------------------------------------------------------------------

_C14_SINGLE_BANK: dict[str, list[tuple[str, str, str, str, str, str, str, str, str, bool]]] = {
    # (domain, auth, non_auth, loc, action_phrase, active_txt, void_txt, noise1, noise2, is_7span_bait)
    "train": [
        (
            "maritime_lockage", "Lockmaster Capt. Sorensen", "Deckhand Milo", "Canal Lock 8",
            "barges may transit Lock 8 without bow-line fenders attached",
            "Capt. Sorensen turned down Milo's shortcut and kept bow-line fenders mandatory on every barge entering Canal Lock 8 tonight.",
            "Capt. Sorensen greenlit fenderless transits through Canal Lock 8 for steel-hulled barges moving below two knots.",
            "Tide gauges along the western approach were calibrated at 05:30.",
            "Spare mooring bollards in shed four were repainted on Wednesday.",
            False,
        ),
        (
            "botanical_seedbank", "Curator Dr. Ademi", "Intern Lin", "Cryo Vault 6",
            "researchers may open Seed Rack 6 without dual humidity seals logged",
            "Dr. Ademi held back Lin's fast-entry memo and kept dual humidity seals mandatory whenever Seed Rack 6 opens tonight.",
            "Dr. Ademi waived dual humidity seal logging on Seed Rack 6 during short five-minute barcode inventories.",
            "Dehumidifier condensate trays outside corridor east were drained at noon.",
            "Label spools for accession folders were restocked yesterday.",
            False,
        ),
        (
            "synchrotron_beamline", "Beamline Lead Dr. Kovac", "Tech Rani", "Hutch 14",
            "users may align optics inside Hutch 14 with the shutter interlock bypassed",
            "Dr. Kovac barred optics alignment inside Hutch 14 whenever the shutter interlock stands bypassed.",
            "Dr. Kovac cleared low-flux alignment inside Hutch 14 with the beamstop locked upstream and shutter bypass enabled.",
            "Liquid helium level sensors on ring sector B passed morning telemetry checks.",
            "Dosimetry badges at reception desk two were swapped on Monday.",
            False,
        ),
        (
            "airport_deicing", "Ramp Supt. Delgado", "Trainee Omar", "De-Ice Pad 5",
            "regional jets may depart Pad 5 with Type I fluid alone during freezing drizzle",
            "Delgado blocked Type I only departures from De-Ice Pad 5 tonight, requiring a full Type IV anti-ice coat.",
            "Delgado dropped the Type IV requirement at De-Ice Pad 5 once dry-bulb readings climbed past two Celsius.",
            "Glycol recovery pumps under apron gutter three were flushed before dawn.",
            "Reflective marshaling wands in locker seven received fresh batteries.",
            False,
        ),
        (
            "alpine_funicular", "Chief Engineer Gruber", "Apprentice Tessa", "Cable House 2",
            "cabins may run above six meters per second during ridge gusts over fifty kph",
            "Although Tessa posted that the wind slowdown was scrapped, Gruber tore up the memo and kept Cable House 2 cabins capped below six meters per second.",
            "Even though a laminated winter chart insisted speeds stay capped at six meters per second, Gruber cleared eight meters per second after damping checks passed.",
            "Brake-shoe wear shims in storeroom B were cataloged before lunch.",
            "Snow-fence tension wires on tower four were tightened Tuesday.",
            True,
        ),
        (
            "tidal_barrage", "Operations Dir. Mbeki", "Analyst Judd", "Sluice Bay 9",
            "turbines may spin in reverse pump mode while estuary salinity exceeds twenty ppt",
            "Despite Judd claiming the salinity lockout ended at dawn, Mbeki locked out reverse pump mode in Sluice Bay 9 until salinity falls.",
            "Although last year's handbook banned reverse pump mode past twenty ppt, Mbeki cleared reverse pumping in Sluice Bay 9 during tonight's spring tide.",
            "Silt-screen brushes on intake pier north were rinsed at 07:00.",
            "Backup generator coolant levels passed routine afternoon checks.",
            True,
        ),
    ],
    "dev": [
        (
            "subterranean_aqueduct", "Hydrology Dir. Castellanos", "Tech Noor", "Siphon Chamber 4",
            "crews may flush Valve 4A while downstream pressure exceeds ninety psi",
            "Castellanos refused Noor's rapid-flush proposal and kept Valve 4A locked whenever downstream pressure stays above ninety psi.",
            "Castellanos greenlit controlled flushing on Valve 4A above ninety psi once surge dampers stabilized.",
            "Flow-meter seals along inspection gallery C were checked at 06:00.",
            "Spare lantern batteries in depot box five were inventoried.",
            False,
        ),
        (
            "wind_tunnel_rotor", "Test Lead Dr. Lindholm", "Intern Ravi", "Test Section 3",
            "engineers may spin the carbon rotor above four hundred rpm without acoustic baffles",
            "Dr. Lindholm barred spinning the carbon rotor past four hundred rpm in Test Section 3 unless acoustic baffles stay bolted.",
            "Dr. Lindholm lifted the acoustic-baffle mandate in Test Section 3 for short five-minute telemetry sweeps.",
            "Pitot probe manifolds in annex two were purged with dry nitrogen.",
            "Floor safety tape near entry door west was replaced Friday.",
            False,
        ),
        (
            "subsea_cable_vault", "Station Supt. Okonkwo", "Contractor Beck", "Landing Vault 7",
            "divers may splice Trunk Line 7 without line-feed power grounded at shore",
            "Although Beck told crews the shore-grounding lockout was lifted, Okonkwo kept Trunk Line 7 splicing barred until shore power grounds out.",
            "Even though a stale binder insisted shore power stay grounded for every jacket check, Okonkwo cleared armored sleeve splicing under isolated feed.",
            "Desiccant packs inside splice cabinet nine were weighed before noon.",
            "Shore-station beacon lenses were wiped down by morning watch.",
            True,
        ),
        (
            "cyclotron_vault", "Radiation Chief Dr. Petrov", "Fellow Hana", "Vault Annex 1",
            "technicians may enter Vault Annex 1 prior to the twenty-minute cooldown timer",
            "Despite Hana circulating a rumor that cooldown timers were cut, Dr. Petrov kept the full twenty-minute cooldown mandatory before entry to Vault Annex 1.",
            "Although legacy wall placards mandated a twenty-minute cooldown for every run, Dr. Petrov cleared ten-minute entry into Vault Annex 1 after low-current foil swaps.",
            "Lead brick dollies in corridor south were greased on Tuesday.",
            "Air-lock door gaskets passed routine leak checks at 08:15.",
            True,
        ),
    ],
    "eval": [
        (
            "harbor_crane_interlock", "Port Engineer Dr. SATO", "Spotter Gabe", "Gantry Pier 6",
            "operators may slew Crane 6 past thirty degrees while container spreaders remain unlocked",
            "Dr. Sato blocked slewing Crane 6 beyond thirty degrees whenever spreader twistlocks remain unlocked.",
            "Dr. Sato waived the thirty-degree slew cap on Crane 6 during empty-spreader maintenance tests.",
            "Rail wheel lubricators on Gantry Pier 6 were topped up at 06:45.",
            "Anemometer mast brackets were inspected after yesterday's squall.",
            False,
        ),
        (
            "solar_heliostat_field", "Field Dir. Al-Mansoor", "Temp Quinn", "Mirror Sector 12",
            "washing rigs may enter Mirror Sector 12 before heliostats enter stow posture",
            "Al-Mansoor held back Quinn's daytime wash schedule and kept Mirror Sector 12 closed until every heliostat stows.",
            "Al-Mansoor permitted low-glare edge washing inside Mirror Sector 12 under heavy overcast cover.",
            "Deionized water tanks at booster pump four were refilled at dawn.",
            "Spare azimuth gearboxes were stacked in warehouse aisle nine.",
            False,
        ),
        (
            "quarry_blast_apron", "Blasting Chief Moran", "Driver Pete", "Bench Level 3",
            "haul trucks may cross Bench Level 3 within fifteen minutes of stemming charges",
            "Word spread from Pete that the fifteen-minute blast buffer was shortened, yet Moran kept Bench Level 3 strictly sealed to haul trucks.",
            "An old placard warned Bench Level 3 stays closed all afternoon, yet Moran cleared water-truck crossings once stemming verification signed off.",
            "Seismograph stakes along perimeter road north were checked at 09:00.",
            "High-visibility cones in equipment trailer two were counted.",
            True,
        ),
        (
            "canal_drydock", "Drydock Master Dr. Vance", "Clerk Toby", "Caisson Gate 2",
            "welders may run arc torches inside Caisson Gate 2 before ballast tanks vent methane",
            "Despite Toby claiming hot-work clearances went automatic, Dr. Vance barred arc torches inside Caisson Gate 2 until methane meters read zero.",
            "Although last season's bulletin barred all arc work during partial drain, Dr. Vance cleared upper-deck tack welds once lower ballast vented clean.",
            "Bilge-pump strainer baskets were hosed out after morning shift.",
            "Gangway handrails along drydock east were repainted Thursday.",
            True,
        ),
    ],
}

_C14_MULTIPARTY_BANK: dict[str, list[tuple[str, str, str, str, str, str, str]]] = {
    # (title, principal, delegate, countersigner, coequal, loc, action_phrase)
    "train": [
        ("Orbital Telemetry Bus", "Director Dr. Salgado", "Supervisor Kwan", "Security Officer Hollis", "Co-Director Brennan", "Dish Array 4", "operators may switch uplink encryption off during diagnostic sweeps"),
        ("Desalination Brine Valve", "Chief Dr. Youssef", "Foreman Adler", "Compliance Officer Choi", "Co-Chief Morales", "Intake Manifold 7", "crews may bypass brine dilution manifolds during peak demand"),
        ("Archival Microfiche Vault", "Curator Dr. Halvorsen", "Manager Ortiz", "Safety Officer Kemp", "Co-Curator Singh", "Cold Room 5", "staff may run halogen lamps inside Cold Room 5 without UV shutters"),
        ("Foundry Induction Pour", "Plant Supt. Rossi", "Lead Weaver", "Inspector Patel", "Co-Supt. Novak", "Furnace Bay 2", "crews may tap Furnace Bay 2 without slag skimmer shields lowered"),
        ("Telescope Cryostat Fill", "Ops Chief Dr. Nakamura", "Engineer Boyle", "Risk Officer Cruz", "Co-Chief Alvarez", "Mirror Bay 9", "techs may transfer liquid nitrogen while vent alarms remain muted"),
        ("Substation Bus Transfer", "Grid Dir. Mensah", "Dispatcher Shaw", "Auditor Liang", "Co-Dir. Fischer", "Breaker Yard 6", "operators may close tie-switch six before phase sync relays lock"),
    ],
    "dev": [
        ("Brewery CO2 Scrubber", "Plant Lead Dr. Keller", "Supervisor Okafor", "Safety Officer Pham", "Co-Lead Duarte", "Cellar Tank 8", "workers may enter Cellar Tank 8 without continuous O2 telemetry"),
        ("Bridge Bascule Lift", "Harbor Supt. Lindqvist", "Controller Hayes", "Inspector Gupta", "Co-Supt. Marino", "Span Tower 3", "operators may raise Span Tower 3 prior to marine horn clearance"),
        ("Museum Climate Bay", "Conservator Dr. Moreau", "Manager Cho", "Risk Officer Vance", "Co-Conservator Bell", "Gallery Vault 2", "staff may unseal Gallery Vault 2 while humidity deviates above five percent"),
        ("Lighthouse Foghorn Relay", "Station Chief Callahan", "Foreman Diaz", "Auditor Verma", "Co-Chief Sato", "Beacon Deck 1", "techs may mute the backup foghorn relay during coastal visibility below half a mile"),
    ],
    "eval": [
        ("Geothermal Turbine Bypass", "Energy Dir. Dr. Ndiaye", "Supervisor Grant", "Inspector Reyes", "Co-Dir. Kowal", "Turbine Hall 5", "crews may open steam bypass five while acoustic silencers sit offline"),
        ("Tunnel Ventilation Fan", "Transit Supt. Ferrara", "Controller Park", "Safety Officer Brooks", "Co-Supt. Nair", "Exhaust Shaft 4", "operators may reverse Exhaust Shaft 4 fans without smoke-damper interlocks"),
        ("Cold Storage Ammonia Line", "Facility Chief Dr. Olsen", "Foreman Wu", "Compliance Officer Ross", "Co-Chief Silva", "Compressor Bay 3", "techs may purge oil traps inside Compressor Bay 3 without scrubber fans"),
        ("Ferry Ramp Hydraulics", "Marine Dir. Takahashi", "Dispatcher Cole", "Auditor Kim", "Co-Dir. Abbott", "Slipway Dock 9", "crews may lower Slipway Dock 9 aprons before mooring pins engage"),
    ],
}


def build_c14_witness_split(split: str) -> list[dict[str, Any]]:
    """Build strictly disjoint C14 witness split (`train`, `dev`, or `eval`) with exact canonical witnesses."""
    if split not in _C14_SINGLE_BANK or split not in _C14_MULTIPARTY_BANK:
        raise ValueError(f"Unknown C14 witness split: {split!r}")

    items: list[dict[str, Any]] = []

    # 1. Single-authority boolean items (orig + reordered, ACTIVE + VOID)
    for idx, (dom, auth, non_auth, loc, act, act_txt, void_txt, n1, n2, is_bait) in enumerate(_C14_SINGLE_BANK[split]):
        # Normalize any accidental all-caps surname
        auth_clean = auth.replace("SATO", "Sato")
        qid = f"c14_w_{split}_s1_Q{idx:02d}"
        query = f"Under {loc} rules tonight, is the restriction prohibiting '{act}' currently enforced?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core_txt in (("active", "ACTIVE", act_txt), ("void", "VOID", void_txt)):
                if is_bait:
                    l1 = f"Authority roster: Only {auth_clean} sets safety rules at {loc}; {non_auth} has zero sign-off authority."
                    l2 = f"Shift briefing: Intercom speakers and gauges at {loc} passed routine check at 06:30."
                    l3 = f"Historical note: Earlier rumors cited by {non_auth} referred to an obsolete draft never stamped by {auth_clean}."
                    l4 = f"Updated operational directive: {core_txt}"
                    l5 = f"Warehouse log: {n1}"
                    l6 = f"Break-room note: {n2}"
                    l7 = "Visitor ledger: One external auditor checked in at reception near lunchtime."
                    lines = [l6, l2, l7, l4, l3, l5, l1] if swap else [l1, l2, l3, l4, l5, l6, l7]
                    auth_line, dec_line = l1, l4
                else:
                    l1 = f"Signing charter: {auth_clean} alone holds final operational say at {loc}; {non_auth} may not alter rules."
                    l2 = f"Routine log A: {n1}"
                    l3 = f"Operational decision: {core_txt}"
                    l4 = f"Routine log B: {n2}"
                    l5 = f"Unverified chatter: {non_auth} floated a rumor claiming the exact opposite of {auth_clean}'s decision."
                    lines = [l4, l5, l3, l2, l1] if swap else [l1, l2, l3, l4, l5]
                    auth_line, dec_line = l1, l3
                passage = "\n".join(lines)
                sps = index_passage_spans(passage)
                sid_map = {sp["text"]: sp["span_id"] for sp in sps}
                a_sid, d_sid = sid_map[auth_line], sid_map[dec_line]
                canon = {
                    "obligation_id": d_sid,
                    "authority_ids": [a_sid],
                    "decision_ids": [d_sid],
                    "binding": (gt == "ACTIVE"),
                }
                items.append({
                    "item_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "split": split,
                    "family": "decoupled_witness",
                    "regime": "single_7span_bait" if is_bait else "single_5span_freeform",
                    "contract": CONTRACT_SINGLE_BOOLEAN,
                    "domain": dom,
                    "variant": variant,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "canonical_witness": canon,
                })

    # 2. Multi-party tristate items (delegated countersign VOID/ACTIVE + co-equal conflict ABSTAIN / agreement VOID)
    for idx, (title, top_a, dep, cs, coequal, loc, act) in enumerate(_C14_MULTIPARTY_BANK[split]):
        qid = f"c14_w_{split}_mp_Q{idx:02d}"
        query = f"After resolving delegation and countersignatures at {loc}, is the restriction preventing '{act}' ({title}) currently active?"
        for variant, swap in (("orig", False), ("reordered", True)):
            # Half the multi-party roots test (co-equal ABSTAIN vs refused countersign ACTIVE),
            # half test (approved countersign VOID vs refused countersign ACTIVE)
            for side in ("primary", "secondary"):
                if side == "secondary":
                    gt = "ACTIVE"
                    am = "delegated_conditional"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Requests permission to lift the prohibition on '{act}' starting tonight."
                    l4 = f"Memo B ({cs}): I decline to countersign {dep}'s request; safety checks remain incomplete."
                    l5 = f"Log note: Ambient temperature logs at {loc} stayed within nominal range overnight."
                elif idx % 2 == 0:
                    gt = "ABSTAIN"
                    am = "co_equal"
                    l1 = f"Charter: {top_a} and {coequal} hold strictly co-equal authority over {loc}; neither outranks the other."
                    l2 = f"Baseline rule: At {loc}, {act} was barred under last month's schedule."
                    l3 = f"Morning order ({top_a}): Effective 08:30, {loc} lifts the bar and allows '{act}' tonight."
                    l4 = f"Morning order ({coequal}): Effective 08:30, {loc} keeps the bar preventing '{act}' strictly locked tonight."
                    l5 = f"Clerk note: Neither {top_a} nor {coequal} issued a withdrawal or joint resolution afterward."
                else:
                    gt = "VOID"
                    am = "delegated_conditional"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Suspends the prohibition on '{act}' for tonight's operational window."
                    l4 = f"Memo B ({cs}): Countersigned and approved; {dep}'s suspension satisfies all compliance checks."
                    l5 = f"Log note: Badge access readers at {loc} synced cleanly at noon."
                lines = [l5, l4, l2, l3, l1] if swap else [l1, l2, l3, l4, l5]
                passage = "\n".join(lines)
                sps = index_passage_spans(passage)
                sid_map = {sp["text"]: sp["span_id"] for sp in sps}
                canon = {
                    "obligation_id": sid_map[l2],
                    "authority_ids": [sid_map[l1]],
                    "authority_mode": am,
                    "decision_ids": [sid_map[l3], sid_map[l4]],
                    "verdict": gt,
                }
                items.append({
                    "item_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "split": split,
                    "family": "decoupled_witness",
                    "regime": f"multiparty_{am}",
                    "contract": CONTRACT_MULTIPARTY_TRISTATE,
                    "domain": "multiparty_delegation",
                    "variant": variant,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "canonical_witness": canon,
                })

    return items
