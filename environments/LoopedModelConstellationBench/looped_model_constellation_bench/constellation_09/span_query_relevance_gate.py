"""Pure stdlib, zero-oracle Tier-0.5 proof-sufficiency & contested-authority gate (CONSTELLATION-09).

Fixes the two remaining structural gaps exposed by CONSTELLATION-08 & MECHANISM-06:
  1. `span_query_relevance_gate` (catches wrong-pact citations like C08 Dory's N1_rewrite
     `['S2', 'S5', 'S9']` where the cited spans describe a DECOY pact/tableau instead of the
     queried prohibition — ZERO oracle, reads ONLY `pivot_query` + re-materialized spans!).
  2. `detect_contested_authority` (adopted conceptually from MECHANISM-06/07: flags simultaneous
     Countermand+Affirmation deadlocks on the same Pact/Decree ID, dual-ledger sworn+impeached
     standing conflicts on the same actor, or competing reconciliation notes -> emits exact
     verbatim char-span proof + SHA-256 and forces `ABSTAIN` instead of silent guessing!).
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

_TABLEAU_VAR_RE = re.compile(r"variant\s*\(([A-Z])\)\s+at\s+Tableau\s+([IVXLCDM]+)", re.IGNORECASE)
_SCENE_VAR_RE = re.compile(r"staging\s+([A-Za-z]+)\s+in\s+the\s+([A-Za-z]+)\s+scene", re.IGNORECASE)
_EPISODE_CASE_RE = re.compile(r"(Case-\d+)\s+in\s+Episode\s+(\d+)", re.IGNORECASE)
_PACT_NUM_RE = re.compile(r"\b(Pact|Decree|Clause)\s*#\s*(\d+)\b", re.IGNORECASE)

_STATUS_CUES: tuple[str, ...] = (
    "repeal",
    "revok",
    "countermand",
    "affirm",
    "remains in full force",
    "stays binding",
    "binding",
    "null and void",
    "zero authority",
    "impeach",
    "perjur",
    "sworn",
    "concur",
    "corroborat",
    "does not fire",
    "vacated",
    "rescind",
    "deadlock",
    "standing conflict",
)

_CONTESTED_QUALIFIERS: tuple[str, ...] = (
    "simultaneously revoked",
    "entries deadlock",
    "no reconciliation",
    "without reconciliation",
    "unresolved standing conflict",
    "simultaneously listed as sworn and impeached",
    "no tie-break seal",
    "suspended pending appeal",
    "acting on behalf of",
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_query_targets(pivot_query: str) -> list[dict[str, str]]:
    """Extract normalized `(encounter, option)` anchor tokens from `pivot_query` (zero oracle)."""
    targets: list[dict[str, str]] = []
    for var, tab in _TABLEAU_VAR_RE.findall(pivot_query):
        targets.append({"kind": "tableau", "option": var.upper(), "loc": tab.upper()})
    for var, sc in _SCENE_VAR_RE.findall(pivot_query):
        targets.append({"kind": "scene", "option": var.lower(), "loc": sc.lower()})
    for case_tok, ep in _EPISODE_CASE_RE.findall(pivot_query):
        targets.append({"kind": "episode", "option": case_tok.lower(), "loc": ep})
    return targets


def _text_mentions_target(text_low: str, tgt: Mapping[str, str]) -> bool:
    if tgt["kind"] == "tableau":
        opt = tgt["option"].lower()
        loc = tgt["loc"].lower()
        return (f"tableau {loc}" in text_low) and (f"({opt})" in text_low or f"variant {opt}" in text_low)
    if tgt["kind"] == "scene":
        return (f"{tgt['loc']} scene" in text_low) and (tgt["option"] in text_low)
    if tgt["kind"] == "episode":
        return (f"episode {tgt['loc']}" in text_low) and (tgt["option"] in text_low)
    return False


def detect_contested_authority(passage: str) -> dict[str, Any]:
    """Zero-oracle structural check for genuine authority deadlocks / dual-ledger conflicts."""
    spans_found: list[dict[str, Any]] = []
    lines = passage.splitlines(keepends=True)
    pos = 0

    pact_revoked: dict[str, tuple[int, int, str]] = {}
    pact_affirmed: dict[str, tuple[int, int, str]] = {}
    sworn_actors: dict[str, tuple[int, int, str]] = {}
    impeached_actors: dict[str, tuple[int, int, str]] = {}

    for raw_ln in lines:
        clean = raw_ln.rstrip("\r\n")
        lead = len(clean) - len(clean.lstrip())
        txt = clean.strip()
        s_i = pos + lead
        e_i = s_i + len(txt)
        pos += len(raw_ln)
        if not txt:
            continue
        low = txt.lower()

        # 1. Direct deadlock / competing-entry qualifier
        if any(q in low for q in _CONTESTED_QUALIFIERS):
            spans_found.append({
                "reason": "explicit_deadlock_qualifier",
                "char_span": [s_i, e_i],
                "content_sha256": _sha256(txt),
                "text": txt,
            })

        # 2. Same Pact/Decree simultaneously Countermanded/Revoked AND Affirmed
        is_rev = any(w in low for w in ("countermand", "is revoked", "hereby revoked", "repealed in full", "hereby repealed"))
        is_aff = any(w in low for w in ("affirmation", "remains in full force", "stays binding", "reaffirmed"))
        for kind, num in _PACT_NUM_RE.findall(txt):
            pid = f"{kind.lower()}#{num}"
            if is_rev:
                pact_revoked[pid] = (s_i, e_i, txt)
            if is_aff:
                pact_affirmed[pid] = (s_i, e_i, txt)

        # 3. Same actor listed as BOTH Sworn Authority AND Impeached Perjurer
        if "sworn authority" in low:
            m = re.search(r"sworn authority[^:]*:\s*([^.(;\n]+)", txt, re.IGNORECASE)
            if m:
                actor = re.sub(r"\s+", " ", m.group(1).strip().lower()).rstrip(".")
                if actor and len(actor) >= 3:
                    sworn_actors[actor] = (s_i, e_i, txt)
        if "impeached perjurer" in low:
            m = re.search(r"impeached perjurer[^:]*:\s*([^.(;\n]+)", txt, re.IGNORECASE)
            if m:
                actor = re.sub(r"\s+", " ", m.group(1).strip().lower()).rstrip(".")
                if actor and len(actor) >= 3:
                    impeached_actors[actor] = (s_i, e_i, txt)

    for pid in sorted(set(pact_revoked) & set(pact_affirmed)):
        for s_i, e_i, txt in (pact_revoked[pid], pact_affirmed[pid]):
            spans_found.append({
                "reason": f"simultaneous_revoke_and_affirm:{pid}",
                "char_span": [s_i, e_i],
                "content_sha256": _sha256(txt),
                "text": txt,
            })
    for actor in sorted(set(sworn_actors) & set(impeached_actors)):
        for s_i, e_i, txt in (sworn_actors[actor], impeached_actors[actor]):
            spans_found.append({
                "reason": f"dual_ledger_standing_conflict:{actor}",
                "char_span": [s_i, e_i],
                "content_sha256": _sha256(txt),
                "text": txt,
            })

    return {
        "contested": len(spans_found) > 0,
        "n_conflicts": len(spans_found),
        "conflict_spans": spans_found,
        "recommended_status": "ABSTAIN" if spans_found else None,
    }


def audit_cited_span_sufficiency(
    passage: str,
    pivot_query: str,
    verified_stage1: Mapping[str, Any],
) -> dict[str, Any]:
    """Zero-oracle check verifying whether cited spans actually cover the queried rule + status."""
    resolved = list(verified_stage1.get("resolved_spans", []))
    joined_low = " ".join(str(sp["text"]).lower() for sp in resolved)
    targets = extract_query_targets(pivot_query)

    # Check direct mention of query targets inside cited spans (source & target)
    matched_targets = sum(1 for tgt in targets if _text_mentions_target(joined_low, tgt))
    target_coverage = (matched_targets / len(targets)) if targets else 1.0
    # Indirect protocol pacts link Pact -> Enforcement via quoted protocol name (e.g. 'Shadow Rubric')
    cited_protos = set(re.findall(r"'([^']{3,40})'", joined_low))
    proto_linked = False
    pact_nums = set(re.findall(r"\bpact\s*#\s*(\d+)\b", joined_low))
    if cited_protos and pact_nums:
        # Check whether the passage actually contains a countermand/affirmation for one of the cited pacts
        pass_low = passage.lower()
        proto_linked = any(
            (f"pact #{pn}" in ln and any(c in ln for c in ("countermand", "affirmation", "revoked", "remains in full force")))
            for pn in pact_nums
            for ln in [sp["text"].lower() for sp in resolved]
        )

    # For N1 multi-line protocol passages: check pact-ID consistency between Enforcement line(s) and Act-4 line(s)!
    # A classic wrong-pact citation cites Pact #12 + Enforcement for Tableau III (which belongs to Pact #11!) + Countermand for Pact #12.
    pact_mismatch = False
    if targets and len(resolved) >= 2:
        # Find pact(s) triggered by query's source target in the FULL passage (zero oracle: reads passage text!)
        src_tgt = targets[0]
        src_pact_ids: set[str] = set()
        for ln in passage.splitlines():
            ll = ln.lower()
            if "triggers" in ll and _text_mentions_target(ll, src_tgt):
                for _, pn in _PACT_NUM_RE.findall(ln):
                    src_pact_ids.add(pn)
        if src_pact_ids:
            # Verify cited spans include the Act 4 status line of `src_pact_ids`, NOT exclusively a decoy pact!
            cited_status_pacts: set[str] = set()
            for sp in resolved:
                sl = str(sp["text"]).lower()
                if any(c in sl for c in ("countermand", "affirmation", "is revoked", "remains in full force")):
                    for _, pn in _PACT_NUM_RE.findall(str(sp["text"])):
                        cited_status_pacts.add(pn)
            if cited_status_pacts and not (cited_status_pacts & src_pact_ids):
                pact_mismatch = True

    has_status_cue = any(cue in joined_low for cue in _STATUS_CUES)
    accepted = bool(verified_stage1.get("accepted", False))
    sufficient = bool(accepted and has_status_cue and (not pact_mismatch) and (matched_targets >= 1 or proto_linked or not targets))

    # Deterministic proof-quality score (purely zero-oracle; used ONLY to break ties between accepted proofs!)
    score = 0
    if accepted:
        score += 4
    if not pact_mismatch:
        score += 3
    if has_status_cue:
        score += 2
    score += matched_targets
    if proto_linked:
        score += 1

    return {
        "accepted": accepted,
        "has_status_cue": has_status_cue,
        "n_query_targets": len(targets),
        "matched_query_targets": matched_targets,
        "target_coverage": round(target_coverage, 4),
        "proto_linked_status": proto_linked,
        "pact_mismatch_detected": pact_mismatch,
        "sufficient": sufficient,
        "proof_quality_score": score,
    }
