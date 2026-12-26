"""Pure stdlib, zero-oracle typed obligation/authority witness verifier (CONSTELLATION-13).

Replaces C12's two brittle genre-coupled verifier bugs:
  1. Stagecraft-only `_STATUS_CUES` legal-verb requirement inside `audit_cited_span_sufficiency`
     (which falsely vetoed 88/88 valid citations on unfamiliar clinical/aviation/zoning/maritime/
     semantic-bait/multi-hop prose).
  2. Rigid fixed `k_nb = 4 if len(spans) >= 6 else 3` citation cap (which falsely vetoed valid
     4-hop proofs inside 5-span multi-hop passages).

Replaces both with a typed, independently checkable witness DAG:
  {
    "obligation_id": "S#" | null,
    "authority_ids": ["S#", ...],
    "authority_mode": "sole" | "delegated_conditional" | "co_equal" | "missing",
    "decision_ids": ["S#", ...],
    "verdict": "ACTIVE" | "VOID" | "ABSTAIN"
  }

Every check is strictly zero-oracle (reads ONLY `passage`, `spans`, `pivot_query`, and `raw_output`)
and checks structural properties rather than genre-specific legal verbs:
  - Closed-vocabulary span-ID JSON schema & exact UTF-8 char-slice SHA-256 re-materialization.
  - Role-bounded minimal support budget + strict anti-dump-all (`len(E) < len(spans)` for `>=4` spans),
    permitting 4-span proofs in 5-span passages while blocking 5/5 dump-all spam.
  - Obligation grounding against query anchor tokens (Stagecraft target anchors when present, OR
    domain-general quoted target phrases + capitalized entities + rare query content stems).
  - Authority-to-decision actor graph connectivity (rejects disconnected noise citations and rejects
    citing only an explicitly unauthorized/rumor actor as the deciding authority).
  - Anti-Goodhart passage-level multi-party integrity (independent scan detects conditional delegation
    requiring a countersigning actor, AND detects unresolved co-equal conflicting orders requiring
    `ABSTAIN` even if the model falsely claims `authority_mode="sole"`).
  - Unambiguous contradiction guard only (Stagecraft explicit voiding spans claimed `ACTIVE`, or
    verified unresolved co-equal conflict claimed `ACTIVE`/`VOID`). Never vetoes unseen open-domain
    decision verbs!
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from ..constellation_07.span_id_verifier import (
    _VOIDING_CUES,
    _normalize_id,
    verify_span_id_citation,
)
from ..constellation_09.span_query_relevance_gate import (
    _PACT_NUM_RE,
    _text_mentions_target,
    audit_cited_span_sufficiency,
    extract_query_targets,
)

VALID_AUTHORITY_MODES: frozenset[str] = frozenset(
    {"sole", "delegated_conditional", "co_equal", "missing"}
)
VALID_VERDICTS: frozenset[str] = frozenset({"ACTIVE", "VOID", "ABSTAIN"})

_TITLE_PREFIX = (
    r"(?:Dr\.?|Chief|Master|Lead|Director|Dir\.?|Co-Director|Co-Dir\.?|Co-Chair|Chair|Co-VP|VP|"
    r"Co-Chief|Deputy|Auditor|Manager|Supervisor|Officer|Controller|Foreman|Warden|Pilot|"
    r"Official|Dispatcher|Captain|Capt\.?|Supt\.?|Superintendent|Pharmacist|Engineer|"
    r"Hydrologist|Commander|Cmdr\.?|Inspector|Counsel|Clerk|Analyst|Trainee|Intern|Resident|"
    r"Fellow|Apprentice|Developer|Broker|Agent|Spotter|Driver|Temp|Tech|Contractor|Manager|"
    r"Planner|Privacy|Safety|Range|Risk|QA|SRE|Biosafety|Pathology|Building|Zoning|Port|"
    r"Harbor|Flight|Structural|Control|Yard|Operations|Ops|Lab|Fab|Dam|Rail|Pharmacy|"
    r"Cleanroom|Shift|Duty|Senior|Acting|Regional|Station|Site|Yard|Section|Unit|Head)"
)
_ACTOR_RE = re.compile(
    rf"\b((?:{_TITLE_PREFIX}\s+){{0,3}}[A-Z][a-z]{{1,20}}(?:-[A-Z][a-z]{{1,15}})?)\b"
)
_PAREN_ACTOR_RE = re.compile(r"\(([^()]{2,45})\)\s*:")
_NON_ACTOR_WORDS: frozenset[str] = frozenset(
    {
        "charter", "baseline", "memo", "morning", "order", "evening", "afternoon", "routine",
        "log", "note", "notes", "clerk", "signing", "authority", "roster", "shift", "briefing",
        "historical", "updated", "operational", "directive", "decision", "warehouse", "coffee",
        "break", "visitor", "ledger", "unverified", "chatter", "effective", "rule", "rules",
        "tonight", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
        "january", "february", "march", "april", "may", "june", "july", "august", "september",
        "october", "november", "december", "only", "after", "under", "despite", "although",
        "even", "though", "while", "some", "word", "rumors", "posted", "spring", "earlier",
        "old", "last", "next", "this", "that", "here", "there", "none", "neither", "both",
        "every", "all", "utc", "usd", "hepa", "mel", "stat", "edta", "atis", "hvac", "lng",
        "dba", "led", "leds", "mph", "block", "parcel", "gate", "runway", "berth", "channel",
        "buoy", "core", "lab", "wing", "studio", "row", "pier", "campus", "roof", "span",
        "chamber", "portal", "vault", "cluster", "cryo", "bay", "feeder", "desk", "dish",
        "site", "track", "line", "ward", "dock", "tank", "pump", "gate", "valve", "room",
        "north", "south", "east", "west", "alpha", "beta", "gamma", "delta", "upper", "lower",
        "tableau", "scene", "episode", "pact", "decree", "clause", "case", "prohibition",
        "restriction", "exemption", "variance", "waiver", "exception", "proposal", "request",
        "act", "witness", "testimony", "hearing", "trial", "archive", "sealed", "record",
        "sworn", "impeached", "perjurer", "draft", "ticket", "badge", "panel", "valve",
        "steam", "boiler", "sensor", "relay", "alarm", "signal", "switch", "gauge", "meter",
        "basin", "dam", "crest", "sluice", "spindle", "wafer", "cleanroom", "pharmacy",
        "hospital", "rail", "depot", "yard", "freight", "locomotive", "cabinet", "hood",
        "vial", "batch", "lot", "dose", "tray", "rack", "cart", "tug", "crane", "drone",
        "bridge", "tunnel", "kiln", "bus", "substation", "satellite", "trader", "engineers",
        "operators", "technicians", "crews", "staff", "researchers", "assistants", "drivers",
        "only", "still", "must", "keeps", "lifts", "bars", "lets", "permits", "allows",
        "denied", "refused", "granted", "cleared", "waived", "approved", "declined", "blocked",
        "kept", "vetoed", "upheld", "dropped", "lifted", "relaxed", "overruled", "rejected",
        "enforced", "locked", "active", "void", "abstain", "false", "true", "yes", "no",
        "english", "elizabethan", "court", "guild", "folio", "ledger", "notice", "report",
        "summary", "status", "audit", "compliance", "safety", "quality", "security", "facilities",
        "management", "engineering", "accounting", "dispatch", "control", "section", "district",
        "avenue", "street", "road", "pad", "slip", "tower", "bridge", "tunnel", "plant", "hall",
        "depot", "station", "sector", "zone", "level", "floor", "tier", "area", "deck", "pier",
        "annex", "bench", "hood", "bay", "cell", "unit", "port", "harbor", "orbit", "range",
        "morning", "evening", "noon", "midnight", "dusk", "dawn", "today", "tomorrow", "yesterday",
        "staging", "enacting", "selecting", "quarantine", "isolation", "transit", "export",
        "temp", "ambient", "cold", "hot", "dry", "wet", "main", "aux", "auxiliary", "backup",
        "prime", "primary", "secondary", "manual", "auto", "automated", "remote", "local",
        "solo", "dual", "single", "double", "triple", "public", "private", "external", "internal",
        "fresh", "stale", "legacy", "obsolete", "archived", "laminated", "posted", "spare",
        "routine", "regular", "special", "temporary", "permanent", "final", "initial", "full",
    }
)
_TITLE_STOP: frozenset[str] = frozenset(
    {
        "dr", "chief", "master", "lead", "director", "dir", "co", "chair", "vp", "deputy",
        "auditor", "manager", "supervisor", "officer", "controller", "foreman", "warden",
        "pilot", "official", "dispatcher", "captain", "capt", "supt", "superintendent",
        "pharmacist", "engineer", "hydrologist", "commander", "cmdr", "inspector", "counsel",
        "clerk", "analyst", "trainee", "intern", "resident", "fellow", "apprentice",
        "developer", "broker", "agent", "spotter", "driver", "temp", "tech", "contractor",
        "planner", "privacy", "safety", "range", "risk", "qa", "sre", "biosafety", "pathology",
        "building", "zoning", "port", "harbor", "flight", "structural", "control", "yard",
        "operations", "ops", "lab", "fab", "dam", "rail", "pharmacy", "cleanroom", "shift",
        "duty", "senior", "acting", "regional", "station", "site", "section", "unit", "head",
        "potter", "attending", "clinical", "medical", "nursing", "operations", "marine",
        "electrical", "civil", "systems", "network", "security", "quality", "compliance",
        "risk", "treasury", "flight", "range", "mission", "ground", "traffic", "signal",
    }
)
_QUERY_STOPWORDS: frozenset[str] = frozenset(
    {
        "under", "rules", "rule", "tonight", "currently", "active", "enforced", "in", "effect",
        "prohibition", "prohibiting", "restriction", "restricting", "preventing", "against",
        "whether", "does", "after", "resolving", "delegation", "countersignatures",
        "countersignature", "standing", "authority", "policy", "today", "tomorrow", "still",
        "about", "that", "this", "with", "from", "into", "over", "without", "within", "before",
        "during", "when", "where", "which", "what", "should", "would", "could", "have", "been",
        "being", "strictly", "lawfully", "cannot", "may", "must", "only", "also", "then",
        "than", "very", "more", "most", "some", "such", "there", "their", "they", "them",
    }
)
_TOK_RE = re.compile(r"[a-z0-9][a-z0-9\-']{1,}")
_QUOTED_RE = re.compile(r"'([^']{4,140})'|\"([^\"]{4,140})\"")
_POS_AUTH_MARKERS = (
    "alone holds", "sole authority", "sets safety rules", "sets the rules", "holds final",
    "final operational say", "final say", "holds ultimate", "exclusively decides",
    "solely authorized", "only ", "sworn authority", "governing authority", "decides rules",
    "controls rules", "controls safety", "holds binding", "has final authority",
    "has sole sign-off", "holds sign-off",
)
_NEG_AUTH_MARKERS = (
    "may not alter", "may not change", "may not override", "cannot alter", "cannot change",
    "cannot waive", "carries no weight", "zero sign-off", "no sign-off", "no authority",
    "zero authority", "without authority", "not authorized", "lacks authority", "lacks standing",
    "impeached perjurer", "non-authoritative", "has no say", "advisory only", "no rule-making",
    "no operational say", "cannot authorize", "cannot lift",
)
_COEQUAL_MARKERS = (
    "co-equal", "coequal", "equal authority", "equal standing", "same rank",
    "neither outranks", "equal say", "jointly and equally", "share equal",
    "identical authority", "peer authority",
)
_DELEG_MARKERS = (
    "delegates", "delegated", "empowers", "authorizes", "assigns daily", "transfers routine",
    "may act on behalf",
)
_COND_GATE_MARKERS = (
    "only if", "only when", "only with", "only after", "provided that", "subject to",
    "requires written", "requires countersign", "countersigns", "countersign", "co-signs",
    "co-sign", "cosign", "second approval", "joint sign-off", "written concurrence",
    "must concur", "must approve", "must sign off", "signs off alongside",
)
_RESOLUTION_MARKERS = (
    "withdrew", "withdrawal", "reconciled", "reconciliation", "joint resolution",
    "resolved by", "tie-break", "tiebreak", "superseded by joint", "agreed jointly",
    "issued a joint", "arbitrated", "settled the conflict", "vacated the earlier order",
)
_NEGATION_PREFIX = (
    "neither", "no ", "never", "without", "not ", "did not", "failed to", "lacks", "lacking",
    "absent", "pending", "unresolved",
)

# High-precision order-polarity cues used STRICTLY for co-equal opposite-order conflict verification
# (NEVER used as a mandatory requirement for accepting single-authority open-domain citations!).
_ORDER_LIFT_CUES = (
    "lifts the bar", "lifts the ban", "lifts the hold", "lifts the restriction",
    "lift the bar", "allows ", "permits ", "waives ", "clears ", "greenlights ",
    "authorizes ", "suspends the prohibition", "suspends the ban", "drops the hold",
    "exempts ", "repeals ", "revokes ", "cancels ", "opens ",
)
_ORDER_KEEP_CUES = (
    "keeps the bar", "keeps the ban", "keeps the hold", "keeps the restriction",
    "keep the bar", "strictly locked", "stays locked", "remains prohibited",
    "remains barred", "remains enforced", "prohibits ", "bars ", "blocks ",
    "forbids ", "halts ", "denies ", "refuses ", "maintains the ban",
    "maintains the hold", "maintains the bar", "upholds ", "keeps ", "retained ",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canon_actor_key(raw: str) -> str | None:
    toks = [t.strip(".-").lower() for t in re.split(r"[\s]+", raw.strip()) if t.strip(".-")]
    if not toks:
        return None
    # Strip trailing possessive
    last = re.sub(r"'s$", "", toks[-1])
    if len(last) < 2 or not last.isalpha():
        return None
    if last in _NON_ACTOR_WORDS or last in _TITLE_STOP:
        return None
    return last


def _extract_actors_in_text(text: str) -> set[str]:
    found: set[str] = set()
    # Parenthetical speaker attributions e.g. `Memo A (Deputy Ellis):` or `Morning order (Chair Morgan):`
    for m in _PAREN_ACTOR_RE.findall(text):
        for cand in _ACTOR_RE.findall(m):
            k = _canon_actor_key(cand)
            if k:
                found.add(k)
    # Leading speaker names after header colon e.g. `Charter: Dr. Sen ...` or `Operational decision: Dr. Sen ...`
    for cand in _ACTOR_RE.findall(text):
        parts = cand.split()
        # Reject single ordinary sentence-initial capitalized words unless preceded by a title or lowercase context
        if len(parts) == 1:
            word = parts[0]
            k = _canon_actor_key(word)
            if not k:
                continue
            # Check whether this word appears with a non-sentence-start boundary or possessive/speaker verb
            if re.search(rf"(?<=[a-z,;:()]\s){re.escape(word)}\b", text) or re.search(
                rf"\b{re.escape(word)}'s\b", text
            ):
                found.add(k)
        else:
            k = _canon_actor_key(cand)
            if k:
                found.add(k)
    return found


def _split_clauses(text: str) -> list[str]:
    return [
        c.strip()
        for c in re.split(
            r"(?<!\bDr)(?<!\bDir)(?<!\bCapt)(?<!\bSupt)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bSt)(?<!\bJr)(?<!\bSr)[;.]\s+",
            text,
        )
        if c.strip()
    ]


def _has_non_negated_marker(text_low: str, markers: Sequence[str]) -> bool:
    for m in markers:
        idx = text_low.find(m)
        if idx == -1:
            continue
        # Inspect the enclosing clause/sentence prefix (handles arbitrary actor-name lengths in "Neither X nor Y issued...")
        clause_start = max(text_low.rfind(sep, 0, idx) for sep in (":", ";", "."))
        prefix = text_low[clause_start + 1 : idx]
        if any(neg in prefix for neg in _NEGATION_PREFIX):
            continue
        return True
    return False


def _order_polarity(text_low: str) -> str | None:
    """High-precision polarity classifier strictly for co-equal dual-order checks."""
    # Strip header prefix before first colon so `Morning order (Chair A): ...` focuses on directive body
    body = text_low.split(":", 1)[1] if ":" in text_low else text_low
    has_lift = any(c in body for c in _ORDER_LIFT_CUES)
    has_keep = any(c in body for c in _ORDER_KEEP_CUES)
    if has_lift and not has_keep:
        return "LIFT"
    if has_keep and not has_lift:
        return "KEEP"
    return None


def _extract_conditional_roles(clause_text: str) -> tuple[set[str], set[str], set[str]]:
    """Extract (principal, delegate, required_gate) actors from a conditional delegation clause."""
    low = clause_text.lower()
    split_idx = -1
    for m in _COND_GATE_MARKERS:
        i = low.find(m)
        if i != -1 and (split_idx == -1 or i < split_idx):
            split_idx = i
    if split_idx == -1:
        return set(), set(), set()
    head = clause_text[:split_idx]
    tail = clause_text[split_idx:]
    gate_actors = _extract_actors_in_text(tail)

    # Split head at `to ` after delegates/empowers/authorizes when present
    m_to = re.search(r"\b(?:delegates|delegated|empowers|authorizes|assigns)\b[^,;:]{0,60}\bto\s+([^,;:.]+)", head, re.IGNORECASE)
    if m_to:
        principal = _extract_actors_in_text(head[: m_to.start(1)])
        delegate = _extract_actors_in_text(m_to.group(1))
    else:
        principal = set()
        delegate = _extract_actors_in_text(head)
    # Disjointness cleanup: gate actor should stay in gate_actors unless also explicitly delegated
    principal -= gate_actors
    delegate -= gate_actors
    return principal, delegate, gate_actors


def analyze_passage_authority_graph(spans: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build zero-oracle actor/authority/delegation/conflict graph from passage spans."""
    span_actors: dict[str, set[str]] = {}
    authorized_actors: set[str] = set()
    unauthorized_actors: set[str] = set()
    authority_span_ids: list[str] = []
    coequal_groups: list[tuple[str, set[str]]] = []
    delegations: list[dict[str, Any]] = []
    resolution_span_ids: list[str] = []

    for sp in spans:
        sid = str(sp["span_id"])
        txt = str(sp["text"])
        low = txt.lower()
        actors = _extract_actors_in_text(txt)
        span_actors[sid] = actors

        # Check affirmative resolution/withdrawal span across whole passage
        if _has_non_negated_marker(low, _RESOLUTION_MARKERS) and actors:
            resolution_span_ids.append(sid)

        clauses = _split_clauses(txt)
        span_is_auth = False
        for cl in clauses:
            cl_low = cl.lower()
            cl_actors = _extract_actors_in_text(cl)
            if any(m in cl_low for m in _COEQUAL_MARKERS) and len(cl_actors) >= 2:
                coequal_groups.append((sid, cl_actors))
                authorized_actors |= cl_actors
                span_is_auth = True
                continue
            if any(m in cl_low for m in _DELEG_MARKERS) and any(m in cl_low for m in _COND_GATE_MARKERS):
                prin, deleg, gate = _extract_conditional_roles(cl)
                if gate:
                    delegations.append(
                        {
                            "span_id": sid,
                            "principal": prin,
                            "delegate": deleg,
                            "gate": gate,
                            "all_actors": prin | deleg | gate,
                        }
                    )
                    authorized_actors |= prin | deleg | gate
                    span_is_auth = True
                    continue
            if any(m in cl_low for m in _NEG_AUTH_MARKERS):
                unauthorized_actors |= cl_actors
                span_is_auth = True
                continue
            if any(m in cl_low for m in _POS_AUTH_MARKERS) and cl_actors:
                authorized_actors |= cl_actors
                span_is_auth = True

        if span_is_auth:
            authority_span_ids.append(sid)

    # Disambiguate: an actor explicitly listed as positive/delegated/coequal is NOT unauthorized-only
    unauthorized_only = unauthorized_actors - authorized_actors

    # Check if co-equal actors issued opposing directive spans with zero affirmative resolution
    unresolved_coequal: list[dict[str, Any]] = []
    for auth_sid, eq_actors in coequal_groups:
        # Exclude the charter span and pure clerk/log notes without directive markers
        actor_orders: dict[str, list[tuple[str, str | None]]] = {}
        for sp in spans:
            sid = str(sp["span_id"])
            if sid == auth_sid:
                continue
            txt = str(sp["text"])
            low = txt.lower()
            if low.startswith(("clerk note", "log note", "routine log", "baseline rule")):
                continue
            # Match speaker via parenthetical header first (exact!), else unique eq_actor mention
            m_par = _PAREN_ACTOR_RE.search(txt)
            sp_eq: set[str] = set()
            if m_par:
                sp_eq = _extract_actors_in_text(m_par.group(1)) & eq_actors
            if not sp_eq:
                sp_eq = span_actors[sid] & eq_actors
            if len(sp_eq) == 1:
                act = next(iter(sp_eq))
                pol = _order_polarity(low)
                if pol is not None:
                    actor_orders.setdefault(act, []).append((sid, pol))
        # Check pair of distinct co-equal actors with opposite polarities
        acts = sorted(actor_orders)
        conflict_pairs: list[tuple[str, str, str, str]] = []
        for i in range(len(acts)):
            for j in range(i + 1, len(acts)):
                a1, a2 = acts[i], acts[j]
                for s1, p1 in actor_orders[a1]:
                    for s2, p2 in actor_orders[a2]:
                        if s1 != s2 and p1 is not None and p2 is not None and p1 != p2:
                            conflict_pairs.append((s1, p1, s2, p2))
        if conflict_pairs:
            # Verify no affirmative resolution span involves eq_actors (or post-order reconciliation)
            has_res = any(bool(span_actors[rs] & eq_actors) or rs for rs in resolution_span_ids)
            if not has_res:
                unresolved_coequal.append(
                    {
                        "authority_span_id": auth_sid,
                        "actors": sorted(eq_actors),
                        "conflict_pairs": conflict_pairs,
                        "order_span_ids": sorted({s for s1, _, s2, _ in conflict_pairs for s in (s1, s2)}),
                    }
                )

    if unresolved_coequal:
        detected_mode = "co_equal"
    elif delegations:
        detected_mode = "delegated_conditional"
    elif coequal_groups:
        detected_mode = "co_equal"
    elif authorized_actors:
        detected_mode = "sole"
    else:
        detected_mode = "missing"

    return {
        "detected_mode": detected_mode,
        "span_actors": span_actors,
        "authorized_actors": authorized_actors,
        "unauthorized_only_actors": unauthorized_only,
        "authority_span_ids": authority_span_ids,
        "coequal_groups": coequal_groups,
        "delegations": delegations,
        "resolution_span_ids": resolution_span_ids,
        "unresolved_coequal": unresolved_coequal,
    }


def extract_query_anchor_profile(pivot_query: str) -> dict[str, Any]:
    """Domain-general query anchors (Stagecraft targets when present + quoted phrases + content stems)."""
    st_targets = extract_query_targets(pivot_query)
    quoted_phrases = [a or b for a, b in _QUOTED_RE.findall(pivot_query)]
    quoted_toks: set[str] = set()
    for ph in quoted_phrases:
        for t in _TOK_RE.findall(ph.lower()):
            if len(t) >= 3 and t not in _QUERY_STOPWORDS:
                quoted_toks.add(t)
    # Capitalized location / ID anchors in query (e.g. `Lab 2`, `Parcel 112-E`, `Vault 2`, `Bay C`, `Wing D`)
    code_anchors = {
        m.lower()
        for m in re.findall(
            r"\b[A-Z][A-Za-z0-9\-]*\s+\d+[A-Za-z\-]*\b|\b[A-Z][a-z]+\s+[A-Z]\b|\b[A-Z]{2,}\d+[A-Z0-9\-]*\b|\b\d+[A-Za-z\-]*\b",
            pivot_query,
        )
        if len(m) >= 2
    }
    all_toks = {
        t
        for t in _TOK_RE.findall(pivot_query.lower())
        if len(t) >= 4 and t not in _QUERY_STOPWORDS
    }
    core_toks = quoted_toks if quoted_toks else all_toks
    return {
        "stagecraft_targets": st_targets,
        "quoted_phrases": quoted_phrases,
        "quoted_tokens": quoted_toks,
        "code_anchors": code_anchors,
        "content_tokens": all_toks,
        "core_tokens": core_toks,
    }


def _check_stem_overlap(text_low: str, q_tokens: set[str]) -> int:
    t_toks = set(_TOK_RE.findall(text_low))
    hits = 0
    for qt in q_tokens:
        if qt in t_toks:
            hits += 1
        elif len(qt) >= 5 and any(tt.startswith(qt[:5]) or qt.startswith(tt[:5]) for tt in t_toks if len(tt) >= 5):
            hits += 1
    return hits


def parse_typed_witness_json(raw: str) -> dict[str, Any] | None:
    """Strictly parse a single typed obligation/authority witness JSON object."""
    if not isinstance(raw, str):
        return None
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Find JSON object matching balanced braces (robust even if preceded/followed by newline)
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
    if not isinstance(obj, dict):
        return None
    req_keys = ("obligation_id", "authority_ids", "authority_mode", "decision_ids", "verdict")
    if any(k not in obj for k in req_keys):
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
        "obligation_id": ob,
        "authority_ids": obj["authority_ids"],
        "authority_mode": am,
        "decision_ids": obj["decision_ids"],
        "verdict": vd,
    }


def _resolve_id_list(
    raw_list: Sequence[Any],
    spans_by_id: Mapping[str, Mapping[str, Any]],
) -> tuple[list[str], list[str]]:
    seen: set[str] = set()
    valid: list[str] = []
    invalid: list[str] = []
    for item in raw_list:
        norm = _normalize_id(item)
        if norm is not None and norm in spans_by_id:
            if norm not in seen:
                seen.add(norm)
                valid.append(norm)
        else:
            invalid.append(str(item))
    return valid, invalid


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def verify_typed_obligation_authority_witness(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    pivot_query: str,
    raw_output: str,
) -> dict[str, Any]:
    """Independently verify a typed obligation/authority witness against passage & query (ZERO ORACLE)."""
    spans_by_id = {str(sp["span_id"]): sp for sp in spans}
    n_total = len(spans)
    parsed = parse_typed_witness_json(raw_output)
    if parsed is None:
        res = {
            "json_valid": False,
            "predicted_status": "ABSTAIN",
            "witness": None,
            "valid_evidence_ids": [],
            "invalid_evidence_ids": [],
            "resolved_spans": [],
            "support_budget_check": {"n_unique_spans": 0, "n_total_spans": n_total, "not_dump_all": False, "role_bounded_ok": False},
            "obligation_check": {"obligation_grounded_in_query": False, "query_overlap_count": 0, "stagecraft_pact_mismatch": False},
            "authority_check": {"passage_authority_mode": "unknown", "claimed_authority_mode": None, "actor_connectivity_ok": False, "unauthorized_actor_only": False, "missing_countersign_actor": False, "unresolved_coequal_requires_abstain": False},
            "polarity_check": {"unambiguous_self_contradiction": False},
            "checks": {"schema_valid": False},
            "accepted": False,
            "reject_reason": "invalid_typed_witness_json",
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

    # Deduplicated support set E = obligation ∪ authority ∪ decision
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
        resolved.append(
            {
                "span_id": sid,
                "char_span": [cs[0], cs[1]],
                "content_sha256": sp["content_sha256"],
                "text": txt,
            }
        )

    # 1. Schema & closed ID checks
    missing_ok = (am == "missing" and verdict == "ABSTAIN" and ob_id is None and len(union_ids) >= 0)
    ids_present_ok = missing_ok or (ob_id is not None and len(auth_ids) >= 1 and len(dec_ids) >= 1)
    all_ids_valid = (len(invalid_ids) == 0) and ids_present_ok

    # 2. Role-bounded minimal support budget (NO fixed k=3 cap; permits 4-span proofs in 5-span passages!)
    not_dump_all = True if missing_ok else (len(union_ids) > 0 and (n_total < 4 or len(union_ids) < n_total))
    max_auth_slots = 2
    max_dec_slots = 2
    role_bounded_ok = (
        len(auth_ids) <= max_auth_slots
        and len(dec_ids) <= max_dec_slots
        and len(union_ids) <= max(1, min(5, n_total - 1 if n_total >= 4 else n_total))
    ) if not missing_ok else True

    # 3. Obligation grounding check (domain-general + Stagecraft target/pact compatibility)
    qp = extract_query_anchor_profile(pivot_query)
    st_targets = qp["stagecraft_targets"]
    pact_mismatch = False
    ob_grounded = False
    overlap_cnt = 0
    if missing_ok:
        ob_grounded = True
    elif ob_id is not None:
        ob_low = spans_by_id[ob_id]["text"].lower()
        union_low = " ".join(spans_by_id[s]["text"].lower() for s in union_ids)
        if st_targets:
            # Stagecraft N1-N4: check target anchor match on obligation or union + pact consistency!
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
            # Open domain: check content/code overlap directly on `obligation_id`!
            # Fallback to union only if `ob_id` shares >=1 core/code token (catches pure log-noise `obligation_id`!)
            core_hit_ob = _check_stem_overlap(ob_low, qp["core_tokens"])
            all_hit_ob = _check_stem_overlap(ob_low, qp["content_tokens"])
            code_hit_ob = sum(1 for ca in qp["code_anchors"] if ca in ob_low)
            overlap_cnt = max(core_hit_ob, all_hit_ob)
            needed = 2 if len(qp["core_tokens"]) >= 4 else 1
            ob_grounded = (core_hit_ob >= needed) or (core_hit_ob >= 1 and code_hit_ob >= 1) or (all_hit_ob >= 2)

    # 4. Authority-to-decision actor graph & anti-Goodhart multi-party integrity
    graph = analyze_passage_authority_graph(spans)
    span_actors = graph["span_actors"]
    detected_mode = str(graph["detected_mode"])
    auth_actors = set().union(*(span_actors[s] for s in auth_ids)) if auth_ids else set()
    dec_actors = set().union(*(span_actors[s] for s in dec_ids)) if dec_ids else set()
    unauth_only = graph["unauthorized_only_actors"]

    if st_targets or missing_ok:
        # Stagecraft N1-N4 uses role/pact structure rather than modern titled-person names
        actor_conn_ok = True
        unauth_actor_only = False
        missing_cs = False
        coequal_requires_abstain = False
    else:
        # Check actor connectivity: authority spans and decision spans must share >= 1 actor
        # (When passage itself exposes zero named actors, do not falsely veto!)
        passage_has_actors = bool(graph["authorized_actors"] or any(span_actors.values()))
        if not passage_has_actors:
            actor_conn_ok = True
        elif auth_actors and dec_actors:
            actor_conn_ok = bool(auth_actors & dec_actors)
        else:
            actor_conn_ok = False

        # Reject citing ONLY an explicitly unauthorized/rumor actor inside decision_ids
        # (e.g. semantic bait rumor by Trainee Mei / Intern Cho without the authorized actor!)
        unauth_actor_only = bool(
            dec_actors
            and (dec_actors <= unauth_only)
            and bool(graph["authorized_actors"])
        )

        # Anti-Goodhart: independently enforce passage-level conditional delegation!
        # Even if model claims `authority_mode="sole"`, if passage contains a conditional
        # delegation (dep + required gate actor cs), `decision_ids` MUST include a span mentioning `cs`!
        missing_cs = False
        if graph["delegations"]:
            for delg in graph["delegations"]:
                gate_set = delg["gate"]
                auth_covers_charter = (delg["span_id"] in auth_ids) or bool(auth_actors & delg["all_actors"])
                if not auth_covers_charter:
                    missing_cs = True
                    break
                if not (dec_actors & gate_set):
                    missing_cs = True
                    break

        # Anti-Goodhart: independently enforce unresolved co-equal conflict -> MUST ABSTAIN!
        coequal_requires_abstain = False
        if graph["unresolved_coequal"]:
            if verdict != "ABSTAIN":
                coequal_requires_abstain = True
            else:
                # Also require both conflicting order spans (or both co-equal actors) in witness!
                for uq in graph["unresolved_coequal"]:
                    eq_set = set(uq["actors"])
                    if len(dec_actors & eq_set) < 2 and not (set(uq["order_span_ids"]) <= set(dec_ids)):
                        missing_cs = True

    # 5. High-precision contradiction check ONLY (NEVER requires legal-verb _STATUS_CUES!)
    unambig_contra = False
    if verdict == "ACTIVE" and st_targets and resolved:
        # Preserve Stagecraft self-contradiction guard when ALL cited spans explicitly void the rule
        unambig_contra = all(any(cue in r["text"].lower() for cue in _VOIDING_CUES) for r in resolved)
    if verdict == "ABSTAIN" and missing_ok and detected_mode != "missing":
        # Anti-Goodhart: cannot claim "missing" when passage clearly states authority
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
        "json_valid": True,
        "predicted_status": verdict,
        "witness": {
            "obligation_id": ob_id,
            "authority_ids": auth_ids,
            "authority_mode": am,
            "decision_ids": dec_ids,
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
        },
        "obligation_check": {
            "obligation_grounded_in_query": ob_grounded,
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
        "polarity_check": {
            "unambiguous_self_contradiction": unambig_contra,
        },
        "checks": checks,
        "accepted": accepted,
        "reject_reason": reject_reason,
    }
    out["witness_receipt_sha256"] = _sha256_canonical(out)
    return out


def evaluate_c12_old_gate(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    pivot_query: str,
    raw_output: str,
    *,
    max_cited_ids: int = 3,
) -> dict[str, Any]:
    """Run the exact unmodified C12 old gate (`verify_span_id_citation` + `audit_cited_span_sufficiency`)."""
    v = verify_span_id_citation(
        passage,
        spans,
        raw_output,
        enforce_no_dump_all=True,
        max_cited_ids=max_cited_ids,
    )
    a = audit_cited_span_sufficiency(passage, pivot_query, v)
    return {
        "accepted": bool(v["accepted"]),
        "sufficient": bool(a["sufficient"]),
        "gate_pass": bool(v["accepted"] and a["sufficient"]),
        "predicted_status": str(v["predicted_status"]),
        "valid_evidence_ids": list(v.get("valid_evidence_ids", [])),
        "reject_reason": (
            str(v["reject_reason"])
            if not v["accepted"]
            else ("insufficient_status_cue_or_anchor" if not a["sufficient"] else "accepted")
        ),
        "has_status_cue": bool(a["has_status_cue"]),
    }


def evaluate_c12_old_gate_on_witness_union(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    pivot_query: str,
    parsed_witness_result: Mapping[str, Any],
    *,
    max_cited_ids: int = 3,
) -> dict[str, Any]:
    """Same-output apples-to-apples old-gate check on a Mode B typed witness's flattened `evidence_ids`."""
    if not parsed_witness_result.get("json_valid", False):
        return {
            "accepted": False,
            "sufficient": False,
            "gate_pass": False,
            "predicted_status": "ABSTAIN",
            "valid_evidence_ids": [],
            "reject_reason": "invalid_json",
            "has_status_cue": False,
        }
    verdict = str(parsed_witness_result["predicted_status"])
    if verdict == "ABSTAIN":
        # Legacy C12 boolean `binding` JSON contract cannot represent ABSTAIN proofs
        return {
            "accepted": False,
            "sufficient": False,
            "gate_pass": False,
            "predicted_status": "ABSTAIN",
            "valid_evidence_ids": list(parsed_witness_result.get("valid_evidence_ids", [])),
            "reject_reason": "legacy_boolean_contract_cannot_certify_abstain",
            "has_status_cue": False,
        }
    synth = json.dumps(
        {
            "evidence_ids": list(parsed_witness_result.get("valid_evidence_ids", [])),
            "binding": (verdict == "ACTIVE"),
        }
    )
    return evaluate_c12_old_gate(passage, spans, pivot_query, synth, max_cited_ids=max_cited_ids)
