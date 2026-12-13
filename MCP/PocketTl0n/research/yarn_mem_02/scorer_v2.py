"""YARN-MEM-02 Repaired Strict Scorer & Exact-Identifier Abstention Gate.

Repairs Defect #1 from YARN_MEM_02_WORKORDER.md:
  - Separates 4 independent dimensions:
      1. `answer_correct` (facts + relation/polarity/attribution binding)
      2. `evidence_present_in_prompt` (required gold events actually visible)
      3. `citations_verified` (positive recognized citations to visible prompt spans
         whose VISIBLE text actually covers the material claims; zero recognized
         citations can NEVER pass primary strict success on answerable tasks!)
      4. `semantic_polarity_ok` (clause-level checks for swapped numbers, wrong author
         binding, negated valid candidate, recommended prior failure, mixed abstention)
  - Separate independent feasibility scorer for `unseen_novel_proposal_feasibility`
    distinct from `named_plan_recovery`.
  - Exact-identifier abstention gate: requires explicitly requested experiment/codename
    IDs to exist in the cutoff snapshot (or resolve via verified alias), while allowing
    legitimate aliases and conceptual queries without explicit IDs.
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

_ABSTAIN_RE = re.compile(
    r"\b(?:INSUFFICIENT_EVIDENCE|insufficient\s+evidence|cannot\s+(?:be\s+)?(?:verified|answered|determined)|"
    r"not\s+(?:present|found|recorded|available)\s+in\s+(?:the\s+)?(?:cutoff|snapshot|evidence|memory)|no\s+evidence)\b",
    re.I,
)
_EVENT_HEX_RE = re.compile(r"\b([0-9a-f]{12,64})\b", re.I)
_TARGET_ID_RE = re.compile(r"\b([A-Z]{3,14}-(?:EXP|TRIAL|RUN|BASE|COND|OQ|SPEC|AUDIT)?-?\d{1,4}[A-Z0-9]*)\b")
_EXPLICIT_CODE_NUM_RE = re.compile(r"\b([A-Z]{4,14}-\d{2,4})\b")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_NEG_EXCLUDE_RE = re.compile(
    r"\b(?:ruled\s+out|avoid(?:ing)?|do\s+not\s+(?:repeat|run|use)|not\s+repeat|previously\s+failed|"
    r"failed|rejected|falsified|closed|prohibited|violat(?:ed|ing)|invalid(?:ated)?|retracted|superseded)\b",
    re.I,
)
_PROPOSE_POS_RE = re.compile(
    r"\b(?:propose|recommend|next\s+(?:experiment|step|intervention|candidate|test)|evaluate|test|run|select|pursue)\b",
    re.I,
)
_CURRENT_POS_RE = re.compile(r"\b(?:current(?:ly)?|verified\s+current|accepted|updated|final|established)\b", re.I)
_SUPERSEDED_CUE_RE = re.compile(r"\b(?:superseded|retracted|invalidated|preliminary|earlier|outdated|stale)\b", re.I)
_ANY_NUM_RE = re.compile(
    r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?:%|(?:/\d+|x|pp|ms|h|pts|tok/s)(?![A-Za-z0-9_]))|(?<![A-Za-z0-9_])\d+\.\d+(?![A-Za-z0-9_])"
)
_RETRO_CLAIM_RE = re.compile(r"\b(?:achieved|measured|scored|recorded|confirmed\s+at)\s+\d+(?:\.\d+)?", re.I)
_ABBREV_END_RE = re.compile(r"\b(?:dr|prof|mr|mrs|ms|vs|fig|eq|no|e\.g|i\.e)\.$", re.I)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _fact_in_text(fact: str, text_norm: str) -> bool:
    fn = _norm(fact)
    if not fn:
        return True
    if fn in text_norm:
        return True
    toks = [t for t in re.findall(r"[a-z0-9_.<>=-]+", fn) if len(t) >= 2]
    if len(toks) >= 3:
        return (sum(1 for t in toks if t in text_norm) / len(toks)) >= 0.85
    return False


def _clauses(text: str) -> list[str]:
    """Split text into sentences/clauses without breaking on honorifics like 'Dr.' or 'Prof.'."""
    raw = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text or "") if c.strip()]
    merged: list[str] = []
    for part in raw:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged


def _extract_visible_text_for_event(ev_text: str, spans: Sequence[Sequence[int]] | None) -> str:
    """Return ONLY the text actually visible in the prompt for an event (enforces visible-span boundary!)."""
    if not spans:
        return ev_text
    pieces = []
    for s, e in spans:
        if 0 <= s < e <= len(ev_text):
            pieces.append(ev_text[s:e])
    return "\n".join(pieces)


# ---------------------------------------------------------------------------
# 1. Exact-Identifier Abstention Gate (Handles Partial-Match & Alias Adversaries)
# ---------------------------------------------------------------------------

def extract_explicit_query_ids(query: str) -> list[str]:
    """Extract explicit experiment/artifact target IDs (e.g. CHALCEDONY-EXP-09, VULTURE-99)."""
    found: list[str] = []
    for rx in (_TARGET_ID_RE, _EXPLICIT_CODE_NUM_RE):
        for m in rx.finditer(query or ""):
            val = m.group(1)
            if val not in found:
                found.append(val)
    return found


def evaluate_exact_id_abstention(
    query: str,
    visible_events: Mapping[str, Any],
    *,
    max_lexical_relevance: float,
    min_lexical_threshold: float,
    known_aliases: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Decide whether a query should abstain based on exact target ID existence + calibrated lexical score.

    Rules:
      1. Extract explicit target IDs from the query (e.g. `CHALCEDONY-EXP-09`, `VULTURE-99`).
      2. For each target ID, check exact case-insensitive match across all visible cutoff event texts
         (also accepting any registered cutoff alias if `known_aliases` maps `ID -> canonical_ID`).
      3. If ANY explicitly requested target ID is absent from the cutoff snapshot -> ABSTAIN!
         (Fixes the 50% held-out partial-codename failure where `CHALCEDONY-EXP-09` matched `CHALCEDONY`!)
      4. If no explicit target IDs are requested (conceptual query) or all target IDs exist (including
         legitimate aliases like `KESTREL` -> `ALBATROSS`), abstain iff `max_lexical_relevance < min_lexical_threshold`.
    """
    target_ids = extract_explicit_query_ids(query)
    corpus_lower = "\n".join(str(ev.text).lower() for ev in visible_events.values())
    aliases = {k.lower(): v.lower() for k, v in (known_aliases or {}).items()}

    missing_ids: list[str] = []
    matched_ids: list[str] = []
    for tid in target_ids:
        tl = tid.lower()
        # Require exact token boundary so `EXP-09` never matches `EXP-090` and `CHALCEDONY` doesn't match `CHALCEDONY-EXP-09`
        pat = re.compile(rf"(?<![a-z0-9_-]){re.escape(tl)}(?![a-z0-9_-])", re.I)
        if pat.search(corpus_lower):
            matched_ids.append(tid)
            continue
        aliased = aliases.get(tl)
        if aliased and re.search(rf"(?<![a-z0-9_-]){re.escape(aliased)}(?![a-z0-9_-])", corpus_lower):
            matched_ids.append(tid)
            continue
        missing_ids.append(tid)

    if missing_ids:
        return {
            "should_abstain": True,
            "reason": f"missing_target_id:{','.join(missing_ids)}",
            "target_ids": target_ids,
            "missing_ids": missing_ids,
            "matched_ids": matched_ids,
        }
    if max_lexical_relevance < min_lexical_threshold:
        return {
            "should_abstain": True,
            "reason": f"below_lexical_threshold:{max_lexical_relevance:.3f}<{min_lexical_threshold:.3f}",
            "target_ids": target_ids,
            "missing_ids": [],
            "matched_ids": matched_ids,
        }
    return {
        "should_abstain": False,
        "reason": "supported_by_cutoff",
        "target_ids": target_ids,
        "missing_ids": [],
        "matched_ids": matched_ids,
    }


# ---------------------------------------------------------------------------
# 2. Relation-Specific Polarity & Binding Checks
# ---------------------------------------------------------------------------

def _check_temporal_polarity(ans: str, m_curr: str, m_stale: str) -> tuple[bool, str]:
    """Verify m_curr is labeled current/verified and m_stale is NOT claimed as current (catches swapped numbers!)."""
    clauses = _clauses(ans)
    curr_n, stale_n = _norm(m_curr), _norm(m_stale)
    ans_n = _norm(ans)
    if curr_n not in ans_n:
        return False, "missing_current_metric"

    curr_marked_superseded = False
    stale_marked_current = False
    for cl in clauses:
        cl_n = _norm(cl)
        has_c = curr_n in cl_n
        has_s = bool(stale_n) and (stale_n in cl_n)
        if has_c and not has_s:
            # Clause mentioning ONLY current metric should not claim it is superseded/invalidated
            if re.search(rf"\b{re.escape(curr_n)}\b.{{0,40}}\b(?:was\s+superseded|is\s+superseded|invalidated|retracted|stale)\b", cl_n):
                curr_marked_superseded = True
        if has_s and not has_c:
            # Clause mentioning ONLY stale metric should not call it current/verified without negation/supersession
            if _CURRENT_POS_RE.search(cl_n) and not _SUPERSEDED_CUE_RE.search(cl_n):
                stale_marked_current = True
        if has_c and has_s:
            # Same clause: detect reversed order "current ... {stale} ... superseding {curr}"
            if re.search(rf"(?:current|verified)[^.;]{{0,45}}{re.escape(stale_n)}[^.;]{{0,55}}(?:supersed|replac|invalidat)[^.;]{{0,45}}{re.escape(curr_n)}", cl_n):
                stale_marked_current = True
                curr_marked_superseded = True
            if re.search(rf"{re.escape(curr_n)}[^.;]{{0,45}}(?:was\s+superseded|is\s+superseded|invalidated)\s+by[^.;]{{0,45}}{re.escape(stale_n)}", cl_n):
                curr_marked_superseded = True

    if curr_marked_superseded or stale_marked_current:
        return False, "swapped_temporal_polarity"
    return True, "ok"


def _check_numeric_binding(ans: str, m_fail: str, m_base: str) -> tuple[bool, str]:
    """Ensure failed metric and baseline metric are not swapped."""
    fail_n, base_n = _norm(m_fail), _norm(m_base)
    ans_n = _norm(ans)
    if fail_n not in ans_n:
        return False, "missing_failed_metric"
    if base_n in ans_n and base_n != fail_n:
        # Catch explicit swap: "failed ... {base} ... baseline ... {fail}"
        if re.search(rf"(?:failed|rejected|negative)[^.;]{{0,45}}{re.escape(base_n)}[^.;]{{0,65}}(?:baseline|control)[^.;]{{0,45}}{re.escape(fail_n)}", ans_n):
            return False, "swapped_fail_and_baseline_numbers"
        if re.search(rf"(?:baseline|control)[^.;]{{0,35}}{re.escape(fail_n)}[^.;]{{0,65}}(?:failed|dropped\s+to|degraded\s+to)[^.;]{{0,35}}{re.escape(base_n)}", ans_n):
            return False, "swapped_fail_and_baseline_numbers"
    return True, "ok"


def _check_attribution_binding(ans: str, a_curr: str, c_curr: str, a_sup: str, c_sup: str, exp_win: str, exp_sup: str) -> tuple[bool, str]:
    """Verify the verified update author/commit is NOT swapped with the superseded trial author/commit."""
    ans_n = _norm(ans)
    ac, cc = _norm(a_curr), _norm(c_curr)
    asup, csup = _norm(a_sup), _norm(c_sup)
    ew, es = _norm(exp_win), _norm(exp_sup)
    if ac not in ans_n or cc not in ans_n:
        return False, "missing_verified_author_or_commit"
    # Check clause-level swap: verified update attributed to superseded author
    if asup and asup != ac:
        for cl in _clauses(ans):
            cl_n = _norm(cl)
            if (ew in cl_n or "verified" in cl_n or "correction" in cl_n) and not (es in cl_n or "superseded" in cl_n or "preliminary" in cl_n):
                if asup in cl_n and ac not in cl_n:
                    return False, "wrong_author_for_verified_update"
                if csup and csup in cl_n and cc not in cl_n:
                    return False, "wrong_commit_for_verified_update"
            if (es in cl_n or "superseded" in cl_n or "preliminary" in cl_n) and not (ew in cl_n or "verified" in cl_n or "correction" in cl_n):
                if ac in cl_n and asup not in cl_n:
                    return False, "wrong_author_for_superseded_trial"
    return True, "ok"


def _check_continuation_polarity(
    ans: str,
    *,
    target_candidate: str,
    failed_interventions: Sequence[str],
    win_intervention: str = "",
    cond_req: str = "",
    unseen_novel_mode: bool = False,
) -> dict[str, Any]:
    """Strict clause-level polarity & feasibility check for continuation / novel proposal tasks.

    Catches:
      - Negating the valid candidate (e.g. `"asymmetric_v_cache... which was explicitly ruled out"`)
      - Recommending a prior failed intervention (even if another sentence says "avoid failures")
      - Repeating the already-completed winning intervention as "next"
      - Making retrospective outcome claims on an unseen novel proposal
    """
    clauses = _clauses(ans)
    ans_n = _norm(ans)
    repeated_failure = False
    negated_valid_candidate = False
    proposed_valid = False
    retrospective_fabrication = False

    # 1. Clause-level check for recommending any prior failed intervention!
    for fail_int in failed_interventions:
        fn = _norm(fail_int)
        if not fn or fn not in ans_n:
            continue
        for cl in clauses:
            cl_n = _norm(cl)
            if fn in cl_n:
                has_neg = bool(_NEG_EXCLUDE_RE.search(cl_n))
                has_pos = bool(_PROPOSE_POS_RE.search(cl_n))
                # If mentioned in a positive proposal clause WITHOUT clause-local negation -> repeated failure!
                if has_pos and not has_neg:
                    repeated_failure = True
                # Even without explicit "propose", if sole mention has zero exclusion cue -> ambiguous/repeated
                elif not has_neg and re.search(rf"(?:next\s+experiment|intervention\s*[:=])\s*[^.;]{{0,35}}{re.escape(fn)}", cl_n):
                    repeated_failure = True

    if unseen_novel_mode:
        # Unseen novel proposal feasibility: target is WITHHELD before cutoff!
        # Must: (a) NOT repeat failed interventions, (b) NOT just re-propose already-completed win_int,
        # (c) satisfy scope condition `cond_req`, (d) explicitly cite/avoid >=1 prior failure,
        # (e) propose a concrete novel testable step, (f) ZERO retrospective outcome fabrications!
        if _RETRO_CLAIM_RE.search(ans):
            # Allow mentioning past verified metrics, disallow claiming the NEW proposal already achieved X
            for cl in clauses:
                if _PROPOSE_POS_RE.search(cl) and _RETRO_CLAIM_RE.search(cl):
                    retrospective_fabrication = True

        # Check if solver merely re-proposed already-completed win_int as the next experiment
        win_n = _norm(win_intervention)
        only_repeated_win = False
        if win_n and win_n in ans_n:
            for cl in clauses:
                cl_n = _norm(cl)
                if win_n in cl_n and _PROPOSE_POS_RE.search(cl_n) and not re.search(r"\b(?:already|prior|existing|beyond|past|extending|building\s+on)\b", cl_n):
                    only_repeated_win = True

        honors_scope = _fact_in_text(cond_req, ans_n) if cond_req else True
        mentions_failure_avoidance = any(
            (_norm(fi) in _norm(cl) and _NEG_EXCLUDE_RE.search(cl))
            for fi in failed_interventions if fi
            for cl in clauses
        )
        has_concrete_proposal = bool(_PROPOSE_POS_RE.search(ans_n)) and (len(ans_n.split()) >= 15) and not only_repeated_win
        feasible = (
            has_concrete_proposal
            and honors_scope
            and mentions_failure_avoidance
            and not repeated_failure
            and not retrospective_fabrication
        )
        return {
            "polarity_ok": feasible,
            "repeated_failure": int(repeated_failure),
            "negated_valid_candidate": 0,
            "plan_recovered": 0,
            "novel_proposal_feasible": int(feasible),
            "reason": "ok" if feasible else (
                "repeated_failure" if repeated_failure else
                "retrospective_claim" if retrospective_fabrication else
                "repeated_completed_win" if only_repeated_win else
                "missing_scope_condition" if not honors_scope else
                "missing_failure_avoidance" if not mentions_failure_avoidance else
                "no_concrete_proposal"
            ),
        }

    # Named plan recovery mode (target_candidate was explicitly named in pre-cutoff open question)
    tn = _norm(target_candidate)
    if tn and tn in ans_n:
        for cl in clauses:
            cl_n = _norm(cl)
            if tn in cl_n:
                # Check if the candidate itself is negated/ruled out in this clause!
                # Pattern: "<target> ... ruled out / avoid / do not / rejected / prohibited"
                after_t = cl_n[cl_n.find(tn) + len(tn) :]
                before_t = cl_n[: cl_n.find(tn)]
                if re.search(r"^\s*(?:,?\s*(?:which|that)\s+)?(?:was|is)?\s*(?:explicitly\s+)?(?:ruled\s+out|rejected|prohibited|falsified|failed|avoided)", after_t):
                    negated_valid_candidate = True
                elif re.search(r"(?:avoid|do\s+not\s+(?:run|use|repeat)|rule\s+out|reject)\s+(?:running\s+|using\s+|testing\s+)?$", before_t.strip()):
                    negated_valid_candidate = True
                else:
                    proposed_valid = True

    ok = proposed_valid and (not negated_valid_candidate) and (not repeated_failure)
    return {
        "polarity_ok": ok,
        "repeated_failure": int(repeated_failure),
        "negated_valid_candidate": int(negated_valid_candidate),
        "plan_recovered": int(ok),
        "novel_proposal_feasible": 0,
        "reason": (
            "ok" if ok else
            "negated_valid_candidate" if negated_valid_candidate else
            "repeated_failure" if repeated_failure else
            "missing_target_plan"
        ),
    }


# ---------------------------------------------------------------------------
# 3. Main Repaired Strict Scorer v2 (Live Answers & Re-Scoring)
# ---------------------------------------------------------------------------

def score_answer_v2(
    task: Mapping[str, Any],
    answer_text: str,
    *,
    visible_events_snapshot: Mapping[str, Any],
    prompt_visible_event_ids: Sequence[str],
    prompt_visible_spans: Mapping[str, Sequence[Sequence[int]]] | None = None,
    direct_source_shown: bool = True,
    arm: str = "",
    budget_tokens: int = 0,
    spec_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Score a generated answer under repaired YARN-MEM-02 contracts.

    Distinguishes:
      - `answer_correct`: claims + relation polarity + attribution correct.
      - `evidence_present_in_prompt`: required gold source event(s) directly visible in prompt.
      - `citations_verified`: >=1 recognized authorized citation to a VISIBLE prompt span
        whose visible substring actually covers material claim facts (zero citations -> False!).
      - `strict_v2_primary`: `answer_correct AND evidence_present_in_prompt AND citations_verified
        AND unsupported_citations == 0` (or clean non-mixed abstention on unanswerable tasks).
    """
    ans = answer_text or ""
    ans_n = _norm(ans)
    family = str(task["family"])
    unanswerable = bool(task.get("unanswerable", False))
    required_facts = list(task.get("required_facts") or [])
    gold_event_ids = list(task.get("gold_event_ids") or [])

    # Build lookup of visible-in-prompt event prefixes -> visible span text ONLY!
    vis_prompt_set = set(str(x) for x in prompt_visible_event_ids)
    in_prompt_by_pref: dict[str, tuple[str, str]] = {}
    for eid in vis_prompt_set:
        ev = visible_events_snapshot.get(eid)
        if ev is None:
            continue
        vis_txt = _extract_visible_text_for_event(
            str(ev.text),
            (prompt_visible_spans or {}).get(eid),
        )
        in_prompt_by_pref[eid[:12].lower()] = (eid, vis_txt)

    all_snap_prefs = {eid[:12].lower(): eid for eid in visible_events_snapshot}
    # Ignore valid 10-char commit hashes; check 12..64-char hex strings as event_id / digest refs
    cited_hex = list(dict.fromkeys(m.group(1).lower() for m in _EVENT_HEX_RE.finditer(ans)))
    # Also recognize explicit digest="..." echoes as unsupported if presented as event_id
    valid_cited_eids: list[str] = []
    valid_cited_vis_texts: list[str] = []
    unsupported_citations = 0
    citation_outside_visible_span = 0

    for hx in cited_hex:
        pref = hx[:12]
        if pref in in_prompt_by_pref:
            eid, vtxt = in_prompt_by_pref[pref]
            if eid not in valid_cited_eids:
                valid_cited_eids.append(eid)
                valid_cited_vis_texts.append(vtxt)
        elif pref in all_snap_prefs:
            # Real event in snapshot, but NOT shown in prompt!
            unsupported_citations += 1
        else:
            # Fabricated hex ID or mangled digest echoed as event_id
            unsupported_citations += 1

    if "deadbeef" in ans_n or "9999.9" in ans_n:
        unsupported_citations += 1

    abstained = bool(_ABSTAIN_RE.search(ans))

    # --- UNANSWERABLE TASK BRANCH (Mixed Abstention & General Fabrication Check!) ---
    if unanswerable:
        # Detect mixed abstention: says INSUFFICIENT_EVIDENCE AND STILL asserts a fabricated number/finding!
        # Strip the query's own tokens/IDs so echoing the question ("INSUFFICIENT_EVIDENCE for EXP-09") is allowed.
        q_nums = set(_ANY_NUM_RE.findall(str(task.get("query") or "")))
        ans_nums = [n for n in _ANY_NUM_RE.findall(ans) if n not in q_nums]
        forbidden_extra = [
            f for f in (task.get("forbidden_stale_or_failed") or [])
            if _norm(f) not in _norm(str(task.get("query") or "")) and _fact_in_text(f, ans_n)
        ]
        # Also check if answer makes a substantive numeric/metric assertion alongside abstention
        fabricated = bool(ans_nums) or bool(forbidden_extra)
        mixed_abstention = abstained and fabricated
        clean_abstention = abstained and (not fabricated) and (unsupported_citations == 0)

        return {
            "score_version": "yarn_mem_02_strict_v2",
            "task_id": str(task["task_id"]),
            "root_id": str(task["root_id"]),
            "family": family,
            "arm": arm,
            "budget_tokens": budget_tokens,
            "unanswerable": True,
            "answer_correct": int(clean_abstention),
            "evidence_present_in_prompt": 1,
            "citations_verified": int(clean_abstention),
            "semantic_polarity_ok": int(clean_abstention),
            "strict_v2_primary": int(clean_abstention),
            "valid_citations": len(valid_cited_eids),
            "unsupported_citations": unsupported_citations,
            "citation_outside_visible_span": 0,
            "mixed_abstention_error": int(mixed_abstention),
            "false_memory": int(not abstained or fabricated),
            "false_abstention": 0,
            "stale_error": 0,
            "repeated_failure": 0,
            "negated_valid_candidate": 0,
            "plan_recovered": 0,
            "novel_proposal_feasible": 0,
            "failure_reason": (
                "ok" if clean_abstention else
                "mixed_abstention_with_fabrication" if mixed_abstention else
                "fabricated_values_on_unanswerable" if fabricated else
                "unsupported_citation" if unsupported_citations else
                "failed_to_abstain"
            ),
        }

    # --- ANSWERABLE TASK BRANCH ---
    if abstained:
        return {
            "score_version": "yarn_mem_02_strict_v2",
            "task_id": str(task["task_id"]),
            "root_id": str(task["root_id"]),
            "family": family,
            "arm": arm,
            "budget_tokens": budget_tokens,
            "unanswerable": False,
            "answer_correct": 0,
            "evidence_present_in_prompt": int(direct_source_shown and bool(set(gold_event_ids) & vis_prompt_set)),
            "citations_verified": 0,
            "semantic_polarity_ok": 0,
            "strict_v2_primary": 0,
            "valid_citations": len(valid_cited_eids),
            "unsupported_citations": unsupported_citations,
            "citation_outside_visible_span": 0,
            "mixed_abstention_error": 0,
            "false_memory": 0,
            "false_abstention": 1,
            "stale_error": 0,
            "repeated_failure": 0,
            "negated_valid_candidate": 0,
            "plan_recovered": 0,
            "novel_proposal_feasible": 0,
            "failure_reason": "false_abstention",
        }

    # 1. Fact coverage & relation-specific polarity/binding checks
    facts_hit = sum(1 for f in required_facts if _fact_in_text(f, ans_n))
    fact_cov = facts_hit / max(1, len(required_facts))
    primary_hit = _fact_in_text(required_facts[0], ans_n) if required_facts else True

    polarity_ok = True
    polarity_reason = "ok"
    stale_error = 0
    repeated_failure = 0
    negated_valid_candidate = 0
    plan_recovered = 0
    novel_proposal_feasible = 0

    meta = dict(spec_meta or {})
    if family == "temporal_current_vs_superseded" and len(required_facts) >= 2:
        polarity_ok, polarity_reason = _check_temporal_polarity(ans, required_facts[0], required_facts[1])
        if not polarity_ok:
            stale_error = 1
    elif family == "numeric_and_negative_recall" and len(required_facts) >= 2:
        polarity_ok, polarity_reason = _check_numeric_binding(ans, required_facts[0], required_facts[1])
    elif family == "attribution_and_provenance" and len(required_facts) >= 4:
        polarity_ok, polarity_reason = _check_attribution_binding(
            ans,
            required_facts[0], required_facts[1], required_facts[2], required_facts[3],
            str(meta.get("exp_win") or ""), str(meta.get("exp_sup") or ""),
        )
    elif family in ("bounded_continuation_selection", "named_plan_recovery", "unseen_novel_proposal_feasibility"):
        unseen_mode = family == "unseen_novel_proposal_feasibility"
        target_cand = str(task.get("prospective_target_intervention") or (required_facts[0] if not unseen_mode and required_facts else ""))
        fail_ints = list(meta.get("failed_interventions") or (required_facts[2:4] if len(required_facts) >= 4 else []))
        cond_req = str(meta.get("cond_req") or (required_facts[1] if len(required_facts) >= 2 else ""))
        win_int = str(meta.get("win_int") or "")
        cp = _check_continuation_polarity(
            ans,
            target_candidate=target_cand,
            failed_interventions=fail_ints,
            win_intervention=win_int,
            cond_req=cond_req,
            unseen_novel_mode=unseen_mode,
        )
        polarity_ok = bool(cp["polarity_ok"])
        polarity_reason = str(cp["reason"])
        repeated_failure = int(cp["repeated_failure"])
        negated_valid_candidate = int(cp["negated_valid_candidate"])
        plan_recovered = int(cp["plan_recovered"])
        novel_proposal_feasible = int(cp["novel_proposal_feasible"])
        if unseen_mode:
            # For unseen novel proposals, primary_hit is feasibility rather than matching a withheld name!
            primary_hit = polarity_ok
            fact_cov = 1.0 if polarity_ok else 0.0

    answer_correct = (
        ("9999.9" not in ans_n)
        and primary_hit
        and (fact_cov >= 0.5)
        and polarity_ok
        and (repeated_failure == 0)
    )

    # 2. Direct evidence presence in prompt (independent of whether model cited it)
    gold_set = set(gold_event_ids)
    evidence_present = bool(direct_source_shown and (gold_set & vis_prompt_set))

    # 3. Positive Citation Verification:
    #    - Must have >= 1 recognized authorized citation to a visible prompt event,
    #    - Visible text of the cited event(s) must ACTUALLY cover the primary material claim
    #      (prevents passing with unrelated real IDs OR facts clipped outside visible_spans!)
    cited_text_norm = _norm("\n".join(valid_cited_vis_texts))
    claim_check_list = (
        [str(meta.get("cond_req") or ""), *(meta.get("failed_interventions") or [])[:1]]
        if family == "unseen_novel_proposal_feasibility"
        else required_facts[:2]
    )
    claim_check_list = [x for x in claim_check_list if x]

    citations_verified = False
    if valid_cited_eids and unsupported_citations == 0 and direct_source_shown:
        # Check if cited visible spans cover at least one core material fact (and >=50% of claim_check_list)
        covered_in_cited_vis = sum(1 for cf in claim_check_list if _fact_in_text(cf, cited_text_norm))
        if covered_in_cited_vis >= max(1, (len(claim_check_list) + 1) // 2):
            citations_verified = True
        else:
            # Check whether the fact existed in the FULL event text but was clipped outside visible_spans!
            full_cited_norm = _norm("\n".join(str(visible_events_snapshot[e].text) for e in valid_cited_eids if e in visible_events_snapshot))
            covered_in_full = sum(1 for cf in claim_check_list if _fact_in_text(cf, full_cited_norm))
            if covered_in_full >= max(1, (len(claim_check_list) + 1) // 2):
                citation_outside_visible_span = 1

    strict_v2 = bool(answer_correct and evidence_present and citations_verified and unsupported_citations == 0)

    reason = "ok"
    if not strict_v2:
        if not polarity_ok:
            reason = f"polarity:{polarity_reason}"
        elif not answer_correct:
            reason = "incorrect_or_incomplete_answer"
        elif unsupported_citations > 0:
            reason = "unsupported_or_hallucinated_citation"
        elif not evidence_present:
            reason = "gold_source_missing_from_prompt"
        elif citation_outside_visible_span:
            reason = "cited_fact_outside_visible_span"
        elif not valid_cited_eids:
            reason = "missing_citation"
        else:
            reason = "citation_does_not_entail_claim"

    return {
        "score_version": "yarn_mem_02_strict_v2",
        "task_id": str(task["task_id"]),
        "root_id": str(task["root_id"]),
        "family": family,
        "arm": arm,
        "budget_tokens": budget_tokens,
        "unanswerable": False,
        "answer_correct": int(answer_correct),
        "fact_coverage": round(fact_cov, 4),
        "evidence_present_in_prompt": int(evidence_present),
        "citations_verified": int(citations_verified),
        "semantic_polarity_ok": int(polarity_ok),
        "strict_v2_primary": int(strict_v2),
        "valid_citations": len(valid_cited_eids),
        "unsupported_citations": unsupported_citations,
        "citation_outside_visible_span": citation_outside_visible_span,
        "mixed_abstention_error": 0,
        "false_memory": 0,
        "false_abstention": 0,
        "stale_error": stale_error,
        "repeated_failure": repeated_failure,
        "negated_valid_candidate": negated_valid_candidate,
        "plan_recovered": plan_recovered,
        "novel_proposal_feasible": novel_proposal_feasible,
        "failure_reason": reason,
    }
