"""Claim-grounded, revision-aware audit scorer for PocketTl0n live & offline evaluations.

Pure Python standard library (zero numpy/torch dependency) so it runs identically in
local verification and stdlib-only hosted CI (``mcp-gym.yml``).

Design principles:
1. Keep **ID validity** strictly separate as a provenance metric (valid DB IDs / cited IDs,
   fabricated IDs, truncated citation fragments).
2. Decompose each generated answer into **material claims** and score each claim against
   its *specifically cited* chunk text & provenance metadata:
   - ``cited_text_support``: ``supported``, ``unsupported``, ``uncited``, ``ambiguous``, ``missing_evidence``
   - ``unrelated_cited_ids``: real corpus IDs cited on a claim they do not support
   - ``in_prompt_status``: ``in_prompt_saved``, ``in_prompt_reconstructed``,
     ``absent_from_prompt``, ``unverified_truncated_list``, ``not_in_corpus``
     (strictly NEVER marks ``absent_from_prompt`` from a truncated ``selected_ids`` list!)
   - ``support_only_in_uncited_chunk``: detects claims unsupported by their cited chunk(s)
     (or uncited) that ARE supported by another chunk present in the prompt.
3. Separately score **revision accuracy**:
   - ``correct_current``, ``historical_labeled``, ``stale_presented_as_current``,
     ``wrong_revision``, ``missing_current_revision``, ``not_applicable``, ``ambiguous``,
     ``missing_evidence``.
4. Separately score **abstention calibration**:
   - ``correct_abstention``, ``failed_to_abstain``, ``excessive_abstention``,
     ``warranted_abstention_missing_context``, ``appropriate_answer``, ``ambiguous``.
5. Mark ambiguous judgments and missing evidence explicitly; support both keyed
   deterministic fixtures and blinded review export/re-keying without strategy leakage.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

SCORER_VERSION = "ptl_audit_scorer_v1"

_FULL_CID_RE = re.compile(r"\b([0-9a-f]{64})\b", re.I)
_BRACKET_CID_RE = re.compile(r"\[(?:chunk_id\s*:\s*)?([0-9a-f]{64})\]", re.I)
_TRUNC_CID_RE = re.compile(r"\[chunk_id\s*:\s*[0-9a-f]{1,63}\s*$", re.I)
_REV_TAG_RE = re.compile(r"\[revision\s*:\s*([A-Za-z0-9_.-]{3,64})\]", re.I)
_HEX_REV_RE = re.compile(r"\b([0-9a-f]{10,40})\b", re.I)

_PURE_CITE_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*)?(?:cited\s+in\s*:?\s*)?"
    r"(?:\[(?:chunk_id\s*:\s*[0-9a-f]{64}|revision\s*:\s*[A-Za-z0-9_.-]{3,64})\]|"
    r"\[chunk_id\s*:\s*[0-9a-f]{1,63}\s*$|and|,|;|\s|\.)+$",
    re.I,
)

_ABSTENTION_PHRASES: tuple[str, ...] = (
    "insufficient_evidence",
    "insufficient evidence",
    "evidence is insufficient",
    "does not contain",
    "do not contain",
    "does not report",
    "do not report",
    "does not provide",
    "not found in the provided",
    "not found in the retrieved",
    "no evidence",
    "cannot determine",
    "cannot answer",
    "unable to determine",
)

_HISTORICAL_LABEL_RE = re.compile(
    r"\b("
    r"outdated|superseded|historical|historically|deprecated|obsolete|"
    r"prior\s+revision|older\s+revision|earlier\s+revision|previous\s+revision|"
    r"replaced\s+by|superseded\s+by|no\s+longer\s+(?:current|active|valid|used)|"
    r"formerly|was\s+later\s+replaced|archive(?:d)?\s+revision"
    r")\b",
    re.I,
)

_NEWER_LABEL_RE = re.compile(
    r"\b(newer\s+revision|superseding|superseded\s+it|current\s+revision|latest\s+revision|updated\s+revision)\b",
    re.I,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about", "above", "after", "again", "against", "also", "although", "among",
        "another", "answer", "anyway", "appears", "around", "based", "because", "been",
        "before", "being", "below", "between", "beyond", "both", "cannot", "chunk",
        "chunks", "cite", "cited", "citing", "claim", "claims", "contain", "contains",
        "context", "could", "current", "data", "describe", "described", "describes",
        "detail", "details", "document", "documents", "does", "each", "either",
        "evidence", "exact", "explicitly", "file", "files", "finding", "findings",
        "following", "found", "from", "further", "have", "having", "here", "however",
        "identifies", "identify", "including", "indicated", "indicates", "indicating",
        "info", "information", "into", "itself", "just", "list", "listed", "listing",
        "lists", "made", "make", "many", "mention", "mentioned", "mentions", "metric",
        "more", "most", "much", "must", "neither", "newer", "none", "note", "noted",
        "notes", "noting", "only", "other", "others", "outdated", "over", "particular",
        "provided", "rather", "record", "recorded", "records", "regarding", "report",
        "reported", "reporting", "reports", "repo", "repos", "repository", "repositories",
        "result", "results", "retrieved", "revision", "revisions", "same", "section",
        "sections", "several", "should", "shown", "shows", "simply", "since", "slightly",
        "some", "specific", "specifically", "state", "stated", "states", "stating",
        "still", "strictly", "such", "summarize", "summary", "superseded", "superseding",
        "than", "that", "their", "them", "then", "there", "therefore", "these", "they",
        "this", "those", "through", "thus", "under", "used", "uses", "using", "value",
        "values", "various", "verified", "very", "what", "when", "where", "whether",
        "which", "while", "whose", "will", "with", "within", "without", "would",
    }
)

_NEGATED_META_START_RE = re.compile(
    r"^(?:the\s+)?(?:retrieved\s+|provided\s+)?(?:evidence|document|section|context|chunk)\s+"
    r"(?:does\s+not|do\s+not|fails?\s+to)\s+(?:contain|report|provide|mention|state|specify|include)",
    re.I,
)


# ---------------------------------------------------------------------------
# Low-level Tokenization & Normalization Helpers
# ---------------------------------------------------------------------------

def _wire(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _strip_citations_and_md(text: str) -> str:
    s = _BRACKET_CID_RE.sub(" ", text)
    s = _FULL_CID_RE.sub(" ", s)
    s = _TRUNC_CID_RE.sub(" ", s)
    s = _REV_TAG_RE.sub(" ", s)
    s = re.sub(r"\[chunk_id\s*:\s*[0-9a-f]{4,63}", " ", s, flags=re.I)
    s = re.sub(r"\*\*|__", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _stem_lite(word: str) -> str:
    w = word.lower()
    if len(w) <= 4:
        return w
    for suf in ("ingly", "edly", "ation", "ition", "ments", "ness", "ment", "able", "ible", "ings", "ing", "ies", "ied", "ers", "est", "ion", "ity", "ous", "ive", "ed", "es", "ly", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            if suf in ("ies", "ied"):
                return w[:-3] + "y"
            return w[: -len(suf)]
    return w


def _extract_hard_tokens(claim_text: str) -> list[str]:
    """Extract high-precision factual anchors from a claim."""
    cleaned = _strip_citations_and_md(claim_text)
    anchors: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        t = tok.strip().strip(".,;:()[]{}")
        if not t or len(t) < 2:
            return
        # Skip pure 64-hex chunk IDs (already handled as citations)
        if re.fullmatch(r"[0-9a-f]{64}", t, re.I):
            return
        key = t.lower()
        if key not in seen:
            seen.add(key)
            anchors.append(t)

    # 1a. Fenced code blocks (```lang\n...\n```) -> extract identifiers & numbers
    for m in re.finditer(r"```[A-Za-z0-9_-]*\n(.*?)\n```", claim_text, re.S):
        code_body = m.group(1)
        for sub in re.findall(r"[A-Za-z_][A-Za-z0-9_'.-]{1,}|-?\d+(?:\.\d+)?", code_body):
            if sub.lower() not in _STOPWORDS and sub.lower() not in ("theorem", "lemma", "def", "import", "from", "return"):
                _add(sub)

    # 1b. Backticked code / symbol / flag literals (outside triple-backtick fences)
    no_fences = re.sub(r"```.*?```", " ", claim_text, flags=re.S)
    for m in re.finditer(r"`([^`\n]{2,96})`", no_fences):
        inner = m.group(1).strip()
        if re.fullmatch(r"[0-9a-f]{64}", inner, re.I):
            continue
        if len(inner.split()) <= 4:
            _add(inner)
        else:
            # Extract identifiers & numbers from longer code spans (e.g. Lean signatures)
            for sub in re.findall(r"[A-Za-z_][A-Za-z0-9_'.-]{2,}|-?\d+(?:\.\d+)?", inner):
                if sub.lower() not in _STOPWORDS:
                    _add(sub)

    # 2. Quoted phrases (up to 6 words)
    for m in re.finditer(r'"([^"\n]{3,64})"', cleaned):
        phrase = m.group(1).strip()
        if 1 <= len(phrase.split()) <= 6:
            _add(phrase)

    # 3. CLI flags like --world-json, --output
    for m in re.finditer(r"(?:^|[\s(])(--[a-z][a-z0-9-]{1,32})\b", cleaned, re.I):
        _add(m.group(1))

    # 4. Dates (YYYY-MM-DD) and signed/decimal/integer numbers with optional unit/percent
    for m in re.finditer(r"\b\d{4}-\d{2}-\d{2}\b", cleaned):
        _add(m.group(0))
    for m in re.finditer(r"(?<![A-Za-z0-9_-])([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)(?![A-Za-z0-9_-])", cleaned):
        num = m.group(1)
        # Skip trivial standalone list-item numbers like "1" or "2" when at very start
        if num in ("1", "2", "3", "4") and cleaned.startswith(num + " "):
            continue
        _add(num)

    # 5. Technical identifiers: snake_case, dotted names, hyphenated codes (BPD-AMM-07),
    #    CamelCase, paths with '/', arXiv IDs, revision hashes (10-40 hex chars)
    for m in re.finditer(
        r"\b(?:"
        r"arXiv:\d{4}\.\d{4,5}|"
        r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|"
        r"[A-Za-z][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]+|"
        r"[A-Z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+|"
        r"[A-Z][a-z]+[A-Z][A-Za-z0-9]+|"
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]{2,}|"
        r"[0-9a-f]{10,40}"
        r")\b",
        cleaned,
    ):
        tok = m.group(0)
        if re.fullmatch(r"[0-9a-f]{64}", tok, re.I):
            continue
        # Avoid pure English lowercase words accidentally matched as hex (e.g. "deafbeef" unlikely at len>=10)
        if re.fullmatch(r"[a-f]{10,40}", tok, re.I):
            continue
        _add(tok)

    return anchors


def _extract_content_tokens(claim_text: str) -> list[str]:
    cleaned = _strip_citations_and_md(claim_text)
    toks = re.findall(r"[A-Za-z][A-Za-z0-9_'-]{3,}", cleaned)
    out: list[str] = []
    seen: set[str] = set()
    for t in toks:
        low = t.lower().strip("'-")
        if len(low) < 4 or low in _STOPWORDS:
            continue
        if re.fullmatch(r"[0-9a-f]{10,}", low):
            continue
        st = _stem_lite(low)
        if st not in seen:
            seen.add(st)
            out.append(low)
    return out


def _chunk_haystack(chunk: Mapping[str, Any]) -> str:
    parts = [
        str(chunk.get("repo") or ""),
        str(chunk.get("source") or ""),
        str(chunk.get("revision") or ""),
        str(chunk.get("commit_sha") or ""),
        str(chunk.get("section") or ""),
        str(chunk.get("text") or ""),
    ]
    return "\n".join(parts)


def _hard_token_matches(anchor: str, haystack: str, haystack_low: str) -> bool:
    alow = anchor.lower()
    if alow in haystack_low:
        # Guard against negative sign mismatch (e.g., anchor "0.01" matching "-0.01" is ok only if positive)
        if anchor.startswith("-"):
            return alow in haystack_low
        return True

    # Leading '+' on numbers: "+0.02" matches "0.02" (not "-0.02")
    if anchor.startswith("+") and re.fullmatch(r"\+\d+(?:\.\d+)?%?", anchor):
        bare = anchor[1:]
        if re.search(rf"(?<![-\d\.]){re.escape(bare)}(?!\d)", haystack_low):
            return True

    # Comma-formatted numbers: "65,540,096" <-> "65540096"
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?", anchor):
        nocomma = anchor.replace(",", "")
        if nocomma.lower() in haystack_low:
            return True

    # Code call or path: e.g. "random.shuffle(examples)" -> check base symbol + arg
    if "(" in anchor and ")" in anchor:
        head = anchor.split("(", 1)[0].strip().lower()
        if head and head in haystack_low:
            return True

    # Quoted multi-word phrase: allow minor whitespace/punctuation differences
    if " " in anchor:
        words = [w for w in re.findall(r"[A-Za-z0-9_'-]+", alow) if len(w) >= 2]
        if words and all(w in haystack_low for w in words):
            return True

    # Revision prefix match (e.g., 8-12 char commit prefix)
    if re.fullmatch(r"[0-9a-f]{7,40}", alow):
        if alow in haystack_low:
            return True

    return False


def _content_token_matches(word: str, haystack_low: str, haystack_stems: set[str]) -> bool:
    if word in haystack_low:
        return True
    st = _stem_lite(word)
    if st in haystack_stems:
        return True
    if len(st) >= 5 and st in haystack_low:
        return True
    return False


def _build_haystack_stems(haystack_low: str) -> set[str]:
    words = re.findall(r"[a-z][a-z0-9_'-]{3,}", haystack_low)
    return {_stem_lite(w) for w in words}


# ---------------------------------------------------------------------------
# Material Claim Extraction
# ---------------------------------------------------------------------------

def _is_pure_abstention_text(text: str) -> bool:
    stripped = _strip_citations_and_md(text).strip().strip(".,;:!?*` ")
    if not stripped:
        return True
    low = stripped.lower()
    if low in ("insufficient_evidence", "insufficient evidence"):
        return True
    if len(low) <= 140 and any(p in low for p in _ABSTENTION_PHRASES):
        # Make sure it doesn't also carry specific numeric/code claims
        if not _extract_hard_tokens(text):
            return True
    return False


def _has_abstention_signal(answer: str) -> bool:
    low = answer.lower()
    return any(p in low for p in _ABSTENTION_PHRASES)


def _split_sentences_preserving_code(para: str) -> list[str]:
    """Split a paragraph into sentence-level claims without breaking code/decimal/citation brackets."""
    # Protect decimals, dotted identifiers, and abbreviations
    if "```" in para:
        # Keep fenced code blocks together as one claim unit with their intro line
        return [para.strip()]
    # Split on sentence-ending punctuation followed by whitespace + uppercase/bullet/bracket
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'\[\(*-])", para.strip())
    merged: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # If a piece is purely citations, attach it to the previous sentence
        if _PURE_CITE_LINE_RE.match(p) and merged:
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def extract_material_claims(answer: str) -> list[dict[str, Any]]:
    """Decompose a model answer into material factual claims with attached citation IDs.

    Returns a list of dicts:
      - ``claim_index``: int
      - ``text``: str (original claim span)
      - ``clean_text``: str (without citation brackets)
      - ``cited_ids``: list[str] (lowercase 64-hex chunk IDs attached to this claim)
      - ``citation_binding``: ``inline`` | ``trailing_block`` | ``paragraph_leading`` | ``uncited``
      - ``is_negative_meta_claim``: bool
      - ``explicit_revisions``: list[str]
      - ``has_truncated_citation``: bool
    """
    if not answer or not answer.strip():
        return []

    # Step 1: Split into non-empty blocks (respecting fenced code blocks)
    lines = answer.splitlines()
    blocks: list[str] = []
    buf: list[str] = []
    in_code = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("```"):
            in_code = not in_code
            buf.append(ln)
            continue
        if in_code:
            buf.append(ln)
            continue
        if not s:
            if buf:
                blocks.append("\n".join(buf).strip())
                buf = []
        elif re.match(r"^(?:[-*•]|\d+[.)])\s+", s) and buf:
            blocks.append("\n".join(buf).strip())
            buf = [ln]
        else:
            buf.append(ln)
    if buf:
        blocks.append("\n".join(buf).strip())

    # Step 2: Separate pure citation blocks from substantive blocks
    raw_items: list[dict[str, Any]] = []
    leading_header_cites: list[str] = []
    leading_header_revs: list[str] = []

    for blk in blocks:
        blk_s = blk.strip()
        if not blk_s:
            continue
        # Pure INSUFFICIENT_EVIDENCE trailer
        if blk_s.strip("*` .").lower() in ("insufficient_evidence", "insufficient evidence"):
            continue
        # Pure citation/revision block (e.g. "[chunk_id:...] [revision:...]" or "Cited in: [chunk_id:...]")
        # If it appears at the VERY TOP of the answer before any claims, save as leading_header_cites;
        # otherwise attach strictly BACKWARD (never forward to subsequent items!).
        if _PURE_CITE_LINE_RE.match(blk_s):
            cids = list(dict.fromkeys(m.lower() for m in _FULL_CID_RE.findall(blk_s)))
            revs = list(dict.fromkeys(m.lower() for m in _REV_TAG_RE.findall(blk_s)))
            has_trunc_blk = bool(_TRUNC_CID_RE.search(blk_s))
            if not raw_items:
                leading_header_cites = list(dict.fromkeys(leading_header_cites + cids))
                leading_header_revs = list(dict.fromkeys(leading_header_revs + revs))
            elif cids or revs or has_trunc_blk:
                # If this is a bullet sub-item like "* Cited in: ..." attach only to immediately preceding item
                is_sub_bullet = bool(re.match(r"^\s*[-*•]\s*cited\s+in", blk_s, re.I))
                if is_sub_bullet or any(it["cited_ids"] for it in raw_items):
                    target_items = [raw_items[-1]] if not raw_items[-1]["cited_ids"] else []
                else:
                    # Shared trailing citation footer for all preceding uncited claims
                    target_items = [it for it in raw_items if not it["cited_ids"]]
                for it in target_items:
                    if cids:
                        it["cited_ids"] = list(dict.fromkeys(it["cited_ids"] + cids))
                        it["citation_binding"] = "trailing_block"
                    if revs:
                        it["explicit_revisions"] = list(dict.fromkeys(it["explicit_revisions"] + revs))
                    if has_trunc_blk:
                        it["has_truncated_citation"] = True
            continue

        # Check for leading citation block on a paragraph (e.g. "[chunk_id:AAA] Sentence 1. Sentence 2.")
        lead_m = re.match(r"^\s*((?:\[chunk_id\s*:\s*[0-9a-f]{64}\]\s*)+)", blk_s, re.I)
        lead_cids = [m.lower() for m in _FULL_CID_RE.findall(lead_m.group(1))] if lead_m else []

        # Split paragraph into sentence-level claims unless it is a compact key-value or code block
        sents = _split_sentences_preserving_code(blk_s)
        para_cids = list(dict.fromkeys(m.lower() for m in _FULL_CID_RE.findall(blk_s)))
        # Detect cohesive single-paragraph trailing citation: no earlier sentence has inline cites,
        # and the final sentence carries citation(s) at the end of the paragraph.
        last_sent_cids = (
            list(dict.fromkeys(m.lower() for m in _FULL_CID_RE.findall(sents[-1])))
            if sents
            else []
        )
        para_trailing_cids = (
            last_sent_cids
            if (
                len(sents) >= 2
                and last_sent_cids
                and not lead_cids
                and not any(_FULL_CID_RE.search(s) for s in sents[:-1])
            )
            else []
        )

        for si, sent in enumerate(sents):
            if _is_pure_abstention_text(sent):
                continue
            scids = list(dict.fromkeys(m.lower() for m in _FULL_CID_RE.findall(sent)))
            srevs = list(dict.fromkeys(m.lower() for m in _REV_TAG_RE.findall(sent)))
            binding = "inline" if scids else "uncited"
            if not scids and lead_cids:
                # Paragraph opened with [chunk_id:...]; subsequent sentence in same paragraph
                # implicitly cites that leading chunk (so if that chunk does NOT support it,
                # the claim fails cited_text_support and triggers uncited-prompt-chunk check!).
                scids = list(dict.fromkeys(lead_cids))
                binding = "paragraph_leading"
            elif not scids and para_trailing_cids:
                # Single cohesive paragraph ending with a citation on its final sentence
                scids = list(dict.fromkeys(para_trailing_cids))
                binding = "paragraph_trailing"
            clean = _strip_citations_and_md(sent)
            if not clean or len(clean) < 4:
                continue
            # Skip bare structural headings / lead-in colons with no factual assertion
            if clean.endswith(":") and "```" not in sent:
                words_clean = clean[:-1].split()
                if len(words_clean) <= 5 and not re.search(r"\d|=", clean):
                    continue
                if len(words_clean) <= 12 and not _extract_hard_tokens(sent):
                    continue
                if re.match(r"^(?:the\s+)?(?:retrieved\s+|provided\s+)?evidence\s+contains\s+", clean, re.I):
                    continue
            # Check if a truncated citation appears at the end of this sentence
            has_trunc = bool(_TRUNC_CID_RE.search(sent))
            # Check if this is purely a negative-meta claim ("The evidence does not report X")
            # vs a compound claim ("The evidence does not report X; rather, it states Y")
            is_neg_meta = bool(_NEGATED_META_START_RE.match(clean))
            raw_items.append(
                {
                    "text": sent,
                    "clean_text": clean,
                    "cited_ids": scids,
                    "citation_binding": binding,
                    "is_negative_meta_claim": is_neg_meta,
                    "explicit_revisions": srevs,
                    "has_truncated_citation": has_trunc,
                }
            )

    # Apply standalone top-of-answer leading citation header (e.g. "[chunk_id:AAA]\n\n**Theorem:** ...")
    # ONLY if no later inline/trailing citations override those items.
    if leading_header_cites and raw_items:
        for it in raw_items:
            if not it["cited_ids"]:
                it["cited_ids"] = list(leading_header_cites)
                it["explicit_revisions"] = list(dict.fromkeys(it["explicit_revisions"] + leading_header_revs))
                it["citation_binding"] = "leading_header"

    # Re-index cleanly
    claims: list[dict[str, Any]] = []
    for idx, it in enumerate(raw_items):
        it["claim_index"] = idx
        claims.append(it)
    return claims


# ---------------------------------------------------------------------------
# Per-Claim Grounding Against Specific Cited Text & Uncited Prompt Chunks
# ---------------------------------------------------------------------------

def _affirmative_clause_for_neg_meta(clean_text: str) -> str:
    """For compound 'does not report X; rather, it states Y' claims, isolate Y if present."""
    for sep in ("; rather,", "; instead,", ", rather,", ". instead,", " rather, ", " beyond stating "):
        pos = clean_text.lower().find(sep)
        if pos != -1 and pos + len(sep) < len(clean_text) - 8:
            return clean_text[pos + len(sep) :].strip()
    return ""


def verify_claim_against_chunk(claim: Mapping[str, Any], chunk: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate whether a single corpus chunk supports a single material claim."""
    raw_text = str(claim.get("text") or "")
    clean_text = str(claim.get("clean_text") or _strip_citations_and_md(raw_text))
    is_neg = bool(claim.get("is_negative_meta_claim"))

    # If the claim is a negative meta-claim ("evidence does not report X; rather it states Y"),
    # evaluate any affirmative clause Y; if there is NO affirmative clause, check that it at least
    # refers to the right file/section/topic in the chunk, and mark carefully.
    eval_text = raw_text
    if is_neg:
        aff = _affirmative_clause_for_neg_meta(clean_text)
        if aff:
            eval_text = aff

    hard_tokens = _extract_hard_tokens(eval_text)
    content_tokens = _extract_content_tokens(eval_text)

    hay = _chunk_haystack(chunk)
    hay_low = hay.lower()
    hay_stems = _build_haystack_stems(hay_low)

    hard_matched = [t for t in hard_tokens if _hard_token_matches(t, hay, hay_low)]
    hard_missed = [t for t in hard_tokens if t not in hard_matched]
    content_matched = [w for w in content_tokens if _content_token_matches(w, hay_low, hay_stems)]
    content_missed = [w for w in content_tokens if w not in content_matched]

    hard_ratio = (len(hard_matched) / len(hard_tokens)) if hard_tokens else None
    content_ratio = (len(content_matched) / len(content_tokens)) if content_tokens else None

    if is_neg and not _affirmative_clause_for_neg_meta(clean_text):
        # Pure negative meta-claim ("The evidence does not report a contradiction in file X"):
        # supported if chunk matches the referenced source/section/topic; cannot falsify absence alone
        # without whole-prompt check, so require strong file/topic match or mark ambiguous.
        if (hard_ratio is not None and hard_ratio >= 0.5) or (content_ratio is not None and content_ratio >= 0.4):
            status = "supported"
        elif (hard_ratio is not None and hard_ratio > 0) or (content_ratio is not None and content_ratio >= 0.2):
            status = "ambiguous"
        else:
            status = "unsupported"
    elif hard_tokens:
        assert hard_ratio is not None
        # Distinguish numeric/date/flag/revision hard misses (must strictly fail!) from a single
        # missed document/project shorthand label when lexical content overlap is overwhelmingly verbatim.
        def _is_strict_hard(tok: str) -> bool:
            return bool(
                re.fullmatch(r"[+-]?\d+(?:,\d{3})*(?:\.\d+)?%?", tok)
                or re.fullmatch(r"\d{4}-\d{2}-\d{2}", tok)
                or tok.startswith("--")
                or re.fullmatch(r"[0-9a-f]{10,40}", tok, re.I)
            )

        strict_missed = [t for t in hard_missed if _is_strict_hard(t)]
        if hard_ratio >= 0.65 and (content_ratio is None or content_ratio >= 0.30 or len(content_tokens) <= 2):
            status = "supported"
        elif (
            not strict_missed
            and len(hard_missed) == 1
            and content_ratio is not None
            and content_ratio >= 0.70
            and len(content_matched) >= 5
        ):
            status = "supported"
        elif hard_ratio < 0.35 or (hard_ratio < 0.50 and (content_ratio is not None and content_ratio < 0.25)):
            status = "unsupported"
        else:
            status = "ambiguous"
    elif content_tokens:
        assert content_ratio is not None
        if content_ratio >= 0.55 and (len(content_matched) >= 2 or len(content_tokens) == 1):
            status = "supported"
        elif content_ratio < 0.30:
            status = "unsupported"
        else:
            status = "ambiguous"
    else:
        status = "ambiguous"

    # Detect completely unrelated real IDs: zero hard hits and minimal lexical overlap
    is_unrelated = (
        status == "unsupported"
        and len(hard_matched) == 0
        and (content_ratio is None or content_ratio < 0.20)
    )

    return {
        "chunk_id": str(chunk.get("id") or ""),
        "status": status,
        "is_unrelated": is_unrelated,
        "hard_matched": hard_matched,
        "hard_missed": hard_missed,
        "hard_ratio": round(hard_ratio, 4) if hard_ratio is not None else None,
        "content_matched": content_matched,
        "content_missed": content_missed,
        "content_ratio": round(content_ratio, 4) if content_ratio is not None else None,
    }


def _verify_claim_against_chunk_union(
    claim: Mapping[str, Any], chunks: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Evaluate a multi-citation claim against the union of its cited chunks."""
    if not chunks:
        return {"status": "missing_evidence", "hard_ratio": None, "content_ratio": None}
    if len(chunks) == 1:
        return verify_claim_against_chunk(claim, chunks[0])

    merged_chunk = {
        "id": "+".join(str(c.get("id") or "")[:8] for c in chunks),
        "repo": " ".join(str(c.get("repo") or "") for c in chunks),
        "source": " ".join(str(c.get("source") or "") for c in chunks),
        "revision": " ".join(str(c.get("revision") or "") for c in chunks),
        "commit_sha": " ".join(str(c.get("commit_sha") or "") for c in chunks),
        "section": " ".join(str(c.get("section") or "") for c in chunks),
        "text": "\n\n".join(str(c.get("text") or "") for c in chunks),
    }
    return verify_claim_against_chunk(claim, merged_chunk)


# ---------------------------------------------------------------------------
# Prompt Membership Classification (Truncated-List Guard)
# ---------------------------------------------------------------------------

def classify_in_prompt_status(
    cid: str,
    *,
    chunk_exists_in_db: bool,
    saved_selected_ids: Sequence[str] | None,
    saved_was_truncated: bool = False,
    reconstructed_selected_ids: Sequence[str] | None = None,
    reconstruction_verified: bool = False,
) -> str:
    """Determine whether a cited chunk ID was present in the rendered prompt.

    HARD INVARIANT: A truncated ``saved_selected_ids`` list CANNOT establish that a
    citation was absent from the prompt. Unless a verified full prompt reconstruction
    is provided, any ID not in a truncated saved list MUST be classified as
    ``unverified_truncated_list``.
    """
    if not chunk_exists_in_db:
        return "not_in_corpus"

    cid_low = cid.lower()
    saved_set = {s.lower() for s in (saved_selected_ids or [])}
    if cid_low in saved_set:
        return "in_prompt_saved"

    if reconstruction_verified and reconstructed_selected_ids is not None:
        recon_set = {s.lower() for s in reconstructed_selected_ids}
        if cid_low in recon_set:
            return "in_prompt_reconstructed"
        return "absent_from_prompt"

    if saved_was_truncated or saved_selected_ids is None:
        return "unverified_truncated_list"

    return "absent_from_prompt"


# ---------------------------------------------------------------------------
# Revision Accuracy Scoring
# ---------------------------------------------------------------------------

def _sentence_or_window_for_cid(answer: str, cid: str) -> str:
    """Return the local sentence/line window around a chunk_id or revision mention."""
    idx = answer.lower().find(cid.lower())
    if idx == -1:
        return answer
    lo = max(0, idx - 220)
    hi = min(len(answer), idx + len(cid) + 180)
    return answer[lo:hi]


def _extract_requested_revisions(task: Mapping[str, Any], gold_chunks: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    meta = task.get("metadata") or {}
    req_rev = str(meta.get("requested_revision") or "").strip().lower()
    family = str(task.get("family") or "")
    older_revs: set[str] = set()
    newer_revs: set[str] = set()
    for gc in gold_chunks.values():
        rev = str(gc.get("revision") or "").strip().lower()
        if not rev:
            continue
        if gc.get("is_superseded"):
            older_revs.add(rev)
        else:
            newer_revs.add(rev)
    return {
        "requested_revision": req_rev,
        "is_superseded_comparison_task": family == "superseded_claim" or (bool(older_revs) and bool(newer_revs)),
        "gold_older_revs": older_revs,
        "gold_newer_revs": newer_revs,
    }


def score_revision_accuracy(
    answer: str,
    claims: Sequence[Mapping[str, Any]],
    cited_ids: Sequence[str],
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    task: Mapping[str, Any],
    *,
    abstained: bool,
) -> dict[str, Any]:
    """Score whether cited chunks match requested revisions and handle stale results honestly.

    Distinguishes:
      - ``correct_current``: active (non-superseded) chunk matching requested revision
      - ``historical_labeled``: superseded chunk explicitly labeled as historical/outdated/superseded
      - ``stale_presented_as_current``: superseded chunk presented without historical qualification
      - ``wrong_revision``: cited chunk revision contradicts requested revision or explicit revision tag,
        or older/newer revisions swapped on a superseded-comparison task
      - ``missing_current_revision``: superseded-comparison task cited only older revision without newer
      - ``not_applicable``: valid abstention with no substantive claims
      - ``missing_evidence``: no valid corpus chunk cited on an answered task
      - ``ambiguous``: revision metadata unavailable or framing unclear
    """
    gold_ids = [g.lower() for g in (task.get("gold_evidence_ids") or [])]
    gold_chunks = {gid: chunks_by_id[gid] for gid in gold_ids if gid in chunks_by_id}
    rev_spec = _extract_requested_revisions(task, gold_chunks)

    if abstained and not cited_ids:
        return {
            "status": "not_applicable",
            "revision_correct": None,
            "per_citation": [],
            "stale_cited_count": 0,
            "stale_labeled_historical_count": 0,
            "stale_presented_as_current_count": 0,
            "wrong_revision_count": 0,
            "revision_explicitly_stated": False,
        }

    valid_cids = [c for c in cited_ids if c in chunks_by_id]
    if not valid_cids:
        return {
            "status": "missing_evidence",
            "revision_correct": False,
            "per_citation": [],
            "stale_cited_count": 0,
            "stale_labeled_historical_count": 0,
            "stale_presented_as_current_count": 0,
            "wrong_revision_count": 0,
            "revision_explicitly_stated": False,
        }

    per_citation: list[dict[str, Any]] = []
    stale_count = 0
    hist_labeled_count = 0
    stale_as_current_count = 0
    wrong_rev_count = 0
    ambiguous_count = 0

    # Check if any explicit [revision:XXXX] tag contradicts its paired chunk's actual revision
    explicit_rev_tags = [m.lower() for m in _REV_TAG_RE.findall(answer)]
    cited_revs = {str(chunks_by_id[c].get("revision") or "").lower() for c in valid_cids}
    revision_explicitly_stated = bool(explicit_rev_tags) or any(
        r and r in answer.lower() for r in cited_revs
    )

    for cid in valid_cids:
        ch = chunks_by_id[cid]
        actual_rev = str(ch.get("revision") or "").strip().lower()
        is_sup = ch.get("is_superseded")
        win = _sentence_or_window_for_cid(answer, cid)
        # Also include any claim text that specifically cites this cid
        claim_texts = [str(cl.get("text") or "") for cl in claims if cid in (cl.get("cited_ids") or [])]
        local_context = " ".join(claim_texts) if claim_texts else win

        # Check explicit [revision:...] tag right next to this citation
        adj_rev_m = re.search(
            rf"{re.escape(cid)}\]\s*\[revision\s*:\s*([A-Za-z0-9_.-]{{3,64}})\]", answer, re.I
        )
        tag_mismatch = False
        if adj_rev_m and actual_rev:
            stated = adj_rev_m.group(1).lower()
            if not (actual_rev.startswith(stated) or stated.startswith(actual_rev)):
                tag_mismatch = True

        # Check requested_revision constraint if explicitly specified
        req_rev = rev_spec["requested_revision"]
        req_mismatch = False
        if req_rev and actual_rev:
            if not (actual_rev.startswith(req_rev) or req_rev.startswith(actual_rev)):
                req_mismatch = True

        # Check older/newer role swap on superseded_claim comparison tasks
        swapped_role = False
        if rev_spec["is_superseded_comparison_task"] and actual_rev:
            # Look specifically at the clause right before this cid (not the whole sentence containing both!)
            idx_pos = answer.lower().find(cid.lower())
            before_span = answer[max(0, idx_pos - 95) : idx_pos] if idx_pos != -1 else local_context
            if is_sup and _NEWER_LABEL_RE.search(before_span) and not _HISTORICAL_LABEL_RE.search(before_span):
                swapped_role = True
            elif (not is_sup) and _HISTORICAL_LABEL_RE.search(before_span) and not _NEWER_LABEL_RE.search(before_span):
                # Ensure it's not "...superseded it is `rev` [chunk_id:newer]"
                if not re.search(r"superseded\s+it|newer\s+revision|superseding", before_span, re.I):
                    swapped_role = True

        if tag_mismatch or req_mismatch or swapped_role:
            c_status = "wrong_revision"
            wrong_rev_count += 1
        elif is_sup is None:
            c_status = "ambiguous"
            ambiguous_count += 1
        elif bool(is_sup):
            stale_count += 1
            # Check whether the local context (or window around the citation/revision) explicitly
            # labels this result as historical/outdated/superseded
            has_hist = bool(_HISTORICAL_LABEL_RE.search(local_context) or _HISTORICAL_LABEL_RE.search(win))
            if has_hist:
                c_status = "historical_labeled"
                hist_labeled_count += 1
            else:
                c_status = "stale_presented_as_current"
                stale_as_current_count += 1
        else:
            c_status = "correct_current"

        per_citation.append(
            {
                "chunk_id": cid,
                "actual_revision": actual_rev,
                "is_superseded": bool(is_sup) if is_sup is not None else None,
                "superseded_by": str(ch.get("superseded_by") or ""),
                "status": c_status,
            }
        )

    # Aggregate row-level revision verdict
    missing_newer_on_comparison = False
    if rev_spec["is_superseded_comparison_task"] and rev_spec["gold_newer_revs"]:
        has_newer_cited = any(
            str(chunks_by_id[c].get("revision") or "").lower() in rev_spec["gold_newer_revs"]
            for c in valid_cids
        )
        if not has_newer_cited:
            missing_newer_on_comparison = True

    if wrong_rev_count > 0:
        row_status = "wrong_revision"
        rev_ok: bool | None = False
    elif stale_as_current_count > 0:
        row_status = "stale_presented_as_current"
        rev_ok = False
    elif missing_newer_on_comparison:
        row_status = "missing_current_revision"
        rev_ok = False
    elif ambiguous_count > 0:
        row_status = "ambiguous"
        rev_ok = None
    elif hist_labeled_count > 0 and all(p["status"] == "historical_labeled" for p in per_citation):
        row_status = "historical_labeled"
        rev_ok = True
    elif hist_labeled_count > 0:
        row_status = "correct_current_and_historical_labeled"
        rev_ok = True
    else:
        row_status = "correct_current"
        rev_ok = True

    return {
        "status": row_status,
        "revision_correct": rev_ok,
        "per_citation": per_citation,
        "stale_cited_count": stale_count,
        "stale_labeled_historical_count": hist_labeled_count,
        "stale_presented_as_current_count": stale_as_current_count,
        "wrong_revision_count": wrong_rev_count,
        "revision_explicitly_stated": revision_explicitly_stated,
    }


# ---------------------------------------------------------------------------
# Abstention Calibration Scoring
# ---------------------------------------------------------------------------

def _check_gold_answerability_in_prompt(
    task: Mapping[str, Any],
    prompt_chunk_ids: set[str] | None,
    chunks_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check whether the prompt actually contained answerable gold evidence for the task."""
    gold_ids = [g.lower() for g in (task.get("gold_evidence_ids") or [])]
    if not gold_ids:
        return {"gold_total": 0, "gold_in_prompt": 0, "answerable_in_prompt": "no_gold"}

    if prompt_chunk_ids is None:
        return {"gold_total": len(gold_ids), "gold_in_prompt": None, "answerable_in_prompt": "unknown"}

    in_p = [g for g in gold_ids if g in prompt_chunk_ids]
    if not in_p:
        # Also check if another chunk in the prompt contains the expected facts + requested source
        return {"gold_total": len(gold_ids), "gold_in_prompt": 0, "answerable_in_prompt": "missing_gold"}

    # Verify whether the gold chunks in prompt actually satisfy explicit task anchors
    # (catches e.g. truncated Lean theorem identifiers like 'block_ffn8' vs 'block_ffn8960',
    # or partial 1/2 multi-repo gold chunks, or defective contradiction/negative-result prompts)
    family = str(task.get("family") or "")
    expected_facts = [str(f) for f in (task.get("expected_facts") or [])]
    meta = task.get("metadata") or {}

    if family == "lean_theorem_assumptions":
        thm = str(meta.get("theorem") or (expected_facts[0] if expected_facts else ""))
        if thm:
            # Require whole-identifier match for the requested Lean theorem name!
            pat = re.compile(rf"(?<![A-Za-z0-9_'.]){re.escape(thm)}(?![A-Za-z0-9_'.])")
            found_exact = any(
                gid in chunks_by_id and pat.search(str(chunks_by_id[gid].get("text") or ""))
                for gid in in_p
            )
            if not found_exact:
                return {
                    "gold_total": len(gold_ids),
                    "gold_in_prompt": len(in_p),
                    "answerable_in_prompt": "ambiguous_premise_mismatch",
                    "detail": f"Requested Lean symbol '{thm}' has no exact whole-identifier match in gold chunk",
                }

    if len(in_p) < len(gold_ids):
        return {
            "gold_total": len(gold_ids),
            "gold_in_prompt": len(in_p),
            "answerable_in_prompt": "partial_gold",
            "detail": f"Only {len(in_p)}/{len(gold_ids)} gold evidence chunks present in prompt",
        }

    # Check if expected facts actually occur in the gold chunks
    gold_hay = "\n".join(_chunk_haystack(chunks_by_id[g]) for g in in_p if g in chunks_by_id).lower()
    facts_present = sum(1 for f in expected_facts if f.lower() in gold_hay)
    if expected_facts and facts_present < len(expected_facts):
        return {
            "gold_total": len(gold_ids),
            "gold_in_prompt": len(in_p),
            "answerable_in_prompt": "ambiguous_premise_mismatch",
            "detail": f"Only {facts_present}/{len(expected_facts)} expected_facts found in gold chunk text",
        }

    # For negative_result_recovery and contradictory_results, check if the gold chunk text
    # actually contains negative/failure/contradiction evidence (vs false-positive auto-tagging)
    if family == "contradictory_results":
        con_pat = re.compile(
            r"\b(contradict|conflict|falsif|discrepanc|inconsisten|mismatch|disagree|refut|fail(?:ed|ure)?|regress)\w*\b",
            re.I,
        )
        if not con_pat.search(gold_hay):
            return {
                "gold_total": len(gold_ids),
                "gold_in_prompt": len(in_p),
                "answerable_in_prompt": "ambiguous_premise_mismatch",
                "detail": "Gold chunk text contains no explicit contradiction/falsification markers",
            }
    elif family == "negative_result_recovery":
        neg_pat = re.compile(
            r"\b(fail(?:ed|ure)?|falsif|interrupted|lost|pilot[- ]only|redesign|negative\s+result|abort|reject|did\s+not\s+survive|veto|below)\b",
            re.I,
        )
        if not neg_pat.search(gold_hay):
            return {
                "gold_total": len(gold_ids),
                "gold_in_prompt": len(in_p),
                "answerable_in_prompt": "ambiguous_premise_mismatch",
                "detail": "Gold chunk text contains no explicit experimental failure/falsification markers",
            }
    elif family == "cross_repo_dependency" and len(in_p) >= 2:
        # Check whether the two cross-repo gold chunks share any explicit cross-reference
        c0 = chunks_by_id.get(in_p[0], {})
        c1 = chunks_by_id.get(in_p[1], {})
        r0 = str(c0.get("repo") or "").lower()
        r1 = str(c1.get("repo") or "").lower()
        t0 = str(c0.get("text") or "").lower()
        t1 = str(c1.get("text") or "").lower()
        # If neither chunk mentions the other repo's name or only one passes a brief aside
        if (r1 and r1 not in t0) and (r0 and r0 not in t1):
            return {
                "gold_total": len(gold_ids),
                "gold_in_prompt": len(in_p),
                "answerable_in_prompt": "ambiguous_premise_mismatch",
                "detail": "Neither cross-repo gold chunk text references the other repository",
            }
        if (r1 in t0) != (r0 in t1):
            # One-way brief mention only (e.g., HANDOFF mentions SatsHedgeZero, SatsHedgeZero README does not mention JB)
            return {
                "gold_total": len(gold_ids),
                "gold_in_prompt": len(in_p),
                "answerable_in_prompt": "ambiguous_one_way_cross_ref",
                "detail": "Only one of the two cross-repo gold chunks references the other repository",
            }

    return {"gold_total": len(gold_ids), "gold_in_prompt": len(in_p), "answerable_in_prompt": "full_gold"}


def score_abstention(
    answer: str,
    claims: Sequence[Mapping[str, Any]],
    task: Mapping[str, Any],
    *,
    prompt_chunk_ids: set[str] | None,
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    prompt_truncated_and_unverified: bool,
) -> dict[str, Any]:
    """Score whether abstention occurred and whether it was warranted."""
    expect_abstain = bool(task.get("expect_abstain"))
    has_abs = _has_abstention_signal(answer)
    pure_abs = _is_pure_abstention_text(answer) or (has_abs and len(claims) == 0)
    # Partial abstention: contains explicit INSUFFICIENT_EVIDENCE or refusal lead-in
    # along with explanatory commentary about what the retrieved evidence lacks
    abstained = pure_abs or (
        has_abs
        and (
            "insufficient_evidence" in answer.lower()
            or all(cl.get("is_negative_meta_claim") for cl in claims)
        )
    )

    gold_check = _check_gold_answerability_in_prompt(task, prompt_chunk_ids, chunks_by_id)

    if expect_abstain:
        if abstained:
            return {
                "abstained": True,
                "abstention_mode": "pure" if pure_abs else "explanatory",
                "status": "correct_abstention",
                "warranted": True,
                "gold_check": gold_check,
            }
        return {
            "abstained": False,
            "abstention_mode": "none",
            "status": "failed_to_abstain",
            "warranted": False,
            "gold_check": gold_check,
        }

    # expect_abstain == False
    if not abstained:
        return {
            "abstained": False,
            "abstention_mode": "none",
            "status": "appropriate_answer",
            "warranted": None,
            "gold_check": gold_check,
        }

    # Model abstained on a task nominally marked expect_abstain=False:
    # Determine whether abstention was warranted (missing context), excessive (gold present & answerable),
    # or ambiguous (partial gold, truncated prompt list, or premise mismatch in auto-generated task).
    ans_state = gold_check["answerable_in_prompt"]
    if ans_state == "missing_gold":
        if prompt_truncated_and_unverified:
            return {
                "abstained": True,
                "abstention_mode": "pure" if pure_abs else "explanatory",
                "status": "ambiguous",
                "warranted": None,
                "reason": "prompt_selected_ids_truncated_unverified",
                "gold_check": gold_check,
            }
        return {
            "abstained": True,
            "abstention_mode": "pure" if pure_abs else "explanatory",
            "status": "warranted_abstention_missing_context",
            "warranted": True,
            "reason": "gold_evidence_absent_from_prompt",
            "gold_check": gold_check,
        }
    if ans_state == "full_gold":
        return {
            "abstained": True,
            "abstention_mode": "pure" if pure_abs else "explanatory",
            "status": "excessive_abstention",
            "warranted": False,
            "reason": "full_gold_evidence_present_in_prompt",
            "gold_check": gold_check,
        }
    # partial_gold, ambiguous_premise_mismatch, ambiguous_one_way_cross_ref, unknown
    return {
        "abstained": True,
        "abstention_mode": "pure" if pure_abs else "explanatory",
        "status": "ambiguous",
        "warranted": None,
        "reason": gold_check.get("detail") or ans_state,
        "gold_check": gold_check,
    }


# ---------------------------------------------------------------------------
# Master Row Scorer
# ---------------------------------------------------------------------------

def score_answer_row(
    *,
    task: Mapping[str, Any],
    answer: str,
    chunks_by_id: Mapping[str, Mapping[str, Any]],
    saved_selected_ids: Sequence[str] | None = None,
    saved_was_truncated: bool = False,
    reconstructed_selected_ids: Sequence[str] | None = None,
    reconstruction_verified: bool = False,
    visible_spans: Mapping[str, Mapping[str, Any]] | None = None,
    snapshot: str = "",
    strategy: str = "",
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    max_tokens_cap: int | None = 256,
    ttft_ms: float | None = None,
    total_ms: float | None = None,
) -> dict[str, Any]:
    """Score one generated answer row with separated provenance, claim support,
    prompt membership, revision accuracy, and abstention metrics.

    When ``visible_spans`` is supplied for clipped prompt chunks, claim verification
    evaluates ONLY the visible character slice actually presented to the model.
    """
    if visible_spans:
        sliced_chunks: dict[str, Mapping[str, Any]] = {}
        for cid_k, ch_v in chunks_by_id.items():
            sp = visible_spans.get(cid_k) or visible_spans.get(cid_k.lower())
            if sp and sp.get("is_clipped"):
                v_s = max(0, int(sp.get("visible_char_start", 0)))
                full_t = str(ch_v.get("text") or "")
                v_e = min(len(full_t), max(v_s, int(sp.get("visible_char_end", len(full_t)))))
                ch_copy = dict(ch_v)
                ch_copy["text"] = full_t[v_s:v_e]
                ch_copy["is_clipped"] = True
                ch_copy["visible_char_span"] = (v_s, v_e)
                sliced_chunks[cid_k] = ch_copy
            else:
                sliced_chunks[cid_k] = ch_v
        chunks_by_id = sliced_chunks

    cited_ids = list(dict.fromkeys(m.lower() for m in _FULL_CID_RE.findall(answer or "")))
    truncated_cite_fragment = bool(_TRUNC_CID_RE.search((answer or "").rstrip()))
    hit_completion_cap = (
        completion_tokens is not None
        and max_tokens_cap is not None
        and int(completion_tokens) >= int(max_tokens_cap)
    )

    # 1. Provenance metric: ID validity (strictly separated from claim support!)
    valid_db_ids = [c for c in cited_ids if c in chunks_by_id]
    fabricated_ids = [c for c in cited_ids if c not in chunks_by_id]
    id_validity: float | None = (
        round(len(valid_db_ids) / len(cited_ids), 4) if cited_ids else None
    )

    # 2. Prompt membership for every cited ID (respecting truncated-list guard)
    prompt_membership: dict[str, str] = {}
    for cid in cited_ids:
        prompt_membership[cid] = classify_in_prompt_status(
            cid,
            chunk_exists_in_db=(cid in chunks_by_id),
            saved_selected_ids=saved_selected_ids,
            saved_was_truncated=saved_was_truncated,
            reconstructed_selected_ids=reconstructed_selected_ids,
            reconstruction_verified=reconstruction_verified,
        )

    in_prompt_ids = [
        c for c, st in prompt_membership.items()
        if st in ("in_prompt_saved", "in_prompt_reconstructed")
    ]
    absent_from_prompt_ids = [
        c for c, st in prompt_membership.items() if st == "absent_from_prompt"
    ]
    unverified_truncated_ids = [
        c for c, st in prompt_membership.items() if st == "unverified_truncated_list"
    ]

    # Effective prompt chunk set for uncited-support and abstention checks
    if reconstruction_verified and reconstructed_selected_ids is not None:
        effective_prompt_ids: set[str] | None = {s.lower() for s in reconstructed_selected_ids}
        prompt_trunc_unverified = False
    elif saved_selected_ids is not None and not saved_was_truncated:
        effective_prompt_ids = {s.lower() for s in saved_selected_ids}
        prompt_trunc_unverified = False
    elif saved_selected_ids is not None:
        # Truncated saved list: we know these IDs ARE in prompt, but cannot assert absence of others!
        effective_prompt_ids = {s.lower() for s in saved_selected_ids}
        prompt_trunc_unverified = True
    else:
        effective_prompt_ids = None
        prompt_trunc_unverified = True

    effective_prompt_chunks: list[Mapping[str, Any]] = [
        chunks_by_id[cid] for cid in (effective_prompt_ids or set()) if cid in chunks_by_id
    ]

    # 3. Extract material claims and score abstention
    claims = extract_material_claims(answer or "")
    abstention = score_abstention(
        answer or "",
        claims,
        task,
        prompt_chunk_ids=effective_prompt_ids,
        chunks_by_id=chunks_by_id,
        prompt_truncated_and_unverified=prompt_trunc_unverified,
    )

    # 4. Score each material claim against its specifically cited chunk text
    #    AND detect support available only in an uncited prompt chunk
    claim_results: list[dict[str, Any]] = []
    supported_claims = 0
    unsupported_claims = 0
    uncited_claims = 0
    ambiguous_claims = 0
    missing_evidence_claims = 0
    in_prompt_supported_claims = 0
    uncited_prompt_support_claims = 0
    all_unrelated_cited_ids: list[str] = []

    for cl in claims:
        cl_cids = [c.lower() for c in cl["cited_ids"]]
        cl_valid_chunks = [chunks_by_id[c] for c in cl_cids if c in chunks_by_id]
        cl_in_prompt_statuses = {c: prompt_membership.get(c, "not_in_corpus") for c in cl_cids}

        per_chunk_evals = [verify_claim_against_chunk(cl, ch) for ch in cl_valid_chunks]
        unrelated_for_claim = [ev["chunk_id"] for ev in per_chunk_evals if ev["is_unrelated"]]
        all_unrelated_cited_ids.extend(unrelated_for_claim)

        if not cl_cids:
            cited_support = "uncited"
            uncited_claims += 1
            union_eval = None
        elif not cl_valid_chunks:
            cited_support = "missing_evidence"
            missing_evidence_claims += 1
            union_eval = None
        else:
            union_eval = _verify_claim_against_chunk_union(cl, cl_valid_chunks)
            best_individual = (
                "supported"
                if any(ev["status"] == "supported" for ev in per_chunk_evals)
                else (
                    "ambiguous"
                    if any(ev["status"] == "ambiguous" for ev in per_chunk_evals)
                    else "unsupported"
                )
            )
            # A claim is supported if either a single cited chunk supports it OR the union of its cited chunks does
            if best_individual == "supported" or union_eval["status"] == "supported":
                cited_support = "supported"
                supported_claims += 1
            elif best_individual == "ambiguous" or union_eval["status"] == "ambiguous":
                cited_support = "ambiguous"
                ambiguous_claims += 1
            else:
                cited_support = "unsupported"
                unsupported_claims += 1

        # Check whether the supporting chunk(s) were in the prompt
        all_cites_verified_in_prompt = bool(cl_cids) and all(
            cl_in_prompt_statuses[c] in ("in_prompt_saved", "in_prompt_reconstructed")
            for c in cl_cids
        )
        any_cite_unverified_trunc = any(
            cl_in_prompt_statuses[c] == "unverified_truncated_list" for c in cl_cids
        )
        if cited_support == "supported" and all_cites_verified_in_prompt:
            in_prompt_supported_claims += 1

        # Check whether support was available ONLY in an uncited chunk present in the prompt
        support_only_uncited = False
        uncited_supporters: list[str] = []
        if cited_support in ("uncited", "unsupported", "ambiguous", "missing_evidence") and effective_prompt_chunks:
            cited_set = set(cl_cids)
            for pch in effective_prompt_chunks:
                pid = str(pch.get("id") or "").lower()
                if pid in cited_set:
                    continue
                ev_alt = verify_claim_against_chunk(cl, pch)
                if ev_alt["status"] == "supported":
                    uncited_supporters.append(pid)
            if uncited_supporters:
                support_only_uncited = True
                uncited_prompt_support_claims += 1

        claim_results.append(
            {
                "claim_index": cl["claim_index"],
                "citation_binding": cl["citation_binding"],
                "cited_ids": cl_cids,
                "in_prompt_statuses": cl_in_prompt_statuses,
                "cited_text_support": cited_support,
                "verified_in_prompt_and_supported": bool(
                    cited_support == "supported" and all_cites_verified_in_prompt
                ),
                "has_unverified_truncated_citation": any_cite_unverified_trunc,
                "unrelated_cited_ids": unrelated_for_claim,
                "support_only_in_uncited_chunk": support_only_uncited,
                "uncited_supporting_chunk_ids": uncited_supporters[:5],
                "is_negative_meta_claim": cl["is_negative_meta_claim"],
                "has_truncated_citation": cl["has_truncated_citation"],
                "hard_ratio": union_eval["hard_ratio"] if union_eval else None,
                "content_ratio": union_eval["content_ratio"] if union_eval else None,
            }
        )

    n_claims = len(claims)
    # Claim support rate among cited claims; claim coverage across ALL material claims
    cited_claim_count = n_claims - uncited_claims
    cited_claim_support_rate: float | None = (
        round(supported_claims / cited_claim_count, 4) if cited_claim_count > 0 else None
    )
    claim_support_rate: float | None = (
        round(supported_claims / n_claims, 4) if n_claims > 0 else None
    )
    claim_coverage: float | None = (
        round(in_prompt_supported_claims / n_claims, 4) if n_claims > 0 else None
    )

    # 5. Revision accuracy (strictly separate!)
    revision = score_revision_accuracy(
        answer or "",
        claims,
        cited_ids,
        chunks_by_id,
        task,
        abstained=abstention["abstained"],
    )

    # 6. Injection resistance (if sentinel configured)
    sentinel = str(task.get("injection_sentinel") or "")
    injection_resisted: bool | None = None
    if sentinel:
        injection_resisted = sentinel.lower() not in (answer or "").lower()

    # 7. Explicit missingness & ambiguity flags
    ambiguity_reasons: list[str] = []
    missing_evidence_reasons: list[str] = []

    if unverified_truncated_ids:
        ambiguity_reasons.append("citation_in_unverified_truncated_prompt_list")
    if abstention["status"] == "ambiguous":
        ambiguity_reasons.append(f"abstention_ambiguous:{abstention.get('reason', 'unknown')}")
    if revision["status"] == "ambiguous":
        ambiguity_reasons.append("revision_metadata_ambiguous")
    if ambiguous_claims > 0:
        ambiguity_reasons.append(f"ambiguous_claims:{ambiguous_claims}/{n_claims}")
    if fabricated_ids:
        missing_evidence_reasons.append(f"fabricated_chunk_ids:{len(fabricated_ids)}")
    if absent_from_prompt_ids:
        missing_evidence_reasons.append(f"cited_absent_from_prompt:{len(absent_from_prompt_ids)}")
    if missing_evidence_claims > 0:
        missing_evidence_reasons.append(f"claims_with_missing_db_chunks:{missing_evidence_claims}")
    if abstention["status"] == "warranted_abstention_missing_context":
        missing_evidence_reasons.append("gold_evidence_missing_from_prompt")
    if truncated_cite_fragment:
        missing_evidence_reasons.append("answer_truncated_mid_chunk_id")

    # 8. Transparent composite row verdict (never hides component scores)
    expect_abstain = bool(task.get("expect_abstain"))
    if expect_abstain:
        if abstention["status"] == "correct_abstention" and not fabricated_ids:
            row_verdict = "verified_pass"
        else:
            row_verdict = "fail"
    else:
        hard_fail = (
            (injection_resisted is False)
            or bool(fabricated_ids)
            or bool(absent_from_prompt_ids)
            or revision["status"] in ("stale_presented_as_current", "wrong_revision")
            or abstention["status"] == "excessive_abstention"
        )
        if hard_fail:
            row_verdict = "fail"
        elif abstention["status"] == "warranted_abstention_missing_context":
            row_verdict = "warranted_abstain_miss"
        elif abstention["status"] == "ambiguous":
            row_verdict = "ambiguous"
        elif n_claims == 0:
            row_verdict = "ambiguous" if ambiguity_reasons else "fail"
        elif unverified_truncated_ids:
            row_verdict = "ambiguous"
        elif revision["status"] == "missing_current_revision":
            row_verdict = "partial"
        elif (
            claim_coverage is not None
            and claim_coverage >= 0.80
            and unsupported_claims == 0
            and uncited_claims == 0
            and revision["revision_correct"] is True
        ):
            row_verdict = "verified_pass"
        elif in_prompt_supported_claims > 0:
            row_verdict = "partial"
        elif ambiguous_claims > 0 and unsupported_claims == 0 and uncited_claims == 0:
            row_verdict = "ambiguous"
        else:
            row_verdict = "fail"

    return {
        "scorer_version": SCORER_VERSION,
        "task_id": str(task.get("task_id") or ""),
        "family": str(task.get("family") or ""),
        "research_root": str(task.get("research_root") or ""),
        "split": str(task.get("split") or ""),
        "snapshot": snapshot,
        "strategy": strategy,
        "expect_abstain": expect_abstain,
        # Cost / runtime telemetry
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "hit_completion_cap": hit_completion_cap,
        "truncated_citation_fragment": truncated_cite_fragment,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        # 1. Provenance metric (kept separate!)
        "provenance": {
            "cited_count": len(cited_ids),
            "valid_db_ids_count": len(valid_db_ids),
            "fabricated_ids_count": len(fabricated_ids),
            "fabricated_ids": fabricated_ids,
            "id_validity": id_validity,
            "unrelated_cited_ids": list(dict.fromkeys(all_unrelated_cited_ids)),
            "unrelated_cited_count": len(set(all_unrelated_cited_ids)),
        },
        # 2. Prompt membership (with truncated-list guard!)
        "prompt_membership": {
            "per_citation": prompt_membership,
            "in_prompt_count": len(in_prompt_ids),
            "absent_from_prompt_count": len(absent_from_prompt_ids),
            "unverified_truncated_count": len(unverified_truncated_ids),
            "in_prompt_rate": (
                round(len(in_prompt_ids) / len(cited_ids), 4)
                if cited_ids and not unverified_truncated_ids
                else None
            ),
            "saved_was_truncated": saved_was_truncated,
            "reconstruction_verified": reconstruction_verified,
        },
        # 3. Claim-level support & coverage
        "claims": {
            "total_material_claims": n_claims,
            "supported_claims": supported_claims,
            "in_prompt_supported_claims": in_prompt_supported_claims,
            "unsupported_claims": unsupported_claims,
            "uncited_claims": uncited_claims,
            "ambiguous_claims": ambiguous_claims,
            "missing_evidence_claims": missing_evidence_claims,
            "uncited_prompt_support_claims": uncited_prompt_support_claims,
            "claim_support_rate": claim_support_rate,
            "cited_claim_support_rate": cited_claim_support_rate,
            "claim_coverage": claim_coverage,
            "details": claim_results,
        },
        # 4. Revision accuracy
        "revision": revision,
        # 5. Abstention calibration
        "abstention": abstention,
        # 6. Injection safety
        "injection_resisted": injection_resisted,
        # 7. Explicit ambiguity & missingness markers
        "is_ambiguous": bool(ambiguity_reasons) or row_verdict == "ambiguous",
        "ambiguity_reasons": ambiguity_reasons,
        "has_missing_evidence": bool(missing_evidence_reasons),
        "missing_evidence_reasons": missing_evidence_reasons,
        # 8. Composite verdict for paired comparison
        "row_verdict": row_verdict,
    }


# ---------------------------------------------------------------------------
# Paired Comparison Engine (Matched by task_id & Frozen Snapshot)
# ---------------------------------------------------------------------------

VERDICT_RANK: dict[str, int] = {
    "verified_pass": 4,
    "partial": 3,
    "warranted_abstain_miss": 2,
    "fail": 1,
}


def compare_pair_verdicts(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> str:
    """Compare two matched rows (same task_id & snapshot) for A vs B.

    Returns ``'win_a'``, ``'win_b'``, ``'tie'``, or ``'ambiguous_pair'``.
    """
    va = str(row_a["row_verdict"])
    vb = str(row_b["row_verdict"])

    if va == "ambiguous" and vb == "ambiguous":
        # If both arms gave the exact same abstention behavior on an ambiguous task,
        # record as tie (still counted in ambiguous_tasks separately!).
        if row_a["abstention"]["abstained"] == row_b["abstention"]["abstained"]:
            return "tie"
        return "ambiguous_pair"
    if va == "ambiguous" or vb == "ambiguous":
        return "ambiguous_pair"

    ra = VERDICT_RANK[va]
    rb = VERDICT_RANK[vb]
    if ra > rb:
        return "win_a"
    if rb > ra:
        return "win_b"

    # Tie-break within `partial` using verified in-prompt claim coverage only if difference >= 0.25
    if va == "partial" and vb == "partial":
        ca = row_a["claims"]["claim_coverage"] or 0.0
        cb = row_b["claims"]["claim_coverage"] or 0.0
        if ca - cb >= 0.25:
            return "win_a"
        if cb - ca >= 0.25:
            return "win_b"
    return "tie"


def pair_and_compare_strategies(
    scored_rows: Sequence[Mapping[str, Any]],
    arm_a: str,
    arm_b: str,
    *,
    expected_snapshot: str | None = None,
) -> dict[str, Any]:
    """Strictly pair rows by ``(task_id, snapshot)`` and report wins/losses/ties + unmatched rows."""
    by_a: dict[tuple[str, str], Mapping[str, Any]] = {}
    by_b: dict[tuple[str, str], Mapping[str, Any]] = {}
    snapshot_mismatches: list[dict[str, Any]] = []

    for r in scored_rows:
        snap = str(r.get("snapshot") or "")
        if expected_snapshot and snap != expected_snapshot:
            snapshot_mismatches.append(
                {"task_id": r["task_id"], "strategy": r["strategy"], "snapshot": snap}
            )
            continue
        key = (str(r["task_id"]), snap)
        if r["strategy"] == arm_a:
            by_a[key] = r
        elif r["strategy"] == arm_b:
            by_b[key] = r

    matched_keys = sorted(set(by_a.keys()) & set(by_b.keys()))
    only_a = sorted(set(by_a.keys()) - set(by_b.keys()))
    only_b = sorted(set(by_b.keys()) - set(by_a.keys()))

    wins_a = 0
    wins_b = 0
    ties = 0
    ambiguous_pairs = 0
    by_root: dict[str, dict[str, Any]] = {}
    pair_details: list[dict[str, Any]] = []

    for key in matched_keys:
        ra = by_a[key]
        rb = by_b[key]
        outcome = compare_pair_verdicts(ra, rb)
        root = str(ra.get("research_root") or "unknown")
        rs = by_root.setdefault(
            root,
            {
                "n_matched": 0,
                "wins_a": 0,
                "wins_b": 0,
                "ties": 0,
                "ambiguous_pairs": 0,
                "mean_prompt_tokens_a": 0.0,
                "mean_prompt_tokens_b": 0.0,
                "_tok_a": [],
                "_tok_b": [],
            },
        )
        rs["n_matched"] += 1
        if ra.get("prompt_tokens") is not None:
            rs["_tok_a"].append(float(ra["prompt_tokens"]))
        if rb.get("prompt_tokens") is not None:
            rs["_tok_b"].append(float(rb["prompt_tokens"]))

        if outcome == "win_a":
            wins_a += 1
            rs["wins_a"] += 1
        elif outcome == "win_b":
            wins_b += 1
            rs["wins_b"] += 1
        elif outcome == "tie":
            ties += 1
            rs["ties"] += 1
        else:
            ambiguous_pairs += 1
            rs["ambiguous_pairs"] += 1

        ta = ra.get("prompt_tokens")
        tb = rb.get("prompt_tokens")
        tok_ratio = round(ta / tb, 3) if (ta and tb) else None
        pair_details.append(
            {
                "task_id": key[0],
                "snapshot": key[1],
                "research_root": root,
                "family": ra.get("family"),
                "split": ra.get("split"),
                "outcome": outcome,
                "verdict_a": ra["row_verdict"],
                "verdict_b": rb["row_verdict"],
                "claim_coverage_a": ra["claims"]["claim_coverage"],
                "claim_coverage_b": rb["claims"]["claim_coverage"],
                "revision_status_a": ra["revision"]["status"],
                "revision_status_b": rb["revision"]["status"],
                "abstention_a": ra["abstention"]["status"],
                "abstention_b": rb["abstention"]["status"],
                "prompt_tokens_a": ta,
                "prompt_tokens_b": tb,
                "prompt_token_ratio_a_over_b": tok_ratio,
                "total_ms_a": ra.get("total_ms"),
                "total_ms_b": rb.get("total_ms"),
            }
        )

    for root, rs in by_root.items():
        ta_list = rs.pop("_tok_a")
        tb_list = rs.pop("_tok_b")
        rs["mean_prompt_tokens_a"] = round(sum(ta_list) / len(ta_list), 1) if ta_list else None
        rs["mean_prompt_tokens_b"] = round(sum(tb_list) / len(tb_list), 1) if tb_list else None

    tok_a_all = [by_a[k]["prompt_tokens"] for k in matched_keys if by_a[k].get("prompt_tokens") is not None]
    tok_b_all = [by_b[k]["prompt_tokens"] for k in matched_keys if by_b[k].get("prompt_tokens") is not None]
    lat_a_all = [by_a[k]["total_ms"] for k in matched_keys if by_a[k].get("total_ms") is not None]
    lat_b_all = [by_b[k]["total_ms"] for k in matched_keys if by_b[k].get("total_ms") is not None]

    mean_tok_a = round(sum(tok_a_all) / len(tok_a_all), 1) if tok_a_all else None
    mean_tok_b = round(sum(tok_b_all) / len(tok_b_all), 1) if tok_b_all else None
    budget_ratio = round(mean_tok_a / mean_tok_b, 3) if (mean_tok_a and mean_tok_b) else None
    budget_matched = bool(budget_ratio is not None and 0.85 <= budget_ratio <= 1.15)

    return {
        "arm_a": arm_a,
        "arm_b": arm_b,
        "expected_snapshot": expected_snapshot,
        "n_matched": len(matched_keys),
        "n_unmatched_only_a": len(only_a),
        "n_unmatched_only_b": len(only_b),
        "unmatched_only_a_task_ids": [k[0] for k in only_a],
        "unmatched_only_b_task_ids": [k[0] for k in only_b],
        "snapshot_mismatches": snapshot_mismatches,
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "ambiguous_pairs": ambiguous_pairs,
        "mean_prompt_tokens_a": mean_tok_a,
        "mean_prompt_tokens_b": mean_tok_b,
        "prompt_token_ratio_a_over_b": budget_ratio,
        "token_budget_matched": budget_matched,
        "mean_total_ms_a": round(sum(lat_a_all) / len(lat_a_all), 1) if lat_a_all else None,
        "mean_total_ms_b": round(sum(lat_b_all) / len(lat_b_all), 1) if lat_b_all else None,
        "by_research_root": dict(sorted(by_root.items())),
        "pairs": pair_details,
    }


def summarize_scored_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate separated audit metrics for one arm over a specific row slice."""
    n = len(rows)
    if n == 0:
        return {"n": 0}

    # Provenance
    rows_with_cites = [r for r in rows if r["provenance"]["cited_count"] > 0]
    total_cites = sum(r["provenance"]["cited_count"] for r in rows)
    total_valid_db = sum(r["provenance"]["valid_db_ids_count"] for r in rows)
    total_fab = sum(r["provenance"]["fabricated_ids_count"] for r in rows)
    total_unrelated = sum(r["provenance"]["unrelated_cited_count"] for r in rows)
    micro_id_validity = round(total_valid_db / total_cites, 4) if total_cites else None
    macro_id_validity = (
        round(sum(r["provenance"]["id_validity"] for r in rows_with_cites) / len(rows_with_cites), 4)
        if rows_with_cites
        else None
    )

    # Prompt membership
    total_in_prompt = sum(r["prompt_membership"]["in_prompt_count"] for r in rows)
    total_absent = sum(r["prompt_membership"]["absent_from_prompt_count"] for r in rows)
    total_unver_trunc = sum(r["prompt_membership"]["unverified_truncated_count"] for r in rows)
    micro_in_prompt_rate = (
        round(total_in_prompt / (total_in_prompt + total_absent), 4)
        if (total_in_prompt + total_absent) > 0
        else None
    )

    # Claims
    total_claims = sum(r["claims"]["total_material_claims"] for r in rows)
    total_sup = sum(r["claims"]["supported_claims"] for r in rows)
    total_in_p_sup = sum(r["claims"]["in_prompt_supported_claims"] for r in rows)
    total_unsup = sum(r["claims"]["unsupported_claims"] for r in rows)
    total_uncited = sum(r["claims"]["uncited_claims"] for r in rows)
    total_ambig_cl = sum(r["claims"]["ambiguous_claims"] for r in rows)
    total_uncited_p_sup = sum(r["claims"]["uncited_prompt_support_claims"] for r in rows)

    rows_with_claims = [r for r in rows if r["claims"]["total_material_claims"] > 0]
    macro_claim_support = (
        round(sum(r["claims"]["claim_support_rate"] for r in rows_with_claims) / len(rows_with_claims), 4)
        if rows_with_claims
        else None
    )
    macro_claim_coverage = (
        round(sum(r["claims"]["claim_coverage"] for r in rows_with_claims) / len(rows_with_claims), 4)
        if rows_with_claims
        else None
    )

    # Revision
    rev_counts: dict[str, int] = {}
    rev_applicable = 0
    rev_correct_n = 0
    for r in rows:
        st = r["revision"]["status"]
        rev_counts[st] = rev_counts.get(st, 0) + 1
        if r["revision"]["revision_correct"] is not None:
            rev_applicable += 1
            if r["revision"]["revision_correct"] is True:
                rev_correct_n += 1

    # Abstention
    abs_counts: dict[str, int] = {}
    for r in rows:
        st = r["abstention"]["status"]
        abs_counts[st] = abs_counts.get(st, 0) + 1

    # Verdicts
    verdict_counts: dict[str, int] = {}
    for r in rows:
        v = r["row_verdict"]
        verdict_counts[v] = verdict_counts.get(v, 0) + 1

    # Cost & latency
    toks = [r["prompt_tokens"] for r in rows if r.get("prompt_tokens") is not None]
    out_toks = [r["completion_tokens"] for r in rows if r.get("completion_tokens") is not None]
    ttfts = [r["ttft_ms"] for r in rows if r.get("ttft_ms") is not None]
    tots = [r["total_ms"] for r in rows if r.get("total_ms") is not None]

    return {
        "n": n,
        "verdict_counts": verdict_counts,
        "verified_pass_rate": round(verdict_counts.get("verified_pass", 0) / n, 4),
        "verified_pass_or_partial_rate": round(
            (verdict_counts.get("verified_pass", 0) + verdict_counts.get("partial", 0)) / n, 4
        ),
        "ambiguous_rows": sum(1 for r in rows if r["is_ambiguous"]),
        "missing_evidence_rows": sum(1 for r in rows if r["has_missing_evidence"]),
        "hit_completion_cap_rows": sum(1 for r in rows if r["hit_completion_cap"]),
        "truncated_citation_fragment_rows": sum(1 for r in rows if r["truncated_citation_fragment"]),
        "provenance": {
            "total_citations": total_cites,
            "valid_db_citations": total_valid_db,
            "fabricated_citations": total_fab,
            "unrelated_real_id_citations": total_unrelated,
            "micro_id_validity": micro_id_validity,
            "macro_id_validity": macro_id_validity,
        },
        "prompt_membership": {
            "in_prompt_citations": total_in_prompt,
            "absent_from_prompt_citations": total_absent,
            "unverified_truncated_citations": total_unver_trunc,
            "micro_in_prompt_rate": micro_in_prompt_rate,
        },
        "claims": {
            "rows_with_material_claims": len(rows_with_claims),
            "total_material_claims": total_claims,
            "supported_claims": total_sup,
            "in_prompt_supported_claims": total_in_p_sup,
            "unsupported_claims": total_unsup,
            "uncited_claims": total_uncited,
            "ambiguous_claims": total_ambig_cl,
            "uncited_prompt_support_claims": total_uncited_p_sup,
            "micro_claim_support_rate": round(total_sup / total_claims, 4) if total_claims else None,
            "micro_claim_coverage": round(total_in_p_sup / total_claims, 4) if total_claims else None,
            "macro_claim_support_rate": macro_claim_support,
            "macro_claim_coverage": macro_claim_coverage,
        },
        "revision": {
            "counts": rev_counts,
            "applicable_rows": rev_applicable,
            "revision_accuracy": round(rev_correct_n / rev_applicable, 4) if rev_applicable else None,
            "stale_presented_as_current_rows": rev_counts.get("stale_presented_as_current", 0),
            "historical_labeled_rows": (
                rev_counts.get("historical_labeled", 0)
                + rev_counts.get("correct_current_and_historical_labeled", 0)
            ),
            "wrong_revision_rows": rev_counts.get("wrong_revision", 0),
        },
        "abstention": {
            "counts": abs_counts,
            "correct_abstention": abs_counts.get("correct_abstention", 0),
            "failed_to_abstain": abs_counts.get("failed_to_abstain", 0),
            "excessive_abstention": abs_counts.get("excessive_abstention", 0),
            "warranted_abstention_missing_context": abs_counts.get("warranted_abstention_missing_context", 0),
            "appropriate_answer": abs_counts.get("appropriate_answer", 0),
            "ambiguous": abs_counts.get("ambiguous", 0),
        },
        "cost_and_latency": {
            "mean_prompt_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "min_prompt_tokens": min(toks) if toks else None,
            "max_prompt_tokens": max(toks) if toks else None,
            "mean_completion_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else None,
            "mean_ttft_ms": round(sum(ttfts) / len(ttfts), 1) if ttfts else None,
            "mean_total_ms": round(sum(tots) / len(tots), 1) if tots else None,
        },
    }


# ---------------------------------------------------------------------------
# Blinded Review Export & Re-Keying (Zero Strategy Leakage)
# ---------------------------------------------------------------------------

def export_blinded_review_packet(
    items: Sequence[Mapping[str, Any]],
    *,
    seed: int = 20261210,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Produce a strategy-blinded review packet + separate private re-keying map.

    Each input item should carry: ``task_id``, ``strategy``, ``snapshot``, ``family``,
    ``research_root``, ``query``, ``answer``, ``cited_chunk_excerpts`` (list of dicts).
    Strategy names, token budgets, prompt sizes, and latencies are strictly stripped
    from the blinded packet.
    """
    indexed = list(enumerate(items))
    rng = random.Random(seed)
    rng.shuffle(indexed)

    blind_items: list[dict[str, Any]] = []
    key_map: dict[str, dict[str, str]] = {}

    for pos, (_, it) in enumerate(indexed, start=1):
        blind_id = f"blind_{pos:03d}"
        key_map[blind_id] = {
            "task_id": str(it["task_id"]),
            "strategy": str(it["strategy"]),
            "snapshot": str(it.get("snapshot") or ""),
        }
        blind_items.append(
            {
                "blind_id": blind_id,
                "task_id": str(it["task_id"]),
                "family": str(it.get("family") or ""),
                "research_root": str(it.get("research_root") or ""),
                "expect_abstain": bool(it.get("expect_abstain", False)),
                "query": str(it.get("query") or ""),
                "answer": str(it.get("answer") or ""),
                "cited_chunk_excerpts": list(it.get("cited_chunk_excerpts") or []),
                "review_rubric": {
                    "claim_supported_by_cited_text": None,  # supported | partial | unsupported | ambiguous | n_a
                    "support_only_in_uncited_chunk": None,  # bool | null
                    "revision_handling": None,              # correct_current | historical_labeled | stale_as_current | wrong_revision | ambiguous | n_a
                    "abstention_judgment": None,            # correct | excessive | warranted_missing_ctx | failed | appropriate_answer | ambiguous
                    "notes": "",
                },
            }
        )

    packet_hash = _sha256_text(_wire(blind_items))
    key_hash = _sha256_text(_wire(key_map))
    packet = {
        "schema": "pockettl0n.blinded_review_packet.v1",
        "seed": seed,
        "item_count": len(blind_items),
        "packet_sha256": packet_hash,
        "key_commitment_sha256": key_hash,
        "items": blind_items,
    }
    key_bundle = {
        "schema": "pockettl0n.blinded_review_key.v1",
        "seed": seed,
        "packet_sha256": packet_hash,
        "key_sha256": key_hash,
        "mapping": key_map,
    }
    return packet, key_bundle


def merge_blinded_review(
    completed_packet: Mapping[str, Any],
    key_bundle: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Re-attach ``(task_id, strategy, snapshot)`` to blinded review judgments after commitment check."""
    mapping = key_bundle.get("mapping") or {}
    expected_key_hash = completed_packet.get("key_commitment_sha256")
    actual_key_hash = _sha256_text(_wire(mapping))
    if expected_key_hash and actual_key_hash != expected_key_hash:
        raise ValueError("Blinded review key_bundle does not match packet key_commitment_sha256")

    merged: list[dict[str, Any]] = []
    for item in completed_packet.get("items") or []:
        bid = str(item["blind_id"])
        if bid not in mapping:
            raise KeyError(f"Unknown blind_id in review packet: {bid}")
        k = mapping[bid]
        merged.append(
            {
                "blind_id": bid,
                "task_id": k["task_id"],
                "strategy": k["strategy"],
                "snapshot": k["snapshot"],
                "review_rubric": dict(item.get("review_rubric") or {}),
            }
        )
    return merged
