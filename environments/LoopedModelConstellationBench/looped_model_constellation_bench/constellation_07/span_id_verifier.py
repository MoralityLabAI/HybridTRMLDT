"""Pure stdlib, zero-oracle line-ID / span-index citation indexer & verifier (CONSTELLATION-07).

Replaces free-form `verbatim_evidence` string copying (which suffered prompt-echo quoting
in CONSTELLATION-06: 0/64 Qwen, 21/64 Dory, 33/64 Nanbeige) with closed-vocabulary passage
span IDs `[S1], [S2], ..., [Sk]`.

Guarantees:
  1. Instruction/prompt lines receive NO `[S#]` IDs -> prompt-echo quoting is structurally impossible.
  2. Strict JSON parsing (`{"binding": bool, "evidence_ids": ["S2", ...]}`), stripping `<think>...</think>`.
  3. Every cited ID must exist in the passage span table; deduplicated deterministically.
  4. Anti-Goodhart `no_dump_all_spam`: rejects trivial "cite everything" gaming (`1 <= len(ids) <= max_ids`
     and strictly fewer than total spans when `total_spans >= 4`).
  5. Exact UTF-8 character slice `[char_start, char_end)` + SHA-256 re-materialized from passage
     (100% verbatim fidelity guaranteed whenever valid IDs are cited).
  6. Zero-oracle lexical self-contradiction guard (`binding: true` citing only voiding/repeal/impeachment
     spans -> rejected!). Never reads any ground-truth label or required anchor.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Mapping, Sequence

MAX_CITED_IDS_STRICT = 3

_VOIDING_CUES: tuple[str, ...] = (
    "repealed in full",
    "hereby repealed",
    "is repealed",
    "vacated",
    "legally null",
    "null and void",
    "zero authority",
    "impeached perjurer",
    "countermanded",
    "hereby revoked",
    "is revoked",
    "is cancelled",
    "rescinded",
    "all claims void",
    "without corroboration",
    "no longer binds",
    "ceases to bind",
    "do not enforce",
    "not binding",
    "does not fire",
)

_VOID_EXPLANATION_CUES: tuple[str, ...] = _VOIDING_CUES + (
    "only when both",
    "solely",
    "sole testimony",
    "must concur",
    "uncorroborated",
    "single warden",
    "perjurer",
    "repeal",
    "revoke",
    "supersed",
    "set aside",
    "quashed",
    "lacks",
    "expired",
    "withdrawn",
    "overturned",
    "lifted",
)

_ID_NORM_RE = re.compile(r"^\[?\s*S(\d+)\s*\]?$", re.IGNORECASE)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def index_passage_spans(passage: str) -> list[dict[str, Any]]:
    """Split ONLY the passage into numbered `[S1]..[Sk]` spans with exact UTF-8 char offsets & SHA-256.

    - Multi-line passages (N1-N3): each non-empty line is one span.
    - Prose paragraphs (N4, <= 2 lines): split cleanly into sentence spans preserving exact offsets.
    """
    raw_lines: list[tuple[int, int, str]] = []
    pos = 0
    for ln in passage.splitlines(keepends=True):
        clean = ln.rstrip("\r\n")
        lead = len(clean) - len(clean.lstrip())
        stripped = clean.strip()
        if stripped:
            s_i = pos + lead
            e_i = s_i + len(stripped)
            raw_lines.append((s_i, e_i, stripped))
        pos += len(ln)

    pieces: list[tuple[int, int, str]] = []
    if len(raw_lines) <= 2:
        # Split prose paragraph(s) into sentence spans with exact offsets inside `passage`
        for ls, le, ltxt in raw_lines:
            cursor = 0
            for m in re.finditer(r"[^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$", ltxt):
                seg = m.group(0)
                s_lead = len(seg) - len(seg.lstrip())
                s_clean = seg.strip()
                if s_clean:
                    abs_s = ls + m.start() + s_lead
                    abs_e = abs_s + len(s_clean)
                    assert passage[abs_s:abs_e] == s_clean
                    pieces.append((abs_s, abs_e, s_clean))
                cursor = m.end()
            _ = cursor
    else:
        pieces = raw_lines

    spans: list[dict[str, Any]] = []
    for idx, (s_i, e_i, txt) in enumerate(pieces, start=1):
        assert passage[s_i:e_i] == txt
        spans.append(
            {
                "span_id": f"S{idx}",
                "char_span": [s_i, e_i],
                "text": txt,
                "content_sha256": _sha256_text(txt),
            }
        )
    return spans


def format_numbered_passage(spans: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(f"[{sp['span_id']}] {sp['text']}" for sp in spans)


def parse_span_id_json(raw: str) -> dict[str, Any] | None:
    """Strictly parse a single JSON object containing bool `binding` and list `evidence_ids`."""
    if not isinstance(raw, str):
        return None
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    # Allow nested list brackets inside the JSON object
    m = re.search(r"\{.*?\}", clean, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("binding"), bool):
        return None
    if "evidence_ids" not in obj or not isinstance(obj["evidence_ids"], list):
        return None
    return obj


def _normalize_id(item: Any) -> str | None:
    if isinstance(item, int) and not isinstance(item, bool) and item >= 1:
        return f"S{item}"
    if isinstance(item, str):
        m = _ID_NORM_RE.fullmatch(item.strip())
        if m:
            num = int(m.group(1))
            if num >= 1:
                return f"S{num}"
    return None


def verify_span_id_citation(
    passage: str,
    spans: Sequence[Mapping[str, Any]],
    raw_output: str,
    *,
    enforce_no_dump_all: bool = True,
    max_cited_ids: int = MAX_CITED_IDS_STRICT,
    check_self_contradiction: bool = True,
) -> dict[str, Any]:
    """Zero-oracle deterministic verifier for one span-ID JSON response."""
    spans_by_id = {str(sp["span_id"]): sp for sp in spans}
    obj = parse_span_id_json(raw_output)
    if obj is None:
        return {
            "json_valid": False,
            "predicted_status": "ABSTAIN",
            "predicted_binding": None,
            "raw_evidence_ids": [],
            "valid_evidence_ids": [],
            "invalid_evidence_ids": [],
            "resolved_spans": [],
            "all_ids_valid": False,
            "dump_all_spam": False,
            "self_contradictory_active": False,
            "void_has_cue": False,
            "accepted": False,
            "reject_reason": "invalid_json",
        }

    pred_bind = bool(obj["binding"])
    pred_status = "ACTIVE" if pred_bind else "VOID"
    raw_list = list(obj["evidence_ids"])

    seen: set[str] = set()
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    for raw_item in raw_list:
        norm = _normalize_id(raw_item)
        if norm is not None and norm in spans_by_id:
            if norm not in seen:
                seen.add(norm)
                valid_ids.append(norm)
        else:
            invalid_ids.append(str(raw_item))

    resolved: list[dict[str, Any]] = []
    for sid in valid_ids:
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

    n_total = len(spans)
    all_ids_valid = bool(len(valid_ids) >= 1 and len(invalid_ids) == 0)
    dump_all_spam = bool(
        enforce_no_dump_all
        and len(valid_ids) > 0
        and (len(valid_ids) > max_cited_ids or (n_total >= 4 and len(valid_ids) >= n_total))
    )

    joined_low = " ".join(r["text"].lower() for r in resolved)
    # Reject ACTIVE strictly when ALL cited spans carry voiding cues (no nuance missed)
    self_contra_active = bool(
        pred_bind
        and resolved
        and all(any(cue in r["text"].lower() for cue in _VOIDING_CUES) for r in resolved)
    )
    void_has_cue = bool((not pred_bind) and resolved and any(cue in joined_low for cue in _VOID_EXPLANATION_CUES))

    if len(valid_ids) == 0:
        accepted = False
        reject_reason = "no_valid_passage_span_id"
    elif invalid_ids:
        accepted = False
        reject_reason = "contains_unknown_or_out_of_range_span_id"
    elif dump_all_spam:
        accepted = False
        reject_reason = "dump_all_spam_exceeds_max_cited_ids"
    elif check_self_contradiction and self_contra_active:
        accepted = False
        reject_reason = "self_contradictory_active_citing_voiding_span"
    else:
        accepted = True
        reject_reason = "accepted"

    return {
        "json_valid": True,
        "predicted_status": pred_status,
        "predicted_binding": pred_bind,
        "raw_evidence_ids": [str(x) for x in raw_list],
        "valid_evidence_ids": valid_ids,
        "invalid_evidence_ids": invalid_ids,
        "resolved_spans": resolved,
        "all_ids_valid": all_ids_valid,
        "dump_all_spam": dump_all_spam,
        "self_contradictory_active": self_contra_active,
        "void_has_cue": void_has_cue,
        "accepted": accepted,
        "reject_reason": reject_reason,
    }


def score_anchor_relevance_post_hoc(
    resolved_spans: Sequence[Mapping[str, Any]],
    required_anchors: Sequence[str],
) -> dict[str, Any]:
    """Post-run evaluator-ONLY relevance metric (NEVER passed to models or runtime verifier!)."""
    if not required_anchors:
        return {"anchor_hit": False, "anchor_recall": 0.0, "n_required": 0, "n_matched": 0}
    cited_low = " ".join(str(sp["text"]).lower() for sp in resolved_spans)
    matched = sum(1 for anc in required_anchors if str(anc).strip().lower() in cited_low)
    return {
        "anchor_hit": matched >= 1,
        "anchor_recall": round(matched / len(required_anchors), 5),
        "n_required": len(required_anchors),
        "n_matched": matched,
    }
