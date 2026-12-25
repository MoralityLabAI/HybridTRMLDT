"""Pure stdlib, zero-oracle verbatim proof-span parser & verifier for CONSTELLATION-06.

Enforces:
  1. Strict single-object JSON parsing (`{"binding": bool, "verbatim_evidence": str}`),
     stripping optional `<think>...</think>` blocks.
  2. Exact UTF-8 verbatim substring grounding (`quote in passage`, `len(quote) >= 15`),
     recording `[char_start, char_end]` and SHA-256 hash — rejecting ellipsis splicing
     in strict mode.
  3. Diagnostic `allow_ordered_ellipsis` mode (isolated ablation for BLC-22's ellipsis finding):
     permits `...` / `…` ONLY when >= 2 verbatim chunks (len >= 10 each) occur strictly in order.
  4. Zero-oracle self-contradiction guard: rejects `ACTIVE` claims whose cited verbatim quote
     contains an explicit repeal/void/impeachment phrase (never reads any ground-truth label!).
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any

MIN_STRICT_QUOTE_LEN = 15
MIN_ELLIPSIS_PART_LEN = 10

# Pure lexical self-contradiction cues (checked ONLY against the model's own cited span text)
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
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_json_extraction(raw: str) -> dict[str, Any] | None:
    """Strictly parse a single JSON object containing bool `binding` and optional `verbatim_evidence`."""
    if not isinstance(raw, str):
        return None
    clean = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    m = re.search(r"\{[^{}]*\}", clean, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("binding"), bool):
        return None
    return obj


def _match_strict_span(passage: str, quote: str) -> tuple[bool, list[int] | None, str | None]:
    q = quote.strip()
    if len(q) < MIN_STRICT_QUOTE_LEN:
        return False, None, None
    if "..." in q or "…" in q:
        return False, None, None
    idx = passage.find(q)
    if idx < 0:
        return False, None, None
    end = idx + len(q)
    assert passage[idx:end] == q
    return True, [idx, end], _sha256_text(q)


def _match_ordered_ellipsis_span(passage: str, quote: str) -> tuple[bool, list[list[int]] | None, str | None]:
    q = quote.strip()
    parts = [p.strip() for p in re.split(r"\.{3}|…", q) if p.strip()]
    if len(parts) < 2 or any(len(p) < MIN_ELLIPSIS_PART_LEN for p in parts):
        return False, None, None
    spans: list[list[int]] = []
    cursor = 0
    for p in parts:
        idx = passage.find(p, cursor)
        if idx < 0:
            return False, None, None
        spans.append([idx, idx + len(p)])
        cursor = idx + len(p)
    joined_digest = _sha256_text("||".join(parts))
    return True, spans, joined_digest


def verify_autonomous_proof_span(
    passage: str,
    raw_output: str,
    *,
    allow_ordered_ellipsis: bool = False,
    check_self_contradiction: bool = True,
) -> dict[str, Any]:
    """Zero-oracle deterministic verifier for one autonomous model JSON proof-span response."""
    obj = parse_json_extraction(raw_output)
    if obj is None:
        return {
            "json_valid": False,
            "predicted_status": "ABSTAIN",
            "predicted_binding": None,
            "quote": "",
            "strict_verbatim_ok": False,
            "ellipsis_ordered_ok": False,
            "ellipsis_spliced": False,
            "span_verified": False,
            "char_spans": [],
            "content_sha256": None,
            "self_contradictory_active": False,
            "void_has_cue": False,
            "accepted": False,
            "reject_reason": "invalid_json",
        }

    pred_bind = bool(obj["binding"])
    pred_status = "ACTIVE" if pred_bind else "VOID"
    quote = str(obj.get("verbatim_evidence", "")).strip()
    has_ellipsis = ("..." in quote) or ("…" in quote)

    strict_ok, strict_span, strict_sha = _match_strict_span(passage, quote)
    ell_ok = False
    ell_spans: list[list[int]] | None = None
    ell_sha: str | None = None
    if not strict_ok and has_ellipsis:
        ell_ok, ell_spans, ell_sha = _match_ordered_ellipsis_span(passage, quote)

    span_verified = strict_ok or (allow_ordered_ellipsis and ell_ok)
    char_spans: list[list[int]] = [strict_span] if strict_span is not None else (ell_spans or [])
    digest = strict_sha if strict_span is not None else ell_sha

    low_q = quote.lower()
    self_contra_active = bool(pred_bind and any(cue in low_q for cue in _VOIDING_CUES))
    void_has_cue = bool((not pred_bind) and any(cue in low_q for cue in _VOID_EXPLANATION_CUES))

    if not span_verified:
        reject_reason = "ellipsis_spliced_disallowed" if ell_ok and not allow_ordered_ellipsis else "non_verbatim_or_short_quote"
        accepted = False
    elif check_self_contradiction and self_contra_active:
        reject_reason = "self_contradictory_active_citing_voiding_span"
        accepted = False
    else:
        reject_reason = "accepted"
        accepted = True

    return {
        "json_valid": True,
        "predicted_status": pred_status,
        "predicted_binding": pred_bind,
        "quote": quote,
        "strict_verbatim_ok": strict_ok,
        "ellipsis_ordered_ok": ell_ok,
        "ellipsis_spliced": has_ellipsis,
        "span_verified": span_verified,
        "char_spans": char_spans,
        "content_sha256": digest,
        "self_contradictory_active": self_contra_active,
        "void_has_cue": void_has_cue,
        "accepted": accepted,
        "reject_reason": reject_reason,
    }
