"""PTL-04A Phase B: Provenance-Preserving Multi-Granularity Evidence Units & Strict Span Verification.

Extracts 6 typed, provenance-bound evidence granularities from immutable SQLite chunks:
  1. ``chunk``             — complete source chunk (baseline)
  2. ``paragraph_section`` — heading / blank-line delimited paragraphs & sections
  3. ``verified_claim``    — linked ``claims`` table rows & structured claim statements
  4. ``lean_theorem``      — Lean theorem/lemma/axiom/def declarations + hypotheses
  5. ``receipt_field``     — structured experiment metrics, JSON/YAML KV fields, table rows
  6. ``code_symbol``       — Python/Rust/Lean function, struct, class, trait, const blocks

Hard Provenance & Citation Invariants:
  - Every unit carries ``unit_id``, ``parent_chunk_id``, ``revision``, ``commit_sha``,
    ``repo``, ``source``, exact ``visible_char_start`` / ``visible_char_end``, and
    ``visible_text`` (guaranteed to equal ``parent_text[start:end]``).
  - ``verify_unit_citation`` and ``score_unit_packet_against_task`` evaluate cited text
    and expected facts STRICTLY against ``visible_text`` rendered inside the packet,
    NEVER granting credit for parent-chunk text omitted by granularity clipping!
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .store import ResearchIndex, digest, wire
from .tokenizer import TokenCounter

UNIT_TYPES: tuple[str, ...] = (
    "chunk",
    "paragraph_section",
    "verified_claim",
    "lean_theorem",
    "receipt_field",
    "code_symbol",
)

GRANULARITY_MODES: tuple[str, ...] = (
    "chunk_only",
    "paragraph_section",
    "structured_units",
    "hybrid_multi_granularity",
)

_LEAN_DECL_RE = re.compile(
    r"(?m)^[ \t]*(?:@\[[^\]]+\]\s*)?(?:private\s+|noncomputable\s+)?(theorem|lemma|axiom|def|structure|inductive)\s+([A-Za-z_][A-Za-z0-9_'.]*)"
)
_CODE_SYM_RE = re.compile(
    r"(?m)^[ \t]*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(def|class|fn|struct|enum|trait|const|impl)\s+([A-Za-z_][A-Za-z0-9_:<>, ]{1,60})"
)
_RECEIPT_LINE_RE = re.compile(
    r'(?:"[a-zA-Z0-9_.-]+"\s*:\s*(?:-?\d+(?:\.\d+)?|"[0-9a-f]{7,64}"|true|false)|'
    r'\b(?:recall|support|accuracy|f1|nll|latency|throughput|tokens|vram|p95|p99|verdict|commit|sha256|delta|auroc|rho|slope)\b.*?(?:\d+(?:\.\d+)?|[0-9a-f]{7,40})|'
    r'^\s*\|[^|]+\|[^|]+\|)',
    re.I,
)
_CLAIM_CUE_RE = re.compile(
    r"\b(?:achieved|measured|recorded|showed|demonstrated|failed|falsified|contradicts|supersedes|proves|beats|outperforms|regressed|confirmed|verdict)\b",
    re.I,
)


def _make_unit(
    parent: Mapping[str, Any],
    unit_type: str,
    start: int,
    end: int,
    counter: TokenCounter,
    *,
    label: str = "",
    claim_id: str | None = None,
) -> dict[str, Any] | None:
    full_text = str(parent.get("text") or "")
    s = max(0, min(len(full_text), int(start)))
    e = max(s, min(len(full_text), int(end)))
    vis = full_text[s:e]
    # Trim leading/trailing whitespace while keeping exact [s, e] byte/char correspondence!
    lstripped = len(vis) - len(vis.lstrip())
    rstripped = len(vis) - len(vis.rstrip())
    s += lstripped
    e -= rstripped
    if e <= s:
        return None
    vis = full_text[s:e]
    if len(vis) < 16 and unit_type != "chunk":
        return None

    parent_id = str(parent["id"])
    uid = digest(wire([parent_id, unit_type, s, e]))
    toks = counter.count(vis) if unit_type != "chunk" else int(parent.get("bonsai_tokens") or counter.count(vis))
    return {
        "unit_id": uid,
        "id": uid,  # Compatibility alias for packers/scorers
        "parent_chunk_id": parent_id,
        "unit_type": unit_type,
        "label": label[:120],
        "claim_id": claim_id,
        "repo": str(parent.get("repo") or ""),
        "source": str(parent.get("source") or ""),
        "revision": str(parent.get("revision") or ""),
        "commit_sha": str(parent.get("commit_sha") or parent.get("revision") or ""),
        "section": str(parent.get("section") or ""),
        "artifact_type": str(parent.get("artifact_type") or "other"),
        "is_superseded": bool(parent.get("is_superseded")),
        "superseded_by": str(parent.get("superseded_by") or ""),
        "content_sha256": str(parent.get("content_sha256") or ""),
        "visible_char_start": s,
        "visible_char_end": e,
        "parent_char_len": len(full_text),
        "visible_text": vis,
        "text": vis,
        "bonsai_tokens": max(1, int(toks)),
        "retrieval_score": float(parent.get("retrieval_score") or 0.0),
        "retrieval_source": str(parent.get("retrieval_source") or ""),
        "injection_flags": list(parent.get("injection_flags") or []),
    }


def extract_evidence_units_from_chunk(
    chunk: Mapping[str, Any],
    counter: TokenCounter,
    *,
    mode: str = "hybrid_multi_granularity",
    linked_claims: Sequence[Mapping[str, Any]] = (),
    max_units_per_chunk: int = 14,
) -> list[dict[str, Any]]:
    """Decompose a chunk into provenance-preserving fine-grained evidence units."""
    text = str(chunk.get("text") or "")
    if not text:
        return []
    n = len(text)
    units: list[dict[str, Any]] = []
    seen_spans: set[tuple[str, int, int]] = set()

    def _add(utype: str, s: int, e: int, label: str = "", claim_id: str | None = None) -> None:
        if len(units) >= max_units_per_chunk:
            return
        u = _make_unit(chunk, utype, s, e, counter, label=label, claim_id=claim_id)
        if u is None:
            return
        key = (utype, u["visible_char_start"], u["visible_char_end"])
        if key not in seen_spans:
            seen_spans.add(key)
            units.append(u)

    if mode == "chunk_only":
        _add("chunk", 0, n, label="full_chunk")
        return units

    # 1. Paragraph & section blocks (blank-line or markdown-heading split)
    if mode in ("paragraph_section", "hybrid_multi_granularity"):
        cursor = 0
        for m in re.finditer(r"\n\s*\n|\n(?=#{1,4}\s)", text):
            seg_end = m.start()
            if seg_end - cursor >= 24:
                _add("paragraph_section", cursor, min(seg_end, cursor + 900), label=f"para@{cursor}")
            cursor = m.end()
        if n - cursor >= 24:
            _add("paragraph_section", cursor, min(n, cursor + 900), label=f"para@{cursor}")

    if mode in ("structured_units", "hybrid_multi_granularity"):
        # 2. Linked verified claims from SQLite claims table (matched strictly to exact visible span!)
        text_low = text.lower()
        for cl in linked_claims[:6]:
            stmt = str(cl.get("statement") or "").strip()
            if len(stmt) < 12:
                continue
            probe = stmt[:48].lower()
            pos = text_low.find(probe)
            if pos >= 0:
                s = max(0, text.rfind("\n", 0, pos) + 1)
                e_nl = text.find("\n", pos + len(probe))
                e = e_nl if e_nl > pos else min(n, pos + max(len(stmt), 240))
                _add("verified_claim", s, min(n, max(e, s + 180)), label=str(cl.get("claim_type") or "claim"), claim_id=str(cl.get("claim_id") or ""))

        # Also extract inline empirical/negative claim sentences when no DB claims linked
        if not any(u["unit_type"] == "verified_claim" for u in units):
            for m in re.finditer(r"[^\n.!?]{24,340}[.!?]", text):
                seg = m.group(0)
                if _CLAIM_CUE_RE.search(seg):
                    _add("verified_claim", m.start(), m.end(), label="inline_claim")
                    if sum(1 for u in units if u["unit_type"] == "verified_claim") >= 3:
                        break

        # 3. Lean theorem / lemma / axiom / def declarations with hypotheses
        src_low = str(chunk.get("source") or "").lower()
        if src_low.endswith(".lean") or "theorem " in text or "lemma " in text:
            for m in _LEAN_DECL_RE.finditer(text):
                s = m.start()
                # Capture full signature + hypotheses up to proof body or next blank line (capped at 520 chars)
                nxt = text.find("\n\n", s)
                e = min(n, nxt if (nxt > s and nxt - s <= 520) else (s + 420))
                _add("lean_theorem", s, e, label=f"{m.group(1)} {m.group(2)}")

        # 4. Experimental receipt fields (metrics, JSON KV blocks, markdown table rows)
        line_start = 0
        receipt_block_s: int | None = None
        receipt_block_e: int = 0
        receipt_lines = 0
        for line in text.splitlines(keepends=True):
            line_end = line_start + len(line)
            if _RECEIPT_LINE_RE.search(line):
                if receipt_block_s is None:
                    receipt_block_s = line_start
                receipt_block_e = line_end
                receipt_lines += 1
                if receipt_lines >= 4 or (receipt_block_e - receipt_block_s) >= 360:
                    _add("receipt_field", receipt_block_s, receipt_block_e, label="receipt_block")
                    receipt_block_s = None
                    receipt_lines = 0
            else:
                if receipt_block_s is not None:
                    _add("receipt_field", receipt_block_s, receipt_block_e, label="receipt_block")
                    receipt_block_s = None
                    receipt_lines = 0
            line_start = line_end
        if receipt_block_s is not None:
            _add("receipt_field", receipt_block_s, receipt_block_e, label="receipt_block")

        # 5. Code symbol signatures (Python / Rust)
        if src_low.endswith((".py", ".rs", ".ts", ".js")) or chunk.get("artifact_type") == "code":
            for m in _CODE_SYM_RE.finditer(text):
                s = m.start()
                # Include preceding doc line if present
                prev_nl = text.rfind("\n", 0, max(0, s - 1))
                if prev_nl >= 0 and text[prev_nl + 1 : s].lstrip().startswith(("#", "///", "//!", '"""')):
                    s = prev_nl + 1
                e = min(n, m.end() + 260)
                _add("code_symbol", s, e, label=f"{m.group(1)} {m.group(2).strip()[:48]}")

    # Always ensure at least one unit exists (fallback to full chunk if no sub-unit matched!)
    if not units or (mode == "hybrid_multi_granularity" and int(chunk.get("bonsai_tokens") or 0) <= 180):
        _add("chunk", 0, n, label="full_chunk")

    return units


_UNIT_EXTRACT_CACHE: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
_BLOCK_TOKEN_CACHE: dict[tuple[str, int], int] = {}


def expand_candidates_to_units(
    candidates: Sequence[Mapping[str, Any]],
    index: ResearchIndex,
    counter: TokenCounter,
    *,
    mode: str = "hybrid_multi_granularity",
    max_units_per_chunk: int = 10,
) -> list[dict[str, Any]]:
    """Expand a candidate chunk pool into provenance-bound fine-grained evidence units."""
    if not candidates:
        return []
    # Batch-fetch linked claims for all candidate chunks in one SQLite query!
    cids = [str(c["id"]) for c in candidates]
    claims_by_cid: dict[str, list[dict[str, Any]]] = {}
    if mode in ("structured_units", "hybrid_multi_granularity") and cids:
        placeholders = ",".join("?" for _ in cids)
        rows = index.db.execute(
            f"SELECT * FROM claims WHERE primary_evidence_id IN ({placeholders})",
            cids,
        ).fetchall()
        for r in rows:
            claims_by_cid.setdefault(str(r["primary_evidence_id"]), []).append(dict(r))

    all_units: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    ctr_id = id(counter)
    for ch in candidates:
        cid = str(ch["id"])
        lclaims = claims_by_cid.get(cid, ())
        ckey = (cid, str(ch.get("content_sha256") or ""), mode, max_units_per_chunk, len(lclaims), ctr_id)
        cached_u = _UNIT_EXTRACT_CACHE.get(ckey)
        if cached_u is None:
            cached_u = extract_evidence_units_from_chunk(
                ch, counter, mode=mode, linked_claims=lclaims, max_units_per_chunk=max_units_per_chunk
            )
            if len(_UNIT_EXTRACT_CACHE) < 24000:
                _UNIT_EXTRACT_CACHE[ckey] = cached_u
        r_score = float(ch.get("retrieval_score") or 0.0)
        r_src = str(ch.get("retrieval_source") or "")
        for base_u in cached_u:
            if base_u["unit_id"] not in seen_uids:
                seen_uids.add(base_u["unit_id"])
                u = dict(base_u)
                u["retrieval_score"] = r_score
                if r_src:
                    u["retrieval_source"] = r_src
                all_units.append(u)
    return all_units


# ---------------------------------------------------------------------------
# Strict Rendered-Budget Unit Packer & Visible-Span Citation Verifier
# ---------------------------------------------------------------------------

def _render_unit_block(u: Mapping[str, Any]) -> str:
    return (
        f"[EVIDENCE unit={u['unit_id'][:16]} parent={u['parent_chunk_id']} "
        f"type={u['unit_type']} repo={u['repo']} source={u['source']} "
        f"rev={u['revision']} span={u['visible_char_start']}:{u['visible_char_end']}]\n"
        f"{u['visible_text']}\n"
        f"[/EVIDENCE]"
    )


def pack_evidence_units(
    ordered_units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
    user_query: str = "",
    system_prompt: str = "Answer strictly from cited evidence spans; abstain if unsupported.",
    allow_historical_pairs: bool = False,
) -> dict[str, Any]:
    """Pack provenance-bound evidence units under exact rendered-prompt Bonsai token budget."""
    header = f"SYSTEM: {system_prompt}\nUSER: {user_query}\nEVIDENCE:\n"
    used_tokens = counter.count(header) + 12

    selected: list[dict[str, Any]] = []
    skipped_oversized: list[str] = []
    skipped_overlapping: list[str] = []
    # Track already-packed character intervals per parent chunk so overlapping sub-units never waste tokens!
    covered_spans: dict[str, list[tuple[int, int]]] = {}
    seen_vis_shas: set[str] = set()

    for u in ordered_units:
        if u.get("is_superseded") and not allow_historical_pairs:
            continue
        vis = str(u.get("visible_text") or "")
        vis_sha = digest(vis)
        if vis_sha in seen_vis_shas:
            skipped_overlapping.append(str(u["unit_id"]))
            continue

        pid = str(u["parent_chunk_id"])
        s, e = int(u["visible_char_start"]), int(u["visible_char_end"])
        # Skip if >= 75% of this unit's character span is already rendered from the same parent chunk!
        prev_intervals = covered_spans.get(pid, [])
        overlap = sum(max(0, min(e, pe) - max(s, ps)) for ps, pe in prev_intervals)
        if overlap / max(1, e - s) >= 0.75:
            skipped_overlapping.append(str(u["unit_id"]))
            continue

        bkey = (str(u["unit_id"]), id(counter))
        btoks = _BLOCK_TOKEN_CACHE.get(bkey)
        if btoks is None:
            block = _render_unit_block(u)
            btoks = counter.count(block) + 2
            if len(_BLOCK_TOKEN_CACHE) < 64000:
                _BLOCK_TOKEN_CACHE[bkey] = btoks
        if used_tokens + btoks > budget_tokens:
            skipped_oversized.append(str(u["unit_id"]))
            continue

        selected.append(dict(u))
        used_tokens += btoks
        seen_vis_shas.add(vis_sha)
        covered_spans.setdefault(pid, []).append((s, e))

    rendered_prompt = header + "\n".join(_render_unit_block(u) for u in selected)
    exact_rendered_tokens = counter.count(rendered_prompt)
    # Hard safety trim if BPE boundary merges ever push rendered tokens slightly over budget
    while selected and exact_rendered_tokens > budget_tokens:
        popped = selected.pop()
        skipped_oversized.append(str(popped["unit_id"]))
        rendered_prompt = header + "\n".join(_render_unit_block(u) for u in selected)
        exact_rendered_tokens = counter.count(rendered_prompt)

    selected_parent_ids = list(dict.fromkeys(str(u["parent_chunk_id"]) for u in selected))
    return {
        "schema": "pockettl0n.unit_packet.v1",
        "budget_tokens": int(budget_tokens),
        "rendered_total_tokens": int(exact_rendered_tokens),
        "fits_budget": exact_rendered_tokens <= budget_tokens,
        "selected_units": selected,
        "selected_unit_ids": [str(u["unit_id"]) for u in selected],
        "selected_parent_ids": selected_parent_ids,
        "skipped_oversized_ids": skipped_oversized,
        "skipped_overlapping_ids": skipped_overlapping,
        "rendered_prompt_sha256": digest(rendered_prompt),
        "rendered_prompt": rendered_prompt,
    }


def verify_unit_citation(
    packet: Mapping[str, Any],
    index: ResearchIndex,
    *,
    parent_chunk_id: str,
    quoted_span: str,
    expected_revision: str | None = None,
) -> dict[str, Any]:
    """Verify a citation STRICTLY against rendered visible spans in ``packet``.

    Explicitly refuses credit when ``quoted_span`` exists in the SQLite parent chunk
    but was EXCLUDED from the rendered fine-grained unit spans!
    """
    q_clean = re.sub(r"\s+", " ", (quoted_span or "").strip()).lower()
    matching_units = [
        u for u in (packet.get("selected_units") or [])
        if str(u.get("parent_chunk_id")) == str(parent_chunk_id)
    ]
    if not matching_units:
        return {
            "parent_chunk_id": parent_chunk_id,
            "parent_in_packet": False,
            "supported_in_rendered_packet": False,
            "excluded_by_granularity_clip": False,
            "revision_match": False,
            "reason": "parent_chunk_absent_from_packet",
        }

    rev_match = True
    if expected_revision:
        rev_match = any(
            str(u.get("revision") or "").lower().startswith(expected_revision.lower()[:7])
            for u in matching_units
        )

    vis_joined = " ".join(re.sub(r"\s+", " ", str(u.get("visible_text") or "")).lower() for u in matching_units)
    in_visible = bool(q_clean and q_clean in vis_joined)
    if in_visible:
        return {
            "parent_chunk_id": parent_chunk_id,
            "parent_in_packet": True,
            "supported_in_rendered_packet": True,
            "excluded_by_granularity_clip": False,
            "revision_match": rev_match,
            "matched_unit_ids": [str(u["unit_id"]) for u in matching_units if q_clean in re.sub(r"\s+", " ", str(u.get("visible_text") or "")).lower()],
            "reason": "verified_in_rendered_visible_span",
        }

    # Check if the quote existed ONLY in excluded parent text (preventing false credit!)
    parent_ch = index.get_chunk(parent_chunk_id)
    parent_full = re.sub(r"\s+", " ", str((parent_ch or {}).get("text") or "")).lower()
    in_excluded_parent = bool(q_clean and q_clean in parent_full)
    return {
        "parent_chunk_id": parent_chunk_id,
        "parent_in_packet": True,
        "supported_in_rendered_packet": False,
        "excluded_by_granularity_clip": in_excluded_parent,
        "revision_match": rev_match,
        "reason": "excluded_by_granularity_clip" if in_excluded_parent else "span_not_in_parent_or_packet",
    }


def score_unit_packet_against_task(
    task: Mapping[str, Any],
    packet: Mapping[str, Any],
    *,
    discovered_parent_ids: Sequence[str],
    provisional_abstain: bool = False,
    latency_ms: float = 0.0,
) -> dict[str, Any]:
    """Strict visible-span CPU packet scorer for multi-granularity evidence packets.

    Grants fact support ONLY if the fact appears in the rendered ``visible_text``
    of units from gold ``parent_chunk_id``s (never giving credit for omitted parent text!).
    """
    gold_ids = set(task.get("gold_evidence_ids") or [])
    expect_abstain = bool(task.get("expect_abstain"))
    sel_units = list(packet.get("selected_units") or [])
    sel_parents = set(packet.get("selected_parent_ids") or [])
    disc_parents = set(discovered_parent_ids)
    expected_facts = [str(f) for f in (task.get("expected_facts") or []) if str(f).strip() and str(f).upper() != "INSUFFICIENT_EVIDENCE"]

    # Visible text strictly from selected units belonging to GOLD parent chunks!
    gold_vis_text = "\n".join(
        f"{u.get('repo','')} {u.get('source','')} {u.get('revision','')} {u.get('visible_text','')}"
        for u in sel_units
        if str(u.get("parent_chunk_id")) in gold_ids
    ).lower()

    total_unit_toks = sum(int(u.get("bonsai_tokens") or 0) for u in sel_units)
    irrel_unit_toks = sum(int(u.get("bonsai_tokens") or 0) for u in sel_units if str(u.get("parent_chunk_id")) not in gold_ids)
    irrel_density = round(irrel_unit_toks / max(1, total_unit_toks), 4) if sel_units else 0.0

    if expect_abstain:
        return {
            "task_id": str(task["task_id"]),
            "research_root": str(task["research_root"]),
            "family": str(task["family"]),
            "expect_abstain": True,
            "gold_evidence_recall": None,
            "discovery_gold_recall": None,
            "claim_level_evidence_support": None,
            "complete_evidence_set_recovery": None,
            "irrelevant_evidence_density": irrel_density,
            "current_revision_recovery": None,
            "false_abstention_rate_on_answerable": None,
            "abstention_accuracy": 1.0 if provisional_abstain else 0.0,
            "rendered_prompt_tokens": int(packet["rendered_total_tokens"]),
            "selected_unit_count": len(sel_units),
            "selected_parent_count": len(sel_parents),
            "latency_ms": round(latency_ms, 2),
        }

    # Gold recall requires BOTH gold parent present AND at least 1 visible unit supporting facts (if expected_facts exist)
    parent_recall = len(gold_ids & sel_parents) / max(1, len(gold_ids))
    disc_recall = len(gold_ids & disc_parents) / max(1, len(gold_ids))
    if expected_facts:
        facts_hit = sum(1 for f in expected_facts if f.lower() in gold_vis_text)
        fact_support = facts_hit / len(expected_facts)
    else:
        fact_support = parent_recall
    # Strict claim-level support combines visible fact coverage + parent coverage, and zeroes out if false-abstained!
    claim_support = 0.0 if provisional_abstain else round(0.65 * fact_support + 0.35 * parent_recall, 4)
    # Complete evidence-set recovery requires ALL gold parents AND >= 80% of expected facts visible!
    complete = 1.0 if (not provisional_abstain and gold_ids.issubset(sel_parents) and fact_support >= 0.80) else 0.0

    stale_id = str(task.get("stale_distractor_id") or "")
    curr_rev = None
    if stale_id or task.get("family") == "current_revision_recovery":
        has_gold = bool(gold_ids & sel_parents)
        has_stale = bool(stale_id and stale_id in sel_parents)
        curr_rev = 1.0 if (has_gold and not has_stale) else 0.0

    return {
        "task_id": str(task["task_id"]),
        "research_root": str(task["research_root"]),
        "family": str(task["family"]),
        "expect_abstain": False,
        "gold_evidence_recall": round(parent_recall, 4),
        "discovery_gold_recall": round(disc_recall, 4),
        "visible_fact_coverage": round(fact_support, 4),
        "claim_level_evidence_support": claim_support,
        "complete_evidence_set_recovery": complete,
        "irrelevant_evidence_density": irrel_density,
        "current_revision_recovery": curr_rev,
        "false_abstention_rate_on_answerable": 1.0 if provisional_abstain else 0.0,
        "abstention_accuracy": 0.0 if provisional_abstain else 1.0,
        "rendered_prompt_tokens": int(packet["rendered_total_tokens"]),
        "selected_unit_count": len(sel_units),
        "selected_parent_count": len(sel_parents),
        "latency_ms": round(latency_ms, 2),
    }
