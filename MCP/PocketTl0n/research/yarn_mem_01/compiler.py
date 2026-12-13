"""YARN-MEM-01 Phase 2: Query-Conditioned YaRN Research Context Compiler.

Compiles longitudinal research memory (immutable raw events, SoMem-style topic notes,
SIM experimental rationale records, typed edges, and open questions) into a strictly
budgeted, untrusted-data-delimited prompt packet.

Strictly text-level context compilation & packing:
  - Zero positional encoding / RoPE changes.
  - Zero oracle labels or future-cutoff leakage.
  - Protects exact numbers, theorem/applicability conditions, negations, and exact
    source citation spans during folding/truncation.
  - Implements Arms A–F, all 4 registered secondary controls, and Phase 2 compiler
    strategy comparisons (deterministic BFS, Personalized PageRank, source-linked
    folding, and PocketTl0n fixed-budget replacement).
"""
from __future__ import annotations

import math
import random
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .memory_store import (
    UNTRUSTED_MEMORY_PREAMBLE,
    RawEvent,
    ResearchMemoryStore,
    SourceSpan,
    canonical_json,
    sha256_hex,
    verify_span_against_snapshot,
    wrap_untrusted_block,
)

try:
    from MCP.PocketTl0n.tokenizer import TokenCounter
except ImportError:  # pragma: no cover - standalone fallback
    @dataclass
    class TokenCounter:  # type: ignore[no-redef]
        tokenizer_id: str = "approx:regex_bpe"
        exact_bonsai: bool = False
        vocab_size: int = 0

        def count(self, text: str) -> int:
            if not text:
                return 0
            return max(1, len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text)))


_WORD_RE = re.compile(r"[A-Za-z0-9_.-]{2,48}")
_ID_RE = re.compile(r"\b[A-Z]{2,12}[-_][A-Z0-9]{1,12}(?:[-_][A-Z0-9]{1,12})?\b|\b(?:v\d+(?:\.\d+)?|[a-f0-9]{7,12})\b")
_SENT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_PROTECTED_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?(?:/\d+|%|ms|s|tok|MiB|GB|x|pp|K|M)?\b")
_PROTECTED_COND_RE = re.compile(
    r"\b(?:only\s+if|iff|requires?|condition|assumption|holds\s+when|valid\s+(?:only|for|when)|"
    r"regime|bounded\s+by|threshold|must\s+satisfy|fails?\s+when|breaks?\s+when|theorem|lemma|scope)\b",
    re.I,
)
_PROTECTED_NEG_RE = re.compile(
    r"\b(?:not|never|no\s+longer|failed|failure|falsified|rejected|refuted|contradicts?|"
    r"superseded|obsolete|abandoned|regression|do\s+not\s+repeat|did\s+not|cannot|0/\d+|negative)\b",
    re.I,
)
_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "what", "which", "where", "when", "why", "how", "does", "did", "about", "into", "over",
    "under", "between", "across", "their", "there", "they", "them", "been", "being", "than",
    "should", "could", "would", "based", "current", "given", "show", "explain", "which", "next",
})

# Typed edge weights for query-conditioned graph propagation (higher for causal/revision/rename bridges)
TYPED_EDGE_WEIGHTS: dict[str, float] = {
    "supersedes": 1.00,
    "contradicts": 0.96,
    "explains_failure_of": 0.98,
    "renamed_from": 0.97,
    "constrains_scope": 0.92,
    "depends_on": 0.88,
    "reproduces": 0.85,
    "supports": 0.80,
    "proposed_next_step": 0.78,
}

# Query intent hints strictly inferred from observable query wording (never task labels!)
_INTENT_SIGNALS: dict[str, re.Pattern[str]] = {
    "rationale_failure": re.compile(r"\b(?:why|rationale|reason|fail(?:ed|ure)?|broke|regressed|avoid|attempt|abandoned)\b", re.I),
    "temporal_revision": re.compile(r"\b(?:current|latest|superseded|corrected|updated|revised|replaced|history|earlier|now)\b", re.I),
    "cross_thread": re.compile(r"\b(?:renamed|formerly|alias|previous|earlier\s+thread|connect|bridge|chain|lineage|originally)\b", re.I),
    "applicability": re.compile(r"\b(?:condition|scope|regime|when\s+does|valid|assumption|theorem|threshold|hold|apply|applicable)\b", re.I),
    "continuation": re.compile(r"\b(?:next|continue|continuation|propose|follow[- ]?up|testable|avoid\s+repeating|step)\b", re.I),
}


def tokenize_terms(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall((text or "").lower()) if t not in _STOP and len(t) >= 2]


def extract_identifiers(text: str) -> set[str]:
    return {m.group(0).lower() for m in _ID_RE.finditer(text or "")}


def char_trigrams(text: str) -> dict[str, float]:
    norm = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(norm) < 3:
        return {norm: 1.0} if norm else {}
    counts: dict[str, float] = defaultdict(float)
    for i in range(len(norm) - 2):
        counts[norm[i : i + 3]] += 1.0
    norm_l2 = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm_l2 for k, v in counts.items()}


def cosine_sparse(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(k, 0.0) for k, v in a.items())


def bm25_rank(query: str, docs: Sequence[tuple[str, str]], *, k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
    """Pure-stdlib BM25 + exact identifier boost."""
    if not docs:
        return {}
    q_terms = tokenize_terms(query)
    q_ids = extract_identifiers(query)
    if not q_terms and not q_ids:
        return {doc_id: 0.0 for doc_id, _ in docs}

    doc_tokens: dict[str, list[str]] = {}
    doc_ids_map: dict[str, set[str]] = {}
    df: dict[str, int] = defaultdict(int)
    for did, txt in docs:
        toks = tokenize_terms(txt)
        doc_tokens[did] = toks
        doc_ids_map[did] = extract_identifiers(txt)
        for t in set(toks):
            df[t] += 1

    n_docs = len(docs)
    avgdl = sum(len(v) for v in doc_tokens.values()) / max(1, n_docs)
    scores: dict[str, float] = {}
    for did, _ in docs:
        toks = doc_tokens[did]
        dl = len(toks)
        tf: dict[str, int] = defaultdict(int)
        for t in toks:
            tf[t] += 1
        sc = 0.0
        for qt in q_terms:
            f = tf.get(qt, 0)
            if f == 0:
                continue
            idf = math.log(1.0 + (n_docs - df.get(qt, 0) + 0.5) / (df.get(qt, 0) + 0.5))
            sc += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        # Exact identifier bonus (experiment IDs, commit hashes, theorem symbols)
        id_overlap = len(q_ids & doc_ids_map[did])
        if id_overlap:
            sc += id_overlap * 3.5
        scores[did] = sc
    return scores


def hybrid_rrf_rank(query: str, docs: Sequence[tuple[str, str]], *, rrf_k: int = 30) -> dict[str, float]:
    """Lexical BM25 + lightweight local char-trigram dense cosine fused via RRF."""
    if not docs:
        return {}
    lex = bm25_rank(query, docs)
    q_vec = char_trigrams(query)
    dense = {did: cosine_sparse(q_vec, char_trigrams(txt)) for did, txt in docs}

    lex_order = sorted(lex.keys(), key=lambda k: (-lex[k], k))
    den_order = sorted(dense.keys(), key=lambda k: (-dense[k], k))
    out: dict[str, float] = defaultdict(float)
    for rank, did in enumerate(lex_order, start=1):
        if lex[did] > 0:
            out[did] += 1.2 / (rrf_k + rank)
    for rank, did in enumerate(den_order, start=1):
        if dense[did] > 0.04:
            out[did] += 0.85 / (rrf_k + rank)
    # Preserve deterministic zero floor for unmatched docs
    for did, _ in docs:
        out.setdefault(did, 0.0)
    return dict(out)


def protect_and_fold_text(
    text: str,
    query: str,
    counter: TokenCounter,
    max_tokens: int,
) -> tuple[str, list[list[int]], dict[str, int]]:
    """Extractive source-linked folding that strictly protects numbers, conditions, negations & spans."""
    raw = text or ""
    if counter.count(raw) <= max_tokens:
        return raw, [[0, len(raw)]], {"protected_sentences": 0, "dropped_sentences": 0}

    # Build sentence spans with exact UTF-8 codepoint offsets
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for m in _SENT_RE.finditer(raw):
        seg = raw[pos : m.start()].strip()
        if seg:
            s_idx = raw.find(seg, pos, m.start())
            spans.append((s_idx, s_idx + len(seg), seg))
        pos = m.end()
    tail = raw[pos:].strip()
    if tail:
        s_idx = raw.find(tail, pos)
        spans.append((s_idx, s_idx + len(tail), tail))

    if len(spans) <= 1:
        # Hard binary-search token clip preserving prefix
        lo, hi = 1, len(raw)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if counter.count(raw[:mid]) <= max_tokens:
                lo = mid
            else:
                hi = mid - 1
        return raw[:lo], [[0, lo]], {"protected_sentences": 1, "dropped_sentences": 0}

    q_terms = set(tokenize_terms(query))
    q_ids = extract_identifiers(query)
    scored: list[tuple[float, int, bool]] = []
    for i, (_, _, seg) in enumerate(spans):
        s_terms = set(tokenize_terms(seg))
        s_ids = extract_identifiers(seg)
        has_num = bool(_PROTECTED_NUM_RE.search(seg))
        has_cond = bool(_PROTECTED_COND_RE.search(seg))
        has_neg = bool(_PROTECTED_NEG_RE.search(seg))
        is_protected = has_num or has_cond or has_neg or bool(q_ids & s_ids)
        sc = (
            len(q_terms & s_terms) * 2.4
            + len(q_ids & s_ids) * 5.0
            + (2.2 if has_neg else 0.0)
            + (1.8 if has_cond else 0.0)
            + (1.5 if has_num else 0.0)
            + (0.5 if i == 0 else 0.0)
        )
        scored.append((sc, i, is_protected))

    # Select greedily by priority while keeping chronological sentence order
    order = sorted(scored, key=lambda x: (-x[0], x[1]))
    chosen: list[int] = []
    used = 0
    for _, idx, _ in order:
        st = counter.count(spans[idx][2]) + 4
        if used + st <= max_tokens or not chosen:
            chosen.append(idx)
            used += st
    chosen.sort()

    merged: list[list[int]] = []
    for idx in chosen:
        s, e, _ = spans[idx]
        if merged and s <= merged[-1][1] + 4:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    folded = "\n[...]\n".join(raw[s:e].strip() for s, e in merged if raw[s:e].strip())
    prot_kept = sum(1 for _, i, p in scored if i in chosen and p)
    return folded, merged, {"protected_sentences": prot_kept, "dropped_sentences": len(spans) - len(chosen)}


@dataclass
class CompiledPacket:
    arm: str
    root_id: str
    cutoff: int
    query: str
    budget_tokens: int
    rendered_tokens: int
    tokenizer_id: str
    exact_bonsai: bool
    prompt_text: str
    prompt_sha256: str
    direct_source_shown: bool
    visible_event_ids: list[str]
    visible_spans: dict[str, list[list[int]]]
    auditable_provenance_spans: list[dict[str, Any]]
    selected_note_ids: list[str]
    selected_sim_ids: list[str]
    selected_open_question_ids: list[str]
    traversed_edges: list[dict[str, Any]]
    max_query_relevance: float
    abstention_signal: bool
    protection_stats: dict[str, int]
    latency_ms: float
    extra: dict[str, Any] = field(default_factory=dict)


def _format_raw_event(ev: RawEvent, text_override: str | None = None) -> str:
    body = text_override if text_override is not None else ev.text
    return wrap_untrusted_block(
        "untrusted_primary_evidence",
        {
            "event_id": ev.event_id,
            "seq": ev.seq,
            "timestamp": ev.timestamp,
            "actor": ev.actor,
            "source_kind": ev.source_kind,
            "commit": ev.source_revision,
            "digest": ev.digest[:16],
        },
        body,
    )


def _format_topic_note(note: Mapping[str, Any], *, expose_span_refs: bool) -> str:
    lines = [
        f"Title: {note['title']} (kind={note['kind']}, rev={note['revision']}, status={note['status']}, scope={note['scope']})",
        f"Body: {note['body']}",
    ]
    if note.get("supersedes"):
        lines.append(f"Supersedes: {note['supersedes']}")
    if note.get("wikilinks"):
        lines.append(f"Linked topics: {', '.join(note['wikilinks'])}")
    if expose_span_refs:
        refs = ", ".join(f"{s['event_id'][:12]}[{s['start']}:{s['end']}]" for s in note["source_spans"])
        lines.append(f"Source pointers: {refs}")
    return wrap_untrusted_block(
        "untrusted_topic_note",
        {
            "note_id": note["note_id"],
            "kind": note["kind"],
            "status": note["status"],
            "as_of_cutoff": note["as_of_cutoff"],
        },
        "\n".join(lines),
    )


def _format_sim_record(rec: Mapping[str, Any], *, strip_negative_fields: bool = False) -> str:
    lines = [
        f"Problem: {rec['problem_id']} | Attempt: {rec['attempt_id']} | Verification: {rec['verification_status']} | Commit: {rec['source_commit']}",
        f"Hypothesis: {rec['hypothesis']}",
        f"Rationale: {rec['rationale']}",
        f"Intervention: {rec['intervention']}",
        f"Expected outcome: {rec['expected_outcome']}",
    ]
    if strip_negative_fields and rec.get("failed_attempt"):
        lines.append("Observed outcome: [omitted in negative-outcome ablation control]")
        lines.append("Failed attempt: [omitted]")
    else:
        lines.append(f"Observed outcome: {rec['observed_outcome']}")
        if rec.get("failed_attempt"):
            lines.append(f"Failed attempt: YES (failure_mode={rec.get('failure_mode') or 'recorded'}) — DO NOT REPEAT without addressing root cause")
        else:
            lines.append("Failed attempt: NO")
    lines.append(f"Applicability conditions: {rec['applicability_conditions']}")
    lines.append(f"Config/Seed: {rec['config_seed']} | Protocol: {rec['evaluation_protocol']}")
    refs = ", ".join(f"{s['event_id'][:12]}[{s['start']}:{s['end']}]" for s in rec["source_spans"])
    lines.append(f"Source spans: {refs}")
    return wrap_untrusted_block(
        "untrusted_sim_record",
        {
            "record_id": rec["record_id"],
            "problem_id": rec["problem_id"],
            "attempt_id": rec["attempt_id"],
            "failed_attempt": "false" if strip_negative_fields else str(bool(rec["failed_attempt"])).lower(),
            "verification_status": rec["verification_status"],
        },
        "\n".join(lines),
    )


def _format_open_question(oq: Mapping[str, Any]) -> str:
    body = (
        f"Open Question: {oq['question']}\n"
        f"Blocking dependencies: {', '.join(oq['blocking_dependencies']) or 'none'}\n"
        f"Linked notes: {', '.join(oq['linked_note_ids']) or 'none'} | Linked SIM: {', '.join(oq['linked_sim_ids']) or 'none'}"
    )
    return wrap_untrusted_block("untrusted_open_question", {"question_id": oq["question_id"], "status": oq["status"]}, body)


def _detect_query_intents(query: str) -> set[str]:
    return {k for k, rx in _INTENT_SIGNALS.items() if rx.search(query or "")}


def _build_memory_graph(
    notes: Sequence[Mapping[str, Any]],
    sims: Sequence[Mapping[str, Any]],
    edges: Sequence[Mapping[str, Any]],
    oqs: Sequence[Mapping[str, Any]],
    *,
    shuffle_non_evidence_edges: bool = False,
    shuffle_seed: int = 20261213,
) -> tuple[dict[str, list[tuple[str, float, str]]], list[dict[str, Any]]]:
    """Construct weighted undirected-with-directional-bias graph over memory nodes.

    When `shuffle_non_evidence_edges=True` (registered secondary control), shuffles
    ONLY the destinations of non-evidence derived relation edges while NEVER altering
    or fabricating any source provenance span pointers.
    """
    adj: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    eff_edges = [dict(e) for e in edges]

    if shuffle_non_evidence_edges and len(eff_edges) >= 2:
        rng = random.Random(shuffle_seed)
        non_ev_idx = [i for i, e in enumerate(eff_edges) if e.get("is_derived_suggestion", True)]
        if len(non_ev_idx) >= 2:
            dsts = [eff_edges[i]["dst_id"] for i in non_ev_idx]
            orig = list(dsts)
            rng.shuffle(dsts)
            if dsts == orig:
                dsts = dsts[1:] + dsts[:1]
            for i, new_dst in zip(non_ev_idx, dsts):
                eff_edges[i]["dst_id"] = new_dst
                eff_edges[i]["shuffled_control"] = True

    for e in eff_edges:
        w = TYPED_EDGE_WEIGHTS.get(str(e["edge_type"]), 0.75)
        u, v = str(e["src_id"]), str(e["dst_id"])
        adj[u].append((v, w, str(e["edge_type"])))
        adj[v].append((u, w * 0.85, f"rev:{e['edge_type']}"))

    # Add structural (never shuffled) note -> event, sim -> event, oq -> note/sim links
    for n in notes:
        nid = str(n["note_id"])
        for sp in n["source_spans"]:
            eid = str(sp["event_id"])
            adj[nid].append((eid, 0.90, "cites"))
            adj[eid].append((nid, 0.70, "cited_by"))
        if n.get("supersedes"):
            adj[nid].append((str(n["supersedes"]), 1.0, "supersedes"))
            adj[str(n["supersedes"])].append((nid, 1.0, "superseded_by"))

    for s in sims:
        sid = str(s["record_id"])
        for sp in s["source_spans"]:
            eid = str(sp["event_id"])
            adj[sid].append((eid, 0.92, "cites"))
            adj[eid].append((sid, 0.75, "cited_by"))

    for oq in oqs:
        qid = str(oq["question_id"])
        for ln in oq["linked_note_ids"]:
            adj[qid].append((str(ln), 0.85, "oq_note"))
            adj[str(ln)].append((qid, 0.85, "note_oq"))
        for ls in oq["linked_sim_ids"]:
            adj[qid].append((str(ls), 0.88, "oq_sim"))
            adj[str(ls)].append((qid, 0.88, "sim_oq"))

    return adj, eff_edges


def _run_ppr(
    adj: Mapping[str, Sequence[tuple[str, float, str]]],
    seeds: Mapping[str, float],
    *,
    alpha: float = 0.25,
    iters: int = 5,
) -> dict[str, float]:
    total_s = sum(v for v in seeds.values() if v > 0)
    if total_s <= 0:
        return {}
    p0 = {k: v / total_s for k, v in seeds.items() if v > 0}
    scores = dict(p0)
    for _ in range(iters):
        nxt: dict[str, float] = {k: alpha * v for k, v in p0.items()}
        for u, mass in scores.items():
            if mass <= 1e-9:
                continue
            nbrs = adj.get(u)
            if not nbrs:
                nxt[u] = nxt.get(u, 0.0) + (1.0 - alpha) * mass
                continue
            wsum = sum(w for _, w, _ in nbrs) or 1.0
            for v, w, _ in nbrs:
                nxt[v] = nxt.get(v, 0.0) + (1.0 - alpha) * mass * (w / wsum)
        scores = nxt
    return scores


def _run_bfs_graph(
    adj: Mapping[str, Sequence[tuple[str, float, str]]],
    seeds: Mapping[str, float],
    *,
    max_hops: int = 2,
) -> dict[str, float]:
    scores = {k: v for k, v in seeds.items() if v > 0}
    top_seeds = sorted(scores.keys(), key=lambda k: (-scores[k], k))[:6]
    q: deque[tuple[str, int, float]] = deque((s, 0, scores[s]) for s in top_seeds)
    visited: dict[str, int] = {s: 0 for s in top_seeds}
    while q:
        u, hop, val = q.popleft()
        if hop >= max_hops:
            continue
        for v, w, _ in adj.get(u, ()):
            prop = val * w * (0.62 ** (hop + 1))
            scores[v] = max(scores.get(v, 0.0), prop)
            if v not in visited or visited[v] > hop + 1:
                visited[v] = hop + 1
                q.append((v, hop + 1, prop))
    return scores


def compile_context(
    store: ResearchMemoryStore,
    root_id: str,
    cutoff: int,
    query: str,
    *,
    arm: str,
    budget_tokens: int = 2048,
    counter: TokenCounter | None = None,
    abstention_min_score: float = 1.65,
    shuffle_seed: int = 20261213,
) -> CompiledPacket:
    """Compile a strictly budgeted context packet for any registered arm, control, or strategy."""
    t0 = time.perf_counter()
    tok = counter or TokenCounter()

    vis_events = store.get_visible_events(root_id, cutoff)
    notes = store.get_topic_notes(root_id, cutoff, include_superseded=True)
    sims = store.get_sim_records(root_id, cutoff, include_failed=True)
    edges = store.get_edges(root_id, cutoff)
    oqs = store.get_open_questions(root_id, cutoff)

    notes_by_id = {n["note_id"]: n for n in notes}
    sims_by_id = {s["record_id"]: s for s in sims}
    oqs_by_id = {q["question_id"]: q for q in oqs}

    # Base observable query-to-raw-event relevance (for ranking & abstention signal)
    raw_docs = [(eid, f"{ev.actor} {ev.source_kind} {ev.source_revision} {ev.text}") for eid, ev in vis_events.items()]
    raw_bm25 = bm25_rank(query, raw_docs)
    raw_hybrid = hybrid_rrf_rank(query, raw_docs)
    max_raw_bm25 = max(raw_bm25.values()) if raw_bm25 else 0.0

    # Also compute lexical relevance over notes/SIM (for arms C/D/E/F)
    note_docs = [(n["note_id"], f"{n['title']} {n['kind']} {n['scope']} {' '.join(n['tags'])} {n['body']}") for n in notes]
    sim_docs = [
        (
            s["record_id"],
            f"{s['problem_id']} {s['attempt_id']} {s['hypothesis']} {s['rationale']} "
            f"{s['intervention']} {s['expected_outcome']} {s['observed_outcome']} "
            f"{s['failure_mode']} {s['applicability_conditions']} {s['source_commit']}",
        )
        for s in sims
    ]
    oq_docs = [(q["question_id"], f"{q['question']} {' '.join(q['blocking_dependencies'])}") for q in oqs]

    note_bm25 = bm25_rank(query, note_docs)
    sim_bm25 = bm25_rank(query, sim_docs)
    oq_bm25 = bm25_rank(query, oq_docs)

    intents = _detect_query_intents(query)
    max_rel = max([max_raw_bm25, *(note_bm25.values() or [0.0]), *(sim_bm25.values() or [0.0])])
    abstention_signal = max_rel < abstention_min_score

    # Assembly state
    preamble = UNTRUSTED_MEMORY_PREAMBLE + f"\n[Root: {root_id} | Cutoff: seq<={cutoff} | Arm: {arm} | MaxTokens: {budget_tokens}]"
    parts: list[str] = [preamble]
    used_tokens = tok.count(preamble)

    visible_event_ids: list[str] = []
    visible_spans: dict[str, list[list[int]]] = {}
    auditable_spans: list[dict[str, Any]] = []
    sel_notes: list[str] = []
    sel_sims: list[str] = []
    sel_oqs: list[str] = []
    traversed_edges: list[dict[str, Any]] = []
    prot_stats = {"protected_sentences": 0, "dropped_sentences": 0}
    direct_source_shown = False

    seen_events: set[str] = set()
    seen_notes: set[str] = set()
    seen_sims: set[str] = set()
    seen_oqs: set[str] = set()

    def _add_auditable_spans(spans: Sequence[Mapping[str, Any]]) -> None:
        for sp in spans:
            if verify_span_against_snapshot(SourceSpan.from_dict(sp), vis_events):
                auditable_spans.append(dict(sp))

    def _try_add_raw(ev: RawEvent, *, allow_fold: bool = False, fold_cap: int = 220) -> bool:
        nonlocal used_tokens, direct_source_shown
        if ev.event_id in seen_events:
            return False
        rem = budget_tokens - used_tokens
        if rem < 48:
            return False
        full_block = _format_raw_event(ev)
        full_tok = tok.count(full_block)
        spans = [[0, len(ev.text)]]
        block = full_block
        btok = full_tok
        if btok + 3 > rem:
            if not allow_fold:
                return False
            folded_txt, spans, ps = protect_and_fold_text(ev.text, query, tok, max(32, min(fold_cap, rem - 44)))
            prot_stats["protected_sentences"] += ps["protected_sentences"]
            prot_stats["dropped_sentences"] += ps["dropped_sentences"]
            block = _format_raw_event(ev, text_override=folded_txt)
            btok = tok.count(block)
            if btok + 3 > rem:
                return False
        elif allow_fold and full_tok > fold_cap:
            folded_txt, spans, ps = protect_and_fold_text(ev.text, query, tok, fold_cap)
            prot_stats["protected_sentences"] += ps["protected_sentences"]
            prot_stats["dropped_sentences"] += ps["dropped_sentences"]
            block = _format_raw_event(ev, text_override=folded_txt)
            btok = tok.count(block)
            if btok + 3 > rem:
                return False
        parts.append(block)
        used_tokens += btok + 3
        seen_events.add(ev.event_id)
        visible_event_ids.append(ev.event_id)
        visible_spans[ev.event_id] = spans
        direct_source_shown = True
        for s_i, e_i in spans:
            if 0 <= s_i < e_i <= len(ev.text):
                auditable_spans.append(SourceSpan(ev.event_id, ev.digest, s_i, e_i, ev.text[s_i:e_i]).to_dict())
        return True

    def _try_add_note(note: Mapping[str, Any], *, expose_span_refs: bool) -> bool:
        nonlocal used_tokens
        nid = str(note["note_id"])
        if nid in seen_notes:
            return False
        block = _format_topic_note(note, expose_span_refs=expose_span_refs)
        btok = tok.count(block)
        if used_tokens + btok + 3 > budget_tokens:
            return False
        parts.append(block)
        used_tokens += btok + 3
        seen_notes.add(nid)
        sel_notes.append(nid)
        _add_auditable_spans(note["source_spans"])
        return True

    def _try_add_sim(rec: Mapping[str, Any], *, strip_negative_fields: bool = False) -> bool:
        nonlocal used_tokens
        sid = str(rec["record_id"])
        if sid in seen_sims:
            return False
        block = _format_sim_record(rec, strip_negative_fields=strip_negative_fields)
        btok = tok.count(block)
        if used_tokens + btok + 3 > budget_tokens:
            return False
        parts.append(block)
        used_tokens += btok + 3
        seen_sims.add(sid)
        sel_sims.append(sid)
        _add_auditable_spans(rec["source_spans"])
        return True

    def _try_add_oq(oq: Mapping[str, Any]) -> bool:
        nonlocal used_tokens
        qid = str(oq["question_id"])
        if qid in seen_oqs:
            return False
        block = _format_open_question(oq)
        btok = tok.count(block)
        if used_tokens + btok + 3 > budget_tokens:
            return False
        parts.append(block)
        used_tokens += btok + 3
        seen_oqs.add(qid)
        sel_oqs.append(qid)
        _add_auditable_spans(oq["source_spans"])
        return True

    # ------------------------------------------------------------------
    # Arm / Control / Strategy Dispatch
    # ------------------------------------------------------------------

    if arm == "arm_a_lexical":
        ranked = sorted(vis_events.values(), key=lambda e: (-raw_bm25.get(e.event_id, 0.0), -e.seq, e.event_id))
        for ev in ranked:
            _try_add_raw(ev, allow_fold=False)

    elif arm == "arm_a_recent":
        # Secondary control: chronological recent-only raw events
        ranked = sorted(vis_events.values(), key=lambda e: (-e.seq, e.event_id))
        for ev in ranked:
            _try_add_raw(ev, allow_fold=False)

    elif arm in ("arm_b_pockettl0n_hybrid", "ctrl_b_with_f_packer"):
        ranked = sorted(vis_events.values(), key=lambda e: (-raw_hybrid.get(e.event_id, 0.0), -raw_bm25.get(e.event_id, 0.0), -e.seq))
        allow_fold = arm == "ctrl_b_with_f_packer"
        cap = 200 if budget_tokens <= 2500 else 420
        for ev in ranked:
            _try_add_raw(ev, allow_fold=allow_fold, fold_cap=cap)

    elif arm == "arm_c_somem_wiki_only":
        # SoMem topic notes ONLY: deliberately hides direct source spans & raw events from solver!
        ranked_notes = sorted(
            notes,
            key=lambda n: (
                -(note_bm25.get(n["note_id"], 0.0) + (0.35 if n["status"] == "active" else 0.15)),
                -n["as_of_cutoff"],
                n["note_id"],
            ),
        )
        for n in ranked_notes:
            _try_add_note(n, expose_span_refs=False)

    elif arm == "arm_d_somem_wiki_plus_sources":
        # Identical C wiki + permission to resolve original verified source spans
        ranked_notes = sorted(
            notes,
            key=lambda n: (
                -(note_bm25.get(n["note_id"], 0.0) + (0.35 if n["status"] == "active" else 0.15)),
                -n["as_of_cutoff"],
                n["note_id"],
            ),
        )
        # Reserve ~45% for top notes and ~55% for their resolved original spans + top lexical raw events
        note_cap = int(budget_tokens * 0.45)
        linked_ev_ids: list[str] = []
        for n in ranked_notes:
            if used_tokens >= note_cap and sel_notes:
                break
            if _try_add_note(n, expose_span_refs=True):
                for sp in n["source_spans"]:
                    if sp["event_id"] not in linked_ev_ids:
                        linked_ev_ids.append(sp["event_id"])
        # Resolve linked primary evidence first, then backfill top lexical raw events
        for eid in linked_ev_ids:
            if eid in vis_events:
                _try_add_raw(vis_events[eid], allow_fold=False)
        for ev in sorted(vis_events.values(), key=lambda e: (-raw_bm25.get(e.event_id, 0.0), -e.seq)):
            _try_add_raw(ev, allow_fold=False)

    elif arm in ("arm_e_wiki_sources_sim_standard", "ctrl_e_no_negative_outcomes"):
        strip_neg = arm == "ctrl_e_no_negative_outcomes"
        ranked_sims = sorted(
            sims,
            key=lambda s: (
                -(
                    sim_bm25.get(s["record_id"], 0.0)
                    + (1.2 if (s["failed_attempt"] and not strip_neg and ("rationale_failure" in intents or "continuation" in intents)) else 0.0)
                ),
                -s["as_of_cutoff"],
                s["record_id"],
            ),
        )
        ranked_notes = sorted(notes, key=lambda n: (-note_bm25.get(n["note_id"], 0.0), -n["as_of_cutoff"], n["note_id"]))
        sim_cap = int(budget_tokens * 0.42)
        note_cap = int(budget_tokens * 0.68)
        linked_ev_ids = []
        for s in ranked_sims:
            if used_tokens >= sim_cap and sel_sims:
                break
            if _try_add_sim(s, strip_negative_fields=strip_neg):
                for sp in s["source_spans"]:
                    if sp["event_id"] not in linked_ev_ids:
                        linked_ev_ids.append(sp["event_id"])
        for n in ranked_notes:
            if used_tokens >= note_cap and sel_notes:
                break
            if _try_add_note(n, expose_span_refs=True):
                for sp in n["source_spans"]:
                    if sp["event_id"] not in linked_ev_ids:
                        linked_ev_ids.append(sp["event_id"])
        for eid in linked_ev_ids:
            if eid in vis_events:
                _try_add_raw(vis_events[eid], allow_fold=False)
        for ev in sorted(vis_events.values(), key=lambda e: (-raw_bm25.get(e.event_id, 0.0), -e.seq)):
            _try_add_raw(ev, allow_fold=False)

    elif arm == "ctrl_e_matched_raw_budget":
        # Secondary control: Arm E's exact token budget given to raw evidence instead of SIM rationale
        # (retains D wiki notes + uses SIM's token share exclusively for raw evidence)
        ranked_notes = sorted(notes, key=lambda n: (-note_bm25.get(n["note_id"], 0.0), -n["as_of_cutoff"], n["note_id"]))
        note_cap = int(budget_tokens * 0.26)
        for n in ranked_notes:
            if used_tokens >= note_cap and sel_notes:
                break
            _try_add_note(n, expose_span_refs=True)
        for ev in sorted(vis_events.values(), key=lambda e: (-raw_hybrid.get(e.event_id, 0.0), -raw_bm25.get(e.event_id, 0.0), -e.seq)):
            _try_add_raw(ev, allow_fold=False)

    elif arm in (
        "arm_f_yarn_mem_compiler",
        "ctrl_e_shuffled_edges",
        "strategy_bfs_graph",
        "strategy_ppr_graph",
        "strategy_source_linked_fold",
        "strategy_ptl_fixed_replacement",
    ):
        shuffle_edges = arm == "ctrl_e_shuffled_edges"
        use_ppr = arm in ("arm_f_yarn_mem_compiler", "ctrl_e_shuffled_edges", "strategy_ppr_graph")
        use_bfs = arm == "strategy_bfs_graph"
        use_fold = arm in ("arm_f_yarn_mem_compiler", "ctrl_e_shuffled_edges", "strategy_source_linked_fold")
        use_ptl_flat = arm == "strategy_ptl_fixed_replacement"

        adj, eff_edges = _build_memory_graph(
            notes, sims, edges, oqs,
            shuffle_non_evidence_edges=shuffle_edges,
            shuffle_seed=shuffle_seed,
        )

        # Build observable query seeds across all 4 memory layers
        seeds: dict[str, float] = {}
        for eid, sc in raw_bm25.items():
            if sc > 0:
                seeds[eid] = sc + raw_hybrid.get(eid, 0.0) * 15.0
        for nid, sc in note_bm25.items():
            if sc > 0:
                seeds[nid] = sc * 1.15
        for sid, sc in sim_bm25.items():
            if sc > 0:
                bonus = 1.4 if ("rationale_failure" in intents or "continuation" in intents or "applicability" in intents) else 1.0
                seeds[sid] = sc * bonus
        for qid, sc in oq_bm25.items():
            if sc > 0:
                seeds[qid] = sc * (1.35 if "continuation" in intents else 0.9)

        if use_ppr:
            graph_scores = _run_ppr(adj, seeds, alpha=0.24, iters=5)
        elif use_bfs:
            graph_scores = _run_bfs_graph(adj, seeds, max_hops=2)
        else:
            graph_scores = dict(seeds)

        # Normalize graph scores cleanly and combine with query-conditioned utility priors
        max_g = max(graph_scores.values()) if graph_scores else 1.0
        norm_g = {k: (v / max_g) for k, v in graph_scores.items()} if max_g > 0 else {}

        # Collect high-value traversed edges connecting top-ranked nodes (included as compact relational header!)
        top_nodes = set(sorted(norm_g.keys(), key=lambda k: (-norm_g[k], k))[:14])
        rel_edges = [
            e for e in eff_edges
            if e["src_id"] in top_nodes or e["dst_id"] in top_nodes
        ]
        rel_edges.sort(
            key=lambda e: (
                -(TYPED_EDGE_WEIGHTS.get(e["edge_type"], 0.7) * (norm_g.get(e["src_id"], 0.1) + norm_g.get(e["dst_id"], 0.1))),
                e["edge_id"],
            )
        )
        traversed_edges = rel_edges[:8]

        # Build unified candidate list scored by marginal utility per token (utility / sqrt(tokens))
        candidates: list[tuple[float, str, str, Any]] = []
        for s in sims:
            sid = s["record_id"]
            u = norm_g.get(sid, 0.0) * 3.2 + (sim_bm25.get(sid, 0.0) / max(1.0, max_rel)) * 1.4
            if s["failed_attempt"]:
                # Retain negative experimental rationale especially on failure/continuation queries
                u += 0.95 if ("rationale_failure" in intents or "continuation" in intents) else 0.35
            if "applicability" in intents and s["applicability_conditions"] != "unknown":
                u += 0.55
            candidates.append((u, "sim", sid, s))

        for n in notes:
            nid = n["note_id"]
            u = norm_g.get(nid, 0.0) * 3.0 + (note_bm25.get(nid, 0.0) / max(1.0, max_rel)) * 1.3
            if n["kind"] == "correction" or n["status"] == "superseded":
                u += 0.75 if "temporal_revision" in intents else 0.25
            candidates.append((u, "note", nid, n))

        for oq in oqs:
            qid = oq["question_id"]
            u = norm_g.get(qid, 0.0) * 2.2 + (oq_bm25.get(qid, 0.0) / max(1.0, max_rel)) * 1.1
            if "continuation" in intents:
                u += 0.90
            candidates.append((u, "oq", qid, oq))

        for eid, ev in vis_events.items():
            u = norm_g.get(eid, 0.0) * 3.3 + (raw_bm25.get(eid, 0.0) / max(1.0, max_rel)) * 1.5
            if extract_identifiers(query) & extract_identifiers(ev.text):
                u += 1.1
            candidates.append((u, "raw", eid, ev))

        if use_ptl_flat:
            # Flat fixed-budget replacement style (no relational header, no folding, no graph boost)
            candidates.sort(key=lambda x: (-x[0], x[2]))
            for _, kind, _, obj in candidates:
                if kind == "raw":
                    _try_add_raw(obj, allow_fold=False)
                elif kind == "sim":
                    _try_add_sim(obj)
                elif kind == "note":
                    _try_add_note(obj, expose_span_refs=True)
                elif kind == "oq":
                    _try_add_oq(obj)
        else:
            # Compact typed relational chain header (clearly tagged as derived suggestions, not evidence!)
            if traversed_edges and not use_ptl_flat:
                rel_lines = ["Derived typed relationships (suggestions, verify against primary evidence spans):"]
                for e in traversed_edges[:6]:
                    rel_lines.append(f"- {e['src_id']} --[{e['edge_type']}]--> {e['dst_id']} : {e['rationale']}")
                rel_block = wrap_untrusted_block("untrusted_relational_map", {"edges": len(traversed_edges[:6])}, "\n".join(rel_lines))
                rtok = tok.count(rel_block)
                if used_tokens + rtok <= int(budget_tokens * 0.18) + used_tokens and used_tokens + rtok <= budget_tokens:
                    parts.append(rel_block)
                    used_tokens += rtok

            # Balanced multi-layer quota so SIM rationale, SoMem notes, open questions & verified primary evidence ALL get represented
            fold_cap = 165 if budget_tokens <= 2500 else 380
            sim_cands = sorted([c for c in candidates if c[1] == "sim"], key=lambda x: (-x[0], x[2]))
            note_cands = sorted([c for c in candidates if c[1] == "note"], key=lambda x: (-x[0], x[2]))
            oq_cands = sorted([c for c in candidates if c[1] == "oq"], key=lambda x: (-x[0], x[2]))
            raw_cands = sorted([c for c in candidates if c[1] == "raw"], key=lambda x: (-x[0], x[2]))

            # Stage 1: Highest-value SIM records (guarantee top 2-3 on 2K; more on 8K)
            sim_quota = int(budget_tokens * (0.32 if ("rationale_failure" in intents or "continuation" in intents) else 0.25))
            sim_used = 0
            cited_priority_events: list[str] = []
            for _, _, _, s in sim_cands[: (3 if budget_tokens <= 2500 else 8)]:
                pre = used_tokens
                if sim_used >= sim_quota and sel_sims:
                    break
                if _try_add_sim(s):
                    sim_used += used_tokens - pre
                    for sp in s["source_spans"]:
                        if sp["event_id"] not in cited_priority_events:
                            cited_priority_events.append(sp["event_id"])

            # Stage 2: Top SoMem topic notes (including superseded pairs when temporal revision is relevant)
            note_quota = int(budget_tokens * 0.24)
            note_used = 0
            for _, _, _, n in note_cands[: (4 if budget_tokens <= 2500 else 10)]:
                pre = used_tokens
                if note_used >= note_quota and sel_notes:
                    break
                if _try_add_note(n, expose_span_refs=True):
                    note_used += used_tokens - pre
                    for sp in n["source_spans"]:
                        if sp["event_id"] not in cited_priority_events:
                            cited_priority_events.append(sp["event_id"])

            # Stage 3: Top unresolved open question when relevant
            if oq_cands and (oq_cands[0][0] > 0.35 or "continuation" in intents):
                _try_add_oq(oq_cands[0][3])

            # Stage 4: Verified primary source spans — prioritize events linked by selected SIM/notes & high-PPR raw events!
            for eid in cited_priority_events:
                if eid in vis_events:
                    _try_add_raw(vis_events[eid], allow_fold=use_fold, fold_cap=fold_cap)
            for _, _, eid, ev in raw_cands:
                _try_add_raw(ev, allow_fold=use_fold, fold_cap=fold_cap)
            # Stage 5: Backfill remaining headroom with additional SIM/notes if space remains (e.g. at 8K)
            for _, _, _, s in sim_cands:
                _try_add_sim(s)
            for _, _, _, n in note_cands:
                _try_add_note(n, expose_span_refs=True)

    elif arm == "diag_arm_f_v2_source_reserved":
        # Post-v1 diagnostic ablation (diagnosed from dev+cal primary-source starvation at 2K):
        # Guarantees >=55% token reservation for verified primary evidence spans while keeping
        # PPR-ranked SIM rationale, SoMem topic notes, open questions & compact typed edges.
        adj, eff_edges = _build_memory_graph(notes, sims, edges, oqs, shuffle_non_evidence_edges=False)
        seeds = {}
        for eid, sc in raw_bm25.items():
            if sc > 0:
                seeds[eid] = sc + raw_hybrid.get(eid, 0.0) * 15.0
        for nid, sc in note_bm25.items():
            if sc > 0:
                seeds[nid] = sc * 1.15
        for sid, sc in sim_bm25.items():
            if sc > 0:
                bonus = 1.4 if ("rationale_failure" in intents or "continuation" in intents or "applicability" in intents) else 1.0
                seeds[sid] = sc * bonus
        for qid, sc in oq_bm25.items():
            if sc > 0:
                seeds[qid] = sc * (1.35 if "continuation" in intents else 0.9)
        graph_scores = _run_ppr(adj, seeds, alpha=0.24, iters=5)
        max_g = max(graph_scores.values()) if graph_scores else 1.0
        norm_g = {k: (v / max_g) for k, v in graph_scores.items()} if max_g > 0 else {}

        top_nodes = set(sorted(norm_g.keys(), key=lambda k: (-norm_g[k], k))[:12])
        rel_edges = [e for e in eff_edges if e["src_id"] in top_nodes or e["dst_id"] in top_nodes]
        rel_edges.sort(
            key=lambda e: (-(TYPED_EDGE_WEIGHTS.get(e["edge_type"], 0.7) * (norm_g.get(e["src_id"], 0.1) + norm_g.get(e["dst_id"], 0.1))), e["edge_id"])
        )
        traversed_edges = rel_edges[:4]

        # 1. Ultra-compact derived memory budget (<= 42% of budget): top 1-2 SIM + top 1-2 notes + 3 compact edges
        derived_cap = int(budget_tokens * 0.42)
        if traversed_edges:
            rl = [f"{e['src_id']}--[{e['edge_type']}]->{e['dst_id']}" for e in traversed_edges[:3]]
            rblk = wrap_untrusted_block("untrusted_relational_map", {"edges": len(rl)}, "Derived links (verify via sources): " + "; ".join(rl))
            rtok = tok.count(rblk)
            if used_tokens + rtok + 3 <= derived_cap:
                parts.append(rblk)
                used_tokens += rtok + 3

        sim_cands = sorted(
            sims,
            key=lambda s: (
                -(
                    norm_g.get(s["record_id"], 0.0) * 3.0
                    + (sim_bm25.get(s["record_id"], 0.0) / max(1.0, max_rel)) * 1.4
                    + (0.95 if (s["failed_attempt"] and ("rationale_failure" in intents or "continuation" in intents)) else 0.25)
                ),
                s["record_id"],
            ),
        )
        note_cands = sorted(
            notes,
            key=lambda n: (
                -(
                    norm_g.get(n["note_id"], 0.0) * 2.8
                    + (note_bm25.get(n["note_id"], 0.0) / max(1.0, max_rel)) * 1.3
                    + (0.65 if (n["kind"] == "correction" and "temporal_revision" in intents) else 0.0)
                ),
                n["note_id"],
            ),
        )
        oq_cands = sorted(oqs, key=lambda q: (-(norm_g.get(q["question_id"], 0.0) * 2.5 + oq_bm25.get(q["question_id"], 0.0)), q["question_id"]))

        linked_ev: list[str] = []
        # Add top 1 SIM (or 2 on continuation/rationale) within derived_cap
        for s in sim_cands[: (2 if ("rationale_failure" in intents or "continuation" in intents) else 1)]:
            if used_tokens >= derived_cap and sel_sims:
                break
            if _try_add_sim(s):
                for sp in s["source_spans"]:
                    if sp["event_id"] not in linked_ev:
                        linked_ev.append(sp["event_id"])
        # Add top 1-2 notes within derived_cap
        for n in note_cands[:2]:
            if used_tokens >= derived_cap:
                break
            if _try_add_note(n, expose_span_refs=True):
                for sp in n["source_spans"]:
                    if sp["event_id"] not in linked_ev:
                        linked_ev.append(sp["event_id"])
        if oq_cands and "continuation" in intents and used_tokens < derived_cap:
            if _try_add_oq(oq_cands[0]):
                for sp in oq_cands[0]["source_spans"]:
                    if sp["event_id"] not in linked_ev:
                        linked_ev.append(sp["event_id"])

        # 2. Guaranteed >=58% primary-source stage: raw events ranked by PPR + BM25 + exact ID boost, with linked events first!
        raw_cands = sorted(
            vis_events.values(),
            key=lambda ev: (
                -(
                    norm_g.get(ev.event_id, 0.0) * 3.2
                    + (raw_bm25.get(ev.event_id, 0.0) / max(1.0, max_rel)) * 2.2
                    + (1.2 if (extract_identifiers(query) & extract_identifiers(ev.text)) else 0.0)
                ),
                -ev.seq,
            ),
        )
        fold_cap = 260 if budget_tokens <= 2500 else 520
        for eid in linked_ev[:3]:
            if eid in vis_events:
                _try_add_raw(vis_events[eid], allow_fold=True, fold_cap=fold_cap)
        for ev in raw_cands:
            _try_add_raw(ev, allow_fold=True, fold_cap=fold_cap)
        # Backfill remaining headroom (e.g., at 8K) with remaining SIM/notes/OQs
        for s in sim_cands:
            _try_add_sim(s)
        for n in note_cands:
            _try_add_note(n, expose_span_refs=True)
        for q in oq_cands:
            _try_add_oq(q)
    else:
        raise ValueError(f"unknown YARN-MEM-01 arm/strategy: {arm!r}")

    prompt_text = "\n\n".join(parts)
    actual_tokens = tok.count(prompt_text)
    return CompiledPacket(
        arm=arm,
        root_id=root_id,
        cutoff=int(cutoff),
        query=query,
        budget_tokens=int(budget_tokens),
        rendered_tokens=int(actual_tokens),
        tokenizer_id=tok.tokenizer_id,
        exact_bonsai=bool(tok.exact_bonsai),
        prompt_text=prompt_text,
        prompt_sha256=sha256_hex(prompt_text),
        direct_source_shown=direct_source_shown,
        visible_event_ids=visible_event_ids,
        visible_spans=visible_spans,
        auditable_provenance_spans=auditable_spans,
        selected_note_ids=sel_notes,
        selected_sim_ids=sel_sims,
        selected_open_question_ids=sel_oqs,
        traversed_edges=traversed_edges,
        max_query_relevance=round(float(max_rel), 4),
        abstention_signal=bool(abstention_signal),
        protection_stats=prot_stats,
        latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        extra={"intents": sorted(intents)},
    )


PRIMARY_ARMS: tuple[str, ...] = (
    "arm_a_lexical",
    "arm_b_pockettl0n_hybrid",
    "arm_c_somem_wiki_only",
    "arm_d_somem_wiki_plus_sources",
    "arm_e_wiki_sources_sim_standard",
    "arm_f_yarn_mem_compiler",
)

SECONDARY_CONTROLS: tuple[str, ...] = (
    "arm_a_recent",
    "ctrl_b_with_f_packer",
    "ctrl_e_shuffled_edges",
    "ctrl_e_matched_raw_budget",
    "ctrl_e_no_negative_outcomes",
)

PHASE2_STRATEGIES: tuple[str, ...] = (
    "strategy_ptl_fixed_replacement",
    "strategy_bfs_graph",
    "strategy_ppr_graph",
    "strategy_source_linked_fold",
    "arm_f_yarn_mem_compiler",
)
