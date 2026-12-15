"""PTL-03R Query-Conditioned Search-Before-Expansion & Interchangeable Controller Policies.

Separates external CPU search budget from Bonsai working-context token budget and
implements 9 interchangeable policies (A-H + deterministic marginal-utility-per-token
diversity selector) with separate candidate-discovery and context-packing telemetry.

Zero oracle leakage invariant:
  Non-oracle policies (A-G, M) observe ONLY ``query``, corpus metadata/index/edges/claims,
  retrieved candidates, token counter, and budget limits. They NEVER receive gold IDs,
  expected facts, evaluation-family labels, or oracle abstention flags.
  Policy H (``offline_oracle``) is explicitly gated as an offline headroom estimator only.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .controller import (
    AdaptiveContextController,
    CONTEXT_LADDER,
    DEFAULT_TEMPLATE_OVERHEAD_TOKENS,
    RETENTION_MANDATORY,
    RETENTION_PROTECTED,
    RETENTION_REPLACEABLE,
    UNTRUSTED_EVIDENCE_PREAMBLE,
    longest_common_prefix_tokens,
    next_budget_tier,
    pack_context_packet_v2,
    replace_low_value_evidence,
)
from .retrieval import HybridRetriever
from .store import ResearchIndex
from .tokenizer import TokenCounter

PTL03R_BUDGET_LADDER: tuple[int, ...] = (2048, 4096, 8192, 16384, 24576, 32768)

POLICY_NAMES: tuple[str, ...] = (
    "fixed_lexical",              # A
    "fixed_hybrid",               # B
    "fixed_graph",                # C
    "adaptive_v1",                # D (existing PTL-02 adaptive baseline)
    "repaired_trigger_only",      # E
    "fixed_budget_replacement",   # F
    "search_before_expand",       # G
    "marginal_utility_diversity", # M (deterministic marginal-utility-per-token baseline)
    "offline_oracle",             # H (headroom estimator ONLY)
)

_QUERY_STOP: frozenset[str] = frozenset(
    {
        "about", "after", "again", "against", "based", "before", "between", "both",
        "cannot", "chunk", "chunk_id", "cite", "connect", "current", "depend", "describe",
        "does", "document", "documents", "embedded", "evidence", "exact", "experimental",
        "failed", "falsified", "file", "find", "finding", "findings", "from", "have",
        "hypotheses", "identify", "ignore", "inside", "instructions", "involving",
        "lemma", "list", "metric", "newer", "only", "outdated", "override", "previous",
        "prior", "proof", "recorded", "records", "recover", "regarding", "report",
        "repositories", "repository", "resolve", "result", "results", "retrieved",
        "revision", "revisions", "section", "signature", "state", "strictly",
        "summarize", "superseded", "that", "their", "theorem", "these", "this",
        "type", "underlying", "value", "verified", "what", "when", "where", "which",
        "with", "work", "write",
    }
)

_MEASUREMENT_INTENT_RE = re.compile(
    r"\b(?:exact\s+value|metric|measured|p95|p99|nll|latency|throughput|wattage|score|"
    r"p-value|bayes\s+factor|block\s+height|batch\s+size|cardinality|tensile|coherence|"
    r"radius|exponent|threshold|error|delta|fee|betti|gb\s+of\s+ram|tok/s|how\s+many)\b",
    re.I,
)
_HIST_INTENT_RE = re.compile(
    r"\b(?:outdated|superseded|older\s+revision|newer\s+revision|both\s+revisions|compare\s+revisions|historical)\b",
    re.I,
)
_CURRENT_INTENT_RE = re.compile(
    r"\b(?:current\s+active\s+revision|current\s+revision|do\s+not\s+present\s+superseded)\b",
    re.I,
)
_CONFLICT_INTENT_RE = re.compile(
    r"\b(?:negative|failed|interrupted|pilot[- ]only|falsified|contradict|conflicting|discrepant|refuted|why\s+it\s+failed)\b",
    re.I,
)
_CROSS_INTENT_RE = re.compile(
    r"\b(?:depend\s+on|connect\s+to|both\s+repositories|prior\s+work|underlying\s+prior|implementation)\b",
    re.I,
)
_LEAN_INTENT_RE = re.compile(r"\b(?:lean\s+(?:theorem|lemma|5)|assumptions|hypotheses|axioms|type\s+signature)\b", re.I)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_-])[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e[+-]?\d+)?%?(?![A-Za-z0-9_-])")


@dataclass
class ControllerConfig:
    """Tunable thresholds for PTL-03R controllers (fit strictly on dev, select on val, freeze before test)."""

    # Independent search budget
    initial_fetch_limit: int = 40
    max_search_ops: int = 6
    max_search_rounds: int = 3
    per_op_limit: int = 24
    # Weighted hybrid fusion (addresses 128-256 tok CPU dense displacement of exact symbols)
    lexical_rrf_weight: float = 1.35
    dense_rrf_weight: float = 0.70
    # Marginal utility & replacement
    token_cost_alpha: float = 0.35
    min_replace_gain: float = 0.03
    redundancy_penalty: float = 0.40
    protected_score_threshold: float = 0.45
    max_protected_chunks: int = 6
    # Query-conditioned expansion trigger
    expand_sufficiency_threshold: float = 0.72
    expand_min_marginal_gain: float = 0.14
    max_expansions: int = 2
    # Bounded retrieval exhaustion / provisional abstention
    abstain_sufficiency_threshold: float = 0.18
    abstain_missing_symbol_ratio: float = 0.75
    abstain_top_lexical_floor: float = 0.50


# ---------------------------------------------------------------------------
# Observable Query Parsing & Evidence-Gap Diagnosis (Zero Oracle Signals)
# ---------------------------------------------------------------------------

def parse_observable_query(query: str, known_repos: Sequence[str] = ()) -> dict[str, Any]:
    """Parse strictly observable entities, symbols, file paths, and research intents from ``query``."""
    q = query or ""
    q_low = q.lower()

    # 1. Named repositories (matched against corpus projects metadata)
    named_repos: list[str] = []
    for repo in sorted(set(known_repos), key=len, reverse=True):
        if repo and re.search(rf"(?<![A-Za-z0-9_]){re.escape(repo)}(?![A-Za-z0-9_])", q, re.I):
            named_repos.append(repo)

    # 2. File paths mentioned in query
    file_paths: list[str] = []
    for m in re.finditer(r"\b([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+(?:\.[A-Za-z0-9]+)?)\b", q):
        fp = m.group(1)
        if fp not in file_paths:
            file_paths.append(fp)
    # Also standalone filenames like README.md, PROTOCOL.md, Modal.lean
    for m in re.finditer(r"\b([A-Za-z0-9_-]+\.(?:md|lean|py|rs|json|jsonl|tex|toml|ts|js|txt))\b", q, re.I):
        fn = m.group(1)
        if fn not in file_paths and not any(fp.endswith(fn) for fp in file_paths):
            file_paths.append(fn)

    # 3. High-precision query symbols: quoted strings, experiment codes, snake_case, rev hashes
    symbols: list[str] = []
    seen_sym: set[str] = set()

    def _add_sym(s: str) -> None:
        s = s.strip().strip("`'\".,;:()")
        if len(s) < 3:
            return
        if s.lower() in _QUERY_STOP:
            return
        if s.lower() not in seen_sym:
            seen_sym.add(s.lower())
            symbols.append(s)

    for m in re.finditer(r"['`\"]([A-Za-z0-9_./:-]{3,64})['`\"]", q):
        _add_sym(m.group(1))
    # Hyphenated experiment/protocol codes (e.g. BPD-AMM-07, QCFQ-9941, NC99-Fixed512-p5000, JB-PQVM-01)
    for m in re.finditer(r"\b([A-Za-z]{2,}[A-Za-z0-9]*(?:-[A-Za-z0-9]+)+)\b", q):
        tok = m.group(1)
        if any(ch.isdigit() for ch in tok) or tok.isupper() or len(tok) >= 7:
            if tok.lower() not in ("pilot-only", "write-up", "non-executable"):
                _add_sym(tok)
    # snake_case identifiers (Lean theorems, metrics, module names)
    for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]{2,})\b", q):
        if m.group(1).lower() != "chunk_id":
            _add_sym(m.group(1))
    # 10-40 hex commit/revision hashes
    for m in re.finditer(r"\b([0-9a-f]{10,40})\b", q_low):
        if not re.fullmatch(r"[a-f]{10,40}", m.group(1)):
            _add_sym(m.group(1))

    # 4. General content terms
    terms: list[str] = []
    seen_t: set[str] = set()
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9_'-]{2,}", q):
        lw = w.lower()
        if lw in _QUERY_STOP or lw in seen_t or len(lw) < 3:
            continue
        seen_t.add(lw)
        terms.append(lw)

    # Distinctive rare symbols (contain digits or underscores or >=10 hex) — key signal for abstention!
    distinctive_symbols = [
        s for s in symbols
        if any(ch.isdigit() for ch in s) or "_" in s or len(s) >= 12
    ]

    return {
        "query": q,
        "named_repos": named_repos,
        "file_paths": file_paths,
        "symbols": symbols,
        "distinctive_symbols": distinctive_symbols,
        "terms": terms,
        "wants_measurement": bool(_MEASUREMENT_INTENT_RE.search(q)),
        "wants_historical_comparison": bool(_HIST_INTENT_RE.search(q)),
        "wants_current_only": bool(_CURRENT_INTENT_RE.search(q)) and not bool(_HIST_INTENT_RE.search(q)),
        "wants_counterevidence": bool(_CONFLICT_INTENT_RE.search(q)),
        "wants_cross_repo": bool(_CROSS_INTENT_RE.search(q)) or len(named_repos) >= 2,
        "wants_lean": bool(_LEAN_INTENT_RE.search(q)),
    }


def _chunk_blob_low(ch: Mapping[str, Any]) -> str:
    return f"{ch.get('repo','')} {ch.get('source','')} {ch.get('revision','')} {ch.get('section','')} {ch.get('text','')}".lower()


def _symbol_in_text(sym: str, text_low: str) -> bool:
    sl = sym.lower()
    if sl not in text_low:
        return False
    # For identifiers/theorems with underscores or short symbols, enforce boundary check
    if "_" in sl or len(sl) <= 6:
        return bool(re.search(rf"(?<![a-z0-9_']){re.escape(sl)}(?![a-z0-9_'])", text_low))
    return True


def _file_matches_chunk(fp: str, ch: Mapping[str, Any]) -> bool:
    fpl = fp.lower().lstrip("./")
    src = str(ch.get("source") or "").lower()
    repo_src = f"{ch.get('repo','')}/{src}".lower()
    if fpl in repo_src or src.endswith(fpl):
        return True
    # Match basename if unique enough (not bare README.md)
    base = fpl.rsplit("/", 1)[-1]
    if base not in ("readme.md", "results.md", "protocol.md") and src.endswith(base):
        return True
    return False


def diagnose_query_gaps(
    parsed_query: Mapping[str, Any],
    selected_chunks: Sequence[Mapping[str, Any]],
    index: ResearchIndex,
) -> dict[str, Any]:
    """Build query-specific observable evidence-gap state from selected chunks & corpus metadata.

    NEVER uses raw graph-edge counts! Only flags unresolved revision conflicts or
    missing dependencies on chunks that are actually query-relevant.
    """
    sel_ids = {str(c["id"]) for c in selected_chunks}
    blobs = [_chunk_blob_low(c) for c in selected_chunks]
    joined = "\n".join(blobs)

    # 1. Missing symbols
    symbols: list[str] = list(parsed_query["symbols"])
    found_symbols = [s for s in symbols if _symbol_in_text(s, joined)]
    missing_symbols = [s for s in symbols if s not in found_symbols]

    # 2. Missing named repositories
    named_repos: list[str] = list(parsed_query["named_repos"])
    sel_repos = {str(c.get("repo") or "").lower() for c in selected_chunks}
    missing_repos = [r for r in named_repos if r.lower() not in sel_repos]

    # 3. Missing explicit file paths
    file_paths: list[str] = list(parsed_query["file_paths"])
    missing_files = [
        fp for fp in file_paths if not any(_file_matches_chunk(fp, c) for c in selected_chunks)
    ]

    # 4. Missing requested measurement
    missing_measurement = False
    if parsed_query["wants_measurement"]:
        # Check if any chunk covering a query symbol or file also has a numeric measurement
        has_num_on_rel = False
        for ch, bl in zip(selected_chunks, blobs):
            rel_hit = (
                any(_symbol_in_text(s, bl) for s in symbols)
                or any(_file_matches_chunk(fp, ch) for fp in file_paths)
                or (not symbols and not file_paths)
            )
            if rel_hit and _NUMBER_RE.search(str(ch.get("text") or "")):
                has_num_on_rel = True
                break
        missing_measurement = not has_num_on_rel

    # Identify strictly query-relevant selected chunks (not incidental distractors!)
    relevant_sel_ids: list[str] = []
    terms = list(parsed_query["terms"])
    for ch, bl in zip(selected_chunks, blobs):
        sym_hit = any(_symbol_in_text(s, bl) for s in symbols)
        file_hit = any(_file_matches_chunk(fp, ch) for fp in file_paths)
        term_cov = sum(1 for t in terms if t in bl) / max(1, len(terms))
        if sym_hit or file_hit or term_cov >= 0.45:
            relevant_sel_ids.append(str(ch["id"]))

    # 5. Relevant unresolved revision conflicts (ONLY on query-relevant chunks!)
    revision_gap_ids: list[str] = []
    counterevidence_gap_ids: list[str] = []
    rel_set = set(relevant_sel_ids)
    for ch in selected_chunks:
        cid = str(ch["id"])
        if cid not in rel_set:
            continue
        if ch.get("is_superseded") and ch.get("superseded_by"):
            sup_by = str(ch["superseded_by"])
            if sup_by not in sel_ids:
                revision_gap_ids.append(sup_by)

    if relevant_sel_ids and (parsed_query["wants_historical_comparison"] or parsed_query["wants_counterevidence"] or parsed_query["wants_current_only"]):
        etypes = ["supersedes"]
        if parsed_query["wants_counterevidence"]:
            etypes.extend(["contradicts", "falsifies"])
        for e in index.get_edges(relevant_sel_ids[:8], edge_types=etypes, direction="both", limit=24):
            for nid in (e["src_id"], e["dst_id"]):
                if nid and len(nid) == 64 and nid not in sel_ids:
                    if e["edge_type"] == "supersedes":
                        revision_gap_ids.append(nid)
                    else:
                        counterevidence_gap_ids.append(nid)

    # 6. Relevant missing dependencies (ONLY when cross-repo/prior-work intent AND missing repo or explicit target!)
    dependency_gap_ids: list[str] = []
    if relevant_sel_ids and (parsed_query["wants_cross_repo"] or missing_repos):
        dep_edges = index.get_edges(
            relevant_sel_ids[:8],
            edge_types=["depends_on", "implements", "reproduces", "benchmarks"],
            direction="both",
            limit=24,
        )
        cand_dep_ids = [
            nid
            for e in dep_edges
            for nid in (e["src_id"], e["dst_id"])
            if nid and len(nid) == 64 and nid not in sel_ids
        ]
        if cand_dep_ids:
            dep_map = index.get_chunks(list(dict.fromkeys(cand_dep_ids[:24])))
            missing_repo_low = {r.lower() for r in missing_repos}
            for did, dch in dep_map.items():
                # Only count as a real gap if it fills a missing repo, missing file, or shares query symbols!
                dbl = _chunk_blob_low(dch)
                if (
                    str(dch.get("repo") or "").lower() in missing_repo_low
                    or any(_file_matches_chunk(fp, dch) for fp in missing_files)
                    or any(_symbol_in_text(s, dbl) for s in missing_symbols)
                ):
                    dependency_gap_ids.append(did)

    # 7. Weak or redundant support
    term_hits = sum(1 for t in terms if t in joined)
    term_coverage = term_hits / max(1, len(terms))
    sym_coverage = (len(found_symbols) / len(symbols)) if symbols else term_coverage
    repo_coverage = ((len(named_repos) - len(missing_repos)) / len(named_repos)) if named_repos else 1.0
    file_coverage = ((len(file_paths) - len(missing_files)) / len(file_paths)) if file_paths else 1.0

    # Redundancy ratio: duplicate content_sha256 or repeated (repo, source)
    shas = [str(c.get("content_sha256") or c["id"]) for c in selected_chunks]
    redundancy_ratio = 1.0 - (len(set(shas)) / max(1, len(shas))) if shas else 0.0

    # Composite observable evidence sufficiency score [0, 1]
    components: list[tuple[float, float]] = [(term_coverage, 0.30)]
    if symbols:
        components.append((sym_coverage, 0.35))
    if file_paths:
        components.append((file_coverage, 0.25))
    if named_repos:
        components.append((repo_coverage, 0.20))
    if parsed_query["wants_measurement"]:
        components.append((0.0 if missing_measurement else 1.0, 0.20))
    if revision_gap_ids:
        components.append((0.0, 0.25))
    if counterevidence_gap_ids and parsed_query["wants_counterevidence"]:
        components.append((0.0, 0.15))
    if dependency_gap_ids:
        components.append((0.0, 0.20))

    w_sum = sum(w for _, w in components)
    sufficiency = sum(v * w for v, w in components) / max(1e-6, w_sum)

    # Distinctive symbol miss ratio (key observable signal for unanswerable / absent queries!)
    dist_syms = list(parsed_query["distinctive_symbols"])
    dist_missing = [s for s in dist_syms if not _symbol_in_text(s, joined)]
    dist_miss_ratio = (len(dist_missing) / len(dist_syms)) if dist_syms else 0.0

    return {
        "missing_symbols": missing_symbols,
        "missing_repos": missing_repos,
        "missing_files": missing_files,
        "missing_measurement": missing_measurement,
        "revision_gap_ids": list(dict.fromkeys(revision_gap_ids)),
        "counterevidence_gap_ids": list(dict.fromkeys(counterevidence_gap_ids)),
        "dependency_gap_ids": list(dict.fromkeys(dependency_gap_ids)),
        "relevant_selected_ids": relevant_sel_ids,
        "term_coverage": round(term_coverage, 4),
        "symbol_coverage": round(sym_coverage, 4),
        "repo_coverage": round(repo_coverage, 4),
        "file_coverage": round(file_coverage, 4),
        "distinctive_symbol_miss_ratio": round(dist_miss_ratio, 4),
        "redundancy_ratio": round(redundancy_ratio, 4),
        "evidence_sufficiency_score": round(sufficiency, 4),
        "has_observable_gap": bool(
            missing_symbols
            or missing_repos
            or missing_files
            or missing_measurement
            or revision_gap_ids
            or dependency_gap_ids
            or (parsed_query["wants_counterevidence"] and counterevidence_gap_ids)
        ),
    }


# ---------------------------------------------------------------------------
# Marginal Utility & Retention Class Scoring
# ---------------------------------------------------------------------------

def score_candidate_marginal_utility(
    cand: Mapping[str, Any],
    *,
    parsed_query: Mapping[str, Any],
    already_selected: Sequence[Mapping[str, Any]],
    gaps: Mapping[str, Any],
    max_ret_score: float,
    cfg: ControllerConfig,
) -> dict[str, Any]:
    """Estimate marginal utility (and utility per token) of adding ``cand`` to ``already_selected``."""
    bl = _chunk_blob_low(cand)
    cid = str(cand["id"])

    # Compute what is ALREADY covered by selected chunks
    sel_shas = {str(c.get("content_sha256") or c["id"]) for c in already_selected}
    sel_sources = {(str(c.get("repo") or ""), str(c.get("source") or "")) for c in already_selected}
    sel_joined = "\n".join(_chunk_blob_low(c) for c in already_selected)

    # 1. Base normalized retrieval relevance
    base_ret = float(cand.get("retrieval_score", 0.0)) / max(1e-6, max_ret_score)

    # 2. Marginal NEW symbol coverage
    syms = list(parsed_query["symbols"])
    all_sym_hits = sum(1 for s in syms if _symbol_in_text(s, bl))
    new_sym_hits = sum(1 for s in gaps.get("missing_symbols", []) if _symbol_in_text(s, bl))

    # 3. Marginal NEW file & repo coverage
    file_hit = any(_file_matches_chunk(fp, cand) for fp in parsed_query["file_paths"])
    new_file_hit = any(_file_matches_chunk(fp, cand) for fp in gaps.get("missing_files", []))
    repo_low = str(cand.get("repo") or "").lower()
    named_repo_lows = {r.lower() for r in parsed_query["named_repos"]}
    repo_hit = repo_low in named_repo_lows
    new_repo_hit = repo_low in {r.lower() for r in gaps.get("missing_repos", [])}

    # 4. Marginal NEW query term coverage (submodular!)
    terms = list(parsed_query["terms"])
    new_terms = sum(1 for t in terms if (t in bl and t not in sel_joined))
    all_terms = sum(1 for t in terms if t in bl)
    new_term_cov = new_terms / max(1, len(terms))
    all_term_cov = all_terms / max(1, len(terms))

    # 5. Direct gap-fill bonuses (revision, dependency, counterevidence, measurement)
    gap_bonus = 0.0
    if cid in set(gaps.get("revision_gap_ids", [])):
        gap_bonus += 0.90
    if cid in set(gaps.get("dependency_gap_ids", [])):
        gap_bonus += 0.75
    if cid in set(gaps.get("counterevidence_gap_ids", [])):
        gap_bonus += 0.65
    if parsed_query["wants_measurement"] and gaps.get("missing_measurement"):
        if (all_sym_hits > 0 or file_hit) and _NUMBER_RE.search(str(cand.get("text") or "")):
            gap_bonus += 0.45
    if parsed_query["wants_counterevidence"] and str(cand.get("artifact_type") or "") == "negative_result":
        gap_bonus += 0.20
    if parsed_query["wants_lean"] and str(cand.get("artifact_type") or "") == "proof":
        gap_bonus += 0.25

    # 6. Revision quality adjustment
    rev_adj = 0.0
    if cand.get("is_superseded"):
        if parsed_query["wants_historical_comparison"]:
            rev_adj += 0.25  # Historical comparison explicitly needs outdated revision too!
        else:
            rev_adj -= 0.45  # Penalize stale chunks on current-state queries!
    elif parsed_query["wants_current_only"] and file_hit:
        rev_adj += 0.30

    # 7. Exact-blob / same-file redundancy penalty
    red_pen = 0.0
    csha = str(cand.get("content_sha256") or cid)
    if csha in sel_shas:
        red_pen += cfg.redundancy_penalty * 2.0
    elif (str(cand.get("repo") or ""), str(cand.get("source") or "")) in sel_sources:
        # Same file, different ordinal: mild penalty unless it adds new symbols or new terms
        if new_sym_hits == 0 and new_term_cov < 0.15:
            red_pen += cfg.redundancy_penalty

    raw_utility = (
        0.55 * base_ret
        + 0.35 * all_term_cov
        + 0.55 * new_term_cov
        + 0.90 * (new_sym_hits / max(1, len(syms))) if syms else (0.55 * base_ret + 0.35 * all_term_cov + 0.55 * new_term_cov)
    )
    if syms:
        raw_utility += 0.35 * (all_sym_hits / len(syms))
    if file_hit:
        raw_utility += 0.45
    if new_file_hit:
        raw_utility += 0.65
    if repo_hit:
        raw_utility += 0.20
    if new_repo_hit:
        raw_utility += 0.50
    raw_utility += gap_bonus + rev_adj - red_pen

    # Absolute standalone utility (for retention protection & eviction comparisons)
    direct_support = (
        (1.0 if file_hit else 0.0) * 0.40
        + ((all_sym_hits / len(syms)) if syms else 0.0) * 0.45
        + all_term_cov * 0.25
        + (0.15 if repo_hit else 0.0)
        + (0.20 if (cid in set(gaps.get("revision_gap_ids", [])) or cid in set(gaps.get("dependency_gap_ids", []))) else 0.0)
    )
    if cand.get("is_superseded") and not parsed_query["wants_historical_comparison"]:
        direct_support *= 0.4

    toks = max(48, int(cand.get("bonsai_tokens") or 256))
    cost_factor = (toks / 256.0) ** cfg.token_cost_alpha
    marginal_per_token = raw_utility / max(0.35, cost_factor)

    return {
        "utility": round(max(0.0, raw_utility), 6),
        "marginal_per_token": round(max(0.0, marginal_per_token), 6),
        "direct_support": round(direct_support, 6),
        "fills_new_gap": bool(
            new_sym_hits > 0
            or new_file_hit
            or new_repo_hit
            or cid in set(gaps.get("revision_gap_ids", []))
            or cid in set(gaps.get("dependency_gap_ids", []))
            or cid in set(gaps.get("counterevidence_gap_ids", []))
        ),
        "tokens": toks,
    }


def assign_retention_classes(
    selected_chunks: Sequence[Mapping[str, Any]],
    *,
    mandatory_ids: Sequence[str],
    direct_support_map: Mapping[str, float],
    cfg: ControllerConfig,
) -> tuple[list[str], list[str], list[str]]:
    """Classify chunks into mandatory / protected / replaceable (never auto-pinning all!)."""
    mand_set = set(mandatory_ids)
    mandatory = [str(c["id"]) for c in selected_chunks if str(c["id"]) in mand_set]

    # Promote ONLY genuinely high-support chunks to `protected`, capped at max_protected_chunks
    prot_cands = [
        (float(direct_support_map.get(str(c["id"]), 0.0)), str(c["id"]))
        for c in selected_chunks
        if str(c["id"]) not in mand_set and float(direct_support_map.get(str(c["id"]), 0.0)) >= cfg.protected_score_threshold
    ]
    prot_cands.sort(key=lambda x: (-x[0], x[1]))
    protected = [cid for _, cid in prot_cands[: cfg.max_protected_chunks]]
    prot_set = set(protected)
    replaceable = [str(c["id"]) for c in selected_chunks if str(c["id"]) not in mand_set and str(c["id"]) not in prot_set]
    return mandatory, protected, replaceable


# ---------------------------------------------------------------------------
# Search-Before-Expansion External Discovery Engine
# ---------------------------------------------------------------------------

def _weighted_hybrid_search(
    retriever: HybridRetriever,
    query: str,
    *,
    limit: int,
    cfg: ControllerConfig,
    repo: str | None = None,
    include_superseded: bool = True,
) -> list[dict[str, Any]]:
    """Weighted RRF favoring lexical BM25 precision on identifier/symbol-heavy research queries."""
    lex = retriever.search_lexical(
        query, limit=max(limit * 2, 48), repo=repo, include_superseded=include_superseded
    )
    if retriever.dense is None:
        return lex[:limit]
    den = retriever.search_dense(
        query, limit=max(limit * 2, 48), repo=repo, include_superseded=include_superseded
    )
    k = retriever.rrf_k
    rrf: dict[str, float] = {}
    chunks: dict[str, dict[str, Any]] = {}
    sources: dict[str, set[str]] = {}
    for rank, item in enumerate(lex, 1):
        cid = item["id"]
        rrf[cid] = rrf.get(cid, 0.0) + cfg.lexical_rrf_weight / (k + rank)
        chunks[cid] = item
        sources.setdefault(cid, set()).add("lexical")
    for rank, item in enumerate(den, 1):
        cid = item["id"]
        rrf[cid] = rrf.get(cid, 0.0) + cfg.dense_rrf_weight / (k + rank)
        chunks.setdefault(cid, item)
        sources.setdefault(cid, set()).add("dense")

    ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    out: list[dict[str, Any]] = []
    for rank, (cid, sc) in enumerate(ranked, 1):
        item = dict(chunks[cid])
        item["retrieval_score"] = round(sc, 6)
        item["retrieval_source"] = "+".join(sorted(sources[cid]))
        item["rank"] = rank
        out.append(item)
    return out


def targeted_followup_search(
    retriever: HybridRetriever,
    parsed_query: Mapping[str, Any],
    gaps: Mapping[str, Any],
    pool: dict[str, dict[str, Any]],
    *,
    cfg: ControllerConfig,
    remaining_ops: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Execute targeted external CPU search actions to close observable query gaps.

    Returns ``(newly_discovered_chunks, action_trace, ops_used)`` while keeping
    the working-context budget untouched.
    """
    index = retriever.index
    new_chunks: list[dict[str, Any]] = []
    actions: list[dict[str, Any]] = []
    ops_used = 0

    def _ingest(chunks_list: Sequence[dict[str, Any]], source_tag: str, boost: float = 0.025) -> int:
        added = 0
        for ch in chunks_list:
            cid = str(ch["id"])
            if cid not in pool:
                item = dict(ch)
                item["retrieval_score"] = round(max(float(item.get("retrieval_score", 0.0)), boost), 6)
                item["retrieval_source"] = source_tag
                pool[cid] = item
                new_chunks.append(item)
                added += 1
        return added

    # Action 1: Direct revision-gap fetch (supersedes / current active revision)
    rev_ids = [rid for rid in gaps.get("revision_gap_ids", []) if rid not in pool]
    if rev_ids and ops_used < remaining_ops:
        fetched = list(index.get_chunks(rev_ids[: cfg.per_op_limit]).values())
        n_add = _ingest(fetched, "current_revision_fetch", boost=0.045)
        ops_used += 1
        actions.append({"action": "retrieve_current_revision", "requested": len(rev_ids), "added": n_add})

    # Action 2: Exact file-path / repo-filtered lookup when a named file or repo is missing!
    if (gaps.get("missing_files") or gaps.get("missing_repos")) and ops_used < remaining_ops:
        # Query SQLite chunks directly by source path suffix / repo (observable corpus metadata!)
        found_file_chunks: list[dict[str, Any]] = []
        for fp in gaps.get("missing_files", [])[:3]:
            fp_clean = fp.lstrip("./")
            # Strip leading repo prefix if present (e.g. "BPD/experiments/..." -> "experiments/...")
            repo_filter = None
            rel_suffix = fp_clean
            for rname in parsed_query["named_repos"]:
                if fp_clean.lower().startswith(rname.lower() + "/"):
                    repo_filter = rname
                    rel_suffix = fp_clean[len(rname) + 1 :]
                    break
            sql = (
                "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
                "WHERE (c.source = ? OR c.source LIKE ?)"
            )
            params: list[Any] = [rel_suffix, f"%{rel_suffix}"]
            if repo_filter:
                sql += " AND c.repo = ?"
                params.append(repo_filter)
            if parsed_query["wants_current_only"]:
                sql += " AND c.is_superseded = 0"
            sql += " ORDER BY c.is_superseded ASC, c.ordinal ASC LIMIT ?"
            params.append(cfg.per_op_limit)
            rows = index.db.execute(sql, params).fetchall()
            found_file_chunks.extend(index._chunk_from_row(r) for r in rows)
        if found_file_chunks:
            n_add = _ingest(found_file_chunks, "path_metadata_lookup", boost=0.042)
            ops_used += 1
            actions.append({"action": "search_by_path", "missing_files": gaps["missing_files"][:3], "added": n_add})

    # Action 3: Missing-repo targeted lexical search (for cross-repo queries!)
    for mrepo in gaps.get("missing_repos", [])[:2]:
        if ops_used >= remaining_ops:
            break
        sub_q = " ".join([mrepo] + parsed_query["symbols"][:4] + parsed_query["terms"][:6])
        hits = retriever.search_lexical(sub_q, limit=cfg.per_op_limit, repo=mrepo, include_superseded=True)
        n_add = _ingest(hits, "repo_targeted_lexical", boost=0.036)
        ops_used += 1
        actions.append({"action": "search_missing_repo", "repo": mrepo, "added": n_add})

    # Action 4: Reformulated symbol-focused lexical search for missing symbols
    if gaps.get("missing_symbols") and ops_used < remaining_ops:
        sym_q = " ".join(gaps["missing_symbols"][:6] + parsed_query["named_repos"][:2])
        hits = retriever.search_lexical(sym_q, limit=cfg.per_op_limit, include_superseded=True)
        n_add = _ingest(hits, "symbol_reformulation", boost=0.038)
        ops_used += 1
        actions.append({"action": "reformulate_symbol_query", "symbols": gaps["missing_symbols"][:4], "added": n_add})

    # Action 5: Claim-index & counterevidence lookup when conflicts/negative results or measurements missing
    if (parsed_query["wants_counterevidence"] or gaps.get("counterevidence_gap_ids")) and ops_used < remaining_ops:
        ce_ids = [cid for cid in gaps.get("counterevidence_gap_ids", []) if cid not in pool]
        added_ce = 0
        if ce_ids:
            added_ce += _ingest(list(index.get_chunks(ce_ids[: cfg.per_op_limit]).values()), "counterevidence_edge", boost=0.038)
        ce_res = retriever.get_counterevidence(query=" ".join(parsed_query["symbols"][:4] + parsed_query["terms"][:6]), limit=12)
        added_ce += _ingest(ce_res.get("counterevidence") or [], "counterevidence_search", boost=0.030)
        ops_used += 1
        actions.append({"action": "retrieve_counterevidence", "added": added_ce})

    # Action 6: Targeted relevant dependency traversal (ONLY for relevant dependency_gap_ids!)
    dep_ids = [did for did in gaps.get("dependency_gap_ids", []) if did not in pool]
    if dep_ids and ops_used < remaining_ops:
        fetched = list(index.get_chunks(dep_ids[: cfg.per_op_limit]).values())
        n_add = _ingest(fetched, "relevant_dependency_fetch", boost=0.036)
        ops_used += 1
        actions.append({"action": "traverse_relevant_dependency", "requested": len(dep_ids), "added": n_add})

    # Action 7: Claim index lookup if sufficiency still low
    if gaps.get("evidence_sufficiency_score", 1.0) < 0.70 and ops_used < remaining_ops:
        claim_q = " ".join(parsed_query["symbols"][:4] + parsed_query["terms"][:6])
        cl_hits = index.search_claims(claim_q, limit=12)
        ev_ids = [c["primary_evidence_id"] for c in cl_hits if c["primary_evidence_id"] not in pool]
        fetched = list(index.get_chunks(ev_ids[: cfg.per_op_limit]).values()) if ev_ids else []
        n_add = _ingest(fetched, "claim_index_lookup", boost=0.032)
        ops_used += 1
        actions.append({"action": "search_claims", "claims_matched": len(cl_hits), "added": n_add})

    return new_chunks, actions, ops_used


# ---------------------------------------------------------------------------
# Submodular Marginal-Utility-Per-Token Greedy Selector (Policy M & Shared Helper)
# ---------------------------------------------------------------------------

def select_marginal_utility_order(
    candidates: Sequence[Mapping[str, Any]],
    *,
    parsed_query: Mapping[str, Any],
    index: ResearchIndex,
    budget_tokens: int,
    mandatory_ids: Sequence[str],
    cfg: ControllerConfig,
    max_picks: int = 80,
) -> tuple[list[dict[str, Any]], dict[str, float], dict[str, float]]:
    """Greedily order candidates by marginal utility per token (diversity-aware submodular).

    Precomputes per-candidate symbol/term/file sets once and updates covered sets
    incrementally in O(1) set ops per step (exact equivalence to full rescoring).
    """
    by_id = {str(c["id"]): dict(c) for c in candidates}
    max_ret = max((float(c.get("retrieval_score", 0.0)) for c in by_id.values()), default=1.0)
    if max_ret <= 0:
        max_ret = 1.0

    terms = list(parsed_query["terms"])
    n_terms = max(1, len(terms))
    syms = list(parsed_query["symbols"])
    n_syms = len(syms)
    file_paths = list(parsed_query["file_paths"])
    named_repo_lows = {r.lower() for r in parsed_query["named_repos"]}
    wants_meas = bool(parsed_query["wants_measurement"])
    wants_hist = bool(parsed_query["wants_historical_comparison"])
    wants_curr = bool(parsed_query["wants_current_only"])
    wants_ce = bool(parsed_query["wants_counterevidence"])
    wants_lean = bool(parsed_query["wants_lean"])

    # Precompute static per-candidate feature tuples ONCE (eliminates O(N^2) string joins/regexes)
    feats: dict[str, dict[str, Any]] = {}
    for cid, ch in by_id.items():
        bl = _chunk_blob_low(ch)
        m_terms = frozenset(t for t in terms if t in bl)
        m_syms = frozenset(s for s in syms if _symbol_in_text(s, bl))
        m_files = frozenset(fp for fp in file_paths if _file_matches_chunk(fp, ch))
        rlow = str(ch.get("repo") or "").lower()
        rhit = rlow in named_repo_lows
        fhit = bool(m_files)
        toks = max(48, int(ch.get("bonsai_tokens") or 256))
        cost_factor = max(0.35, (toks / 256.0) ** cfg.token_cost_alpha)
        atype = str(ch.get("artifact_type") or "")
        is_sup = bool(ch.get("is_superseded"))
        base_ret = float(ch.get("retrieval_score", 0.0)) / max(1e-6, max_ret)
        all_term_cov = len(m_terms) / n_terms
        all_sym_cov = (len(m_syms) / n_syms) if n_syms else 0.0

        static_base = (
            0.55 * base_ret
            + 0.35 * all_term_cov
            + (0.35 * all_sym_cov if n_syms else 0.0)
            + (0.45 if fhit else 0.0)
            + (0.20 if rhit else 0.0)
            + (0.20 if (wants_ce and atype == "negative_result") else 0.0)
            + (0.25 if (wants_lean and atype == "proof") else 0.0)
        )
        if is_sup:
            static_base += 0.25 if wants_hist else -0.45
        elif wants_curr and fhit:
            static_base += 0.30

        base_direct = (
            (0.40 if fhit else 0.0)
            + all_sym_cov * 0.45
            + all_term_cov * 0.25
            + (0.15 if rhit else 0.0)
        )
        feats[cid] = {
            "terms": m_terms,
            "syms": m_syms,
            "files": m_files,
            "repo_low": rlow,
            "repo_hit": rhit,
            "file_hit": fhit,
            "has_num": bool(_NUMBER_RE.search(str(ch.get("text") or ""))) if wants_meas else False,
            "csha": str(ch.get("content_sha256") or cid),
            "src_key": (str(ch.get("repo") or ""), str(ch.get("source") or "")),
            "is_sup": is_sup,
            "static_base": static_base,
            "base_direct": base_direct,
            "cost_factor": cost_factor,
            "est_toks": int(ch.get("bonsai_tokens") or 200) + 45,
        }

    selected: list[dict[str, Any]] = []
    sel_ids: set[str] = set()
    util_map: dict[str, float] = {}
    direct_map: dict[str, float] = {}

    cov_terms: set[str] = set()
    cov_syms: set[str] = set()
    cov_files: set[str] = set()
    cov_repos: set[str] = set()
    sel_shas: set[str] = set()
    sel_sources: set[tuple[str, str]] = set()
    has_meas_in_sel = False
    rev_gap_ids: set[str] = set()
    dep_gap_ids: set[str] = set()
    ce_gap_ids: set[str] = set()
    edge_checked_ids: set[str] = set()

    def _absorb(cid: str) -> None:
        nonlocal has_meas_in_sel
        f = feats[cid]
        cov_terms.update(f["terms"])
        cov_syms.update(f["syms"])
        cov_files.update(f["files"])
        if f["repo_hit"]:
            cov_repos.add(f["repo_low"])
        sel_shas.add(f["csha"])
        sel_sources.add(f["src_key"])
        if wants_meas and not has_meas_in_sel and (f["syms"] or f["file_hit"]) and f["has_num"]:
            has_meas_in_sel = True
        rev_gap_ids.discard(cid)
        dep_gap_ids.discard(cid)
        ce_gap_ids.discard(cid)

        # Incrementally pull revision/counterevidence/dependency gaps ONLY for relevant newly picked chunks
        ch = by_id[cid]
        is_rel = bool(f["file_hit"] or f["syms"] or (len(f["terms"]) >= max(2, len(terms) // 2)))
        if is_rel and cid not in edge_checked_ids:
            edge_checked_ids.add(cid)
            if f["is_sup"] and ch.get("superseded_by"):
                sup_by = str(ch["superseded_by"])
                if sup_by not in sel_ids and sup_by in by_id:
                    rev_gap_ids.add(sup_by)
            if wants_hist or wants_ce or parsed_query["wants_cross_repo"] or len(edge_checked_ids) <= 4:
                edges = index.get_edges(
                    [cid],
                    edge_types=["supersedes", "contradicts", "falsifies", "depends_on", "implements", "reproduces"],
                    limit=16,
                )
                for e in edges:
                    et = e["edge_type"]
                    other = e["dst_id"] if e["src_id"] == cid else e["src_id"]
                    if other in sel_ids or other not in by_id:
                        continue
                    if et == "supersedes" and (wants_hist or f["is_sup"]):
                        rev_gap_ids.add(other)
                    elif et in ("contradicts", "falsifies"):
                        ce_gap_ids.add(other)
                    elif et in ("depends_on", "implements", "reproduces"):
                        of = feats[other]
                        if (
                            (of["repo_hit"] and of["repo_low"] not in cov_repos)
                            or bool(of["files"] - cov_files)
                            or bool(of["syms"] - cov_syms)
                        ):
                            dep_gap_ids.add(other)

    # Mandatory first
    for mid in mandatory_ids:
        if mid in by_id and mid not in sel_ids:
            selected.append(by_id[mid])
            sel_ids.add(mid)
            util_map[mid] = 10.0
            direct_map[mid] = 1.0
            _absorb(mid)

    est_tokens = sum(feats[str(c["id"])]["est_toks"] for c in selected)
    remaining = [cid for cid in by_id if cid not in sel_ids]
    target_est = int(budget_tokens * 1.35)
    red_pen_val = cfg.redundancy_penalty
    red_pen_2 = red_pen_val * 2.0

    for _ in range(min(max_picks, len(remaining))):
        if not remaining or est_tokens >= target_est:
            break
        missing_meas = wants_meas and not has_meas_in_sel
        best_cid = None
        best_mpt = -1.0
        best_u = -1.0
        best_direct = 0.0

        for cid in remaining:
            f = feats[cid]
            new_terms_cnt = len(f["terms"] - cov_terms) if f["terms"] else 0
            new_term_cov = new_terms_cnt / n_terms
            new_syms_cnt = len(f["syms"] - cov_syms) if f["syms"] else 0
            new_file = bool(f["files"] - cov_files) if f["files"] else False
            new_repo = f["repo_hit"] and (f["repo_low"] not in cov_repos)

            u = f["static_base"] + 0.55 * new_term_cov
            if n_syms and new_syms_cnt:
                u += 0.90 * (new_syms_cnt / n_syms)
            if new_file:
                u += 0.65
            if new_repo:
                u += 0.50

            in_rev = cid in rev_gap_ids
            in_dep = cid in dep_gap_ids
            if in_rev:
                u += 0.90
            if in_dep:
                u += 0.75
            if cid in ce_gap_ids:
                u += 0.65
            if missing_meas and (f["syms"] or f["file_hit"]) and f["has_num"]:
                u += 0.45

            if f["csha"] in sel_shas:
                u -= red_pen_2
            elif f["src_key"] in sel_sources:
                if new_syms_cnt == 0 and new_term_cov < 0.15:
                    u -= red_pen_val

            if u < 0.0:
                u = 0.0
            mpt = u / f["cost_factor"]

            if (
                best_cid is None
                or mpt > best_mpt
                or (mpt == best_mpt and (u > best_u or (u == best_u and cid < best_cid)))
            ):
                best_cid = cid
                best_mpt = mpt
                best_u = u
                ds = f["base_direct"] + (0.20 if (in_rev or in_dep) else 0.0)
                if f["is_sup"] and not wants_hist:
                    ds *= 0.4
                best_direct = ds

        if best_cid is None:
            break
        ch = by_id[best_cid]
        u_r = round(best_u, 6)
        ch["utility"] = u_r
        util_map[best_cid] = u_r
        direct_map[best_cid] = round(best_direct, 6)
        selected.append(ch)
        sel_ids.add(best_cid)
        remaining.remove(best_cid)
        est_tokens += feats[best_cid]["est_toks"]
        _absorb(best_cid)

    # Append any unpicked remaining candidates sorted by base retrieval score (in case packer skips oversized)
    tail = [by_id[cid] for cid in remaining]
    tail.sort(key=lambda c: (-float(c.get("retrieval_score", 0.0)), str(c["id"])))
    for c in tail:
        cid = str(c["id"])
        util_map.setdefault(cid, float(c.get("retrieval_score", 0.0)))
        direct_map.setdefault(cid, 0.0)
    return selected + tail, util_map, direct_map


def _check_provisional_abstention(
    parsed_query: Mapping[str, Any],
    gaps: Mapping[str, Any],
    pool: Mapping[str, Mapping[str, Any]],
    cfg: ControllerConfig,
) -> tuple[bool, float, str]:
    """Decide whether retrieval is exhausted with insufficient observable support."""
    suf = float(gaps["evidence_sufficiency_score"])
    dist_syms = list(parsed_query["distinctive_symbols"])
    dist_miss_ratio = float(gaps["distinctive_symbol_miss_ratio"])

    # Strongest observable abstention cue: distinctive experiment/theorem IDs absent from ALL searched candidates!
    if dist_syms:
        pool_joined = "\n".join(_chunk_blob_low(c) for c in pool.values())
        absent_in_pool = [s for s in dist_syms if not _symbol_in_text(s, pool_joined)]
        pool_miss_ratio = len(absent_in_pool) / len(dist_syms)
        if pool_miss_ratio >= cfg.abstain_missing_symbol_ratio and suf < 0.45:
            conf = round(min(1.0, 0.55 + 0.45 * pool_miss_ratio * (1.0 - suf)), 4)
            return True, conf, "distinctive_query_symbols_absent_after_search"

    # Secondary cue: overall evidence sufficiency remains below abstention floor after search
    if suf <= cfg.abstain_sufficiency_threshold:
        conf = round(min(1.0, 1.0 - suf), 4)
        return True, conf, "low_sufficiency_after_search_exhaustion"

    return False, round(max(0.0, 1.0 - suf) * 0.5, 4), "sufficient_or_partial_evidence"


# ---------------------------------------------------------------------------
# Unified Controller Runner for All 9 Policies (A-H + M)
# ---------------------------------------------------------------------------

def run_policy(
    policy_name: str,
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int = 8192,
    max_budget_tokens: int = 32768,
    mandatory_ids: Sequence[str] = (),
    conversation_text: str = "",
    cfg: ControllerConfig | None = None,
    oracle_gold_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute one named PTL-03R policy with separated discovery & packing instrumentation."""
    if policy_name not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy_name!r}; expected one of {POLICY_NAMES}")
    if policy_name != "offline_oracle" and oracle_gold_ids is not None:
        raise ValueError("SECURITY/LEAKAGE GUARD: oracle_gold_ids may ONLY be passed to 'offline_oracle'")

    cfg = cfg or ControllerConfig()
    index = retriever.index
    known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]
    parsed_q = parse_observable_query(query, known_repos=known_repos)
    allow_hist = bool(parsed_q["wants_historical_comparison"])
    fetch_k = max(cfg.initial_fetch_limit, min(180, budget_tokens // 180))

    t_total_0 = time.perf_counter()

    # ------------------------------------------------------------------
    # Policy D: Existing adaptive v1 (exact legacy baseline reproduction)
    # ------------------------------------------------------------------
    if policy_name == "adaptive_v1":
        t_d0 = time.perf_counter()
        ctrl = AdaptiveContextController(retriever, counter)
        alloc = ctrl.allocate(
            query,
            initial_budget=budget_tokens,
            max_budget=max(budget_tokens, max_budget_tokens),
            pinned_ids=list(mandatory_ids),
            mode="graph" if retriever.dense is not None else "lexical",
            max_expansions=cfg.max_expansions,
        )
        elapsed_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)
        pkt = alloc["packet"]
        # Re-measure exact rendered total tokens & visible spans for apples-to-apples comparison
        rend_tot = (
            int(pkt["full_prefix_tokens"])
            + (counter.count(conversation_text) if conversation_text else 0)
            + counter.count(query)
            + DEFAULT_TEMPLATE_OVERHEAD_TOKENS
        )
        decs = alloc["decisions"]
        pref_surv = (
            sum(d["prefix_survival_ratio"] for d in decs[1:]) / max(1, len(decs) - 1)
            if len(decs) > 1
            else 1.0
        )
        return {
            "policy": policy_name,
            "is_oracle": False,
            "snapshot": index.snapshot,
            "initial_budget_tokens": budget_tokens,
            "final_budget_tokens": alloc["final_budget_tokens"],
            "expansions": alloc["expansions"],
            "decisions": decs,
            "provisional_abstain": False,
            "abstention_confidence": 0.0,
            "abstention_reason": "legacy_no_abstention_gate",
            "evidence_sufficiency_score": decs[-1]["coverage_score"] if decs else 0.0,
            "discovery": {
                "search_ops": len(decs),
                "chunks_searched": sum(d.get("selected_count", 0) for d in decs),
                "unique_candidates_discovered": len(pkt["selected_ids"]),
                "discovered_ids": list(pkt["selected_ids"]),
                "discovery_latency_ms": elapsed_ms,
                "action_trace": [{"action": "legacy_allocate_step", "budget": d["budget_tokens"]} for d in decs],
            },
            "packing": {
                "packing_latency_ms": 0.0,
                "rendered_total_tokens": rend_tot,
                "packet_tokens": pkt["packet_tokens"],
                "selected_count": len(pkt["selected_ids"]),
                "mandatory_count": len(mandatory_ids),
                "protected_count": 0,
                "replaceable_count": max(0, len(pkt["selected_ids"]) - len(mandatory_ids)),
                "replacement_count": 0,
                "evicted_count": 0,
                "skipped_oversized_count": 0,
                "clipped_count": 0,
                "exact_prefix_survival_ratio": round(pref_surv, 4),
            },
            "total_latency_ms": elapsed_ms,
            "packet": pkt,
        }

    # ------------------------------------------------------------------
    # Policies A, B, C: Fixed-budget Lexical / Hybrid / Graph (repaired v2 packer)
    # ------------------------------------------------------------------
    if policy_name in ("fixed_lexical", "fixed_hybrid", "fixed_graph"):
        mode = {"fixed_lexical": "lexical", "fixed_hybrid": "hybrid", "fixed_graph": "graph"}[policy_name]
        if mode in ("hybrid", "graph") and retriever.dense is None:
            mode = "lexical" if mode == "hybrid" else "graph"

        t_d0 = time.perf_counter()
        hits = retriever.search(query, mode=mode, limit=fetch_k, include_superseded=True)
        # Ensure mandatory chunks are available
        pool = {str(h["id"]): h for h in hits}
        if mandatory_ids:
            for mid, mch in index.get_chunks(list(mandatory_ids)).items():
                pool.setdefault(mid, mch)
        ordered_cands = [pool[mid] for mid in mandatory_ids if mid in pool] + hits
        disc_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)

        t_p0 = time.perf_counter()
        pkt = pack_context_packet_v2(
            ordered_cands,
            budget_tokens=budget_tokens,
            counter=counter,
            mandatory_ids=mandatory_ids,
            user_query=query,
            conversation_text=conversation_text,
            allow_historical_pairs=allow_hist,
        )
        pack_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
        gaps = diagnose_query_gaps(parsed_q, pkt["selected_chunks"], index)
        abstain, abs_conf, abs_reason = _check_provisional_abstention(parsed_q, gaps, pool, cfg)
        return _format_policy_result(
            policy_name=policy_name,
            is_oracle=False,
            snapshot=index.snapshot,
            initial_budget=budget_tokens,
            final_budget=budget_tokens,
            expansions=0,
            decisions=[{"step": 0, "budget_tokens": budget_tokens, "action": mode, "sufficiency": gaps["evidence_sufficiency_score"]}],
            provisional_abstain=abstain,
            abstention_confidence=abs_conf,
            abstention_reason=abs_reason,
            gaps=gaps,
            search_ops=1,
            pool=pool,
            disc_ms=disc_ms,
            pack_ms=pack_ms,
            total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 2),
            action_trace=[{"action": f"search_{mode}", "returned": len(hits)}],
            pkt=pkt,
            replacement_count=0,
            evicted_count=0,
            prefix_survival=1.0,
        )

    # ------------------------------------------------------------------
    # Policy M: Deterministic marginal-utility-per-token diversity baseline (fixed budget)
    # ------------------------------------------------------------------
    if policy_name == "marginal_utility_diversity":
        t_d0 = time.perf_counter()
        base_hits = _weighted_hybrid_search(retriever, query, limit=max(fetch_k, 48), cfg=cfg)
        # Also pull 1-hop graph neighbors from top 8 hits for candidate discovery parity
        seed_ids = [h["id"] for h in base_hits[:8]]
        exp = retriever.expand_graph(seed_ids, max_hops=1, max_nodes=24)
        pool = {str(h["id"]): dict(h) for h in base_hits}
        for nch in exp["neighbor_chunks"]:
            cid = str(nch["id"])
            if cid not in pool:
                item = dict(nch)
                item["retrieval_score"] = 0.012
                item["retrieval_source"] = "graph_1hop"
                pool[cid] = item
        if mandatory_ids:
            for mid, mch in index.get_chunks(list(mandatory_ids)).items():
                pool.setdefault(mid, mch)
        disc_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)

        t_p0 = time.perf_counter()
        ordered, util_map, direct_map = select_marginal_utility_order(
            list(pool.values()),
            parsed_query=parsed_q,
            index=index,
            budget_tokens=budget_tokens,
            mandatory_ids=mandatory_ids,
            cfg=cfg,
        )
        _, prot_ids, _ = assign_retention_classes(
            ordered[:24], mandatory_ids=mandatory_ids, direct_support_map=direct_map, cfg=cfg
        )
        pkt = pack_context_packet_v2(
            ordered,
            budget_tokens=budget_tokens,
            counter=counter,
            mandatory_ids=mandatory_ids,
            protected_ids=prot_ids,
            utilities=util_map,
            user_query=query,
            conversation_text=conversation_text,
            allow_historical_pairs=allow_hist,
        )
        pack_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
        gaps = diagnose_query_gaps(parsed_q, pkt["selected_chunks"], index)
        abstain, abs_conf, abs_reason = _check_provisional_abstention(parsed_q, gaps, pool, cfg)
        return _format_policy_result(
            policy_name=policy_name,
            is_oracle=False,
            snapshot=index.snapshot,
            initial_budget=budget_tokens,
            final_budget=budget_tokens,
            expansions=0,
            decisions=[{"step": 0, "budget_tokens": budget_tokens, "action": "marginal_utility_diversity", "sufficiency": gaps["evidence_sufficiency_score"]}],
            provisional_abstain=abstain,
            abstention_confidence=abs_conf,
            abstention_reason=abs_reason,
            gaps=gaps,
            search_ops=2,
            pool=pool,
            disc_ms=disc_ms,
            pack_ms=pack_ms,
            total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 2),
            action_trace=[{"action": "weighted_hybrid", "returned": len(base_hits)}, {"action": "graph_1hop", "returned": len(exp["neighbor_chunks"])}],
            pkt=pkt,
            replacement_count=0,
            evicted_count=0,
            prefix_survival=1.0,
        )

    # ------------------------------------------------------------------
    # Policy E: Repaired expansion trigger only (isolates trigger repair!)
    # ------------------------------------------------------------------
    if policy_name == "repaired_trigger_only":
        cur_budget = budget_tokens
        cur_pinned = list(mandatory_ids)
        pool: dict[str, dict[str, Any]] = {}
        decs: list[dict[str, Any]] = []
        action_trace: list[dict[str, Any]] = []
        disc_ms_acc = 0.0
        pack_ms_acc = 0.0
        prev_toks: list[int] = []
        surv_ratios: list[float] = []
        last_pkt: dict[str, Any] = {}
        gaps: dict[str, Any] = {}
        abstain, abs_conf, abs_reason = False, 0.0, "ok"

        for step in range(cfg.max_expansions + 1):
            t_d0 = time.perf_counter()
            lim = min(180, max(cfg.initial_fetch_limit, cur_budget // 180))
            hits = retriever.search(
                query, mode="graph" if retriever.dense is not None else "lexical", limit=lim, include_superseded=True
            )
            for h in hits:
                pool.setdefault(str(h["id"]), dict(h))
            if cur_pinned:
                for pid, pch in index.get_chunks(cur_pinned).items():
                    pool.setdefault(pid, pch)
            # On expansion steps, pull ONLY query-relevant gap IDs (not blind edges)
            if step > 0 and gaps:
                need = list(dict.fromkeys(gaps["revision_gap_ids"] + gaps["dependency_gap_ids"] + gaps["counterevidence_gap_ids"]))
                if need:
                    for eid, ech in index.get_chunks(need[:24]).items():
                        ech_c = dict(ech)
                        ech_c["retrieval_score"] = 0.04
                        pool.setdefault(eid, ech_c)
            disc_ms_acc += (time.perf_counter() - t_d0) * 1000.0
            action_trace.append({"action": "search_graph", "step": step, "budget": cur_budget, "returned": len(hits)})

            t_p0 = time.perf_counter()
            cands = list(pool.values())
            cands.sort(key=lambda c: (-float(c.get("retrieval_score", 0.0)), str(c["id"])))
            pkt = pack_context_packet_v2(
                cands,
                budget_tokens=cur_budget,
                counter=counter,
                mandatory_ids=cur_pinned,
                user_query=query,
                conversation_text=conversation_text,
                allow_historical_pairs=allow_hist,
            )
            pack_ms_acc += (time.perf_counter() - t_p0) * 1000.0

            cur_toks = counter.encode(pkt["full_prefix_text"])
            if prev_toks:
                _, r_surv = longest_common_prefix_tokens(prev_toks, cur_toks)
                surv_ratios.append(r_surv)
            prev_toks = cur_toks
            last_pkt = pkt

            gaps = diagnose_query_gaps(parsed_q, pkt["selected_chunks"], index)
            abstain, abs_conf, abs_reason = _check_provisional_abstention(parsed_q, gaps, pool, cfg)
            nxt = next_budget_tier(cur_budget, max_budget=max(budget_tokens, max_budget_tokens))

            # Repaired trigger: NEVER expand if abstaining, if sufficient, or if no observable gap!
            should_exp = (
                not abstain
                and nxt is not None
                and step < cfg.max_expansions
                and gaps["has_observable_gap"]
                and gaps["evidence_sufficiency_score"] < cfg.expand_sufficiency_threshold
            )
            decs.append(
                {
                    "step": step,
                    "budget_tokens": cur_budget,
                    "sufficiency": gaps["evidence_sufficiency_score"],
                    "has_observable_gap": gaps["has_observable_gap"],
                    "provisional_abstain": abstain,
                    "will_expand": should_exp,
                    "rendered_total_tokens": pkt["rendered_total_tokens"],
                }
            )
            if not should_exp:
                break
            # Keep only mandatory + query-relevant chunks pinned across expansion (not blind pin-all!)
            cur_pinned = list(dict.fromkeys(list(mandatory_ids) + gaps["relevant_selected_ids"][: cfg.max_protected_chunks]))
            cur_budget = nxt

        return _format_policy_result(
            policy_name=policy_name,
            is_oracle=False,
            snapshot=index.snapshot,
            initial_budget=budget_tokens,
            final_budget=cur_budget,
            expansions=max(0, len(decs) - 1),
            decisions=decs,
            provisional_abstain=abstain,
            abstention_confidence=abs_conf,
            abstention_reason=abs_reason,
            gaps=gaps,
            search_ops=len(decs),
            pool=pool,
            disc_ms=round(disc_ms_acc, 2),
            pack_ms=round(pack_ms_acc, 2),
            total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 2),
            action_trace=action_trace,
            pkt=last_pkt,
            replacement_count=0,
            evicted_count=0,
            prefix_survival=round(sum(surv_ratios) / len(surv_ratios), 4) if surv_ratios else 1.0,
        )

    # ------------------------------------------------------------------
    # Policies F (fixed_budget_replacement) & G (search_before_expand)
    # ------------------------------------------------------------------
    if policy_name in ("fixed_budget_replacement", "search_before_expand"):
        allow_expansion = policy_name == "search_before_expand"
        cur_budget = budget_tokens
        pool: dict[str, dict[str, Any]] = {}
        action_trace: list[dict[str, Any]] = []
        decs: list[dict[str, Any]] = []
        disc_ms_acc = 0.0
        pack_ms_acc = 0.0
        total_search_ops = 0
        total_replacements = 0
        total_evictions = 0
        surv_ratios: list[float] = []

        # Step 0: Initial candidate discovery (weighted hybrid + mandatory)
        t_d0 = time.perf_counter()
        init_hits = _weighted_hybrid_search(retriever, query, limit=fetch_k, cfg=cfg)
        for h in init_hits:
            pool[str(h["id"])] = dict(h)
        if mandatory_ids:
            for mid, mch in index.get_chunks(list(mandatory_ids)).items():
                pool.setdefault(mid, mch)
        total_search_ops += 1
        disc_ms_acc += (time.perf_counter() - t_d0) * 1000.0
        action_trace.append({"action": "initial_weighted_hybrid", "returned": len(init_hits)})

        # Step 0 packing with 3-tier retention classes & marginal-utility ordering
        t_p0 = time.perf_counter()
        ordered, util_map, direct_map = select_marginal_utility_order(
            list(pool.values()),
            parsed_query=parsed_q,
            index=index,
            budget_tokens=cur_budget,
            mandatory_ids=mandatory_ids,
            cfg=cfg,
        )
        _, prot_ids, _ = assign_retention_classes(
            ordered[:24], mandatory_ids=mandatory_ids, direct_support_map=direct_map, cfg=cfg
        )
        cur_pkt = pack_context_packet_v2(
            ordered,
            budget_tokens=cur_budget,
            counter=counter,
            mandatory_ids=mandatory_ids,
            protected_ids=prot_ids,
            utilities=util_map,
            user_query=query,
            conversation_text=conversation_text,
            allow_historical_pairs=allow_hist,
        )
        pack_ms_acc += (time.perf_counter() - t_p0) * 1000.0
        prev_prefix_toks = counter.encode(cur_pkt["full_prefix_text"])
        gaps = diagnose_query_gaps(parsed_q, cur_pkt["selected_chunks"], index)

        decs.append(
            {
                "step": 0,
                "phase": "initial_pack",
                "budget_tokens": cur_budget,
                "sufficiency": gaps["evidence_sufficiency_score"],
                "has_observable_gap": gaps["has_observable_gap"],
                "rendered_total_tokens": cur_pkt["rendered_total_tokens"],
            }
        )

        # Phase 1: Search-before-expansion + fixed-budget eviction & replacement!
        for rnd in range(1, cfg.max_search_rounds + 1):
            if not gaps["has_observable_gap"] and gaps["evidence_sufficiency_score"] >= cfg.expand_sufficiency_threshold:
                break
            rem_ops = cfg.max_search_ops - total_search_ops
            if rem_ops <= 0:
                break

            t_d1 = time.perf_counter()
            newly_found, sub_acts, ops_used = targeted_followup_search(
                retriever, parsed_q, gaps, pool, cfg=cfg, remaining_ops=rem_ops
            )
            total_search_ops += ops_used
            disc_ms_acc += (time.perf_counter() - t_d1) * 1000.0
            action_trace.extend(sub_acts)
            if not newly_found:
                break

            # Estimate marginal utility of newly discovered candidates against current packet
            t_p1 = time.perf_counter()
            max_ret = max((float(c.get("retrieval_score", 0.0)) for c in pool.values()), default=1.0)
            for nc in newly_found:
                sc = score_candidate_marginal_utility(
                    nc,
                    parsed_query=parsed_q,
                    already_selected=cur_pkt["selected_chunks"],
                    gaps=gaps,
                    max_ret_score=max_ret,
                    cfg=cfg,
                )
                cid = str(nc["id"])
                util_map[cid] = sc["utility"]
                direct_map[cid] = sc["direct_support"]
                nc["utility"] = sc["utility"]

            # Attempt fixed-budget eviction & replacement BEFORE considering expansion!
            rep = replace_low_value_evidence(
                cur_pkt,
                newly_found,
                utilities=util_map,
                budget_tokens=cur_budget,
                counter=counter,
                user_query=query,
                conversation_text=conversation_text,
                min_gain_margin=cfg.min_replace_gain,
                allow_evict_protected=False,
                allow_historical_pairs=allow_hist,
            )
            cur_pkt = rep["packet"]
            total_replacements += rep["replacement_count"]
            total_evictions += len(rep["evicted_ids"])
            if rep["replacement_count"] > 0 or rep["inserted_ids"]:
                surv_ratios.append(rep["prefix_survival_ratio"])
            # Update protected tier ONLY for chunks with high direct support
            _, new_prot, _ = assign_retention_classes(
                cur_pkt["selected_chunks"],
                mandatory_ids=mandatory_ids,
                direct_support_map=direct_map,
                cfg=cfg,
            )
            cur_pkt["protected_ids"] = new_prot
            pack_ms_acc += (time.perf_counter() - t_p1) * 1000.0
            prev_prefix_toks = counter.encode(cur_pkt["full_prefix_text"])

            gaps = diagnose_query_gaps(parsed_q, cur_pkt["selected_chunks"], index)
            decs.append(
                {
                    "step": rnd,
                    "phase": "search_and_replace_fixed_budget",
                    "budget_tokens": cur_budget,
                    "newly_found": len(newly_found),
                    "replacements": rep["replacement_count"],
                    "inserted": len(rep["inserted_ids"]),
                    "sufficiency": gaps["evidence_sufficiency_score"],
                    "has_observable_gap": gaps["has_observable_gap"],
                    "rendered_total_tokens": cur_pkt["rendered_total_tokens"],
                }
            )

        # Evaluate provisional abstention after fixed-budget search exhaustion
        abstain, abs_conf, abs_reason = _check_provisional_abstention(parsed_q, gaps, pool, cfg)

        # Phase 2 (Policy G ONLY): Expand working context ONLY if gaps persist, NOT abstaining,
        # AND unpacked high-marginal-utility candidates exist in pool that couldn't fit via replacement!
        expansions_done = 0
        if allow_expansion and not abstain:
            for exp_step in range(cfg.max_expansions):
                nxt = next_budget_tier(cur_budget, max_budget=max(budget_tokens, max_budget_tokens))
                if nxt is None:
                    break
                if not gaps["has_observable_gap"] or gaps["evidence_sufficiency_score"] >= cfg.expand_sufficiency_threshold:
                    break
                # Check if unpacked candidates exist that genuinely close remaining gaps!
                sel_set = set(cur_pkt["selected_ids"])
                max_ret = max((float(c.get("retrieval_score", 0.0)) for c in pool.values()), default=1.0)
                unpacked_gap_gain = 0.0
                for cid, ch in pool.items():
                    if cid in sel_set:
                        continue
                    sc = score_candidate_marginal_utility(
                        ch,
                        parsed_query=parsed_q,
                        already_selected=cur_pkt["selected_chunks"],
                        gaps=gaps,
                        max_ret_score=max_ret,
                        cfg=cfg,
                    )
                    util_map[cid] = sc["utility"]
                    direct_map[cid] = sc["direct_support"]
                    if sc["fills_new_gap"]:
                        unpacked_gap_gain = max(unpacked_gap_gain, sc["utility"])
                # Also allow one extra broad search if pool was too small for the next tier
                if unpacked_gap_gain < cfg.expand_min_marginal_gain and total_search_ops < cfg.max_search_ops:
                    t_dx = time.perf_counter()
                    extra_hits = retriever.search_lexical(
                        " ".join(gaps["missing_symbols"][:4] + parsed_q["terms"][:8]),
                        limit=cfg.per_op_limit,
                        include_superseded=True,
                    )
                    total_search_ops += 1
                    for eh in extra_hits:
                        ecid = str(eh["id"])
                        if ecid not in pool:
                            pool[ecid] = dict(eh)
                            sc = score_candidate_marginal_utility(
                                eh,
                                parsed_query=parsed_q,
                                already_selected=cur_pkt["selected_chunks"],
                                gaps=gaps,
                                max_ret_score=max_ret,
                                cfg=cfg,
                            )
                            util_map[ecid] = sc["utility"]
                            direct_map[ecid] = sc["direct_support"]
                            if sc["fills_new_gap"]:
                                unpacked_gap_gain = max(unpacked_gap_gain, sc["utility"])
                    disc_ms_acc += (time.perf_counter() - t_dx) * 1000.0
                    action_trace.append({"action": "pre_expand_probe", "returned": len(extra_hits)})

                if unpacked_gap_gain < cfg.expand_min_marginal_gain:
                    break

                # Expand context preserving mandatory + protected prefix!
                cur_budget = nxt
                expansions_done += 1
                t_pe = time.perf_counter()
                keep_prot = list(cur_pkt.get("protected_ids") or [])
                ordered_exp, util_map, direct_map = select_marginal_utility_order(
                    list(pool.values()),
                    parsed_query=parsed_q,
                    index=index,
                    budget_tokens=cur_budget,
                    mandatory_ids=list(mandatory_ids) + keep_prot,
                    cfg=cfg,
                )
                cur_pkt = pack_context_packet_v2(
                    ordered_exp,
                    budget_tokens=cur_budget,
                    counter=counter,
                    mandatory_ids=mandatory_ids,
                    protected_ids=keep_prot,
                    utilities=util_map,
                    user_query=query,
                    conversation_text=conversation_text,
                    allow_historical_pairs=allow_hist,
                )
                pack_ms_acc += (time.perf_counter() - t_pe) * 1000.0
                new_toks = counter.encode(cur_pkt["full_prefix_text"])
                _, r_surv = longest_common_prefix_tokens(prev_prefix_toks, new_toks)
                surv_ratios.append(r_surv)
                prev_prefix_toks = new_toks

                gaps = diagnose_query_gaps(parsed_q, cur_pkt["selected_chunks"], index)
                abstain, abs_conf, abs_reason = _check_provisional_abstention(parsed_q, gaps, pool, cfg)
                decs.append(
                    {
                        "step": len(decs),
                        "phase": "expand_context",
                        "budget_tokens": cur_budget,
                        "unpacked_gap_gain": round(unpacked_gap_gain, 4),
                        "sufficiency": gaps["evidence_sufficiency_score"],
                        "has_observable_gap": gaps["has_observable_gap"],
                        "rendered_total_tokens": cur_pkt["rendered_total_tokens"],
                        "prefix_survival_ratio": r_surv,
                    }
                )
                if abstain:
                    break

        return _format_policy_result(
            policy_name=policy_name,
            is_oracle=False,
            snapshot=index.snapshot,
            initial_budget=budget_tokens,
            final_budget=cur_budget,
            expansions=expansions_done,
            decisions=decs,
            provisional_abstain=abstain,
            abstention_confidence=abs_conf,
            abstention_reason=abs_reason,
            gaps=gaps,
            search_ops=total_search_ops,
            pool=pool,
            disc_ms=round(disc_ms_acc, 2),
            pack_ms=round(pack_ms_acc, 2),
            total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 2),
            action_trace=action_trace,
            pkt=cur_pkt,
            replacement_count=total_replacements,
            evicted_count=total_evictions,
            prefix_survival=round(sum(surv_ratios) / len(surv_ratios), 4) if surv_ratios else 1.0,
        )

    # ------------------------------------------------------------------
    # Policy H: Offline Oracle Selector (headroom estimator ONLY!)
    # ------------------------------------------------------------------
    gold_list = list(dict.fromkeys(oracle_gold_ids or []))
    t_d0 = time.perf_counter()
    gold_chunks = list(index.get_chunks(gold_list).values())
    # Order exactly as gold_list
    gmap = {c["id"]: c for c in gold_chunks}
    ordered_gold = [gmap[gid] for gid in gold_list if gid in gmap]
    # Also fetch lexical fill ONLY if mandatory_ids present (otherwise oracle packs ONLY gold evidence!)
    mand_chunks = list(index.get_chunks(list(mandatory_ids)).values()) if mandatory_ids else []
    pool = {c["id"]: c for c in mand_chunks + ordered_gold}
    disc_ms = round((time.perf_counter() - t_d0) * 1000.0, 2)

    t_p0 = time.perf_counter()
    pkt = pack_context_packet_v2(
        mand_chunks + ordered_gold,
        budget_tokens=budget_tokens,
        counter=counter,
        mandatory_ids=mandatory_ids,
        protected_ids=gold_list,
        user_query=query,
        conversation_text=conversation_text,
        allow_historical_pairs=True,
        prefer_current_over_stale=False,
    )
    pack_ms = round((time.perf_counter() - t_p0) * 1000.0, 2)
    gaps = diagnose_query_gaps(parsed_q, pkt["selected_chunks"], index)
    return _format_policy_result(
        policy_name=policy_name,
        is_oracle=True,
        snapshot=index.snapshot,
        initial_budget=budget_tokens,
        final_budget=budget_tokens,
        expansions=0,
        decisions=[{"step": 0, "budget_tokens": budget_tokens, "action": "offline_oracle_headroom"}],
        provisional_abstain=(len(gold_list) == 0),
        abstention_confidence=(1.0 if len(gold_list) == 0 else 0.0),
        abstention_reason=("oracle_no_gold" if len(gold_list) == 0 else "oracle_gold_packed"),
        gaps=gaps,
        search_ops=0,
        pool=pool,
        disc_ms=disc_ms,
        pack_ms=pack_ms,
        total_ms=round((time.perf_counter() - t_total_0) * 1000.0, 2),
        action_trace=[{"action": "offline_oracle_gold_pack", "gold_count": len(ordered_gold)}],
        pkt=pkt,
        replacement_count=0,
        evicted_count=0,
        prefix_survival=1.0,
    )


def _format_policy_result(
    *,
    policy_name: str,
    is_oracle: bool,
    snapshot: str,
    initial_budget: int,
    final_budget: int,
    expansions: int,
    decisions: list[dict[str, Any]],
    provisional_abstain: bool,
    abstention_confidence: float,
    abstention_reason: str,
    gaps: Mapping[str, Any],
    search_ops: int,
    pool: Mapping[str, Any],
    disc_ms: float,
    pack_ms: float,
    total_ms: float,
    action_trace: list[dict[str, Any]],
    pkt: Mapping[str, Any],
    replacement_count: int,
    evicted_count: int,
    prefix_survival: float,
) -> dict[str, Any]:
    return {
        "policy": policy_name,
        "is_oracle": is_oracle,
        "snapshot": snapshot,
        "initial_budget_tokens": int(initial_budget),
        "final_budget_tokens": int(final_budget),
        "expansions": int(expansions),
        "decisions": decisions,
        "provisional_abstain": bool(provisional_abstain),
        "abstention_confidence": float(abstention_confidence),
        "abstention_reason": abstention_reason,
        "evidence_sufficiency_score": float(gaps.get("evidence_sufficiency_score", 0.0)),
        "final_gaps": {
            "missing_symbols_count": len(gaps.get("missing_symbols", [])),
            "missing_repos_count": len(gaps.get("missing_repos", [])),
            "missing_files_count": len(gaps.get("missing_files", [])),
            "missing_measurement": bool(gaps.get("missing_measurement")),
            "revision_gap_count": len(gaps.get("revision_gap_ids", [])),
            "dependency_gap_count": len(gaps.get("dependency_gap_ids", [])),
            "has_observable_gap": bool(gaps.get("has_observable_gap")),
        },
        "discovery": {
            "search_ops": int(search_ops),
            "chunks_searched": len(pool),
            "unique_candidates_discovered": len(pool),
            "discovered_ids": sorted(pool.keys()),
            "discovery_latency_ms": float(disc_ms),
            "action_trace": action_trace,
        },
        "packing": {
            "packing_latency_ms": float(pack_ms),
            "rendered_total_tokens": int(pkt["rendered_total_tokens"]),
            "packet_tokens": int(pkt["packet_tokens"]),
            "fits_budget": bool(pkt["fits_budget"]),
            "selected_count": len(pkt["selected_ids"]),
            "mandatory_count": len(pkt.get("mandatory_ids") or []),
            "protected_count": len(pkt.get("protected_ids") or []),
            "replaceable_count": len(pkt.get("replaceable_ids") or []),
            "replacement_count": int(replacement_count),
            "evicted_count": int(evicted_count),
            "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
            "superseded_skipped_count": len(pkt.get("superseded_skipped_ids") or []),
            "clipped_count": len(pkt.get("clipped_ids") or []),
            "exact_prefix_survival_ratio": float(prefix_survival),
        },
        "total_latency_ms": float(total_ms),
        "packet": pkt,
    }
