"""PTL-05: Identifier-Gated Deterministic Replacement + Closed-Loop Iterative Recurrent Discovery.

Directly addresses the two root causes identified in PTL-04B:
  1. Production ``fixed_budget_replacement`` used unweighted hybrid/BM25 discovery without
     Section 6's ``char_ngram + conditional_learned`` gate and capped file lookups at 3,
     leaving 50% irrelevant density at 4K and collapsing on multi-artifact synthesis.
  2. PTL-04B's static-pool ``RecurrentEvidenceSelector`` re-scored the SAME frozen top-32
     candidate pool across loops (causing rapid Jacobian contraction rho < 0.89 after loop 1
     and a 55-73 pp discovery gap on k in {8, 16, 32} synthesis tasks).

PTL-05 introduces and tests cleanly separated arms under strict 4-way custody:
  - ``fixed_budget_replacement_v2_gated``: deterministic policy wiring Section 6's
    ``char_ngram + conditional_learned`` gate + gap-driven distinct-artifact discovery +
    submodular distinct-source packing.
  - ``IterativeRecurrentController`` (~260K params, closed-loop over R in {1, 2, 4, 8} rounds):
    at every recurrence round ``r``, updates factored state ``(h_mem, h_req, h_conf, h_budget)``,
    chooses one of 6 concrete external discovery/stopping actions, executes it against SQLite,
    and feeds the NEWLY discovered evidence into the next recurrence round!
  - ``FeedforwardIterativeSelector`` (~260K params, matched non-recurrent control): runs on the
    exact same multi-round discovered pool with a single K=1 scoring pass, cleanly isolating
    iterative-discovery gains from closed-loop recurrence gains.

Pure-stdlib compatible when PyTorch is absent (neural classes fall back to ``None``).
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover — pure stdlib CI compatibility
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .controller import pack_context_packet_v2
from .identifier_retrieval import (
    LearnedRetrievalGate,
    char_ngram_similarity,
    classify_query_profile,
    conditional_fused_search,
    search_char_ngram,
)
from .policies import (
    ControllerConfig,
    _chunk_blob_low,
    _file_matches_chunk,
    _symbol_in_text,
    diagnose_query_gaps,
    parse_observable_query,
    score_candidate_marginal_utility,
)
from .recurrent_selector import D_CAND_OBS, D_GAP_OBS, D_QUERY_OBS, count_parameters
from .retrieval import HybridRetriever
from .store import ResearchIndex
from .tokenizer import TokenCounter

# Concrete executable discovery/stopping actions for closed-loop PTL-05 rounds!
ITERATIVE_ACTIONS: tuple[str, ...] = (
    "fetch_missing_files_exact",
    "fetch_missing_symbols_char",
    "fetch_distinct_repo_artifacts",
    "fetch_graph_and_revisions",
    "fetch_dense_conceptual",
    "stop_and_pack",
)

D_QUERY_V5 = D_QUERY_OBS + 4   # 24-d query + synthesis-count observable features
D_GAP_V5 = D_GAP_OBS + 6       # 20-d dynamic round-updated gap & discovery-yield features
D_CAND_V5 = D_CAND_OBS + 6     # 30-d round-provenance & marginal-diversity candidate features
MAX_POOL_V5 = 64               # Larger candidate capacity to support k in {8, 16, 32} synthesis!

_SYNTH_K_RE = re.compile(r"\b(\d{1,2})\s+independent\s+(?:source\s+)?(?:artifacts?|files?|units?)\b", re.I)
_SYNTH_CUE_RE = re.compile(
    r"\b(?:synthesiz\w*|multi-stage|timeline|reconcile|dependency\s+chain|research\s+proposal|duplicates?\s+or\s+genuinely)\b",
    re.I,
)


def parse_observable_synthesis_intent(query: str) -> dict[str, Any]:
    """Extract strictly observable multi-artifact synthesis signals from the user query."""
    m = _SYNTH_K_RE.search(query or "")
    requested_k = int(m.group(1)) if m else 1
    requested_k = max(1, min(32, requested_k))
    is_multi = bool(requested_k >= 2 or _SYNTH_CUE_RE.search(query or ""))
    return {
        "requested_artifact_count": requested_k,
        "is_multi_artifact_request": is_multi,
    }


def _distinct_source_key(ch: Mapping[str, Any]) -> tuple[str, str]:
    return (str(ch.get("repo") or "").lower(), str(ch.get("source") or "").lower())


# ---------------------------------------------------------------------------
# Concrete Observable Discovery Action Executor (Pure Stdlib + Optional Dense)
# ---------------------------------------------------------------------------

def execute_discovery_action(
    action_name: str,
    retriever: HybridRetriever,
    query: str,
    profile: Mapping[str, Any],
    gaps: Mapping[str, Any],
    pool: dict[str, dict[str, Any]],
    working_chunks: Sequence[Mapping[str, Any]],
    *,
    round_idx: int,
    per_action_limit: int = 16,
    attempted_files: set[str] | None = None,
    attempted_syms: set[str] | None = None,
) -> dict[str, Any]:
    """Execute one concrete external retrieval action and merge new chunks into ``pool``."""
    t0 = time.perf_counter()
    index = retriever.index
    parsed = profile["parsed_query"]
    include_sup = not bool(parsed.get("wants_current_only"))
    named_repos = list(parsed.get("named_repos") or [])
    primary_repo = named_repos[0] if len(named_repos) == 1 else None
    covered_sources = {_distinct_source_key(c) for c in pool.values()}

    if action_name == "stop_and_pack":
        return {"action": action_name, "added": 0, "added_distinct_sources": 0, "latency_ms": 0.0}

    fetched: list[dict[str, Any]] = []

    if action_name == "fetch_missing_files_exact":
        missing_files = list(gaps.get("missing_files") or [])
        # Also look at all query file_paths not yet covered in pool
        for fp in parsed.get("file_paths") or []:
            if fp not in missing_files and not any(_file_matches_chunk(fp, c) for c in pool.values()):
                missing_files.append(fp)
        if attempted_files is not None:
            fresh_files = [f for f in missing_files if f not in attempted_files]
            if fresh_files:
                missing_files = fresh_files
        for fp in missing_files[:8]:
            if attempted_files is not None:
                attempted_files.add(fp)
            fp_clean = fp.lstrip("./")
            repo_filter = primary_repo
            rel_suffix = fp_clean
            for rn in named_repos:
                if fp_clean.lower().startswith(rn.lower() + "/"):
                    repo_filter = rn
                    rel_suffix = fp_clean[len(rn) + 1 :]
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
            if not include_sup:
                sql += " AND c.is_superseded = 0"
            sql += " ORDER BY c.is_superseded ASC, c.ordinal ASC LIMIT 4"
            for row in index.db.execute(sql, params).fetchall():
                fetched.append(index._chunk_from_row(row))

    elif action_name == "fetch_missing_symbols_char":
        miss_syms = list(gaps.get("missing_symbols") or [])
        cand_syms = list(
            dict.fromkeys(
                miss_syms
                + list(profile.get("hex_hashes") or [])
                + list(profile.get("lean_symbols") or [])
                + list(profile.get("exp_ids") or [])
                + list(profile.get("distinctive_symbols") or [])
            )
        )
        if attempted_syms is not None:
            fresh_s = [s for s in cand_syms if s not in attempted_syms]
            if fresh_s:
                cand_syms = fresh_s
        for sym in cand_syms[:4]:
            if attempted_syms is not None:
                attempted_syms.add(sym)
            sub_q = f"{primary_repo} {sym}" if primary_repo else sym
            hits = search_char_ngram(retriever, sub_q, limit=max(8, per_action_limit // 2), repo=primary_repo, include_superseded=include_sup)
            fetched.extend(hits)
        # Fallback to anchor terms not yet covered in working_chunks
        if not fetched:
            w_text = "\n".join(_chunk_blob_low(c) for c in working_chunks)
            miss_terms = [t for t in parsed.get("terms") or [] if len(t) >= 5 and t not in w_text][:6]
            if miss_terms:
                q_ref = " ".join(([primary_repo] if primary_repo else []) + miss_terms)
                fetched.extend(search_char_ngram(retriever, q_ref, limit=per_action_limit, repo=primary_repo, include_superseded=include_sup))

    elif action_name == "fetch_distinct_repo_artifacts":
        # Multi-artifact synthesis discovery: find NEW uncovered (repo, source) files in target repo!
        target_repos = named_repos or list({str(c.get("repo") or "") for c in working_chunks[:4] if c.get("repo")})
        anchor_terms = [t for t in (parsed.get("terms") or []) if len(t) >= 4][:10]
        # 1. Broadened repo-scoped lexical search prioritizing uncovered sources
        if target_repos:
            for rn in target_repos[:2]:
                q_sub = " ".join(anchor_terms[:6]) if anchor_terms else query
                lex = retriever.search_lexical(q_sub, limit=max(48, per_action_limit * 3), repo=rn, include_superseded=include_sup)
                # First pass: strictly uncovered distinct sources!
                for h in lex:
                    if _distinct_source_key(h) not in covered_sources:
                        fetched.append(h)
                        if len(fetched) >= per_action_limit:
                            break
                # 2. If still need more distinct artifacts (e.g. k=16/32), pull diverse substantive chunks from uncovered files in that repo!
                if len(fetched) < per_action_limit:
                    seen_src_local = set(covered_sources) | {_distinct_source_key(h) for h in fetched}
                    sql = (
                        "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                        "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
                        "WHERE c.repo = ? AND c.is_superseded = 0 AND b.bonsai_tokens >= 60 "
                        "ORDER BY c.ordinal ASC, c.id ASC LIMIT 180"
                    )
                    rows = index.db.execute(sql, (rn,)).fetchall()
                    # Rank uncovered-source chunks by query-term overlap + artifact richness
                    scored_div: list[tuple[float, str, dict[str, Any]]] = []
                    for row in rows:
                        sk = (str(row["repo"]).lower(), str(row["source"]).lower())
                        if sk in seen_src_local:
                            continue
                        ch = index._chunk_from_row(row)
                        bl = _chunk_blob_low(ch)
                        ov = sum(1 for t in anchor_terms if t in bl) / max(1, len(anchor_terms))
                        rich_bonus = 0.15 if ch.get("artifact_type") in ("report", "paper", "proof", "code", "negative_result") else 0.0
                        scored_div.append((ov + rich_bonus, ch["id"], ch))
                    scored_div.sort(key=lambda x: (-x[0], x[1]))
                    for _sc, _cid, ch in scored_div:
                        sk = _distinct_source_key(ch)
                        if sk in seen_src_local:
                            continue
                        seen_src_local.add(sk)
                        fetched.append(ch)
                        if len(fetched) >= per_action_limit:
                            break
        else:
            lex = retriever.search_lexical(query, limit=per_action_limit * 3, include_superseded=include_sup)
            for h in lex:
                if _distinct_source_key(h) not in covered_sources:
                    fetched.append(h)
                    if len(fetched) >= per_action_limit:
                        break

    elif action_name == "fetch_graph_and_revisions":
        # Direct revision + counterevidence + 1-hop typed dependency expansion from current top working chunks
        direct_ids: list[str] = []
        for k_gap in ("revision_gap_ids", "counterevidence_gap_ids", "dependency_gap_ids"):
            for gid in gaps.get(k_gap) or []:
                if gid not in pool and gid not in direct_ids:
                    direct_ids.append(gid)
        if direct_ids:
            fetched.extend(index.get_chunks(direct_ids[:per_action_limit]).values())
        seed_ids = [str(c["id"]) for c in working_chunks[:8]] or list(pool.keys())[:8]
        if seed_ids:
            etypes = ["depends_on", "supports", "implements", "proves", "reproduces", "supersedes", "contradicts", "falsifies"]
            edges = index.get_edges(seed_ids, edge_types=etypes, direction="both", limit=32)
            nbr_ids: list[str] = []
            for e in edges:
                for nid in (e["src_id"], e["dst_id"]):
                    if nid and len(nid) == 64 and nid not in pool and nid not in nbr_ids:
                        nbr_ids.append(nid)
            if nbr_ids:
                fetched.extend(index.get_chunks(nbr_ids[:per_action_limit]).values())

    elif action_name == "fetch_dense_conceptual":
        if retriever.dense is not None:
            fetched.extend(retriever.search_dense(query, limit=per_action_limit * 2, repo=primary_repo, include_superseded=include_sup))
        else:
            # Pure-stdlib graceful fallback when dense is not attached
            fetched.extend(retriever.search_lexical(query, limit=per_action_limit * 2, repo=primary_repo, include_superseded=include_sup))

    # Merge genuinely new chunks into pool with round provenance!
    added = 0
    added_distinct = 0
    prev_sources = set(covered_sources)
    for ch in fetched:
        cid = str(ch["id"])
        if cid in pool:
            continue
        item = dict(ch)
        item["discovered_round"] = round_idx
        item["discovery_action"] = action_name
        item["retrieval_score"] = round(max(float(item.get("retrieval_score") or 0.0), 0.015), 6)
        item["retrieval_source"] = f"r{round_idx}:{action_name}"
        pool[cid] = item
        added += 1
        sk = _distinct_source_key(item)
        if sk not in prev_sources:
            prev_sources.add(sk)
            added_distinct += 1
        if added >= per_action_limit:
            break

    return {
        "action": action_name,
        "added": added,
        "added_distinct_sources": added_distinct,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# Arm 1 (Deterministic Upgrade): fixed_budget_replacement_v2_gated
# ---------------------------------------------------------------------------

def _pack_diversity_aware_v2(
    query: str,
    parsed: Mapping[str, Any],
    profile: Mapping[str, Any],
    synth_intent: Mapping[str, Any],
    pool: Mapping[str, dict[str, Any]],
    gaps: Mapping[str, Any],
    *,
    budget_tokens: int,
    counter: TokenCounter,
    cfg: ControllerConfig,
    score_overrides: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Greedy submodular diversity-aware ordering + strict pack_context_packet_v2."""
    cands = list(pool.values())
    if not cands:
        return pack_context_packet_v2([], budget_tokens=budget_tokens, counter=counter, user_query=query)

    is_multi = bool(synth_intent["is_multi_artifact_request"])
    req_k = int(synth_intent["requested_artifact_count"])
    targets = list(
        dict.fromkeys(
            list(profile.get("hex_hashes") or [])
            + list(profile.get("lean_symbols") or [])
            + list(profile.get("exp_ids") or [])
            + list(profile.get("file_paths") or [])
            + list(profile.get("distinctive_symbols") or [])
        )
    )

    # Precompute static per-candidate char_ngram similarity ONCE outside the O(M^2) greedy loop!
    ch_sim_map: dict[str, float] = {}
    if targets and score_overrides is None:
        for ch in cands:
            hay = f"{ch.get('source','')} {ch.get('revision','')} {ch.get('text','')[:800]}"
            ch_sim_map[str(ch["id"])] = char_ngram_similarity(targets, hay)

    ordered: list[dict[str, Any]] = []
    remaining = list(cands)
    sel_sources: set[tuple[str, str]] = set()
    est_tokens = counter.count(query) + 120
    max_ret = max((float(c.get("retrieval_score") or 0.0) for c in cands), default=1.0) or 1.0
    # Greedy submodular selection favoring uncovered files/symbols and distinct sources
    max_picks = min(len(remaining), 36)
    for _ in range(max_picks):
        if not remaining:
            break
        best_i = 0
        best_val = -1e9
        for i, ch in enumerate(remaining):
            cid = str(ch["id"])
            if score_overrides is not None and cid in score_overrides:
                base_sc = float(score_overrides[cid])
                toks = max(48, int(ch.get("bonsai_tokens") or 200))
                # Mild token-efficiency + distinct-source diversity term for synthesis packing
                sk = _distinct_source_key(ch)
                div_bonus = (0.35 if (is_multi and sk not in sel_sources) else (-0.25 if (is_multi and sk in sel_sources) else 0.0))
                val = base_sc + div_bonus - (0.08 * math.log2(max(1.0, toks / 160.0)))
            else:
                u = score_candidate_marginal_utility(
                    ch, parsed_query=parsed, already_selected=ordered, gaps=gaps, max_ret_score=max_ret, cfg=cfg
                )
                val = float(u["marginal_per_token"]) + 0.28 * ch_sim_map.get(cid, 0.0)
                # Multi-artifact synthesis distinct-source diversity bonus
                sk = _distinct_source_key(ch)
                if is_multi and len(sel_sources) < req_k:
                    if sk not in sel_sources:
                        val += 0.45
                    else:
                        val -= 0.40
            if val > best_val:
                best_val = val
                best_i = i
        chosen = remaining.pop(best_i)
        ordered.append(chosen)
        sel_sources.add(_distinct_source_key(chosen))
        est_tokens += int(chosen.get("bonsai_tokens") or 200)
        if est_tokens > int(budget_tokens * 1.45) and len(ordered) >= 12:
            break

    # Append leftovers in stable order so pack_context_packet_v2 can fill small gaps if oversized items skip
    ordered.extend(remaining)
    return pack_context_packet_v2(
        ordered,
        budget_tokens=budget_tokens,
        counter=counter,
        user_query=query,
        allow_historical_pairs=bool(parsed.get("wants_historical_comparison")),
    )


def run_fixed_budget_replacement_v2_gated(
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int = 4096,
    gate: LearnedRetrievalGate | None = None,
    known_repos: Sequence[str] | None = None,
    max_rounds: int = 3,
    cfg: ControllerConfig | None = None,
) -> dict[str, Any]:
    """PTL-05 Deterministic Upgrade: Section 6 conditional gate + multi-round gap-driven discovery."""
    t0 = time.perf_counter()
    c_cfg = cfg or ControllerConfig()
    index = retriever.index
    if known_repos is None:
        known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]

    profile = classify_query_profile(query, known_repos=known_repos)
    parsed = profile["parsed_query"]
    synth_intent = parse_observable_synthesis_intent(query)

    # Round 0: Section 6 conditional_fused_search (char_ngram + BM25 + dense + graph)
    t_disc = time.perf_counter()
    init_res = conditional_fused_search(
        retriever,
        query,
        limit=40,
        include_superseded=not bool(parsed.get("wants_current_only")),
        gate=gate,
        known_repos=known_repos,
    )
    pool: dict[str, dict[str, Any]] = {}
    for ch in init_res["results"]:
        item = dict(ch)
        item["discovered_round"] = 0
        item["discovery_action"] = "conditional_fused_init"
        pool[str(ch["id"])] = item

    # Initial pack & gap diagnosis
    gaps = diagnose_query_gaps(parsed, list(pool.values())[:10], index)
    pkt = _pack_diversity_aware_v2(query, parsed, profile, synth_intent, pool, gaps, budget_tokens=budget_tokens, counter=counter, cfg=c_cfg)

    action_trace: list[dict[str, Any]] = []
    attempted_files: set[str] = set()
    attempted_syms: set[str] = set()
    replacements = 0
    prev_sel_ids = list(pkt["selected_ids"])

    # Deterministic gap-driven multi-round follow-up discovery!
    for r in range(1, max_rounds + 1):
        working = pkt["selected_chunks"]
        gaps = diagnose_query_gaps(parsed, working, index)
        distinct_in_pool = len({_distinct_source_key(c) for c in pool.values()})
        req_k = int(synth_intent["requested_artifact_count"])

        if gaps.get("missing_files") and any(f not in attempted_files for f in gaps["missing_files"]):
            act = "fetch_missing_files_exact"
        elif gaps.get("revision_gap_ids") or gaps.get("counterevidence_gap_ids") or gaps.get("dependency_gap_ids"):
            act = "fetch_graph_and_revisions"
        elif gaps.get("missing_symbols") and any(s not in attempted_syms for s in gaps["missing_symbols"]):
            act = "fetch_missing_symbols_char"
        elif synth_intent["is_multi_artifact_request"] and distinct_in_pool < min(req_k + 4, 40):
            act = "fetch_distinct_repo_artifacts"
        elif r == 1 and profile["query_class"] == "conceptual" and retriever.dense is not None:
            act = "fetch_dense_conceptual"
        else:
            action_trace.append({"round": r, "action": "stop_and_pack", "added": 0})
            break

        step_res = execute_discovery_action(
            act, retriever, query, profile, gaps, pool, working,
            round_idx=r, per_action_limit=16, attempted_files=attempted_files, attempted_syms=attempted_syms,
        )
        action_trace.append({"round": r, **step_res})
        if step_res["added"] > 0:
            gaps_new = diagnose_query_gaps(parsed, working, index)
            pkt_new = _pack_diversity_aware_v2(query, parsed, profile, synth_intent, pool, gaps_new, budget_tokens=budget_tokens, counter=counter, cfg=c_cfg)
            if pkt_new["selected_ids"] != prev_sel_ids:
                replacements += len(set(prev_sel_ids) - set(pkt_new["selected_ids"]))
                pkt = pkt_new
                prev_sel_ids = list(pkt["selected_ids"])
        elif act == "fetch_distinct_repo_artifacts":
            break

    disc_ms = round((time.perf_counter() - t_disc) * 1000.0, 2)
    final_gaps = diagnose_query_gaps(parsed, pkt["selected_chunks"], index)
    # Observable abstention check (identical safety guard as v1: never false-abstain on weak matches)
    dist_syms = list(parsed.get("distinctive_symbols") or [])
    w_joined = "\n".join(_chunk_blob_low(c) for c in pkt["selected_chunks"])
    provisional_abstain = bool(
        (not pkt["selected_chunks"])
        or (len(dist_syms) >= 1 and all(not _symbol_in_text(s, w_joined) for s in dist_syms) and final_gaps["term_coverage"] < 0.28)
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "policy": "fixed_budget_replacement_v2_gated",
        "initial_budget_tokens": budget_tokens,
        "final_budget_tokens": budget_tokens,
        "expansions": 0,
        "provisional_abstain": provisional_abstain,
        "action_trace": action_trace,
        "discovery": {
            "search_ops": 1 + len(action_trace),
            "chunks_searched": len(pool),
            "discovered_ids": list(pool.keys()),
            "distinct_sources_discovered": len({_distinct_source_key(c) for c in pool.values()}),
            "discovery_latency_ms": disc_ms,
        },
        "packing": {
            "packing_latency_ms": max(0.0, round(total_ms - disc_ms, 2)),
            "rendered_total_tokens": pkt["rendered_total_tokens"],
            "fits_budget": pkt["fits_budget"],
            "selected_count": len(pkt["selected_ids"]),
            "replacement_count": replacements,
            "evicted_count": replacements,
            "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
            "clipped_count": len(pkt.get("clipped_ids") or []),
            "exact_prefix_survival_ratio": 1.0,
        },
        "total_latency_ms": total_ms,
        "packet": pkt,
    }


# ---------------------------------------------------------------------------
# Dynamic Round-Aware Observable Feature Extraction (ZERO Oracle Leakage!)
# ---------------------------------------------------------------------------

def extract_dynamic_round_features(
    query: str,
    profile: Mapping[str, Any],
    synth_intent: Mapping[str, Any],
    pool: Mapping[str, dict[str, Any]],
    working_chunks: Sequence[Mapping[str, Any]],
    gaps: Mapping[str, Any],
    *,
    budget_tokens: int,
    round_idx: int,
    max_rounds: int,
    last_added: int,
    last_added_distinct: int,
    max_candidates: int = MAX_POOL_V5,
) -> dict[str, Any]:
    """Extract strictly observable dynamic features at round ``round_idx`` (zero oracle access)."""
    parsed = profile["parsed_query"]
    terms = list(parsed.get("terms") or [])
    syms = list(parsed.get("symbols") or [])
    fps = list(parsed.get("file_paths") or [])
    nrepos = list(parsed.get("named_repos") or [])
    req_k = int(synth_intent["requested_artifact_count"])
    is_multi = 1.0 if synth_intent["is_multi_artifact_request"] else 0.0

    # 1. Query vector (24-d)
    q_base = list(profile["feature_vector"])  # 12-d
    q_extra = [
        min(1.0, len(terms) / 20.0),
        min(1.0, len(fps) / 8.0),
        min(1.0, len(parsed.get("distinctive_symbols") or []) / 4.0),
        1.0 if parsed.get("wants_current_only") else 0.0,
        1.0 if parsed.get("wants_lean") else 0.0,
        1.0 if parsed.get("wants_measurement") else 0.0,
        math.log2(max(256, budget_tokens)) / 15.0,
        min(1.0, len(pool) / float(max_candidates)),
        is_multi,
        min(1.0, math.log2(max(1, req_k)) / 5.0),
        min(1.0, req_k / 32.0),
        min(1.0, len(nrepos) / 3.0),
    ]
    q_vec = [round(float(x), 5) for x in (q_base + q_extra)]
    assert len(q_vec) == D_QUERY_V5

    # 2. Dynamic Gap & Round State Vector (20-d)
    distinct_pool = len({_distinct_source_key(c) for c in pool.values()})
    distinct_work = len({_distinct_source_key(c) for c in working_chunks})
    work_toks = sum(int(c.get("bonsai_tokens") or 160) for c in working_chunks)
    cands_list = list(pool.values())
    top_sc = max((float(c.get("retrieval_score") or 0.0) for c in cands_list), default=0.0)
    mean_sc = sum(float(c.get("retrieval_score") or 0.0) for c in cands_list) / max(1, len(cands_list))

    gap_vec = [
        len(gaps.get("missing_symbols") or []) / max(1.0, float(len(syms) or 1)),
        len(gaps.get("missing_files") or []) / max(1.0, float(len(fps) or 1)),
        len(gaps.get("missing_repos") or []) / max(1.0, float(len(nrepos) or 1)),
        1.0 if gaps.get("missing_measurement") else 0.0,
        min(1.0, len(gaps.get("revision_gap_ids") or []) / 4.0),
        min(1.0, len(gaps.get("dependency_gap_ids") or []) / 6.0),
        min(1.0, len(gaps.get("counterevidence_gap_ids") or []) / 4.0),
        float(gaps.get("term_coverage") or 0.0),
        min(1.0, work_toks / max(256.0, float(budget_tokens))),
        min(1.0, len(working_chunks) / 16.0),
        min(1.0, top_sc * 10.0),
        min(1.0, (top_sc - mean_sc) * 15.0),
        1.0 if any(c.get("is_superseded") for c in cands_list[:12]) else 0.0,
        min(1.0, len(cands_list) / float(max_candidates)),
        # New PTL-05 closed-loop discovery state features (6-d):
        round_idx / max(1.0, float(max_rounds)),
        min(1.0, last_added / 16.0),
        min(1.0, last_added_distinct / 12.0),
        min(1.0, distinct_pool / max(1.0, float(req_k))),
        min(1.0, distinct_work / max(1.0, float(req_k))),
        1.0 if distinct_pool < req_k else 0.0,
    ]
    gap_vec = [round(float(x), 5) for x in gap_vec]
    assert len(gap_vec) == D_GAP_V5

    # 3. Candidate Feature Matrix ([M, 30]) — sort stably by retrieval score & round recency, cap at max_candidates
    cands_sorted = sorted(
        cands_list,
        key=lambda c: (-float(c.get("retrieval_score") or 0.0), int(c.get("discovered_round") or 0), str(c["id"])),
    )[:max_candidates]

    targets = list(
        dict.fromkeys(
            list(profile.get("hex_hashes") or [])
            + list(profile.get("lean_symbols") or [])
            + list(profile.get("exp_ids") or [])
            + list(profile.get("file_paths") or [])
            + list(profile.get("distinctive_symbols") or [])
        )
    )
    work_ids = {str(c["id"]) for c in working_chunks}
    work_sources = {_distinct_source_key(c) for c in working_chunks}
    work_text = "\n".join(_chunk_blob_low(c) for c in working_chunks)
    src_counts = Counter(_distinct_source_key(c) for c in cands_sorted)
    rev_gap_set = set(gaps.get("revision_gap_ids") or [])
    dep_gap_set = set(gaps.get("dependency_gap_ids") or [])
    con_gap_set = set(gaps.get("counterevidence_gap_ids") or [])

    cand_vecs: list[list[float]] = []
    for rank_i, ch in enumerate(cands_sorted):
        cid = str(ch["id"])
        bl = _chunk_blob_low(ch)
        toks = max(16, int(ch.get("bonsai_tokens") or 160))
        term_hit = sum(1 for t in terms if t in bl) / max(1, len(terms))
        new_term_hit = sum(1 for t in terms if (t in bl and t not in work_text)) / max(1, len(terms))
        sym_hit = sum(1 for s in syms if _symbol_in_text(s, bl)) / max(1, len(syms)) if syms else 0.0
        file_hit = 1.0 if any(_file_matches_chunk(fp, ch) for fp in fps) else 0.0
        repo_hit = 1.0 if (nrepos and str(ch.get("repo") or "").lower() in {r.lower() for r in nrepos}) else 0.0
        ch_sim = char_ngram_similarity(targets, f"{ch.get('source','')} {ch.get('revision','')} {ch.get('text','')[:700]}") if targets else 0.0
        rsrc = str(ch.get("retrieval_source") or "")
        sk = _distinct_source_key(ch)
        disc_r = int(ch.get("discovered_round") or 0)
        art = str(ch.get("artifact_type") or "")

        vec = [
            min(1.0, float(ch.get("retrieval_score") or 0.0) * 12.0),
            1.0 / (1.0 + rank_i * 0.25),
            term_hit,
            sym_hit,
            file_hit,
            repo_hit,
            min(1.0, ch_sim / 2.0),
            min(1.0, toks / max(256.0, float(budget_tokens))),
            math.log2(max(16, toks)) / 12.0,
            1.0 if ch.get("is_superseded") else 0.0,
            1.0 if cid in rev_gap_set else 0.0,
            1.0 if cid in dep_gap_set else 0.0,
            1.0 if cid in con_gap_set else 0.0,
            1.0 if "bm25" in rsrc or "lexical" in rsrc else 0.0,
            1.0 if "char" in rsrc else 0.0,
            1.0 if "dense" in rsrc else 0.0,
            1.0 if "graph" in rsrc else 0.0,
            1.0 if art in ("report", "paper") else 0.0,
            1.0 if art == "proof" or art == "lean_proof" else 0.0,
            1.0 if art == "negative_result" else 0.0,
            1.0 if art == "code" else 0.0,
            1.0 if bool(re.search(r"\b\d+(?:\.\d+)?\b", str(ch.get("text") or ""))) else 0.0,
            min(1.0, (src_counts[sk] - 1) / 4.0),
            1.0 if cid in work_ids else 0.0,
            # New PTL-05 dynamic round-provenance & marginal diversity features (6-d):
            disc_r / max(1.0, float(max_rounds)),
            1.0 if (disc_r == round_idx and round_idx > 0) else 0.0,
            1.0 if sk not in work_sources else 0.0,
            new_term_hit,
            1.0 if "distinct_repo" in rsrc else 0.0,
            1.0 if "missing_files" in rsrc else 0.0,
        ]
        cand_vecs.append([round(float(x), 5) for x in vec])
        assert len(vec) == D_CAND_V5

    return {
        "q_vec": q_vec,
        "gap_vec": gap_vec,
        "cand_vecs": cand_vecs,
        "candidates": cands_sorted,
    }


# ---------------------------------------------------------------------------
# PTL-05 Neural Models: Closed-Loop IterativeRecurrentController & Matched FF Control
# ---------------------------------------------------------------------------

if torch is not None and nn is not None:

    class _DynamicLoopStepBlock(nn.Module):
        """One shared-weight closed-loop update block ingesting NEW round observations."""

        def __init__(self, d_slot: int = 64, n_heads: int = 4) -> None:
            super().__init__()
            self.d_slot = d_slot
            self.slot_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.slot_ln1 = nn.LayerNorm(d_slot)
            self.self_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.slot_ln2 = nn.LayerNorm(d_slot)
            self.slot_ffn = nn.Sequential(
                nn.Linear(d_slot, d_slot * 3),
                nn.SiLU(),
                nn.Linear(d_slot * 3, d_slot),
            )
            self.slot_gate = nn.Linear(d_slot * 3, d_slot)  # fuses prev_slot + attn_slot + new_gap_slot
            self.slot_ln3 = nn.LayerNorm(d_slot)

            self.cand_ctx_proj = nn.Linear(d_slot * 4, d_slot)
            self.cand_ffn = nn.Sequential(
                nn.Linear(d_slot * 2, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
            )
            self.cand_ln = nn.LayerNorm(d_slot)
            self.cand_score_head = nn.Linear(d_slot * 2, 1)

        def forward(
            self,
            h_query: torch.Tensor,         # [B, d]
            h_cands: torch.Tensor,         # [B, M, d]
            prev_slots: torch.Tensor,      # [B, 4, d]
            obs_gap_slots: torch.Tensor,   # [B, 4, d] (fresh round gap observations!)
            cand_mask: torch.Tensor,       # [B, M] bool
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            safe_pad = (~cand_mask).clone()
            all_pad = safe_pad.all(dim=1)
            if all_pad.any():
                safe_pad[all_pad, 0] = False

            # Dynamic slots attend over the (expanded!) candidate pool
            attn_out, _ = self.slot_attn(prev_slots, h_cands, h_cands, key_padding_mask=safe_pad, need_weights=False)
            slots_1 = self.slot_ln1(prev_slots + attn_out)

            # Slot-to-slot + query self-interaction
            q_and_slots = torch.cat([h_query.unsqueeze(1), slots_1], dim=1)
            sa_out, _ = self.self_attn(q_and_slots, q_and_slots, q_and_slots, need_weights=False)
            slots_2 = self.slot_ln2(slots_1 + sa_out[:, 1:, :])

            # Closed-loop gated fusion of recurrent state + fresh round gap observation
            ffn_delta = self.slot_ffn(slots_2 + 0.5 * obs_gap_slots)
            gate = torch.sigmoid(self.slot_gate(torch.cat([prev_slots, slots_2, obs_gap_slots], dim=-1)))
            new_slots = self.slot_ln3(prev_slots + gate * ffn_delta)

            # Score every candidate conditioned on [h_query, h_mem, h_req, h_budget]
            ctx = self.cand_ctx_proj(
                torch.cat([h_query, new_slots[:, 0, :], new_slots[:, 1, :], new_slots[:, 3, :]], dim=-1)
            )
            ctx_exp = ctx.unsqueeze(1).expand_as(h_cands)
            new_cands = self.cand_ln(h_cands + 0.5 * self.cand_ffn(torch.cat([h_cands, ctx_exp], dim=-1)))
            cand_logits = self.cand_score_head(torch.cat([new_cands, ctx_exp], dim=-1)).squeeze(-1)
            cand_logits = cand_logits.masked_fill(~cand_mask, -1e4)
            return new_slots, new_cands, cand_logits


    class IterativeRecurrentController(nn.Module):
        """PTL-05 Closed-Loop Shared-Weight Recurrent Controller (~260K params).

        Runs step-by-step across real multi-round discovery trajectories where each loop
        observes NEWLY fetched candidates and updated gap features, emits a concrete next
        retrieval action (or ``stop_and_pack``), and refines candidate selection scores.
        """

        def __init__(self, d_slot: int = 64, n_heads: int = 4) -> None:
            super().__init__()
            self.arch_name = "iterative_recurrent_controller"
            self.d_slot = d_slot
            self.query_enc = nn.Sequential(
                nn.Linear(D_QUERY_V5, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.cand_enc = nn.Sequential(
                nn.Linear(D_CAND_V5, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.gap_enc = nn.Sequential(
                nn.Linear(D_GAP_V5 + D_QUERY_V5, d_slot * 4),
                nn.SiLU(),
                nn.Linear(d_slot * 4, d_slot * 4),
                nn.LayerNorm(d_slot * 4),
            )
            self.step_block = _DynamicLoopStepBlock(d_slot=d_slot, n_heads=n_heads)
            self.action_head = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, len(ITERATIVE_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_slot * 2, 1)

        def step_round(
            self,
            q_vec: torch.Tensor,            # [B, D_QUERY_V5]
            gap_vec: torch.Tensor,          # [B, D_GAP_V5]
            cand_vecs: torch.Tensor,        # [B, M, D_CAND_V5]
            cand_mask: torch.Tensor,        # [B, M] bool
            prev_slots: torch.Tensor | None = None,  # [B, 4, d]
        ) -> dict[str, torch.Tensor]:
            h_query = self.query_enc(q_vec)
            h_cands = self.cand_enc(cand_vecs)
            obs_gap_slots = self.gap_enc(torch.cat([gap_vec, q_vec], dim=-1)).view(-1, 4, self.d_slot)
            if prev_slots is None:
                prev_slots = obs_gap_slots
            new_slots, _new_cands, cand_logits = self.step_block(
                h_query, h_cands, prev_slots, obs_gap_slots, cand_mask
            )
            flat = new_slots.reshape(new_slots.size(0), -1)
            action_logits = self.action_head(flat)
            stop_prob = torch.sigmoid(
                self.stop_head(torch.cat([new_slots[:, 2, :], new_slots[:, 3, :]], dim=-1))
            ).squeeze(-1)
            return {
                "slots": new_slots,
                "cand_logits": cand_logits,
                "action_logits": action_logits,
                "stop_prob": stop_prob,
            }


    class FeedforwardIterativeSelector(nn.Module):
        """Parameter-matched (~258K params) K=1 non-recurrent control over the SAME iterative pool."""

        def __init__(self, d_slot: int = 82, n_heads: int = 2) -> None:
            super().__init__()
            self.arch_name = "feedforward_iterative_control"
            self.d_slot = d_slot
            self.query_enc = nn.Sequential(
                nn.Linear(D_QUERY_V5, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.cand_enc = nn.Sequential(
                nn.Linear(D_CAND_V5, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.gap_enc = nn.Sequential(
                nn.Linear(D_GAP_V5 + D_QUERY_V5, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot * 2),
                nn.LayerNorm(d_slot * 2),
            )
            self.cross_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.cand_mlp = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 3),
                nn.SiLU(),
                nn.Linear(d_slot * 3, d_slot),
                nn.LayerNorm(d_slot),
                nn.SiLU(),
                nn.Linear(d_slot, 1),
            )
            self.action_head = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, len(ITERATIVE_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_slot * 4, 1)

        def step_round(
            self,
            q_vec: torch.Tensor,
            gap_vec: torch.Tensor,
            cand_vecs: torch.Tensor,
            cand_mask: torch.Tensor,
            prev_slots: torch.Tensor | None = None,
        ) -> dict[str, torch.Tensor]:
            _ = prev_slots  # Explicitly stateless!
            hq = self.query_enc(q_vec)
            hc = self.cand_enc(cand_vecs)
            hg = self.gap_enc(torch.cat([gap_vec, q_vec], dim=-1))
            safe_pad = (~cand_mask).clone()
            all_pad = safe_pad.all(dim=1)
            if all_pad.any():
                safe_pad[all_pad, 0] = False
            pooled, _ = self.cross_attn(hq.unsqueeze(1), hc, hc, key_padding_mask=safe_pad, need_weights=False)
            pooled = pooled.squeeze(1)
            glob = torch.cat([hq, pooled, hg], dim=-1)
            c_in = torch.cat([hc, hq.unsqueeze(1).expand_as(hc), hg.unsqueeze(1).expand(-1, hc.size(1), -1)], dim=-1)
            cand_logits = self.cand_mlp(c_in).squeeze(-1).masked_fill(~cand_mask, -1e4)
            action_logits = self.action_head(glob)
            stop_prob = torch.sigmoid(self.stop_head(glob)).squeeze(-1)
            return {
                "slots": None,  # type: ignore[dict-item]
                "cand_logits": cand_logits,
                "action_logits": action_logits,
                "stop_prob": stop_prob,
            }

else:  # pragma: no cover — pure stdlib CI fallback
    IterativeRecurrentController = None  # type: ignore[assignment,misc]
    FeedforwardIterativeSelector = None  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Counterfactual Multi-Round Trajectory Builder & CPU Trainer (STRICTLY dev!)
# ---------------------------------------------------------------------------

def build_iterative_counterfactual_trajectories(
    tasks: Sequence[Mapping[str, Any]],
    retriever: HybridRetriever,
    counter: TokenCounter,
    *,
    allowed_split: str = "dev",
    budgets: Sequence[int] = (2048, 4096),
    max_rounds: int = 4,
    gate: LearnedRetrievalGate | None = None,
    known_repos: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build multi-round counterfactual discovery + packing trajectories strictly on ``allowed_split``."""
    for t in tasks:
        if str(t.get("split")) != allowed_split:
            raise ValueError(f"PTL-05 SPLIT LEAKAGE GUARD: refusing split={t.get('split')!r} (expected {allowed_split!r})")

    index = retriever.index
    if known_repos is None:
        known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]
    cfg = ControllerConfig()

    trajectories: list[dict[str, Any]] = []
    for t in tasks:
        q = str(t["query"])
        gold_ids = set(t.get("gold_evidence_ids") or [])
        expect_abstain = bool(t.get("expect_abstain"))
        profile = classify_query_profile(q, known_repos=known_repos)
        parsed = profile["parsed_query"]
        synth_intent = parse_observable_synthesis_intent(q)

        # Round 0 initial conditional pool (shared across budgets for this task)
        init_hits = conditional_fused_search(
            retriever, q, limit=32, include_superseded=not bool(parsed.get("wants_current_only")),
            gate=gate, known_repos=known_repos,
        )["results"]

        for b in budgets:
            pool: dict[str, dict[str, Any]] = {}
            for ch in init_hits:
                it = dict(ch)
                it["discovered_round"] = 0
                it["discovery_action"] = "conditional_fused_init"
                pool[str(ch["id"])] = it

            gaps = diagnose_query_gaps(parsed, list(pool.values())[:8], index)
            pkt = _pack_diversity_aware_v2(q, parsed, profile, synth_intent, pool, gaps, budget_tokens=b, counter=counter, cfg=cfg)
            attempted_files: set[str] = set()
            attempted_syms: set[str] = set()
            last_added = len(pool)
            last_added_dist = len({_distinct_source_key(c) for c in pool.values()})

            round_records: list[dict[str, Any]] = []
            for r in range(max_rounds):
                working = pkt["selected_chunks"]
                gaps = diagnose_query_gaps(parsed, working, index)
                obs = extract_dynamic_round_features(
                    q, profile, synth_intent, pool, working, gaps,
                    budget_tokens=b, round_idx=r, max_rounds=max_rounds,
                    last_added=last_added, last_added_distinct=last_added_dist,
                )

                # Counterfactual evaluation of ALL 5 discovery actions from the EXACT SAME state!
                best_act_idx = ITERATIVE_ACTIONS.index("stop_and_pack")
                best_gain = 0.0
                best_pool_after: dict[str, dict[str, Any]] | None = None
                best_step_stats: dict[str, Any] = {"added": 0, "added_distinct_sources": 0}

                if not expect_abstain and gold_ids and (len(gold_ids & set(pool.keys())) < len(gold_ids)):
                    cur_gold_in_pool = len(gold_ids & set(pool.keys()))
                    for a_idx, a_name in enumerate(ITERATIVE_ACTIONS[:-1]):
                        trial_pool = dict(pool)
                        res_a = execute_discovery_action(
                            a_name, retriever, q, profile, gaps, trial_pool, working,
                            round_idx=r + 1, per_action_limit=16,
                            attempted_files=set(attempted_files), attempted_syms=set(attempted_syms),
                        )
                        new_gold = len(gold_ids & set(trial_pool.keys())) - cur_gold_in_pool
                        # Penalize bloat slightly so controller prefers sharp high-precision probes!
                        gain = float(new_gold) - 0.015 * float(res_a["added"])
                        if new_gold > 0 and gain > best_gain:
                            best_gain = gain
                            best_act_idx = a_idx
                            best_pool_after = trial_pool
                            best_step_stats = res_a

                # Candidate utility targets on current observable candidate slice
                cand_targets: list[float] = []
                for ch in obs["candidates"]:
                    cid = str(ch["id"])
                    if cid in gold_ids:
                        cand_targets.append(0.95)
                    elif ch.get("is_superseded") and not parsed.get("wants_historical_comparison"):
                        cand_targets.append(0.02)
                    else:
                        cand_targets.append(0.06)

                round_records.append({
                    "round": r,
                    "q_vec": obs["q_vec"],
                    "gap_vec": obs["gap_vec"],
                    "cand_vecs": obs["cand_vecs"],
                    "cand_targets": cand_targets,
                    "action_label": best_act_idx,
                    "stop_target": 1.0 if best_act_idx == ITERATIVE_ACTIONS.index("stop_and_pack") else 0.15,
                })

                if best_pool_after is not None:
                    # Commit the winning counterfactual discovery step for the next round!
                    chosen_name = ITERATIVE_ACTIONS[best_act_idx]
                    execute_discovery_action(
                        chosen_name, retriever, q, profile, gaps, pool, working,
                        round_idx=r + 1, per_action_limit=16,
                        attempted_files=attempted_files, attempted_syms=attempted_syms,
                    )
                    last_added = int(best_step_stats["added"])
                    last_added_dist = int(best_step_stats["added_distinct_sources"])
                    pkt = _pack_diversity_aware_v2(q, parsed, profile, synth_intent, pool, gaps, budget_tokens=b, counter=counter, cfg=cfg)
                else:
                    # No action added gold; remaining rounds stay stopped
                    last_added = 0
                    last_added_dist = 0
                    break

            trajectories.append({
                "task_id": str(t["task_id"]),
                "research_root": str(t["research_root"]),
                "split": allowed_split,
                "budget_tokens": b,
                "rounds": round_records,
            })
    return trajectories


def train_iterative_controller(
    model: Any,
    dev_trajs: Sequence[Mapping[str, Any]],
    val_trajs: Sequence[Mapping[str, Any]] | None = None,
    *,
    epochs: int = 30,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Train ``IterativeRecurrentController`` or matched ``FeedforwardIterativeSelector`` on multi-round dev trajectories."""
    if torch is None:
        raise RuntimeError("PyTorch required to train PTL-05 iterative controllers")
    for tr in dev_trajs:
        if str(tr.get("split")) != "dev":
            raise ValueError(f"PTL-05 TRAIN LEAKAGE GUARD: non-dev split={tr.get('split')!r}")

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    def _traj_loss(tr: Mapping[str, Any]) -> torch.Tensor:
        slots = None
        tot = torch.tensor(0.0)
        n_r = max(1, len(tr["rounds"]))
        for rd in tr["rounds"]:
            cvecs = rd["cand_vecs"]
            if not cvecs:
                continue
            q_t = torch.tensor([rd["q_vec"]], dtype=torch.float32)
            g_t = torch.tensor([rd["gap_vec"]], dtype=torch.float32)
            c_t = torch.tensor([cvecs], dtype=torch.float32)
            m_t = torch.ones((1, len(cvecs)), dtype=torch.bool)
            y_c = torch.tensor([rd["cand_targets"]], dtype=torch.float32)
            y_a = torch.tensor([int(rd["action_label"])], dtype=torch.long)
            y_s = torch.tensor([float(rd["stop_target"])], dtype=torch.float32)

            out = model.step_round(q_t, g_t, c_t, m_t, prev_slots=slots)
            slots = out["slots"]

            cl = out["cand_logits"]
            bce = F.binary_cross_entropy_with_logits(cl, y_c)
            rank_l = torch.tensor(0.0)
            if float(y_c.max().item()) > 0.3:
                log_p = F.log_softmax(cl, dim=-1)
                tp = y_c / y_c.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                rank_l = -(tp * log_p).sum(dim=-1).mean()
            act_l = F.cross_entropy(out["action_logits"], y_a)
            stop_l = F.binary_cross_entropy(out["stop_prob"].clamp(1e-5, 1.0 - 1e-5), y_s)
            tot = tot + (bce + 0.65 * rank_l + 0.55 * act_l + 0.20 * stop_l)
        return tot / n_r

    best_val = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n = len(dev_trajs)
    batch_accum = 8

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n).tolist()
        opt.zero_grad()
        acc_loss = torch.tensor(0.0)
        cnt = 0
        for idx_i in perm:
            acc_loss = acc_loss + _traj_loss(dev_trajs[idx_i])
            cnt += 1
            if cnt >= batch_accum:
                (acc_loss / cnt).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
                acc_loss = torch.tensor(0.0)
                cnt = 0
        if cnt > 0:
            (acc_loss / cnt).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        sched.step()

        if val_trajs:
            model.eval()
            with torch.no_grad():
                vl = sum(float(_traj_loss(vt).item()) for vt in val_trajs) / max(1, len(val_trajs))
            if vl < best_val:
                best_val = vl
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_sd)
    model.eval()
    return {
        "arch_name": getattr(model, "arch_name", type(model).__name__),
        "param_count": count_parameters(model),
        "dev_trajectories": n,
        "val_trajectories": len(val_trajs) if val_trajs else 0,
        "epochs": epochs,
        "seed": seed,
        "best_val_loss": round(best_val, 5) if val_trajs else 0.0,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Closed-Loop Multi-Round Inference Episode & Dynamic Jacobian Audit
# ---------------------------------------------------------------------------

def run_iterative_neural_episode(
    model: Any,
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int = 4096,
    max_rounds: int = 4,
    gate: LearnedRetrievalGate | None = None,
    known_repos: Sequence[str] | None = None,
    stop_threshold: float = 0.78,
    precomputed_init: Sequence[Mapping[str, Any]] | None = None,
    record_trace: bool = False,
) -> dict[str, Any]:
    """Run closed-loop multi-round discovery + recurrent (or matched FF) evidence selection."""
    if torch is None:
        raise RuntimeError("PyTorch required for iterative neural episode")
    t0 = time.perf_counter()
    index = retriever.index
    cfg = ControllerConfig()
    if known_repos is None:
        known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]

    profile = classify_query_profile(query, known_repos=known_repos)
    parsed = profile["parsed_query"]
    synth_intent = parse_observable_synthesis_intent(query)

    # Round 0 initial pool
    t_disc = time.perf_counter()
    if precomputed_init is not None:
        init_hits = [dict(c) for c in precomputed_init]
    else:
        init_hits = conditional_fused_search(
            retriever, q := query, limit=32,
            include_superseded=not bool(parsed.get("wants_current_only")),
            gate=gate, known_repos=known_repos,
        )["results"]

    pool: dict[str, dict[str, Any]] = {}
    for ch in init_hits:
        it = dict(ch)
        it["discovered_round"] = 0
        it["discovery_action"] = "conditional_fused_init"
        pool[str(ch["id"])] = it

    gaps = diagnose_query_gaps(parsed, list(pool.values())[:8], index)
    pkt = _pack_diversity_aware_v2(query, parsed, profile, synth_intent, pool, gaps, budget_tokens=budget_tokens, counter=counter, cfg=cfg)

    attempted_files: set[str] = set()
    attempted_syms: set[str] = set()
    last_added = len(pool)
    last_added_dist = len({_distinct_source_key(c) for c in pool.values()})
    slots = None
    action_trace: list[dict[str, Any]] = []
    trace_states: list[dict[str, Any]] = []
    final_scores: dict[str, float] = {}
    replacements = 0
    prev_sel_ids = list(pkt["selected_ids"])

    model.eval()
    with torch.no_grad():
        for r in range(max_rounds):
            working = pkt["selected_chunks"]
            gaps = diagnose_query_gaps(parsed, working, index)
            obs = extract_dynamic_round_features(
                query, profile, synth_intent, pool, working, gaps,
                budget_tokens=budget_tokens, round_idx=r, max_rounds=max_rounds,
                last_added=last_added, last_added_distinct=last_added_dist,
            )
            if not obs["cand_vecs"]:
                break

            q_t = torch.tensor([obs["q_vec"]], dtype=torch.float32)
            g_t = torch.tensor([obs["gap_vec"]], dtype=torch.float32)
            c_t = torch.tensor([obs["cand_vecs"]], dtype=torch.float32)
            m_t = torch.ones((1, len(obs["cand_vecs"])), dtype=torch.bool)

            out = model.step_round(q_t, g_t, c_t, m_t, prev_slots=slots)
            slots = out["slots"]
            logits = out["cand_logits"][0].tolist()
            final_scores = {str(ch["id"]): float(sc) for ch, sc in zip(obs["candidates"], logits)}
            stop_p = float(out["stop_prob"][0].item())
            act_probs = torch.softmax(out["action_logits"][0], dim=-1).tolist()
            # Choose highest-probability action (respecting stop_threshold so we don't stop blindly when gaps remain)
            best_a_idx = int(out["action_logits"][0].argmax().item())
            act_name = ITERATIVE_ACTIONS[best_a_idx]
            if act_name == "stop_and_pack" and stop_p < stop_threshold and r == 0 and (gaps.get("missing_files") or synth_intent["is_multi_artifact_request"]):
                # Pick best non-stop action if stop confidence is below threshold on round 0 with open gaps
                best_a_idx = max(range(len(ITERATIVE_ACTIONS) - 1), key=lambda i: act_probs[i])
                act_name = ITERATIVE_ACTIONS[best_a_idx]

            # Re-pack working packet using current round's neural candidate scores!
            pkt_r = _pack_diversity_aware_v2(
                query, parsed, profile, synth_intent, pool, gaps,
                budget_tokens=budget_tokens, counter=counter, cfg=cfg, score_overrides=final_scores,
            )
            if pkt_r["selected_ids"] != prev_sel_ids:
                replacements += len(set(prev_sel_ids) - set(pkt_r["selected_ids"]))
                pkt = pkt_r
                prev_sel_ids = list(pkt["selected_ids"])

            if record_trace:
                trace_states.append({
                    "round": r + 1,
                    "action": act_name,
                    "stop_prob": round(stop_p, 4),
                    "pool_size": len(pool),
                    "distinct_sources_in_pool": len({_distinct_source_key(c) for c in pool.values()}),
                    "selected_ids": [cid[:12] for cid in pkt["selected_ids"][:8]],
                    "slot_norm": round(float(slots.norm().item()), 4) if slots is not None else 0.0,
                })

            if act_name == "stop_and_pack" or r == max_rounds - 1:
                action_trace.append({"round": r + 1, "action": act_name, "stop_prob": round(stop_p, 4), "added": 0})
                break

            # Execute the neural controller's chosen discovery action to fetch NEW evidence for round r+1!
            step_res = execute_discovery_action(
                act_name, retriever, query, profile, gaps, pool, pkt["selected_chunks"],
                round_idx=r + 1, per_action_limit=16,
                attempted_files=attempted_files, attempted_syms=attempted_syms,
            )
            last_added = int(step_res["added"])
            last_added_dist = int(step_res["added_distinct_sources"])
            action_trace.append({"round": r + 1, "stop_prob": round(stop_p, 4), **step_res})
            # If the chosen action yielded 0 new chunks, avoid repeating identically next round
            if last_added == 0 and r + 1 < max_rounds:
                # Try one complementary fallback probe only if a distinct gap exists
                if gaps.get("missing_files") and act_name != "fetch_missing_files_exact":
                    fb = execute_discovery_action(
                        "fetch_missing_files_exact", retriever, query, profile, gaps, pool, pkt["selected_chunks"],
                        round_idx=r + 1, per_action_limit=12, attempted_files=attempted_files, attempted_syms=attempted_syms,
                    )
                    last_added += int(fb["added"])
                    last_added_dist += int(fb["added_distinct_sources"])

    disc_ms = round((time.perf_counter() - t_disc) * 1000.0, 2)
    final_gaps = diagnose_query_gaps(parsed, pkt["selected_chunks"], index)
    dist_syms = list(parsed.get("distinctive_symbols") or [])
    w_joined = "\n".join(_chunk_blob_low(c) for c in pkt["selected_chunks"])
    provisional_abstain = bool(
        (not pkt["selected_chunks"])
        or (len(dist_syms) >= 1 and all(not _symbol_in_text(s, w_joined) for s in dist_syms) and final_gaps["term_coverage"] < 0.28)
    )
    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return {
        "policy": f"{getattr(model, 'arch_name', 'iterative_neural')}_R{max_rounds}",
        "initial_budget_tokens": budget_tokens,
        "final_budget_tokens": budget_tokens,
        "expansions": 0,
        "provisional_abstain": provisional_abstain,
        "rounds_executed": len(action_trace),
        "action_trace": action_trace,
        "trace_states": trace_states,
        "discovery": {
            "search_ops": 1 + sum(1 for a in action_trace if a["action"] != "stop_and_pack"),
            "chunks_searched": len(pool),
            "discovered_ids": list(pool.keys()),
            "distinct_sources_discovered": len({_distinct_source_key(c) for c in pool.values()}),
            "discovery_latency_ms": disc_ms,
        },
        "packing": {
            "packing_latency_ms": max(0.0, round(total_ms - disc_ms, 2)),
            "rendered_total_tokens": pkt["rendered_total_tokens"],
            "fits_budget": pkt["fits_budget"],
            "selected_count": len(pkt["selected_ids"]),
            "replacement_count": replacements,
            "evicted_count": replacements,
            "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
            "clipped_count": len(pkt.get("clipped_ids") or []),
            "exact_prefix_survival_ratio": 1.0,
        },
        "total_latency_ms": total_ms,
        "packet": pkt,
        "final_pool": pool,
    }


def score_pool_with_feedforward_matched(
    ff_model: Any,
    pool: Mapping[str, dict[str, Any]],
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int,
    max_rounds: int = 4,
    known_repos: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Matched non-recurrent control: score the EXACT SAME discovered pool with a single K=1 FF pass."""
    if torch is None:
        raise RuntimeError("PyTorch required for matched feedforward control")
    t0 = time.perf_counter()
    index = retriever.index
    cfg = ControllerConfig()
    if known_repos is None:
        known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]
    profile = classify_query_profile(query, known_repos=known_repos)
    parsed = profile["parsed_query"]
    synth_intent = parse_observable_synthesis_intent(query)

    gaps = diagnose_query_gaps(parsed, list(pool.values())[:8], index)
    obs = extract_dynamic_round_features(
        query, profile, synth_intent, pool, list(pool.values())[:8], gaps,
        budget_tokens=budget_tokens, round_idx=max_rounds - 1, max_rounds=max_rounds,
        last_added=0, last_added_distinct=0,
    )
    ff_model.eval()
    scores: dict[str, float] = {}
    if obs["cand_vecs"]:
        with torch.no_grad():
            out = ff_model.step_round(
                torch.tensor([obs["q_vec"]], dtype=torch.float32),
                torch.tensor([obs["gap_vec"]], dtype=torch.float32),
                torch.tensor([obs["cand_vecs"]], dtype=torch.float32),
                torch.ones((1, len(obs["cand_vecs"])), dtype=torch.bool),
                prev_slots=None,
            )
            scores = {str(ch["id"]): float(sc) for ch, sc in zip(obs["candidates"], out["cand_logits"][0].tolist())}

    pkt = _pack_diversity_aware_v2(
        query, parsed, profile, synth_intent, pool, gaps,
        budget_tokens=budget_tokens, counter=counter, cfg=cfg, score_overrides=scores,
    )
    final_gaps = diagnose_query_gaps(parsed, pkt["selected_chunks"], index)
    dist_syms = list(parsed.get("distinctive_symbols") or [])
    w_joined = "\n".join(_chunk_blob_low(c) for c in pkt["selected_chunks"])
    provisional_abstain = bool(
        (not pkt["selected_chunks"])
        or (len(dist_syms) >= 1 and all(not _symbol_in_text(s, w_joined) for s in dist_syms) and final_gaps["term_coverage"] < 0.28)
    )
    dt = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "policy": f"feedforward_iterative_matched_R{max_rounds}",
        "initial_budget_tokens": budget_tokens,
        "final_budget_tokens": budget_tokens,
        "expansions": 0,
        "provisional_abstain": provisional_abstain,
        "discovery": {
            "search_ops": max_rounds,
            "chunks_searched": len(pool),
            "discovered_ids": list(pool.keys()),
            "distinct_sources_discovered": len({_distinct_source_key(c) for c in pool.values()}),
            "discovery_latency_ms": 0.0,
        },
        "packing": {
            "packing_latency_ms": dt,
            "rendered_total_tokens": pkt["rendered_total_tokens"],
            "fits_budget": pkt["fits_budget"],
            "selected_count": len(pkt["selected_ids"]),
            "replacement_count": 0,
            "evicted_count": 0,
            "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
            "clipped_count": len(pkt.get("clipped_ids") or []),
            "exact_prefix_survival_ratio": 1.0,
        },
        "total_latency_ms": dt,
        "packet": pkt,
    }


def measure_dynamic_closed_loop_jacobians(
    model: Any,
    sample_trajs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Measure exact autograd recurrent Jacobian ``d s_{r+1} / d s_r`` under REAL dynamic multi-round inputs."""
    if torch is None:
        return {}
    model.eval()
    by_round: dict[int, list[tuple[float, float, float]]] = {}
    for tr in sample_trajs[:12]:
        slots = None
        for rd in tr["rounds"]:
            if not rd["cand_vecs"]:
                break
            q_t = torch.tensor([rd["q_vec"]], dtype=torch.float32)
            g_t = torch.tensor([rd["gap_vec"]], dtype=torch.float32)
            c_t = torch.tensor([rd["cand_vecs"]], dtype=torch.float32)
            m_t = torch.ones((1, len(rd["cand_vecs"])), dtype=torch.bool)
            if slots is None:
                with torch.no_grad():
                    out0 = model.step_round(q_t, g_t, c_t, m_t, prev_slots=None)
                    slots = out0["slots"].detach()
                continue
            s_in = slots.detach().clone().reshape(-1).requires_grad_(True)

            def _step(s_flat: torch.Tensor) -> torch.Tensor:
                res = model.step_round(q_t, g_t, c_t, m_t, prev_slots=s_flat.view(1, 4, model.d_slot))
                return res["slots"].reshape(-1)

            jac = torch.autograd.functional.jacobian(_step, s_in)
            with torch.no_grad():
                s_next = _step(s_in)
                disp = float((s_next - s_in).norm().item())
                eig_max = float(torch.linalg.eigvals(jac.double()).abs().max().item())
                sv_max = float(torch.linalg.svdvals(jac.double())[0].item())
            r_num = int(rd["round"]) + 1
            by_round.setdefault(r_num, []).append((eig_max, sv_max, disp))
            slots = s_next.detach().view(1, 4, model.d_slot)

    out_summary: dict[str, Any] = {}
    for r_num, vals in sorted(by_round.items()):
        n = len(vals)
        m_rho = sum(v[0] for v in vals) / n
        m_sv = sum(v[1] for v in vals) / n
        m_disp = sum(v[2] for v in vals) / n
        out_summary[f"round_{r_num}"] = {
            "n_samples": n,
            "mean_spectral_radius": round(m_rho, 4),
            "mean_top_singular_value": round(m_sv, 4),
            "mean_activation_displacement": round(m_disp, 4),
            "contractive": bool(m_rho < 1.0),
        }
    return out_summary


# ---------------------------------------------------------------------------
# Formal PTL-05 Compute Decision Verdict Gate
# ---------------------------------------------------------------------------

PTL05_VERDICT_ENUM: tuple[str, ...] = (
    "ITERATIVE_RECURRENT_WINS",
    "ITERATIVE_FEEDFORWARD_SUFFICIENT",
    "GATED_DETERMINISTIC_WINS",
    "BASELINE_V1_WINS",
)


def compute_ptl05_verdict(
    *,
    fresh_n_roots: int,
    v2_vs_v1_ci: Mapping[str, Any],
    iter_rec_vs_v1_ci: Mapping[str, Any],
    iter_rec_vs_v2_ci: Mapping[str, Any],
    iter_rec_vs_iter_ff_ci: Mapping[str, Any],
    iter_ff_vs_v2_ci: Mapping[str, Any],
    v2_false_abstain: float,
    iter_rec_false_abstain: float,
) -> dict[str, Any]:
    """Transparent PTL-05 decision gate separating discovery/gate gains from recurrence gains."""
    def _sig_pos(ci: Mapping[str, Any], min_delta: float = 0.015) -> bool:
        return (
            ci.get("point_delta") is not None
            and ci.get("ci95_low") is not None
            and float(ci["point_delta"]) >= min_delta
            and float(ci["ci95_low"]) > 0.0
        )

    reasons: list[str] = []
    v2_beats_v1 = _sig_pos(v2_vs_v1_ci) and v2_false_abstain <= 0.05
    rec_beats_v2 = _sig_pos(iter_rec_vs_v2_ci) and iter_rec_false_abstain <= 0.05
    rec_beats_ff = _sig_pos(iter_rec_vs_iter_ff_ci, min_delta=0.01)
    ff_beats_v2 = _sig_pos(iter_ff_vs_v2_ci)

    if fresh_n_roots >= 4 and rec_beats_v2 and rec_beats_ff:
        verdict = "ITERATIVE_RECURRENT_WINS"
        default_pol = "iterative_recurrent_controller"
        gpu_ok = True
        reasons.append(
            f"Closed-loop iterative recurrent selector beat BOTH v2_gated ({iter_rec_vs_v2_ci['point_delta']:+.4f}) "
            f"AND matched-discovery feedforward ({iter_rec_vs_iter_ff_ci['point_delta']:+.4f}) on {fresh_n_roots} fresh roots."
        )
    elif fresh_n_roots >= 4 and ff_beats_v2:
        verdict = "ITERATIVE_FEEDFORWARD_SUFFICIENT"
        default_pol = "feedforward_iterative_control"
        gpu_ok = True
        reasons.append(
            f"Iterative discovery + K=1 feedforward beat v2_gated ({iter_ff_vs_v2_ci['point_delta']:+.4f}); "
            f"recurrence added no significant gain over matched-discovery feedforward ({iter_rec_vs_iter_ff_ci['point_delta']:+.4f})."
        )
    elif fresh_n_roots >= 4 and v2_beats_v1:
        verdict = "GATED_DETERMINISTIC_WINS"
        default_pol = "fixed_budget_replacement_v2_gated"
        gpu_ok = True
        reasons.append(
            f"Deterministic fixed_budget_replacement_v2_gated beat PTL-03R v1 cleanly "
            f"({v2_vs_v1_ci['point_delta']:+.4f}, 95% CI [{v2_vs_v1_ci['ci95_low']:+.4f}, {v2_vs_v1_ci['ci95_high']:+.4f}]) "
            f"while matching or outperforming neural iterative selectors ({iter_rec_vs_v2_ci['point_delta']:+.4f})."
        )
    else:
        verdict = "BASELINE_V1_WINS"
        default_pol = "fixed_budget_replacement"
        gpu_ok = False
        reasons.append(
            f"No PTL-05 candidate cleared the fresh-confirmation bootstrap gate over baseline v1 "
            f"(v2-v1={v2_vs_v1_ci.get('point_delta')}, iter_rec-v1={iter_rec_vs_v1_ci.get('point_delta')})."
        )

    return {
        "verdict": verdict,
        "recommended_default_policy": default_pol,
        "cpu_confirmation_gate_passed_for_gpu": gpu_ok,
        "fresh_confirmation_n_roots": fresh_n_roots,
        "reasons": reasons,
    }
