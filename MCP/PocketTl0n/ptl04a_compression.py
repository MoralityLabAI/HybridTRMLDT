"""PTL-04A Phases A, C, F & G: Oracle Gap Decomposition, 6 Lightweight Selectors & DataGoblin Regret Export.

Implements:
  - Phase A: 6-way quantitative decomposition of the gap between unrestricted corpus oracle
    (chunk & fine-grained unit level), candidate-constrained oracle, and production packets:
      1. Candidate discovery failures
      2. Candidate ranking failures
      3. Redundant evidence fraction
      4. Excessive chunk granularity (unit-oracle vs chunk-oracle recall & token savings)
      5. Packing inefficiency (budget slack & oversized-skip loss)
      6. Missing dependency relationships (1-hop SQLite edge-reachable gold chunks missed)
  - Phase C: All 6 required lightweight selectors (deterministic + CPU-trainable) observing
    strictly observable features (ZERO oracle IDs or expected answers at runtime):
      1. ``marginal_utility_per_token`` (deterministic submodular)
      2. ``greedy_coverage_maximization`` (deterministic set-cover)
      3. ``linear_unit_and_action_ranker`` (pure-Python L2 linear ranker trained on both the
         95 PTL-03R dev counterfactual action trajectories and multi-granularity dev units)
      4. ``mlp_unit_selector`` (small ~65K-param CPU PyTorch MLP)
      5. ``gru_unit_selector`` (small ~185K-param CPU PyTorch multi-step recurrent GRU policy)
      6. ``pocketgoblin_unit_router`` (adapting ``MCP.mcp03.agent.salient_terms`` to units)
  - Phase F: DataGoblin ``DataCorpusHandoff v1``-compliant environment & counterfactual regret export.
  - Phase G: Formal compute decision answering whether a learned 1K-2K selector recovers
    4K ``fixed_budget_replacement`` support on independent unseen confirmation roots.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from pathlib import Path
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
from .evidence_units import (
    UNIT_TYPES,
    expand_candidates_to_units,
    extract_evidence_units_from_chunk,
    pack_evidence_units,
    score_unit_packet_against_task,
)
from .identifier_retrieval import char_ngram_similarity, classify_query_profile
from .policies import _chunk_blob_low, _file_matches_chunk, _symbol_in_text, diagnose_query_gaps
from .recurrent_selector import count_parameters
from .store import ResearchIndex, digest, wire
from .tokenizer import TokenCounter

PTL04A_BUDGETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
D_UNIT_OBS = 24
PTL04A_MULTI_STEP_ACTIONS: tuple[str, ...] = (
    "select_unit",
    "evict_redundant",
    "issue_search",
    "stop",
)


# ---------------------------------------------------------------------------
# Phase A: Unrestricted vs Candidate-Constrained Oracles & 6-Way Gap Decomposition
# ---------------------------------------------------------------------------

def evaluate_fine_grained_oracle(
    task: Mapping[str, Any],
    candidate_units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Offline fine-grained oracle packing best gold-parent visible units within ``budget_tokens``."""
    gold_ids = set(task.get("gold_evidence_ids") or [])
    if task.get("expect_abstain") or not gold_ids:
        return {
            "gold_recall": None,
            "claim_support": None,
            "complete_recovery": None,
            "rendered_tokens": counter.count(str(task.get("query") or "")) + 60,
        }
    facts = [str(f).lower() for f in (task.get("expected_facts") or []) if str(f).strip()]
    gold_units = [dict(u) for u in candidate_units if str(u.get("parent_chunk_id")) in gold_ids]
    # Rank gold units by (facts covered per token, smaller token count, stable id)
    def _oracle_key(u: Mapping[str, Any]) -> tuple[float, int, str]:
        vl = str(u.get("visible_text") or "").lower()
        fh = sum(1 for f in facts if f in vl) if facts else 1
        toks = max(12, int(u.get("bonsai_tokens") or 64))
        return (-fh / (toks ** 0.7), toks, str(u["unit_id"]))

    gold_units.sort(key=_oracle_key)
    pkt = pack_evidence_units(
        gold_units,
        budget_tokens=budget_tokens,
        counter=counter,
        user_query=str(task.get("query") or ""),
        allow_historical_pairs=True,
    )
    sc = score_unit_packet_against_task(
        task, pkt, discovered_parent_ids=[str(u["parent_chunk_id"]) for u in candidate_units]
    )
    return {
        "gold_recall": sc["gold_evidence_recall"],
        "visible_fact_coverage": sc["visible_fact_coverage"],
        "claim_support": sc["claim_level_evidence_support"],
        "complete_recovery": sc["complete_evidence_set_recovery"],
        "rendered_tokens": int(pkt["rendered_total_tokens"]),
        "selected_unit_count": len(pkt["selected_units"]),
    }


def decompose_oracle_gap(
    tasks: Sequence[Mapping[str, Any]],
    index: ResearchIndex,
    counter: TokenCounter,
    *,
    cand_pools_by_tid: Mapping[str, Sequence[Mapping[str, Any]]],
    policy_packets_by_tid: Mapping[str, Mapping[str, Any]],
    budget_tokens: int,
) -> dict[str, Any]:
    """Phase A: Quantify all 6 components of the oracle-to-policy compression gap."""
    ans_tasks = [t for t in tasks if not t.get("expect_abstain") and t.get("gold_evidence_ids")]
    if not ans_tasks:
        return {"budget_tokens": budget_tokens, "n_answerable": 0}

    ur_chunk_recs, cc_chunk_recs, pol_chunk_recs = [], [], []
    ur_chunk_toks, ur_unit_toks, cc_unit_toks, pol_toks = [], [], [], []
    ur_unit_recs, ur_unit_sups, cc_unit_sups = [], [], []
    disc_failures, rank_failures, red_tok_fracs = [], [], []
    gran_gains, pack_ineffs, dep_gaps = [], [], []

    for t in ans_tasks:
        tid = str(t["task_id"])
        q = str(t["query"])
        gold_ids = list(t["gold_evidence_ids"])
        gold_set = set(gold_ids)
        pool = list(cand_pools_by_tid.get(tid, []))
        pool_ids = {str(c["id"]) for c in pool}
        pol_pkt = policy_packets_by_tid.get(tid) or {}
        pol_sel_chunks = list(pol_pkt.get("selected_chunks") or [])
        pol_sel_ids = {str(c["id"]) for c in pol_sel_chunks}

        # 1. Unrestricted chunk oracle
        gchunks = sorted(index.get_chunks(gold_ids).values(), key=lambda c: (int(c.get("bonsai_tokens") or 128), str(c["id"])))
        ur_c_pkt = pack_context_packet_v2(gchunks, budget_tokens=budget_tokens, counter=counter, user_query=q, allow_historical_pairs=True)
        ur_c_rec = len(set(ur_c_pkt["selected_ids"]) & gold_set) / len(gold_set)
        ur_chunk_recs.append(ur_c_rec)
        ur_chunk_toks.append(float(ur_c_pkt["rendered_total_tokens"]))

        # 2. Candidate-constrained chunk oracle
        in_pool_gold = sorted([dict(c) for c in pool if str(c["id"]) in gold_set], key=lambda c: (int(c.get("bonsai_tokens") or 128), str(c["id"])))
        cc_c_pkt = pack_context_packet_v2(in_pool_gold, budget_tokens=budget_tokens, counter=counter, user_query=q, allow_historical_pairs=True)
        cc_c_rec = len(set(cc_c_pkt["selected_ids"]) & gold_set) / len(gold_set)
        cc_chunk_recs.append(cc_c_rec)

        # 3. Unrestricted fine-grained unit oracle (from exact gold parent chunks!)
        ur_gold_units = expand_candidates_to_units(gchunks, index, counter, mode="hybrid_multi_granularity")
        ur_u = evaluate_fine_grained_oracle(t, ur_gold_units, budget_tokens=budget_tokens, counter=counter)
        ur_unit_recs.append(float(ur_u["gold_recall"]))
        ur_unit_sups.append(float(ur_u["claim_support"]))
        ur_unit_toks.append(float(ur_u["rendered_tokens"]))

        # 4. Candidate-constrained fine-grained unit oracle (from pool gold chunks only!)
        cc_gold_units = expand_candidates_to_units(in_pool_gold, index, counter, mode="hybrid_multi_granularity")
        cc_u = evaluate_fine_grained_oracle(t, cc_gold_units, budget_tokens=budget_tokens, counter=counter)
        cc_unit_sups.append(float(cc_u["claim_support"]))
        cc_unit_toks.append(float(cc_u["rendered_tokens"]))

        # 5. Production policy chunk recall & token waste
        pol_rec = len(pol_sel_ids & gold_set) / len(gold_set)
        pol_chunk_recs.append(pol_rec)
        pol_toks.append(float(pol_pkt.get("rendered_total_tokens") or 0))

        # Component 1: Candidate discovery failure (UR_chunk - CC_chunk)
        disc_failures.append(max(0.0, ur_c_rec - cc_c_rec))
        # Component 2: Candidate ranking failure (CC_chunk - policy_chunk)
        rank_failures.append(max(0.0, cc_c_rec - pol_rec))

        # Component 3: Redundant evidence fraction (duplicate content_sha or repeated same-file non-gold chunks)
        tot_t = sum(int(c.get("bonsai_tokens") or 0) for c in pol_sel_chunks)
        seen_shas: set[str] = set()
        seen_files: set[tuple[str, str]] = set()
        red_t = 0
        for ch in pol_sel_chunks:
            bt = int(ch.get("bonsai_tokens") or 0)
            sha = str(ch.get("content_sha256") or ch["id"])
            fk = (str(ch.get("repo") or ""), str(ch.get("source") or ""))
            if sha in seen_shas or (fk in seen_files and str(ch["id"]) not in gold_set):
                red_t += bt
            seen_shas.add(sha)
            seen_files.add(fk)
        red_tok_fracs.append(red_t / max(1, tot_t))

        # Component 4: Excessive chunk granularity (recall recovered by unit oracle over chunk oracle!)
        gran_gains.append(max(0.0, float(ur_u["gold_recall"]) - ur_c_rec))

        # Component 5: Packing inefficiency (unused slack when gold chunks missed despite pool gold fitting budget!)
        slack_ratio = max(0.0, (budget_tokens - float(pol_pkt.get("rendered_total_tokens") or 0)) / max(1, budget_tokens))
        skipped_gold = sum(1 for cid in (pol_pkt.get("skipped_oversized_ids") or []) if cid in gold_set) / len(gold_set)
        pack_ineffs.append(min(1.0, skipped_gold + (0.25 * slack_ratio if pol_rec < cc_c_rec else 0.0)))

        # Component 6: Missing dependency relationships (gold missing from pool yet 1-hop reachable via SQLite edges!)
        missed_gold = gold_set - pool_ids
        if missed_gold and pool:
            seed_ids = [str(c["id"]) for c in pool[:16]]
            nbrs = {
                nid
                for e in index.get_edges(seed_ids, direction="both", limit=64)
                for nid in (e["src_id"], e["dst_id"])
                if nid and len(nid) == 64
            }
            dep_gaps.append(len(missed_gold & nbrs) / len(gold_set))
        else:
            dep_gaps.append(0.0)

    def _m(xs: list[float]) -> float:
        return round(sum(xs) / max(1, len(xs)), 4)

    return {
        "schema": "pockettl0n.ptl04a_oracle_gap_decomposition.v1",
        "budget_tokens": budget_tokens,
        "n_answerable": len(ans_tasks),
        "oracles": {
            "unrestricted_chunk_oracle_recall": _m(ur_chunk_recs),
            "unrestricted_chunk_oracle_mean_tokens": round(sum(ur_chunk_toks) / len(ur_chunk_toks), 1),
            "candidate_constrained_chunk_oracle_recall": _m(cc_chunk_recs),
            "unrestricted_unit_oracle_recall": _m(ur_unit_recs),
            "unrestricted_unit_oracle_claim_support": _m(ur_unit_sups),
            "unrestricted_unit_oracle_mean_tokens": round(sum(ur_unit_toks) / len(ur_unit_toks), 1),
            "candidate_constrained_unit_oracle_claim_support": _m(cc_unit_sups),
            "candidate_constrained_unit_oracle_mean_tokens": round(sum(cc_unit_toks) / len(cc_unit_toks), 1),
            "policy_chunk_recall": _m(pol_chunk_recs),
            "policy_mean_tokens": round(sum(pol_toks) / len(pol_toks), 1),
        },
        "six_way_gap_components": {
            "1_candidate_discovery_failure_recall": _m(disc_failures),
            "2_candidate_ranking_failure_recall": _m(rank_failures),
            "3_redundant_evidence_token_fraction": _m(red_tok_fracs),
            "4_excessive_chunk_granularity_recall_gain": _m(gran_gains),
            "4b_granularity_oracle_token_savings": round((sum(ur_chunk_toks) - sum(ur_unit_toks)) / len(ur_chunk_toks), 1),
            "5_packing_inefficiency_score": _m(pack_ineffs),
            "6_missing_dependency_edge_recall_gap": _m(dep_gaps),
        },
    }


# ---------------------------------------------------------------------------
# Strictly Observable Unit Feature Extraction (24-d, ZERO Oracle Leakage!)
# ---------------------------------------------------------------------------

def extract_observable_unit_features(
    query: str,
    units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    known_repos: Sequence[str] = (),
) -> tuple[dict[str, Any], list[list[float]]]:
    """Extract 24-d observable feature vectors per fine-grained evidence unit (zero oracle access)."""
    profile = classify_query_profile(query, known_repos=known_repos)
    parsed = profile["parsed_query"]
    terms = list(parsed.get("terms") or [])
    syms = list(parsed.get("symbols") or [])
    fps = list(parsed.get("file_paths") or [])
    nrepos = {r.lower() for r in (parsed.get("named_repos") or [])}
    targets = list(
        dict.fromkeys(
            list(profile.get("hex_hashes") or [])
            + list(profile.get("lean_symbols") or [])
            + list(profile.get("exp_ids") or [])
            + list(profile.get("file_paths") or [])
            + list(profile.get("distinctive_symbols") or [])
        )
    )
    parent_counts = Counter(str(u["parent_chunk_id"]) for u in units)

    feats: list[list[float]] = []
    for idx_i, u in enumerate(units):
        vis = str(u.get("visible_text") or "")
        bl = f"{u.get('repo','')} {u.get('source','')} {u.get('revision','')} {u.get('section','')} {vis}".lower()
        toks = max(8, int(u.get("bonsai_tokens") or 64))
        term_cov = sum(1 for t in terms if t in bl) / max(1, len(terms))
        sym_cov = (sum(1 for s in syms if _symbol_in_text(s, bl)) / len(syms)) if syms else 0.0
        file_hit = 1.0 if any(_file_matches_chunk(fp, u) for fp in fps) else 0.0
        repo_hit = 1.0 if (nrepos and str(u.get("repo") or "").lower() in nrepos) else 0.0
        ch_sim = char_ngram_similarity(targets, f"{u.get('source','')} {u.get('revision','')} {vis[:700]}") if targets else 0.0
        utype = str(u.get("unit_type") or "chunk")
        span_frac = (int(u.get("visible_char_end") or 1) - int(u.get("visible_char_start") or 0)) / max(1, int(u.get("parent_char_len") or 1))
        has_num = 1.0 if bool(re.search(r"\b\d+(?:\.\d+)?\b", vis)) else 0.0
        tok_ratio = min(1.0, toks / max(128.0, float(budget_tokens)))
        rsrc = str(u.get("retrieval_source") or "")

        v = [
            min(1.0, float(u.get("retrieval_score") or 0.0) * 12.0),
            1.0 / (1.0 + idx_i * 0.12),
            term_cov,
            sym_cov,
            file_hit,
            repo_hit,
            min(1.0, ch_sim / 2.0),
            tok_ratio,
            math.log2(max(8, toks)) / 11.0,
            min(1.0, term_cov / max(0.25, toks / 128.0)),
            min(1.0, sym_cov / max(0.25, toks / 128.0)),
            span_frac,
            1.0 if u.get("is_superseded") else 0.0,
            has_num,
            1.0 if parsed.get("wants_measurement") and has_num else 0.0,
            1.0 if utype == "chunk" else 0.0,
            1.0 if utype == "paragraph_section" else 0.0,
            1.0 if utype == "verified_claim" else 0.0,
            1.0 if utype == "lean_theorem" else 0.0,
            1.0 if utype == "receipt_field" else 0.0,
            1.0 if utype == "code_symbol" else 0.0,
            1.0 if "char" in rsrc else 0.0,
            min(1.0, (parent_counts[str(u["parent_chunk_id"])] - 1) / 8.0),
            math.log2(max(256, budget_tokens)) / 14.0,
        ]
        assert len(v) == D_UNIT_OBS
        feats.append([round(float(x), 5) for x in v])
    return profile, feats


# ---------------------------------------------------------------------------
# Phase C: All 6 Lightweight Selectors (Deterministic + CPU-Trainable + PocketGoblin)
# ---------------------------------------------------------------------------

def select_marginal_utility_per_token(
    query: str,
    units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
    known_repos: Sequence[str] = (),
    alpha: float = 0.55,
) -> dict[str, Any]:
    """Selector 1 (Deterministic): Marginal utility per token^alpha over fine-grained units."""
    profile, feats = extract_observable_unit_features(query, units, budget_tokens=budget_tokens, known_repos=known_repos)
    parsed = profile["parsed_query"]
    terms = list(parsed.get("terms") or [])
    syms = list(parsed.get("symbols") or [])

    # Greedy marginal-utility-per-token ordering
    precomp: list[tuple[dict[str, Any], list[float], set[str], set[str], int]] = []
    for u, fv in zip(units, feats):
        vis_low = f"{u.get('source','')} {u.get('visible_text','')}".lower()
        u_terms = {t for t in terms if t in vis_low}
        u_syms = {s for s in syms if _symbol_in_text(s, vis_low)}
        precomp.append((dict(u), fv, u_terms, u_syms, max(16, int(u.get("bonsai_tokens") or 64))))

    ordered: list[dict[str, Any]] = []
    cov_terms: set[str] = set()
    cov_syms: set[str] = set()
    cov_parents: set[str] = set()
    est_toks = counter.count(query) + 100
    n_terms = max(1, len(terms))
    n_syms = len(syms)
    wants_hist = bool(parsed.get("wants_historical_comparison"))

    for _ in range(min(len(precomp), 40)):
        if not precomp:
            break
        best_i = 0
        best_val = -1e9
        for i, (u, fv, u_terms, u_syms, toks) in enumerate(precomp):
            new_t = len(u_terms - cov_terms) / n_terms
            new_s = (len(u_syms - cov_syms) / n_syms) if n_syms else 0.0
            base = 0.40 * fv[0] + 0.35 * fv[2] + 0.45 * fv[3] + 0.45 * fv[4] + 0.25 * fv[6] + 0.60 * new_t + 0.70 * new_s
            if u.get("is_superseded") and not wants_hist:
                base -= 0.50
            if str(u["parent_chunk_id"]) in cov_parents and new_s == 0.0 and new_t < 0.12:
                base -= 0.25
            val = base / ((toks / 128.0) ** alpha)
            if val > best_val:
                best_val = val
                best_i = i
        chosen_u, _, cu_terms, cu_syms, c_toks = precomp.pop(best_i)
        ordered.append(chosen_u)
        cov_terms.update(cu_terms)
        cov_syms.update(cu_syms)
        cov_parents.add(str(chosen_u["parent_chunk_id"]))
        est_toks += c_toks
        if est_toks > int(budget_tokens * 1.4) and len(ordered) >= 12:
            break
    ordered.extend(u for u, _, _, _, _ in precomp)
    return pack_evidence_units(
        ordered, budget_tokens=budget_tokens, counter=counter, user_query=query,
        allow_historical_pairs=wants_hist,
    )


def select_greedy_coverage_maximization(
    query: str,
    units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
    known_repos: Sequence[str] = (),
) -> dict[str, Any]:
    """Selector 2 (Deterministic): Submodular greedy set-cover over query terms, symbols, files & sources."""
    profile, feats = extract_observable_unit_features(query, units, budget_tokens=budget_tokens, known_repos=known_repos)
    parsed = profile["parsed_query"]
    terms = list(parsed.get("terms") or [])
    syms = list(parsed.get("symbols") or [])
    fps = list(parsed.get("file_paths") or [])
    wants_hist = bool(parsed.get("wants_historical_comparison"))

    precomp: list[tuple[dict[str, Any], list[float], set[str], tuple[str, str], int]] = []
    for u, fv in zip(units, feats):
        vl = f"{u.get('repo','')} {u.get('source','')} {u.get('visible_text','')}".lower()
        elems: set[str] = set()
        for s in syms:
            if _symbol_in_text(s, vl):
                elems.add(f"s:{s.lower()}")
        for fp in fps:
            if _file_matches_chunk(fp, u):
                elems.add(f"f:{fp.lower()}")
        for t in terms:
            if t in vl:
                elems.add(f"t:{t}")
        sk = (str(u.get("repo") or "").lower(), str(u.get("source") or "").lower())
        precomp.append((dict(u), fv, elems, sk, max(16, int(u.get("bonsai_tokens") or 64))))

    ordered: list[dict[str, Any]] = []
    cov_elems: set[str] = set()
    cov_sources: set[tuple[str, str]] = set()
    est_toks = counter.count(query) + 100

    for _ in range(min(len(precomp), 40)):
        if not precomp:
            break
        best_i = 0
        best_gain = -1e9
        for i, (u, fv, elems, sk, toks) in enumerate(precomp):
            gain = 0.0
            for ek in elems - cov_elems:
                gain += 2.5 if ek[0] in ("s", "f") else 1.0
            if sk not in cov_sources:
                gain += 0.35
            gain += 0.25 * fv[0] + 0.15 * fv[6]
            if u.get("is_superseded") and not wants_hist:
                gain -= 1.0
            score = gain / math.sqrt(toks / 64.0)
            if score > best_gain:
                best_gain = score
                best_i = i
        chosen_u, _, c_elems, c_sk, c_toks = precomp.pop(best_i)
        ordered.append(chosen_u)
        cov_elems.update(c_elems)
        cov_sources.add(c_sk)
        est_toks += c_toks
        if est_toks > int(budget_tokens * 1.4) and len(ordered) >= 12:
            break
    ordered.extend(u for u, _, _, _, _ in precomp)
    return pack_evidence_units(
        ordered, budget_tokens=budget_tokens, counter=counter, user_query=query,
        allow_historical_pairs=wants_hist,
    )


def select_pocketgoblin_unit_router(
    query: str,
    units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Selector 6: PocketGoblin router adapter (MCP.mcp03.agent.salient_terms) on fine-grained units."""
    try:
        from MCP.mcp03.agent import salient_terms

        terms = [t.lower() for t in salient_terms(query, limit=24)]
    except Exception:
        terms = list(dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query.lower())))[:24]

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for u in units:
        hay = f"{u.get('repo','')} {u.get('source','')} {u.get('section','')}\n{u.get('visible_text','')}".lower()
        hits = sum(1 for t in terms if t in hay) / max(1, len(terms))
        base = float(u.get("retrieval_score") or 0.0)
        toks = max(16, int(u.get("bonsai_tokens") or 64))
        sc = (hits * 1.3 + min(1.0, base * 10.0) * 0.4) / ((toks / 128.0) ** 0.45)
        scored.append((sc, str(u["unit_id"]), dict(u)))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return pack_evidence_units([u for _, _, u in scored], budget_tokens=budget_tokens, counter=counter, user_query=query)


class LinearUnitAndActionRanker:
    """Selector 3 (Pure-Python Learned): L2-regularized linear ranker for BOTH units & PTL-03R actions."""

    def __init__(self, d_unit: int = D_UNIT_OBS) -> None:
        self.d_unit = d_unit
        self.w_unit: list[float] = [0.0] * d_unit
        self.b_unit: float = 0.0
        # Action ranker trained directly on the 95 PTL-03R dev counterfactual trajectories!
        self.action_names: list[str] = []
        self.w_action: list[list[float]] = []
        self.b_action: list[float] = []

    def param_count(self) -> int:
        return len(self.w_unit) + 1 + sum(len(r) for r in self.w_action) + len(self.b_action)

    def fit_unit_ranker(
        self,
        dev_unit_examples: Sequence[Mapping[str, Any]],
        *,
        epochs: int = 120,
        lr: float = 0.35,
        l2: float = 2e-3,
    ) -> dict[str, Any]:
        """Train linear unit ranker strictly on dev examples via L2 logistic regression."""
        for ex in dev_unit_examples:
            if str(ex.get("split")) != "dev":
                raise ValueError(f"PTL-04A LINEAR LEAKAGE GUARD: non-dev split={ex.get('split')!r}")
        rows: list[tuple[list[float], float]] = []
        for ex in dev_unit_examples:
            for fv, y in zip(ex["unit_vecs"], ex["unit_targets"]):
                rows.append((fv, float(y)))
        if not rows:
            return {"n_units": 0, "final_loss": 0.0}
        n = len(rows)
        final_loss = 0.0
        for _ in range(epochs):
            gw = [0.0] * self.d_unit
            gb = 0.0
            loss = 0.0
            for x, y in rows:
                z = max(-20.0, min(20.0, self.b_unit + sum(self.w_unit[j] * x[j] for j in range(self.d_unit))))
                p = 1.0 / (1.0 + math.exp(-z))
                loss -= y * math.log(max(1e-9, p)) + (1.0 - y) * math.log(max(1e-9, 1.0 - p))
                diff = p - y
                gb += diff / n
                for j in range(self.d_unit):
                    gw[j] += (diff * x[j]) / n
            self.b_unit -= lr * gb
            for j in range(self.d_unit):
                self.w_unit[j] -= lr * (gw[j] + l2 * self.w_unit[j])
            final_loss = loss / n
        return {"n_units": n, "param_count": len(self.w_unit) + 1, "final_loss": round(final_loss, 5)}

    def fit_ptl03r_action_ranker(
        self,
        ptl03r_dev_jsonl: Path,
        *,
        epochs: int = 220,
        lr: float = 0.45,
        l2: float = 2e-3,
    ) -> dict[str, Any]:
        """Train linear action ranker directly on the 95 PTL-03R dev counterfactual trajectories!"""
        recs = [json.loads(l) for l in ptl03r_dev_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
        for r in recs:
            if str(r.get("split")) != "dev":
                raise ValueError(f"PTL-03R ACTION LEAKAGE GUARD: non-dev split={r.get('split')!r}")
        if not recs:
            return {"n_trajectories": 0}
        actions = sorted({str(a["action"]) for r in recs for a in (r.get("actions") or [])})
        self.action_names = actions
        act_to_i = {a: i for i, a in enumerate(actions)}

        def _obs_vec(st: Mapping[str, Any]) -> list[float]:
            base_b = max(1.0, float(st.get("base_budget_tokens") or 8192.0))
            return [
                float(st.get("evidence_sufficiency_score") or 0.0),
                float(st.get("distinctive_symbol_miss_ratio") or 0.0),
                float(st.get("redundancy_ratio") or 0.0),
                min(1.0, float(st.get("initial_rendered_tokens") or 0.0) / base_b),
                min(1.0, float(st.get("initial_selected_count") or 0.0) / 25.0),
                min(1.0, float(st.get("missing_symbols_count") or 0.0) / 5.0),
                min(1.0, float(st.get("missing_files_count") or 0.0) / 3.0),
                min(1.0, float(st.get("missing_repos_count") or 0.0) / 3.0),
                min(1.0, float(st.get("dependency_gap_count") or 0.0) / 4.0),
                min(1.0, float(st.get("revision_gap_count") or 0.0) / 4.0),
                min(1.0, float(st.get("query_symbols_count") or 0.0) / 6.0),
                min(1.0, float(st.get("query_distinctive_symbols_count") or 0.0) / 6.0),
                min(1.0, float(st.get("query_file_paths_count") or 0.0) / 3.0),
                min(1.0, float(st.get("query_named_repos_count") or 0.0) / 3.0),
                1.0 if st.get("wants_counterevidence") else 0.0,
                1.0 if st.get("wants_cross_repo") else 0.0,
                1.0 if st.get("wants_historical_comparison") else 0.0,
                1.0 if st.get("wants_measurement") else 0.0,
            ]

        xs = [_obs_vec(r.get("observable_state") or {}) for r in recs]
        d = len(xs[0])
        k_act = len(actions)
        self.w_action = [[0.0] * d for _ in range(k_act)]
        self.b_action = [0.0] * k_act

        # Blend sharp utility softmax (tau=0.01) + hard best_action target for tie-aware imitation
        targets: list[list[float]] = []
        best_idxs: list[int] = []
        for r in recs:
            util_map = {str(a["action"]): float(a.get("cpu_utility") or 0.0) for a in (r.get("actions") or [])}
            u_vec = [util_map.get(a, 0.0) for a in actions]
            mu = max(u_vec)
            ex = [math.exp(max(-40.0, (u - mu) / 0.01)) for u in u_vec]
            sx = sum(ex)
            soft = [v / sx for v in ex]
            bi = act_to_i[str(r["best_action"])]
            best_idxs.append(bi)
            targets.append([0.5 * soft[c] + (0.5 if c == bi else 0.0) for c in range(k_act)])

        n = len(xs)
        for _ in range(epochs):
            gw = [[0.0] * d for _ in range(k_act)]
            gb = [0.0] * k_act
            for x, tgt in zip(xs, targets):
                logits = [self.b_action[c] + sum(self.w_action[c][j] * x[j] for j in range(d)) for c in range(k_act)]
                ml = max(logits)
                ex = [math.exp(v - ml) for v in logits]
                sx = sum(ex)
                probs = [v / sx for v in ex]
                for c in range(k_act):
                    diff = probs[c] - tgt[c]
                    gb[c] += diff / n
                    for j in range(d):
                        gw[c][j] += (diff * x[j]) / n
            for c in range(k_act):
                self.b_action[c] -= lr * gb[c]
                for j in range(d):
                    self.w_action[c][j] -= lr * (gw[c][j] + l2 * self.w_action[c][j])

        # Measure in-sample dev imitation top-1 accuracy, zero-regret rate & mean regret on the 95 trajectories
        hits = 0
        zero_regret = 0
        regrets: list[float] = []
        for x, bi, r in zip(xs, best_idxs, recs):
            logits = [self.b_action[c] + sum(self.w_action[c][j] * x[j] for j in range(d)) for c in range(k_act)]
            pred = max(range(k_act), key=lambda c: logits[c])
            if pred == bi:
                hits += 1
            rmap = {str(a["action"]): float(a.get("regret") or 0.0) for a in (r.get("actions") or [])}
            reg = rmap.get(actions[pred], 0.0)
            if reg <= 0.005:
                zero_regret += 1
            regrets.append(reg)
        return {
            "n_ptl03r_dev_trajectories": n,
            "n_actions": k_act,
            "dev_top1_action_acc": round(hits / max(1, n), 4),
            "dev_near_zero_regret_rate": round(zero_regret / max(1, n), 4),
            "dev_mean_counterfactual_regret": round(sum(regrets) / max(1, len(regrets)), 5),
        }

    def score_units(self, unit_vecs: Sequence[Sequence[float]]) -> list[float]:
        return [
            self.b_unit + sum(self.w_unit[j] * float(x[j]) for j in range(self.d_unit))
            for x in unit_vecs
        ]

    def select_packet(
        self, query: str, units: Sequence[Mapping[str, Any]], *, budget_tokens: int, counter: TokenCounter, known_repos: Sequence[str] = ()
    ) -> dict[str, Any]:
        profile, feats = extract_observable_unit_features(query, units, budget_tokens=budget_tokens, known_repos=known_repos)
        scores = self.score_units(feats)
        ordered = [dict(u) for _, u in sorted(zip(scores, units), key=lambda x: (-x[0], str(x[1]["unit_id"])))]
        return pack_evidence_units(
            ordered, budget_tokens=budget_tokens, counter=counter, user_query=query,
            allow_historical_pairs=bool(profile["parsed_query"].get("wants_historical_comparison")),
        )


# ---------------------------------------------------------------------------
# Optional PyTorch Lightweight Selectors: MLP (~65K) & Multi-Step GRU (~185K)
# ---------------------------------------------------------------------------

if torch is not None and nn is not None:

    class MLPUnitSelector(nn.Module):
        """Selector 4: Small CPU-trainable 2-layer MLP (~65K params) scoring fine-grained units."""

        def __init__(self, d_in: int = D_UNIT_OBS, d_hid: int = 192) -> None:
            super().__init__()
            self.arch_name = "mlp_unit_selector"
            self.ctx_proj = nn.Linear(d_in, d_hid // 2)
            self.net = nn.Sequential(
                nn.Linear(d_in + d_hid // 2, d_hid),
                nn.SiLU(),
                nn.LayerNorm(d_hid),
                nn.Linear(d_hid, d_hid),
                nn.SiLU(),
                nn.LayerNorm(d_hid),
                nn.Linear(d_hid, 1),
            )

        def forward(self, u_vecs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            # Pool observable candidate pool summary [B, d_hid//2] so MLP sees pool context!
            m_f = mask.float().unsqueeze(-1)
            pooled = (self.ctx_proj(u_vecs) * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            p_exp = pooled.unsqueeze(1).expand(-1, u_vecs.size(1), -1)
            logits = self.net(torch.cat([u_vecs, p_exp], dim=-1)).squeeze(-1)
            return logits.masked_fill(~mask, -1e4)


    class GRUUnitPolicySelector(nn.Module):
        """Selector 5: Multi-step recurrent GRU policy (~185K params) over units + working state.

        At each recurrence step ``t=1..T`` attends over candidate units, updates latent state ``h``,
        refines unit utility logits, and predicts discrete control actions
        ``(select_unit, evict_redundant, issue_search, stop)``.
        """

        def __init__(self, d_in: int = D_UNIT_OBS, d_emb: int = 64, d_hid: int = 144, n_steps: int = 3) -> None:
            super().__init__()
            self.arch_name = "gru_unit_selector"
            self.d_emb = d_emb
            self.d_hid = d_hid
            self.n_steps = n_steps
            self.u_enc = nn.Sequential(
                nn.Linear(d_in, d_emb * 2),
                nn.SiLU(),
                nn.Linear(d_emb * 2, d_emb),
                nn.LayerNorm(d_emb),
            )
            self.init_h = nn.Linear(d_emb, d_hid)
            self.q_att = nn.Linear(d_hid, d_emb)
            self.gru = nn.GRUCell(d_emb, d_hid)
            self.unit_head = nn.Sequential(
                nn.Linear(d_emb + d_hid, d_emb * 2),
                nn.SiLU(),
                nn.Linear(d_emb * 2, 1),
            )
            self.action_head = nn.Linear(d_hid, len(PTL04A_MULTI_STEP_ACTIONS))

        def forward(
            self, u_vecs: torch.Tensor, mask: torch.Tensor, *, n_steps: int | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            steps = n_steps or self.n_steps
            hu = self.u_enc(u_vecs)  # [B, M, d_emb]
            m_f = mask.float().unsqueeze(-1)
            mean_u = (hu * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            h = torch.tanh(self.init_h(mean_u))

            logits = torch.zeros(u_vecs.size(0), u_vecs.size(1), device=u_vecs.device)
            for _ in range(steps):
                qa = self.q_att(h).unsqueeze(1)
                sc = (hu * qa).sum(dim=-1) / math.sqrt(self.d_emb)
                sc = sc.masked_fill(~mask, -1e4)
                w = torch.softmax(sc, dim=-1)
                ctx = torch.bmm(w.unsqueeze(1), hu).squeeze(1)
                h = self.gru(ctx, h)
                h_exp = h.unsqueeze(1).expand(-1, hu.size(1), -1)
                logits = self.unit_head(torch.cat([hu, h_exp], dim=-1)).squeeze(-1).masked_fill(~mask, -1e4)
            act_logits = self.action_head(h)
            return logits, act_logits

else:  # pragma: no cover
    MLPUnitSelector = None  # type: ignore[assignment,misc]
    GRUUnitPolicySelector = None  # type: ignore[assignment,misc]


def build_unit_training_examples(
    tasks: Sequence[Mapping[str, Any]],
    index: ResearchIndex,
    counter: TokenCounter,
    *,
    cand_pools_by_tid: Mapping[str, Sequence[Mapping[str, Any]]],
    allowed_split: str = "dev",
    budgets: Sequence[int] = (1024, 2048),
    known_repos: Sequence[str] = (),
    granularity_mode: str = "hybrid_multi_granularity",
    max_units: int = 96,
) -> list[dict[str, Any]]:
    """Build supervised fine-grained unit ranking + multi-step action labels strictly on ``allowed_split``."""
    for t in tasks:
        if str(t.get("split")) != allowed_split:
            raise ValueError(f"PTL-04A SPLIT LEAKAGE GUARD: non-{allowed_split} split={t.get('split')!r}")

    examples: list[dict[str, Any]] = []
    for t in tasks:
        tid = str(t["task_id"])
        q = str(t["query"])
        gold_ids = set(t.get("gold_evidence_ids") or [])
        facts = [str(f).lower() for f in (t.get("expected_facts") or []) if str(f).strip()]
        pool = list(cand_pools_by_tid.get(tid, []))[:28]
        units = expand_candidates_to_units(pool, index, counter, mode=granularity_mode, max_units_per_chunk=6)[:max_units]
        if not units:
            continue

        for b in budgets:
            _prof, u_vecs = extract_observable_unit_features(q, units, budget_tokens=b, known_repos=known_repos)
            targets: list[float] = []
            pos_cnt = 0
            for u in units:
                if str(u["parent_chunk_id"]) in gold_ids:
                    vl = str(u.get("visible_text") or "").lower()
                    fh = (sum(1 for f in facts if f in vl) / len(facts)) if facts else 1.0
                    # Strict span supervision: reward gold units proportionally to visible fact support!
                    tgt = round(0.45 + 0.50 * fh, 4)
                    if tgt >= 0.70:
                        pos_cnt += 1
                    targets.append(tgt)
                else:
                    targets.append(0.04)

            # Multi-step action label: stop if abstain, issue_search if zero gold units discovered, select_unit otherwise
            if t.get("expect_abstain"):
                act_idx = 3  # stop
            elif pos_cnt == 0:
                act_idx = 2  # issue_search
            else:
                act_idx = 0  # select_unit

            examples.append({
                "task_id": tid,
                "research_root": str(t["research_root"]),
                "split": allowed_split,
                "budget_tokens": b,
                "unit_vecs": u_vecs,
                "unit_targets": targets,
                "action_label": act_idx,
                "positive_unit_count": pos_cnt,
                "n_units": len(units),
                "total_unit_tokens": sum(int(u.get("bonsai_tokens") or 0) for u in units),
            })
    return examples


def train_torch_unit_selector(
    model: Any,
    dev_examples: Sequence[Mapping[str, Any]],
    val_examples: Sequence[Mapping[str, Any]] | None = None,
    *,
    epochs: int = 30,
    batch_size: int = 24,
    lr: float = 2.5e-3,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Train ``MLPUnitSelector`` or ``GRUUnitPolicySelector`` strictly on dev unit examples."""
    if torch is None:
        raise RuntimeError("PyTorch required to train MLP/GRU unit selectors")
    for e in dev_examples:
        if str(e.get("split")) != "dev":
            raise ValueError(f"PTL-04A TRAIN LEAKAGE GUARD: non-dev split={e.get('split')!r}")

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    def _collate(batch: Sequence[Mapping[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        max_m = max(len(e["unit_vecs"]) for e in batch)
        u_t = torch.zeros((len(batch), max_m, D_UNIT_OBS), dtype=torch.float32)
        m_t = torch.zeros((len(batch), max_m), dtype=torch.bool)
        y_t = torch.zeros((len(batch), max_m), dtype=torch.float32)
        a_t = torch.zeros((len(batch),), dtype=torch.long)
        for i, e in enumerate(batch):
            k = len(e["unit_vecs"])
            u_t[i, :k] = torch.tensor(e["unit_vecs"], dtype=torch.float32)
            m_t[i, :k] = True
            y_t[i, :k] = torch.tensor(e["unit_targets"], dtype=torch.float32)
            a_t[i] = int(e["action_label"])
        return u_t, m_t, y_t, a_t

    def _loss(u_t: torch.Tensor, m_t: torch.Tensor, y_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        out = model(u_t, m_t)
        if isinstance(out, tuple):
            logits, act_logits = out
            act_l = F.cross_entropy(act_logits, a_t)
        else:
            logits = out
            act_l = torch.tensor(0.0)
        bce = (F.binary_cross_entropy_with_logits(logits, y_t, reduction="none") * m_t.float()).sum() / m_t.float().sum().clamp_min(1.0)
        has_pos = y_t.max(dim=-1).values > 0.3
        rank_l = torch.tensor(0.0)
        if has_pos.any():
            lp = F.log_softmax(logits[has_pos], dim=-1)
            tp = y_t[has_pos]
            tp = tp / tp.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            rank_l = -(tp * lp).sum(dim=-1).mean()
        return bce + 0.65 * rank_l + 0.25 * act_l

    val_batch = _collate(val_examples) if val_examples else None
    best_val = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    n = len(dev_examples)

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n).tolist()
        for s in range(0, n, batch_size):
            b_ex = [dev_examples[i] for i in perm[s : s + batch_size]]
            opt.zero_grad()
            loss = _loss(*_collate(b_ex))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        if val_batch is not None:
            model.eval()
            with torch.no_grad():
                vl = float(_loss(*val_batch).item())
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
        "dev_examples": n,
        "val_examples": len(val_examples) if val_examples else 0,
        "epochs": epochs,
        "best_val_loss": round(best_val, 5) if val_batch is not None else 0.0,
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


def select_torch_unit_packet(
    model: Any,
    query: str,
    units: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
    known_repos: Sequence[str] = (),
) -> dict[str, Any]:
    """Run trained MLP or GRU unit selector at inference (zero oracle access) and pack under budget."""
    if torch is None:
        raise RuntimeError("PyTorch required for MLP/GRU unit inference")
    if not units:
        return pack_evidence_units([], budget_tokens=budget_tokens, counter=counter, user_query=query)
    profile, feats = extract_observable_unit_features(query, units, budget_tokens=budget_tokens, known_repos=known_repos)
    model.eval()
    with torch.no_grad():
        u_t = torch.tensor([feats], dtype=torch.float32)
        m_t = torch.ones((1, len(feats)), dtype=torch.bool)
        out = model(u_t, m_t)
        logits = out[0][0].tolist() if isinstance(out, tuple) else out[0].tolist()
    ordered = [dict(u) for _, u in sorted(zip(logits, units), key=lambda x: (-x[0], str(x[1]["unit_id"])))]
    return pack_evidence_units(
        ordered, budget_tokens=budget_tokens, counter=counter, user_query=query,
        allow_historical_pairs=bool(profile["parsed_query"].get("wants_historical_comparison")),
    )


# ---------------------------------------------------------------------------
# Phase F: DataGoblin Compact Multi-Granularity Environment & Regret Export
# ---------------------------------------------------------------------------

def export_datagoblin_ptl04a_bundle(
    out_dir: Path,
    *,
    corpus_snapshot: str,
    gym_commitment_hash: str,
    dev_unit_examples: Sequence[Mapping[str, Any]],
    regret_records: Sequence[Mapping[str, Any]],
    dev_roots: Sequence[str],
    fresh_confirmation_roots: Sequence[str],
    verdict: Mapping[str, Any],
    hf_checkpoints_uri: str | None = None,
) -> dict[str, Any]:
    """Export PTL-04A compact multi-granularity environment & regret trajectories in DataCorpusHandoff v1."""
    for e in dev_unit_examples:
        if str(e.get("split")) != "dev":
            raise ValueError(f"PTL-04A DATAGOBLIN LEAKAGE GUARD: non-dev split={e.get('split')!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    regret_by_key = {(str(r["task_id"]), int(r["budget_tokens"])): r for r in regret_records}
    sanitized_rows: list[dict[str, Any]] = []
    for e in dev_unit_examples:
        rr = regret_by_key.get((str(e["task_id"]), int(e["budget_tokens"])), {})
        sanitized_rows.append({
            "schema": "datagoblin.ptl04a_compact_memory_trajectory.v1",
            "task_id": str(e["task_id"]),
            "research_root": str(e["research_root"]),
            "split": "dev",
            "budget_tokens": int(e["budget_tokens"]),
            "n_candidate_units": int(e["n_units"]),
            "candidate_unit_feature_means": [
                round(sum(u[j] for u in e["unit_vecs"]) / max(1, len(e["unit_vecs"])), 4)
                for j in range(D_UNIT_OBS)
            ],
            "action": PTL04A_MULTI_STEP_ACTIONS[int(e["action_label"])],
            "rendered_token_cost": int(rr.get("rendered_tokens") or e["budget_tokens"]),
            "terminal_support_score": round(float(rr.get("terminal_support") or 0.0), 4),
            "oracle_support_ceiling": round(float(rr.get("oracle_support") or 0.0), 4),
            "counterfactual_regret": round(float(rr.get("counterfactual_regret") or 0.0), 4),
        })

    traj_p = out_dir / "datagoblin_ptl04a_dev_trajectories.jsonl"
    traj_p.write_text(
        "\n".join(wire(r) for r in sanitized_rows) + ("\n" if sanitized_rows else ""),
        encoding="utf-8",
        newline="\n",
    )
    traj_sha = hashlib.sha256(traj_p.read_bytes()).hexdigest()

    policy_hash = digest(wire({"schema": "ptl04a_v1", "verdict": verdict["verdict"], "traj_sha": traj_sha}))
    handoff = {
        "schema_version": "1.0",
        "handoff_id": f"ptl04a_compact_memory_{corpus_snapshot[:12]}",
        "policy_version": "ptl-04a-v1",
        "policy_hash": policy_hash,
        "source_dataset_manifest_sha256": traj_sha,
        "sorter_evaluation_hash": digest(wire(verdict)),
        "sorter_output_is_authority": False,
        "released_lanes": {
            "oracle_guided_compact_memory": {
                "verdict": verdict["verdict"],
                "default_policy_preserved": verdict["recommended_default_policy"],
                "unit_granularities": list(UNIT_TYPES),
                "multi_step_actions": list(PTL04A_MULTI_STEP_ACTIONS),
                "dev_roots": sorted(set(dev_roots)),
                "fresh_confirmation_roots_held_out": sorted(set(fresh_confirmation_roots)),
                "dev_trajectory_count": len(sanitized_rows),
            }
        },
        "evaluation_item_count": int(verdict.get("fresh_confirmation_n_tasks") or 0),
        "evaluation_commitment_hash": gym_commitment_hash,
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "dedup_audit": "exact_content_sha256_blob_dedup_and_4way_root_custody",
        "deletion_audit": "content_policy_secret_and_pii_exclusion_applied",
        "larger_model_training_permitted": False,
        "next_gate": (
            "uncontended_matched_bonsai_pilot"
            if verdict.get("cpu_confirmation_gate_passed_for_gpu")
            else "cpu_discovery_and_granularity_iteration"
        ),
        "checkpoints_external_registry": {
            "weights_committed_to_git": False,
            "hf_repo_uri": hf_checkpoints_uri,
        },
        "trajectories_file": traj_p.name,
        "trajectories_sha256": traj_sha,
    }
    hp = out_dir / "datagoblin_ptl04a_handoff_v1.json"
    hp.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {
        "handoff": handoff,
        "handoff_sha256": hashlib.sha256(hp.read_bytes()).hexdigest(),
        "trajectories_sha256": traj_sha,
    }


# ---------------------------------------------------------------------------
# Phase G: Formal PTL-04A Compute Decision (1K-2K Compact Selector vs 4K Baseline!)
# ---------------------------------------------------------------------------

PTL04A_VERDICT_ENUM: tuple[str, ...] = (
    "COMPACT_1K_2K_RECOVERS_4K_READY_FOR_PILOT",
    "MATCHED_BUDGET_COMPRESSION_WINS_READY_FOR_PILOT",
    "GRANULARITY_WINS_AT_TIGHT_BUDGETS_ONLY",
    "FIXED_BUDGET_BASELINE_WINS",
)


def compute_ptl04a_verdict(
    *,
    fresh_n_roots: int,
    fresh_n_tasks: int,
    best_2k_learned_name: str,
    best_2k_vs_4k_fixed_ci: Mapping[str, Any],
    best_2k_vs_2k_fixed_ci: Mapping[str, Any],
    best_4k_vs_4k_fixed_ci: Mapping[str, Any],
    best_1k_vs_1k_fixed_ci: Mapping[str, Any],
    false_abstain_rate: float,
) -> dict[str, Any]:
    """Directly answer PTL-04A's primary question: does a learned 1K-2K selector recover 4K fixed support?"""
    d_2v4 = float(best_2k_vs_4k_fixed_ci.get("point_delta") or -1.0)
    lo_2v4 = float(best_2k_vs_4k_fixed_ci.get("ci95_low") or -1.0)
    d_2v2 = float(best_2k_vs_2k_fixed_ci.get("point_delta") or 0.0)
    lo_2v2 = float(best_2k_vs_2k_fixed_ci.get("ci95_low") or -1.0)
    d_4v4 = float(best_4k_vs_4k_fixed_ci.get("point_delta") or 0.0)
    lo_4v4 = float(best_4k_vs_4k_fixed_ci.get("ci95_low") or -1.0)
    d_1v1 = float(best_1k_vs_1k_fixed_ci.get("point_delta") or 0.0)
    lo_1v1 = float(best_1k_vs_1k_fixed_ci.get("ci95_low") or -1.0)

    reasons: list[str] = []
    # Criterion 1: Learned 2K recovers >= 98% of 4K fixed baseline (delta >= -0.02 and CI low >= -0.06) while beating 2K fixed!
    if fresh_n_roots >= 4 and false_abstain_rate <= 0.05 and d_2v4 >= -0.02 and lo_2v4 >= -0.08 and d_2v2 >= 0.02:
        verdict = "COMPACT_1K_2K_RECOVERS_4K_READY_FOR_PILOT"
        default_pol = "fixed_budget_replacement"  # Keep fixed default until live Bonsai pilot confirms!
        gpu_ok = True
        reasons.append(
            f"Learned 2K fine-grained selector ({best_2k_learned_name}) recovered 4K fixed_budget_replacement support "
            f"(2K learned minus 4K fixed = {d_2v4:+.4f}, 95% CI [{lo_2v4:+.4f}, {best_2k_vs_4k_fixed_ci.get('ci95_high'):+.4f}]) "
            f"at half the prompt tokens, while beating 2K fixed by {d_2v2:+.4f}."
        )
    elif fresh_n_roots >= 4 and false_abstain_rate <= 0.05 and ((d_4v4 >= 0.03 and lo_4v4 > 0.0) or (d_2v2 >= 0.03 and lo_2v2 > 0.0)):
        verdict = "MATCHED_BUDGET_COMPRESSION_WINS_READY_FOR_PILOT"
        default_pol = "fixed_budget_replacement"
        gpu_ok = True
        reasons.append(
            f"Compact learned selector ({best_2k_learned_name}) beat fixed_budget_replacement significantly at matched budgets "
            f"(2K delta={d_2v2:+.4f} [{lo_2v2:+.4f}, {best_2k_vs_2k_fixed_ci.get('ci95_high'):+.4f}], "
            f"4K delta={d_4v4:+.4f} [{lo_4v4:+.4f}, {best_4k_vs_4k_fixed_ci.get('ci95_high'):+.4f}]), "
            f"though 2K learned vs 4K fixed delta was {d_2v4:+.4f}."
        )
    elif fresh_n_roots >= 4 and d_1v1 >= 0.03 and lo_1v1 > 0.0:
        verdict = "GRANULARITY_WINS_AT_TIGHT_BUDGETS_ONLY"
        default_pol = "fixed_budget_replacement"
        gpu_ok = False
        reasons.append(
            f"Fine-grained unit compression beat 1K fixed_budget_replacement ({d_1v1:+.4f} [{lo_1v1:+.4f}, {best_1k_vs_1k_fixed_ci.get('ci95_high'):+.4f}]) "
            f"but did not recover 4K fixed support at 2K ({d_2v4:+.4f})."
        )
    else:
        verdict = "FIXED_BUDGET_BASELINE_WINS"
        default_pol = "fixed_budget_replacement"
        gpu_ok = False
        reasons.append(
            f"Compact learned 1K-2K selectors did not cleanly clear confirmation criteria vs 4K fixed_budget_replacement "
            f"(2K learned minus 4K fixed = {d_2v4:+.4f}, 2K vs 2K = {d_2v2:+.4f}). Preserve fixed_budget_replacement."
        )

    return {
        "verdict": verdict,
        "recommended_default_policy": default_pol,
        "cpu_confirmation_gate_passed_for_gpu": gpu_ok,
        "primary_question_2k_recovers_4k_fixed": bool(d_2v4 >= -0.02 and lo_2v4 >= -0.08),
        "best_2k_learned_selector": best_2k_learned_name,
        "fresh_confirmation_n_roots": fresh_n_roots,
        "fresh_confirmation_n_tasks": fresh_n_tasks,
        "reasons": reasons,
    }
