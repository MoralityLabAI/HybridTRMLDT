"""PTL-06 Phase D — Bounded Best-First & Beam-Search Deterministic Research Planners.

Implements query-conditioned active evidence discovery over explicit observable
search states (ZERO oracle leakage!) paired with chunk-level marginal-utility
ranking as the primary selector (with optional fine-grained unit packing for
very tight <= 1K budgets).

Every `ResearchSearchState` explicitly tracks:
  - query (original research question)
  - discovered_ids (accumulated evidence pool)
  - unresolved_requirements (missing symbols, repos, files, measurements, conflicts)
  - dependency_frontier (next typed-edge / revision / symbol-derived queries)
  - remaining_budget (remaining search operations budget)
  - trace (complete provenance & explicit stopping decision)

Compares six deterministic discovery & selection architectures at matched
search-operation and context-token budgets:
  1. multipass_fixed_replacement   (existing PTL-03R production baseline)
  2. best_first_discovery          (bounded priority-queue best-first planner)
  3. beam_search_w2 / w4 / w8      (bounded beam search over evidence-derived queries)
  4. diversity_chunk_selection     (marginal-utility + repo/source diversity chunk ranker)
  5. query_conditioned_dependency  (typed dependency traversal filtered by query intent)
  6. hierarchical_chunk_mu         (6-level hierarchical routing + chunk marginal-utility)

100% pure Python stdlib (zero third-party imports required).
"""
from __future__ import annotations

import heapq
import re
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .dual_loop import EvidenceRequest, analyze_observable_requirements
from .evidence_units import expand_candidates_to_units, pack_evidence_units
from .exact_id_index import DualLoopRetriever, extract_exact_identifiers
from .hierarchical_discovery import HierarchicalResearchRouter
from .controller import pack_context_packet_v2
from .policies import (
    ControllerConfig,
    assign_retention_classes,
    diagnose_query_gaps,
    parse_observable_query,
    run_policy,
    select_marginal_utility_order,
)
from .tokenizer import TokenCounter

_CODE_REF_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9_]{3,36}(?:\.(?:py|rs|lean|md|json))?)\b")


@dataclass
class ResearchSearchState:
    """Observable research discovery state (strictly zero oracle information)."""

    query: str
    discovered_ids: tuple[str, ...]
    unresolved_symbols: tuple[str, ...]
    unresolved_repos: tuple[str, ...]
    has_revision_conflict: bool
    dependency_frontier: tuple[str, ...]
    remaining_budget: int
    sufficiency_score: float
    trace: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_summary(self) -> dict[str, Any]:
        return {
            "discovered_count": len(self.discovered_ids),
            "unresolved_symbols_count": len(self.unresolved_symbols),
            "unresolved_repos_count": len(self.unresolved_repos),
            "has_revision_conflict": self.has_revision_conflict,
            "frontier_size": len(self.dependency_frontier),
            "remaining_budget": self.remaining_budget,
            "sufficiency_score": round(self.sufficiency_score, 4),
            "steps": len(self.trace),
        }


def generate_candidate_followup_actions(
    query: str,
    pool: Mapping[str, Mapping[str, Any]],
    req: EvidenceRequest,
    *,
    known_repos: Sequence[str] = (),
    used_signatures: set[str] | None = None,
    max_actions: int = 8,
) -> list[dict[str, Any]]:
    """Generate bounded, valid retrieval actions derived purely from observed evidence & gaps."""
    used = used_signatures or set()
    actions: list[dict[str, Any]] = []
    top_chunks = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:10]
    top_ids = [str(c["id"]) for c in top_chunks]

    def _add(kind: str, sub_query: str, priority: float, reason: str, **extra: Any) -> None:
        sig = f"{kind}:{sub_query.strip().lower()[:80]}:{extra.get('repo', '')}"
        if sig in used:
            return
        actions.append({
            "signature": sig,
            "kind": kind,
            "sub_query": sub_query.strip(),
            "priority": round(priority, 4),
            "reason": reason,
            **extra,
        })

    # 1. Direct exact-ID lookup for any unresolved query identifiers
    if req.missing_symbols:
        _add("exact_id", " ".join(req.missing_symbols[:5]), 0.96, "unresolved_symbols")

    # 2. Scoped search inside each missing explicitly named repository
    for rn in req.missing_repos[:3]:
        _add("scoped_repo_lexical", f"{rn} {query}", 0.92, f"missing_repo:{rn}", repo=rn)

    # 3. Missing file / path targeted lookup
    for mf in req.missing_files[:2]:
        _add("exact_id", mf, 0.91, f"missing_file:{mf}")

    # 4. Revision / counterevidence retrieval when revision or conflict gap observed
    if req.wants_revision_check or req.wants_counterevidence:
        _add("revision_counter", query, 0.90, "revision_or_counterevidence_gap", seed_ids=top_ids[:8])

    # 5. Query-conditioned dependency graph expansion from top observed chunks
    if top_ids:
        needs_dep = bool(req.missing_repos or req.missing_files)
        _add("dependency_traverse", query, 0.84 if needs_dep else 0.72, "typed_dependency_frontier", seed_ids=top_ids[:8])

    # 6. Evidence-derived query expansion! Extract newly discovered identifiers/paths/experiments from top evidence!
    query_low = query.lower()
    observed_new_ids: list[str] = []
    observed_cross_repos: list[str] = []
    known_low = {r.lower(): r for r in known_repos}
    seen_obs: set[str] = set()
    for ch in top_chunks[:6]:
        txt = str(ch.get("text") or "")[:800]
        ext = extract_exact_identifiers(txt, repo=str(ch.get("repo") or ""), source=str(ch.get("source") or ""), max_per_type=4)
        for id_cls in ("experiment_id", "lean_theorem", "repo_path"):
            for val in ext.get(id_cls, ()):
                vl = val.lower()
                if vl not in query_low and vl not in seen_obs and len(val) >= 4:
                    seen_obs.add(vl)
                    observed_new_ids.append(val)
        # Check cross-repo mentions inside retrieved evidence!
        tl = txt.lower()
        ch_repo = str(ch.get("repo") or "").lower()
        for rlow, rorig in known_low.items():
            if len(rlow) >= 4 and rlow != ch_repo and rlow in tl and rorig not in observed_cross_repos:
                observed_cross_repos.append(rorig)

    if observed_new_ids:
        _add("evidence_reformulation", f"{query[:160]} {' '.join(observed_new_ids[:4])}", 0.80, "observed_evidence_bridge_terms")
    for cr in observed_cross_repos[:2]:
        _add("scoped_repo_lexical", f"{cr} {' '.join(observed_new_ids[:2] or [query[:120]])}", 0.78, f"evidence_cited_repo:{cr}", repo=cr)

    # 7. Broadened lexical/gated query when measurement or lexical coverage is still incomplete
    unres_cnt = len(req.missing_symbols) + len(req.missing_files) + len(req.missing_repos)
    if req.satisfied_ratio < 0.85 or unres_cnt > 0:
        _add("broaden_search", f"{query} result metric benchmark receipt table", 0.68, "measurement_or_residual_gap")

    actions.sort(key=lambda a: (-a["priority"], a["signature"]))
    return actions[:max_actions]


def _execute_planner_action(
    action: Mapping[str, Any],
    retriever: DualLoopRetriever,
    pool: dict[str, dict[str, Any]],
    *,
    router: HierarchicalResearchRouter | None = None,
    limit: int = 16,
) -> tuple[int, list[str]]:
    """Execute one bounded candidate discovery action and merge into `pool`."""
    kind = str(action["kind"])
    sub_q = str(action["sub_query"])
    added_ids: list[str] = []

    def _merge(items: Sequence[Mapping[str, Any]], score_boost: float = 0.0) -> None:
        for ch in items:
            cid = str(ch["id"])
            if cid not in pool:
                item = dict(ch)
                item["retrieval_score"] = round(float(item.get("retrieval_score") or 0.015) + score_boost, 6)
                pool[cid] = item
                added_ids.append(cid)
            elif score_boost > 0.0:
                pool[cid]["retrieval_score"] = round(max(float(pool[cid].get("retrieval_score") or 0.0), float(ch.get("retrieval_score") or 0.0) + score_boost), 6)

    if kind == "exact_id":
        if retriever.exact_index is not None:
            _merge(retriever.search_exact_ids(sub_q, limit=limit, include_superseded=True), score_boost=0.04)
        _merge(retriever.base.search_lexical(sub_q, limit=limit, include_superseded=True), score_boost=0.02)
    elif kind == "scoped_repo_lexical":
        repo_f = action.get("repo")
        _merge(retriever.base.search_lexical(sub_q, limit=limit, repo=str(repo_f) if repo_f else None, include_superseded=True), score_boost=0.025)
    elif kind == "revision_counter":
        seeds = list(action.get("seed_ids") or list(pool.keys())[:8])
        _merge(retriever.retrieve_revisions_and_counterevidence(seeds, sub_q, limit=limit), score_boost=0.03)
    elif kind == "dependency_traverse":
        seeds = list(action.get("seed_ids") or list(pool.keys())[:8])
        _merge(retriever.traverse_typed_dependencies(seeds, limit=limit), score_boost=0.02)
    elif kind == "evidence_reformulation":
        if router is not None:
            _merge(router.search_hierarchical(sub_q, limit=limit, include_superseded=True)["results"], score_boost=0.02)
        else:
            _merge(retriever.base.search_lexical(sub_q, limit=limit, include_superseded=True), score_boost=0.02)
    else:  # broaden_search
        _merge(retriever.search_unified(sub_q, limit=limit, include_superseded=True)["results"], score_boost=0.01)

    return len(added_ids), added_ids


def _pack_chunk_marginal_utility(
    query: str,
    pool: Mapping[str, Mapping[str, Any]],
    retriever: DualLoopRetriever,
    counter: TokenCounter,
    *,
    budget_tokens: int,
    diversity_boost: bool = False,
    tight_unit_fallback: bool = False,
    mandatory_ids: Sequence[str] = (),
) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Primary chunk-level marginal-utility selector (with optional tight-budget unit mode)."""
    index = retriever.index
    known_repos = retriever.known_repos
    parsed_q = parse_observable_query(query, known_repos=known_repos)
    allow_hist = bool(parsed_q["wants_historical_comparison"])
    cfg = ControllerConfig(redundancy_penalty=0.55 if diversity_boost else 0.35)

    cands = list(pool.values())
    if diversity_boost and len(cands) > 1:
        # Mild repo/source diversity boost prior to submodular marginal-utility selection
        seen_src: dict[tuple[str, str], int] = {}
        cands_sorted = sorted(cands, key=lambda c: (-float(c.get("retrieval_score") or 0.0), str(c["id"])))
        boosted = []
        for c in cands_sorted:
            sk = (str(c.get("repo") or ""), str(c.get("source") or ""))
            cnt = seen_src.get(sk, 0)
            seen_src[sk] = cnt + 1
            item = dict(c)
            if cnt > 0:
                item["retrieval_score"] = round(float(item.get("retrieval_score") or 0.0) / (1.0 + 0.45 * cnt), 6)
            boosted.append(item)
        cands = boosted

    if tight_unit_fallback and budget_tokens <= 1024:
        ranked_pool = sorted(cands, key=lambda c: (-float(c.get("retrieval_score") or 0.0), str(c["id"])))[:28]
        units = expand_candidates_to_units(ranked_pool, index, counter, mode="hybrid_multi_granularity", max_units_per_chunk=4)
        pkt_u = pack_evidence_units(units, budget_tokens=budget_tokens, counter=counter, user_query=query, allow_historical_pairs=allow_hist)
        gaps = diagnose_query_gaps(parsed_q, ranked_pool[:8], index)
        return pkt_u, gaps, False

    ordered, util_map, direct_map = select_marginal_utility_order(
        cands, parsed_query=parsed_q, index=index, budget_tokens=budget_tokens, mandatory_ids=mandatory_ids, cfg=cfg
    )
    _, prot_ids, _ = assign_retention_classes(ordered[:24], mandatory_ids=mandatory_ids, direct_support_map=direct_map, cfg=cfg)
    pkt = pack_context_packet_v2(
        ordered,
        budget_tokens=budget_tokens,
        counter=counter,
        mandatory_ids=mandatory_ids,
        protected_ids=prot_ids,
        utilities=util_map,
        user_query=query,
        allow_historical_pairs=allow_hist,
    )
    gaps = diagnose_query_gaps(parsed_q, pkt["selected_chunks"], index)
    return pkt, gaps, True


def run_deterministic_planner(
    planner_name: str,
    query: str,
    retriever: DualLoopRetriever,
    counter: TokenCounter,
    *,
    budget_tokens: int = 2048,
    max_search_ops: int = 4,
    router: HierarchicalResearchRouter | None = None,
    mandatory_ids: Sequence[str] = (),
    tight_unit_fallback: bool = False,
) -> dict[str, Any]:
    """Run one of the six Phase-D deterministic planners under strict search-op budget parity."""
    t0 = time.perf_counter()
    tel_before = retriever.telemetry_snapshot()
    known_repos = retriever.known_repos
    index = retriever.index
    parsed_q = parse_observable_query(query, known_repos=known_repos)

    def _finish(
        pool: Mapping[str, Mapping[str, Any]],
        pkt: dict[str, Any],
        gaps: dict[str, Any],
        is_chunk_pkt: bool,
        trace: list[dict[str, Any]],
        stop_reason: str,
        raw_res: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tel_after = retriever.telemetry_snapshot()
        tel = {k: max(0, int(tel_after.get(k, 0)) - int(tel_before.get(k, 0))) for k in tel_after}
        tel["internal_retrieval_rounds"] = len(trace)
        tel["unique_candidates_exposed"] = len(pool)
        state = ResearchSearchState(
            query=query,
            discovered_ids=tuple(sorted(pool.keys())),
            unresolved_symbols=tuple(gaps.get("missing_symbols") or ()),
            unresolved_repos=tuple(gaps.get("missing_repos") or ()),
            has_revision_conflict=bool(gaps.get("revision_gap_ids")),
            dependency_frontier=tuple(gaps.get("dependency_gap_ids") or ()),
            remaining_budget=max(0, max_search_ops - tel.get("backend_searches", 0)),
            sufficiency_score=float(gaps.get("evidence_sufficiency_score") or 0.0),
            trace=tuple(trace),
        )
        return {
            "planner": planner_name,
            "budget_tokens": budget_tokens,
            "max_search_ops": max_search_ops,
            "is_chunk_packet": is_chunk_pkt,
            "packet": pkt,
            "raw_policy_result": raw_res,
            "discovered_parent_ids": sorted(pool.keys()),
            "rendered_total_tokens": int(pkt.get("rendered_total_tokens") or 0),
            "stop_reason": stop_reason,
            "search_state": state.to_summary(),
            "trace": trace,
            "telemetry": tel,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # 1. Existing production baseline: multi-pass deterministic fixed_budget_replacement (matched search_ops!)
    if planner_name == "multipass_fixed_replacement":
        cfg = ControllerConfig(max_search_ops=max_search_ops, max_search_rounds=max(1, max_search_ops - 1))
        res_f = run_policy("fixed_budget_replacement", retriever.base, counter, query, budget_tokens=budget_tokens, max_budget_tokens=budget_tokens, mandatory_ids=mandatory_ids, cfg=cfg)
        disc_ids = list((res_f.get("discovery") or {}).get("discovered_ids") or [])
        pool_map = {cid: {"id": cid} for cid in disc_ids}
        return _finish(
            pool_map, res_f["packet"], res_f.get("final_gaps") or {}, True,
            list((res_f.get("discovery") or {}).get("action_trace") or []),
            str(res_f.get("abstention_reason") or "budget_or_sufficient"),
            raw_res=res_f,
        )

    # 2. Seed initial pool (hierarchical for hierarchical_chunk_mu, unified otherwise)
    pool: dict[str, dict[str, Any]] = {}
    trace: list[dict[str, Any]] = []
    ops_used = 0
    init_lim = 28 if budget_tokens <= 8192 else 48

    if planner_name == "hierarchical_chunk_mu" and router is not None:
        h0 = router.search_hierarchical(query, limit=init_lim, include_superseded=True)
        for ch in h0["results"]:
            pool[str(ch["id"])] = dict(ch)
        ops_used += 1
        trace.append({"step": 0, "action": f"hierarchical:{h0['query_path']}", "added": len(pool), "space_reduction": h0["route"]["search_space_reduction_ratio"]})
    else:
        u0 = retriever.search_unified(query, limit=init_lim, include_superseded=True)
        for ch in u0["results"]:
            pool[str(ch["id"])] = dict(ch)
        ops_used += 1
        trace.append({"step": 0, "action": "initial_unified", "added": len(pool)})

    if mandatory_ids:
        for mid, mch in index.get_chunks(list(mandatory_ids)).items():
            pool.setdefault(mid, mch)

    stop_reason = "search_budget_exhausted"

    def _req_unres(r_obj: EvidenceRequest) -> int:
        return len(r_obj.missing_symbols) + len(r_obj.missing_files) + len(r_obj.missing_repos)

    # 3. Planner-specific active discovery loop
    if planner_name == "diversity_chunk_selection":
        # Single-pass or 1 targeted gap step + diversity-boosted chunk marginal utility
        top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
        req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
        if ops_used < max_search_ops and (_req_unres(req) > 0 or req.satisfied_ratio < 0.85):
            cands_a = generate_candidate_followup_actions(query, pool, req, known_repos=known_repos, max_actions=2)
            for a in cands_a[: max(0, max_search_ops - ops_used)]:
                add_n, _ = _execute_planner_action(a, retriever, pool, router=router, limit=16)
                ops_used += 1
                trace.append({"step": len(trace), "action": a["kind"], "reason": a["reason"], "added": add_n})
        stop_reason = "diversity_selection_complete"

    elif planner_name == "query_conditioned_dependency":
        # Explicitly traverse typed dependencies & revisions filtered by query intent!
        used_sigs: set[str] = set()
        for step_i in range(1, max_search_ops):
            top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
            req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
            if _req_unres(req) == 0 and step_i >= 2:
                stop_reason = "observable_requirements_satisfied"
                break
            seeds = [str(c["id"]) for c in top_now[:8]]
            if step_i == 1:
                act = {"kind": "dependency_traverse", "sub_query": query, "reason": "query_conditioned_dep_hop", "seed_ids": seeds}
            elif step_i == 2 and (req.wants_revision_check or req.wants_counterevidence or parsed_q["wants_historical_comparison"]):
                act = {"kind": "revision_counter", "sub_query": query, "reason": "query_conditioned_revision_hop", "seed_ids": seeds}
            else:
                alts = generate_candidate_followup_actions(query, pool, req, known_repos=known_repos, used_signatures=used_sigs, max_actions=1)
                if not alts:
                    stop_reason = "no_valid_followup_actions"
                    break
                act = alts[0]
                used_sigs.add(act["signature"])
            add_n, _ = _execute_planner_action(act, retriever, pool, router=router, limit=16)
            ops_used += 1
            trace.append({"step": step_i, "action": act["kind"], "reason": act["reason"], "added": add_n})
            if add_n == 0 and step_i >= 2:
                stop_reason = "zero_marginal_discovery"
                break

    elif planner_name == "best_first_discovery":
        # Bounded priority-queue best-first planner over observable candidate actions!
        used_sigs: set[str] = set()
        pq_heap: list[tuple[float, int, dict[str, Any]]] = []
        seq = 0
        while ops_used < max_search_ops:
            top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
            req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
            if _req_unres(req) == 0 and len(pool) >= 12 and ops_used >= 2:
                stop_reason = "observable_requirements_satisfied"
                break
            for act in generate_candidate_followup_actions(query, pool, req, known_repos=known_repos, used_signatures=used_sigs, max_actions=6):
                used_sigs.add(act["signature"])
                seq += 1
                heapq.heappush(pq_heap, (-float(act["priority"]), seq, act))
            if not pq_heap:
                stop_reason = "frontier_exhausted"
                break
            neg_pri, _, best_act = heapq.heappop(pq_heap)
            add_n, _ = _execute_planner_action(best_act, retriever, pool, router=router, limit=16)
            ops_used += 1
            trace.append({"step": len(trace), "action": best_act["kind"], "priority": round(-neg_pri, 4), "reason": best_act["reason"], "added": add_n})
            if add_n == 0 and not pq_heap:
                stop_reason = "zero_marginal_discovery"
                break

    elif planner_name.startswith("beam_search_w"):
        # Bounded beam search with width W in {2, 4, 8} expanding top-W observable branches within search cap!
        beam_width = int(planner_name.split("beam_search_w", 1)[1])
        used_sigs = set()
        top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
        req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
        frontier_acts = generate_candidate_followup_actions(query, pool, req, known_repos=known_repos, used_signatures=used_sigs, max_actions=beam_width)
        # Rank beam branches by observable gap-closure score and execute up to remaining budget (with W controlling candidate breadth!)
        beam_budget = min(max_search_ops - ops_used, max(1, min(beam_width, max_search_ops - 1)))
        # Multi-stage beam refinement when width > 2: allocate ceil(beam_budget/2) to round 1, remainder to evidence-derived round 2!
        r1_k = max(1, min(len(frontier_acts), (beam_budget + 1) // 2 if beam_width >= 4 and beam_budget >= 2 else beam_budget))
        for act in frontier_acts[:r1_k]:
            used_sigs.add(act["signature"])
            add_n, _ = _execute_planner_action(act, retriever, pool, router=router, limit=max(8, 24 // max(1, beam_width // 2)))
            ops_used += 1
            trace.append({"step": len(trace), "beam_stage": 1, "beam_width": beam_width, "action": act["kind"], "reason": act["reason"], "added": add_n})
        # Stage 2 beam expansion derived from newly observed evidence in stage 1!
        while ops_used < max_search_ops:
            top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
            req2 = analyze_observable_requirements(query, top_now, known_repos=known_repos)
            if _req_unres(req2) == 0 and ops_used >= 2:
                stop_reason = "beam_requirements_satisfied"
                break
            next_acts = generate_candidate_followup_actions(query, pool, req2, known_repos=known_repos, used_signatures=used_sigs, max_actions=beam_width)
            if not next_acts:
                stop_reason = "beam_frontier_exhausted"
                break
            act = next_acts[0]
            used_sigs.add(act["signature"])
            add_n, _ = _execute_planner_action(act, retriever, pool, router=router, limit=16)
            ops_used += 1
            trace.append({"step": len(trace), "beam_stage": 2, "beam_width": beam_width, "action": act["kind"], "reason": act["reason"], "added": add_n})
            if add_n == 0:
                stop_reason = "beam_diminishing_returns"
                break

    elif planner_name == "hierarchical_chunk_mu":
        # Follow up hierarchical initial pass with up to (max_search_ops - 1) gap-driven actions
        used_sigs = set()
        while ops_used < max_search_ops:
            top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
            req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
            if _req_unres(req) == 0 and ops_used >= 2:
                stop_reason = "hierarchical_requirements_satisfied"
                break
            acts = generate_candidate_followup_actions(query, pool, req, known_repos=known_repos, used_signatures=used_sigs, max_actions=3)
            if not acts:
                stop_reason = "hierarchical_frontier_exhausted"
                break
            act = acts[0]
            used_sigs.add(act["signature"])
            add_n, _ = _execute_planner_action(act, retriever, pool, router=router, limit=16)
            ops_used += 1
            trace.append({"step": len(trace), "action": act["kind"], "reason": act["reason"], "added": add_n})
            if add_n == 0:
                stop_reason = "hierarchical_zero_marginal"
                break
    else:
        raise ValueError(f"Unknown deterministic planner: {planner_name!r}")

    pkt, gaps, is_chunk = _pack_chunk_marginal_utility(
        query,
        pool,
        retriever,
        counter,
        budget_tokens=budget_tokens,
        diversity_boost=(planner_name == "diversity_chunk_selection"),
        tight_unit_fallback=tight_unit_fallback,
        mandatory_ids=mandatory_ids,
    )
    return _finish(pool, pkt, gaps, is_chunk, trace, stop_reason)
