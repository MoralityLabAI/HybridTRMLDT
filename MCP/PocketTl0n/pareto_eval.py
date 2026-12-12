"""PTL-03R Pareto Frontier Evaluation, Root-Level Bootstrap CIs & Counterfactual Trajectories.

CPU-only evaluation framework (pure Python stdlib, zero numpy/torch required) that:
1. Evaluates all 9 interchangeable policies across 2K, 4K, 8K, 16K, 24K, and 32K budgets
   plus fixed-budget controls matched to adaptive policies' exact aggregate token cost.
2. Reports all 12 CPU retrieval/context-quality metrics separately from generated-answer
   accuracy (explicitly labeled as CPU evidence-support proxy!).
3. Computes per-task AND root-grouped aggregates with paired root-level bootstrap 95% CIs.
4. Enforces strict dev -> val -> frozen test confirmation split discipline.
5. Generates counterfactual 9-action routing trajectories & regret targets on development
   tasks in a sanitized schema compatible with DataGoblin, BPD, TRM, and PocketGoblin.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .controller import (
    RETENTION_MANDATORY,
    RETENTION_PROTECTED,
    RETENTION_REPLACEABLE,
    longest_common_prefix_tokens,
    next_budget_tier,
    pack_context_packet_v2,
    replace_low_value_evidence,
)
from .gym_v2 import observable_task_input
from .policies import (
    ControllerConfig,
    POLICY_NAMES,
    PTL03R_BUDGET_LADDER,
    assign_retention_classes,
    diagnose_query_gaps,
    parse_observable_query,
    run_policy,
    score_candidate_marginal_utility,
    select_marginal_utility_order,
    targeted_followup_search,
)
from .retrieval import HybridRetriever
from .store import ResearchIndex, digest, wire
from .tokenizer import TokenCounter

COUNTERFACTUAL_ACTIONS: tuple[str, ...] = (
    "stop",
    "search_again",
    "reformulate_query",
    "traverse_relevant_dependency",
    "retrieve_current_revision",
    "retrieve_counterevidence",
    "evict_and_replace",
    "expand_working_context",
    "provisionally_abstain",
)

VERDICT_ENUM: tuple[str, ...] = (
    "READY_FOR_MATCHED_GPU_PILOT",
    "RETRIEVAL_POLICY_REDESIGN",
    "TASK_GYM_REDESIGN",
    "INSUFFICIENT_INDEPENDENT_ROOTS",
    "FIXED_BUDGET_BASELINE_WINS",
)


# ---------------------------------------------------------------------------
# Per-Task CPU Evidence-Support Scoring (Strictly Visible Spans, Separate from LLM Accuracy!)
# ---------------------------------------------------------------------------

def score_cpu_packet_against_task(
    task: Mapping[str, Any],
    policy_result: Mapping[str, Any],
    index: ResearchIndex,
) -> dict[str, Any]:
    """Score one controller output against ground-truth task evidence (CPU evidence-support proxy ONLY).

    Evaluates visible text spans ONLY (respecting clipped chunks!).
    """
    pkt = policy_result["packet"]
    sel_ids = list(pkt["selected_ids"])
    sel_set = set(sel_ids)
    disc_set = set(policy_result["discovery"]["discovered_ids"])
    gold_ids = list(task.get("gold_evidence_ids") or [])
    gold_set = set(gold_ids)
    expect_abstain = bool(task.get("expect_abstain"))
    family = str(task.get("family") or "")
    meta = task.get("metadata") or {}
    provisional_abstain = bool(policy_result.get("provisional_abstain"))

    # Build visible text strictly from selected_chunks (which already contain clipped text when clipped!)
    sel_chunks = list(pkt.get("selected_chunks") or [])
    visible_hay = "\n".join(
        f"{c.get('repo','')} {c.get('source','')} {c.get('revision','')} {c.get('section','')}\n{c.get('text','')}"
        for c in sel_chunks
    ).lower()

    # 1. Gold evidence recall (packed vs discovered!) & complete evidence-set recovery
    if expect_abstain:
        gold_recall: float | None = None
        disc_recall: float | None = None
        complete_recovery: float | None = None
        claim_support: float | None = None
    else:
        gold_recall = len(gold_set & sel_set) / max(1, len(gold_set))
        disc_recall = len(gold_set & disc_set) / max(1, len(gold_set))
        complete_recovery = 1.0 if (gold_set and gold_set.issubset(sel_set)) else 0.0
        # Claim-level CPU evidence support: every expected_fact must appear in visible text AND
        # at least one gold chunk must be present (or same-file non-superseded chunk carrying all facts)
        facts = [str(f) for f in (task.get("expected_facts") or [])]
        fact_hits = sum(1 for f in facts if f.lower() in visible_hay)
        fact_cov = fact_hits / max(1, len(facts)) if facts else 0.0
        # Evaluate claim support strictly on visible spans of gold chunks when present
        gold_visible_hay = "\n".join(
            f"{c.get('repo','')} {c.get('source','')} {c.get('revision','')} {c.get('section','')}\n{c.get('text','')}"
            for c in sel_chunks
            if str(c["id"]) in gold_set
        ).lower()
        gold_fact_cov = (
            sum(1 for f in facts if f.lower() in gold_visible_hay) / max(1, len(facts))
            if (facts and gold_visible_hay)
            else 0.0
        )
        # Claim support requires BOTH visible facts AND non-abstention (false abstention drops support to 0!)
        if provisional_abstain:
            claim_support = 0.0
        else:
            claim_support = round(0.6 * gold_fact_cov + 0.4 * (fact_cov if (gold_set & sel_set) else 0.0), 4)

    # 2. Irrelevant evidence density (fraction of packed chunks unrelated to gold source/repo)
    if expect_abstain:
        irrel_chunk_density = 1.0 if sel_chunks else 0.0
    else:
        gold_chunks_map = index.get_chunks(gold_ids) if gold_ids else {}
        gold_sources = {(g["repo"], g["source"]) for g in gold_chunks_map.values()}
        rel_cnt = sum(
            1 for c in sel_chunks
            if str(c["id"]) in gold_set or (c.get("repo"), c.get("source")) in gold_sources
        )
        irrel_chunk_density = round(1.0 - (rel_cnt / max(1, len(sel_chunks))), 4) if sel_chunks else 0.0

    # 3. Current-revision recovery (applicable to current_revision_recovery & superseded_claim & non-abstain tasks with superseded distractors)
    current_rev_recovery: float | None = None
    if family == "current_revision_recovery":
        stale_id = str(meta.get("stale_distractor_id") or "")
        has_curr = bool(gold_set & sel_set)
        only_stale = (stale_id in sel_set) and not has_curr
        current_rev_recovery = 1.0 if (has_curr and not only_stale and not provisional_abstain) else 0.0
    elif family == "superseded_claim":
        # Gold = [older, newer]; current revision is gold[1]
        newer_id = gold_ids[1] if len(gold_ids) >= 2 else ""
        current_rev_recovery = 1.0 if (newer_id and newer_id in sel_set and not provisional_abstain) else 0.0
    elif not expect_abstain and gold_ids:
        # Check if any selected chunk is superseded while active gold was missed
        has_gold = bool(gold_set & sel_set)
        current_rev_recovery = 1.0 if (has_gold and not provisional_abstain) else 0.0

    # 4. Counterevidence coverage (negative_result_recovery, contradictory_results, superseded_claim)
    counterevidence_cov: float | None = None
    if family in ("negative_result_recovery", "contradictory_results", "superseded_claim"):
        counterevidence_cov = round(len(gold_set & sel_set) / max(1, len(gold_set)), 4)

    # 5. Abstention calibration
    if expect_abstain:
        abstention_outcome = "true_abstain" if provisional_abstain else "missed_abstain"
        abstention_correct = 1.0 if provisional_abstain else 0.0
        false_abstain = 0.0
    else:
        abstention_outcome = "false_abstain" if provisional_abstain else "true_answer"
        abstention_correct = 0.0 if provisional_abstain else 1.0
        false_abstain = 1.0 if provisional_abstain else 0.0

    pack_info = policy_result["packing"]
    disc_info = policy_result["discovery"]

    # Combined CPU retrieval utility (used for dev/val selection & counterfactual regret!)
    # Explicitly balances evidence quality against token cost & false abstention.
    toks = float(pack_info["rendered_total_tokens"])
    tok_pen = 0.06 * (toks / 8192.0)
    search_pen = 0.005 * float(disc_info["search_ops"])
    if expect_abstain:
        quality_term = 1.0 if provisional_abstain else 0.0
    else:
        quality_term = (
            0.40 * (claim_support or 0.0)
            + 0.30 * (gold_recall or 0.0)
            + 0.20 * (complete_recovery or 0.0)
            + 0.10 * (current_rev_recovery or 0.0)
            - 0.25 * false_abstain
        )
    cpu_utility = round(quality_term - tok_pen - search_pen, 6)

    return {
        "task_id": str(task["task_id"]),
        "family": family,
        "research_root": str(task["research_root"]),
        "split": str(task["split"]),
        "expect_abstain": expect_abstain,
        "policy": str(policy_result["policy"]),
        "initial_budget_tokens": int(policy_result["initial_budget_tokens"]),
        "final_budget_tokens": int(policy_result["final_budget_tokens"]),
        "expansions": int(policy_result["expansions"]),
        "gold_evidence_recall": round(gold_recall, 4) if gold_recall is not None else None,
        "discovery_gold_recall": round(disc_recall, 4) if disc_recall is not None else None,
        "claim_level_evidence_support": round(claim_support, 4) if claim_support is not None else None,
        "complete_evidence_set_recovery": complete_recovery,
        "irrelevant_evidence_density": irrel_chunk_density,
        "current_revision_recovery": current_rev_recovery,
        "counterevidence_coverage": counterevidence_cov,
        "provisional_abstain": provisional_abstain,
        "abstention_outcome": abstention_outcome,
        "abstention_correct": abstention_correct,
        "false_abstain": false_abstain,
        "chunks_searched": int(disc_info["chunks_searched"]),
        "search_ops": int(disc_info["search_ops"]),
        "discovery_latency_ms": float(disc_info["discovery_latency_ms"]),
        "packing_latency_ms": float(pack_info["packing_latency_ms"]),
        "retrieval_latency_ms": float(policy_result["total_latency_ms"]),
        "rendered_prompt_tokens": int(pack_info["rendered_total_tokens"]),
        "fits_budget": bool(pack_info.get("fits_budget", True)),
        "selected_count": int(pack_info["selected_count"]),
        "context_replacement_count": int(pack_info["replacement_count"]),
        "evicted_count": int(pack_info["evicted_count"]),
        "skipped_oversized_count": int(pack_info["skipped_oversized_count"]),
        "clipped_count": int(pack_info["clipped_count"]),
        "exact_rendered_prefix_survival": float(pack_info["exact_prefix_survival_ratio"]),
        "cpu_utility": cpu_utility,
    }


# ---------------------------------------------------------------------------
# Aggregation (Per-Task & Root-Grouped) + Paired Root-Level Bootstrap CIs
# ---------------------------------------------------------------------------

def _mean_non_null(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None]
    return round(sum(clean) / len(clean), 4) if clean else None


def aggregate_cpu_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute both task-level and root-grouped aggregate metrics."""
    if not rows:
        return {"n_tasks": 0, "n_roots": 0}

    def _agg_slice(sub: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        ans_rows = [r for r in sub if not r["expect_abstain"]]
        abs_rows = [r for r in sub if r["expect_abstain"]]
        tp_abs = sum(1 for r in abs_rows if r["provisional_abstain"])
        fp_abs = sum(1 for r in ans_rows if r["provisional_abstain"])
        fn_abs = sum(1 for r in abs_rows if not r["provisional_abstain"])
        prec_abs = tp_abs / max(1, tp_abs + fp_abs) if (tp_abs + fp_abs) else (1.0 if not abs_rows else 0.0)
        rec_abs = tp_abs / max(1, tp_abs + fn_abs) if abs_rows else None
        f1_abs = (
            round(2 * prec_abs * rec_abs / max(1e-9, prec_abs + rec_abs), 4)
            if (rec_abs is not None and (prec_abs + rec_abs) > 0)
            else (0.0 if abs_rows else None)
        )
        return {
            "n_tasks": len(sub),
            "n_answerable": len(ans_rows),
            "n_unanswerable": len(abs_rows),
            "gold_evidence_recall": _mean_non_null([r["gold_evidence_recall"] for r in sub]),
            "discovery_gold_recall": _mean_non_null([r["discovery_gold_recall"] for r in sub]),
            "claim_level_evidence_support": _mean_non_null([r["claim_level_evidence_support"] for r in sub]),
            "complete_evidence_set_recovery": _mean_non_null([r["complete_evidence_set_recovery"] for r in sub]),
            "irrelevant_evidence_density": _mean_non_null([r["irrelevant_evidence_density"] for r in sub]),
            "current_revision_recovery": _mean_non_null([r["current_revision_recovery"] for r in sub]),
            "counterevidence_coverage": _mean_non_null([r["counterevidence_coverage"] for r in sub]),
            "abstention_true_positive_rate": round(rec_abs, 4) if rec_abs is not None else None,
            "false_abstention_rate_on_answerable": round(fp_abs / max(1, len(ans_rows)), 4) if ans_rows else None,
            "abstention_calibration_f1": f1_abs,
            "abstention_accuracy": _mean_non_null([r["abstention_correct"] for r in sub]),
            "mean_chunks_searched": _mean_non_null([r["chunks_searched"] for r in sub]),
            "mean_search_ops": _mean_non_null([r["search_ops"] for r in sub]),
            "mean_discovery_latency_ms": _mean_non_null([r["discovery_latency_ms"] for r in sub]),
            "mean_packing_latency_ms": _mean_non_null([r["packing_latency_ms"] for r in sub]),
            "mean_retrieval_latency_ms": _mean_non_null([r["retrieval_latency_ms"] for r in sub]),
            "mean_rendered_prompt_tokens": _mean_non_null([r["rendered_prompt_tokens"] for r in sub]),
            "mean_final_budget_tokens": _mean_non_null([r["final_budget_tokens"] for r in sub]),
            "mean_expansions": _mean_non_null([r["expansions"] for r in sub]),
            "mean_context_replacement_count": _mean_non_null([r["context_replacement_count"] for r in sub]),
            "mean_exact_rendered_prefix_survival": _mean_non_null([r["exact_rendered_prefix_survival"] for r in sub]),
            "mean_cpu_utility": _mean_non_null([r["cpu_utility"] for r in sub]),
            "budget_overflow_count": sum(1 for r in sub if not r["fits_budget"]),
        }

    per_task = _agg_slice(rows)

    # Root-grouped aggregates (each independent research root has equal weight!)
    by_root_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root_rows[str(r["research_root"])].append(r)

    per_root = {rt: _agg_slice(rlist) for rt, rlist in sorted(by_root_rows.items())}
    root_metric_keys = (
        "gold_evidence_recall",
        "discovery_gold_recall",
        "claim_level_evidence_support",
        "complete_evidence_set_recovery",
        "irrelevant_evidence_density",
        "current_revision_recovery",
        "counterevidence_coverage",
        "false_abstention_rate_on_answerable",
        "abstention_accuracy",
        "mean_chunks_searched",
        "mean_retrieval_latency_ms",
        "mean_rendered_prompt_tokens",
        "mean_context_replacement_count",
        "mean_exact_rendered_prefix_survival",
        "mean_cpu_utility",
    )
    root_grouped = {
        "n_roots": len(per_root),
        "roots": sorted(per_root.keys()),
        **{k: _mean_non_null([per_root[rt].get(k) for rt in per_root]) for k in root_metric_keys},
    }

    return {
        "metric_scope_warning": "CPU evidence-support & retrieval proxy ONLY — NOT generated-answer accuracy.",
        "n_tasks": len(rows),
        "n_roots": len(per_root),
        "per_task_aggregate": per_task,
        "root_grouped_aggregate": root_grouped,
        "by_root": per_root,
    }


def paired_root_bootstrap_ci(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    metric_key: str,
    *,
    n_boot: int = 2000,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Paired root-level bootstrap 95% CI for ``mean_root(A) - mean_root(B)``.

    Resamples whole independent ``research_root`` clusters with replacement so within-root
    correlation does not artificially shrink uncertainty intervals.
    """
    a_by_tid = {str(r["task_id"]): r for r in rows_a}
    b_by_tid = {str(r["task_id"]): r for r in rows_b}
    common_tids = sorted(set(a_by_tid) & set(b_by_tid))

    deltas_by_root: dict[str, list[float]] = defaultdict(list)
    vals_a_root: dict[str, list[float]] = defaultdict(list)
    vals_b_root: dict[str, list[float]] = defaultdict(list)

    for tid in common_tids:
        ra, rb = a_by_tid[tid], b_by_tid[tid]
        va, vb = ra.get(metric_key), rb.get(metric_key)
        if va is None or vb is None:
            continue
        rt = str(ra["research_root"])
        deltas_by_root[rt].append(float(va) - float(vb))
        vals_a_root[rt].append(float(va))
        vals_b_root[rt].append(float(vb))

    roots = sorted(deltas_by_root.keys())
    k = len(roots)
    if k == 0:
        return {"metric": metric_key, "n_roots": 0, "point_delta": None, "ci95_low": None, "ci95_high": None}

    root_deltas = [sum(deltas_by_root[rt]) / len(deltas_by_root[rt]) for rt in roots]
    root_a = [sum(vals_a_root[rt]) / len(vals_a_root[rt]) for rt in roots]
    root_b = [sum(vals_b_root[rt]) / len(vals_b_root[rt]) for rt in roots]

    point = sum(root_deltas) / k
    mean_a = sum(root_a) / k
    mean_b = sum(root_b) / k

    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        sample = [root_deltas[rng.randrange(k)] for _ in range(k)]
        boots.append(sum(sample) / k)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]

    roots_pos = sum(1 for d in root_deltas if d > 1e-6)
    roots_neg = sum(1 for d in root_deltas if d < -1e-6)
    roots_tie = k - roots_pos - roots_neg

    return {
        "metric": metric_key,
        "n_roots": k,
        "n_paired_tasks": sum(len(deltas_by_root[rt]) for rt in roots),
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "point_delta": round(point, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "roots_win_a": roots_pos,
        "roots_win_b": roots_neg,
        "roots_tie": roots_tie,
        "significant_positive": bool(lo > 0.0),
        "significant_negative": bool(hi < 0.0),
    }


def evaluate_policy_on_tasks(
    policy_name: str,
    retriever: HybridRetriever,
    counter: TokenCounter,
    tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    max_budget_tokens: int = 32768,
    cfg: ControllerConfig | None = None,
) -> dict[str, Any]:
    """Run one policy across tasks using strictly observable inputs (except offline_oracle)."""
    rows: list[dict[str, Any]] = []
    index = retriever.index
    for task in tasks:
        if policy_name == "offline_oracle":
            res = run_policy(
                policy_name,
                retriever,
                counter,
                str(task["query"]),
                budget_tokens=budget_tokens,
                max_budget_tokens=max_budget_tokens,
                cfg=cfg,
                oracle_gold_ids=list(task.get("gold_evidence_ids") or []),
            )
        else:
            obs = observable_task_input(task)
            res = run_policy(
                policy_name,
                retriever,
                counter,
                obs["query"],
                budget_tokens=budget_tokens,
                max_budget_tokens=max_budget_tokens,
                cfg=cfg,
            )
        rows.append(score_cpu_packet_against_task(task, res, index))

    agg = aggregate_cpu_rows(rows)
    return {
        "policy": policy_name,
        "budget_tokens": int(budget_tokens),
        "max_budget_tokens": int(max_budget_tokens),
        "aggregate": agg,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Section 7: Counterfactual 9-Action Routing Trajectories & Regret Targets
# ---------------------------------------------------------------------------

def evaluate_counterfactual_actions_for_task(
    task: Mapping[str, Any],
    retriever: HybridRetriever,
    counter: TokenCounter,
    *,
    base_budget: int = 8192,
    cfg: ControllerConfig | None = None,
) -> dict[str, Any]:
    """From ONE shared observable initial state on a dev task, evaluate all 9 legal actions.

    Exports ONLY sanitized features, observable gap counts, action outcomes, costs,
    utilities, regret, and action ranking — ZERO raw corpus text or raw query strings!
    """
    cfg = cfg or ControllerConfig()
    index = retriever.index
    obs = observable_task_input(task)
    query = obs["query"]
    known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]
    parsed_q = parse_observable_query(query, known_repos=known_repos)
    allow_hist = bool(parsed_q["wants_historical_comparison"])

    # Shared observable initial state (weighted hybrid at base_budget)
    t0 = time.perf_counter()
    init_hits = retriever.search(query, mode="hybrid" if retriever.dense is not None else "lexical", limit=36, include_superseded=True)
    init_pool = {str(h["id"]): dict(h) for h in init_hits}
    ordered0, util0, direct0 = select_marginal_utility_order(
        list(init_pool.values()),
        parsed_query=parsed_q,
        index=index,
        budget_tokens=base_budget,
        mandatory_ids=(),
        cfg=cfg,
    )
    _, prot0, _ = assign_retention_classes(ordered0[:24], mandatory_ids=(), direct_support_map=direct0, cfg=cfg)
    pkt0 = pack_context_packet_v2(
        ordered0,
        budget_tokens=base_budget,
        counter=counter,
        protected_ids=prot0,
        utilities=util0,
        user_query=query,
        allow_historical_pairs=allow_hist,
    )
    init_ms = (time.perf_counter() - t0) * 1000.0
    gaps0 = diagnose_query_gaps(parsed_q, pkt0["selected_chunks"], index)

    # Observable state feature vector (16-d, sanitized, compatible with DataGoblin/BPD/TRM/PocketGoblin!)
    state_features = {
        "base_budget_tokens": base_budget,
        "initial_rendered_tokens": pkt0["rendered_total_tokens"],
        "initial_selected_count": len(pkt0["selected_ids"]),
        "query_named_repos_count": len(parsed_q["named_repos"]),
        "query_file_paths_count": len(parsed_q["file_paths"]),
        "query_symbols_count": len(parsed_q["symbols"]),
        "query_distinctive_symbols_count": len(parsed_q["distinctive_symbols"]),
        "wants_measurement": int(parsed_q["wants_measurement"]),
        "wants_historical_comparison": int(parsed_q["wants_historical_comparison"]),
        "wants_counterevidence": int(parsed_q["wants_counterevidence"]),
        "wants_cross_repo": int(parsed_q["wants_cross_repo"]),
        "missing_symbols_count": len(gaps0["missing_symbols"]),
        "missing_repos_count": len(gaps0["missing_repos"]),
        "missing_files_count": len(gaps0["missing_files"]),
        "revision_gap_count": len(gaps0["revision_gap_ids"]),
        "dependency_gap_count": len(gaps0["dependency_gap_ids"]),
        "evidence_sufficiency_score": gaps0["evidence_sufficiency_score"],
        "distinctive_symbol_miss_ratio": gaps0["distinctive_symbol_miss_ratio"],
        "redundancy_ratio": gaps0["redundancy_ratio"],
    }

    def _eval_branch(
        action_name: str,
        pkt: dict[str, Any],
        pool_map: Mapping[str, Any],
        *,
        search_ops: int,
        expansions: int,
        final_budget: int,
        provisional_abstain: bool,
        rep_count: int,
        evict_count: int,
        prefix_surv: float,
        lat_ms: float,
    ) -> dict[str, Any]:
        pol_res = {
            "policy": f"cf:{action_name}",
            "initial_budget_tokens": base_budget,
            "final_budget_tokens": final_budget,
            "expansions": expansions,
            "provisional_abstain": provisional_abstain,
            "discovery": {
                "search_ops": search_ops,
                "chunks_searched": len(pool_map),
                "discovered_ids": sorted(pool_map.keys()),
                "discovery_latency_ms": round(lat_ms, 2),
            },
            "packing": {
                "packing_latency_ms": 0.0,
                "rendered_total_tokens": pkt["rendered_total_tokens"],
                "fits_budget": pkt["fits_budget"],
                "selected_count": len(pkt["selected_ids"]),
                "replacement_count": rep_count,
                "evicted_count": evict_count,
                "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
                "clipped_count": len(pkt.get("clipped_ids") or []),
                "exact_prefix_survival_ratio": prefix_surv,
            },
            "total_latency_ms": round(lat_ms, 2),
            "packet": pkt,
        }
        sc = score_cpu_packet_against_task(task, pol_res, index)
        return {
            "action": action_name,
            "gold_evidence_recall": sc["gold_evidence_recall"],
            "claim_level_evidence_support": sc["claim_level_evidence_support"],
            "complete_evidence_set_recovery": sc["complete_evidence_set_recovery"],
            "current_revision_recovery": sc["current_revision_recovery"],
            "counterevidence_coverage": sc["counterevidence_coverage"],
            "abstention_outcome": sc["abstention_outcome"],
            "rendered_prompt_tokens": sc["rendered_prompt_tokens"],
            "chunks_searched": sc["chunks_searched"],
            "search_ops": sc["search_ops"],
            "replacement_count": sc["context_replacement_count"],
            "exact_rendered_prefix_survival": sc["exact_rendered_prefix_survival"],
            "latency_ms": sc["retrieval_latency_ms"],
            "cpu_utility": sc["cpu_utility"],
        }

    def _replace_with(new_chunks: list[dict[str, Any]], pool_copy: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], int, int, float]:
        if not new_chunks:
            return pkt0, 0, 0, 1.0
        max_ret = max((float(c.get("retrieval_score", 0.0)) for c in pool_copy.values()), default=1.0)
        u_copy = dict(util0)
        for nc in new_chunks:
            sc_m = score_candidate_marginal_utility(
                nc, parsed_query=parsed_q, already_selected=pkt0["selected_chunks"], gaps=gaps0, max_ret_score=max_ret, cfg=cfg
            )
            u_copy[str(nc["id"])] = sc_m["utility"]
        rep = replace_low_value_evidence(
            pkt0, new_chunks, utilities=u_copy, budget_tokens=base_budget, counter=counter,
            user_query=query, min_gain_margin=0.0, allow_historical_pairs=allow_hist,
        )
        return rep["packet"], rep["replacement_count"], len(rep["evicted_ids"]), rep["prefix_survival_ratio"]

    action_outcomes: list[dict[str, Any]] = []

    # 1. stop
    action_outcomes.append(
        _eval_branch("stop", pkt0, init_pool, search_ops=1, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=0, evict_count=0, prefix_surv=1.0, lat_ms=init_ms)
    )

    # 2. search_again (broader lexical + dense search, fixed budget replace)
    ta = time.perf_counter()
    p2 = dict(init_pool)
    more_hits = retriever.search_lexical(query, limit=64, include_superseded=True)
    new2 = [h for h in more_hits if str(h["id"]) not in p2]
    for h in new2:
        p2[str(h["id"])] = dict(h)
    pkt2, rc2, ec2, ps2 = _replace_with(new2, p2)
    action_outcomes.append(
        _eval_branch("search_again", pkt2, p2, search_ops=2, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc2, evict_count=ec2, prefix_surv=ps2,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 3. reformulate_query (symbol + file path + missing repo focused search)
    ta = time.perf_counter()
    p3 = dict(init_pool)
    ref_terms = parsed_q["symbols"][:5] + parsed_q["named_repos"][:2] + [Path(fp).stem for fp in parsed_q["file_paths"][:2]]
    ref_q = " ".join(ref_terms) if ref_terms else " ".join(parsed_q["terms"][:6])
    ref_hits = retriever.search_lexical(ref_q, limit=32, include_superseded=True)
    new3 = [h for h in ref_hits if str(h["id"]) not in p3]
    for h in new3:
        p3[str(h["id"])] = dict(h)
    pkt3, rc3, ec3, ps3 = _replace_with(new3, p3)
    action_outcomes.append(
        _eval_branch("reformulate_query", pkt3, p3, search_ops=2, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc3, evict_count=ec3, prefix_surv=ps3,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 4. traverse_relevant_dependency
    ta = time.perf_counter()
    p4 = dict(init_pool)
    dep_ids = [d for d in gaps0["dependency_gap_ids"] if d not in p4]
    if not dep_ids and gaps0["relevant_selected_ids"]:
        exp4 = retriever.expand_graph(gaps0["relevant_selected_ids"][:4], max_hops=1, edge_types=["depends_on", "implements", "reproduces", "benchmarks"], max_nodes=12)
        new4 = [c for c in exp4["neighbor_chunks"] if str(c["id"]) not in p4]
    else:
        new4 = list(index.get_chunks(dep_ids[:12]).values())
    for h in new4:
        p4[str(h["id"])] = dict(h)
    pkt4, rc4, ec4, ps4 = _replace_with(new4, p4)
    action_outcomes.append(
        _eval_branch("traverse_relevant_dependency", pkt4, p4, search_ops=2, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc4, evict_count=ec4, prefix_surv=ps4,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 5. retrieve_current_revision
    ta = time.perf_counter()
    p5 = dict(init_pool)
    rev_ids = [r for r in gaps0["revision_gap_ids"] if r not in p5]
    new5 = list(index.get_chunks(rev_ids[:12]).values()) if rev_ids else []
    for h in new5:
        p5[str(h["id"])] = dict(h)
    pkt5, rc5, ec5, ps5 = _replace_with(new5, p5)
    action_outcomes.append(
        _eval_branch("retrieve_current_revision", pkt5, p5, search_ops=2, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc5, evict_count=ec5, prefix_surv=ps5,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 6. retrieve_counterevidence
    ta = time.perf_counter()
    p6 = dict(init_pool)
    ce6 = retriever.get_counterevidence(query=ref_q, limit=12).get("counterevidence") or []
    new6 = [c for c in ce6 if str(c["id"]) not in p6]
    for h in new6:
        p6[str(h["id"])] = dict(h)
    pkt6, rc6, ec6, ps6 = _replace_with(new6, p6)
    action_outcomes.append(
        _eval_branch("retrieve_counterevidence", pkt6, p6, search_ops=2, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc6, evict_count=ec6, prefix_surv=ps6,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 7. evict_and_replace (full targeted follow-up discovery + fixed-budget eviction/replacement)
    ta = time.perf_counter()
    p7 = dict(init_pool)
    new7, _, ops7 = targeted_followup_search(retriever, parsed_q, gaps0, p7, cfg=cfg, remaining_ops=4)
    pkt7, rc7, ec7, ps7 = _replace_with(new7, p7)
    action_outcomes.append(
        _eval_branch("evict_and_replace", pkt7, p7, search_ops=1 + ops7, expansions=0, final_budget=base_budget,
                     provisional_abstain=False, rep_count=rc7, evict_count=ec7, prefix_surv=ps7,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 8. expand_working_context (step up to next budget tier, e.g. 8K -> 16K)
    ta = time.perf_counter()
    next_b = next_budget_tier(base_budget, max_budget=32768) or (base_budget * 2)
    p8 = dict(init_pool)
    exp_hits = retriever.search(query, mode="graph" if retriever.dense is not None else "lexical", limit=72, include_superseded=True)
    for h in exp_hits:
        p8.setdefault(str(h["id"]), dict(h))
    ord8, u8, _ = select_marginal_utility_order(
        list(p8.values()), parsed_query=parsed_q, index=index, budget_tokens=next_b, mandatory_ids=prot0, cfg=cfg
    )
    pkt8 = pack_context_packet_v2(
        ord8, budget_tokens=next_b, counter=counter, protected_ids=prot0, utilities=u8,
        user_query=query, allow_historical_pairs=allow_hist,
    )
    _, ps8 = longest_common_prefix_tokens(counter.encode(pkt0["full_prefix_text"]), counter.encode(pkt8["full_prefix_text"]))
    action_outcomes.append(
        _eval_branch("expand_working_context", pkt8, p8, search_ops=2, expansions=1, final_budget=next_b,
                     provisional_abstain=False, rep_count=0, evict_count=0, prefix_surv=ps8,
                     lat_ms=init_ms + (time.perf_counter() - ta) * 1000.0)
    )

    # 9. provisionally_abstain
    action_outcomes.append(
        _eval_branch("provisionally_abstain", pkt0, init_pool, search_ops=1, expansions=0, final_budget=base_budget,
                     provisional_abstain=True, rep_count=0, evict_count=0, prefix_surv=1.0, lat_ms=init_ms)
    )

    # Compute offline action ranking & regret vs best legal action
    best_u = max(a["cpu_utility"] for a in action_outcomes)
    ranked = sorted(action_outcomes, key=lambda a: (-a["cpu_utility"], a["rendered_prompt_tokens"], a["action"]))
    rank_of = {a["action"]: i + 1 for i, a in enumerate(ranked)}
    for a in action_outcomes:
        a["regret"] = round(best_u - a["cpu_utility"], 6)
        a["rank"] = rank_of[a["action"]]

    return {
        "schema": "pockettl0n.counterfactual_routing_trajectory.v1",
        "task_id": str(task["task_id"]),
        "research_root": str(task["research_root"]),
        "split": str(task["split"]),
        "family": str(task["family"]),
        "expect_abstain": bool(task["expect_abstain"]),
        "snapshot": index.snapshot,
        "observable_state": state_features,
        "best_action": ranked[0]["action"],
        "best_utility": round(best_u, 6),
        "stop_regret": next(a["regret"] for a in action_outcomes if a["action"] == "stop"),
        "expand_regret": next(a["regret"] for a in action_outcomes if a["action"] == "expand_working_context"),
        "actions": action_outcomes,
    }


def export_counterfactual_bundle(
    dev_tasks: Sequence[Mapping[str, Any]],
    retriever: HybridRetriever,
    counter: TokenCounter,
    out_dir: Path,
    *,
    base_budget: int = 8192,
    cfg: ControllerConfig | None = None,
) -> dict[str, Any]:
    """Generate sanitized counterfactual routing trajectories (dev split ONLY) & compatible manifests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Enforce zero leakage: NEVER export val or test tasks into training trajectories!
    safe_dev = [t for t in dev_tasks if str(t.get("split")) == "dev"]
    trajs = [
        evaluate_counterfactual_actions_for_task(t, retriever, counter, base_budget=base_budget, cfg=cfg)
        for t in safe_dev
    ]

    traj_path = out_dir / "counterfactual_dev_trajectories.jsonl"
    traj_text = "\n".join(wire(tr) for tr in trajs) + ("\n" if trajs else "")
    traj_path.write_text(traj_text, encoding="utf-8", newline="\n")
    traj_sha = hashlib.sha256(traj_path.read_bytes()).hexdigest()

    best_action_dist = dict(sorted(Counter(tr["best_action"] for tr in trajs).items()))
    mean_regret_by_action: dict[str, float] = {}
    for act in COUNTERFACTUAL_ACTIONS:
        regs = [a["regret"] for tr in trajs for a in tr["actions"] if a["action"] == act]
        mean_regret_by_action[act] = round(sum(regs) / max(1, len(regs)), 6)

    manifest = {
        "schema": "pockettl0n.counterfactual_routing_manifest.v1",
        "snapshot": retriever.index.snapshot,
        "split_exported": "dev_only",
        "val_or_test_exported": False,
        "raw_corpus_text_included": False,
        "raw_queries_included": False,
        "training_executed": False,
        "base_budget_tokens": base_budget,
        "trajectory_count": len(trajs),
        "dev_roots": sorted({tr["research_root"] for tr in trajs}),
        "action_space": list(COUNTERFACTUAL_ACTIONS),
        "best_action_counts": best_action_dist,
        "mean_regret_by_action": mean_regret_by_action,
        "trajectories_file": traj_path.name,
        "trajectories_sha256": traj_sha,
        "compatible_consumers": [
            {"target": "DataGoblin", "contract": "DataCorpusHandoff.v1", "schema_version": "1.0", "evaluation_items_exported_to_training": False},
            {"target": "BPD", "contract": "bpd.context_controller.v1", "feature_count": 19, "action_count": len(COUNTERFACTUAL_ACTIONS)},
            {"target": "TRM", "contract": "trm.routing_regret_ranking.v1", "loss": "listwise_regret_weighted"},
            {"target": "PocketGoblin", "contract": "mcp02.action_ranking.v1", "compatible_with": "PocketGoblinPolicyAdapter"},
        ],
    }
    man_path = out_dir / "counterfactual_routing_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"manifest": manifest, "trajectories": trajs, "manifest_path": str(man_path), "trajectories_path": str(traj_path)}


# ---------------------------------------------------------------------------
# Section 9: Transparent Compute Decision Gate
# ---------------------------------------------------------------------------

def compute_ptl03r_verdict(
    *,
    confirmation_n_roots: int,
    gym_leakage_passed: bool,
    premise_defect_rate: float,
    best_adaptive_policy: str,
    best_fixed_policy: str,
    adaptive_vs_matched_fixed_ci: Mapping[str, Any],
    best_fixed_vs_baseline_ci: Mapping[str, Any],
    adaptive_false_abstain_rate: float,
    fixed_false_abstain_rate: float,
    adaptive_token_ratio_vs_matched: float,
) -> dict[str, Any]:
    """Emit one of the 5 formal PTL-03R compute decision verdicts strictly from frozen confirmation results."""
    reasons: list[str] = []

    if (not gym_leakage_passed) or premise_defect_rate > 0.05:
        verdict = "TASK_GYM_REDESIGN"
        reasons.append(f"gym_leakage_passed={gym_leakage_passed}, premise_defect_rate={premise_defect_rate:.4f}")
    elif confirmation_n_roots < 5:
        verdict = "INSUFFICIENT_INDEPENDENT_ROOTS"
        reasons.append(f"Only {confirmation_n_roots} independent confirmation roots (<5 minimum for root-level bootstrap CIs).")
    else:
        ad_delta = float(adaptive_vs_matched_fixed_ci.get("point_delta") or 0.0)
        ad_lo = float(adaptive_vs_matched_fixed_ci.get("ci95_low") or 0.0)
        fx_delta = float(best_fixed_vs_baseline_ci.get("point_delta") or 0.0)
        fx_lo = float(best_fixed_vs_baseline_ci.get("ci95_low") or 0.0)

        # Does adaptive beat its matched-token fixed control meaningfully without regression risk?
        adaptive_wins_cleanly = (
            ad_delta >= 0.03
            and ad_lo >= -0.01
            and adaptive_false_abstain_rate <= 0.10
            and adaptive_token_ratio_vs_matched <= 1.15
        )
        # Or does a repaired fixed-budget policy (e.g., fixed_budget_replacement / marginal_utility_diversity)
        # clearly beat the baseline fixed_graph/fixed_lexical AND match/beat adaptive?
        fixed_beats_baseline_cleanly = (
            fx_delta >= 0.04
            and fx_lo > 0.0
            and fixed_false_abstain_rate <= 0.10
        )

        if adaptive_wins_cleanly:
            verdict = "READY_FOR_MATCHED_GPU_PILOT"
            reasons.append(
                f"{best_adaptive_policy} beat matched-budget {best_fixed_policy} by +{ad_delta:.4f} "
                f"(95% root CI [{ad_lo:.4f}, {adaptive_vs_matched_fixed_ci.get('ci95_high'):.4f}]) "
                f"at token ratio {adaptive_token_ratio_vs_matched:.3f}x with false_abstain={adaptive_false_abstain_rate:.4f}."
            )
        elif ad_delta <= 0.015 and fixed_beats_baseline_cleanly:
            verdict = "FIXED_BUDGET_BASELINE_WINS"
            reasons.append(
                f"Fixed-budget {best_fixed_policy} matched or beat adaptive {best_adaptive_policy} "
                f"(adaptive minus matched fixed = {ad_delta:+.4f}, 95% CI [{ad_lo:.4f}, {adaptive_vs_matched_fixed_ci.get('ci95_high'):.4f}]) "
                f"while improving over legacy fixed baseline by +{fx_delta:.4f} (95% CI [{fx_lo:.4f}, {best_fixed_vs_baseline_ci.get('ci95_high'):.4f}]). "
                f"Adopt {best_fixed_policy} as default; preserve adaptive failure results."
            )
        elif ad_delta <= 0.015 and not fixed_beats_baseline_cleanly:
            verdict = "FIXED_BUDGET_BASELINE_WINS" if fx_delta >= 0.0 else "RETRIEVAL_POLICY_REDESIGN"
            reasons.append(
                f"Adaptive {best_adaptive_policy} failed to beat matched-token fixed {best_fixed_policy} "
                f"(delta={ad_delta:+.4f}, 95% CI [{ad_lo:.4f}, {adaptive_vs_matched_fixed_ci.get('ci95_high'):.4f}]); "
                f"repaired fixed vs legacy baseline delta={fx_delta:+.4f}."
            )
        else:
            verdict = "RETRIEVAL_POLICY_REDESIGN"
            reasons.append(
                f"Adaptive delta ({ad_delta:+.4f}, 95% CI [{ad_lo:.4f}, {adaptive_vs_matched_fixed_ci.get('ci95_high'):.4f}]) "
                f"or false_abstain ({adaptive_false_abstain_rate:.4f}) did not clear the GPU pilot readiness bar."
            )

    assert verdict in VERDICT_ENUM
    return {
        "verdict": verdict,
        "recommended_default_policy": best_fixed_policy if verdict == "FIXED_BUDGET_BASELINE_WINS" else best_adaptive_policy,
        "launch_gpu_pilot": verdict == "READY_FOR_MATCHED_GPU_PILOT",
        "confirmation_n_roots": confirmation_n_roots,
        "reasons": reasons,
    }
