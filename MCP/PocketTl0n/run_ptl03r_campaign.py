"""PTL-03R End-to-End CPU Campaign Runner (Zero GPU Inference, Zero Training).

Executes the full PTL-03R experimental protocol strictly on CPU:
  1. Reproduces baseline PTL-02 discrepancies on legacy corpus/gym (if provided).
  2. Builds, premise-audits, and freezes the versioned PTL-03R v2 gym (zero split leakage).
  3. Fits/selects ControllerConfig strictly on dev -> val roots, then freezes before test.
  4. Maps the 2K..32K retrieval Pareto frontier across all 9 policies on frozen confirmation
     roots, plus fixed-budget controls matched to adaptive aggregate token expenditure and
     paired root-level bootstrap 95% CIs (B=2000).
  5. Runs a historical comparison on the untouched 160-task PTL-02 gym (and 18 live-audited IDs).
  6. Exports sanitized 9-action counterfactual routing trajectories on dev roots only.
  7. CPU-tests the matched GPU pilot harness v2 (cold/warm cache, Latin-square schedule,
     100K genuine-relevant vs distractor-padded arms) via deterministic mock transport.
  8. Emits the formal compute decision verdict strictly from frozen confirmation results.

All files written to ``--out-dir`` are strictly sanitized (zero raw queries, zero raw
corpus text, zero local filesystem paths, LF line endings) and safe to commit to Git.
Private artifacts (full v2 task text, full dry-run prompts) are written only to
``--private-out-dir`` outside Git.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .controller import AdaptiveContextController, pack_context_packet
from .gpu_harness_v2 import (
    GpuHarnessConfig,
    build_100k_packet_arms,
    run_matched_gpu_pilot,
)
from .gym_v2 import audit_task_premise, build_research_gym_v2, observable_task_input
from .pareto_eval import (
    aggregate_cpu_rows,
    compute_ptl03r_verdict,
    evaluate_policy_on_tasks,
    export_counterfactual_bundle,
    paired_root_bootstrap_ci,
)
from .policies import ControllerConfig, POLICY_NAMES, PTL03R_BUDGET_LADDER, run_policy
from .retrieval import DenseIndex, HybridRetriever
from .store import ResearchIndex, wire
from .tokenizer import load_bonsai_tokenizer


def _write_json_lf(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sanitize_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only non-sensitive IDs, labels, and numeric metrics (zero text)."""
    allowed = (
        "task_id",
        "family",
        "research_root",
        "split",
        "expect_abstain",
        "policy",
        "initial_budget_tokens",
        "final_budget_tokens",
        "expansions",
        "gold_evidence_recall",
        "discovery_gold_recall",
        "claim_level_evidence_support",
        "complete_evidence_set_recovery",
        "irrelevant_evidence_density",
        "current_revision_recovery",
        "counterevidence_coverage",
        "provisional_abstain",
        "abstention_outcome",
        "abstention_correct",
        "false_abstain",
        "chunks_searched",
        "search_ops",
        "discovery_latency_ms",
        "packing_latency_ms",
        "retrieval_latency_ms",
        "rendered_prompt_tokens",
        "fits_budget",
        "selected_count",
        "context_replacement_count",
        "evicted_count",
        "skipped_oversized_count",
        "clipped_count",
        "exact_rendered_prefix_survival",
        "cpu_utility",
    )
    return {k: row.get(k) for k in allowed}


def _candidate_configs() -> dict[str, ControllerConfig]:
    """Principled ControllerConfig grid evaluated strictly on dev/val before freezing."""
    return {
        "c0_default": ControllerConfig(),
        "c1_lex_heavy": ControllerConfig(
            lexical_rrf_weight=1.75,
            dense_rrf_weight=0.55,
            expand_sufficiency_threshold=0.70,
            expand_min_marginal_gain=0.14,
            abstain_missing_symbol_ratio=0.80,
        ),
        "c2_conservative_expand": ControllerConfig(
            lexical_rrf_weight=1.50,
            dense_rrf_weight=0.65,
            max_search_ops=7,
            expand_sufficiency_threshold=0.58,
            expand_min_marginal_gain=0.18,
            abstain_missing_symbol_ratio=0.80,
        ),
        "c3_deep_search_tight_pack": ControllerConfig(
            lexical_rrf_weight=1.60,
            dense_rrf_weight=0.60,
            initial_fetch_limit=48,
            max_search_ops=8,
            max_search_rounds=3,
            token_cost_alpha=0.45,
            min_replace_gain=0.02,
            expand_sufficiency_threshold=0.62,
            expand_min_marginal_gain=0.16,
            abstain_missing_symbol_ratio=0.80,
        ),
        "c4_strict_abstain": ControllerConfig(
            lexical_rrf_weight=1.45,
            dense_rrf_weight=0.65,
            expand_sufficiency_threshold=0.68,
            expand_min_marginal_gain=0.14,
            abstain_sufficiency_threshold=0.14,
            abstain_missing_symbol_ratio=0.85,
            abstain_top_lexical_floor=0.45,
        ),
        "c5_proactive_expand": ControllerConfig(
            lexical_rrf_weight=1.40,
            dense_rrf_weight=0.70,
            max_search_ops=6,
            expand_sufficiency_threshold=0.80,
            expand_min_marginal_gain=0.10,
            abstain_missing_symbol_ratio=0.78,
        ),
        "c6_compact_diversity": ControllerConfig(
            lexical_rrf_weight=1.65,
            dense_rrf_weight=0.55,
            token_cost_alpha=0.55,
            redundancy_penalty=0.55,
            min_replace_gain=0.015,
            expand_sufficiency_threshold=0.65,
            expand_min_marginal_gain=0.15,
            abstain_missing_symbol_ratio=0.80,
        ),
    }


def _reproduce_legacy_baseline(
    legacy_db: Path,
    legacy_dense_dir: Path | None,
    legacy_tasks_path: Path,
    live_results_path: Path | None,
    counter: Any,
    frozen_cfg: ControllerConfig,
) -> dict[str, Any]:
    """Reproduce PTL-02 baseline discrepancies & run historical 160-task + 18-live comparison."""
    idx = ResearchIndex(legacy_db)
    dense = DenseIndex(legacy_dense_dir, cache_queries=True) if (legacy_dense_dir and legacy_dense_dir.exists()) else None
    ret = HybridRetriever(idx, dense=dense, cache_searches=True)
    try:
        frozen_doc = json.loads(legacy_tasks_path.read_text(encoding="utf-8"))
        tasks_160 = list(frozen_doc["tasks"])
        live_ids: list[str] = []
        if live_results_path and live_results_path.exists():
            live_doc = json.loads(live_results_path.read_text(encoding="utf-8"))
            seen: set[str] = set()
            # Support audit_regrade_summary.json ("regraded_rows"), live_bonsai_results.json ("sample_rows_per_strategy"), or flat "rows"
            cand_rows: list[Any] = list(
                live_doc.get("rows")
                or live_doc.get("regraded_rows")
                or live_doc.get("sanitized_per_row_scores")
                or []
            )
            for srows in (live_doc.get("sample_rows_per_strategy") or {}).values():
                if isinstance(srows, list):
                    cand_rows.extend(srows)
            for r in cand_rows:
                if isinstance(r, dict):
                    tid = str(r.get("task_id") or "")
                    if tid and tid not in seen:
                        seen.add(tid)
                        live_ids.append(tid)
        tasks_18 = [t for t in tasks_160 if t["task_id"] in set(live_ids)]

        # 1. Exact reproduction of adaptive_v1 on the 18 live-audited tasks + legacy break waste
        repro_18: dict[str, Any] = {}
        if tasks_18:
            ctrl = AdaptiveContextController(ret, counter)
            trig_counts: Counter[str] = Counter()
            toks_18: list[int] = []
            recalls_18: list[float] = []
            for t in tasks_18:
                alloc = ctrl.allocate(t["query"], initial_budget=8192, max_budget=32768, mode="graph", max_expansions=2)
                for d in alloc["decisions"]:
                    if d.get("expanded"):
                        for r in d.get("reasons") or []:
                            trig_counts[str(r)] += 1
                toks_18.append(int(alloc["packet"]["full_prefix_tokens"]))
                gold = set(t.get("gold_evidence_ids") or [])
                sel = set(alloc["packet"]["selected_ids"])
                if gold:
                    recalls_18.append(len(gold & sel) / len(gold))

            # Quantify legacy break-on-oversized token waste across 2K, 4K, 8K
            break_waste: dict[str, Any] = {}
            for b in (2048, 4096, 8192):
                wasted_tasks = 0
                wasted_toks: list[int] = []
                for t in tasks_18:
                    hits = ret.search(t["query"], mode="graph", limit=40, include_superseded=True)
                    pkt_old = pack_context_packet(hits, pinned_ids=[], budget_tokens=b, counter=counter)
                    used = int(pkt_old["full_prefix_tokens"])
                    rem = max(0, b - used)
                    # Check if any skipped candidate could actually have fit inside remaining tokens
                    sel_set = set(pkt_old["selected_ids"])
                    fit_any = any(
                        str(h["id"]) not in sel_set and (int(h.get("bonsai_tokens") or 0) + 40) <= rem
                        for h in hits
                    )
                    if fit_any:
                        wasted_tasks += 1
                        wasted_toks.append(rem)
                break_waste[str(b)] = {
                    "tasks_with_premature_break": wasted_tasks,
                    "n_tasks": len(tasks_18),
                    "mean_stranded_tokens_on_affected": round(sum(wasted_toks) / max(1, len(wasted_toks)), 1),
                }

            repro_18 = {
                "n_tasks": len(tasks_18),
                "adaptive_v1_mean_prefix_tokens": round(sum(toks_18) / len(toks_18), 2),
                "adaptive_v1_mean_gold_recall": round(sum(recalls_18) / max(1, len(recalls_18)), 4),
                "adaptive_v1_expansion_triggers": dict(sorted(trig_counts.items())),
                "legacy_packer_break_waste": break_waste,
            }

        # 2. Historical 160-task comparison across key policies at 8K
        hist_policies = (
            "fixed_lexical",
            "fixed_hybrid",
            "fixed_graph",
            "adaptive_v1",
            "repaired_trigger_only",
            "fixed_budget_replacement",
            "search_before_expand",
            "marginal_utility_diversity",
        )
        hist_8k: dict[str, Any] = {}
        for pol in hist_policies:
            ev = evaluate_policy_on_tasks(pol, ret, counter, tasks_160, budget_tokens=8192, max_budget_tokens=32768, cfg=frozen_cfg)
            hist_8k[pol] = {
                "per_task": ev["aggregate"]["per_task_aggregate"],
                "root_grouped": ev["aggregate"]["root_grouped_aggregate"],
            }

        # Also evaluate matched-budget fixed controls on historical 160 tasks at search_before_expand's 8K tokens
        sbe_hist_tok = int(round(hist_8k["search_before_expand"]["per_task"]["mean_rendered_prompt_tokens"] or 8192))
        hist_matched: dict[str, Any] = {"matched_budget_tokens": sbe_hist_tok}
        for pol in ("fixed_lexical", "fixed_graph", "fixed_budget_replacement", "marginal_utility_diversity"):
            ev = evaluate_policy_on_tasks(pol, ret, counter, tasks_160, budget_tokens=sbe_hist_tok, max_budget_tokens=sbe_hist_tok, cfg=frozen_cfg)
            hist_matched[pol] = {
                "per_task": ev["aggregate"]["per_task_aggregate"],
                "root_grouped": ev["aggregate"]["root_grouped_aggregate"],
            }

        # 3. 18-live-task comparison across policies at 8K
        live_18_comp: dict[str, Any] = {}
        if tasks_18:
            for pol in hist_policies:
                ev = evaluate_policy_on_tasks(pol, ret, counter, tasks_18, budget_tokens=8192, max_budget_tokens=32768, cfg=frozen_cfg)
                live_18_comp[pol] = ev["aggregate"]["per_task_aggregate"]

        return {
            "schema": "pockettl0n.ptl03r_historical_160_comparison.v1",
            "legacy_snapshot": idx.snapshot,
            "legacy_tasks_commitment_hash": frozen_doc.get("commitment_hash"),
            "legacy_total_tasks": len(tasks_160),
            "baseline_18_reproduction": repro_18,
            "historical_160_at_8k": hist_8k,
            "historical_160_matched_to_sbe": hist_matched,
            "live_18_at_8k": live_18_comp,
        }
    finally:
        idx.close()


def _run_uncached_latency_probe(
    db_path: Path,
    dense_dir: Path | None,
    counter: Any,
    sample_tasks: Sequence[Mapping[str, Any]],
    cfg: ControllerConfig,
) -> dict[str, Any]:
    """Measure honest single-pass uncached CPU retrieval latencies (no query embedding cache)."""
    idx = ResearchIndex(db_path)
    dense = DenseIndex(dense_dir, cache_queries=False) if (dense_dir and dense_dir.exists()) else None
    ret = HybridRetriever(idx, dense=dense)
    try:
        probe_tasks = list(sample_tasks[:20])
        out: dict[str, Any] = {"n_queries": len(probe_tasks), "cache_queries": False, "policies": {}}
        for pol in ("fixed_lexical", "fixed_hybrid", "fixed_graph", "fixed_budget_replacement", "search_before_expand", "marginal_utility_diversity"):
            lats: list[float] = []
            disc_lats: list[float] = []
            pack_lats: list[float] = []
            for t in probe_tasks:
                obs = observable_task_input(t)
                res = run_policy(pol, ret, counter, obs["query"], budget_tokens=8192, max_budget_tokens=32768, cfg=cfg)
                lats.append(float(res["total_latency_ms"]))
                disc_lats.append(float(res["discovery"]["discovery_latency_ms"]))
                pack_lats.append(float(res["packing"]["packing_latency_ms"]))
            lats_s = sorted(lats)
            out["policies"][pol] = {
                "mean_total_ms": round(sum(lats) / max(1, len(lats)), 2),
                "p50_total_ms": round(lats_s[len(lats_s) // 2], 2) if lats_s else 0.0,
                "p95_total_ms": round(lats_s[min(len(lats_s) - 1, int(0.95 * len(lats_s)))], 2) if lats_s else 0.0,
                "mean_discovery_ms": round(sum(disc_lats) / max(1, len(disc_lats)), 2),
                "mean_packing_ms": round(sum(pack_lats) / max(1, len(pack_lats)), 2),
            }
        return out
    finally:
        idx.close()


def _run_gpu_harness_cpu_dryrun(
    retriever: HybridRetriever,
    counter: Any,
    test_tasks: Sequence[Mapping[str, Any]],
    cfg: ControllerConfig,
    private_out_dir: Path,
) -> dict[str, Any]:
    """CPU-only dry-run of gpu_harness_v2 verifying all Section 8 invariants without GPU calls."""
    import re as _re

    sample = [t for t in test_tasks if not t.get("expect_abstain")][:5]
    abstain_sample = [t for t in test_tasks if t.get("expect_abstain")][:1]
    dry_tasks = sample + abstain_sample

    def _mock_inference(messages: list[dict[str, str]], max_tokens: int, temperature: float, cache_mode: str) -> dict[str, Any]:
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        m_id = _re.search(r'id="([0-9a-f]{64})"', prompt_text)
        cid = m_id.group(1) if m_id else "0" * 64
        content = f"DRY_RUN_MOCK_ANSWER grounded in [chunk_id:{cid}]."
        return {
            "content": content,
            "prompt_tokens": counter.count(prompt_text),
            "completion_tokens": counter.count(content),
            "finish_reason": "stop",
            "ttft_ms": 0.0,
            "total_ms": 0.0,
            "cache_reused_tokens": 0 if cache_mode == "cold_cache" else 128,
        }

    def _mock_uncontended_telemetry() -> dict[str, Any]:
        return {"vram_used_mib": 8650, "external_vram_mib": 0, "external_compute_processes": 0}

    policies = ("fixed_lexical", "fixed_graph", "fixed_budget_replacement", "search_before_expand")
    cold_cfg = GpuHarnessConfig(
        strategies=policies,
        base_budget_tokens=8192,
        max_adaptive_budget_tokens=32768,
        output_reserve_tokens=512,
        uniform_format_reserve_tokens=768,
        cache_mode="cold_cache",
        include_matched_fixed_control=True,
        include_100k_arms=False,
        seed=20261210,
    )
    warm_cfg = GpuHarnessConfig(
        strategies=policies,
        base_budget_tokens=8192,
        max_adaptive_budget_tokens=32768,
        output_reserve_tokens=512,
        uniform_format_reserve_tokens=768,
        cache_mode="warm_cache",
        include_matched_fixed_control=True,
        include_100k_arms=False,
        seed=20261210,
    )
    cold_res = run_matched_gpu_pilot(
        retriever,
        counter,
        dry_tasks,
        harness_cfg=cold_cfg,
        controller_cfg=cfg,
        inference_fn=_mock_inference,
        telemetry_fn=_mock_uncontended_telemetry,
        private_out_dir=private_out_dir,
    )
    warm_res = run_matched_gpu_pilot(
        retriever,
        counter,
        dry_tasks,
        harness_cfg=warm_cfg,
        controller_cfg=cfg,
        inference_fn=_mock_inference,
        telemetry_fn=_mock_uncontended_telemetry,
        private_out_dir=private_out_dir,
    )

    # Verify 100K genuine-relevant vs distractor-padded arms on first confirmation task
    arm_100k_summary: dict[str, Any] = {}
    if dry_tasks:
        arms = build_100k_packet_arms(
            retriever,
            counter,
            dry_tasks[0]["query"],
            target_tokens=32768,  # CPU dry-run verification at 32K cap (same builder scales to 100K on GPU)
        )
        g_arm = arms["genuine_relevant_100k"]
        d_arm = arms["distractor_padded_100k"]
        arm_100k_summary = {
            "target_tokens_tested": 32768,
            "genuine_arm_type": g_arm["arm_type"],
            "genuine_contains_distractor_padding": g_arm["contains_distractor_padding"],
            "genuine_relevant_chunks": len(g_arm["relevant_chunk_ids"]),
            "genuine_distractor_chunks": len(g_arm["distractor_chunk_ids"]),
            "genuine_relevant_token_share": g_arm["relevant_token_share"],
            "genuine_rendered_tokens": g_arm["packet"]["rendered_total_tokens"],
            "distractor_arm_type": d_arm["arm_type"],
            "distractor_contains_distractor_padding": d_arm["contains_distractor_padding"],
            "distractor_relevant_chunks": len(d_arm["relevant_chunk_ids"]),
            "distractor_padded_chunks": len(d_arm["distractor_chunk_ids"]),
            "distractor_relevant_token_share": d_arm["relevant_token_share"],
            "distractor_rendered_tokens": d_arm["packet"]["rendered_total_tokens"],
            "separate_labeling_verified": (
                g_arm["arm_type"] != d_arm["arm_type"]
                and (not g_arm["contains_distractor_padding"])
                and d_arm["contains_distractor_padding"]
                and len(g_arm["distractor_chunk_ids"]) == 0
                and len(d_arm["distractor_chunk_ids"]) > 0
            ),
        }

    # Verify cold vs warm prompt hashes differ (nonce) and all rows have complete IDs + visible_spans + output_reserve >= 512
    cold_hashes = {f"{r['task_id']}:{r['strategy']}": r["rendered_prompt_sha256"] for r in cold_res["rows"]}
    warm_hashes = {f"{r['task_id']}:{r['strategy']}": r["rendered_prompt_sha256"] for r in warm_res["rows"]}
    cold_warm_distinct = all(cold_hashes[k] != warm_hashes[k] for k in cold_hashes)

    def _sanitize_run_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                "exec_index": r["exec_index"],
                "slot_position": r["slot_position"],
                "task_id": r["task_id"],
                "research_root": r["research_root"],
                "strategy": r["strategy"],
                "cache_mode": r["cache_mode"],
                "selected_count": len(r["selected_ids_complete"]),
                "selected_ids_truncated": r["selected_ids_truncated"],
                "visible_spans_count": len(r["visible_spans"]),
                "rendered_prompt_tokens": r["rendered_prompt_tokens"],
                "rendered_prompt_sha256": r["rendered_prompt_sha256"],
                "output_reserve_tokens": r["output_reserve_tokens"],
                "truncation_status": r["truncation_status"],
                "gpu_lease_uncontended": r["gpu_lease_uncontended"],
            }
            for r in rows
        ]

    all_rows = cold_res["rows"] + warm_res["rows"]
    return {
        "schema": "pockettl0n.gpu_harness_v2_cpu_dryrun.v1",
        "gpu_inference_executed": False,
        "transport_mode": "deterministic_cpu_mock",
        "snapshot": retriever.index.snapshot,
        "n_tasks": len(dry_tasks),
        "strategies_evaluated": cold_res["strategies_evaluated"],
        "matched_fixed_control_budget": cold_res["matched_fixed_control_budget"],
        "output_reserve_tokens": cold_cfg.uniform_format_reserve_tokens,
        "all_output_reserves_ge_512": all(r["output_reserve_tokens"] >= 512 for r in all_rows),
        "all_rows_have_full_ids_and_visible_spans": all(
            (not r["selected_ids_truncated"]) and len(r["selected_ids_complete"]) == len(r["visible_spans"])
            for r in all_rows
        ),
        "all_rows_have_rendered_prompt_sha256": all(
            len(str(r["rendered_prompt_sha256"])) == 64 for r in all_rows
        ),
        "cold_and_warm_cache_prompts_distinct": cold_warm_distinct,
        "pre_run_gpu_lease_cold": cold_res["pre_run_gpu_lease"],
        "lease_violations_during_run": cold_res["lease_violations_during_run"] + warm_res["lease_violations_during_run"],
        "latin_square_slot_balance_cold": cold_res["slot_position_balance"],
        "arms_100k_verification": arm_100k_summary,
        "cold_cache_rows": _sanitize_run_rows(cold_res["rows"]),
        "warm_cache_rows": _sanitize_run_rows(warm_res["rows"]),
    }


def run_campaign(args: argparse.Namespace) -> dict[str, Any]:
    t_start = time.perf_counter()
    db_path = Path(args.db)
    dense_dir = Path(args.dense_dir) if args.dense_dir else None
    out_dir = Path(args.out_dir)
    private_out_dir = Path(args.private_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    private_out_dir.mkdir(parents=True, exist_ok=True)

    tok_cache = Path(args.tokenizer_cache) if args.tokenizer_cache else None
    counter = load_bonsai_tokenizer(cache_json=tok_cache, allow_fallback=True)
    idx = ResearchIndex(db_path)
    dense = DenseIndex(dense_dir, cache_queries=True) if (dense_dir and dense_dir.exists()) else None
    retriever = HybridRetriever(idx, dense=dense, cache_searches=True)

    try:
        # ------------------------------------------------------------------
        # Step 1: Build & Freeze PTL-03R v2 Gym
        # ------------------------------------------------------------------
        print("[1/7] Building & auditing PTL-03R v2 gym...", flush=True)
        gym_v2 = build_research_gym_v2(
            idx,
            seed=args.seed,
            min_tasks=args.min_tasks,
            max_per_root=args.max_per_root,
        )
        all_tasks = list(gym_v2["tasks"])
        dev_tasks = [t for t in all_tasks if t["split"] == "dev"]
        val_tasks = [t for t in all_tasks if t["split"] == "val"]
        test_tasks = [t for t in all_tasks if t["split"] == "test"]

        emitted_defects = sum(1 for t in all_tasks if not audit_task_premise(idx, t)["valid"])
        premise_defect_rate = round(emitted_defects / max(1, len(all_tasks)), 6)
        premise_audit_summary = {
            "emitted_tasks": len(all_tasks),
            "emitted_defects": emitted_defects,
            "defect_rate": premise_defect_rate,
            "rejected_candidates_by_reason": gym_v2["premise_audit_rejections"],
        }
        fresh_conf_roots = sorted(
            rt for rt in gym_v2["root_clustering"]["fresh_independent_roots"]
            if gym_v2["root_splits"].get(rt) == "test" and gym_v2["counts_by_root"].get(rt, 0) > 0
        )

        priv_gym_path = private_out_dir / "gym_v2_tasks_frozen.json"
        priv_gym_sha = _write_json_lf(priv_gym_path, gym_v2)

        gym_v2_manifest = {
            "schema": "pockettl0n.gym_v2_manifest.v1",
            "gym_schema": gym_v2["schema"],
            "snapshot": gym_v2["snapshot"],
            "seed": gym_v2["seed"],
            "commitment_hash": gym_v2["commitment_hash"],
            "private_frozen_tasks_sha256": priv_gym_sha,
            "total_tasks": gym_v2["total_tasks"],
            "counts_by_split": gym_v2["counts_by_split"],
            "counts_by_family": gym_v2["counts_by_family"],
            "counts_by_root": gym_v2["counts_by_root"],
            "root_splits": gym_v2["root_splits"],
            "active_roots_by_split": gym_v2["active_roots_by_split"],
            "root_clustering": gym_v2["root_clustering"],
            "fresh_confirmation_roots": fresh_conf_roots,
            "premise_audit_summary": premise_audit_summary,
            "leakage_audit": gym_v2["leakage_audit"],
            "task_index_sanitized": [
                {
                    "task_id": t["task_id"],
                    "family": t["family"],
                    "research_root": t["research_root"],
                    "repo": t["repo"],
                    "split": t["split"],
                    "expect_abstain": bool(t["expect_abstain"]),
                    "gold_count": len(t.get("gold_evidence_ids") or []),
                }
                for t in all_tasks
            ],
        }
        _write_json_lf(out_dir / "gym_v2_manifest.json", gym_v2_manifest)
        print(
            f"  v2 gym built: total={gym_v2['total_tasks']} split={gym_v2['counts_by_split']} "
            f"test_roots={len(set(t['research_root'] for t in test_tasks))} "
            f"fresh_test_roots={len(fresh_conf_roots)} "
            f"leakage_passed={gym_v2['leakage_audit']['passed']} "
            f"defects={premise_defect_rate}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 2: Strict dev -> val threshold selection & config freeze
        # ------------------------------------------------------------------
        print("[2/7] Tuning thresholds strictly on dev -> val (test untouched)...", flush=True)
        cand_cfgs = _candidate_configs()
        dev_val_rows: list[dict[str, Any]] = []
        best_name = "c0_default"
        best_score = -1e9
        best_cfg = cand_cfgs[best_name]

        for cname, cobj in cand_cfgs.items():
            ev_dev_sbe = evaluate_policy_on_tasks("search_before_expand", retriever, counter, dev_tasks, budget_tokens=8192, max_budget_tokens=32768, cfg=cobj)
            ev_val_sbe = evaluate_policy_on_tasks("search_before_expand", retriever, counter, val_tasks, budget_tokens=8192, max_budget_tokens=32768, cfg=cobj)
            ev_val_fbr = evaluate_policy_on_tasks("fixed_budget_replacement", retriever, counter, val_tasks, budget_tokens=8192, max_budget_tokens=8192, cfg=cobj)

            val_rg_sbe = ev_val_sbe["aggregate"]["root_grouped_aggregate"]
            val_rg_fbr = ev_val_fbr["aggregate"]["root_grouped_aggregate"]
            dev_rg_sbe = ev_dev_sbe["aggregate"]["root_grouped_aggregate"]

            fa_val = float(val_rg_sbe.get("false_abstention_rate_on_answerable") or 0.0)
            # Selection criterion strictly on val roots: maximize average of SBE and FBR root CPU utility, penalizing false abstain > 10%
            val_util_sbe = float(val_rg_sbe.get("mean_cpu_utility") or 0.0)
            val_util_fbr = float(val_rg_fbr.get("mean_cpu_utility") or 0.0)
            sel_obj = 0.6 * val_util_sbe + 0.4 * val_util_fbr - (0.5 if fa_val > 0.10 else 0.0)

            dev_val_rows.append({
                "candidate": cname,
                "config": asdict(cobj),
                "dev_sbe_8k_root_grouped": dev_rg_sbe,
                "val_sbe_8k_root_grouped": val_rg_sbe,
                "val_fbr_8k_root_grouped": val_rg_fbr,
                "val_selection_objective": round(sel_obj, 6),
                "passes_val_false_abstain_gate": fa_val <= 0.10,
            })
            if sel_obj > best_score:
                best_score = sel_obj
                best_name = cname
                best_cfg = cobj

        frozen_cfg = best_cfg
        frozen_cfg_sha = hashlib.sha256(wire(asdict(frozen_cfg)).encode("utf-8")).hexdigest()
        dev_val_receipt = {
            "schema": "pockettl0n.dev_val_selection_receipt.v1",
            "snapshot": idx.snapshot,
            "test_split_accessed_during_selection": False,
            "dev_tasks_count": len(dev_tasks),
            "val_tasks_count": len(val_tasks),
            "dev_roots": sorted({t["research_root"] for t in dev_tasks}),
            "val_roots": sorted({t["research_root"] for t in val_tasks}),
            "selected_candidate": best_name,
            "frozen_config": asdict(frozen_cfg),
            "frozen_config_sha256": frozen_cfg_sha,
            "candidates": dev_val_rows,
        }
        _write_json_lf(out_dir / "dev_val_selection_receipt.json", dev_val_receipt)
        print(f"  Selected & froze config: {best_name} (sha256={frozen_cfg_sha[:12]}, val_obj={best_score:.4f})", flush=True)

        # ------------------------------------------------------------------
        # Step 3: Full 2K..32K Pareto Frontier on FROZEN test confirmation roots
        # ------------------------------------------------------------------
        print("[3/7] Mapping 2K..32K Pareto frontier across all 9 policies on frozen confirmation split...", flush=True)
        pareto_table: dict[str, dict[str, Any]] = {}
        rows_cache: dict[tuple[str, int], list[dict[str, Any]]] = {}

        for pol in POLICY_NAMES:
            pareto_table[pol] = {}
            for b in PTL03R_BUDGET_LADDER:
                ev = evaluate_policy_on_tasks(
                    pol,
                    retriever,
                    counter,
                    test_tasks,
                    budget_tokens=b,
                    max_budget_tokens=32768,
                    cfg=frozen_cfg,
                )
                rows_cache[(pol, b)] = ev["rows"]
                pareto_table[pol][str(b)] = {
                    "per_task": ev["aggregate"]["per_task_aggregate"],
                    "root_grouped": ev["aggregate"]["root_grouped_aggregate"],
                    "by_root": ev["aggregate"]["by_root"],
                }
            r8 = pareto_table[pol]["8192"]["root_grouped"]
            print(
                f"  [8K test] {pol:26s} claim_sup={r8['claim_level_evidence_support']} "
                f"recall={r8['gold_evidence_recall']} complete={r8['complete_evidence_set_recovery']} "
                f"fa={r8['false_abstention_rate_on_answerable']} tok={r8['mean_rendered_prompt_tokens']} "
                f"util={r8['mean_cpu_utility']}",
                flush=True,
            )

        # Matched-token fixed controls at adaptive policies' exact aggregate token expenditures!
        print("[4/7] Running matched-token fixed controls & paired root-level bootstrap CIs...", flush=True)
        matched_controls: dict[str, Any] = {}
        matched_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}

        match_targets = {
            "matched_to_sbe_8k": (
                "search_before_expand",
                8192,
                int(round(pareto_table["search_before_expand"]["8192"]["per_task"]["mean_rendered_prompt_tokens"] or 8192)),
            ),
            "matched_to_sbe_4k": (
                "search_before_expand",
                4096,
                int(round(pareto_table["search_before_expand"]["4096"]["per_task"]["mean_rendered_prompt_tokens"] or 4096)),
            ),
            "matched_to_adaptive_v1_8k": (
                "adaptive_v1",
                8192,
                int(round(pareto_table["adaptive_v1"]["8192"]["per_task"]["mean_rendered_prompt_tokens"] or 8192)),
            ),
            "matched_to_repaired_trigger_8k": (
                "repaired_trigger_only",
                8192,
                int(round(pareto_table["repaired_trigger_only"]["8192"]["per_task"]["mean_rendered_prompt_tokens"] or 8192)),
            ),
        }
        fixed_control_policies = (
            "fixed_lexical",
            "fixed_hybrid",
            "fixed_graph",
            "fixed_budget_replacement",
            "marginal_utility_diversity",
        )
        for label, (ref_pol, ref_base_b, matched_tok) in match_targets.items():
            matched_tok = max(1024, min(32768, matched_tok))
            matched_controls[label] = {
                "reference_policy": ref_pol,
                "reference_base_budget": ref_base_b,
                "matched_budget_tokens": matched_tok,
                "controls": {},
            }
            for fpol in fixed_control_policies:
                ev = evaluate_policy_on_tasks(
                    fpol,
                    retriever,
                    counter,
                    test_tasks,
                    budget_tokens=matched_tok,
                    max_budget_tokens=matched_tok,
                    cfg=frozen_cfg,
                )
                matched_rows[(label, fpol)] = ev["rows"]
                matched_controls[label]["controls"][fpol] = {
                    "per_task": ev["aggregate"]["per_task_aggregate"],
                    "root_grouped": ev["aggregate"]["root_grouped_aggregate"],
                }

        # Identify best adaptive & best fixed policies on frozen confirmation split at 8K / matched budget
        adaptive_candidates = ("search_before_expand", "repaired_trigger_only", "adaptive_v1")
        best_adaptive = max(
            adaptive_candidates,
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        best_adaptive_match_key = {
            "search_before_expand": "matched_to_sbe_8k",
            "repaired_trigger_only": "matched_to_repaired_trigger_8k",
            "adaptive_v1": "matched_to_adaptive_v1_8k",
        }[best_adaptive]

        best_matched_fixed = max(
            fixed_control_policies,
            key=lambda p: float(matched_controls[best_adaptive_match_key]["controls"][p]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        best_fixed_8k = max(
            fixed_control_policies,
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        # Legacy fixed baseline to compare repaired fixed against (stronger of fixed_lexical and fixed_graph at 8K)
        legacy_fixed_baseline = max(
            ("fixed_lexical", "fixed_graph"),
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )

        # Paired root-level bootstrap 95% CIs (B=2000)
        boot_metrics = (
            "claim_level_evidence_support",
            "gold_evidence_recall",
            "complete_evidence_set_recovery",
            "irrelevant_evidence_density",
            "current_revision_recovery",
            "counterevidence_coverage",
            "abstention_correct",
            "false_abstain",
            "rendered_prompt_tokens",
            "cpu_utility",
        )

        def _boot_pair(ra: Sequence[Mapping[str, Any]], rb: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            return {
                m: paired_root_bootstrap_ci(ra, rb, m, n_boot=args.n_boot, seed=args.seed)
                for m in boot_metrics
            }

        bootstrap_comparisons = {
            f"{best_adaptive}_8k_vs_matched_{best_matched_fixed}": _boot_pair(
                rows_cache[(best_adaptive, 8192)],
                matched_rows[(best_adaptive_match_key, best_matched_fixed)],
            ),
            "search_before_expand_8k_vs_matched_fixed_budget_replacement": _boot_pair(
                rows_cache[("search_before_expand", 8192)],
                matched_rows[("matched_to_sbe_8k", "fixed_budget_replacement")],
            ),
            "search_before_expand_8k_vs_matched_marginal_utility_diversity": _boot_pair(
                rows_cache[("search_before_expand", 8192)],
                matched_rows[("matched_to_sbe_8k", "marginal_utility_diversity")],
            ),
            "search_before_expand_8k_vs_matched_fixed_graph": _boot_pair(
                rows_cache[("search_before_expand", 8192)],
                matched_rows[("matched_to_sbe_8k", "fixed_graph")],
            ),
            "search_before_expand_8k_vs_matched_fixed_lexical": _boot_pair(
                rows_cache[("search_before_expand", 8192)],
                matched_rows[("matched_to_sbe_8k", "fixed_lexical")],
            ),
            "search_before_expand_4k_vs_matched_fixed_budget_replacement": _boot_pair(
                rows_cache[("search_before_expand", 4096)],
                matched_rows[("matched_to_sbe_4k", "fixed_budget_replacement")],
            ),
            "search_before_expand_4k_vs_matched_fixed_graph": _boot_pair(
                rows_cache[("search_before_expand", 4096)],
                matched_rows[("matched_to_sbe_4k", "fixed_graph")],
            ),
            f"{best_fixed_8k}_8k_vs_{legacy_fixed_baseline}_8k": _boot_pair(
                rows_cache[(best_fixed_8k, 8192)],
                rows_cache[(legacy_fixed_baseline, 8192)],
            ),
            "fixed_budget_replacement_8k_vs_fixed_graph_8k": _boot_pair(
                rows_cache[("fixed_budget_replacement", 8192)],
                rows_cache[("fixed_graph", 8192)],
            ),
            "fixed_budget_replacement_8k_vs_fixed_lexical_8k": _boot_pair(
                rows_cache[("fixed_budget_replacement", 8192)],
                rows_cache[("fixed_lexical", 8192)],
            ),
            "marginal_utility_diversity_8k_vs_fixed_graph_8k": _boot_pair(
                rows_cache[("marginal_utility_diversity", 8192)],
                rows_cache[("fixed_graph", 8192)],
            ),
            "repaired_trigger_only_8k_vs_adaptive_v1_8k": _boot_pair(
                rows_cache[("repaired_trigger_only", 8192)],
                rows_cache[("adaptive_v1", 8192)],
            ),
            "search_before_expand_8k_vs_adaptive_v1_8k": _boot_pair(
                rows_cache[("search_before_expand", 8192)],
                rows_cache[("adaptive_v1", 8192)],
            ),
        }

        # Honest uncached single-pass latency measurement
        uncached_latency = _run_uncached_latency_probe(db_path, dense_dir, counter, test_tasks, frozen_cfg)

        pareto_artifact = {
            "schema": "pockettl0n.ptl03r_pareto_confirmation.v1",
            "metric_scope_warning": "CPU evidence-support & retrieval proxy ONLY — NOT generated-answer accuracy.",
            "snapshot": idx.snapshot,
            "frozen_config_sha256": frozen_cfg_sha,
            "confirmation_split": "test",
            "confirmation_n_tasks": len(test_tasks),
            "confirmation_n_roots": len({t["research_root"] for t in test_tasks}),
            "confirmation_roots": sorted({t["research_root"] for t in test_tasks}),
            "fresh_confirmation_roots": fresh_conf_roots,
            "budget_ladder": list(PTL03R_BUDGET_LADDER),
            "policies": list(POLICY_NAMES),
            "pareto_frontier": pareto_table,
            "matched_token_controls": matched_controls,
            "paired_root_bootstrap_ci": bootstrap_comparisons,
            "uncached_single_pass_latency_probe": uncached_latency,
            "confirmation_8k_per_task_sanitized": {
                pol: [_sanitize_row(r) for r in rows_cache[(pol, 8192)]]
                for pol in POLICY_NAMES
            },
        }
        _write_json_lf(out_dir / "pareto_frontier_confirmation.json", pareto_artifact)

        # ------------------------------------------------------------------
        # Step 4: Counterfactual 9-Action Routing Trajectories (dev ONLY)
        # ------------------------------------------------------------------
        print("[5/7] Exporting sanitized counterfactual routing trajectories (dev split only)...", flush=True)
        cf_res = export_counterfactual_bundle(
            dev_tasks,
            retriever,
            counter,
            out_dir,
            base_budget=8192,
            cfg=frozen_cfg,
        )
        print(
            f"  Counterfactual dev trajectories: n={cf_res['manifest']['trajectory_count']} "
            f"best_actions={cf_res['manifest']['best_action_counts']}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # Step 5: Historical 160-Task Comparison (untouched ptl_10m.db)
        # ------------------------------------------------------------------
        hist_summary: dict[str, Any] | None = None
        if args.legacy_db and args.legacy_tasks and Path(args.legacy_db).exists() and Path(args.legacy_tasks).exists():
            print("[6/7] Running historical 160-task + 18-live baseline comparison...", flush=True)
            hist_summary = _reproduce_legacy_baseline(
                Path(args.legacy_db),
                Path(args.legacy_dense_dir) if args.legacy_dense_dir else None,
                Path(args.legacy_tasks),
                Path(args.legacy_live_results) if args.legacy_live_results else None,
                counter,
                frozen_cfg,
            )
            _write_json_lf(out_dir / "historical_160_comparison.json", hist_summary)
        else:
            print("[6/7] Skipping historical 160-task comparison (legacy paths not provided).", flush=True)

        # ------------------------------------------------------------------
        # Step 6: Next GPU Harness v2 CPU Dry-Run (Zero GPU Inference!)
        # ------------------------------------------------------------------
        print("[7/7] Running GPU harness v2 CPU dry-run (mock transport, zero GPU)...", flush=True)
        dry_res = _run_gpu_harness_cpu_dryrun(retriever, counter, test_tasks, frozen_cfg, private_out_dir)
        _write_json_lf(out_dir / "gpu_harness_v2_dryrun.json", dry_res)

        # ------------------------------------------------------------------
        # Step 7: Formal Compute Decision Verdict (Frozen Confirmation ONLY)
        # ------------------------------------------------------------------
        ad_rg = pareto_table[best_adaptive]["8192"]["root_grouped"]
        fx_m_rg = matched_controls[best_adaptive_match_key]["controls"][best_matched_fixed]["root_grouped"]
        fx_8k_rg = pareto_table[best_fixed_8k]["8192"]["root_grouped"]
        ad_tok = float(ad_rg.get("mean_rendered_prompt_tokens") or 1.0)
        fx_m_tok = float(fx_m_rg.get("mean_rendered_prompt_tokens") or 1.0)
        tok_ratio = ad_tok / max(1.0, fx_m_tok)

        # Evaluate BOTH claim_level_evidence_support AND cpu_utility CIs for full transparency;
        # use claim_level_evidence_support as primary retrieval-frontier quality metric in verdict gate,
        # cross-checked with cpu_utility!
        ad_vs_fx_claim_ci = bootstrap_comparisons[f"{best_adaptive}_8k_vs_matched_{best_matched_fixed}"]["claim_level_evidence_support"]
        ad_vs_fx_util_ci = bootstrap_comparisons[f"{best_adaptive}_8k_vs_matched_{best_matched_fixed}"]["cpu_utility"]
        fx_vs_base_claim_ci = bootstrap_comparisons[f"{best_fixed_8k}_8k_vs_{legacy_fixed_baseline}_8k"]["claim_level_evidence_support"]
        fx_vs_base_util_ci = bootstrap_comparisons[f"{best_fixed_8k}_8k_vs_{legacy_fixed_baseline}_8k"]["cpu_utility"]

        # Primary verdict decision uses conservative min(claim_support, cpu_utility) perspective on adaptive gain
        primary_ad_ci = ad_vs_fx_claim_ci if (ad_vs_fx_claim_ci["point_delta"] <= ad_vs_fx_util_ci["point_delta"]) else ad_vs_fx_util_ci
        primary_fx_ci = fx_vs_base_claim_ci if (fx_vs_base_claim_ci["point_delta"] <= fx_vs_base_util_ci["point_delta"]) else fx_vs_base_util_ci

        verdict = compute_ptl03r_verdict(
            confirmation_n_roots=len({t["research_root"] for t in test_tasks}),
            gym_leakage_passed=bool(gym_v2["leakage_audit"]["passed"]),
            premise_defect_rate=float(premise_defect_rate),
            best_adaptive_policy=best_adaptive,
            best_fixed_policy=best_fixed_8k,
            adaptive_vs_matched_fixed_ci=primary_ad_ci,
            best_fixed_vs_baseline_ci=primary_fx_ci,
            adaptive_false_abstain_rate=float(ad_rg.get("false_abstention_rate_on_answerable") or 0.0),
            fixed_false_abstain_rate=float(fx_8k_rg.get("false_abstention_rate_on_answerable") or 0.0),
            adaptive_token_ratio_vs_matched=round(tok_ratio, 4),
        )

        # Also check whether the best fixed-budget policy itself dramatically improves the CPU retrieval frontier
        # over legacy fixed baselines, so we clearly record BOTH the adaptive-vs-fixed verdict AND the fixed-vs-legacy delta!
        summary = {
            "schema": "pockettl0n.ptl03r_summary.v1",
            "metric_scope_warning": "All metrics are CPU evidence-support & retrieval proxies ONLY — NOT generated-answer accuracy.",
            "gpu_inference_executed": False,
            "training_executed": False,
            "snapshot": idx.snapshot,
            "corpus_status": idx.status(),
            "tokenizer_id": counter.tokenizer_id,
            "dense_model": dense.model_id if dense is not None else None,
            "gym_v2_commitment_hash": gym_v2["commitment_hash"],
            "frozen_config_name": best_name,
            "frozen_config_sha256": frozen_cfg_sha,
            "confirmation_n_tasks": len(test_tasks),
            "confirmation_n_roots": len({t["research_root"] for t in test_tasks}),
            "best_adaptive_policy": best_adaptive,
            "best_matched_fixed_policy": best_matched_fixed,
            "best_fixed_8k_policy": best_fixed_8k,
            "legacy_fixed_baseline_8k": legacy_fixed_baseline,
            "adaptive_token_ratio_vs_matched": round(tok_ratio, 4),
            "primary_decision_cis": {
                "adaptive_vs_matched_fixed_claim_support": ad_vs_fx_claim_ci,
                "adaptive_vs_matched_fixed_cpu_utility": ad_vs_fx_util_ci,
                "best_fixed_vs_legacy_baseline_claim_support": fx_vs_base_claim_ci,
                "best_fixed_vs_legacy_baseline_cpu_utility": fx_vs_base_util_ci,
            },
            "verdict": verdict,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        }
        _write_json_lf(out_dir / "ptl03r_summary.json", summary)
        print(
            f"\n=== PTL-03R VERDICT: {verdict['verdict']} "
            f"(default_policy={verdict['recommended_default_policy']}, "
            f"elapsed={summary['elapsed_seconds']}s) ===",
            flush=True,
        )
        for r in verdict["reasons"]:
            print(f"  - {r}", flush=True)
        return summary
    finally:
        idx.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the PTL-03R CPU-only research memory campaign.")
    p.add_argument("--db", required=True, help="Path to 25-repo PTL-03R SQLite corpus DB")
    p.add_argument("--dense-dir", help="Path to CPU dense float16 sidecar directory")
    p.add_argument("--out-dir", required=True, help="Directory for sanitized Git-trackable JSON outputs")
    p.add_argument("--private-out-dir", required=True, help="Directory outside Git for private task/prompt outputs")
    p.add_argument("--tokenizer-cache", help="Path to cached Bonsai tokenizer.json")
    p.add_argument("--legacy-db", help="Optional path to untouched PTL-02 ptl_10m.db for historical comparison")
    p.add_argument("--legacy-dense-dir", help="Optional path to untouched PTL-02 dense_10m sidecar")
    p.add_argument("--legacy-tasks", help="Optional path to untouched results/gym_tasks_frozen.json")
    p.add_argument("--legacy-live-results", help="Optional path to untouched results/live_bonsai_results.json")
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--min-tasks", type=int, default=220)
    p.add_argument("--max-per-root", type=int, default=24)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument(
        "--finish-remaining",
        action="store_true",
        help="Reuse already-generated Steps 1-6 artifacts in --out-dir and run only Step 7 dry-run + verdict.",
    )
    args = p.parse_args(argv)
    if args.finish_remaining:
        finish_remaining(args)
    else:
        run_campaign(args)
    return 0


def finish_remaining(args: argparse.Namespace) -> dict[str, Any]:
    """Complete Step 6b (18-live repro), Step 7 (GPU harness v2 dry-run) & Verdict from saved Steps 1-6."""
    t_start = time.perf_counter()
    db_path = Path(args.db)
    dense_dir = Path(args.dense_dir) if args.dense_dir else None
    out_dir = Path(args.out_dir)
    private_out_dir = Path(args.private_out_dir)
    tok_cache = Path(args.tokenizer_cache) if args.tokenizer_cache else None

    counter = load_bonsai_tokenizer(cache_json=tok_cache, allow_fallback=True)
    idx = ResearchIndex(db_path)
    dense = DenseIndex(dense_dir, cache_queries=True) if (dense_dir and dense_dir.exists()) else None
    retriever = HybridRetriever(idx, dense=dense, cache_searches=True)
    try:
        gym_v2 = json.loads((private_out_dir / "gym_v2_tasks_frozen.json").read_text(encoding="utf-8"))
        gym_man = json.loads((out_dir / "gym_v2_manifest.json").read_text(encoding="utf-8"))
        dv_rec = json.loads((out_dir / "dev_val_selection_receipt.json").read_text(encoding="utf-8"))
        pf = json.loads((out_dir / "pareto_frontier_confirmation.json").read_text(encoding="utf-8"))

        frozen_cfg = ControllerConfig(**dv_rec["frozen_config"])
        best_name = str(dv_rec["selected_candidate"])
        frozen_cfg_sha = str(dv_rec["frozen_config_sha256"])
        test_tasks = [t for t in gym_v2["tasks"] if t["split"] == "test"]
        premise_defect_rate = float(gym_man["premise_audit_summary"]["defect_rate"])

        # Step 6b: populate baseline_18_reproduction + live_18_at_8k inside historical_160_comparison.json
        hist_path = out_dir / "historical_160_comparison.json"
        if hist_path.exists() and args.legacy_db and args.legacy_tasks and args.legacy_live_results:
            hist_doc = json.loads(hist_path.read_text(encoding="utf-8"))
            if not hist_doc.get("baseline_18_reproduction"):
                print("[6b/7] Populating 18-live baseline reproduction & live_18_at_8k...", flush=True)
                lidx = ResearchIndex(Path(args.legacy_db))
                ldense = DenseIndex(Path(args.legacy_dense_dir), cache_queries=True) if args.legacy_dense_dir else None
                lret = HybridRetriever(lidx, dense=ldense, cache_searches=True)
                try:
                    frozen_160 = json.loads(Path(args.legacy_tasks).read_text(encoding="utf-8"))
                    live_doc = json.loads(Path(args.legacy_live_results).read_text(encoding="utf-8"))
                    seen: set[str] = set()
                    live_ids: list[str] = []
                    cand_rows: list[Any] = list(
                live_doc.get("rows")
                or live_doc.get("regraded_rows")
                or live_doc.get("sanitized_per_row_scores")
                or []
            )
                    for srows in (live_doc.get("sample_rows_per_strategy") or {}).values():
                        if isinstance(srows, list):
                            cand_rows.extend(srows)
                    for r in cand_rows:
                        if isinstance(r, dict):
                            tid = str(r.get("task_id") or "")
                            if tid and tid not in seen:
                                seen.add(tid)
                                live_ids.append(tid)
                    tasks_18 = [t for t in frozen_160["tasks"] if t["task_id"] in set(live_ids)]
                    ctrl = AdaptiveContextController(lret, counter)
                    trig_counts: Counter[str] = Counter()
                    toks_18: list[int] = []
                    recalls_18: list[float] = []
                    for t in tasks_18:
                        alloc = ctrl.allocate(t["query"], initial_budget=8192, max_budget=32768, mode="graph", max_expansions=2)
                        for d in alloc["decisions"]:
                            if d.get("expanded"):
                                for r in d.get("reasons") or []:
                                    trig_counts[str(r)] += 1
                        toks_18.append(int(alloc["packet"]["full_prefix_tokens"]))
                        gold = set(t.get("gold_evidence_ids") or [])
                        sel = set(alloc["packet"]["selected_ids"])
                        if gold:
                            recalls_18.append(len(gold & sel) / len(gold))
                    break_waste: dict[str, Any] = {}
                    for b in (2048, 4096, 8192):
                        wasted_tasks = 0
                        wasted_toks: list[int] = []
                        for t in tasks_18:
                            hits = lret.search(t["query"], mode="graph", limit=40, include_superseded=True)
                            pkt_old = pack_context_packet(hits, pinned_ids=[], budget_tokens=b, counter=counter)
                            used = int(pkt_old["full_prefix_tokens"])
                            rem = max(0, b - used)
                            sel_set = set(pkt_old["selected_ids"])
                            if any(
                                str(h["id"]) not in sel_set and (int(h.get("bonsai_tokens") or 0) + 40) <= rem
                                for h in hits
                            ):
                                wasted_tasks += 1
                                wasted_toks.append(rem)
                        break_waste[str(b)] = {
                            "tasks_with_premature_break": wasted_tasks,
                            "n_tasks": len(tasks_18),
                            "mean_stranded_tokens_on_affected": round(sum(wasted_toks) / max(1, len(wasted_toks)), 1),
                        }
                    hist_doc["baseline_18_reproduction"] = {
                        "n_tasks": len(tasks_18),
                        "adaptive_v1_mean_prefix_tokens": round(sum(toks_18) / max(1, len(toks_18)), 2),
                        "adaptive_v1_mean_gold_recall": round(sum(recalls_18) / max(1, len(recalls_18)), 4),
                        "adaptive_v1_expansion_triggers": dict(sorted(trig_counts.items())),
                        "legacy_packer_break_waste": break_waste,
                    }
                    live_18_comp: dict[str, Any] = {}
                    for pol in (
                        "fixed_lexical",
                        "fixed_hybrid",
                        "fixed_graph",
                        "adaptive_v1",
                        "repaired_trigger_only",
                        "fixed_budget_replacement",
                        "search_before_expand",
                        "marginal_utility_diversity",
                    ):
                        ev = evaluate_policy_on_tasks(pol, lret, counter, tasks_18, budget_tokens=8192, max_budget_tokens=32768, cfg=frozen_cfg)
                        live_18_comp[pol] = ev["aggregate"]["per_task_aggregate"]
                    hist_doc["live_18_at_8k"] = live_18_comp
                    _write_json_lf(hist_path, hist_doc)
                finally:
                    lidx.close()

        # Step 7: GPU harness v2 CPU dry-run
        print("[7/7] Running GPU harness v2 CPU dry-run (mock transport, zero GPU)...", flush=True)
        dry_res = _run_gpu_harness_cpu_dryrun(retriever, counter, test_tasks, frozen_cfg, private_out_dir)
        _write_json_lf(out_dir / "gpu_harness_v2_dryrun.json", dry_res)

        # Formal Verdict from frozen confirmation results
        pareto_table = pf["pareto_frontier"]
        matched_controls = pf["matched_token_controls"]
        bootstrap_comparisons = pf["paired_root_bootstrap_ci"]

        adaptive_candidates = ("search_before_expand", "repaired_trigger_only", "adaptive_v1")
        fixed_control_policies = (
            "fixed_lexical",
            "fixed_hybrid",
            "fixed_graph",
            "fixed_budget_replacement",
            "marginal_utility_diversity",
        )
        best_adaptive = max(
            adaptive_candidates,
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        best_adaptive_match_key = {
            "search_before_expand": "matched_to_sbe_8k",
            "repaired_trigger_only": "matched_to_repaired_trigger_8k",
            "adaptive_v1": "matched_to_adaptive_v1_8k",
        }[best_adaptive]
        best_matched_fixed = max(
            fixed_control_policies,
            key=lambda p: float(matched_controls[best_adaptive_match_key]["controls"][p]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        best_fixed_8k = max(
            fixed_control_policies,
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )
        legacy_fixed_baseline = max(
            ("fixed_lexical", "fixed_graph"),
            key=lambda p: float(pareto_table[p]["8192"]["root_grouped"].get("mean_cpu_utility") or -9.0),
        )

        ad_rg = pareto_table[best_adaptive]["8192"]["root_grouped"]
        fx_m_rg = matched_controls[best_adaptive_match_key]["controls"][best_matched_fixed]["root_grouped"]
        fx_8k_rg = pareto_table[best_fixed_8k]["8192"]["root_grouped"]
        ad_tok = float(ad_rg.get("mean_rendered_prompt_tokens") or 1.0)
        fx_m_tok = float(fx_m_rg.get("mean_rendered_prompt_tokens") or 1.0)
        tok_ratio = ad_tok / max(1.0, fx_m_tok)

        ad_vs_fx_claim_ci = bootstrap_comparisons[f"{best_adaptive}_8k_vs_matched_{best_matched_fixed}"]["claim_level_evidence_support"]
        ad_vs_fx_util_ci = bootstrap_comparisons[f"{best_adaptive}_8k_vs_matched_{best_matched_fixed}"]["cpu_utility"]
        fx_vs_base_claim_ci = bootstrap_comparisons[f"{best_fixed_8k}_8k_vs_{legacy_fixed_baseline}_8k"]["claim_level_evidence_support"]
        fx_vs_base_util_ci = bootstrap_comparisons[f"{best_fixed_8k}_8k_vs_{legacy_fixed_baseline}_8k"]["cpu_utility"]

        primary_ad_ci = ad_vs_fx_claim_ci if (ad_vs_fx_claim_ci["point_delta"] <= ad_vs_fx_util_ci["point_delta"]) else ad_vs_fx_util_ci
        primary_fx_ci = fx_vs_base_claim_ci if (fx_vs_base_claim_ci["point_delta"] <= fx_vs_base_util_ci["point_delta"]) else fx_vs_base_util_ci

        verdict = compute_ptl03r_verdict(
            confirmation_n_roots=len({t["research_root"] for t in test_tasks}),
            gym_leakage_passed=bool(gym_man["leakage_audit"]["passed"]),
            premise_defect_rate=premise_defect_rate,
            best_adaptive_policy=best_adaptive,
            best_fixed_policy=best_fixed_8k,
            adaptive_vs_matched_fixed_ci=primary_ad_ci,
            best_fixed_vs_baseline_ci=primary_fx_ci,
            adaptive_false_abstain_rate=float(ad_rg.get("false_abstention_rate_on_answerable") or 0.0),
            fixed_false_abstain_rate=float(fx_8k_rg.get("false_abstention_rate_on_answerable") or 0.0),
            adaptive_token_ratio_vs_matched=round(tok_ratio, 4),
        )
        summary = {
            "schema": "pockettl0n.ptl03r_summary.v1",
            "metric_scope_warning": "All metrics are CPU evidence-support & retrieval proxies ONLY — NOT generated-answer accuracy.",
            "gpu_inference_executed": False,
            "training_executed": False,
            "snapshot": idx.snapshot,
            "corpus_status": idx.status(),
            "tokenizer_id": counter.tokenizer_id,
            "dense_model": dense.model_id if dense is not None else None,
            "gym_v2_commitment_hash": gym_man["commitment_hash"],
            "frozen_config_name": best_name,
            "frozen_config_sha256": frozen_cfg_sha,
            "confirmation_n_tasks": len(test_tasks),
            "confirmation_n_roots": len({t["research_root"] for t in test_tasks}),
            "best_adaptive_policy": best_adaptive,
            "best_matched_fixed_policy": best_matched_fixed,
            "best_fixed_8k_policy": best_fixed_8k,
            "legacy_fixed_baseline_8k": legacy_fixed_baseline,
            "adaptive_token_ratio_vs_matched": round(tok_ratio, 4),
            "primary_decision_cis": {
                "adaptive_vs_matched_fixed_claim_support": ad_vs_fx_claim_ci,
                "adaptive_vs_matched_fixed_cpu_utility": ad_vs_fx_util_ci,
                "best_fixed_vs_legacy_baseline_claim_support": fx_vs_base_claim_ci,
                "best_fixed_vs_legacy_baseline_cpu_utility": fx_vs_base_util_ci,
            },
            "verdict": verdict,
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        }
        _write_json_lf(out_dir / "ptl03r_summary.json", summary)
        print(
            f"\n=== PTL-03R VERDICT: {verdict['verdict']} "
            f"(default_policy={verdict['recommended_default_policy']}, "
            f"elapsed={summary['elapsed_seconds']}s) ===",
            flush=True,
        )
        for r in verdict["reasons"]:
            print(f"  - {r}", flush=True)
        return summary
    finally:
        idx.close()


if __name__ == "__main__":
    raise SystemExit(main())
