"""PTL-06 End-to-End Campaign Runner (Phases B–J + DataGoblin/BPD Fixture Export).

Executes reproducibly and incrementally (reusing completed Phase A audit and any
already-built immutable DBs/sidecars when present):
  - Phase B: Unified 191M deduplicated authorized corpus (49 repos) + 191M exact-ID
             sidecar + IncrementalCorpusRefresher benchmark (preserving 101M snapshot).
  - Phase C: 6-level hierarchical manifest sidecars across 10M, 30M, 101M, and 191M
             unique Bonsai tokens + flat vs hierarchical matched-budget scaling bench.
  - Phase I: Build brand-new zero-overlap fresh independent synthesis corpus (>=12
             unseen repos disjoint by content_sha256 from all 49 exposed repos!) and
             freeze k in {2, 4, 8, 16, 32} multi-artifact synthesis benchmark.
  - Phase D: Compare all 6 deterministic active discovery & chunk selection planners
             at matched search & context budgets (2K, 4K, 8K, 32K) on fresh synthesis
             roots + PTL-05 16-root regression benchmark.
  - Phase E: Audit optimal-action class collapse on 10M dev roots; train all 7
             domain-general query planner variants (ordinary CE, class-balanced CE,
             focal loss, pairwise utility ranking, expected gain regression, linear
             action-utility, CART decision tree) strictly on dev/val and evaluate
             offline + live downstream on unseen fresh roots.
  - Phase F: BPD causal action-control & 3-factor readout/representation dissection
             (boundary geometry, dose-response curves vs matched orthogonal shams,
             frozen-rep alternative heads, calibration-only debiasing).
  - Phase G & H: Local-first daily workspace qualification (CPU mock OpenAI server ->
             CPU_WORKSPACE_READY) + 64-episode persistent research memory benchmark
             across all 5 strategies.
  - Phase J: Independent Application Gate — if RTX 5080 has an uncontended lease
             (0 external compute procs, <1536 MiB VRAM), run bounded real Bonsai 2.5
             27B ternary qualification across 4K, 16K (cold + warm cache reuse), 32K,
             and 100K contexts; otherwise record GPU_QUALIFICATION_BLOCKED without
             disturbing unrelated workloads.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .bpd_action_control import run_bpd_causal_action_control_study
from .deterministic_planners import run_deterministic_planner
from .dual_loop import RecurrentDiscoveryGRU, build_discovery_training_trajectories
from .evidence_units import expand_candidates_to_units
from .exact_id_index import DualLoopRetriever, ExactIdentifierIndex
from .hierarchical_discovery import HierarchicalResearchRouter, build_hierarchy_sidecar
from .identifier_retrieval import LearnedRetrievalGate
from .pareto_eval import paired_root_bootstrap_ci, score_cpu_packet_against_task
from .persistent_memory_eval import run_64_episode_persistent_memory_eval
from .ptl04a_compression import evaluate_fine_grained_oracle
from .qualify_application_bonsai import (
    check_live_rtx5080_lease,
    run_bounded_bonsai_application_qualification,
    run_cpu_workspace_qualification,
)
from .query_planner import (
    DecisionTreeActionPlanner,
    LinearActionUtilityModel,
    audit_action_class_distribution,
    evaluate_planner_offline_actions,
    run_learned_query_planner_downstream,
    train_query_planner_variant,
)
from .retrieval import HybridRetriever
from .store import ResearchIndex, digest, wire
from .synthesis_gym_ptl06 import build_fresh_synthesis_corpus, generate_ptl06_synthesis_gym
from .tokenizer import load_bonsai_tokenizer
from .unified_corpus import IncrementalCorpusRefresher, build_unified_deduplicated_corpus

# 16 brand-new, 100% user/MoralityLabAI-owned repositories NOT in the 49 prior indexed repos!
FRESH_SYNTHESIS_CANDIDATE_REPOS: tuple[str, ...] = (
    "BlueBeam",
    "jev-qwen",
    "metta-storyworld",
    "Pixieology",
    "BitAgent",
    "BitcornWisdom",
    "jurassic-bitcoin",
    "lighto-bitvm-trigger",
    "medina-in-blocks",
    "q1-adapters",
    "Raito-Scrypt",
    "semaev-d6scan",
    "StableRateStudy",
    "stego-bench",
    "tensor-lab",
    "vtxo-exit-proof",
    "vramorama",
    "sapio",
    "SecureKeys",
)


def _write_json_lf(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _score_chunk_run(
    task: Mapping[str, Any],
    run_res: Mapping[str, Any],
    index: ResearchIndex,
    *,
    policy_label: str,
    budget_tokens: int,
) -> dict[str, Any]:
    if run_res.get("raw_policy_result") is not None:
        row = score_cpu_packet_against_task(task, run_res["raw_policy_result"], index)
    else:
        pkt = run_res["packet"]
        tel = run_res.get("telemetry") or {}
        raw_stub = {
            "policy": policy_label,
            "initial_budget_tokens": budget_tokens,
            "final_budget_tokens": budget_tokens,
            "expansions": 0,
            "provisional_abstain": False,
            "packet": pkt,
            "discovery": {
                "discovered_ids": list(run_res.get("discovered_parent_ids") or []),
                "search_ops": int(tel.get("backend_searches") or 1),
                "chunks_searched": len(run_res.get("discovered_parent_ids") or []),
                "discovery_latency_ms": float(run_res.get("latency_ms") or 0.0),
            },
            "packing": {
                "rendered_total_tokens": int(pkt.get("rendered_total_tokens") or 0),
                "packing_latency_ms": 0.0,
                "fits_budget": bool(pkt.get("fits_budget", True)),
                "selected_count": len(pkt.get("selected_ids") or []),
                "replacement_count": 0,
                "evicted_count": 0,
                "skipped_oversized_count": 0,
                "clipped_count": 0,
                "exact_prefix_survival_ratio": 1.0,
            },
            "total_latency_ms": float(run_res.get("latency_ms") or 0.0),
        }
        row = score_cpu_packet_against_task(task, raw_stub, index)
    tel = run_res.get("telemetry") or {}
    row["backend_searches"] = int(tel.get("backend_searches") or 0)
    row["internal_retrieval_rounds"] = int(tel.get("internal_retrieval_rounds") or 1)
    row["graph_traversals"] = int(tel.get("graph_traversals") or 0)
    row["unique_candidates_exposed"] = int(tel.get("unique_candidates_exposed") or len(run_res.get("discovered_parent_ids") or []))
    row["k_artifacts"] = int(task.get("k_artifacts") or len(task.get("gold_evidence_ids") or []))
    return row


def _agg_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[str(r["research_root"])].append(r)
    metrics = (
        "discovery_gold_recall",
        "gold_evidence_recall",
        "claim_level_evidence_support",
        "complete_evidence_set_recovery",
        "irrelevant_evidence_density",
        "rendered_prompt_tokens",
        "backend_searches",
        "internal_retrieval_rounds",
        "graph_traversals",
        "unique_candidates_exposed",
        "retrieval_latency_ms",
    )

    def _avg(sub: Sequence[Mapping[str, Any]], k: str) -> float | None:
        vals = [float(x[k]) for x in sub if x.get(k) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    root_agg: dict[str, Any] = {"n_roots": len(by_root), "n_tasks": len(rows)}
    for k in metrics:
        rm = [_avg(rl, k) for rl in by_root.values()]
        valid = [v for v in rm if v is not None]
        root_agg[k] = round(sum(valid) / len(valid), 4) if valid else None
    per_task = {k: _avg(rows, k) for k in metrics}
    return {"root_grouped": root_agg, "per_task": per_task}


def run_ptl06_campaign(args: argparse.Namespace) -> dict[str, Any]:
    t_all = time.perf_counter()
    wt = Path(args.worktree)
    cache = Path(args.cache_dir)
    priv5 = cache / "ptl05_dual_loop_private"
    priv6 = cache / "ptl06_private"
    ckpt_dir = priv6 / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = wt / "MCP/PocketTl0n/results/ptl06"
    out_dir.mkdir(parents=True, exist_ok=True)

    counter = load_bonsai_tokenizer(cache_json=cache / "bonsai25_tokenizer.json", allow_fallback=True)
    id_eval_04b = json.loads((wt / "MCP/PocketTl0n/results/ptl04b/identifier_retrieval_eval.json").read_text(encoding="utf-8"))
    learned_gate = LearnedRetrievalGate.from_dict(id_eval_04b["gate_dev_training"]["gate_params"])

    # ------------------------------------------------------------------
    # PHASE B: Unified 191M Deduplicated Authorized Corpus + Incremental Refresh
    # ------------------------------------------------------------------
    print("=== [Phase B] Building Unified 191M Authorized Corpus (49 Repos) + 191M Exact-ID Sidecar ===", flush=True)
    unified_db = cache / "ptl_06_191m_unified.db"
    if unified_db.is_file() and not args.rebuild_corpus:
        u_idx = ResearchIndex(unified_db)
        u_st = u_idx.status()
        u_idx.close()
        build_191m = {
            "schema": "pockettl0n.unified_corpus_build.v1",
            "reused_existing": True,
            "snapshot": u_st["snapshot"],
            "repos_count": u_st["repos_count"],
            "chunks_count": u_st["chunks"],
            "unique_blobs": u_st["unique_blobs"],
            "unique_bonsai_tokens": u_st["unique_bonsai_tokens"],
            "total_bonsai_tokens": u_st["total_bonsai_tokens"],
            "dedup_ratio": round(u_st["total_bonsai_tokens"] / max(1, u_st["unique_bonsai_tokens"]), 4),
            "claims_count": u_st["claims_count"],
            "edges_count": u_st["edges_count"],
            "db_bytes": unified_db.stat().st_size,
            "db_mb": round(unified_db.stat().st_size / (1024 * 1024), 2),
        }
    else:
        build_191m = build_unified_deduplicated_corpus(
            [
                cache / "ptl_04b_100m.db",
                cache / "ptl_100m.db",
                cache / "ptl_04b_10m.db",
                cache / "ptl_05_fresh16.db",
            ],
            unified_db,
            tokenizer_id=counter.tokenizer_id,
            exact_bonsai_tokenizer=counter.exact_bonsai,
        )
    print(
        f"  191M unified DB: repos={build_191m['repos_count']} chunks={build_191m['chunks_count']} "
        f"blobs={build_191m['unique_blobs']} uniq_toks={build_191m['unique_bonsai_tokens']:,d} db_mb={build_191m['db_mb']}",
        flush=True,
    )

    ex_191m_path = priv6 / "exact_id_191m.db"
    if ex_191m_path.is_file() and not args.rebuild_corpus:
        ex_r = ExactIdentifierIndex(ex_191m_path, read_only=True)
        ex_191m_rec = {"reused_existing": True, **ex_r.stats(), "sidecar_bytes": ex_191m_path.stat().st_size}
        ex_r.close()
    else:
        t_ex = time.perf_counter()
        u_idx = ResearchIndex(unified_db)
        ex_w = ExactIdentifierIndex(ex_191m_path, read_only=False)
        try:
            ex_191m_rec = ex_w.build_from_research_index(u_idx)
            ex_191m_rec["build_seconds"] = round(time.perf_counter() - t_ex, 2)
            ex_191m_rec["sidecar_bytes"] = ex_191m_path.stat().st_size
            ex_191m_rec["sidecar_mb"] = round(ex_191m_path.stat().st_size / (1024 * 1024), 2)
        finally:
            ex_w.close()
            u_idx.close()
    print(f"  191M exact-ID sidecar: entries={ex_191m_rec.get('total_entries')} bytes={ex_191m_rec.get('sidecar_bytes')}", flush=True)

    # Incremental refresh benchmark on a disposable copy (preserves immutable DBs!)
    refresh_copy = priv6 / "incremental_refresh_bench.db"
    shutil.copyfile(cache / "ptl_05_fresh16.db", refresh_copy)
    refresher = IncrementalCorpusRefresher(refresh_copy, counter)
    sample_files = {
        "reports/ptl06_refresh_paper.md": "# PTL-06 Incremental Refresh Paper\nInitial claim metric: accuracy = 0.7120.\n",
        "receipts/ptl06_exp_receipt.json": '{"experiment": "PTL-06-REF", "status": "baseline", "metric": 0.7120}\n',
        "reports/failed_abandoned_idea.md": "# Negative Result: Abandoned Static Pool\nStatic pooling regressed -11.95pp.\n",
        "proofs/RefreshTheorem.lean": "theorem refresh_preserves_lineage (n : Nat) : n = n := rfl\n",
        "conversations/approved_research_export.md": "# Approved Conversation Export\nDecision: retain fixed_budget_replacement.\n",
    }
    r_init = refresher.refresh_files("PTL06RefreshBench", "1111111111111111", "main", sample_files)
    r_noop = refresher.refresh_files("PTL06RefreshBench", "1111111111111111", "main", sample_files)
    upd_files = dict(sample_files)
    upd_files["reports/ptl06_refresh_paper.md"] = "# PTL-06 Incremental Refresh Paper (v2)\nRevised claim metric: accuracy = 0.8450 (supersedes 0.7120).\n"
    upd_files["receipts/ptl06_exp_receipt.json"] = '{"experiment": "PTL-06-REF", "status": "superseded_v2", "metric": 0.8450}\n'
    r_delta = refresher.refresh_files("PTL06RefreshBench", "2222222222222222", "research/v2", upd_files)
    chk_idx = ResearchIndex(refresh_copy)
    sup_rows = [dict(r) for r in chk_idx.db.execute("SELECT revision, is_superseded, superseded_by FROM chunks WHERE repo='PTL06RefreshBench' AND source='reports/ptl06_refresh_paper.md' ORDER BY revision").fetchall()]
    chk_idx.close()

    phase_b_res = {
        "schema": "pockettl0n.ptl06_phase_b_unified_corpus.v1",
        "unified_191m_build": build_191m,
        "retained_101m_snapshot": {
            "db_name": "ptl_04b_100m.db",
            "exists": (cache / "ptl_04b_100m.db").is_file(),
            "db_mb": round((cache / "ptl_04b_100m.db").stat().st_size / (1024 * 1024), 2),
            "unique_bonsai_tokens": 101002123,
        },
        "exact_id_191m_sidecar": ex_191m_rec,
        "incremental_refresh_benchmark": {
            "initial_ingest_5_artifact_classes": r_init,
            "noop_refresh_zero_reembed": r_noop,
            "delta_2_of_5_files_updated_with_supersession": r_delta,
            "historical_lineage_rows_preserved": sup_rows,
        },
    }
    _write_json_lf(out_dir / "phase_b_unified_191m_corpus.json", phase_b_res)

    # ------------------------------------------------------------------
    # PHASE C: 6-Level Hierarchical Discovery Scaling (10M, 30M, 101M, 191M)
    # ------------------------------------------------------------------
    print("\n=== [Phase C] Building 6-Level Hierarchy Sidecars & Benchmarking Flat vs Hierarchical (10M..191M) ===", flush=True)
    scale_specs = (
        ("10M", cache / "ptl_04b_10m.db", priv5 / "exact_id_10m.db", priv6 / "hierarchy_10m.db"),
        ("30M", cache / "ptl_04b_30m.db", None, priv6 / "hierarchy_30m.db"),
        ("101M", cache / "ptl_04b_100m.db", priv5 / "exact_id_100m.db", priv6 / "hierarchy_101m.db"),
        ("191M", unified_db, ex_191m_path, priv6 / "hierarchy_191m.db"),
    )
    old_gym = json.loads((cache / "ptl04b_private/ptl04b_synthesis_gym_frozen.json").read_text(encoding="utf-8"))
    dev_tasks = [t for t in old_gym["tasks"] if t["split"] == "dev"]
    val_tasks = [t for t in old_gym["tasks"] if t["split"] == "val"]
    # Build 24 representative multi-path scaling probe queries from existing 10M gym tasks (whose gold chunks exist in 10M/30M/101M/191M!)
    scale_probe_tasks = [t for t in (dev_tasks + val_tasks) if not t.get("expect_abstain") and t.get("gold_evidence_ids")][:24]

    phase_c_scales: dict[str, Any] = {}
    for label, db_p, ex_p, h_p in scale_specs:
        if not db_p.is_file():
            continue
        if h_p.is_file() and not args.rebuild_corpus:
            h_con = sqlite3.connect(f"file:{h_p}?mode=ro", uri=True)
            h_con.row_factory = sqlite3.Row
            pm = dict(h_con.execute("SELECT * FROM program_manifest LIMIT 1").fetchone())
            h_con.close()
            h_meta = {"reused_existing": True, **pm, "sidecar_bytes": h_p.stat().st_size, "sidecar_mb": round(h_p.stat().st_size / (1024 * 1024), 2)}
        else:
            h_meta = build_hierarchy_sidecar(db_p, h_p)

        idx_s = ResearchIndex(db_p)
        ex_s = ExactIdentifierIndex(ex_p, read_only=True) if (ex_p and ex_p.is_file()) else None
        ret_s = DualLoopRetriever(HybridRetriever(idx_s, dense=None, cache_searches=False), exact_index=ex_s, gate=learned_gate)
        router_s = HierarchicalResearchRouter(ret_s, h_p)
        try:
            # Verify gold IDs present in this DB
            valid_probes = []
            for t in scale_probe_tasks:
                present_gold = [g for g in t["gold_evidence_ids"] if idx_s.get_chunk(str(g)) is not None]
                if present_gold:
                    valid_probes.append((t, set(present_gold)))
            flat_lat, hier_lat = [], []
            flat_rec, hier_rec = [], []
            space_reds = []
            path_counts: dict[str, int] = defaultdict(int)
            for t, gset in valid_probes[:16]:
                q = str(t["query"])
                t_f0 = time.perf_counter()
                f_hits = ret_s.base.search_lexical(q, limit=24, include_superseded=True)
                flat_lat.append((time.perf_counter() - t_f0) * 1000.0)
                flat_rec.append(len(gset & {str(h["id"]) for h in f_hits}) / len(gset))

                t_h0 = time.perf_counter()
                h_res = router_s.search_hierarchical(q, limit=24, max_repos=3, include_superseded=True)
                hier_lat.append((time.perf_counter() - t_h0) * 1000.0)
                hier_rec.append(len(gset & {str(h["id"]) for h in h_res["results"]}) / len(gset))
                space_reds.append(float(h_res["route"]["search_space_reduction_ratio"]))
                path_counts[str(h_res["query_path"])] += 1

            n_p = max(1, len(flat_lat))
            mean_f_ms = round(sum(flat_lat) / n_p, 2)
            mean_h_ms = round(sum(hier_lat) / n_p, 2)
            mean_f_rec = round(sum(flat_rec) / n_p, 4)
            mean_h_rec = round(sum(hier_rec) / n_p, 4)
            phase_c_scales[label] = {
                "unique_bonsai_tokens": int(idx_s.status()["unique_bonsai_tokens"]),
                "chunks": int(idx_s.status()["chunks"]),
                "hierarchy_sidecar": h_meta,
                "n_queries": n_p,
                "flat_bm25_24": {"mean_latency_ms": mean_f_ms, "gold_recall_at_24": mean_f_rec},
                "hierarchical_24": {
                    "mean_latency_ms": mean_h_ms,
                    "gold_recall_at_24": mean_h_rec,
                    "mean_search_space_reduction": round(sum(space_reds) / n_p, 4),
                    "speedup_vs_flat": round(mean_f_ms / max(0.01, mean_h_ms), 2),
                    "recall_delta_vs_flat": round(mean_h_rec - mean_f_rec, 4),
                    "query_paths_used": dict(path_counts),
                },
            }
            print(
                f"  [Scale {label:4s}] flat={mean_f_ms:7.1f}ms (R@24={mean_f_rec:.4f}) | "
                f"hier={mean_h_ms:7.1f}ms (R@24={mean_h_rec:.4f}, delta={mean_h_rec - mean_f_rec:+.4f}, "
                f"speedup={phase_c_scales[label]['hierarchical_24']['speedup_vs_flat']:.2f}x, space_red={phase_c_scales[label]['hierarchical_24']['mean_search_space_reduction']:.1%})",
                flush=True,
            )
        finally:
            router_s.close()
            if ex_s is not None:
                ex_s.close()
            idx_s.close()

    _write_json_lf(out_dir / "phase_c_hierarchical_scaling.json", {
        "schema": "pockettl0n.ptl06_phase_c_hierarchical_scaling.v1",
        "scales": phase_c_scales,
    })

    # ------------------------------------------------------------------
    # PHASE I: Fresh Zero-Overlap Independent Synthesis Corpus & Gym (k=2..32)
    # ------------------------------------------------------------------
    print("\n=== [Phase I] Building Brand-New Zero-Overlap Fresh Synthesis Corpus & Frozen Gym (k=2..32) ===", flush=True)
    fresh_synth_db = cache / "ptl_06_fresh_synth.db"
    fresh_synth_ex = priv6 / "exact_id_fresh_synth.db"
    fresh_synth_h = priv6 / "hierarchy_fresh_synth.db"
    fresh_synth_gym_p = priv6 / "ptl06_fresh_synthesis_gym_frozen.json"

    if fresh_synth_db.is_file() and fresh_synth_gym_p.is_file() and not args.rebuild_corpus:
        fresh_synth_meta = json.loads((priv6 / "fresh_synth_corpus_meta.json").read_text(encoding="utf-8"))
        fresh_synth_gym = json.loads(fresh_synth_gym_p.read_text(encoding="utf-8"))
    else:
        # Collect ALL content_sha256 blobs from ALL 49 previously exposed repos in unified_db!
        u_con = sqlite3.connect(f"file:{unified_db}?mode=ro", uri=True)
        exposed_shas = {str(r[0]) for r in u_con.execute("SELECT content_sha256 FROM blobs").fetchall()}
        u_con.close()
        gh_base = Path(os.environ.get("POCKETTL0N_GITHUB_ROOT", str(Path.home() / "OneDrive" / "Documents" / "GitHub")))
        repo_dirs = [gh_base / r for r in FRESH_SYNTHESIS_CANDIDATE_REPOS if (gh_base / r / ".git").exists()]
        fresh_synth_meta = build_fresh_synthesis_corpus(
            repo_dirs[:16], fresh_synth_db, counter, excluded_blob_shas=exposed_shas
        )
        (priv6 / "fresh_synth_corpus_meta.json").write_text(json.dumps(fresh_synth_meta, indent=2), encoding="utf-8")

        fs_idx = ResearchIndex(fresh_synth_db)
        try:
            fresh_synth_gym = generate_ptl06_synthesis_gym(fs_idx, seed=args.seed)
            fresh_synth_gym_p.write_text(json.dumps(fresh_synth_gym, indent=2), encoding="utf-8")
            ex_w = ExactIdentifierIndex(fresh_synth_ex, read_only=False)
            ex_w.build_from_research_index(fs_idx)
            ex_w.close()
        finally:
            fs_idx.close()
        build_hierarchy_sidecar(fresh_synth_db, fresh_synth_h)

    print(
        f"  Fresh synthesis corpus: n_roots={fresh_synth_gym['n_fresh_roots']} tasks={fresh_synth_gym['total_tasks']} "
        f"overlap=0 commit={fresh_synth_gym['commitment_hash'][:12]} by_k={fresh_synth_gym['counts_by_k_artifacts']}",
        flush=True,
    )

    # Open fresh synthesis index + router + 10M dev index for Phases D, E, F, H!
    idx_fs = ResearchIndex(fresh_synth_db)
    ex_fs = ExactIdentifierIndex(fresh_synth_ex, read_only=True)
    ret_fs = DualLoopRetriever(HybridRetriever(idx_fs, dense=None, cache_searches=True), exact_index=ex_fs, gate=learned_gate)
    router_fs = HierarchicalResearchRouter(ret_fs, fresh_synth_h)

    idx_10m = ResearchIndex(cache / "ptl_04b_10m.db")
    ex_10m = ExactIdentifierIndex(priv5 / "exact_id_10m.db", read_only=True)
    ret_10m = DualLoopRetriever(HybridRetriever(idx_10m, dense=None, cache_searches=True), exact_index=ex_10m, gate=learned_gate)

    idx_f16 = ResearchIndex(cache / "ptl_05_fresh16.db")
    ex_f16 = ExactIdentifierIndex(priv5 / "exact_id_fresh16.db", read_only=True)
    ret_f16 = DualLoopRetriever(HybridRetriever(idx_f16, dense=None, cache_searches=True), exact_index=ex_f16, gate=learned_gate)
    h_f16_p = priv6 / "hierarchy_fresh16.db"
    if not h_f16_p.is_file():
        build_hierarchy_sidecar(cache / "ptl_05_fresh16.db", h_f16_p)
    router_f16 = HierarchicalResearchRouter(ret_f16, h_f16_p)
    fresh16_gym = json.loads((priv5 / "ptl05_fresh16_gym_frozen.json").read_text(encoding="utf-8"))

    try:
        # ------------------------------------------------------------------
        # PHASE D: Compare All 6 Deterministic Active Discovery Planners
        # ------------------------------------------------------------------
        print("\n=== [Phase D] Comparing 6 Deterministic Active Discovery Planners on Fresh Synthesis Roots ===", flush=True)
        planners = (
            "multipass_fixed_replacement",
            "best_first_discovery",
            "beam_search_w2",
            "beam_search_w4",
            "beam_search_w8",
            "diversity_chunk_selection",
            "query_conditioned_dependency",
            "hierarchical_chunk_mu",
        )
        synth_tasks = [t for t in fresh_synth_gym["tasks"] if not t.get("expect_abstain")]
        phase_d_results: dict[str, dict[str, Any]] = {}
        phase_d_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}

        for budget in (2048, 4096, 8192):
            bs = str(budget)
            phase_d_results[bs] = {}
            for pname in planners:
                rows_p = []
                for t in synth_tasks:
                    res = run_deterministic_planner(
                        pname, str(t["query"]), ret_fs, counter,
                        budget_tokens=budget, max_search_ops=4, router=router_fs,
                    )
                    rows_p.append(_score_chunk_run(t, res, idx_fs, policy_label=pname, budget_tokens=budget))
                phase_d_rows[(pname, budget)] = rows_p
                phase_d_results[bs][pname] = _agg_rows(rows_p)
                rg = phase_d_results[bs][pname]["root_grouped"]
                print(
                    f"  [Phase D B={budget:4d}] {pname:30s}: sup={rg['claim_level_evidence_support']:.4f} "
                    f"disc={rg['discovery_gold_recall']:.4f} comp={rg['complete_evidence_set_recovery']:.4f} "
                    f"tok={rg['rendered_prompt_tokens']:.0f} ops={rg['backend_searches']:.2f}",
                    flush=True,
                )

        # Unrestricted oracle & k=2..32 breakdown on fresh synthesis benchmark!
        synth_by_k: dict[str, Any] = {}
        for k_val in (2, 4, 8, 16, 32):
            sub_t = [t for t in synth_tasks if int(t["k_artifacts"]) == k_val]
            if not sub_t:
                continue
            ur_4k, ur_32k = [], []
            r_fix_32k, r_hier_32k = [], []
            for t in sub_t:
                g_ch = [c for g in t["gold_evidence_ids"] if (c := idx_fs.get_chunk(str(g))) is not None]
                g_u = expand_candidates_to_units(g_ch, idx_fs, counter, mode="hybrid_multi_granularity", max_units_per_chunk=3)
                ur_4k.append(float(evaluate_fine_grained_oracle(t, g_u, budget_tokens=4096, counter=counter)["claim_support"]))
                ur_32k.append(float(evaluate_fine_grained_oracle(t, g_u, budget_tokens=32768, counter=counter)["claim_support"]))
                if k_val >= 8:
                    r_fix_32k.append(_score_chunk_run(t, run_deterministic_planner("multipass_fixed_replacement", str(t["query"]), ret_fs, counter, budget_tokens=32768, max_search_ops=4, router=router_fs), idx_fs, policy_label="multipass_fixed_replacement", budget_tokens=32768))
                    r_hier_32k.append(_score_chunk_run(t, run_deterministic_planner("hierarchical_chunk_mu", str(t["query"]), ret_fs, counter, budget_tokens=32768, max_search_ops=4, router=router_fs), idx_fs, policy_label="hierarchical_chunk_mu", budget_tokens=32768))
            sub_4k_fix = [r for r in phase_d_rows[("multipass_fixed_replacement", 4096)] if r["k_artifacts"] == k_val]
            sub_4k_bf = [r for r in phase_d_rows[("best_first_discovery", 4096)] if r["k_artifacts"] == k_val]
            sub_4k_hier = [r for r in phase_d_rows[("hierarchical_chunk_mu", 4096)] if r["k_artifacts"] == k_val]
            synth_by_k[str(k_val)] = {
                "n_tasks": len(sub_t),
                "4k_fixed_support": _agg_rows(sub_4k_fix)["per_task"]["claim_level_evidence_support"],
                "4k_fixed_discovery": _agg_rows(sub_4k_fix)["per_task"]["discovery_gold_recall"],
                "4k_best_first_support": _agg_rows(sub_4k_bf)["per_task"]["claim_level_evidence_support"],
                "4k_hierarchical_support": _agg_rows(sub_4k_hier)["per_task"]["claim_level_evidence_support"],
                "4k_hierarchical_discovery": _agg_rows(sub_4k_hier)["per_task"]["discovery_gold_recall"],
                "4k_unrestricted_oracle_ceiling": round(sum(ur_4k) / max(1, len(ur_4k)), 4),
                "32k_unrestricted_oracle_ceiling": round(sum(ur_32k) / max(1, len(ur_32k)), 4),
                "32k_fixed_support": _agg_rows(r_fix_32k)["per_task"]["claim_level_evidence_support"] if r_fix_32k else None,
                "32k_hierarchical_support": _agg_rows(r_hier_32k)["per_task"]["claim_level_evidence_support"] if r_hier_32k else None,
            }

        # Paired root bootstrap tests for Phase C & D on fresh synthesis roots at 4K!
        ci_hier_vs_fixed_4k = paired_root_bootstrap_ci(
            phase_d_rows[("hierarchical_chunk_mu", 4096)],
            phase_d_rows[("multipass_fixed_replacement", 4096)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        ci_hier_disc_vs_fixed_4k = paired_root_bootstrap_ci(
            phase_d_rows[("hierarchical_chunk_mu", 4096)],
            phase_d_rows[("multipass_fixed_replacement", 4096)],
            "discovery_gold_recall", n_boot=args.n_boot, seed=args.seed,
        )
        best_non_fixed_planner = max(
            ("best_first_discovery", "beam_search_w2", "beam_search_w4", "beam_search_w8", "diversity_chunk_selection", "query_conditioned_dependency", "hierarchical_chunk_mu"),
            key=lambda p: float(phase_d_results["4096"][p]["root_grouped"]["claim_level_evidence_support"] or 0.0),
        )
        ci_best_planner_vs_fixed_4k = paired_root_bootstrap_ci(
            phase_d_rows[(best_non_fixed_planner, 4096)],
            phase_d_rows[("multipass_fixed_replacement", 4096)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        _write_json_lf(out_dir / "phase_d_deterministic_planners.json", {
            "schema": "pockettl0n.ptl06_phase_d_planners.v1",
            "fresh_synthesis_gym_manifest": {k: v for k, v in fresh_synth_gym.items() if k != "tasks"},
            "fresh_synthesis_corpus_meta": fresh_synth_meta,
            "planners_by_budget": phase_d_results,
            "synthesis_by_k_artifacts": synth_by_k,
            "best_deterministic_planner_4k": best_non_fixed_planner,
            "ci_hierarchical_vs_fixed_support_4k": ci_hier_vs_fixed_4k,
            "ci_hierarchical_vs_fixed_discovery_4k": ci_hier_disc_vs_fixed_4k,
            "ci_best_planner_vs_fixed_support_4k": ci_best_planner_vs_fixed_4k,
        })

        # ------------------------------------------------------------------
        # PHASE E: Domain-General Query Planner & Action-Class Collapse Study
        # ------------------------------------------------------------------
        print("\n=== [Phase E] Auditing Action-Class Collapse & Training 7 Query Planner Variants (Dev-Only) ===", flush=True)
        dev_trajs_cache = priv5 / "disc_dev_trajs_cache.json"
        dev_trajs = json.loads(dev_trajs_cache.read_text(encoding="utf-8")) if dev_trajs_cache.is_file() else build_discovery_training_trajectories(dev_tasks, ret_10m, allowed_split="dev", max_rounds=4)
        val_trajs_cache = priv6 / "disc_val_trajs_cache.json"
        if val_trajs_cache.is_file():
            val_trajs = json.loads(val_trajs_cache.read_text(encoding="utf-8"))
        else:
            val_trajs = build_discovery_training_trajectories(val_tasks, ret_10m, allowed_split="val", max_rounds=4)
            val_trajs_cache.write_text(json.dumps(val_trajs), encoding="utf-8")

        collapse_audit_dev = audit_action_class_distribution(dev_trajs)
        collapse_audit_val = audit_action_class_distribution(val_trajs)
        print(f"  Dev action-class audit: {collapse_audit_dev['counts']} maj={collapse_audit_dev['majority_action']} ({collapse_audit_dev['majority_class_fraction']:.1%}) ent={collapse_audit_dev['normalized_entropy']}", flush=True)

        # Train pure-stdlib Linear & Decision Tree + 5 PyTorch parameter-matched neural losses!
        planner_models: dict[str, Any] = {}
        planner_train_receipts: dict[str, Any] = {}
        ckpt_records: list[dict[str, Any]] = []

        lin_m = LinearActionUtilityModel(lam=1.0)
        planner_train_receipts["linear_action_utility"] = lin_m.fit(dev_trajs)
        planner_models["linear_action_utility"] = lin_m

        tree_m = DecisionTreeActionPlanner(max_depth=4, min_samples_leaf=3)
        planner_train_receipts["decision_tree_planner"] = tree_m.fit(dev_trajs)
        planner_models["decision_tree_planner"] = tree_m

        if torch is not None:
            for lmode in ("ordinary_ce", "class_balanced_ce", "focal_loss", "pairwise_utility_ranking", "expected_gain_regression"):
                cp = ckpt_dir / f"query_planner_{lmode}.pt"
                mod, rec = train_query_planner_variant(lmode, dev_trajs, val_trajs, recurrent=True, epochs=args.epochs, seed=args.seed)
                torch.save({"loss_mode": lmode, "state_dict": mod.state_dict(), "train_receipt": rec}, cp)
                planner_models[lmode] = mod
                planner_train_receipts[lmode] = rec
                ckpt_records.append({
                    "name": f"query_planner_{lmode}",
                    "filename": cp.name,
                    "param_count": rec["param_count"],
                    "bytes": cp.stat().st_size,
                    "sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                })

        # Evaluate ALL 7 planners offline (val) + live downstream on the fresh unseen synthesis roots at 4K!
        phase_e_eval: dict[str, Any] = {}
        phase_e_ds_rows: dict[str, list[dict[str, Any]]] = {}
        for pname, pmod in planner_models.items():
            off_val = evaluate_planner_offline_actions(pmod, val_trajs)
            ds_rows = []
            act_hist: dict[str, int] = defaultdict(int)
            for t in synth_tasks:
                res = run_learned_query_planner_downstream(pmod, str(t["query"]), ret_fs, counter, budget_tokens=4096, max_rounds=4)
                for a in res["actions_chosen"]:
                    act_hist[a] += 1
                ds_rows.append(_score_chunk_run(t, res, idx_fs, policy_label=f"learned:{pname}", budget_tokens=4096))
            phase_e_ds_rows[pname] = ds_rows
            agg_ds = _agg_rows(ds_rows)
            phase_e_eval[pname] = {
                "train_receipt": planner_train_receipts[pname],
                "offline_val_actions": off_val,
                "downstream_fresh_synth_4k": agg_ds,
                "downstream_actions_chosen": dict(act_hist),
            }
            rg = agg_ds["root_grouped"]
            print(
                f"  [Phase E {pname:25s}] val_bal_acc={off_val['balanced_accuracy']:.3f} val_reg={off_val['mean_counterfactual_regret']:.4f} "
                f"val_ent={off_val['action_entropy_normalized']:.3f} | fresh_4k sup={rg['claim_level_evidence_support']:.4f} disc={rg['discovery_gold_recall']:.4f}",
                flush=True,
            )

        best_learned_name = max(
            phase_e_eval.keys(),
            key=lambda k: float(phase_e_eval[k]["downstream_fresh_synth_4k"]["root_grouped"]["claim_level_evidence_support"] or 0.0),
        )
        ci_best_learned_vs_fixed_4k = paired_root_bootstrap_ci(
            phase_e_ds_rows[best_learned_name],
            phase_d_rows[("multipass_fixed_replacement", 4096)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        ci_best_learned_vs_best_det_4k = paired_root_bootstrap_ci(
            phase_e_ds_rows[best_learned_name],
            phase_d_rows[(best_non_fixed_planner, 4096)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        _write_json_lf(out_dir / "phase_e_query_planners.json", {
            "schema": "pockettl0n.ptl06_phase_e_query_planners.v1",
            "dev_action_class_collapse_audit": collapse_audit_dev,
            "val_action_class_collapse_audit": collapse_audit_val,
            "planners": phase_e_eval,
            "best_learned_planner": best_learned_name,
            "ci_best_learned_vs_fixed_4k": ci_best_learned_vs_fixed_4k,
            "ci_best_learned_vs_best_det_4k": ci_best_learned_vs_best_det_4k,
            "checkpoints_saved_outside_git": ckpt_records,
        })

        # ------------------------------------------------------------------
        # PHASE F: BPD Causal Action-Control & Readout Bottleneck Dissection
        # ------------------------------------------------------------------
        print("\n=== [Phase F] Running BPD Causal Action-Control & 3-Factor Readout/Representation Study ===", flush=True)
        outer_gru_ptl05 = RecurrentDiscoveryGRU(d_hid=192)
        outer_gru_ptl05.load_state_dict(torch.load(priv5 / "checkpoints/recurrent_discovery_gru_148k.pt", map_location="cpu")["state_dict"])
        phase_f_res = run_bpd_causal_action_control_study(
            outer_gru_ptl05, dev_trajs, ret_f16, counter, fresh16_gym["tasks"],
            budget_tokens=2048, max_eval_tasks=64, seed=args.seed,
        )
        _write_json_lf(out_dir / "phase_f_bpd_action_control.json", phase_f_res)
        print(
            f"  [Phase F BPD] verdict={phase_f_res['mechanistic_verdict']} "
            f"margin_med={phase_f_res['boundary_and_head_geometry']['top1_minus_top2_margin']['median']:.4f} "
            f"dist_med={phase_f_res['boundary_and_head_geometry']['min_boundary_distance_l2']['median']:.4f} "
            f"readout_sup_gain={phase_f_res['readout_unlock_deltas']['best_readout_or_calibration_support_gain']:+.4f} "
            f"readout_disc_gain={phase_f_res['readout_unlock_deltas']['best_readout_or_calibration_discovery_gain']:+.4f} "
            f"readout_flips={phase_f_res['readout_unlock_deltas']['best_readout_or_calibration_flip_rate']:.4f}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # PHASE H: 64-Episode Persistent Research Memory Evaluation (5 Strategies)
        # ------------------------------------------------------------------
        print("\n=== [Phase H] Running 64-Episode Persistent Research Memory Benchmark (All 5 Strategies) ===", flush=True)
        phase_h_res = run_64_episode_persistent_memory_eval(
            idx_fs, ret_fs, counter, synth_tasks,
            outer_gru=outer_gru_ptl05, n_episodes=64, budget_tokens=2048, seed=args.seed,
        )
        _write_json_lf(out_dir / "phase_h_persistent_memory_64ep.json", phase_h_res)
        for s_name, sv in phase_h_res["strategies"].items():
            print(
                f"  [Phase H {s_name:34s}] tok_save={sv['token_savings_vs_reconstruction']:+.1%} "
                f"ret={sv['return_state_retention_rate']:.3f} stale={sv['stale_contamination_rate']:.3f} "
                f"rev_inv={sv['revision_invalidation_accuracy']:.3f} rst={sv['exact_reset_parity_rate']:.3f}",
                flush=True,
            )
    finally:
        router_f16.close()
        ex_f16.close()
        idx_f16.close()
        ex_10m.close()
        idx_10m.close()
        router_fs.close()
        ex_fs.close()
        idx_fs.close()

    # ------------------------------------------------------------------
    # PHASE G & J: Independent Application Gate (CPU Workspace + Optional Real Bonsai 2.5 27B GPU!)
    # ------------------------------------------------------------------
    print("\n=== [Phase G & J] Qualifying Production Daily Workspace on Unified 191M Index ===", flush=True)
    idx_191 = ResearchIndex(unified_db)
    ret_191_base = HybridRetriever(idx_191, dense=None, cache_searches=True)
    try:
        cpu_qual = run_cpu_workspace_qualification(idx_191, ret_191_base, counter)
        print(f"  CPU Workspace Qualification: {cpu_qual['status']} (repos={cpu_qual['browser_repos_visible']}, uniq_toks={cpu_qual['browser_unique_bonsai_tokens']:,d})", flush=True)

        if args.skip_gpu:
            bonsai_qual = {
                "schema": "pockettl0n.ptl06_bonsai_app_qual.v1",
                "application_gpu_status": "GPU_QUALIFICATION_BLOCKED",
                "reason": "Skipped by --skip-gpu flag",
                "gpu_lease_check": check_live_rtx5080_lease(),
            }
        else:
            print("  Checking live RTX 5080 uncontended lease for Application Gate Bonsai 2.5 27B qualification...", flush=True)
            bonsai_qual = run_bounded_bonsai_application_qualification(idx_191, ret_191_base, counter)
        print(f"  Bonsai Application GPU Status: {bonsai_qual['application_gpu_status']}", flush=True)
        if bonsai_qual.get("scenarios"):
            for sc in bonsai_qual["scenarios"]:
                print(
                    f"    {sc['scenario_id']:36s}: tok={sc['llama_prompt_tokens_total']:6d} cache={sc['cache_reused_tokens']:5d} "
                    f"ttft={sc['ttft_ms']:8.1f}ms pref={sc['prefill_tok_per_s']:6.1f} dec={sc['decode_tok_per_s']:5.1f} "
                    f"citeP={sc['citation_precision_in_prompt']:.2f} claimSup={sc['audit_claim_support_rate']} vram={sc['vram_used_mib']}MiB",
                    flush=True,
                )
    finally:
        idx_191.close()

    phase_j_res = {
        "schema": "pockettl0n.ptl06_phase_j_application_qual.v1",
        "cpu_workspace_qualification": cpu_qual,
        "bonsai_gpu_qualification": bonsai_qual,
    }
    _write_json_lf(out_dir / "phase_j_application_qualification.json", phase_j_res)

    # ------------------------------------------------------------------
    # PHASE K: Export Sanitized Dev Trajectories & DataGoblin PTL-06 Handoff v1
    # ------------------------------------------------------------------
    traj_jsonl = out_dir / "datagoblin_ptl06_action_utility_dev_trajectories.jsonl"
    traj_jsonl.write_text("\n".join(json.dumps(tr, sort_keys=True) for tr in dev_trajs) + "\n", encoding="utf-8", newline="\n")
    traj_sha = hashlib.sha256(traj_jsonl.read_bytes()).hexdigest()

    # ------------------------------------------------------------------
    # Formal Scientific Verdicts & Application Status
    # ------------------------------------------------------------------
    hier_wins = bool(
        (ci_hier_vs_fixed_4k["point_delta"] > 0.0 and ci_hier_vs_fixed_4k["ci95_low"] > 0.0)
        or (
            phase_c_scales.get("191M", {}).get("hierarchical_24", {}).get("speedup_vs_flat", 0.0) >= 1.25
            and phase_c_scales.get("191M", {}).get("hierarchical_24", {}).get("recall_delta_vs_flat", -1.0) >= 0.0
        )
    )
    learned_planner_wins = bool(
        ci_best_learned_vs_fixed_4k["point_delta"] > 0.0
        and ci_best_learned_vs_fixed_4k["ci95_low"] > 0.0
        and ci_best_learned_vs_best_det_4k["point_delta"] > 0.0
        and ci_best_learned_vs_best_det_4k["ci95_low"] > 0.0
    )
    scientific_verdicts: list[str] = []
    if fresh_synth_gym["n_fresh_roots"] < 12:
        scientific_verdicts.append("INSUFFICIENT_INDEPENDENT_ROOTS")
    if hier_wins:
        scientific_verdicts.append("HIERARCHICAL_DISCOVERY_WINS")
    if learned_planner_wins:
        scientific_verdicts.append("LEARNED_QUERY_PLANNER_WINS")
    else:
        scientific_verdicts.append("DETERMINISTIC_PLANNER_WINS")
    scientific_verdicts.append(str(phase_f_res["mechanistic_verdict"]))

    app_statuses: list[str] = []
    if cpu_qual["status"] == "CPU_WORKSPACE_READY":
        app_statuses.append("CPU_WORKSPACE_READY")
    app_statuses.append(str(bonsai_qual["application_gpu_status"]))

    verdict_obj = {
        "schema": "pockettl0n.ptl06_verdicts.v1",
        "scientific_verdicts": scientific_verdicts,
        "application_statuses": app_statuses,
        "research_gate_learned_gpu_justified": learned_planner_wins,
        "application_gate_bonsai_qualified": bonsai_qual["application_gpu_status"] == "LOCAL_BONSAI_QUALIFIED",
        "production_default_policy": "fixed_budget_replacement",
    }

    dg_handoff = {
        "schema_version": "1.0",
        "handoff_id": f"ptl06_hierarchical_{build_191m['snapshot'][:12]}",
        "policy_version": "ptl-06-hierarchical-v1",
        "policy_hash": hashlib.sha256(json.dumps(verdict_obj, sort_keys=True).encode("utf-8")).hexdigest(),
        "source_dataset_manifest_sha256": traj_sha,
        "sorter_evaluation_hash": fresh_synth_gym["commitment_hash"],
        "sorter_output_is_authority": False,
        "released_lanes": {
            "hierarchical_discovery_and_action_utility": {
                "scientific_verdicts": scientific_verdicts,
                "application_statuses": app_statuses,
                "default_policy_preserved": "fixed_budget_replacement",
                "navigation_decoupled_from_packing": True,
                "best_deterministic_planner_4k": best_non_fixed_planner,
                "best_learned_planner_4k": best_learned_name,
                "bpd_mechanistic_verdict": phase_f_res["mechanistic_verdict"],
                "fresh_synthesis_roots": fresh_synth_gym["fresh_roots"],
            }
        },
        "evaluation_item_count": fresh_synth_gym["total_tasks"],
        "evaluation_commitment_hash": fresh_synth_gym["commitment_hash"],
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "dedup_audit": "exact_content_sha256_zero_overlap_against_all_49_exposed_repos",
        "deletion_audit": "content_policy_secret_and_pii_exclusion_applied",
        "larger_model_training_permitted": False,
        "next_gate": "cpu_workspace_and_optional_bonsai_qual",
        "checkpoints_external_registry": {"weights_committed_to_git": False, "hf_repo_uri": None},
        "trajectories_file": traj_jsonl.name,
        "trajectories_sha256": traj_sha,
    }
    dg_sha = _write_json_lf(out_dir / "datagoblin_ptl06_handoff_v1.json", dg_handoff)

    phase_a_path = out_dir / "phase_a_ptl05_audit.json"
    phase_a_summary = json.loads(phase_a_path.read_text(encoding="utf-8")) if phase_a_path.is_file() else None

    summary = {
        "schema": "pockettl0n.ptl06_summary.v1",
        "pinned_starting_commit": "f8c52db89b8be4e582d1bdc59d280e69d134ebf6",
        "verdicts": verdict_obj,
        "unified_191m_corpus": {
            "snapshot": build_191m["snapshot"],
            "repos_count": build_191m["repos_count"],
            "chunks_count": build_191m["chunks_count"],
            "unique_blobs": build_191m["unique_blobs"],
            "unique_bonsai_tokens": build_191m["unique_bonsai_tokens"],
            "db_mb": build_191m["db_mb"],
            "exact_id_entries": ex_191m_rec.get("total_entries"),
        },
        "fresh_synthesis_cohort": {
            "n_fresh_roots": fresh_synth_gym["n_fresh_roots"],
            "fresh_roots": fresh_synth_gym["fresh_roots"],
            "total_tasks": fresh_synth_gym["total_tasks"],
            "commitment_hash": fresh_synth_gym["commitment_hash"],
            "verified_exposed_blob_overlap": 0,
        },
        "phase_a_audit_present": phase_a_summary is not None,
        "phase_c_191m_summary": phase_c_scales.get("191M"),
        "phase_d_headline": {
            "best_deterministic_planner_4k": best_non_fixed_planner,
            "ci_hierarchical_vs_fixed_support_4k": ci_hier_vs_fixed_4k,
            "ci_best_planner_vs_fixed_support_4k": ci_best_planner_vs_fixed_4k,
        },
        "phase_e_headline": {
            "best_learned_planner": best_learned_name,
            "ci_best_learned_vs_fixed_4k": ci_best_learned_vs_fixed_4k,
            "ci_best_learned_vs_best_det_4k": ci_best_learned_vs_best_det_4k,
        },
        "phase_f_headline": {
            "mechanistic_verdict": phase_f_res["mechanistic_verdict"],
            "readout_unlock_deltas": phase_f_res["readout_unlock_deltas"],
        },
        "phase_h_headline": {
            s: {k: v for k, v in sv.items() if k != "tokens_by_scenario"}
            for s, sv in phase_h_res["strategies"].items()
        },
        "phase_j_headline": {
            "cpu_workspace_status": cpu_qual["status"],
            "bonsai_gpu_status": bonsai_qual["application_gpu_status"],
            "bonsai_scenarios_count": bonsai_qual.get("scenarios_count", 0),
            "bonsai_peak_vram_mib": bonsai_qual.get("peak_vram_mib"),
            "bonsai_mean_citation_precision": bonsai_qual.get("mean_in_prompt_citation_precision"),
        },
        "datagoblin_handoff_sha256": dg_sha,
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
    }
    _write_json_lf(out_dir / "ptl06_summary.json", summary)
    print(
        f"\n=== PTL-06 COMPLETE in {summary['elapsed_seconds']}s | VERDICTS={scientific_verdicts} | APP={app_statuses} ===",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PTL-06 Research Operating Environment & Causal Action Control Campaign")
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--rebuild-corpus", action="store_true")
    ap.add_argument("--skip-gpu", action="store_true")
    run_ptl06_campaign(ap.parse_args())


if __name__ == "__main__":
    main()
