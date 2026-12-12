"""PTL-04A End-to-End CPU Campaign Runner — Oracle-Guided Research Memory Compression.

Executes Phases A-G strictly on CPU (zero GPU inference) across the frozen 4-way
custody splits (dev / val / regression / fresh_confirmation) and 1M-101M genuine
Bonsai-token SSD corpora:
  1. Phase A: 6-way oracle gap decomposition (discovery, ranking, redundancy,
     excessive chunk granularity, packing inefficiency, missing dependency edges).
  2. Phase B: Multi-granularity evidence comparison across 512..8K budgets with
     strict visible-span citation verification (never crediting omitted parent text).
  3. Phase C: Train & compare all 6 selectors (marginal utility/token, greedy coverage,
     linear ranker on 95 PTL-03R dev trajectories + dev units, small MLP, recurrent GRU,
     PocketGoblin router adapter) strictly on dev roots (val early stopping).
  4. Phase D: 1M -> 10M -> 30M -> 101M genuine Bonsai-token CPU/SSD/NPU retrieval &
     hard-distractor degradation benchmark (identifier-aware sparse vs unweighted dense).
  5. Phase E: Independent confirmation answering the primary question:
     Can a learned 1K-2K selector recover 4K fixed_budget_replacement support?
  6. Phases F & G: DataGoblin regret export & formal CPU compute decision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .evidence_units import (
    GRANULARITY_MODES,
    UNIT_TYPES,
    expand_candidates_to_units,
    score_unit_packet_against_task,
)
from .gpu_harness_v2 import GpuLeaseSpec, verify_uncontended_gpu_lease
from .identifier_retrieval import (
    LearnedRetrievalGate,
    conditional_fused_search,
    evaluate_hard_negative_stress_cases,
    search_char_ngram,
)
from .pareto_eval import aggregate_cpu_rows, paired_root_bootstrap_ci, score_cpu_packet_against_task
from .policies import ControllerConfig, run_policy
from .ptl04a_compression import (
    GRUUnitPolicySelector,
    LinearUnitAndActionRanker,
    MLPUnitSelector,
    PTL04A_BUDGETS,
    build_unit_training_examples,
    compute_ptl04a_verdict,
    decompose_oracle_gap,
    evaluate_fine_grained_oracle,
    export_datagoblin_ptl04a_bundle,
    select_greedy_coverage_maximization,
    select_marginal_utility_per_token,
    select_pocketgoblin_unit_router,
    select_torch_unit_packet,
    train_torch_unit_selector,
)
from .qualify_bonsai import query_nvidia_smi
from .recurrent_selector import count_parameters
from .retrieval import DenseIndex, HybridRetriever
from .store import ResearchIndex
from .tokenizer import load_bonsai_tokenizer


def _write_json_lf(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _aggregate_unit_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Root-grouped and per-task aggregates matching pareto_eval conventions."""
    by_root: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by_root.setdefault(str(r["research_root"]), []).append(r)

    metrics = (
        "gold_evidence_recall",
        "discovery_gold_recall",
        "visible_fact_coverage",
        "claim_level_evidence_support",
        "complete_evidence_set_recovery",
        "irrelevant_evidence_density",
        "current_revision_recovery",
        "false_abstention_rate_on_answerable",
        "abstention_accuracy",
        "rendered_prompt_tokens",
        "selected_unit_count",
        "latency_ms",
    )

    def _avg(sub: Sequence[Mapping[str, Any]], k: str) -> float | None:
        vals = [float(x[k]) for x in sub if x.get(k) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    per_task = {k: _avg(rows, k) for k in metrics}
    root_agg: dict[str, Any] = {"n_roots": len(by_root), "roots": sorted(by_root.keys())}
    for k in metrics:
        r_means = [_avg(rlist, k) for rlist in by_root.values()]
        valid = [v for v in r_means if v is not None]
        root_agg[k] = round(sum(valid) / len(valid), 4) if valid else None
    return {"root_grouped": root_agg, "per_task": per_task}


def _probe_hardware_accelerators() -> dict[str, Any]:
    """Read-only probe of CPU/SSD/NPU runtime availability without touching GPU."""
    import os
    import platform

    out: dict[str, Any] = {
        "cpu_logical_cores": os.cpu_count() or 1,
        "platform": platform.platform(),
        "gpu_interference": False,
        "npu_runtime_available": False,
        "npu_providers": [],
    }
    for pkg in ("onnxruntime", "openvino"):
        try:
            mod = __import__(pkg)
            if pkg == "onnxruntime":
                provs = list(mod.get_available_providers())
                out["onnxruntime_providers"] = provs
                if any(p in provs for p in ("QNNExecutionProvider", "OpenVINOExecutionProvider", "DmlExecutionProvider")):
                    out["npu_runtime_available"] = True
                    out["npu_providers"].extend(provs)
            elif pkg == "openvino":
                devs = list(mod.Core().available_devices)
                out["openvino_devices"] = devs
                if any("NPU" in d for d in devs):
                    out["npu_runtime_available"] = True
                    out["npu_providers"].extend(devs)
        except Exception:
            out[f"{pkg}_status"] = "not_installed"
    return out


def run_ptl04a_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise RuntimeError("PyTorch required to train MLP and GRU selectors in PTL-04A campaign")
    t_all = time.perf_counter()

    db_10m = Path(args.db_10m)
    dense_10m_dir = Path(args.dense_10m) if args.dense_10m else None
    cache_dir = Path(args.cache_dir)
    frozen_gym_path = Path(args.frozen_gym)
    ptl03r_dev_traj = Path(args.ptl03r_dev_trajectories)
    ptl04b_results_dir = Path(args.ptl04b_results_dir)
    out_dir = Path(args.out_dir)
    private_out_dir = Path(args.private_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    private_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = private_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gym = json.loads(frozen_gym_path.read_text(encoding="utf-8"))
    id_eval_04b = json.loads((ptl04b_results_dir / "identifier_retrieval_eval.json").read_text(encoding="utf-8"))
    learned_gate = LearnedRetrievalGate.from_dict(id_eval_04b["gate_dev_training"]["gate_params"])

    all_tasks = list(gym["tasks"])
    dev_tasks = [t for t in all_tasks if t["split"] == "dev"]
    val_tasks = [t for t in all_tasks if t["split"] == "val"]
    reg_tasks = [t for t in all_tasks if t["split"] == "regression"]
    fresh_tasks = [t for t in all_tasks if t["split"] == "fresh_confirmation"]

    counter = load_bonsai_tokenizer(cache_json=Path(args.tokenizer_cache) if args.tokenizer_cache else None, allow_fallback=True)
    idx_10m = ResearchIndex(db_10m)
    dense_10m = DenseIndex(dense_10m_dir, cache_queries=True) if (dense_10m_dir and dense_10m_dir.exists()) else None
    ret_10m = HybridRetriever(idx_10m, dense=dense_10m, cache_searches=True)
    known_repos = [r["repo"] for r in idx_10m.db.execute("SELECT repo FROM projects").fetchall()]
    cfg = ControllerConfig()

    try:
        print(
            f"[1/6] Loaded frozen 4-way gym ({gym['commitment_hash'][:12]}): "
            f"dev={len(dev_tasks)} val={len(val_tasks)} reg={len(reg_tasks)} fresh={len(fresh_tasks)}",
            flush=True,
        )
        if dense_10m is not None:
            t_pre = time.perf_counter()
            n_pre = dense_10m.precompute_query_vectors([str(t["query"]) for t in all_tasks], batch_size=64)
            print(f"  Batch-encoded {n_pre} unique queries in {time.perf_counter() - t_pre:.1f}s", flush=True)

        # Precompute conditional candidate pools once per task across all 4 splits
        cand_pools: dict[str, list[dict[str, Any]]] = {}
        for t in all_tasks:
            cand_pools[str(t["task_id"])] = conditional_fused_search(
                ret_10m, str(t["query"]), limit=32, gate=learned_gate, known_repos=known_repos
            )["results"]

        # ==================================================================
        # PHASE A: 6-Way Oracle Gap Decomposition across 512..8K (fresh_confirmation)
        # ==================================================================
        print("[2/6] Phase A: Running 6-way oracle gap decomposition (512..8K) on fresh_confirmation...", flush=True)
        fixed_rows_fresh: dict[int, list[dict[str, Any]]] = {}
        fixed_pkts_fresh: dict[int, dict[str, dict[str, Any]]] = {}
        oracle_gap_by_budget: dict[str, Any] = {}

        for b in PTL04A_BUDGETS:
            rows_f = []
            pkts_f: dict[str, dict[str, Any]] = {}
            for t in fresh_tasks:
                res_f = run_policy("fixed_budget_replacement", ret_10m, counter, str(t["query"]), budget_tokens=b, max_budget_tokens=b, cfg=cfg)
                rows_f.append(score_cpu_packet_against_task(t, res_f, idx_10m))
                pkts_f[str(t["task_id"])] = res_f["packet"]
            fixed_rows_fresh[b] = rows_f
            fixed_pkts_fresh[b] = pkts_f
            gap_d = decompose_oracle_gap(
                fresh_tasks, idx_10m, counter,
                cand_pools_by_tid=cand_pools, policy_packets_by_tid=pkts_f, budget_tokens=b,
            )
            oracle_gap_by_budget[str(b)] = gap_d
            gc = gap_d["six_way_gap_components"]
            orc = gap_d["oracles"]
            print(
                f"  [Gap B={b:4d}] UR_chunk={orc['unrestricted_chunk_oracle_recall']:.4f} ({orc['unrestricted_chunk_oracle_mean_tokens']}t) "
                f"UR_unit={orc['unrestricted_unit_oracle_recall']:.4f} ({orc['unrestricted_unit_oracle_mean_tokens']}t) "
                f"CC_chunk={orc['candidate_constrained_chunk_oracle_recall']:.4f} pol={orc['policy_chunk_recall']:.4f} | "
                f"disc_fail={gc['1_candidate_discovery_failure_recall']:.4f} rank_fail={gc['2_candidate_ranking_failure_recall']:.4f} "
                f"red={gc['3_redundant_evidence_token_fraction']:.4f} gran_gain={gc['4_excessive_chunk_granularity_recall_gain']:.4f} "
                f"dep_gap={gc['6_missing_dependency_edge_recall_gap']:.4f}",
                flush=True,
            )

        _write_json_lf(out_dir / "oracle_gap_decomposition.json", {
            "schema": "pockettl0n.ptl04a_oracle_gap_table.v1",
            "split": "fresh_confirmation",
            "by_budget": oracle_gap_by_budget,
        })

        # ==================================================================
        # PHASE B: Evidence Granularity Comparison across 512..8K (fresh_confirmation)
        # ==================================================================
        print("[3/6] Phase B: Comparing all 4 evidence granularities across 512..8K...", flush=True)
        units_cache_fresh: dict[str, dict[str, list[dict[str, Any]]]] = {m: {} for m in GRANULARITY_MODES}
        unit_type_counts: Counter[str] = Counter()
        for mode in GRANULARITY_MODES:
            for t in fresh_tasks:
                tid = str(t["task_id"])
                ulist = expand_candidates_to_units(cand_pools[tid][:28], idx_10m, counter, mode=mode, max_units_per_chunk=6)
                units_cache_fresh[mode][tid] = ulist
                if mode == "hybrid_multi_granularity":
                    for u in ulist:
                        unit_type_counts[str(u["unit_type"])] += 1

        granularity_table: dict[str, dict[str, Any]] = {}
        for mode in GRANULARITY_MODES:
            granularity_table[mode] = {}
            for b in PTL04A_BUDGETS:
                rows_m = []
                for t in fresh_tasks:
                    tid = str(t["task_id"])
                    t0 = time.perf_counter()
                    pkt_u = select_marginal_utility_per_token(
                        str(t["query"]), units_cache_fresh[mode][tid], budget_tokens=b, counter=counter, known_repos=known_repos
                    )
                    dt = (time.perf_counter() - t0) * 1000.0
                    rows_m.append(
                        score_unit_packet_against_task(
                            t, pkt_u, discovered_parent_ids=[str(c["id"]) for c in cand_pools[tid]], latency_ms=dt
                        )
                    )
                granularity_table[mode][str(b)] = _aggregate_unit_rows(rows_m)["root_grouped"]
            print(
                f"  Granularity {mode:26s}: "
                + " ".join(f"{b}={granularity_table[mode][str(b)]['claim_level_evidence_support']:.4f}" for b in PTL04A_BUDGETS),
                flush=True,
            )

        _write_json_lf(out_dir / "granularity_comparison.json", {
            "schema": "pockettl0n.ptl04a_granularity_comparison.v1",
            "unit_type_counts_hybrid_fresh": dict(sorted(unit_type_counts.items())),
            "by_mode_and_budget": granularity_table,
        })

        # ==================================================================
        # PHASE C: Train All 6 Lightweight Selectors STRICTLY on dev!
        # ==================================================================
        print("[4/6] Phase C: Training Linear (95 PTL-03R trajs + dev units), MLP (~65K), and GRU (~185K) strictly on dev...", flush=True)
        dev_unit_ex = build_unit_training_examples(
            dev_tasks, idx_10m, counter, cand_pools_by_tid=cand_pools,
            allowed_split="dev", budgets=(1024, 2048, 4096), known_repos=known_repos,
        )
        val_unit_ex = build_unit_training_examples(
            val_tasks, idx_10m, counter, cand_pools_by_tid=cand_pools,
            allowed_split="val", budgets=(1024, 2048), known_repos=known_repos,
        )

        # Selector 3: Linear Unit + PTL-03R 95-Trajectory Action Ranker (pure Python!)
        lin_ranker = LinearUnitAndActionRanker()
        lin_unit_tr = lin_ranker.fit_unit_ranker(dev_unit_ex, epochs=120, lr=0.35)
        lin_act_tr = lin_ranker.fit_ptl03r_action_ranker(ptl03r_dev_traj) if ptl03r_dev_traj.is_file() else {}

        # Selector 4: Small MLP (~65K params)
        torch.manual_seed(args.seed)
        mlp_model = MLPUnitSelector(d_hid=192)
        mlp_tr = train_torch_unit_selector(mlp_model, dev_unit_ex, val_unit_ex, epochs=args.epochs, batch_size=24, lr=2.5e-3, seed=args.seed)

        # Selector 5: Multi-step Recurrent GRU Policy (~185K params)
        torch.manual_seed(args.seed)
        gru_model = GRUUnitPolicySelector(d_emb=64, d_hid=144, n_steps=3)
        gru_tr = train_torch_unit_selector(gru_model, dev_unit_ex, val_unit_ex, epochs=args.epochs, batch_size=24, lr=2.5e-3, seed=args.seed)

        # Save checkpoints strictly OUTSIDE Git and hash them!
        ckpt_records: list[dict[str, Any]] = [
            {"arch_name": "linear_unit_and_action_ranker", "param_count": lin_ranker.param_count(), "train_receipt": {**lin_unit_tr, **lin_act_tr}}
        ]
        for cname, mod, tr_r in (("mlp_unit_selector", mlp_model, mlp_tr), ("gru_unit_selector", gru_model, gru_tr)):
            cp = ckpt_dir / f"{cname}.pt"
            torch.save({"arch": cname, "state_dict": mod.state_dict(), "train_receipt": tr_r}, cp)
            ckpt_records.append({
                "arch_name": cname,
                "filename": cp.name,
                "param_count": count_parameters(mod),
                "bytes": cp.stat().st_size,
                "sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                "best_val_loss": tr_r["best_val_loss"],
                "train_seconds": tr_r["train_seconds"],
            })
        print(
            f"  Trained Linear (params={lin_ranker.param_count()}, PTL03R_acc={lin_act_tr.get('dev_top1_action_acc')}), "
            f"MLP (params={count_parameters(mlp_model):,d}, val={mlp_tr['best_val_loss']:.4f}, {mlp_tr['train_seconds']}s), "
            f"GRU (params={count_parameters(gru_model):,d}, val={gru_tr['best_val_loss']:.4f}, {gru_tr['train_seconds']}s)",
            flush=True,
        )

        # ==================================================================
        # PHASE E: Evaluate ALL 7 Selectors Across 512..8K on Fresh Confirmation & Regression
        # ==================================================================
        print("[5/6] Phase E: Evaluating all 6 selectors + 4K fixed baseline on fresh_confirmation & regression...", flush=True)
        hybrid_units_fresh = units_cache_fresh["hybrid_multi_granularity"]
        hybrid_units_reg: dict[str, list[dict[str, Any]]] = {
            str(t["task_id"]): expand_candidates_to_units(cand_pools[str(t["task_id"])][:28], idx_10m, counter, mode="hybrid_multi_granularity", max_units_per_chunk=6)
            for t in reg_tasks
        }

        selector_fns = {
            "marginal_utility_per_token": lambda q, u, b: select_marginal_utility_per_token(q, u, budget_tokens=b, counter=counter, known_repos=known_repos),
            "greedy_coverage_maximization": lambda q, u, b: select_greedy_coverage_maximization(q, u, budget_tokens=b, counter=counter, known_repos=known_repos),
            "linear_unit_ranker": lambda q, u, b: lin_ranker.select_packet(q, u, budget_tokens=b, counter=counter, known_repos=known_repos),
            "mlp_unit_selector": lambda q, u, b: select_torch_unit_packet(mlp_model, q, u, budget_tokens=b, counter=counter, known_repos=known_repos),
            "gru_unit_selector": lambda q, u, b: select_torch_unit_packet(gru_model, q, u, budget_tokens=b, counter=counter, known_repos=known_repos),
            "pocketgoblin_unit_router": lambda q, u, b: select_pocketgoblin_unit_router(q, u, budget_tokens=b, counter=counter),
        }

        fresh_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
        fresh_table: dict[str, dict[str, Any]] = {}
        for b in PTL04A_BUDGETS:
            bs = str(b)
            fresh_table[bs] = {
                "fixed_budget_replacement": {
                    "root_grouped": aggregate_cpu_rows(fixed_rows_fresh[b])["root_grouped_aggregate"],
                    "per_task": aggregate_cpu_rows(fixed_rows_fresh[b])["per_task_aggregate"],
                }
            }
            fresh_rows[("fixed_budget_replacement", b)] = fixed_rows_fresh[b]
            for sname, sfn in selector_fns.items():
                rows_s = []
                for t in fresh_tasks:
                    tid = str(t["task_id"])
                    t0 = time.perf_counter()
                    pkt_s = sfn(str(t["query"]), hybrid_units_fresh[tid], b)
                    dt = (time.perf_counter() - t0) * 1000.0
                    rows_s.append(
                        score_unit_packet_against_task(
                            t, pkt_s, discovered_parent_ids=[str(c["id"]) for c in cand_pools[tid]], latency_ms=dt
                        )
                    )
                fresh_rows[(sname, b)] = rows_s
                fresh_table[bs][sname] = _aggregate_unit_rows(rows_s)

            print(
                f"  [fresh B={b:4d}] fixed={fresh_table[bs]['fixed_budget_replacement']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"marg={fresh_table[bs]['marginal_utility_per_token']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"greedy={fresh_table[bs]['greedy_coverage_maximization']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"lin={fresh_table[bs]['linear_unit_ranker']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"mlp={fresh_table[bs]['mlp_unit_selector']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"gru={fresh_table[bs]['gru_unit_selector']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"pg={fresh_table[bs]['pocketgoblin_unit_router']['root_grouped']['claim_level_evidence_support']:.4f}",
                flush=True,
            )

        # Regression fixtures check at 1K, 2K, 4K
        reg_table: dict[str, dict[str, Any]] = {}
        for b in (1024, 2048, 4096):
            bs = str(b)
            r_fix = [score_cpu_packet_against_task(t, run_policy("fixed_budget_replacement", ret_10m, counter, str(t["query"]), budget_tokens=b, max_budget_tokens=b, cfg=cfg), idx_10m) for t in reg_tasks]
            reg_table[bs] = {"fixed_budget_replacement": aggregate_cpu_rows(r_fix)["root_grouped_aggregate"]}
            for sname in ("marginal_utility_per_token", "linear_unit_ranker", "mlp_unit_selector", "gru_unit_selector"):
                sfn = selector_fns[sname]
                rs = [
                    score_unit_packet_against_task(
                        t, sfn(str(t["query"]), hybrid_units_reg[str(t["task_id"])], b),
                        discovered_parent_ids=[str(c["id"]) for c in cand_pools[str(t["task_id"])]],
                    )
                    for t in reg_tasks
                ]
                reg_table[bs][sname] = _aggregate_unit_rows(rs)["root_grouped"]

        # Primary Research Question Paired Root Bootstrap CIs: Learned 1K & 2K vs Fixed 4K + Matched-Budget CIs!
        learned_names = ("linear_unit_ranker", "mlp_unit_selector", "gru_unit_selector")
        best_2k_learned = max(
            learned_names,
            key=lambda s: float(fresh_table["2048"][s]["root_grouped"]["claim_level_evidence_support"] or 0.0),
        )
        primary_q_cis: dict[str, Any] = {}
        for sname in ("marginal_utility_per_token", "greedy_coverage_maximization", "linear_unit_ranker", "mlp_unit_selector", "gru_unit_selector", "pocketgoblin_unit_router"):
            primary_q_cis[sname] = {
                "1k_selector_vs_4k_fixed_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 1024)], fresh_rows[("fixed_budget_replacement", 4096)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
                "2k_selector_vs_4k_fixed_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 2048)], fresh_rows[("fixed_budget_replacement", 4096)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
                "1k_matched_vs_1k_fixed_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 1024)], fresh_rows[("fixed_budget_replacement", 1024)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
                "2k_matched_vs_2k_fixed_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 2048)], fresh_rows[("fixed_budget_replacement", 2048)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
                "4k_matched_vs_4k_fixed_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 4096)], fresh_rows[("fixed_budget_replacement", 4096)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
                "2k_vs_2k_marginal_det_support": paired_root_bootstrap_ci(
                    fresh_rows[(sname, 2048)], fresh_rows[("marginal_utility_per_token", 2048)], "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed
                ),
            }

        # ==================================================================
        # PHASE D: 1M -> 10M -> 30M -> 101M Genuine Bonsai-Token Scale & Hardware Benchmark
        # ==================================================================
        print("[6/6] Phases D, F, G: Benchmarking 1M..101M SSD/CPU retrieval, DataGoblin regret export & verdict...", flush=True)
        hw_info = _probe_hardware_accelerators()
        scale_files = {
            "1M": cache_dir / "ptl_04b_1m.db",
            "10M": db_10m,
            "30M": cache_dir / "ptl_04b_30m.db",
            "100M": cache_dir / "ptl_04b_100m.db",
        }
        scale_probe_tasks = [t for t in fresh_tasks if not t.get("expect_abstain") and not t.get("is_synthesis")][:24]
        scale_bench: dict[str, Any] = {}
        for sc_lbl, sc_path in scale_files.items():
            if not sc_path.is_file():
                continue
            s_idx = idx_10m if sc_lbl == "10M" else ResearchIndex(sc_path)
            s_ret = HybridRetriever(s_idx, dense=None, cache_searches=False)
            s_repos = [r["repo"] for r in s_idx.db.execute("SELECT repo FROM projects").fetchall()]
            try:
                st = s_idx.status()
                bm_recs, ch_recs, cf_recs = [], [], []
                bm_lats, ch_lats, cf_lats = [], [], []
                mlp_2k_sups, mlp_2k_lats = [], []
                for t in scale_probe_tasks:
                    q = str(t["query"])
                    gold = set(t["gold_evidence_ids"])
                    t0 = time.perf_counter(); h_bm = s_ret.search_lexical(q, limit=16, include_superseded=True); bm_lats.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter(); h_ch = search_char_ngram(s_ret, q, limit=16, include_superseded=True); ch_lats.append((time.perf_counter() - t0) * 1000.0)
                    t0 = time.perf_counter(); h_cf = conditional_fused_search(s_ret, q, limit=24, gate=learned_gate, known_repos=s_repos)["results"]; cf_lats.append((time.perf_counter() - t0) * 1000.0)
                    bm_recs.append(len(gold & {str(h["id"]) for h in h_bm}) / len(gold))
                    ch_recs.append(len(gold & {str(h["id"]) for h in h_ch}) / len(gold))
                    cf_recs.append(len(gold & {str(h["id"]) for h in h_cf}) / len(gold))

                    u_list = expand_candidates_to_units(h_cf[:20], s_idx, counter, mode="hybrid_multi_granularity", max_units_per_chunk=5)
                    t0 = time.perf_counter()
                    pkt_m = select_torch_unit_packet(mlp_model, q, u_list, budget_tokens=2048, counter=counter, known_repos=s_repos)
                    mlp_2k_lats.append((time.perf_counter() - t0) * 1000.0)
                    sc_m = score_unit_packet_against_task(t, pkt_m, discovered_parent_ids=[str(h["id"]) for h in h_cf])
                    mlp_2k_sups.append(float(sc_m["claim_level_evidence_support"] or 0.0))

                n_p = max(1, len(scale_probe_tasks))
                scale_bench[sc_lbl] = {
                    "unique_bonsai_tokens": int(st["unique_bonsai_tokens"]),
                    "total_bonsai_tokens": int(st["total_bonsai_tokens"]),
                    "chunks": int(st["chunks"]),
                    "db_mb": round(int(st["db_bytes"]) / 1e6, 2),
                    "bm25_recall_at_16": round(sum(bm_recs) / n_p, 4),
                    "char_ngram_recall_at_16": round(sum(ch_recs) / n_p, 4),
                    "conditional_gated_recall_at_24": round(sum(cf_recs) / n_p, 4),
                    "bm25_mean_ms": round(sum(bm_lats) / n_p, 2),
                    "char_ngram_mean_ms": round(sum(ch_lats) / n_p, 2),
                    "conditional_gated_mean_ms": round(sum(cf_lats) / n_p, 2),
                    "mlp_2k_unit_claim_support": round(sum(mlp_2k_sups) / n_p, 4),
                    "mlp_2k_selector_cpu_ms": round(sum(mlp_2k_lats) / n_p, 2),
                }
                print(
                    f"  Scale {sc_lbl:4s} ({st['unique_bonsai_tokens']:,d} unique tok, {scale_bench[sc_lbl]['db_mb']} MB): "
                    f"bm25={scale_bench[sc_lbl]['bm25_recall_at_16']:.4f} ({scale_bench[sc_lbl]['bm25_mean_ms']}ms) "
                    f"char={scale_bench[sc_lbl]['char_ngram_recall_at_16']:.4f} "
                    f"gated={scale_bench[sc_lbl]['conditional_gated_recall_at_24']:.4f} "
                    f"mlp_2k_sup={scale_bench[sc_lbl]['mlp_2k_unit_claim_support']:.4f}",
                    flush=True,
                )
            finally:
                if sc_lbl != "10M":
                    s_idx.close()

        # Hard-distractor stress test with live CPU dense embedder
        hn_emb = dense_10m._get_embedder() if dense_10m is not None else None
        hn_stress = evaluate_hard_negative_stress_cases(embedder=hn_emb)

        # Phase G: Formal PTL-04A Verdict
        verdict = compute_ptl04a_verdict(
            fresh_n_roots=len(gym["active_roots_by_split"]["fresh_confirmation"]),
            fresh_n_tasks=len(fresh_tasks),
            best_2k_learned_name=best_2k_learned,
            best_2k_vs_4k_fixed_ci=primary_q_cis[best_2k_learned]["2k_selector_vs_4k_fixed_support"],
            best_2k_vs_2k_fixed_ci=primary_q_cis[best_2k_learned]["2k_matched_vs_2k_fixed_support"],
            best_4k_vs_4k_fixed_ci=primary_q_cis[best_2k_learned]["4k_matched_vs_4k_fixed_support"],
            best_1k_vs_1k_fixed_ci=primary_q_cis[best_2k_learned]["1k_matched_vs_1k_fixed_support"],
            false_abstain_rate=float(fresh_table["2048"][best_2k_learned]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
        )

        # Phase F: Compute dev counterfactual regret & export DataGoblin bundle!
        regret_recs: list[dict[str, Any]] = []
        for t in dev_tasks:
            tid = str(t["task_id"])
            u_dev = expand_candidates_to_units(cand_pools[tid][:28], idx_10m, counter, mode="hybrid_multi_granularity", max_units_per_chunk=6)
            for b in (1024, 2048):
                pkt_sel = select_torch_unit_packet(mlp_model, str(t["query"]), u_dev, budget_tokens=b, counter=counter, known_repos=known_repos)
                sc_sel = score_unit_packet_against_task(t, pkt_sel, discovered_parent_ids=[str(c["id"]) for c in cand_pools[tid]])
                or_u = evaluate_fine_grained_oracle(t, u_dev, budget_tokens=b, counter=counter)
                tsup = float(sc_sel["claim_level_evidence_support"] or 0.0)
                osup = float(or_u["claim_support"] or 0.0)
                regret_recs.append({
                    "task_id": tid,
                    "budget_tokens": b,
                    "rendered_tokens": int(pkt_sel["rendered_total_tokens"]),
                    "terminal_support": tsup,
                    "oracle_support": osup,
                    "counterfactual_regret": max(0.0, round(osup - tsup, 4)),
                })

        dg_export = export_datagoblin_ptl04a_bundle(
            out_dir,
            corpus_snapshot=idx_10m.snapshot,
            gym_commitment_hash=gym["commitment_hash"],
            dev_unit_examples=dev_unit_ex,
            regret_records=regret_recs,
            dev_roots=gym["active_roots_by_split"]["dev"],
            fresh_confirmation_roots=gym["active_roots_by_split"]["fresh_confirmation"],
            verdict=verdict,
        )

        # Read-only RTX 5080 lease telemetry (strictly CPU-only campaign, zero GPU launch!)
        smi = query_nvidia_smi()
        used_mib = int(smi.get("vram_used_mib") or 0) if isinstance(smi, dict) else 0
        total_mib = int(smi.get("vram_total_mib") or 0) if isinstance(smi, dict) else 0
        lease = verify_uncontended_gpu_lease(
            {"vram_used_mib": used_mib, "external_vram_mib": used_mib, "external_compute_processes": 1 if used_mib > 2000 else 0},
            GpuLeaseSpec(),
        )

        # Also check full 182M ceiling if ptl_100m.db exists
        full_182m_path = cache_dir / "ptl_100m.db"
        max_indexed_unique_bonsai_tokens = int(scale_bench.get("100M", {}).get("unique_bonsai_tokens") or idx_10m.status()["unique_bonsai_tokens"])
        if full_182m_path.is_file():
            f_idx = ResearchIndex(full_182m_path)
            try:
                max_indexed_unique_bonsai_tokens = max(max_indexed_unique_bonsai_tokens, int(f_idx.status()["unique_bonsai_tokens"]))
            finally:
                f_idx.close()

        summary = {
            "schema": "pockettl0n.ptl04a_summary.v1",
            "metric_scope_warning": "CPU evidence-support & visible-span retrieval proxy ONLY — NOT generated-answer accuracy.",
            "baseline_commit": "8faba29d6321878734ecd92b6149f57abc4d3ec5",
            "parent_branch_commit": "963816b83f343c6469adc1cfe0d6bd64184a0e25",
            "corpus_10m_snapshot": idx_10m.snapshot,
            "indexed_scale_100m_unique_bonsai_tokens": int(scale_bench.get("100M", {}).get("unique_bonsai_tokens") or 0),
            "max_local_indexed_unique_bonsai_tokens": max_indexed_unique_bonsai_tokens,
            "gym_commitment_hash": gym["commitment_hash"],
            "fresh_confirmation_roots": gym["active_roots_by_split"]["fresh_confirmation"],
            "regression_roots": gym["active_roots_by_split"]["regression"],
            "hardware_audit": hw_info,
            "models_trained": ckpt_records,
            "fresh_confirmation_selector_frontier": fresh_table,
            "regression_fixtures_eval": reg_table,
            "primary_question_paired_root_bootstrap": primary_q_cis,
            "corpus_scale_1m_to_101m_benchmark": scale_bench,
            "hard_negative_stress": {k: hn_stress[k] for k in ("n_cases", "hit_at_1", "mrr")},
            "datagoblin_handoff_sha256": dg_export["handoff_sha256"],
            "verdict": verdict,
            "gpu_lease_check": {
                "cpu_only_campaign": True,
                "launched_bonsai_gpu_experiment": False,
                "gpu_lease_uncontended_at_check": bool(lease["uncontended"]),
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "violations": lease["violations"],
            },
            "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        }
        _write_json_lf(out_dir / "ptl04a_summary.json", summary)
        print(
            f"\n=== PTL-04A VERDICT: {verdict['verdict']} "
            f"(2K_recovers_4K={verdict['primary_question_2k_recovers_4k_fixed']}, "
            f"best_2k={best_2k_learned}, default={verdict['recommended_default_policy']}, "
            f"elapsed={summary['elapsed_seconds']}s) ===",
            flush=True,
        )
        for r in verdict["reasons"]:
            print(f"  - {r}", flush=True)
        return summary
    finally:
        idx_10m.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run PTL-04A CPU campaign (Oracle-Guided Research Memory Compression).")
    p.add_argument("--db-10m", required=True)
    p.add_argument("--dense-10m")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--frozen-gym", required=True)
    p.add_argument("--ptl03r-dev-trajectories", required=True)
    p.add_argument("--ptl04b-results-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--private-out-dir", required=True)
    p.add_argument("--tokenizer-cache")
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)
    run_ptl04a_campaign(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
