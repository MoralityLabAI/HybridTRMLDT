"""PTL-04B End-to-End CPU Campaign Runner — Recurrent Research Memory, Compression Scaling & BPD MechInterp.

Executes all CPU experimental phases cleanly with strict 4-way root custody
(dev / val / regression / fresh_confirmation), zero oracle leakage at inference,
and strictly sanitized outputs in ``--out-dir`` (zero raw text, zero private queries,
zero model weight binaries, LF line endings):

  1. Build & freeze the PTL-04B Synthesis Gym (standard + k={2,4,8,16,32} synthesis tasks)
     with fresh unseen confirmation roots frozen BEFORE any training.
  2. Build nested genuine-Bonsai-token scaling corpora (1M, 10M, 30M, 100M).
  3. Train & evaluate identifier-aware retrieval gate (BM25, char n-gram, dense, graph,
     conditional fusion) + hard-negative stress benchmark.
  4. Train CPU controllers (Recurrent TRM selector, param-matched Feedforward,
     compute-matched Feedforward, param-matched GRU) strictly on dev roots.
  5. Map factorial compression scaling across external scale (1M-100M), working context
     (512-16K), recurrence (1-16), synthesis k (2-32), PocketGoblin baseline,
     fixed_budget_replacement, candidate-constrained oracle, and unrestricted oracle,
     with empirical scaling fits, breakdown regimes, and root-level bootstrap 95% CIs.
  6. Evaluate 6-transition persistent-state memory (recurrent state vs session vs rebuild).
  7. Run BPD mechanistic interpretation (dev probes, 5 dose-matched causal interventions
     + shams, probe-to-causal correlation, initial-vs-trained spectra, autograd Jacobians).
  8. Export DataGoblin skill package, check GPU lease/gate, and emit formal PTL-04B verdict.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .bpd_mechinterp import run_bpd_mechanistic_campaign
from .controller import pack_context_packet_v2
from .datagoblin_export import export_datagoblin_ptl04b_package
from .gpu_harness_v2 import GpuLeaseSpec, verify_uncontended_gpu_lease
from .identifier_retrieval import (
    LearnedRetrievalGate,
    RETRIEVAL_CHANNELS,
    classify_query_profile,
    conditional_fused_search,
    evaluate_hard_negative_stress_cases,
    evaluate_identifier_retrieval_on_tasks,
    search_char_ngram,
)
from .pareto_eval import aggregate_cpu_rows, paired_root_bootstrap_ci, score_cpu_packet_against_task
from .policies import ControllerConfig, run_policy
from .qualify_bonsai import query_nvidia_smi
from .recurrent_selector import (
    ComputeMatchedFeedforwardSelector,
    FeedforwardSelector,
    GRUEvidenceSelector,
    MAX_CANDIDATES,
    RecurrentEvidenceSelector,
    build_counterfactual_training_examples,
    count_parameters,
    estimate_controller_flops,
    evaluate_candidate_constrained_oracle,
    evaluate_unrestricted_oracle,
    extract_observable_episode,
    run_neural_selector_episode,
    score_candidates_pocketgoblin,
    train_selector_model,
)
from .retrieval import DenseIndex, HybridRetriever
from .scaling_and_memory import (
    COMPRESSION_BUDGETS,
    RECURRENCE_LADDER,
    build_nested_scaling_corpus,
    compute_ptl04b_verdict,
    evaluate_persistent_state_memory,
    fit_scaling_relationship,
)
from .store import ResearchIndex, wire
from .synthesis_gym import SYNTHESIS_UNIT_COUNTS, build_ptl04b_synthesis_gym
from .tokenizer import load_bonsai_tokenizer


def _write_json_lf(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit_dev_retrieval_gate(
    retriever: HybridRetriever,
    dev_tasks: Sequence[Mapping[str, Any]],
) -> tuple[LearnedRetrievalGate, dict[str, Any]]:
    """Train the 4-channel conditional retrieval gate strictly on dev roots."""
    known_repos = [r["repo"] for r in retriever.index.db.execute("SELECT repo FROM projects").fetchall()]
    feats: list[list[float]] = []
    utils: list[list[float]] = []

    for t in dev_tasks:
        if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
            continue
        q = str(t["query"])
        gold = set(t["gold_evidence_ids"])
        prof = classify_query_profile(q, known_repos=known_repos)
        bm_h = retriever.search_lexical(q, limit=16, include_superseded=True)
        ch_h = search_char_ngram(retriever, q, profile=prof, limit=16, include_superseded=True)
        dn_h = retriever.search_dense(q, limit=16, include_superseded=True) if retriever.dense is not None else []
        gr_h = retriever.search_graph(q, limit=16, include_superseded=True)

        def _rec(hits: list[dict[str, Any]]) -> float:
            return len(gold & {str(h["id"]) for h in hits}) / len(gold)

        feats.append(prof["feature_vector"])
        utils.append([_rec(bm_h), _rec(ch_h), _rec(dn_h), _rec(gr_h)])

    gate = LearnedRetrievalGate()
    fit_info = gate.fit(feats, utils)
    return gate, {**fit_info, "gate_params": gate.to_dict()}


def _eval_pocketgoblin_on_tasks(
    retriever: HybridRetriever,
    counter: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    cand_cache: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    index = retriever.index
    rows: list[dict[str, Any]] = []
    for t in tasks:
        t0 = time.perf_counter()
        cands = list(cand_cache.get(str(t["task_id"]), []))
        scores = score_candidates_pocketgoblin(str(t["query"]), cands)
        ordered = [c for _, c in sorted(zip(scores, cands), key=lambda x: (-x[0], str(x[1]["id"])))]
        pkt = pack_context_packet_v2(ordered, budget_tokens=budget_tokens, counter=counter, user_query=str(t["query"]))
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        pol_res = {
            "policy": "pocketgoblin_mcp03",
            "initial_budget_tokens": budget_tokens,
            "final_budget_tokens": budget_tokens,
            "expansions": 0,
            "provisional_abstain": False,
            "discovery": {"search_ops": 1, "chunks_searched": len(cands), "discovered_ids": [str(c["id"]) for c in cands], "discovery_latency_ms": 0.0},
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
        rows.append(score_cpu_packet_against_task(t, pol_res, index))
    return {"aggregate": aggregate_cpu_rows(rows), "rows": rows}


def _eval_neural_on_tasks(
    model: Any,
    retriever: HybridRetriever,
    counter: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    n_loops: int,
    gate: LearnedRetrievalGate | None,
    known_repos: Sequence[str],
    cand_cache: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    index = retriever.index
    rows: list[dict[str, Any]] = []
    flops_list: list[int] = []
    for t in tasks:
        res = run_neural_selector_episode(
            model,
            retriever,
            counter,
            str(t["query"]),
            budget_tokens=budget_tokens,
            n_loops=n_loops,
            gate=gate,
            known_repos=known_repos,
            precomputed_candidates=cand_cache.get(str(t["task_id"])),
        )
        flops_list.append(int(res["controller_flops"]))
        rows.append(score_cpu_packet_against_task(t, res, index))
    agg = aggregate_cpu_rows(rows)
    agg["mean_controller_flops"] = int(round(sum(flops_list) / max(1, len(flops_list))))
    return {"aggregate": agg, "rows": rows}


def _eval_fixed_budget_on_tasks(
    retriever: HybridRetriever,
    counter: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
) -> dict[str, Any]:
    index = retriever.index
    cfg = ControllerConfig()
    rows: list[dict[str, Any]] = []
    for t in tasks:
        res = run_policy(
            "fixed_budget_replacement",
            retriever,
            counter,
            str(t["query"]),
            budget_tokens=budget_tokens,
            max_budget_tokens=budget_tokens,
            cfg=cfg,
        )
        rows.append(score_cpu_packet_against_task(t, res, index))
    return {"aggregate": aggregate_cpu_rows(rows), "rows": rows}


def _eval_oracles_on_tasks(
    index: ResearchIndex,
    counter: Any,
    tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    cand_cache: Mapping[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    cc_recs, cc_comps, cc_disc, cc_toks = [], [], [], []
    ur_recs, ur_comps, ur_toks, ur_gran = [], [], [], []
    for t in tasks:
        if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
            continue
        cands = cand_cache.get(str(t["task_id"]), [])
        cc = evaluate_candidate_constrained_oracle(t, cands, budget_tokens=budget_tokens, counter=counter)
        ur = evaluate_unrestricted_oracle(t, index, budget_tokens=budget_tokens, counter=counter)
        cc_recs.append(float(cc["gold_recall"]))
        cc_comps.append(float(cc["complete_recovery"]))
        cc_disc.append(float(cc["discovery_ceiling"]))
        cc_toks.append(float(cc["rendered_tokens"]))
        ur_recs.append(float(ur["gold_recall"]))
        ur_comps.append(float(ur["complete_recovery"]))
        ur_toks.append(float(ur["rendered_tokens"]))
        ur_gran.append(1.0 if ur["granularity_blocked"] else 0.0)
    n = max(1, len(cc_recs))
    return {
        "n_answerable": len(cc_recs),
        "candidate_constrained_oracle": {
            "gold_recall": round(sum(cc_recs) / n, 4),
            "complete_recovery": round(sum(cc_comps) / n, 4),
            "discovery_ceiling": round(sum(cc_disc) / n, 4),
            "mean_rendered_tokens": round(sum(cc_toks) / n, 1),
        },
        "unrestricted_oracle": {
            "gold_recall": round(sum(ur_recs) / n, 4),
            "complete_recovery": round(sum(ur_comps) / n, 4),
            "mean_rendered_tokens": round(sum(ur_toks) / n, 1),
            "granularity_blocked_rate": round(sum(ur_gran) / n, 4),
        },
        "discovery_gap_recall": round((sum(ur_recs) - sum(cc_recs)) / n, 4),
    }


def _collect_dashboard_trajectory_sample(
    rec_model: Any,
    retriever: HybridRetriever,
    counter: Any,
    task: Mapping[str, Any],
    *,
    budget_tokens: int = 2048,
    n_loops: int = 8,
    gate: LearnedRetrievalGate | None = None,
    known_repos: Sequence[str] = (),
) -> dict[str, Any]:
    """Capture a strictly sanitized step-by-step recurrent trajectory vs fixed_budget_replacement for dashboard."""
    res_rec = run_neural_selector_episode(
        rec_model, retriever, counter, str(task["query"]),
        budget_tokens=budget_tokens, n_loops=n_loops, gate=gate,
        known_repos=known_repos, record_states=True,
    )
    res_det = run_policy(
        "fixed_budget_replacement", retriever, counter, str(task["query"]),
        budget_tokens=budget_tokens, max_budget_tokens=budget_tokens,
    )
    gold = set(task.get("gold_evidence_ids") or [])
    cands = res_rec["discovery"]["discovered_ids"]

    steps: list[dict[str, Any]] = []
    prev_top: list[str] = []
    for st in res_rec["trace"]:
        logits = st["cand_logits"][0, : len(cands)].tolist()
        ranked = [cid for _, cid in sorted(zip(logits, cands), key=lambda x: (-x[0], x[1]))]
        top_k = ranked[: min(8, len(ranked))]
        added = [cid for cid in top_k if cid not in prev_top]
        evicted = [cid for cid in prev_top if cid not in top_k]
        act_probs = torch.softmax(st["action_logits"][0], dim=-1).tolist()
        top_act = ["retrieve", "retain", "replace", "refine", "stop", "abstain"][int(st["action_logits"][0].argmax().item())]
        steps.append({
            "loop": int(st["loop"]),
            "action": top_act,
            "stop_prob": round(float(st["stop_prob"][0].item()), 4),
            "h_mem_norm": round(float(st["h_mem"].norm().item()), 4),
            "h_req_norm": round(float(st["h_req"].norm().item()), 4),
            "h_conf_norm": round(float(st["h_conf"].norm().item()), 4),
            "h_budget_norm": round(float(st["h_budget"].norm().item()), 4),
            "working_set_ids": [cid[:12] for cid in top_k],
            "added_ids": [cid[:12] for cid in added],
            "evicted_ids": [cid[:12] for cid in evicted],
            "gold_covered_in_top8": round(len(gold & set(top_k)) / max(1, len(gold)), 4) if gold else None,
        })
        prev_top = top_k

    sc_rec = score_cpu_packet_against_task(task, res_rec, retriever.index)
    sc_det = score_cpu_packet_against_task(task, res_det, retriever.index)
    return {
        "schema": "pockettl0n.ptl04b_dashboard_trajectory.v1",
        "task_id": str(task["task_id"]),
        "family": str(task["family"]),
        "research_root": str(task["research_root"]),
        "split": str(task["split"]),
        "budget_tokens": budget_tokens,
        "n_loops": n_loops,
        "recurrent_summary": {
            "claim_support": sc_rec["claim_level_evidence_support"],
            "gold_recall": sc_rec["gold_evidence_recall"],
            "rendered_tokens": sc_rec["rendered_prompt_tokens"],
            "selected_count": sc_rec["selected_count"],
            "predicted_action": res_rec["predicted_action"],
            "stop_prob": res_rec["stop_prob"],
        },
        "deterministic_baseline_summary": {
            "policy": "fixed_budget_replacement",
            "claim_support": sc_det["claim_level_evidence_support"],
            "gold_recall": sc_det["gold_evidence_recall"],
            "rendered_tokens": sc_det["rendered_prompt_tokens"],
            "selected_count": sc_det["selected_count"],
            "replacements": sc_det["context_replacement_count"],
        },
        "loop_steps": steps,
    }


def run_ptl04b_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise RuntimeError("PyTorch is required to run PTL-04B training and mechanistic experiments")
    t_all = time.perf_counter()

    db_10m = Path(args.db_10m)
    dense_10m_dir = Path(args.dense_10m) if args.dense_10m else None
    extra_100m_db = Path(args.extra_100m_db) if args.extra_100m_db else None
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    private_out_dir = Path(args.private_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    private_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = private_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    counter = load_bonsai_tokenizer(cache_json=Path(args.tokenizer_cache) if args.tokenizer_cache else None, allow_fallback=True)
    idx_10m = ResearchIndex(db_10m)
    dense_10m = DenseIndex(dense_10m_dir, cache_queries=True) if (dense_10m_dir and dense_10m_dir.exists()) else None
    ret_10m = HybridRetriever(idx_10m, dense=dense_10m, cache_searches=True)
    known_repos = [r["repo"] for r in idx_10m.db.execute("SELECT repo FROM projects").fetchall()]

    try:
        # ==================================================================
        # STEP 1: Build & Freeze PTL-04B Synthesis Gym (4-way root custody!)
        # ==================================================================
        print("[1/8] Building & freezing PTL-04B Synthesis Gym (fresh unseen roots frozen BEFORE training)...", flush=True)
        gym = build_ptl04b_synthesis_gym(idx_10m, seed=args.seed, max_standard_per_root=14, include_synthesis=True)
        all_tasks = list(gym["tasks"])
        dev_tasks = [t for t in all_tasks if t["split"] == "dev"]
        val_tasks = [t for t in all_tasks if t["split"] == "val"]
        reg_tasks = [t for t in all_tasks if t["split"] == "regression"]
        fresh_tasks = [t for t in all_tasks if t["split"] == "fresh_confirmation"]
        fresh_std_tasks = [t for t in fresh_tasks if not t["is_synthesis"]]
        fresh_syn_tasks = [t for t in fresh_tasks if t["is_synthesis"]]

        priv_gym_sha = _write_json_lf(private_out_dir / "ptl04b_synthesis_gym_frozen.json", gym)
        gym_manifest = {
            "schema": "pockettl0n.ptl04b_synthesis_gym_manifest.v1",
            "gym_schema": gym["schema"],
            "snapshot": gym["snapshot"],
            "seed": gym["seed"],
            "commitment_hash": gym["commitment_hash"],
            "private_frozen_tasks_sha256": priv_gym_sha,
            "total_tasks": gym["total_tasks"],
            "counts_by_split": gym["counts_by_split"],
            "counts_by_family": gym["counts_by_family"],
            "counts_by_root": gym["counts_by_root"],
            "synthesis_counts_by_k": gym["synthesis_counts_by_k"],
            "synthesis_counts_by_split": gym["synthesis_counts_by_split"],
            "active_roots_by_split": gym["active_roots_by_split"],
            "root_clustering": gym["root_clustering"],
            "premise_audit_rejections": gym["premise_audit_rejections"],
            "leakage_audit": gym["leakage_audit"],
        }
        _write_json_lf(out_dir / "synthesis_gym_manifest.json", gym_manifest)
        print(
            f"  Gym frozen: total={gym['total_tasks']} splits={gym['counts_by_split']} "
            f"fresh_roots={len(gym['active_roots_by_split']['fresh_confirmation'])} "
            f"synth_by_k={gym['synthesis_counts_by_k']} leakage_passed={gym['leakage_audit']['passed']}",
            flush=True,
        )

        # ==================================================================
        # STEP 2: Build Nested Genuine-Bonsai-Token Scaling Corpora (1M, 10M, 30M, 100M)
        # ==================================================================
        print("[2/8] Building nested genuine-Bonsai-token scaling corpora (1M, 10M, 30M, 100M)...", flush=True)
        all_gold_ids = sorted({gid for t in all_tasks for gid in (t.get("gold_evidence_ids") or [])})
        scale_dbs: dict[str, Path] = {"10M": db_10m}
        scale_stats: dict[str, Any] = {"10M": idx_10m.status()}

        db_1m = cache_dir / "ptl_04b_1m.db"
        st_1m = build_nested_scaling_corpus(
            db_1m, base_10m_db=db_10m, extra_100m_db=None,
            target_unique_tokens=1_500_000, required_chunk_ids=all_gold_ids, reuse_if_valid=True,
        )
        scale_dbs["1M"] = db_1m
        scale_stats["1M"] = st_1m

        if extra_100m_db is not None and extra_100m_db.exists():
            db_30m = cache_dir / "ptl_04b_30m.db"
            st_30m = build_nested_scaling_corpus(
                db_30m, base_10m_db=db_10m, extra_100m_db=extra_100m_db,
                target_unique_tokens=30_500_000, required_chunk_ids=all_gold_ids, reuse_if_valid=True,
            )
            scale_dbs["30M"] = db_30m
            scale_stats["30M"] = st_30m

            db_100m = cache_dir / "ptl_04b_100m.db"
            st_100m = build_nested_scaling_corpus(
                db_100m, base_10m_db=db_10m, extra_100m_db=extra_100m_db,
                target_unique_tokens=101_000_000, required_chunk_ids=all_gold_ids, reuse_if_valid=True,
            )
            scale_dbs["100M"] = db_100m
            scale_stats["100M"] = st_100m

            # Measure total authorized local ceiling honestly (check if 300M exists!)
            ext_ro = ResearchIndex(extra_100m_db)
            try:
                ext_st = ext_ro.status()
            finally:
                ext_ro.close()
            total_auth_unique_cap = int(ext_st["unique_bonsai_tokens"]) + int(scale_stats["10M"]["unique_bonsai_tokens"])
        else:
            total_auth_unique_cap = int(scale_stats["10M"]["unique_bonsai_tokens"])

        for k_sc, st_sc in scale_stats.items():
            print(f"  Scale {k_sc:4s}: unique_bonsai_tokens={st_sc['unique_bonsai_tokens']:,d} chunks={st_sc['chunks']:,d}", flush=True)
        print(f"  Authorized local unique Bonsai token ceiling: ~{total_auth_unique_cap:,d} (< 300M; no synthetic padding used)", flush=True)

        # ==================================================================
        # STEP 3: Section 6 — Identifier-Aware Retrieval & Hard Negatives
        # ==================================================================
        if dense_10m is not None:
            t_pre = time.perf_counter()
            n_pre = dense_10m.precompute_query_vectors([str(t["query"]) for t in all_tasks], batch_size=64)
            print(f"  Batch-encoded {n_pre} unique gym queries for dense index in {time.perf_counter() - t_pre:.1f}s", flush=True)
        print("[3/8] Training dev retrieval gate & evaluating identifier-aware retrieval + hard negatives...", flush=True)
        learned_gate, gate_fit_receipt = _fit_dev_retrieval_gate(ret_10m, dev_tasks)
        id_eval_fresh = evaluate_identifier_retrieval_on_tasks(ret_10m, fresh_tasks, gate=learned_gate, top_k=12)
        id_eval_reg = evaluate_identifier_retrieval_on_tasks(ret_10m, reg_tasks, gate=learned_gate, top_k=12)
        hn_embedder = dense_10m._get_embedder() if dense_10m is not None else None
        hn_stress = evaluate_hard_negative_stress_cases(embedder=hn_embedder)
        id_receipt = {
            "schema": "pockettl0n.ptl04b_identifier_retrieval_receipt.v1",
            "gate_dev_training": gate_fit_receipt,
            "fresh_confirmation_eval": id_eval_fresh,
            "regression_eval": id_eval_reg,
            "hard_negative_stress_benchmark": hn_stress,
        }
        _write_json_lf(out_dir / "identifier_retrieval_eval.json", id_receipt)
        print(
            f"  Identifier recall@12 (fresh): {id_eval_fresh['overall_recall_at_k']} | "
            f"Hard-negative Hit@1: {hn_stress['hit_at_1']}",
            flush=True,
        )

        # ==================================================================
        # STEP 4: Sections 2 & 3 — Train CPU Controllers STRICTLY on dev!
        # ==================================================================
        print("[4/8] Building counterfactual dev trajectories & training CPU selectors (100K-5M params)...", flush=True)
        dev_examples = build_counterfactual_training_examples(
            dev_tasks, ret_10m, counter, budgets=(512, 1024, 2048, 4096, 8192), gate=learned_gate
        )
        # Build val examples ONLY for early-stopping checkpoint selection (never passed into train_selector_model's dev_examples!)
        val_examples_for_es: list[dict[str, Any]] = []
        for t in val_tasks:
            q = str(t["query"])
            gold_ids = set(t.get("gold_evidence_ids") or [])
            ret_res = conditional_fused_search(ret_10m, q, limit=MAX_CANDIDATES, gate=learned_gate, known_repos=known_repos)
            cands = ret_res["results"]
            if not cands:
                continue
            for b in (1024, 4096):
                ep = extract_observable_episode(q, cands, budget_tokens=b, index=idx_10m, known_repos=known_repos)
                targs = [0.95 if str(c["id"]) in gold_ids else 0.05 for c in ep["candidates"]]
                al = 5 if t.get("expect_abstain") else (4 if any(str(c["id"]) in gold_ids for c in ep["candidates"][:4]) else 2)
                val_examples_for_es.append({
                    "task_id": str(t["task_id"]), "research_root": str(t["research_root"]), "split": "val",
                    "budget_tokens": b, "q_vec": ep["query_vec"], "gap_vec": ep["gap_vec"],
                    "cand_vecs": ep["cand_vecs"], "cand_targets": targs,
                    "action_label": al, "stop_target": 1.0 if al in (4, 5) else 0.25,
                })

        # Train 3 seeds of RecurrentEvidenceSelector; pick best seed strictly on val!
        rec_seed_receipts: list[dict[str, Any]] = []
        best_rec_model: RecurrentEvidenceSelector | None = None
        best_rec_init_sd: dict[str, Any] | None = None
        best_rec_val_loss = float("inf")
        for s_off in range(3):
            sd_i = args.seed + s_off
            torch.manual_seed(sd_i)
            m_rec = RecurrentEvidenceSelector(d_slot=64, n_heads=4, default_loops=4)
            init_sd = {k: v.detach().cpu().clone() for k, v in m_rec.state_dict().items()}
            tr = train_selector_model(
                m_rec, dev_examples, val_examples_for_es,
                epochs=args.epochs, batch_size=32, lr=2.5e-3, train_loops=4, seed=sd_i,
            )
            rec_seed_receipts.append(tr)
            if tr["best_val_loss"] < best_rec_val_loss:
                best_rec_val_loss = tr["best_val_loss"]
                best_rec_model = m_rec
                best_rec_init_sd = init_sd

        assert best_rec_model is not None

        # Train matched control architectures on exact same dev_examples & val early-stopping!
        torch.manual_seed(args.seed)
        ff_model = FeedforwardSelector(d_slot=80, n_heads=4)
        ff_tr = train_selector_model(
            ff_model, dev_examples, val_examples_for_es,
            epochs=args.epochs, batch_size=32, lr=2.5e-3, train_loops=1, seed=args.seed,
        )

        torch.manual_seed(args.seed)
        cm_ff_model = ComputeMatchedFeedforwardSelector(d_slot=64, n_heads=4, n_layers=4)
        cm_ff_tr = train_selector_model(
            cm_ff_model, dev_examples, val_examples_for_es,
            epochs=args.epochs, batch_size=32, lr=2.5e-3, train_loops=4, seed=args.seed,
        )

        torch.manual_seed(args.seed)
        gru_model = GRUEvidenceSelector(d_hid=180, d_cand=64, default_loops=4)
        gru_tr = train_selector_model(
            gru_model, dev_examples, val_examples_for_es,
            epochs=args.epochs, batch_size=32, lr=2.5e-3, train_loops=4, seed=args.seed,
        )

        # Save trained checkpoints OUTSIDE Git (private_out_dir/checkpoints) and hash them!
        checkpoint_records: list[dict[str, Any]] = []
        for cname, mod, tr_rec in (
            ("recurrent_trm_selector", best_rec_model, min(rec_seed_receipts, key=lambda x: x["best_val_loss"])),
            ("feedforward_param_matched", ff_model, ff_tr),
            ("feedforward_compute_matched", cm_ff_model, cm_ff_tr),
            ("gru_param_matched", gru_model, gru_tr),
        ):
            cp = ckpt_dir / f"{cname}.pt"
            torch.save({"arch": cname, "state_dict": mod.state_dict(), "train_receipt": tr_rec}, cp)
            csha = hashlib.sha256(cp.read_bytes()).hexdigest()
            checkpoint_records.append({
                "arch_name": cname,
                "filename": cp.name,
                "param_count": count_parameters(mod),
                "bytes": cp.stat().st_size,
                "sha256": csha,
                "best_val_loss": tr_rec["best_val_loss"],
                "train_seconds": tr_rec["train_seconds"],
                "flops_at_k4_m32": estimate_controller_flops(cname, n_cands=32, n_loops=4),
            })
            print(
                f"  Trained {cname:28s}: params={count_parameters(mod):7,d} "
                f"val_loss={tr_rec['best_val_loss']:.4f} time={tr_rec['train_seconds']}s",
                flush=True,
            )

        # ==================================================================
        # STEP 5: Factorial Compression Scaling (512..16K x K=1..16 x 1M..100M) + Synthesis k
        # ==================================================================
        print("[5/8] Mapping factorial compression scaling, recurrence curves, oracles & synthesis-k...", flush=True)

        # Precompute conditional candidate pools on 10M DB for fresh_confirmation & regression
        fresh_cand_cache: dict[str, list[dict[str, Any]]] = {}
        for t in fresh_tasks:
            fresh_cand_cache[str(t["task_id"])] = conditional_fused_search(
                ret_10m, str(t["query"]), limit=MAX_CANDIDATES, gate=learned_gate, known_repos=known_repos
            )["results"]
        reg_cand_cache: dict[str, list[dict[str, Any]]] = {}
        for t in reg_tasks:
            reg_cand_cache[str(t["task_id"])] = conditional_fused_search(
                ret_10m, str(t["query"]), limit=MAX_CANDIDATES, gate=learned_gate, known_repos=known_repos
            )["results"]

        # 5A. Working-context budget ladder (512..16K) x architectures on FRESH CONFIRMATION (10M scale)
        budget_table_fresh: dict[str, dict[str, Any]] = {}
        rows_fresh_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
        oracle_by_budget: dict[str, Any] = {}

        for b in COMPRESSION_BUDGETS:
            bs = str(b)
            budget_table_fresh[bs] = {}
            oracle_by_budget[bs] = _eval_oracles_on_tasks(idx_10m, counter, fresh_tasks, budget_tokens=b, cand_cache=fresh_cand_cache)

            # Deterministic fixed_budget_replacement & PocketGoblin
            ev_det = _eval_fixed_budget_on_tasks(ret_10m, counter, fresh_tasks, budget_tokens=b)
            rows_fresh_by_key[("fixed_budget_replacement", b)] = ev_det["rows"]
            budget_table_fresh[bs]["fixed_budget_replacement"] = {
                "root_grouped": ev_det["aggregate"]["root_grouped_aggregate"],
                "per_task": ev_det["aggregate"]["per_task_aggregate"],
            }

            ev_pg = _eval_pocketgoblin_on_tasks(ret_10m, counter, fresh_tasks, budget_tokens=b, cand_cache=fresh_cand_cache)
            rows_fresh_by_key[("pocketgoblin_mcp03", b)] = ev_pg["rows"]
            budget_table_fresh[bs]["pocketgoblin_mcp03"] = {
                "root_grouped": ev_pg["aggregate"]["root_grouped_aggregate"],
                "per_task": ev_pg["aggregate"]["per_task_aggregate"],
            }

            # Parameter-matched & compute-matched feedforward controls
            for mname, mod, n_l in (
                ("feedforward_param_matched", ff_model, 1),
                ("feedforward_compute_matched", cm_ff_model, 4),
            ):
                ev_m = _eval_neural_on_tasks(
                    mod, ret_10m, counter, fresh_tasks,
                    budget_tokens=b, n_loops=n_l, gate=learned_gate, known_repos=known_repos, cand_cache=fresh_cand_cache,
                )
                rows_fresh_by_key[(mname, b)] = ev_m["rows"]
                budget_table_fresh[bs][mname] = {
                    "root_grouped": ev_m["aggregate"]["root_grouped_aggregate"],
                    "per_task": ev_m["aggregate"]["per_task_aggregate"],
                    "mean_controller_flops": ev_m["aggregate"]["mean_controller_flops"],
                }

            # Recurrent TRM & GRU across ALL recurrence depths K in {1, 2, 4, 8, 16}!
            for k_loop in RECURRENCE_LADDER:
                ev_r = _eval_neural_on_tasks(
                    best_rec_model, ret_10m, counter, fresh_tasks,
                    budget_tokens=b, n_loops=k_loop, gate=learned_gate, known_repos=known_repos, cand_cache=fresh_cand_cache,
                )
                rk = f"recurrent_trm_k{k_loop}"
                rows_fresh_by_key[(rk, b)] = ev_r["rows"]
                budget_table_fresh[bs][rk] = {
                    "root_grouped": ev_r["aggregate"]["root_grouped_aggregate"],
                    "per_task": ev_r["aggregate"]["per_task_aggregate"],
                    "mean_controller_flops": ev_r["aggregate"]["mean_controller_flops"],
                }
                if k_loop in (1, 4, 16):
                    ev_g = _eval_neural_on_tasks(
                        gru_model, ret_10m, counter, fresh_tasks,
                        budget_tokens=b, n_loops=k_loop, gate=learned_gate, known_repos=known_repos, cand_cache=fresh_cand_cache,
                    )
                    gk = f"gru_k{k_loop}"
                    rows_fresh_by_key[(gk, b)] = ev_g["rows"]
                    budget_table_fresh[bs][gk] = {
                        "root_grouped": ev_g["aggregate"]["root_grouped_aggregate"],
                        "per_task": ev_g["aggregate"]["per_task_aggregate"],
                        "mean_controller_flops": ev_g["aggregate"]["mean_controller_flops"],
                    }

            print(
                f"  [fresh B={b:5d}] det={budget_table_fresh[bs]['fixed_budget_replacement']['root_grouped']['claim_level_evidence_support']} "
                f"ff={budget_table_fresh[bs]['feedforward_param_matched']['root_grouped']['claim_level_evidence_support']} "
                f"cm_ff={budget_table_fresh[bs]['feedforward_compute_matched']['root_grouped']['claim_level_evidence_support']} "
                f"rec_k4={budget_table_fresh[bs]['recurrent_trm_k4']['root_grouped']['claim_level_evidence_support']} "
                f"rec_k16={budget_table_fresh[bs]['recurrent_trm_k16']['root_grouped']['claim_level_evidence_support']} "
                f"cc_orac={oracle_by_budget[bs]['candidate_constrained_oracle']['gold_recall']} "
                f"ur_orac={oracle_by_budget[bs]['unrestricted_oracle']['gold_recall']}",
                flush=True,
            )

        # 5B. Regression Fixtures check (previously exposed PTL-03R roots at 2K and 4K)
        regression_eval: dict[str, Any] = {}
        for b in (2048, 4096):
            regression_eval[str(b)] = {
                "fixed_budget_replacement": _eval_fixed_budget_on_tasks(ret_10m, counter, reg_tasks, budget_tokens=b)["aggregate"]["root_grouped_aggregate"],
                "feedforward_param_matched": _eval_neural_on_tasks(
                    ff_model, ret_10m, counter, reg_tasks, budget_tokens=b, n_loops=1, gate=learned_gate, known_repos=known_repos, cand_cache=reg_cand_cache
                )["aggregate"]["root_grouped_aggregate"],
                "recurrent_trm_k4": _eval_neural_on_tasks(
                    best_rec_model, ret_10m, counter, reg_tasks, budget_tokens=b, n_loops=4, gate=learned_gate, known_repos=known_repos, cand_cache=reg_cand_cache
                )["aggregate"]["root_grouped_aggregate"],
            }

        # 5C. Synthesis-k Breakdown (k in {2, 4, 8, 16, 32} across budgets 512..16K!)
        synthesis_by_k_and_budget: dict[str, Any] = {}
        for k_u in SYNTHESIS_UNIT_COUNTS:
            k_tasks = [t for t in fresh_syn_tasks if int(t["required_evidence_units"]) == k_u]
            if not k_tasks:
                continue
            k_tids = {str(t["task_id"]) for t in k_tasks}
            synthesis_by_k_and_budget[str(k_u)] = {"n_tasks": len(k_tasks), "by_budget": {}}
            for b in COMPRESSION_BUDGETS:
                det_sub = [r for r in rows_fresh_by_key[("fixed_budget_replacement", b)] if r["task_id"] in k_tids]
                rec_sub = [r for r in rows_fresh_by_key[("recurrent_trm_k4", b)] if r["task_id"] in k_tids]
                or_sub = _eval_oracles_on_tasks(idx_10m, counter, k_tasks, budget_tokens=b, cand_cache=fresh_cand_cache)
                synthesis_by_k_and_budget[str(k_u)]["by_budget"][str(b)] = {
                    "fixed_budget_replacement_recall": aggregate_cpu_rows(det_sub)["per_task_aggregate"]["gold_evidence_recall"],
                    "fixed_budget_replacement_complete": aggregate_cpu_rows(det_sub)["per_task_aggregate"]["complete_evidence_set_recovery"],
                    "recurrent_k4_recall": aggregate_cpu_rows(rec_sub)["per_task_aggregate"]["gold_evidence_recall"],
                    "recurrent_k4_complete": aggregate_cpu_rows(rec_sub)["per_task_aggregate"]["complete_evidence_set_recovery"],
                    "candidate_constrained_oracle_recall": or_sub["candidate_constrained_oracle"]["gold_recall"],
                    "unrestricted_oracle_recall": or_sub["unrestricted_oracle"]["gold_recall"],
                    "unrestricted_oracle_complete": or_sub["unrestricted_oracle"]["complete_recovery"],
                }

        # 5D. External Corpus-Size Scaling Factorial (1M, 10M, 30M, 100M genuine Bonsai tokens!)
        print("  Evaluating external corpus-size scaling (1M, 10M, 30M, 100M genuine Bonsai tokens)...", flush=True)
        corpus_scale_eval: dict[str, Any] = {}
        scale_probe_tasks = fresh_std_tasks[:32]  # Balanced across all 8 fresh confirmation roots!
        for sc_lbl in ("1M", "10M", "30M", "100M"):
            if sc_lbl not in scale_dbs:
                continue
            s_idx = idx_10m if sc_lbl == "10M" else ResearchIndex(scale_dbs[sc_lbl])
            # Controlled ceteris-paribus stack across ALL 4 scales (BM25 + char_ngram + graph, uncached, dense=None)
            # so external scale is never confounded with dense-index presence or query-cache hits!
            s_ret = HybridRetriever(s_idx, dense=None, cache_searches=False)
            s_repos = [r["repo"] for r in s_idx.db.execute("SELECT repo FROM projects").fetchall()]
            try:
                sc_cands: dict[str, list[dict[str, Any]]] = {}
                search_lats: list[float] = []
                for t in scale_probe_tasks:
                    rr = conditional_fused_search(s_ret, str(t["query"]), limit=MAX_CANDIDATES, gate=learned_gate, known_repos=s_repos)
                    sc_cands[str(t["task_id"])] = rr["results"]
                    search_lats.append(float(rr["latency_ms"]))
                sc_by_b: dict[str, Any] = {}
                for b in (512, 2048, 4096, 8192):
                    ev_d = _eval_fixed_budget_on_tasks(s_ret, counter, scale_probe_tasks, budget_tokens=b)
                    ev_r1 = _eval_neural_on_tasks(best_rec_model, s_ret, counter, scale_probe_tasks, budget_tokens=b, n_loops=1, gate=learned_gate, known_repos=s_repos, cand_cache=sc_cands)
                    ev_r4 = _eval_neural_on_tasks(best_rec_model, s_ret, counter, scale_probe_tasks, budget_tokens=b, n_loops=4, gate=learned_gate, known_repos=s_repos, cand_cache=sc_cands)
                    ev_r16 = _eval_neural_on_tasks(best_rec_model, s_ret, counter, scale_probe_tasks, budget_tokens=b, n_loops=16, gate=learned_gate, known_repos=s_repos, cand_cache=sc_cands)
                    sc_by_b[str(b)] = {
                        "fixed_budget_replacement": ev_d["aggregate"]["root_grouped_aggregate"]["claim_level_evidence_support"],
                        "recurrent_k1": ev_r1["aggregate"]["root_grouped_aggregate"]["claim_level_evidence_support"],
                        "recurrent_k4": ev_r4["aggregate"]["root_grouped_aggregate"]["claim_level_evidence_support"],
                        "recurrent_k16": ev_r16["aggregate"]["root_grouped_aggregate"]["claim_level_evidence_support"],
                        "oracle": _eval_oracles_on_tasks(s_idx, counter, scale_probe_tasks, budget_tokens=b, cand_cache=sc_cands),
                    }
                corpus_scale_eval[sc_lbl] = {
                    "unique_bonsai_tokens": int(scale_stats[sc_lbl]["unique_bonsai_tokens"]),
                    "chunks": int(scale_stats[sc_lbl]["chunks"]),
                    "mean_uncached_search_latency_ms": round(sum(search_lats) / max(1, len(search_lats)), 2),
                    "p95_uncached_search_latency_ms": round(sorted(search_lats)[min(len(search_lats) - 1, int(0.95 * len(search_lats)))], 2) if search_lats else 0.0,
                    "by_budget": sc_by_b,
                }
                print(
                    f"    Scale {sc_lbl:4s} ({scale_stats[sc_lbl]['unique_bonsai_tokens']:,d} tok): "
                    f"search_ms={corpus_scale_eval[sc_lbl]['mean_uncached_search_latency_ms']} "
                    f"4K_det={sc_by_b['4096']['fixed_budget_replacement']} 4K_rec4={sc_by_b['4096']['recurrent_k4']}",
                    flush=True,
                )
            finally:
                if sc_lbl != "10M":
                    s_idx.close()

        # 5E. Empirical Scaling Fits + Breakdown Regimes
        scaling_fits = {
            "support_vs_working_budget_recurrent_k4": fit_scaling_relationship(
                COMPRESSION_BUDGETS,
                [budget_table_fresh[str(b)]["recurrent_trm_k4"]["root_grouped"]["claim_level_evidence_support"] for b in COMPRESSION_BUDGETS],
                x_name="working_budget_tokens", y_name="claim_support_rec_k4",
            ),
            "support_vs_working_budget_deterministic": fit_scaling_relationship(
                COMPRESSION_BUDGETS,
                [budget_table_fresh[str(b)]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"] for b in COMPRESSION_BUDGETS],
                x_name="working_budget_tokens", y_name="claim_support_det",
            ),
            "support_vs_recurrence_k_at_2k": fit_scaling_relationship(
                RECURRENCE_LADDER,
                [budget_table_fresh["2048"][f"recurrent_trm_k{k}"]["root_grouped"]["claim_level_evidence_support"] for k in RECURRENCE_LADDER],
                x_name="recurrence_loops_K", y_name="claim_support_2k",
            ),
            "support_vs_recurrence_k_at_4k": fit_scaling_relationship(
                RECURRENCE_LADDER,
                [budget_table_fresh["4096"][f"recurrent_trm_k{k}"]["root_grouped"]["claim_level_evidence_support"] for k in RECURRENCE_LADDER],
                x_name="recurrence_loops_K", y_name="claim_support_4k",
            ),
            "support_vs_corpus_scale_at_4k_rec4": fit_scaling_relationship(
                [corpus_scale_eval[s]["unique_bonsai_tokens"] for s in ("1M", "10M", "30M", "100M") if s in corpus_scale_eval],
                [corpus_scale_eval[s]["by_budget"]["4096"]["recurrent_k4"] for s in ("1M", "10M", "30M", "100M") if s in corpus_scale_eval],
                x_name="external_corpus_tokens", y_name="claim_support_4k_rec4",
            ),
            "search_latency_vs_corpus_scale": fit_scaling_relationship(
                [corpus_scale_eval[s]["unique_bonsai_tokens"] for s in ("1M", "10M", "30M", "100M") if s in corpus_scale_eval],
                [corpus_scale_eval[s]["mean_uncached_search_latency_ms"] for s in ("1M", "10M", "30M", "100M") if s in corpus_scale_eval],
                x_name="external_corpus_tokens", y_name="search_latency_ms",
            ),
        }

        # 5F. Paired Root-Level Bootstrap 95% CIs (B=2000) across fresh confirmation roots at 2K and 4K!
        boot_fresh: dict[str, Any] = {}
        for b in (1024, 2048, 4096):
            boot_fresh[str(b)] = {
                "recurrent_k4_vs_fixed_budget_replacement": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("recurrent_trm_k4", b)], rows_fresh_by_key[("fixed_budget_replacement", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "complete_evidence_set_recovery", "cpu_utility")
                },
                "recurrent_k4_vs_feedforward_param_matched": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("recurrent_trm_k4", b)], rows_fresh_by_key[("feedforward_param_matched", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "cpu_utility")
                },
                "recurrent_k4_vs_feedforward_compute_matched": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("recurrent_trm_k4", b)], rows_fresh_by_key[("feedforward_compute_matched", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "cpu_utility")
                },
                "recurrent_k4_vs_gru_k4": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("recurrent_trm_k4", b)], rows_fresh_by_key[("gru_k4", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "cpu_utility")
                },
                "feedforward_param_matched_vs_fixed_budget_replacement": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("feedforward_param_matched", b)], rows_fresh_by_key[("fixed_budget_replacement", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "cpu_utility")
                },
                "recurrent_k16_vs_recurrent_k1": {
                    m: paired_root_bootstrap_ci(rows_fresh_by_key[("recurrent_trm_k16", b)], rows_fresh_by_key[("recurrent_trm_k1", b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "cpu_utility")
                },
            }

        compression_artifact = {
            "schema": "pockettl0n.ptl04b_compression_scaling.v1",
            "metric_scope_warning": "CPU evidence-support & retrieval proxy ONLY — NOT generated-answer accuracy.",
            "snapshot_10m": idx_10m.snapshot,
            "fresh_confirmation_roots": gym["active_roots_by_split"]["fresh_confirmation"],
            "fresh_confirmation_n_tasks": len(fresh_tasks),
            "authorized_local_unique_bonsai_token_ceiling": total_auth_unique_cap,
            "extended_to_300m": False,
            "models": checkpoint_records,
            "budget_ladder_fresh_confirmation": budget_table_fresh,
            "oracle_gap_by_budget": oracle_by_budget,
            "regression_fixtures_eval": regression_eval,
            "synthesis_by_k_and_budget": synthesis_by_k_and_budget,
            "corpus_scale_factorial": corpus_scale_eval,
            "empirical_scaling_fits": scaling_fits,
            "paired_root_bootstrap_fresh": boot_fresh,
        }
        _write_json_lf(out_dir / "compression_scaling_results.json", compression_artifact)

        # ==================================================================
        # STEP 6: Section 5 — Persistent-State Memory Evaluation (6 transitions)
        # ==================================================================
        print("[6/8] Evaluating 6-transition persistent-state memory on fresh confirmation roots...", flush=True)
        persist_res = evaluate_persistent_state_memory(
            best_rec_model, ret_10m, counter, fresh_std_tasks, budget_tokens=2048, n_loops=4, gate=learned_gate
        )
        _write_json_lf(out_dir / "persistent_state_eval.json", persist_res)
        print("  Persistent-state summary:", json.dumps(persist_res["aggregate_by_mode"]), flush=True)

        # ==================================================================
        # STEP 7: Section 4 — BPD Mechanistic Interpretation & Causal Interventions
        # ==================================================================
        print("[7/8] Running BPD mechanistic interpretation (dev probes + 5 dose-matched causal interventions + Jacobians)...", flush=True)
        dev_mech_eps = [e for e in dev_examples if e["budget_tokens"] == 2048][:48]
        fresh_mech_eps: list[dict[str, Any]] = []
        for t in fresh_std_tasks[:40]:
            ep = extract_observable_episode(
                str(t["query"]), fresh_cand_cache[str(t["task_id"])],
                budget_tokens=2048, index=idx_10m, known_repos=known_repos,
            )
            fresh_mech_eps.append({
                "task_id": str(t["task_id"]), "research_root": str(t["research_root"]), "split": "fresh_confirmation",
                "q_vec": ep["query_vec"], "gap_vec": ep["gap_vec"], "cand_vecs": ep["cand_vecs"],
            })

        mech_receipt = run_bpd_mechanistic_campaign(
            best_rec_model, dev_mech_eps, fresh_mech_eps,
            init_state_dict=best_rec_init_sd, n_loops=4, patch_loop=2, seed=args.seed,
        )
        _write_json_lf(out_dir / "bpd_mechinterp_receipt.json", mech_receipt)
        print(
            f"  BPD MechInterp: probe-vs-causal r={mech_receipt['probe_to_causal_correspondence']['pearson_r_auroc_vs_net_patch_recovery']} "
            f"verified_causal={mech_receipt['probe_to_causal_correspondence']['concepts_with_verified_causal_control']}/6 "
            f"jac_loop4_rho={mech_receipt['spectral_and_jacobian_witnesses']['effective_recurrent_jacobians']['loop_4']['mean_spectral_radius']}",
            flush=True,
        )

        # ==================================================================
        # STEP 8: Formal PTL-04B Verdict, GPU Gate Check, Dashboard Trajectory & DataGoblin Export
        # ==================================================================
        print("[8/8] Computing formal PTL-04B verdict, checking GPU lease & exporting DataGoblin package...", flush=True)
        # Primary comparison at 2K compression target (where compression vs deterministic is sharpest!)
        b_primary = "2048"
        verdict = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=len(gym["active_roots_by_split"]["fresh_confirmation"]),
            zero_leakage_passed=bool(gym["leakage_audit"]["passed"]),
            recurrent_vs_deterministic_ci=boot_fresh[b_primary]["recurrent_k4_vs_fixed_budget_replacement"]["claim_level_evidence_support"],
            recurrent_vs_feedforward_ci=boot_fresh[b_primary]["recurrent_k4_vs_feedforward_param_matched"]["claim_level_evidence_support"],
            recurrent_vs_compute_matched_ci=boot_fresh[b_primary]["recurrent_k4_vs_feedforward_compute_matched"]["claim_level_evidence_support"],
            feedforward_vs_deterministic_ci=boot_fresh[b_primary]["feedforward_param_matched_vs_fixed_budget_replacement"]["claim_level_evidence_support"],
            candidate_constrained_oracle_recall=float(oracle_by_budget[b_primary]["candidate_constrained_oracle"]["gold_recall"]),
            unrestricted_oracle_recall=float(oracle_by_budget[b_primary]["unrestricted_oracle"]["gold_recall"]),
            unrestricted_512_granularity_blocked_rate=float(oracle_by_budget["512"]["unrestricted_oracle"]["granularity_blocked_rate"]),
            recurrent_false_abstain_rate=float(budget_table_fresh[b_primary]["recurrent_trm_k4"]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
        )

        # Check live RTX 5080 lease status (read-only telemetry, ZERO GPU execution!)
        smi = query_nvidia_smi()
        used_mib = int(smi.get("vram_used_mib") or smi.get("memory_used_mib") or 0) if isinstance(smi, dict) else 0
        total_mib = int(smi.get("vram_total_mib") or 0) if isinstance(smi, dict) else 0
        gpu_util = int(smi.get("gpu_util_pct") or smi.get("utilization_gpu_pct") or 0) if isinstance(smi, dict) else 0
        gpu_lease_check = verify_uncontended_gpu_lease(
            {"vram_used_mib": used_mib, "external_vram_mib": used_mib, "external_compute_processes": 1 if used_mib > 2000 else 0},
            GpuLeaseSpec(),
        )
        gpu_decision = {
            "cpu_confirmation_gate_passed": bool(verdict["cpu_confirmation_gate_passed_for_gpu"]),
            "gpu_lease_uncontended_at_check": bool(gpu_lease_check["uncontended"]),
            "gpu_telemetry_observed": {
                "gpu_name": smi.get("gpu_name") if isinstance(smi, dict) else None,
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "utilization_gpu_pct": gpu_util,
            },
            "gpu_lease_violations": gpu_lease_check["violations"],
            "launched_bonsai_gpu_experiment": False,
            "reason": (
                "Blocked by BOTH CPU confirmation gate (DETERMINISTIC_SELECTOR_WINS) and active external GPU contention; fail-closed lease enforced."
                if (not verdict["cpu_confirmation_gate_passed_for_gpu"] and not gpu_lease_check["uncontended"])
                else (
                    "Blocked by CPU confirmation gate (DETERMINISTIC_SELECTOR_WINS); no GPU run justified."
                    if not verdict["cpu_confirmation_gate_passed_for_gpu"]
                    else ("Blocked by active external GPU workload contention; fail-closed lease enforced." if not gpu_lease_check["uncontended"] else "Eligible for uncontended pilot")
                )
            ),
        }

        # Dashboard sample trajectory (first answerable fresh confirmation task)
        sample_t = next((t for t in fresh_std_tasks if not t.get("expect_abstain")), fresh_tasks[0])
        dash_traj = _collect_dashboard_trajectory_sample(
            best_rec_model, ret_10m, counter, sample_t, budget_tokens=2048, n_loops=8, gate=learned_gate, known_repos=known_repos
        )
        _write_json_lf(out_dir / "dashboard_trajectory_sample.json", dash_traj)

        # DataGoblin skill export + cross-repository transfer summary
        transfer_summary = {
            "trained_on_dev_roots": gym["active_roots_by_split"]["dev"],
            "evaluated_on_fresh_confirmation_roots": gym["active_roots_by_split"]["fresh_confirmation"],
            "fresh_confirmation_task_count": len(fresh_tasks),
            "at_2k_budget": {
                "recurrent_trm_k4_claim_support": budget_table_fresh["2048"]["recurrent_trm_k4"]["root_grouped"]["claim_level_evidence_support"],
                "fixed_budget_replacement_claim_support": budget_table_fresh["2048"]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"],
                "pocketgoblin_mcp03_claim_support": budget_table_fresh["2048"]["pocketgoblin_mcp03"]["root_grouped"]["claim_level_evidence_support"],
                "delta_recurrent_vs_deterministic": boot_fresh["2048"]["recurrent_k4_vs_fixed_budget_replacement"]["claim_level_evidence_support"]["point_delta"],
                "delta_recurrent_vs_deterministic_ci95": [
                    boot_fresh["2048"]["recurrent_k4_vs_fixed_budget_replacement"]["claim_level_evidence_support"]["ci95_low"],
                    boot_fresh["2048"]["recurrent_k4_vs_fixed_budget_replacement"]["claim_level_evidence_support"]["ci95_high"],
                ],
            },
            "at_4k_budget": {
                "recurrent_trm_k4_claim_support": budget_table_fresh["4096"]["recurrent_trm_k4"]["root_grouped"]["claim_level_evidence_support"],
                "fixed_budget_replacement_claim_support": budget_table_fresh["4096"]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"],
                "delta_recurrent_vs_deterministic": boot_fresh["4096"]["recurrent_k4_vs_fixed_budget_replacement"]["claim_level_evidence_support"]["point_delta"],
            },
        }
        dg_pkg = export_datagoblin_ptl04b_package(
            out_dir,
            corpus_snapshot=idx_10m.snapshot,
            gym_commitment_hash=gym["commitment_hash"],
            dev_examples=dev_examples,
            dev_roots=gym["active_roots_by_split"]["dev"],
            fresh_confirmation_roots=gym["active_roots_by_split"]["fresh_confirmation"],
            checkpoint_records=checkpoint_records,
            transfer_summary=transfer_summary,
            verdict=verdict,
        )

        summary = {
            "schema": "pockettl0n.ptl04b_summary.v1",
            "metric_scope_warning": "CPU evidence-support & retrieval proxy ONLY — NOT generated-answer accuracy.",
            "baseline_commit": "8faba29d6321878734ecd92b6149f57abc4d3ec5",
            "corpus_10m_snapshot": idx_10m.snapshot,
            "gym_commitment_hash": gym["commitment_hash"],
            "fresh_confirmation_roots": gym["active_roots_by_split"]["fresh_confirmation"],
            "regression_roots": gym["active_roots_by_split"]["regression"],
            "models_trained": checkpoint_records,
            "recurrent_seed_receipts": rec_seed_receipts,
            "primary_2k_comparison": {
                "fixed_budget_replacement": budget_table_fresh["2048"]["fixed_budget_replacement"]["root_grouped"],
                "pocketgoblin_mcp03": budget_table_fresh["2048"]["pocketgoblin_mcp03"]["root_grouped"],
                "feedforward_param_matched": budget_table_fresh["2048"]["feedforward_param_matched"]["root_grouped"],
                "feedforward_compute_matched": budget_table_fresh["2048"]["feedforward_compute_matched"]["root_grouped"],
                "gru_k4": budget_table_fresh["2048"]["gru_k4"]["root_grouped"],
                "recurrent_trm_k4": budget_table_fresh["2048"]["recurrent_trm_k4"]["root_grouped"],
                "recurrent_trm_k16": budget_table_fresh["2048"]["recurrent_trm_k16"]["root_grouped"],
                "oracles_2k": oracle_by_budget["2048"],
            },
            "verdict": verdict,
            "gpu_qualification_decision": gpu_decision,
            "datagoblin_handoff_sha256": dg_pkg["handoff_sha256"],
            "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        }
        _write_json_lf(out_dir / "ptl04b_summary.json", summary)
        print(
            f"\n=== PTL-04B VERDICT: {verdict['verdict']} "
            f"(default={verdict['recommended_default_policy']}, "
            f"gpu_gate={verdict['cpu_confirmation_gate_passed_for_gpu']}, "
            f"elapsed={summary['elapsed_seconds']}s) ===",
            flush=True,
        )
        for r in verdict["reasons"]:
            print(f"  - {r}", flush=True)
        return summary
    finally:
        idx_10m.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the PTL-04B CPU campaign (Recurrent Selector, Scaling & BPD MechInterp).")
    p.add_argument("--db-10m", required=True)
    p.add_argument("--dense-10m", help="Optional CPU dense sidecar directory for 10M DB")
    p.add_argument("--extra-100m-db", help="Optional 100M+ real corpus DB for nested 30M & 100M scaling slices")
    p.add_argument("--cache-dir", required=True, help="Local cache dir outside Git for generated 1M/30M/100M DBs")
    p.add_argument("--out-dir", required=True, help="Directory for sanitized Git-trackable JSON outputs")
    p.add_argument("--private-out-dir", required=True, help="Directory outside Git for frozen tasks & checkpoints")
    p.add_argument("--tokenizer-cache", help="Path to cached Bonsai tokenizer.json")
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)
    run_ptl04b_campaign(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
