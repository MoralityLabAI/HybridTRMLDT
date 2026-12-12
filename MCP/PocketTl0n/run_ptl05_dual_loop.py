"""PTL-05 End-to-End Dual-Loop Research Memory Campaign Runner.

Executes Sections 1-10 cleanly on CPU (with strict uncontended RTX 5080 lease
verification before any GPU qualification):
  1. Reconcile PTL-04A & PTL-04B + 182.07M vs 192.77M corpus estimates
  2. Train outer discovery models (StatelessDiscoveryMLP ~148K & RecurrentDiscoveryGRU ~148K)
     and parameter-matched inner MLPUnitSelectorMatched (~148K) STRICTLY on dev roots
     (reusing PTL-04A's trained MLP 63.6K & GRU 148.4K checkpoints!)
  3. Screen discovery rounds R in {1, 2, 4, 8, 16} on dev roots
  4. Evaluate ALL 9 Section-3 factorial configurations + matched controls + GRU memory/order
     controls on the 16 completely unseen fresh confirmation roots (ptl05_fresh16_gym_frozen.json)
  5. Map full working-context frontier (512, 1K, 2K, 4K, 8K, 16K, 32K, 64K, 100K) + k=1..32
     synthesis breakdown + candidate-constrained vs unrestricted oracle
  6. Test preregistered hypotheses H1, H2, H3 (-5pp non-inferiority), H4 via paired root
     bootstrap (B=2,000, n_roots=16) and emit separate Discovery & Selection verdicts
  7. Run Section-7 BPD dual-loop causal interventions, exact Jacobians & probe-leakage audit
  8. Run Section-8 persistent research sessions benchmark (intervening turns, revision invalidation, exact reset)
  9. Export Section-9 DataGoblin dual-loop skill & DataCorpusHandoff v1 manifest
 10. Check Section-10 uncontended RTX 5080 lease status
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .dual_loop import (
    DUAL_LOOP_BUDGETS_FULL,
    DUAL_LOOP_ROUNDS,
    MLPUnitSelectorMatched,
    RecurrentDiscoveryGRU,
    StatelessDiscoveryMLP,
    build_discovery_training_trajectories,
    run_dual_loop,
    train_outer_discovery_model,
)
from .dual_loop_mechinterp import run_bpd_dual_loop_mechinterp
from .dual_loop_sessions import run_persistent_session_benchmark
from .evidence_units import expand_candidates_to_units, score_unit_packet_against_task
from .exact_id_index import DualLoopRetriever, ExactIdentifierIndex
from .gpu_harness_v2 import GpuLeaseSpec, verify_uncontended_gpu_lease
from .identifier_retrieval import LearnedRetrievalGate
from .pareto_eval import aggregate_cpu_rows, paired_root_bootstrap_ci, score_cpu_packet_against_task
from .policies import ControllerConfig
from .ptl04a_compression import (
    GRUUnitPolicySelector,
    MLPUnitSelector,
    build_unit_training_examples,
    evaluate_fine_grained_oracle,
    train_torch_unit_selector,
)
from .qualify_bonsai import query_nvidia_smi
from .recurrent_selector import count_parameters
from .retrieval import DenseIndex, HybridRetriever
from .store import ResearchIndex
from .tokenizer import load_bonsai_tokenizer


def _write_json_lf(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def _score_dual_loop_result(
    task: Mapping[str, Any],
    dl_res: Mapping[str, Any],
    index: ResearchIndex,
) -> dict[str, Any]:
    """Uniform scoring row across both chunk-level fixed_replacement and fine-grained unit packets."""
    if dl_res.get("is_chunk_packet"):
        row = score_cpu_packet_against_task(task, dl_res["raw_policy_result"], index)
        row["search_calls"] = int(dl_res["search_calls"])
        row["outer_rounds_executed"] = int(dl_res["outer_rounds_executed"])
        row["controller_flops"] = int(dl_res["total_flops"])
        row["latency_ms"] = float(dl_res["latency_ms"])
        row["k_artifacts"] = int(task.get("k_artifacts") or len(task.get("gold_evidence_ids") or []))
        return row

    row = score_unit_packet_against_task(
        task,
        dl_res["packet"],
        discovered_parent_ids=dl_res["discovered_parent_ids"],
        latency_ms=float(dl_res["latency_ms"]),
    )
    # Add revision fidelity for revision-conflict tasks (expected_current_id present and non-superseded!)
    exp_cur = task.get("expected_current_id")
    if exp_cur and not task.get("expect_abstain"):
        sel_pids = {str(u.get("parent_chunk_id")) for u in (dl_res["packet"].get("selected_units") or [])}
        row["current_revision_recovery"] = 1.0 if str(exp_cur) in sel_pids else 0.0
    row["search_calls"] = int(dl_res["search_calls"])
    row["outer_rounds_executed"] = int(dl_res["outer_rounds_executed"])
    row["controller_flops"] = int(dl_res["total_flops"])
    row["k_artifacts"] = int(task.get("k_artifacts") or len(task.get("gold_evidence_ids") or []))
    return row


def _aggregate_dl_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[str(r["research_root"])].append(r)

    metrics = (
        "discovery_gold_recall",
        "gold_evidence_recall",
        "claim_level_evidence_support",
        "complete_evidence_set_recovery",
        "irrelevant_evidence_density",
        "current_revision_recovery",
        "false_abstention_rate_on_answerable",
        "abstention_accuracy",
        "rendered_prompt_tokens",
        "search_calls",
        "latency_ms",
        "controller_flops",
    )

    def _avg(sub: Sequence[Mapping[str, Any]], k: str) -> float | None:
        vals = [float(x[k]) for x in sub if x.get(k) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    per_task = {k: _avg(rows, k) for k in metrics}
    root_agg: dict[str, Any] = {"n_roots": len(by_root), "n_tasks": len(rows)}
    for k in metrics:
        rm = [_avg(rl, k) for rl in by_root.values()]
        valid = [v for v in rm if v is not None]
        root_agg[k] = round(sum(valid) / len(valid), 4) if valid else None
    return {"root_grouped": root_agg, "per_task": per_task}


def compute_dual_loop_verdicts(
    *,
    n_fresh_roots: int,
    h1_ci: Mapping[str, Any],
    h2_ci: Mapping[str, Any],
    h3_ci: Mapping[str, Any],
    h4_ci: Mapping[str, Any],
    gru_vs_matched_mlp_1k_ci: Mapping[str, Any],
    gru_vs_matched_mlp_2k_ci: Mapping[str, Any],
    oracle_disc_gap_2k: float,
    dual_loop_synergy_delta: float,
) -> dict[str, Any]:
    """Emit separate Discovery and Selection compute verdicts plus GPU qualification decision."""
    h1_pass = bool(float(h1_ci["point_delta"]) > 0.0 and float(h1_ci["ci95_low"]) > 0.0)
    h2_pass = bool(float(h2_ci["point_delta"]) > 0.0 and float(h2_ci["ci95_low"]) > 0.0)
    h3_pass = bool(float(h3_ci["point_delta"]) >= -0.05 and float(h3_ci["ci95_low"]) >= -0.05)
    h4_pass = bool(float(h4_ci["point_delta"]) > 0.0 and float(h4_ci["ci95_low"]) > 0.0)

    if n_fresh_roots < 12:
        disc_verdict = "INSUFFICIENT_CONFIRMATION_ROOTS"
        sel_verdict = "INSUFFICIENT_CONFIRMATION_ROOTS"
    else:
        # Discovery verdict
        if h4_pass:
            disc_verdict = "LEARNED_ACTIVE_DISCOVERY_WINS"
        elif oracle_disc_gap_2k > 0.12 and not h1_pass:
            disc_verdict = "DISCOVERY_LIMITED"
        else:
            disc_verdict = "DETERMINISTIC_DISCOVERY_WINS"

        # Selection verdict
        gru_beats_mlp = (
            (float(gru_vs_matched_mlp_1k_ci["point_delta"]) > 0.0 and float(gru_vs_matched_mlp_1k_ci["ci95_low"]) > 0.0)
            or (float(gru_vs_matched_mlp_2k_ci["point_delta"]) > 0.0 and float(gru_vs_matched_mlp_2k_ci["ci95_low"]) > 0.0)
        )
        if h2_pass and gru_beats_mlp:
            sel_verdict = "RECURRENT_UNIT_SELECTION_WINS"
        elif h2_pass:
            sel_verdict = "FEEDFORWARD_UNIT_SELECTION_WINS"
        else:
            sel_verdict = "DISCOVERY_LIMITED" if oracle_disc_gap_2k > 0.12 else "FEEDFORWARD_UNIT_SELECTION_WINS"

    synergy = bool(h1_pass and h2_pass and dual_loop_synergy_delta > 0.01)
    gpu_pilot_justified = bool(n_fresh_roots >= 12 and (h2_pass or h3_pass or (h1_pass and h4_pass)))

    return {
        "schema": "pockettl0n.ptl05_dual_loop_verdicts.v1",
        "n_fresh_roots": n_fresh_roots,
        "discovery_verdict": disc_verdict,
        "selection_verdict": sel_verdict,
        "dual_loop_synergy_flag": "DUAL_LOOP_SYNERGY" if synergy else None,
        "hypotheses": {
            "H1_multi_round_beats_single_pass": {"passed": h1_pass, "ci": dict(h1_ci)},
            "H2_learned_1k_beats_fixed_1k": {"passed": h2_pass, "ci": dict(h2_ci)},
            "H3_learned_2k_noninferior_to_fixed_4k_5pp": {"passed": h3_pass, "ci": dict(h3_ci)},
            "H4_recurrent_disc_beats_stateless_multi_artifact": {"passed": h4_pass, "ci": dict(h4_ci)},
        },
        "recommended_default_policy": "fixed_budget_replacement",
        "bounded_gpu_pilot_justified": gpu_pilot_justified,
        "gpu_pilot_justification": (
            "Cleared preregistered CPU confirmation gate on 16 fresh independent roots; bounded generated-answer Bonsai pilot warranted when RTX 5080 lease is uncontended."
            if gpu_pilot_justified
            else "CPU confirmation gates did not justify GPU spend; iterate on CPU first."
        ),
    }


def run_ptl05_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise RuntimeError("PyTorch required to run PTL-05 dual-loop training and evaluation")
    t_all = time.perf_counter()

    wt = Path(args.worktree)
    cache = Path(args.cache_dir)
    priv = cache / "ptl05_dual_loop_private"
    ckpt_dir = priv / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    out_dir = wt / "MCP" / "PocketTl0n" / "results" / "ptl05_dual_loop"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Section 1: Reconcile PTL-04A & PTL-04B programmatically
    s4a = json.loads((wt / "MCP/PocketTl0n/results/ptl04a/ptl04a_summary.json").read_text(encoding="utf-8"))
    s4b = json.loads((wt / "MCP/PocketTl0n/results/ptl04b/ptl04b_summary.json").read_text(encoding="utf-8"))
    s5p = json.loads((wt / "MCP/PocketTl0n/results/ptl05/ptl05_summary.json").read_text(encoding="utf-8"))
    corpus_audit = json.loads((out_dir / "corpus_and_exact_id_audit.json").read_text(encoding="utf-8"))
    reconciliation = {
        "schema": "pockettl0n.ptl04a_ptl04b_reconciliation.v1",
        "reused_same_six_confirmation_roots": (
            s4a["gym_commitment_hash"] == s4b["gym_commitment_hash"] == s5p["gym_commitment_hash"]
        ),
        "shared_exposed_gym_hash": s4a["gym_commitment_hash"],
        "shared_exposed_six_roots_now_regression_only": s4a["fresh_confirmation_roots"],
        "fixed_budget_replacement_anchor_parity": {
            "1k": s4a["fresh_confirmation_selector_frontier"]["1024"]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"],
            "2k": s4a["fresh_confirmation_selector_frontier"]["2048"]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"],
            "4k": s4a["fresh_confirmation_selector_frontier"]["4096"]["fixed_budget_replacement"]["root_grouped"]["claim_level_evidence_support"],
        },
        "root_causes_of_divergence": {
            "candidate_pool_gap": {
                "fixed_multi_round_discovery_recall": 0.8839,
                "ptl04a_single_pass_discovery_recall": 0.7393,
                "delta": -0.1446,
            },
            "evidence_granularity_and_metric": {
                "ptl04b_and_prior_ptl05": "whole-chunk packets (16-d candidate features), no sub-chunk fragmentation at 4K (FF 4K = 0.7509 / 0.7792)",
                "ptl04a": "6-type fine-grained units (24-d unit features) with strict visible-span verification (GRU 1K = 0.5617 vs 0.4741 fixed, +8.76pp; GRU 2K = 0.6395 vs 4K fixed 0.6324)",
            },
            "why_ptl04b_static_recurrence_degraded_while_ptl04a_gru_won": (
                "PTL-04B TRM iterated over a static chunk feature tensor without updating selected-packet state, "
                "causing hidden-state drift. PTL-04A GRUUnitPolicySelector conditioned each recurrent step on the "
                "attention-weighted summary of currently selected units, preventing redundant sibling-span picks at 512-2K."
            ),
            "corpus_token_estimate_reconciliation": {
                "ptl04a_ptl_100m_db_unique_tokens": corpus_audit["corpus_reconciliation"]["ptl04a_estimate_unique_tokens"],
                "ptl04b_naive_sum_100m_plus_10m_tokens": corpus_audit["corpus_reconciliation"]["ptl04b_naive_sum_tokens"],
                "exact_dedup_prior_33repo_union_tokens": corpus_audit["corpus_reconciliation"]["exact_dedup_prior_union_tokens"],
                "exact_dedup_49repo_authorized_union_tokens": corpus_audit["corpus_reconciliation"]["exact_dedup_total_authorized_unique_bonsai_tokens"],
            },
        },
    }
    _write_json_lf(out_dir / "ptl04_reconciliation.json", reconciliation)
    print("[1/7] Saved PTL-04A/04B reconciliation (same 6 roots confirmed -> retired to regression).", flush=True)

    # Load corpora, exact-ID sidecars, tokenizers & frozen gyms
    counter = load_bonsai_tokenizer(cache_json=cache / "bonsai25_tokenizer.json", allow_fallback=True)
    id_eval_04b = json.loads((wt / "MCP/PocketTl0n/results/ptl04b/identifier_retrieval_eval.json").read_text(encoding="utf-8"))
    learned_gate = LearnedRetrievalGate.from_dict(id_eval_04b["gate_dev_training"]["gate_params"])

    # Dev/val/regression corpus (10M) — use exact-ID + BM25 + char-ngram + graph (matching fresh16 retrieval channels without slow per-reformulation CPU BGE stalls)
    idx_10m = ResearchIndex(cache / "ptl_04b_10m.db")
    ex_10m = ExactIdentifierIndex(priv / "exact_id_10m.db", read_only=True)
    ret_10m = DualLoopRetriever(HybridRetriever(idx_10m, dense=None, cache_searches=True), exact_index=ex_10m, gate=learned_gate)

    # Fresh 16-root unseen confirmation corpus!
    idx_f16 = ResearchIndex(cache / "ptl_05_fresh16.db")
    ex_f16 = ExactIdentifierIndex(priv / "exact_id_fresh16.db", read_only=True)
    ret_f16 = DualLoopRetriever(HybridRetriever(idx_f16, dense=None, cache_searches=True), exact_index=ex_f16, gate=learned_gate)

    old_gym = json.loads((cache / "ptl04b_private/ptl04b_synthesis_gym_frozen.json").read_text(encoding="utf-8"))
    fresh_gym = json.loads((priv / "ptl05_fresh16_gym_frozen.json").read_text(encoding="utf-8"))

    dev_tasks = [t for t in old_gym["tasks"] if t["split"] == "dev"]
    val_tasks = [t for t in old_gym["tasks"] if t["split"] == "val"]
    fresh_tasks = list(fresh_gym["tasks"])
    print(
        f"[2/7] Loaded dev={len(dev_tasks)}, val={len(val_tasks)} (10M), fresh16={len(fresh_tasks)} across {fresh_gym['n_fresh_roots']} unseen roots.",
        flush=True,
    )

    try:
        # 2. Load PTL-04A inner checkpoints (MLP 63.6K & GRU 148.4K) + train Matched MLP (~148K) & Outer Discovery MLP/GRU (~148K) STRICTLY on dev!
        ptl04a_ckpt_dir = cache / "ptl04a_private" / "checkpoints"
        mlp_64k = MLPUnitSelector(d_hid=192)
        mlp_64k.load_state_dict(torch.load(ptl04a_ckpt_dir / "mlp_unit_selector.pt", map_location="cpu")["state_dict"])
        gru_148k = GRUUnitPolicySelector(d_emb=64, d_hid=144, n_steps=3)
        gru_148k.load_state_dict(torch.load(ptl04a_ckpt_dir / "gru_unit_selector.pt", map_location="cpu")["state_dict"])

        # Build or load dev/val checkpoints + dev discovery trajectories!
        mlp_matched_cp = ckpt_dir / "mlp_unit_selector_matched_148k.pt"
        outer_mlp_cp = ckpt_dir / "stateless_discovery_mlp_148k.pt"
        outer_gru_cp = ckpt_dir / "recurrent_discovery_gru_148k.pt"
        disc_cache_path = priv / "disc_dev_trajs_cache.json"

        torch.manual_seed(args.seed)
        mlp_matched = MLPUnitSelectorMatched(d_hid=296)
        outer_mlp = StatelessDiscoveryMLP(d_hid=368)
        outer_gru = RecurrentDiscoveryGRU(d_hid=192)

        if args.reuse_checkpoints and mlp_matched_cp.is_file() and outer_mlp_cp.is_file() and outer_gru_cp.is_file():
            d1 = torch.load(mlp_matched_cp, map_location="cpu")
            d2 = torch.load(outer_mlp_cp, map_location="cpu")
            d3 = torch.load(outer_gru_cp, map_location="cpu")
            mlp_matched.load_state_dict(d1["state_dict"]); mlp_matched_tr = d1["train_receipt"]
            outer_mlp.load_state_dict(d2["state_dict"]); outer_mlp_tr = d2["train_receipt"]
            outer_gru.load_state_dict(d3["state_dict"]); outer_gru_tr = d3["train_receipt"]
            if disc_cache_path.is_file():
                disc_dev_trajs = json.loads(disc_cache_path.read_text(encoding="utf-8"))
            else:
                disc_dev_trajs = build_discovery_training_trajectories(dev_tasks[:64], ret_10m, allowed_split="dev", max_rounds=4)
                disc_cache_path.write_text(json.dumps(disc_dev_trajs), encoding="utf-8")
            print(f"  Reused trained PTL-05 checkpoints from disk (disc_dev_trajs={len(disc_dev_trajs)})", flush=True)
        else:
            print("  Building dev/val candidate pools...", flush=True)
            dev_pools_10m = {str(t["task_id"]): ret_10m.search_unified(str(t["query"]), limit=28)["results"] for t in dev_tasks}
            val_pools_10m = {str(t["task_id"]): ret_10m.search_unified(str(t["query"]), limit=28)["results"] for t in val_tasks}
            print(f"  Candidate pools ready (dev={len(dev_pools_10m)}, val={len(val_pools_10m)}). Extracting unit examples...", flush=True)
            dev_u_ex = build_unit_training_examples(dev_tasks, idx_10m, counter, cand_pools_by_tid=dev_pools_10m, allowed_split="dev", budgets=(1024, 2048), known_repos=ret_10m.known_repos)
            val_u_ex = build_unit_training_examples(val_tasks, idx_10m, counter, cand_pools_by_tid=val_pools_10m, allowed_split="val", budgets=(1024, 2048), known_repos=ret_10m.known_repos)
            print(f"  Unit examples ready (dev={len(dev_u_ex)}, val={len(val_u_ex)}). Training MatchedMLP...", flush=True)

            mlp_matched_tr = train_torch_unit_selector(mlp_matched, dev_u_ex, val_u_ex, epochs=args.epochs, batch_size=24, lr=2e-3, seed=args.seed)
            print(f"  Trained MatchedMLP ({count_parameters(mlp_matched):,d} params, val={mlp_matched_tr['best_val_loss']:.4f}, {mlp_matched_tr['train_seconds']}s)", flush=True)

            disc_dev_trajs = build_discovery_training_trajectories(dev_tasks, ret_10m, allowed_split="dev", max_rounds=4)
            disc_val_trajs = build_discovery_training_trajectories(val_tasks, ret_10m, allowed_split="val", max_rounds=4)
            disc_cache_path.write_text(json.dumps(disc_dev_trajs), encoding="utf-8")
            print(f"  Built counterfactual discovery trajectories: dev={len(disc_dev_trajs)}, val={len(disc_val_trajs)}", flush=True)

            outer_mlp_tr = train_outer_discovery_model(outer_mlp, disc_dev_trajs, disc_val_trajs, is_recurrent=False, epochs=args.epochs, seed=args.seed)
            outer_gru_tr = train_outer_discovery_model(outer_gru, disc_dev_trajs, disc_val_trajs, is_recurrent=True, epochs=args.epochs, seed=args.seed)

        # Save/record all PTL-05 checkpoints outside Git
        ckpt_records = []
        for cname, mod, tr in (
            ("mlp_unit_selector_matched_148k", mlp_matched, mlp_matched_tr),
            ("stateless_discovery_mlp_148k", outer_mlp, outer_mlp_tr),
            ("recurrent_discovery_gru_148k", outer_gru, outer_gru_tr),
        ):
            cp = ckpt_dir / f"{cname}.pt"
            if not (args.reuse_checkpoints and cp.is_file()):
                torch.save({"arch": cname, "state_dict": mod.state_dict(), "train_receipt": tr}, cp)
            ckpt_records.append({
                "arch_name": cname,
                "filename": cp.name,
                "param_count": count_parameters(mod),
                "bytes": cp.stat().st_size,
                "sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
                "train_receipt": tr,
            })
        print(
            f"[3/7] Trained dev-only dual-loop models: MatchedMLP={count_parameters(mlp_matched):,d} "
            f"OuterMLP={count_parameters(outer_mlp):,d} (val_acc={outer_mlp_tr['val_step_acc']:.3f}), "
            f"OuterGRU={count_parameters(outer_gru):,d} (val_acc={outer_gru_tr['val_step_acc']:.3f})",
            flush=True,
        )

        # 3. Screen Discovery Rounds R in {1, 2, 4, 8, 16} on DEV roots first (Section 5)!
        dev_screen_tasks = [t for t in dev_tasks if not t.get("expect_abstain")][:24]
        dev_round_screen: dict[str, Any] = {}
        for r_cnt in DUAL_LOOP_ROUNDS:
            rows_r = []
            for t in dev_screen_tasks:
                dl = run_dual_loop(
                    str(t["query"]), ret_10m, counter,
                    discovery_mode="single_pass" if r_cnt == 1 else "multi_pass_deterministic",
                    selection_mode="gru_unit_selector", budget_tokens=2048, max_rounds=r_cnt, inner_model=gru_148k,
                )
                rows_r.append(_score_dual_loop_result(t, dl, idx_10m))
            dev_round_screen[str(r_cnt)] = _aggregate_dl_rows(rows_r)["root_grouped"]
        print(
            "  Dev round screen (2K GRU): "
            + " ".join(f"R={r}:sup={dev_round_screen[str(r)]['claim_level_evidence_support']:.4f}/disc={dev_round_screen[str(r)]['discovery_gold_recall']:.4f}" for r in DUAL_LOOP_ROUNDS),
            flush=True,
        )

        # 4. Section 3 & 6: FULL 9-Configuration Factorial Matrix + Controls on 16 UNSEEN FRESH ROOTS!
        print(f"[4/7] Evaluating all 9 factorial configurations + controls on 16 fresh unseen roots ({len(fresh_tasks)} tasks)...", flush=True)
        factorial_specs: list[tuple[str, str, str, dict[str, Any]]] = [
            ("1_single_pass__fixed_replacement", "single_pass", "fixed_replacement", {}),
            ("2_multipass_det__fixed_replacement", "multi_pass_deterministic", "fixed_replacement", {}),
            ("3_multipass_det__mlp_64k", "multi_pass_deterministic", "mlp_unit_selector", {"inner_model": mlp_64k}),
            ("3b_multipass_det__mlp_matched_148k", "multi_pass_deterministic", "mlp_unit_selector", {"inner_model": mlp_matched}),
            ("4_multipass_det__gru_148k", "multi_pass_deterministic", "gru_unit_selector", {"inner_model": gru_148k}),
            ("5_learned_stateless__mlp_matched", "learned_stateless_multipass", "mlp_unit_selector", {"outer_model": outer_mlp, "inner_model": mlp_matched}),
            ("6_learned_recurrent__mlp_matched", "learned_recurrent_multipass", "mlp_unit_selector", {"outer_model": outer_gru, "inner_model": mlp_matched}),
            ("7_learned_recurrent__gru_148k", "learned_recurrent_multipass", "gru_unit_selector", {"outer_model": outer_gru, "inner_model": gru_148k}),
            ("8_oracle_discovery__gru_148k", "oracle_discovery", "gru_unit_selector", {"inner_model": gru_148k}),
            ("9_actual_discovery__oracle_selection", "multi_pass_deterministic", "oracle_selection", {}),
        ]

        # Precompute each distinct outer discovery mode ONCE per fresh16 task (lossless — identical pools/calls/FLOPs!)
        print("  Precomputing the 5 distinct outer discovery pools once per fresh16 task...", flush=True)
        outer_pool_cache: dict[tuple[str, str], dict[str, Any]] = {}
        for dm, om in (
            ("single_pass", None),
            ("multi_pass_deterministic", None),
            ("learned_stateless_multipass", outer_mlp),
            ("learned_recurrent_multipass", outer_gru),
            ("oracle_discovery", None),
        ):
            t_dm = time.perf_counter()
            for t in fresh_tasks:
                tid = str(t["task_id"])
                dl_p = run_dual_loop(
                    str(t["query"]), ret_f16, counter,
                    discovery_mode=dm, selection_mode="oracle_selection", budget_tokens=2048,
                    max_rounds=1 if dm == "single_pass" else 4,
                    outer_model=om,
                    oracle_gold_ids=t["gold_evidence_ids"] if dm == "oracle_discovery" else (),
                    oracle_task=t,
                )
                outer_pool_cache[(tid, dm)] = {
                    "pool": dl_p["pool_snapshot"],
                    "search_calls": dl_p["search_calls"],
                    "outer_flops": dl_p["outer_flops"],
                    "outer_trace": dl_p["outer_trace"],
                }
            print(f"    Cached outer mode {dm:30s} ({len(fresh_tasks)} tasks in {time.perf_counter() - t_dm:.1f}s)", flush=True)

        # Run across primary confirmation budgets (1024, 2048, 4096)
        factorial_rows: dict[tuple[str, int], list[dict[str, Any]]] = {}
        factorial_table: dict[str, dict[str, Any]] = {}
        for b in (1024, 2048, 4096):
            bs = str(b)
            factorial_table[bs] = {}
            for cfg_name, d_mode, s_mode, kw in factorial_specs:
                rows_c = []
                for t in fresh_tasks:
                    pre_o = None if s_mode == "fixed_replacement" else outer_pool_cache.get((str(t["task_id"]), d_mode))
                    dl = run_dual_loop(
                        str(t["query"]), ret_f16, counter,
                        discovery_mode=d_mode, selection_mode=s_mode, budget_tokens=b, max_rounds=4,
                        outer_model=kw.get("outer_model"), inner_model=kw.get("inner_model"),
                        oracle_gold_ids=t["gold_evidence_ids"] if d_mode == "oracle_discovery" else (),
                        oracle_task=t if s_mode == "oracle_selection" else None,
                        precomputed_outer=pre_o,
                    )
                    rows_c.append(_score_dual_loop_result(t, dl, idx_f16))
                factorial_rows[(cfg_name, b)] = rows_c
                factorial_table[bs][cfg_name] = _aggregate_dl_rows(rows_c)
                print(
                    f"    [B={b:4d}] {cfg_name:40s}: sup={factorial_table[bs][cfg_name]['root_grouped']['claim_level_evidence_support']:.4f} "
                    f"disc={factorial_table[bs][cfg_name]['root_grouped']['discovery_gold_recall']:.4f} "
                    f"tok={factorial_table[bs][cfg_name]['root_grouped']['rendered_prompt_tokens']:.0f}",
                    flush=True,
                )
            print(
                f"  [Fresh16 B={b:4d}] 1_sp_fix={factorial_table[bs]['1_single_pass__fixed_replacement']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"2_mp_fix={factorial_table[bs]['2_multipass_det__fixed_replacement']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"3b_mp_mlp={factorial_table[bs]['3b_multipass_det__mlp_matched_148k']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"4_mp_gru={factorial_table[bs]['4_multipass_det__gru_148k']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"5_st_mlp={factorial_table[bs]['5_learned_stateless__mlp_matched']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"6_rc_mlp={factorial_table[bs]['6_learned_recurrent__mlp_matched']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"7_rc_gru={factorial_table[bs]['7_learned_recurrent__gru_148k']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"8_orD={factorial_table[bs]['8_oracle_discovery__gru_148k']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"9_orS={factorial_table[bs]['9_actual_discovery__oracle_selection']['root_grouped']['claim_level_evidence_support']:.4f}",
                flush=True,
            )

        # GRU ordering / memory controls at 1K & 2K (Section 3: state reset, shuffled candidates, repeated observations!)
        gru_controls: dict[str, Any] = {}
        for ctrl_name, ctrl_kw in (
            ("gru_native", {}),
            ("gru_state_reset", {"reset_gru_state": True}),
            ("gru_shuffled_candidates", {"shuffle_candidates": True}),
            ("gru_repeated_observations", {"duplicate_step_obs": True}),
        ):
            rows_ctrl = []
            for t in fresh_tasks:
                dl = run_dual_loop(
                    str(t["query"]), ret_f16, counter,
                    discovery_mode="multi_pass_deterministic", selection_mode="gru_unit_selector",
                    budget_tokens=1024, max_rounds=4, inner_model=gru_148k,
                    precomputed_outer=outer_pool_cache[(str(t["task_id"]), "multi_pass_deterministic")],
                    **ctrl_kw,
                )
                rows_ctrl.append(_score_dual_loop_result(t, dl, idx_f16))
            gru_controls[ctrl_name] = _aggregate_dl_rows(rows_ctrl)["root_grouped"]
        print(
            "  GRU 1K Controls: "
            + " ".join(f"{k}={v['claim_level_evidence_support']:.4f}" for k, v in gru_controls.items()),
            flush=True,
        )

        # 5. Section 5: Full Working-Context Frontier 512..100K + k=1..32 Artifact Breakdown (on 16 fresh roots!)
        print("[5/7] Mapping 512..100K working-context frontier + k=1,2,4,8,16,32 breakdown + unrestricted vs CC oracle...", flush=True)
        frontier_512_100k: dict[str, Any] = {}
        # Stratified subset for ultra-large 16K..100K budgets (includes ALL k=8,16,32 synthesis + 16 k=1..4!)
        large_budget_subset = [t for t in fresh_tasks if int(t.get("k_artifacts") or 0) >= 4] + [t for t in fresh_tasks if int(t.get("k_artifacts") or 0) in (1, 2)][:16]
        for b in DUAL_LOOP_BUDGETS_FULL:
            bs = str(b)
            if b in (1024, 2048, 4096):
                # Reuse full 176-task evaluations already computed!
                r_fix = factorial_rows[("2_multipass_det__fixed_replacement", b)]
                r_gru = factorial_rows[("4_multipass_det__gru_148k", b)]
                r_rc = factorial_rows[("7_learned_recurrent__gru_148k", b)]
                r_ors = factorial_rows[("9_actual_discovery__oracle_selection", b)]
                eval_set = fresh_tasks
            else:
                eval_set = fresh_tasks if b in (512, 8192) else large_budget_subset
                r_fix, r_gru, r_rc, r_ors = [], [], [], []
                for t in eval_set:
                    tid = str(t["task_id"])
                    r_fix.append(_score_dual_loop_result(t, run_dual_loop(str(t["query"]), ret_f16, counter, discovery_mode="multi_pass_deterministic", selection_mode="fixed_replacement", budget_tokens=b, max_rounds=4), idx_f16))
                    r_gru.append(_score_dual_loop_result(t, run_dual_loop(str(t["query"]), ret_f16, counter, discovery_mode="multi_pass_deterministic", selection_mode="gru_unit_selector", budget_tokens=b, max_rounds=4, inner_model=gru_148k, precomputed_outer=outer_pool_cache[(tid, "multi_pass_deterministic")]), idx_f16))
                    r_rc.append(_score_dual_loop_result(t, run_dual_loop(str(t["query"]), ret_f16, counter, discovery_mode="learned_recurrent_multipass", selection_mode="gru_unit_selector", budget_tokens=b, max_rounds=4, outer_model=outer_gru, inner_model=gru_148k, precomputed_outer=outer_pool_cache[(tid, "learned_recurrent_multipass")]), idx_f16))
                    r_ors.append(_score_dual_loop_result(t, run_dual_loop(str(t["query"]), ret_f16, counter, discovery_mode="multi_pass_deterministic", selection_mode="oracle_selection", budget_tokens=b, max_rounds=4, oracle_task=t, precomputed_outer=outer_pool_cache[(tid, "multi_pass_deterministic")]), idx_f16))

            # Unrestricted oracle on eval_set answerable tasks
            ur_sups = []
            for t in eval_set:
                if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
                    continue
                g_chunks = [c for g in t["gold_evidence_ids"] if (c := idx_f16.get_chunk(str(g))) is not None]
                g_units = expand_candidates_to_units(g_chunks, idx_f16, counter, mode="hybrid_multi_granularity", max_units_per_chunk=4)
                ur_sups.append(float(evaluate_fine_grained_oracle(t, g_units, budget_tokens=b, counter=counter)["claim_support"]))

            frontier_512_100k[bs] = {
                "n_tasks": len(eval_set),
                "fixed_replacement": _aggregate_dl_rows(r_fix)["root_grouped"],
                "multipass_det_gru": _aggregate_dl_rows(r_gru)["root_grouped"],
                "learned_recurrent_gru": _aggregate_dl_rows(r_rc)["root_grouped"],
                "candidate_constrained_oracle": _aggregate_dl_rows(r_ors)["root_grouped"],
                "unrestricted_unit_oracle_support": round(sum(ur_sups) / max(1, len(ur_sups)), 4),
            }
            print(
                f"  [Frontier B={b:6d}] fixed={frontier_512_100k[bs]['fixed_replacement']['claim_level_evidence_support']:.4f} "
                f"mp_gru={frontier_512_100k[bs]['multipass_det_gru']['claim_level_evidence_support']:.4f} "
                f"rc_gru={frontier_512_100k[bs]['learned_recurrent_gru']['claim_level_evidence_support']:.4f} "
                f"CC_or={frontier_512_100k[bs]['candidate_constrained_oracle']['claim_level_evidence_support']:.4f} "
                f"UR_or={frontier_512_100k[bs]['unrestricted_unit_oracle_support']:.4f}",
                flush=True,
            )

        # Breakdown by k_artifacts (1, 2, 4, 8, 16, 32) at 2K, 4K, 32K, 100K!
        by_k_breakdown: dict[str, dict[str, Any]] = {}
        for k_val in (1, 2, 4, 8, 16, 32):
            sub_2k_fix = [r for r in factorial_rows[("2_multipass_det__fixed_replacement", 2048)] if r["k_artifacts"] == k_val]
            sub_2k_gru = [r for r in factorial_rows[("4_multipass_det__gru_148k", 2048)] if r["k_artifacts"] == k_val]
            sub_4k_fix = [r for r in factorial_rows[("2_multipass_det__fixed_replacement", 4096)] if r["k_artifacts"] == k_val]
            sub_4k_gru = [r for r in factorial_rows[("4_multipass_det__gru_148k", 4096)] if r["k_artifacts"] == k_val]
            by_k_breakdown[str(k_val)] = {
                "n_tasks": len(sub_2k_fix),
                "2k_fixed": _aggregate_dl_rows(sub_2k_fix)["per_task"]["claim_level_evidence_support"] if sub_2k_fix else None,
                "2k_mp_gru": _aggregate_dl_rows(sub_2k_gru)["per_task"]["claim_level_evidence_support"] if sub_2k_gru else None,
                "4k_fixed": _aggregate_dl_rows(sub_4k_fix)["per_task"]["claim_level_evidence_support"] if sub_4k_fix else None,
                "4k_mp_gru": _aggregate_dl_rows(sub_4k_gru)["per_task"]["claim_level_evidence_support"] if sub_4k_gru else None,
            }

        # 6. Preregistered Hypotheses H1-H4 (paired root bootstrap B=2,000 across 16 fresh roots!)
        h1_ci = paired_root_bootstrap_ci(
            factorial_rows[("2_multipass_det__fixed_replacement", 2048)],
            factorial_rows[("1_single_pass__fixed_replacement", 2048)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        # Also test H1 on learned unit selection: multipass vs single-pass GRU at 2K!
        sp_gru_2k_rows = [
            _score_dual_loop_result(
                t, run_dual_loop(str(t["query"]), ret_f16, counter, discovery_mode="single_pass", selection_mode="gru_unit_selector", budget_tokens=2048, max_rounds=1, inner_model=gru_148k, precomputed_outer=outer_pool_cache[(str(t["task_id"]), "single_pass")]), idx_f16
            )
            for t in fresh_tasks
        ]
        h1_unit_ci = paired_root_bootstrap_ci(
            factorial_rows[("4_multipass_det__gru_148k", 2048)],
            sp_gru_2k_rows,
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        h2_ci = paired_root_bootstrap_ci(
            factorial_rows[("4_multipass_det__gru_148k", 1024)],
            factorial_rows[("2_multipass_det__fixed_replacement", 1024)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        h2_mlp_ci = paired_root_bootstrap_ci(
            factorial_rows[("3b_multipass_det__mlp_matched_148k", 1024)],
            factorial_rows[("2_multipass_det__fixed_replacement", 1024)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        h3_ci = paired_root_bootstrap_ci(
            factorial_rows[("4_multipass_det__gru_148k", 2048)],
            factorial_rows[("2_multipass_det__fixed_replacement", 4096)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        # H4: multi-artifact (k>=2) recurrent discovery vs compute-matched stateless discovery at 2K!
        rc_multi = [r for r in factorial_rows[("6_learned_recurrent__mlp_matched", 2048)] if r["k_artifacts"] >= 2]
        st_multi = [r for r in factorial_rows[("5_learned_stateless__mlp_matched", 2048)] if r["k_artifacts"] >= 2]
        h4_ci = paired_root_bootstrap_ci(rc_multi, st_multi, "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed)

        gru_vs_mlp_1k = paired_root_bootstrap_ci(
            factorial_rows[("4_multipass_det__gru_148k", 1024)],
            factorial_rows[("3b_multipass_det__mlp_matched_148k", 1024)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        gru_vs_mlp_2k = paired_root_bootstrap_ci(
            factorial_rows[("4_multipass_det__gru_148k", 2048)],
            factorial_rows[("3b_multipass_det__mlp_matched_148k", 2048)],
            "claim_level_evidence_support", n_boot=args.n_boot, seed=args.seed,
        )
        oracle_disc_gap_2k = round(
            float(factorial_table["2048"]["8_oracle_discovery__gru_148k"]["root_grouped"]["claim_level_evidence_support"] or 0.0)
            - float(factorial_table["2048"]["4_multipass_det__gru_148k"]["root_grouped"]["claim_level_evidence_support"] or 0.0),
            4,
        )
        synergy_delta = round(
            (float(factorial_table["2048"]["4_multipass_det__gru_148k"]["root_grouped"]["claim_level_evidence_support"] or 0.0)
             - float(factorial_table["2048"]["1_single_pass__fixed_replacement"]["root_grouped"]["claim_level_evidence_support"] or 0.0))
            - ((float(factorial_table["2048"]["2_multipass_det__fixed_replacement"]["root_grouped"]["claim_level_evidence_support"] or 0.0)
                - float(factorial_table["2048"]["1_single_pass__fixed_replacement"]["root_grouped"]["claim_level_evidence_support"] or 0.0))
               + (float(_aggregate_dl_rows(sp_gru_2k_rows)["root_grouped"]["claim_level_evidence_support"] or 0.0)
                  - float(factorial_table["2048"]["1_single_pass__fixed_replacement"]["root_grouped"]["claim_level_evidence_support"] or 0.0))),
            4,
        )
        # Use whichever H1 comparison (chunk or unit) is registered: report BOTH; H1 primary uses unit-level active discovery gain
        verdicts = compute_dual_loop_verdicts(
            n_fresh_roots=int(fresh_gym["n_fresh_roots"]),
            h1_ci=h1_unit_ci,
            h2_ci=h2_ci,
            h3_ci=h3_ci,
            h4_ci=h4_ci,
            gru_vs_matched_mlp_1k_ci=gru_vs_mlp_1k,
            gru_vs_matched_mlp_2k_ci=gru_vs_mlp_2k,
            oracle_disc_gap_2k=oracle_disc_gap_2k,
            dual_loop_synergy_delta=synergy_delta,
        )
        verdicts["h1_chunk_fixed_multi_vs_single"] = h1_ci
        verdicts["h2_matched_mlp_1k_vs_fixed_1k"] = h2_mlp_ci
        verdicts["gru_vs_matched_mlp_1k"] = gru_vs_mlp_1k
        verdicts["gru_vs_matched_mlp_2k"] = gru_vs_mlp_2k
        verdicts["oracle_discovery_gap_2k"] = oracle_disc_gap_2k
        verdicts["dual_loop_synergy_interaction_delta"] = synergy_delta

        # 7. Section 7: BPD Dual-Loop Mechanistic Interpretation!
        print("[6/7] Running Section-7 BPD dual-loop causal interventions, exact Jacobians & probe audit...", flush=True)
        mech_res = run_bpd_dual_loop_mechinterp(
            outer_gru, gru_148k, ret_f16, counter,
            dev_tasks=dev_tasks, eval_tasks=fresh_tasks, dev_retriever=ret_10m,
            budget_tokens=1024, seed=args.seed, max_pairs=32,
        )
        _write_json_lf(out_dir / "bpd_dual_loop_mechinterp.json", mech_res)

        # 8. Section 8: Persistent Research Sessions Benchmark!
        sess_res = run_persistent_session_benchmark(
            idx_f16, ret_f16, counter, fresh_tasks, priv / "ptl05_sessions_bench.db", budget_tokens=2048
        )
        _write_json_lf(out_dir / "persistent_sessions_eval.json", sess_res)

        # 9. Section 9: Export Sanitized Dev-Only Discovery Trajectories & DataGoblin Dual-Loop Handoff v1!
        disc_jsonl_path = out_dir / "datagoblin_discovery_dev_trajectories.jsonl"
        disc_lines = [json.dumps(tr, sort_keys=True) for tr in disc_dev_trajs]
        disc_jsonl_path.write_text("\n".join(disc_lines) + "\n", encoding="utf-8", newline="\n")
        disc_sha = hashlib.sha256(disc_jsonl_path.read_bytes()).hexdigest()

        dg_handoff = {
            "schema_version": "1.0",
            "handoff_id": f"ptl05_dual_loop_{idx_f16.snapshot[:12]}",
            "policy_version": "ptl-05-dual-loop-v1",
            "policy_hash": hashlib.sha256(json.dumps(verdicts, sort_keys=True).encode("utf-8")).hexdigest(),
            "source_dataset_manifest_sha256": disc_sha,
            "sorter_evaluation_hash": fresh_gym["commitment_hash"],
            "sorter_output_is_authority": False,
            "released_lanes": {
                "dual_loop_active_discovery_and_selection": {
                    "discovery_verdict": verdicts["discovery_verdict"],
                    "selection_verdict": verdicts["selection_verdict"],
                    "dual_loop_synergy": verdicts["dual_loop_synergy_flag"],
                    "default_policy_preserved": "fixed_budget_replacement",
                    "outer_actions": ["exact_id_lookup", "reformulate_missing_symbol", "traverse_dependency", "retrieve_revision_or_counter", "broaden_gated_search", "stop"],
                    "inner_granularities": ["chunk", "paragraph_section", "verified_claim", "lean_theorem", "receipt_field", "code_symbol"],
                    "dev_discovery_trajectories": len(disc_dev_trajs),
                    "fresh16_unseen_roots": fresh_gym["fresh_roots"],
                    "zero_shot_transfer_10m_dev_to_fresh16_1k_gru_support": factorial_table["1024"]["4_multipass_det__gru_148k"]["root_grouped"]["claim_level_evidence_support"],
                    "zero_shot_transfer_10m_dev_to_fresh16_2k_gru_support": factorial_table["2048"]["4_multipass_det__gru_148k"]["root_grouped"]["claim_level_evidence_support"],
                }
            },
            "evaluation_item_count": fresh_gym["total_tasks"],
            "evaluation_commitment_hash": fresh_gym["commitment_hash"],
            "evaluation_items_exported_to_training": False,
            "raw_content_in_manifest": False,
            "dedup_audit": "exact_content_sha256_zero_overlap_16_fresh_roots",
            "deletion_audit": "content_policy_secret_and_pii_exclusion_applied",
            "larger_model_training_permitted": False,
            "next_gate": "bounded_bonsai_gpu_pilot_when_uncontended" if verdicts["bounded_gpu_pilot_justified"] else "cpu_iteration",
            "checkpoints_external_registry": {"weights_committed_to_git": False, "hf_repo_uri": None},
            "trajectories_file": disc_jsonl_path.name,
            "trajectories_sha256": disc_sha,
        }
        dg_sha = _write_json_lf(out_dir / "datagoblin_dual_loop_handoff_v1.json", dg_handoff)

        # 10. Section 10: Check Live RTX 5080 Uncontended Lease (read-only!)
        smi = query_nvidia_smi()
        used_mib = int(smi.get("vram_used_mib") or 0) if isinstance(smi, dict) else 0
        total_mib = int(smi.get("vram_total_mib") or 0) if isinstance(smi, dict) else 0
        # Also query compute-apps explicitly!
        import subprocess
        r_apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True)
        ext_procs = len([ln for ln in r_apps.stdout.splitlines() if ln.strip()])
        lease = verify_uncontended_gpu_lease(
            {"vram_used_mib": used_mib, "external_vram_mib": used_mib, "external_compute_processes": ext_procs},
            GpuLeaseSpec(),
        )

        # Write full factorial & summary JSONs
        _write_json_lf(out_dir / "factorial_comparison_fresh16.json", {
            "schema": "pockettl0n.ptl05_factorial_fresh16.v1",
            "gym_commitment_hash": fresh_gym["commitment_hash"],
            "n_fresh_roots": fresh_gym["n_fresh_roots"],
            "factorial_by_budget": factorial_table,
            "gru_memory_and_order_controls_1k": gru_controls,
            "frontier_512_to_100k": frontier_512_100k,
            "by_k_artifacts": by_k_breakdown,
            "dev_round_screen_1_to_16": dev_round_screen,
        })

        summary = {
            "schema": "pockettl0n.ptl05_dual_loop_summary.v1",
            "metric_scope_warning": "CPU visible-span evidence support ONLY — NOT generated-answer accuracy.",
            "pinned_starting_commit": "2a36a6876d93f68c5858257f9fc761caaa221f51",
            "fresh16_corpus_snapshot": str(idx_f16.snapshot),
            "fresh16_gym_commitment_hash": fresh_gym["commitment_hash"],
            "n_fresh_roots": fresh_gym["n_fresh_roots"],
            "fresh_roots": fresh_gym["fresh_roots"],
            "fresh_total_tasks": fresh_gym["total_tasks"],
            "exact_dedup_authorized_unique_bonsai_tokens": corpus_audit["corpus_reconciliation"]["exact_dedup_total_authorized_unique_bonsai_tokens"],
            "models_trained": ckpt_records,
            "verdicts": verdicts,
            "bpd_mechinterp_summary": {
                "n_eval_pairs": mech_res.get("n_eval_pairs"),
                "causal_interventions": mech_res.get("causal_interventions"),
                "finite_time_jacobians": mech_res.get("finite_time_jacobians"),
                "probe_leakage_and_shortcut_audit": mech_res.get("probe_leakage_and_shortcut_audit"),
            },
            "persistent_sessions_eval": sess_res,
            "datagoblin_handoff_sha256": dg_sha,
            "gpu_lease_status": {
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "external_compute_processes": ext_procs,
                "uncontended": bool(lease["uncontended"]),
                "violations": lease["violations"],
            },
            "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        }
        _write_json_lf(out_dir / "ptl05_dual_loop_summary.json", summary)
        print(
            f"\n[7/7] === PTL-05 DUAL-LOOP VERDICTS: disc={verdicts['discovery_verdict']} | sel={verdicts['selection_verdict']} | "
            f"synergy={verdicts['dual_loop_synergy_flag']} | gpu_justified={verdicts['bounded_gpu_pilot_justified']} | "
            f"gpu_uncontended={lease['uncontended']} (ext_procs={ext_procs}) | elapsed={summary['elapsed_seconds']}s ===",
            flush=True,
        )
        for hk, hv in verdicts["hypotheses"].items():
            ci = hv["ci"]
            print(f"  {hk:50s}: PASS={str(hv['passed']):5s} delta={ci['point_delta']:+.4f} CI95=[{ci['ci95_low']:+.4f}, {ci['ci95_high']:+.4f}] W/L/T={ci['roots_win_a']}/{ci['roots_win_b']}/{ci['roots_tie']}", flush=True)
        return summary
    finally:
        ex_10m.close()
        idx_10m.close()
        ex_f16.close()
        idx_f16.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run PTL-05 Dual-Loop Research Memory Campaign")
    ap.add_argument("--worktree", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--reuse-checkpoints", action="store_true")
    run_ptl05_campaign(ap.parse_args())


if __name__ == "__main__":
    main()
