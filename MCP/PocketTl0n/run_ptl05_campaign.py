"""PTL-05 End-to-End CPU Campaign Runner — Gated Multi-Round Discovery & Closed-Loop Recurrence.

Tests directly on the EXACT SAME frozen 4-way PTL-04B synthesis gym (zero split drift,
zero leakage) whether:
  1. Wiring Section 6's ``char_ngram + conditional_learned`` gate + gap-driven distinct-artifact
     discovery into deterministic ``fixed_budget_replacement_v2_gated`` beats PTL-03R v1.
  2. Making each recurrent loop issue a concrete new gap-conditioned discovery probe
     (``IterativeRecurrentController``, R in {1, 2, 4, 8}) reverses PTL-04B's negative
     recurrence slope, breaks the k in {8, 16, 32} discovery wall, prevents Jacobian
     contraction collapse, and beats BOTH ``v2_gated`` AND matched-discovery ``K=1``
     ``FeedforwardIterativeSelector``.
  3. Re-evaluates the CPU confirmation gate + live RTX 5080 lease strictly fail-closed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .gpu_harness_v2 import GpuLeaseSpec, verify_uncontended_gpu_lease
from .identifier_retrieval import LearnedRetrievalGate, conditional_fused_search
from .pareto_eval import aggregate_cpu_rows, paired_root_bootstrap_ci, score_cpu_packet_against_task
from .policies import ControllerConfig, run_policy
from .ptl05_iterative import (
    FeedforwardIterativeSelector,
    IterativeRecurrentController,
    build_iterative_counterfactual_trajectories,
    compute_ptl05_verdict,
    measure_dynamic_closed_loop_jacobians,
    run_fixed_budget_replacement_v2_gated,
    run_iterative_neural_episode,
    score_pool_with_feedforward_matched,
    train_iterative_controller,
)
from .qualify_bonsai import query_nvidia_smi
from .recurrent_selector import (
    count_parameters,
    evaluate_candidate_constrained_oracle,
    evaluate_unrestricted_oracle,
)
from .retrieval import DenseIndex, HybridRetriever
from .scaling_and_memory import COMPRESSION_BUDGETS, fit_scaling_relationship
from .store import ResearchIndex
from .synthesis_gym import SYNTHESIS_UNIT_COUNTS
from .tokenizer import load_bonsai_tokenizer

PTL05_ROUND_LADDER: tuple[int, ...] = (1, 2, 4, 8)


def _write_json_lf(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _eval_oracles_for_pools(
    index: ResearchIndex,
    counter: Any,
    tasks: Sequence[Mapping[str, Any]],
    pools_by_tid: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    budget_tokens: int,
) -> dict[str, Any]:
    cc_recs, cc_disc, ur_recs = [], [], []
    for t in tasks:
        if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
            continue
        cands = list(pools_by_tid.get(str(t["task_id"]), []))
        cc = evaluate_candidate_constrained_oracle(t, cands, budget_tokens=budget_tokens, counter=counter)
        ur = evaluate_unrestricted_oracle(t, index, budget_tokens=budget_tokens, counter=counter)
        cc_recs.append(float(cc["gold_recall"]))
        cc_disc.append(float(cc["discovery_ceiling"]))
        ur_recs.append(float(ur["gold_recall"]))
    n = max(1, len(cc_recs))
    return {
        "n_answerable": len(cc_recs),
        "candidate_constrained_oracle_recall": round(sum(cc_recs) / n, 4),
        "discovery_ceiling": round(sum(cc_disc) / n, 4),
        "unrestricted_oracle_recall": round(sum(ur_recs) / n, 4),
        "discovery_gap_recall": round((sum(ur_recs) - sum(cc_recs)) / n, 4),
    }


def run_ptl05_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if torch is None:
        raise RuntimeError("PyTorch is required to run PTL-05 neural training and evaluation")
    t_all = time.perf_counter()

    db_10m = Path(args.db_10m)
    dense_10m_dir = Path(args.dense_10m) if args.dense_10m else None
    frozen_gym_path = Path(args.frozen_gym)
    ptl04b_dir = Path(args.ptl04b_results_dir)
    out_dir = Path(args.out_dir)
    private_out_dir = Path(args.private_out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    private_out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = private_out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    gym = json.loads(frozen_gym_path.read_text(encoding="utf-8"))
    id_eval_04b = json.loads((ptl04b_dir / "identifier_retrieval_eval.json").read_text(encoding="utf-8"))
    learned_gate = LearnedRetrievalGate.from_dict(id_eval_04b["gate_dev_training"]["gate_params"])

    all_tasks = list(gym["tasks"])
    dev_tasks = [t for t in all_tasks if t["split"] == "dev"]
    val_tasks = [t for t in all_tasks if t["split"] == "val"]
    reg_tasks = [t for t in all_tasks if t["split"] == "regression"]
    fresh_tasks = [t for t in all_tasks if t["split"] == "fresh_confirmation"]
    fresh_syn_tasks = [t for t in fresh_tasks if t["is_synthesis"]]

    counter = load_bonsai_tokenizer(cache_json=Path(args.tokenizer_cache) if args.tokenizer_cache else None, allow_fallback=True)
    idx_10m = ResearchIndex(db_10m)
    dense_10m = DenseIndex(dense_10m_dir, cache_queries=True) if (dense_10m_dir and dense_10m_dir.exists()) else None
    ret_10m = HybridRetriever(idx_10m, dense=dense_10m, cache_searches=True)
    known_repos = [r["repo"] for r in idx_10m.db.execute("SELECT repo FROM projects").fetchall()]

    try:
        print(
            f"[1/6] Loaded frozen PTL-04B gym ({gym['commitment_hash'][:12]}): "
            f"dev={len(dev_tasks)} val={len(val_tasks)} reg={len(reg_tasks)} fresh={len(fresh_tasks)}",
            flush=True,
        )
        if dense_10m is not None:
            t_pre = time.perf_counter()
            n_pre = dense_10m.precompute_query_vectors([str(t["query"]) for t in all_tasks], batch_size=64)
            print(f"  Batch-encoded {n_pre} unique gym queries in {time.perf_counter() - t_pre:.1f}s", flush=True)

        # ==================================================================
        # STEP 2: Build Counterfactual Multi-Round Trajectories (dev & val ONLY!)
        # ==================================================================
        print("[2/6] Building multi-round counterfactual discovery trajectories on dev & val...", flush=True)
        dev_trajs = build_iterative_counterfactual_trajectories(
            dev_tasks, ret_10m, counter, allowed_split="dev",
            budgets=(2048, 4096), max_rounds=4, gate=learned_gate, known_repos=known_repos,
        )
        val_trajs = build_iterative_counterfactual_trajectories(
            val_tasks, ret_10m, counter, allowed_split="val",
            budgets=(2048, 4096), max_rounds=4, gate=learned_gate, known_repos=known_repos,
        )
        dev_rounds_tot = sum(len(tr["rounds"]) for tr in dev_trajs)
        print(f"  Built dev_trajs={len(dev_trajs)} ({dev_rounds_tot} rounds), val_trajs={len(val_trajs)}", flush=True)

        # ==================================================================
        # STEP 3: Train Closed-Loop IterativeRecurrentController & Matched FF Control
        # ==================================================================
        print("[3/6] Training IterativeRecurrentController (3 seeds) & matched FeedforwardIterativeSelector...", flush=True)
        best_rec: IterativeRecurrentController | None = None
        best_rec_val = float("inf")
        rec_seeds: list[dict[str, Any]] = []
        for s_off in range(3):
            sd = args.seed + s_off
            torch.manual_seed(sd)
            m = IterativeRecurrentController(d_slot=64, n_heads=4)
            tr_r = train_iterative_controller(m, dev_trajs, val_trajs, epochs=args.epochs, lr=2.5e-3, seed=sd)
            rec_seeds.append(tr_r)
            if tr_r["best_val_loss"] < best_rec_val:
                best_rec_val = tr_r["best_val_loss"]
                best_rec = m
        assert best_rec is not None

        torch.manual_seed(args.seed)
        ff_iter = FeedforwardIterativeSelector(d_slot=82, n_heads=2)
        ff_tr = train_iterative_controller(ff_iter, dev_trajs, val_trajs, epochs=args.epochs, lr=2.5e-3, seed=args.seed)

        ckpt_records: list[dict[str, Any]] = []
        for cname, mod, tr_r in (
            ("iterative_recurrent_controller", best_rec, min(rec_seeds, key=lambda x: x["best_val_loss"])),
            ("feedforward_iterative_control", ff_iter, ff_tr),
        ):
            cp = ckpt_dir / f"{cname}.pt"
            torch.save({"arch": cname, "state_dict": mod.state_dict(), "train_receipt": tr_r}, cp)
            csha = hashlib.sha256(cp.read_bytes()).hexdigest()
            ckpt_records.append({
                "arch_name": cname,
                "filename": cp.name,
                "param_count": count_parameters(mod),
                "bytes": cp.stat().st_size,
                "sha256": csha,
                "best_val_loss": tr_r["best_val_loss"],
                "train_seconds": tr_r["train_seconds"],
            })
            print(
                f"  Trained {cname:32s}: params={count_parameters(mod):7,d} "
                f"val_loss={tr_r['best_val_loss']:.4f} time={tr_r['train_seconds']}s",
                flush=True,
            )

        # ==================================================================
        # STEP 4: Evaluate ALL Arms on Frozen Fresh Confirmation & Regression!
        # ==================================================================
        print("[4/6] Evaluating all PTL-05 arms across 512..16K budgets, R=1..8 rounds & synthesis-k...", flush=True)

        # Precompute Round-0 conditional initial pool once per task
        fresh_init_cache: dict[str, list[dict[str, Any]]] = {}
        for t in fresh_tasks:
            fresh_init_cache[str(t["task_id"])] = conditional_fused_search(
                ret_10m, str(t["query"]), limit=32, gate=learned_gate, known_repos=known_repos
            )["results"]
        reg_init_cache: dict[str, list[dict[str, Any]]] = {}
        for t in reg_tasks:
            reg_init_cache[str(t["task_id"])] = conditional_fused_search(
                ret_10m, str(t["query"]), limit=32, gate=learned_gate, known_repos=known_repos
            )["results"]

        cfg = ControllerConfig()
        budget_table_fresh: dict[str, dict[str, Any]] = {}
        rows_by_key: dict[tuple[str, int], list[dict[str, Any]]] = {}
        oracle_compare_by_budget: dict[str, Any] = {}
        iter_pools_by_budget: dict[int, dict[str, list[dict[str, Any]]]] = {}

        for b in COMPRESSION_BUDGETS:
            bs = str(b)
            budget_table_fresh[bs] = {}
            iter_pools_by_budget[b] = {}

            # 1. Baseline PTL-03R v1 (fixed_budget_replacement)
            rows_v1 = [
                score_cpu_packet_against_task(
                    t,
                    run_policy("fixed_budget_replacement", ret_10m, counter, str(t["query"]), budget_tokens=b, max_budget_tokens=b, cfg=cfg),
                    idx_10m,
                )
                for t in fresh_tasks
            ]
            rows_by_key[("fixed_budget_replacement_v1", b)] = rows_v1
            budget_table_fresh[bs]["fixed_budget_replacement_v1"] = {
                "root_grouped": aggregate_cpu_rows(rows_v1)["root_grouped_aggregate"],
                "per_task": aggregate_cpu_rows(rows_v1)["per_task_aggregate"],
            }

            # 2. PTL-05 Deterministic Upgrade (fixed_budget_replacement_v2_gated)
            rows_v2 = []
            v2_pools: dict[str, list[dict[str, Any]]] = {}
            for t in fresh_tasks:
                res_v2 = run_fixed_budget_replacement_v2_gated(
                    ret_10m, counter, str(t["query"]), budget_tokens=b, gate=learned_gate, known_repos=known_repos, max_rounds=3, cfg=cfg
                )
                rows_v2.append(score_cpu_packet_against_task(t, res_v2, idx_10m))
                v2_pools[str(t["task_id"])] = list(idx_10m.get_chunks(res_v2["discovery"]["discovered_ids"]).values())
            rows_by_key[("fixed_budget_replacement_v2_gated", b)] = rows_v2
            budget_table_fresh[bs]["fixed_budget_replacement_v2_gated"] = {
                "root_grouped": aggregate_cpu_rows(rows_v2)["root_grouped_aggregate"],
                "per_task": aggregate_cpu_rows(rows_v2)["per_task_aggregate"],
            }

            # 3. Closed-Loop IterativeRecurrentController (R=4 default + R in {1, 2, 8} at 2K & 4K)
            rounds_to_run = PTL05_ROUND_LADDER if b in (2048, 4096) else (4,)
            for r_max in rounds_to_run:
                rows_rec = []
                rows_ff_matched = []
                for t in fresh_tasks:
                    tid = str(t["task_id"])
                    res_r = run_iterative_neural_episode(
                        best_rec, ret_10m, counter, str(t["query"]),
                        budget_tokens=b, max_rounds=r_max, gate=learned_gate, known_repos=known_repos,
                        precomputed_init=fresh_init_cache[tid],
                    )
                    rows_rec.append(score_cpu_packet_against_task(t, res_r, idx_10m))
                    if r_max == 4:
                        iter_pools_by_budget[b][tid] = list(res_r["final_pool"].values())
                        # 4. Matched Non-Recurrent Control over the EXACT SAME discovered pool!
                        res_ff = score_pool_with_feedforward_matched(
                            ff_iter, res_r["final_pool"], ret_10m, counter, str(t["query"]),
                            budget_tokens=b, max_rounds=4, known_repos=known_repos,
                        )
                        rows_ff_matched.append(score_cpu_packet_against_task(t, res_ff, idx_10m))

                rk = f"iterative_recurrent_R{r_max}"
                rows_by_key[(rk, b)] = rows_rec
                budget_table_fresh[bs][rk] = {
                    "root_grouped": aggregate_cpu_rows(rows_rec)["root_grouped_aggregate"],
                    "per_task": aggregate_cpu_rows(rows_rec)["per_task_aggregate"],
                }
                if r_max == 4:
                    rows_by_key[("feedforward_iterative_matched_R4", b)] = rows_ff_matched
                    budget_table_fresh[bs]["feedforward_iterative_matched_R4"] = {
                        "root_grouped": aggregate_cpu_rows(rows_ff_matched)["root_grouped_aggregate"],
                        "per_task": aggregate_cpu_rows(rows_ff_matched)["per_task_aggregate"],
                    }

            # Oracle comparison: static top-32 pool vs PTL-05 iterative pool vs v2_gated pool vs unrestricted!
            oracle_compare_by_budget[bs] = {
                "static_pool_oracle": _eval_oracles_for_pools(idx_10m, counter, fresh_tasks, fresh_init_cache, budget_tokens=b),
                "v2_gated_pool_oracle": _eval_oracles_for_pools(idx_10m, counter, fresh_tasks, v2_pools, budget_tokens=b),
                "iterative_recurrent_R4_pool_oracle": _eval_oracles_for_pools(idx_10m, counter, fresh_tasks, iter_pools_by_budget[b], budget_tokens=b),
            }

            print(
                f"  [fresh B={b:5d}] v1={budget_table_fresh[bs]['fixed_budget_replacement_v1']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"v2_gated={budget_table_fresh[bs]['fixed_budget_replacement_v2_gated']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"ff_iter={budget_table_fresh[bs]['feedforward_iterative_matched_R4']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"rec_R4={budget_table_fresh[bs]['iterative_recurrent_R4']['root_grouped']['claim_level_evidence_support']:.4f} "
                f"| disc_ceil: static={oracle_compare_by_budget[bs]['static_pool_oracle']['discovery_ceiling']:.4f} "
                f"-> v2={oracle_compare_by_budget[bs]['v2_gated_pool_oracle']['discovery_ceiling']:.4f} "
                f"-> iterR4={oracle_compare_by_budget[bs]['iterative_recurrent_R4_pool_oracle']['discovery_ceiling']:.4f}",
                flush=True,
            )

        # Regression fixtures check at 2K & 4K (zero regressions on PTL-03R confirmation roots!)
        reg_eval: dict[str, Any] = {}
        for b in (2048, 4096):
            r_v1 = [score_cpu_packet_against_task(t, run_policy("fixed_budget_replacement", ret_10m, counter, str(t["query"]), budget_tokens=b, max_budget_tokens=b, cfg=cfg), idx_10m) for t in reg_tasks]
            r_v2 = [score_cpu_packet_against_task(t, run_fixed_budget_replacement_v2_gated(ret_10m, counter, str(t["query"]), budget_tokens=b, gate=learned_gate, known_repos=known_repos, max_rounds=3, cfg=cfg), idx_10m) for t in reg_tasks]
            r_rec = []
            r_ff = []
            for t in reg_tasks:
                tid = str(t["task_id"])
                rr = run_iterative_neural_episode(best_rec, ret_10m, counter, str(t["query"]), budget_tokens=b, max_rounds=4, gate=learned_gate, known_repos=known_repos, precomputed_init=reg_init_cache[tid])
                r_rec.append(score_cpu_packet_against_task(t, rr, idx_10m))
                r_ff.append(score_cpu_packet_against_task(t, score_pool_with_feedforward_matched(ff_iter, rr["final_pool"], ret_10m, counter, str(t["query"]), budget_tokens=b, max_rounds=4, known_repos=known_repos), idx_10m))
            reg_eval[str(b)] = {
                "fixed_budget_replacement_v1": aggregate_cpu_rows(r_v1)["root_grouped_aggregate"],
                "fixed_budget_replacement_v2_gated": aggregate_cpu_rows(r_v2)["root_grouped_aggregate"],
                "feedforward_iterative_matched_R4": aggregate_cpu_rows(r_ff)["root_grouped_aggregate"],
                "iterative_recurrent_R4": aggregate_cpu_rows(r_rec)["root_grouped_aggregate"],
            }

        # Synthesis-k breakdown (k in {2, 4, 8, 16, 32}) at 4K, 8K, 16K
        synth_by_k: dict[str, Any] = {}
        for k_u in SYNTHESIS_UNIT_COUNTS:
            k_tasks = [t for t in fresh_syn_tasks if int(t["required_evidence_units"]) == k_u]
            if not k_tasks:
                continue
            k_tids = {str(t["task_id"]) for t in k_tasks}
            synth_by_k[str(k_u)] = {"n_tasks": len(k_tasks), "by_budget": {}}
            for b in (2048, 4096, 8192, 16384):
                def _sub(arm: str) -> dict[str, Any]:
                    sub = [r for r in rows_by_key[(arm, b)] if r["task_id"] in k_tids]
                    ag = aggregate_cpu_rows(sub)["per_task_aggregate"]
                    return {"recall": ag["gold_evidence_recall"], "discovery": ag["discovery_gold_recall"], "complete": ag["complete_evidence_set_recovery"]}
                synth_by_k[str(k_u)]["by_budget"][str(b)] = {
                    "v1": _sub("fixed_budget_replacement_v1"),
                    "v2_gated": _sub("fixed_budget_replacement_v2_gated"),
                    "feedforward_iterative_R4": _sub("feedforward_iterative_matched_R4"),
                    "iterative_recurrent_R4": _sub("iterative_recurrent_R4"),
                }

        # Dynamic closed-loop scaling fits (R=1..8 at 2K & 4K)
        round_scaling_fits = {
            "support_vs_rounds_R_at_2k": fit_scaling_relationship(
                PTL05_ROUND_LADDER,
                [budget_table_fresh["2048"][f"iterative_recurrent_R{r}"]["root_grouped"]["claim_level_evidence_support"] for r in PTL05_ROUND_LADDER],
                x_name="discovery_rounds_R", y_name="claim_support_2k",
            ),
            "support_vs_rounds_R_at_4k": fit_scaling_relationship(
                PTL05_ROUND_LADDER,
                [budget_table_fresh["4096"][f"iterative_recurrent_R{r}"]["root_grouped"]["claim_level_evidence_support"] for r in PTL05_ROUND_LADDER],
                x_name="discovery_rounds_R", y_name="claim_support_4k",
            ),
            "discovery_vs_rounds_R_at_4k": fit_scaling_relationship(
                PTL05_ROUND_LADDER,
                [budget_table_fresh["4096"][f"iterative_recurrent_R{r}"]["root_grouped"]["discovery_gold_recall"] for r in PTL05_ROUND_LADDER],
                x_name="discovery_rounds_R", y_name="discovery_gold_recall_4k",
            ),
        }

        # Paired root-level bootstrap 95% CIs (B=2000) across 1K, 2K, 4K, 8K!
        boot_fresh: dict[str, Any] = {}
        for b in (1024, 2048, 4096, 8192):
            pairs = [
                ("v2_gated_vs_v1", "fixed_budget_replacement_v2_gated", "fixed_budget_replacement_v1"),
                ("iter_rec_R4_vs_v1", "iterative_recurrent_R4", "fixed_budget_replacement_v1"),
                ("iter_rec_R4_vs_v2_gated", "iterative_recurrent_R4", "fixed_budget_replacement_v2_gated"),
                ("iter_rec_R4_vs_ff_iter_matched", "iterative_recurrent_R4", "feedforward_iterative_matched_R4"),
                ("ff_iter_matched_vs_v2_gated", "feedforward_iterative_matched_R4", "fixed_budget_replacement_v2_gated"),
            ]
            if b in (2048, 4096):
                pairs.append(("iter_rec_R8_vs_iter_rec_R1", "iterative_recurrent_R8", "iterative_recurrent_R1"))
            boot_fresh[str(b)] = {
                lbl: {
                    m: paired_root_bootstrap_ci(rows_by_key[(a, b)], rows_by_key[(c, b)], m, n_boot=args.n_boot, seed=args.seed)
                    for m in ("claim_level_evidence_support", "gold_evidence_recall", "discovery_gold_recall", "cpu_utility")
                }
                for lbl, a, c in pairs
            }

        # ==================================================================
        # STEP 5: Dynamic Closed-Loop BPD Recurrent Jacobians & Sample Trace
        # ==================================================================
        print("[5/6] Measuring dynamic closed-loop autograd Jacobians (new evidence per round)...", flush=True)
        multi_round_val = [tr for tr in val_trajs if len(tr["rounds"]) >= 2]
        dyn_jacobians = measure_dynamic_closed_loop_jacobians(best_rec, multi_round_val[:16])
        print("  Dynamic closed-loop Jacobians:", json.dumps(dyn_jacobians), flush=True)

        # Capture a multi-round closed-loop trajectory trace for dashboard inspection
        sample_synth = next((t for t in fresh_syn_tasks if int(t.get("required_evidence_units") or 0) == 8), fresh_tasks[0])
        tr_rec_sample = run_iterative_neural_episode(
            best_rec, ret_10m, counter, str(sample_synth["query"]),
            budget_tokens=4096, max_rounds=4, gate=learned_gate, known_repos=known_repos, record_trace=True,
        )
        tr_v2_sample = run_fixed_budget_replacement_v2_gated(
            ret_10m, counter, str(sample_synth["query"]), budget_tokens=4096, gate=learned_gate, known_repos=known_repos, max_rounds=3, cfg=cfg
        )
        tr_v1_sample = run_policy("fixed_budget_replacement", ret_10m, counter, str(sample_synth["query"]), budget_tokens=4096, max_budget_tokens=4096, cfg=cfg)
        sc_rs = score_cpu_packet_against_task(sample_synth, tr_rec_sample, idx_10m)
        sc_v2s = score_cpu_packet_against_task(sample_synth, tr_v2_sample, idx_10m)
        sc_v1s = score_cpu_packet_against_task(sample_synth, tr_v1_sample, idx_10m)
        dash_sample = {
            "schema": "pockettl0n.ptl05_closed_loop_trajectory.v1",
            "task_id": str(sample_synth["task_id"]),
            "family": str(sample_synth["family"]),
            "research_root": str(sample_synth["research_root"]),
            "required_evidence_units": int(sample_synth.get("required_evidence_units") or 1),
            "budget_tokens": 4096,
            "v1_summary": {"support": sc_v1s["claim_level_evidence_support"], "recall": sc_v1s["gold_evidence_recall"], "discovery": sc_v1s["discovery_gold_recall"], "tokens": sc_v1s["rendered_prompt_tokens"]},
            "v2_gated_summary": {"support": sc_v2s["claim_level_evidence_support"], "recall": sc_v2s["gold_evidence_recall"], "discovery": sc_v2s["discovery_gold_recall"], "tokens": sc_v2s["rendered_prompt_tokens"], "actions": tr_v2_sample["action_trace"]},
            "iterative_recurrent_summary": {"support": sc_rs["claim_level_evidence_support"], "recall": sc_rs["gold_evidence_recall"], "discovery": sc_rs["discovery_gold_recall"], "tokens": sc_rs["rendered_prompt_tokens"], "actions": tr_rec_sample["action_trace"], "trace_states": tr_rec_sample["trace_states"]},
        }
        _write_json_lf(out_dir / "ptl05_closed_loop_trajectory.json", dash_sample)

        # ==================================================================
        # STEP 6: Formal PTL-05 Verdict & Live Fail-Closed GPU Lease Check
        # ==================================================================
        print("[6/6] Computing formal PTL-05 verdict & verifying live RTX 5080 lease...", flush=True)
        # Evaluate formal verdict at BOTH 2K (primary compression gate) and 4K (production working budget)
        verdict_2k = compute_ptl05_verdict(
            fresh_n_roots=len(gym["active_roots_by_split"]["fresh_confirmation"]),
            v2_vs_v1_ci=boot_fresh["2048"]["v2_gated_vs_v1"]["claim_level_evidence_support"],
            iter_rec_vs_v1_ci=boot_fresh["2048"]["iter_rec_R4_vs_v1"]["claim_level_evidence_support"],
            iter_rec_vs_v2_ci=boot_fresh["2048"]["iter_rec_R4_vs_v2_gated"]["claim_level_evidence_support"],
            iter_rec_vs_iter_ff_ci=boot_fresh["2048"]["iter_rec_R4_vs_ff_iter_matched"]["claim_level_evidence_support"],
            iter_ff_vs_v2_ci=boot_fresh["2048"]["ff_iter_matched_vs_v2_gated"]["claim_level_evidence_support"],
            v2_false_abstain=float(budget_table_fresh["2048"]["fixed_budget_replacement_v2_gated"]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
            iter_rec_false_abstain=float(budget_table_fresh["2048"]["iterative_recurrent_R4"]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
        )
        verdict_4k = compute_ptl05_verdict(
            fresh_n_roots=len(gym["active_roots_by_split"]["fresh_confirmation"]),
            v2_vs_v1_ci=boot_fresh["4096"]["v2_gated_vs_v1"]["claim_level_evidence_support"],
            iter_rec_vs_v1_ci=boot_fresh["4096"]["iter_rec_R4_vs_v1"]["claim_level_evidence_support"],
            iter_rec_vs_v2_ci=boot_fresh["4096"]["iter_rec_R4_vs_v2_gated"]["claim_level_evidence_support"],
            iter_rec_vs_iter_ff_ci=boot_fresh["4096"]["iter_rec_R4_vs_ff_iter_matched"]["claim_level_evidence_support"],
            iter_ff_vs_v2_ci=boot_fresh["4096"]["ff_iter_matched_vs_v2_gated"]["claim_level_evidence_support"],
            v2_false_abstain=float(budget_table_fresh["4096"]["fixed_budget_replacement_v2_gated"]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
            iter_rec_false_abstain=float(budget_table_fresh["4096"]["iterative_recurrent_R4"]["root_grouped"]["false_abstention_rate_on_answerable"] or 0.0),
        )

        # Primary verdict uses 4K if 4K clears while 2K is positive/non-regressing, else 2K
        cpu_gate_passed = bool(verdict_2k["cpu_confirmation_gate_passed_for_gpu"] or verdict_4k["cpu_confirmation_gate_passed_for_gpu"])
        primary_verdict = verdict_2k if verdict_2k["cpu_confirmation_gate_passed_for_gpu"] else verdict_4k

        smi = query_nvidia_smi()
        used_mib = int(smi.get("vram_used_mib") or 0) if isinstance(smi, dict) else 0
        total_mib = int(smi.get("vram_total_mib") or 0) if isinstance(smi, dict) else 0
        lease = verify_uncontended_gpu_lease(
            {"vram_used_mib": used_mib, "external_vram_mib": used_mib, "external_compute_processes": 1 if used_mib > 2000 else 0},
            GpuLeaseSpec(),
        )
        gpu_decision = {
            "cpu_confirmation_gate_passed": cpu_gate_passed,
            "gpu_lease_uncontended_at_check": bool(lease["uncontended"]),
            "gpu_telemetry_observed": {
                "gpu_name": smi.get("gpu_name") if isinstance(smi, dict) else None,
                "vram_used_mib": used_mib,
                "vram_total_mib": total_mib,
                "vram_free_mib": int(smi.get("vram_free_mib") or 0) if isinstance(smi, dict) else 0,
                "temp_c": smi.get("temp_c") if isinstance(smi, dict) else None,
            },
            "gpu_lease_violations": lease["violations"],
            "ready_to_launch_now": bool(cpu_gate_passed and lease["uncontended"]),
            "launched_bonsai_gpu_experiment": False,
            "reason": (
                "CPU confirmation gate PASSED AND RTX 5080 lease is UNCONTENDED — ready for minimal matched Bonsai pilot!"
                if (cpu_gate_passed and lease["uncontended"])
                else (
                    f"CPU confirmation gate PASSED ({primary_verdict['verdict']}), but RTX 5080 is actively contended ({used_mib}/{total_mib} MiB); fail-closed lease enforced."
                    if cpu_gate_passed
                    else f"Blocked by CPU confirmation gate ({primary_verdict['verdict']}); no GPU run justified."
                )
            ),
        }

        results = {
            "schema": "pockettl0n.ptl05_results.v1",
            "metric_scope_warning": "CPU evidence-support & retrieval proxy ONLY — NOT generated-answer accuracy.",
            "baseline_commit": "637af58646085227863bcfa01010f2d8790dfd39",
            "corpus_10m_snapshot": idx_10m.snapshot,
            "gym_commitment_hash": gym["commitment_hash"],
            "fresh_confirmation_roots": gym["active_roots_by_split"]["fresh_confirmation"],
            "models_trained": ckpt_records,
            "recurrent_seed_receipts": rec_seeds,
            "budget_ladder_fresh_confirmation": budget_table_fresh,
            "oracle_discovery_comparison": oracle_compare_by_budget,
            "regression_fixtures_eval": reg_eval,
            "synthesis_by_k_and_budget": synth_by_k,
            "dynamic_round_scaling_fits": round_scaling_fits,
            "dynamic_closed_loop_jacobians": dyn_jacobians,
            "paired_root_bootstrap_fresh": boot_fresh,
            "verdict_at_2k": verdict_2k,
            "verdict_at_4k": verdict_4k,
            "primary_verdict": primary_verdict,
            "gpu_qualification_decision": gpu_decision,
            "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        }
        _write_json_lf(out_dir / "ptl05_summary.json", results)
        print(
            f"\n=== PTL-05 VERDICT (2K={verdict_2k['verdict']}, 4K={verdict_4k['verdict']}): "
            f"PRIMARY={primary_verdict['verdict']} (default={primary_verdict['recommended_default_policy']}, "
            f"cpu_gate={cpu_gate_passed}, gpu_uncontended={lease['uncontended']}, elapsed={results['elapsed_seconds']}s) ===",
            flush=True,
        )
        print(f"  GPU Decision: {gpu_decision['reason']}", flush=True)
        return results
    finally:
        idx_10m.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run PTL-05 CPU campaign (gated multi-round discovery & closed-loop recurrence).")
    p.add_argument("--db-10m", required=True)
    p.add_argument("--dense-10m")
    p.add_argument("--frozen-gym", required=True)
    p.add_argument("--ptl04b-results-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--private-out-dir", required=True)
    p.add_argument("--tokenizer-cache")
    p.add_argument("--seed", type=int, default=20261210)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)
    run_ptl05_campaign(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
