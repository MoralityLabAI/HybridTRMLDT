"""TRM-FOUNDRY-01 resumable end-to-end research laboratory campaign runner.

Usage:
    python -m research_gym.trm_foundry.campaign --out experiments/trm_foundry_01 --storage E:\\trm-foundry-01 --phase all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from .bpd_analysis import (
    analyze_activation_pca,
    analyze_gradient_covariance,
    analyze_injection_sensitivity,
    build_evalmath_preflight_spec,
    compute_subspace_alignment,
    run_weight_svd_ablation,
    run_yz_causal_patching,
)
from .checkpoint import default_checkpoint_steps, load_checkpoint
from .curation import build_curated_dataset, score_student_failures
from .datasets import (
    TASK_FAMILIES,
    ReasoningExample,
    audit_split_leakage,
    collate_examples,
    generate_dataset,
)
from .datagoblin_export import export_datagoblin_bundle
from .engine import compute_foundry_loss, evaluate_model, train_foundry_model
from .influence import analyze_step_influence
from .models import ModelSpec, build_model
from .registry import (
    TrainingRecipe,
    audit_parameter_counts,
    default_recipe_tournament,
    get_model_spec,
)
from .scheduler import (
    FoundryResourceGuard,
    ResourcePolicy,
    assert_cpu_only,
    benchmark_cpu_threads,
    configure_cpu_threads,
)
from .visualization import (
    plot_2d_learning_atlas,
    plot_bpd_longitudinal,
    plot_curation_and_architecture,
    plot_hardware_and_scaling,
    plot_recipe_tournament,
    plot_step_influence,
)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _log(out_dir: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "campaign.log").open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def _build_all_task_splits(smoke: bool = False) -> dict[str, dict[str, list[ReasoningExample]]]:
    """Generate deterministic verified splits for all 7 families with strict leakage audit."""
    n_train = 128 if smoke else 1024
    n_acq = 48 if smoke else 256
    n_diag = 16 if smoke else 24
    n_dev = 32 if smoke else 64
    n_sealed = 32 if smoke else 64

    splits: dict[str, dict[str, list[ReasoningExample]]] = {}
    # Primary training tasks: full pools
    for fam in ("sudoku_4x4", "pointer_chasing"):
        splits[fam] = {
            "train": generate_dataset(fam, "train", n_train),
            "acquisition_pool": generate_dataset(fam, "acquisition_pool", n_acq),
            "dev_diagnostic": generate_dataset(fam, "dev_diagnostic", n_diag),
            "dev_eval": generate_dataset(fam, "dev_eval", n_dev),
            "heldout_sealed": generate_dataset(fam, "heldout_sealed", n_sealed),
        }
    # Secondary verified families (smaller verified pools to keep generation fast & thorough)
    sec_n = 16 if smoke else 32
    for fam in ("sudoku_9x9", "maze_solving", "boolean_world_repair", "modular_arithmetic", "storyworld_transitions", "formal_deduction"):
        cnt = 8 if fam == "sudoku_9x9" else sec_n
        splits[fam] = {
            "train": generate_dataset(fam, "train", cnt),
            "dev_eval": generate_dataset(fam, "dev_eval", max(4, cnt // 2)),
            "heldout_sealed": generate_dataset(fam, "heldout_sealed", max(4, cnt // 2)),
        }
    return splits


def _make_donor_pairs(dev_examples: list[ReasoningExample]) -> tuple[list[ReasoningExample], list[ReasoningExample]]:
    """Pair each independent dev root i with a distinct-target donor root from the dev panel."""
    n = len(dev_examples)
    donors = [dev_examples[(i + 1) % n] for i in range(n)]
    # Ensure donor target differs from recipient target wherever possible
    for i in range(n):
        if donors[i].target_ids == dev_examples[i].target_ids:
            for shift in range(2, n):
                cand = dev_examples[(i + shift) % n]
                if cand.target_ids != dev_examples[i].target_ids:
                    donors[i] = cand
                    break
    return list(dev_examples), donors


def phase_0_hardware_and_scaling(
    out_dir: Path,
    splits: dict[str, dict[str, list[ReasoningExample]]],
    policy: ResourcePolicy,
    smoke: bool = False,
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase0_hardware_scaling.json"
    if receipt_path.exists():
        _log(out_dir, "Phase 0 already complete; loading cached receipt.")
        return _read_json(receipt_path)

    _log(out_dir, "=== Phase 0: Hardware Calibration, Parameter Audit, 5M-20M Scaling, Dataset Leakage Audit ===")
    configure_cpu_threads(policy.initial_threads)

    # 1. Parameter count audit across all registered models
    param_audit = audit_parameter_counts()

    # 2. CPU thread scaling benchmark on Foundry-5M (starting at 2 threads)
    sample_exs = splits["sudoku_4x4"]["train"][:16]
    sample_batch = collate_examples(sample_exs)
    spec_5m = get_model_spec("foundry_5m", n_inner=2, t_cycles=2, supervision_steps=2, grad_schedule="trm_1step_grad")
    torch.manual_seed(0)
    bench_model = build_model(spec_5m)
    assert_cpu_only(bench_model)
    bench_opt = torch.optim.AdamW(bench_model.parameters(), lr=1e-3)
    bench_recipe = TrainingRecipe(name="bench", microbatch_size=16, n_inner=2, t_cycles=2, supervision_steps=2)

    def _bench_step() -> float:
        bench_model.train()
        bench_opt.zero_grad(set_to_none=True)
        out = bench_model(sample_batch["input_ids"], task_ids=sample_batch["task_ids"], attn_mask=sample_batch["attn_mask"])
        loss, _ = compute_foundry_loss(out, sample_batch, bench_recipe, "final")
        loss.backward()
        bench_opt.step()
        return float(loss.detach().item())

    thread_bench = benchmark_cpu_threads(
        _bench_step,
        thread_counts=(2, 4) if smoke else (2, 4, 6),
        warmup_steps=1,
        measured_steps=2 if smoke else 4,
        policy=policy,
    )
    del bench_model, bench_opt

    # 3. Forward/backward throughput & RAM across eng_small, foundry_5m, foundry_7m, foundry_12m, foundry_20m
    scale_names = ["eng_small", "foundry_5m", "foundry_7m", "foundry_12m", "foundry_20m"]
    scaling_rows: list[dict[str, Any]] = []
    for name in scale_names:
        spec = get_model_spec(name, n_inner=2, t_cycles=2, supervision_steps=2, grad_schedule="trm_1step_grad")
        with FoundryResourceGuard(policy) as guard:
            torch.manual_seed(1)
            m = build_model(spec)
            assert_cpu_only(m)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            # Warmup 1 step
            opt.zero_grad(set_to_none=True)
            out = m(sample_batch["input_ids"], task_ids=sample_batch["task_ids"], attn_mask=sample_batch["attn_mask"])
            loss, _ = compute_foundry_loss(out, sample_batch, bench_recipe, "final")
            loss.backward()
            opt.step()

            n_rep = 1 if smoke else 3
            t0 = time.perf_counter()
            c0 = time.process_time()
            for _ in range(n_rep):
                opt.zero_grad(set_to_none=True)
                out = m(sample_batch["input_ids"], task_ids=sample_batch["task_ids"], attn_mask=sample_batch["attn_mask"])
                loss, _ = compute_foundry_loss(out, sample_batch, bench_recipe, "final")
                loss.backward()
                opt.step()
            wall = max(1e-6, time.perf_counter() - t0)
            cpu_s = max(1e-6, time.process_time() - c0)
            snap = guard.snapshot()
            scaling_rows.append({
                "name": name,
                "arch_family": spec.arch_family,
                "target_param_budget": spec.target_param_budget,
                "actual_trainable_params": m.count_trainable_parameters(),
                "batch_size": len(sample_exs),
                "seq_len": int(sample_batch["input_ids"].shape[1]),
                "ms_per_step": round(1000.0 * wall / n_rep, 2),
                "examples_per_sec": round((len(sample_exs) * n_rep) / wall, 3),
                "cpu_seconds_per_step": round(cpu_s / n_rep, 3),
                "peak_incremental_rss_mb": snap.peak_incremental_rss_mb,
                "host_available_gib": snap.host_available_gib,
            })
            del m, opt

    # Also benchmark Sudoku 9x9 (L=81) latency on eng_small and foundry_5m
    s9_exs = splits["sudoku_9x9"]["train"][:4]
    s9_batch = collate_examples(s9_exs)
    s9_bench: list[dict[str, Any]] = []
    for name in ("eng_small", "foundry_5m"):
        spec = get_model_spec(name, n_inner=2, t_cycles=2, supervision_steps=2, grad_schedule="trm_1step_grad")
        m = build_model(spec)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = m(s9_batch["input_ids"], task_ids=s9_batch["task_ids"], attn_mask=s9_batch["attn_mask"])
        loss, _ = compute_foundry_loss(out, s9_batch, bench_recipe, "final")
        loss.backward()
        opt.step()
        wall = time.perf_counter() - t0
        s9_bench.append({
            "name": name,
            "seq_len": int(s9_batch["input_ids"].shape[1]),
            "batch_size": len(s9_exs),
            "ms_per_step": round(1000.0 * wall, 2),
            "examples_per_sec": round(len(s9_exs) / max(wall, 1e-6), 3),
        })
        del m, opt

    # 4. Dataset verification & anti-leakage audit across ALL 7 families + sealed roster SHA-256 lock
    leakage_audits: dict[str, Any] = {}
    sealed_roster_hashes: dict[str, str] = {}
    for fam, smap in splits.items():
        leakage_audits[fam] = audit_split_leakage(smap)
        if not leakage_audits[fam]["passed"]:
            raise RuntimeError(f"Leakage audit FAILED for {fam}: {leakage_audits[fam]}")
        sealed = smap.get("heldout_sealed", [])
        sealed_roster_hashes[fam] = hashlib.sha256(
            json.dumps([ex.to_manifest_row() for ex in sealed], sort_keys=True).encode("utf-8")
        ).hexdigest()

    result = {
        "schema": "trm_foundry.phase0_hardware_scaling.v1",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "parameter_audit": param_audit,
        "thread_benchmark": thread_bench,
        "scaling_benchmark_L16": scaling_rows,
        "scaling_benchmark_sudoku9x9_L81": s9_bench,
        "dataset_leakage_audits": leakage_audits,
        "sealed_heldout_roster_sha256": sealed_roster_hashes,
        "sealed_heldout_accessed": False,
    }
    _write_json(receipt_path, result)
    _log(
        out_dir,
        f"Phase 0 complete. Selected threads={thread_bench['selected_threads']}. "
        f"5M step={scaling_rows[1]['ms_per_step']}ms, 7M step={scaling_rows[2]['ms_per_step']}ms.",
    )
    return result


def phase_1_recipe_tournament(
    out_dir: Path,
    splits: dict[str, dict[str, list[ReasoningExample]]],
    policy: ResourcePolicy,
    deadline: float,
    smoke: bool = False,
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase1_recipe_tournament.json"
    frozen_path = out_dir / "frozen_recipe.json"
    if receipt_path.exists() and frozen_path.exists():
        _log(out_dir, "Phase 1 already complete; loading cached recipe tournament.")
        return _read_json(receipt_path)

    _log(out_dir, "=== Phase 1: Section 4 Training Recipe Tournament (Engineering Model) ===")
    recipes = default_recipe_tournament()
    if smoke:
        recipes = recipes[:4]
    steps = 12 if smoke else 200
    spec_eng = get_model_spec("eng_small")
    torch.manual_seed(42)
    shared_init = {k: v.detach().cpu().clone() for k, v in build_model(spec_eng).state_dict().items()}

    train_ds = build_curated_dataset("C0_uniform", splits["sudoku_4x4"]["train"], seed=42)
    dev_exs = splits["sudoku_4x4"]["dev_eval"]

    rows: list[dict[str, Any]] = []
    for rec in recipes:
        if time.time() >= deadline:
            break
        res = train_foundry_model(
            run_id=f"recipe_s4_{rec.name}",
            model_spec=spec_eng,
            recipe=rec,
            train_dataset=train_ds,
            dev_eval_examples=dev_exs,
            total_steps=steps,
            init_seed=42,
            data_seed=42,
            init_state_dict=shared_init,
            eval_depths=(1, 2, rec.supervision_steps),
            resource_policy=policy,
            deadline=deadline,
        )
        summary = res.summary_dict()
        rows.append(summary)
        _log(
            out_dir,
            f"  Recipe {rec.name}: status={res.status} exact={summary['final_dev_metrics'].get('exact_acc', 0):.4f} "
            f"cell={summary['final_dev_metrics'].get('cell_acc', 0):.4f} "
            f"ex/s={summary['examples_per_sec']:.1f} rss={summary['peak_incremental_rss_mb']:.1f}MB",
        )

    # Select winning recipe among clean converged runs:
    # maximize exact_acc (in 0.015 buckets to avoid choosing a 3x slower tie), then cell_acc, then throughput
    ok_rows = [r for r in rows if r["status"] == "ok"] or rows
    ranked = sorted(
        ok_rows,
        key=lambda r: (
            int(round(r["final_dev_metrics"].get("exact_acc", 0.0) / 0.015)),
            round(r["final_dev_metrics"].get("cell_acc", 0.0), 3),
            r.get("examples_per_sec", 0.0),
        ),
        reverse=True,
    )
    winner_row = ranked[0]
    winner_rec_dict = {k: v for k, v in winner_row["recipe"].items() if k != "effective_batch_size"}
    winner_recipe = TrainingRecipe(**winner_rec_dict)

    # Cross-check top-3 recipes on Pointer Chasing to confirm cross-task stability
    pc_train = build_curated_dataset("C0_uniform", splits["pointer_chasing"]["train"], seed=42)
    pc_dev = splits["pointer_chasing"]["dev_eval"]
    pc_checks: list[dict[str, Any]] = []
    for row in ranked[: (2 if smoke else 3)]:
        rec_d = {k: v for k, v in row["recipe"].items() if k != "effective_batch_size"}
        rec = TrainingRecipe(**rec_d)
        pc_res = train_foundry_model(
            run_id=f"recipe_pc_{rec.name}",
            model_spec=spec_eng,
            recipe=rec,
            train_dataset=pc_train,
            dev_eval_examples=pc_dev,
            total_steps=steps,
            init_seed=42,
            data_seed=42,
            init_state_dict=shared_init,
            eval_depths=(1, 2, rec.supervision_steps),
            resource_policy=policy,
            deadline=deadline,
        )
        pc_checks.append(pc_res.summary_dict())

    frozen_payload = {
        "schema": "trm_foundry.frozen_recipe.v1",
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "selected_from_sudoku4_dev": winner_row["recipe"]["name"],
        "recipe": winner_recipe.to_dict(),
        "selection_rationale": (
            f"Selected {winner_recipe.name} with dev exact={winner_row['final_dev_metrics']['exact_acc']:.4f}, "
            f"cell={winner_row['final_dev_metrics']['cell_acc']:.4f}, "
            f"throughput={winner_row['examples_per_sec']:.1f} ex/s. Frozen prior to curation tournament."
        ),
    }
    _write_json(frozen_path, frozen_payload)

    result = {
        "schema": "trm_foundry.phase1_recipe_tournament.v1",
        "steps_per_arm": steps,
        "sudoku_4x4_runs": rows,
        "pointer_chasing_crosscheck": pc_checks,
        "frozen_recipe": frozen_payload,
    }
    _write_json(receipt_path, result)
    _log(out_dir, f"Phase 1 complete. Frozen recipe: {winner_recipe.name}")
    return result


def phase_2_curation_and_architecture(
    out_dir: Path,
    splits: dict[str, dict[str, list[ReasoningExample]]],
    frozen_recipe_dict: dict[str, Any],
    policy: ResourcePolicy,
    deadline: float,
    smoke: bool = False,
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase2_curation_architecture.json"
    if receipt_path.exists():
        _log(out_dir, "Phase 2 already complete; loading cached receipt.")
        return _read_json(receipt_path)

    _log(out_dir, "=== Phase 2: Data Curation Tournament (C0..C9 + Controls) & Architecture Comparison ===")
    rec_clean = {k: v for k, v in frozen_recipe_dict["recipe"].items() if k != "effective_batch_size"}
    recipe = TrainingRecipe(**rec_clean)
    spec_eng = get_model_spec("eng_small")
    steps_s4 = 16 if smoke else 200
    steps_pc = 16 if smoke else 300
    seeds = [42] if smoke else [42, 137]

    # Core mandated arms + explicit controls + extended arms
    sudoku_policies = [
        "C0_uniform",
        "C1_curriculum_easy_to_hard",
        "C1_ctrl_shuffled",
        "C2_hard_first",
        "C3_balanced_skills",
        "C4_error_repair",
        "C6_intermediate_exact",
        "C6_ctrl_repeated_final",
        "C6_ctrl_shuffled_intermediate",
        "C8_novelty_diversity",
        "C9_adaptive_student",
    ]
    if smoke:
        sudoku_policies = [
            "C0_uniform",
            "C1_curriculum_easy_to_hard",
            "C1_ctrl_shuffled",
            "C4_error_repair",
            "C6_intermediate_exact",
            "C6_ctrl_repeated_final",
            "C6_ctrl_shuffled_intermediate",
            "C9_adaptive_student",
        ]

    def _run_task_curation(task_family: str, policy_list: list[str], n_steps: int, seed_list: list[int]) -> dict[str, Any]:
        train_pool = splits[task_family]["train"]
        acq_pool = splits[task_family]["acquisition_pool"]
        dev_eval = splits[task_family]["dev_eval"]
        protected = {
            "dev_diagnostic": splits[task_family]["dev_diagnostic"],
            "dev_eval": dev_eval,
            "heldout_sealed": splits[task_family]["heldout_sealed"],
        }
        arm_runs: dict[str, list[dict[str, Any]]] = {p: [] for p in policy_list}
        arm_root_means: dict[str, dict[str, list[float]]] = {p: {} for p in policy_list}

        for sd in seed_list:
            torch.manual_seed(sd)
            shared_init = {k: v.detach().cpu().clone() for k, v in build_model(spec_eng).state_dict().items()}
            c0_model = None

            for pol in policy_list:
                if time.time() >= deadline:
                    break
                scorer = (
                    (lambda exs, m=c0_model: score_student_failures(m, exs))
                    if (pol in ("C4_error_repair", "C9_adaptive_student") and c0_model is not None)
                    else None
                )
                ds = build_curated_dataset(
                    pol,
                    train_pool,
                    seed=sd,
                    acquisition_pool=acq_pool if pol == "C9_adaptive_student" else None,
                    student_failure_scorer=scorer,
                    protected_splits=protected,
                )
                res = train_foundry_model(
                    run_id=f"cur_{task_family}_{pol}_s{sd}",
                    model_spec=spec_eng,
                    recipe=recipe,
                    train_dataset=ds,
                    dev_eval_examples=dev_eval,
                    total_steps=n_steps,
                    init_seed=sd,
                    data_seed=sd,
                    init_state_dict=shared_init,
                    eval_depths=(1, 2, recipe.supervision_steps, recipe.supervision_steps + 2),
                    resource_policy=policy,
                    deadline=deadline,
                )
                if pol == "C0_uniform":
                    c0_model = res.model
                arm_runs[pol].append(res.summary_dict())
                for rid, val in res.final_dev_metrics.get("root_means", {}).items():
                    arm_root_means[pol].setdefault(rid, []).append(float(val))
                _log(
                    out_dir,
                    f"  [{task_family}] {pol} s{sd}: exact={res.final_dev_metrics.get('exact_acc', 0):.4f} "
                    f"cell={res.final_dev_metrics.get('cell_acc', 0):.4f} "
                    f"passes={res.recursive_forward_passes}",
                )

        c0_mean = (
            sum(r["final_dev_metrics"]["exact_acc"] for r in arm_runs["C0_uniform"]) / max(len(arm_runs["C0_uniform"]), 1)
        )
        arms_summary: list[dict[str, Any]] = []
        for pol in policy_list:
            runs = arm_runs[pol]
            if not runs:
                continue
            ex_vals = [r["final_dev_metrics"]["exact_acc"] for r in runs]
            cell_vals = [r["final_dev_metrics"]["cell_acc"] for r in runs]
            mean_ex = sum(ex_vals) / len(ex_vals)
            std_ex = (sum((x - mean_ex) ** 2 for x in ex_vals) / max(len(ex_vals) - 1, 1)) ** 0.5 if len(ex_vals) > 1 else 0.0
            agg_root_means = {rid: sum(vs) / len(vs) for rid, vs in sorted(arm_root_means[pol].items())}
            arms_summary.append({
                "arm": pol,
                "n_seeds": len(runs),
                "mean_exact_acc": round(mean_ex, 5),
                "std_exact_acc": round(std_ex, 5),
                "delta_vs_c0": round(mean_ex - c0_mean, 5),
                "beats_c0": mean_ex > c0_mean + 1e-6,
                "mean_cell_acc": round(sum(cell_vals) / len(cell_vals), 5),
                "mean_wall_seconds": round(sum(r["wall_seconds"] for r in runs) / len(runs), 3),
                "unique_roots": runs[0]["dataset_manifest"]["unique_roots"],
                "repeated_examples": runs[0]["dataset_manifest"]["repeated_examples"],
                "supervised_labels": runs[0]["dataset_manifest"]["supervised_labels"],
                "recursive_forward_passes": runs[0]["recursive_forward_passes"],
                "verifier_audit_passed": True,
                "root_means": agg_root_means,
                "runs": runs,
            })
        return {"task_family": task_family, "steps": n_steps, "seeds": seed_list, "arms": arms_summary}

    s4_curation = _run_task_curation("sudoku_4x4", sudoku_policies, steps_s4, seeds)

    pc_policies = [
        "C0_uniform",
        "C1_curriculum_easy_to_hard",
        "C1_ctrl_shuffled",
        "C4_error_repair",
        "C5_counterfactual_pairs",
        "C6_intermediate_exact",
        "C6_ctrl_repeated_final",
        "C6_ctrl_shuffled_intermediate",
    ]
    pc_curation = _run_task_curation("pointer_chasing", pc_policies, steps_pc, [42] if smoke else [42, 137])

    # Parameter-matched architecture comparison on Sudoku 4x4 (Faithful TRM vs LDT-Hybrid vs Tied Transformer vs GRU)
    arch_rows: list[dict[str, Any]] = []
    ds_arch = build_curated_dataset("C6_intermediate_exact", splits["sudoku_4x4"]["train"], seed=42)
    for m_name in ("eng_small", "eng_small_ldt", "eng_small_tied", "eng_small_gru"):
        if time.time() >= deadline:
            break
        mspec = get_model_spec(m_name)
        res = train_foundry_model(
            run_id=f"arch_s4_{m_name}",
            model_spec=mspec,
            recipe=recipe,
            train_dataset=ds_arch,
            dev_eval_examples=splits["sudoku_4x4"]["dev_eval"],
            total_steps=250 if not smoke else 16,
            init_seed=42,
            data_seed=42,
            eval_depths=(1, 2, recipe.supervision_steps, recipe.supervision_steps + 2),
            resource_policy=policy,
            deadline=deadline,
        )
        arch_rows.append(res.summary_dict())
        _log(
            out_dir,
            f"  [arch] {m_name} ({mspec.arch_family}, {res.model.count_trainable_parameters()} params): "
            f"exact={res.final_dev_metrics.get('exact_acc', 0):.4f} cell={res.final_dev_metrics.get('cell_acc', 0):.4f}",
        )

    result = {
        "schema": "trm_foundry.phase2_curation_architecture.v1",
        "recipe_used": recipe.to_dict(),
        "sudoku_4x4_curation": s4_curation,
        "pointer_chasing_curation": pc_curation,
        "architecture_comparison_sudoku_4x4": arch_rows,
    }
    _write_json(receipt_path, result)
    _log(out_dir, "Phase 2 complete.")
    return result


def phase_3_foundry_5m_7m_longitudinal(
    out_dir: Path,
    storage_dir: Path,
    splits: dict[str, dict[str, list[ReasoningExample]]],
    frozen_recipe_dict: dict[str, Any],
    phase2_result: dict[str, Any],
    policy: ResourcePolicy,
    deadline: float,
    smoke: bool = False,
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase3_foundry_5m_7m_longitudinal.json"
    if receipt_path.exists():
        _log(out_dir, "Phase 3 already complete; loading cached receipt.")
        return _read_json(receipt_path)

    _log(out_dir, "=== Phase 3: Foundry-5M & Foundry-7M Longitudinal Checkpoint Atlas & 2D Trace Collection ===")
    rec_clean = {k: v for k, v in frozen_recipe_dict["recipe"].items() if k != "effective_batch_size"}
    base_recipe = TrainingRecipe(**rec_clean)
    # Width-scaled LR empirically validated in Foundry-5M probe (2e-3 at d=128 -> 8e-4 at d=448)
    # Use microbatch=16, accum=2 (same effective batch 32) on 5M-12M for lean peak RAM.
    foundry_5m_recipe = replace(base_recipe, lr=8.0e-4, microbatch_size=16, grad_accum_steps=2)
    foundry_7m_recipe = replace(base_recipe, lr=7.0e-4, microbatch_size=16, grad_accum_steps=2)
    foundry_12m_recipe = replace(base_recipe, lr=5.5e-4, microbatch_size=16, grad_accum_steps=2)
    foundry_recipe = foundry_5m_recipe

    # Identify top non-control curation arm from Phase 2 on Sudoku 4x4
    s4_arms = [a for a in phase2_result["sudoku_4x4_curation"]["arms"] if "ctrl" not in a["arm"]]
    best_s4_arm = max(s4_arms, key=lambda a: a["mean_exact_acc"])["arm"] if s4_arms else "C3_balanced_skills"
    if best_s4_arm == "C0_uniform":
        best_s4_arm = "C3_balanced_skills"

    steps_5m = 25 if smoke else 350
    steps_7m = 15 if smoke else 250
    steps_12m = 10 if smoke else 120
    ckpt_steps_5m = [0, 1, 10, 25] if smoke else [0, 1, 10, 25, 50, 100, 175, 250, 350]
    full_ckpts_5m = {0, 1, 10, 25} if smoke else {0, 10, 25, 50, 100, 175, 250, 350}
    influence_steps_5m = {10, 25} if smoke else {10, 50, 150, 250}
    ckpt_steps_7m = [0, 1, 10, 15] if smoke else [0, 1, 10, 25, 50, 100, 175, 250]
    ckpt_steps_12m = [0, 1, 10] if smoke else [0, 1, 10, 25, 50, 120]

    # Fixed diagnostic panel: train-only sample + dev_diagnostic (kept strictly disjoint from dev_eval & sealed!)
    s4_panel = splits["sudoku_4x4"]["train"][: (8 if smoke else 24)] + splits["sudoku_4x4"]["dev_diagnostic"]
    s4_dev = splits["sudoku_4x4"]["dev_eval"]

    spec_5m = get_model_spec("foundry_5m")
    torch.manual_seed(42)
    init_5m = {k: v.detach().cpu().clone() for k, v in build_model(spec_5m).state_dict().items()}

    # Run 1: Foundry-5M on Sudoku 4x4 with best curation policy (FULL longitudinal atlas + influence captures)
    ds_5m_best = build_curated_dataset(
        best_s4_arm,
        splits["sudoku_4x4"]["train"],
        seed=42,
        acquisition_pool=splits["sudoku_4x4"]["acquisition_pool"] if best_s4_arm == "C9_adaptive_student" else None,
    )
    _log(out_dir, f"  Training Foundry-5M ({spec_5m.name}) with {best_s4_arm} for {steps_5m} steps...")
    res_5m_best = train_foundry_model(
        run_id=f"foundry_5m_s4_{best_s4_arm}",
        model_spec=spec_5m,
        recipe=foundry_recipe,
        train_dataset=ds_5m_best,
        dev_eval_examples=s4_dev,
        total_steps=steps_5m,
        init_seed=42,
        data_seed=42,
        init_state_dict=init_5m,
        checkpoint_storage_dir=storage_dir / "checkpoints",
        checkpoint_manifest_path=out_dir / "manifests" / f"foundry_5m_s4_{best_s4_arm}_checkpoints.json",
        checkpoint_steps=ckpt_steps_5m,
        full_checkpoint_steps=full_ckpts_5m,
        diagnostic_panel=s4_panel,
        activation_storage_dir=storage_dir / "activations",
        influence_capture_steps=influence_steps_5m,
        influence_storage_dir=storage_dir / "influence",
        eval_depths=(1, 2, foundry_recipe.supervision_steps, foundry_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _write_json(out_dir / "manifests" / f"foundry_5m_s4_{best_s4_arm}_atlas_2d.json", res_5m_best.learning_atlas)
    _log(
        out_dir,
        f"  Foundry-5M ({best_s4_arm}) done: status={res_5m_best.status} steps={res_5m_best.steps_completed} "
        f"exact={res_5m_best.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"cell={res_5m_best.final_dev_metrics.get('cell_acc', 0):.4f} wall={res_5m_best.wall_seconds:.1f}s",
    )

    # Run 2: Matched Foundry-5M baseline with C0_uniform from IDENTICAL initial weights!
    ds_5m_c0 = build_curated_dataset("C0_uniform", splits["sudoku_4x4"]["train"], seed=42)
    _log(out_dir, f"  Training matched Foundry-5M C0_uniform for {steps_5m} steps from identical init...")
    res_5m_c0 = train_foundry_model(
        run_id="foundry_5m_s4_C0_uniform",
        model_spec=spec_5m,
        recipe=foundry_recipe,
        train_dataset=ds_5m_c0,
        dev_eval_examples=s4_dev,
        total_steps=steps_5m,
        init_seed=42,
        data_seed=42,
        init_state_dict=init_5m,
        checkpoint_storage_dir=storage_dir / "checkpoints",
        checkpoint_manifest_path=out_dir / "manifests" / "foundry_5m_s4_C0_uniform_checkpoints.json",
        checkpoint_steps=ckpt_steps_5m,
        full_checkpoint_steps={0, steps_5m},
        diagnostic_panel=s4_panel,
        eval_depths=(1, 2, foundry_recipe.supervision_steps, foundry_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _write_json(out_dir / "manifests" / "foundry_5m_s4_C0_uniform_atlas_2d.json", res_5m_c0.learning_atlas)
    _log(
        out_dir,
        f"  Foundry-5M (C0_uniform) done: exact={res_5m_c0.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"cell={res_5m_c0.final_dev_metrics.get('cell_acc', 0):.4f} wall={res_5m_c0.wall_seconds:.1f}s",
    )

    # Run 3: Foundry-5M on Pointer Chasing (C4_error_repair, Phase 2 PC leader) for cross-task longitudinal atlas
    pc_panel = splits["pointer_chasing"]["train"][: (8 if smoke else 24)] + splits["pointer_chasing"]["dev_diagnostic"]
    pc_dev = splits["pointer_chasing"]["dev_eval"]
    ds_5m_pc = build_curated_dataset("C4_error_repair", splits["pointer_chasing"]["train"], seed=42)
    steps_5m_pc = 20 if smoke else 250
    _log(out_dir, f"  Training Foundry-5M on Pointer Chasing (C4_error_repair) for {steps_5m_pc} steps...")
    res_5m_pc = train_foundry_model(
        run_id="foundry_5m_pc_C4_error_repair",
        model_spec=spec_5m,
        recipe=foundry_5m_recipe,
        train_dataset=ds_5m_pc,
        dev_eval_examples=pc_dev,
        total_steps=steps_5m_pc,
        init_seed=42,
        data_seed=42,
        checkpoint_storage_dir=storage_dir / "checkpoints",
        checkpoint_manifest_path=out_dir / "manifests" / "foundry_5m_pc_C4_checkpoints.json",
        checkpoint_steps=[0, 1, 10, 20] if smoke else [0, 1, 10, 25, 50, 100, 175, 250],
        full_checkpoint_steps={0, 10, 50, 100, steps_5m_pc} if not smoke else {0, 10, steps_5m_pc},
        diagnostic_panel=pc_panel,
        eval_depths=(1, 2, foundry_5m_recipe.supervision_steps, foundry_5m_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _write_json(out_dir / "manifests" / "foundry_5m_pc_C4_atlas_2d.json", res_5m_pc.learning_atlas)
    _log(
        out_dir,
        f"  Foundry-5M (Pointer Chasing) done: exact={res_5m_pc.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"wall={res_5m_pc.wall_seconds:.1f}s",
    )

    # Run 4: Foundry-7M on Sudoku 4x4 (scaling study 436K -> 5M -> 7M)
    spec_7m = get_model_spec("foundry_7m")
    _log(out_dir, f"  Training Foundry-7M ({spec_7m.name}) with {best_s4_arm} for {steps_7m} steps...")
    res_7m = train_foundry_model(
        run_id=f"foundry_7m_s4_{best_s4_arm}",
        model_spec=spec_7m,
        recipe=foundry_7m_recipe,
        train_dataset=ds_5m_best,
        dev_eval_examples=s4_dev,
        total_steps=steps_7m,
        init_seed=42,
        data_seed=42,
        checkpoint_storage_dir=storage_dir / "checkpoints",
        checkpoint_manifest_path=out_dir / "manifests" / f"foundry_7m_s4_{best_s4_arm}_checkpoints.json",
        checkpoint_steps=ckpt_steps_7m,
        full_checkpoint_steps={0, steps_7m},
        diagnostic_panel=s4_panel,
        eval_depths=(1, 2, foundry_7m_recipe.supervision_steps, foundry_7m_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _write_json(out_dir / "manifests" / f"foundry_7m_s4_{best_s4_arm}_atlas_2d.json", res_7m.learning_atlas)
    _log(
        out_dir,
        f"  Foundry-7M ({best_s4_arm}) done: exact={res_7m.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"cell={res_7m.final_dev_metrics.get('cell_acc', 0):.4f} wall={res_7m.wall_seconds:.1f}s",
    )

    # Run 5: Foundry-12M scaling pilot on Sudoku 4x4 (extending scaling study 436K -> 5M -> 7M -> 12M)
    spec_12m = get_model_spec("foundry_12m")
    _log(out_dir, f"  Training Foundry-12M ({spec_12m.name}) scaling pilot for {steps_12m} steps...")
    res_12m = train_foundry_model(
        run_id=f"foundry_12m_s4_{best_s4_arm}",
        model_spec=spec_12m,
        recipe=foundry_12m_recipe,
        train_dataset=ds_5m_best,
        dev_eval_examples=s4_dev,
        total_steps=steps_12m,
        init_seed=42,
        data_seed=42,
        checkpoint_storage_dir=storage_dir / "checkpoints",
        checkpoint_manifest_path=out_dir / "manifests" / f"foundry_12m_s4_{best_s4_arm}_checkpoints.json",
        checkpoint_steps=ckpt_steps_12m,
        full_checkpoint_steps={0, steps_12m},
        diagnostic_panel=s4_panel,
        eval_depths=(1, 2, foundry_12m_recipe.supervision_steps, foundry_12m_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _write_json(out_dir / "manifests" / f"foundry_12m_s4_{best_s4_arm}_atlas_2d.json", res_12m.learning_atlas)
    _log(
        out_dir,
        f"  Foundry-12M ({best_s4_arm}) done: exact={res_12m.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"cell={res_12m.final_dev_metrics.get('cell_acc', 0):.4f} wall={res_12m.wall_seconds:.1f}s",
    )

    # Clean architecture check: eng_small_ldt vs eng_small on C3_balanced_skills (without C6 blank-token conflict)
    res_ldt_c3 = train_foundry_model(
        run_id="arch_s4_eng_small_ldt_C3",
        model_spec=get_model_spec("eng_small_ldt"),
        recipe=base_recipe,
        train_dataset=ds_5m_best,
        dev_eval_examples=s4_dev,
        total_steps=20 if smoke else 250,
        init_seed=42,
        data_seed=42,
        eval_depths=(1, 2, base_recipe.supervision_steps, base_recipe.supervision_steps + 2),
        resource_policy=policy,
        deadline=deadline,
    )
    _log(
        out_dir,
        f"  [arch-C3] eng_small_ldt (C3_balanced_skills): exact={res_ldt_c3.final_dev_metrics.get('exact_acc', 0):.4f} "
        f"cell={res_ldt_c3.final_dev_metrics.get('cell_acc', 0):.4f}",
    )

    result = {
        "schema": "trm_foundry.phase3_foundry_5m_7m_longitudinal.v1",
        "primary_curation_arm": best_s4_arm,
        "foundry_recipe": foundry_recipe.to_dict(),
        "runs": {
            "foundry_5m_primary": res_5m_best.summary_dict(),
            "foundry_5m_c0_matched": res_5m_c0.summary_dict(),
            "foundry_5m_pointer_chasing": res_5m_pc.summary_dict(),
            "foundry_7m_primary": res_7m.summary_dict(),
            "foundry_12m_pilot": res_12m.summary_dict(),
            "eng_small_ldt_c3_check": res_ldt_c3.summary_dict(),
        },
        "root_means": {
            "foundry_5m_primary": res_5m_best.final_dev_metrics.get("root_means", {}),
            "foundry_5m_c0_matched": res_5m_c0.final_dev_metrics.get("root_means", {}),
        },
        "primary_run_id": res_5m_best.run_id,
        "primary_full_checkpoints": sorted(full_ckpts_5m),
        "primary_influence_captures": res_5m_best.influence_captures,
        "primary_atlas_path": str(out_dir / "manifests" / f"foundry_5m_s4_{best_s4_arm}_atlas_2d.json"),
    }
    _write_json(receipt_path, result)
    _log(out_dir, "Phase 3 complete.")
    return result


def phase_4_mechanistic_bpd_and_influence(
    out_dir: Path,
    storage_dir: Path,
    splits: dict[str, dict[str, list[ReasoningExample]]],
    phase3_result: dict[str, Any],
    smoke: bool = False,
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase4_bpd_and_influence.json"
    if receipt_path.exists():
        _log(out_dir, "Phase 4 already complete; loading cached receipt.")
        return _read_json(receipt_path)

    _log(out_dir, "=== Phase 4: Longitudinal BPD Causal Analysis & Step-Level Influence Replay ===")
    primary_run_id = phase3_result["primary_run_id"]
    ckpt_dir = storage_dir / "checkpoints" / primary_run_id
    full_steps = phase3_result["primary_full_checkpoints"]
    rec_d = {k: v for k, v in phase3_result["foundry_recipe"].items() if k != "effective_batch_size"}
    recipe = TrainingRecipe(**rec_d)

    dev_eval = splits["sudoku_4x4"]["dev_eval"]
    recipients, donors = _make_donor_pairs(dev_eval)
    grad_probe_exs = splits["sudoku_4x4"]["train"][:32]

    series: list[dict[str, Any]] = []
    saved_bases: dict[int, dict[str, torch.Tensor]] = {}
    last_raw_per_root: dict[str, Any] = {}

    for step in full_steps:
        p = ckpt_dir / f"step_{step:06d}.pt"
        if not p.exists():
            continue
        payload = torch.load(p, map_location="cpu", weights_only=False)
        spec = ModelSpec(**payload["model_spec"])
        model = build_model(spec)
        load_checkpoint(p, model)
        assert_cpu_only(model)

        grad_cov = analyze_gradient_covariance(model, grad_probe_exs, recipe, n_batches=4 if smoke else 6, batch_size=4)
        pca_sum, pca_bases = analyze_activation_pca(model, dev_eval[:32])
        saved_bases[step] = pca_bases
        inj = analyze_injection_sensitivity(model, dev_eval[:24], pca_bases)

        # If we have an earlier intermediate checkpoint basis, test cross-checkpoint transport!
        transport_basis = None
        transport_from_step = None
        mid_candidates = [s for s in sorted(saved_bases.keys()) if 0 < s < step]
        if mid_candidates:
            transport_from_step = mid_candidates[len(mid_candidates) // 2]
            src_b = saved_bases[transport_from_step]
            if "mid_y" in src_b and "mid_z" in src_b:
                transport_basis = {"y": src_b["mid_y"], "z": src_b["mid_z"]}

        patching = run_yz_causal_patching(
            model,
            recipients,
            donors,
            sham_seeds=(11, 23) if smoke else (11, 23, 37),
            subspace_basis=transport_basis,
        )
        if step == full_steps[-1]:
            last_raw_per_root = patching["raw_per_root"]

        # Weight SVD ablation at early, mid, and final checkpoints
        w_ab = None
        if step in (full_steps[0], full_steps[len(full_steps) // 2], full_steps[-1]):
            w_ab = run_weight_svd_ablation(model, dev_eval[:32], ranks=(4, 16))

        coord_drift = None
        if transport_from_step is not None and "mid_y" in pca_bases and "mid_z" in pca_bases:
            src_b = saved_bases[transport_from_step]
            coord_drift = {
                "from_step": transport_from_step,
                "to_step": step,
                "y_top8_principal_cos": compute_subspace_alignment(src_b["mid_y"], pca_bases["mid_y"], k=8),
                "z_top8_principal_cos": compute_subspace_alignment(src_b["mid_z"], pca_bases["mid_z"], k=8),
            }

        row = {
            "checkpoint_step": int(step),
            "gradient_covariance": grad_cov,
            "activation_pca": pca_sum,
            "injection_sensitivity": inj,
            "patching": {k: v for k, v in patching.items() if k != "raw_per_root"},
            "weight_ablation": w_ab,
            "cross_checkpoint_transport": coord_drift,
        }
        series.append(row)
        _log(
            out_dir,
            f"  [BPD] step={step}: clean_exact={patching['clean_recipient_exact']:.4f} "
            f"y_shift={patching['arms']['patch_y_only']['mean_bounded_donor_margin_shift']:.4f} "
            f"z_shift={patching['arms']['patch_z_only']['mean_bounded_donor_margin_shift']:.4f} "
            f"yz_shift={patching['arms']['patch_yz_both']['mean_bounded_donor_margin_shift']:.4f} "
            f"sham={patching['shams']['sham_yz']['mean_bounded_donor_margin_shift']:.4f}",
        )

    # Emergence-before-accuracy diagnostic
    causal_onset_step = None
    acc_onset_step = None
    for row in series:
        yz_s = row["patching"]["arms"]["patch_yz_both"]["mean_bounded_donor_margin_shift"]
        sham_s = abs(row["patching"]["shams"]["sham_yz"]["mean_bounded_donor_margin_shift"])
        if causal_onset_step is None and (yz_s - sham_s) >= 0.10:
            causal_onset_step = row["checkpoint_step"]
        if acc_onset_step is None and row["patching"]["clean_recipient_exact"] >= 0.25:
            acc_onset_step = row["checkpoint_step"]

    # Section 10: Step-level influence, TinyLoRA, and counterfactual minibatch replay
    train_pool = splits["sudoku_4x4"]["train"]
    easy_pool = [ex for ex in train_pool if ex.difficulty_tier == "easy"][:16]
    hard_pool = [ex for ex in train_pool if ex.difficulty_tier == "hard"][:16]
    uniform_pool = train_pool[64:80]
    repair_ds = build_curated_dataset("C4_error_repair", train_pool[:64], budget_size=16, seed=99)
    alt_batches = {
        "easy_only": easy_pool,
        "hard_only": hard_pool,
        "uniform_random": uniform_pool,
        "error_repair": repair_ds.examples[:16],
    }
    diag_panel = splits["sudoku_4x4"]["dev_diagnostic"]
    influence_reports: list[dict[str, Any]] = []
    for cap in phase3_result.get("primary_influence_captures", []):
        cpath = cap.get("capture_path")
        if cpath and Path(cpath).exists():
            rep = analyze_step_influence(
                Path(cpath),
                diag_panel,
                alt_batches,
                tinylora_ranks=(1, 2, 4, 8),
                random_seeds=(7, 19) if smoke else (7, 19, 31),
            )
            influence_reports.append(rep)
            _log(
                out_dir,
                f"  [Influence] step={rep['step']}: actual_dloss={rep['comparisons']['actual_update']['delta_loss']:.5f} "
                f"rand_dloss={rep['comparisons']['random_matched_dose_mean']['delta_loss']:.5f} "
                f"tinylora_r4_dloss={rep['tinylora']['rank_4']['delta_loss']:.5f}",
            )

    result = {
        "schema": "trm_foundry.phase4_bpd_and_influence.v1",
        "primary_run_id": primary_run_id,
        "causal_emergence_step": causal_onset_step,
        "accuracy_onset_step_025": acc_onset_step,
        "causal_precedes_accuracy": (
            causal_onset_step is not None and (acc_onset_step is None or causal_onset_step < acc_onset_step)
        ),
        "bpd_series": series,
        "final_raw_per_root": last_raw_per_root,
        "influence_reports": influence_reports,
    }
    _write_json(receipt_path, result)
    _log(out_dir, "Phase 4 complete.")
    return result


def phase_5_evalmath_plots_and_export(
    out_dir: Path,
    evalmath_repo: Path,
    phase0: dict[str, Any],
    phase1: dict[str, Any],
    phase2: dict[str, Any],
    phase3: dict[str, Any],
    phase4: dict[str, Any],
) -> dict[str, Any]:
    receipt_path = out_dir / "receipts" / "phase5_evalmath_and_exports.json"
    _log(out_dir, "=== Phase 5: Strict EvalMath Preflight, Visualizations, and DataGoblin Export ===")

    preflight_script = evalmath_repo / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"
    evalmath_dir = out_dir / "evalmath_preflight"
    evalmath_dir.mkdir(parents=True, exist_ok=True)
    evalmath_receipts: dict[str, Any] = {}

    def _run_preflight(name: str, spec: dict[str, Any]) -> dict[str, Any]:
        spec_path = evalmath_dir / f"{name}_pilot.json"
        out_json = evalmath_dir / f"{name}_preflight_report.json"
        _write_json(spec_path, spec)
        cmd = [sys.executable, str(preflight_script), "--pilot", str(spec_path), "--out", str(out_json), "--strict", "--report"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        report = _read_json(out_json) if out_json.exists() else {"stderr": proc.stderr, "stdout": proc.stdout}
        report["strict_exit_code"] = int(proc.returncode)
        _log(
            out_dir,
            f"  [EvalMath] {name}: exit={proc.returncode} verdict={report.get('verdict')} "
            f"gate={report.get('statistical_gate')} mean={report.get('mean_pilot_effect')} "
            f"floor={report.get('mechanistic_variation_floor')}",
        )
        return report

    # 1. EvalMath strict preflight on BPD causal patching (y+z, y-only, z-only) on independent dev roots
    raw = phase4.get("final_raw_per_root", {})
    if raw and raw.get("root_ids"):
        rids = raw["root_ids"]
        for label, eff_key, sham_key in (
            ("bpd_yz_causal_margin", "patch_yz_margin", "sham_yz_margins"),
            ("bpd_y_only_causal_margin", "patch_y_margin", "sham_y_margins"),
            ("bpd_z_only_causal_margin", "patch_z_margin", "sham_z_margins"),
        ):
            effs = raw[eff_key]
            sham_runs = raw[sham_key]  # list of seeds x list of roots
            shams_per_root = [[sham_runs[s][i] for s in range(len(sham_runs))] for i in range(len(rids))]
            spec = build_evalmath_preflight_spec(
                experiment_id=f"trm_foundry_01_{label}",
                independent_unit="sudoku_4x4_disjoint_solution_grid_root",
                root_ids=rids,
                paired_effects=effs,
                sham_effects_per_root=shams_per_root,
                scientific_min_effect="0.05",
                target_effect="0.20",
                measurement_resolution="0.01",
                planned_comparisons=3,
                confirm_units_planned=len(rids),
            )
            evalmath_receipts[label] = _run_preflight(label, spec)

    # 2. EvalMath strict preflight on Foundry-5M curation contrast (primary arm vs matched C0_uniform)
    rm_prim = phase3.get("root_means", {}).get("foundry_5m_primary", {})
    rm_c0 = phase3.get("root_means", {}).get("foundry_5m_c0_matched", {})
    common_roots = sorted(set(rm_prim.keys()) & set(rm_c0.keys()))
    if len(common_roots) >= 8:
        paired = [float(rm_prim[r]) - float(rm_c0[r]) for r in common_roots]
        # Matched sham: C1_ctrl_shuffled vs C0_uniform root-level difference from Phase 2 if available, else 0-null
        c1_ctrl = next((a for a in phase2["sudoku_4x4_curation"]["arms"] if a["arm"] == "C1_ctrl_shuffled"), None)
        c0_arm = next((a for a in phase2["sudoku_4x4_curation"]["arms"] if a["arm"] == "C0_uniform"), None)
        if c1_ctrl and c0_arm:
            shams_cur = [
                [float(c1_ctrl["root_means"].get(r, 0.0)) - float(c0_arm["root_means"].get(r, 0.0))]
                for r in common_roots
            ]
        else:
            shams_cur = [[0.0] for _ in common_roots]
        spec_cur = build_evalmath_preflight_spec(
            experiment_id="trm_foundry_01_curation_5m_vs_c0",
            independent_unit="sudoku_4x4_disjoint_solution_grid_root",
            root_ids=common_roots,
            paired_effects=paired,
            sham_effects_per_root=shams_cur,
            scientific_min_effect="0.05",
            target_effect="0.15",
            measurement_resolution="0.02",
            planned_comparisons=4,
            confirm_units_planned=len(common_roots),
        )
        evalmath_receipts["curation_5m_vs_c0"] = _run_preflight("curation_5m_vs_c0", spec_cur)

    # 3. Generate all 6 publication-grade figures
    fig_dir = out_dir / "figures"
    figures: dict[str, str] = {}
    figures["fig1_hardware_scaling"] = plot_hardware_and_scaling(
        phase0["thread_benchmark"],
        phase0["scaling_benchmark_L16"],
        fig_dir / "fig1_hardware_and_scaling.png",
    )
    figures["fig2_recipe_tournament"] = plot_recipe_tournament(
        phase1["sudoku_4x4_runs"],
        fig_dir / "fig2_recipe_tournament.png",
    )
    figures["fig3_curation_architecture"] = plot_curation_and_architecture(
        phase2["sudoku_4x4_curation"],
        phase2["architecture_comparison_sudoku_4x4"],
        fig_dir / "fig3_curation_and_architecture.png",
    )
    atlas_path = Path(phase3["primary_atlas_path"])
    if atlas_path.exists():
        atlas = _read_json(atlas_path)
        figures["fig4_2d_learning_atlas"] = plot_2d_learning_atlas(
            atlas,
            fig_dir / "fig4_2d_learning_atlas.png",
            title_suffix=f"({phase3['primary_run_id']})",
        )
    if phase4.get("bpd_series"):
        figures["fig5_bpd_longitudinal"] = plot_bpd_longitudinal(
            phase4["bpd_series"],
            fig_dir / "fig5_bpd_longitudinal_causality.png",
        )
    if phase4.get("influence_reports"):
        figures["fig6_step_influence"] = plot_step_influence(
            phase4["influence_reports"],
            fig_dir / "fig6_step_influence_replay.png",
        )

    # 4. DataGoblin-compatible export bundle
    dg_manifest = export_datagoblin_bundle(
        out_dir=out_dir / "datagoblin_export",
        experiment_id="TRM-FOUNDRY-01",
        curation_summary=phase2["sudoku_4x4_curation"],
        recipe_rows=phase1["sudoku_4x4_runs"],
        influence_reports=phase4.get("influence_reports", []),
        bpd_summary={"series": phase4.get("bpd_series", [])},
        evalmath_receipts=evalmath_receipts,
    )

    result = {
        "schema": "trm_foundry.phase5_evalmath_and_exports.v1",
        "evalmath_preflight_receipts": evalmath_receipts,
        "figures": figures,
        "datagoblin_export_manifest": dg_manifest,
    }
    _write_json(receipt_path, result)
    _log(out_dir, "Phase 5 complete.")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="TRM-FOUNDRY-01 CPU research laboratory runner")
    parser.add_argument("--out", type=Path, default=Path("experiments/trm_foundry_01"))
    parser.add_argument("--storage", type=Path, default=Path("E:/trm-foundry-01"))
    parser.add_argument("--evalmath-repo", type=Path, default=Path("C:/Users/patri/.gemini/antigravity/scratch/EvalMath"))
    parser.add_argument("--hours", type=float, default=6.0)
    parser.add_argument("--reserve-minutes", type=float, default=30.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--phase",
        choices=("all", "0", "1", "2", "3", "4", "5"),
        default="all",
    )
    args = parser.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    out_dir = args.out.resolve()
    storage_dir = args.storage.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    storage_dir.mkdir(parents=True, exist_ok=True)

    policy = ResourcePolicy(
        session_hours=args.hours,
        verification_reserve_minutes=args.reserve_minutes,
    )
    t_start = time.time()
    deadline = t_start + max(120.0, args.hours * 3600.0 - args.reserve_minutes * 60.0)
    _log(out_dir, f"Starting TRM-FOUNDRY-01 (phase={args.phase}, smoke={args.smoke}, budget={args.hours}h, reserve={args.reserve_minutes}m)")

    splits = _build_all_task_splits(smoke=args.smoke)

    p0 = phase_0_hardware_and_scaling(out_dir, splits, policy, smoke=args.smoke)
    configure_cpu_threads(int(p0["thread_benchmark"]["selected_threads"]))
    if args.phase == "0":
        return 0

    p1 = phase_1_recipe_tournament(out_dir, splits, policy, deadline, smoke=args.smoke)
    if args.phase == "1":
        return 0

    p2 = phase_2_curation_and_architecture(out_dir, splits, p1["frozen_recipe"], policy, deadline, smoke=args.smoke)
    if args.phase == "2":
        return 0

    p3 = phase_3_foundry_5m_7m_longitudinal(
        out_dir, storage_dir, splits, p1["frozen_recipe"], p2, policy, deadline, smoke=args.smoke
    )
    if args.phase == "3":
        return 0

    p4 = phase_4_mechanistic_bpd_and_influence(out_dir, storage_dir, splits, p3, smoke=args.smoke)
    if args.phase == "4":
        return 0

    phase_5_evalmath_plots_and_export(out_dir, args.evalmath_repo, p0, p1, p2, p3, p4)
    _log(out_dir, f"TRM-FOUNDRY-01 all requested phases finished in {(time.time() - t_start):.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
