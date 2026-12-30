"""STAGECRAFT-TRM-COMPACT-01 End-to-End Resumable Experiment Orchestrator.

Phases:
  pilot    : 40-step W1-W2 5M sanity check (verifies gradient flow, learning curve, RSS, wall speed)
  train_5m : Full 3-stage streamed curriculum on 5M two-state TRM (R14_full_bptt, FP32, 4 threads)
             Stage 1: W1-W2 (venetian_clockwork + jacobean_alchemist)
             Stage 2: W3-W4 progression (+ W1-W2 replay)
             Stage 3: Fresh-world topology `red_proscenium` progression (`automaton_promptbook` strictly OOD)
  compact  : CB26 BLC specialist decomposition (DEV-only) -> physical 2x & 4x weight excision
             (BLC specialist-preserving vs Magnitude-uniform control) + Zero-SGD A0 + bounded Track A1
  scratch  : Matched-size 2x & 4x scratch TRMs trained from random init with identical R14_full_bptt stream
  eval     : Comprehensive held-out evaluation across W1-W4, unseen topology `automaton_promptbook`,
             OOD counterfactual repair (repairable + UNSAT), OOD domain width K=4, two-state (y, z)
             causal patching vs sham controls, canonical zstd-19 MDL, B=1 latency across widths,
             3D Z-axis hypervolume frontier, paired root bootstrap, and Holm-Bonferroni stats
  all      : Execute train_5m -> compact -> scratch -> eval cleanly (idempotent & atomically resumable)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from research_gym.stagecraft_trm_compact import UPSTREAM_PINS
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    CompactTRMSpec,
    compact_faithful_trm,
    compute_blc_specialist_profile,
    evaluate_yz_causal_fidelity,
    make_foundry_5m_stagecraft_spec,
)
from research_gym.stagecraft_trm_compact.trainer import (
    CurriculumStage,
    StrictCPUResourceGuard,
    atomic_save_checkpoint,
    atomic_write_json,
    default_stagecraft_curriculum,
    file_sha256,
    load_compact_trm_checkpoint,
    train_stagecraft_trm_stream,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    HELD_OUT_OOD_STRUCTURE,
    ROOT_BANDS,
    TRAIN_BASE_STRUCTURES,
    EvalPuzzleCase,
    SafeStagecraftKeyring,
    build_eval_suite,
    build_transition_panel,
    evaluate_closed_loop_rollouts,
    evaluate_symbolic_oracle_on_cases,
    evaluate_transition_panel,
    measure_b1_latency_by_width,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import (
    holm_bonferroni,
    hypervolume_3d,
    paired_root_bootstrap,
    seal_receipt_sha256,
    serialize_bytes_zstd19,
    serialize_model_canonical_zstd19,
    z_norm,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
CKPT_DIR = EXP_DIR / "checkpoints_local"
LOG_PATH = EXP_DIR / "campaign.log"


def build_all_cohorts(keyring: SafeStagecraftKeyring) -> dict[str, Any]:
    """Construct strictly disjoint DEV, HOLDOUT, OOD-REPAIR, OOD-TOPOLOGY, and OOD-K4 cohorts."""
    # DEV cohort (root band 500_000..): used ONLY for curve monitoring & BLC specialist scoring!
    dev_cases = build_eval_suite(
        keyring,
        cohort="dev_seen",
        root_start=ROOT_BANDS["dev"][0],
        structures=TRAIN_BASE_STRUCTURES,
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )  # 4*2*3 = 24 dev puzzles
    dev_panel = build_transition_panel(dev_cases, max_samples_per_case=10, seed=5001)

    # HOLDOUT IN-DISTRIBUTION (seen topologies across W1-W4, nav + repair, 600_000..)
    holdout_seen_nav = build_eval_suite(
        keyring,
        cohort="holdout_seen_nav",
        root_start=ROOT_BANDS["holdout"][0],
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=2,
        K=3,
    )  # 4*3*3*2 = 72 puzzles

    # OOD TOPOLOGY: `automaton_promptbook` (bipartite_cuesync_hypergraph) — NEVER seen in training!
    ood_fresh_topo_nav = build_eval_suite(
        keyring,
        cohort="ood_topology_automaton",
        root_start=ROOT_BANDS["ood"][0],
        structures=(HELD_OUT_OOD_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=3,
        K=3,
    )  # 4*1*3*3 = 36 puzzles

    # OOD COUNTERFACTUAL REPAIR: mid-show disruptions across BOTH seen & unseen `automaton_promptbook`
    ood_repair_cases = build_eval_suite(
        keyring,
        cohort="ood_repair",
        root_start=ROOT_BANDS["ood"][0] + 10_000,
        structures=(TRAIN_BASE_STRUCTURES[0], CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3, 4),
        modes=("repair_ok", "repair_unsat"),
        n_per_cell=2,
        K=3,
    )  # 4*3*2*2 = 48 repair puzzles

    # OOD DOMAIN WIDTH EXPANSION: K=4 (models trained strictly on K=3!) on W1-W3
    ood_k4_cases = build_eval_suite(
        keyring,
        cohort="ood_domain_K4",
        root_start=ROOT_BANDS["ood"][0] + 20_000,
        structures=(TRAIN_BASE_STRUCTURES[0], HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=2,
        K=4,
    )  # 3*2*3*2 = 36 puzzles

    # Audit zero fingerprint/root overlap across dev vs holdout/ood
    dev_fps = {c.fingerprint for c in dev_cases}
    eval_all = holdout_seen_nav + ood_fresh_topo_nav + ood_repair_cases + ood_k4_cases
    eval_fps = {c.fingerprint for c in eval_all}
    overlap = dev_fps & eval_fps
    assert len(overlap) == 0, f"Dev/Eval structural fingerprint leakage detected: {len(overlap)}"

    holdout_panel = build_transition_panel(
        holdout_seen_nav[:36] + ood_fresh_topo_nav[:24] + ood_repair_cases[:24],
        max_samples_per_case=6,
        seed=6001,
    )

    return {
        "dev_cases": dev_cases,
        "dev_panel": dev_panel,
        "holdout_seen_nav": holdout_seen_nav,
        "ood_fresh_topo_nav": ood_fresh_topo_nav,
        "ood_repair_cases": ood_repair_cases,
        "ood_k4_cases": ood_k4_cases,
        "holdout_panel": holdout_panel,
        "cohort_summary": {
            "dev_cases": len(dev_cases),
            "dev_panel_transitions": len(dev_panel),
            "holdout_seen_nav": len(holdout_seen_nav),
            "ood_fresh_topo_nav": len(ood_fresh_topo_nav),
            "ood_repair_cases": len(ood_repair_cases),
            "ood_k4_cases": len(ood_k4_cases),
            "holdout_panel_transitions": len(holdout_panel),
            "dev_eval_fingerprint_overlap": 0,
            "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
        },
    }


def run_pilot(args: argparse.Namespace) -> None:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)
    spec = make_foundry_5m_stagecraft_spec("foundry_5m_pilot")
    model = CompactFaithfulTRM(spec)

    pilot_curr = [
        CurriculumStage(
            name="pilot_W1_W2_base",
            end_step=args.pilot_steps,
            widths=(1, 2),
            width_weights=(0.45, 0.55),
            structures=TRAIN_BASE_STRUCTURES,
            refill_puzzles=6,
        )
    ]
    res = train_stagecraft_trm_stream(
        run_id="pilot_5m_w1w2",
        model=model,
        keyring=kr,
        curriculum=pilot_curr,
        dev_panel=cohorts["dev_panel"],
        dev_rollout_cases=cohorts["dev_cases"],
        ckpt_dir=CKPT_DIR,
        log_path=LOG_PATH,
        guard=guard,
        seed=2026,
        stream_start_root=100_000,
        lr=args.lr,
        microbatch_size=args.microbatch,
        grad_accum_steps=args.accum,
        bank_steps={0, args.pilot_steps // 2, args.pilot_steps},
    )
    receipt = seal_receipt_sha256(
        {
            "study": "STAGECRAFT-TRM-COMPACT-01",
            "phase": "pilot_5m_w1w2",
            "upstream_pins": UPSTREAM_PINS,
            "cohort_summary": cohorts["cohort_summary"],
            "result": res,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase0_pilot_5m.json", receipt)
    print(f"[PILOT DONE] wall={res['total_wall_s']:.1f}s peak_rss={res['final_resource']['peak_rss_mib']:.1f} MiB", flush=True)


def run_train_5m(args: argparse.Namespace) -> dict[str, Any]:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)
    spec = make_foundry_5m_stagecraft_spec("foundry_5m_stagecraft")
    model = CompactFaithfulTRM(spec)

    total = args.steps_5m
    curriculum = default_stagecraft_curriculum(total_steps=total)
    s1_end = curriculum[0].end_step
    s2_end = curriculum[1].end_step
    bank = {
        0,
        max(1, s1_end // 2),
        s1_end,
        s1_end + (s2_end - s1_end) // 2,
        s2_end,
        s2_end + max(1, (min(total, 400) - s2_end) // 2),
        min(total, 400),
        total,
    }
    if total > 400:
        for st_b in range(500, total, 100):
            bank.add(st_b)

    res = train_stagecraft_trm_stream(
        run_id="foundry_5m_stagecraft",
        model=model,
        keyring=kr,
        curriculum=curriculum,
        dev_panel=cohorts["dev_panel"],
        dev_rollout_cases=cohorts["dev_cases"],
        ckpt_dir=CKPT_DIR,
        log_path=LOG_PATH,
        guard=guard,
        seed=2026,
        stream_start_root=110_000,
        lr=args.lr,
        microbatch_size=args.microbatch,
        grad_accum_steps=args.accum,
        bank_steps=bank,
    )

    # Also measure zero-shot fresh-topology transfer at Stage 2 end (before red_proscenium was seen!)
    s2_ckpt_path = CKPT_DIR / "foundry_5m_stagecraft" / f"step_{s2_end:04d}_weights.pt"
    s2_zero_shot = None
    if s2_ckpt_path.exists():
        m_s2, _ = load_compact_trm_checkpoint(s2_ckpt_path)
        red_cases = build_eval_suite(
            kr,
            cohort="zeroshot_red_proscenium",
            root_start=ROOT_BANDS["ood"][0] + 30_000,
            structures=(CURRICULUM_FRESH_STRUCTURE,),
            widths=(1, 2, 3, 4),
            modes=("unique", "unsat", "repair_ok"),
            n_per_cell=2,
            K=3,
        )
        ro_red = evaluate_closed_loop_rollouts(m_s2, red_cases, batch_size=32)
        ro_auto = evaluate_closed_loop_rollouts(m_s2, cohorts["ood_fresh_topo_nav"], batch_size=32)
        s2_zero_shot = {
            "stage2_checkpoint_step": s2_end,
            "zeroshot_red_proscenium_correctness": ro_red["full_trajectory_correctness"],
            "zeroshot_red_proscenium_by_width": {k: v["hard_floor_rate"] for k, v in ro_red["by_width"].items()},
            "zeroshot_automaton_correctness": ro_auto["full_trajectory_correctness"],
            "zeroshot_automaton_by_width": {k: v["hard_floor_rate"] for k, v in ro_auto["by_width"].items()},
        }
        del m_s2
        gc.collect()

    receipt = seal_receipt_sha256(
        {
            "study": "STAGECRAFT-TRM-COMPACT-01",
            "phase": "phase1_train_5m_r14_full_bptt",
            "upstream_pins": UPSTREAM_PINS,
            "curriculum": [
                {
                    "name": c.name,
                    "end_step": c.end_step,
                    "widths": list(c.widths),
                    "width_weights": list(c.width_weights),
                    "structures": list(c.structures),
                }
                for c in curriculum
            ],
            "cohort_summary": cohorts["cohort_summary"],
            "stage2_zeroshot_fresh_topology": s2_zero_shot,
            "result": res,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase1_train_5m.json", receipt)
    print(f"[TRAIN 5M DONE] final_ckpt={res['final_weights_path']} wall={res['total_wall_s']:.1f}s", flush=True)
    return receipt


def run_compact(args: argparse.Namespace) -> dict[str, Any]:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)

    teacher_path = CKPT_DIR / "foundry_5m_stagecraft" / f"step_{args.steps_5m:04d}_weights.pt"
    assert teacher_path.exists(), f"Missing trained 5M teacher checkpoint: {teacher_path}"
    teacher, _ = load_compact_trm_checkpoint(teacher_path)
    teacher.eval()

    print("[COMPACT] Computing CB26 BLC forward-backward specialist profile on DEV...", flush=True)
    t0 = time.perf_counter()
    profile = compute_blc_specialist_profile(teacher, cohorts["dev_panel"], batch_size=12, max_samples=168)
    prof_wall = time.perf_counter() - t0
    print(
        f"[COMPACT] BLC profile done in {prof_wall:.1f}s | dev_base_acc={profile['dev_base_action_acc']:.4f} | "
        f"top224_energy={profile['blc_spectrum_top224_energy']:.4f} top320_energy={profile['blc_spectrum_top320_energy']:.4f}",
        flush=True,
    )

    # Save serializable BLC specialist decomposition summary
    blc_decomp_summary = {
        "profile_wall_s": round(prof_wall, 2),
        "dev_base_loss": profile["dev_base_loss"],
        "dev_base_action_acc": profile["dev_base_action_acc"],
        "blc_spectrum_top64_energy": profile["blc_spectrum_top64_energy"],
        "blc_spectrum_top224_energy": profile["blc_spectrum_top224_energy"],
        "blc_spectrum_top320_energy": profile["blc_spectrum_top320_energy"],
        "head_records": profile["head_records"],
        "ffn_layer_mean_blc": [round(float(s.mean().item()), 6) for s in profile["ffn_blc_scores"]],
        "ffn_layer_top10pct_blc": [
            round(float(torch.topk(s, max(1, len(s) // 10)).values.mean().item()), 6)
            for s in profile["ffn_blc_scores"]
        ],
    }

    variants = [
        ("blc_compact_2x", 2.0, "blc_specialist", 210_000),
        ("blc_compact_4x", 4.0, "blc_specialist", 230_000),
        ("mag_uniform_2x", 2.0, "magnitude_uniform", 250_000),
        ("mag_uniform_4x", 4.0, "magnitude_uniform", 270_000),
    ]
    cal_steps = args.cal_steps
    cal_curr = [
        CurriculumStage(
            name="cal_stage_W1_W4_all_seen",
            end_step=cal_steps,
            widths=(1, 2, 3, 4),
            width_weights=(0.18, 0.22, 0.32, 0.28),
            structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
            refill_puzzles=4,
            action_mix=(0.68, 0.14, 0.09, 0.09),
        )
    ]

    compact_results: dict[str, Any] = {}
    for var_id, ratio, method, root_base in variants:
        print(f"\n[COMPACT] Deriving {var_id} ({method}, target {ratio}x)...", flush=True)
        student, exc_meta = compact_faithful_trm(teacher, profile, target_ratio=ratio, method=method, name=var_id)

        # Evaluate Zero-SGD (Track A0) immediately after physical weight excision!
        a0_tr = evaluate_transition_panel(student, cohorts["dev_panel"], batch_size=32)
        a0_ro = evaluate_closed_loop_rollouts(student, cohorts["dev_cases"], batch_size=32)
        a0_ckpt = atomic_save_checkpoint(
            CKPT_DIR / var_id / "track_a0_zero_sgd_weights.pt",
            model=student,
            optimizer=None,
            step=0,
            stage_name="track_a0_zero_sgd",
            meta={"excision": exc_meta, "dev_action_acc": a0_tr["action_acc"], "dev_rollout": a0_ro["full_trajectory_correctness"]},
            include_optimizer=False,
        )
        print(
            f"  [{var_id} Track A0 zero-SGD] params={exc_meta['compact_params']:,} (Z={exc_meta['actual_z_param']}x) "
            f"heads={exc_meta['n_heads_per_layer']} ffn={exc_meta['ffn_dims_per_layer']} "
            f"| dev_act={a0_tr['action_acc']:.3f} dev_rollout={a0_ro['full_trajectory_correctness']:.3f}",
            flush=True,
        )

        # Track A1: bounded post-compaction calibration with frozen 5M teacher KL distillation
        cal_res = train_stagecraft_trm_stream(
            run_id=var_id,
            model=student,
            keyring=kr,
            curriculum=cal_curr,
            dev_panel=cohorts["dev_panel"],
            dev_rollout_cases=cohorts["dev_cases"],
            ckpt_dir=CKPT_DIR,
            log_path=LOG_PATH,
            guard=guard,
            seed=2026 + int(ratio * 10),
            stream_start_root=root_base,
            lr=args.cal_lr,
            microbatch_size=args.microbatch,
            grad_accum_steps=args.accum,
            bank_steps={0, cal_steps // 2, cal_steps},
            teacher_for_kl=teacher,
            kl_weight=0.35,
            kl_temp=1.5,
        )
        compact_results[var_id] = {
            "excision": exc_meta,
            "track_a0_zero_sgd": {
                "dev_action_acc": a0_tr["action_acc"],
                "dev_full20_exact": a0_tr["full_transition_20slot_exact"],
                "dev_rollout_correct": a0_ro["full_trajectory_correctness"],
                "dev_rollout_by_width": {k: v["hard_floor_rate"] for k, v in a0_ro["by_width"].items()},
                "checkpoint": a0_ckpt,
            },
            "track_a1_calibrated": cal_res,
        }
        del student
        gc.collect()

    receipt = seal_receipt_sha256(
        {
            "study": "STAGECRAFT-TRM-COMPACT-01",
            "phase": "phase2_blc_specialist_compaction",
            "upstream_pins": UPSTREAM_PINS,
            "blc_decomposition": blc_decomp_summary,
            "variants": compact_results,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase2_compaction.json", receipt)
    print("[COMPACT PHASE DONE]", flush=True)
    return receipt


def run_scratch(args: argparse.Namespace) -> dict[str, Any]:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)

    comp_rec = json.loads((RECEIPTS_DIR / "phase2_compaction.json").read_text(encoding="utf-8"))
    total = args.steps_scratch
    curriculum = default_stagecraft_curriculum(total_steps=total)
    s1_end = curriculum[0].end_step
    s2_end = curriculum[1].end_step
    bank = {0, s1_end, s2_end, total}

    scratch_results: dict[str, Any] = {}
    for target_key, scratch_id, root_base, seed in [
        ("blc_compact_2x", "scratch_2x", 310_000, 3026),
        ("blc_compact_4x", "scratch_4x", 350_000, 4026),
    ]:
        # Match the EXACT physical architecture & parameter count of the BLC-compacted TRM!
        t_spec_dict = dict(comp_rec["variants"][target_key]["track_a1_calibrated"]["spec"])
        t_spec_dict["name"] = scratch_id
        s_spec = CompactTRMSpec.from_dict(t_spec_dict)
        torch.manual_seed(seed)
        model = CompactFaithfulTRM(s_spec)
        print(
            f"\n[SCRATCH] Training {scratch_id} from random init | params={model.count_trainable_parameters():,} "
            f"(matched exactly to {target_key}) for {total} steps...",
            flush=True,
        )
        res = train_stagecraft_trm_stream(
            run_id=scratch_id,
            model=model,
            keyring=kr,
            curriculum=curriculum,
            dev_panel=cohorts["dev_panel"],
            dev_rollout_cases=cohorts["dev_cases"],
            ckpt_dir=CKPT_DIR,
            log_path=LOG_PATH,
            guard=guard,
            seed=seed,
            stream_start_root=root_base,
            lr=args.lr * (1.15 if "4x" in scratch_id else 1.05),
            microbatch_size=args.microbatch,
            grad_accum_steps=args.accum,
            bank_steps=bank,
        )
        scratch_results[scratch_id] = res
        del model
        gc.collect()

    receipt = seal_receipt_sha256(
        {
            "study": "STAGECRAFT-TRM-COMPACT-01",
            "phase": "phase3_matched_scratch_baselines",
            "upstream_pins": UPSTREAM_PINS,
            "models": scratch_results,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase3_scratch_baselines.json", receipt)
    print("[SCRATCH PHASE DONE]", flush=True)
    return receipt


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)

    # 1. Exact symbolic oracle reference across all four evaluation cohorts
    print("[EVAL] Running exact symbolic Stagecraft oracle across all cohorts...", flush=True)
    oracle_seen = evaluate_symbolic_oracle_on_cases(cohorts["holdout_seen_nav"])
    oracle_ood_topo = evaluate_symbolic_oracle_on_cases(cohorts["ood_fresh_topo_nav"])
    oracle_ood_rep = evaluate_symbolic_oracle_on_cases(cohorts["ood_repair_cases"])
    oracle_ood_k4 = evaluate_symbolic_oracle_on_cases(cohorts["ood_k4_cases"])
    # Canonical zstd-19 MDL of the exact symbolic Stagecraft solver + env code
    eng_bytes = (ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_engine_pinned.py").read_bytes()
    oracle_mdl = serialize_bytes_zstd19(eng_bytes)

    # 2. All neural models to evaluate on identical frozen held-out suites
    model_entries = [
        ("foundry_5m_stagecraft", CKPT_DIR / "foundry_5m_stagecraft" / f"step_{args.steps_5m:04d}_weights.pt"),
        ("blc_compact_2x_a0", CKPT_DIR / "blc_compact_2x" / "track_a0_zero_sgd_weights.pt"),
        ("blc_compact_2x", CKPT_DIR / "blc_compact_2x" / f"step_{args.cal_steps:04d}_weights.pt"),
        ("mag_uniform_2x", CKPT_DIR / "mag_uniform_2x" / f"step_{args.cal_steps:04d}_weights.pt"),
        ("scratch_2x", CKPT_DIR / "scratch_2x" / f"step_{args.steps_scratch:04d}_weights.pt"),
        ("blc_compact_4x_a0", CKPT_DIR / "blc_compact_4x" / "track_a0_zero_sgd_weights.pt"),
        ("blc_compact_4x", CKPT_DIR / "blc_compact_4x" / f"step_{args.cal_steps:04d}_weights.pt"),
        ("mag_uniform_4x", CKPT_DIR / "mag_uniform_4x" / f"step_{args.cal_steps:04d}_weights.pt"),
        ("scratch_4x", CKPT_DIR / "scratch_4x" / f"step_{args.steps_scratch:04d}_weights.pt"),
    ]

    eval_models: dict[str, Any] = {}
    base_params: int | None = None
    base_mdl_bytes: int | None = None

    for mid, ck_path in model_entries:
        assert ck_path.exists(), f"Missing checkpoint for {mid}: {ck_path}"
        model, ck = load_compact_trm_checkpoint(ck_path)
        model.eval()
        p_cnt = model.count_trainable_parameters()
        mdl = serialize_model_canonical_zstd19(model, model.spec.to_dict())
        if base_params is None:
            base_params = p_cnt
            base_mdl_bytes = mdl["mdl_zstd19_bytes"]
        z_p = round(base_params / max(1, p_cnt), 4)
        z_m = round(base_mdl_bytes / max(1, mdl["mdl_zstd19_bytes"]), 4)

        print(f"[EVAL] Evaluating {mid} (params={p_cnt:,}, Z_param={z_p}x, Z_MDL={z_m}x)...", flush=True)
        ro_seen = evaluate_closed_loop_rollouts(model, cohorts["holdout_seen_nav"], batch_size=16)
        ro_ood_topo = evaluate_closed_loop_rollouts(model, cohorts["ood_fresh_topo_nav"], batch_size=16)
        ro_ood_rep = evaluate_closed_loop_rollouts(model, cohorts["ood_repair_cases"], batch_size=16)
        ro_ood_k4 = evaluate_closed_loop_rollouts(model, cohorts["ood_k4_cases"], batch_size=16)
        tr_hold = evaluate_transition_panel(model, cohorts["holdout_panel"], batch_size=16)
        cf_res = evaluate_yz_causal_fidelity(model, cohorts["holdout_panel"], n_pairs=64, seed=7001)
        # True B=1 latency across widths W1..W4 on seen holdout (skip duplicate A0 latency to save time if desired, or measure all cleanly)
        lat_b1 = measure_b1_latency_by_width(model, cohorts["holdout_seen_nav"], puzzles_per_width=2)

        # Combined primary trajectory utility across seen + unseen topology + OOD repair (156 K=3 puzzles)
        all_k3_scores = (
            ro_seen["per_case_scores"] + ro_ood_topo["per_case_scores"] + ro_ood_rep["per_case_scores"]
        )
        all_k3_rate = round(sum(all_k3_scores) / max(1, len(all_k3_scores)), 5)
        cf_val = float(cf_res["causal_fidelity"])
        hv_param = hypervolume_3d([(all_k3_rate, cf_val, z_norm(z_p))])
        hv_mdl = hypervolume_3d([(all_k3_rate, cf_val, z_norm(z_m))])

        # Strip verbose per_case_records from main summary (keep per_case_scores for exact paired bootstrap)
        def _compact_ro(ro: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in ro.items() if k != "per_case_records"}

        eval_models[mid] = {
            "model_id": mid,
            "checkpoint_file": ck_path.name,
            "checkpoint_sha256": file_sha256(ck_path),
            "spec": model.spec.to_dict(),
            "trainable_params": p_cnt,
            "z_param": z_p,
            "z_mdl": z_m,
            "z_norm_param": round(z_norm(z_p), 5),
            "z_norm_mdl": round(z_norm(z_m), 5),
            "mdl": mdl,
            "combined_k3_trajectory_correctness": all_k3_rate,
            "combined_k3_scores": all_k3_scores,
            "holdout_seen_nav": _compact_ro(ro_seen),
            "ood_fresh_topology_automaton": _compact_ro(ro_ood_topo),
            "ood_repair": _compact_ro(ro_ood_rep),
            "ood_domain_k4": _compact_ro(ro_ood_k4),
            "holdout_transition_panel": tr_hold,
            "yz_causal_fidelity": cf_res,
            "b1_latency": lat_b1,
            "point_hv3d_param": hv_param,
            "point_hv3d_mdl": hv_mdl,
        }
        print(
            f"  -> {mid}: seen={ro_seen['full_trajectory_correctness']:.3f} "
            f"ood_topo={ro_ood_topo['full_trajectory_correctness']:.3f} "
            f"ood_rep={ro_ood_rep['full_trajectory_correctness']:.3f} "
            f"ood_k4={ro_ood_k4['full_trajectory_correctness']:.3f} "
            f"cf={cf_val:.3f} (z_margin={cf_res['z_causal_margin']:.3f}) "
            f"step_ms={lat_b1['overall_mean_step_ms']:.1f}ms",
            flush=True,
        )
        del model
        gc.collect()
        guard.check()

    # 3. Family 3D Z-axis hypervolumes across {2x, 4x} rungs (exact CB26 protocol)
    def _family_hv(ids: list[str], mode: str = "param") -> float:
        pts = []
        for mid in ids:
            e = eval_models[mid]
            zv = e["z_norm_param"] if mode == "param" else e["z_norm_mdl"]
            pts.append((e["combined_k3_trajectory_correctness"], e["yz_causal_fidelity"]["causal_fidelity"], zv))
        return hypervolume_3d(pts)

    family_frontiers = {
        "blc_specialist_compact_a1": {
            "members": ["blc_compact_2x", "blc_compact_4x"],
            "hv3d_param": _family_hv(["blc_compact_2x", "blc_compact_4x"], "param"),
            "hv3d_mdl": _family_hv(["blc_compact_2x", "blc_compact_4x"], "mdl"),
        },
        "mag_uniform_compact_a1": {
            "members": ["mag_uniform_2x", "mag_uniform_4x"],
            "hv3d_param": _family_hv(["mag_uniform_2x", "mag_uniform_4x"], "param"),
            "hv3d_mdl": _family_hv(["mag_uniform_2x", "mag_uniform_4x"], "mdl"),
        },
        "matched_scratch_trm": {
            "members": ["scratch_2x", "scratch_4x"],
            "hv3d_param": _family_hv(["scratch_2x", "scratch_4x"], "param"),
            "hv3d_mdl": _family_hv(["scratch_2x", "scratch_4x"], "mdl"),
        },
        "blc_specialist_zero_sgd_a0": {
            "members": ["blc_compact_2x_a0", "blc_compact_4x_a0"],
            "hv3d_param": _family_hv(["blc_compact_2x_a0", "blc_compact_4x_a0"], "param"),
            "hv3d_mdl": _family_hv(["blc_compact_2x_a0", "blc_compact_4x_a0"], "mdl"),
        },
    }

    # 4. Paired root-bootstrap & Holm-Bonferroni across preregistered key contrasts (156 K=3 roots)
    contrast_defs = [
        ("blc_2x_vs_scratch_2x", "blc_compact_2x", "scratch_2x"),
        ("blc_4x_vs_scratch_4x", "blc_compact_4x", "scratch_4x"),
        ("blc_2x_vs_mag_2x", "blc_compact_2x", "mag_uniform_2x"),
        ("blc_4x_vs_mag_4x", "blc_compact_4x", "mag_uniform_4x"),
        ("blc_2x_vs_5m_teacher", "blc_compact_2x", "foundry_5m_stagecraft"),
        ("blc_4x_vs_5m_teacher", "blc_compact_4x", "foundry_5m_stagecraft"),
        ("blc_2x_vs_scratch_2x_ood_repair", "blc_compact_2x", "scratch_2x"),
        ("blc_4x_vs_scratch_4x_ood_repair", "blc_compact_4x", "scratch_4x"),
    ]
    contrasts: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for cname, ma, mb in contrast_defs:
        if cname.endswith("_ood_repair"):
            sa = eval_models[ma]["ood_repair"]["per_case_scores"]
            sb = eval_models[mb]["ood_repair"]["per_case_scores"]
            scope = "ood_repair_48"
        else:
            sa = eval_models[ma]["combined_k3_scores"]
            sb = eval_models[mb]["combined_k3_scores"]
            scope = "combined_k3_156"
        bs = paired_root_bootstrap(sa, sb, n_boot=3000, seed=8001)
        raw_ps.append(bs["p_value"])
        contrasts.append({"contrast": cname, "scope": scope, "model_a": ma, "model_b": mb, **bs})

    adj_ps = holm_bonferroni(raw_ps)
    for c, p_adj in zip(contrasts, adj_ps):
        c["p_holm"] = p_adj
        c["significant_05"] = bool(p_adj < 0.05)

    # Strip per_case_scores from JSON receipt bloat? Keep them! 156 ints is tiny (~500 bytes) & reproducible!
    oracle_summary = {
        "evidence_class": "exact_symbolic_oracle_reference",
        "mdl": oracle_mdl,
        "z_mdl_vs_5m": round(base_mdl_bytes / max(1, oracle_mdl["mdl_zstd19_bytes"]), 2),
        "holdout_seen_nav": {k: v for k, v in oracle_seen.items() if k != "per_case_records"},
        "ood_fresh_topology_automaton": {k: v for k, v in oracle_ood_topo.items() if k != "per_case_records"},
        "ood_repair": {k: v for k, v in oracle_ood_rep.items() if k != "per_case_records"},
        "ood_domain_k4": {k: v for k, v in oracle_ood_k4.items() if k != "per_case_records"},
    }

    receipt = seal_receipt_sha256(
        {
            "study": "STAGECRAFT-TRM-COMPACT-01",
            "phase": "phase4_full_evaluation_and_zaxis_frontier",
            "upstream_pins": UPSTREAM_PINS,
            "cohort_summary": cohorts["cohort_summary"],
            "resource_final": guard.check(),
            "symbolic_oracle": oracle_summary,
            "models": eval_models,
            "family_3d_zaxis_frontiers": family_frontiers,
            "paired_contrasts_holm": contrasts,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase4_full_eval.json", receipt)
    print("[EVAL PHASE DONE] Saved receipts/phase4_full_eval.json", flush=True)
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description="STAGECRAFT-TRM-COMPACT-01 Campaign Orchestrator")
    p.add_argument("--phase", choices=["pilot", "train_5m", "compact", "scratch", "eval", "all"], default="pilot")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--pilot-steps", type=int, default=40)
    p.add_argument("--steps-5m", type=int, default=320)
    p.add_argument("--cal-steps", type=int, default=90)
    p.add_argument("--steps-scratch", type=int, default=320)
    p.add_argument("--microbatch", type=int, default=16)
    p.add_argument("--accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=9e-4)
    p.add_argument("--cal-lr", type=float, default=6e-4)
    args = p.parse_args()

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "pilot":
        run_pilot(args)
    elif args.phase == "train_5m":
        run_train_5m(args)
    elif args.phase == "compact":
        run_compact(args)
    elif args.phase == "scratch":
        run_scratch(args)
    elif args.phase == "eval":
        run_eval(args)
    elif args.phase == "all":
        run_train_5m(args)
        run_compact(args)
        run_scratch(args)
        run_eval(args)


if __name__ == "__main__":
    main()
