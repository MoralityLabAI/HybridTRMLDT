"""BLC-ADDENDUM: Serial Compaction vs Parallel MoL — Layer-Balanced BLC Allocation Study.

Reuses the 11 SHA-256-verified banked checkpoints from STAGECRAFT-TRM-COMPACT-01 (HybridTRMLDT #78 @ 0348398d)
and CB26 parallel-MoL findings (Compactification-Theory #347 @ fda0e736) to derive and test a
layer-balanced BLC capacity-allocation objective on serial 2-layer SharedRecursiveNet TRMs:

    max_{S: sum_l |S_l| = C_tot, |S_l| >= c_min}
        sum_l sum_{i in S_l} s_hat_{l,i}^BLC  +  beta * (C_tot / L) * sum_l log(|S_l| / (C_tot / L))

Compares at identical 2x (2,580,481 params) and 4x (1,290,465 params) budgets:
  1. Unrestricted greedy BLC (beta = 0, reused verbatim from 0348398d)
  2. Per-layer equal-floor BLC (beta = inf, 50/50 serial floor + within-layer BLC selection + U_blc)
  3. Concave log-barrier BLC (finite beta selected strictly on DEV + U_blc)
  4. Uniform magnitude pruning (reused verbatim from 0348398d)
  5. Matched-size scratch TRM (700 steps, reused verbatim from 0348398d)
  6. Exact symbolic Stagecraft oracle (preserved as the reference ceiling)

Strict scope: BLC capacity-allocation result (serial depth vs parallel expert capacity), NOT a NanCloud
routing result. 100% CPU-only FP32 (0 MiB GPU VRAM, <= 4 threads, < 5 GiB RSS cap, 0 sealed reads).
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

from experiments.stagecraft_trm_compact_01.run_stagecraft_trm_compact_01 import (
    build_all_cohorts,
)
from research_gym.stagecraft_trm_compact import UPSTREAM_PINS
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    allocate_layer_balanced_blc,
    compact_faithful_trm,
    compute_blc_specialist_profile,
    evaluate_yz_causal_fidelity,
    measure_serial_layer_plasticity,
)
from research_gym.stagecraft_trm_compact.trainer import (
    CurriculumStage,
    StrictCPUResourceGuard,
    atomic_save_checkpoint,
    atomic_write_json,
    file_sha256,
    load_compact_trm_checkpoint,
    train_stagecraft_trm_stream,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    TRAIN_BASE_STRUCTURES,
    SafeStagecraftKeyring,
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
LOG_PATH = EXP_DIR / "addendum.log"
PINNED_MANIFEST_PATH = (
    ROOT / "experiments" / "stagecraft_trm_compact_01" / "CHECKPOINT_MANIFEST.json"
)
PINNED_PHASE4_PATH = (
    ROOT / "experiments" / "stagecraft_trm_compact_01" / "receipts" / "phase4_full_eval.json"
)

ADDENDUM_PINS: dict[str, Any] = {
    "hybridtrmldt_0348398d": {
        "repo": "MoralityLabAI/HybridTRMLDT",
        "pr": 78,
        "commit": "0348398d30e31c008f2db2e4f993f1a6bc657781",
        "hf_checkpoints": "AlephFunk/stagecraft-trm-compact-01-checkpoints@f4f9ba6574a5ee110cc634a5a44556b719852ee4",
    },
    "compactification_theory_cb26": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "pr": 347,
        "commit": "fda0e736588d313abf81eb59094fe39170bb1c10",
    },
    **UPSTREAM_PINS,
}


def verify_banked_checkpoints(banked_dir: Path) -> dict[str, dict[str, Any]]:
    """Fail-closed SHA-256 verification of the 11 reused banked checkpoints from 0348398d."""
    manifest = json.loads(PINNED_MANIFEST_PATH.read_text(encoding="utf-8"))
    by_rel = {
        item["hf_path"].removeprefix("checkpoints/"): item
        for item in manifest["checkpoints"]
    }
    required = [
        "foundry_5m_stagecraft/step_0700_weights.pt",
        "blc_compact_2x/track_a0_zero_sgd_weights.pt",
        "blc_compact_2x/step_0100_weights.pt",
        "blc_compact_4x/track_a0_zero_sgd_weights.pt",
        "blc_compact_4x/step_0100_weights.pt",
        "mag_uniform_2x/track_a0_zero_sgd_weights.pt",
        "mag_uniform_2x/step_0100_weights.pt",
        "mag_uniform_4x/track_a0_zero_sgd_weights.pt",
        "mag_uniform_4x/step_0100_weights.pt",
        "scratch_2x/step_0700_weights.pt",
        "scratch_4x/step_0700_weights.pt",
    ]
    verified: dict[str, dict[str, Any]] = {}
    for rel in required:
        p = banked_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing required banked 0348398d checkpoint: {p}")
        got = file_sha256(p)
        exp = by_rel[rel]["sha256"]
        if got != exp:
            raise RuntimeError(f"SHA-256 mismatch for {rel}: got {got}, expected {exp}")
        verified[rel] = {
            "relative_path": rel,
            "sha256": got,
            "size_bytes": p.stat().st_size,
            "hf_blob_url": by_rel[rel]["blob_url"],
        }
    return verified


def load_or_compute_dev_blc_profile(
    teacher: CompactFaithfulTRM,
    dev_panel: list[Any],
    cache_path: Path,
) -> tuple[dict[str, Any], float]:
    """Compute (or load cached) DEV-only BLC specialist profile on banked 5M teacher."""
    if cache_path.is_file():
        prof = torch.load(cache_path, map_location="cpu", weights_only=False)
        return prof, 0.0
    t0 = time.perf_counter()
    prof = compute_blc_specialist_profile(teacher, dev_panel, batch_size=12, max_samples=168)
    wall = time.perf_counter() - t0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(prof, tmp)
    os.replace(tmp, cache_path)
    return prof, wall


def run_dev_beta_sweep(
    teacher: CompactFaithfulTRM,
    profile: dict[str, Any],
    cohorts: dict[str, Any],
) -> dict[str, Any]:
    """DEV-only sweep of the concave log-barrier parameter beta across {0.0, 0.25, 0.5, 1.0, 2.0, 4.0, inf}.

    Strictly zero holdout peeks: selects finite beta for `blc_log_barrier` using ONLY DEV zero-SGD
    accuracy/rollout and serial Layer-1 capacity floor criteria.
    """
    betas: list[float] = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, float("inf")]
    ffn_lists = [s.tolist() for s in profile["ffn_blc_scores"]]
    sweep_rows: dict[str, list[dict[str, Any]]] = {"2x": [], "4x": []}

    for label, ratio, total_heads, total_ffn in [
        ("2x", 2.0, 12, 1626),
        ("4x", 4.0, 8, 1157),
    ]:
        for b in betas:
            if b == 0.0:
                method = "blc_specialist"
                extra: dict[str, Any] = {}
            elif b == float("inf"):
                method = "blc_per_layer_floor"
                extra = {}
            else:
                method = "blc_log_barrier"
                extra = {"balance_beta": b, "floor_frac": 0.35}

            _h_kept, h_diag = allocate_layer_balanced_blc(
                profile["head_blc_scores"],
                total_keep=total_heads,
                beta=b,
                min_per_layer=2 if b == 0.0 else (total_heads // 2 if b == float("inf") else max(2, int(0.35 * total_heads))),
                floor_frac=0.5 if b == float("inf") else (None if b == 0.0 else 0.35),
            )
            _f_kept, f_diag = allocate_layer_balanced_blc(
                ffn_lists,
                total_keep=total_ffn,
                beta=b,
                min_per_layer=128 if b == 0.0 else (total_ffn // 2 if b == float("inf") else max(128, int(0.35 * total_ffn))),
                floor_frac=0.5 if b == float("inf") else (None if b == 0.0 else 0.35),
            )
            student, exc_meta = compact_faithful_trm(
                teacher,
                profile,
                target_ratio=ratio,
                method=method,
                name=f"dev_sweep_{label}_b{b}",
                **extra,
            )
            dev_tr = evaluate_transition_panel(student, cohorts["dev_panel"], batch_size=32)
            dev_ro = evaluate_closed_loop_rollouts(student, cohorts["dev_cases"], batch_size=32)
            plast = measure_serial_layer_plasticity(student, cohorts["dev_panel"], batch_size=24)
            row = {
                "beta": "inf" if b == float("inf") else b,
                "method": method,
                "params": exc_meta["compact_params"],
                "n_heads_per_layer": exc_meta["n_heads_per_layer"],
                "ffn_dims_per_layer": exc_meta["ffn_dims_per_layer"],
                "heads_blc_mass_frac": h_diag["blc_retained_mass_frac"],
                "ffn_blc_mass_frac": f_diag["blc_retained_mass_frac"],
                "heads_am_gm_imbalance": h_diag["am_gm_log_imbalance"],
                "ffn_am_gm_imbalance": f_diag["am_gm_log_imbalance"],
                "dev_a0_action_acc": dev_tr["action_acc"],
                "dev_a0_full26_exact": dev_tr["full_transition_20slot_exact"],
                "dev_a0_rollout_correct": dev_ro["full_trajectory_correctness"],
                "plasticity_a0": plast,
            }
            sweep_rows[label].append(row)
            print(
                f"  [DEV beta-sweep {label} beta={row['beta']}] heads={row['n_heads_per_layer']} "
                f"ffn={row['ffn_dims_per_layer']} | A0 dev_act={row['dev_a0_action_acc']:.3f} "
                f"dev_ro={row['dev_a0_rollout_correct']:.3f} | "
                f"grad_min/max={plast['grad_norm_min_over_max']:.3f} "
                f"rank_min/max={plast['activation_eff_rank_min_over_max']:.3f}",
                flush=True,
            )
            del student
            gc.collect()

    # Select finite beta strictly on DEV: require non-starved Layer 1 (min_layer_frac >= 0.40 on FFN
    # and >= 3/8 heads at 4x) and maximize mean(2x, 4x) DEV A0 rollout + 0.25 * DEV action_acc.
    finite_betas = [0.25, 0.5, 1.0, 2.0, 4.0]
    best_beta = 1.0
    best_score = -1.0
    for b in finite_betas:
        r2 = next(r for r in sweep_rows["2x"] if r["beta"] == b)
        r4 = next(r for r in sweep_rows["4x"] if r["beta"] == b)
        min_l1_ffn_4x = r4["ffn_dims_per_layer"][1] / float(sum(r4["ffn_dims_per_layer"]))
        min_l1_h_4x = r4["n_heads_per_layer"][1]
        # Must protect Layer 1 from severe starvation (distinct from greedy beta=0's [6,2] / 27% FFN!)
        if min_l1_ffn_4x < 0.40 or min_l1_h_4x < 3:
            continue
        score = 0.5 * (r2["dev_a0_rollout_correct"] + r4["dev_a0_rollout_correct"]) + 0.25 * 0.5 * (
            r2["dev_a0_action_acc"] + r4["dev_a0_action_acc"]
        )
        if score > best_score:
            best_score = score
            best_beta = b

    return {
        "schema": "blc_addendum.dev_beta_sweep.v1",
        "holdout_touched": False,
        "selected_finite_beta_dev_only": best_beta,
        "selection_criterion": (
            "Strict DEV-only selection among finite beta in {0.25,0.5,1.0,2.0,4.0} requiring "
            "4x Layer-1 FFN share >= 0.40 and Layer-1 heads >= 3, maximizing mean DEV A0 rollout + 0.25*act_acc."
        ),
        "sweep": sweep_rows,
    }


def load_cb26_parallel_mol_reference(cb26_receipt_path: Path | None) -> dict[str, Any]:
    """Extract verified CB26 (fda0e736) parallel-MoL summary metrics for serial-vs-parallel comparison."""
    if cb26_receipt_path is not None and cb26_receipt_path.is_file():
        raw = json.loads(cb26_receipt_path.read_text(encoding="utf-8"))
        doms: dict[str, Any] = {}
        for dom_name, drec in raw.get("domains", {}).items():
            pts = drec.get("holdout_points", [])

            def _find(m: str, z: str, _pts: list[dict[str, Any]] = pts) -> dict[str, Any] | None:
                return next((p for p in _pts if p.get("method") == m and p.get("z_rung_label") == z), None)
            doms[dom_name] = {
                "blc_a0_2x": (_find("blc_mol_decomp_a0", "2x") or {}).get("x_verified_utility"),
                "mag_a0_2x": (_find("pca_mag_prune_a0", "2x") or {}).get("x_verified_utility"),
                "blc_a1_2x": (_find("blc_mol_decomp_a1", "2x") or {}).get("x_verified_utility"),
                "intellect4_blc_a1_2x": (_find("intellect4_blc_mol_a1", "2x") or {}).get("x_verified_utility"),
                "uniform_a1_2x": (_find("uniform_tied_a1", "2x") or {}).get("x_verified_utility"),
                "blc_a1_4x": (_find("blc_mol_decomp_a1", "4x") or {}).get("x_verified_utility"),
                "intellect4_blc_a1_4x": (_find("intellect4_blc_mol_a1", "4x") or {}).get("x_verified_utility"),
                "uniform_a1_4x": (_find("uniform_tied_a1", "4x") or {}).get("x_verified_utility"),
                "scratch_4x": (_find("scratch_small_z", "4x") or {}).get("x_verified_utility"),
            }
        return {
            "source_commit": "fda0e736588d313abf81eb59094fe39170bb1c10",
            "receipt_sha256": file_sha256(cb26_receipt_path),
            "architecture_topology": "parallel_mixture_of_loops_4_untied_experts_plus_gru_manager",
            "serial_choke_point": False,
            "domains": doms,
        }
    return {
        "source_commit": "fda0e736588d313abf81eb59094fe39170bb1c10",
        "architecture_topology": "parallel_mixture_of_loops_4_untied_experts_plus_gru_manager",
        "serial_choke_point": False,
        "note": "cb26 receipt file not passed; using commit-pinned reference table from CB26 REPORT.md",
    }


def run_addendum(args: argparse.Namespace) -> None:
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_all_cohorts(kr)

    banked_dir: Path = args.banked_dir
    out_ckpt_dir: Path = args.work_dir / "checkpoints_addendum"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[BLC-ADDENDUM] Verifying all 11 banked 0348398d checkpoints (fail-closed SHA-256)...", flush=True)
    verified_bank = verify_banked_checkpoints(banked_dir)
    print(f"[BLC-ADDENDUM] Verified {len(verified_bank)}/11 banked checkpoints!", flush=True)

    teacher_path = banked_dir / "foundry_5m_stagecraft" / "step_0700_weights.pt"
    teacher, _ = load_compact_trm_checkpoint(teacher_path)
    teacher.eval()

    print("[BLC-ADDENDUM] Computing/loading DEV BLC profile on banked 5M teacher...", flush=True)
    profile, prof_wall = load_or_compute_dev_blc_profile(
        teacher, cohorts["dev_panel"], args.work_dir / "dev_blc_profile_0348398d.pt"
    )
    print(
        f"[BLC-ADDENDUM] DEV BLC profile ready (wall={prof_wall:.1f}s) | "
        f"dev_base_acc={profile['dev_base_action_acc']:.4f}",
        flush=True,
    )

    # Phase A: DEV-only beta sweep
    print("\n[BLC-ADDENDUM Phase A] Running DEV-only log-barrier beta sweep...", flush=True)
    sweep_rec = run_dev_beta_sweep(teacher, profile, cohorts)
    selected_beta = float(sweep_rec["selected_finite_beta_dev_only"])
    atomic_write_json(RECEIPTS_DIR / "phase_a_dev_beta_sweep.json", seal_receipt_sha256(sweep_rec))
    print(f"[BLC-ADDENDUM Phase A] Selected finite beta={selected_beta} strictly on DEV!", flush=True)

    # Phase B: Compact & run matched 100-step Track A1 calibration for the 4 new layer-balanced BLC variants
    cal_steps = int(args.cal_steps)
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

    # Use EXACT same root_base and seed convention per ratio as 0348398d (210_000 for 2x, 230_000 for 4x)!
    new_variants = [
        ("blc_floor_2x", 2.0, "blc_per_layer_floor", 210_000, {}),
        ("blc_floor_4x", 4.0, "blc_per_layer_floor", 230_000, {}),
        ("blc_balanced_obj_2x", 2.0, "blc_log_barrier", 210_000, {"balance_beta": selected_beta, "floor_frac": 0.35}),
        ("blc_balanced_obj_4x", 4.0, "blc_log_barrier", 230_000, {"balance_beta": selected_beta, "floor_frac": 0.35}),
    ]

    phase_b_variants: dict[str, Any] = {}
    for var_id, ratio, method, root_base, extra in new_variants:
        final_w_path = out_ckpt_dir / var_id / f"step_{cal_steps:04d}_weights.pt"
        a0_w_path = out_ckpt_dir / var_id / "track_a0_zero_sgd_weights.pt"

        print(f"\n[BLC-ADDENDUM Phase B] Deriving {var_id} ({method}, {ratio}x, extra={extra})...", flush=True)
        student, exc_meta = compact_faithful_trm(
            teacher, profile, target_ratio=ratio, method=method, name=var_id, **extra
        )
        # Verify exact parameter-count parity with 0348398d!
        expected_p = 2_580_481 if abs(ratio - 2.0) < 0.1 else 1_290_465
        assert exc_meta["compact_params"] == expected_p, (
            f"Parameter budget mismatch for {var_id}: {exc_meta['compact_params']} != {expected_p}"
        )

        a0_tr = evaluate_transition_panel(student, cohorts["dev_panel"], batch_size=32)
        a0_ro = evaluate_closed_loop_rollouts(student, cohorts["dev_cases"], batch_size=32)
        a0_plast = measure_serial_layer_plasticity(student, cohorts["dev_panel"], batch_size=24)
        a0_ckpt = atomic_save_checkpoint(
            a0_w_path,
            model=student,
            optimizer=None,
            step=0,
            stage_name="track_a0_zero_sgd",
            meta={
                "excision": exc_meta,
                "dev_action_acc": a0_tr["action_acc"],
                "dev_rollout": a0_ro["full_trajectory_correctness"],
                "plasticity_a0": a0_plast,
            },
            include_optimizer=False,
        )
        print(
            f"  [{var_id} A0] params={exc_meta['compact_params']:,} heads={exc_meta['n_heads_per_layer']} "
            f"ffn={exc_meta['ffn_dims_per_layer']} | dev_act={a0_tr['action_acc']:.3f} "
            f"dev_ro={a0_ro['full_trajectory_correctness']:.3f} | "
            f"L1/L0_grad={a0_plast['grad_norm_min_over_max']:.3f}",
            flush=True,
        )

        if final_w_path.is_file():
            print(f"  [{var_id}] Reusing completed Track A1 checkpoint {final_w_path}", flush=True)
            cal_model, ck_loaded = load_compact_trm_checkpoint(final_w_path)
            a1_plast = measure_serial_layer_plasticity(cal_model, cohorts["dev_panel"], batch_size=24)
            cal_res = {"reused_checkpoint": str(final_w_path), "step": ck_loaded["step"], "meta": ck_loaded.get("meta", {})}
            del cal_model
        else:
            cal_res = train_stagecraft_trm_stream(
                run_id=var_id,
                model=student,
                keyring=kr,
                curriculum=cal_curr,
                dev_panel=cohorts["dev_panel"],
                dev_rollout_cases=cohorts["dev_cases"],
                ckpt_dir=out_ckpt_dir,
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
            a1_plast = measure_serial_layer_plasticity(student, cohorts["dev_panel"], batch_size=24)

        phase_b_variants[var_id] = {
            "excision": exc_meta,
            "track_a0_zero_sgd": {
                "dev_action_acc": a0_tr["action_acc"],
                "dev_full26_exact": a0_tr["full_transition_20slot_exact"],
                "dev_rollout_correct": a0_ro["full_trajectory_correctness"],
                "dev_rollout_by_width": {k: v["hard_floor_rate"] for k, v in a0_ro["by_width"].items()},
                "plasticity_a0": a0_plast,
                "checkpoint": a0_ckpt,
            },
            "track_a1_calibrated": cal_res,
            "plasticity_a1": a1_plast,
        }
        del student
        gc.collect()

    phase_b_rec = seal_receipt_sha256(
        {
            "study": "BLC-ADDENDUM-SERIAL-VS-PARALLEL-01",
            "phase": "phase_b_layer_balanced_compaction_and_calibration",
            "upstream_pins": ADDENDUM_PINS,
            "selected_finite_beta_dev_only": selected_beta,
            "variants": phase_b_variants,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase_b_compaction_calibration.json", phase_b_rec)

    # Phase C: Full frozen held-out evaluation across ALL arms (reused 0348398d + new balanced BLC + oracle)
    print("\n[BLC-ADDENDUM Phase C] Full held-out evaluation across ALL arms + Symbolic Oracle...", flush=True)
    oracle_seen = evaluate_symbolic_oracle_on_cases(cohorts["holdout_seen_nav"])
    oracle_ood_topo = evaluate_symbolic_oracle_on_cases(cohorts["ood_fresh_topo_nav"])
    oracle_ood_rep = evaluate_symbolic_oracle_on_cases(cohorts["ood_repair_cases"])
    oracle_ood_k4 = evaluate_symbolic_oracle_on_cases(cohorts["ood_k4_cases"])
    eng_bytes = (ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_engine_pinned.py").read_bytes()
    oracle_mdl = serialize_bytes_zstd19(eng_bytes)

    all_entries: list[tuple[str, Path, str]] = [
        ("foundry_5m_stagecraft", banked_dir / "foundry_5m_stagecraft" / "step_0700_weights.pt", "0348398d_banked"),
        # 2x arms (all exact 2,580,481 params!)
        ("blc_unrestricted_2x_a0", banked_dir / "blc_compact_2x" / "track_a0_zero_sgd_weights.pt", "0348398d_banked"),
        ("blc_unrestricted_2x_a1", banked_dir / "blc_compact_2x" / "step_0100_weights.pt", "0348398d_banked"),
        ("blc_floor_2x_a0", out_ckpt_dir / "blc_floor_2x" / "track_a0_zero_sgd_weights.pt", "addendum_new"),
        ("blc_floor_2x_a1", out_ckpt_dir / "blc_floor_2x" / f"step_{cal_steps:04d}_weights.pt", "addendum_new"),
        ("blc_balanced_obj_2x_a0", out_ckpt_dir / "blc_balanced_obj_2x" / "track_a0_zero_sgd_weights.pt", "addendum_new"),
        ("blc_balanced_obj_2x_a1", out_ckpt_dir / "blc_balanced_obj_2x" / f"step_{cal_steps:04d}_weights.pt", "addendum_new"),
        ("mag_uniform_2x_a0", banked_dir / "mag_uniform_2x" / "track_a0_zero_sgd_weights.pt", "0348398d_banked"),
        ("mag_uniform_2x_a1", banked_dir / "mag_uniform_2x" / "step_0100_weights.pt", "0348398d_banked"),
        ("scratch_2x", banked_dir / "scratch_2x" / "step_0700_weights.pt", "0348398d_banked"),
        # 4x arms (all exact 1,290,465 params!)
        ("blc_unrestricted_4x_a0", banked_dir / "blc_compact_4x" / "track_a0_zero_sgd_weights.pt", "0348398d_banked"),
        ("blc_unrestricted_4x_a1", banked_dir / "blc_compact_4x" / "step_0100_weights.pt", "0348398d_banked"),
        ("blc_floor_4x_a0", out_ckpt_dir / "blc_floor_4x" / "track_a0_zero_sgd_weights.pt", "addendum_new"),
        ("blc_floor_4x_a1", out_ckpt_dir / "blc_floor_4x" / f"step_{cal_steps:04d}_weights.pt", "addendum_new"),
        ("blc_balanced_obj_4x_a0", out_ckpt_dir / "blc_balanced_obj_4x" / "track_a0_zero_sgd_weights.pt", "addendum_new"),
        ("blc_balanced_obj_4x_a1", out_ckpt_dir / "blc_balanced_obj_4x" / f"step_{cal_steps:04d}_weights.pt", "addendum_new"),
        ("mag_uniform_4x_a0", banked_dir / "mag_uniform_4x" / "track_a0_zero_sgd_weights.pt", "0348398d_banked"),
        ("mag_uniform_4x_a1", banked_dir / "mag_uniform_4x" / "step_0100_weights.pt", "0348398d_banked"),
        ("scratch_4x", banked_dir / "scratch_4x" / "step_0700_weights.pt", "0348398d_banked"),
    ]

    eval_models: dict[str, Any] = {}
    base_params: int | None = None
    base_mdl_bytes: int | None = None

    for mid, ck_path, origin_tag in all_entries:
        assert ck_path.exists(), f"Missing checkpoint {mid}: {ck_path}"
        model, _ = load_compact_trm_checkpoint(ck_path)
        model.eval()
        p_cnt = model.count_trainable_parameters()
        mdl = serialize_model_canonical_zstd19(model, model.spec.to_dict())
        if base_params is None:
            base_params = p_cnt
            base_mdl_bytes = mdl["mdl_zstd19_bytes"]
        z_p = round(base_params / max(1, p_cnt), 4)
        z_m = round(base_mdl_bytes / max(1, mdl["mdl_zstd19_bytes"]), 4)

        ro_seen = evaluate_closed_loop_rollouts(model, cohorts["holdout_seen_nav"], batch_size=16)
        ro_ood_topo = evaluate_closed_loop_rollouts(model, cohorts["ood_fresh_topo_nav"], batch_size=16)
        ro_ood_rep = evaluate_closed_loop_rollouts(model, cohorts["ood_repair_cases"], batch_size=16)
        ro_ood_k4 = evaluate_closed_loop_rollouts(model, cohorts["ood_k4_cases"], batch_size=16)
        tr_hold = evaluate_transition_panel(model, cohorts["holdout_panel"], batch_size=16)
        cf_res = evaluate_yz_causal_fidelity(model, cohorts["holdout_panel"], n_pairs=64, seed=7001)
        plast = measure_serial_layer_plasticity(model, cohorts["dev_panel"], batch_size=24)
        lat_b1 = measure_b1_latency_by_width(model, cohorts["holdout_seen_nav"], puzzles_per_width=2)

        all_k3_scores = (
            ro_seen["per_case_scores"] + ro_ood_topo["per_case_scores"] + ro_ood_rep["per_case_scores"]
        )
        all_k3_rate = round(sum(all_k3_scores) / max(1, len(all_k3_scores)), 5)
        cf_val = float(cf_res["causal_fidelity"])
        hv_param = hypervolume_3d([(all_k3_rate, cf_val, z_norm(z_p))])
        hv_mdl = hypervolume_3d([(all_k3_rate, cf_val, z_norm(z_m))])

        def _compact_ro(ro: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in ro.items() if k != "per_case_records"}

        eval_models[mid] = {
            "model_id": mid,
            "origin": origin_tag,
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
            "serial_layer_plasticity": plast,
            "b1_latency": lat_b1,
            "point_hv3d_param": hv_param,
            "point_hv3d_mdl": hv_mdl,
        }
        print(
            f"  [EVAL] {mid:24s} ({origin_tag:15s}) | P={p_cnt:,} | K3={all_k3_rate:.3f} "
            f"(seen={ro_seen['full_trajectory_correctness']:.3f}, topo={ro_ood_topo['full_trajectory_correctness']:.3f}, "
            f"rep={ro_ood_rep['full_trajectory_correctness']:.3f}, K4={ro_ood_k4['full_trajectory_correctness']:.3f}) "
            f"| cf={cf_val:.3f} | L1/L0_grad={plast['grad_norm_min_over_max']:.3f}",
            flush=True,
        )
        del model
        gc.collect()
        guard.check()

    # Family 3D Z-axis hypervolumes across {2x, 4x} rungs (separating Track A0 vs Track A1 vs Scratch!)
    def _family_hv(ids: list[str], mode: str = "param") -> float:
        pts = []
        for mid in ids:
            e = eval_models[mid]
            zv = e["z_norm_param"] if mode == "param" else e["z_norm_mdl"]
            pts.append((e["combined_k3_trajectory_correctness"], e["yz_causal_fidelity"]["causal_fidelity"], zv))
        return hypervolume_3d(pts)

    family_frontiers = {
        "blc_unrestricted_a0": {
            "tier": "TIER_A0_ZERO_SGD",
            "members": ["blc_unrestricted_2x_a0", "blc_unrestricted_4x_a0"],
            "hv3d_param": _family_hv(["blc_unrestricted_2x_a0", "blc_unrestricted_4x_a0"], "param"),
            "hv3d_mdl": _family_hv(["blc_unrestricted_2x_a0", "blc_unrestricted_4x_a0"], "mdl"),
        },
        "blc_per_layer_floor_a0": {
            "tier": "TIER_A0_ZERO_SGD",
            "members": ["blc_floor_2x_a0", "blc_floor_4x_a0"],
            "hv3d_param": _family_hv(["blc_floor_2x_a0", "blc_floor_4x_a0"], "param"),
            "hv3d_mdl": _family_hv(["blc_floor_2x_a0", "blc_floor_4x_a0"], "mdl"),
        },
        "blc_log_barrier_a0": {
            "tier": "TIER_A0_ZERO_SGD",
            "members": ["blc_balanced_obj_2x_a0", "blc_balanced_obj_4x_a0"],
            "hv3d_param": _family_hv(["blc_balanced_obj_2x_a0", "blc_balanced_obj_4x_a0"], "param"),
            "hv3d_mdl": _family_hv(["blc_balanced_obj_2x_a0", "blc_balanced_obj_4x_a0"], "mdl"),
        },
        "mag_uniform_a0": {
            "tier": "TIER_A0_ZERO_SGD",
            "members": ["mag_uniform_2x_a0", "mag_uniform_4x_a0"],
            "hv3d_param": _family_hv(["mag_uniform_2x_a0", "mag_uniform_4x_a0"], "param"),
            "hv3d_mdl": _family_hv(["mag_uniform_2x_a0", "mag_uniform_4x_a0"], "mdl"),
        },
        "blc_unrestricted_a1": {
            "tier": "TIER_A1_100STEP_CAL",
            "members": ["blc_unrestricted_2x_a1", "blc_unrestricted_4x_a1"],
            "hv3d_param": _family_hv(["blc_unrestricted_2x_a1", "blc_unrestricted_4x_a1"], "param"),
            "hv3d_mdl": _family_hv(["blc_unrestricted_2x_a1", "blc_unrestricted_4x_a1"], "mdl"),
        },
        "blc_per_layer_floor_a1": {
            "tier": "TIER_A1_100STEP_CAL",
            "members": ["blc_floor_2x_a1", "blc_floor_4x_a1"],
            "hv3d_param": _family_hv(["blc_floor_2x_a1", "blc_floor_4x_a1"], "param"),
            "hv3d_mdl": _family_hv(["blc_floor_2x_a1", "blc_floor_4x_a1"], "mdl"),
        },
        "blc_log_barrier_a1": {
            "tier": "TIER_A1_100STEP_CAL",
            "members": ["blc_balanced_obj_2x_a1", "blc_balanced_obj_4x_a1"],
            "hv3d_param": _family_hv(["blc_balanced_obj_2x_a1", "blc_balanced_obj_4x_a1"], "param"),
            "hv3d_mdl": _family_hv(["blc_balanced_obj_2x_a1", "blc_balanced_obj_4x_a1"], "mdl"),
        },
        "mag_uniform_a1": {
            "tier": "TIER_A1_100STEP_CAL",
            "members": ["mag_uniform_2x_a1", "mag_uniform_4x_a1"],
            "hv3d_param": _family_hv(["mag_uniform_2x_a1", "mag_uniform_4x_a1"], "param"),
            "hv3d_mdl": _family_hv(["mag_uniform_2x_a1", "mag_uniform_4x_a1"], "mdl"),
        },
        "matched_scratch_trm": {
            "tier": "TIER_C_SCRATCH_700STEP",
            "members": ["scratch_2x", "scratch_4x"],
            "hv3d_param": _family_hv(["scratch_2x", "scratch_4x"], "param"),
            "hv3d_mdl": _family_hv(["scratch_2x", "scratch_4x"], "mdl"),
        },
    }

    # Preregistered paired contrasts (Holm-Bonferroni adjusted across all 16 contrasts!)
    contrast_defs = [
        # Zero-SGD (A0) comparisons
        ("floor_2x_a0_vs_mag_2x_a0", "blc_floor_2x_a0", "mag_uniform_2x_a0", "combined_k3_156"),
        ("floor_4x_a0_vs_mag_4x_a0", "blc_floor_4x_a0", "mag_uniform_4x_a0", "combined_k3_156"),
        ("bal_obj_2x_a0_vs_mag_2x_a0", "blc_balanced_obj_2x_a0", "mag_uniform_2x_a0", "combined_k3_156"),
        ("bal_obj_4x_a0_vs_mag_4x_a0", "blc_balanced_obj_4x_a0", "mag_uniform_4x_a0", "combined_k3_156"),
        # Post-calibration (A1) vs Unrestricted BLC
        ("floor_2x_a1_vs_unres_2x_a1", "blc_floor_2x_a1", "blc_unrestricted_2x_a1", "combined_k3_156"),
        ("floor_4x_a1_vs_unres_4x_a1", "blc_floor_4x_a1", "blc_unrestricted_4x_a1", "combined_k3_156"),
        ("bal_obj_2x_a1_vs_unres_2x_a1", "blc_balanced_obj_2x_a1", "blc_unrestricted_2x_a1", "combined_k3_156"),
        ("bal_obj_4x_a1_vs_unres_4x_a1", "blc_balanced_obj_4x_a1", "blc_unrestricted_4x_a1", "combined_k3_156"),
        # Post-calibration (A1) vs Uniform Magnitude
        ("floor_2x_a1_vs_mag_2x_a1", "blc_floor_2x_a1", "mag_uniform_2x_a1", "combined_k3_156"),
        ("floor_4x_a1_vs_mag_4x_a1", "blc_floor_4x_a1", "mag_uniform_4x_a1", "combined_k3_156"),
        ("bal_obj_2x_a1_vs_mag_2x_a1", "blc_balanced_obj_2x_a1", "mag_uniform_2x_a1", "combined_k3_156"),
        ("bal_obj_4x_a1_vs_mag_4x_a1", "blc_balanced_obj_4x_a1", "mag_uniform_4x_a1", "combined_k3_156"),
        # Post-calibration (A1) vs Matched Scratch (700 steps)
        ("floor_2x_a1_vs_scratch_2x", "blc_floor_2x_a1", "scratch_2x", "combined_k3_156"),
        ("floor_4x_a1_vs_scratch_4x", "blc_floor_4x_a1", "scratch_4x", "combined_k3_156"),
        ("bal_obj_2x_a1_vs_scratch_2x", "blc_balanced_obj_2x_a1", "scratch_2x", "combined_k3_156"),
        ("bal_obj_4x_a1_vs_scratch_4x", "blc_balanced_obj_4x_a1", "scratch_4x", "combined_k3_156"),
    ]
    contrasts: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for cname, ma, mb, scope in contrast_defs:
        sa = eval_models[ma]["combined_k3_scores"]
        sb = eval_models[mb]["combined_k3_scores"]
        bs = paired_root_bootstrap(sa, sb, n_boot=3000, seed=9001)
        raw_ps.append(bs["p_value"])
        contrasts.append({"contrast": cname, "scope": scope, "model_a": ma, "model_b": mb, **bs})
    adj_ps = holm_bonferroni(raw_ps)
    for c, p_adj in zip(contrasts, adj_ps):
        c["p_holm"] = p_adj
        c["significant_05"] = bool(p_adj < 0.05)

    oracle_summary = {
        "evidence_class": "exact_symbolic_oracle_reference",
        "mdl": oracle_mdl,
        "z_mdl_vs_5m": round(base_mdl_bytes / max(1, oracle_mdl["mdl_zstd19_bytes"]), 2),
        "holdout_seen_nav": {k: v for k, v in oracle_seen.items() if k != "per_case_records"},
        "ood_fresh_topology_automaton": {k: v for k, v in oracle_ood_topo.items() if k != "per_case_records"},
        "ood_repair": {k: v for k, v in oracle_ood_rep.items() if k != "per_case_records"},
        "ood_domain_k4": {k: v for k, v in oracle_ood_k4.items() if k != "per_case_records"},
    }

    cb26_ref = load_cb26_parallel_mol_reference(args.cb26_receipt)

    full_rec = seal_receipt_sha256(
        {
            "study": "BLC-ADDENDUM-SERIAL-VS-PARALLEL-01",
            "scope_boundary": "BLC capacity-allocation result (serial depth vs parallel expert capacity); strictly distinct from NanCloud routing.",
            "upstream_pins": ADDENDUM_PINS,
            "verified_banked_0348398d_checkpoints": verified_bank,
            "selected_finite_beta_dev_only": selected_beta,
            "cohort_summary": cohorts["cohort_summary"],
            "resource_final": guard.check(),
            "symbolic_oracle": oracle_summary,
            "cb26_parallel_mol_reference": cb26_ref,
            "models": eval_models,
            "family_3d_zaxis_frontiers": family_frontiers,
            "paired_contrasts_holm": contrasts,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase_c_full_addendum_eval.json", full_rec)
    print("\n[BLC-ADDENDUM COMPLETE] Saved receipts/phase_c_full_addendum_eval.json", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="BLC-ADDENDUM: Serial Compaction vs Parallel MoL")
    p.add_argument("--banked-dir", type=Path, required=True, help="Directory holding verified 0348398d checkpoints.")
    p.add_argument("--work-dir", type=Path, required=True, help="External local scratch dir for addendum checkpoints.")
    p.add_argument("--cb26-receipt", type=Path, default=None, help="Path to CB26 cb26_mol_blc_zaxis_benchmark.json.")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cal-steps", type=int, default=100)
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--cal-lr", type=float, default=6e-4)
    args = p.parse_args()
    run_addendum(args)


if __name__ == "__main__":
    main()
