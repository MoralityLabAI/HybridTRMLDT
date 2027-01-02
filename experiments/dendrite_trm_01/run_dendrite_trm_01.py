"""DENDRITE-TRM-01 End-to-End Resumable Experiment Runner.

Phases:
  preflight         : CPU-only verification of checkpoint SHA-256, cohorts (0 overlap,
                      sealed_confirm_attempts=0), exact param/MDL/FLOP accounting for all 8 arms,
                      baseline reproduction on STAGECRAFT-TRM-COMPACT-01 (n=156) & fresh DENDRITE-TRM-01
                      (n=204 K=3 + 36 K=4) + zero-shot S=5/S=6 checks + 3-step smoke test.
  train_5m          : Matched-budget (65.0 TFLOPs) multi-seed (101, 202, 303) training across all
                      7 active arms with bit-identical cached batch streams per seed & full FLOP
                      billing (including all Arm 5 DEV validation probes, growth switches & restarts).
  eval_5m           : Fresh untouched held-out evaluation (204 K=3 + 36 K=4), retention vs residual
                      recovery slices, untouched counterfactual (y, z) survival, zstd-19 MDL, B=1
                      latency, root-cluster paired bootstrap CIs, Holm-Bonferroni p-values, Pareto
                      frontier, and preregistered Gate A & Gate B verdict.
  conditional_gates : Strictly gated on Gate A or Gate B PASS in phase2_eval_5m.json:
                      - If PASSED: runs compact shared-lineage mag_uniform_2x replication + BAE/BPD
                        causal visit localization (V0..V3) with dose-matched shams & Caterpillar reuse.
                      - If NOT PASSED: records honest negative gate receipt cleanly without tuning.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

# Apply safe CPU OpenMP policy before importing torch when running on CPU
if "--device" not in sys.argv or ("--device" in sys.argv and sys.argv[sys.argv.index("--device") + 1] == "cpu"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
import torch

from research_gym.dendrite_trm import (
    LICENSE_AUDIT,
    ComputeBudgetLedger,
    add_dendrite_stage_to_trm,
    count_model_parameters,
    estimate_forward_flops,
    estimate_train_step_flops,
    expand_trm_width_function_preserving,
    holm_bonferroni,
    make_extra_recurrence_trm,
    paired_root_cluster_bootstrap,
    pareto_frontier_indices,
    seal_receipt_sha256,
    serialize_model_canonical_zstd19,
    verify_no_proprietary_imports,
    verify_shared_recursive_weights,
    wrap_trm_with_dendrites,
    wrap_trm_with_lora,
)
from research_gym.dendrite_trm.causal_localization import localize_dendritic_causal_visits
from research_gym.dendrite_trm.device_eval import (
    evaluate_closed_loop_rollouts_device,
    evaluate_transition_panel_device,
    evaluate_yz_causal_fidelity_device,
    measure_b1_step_latency_ms,
)
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    CompactTRMSpec,
    compute_stagecraft_trm_loss,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    HELD_OUT_OOD_STRUCTURE,
    ROOT_BANDS,
    SEQ_LEN,
    TRAIN_BASE_STRUCTURES,
    EvalPuzzleCase,
    SafeStagecraftKeyring,
    StreamingStagecraftBatcher,
    build_eval_suite,
    build_transition_panel,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
LOCAL_WORK_DIR = EXP_DIR / "checkpoints_local"  # strictly gitignored!
PREREG_PATH = EXP_DIR / "PREREGISTRATION.json"

ALL_ARMS = [
    "frozen_base",
    "continued_adamw",
    "matched_budget_lora",
    "frozen_base_dendritic",
    "conventional_width_growth",
    "fixed_capacity_dendritic",
    "progressive_open_dendritic",
    "extra_recurrence_matched_flops",
]

TRAINED_ARMS = [a for a in ALL_ARMS if a != "frozen_base"]


def atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=float)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_stagecraft_checkpoint(rel_subpath: str, expected_sha256: str) -> Path:
    """Resolve pinned Stagecraft checkpoint from local sibling cache or HF cache without hardcoding user paths in receipts."""
    sibling_cache = (
        ROOT.parent
        / "HybridTRMLDT-stagecraft-trm-compact-01"
        / "experiments"
        / "stagecraft_trm_compact_01"
        / "checkpoints_local"
        / rel_subpath
    )
    local_in_repo = ROOT / "experiments" / "stagecraft_trm_compact_01" / "checkpoints_local" / rel_subpath
    for p in (sibling_cache, local_in_repo):
        if p.exists():
            got = file_sha256(p)
            if got != expected_sha256:
                raise RuntimeError(f"SHA-256 mismatch on {p.name}: got {got}, expected {expected_sha256}")
            return p
    # Fallback: download from pinned HF commit into LOCAL_WORK_DIR/hf_cache
    import urllib.request

    dest = LOCAL_WORK_DIR / "hf_cache" / rel_subpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = (
        "https://huggingface.co/AlephFunk/stagecraft-trm-compact-01-checkpoints/resolve/"
        f"f4f9ba6574a5ee110cc634a5a44556b719852ee4/checkpoints/{rel_subpath}"
    )
    urllib.request.urlretrieve(url, dest)
    got = file_sha256(dest)
    if got != expected_sha256:
        raise RuntimeError(f"Downloaded SHA-256 mismatch on {rel_subpath}: got {got}, expected {expected_sha256}")
    return dest


def load_base_checkpoint(ckpt_path: Path) -> tuple[CompactFaithfulTRM, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = CompactTRMSpec.from_dict(ckpt["spec"])
    model = CompactFaithfulTRM(spec)
    model.load_state_dict(ckpt["model_state_dict"])
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model, ckpt


def build_dendrite_cohorts(keyring: SafeStagecraftKeyring) -> dict[str, Any]:
    """Build strictly disjoint DEV, Baseline-Repro, and Fresh-Untouched Held-Out suites."""
    # 1. Original DEV (root 500_000, 24 cases) — matches STAGECRAFT-TRM-COMPACT-01 verbatim
    dev_cases = build_eval_suite(
        keyring,
        cohort="dev_seen",
        root_start=ROOT_BANDS["dev"][0],
        structures=TRAIN_BASE_STRUCTURES,
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )  # 24 puzzles
    dev_panel = build_transition_panel(dev_cases, max_samples_per_case=10, seed=5001)

    # 2. Original STAGECRAFT-TRM-COMPACT-01 Held-Out suite (for exact baseline parity audit!)
    repro_seen_nav = build_eval_suite(
        keyring,
        cohort="holdout_seen_nav",
        root_start=ROOT_BANDS["holdout"][0],
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=2,
        K=3,
    )  # 72
    repro_ood_topo = build_eval_suite(
        keyring,
        cohort="ood_topology_automaton",
        root_start=ROOT_BANDS["ood"][0],
        structures=(HELD_OUT_OOD_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=3,
        K=3,
    )  # 36
    repro_ood_repair = build_eval_suite(
        keyring,
        cohort="ood_repair",
        root_start=ROOT_BANDS["ood"][0] + 10_000,
        structures=(TRAIN_BASE_STRUCTURES[0], CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3, 4),
        modes=("repair_ok", "repair_unsat"),
        n_per_cell=2,
        K=3,
    )  # 48
    repro_ood_k4 = build_eval_suite(
        keyring,
        cohort="ood_domain_K4",
        root_start=ROOT_BANDS["ood"][0] + 20_000,
        structures=(TRAIN_BASE_STRUCTURES[0], HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=2,
        K=4,
    )  # 36

    # 3. Strictly Fresh Untouched DENDRITE-TRM-01 Confirmation Suite (brand-new root bands!)
    fresh_seen_nav = build_eval_suite(
        keyring,
        cohort="fresh_seen_nav",
        root_start=650_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=3,
        K=3,
    )  # 4*3*3*3 = 108 puzzles
    fresh_ood_auto = build_eval_suite(
        keyring,
        cohort="fresh_ood_automaton",
        root_start=750_000,
        structures=(HELD_OUT_OOD_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=4,
        K=3,
    )  # 4*1*3*4 = 48 puzzles
    fresh_ood_repair = build_eval_suite(
        keyring,
        cohort="fresh_ood_repair",
        root_start=760_000,
        structures=(TRAIN_BASE_STRUCTURES[0], CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3, 4),
        modes=("repair_ok", "repair_unsat"),
        n_per_cell=2,
        K=3,
    )  # 4*3*2*2 = 48 puzzles
    fresh_ood_k4 = build_eval_suite(
        keyring,
        cohort="fresh_ood_k4",
        root_start=770_000,
        structures=(TRAIN_BASE_STRUCTURES[0], HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=2,
        K=4,
    )  # 3*2*3*2 = 36 puzzles

    fresh_k3_all = fresh_seen_nav + fresh_ood_auto + fresh_ood_repair  # 204 puzzles
    fresh_panel = build_transition_panel(
        fresh_seen_nav[:48] + fresh_ood_auto[:24] + fresh_ood_repair[:24],
        max_samples_per_case=6,
        seed=8801,
    )

    # Zero-leakage fingerprint & root audit across DEV vs Repro vs Fresh
    dev_fps = {c.fingerprint for c in dev_cases}
    repro_fps = {c.fingerprint for c in (repro_seen_nav + repro_ood_topo + repro_ood_repair + repro_ood_k4)}
    fresh_fps = {c.fingerprint for c in (fresh_k3_all + fresh_ood_k4)}
    assert len(dev_fps & fresh_fps) == 0, "DEV/FRESH fingerprint overlap!"
    assert len(dev_fps & repro_fps) == 0, "DEV/REPRO fingerprint overlap!"
    assert len(repro_fps & fresh_fps) == 0, "REPRO/FRESH fingerprint overlap!"
    assert keyring.sealed_confirm_attempts == 0, "Sealed confirm was accessed!"

    return {
        "dev_cases": dev_cases,
        "dev_panel": dev_panel,
        "repro_seen_nav": repro_seen_nav,
        "repro_ood_topo": repro_ood_topo,
        "repro_ood_repair": repro_ood_repair,
        "repro_ood_k4": repro_ood_k4,
        "fresh_seen_nav": fresh_seen_nav,
        "fresh_ood_auto": fresh_ood_auto,
        "fresh_ood_repair": fresh_ood_repair,
        "fresh_ood_k4": fresh_ood_k4,
        "fresh_k3_all": fresh_k3_all,
        "fresh_panel": fresh_panel,
        "summary": {
            "dev_cases": len(dev_cases),
            "dev_panel_transitions": len(dev_panel),
            "repro_k3_cases": len(repro_seen_nav) + len(repro_ood_topo) + len(repro_ood_repair),
            "repro_k4_cases": len(repro_ood_k4),
            "fresh_seen_nav_cases": len(fresh_seen_nav),
            "fresh_ood_automaton_cases": len(fresh_ood_auto),
            "fresh_ood_repair_cases": len(fresh_ood_repair),
            "fresh_k3_primary_cases": len(fresh_k3_all),
            "fresh_ood_k4_cases": len(fresh_ood_k4),
            "fresh_panel_transitions": len(fresh_panel),
            "dev_fresh_fingerprint_overlap": 0,
            "repro_fresh_fingerprint_overlap": 0,
            "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
        },
    }


def build_arm_model(
    arm: str,
    base_model: CompactFaithfulTRM,
    *,
    seed: int,
    dendrite_rank: int = 16,
    max_dendrites: int = 3,
    lora_rank: int = 51,
    width_extra_ffn: int = 98,
    extra_supervision_steps: int = 5,
) -> CompactFaithfulTRM:
    """Instantiate an exact experimental arm starting from `base_model`."""
    if arm == "frozen_base":
        m = copy.deepcopy(base_model)
        m.answer_net = m.net
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    if arm == "continued_adamw":
        m = copy.deepcopy(base_model)
        m.answer_net = m.net
        for p in m.parameters():
            p.requires_grad_(True)
        return m
    if arm == "matched_budget_lora":
        return wrap_trm_with_lora(base_model, rank=lora_rank, alpha=float(lora_rank), freeze_base=True, seed=seed)
    if arm == "frozen_base_dendritic":
        return wrap_trm_with_dendrites(
            base_model,
            rank=dendrite_rank,
            max_dendrites=max_dendrites,
            initial_dendrites=max_dendrites,
            activation="sigmoid",
            init_std=0.01,
            freeze_base=True,
            seed=seed,
        )
    if arm == "conventional_width_growth":
        return expand_trm_width_function_preserving(base_model, extra_ffn_per_layer=width_extra_ffn, seed=seed)
    if arm == "fixed_capacity_dendritic":
        return wrap_trm_with_dendrites(
            base_model,
            rank=dendrite_rank,
            max_dendrites=max_dendrites,
            initial_dendrites=max_dendrites,
            activation="sigmoid",
            init_std=0.01,
            freeze_base=False,
            seed=seed,
        )
    if arm == "progressive_open_dendritic":
        return wrap_trm_with_dendrites(
            base_model,
            rank=dendrite_rank,
            max_dendrites=max_dendrites,
            initial_dendrites=0,
            activation="sigmoid",
            init_std=0.01,
            freeze_base=False,
            seed=seed,
        )
    if arm == "extra_recurrence_matched_flops":
        return make_extra_recurrence_trm(base_model, supervision_steps=extra_supervision_steps)
    raise ValueError(f"Unknown arm: {arm!r}")


def get_or_generate_deterministic_stream(
    keyring: SafeStagecraftKeyring,
    *,
    seed: int,
    start_root_index: int,
    num_batches: int,
    batch_size: int = 16,
    cache_tag: str = "5m",
) -> list[dict[str, torch.Tensor]]:
    """Pre-generate & cache exact deterministic Stagecraft training batch stream for a seed.

    Guarantees that EVERY compared arm on the same seed sees BIT-IDENTICAL training roots
    and BIT-IDENTICAL minibatch presentation order (zero sampling drift, zero CPU bottleneck).
    """
    cache_path = LOCAL_WORK_DIR / "batch_streams" / f"stream_{cache_tag}_seed{seed}_root{start_root_index}_n{num_batches}_b{batch_size}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        return payload["batches"]

    batcher = StreamingStagecraftBatcher(keyring, seed=seed, K=3, start_root_index=start_root_index)
    # Match Stage 4 continuation distribution (W1-W4 across seen topologies; automaton_promptbook strictly unseen!)
    widths = (1, 2, 3, 4)
    width_weights = (0.18, 0.22, 0.32, 0.28)
    structures = TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,)
    action_mix = (0.68, 0.14, 0.09, 0.09)

    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(num_batches):
        b = batcher.next_batch(
            batch_size,
            widths=widths,
            width_weights=width_weights,
            structures=structures,
            refill_puzzles=4,
            action_mix=action_mix,
        )
        # Compact integer storage for tiny disk footprint
        batches.append(
            {
                "input_ids": b["input_ids"].to(dtype=torch.int16),
                "target_ids": b["target_ids"].to(dtype=torch.int16),
                "task_ids": b["task_ids"].to(dtype=torch.int16),
                "loss_mask": b["loss_mask"].to(dtype=torch.float32),
            }
        )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "seed": seed,
            "start_root_index": start_root_index,
            "end_root_index": batcher.next_root,
            "puzzles_generated": batcher.puzzles_generated,
            "transitions_generated": batcher.transitions_generated,
            "batches": batches,
        },
        tmp,
    )
    os.replace(tmp, cache_path)
    return batches


def _lr_cosine_by_flops(
    cum_flops: int,
    budget_flops: int,
    base_lr: float,
    *,
    warmup_frac: float = 0.06,
    min_ratio: float = 0.10,
    steps_since_restart: int | None = None,
    restart_warmup_steps: int = 6,
) -> float:
    frac = min(1.0, max(0.0, float(cum_flops) / max(1.0, float(budget_flops))))
    if frac < warmup_frac:
        lr = base_lr * (frac / max(1e-6, warmup_frac))
    else:
        prog = (frac - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = base_lr * (min_ratio + (1.0 - min_ratio) * cosine)
    if steps_since_restart is not None and steps_since_restart < restart_warmup_steps:
        lr *= float(steps_since_restart + 1) / float(restart_warmup_steps)
    return float(max(base_lr * 0.05, lr))


def train_single_arm_equal_budget(
    *,
    arm: str,
    seed: int,
    base_model: CompactFaithfulTRM,
    batches: list[dict[str, torch.Tensor]],
    dev_cases: list[EvalPuzzleCase],
    dev_panel: list[Any],
    dev_base_solved_mask: list[int],
    budget_flops: int,
    device: torch.device,
    lr_full: float,
    lr_adapter: float,
    weight_decay: float,
    grad_clip: float,
    halting_loss_weight: float,
    ckpt_out_path: Path,
    dendrite_rank: int = 16,
    lora_rank: int = 51,
    width_extra_ffn: int = 98,
    prog_val_interval: int = 24,
    prog_plateau_min_delta: float = 0.015,
    max_dendrites: int = 3,
    log_interval_tflops: float = 13.0,
) -> dict[str, Any]:
    """Train one (arm, seed) strictly up to `budget_flops` with honest FLOP billing & learning curves."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_arm_model(
        arm,
        base_model,
        seed=seed,
        dendrite_rank=dendrite_rank,
        max_dendrites=max_dendrites,
        lora_rank=lora_rank,
        width_extra_ffn=width_extra_ffn,
        extra_supervision_steps=base_model.spec.supervision_steps + 1,
    ).to(device)
    verify_shared_recursive_weights(model)

    is_frozen_adapter = arm in ("matched_budget_lora", "frozen_base_dendritic")
    base_lr = lr_adapter if is_frozen_adapter else lr_full
    ledger = ComputeBudgetLedger(budget_flops=budget_flops)

    def _make_opt() -> torch.optim.Optimizer:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=base_lr, weight_decay=weight_decay)

    optimizer = _make_opt()
    learning_curve: list[dict[str, Any]] = []

    def _dev_eval_metrics(bill_to_algorithm: bool, note: str = "") -> dict[str, Any]:
        # Rollout on DEV cases (StagecraftOracle.verify exact solve rate!)
        ro = evaluate_closed_loop_rollouts_device(
            model,
            dev_cases,
            device=device,
            max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200},
            batch_size=32,
        )
        tr = evaluate_transition_panel_device(model, dev_panel, device=device, batch_size=32)
        eval_flops = ro["executed_flops"] + tr["executed_flops"]
        eval_wall = ro["wall_seconds"] + tr["wall_seconds"]
        if bill_to_algorithm:
            ledger.charge_algorithm_val(eval_flops, eval_wall, note=note)
        else:
            ledger.record_diagnostic_logging(eval_flops)

        scores = ro["per_case_scores"]
        ret_hits = [s for s, m in zip(scores, dev_base_solved_mask) if m == 1]
        rec_hits = [s for s, m in zip(scores, dev_base_solved_mask) if m == 0]
        dev_ret = float(np.mean(ret_hits)) if ret_hits else 1.0
        dev_rec = float(np.mean(rec_hits)) if rec_hits else 0.0
        # Composite trigger metric heavily dominated (80%) by executable exact rollout solve rate
        trigger_score = 0.80 * ro["full_trajectory_correctness"] + 0.20 * tr["full_transition_26slot_exact"]
        return {
            "step": ledger.train_steps,
            "cum_billed_tflops": round(ledger.total_billed_flops / 1e12, 4),
            "dev_exact_solve": ro["full_trajectory_correctness"],
            "dev_retention": round(dev_ret, 5),
            "dev_residual_recovery": round(dev_rec, 5),
            "dev_action_acc": tr["action_acc"],
            "dev_26slot_exact": tr["full_transition_26slot_exact"],
            "dev_trigger_score": round(trigger_score, 5),
            "active_dendrites": count_model_parameters(model)["active_dendrites_per_wrapped_layer"],
            "unique_params": count_model_parameters(model)["unique_params"],
        }

    # Initial point (step 0)
    if arm == "progressive_open_dendritic":
        # Arm 5 uses step-0 DEV probe to initialize its validation tracker -> BILLED to algorithm budget!
        init_pt = _dev_eval_metrics(bill_to_algorithm=True, note="init_stage0_baseline")
        best_stage_score = init_pt["dev_trigger_score"]
        steps_in_stage = 0
        steps_since_restart: int | None = None
        stages_grown = 0
        no_improve_checks = 0
    else:
        init_pt = _dev_eval_metrics(bill_to_algorithm=False, note="diag_step0")
        best_stage_score = 0.0
        steps_in_stage = 0
        steps_since_restart = None
        stages_grown = 0
        no_improve_checks = 0

    learning_curve.append(init_pt)
    next_diag_tflops = log_interval_tflops

    batch_idx = 0
    running_loss = 0.0
    loss_cnt = 0

    while True:
        step_flop_info = estimate_train_step_flops(model, batch_size=batches[0]["input_ids"].shape[0], seq_len=SEQ_LEN)
        step_flops = step_flop_info["train_step_total_flops"]
        if not ledger.can_afford(step_flops):
            break

        raw_b = batches[batch_idx % len(batches)]
        batch_idx += 1
        batch = {
            "input_ids": raw_b["input_ids"].to(device=device, dtype=torch.long),
            "target_ids": raw_b["target_ids"].to(device=device, dtype=torch.long),
            "task_ids": raw_b["task_ids"].to(device=device, dtype=torch.long),
            "loss_mask": raw_b["loss_mask"].to(device=device, dtype=torch.float32),
        }

        cur_lr = _lr_cosine_by_flops(
            ledger.total_billed_flops,
            budget_flops,
            base_lr,
            steps_since_restart=steps_since_restart,
        )
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["input_ids"], task_ids=batch["task_ids"])
        loss, _ = compute_stagecraft_trm_loss(out, batch, halting_loss_weight=halting_loss_weight)
        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], grad_clip)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        ledger.charge_train_step(step_flops, dt)
        running_loss += float(loss.detach().item())
        loss_cnt += 1
        steps_in_stage += 1
        if steps_since_restart is not None:
            steps_since_restart += 1

        # Arm 5: Open validation-triggered progressive dendritic growth (EVERY probe & transition billed!)
        if (
            arm == "progressive_open_dendritic"
            and stages_grown < max_dendrites
            and steps_in_stage >= prog_val_interval
        ):
            # Only probe if we can afford a probe + at least 8 steps of training afterwards
            est_probe_flops = estimate_forward_flops(model, len(dev_panel), SEQ_LEN)["forward_total_flops"] + (
                estimate_forward_flops(model, len(dev_cases) * 14, SEQ_LEN)["forward_total_flops"]
            )
            if ledger.remaining_flops > est_probe_flops + 8 * step_flops:
                pt = _dev_eval_metrics(bill_to_algorithm=True, note=f"stage{stages_grown}_val_probe")
                pt["train_loss"] = round(running_loss / max(1, loss_cnt), 5)
                learning_curve.append(pt)
                running_loss = 0.0
                loss_cnt = 0

                improved = pt["dev_trigger_score"] > (best_stage_score + prog_plateau_min_delta)
                if improved:
                    best_stage_score = pt["dev_trigger_score"]
                    no_improve_checks = 0
                else:
                    no_improve_checks += 1

                # Open PAI plateau switch (or stage-cap progression so dendrites are actually tested under finite budget)
                should_grow = (not improved) or (steps_in_stage >= prog_val_interval * 2)
                if should_grow and stages_grown < max_dendrites:
                    t_g0 = time.perf_counter()
                    grow_info = add_dendrite_stage_to_trm(
                        model, seed=seed * 100 + stages_grown + 1, freeze_prior_dendrites=False
                    )
                    # Clean optimizer reset upon dendritic restructuring (per Apache-2.0 PerforatedAI protocol)
                    optimizer = _make_opt()
                    dt_g = time.perf_counter() - t_g0
                    # Bill initialization + optimizer state reset work explicitly (~20 ops/param)
                    trans_flops = int(20 * count_model_parameters(model)["trainable_params"])
                    stages_grown += 1
                    ledger.charge_growth_transition(
                        trans_flops,
                        dt_g,
                        stage_after=stages_grown,
                        params_added=grow_info["params_added"],
                    )
                    steps_in_stage = 0
                    steps_since_restart = 0
                    no_improve_checks = 0
                    best_stage_score = max(best_stage_score, pt["dev_trigger_score"])
            continue

        # Offline diagnostic learning-curve point for non-progressive arms (excluded from training decisions)
        cum_tflops = ledger.total_billed_flops / 1e12
        if arm != "progressive_open_dendritic" and cum_tflops >= next_diag_tflops:
            pt = _dev_eval_metrics(bill_to_algorithm=False, note=f"diag_{cum_tflops:.1f}TF")
            pt["train_loss"] = round(running_loss / max(1, loss_cnt), 5)
            learning_curve.append(pt)
            running_loss = 0.0
            loss_cnt = 0
            next_diag_tflops += log_interval_tflops

    # Final diagnostic curve point
    final_pt = _dev_eval_metrics(bill_to_algorithm=False, note="diag_final")
    final_pt["train_loss"] = round(running_loss / max(1, loss_cnt), 5) if loss_cnt > 0 else None
    learning_curve.append(final_pt)

    # Save weights locally (gitignored) for clean evaluation / conditional causal localization
    ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ck = ckpt_out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "spec": model.spec.to_dict(),
            "active_dendrites": count_model_parameters(model)["active_dendrites_per_wrapped_layer"],
            "dendrite_rank": dendrite_rank,
            "lora_rank": lora_rank,
            "width_extra_ffn": width_extra_ffn,
            "state_dict": {k: v.detach().cpu().to(dtype=torch.float32) for k, v in model.state_dict().items()},
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_out_path)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)
    param_info = count_model_parameters(model)

    del model, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "seed": seed,
        "params": param_info,
        "budget_ledger": ledger.to_dict(),
        "learning_curve": learning_curve,
        "final_dev": final_pt,
        "peak_vram_mib": peak_vram_mib,
        "rss_mib": rss_mib,
        "checkpoint_rel": ckpt_out_path.name,
    }


def load_arm_checkpoint(ckpt_path: Path, base_model: CompactFaithfulTRM) -> CompactFaithfulTRM:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = saved["arm"]
    seed = int(saved["seed"])
    model = build_arm_model(
        arm,
        base_model,
        seed=seed,
        dendrite_rank=int(saved.get("dendrite_rank", 16)),
        max_dendrites=3,
        lora_rank=int(saved.get("lora_rank", 51)),
        width_extra_ffn=int(saved.get("width_extra_ffn", 98)),
        extra_supervision_steps=int(saved["spec"]["supervision_steps"]),
    )
    # For progressive_open_dendritic, add the exact number of branches saved before loading state_dict
    if arm == "progressive_open_dendritic":
        k_saved = int(saved.get("active_dendrites", 0))
        for i in range(k_saved):
            add_dendrite_stage_to_trm(model, seed=seed * 100 + i + 1)
    model.load_state_dict(saved["state_dict"])
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


# ---------------------------------------------------------------------------
# Phase 0: CPU Preflight (Accounting, Baseline Parity, Zero-Shot S=5/6, Smoke)
# ---------------------------------------------------------------------------
def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    license_check = verify_no_proprietary_imports()
    device = torch.device("cpu")
    torch.set_num_threads(1)

    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["primary_checkpoint"],
        prereg["base_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    base_5m.eval()

    kr = SafeStagecraftKeyring()
    cohorts = build_dendrite_cohorts(kr)

    # 1. Exact Param, MDL zstd-19, & FLOP inventory across ALL 8 arms
    print("[PREFLIGHT] Step 0/4: Exact parameter, zstd-19 MDL & FLOP inventory across all 8 arms...", flush=True)
    t_inv0 = time.perf_counter()
    arm_inventory: dict[str, Any] = {}
    base_mdl = serialize_model_canonical_zstd19(base_5m, {"arm": "frozen_base", **base_5m.spec.to_dict()})
    print(f"  -> base zstd-19 MDL = {base_mdl['mdl_zstd19_mib']:.4f} MiB ({time.perf_counter()-t_inv0:.1f}s)", flush=True)
    for arm in ALL_ARMS:
        m = build_arm_model(arm, base_5m, seed=101)
        if arm == "progressive_open_dendritic":
            # Inventory both initial (k=0) and full-capacity (k=3)
            p_init = count_model_parameters(m)
            f_init = estimate_train_step_flops(m, batch_size=16, seq_len=SEQ_LEN)
            for st in range(3):
                add_dendrite_stage_to_trm(m, seed=10100 + st)
            p_full = count_model_parameters(m)
            f_full = estimate_train_step_flops(m, batch_size=16, seq_len=SEQ_LEN)
            mdl = serialize_model_canonical_zstd19(m, {"arm": arm, **m.spec.to_dict()})
            arm_inventory[arm] = {
                "params_initial": p_init,
                "params_final_k3": p_full,
                "mdl_final_k3": mdl,
                "fwd_flops_b1_k3": estimate_forward_flops(m, 1, SEQ_LEN)["forward_total_flops"],
                "train_step_flops_b16_k0": f_init["train_step_total_flops"],
                "train_step_flops_b16_k3": f_full["train_step_total_flops"],
            }
        else:
            p_info = count_model_parameters(m)
            f_fwd1 = estimate_forward_flops(m, 1, SEQ_LEN)["forward_total_flops"]
            f_step = estimate_train_step_flops(m, batch_size=16, seq_len=SEQ_LEN)
            mdl = base_mdl if arm in ("frozen_base", "continued_adamw", "extra_recurrence_matched_flops") else (
                serialize_model_canonical_zstd19(m, {"arm": arm, **m.spec.to_dict()})
            )
            arm_inventory[arm] = {
                "params": p_info,
                "mdl": mdl,
                "fwd_flops_b1": f_fwd1,
                "train_step_flops_b16": f_step["train_step_total_flops"],
                "est_steps_in_65_tflops": int(65e12 // max(1, f_step["train_step_total_flops"]))
                if arm != "frozen_base"
                else 0,
            }
        del m
    gc.collect()

    # 2. Reproduce frozen 5M @ step 700 on DEV (exact parity with PR#78: 0.667 rollout, 0.851 action acc)
    print("[PREFLIGHT] Step 1/4: DEV rollout & transition panel (n=24)...", flush=True)
    dev_ro = evaluate_closed_loop_rollouts_device(base_5m, cohorts["dev_cases"], device=device, batch_size=24)
    dev_tr = evaluate_transition_panel_device(base_5m, cohorts["dev_panel"], device=device, batch_size=32)
    print(
        f"  -> DEV exact_solve={dev_ro['full_trajectory_correctness']:.4f} (PR#78 ref=0.667) "
        f"action_acc={dev_tr['action_acc']:.4f} (PR#78 ref=0.851) "
        f"26slot={dev_tr['full_transition_26slot_exact']:.4f} (PR#78 ref=0.770) ({dev_ro['wall_seconds']:.1f}s)",
        flush=True,
    )

    print("[PREFLIGHT] Step 2/4: Pre-generating deterministic 3-seed batch streams on CPU (0 MiB GPU)...", flush=True)
    seeds = [int(s) for s in prereg["experimental_design"]["seeds"]]
    root_starts = {int(k): int(v) for k, v in prereg["experimental_design"]["training_stream_root_starts"].items()}
    mb = int(prereg["experimental_design"]["microbatch_size"])
    stream_meta = {}
    for s in seeds:
        ts0 = time.perf_counter()
        bs = get_or_generate_deterministic_stream(
            kr, seed=s, start_root_index=root_starts[s], num_batches=340, batch_size=mb, cache_tag="5m"
        )
        stream_meta[str(s)] = {
            "start_root": root_starts[s],
            "num_batches": len(bs),
            "batch_size": mb,
            "gen_wall_s": round(time.perf_counter() - ts0, 2),
        }
        print(f"  -> seed={s} stream cached ({len(bs)} batches x {mb}, {stream_meta[str(s)]['gen_wall_s']:.1f}s)", flush=True)

    print("[PREFLIGHT] Step 3/4: CPU B=1 latency & 2-step smoke test across all growth arms...", flush=True)
    lat_cpu = measure_b1_step_latency_ms(base_5m, device=device, n_warmup=1, n_iters=6)

    # 3. Tiny CPU smoke test (2 gradient steps across LoRA, width, fixed-dendrite, progressive-dendrite)
    smoke_batches = get_or_generate_deterministic_stream(
        kr, seed=999, start_root_index=299_000, num_batches=4, batch_size=4, cache_tag="smoke"
    )
    smoke_results: dict[str, Any] = {}
    for s_arm in ("continued_adamw", "matched_budget_lora", "frozen_base_dendritic", "conventional_width_growth", "fixed_capacity_dendritic", "progressive_open_dendritic"):
        m = build_arm_model(s_arm, base_5m, seed=999)
        if s_arm == "progressive_open_dendritic":
            add_dendrite_stage_to_trm(m, seed=9991)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4)
        losses = []
        for bi in range(2):
            b = {
                "input_ids": smoke_batches[bi]["input_ids"].long(),
                "target_ids": smoke_batches[bi]["target_ids"].long(),
                "task_ids": smoke_batches[bi]["task_ids"].long(),
                "loss_mask": smoke_batches[bi]["loss_mask"].float(),
            }
            opt.zero_grad()
            o = m(b["input_ids"], task_ids=b["task_ids"])
            l, _ = compute_stagecraft_trm_loss(o, b)
            l.backward()
            opt.step()
            losses.append(round(float(l.detach().item()), 5))
        smoke_results[s_arm] = {
            "losses_2steps": losses,
            "finite": all(math.isfinite(x) for x in losses),
            "trainable_params": count_model_parameters(m)["trainable_params"],
        }
        del m, opt
    gc.collect()

    assert kr.sealed_confirm_attempts == 0

    def _strip(ro: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in ro.items() if k != "per_case_records"}

    receipt = seal_receipt_sha256(
        {
            "study": "DENDRITE-TRM-01",
            "phase": "phase0_cpu_preflight_and_baseline_repro",
            "license_audit": {**LICENSE_AUDIT, **license_check},
            "cohort_summary": cohorts["summary"],
            "arm_inventory_5m": arm_inventory,
            "cached_streams_meta": stream_meta,
            "frozen_5m_dev_parity": {
                "rollout": _strip(dev_ro),
                "transition_panel": dev_tr,
                "expected_pr78_dev_rollout": 0.66667,
                "expected_pr78_dev_action_acc": 0.85057,
                "expected_pr78_dev_26slot": 0.77011,
                "dev_val_probe_tflops": round((dev_ro["executed_flops"] + dev_tr["executed_flops"]) / 1e12, 4),
            },
            "b1_latency_cpu_1thread": lat_cpu,
            "cpu_smoke_test_2steps": smoke_results,
            "peak_rss_mib": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2),
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase0_preflight_baseline.json", receipt)
    print(
        f"[PREFLIGHT DONE] dev_solve={dev_ro['full_trajectory_correctness']:.4f} (PR#78=0.6667) | "
        f"dev_act={dev_tr['action_acc']:.4f} (PR#78=0.8506) | "
        f"dev_probe={receipt['frozen_5m_dev_parity']['dev_val_probe_tflops']:.2f} TFLOPs | "
        f"cpu_b1={lat_cpu['mean_step_ms']:.1f}ms | rss={receipt['peak_rss_mib']:.0f}MiB",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Phase 1: Matched-Budget Multi-Seed Training (5M Stagecraft)
# ---------------------------------------------------------------------------
def run_train_5m(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    license_check = verify_no_proprietary_imports()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["primary_checkpoint"],
        prereg["base_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    kr = SafeStagecraftKeyring()
    cohorts = build_dendrite_cohorts(kr)

    # Pre-evaluate frozen base on DEV to get exact DEV retention mask
    base_dev_ro = evaluate_closed_loop_rollouts_device(
        base_5m.to(device), cohorts["dev_cases"], device=device, max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200}, batch_size=32
    )
    dev_base_mask = list(base_dev_ro["per_case_scores"])
    base_5m = base_5m.cpu()

    seeds = [int(s) for s in prereg["experimental_design"]["seeds"]]
    root_starts = {int(k): int(v) for k, v in prereg["experimental_design"]["training_stream_root_starts"].items()}
    budget_flops = int(round(float(prereg["experimental_design"]["equal_total_cost_budget_tflops"]) * 1e12))
    mb = int(prereg["experimental_design"]["microbatch_size"])
    lr_full = float(prereg["experimental_design"]["lr_full_plasticity"])
    lr_adapter = float(prereg["experimental_design"]["lr_frozen_adapter"])
    wd = float(prereg["experimental_design"]["weight_decay"])
    gclip = float(prereg["experimental_design"]["grad_clip"])
    halt_w = float(prereg["experimental_design"]["halting_loss_weight"])
    dcfg = prereg["experimental_design"]["dendrite_config"]

    # Pre-generate deterministic streams (340 batches covers max steps even for frozen adapters @ 65 TFLOPs!)
    streams: dict[int, list[dict[str, torch.Tensor]]] = {}
    for s in seeds:
        print(f"[TRAIN 5M] Preparing deterministic batch stream for seed={s} (root_start={root_starts[s]})...", flush=True)
        streams[s] = get_or_generate_deterministic_stream(
            kr, seed=s, start_root_index=root_starts[s], num_batches=340, batch_size=mb, cache_tag="5m"
        )

    runs_path = RECEIPTS_DIR / "phase1_train_5m.json"
    runs_by_key: dict[str, Any] = {}
    if runs_path.exists() and not args.force:
        prev = json.loads(runs_path.read_text(encoding="utf-8"))
        runs_by_key = dict(prev.get("runs", {}))

    t_campaign0 = time.perf_counter()
    for seed in seeds:
        for arm in TRAINED_ARMS:
            key = f"{arm}__seed{seed}"
            ck_path = LOCAL_WORK_DIR / "5m_arms" / f"{key}.pt"
            if key in runs_by_key and ck_path.exists() and not args.force:
                print(f"[TRAIN 5M] Skipping already-completed {key}", flush=True)
                continue
            print(f"[TRAIN 5M] Running {key} on {device} (budget={budget_flops/1e12:.1f} TFLOPs)...", flush=True)
            res = train_single_arm_equal_budget(
                arm=arm,
                seed=seed,
                base_model=base_5m,
                batches=streams[seed],
                dev_cases=cohorts["dev_cases"],
                dev_panel=cohorts["dev_panel"],
                dev_base_solved_mask=dev_base_mask,
                budget_flops=budget_flops,
                device=device,
                lr_full=lr_full,
                lr_adapter=lr_adapter,
                weight_decay=wd,
                grad_clip=gclip,
                halting_loss_weight=halt_w,
                ckpt_out_path=ck_path,
                dendrite_rank=int(dcfg["rank_per_branch"]),
                max_dendrites=int(dcfg["max_dendrites"]),
                prog_val_interval=int(dcfg["progressive_val_interval_steps"]),
                prog_plateau_min_delta=float(dcfg["progressive_plateau_min_delta"]),
            )
            runs_by_key[key] = res
            bl = res["budget_ledger"]
            fd = res["final_dev"]
            print(
                f"  -> {key}: steps={bl['train_steps']} billed={bl['total_billed_tflops']:.2f}TF "
                f"(val_probes={bl['algorithm_val_probes']}, grows={bl['growth_transitions']}, "
                f"dend_k={res['params']['active_dendrites_per_wrapped_layer']}) | "
                f"dev_solve={fd['dev_exact_solve']:.3f} dev_ret={fd['dev_retention']:.3f} | "
                f"wall={bl['total_billed_wall_s']:.1f}s vram={res['peak_vram_mib']:.0f}MiB",
                flush=True,
            )
            # Atomic incremental save after every (arm, seed)
            receipt_partial = seal_receipt_sha256(
                {
                    "study": "DENDRITE-TRM-01",
                    "phase": "phase1_train_5m_equal_budget",
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    "license_audit": {**LICENSE_AUDIT, **license_check},
                    "budget_tflops": budget_flops / 1e12,
                    "seeds": seeds,
                    "sealed_confirm_attempts": kr.sealed_confirm_attempts,
                    "runs": runs_by_key,
                }
            )
            atomic_write_json(runs_path, receipt_partial)

    print(f"[TRAIN 5M COMPLETE] Total wall={time.perf_counter()-t_campaign0:.1f}s", flush=True)
    return json.loads(runs_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase 2: Fresh Untouched Held-Out Eval, Pareto Frontier & Gate Verdict
# ---------------------------------------------------------------------------
def run_eval_5m(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    license_check = verify_no_proprietary_imports()
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    train_rec = json.loads((RECEIPTS_DIR / "phase1_train_5m.json").read_text(encoding="utf-8"))
    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["primary_checkpoint"],
        prereg["base_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    kr = SafeStagecraftKeyring()
    cohorts = build_dendrite_cohorts(kr)
    seeds = [int(s) for s in prereg["experimental_design"]["seeds"]]

    def _eval_one_model(model: CompactFaithfulTRM, label: str, base_scores: list[int] | None) -> dict[str, Any]:
        model = model.to(device)
        model.eval()
        ro_seen = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_seen_nav"], device=device, batch_size=32)
        ro_auto = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_auto"], device=device, batch_size=32)
        ro_rep = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_repair"], device=device, batch_size=32)
        ro_k4 = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_k4"], device=device, batch_size=32)
        tr_fresh = evaluate_transition_panel_device(model, cohorts["fresh_panel"], device=device, batch_size=32)
        cf_fresh = evaluate_yz_causal_fidelity_device(model, cohorts["fresh_panel"], device=device, n_pairs=64, seed=7001)
        lat_dev = measure_b1_step_latency_ms(model, device=device, n_warmup=5, n_iters=30)

        k3_scores = ro_seen["per_case_scores"] + ro_auto["per_case_scores"] + ro_rep["per_case_scores"]
        k3_rate = round(float(np.mean(k3_scores)), 5)

        ref_mask = k3_scores if base_scores is None else base_scores
        ret_slice = [s for s, m in zip(k3_scores, ref_mask) if m == 1]
        rec_slice = [s for s, m in zip(k3_scores, ref_mask) if m == 0]
        retention_rate = round(float(np.mean(ret_slice)) if ret_slice else 1.0, 5)
        recovery_rate = round(float(np.mean(rec_slice)) if rec_slice else 0.0, 5)

        p_info = count_model_parameters(model)
        fwd_b1 = estimate_forward_flops(model, 1, SEQ_LEN)["forward_total_flops"]
        if getattr(args, "skip_mdl", False):
            # Populate exact raw_bytes immediately; canonical zstd-19 MDL finalized on CPU in --phase mdl_cpu
            raw_est = int(p_info["unique_params"] * 4)
            mdl = {
                "raw_bytes": raw_est,
                "mdl_zstd19_bytes": raw_est,
                "mdl_zstd19_mib": round(raw_est / (1024 * 1024), 4),
                "compression_ratio": 1.0,
                "mdl_pending_cpu_zstd19": True,
            }
        else:
            model_cpu = model.cpu()
            mdl = serialize_model_canonical_zstd19(model_cpu, {"label": label, **model_cpu.spec.to_dict()})

        def _strip(ro: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in ro.items() if k != "per_case_records"}

        return {
            "label": label,
            "params": p_info,
            "mdl": mdl,
            "fwd_flops_b1": int(fwd_b1),
            "b1_latency": lat_dev,
            "fresh_k3_exact_solve": k3_rate,
            "retention_rate": retention_rate,
            "residual_recovery_rate": recovery_rate,
            "fresh_k3_scores": k3_scores,
            "fresh_seen_nav": _strip(ro_seen),
            "fresh_ood_automaton": _strip(ro_auto),
            "fresh_ood_repair": _strip(ro_rep),
            "fresh_ood_k4": _strip(ro_k4),
            "fresh_transition_panel": tr_fresh,
            "yz_causal_fidelity": cf_fresh,
        }

    # 1. Frozen base reference (+ zero-shot extra recurrence S=5 & S=6 checks on frozen base!)
    print("[EVAL 5M] Evaluating frozen_base on 204 fresh K=3 + 36 K=4 roots...", flush=True)
    eval_base = _eval_one_model(copy.deepcopy(base_5m), "frozen_base", None)
    base_k3_scores = list(eval_base["fresh_k3_scores"])
    base_dev_gpu = copy.deepcopy(base_5m).to(device)
    base_dev_gpu.eval()
    repro_s = evaluate_closed_loop_rollouts_device(base_dev_gpu, cohorts["repro_seen_nav"], device=device, batch_size=32)
    repro_a = evaluate_closed_loop_rollouts_device(base_dev_gpu, cohorts["repro_ood_topo"], device=device, batch_size=32)
    repro_r = evaluate_closed_loop_rollouts_device(base_dev_gpu, cohorts["repro_ood_repair"], device=device, batch_size=32)
    repro_k3 = round(float(np.mean(repro_s["per_case_scores"] + repro_a["per_case_scores"] + repro_r["per_case_scores"])), 5)
    eval_base["stagecraft_pr78_parity_n156"] = {
        "combined_k3_exact_solve": repro_k3,
        "expected_pr78_ref": 0.54487,
        "seen_nav_n72": repro_s["full_trajectory_correctness"],
        "ood_automaton_n36": repro_a["full_trajectory_correctness"],
        "ood_repair_n48": repro_r["full_trajectory_correctness"],
    }
    zs_s5 = evaluate_closed_loop_rollouts_device(
        base_dev_gpu, cohorts["fresh_k3_all"], device=device, batch_size=32, supervision_steps_override=5
    )
    zs_s6 = evaluate_closed_loop_rollouts_device(
        base_dev_gpu, cohorts["fresh_k3_all"], device=device, batch_size=32, supervision_steps_override=6
    )
    eval_base["zeroshot_extra_recurrence"] = {
        "S5_fresh_k3_exact_solve": zs_s5["full_trajectory_correctness"],
        "S5_retention_rate": round(float(np.mean([s for s, m in zip(zs_s5["per_case_scores"], base_k3_scores) if m == 1])), 5),
        "S6_fresh_k3_exact_solve": zs_s6["full_trajectory_correctness"],
        "S6_retention_rate": round(float(np.mean([s for s, m in zip(zs_s6["per_case_scores"], base_k3_scores) if m == 1])), 5),
    }
    del base_dev_gpu
    print(
        f"  -> frozen_base: k3={eval_base['fresh_k3_exact_solve']:.4f} "
        f"(seen={eval_base['fresh_seen_nav']['full_trajectory_correctness']:.3f}, "
        f"auto={eval_base['fresh_ood_automaton']['full_trajectory_correctness']:.3f}, "
        f"rep={eval_base['fresh_ood_repair']['full_trajectory_correctness']:.3f}, "
        f"k4={eval_base['fresh_ood_k4']['full_trajectory_correctness']:.3f}, "
        f"zs_S5={zs_s5['full_trajectory_correctness']:.3f}, zs_S6={zs_s6['full_trajectory_correctness']:.3f})",
        flush=True,
    )

    # 2. Evaluate all trained arms across all 3 seeds
    per_run_eval: dict[str, Any] = {}
    arm_aggregates: dict[str, Any] = {
        "frozen_base": {
            "arm": "frozen_base",
            "n_seeds": 1,
            "fresh_k3_mean": eval_base["fresh_k3_exact_solve"],
            "fresh_k3_std": 0.0,
            "seen_nav_mean": eval_base["fresh_seen_nav"]["full_trajectory_correctness"],
            "ood_automaton_mean": eval_base["fresh_ood_automaton"]["full_trajectory_correctness"],
            "ood_repair_mean": eval_base["fresh_ood_repair"]["full_trajectory_correctness"],
            "ood_k4_mean": eval_base["fresh_ood_k4"]["full_trajectory_correctness"],
            "retention_mean": 1.0,
            "residual_recovery_mean": 0.0,
            "yz_causal_margin_mean": eval_base["yz_causal_fidelity"]["yz_causal_margin"],
            "causal_fidelity_mean": eval_base["yz_causal_fidelity"]["causal_fidelity"],
            "mirage_count": int(eval_base["yz_causal_fidelity"]["nk_gdl_mirage_detected"]),
            "unique_params": eval_base["params"]["unique_params"],
            "trainable_params": 0,
            "mdl_zstd19_bytes": eval_base["mdl"]["mdl_zstd19_bytes"],
            "mdl_zstd19_mib": eval_base["mdl"]["mdl_zstd19_mib"],
            "fwd_flops_b1": eval_base["fwd_flops_b1"],
            "b1_step_ms": eval_base["b1_latency"]["mean_step_ms"],
            "total_billed_tflops_mean": 0.0,
            "train_steps_mean": 0.0,
            "scores_by_seed": [base_k3_scores],
            "seen_by_width": {k: v["hard_floor_rate"] for k, v in eval_base["fresh_seen_nav"]["by_width"].items()},
        }
    }

    for arm in TRAINED_ARMS:
        seed_evals = []
        scores_by_seed = []
        billed_tflops_list = []
        steps_list = []
        for seed in seeds:
            key = f"{arm}__seed{seed}"
            ck_path = LOCAL_WORK_DIR / "5m_arms" / f"{key}.pt"
            model = load_arm_checkpoint(ck_path, base_5m)
            ev = _eval_one_model(model, key, base_k3_scores)
            tr_info = train_rec["runs"][key]
            ev["budget_ledger_summary"] = {
                k: v for k, v in tr_info["budget_ledger"].items() if k != "events"
            }
            per_run_eval[key] = ev
            seed_evals.append(ev)
            scores_by_seed.append(ev["fresh_k3_scores"])
            billed_tflops_list.append(tr_info["budget_ledger"]["total_billed_tflops"])
            steps_list.append(tr_info["budget_ledger"]["train_steps"])
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            gc.collect()

        # Aggregate across seeds
        k3s = [e["fresh_k3_exact_solve"] for e in seed_evals]
        seen_w = {}
        for wk in ("W1", "W2", "W3", "W4"):
            seen_w[wk] = round(float(np.mean([e["fresh_seen_nav"]["by_width"][wk]["hard_floor_rate"] for e in seed_evals])), 5)

        arm_aggregates[arm] = {
            "arm": arm,
            "n_seeds": len(seeds),
            "fresh_k3_mean": round(float(np.mean(k3s)), 5),
            "fresh_k3_std": round(float(np.std(k3s, ddof=1)) if len(k3s) > 1 else 0.0, 5),
            "fresh_k3_per_seed": k3s,
            "seen_nav_mean": round(float(np.mean([e["fresh_seen_nav"]["full_trajectory_correctness"] for e in seed_evals])), 5),
            "ood_automaton_mean": round(float(np.mean([e["fresh_ood_automaton"]["full_trajectory_correctness"] for e in seed_evals])), 5),
            "ood_repair_mean": round(float(np.mean([e["fresh_ood_repair"]["full_trajectory_correctness"] for e in seed_evals])), 5),
            "ood_k4_mean": round(float(np.mean([e["fresh_ood_k4"]["full_trajectory_correctness"] for e in seed_evals])), 5),
            "retention_mean": round(float(np.mean([e["retention_rate"] for e in seed_evals])), 5),
            "residual_recovery_mean": round(float(np.mean([e["residual_recovery_rate"] for e in seed_evals])), 5),
            "yz_causal_margin_mean": round(float(np.mean([e["yz_causal_fidelity"]["yz_causal_margin"] for e in seed_evals])), 5),
            "causal_fidelity_mean": round(float(np.mean([e["yz_causal_fidelity"]["causal_fidelity"] for e in seed_evals])), 5),
            "mirage_count": int(sum(1 for e in seed_evals if e["yz_causal_fidelity"]["nk_gdl_mirage_detected"])),
            "unique_params": int(round(float(np.mean([e["params"]["unique_params"] for e in seed_evals])))),
            "trainable_params": int(round(float(np.mean([e["params"]["trainable_params"] for e in seed_evals])))),
            "active_dendrites_mean": round(float(np.mean([e["params"]["active_dendrites_per_wrapped_layer"] for e in seed_evals])), 2),
            "mdl_zstd19_bytes": int(round(float(np.mean([e["mdl"]["mdl_zstd19_bytes"] for e in seed_evals])))),
            "mdl_zstd19_mib": round(float(np.mean([e["mdl"]["mdl_zstd19_mib"] for e in seed_evals])), 4),
            "fwd_flops_b1": int(round(float(np.mean([e["fwd_flops_b1"] for e in seed_evals])))),
            "b1_step_ms": round(float(np.mean([e["b1_latency"]["mean_step_ms"] for e in seed_evals])), 4),
            "total_billed_tflops_mean": round(float(np.mean(billed_tflops_list)), 4),
            "train_steps_mean": round(float(np.mean(steps_list)), 2),
            "scores_by_seed": scores_by_seed,
            "seen_by_width": seen_w,
        }
        ag = arm_aggregates[arm]
        print(
            f"  -> {arm:30s}: k3={ag['fresh_k3_mean']:.4f}±{ag['fresh_k3_std']:.4f} "
            f"(ret={ag['retention_mean']:.3f}, rec={ag['residual_recovery_mean']:.3f}, "
            f"seen={ag['seen_nav_mean']:.3f}, auto={ag['ood_automaton_mean']:.3f}, "
            f"rep={ag['ood_repair_mean']:.3f}, k4={ag['ood_k4_mean']:.3f}, cf={ag['causal_fidelity_mean']:.3f})",
            flush=True,
        )

    # 3. Preregistered Root-Cluster Paired Bootstrap + Holm-Bonferroni Contrasts
    contrast_defs = [
        # Gate A contrasts (fixed & progressive open dendrites vs all matched full-plasticity controls)
        ("fixed_dend_vs_continued_adamw", "fixed_capacity_dendritic", "continued_adamw"),
        ("fixed_dend_vs_width_growth", "fixed_capacity_dendritic", "conventional_width_growth"),
        ("fixed_dend_vs_extra_recurrence", "fixed_capacity_dendritic", "extra_recurrence_matched_flops"),
        ("prog_dend_vs_continued_adamw", "progressive_open_dendritic", "continued_adamw"),
        ("prog_dend_vs_width_growth", "progressive_open_dendritic", "conventional_width_growth"),
        ("prog_dend_vs_extra_recurrence", "progressive_open_dendritic", "extra_recurrence_matched_flops"),
        ("prog_dend_vs_fixed_dend", "progressive_open_dendritic", "fixed_capacity_dendritic"),
        # Gate B contrast (frozen-base nonlinear dendrites vs matched-param linear LoRA)
        ("frozen_dend_vs_matched_lora", "frozen_base_dendritic", "matched_budget_lora"),
        # Improvement over frozen base reference
        ("continued_adamw_vs_frozen_base", "continued_adamw", "frozen_base"),
        ("fixed_dend_vs_frozen_base", "fixed_capacity_dendritic", "frozen_base"),
        ("prog_dend_vs_frozen_base", "progressive_open_dendritic", "frozen_base"),
        ("frozen_dend_vs_frozen_base", "frozen_base_dendritic", "frozen_base"),
        ("lora_vs_frozen_base", "matched_budget_lora", "frozen_base"),
        ("extra_rec_vs_frozen_base", "extra_recurrence_matched_flops", "frozen_base"),
    ]
    contrasts: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for idx_c, (cname, arm_a, arm_b) in enumerate(contrast_defs):
        bs = paired_root_cluster_bootstrap(
            arm_aggregates[arm_a]["scores_by_seed"],
            arm_aggregates[arm_b]["scores_by_seed"],
            n_boot=5000,
            seed=9100 + idx_c,
        )
        raw_ps.append(bs["p_value"])
        contrasts.append({"contrast": cname, "arm_a": arm_a, "arm_b": arm_b, **bs})

    adj_ps = holm_bonferroni(raw_ps)
    contrasts_by_name: dict[str, dict[str, Any]] = {}
    for c, pa in zip(contrasts, adj_ps):
        c["p_holm"] = pa
        c["significant_05"] = bool(pa < 0.05)
        contrasts_by_name[c["contrast"]] = c

    # 4. Evaluate Preregistered Gate A & Gate B
    gates_cfg = prereg["preregistered_promotion_gates"]
    ret_min = float(gates_cfg["retention_guardrail_min_rate"])
    cf_min = float(gates_cfg["causal_mirage_guardrail_min_yz_margin"])

    def _passes_guardrails(arm_name: str) -> bool:
        ag = arm_aggregates[arm_name]
        return (ag["retention_mean"] >= ret_min) and (ag["yz_causal_margin_mean"] > cf_min)

    gate_a_winners: list[str] = []
    gate_a_details: dict[str, Any] = {}
    for cand, prefix in [("fixed_capacity_dendritic", "fixed_dend"), ("progressive_open_dendritic", "prog_dend")]:
        c_keys = [f"{prefix}_vs_continued_adamw", f"{prefix}_vs_width_growth", f"{prefix}_vs_extra_recurrence"]
        all_beat = all(
            contrasts_by_name[k]["delta"] >= 0.02
            and contrasts_by_name[k]["p_holm"] < 0.05
            and contrasts_by_name[k]["seeds_positive"] >= 2
            for k in c_keys
        )
        guard_ok = _passes_guardrails(cand)
        passed = bool(all_beat and guard_ok)
        gate_a_details[cand] = {
            "passed": passed,
            "guardrails_ok": guard_ok,
            "contrasts": {k: contrasts_by_name[k] for k in c_keys},
        }
        if passed:
            gate_a_winners.append(cand)

    c_b = contrasts_by_name["frozen_dend_vs_matched_lora"]
    gate_b_guard = _passes_guardrails("frozen_base_dendritic")
    gate_b_passed = bool(
        c_b["delta"] >= 0.02 and c_b["p_holm"] < 0.05 and c_b["seeds_positive"] >= 2 and gate_b_guard
    )

    gate_decision = {
        "gate_a_full_plasticity_passed": len(gate_a_winners) > 0,
        "gate_a_winners": gate_a_winners,
        "gate_a_details": gate_a_details,
        "gate_b_frozen_adapter_passed": gate_b_passed,
        "gate_b_guardrails_ok": gate_b_guard,
        "gate_b_contrast": c_b,
        "trigger_conditional_extensions": bool(len(gate_a_winners) > 0 or gate_b_passed),
    }

    # 5. Pareto Frontier over (exact_solve_rate, retention_rate, unique_params, mdl_zstd19_bytes, step_flops, b1_step_ms)
    pareto_rows = []
    for arm in ALL_ARMS:
        ag = arm_aggregates[arm]
        pareto_rows.append(
            {
                "arm": arm,
                "exact_solve_rate": ag["fresh_k3_mean"],
                "retention_rate": ag["retention_mean"],
                "unique_params": float(ag["unique_params"]),
                "mdl_zstd19_bytes": float(ag["mdl_zstd19_bytes"]),
                "step_flops": float(ag["fwd_flops_b1"]),
                "b1_step_ms": float(ag["b1_step_ms"]),
            }
        )
    front_idxs = pareto_frontier_indices(pareto_rows)
    pareto_arms = [pareto_rows[i]["arm"] for i in front_idxs]
    # Also compute strict 2D (exact_solve_rate, unique_params) and (exact_solve_rate, step_flops) frontiers
    front_param_idxs = pareto_frontier_indices(
        pareto_rows, maximize_keys=("exact_solve_rate",), minimize_keys=("unique_params",)
    )
    front_flop_idxs = pareto_frontier_indices(
        pareto_rows, maximize_keys=("exact_solve_rate",), minimize_keys=("step_flops",)
    )

    # Compact scores_by_seed inside aggregate dict (keep them for exact reproducibility — 3x204 ints is tiny!)
    receipt = seal_receipt_sha256(
        {
            "study": "DENDRITE-TRM-01",
            "phase": "phase2_eval_5m_fresh_holdout",
            "device": str(device),
            "license_audit": {**LICENSE_AUDIT, **license_check},
            "cohort_summary": cohorts["summary"],
            "arm_aggregates": arm_aggregates,
            "paired_contrasts_holm": contrasts,
            "gate_decision": gate_decision,
            "pareto_frontier": {
                "full_6d_pareto_arms": pareto_arms,
                "solve_vs_params_2d_pareto_arms": [pareto_rows[i]["arm"] for i in front_param_idxs],
                "solve_vs_flops_2d_pareto_arms": [pareto_rows[i]["arm"] for i in front_flop_idxs],
            },
            "per_run_eval": {
                k: {kk: vv for kk, vv in v.items() if kk != "fresh_k3_scores"}
                for k, v in per_run_eval.items()
            },
            "frozen_base_eval": {k: v for k, v in eval_base.items() if k != "fresh_k3_scores"},
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase2_eval_5m.json", receipt)
    print(
        f"[EVAL 5M DONE] Gate A passed={gate_decision['gate_a_full_plasticity_passed']} ({gate_a_winners}) | "
        f"Gate B passed={gate_decision['gate_b_frozen_adapter_passed']} | "
        f"2D Solve-vs-Params Pareto={receipt['pareto_frontier']['solve_vs_params_2d_pareto_arms']}",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Phase 3 & 4: Strictly Gated Conditional Extensions (2x Compact + BAE/BPD)
# ---------------------------------------------------------------------------
def run_conditional_gates(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    license_check = verify_no_proprietary_imports()
    eval5 = json.loads((RECEIPTS_DIR / "phase2_eval_5m.json").read_text(encoding="utf-8"))
    gate = eval5["gate_decision"]

    if not gate["trigger_conditional_extensions"]:
        print("[CONDITIONAL GATES] Neither Gate A nor Gate B passed on 5M fresh held-out roots. Banking honest negative cleanly!", flush=True)
        receipt = seal_receipt_sha256(
            {
                "study": "DENDRITE-TRM-01",
                "phase": "phase3_conditional_gates_not_triggered",
                "license_audit": {**LICENSE_AUDIT, **license_check},
                "gate_decision": gate,
                "compact_2x_executed": False,
                "bae_bpd_causal_localization_executed": False,
                "reason": (
                    "Preregistered Gate A (full-plasticity dendritic win >= +2.0pp & p_holm < 0.05 vs all controls) "
                    "and Gate B (frozen-base dendritic win >= +2.0pp & p_holm < 0.05 vs matched LoRA) did not pass "
                    "on 204 strictly fresh untouched held-out roots. Per preregistered honest-negative policy, "
                    "conditional 2x and BAE/BPD causal localization phases are not promoted and no held-out tuning is performed."
                ),
            }
        )
        atomic_write_json(RECEIPTS_DIR / "phase3_conditional_gates_status.json", receipt)
        return receipt

    # Gate passed -> execute BOTH conditional extensions cleanly!
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    kr = SafeStagecraftKeyring()
    cohorts = build_dendrite_cohorts(kr)
    seeds = [int(s) for s in prereg["experimental_design"]["seeds"]]

    # Determine winning dendritic arm on 5M for BAE/BPD causal localization
    win_arm = gate["gate_a_winners"][0] if gate["gate_a_winners"] else "frozen_base_dendritic"
    print(f"[CONDITIONAL GATES TRIGGERED!] Winning 5M dendritic arm: {win_arm}", flush=True)

    # 1. BAE/BPD Causal Visit Localization + Caterpillar Comparison on winning 5M dendritic arm across all 3 seeds
    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["primary_checkpoint"],
        prereg["base_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    loc_by_seed: dict[str, Any] = {}
    for seed in seeds:
        ck = LOCAL_WORK_DIR / "5m_arms" / f"{win_arm}__seed{seed}.pt"
        m = load_arm_checkpoint(ck, base_5m).to(device)
        loc_by_seed[f"seed{seed}"] = localize_dendritic_causal_visits(
            m, cohorts["fresh_panel"], cohorts["fresh_k3_all"], device=device, seed=9000 + seed
        )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()

    loc_receipt = seal_receipt_sha256(
        {
            "study": "DENDRITE-TRM-01",
            "phase": "phase4_conditional_bae_bpd_causal_localization",
            "license_audit": {**LICENSE_AUDIT, **license_check},
            "localized_arm": win_arm,
            "caterpillar_pin": "BPD-caterpillar-cache-01 @ 2bf1f2d1",
            "by_seed": loc_by_seed,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase4_conditional_causal_localization.json", loc_receipt)

    # 2. Compact shared-lineage mag_uniform_2x/step_0100_weights.pt replication (matched FLOPs scaled to 2x!)
    ckpt_2x = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["conditional_2x_checkpoint"],
        prereg["base_pins"]["conditional_2x_checkpoint_sha256"],
    )
    base_2x, _ = load_base_checkpoint(ckpt_2x)
    # 2x model has d=320, ffn=[813, 813]: scale dendritic rank=12 (K=3 -> +129,984 params, +5.04%),
    # LoRA rank=38 (+129,200 params), width_extra_ffn=68 (+130,560 params), budget=32.5 TFLOPs (~200 steps)!
    budget_2x = int(32.5e12)
    base_2x_dev_ro = evaluate_closed_loop_rollouts_device(
        base_2x.to(device), cohorts["dev_cases"], device=device, max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200}, batch_size=32
    )
    dev_2x_mask = list(base_2x_dev_ro["per_case_scores"])
    base_2x_fresh_seen = evaluate_closed_loop_rollouts_device(base_2x, cohorts["fresh_seen_nav"], device=device, batch_size=32)
    base_2x_fresh_auto = evaluate_closed_loop_rollouts_device(base_2x, cohorts["fresh_ood_auto"], device=device, batch_size=32)
    base_2x_fresh_rep = evaluate_closed_loop_rollouts_device(base_2x, cohorts["fresh_ood_repair"], device=device, batch_size=32)
    base_2x_scores = base_2x_fresh_seen["per_case_scores"] + base_2x_fresh_auto["per_case_scores"] + base_2x_fresh_rep["per_case_scores"]
    base_2x = base_2x.cpu()

    arms_2x = (
        ["continued_adamw", "conventional_width_growth", "fixed_capacity_dendritic", "progressive_open_dendritic", "extra_recurrence_matched_flops"]
        if gate["gate_a_full_plasticity_passed"]
        else ["matched_budget_lora", "frozen_base_dendritic", "continued_adamw"]
    )
    root_starts = {int(k): int(v) for k, v in prereg["experimental_design"]["training_stream_root_starts"].items()}
    results_2x: dict[str, Any] = {"frozen_base_2x": {"fresh_k3_mean": round(float(np.mean(base_2x_scores)), 5), "scores_by_seed": [base_2x_scores]}}
    for arm in arms_2x:
        s_scores = []
        s_ret = []
        for seed in seeds:
            stream = get_or_generate_deterministic_stream(
                kr, seed=seed, start_root_index=root_starts[seed], num_batches=340, batch_size=16, cache_tag="5m"
            )
            ck_p = LOCAL_WORK_DIR / "2x_arms" / f"{arm}__seed{seed}.pt"
            train_single_arm_equal_budget(
                arm=arm,
                seed=seed,
                base_model=base_2x,
                batches=stream,
                dev_cases=cohorts["dev_cases"],
                dev_panel=cohorts["dev_panel"],
                dev_base_solved_mask=dev_2x_mask,
                budget_flops=budget_2x,
                device=device,
                lr_full=float(prereg["experimental_design"]["lr_full_plasticity"]),
                lr_adapter=float(prereg["experimental_design"]["lr_frozen_adapter"]),
                weight_decay=0.01,
                grad_clip=1.0,
                halting_loss_weight=0.2,
                ckpt_out_path=ck_p,
                dendrite_rank=12,
                lora_rank=38,
                width_extra_ffn=68,
                log_interval_tflops=8.0,
            )
            m = load_arm_checkpoint(ck_p, base_2x).to(device)
            ro_s = evaluate_closed_loop_rollouts_device(m, cohorts["fresh_seen_nav"], device=device, batch_size=32)
            ro_a = evaluate_closed_loop_rollouts_device(m, cohorts["fresh_ood_auto"], device=device, batch_size=32)
            ro_r = evaluate_closed_loop_rollouts_device(m, cohorts["fresh_ood_repair"], device=device, batch_size=32)
            sc = ro_s["per_case_scores"] + ro_a["per_case_scores"] + ro_r["per_case_scores"]
            s_scores.append(sc)
            s_ret.append(float(np.mean([x for x, bm in zip(sc, base_2x_scores) if bm == 1])))
            del m
            if device.type == "cuda":
                torch.cuda.empty_cache()
        results_2x[arm] = {
            "fresh_k3_mean": round(float(np.mean([np.mean(x) for x in s_scores])), 5),
            "fresh_k3_std": round(float(np.std([np.mean(x) for x in s_scores], ddof=1)), 5),
            "retention_mean": round(float(np.mean(s_ret)), 5),
            "scores_by_seed": s_scores,
        }

    # Paired bootstrap on 2x
    c2x = []
    p2x = []
    if "frozen_base_dendritic" in results_2x and "matched_budget_lora" in results_2x:
        bs = paired_root_cluster_bootstrap(results_2x["frozen_base_dendritic"]["scores_by_seed"], results_2x["matched_budget_lora"]["scores_by_seed"], n_boot=5000, seed=9501)
        c2x.append({"contrast": "2x_frozen_dend_vs_lora", **bs})
        p2x.append(bs["p_value"])
    if "fixed_capacity_dendritic" in results_2x and "continued_adamw" in results_2x:
        bs = paired_root_cluster_bootstrap(results_2x["fixed_capacity_dendritic"]["scores_by_seed"], results_2x["continued_adamw"]["scores_by_seed"], n_boot=5000, seed=9502)
        c2x.append({"contrast": "2x_fixed_dend_vs_continued_adamw", **bs})
        p2x.append(bs["p_value"])
    if "progressive_open_dendritic" in results_2x and "continued_adamw" in results_2x:
        bs = paired_root_cluster_bootstrap(results_2x["progressive_open_dendritic"]["scores_by_seed"], results_2x["continued_adamw"]["scores_by_seed"], n_boot=5000, seed=9503)
        c2x.append({"contrast": "2x_prog_dend_vs_continued_adamw", **bs})
        p2x.append(bs["p_value"])
    for rec, pa in zip(c2x, holm_bonferroni(p2x)):
        rec["p_holm"] = pa

    rec2x = seal_receipt_sha256(
        {
            "study": "DENDRITE-TRM-01",
            "phase": "phase3_conditional_2x_compact_replication",
            "license_audit": {**LICENSE_AUDIT, **license_check},
            "base_checkpoint": prereg["base_pins"]["conditional_2x_checkpoint"],
            "budget_tflops": budget_2x / 1e12,
            "arms": results_2x,
            "paired_contrasts_holm": c2x,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase3_conditional_2x_compact.json", rec2x)
    return {"causal_localization": loc_receipt, "compact_2x": rec2x}


def run_mdl_cpu(args: argparse.Namespace) -> dict[str, Any]:
    """Compute exact canonical zstd-19 MDL bytes strictly on CPU (0 MiB GPU) after GPU eval finishes,
    updating `phase2_eval_5m.json` and recomputing the exact 6D Pareto frontier & SHA-256 seal."""
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    eval_path = RECEIPTS_DIR / "phase2_eval_5m.json"
    eval5 = json.loads(eval_path.read_text(encoding="utf-8"))
    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["base_pins"]["primary_checkpoint"],
        prereg["base_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    seeds = [int(s) for s in prereg["experimental_design"]["seeds"]]

    print("[MDL CPU] Computing exact canonical zstd-19 MDL on CPU (0 MiB GPU)...", flush=True)
    base_mdl = serialize_model_canonical_zstd19(base_5m, {"label": "frozen_base", **base_5m.spec.to_dict()})
    eval5["frozen_base_eval"]["mdl"] = base_mdl
    eval5["arm_aggregates"]["frozen_base"]["mdl_zstd19_bytes"] = base_mdl["mdl_zstd19_bytes"]
    eval5["arm_aggregates"]["frozen_base"]["mdl_zstd19_mib"] = base_mdl["mdl_zstd19_mib"]
    print(f"  -> frozen_base: {base_mdl['mdl_zstd19_mib']:.4f} MiB", flush=True)

    for arm in TRAINED_ARMS:
        mdl_bytes_list = []
        mdl_mib_list = []
        # Exact zstd-19 on all 3 seeds (runs strictly on CPU without holding GPU lease!)
        for seed in seeds:
            key = f"{arm}__seed{seed}"
            ck_path = LOCAL_WORK_DIR / "5m_arms" / f"{key}.pt"
            m = load_arm_checkpoint(ck_path, base_5m)
            mdl = serialize_model_canonical_zstd19(m, {"label": key, **m.spec.to_dict()})
            eval5["per_run_eval"][key]["mdl"] = mdl
            mdl_bytes_list.append(mdl["mdl_zstd19_bytes"])
            mdl_mib_list.append(mdl["mdl_zstd19_mib"])
            del m
        eval5["arm_aggregates"][arm]["mdl_zstd19_bytes"] = int(round(float(np.mean(mdl_bytes_list))))
        eval5["arm_aggregates"][arm]["mdl_zstd19_mib"] = round(float(np.mean(mdl_mib_list)), 4)
        print(f"  -> {arm:30s}: {eval5['arm_aggregates'][arm]['mdl_zstd19_mib']:.4f} MiB (3-seed mean)", flush=True)

    # Recompute exact 6D Pareto frontier with finalized zstd-19 MDL bytes
    pareto_rows = []
    for arm in ALL_ARMS:
        ag = eval5["arm_aggregates"][arm]
        pareto_rows.append(
            {
                "arm": arm,
                "exact_solve_rate": ag["fresh_k3_mean"],
                "retention_rate": ag["retention_mean"],
                "unique_params": float(ag["unique_params"]),
                "mdl_zstd19_bytes": float(ag["mdl_zstd19_bytes"]),
                "step_flops": float(ag["fwd_flops_b1"]),
                "b1_step_ms": float(ag["b1_step_ms"]),
            }
        )
    front_idxs = pareto_frontier_indices(pareto_rows)
    front_param_idxs = pareto_frontier_indices(
        pareto_rows, maximize_keys=("exact_solve_rate",), minimize_keys=("unique_params",)
    )
    front_flop_idxs = pareto_frontier_indices(
        pareto_rows, maximize_keys=("exact_solve_rate",), minimize_keys=("step_flops",)
    )
    front_mdl_idxs = pareto_frontier_indices(
        pareto_rows, maximize_keys=("exact_solve_rate",), minimize_keys=("mdl_zstd19_bytes",)
    )
    eval5["pareto_frontier"] = {
        "full_6d_pareto_arms": [pareto_rows[i]["arm"] for i in front_idxs],
        "solve_vs_params_2d_pareto_arms": [pareto_rows[i]["arm"] for i in front_param_idxs],
        "solve_vs_mdl_2d_pareto_arms": [pareto_rows[i]["arm"] for i in front_mdl_idxs],
        "solve_vs_flops_2d_pareto_arms": [pareto_rows[i]["arm"] for i in front_flop_idxs],
    }
    sealed = seal_receipt_sha256(eval5)
    atomic_write_json(eval_path, sealed)
    print(f"[MDL CPU DONE] Finalized phase2_eval_5m.json (sha={sealed['receipt_sha256'][:12]})", flush=True)
    return sealed


def main() -> None:
    p = argparse.ArgumentParser(description="DENDRITE-TRM-01 Experiment Orchestrator")
    p.add_argument(
        "--phase",
        choices=["preflight", "train_5m", "eval_5m", "conditional_gates", "gpu_pipeline", "mdl_cpu", "all"],
        default="preflight",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--cpu-threads", type=int, default=1)
    p.add_argument("--skip-mdl", action="store_true")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    LOCAL_WORK_DIR.mkdir(parents=True, exist_ok=True)

    if args.phase == "preflight":
        run_preflight(args)
    elif args.phase == "train_5m":
        run_train_5m(args)
    elif args.phase == "eval_5m":
        run_eval_5m(args)
    elif args.phase == "conditional_gates":
        run_conditional_gates(args)
    elif args.phase == "gpu_pipeline":
        run_train_5m(args)
        args.skip_mdl = True
        run_eval_5m(args)
        run_conditional_gates(args)
    elif args.phase == "mdl_cpu":
        run_mdl_cpu(args)
    elif args.phase == "all":
        run_preflight(args)
        run_train_5m(args)
        run_eval_5m(args)
        run_conditional_gates(args)


if __name__ == "__main__":
    main()
