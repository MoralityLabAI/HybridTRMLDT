"""WIDTH-AIR-TRM-01 End-to-End Resumable Experiment Runner.

Combines PR #88's function-preserving Net2WiderNet SwiGLU width growth (`+5.1%` params)
with PR #87's explicit anti-interference & base-retention training (`AIR`) in a strict
matched-data / matched-cold-compute (`TFLOPs`) retention tournament on frozen
`foundry_5m_stagecraft @ step 700`.

Phases:
  preflight         : CPU-only verification of checkpoint SHA-256, zero-overlap cohorts,
                      sealed_confirm_attempts == 0, exact step-0 function preservation,
                      lossless ParallelSwiGLUExtension merge parity, zero frozen-core drift,
                      exact param/zstd-19 MDL/FLOP inventory across all 9 arms, pre-cached
                      3-seed matched training pools (D_new, D_retain), and 2-step smoke tests.
  track1_train      : 2x4 factorial continual capability acquisition (K=4 + hard W3-W4 repair/UNSAT)
                      + K=3 retention across 8 trained arms x 3 seeds (24 runs) at strictly matched
                      data pools & strictly equal 65.0 TFLOPs cold total budget (teacher logit pass
                      billed directly into AIR's 65.0 TFLOPs ledger).
  track1_eval       : Fresh untouched 240-root closed-loop rollout evaluation (108 seen_nav K=3,
                      48 OOD automaton K=3, 48 OOD repair K=3, 36 OOD K=4), retention vs residual
                      recovery, non-compensatory worst-slice, untouched (y, z) causal margin, B=1
                      latency, canonical zstd-19 MDL, root-cluster paired bootstrap + Holm-Bonferroni,
                      Pareto frontiers, and Gates 1, 2a, 2b.
  track2_composition: Scaled 16-pair (2x PR#87 pilot, 4-regular balanced across all 8 Stagecraft
                      specialist domains) multi-specialist composition tournament comparing 7 arms
                      (frozen_base, naive_linear_blend, lora_joint_sft, lora_replay_ce, lora_air,
                      width_growth_replay_ce, width_growth_air) at strictly matched data & 10.0
                      TFLOPs cold budget per pair, with closed-loop rollouts & Gate 3 verdict.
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
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from research_gym.dendrite_trm.accounting import (
    holm_bonferroni,
    paired_root_cluster_bootstrap,
    pareto_frontier_indices,
    seal_receipt_sha256,
    serialize_model_canonical_zstd19,
)
from research_gym.dendrite_trm.dendritic_modules import (
    expand_trm_width_function_preserving,
    verify_shared_recursive_weights,
    wrap_trm_with_lora,
)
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
    SEQ_LEN,
    SUPERVISED_POSITIONS,
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    TRAIN_BASE_STRUCTURES,
    EvalPuzzleCase,
    SafeStagecraftKeyring,
    StagecraftTransitionSample,
    StreamingStagecraftBatcher,
    build_eval_suite,
    build_transition_panel,
    collate_transition_samples,
)
from research_gym.width_air_trm import (
    SPECIALIST_SPECS,
    ActiveLoRAContext,
    LoRAWeightAdapter,
    ParallelSwiGLUExtension,
    WidthAIRBudgetLedger,
    blend_adapter_deltas,
    compute_air_kl_loss,
    count_width_air_parameters,
    estimate_width_air_forward_flops,
    estimate_width_air_train_step_flops,
    hash_model_weights_sha256,
    merge_parallel_swiglu_extension_to_dense,
    wrap_trm_with_frozen_core_width,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
LOCAL_WORK_DIR = EXP_DIR / "checkpoints_local"  # strictly gitignored
PREREG_PATH = EXP_DIR / "PREREGISTRATION.json"

TRACK1_ALL_ARMS = [
    "frozen_base",
    "adamw_new_only",
    "adamw_replay_ce",
    "adamw_air",
    "lora_air",
    "width_growth_new_only",
    "width_growth_replay_ce",
    "width_growth_air",
    "width_growth_frozen_core_air",
]
TRACK1_TRAINED_ARMS = [a for a in TRACK1_ALL_ARMS if a != "frozen_base"]

# Balanced 4-regular 16-pair graph across all 8 Stagecraft specialist domains (2x PR#87 pilot!)
# Every specialist appears in EXACTLY 4 pairs -> zero domain imbalance.
TRACK2_BALANCED_16_PAIRS: tuple[tuple[str, str], ...] = (
    # Cycle-1 (8 pairs)
    ("spec_k4_ood", "spec_automaton_ood"),
    ("spec_automaton_ood", "spec_w2_nav"),
    ("spec_w2_nav", "spec_w4_hard"),
    ("spec_w4_hard", "spec_jacobean"),
    ("spec_jacobean", "spec_repair_unsat"),
    ("spec_repair_unsat", "spec_assign_mrv"),
    ("spec_assign_mrv", "spec_decide_unsat"),
    ("spec_decide_unsat", "spec_k4_ood"),
    # Stride-3 chordal cross-domain pairs (8 pairs -> every node has degree 4!)
    ("spec_k4_ood", "spec_w4_hard"),
    ("spec_k4_ood", "spec_repair_unsat"),
    ("spec_automaton_ood", "spec_jacobean"),
    ("spec_automaton_ood", "spec_decide_unsat"),
    ("spec_w2_nav", "spec_repair_unsat"),
    ("spec_w2_nav", "spec_assign_mrv"),
    ("spec_w4_hard", "spec_decide_unsat"),
    ("spec_jacobean", "spec_assign_mrv"),
)

TRACK2_ARMS = (
    "frozen_base",
    "naive_linear_blend",
    "lora_joint_sft",
    "lora_replay_ce",
    "lora_air",
    "width_growth_replay_ce",
    "width_growth_air",
)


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


def build_track1_arm_model(
    arm: str,
    base_model: CompactFaithfulTRM,
    *,
    seed: int,
    width_extra_ffn: int = 98,
    lora_rank: int = 51,
    lora_alpha: float = 51.0,
) -> CompactFaithfulTRM:
    """Instantiate exact Track 1 arm starting from frozen `base_model`."""
    if arm == "frozen_base":
        m = copy.deepcopy(base_model)
        m.answer_net = m.net
        for p in m.parameters():
            p.requires_grad_(False)
        return m
    if arm in ("adamw_new_only", "adamw_replay_ce", "adamw_air"):
        m = copy.deepcopy(base_model)
        m.answer_net = m.net
        for p in m.parameters():
            p.requires_grad_(True)
        return m
    if arm == "lora_air":
        return wrap_trm_with_lora(base_model, rank=lora_rank, alpha=lora_alpha, freeze_base=True, seed=seed)
    if arm in ("width_growth_new_only", "width_growth_replay_ce", "width_growth_air"):
        return expand_trm_width_function_preserving(base_model, extra_ffn_per_layer=width_extra_ffn, seed=seed)
    if arm == "width_growth_frozen_core_air":
        return wrap_trm_with_frozen_core_width(base_model, extra_ffn_per_layer=width_extra_ffn, seed=seed)
    raise ValueError(f"Unknown Track 1 arm: {arm!r}")


# ---------------------------------------------------------------------------
# Strictly Disjoint Cohort Builders (Zero Overlap, Zero Sealed Access)
# ---------------------------------------------------------------------------
def build_track1_cohorts(keyring: SafeStagecraftKeyring) -> dict[str, Any]:
    """Build strictly disjoint DEV (560_000+) and Fresh Untouched Eval (670_000+, 780_000+) suites."""
    # DEV suite (learning curves only — never used for promotion!)
    dev_k3 = build_eval_suite(
        keyring,
        cohort="wa_dev_k3",
        root_start=560_000,
        structures=TRAIN_BASE_STRUCTURES,
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )  # 24
    dev_k4 = build_eval_suite(
        keyring,
        cohort="wa_dev_k4",
        root_start=562_000,
        structures=TRAIN_BASE_STRUCTURES,
        widths=(1, 2, 3),
        modes=("unique", "unsat"),
        n_per_cell=1,
        K=4,
    )  # 12
    dev_cases = dev_k3 + dev_k4  # 36

    # Strictly fresh untouched held-out confirmation suite (240 puzzles = 204 K=3 + 36 K=4)
    fresh_seen_nav = build_eval_suite(
        keyring,
        cohort="wa_fresh_seen_nav",
        root_start=670_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=3,
        K=3,
    )  # 108
    fresh_ood_auto = build_eval_suite(
        keyring,
        cohort="wa_fresh_ood_automaton",
        root_start=780_000,
        structures=(HELD_OUT_OOD_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=4,
        K=3,
    )  # 48
    fresh_ood_repair = build_eval_suite(
        keyring,
        cohort="wa_fresh_ood_repair",
        root_start=785_000,
        structures=(TRAIN_BASE_STRUCTURES[0], CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3, 4),
        modes=("repair_ok", "repair_unsat"),
        n_per_cell=2,
        K=3,
    )  # 48
    fresh_ood_k4 = build_eval_suite(
        keyring,
        cohort="wa_fresh_ood_k4",
        root_start=790_000,
        structures=(TRAIN_BASE_STRUCTURES[0], HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=2,
        K=4,
    )  # 36

    fresh_k3_all = fresh_seen_nav + fresh_ood_auto + fresh_ood_repair  # 204
    fresh_all_240 = fresh_k3_all + fresh_ood_k4  # 240
    fresh_panel = build_transition_panel(
        fresh_seen_nav[:40] + fresh_ood_auto[:24] + fresh_ood_repair[:24] + fresh_ood_k4[:24],
        max_samples_per_case=6,
        seed=9101,
    )

    dev_fps = {c.fingerprint for c in dev_cases}
    fresh_fps = {c.fingerprint for c in fresh_all_240}
    assert len(dev_fps & fresh_fps) == 0, "Track 1 DEV/FRESH fingerprint overlap!"
    assert keyring.sealed_confirm_attempts == 0, "Sealed confirm accessed!"

    return {
        "dev_k3": dev_k3,
        "dev_k4": dev_k4,
        "dev_cases": dev_cases,
        "fresh_seen_nav": fresh_seen_nav,
        "fresh_ood_auto": fresh_ood_auto,
        "fresh_ood_repair": fresh_ood_repair,
        "fresh_ood_k4": fresh_ood_k4,
        "fresh_k3_all": fresh_k3_all,
        "fresh_all_240": fresh_all_240,
        "fresh_panel": fresh_panel,
        "fresh_fps": fresh_fps,
        "dev_fps": dev_fps,
        "summary": {
            "dev_cases": len(dev_cases),
            "fresh_seen_nav_k3": len(fresh_seen_nav),
            "fresh_ood_automaton_k3": len(fresh_ood_auto),
            "fresh_ood_repair_k3": len(fresh_ood_repair),
            "fresh_k3_total": len(fresh_k3_all),
            "fresh_ood_k4": len(fresh_ood_k4),
            "fresh_combined_240": len(fresh_all_240),
            "fresh_panel_transitions": len(fresh_panel),
            "dev_fresh_fingerprint_overlap": 0,
            "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
        },
    }


def get_or_generate_matched_seed_pools(
    keyring: SafeStagecraftKeyring,
    *,
    seed: int,
    root_cfg: dict[str, int],
    n_new: int = 2560,
    n_retain: int = 768,
) -> dict[str, Any]:
    """Generate and cache finite, strictly matched (D_new, D_retain) tensor pools per seed.

    Every matched-data arm (Replay-CE & AIR) draws from the EXACT SAME finite tensors
    in the EXACT SAME per-step order. `automaton_promptbook` is strictly excluded from
    all training pools so OOD topology transfer remains 100% unseen.
    """
    cache_path = LOCAL_WORK_DIR / "matched_pools" / f"track1_pool_seed{seed}_new{n_new}_ret{n_retain}.pt"
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    structures = TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,)

    def _collect_pool(
        batcher: StreamingStagecraftBatcher,
        *,
        n_target: int,
        widths: tuple[int, ...],
        width_weights: tuple[float, ...],
        action_mix: tuple[float, float, float, float],
    ) -> dict[str, torch.Tensor]:
        inps, tgts, tids, masks = [], [], [], []
        got = 0
        while got < n_target:
            bs = min(32, n_target - got)
            b = batcher.next_batch(
                bs,
                widths=widths,
                width_weights=width_weights,
                structures=structures,
                refill_puzzles=4,
                action_mix=action_mix,
            )
            inps.append(b["input_ids"].to(dtype=torch.int16))
            tgts.append(b["target_ids"].to(dtype=torch.int16))
            tids.append(b["task_ids"].to(dtype=torch.int16))
            masks.append(b["loss_mask"].to(dtype=torch.float32))
            got += bs
        return {
            "input_ids": torch.cat(inps, dim=0)[:n_target],
            "target_ids": torch.cat(tgts, dim=0)[:n_target],
            "task_ids": torch.cat(tids, dim=0)[:n_target],
            "loss_mask": torch.cat(masks, dim=0)[:n_target],
            "end_root_index": batcher.next_root,
            "puzzles_generated": batcher.puzzles_generated,
        }

    # D_new = 50% K=4 4-take navigation/repair/UNSAT (W1-W3) + 50% K=3 hard W3-W4 repair/UNSAT
    n_k4 = n_new // 2
    n_hard_k3 = n_new - n_k4
    b_k4 = StreamingStagecraftBatcher(keyring, seed=seed + 1001, K=4, start_root_index=root_cfg["new_k4"])
    p_k4 = _collect_pool(
        b_k4,
        n_target=n_k4,
        widths=(1, 2, 3),
        width_weights=(0.30, 0.40, 0.30),
        action_mix=(0.62, 0.16, 0.11, 0.11),
    )
    b_hard = StreamingStagecraftBatcher(keyring, seed=seed + 2002, K=3, start_root_index=root_cfg["new_k3_hard"])
    p_hard = _collect_pool(
        b_hard,
        n_target=n_hard_k3,
        widths=(3, 4),
        width_weights=(0.45, 0.55),
        action_mix=(0.56, 0.20, 0.10, 0.14),
    )

    # Interleave K=4 and hard K=3 uniformly in D_new with deterministic permutation
    rng = np.random.default_rng(seed + 3003)
    perm = torch.from_numpy(rng.permutation(n_new)).long()
    pool_new = {
        "input_ids": torch.cat([p_k4["input_ids"], p_hard["input_ids"]], dim=0)[perm],
        "target_ids": torch.cat([p_k4["target_ids"], p_hard["target_ids"]], dim=0)[perm],
        "task_ids": torch.cat([p_k4["task_ids"], p_hard["task_ids"]], dim=0)[perm],
        "loss_mask": torch.cat([p_k4["loss_mask"], p_hard["loss_mask"]], dim=0)[perm],
        "n_k4": n_k4,
        "n_hard_k3": n_hard_k3,
        "puzzles_generated": p_k4["puzzles_generated"] + p_hard["puzzles_generated"],
        "end_roots": {"new_k4": p_k4["end_root_index"], "new_k3_hard": p_hard["end_root_index"]},
    }

    # D_retain = K=3 W1-W4 base Stage 4 distribution
    b_ret = StreamingStagecraftBatcher(keyring, seed=seed + 4004, K=3, start_root_index=root_cfg["retain_k3"])
    pool_ret = _collect_pool(
        b_ret,
        n_target=n_retain,
        widths=(1, 2, 3, 4),
        width_weights=(0.20, 0.25, 0.30, 0.25),
        action_mix=(0.68, 0.14, 0.09, 0.09),
    )

    payload = {
        "seed": seed,
        "root_cfg": root_cfg,
        "pool_new": pool_new,
        "pool_retain": pool_ret,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, cache_path)
    return payload


@torch.no_grad()
def precompute_teacher_sup_logits(
    model: CompactFaithfulTRM,
    pool: dict[str, torch.Tensor],
    *,
    device: torch.device,
    batch_size: int = 32,
    delta_or_adapter: Any = None,
) -> tuple[torch.Tensor, int, float]:
    """Compute teacher logits at `SUPERVISED_POSITIONS` (`[N, 26, V]`, FP16) + exact billed FLOPs."""
    model.eval()
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long, device=device)
    n = int(pool["input_ids"].shape[0])
    total_flops = 0
    chunks: list[torch.Tensor] = []

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with ActiveLoRAContext(model, delta_or_adapter):
        for i in range(0, n, batch_size):
            x = pool["input_ids"][i : i + batch_size].to(device=device, dtype=torch.long)
            tids = pool["task_ids"][i : i + batch_size].to(device=device, dtype=torch.long)
            total_flops += estimate_width_air_forward_flops(model, x.shape[0], SEQ_LEN)["forward_total_flops"]
            out = model(x, task_ids=tids)
            chunks.append(out.final_logits[:, pos_idx, :].detach().to(dtype=torch.float16).cpu())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_s = time.perf_counter() - t0
    return torch.cat(chunks, dim=0), int(total_flops), float(wall_s)


def _lr_cosine_by_flops(
    cum_flops: int,
    budget_flops: int,
    base_lr: float,
    *,
    warmup_frac: float = 0.06,
    min_ratio: float = 0.10,
) -> float:
    frac = min(1.0, max(0.0, float(cum_flops) / max(1.0, float(budget_flops))))
    if frac < warmup_frac:
        lr = base_lr * (frac / max(1e-6, warmup_frac))
    else:
        prog = (frac - warmup_frac) / max(1e-6, 1.0 - warmup_frac)
        cosine = 0.5 * (1.0 + math.cos(math.pi * prog))
        lr = base_lr * (min_ratio + (1.0 - min_ratio) * cosine)
    return float(max(base_lr * 0.05, lr))


def _slice_pool_batch(pool: dict[str, torch.Tensor], idx: np.ndarray, device: torch.device) -> dict[str, torch.Tensor]:
    t_idx = torch.as_tensor(idx, dtype=torch.long)
    return {
        "input_ids": pool["input_ids"][t_idx].to(device=device, dtype=torch.long),
        "target_ids": pool["target_ids"][t_idx].to(device=device, dtype=torch.long),
        "task_ids": pool["task_ids"][t_idx].to(device=device, dtype=torch.long),
        "loss_mask": pool["loss_mask"][t_idx].to(device=device, dtype=torch.float32),
    }


def _concat_batches(b1: dict[str, torch.Tensor], b2: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.cat([b1["input_ids"], b2["input_ids"]], dim=0),
        "target_ids": torch.cat([b1["target_ids"], b2["target_ids"]], dim=0),
        "task_ids": torch.cat([b1["task_ids"], b2["task_ids"]], dim=0),
        "loss_mask": torch.cat([b1["loss_mask"], b2["loss_mask"]], dim=0),
    }


# ---------------------------------------------------------------------------
# Track 1 Training Loop (Strictly Matched Data + Strictly Equal Cold FLOPs!)
# ---------------------------------------------------------------------------
def train_track1_arm_equal_cold_budget(
    *,
    arm: str,
    seed: int,
    base_model: CompactFaithfulTRM,
    pool_new: dict[str, torch.Tensor],
    pool_retain: dict[str, torch.Tensor],
    base_retain_sup_logits: torch.Tensor,
    teacher_precompute_flops: int,
    teacher_precompute_wall_s: float,
    dev_k3: list[EvalPuzzleCase],
    dev_k4: list[EvalPuzzleCase],
    dev_k3_base_mask: list[int],
    budget_flops: int,
    device: torch.device,
    hp: dict[str, Any],
    ckpt_out_path: Path,
) -> dict[str, Any]:
    """Train one Track 1 (arm, seed) strictly up to `budget_flops` (cold total billing)."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = build_track1_arm_model(
        arm,
        base_model,
        seed=seed,
        width_extra_ffn=int(hp["width_extra_ffn_per_layer"]),
        lora_rank=int(hp["lora_rank"]),
        lora_alpha=float(hp["lora_alpha"]),
    ).to(device)
    verify_shared_recursive_weights(model)

    is_frozen_core = arm in ("lora_air", "width_growth_frozen_core_air")
    is_new_only = arm in ("adamw_new_only", "width_growth_new_only")
    uses_air_kl = arm in ("adamw_air", "lora_air", "width_growth_air", "width_growth_frozen_core_air")

    # Record frozen-core base weight snapshot for exact 0.0 bit-drift verification!
    base_frozen_snapshot: dict[str, torch.Tensor] | None = None
    if arm == "width_growth_frozen_core_air":
        base_frozen_snapshot = {
            name: p.detach().cpu().clone()
            for name, p in model.named_parameters()
            if not p.requires_grad
        }

    base_lr = float(hp["lr_frozen_adapter"] if is_frozen_core else hp["lr_full_plasticity"])
    wd = float(hp["weight_decay"])
    grad_clip = float(hp["grad_clip"])
    halt_w = float(hp["halting_loss_weight"])
    lambda_kl = float(hp["air_lambda_kl"])
    act_kl_w = float(hp["air_action_kl_weight"])

    ledger = WidthAIRBudgetLedger(budget_flops=budget_flops)
    if uses_air_kl:
        # STRICT COLD BILLING: AIR pays the exact frozen-base teacher logit pass out of its 65.0 TFLOPs!
        ledger.charge_teacher_precompute(
            teacher_precompute_flops,
            teacher_precompute_wall_s,
            note="frozen_base_retain_sup_logits_N768",
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=wd)

    # Identical deterministic batch index RNG across ALL arms for the same seed!
    rng_new = np.random.default_rng(seed * 1000 + 17)
    rng_ret = np.random.default_rng(seed * 1000 + 29)
    n_new = int(pool_new["input_ids"].shape[0])
    n_ret = int(pool_retain["input_ids"].shape[0])
    mb = 16
    half_mb = mb // 2

    step_flops = estimate_width_air_train_step_flops(model, batch_size=mb, seq_len=SEQ_LEN)["train_step_total_flops"]

    def _diag_dev_point(tag: str) -> dict[str, Any]:
        eval_m = merge_parallel_swiglu_extension_to_dense(model) if arm == "width_growth_frozen_core_air" else model
        ro3 = evaluate_closed_loop_rollouts_device(
            eval_m, dev_k3, device=device, max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200}, batch_size=32
        )
        ro4 = evaluate_closed_loop_rollouts_device(
            eval_m, dev_k4, device=device, max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200}, batch_size=32
        )
        if eval_m is not model:
            del eval_m
        ledger.record_diagnostic_logging(ro3["executed_flops"] + ro4["executed_flops"])
        s3 = ro3["per_case_scores"]
        ret_hits = [s for s, m in zip(s3, dev_k3_base_mask) if m == 1]
        return {
            "tag": tag,
            "step": ledger.train_steps,
            "cum_billed_tflops": round(ledger.total_billed_flops / 1e12, 4),
            "dev_k3_solve": ro3["full_trajectory_correctness"],
            "dev_k3_retention": round(float(np.mean(ret_hits)) if ret_hits else 1.0, 5),
            "dev_k4_solve": ro4["full_trajectory_correctness"],
        }

    learning_curve: list[dict[str, Any]] = [_diag_dev_point("step0")]
    next_diag_tflops = 16.0
    run_loss_sum = 0.0
    run_kl_sum = 0.0
    run_cnt = 0

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    while ledger.can_afford(step_flops):
        cur_lr = _lr_cosine_by_flops(ledger.total_billed_flops, budget_flops, base_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if is_new_only:
            idx_n = rng_new.integers(0, n_new, size=mb)
            batch = _slice_pool_batch(pool_new, idx_n, device)
            idx_r = None
        else:
            idx_n = rng_new.integers(0, n_new, size=half_mb)
            idx_r = rng_ret.integers(0, n_ret, size=half_mb)
            batch = _concat_batches(
                _slice_pool_batch(pool_new, idx_n, device),
                _slice_pool_batch(pool_retain, idx_r, device),
            )

        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = model(batch["input_ids"], task_ids=batch["task_ids"])
        loss, _ = compute_stagecraft_trm_loss(out, batch, halting_loss_weight=halt_w)

        kl_val = 0.0
        if uses_air_kl and idx_r is not None:
            t_logits_r = base_retain_sup_logits[torch.as_tensor(idx_r, dtype=torch.long)]
            kl_loss, kl_info = compute_air_kl_loss(
                out.final_logits[half_mb:],
                t_logits_r,
                temperature=1.0,
                action_weight=act_kl_w,
            )
            loss = loss + lambda_kl * kl_loss
            kl_val = kl_info["kl_total"]

        loss.backward()
        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0

        ledger.charge_train_step(step_flops, dt)
        run_loss_sum += float(loss.detach().item())
        run_kl_sum += float(kl_val)
        run_cnt += 1

        cum_tf = ledger.total_billed_flops / 1e12
        if cum_tf >= next_diag_tflops:
            pt = _diag_dev_point(f"diag_{cum_tf:.1f}TF")
            pt["train_loss"] = round(run_loss_sum / max(1, run_cnt), 5)
            pt["air_kl"] = round(run_kl_sum / max(1, run_cnt), 5)
            learning_curve.append(pt)
            run_loss_sum = 0.0
            run_kl_sum = 0.0
            run_cnt = 0
            next_diag_tflops += 16.0

    final_dev = _diag_dev_point("final")
    final_dev["train_loss"] = round(run_loss_sum / max(1, run_cnt), 5) if run_cnt > 0 else None
    final_dev["air_kl"] = round(run_kl_sum / max(1, run_cnt), 5) if run_cnt > 0 else None
    learning_curve.append(final_dev)

    # Verify exact 0.0 frozen-core drift and lossless dense merge parity!
    frozen_core_max_drift = 0.0
    merge_max_diff = 0.0
    if base_frozen_snapshot is not None:
        for name, p in model.named_parameters():
            if name in base_frozen_snapshot:
                diff = float((p.detach().cpu() - base_frozen_snapshot[name]).abs().max().item())
                frozen_core_max_drift = max(frozen_core_max_drift, diff)
        assert frozen_core_max_drift == 0.0, f"Frozen core drifted by {frozen_core_max_drift}!"

    param_info_train = count_width_air_parameters(model)

    # Losslessly merge ParallelSwiGLUExtension to standard dense CompactFaithfulTRM before saving!
    model_to_save = model
    if arm == "width_growth_frozen_core_air":
        model.eval()
        merged = merge_parallel_swiglu_extension_to_dense(model)
        merged.eval()
        with torch.no_grad():
            test_x = pool_retain["input_ids"][:8].to(device=device, dtype=torch.long)
            test_t = pool_retain["task_ids"][:8].to(device=device, dtype=torch.long)
            o1 = model(test_x, task_ids=test_t).final_logits
            o2 = merged(test_x, task_ids=test_t).final_logits
            merge_max_diff = float((o1 - o2).abs().max().item())
        assert merge_max_diff < 1e-4, f"ParallelSwiGLU merge discrepancy: {merge_max_diff}"
        model_to_save = merged

    ckpt_out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_ck = ckpt_out_path.with_suffix(".pt.tmp")
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "merged_dense": arm == "width_growth_frozen_core_air",
            "spec": model_to_save.spec.to_dict(),
            "width_extra_ffn": int(hp["width_extra_ffn_per_layer"]),
            "lora_rank": int(hp["lora_rank"]),
            "lora_alpha": float(hp["lora_alpha"]),
            "state_dict": {k: v.detach().cpu().to(dtype=torch.float32) for k, v in model_to_save.state_dict().items()},
        },
        tmp_ck,
    )
    os.replace(tmp_ck, ckpt_out_path)

    peak_vram_mib = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2) if device.type == "cuda" else 0.0
    rss_mib = round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2)

    del model, model_to_save, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()

    return {
        "arm": arm,
        "seed": seed,
        "params_train": param_info_train,
        "budget_ledger": ledger.to_dict(),
        "learning_curve": learning_curve,
        "final_dev": final_dev,
        "frozen_core_max_bit_drift": frozen_core_max_drift,
        "lossless_dense_merge_max_abs_diff": round(merge_max_diff, 8),
        "peak_vram_mib": peak_vram_mib,
        "rss_mib": rss_mib,
        "checkpoint_rel": ckpt_out_path.name,
    }


def load_track1_arm_checkpoint(ckpt_path: Path, base_model: CompactFaithfulTRM) -> CompactFaithfulTRM:
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arm = saved["arm"]
    seed = int(saved["seed"])
    if saved.get("merged_dense", False):
        model = CompactFaithfulTRM(CompactTRMSpec.from_dict(saved["spec"]))
    else:
        model = build_track1_arm_model(
            arm,
            base_model,
            seed=seed,
            width_extra_ffn=int(saved.get("width_extra_ffn", 98)),
            lora_rank=int(saved.get("lora_rank", 51)),
            lora_alpha=float(saved.get("lora_alpha", 51.0)),
        )
    model.load_state_dict(saved["state_dict"])
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


# ---------------------------------------------------------------------------
# Phase 0: CPU Preflight
# ---------------------------------------------------------------------------
def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    device = torch.device("cpu")
    torch.set_num_threads(1)

    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["parent_pins"]["primary_checkpoint"],
        prereg["parent_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    base_5m.eval()

    kr = SafeStagecraftKeyring()
    cohorts = build_track1_cohorts(kr)
    hp = prereg["track1_continual_retention_tournament"]["hyperparameters"]

    # 1. Exact Step-0 Function Preservation & Lossless Merge Audit
    print("[PREFLIGHT] Step 1/4: Verifying step-0 function preservation & lossless merge parity...", flush=True)
    probe_b = collate_transition_samples(cohorts["fresh_panel"][:8])
    with torch.no_grad():
        base_out = base_5m(probe_b["input_ids"], task_ids=probe_b["task_ids"]).final_logits

    fn_pres_audit: dict[str, float] = {}
    for arm in ("lora_air", "width_growth_air", "width_growth_frozen_core_air"):
        m = build_track1_arm_model(
            arm,
            base_5m,
            seed=101,
            width_extra_ffn=int(hp["width_extra_ffn_per_layer"]),
            lora_rank=int(hp["lora_rank"]),
            lora_alpha=float(hp["lora_alpha"]),
        )
        m.eval()
        with torch.no_grad():
            o = m(probe_b["input_ids"], task_ids=probe_b["task_ids"]).final_logits
        fn_pres_audit[arm] = float((o - base_out).abs().max().item())
        assert fn_pres_audit[arm] == 0.0, f"Step-0 function preservation violated on {arm}: {fn_pres_audit[arm]}"
        if arm == "width_growth_frozen_core_air":
            merged = merge_parallel_swiglu_extension_to_dense(m)
            with torch.no_grad():
                om = merged(probe_b["input_ids"], task_ids=probe_b["task_ids"]).final_logits
            fn_pres_audit["merged_dense_step0_diff"] = float((om - base_out).abs().max().item())
            assert fn_pres_audit["merged_dense_step0_diff"] == 0.0

    # 2. Exact Param, MDL, & FLOP Inventory across all 9 arms
    print("[PREFLIGHT] Step 2/4: Exact parameter, zstd-19 MDL & FLOP inventory across all 9 arms...", flush=True)
    base_mdl = serialize_model_canonical_zstd19(base_5m, {"arm": "frozen_base", **base_5m.spec.to_dict()})
    teacher_precomp_flops = estimate_width_air_forward_flops(base_5m, 768, SEQ_LEN)["forward_total_flops"]
    arm_inventory: dict[str, Any] = {}
    for arm in TRACK1_ALL_ARMS:
        m = build_track1_arm_model(
            arm,
            base_5m,
            seed=101,
            width_extra_ffn=int(hp["width_extra_ffn_per_layer"]),
            lora_rank=int(hp["lora_rank"]),
            lora_alpha=float(hp["lora_alpha"]),
        )
        p_info = count_width_air_parameters(m)
        m_deploy = merge_parallel_swiglu_extension_to_dense(m) if arm == "width_growth_frozen_core_air" else m
        f_b1 = estimate_width_air_forward_flops(m_deploy, 1, SEQ_LEN)["forward_total_flops"]
        f_step = estimate_width_air_train_step_flops(m, 16, SEQ_LEN)["train_step_total_flops"]
        uses_air = arm in ("adamw_air", "lora_air", "width_growth_air", "width_growth_frozen_core_air")
        rem_flops = int(65e12) - (teacher_precomp_flops if uses_air else 0)
        mdl = base_mdl if arm in ("frozen_base", "adamw_new_only", "adamw_replay_ce", "adamw_air") else (
            serialize_model_canonical_zstd19(m_deploy, {"arm": arm, **m_deploy.spec.to_dict()})
        )
        arm_inventory[arm] = {
            "params_train": p_info,
            "deploy_unique_params": count_width_air_parameters(m_deploy)["unique_params"],
            "mdl": mdl,
            "deploy_fwd_flops_b1": int(f_b1),
            "train_step_flops_b16": int(f_step),
            "cold_teacher_precompute_flops": int(teacher_precomp_flops if uses_air else 0),
            "est_steps_in_65_tflops_cold": int(rem_flops // max(1, f_step)) if arm != "frozen_base" else 0,
        }
        del m, m_deploy
    gc.collect()

    # 3. Pre-generate deterministic 3-seed matched pools on CPU (0 MiB GPU!)
    print("[PREFLIGHT] Step 3/4: Pre-generating matched (D_new, D_retain) pools for seeds 101/202/303...", flush=True)
    t1_cfg = prereg["track1_continual_retention_tournament"]
    pool_meta: dict[str, Any] = {}
    for seed in t1_cfg["seeds"]:
        tp0 = time.perf_counter()
        rcfg = t1_cfg["training_root_bands"][f"seed_{seed}"]
        p = get_or_generate_matched_seed_pools(
            kr,
            seed=int(seed),
            root_cfg=rcfg,
            n_new=int(t1_cfg["matched_pool_sizes_per_seed"]["n_new_transitions"]),
            n_retain=int(t1_cfg["matched_pool_sizes_per_seed"]["n_retain_transitions"]),
        )
        pool_meta[str(seed)] = {
            "n_new": int(p["pool_new"]["input_ids"].shape[0]),
            "n_retain": int(p["pool_retain"]["input_ids"].shape[0]),
            "new_puzzles": int(p["pool_new"]["puzzles_generated"]),
            "retain_puzzles": int(p["pool_retain"]["puzzles_generated"]),
            "wall_s": round(time.perf_counter() - tp0, 2),
        }
        print(f"  -> seed={seed}: new={pool_meta[str(seed)]['n_new']} ret={pool_meta[str(seed)]['n_retain']} ({pool_meta[str(seed)]['wall_s']:.1f}s)", flush=True)

    # 4. Verify 16-pair Track 2 graph is strictly 4-regular (balanced) & run 2-step CPU smoke test
    print("[PREFLIGHT] Step 4/4: Balanced 16-pair graph check + 2-step CPU smoke test...", flush=True)
    deg: dict[str, int] = {}
    for a, b in TRACK2_BALANCED_16_PAIRS:
        assert a != b
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    assert len(TRACK2_BALANCED_16_PAIRS) == 16 and len(set(TRACK2_BALANCED_16_PAIRS)) == 16
    assert len(deg) == 8 and all(v == 4 for v in deg.values()), f"Track 2 pairs not 4-regular: {deg}"

    p101 = get_or_generate_matched_seed_pools(kr, seed=101, root_cfg=t1_cfg["training_root_bands"]["seed_101"])
    tiny_ret = {k: v[:4] for k, v in p101["pool_retain"].items() if isinstance(v, torch.Tensor)}
    tiny_t_logits, _, _ = precompute_teacher_sup_logits(base_5m, tiny_ret, device=device, batch_size=4)
    smoke: dict[str, Any] = {}
    for s_arm in ("adamw_air", "lora_air", "width_growth_air", "width_growth_frozen_core_air"):
        m = build_track1_arm_model(s_arm, base_5m, seed=101)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=5e-4, weight_decay=0.01)
        snap = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
        losses = []
        for _ in range(2):
            b_n = _slice_pool_batch(p101["pool_new"], np.array([0, 1, 2, 3]), device)
            b_r = _slice_pool_batch(p101["pool_retain"], np.array([0, 1, 2, 3]), device)
            b_all = _concat_batches(b_n, b_r)
            opt.zero_grad()
            o = m(b_all["input_ids"], task_ids=b_all["task_ids"])
            l_trm, _ = compute_stagecraft_trm_loss(o, b_all)
            l_kl, _ = compute_air_kl_loss(o.final_logits[4:], tiny_t_logits)
            l = l_trm + 0.5 * l_kl
            l.backward()
            opt.step()
            losses.append(round(float(l.detach().item()), 5))
        max_drift = max((float((p.detach() - snap[n]).abs().max().item()) for n, p in m.named_parameters() if n in snap), default=0.0)
        smoke[s_arm] = {"losses": losses, "finite": all(math.isfinite(x) for x in losses), "frozen_drift": max_drift}
        assert max_drift == 0.0, f"Frozen param drifted on {s_arm}: {max_drift}"
        del m, opt
    gc.collect()

    assert kr.sealed_confirm_attempts == 0

    receipt = seal_receipt_sha256(
        {
            "study": "WIDTH-AIR-TRM-01",
            "phase": "phase0_cpu_preflight",
            "checkpoint_sha256": prereg["parent_pins"]["primary_checkpoint_sha256"],
            "cohort_summary": cohorts["summary"],
            "step0_function_preservation_max_abs_diff": fn_pres_audit,
            "teacher_precompute_tflops_n768": round(teacher_precomp_flops / 1e12, 5),
            "arm_inventory_track1": arm_inventory,
            "matched_pools_meta": pool_meta,
            "track2_pair_degrees": deg,
            "cpu_smoke_2steps": smoke,
            "peak_rss_mib": round(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024), 2),
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase0_preflight.json", receipt)
    print(
        f"[PREFLIGHT DONE] step0_diff=0.0 | teacher_pass={receipt['teacher_precompute_tflops_n768']:.3f}TF | "
        f"pools=3x(2560+768) | track2_pairs=16(4-reg) | rss={receipt['peak_rss_mib']:.0f}MiB",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Phase 1: Track 1 Training (8 Trained Arms x 3 Seeds @ 65.0 TFLOPs Cold)
# ---------------------------------------------------------------------------
def run_track1_train(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    t1 = prereg["track1_continual_retention_tournament"]
    hp = t1["hyperparameters"]
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["parent_pins"]["primary_checkpoint"],
        prereg["parent_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    kr = SafeStagecraftKeyring()
    cohorts = build_track1_cohorts(kr)

    # Pre-evaluate frozen base on DEV K=3 to get retention mask
    base_dev = copy.deepcopy(base_5m).to(device)
    ro_dev_k3 = evaluate_closed_loop_rollouts_device(
        base_dev, cohorts["dev_k3"], device=device, max_steps_by_w={1: 20, 2: 52, 3: 120, 4: 200}, batch_size=32
    )
    dev_k3_base_mask = list(ro_dev_k3["per_case_scores"])
    del base_dev

    budget_flops = int(round(float(t1["equal_cold_total_budget_tflops"]) * 1e12))
    seeds = [int(s) for s in t1["seeds"]]
    runs_path = RECEIPTS_DIR / "phase1_track1_train.json"
    runs_by_key: dict[str, Any] = {}
    if runs_path.exists() and not args.force:
        runs_by_key = dict(json.loads(runs_path.read_text(encoding="utf-8")).get("runs", {}))

    t_all0 = time.perf_counter()
    for seed in seeds:
        rcfg = t1["training_root_bands"][f"seed_{seed}"]
        pools = get_or_generate_matched_seed_pools(
            kr,
            seed=seed,
            root_cfg=rcfg,
            n_new=int(t1["matched_pool_sizes_per_seed"]["n_new_transitions"]),
            n_retain=int(t1["matched_pool_sizes_per_seed"]["n_retain_transitions"]),
        )
        # Precompute frozen-base teacher logits ONCE on device for this seed's D_retain & capture exact FLOPs/wall!
        base_gpu = copy.deepcopy(base_5m).to(device)
        base_ret_logits, t_flops, t_wall = precompute_teacher_sup_logits(
            base_gpu, pools["pool_retain"], device=device, batch_size=32
        )
        del base_gpu
        print(
            f"[TRACK1 TRAIN] seed={seed}: precomputed frozen-base retain logits ({t_flops/1e12:.3f} TF, {t_wall:.2f}s)",
            flush=True,
        )

        for arm in TRACK1_TRAINED_ARMS:
            key = f"{arm}__seed{seed}"
            ck_path = LOCAL_WORK_DIR / "track1_arms" / f"{key}.pt"
            if key in runs_by_key and ck_path.exists() and not args.force:
                print(f"  [SKIP] {key} already completed", flush=True)
                continue
            print(f"  [RUN] {key} (cold budget={budget_flops/1e12:.1f} TF)...", flush=True)
            res = train_track1_arm_equal_cold_budget(
                arm=arm,
                seed=seed,
                base_model=base_5m,
                pool_new=pools["pool_new"],
                pool_retain=pools["pool_retain"],
                base_retain_sup_logits=base_ret_logits,
                teacher_precompute_flops=t_flops,
                teacher_precompute_wall_s=t_wall,
                dev_k3=cohorts["dev_k3"],
                dev_k4=cohorts["dev_k4"],
                dev_k3_base_mask=dev_k3_base_mask,
                budget_flops=budget_flops,
                device=device,
                hp=hp,
                ckpt_out_path=ck_path,
            )
            runs_by_key[key] = res
            bl = res["budget_ledger"]
            fd = res["final_dev"]
            print(
                f"    -> {key}: steps={bl['train_steps']} billed={bl['total_billed_tflops']:.2f}TF "
                f"(teacher={bl['teacher_precompute_tflops']:.2f}TF) | "
                f"dev_k3={fd['dev_k3_solve']:.3f} dev_ret={fd['dev_k3_retention']:.3f} dev_k4={fd['dev_k4_solve']:.3f} | "
                f"wall={bl['total_billed_wall_s']:.1f}s vram={res['peak_vram_mib']:.0f}MiB",
                flush=True,
            )
            partial = seal_receipt_sha256(
                {
                    "study": "WIDTH-AIR-TRM-01",
                    "phase": "phase1_track1_train",
                    "device": str(device),
                    "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                    "cold_budget_tflops": budget_flops / 1e12,
                    "seeds": seeds,
                    "sealed_confirm_attempts": kr.sealed_confirm_attempts,
                    "runs": runs_by_key,
                }
            )
            atomic_write_json(runs_path, partial)

    print(f"[TRACK1 TRAIN COMPLETE] wall={time.perf_counter()-t_all0:.1f}s", flush=True)
    return json.loads(runs_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Phase 2: Track 1 Fresh 240-Root Evaluation, Pareto Frontier & Gates 1/2a/2b
# ---------------------------------------------------------------------------
def run_track1_eval(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    t1 = prereg["track1_continual_retention_tournament"]
    seeds = [int(s) for s in t1["seeds"]]
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    train_rec = json.loads((RECEIPTS_DIR / "phase1_track1_train.json").read_text(encoding="utf-8"))
    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["parent_pins"]["primary_checkpoint"],
        prereg["parent_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    kr = SafeStagecraftKeyring()
    cohorts = build_track1_cohorts(kr)

    def _eval_model(model: CompactFaithfulTRM, label: str, base_k3_scores: list[int] | None) -> dict[str, Any]:
        model = model.to(device)
        model.eval()
        ro_seen = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_seen_nav"], device=device, batch_size=32)
        ro_auto = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_auto"], device=device, batch_size=32)
        ro_rep = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_repair"], device=device, batch_size=32)
        ro_k4 = evaluate_closed_loop_rollouts_device(model, cohorts["fresh_ood_k4"], device=device, batch_size=32)
        tr_fresh = evaluate_transition_panel_device(model, cohorts["fresh_panel"], device=device, batch_size=32)
        cf_fresh = evaluate_yz_causal_fidelity_device(model, cohorts["fresh_panel"], device=device, n_pairs=64, seed=7101)
        lat = measure_b1_step_latency_ms(model, device=device, n_warmup=5, n_iters=30)

        k3_scores = ro_seen["per_case_scores"] + ro_auto["per_case_scores"] + ro_rep["per_case_scores"]
        k4_scores = ro_k4["per_case_scores"]
        all_240_scores = k3_scores + k4_scores

        s_seen = ro_seen["full_trajectory_correctness"]
        s_auto = ro_auto["full_trajectory_correctness"]
        s_rep = ro_rep["full_trajectory_correctness"]
        s_k4 = ro_k4["full_trajectory_correctness"]
        worst_slice = round(min(s_seen, s_auto, s_rep, s_k4), 5)
        macro_4slice = round(0.25 * (s_seen + s_auto + s_rep + s_k4), 5)

        ref_mask = k3_scores if base_k3_scores is None else base_k3_scores
        ret_hits = [s for s, m in zip(k3_scores, ref_mask) if m == 1]
        rec_hits = [s for s, m in zip(k3_scores, ref_mask) if m == 0]
        retention_rate = round(float(np.mean(ret_hits)) if ret_hits else 1.0, 5)
        recovery_rate = round(float(np.mean(rec_hits)) if rec_hits else 0.0, 5)

        p_info = count_width_air_parameters(model)
        fwd_b1 = estimate_width_air_forward_flops(model, 1, SEQ_LEN)["forward_total_flops"]
        model_cpu = model.cpu()
        mdl = serialize_model_canonical_zstd19(model_cpu, {"label": label, **model_cpu.spec.to_dict()})

        def _strip(ro: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in ro.items() if k != "per_case_records"}

        return {
            "label": label,
            "params": p_info,
            "mdl": mdl,
            "fwd_flops_b1": int(fwd_b1),
            "b1_latency": lat,
            "combined_240_exact_solve": round(float(np.mean(all_240_scores)), 5),
            "k3_204_exact_solve": round(float(np.mean(k3_scores)), 5),
            "k4_36_exact_solve": round(float(np.mean(k4_scores)), 5),
            "base_k3_retention": retention_rate,
            "k3_residual_recovery": recovery_rate,
            "worst_slice_exact_solve": worst_slice,
            "macro_4slice_exact_solve": macro_4slice,
            "all_240_scores": all_240_scores,
            "k3_204_scores": k3_scores,
            "k4_36_scores": k4_scores,
            "fresh_seen_nav": _strip(ro_seen),
            "fresh_ood_automaton": _strip(ro_auto),
            "fresh_ood_repair": _strip(ro_rep),
            "fresh_ood_k4": _strip(ro_k4),
            "fresh_transition_panel": tr_fresh,
            "yz_causal_fidelity": cf_fresh,
        }

    print("[TRACK1 EVAL] Evaluating frozen_base on 240 strictly fresh untouched roots...", flush=True)
    ev_base = _eval_model(copy.deepcopy(base_5m), "frozen_base", None)
    base_k3_scores = list(ev_base["k3_204_scores"])
    base_ret_indices = [i for i, m in enumerate(base_k3_scores) if m == 1]
    print(
        f"  -> frozen_base: comb240={ev_base['combined_240_exact_solve']:.4f} "
        f"(seen={ev_base['fresh_seen_nav']['full_trajectory_correctness']:.3f}, "
        f"auto={ev_base['fresh_ood_automaton']['full_trajectory_correctness']:.3f}, "
        f"rep={ev_base['fresh_ood_repair']['full_trajectory_correctness']:.3f}, "
        f"k4={ev_base['k4_36_exact_solve']:.3f}, worst={ev_base['worst_slice_exact_solve']:.3f}, "
        f"n_base_solved_k3={len(base_ret_indices)}/204)",
        flush=True,
    )

    per_run: dict[str, Any] = {}
    arm_agg: dict[str, Any] = {
        "frozen_base": {
            "arm": "frozen_base",
            "n_seeds": 1,
            "combined_240_mean": ev_base["combined_240_exact_solve"],
            "combined_240_std": 0.0,
            "k3_204_mean": ev_base["k3_204_exact_solve"],
            "k4_36_mean": ev_base["k4_36_exact_solve"],
            "seen_nav_mean": ev_base["fresh_seen_nav"]["full_trajectory_correctness"],
            "ood_automaton_mean": ev_base["fresh_ood_automaton"]["full_trajectory_correctness"],
            "ood_repair_mean": ev_base["fresh_ood_repair"]["full_trajectory_correctness"],
            "base_k3_retention_mean": 1.0,
            "base_k3_retention_std": 0.0,
            "k3_residual_recovery_mean": 0.0,
            "worst_slice_mean": ev_base["worst_slice_exact_solve"],
            "worst_slice_std": 0.0,
            "macro_4slice_mean": ev_base["macro_4slice_exact_solve"],
            "yz_causal_margin_mean": ev_base["yz_causal_fidelity"]["yz_causal_margin"],
            "mirage_count": int(ev_base["yz_causal_fidelity"]["nk_gdl_mirage_detected"]),
            "unique_params": ev_base["params"]["unique_params"],
            "trainable_params": 0,
            "mdl_zstd19_bytes": ev_base["mdl"]["mdl_zstd19_bytes"],
            "mdl_zstd19_mib": ev_base["mdl"]["mdl_zstd19_mib"],
            "fwd_flops_b1": ev_base["fwd_flops_b1"],
            "b1_step_ms": ev_base["b1_latency"]["mean_step_ms"],
            "total_billed_tflops_mean": 0.0,
            "teacher_precompute_tflops_mean": 0.0,
            "train_steps_mean": 0.0,
            "scores_240_by_seed": [ev_base["all_240_scores"]],
            "scores_ret_by_seed": [[ev_base["k3_204_scores"][i] for i in base_ret_indices]],
            "scores_k4_by_seed": [ev_base["k4_36_scores"]],
            "worst_slice_by_seed": [ev_base["worst_slice_exact_solve"]],
        }
    }

    for arm in TRACK1_TRAINED_ARMS:
        s_evs = []
        s_240 = []
        s_ret = []
        s_k4 = []
        s_worst = []
        billed_tf = []
        teach_tf = []
        steps_l = []
        tr_params_l = []
        for seed in seeds:
            key = f"{arm}__seed{seed}"
            ck = LOCAL_WORK_DIR / "track1_arms" / f"{key}.pt"
            model = load_track1_arm_checkpoint(ck, base_5m)
            ev = _eval_model(model, key, base_k3_scores)
            tr_info = train_rec["runs"][key]
            bl = tr_info["budget_ledger"]
            ev["budget_ledger_summary"] = {k: v for k, v in bl.items() if k != "events"}
            per_run[key] = {k: v for k, v in ev.items() if not k.endswith("_scores")}
            s_evs.append(ev)
            s_240.append(ev["all_240_scores"])
            s_ret.append([ev["k3_204_scores"][i] for i in base_ret_indices])
            s_k4.append(ev["k4_36_scores"])
            s_worst.append(ev["worst_slice_exact_solve"])
            billed_tf.append(bl["total_billed_tflops"])
            teach_tf.append(bl["teacher_precompute_tflops"])
            steps_l.append(bl["train_steps"])
            tr_params_l.append(tr_info["params_train"]["trainable_params"])
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        def _ms(vals: list[float]) -> tuple[float, float]:
            arr = np.asarray(vals, dtype=np.float64)
            return round(float(arr.mean()), 5), round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 5)

        c240_m, c240_s = _ms([e["combined_240_exact_solve"] for e in s_evs])
        ret_m, ret_s = _ms([e["base_k3_retention"] for e in s_evs])
        wst_m, wst_s = _ms(s_worst)
        arm_agg[arm] = {
            "arm": arm,
            "n_seeds": len(seeds),
            "combined_240_mean": c240_m,
            "combined_240_std": c240_s,
            "k3_204_mean": round(float(np.mean([e["k3_204_exact_solve"] for e in s_evs])), 5),
            "k4_36_mean": round(float(np.mean([e["k4_36_exact_solve"] for e in s_evs])), 5),
            "seen_nav_mean": round(float(np.mean([e["fresh_seen_nav"]["full_trajectory_correctness"] for e in s_evs])), 5),
            "ood_automaton_mean": round(float(np.mean([e["fresh_ood_automaton"]["full_trajectory_correctness"] for e in s_evs])), 5),
            "ood_repair_mean": round(float(np.mean([e["fresh_ood_repair"]["full_trajectory_correctness"] for e in s_evs])), 5),
            "base_k3_retention_mean": ret_m,
            "base_k3_retention_std": ret_s,
            "k3_residual_recovery_mean": round(float(np.mean([e["k3_residual_recovery"] for e in s_evs])), 5),
            "worst_slice_mean": wst_m,
            "worst_slice_std": wst_s,
            "macro_4slice_mean": round(float(np.mean([e["macro_4slice_exact_solve"] for e in s_evs])), 5),
            "yz_causal_margin_mean": round(float(np.mean([e["yz_causal_fidelity"]["yz_causal_margin"] for e in s_evs])), 5),
            "mirage_count": int(sum(int(e["yz_causal_fidelity"]["nk_gdl_mirage_detected"]) for e in s_evs)),
            "unique_params": int(s_evs[0]["params"]["unique_params"]),
            "trainable_params": int(round(float(np.mean(tr_params_l)))),
            "mdl_zstd19_bytes": int(round(float(np.mean([e["mdl"]["mdl_zstd19_bytes"] for e in s_evs])))),
            "mdl_zstd19_mib": round(float(np.mean([e["mdl"]["mdl_zstd19_mib"] for e in s_evs])), 4),
            "fwd_flops_b1": int(s_evs[0]["fwd_flops_b1"]),
            "b1_step_ms": round(float(np.mean([e["b1_latency"]["mean_step_ms"] for e in s_evs])), 4),
            "total_billed_tflops_mean": round(float(np.mean(billed_tf)), 4),
            "teacher_precompute_tflops_mean": round(float(np.mean(teach_tf)), 4),
            "train_steps_mean": round(float(np.mean(steps_l)), 1),
            "scores_240_by_seed": s_240,
            "scores_ret_by_seed": s_ret,
            "scores_k4_by_seed": s_k4,
            "worst_slice_by_seed": s_worst,
        }
        print(
            f"  -> {arm:30s}: comb240={c240_m:.4f}±{c240_s:.3f} | k4={arm_agg[arm]['k4_36_mean']:.3f} "
            f"| ret={ret_m:.4f} | worst={wst_m:.4f} | b1={arm_agg[arm]['b1_step_ms']:.2f}ms",
            flush=True,
        )

    # Root-cluster paired bootstrap contrasts (5,000 resamples) + Holm-Bonferroni!
    contrast_specs = [
        # Gate 1: Architecture synergy (width_growth_air vs adamw_air, lora_air, frozen_core_air)
        ("g1_wg_air_vs_adamw_air__comb240", "width_growth_air", "adamw_air", "scores_240_by_seed"),
        ("g1_wg_air_vs_lora_air__comb240", "width_growth_air", "lora_air", "scores_240_by_seed"),
        ("g1_wg_air_vs_wg_fc_air__comb240", "width_growth_air", "width_growth_frozen_core_air", "scores_240_by_seed"),
        ("g1_wg_fc_air_vs_lora_air__comb240", "width_growth_frozen_core_air", "lora_air", "scores_240_by_seed"),
        # Gate 2a: Anti-forgetting vs new-only
        ("g2a_wg_air_vs_wg_new__ret", "width_growth_air", "width_growth_new_only", "scores_ret_by_seed"),
        ("g2a_wg_air_vs_wg_new__comb240", "width_growth_air", "width_growth_new_only", "scores_240_by_seed"),
        ("g2a_adamw_air_vs_adamw_new__ret", "adamw_air", "adamw_new_only", "scores_ret_by_seed"),
        # Gate 2b: AIR KL anchor vs matched-data Replay-CE
        ("g2b_wg_air_vs_wg_replay__ret", "width_growth_air", "width_growth_replay_ce", "scores_ret_by_seed"),
        ("g2b_wg_air_vs_wg_replay__comb240", "width_growth_air", "width_growth_replay_ce", "scores_240_by_seed"),
        ("g2b_adamw_air_vs_adamw_replay__ret", "adamw_air", "adamw_replay_ce", "scores_ret_by_seed"),
        ("g2b_wg_replay_vs_adamw_replay__comb240", "width_growth_replay_ce", "adamw_replay_ce", "scores_240_by_seed"),
        # K=4 capability checks
        ("diag_wg_air_vs_base__k4", "width_growth_air", "frozen_base", "scores_k4_by_seed"),
        ("diag_wg_replay_vs_base__k4", "width_growth_replay_ce", "frozen_base", "scores_k4_by_seed"),
    ]
    contrasts: dict[str, Any] = {}
    raw_ps: list[float] = []
    c_keys: list[str] = []
    for cid, a, b, mkey in contrast_specs:
        bs = paired_root_cluster_bootstrap(
            arm_agg[a][mkey], arm_agg[b][mkey], n_boot=5000, seed=9201
        )
        contrasts[cid] = {"arm_a": a, "arm_b": b, "metric": mkey, **bs}
        raw_ps.append(bs["p_value"])
        c_keys.append(cid)

    # Apply Holm-Bonferroni per preregistered gate family!
    g1_ids = ["g1_wg_air_vs_adamw_air__comb240", "g1_wg_air_vs_lora_air__comb240"]
    g2a_ids = ["g2a_wg_air_vs_wg_new__ret", "g2a_wg_air_vs_wg_new__comb240"]
    g2b_ids = ["g2b_wg_air_vs_wg_replay__ret", "g2b_wg_air_vs_wg_replay__comb240"]
    for fam in (g1_ids, g2a_ids, g2b_ids):
        phs = holm_bonferroni([contrasts[k]["p_value"] for k in fam])
        for k, ph in zip(fam, phs):
            contrasts[k]["p_holm_family"] = ph
            contrasts[k]["significant_family_05"] = bool(ph < 0.05)

    all_phs = holm_bonferroni(raw_ps)
    for k, ph in zip(c_keys, all_phs):
        contrasts[k]["p_holm_global"] = ph
        contrasts[k]["significant_global_05"] = bool(ph < 0.05)

    # Pareto frontiers (2D: solve vs latency; 3D: solve + retention + worst_slice; 6D full cost frontier)
    arms_list = list(TRACK1_ALL_ARMS)
    pts = [
        {
            "arm": a,
            "combined_240_exact_solve": arm_agg[a]["combined_240_mean"],
            "base_k3_retention": arm_agg[a]["base_k3_retention_mean"],
            "worst_slice_exact_solve": arm_agg[a]["worst_slice_mean"],
            "unique_params": float(arm_agg[a]["unique_params"]),
            "mdl_zstd19_bytes": float(arm_agg[a]["mdl_zstd19_bytes"]),
            "fwd_flops_b1": float(arm_agg[a]["fwd_flops_b1"]),
            "b1_step_ms": float(arm_agg[a]["b1_step_ms"]),
        }
        for a in arms_list
    ]
    p2d_idx = pareto_frontier_indices(
        pts, maximize_keys=("combined_240_exact_solve",), minimize_keys=("b1_step_ms",)
    )
    p3d_noncomp_idx = pareto_frontier_indices(
        pts,
        maximize_keys=("combined_240_exact_solve", "base_k3_retention", "worst_slice_exact_solve"),
        minimize_keys=("b1_step_ms",),
    )
    p6d_idx = pareto_frontier_indices(
        pts,
        maximize_keys=("combined_240_exact_solve", "base_k3_retention", "worst_slice_exact_solve"),
        minimize_keys=("unique_params", "mdl_zstd19_bytes", "fwd_flops_b1", "b1_step_ms"),
    )

    # Evaluate Preregistered Gates 1, 2a, 2b strictly!
    c_g1_ad = contrasts["g1_wg_air_vs_adamw_air__comb240"]
    c_g1_lo = contrasts["g1_wg_air_vs_lora_air__comb240"]
    gate1_pass = bool(
        c_g1_ad["delta"] > 0 and c_g1_ad["p_holm_family"] < 0.05 and c_g1_ad["seeds_positive"] >= 2
        and c_g1_lo["delta"] > 0 and c_g1_lo["p_holm_family"] < 0.05 and c_g1_lo["seeds_positive"] >= 2
        and arm_agg["width_growth_air"]["b1_step_ms"] < arm_agg["lora_air"]["b1_step_ms"]
    )

    c_g2a_ret = contrasts["g2a_wg_air_vs_wg_new__ret"]
    worst_pos_seeds = sum(
        1
        for wa, wn in zip(
            arm_agg["width_growth_air"]["worst_slice_by_seed"],
            arm_agg["width_growth_new_only"]["worst_slice_by_seed"],
        )
        if wa > wn
    )
    gate2a_pass = bool(
        c_g2a_ret["delta"] > 0 and c_g2a_ret["p_holm_family"] < 0.05 and c_g2a_ret["seeds_positive"] == 3
        and worst_pos_seeds == 3
    )

    c_g2b_ret = contrasts["g2b_wg_air_vs_wg_replay__ret"]
    c_g2b_c240 = contrasts["g2b_wg_air_vs_wg_replay__comb240"]
    gate2b_pass = bool(
        c_g2b_ret["delta"] > 0 and c_g2b_ret["p_holm_family"] < 0.05
        and c_g2b_c240["delta"] >= -0.015
    )

    # Strip raw per-seed score arrays from compact aggregate view? Keep compact lists in receipt for reproducibility!
    agg_clean = {
        a: {k: v for k, v in d.items() if not k.startswith("scores_")}
        for a, d in arm_agg.items()
    }

    receipt = seal_receipt_sha256(
        {
            "study": "WIDTH-AIR-TRM-01",
            "phase": "phase2_track1_eval_240_fresh",
            "device": str(device),
            "cohort_summary": cohorts["summary"],
            "n_base_solved_k3_for_retention": len(base_ret_indices),
            "arm_aggregates": agg_clean,
            "per_run_eval": per_run,
            "paired_root_cluster_contrasts": contrasts,
            "pareto_frontiers": {
                "2d_solve_vs_latency": [arms_list[i] for i in p2d_idx],
                "3d_noncompensatory_solve_ret_worst_vs_latency": [arms_list[i] for i in p3d_noncomp_idx],
                "6d_full_frontier": [arms_list[i] for i in p6d_idx],
            },
            "gate_verdicts": {
                "gate_1_architecture_synergy": "PASS" if gate1_pass else "FAIL",
                "gate_2a_anti_forgetting_vs_new_only": "PASS" if gate2a_pass else "FAIL",
                "gate_2b_air_kl_over_matched_replay_ce_cold": "PASS" if gate2b_pass else "FAIL",
                "track1_recommended_winner": (
                    "width_growth_air"
                    if (gate1_pass and gate2a_pass and gate2b_pass)
                    else (
                        "width_growth_replay_ce"
                        if arm_agg["width_growth_replay_ce"]["combined_240_mean"]
                        >= arm_agg["width_growth_air"]["combined_240_mean"]
                        else "width_growth_air"
                    )
                ),
            },
            "sealed_confirm_attempts": kr.sealed_confirm_attempts,
        }
    )
    atomic_write_json(RECEIPTS_DIR / "phase2_track1_eval.json", receipt)
    print(
        f"[TRACK1 EVAL DONE] Gate1={receipt['gate_verdicts']['gate_1_architecture_synergy']} | "
        f"Gate2a={receipt['gate_verdicts']['gate_2a_anti_forgetting_vs_new_only']} | "
        f"Gate2b={receipt['gate_verdicts']['gate_2b_air_kl_over_matched_replay_ce_cold']} | "
        f"Pareto3D={receipt['pareto_frontiers']['3d_noncompensatory_solve_ret_worst_vs_latency']}",
        flush=True,
    )
    return receipt


# ---------------------------------------------------------------------------
# Phase 3: Track 2 — Scaled 16-Pair Multi-Specialist Composition Tournament
# ---------------------------------------------------------------------------
def build_track2_cohorts(keyring: SafeStagecraftKeyring) -> dict[str, Any]:
    """Build strictly disjoint DEV (570_000+) and HOLDOUT (680_000+) suites across 8 specialists + retention."""
    dev_by_spec: dict[str, list[StagecraftTransitionSample]] = {}
    hold_by_spec: dict[str, list[StagecraftTransitionSample]] = {}
    hold_cases_by_spec: dict[str, list[EvalPuzzleCase]] = {}
    dev_fps: set[str] = set()
    hold_fps: set[str] = set()

    for idx, sp in enumerate(SPECIALIST_SPECS):
        sid = sp["id"]
        c_dev = build_eval_suite(
            keyring,
            cohort=f"wa_t2_dev_{sid}",
            root_start=570_000 + idx * 1_000,
            structures=sp["structures"],
            widths=sp["widths"],
            modes=sp["modes"],
            n_per_cell=2 if len(sp["widths"]) <= 2 else 1,
            K=sp["K"],
        )
        c_hold = build_eval_suite(
            keyring,
            cohort=f"wa_t2_hold_{sid}",
            root_start=680_000 + idx * 1_000,
            structures=sp["structures"],
            widths=sp["widths"],
            modes=sp["modes"],
            n_per_cell=1,
            K=sp["K"],
        )
        for c in c_dev:
            dev_fps.add(c.fingerprint)
        for c in c_hold:
            hold_fps.add(c.fingerprint)

        p_dev = build_transition_panel(c_dev, max_samples_per_case=12, seed=75100 + idx)
        p_hold = build_transition_panel(c_hold, max_samples_per_case=10, seed=76100 + idx)
        kf = sp["kind_filter"]
        if kf is not None:
            f_dev = [s for s in p_dev if s.action_kind == kf]
            f_hold = [s for s in p_hold if s.action_kind == kf]
            if len(f_dev) >= 16:
                p_dev = f_dev
            if len(f_hold) >= 12:
                p_hold = f_hold
        dev_by_spec[sid] = p_dev[:80]
        hold_by_spec[sid] = p_hold[:48]
        hold_cases_by_spec[sid] = c_hold[:8]

    ret_dev_cases = build_eval_suite(
        keyring,
        cohort="wa_t2_dev_retain",
        root_start=585_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    ret_hold_cases = build_eval_suite(
        keyring,
        cohort="wa_t2_hold_retain",
        root_start=692_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    for c in ret_dev_cases:
        dev_fps.add(c.fingerprint)
    for c in ret_hold_cases:
        hold_fps.add(c.fingerprint)

    assert len(dev_fps & hold_fps) == 0, "Track 2 DEV/HOLDOUT fingerprint overlap!"
    assert keyring.sealed_confirm_attempts == 0

    ret_dev_panel = build_transition_panel(ret_dev_cases, max_samples_per_case=6, seed=75900)[:96]
    ret_hold_panel = build_transition_panel(ret_hold_cases, max_samples_per_case=6, seed=76900)[:96]
    return {
        "dev_by_spec": dev_by_spec,
        "hold_by_spec": hold_by_spec,
        "hold_cases_by_spec": hold_cases_by_spec,
        "ret_dev_panel": ret_dev_panel,
        "ret_hold_panel": ret_hold_panel,
        "ret_hold_cases": ret_hold_cases[:12],
        "summary": {
            "n_dev_unique_fps": len(dev_fps),
            "n_hold_unique_fps": len(hold_fps),
            "dev_hold_overlap": 0,
            "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
        },
    }


def _panel_to_tensor_pool(panel: list[StagecraftTransitionSample]) -> dict[str, torch.Tensor]:
    b = collate_transition_samples(panel)
    return {
        "input_ids": b["input_ids"].to(dtype=torch.int16),
        "target_ids": b["target_ids"].to(dtype=torch.int16),
        "task_ids": b["task_ids"].to(dtype=torch.int16),
        "loss_mask": b["loss_mask"].to(dtype=torch.float32),
    }


@torch.no_grad()
def _eval_panel_action_acc_device(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    device: torch.device,
    delta_or_adapter: Any = None,
    batch_size: int = 32,
) -> dict[str, float]:
    model.eval()
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long, device=device)
    accs: list[int] = []
    f26s: list[int] = []
    with ActiveLoRAContext(model, delta_or_adapter):
        for i in range(0, len(panel), batch_size):
            b = collate_transition_samples(panel[i : i + batch_size])
            x = b["input_ids"].to(device)
            tids = b["task_ids"].to(device)
            tgts = b["target_ids"].to(device)
            out = model(x, task_ids=tids)
            act_lg = out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
            tgt_a = tgts[:, 0] - TOK_ACT_ASSIGN_BASE
            accs.extend((act_lg.argmax(dim=-1) == tgt_a).int().tolist())
            f26s.extend((out.final_logits[:, pos_idx, :].argmax(dim=-1) == tgts[:, pos_idx]).all(dim=-1).int().tolist())
    return {
        "action_acc": round(float(np.mean(accs)), 5),
        "full26_exact": round(float(np.mean(f26s)), 5),
    }


def _train_single_specialist_full_bptt_gpu(
    base_model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    *,
    device: torch.device,
    rank: int = 8,
    alpha: float = 16.0,
    budget_tflops: float = 12.0,
    seed: int = 42,
) -> LoRAWeightAdapter:
    """Train one genuinely distinct rank-8 specialist LoRA on frozen base via full R14 BPTT."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = copy.deepcopy(base_model).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = LoRAWeightAdapter(model, rank=rank, alpha=alpha, seed=seed).to(device)
    opt = torch.optim.AdamW(adapter.parameters(), lr=3.5e-3, weight_decay=1e-4)
    pool = _panel_to_tensor_pool(panel)
    n = int(pool["input_ids"].shape[0])
    mb = 16
    # Approximate frozen-core step FLOPs for specialist bank (all 8 specialists identical budget)
    step_flops = int(estimate_width_air_forward_flops(model, mb, SEQ_LEN)["forward_total_flops"] * 2.15)
    n_steps = max(20, int((budget_tflops * 1e12) // max(1, step_flops)))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=3.5e-4)

    with ActiveLoRAContext(model, adapter):
        for _ in range(n_steps):
            idx = rng.integers(0, n, size=min(mb, n))
            b = _slice_pool_batch(pool, idx, device)
            opt.zero_grad(set_to_none=True)
            out = model(b["input_ids"], task_ids=b["task_ids"])
            loss, _ = compute_stagecraft_trm_loss(out, b, halting_loss_weight=0.15)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.5)
            opt.step()
            sched.step()

    adapter.eval()
    adapter = adapter.cpu()
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return adapter


def _train_track2_pair_arm_cold_budget(
    *,
    arm: str,
    pair_idx: int,
    base_model: CompactFaithfulTRM,
    pool_a: dict[str, torch.Tensor],
    pool_b: dict[str, torch.Tensor],
    pool_ret: dict[str, torch.Tensor],
    teacher_a_logits: torch.Tensor,
    teacher_b_logits: torch.Tensor,
    teacher_ret_logits: torch.Tensor,
    teacher_precomp_flops: int,
    teacher_precomp_wall_s: float,
    budget_flops: int,
    device: torch.device,
    t2_cfg: dict[str, Any],
) -> tuple[CompactFaithfulTRM, dict[str, Any]]:
    """Train one Track 2 composition arm up to strict `budget_flops` (10.0 TFLOPs cold)."""
    seed = 8000 + pair_idx * 17
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    is_lora = arm.startswith("lora_")
    is_joint_only = arm == "lora_joint_sft"
    uses_air = arm.endswith("_air")

    if is_lora:
        model = wrap_trm_with_lora(
            base_model,
            rank=int(t2_cfg["lora_rank"]),
            alpha=float(t2_cfg["lora_alpha"]),
            freeze_base=True,
            seed=seed,
        ).to(device)
        base_lr = 1.8e-3
    else:
        model = expand_trm_width_function_preserving(
            base_model,
            extra_ffn_per_layer=int(t2_cfg["width_extra_ffn_per_layer"]),
            seed=seed,
        ).to(device)
        base_lr = 2.5e-4
    verify_shared_recursive_weights(model)

    ledger = WidthAIRBudgetLedger(budget_flops=budget_flops)
    if uses_air:
        # STRICT COLD BILLING: bill specialist A + specialist B + base retain teacher logit passes!
        ledger.charge_teacher_precompute(
            teacher_precomp_flops, teacher_precomp_wall_s, note="pair_specA_specB_baseRet_teachers"
        )

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=base_lr, weight_decay=0.01)

    rng_a = np.random.default_rng(seed + 101)
    rng_b = np.random.default_rng(seed + 202)
    rng_r = np.random.default_rng(seed + 303)
    na = int(pool_a["input_ids"].shape[0])
    nb = int(pool_b["input_ids"].shape[0])
    nr = int(pool_ret["input_ids"].shape[0])

    mb = 16
    step_flops = estimate_width_air_train_step_flops(model, batch_size=mb, seq_len=SEQ_LEN)["train_step_total_flops"]
    aw = t2_cfg["air_weights"]
    l_ret_ce = float(aw["lambda_retain_ce"])
    l_ret_kl = float(aw["lambda_retain_kl"])
    l_anti_kl = float(aw["lambda_anti_kl"])

    while ledger.can_afford(step_flops):
        cur_lr = _lr_cosine_by_flops(ledger.total_billed_flops, budget_flops, base_lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if is_joint_only:
            ia = rng_a.integers(0, na, size=8)
            ib = rng_b.integers(0, nb, size=8)
            batch = _concat_batches(_slice_pool_batch(pool_a, ia, device), _slice_pool_batch(pool_b, ib, device))
            ir = None
        else:
            # Exact B=16 split: 5 Slice_A + 5 Slice_B + 6 Slice_Retain (identical across Replay-CE and AIR!)
            ia = rng_a.integers(0, na, size=5)
            ib = rng_b.integers(0, nb, size=5)
            ir = rng_r.integers(0, nr, size=6)
            ba = _slice_pool_batch(pool_a, ia, device)
            bb = _slice_pool_batch(pool_b, ib, device)
            br = _slice_pool_batch(pool_ret, ir, device)
            batch = _concat_batches(_concat_batches(ba, bb), br)

        model.train()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        out = model(batch["input_ids"], task_ids=batch["task_ids"])

        if is_joint_only:
            loss, _ = compute_stagecraft_trm_loss(out, batch, halting_loss_weight=0.15)
        elif not uses_air:
            # Matched-data Replay-CE: exact same 5A + 5B + 6Ret batch, pure CE (no KL)!
            loss, _ = compute_stagecraft_trm_loss(out, batch, halting_loss_weight=0.15)
        else:
            # AIR: task CE on A+B + weighted retain CE + frozen-base KL on retain + specialist teacher KL on A & B
            out_ab = copy.copy(out)
            out_ab.logits_per_step = [lg[:10] for lg in out.logits_per_step]
            out_ab.halt_logits_per_step = [hl[:10] for hl in out.halt_logits_per_step]
            b_ab = {k: v[:10] for k, v in batch.items()}
            loss_ab, _ = compute_stagecraft_trm_loss(out_ab, b_ab, halting_loss_weight=0.15)

            out_r = copy.copy(out)
            out_r.logits_per_step = [lg[10:] for lg in out.logits_per_step]
            out_r.halt_logits_per_step = [hl[10:] for hl in out.halt_logits_per_step]
            b_r = {k: v[10:] for k, v in batch.items()}
            loss_r, _ = compute_stagecraft_trm_loss(out_r, b_r, halting_loss_weight=0.15)

            kl_ret, _ = compute_air_kl_loss(
                out.final_logits[10:], teacher_ret_logits[torch.as_tensor(ir, dtype=torch.long)]
            )
            kl_a, _ = compute_air_kl_loss(
                out.final_logits[:5], teacher_a_logits[torch.as_tensor(ia, dtype=torch.long)]
            )
            kl_b, _ = compute_air_kl_loss(
                out.final_logits[5:10], teacher_b_logits[torch.as_tensor(ib, dtype=torch.long)]
            )
            loss = loss_ab + l_ret_ce * loss_r + l_ret_kl * kl_ret + l_anti_kl * 0.5 * (kl_a + kl_b)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.5)
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        ledger.charge_train_step(step_flops, dt)

    model.eval()
    return model, ledger.to_dict()


def run_track2_composition(args: argparse.Namespace) -> dict[str, Any]:
    prereg = json.loads(PREREG_PATH.read_text(encoding="utf-8"))
    t2 = prereg["track2_scaled_16pair_composition"]
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)

    ckpt_5m = resolve_stagecraft_checkpoint(
        prereg["parent_pins"]["primary_checkpoint"],
        prereg["parent_pins"]["primary_checkpoint_sha256"],
    )
    base_5m, _ = load_base_checkpoint(ckpt_5m)
    base_sha = hash_model_weights_sha256(base_5m)
    kr = SafeStagecraftKeyring()
    cohorts = build_track2_cohorts(kr)

    t0 = time.perf_counter()
    rollout_caps = {1: 24, 2: 48, 3: 80, 4: 110}

    # 1. Train (or reload) M=8 single-domain Stagecraft specialists on GPU
    spec_cache = LOCAL_WORK_DIR / "track2_specialists_8.pt"
    base_gpu = copy.deepcopy(base_5m).to(device)
    if spec_cache.exists() and not args.force:
        cached_s = torch.load(spec_cache, map_location="cpu", weights_only=False)
        spec_factors = cached_s["spec_factors"]
        spec_records = cached_s["spec_records"]
        print("[TRACK2] Loaded cached M=8 Stagecraft specialists", flush=True)
    else:
        print("[TRACK2] Training M=8 distinct Stagecraft specialists (full R14 BPTT, 12 TF each)...", flush=True)
        spec_factors = {}
        spec_records = {}
        for idx, sp in enumerate(SPECIALIST_SPECS):
            sid = sp["id"]
            ts = time.perf_counter()
            base_home = _eval_panel_action_acc_device(base_gpu, cohorts["hold_by_spec"][sid], device)
            ad = _train_single_specialist_full_bptt_gpu(
                base_5m,
                cohorts["dev_by_spec"][sid],
                device=device,
                rank=int(t2["specialist_rank"]),
                budget_tflops=float(t2["specialist_train_tflops"]),
                seed=7000 + idx,
            )
            spec_factors[sid] = ad.export_factors()
            ad_gpu = ad.to(device)
            home_ev = _eval_panel_action_acc_device(base_gpu, cohorts["hold_by_spec"][sid], device, ad_gpu)
            spec_records[sid] = {
                "id": sid,
                "desc": sp["desc"],
                "home_base_acc": base_home["action_acc"],
                "home_spec_acc": home_ev["action_acc"],
                "home_acc_gain": round(home_ev["action_acc"] - base_home["action_acc"], 5),
                "wall_s": round(time.perf_counter() - ts, 2),
            }
            print(
                f"  [{sid:18s}] home_acc: {base_home['action_acc']:.3f} -> {home_ev['action_acc']:.3f} "
                f"({spec_records[sid]['home_acc_gain']:+.3f}) ({spec_records[sid]['wall_s']:.1f}s)",
                flush=True,
            )
        spec_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"spec_factors": spec_factors, "spec_records": spec_records}, spec_cache)

    # Precompute frozen-base & single-specialist teacher logits on DEV panels (+ exact FLOPs per panel!)
    ret_dev_pool = _panel_to_tensor_pool(cohorts["ret_dev_panel"])
    base_ret_logits, base_ret_flops, base_ret_wall = precompute_teacher_sup_logits(
        base_gpu, ret_dev_pool, device=device, batch_size=32
    )
    base_ret_hold_ev = _eval_panel_action_acc_device(base_gpu, cohorts["ret_hold_panel"], device)

    spec_dev_pools: dict[str, dict[str, torch.Tensor]] = {}
    spec_teacher_logits: dict[str, torch.Tensor] = {}
    spec_teacher_flops: dict[str, int] = {}
    spec_teacher_wall: dict[str, float] = {}
    for sid, fac in spec_factors.items():
        pool_s = _panel_to_tensor_pool(cohorts["dev_by_spec"][sid])
        spec_dev_pools[sid] = pool_s
        dw_gpu = {p: (s * (B @ A)).to(device) for p, (B, A, s) in fac.items()}
        lg_s, fl_s, ws_s = precompute_teacher_sup_logits(
            base_gpu, pool_s, device=device, batch_size=32, delta_or_adapter=dw_gpu
        )
        spec_teacher_logits[sid] = lg_s
        spec_teacher_flops[sid] = fl_s
        spec_teacher_wall[sid] = ws_s

    # 2. Run 16-Pair Balanced Composition Tournament (resumable per pair!)
    out_path = RECEIPTS_DIR / "phase3_track2_composition.json"
    completed_pairs: dict[str, Any] = {}
    if out_path.exists() and not args.force:
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        for rec in prev.get("per_pair_records", []):
            completed_pairs[rec["pair_id"]] = rec

    pair_budget_flops = int(round(float(t2["per_pair_cold_budget_tflops"]) * 1e12))
    per_pair_records: list[dict[str, Any]] = []

    print(f"\n[TRACK2] Running 16-pair matched-data / 10.0 TF cold composition tournament...", flush=True)
    for pi, (sa, sb) in enumerate(TRACK2_BALANCED_16_PAIRS):
        pair_id = f"{sa}__{sb}"
        if pair_id in completed_pairs and not args.force:
            per_pair_records.append(completed_pairs[pair_id])
            print(f"  [SKIP {pi+1:2d}/16] {pair_id}", flush=True)
            continue

        hold_a = cohorts["hold_by_spec"][sa]
        hold_b = cohorts["hold_by_spec"][sb]
        hold_r = cohorts["ret_hold_panel"]
        ro_cases = (
            list(cohorts["hold_cases_by_spec"][sa][:4])
            + list(cohorts["hold_cases_by_spec"][sb][:4])
            + list(cohorts["ret_hold_cases"][:4])
        )  # 12 puzzles/pair x 16 pairs = 192 rollouts/arm!

        # Cold teacher precompute FLOPs billed to every AIR arm for this pair
        pair_teacher_flops = base_ret_flops + spec_teacher_flops[sa] + spec_teacher_flops[sb]
        pair_teacher_wall = base_ret_wall + spec_teacher_wall[sa] + spec_teacher_wall[sb]

        pair_res: dict[str, Any] = {"pair_id": pair_id, "spec_a": sa, "spec_b": sb, "methods": {}}
        base_m3 = 0.0
        base_ret_acc = base_ret_hold_ev["action_acc"]

        for arm in TRACK2_ARMS:
            if arm == "frozen_base":
                ev_a = _eval_panel_action_acc_device(base_gpu, hold_a, device)
                ev_b = _eval_panel_action_acc_device(base_gpu, hold_b, device)
                ev_r = base_ret_hold_ev
                ro = evaluate_closed_loop_rollouts_device(base_gpu, ro_cases, device=device, max_steps_by_w=rollout_caps, batch_size=32)
                ledger_d = {"total_billed_tflops": 0.0, "teacher_precompute_tflops": 0.0, "train_steps": 0, "total_billed_wall_s": 0.0}
            elif arm == "naive_linear_blend":
                dw_blend = {k: v.to(device) for k, v in blend_adapter_deltas(spec_factors[sa], spec_factors[sb], w_a=0.5, w_b=0.5).items()}
                ev_a = _eval_panel_action_acc_device(base_gpu, hold_a, device, dw_blend)
                ev_b = _eval_panel_action_acc_device(base_gpu, hold_b, device, dw_blend)
                ev_r = _eval_panel_action_acc_device(base_gpu, hold_r, device, dw_blend)
                with ActiveLoRAContext(base_gpu, dw_blend):
                    ro = evaluate_closed_loop_rollouts_device(base_gpu, ro_cases, device=device, max_steps_by_w=rollout_caps, batch_size=32)
                ledger_d = {"total_billed_tflops": 0.0, "teacher_precompute_tflops": 0.0, "train_steps": 0, "total_billed_wall_s": 0.0}
            else:
                m_arm, ledger_full = _train_track2_pair_arm_cold_budget(
                    arm=arm,
                    pair_idx=pi,
                    base_model=base_5m,
                    pool_a=spec_dev_pools[sa],
                    pool_b=spec_dev_pools[sb],
                    pool_ret=ret_dev_pool,
                    teacher_a_logits=spec_teacher_logits[sa],
                    teacher_b_logits=spec_teacher_logits[sb],
                    teacher_ret_logits=base_ret_logits,
                    teacher_precomp_flops=pair_teacher_flops,
                    teacher_precomp_wall_s=pair_teacher_wall,
                    budget_flops=pair_budget_flops,
                    device=device,
                    t2_cfg=t2,
                )
                ev_a = _eval_panel_action_acc_device(m_arm, hold_a, device)
                ev_b = _eval_panel_action_acc_device(m_arm, hold_b, device)
                ev_r = _eval_panel_action_acc_device(m_arm, hold_r, device)
                ro = evaluate_closed_loop_rollouts_device(m_arm, ro_cases, device=device, max_steps_by_w=rollout_caps, batch_size=32)
                ledger_d = {k: v for k, v in ledger_full.items() if k != "events"}
                del m_arm
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            aa, ab, ar = ev_a["action_acc"], ev_b["action_acc"], ev_r["action_acc"]
            m3 = (aa + ab + ar) / 3.0
            worst = min(aa, ab, ar)
            if arm == "frozen_base":
                base_m3 = m3
            zero_reg = int((ar >= base_ret_acc - 0.01) and (m3 > base_m3 + 1e-5))
            ro_pass = float(ro["full_trajectory_correctness"])

            pair_res["methods"][arm] = {
                "acc_slice_a": aa,
                "acc_slice_b": ab,
                "acc_slice_retain": ar,
                "mean_3slice_acc": round(m3, 5),
                "worst_slice_acc": round(worst, 5),
                "retain_delta_vs_base": round(ar - base_ret_acc, 5),
                "zero_regression_pass": bool(zero_reg),
                "closed_loop_rollout_pass": round(ro_pass, 5),
                "billed_tflops": ledger_d["total_billed_tflops"],
                "teacher_tflops": ledger_d["teacher_precompute_tflops"],
                "train_steps": ledger_d["train_steps"],
                "wall_s": ledger_d["total_billed_wall_s"],
            }

        per_pair_records.append(pair_res)
        completed_pairs[pair_id] = pair_res
        fb = pair_res["methods"]["frozen_base"]
        la = pair_res["methods"]["lora_air"]
        wr = pair_res["methods"]["width_growth_replay_ce"]
        wa = pair_res["methods"]["width_growth_air"]
        print(
            f"  [{pi+1:2d}/16 {pair_id:35s}] worst: base={fb['worst_slice_acc']:.3f} | "
            f"lora_air={la['worst_slice_acc']:.3f}(ro={la['closed_loop_rollout_pass']:.2f}) | "
            f"wg_rep={wr['worst_slice_acc']:.3f}(ro={wr['closed_loop_rollout_pass']:.2f}) | "
            f"wg_air={wa['worst_slice_acc']:.3f}(ro={wa['closed_loop_rollout_pass']:.2f})",
            flush=True,
        )
        # Incremental atomic save!
        atomic_write_json(out_path, {"status": "in_progress", "per_pair_records": per_pair_records})

    assert hash_model_weights_sha256(base_5m) == base_sha, "Base weights mutated!"
    del base_gpu

    # Aggregate 16-pair summary & paired bootstrap + Holm-Bonferroni Gate 3
    summary_by_method: dict[str, Any] = {}
    lists_by_method: dict[str, dict[str, list[float]]] = {
        m: {"acc_a": [], "acc_b": [], "acc_ret": [], "mean_3": [], "worst_slice": [], "zero_reg": [], "rollout": [], "tflops": [], "steps": []}
        for m in TRACK2_ARMS
    }
    for rec in per_pair_records:
        for m in TRACK2_ARMS:
            md = rec["methods"][m]
            lists_by_method[m]["acc_a"].append(md["acc_slice_a"])
            lists_by_method[m]["acc_b"].append(md["acc_slice_b"])
            lists_by_method[m]["acc_ret"].append(md["acc_slice_retain"])
            lists_by_method[m]["mean_3"].append(md["mean_3slice_acc"])
            lists_by_method[m]["worst_slice"].append(md["worst_slice_acc"])
            lists_by_method[m]["zero_reg"].append(float(md["zero_regression_pass"]))
            lists_by_method[m]["rollout"].append(md["closed_loop_rollout_pass"])
            lists_by_method[m]["tflops"].append(md["billed_tflops"])
            lists_by_method[m]["steps"].append(float(md["train_steps"]))

    for m in TRACK2_ARMS:
        al = lists_by_method[m]
        summary_by_method[m] = {
            "mean_acc_slice_a": round(float(np.mean(al["acc_a"])), 5),
            "mean_acc_slice_b": round(float(np.mean(al["acc_b"])), 5),
            "mean_acc_slice_retain": round(float(np.mean(al["acc_ret"])), 5),
            "mean_3slice_acc": round(float(np.mean(al["mean_3"])), 5),
            "mean_worst_slice_acc": round(float(np.mean(al["worst_slice"])), 5),
            "zero_regression_pass_rate": round(float(np.mean(al["zero_reg"])), 5),
            "mean_closed_loop_rollout": round(float(np.mean(al["rollout"])), 5),
            "mean_billed_tflops": round(float(np.mean(al["tflops"])), 4),
            "mean_train_steps": round(float(np.mean(al["steps"])), 1),
        }

    # Gate 3 paired bootstrap across the 16 independent pairs
    t2_contrasts: dict[str, dict[str, Any]] = {}
    for metric_key in ("worst_slice", "mean_3", "acc_ret", "rollout"):
        fam: dict[str, Any] = {}
        raw_ps = []
        keys = []
        for a, b in (
            ("width_growth_air", "frozen_base"),
            ("width_growth_air", "naive_linear_blend"),
            ("width_growth_air", "lora_joint_sft"),
            ("width_growth_air", "lora_replay_ce"),
            ("width_growth_air", "lora_air"),
            ("width_growth_air", "width_growth_replay_ce"),
            ("width_growth_replay_ce", "lora_air"),
            ("lora_air", "lora_replay_ce"),
            ("lora_air", "lora_joint_sft"),
        ):
            cid = f"{a}_vs_{b}"
            bs = paired_root_cluster_bootstrap(
                [lists_by_method[a][metric_key]],
                [lists_by_method[b][metric_key]],
                n_boot=5000,
                seed=9301,
            )
            fam[cid] = bs
            raw_ps.append(bs["p_value"])
            keys.append(cid)
        for k, ph in zip(keys, holm_bonferroni(raw_ps)):
            fam[k]["p_holm"] = ph
            fam[k]["significant_05"] = bool(ph < 0.05)
        t2_contrasts[metric_key] = fam

    # Gate 3 verdict: width_growth_air beats BOTH lora_air AND width_growth_replay_ce on worst_slice OR rollout (Holm p < 0.05)
    g3_vs_lora_w = t2_contrasts["worst_slice"]["width_growth_air_vs_lora_air"]
    g3_vs_lora_r = t2_contrasts["rollout"]["width_growth_air_vs_lora_air"]
    g3_vs_wgr_w = t2_contrasts["worst_slice"]["width_growth_air_vs_width_growth_replay_ce"]
    g3_vs_wgr_r = t2_contrasts["rollout"]["width_growth_air_vs_width_growth_replay_ce"]
    beats_lora = (g3_vs_lora_w["delta"] > 0 and g3_vs_lora_w["p_holm"] < 0.05) or (
        g3_vs_lora_r["delta"] > 0 and g3_vs_lora_r["p_holm"] < 0.05
    )
    beats_wgr = (g3_vs_wgr_w["delta"] > 0 and g3_vs_wgr_w["p_holm"] < 0.05) or (
        g3_vs_wgr_r["delta"] > 0 and g3_vs_wgr_r["p_holm"] < 0.05
    )
    zr_ok = (
        summary_by_method["width_growth_air"]["zero_regression_pass_rate"]
        >= summary_by_method["lora_air"]["zero_regression_pass_rate"] - 0.05
    )
    gate3_pass = bool(beats_lora and beats_wgr and zr_ok)

    receipt = seal_receipt_sha256(
        {
            "study": "WIDTH-AIR-TRM-01",
            "phase": "phase3_track2_16pair_composition",
            "device": str(device),
            "base_weights_sha256": base_sha,
            "n_pairs": len(TRACK2_BALANCED_16_PAIRS),
            "per_pair_cold_budget_tflops": float(t2["per_pair_cold_budget_tflops"]),
            "cohort_summary": cohorts["summary"],
            "specialists": spec_records,
            "summary_by_method": summary_by_method,
            "paired_contrasts_holm": t2_contrasts,
            "gate_3_verdict": {
                "status": "PASS" if gate3_pass else "FAIL",
                "beats_lora_air_holm05": bool(beats_lora),
                "beats_width_growth_replay_ce_holm05": bool(beats_wgr),
                "zero_regression_non_inferior": bool(zr_ok),
            },
            "per_pair_records": per_pair_records,
            "wall_seconds": round(time.perf_counter() - t0, 2),
            "sealed_confirm_attempts": kr.sealed_confirm_attempts,
        }
    )
    atomic_write_json(out_path, receipt)
    print(
        f"[TRACK2 DONE] wall={receipt['wall_seconds']:.1f}s | Gate3={receipt['gate_3_verdict']['status']} | "
        f"wg_air: worst={summary_by_method['width_growth_air']['mean_worst_slice_acc']:.4f} "
        f"rollout={summary_by_method['width_growth_air']['mean_closed_loop_rollout']:.4f} "
        f"zero_reg={summary_by_method['width_growth_air']['zero_regression_pass_rate']:.3f} | "
        f"lora_air: worst={summary_by_method['lora_air']['mean_worst_slice_acc']:.4f} "
        f"rollout={summary_by_method['lora_air']['mean_closed_loop_rollout']:.4f}",
        flush=True,
    )
    return receipt


def main() -> None:
    ap = argparse.ArgumentParser(description="WIDTH-AIR-TRM-01 Experiment Runner")
    ap.add_argument(
        "--phase",
        required=True,
        choices=["preflight", "track1_train", "track1_eval", "track2_composition", "all_gpu"],
    )
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--cpu-threads", type=int, default=1)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.phase == "preflight":
        run_preflight(args)
    elif args.phase == "track1_train":
        run_track1_train(args)
    elif args.phase == "track1_eval":
        run_track1_eval(args)
    elif args.phase == "track2_composition":
        run_track2_composition(args)
    elif args.phase == "all_gpu":
        run_track1_train(args)
        run_track1_eval(args)
        run_track2_composition(args)


if __name__ == "__main__":
    main()
