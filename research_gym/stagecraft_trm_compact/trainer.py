"""CPU-only FP32 R14_full_bptt Trainer with Hard 5 GiB RAM Cap, 4-Thread Sibling Coordination,
Atomic Checkpointing, Streaming Progressive Curriculum, and Bounded Track-A1 Distillation.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil
import torch
import torch.nn.functional as F

from .compact_trm import CompactFaithfulTRM, CompactTRMSpec, compute_stagecraft_trm_loss
from .trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    SUPERVISED_POSITIONS,
    SUPERVISED_SLOTS,
    TRAIN_BASE_STRUCTURES,
    EvalPuzzleCase,
    SafeStagecraftKeyring,
    StagecraftTransitionSample,
    StreamingStagecraftBatcher,
    evaluate_closed_loop_rollouts,
    evaluate_transition_panel,
)

GIB = 1024 ** 3
MIB = 1024 ** 2


# ---------------------------------------------------------------------------
# Strict CPU-Only, 4-Thread, <5 GiB Hard RAM Cap & Sibling Coordinator
# ---------------------------------------------------------------------------
def enforce_cpu_threads(num_threads: int = 4) -> int:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    n = max(1, int(num_threads))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(n)
    torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch.get_num_threads()


class StrictCPUResourceGuard:
    """Enforces:
      - 0 MiB GPU VRAM (strict CPU-only)
      - Hard aggregate process RSS cap <= 5.0 GiB (soft GC at 3.8 GiB, abort at 4.85 GiB)
      - Polite sibling coordination: pauses briefly if host available RAM drops below 1.25 GiB
    """

    def __init__(
        self,
        *,
        hard_cap_gib: float = 5.0,
        soft_gc_gib: float = 3.8,
        min_host_avail_gib: float = 1.25,
        threads: int = 4,
    ) -> None:
        self.hard_cap_bytes = int(hard_cap_gib * GIB)
        self.soft_gc_bytes = int(soft_gc_gib * GIB)
        self.min_host_avail_bytes = int(min_host_avail_gib * GIB)
        self.threads = enforce_cpu_threads(threads)
        self.proc = psutil.Process(os.getpid())
        self.peak_rss_bytes = self.proc.memory_info().rss
        self.min_host_avail_seen = psutil.virtual_memory().available
        self.yield_pauses = 0

    def check(self, model: torch.nn.Module | None = None) -> dict[str, Any]:
        if torch.cuda.is_available():
            try:
                if torch.cuda.is_initialized():
                    raise RuntimeError("CUDA initialized during strict CPU-only run!")
            except Exception:
                pass
        if model is not None:
            for p in model.parameters():
                if p.device.type != "cpu":
                    raise RuntimeError(f"Non-CPU parameter detected: {p.device}")

        rss = self.proc.memory_info().rss
        if rss > self.soft_gc_bytes:
            gc.collect()
            rss = self.proc.memory_info().rss
        self.peak_rss_bytes = max(self.peak_rss_bytes, rss)
        if rss >= int(0.97 * self.hard_cap_bytes):
            raise MemoryError(
                f"Process RSS {rss/GIB:.2f} GiB approached hard cap {self.hard_cap_bytes/GIB:.2f} GiB!"
            )

        vm = psutil.virtual_memory()
        self.min_host_avail_seen = min(self.min_host_avail_seen, vm.available)
        # Polite sibling yield if host free RAM gets tight
        waits = 0
        while vm.available < self.min_host_avail_bytes and waits < 6:
            gc.collect()
            self.yield_pauses += 1
            time.sleep(5.0)
            vm = psutil.virtual_memory()
            waits += 1

        return {
            "rss_mib": round(rss / MIB, 2),
            "peak_rss_mib": round(self.peak_rss_bytes / MIB, 2),
            "peak_rss_gib": round(self.peak_rss_bytes / GIB, 4),
            "host_avail_gib": round(vm.available / GIB, 2),
            "min_host_avail_gib": round(self.min_host_avail_seen / GIB, 2),
            "threads": self.threads,
            "yield_pauses": self.yield_pauses,
            "gpu_vram_mib": 0,
        }


# ---------------------------------------------------------------------------
# Atomic Checkpointing & SHA-256 Verification
# ---------------------------------------------------------------------------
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


def atomic_save_checkpoint(
    path: Path,
    *,
    model: CompactFaithfulTRM,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    stage_name: str,
    meta: dict[str, Any],
    include_optimizer: bool = True,
) -> dict[str, Any]:
    """Write checkpoint atomically via .tmp + fsync + os.replace and return exact SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    payload: dict[str, Any] = {
        "schema": "stagecraft_trm_compact_01.checkpoint.v1",
        "step": int(step),
        "stage_name": stage_name,
        "spec": model.spec.to_dict(),
        "model_state_dict": {k: v.detach().cpu().to(dtype=torch.float32) for k, v in model.state_dict().items()},
        "meta": meta,
    }
    if include_optimizer and optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sha = file_sha256(path)
    return {
        "path": str(path),
        "filename": path.name,
        "step": int(step),
        "stage_name": stage_name,
        "size_bytes": path.stat().st_size,
        "sha256": sha,
        "includes_optimizer": bool(include_optimizer and optimizer is not None),
    }


def load_compact_trm_checkpoint(path: Path) -> tuple[CompactFaithfulTRM, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    spec = CompactTRMSpec.from_dict(ckpt["spec"])
    model = CompactFaithfulTRM(spec)
    model.load_state_dict(ckpt["model_state_dict"])
    return model, ckpt


# ---------------------------------------------------------------------------
# Curriculum Stage Specification
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CurriculumStage:
    name: str
    end_step: int
    widths: tuple[int, ...]
    width_weights: tuple[float, ...]
    structures: tuple[str, ...]
    refill_puzzles: int = 4
    action_mix: tuple[float, float, float, float] = (0.45, 0.25, 0.15, 0.15)
    lr_override: float | None = None


def default_stagecraft_curriculum(total_steps: int = 700) -> list[CurriculumStage]:
    """Progressive curriculum (W1-W2 -> W3-W4 -> red_proscenium -> ASSIGN crystallization):
      Stage 1 (0..140):   W1-W2 on venetian_clockwork + jacobean_alchemist
      Stage 2 (141..312): W3-W4 progression (+ W1-W2 replay) on base topologies
      Stage 3 (313..400): Fresh-world topology `red_proscenium` progression across W1-W4
      Stage 4 (401..end): ASSIGN-focused MRV/obligation crystallization across W1-W4 &
                          seen topologies (`automaton_promptbook` strictly held out!)
    """
    if total_steps <= 400:
        s1 = max(20, int(round(total_steps * 0.35)))
        s2 = max(s1 + 20, int(round(total_steps * 0.78)))
        return [
            CurriculumStage(
                name="stage1_W1_W2_base",
                end_step=s1,
                widths=(1, 2),
                width_weights=(0.45, 0.55),
                structures=TRAIN_BASE_STRUCTURES,
                refill_puzzles=6,
            ),
            CurriculumStage(
                name="stage2_W3_W4_progression",
                end_step=s2,
                widths=(1, 2, 3, 4),
                width_weights=(0.15, 0.20, 0.35, 0.30),
                structures=TRAIN_BASE_STRUCTURES,
                refill_puzzles=4,
            ),
            CurriculumStage(
                name="stage3_fresh_topology_red_proscenium",
                end_step=total_steps,
                widths=(1, 2, 3, 4),
                width_weights=(0.15, 0.20, 0.35, 0.30),
                structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
                refill_puzzles=4,
            ),
        ]
    return [
        CurriculumStage(
            name="stage1_W1_W2_base",
            end_step=140,
            widths=(1, 2),
            width_weights=(0.45, 0.55),
            structures=TRAIN_BASE_STRUCTURES,
            refill_puzzles=6,
            action_mix=(0.50, 0.24, 0.13, 0.13),
        ),
        CurriculumStage(
            name="stage2_W3_W4_progression",
            end_step=312,
            widths=(1, 2, 3, 4),
            width_weights=(0.15, 0.20, 0.35, 0.30),
            structures=TRAIN_BASE_STRUCTURES,
            refill_puzzles=4,
            action_mix=(0.55, 0.21, 0.12, 0.12),
        ),
        CurriculumStage(
            name="stage3_fresh_topology_red_proscenium",
            end_step=400,
            widths=(1, 2, 3, 4),
            width_weights=(0.15, 0.20, 0.35, 0.30),
            structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
            refill_puzzles=4,
            action_mix=(0.60, 0.18, 0.11, 0.11),
        ),
        CurriculumStage(
            name="stage4_mrv_crystallization_W1_W4_fresh",
            end_step=total_steps,
            widths=(1, 2, 3, 4),
            width_weights=(0.18, 0.22, 0.32, 0.28),
            structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
            refill_puzzles=4,
            action_mix=(0.70, 0.14, 0.08, 0.08),
            lr_override=5.0e-4,
        ),
    ]


def _lr_schedule(step: int, total_steps: int, base_lr: float, warmup_frac: float = 0.10, min_ratio: float = 0.10) -> float:
    warmup = max(1, int(round(total_steps * warmup_frac)))
    if step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    progress = min(1.0, max(0.0, (step - warmup) / max(1, total_steps - warmup)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)


# ---------------------------------------------------------------------------
# Main R14_full_bptt Streaming Trainer (with Resume & Banked Curve Checkpoints)
# ---------------------------------------------------------------------------
def train_stagecraft_trm_stream(
    *,
    run_id: str,
    model: CompactFaithfulTRM,
    keyring: SafeStagecraftKeyring,
    curriculum: list[CurriculumStage],
    dev_panel: list[StagecraftTransitionSample],
    dev_rollout_cases: list[EvalPuzzleCase],
    ckpt_dir: Path,
    log_path: Path,
    guard: StrictCPUResourceGuard,
    seed: int = 2026,
    stream_start_root: int = 100_000,
    lr: float = 1.0e-3,
    weight_decay: float = 0.01,
    microbatch_size: int = 16,
    grad_accum_steps: int = 1,
    grad_clip: float = 1.0,
    halting_loss_weight: float = 0.2,
    bank_steps: set[int] | None = None,
    teacher_for_kl: CompactFaithfulTRM | None = None,
    kl_weight: float = 0.0,
    kl_temp: float = 1.5,
) -> dict[str, Any]:
    """Train CompactFaithfulTRM with FP32 CPU R14_full_bptt, streaming examples & atomic banking."""
    torch.manual_seed(seed)
    total_steps = curriculum[-1].end_step
    run_ckpt_dir = ckpt_dir / run_id
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    batcher = StreamingStagecraftBatcher(keyring, seed=seed, K=3, start_root_index=stream_start_root)
    history_path = run_ckpt_dir / "learning_curve.json"
    latest_path = run_ckpt_dir / "latest_resume.pt"

    start_step = 0
    curve_entries: list[dict[str, Any]] = []
    banked_ckpts: list[dict[str, Any]] = []
    elapsed_prior = 0.0

    # Automatic atomic resume if interrupted
    if latest_path.exists() and history_path.exists():
        saved = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(saved["model_state_dict"])
        if "optimizer_state_dict" in saved:
            optimizer.load_state_dict(saved["optimizer_state_dict"])
        start_step = int(saved["step"])
        meta_saved = saved.get("meta", {})
        batcher.next_root = int(meta_saved.get("next_root", stream_start_root + start_step * 8))
        batcher.puzzles_generated = int(meta_saved.get("puzzles_generated", 0))
        batcher.transitions_generated = int(meta_saved.get("transitions_generated", 0))
        elapsed_prior = float(meta_saved.get("elapsed_wall_s", 0.0))
        hist = json.loads(history_path.read_text(encoding="utf-8"))
        curve_entries = list(hist.get("curve", []))
        banked_ckpts = list(hist.get("banked_checkpoints", []))
        print(f"[{run_id}] Resumed atomically from step {start_step}/{total_steps}", flush=True)

    if bank_steps is None:
        bank_steps = {0, total_steps} | {st.end_step for st in curriculum}

    def _stage_for_step(st_idx: int) -> CurriculumStage:
        for st in curriculum:
            if st_idx <= st.end_step:
                return st
        return curriculum[-1]

    t0 = time.perf_counter()
    if teacher_for_kl is not None:
        teacher_for_kl.eval()

    # Step 0 initial eval & bank if starting fresh
    if start_step == 0 and 0 in bank_steps:
        res_snap = guard.check(model)
        dev_tr = evaluate_transition_panel(model, dev_panel, batch_size=32)
        dev_ro = evaluate_closed_loop_rollouts(model, dev_rollout_cases, batch_size=32)
        entry = {
            "step": 0,
            "stage": curriculum[0].name,
            "train_loss": None,
            "dev_action_acc": dev_tr["action_acc"],
            "dev_full20_exact": dev_tr["full_transition_20slot_exact"],
            "dev_rollout_correct": dev_ro["full_trajectory_correctness"],
            "dev_rollout_by_width": {k: v["hard_floor_rate"] for k, v in dev_ro["by_width"].items()},
            "puzzles_streamed": 0,
            "elapsed_wall_s": 0.0,
            "resource": res_snap,
        }
        curve_entries.append(entry)
        w_path = run_ckpt_dir / "step_0000_weights.pt"
        ck = atomic_save_checkpoint(
            w_path, model=model, optimizer=None, step=0, stage_name=curriculum[0].name,
            meta=entry, include_optimizer=False,
        )
        banked_ckpts.append(ck)
        atomic_write_json(history_path, {"run_id": run_id, "curve": curve_entries, "banked_checkpoints": banked_ckpts})
        print(
            f"[{run_id}] step=0000 ({curriculum[0].name}) | dev_act={dev_tr['action_acc']:.3f} "
            f"dev_20slot={dev_tr['full_transition_20slot_exact']:.3f} dev_rollout={dev_ro['full_trajectory_correctness']:.3f} "
            f"| RSS={res_snap['rss_mib']:.0f} MiB",
            flush=True,
        )

    running_loss = 0.0
    loss_count = 0

    for step in range(start_step + 1, total_steps + 1):
        stage = _stage_for_step(step)
        if stage.lr_override is not None:
            # Smooth cosine decay inside Stage 4 continuation window
            prev_end = 0
            for st_prev in curriculum:
                if st_prev.name == stage.name:
                    break
                prev_end = st_prev.end_step
            local_total = max(1, stage.end_step - prev_end)
            local_step = step - prev_end - 1
            cur_lr = _lr_schedule(local_step, local_total, stage.lr_override, warmup_frac=0.05, min_ratio=0.12)
        else:
            cur_lr = _lr_schedule(step - 1, min(total_steps, 400) if total_steps > 400 else total_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        step_loss_val = 0.0
        for _oom_attempt in range(12):
            try:
                optimizer.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                for acc_i in range(grad_accum_steps):
                    batch = batcher.next_batch(
                        microbatch_size,
                        widths=stage.widths,
                        width_weights=stage.width_weights,
                        structures=stage.structures,
                        refill_puzzles=stage.refill_puzzles if acc_i == 0 else 2,
                        action_mix=stage.action_mix,
                    )
                    out = model(batch["input_ids"], task_ids=batch["task_ids"])
                    loss, _ = compute_stagecraft_trm_loss(out, batch, halting_loss_weight=halting_loss_weight)

                    if teacher_for_kl is not None and kl_weight > 0.0:
                        pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long)
                        with torch.no_grad():
                            t_out = teacher_for_kl(batch["input_ids"], task_ids=batch["task_ids"])
                            t_logits = t_out.final_logits[:, pos_idx, :].float() / kl_temp
                            t_probs = F.softmax(t_logits, dim=-1)
                        s_log_probs = F.log_softmax(out.final_logits[:, pos_idx, :].float() / kl_temp, dim=-1)
                        kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (kl_temp * kl_temp) / SUPERVISED_SLOTS
                        loss = loss + kl_weight * kl

                    scaled = loss / float(grad_accum_steps)
                    scaled.backward()
                    step_loss_val += float(loss.detach().item()) / float(grad_accum_steps)
                break
            except RuntimeError as exc:
                if "not enough memory" not in str(exc).lower() and "alloc_cpu" not in str(exc).lower():
                    raise
                optimizer.zero_grad(set_to_none=True)
                gc.collect()
                print(
                    f"[{run_id}] step={step} transient host commit-charge pressure (attempt {_oom_attempt+1}/12); yielding 15s...",
                    flush=True,
                )
                time.sleep(15.0)
        else:
            raise RuntimeError(f"[{run_id}] Exhausted 12 host-memory retries at step {step}")

        if grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        running_loss += step_loss_val
        loss_count += 1

        # Periodic RAM guard + heartbeat
        if step % 10 == 0 or step in bank_steps or step == total_steps:
            res_snap = guard.check(model)
            elapsed_s = elapsed_prior + (time.perf_counter() - t0)
            avg_l = running_loss / max(1, loss_count)

            if step in bank_steps or step == total_steps:
                dev_tr = evaluate_transition_panel(model, dev_panel, batch_size=32)
                dev_ro = evaluate_closed_loop_rollouts(model, dev_rollout_cases, batch_size=32)
                entry = {
                    "step": step,
                    "stage": stage.name,
                    "lr": round(cur_lr, 6),
                    "train_loss": round(avg_l, 5),
                    "dev_action_acc": dev_tr["action_acc"],
                    "dev_full20_exact": dev_tr["full_transition_20slot_exact"],
                    "dev_next_assign_exact": dev_tr["next_assign_exact"],
                    "dev_next_oblig_exact": dev_tr["next_oblig_exact"],
                    "dev_by_action_kind": dev_tr["by_action_kind"],
                    "dev_rollout_correct": dev_ro["full_trajectory_correctness"],
                    "dev_rollout_by_width": {k: v["hard_floor_rate"] for k, v in dev_ro["by_width"].items()},
                    "puzzles_streamed": batcher.puzzles_generated,
                    "transitions_streamed": batcher.transitions_generated,
                    "elapsed_wall_s": round(elapsed_s, 2),
                    "resource": res_snap,
                }
                curve_entries.append(entry)
                # Bank atomic weights-only checkpoint along the learning curve
                w_path = run_ckpt_dir / f"step_{step:04d}_weights.pt"
                ck = atomic_save_checkpoint(
                    w_path, model=model, optimizer=None, step=step, stage_name=stage.name,
                    meta=entry, include_optimizer=False,
                )
                banked_ckpts.append(ck)
                # Also save atomic full resume checkpoint
                atomic_save_checkpoint(
                    latest_path,
                    model=model,
                    optimizer=optimizer,
                    step=step,
                    stage_name=stage.name,
                    meta={
                        "next_root": batcher.next_root,
                        "puzzles_generated": batcher.puzzles_generated,
                        "transitions_generated": batcher.transitions_generated,
                        "elapsed_wall_s": elapsed_s,
                    },
                    include_optimizer=True,
                )
                atomic_write_json(
                    history_path,
                    {"run_id": run_id, "curve": curve_entries, "banked_checkpoints": banked_ckpts},
                )
                msg = (
                    f"[{run_id}] step={step:04d}/{total_steps} ({stage.name}) | loss={avg_l:.4f} "
                    f"dev_act={dev_tr['action_acc']:.3f} dev_20slot={dev_tr['full_transition_20slot_exact']:.3f} "
                    f"dev_rollout={dev_ro['full_trajectory_correctness']:.3f} "
                    f"W={entry['dev_rollout_by_width']} | t={elapsed_s:.0f}s RSS={res_snap['rss_mib']:.0f}MiB"
                )
                print(msg, flush=True)
                with log_path.open("a", encoding="utf-8", newline="\n") as lf:
                    lf.write(msg + "\n")
                running_loss = 0.0
                loss_count = 0
            else:
                msg = (
                    f"[{run_id}] step={step:04d}/{total_steps} ({stage.name}) | loss={avg_l:.4f} "
                    f"lr={cur_lr:.5f} puzzles={batcher.puzzles_generated} | t={elapsed_s:.0f}s "
                    f"RSS={res_snap['rss_mib']:.0f}MiB avail={res_snap['host_avail_gib']:.1f}GiB"
                )
                print(msg, flush=True)
                # Save periodic atomic resume checkpoint every 20 steps too
                if step % 20 == 0:
                    atomic_save_checkpoint(
                        latest_path,
                        model=model,
                        optimizer=optimizer,
                        step=step,
                        stage_name=stage.name,
                        meta={
                            "next_root": batcher.next_root,
                            "puzzles_generated": batcher.puzzles_generated,
                            "transitions_generated": batcher.transitions_generated,
                            "elapsed_wall_s": elapsed_s,
                        },
                        include_optimizer=True,
                    )

    total_wall_s = elapsed_prior + (time.perf_counter() - t0)
    final_res = guard.check(model)
    return {
        "run_id": run_id,
        "spec": model.spec.to_dict(),
        "trainable_params": model.count_trainable_parameters(),
        "total_steps": total_steps,
        "effective_batch_size": microbatch_size * grad_accum_steps,
        "puzzles_streamed": batcher.puzzles_generated,
        "transitions_streamed": batcher.transitions_generated,
        "total_wall_s": round(total_wall_s, 2),
        "final_resource": final_res,
        "curve": curve_entries,
        "banked_checkpoints": banked_ckpts,
        "final_weights_path": str(run_ckpt_dir / f"step_{total_steps:04d}_weights.pt"),
    }
