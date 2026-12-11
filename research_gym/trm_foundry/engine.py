"""Reusable CPU-only training and exact evaluation engine for TRM-FOUNDRY-01.

Supports:
- AdamW with linear warmup + cosine decay
- Microbatching + gradient accumulation
- FP32 and CPU BF16 autocast (with FP32 master weights)
- Configurable gradient clipping, EMA shadow weights, learned vs fixed halting
- Full BPTT, truncated-k, and faithful TRM 1-step-grad schedules
- Longitudinal checkpoint atlas, diagnostic reasoning traces, and step-replay captures
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .checkpoint import CheckpointManager, default_checkpoint_steps
from .curation import CuratedDataset
from .datasets import ReasoningExample, collate_examples, verify_prediction
from .models import BaseFoundryModel, ModelSpec, build_model
from .registry import TrainingRecipe
from .scheduler import FoundryResourceGuard, ResourceBudgetExceeded, ResourcePolicy, assert_cpu_only
from .traces import build_2d_learning_atlas, collect_reasoning_traces


class ExponentialMovingAverage:
    """CPU-friendly EMA shadow weights for stable TRM evaluation."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow: dict[str, torch.Tensor] = {
            k: v.detach().clone() for k, v in model.state_dict().items()
        }
        self._backup: dict[str, torch.Tensor] | None = None

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)
            else:
                self.shadow[k].copy_(v.detach())

    def apply_to(self, model: torch.nn.Module) -> None:
        self._backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)

    def restore(self, model: torch.nn.Module) -> None:
        if self._backup is not None:
            model.load_state_dict(self._backup)
            self._backup = None


def _supervision_weights(mode: str, n_steps: int) -> list[float]:
    if mode == "final":
        return [0.0] * (n_steps - 1) + [1.0]
    if mode == "linear_ramp":
        s = n_steps * (n_steps + 1) / 2.0
        return [(i + 1) / s for i in range(n_steps)]
    # default: uniform deep supervision
    return [1.0 / n_steps] * n_steps


def compute_foundry_loss(
    out: Any,
    batch: dict[str, torch.Tensor],
    recipe: TrainingRecipe,
    supervision_target_mode: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute deep-supervision token CE + optional learned halting BCE loss."""
    logits_list = out.logits_per_step
    halt_list = out.halt_logits_per_step
    S = len(logits_list)
    mask = batch["loss_mask"]  # [B, L]
    mask_denom = mask.sum().clamp_min(1.0)
    target_final = batch["target_ids"]  # [B, L]
    inter = batch["intermediate_targets"]  # [B, K, L]
    K = inter.shape[1]

    if supervision_target_mode == "final" and recipe.deep_supervision_mode == "final":
        weights = _supervision_weights("final", S)
    else:
        weights = _supervision_weights(recipe.deep_supervision_mode, S)

    total_ce = torch.zeros((), dtype=torch.float32)
    total_halt = torch.zeros((), dtype=torch.float32)

    for s in range(S):
        logits = logits_list[s].float()  # [B, L, V]
        if supervision_target_mode in ("intermediate_exact", "intermediate_shuffled"):
            stage_idx = min(K - 1, int(round((s + 1) * K / S)) - 1)
            tgt = target_final if s == S - 1 else inter[:, max(0, stage_idx), :]
        else:
            # "final" or "repeated_final" both supervise the final target across deep-supervision steps
            tgt = target_final

        if weights[s] > 0.0:
            ce_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
            ce_tok = ce_tok.view_as(mask)
            step_ce = (ce_tok * mask).sum() / mask_denom
            total_ce = total_ce + weights[s] * step_ce

        if recipe.use_halting_loss:
            with torch.no_grad():
                pred = logits.argmax(dim=-1)
                # Exact match on all masked positions of this example
                mismatch = ((pred != target_final) & (mask > 0.5)).any(dim=-1)
                exact_ok = (~mismatch).float()
            step_halt = F.binary_cross_entropy_with_logits(halt_list[s].float(), exact_ok)
            total_halt = total_halt + (1.0 / S) * step_halt

    loss = total_ce + (recipe.halting_loss_weight * total_halt if recipe.use_halting_loss else 0.0)
    return loss, {
        "ce_loss": float(total_ce.detach().item()),
        "halt_loss": float(total_halt.detach().item()),
        "total_loss": float(loss.detach().item()),
    }


@torch.no_grad()
def evaluate_model(
    model: BaseFoundryModel,
    examples: list[ReasoningExample],
    *,
    batch_size: int = 64,
    depths: tuple[int, ...] = (1, 2, 4, 6),
    halt_threshold: float = 0.85,
) -> dict[str, Any]:
    """Exact evaluation returning per-root binary solves, depth curve, and adaptive halting metrics."""
    model.eval()
    assert_cpu_only(model)
    depths = tuple(sorted(set(int(d) for d in depths)))
    max_depth = max(max(depths), model.spec.supervision_steps)
    n = len(examples)

    exact_by_depth: dict[int, list[int]] = {d: [] for d in depths}
    cell_acc_by_depth: dict[int, list[float]] = {d: [] for d in depths}
    violations_final: list[int] = []
    halt_exact: list[int] = []
    halt_steps_used: list[int] = []
    per_root_solves: dict[str, list[int]] = {}
    per_tier_solves: dict[str, list[int]] = {}
    t0 = time.perf_counter()

    for start in range(0, n, batch_size):
        chunk = examples[start : start + batch_size]
        batch = collate_examples(chunk)
        out = model(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=batch["attn_mask"],
            constraint_mask=batch.get("constraint_mask"),
            supervision_steps=max_depth,
        )
        # Score each requested depth
        for d in depths:
            logits_d = out.logits_per_step[d - 1]
            preds_d = logits_d.argmax(dim=-1)
            for i, ex in enumerate(chunk):
                L = len(ex.target_ids)
                pseq = preds_d[i, :L].tolist()
                ver = verify_prediction(ex, pseq)
                ok = 1 if ver["solved"] else 0
                exact_by_depth[d].append(ok)
                scored = [p for p, m in enumerate(ex.loss_mask) if m > 0] or list(range(L))
                cell_acc_by_depth[d].append(sum(pseq[p] == ex.target_ids[p] for p in scored) / len(scored))
                if d == model.spec.supervision_steps:
                    violations_final.append(int(ver.get("total_violations", 0)))
                    per_root_solves.setdefault(ex.root_id, []).append(ok)
                    per_tier_solves.setdefault(ex.difficulty_tier, []).append(ok)

        # Learned halting evaluation up to default supervision_steps
        S_def = model.spec.supervision_steps
        halt_probs = torch.stack([torch.sigmoid(h.float()) for h in out.halt_logits_per_step[:S_def]], dim=1)  # [B, S]
        for i, ex in enumerate(chunk):
            chosen = S_def - 1
            for s in range(S_def):
                if float(halt_probs[i, s].item()) >= halt_threshold:
                    chosen = s
                    break
            L = len(ex.target_ids)
            pseq = out.logits_per_step[chosen][i, :L].argmax(dim=-1).tolist()
            ver = verify_prediction(ex, pseq)
            halt_exact.append(1 if ver["solved"] else 0)
            halt_steps_used.append(chosen + 1)

    eval_s = max(1e-6, time.perf_counter() - t0)
    ref_d = model.spec.supervision_steps if model.spec.supervision_steps in exact_by_depth else depths[-1]
    exact_acc = sum(exact_by_depth[ref_d]) / max(len(exact_by_depth[ref_d]), 1)
    cell_acc = sum(cell_acc_by_depth[ref_d]) / max(len(cell_acc_by_depth[ref_d]), 1)
    assert 0.0 <= exact_acc <= 1.0 and 0.0 <= cell_acc <= 1.0

    # Root-level aggregated outcomes (required by EvalMath independent-unit rule)
    root_means = {rid: sum(vals) / len(vals) for rid, vals in sorted(per_root_solves.items())}
    tier_acc = {t: round(sum(vals) / len(vals), 5) for t, vals in sorted(per_tier_solves.items())}

    return {
        "n_examples": n,
        "n_unique_roots": len(root_means),
        "reference_depth": ref_d,
        "exact_acc": round(exact_acc, 5),
        "cell_acc": round(cell_acc, 5),
        "mean_violations": round(sum(violations_final) / max(len(violations_final), 1), 4),
        "exact_by_depth": {str(d): round(sum(v) / max(len(v), 1), 5) for d, v in exact_by_depth.items()},
        "cell_acc_by_depth": {str(d): round(sum(v) / max(len(v), 1), 5) for d, v in cell_acc_by_depth.items()},
        "tier_exact_acc": tier_acc,
        "adaptive_halt_exact": round(sum(halt_exact) / max(n, 1), 5),
        "adaptive_halt_mean_steps": round(sum(halt_steps_used) / max(n, 1), 3),
        "eval_seconds": round(eval_s, 3),
        "root_means": root_means,
    }


def _build_batch_schedule(dataset: CuratedDataset, total_microbatches: int, microbatch_size: int, seed: int) -> list[list[int]]:
    """Produce deterministic ordered list of microbatch index slices."""
    n = len(dataset.examples)
    g = torch.Generator().manual_seed(seed)
    schedule: list[list[int]] = []
    if dataset.ordered:
        # Walk curriculum/paired order smoothly across total_microbatches (repeating epochs if needed)
        pos = 0
        for mb in range(total_microbatches):
            idxs: list[int] = []
            for _ in range(microbatch_size):
                idxs.append(pos % n)
                pos += 1
            schedule.append(idxs)
    else:
        perm = torch.randperm(n, generator=g).tolist()
        pos = 0
        for mb in range(total_microbatches):
            idxs = []
            for _ in range(microbatch_size):
                if pos >= n:
                    perm = torch.randperm(n, generator=g).tolist()
                    pos = 0
                idxs.append(perm[pos])
                pos += 1
            schedule.append(idxs)
    return schedule


@dataclass
class TrainRunResult:
    run_id: str
    status: str  # ok | stopped_deadline | resource_exceeded | failed
    model: BaseFoundryModel
    model_spec: dict[str, Any]
    recipe: dict[str, Any]
    dataset_manifest: dict[str, Any]
    steps_completed: int
    examples_seen: int
    recursive_forward_passes: int
    wall_seconds: float
    cpu_seconds: float
    examples_per_sec: float
    steps_per_sec: float
    peak_incremental_rss_mb: float
    final_train_loss: float
    final_dev_metrics: dict[str, Any]
    checkpoint_manifest_path: str | None
    learning_atlas: dict[str, Any] | None
    influence_captures: list[dict[str, Any]]
    error: str | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "model_name": self.model_spec.get("name"),
            "arch_family": self.model_spec.get("arch_family"),
            "trainable_params": self.model.count_trainable_parameters(),
            "recipe": self.recipe,
            "dataset_manifest": self.dataset_manifest,
            "steps_completed": self.steps_completed,
            "examples_seen": self.examples_seen,
            "recursive_forward_passes": self.recursive_forward_passes,
            "wall_seconds": round(self.wall_seconds, 3),
            "cpu_seconds": round(self.cpu_seconds, 3),
            "examples_per_sec": round(self.examples_per_sec, 3),
            "steps_per_sec": round(self.steps_per_sec, 4),
            "peak_incremental_rss_mb": round(self.peak_incremental_rss_mb, 2),
            "final_train_loss": round(self.final_train_loss, 6),
            "final_dev_metrics": {k: v for k, v in self.final_dev_metrics.items() if k != "root_means"},
            "checkpoint_manifest_path": self.checkpoint_manifest_path,
            "error": self.error,
        }


def train_foundry_model(
    *,
    run_id: str,
    model_spec: ModelSpec,
    recipe: TrainingRecipe,
    train_dataset: CuratedDataset,
    dev_eval_examples: list[ReasoningExample],
    total_steps: int,
    init_seed: int = 42,
    data_seed: int | None = None,
    init_state_dict: dict[str, torch.Tensor] | None = None,
    checkpoint_storage_dir: Path | None = None,
    checkpoint_manifest_path: Path | None = None,
    checkpoint_steps: list[int] | None = None,
    full_checkpoint_steps: set[int] | None = None,
    diagnostic_panel: list[ReasoningExample] | None = None,
    activation_storage_dir: Path | None = None,
    influence_capture_steps: set[int] | None = None,
    influence_storage_dir: Path | None = None,
    eval_depths: tuple[int, ...] = (1, 2, 4, 6),
    resource_policy: ResourcePolicy | None = None,
    deadline: float | None = None,
) -> TrainRunResult:
    """Train a TRM-FOUNDRY model on CPU with longitudinal checkpoints, traces, and guards."""
    # Apply recipe structural overrides into model_spec so model & recipe stay 100% synchronized
    eff_spec = ModelSpec(
        **{
            **model_spec.to_dict(),
            "n_inner": recipe.n_inner,
            "t_cycles": recipe.t_cycles,
            "supervision_steps": recipe.supervision_steps,
            "grad_schedule": recipe.grad_schedule,
            "grad_cycles": recipe.grad_cycles,
            "feedback_mode": recipe.feedback_mode,
            "use_halting_head": model_spec.use_halting_head,
        }
    )

    torch.manual_seed(init_seed)
    model = build_model(eff_spec)
    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    assert_cpu_only(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=recipe.lr,
        weight_decay=recipe.weight_decay,
        betas=(0.9, 0.95),
    )
    warm_steps = max(1, int(round(total_steps * recipe.warmup_fraction))) if recipe.warmup_fraction > 0 else 0

    def lr_lambda(step: int) -> float:
        if warm_steps > 0 and step < warm_steps:
            return float(step + 1) / float(warm_steps)
        progress = float(step - warm_steps) / max(1.0, float(total_steps - warm_steps))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return recipe.min_lr_ratio + (1.0 - recipe.min_lr_ratio) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    ema = ExponentialMovingAverage(model, recipe.ema_decay) if recipe.ema_decay > 0.0 else None

    d_manifest = train_dataset.manifest()
    ckpt_mgr: CheckpointManager | None = None
    ckpt_set: set[int] = set()
    if checkpoint_storage_dir is not None and checkpoint_manifest_path is not None:
        ckpt_mgr = CheckpointManager(
            run_id=run_id,
            storage_dir=checkpoint_storage_dir,
            manifest_path=checkpoint_manifest_path,
            full_checkpoint_steps=full_checkpoint_steps,
        )
        ckpt_set = set(checkpoint_steps if checkpoint_steps is not None else default_checkpoint_steps(total_steps))

    b_schedule = _build_batch_schedule(
        train_dataset,
        total_microbatches=total_steps * recipe.grad_accum_steps,
        microbatch_size=recipe.microbatch_size,
        seed=init_seed if data_seed is None else data_seed,
    )

    trace_records: list[dict[str, Any]] = []
    influence_captures: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    c0 = time.process_time()
    total_passes = 0
    examples_seen = 0
    steps_done = 0
    recent_losses: list[float] = []
    status = "ok"
    err_msg: str | None = None
    last_dev_metrics: dict[str, Any] = {}

    def _eval_active_model() -> dict[str, Any]:
        if ema is not None:
            ema.apply_to(model)
            try:
                return evaluate_model(model, dev_eval_examples, depths=eval_depths)
            finally:
                ema.restore(model)
        return evaluate_model(model, dev_eval_examples, depths=eval_depths)

    def _collect_trace(step: int) -> None:
        if diagnostic_panel is None:
            return
        act_path = (
            Path(activation_storage_dir) / run_id / f"acts_step_{step:06d}.pt"
            if activation_storage_dir is not None
            else None
        )
        if ema is not None:
            ema.apply_to(model)
            try:
                tr = collect_reasoning_traces(model, diagnostic_panel, checkpoint_step=step, activation_save_path=act_path)
            finally:
                ema.restore(model)
        else:
            tr = collect_reasoning_traces(model, diagnostic_panel, checkpoint_step=step, activation_save_path=act_path)
        trace_records.append(tr)

    use_bf16 = recipe.dtype == "bf16"

    with FoundryResourceGuard(resource_policy) as guard:
        try:
            # Step 0 checkpoint (untrained initialization baseline)
            if ckpt_mgr is not None and 0 in ckpt_set:
                last_dev_metrics = _eval_active_model()
                _collect_trace(0)
                ckpt_mgr.save_checkpoint(
                    step=0,
                    model=model,
                    optimizer=optimizer,
                    model_spec=eff_spec.to_dict(),
                    recipe=recipe.to_dict(),
                    init_seed=init_seed,
                    dataset_manifest=d_manifest,
                    train_loss=float("nan") if not recent_losses else recent_losses[-1],
                    lr=float(optimizer.param_groups[0]["lr"]),
                    grad_norms={},
                    update_norms={},
                    dev_metrics={k: v for k, v in last_dev_metrics.items() if k != "root_means"},
                    resource_snapshot=guard.snapshot().to_dict(),
                    elapsed_wall_s=time.perf_counter() - t0,
                )

            mb_cursor = 0
            for step in range(1, total_steps + 1):
                if deadline is not None and time.time() >= deadline:
                    status = "stopped_deadline"
                    break

                need_ckpt = ckpt_mgr is not None and step in ckpt_set
                need_influence = influence_capture_steps is not None and step in influence_capture_steps
                prev_weights: dict[str, torch.Tensor] | None = None
                pre_opt_state: dict[str, Any] | None = None
                if need_ckpt or need_influence:
                    prev_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if need_influence:
                    pre_opt_state = copy.deepcopy(optimizer.state_dict())

                model.train()
                optimizer.zero_grad(set_to_none=True)
                step_loss_val = 0.0
                step_example_ids: list[str] = []
                step_examples: list[ReasoningExample] = []

                for _ in range(recipe.grad_accum_steps):
                    idxs = b_schedule[mb_cursor]
                    mb_cursor += 1
                    mb_exs = [train_dataset.examples[i] for i in idxs]
                    step_example_ids.extend(ex.example_id for ex in mb_exs)
                    if need_influence:
                        step_examples.extend(mb_exs)
                    batch = collate_examples(mb_exs)
                    if use_bf16:
                        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                            out = model(
                                batch["input_ids"],
                                task_ids=batch["task_ids"],
                                attn_mask=batch["attn_mask"],
                                constraint_mask=batch.get("constraint_mask"),
                            )
                            loss, _ = compute_foundry_loss(out, batch, recipe, train_dataset.supervision_target_mode)
                    else:
                        out = model(
                            batch["input_ids"],
                            task_ids=batch["task_ids"],
                            attn_mask=batch["attn_mask"],
                            constraint_mask=batch.get("constraint_mask"),
                        )
                        loss, _ = compute_foundry_loss(out, batch, recipe, train_dataset.supervision_target_mode)

                    scaled = loss / float(recipe.grad_accum_steps)
                    scaled.backward()
                    step_loss_val += float(loss.detach().item()) / float(recipe.grad_accum_steps)
                    total_passes += int(out.recursive_forward_passes) * len(mb_exs)
                    examples_seen += len(mb_exs)

                if not math.isfinite(step_loss_val):
                    status = "failed"
                    err_msg = f"Non-finite loss at step {step}: {step_loss_val}"
                    break

                # Capture per-tensor gradient norms before clipping/stepping if needed
                grad_norms: dict[str, float] = {}
                pre_step_grads: dict[str, torch.Tensor] | None = None
                if need_ckpt or need_influence:
                    for n_p, p in model.named_parameters():
                        if p.grad is not None:
                            grad_norms[n_p] = float(p.grad.detach().float().norm().item())
                if need_influence:
                    pre_step_grads = {
                        n_p: p.grad.detach().cpu().clone()
                        for n_p, p in model.named_parameters()
                        if p.grad is not None
                    }

                if recipe.grad_clip > 0.0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)

                cur_lr = float(optimizer.param_groups[0]["lr"])
                optimizer.step()
                scheduler.step()
                if ema is not None:
                    ema.update(model)

                steps_done = step
                recent_losses.append(step_loss_val)
                if ckpt_mgr is not None:
                    ckpt_mgr.record_batch_ids(step, step_example_ids)

                update_norms: dict[str, float] = {}
                if prev_weights is not None:
                    cur_sd = model.state_dict()
                    for k, w_old in prev_weights.items():
                        if cur_sd[k].is_floating_point():
                            update_norms[k] = float((cur_sd[k].detach().cpu().float() - w_old.float()).norm().item())

                if need_influence and prev_weights is not None and pre_opt_state is not None:
                    cap_path: str | None = None
                    if influence_storage_dir is not None:
                        p = Path(influence_storage_dir) / run_id / f"influence_step_{step:06d}.pt"
                        p.parent.mkdir(parents=True, exist_ok=True)
                        torch.save(
                            {
                                "step": step,
                                "lr": cur_lr,
                                "model_spec": eff_spec.to_dict(),
                                "recipe": recipe.to_dict(),
                                "supervision_target_mode": train_dataset.supervision_target_mode,
                                "weights_before": prev_weights,
                                "weights_after": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                                "optimizer_before": pre_opt_state,
                                "grads_before": pre_step_grads,
                                "batch_example_ids": step_example_ids,
                                "batch_roots": [ex.root_id for ex in step_examples],
                                "batch_difficulties": [ex.difficulty for ex in step_examples],
                                "batch_subskills": [ex.subskill for ex in step_examples],
                            },
                            p,
                        )
                        cap_path = str(p)
                    influence_captures.append({
                        "step": step,
                        "capture_path": cap_path,
                        "batch_example_ids": step_example_ids,
                        "batch_roots": [ex.root_id for ex in step_examples],
                        "mean_difficulty": round(sum(ex.difficulty for ex in step_examples) / max(len(step_examples), 1), 3),
                    })

                if need_ckpt and ckpt_mgr is not None:
                    last_dev_metrics = _eval_active_model()
                    _collect_trace(step)
                    ckpt_mgr.save_checkpoint(
                        step=step,
                        model=model,
                        optimizer=optimizer,
                        model_spec=eff_spec.to_dict(),
                        recipe=recipe.to_dict(),
                        init_seed=init_seed,
                        dataset_manifest=d_manifest,
                        train_loss=step_loss_val,
                        lr=cur_lr,
                        grad_norms=grad_norms,
                        update_norms=update_norms,
                        dev_metrics={k: v for k, v in last_dev_metrics.items() if k != "root_means"},
                        resource_snapshot=guard.snapshot().to_dict(),
                        elapsed_wall_s=time.perf_counter() - t0,
                    )

                guard.check()

            # Always run final evaluation if not already done at final step
            if not last_dev_metrics or (ckpt_mgr is not None and steps_done not in ckpt_set):
                last_dev_metrics = _eval_active_model()
                if diagnostic_panel is not None and (not trace_records or trace_records[-1]["checkpoint_step"] != steps_done):
                    _collect_trace(steps_done)

        except ResourceBudgetExceeded as exc:
            status = "resource_exceeded"
            err_msg = str(exc)
        except Exception as exc:
            status = "failed"
            err_msg = f"{type(exc).__name__}: {exc}"
        snap = guard.snapshot()

    wall_s = max(1e-6, time.perf_counter() - t0)
    cpu_s = max(1e-6, time.process_time() - c0)
    atlas = build_2d_learning_atlas(trace_records) if trace_records else None
    final_loss = sum(recent_losses[-10:]) / max(len(recent_losses[-10:]), 1) if recent_losses else float("nan")

    return TrainRunResult(
        run_id=run_id,
        status=status,
        model=model,
        model_spec=eff_spec.to_dict(),
        recipe=recipe.to_dict(),
        dataset_manifest=d_manifest,
        steps_completed=steps_done,
        examples_seen=examples_seen,
        recursive_forward_passes=total_passes,
        wall_seconds=wall_s,
        cpu_seconds=cpu_s,
        examples_per_sec=examples_seen / wall_s,
        steps_per_sec=steps_done / wall_s,
        peak_incremental_rss_mb=snap.peak_incremental_rss_mb,
        final_train_loss=final_loss,
        final_dev_metrics=last_dev_metrics,
        checkpoint_manifest_path=str(checkpoint_manifest_path) if checkpoint_manifest_path else None,
        learning_atlas=atlas,
        influence_captures=influence_captures,
        error=err_msg,
    )
