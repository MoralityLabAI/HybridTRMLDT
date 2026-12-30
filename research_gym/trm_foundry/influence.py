"""Section 10: Training influence, delta_W geometry, TinyLoRA approximations, and counterfactual step replay.

Connects individual training minibatches to subsequent skill changes on a fixed diagnostic panel:
- Measures actual delta_W = W_after - W_before
- Compares actual delta_W against:
  1. Gradient-aligned direction (-grad, matched per-tensor Frobenius norm)
  2. Top-1 PCA/SVD direction of delta_W (matched norm)
  3. Matched-dose random Gaussian update (mean over seeds)
  4. TinyLoRA rank-r SVD approximations (r in {1, 2, 4, 8})
  5. Exact counterfactual minibatch replays from the IDENTICAL checkpoint and optimizer state
     using alternative training-only batches (easy, hard, repair, random uniform).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch

from .datasets import ReasoningExample, collate_examples, verify_prediction
from .engine import compute_foundry_loss
from .models import ModelSpec, build_model
from .registry import TrainingRecipe


@torch.no_grad()
def _eval_diagnostic_panel(model: torch.nn.Module, panel: list[ReasoningExample]) -> dict[str, Any]:
    model.eval()
    batch = collate_examples(panel)
    out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
    )
    logits = out.final_logits.float()
    preds = logits.argmax(dim=-1)

    mask = batch["loss_mask"]
    ce_tok = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        batch["target_ids"].reshape(-1),
        reduction="none",
    ).view_as(mask)
    mean_loss = float((ce_tok * mask).sum().item() / mask.sum().clamp_min(1.0).item())

    tier_hits: dict[str, list[int]] = {}
    solved_all: list[int] = []
    cell_flags: list[list[bool]] = []
    for i, ex in enumerate(panel):
        L = len(ex.target_ids)
        pseq = preds[i, :L].tolist()
        ok = 1 if verify_prediction(ex, pseq)["solved"] else 0
        solved_all.append(ok)
        tier_hits.setdefault(ex.difficulty_tier, []).append(ok)
        scored = [p for p, m in enumerate(ex.loss_mask) if m > 0] or list(range(L))
        cell_flags.append([pseq[p] == ex.target_ids[p] for p in scored])

    cell_acc = sum(sum(f) / len(f) for f in cell_flags) / max(len(cell_flags), 1)
    return {
        "loss": mean_loss,
        "exact_acc": sum(solved_all) / max(len(solved_all), 1),
        "cell_acc": cell_acc,
        "tier_exact": {t: sum(v) / len(v) for t, v in sorted(tier_hits.items())},
        "cell_flags": cell_flags,
    }


def _diff_metrics(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    rec_n = rec_d = cor_n = cor_d = 0
    for f0, f1 in zip(before["cell_flags"], after["cell_flags"]):
        for a, b in zip(f0, f1):
            if not a:
                rec_d += 1
                if b:
                    rec_n += 1
            else:
                cor_d += 1
                if not b:
                    cor_n += 1
    tier_deltas = {
        t: round(after["tier_exact"].get(t, 0.0) - before["tier_exact"].get(t, 0.0), 5)
        for t in sorted(set(before["tier_exact"]) | set(after["tier_exact"]))
    }
    return {
        "delta_loss": round(after["loss"] - before["loss"], 6),
        "delta_exact_acc": round(after["exact_acc"] - before["exact_acc"], 5),
        "delta_cell_acc": round(after["cell_acc"] - before["cell_acc"], 5),
        "cells_recovered_rate": round(rec_n / rec_d, 5) if rec_d else 0.0,
        "cells_corrupted_rate": round(cor_n / cor_d, 5) if cor_d else 0.0,
        "tier_exact_deltas": tier_deltas,
    }


def _cosine_delta(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    dot = na = nb = 0.0
    for k in a:
        if k in b and a[k].is_floating_point():
            x = a[k].float().reshape(-1)
            y = b[k].float().reshape(-1)
            dot += float((x * y).sum().item())
            na += float((x * x).sum().item())
            nb += float((y * y).sum().item())
    denom = (na * nb) ** 0.5
    return round(dot / denom, 5) if denom > 1e-12 else 0.0


def _apply_delta_and_eval(
    model: torch.nn.Module,
    w_before: dict[str, torch.Tensor],
    delta: dict[str, torch.Tensor],
    panel: list[ReasoningExample],
    base_eval: dict[str, Any],
) -> dict[str, Any]:
    patched = {
        k: (w_before[k] + delta[k].to(dtype=w_before[k].dtype)) if k in delta else w_before[k]
        for k in w_before
    }
    model.load_state_dict(patched)
    ev = _eval_diagnostic_panel(model, panel)
    return _diff_metrics(base_eval, ev)


def _replay_alternative_batch(
    model: torch.nn.Module,
    w_before: dict[str, torch.Tensor],
    opt_before: dict[str, Any],
    recipe: TrainingRecipe,
    alt_batch_examples: list[ReasoningExample],
    supervision_target_mode: str,
) -> dict[str, torch.Tensor]:
    """Replay one exact optimizer step from identical weights and AdamW state on an alternative minibatch."""
    model.load_state_dict({k: v.clone() for k, v in w_before.items()})
    opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay, betas=(0.9, 0.95))
    opt.load_state_dict(copy.deepcopy(opt_before))

    model.train()
    opt.zero_grad(set_to_none=True)
    batch = collate_examples(alt_batch_examples)
    out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
    )
    loss, _ = compute_foundry_loss(out, batch, recipe, supervision_target_mode)
    loss.backward()
    if recipe.grad_clip > 0.0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), recipe.grad_clip)
    opt.step()

    w_after = model.state_dict()
    return {
        k: (w_after[k].detach().cpu().float() - w_before[k].detach().cpu().float())
        for k in w_before
        if w_before[k].is_floating_point()
    }


def analyze_step_influence(
    capture_path: Path,
    diagnostic_panel: list[ReasoningExample],
    alternative_batches: dict[str, list[ReasoningExample]],
    *,
    tinylora_ranks: tuple[int, ...] = (1, 2, 4, 8),
    random_seeds: tuple[int, ...] = (7, 19, 31),
) -> dict[str, Any]:
    """Analyze a captured optimizer step: delta_W vs grad, PCA, random, TinyLoRA, and batch replays."""
    cap = torch.load(Path(capture_path), map_location="cpu", weights_only=False)
    spec = ModelSpec(**cap["model_spec"])
    rec_d = {k: v for k, v in cap["recipe"].items() if k != "effective_batch_size"}
    recipe = TrainingRecipe(**rec_d)
    sup_mode = cap.get("supervision_target_mode", "final")

    model = build_model(spec)
    w_before: dict[str, torch.Tensor] = cap["weights_before"]
    w_after: dict[str, torch.Tensor] = cap["weights_after"]
    opt_before: dict[str, Any] = cap["optimizer_before"]
    grads_before: dict[str, torch.Tensor] = cap.get("grads_before") or {}

    delta_actual = {
        k: (w_after[k].float() - w_before[k].float())
        for k in w_before
        if w_before[k].is_floating_point()
    }
    total_delta_norm = math.sqrt(sum(float((v * v).sum().item()) for v in delta_actual.values()))

    model.load_state_dict(w_before)
    base_eval = _eval_diagnostic_panel(model, diagnostic_panel)

    comparisons: dict[str, Any] = {}
    # 1. Actual update
    comparisons["actual_update"] = {
        **_apply_delta_and_eval(model, w_before, delta_actual, diagnostic_panel, base_eval),
        "cosine_with_actual": 1.0,
        "delta_frobenius_norm": round(total_delta_norm, 6),
    }

    # 2. Gradient-aligned direction (-grad, matched per-tensor Frobenius norm)
    if grads_before:
        delta_grad: dict[str, torch.Tensor] = {}
        for k, dw in delta_actual.items():
            if k in grads_before:
                g = -grads_before[k].float()
                gn = float(g.norm().item())
                dn = float(dw.norm().item())
                delta_grad[k] = g * (dn / max(gn, 1e-12)) if gn > 1e-12 else torch.zeros_like(dw)
            else:
                delta_grad[k] = torch.zeros_like(dw)
        comparisons["grad_aligned_matched_dose"] = {
            **_apply_delta_and_eval(model, w_before, delta_grad, diagnostic_panel, base_eval),
            "cosine_with_actual": _cosine_delta(delta_grad, delta_actual),
        }

    # 3. Top-1 PCA/SVD direction of delta_W (rescaled to exact per-tensor Frobenius norm)
    delta_pca: dict[str, torch.Tensor] = {}
    for k, dw in delta_actual.items():
        if dw.ndim == 2 and min(dw.shape) >= 2:
            u, s, vh = torch.linalg.svd(dw, full_matrices=False)
            r1 = (u[:, :1] * s[:1]) @ vh[:1, :]
            delta_pca[k] = r1 * (float(dw.norm().item()) / max(float(r1.norm().item()), 1e-12))
        else:
            delta_pca[k] = dw.clone()
    comparisons["pca_top1_matched_dose"] = {
        **_apply_delta_and_eval(model, w_before, delta_pca, diagnostic_panel, base_eval),
        "cosine_with_actual": _cosine_delta(delta_pca, delta_actual),
    }

    # 4. Random matched-dose updates (averaged across random_seeds)
    rand_runs = []
    for sd in random_seeds:
        gen = torch.Generator().manual_seed(sd + int(cap["step"]))
        delta_rand: dict[str, torch.Tensor] = {}
        for k, dw in delta_actual.items():
            r_t = torch.randn(dw.shape, generator=gen, dtype=torch.float32)
            delta_rand[k] = r_t * (float(dw.norm().item()) / max(float(r_t.norm().item()), 1e-12))
        res = _apply_delta_and_eval(model, w_before, delta_rand, diagnostic_panel, base_eval)
        res["cosine_with_actual"] = _cosine_delta(delta_rand, delta_actual)
        rand_runs.append(res)
    comparisons["random_matched_dose_mean"] = {
        "delta_loss": round(sum(r["delta_loss"] for r in rand_runs) / len(rand_runs), 6),
        "delta_exact_acc": round(sum(r["delta_exact_acc"] for r in rand_runs) / len(rand_runs), 5),
        "delta_cell_acc": round(sum(r["delta_cell_acc"] for r in rand_runs) / len(rand_runs), 5),
        "cells_recovered_rate": round(sum(r["cells_recovered_rate"] for r in rand_runs) / len(rand_runs), 5),
        "cells_corrupted_rate": round(sum(r["cells_corrupted_rate"] for r in rand_runs) / len(rand_runs), 5),
        "cosine_with_actual": round(sum(r["cosine_with_actual"] for r in rand_runs) / len(rand_runs), 5),
    }

    # 5. TinyLoRA rank-r approximations of delta_W (unscaled true low-rank projection + energy ratio!)
    tinylora_results: dict[str, Any] = {}
    for rank in tinylora_ranks:
        delta_lr: dict[str, torch.Tensor] = {}
        kept_e = tot_e = 0.0
        for k, dw in delta_actual.items():
            if dw.ndim == 2 and min(dw.shape) >= 2:
                u, s, vh = torch.linalg.svd(dw, full_matrices=False)
                rr = min(rank, s.numel())
                approx = (u[:, :rr] * s[:rr]) @ vh[:rr, :]
                delta_lr[k] = approx
                kept_e += float((approx * approx).sum().item())
                tot_e += float((dw * dw).sum().item())
            else:
                delta_lr[k] = dw.clone()
                kept_e += float((dw * dw).sum().item())
                tot_e += float((dw * dw).sum().item())
        tinylora_results[f"rank_{rank}"] = {
            **_apply_delta_and_eval(model, w_before, delta_lr, diagnostic_panel, base_eval),
            "energy_retained_ratio": round(kept_e / max(tot_e, 1e-12), 5),
            "cosine_with_actual": _cosine_delta(delta_lr, delta_actual),
        }

    # 6. Counterfactual minibatch replays from IDENTICAL checkpoint & optimizer state
    replay_results: dict[str, Any] = {}
    for alt_name, alt_exs in alternative_batches.items():
        if not alt_exs:
            continue
        delta_alt = _replay_alternative_batch(model, w_before, opt_before, recipe, alt_exs, sup_mode)
        replay_results[alt_name] = {
            **_apply_delta_and_eval(model, w_before, delta_alt, diagnostic_panel, base_eval),
            "cosine_with_actual": _cosine_delta(delta_alt, delta_actual),
            "batch_size": len(alt_exs),
            "mean_difficulty": round(sum(ex.difficulty for ex in alt_exs) / len(alt_exs), 3),
        }

    return {
        "step": int(cap["step"]),
        "lr": float(cap["lr"]),
        "batch_example_ids": cap["batch_example_ids"],
        "batch_unique_roots": len(set(cap["batch_roots"])),
        "batch_mean_difficulty": round(sum(cap["batch_difficulties"]) / max(len(cap["batch_difficulties"]), 1), 3),
        "panel_baseline": {
            "loss": round(base_eval["loss"], 6),
            "exact_acc": round(base_eval["exact_acc"], 5),
            "cell_acc": round(base_eval["cell_acc"], 5),
        },
        "comparisons": comparisons,
        "tinylora": tinylora_results,
        "counterfactual_replays": replay_results,
    }


import math  # noqa: E402
