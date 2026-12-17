"""Experiment runners for LoopFactor-Bench v1 (Public Suite, 2x2 Factorization, and Live Basil-1B NPU Probe).

Uses K-root vectorized ``BatchedBenchModel`` for TRM and LDT multi-seed runs on CUDA (exact 1e-5
per-root mathematical independence, ~5x speedup on Windows WDDM) and applies identical fair
type-domain logit masking (``constraint_mask``) across NonLooped, TRM, and LDT.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from research_gym.bpd_steering_bench.batched import BatchedBenchModel
from research_gym.bpd_steering_bench.bpd_engine import canonical_svd_project
from research_gym.bpd_steering_bench.models import BenchModelSpec, LDTBenchModel
from research_gym.trm_foundry.datasets import (
    VOCAB_SIZE,
    ReasoningExample,
    collate_examples,
)

from .factored_bench import (
    CELL_NAMES,
    LOOPFACTOR_SEQ_LEN,
    build_loopfactor_bundle,
    build_text_latin_probe_cases,
    verify_loopfactor_example,
)
from .models_and_metrics import (
    build_loopfactor_model,
    compute_factor_decomposition,
    compute_loop_contraction,
    evaluate_ttt_meta_adaptation,
)
from .public_suite import (
    PUBLIC_SUITE_FAMILIES,
    PUBLIC_SUITE_REGISTRY,
    audit_public_suite,
    generate_public_family,
    verify_public_example,
)


def _collate_to_device(examples: list[ReasoningExample], device: torch.device) -> dict[str, torch.Tensor]:
    batch = collate_examples(examples)
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}


def _paired_bootstrap(a: list[float], b: list[float], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    assert len(a) == len(b) and len(a) > 0
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    mean_d = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boots: list[float] = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        boots.append(s)
    boots.sort()
    return {
        "n": n,
        "mean_delta": round(mean_d, 4),
        "ci95": [round(boots[int(0.025 * n_boot)], 4), round(boots[int(0.975 * n_boot)], 4)],
        "wins": sum(1 for d in diffs if d > 1e-9),
        "losses": sum(1 for d in diffs if d < -1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
    }


def _mean_sd(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "sd": 0.0}
    m = sum(vals) / len(vals)
    var = sum((v - m) ** 2 for v in vals) / max(1, len(vals) - 1) if len(vals) > 1 else 0.0
    return {"mean": round(m, 4), "sd": round(math.sqrt(var), 4)}


def _make_arch_spec(
    arch: str,
    *,
    max_seq_len: int = 64,
    num_tasks: int = 8,
    d_model: int = 128,
    n_inner: int = 1,
    supervision_steps: int = 4,
) -> BenchModelSpec:
    if arch == "non_looped":
        # Parameter-matched 3-layer untied Transformer (~530K params at d=128, S=1 fixed)
        return BenchModelSpec(
            name="NonLooped_S1",
            arch_family="non_looped",
            vocab_size=VOCAB_SIZE,
            max_seq_len=max_seq_len,
            num_tasks=num_tasks,
            d_model=d_model,
            n_layers=3,
            n_heads=4,
            ffn_dim=272,
            n_inner=1,
            supervision_steps=1,
        )
    if arch == "trm":
        return BenchModelSpec(
            name="TRM",
            arch_family="trm",
            vocab_size=VOCAB_SIZE,
            max_seq_len=max_seq_len,
            num_tasks=num_tasks,
            d_model=d_model,
            n_layers=2,
            n_heads=4,
            ffn_dim=352,
            n_inner=n_inner,
            supervision_steps=supervision_steps,
        )
    if arch == "ldt":
        return BenchModelSpec(
            name="LDT_Clean",
            arch_family="ldt",
            vocab_size=VOCAB_SIZE,
            max_seq_len=max_seq_len,
            num_tasks=num_tasks,
            d_model=d_model,
            n_layers=2,
            n_heads=4,
            ffn_dim=352,
            n_inner=n_inner,
            supervision_steps=supervision_steps,
            lattice_mode="gated_revision",
            use_initial_lattice=True,
        )
    raise ValueError(f"Unknown arch={arch!r}")


def _fair_task_loss(
    model: nn.Module,
    out: Any,
    batch: dict[str, torch.Tensor],
    *,
    progressive: bool = True,
    ldt_lattice_aux_weight: float = 0.20,
    is_batched_ldt: bool = False,
) -> torch.Tensor:
    """Fair type-domain-masked cross-entropy loss across NonLooped, TRM, and LDT (single or K-root)."""
    logits_list = out.logits_per_step
    S = len(logits_list)
    mask = batch["loss_mask"]  # [B, L] or [K, B, L]
    tgt = batch["target_ids"]
    cm = batch.get("constraint_mask")
    ws = [s + 1 for s in range(S)] if progressive else [1] * S
    wsum = float(sum(ws))

    if mask.ndim == 2:
        denom = mask.sum().clamp_min(1.0)
        loss = logits_list[0].new_zeros(())
        for w, lg in zip(ws, logits_list, strict=True):
            lg_m = lg.masked_fill(~cm, -1e4) if cm is not None else lg
            ce = F.cross_entropy(lg_m.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none")
            loss = loss + (w / wsum) * (ce.view_as(mask) * mask).sum() / denom
        if (isinstance(model, LDTBenchModel) or is_batched_ldt) and out.lattice_probs_per_step and ldt_lattice_aux_weight > 0.0:
            lat = loss.new_zeros(())
            for w, a_s in zip(ws, out.lattice_probs_per_step, strict=True):
                gp = a_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-6)
                lat = lat + (w / wsum) * (-torch.log(gp) * mask).sum() / denom
            loss = loss + float(ldt_lattice_aux_weight) * lat
        return loss

    # K-root batched path: [K, B, L, V] -> compute strictly independent per-root mean loss, then sum!
    K = mask.shape[0]
    denom = mask.reshape(K, -1).sum(dim=1).clamp_min(1.0)  # [K]
    per_root = logits_list[0].new_zeros((K,))
    for w, lg in zip(ws, logits_list, strict=True):
        lg_m = lg.masked_fill(~cm, -1e4) if cm is not None else lg
        ce = F.cross_entropy(lg_m.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view_as(mask)
        per_root = per_root + (w / wsum) * (ce * mask).reshape(K, -1).sum(dim=1) / denom
    if (isinstance(model, LDTBenchModel) or is_batched_ldt) and out.lattice_probs_per_step and ldt_lattice_aux_weight > 0.0:
        lat_k = per_root.new_zeros((K,))
        for w, a_s in zip(ws, out.lattice_probs_per_step, strict=True):
            gp = a_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-6)
            lat_k = lat_k + (w / wsum) * (-torch.log(gp) * mask).reshape(K, -1).sum(dim=1) / denom
        per_root = per_root + float(ldt_lattice_aux_weight) * lat_k
    return per_root


def _clip_batched_grad_norm_(params: list[nn.Parameter], k_roots: int, max_norm: float) -> None:
    """Strictly per-root gradient clipping with zero cross-root coupling."""
    dev = params[0].device
    sq = torch.zeros((k_roots,), device=dev, dtype=torch.float32)
    for p in params:
        if p.grad is not None:
            sq = sq + p.grad.float().reshape(k_roots, -1).pow(2).sum(dim=1)
    norms = sq.sqrt().clamp_min(1e-12)
    scale = torch.clamp(float(max_norm) / norms, max=1.0)
    for p in params:
        if p.grad is not None:
            view_shape = [k_roots] + [1] * (p.grad.ndim - 1)
            p.grad.mul_(scale.view(*view_shape).to(p.grad.dtype))


def _train_single_model(
    model: nn.Module,
    train_all: dict[str, torch.Tensor],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    progressive: bool = True,
    use_late_svd: bool = False,
    svd_rank: int = 16,
    svd_start_frac: float = 0.50,
    contraction_weight: float = 0.0,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed + 1009)
    try:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2, fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    n_train = int(train_all["input_ids"].shape[0])
    use_attn = not bool(train_all["attn_mask"].all().item())
    svd_start = int(steps * svd_start_frac)
    warmup = max(15, steps // 15)
    t0 = time.perf_counter()
    losses: list[float] = []

    model.train()
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            frac = (step - warmup) / max(1, steps - warmup - 1)
            cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx = torch.randint(0, n_train, (batch_size,), device=device, generator=gen)
        mb = {k: v.index_select(0, idx) for k, v in train_all.items()}

        pre_weights: dict[str, torch.Tensor] | None = None
        if use_late_svd and step >= svd_start:
            pre_weights = {name: p.detach().clone() for name, p in model.shared_core_weight_matrices()}

        opt.zero_grad(set_to_none=True)
        out = model(
            mb["input_ids"],
            task_ids=mb["task_ids"],
            attn_mask=mb["attn_mask"] if use_attn else None,
            constraint_mask=mb.get("constraint_mask"),
            capture_states=(contraction_weight > 0.0),
        )
        loss = _fair_task_loss(model, out, mb, progressive=progressive)
        if contraction_weight > 0.0 and len(out.z_states) >= 3:
            d_last = (out.z_states[-1] - out.z_states[-2]).pow(2).mean()
            loss = loss + float(contraction_weight) * d_last
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if pre_weights is not None:
            with torch.no_grad():
                for name, param in model.shared_core_weight_matrices():
                    delta = param.data - pre_weights[name]
                    proj, _ = canonical_svd_project(delta, rank=svd_rank)
                    param.data.copy_(pre_weights[name] + proj.to(param.dtype))

        losses.append(float(loss.detach().item()))

    return {
        "steps": steps,
        "wall_s": round(time.perf_counter() - t0, 2),
        "loss_start": round(losses[0], 4) if losses else None,
        "loss_end": round(losses[-1], 4) if losses else None,
        "params": int(model.count_parameters()),
    }


def _train_batched_models(
    spec: BenchModelSpec,
    seeds: list[int],
    train_all: dict[str, torch.Tensor],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    progressive: bool = True,
    use_late_svd: bool = False,
    svd_rank: int = 16,
    svd_start_frac: float = 0.50,
    contraction_weight: float = 0.0,
) -> tuple[list[nn.Module], list[dict[str, Any]]]:
    """Train K strictly independent TRM/LDT roots simultaneously via BatchedBenchModel."""
    K = len(seeds)
    init_states: list[dict[str, torch.Tensor]] = []
    param_count = 0
    for sd in seeds:
        torch.manual_seed(sd)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(sd)
        tmp = build_loopfactor_model(spec)
        param_count = int(tmp.count_parameters())
        init_states.append({k: v.detach().clone() for k, v in tmp.state_dict().items()})

    bm = BatchedBenchModel(K, spec).to(device)
    bm.load_from_single_states(init_states)
    params = [p for p in bm.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2, fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

    gens = []
    for sd in seeds:
        g = torch.Generator(device=device)
        g.manual_seed(sd + 1009)
        gens.append(g)

    n_train = int(train_all["input_ids"].shape[0])
    svd_start = int(steps * svd_start_frac)
    warmup = max(15, steps // 15)
    t0 = time.perf_counter()
    loss_start_k: list[float] | None = None
    loss_end_k: list[float] = [0.0] * K
    is_ldt = spec.arch_family == "ldt"

    bm.train()
    for step in range(steps):
        if step < warmup:
            cur_lr = lr * float(step + 1) / float(warmup)
        else:
            frac = (step - warmup) / max(1, steps - warmup - 1)
            cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        idx_k = torch.stack([torch.randint(0, n_train, (batch_size,), device=device, generator=g) for g in gens], dim=0)
        flat_idx = idx_k.reshape(-1)
        mb: dict[str, torch.Tensor] = {}
        for k_key, v in train_all.items():
            if k_key in ("input_ids", "target_ids", "loss_mask", "task_ids", "constraint_mask"):
                sel = v.index_select(0, flat_idx)
                mb[k_key] = sel.reshape(K, batch_size, *v.shape[1:])

        pre_weights: dict[str, torch.Tensor] | None = None
        if use_late_svd and step >= svd_start:
            pre_weights = {name: p.detach().clone() for name, p in bm.shared_core_weight_matrices()}

        opt.zero_grad(set_to_none=True)
        out = bm(
            mb["input_ids"],
            task_ids=mb["task_ids"],
            constraint_mask=mb.get("constraint_mask"),
            capture_states=(contraction_weight > 0.0),
        )
        per_root = _fair_task_loss(bm, out, mb, progressive=progressive, is_batched_ldt=is_ldt)
        if contraction_weight > 0.0 and len(out.z_states) >= 3:
            d_last_k = (out.z_states[-1] - out.z_states[-2]).pow(2).reshape(K, -1).mean(dim=1)
            per_root = per_root + float(contraction_weight) * d_last_k
        per_root.sum().backward()
        _clip_batched_grad_norm_(params, K, 1.0)
        opt.step()

        if pre_weights is not None:
            with torch.no_grad():
                for name, param in bm.shared_core_weight_matrices():
                    # Project each root k independently!
                    for k_i in range(K):
                        delta = param.data[k_i] - pre_weights[name][k_i]
                        proj, _ = canonical_svd_project(delta, rank=svd_rank)
                        param.data[k_i].copy_(pre_weights[name][k_i] + proj.to(param.dtype))

        if step == 0:
            loss_start_k = [round(float(x), 4) for x in per_root.detach().cpu().tolist()]
        if step == steps - 1:
            loss_end_k = [round(float(x), 4) for x in per_root.detach().cpu().tolist()]

    wall_total = round(time.perf_counter() - t0, 2)
    models = [bm.export_single(k_i, device=device) for k_i in range(K)]
    metas = [
        {
            "steps": steps,
            "wall_s": round(wall_total / float(K), 2),
            "batched_wall_s": wall_total,
            "loss_start": loss_start_k[k_i] if loss_start_k else None,
            "loss_end": loss_end_k[k_i],
            "params": param_count,
        }
        for k_i in range(K)
    ]
    return models, metas


# =========================================================================
# CAMPAIGN A: AGGREGATED PUBLIC + INTERNAL TRM/LDT/dLLM SUITE
# =========================================================================

def run_public_suite(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    eval_depths = (1, 4, 8)

    audit = audit_public_suite(train_count=min(256, args.train_size), dev_count=min(64, args.dev_size))
    print(f"=== Campaign A: Aggregated Public + Internal Suite on {device} ({len(families)} families x 3 archs x {len(seeds)} seeds) ===", flush=True)

    results: dict[str, Any] = {
        "schema": "htl.loopfactor_bench.public_suite.v1",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "families": families,
        "seeds": seeds,
        "steps": args.steps,
        "registry": {f: PUBLIC_SUITE_REGISTRY[f] for f in families},
        "audit": audit,
        "per_family": {},
    }

    for fam in families:
        tr_exs = generate_public_family(fam, "train", args.train_size)
        dv_exs = generate_public_family(fam, "dev_eval", args.dev_size)
        seq_len = max(len(tr_exs[0].input_ids), len(dv_exs[0].input_ids))
        tr_all = _collate_to_device(tr_exs, device)
        dv_batch = _collate_to_device(dv_exs, device)
        use_attn_dv = not bool(dv_batch["attn_mask"].all().item())
        fam_res: dict[str, Any] = {"seq_len": seq_len, "train_n": len(tr_exs), "dev_n": len(dv_exs), "archs": {}}

        for arch in ("non_looped", "trm", "ldt"):
            spec = _make_arch_spec(
                arch,
                max_seq_len=max(64, seq_len),
                num_tasks=len(PUBLIC_SUITE_FAMILIES),
                n_inner=1,
                supervision_steps=4,
            )
            if arch in ("trm", "ldt") and not use_attn_dv and bool(tr_all["attn_mask"].all().item()):
                models, tr_metas = _train_batched_models(
                    spec,
                    seeds,
                    tr_all,
                    device=device,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    progressive=False,
                )
            else:
                models = []
                tr_metas = []
                for sd in seeds:
                    torch.manual_seed(sd)
                    m = build_loopfactor_model(spec).to(device)
                    meta = _train_single_model(
                        m,
                        tr_all,
                        device=device,
                        steps=args.steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        seed=sd,
                        progressive=False,
                    )
                    models.append(m)
                    tr_metas.append(meta)

            seed_runs: list[dict[str, Any]] = []
            cm_dv = dv_batch.get("constraint_mask")
            for sd, model, tr_meta in zip(seeds, models, tr_metas, strict=True):
                model.eval()
                by_s: dict[int, float] = {}
                with torch.no_grad():
                    for s_val in eval_depths:
                        out = model(
                            dv_batch["input_ids"],
                            task_ids=dv_batch["task_ids"],
                            attn_mask=dv_batch["attn_mask"] if use_attn_dv else None,
                            constraint_mask=cm_dv,
                            supervision_steps=s_val,
                        )
                        lg = out.final_logits.masked_fill(~cm_dv, -1e4) if cm_dv is not None else out.final_logits
                        preds = lg.argmax(dim=-1).cpu().tolist()
                        ok = sum(1 for ex, pr in zip(dv_exs, preds, strict=True) if verify_public_example(ex, pr))
                        by_s[s_val] = round(ok / max(1, len(dv_exs)), 4)
                seed_runs.append(
                    {
                        "seed": sd,
                        "train": tr_meta,
                        "exact_by_s": by_s,
                        "loop_gain_s8_vs_s1": round(by_s[8] - by_s[1], 4),
                    }
                )

            fam_res["archs"][arch] = {
                "params": seed_runs[0]["train"]["params"],
                "exact_s1": _mean_sd([r["exact_by_s"][1] for r in seed_runs]),
                "exact_s4": _mean_sd([r["exact_by_s"][4] for r in seed_runs]),
                "exact_s8": _mean_sd([r["exact_by_s"][8] for r in seed_runs]),
                "loop_gain_s8_vs_s1": _mean_sd([r["loop_gain_s8_vs_s1"] for r in seed_runs]),
                "seeds": seed_runs,
            }
            print(
                f"  [{fam:22s}] {arch:10s} S1={fam_res['archs'][arch]['exact_s1']['mean']:.4f} "
                f"S4={fam_res['archs'][arch]['exact_s4']['mean']:.4f} "
                f"S8={fam_res['archs'][arch]['exact_s8']['mean']:.4f} "
                f"dLoop={fam_res['archs'][arch]['loop_gain_s8_vs_s1']['mean']:+.4f}",
                flush=True,
            )
        results["per_family"][fam] = fam_res

    (out_dir / "public_suite_report.json").write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return results


# =========================================================================
# CAMPAIGN B: LOOPFACTOR-2x2 UTILIZATION VS META-LEARNING FACTORIZATION
# =========================================================================

def _eval_loopfactor_cell(
    model: nn.Module,
    examples: list[ReasoningExample],
    batch: dict[str, torch.Tensor],
    *,
    s_val: int,
    capture_contraction: bool = False,
) -> dict[str, float]:
    model.eval()
    cm = batch.get("constraint_mask")
    with torch.no_grad():
        out = model(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=None,
            constraint_mask=cm,
            supervision_steps=s_val,
            capture_states=capture_contraction,
        )
        lg = out.final_logits.masked_fill(~cm, -1e4) if cm is not None else out.final_logits
        preds = lg.argmax(dim=-1).cpu().tolist()
    fh_hits = 0
    tr_hits = 0
    for ex, pred in zip(examples, preds, strict=True):
        ver = verify_loopfactor_example(ex, pred)
        if ver["final_hop_exact"]:
            fh_hits += 1
        if ver["trace_exact"]:
            tr_hits += 1
    n = max(1, len(examples))
    res = {
        "final_hop_exact": round(fh_hits / n, 4),
        "trace_exact": round(tr_hits / n, 4),
    }
    if capture_contraction:
        res.update(compute_loop_contraction(out.z_states))
    return res


def run_loopfactor(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    eval_depths = (1, 2, 4, 8, 12)

    bundle = build_loopfactor_bundle(
        train_size=args.train_size,
        eval_per_cell=args.eval_per_cell,
        n_ttt_rules=args.ttt_rules,
        seed=20261217,
    )
    assert bundle.audit["clean"], f"LoopFactor bundle audit failed: {bundle.audit}"

    tr_all = _collate_to_device(bundle.train, device)
    eval_batches = {c: _collate_to_device(exs, device) for c, exs in bundle.eval_cells.items()}
    k0_batches = {k: _collate_to_device(exs, device) for k, exs in bundle.zero_support_controls.items()}
    part_batches = {k: _collate_to_device(exs, device) for k, exs in bundle.partial_support_controls.items()}

    arms: list[tuple[str, str, dict[str, Any]]] = [
        ("NonLooped_S1", "non_looped", {"use_late_svd": False, "contraction_weight": 0.0}),
        ("TRM_S0_baseline", "trm", {"use_late_svd": False, "contraction_weight": 0.0}),
        ("TRM_BPD_late_svd", "trm", {"use_late_svd": True, "svd_rank": 16, "contraction_weight": 0.02}),
        ("LDT_S0_baseline", "ldt", {"use_late_svd": False, "contraction_weight": 0.0}),
        ("LDT_BPD_late_svd", "ldt", {"use_late_svd": True, "svd_rank": 16, "contraction_weight": 0.02}),
    ]

    print(
        f"=== Campaign B: LoopFactor-2x2 Utilization vs Meta-Learning on {device} "
        f"({len(arms)} arms x {len(seeds)} seeds, steps={args.steps}, vectorized K-root) ===",
        flush=True,
    )

    report: dict[str, Any] = {
        "schema": "htl.loopfactor_bench.factor_2x2.v2",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "seeds": seeds,
        "steps": args.steps,
        "eval_depths": list(eval_depths),
        "rule_partition_counts": bundle.rule_partition_counts,
        "bundle_audit": bundle.audit,
        "arms": {},
        "paired_contrasts": {},
        "paired_contrasts_trace": {},
    }

    per_arm_seed_fh: dict[str, list[dict[str, Any]]] = {}
    per_arm_seed_tr: dict[str, list[dict[str, Any]]] = {}

    for arm_name, arch, train_opts in arms:
        spec = _make_arch_spec(
            arch,
            max_seq_len=LOOPFACTOR_SEQ_LEN,
            num_tasks=2,
            d_model=args.d_model,
            n_inner=1,
            supervision_steps=4,
        )
        if arch in ("trm", "ldt"):
            models, tr_metas = _train_batched_models(
                spec,
                seeds,
                tr_all,
                device=device,
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                progressive=True,
                use_late_svd=bool(train_opts["use_late_svd"]),
                svd_rank=int(train_opts.get("svd_rank", 16)),
                contraction_weight=float(train_opts.get("contraction_weight", 0.0)),
            )
        else:
            models = []
            tr_metas = []
            for sd in seeds:
                torch.manual_seed(sd)
                m = build_loopfactor_model(spec).to(device)
                meta = _train_single_model(
                    m,
                    tr_all,
                    device=device,
                    steps=args.steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    seed=sd,
                    progressive=True,
                )
                models.append(m)
                tr_metas.append(meta)

        seed_records: list[dict[str, Any]] = []
        for sd, model, tr_meta in zip(seeds, models, tr_metas, strict=True):
            cell_scores_by_s: dict[str, dict[int, dict[str, float]]] = {}
            for c_name in CELL_NAMES:
                cell_scores_by_s[c_name] = {}
                for s_val in eval_depths:
                    cell_scores_by_s[c_name][s_val] = _eval_loopfactor_cell(
                        model,
                        bundle.eval_cells[c_name],
                        eval_batches[c_name],
                        s_val=s_val,
                        capture_contraction=(s_val == eval_depths[-1] and c_name in {"fixed_deep", "novel_deep"}),
                    )

            k0_scores = {
                k: _eval_loopfactor_cell(model, bundle.zero_support_controls[k], k0_batches[k], s_val=eval_depths[-1])
                for k in bundle.zero_support_controls
            }
            part_scores = {
                k: _eval_loopfactor_cell(model, bundle.partial_support_controls[k], part_batches[k], s_val=eval_depths[-1])
                for k in bundle.partial_support_controls
            }
            ttt_sum = evaluate_ttt_meta_adaptation(
                model,
                bundle.ttt_episodes,
                bundle.eval_cells["fixed_shallow"],
                collate_fn=_collate_to_device,
                device=device,
                eval_s=8,
                ttt_steps=15,
                ttt_lr=2e-3,
            )

            factors = compute_factor_decomposition(
                cell_scores_by_s=cell_scores_by_s,
                zero_support_scores=k0_scores,
                partial_support_scores=part_scores,
                ttt_summary=ttt_sum,
                metric_key="final_hop_exact",
            )
            factors_trace = compute_factor_decomposition(
                cell_scores_by_s=cell_scores_by_s,
                zero_support_scores=k0_scores,
                partial_support_scores=part_scores,
                ttt_summary=ttt_sum,
                metric_key="trace_exact",
            )
            seed_records.append(
                {
                    "seed": sd,
                    "train": tr_meta,
                    "cell_scores_by_s": {c: {str(k): v for k, v in m.items()} for c, m in cell_scores_by_s.items()},
                    "factors_final_hop": factors,
                    "factors_trace": factors_trace,
                }
            )
            print(
                f"  [{arm_name:18s} sd={sd}] l={tr_meta['loss_end']:.4f} | "
                f"FH(FS={factors['cells_at_s_max']['fixed_shallow']:.3f} FD={factors['cells_at_s_max']['fixed_deep']:.3f} "
                f"NS={factors['cells_at_s_max']['novel_shallow']:.3f} ND={factors['cells_at_s_max']['novel_deep']:.3f} "
                f"Uf={factors['utilization']['U_loop_fixed']:+.3f} Un={factors['utilization']['U_loop_novel']:+.3f} "
                f"M={factors['meta_learning']['M_icl']:+.3f} Mp={factors['meta_learning']['M_partial_csp']:+.3f} "
                f"I={factors['coupling']['I_UxM']:+.3f}) | "
                f"TR(FD_pk={factors_trace['cells_at_s_max']['fixed_deep_peak']:.3f} "
                f"UpkF={factors_trace['utilization']['U_loop_peak_fixed']:+.3f} "
                f"UpkN={factors_trace['utilization']['U_loop_peak_novel']:+.3f} "
                f"drF={factors_trace['utilization']['drift_s_max_fixed']:+.3f})",
                flush=True,
            )

        per_arm_seed_fh[arm_name] = [r["factors_final_hop"] for r in seed_records]
        per_arm_seed_tr[arm_name] = [r["factors_trace"] for r in seed_records]

        def _agg_factors(flist: list[dict[str, Any]]) -> dict[str, Any]:
            rho_list = [f["utilization"]["rho_U_transfer"] for f in flist if f["utilization"]["rho_U_transfer"] is not None]
            return {
                "fixed_shallow": _mean_sd([f["cells_at_s_max"]["fixed_shallow"] for f in flist]),
                "fixed_deep": _mean_sd([f["cells_at_s_max"]["fixed_deep"] for f in flist]),
                "fixed_deep_peak": _mean_sd([f["cells_at_s_max"]["fixed_deep_peak"] for f in flist]),
                "novel_shallow": _mean_sd([f["cells_at_s_max"]["novel_shallow"] for f in flist]),
                "novel_deep": _mean_sd([f["cells_at_s_max"]["novel_deep"] for f in flist]),
                "novel_deep_peak": _mean_sd([f["cells_at_s_max"]["novel_deep_peak"] for f in flist]),
                "U_loop_fixed": _mean_sd([f["utilization"]["U_loop_fixed"] for f in flist]),
                "U_loop_peak_fixed": _mean_sd([f["utilization"]["U_loop_peak_fixed"] for f in flist]),
                "drift_s_max_fixed": _mean_sd([f["utilization"]["drift_s_max_fixed"] for f in flist]),
                "U_loop_novel": _mean_sd([f["utilization"]["U_loop_novel"] for f in flist]),
                "U_loop_peak_novel": _mean_sd([f["utilization"]["U_loop_peak_novel"] for f in flist]),
                "drift_s_max_novel": _mean_sd([f["utilization"]["drift_s_max_novel"] for f in flist]),
                "rho_U_transfer": _mean_sd(rho_list) if rho_list else None,
                "M_icl": _mean_sd([f["meta_learning"]["M_icl"] for f in flist]),
                "M_partial_csp": _mean_sd([f["meta_learning"]["M_partial_csp"] for f in flist]),
                "M_ttt_shallow": _mean_sd([f["meta_learning"]["ttt"]["M_ttt_shallow_gain"] for f in flist]),
                "M_ttt_trace": _mean_sd([f["meta_learning"]["ttt"]["M_ttt_trace_gain"] for f in flist]),
                "M_ttt_deep": _mean_sd([f["meta_learning"]["ttt"]["M_ttt_deep_gain"] for f in flist]),
                "ttt_retention_drop": _mean_sd([f["meta_learning"]["ttt"]["retention_drop"] for f in flist]),
                "I_UxM": _mean_sd([f["coupling"]["I_UxM"] for f in flist]),
            }

        s_curves_fh = {
            c: {str(s): _mean_sd([r["cell_scores_by_s"][c][str(s)]["final_hop_exact"] for r in seed_records]) for s in eval_depths}
            for c in CELL_NAMES
        }
        s_curves_tr = {
            c: {str(s): _mean_sd([r["cell_scores_by_s"][c][str(s)]["trace_exact"] for r in seed_records]) for s in eval_depths}
            for c in CELL_NAMES
        }
        sm_fh = _agg_factors(per_arm_seed_fh[arm_name])
        sm_fh["contraction_fixed_deep"] = _mean_sd(
            [r["cell_scores_by_s"]["fixed_deep"][str(eval_depths[-1])]["contraction_ratio"] for r in seed_records]
        )
        sm_fh["contraction_novel_deep"] = _mean_sd(
            [r["cell_scores_by_s"]["novel_deep"][str(eval_depths[-1])]["contraction_ratio"] for r in seed_records]
        )
        report["arms"][arm_name] = {
            "arch": arch,
            "params": seed_records[0]["train"]["params"],
            "summary": sm_fh,
            "summary_trace": _agg_factors(per_arm_seed_tr[arm_name]),
            "loop_curves": s_curves_fh,
            "loop_curves_trace": s_curves_tr,
            "seeds": seed_records,
        }

    contrast_pairs = [
        ("TRM_S0_baseline", "NonLooped_S1"),
        ("LDT_S0_baseline", "NonLooped_S1"),
        ("LDT_S0_baseline", "TRM_S0_baseline"),
        ("TRM_BPD_late_svd", "TRM_S0_baseline"),
        ("LDT_BPD_late_svd", "LDT_S0_baseline"),
    ]
    for a_name, b_name in contrast_pairs:
        for dst_key, store in (("paired_contrasts", per_arm_seed_fh), ("paired_contrasts_trace", per_arm_seed_tr)):
            fa, fb = store[a_name], store[b_name]
            report[dst_key][f"{a_name}_vs_{b_name}"] = {
                "fixed_deep": _paired_bootstrap([x["cells_at_s_max"]["fixed_deep"] for x in fa], [x["cells_at_s_max"]["fixed_deep"] for x in fb]),
                "fixed_deep_peak": _paired_bootstrap([x["cells_at_s_max"]["fixed_deep_peak"] for x in fa], [x["cells_at_s_max"]["fixed_deep_peak"] for x in fb]),
                "novel_shallow": _paired_bootstrap([x["cells_at_s_max"]["novel_shallow"] for x in fa], [x["cells_at_s_max"]["novel_shallow"] for x in fb]),
                "novel_deep": _paired_bootstrap([x["cells_at_s_max"]["novel_deep"] for x in fa], [x["cells_at_s_max"]["novel_deep"] for x in fb]),
                "novel_deep_peak": _paired_bootstrap([x["cells_at_s_max"]["novel_deep_peak"] for x in fa], [x["cells_at_s_max"]["novel_deep_peak"] for x in fb]),
                "U_loop_fixed": _paired_bootstrap([x["utilization"]["U_loop_fixed"] for x in fa], [x["utilization"]["U_loop_fixed"] for x in fb]),
                "U_loop_peak_fixed": _paired_bootstrap([x["utilization"]["U_loop_peak_fixed"] for x in fa], [x["utilization"]["U_loop_peak_fixed"] for x in fb]),
                "drift_s_max_fixed": _paired_bootstrap([x["utilization"]["drift_s_max_fixed"] for x in fa], [x["utilization"]["drift_s_max_fixed"] for x in fb]),
                "U_loop_novel": _paired_bootstrap([x["utilization"]["U_loop_novel"] for x in fa], [x["utilization"]["U_loop_novel"] for x in fb]),
                "M_icl": _paired_bootstrap([x["meta_learning"]["M_icl"] for x in fa], [x["meta_learning"]["M_icl"] for x in fb]),
                "M_partial_csp": _paired_bootstrap([x["meta_learning"]["M_partial_csp"] for x in fa], [x["meta_learning"]["M_partial_csp"] for x in fb]),
                "I_UxM": _paired_bootstrap([x["coupling"]["I_UxM"] for x in fa], [x["coupling"]["I_UxM"] for x in fb]),
            }

    (out_dir / "loopfactor_2x2_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


# =========================================================================
# CAMPAIGN C: LIVE BASIL-1B ELASTIC-LOOP PROBE ON AMD XDNA2 NPU (0 MiB VRAM)
# =========================================================================

def _gpu_vram_mib_self() -> int | None:
    try:
        pid = str(os.getpid())
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0] == pid:
                return int(parts[1])
        return 0
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _parse_digit_1_4(text: str) -> int | None:
    m = re.search(r"ANSWER\s*:\s*([1-4])\b", text, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\b([1-4])\b", text)
    return int(nums[-1]) if nums else None


def run_basil_npu_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Evaluate live Basil-1B elastic loop depth n_loops in {1, 2, 4, 8} on AMD XDNA2 NPU (0 MiB GPU VRAM)."""
    engine_dir = args.dexy_repo / "shared" / "xdna2-deli-engine"
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))
    from npu_deli.basil_runner import BasilNPURunner
    from npu_deli.xdna2_backend import Xdna2DeliBackend, configure_low_cpu_host

    configure_low_cpu_host(1)
    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    loops_list = [int(x) for x in args.loops_list.split(",") if x.strip()]
    cell_jobs = build_text_latin_probe_cases(per_cell=args.per_cell, seed=20261217)

    vram0 = _gpu_vram_mib_self()
    t_l0 = time.perf_counter()
    backend = Xdna2DeliBackend(lm_head_xclbin=None, pmode="turbo")
    runner = BasilNPURunner(args.model_dir, backend=backend, use_npu=True, fast_mode=True)
    load_s = round(time.perf_counter() - t_l0, 3)

    report: dict[str, Any] = {
        "schema": "htl.loopfactor_bench.basil_npu_elastic_probe.v1",
        "hardware": "AMD Ryzen AI XDNA2 (aie2p, 0 MiB discrete GPU VRAM)",
        "model_dir_name": args.model_dir.name,
        "loops_swept": loops_list,
        "per_cell": args.per_cell,
        "think": bool(args.think),
        "max_new_tokens": args.max_new_tokens,
        "load_seconds": load_s,
        "gpu_vram_mib_before": vram0,
        "by_cell_and_loop": {c: {} for c in CELL_NAMES},
        "throughput_by_loop": {},
    }

    try:
        for n_loops in loops_list:
            all_prompts: list[str] = []
            meta_index: list[tuple[str, int]] = []
            for c_name in CELL_NAMES:
                for prompt, gold in cell_jobs[c_name]:
                    all_prompts.append(prompt)
                    meta_index.append((c_name, gold))

            t0 = time.perf_counter()
            texts, bstats = runner.generate_batched(
                all_prompts,
                max_new_tokens=args.max_new_tokens,
                mode="eb_t030",
                bs=min(args.batch_size, len(all_prompts)),
                n_loops=n_loops,
                think=bool(args.think),
                seed=42,
            )
            wall = round(time.perf_counter() - t0, 3)
            report["throughput_by_loop"][str(n_loops)] = {
                "wall_s": wall,
                "sys_tps": round(float(bstats.sys_tps), 3),
                "steady_sys_tps": round(float(bstats.steady_sys_tps), 3),
                "total_tokens": int(bstats.total_tokens),
                "forward_passes": int(bstats.forward_passes),
            }

            hits: dict[str, list[int]] = {c: [] for c in CELL_NAMES}
            fmt_ok: dict[str, list[int]] = {c: [] for c in CELL_NAMES}
            for (c_name, gold), txt in zip(meta_index, texts, strict=True):
                pred = _parse_digit_1_4(txt)
                fmt_ok[c_name].append(1 if pred is not None else 0)
                hits[c_name].append(1 if pred == gold else 0)

            for c_name in CELL_NAMES:
                acc = round(sum(hits[c_name]) / max(1, len(hits[c_name])), 4)
                fmt = round(sum(fmt_ok[c_name]) / max(1, len(fmt_ok[c_name])), 4)
                report["by_cell_and_loop"][c_name][str(n_loops)] = {
                    "final_hop_exact": acc,
                    "format_valid": fmt,
                    "n": len(hits[c_name]),
                }
            print(
                f"  [basil-npu n_loops={n_loops}] wall={wall}s sys_tps={bstats.sys_tps:.2f} | "
                f"FS={report['by_cell_and_loop']['fixed_shallow'][str(n_loops)]['final_hop_exact']:.3f} "
                f"FD={report['by_cell_and_loop']['fixed_deep'][str(n_loops)]['final_hop_exact']:.3f} "
                f"NS={report['by_cell_and_loop']['novel_shallow'][str(n_loops)]['final_hop_exact']:.3f} "
                f"ND={report['by_cell_and_loop']['novel_deep'][str(n_loops)]['final_hop_exact']:.3f}",
                flush=True,
            )
    finally:
        report["gpu_vram_mib_after"] = _gpu_vram_mib_self()
        backend.close()

    cell_scores_by_s = {c: {int(k): v for k, v in report["by_cell_and_loop"][c].items()} for c in CELL_NAMES}
    report["factors"] = compute_factor_decomposition(
        cell_scores_by_s=cell_scores_by_s,
        zero_support_scores={"novel_shallow_k0": {"final_hop_exact": 0.25}, "fixed_deep_k0": {"final_hop_exact": 0.25}},
        metric_key="final_hop_exact",
    )
    (out_dir / "basil_npu_elastic_probe_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="LoopFactor-Bench v1 experiment runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pub = sub.add_parser("public-suite", help="Run Campaign A across all 8 aggregated TRM/LDT/dLLM families.")
    p_pub.add_argument("--out", type=Path, required=True)
    p_pub.add_argument("--families", type=str, default=",".join(PUBLIC_SUITE_FAMILIES))
    p_pub.add_argument("--seeds", type=str, default="101,102,103")
    p_pub.add_argument("--steps", type=int, default=350)
    p_pub.add_argument("--train-size", type=int, default=1000)
    p_pub.add_argument("--dev-size", type=int, default=128)
    p_pub.add_argument("--batch-size", type=int, default=64)
    p_pub.add_argument("--lr", type=float, default=2.5e-3)
    p_pub.add_argument("--cpu", action="store_true")

    p_lf = sub.add_parser("loopfactor", help="Run Campaign B: 2x2 Utilization vs Meta-Learning Factorization.")
    p_lf.add_argument("--out", type=Path, required=True)
    p_lf.add_argument("--seeds", type=str, default="201,202,203,204,205")
    p_lf.add_argument("--steps", type=int, default=600)
    p_lf.add_argument("--train-size", type=int, default=4800)
    p_lf.add_argument("--eval-per-cell", type=int, default=128)
    p_lf.add_argument("--ttt-rules", type=int, default=12)
    p_lf.add_argument("--d-model", type=int, default=128)
    p_lf.add_argument("--batch-size", type=int, default=64)
    p_lf.add_argument("--lr", type=float, default=2.5e-3)
    p_lf.add_argument("--cpu", action="store_true")

    p_npu = sub.add_parser("basil-npu-probe", help="Run Campaign C: live Basil-1B elastic-loop probe on XDNA2 NPU.")
    p_npu.add_argument("--model-dir", type=Path, required=True)
    p_npu.add_argument("--dexy-repo", type=Path, required=True)
    p_npu.add_argument("--out", type=Path, required=True)
    p_npu.add_argument("--loops-list", type=str, default="1,2,4,8")
    p_npu.add_argument("--per-cell", type=int, default=16)
    p_npu.add_argument("--batch-size", type=int, default=8)
    p_npu.add_argument("--max-new-tokens", type=int, default=16)
    p_npu.add_argument("--think", action="store_true", default=False)

    args = ap.parse_args()
    if args.cmd == "public-suite":
        run_public_suite(args)
    elif args.cmd == "loopfactor":
        run_loopfactor(args)
    else:
        run_basil_npu_probe(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
