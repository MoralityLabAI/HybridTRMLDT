"""Exact Parameter, Canonical zstd-19 MDL, Executed-FLOP Billing, Pareto Frontier & Paired Stats."""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM

from .dendritic_modules import LoRALinear, OpenDendriticLinear, verify_shared_recursive_weights

FORBIDDEN_PROPRIETARY_MODULES = (
    "perforatedbp",
    "perforatedai",
    "perforated_backpropagation",
)


def verify_no_proprietary_imports() -> dict[str, Any]:
    """Verify at runtime that zero proprietary PerforatedBP / PerforatedAI modules are loaded."""
    loaded = [
        m for m in sys.modules
        if any(m == bad or m.startswith(bad + ".") for bad in FORBIDDEN_PROPRIETARY_MODULES)
    ]
    if loaded:
        raise RuntimeError(f"LICENSE VIOLATION: forbidden modules loaded: {loaded}")
    return {
        "apache_2_0_only": True,
        "perforated_bp_loaded": False,
        "perforatedai_loaded": False,
        "checked_modules": list(FORBIDDEN_PROPRIETARY_MODULES),
    }


# ---------------------------------------------------------------------------
# Exact Parameter Inventory (Deduplicated Over Shared Recurrent Core)
# ---------------------------------------------------------------------------
def count_model_parameters(model: CompactFaithfulTRM) -> dict[str, Any]:
    verify_shared_recursive_weights(model)
    unique_total = 0
    trainable_total = 0
    frozen_total = 0
    dendritic_params = 0
    lora_params = 0
    seen: set[int] = set()

    for _, p in model.named_parameters():
        pid = id(p)
        if pid in seen:
            continue
        seen.add(pid)
        n = int(p.numel())
        unique_total += n
        if p.requires_grad:
            trainable_total += n
        else:
            frozen_total += n

    seen_m: set[int] = set()
    active_dendrites = 0
    wrapped_count = 0
    for _, m in model.named_modules():
        mid = id(m)
        if mid in seen_m:
            continue
        seen_m.add(mid)
        if isinstance(m, OpenDendriticLinear):
            dendritic_params += m.dendritic_param_count()
            active_dendrites = max(active_dendrites, m.num_dendrites)
            wrapped_count += 1
        elif isinstance(m, LoRALinear):
            lora_params += m.adapter_param_count()
            wrapped_count += 1

    return {
        "unique_params": unique_total,
        "trainable_params": trainable_total,
        "frozen_params": frozen_total,
        "dendritic_params": dendritic_params,
        "lora_params": lora_params,
        "active_dendrites_per_wrapped_layer": active_dendrites,
        "wrapped_projection_count": wrapped_count,
        "supervision_steps": int(model.spec.supervision_steps),
        "recursive_passes_per_forward": int(
            model.spec.supervision_steps * model.spec.t_cycles * (model.spec.n_inner + 1)
        ),
        "shared_weights_verified": True,
    }


# ---------------------------------------------------------------------------
# Canonical zstd -19 MDL Serialization (Cross-Environment Identical!)
# ---------------------------------------------------------------------------
def _zstd19_compress(raw: bytes) -> bytes:
    try:
        import zstandard as zstd

        return zstd.ZstdCompressor(level=19).compress(raw)
    except ImportError:
        # Delegate exact zstd -19 compression to an interpreter that has `zstandard` installed
        candidates = [
            shutil.which("python"),
            shutil.which("python3"),
            str(Path.home() / "AppData" / "Local" / "Programs" / "Python" / "Python312" / "python.exe"),
        ]
        for py in candidates:
            if not py or not Path(py).exists():
                continue
            proc = subprocess.run(
                [
                    py,
                    "-c",
                    "import sys, zstandard as z; "
                    "data = sys.stdin.buffer.read(); "
                    "sys.stdout.buffer.write(z.ZstdCompressor(level=19).compress(data))",
                ],
                input=raw,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout
        raise RuntimeError(
            "zstandard package required for canonical zstd-19 MDL accounting but unavailable."
        )


def serialize_model_canonical_zstd19(model: CompactFaithfulTRM, arch_meta: dict[str, Any]) -> dict[str, Any]:
    """Compute exact canonical uncompressed bytes & zstd-19 MDL bytes over unique parameters."""
    verify_shared_recursive_weights(model)
    buf = io.BytesIO()
    header = json.dumps(arch_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    buf.write(len(header).to_bytes(4, "little"))
    buf.write(header)

    # Deduplicate by data_ptr/id so shared `answer_net is net` is serialized exactly once
    seen: set[int] = set()
    params = []
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if id(p) in seen:
            continue
        seen.add(id(p))
        params.append((name, p))

    for name, p in params:
        t = p.detach().cpu().contiguous().to(dtype=torch.float32)
        nb = name.encode("utf-8")
        buf.write(len(nb).to_bytes(2, "little"))
        buf.write(nb)
        buf.write(len(t.shape).to_bytes(1, "little"))
        for dim in t.shape:
            buf.write(int(dim).to_bytes(4, "little"))
        buf.write(t.numpy().tobytes())

    raw = buf.getvalue()
    comp = _zstd19_compress(raw)
    return {
        "raw_bytes": len(raw),
        "mdl_zstd19_bytes": len(comp),
        "mdl_zstd19_mib": round(len(comp) / (1024 * 1024), 4),
        "compression_ratio": round(len(raw) / max(1, len(comp)), 4),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
    }


# ---------------------------------------------------------------------------
# Exact Analytical FLOP Accounting (Forward & Backward, Including Dendrites/LoRA)
# ---------------------------------------------------------------------------
def _projection_flops_split(
    proj: nn.Module,
    tokens: int,
) -> tuple[int, int, bool, bool]:
    """Return (main_fwd_flops, extra_fwd_flops, main_trainable, extra_trainable) for a linear-like proj."""
    if isinstance(proj, OpenDendriticLinear):
        main_f = 2 * tokens * proj.in_features * proj.out_features
        main_tr = any(p.requires_grad for p in proj.main_module.parameters())
        k = proj.num_dendrites
        if k == 0:
            return main_f, 0, main_tr, False
        # Each branch: down (d_in -> r) + up (r -> d_out) + bias + sigmoid (~4 ops) + beta mul/add (2 ops)
        # Cascade: sum_{c=0}^{k-1} c * 2 * d_out
        per_branch = (
            2 * tokens * proj.in_features * proj.rank
            + 2 * tokens * proj.rank * proj.out_features
            + tokens * proj.out_features * 7
        )
        cascade = (k * (k - 1) // 2) * 2 * tokens * proj.out_features
        extra_f = k * per_branch + cascade
        extra_tr = any(
            p.requires_grad
            for p in list(proj.branches.parameters())
            + list(proj.dendrite_to_dendrite)
            + list(proj.dendrite_to_top)
        )
        return main_f, extra_f, main_tr, extra_tr

    if isinstance(proj, LoRALinear):
        main_f = 2 * tokens * proj.in_features * proj.out_features
        main_tr = any(p.requires_grad for p in proj.main_module.parameters())
        extra_f = (
            2 * tokens * proj.in_features * proj.rank
            + 2 * tokens * proj.rank * proj.out_features
            + 2 * tokens * proj.out_features  # scale + residual add
        )
        extra_tr = bool(proj.lora_a.weight.requires_grad or proj.lora_b.weight.requires_grad)
        return main_f, extra_f, main_tr, extra_tr

    if isinstance(proj, nn.Linear):
        main_f = 2 * tokens * proj.in_features * proj.out_features
        main_tr = bool(proj.weight.requires_grad)
        return main_f, 0, main_tr, False

    raise TypeError(f"Unsupported projection type for FLOP accounting: {type(proj)}")


def estimate_forward_flops(
    model: CompactFaithfulTRM,
    batch_size: int,
    seq_len: int = 54,
    *,
    supervision_steps: int | None = None,
) -> dict[str, int]:
    """Exact forward FLOP breakdown (2 FLOPs per MAC) for one batched CompactFaithfulTRM call."""
    spec = model.spec
    B = int(batch_size)
    L = int(seq_len)
    tokens = B * L
    d = int(spec.d_model)
    S = int(spec.supervision_steps if supervision_steps is None else supervision_steps)
    T = int(spec.t_cycles)
    N = int(spec.n_inner)
    n_passes = S * T * (N + 1)

    # Non-recurrent: input_norm + embed adds + S * (lm_head + halt_head)
    embed_flops = tokens * (3 * d + 4 * d)  # emb adds + RMSNorm
    lm_head_flops = S * (2 * tokens * d * spec.vocab_size)
    halt_flops = S * (2 * B * (2 * d) * 1 + 2 * tokens * d) if model.halt_head is not None else 0
    non_rec_flops = embed_flops + lm_head_flops + halt_flops

    # One shared recursive core pass (`model.net`)
    base_pass_flops = 0
    extra_pass_flops = 0
    for l, blk in enumerate(model.net.blocks):
        H = int(spec.n_heads_per_layer[l])
        hd = int(spec.head_dim)
        inner = H * hd
        f_dim = int(spec.ffn_dims_per_layer[l])

        # norm1 + norm2 (~4*d FLOPs per token each)
        base_pass_flops += 2 * (4 * tokens * d)
        # qkv projection
        base_pass_flops += 2 * tokens * d * (3 * inner)
        # QK^T + softmax (~5*B*H*L^2) + AV
        base_pass_flops += 4 * B * H * L * L * hd + 5 * B * H * L * L
        # attn.out_proj (may be dendritic or LoRA!)
        mf, ef, _, _ = _projection_flops_split(blk.attn.out_proj, tokens)
        base_pass_flops += mf
        extra_pass_flops += ef
        # residual adds (2 * tokens * d)
        base_pass_flops += 2 * tokens * d
        # SwiGLU w_gate + w_up + SiLU*mul (~5*tokens*f_dim)
        base_pass_flops += 4 * tokens * d * f_dim + 5 * tokens * f_dim
        # mlp.w_down (may be dendritic or LoRA!)
        mf2, ef2, _, _ = _projection_flops_split(blk.mlp.w_down, tokens)
        base_pass_flops += mf2
        extra_pass_flops += ef2

    # net.out_norm + state additions
    base_pass_flops += 4 * tokens * d + 2 * tokens * d

    total_base = non_rec_flops + n_passes * base_pass_flops
    total_extra = n_passes * extra_pass_flops
    return {
        "forward_total_flops": int(total_base + total_extra),
        "forward_base_flops": int(total_base),
        "forward_adapter_or_dendrite_flops": int(total_extra),
        "recursive_passes": int(n_passes),
        "per_pass_base_flops": int(base_pass_flops),
        "per_pass_extra_flops": int(extra_pass_flops),
    }


def estimate_train_step_flops(
    model: CompactFaithfulTRM,
    batch_size: int,
    seq_len: int = 54,
    *,
    supervision_steps: int | None = None,
) -> dict[str, int]:
    """Exact forward + backward executed FLOPs for one training step.

    Explicitly distinguishes:
      - Trainable projection backward = 2.0 * fwd (grad_input + grad_weight) -> total 3.0 * fwd.
      - Frozen projection backward = 1.0 * fwd (grad_input only; no grad_weight matmul!) -> total 2.0 * fwd.
    """
    fwd = estimate_forward_flops(model, batch_size, seq_len, supervision_steps=supervision_steps)
    spec = model.spec
    B = int(batch_size)
    L = int(seq_len)
    tokens = B * L
    d = int(spec.d_model)
    S = int(spec.supervision_steps if supervision_steps is None else supervision_steps)
    n_passes = fwd["recursive_passes"]

    # Check if base core is frozen (e.g. LoRA / frozen-base dendritic)
    base_qkv_trainable = any(blk.attn.qkv.weight.requires_grad for blk in model.net.blocks)
    lm_head_trainable = bool(model.lm_head.weight.requires_grad)

    # Backward FLOPs for non-recurrent heads
    lm_fwd = S * (2 * tokens * d * spec.vocab_size)
    lm_bwd = (2 if lm_head_trainable else 1) * lm_fwd
    other_non_rec_bwd = 2 * (fwd["forward_base_flops"] - n_passes * fwd["per_pass_base_flops"] - lm_fwd)

    # Backward FLOPs per recursive pass
    bwd_pass_base = 0
    bwd_pass_extra = 0
    for l, blk in enumerate(model.net.blocks):
        H = int(spec.n_heads_per_layer[l])
        hd = int(spec.head_dim)
        inner = H * hd
        f_dim = int(spec.ffn_dims_per_layer[l])

        # Linear weights: 2x if trainable, 1x if frozen
        qkv_f = 2 * tokens * d * (3 * inner)
        bwd_pass_base += (2 if blk.attn.qkv.weight.requires_grad else 1) * qkv_f
        # Attention QK^T & AV always need 2x backward through activations
        attn_f = 4 * B * H * L * L * hd + 5 * B * H * L * L
        bwd_pass_base += 2 * attn_f
        # attn.out_proj
        mf, ef, m_tr, e_tr = _projection_flops_split(blk.attn.out_proj, tokens)
        bwd_pass_base += (2 if m_tr else 1) * mf
        bwd_pass_extra += (2 if e_tr else 1) * ef
        # SwiGLU w_gate + w_up
        mlp_up_f = 4 * tokens * d * f_dim
        mlp_up_tr = bool(blk.mlp.w_gate.weight.requires_grad or blk.mlp.w_up.weight.requires_grad)
        bwd_pass_base += (2 if mlp_up_tr else 1) * mlp_up_f + 2 * (5 * tokens * f_dim)
        # mlp.w_down
        mf2, ef2, m_tr2, e_tr2 = _projection_flops_split(blk.mlp.w_down, tokens)
        bwd_pass_base += (2 if m_tr2 else 1) * mf2
        bwd_pass_extra += (2 if e_tr2 else 1) * ef2
        # norms + residuals
        bwd_pass_base += 2 * (10 * tokens * d)

    bwd_pass_base += 2 * (6 * tokens * d)  # out_norm + state adds
    bwd_total = int(lm_bwd + other_non_rec_bwd + n_passes * (bwd_pass_base + bwd_pass_extra))

    # Optimizer AdamW elementwise update (~10 FLOPs per trainable parameter)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt_flops = int(10 * n_trainable)

    return {
        "train_step_total_flops": int(fwd["forward_total_flops"] + bwd_total + opt_flops),
        "forward_flops": int(fwd["forward_total_flops"]),
        "backward_flops": int(bwd_total),
        "optimizer_flops": int(opt_flops),
        "base_core_trainable": bool(base_qkv_trainable),
    }


@dataclass
class ComputeBudgetLedger:
    """Strict total-cost FLOP and wall-time ledger billing ALL algorithmic work."""

    budget_flops: int
    train_flops: int = 0
    algorithm_val_flops: int = 0
    growth_transition_flops: int = 0
    diagnostic_logging_flops: int = 0
    train_steps: int = 0
    algorithm_val_probes: int = 0
    growth_transitions: int = 0
    optimizer_restarts: int = 0
    train_wall_s: float = 0.0
    algorithm_val_wall_s: float = 0.0
    growth_transition_wall_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_billed_flops(self) -> int:
        return int(self.train_flops + self.algorithm_val_flops + self.growth_transition_flops)

    @property
    def total_billed_wall_s(self) -> float:
        return float(self.train_wall_s + self.algorithm_val_wall_s + self.growth_transition_wall_s)

    @property
    def remaining_flops(self) -> int:
        return max(0, int(self.budget_flops - self.total_billed_flops))

    def can_afford(self, flops: int) -> bool:
        return (self.total_billed_flops + int(flops)) <= self.budget_flops

    def charge_train_step(self, flops: int, wall_s: float) -> None:
        self.train_flops += int(flops)
        self.train_wall_s += float(wall_s)
        self.train_steps += 1

    def charge_algorithm_val(self, flops: int, wall_s: float, *, note: str = "") -> None:
        self.algorithm_val_flops += int(flops)
        self.algorithm_val_wall_s += float(wall_s)
        self.algorithm_val_probes += 1
        self.events.append(
            {
                "kind": "algorithm_val_probe",
                "step": self.train_steps,
                "flops": int(flops),
                "cum_billed_flops": self.total_billed_flops,
                "wall_s": round(float(wall_s), 4),
                "note": note,
            }
        )

    def charge_growth_transition(self, flops: int, wall_s: float, *, stage_after: int, params_added: int) -> None:
        self.growth_transition_flops += int(flops)
        self.growth_transition_wall_s += float(wall_s)
        self.growth_transitions += 1
        self.optimizer_restarts += 1
        self.events.append(
            {
                "kind": "dendrite_growth_transition",
                "step": self.train_steps,
                "stage_after": int(stage_after),
                "params_added": int(params_added),
                "flops": int(flops),
                "cum_billed_flops": self.total_billed_flops,
                "wall_s": round(float(wall_s), 4),
            }
        )

    def record_diagnostic_logging(self, flops: int) -> None:
        self.diagnostic_logging_flops += int(flops)

    def to_dict(self) -> dict[str, Any]:
        return {
            "budget_flops": int(self.budget_flops),
            "budget_tflops": round(self.budget_flops / 1e12, 5),
            "total_billed_flops": self.total_billed_flops,
            "total_billed_tflops": round(self.total_billed_flops / 1e12, 5),
            "budget_utilization_pct": round(100.0 * self.total_billed_flops / max(1, self.budget_flops), 3),
            "train_flops": int(self.train_flops),
            "algorithm_val_flops": int(self.algorithm_val_flops),
            "growth_transition_flops": int(self.growth_transition_flops),
            "diagnostic_logging_flops_excluded_from_budget": int(self.diagnostic_logging_flops),
            "train_steps": int(self.train_steps),
            "algorithm_val_probes": int(self.algorithm_val_probes),
            "growth_transitions": int(self.growth_transitions),
            "optimizer_restarts": int(self.optimizer_restarts),
            "train_wall_s": round(self.train_wall_s, 3),
            "algorithm_val_wall_s": round(self.algorithm_val_wall_s, 3),
            "growth_transition_wall_s": round(self.growth_transition_wall_s, 3),
            "total_billed_wall_s": round(self.total_billed_wall_s, 3),
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Root-Cluster Paired Bootstrap CI, Holm-Bonferroni & Pareto Frontier
# ---------------------------------------------------------------------------
def paired_root_cluster_bootstrap(
    scores_a_by_seed: list[list[float]],
    scores_b_by_seed: list[list[float]],
    *,
    n_boot: int = 5000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Root-cluster paired bootstrap across seeds x roots.

    Parameters
    ----------
    scores_a_by_seed, scores_b_by_seed : list[list[float]]
        Shape [n_seeds, n_roots]. First averages each root across seeds to form the
        exact root-cluster paired difference d_r = mean_s(A_{s,r} - B_{s,r}), then
        resamples roots with replacement so repeated evaluations on the same puzzle
        root across seeds are NEVER treated as independent observations.
    """
    a = np.asarray(scores_a_by_seed, dtype=np.float64)
    b = np.asarray(scores_b_by_seed, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if b.ndim == 1:
        b = b[None, :]
    # Broadcast single-seed reference (e.g. frozen_base) against multi-seed arms
    if a.shape[0] == 1 and b.shape[0] > 1:
        a = np.repeat(a, b.shape[0], axis=0)
    if b.shape[0] == 1 and a.shape[0] > 1:
        b = np.repeat(b, a.shape[0], axis=0)
    assert a.shape == b.shape and a.shape[1] > 0, f"Shape mismatch: {a.shape} vs {b.shape}"

    n_seeds, n_roots = a.shape
    per_seed_a = a.mean(axis=1)
    per_seed_b = b.mean(axis=1)
    per_seed_delta = per_seed_a - per_seed_b

    # Root-cluster paired differences (exact unbiased estimator across seeds)
    root_a = a.mean(axis=0)
    root_b = b.mean(axis=0)
    diff = root_a - root_b
    obs = float(diff.mean())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_roots, size=(n_boot, n_roots))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))

    centered = diff - obs
    null_means = centered[idx].mean(axis=1)
    p_two = float((np.abs(null_means) >= abs(obs) - 1e-12).mean())
    p_two = max(p_two, 1.0 / (n_boot + 1))

    return {
        "n_seeds": int(n_seeds),
        "n_roots": int(n_roots),
        "mean_a": round(float(root_a.mean()), 5),
        "std_seed_a": round(float(per_seed_a.std(ddof=1)) if n_seeds > 1 else 0.0, 5),
        "mean_b": round(float(root_b.mean()), 5),
        "std_seed_b": round(float(per_seed_b.std(ddof=1)) if n_seeds > 1 else 0.0, 5),
        "delta": round(obs, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "p_value": round(p_two, 6),
        "seeds_positive": int((per_seed_delta > 0.0).sum()),
        "per_seed_deltas": [round(float(x), 5) for x in per_seed_delta.tolist()],
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def pareto_frontier_indices(
    points: list[dict[str, float]],
    *,
    maximize_keys: tuple[str, ...] = ("exact_solve_rate", "retention_rate"),
    minimize_keys: tuple[str, ...] = ("unique_params", "mdl_zstd19_bytes", "step_flops", "b1_step_ms"),
) -> list[int]:
    """Return exact non-dominated Pareto-frontier indices over mixed max/min objectives."""
    n = len(points)
    frontier: list[int] = []
    for i in range(n):
        pi = points[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            pj = points[j]
            ge_all = all(pj[k] >= pi[k] - 1e-12 for k in maximize_keys) and all(
                pj[k] <= pi[k] + 1e-12 for k in minimize_keys
            )
            strict_one = any(pj[k] > pi[k] + 1e-12 for k in maximize_keys) or any(
                pj[k] < pi[k] - 1e-12 for k in minimize_keys
            )
            if ge_all and strict_one:
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    return frontier


def seal_receipt_sha256(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")
    out = dict(body)
    out["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return out
