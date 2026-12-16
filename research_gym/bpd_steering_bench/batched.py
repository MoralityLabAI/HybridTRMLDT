"""Strictly Independent K-Root Vectorized TRM & LDT Training Engine.

On launch-bound GPUs (e.g. Windows WDDM RTX 5080), training one compact recurrent
model (~430K params) uses <5% of GPU compute while paying full Python/CUDA launch
latency. This module executes ``K`` completely independent model roots in parallel
as a leading tensor axis ``[K, ...]``, achieving a ~10x-16x wall-clock speedup while
preserving **exact mathematical independence** across roots ``k = 0..K-1``:

- Every parameter tensor has leading axis ``K`` (zero weight sharing across roots).
- Each root ``k`` draws its own independent initialization and minibatch stream.
- Per-root gradient clipping (``clip_batched_grad_norm_``) and per-root SLT-BPD-04
  gradient-norm anchoring (``combine_batched_norm_anchored_gradients``) compute norms
  strictly within each root ``k`` (zero cross-root coupling!).
- AdamW is strictly elementwise, so one fused CUDA ``AdamW`` step on ``[K, ...]``
  tensors is mathematically identical to ``K`` separate AdamW optimizers.
- ``export_single(k)`` extracts an exact ``TRMBenchModel`` or ``LDTBenchModel``
  instance verified by unit tests to match forward logits & backward grads to ``1e-5``.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bpd_engine import (
    diff_sphere_steer,
    evaluate_bpd_diagnostics,
    evaluate_depth_extrapolation,
)
from .models import (
    BaseBenchModel,
    BenchModelOutput,
    BenchModelSpec,
    LDTBenchModel,
    TRMBenchModel,
    build_bench_model,
)
from .steering import SteeringTrainConfig, _lr_for_step, _make_batch_donor_pairing
from .tasks import BenchDatasetBundle, collate_to_device


class BatchedRMSNorm(nn.Module):
    def __init__(self, k_roots: int, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.k_roots = k_roots
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(k_roots, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [K, B, L, D]
        y = F.rms_norm(x, (self.dim,), eps=self.eps)
        return y * self.weight[:, None, None, :]


class BatchedLinear(nn.Module):
    def __init__(self, k_roots: int, in_features: int, out_features: int, bias: bool = False) -> None:
        super().__init__()
        self.k_roots = k_roots
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(k_roots, out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.zeros(k_roots, out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [K, B, L, I] -> [K, B*L, I] @ [K, I, O] -> [K, B, L, O]
        K, B, L, I = x.shape
        out = torch.bmm(x.reshape(K, B * L, I), self.weight.transpose(1, 2)).reshape(K, B, L, self.out_features)
        if self.bias is not None:
            out = out + self.bias[:, None, None, :]
        return out


class BatchedBPDFactorLinear(nn.Module):
    """Batched mirror of ``BPDFactorLinear`` with strictly independent ``[K, ...]`` factors."""

    def __init__(
        self,
        k_roots: int,
        in_features: int,
        out_features: int,
        *,
        use_v2c: bool = False,
        n_components: int = 32,
        max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.k_roots = k_roots
        self.in_features = in_features
        self.out_features = out_features
        self.use_v2c = bool(use_v2c)
        self.n_components = int(n_components)
        self.max_passes = int(max_passes)

        self.weight = nn.Parameter(torch.empty(k_roots, out_features, in_features))
        if self.use_v2c:
            self.v_read = nn.Parameter(torch.empty(k_roots, in_features, self.n_components))
            self.u_write = nn.Parameter(torch.empty(k_roots, out_features, self.n_components))
            self.pass_gates = nn.Parameter(torch.full((k_roots, self.max_passes, self.n_components), 0.02))
        else:
            self.register_parameter("v_read", None)
            self.register_parameter("u_write", None)
            self.register_parameter("pass_gates", None)

    def _unit_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.v_read is not None and self.u_write is not None
        v_hat = F.normalize(self.v_read, p=2, dim=1, eps=1e-8)   # [K, I, C]
        u_hat = F.normalize(self.u_write, p=2, dim=1, eps=1e-8)  # [K, O, C]
        return v_hat, u_hat

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        K, B, L, I = x.shape
        x_flat = x.reshape(K, B * L, I)
        base = torch.bmm(x_flat, self.weight.transpose(1, 2))
        if not self.use_v2c:
            return base.reshape(K, B, L, self.out_features)
        assert self.pass_gates is not None
        v_hat, u_hat = self._unit_factors()
        p = min(max(int(pass_idx), 0), self.max_passes - 1)
        g = self.pass_gates[:, p, :]  # [K, C]
        acts = torch.bmm(x_flat, v_hat) * g[:, None, :]  # [K, B*L, C]
        write = torch.bmm(acts, u_hat.transpose(1, 2))   # [K, B*L, O]
        return (base + write).reshape(K, B, L, self.out_features)

    def v2c_group_lasso_per_root(self) -> torch.Tensor:
        if not self.use_v2c or self.pass_gates is None:
            return self.weight.new_zeros((self.k_roots,))
        # [K, P, C] -> norm over P -> mean over C -> [K]
        return torch.linalg.vector_norm(self.pass_gates, ord=2, dim=1).mean(dim=-1)

    def v2c_coherence_per_root(self) -> torch.Tensor:
        if not self.use_v2c:
            return self.weight.new_zeros((self.k_roots,))
        v_hat, u_hat = self._unit_factors()
        eye = torch.eye(self.n_components, device=v_hat.device, dtype=v_hat.dtype).unsqueeze(0)
        gv = torch.bmm(v_hat.transpose(1, 2), v_hat) - eye
        gu = torch.bmm(u_hat.transpose(1, 2), u_hat) - eye
        return (gv.pow(2).mean(dim=(1, 2)) + gu.pow(2).mean(dim=(1, 2))) * 0.5

    @torch.no_grad()
    def proximal_group_shrink_(self, threshold: float) -> None:
        if not self.use_v2c or self.pass_gates is None:
            return
        norms = torch.linalg.vector_norm(self.pass_gates, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(1.0 - float(threshold) / norms, min=0.0)
        self.pass_gates.mul_(scale)


class BatchedSelfAttention(nn.Module):
    def __init__(
        self,
        k_roots: int,
        d_model: int,
        n_heads: int,
        *,
        use_v2c: bool = False,
        v2c_components: int = 32,
        v2c_max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = BatchedLinear(k_roots, d_model, 3 * d_model, bias=False)
        self.o_proj = BatchedBPDFactorLinear(
            k_roots,
            d_model,
            d_model,
            use_v2c=use_v2c,
            n_components=v2c_components,
            max_passes=v2c_max_passes,
        )

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        K, B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.reshape(K * B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(K * B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(K * B, L, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().reshape(K, B, L, D)
        return self.o_proj(out, pass_idx=pass_idx)


class BatchedSwiGLU(nn.Module):
    def __init__(
        self,
        k_roots: int,
        d_model: int,
        ffn_dim: int,
        *,
        use_v2c: bool = False,
        v2c_components: int = 32,
        v2c_max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.w_gate = BatchedLinear(k_roots, d_model, ffn_dim, bias=False)
        self.w_up = BatchedLinear(k_roots, d_model, ffn_dim, bias=False)
        self.w_down = BatchedBPDFactorLinear(
            k_roots,
            ffn_dim,
            d_model,
            use_v2c=use_v2c,
            n_components=v2c_components,
            max_passes=v2c_max_passes,
        )

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x), pass_idx=pass_idx)


class BatchedBlock(nn.Module):
    def __init__(self, k_roots: int, spec: BenchModelSpec) -> None:
        super().__init__()
        self.norm1 = BatchedRMSNorm(k_roots, spec.d_model)
        self.attn = BatchedSelfAttention(
            k_roots,
            spec.d_model,
            spec.n_heads,
            use_v2c=spec.use_v2c_dict,
            v2c_components=spec.v2c_components,
            v2c_max_passes=spec.v2c_max_passes,
        )
        self.norm2 = BatchedRMSNorm(k_roots, spec.d_model)
        self.mlp = BatchedSwiGLU(
            k_roots,
            spec.d_model,
            spec.ffn_dim,
            use_v2c=spec.use_v2c_dict,
            v2c_components=spec.v2c_components,
            v2c_max_passes=spec.v2c_max_passes,
        )

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), pass_idx=pass_idx)
        x = x + self.mlp(self.norm2(x), pass_idx=pass_idx)
        return x


class BatchedRecurrentCore(nn.Module):
    def __init__(self, k_roots: int, spec: BenchModelSpec) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([BatchedBlock(k_roots, spec) for _ in range(spec.n_layers)])
        self.out_norm = BatchedRMSNorm(k_roots, spec.d_model)

    def forward(self, h: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h, pass_idx=pass_idx)
        return self.out_norm(h)


class BatchedBenchModel(nn.Module):
    """Unified batched K-root TRM or LDT bench model with exact 1-to-1 single-model export."""

    def __init__(self, k_roots: int, spec: BenchModelSpec) -> None:
        super().__init__()
        self.k_roots = int(k_roots)
        self.spec = spec
        self.token_emb_weight = nn.Parameter(torch.empty(k_roots, spec.vocab_size, spec.d_model))
        self.pos_emb = nn.Parameter(torch.empty(k_roots, 1, spec.max_seq_len, spec.d_model))
        self.task_emb_weight = nn.Parameter(torch.empty(k_roots, spec.num_tasks, spec.d_model))
        self.input_norm = BatchedRMSNorm(k_roots, spec.d_model)
        self.net = BatchedRecurrentCore(k_roots, spec)
        self.lm_head = BatchedLinear(k_roots, spec.d_model, spec.vocab_size, bias=False)
        self.z_init = nn.Parameter(torch.empty(k_roots, 1, 1, spec.d_model))

        if spec.arch_family == "trm":
            self.y_init = nn.Parameter(torch.empty(k_roots, 1, 1, spec.d_model))
        elif spec.arch_family == "ldt":
            self.lattice_emb = BatchedLinear(k_roots, spec.vocab_size, spec.d_model, bias=False)
            self.prune_head = BatchedLinear(k_roots, spec.d_model, spec.vocab_size, bias=True)
            self.gate_head = BatchedLinear(k_roots, spec.d_model, 1, bias=True)
            self.conflict_head = BatchedLinear(k_roots, spec.d_model, 1, bias=True)
            self.prune_bias = nn.Parameter(torch.full((k_roots,), -1.5))
        else:
            raise ValueError(f"Unsupported arch_family: {spec.arch_family}")

    def _param_name_map(self) -> list[tuple[str, str]]:
        """Map (batched_state_key, single_state_key) for exact weight import/export."""
        pairs: list[tuple[str, str]] = [
            ("token_emb_weight", "token_emb.weight"),
            ("pos_emb", "pos_emb"),
            ("task_emb_weight", "task_emb.weight"),
            ("input_norm.weight", "input_norm.weight"),
            ("lm_head.weight", "lm_head.weight"),
            ("z_init", "z_init"),
            ("net.out_norm.weight", "net.out_norm.weight"),
        ]
        if self.spec.arch_family == "trm":
            pairs.append(("y_init", "y_init"))
        else:
            pairs.extend(
                [
                    ("lattice_emb.weight", "lattice_emb.weight"),
                    ("prune_head.weight", "prune_head.weight"),
                    ("prune_head.bias", "prune_head.bias"),
                    ("gate_head.weight", "gate_head.weight"),
                    ("gate_head.bias", "gate_head.bias"),
                    ("conflict_head.weight", "conflict_head.weight"),
                    ("conflict_head.bias", "conflict_head.bias"),
                    ("prune_bias", "prune_bias"),
                ]
            )
        for i in range(self.spec.n_layers):
            pfx = f"net.blocks.{i}"
            pairs.extend(
                [
                    (f"{pfx}.norm1.weight", f"{pfx}.norm1.weight"),
                    (f"{pfx}.attn.qkv.weight", f"{pfx}.attn.qkv.weight"),
                    (f"{pfx}.attn.o_proj.weight", f"{pfx}.attn.o_proj.weight"),
                    (f"{pfx}.norm2.weight", f"{pfx}.norm2.weight"),
                    (f"{pfx}.mlp.w_gate.weight", f"{pfx}.mlp.w_gate.weight"),
                    (f"{pfx}.mlp.w_up.weight", f"{pfx}.mlp.w_up.weight"),
                    (f"{pfx}.mlp.w_down.weight", f"{pfx}.mlp.w_down.weight"),
                ]
            )
            if self.spec.use_v2c_dict:
                for site in ("attn.o_proj", "mlp.w_down"):
                    for fk in ("v_read", "u_write", "pass_gates"):
                        pairs.append((f"{pfx}.{site}.{fk}", f"{pfx}.{site}.{fk}"))
        return pairs

    @torch.no_grad()
    def load_from_single_states(self, state_dicts: list[dict[str, torch.Tensor]]) -> None:
        assert len(state_dicts) == self.k_roots
        b_sd = self.state_dict()
        for b_key, s_key in self._param_name_map():
            if s_key in state_dicts[0]:
                stacked = torch.stack([sd[s_key].to(b_sd[b_key].device, dtype=b_sd[b_key].dtype) for sd in state_dicts], dim=0)
                b_sd[b_key].copy_(stacked)

    @torch.no_grad()
    def export_single(self, k: int, device: torch.device | str | None = None) -> BaseBenchModel:
        m = build_bench_model(self.spec)
        if device is not None:
            m = m.to(device)
        b_sd = self.state_dict()
        s_sd = m.state_dict()
        for b_key, s_key in self._param_name_map():
            s_sd[s_key].copy_(b_sd[b_key][k].to(s_sd[s_key].device, dtype=s_sd[s_key].dtype))
        return m

    def shared_core_weight_matrices(self) -> list[tuple[str, nn.Parameter]]:
        mats: list[tuple[str, nn.Parameter]] = []
        for name, param in self.net.named_parameters():
            if param.ndim == 3 and param.requires_grad and "weight" in name:
                mats.append((f"net.{name}", param))
        return mats

    def bpd_factor_sites(self) -> list[tuple[str, BatchedBPDFactorLinear]]:
        return [(name, mod) for name, mod in self.net.named_modules() if isinstance(mod, BatchedBPDFactorLinear)]

    def v2c_regularization_per_root(self) -> tuple[torch.Tensor, torch.Tensor]:
        sites = self.bpd_factor_sites()
        if not sites or not self.spec.use_v2c_dict:
            z = self.pos_emb.new_zeros((self.k_roots,))
            return z, z
        gl = sum((m.v2c_group_lasso_per_root() for _, m in sites), self.pos_emb.new_zeros((self.k_roots,))) / len(sites)
        coh = sum((m.v2c_coherence_per_root() for _, m in sites), self.pos_emb.new_zeros((self.k_roots,))) / len(sites)
        return gl, coh

    @torch.no_grad()
    def apply_v2c_proximal_step_(self, threshold: float) -> None:
        for _name, mod in self.bpd_factor_sites():
            mod.proximal_group_shrink_(threshold)

    def embed_problem(self, input_ids: torch.Tensor, task_ids: torch.Tensor | None = None) -> torch.Tensor:
        # input_ids: [K, B, L]
        K, B, L = input_ids.shape
        k_idx = torch.arange(K, device=input_ids.device)[:, None, None]
        tok = self.token_emb_weight[k_idx, input_ids]  # [K, B, L, D]
        x = tok + self.pos_emb[:, :, :L, :]
        if task_ids is not None:
            t_emb = self.task_emb_weight[torch.arange(K, device=input_ids.device)[:, None], task_ids]  # [K, B, D]
            x = x + t_emb[:, :, None, :]
        return self.input_norm(x)

    def _ldt_project(self, log_a: torch.Tensor, allowed: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        prune_logits = self.prune_head(z)
        if self.spec.lattice_mode == "identity_no_proj":
            raw = prune_logits.masked_fill(~allowed, -1e4)
            next_log_a = F.log_softmax(raw, dim=-1)
            return next_log_a, next_log_a.exp()
        if self.spec.lattice_mode == "monotone_soft":
            elim = F.softplus(prune_logits + self.prune_bias[:, None, None, None]).clamp(max=6.0)
            raw = (log_a - elim).masked_fill(~allowed, -1e4)
            next_log_a = F.log_softmax(raw, dim=-1)
            return next_log_a, next_log_a.exp()
        gate = torch.sigmoid(self.gate_head(z))
        damp = 1.0 - float(self.spec.lattice_damp)
        raw = (damp * log_a.clamp(min=-12.0) + gate * prune_logits).masked_fill(~allowed, -1e4)
        next_log_a = F.log_softmax(raw, dim=-1)
        return next_log_a, next_log_a.exp()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        capture_states: bool = False,
        intervention_fn=None,
    ) -> BenchModelOutput:
        K, B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        z = self.z_init.expand(K, B, L, self.spec.d_model).clone()
        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles
        N = self.spec.n_inner

        logits_per_step: list[torch.Tensor] = []
        z_states: list[torch.Tensor] = []
        ya_states: list[torch.Tensor] = []
        lattice_probs: list[torch.Tensor] = []
        passes = 0

        if self.spec.arch_family == "trm":
            y = self.y_init.expand(K, B, L, self.spec.d_model).clone()
            for s in range(S):
                if self.spec.grad_schedule != "full_bptt" and s > 0:
                    y, z = y.detach(), z.detach()
                for _c in range(T):
                    for _i in range(N):
                        z = self.net(x + y + z, pass_idx=s)
                        passes += 1
                    if intervention_fn is not None:
                        z = intervention_fn(s, "z", z)
                    y = self.net(y + z, pass_idx=s)
                    passes += 1
                    if intervention_fn is not None:
                        y = intervention_fn(s, "y", y)
                if capture_states:
                    z_states.append(z)
                    ya_states.append(y)
                logits_per_step.append(self.lm_head(y))
            return BenchModelOutput(
                logits_per_step=logits_per_step,
                final_logits=logits_per_step[-1],
                final_z=z,
                final_y_or_a=y,
                z_states=z_states,
                y_or_a_states=ya_states,
                recursive_forward_passes=passes,
            )

        # LDT branch
        V = self.spec.vocab_size
        if self.spec.use_initial_lattice and constraint_mask is not None:
            any_ok = constraint_mask.any(dim=-1, keepdim=True)
            allowed = torch.where(any_ok, constraint_mask, torch.ones_like(constraint_mask, dtype=torch.bool))
        else:
            allowed = torch.ones((K, B, L, V), device=x.device, dtype=torch.bool)
        log_a = torch.full((K, B, L, V), -1e4, device=x.device, dtype=x.dtype).masked_fill(allowed, 0.0)
        log_a = F.log_softmax(log_a, dim=-1)
        a = log_a.exp()

        for s in range(S):
            if self.spec.grad_schedule != "full_bptt" and s > 0:
                z, log_a, a = z.detach(), log_a.detach(), a.detach()
            for _c in range(T):
                a_emb = self.lattice_emb(a)
                for _i in range(N):
                    z = self.net(x + a_emb + z, pass_idx=s)
                    passes += 1
                if intervention_fn is not None:
                    z = intervention_fn(s, "z", z)
                log_a, a = self._ldt_project(log_a, allowed, z)
                if intervention_fn is not None:
                    log_a_edit = intervention_fn(s, "a", log_a)
                    log_a = F.log_softmax(log_a_edit.masked_fill(~allowed, -1e4), dim=-1)
                    a = log_a.exp()
                z = self.net(self.lattice_emb(a) + z, pass_idx=s)
                passes += 1
            res_logits = self.lm_head(z).masked_fill(~allowed, -1e4)
            step_logits = (log_a + self.spec.lattice_residual_mix * res_logits).masked_fill(~allowed, -1e4)
            if capture_states:
                z_states.append(z)
                ya_states.append(log_a)
            lattice_probs.append(a)
            logits_per_step.append(step_logits)

        return BenchModelOutput(
            logits_per_step=logits_per_step,
            final_logits=logits_per_step[-1],
            final_z=z,
            final_y_or_a=a,
            z_states=z_states,
            y_or_a_states=ya_states,
            lattice_probs_per_step=lattice_probs,
            recursive_forward_passes=passes,
        )


def _batched_root_grad_norms(grads: list[torch.Tensor | None], k_roots: int, device: torch.device) -> torch.Tensor:
    sq = torch.zeros((k_roots,), device=device, dtype=torch.float32)
    for g in grads:
        if g is not None:
            sq = sq + g.float().reshape(k_roots, -1).pow(2).sum(dim=1)
    return sq.sqrt()


def combine_batched_norm_anchored_gradients(
    params: list[nn.Parameter],
    k_roots: int,
    task_grads: list[torch.Tensor | None],
    aux_grads: list[torch.Tensor | None],
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strictly per-root gradient-norm anchoring (zero cross-root leakage!)."""
    dev = params[0].device
    t_norm = _batched_root_grad_norms(task_grads, k_roots, dev)  # [K]
    a_norm = _batched_root_grad_norms(aux_grads, k_roots, dev)   # [K]
    valid = (a_norm > 1e-8) & (t_norm > 1e-8) & (gamma > 0.0)
    scale = torch.where(valid, (float(gamma) * t_norm) / a_norm.clamp_min(1e-8), torch.zeros_like(t_norm))  # [K]

    cos_num = torch.zeros((k_roots,), device=dev, dtype=torch.float32)
    for p, gt, ga in zip(params, task_grads, aux_grads):
        view_shape = [k_roots] + [1] * (p.ndim - 1)
        sc = scale.view(*view_shape).to(dtype=p.dtype)
        if gt is None and ga is None:
            p.grad = None
        elif gt is not None and ga is None:
            p.grad = gt.to(dtype=p.dtype).contiguous()
        elif gt is None and ga is not None:
            p.grad = (ga * sc).to(dtype=p.dtype).contiguous()
        else:
            assert gt is not None and ga is not None
            cos_num = cos_num + (gt.float() * ga.float()).reshape(k_roots, -1).sum(dim=1)
            p.grad = (gt + ga * sc).to(dtype=p.dtype).contiguous()

    cos = torch.where(valid, cos_num / (t_norm * a_norm).clamp_min(1e-12), torch.zeros_like(t_norm))
    delivered_ratio = torch.where(valid, (scale * a_norm) / t_norm.clamp_min(1e-12), torch.zeros_like(t_norm))
    return delivered_ratio, cos


@torch.no_grad()
def clip_batched_grad_norm_(params: list[nn.Parameter], k_roots: int, max_norm: float) -> None:
    """Strictly per-root gradient norm clipping (each root ``k`` clipped independently!)."""
    if max_norm <= 0.0:
        return
    dev = params[0].device
    sq = torch.zeros((k_roots,), device=dev, dtype=torch.float32)
    for p in params:
        if p.grad is not None:
            sq = sq + p.grad.float().reshape(k_roots, -1).pow(2).sum(dim=1)
    norms = sq.sqrt()
    clip_coef = (float(max_norm) / norms.clamp_min(1e-6)).clamp(max=1.0)
    for p in params:
        if p.grad is not None:
            view_shape = [k_roots] + [1] * (p.ndim - 1)
            p.grad.mul_(clip_coef.view(*view_shape).to(dtype=p.grad.dtype))


def _batched_task_loss_per_root(
    model: BatchedBenchModel,
    out: BenchModelOutput,
    batch: dict[str, torch.Tensor],
    ldt_lattice_aux_weight: float,
) -> torch.Tensor:
    # Returns [K] per-root loss
    K, B, L = batch["target_ids"].shape
    mask = batch["loss_mask"]  # [K, B, L]
    denom = mask.sum(dim=(1, 2)).clamp_min(1.0)  # [K]
    tgt = batch["target_ids"]
    S = len(out.logits_per_step)

    total_ce = out.logits_per_step[0].new_zeros((K,))
    for logits in out.logits_per_step:
        ce_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").reshape(K, B, L)
        total_ce = total_ce + (ce_tok * mask).sum(dim=(1, 2)) / denom
    loss = total_ce / float(S)

    if model.spec.arch_family == "ldt" and out.lattice_probs_per_step and ldt_lattice_aux_weight > 0.0:
        lat_loss = loss.new_zeros((K,))
        for s, a_s in enumerate(out.lattice_probs_per_step):
            w_s = float(s + 1) / float(S * (S + 1) / 2.0)
            gold_p = a_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-6)
            step_nll = (-torch.log(gold_p) * mask).sum(dim=(1, 2)) / denom
            lat_loss = lat_loss + w_s * step_nll
        loss = loss + float(ldt_lattice_aux_weight) * lat_loss
    return loss


@torch.no_grad()
def _batched_svd_project(
    delta: torch.Tensor,
    rank: int,
    *,
    preserve_frobenius_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched sign-canonicalized physical SVD projection over ``[K, M, N]``."""
    orig_dtype = delta.dtype
    w = delta.detach().float()
    K = w.shape[0]
    full_norm = w.reshape(K, -1).norm(dim=1)  # [K]
    u, s, vh = torch.linalg.svd(w, full_matrices=False)  # u:[K,M,R], s:[K,R], vh:[K,R,N]
    k = min(int(rank), s.shape[1])
    u_k = u[:, :, :k]
    s_k = s[:, :k]
    vh_k = vh[:, :k, :]
    # Sign-canonicalize per root & mode
    max_idx = u_k.abs().argmax(dim=1)  # [K, k]
    k_ar = torch.arange(K, device=w.device)[:, None]
    r_ar = torch.arange(k, device=w.device)[None, :]
    signs = torch.sign(u_k[k_ar, max_idx, r_ar])
    signs = torch.where(signs == 0, torch.ones_like(signs), signs)
    u_k = u_k * signs[:, None, :]
    vh_k = vh_k * signs[:, :, None]

    proj = torch.bmm(u_k * s_k[:, None, :], vh_k)
    energy = s_k.pow(2).sum(dim=1) / s.pow(2).sum(dim=1).clamp_min(1e-12)
    if preserve_frobenius_norm:
        pnorm = proj.reshape(K, -1).norm(dim=1).clamp_min(1e-12)
        scale = torch.where(full_norm > 1e-12, full_norm / pnorm, torch.zeros_like(full_norm))
        proj = proj * scale[:, None, None]
    return proj.to(dtype=orig_dtype), energy


@torch.no_grad()
def _batched_random_subspace_project(
    delta: torch.Tensor,
    rank: int,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    orig_dtype = delta.dtype
    w = delta.detach().float()
    K, m, n = w.shape
    r = min(int(rank), m, n)
    full_norm = w.reshape(K, -1).norm(dim=1)
    g = torch.randn((K, m, r), device=w.device, dtype=torch.float32, generator=generator)
    q, _ = torch.linalg.qr(g, mode="reduced")  # [K, m, r]
    proj = torch.bmm(q, torch.bmm(q.transpose(1, 2), w))
    pnorm = proj.reshape(K, -1).norm(dim=1).clamp_min(1e-12)
    scale = torch.where(full_norm > 1e-12, full_norm / pnorm, torch.zeros_like(full_norm))
    return (proj * scale[:, None, None]).to(dtype=orig_dtype)


def train_batched_roots_arm(
    base_spec: BenchModelSpec,
    bundle: BenchDatasetBundle,
    cfg: SteeringTrainConfig,
    *,
    seeds: list[int],
    device: torch.device | str = "cuda",
    init_state_dicts: list[dict[str, torch.Tensor]] | None = None,
) -> list[dict[str, Any]]:
    """Train ``K = len(seeds)`` strictly independent roots in parallel for one steering arm.

    Returns a list of ``K`` per-root result dicts identical in schema to ``train_and_evaluate_arm``.
    """
    dev = torch.device(device)
    K = len(seeds)
    use_v2c = cfg.arm in ("S5_v2c_sparse_dict", "S5_ctrl_v2c_unpenalized") or (
        cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict
    )
    spec_dict = base_spec.to_dict()
    spec_dict["use_v2c_dict"] = bool(use_v2c)
    spec = BenchModelSpec(**spec_dict)

    # Build paired independent initial states for each root `k`
    if init_state_dicts is None:
        inits: list[dict[str, torch.Tensor]] = []
        for s in seeds:
            torch.manual_seed(s)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(s)
            sm = build_bench_model(spec).to(dev)
            inits.append({k: v.detach().clone() for k, v in sm.state_dict().items()})
    else:
        # If overlaying v2c factors onto dense paired init, initialize v2c factors deterministically per seed
        inits = []
        for s, sd in zip(seeds, init_state_dicts):
            if use_v2c:
                torch.manual_seed(s)
                if dev.type == "cuda":
                    torch.cuda.manual_seed_all(s)
                sm = build_bench_model(spec).to(dev)
                sm.load_state_dict(sd, strict=False)
                inits.append({k: v.detach().clone() for k, v in sm.state_dict().items()})
            else:
                inits.append(sd)

    bmodel = BatchedBenchModel(K, spec).to(dev)
    bmodel.load_from_single_states(inits)
    single_param_count = build_bench_model(spec).count_parameters()

    params = [p for p in bmodel.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(dev.type == "cuda"))
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    train_all = collate_to_device(bundle.train, dev)
    n_train = len(bundle.train)

    # Strictly independent RNG per root `k` for minibatch streams!
    py_rngs = [random.Random(s * 10007 + 13) for s in seeds]
    aux_gen = torch.Generator(device=dev)
    aux_gen.manual_seed(seeds[0] * 31337 + 7)

    frozen_proj: torch.Tensor | None = None  # [K, D, r]
    total_fwd_passes = 0
    total_bwd_calls = 0
    aux_steps_applied = 0
    aux_ratio_sum = torch.zeros((K,), device=dev)
    aux_cos_sum = torch.zeros((K,), device=dev)
    svd_energy_sum = torch.zeros((K,), device=dev)
    svd_steps = 0

    trajectories: list[list[dict[str, Any]]] = [[] for _ in range(K)]
    t0 = time.perf_counter()

    def _eval_checkpoint(step_num: int, train_losses: list[float] | None) -> None:
        bmodel.eval()
        eval_batch = collate_to_device(bundle.dev_eval, dev)
        max_d = max(cfg.eval_depths)
        # Broadcast eval batch to [K, N_eval, L]
        inp_e = eval_batch["input_ids"].unsqueeze(0).expand(K, -1, -1)
        tid_e = eval_batch["task_ids"].unsqueeze(0).expand(K, -1)
        cm_e = eval_batch["constraint_mask"].unsqueeze(0).expand(K, -1, -1, -1) if "constraint_mask" in eval_batch else None
        with torch.no_grad():
            eo = bmodel(inp_e, task_ids=tid_e, constraint_mask=cm_e, supervision_steps=max_d, capture_states=False)
        tgt_e = eval_batch["target_ids"].unsqueeze(0)   # [1, N_eval, L]
        lmask_e = eval_batch["loss_mask"].unsqueeze(0) > 0.5
        wall_now = round(time.perf_counter() - t0, 3)

        def _exact_at(d: int) -> list[float]:
            preds = eo.logits_per_step[d - 1].argmax(dim=-1)  # [K, N_eval, L]
            ok = (~((preds != tgt_e) & lmask_e)).all(dim=-1).float().mean(dim=-1)  # [K]
            return [float(v) for v in ok.cpu().tolist()]

        ex_tr = _exact_at(spec.supervision_steps)
        ex_8 = _exact_at(8) if 8 in cfg.eval_depths else [0.0] * K
        ex_12 = _exact_at(12) if 12 in cfg.eval_depths else [0.0] * K
        for k_i in range(K):
            trajectories[k_i].append(
                {
                    "step": step_num,
                    "train_loss": train_losses[k_i] if train_losses is not None else None,
                    "exact_train_depth": ex_tr[k_i],
                    "exact_d8": ex_8[k_i],
                    "exact_d12": ex_12[k_i],
                    "wall_s": wall_now,
                }
            )

    if 0 in cfg.eval_steps:
        _eval_checkpoint(0, None)

    for step in range(1, cfg.steps + 1):
        bmodel.train()
        lr_now = _lr_for_step(step - 1, cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # Independent per-root minibatches [K, B]
        idx_mat = [[py_rngs[k].randrange(n_train) for _ in range(cfg.batch_size)] for k in range(K)]
        idx_t = torch.tensor(idx_mat, device=dev, dtype=torch.long)  # [K, B]
        flat_idx = idx_t.reshape(-1)
        batch = {
            k_name: v.index_select(0, flat_idx).reshape(K, cfg.batch_size, *v.shape[1:])
            for k_name, v in train_all.items()
        }

        need_states = cfg.arm in (
            "S1_naive_donor_steer",
            "S2_protected_bpd_steer",
            "S2_ctrl_rotated_sham",
            "S4_transported_stability",
            "S4_ctrl_visit_local",
        ) or (cfg.arm == "S7_combo_steer" and (cfg.combo_transport_stab or cfg.combo_protected_state))

        out = bmodel(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            constraint_mask=batch.get("constraint_mask"),
            capture_states=need_states,
        )
        total_fwd_passes += out.recursive_forward_passes
        task_loss_k = _batched_task_loss_per_root(bmodel, out, batch, cfg.ldt_lattice_aux_weight)  # [K]

        if cfg.arm == "S5_v2c_sparse_dict" or (cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict):
            gl_k, coh_k = bmodel.v2c_regularization_per_root()
            task_loss_k = task_loss_k + float(cfg.v2c_lambda_sparse) * gl_k + float(cfg.v2c_lambda_coh) * coh_k

        # Freeze per-root warmup SVD projector for S1_naive_donor_steer
        if cfg.arm == "S1_naive_donor_steer" and step == cfg.aux_start_step and frozen_proj is None:
            with torch.no_grad():
                p_mid = max(0, spec.supervision_steps // 2 - 1)
                z_flat = out.z_states[p_mid].detach().reshape(K, -1, spec.d_model).float()
                z_flat = z_flat - z_flat.mean(dim=1, keepdim=True)
                _, _, vh = torch.linalg.svd(z_flat, full_matrices=False)  # [K, R, D]
                k_sub = min(16, vh.shape[1])
                frozen_proj = vh[:, :k_sub, :].transpose(1, 2).to(dtype=out.z_states[p_mid].dtype).contiguous()  # [K, D, k_sub]

        do_aux = (step >= cfg.aux_start_step) and ((step - cfg.aux_start_step) % cfg.aux_every == 0)
        aux_loss_k: torch.Tensor | None = None

        if do_aux:
            S = spec.supervision_steps
            p_step = max(0, S // 2 - 1)
            mask = batch["loss_mask"]  # [K, B, L]
            denom_all = mask.sum(dim=(1, 2)).clamp_min(1.0)

            def _state_aux(mode: str) -> tuple[torch.Tensor, int]:
                # Circular shift along B axis (dim=1) per root independently
                perm = torch.roll(torch.arange(cfg.batch_size, device=dev), shifts=-1, dims=0)
                rec_t = batch["target_ids"]
                don_t = rec_t[:, perm, :]
                sup = mask > 0.5
                t_mask = (sup & (rec_t != don_t)).float()
                u_mask = (sup & (rec_t == don_t)).float()

                z_clean = out.z_states[p_step]  # [K, B, L, D]
                don_z = z_clean[:, perm, :, :].detach()
                rec_z = z_clean.detach()

                if mode == "naive_frozen":
                    delta = don_z - rec_z
                    if frozen_proj is not None:
                        d_flat = delta.reshape(K, -1, spec.d_model)
                        proj_c = torch.bmm(d_flat, frozen_proj)
                        delta = torch.bmm(proj_c, frozen_proj.transpose(1, 2)).reshape_as(delta)
                    target_vec = rec_z + delta
                elif mode == "protected":
                    target_vec = don_z
                else:
                    target_vec = torch.randn(z_clean.shape, device=dev, dtype=z_clean.dtype, generator=aux_gen)

                use_ldt_a = (
                    spec.arch_family == "ldt"
                    and mode == "protected"
                    and bool(cfg.steer_ldt_lattice)
                    and bool(out.y_or_a_states)
                )
                don_log_a = out.y_or_a_states[p_step][:, perm, :, :].detach().clamp(min=-12.0) if use_ldt_a else None

                def hook(s_i: int, kind: str, h: torch.Tensor) -> torch.Tensor:
                    if s_i == p_step and kind == "z":
                        return diff_sphere_steer(h, target_vec, angle_frac=cfg.steer_angle_frac)
                    if use_ldt_a and s_i == p_step and kind == "a" and don_log_a is not None:
                        return h + 0.25 * (don_log_a - h.detach().clamp(min=-12.0))
                    return h

                so = bmodel(
                    batch["input_ids"],
                    task_ids=batch["task_ids"],
                    constraint_mask=batch.get("constraint_mask"),
                    supervision_steps=S,
                    capture_states=False,
                    intervention_fn=hook,
                )
                s_logits = so.final_logits  # [K, B, L, V]
                ce_don = F.cross_entropy(
                    s_logits.reshape(-1, s_logits.shape[-1]), don_t.reshape(-1), reduction="none"
                ).reshape(K, cfg.batch_size, -1)
                loss_t = (ce_don * t_mask).sum(dim=(1, 2)) / t_mask.sum(dim=(1, 2)).clamp_min(1.0)
                if mode == "naive_frozen":
                    return loss_t, so.recursive_forward_passes

                p_cl = F.softmax(out.final_logits.detach().float(), dim=-1)
                log_qs = F.log_softmax(s_logits.float(), dim=-1)
                kl_u = torch.where(p_cl > 1e-12, p_cl * (p_cl.clamp_min(1e-12).log() - log_qs), torch.zeros_like(p_cl)).sum(dim=-1)
                loss_u = (kl_u * u_mask).sum(dim=(1, 2)) / u_mask.sum(dim=(1, 2)).clamp_min(1.0)

                if S >= 2:
                    p_sf = F.softmax(s_logits.detach().float(), dim=-1)
                    log_qd = F.log_softmax(so.logits_per_step[-2].float(), dim=-1)
                    kl_d = torch.where(p_sf > 1e-12, p_sf * (p_sf.clamp_min(1e-12).log() - log_qd), torch.zeros_like(p_sf)).sum(dim=-1)
                    loss_d = (kl_d * mask).sum(dim=(1, 2)) / denom_all
                else:
                    loss_d = loss_t.new_zeros((K,))
                return loss_t + float(cfg.protected_kl_weight) * loss_u + 0.25 * loss_d, so.recursive_forward_passes

            def _transport_aux(visit_local_only: bool) -> tuple[torch.Tensor, int]:
                z_mid = out.z_states[p_step]
                v = torch.randn(z_mid.shape, device=dev, dtype=z_mid.dtype, generator=aux_gen)
                v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                eps = float(cfg.transport_eps) * z_mid.detach().norm(dim=-1, keepdim=True).clamp_min(1.0)
                pert_delta = eps * v

                if visit_local_only:
                    z_loc = z_mid.detach() + pert_delta
                    x_emb = bmodel.embed_problem(batch["input_ids"], task_ids=batch["task_ids"])
                    if spec.arch_family == "ldt":
                        a_emb = bmodel.lattice_emb(out.lattice_probs_per_step[p_step].detach())
                        o1 = bmodel.net(x_emb + a_emb + z_mid, pass_idx=p_step)
                        o2 = bmodel.net(x_emb + a_emb + z_loc, pass_idx=p_step)
                    else:
                        y_mid = out.y_or_a_states[p_step].detach()
                        o1 = bmodel.net(x_emb + y_mid + z_mid, pass_idx=p_step)
                        o2 = bmodel.net(x_emb + y_mid + z_loc, pass_idx=p_step)
                    ratio = (o2 - o1).norm(dim=-1, keepdim=True) / pert_delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    return F.relu(ratio - float(cfg.transport_target_rho)).pow(2).mean(dim=(1, 2, 3)), 2

                def hook(s_i: int, kind: str, h: torch.Tensor) -> torch.Tensor:
                    if s_i == p_step and kind == "z":
                        return h + pert_delta
                    return h

                po = bmodel(
                    batch["input_ids"],
                    task_ids=batch["task_ids"],
                    constraint_mask=batch.get("constraint_mask"),
                    supervision_steps=S,
                    capture_states=True,
                    intervention_fn=hook,
                )
                tr_ratio = (po.final_z - out.final_z).norm(dim=-1, keepdim=True) / pert_delta.norm(
                    dim=-1, keepdim=True
                ).clamp_min(1e-6)
                l_con = F.relu(tr_ratio - float(cfg.transport_target_rho)).pow(2).mean(dim=(1, 2, 3))
                p_cl = F.softmax(out.final_logits.detach().float(), dim=-1)
                log_qtr = F.log_softmax(po.final_logits.float(), dim=-1)
                kl_tr = torch.where(p_cl > 1e-12, p_cl * (p_cl.clamp_min(1e-12).log() - log_qtr), torch.zeros_like(p_cl)).sum(dim=-1)
                l_stab = (kl_tr * mask).sum(dim=(1, 2)) / denom_all
                if S >= 2:
                    fp_z = (out.z_states[-1] - out.z_states[-2].detach()).pow(2).mean(dim=(1, 2, 3))
                    p_last = F.softmax(out.logits_per_step[-1].detach().float(), dim=-1)
                    log_qfp = F.log_softmax(out.logits_per_step[-2].float(), dim=-1)
                    kl_fp = torch.where(p_last > 1e-12, p_last * (p_last.clamp_min(1e-12).log() - log_qfp), torch.zeros_like(p_last)).sum(dim=-1)
                    l_fp = 0.1 * fp_z + (kl_fp * mask).sum(dim=(1, 2)) / denom_all
                else:
                    l_fp = l_con.new_zeros((K,))
                return l_con + 0.5 * l_stab + 0.5 * l_fp, po.recursive_forward_passes

            if cfg.arm == "S1_naive_donor_steer":
                aux_loss_k, ep = _state_aux("naive_frozen")
                total_fwd_passes += ep
            elif cfg.arm == "S2_protected_bpd_steer":
                aux_loss_k, ep = _state_aux("protected")
                total_fwd_passes += ep
            elif cfg.arm == "S2_ctrl_rotated_sham":
                aux_loss_k, ep = _state_aux("rotated_sham")
                total_fwd_passes += ep
            elif cfg.arm == "S4_transported_stability":
                aux_loss_k, ep = _transport_aux(False)
                total_fwd_passes += ep
            elif cfg.arm == "S4_ctrl_visit_local":
                aux_loss_k, ep = _transport_aux(True)
                total_fwd_passes += ep
            elif cfg.arm == "S7_combo_steer":
                parts: list[torch.Tensor] = []
                if cfg.combo_transport_stab:
                    lt, ep = _transport_aux(False)
                    total_fwd_passes += ep
                    parts.append(lt)
                if cfg.combo_protected_state:
                    ls, ep = _state_aux("protected")
                    total_fwd_passes += ep
                    parts.append(ls)
                if parts:
                    aux_loss_k = sum(parts)

        apply_svd = (
            cfg.arm in ("S3a_svd_denoise_update", "S3b_svd_dose_matched", "S3_ctrl_random_lowrank")
            or (cfg.arm == "S7_combo_steer" and cfg.combo_svd_denoise)
        ) and (step >= cfg.svd_start_step)

        pre_core = [(name, p, p.detach().clone()) for name, p in bmodel.shared_core_weight_matrices()] if apply_svd else []

        opt.zero_grad(set_to_none=True)
        # Sum over independent roots: d(sum_k L_k) / d theta_k == d L_k / d theta_k identically!
        if aux_loss_k is not None:
            task_grads = list(torch.autograd.grad(task_loss_k.sum(), params, retain_graph=True, allow_unused=True))
            aux_grads = list(torch.autograd.grad(aux_loss_k.sum(), params, retain_graph=False, allow_unused=True))
            total_bwd_calls += 2
            ratios_k, cos_k = combine_batched_norm_anchored_gradients(params, K, task_grads, aux_grads, cfg.aux_gamma)
            aux_ratio_sum = aux_ratio_sum + ratios_k
            aux_cos_sum = aux_cos_sum + cos_k
            aux_steps_applied += 1
        else:
            task_loss_k.sum().backward()
            total_bwd_calls += 1

        if cfg.grad_clip > 0.0:
            clip_batched_grad_norm_(params, K, cfg.grad_clip)
        for p in params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        opt.step()

        if apply_svd and pre_core:
            e_acc = torch.zeros((K,), device=dev)
            with torch.no_grad():
                for _name, p, w_old in pre_core:
                    delta = p.detach() - w_old
                    if cfg.arm == "S3a_svd_denoise_update" or (cfg.arm == "S7_combo_steer" and cfg.combo_svd_denoise):
                        proj, en = _batched_svd_project(delta, rank=cfg.svd_rank, preserve_frobenius_norm=False)
                        p.copy_(w_old + proj)
                        e_acc = e_acc + en
                    elif cfg.arm == "S3b_svd_dose_matched":
                        proj, en = _batched_svd_project(delta, rank=cfg.svd_rank, preserve_frobenius_norm=True)
                        p.copy_(w_old + proj)
                        e_acc = e_acc + en
                    elif cfg.arm == "S3_ctrl_random_lowrank":
                        proj = _batched_random_subspace_project(delta, rank=cfg.svd_rank, generator=aux_gen)
                        p.copy_(w_old + proj)
            if cfg.arm != "S3_ctrl_random_lowrank":
                svd_energy_sum = svd_energy_sum + e_acc / len(pre_core)
                svd_steps += 1

        if cfg.arm == "S5_v2c_sparse_dict" or (cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict):
            bmodel.apply_v2c_proximal_step_(cfg.v2c_prox_threshold * (lr_now / max(cfg.lr, 1e-8)))

        if step in cfg.eval_steps:
            _eval_checkpoint(step, [float(v) for v in task_loss_k.detach().cpu().tolist()])

    total_wall_s = time.perf_counter() - t0
    per_root_wall_s = total_wall_s / float(K)

    # Export each independent root to a clean single model for exact verifier + BPD diagnostics!
    out_records: list[dict[str, Any]] = []
    for k_i, seed in enumerate(seeds):
        single = bmodel.export_single(k_i, device=dev)
        final_eval = evaluate_depth_extrapolation(single, bundle.dev_eval, depths=cfg.eval_depths, device=dev)
        bpd_diag: dict[str, Any] = {}
        if cfg.run_post_bpd:
            bpd_diag = evaluate_bpd_diagnostics(
                single,
                bundle.dev_eval,
                device=dev,
                n_pairs=min(64, len(bundle.dev_eval)),
                n_shams=3,
                seed=seed * 997 + 17,
                run_weight_ablation=cfg.run_weight_ablation,
            )
            if "z_channel" in bpd_diag:
                bpd_diag["z_channel"].pop("per_root_shift", None)
                bpd_diag["z_channel"].pop("per_root_sham_shifts", None)
                bpd_diag["z_channel"].pop("per_root_excess", None)

        auc_vals = [row["exact_train_depth"] for row in trajectories[k_i] if row["step"] > 0]
        exact_auc = sum(auc_vals) / max(1, len(auc_vals))

        out_records.append(
            {
                "arm": cfg.arm,
                "arch_family": spec.arch_family,
                "task_family": bundle.task_family,
                "seed": seed,
                "param_count": single_param_count,
                "compute": {
                    "steps": cfg.steps,
                    "total_fwd_passes": total_fwd_passes,
                    "total_bwd_calls": total_bwd_calls,
                    "aux_steps_applied": aux_steps_applied,
                    "train_wall_s": round(per_root_wall_s, 3),
                    "batch_total_wall_s": round(total_wall_s, 3),
                    "k_parallel_roots": K,
                    "mean_delivered_aux_ratio": float(aux_ratio_sum[k_i].item()) / max(1, aux_steps_applied),
                    "mean_task_aux_cosine": float(aux_cos_sum[k_i].item()) / max(1, aux_steps_applied),
                    "mean_svd_energy_captured": float(svd_energy_sum[k_i].item()) / max(1, svd_steps) if svd_steps else 0.0,
                },
                "metrics": {
                    "final_exact_train_depth": final_eval["exact_at_train_depth"],
                    "final_cell_train_depth": final_eval["by_depth"][str(spec.supervision_steps)]["cell_acc"],
                    "final_exact_d6": final_eval["by_depth"].get("6", {}).get("exact_acc"),
                    "final_exact_d8": final_eval["exact_at_depth_8"],
                    "final_exact_d12": final_eval["exact_at_depth_12"],
                    "extrap_drop_4_to_8": final_eval["extrap_drop_4_to_8"],
                    "extrap_drop_4_to_12": final_eval["extrap_drop_4_to_12"],
                    "exact_auc": exact_auc,
                    "tier_exact_train_depth": final_eval["by_depth"][str(spec.supervision_steps)]["tier_exact"],
                    "tier_exact_d8": final_eval["by_depth"].get("8", {}).get("tier_exact", {}),
                    "lattice_diag": final_eval["lattice_diag"],
                },
                "depth_curve": {d: v["exact_acc"] for d, v in final_eval["by_depth"].items()},
                "trajectory": trajectories[k_i],
                "bpd_diagnostics": bpd_diag,
            }
        )
        del single
    del bmodel, opt, train_all, inits
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return out_records
