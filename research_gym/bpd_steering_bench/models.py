"""Unified TRM Training Bench & LDT Training Bench neural architectures.

Both model families share the exact same recurrent Transformer backbone, parameter-scale
knobs, BPD factorized linear wrapper (supporting dense mode and BPD v2c shared-component
dictionaries), and per-pass mechanistic instrumentation/intervention hook contract:

1. ``TRMBenchModel``: Faithful two-state Tiny Recursive Model ``(x, y, z)``:
   - Inner latent reasoning: ``z <- f_theta(x + y + z)`` for ``n_inner`` steps
   - Outer answer refinement: ``y <- f_theta(y + z)`` for ``t_cycles`` cycles x ``S`` steps
   - Pure neural readout ``lm_head(y)`` (no symbolic lattice projection).

2. ``LDTBenchModel``: True Neural Lattice Deduction Transformer ``S_{t+1} = Pi(F_theta(S_t, X))``:
   - Maintains explicit dual state ``(a_s, z_s)``:
     * ``a_s`` in ``(0, 1)^{B x L x V}``: explicit soft-lattice candidate-set distribution,
       initialized uniformly over the strictly sound initial lattice ``a_0``.
     * ``z_s`` in ``R^{B x L x D}``: recurrent latent deduction workspace.
   - Inner latent deduction: ``z <- f_theta(x + E_lat(a_s) + z)`` for ``n_inner`` steps.
   - Inter-pass Differentiable Monotone Lattice Membrane ``Pi_LDT``:
     * Emits elimination pressure ``delta_s`` from ``z_s`` (plus a learned confidence/conflict gate).
     * Monotonically narrows ``a_{s+1}`` in log-odds space while staying strictly inside the
       sound initial lattice ``a_0`` and preserving non-empty feasibility (never collapsing to
       empty set without flagging conflict, and never supervising blank-token ``0`` per TF-02H).
   - Supports ablation ``lattice_mode="identity_no_proj"`` (disabling monotone projection to
     isolate membrane value) and ``use_initial_lattice=False`` (uninformed domain-only init).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

InterventionHook = Callable[[int, str, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class BenchModelSpec:
    name: str
    arch_family: str  # "trm" | "ldt" | "tied_transformer"
    vocab_size: int = 64
    max_seq_len: int = 64
    num_tasks: int = 8
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 352
    n_inner: int = 2
    t_cycles: int = 1
    supervision_steps: int = 4
    grad_schedule: str = "full_bptt"  # "full_bptt" | "trm_1step_grad"
    # BPD v2c shared-component dictionary options
    use_v2c_dict: bool = False
    v2c_components: int = 32
    v2c_max_passes: int = 16
    # LDT membrane options
    lattice_mode: str = "gated_revision"  # "gated_revision" | "monotone_soft" | "identity_no_proj"
    use_initial_lattice: bool = True
    lattice_residual_mix: float = 0.25
    lattice_damp: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "arch_family": self.arch_family,
            "vocab_size": self.vocab_size,
            "max_seq_len": self.max_seq_len,
            "num_tasks": self.num_tasks,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "ffn_dim": self.ffn_dim,
            "n_inner": self.n_inner,
            "t_cycles": self.t_cycles,
            "supervision_steps": self.supervision_steps,
            "grad_schedule": self.grad_schedule,
            "use_v2c_dict": self.use_v2c_dict,
            "v2c_components": self.v2c_components,
            "v2c_max_passes": self.v2c_max_passes,
            "lattice_mode": self.lattice_mode,
            "use_initial_lattice": self.use_initial_lattice,
            "lattice_residual_mix": self.lattice_residual_mix,
            "lattice_damp": self.lattice_damp,
        }


@dataclass
class BenchModelOutput:
    logits_per_step: list[torch.Tensor]        # length S, [B, L, V]
    final_logits: torch.Tensor                 # [B, L, V]
    final_z: torch.Tensor                      # [B, L, D]
    final_y_or_a: torch.Tensor                 # [B, L, D] for TRM, [B, L, V] lattice probs for LDT
    z_states: list[torch.Tensor] = field(default_factory=list)
    y_or_a_states: list[torch.Tensor] = field(default_factory=list)
    lattice_probs_per_step: list[torch.Tensor] = field(default_factory=list)
    conflict_logits_per_step: list[torch.Tensor] = field(default_factory=list)
    recursive_forward_passes: int = 0


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)


class BPDFactorLinear(nn.Module):
    """Shared linear site supporting standard dense mode OR BPD v2c dictionary mode.

    In ``use_v2c=False`` mode, behaves identically to ``nn.Linear(in_features, out_features, bias=False)``
    while exposing ``effective_weight(pass_idx)`` for physical-SVD steering and diagnostics.

    In ``use_v2c=True`` mode (extending ``BPD/v2c/operators.py`` to neural transformers):
        ``W_p = W_base + sum_{c=1}^C g_{p, c} * u_hat_c * v_hat_c^T``
    where ``u_hat_c`` and ``v_hat_c`` are unit-L2 write/read directions and ``g_{p, c}`` are
    pass-indexed component amplitudes subject to proximal group-lasso sparsity & coherence control.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_v2c: bool = False,
        n_components: int = 32,
        max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.use_v2c = bool(use_v2c)
        self.n_components = int(n_components)
        self.max_passes = int(max_passes)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

        if self.use_v2c:
            self.v_read = nn.Parameter(torch.randn(in_features, self.n_components) / math.sqrt(in_features))
            self.u_write = nn.Parameter(torch.randn(out_features, self.n_components) / math.sqrt(out_features))
            # Pass-indexed component gates initialized small so initial map matches dense base closely
            self.pass_gates = nn.Parameter(torch.full((self.max_passes, self.n_components), 0.02))
        else:
            self.register_parameter("v_read", None)
            self.register_parameter("u_write", None)
            self.register_parameter("pass_gates", None)

    def _unit_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.v_read is not None and self.u_write is not None
        v_hat = F.normalize(self.v_read, p=2, dim=0, eps=1e-8)
        u_hat = F.normalize(self.u_write, p=2, dim=0, eps=1e-8)
        return v_hat, u_hat

    def effective_weight(self, pass_idx: int = 0) -> torch.Tensor:
        if not self.use_v2c:
            return self.weight
        assert self.pass_gates is not None
        v_hat, u_hat = self._unit_factors()
        p = min(max(int(pass_idx), 0), self.max_passes - 1)
        g = self.pass_gates[p]  # [C]
        # W_dict = sum_c g_c u_c v_c^T = (u_hat * g) @ v_hat^T
        return self.weight + (u_hat * g.unsqueeze(0)) @ v_hat.T

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        if not self.use_v2c:
            return F.linear(x, self.weight)
        assert self.pass_gates is not None
        v_hat, u_hat = self._unit_factors()
        p = min(max(int(pass_idx), 0), self.max_passes - 1)
        g = self.pass_gates[p]  # [C]
        base = F.linear(x, self.weight)
        # a = x @ v_hat  [B, L, C]; write = (a * g) @ u_hat^T
        acts = torch.matmul(x, v_hat) * g
        return base + torch.matmul(acts, u_hat.T)

    def v2c_group_lasso(self) -> torch.Tensor:
        """Group-lasso penalty sum_c ||g_{:, c}||_2 over pass-indexed component amplitudes."""
        if not self.use_v2c or self.pass_gates is None:
            return self.weight.new_zeros(())
        return torch.linalg.vector_norm(self.pass_gates, ord=2, dim=0).mean()

    def v2c_coherence_penalty(self) -> torch.Tensor:
        """Encourage orthogonal read/write component dictionaries (||V^T V - I||_F^2 + ||U^T U - I||_F^2)."""
        if not self.use_v2c:
            return self.weight.new_zeros(())
        v_hat, u_hat = self._unit_factors()
        eye = torch.eye(self.n_components, device=v_hat.device, dtype=v_hat.dtype)
        gv = v_hat.T @ v_hat - eye
        gu = u_hat.T @ u_hat - eye
        return (gv.pow(2).mean() + gu.pow(2).mean()) * 0.5

    @torch.no_grad()
    def proximal_group_shrink_(self, threshold: float) -> int:
        """Apply exact proximal group-lasso shrinkage to component columns of ``pass_gates``.

        Returns the count of active (non-zero) components after shrinkage.
        """
        if not self.use_v2c or self.pass_gates is None:
            return 0
        norms = torch.linalg.vector_norm(self.pass_gates, ord=2, dim=0).clamp_min(1e-12)
        scale = torch.clamp(1.0 - float(threshold) / norms, min=0.0)
        self.pass_gates.mul_(scale.unsqueeze(0))
        return int((norms > float(threshold)).sum().item())

    @torch.no_grad()
    def active_component_count(self, eps: float = 1e-4) -> int:
        if not self.use_v2c or self.pass_gates is None:
            return 0
        norms = torch.linalg.vector_norm(self.pass_gates, ord=2, dim=0)
        return int((norms > eps).sum().item())


class BenchSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        use_v2c: bool = False,
        v2c_components: int = 32,
        v2c_max_passes: int = 16,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = BPDFactorLinear(
            d_model,
            d_model,
            use_v2c=use_v2c,
            n_components=v2c_components,
            max_passes=v2c_max_passes,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        if attn_mask is not None:
            sdpa_mask = attn_mask[:, None, None, :].expand(B, 1, L, L)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.o_proj(out, pass_idx=pass_idx)


class BenchSwiGLU(nn.Module):
    def __init__(
        self,
        d_model: int,
        ffn_dim: int,
        *,
        use_v2c: bool = False,
        v2c_components: int = 32,
        v2c_max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = BPDFactorLinear(
            ffn_dim,
            d_model,
            use_v2c=use_v2c,
            n_components=v2c_components,
            max_passes=v2c_max_passes,
        )

    def forward(self, x: torch.Tensor, pass_idx: int = 0) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x), pass_idx=pass_idx)


class BenchBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_dim: int,
        *,
        use_v2c: bool = False,
        v2c_components: int = 32,
        v2c_max_passes: int = 16,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = BenchSelfAttention(
            d_model,
            n_heads,
            use_v2c=use_v2c,
            v2c_components=v2c_components,
            v2c_max_passes=v2c_max_passes,
        )
        self.norm2 = RMSNorm(d_model)
        self.mlp = BenchSwiGLU(
            d_model,
            ffn_dim,
            use_v2c=use_v2c,
            v2c_components=v2c_components,
            v2c_max_passes=v2c_max_passes,
        )

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask, pass_idx=pass_idx)
        x = x + self.mlp(self.norm2(x), pass_idx=pass_idx)
        return x


class SharedRecurrentCore(nn.Module):
    """Shared weight-tied Transformer stack reused across every recurrent visit."""

    def __init__(self, spec: BenchModelSpec) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                BenchBlock(
                    spec.d_model,
                    spec.n_heads,
                    spec.ffn_dim,
                    use_v2c=spec.use_v2c_dict,
                    v2c_components=spec.v2c_components,
                    v2c_max_passes=spec.v2c_max_passes,
                )
                for _ in range(spec.n_layers)
            ]
        )
        self.out_norm = RMSNorm(spec.d_model)

    def forward(
        self,
        h: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        pass_idx: int = 0,
    ) -> torch.Tensor:
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask, pass_idx=pass_idx)
        return self.out_norm(h)


class BaseBenchModel(nn.Module):
    """Common interface for TRM and LDT training benches."""

    def __init__(self, spec: BenchModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, spec.max_seq_len, spec.d_model) * 0.02)
        self.task_emb = nn.Embedding(spec.num_tasks, spec.d_model)
        self.input_norm = RMSNorm(spec.d_model)
        self.net = SharedRecurrentCore(spec)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def shared_core_weight_matrices(self) -> list[tuple[str, nn.Parameter]]:
        """Return the physical 2D weight matrices inside the shared recurrent core ``self.net``."""
        mats: list[tuple[str, nn.Parameter]] = []
        for name, param in self.net.named_parameters():
            if param.ndim == 2 and param.requires_grad and "weight" in name:
                mats.append((f"net.{name}", param))
        return mats

    def bpd_factor_sites(self) -> list[tuple[str, BPDFactorLinear]]:
        return [(name, mod) for name, mod in self.net.named_modules() if isinstance(mod, BPDFactorLinear)]

    def v2c_regularization(self) -> tuple[torch.Tensor, torch.Tensor]:
        sites = self.bpd_factor_sites()
        if not sites or not self.spec.use_v2c_dict:
            z = self.pos_emb.new_zeros(())
            return z, z
        gl = sum((m.v2c_group_lasso() for _, m in sites), self.pos_emb.new_zeros(())) / len(sites)
        coh = sum((m.v2c_coherence_penalty() for _, m in sites), self.pos_emb.new_zeros(())) / len(sites)
        return gl, coh

    @torch.no_grad()
    def apply_v2c_proximal_step_(self, threshold: float) -> dict[str, int]:
        counts: dict[str, int] = {}
        for name, mod in self.bpd_factor_sites():
            counts[name] = mod.proximal_group_shrink_(threshold)
        return counts

    def embed_problem(self, input_ids: torch.Tensor, task_ids: torch.Tensor | None = None) -> torch.Tensor:
        B, L = input_ids.shape
        x = self.token_emb(input_ids) + self.pos_emb[:, :L, :]
        if task_ids is not None:
            x = x + self.task_emb(task_ids).unsqueeze(1)
        return self.input_norm(x)


class TRMBenchModel(BaseBenchModel):
    """TRM Training Bench: faithful two-state ``(y, z)`` Tiny Recursive Model."""

    def __init__(self, spec: BenchModelSpec) -> None:
        super().__init__(spec)
        self.y_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        self._init_weights()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        capture_states: bool = False,
        intervention_fn: InterventionHook | None = None,
    ) -> BenchModelOutput:
        del constraint_mask  # Faithful TRM is pure neural (no symbolic constraint mask).
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        y = self.y_init.expand(B, L, self.spec.d_model).clone()
        z = self.z_init.expand(B, L, self.spec.d_model).clone()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles
        N = self.spec.n_inner

        logits_per_step: list[torch.Tensor] = []
        z_states: list[torch.Tensor] = []
        y_states: list[torch.Tensor] = []
        passes = 0

        for s in range(S):
            if self.spec.grad_schedule != "full_bptt" and s > 0:
                y = y.detach()
                z = z.detach()
            for _c in range(T):
                for _i in range(N):
                    z = self.net(x + y + z, attn_mask=attn_mask, pass_idx=s)
                    passes += 1
                if intervention_fn is not None:
                    z = intervention_fn(s, "z", z)
                y = self.net(y + z, attn_mask=attn_mask, pass_idx=s)
                passes += 1
                if intervention_fn is not None:
                    y = intervention_fn(s, "y", y)
            if capture_states:
                z_states.append(z)
                y_states.append(y)
            logits_per_step.append(self.lm_head(y))

        return BenchModelOutput(
            logits_per_step=logits_per_step,
            final_logits=logits_per_step[-1],
            final_z=z,
            final_y_or_a=y,
            z_states=z_states,
            y_or_a_states=y_states,
            recursive_forward_passes=passes,
        )


class LDTBenchModel(BaseBenchModel):
    """LDT Training Bench: Neural Lattice Deduction Transformer ``S_{t+1} = Pi(F_theta(S_t, X))``.

    Maintains:
    - ``a_s`` in ``(0, 1)^{B x L x V}``: explicit soft-lattice candidate-set state
    - ``z_s`` in ``R^{B x L x D}``: recurrent latent deduction workspace

    At each outer step ``s``:
    1. Latent workspace updates ``z <- f_theta(x + E_lat(a_s) + z)`` for ``n_inner`` steps.
    2. Deduction proposal head computes candidate elimination pressure ``delta_s`` + conflict logit.
    3. Differentiable monotone lattice membrane ``Pi_LDT`` prunes eliminated candidates in log-space
       while enforcing sound initial-lattice membership and non-empty normalization (no blank-0 target).
    4. Answer-refinement pass updates ``z`` with the refined lattice ``a_{s+1}`` so downstream
       passes observe their own lattice deductions!
    """

    def __init__(self, spec: BenchModelSpec) -> None:
        super().__init__(spec)
        self.z_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        self.lattice_emb = nn.Linear(spec.vocab_size, spec.d_model, bias=False)
        self.prune_head = nn.Linear(spec.d_model, spec.vocab_size, bias=True)
        self.gate_head = nn.Linear(spec.d_model, 1, bias=True)
        self.conflict_head = nn.Linear(spec.d_model, 1, bias=True)
        # Mild negative initial bias keeps monotone elimination modest at step 0
        self.prune_bias = nn.Parameter(torch.tensor(-1.5))
        self._init_weights()
        nn.init.zeros_(self.prune_head.bias)
        nn.init.zeros_(self.gate_head.bias)
        nn.init.zeros_(self.conflict_head.bias)

    def _init_lattice_log_probs(
        self,
        B: int,
        L: int,
        device: torch.device,
        dtype: torch.dtype,
        constraint_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        V = self.spec.vocab_size
        if self.spec.use_initial_lattice and constraint_mask is not None:
            any_ok = constraint_mask.any(dim=-1, keepdim=True)
            allowed = torch.where(any_ok, constraint_mask, torch.ones_like(constraint_mask, dtype=torch.bool))
        else:
            allowed = torch.ones((B, L, V), device=device, dtype=torch.bool)
        log_a0 = torch.full((B, L, V), -1e4, device=device, dtype=dtype)
        log_a0 = log_a0.masked_fill(allowed, 0.0)
        log_a0 = F.log_softmax(log_a0, dim=-1)
        return log_a0, allowed

    def _lattice_project(
        self,
        log_a: torch.Tensor,
        allowed: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply differentiable LDT lattice membrane ``Pi_LDT`` strictly inside ``allowed``.

        Modes:
        - ``gated_revision`` (default): damped evidence-gated belief revision in log-simplex
          space inside the sound initial lattice ``allowed``. Preserves hard soundness while
          overcoming the irreversible monotone over-pruning obstruction (LoopedTransformers
          trm-set-02 & our Sudoku 4x4 calibration).
        - ``monotone_soft``: irreversible non-negative candidate pruning ``log_a - softplus(delta)``.
        - ``identity_no_proj``: direct replacement control without recurrent lattice memory.
        """
        prune_logits = self.prune_head(z)
        if self.spec.lattice_mode == "identity_no_proj":
            raw = prune_logits.masked_fill(~allowed, -1e4)
            next_log_a = F.log_softmax(raw, dim=-1)
            return next_log_a, next_log_a.exp()

        if self.spec.lattice_mode == "monotone_soft":
            elim = F.softplus(prune_logits + self.prune_bias).clamp(max=6.0)
            raw = (log_a - elim).masked_fill(~allowed, -1e4)
            next_log_a = F.log_softmax(raw, dim=-1)
            return next_log_a, next_log_a.exp()

        # Default: gated_revision (sound, bounded, revisable lattice deduction membrane!)
        gate = torch.sigmoid(self.gate_head(z))  # [B, L, 1]
        damp = 1.0 - float(self.spec.lattice_damp)
        # Clamp prior log_a on allowed entries so log_a never drifts to -1e4 on allowed values
        safe_prior = log_a.clamp(min=-12.0)
        raw = (damp * safe_prior + gate * prune_logits).masked_fill(~allowed, -1e4)
        next_log_a = F.log_softmax(raw, dim=-1)
        return next_log_a, next_log_a.exp()

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        capture_states: bool = False,
        intervention_fn: InterventionHook | None = None,
    ) -> BenchModelOutput:
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        z = self.z_init.expand(B, L, self.spec.d_model).clone()
        log_a, allowed = self._init_lattice_log_probs(B, L, x.device, x.dtype, constraint_mask)
        a = log_a.exp()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles
        N = self.spec.n_inner

        logits_per_step: list[torch.Tensor] = []
        z_states: list[torch.Tensor] = []
        a_states: list[torch.Tensor] = []
        lattice_probs: list[torch.Tensor] = []
        conflicts: list[torch.Tensor] = []
        passes = 0

        for s in range(S):
            if self.spec.grad_schedule != "full_bptt" and s > 0:
                z = z.detach()
                log_a = log_a.detach()
                a = a.detach()
            for _c in range(T):
                a_emb = self.lattice_emb(a)
                for _i in range(N):
                    z = self.net(x + a_emb + z, attn_mask=attn_mask, pass_idx=s)
                    passes += 1
                if intervention_fn is not None:
                    z = intervention_fn(s, "z", z)

                # Explicit lattice deduction membrane projection Pi_LDT
                log_a, a = self._lattice_project(log_a, allowed, z)

                if intervention_fn is not None:
                    # Allow BPD interventions directly on the explicit lattice state channel `a`!
                    # Hook operates on log-lattice coordinates and re-projects onto sound simplex.
                    log_a_edit = intervention_fn(s, "a", log_a)
                    log_a = F.log_softmax(log_a_edit.masked_fill(~allowed, -1e4), dim=-1)
                    a = log_a.exp()

                # Post-projection feedback pass so latent workspace reads the newly tightened lattice
                # (matches TRM's outer y-pass count: N + 1 recursive core calls per cycle!)
                z = self.net(self.lattice_emb(a) + z, attn_mask=attn_mask, pass_idx=s)
                passes += 1

            conflict_logit = self.conflict_head(z.mean(dim=1)).squeeze(-1)
            # Combine explicit narrowed log-lattice with residual neural readout inside allowed lattice
            res_logits = self.lm_head(z).masked_fill(~allowed, -1e4)
            step_logits = log_a + self.spec.lattice_residual_mix * res_logits
            step_logits = step_logits.masked_fill(~allowed, -1e4)

            if capture_states:
                z_states.append(z)
                a_states.append(log_a)
            lattice_probs.append(a)
            conflicts.append(conflict_logit)
            logits_per_step.append(step_logits)

        return BenchModelOutput(
            logits_per_step=logits_per_step,
            final_logits=logits_per_step[-1],
            final_z=z,
            final_y_or_a=a,
            z_states=z_states,
            y_or_a_states=a_states,
            lattice_probs_per_step=lattice_probs,
            conflict_logits_per_step=conflicts,
            recursive_forward_passes=passes,
        )


def build_bench_model(spec: BenchModelSpec) -> BaseBenchModel:
    if spec.arch_family == "trm":
        return TRMBenchModel(spec)
    if spec.arch_family == "ldt":
        return LDTBenchModel(spec)
    raise ValueError(f"Unknown arch_family: {spec.arch_family}")
