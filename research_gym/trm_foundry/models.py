"""TRM-FOUNDRY-01 Architecture Laboratory.

Implements four explicitly labeled recurrent model families sharing one
unified sequence/grid interface and per-recursion instrumentation contract:

1. ``faithful_trm``: Two-state Tiny Recursive Model (Jolicoeur-Martineau 2025)
   with problem embedding ``x``, answer state ``y``, latent reasoning state ``z``,
   shared recursive Transformer block ``f_theta``, inner latent recurrence
   ``z <- f_theta(x + y + z)``, outer answer refinement ``y <- f_theta(y + z)``,
   deep supervision, explicit gradient-detachment schedules (``trm_1step_grad``,
   ``truncated_k``, ``full_bptt``), and optional learned halting head.
2. ``ldt_hybrid``: Faithful TRM augmented with a sound inter-pass LDT constraint
   projection operator (clamping certified domain constraints and exposing
   constraint masks without conflating projection with neural weights).
3. ``tied_transformer``: Single-state tied looped Transformer ``h <- f_theta(h + x)``
   matched in recursive network evaluations and parameter budget.
4. ``gru_recurrent``: Parameter-matched recurrent GRU sequence proxy baseline.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.trm_skill_gym.modules import feedback_weight

InterventionFn = Callable[[int, str, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    arch_family: str  # faithful_trm | ldt_hybrid | tied_transformer | gru_recurrent
    vocab_size: int = 64
    max_seq_len: int = 128
    num_tasks: int = 8
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ffn_dim: int = 352
    dropout: float = 0.0
    n_inner: int = 3
    t_cycles: int = 2
    supervision_steps: int = 4
    grad_schedule: str = "trm_1step_grad"  # trm_1step_grad | truncated_k | full_bptt
    grad_cycles: int = 1
    feedback_mode: str = "direct"  # direct | rlt | matched_damping
    split_answer_net: bool = False
    use_halting_head: bool = True
    target_param_budget: int | None = None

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
            "dropout": self.dropout,
            "n_inner": self.n_inner,
            "t_cycles": self.t_cycles,
            "supervision_steps": self.supervision_steps,
            "grad_schedule": self.grad_schedule,
            "grad_cycles": self.grad_cycles,
            "feedback_mode": self.feedback_mode,
            "split_answer_net": self.split_answer_net,
            "use_halting_head": self.use_halting_head,
            "target_param_budget": self.target_param_budget,
        }


@dataclass
class RecursionStepTrace:
    step_idx: int
    sup_step: int
    cycle_idx: int
    kind: str  # "z_update" | "y_update" | "h_update"
    logits: torch.Tensor | None = None
    halt_logit: torch.Tensor | None = None
    y_state: torch.Tensor | None = None
    z_state: torch.Tensor | None = None


@dataclass
class ForwardOutput:
    logits_per_step: list[torch.Tensor]  # length S, each [B, L, V]
    halt_logits_per_step: list[torch.Tensor]  # length S, each [B]
    final_logits: torch.Tensor  # [B, L, V]
    final_y: torch.Tensor  # [B, L, D]
    final_z: torch.Tensor  # [B, L, D]
    recursive_forward_passes: int
    traces: list[RecursionStepTrace] = field(default_factory=list)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(dtype=x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_up = nn.Linear(d_model, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = float(dropout)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, Dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        p = self.dropout if self.training else 0.0
        if attn_mask is not None:
            # attn_mask: [B, L] bool where True = valid
            mask_4d = attn_mask[:, None, None, :].to(dtype=torch.bool)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_4d, dropout_p=p)
        else:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=p)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.out_proj(out)


class TRMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout=dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, ffn_dim)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class SharedRecursiveNet(nn.Module):
    """Shared recursive Transformer core f_theta reused across all inner & outer updates."""

    def __init__(self, d_model: int, n_layers: int, n_heads: int, ffn_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [TRMBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_model)

    def forward(self, h: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        for block in self.blocks:
            h = block(h, attn_mask=attn_mask)
        return self.out_norm(h)


class BaseFoundryModel(nn.Module):
    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, spec.max_seq_len, spec.d_model) * 0.02)
        self.task_emb = nn.Embedding(spec.num_tasks, spec.d_model)
        self.input_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        self.halt_head = nn.Linear(2 * spec.d_model, 1) if spec.use_halting_head else None

    def count_trainable_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_total_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def embed_problem(self, input_ids: torch.Tensor, task_ids: torch.Tensor | None = None) -> torch.Tensor:
        B, L = input_ids.shape
        if L > self.spec.max_seq_len:
            raise ValueError(f"Sequence length {L} exceeds max_seq_len {self.spec.max_seq_len}")
        x = self.token_emb(input_ids) + self.pos_emb[:, :L, :]
        if task_ids is not None:
            x = x + self.task_emb(task_ids).unsqueeze(1)
        return self.input_norm(x)

    def _compute_halt(self, y: torch.Tensor, z: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        if self.halt_head is None:
            return torch.zeros(y.shape[0], device=y.device, dtype=y.dtype)
        if attn_mask is not None:
            m = attn_mask.unsqueeze(-1).to(dtype=y.dtype)
            denom = m.sum(dim=1).clamp_min(1.0)
            py = (y * m).sum(dim=1) / denom
            pz = (z * m).sum(dim=1) / denom
        else:
            py = y.mean(dim=1)
            pz = z.mean(dim=1)
        return self.halt_head(torch.cat([py, pz], dim=-1)).squeeze(-1)


class FaithfulTRM(BaseFoundryModel):
    """Faithful two-state Tiny Recursive Model (x, y, z) with shared recursive weights."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.net = SharedRecursiveNet(
            spec.d_model, spec.n_layers, spec.n_heads, spec.ffn_dim, dropout=spec.dropout
        )
        self.answer_net = (
            SharedRecursiveNet(spec.d_model, spec.n_layers, spec.n_heads, spec.ffn_dim, dropout=spec.dropout)
            if spec.split_answer_net
            else self.net
        )
        self.y_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        self.z_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _project_logits(
        self,
        logits: torch.Tensor,
        constraint_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return logits

    def _run_cycle(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None,
        n_inner: int,
        sup_step: int,
        cycle_idx: int,
        u_idx: int,
        total_answer_updates: int,
        global_step_counter: list[int],
        record_trace: bool,
        record_inner_traces: bool,
        capture_states: bool,
        traces: list[RecursionStepTrace],
        intervention_fn: InterventionFn | None,
        constraint_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        passes = 0
        for _ in range(n_inner):
            z = self.net(x + y + z, attn_mask=attn_mask)
            passes += 1
            step_id = global_step_counter[0]
            global_step_counter[0] += 1
            if intervention_fn is not None:
                z = intervention_fn(step_id, "z", z)
            if record_trace and record_inner_traces:
                traces.append(
                    RecursionStepTrace(
                        step_idx=step_id,
                        sup_step=sup_step,
                        cycle_idx=cycle_idx,
                        kind="z_update",
                        logits=self._project_logits(self.lm_head(y).detach(), constraint_mask),
                        halt_logit=self._compute_halt(y, z, attn_mask).detach(),
                        y_state=y.detach().clone() if capture_states else None,
                        z_state=z.detach().clone() if capture_states else None,
                    )
                )

        y_cand = self.answer_net(y + z, attn_mask=attn_mask)
        passes += 1
        eta = feedback_weight(
            self.spec.feedback_mode,
            min(u_idx, max(total_answer_updates - 1, 0)),
            max(total_answer_updates, 1),
        )
        y = y + eta * (y_cand - y) if eta != 1.0 else y_cand
        step_id = global_step_counter[0]
        global_step_counter[0] += 1
        if intervention_fn is not None:
            y = intervention_fn(step_id, "y", y)
        if record_trace:
            traces.append(
                RecursionStepTrace(
                    step_idx=step_id,
                    sup_step=sup_step,
                    cycle_idx=cycle_idx,
                    kind="y_update",
                    logits=self._project_logits(self.lm_head(y).detach(), constraint_mask),
                    halt_logit=self._compute_halt(y, z, attn_mask).detach(),
                    y_state=y.detach().clone() if capture_states else None,
                    z_state=z.detach().clone() if capture_states else None,
                )
            )
        return y, z, passes

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        t_cycles: int | None = None,
        n_inner: int | None = None,
        grad_schedule: str | None = None,
        record_trace: bool = False,
        record_inner_traces: bool = False,
        capture_states: bool = False,
        intervention_fn: InterventionFn | None = None,
    ) -> ForwardOutput:
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        y = self.y_init.expand(B, L, self.spec.d_model).clone()
        z = self.z_init.expand(B, L, self.spec.d_model).clone()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles if t_cycles is None else int(t_cycles)
        N = self.spec.n_inner if n_inner is None else int(n_inner)
        schedule = self.spec.grad_schedule if grad_schedule is None else grad_schedule
        total_answer_updates = S * T

        logits_per_step: list[torch.Tensor] = []
        halt_per_step: list[torch.Tensor] = []
        traces: list[RecursionStepTrace] = []
        counter = [0]
        total_passes = 0
        u_idx = 0

        for s in range(S):
            if schedule != "full_bptt" and s > 0:
                y = y.detach()
                z = z.detach()

            if schedule == "trm_1step_grad":
                grad_c = 1
            elif schedule == "truncated_k":
                grad_c = max(1, min(self.spec.grad_cycles, T))
            elif schedule == "full_bptt":
                grad_c = T
            else:
                raise ValueError(f"Unknown grad_schedule: {schedule!r}")

            free_c = max(0, T - grad_c)
            if free_c > 0 and torch.is_grad_enabled():
                with torch.no_grad():
                    for c in range(free_c):
                        y, z, p = self._run_cycle(
                            x, y, z,
                            attn_mask=attn_mask,
                            n_inner=N,
                            sup_step=s,
                            cycle_idx=c,
                            u_idx=u_idx,
                            total_answer_updates=total_answer_updates,
                            global_step_counter=counter,
                            record_trace=record_trace,
                            record_inner_traces=record_inner_traces,
                            capture_states=capture_states,
                            traces=traces,
                            intervention_fn=intervention_fn,
                            constraint_mask=constraint_mask,
                        )
                        total_passes += p
                        u_idx += 1
                y = y.detach()
                z = z.detach()
                start_c = free_c
            else:
                start_c = 0

            for c in range(start_c, T):
                y, z, p = self._run_cycle(
                    x, y, z,
                    attn_mask=attn_mask,
                    n_inner=N,
                    sup_step=s,
                    cycle_idx=c,
                    u_idx=u_idx,
                    total_answer_updates=total_answer_updates,
                    global_step_counter=counter,
                    record_trace=record_trace,
                    record_inner_traces=record_inner_traces,
                    capture_states=capture_states,
                    traces=traces,
                    intervention_fn=intervention_fn,
                    constraint_mask=constraint_mask,
                )
                total_passes += p
                u_idx += 1

            step_logits = self._project_logits(self.lm_head(y), constraint_mask)
            step_halt = self._compute_halt(y, z, attn_mask)
            logits_per_step.append(step_logits)
            halt_per_step.append(step_halt)

        return ForwardOutput(
            logits_per_step=logits_per_step,
            halt_logits_per_step=halt_per_step,
            final_logits=logits_per_step[-1],
            final_y=y,
            final_z=z,
            recursive_forward_passes=total_passes,
            traces=traces,
        )


class LDTHybridTRM(FaithfulTRM):
    """Faithful TRM with explicit sound LDT inter-pass constraint projection."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.cert_proj = nn.Linear(spec.vocab_size, spec.d_model, bias=False)
        nn.init.normal_(self.cert_proj.weight, mean=0.0, std=0.02)

    def _project_logits(
        self,
        logits: torch.Tensor,
        constraint_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if constraint_mask is None:
            return logits
        # constraint_mask: [B, L, V] bool where True = allowed by sound LDT constraints
        any_allowed = constraint_mask.any(dim=-1, keepdim=True)
        safe_mask = torch.where(any_allowed, constraint_mask, torch.ones_like(constraint_mask, dtype=torch.bool))
        return logits.masked_fill(~safe_mask, -1e4)

    def embed_problem(self, input_ids: torch.Tensor, task_ids: torch.Tensor | None = None) -> torch.Tensor:
        return super().embed_problem(input_ids, task_ids=task_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        t_cycles: int | None = None,
        n_inner: int | None = None,
        grad_schedule: str | None = None,
        record_trace: bool = False,
        record_inner_traces: bool = False,
        capture_states: bool = False,
        intervention_fn: InterventionFn | None = None,
    ) -> ForwardOutput:
        # Inject sound LDT domain-certificate features additively into x before recursion.
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        if constraint_mask is not None:
            x = x + self.cert_proj(constraint_mask.to(dtype=x.dtype))
        y = self.y_init.expand(B, L, self.spec.d_model).clone()
        z = self.z_init.expand(B, L, self.spec.d_model).clone()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles if t_cycles is None else int(t_cycles)
        N = self.spec.n_inner if n_inner is None else int(n_inner)
        schedule = self.spec.grad_schedule if grad_schedule is None else grad_schedule
        total_answer_updates = S * T

        logits_per_step: list[torch.Tensor] = []
        halt_per_step: list[torch.Tensor] = []
        traces: list[RecursionStepTrace] = []
        counter = [0]
        total_passes = 0
        u_idx = 0

        for s in range(S):
            if schedule != "full_bptt" and s > 0:
                y = y.detach()
                z = z.detach()
            grad_c = 1 if schedule == "trm_1step_grad" else (T if schedule == "full_bptt" else max(1, min(self.spec.grad_cycles, T)))
            free_c = max(0, T - grad_c)
            if free_c > 0 and torch.is_grad_enabled():
                with torch.no_grad():
                    for c in range(free_c):
                        y, z, p = self._run_cycle(
                            x, y, z, attn_mask=attn_mask, n_inner=N, sup_step=s, cycle_idx=c,
                            u_idx=u_idx, total_answer_updates=total_answer_updates,
                            global_step_counter=counter, record_trace=record_trace,
                            record_inner_traces=record_inner_traces, capture_states=capture_states,
                            traces=traces, intervention_fn=intervention_fn, constraint_mask=constraint_mask,
                        )
                        total_passes += p
                        u_idx += 1
                y, z = y.detach(), z.detach()
                start_c = free_c
            else:
                start_c = 0
            for c in range(start_c, T):
                y, z, p = self._run_cycle(
                    x, y, z, attn_mask=attn_mask, n_inner=N, sup_step=s, cycle_idx=c,
                    u_idx=u_idx, total_answer_updates=total_answer_updates,
                    global_step_counter=counter, record_trace=record_trace,
                    record_inner_traces=record_inner_traces, capture_states=capture_states,
                    traces=traces, intervention_fn=intervention_fn, constraint_mask=constraint_mask,
                )
                total_passes += p
                u_idx += 1
            logits_per_step.append(self._project_logits(self.lm_head(y), constraint_mask))
            halt_per_step.append(self._compute_halt(y, z, attn_mask))

        return ForwardOutput(
            logits_per_step=logits_per_step,
            halt_logits_per_step=halt_per_step,
            final_logits=logits_per_step[-1],
            final_y=y,
            final_z=z,
            recursive_forward_passes=total_passes,
            traces=traces,
        )


class TiedTransformerBaseline(BaseFoundryModel):
    """Single-state tied looped Transformer baseline (no y/z state separation)."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.net = SharedRecursiveNet(
            spec.d_model, spec.n_layers, spec.n_heads, spec.ffn_dim, dropout=spec.dropout
        )
        self.h_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        t_cycles: int | None = None,
        n_inner: int | None = None,
        grad_schedule: str | None = None,
        record_trace: bool = False,
        record_inner_traces: bool = False,
        capture_states: bool = False,
        intervention_fn: InterventionFn | None = None,
    ) -> ForwardOutput:
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        h = self.h_init.expand(B, L, self.spec.d_model).clone()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles if t_cycles is None else int(t_cycles)
        N = self.spec.n_inner if n_inner is None else int(n_inner)
        schedule = self.spec.grad_schedule if grad_schedule is None else grad_schedule
        steps_per_cycle = N + 1  # match total shared-net forward evaluations of TRM

        logits_per_step: list[torch.Tensor] = []
        halt_per_step: list[torch.Tensor] = []
        traces: list[RecursionStepTrace] = []
        step_id = 0
        total_passes = 0

        for s in range(S):
            if schedule != "full_bptt" and s > 0:
                h = h.detach()
            grad_c = 1 if schedule == "trm_1step_grad" else (T if schedule == "full_bptt" else max(1, min(self.spec.grad_cycles, T)))
            free_c = max(0, T - grad_c)
            for c in range(T):
                no_grad = c < free_c and torch.is_grad_enabled()
                ctx = torch.no_grad() if no_grad else torch.enable_grad()
                with ctx:
                    for j in range(steps_per_cycle):
                        h = self.net(h + x, attn_mask=attn_mask)
                        total_passes += 1
                        if intervention_fn is not None:
                            h = intervention_fn(step_id, "y", h)
                        if record_trace and (record_inner_traces or j == steps_per_cycle - 1):
                            traces.append(
                                RecursionStepTrace(
                                    step_idx=step_id,
                                    sup_step=s,
                                    cycle_idx=c,
                                    kind="h_update",
                                    logits=self.lm_head(h).detach(),
                                    halt_logit=self._compute_halt(h, h, attn_mask).detach(),
                                    y_state=h.detach().clone() if capture_states else None,
                                    z_state=h.detach().clone() if capture_states else None,
                                )
                            )
                        step_id += 1
                if no_grad and c == free_c - 1:
                    h = h.detach()
            logits_per_step.append(self.lm_head(h))
            halt_per_step.append(self._compute_halt(h, h, attn_mask))

        return ForwardOutput(
            logits_per_step=logits_per_step,
            halt_logits_per_step=halt_per_step,
            final_logits=logits_per_step[-1],
            final_y=h,
            final_z=h,
            recursive_forward_passes=total_passes,
            traces=traces,
        )


class GRURecurrentBaseline(BaseFoundryModel):
    """Parameter-matched recurrent GRU + token self-attention baseline."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        self.mixer = SelfAttention(spec.d_model, spec.n_heads, dropout=spec.dropout)
        self.mixer_norm = RMSNorm(spec.d_model)
        self.gru_cell = nn.GRUCell(spec.d_model, spec.d_model)
        self.post_mlp = SwiGLU(spec.d_model, spec.ffn_dim)
        self.post_norm = RMSNorm(spec.d_model)
        self.h_init = nn.Parameter(torch.randn(1, 1, spec.d_model) * 0.02)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        t_cycles: int | None = None,
        n_inner: int | None = None,
        grad_schedule: str | None = None,
        record_trace: bool = False,
        record_inner_traces: bool = False,
        capture_states: bool = False,
        intervention_fn: InterventionFn | None = None,
    ) -> ForwardOutput:
        B, L = input_ids.shape
        x = self.embed_problem(input_ids, task_ids=task_ids)
        h = self.h_init.expand(B, L, self.spec.d_model).clone()

        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        T = self.spec.t_cycles if t_cycles is None else int(t_cycles)
        N = self.spec.n_inner if n_inner is None else int(n_inner)
        schedule = self.spec.grad_schedule if grad_schedule is None else grad_schedule
        steps_per_cycle = N + 1

        logits_per_step: list[torch.Tensor] = []
        halt_per_step: list[torch.Tensor] = []
        traces: list[RecursionStepTrace] = []
        step_id = 0
        total_passes = 0

        for s in range(S):
            if schedule != "full_bptt" and s > 0:
                h = h.detach()
            grad_c = 1 if schedule == "trm_1step_grad" else (T if schedule == "full_bptt" else max(1, min(self.spec.grad_cycles, T)))
            free_c = max(0, T - grad_c)
            for c in range(T):
                no_grad = c < free_c and torch.is_grad_enabled()
                ctx = torch.no_grad() if no_grad else torch.enable_grad()
                with ctx:
                    for j in range(steps_per_cycle):
                        mixed = x + self.mixer(self.mixer_norm(h + x), attn_mask=attn_mask)
                        h_next = self.gru_cell(mixed.reshape(B * L, -1), h.reshape(B * L, -1)).view(B, L, -1)
                        h = h_next + self.post_mlp(self.post_norm(h_next))
                        total_passes += 1
                        if intervention_fn is not None:
                            h = intervention_fn(step_id, "y", h)
                        if record_trace and (record_inner_traces or j == steps_per_cycle - 1):
                            traces.append(
                                RecursionStepTrace(
                                    step_idx=step_id,
                                    sup_step=s,
                                    cycle_idx=c,
                                    kind="h_update",
                                    logits=self.lm_head(h).detach(),
                                    halt_logit=self._compute_halt(h, h, attn_mask).detach(),
                                    y_state=h.detach().clone() if capture_states else None,
                                    z_state=h.detach().clone() if capture_states else None,
                                )
                            )
                        step_id += 1
                if no_grad and c == free_c - 1:
                    h = h.detach()
            logits_per_step.append(self.lm_head(h))
            halt_per_step.append(self._compute_halt(h, h, attn_mask))

        return ForwardOutput(
            logits_per_step=logits_per_step,
            halt_logits_per_step=halt_per_step,
            final_logits=logits_per_step[-1],
            final_y=h,
            final_z=h,
            recursive_forward_passes=total_passes,
            traces=traces,
        )


def build_model(spec: ModelSpec) -> BaseFoundryModel:
    if spec.arch_family == "faithful_trm":
        return FaithfulTRM(spec)
    if spec.arch_family == "ldt_hybrid":
        return LDTHybridTRM(spec)
    if spec.arch_family == "tied_transformer":
        return TiedTransformerBaseline(spec)
    if spec.arch_family == "gru_recurrent":
        return GRURecurrentBaseline(spec)
    raise ValueError(f"Unknown arch_family: {spec.arch_family!r}")
