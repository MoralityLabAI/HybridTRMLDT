"""Function-Preserving SwiGLU Width Growth (Full-Plasticity & Frozen-Core),
Lossless Dense Merge, Exact Cold/Amortized FLOP Billing, and Explicit AIR KL Loss.

Builds directly on:
  - PR #88 (`DENDRITE-TRM-01`, `4a7ac0b8`): Net2WiderNet SwiGLU width growth + exact FLOP/MDL accounting
  - PR #87 (`DARBOUX-BLC-02`, `3c382b37`): Explicit anti-interference & base-retention training (AIR)

Key mathematical invariant (Frozen-Core Parallel SwiGLU Width Extension):
  For any x in R^{... x d},
    W_down_old (SiLU(W_gate_old x) * W_up_old x) + W_down_new (SiLU(W_gate_new x) * W_up_new x)
    == [W_down_old, W_down_new] (SiLU([W_gate_old; W_gate_new] x) * [W_up_old; W_up_new] x).
  Separating `base_mlp` (frozen, omitted from AdamW param groups -> exact 0.0 bit drift even under
  decoupled weight decay!) and `new_mlp` (zero-init `w_down` -> exact 0.0 output drift at step 0)
  allows exact lossless merging back into a single dense `CompactSwiGLU(d, f_old + f_add)` before
  inference so deployment incurs zero wrapper latency overhead.
"""

from __future__ import annotations

import copy
import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.dendrite_trm.accounting import _projection_flops_split
from research_gym.dendrite_trm.dendritic_modules import (
    LoRALinear,
    expand_trm_width_function_preserving,
    verify_shared_recursive_weights,
)
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    CompactSwiGLU,
    CompactTRMSpec,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    HELD_OUT_OOD_STRUCTURE,
    SUPERVISED_POSITIONS,
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    TRAIN_BASE_STRUCTURES,
)

# 8 Distinct Stagecraft Specialist Domains (exact parity with PR #87 DARBOUX-BLC-02)
SPECIALIST_SPECS: list[dict[str, Any]] = [
    {"id": "spec_k4_ood", "desc": "OOD K=4 4-Take Domain Expansion", "structures": TRAIN_BASE_STRUCTURES, "widths": (1, 2, 3), "modes": ("unique", "unsat"), "K": 4, "kind_filter": None},
    {"id": "spec_automaton_ood", "desc": "OOD Topology automaton_promptbook", "structures": (HELD_OUT_OOD_STRUCTURE,), "widths": (1, 2, 3, 4), "modes": ("unique", "unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_w2_nav", "desc": "W2 Treewidth Navigation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2,), "modes": ("unique", "multi", "unsat"), "K": 3, "kind_filter": None},
    {"id": "spec_w4_hard", "desc": "W4 High-Treewidth Hard Navigation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (4,), "modes": ("unique", "multi", "unsat"), "K": 3, "kind_filter": None},
    {"id": "spec_jacobean", "desc": "jacobean_alchemist Topology", "structures": ("jacobean_alchemist",), "widths": (1, 2, 3, 4), "modes": ("unique", "unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_repair_unsat", "desc": "Counterfactual Repair-UNSAT Refutation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (1, 2, 3, 4), "modes": ("repair_unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_assign_mrv", "desc": "ASSIGN MRV Branching Precision", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2, 3), "modes": ("unique", "multi"), "K": 3, "kind_filter": "ASSIGN"},
    {"id": "spec_decide_unsat", "desc": "Early DECIDE_UNSAT Certification", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2, 3, 4), "modes": ("unsat", "repair_unsat"), "K": 3, "kind_filter": "DECIDE_UNSAT"},
]

LORA_TARGET_PATHS: tuple[str, ...] = (
    "net.blocks.0.attn.qkv",
    "net.blocks.0.attn.out_proj",
    "net.blocks.0.mlp.w_gate",
    "net.blocks.0.mlp.w_up",
    "net.blocks.0.mlp.w_down",
    "net.blocks.1.attn.qkv",
    "net.blocks.1.attn.out_proj",
    "net.blocks.1.mlp.w_gate",
    "net.blocks.1.mlp.w_up",
    "net.blocks.1.mlp.w_down",
)


def _get_module_by_path(model: nn.Module, path: str) -> nn.Linear:
    cur: Any = model
    for part in path.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    assert isinstance(cur, nn.Linear), f"Expected nn.Linear at {path}, got {type(cur)}"
    return cur


def hash_model_weights_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class LoRAWeightAdapter(nn.Module):
    """Factored rank-r LoRA (Delta W = scale * B @ A) over all 10 linear layers of model.net."""

    def __init__(self, model: CompactFaithfulTRM, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        g = torch.Generator().manual_seed(seed)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for path in LORA_TARGET_PATHS:
            lin = _get_module_by_path(model, path)
            out_f, in_f = lin.weight.shape
            key = path.replace(".", "__")
            self.A[key] = nn.Parameter(
                torch.randn((self.rank, in_f), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
            )
            self.B[key] = nn.Parameter(torch.zeros((out_f, self.rank), dtype=torch.float32))

    def export_factors(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
        return {
            path: (
                self.B[path.replace(".", "__")].detach().cpu().clone(),
                self.A[path.replace(".", "__")].detach().cpu().clone(),
                self.scale,
            )
            for path in LORA_TARGET_PATHS
        }


class ActiveLoRAContext:
    """Temporarily hooks a factored LoRA adapter or delta dict onto frozen `model` (zero mutation)."""

    def __init__(self, model: CompactFaithfulTRM, delta_fn: dict[str, torch.Tensor] | LoRAWeightAdapter | None) -> None:
        self.model = model
        self.delta_fn = delta_fn
        self._handles: list[Any] = []

    def __enter__(self) -> CompactFaithfulTRM:
        if self.delta_fn is None:
            return self.model
        for path in LORA_TARGET_PATHS:
            lin = _get_module_by_path(self.model, path)
            key = path.replace(".", "__")

            def _make_hook(p: str, k: str):
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                    x = inp[0]
                    if isinstance(self.delta_fn, LoRAWeightAdapter):
                        return out + self.delta_fn.scale * F.linear(F.linear(x, self.delta_fn.A[k]), self.delta_fn.B[k])
                    return out + F.linear(x, self.delta_fn[p])
                return _hook

            self._handles.append(lin.register_forward_hook(_make_hook(path, key)))
        return self.model

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def blend_adapter_deltas(
    factors_a: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    factors_b: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    *,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for path in LORA_TARGET_PATHS:
        Ba, Aa, sa = factors_a[path]
        Bb, Ab, sb = factors_b[path]
        out[path] = (w_a * sa) * (Ba @ Aa) + (w_b * sb) * (Bb @ Ab)
    return out


class ParallelSwiGLUExtension(nn.Module):
    """Frozen base CompactSwiGLU + zero-down-init trainable parallel SwiGLU neurons.

    Mathematically identical to concatenating `[old, new]` along the hidden dimension,
    while preventing AdamW decoupled weight decay from mutating frozen base rows and
    allowing exact lossless merging into a single dense `CompactSwiGLU` for inference.
    """

    def __init__(
        self,
        base_mlp: CompactSwiGLU,
        extra_ffn: int,
        *,
        init_std: float = 0.02,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base_mlp, CompactSwiGLU):
            raise TypeError(f"Expected CompactSwiGLU, got {type(base_mlp)}")
        self.d_model = int(base_mlp.d_model)
        self.base_ffn_dim = int(base_mlp.ffn_dim)
        self.extra_ffn_dim = int(extra_ffn)
        self.ffn_dim = self.base_ffn_dim + self.extra_ffn_dim

        self.base_mlp = base_mlp
        for p in self.base_mlp.parameters():
            p.requires_grad_(False)

        device = base_mlp.w_gate.weight.device
        dtype = base_mlp.w_gate.weight.dtype
        self.new_mlp = CompactSwiGLU(self.d_model, self.extra_ffn_dim).to(device=device, dtype=dtype)
        with torch.no_grad():
            if generator is not None:
                self.new_mlp.w_gate.weight.copy_(
                    torch.randn((self.extra_ffn_dim, self.d_model), generator=generator, dtype=dtype) * init_std
                )
                self.new_mlp.w_up.weight.copy_(
                    torch.randn((self.extra_ffn_dim, self.d_model), generator=generator, dtype=dtype) * init_std
                )
            else:
                nn.init.normal_(self.new_mlp.w_gate.weight, mean=0.0, std=init_std)
                nn.init.normal_(self.new_mlp.w_up.weight, mean=0.0, std=init_std)
            self.new_mlp.w_down.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_mlp(x) + self.new_mlp(x)

    def extension_param_count(self) -> int:
        return int(sum(p.numel() for p in self.new_mlp.parameters()))


def wrap_trm_with_frozen_core_width(
    base_model: CompactFaithfulTRM,
    *,
    extra_ffn_per_layer: int = 98,
    init_std: float = 0.02,
    seed: int = 0,
) -> CompactFaithfulTRM:
    """Freeze all base weights (`0.0` drift guaranteed) and attach trainable parallel SwiGLU neurons."""
    model = copy.deepcopy(base_model)
    model.answer_net = model.net
    for p in model.parameters():
        p.requires_grad_(False)

    gen = torch.Generator().manual_seed(int(seed) + 47001)
    for blk in model.net.blocks:
        blk.mlp = ParallelSwiGLUExtension(
            blk.mlp,
            extra_ffn=extra_ffn_per_layer,
            init_std=init_std,
            generator=gen,
        )

    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


@torch.no_grad()
def merge_parallel_swiglu_extension_to_dense(model: CompactFaithfulTRM) -> CompactFaithfulTRM:
    """Losslessly merge every `ParallelSwiGLUExtension` back into a standard dense `CompactFaithfulTRM`.

    Zero wrapper latency overhead at inference; preserves exact mathematical equivalence.
    """
    verify_shared_recursive_weights(model)
    has_ext = any(isinstance(blk.mlp, ParallelSwiGLUExtension) for blk in model.net.blocks)
    if not has_ext:
        return model

    b_spec = model.spec
    new_ffn = tuple(
        int(blk.mlp.ffn_dim) if isinstance(blk.mlp, ParallelSwiGLUExtension) else int(b_spec.ffn_dims_per_layer[l])
        for l, blk in enumerate(model.net.blocks)
    )
    new_spec_dict = b_spec.to_dict()
    new_spec_dict["name"] = f"{b_spec.name}_merged_width"
    new_spec_dict["ffn_dims_per_layer"] = list(new_ffn)
    merged = CompactFaithfulTRM(CompactTRMSpec.from_dict(new_spec_dict))

    device = model.token_emb.weight.device
    dtype = model.token_emb.weight.dtype
    merged = merged.to(device=device, dtype=dtype)

    merged.token_emb.weight.copy_(model.token_emb.weight)
    merged.pos_emb.copy_(model.pos_emb)
    merged.task_emb.weight.copy_(model.task_emb.weight)
    merged.input_norm.weight.copy_(model.input_norm.weight)
    merged.lm_head.weight.copy_(model.lm_head.weight)
    if merged.halt_head is not None and model.halt_head is not None:
        merged.halt_head.weight.copy_(model.halt_head.weight)
        merged.halt_head.bias.copy_(model.halt_head.bias)
    merged.y_init.copy_(model.y_init)
    merged.z_init.copy_(model.z_init)
    merged.net.out_norm.weight.copy_(model.net.out_norm.weight)

    for s_blk, d_blk in zip(model.net.blocks, merged.net.blocks):
        d_blk.norm1.weight.copy_(s_blk.norm1.weight)
        d_blk.attn.qkv.weight.copy_(s_blk.attn.qkv.weight)
        d_blk.attn.out_proj.weight.copy_(s_blk.attn.out_proj.weight)
        d_blk.norm2.weight.copy_(s_blk.norm2.weight)
        if isinstance(s_blk.mlp, ParallelSwiGLUExtension):
            f_old = s_blk.mlp.base_ffn_dim
            d_blk.mlp.w_gate.weight[:f_old, :].copy_(s_blk.mlp.base_mlp.w_gate.weight)
            d_blk.mlp.w_gate.weight[f_old:, :].copy_(s_blk.mlp.new_mlp.w_gate.weight)
            d_blk.mlp.w_up.weight[:f_old, :].copy_(s_blk.mlp.base_mlp.w_up.weight)
            d_blk.mlp.w_up.weight[f_old:, :].copy_(s_blk.mlp.new_mlp.w_up.weight)
            d_blk.mlp.w_down.weight[:, :f_old].copy_(s_blk.mlp.base_mlp.w_down.weight)
            d_blk.mlp.w_down.weight[:, f_old:].copy_(s_blk.mlp.new_mlp.w_down.weight)
        else:
            d_blk.mlp.w_gate.weight.copy_(s_blk.mlp.w_gate.weight)
            d_blk.mlp.w_up.weight.copy_(s_blk.mlp.w_up.weight)
            d_blk.mlp.w_down.weight.copy_(s_blk.mlp.w_down.weight)

    merged.answer_net = merged.net
    verify_shared_recursive_weights(merged)
    return merged


def count_width_air_parameters(model: CompactFaithfulTRM) -> dict[str, Any]:
    """Deduplicated parameter inventory supporting dense width growth, ParallelSwiGLUExtension, and LoRA."""
    verify_shared_recursive_weights(model)
    unique_total = 0
    trainable_total = 0
    frozen_total = 0
    lora_params = 0
    width_ext_params = 0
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
    for _, m in model.named_modules():
        mid = id(m)
        if mid in seen_m:
            continue
        seen_m.add(mid)
        if isinstance(m, LoRALinear):
            lora_params += m.adapter_param_count()
        elif isinstance(m, ParallelSwiGLUExtension):
            width_ext_params += m.extension_param_count()

    return {
        "unique_params": unique_total,
        "trainable_params": trainable_total,
        "frozen_params": frozen_total,
        "lora_params": lora_params,
        "width_extension_params": width_ext_params,
        "supervision_steps": int(model.spec.supervision_steps),
        "recursive_passes_per_forward": int(
            model.spec.supervision_steps * model.spec.t_cycles * (model.spec.n_inner + 1)
        ),
        "shared_weights_verified": True,
    }


def estimate_width_air_forward_flops(
    model: CompactFaithfulTRM,
    batch_size: int,
    seq_len: int = 54,
    *,
    supervision_steps: int | None = None,
) -> dict[str, int]:
    """Exact forward FLOP accounting supporting CompactSwiGLU, ParallelSwiGLUExtension, and LoRALinear."""
    spec = model.spec
    B = int(batch_size)
    L = int(seq_len)
    tokens = B * L
    d = int(spec.d_model)
    S = int(spec.supervision_steps if supervision_steps is None else supervision_steps)
    T = int(spec.t_cycles)
    N = int(spec.n_inner)
    n_passes = S * T * (N + 1)

    embed_flops = tokens * (3 * d + 4 * d)
    lm_head_flops = S * (2 * tokens * d * spec.vocab_size)
    halt_flops = S * (2 * B * (2 * d) * 1 + 2 * tokens * d) if model.halt_head is not None else 0
    non_rec_flops = embed_flops + lm_head_flops + halt_flops

    base_pass_flops = 0
    extra_pass_flops = 0
    for l, blk in enumerate(model.net.blocks):
        H = int(spec.n_heads_per_layer[l])
        hd = int(spec.head_dim)
        inner = H * hd

        base_pass_flops += 2 * (4 * tokens * d)
        base_pass_flops += 2 * tokens * d * (3 * inner)
        base_pass_flops += 4 * B * H * L * L * hd + 5 * B * H * L * L
        mf, ef, _, _ = _projection_flops_split(blk.attn.out_proj, tokens)
        base_pass_flops += mf
        extra_pass_flops += ef
        base_pass_flops += 2 * tokens * d

        if isinstance(blk.mlp, ParallelSwiGLUExtension):
            f_base = blk.mlp.base_ffn_dim
            f_ext = blk.mlp.extra_ffn_dim
            base_pass_flops += 6 * tokens * d * f_base + 5 * tokens * f_base
            extra_pass_flops += 6 * tokens * d * f_ext + 5 * tokens * f_ext + tokens * d
        else:
            f_dim = int(spec.ffn_dims_per_layer[l])
            base_pass_flops += 4 * tokens * d * f_dim + 5 * tokens * f_dim
            mf2, ef2, _, _ = _projection_flops_split(blk.mlp.w_down, tokens)
            base_pass_flops += mf2
            extra_pass_flops += ef2

    base_pass_flops += 4 * tokens * d + 2 * tokens * d
    total_base = non_rec_flops + n_passes * base_pass_flops
    total_extra = n_passes * extra_pass_flops
    return {
        "forward_total_flops": int(total_base + total_extra),
        "forward_base_flops": int(total_base),
        "forward_extension_or_lora_flops": int(total_extra),
        "recursive_passes": int(n_passes),
        "per_pass_base_flops": int(base_pass_flops),
        "per_pass_extra_flops": int(extra_pass_flops),
    }


def estimate_width_air_train_step_flops(
    model: CompactFaithfulTRM,
    batch_size: int,
    seq_len: int = 54,
    *,
    supervision_steps: int | None = None,
) -> dict[str, int]:
    """Exact forward + backward + AdamW FLOPs distinguishing frozen (1x bwd) vs trainable (2x bwd)."""
    fwd = estimate_width_air_forward_flops(model, batch_size, seq_len, supervision_steps=supervision_steps)
    spec = model.spec
    B = int(batch_size)
    L = int(seq_len)
    tokens = B * L
    d = int(spec.d_model)
    S = int(spec.supervision_steps if supervision_steps is None else supervision_steps)
    n_passes = fwd["recursive_passes"]

    base_qkv_trainable = any(blk.attn.qkv.weight.requires_grad for blk in model.net.blocks)
    lm_head_trainable = bool(model.lm_head.weight.requires_grad)

    lm_fwd = S * (2 * tokens * d * spec.vocab_size)
    lm_bwd = (2 if lm_head_trainable else 1) * lm_fwd
    other_non_rec_bwd = 2 * (fwd["forward_base_flops"] - n_passes * fwd["per_pass_base_flops"] - lm_fwd)

    bwd_pass_base = 0
    bwd_pass_extra = 0
    for l, blk in enumerate(model.net.blocks):
        H = int(spec.n_heads_per_layer[l])
        hd = int(spec.head_dim)
        inner = H * hd

        qkv_f = 2 * tokens * d * (3 * inner)
        bwd_pass_base += (2 if blk.attn.qkv.weight.requires_grad else 1) * qkv_f
        attn_f = 4 * B * H * L * L * hd + 5 * B * H * L * L
        bwd_pass_base += 2 * attn_f
        mf, ef, m_tr, e_tr = _projection_flops_split(blk.attn.out_proj, tokens)
        bwd_pass_base += (2 if m_tr else 1) * mf
        bwd_pass_extra += (2 if e_tr else 1) * ef

        if isinstance(blk.mlp, ParallelSwiGLUExtension):
            f_base = blk.mlp.base_ffn_dim
            f_ext = blk.mlp.extra_ffn_dim
            base_tr = any(p.requires_grad for p in blk.mlp.base_mlp.parameters())
            ext_tr = any(p.requires_grad for p in blk.mlp.new_mlp.parameters())
            bwd_pass_base += (2 if base_tr else 1) * (6 * tokens * d * f_base) + 2 * (5 * tokens * f_base)
            bwd_pass_extra += (2 if ext_tr else 1) * (6 * tokens * d * f_ext) + 2 * (5 * tokens * f_ext) + 2 * tokens * d
        else:
            f_dim = int(spec.ffn_dims_per_layer[l])
            mlp_up_f = 4 * tokens * d * f_dim
            mlp_up_tr = bool(blk.mlp.w_gate.weight.requires_grad or blk.mlp.w_up.weight.requires_grad)
            bwd_pass_base += (2 if mlp_up_tr else 1) * mlp_up_f + 2 * (5 * tokens * f_dim)
            mf2, ef2, m_tr2, e_tr2 = _projection_flops_split(blk.mlp.w_down, tokens)
            bwd_pass_base += (2 if m_tr2 else 1) * mf2
            bwd_pass_extra += (2 if e_tr2 else 1) * ef2

        bwd_pass_base += 2 * (10 * tokens * d)

    bwd_pass_base += 2 * (6 * tokens * d)
    bwd_total = int(lm_bwd + other_non_rec_bwd + n_passes * (bwd_pass_base + bwd_pass_extra))

    n_trainable = count_width_air_parameters(model)["trainable_params"]
    opt_flops = int(10 * n_trainable)
    return {
        "train_step_total_flops": int(fwd["forward_total_flops"] + bwd_total + opt_flops),
        "forward_flops": int(fwd["forward_total_flops"]),
        "backward_flops": int(bwd_total),
        "optimizer_flops": int(opt_flops),
        "base_core_trainable": bool(base_qkv_trainable),
    }


@dataclass
class WidthAIRBudgetLedger:
    """Strict cold-cost FLOP & wall-time ledger billing ALL training + teacher logit precompute."""

    budget_flops: int
    train_flops: int = 0
    teacher_precompute_flops: int = 0
    diagnostic_logging_flops: int = 0
    train_steps: int = 0
    train_wall_s: float = 0.0
    teacher_precompute_wall_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_billed_flops(self) -> int:
        return int(self.train_flops + self.teacher_precompute_flops)

    @property
    def total_billed_wall_s(self) -> float:
        return float(self.train_wall_s + self.teacher_precompute_wall_s)

    def can_afford(self, flops: int) -> bool:
        return (self.total_billed_flops + int(flops)) <= self.budget_flops

    def charge_teacher_precompute(self, flops: int, wall_s: float, *, note: str = "") -> None:
        self.teacher_precompute_flops += int(flops)
        self.teacher_precompute_wall_s += float(wall_s)
        self.events.append(
            {
                "kind": "teacher_precompute",
                "flops": int(flops),
                "wall_s": round(float(wall_s), 4),
                "note": note,
            }
        )

    def charge_train_step(self, flops: int, wall_s: float) -> None:
        self.train_flops += int(flops)
        self.train_wall_s += float(wall_s)
        self.train_steps += 1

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
            "train_tflops": round(self.train_flops / 1e12, 5),
            "teacher_precompute_flops": int(self.teacher_precompute_flops),
            "teacher_precompute_tflops": round(self.teacher_precompute_flops / 1e12, 5),
            "diagnostic_logging_flops_excluded_from_budget": int(self.diagnostic_logging_flops),
            "train_steps": int(self.train_steps),
            "train_wall_s": round(self.train_wall_s, 3),
            "teacher_precompute_wall_s": round(self.teacher_precompute_wall_s, 3),
            "total_billed_wall_s": round(self.total_billed_wall_s, 3),
            "events": self.events,
        }


def compute_air_kl_loss(
    student_final_logits: torch.Tensor,
    teacher_sup_logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    action_weight: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute bounded, numerically stable AIR KL anchor loss on retention or specialist slices.

    Parameters
    ----------
    student_final_logits : Tensor[B_sub, SEQ_LEN, VOCAB_SIZE]
        Student final-visit logits for the anchored slice.
    teacher_sup_logits : Tensor[B_sub, 26, VOCAB_SIZE]
        Pre-cached teacher logits at `SUPERVISED_POSITIONS` (slot 0 is action position 0).
    """
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long, device=student_final_logits.device)
    s_sup = student_final_logits[:, pos_idx, :].float()  # [B_sub, 26, V]
    t_sup = teacher_sup_logits.to(device=student_final_logits.device, dtype=torch.float32)

    inv_t = 1.0 / float(temperature)
    # 1. Primary action distribution KL (27 discrete Stagecraft actions at slot 0)
    s_act = s_sup[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1] * inv_t
    t_act = t_sup[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1] * inv_t
    p_t_act = F.softmax(t_act, dim=-1)
    kl_act = F.kl_div(F.log_softmax(s_act, dim=-1), p_t_act, reduction="batchmean") * (temperature * temperature)

    # 2. Full 26-slot supervised transition distribution KL (averaged per slot so scale is O(1))
    s_flat = (s_sup * inv_t).reshape(-1, s_sup.shape[-1])
    t_flat = (t_sup * inv_t).reshape(-1, t_sup.shape[-1])
    p_t_all = F.softmax(t_flat, dim=-1)
    kl_26 = F.kl_div(F.log_softmax(s_flat, dim=-1), p_t_all, reduction="batchmean") * (temperature * temperature)

    kl_total = float(action_weight) * kl_act + (1.0 - float(action_weight)) * kl_26
    return kl_total, {
        "kl_act": float(kl_act.detach().item()),
        "kl_26slot": float(kl_26.detach().item()),
        "kl_total": float(kl_total.detach().item()),
    }
