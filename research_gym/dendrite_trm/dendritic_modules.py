"""Clean-Room Apache-2.0 Open Dendritic & Matched-Budget Control Modules for CompactFaithfulTRM.

Architecture Mapping (PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e, Apache-2.0):
  - `PAINeuronModule.forward` + `PAIDendriteModule.forward` (with perforated_backpropagation=False):
      For a wrapped linear layer f_main(x) in R^{... x d_out} with k active dendritic branches:
        u_c(x)   = U_c (V_c x) + b_c                         (bottleneck dendritic branch c)
        tilde_u_c = u_c(x) + sum_{j=0}^{c-1} gamma_{c,j} * a_j  (dendrite-to-dendrite cascade)
        a_c       = phi(tilde_u_c)                           (nonlinear dendritic activation, default sigmoid)
        y         = f_main(x) + sum_{c=0}^{k-1} beta_c * a_c (per-output-neuron dendritic readout)
  - Exact Function Preservation at Growth:
      V_c, U_c ~ N(0, init_std^2) with init_std = 0.01 (PAI candidate_weight_initialization_multiplier),
      b_c = 0, gamma_{c,j} = 0, beta_c = 0 => y_after(x) == y_before(x) to exact 0.0 float error.
  - Shared Weights Across Recurrent Visits:
      Modules attach directly inside `model.net.blocks[l]` while preserving `model.answer_net is model.net`,
      so base weights and dendritic parameters are strictly weight-tied across all recurrent visits.
  - Ordinary Backpropagation ONLY:
      Zero PerforatedBP hooks, zero residual-correlation auxiliary loss, zero proprietary imports.
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM, CompactTRMSpec


def _get_activation(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    if name == "sigmoid":
        return torch.sigmoid
    if name == "tanh":
        return torch.tanh
    if name == "silu":
        return F.silu
    raise ValueError(f"Unsupported dendritic activation: {name!r}")


class DendriteBranch(nn.Module):
    """Single factorized nonlinear dendritic branch mapping R^{d_in} -> R^{d_out}."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int,
        *,
        init_std: float = 0.01,
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.down = nn.Linear(self.in_features, self.rank, bias=False)
        self.up = nn.Linear(self.rank, self.out_features, bias=True)
        with torch.no_grad():
            if generator is not None:
                self.down.weight.copy_(
                    torch.randn(self.down.weight.shape, generator=generator, dtype=self.down.weight.dtype)
                    * init_std
                )
                self.up.weight.copy_(
                    torch.randn(self.up.weight.shape, generator=generator, dtype=self.up.weight.dtype)
                    * init_std
                )
            else:
                nn.init.normal_(self.down.weight, mean=0.0, std=init_std)
                nn.init.normal_(self.up.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class OpenDendriticLinear(nn.Module):
    """Apache-2.0 Open Dendritic wrapper around an existing nn.Linear projection.

    Faithfully mirrors `PAINeuronModule` + `PAIDendriteModule` (PerforatedAI @ 37ec78df,
    `perforated_backpropagation = False`) using parameter-efficient bottleneck branches
    trained strictly via standard autograd backpropagation.
    """

    def __init__(
        self,
        main_module: nn.Linear,
        *,
        rank: int = 16,
        max_dendrites: int = 3,
        initial_dendrites: int = 0,
        activation: str = "sigmoid",
        init_std: float = 0.01,
        freeze_main: bool = False,
        name: str = "",
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(main_module, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(main_module)}")
        self.main_module = main_module
        self.in_features = int(main_module.in_features)
        self.out_features = int(main_module.out_features)
        self.rank = int(rank)
        self.max_dendrites = int(max_dendrites)
        self.activation_name = str(activation)
        self._act_fn = _get_activation(self.activation_name)
        self.init_std = float(init_std)
        self.freeze_main = bool(freeze_main)
        self.layer_name = name

        if self.freeze_main:
            for p in self.main_module.parameters():
                p.requires_grad_(False)

        self.branches = nn.ModuleList()
        # dendrite_to_dendrite[c] has shape [c, out_features] for c >= 1 (None/empty for c == 0)
        self.dendrite_to_dendrite = nn.ParameterList()
        # dendrite_to_top[c] has shape [out_features], zero-initialized for exact function preservation
        self.dendrite_to_top = nn.ParameterList()

        # Optional causal-localization hook: fn(layer_name, delta_tensor) -> delta_tensor
        self._delta_intervention_fn: Callable[[str, torch.Tensor], torch.Tensor] | None = None

        for _ in range(int(initial_dendrites)):
            self.add_dendrite_branch(generator=generator)

    @property
    def num_dendrites(self) -> int:
        return len(self.branches)

    def add_dendrite_branch(
        self,
        *,
        generator: torch.Generator | None = None,
        freeze_prior_dendrites: bool = False,
    ) -> int:
        """Append one zero-readout dendritic branch (exact 0.0 output drift at addition)."""
        if self.num_dendrites >= self.max_dendrites:
            raise RuntimeError(
                f"Cannot exceed max_dendrites={self.max_dendrites} on {self.layer_name or 'OpenDendriticLinear'}"
            )
        device = self.main_module.weight.device
        dtype = self.main_module.weight.dtype

        if freeze_prior_dendrites and self.num_dendrites > 0:
            for br in self.branches:
                for p in br.parameters():
                    p.requires_grad_(False)
            for p in self.dendrite_to_dendrite:
                p.requires_grad_(False)

        c = self.num_dendrites
        br = DendriteBranch(
            self.in_features,
            self.out_features,
            self.rank,
            init_std=self.init_std,
            generator=generator,
        ).to(device=device, dtype=dtype)
        self.branches.append(br)

        # Cascade weights from prior dendrites 0..c-1 -> branch c (0-dim tensor for c==0)
        if c == 0:
            d2d = nn.Parameter(torch.empty((0, self.out_features), device=device, dtype=dtype), requires_grad=False)
        else:
            d2d = nn.Parameter(torch.zeros((c, self.out_features), device=device, dtype=dtype), requires_grad=True)
        self.dendrite_to_dendrite.append(d2d)

        # Per-output-neuron dendrite-to-top readout gate beta_c (exact 0.0 init)
        d2t = nn.Parameter(torch.zeros((self.out_features,), device=device, dtype=dtype), requires_grad=True)
        self.dendrite_to_top.append(d2t)
        return self.num_dendrites

    def compute_dendritic_delta(self, x: torch.Tensor) -> torch.Tensor | None:
        """Compute total dendritic residual delta = sum_{c=0}^{k-1} beta_c * a_c."""
        k = len(self.branches)
        if k == 0:
            return None
        acts: list[torch.Tensor] = []
        delta: torch.Tensor | None = None
        for c in range(k):
            pre = self.branches[c](x)
            if c > 0:
                d2d = self.dendrite_to_dendrite[c]  # [c, d_out]
                for j in range(c):
                    pre = pre + acts[j] * d2d[j]
            act_c = self._act_fn(pre)
            acts.append(act_c)
            term = act_c * self.dendrite_to_top[c]
            delta = term if delta is None else (delta + term)
        return delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.main_module(x)
        delta = self.compute_dendritic_delta(x)
        if delta is not None:
            if self._delta_intervention_fn is not None:
                delta = self._delta_intervention_fn(self.layer_name, delta)
            out = out + delta
        return out

    def dendritic_param_count(self) -> int:
        total = 0
        for br in self.branches:
            total += sum(p.numel() for p in br.parameters())
        for p in self.dendrite_to_dendrite:
            total += p.numel()
        for p in self.dendrite_to_top:
            total += p.numel()
        return int(total)


class LoRALinear(nn.Module):
    """Standard linear low-rank adapter baseline: y = W x + (alpha / r) B (A x)."""

    def __init__(
        self,
        main_module: nn.Linear,
        *,
        rank: int = 51,
        alpha: float = 51.0,
        freeze_main: bool = True,
        init_std: float = 0.02,
        name: str = "",
        generator: torch.Generator | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(main_module, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(main_module)}")
        self.main_module = main_module
        self.in_features = int(main_module.in_features)
        self.out_features = int(main_module.out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.freeze_main = bool(freeze_main)
        self.layer_name = name

        if self.freeze_main:
            for p in self.main_module.parameters():
                p.requires_grad_(False)

        device = main_module.weight.device
        dtype = main_module.weight.dtype
        self.lora_a = nn.Linear(self.in_features, self.rank, bias=False).to(device=device, dtype=dtype)
        self.lora_b = nn.Linear(self.rank, self.out_features, bias=False).to(device=device, dtype=dtype)
        with torch.no_grad():
            if generator is not None:
                self.lora_a.weight.copy_(
                    torch.randn(self.lora_a.weight.shape, generator=generator, dtype=dtype) * init_std
                )
            else:
                nn.init.normal_(self.lora_a.weight, mean=0.0, std=init_std)
            nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main_module(x) + self.scale * self.lora_b(self.lora_a(x))

    def adapter_param_count(self) -> int:
        return int(self.lora_a.weight.numel() + self.lora_b.weight.numel())


# ---------------------------------------------------------------------------
# CompactFaithfulTRM Model Builders (Strictly Preserving Shared Weights!)
# ---------------------------------------------------------------------------
def verify_shared_recursive_weights(model: CompactFaithfulTRM) -> bool:
    """Assert weight-tying across recurrent visits (`model.answer_net is model.net`)."""
    if model.answer_net is not model.net:
        raise AssertionError("Weight sharing violated: model.answer_net is not model.net!")
    net_ids = {id(p) for p in model.net.parameters()}
    ans_ids = {id(p) for p in model.answer_net.parameters()}
    if net_ids != ans_ids:
        raise AssertionError("Weight sharing violated: answer_net parameters differ from net!")
    return True


def iter_dendritic_modules(model: nn.Module) -> Iterator[tuple[str, OpenDendriticLinear]]:
    seen: set[int] = set()
    for name, mod in model.named_modules():
        if isinstance(mod, OpenDendriticLinear) and id(mod) not in seen:
            seen.add(id(mod))
            yield name, mod


def _clone_base_trm(base_model: CompactFaithfulTRM) -> CompactFaithfulTRM:
    model = copy.deepcopy(base_model)
    # Restore exact object identity after deepcopy just in case
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


def wrap_trm_with_dendrites(
    base_model: CompactFaithfulTRM,
    *,
    rank: int = 16,
    max_dendrites: int = 3,
    initial_dendrites: int = 0,
    activation: str = "sigmoid",
    init_std: float = 0.01,
    freeze_base: bool = False,
    seed: int = 0,
) -> CompactFaithfulTRM:
    """Wrap the 4 residual-writing projections inside shared `model.net` with OpenDendriticLinear.

    Targets:
      - `net.blocks[l].attn.out_proj` (l = 0..L-1)
      - `net.blocks[l].mlp.w_down`    (l = 0..L-1)
    Preserves `model.answer_net is model.net` (shared across all recurrent visits).
    """
    model = _clone_base_trm(base_model)
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    gen = torch.Generator().manual_seed(int(seed) + 17001)
    for l, blk in enumerate(model.net.blocks):
        blk.attn.out_proj = OpenDendriticLinear(
            blk.attn.out_proj,
            rank=rank,
            max_dendrites=max_dendrites,
            initial_dendrites=initial_dendrites,
            activation=activation,
            init_std=init_std,
            freeze_main=freeze_base,
            name=f"blocks.{l}.attn.out_proj",
            generator=gen,
        )
        blk.mlp.w_down = OpenDendriticLinear(
            blk.mlp.w_down,
            rank=rank,
            max_dendrites=max_dendrites,
            initial_dendrites=initial_dendrites,
            activation=activation,
            init_std=init_std,
            freeze_main=freeze_base,
            name=f"blocks.{l}.mlp.w_down",
            generator=gen,
        )
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


def add_dendrite_stage_to_trm(
    model: CompactFaithfulTRM,
    *,
    seed: int = 0,
    freeze_prior_dendrites: bool = False,
) -> dict[str, int]:
    """Progressively add 1 zero-readout dendritic branch to every wrapped projection in `model.net`."""
    verify_shared_recursive_weights(model)
    before = sum(p.numel() for p in model.parameters())
    gen = torch.Generator().manual_seed(int(seed))
    new_count = 0
    n_wrapped = 0
    for _, dmod in iter_dendritic_modules(model):
        new_count = dmod.add_dendrite_branch(
            generator=gen,
            freeze_prior_dendrites=freeze_prior_dendrites,
        )
        n_wrapped += 1
    if n_wrapped == 0:
        raise RuntimeError("No OpenDendriticLinear modules found in model!")
    after = sum(p.numel() for p in model.parameters())
    verify_shared_recursive_weights(model)
    return {
        "num_dendrites_active": new_count,
        "wrapped_modules": n_wrapped,
        "params_before": before,
        "params_after": after,
        "params_added": after - before,
    }


def wrap_trm_with_lora(
    base_model: CompactFaithfulTRM,
    *,
    rank: int = 51,
    alpha: float = 51.0,
    freeze_base: bool = True,
    seed: int = 0,
) -> CompactFaithfulTRM:
    """Wrap the exact same 4 residual-writing projections inside `model.net` with linear LoRA."""
    model = _clone_base_trm(base_model)
    if freeze_base:
        for p in model.parameters():
            p.requires_grad_(False)

    gen = torch.Generator().manual_seed(int(seed) + 27001)
    for l, blk in enumerate(model.net.blocks):
        blk.attn.out_proj = LoRALinear(
            blk.attn.out_proj,
            rank=rank,
            alpha=alpha,
            freeze_main=freeze_base,
            name=f"blocks.{l}.attn.out_proj",
            generator=gen,
        )
        blk.mlp.w_down = LoRALinear(
            blk.mlp.w_down,
            rank=rank,
            alpha=alpha,
            freeze_main=freeze_base,
            name=f"blocks.{l}.mlp.w_down",
            generator=gen,
        )
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model


@torch.no_grad()
def expand_trm_width_function_preserving(
    base_model: CompactFaithfulTRM,
    *,
    extra_ffn_per_layer: int = 98,
    init_std: float = 0.02,
    seed: int = 0,
) -> CompactFaithfulTRM:
    """Function-preserving conventional SwiGLU width expansion (Net2WiderNet zero-init down-proj).

    Adds `extra_ffn_per_layer` SwiGLU neurons to every shared layer in `model.net`:
      - Existing rows/cols copied verbatim from `base_model`.
      - New `w_gate` and `w_up` rows initialized ~ N(0, init_std^2).
      - New `w_down` columns initialized to exact 0.0 -> 0.0 output drift at step 0,
        immediate non-degenerate gradient flow on step 1.
    """
    b_spec = base_model.spec
    new_ffn = tuple(int(f) + int(extra_ffn_per_layer) for f in b_spec.ffn_dims_per_layer)
    new_spec_dict = b_spec.to_dict()
    new_spec_dict["name"] = f"{b_spec.name}_width_plus{extra_ffn_per_layer}"
    new_spec_dict["ffn_dims_per_layer"] = list(new_ffn)
    new_spec = CompactTRMSpec.from_dict(new_spec_dict)

    expanded = CompactFaithfulTRM(new_spec)
    # Copy all non-FFN parameters verbatim
    expanded.token_emb.weight.copy_(base_model.token_emb.weight)
    expanded.pos_emb.copy_(base_model.pos_emb)
    expanded.task_emb.weight.copy_(base_model.task_emb.weight)
    expanded.input_norm.weight.copy_(base_model.input_norm.weight)
    expanded.lm_head.weight.copy_(base_model.lm_head.weight)
    if expanded.halt_head is not None and base_model.halt_head is not None:
        expanded.halt_head.weight.copy_(base_model.halt_head.weight)
        expanded.halt_head.bias.copy_(base_model.halt_head.bias)
    expanded.y_init.copy_(base_model.y_init)
    expanded.z_init.copy_(base_model.z_init)
    expanded.net.out_norm.weight.copy_(base_model.net.out_norm.weight)

    gen = torch.Generator().manual_seed(int(seed) + 37001)
    for l, (b_blk, e_blk) in enumerate(zip(base_model.net.blocks, expanded.net.blocks)):
        e_blk.norm1.weight.copy_(b_blk.norm1.weight)
        e_blk.attn.qkv.weight.copy_(b_blk.attn.qkv.weight)
        e_blk.attn.out_proj.weight.copy_(b_blk.attn.out_proj.weight)
        e_blk.norm2.weight.copy_(b_blk.norm2.weight)

        f_old = int(b_spec.ffn_dims_per_layer[l])
        f_add = int(extra_ffn_per_layer)
        d = int(b_spec.d_model)

        e_blk.mlp.w_gate.weight[:f_old, :].copy_(b_blk.mlp.w_gate.weight)
        e_blk.mlp.w_up.weight[:f_old, :].copy_(b_blk.mlp.w_up.weight)
        e_blk.mlp.w_down.weight[:, :f_old].copy_(b_blk.mlp.w_down.weight)

        if f_add > 0:
            e_blk.mlp.w_gate.weight[f_old:, :].copy_(
                torch.randn((f_add, d), generator=gen, dtype=b_blk.mlp.w_gate.weight.dtype) * init_std
            )
            e_blk.mlp.w_up.weight[f_old:, :].copy_(
                torch.randn((f_add, d), generator=gen, dtype=b_blk.mlp.w_up.weight.dtype) * init_std
            )
            e_blk.mlp.w_down.weight[:, f_old:].zero_()

    expanded.answer_net = expanded.net
    verify_shared_recursive_weights(expanded)
    return expanded


def make_extra_recurrence_trm(
    base_model: CompactFaithfulTRM,
    *,
    supervision_steps: int = 5,
) -> CompactFaithfulTRM:
    """Create a zero-extra-parameter clone with increased recurrent supervision visits."""
    b_spec = base_model.spec.to_dict()
    b_spec["name"] = f"{base_model.spec.name}_S{supervision_steps}"
    b_spec["supervision_steps"] = int(supervision_steps)
    new_spec = CompactTRMSpec.from_dict(b_spec)
    model = CompactFaithfulTRM(new_spec)
    model.load_state_dict(base_model.state_dict())
    model.answer_net = model.net
    verify_shared_recursive_weights(model)
    return model
