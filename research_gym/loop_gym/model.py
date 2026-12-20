"""Shared two-head rule transformer with optional MoLT memory and RLT feedback."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from research_gym.core.recurrence_stability import (
    DEFAULT_EXEC_DEPTH,
    DEFAULT_MAX_WS_SIGMA,
    ContractiveAdapter,
    RMSNorm,
    audit_module_stability,
    takase_out_scale,
)
from research_gym.trm_skill_gym.modules import feedback_weight
from .horn import Graph, teacher


class Inputs(NamedTuple):
    arity: torch.Tensor        # [batch, rules]
    allowed: torch.Tensor      # [batch, 2, rules, 1 + rules], column zero is null


def encode(graphs: list[Graph]) -> Inputs:
    size = max(len(g.rules) for g in graphs)
    arity = torch.zeros(len(graphs), size, dtype=torch.long)
    allowed = torch.zeros(len(graphs), 2, size, size + 1, dtype=torch.bool)
    allowed[..., 0] = True
    indices = []
    for b, graph in enumerate(graphs):
        edges = graph.dependencies()
        arity[b, :len(edges)] = torch.tensor([len(row) for row in edges])
        for i, row in enumerate(edges):
            for slot, parents in enumerate(row):
                indices.extend((b, slot, i, p + 1) for p in parents)
    if indices:
        allowed[tuple(torch.tensor(indices).T)] = True
    return Inputs(arity, allowed)


def labels(graphs: list[Graph]) -> torch.Tensor:
    target = torch.full((len(graphs), max(len(g.rules) for g in graphs)), -1.0)
    for b, graph in enumerate(graphs):
        target[b, :len(graph.rules)] = torch.tensor([math.isfinite(n) for n in teacher(graph)])
    return target


class RuleLoop(nn.Module):
    """A goal-independent inside score for each rule, cached for the entire search.

    Attention head j reads only producers of premise j. MoLT fixes the query to
    the input and mixes the strict-prefix reads from successive loop depths.
    The two modes use exactly the same learned parameter tensors.

    When ``stabilized=True``, opts into Arm 4B's recurrence-stability package
    (RMS-normalized input anchor, identity-centered ``ContractiveAdapter`` with
    ``||W_s||_2 <= max_ws_sigma``, and a 4-RMSNorm Sandwich block with Takase
    depth scaling), parameter-matched to the default unstabilized architecture.
    When ``stabilized=False`` (default), parameters and forward pass are
    bit-for-bit identical to the original implementation.
    """

    def __init__(
        self,
        width: int,
        molt: bool,
        feedback: str,
        *,
        stabilized: bool = False,
        max_ws_sigma: float = DEFAULT_MAX_WS_SIGMA,
        exec_depth: int = DEFAULT_EXEC_DEPTH,
    ):
        super().__init__()
        if width < 2 or width % 2:
            raise ValueError("width must be positive and even")
        self.width = int(width)
        self.molt, self.feedback = molt, feedback
        self.stabilized = bool(stabilized)
        self.max_ws_sigma = float(max_ws_sigma)
        self.exec_depth = int(exec_depth)
        self.embed = nn.Embedding(3, width)
        if self.stabilized:
            out_scale = takase_out_scale(self.exec_depth)
            self.x_norm = RMSNorm(width)
            self.adapter = ContractiveAdapter(
                width,
                ws_init_scale=0.75,
                we_init_scale=0.50,
                init_mode="identity",
                max_sigma=self.max_ws_sigma,
            )
            self.norm1 = RMSNorm(width)
            self.query = nn.Linear(width, width, bias=False)
            self.kv = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, width, bias=False)
            with torch.no_grad():
                self.out.weight.mul_(out_scale)
            self.norm2 = RMSNorm(width)
            self.norm3 = RMSNorm(width)
            # ff_hidden == width gives exact parameter parity (8*W^2 + 11*W + 1) with stabilized=False.
            self.ff = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))
            with torch.no_grad():
                self.ff[2].weight.mul_(out_scale)
                self.ff[2].bias.mul_(out_scale)
            # Retained as `post` (also accessible via `.norm4`) for hook compatibility with skill_infusion.probe.
            self.post = RMSNorm(width)
            self.head = nn.Linear(width, 1)
        else:
            self.query = nn.Linear(width, width, bias=False)
            self.kv = nn.Linear(width, 2 * width, bias=False)
            self.out = nn.Linear(width, width, bias=False)
            self.norm = nn.LayerNorm(width)
            self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
            self.post = nn.LayerNorm(width)
            self.head = nn.Linear(width, 1)

    @property
    def norm4(self) -> nn.Module:
        return self.post

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def enforce_stability(self, max_sigma: float | None = None) -> float | None:
        if not self.stabilized:
            return None
        cap = self.max_ws_sigma if max_sigma is None else float(max_sigma)
        return self.adapter.enforce_ws_cap(max_sigma=cap)

    @torch.no_grad()
    def spectral_audit(self) -> dict:
        return audit_module_stability(self)

    def forward(
        self,
        inputs: Inputs,
        loops: int,
        *,
        return_trace: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, list[float]]]:
        if loops < 1:
            raise ValueError("positive loop count required")
        if self.stabilized:
            anchor = self.x_norm(self.embed(inputs.arity))
            batch, size, width = anchor.shape
            state = anchor
            reads, logits = [], []
            state_norms: list[float] = []
            pre_post_norms: list[float] = []
            for step in range(loops):
                x = self.adapter(state, anchor)
                xn = self.norm1(x)
                q_in = self.norm1(anchor) if self.molt else xn
                kv_in = self.norm1(state) if self.molt else xn
                q = self.query(q_in).view(batch, size, 2, width // 2).transpose(1, 2)
                k, v = self.kv(kv_in).view(batch, size, 2, 2, width // 2).permute(2, 0, 3, 1, 4)
                read = F.scaled_dot_product_attention(
                    q, F.pad(k, (0, 0, 1, 0)), F.pad(v, (0, 0, 1, 0)), attn_mask=inputs.allowed
                )
                if self.molt:
                    reads.append(read)
                    bank = torch.stack(reads, dim=-2)
                    weights = ((q.unsqueeze(-2) * bank).sum(-1) / math.sqrt(width // 2)).softmax(-1)
                    read = (weights.unsqueeze(-1) * bank).sum(-2)
                h = self.norm2(x + self.out(read.transpose(1, 2).reshape(batch, size, width)))
                endpoint = self.post(h + self.ff(self.norm3(h)))
                eta = feedback_weight(self.feedback, step, loops)
                state = endpoint if eta == 1 else state + eta * (endpoint - state)
                logits.append(self.head(state).squeeze(-1))
                if return_trace:
                    state_norms.append(float(state.detach().float().norm(dim=-1).mean().item()))
                    pre_post_norms.append(float(h.detach().float().norm(dim=-1).mean().item()))
            stacked = torch.stack(logits)
            if return_trace:
                return stacked, {"state_norms": state_norms, "pre_post_norms": pre_post_norms}
            return stacked

        anchor = self.embed(inputs.arity)
        batch, size, width = anchor.shape
        state = anchor
        reads, logits = [], []
        state_norms = []
        pre_post_norms = []
        for step in range(loops):
            # Identity-centered re-injection in the residual control.
            x = anchor if self.molt else 0.5 * anchor + 0.75 * state
            q = self.query(x).view(batch, size, 2, width // 2).transpose(1, 2)
            k, v = self.kv(state).view(batch, size, 2, 2, width // 2).permute(2, 0, 3, 1, 4)
            read = F.scaled_dot_product_attention(
                q, F.pad(k, (0, 0, 1, 0)), F.pad(v, (0, 0, 1, 0)), attn_mask=inputs.allowed
            )
            if self.molt:
                reads.append(read)
                bank = torch.stack(reads, dim=-2)
                weights = ((q.unsqueeze(-2) * bank).sum(-1) / math.sqrt(width // 2)).softmax(-1)
                read = (weights.unsqueeze(-1) * bank).sum(-2)
            h = x + self.out(read.transpose(1, 2).reshape(batch, size, width))
            endpoint = self.post(h + self.ff(self.norm(h)))
            eta = feedback_weight(self.feedback, step, loops)
            state = endpoint if eta == 1 else state + eta * (endpoint - state)
            logits.append(self.head(state).squeeze(-1))
            if return_trace:
                state_norms.append(float(state.detach().float().norm(dim=-1).mean().item()))
                pre_post_norms.append(float(h.detach().float().norm(dim=-1).mean().item()))
        stacked = torch.stack(logits)
        if return_trace:
            return stacked, {"state_norms": state_norms, "pre_post_norms": pre_post_norms}
        return stacked


def loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Supervise all depths. Exclude padded rule slots."""
    mask = target >= 0
    return F.binary_cross_entropy_with_logits(logits[:, mask], target[mask].expand(len(logits), -1))


@torch.no_grad()
def score(model: RuleLoop, inputs: Inputs, budgets: tuple[int, ...]) -> torch.Tensor:
    """Merge contexts by log mean probability. RLT must restart for every K."""
    log_prob = torch.stack([F.logsigmoid(model(inputs, k)[-1]) for k in budgets])
    return -(log_prob.logsumexp(0) - math.log(len(budgets))).clamp_max(0)
