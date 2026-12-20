"""Shared two-head rule transformer with optional MoLT memory and RLT feedback."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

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
    """

    def __init__(self, width: int, molt: bool, feedback: str):
        super().__init__()
        if width < 2 or width % 2:
            raise ValueError("width must be positive and even")
        self.molt, self.feedback = molt, feedback
        self.embed = nn.Embedding(3, width)
        self.query = nn.Linear(width, width, bias=False)
        self.kv = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.post = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, inputs: Inputs, loops: int) -> torch.Tensor:
        if loops < 1:
            raise ValueError("positive loop count required")
        anchor = self.embed(inputs.arity)
        batch, size, width = anchor.shape
        state = anchor
        reads, logits = [], []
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
        return torch.stack(logits)


def loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Supervise all depths. Exclude padded rule slots."""
    mask = target >= 0
    return F.binary_cross_entropy_with_logits(logits[:, mask], target[mask].expand(len(logits), -1))


@torch.no_grad()
def score(model: RuleLoop, inputs: Inputs, budgets: tuple[int, ...]) -> torch.Tensor:
    """Merge contexts by log mean probability. RLT must restart for every K."""
    log_prob = torch.stack([F.logsigmoid(model(inputs, k)[-1]) for k in budgets])
    return -(log_prob.logsumexp(0) - math.log(len(budgets))).clamp_max(0)
