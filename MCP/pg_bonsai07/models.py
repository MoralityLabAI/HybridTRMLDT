"""PG-BONSAI-07 Compact Steered Controllers & Learned Memory Repair Network."""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - bare CI compatibility
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

_MOD_BASE = nn.Module if nn is not None else object


class SteeredBlock(_MOD_BASE):
    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d * 2, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.ln(h), x], dim=-1)
        return h + 0.5 * self.fc2(F.gelu(self.fc1(z)))


class Pg07Controller(_MOD_BASE):
    """Compact persistent TRM/LDT controller with optional probe & repair heads."""

    def __init__(self, obs_dim: int = 26, n_actions: int = 10, d: int = 48, loops: int = 4, use_clocks: bool = True):
        if nn is None:
            raise RuntimeError("torch is required for Pg07Controller")
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.d = d
        self.loops = loops
        self.use_clocks = use_clocks
        in_dim = obs_dim + (2 if use_clocks else 0)
        self.in_proj = nn.Linear(in_dim, d)
        self.cell = SteeredBlock(d)
        self.ep_gate = nn.Linear(d * 2, d)
        self.action_head = nn.Linear(d, n_actions)
        self.stop_head = nn.Linear(d, 1)
        self.adv_head = nn.Linear(d, n_actions)
        self.probe_head = nn.Linear(d, 5)  # [source_id, revision, obligations, position, budget]

    def init_state(self, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(batch_size, self.d), torch.zeros(batch_size, self.d)

    def step_forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        ep_mem: torch.Tensor,
        ext_step: int = 0,
        k_override: int | None = None,
    ) -> dict[str, torch.Tensor]:
        parts = [obs]
        if self.use_clocks:
            clk = torch.tensor([[float(ext_step) / 64.0, float(k_override or self.loops) / 8.0]], dtype=obs.dtype, device=obs.device)
            parts.append(clk.expand(obs.shape[0], -1))
        x = F.gelu(self.in_proj(torch.cat(parts, dim=-1)))
        k_max = k_override if k_override is not None else self.loops
        for _ in range(k_max):
            h = self.cell(h, x)
        g = torch.sigmoid(self.ep_gate(torch.cat([h, ep_mem], dim=-1)))
        ep_mem = g * h + (1.0 - g) * ep_mem
        feat = h + 0.35 * ep_mem
        return {
            "h": h,
            "ep_mem": ep_mem,
            "action_logits": self.action_head(feat),
            "stop_logit": self.stop_head(feat),
            "adv_pred": self.adv_head(feat),
            "probe_pred": self.probe_head(h),
        }


class LatentRepairNet(_MOD_BASE):
    """Surgical latent-workspace repair delta net predicting sparse update after source revocation."""

    def __init__(self, d: int = 48, obs_dim: int = 26):
        if nn is None:
            raise RuntimeError("torch is required for LatentRepairNet")
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + obs_dim, d * 2),
            nn.GELU(),
            nn.Linear(d * 2, d),
        )

    def forward(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return h + self.net(torch.cat([h, obs], dim=-1))
