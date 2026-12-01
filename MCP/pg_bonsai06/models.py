"""PG-BONSAI-06 Persistent Weight-Tied TRM/LDT, Clocked/Episodic/Hierarchical Controllers, and 6-Target SelfModel."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 26
N_ACTIONS = 10


class TiedBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d * 2, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.ln(h), x], dim=-1)
        return h + 0.5 * self.fc2(F.gelu(self.fc1(z)))


class Pg06Controller(nn.Module):
    def __init__(
        self,
        d: int = 48,
        loops: int = 4,
        persistent: bool = True,
        use_ldt: bool = False,
        hierarchical: bool = False,
        adaptive: bool = False,
        matched_ffn: bool = False,
        use_clocks: bool = False,
        use_episodic_mem: bool = False,
        use_selfmodel_cond: bool = False,
    ):
        super().__init__()
        self.d = d
        self.loops = loops
        self.persistent = persistent
        self.use_ldt = use_ldt
        self.hierarchical = hierarchical
        self.adaptive = adaptive
        self.matched_ffn = matched_ffn
        self.use_clocks = use_clocks
        self.use_episodic_mem = use_episodic_mem
        self.use_selfmodel_cond = use_selfmodel_cond

        in_dim = OBS_DIM + (2 if use_clocks else 0) + (6 if use_selfmodel_cond else 0)
        self.in_proj = nn.Linear(in_dim, d)
        if matched_ffn:
            self.ffn_blocks = nn.ModuleList([TiedBlock(d) for _ in range(loops)])
            self.cell = None
        else:
            self.cell = TiedBlock(d)
            self.ffn_blocks = None

        self.macro_cell = TiedBlock(d) if hierarchical else None
        self.ep_mem_gate = nn.Linear(d * 2, d) if use_episodic_mem else None

        self.action_head = nn.Linear(d, N_ACTIONS)
        self.stop_head = nn.Linear(d, 1)
        self.adv_head = nn.Linear(d, N_ACTIONS)
        self.cert_head = nn.Linear(d, 1)
        self.mem_recon_head = nn.Linear(d, 4)  # [slot_bit, revoked, conflict, unknown]

    def init_state(self, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            torch.zeros(batch_size, self.d),
            torch.zeros(batch_size, self.d),
            torch.zeros(batch_size, self.d),
        )

    def step_forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        h_macro: torch.Tensor,
        ep_mem: torch.Tensor,
        ext_step: int = 0,
        sm_vec: torch.Tensor | None = None,
        k_override: int | None = None,
        clock_only_ablation: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not self.persistent:
            h = torch.zeros_like(h)
        if clock_only_ablation:
            h = torch.zeros_like(h)

        parts = [obs]
        if self.use_clocks:
            clk = torch.tensor([[float(ext_step) / 64.0, float(k_override or self.loops) / 8.0]], dtype=obs.dtype, device=obs.device)
            parts.append(clk.expand(obs.shape[0], -1))
        if self.use_selfmodel_cond:
            if sm_vec is None:
                sm_vec = torch.zeros(obs.shape[0], 6, dtype=obs.dtype, device=obs.device)
            parts.append(sm_vec)

        x = F.gelu(self.in_proj(torch.cat(parts, dim=-1)))
        k_max = k_override if k_override is not None else self.loops
        passes = 0

        if self.matched_ffn and self.ffn_blocks is not None:
            for blk in self.ffn_blocks[:k_max]:
                h = blk(h, x)
                passes += 1
        elif self.cell is not None:
            for k in range(k_max):
                h = self.cell(h, x)
                passes += 1
                if self.adaptive and k >= 0 and torch.sigmoid(self.stop_head(h)).mean().item() > 0.78:
                    break

        if self.use_episodic_mem and self.ep_mem_gate is not None:
            g = torch.sigmoid(self.ep_mem_gate(torch.cat([h, ep_mem], dim=-1)))
            ep_mem = g * h + (1.0 - g) * ep_mem
            feat = h + 0.35 * ep_mem
        else:
            feat = h

        if self.hierarchical and self.macro_cell is not None:
            h_macro = self.macro_cell(h_macro, feat)
            feat = feat + 0.4 * h_macro

        return {
            "h": h,
            "h_macro": h_macro,
            "ep_mem": ep_mem,
            "action_logits": self.action_head(feat),
            "stop_logit": self.stop_head(feat),
            "adv_pred": self.adv_head(feat),
            "cert_logit": self.cert_head(feat),
            "mem_recon": self.mem_recon_head(feat),
            "passes": torch.tensor(float(passes)),
        }


class SelfModel06(nn.Module):
    """6-target SelfModel predicting repairability, pass utility, discovery, probe value, cost, completion."""

    def __init__(self, d: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + OBS_DIM, 64),
            nn.GELU(),
            nn.Linear(64, 6),
        )

    def forward(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, obs], dim=-1))
