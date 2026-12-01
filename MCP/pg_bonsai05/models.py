"""Persistent weight-tied TRM/LDT controllers, matched-compute FFN, and SelfModel."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 24
N_ACTIONS = 10


class TiedRecurrentCell(nn.Module):
    """Weight-tied residual recurrent block for k=1..K internal refinement passes."""

    def __init__(self, d: int):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d * 2, d * 2)
        self.fc2 = nn.Linear(d * 2, d)

    def forward(self, h: torch.Tensor, x_proj: torch.Tensor) -> torch.Tensor:
        z = torch.cat([self.ln(h), x_proj], dim=-1)
        delta = self.fc2(F.gelu(self.fc1(z)))
        return h + 0.5 * delta


class PersistentTRMController(nn.Module):
    """Weight-tied TRM controller supporting reset, persistent, hierarchical, and LDT modes."""

    def __init__(
        self,
        d: int = 48,
        loops: int = 4,
        persistent: bool = True,
        use_ldt: bool = False,
        hierarchical: bool = False,
        adaptive: bool = False,
        matched_ffn: bool = False,
    ):
        super().__init__()
        self.d = d
        self.loops = loops
        self.persistent = persistent
        self.use_ldt = use_ldt
        self.hierarchical = hierarchical
        self.adaptive = adaptive
        self.matched_ffn = matched_ffn

        self.in_proj = nn.Linear(OBS_DIM, d)
        if matched_ffn:
            self.ffn_blocks = nn.ModuleList([TiedRecurrentCell(d) for _ in range(loops)])
            self.cell = None
        else:
            self.cell = TiedRecurrentCell(d)
            self.ffn_blocks = None

        if hierarchical:
            self.macro_cell = TiedRecurrentCell(d)
        else:
            self.macro_cell = None

        self.action_head = nn.Linear(d, N_ACTIONS)
        self.stop_head = nn.Linear(d, 1)
        self.adv_head = nn.Linear(d, N_ACTIONS)
        self.cert_head = nn.Linear(d, 1)
        self.mem_head = nn.Linear(d, 4)     # [discovered, has_evidence, conflict, verified]
        self.oblig_head = nn.Linear(d, 3)   # correlated verification obligation selector

    def init_state(self, batch_size: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(batch_size, self.d), torch.zeros(batch_size, self.d)

    def step_forward(
        self,
        obs: torch.Tensor,
        h: torch.Tensor,
        h_macro: torch.Tensor | None = None,
        k_override: int | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self.persistent:
            h = torch.zeros_like(h)
        x = F.gelu(self.in_proj(obs))
        k_max = k_override if k_override is not None else self.loops
        passes_used = 0

        if self.matched_ffn and self.ffn_blocks is not None:
            for blk in self.ffn_blocks[:k_max]:
                h = blk(h, x)
                passes_used += 1
        elif self.cell is not None:
            for k in range(k_max):
                h = self.cell(h, x)
                passes_used += 1
                if self.adaptive and k >= 0 and torch.sigmoid(self.stop_head(h)).mean().item() > 0.75:
                    break

        if self.hierarchical and self.macro_cell is not None and h_macro is not None:
            h_macro = self.macro_cell(h_macro, h)
            feat = h + 0.5 * h_macro
        else:
            feat = h

        return {
            "h": h,
            "h_macro": h_macro if h_macro is not None else h,
            "action_logits": self.action_head(feat),
            "stop_logit": self.stop_head(feat),
            "adv_pred": self.adv_head(feat),
            "cert_logit": self.cert_head(feat),
            "mem_logits": self.mem_head(feat),
            "oblig_logits": self.oblig_head(feat),
            "passes_used": torch.tensor(float(passes_used)),
        }


class SelfModel(nn.Module):
    """Lightweight self-model predicting info deficit, repairability, and marginal pass value."""

    def __init__(self, d: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d + OBS_DIM, 48),
            nn.GELU(),
            nn.Linear(48, 3),  # [info_deficit, repairability, marginal_pass_value]
        )

    def forward(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, obs], dim=-1))
