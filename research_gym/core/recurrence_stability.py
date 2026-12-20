"""Recurrence stability primitives ported from Arm 4B (LCGRT-v3).

Provides self-contained, zero-external-dependency implementations of:
  - ``RMSNorm`` (BF16/mixed-precision safe weight cast),
  - ``ContractiveAdapter`` (identity-centered or orthogonal no-skip concat
    adapter ``A([s, e]) = W_s s + W_e e`` with ``enforce_ws_cap(max_sigma=0.92)``
    and ``spectral_audit()``),
  - ``takase_out_scale`` residual branch depth scaling ``1 / sqrt(2 * exec_depth)``,
  - module-level ``enforce_module_stability`` and ``audit_module_stability`` helpers.

Designed as opt-in drop-in stability building blocks for looped/recurrent cores
(``RuleLoop``, ``trm_skill_gym.SkillModule``, and ``neural.TRMProposer``) without
altering default unstabilized checkpoints or behavior.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_MAX_WS_SIGMA: float = 0.92
DEFAULT_WS_INIT_SCALE: float = 0.75
DEFAULT_WE_INIT_SCALE: float = 0.50
DEFAULT_EXEC_DEPTH: int = 12


def takase_out_scale(exec_depth: int = DEFAULT_EXEC_DEPTH) -> float:
    """Takase depth-scaled residual branch factor ``1 / sqrt(max(2, 2 * exec_depth))``."""
    if exec_depth < 1:
        raise ValueError(f"exec_depth must be >= 1, got {exec_depth}")
    return 1.0 / math.sqrt(max(2.0, 2.0 * float(exec_depth)))


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization with dtype-safe weight cast."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        if d < 1:
            raise ValueError(f"RMSNorm dimension must be >= 1, got {d}")
        self.d = int(d)
        self.weight = nn.Parameter(torch.ones(self.d))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)


class ContractiveAdapter(nn.Module):
    """No-skip concat adapter ``A([s, e]) = W_s s + W_e e`` with spectral contraction.

    Default ``init_mode="identity"`` initializes:
      ``W_s = ws_init_scale * I + 0.02 * eps``
      ``W_e = we_init_scale * I + 0.02 * eps``
    preserving coordinate alignment across loops and supporting hard singular-value
    projection ``||W_s||_2 <= max_sigma`` via ``enforce_ws_cap()``.
    """

    def __init__(
        self,
        d: int,
        ws_init_scale: float = DEFAULT_WS_INIT_SCALE,
        we_init_scale: float = DEFAULT_WE_INIT_SCALE,
        *,
        init_mode: str = "identity",
        max_sigma: float | None = DEFAULT_MAX_WS_SIGMA,
    ) -> None:
        super().__init__()
        if d < 1:
            raise ValueError(f"ContractiveAdapter dimension must be >= 1, got {d}")
        self.d = int(d)
        self.init_mode = str(init_mode)
        self.weight = nn.Parameter(torch.empty(self.d, 2 * self.d))
        with torch.no_grad():
            if self.init_mode == "identity":
                eye = torch.eye(self.d)
                ws = eye * float(ws_init_scale) + torch.randn(self.d, self.d) * 0.02
                we = eye * float(we_init_scale) + torch.randn(self.d, self.d) * 0.02
            elif self.init_mode == "orthogonal":
                ws = torch.empty(self.d, self.d)
                we = torch.empty(self.d, self.d)
                nn.init.orthogonal_(ws)
                nn.init.orthogonal_(we)
                ws.mul_(float(ws_init_scale))
                we.mul_(float(we_init_scale))
            else:
                raise ValueError(f"unknown init_mode={init_mode!r}")
            self.weight[:, : self.d].copy_(ws)
            self.weight[:, self.d :].copy_(we)
        if max_sigma is not None:
            self.enforce_ws_cap(max_sigma=float(max_sigma))

    @property
    def w_s(self) -> torch.Tensor:
        return self.weight[:, : self.d]

    @property
    def w_e(self) -> torch.Tensor:
        return self.weight[:, self.d :]

    @torch.no_grad()
    def enforce_ws_cap(self, max_sigma: float = DEFAULT_MAX_WS_SIGMA) -> float:
        """Project singular values of ``W_s`` to ``<= max_sigma`` in place; returns pre-cap ``sigma1``."""
        if max_sigma <= 0.0:
            raise ValueError(f"max_sigma must be > 0, got {max_sigma}")
        ws = self.weight.data[:, : self.d].float()
        u, s, vh = torch.linalg.svd(ws, full_matrices=False)
        s1 = float(s[0].item()) if s.numel() else 0.0
        if s1 > max_sigma:
            s_clamped = s.clamp(max=max_sigma)
            projected = (u * s_clamped) @ vh
            self.weight.data[:, : self.d].copy_(projected.to(self.weight.dtype))
        return s1

    def forward(
        self,
        s: torch.Tensor,
        e: torch.Tensor,
        *,
        radial_scale: float = 1.0,
    ) -> torch.Tensor:
        if radial_scale != 1.0:
            s = s * radial_scale
        return F.linear(torch.cat([s, e], dim=-1), self.weight.to(s.dtype))

    @torch.no_grad()
    def spectral_audit(self, k: int = 8) -> dict[str, Any]:
        """Compute spectral diagnostics for ``W_s`` and ``W_e``."""
        ws = self.w_s.detach().float().cpu().numpy()
        we = self.w_e.detach().float().cpu().numpy()
        us, ss, _ = np.linalg.svd(ws, full_matrices=False)
        ue, se, _ = np.linalg.svd(we, full_matrices=False)
        kk = min(k, len(ss), len(se))
        overlap = float(np.sum((us[:, :kk].T @ ue[:, :kk]) ** 2) / max(1, kk))
        ps = ss ** 2
        pe = se ** 2
        ps_n = ps / max(1e-12, float(ps.sum()))
        pe_n = pe / max(1e-12, float(pe.sum()))
        erank_s = float(np.exp(-np.sum(ps_n * np.log(np.maximum(ps_n, 1e-12)))))
        erank_e = float(np.exp(-np.sum(pe_n * np.log(np.maximum(pe_n, 1e-12)))))
        return {
            "ws_sigma1": float(ss[0]),
            "we_sigma1": float(se[0]),
            "ws_we_sigma1_ratio": float(ss[0] / max(1e-12, se[0])),
            "ws_sv_gt1": int((ss > 1.0).sum()),
            "we_sv_gt1": int((se > 1.0).sum()),
            "ws_median_sv": float(np.median(ss)),
            "we_median_sv": float(np.median(se)),
            "ws_frob": float(np.linalg.norm(ws, "fro")),
            "we_frob": float(np.linalg.norm(we, "fro")),
            "ws_erank": erank_s,
            "we_erank": erank_e,
            "top_k_subspace_overlap": overlap,
            "k": kk,
        }


@torch.no_grad()
def enforce_module_stability(
    module: nn.Module,
    max_sigma: float = DEFAULT_MAX_WS_SIGMA,
) -> dict[str, float]:
    """Enforce ``||W_s||_2 <= max_sigma`` on every ``ContractiveAdapter`` inside ``module``."""
    pre_caps: dict[str, float] = {}
    for name, sub in module.named_modules():
        if isinstance(sub, ContractiveAdapter):
            pre_caps[name or "adapter"] = sub.enforce_ws_cap(max_sigma=max_sigma)
    return pre_caps


@torch.no_grad()
def audit_module_stability(module: nn.Module, k: int = 8) -> dict[str, Any]:
    """Aggregate spectral audit across every ``ContractiveAdapter`` inside ``module``."""
    adapters: dict[str, dict[str, Any]] = {}
    for name, sub in module.named_modules():
        if isinstance(sub, ContractiveAdapter):
            adapters[name or "adapter"] = sub.spectral_audit(k=k)
    if not adapters:
        return {"has_adapter": False, "ws_sigma1": None, "ws_sv_gt1": None, "adapters": {}}
    return {
        "has_adapter": True,
        "ws_sigma1": round(max(float(a["ws_sigma1"]) for a in adapters.values()), 6),
        "ws_sv_gt1": sum(int(a["ws_sv_gt1"]) for a in adapters.values()),
        "adapters": adapters,
    }
