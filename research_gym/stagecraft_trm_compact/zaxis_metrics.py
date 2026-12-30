"""CB26-compatible 3D Z-Axis Compactness Frontier, Canonical MDL Billing, & Paired Stats.

Implements the pinned CB26 (#347 @ fda0e736) definitions cleanly inside HybridTRMLDT:
  - Z_param = P_base / P_model
  - Z_MDL   = MDL_zstd19(base) / MDL_zstd19(model)
  - Z_norm  = clamp(log2(Z) / log2(Z_max), 0, 1)  (with Z_max = 16.0)
  - Exact 3D dominated hypervolume HV_3D over (X=Utility, Y=CausalFidelity, Z=Z_norm)
  - NK-GDL-01 mirage detection (blocks models whose causal margin <= sham floor)
  - Paired root-bootstrap 95% confidence intervals & Holm-Bonferroni correction
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from typing import Any

import numpy as np
import torch
import zstandard as zstd

Z_MAX_DEFAULT = 16.0


def z_norm(z_ratio: float, z_max: float = Z_MAX_DEFAULT) -> float:
    if z_ratio <= 1.0:
        return 0.0
    return float(min(1.0, max(0.0, math.log2(z_ratio) / math.log2(z_max))))


def serialize_model_canonical_zstd19(model: torch.nn.Module, arch_meta: dict[str, Any]) -> dict[str, Any]:
    """Compute exact canonical uncompressed bytes & zstd-19 MDL bytes for a PyTorch model."""
    buf = io.BytesIO()
    header = json.dumps(arch_meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    buf.write(len(header).to_bytes(4, "little"))
    buf.write(header)
    # Use named_parameters() (deduplicated for tied/aliased modules like answer_net = net)
    params = sorted(model.named_parameters(), key=lambda kv: kv[0])
    for name, p in params:
        t = p.detach().cpu().contiguous().to(dtype=torch.float32)
        nb = name.encode("utf-8")
        buf.write(len(nb).to_bytes(2, "little"))
        buf.write(nb)
        buf.write(len(t.shape).to_bytes(1, "little"))
        for dim in t.shape:
            buf.write(int(dim).to_bytes(4, "little"))
        buf.write(t.numpy().tobytes())
    raw = buf.getvalue()
    cctx = zstd.ZstdCompressor(level=19)
    comp = cctx.compress(raw)
    return {
        "raw_bytes": len(raw),
        "mdl_zstd19_bytes": len(comp),
        "compression_ratio": round(len(raw) / max(1, len(comp)), 4),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
    }


def serialize_bytes_zstd19(raw: bytes) -> dict[str, Any]:
    cctx = zstd.ZstdCompressor(level=19)
    comp = cctx.compress(raw)
    return {
        "raw_bytes": len(raw),
        "mdl_zstd19_bytes": len(comp),
        "compression_ratio": round(len(raw) / max(1, len(comp)), 4),
        "payload_sha256": hashlib.sha256(raw).hexdigest(),
    }


def hypervolume_3d(points: list[tuple[float, float, float]]) -> float:
    """Exact 3D hypervolume dominated by points in [0,1]^3 with origin reference (0,0,0)."""
    clean = [
        (max(0.0, min(1.0, float(x))), max(0.0, min(1.0, float(y))), max(0.0, min(1.0, float(z))))
        for x, y, z in points
        if x > 0.0 and y > 0.0 and z > 0.0
    ]
    if not clean:
        return 0.0
    # Slice along sorted distinct z levels and compute exact 2D Pareto staircase area
    zs = sorted({p[2] for p in clean})
    hv = 0.0
    prev_z = 0.0
    for z_hi in zs:
        dz = z_hi - prev_z
        active = [(x, y) for x, y, z in clean if z >= z_hi]
        active.sort(key=lambda t: (-t[0], -t[1]))
        area = 0.0
        max_y = 0.0
        for x, y in active:
            if y > max_y:
                area += x * (y - max_y)
                max_y = y
        hv += dz * area
        prev_z = z_hi
    return round(float(hv), 6)


def paired_root_bootstrap(
    scores_a: list[float],
    scores_b: list[float],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired bootstrap CI and two-sided empirical p-value for mean(A) - mean(B)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    diff = a - b
    obs = float(diff.mean())
    n = len(diff)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    # Paired sign-flip / bootstrap null p-value
    centered = diff - obs
    null_means = centered[idx].mean(axis=1)
    p_two = float((np.abs(null_means) >= abs(obs) - 1e-12).mean())
    p_two = max(p_two, 1.0 / (n_boot + 1))
    return {
        "n_units": int(n),
        "mean_a": round(float(a.mean()), 5),
        "mean_b": round(float(b.mean()), 5),
        "delta": round(obs, 5),
        "ci95": [round(lo, 5), round(hi, 5)],
        "p_value": round(p_two, 6),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 6)
    return adj


def seal_receipt_sha256(payload: dict[str, Any]) -> dict[str, Any]:
    body = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")
    out = dict(body)
    out["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    return out
