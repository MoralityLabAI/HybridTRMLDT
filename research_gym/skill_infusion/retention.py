"""Signal 4 retention mechanisms: float64 Tikhonov BPD null-space projection and visit-decoupled late_only adapters."""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from research_gym.loop_gym import horn, model
from research_gym.trm_skill_gym.modules import feedback_weight
from .probe import K, RADIUS, basis, weights_id

VALID_MODES = ("tied", "bpd_nullspace", "late_only", "late_only_bpd")


# ---------------------------------------------------------------------------
# Float64 Tikhonov BPD Null-Space Projection (ported from lcgrt_v3/common.py)
# ---------------------------------------------------------------------------

def _spd_solve_np(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(A)
    return V @ ((V.T @ B) / np.maximum(w, np.finfo(np.float64).tiny)[:, None])


def _pinv_solve_np(A: np.ndarray, R: np.ndarray, rcond: float = 1e-12, ridge_rel: float = 0.0) -> np.ndarray:
    m, k = A.shape
    if k == 0 or m == 0:
        return np.zeros((k, R.shape[1]), dtype=np.float64)
    if ridge_rel > 0.0:
        s = np.linalg.svd(A, compute_uv=False)
        smax = float(s[0]) if s.size else 0.0
        if smax == 0.0:
            return np.zeros((k, R.shape[1]), dtype=np.float64)
        mu = float(ridge_rel) * (smax ** 2)
        if m >= k:
            return _spd_solve_np(A.T @ A + mu * np.eye(k), A.T @ R)
        return A.T @ _spd_solve_np(A @ A.T + mu * np.eye(m), R)
    return np.linalg.pinv(A, rcond=rcond) @ R


def keep_leak(X_keep: np.ndarray, D: np.ndarray) -> float:
    """Scale-free leak ||X_keep D||_F / (||X_keep||_2 ||D||_F), in [0, 1]."""
    Xk = np.asarray(X_keep, dtype=np.float64)
    D64 = np.asarray(D, dtype=np.float64)
    nd = float(np.linalg.norm(D64))
    if nd == 0.0 or Xk.size == 0:
        return 0.0
    nk = float(np.linalg.norm(Xk, 2))
    if nk == 0.0:
        return 0.0
    return float(np.linalg.norm(Xk @ D64) / (nk * nd))


def bpd_nullspace_basis(
    X_keep: np.ndarray,
    *,
    keep_tol: float | None = None,
    keep_energy_frac: float | None = 0.98,
    min_null_dim: int = 8,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compute float64 orthonormal null-space basis N [d_in, d_null] for X_keep.

    Returns (N, X_keep_protected, info), where X_keep_protected is the rank-r_keep
    subspace protected to exact float64 precision (keep_leak(X_keep_protected, N @ Z) <= 1e-15).
    When X_keep has numerical rank <= d_in - min_null_dim, X_keep_protected equals X_keep
    to machine precision.
    """
    Xk = np.asarray(X_keep, dtype=np.float64)
    if Xk.ndim != 2:
        raise ValueError("X_keep must be 2D [n_samples, d_in]")
    d_in = Xk.shape[1]
    if Xk.shape[0] == 0:
        N = np.eye(d_in, dtype=np.float64)
        return N, np.zeros((0, d_in), dtype=np.float64), {
            "d_in": d_in,
            "keep_rank": 0,
            "null_dim": d_in,
            "energy_protected": 1.0,
            "tail_s_ratio": 0.0,
        }
    U, S, Vt = np.linalg.svd(Xk, full_matrices=True)
    total_e = max(1e-30, float(np.sum(S ** 2)))
    max_keep = max(0, d_in - max(1, min_null_dim))
    if keep_energy_frac is not None and S.size:
        cum = np.cumsum(S ** 2) / total_e
        r_keep = int(np.searchsorted(cum, keep_energy_frac) + 1)
        r_keep = min(r_keep, max_keep, S.size)
    else:
        tol = keep_tol if keep_tol is not None else float(max(Xk.shape) * np.finfo(np.float64).eps)
        cut = tol * (float(S[0]) if S.size else 0.0)
        r_keep = int((S > cut).sum()) if S.size else 0
        if r_keep > max_keep:
            r_keep = max_keep
    N = Vt[r_keep:].T.copy()  # [d_in, d_null]
    X_keep_sub = (U[:, :r_keep] * S[:r_keep]) @ Vt[:r_keep] if r_keep > 0 else np.zeros((0, d_in), dtype=np.float64)
    energy_protected = float(np.sum(S[:r_keep] ** 2) / total_e) if r_keep > 0 else 0.0
    tail_s_ratio = float(S[r_keep] / S[0]) if (r_keep < S.size and S[0] > 0.0) else 0.0
    return N, X_keep_sub, {
        "d_in": d_in,
        "keep_rank": int(r_keep),
        "null_dim": int(N.shape[1]),
        "energy_protected": energy_protected,
        "tail_s_ratio": tail_s_ratio,
    }


def bpd_nullspace_update(
    X_keep: np.ndarray,
    X_new: np.ndarray,
    R: np.ndarray,
    *,
    ridge_rel: float = 1e-2,
    rank: int | None = None,
    keep_tol: float | None = None,
    keep_energy_frac: float | None = None,
    max_norm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Stable BPD float64 Tikhonov null-space protected edit D [d_in, d_out] for W [d_out, d_in].

    Apply as W_new = W + D.T. Guarantees X_keep @ D ~= 0 (keep_leak <= 1e-12 in float64
    when X_keep is rank-deficient, or on the protected energy subspace for high-rank features).
    """
    Xk = np.asarray(X_keep, dtype=np.float64)
    Xn = np.asarray(X_new, dtype=np.float64)
    R64 = np.asarray(R, dtype=np.float64)
    if R64.ndim == 1:
        R64 = R64[:, None]
    d_in = Xn.shape[1]
    if Xk.size == 0:
        N = np.eye(d_in, dtype=np.float64)
        X_keep_sub = np.zeros((0, d_in), dtype=np.float64)
        r_keep = 0
        energy_protected = 1.0
    else:
        min_null = max(1, d_in - int(round(0.8 * d_in))) if keep_energy_frac is None else 1
        N, X_keep_sub, info = bpd_nullspace_basis(
            Xk, keep_tol=keep_tol, keep_energy_frac=keep_energy_frac, min_null_dim=min_null
        )
        r_keep = info["keep_rank"]
        energy_protected = info["energy_protected"]
    d_null = N.shape[1]
    A = Xn @ N
    Z = _pinv_solve_np(A, R64, ridge_rel=ridge_rel)
    D = N @ Z
    if rank is not None and rank > 0 and min(D.shape) > rank:
        U, s, Vt_d = np.linalg.svd(D, full_matrices=False)
        D = (U[:, :rank] * s[:rank]) @ Vt_d[:rank]
        D = N @ (N.T @ D)
    raw_norm = float(np.linalg.norm(D))
    if max_norm is not None and raw_norm > max_norm > 0:
        D = D * (max_norm / raw_norm)
    lk_full = keep_leak(Xk, D)
    lk_sub = keep_leak(X_keep_sub, D)
    resid_before = float(np.linalg.norm(R64))
    resid_after = float(np.linalg.norm(R64 - Xn @ D))
    return D, {
        "d_in": d_in,
        "keep_rank": r_keep,
        "null_dim": d_null,
        "energy_protected": energy_protected,
        "keep_leak": lk_full,
        "keep_leak_subspace": lk_sub,
        "edit_frob": float(np.linalg.norm(D)),
        "raw_frob": raw_norm,
        "target_resid_rel": resid_after / max(1e-12, resid_before),
    }


def bpd_nullspace_project(
    X_keep: np.ndarray,
    delta: np.ndarray,
    *,
    keep_tol: float | None = None,
    keep_energy_frac: float | None = 0.98,
    min_null_dim: int = 8,
    rank: int | None = 4,
    max_norm: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Project an out.weight delta [d_out, d_in] into the float64 null space of X_keep."""
    D = np.asarray(delta, dtype=np.float64).T  # [d_in, d_out]
    N, X_keep_sub, info = bpd_nullspace_basis(
        X_keep, keep_tol=keep_tol, keep_energy_frac=keep_energy_frac, min_null_dim=min_null_dim
    )
    D_proj = N @ (N.T @ D)
    if rank is not None and rank > 0 and min(D_proj.shape) > rank:
        U, s, Vt_d = np.linalg.svd(D_proj, full_matrices=False)
        D_proj = (U[:, :rank] * s[:rank]) @ Vt_d[:rank]
        D_proj = N @ (N.T @ D_proj)
    raw_norm = float(np.linalg.norm(D_proj))
    if max_norm is not None and raw_norm > max_norm > 0:
        D_proj = D_proj * (max_norm / raw_norm)
    lk_sub_f64 = keep_leak(X_keep_sub, D_proj)
    lk_full_f64 = keep_leak(X_keep, D_proj)
    D_f32_as_f64 = D_proj.astype(np.float32).astype(np.float64)
    lk_sub_f32 = keep_leak(X_keep_sub, D_f32_as_f64)
    return D_proj.T, {
        **info,
        "keep_leak_subspace_f64": lk_sub_f64,
        "keep_leak_full_f64": lk_full_f64,
        "keep_leak_subspace_f32": lk_sub_f32,
        "edit_frob": float(np.linalg.norm(D_proj)),
        "raw_frob": raw_norm,
    }


# ---------------------------------------------------------------------------
# Pre-out.weight activation collection (non-padded real rules only)
# ---------------------------------------------------------------------------

@torch.no_grad()
def collect_keep_activations(
    net: model.RuleLoop,
    graphs: list[horn.Graph],
    *,
    loops: int = K,
    late_only: bool = False,
    root_only: bool = False,
) -> np.ndarray:
    """Collect float64 pre-out.weight activations X_keep [M, width] on retention graphs.

    Excludes padded rule slots. When late_only=True, collects only visits step >= loops // 2
    (1-based visits 4..6 for K=6), matching the late_only adapter write window.
    """
    base_net = net.base if isinstance(net, LateOnlyRuleLoop) else net
    width = base_net.out.weight.shape[1]
    if not graphs:
        return np.zeros((0, width), dtype=np.float64)
    inputs = model.encode(graphs)
    lengths = [len(g.rules) for g in graphs]
    split = loops // 2
    collected: list[torch.Tensor] = []
    calls = 0

    def capture(module, args, output):
        nonlocal calls
        step = calls
        calls += 1
        if late_only and step < split:
            return
        pre = args[0].detach().double()  # [B, size, width]
        for b, length in enumerate(lengths):
            if root_only:
                collected.append(pre[b, length - 3 : length])
            else:
                collected.append(pre[b, :length])

    handle = base_net.out.register_forward_hook(capture)
    try:
        net(inputs, loops)
    finally:
        handle.remove()
    if calls != loops:
        raise RuntimeError(f"expected {loops} out-projection calls, observed {calls}")
    if not collected:
        return np.zeros((0, width), dtype=np.float64)
    return torch.cat(collected, dim=0).cpu().numpy()


# ---------------------------------------------------------------------------
# Visit-decoupled late_only forward & reversible wrapper
# ---------------------------------------------------------------------------

def forward_with_delta(
    base: model.RuleLoop,
    inputs: model.Inputs,
    loops: int,
    delta: torch.Tensor,
    *,
    late_only: bool,
) -> torch.Tensor:
    """Differentiable forward pass applying delta to out.weight on all visits or k >= loops // 2."""
    if loops < 1:
        raise ValueError("positive loop count required")
    anchor = base.embed(inputs.arity)
    batch, size, width = anchor.shape
    state = anchor
    reads, logits = [], []
    split = loops // 2
    for step in range(loops):
        x = anchor if base.molt else 0.5 * anchor + 0.75 * state
        q = base.query(x).view(batch, size, 2, width // 2).transpose(1, 2)
        k, v = base.kv(state).view(batch, size, 2, 2, width // 2).permute(2, 0, 3, 1, 4)
        read = F.scaled_dot_product_attention(
            q, F.pad(k, (0, 0, 1, 0)), F.pad(v, (0, 0, 1, 0)), attn_mask=inputs.allowed
        )
        if base.molt:
            reads.append(read)
            bank = torch.stack(reads, dim=-2)
            weights = ((q.unsqueeze(-2) * bank).sum(-1) / math.sqrt(width // 2)).softmax(-1)
            read = (weights.unsqueeze(-1) * bank).sum(-2)
        pre = read.transpose(1, 2).reshape(batch, size, width)
        projected = base.out(pre)
        if (not late_only) or (step >= split):
            projected = projected + F.linear(pre, delta)
        h = x + projected
        endpoint = base.post(h + base.ff(base.norm(h)))
        eta = feedback_weight(base.feedback, step, loops)
        state = endpoint if eta == 1 else state + eta * (endpoint - state)
        logits.append(base.head(state).squeeze(-1))
    return torch.stack(logits)


class LateOnlyRuleLoop(nn.Module):
    """Reversible RuleLoop wrapper applying out.weight delta ONLY on visits step >= loops // 2.

    Early visits step < loops // 2 execute the frozen base.out projection unchanged,
    preserving exact early-visit trajectory invariance (bit-for-bit equal to base).
    """

    def __init__(self, base: model.RuleLoop, delta: torch.Tensor):
        super().__init__()
        self.base = copy.deepcopy(base).eval().requires_grad_(False)
        self.register_buffer("delta", delta.detach().clone().to(dtype=self.base.out.weight.dtype))
        self.molt = self.base.molt
        self.feedback = self.base.feedback
        self.out = self.base.out
        self.post = self.base.post
        self.head = self.base.head
        self.eval().requires_grad_(False)

    def forward(self, inputs: model.Inputs, loops: int) -> torch.Tensor:
        return forward_with_delta(self.base, inputs, loops, self.delta, late_only=True)


def protected_weights_id(net: nn.Module) -> str:
    """Canonical SHA-256 digest covering base weights and (if late_only) adapter mode & delta."""
    if isinstance(net, LateOnlyRuleLoop):
        h = hashlib.sha256()
        for p in net.base.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
        if net.delta.count_nonzero():
            h.update(b"|late_only|")
            h.update(net.delta.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    return weights_id(net)


def validate_delta(base: model.RuleLoop, delta: torch.Tensor) -> None:
    weight = base.out.weight
    if delta.shape != weight.shape or not delta.isfinite().all():
        raise ValueError("malformed adapter delta")
    if float(delta.norm()) > (RADIUS + 1e-6) * float(weight.norm()):
        raise ValueError("excessive write")


def apply_protected(base: model.RuleLoop, delta: torch.Tensor, *, mode: str = "tied") -> nn.Module:
    """Materialize a bounded reversible out.weight update in a new frozen instance."""
    if mode not in VALID_MODES:
        raise ValueError(f"unknown adapter mode {mode!r}")
    validate_delta(base, delta)
    if mode in ("tied", "bpd_nullspace"):
        net = copy.deepcopy(base).eval().requires_grad_(False)
        net.out.weight.add_(delta.detach().to(dtype=net.out.weight.dtype))
        return net
    return LateOnlyRuleLoop(base, delta)


def matched_random_sham_delta(
    base: model.RuleLoop,
    target_norm: float,
    seed: int,
    *,
    rank: int = 4,
) -> torch.Tensor:
    """Generate a deterministic rank-r random out.weight edit matched to target_norm."""
    weight = base.out.weight.detach()
    d_out, d_in = weight.shape
    max_allowed = RADIUS * float(weight.norm())
    norm = min(max(0.0, float(target_norm)), max_allowed)
    if norm == 0.0:
        return torch.zeros_like(weight)
    gen = torch.Generator().manual_seed(seed)
    u = torch.randn(d_out, rank, generator=gen, dtype=torch.float64)
    v = torch.randn(rank, d_in, generator=gen, dtype=torch.float64)
    mat = u @ v
    mat = mat * (norm / max(1e-12, float(mat.norm())))
    return mat.to(dtype=weight.dtype)


def infuse_protected(
    base: model.RuleLoop,
    previous_delta: torch.Tensor,
    pairs: list[tuple[horn.Graph, Any]],
    *,
    mode: str = "bpd_nullspace",
    X_keep: np.ndarray | None = None,
    steps: int = 12,
    lr: float = 0.01,
    keep_energy_frac: float = 0.98,
    min_null_dim: int = 8,
    rank: int = 4,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Train a bounded rank<=4 out.weight update with optional BPD null-space and late_only protection."""
    if mode not in VALID_MODES:
        raise ValueError(f"unknown adapter mode {mode!r}")
    if not pairs:
        raise ValueError("empty training pairs")
    graphs, answers = zip(*pairs)
    inputs = model.encode(list(graphs))
    row = torch.arange(len(pairs))
    good = torch.tensor([p.path[0] for p in answers], dtype=torch.long)
    bad = torch.tensor([p.bad for p in answers], dtype=torch.long)
    w = base.out.weight.detach()
    w_norm = float(w.norm())
    max_norm = RADIUS * w_norm
    late_only = mode in ("late_only", "late_only_bpd")
    use_bpd = mode in ("bpd_nullspace", "late_only_bpd")

    if not use_bpd:
        v = basis(base)  # [4, width], orthonormal rows
        # Initialize from previous_delta projected onto v
        a_init = (previous_delta.detach().to(v.dtype) @ v.T).clone()
        a = a_init.requires_grad_()
        opt = torch.optim.Adam([a], lr=lr)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            delta_step = a @ v
            logits = forward_with_delta(base, inputs, K, delta_step, late_only=late_only)[-1]
            loss = F.softplus(1.0 + logits[row, bad] - logits[row, good]).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([a], 1.0, error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                scale = min(1.0, float(max_norm / a.norm().clamp_min(1e-12)))
                a.mul_(scale)
        delta_f32 = (a.detach() @ v).to(dtype=w.dtype)
        lk_full = keep_leak(X_keep, delta_f32.double().numpy().T) if (X_keep is not None and X_keep.size > 0) else 0.0
        return delta_f32, {
            "mode": mode,
            "late_only": late_only,
            "use_bpd": False,
            "keep_rank": 0,
            "null_dim": w.shape[1],
            "energy_protected": 0.0,
            "keep_leak_subspace_f64": lk_full,
            "keep_leak_full_f64": lk_full,
            "keep_leak_subspace_f32": lk_full,
            "relative_write": float(delta_f32.norm() / w_norm),
            "edit_frob": float(delta_f32.norm()),
        }

    # BPD null-space protected optimization strictly inside ker(X_keep_sub)
    if X_keep is None:
        X_keep = np.zeros((0, w.shape[1]), dtype=np.float64)
    N, X_keep_sub, basis_info = bpd_nullspace_basis(
        X_keep, keep_energy_frac=keep_energy_frac, min_null_dim=min_null_dim
    )
    N_t_f32 = torch.from_numpy(N.T.astype(np.float32))  # [d_null, d_in]
    # Project previous_delta into N in float64
    prev_z = (previous_delta.detach().double().numpy() @ N).astype(np.float32)  # [d_out, d_null]
    z = torch.from_numpy(prev_z).clone().requires_grad_()
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        delta_step = z @ N_t_f32
        logits = forward_with_delta(base, inputs, K, delta_step, late_only=late_only)[-1]
        loss = F.softplus(1.0 + logits[row, bad] - logits[row, good]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([z], 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            scale = min(1.0, float(max_norm / z.norm().clamp_min(1e-12)))
            z.mul_(scale)

    # Exact float64 rank-cap + null-space re-projection + norm clamp
    D = N @ z.detach().double().numpy().T  # [d_in, d_out]
    if rank is not None and rank > 0 and min(D.shape) > rank:
        U, s, Vt_d = np.linalg.svd(D, full_matrices=False)
        D = (U[:, :rank] * s[:rank]) @ Vt_d[:rank]
        D = N @ (N.T @ D)
    raw_norm = float(np.linalg.norm(D))
    if raw_norm > max_norm > 0:
        D = D * (max_norm / raw_norm)
    lk_sub_f64 = keep_leak(X_keep_sub, D)
    lk_full_f64 = keep_leak(X_keep, D)
    if lk_sub_f64 > 1e-12:
        raise RuntimeError(f"BPD null-space subspace leak exceeded 1e-12: {lk_sub_f64:.3e}")
    delta_f32 = torch.from_numpy(D.T.astype(np.float32)).to(dtype=w.dtype)
    # Guard float32 rounding against exceeding max_norm
    f32_norm = float(delta_f32.norm())
    if f32_norm > max_norm > 0:
        delta_f32 = delta_f32 * (max_norm / f32_norm)
    lk_sub_f32 = keep_leak(X_keep_sub, delta_f32.double().numpy().T)
    return delta_f32, {
        "mode": mode,
        "late_only": late_only,
        "use_bpd": True,
        **basis_info,
        "keep_leak_subspace_f64": lk_sub_f64,
        "keep_leak_full_f64": lk_full_f64,
        "keep_leak_subspace_f32": lk_sub_f32,
        "relative_write": float(delta_f32.norm() / w_norm),
        "edit_frob": float(delta_f32.norm()),
    }


# ---------------------------------------------------------------------------
# Reversible opt-in bundle serialization (enable=False default, exact hashes)
# ---------------------------------------------------------------------------

def save_protected(
    path: Path,
    base: model.RuleLoop,
    delta: torch.Tensor,
    *,
    mode: str = "late_only_bpd",
    metadata: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Save standalone opt-in reversible bundle with base_id and adapted net_id digests."""
    adapted = apply_protected(base, delta, mode=mode)
    base_id = weights_id(base)
    net_id = protected_weights_id(adapted)
    meta_json = json.dumps(metadata or {}, sort_keys=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        **{k: v.detach().cpu().numpy() for k, v in base.state_dict().items()},
        delta=delta.detach().cpu().numpy().astype(np.float32),
        mode=np.array(mode),
        base_id=np.array(base_id),
        net_id=np.array(net_id),
        metadata_json=np.array(meta_json),
    )
    return {"base_id": base_id, "net_id": net_id, "mode": mode}


def load_protected(path: Path, *, enable: bool = False) -> nn.Module:
    """Load bundle. Defaults to frozen base (enable=False); verifies hashes on load."""
    with np.load(path, allow_pickle=False) as bundle:
        width = int(bundle["embed.weight"].shape[1])
        base = model.RuleLoop(width, False, "rlt")
        base.load_state_dict({k: torch.from_numpy(bundle[k]) for k in base.state_dict()})
        base.eval().requires_grad_(False)
        if weights_id(base) != str(bundle["base_id"]):
            raise ValueError("wrong base")
        if not enable:
            return base
        mode = str(bundle["mode"])
        delta = torch.from_numpy(bundle["delta"])
        net = apply_protected(base, delta, mode=mode)
        if protected_weights_id(net) != str(bundle["net_id"]):
            raise ValueError("adapter or mode mismatch")
        return net
