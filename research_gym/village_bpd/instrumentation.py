"""Recurrent weightprint instrumentation, exact Jacobians, BPD decomposition, and interventions.

Distinguishes static additive heads (JinnHead) from genuine recurrent modules
(Dual-LDT-06 ValueStudent GRU, TRMProposer GRU, router_trm, and looped transformers).
Exposes exact hook parity (0.0 uninstrumented drift), exact 32x32 GRU state-transition
Jacobians, JVP/VJP sketches for larger modules, weight-tied SVD/BPD component
decompositions, causal patching/steering/gating, functional per-pass weight
perturbations, and adaptive halting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import Tensor, nn

from experiments.dual_ldt_06.learning import SCALE, ValueStudent
from research_gym.core.dual_ldt import JinnHead


@dataclass(frozen=True)
class ArchitectureAudit:
    """Explicit classification separating static additive heads from genuine recurrence."""

    name: str
    module_type: str
    is_recurrent: bool
    recurrence_mechanism: str
    hidden_dim: int
    input_dim: int
    output_dim: int
    parameter_count: int
    trained_passes: int
    weight_sha256: str
    weight_tied_across_loops: bool
    notes: str


def tensor_sha256(tensors: Sequence[Tensor]) -> str:
    h = sha256()
    for t in tensors:
        arr = t.detach().cpu().contiguous().numpy().tobytes()
        h.update(arr)
    return h.hexdigest()


def audit_architecture(obj: Any, *, name: str, trained_passes: int = 0) -> ArchitectureAudit:
    """Classify a recovered Jinn/LDT/TRM module without modifying weights."""
    if isinstance(obj, JinnHead):
        raw = json.dumps(
            {"feature_names": obj.feature_names, "weights": obj.weights, "bias": obj.bias},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        p_count = sum(len(row) for row in obj.weights) + len(obj.bias)
        return ArchitectureAudit(
            name=name,
            module_type="JinnHead",
            is_recurrent=False,
            recurrence_mechanism="none_static_additive_linear",
            hidden_dim=0,
            input_dim=len(obj.feature_names),
            output_dim=3,
            parameter_count=p_count,
            trained_passes=0,
            weight_sha256=sha256(raw).hexdigest(),
            weight_tied_across_loops=False,
            notes="Static additive 3-lane linear scorer (W x + b); zero hidden state or loop transition Jacobian.",
        )
    if isinstance(obj, ValueStudent):
        params = [p for _, p in sorted(obj.named_parameters())]
        return ArchitectureAudit(
            name=name,
            module_type="DualLDT06.ValueStudent",
            is_recurrent=True,
            recurrence_mechanism="shared_gru_cell",
            hidden_dim=int(obj.recurrent.hidden_size),
            input_dim=int(obj.encoder.in_features),
            output_dim=int(obj.readout.out_features),
            parameter_count=sum(p.numel() for p in params),
            trained_passes=int(obj.passes),
            weight_sha256=tensor_sha256(params),
            weight_tied_across_loops=True,
            notes="Genuine weight-tied GRUCell(32,32) iterated T passes over tanh(Linear(77,32)) with Linear(32,1) readout.",
        )
    if isinstance(obj, nn.Module):
        params = [p for _, p in sorted(obj.named_parameters())]
        has_gru = any(isinstance(m, (nn.GRUCell, nn.GRU, nn.LSTMCell, nn.LSTM)) for m in obj.modules())
        mech = "shared_gru_cell" if has_gru else "weight_tied_recurrent_module"
        return ArchitectureAudit(
            name=name,
            module_type=type(obj).__name__,
            is_recurrent=True,
            recurrence_mechanism=mech,
            hidden_dim=int(getattr(obj, "latent_dim", getattr(obj, "d_model", 0))),
            input_dim=int(getattr(obj, "feature_dim", 0)),
            output_dim=int(getattr(obj, "output_dim", 1)),
            parameter_count=sum(p.numel() for p in params),
            trained_passes=int(trained_passes),
            weight_sha256=tensor_sha256(params),
            weight_tied_across_loops=True,
            notes="Frozen nn.Module audited for recurrent state computation.",
        )
    raise TypeError(f"unsupported architecture object: {type(obj)!r}")


@dataclass(frozen=True)
class BPDLoopIntervention:
    """Reversible external intervention applied at selected recurrent passes.

    Modes:
      - ``none``: identity (zero-dose exact parity)
      - ``full_donor``: replace h_t with donor_states[:, t-1, :]
      - ``subspace_donor``: replace projection onto orthonormal basis U [D, r] with donor projection
      - ``additive_steer``: add alpha * delta_vec (or per-row delta_batch) to h_t
      - ``matched_random``: add Haar-random direction matched in exact L2 displacement and radius
      - ``orthogonal_ablate``: zero or damp projection onto basis U [D, r] (scale=0 ablates, scale in (0,1) damps)
      - ``bpd_component_gate``: scale selected SVD/BPD components of W_hh (or W_ih) ONLY on targeted passes
      - ``functional_weight_delta``: add low-rank delta_W_hh [96, 32] active ONLY on targeted passes
    """

    mode: Literal[
        "none",
        "full_donor",
        "subspace_donor",
        "additive_steer",
        "matched_random",
        "orthogonal_ablate",
        "bpd_component_gate",
        "functional_weight_delta",
    ] = "none"
    passes: frozenset[int] | None = None  # 1-indexed pass numbers; None => all passes
    basis: Tensor | None = None           # [D, r] orthonormal columns
    donor_states: Tensor | None = None    # [B, T, D] or [B, D]
    steer_vec: Tensor | None = None       # [D] or [B, D]
    alpha: float = 1.0
    scale: float = 0.0                    # used by orthogonal_ablate / bpd_component_gate
    component_indices: tuple[int, ...] = ()
    component_site: Literal["W_hh", "W_ih"] = "W_hh"
    delta_weight: Tensor | None = None    # [96, 32] for functional_weight_delta
    preserve_radius: bool = False
    target_displacement: Tensor | None = None  # [B] optional exact L2 norm match
    seed: int = 0
    label: str = "clean"


@dataclass(frozen=True)
class AdaptiveHaltConfig:
    """Externally controlled adaptive halting rule selected strictly on dev roots."""

    enabled: bool = False
    min_passes: int = 1
    max_passes: int = 4
    delta_h_tol: float | None = None      # halt when ||h_t - h_{t-1}||_2 <= tol
    delta_y_tol: float | None = None      # halt when |y_t - y_{t-1}| <= tol (scaled readout)
    nuisance_basis: Tensor | None = None  # [D, r] halt/damp if nuisance norm grows above ratio
    nuisance_growth_ratio: float | None = None


@dataclass
class PassTrace:
    """Full loop-indexed trace from one instrumented recurrent forward call."""

    x: Tensor                             # [B, 77]
    encoded_z: Tensor                     # [B, 32]
    states: Tensor                        # [B, T, 32]
    updates: Tensor                       # [B, T, 32] (h_t - h_{t-1})
    reset_gates: Tensor                   # [B, T, 32]
    update_gates: Tensor                  # [B, T, 32]
    new_gates: Tensor                     # [B, T, 32]
    pass_scores_scaled: Tensor            # [B, T]
    pass_scores_unscaled: Tensor          # [B, T] (in trajectory return units)
    final_scores_scaled: Tensor           # [B]
    final_scores_unscaled: Tensor         # [B]
    halted_at_pass: Tensor                # [B] int64 1-indexed pass used per item
    delivered_displacement: Tensor        # [B, T] ||h_t_post - h_t_pre||_2
    pre_radius: Tensor                    # [B, T] ||h_t_pre||_2
    post_radius: Tensor                   # [B, T] ||h_t_post||_2
    ih_component_coeffs: Tensor           # [B, T, C_ih]
    hh_component_coeffs: Tensor           # [B, T, C_hh]
    ih_recon_rel_err: float
    hh_recon_rel_err: float
    weight_sha256_before: str
    weight_sha256_after: str
    param_data_ptrs: dict[str, int]
    jacobians: Tensor | None = None       # [B, T, 32, 32] exact d(h_t)/d(h_{t-1}) when requested


def svd_bpd_factors(weight: Tensor, rank: int | None = None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute float64-exact SVD weight-tied BPD factors (V [d_in, C], U [C, d_out], s [C], delta_W [d_out, d_in])."""
    w64 = weight.detach().cpu().double()
    u_svd, s_svd, vh_svd = torch.linalg.svd(w64, full_matrices=False)
    c = int(s_svd.numel()) if rank is None else min(int(rank), int(s_svd.numel()))
    sqrt_s = s_svd[:c].sqrt()
    v_mat = (vh_svd[:c].T * sqrt_s.unsqueeze(0)).float()
    u_mat = (sqrt_s.unsqueeze(1) * u_svd[:, :c].T).float()
    w_hat = (v_mat @ u_mat).T
    delta_w = (weight.detach().cpu().float() - w_hat).contiguous()
    return v_mat.to(weight.device), u_mat.to(weight.device), s_svd[:c].float().to(weight.device), delta_w.to(weight.device)


def exact_gru_jacobian(
    h_prev: Tensor,
    r: Tensor,
    u: Tensor,
    n: Tensor,
    a_hn: Tensor,
    w_hh: Tensor,
) -> Tensor:
    """Exact analytic state-transition Jacobian J = dh_t / dh_{t-1} of shape [B, D, D]."""
    bsz, d = h_prev.shape
    w_hr = w_hh[0:d, :]      # [D, D]
    w_hz = w_hh[d : 2 * d, :]
    w_hn = w_hh[2 * d : 3 * d, :]

    dr_da = r * (1.0 - r)    # [B, D]
    du_da = u * (1.0 - u)    # [B, D]
    dn_da = 1.0 - n * n      # [B, D]

    # d(r)/dh = diag(dr_da) @ W_hr -> [B, D, D]
    dr_dh = dr_da.unsqueeze(-1) * w_hr.unsqueeze(0)
    du_dh = du_da.unsqueeze(-1) * w_hz.unsqueeze(0)

    # d(r * a_hn)/dh = diag(a_hn) @ dr_dh + diag(r) @ W_hn
    d_rahn_dh = a_hn.unsqueeze(-1) * dr_dh + r.unsqueeze(-1) * w_hn.unsqueeze(0)
    dn_dh = dn_da.unsqueeze(-1) * d_rahn_dh

    eye = torch.eye(d, dtype=h_prev.dtype, device=h_prev.device).unsqueeze(0).expand(bsz, d, d)
    # h_t = (1 - u) * n + u * h_prev
    jac = (
        u.unsqueeze(-1) * eye
        + (h_prev - n).unsqueeze(-1) * du_dh
        + (1.0 - u).unsqueeze(-1) * dn_dh
    )
    return jac


def jvp_vjp_spectral_sketch(
    step_fn: Callable[[Tensor], Tensor],
    h: Tensor,
    *,
    num_vectors: int = 8,
    power_iters: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    """Matrix-free JVP/VJP spectral sketch for larger recurrent modules (e.g. d=64, 256).

    Estimates top singular value (spectral norm) via JVP/VJP power iteration and
    Frobenius norm / effective stable rank via Hutchinson probes.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    h0 = h.detach().clone().requires_grad_(True)
    flat_dim = h0.numel()
    # Power iteration for sigma_max using VJP (reverse) + JVP (forward via autograd double-backward or finite diff)
    v = torch.randn(h0.shape, generator=gen, dtype=h0.dtype).to(h0.device)
    v = v / (v.norm() + 1e-12)
    sigma_est = 0.0
    for _ in range(power_iters):
        # JVP: u = J v
        _, jv = torch.autograd.functional.jvp(step_fn, (h0.detach(),), (v,), create_graph=False)
        norm_jv = float(jv.norm().item())
        if norm_jv < 1e-12:
            sigma_est = 0.0
            break
        u = jv / norm_jv
        # VJP: w = J^T u
        _, jtu = torch.autograd.functional.vjp(step_fn, (h0.detach(),), u, create_graph=False)
        norm_jtu = float(jtu[0].norm().item())
        sigma_est = norm_jtu
        if norm_jtu < 1e-12:
            break
        v = jtu[0] / norm_jtu

    # Hutchinson Frobenius^2 sketch: E[||J g||^2] = ||J||_F^2
    frob_sq_samples = []
    for _ in range(num_vectors):
        g = torch.randn(h0.shape, generator=gen, dtype=h0.dtype).to(h0.device)
        _, jg = torch.autograd.functional.jvp(step_fn, (h0.detach(),), (g,), create_graph=False)
        frob_sq_samples.append(float((jg * jg).sum().item()))
    frob_sq = sum(frob_sq_samples) / max(1, len(frob_sq_samples))
    stable_rank = frob_sq / (sigma_est * sigma_est + 1e-12) if sigma_est > 0 else 0.0
    return {
        "dim": flat_dim,
        "sigma_max_sketch": float(sigma_est),
        "frobenius_sketch": float(math.sqrt(max(0.0, frob_sq))),
        "stable_rank_sketch": float(stable_rank),
        "num_probes": int(num_vectors),
        "power_iters": int(power_iters),
    }


def effective_rank_from_singulars(singular_values: Tensor) -> float:
    """Roy-Vetterli spectral entropy effective rank exp(-sum p_i log p_i)."""
    s2 = singular_values.detach().double().pow(2)
    tot = float(s2.sum().item())
    if tot <= 1e-18:
        return 0.0
    p = s2 / tot
    p = p[p > 1e-18]
    ent = float(-(p * torch.log(p)).sum().item())
    return float(math.exp(ent))


def principal_angles_deg(basis_a: Tensor, basis_b: Tensor) -> list[float]:
    """Principal angles (degrees) between column spaces of basis_a and basis_b."""
    qa, _ = torch.linalg.qr(basis_a.detach().double().cpu(), mode="reduced")
    qb, _ = torch.linalg.qr(basis_b.detach().double().cpu(), mode="reduced")
    sv = torch.linalg.svdvals(qa.T @ qb).clamp(0.0, 1.0)
    return [float(math.degrees(math.acos(float(c)))) for c in sv]


class InstrumentedValueStudent:
    """Zero-drift weightprint & causal intervention wrapper around a frozen ValueStudent.

    Never mutates the wrapped model's parameters. When run with default clean
    intervention (`mode='none'`), output matches `model(x, passes=passes)` bit-for-bit
    up to float32 associative rounding (< 1e-6).
    """

    def __init__(
        self,
        model: ValueStudent,
        *,
        name: str = "value_student",
        bpd_rank: int = 32,
        scale: float = SCALE,
    ) -> None:
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.name = name
        self.scale = float(scale)
        self.hidden_dim = int(model.recurrent.hidden_size)
        self.bpd_rank = min(int(bpd_rank), self.hidden_dim)

        # Freeze exact parameter SHA-256 and SVD-BPD factors for shared weight-tied GRU matrices
        self._params_sorted = [p for _, p in sorted(model.named_parameters())]
        self.weight_sha256 = tensor_sha256(self._params_sorted)
        self.param_ptrs = {k: int(p.data_ptr()) for k, p in sorted(model.named_parameters())}

        w_ih = model.recurrent.weight_ih.detach()  # [96, 32]
        w_hh = model.recurrent.weight_hh.detach()  # [96, 32]
        self.V_ih, self.U_ih, self.S_ih, self.Delta_ih = svd_bpd_factors(w_ih, self.bpd_rank)
        self.V_hh, self.U_hh, self.S_hh, self.Delta_hh = svd_bpd_factors(w_hh, self.bpd_rank)
        self.ih_recon_rel_err = float(self.Delta_ih.norm().item() / (w_ih.norm().item() + 1e-12))
        self.hh_recon_rel_err = float(self.Delta_hh.norm().item() / (w_hh.norm().item() + 1e-12))

    @staticmethod
    def from_checkpoint(path: Path, *, bpd_rank: int = 32) -> tuple[InstrumentedValueStudent, dict[str, Any]]:
        record = json.loads(path.read_text(encoding="utf-8"))
        m = ValueStudent(int(record["passes"]))
        m.load_state_dict(
            {k: torch.tensor(v, dtype=torch.float32) for k, v in record["state_dict"].items()}
        )
        m.eval()
        return InstrumentedValueStudent(m, name=path.stem, bpd_rank=bpd_rank), record

    def _effective_gru_weights(
        self,
        pass_idx: int,
        iv: BPDLoopIntervention,
    ) -> tuple[Tensor, Tensor]:
        """Return (W_ih, W_hh) for 1-indexed pass_idx with optional pass-specific functional weight hook."""
        w_ih = self.model.recurrent.weight_ih
        w_hh = self.model.recurrent.weight_hh
        active = iv.passes is None or pass_idx in iv.passes
        if not active or iv.mode not in ("bpd_component_gate", "functional_weight_delta"):
            return w_ih, w_hh
        if iv.mode == "functional_weight_delta":
            if iv.delta_weight is None:
                return w_ih, w_hh
            dw = iv.delta_weight.to(device=w_hh.device, dtype=w_hh.dtype)
            if iv.component_site == "W_ih":
                return w_ih + iv.alpha * dw, w_hh
            return w_ih, w_hh + iv.alpha * dw
        # bpd_component_gate: scale selected weight-tied BPD components on targeted pass only
        if not iv.component_indices:
            return w_ih, w_hh
        if iv.component_site == "W_ih":
            mask = torch.ones(self.V_ih.shape[1], device=w_ih.device, dtype=w_ih.dtype)
            for idx in iv.component_indices:
                mask[idx] = float(iv.scale)
            w_ih_mod = (self.V_ih * mask.unsqueeze(0) @ self.U_ih).T + self.Delta_ih
            return w_ih_mod, w_hh
        mask = torch.ones(self.V_hh.shape[1], device=w_hh.device, dtype=w_hh.dtype)
        for idx in iv.component_indices:
            mask[idx] = float(iv.scale)
        w_hh_mod = (self.V_hh * mask.unsqueeze(0) @ self.U_hh).T + self.Delta_hh
        return w_ih, w_hh_mod

    def _apply_state_intervention(
        self,
        h_pre: Tensor,
        pass_idx: int,
        iv: BPDLoopIntervention,
    ) -> Tensor:
        active = iv.passes is None or pass_idx in iv.passes
        if not active or iv.mode in ("none", "bpd_component_gate", "functional_weight_delta"):
            return h_pre

        bsz, d = h_pre.shape
        device, dtype = h_pre.device, h_pre.dtype

        if iv.mode == "full_donor":
            if iv.donor_states is None:
                raise ValueError("full_donor requires donor_states")
            donor = iv.donor_states[:, pass_idx - 1, :] if iv.donor_states.ndim == 3 else iv.donor_states
            h_post = h_pre + iv.alpha * (donor.to(device=device, dtype=dtype) - h_pre)
        elif iv.mode == "subspace_donor":
            if iv.donor_states is None or iv.basis is None:
                raise ValueError("subspace_donor requires donor_states and basis")
            donor = iv.donor_states[:, pass_idx - 1, :] if iv.donor_states.ndim == 3 else iv.donor_states
            donor = donor.to(device=device, dtype=dtype)
            u = iv.basis.to(device=device, dtype=dtype)  # [D, r] orthonormal
            diff = donor - h_pre
            proj = (diff @ u) @ u.T
            h_post = h_pre + iv.alpha * proj
        elif iv.mode == "additive_steer":
            if iv.steer_vec is None:
                raise ValueError("additive_steer requires steer_vec")
            vec = iv.steer_vec.to(device=device, dtype=dtype)
            if vec.ndim == 1:
                vec = vec.unsqueeze(0).expand(bsz, d)
            h_post = h_pre + iv.alpha * vec
        elif iv.mode == "orthogonal_ablate":
            if iv.basis is None:
                raise ValueError("orthogonal_ablate requires basis")
            u = iv.basis.to(device=device, dtype=dtype)
            proj = (h_pre @ u) @ u.T
            h_post = h_pre + (float(iv.scale) - 1.0) * proj
        elif iv.mode == "matched_random":
            # Exact L2 displacement & optional sphere-radius matched random direction orthogonal to iv.basis (if given)
            gen = torch.Generator(device="cpu").manual_seed(int(iv.seed) + 1009 * pass_idx)
            rand = torch.randn((bsz, d), generator=gen, dtype=torch.float64)
            if iv.basis is not None:
                u64 = iv.basis.detach().cpu().double()
                rand = rand - (rand @ u64) @ u64.T
            if iv.target_displacement is not None:
                disp = iv.target_displacement.detach().cpu().double().clamp(min=0.0)
            else:
                disp = torch.full((bsz,), abs(float(iv.alpha)), dtype=torch.float64)
            if iv.preserve_radius:
                # Choose direction orthogonal to h_pre (and basis) if feasible so radius is matched via chord geometry
                h64 = h_pre.detach().cpu().double()
                r_norm = h64.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                h_hat = h64 / r_norm
                rand = rand - (rand * h_hat).sum(dim=-1, keepdim=True) * h_hat
                if iv.basis is not None:
                    u64 = iv.basis.detach().cpu().double()
                    # Re-orthogonalize once against basis + h_hat (Gram-Schmidt)
                    rand = rand - (rand @ u64) @ u64.T
                rand_hat = rand / rand.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                # Exact chord on sphere of radius R: ||h' - h|| = disp and ||h'|| = R (when disp <= 2R)
                rad = r_norm.squeeze(-1)
                ratio = (disp / (2.0 * rad)).clamp(0.0, 0.999999)
                sin_half = ratio
                cos_theta = 1.0 - 2.0 * sin_half * sin_half
                sin_theta = (1.0 - cos_theta * cos_theta).clamp(min=0.0).sqrt()
                h_post64 = (
                    (cos_theta * rad).unsqueeze(-1) * h_hat
                    + (sin_theta * rad).unsqueeze(-1) * rand_hat
                )
                return h_post64.to(device=device, dtype=dtype)
            rand_hat = rand / rand.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            h_post = h_pre + (disp.unsqueeze(-1) * rand_hat).to(device=device, dtype=dtype)
            return h_post
        else:
            raise ValueError(f"unknown intervention mode: {iv.mode!r}")

        if iv.preserve_radius:
            pre_r = h_pre.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            post_r = h_post.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            h_post = h_post * (pre_r / post_r)
        return h_post

    @torch.no_grad()
    def trace(
        self,
        x: Tensor,
        *,
        passes: int | None = None,
        intervention: BPDLoopIntervention | None = None,
        halt: AdaptiveHaltConfig | None = None,
        compute_jacobians: bool = False,
    ) -> PassTrace:
        """Run frozen ValueStudent with complete loop-by-loop telemetry and optional interventions."""
        iv = intervention or BPDLoopIntervention()
        ht = halt or AdaptiveHaltConfig()
        t_steps = int(self.model.passes if passes is None else passes)
        if ht.enabled:
            t_steps = max(t_steps, int(ht.max_passes))
        if t_steps < 1:
            raise ValueError("passes must be >= 1")

        if x.ndim == 1:
            x = x.unsqueeze(0)
        x = x.to(dtype=torch.float32)
        bsz = x.shape[0]
        d = self.hidden_dim

        w_sha_before = tensor_sha256(self._params_sorted)
        z = torch.tanh(self.model.encoder(x))
        h = torch.zeros_like(z)
        b_ih = self.model.recurrent.bias_ih
        b_hh = self.model.recurrent.bias_hh

        states_list: list[Tensor] = []
        updates_list: list[Tensor] = []
        r_list: list[Tensor] = []
        u_list: list[Tensor] = []
        n_list: list[Tensor] = []
        scores_list: list[Tensor] = []
        disp_list: list[Tensor] = []
        pre_r_list: list[Tensor] = []
        post_r_list: list[Tensor] = []
        ih_c_list: list[Tensor] = []
        hh_c_list: list[Tensor] = []
        jac_list: list[Tensor] = []

        # Adaptive halting trackers
        halted = torch.zeros(bsz, dtype=torch.bool, device=x.device)
        halted_at = torch.full((bsz,), t_steps, dtype=torch.long, device=x.device)
        final_h = torch.zeros_like(h)
        prev_y: Tensor | None = None
        prev_nuis: Tensor | None = None

        for step_idx in range(1, t_steps + 1):
            w_ih, w_hh = self._effective_gru_weights(step_idx, iv)
            # Record weight-tied BPD component coefficients before linear transform
            ih_c_list.append(z @ self.V_ih)
            hh_c_list.append(h @ self.V_hh)

            gi = z @ w_ih.T + b_ih
            gh = h @ w_hh.T + b_hh
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r_gate = torch.sigmoid(i_r + h_r)
            u_gate = torch.sigmoid(i_z + h_z)
            n_gate = torch.tanh(i_n + r_gate * h_n)
            h_pre = (1.0 - u_gate) * n_gate + u_gate * h

            if compute_jacobians:
                jac_list.append(exact_gru_jacobian(h, r_gate, u_gate, n_gate, h_n, w_hh))

            h_post = self._apply_state_intervention(h_pre, step_idx, iv)
            disp = (h_post - h_pre).norm(dim=-1)
            pre_r = h_pre.norm(dim=-1)
            post_r = h_post.norm(dim=-1)
            dh = h_post - h
            y_scaled = self.model.readout(h_post).squeeze(-1)

            states_list.append(h_post)
            updates_list.append(dh)
            r_list.append(r_gate)
            u_list.append(u_gate)
            n_list.append(n_gate)
            scores_list.append(y_scaled)
            disp_list.append(disp)
            pre_r_list.append(pre_r)
            post_r_list.append(post_r)

            if ht.enabled and step_idx >= ht.min_passes:
                should_halt = torch.zeros(bsz, dtype=torch.bool, device=x.device)
                if ht.delta_h_tol is not None:
                    should_halt = should_halt | (dh.norm(dim=-1) <= float(ht.delta_h_tol))
                if ht.delta_y_tol is not None and prev_y is not None:
                    should_halt = should_halt | ((y_scaled - prev_y).abs() <= float(ht.delta_y_tol))
                if ht.nuisance_basis is not None and ht.nuisance_growth_ratio is not None:
                    ub = ht.nuisance_basis.to(device=x.device, dtype=h_post.dtype)
                    nuis_norm = (h_post @ ub).norm(dim=-1)
                    if prev_nuis is not None:
                        should_halt = should_halt | (
                            nuis_norm > float(ht.nuisance_growth_ratio) * (prev_nuis + 1e-6)
                        )
                    prev_nuis = nuis_norm
                if step_idx >= ht.max_passes:
                    should_halt = torch.ones(bsz, dtype=torch.bool, device=x.device)
                newly_halted = should_halt & (~halted)
                if newly_halted.any():
                    final_h[newly_halted] = h_post[newly_halted]
                    halted_at[newly_halted] = step_idx
                    halted = halted | newly_halted

            prev_y = y_scaled
            h = h_post

        if not ht.enabled:
            final_h = h
            halted_at = torch.full((bsz,), t_steps, dtype=torch.long, device=x.device)
        elif (~halted).any():
            final_h[~halted] = h[~halted]

        final_scaled = self.model.readout(final_h).squeeze(-1)
        pass_scores_scaled = torch.stack(scores_list, dim=1)
        w_sha_after = tensor_sha256(self._params_sorted)
        if w_sha_before != w_sha_after or w_sha_before != self.weight_sha256:
            raise AssertionError("frozen model parameters mutated during instrumented trace")

        return PassTrace(
            x=x,
            encoded_z=z,
            states=torch.stack(states_list, dim=1),
            updates=torch.stack(updates_list, dim=1),
            reset_gates=torch.stack(r_list, dim=1),
            update_gates=torch.stack(u_list, dim=1),
            new_gates=torch.stack(n_list, dim=1),
            pass_scores_scaled=pass_scores_scaled,
            pass_scores_unscaled=pass_scores_scaled * self.scale,
            final_scores_scaled=final_scaled,
            final_scores_unscaled=final_scaled * self.scale,
            halted_at_pass=halted_at,
            delivered_displacement=torch.stack(disp_list, dim=1),
            pre_radius=torch.stack(pre_r_list, dim=1),
            post_radius=torch.stack(post_r_list, dim=1),
            ih_component_coeffs=torch.stack(ih_c_list, dim=1),
            hh_component_coeffs=torch.stack(hh_c_list, dim=1),
            ih_recon_rel_err=self.ih_recon_rel_err,
            hh_recon_rel_err=self.hh_recon_rel_err,
            weight_sha256_before=w_sha_before,
            weight_sha256_after=w_sha_after,
            param_data_ptrs=dict(self.param_ptrs),
            jacobians=torch.stack(jac_list, dim=1) if compute_jacobians else None,
        )
