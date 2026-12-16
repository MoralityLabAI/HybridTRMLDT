"""BPD Mechanistic Training-Steering Controllers for TRM & LDT Training Benches.

Implements 11 directly comparable, paired-init, matched-batch training arms plus
closed-loop adaptive BPD curriculum and combo steering:

  S0_baseline               Standard AdamW + full BPTT deep supervision (R14 recipe)
  S1_naive_donor_steer      Frozen early-step donor-patch aux loss on z (reproduces RP03/NCG-02)
  S2_protected_bpd_steer    Online-refreshed, receiver-protected (target CE + unaffected KL),
                            norm-anchored (||g_aux|| = gamma ||g_task||) BPD steering
  S2_ctrl_rotated_sham      Exact matched-norm, matched-chord random orthogonal rotation sham
  S3a_svd_denoise_update    Gauge-invariant sign-canonicalized physical SVD rank-r update denoising
  S3b_svd_dose_matched      Same rank-r physical SVD direction rescaled to full ||Delta W||_F
  S3_ctrl_random_lowrank    Exact matched-rank, matched-norm random orthonormal subspace sham
  S4_transported_stability  Cross-pass transported Jacobian contraction + fixed-point consistency
                            steering (norm-anchored to gamma ||g_task||) for depth extrapolation
  S4_ctrl_visit_local       Matched norm-anchored visit-local state/weight regularization control
  S5_v2c_sparse_dict        BPD v2c shared-component dictionary + proximal group-lasso + coherence
  S5_ctrl_v2c_unpenalized   Identical v2c dictionary parameterization with zero sparsity/coherence

  Adaptive / Combo arms (Campaign 3):
  S6_bpd_adaptive_curr      Closed-loop BPD z_excess + stable_rank triggered curriculum shift
  S6_ctrl_loss_adaptive     Loss-only adaptive curriculum shift control
  S6_ctrl_shuffled_sched    Exact-multiset shuffled curriculum schedule control
  S7_combo_steer            Combined top orthogonal mechanisms (configurable)
"""

from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.trm_foundry.datasets import ReasoningExample

from .bpd_engine import (
    canonical_svd_project,
    diff_sphere_steer,
    evaluate_bpd_diagnostics,
    evaluate_depth_extrapolation,
    random_subspace_project,
)
from .models import BaseBenchModel, BenchModelSpec, LDTBenchModel, build_bench_model
from .tasks import BenchDatasetBundle, collate_to_device

ALL_STEERING_ARMS = (
    "S0_baseline",
    "S1_naive_donor_steer",
    "S2_protected_bpd_steer",
    "S2_ctrl_rotated_sham",
    "S3a_svd_denoise_update",
    "S3b_svd_dose_matched",
    "S3_ctrl_random_lowrank",
    "S4_transported_stability",
    "S4_ctrl_visit_local",
    "S5_v2c_sparse_dict",
    "S5_ctrl_v2c_unpenalized",
)


@dataclass(frozen=True)
class SteeringTrainConfig:
    arm: str = "S0_baseline"
    steps: int = 200
    batch_size: int = 64
    lr: float = 2e-3
    weight_decay: float = 1e-2
    grad_clip: float = 1.0
    warmup_steps: int = 20
    # Auxiliary steering budgets (SLT-BPD-04 norm anchoring)
    aux_gamma: float = 0.25          # ||g_aux|| <= aux_gamma * ||g_task||
    aux_start_step: int = 15         # warm up base representations before state steering
    aux_every: int = 2               # apply state/transport aux every k steps for speed & cleanliness
    protected_kl_weight: float = 1.5 # mu weight on unaffected_mask KL (Goodfire INK-BPD-06 Eq.)
    steer_angle_frac: float = 0.55
    steer_ldt_lattice: bool = True   # toggle direct additive log_a perturbation on LDT (set False for z-only)
    # S3 physical SVD update filtering knobs
    svd_rank: int = 8
    svd_start_step: int = 20
    # S4 transported stability knobs
    transport_eps: float = 0.15
    transport_target_rho: float = 0.85
    # S5 v2c dictionary sparsity knobs
    v2c_lambda_sparse: float = 5e-3
    v2c_lambda_coh: float = 1e-2
    v2c_prox_threshold: float = 1e-4
    # LDT soft lattice supervision weight (no blank-0 corruption per TF-02H)
    ldt_lattice_aux_weight: float = 0.20
    # Combo flags (for S7_combo_steer)
    combo_svd_denoise: bool = True
    combo_transport_stab: bool = True
    combo_protected_state: bool = False
    combo_v2c_dict: bool = False
    # Logging / eval schedule
    eval_steps: tuple[int, ...] = (0, 50, 100, 150, 200)
    eval_depths: tuple[int, ...] = (1, 2, 4, 6, 8, 12)
    run_post_bpd: bool = True
    run_weight_ablation: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_task_loss(
    model: BaseBenchModel,
    out: Any,
    batch: dict[str, torch.Tensor],
    *,
    ldt_lattice_aux_weight: float = 0.20,
) -> torch.Tensor:
    """R14 full-BPTT uniform deep-supervision loss on final targets (no blank-0 corruption)."""
    logits_list = out.logits_per_step
    S = len(logits_list)
    mask = batch["loss_mask"]  # [B, L]
    denom = mask.sum().clamp_min(1.0)
    tgt = batch["target_ids"]

    total_ce = logits_list[0].new_zeros(())
    for logits in logits_list:
        ce_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none")
        total_ce = total_ce + (ce_tok.view_as(mask) * mask).sum() / denom
    loss = total_ce / float(S)

    # For LDT: explicit monotone lattice soundness + progressive narrowing (TF-02H):
    # - Never eliminate gold token at any pass (soft -log a_{s, gold})
    # - Never force blank-token 0 on un-deduced cells!
    if isinstance(model, LDTBenchModel) and out.lattice_probs_per_step and ldt_lattice_aux_weight > 0.0:
        lat_loss = loss.new_zeros(())
        for s, a_s in enumerate(out.lattice_probs_per_step):
            # Weight later passes slightly more so early passes can keep multi-candidate superpositions
            w_s = float(s + 1) / float(S * (S + 1) / 2.0)
            gold_p = a_s.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).clamp_min(1e-6)
            step_nll = (-torch.log(gold_p) * mask).sum() / denom
            lat_loss = lat_loss + w_s * step_nll
        loss = loss + float(ldt_lattice_aux_weight) * lat_loss
    return loss


def _grad_vector_norm(grads: list[torch.Tensor | None]) -> torch.Tensor:
    sq: torch.Tensor | None = None
    for g in grads:
        if g is not None:
            v = g.float().pow(2).sum()
            sq = v if sq is None else sq + v
    if sq is None:
        return torch.tensor(0.0)
    return sq.sqrt()


def combine_norm_anchored_gradients(
    params: list[nn.Parameter],
    task_grads: list[torch.Tensor | None],
    aux_grads: list[torch.Tensor | None],
    gamma: float,
) -> dict[str, float]:
    """SLT-BPD-04 exact gradient-norm anchoring: ``g_total = g_task + scale * g_aux``
    where ``||scale * g_aux||_2 = min(||g_aux||_2, gamma * ||g_task||_2)`` (or exact ratio ``gamma``
    whenever ``||g_aux|| > 1e-8`` so treated & sham arms receive identical auxiliary norm!).
    """
    t_norm = float(_grad_vector_norm(task_grads).item())
    a_norm = float(_grad_vector_norm(aux_grads).item())
    if a_norm > 1e-8 and t_norm > 1e-8 and gamma > 0.0:
        scale = (float(gamma) * t_norm) / a_norm
    else:
        scale = 0.0

    cos_num = 0.0
    for p, gt, ga in zip(params, task_grads, aux_grads):
        if gt is None and ga is None:
            p.grad = None
        elif gt is not None and ga is None:
            p.grad = gt.to(dtype=p.dtype).contiguous()
        elif gt is None and ga is not None:
            p.grad = (ga * scale).to(dtype=p.dtype).contiguous()
        else:
            assert gt is not None and ga is not None
            cos_num += float((gt.float() * ga.float()).sum().item())
            p.grad = (gt + scale * ga).to(dtype=p.dtype).contiguous()

    cos = cos_num / max(t_norm * a_norm, 1e-12) if (t_norm > 1e-8 and a_norm > 1e-8) else 0.0
    delivered_ratio = (scale * a_norm) / max(t_norm, 1e-12) if t_norm > 1e-8 else 0.0
    return {
        "task_grad_norm": t_norm,
        "aux_grad_norm_raw": a_norm,
        "aux_scale": scale,
        "delivered_aux_ratio": delivered_ratio,
        "task_aux_cosine": cos,
    }


def _make_batch_donor_pairing(batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Circular-shift batch into distinct donor pairs and compute ``target_mask`` & ``unaffected_mask``."""
    B = batch["input_ids"].shape[0]
    perm = torch.roll(torch.arange(B, device=batch["input_ids"].device), shifts=-1, dims=0)
    sup = batch["loss_mask"] > 0.5
    rec_t = batch["target_ids"]
    don_t = rec_t[perm]
    t_mask = (sup & (rec_t != don_t)).float()
    u_mask = (sup & (rec_t == don_t)).float()
    return perm, t_mask, u_mask


def _compute_state_steering_aux_loss(
    model: BaseBenchModel,
    batch: dict[str, torch.Tensor],
    clean_out: Any,
    cfg: SteeringTrainConfig,
    *,
    mode: str,  # "naive_frozen" | "protected" | "rotated_sham"
    frozen_proj: torch.Tensor | None,
    gen: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Compute counterfactual donor state-steering auxiliary loss (+ extra forward pass count)."""
    perm, t_mask, u_mask = _make_batch_donor_pairing(batch)
    S = model.spec.supervision_steps
    p_step = max(0, S // 2 - 1)  # mid-recursion steering site (step 1 for S=4)

    z_clean = clean_out.z_states[p_step]
    don_z = z_clean[perm].detach()
    rec_z = z_clean.detach()

    if mode == "naive_frozen":
        # RP03 / NCG-02 reproduction: project donor displacement onto a static frozen early subspace
        delta = don_z - rec_z
        if frozen_proj is not None:
            # frozen_proj: [D, k] orthonormal basis frozen at warmup
            delta = (delta @ frozen_proj) @ frozen_proj.T
        target_vec = rec_z + delta
    elif mode == "protected":
        # Online-refreshed full causal donor direction in z
        target_vec = don_z
    elif mode == "rotated_sham":
        # Exact matched-chord random orthogonal direction!
        rand_dir = torch.randn(z_clean.shape, device=z_clean.device, dtype=z_clean.dtype, generator=gen)
        target_vec = rand_dir
    else:
        raise ValueError(f"Unknown state steering mode: {mode}")

    # Also prepare LDT lattice channel steering if LDT + protected mode + steer_ldt_lattice enabled
    use_ldt_a = (
        isinstance(model, LDTBenchModel)
        and mode == "protected"
        and bool(cfg.steer_ldt_lattice)
        and bool(clean_out.y_or_a_states)
    )
    don_log_a = clean_out.y_or_a_states[p_step][perm].detach().clamp(min=-12.0) if use_ldt_a else None

    def hook(s: int, kind: str, h: torch.Tensor) -> torch.Tensor:
        if s == p_step and kind == "z":
            return diff_sphere_steer(h, target_vec, angle_frac=cfg.steer_angle_frac)
        if use_ldt_a and s == p_step and kind == "a" and don_log_a is not None:
            # Gentle donor nudge on explicit lattice state alongside z
            return h + 0.25 * (don_log_a - h.detach().clamp(min=-12.0))
        return h

    steered_out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        supervision_steps=S,
        capture_states=False,
        intervention_fn=hook,
    )

    steered_logits = steered_out.final_logits
    clean_logits_det = clean_out.final_logits.detach()
    don_targets = batch["target_ids"][perm]

    # Targeted donor CE on changed positions (`t_mask`)
    t_denom = t_mask.sum().clamp_min(1.0)
    ce_don = F.cross_entropy(
        steered_logits.reshape(-1, steered_logits.shape[-1]),
        don_targets.reshape(-1),
        reduction="none",
    ).view_as(t_mask)
    loss_target = (ce_don * t_mask).sum() / t_denom

    if mode == "naive_frozen":
        # Unprotected! No KL shield on unaffected cells (reproduces RP03/RP04 collateral corruption)
        return loss_target, steered_out.recursive_forward_passes

    # Receiver-protected readout shield on unaffected positions (`u_mask`) — Goodfire INK-BPD-06 Eq.
    u_denom = u_mask.sum().clamp_min(1.0)
    p_clean = F.softmax(clean_logits_det.float(), dim=-1)
    log_q = F.log_softmax(steered_logits.float(), dim=-1)
    kl_tok = torch.where(p_clean > 1e-12, p_clean * (p_clean.clamp_min(1e-12).log() - log_q), torch.zeros_like(p_clean)).sum(dim=-1)
    loss_protect = (kl_tok * u_mask).sum() / u_denom

    # Cross-pass consistency term: steered pass S-1 should agree with steered final pass S
    if S >= 2:
        p_s_final = F.softmax(steered_logits.detach().float(), dim=-1)
        log_q_d = F.log_softmax(steered_out.logits_per_step[-2].float(), dim=-1)
        kl_depth = torch.where(p_s_final > 1e-12, p_s_final * (p_s_final.clamp_min(1e-12).log() - log_q_d), torch.zeros_like(p_s_final)).sum(dim=-1)
        loss_depth = (kl_depth * batch["loss_mask"]).sum() / batch["loss_mask"].sum().clamp_min(1.0)
    else:
        loss_depth = loss_target.new_zeros(())

    total_aux = loss_target + float(cfg.protected_kl_weight) * loss_protect + 0.25 * loss_depth
    return total_aux, steered_out.recursive_forward_passes


def _compute_transport_stability_aux_loss(
    model: BaseBenchModel,
    batch: dict[str, torch.Tensor],
    clean_out: Any,
    cfg: SteeringTrainConfig,
    *,
    visit_local_only: bool,
    gen: torch.Generator,
) -> tuple[torch.Tensor, int]:
    """Cross-pass transported Jacobian contraction & fixed-point stability steering (S4).

    When ``visit_local_only=False``:
      1. Injects a small random tangent perturbation ``eps * v`` into ``z`` at mid-pass ``p=1``,
         transports it through the REMAINING recurrent passes ``p=2..S-1`` via full shared-weight
         continuation, and penalizes excess amplification ``max(0, ||z_S' - z_S|| / ||eps*v|| - rho)^2``
         PLUS readout drift ``KL(p_clean || p_pert)`` on the final pass!
      2. Adds fixed-point contraction loss ``||z_S - z_{S-1}||^2`` + ``KL(p_S || p_{S-1})`` so
         unrolling to unseen depths ``S=6, 8, 12`` stays inside a contractive basin!

    When ``visit_local_only=True`` (control ``S4_ctrl_visit_local``):
      Drops cross-pass transport completely and only penalizes single-pass norm growth / single-step
      local Lipschitz sensitivity at pass 1 (no multi-pass continuation!).
    """
    S = model.spec.supervision_steps
    mask = batch["loss_mask"]  # [B, L]
    denom = mask.sum().clamp_min(1.0)
    p_step = max(0, S // 2 - 1)

    z_mid = clean_out.z_states[p_step]
    v = torch.randn(z_mid.shape, device=z_mid.device, dtype=z_mid.dtype, generator=gen)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    eps = float(cfg.transport_eps) * z_mid.detach().norm(dim=-1, keepdim=True).clamp_min(1.0)
    pert_delta = eps * v

    if visit_local_only:
        # Visit-local control: single-pass local state-norm + single-pass local output sensitivity
        z_local = z_mid.detach() + pert_delta
        x_emb = model.embed_problem(batch["input_ids"], task_ids=batch["task_ids"])
        if isinstance(model, LDTBenchModel):
            a_emb = model.lattice_emb(clean_out.lattice_probs_per_step[p_step].detach())
            out_clean_1 = model.net(x_emb + a_emb + z_mid, attn_mask=batch["attn_mask"], pass_idx=p_step)
            out_pert_1 = model.net(x_emb + a_emb + z_local, attn_mask=batch["attn_mask"], pass_idx=p_step)
        else:
            y_mid = clean_out.y_or_a_states[p_step].detach()
            out_clean_1 = model.net(x_emb + y_mid + z_mid, attn_mask=batch["attn_mask"], pass_idx=p_step)
            out_pert_1 = model.net(x_emb + y_mid + z_local, attn_mask=batch["attn_mask"], pass_idx=p_step)
        ratio = (out_pert_1 - out_clean_1).norm(dim=-1, keepdim=True) / pert_delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        lip_pen = F.relu(ratio - float(cfg.transport_target_rho)).pow(2).mean()
        return lip_pen, 2

    # Full multi-pass transported continuation from p_step -> S-1
    def hook(s: int, kind: str, h: torch.Tensor) -> torch.Tensor:
        if s == p_step and kind == "z":
            return h + pert_delta
        return h

    pert_out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        supervision_steps=S,
        capture_states=True,
        intervention_fn=hook,
    )

    # 1. Cross-pass transported Jacobian gain bound: ||z_S' - z_S|| / ||pert_delta|| <= rho
    trans_ratio = (pert_out.final_z - clean_out.final_z).norm(dim=-1, keepdim=True) / pert_delta.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-6)
    loss_contraction = F.relu(trans_ratio - float(cfg.transport_target_rho)).pow(2).mean()

    # 2. Transported readout stability: perturbation in z_mid should not destabilize converged readout
    p_clean = F.softmax(clean_out.final_logits.detach().float(), dim=-1)
    log_q_tr = F.log_softmax(pert_out.final_logits.float(), dim=-1)
    kl_trans = torch.where(p_clean > 1e-12, p_clean * (p_clean.clamp_min(1e-12).log() - log_q_tr), torch.zeros_like(p_clean)).sum(dim=-1)
    loss_readout_stab = (kl_trans * mask).sum() / denom

    # 3. Late-pass fixed-point consistency: encourage z_S ~= z_{S-1} and logits_S ~= logits_{S-1}
    if S >= 2:
        fp_z = (clean_out.z_states[-1] - clean_out.z_states[-2].detach()).pow(2).mean()
        p_s_last = F.softmax(clean_out.logits_per_step[-1].detach().float(), dim=-1)
        log_q_fp = F.log_softmax(clean_out.logits_per_step[-2].float(), dim=-1)
        kl_fp = torch.where(p_s_last > 1e-12, p_s_last * (p_s_last.clamp_min(1e-12).log() - log_q_fp), torch.zeros_like(p_s_last)).sum(dim=-1)
        loss_fp = 0.1 * fp_z + (kl_fp * mask).sum() / denom
    else:
        loss_fp = loss_contraction.new_zeros(())

    return loss_contraction + 0.5 * loss_readout_stab + 0.5 * loss_fp, pert_out.recursive_forward_passes


def _lr_for_step(step: int, cfg: SteeringTrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * float(step + 1) / float(max(1, cfg.warmup_steps))
    prog = float(step - cfg.warmup_steps) / float(max(1, cfg.steps - cfg.warmup_steps))
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))


def _select_curriculum_indices(
    train_examples: list[ReasoningExample],
    phase: str,  # "uniform" | "scaffold_easy" | "refine_hard"
    batch_size: int,
    rng: random.Random,
) -> list[int]:
    n = len(train_examples)
    if phase == "uniform":
        return [rng.randrange(n) for _ in range(batch_size)]
    easy_idx = [i for i, e in enumerate(train_examples) if e.difficulty_tier == "easy"]
    med_idx = [i for i, e in enumerate(train_examples) if e.difficulty_tier == "medium"]
    hard_idx = [i for i, e in enumerate(train_examples) if e.difficulty_tier == "hard"]
    if not easy_idx or not hard_idx:
        return [rng.randrange(n) for _ in range(batch_size)]
    chosen: list[int] = []
    for _ in range(batch_size):
        u = rng.random()
        if phase == "scaffold_easy":
            # 60% easy, 30% medium, 10% hard while causal scaffold crystallizes
            pool = easy_idx if u < 0.60 else (med_idx if (u < 0.90 and med_idx) else hard_idx)
        else:
            # 15% easy, 30% medium, 55% hard once causal circuit is formed!
            pool = hard_idx if u < 0.55 else (med_idx if (u < 0.85 and med_idx) else easy_idx)
        chosen.append(rng.choice(pool))
    return chosen


def train_and_evaluate_arm(
    base_spec: BenchModelSpec,
    bundle: BenchDatasetBundle,
    cfg: SteeringTrainConfig,
    *,
    seed: int,
    device: torch.device | str = "cuda",
    init_state_dict: dict[str, torch.Tensor] | None = None,
    curriculum_schedule_override: list[str] | None = None,
) -> dict[str, Any]:
    """Train one arm from a paired initialization and evaluate accuracy, depth extrapolation, and BPD health."""
    dev = torch.device(device)
    torch.manual_seed(seed)
    if dev.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    py_rng = random.Random(seed * 10007 + 13)
    aux_gen = torch.Generator(device=dev)
    aux_gen.manual_seed(seed * 31337 + 7)

    # Configure v2c dictionary parameterization when requested
    use_v2c = cfg.arm in ("S5_v2c_sparse_dict", "S5_ctrl_v2c_unpenalized") or (
        cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict
    )
    spec_dict = base_spec.to_dict()
    spec_dict["use_v2c_dict"] = bool(use_v2c)
    spec = BenchModelSpec(**spec_dict)

    model = build_bench_model(spec).to(dev)
    if init_state_dict is not None:
        # Strict match when same architecture, non-strict only when overlaying v2c dictionary factors
        # on top of identical base weights!
        model.load_state_dict(init_state_dict, strict=not use_v2c)

    params = [p for p in model.parameters() if p.requires_grad]
    try:
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, fused=(dev.type == "cuda"))
    except (RuntimeError, TypeError):
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)

    # Pre-collate full training split on GPU for zero-overhead slicing
    train_all = collate_to_device(bundle.train, dev)
    # Check once outside the training loop whether all training examples have identical non-padded length
    use_attn_mask = not bool(train_all["attn_mask"].all().item())
    n_train = len(bundle.train)

    def _slice_batch(idx_list: list[int]) -> dict[str, torch.Tensor]:
        idx_t = torch.tensor(idx_list, device=dev, dtype=torch.long)
        return {k: v.index_select(0, idx_t) for k, v in train_all.items()}

    # Frozen warmup projector for S1_naive_donor_steer (captured at aux_start_step)
    frozen_proj: torch.Tensor | None = None

    # Compute & telemetry counters
    total_fwd_passes = 0
    total_bwd_calls = 0
    aux_steps_applied = 0
    aux_ratio_log: list[float] = []
    aux_cos_log: list[float] = []
    svd_energy_log: list[float] = []
    trajectory: list[dict[str, Any]] = []
    phase_history: list[str] = []

    # Adaptive curriculum state (Campaign 3)
    curr_phase = "scaffold_easy" if cfg.arm in ("S6_bpd_adaptive_curr", "S6_ctrl_loss_adaptive") else "uniform"
    switch_step: int | None = None
    probe_wall_s = 0.0

    t0 = time.perf_counter()

    # Step-0 evaluation if requested
    if 0 in cfg.eval_steps:
        d0 = evaluate_depth_extrapolation(model, bundle.dev_eval, depths=cfg.eval_depths, device=dev)
        trajectory.append(
            {
                "step": 0,
                "train_loss": None,
                "exact_train_depth": d0["exact_at_train_depth"],
                "exact_d8": d0["exact_at_depth_8"],
                "exact_d12": d0["exact_at_depth_12"],
                "wall_s": round(time.perf_counter() - t0, 3),
            }
        )

    for step in range(1, cfg.steps + 1):
        model.train()
        lr_now = _lr_for_step(step - 1, cfg)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        # Determine minibatch indices
        if curriculum_schedule_override is not None:
            phase_now = curriculum_schedule_override[step - 1]
            batch_idx = _select_curriculum_indices(bundle.train, phase_now, cfg.batch_size, py_rng)
        elif cfg.arm in ("S6_bpd_adaptive_curr", "S6_ctrl_loss_adaptive"):
            phase_now = curr_phase
            batch_idx = _select_curriculum_indices(bundle.train, phase_now, cfg.batch_size, py_rng)
        else:
            phase_now = "uniform"
            batch_idx = [py_rng.randrange(n_train) for _ in range(cfg.batch_size)]
        phase_history.append(phase_now)
        batch = _slice_batch(batch_idx)

        need_states = cfg.arm in (
            "S1_naive_donor_steer",
            "S2_protected_bpd_steer",
            "S2_ctrl_rotated_sham",
            "S4_transported_stability",
            "S4_ctrl_visit_local",
        ) or (cfg.arm == "S7_combo_steer" and (cfg.combo_transport_stab or cfg.combo_protected_state))

        out = model(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=batch["attn_mask"] if use_attn_mask else None,
            constraint_mask=batch.get("constraint_mask"),
            capture_states=need_states,
        )
        total_fwd_passes += out.recursive_forward_passes
        task_loss = compute_task_loss(model, out, batch, ldt_lattice_aux_weight=cfg.ldt_lattice_aux_weight)

        # S5 v2c sparsity + coherence regularization (added directly to task objective)
        if cfg.arm == "S5_v2c_sparse_dict" or (cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict):
            gl, coh = model.v2c_regularization()
            task_loss = task_loss + float(cfg.v2c_lambda_sparse) * gl + float(cfg.v2c_lambda_coh) * coh

        # Capture frozen warmup SVD subspace at aux_start_step for S1_naive_donor_steer
        if cfg.arm == "S1_naive_donor_steer" and step == cfg.aux_start_step and frozen_proj is None:
            with torch.no_grad():
                p_mid = max(0, model.spec.supervision_steps // 2 - 1)
                z_flat = out.z_states[p_mid].detach().reshape(-1, model.spec.d_model).float()
                z_flat = z_flat - z_flat.mean(dim=0, keepdim=True)
                _, _, vh = torch.linalg.svd(z_flat, full_matrices=False)
                k_sub = min(16, vh.shape[0])
                frozen_proj = vh[:k_sub].T.to(dtype=out.z_states[p_mid].dtype).contiguous()

        # Check if an auxiliary norm-anchored BPD gradient fires on this step
        do_aux = (step >= cfg.aux_start_step) and ((step - cfg.aux_start_step) % cfg.aux_every == 0)
        aux_loss: torch.Tensor | None = None
        if do_aux:
            if cfg.arm == "S1_naive_donor_steer":
                aux_loss, extra_p = _compute_state_steering_aux_loss(
                    model, batch, out, cfg, mode="naive_frozen", frozen_proj=frozen_proj, gen=aux_gen
                )
                total_fwd_passes += extra_p
            elif cfg.arm == "S2_protected_bpd_steer":
                aux_loss, extra_p = _compute_state_steering_aux_loss(
                    model, batch, out, cfg, mode="protected", frozen_proj=None, gen=aux_gen
                )
                total_fwd_passes += extra_p
            elif cfg.arm == "S2_ctrl_rotated_sham":
                aux_loss, extra_p = _compute_state_steering_aux_loss(
                    model, batch, out, cfg, mode="rotated_sham", frozen_proj=None, gen=aux_gen
                )
                total_fwd_passes += extra_p
            elif cfg.arm == "S4_transported_stability":
                aux_loss, extra_p = _compute_transport_stability_aux_loss(
                    model, batch, out, cfg, visit_local_only=False, gen=aux_gen
                )
                total_fwd_passes += extra_p
            elif cfg.arm == "S4_ctrl_visit_local":
                aux_loss, extra_p = _compute_transport_stability_aux_loss(
                    model, batch, out, cfg, visit_local_only=True, gen=aux_gen
                )
                total_fwd_passes += extra_p
            elif cfg.arm == "S7_combo_steer":
                aux_parts: list[torch.Tensor] = []
                if cfg.combo_transport_stab:
                    al_t, ep_t = _compute_transport_stability_aux_loss(
                        model, batch, out, cfg, visit_local_only=False, gen=aux_gen
                    )
                    total_fwd_passes += ep_t
                    aux_parts.append(al_t)
                if cfg.combo_protected_state:
                    al_s, ep_s = _compute_state_steering_aux_loss(
                        model, batch, out, cfg, mode="protected", frozen_proj=None, gen=aux_gen
                    )
                    total_fwd_passes += ep_s
                    aux_parts.append(al_s)
                if aux_parts:
                    aux_loss = sum(aux_parts)

        # Snapshot pre-step shared core weights if applying S3 physical-SVD update filtering
        apply_svd_step = (
            cfg.arm in ("S3a_svd_denoise_update", "S3b_svd_dose_matched", "S3_ctrl_random_lowrank")
            or (cfg.arm == "S7_combo_steer" and cfg.combo_svd_denoise)
        ) and (step >= cfg.svd_start_step)

        pre_core: list[tuple[str, nn.Parameter, torch.Tensor]] = []
        if apply_svd_step:
            pre_core = [(name, p, p.detach().clone()) for name, p in model.shared_core_weight_matrices()]

        opt.zero_grad(set_to_none=True)
        if aux_loss is not None:
            task_grads = list(torch.autograd.grad(task_loss, params, retain_graph=True, allow_unused=True))
            aux_grads = list(torch.autograd.grad(aux_loss, params, retain_graph=False, allow_unused=True))
            total_bwd_calls += 2
            g_info = combine_norm_anchored_gradients(params, task_grads, aux_grads, gamma=cfg.aux_gamma)
            aux_ratio_log.append(g_info["delivered_aux_ratio"])
            aux_cos_log.append(g_info["task_aux_cosine"])
            aux_steps_applied += 1
        else:
            task_loss.backward()
            total_bwd_calls += 1

        if cfg.grad_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        for p in params:
            if p.grad is not None and not p.grad.is_contiguous():
                p.grad = p.grad.contiguous()
        opt.step()

        # Apply S3 gauge-invariant physical-SVD update steering (or matched random low-rank sham)
        if apply_svd_step and pre_core:
            step_energies: list[float] = []
            with torch.no_grad():
                for _name, p, w_old in pre_core:
                    delta = p.detach() - w_old
                    if cfg.arm == "S3a_svd_denoise_update" or (cfg.arm == "S7_combo_steer" and cfg.combo_svd_denoise):
                        proj, info = canonical_svd_project(delta, rank=cfg.svd_rank, preserve_frobenius_norm=False)
                        p.copy_(w_old + proj)
                        step_energies.append(info["energy_captured"])
                    elif cfg.arm == "S3b_svd_dose_matched":
                        proj, info = canonical_svd_project(delta, rank=cfg.svd_rank, preserve_frobenius_norm=True)
                        p.copy_(w_old + proj)
                        step_energies.append(info["energy_captured"])
                    elif cfg.arm == "S3_ctrl_random_lowrank":
                        # Match S3a's exact projected norm or full norm (match full delta norm for strict control!)
                        proj = random_subspace_project(delta, rank=cfg.svd_rank, generator=aux_gen)
                        p.copy_(w_old + proj)
            if step_energies:
                svd_energy_log.append(sum(step_energies) / len(step_energies))

        # Apply S5 proximal group-lasso shrinkage step on pass_gates
        if cfg.arm == "S5_v2c_sparse_dict" or (cfg.arm == "S7_combo_steer" and cfg.combo_v2c_dict):
            model.apply_v2c_proximal_step_(cfg.v2c_prox_threshold * (lr_now / max(cfg.lr, 1e-8)))

        # Closed-loop adaptive curriculum probe (Campaign 3: every 15 steps on dev_diagnostic ONLY!)
        if (
            cfg.arm in ("S6_bpd_adaptive_curr", "S6_ctrl_loss_adaptive")
            and curr_phase == "scaffold_easy"
            and step >= 20
            and (step % 15 == 0)
        ):
            pt0 = time.perf_counter()
            if cfg.arm == "S6_bpd_adaptive_curr":
                # Measure online z_excess on disjoint dev_diagnostic (NEVER dev_eval!)
                diag = evaluate_bpd_diagnostics(
                    model,
                    bundle.dev_diagnostic[:32],
                    device=dev,
                    n_pairs=24,
                    n_shams=2,
                    run_weight_ablation=False,
                    seed=seed + step,
                )
                if diag["z_channel"]["z_excess"] >= 0.35:
                    curr_phase = "refine_hard"
                    switch_step = step
            else:
                # Loss-only adaptive control on same dev_diagnostic slice
                with torch.no_grad():
                    db = collate_to_device(bundle.dev_diagnostic[:32], dev)
                    do = model(
                        db["input_ids"],
                        task_ids=db["task_ids"],
                        attn_mask=db["attn_mask"],
                        constraint_mask=db.get("constraint_mask"),
                    )
                    dloss = float(compute_task_loss(model, do, db, ldt_lattice_aux_weight=0.0).item())
                if dloss <= 0.55:
                    curr_phase = "refine_hard"
                    switch_step = step
            probe_wall_s += time.perf_counter() - pt0

        if step in cfg.eval_steps:
            ev = evaluate_depth_extrapolation(model, bundle.dev_eval, depths=cfg.eval_depths, device=dev)
            trajectory.append(
                {
                    "step": step,
                    "train_loss": float(task_loss.detach().item()),
                    "exact_train_depth": ev["exact_at_train_depth"],
                    "exact_d8": ev["exact_at_depth_8"],
                    "exact_d12": ev["exact_at_depth_12"],
                    "wall_s": round(time.perf_counter() - t0, 3),
                }
            )

    train_wall_s = time.perf_counter() - t0

    # Final full evaluation (depth extrapolation + BPD mechanistic diagnostics)
    final_eval = evaluate_depth_extrapolation(model, bundle.dev_eval, depths=cfg.eval_depths, device=dev)
    bpd_diag: dict[str, Any] = {}
    if cfg.run_post_bpd:
        bpd_diag = evaluate_bpd_diagnostics(
            model,
            bundle.dev_eval,
            device=dev,
            n_pairs=min(64, len(bundle.dev_eval)),
            n_shams=3,
            seed=seed * 997 + 17,
            run_weight_ablation=cfg.run_weight_ablation,
        )

    # Compute AUC of exact accuracy over checkpoint grid (sample efficiency metric)
    auc_vals = [row["exact_train_depth"] for row in trajectory if row["step"] > 0]
    exact_auc = sum(auc_vals) / max(1, len(auc_vals))

    param_count = model.count_parameters()
    del model, opt, train_all
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "arm": cfg.arm,
        "arch_family": spec.arch_family,
        "task_family": bundle.task_family,
        "seed": seed,
        "param_count": param_count,
        "compute": {
            "steps": cfg.steps,
            "total_fwd_passes": total_fwd_passes,
            "total_bwd_calls": total_bwd_calls,
            "aux_steps_applied": aux_steps_applied,
            "train_wall_s": round(train_wall_s, 3),
            "probe_wall_s": round(probe_wall_s, 3),
            "mean_delivered_aux_ratio": sum(aux_ratio_log) / max(1, len(aux_ratio_log)) if aux_ratio_log else 0.0,
            "mean_task_aux_cosine": sum(aux_cos_log) / max(1, len(aux_cos_log)) if aux_cos_log else 0.0,
            "mean_svd_energy_captured": sum(svd_energy_log) / max(1, len(svd_energy_log)) if svd_energy_log else 0.0,
            "curriculum_switch_step": switch_step,
        },
        "metrics": {
            "final_exact_train_depth": final_eval["exact_at_train_depth"],
            "final_cell_train_depth": final_eval["by_depth"][str(spec.supervision_steps)]["cell_acc"],
            "final_exact_d6": final_eval["by_depth"].get("6", {}).get("exact_acc"),
            "final_exact_d8": final_eval["exact_at_depth_8"],
            "final_exact_d12": final_eval["exact_at_depth_12"],
            "extrap_drop_4_to_8": final_eval["extrap_drop_4_to_8"],
            "extrap_drop_4_to_12": final_eval["extrap_drop_4_to_12"],
            "exact_auc": exact_auc,
            "tier_exact_train_depth": final_eval["by_depth"][str(spec.supervision_steps)]["tier_exact"],
            "tier_exact_d8": final_eval["by_depth"].get("8", {}).get("tier_exact", {}),
            "lattice_diag": final_eval["lattice_diag"],
        },
        "depth_curve": {d: v["exact_acc"] for d, v in final_eval["by_depth"].items()},
        "trajectory": trajectory,
        "bpd_diagnostics": bpd_diag,
        "phase_history": phase_history if cfg.arm.startswith("S6_") else [],
    }
