"""Matched NonLooped / TRM / LDT models and Utilization-vs-Meta-Learning factor decomposition."""

from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from research_gym.bpd_steering_bench.models import (
    BaseBenchModel,
    BenchBlock,
    BenchModelOutput,
    BenchModelSpec,
    InterventionHook,
    LDTBenchModel,
    RMSNorm,
    TRMBenchModel,
)


class NonLoopedBenchModel(nn.Module):
    """Parameter-matched non-looped (fixed S=1) Transformer control.

    Uses ``n_layers`` independent untied Transformer blocks (e.g. ``n_layers=3`` vs
    ``n_layers=2`` shared recurrent core in TRM/LDT) so parameter count is matched or
    slightly higher while test-time compute cannot scale with ``supervision_steps``.
    """

    def __init__(self, spec: BenchModelSpec) -> None:
        super().__init__()
        self.spec = spec
        self.token_emb = nn.Embedding(spec.vocab_size, spec.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, spec.max_seq_len, spec.d_model) * 0.02)
        self.task_emb = nn.Embedding(spec.num_tasks, spec.d_model)
        self.input_norm = RMSNorm(spec.d_model)
        self.blocks = nn.ModuleList(
            [BenchBlock(spec.d_model, spec.n_heads, spec.ffn_dim) for _ in range(spec.n_layers)]
        )
        self.out_norm = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, spec.vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def shared_core_weight_matrices(self) -> list[tuple[str, nn.Parameter]]:
        return [
            (f"blocks.{name}", p)
            for name, p in self.blocks.named_parameters()
            if p.ndim == 2 and p.requires_grad and "weight" in name
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        task_ids: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        constraint_mask: torch.Tensor | None = None,
        supervision_steps: int | None = None,
        capture_states: bool = False,
        intervention_fn: InterventionHook | None = None,
    ) -> BenchModelOutput:
        del constraint_mask, intervention_fn
        _B, L = input_ids.shape
        h = self.token_emb(input_ids) + self.pos_emb[:, :L, :]
        if task_ids is not None:
            h = h + self.task_emb(task_ids).unsqueeze(1)
        h = self.input_norm(h)
        for blk in self.blocks:
            h = blk(h, attn_mask=attn_mask, pass_idx=0)
        h = self.out_norm(h)
        logits = self.lm_head(h)
        S = self.spec.supervision_steps if supervision_steps is None else int(supervision_steps)
        return BenchModelOutput(
            logits_per_step=[logits for _ in range(S)],
            final_logits=logits,
            final_z=h,
            final_y_or_a=h,
            z_states=[h for _ in range(S)] if capture_states else [],
            y_or_a_states=[h for _ in range(S)] if capture_states else [],
            recursive_forward_passes=1,
        )


def build_loopfactor_model(spec: BenchModelSpec) -> BaseBenchModel | NonLoopedBenchModel:
    """Build parameter-matched NonLooped, TRM, or LDT-Clean model from a BenchModelSpec."""
    if spec.arch_family == "non_looped":
        return NonLoopedBenchModel(spec)
    if spec.arch_family == "trm":
        return TRMBenchModel(spec)
    if spec.arch_family == "ldt":
        return LDTBenchModel(spec)
    raise ValueError(f"Unsupported arch_family={spec.arch_family!r}")


def _linear_slope(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 1e-12 else 0.0


def compute_factor_decomposition(
    *,
    cell_scores_by_s: dict[str, dict[int, dict[str, float]]],
    zero_support_scores: dict[str, dict[str, float]],
    partial_support_scores: dict[str, dict[str, float]] | None = None,
    ttt_summary: dict[str, float] | None = None,
    metric_key: str = "final_hop_exact",
) -> dict[str, Any]:
    """Compute exact orthogonal Utilization (U), Meta-Learning (M), Stability, and Coupling (I_{UxM}) factors.

    Definitions:
      - ``U_loop_fixed``      = fixed_deep(S_max) - fixed_deep(S_min)
      - ``U_loop_peak_fixed`` = max_S fixed_deep(S) - fixed_deep(S_min)
      - ``drift_s_max_fixed`` = fixed_deep(S_max) - max_S fixed_deep(S)   (<= 0 measures deep overshoot!)
      - ``U_loop_novel``      = novel_deep(S_max) - novel_deep(S_min)
      - ``U_loop_peak_novel`` = max_S novel_deep(S) - novel_deep(S_min)
      - ``rho_U_transfer``    = U_loop_peak_novel / U_loop_peak_fixed     (Utilization Transfer Ratio)
      - ``M_icl``             = novel_shallow(K=full, S_max) - novel_shallow(K=0, S_max)
      - ``M_partial_csp``     = novel_shallow_partial(S_max) - novel_shallow(K=0, S_max)
      - ``expected_indep``    = A_novel_shallow * (A_fixed_deep / max(0.05, A_fixed_shallow))
      - ``I_UxM``             = A_novel_deep(S_max) - expected_indep      (Compositional Coupling Index)
    """
    depths_s = sorted(cell_scores_by_s["fixed_deep"].keys())
    s_min, s_max = depths_s[0], depths_s[-1]

    fd_vals = [float(cell_scores_by_s["fixed_deep"][s][metric_key]) for s in depths_s]
    nd_vals = [float(cell_scores_by_s["novel_deep"][s][metric_key]) for s in depths_s]

    a_fs = float(cell_scores_by_s["fixed_shallow"][s_max][metric_key])
    a_fd_min = fd_vals[0]
    a_fd_max = fd_vals[-1]
    a_fd_peak = max(fd_vals)
    a_ns = float(cell_scores_by_s["novel_shallow"][s_max][metric_key])
    a_nd_min = nd_vals[0]
    a_nd_max = nd_vals[-1]
    a_nd_peak = max(nd_vals)

    u_loop_fixed = a_fd_max - a_fd_min
    u_loop_novel = a_nd_max - a_nd_min
    u_peak_fixed = a_fd_peak - a_fd_min
    u_peak_novel = a_nd_peak - a_nd_min
    drift_fixed = a_fd_max - a_fd_peak
    drift_novel = a_nd_max - a_nd_peak

    xs = [math.log2(float(s)) for s in depths_s]
    u_slope_fixed = _linear_slope(xs, fd_vals)
    u_slope_novel = _linear_slope(xs, nd_vals)
    rho_u = (u_peak_novel / u_peak_fixed) if abs(u_peak_fixed) >= 0.02 else None

    k0_ns = float(zero_support_scores.get("novel_shallow_k0", {}).get(metric_key, 0.5))
    k0_fd = float(zero_support_scores.get("fixed_deep_k0", {}).get(metric_key, 0.5))
    m_icl = a_ns - k0_ns

    fixed_weight_mem_ratio = (k0_fd / a_fd_max) if a_fd_max >= 0.05 else 0.0
    expected_indep = min(1.0, a_ns * (a_fd_max / max(0.05, a_fs)))
    i_uxm = a_nd_max - expected_indep

    out: dict[str, Any] = {
        "metric": metric_key,
        "s_min": s_min,
        "s_max": s_max,
        "cells_at_s_max": {
            "fixed_shallow": round(a_fs, 4),
            "fixed_deep": round(a_fd_max, 4),
            "fixed_deep_peak": round(a_fd_peak, 4),
            "novel_shallow": round(a_ns, 4),
            "novel_deep": round(a_nd_max, 4),
            "novel_deep_peak": round(a_nd_peak, 4),
        },
        "utilization": {
            "U_loop_fixed": round(u_loop_fixed, 4),
            "U_loop_peak_fixed": round(u_peak_fixed, 4),
            "drift_s_max_fixed": round(drift_fixed, 4),
            "U_slope_fixed": round(u_slope_fixed, 4),
            "U_loop_novel": round(u_loop_novel, 4),
            "U_loop_peak_novel": round(u_peak_novel, 4),
            "drift_s_max_novel": round(drift_novel, 4),
            "U_slope_novel": round(u_slope_novel, 4),
            "rho_U_transfer": round(rho_u, 4) if rho_u is not None else None,
            "fixed_deep_k0": round(k0_fd, 4),
            "fixed_weight_mem_ratio": round(fixed_weight_mem_ratio, 4),
        },
        "meta_learning": {
            "M_icl": round(m_icl, 4),
            "novel_shallow_k0": round(k0_ns, 4),
        },
        "coupling": {
            "expected_independent_novel_deep": round(expected_indep, 4),
            "I_UxM": round(i_uxm, 4),
        },
    }
    if partial_support_scores:
        p_ns = float(partial_support_scores.get("novel_shallow_partial", {}).get(metric_key, 0.0))
        p_nd = float(partial_support_scores.get("novel_deep_partial", {}).get(metric_key, 0.0))
        out["meta_learning"]["M_partial_csp"] = round(p_ns - k0_ns, 4)
        out["meta_learning"]["novel_shallow_partial"] = round(p_ns, 4)
        out["coupling"]["novel_deep_partial"] = round(p_nd, 4)
    if ttt_summary:
        out["meta_learning"]["ttt"] = ttt_summary
    return out


def compute_loop_contraction(z_states: list[torch.Tensor]) -> dict[str, float]:
    """Measure pass-to-pass latent contraction ratio kappa = ||z_S - z_{S-1}|| / ||z_2 - z_1||."""
    if len(z_states) < 3:
        return {"contraction_ratio": 1.0, "last_step_delta": 0.0}
    d_early = (z_states[1].float() - z_states[0].float()).norm(dim=-1).mean().item()
    d_late = (z_states[-1].float() - z_states[-2].float()).norm(dim=-1).mean().item()
    return {
        "contraction_ratio": round(d_late / (d_early + 1e-6), 4),
        "last_step_delta": round(d_late, 5),
    }


def evaluate_ttt_meta_adaptation(
    base_model: nn.Module,
    ttt_episodes: list[dict[str, Any]],
    retention_fixed_examples: list[Any],
    *,
    collate_fn: Any,
    device: torch.device,
    eval_s: int = 8,
    ttt_steps: int = 15,
    ttt_lr: float = 2e-3,
) -> dict[str, float]:
    """Measure rapid weight-space meta-learning (TTT) on unseen OOD rules + fixed-rule retention.

    Applies identical type-domain logit masking (``constraint_mask``) to every architecture.
    """
    ret_batch = collate_fn(retention_fixed_examples[:64], device)

    def _eval_batch(mod: nn.Module, batch: dict[str, torch.Tensor], exs: list[Any]) -> tuple[float, float]:
        mod.eval()
        cm = batch.get("constraint_mask")
        with torch.no_grad():
            out = mod(
                batch["input_ids"],
                task_ids=batch["task_ids"],
                attn_mask=None,
                constraint_mask=cm,
                supervision_steps=eval_s,
            )
            lg = out.final_logits.masked_fill(~cm, -1e4) if cm is not None else out.final_logits
            preds = lg.argmax(dim=-1).cpu().tolist()
        fh_hits = 0
        tr_hits = 0
        for ex, pred in zip(exs, preds, strict=True):
            pos = int(ex.metadata["final_hop_pos"])
            if pred[pos] == int(ex.metadata["final_hop_target"]):
                fh_hits += 1
            if all(pred[i] == ex.target_ids[i] for i, m in enumerate(ex.loss_mask) if m):
                tr_hits += 1
        n_ex = max(1, len(exs))
        return fh_hits / n_ex, tr_hits / n_ex

    ret_before, _ = _eval_batch(base_model, ret_batch, retention_fixed_examples[:64])

    sh_b_all: list[float] = []
    sh_a_all: list[float] = []
    dp_b_all: list[float] = []
    dp_a_all: list[float] = []
    tr_sh_b_all: list[float] = []
    tr_sh_a_all: list[float] = []
    ret_a_all: list[float] = []

    for ep in ttt_episodes:
        sup_b = collate_fn(ep["support"], device)
        qsh_b = collate_fn(ep["query_shallow"], device)
        qdp_b = collate_fn(ep["query_deep"], device)

        sh_b, tsh_b = _eval_batch(base_model, qsh_b, ep["query_shallow"])
        dp_b, _ = _eval_batch(base_model, qdp_b, ep["query_deep"])
        sh_b_all.append(sh_b)
        tr_sh_b_all.append(tsh_b)
        dp_b_all.append(dp_b)

        adapted = copy.deepcopy(base_model)
        try:
            opt = torch.optim.AdamW(adapted.parameters(), lr=ttt_lr, weight_decay=0.0, fused=(device.type == "cuda"))
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(adapted.parameters(), lr=ttt_lr, weight_decay=0.0)
        adapted.train()
        cm = sup_b.get("constraint_mask")
        mask = sup_b["loss_mask"]
        denom = mask.sum().clamp_min(1.0)
        tgt = sup_b["target_ids"]
        for _ in range(ttt_steps):
            opt.zero_grad(set_to_none=True)
            out = adapted(
                sup_b["input_ids"],
                task_ids=sup_b["task_ids"],
                attn_mask=None,
                constraint_mask=cm,
                supervision_steps=4,
            )
            ws = [s + 1 for s in range(len(out.logits_per_step))]
            wsum = float(sum(ws))
            loss = torch.zeros((), device=device)
            for w, logits in zip(ws, out.logits_per_step, strict=True):
                lg = logits.masked_fill(~cm, -1e4) if cm is not None else logits
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none")
                loss = loss + (w / wsum) * (ce.view_as(mask) * mask).sum() / denom
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapted.parameters(), 1.0)
            opt.step()

        sh_a, tsh_a = _eval_batch(adapted, qsh_b, ep["query_shallow"])
        dp_a, _ = _eval_batch(adapted, qdp_b, ep["query_deep"])
        ret_a, _ = _eval_batch(adapted, ret_batch, retention_fixed_examples[:64])
        sh_a_all.append(sh_a)
        tr_sh_a_all.append(tsh_a)
        dp_a_all.append(dp_a)
        ret_a_all.append(ret_a)

    n = max(1, len(ttt_episodes))
    sh_b_m = sum(sh_b_all) / n
    sh_a_m = sum(sh_a_all) / n
    dp_b_m = sum(dp_b_all) / n
    dp_a_m = sum(dp_a_all) / n
    tsh_b_m = sum(tr_sh_b_all) / n
    tsh_a_m = sum(tr_sh_a_all) / n
    ret_a_m = sum(ret_a_all) / n
    return {
        "ttt_steps": ttt_steps,
        "n_episodes": len(ttt_episodes),
        "shallow_before": round(sh_b_m, 4),
        "shallow_after": round(sh_a_m, 4),
        "M_ttt_shallow_gain": round(sh_a_m - sh_b_m, 4),
        "trace_shallow_before": round(tsh_b_m, 4),
        "trace_shallow_after": round(tsh_a_m, 4),
        "M_ttt_trace_gain": round(tsh_a_m - tsh_b_m, 4),
        "deep_before": round(dp_b_m, 4),
        "deep_after": round(dp_a_m, 4),
        "M_ttt_deep_gain": round(dp_a_m - dp_b_m, 4),
        "retention_fixed_before": round(ret_before, 4),
        "retention_fixed_after": round(ret_a_m, 4),
        "retention_drop": round(ret_before - ret_a_m, 4),
    }
