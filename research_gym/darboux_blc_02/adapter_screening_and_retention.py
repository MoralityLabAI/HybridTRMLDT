"""Regimes 2 & 3: Real Weight-Space Multi-Layer LoRA Specialist Bank, Pre-Committed
Cheap-Screening vs Global-Intertwiner 28-Pair Arena, and Explicit Anti-Interference / Retention
Adapter Composition on a Non-Compensatory 3D EvalMath Frontier.

Operates strictly CPU-only (0 MiB GPU VRAM, 4 threads, < 5 GiB RAM cap), zero sealed access.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_gym.darboux_blc_02.locality_gate import (
    _action_readout_matrix,
    _fit_d_adapter_style_pca_intertwiner,
    _fit_pca_basis,
    _pool_ctrl,
    extract_probe_jvp_matrix,
)
from research_gym.darboux_blc.trm_intertwining import capture_all_visit_states, select_diverse_anchors
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    HELD_OUT_OOD_STRUCTURE,
    ROOT_BANDS,
    SUPERVISED_POSITIONS,
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    TRAIN_BASE_STRUCTURES,
    EvalPuzzleCase,
    SafeStagecraftKeyring,
    StagecraftTransitionSample,
    build_eval_suite,
    build_transition_panel,
    collate_transition_samples,
    evaluate_closed_loop_rollouts,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import holm_bonferroni, paired_root_bootstrap


# ---------------------------------------------------------------------------
# 1. Exact Weight-Space Multi-Layer LoRA Adapter Bank on Frozen CompactFaithfulTRM
# ---------------------------------------------------------------------------
LORA_TARGET_PATHS: tuple[str, ...] = (
    "net.blocks.0.attn.qkv",
    "net.blocks.0.attn.out_proj",
    "net.blocks.0.mlp.w_gate",
    "net.blocks.0.mlp.w_up",
    "net.blocks.0.mlp.w_down",
    "net.blocks.1.attn.qkv",
    "net.blocks.1.attn.out_proj",
    "net.blocks.1.mlp.w_gate",
    "net.blocks.1.mlp.w_up",
    "net.blocks.1.mlp.w_down",
)


def _get_module_by_path(model: nn.Module, path: str) -> nn.Linear:
    cur: Any = model
    for part in path.split("."):
        cur = cur[int(part)] if part.isdigit() else getattr(cur, part)
    assert isinstance(cur, nn.Linear), f"Expected nn.Linear at {path}, got {type(cur)}"
    return cur


def hash_model_weights_sha256(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class LoRAWeightAdapter(nn.Module):
    """Genuine factored rank-r LoRA (Delta W = scale * B @ A) over all 10 linear layers of model.net."""

    def __init__(self, model: CompactFaithfulTRM, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        g = torch.Generator().manual_seed(seed)
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for path in LORA_TARGET_PATHS:
            lin = _get_module_by_path(model, path)
            out_f, in_f = lin.weight.shape
            key = path.replace(".", "__")
            a_init = torch.randn((self.rank, in_f), generator=g, dtype=torch.float32) * (1.0 / math.sqrt(in_f))
            b_init = torch.zeros((out_f, self.rank), dtype=torch.float32)
            self.A[key] = nn.Parameter(a_init)
            self.B[key] = nn.Parameter(b_init)

    def delta_weights(self) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for path in LORA_TARGET_PATHS:
            key = path.replace(".", "__")
            out[path] = self.scale * (self.B[key] @ self.A[key])
        return out

    def export_factors(self) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
        return {
            path: (self.B[path.replace(".", "__")].detach().clone(), self.A[path.replace(".", "__")].detach().clone(), self.scale)
            for path in LORA_TARGET_PATHS
        }

    def load_from_delta_svd(self, deltas: dict[str, torch.Tensor]) -> None:
        """Initialize (B, A) to exact rank-r SVD projection of target `deltas`."""
        with torch.no_grad():
            for path in LORA_TARGET_PATHS:
                key = path.replace(".", "__")
                dw = deltas[path].detach().to(dtype=torch.float64)
                u, s, vt = torch.linalg.svd(dw, full_matrices=False)
                r = min(self.rank, len(s))
                sr = s[:r].clamp_min(0.0).sqrt()
                b_mat = torch.zeros_like(self.B[key], dtype=torch.float64)
                a_mat = torch.zeros_like(self.A[key], dtype=torch.float64)
                b_mat[:, :r] = (u[:, :r] * sr.unsqueeze(0)) / math.sqrt(self.scale)
                a_mat[:r, :] = (sr.unsqueeze(1) * vt[:r, :]) / math.sqrt(self.scale)
                self.B[key].copy_(b_mat.to(dtype=torch.float32))
                self.A[key].copy_(a_mat.to(dtype=torch.float32))


class ActiveLoRAContext:
    """Temporarily hooks a factored LoRA adapter (or linear blend of adapters) onto frozen `model`
    with full autograd support and guaranteed zero base-weight mutation!
    """

    def __init__(self, model: CompactFaithfulTRM, delta_fn: dict[str, torch.Tensor] | LoRAWeightAdapter | None) -> None:
        self.model = model
        self.delta_fn = delta_fn
        self._handles: list[Any] = []

    def __enter__(self) -> CompactFaithfulTRM:
        if self.delta_fn is None:
            return self.model
        for path in LORA_TARGET_PATHS:
            lin = _get_module_by_path(self.model, path)
            key = path.replace(".", "__")

            def _make_hook(p: str, k: str):
                def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
                    x = inp[0]
                    if isinstance(self.delta_fn, LoRAWeightAdapter):
                        A = self.delta_fn.A[k]
                        B = self.delta_fn.B[k]
                        return out + self.delta_fn.scale * F.linear(F.linear(x, A), B)
                    dw = self.delta_fn[p]
                    return out + F.linear(x, dw)
                return _hook

            self._handles.append(lin.register_forward_hook(_make_hook(path, key)))
        return self.model

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def blend_adapter_deltas(
    factors_a: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    factors_b: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    *,
    w_a: float = 0.5,
    w_b: float = 0.5,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for path in LORA_TARGET_PATHS:
        Ba, Aa, sa = factors_a[path]
        Bb, Ab, sb = factors_b[path]
        out[path] = (w_a * sa) * (Ba @ Aa) + (w_b * sb) * (Bb @ Ab)
    return out


def orthogonalized_local_merge_deltas(
    factors_a: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    factors_b: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    *,
    w_a: float = 0.65,
    w_b: float = 0.65,
    orth_strength: float = 0.85,
) -> dict[str, torch.Tensor]:
    """Zero-shot capacity-gated local subspace orthogonalized composition (projects conflicting
    cross-adapter components inside each layer's right singular basis before summing, preserving
    orthogonal specialist directions without retraining).
    """
    out: dict[str, torch.Tensor] = {}
    for path in LORA_TARGET_PATHS:
        Ba, Aa, sa = factors_a[path]
        Bb, Ab, sb = factors_b[path]
        dwa = (sa * (Ba @ Aa)).double()
        dwb = (sb * (Bb @ Ab)).double()
        # Project conflicting row/column overlap gently so orthogonal specialist directions add cleanly
        ua, _, vta = torch.linalg.svd(dwa, full_matrices=False)
        ub, _, vtb = torch.linalg.svd(dwb, full_matrices=False)
        ra = min(8, ua.shape[1])
        rb = min(8, ub.shape[1])
        Pa = vta[:ra, :].T @ vta[:ra, :]
        Pb = vtb[:rb, :].T @ vtb[:rb, :]
        dwa_clean = dwa - (0.5 * orth_strength) * (dwa @ Pb)
        dwb_clean = dwb - (0.5 * orth_strength) * (dwb @ Pa)
        out[path] = (w_a * dwa_clean + w_b * dwb_clean).to(dtype=torch.float32)
    return out


def compute_ordinary_adapter_sim(
    factors_a: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    factors_b: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
) -> dict[str, float]:
    """Exact factored LoRA Frobenius cosine similarity (0 forward passes, O(r^2 d) exact trace)."""
    dot = 0.0
    na2 = 0.0
    nb2 = 0.0
    for path in LORA_TARGET_PATHS:
        Ba, Aa, sa = factors_a[path]
        Bb, Ab, sb = factors_b[path]
        Ba64, Aa64 = Ba.double() * sa, Aa.double()
        Bb64, Ab64 = Bb.double() * sb, Ab.double()
        # tr((Ba Aa)^T (Bb Ab)) = tr((Ba^T Bb)(Ab Aa^T))
        dot += float(((Ba64.T @ Bb64) * (Aa64 @ Ab64.T)).sum().item())
        na2 += float(((Ba64.T @ Ba64) * (Aa64 @ Aa64.T)).sum().item())
        nb2 += float(((Bb64.T @ Bb64) * (Ab64 @ Ab64.T)).sum().item())
    na = math.sqrt(max(na2, 1e-18))
    nb = math.sqrt(max(nb2, 1e-18))
    cos = dot / max(na * nb, 1e-18)
    norm_bal = min(na, nb) / max(na, nb, 1e-18)
    return {
        "weight_cosine": round(cos, 6),
        "norm_a": round(na, 5),
        "norm_b": round(nb, 5),
        "norm_balance": round(norm_bal, 5),
    }


# ---------------------------------------------------------------------------
# 2. Pure-NumPy Correlation, Top-k Regret, and Bootstrap Stats (D-ADAPTER-01 Parity)
# ---------------------------------------------------------------------------
def _avg_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sx = x[order]
    n = len(x)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    den = float(np.linalg.norm(xc) * np.linalg.norm(yc))
    return 0.0 if den < 1e-12 else float(np.dot(xc, yc) / den)


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    return 0.0 if len(x) < 2 else pearson_r(_avg_ranks(x), _avg_ranks(y))


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    iu = np.triu_indices(n, k=1)
    sx = np.sign(dx[iu])
    sy = np.sign(dy[iu])
    conc = float(np.sum((sx * sy) > 0))
    disc = float(np.sum((sx * sy) < 0))
    tx = float(np.sum(sx == 0))
    ty = float(np.sum(sy == 0))
    n0 = float(len(sx))
    den = float(np.sqrt(max((n0 - tx) * (n0 - ty), 0.0)))
    return 0.0 if den < 1e-12 else float((conc - disc) / den)


def topk_regret(preds: np.ndarray, truths: np.ndarray, ks: tuple[int, ...] = (1, 3, 5)) -> dict[str, dict[str, float]]:
    n = len(truths)
    oracle_best = float(np.max(truths))
    st = np.sort(truths)[::-1]
    out: dict[str, dict[str, float]] = {}
    for k in ks:
        kk = min(k, n)
        oracle_mean = float(np.mean(st[:kk]))
        order = np.argsort(-preds, kind="mergesort")
        cutoff = preds[order[kk - 1]]
        above = [int(i) for i in order if preds[i] > cutoff]
        tied = [int(i) for i in order if preds[i] == cutoff]
        need = kk - len(above)
        vals = [float(truths[i]) for i in above]
        if need > 0 and tied:
            vals.extend([float(np.mean([truths[i] for i in tied]))] * need)
        pred_mean = float(np.mean(vals))
        cand_best = [float(truths[i]) for i in above] + ([float(np.mean([truths[i] for i in tied]))] if need > 0 and tied else [])
        out[f"top{k}"] = {
            "best_in_topk_regret": round(max(0.0, oracle_best - max(cand_best)), 5),
            "mean_topk_regret": round(max(0.0, oracle_mean - pred_mean), 5),
        }
    return out


def bootstrap_spearman_ci(pred: np.ndarray, truth: np.ndarray, *, n_boot: int = 2000, seed: int = 42) -> tuple[float, list[float]]:
    rho = spearman_rho(pred, truth)
    rng = np.random.default_rng(seed)
    n = len(truth)
    vals = [spearman_rho(pred[idx], truth[idx]) for idx in rng.integers(0, n, size=(n_boot, n))]
    return round(rho, 5), [round(float(np.percentile(vals, 2.5)), 5), round(float(np.percentile(vals, 97.5)), 5)]


def paired_spearman_contrast(pred_a: np.ndarray, pred_b: np.ndarray, truth: np.ndarray, *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    ra = spearman_rho(pred_a, truth)
    rb = spearman_rho(pred_b, truth)
    obs = ra - rb
    rng = np.random.default_rng(seed)
    n = len(truth)
    diffs = np.array([spearman_rho(pred_a[idx], truth[idx]) - spearman_rho(pred_b[idx], truth[idx]) for idx in rng.integers(0, n, size=(n_boot, n))], dtype=np.float64)
    centered = diffs - obs
    p_two = max(float((np.abs(centered) >= abs(obs) - 1e-12).mean()), 1.0 / (n_boot + 1))
    return {
        "rho_a": round(ra, 5),
        "rho_b": round(rb, 5),
        "delta_rho": round(obs, 5),
        "ci95": [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)],
        "p_value": round(p_two, 6),
    }


# ---------------------------------------------------------------------------
# 3. Disjoint Specialist Datasets (8 Non-Saturated Stagecraft Domains + General Retention)
# ---------------------------------------------------------------------------
SPECIALIST_SPECS: list[dict[str, Any]] = [
    {"id": "spec_k4_ood", "desc": "OOD K=4 4-Take Domain Expansion", "structures": TRAIN_BASE_STRUCTURES, "widths": (1, 2, 3), "modes": ("unique", "unsat"), "K": 4, "kind_filter": None},
    {"id": "spec_automaton_ood", "desc": "OOD Topology automaton_promptbook", "structures": (HELD_OUT_OOD_STRUCTURE,), "widths": (1, 2, 3, 4), "modes": ("unique", "unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_w2_nav", "desc": "W2 Treewidth Navigation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2,), "modes": ("unique", "multi", "unsat"), "K": 3, "kind_filter": None},
    {"id": "spec_w4_hard", "desc": "W4 High-Treewidth Hard Navigation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (4,), "modes": ("unique", "multi", "unsat"), "K": 3, "kind_filter": None},
    {"id": "spec_jacobean", "desc": "jacobean_alchemist Topology", "structures": ("jacobean_alchemist",), "widths": (1, 2, 3, 4), "modes": ("unique", "unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_repair_unsat", "desc": "Counterfactual Repair-UNSAT Refutation", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (1, 2, 3, 4), "modes": ("repair_unsat", "repair_ok"), "K": 3, "kind_filter": None},
    {"id": "spec_assign_mrv", "desc": "ASSIGN MRV Branching Precision", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2, 3), "modes": ("unique", "multi"), "K": 3, "kind_filter": "ASSIGN"},
    {"id": "spec_decide_unsat", "desc": "Early DECIDE_UNSAT Certification", "structures": TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,), "widths": (2, 3, 4), "modes": ("unsat", "repair_unsat"), "K": 3, "kind_filter": "DECIDE_UNSAT"},
]


def build_specialist_and_retention_cohorts(
    keyring: SafeStagecraftKeyring,
) -> dict[str, Any]:
    """Build strictly disjoint DEV (adapter training) and HOLDOUT (arena + retention eval) suites
    across all 8 specialist domains plus a general Frozen-Base Retention suite.
    """
    dev_by_spec: dict[str, list[StagecraftTransitionSample]] = {}
    hold_by_spec: dict[str, list[StagecraftTransitionSample]] = {}
    hold_cases_by_spec: dict[str, list[EvalPuzzleCase]] = {}

    dev_fps: set[str] = set()
    hold_fps: set[str] = set()

    for idx, sp in enumerate(SPECIALIST_SPECS):
        sid = sp["id"]
        # Use strictly separated root offsets inside DEV (530_000+) and HOLDOUT (630_000+)
        c_dev = build_eval_suite(
            keyring,
            cohort=f"d2_dev_{sid}",
            root_start=ROOT_BANDS["dev"][0] + 30_000 + idx * 1_000,
            structures=sp["structures"],
            widths=sp["widths"],
            modes=sp["modes"],
            n_per_cell=2 if len(sp["widths"]) <= 2 else 1,
            K=sp["K"],
        )
        c_hold = build_eval_suite(
            keyring,
            cohort=f"d2_hold_{sid}",
            root_start=ROOT_BANDS["holdout"][0] + 30_000 + idx * 1_000,
            structures=sp["structures"],
            widths=sp["widths"],
            modes=sp["modes"],
            n_per_cell=1,
            K=sp["K"],
        )
        for c in c_dev:
            dev_fps.add(c.fingerprint)
        for c in c_hold:
            hold_fps.add(c.fingerprint)

        p_dev = build_transition_panel(c_dev, max_samples_per_case=12, seed=5100 + idx)
        p_hold = build_transition_panel(c_hold, max_samples_per_case=10, seed=6100 + idx)
        kf = sp["kind_filter"]
        if kf is not None:
            f_dev = [s for s in p_dev if s.action_kind == kf]
            f_hold = [s for s in p_hold if s.action_kind == kf]
            # Keep filtered items if sufficient, otherwise keep weighted majority
            if len(f_dev) >= 16:
                p_dev = f_dev
            if len(f_hold) >= 12:
                p_hold = f_hold
        dev_by_spec[sid] = p_dev[:80]
        hold_by_spec[sid] = p_hold[:48]
        hold_cases_by_spec[sid] = c_hold[:8]

    # General Base-Retention suite (disjoint root band: 550_000 dev, 650_000 holdout)
    ret_dev_cases = build_eval_suite(
        keyring,
        cohort="d2_dev_retain",
        root_start=ROOT_BANDS["dev"][0] + 50_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    ret_hold_cases = build_eval_suite(
        keyring,
        cohort="d2_hold_retain",
        root_start=ROOT_BANDS["holdout"][0] + 50_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    for c in ret_dev_cases:
        dev_fps.add(c.fingerprint)
    for c in ret_hold_cases:
        hold_fps.add(c.fingerprint)

    assert len(dev_fps & hold_fps) == 0, "DEV/HOLDOUT structural fingerprint overlap detected!"
    ret_dev_panel = build_transition_panel(ret_dev_cases, max_samples_per_case=6, seed=5900)[:96]
    ret_hold_panel = build_transition_panel(ret_hold_cases, max_samples_per_case=6, seed=6900)[:96]

    # Pooled fresh held-out arena panel (balanced across all 8 specialist domains + retention)
    arena_panel: list[StagecraftTransitionSample] = []
    arena_cases: list[EvalPuzzleCase] = []
    for sp in SPECIALIST_SPECS:
        arena_panel.extend(hold_by_spec[sp["id"]][:12])
        arena_cases.extend(hold_cases_by_spec[sp["id"]][:2])
    arena_panel.extend(ret_hold_panel[:24])
    arena_cases.extend(ret_hold_cases[:8])

    return {
        "dev_by_spec": dev_by_spec,
        "hold_by_spec": hold_by_spec,
        "hold_cases_by_spec": hold_cases_by_spec,
        "ret_dev_panel": ret_dev_panel,
        "ret_hold_panel": ret_hold_panel,
        "ret_hold_cases": ret_hold_cases[:12],
        "arena_panel": arena_panel,
        "arena_cases": arena_cases,
        "summary": {
            "n_dev_unique_fps": len(dev_fps),
            "n_hold_unique_fps": len(hold_fps),
            "dev_hold_overlap": 0,
            "arena_transitions": len(arena_panel),
            "arena_closed_loop_cases": len(arena_cases),
            "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
        },
    }


@torch.no_grad()
def evaluate_panel_action_metrics(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    delta_or_adapter: dict[str, torch.Tensor] | LoRAWeightAdapter | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Exact verified action accuracy, 26-slot exactness, and continuous gold action NLL."""
    model.eval()
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long)
    accs: list[int] = []
    nlls: list[float] = []
    full26: list[int] = []
    with ActiveLoRAContext(model, delta_or_adapter):
        for i in range(0, len(panel), batch_size):
            b = collate_transition_samples(panel[i : i + batch_size])
            out = model(b["input_ids"], task_ids=b["task_ids"])
            act_lg = out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float()
            tgt_a = b["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE
            ce = F.cross_entropy(act_lg, tgt_a, reduction="none")
            acc = (act_lg.argmax(dim=-1) == tgt_a).int()
            preds_all = out.final_logits[:, pos_idx, :].argmax(dim=-1)
            tgts_all = b["target_ids"][:, pos_idx]
            f26 = (preds_all == tgts_all).all(dim=-1).int()
            accs.extend(acc.tolist())
            nlls.extend(ce.tolist())
            full26.extend(f26.tolist())
    return {
        "n": len(accs),
        "action_acc": round(float(np.mean(accs)), 5),
        "full26_exact": round(float(np.mean(full26)), 5),
        "gold_nll": round(float(np.mean(nlls)), 5),
        "per_item_acc": accs,
        "per_item_nll": nlls,
    }


def _forward_final_visit_action_logits(
    model: CompactFaithfulTRM,
    input_ids: torch.Tensor,
    task_ids: torch.Tensor,
) -> torch.Tensor:
    """Exact 4-visit forward pass with active LoRA hooks on all visits, differentiating the final
    visit V3 (6 weight-tied transformer blocks) for ~4x faster CPU LoRA training with identical
    inference forward dynamics!
    """
    from research_gym.darboux_blc.trm_intertwining import run_single_visit

    B, L = input_ids.shape
    d = model.spec.d_model
    S = model.spec.supervision_steps
    with torch.no_grad():
        x_emb = model.embed_problem(input_ids, task_ids=task_ids)
        y = model.y_init.expand(B, L, d).clone()
        z = model.z_init.expand(B, L, d).clone()
        for _ in range(max(0, S - 1)):
            y, z = run_single_visit(model, x_emb, y, z)
    # Final visit with exact autograd through all 10 weight-tied LoRA linear layers (3 core calls = 6 blocks)
    y_out, _ = run_single_visit(model, x_emb, y.detach(), z.detach())
    return model.lm_head(y_out)[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1]


def _train_lora_adapter(
    model: CompactFaithfulTRM,
    train_samples: list[StagecraftTransitionSample],
    *,
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 36,
    batch_size: int = 8,
    lr: float = 5.0e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    init_deltas: dict[str, torch.Tensor] | None = None,
    # Optional explicit anti-interference & retention terms!
    retain_samples: list[StagecraftTransitionSample] | None = None,
    base_retain_logits: torch.Tensor | None = None,
    anti_slices: list[tuple[list[StagecraftTransitionSample], torch.Tensor]] | None = None,
    lambda_retain_ce: float = 0.0,
    lambda_retain_kl: float = 0.0,
    lambda_anti_kl: float = 0.0,
) -> LoRAWeightAdapter:
    """Train a genuine weight-space LoRA adapter on frozen `model` (base weights never updated!)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    adapter = LoRAWeightAdapter(model, rank=rank, alpha=alpha, seed=seed)
    if init_deltas is not None:
        adapter.load_from_delta_svd(init_deltas)

    opt = torch.optim.AdamW(adapter.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)

    n_tr = len(train_samples)
    n_ret = len(retain_samples) if retain_samples is not None else 0
    use_ret = retain_samples is not None and n_ret > 0 and (lambda_retain_ce > 0.0 or lambda_retain_kl > 0.0)
    use_anti = anti_slices is not None and len(anti_slices) > 0 and lambda_anti_kl > 0.0

    with ActiveLoRAContext(model, adapter):
        for _step in range(steps):
            opt.zero_grad(set_to_none=True)
            idx = rng.integers(0, n_tr, size=min(batch_size, n_tr))
            chosen: list[StagecraftTransitionSample] = [train_samples[int(i)] for i in idx]
            n0 = len(chosen)

            r_idx = None
            n_r = 0
            if use_ret and retain_samples is not None:
                r_idx = rng.integers(0, n_ret, size=min(max(6, batch_size), n_ret))
                chosen.extend(retain_samples[int(i)] for i in r_idx)
                n_r = len(r_idx)

            anti_meta: list[tuple[int, int, np.ndarray, torch.Tensor]] = []
            if use_anti and anti_slices is not None:
                for s_panel, teacher_lg in anti_slices:
                    s_idx = rng.integers(0, len(s_panel), size=min(max(4, batch_size // 2), len(s_panel)))
                    st_off = len(chosen)
                    chosen.extend(s_panel[int(i)] for i in s_idx)
                    anti_meta.append((st_off, len(chosen), s_idx, teacher_lg))

            # Single concatenated forward+backward pass per step across all slices!
            b_all = collate_transition_samples(chosen)
            lg_all = _forward_final_visit_action_logits(model, b_all["input_ids"], b_all["task_ids"])
            tgt_all = b_all["target_ids"][:, 0] - TOK_ACT_ASSIGN_BASE

            loss = F.cross_entropy(lg_all[:n0], tgt_all[:n0])

            if use_ret and r_idx is not None and n_r > 0:
                rlg = lg_all[n0 : n0 + n_r]
                rtgt = tgt_all[n0 : n0 + n_r]
                if lambda_retain_ce > 0.0:
                    loss = loss + lambda_retain_ce * F.cross_entropy(rlg, rtgt)
                if lambda_retain_kl > 0.0 and base_retain_logits is not None:
                    p_base = F.softmax(base_retain_logits[r_idx], dim=-1)
                    loss = loss + lambda_retain_kl * F.kl_div(F.log_softmax(rlg, dim=-1), p_base, reduction="batchmean")

            if anti_meta:
                kl_sum = torch.zeros((), dtype=torch.float32)
                for st_off, en_off, s_idx, teacher_lg in anti_meta:
                    slg = lg_all[st_off:en_off]
                    p_t = F.softmax(teacher_lg[s_idx], dim=-1)
                    kl_sum = kl_sum + F.kl_div(F.log_softmax(slg, dim=-1), p_t, reduction="batchmean")
                loss = loss + lambda_anti_kl * (kl_sum / float(len(anti_meta)))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), 2.0)
            opt.step()
            sched.step()

    adapter.eval()
    return adapter


@torch.no_grad()
def _capture_action_logits(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    delta_or_adapter: dict[str, torch.Tensor] | LoRAWeightAdapter | None = None,
    batch_size: int = 32,
) -> torch.Tensor:
    model.eval()
    lgs: list[torch.Tensor] = []
    with ActiveLoRAContext(model, delta_or_adapter):
        for i in range(0, len(panel), batch_size):
            b = collate_transition_samples(panel[i : i + batch_size])
            out = model(b["input_ids"], task_ids=b["task_ids"])
            lgs.append(out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].detach().float())
    return torch.cat(lgs, dim=0)


# ---------------------------------------------------------------------------
# 4. Regime 2 Runner: 8 Specialists + Pre-Committed 28-Pair Screening Arena
# ---------------------------------------------------------------------------
def run_regime2_cheap_screening_vs_global_d(
    model: CompactFaithfulTRM,
    cohorts: dict[str, Any],
    *,
    adapter_rank: int = 8,
    train_steps: int = 55,
    probe_rank: int = 16,
    seed: int = 2027,
) -> tuple[dict[str, Any], dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]], dict[str, Any]]:
    """Train M=8 genuinely distinct Stagecraft specialists, freeze & SHA-256 commit ALL 28-pair
    predictors BEFORE running the held-out arena, then score cheap screening (ordinary_adapter_sim,
    PCA, CCA) vs local gated JVP vs ungated global D vs shuffled_dir_d!
    """
    t0 = time.perf_counter()
    base_sha_before = hash_model_weights_sha256(model)
    arena_panel = cohorts["arena_panel"]
    ret_dev = cohorts["ret_dev_panel"]
    dev_by_spec = cohorts["dev_by_spec"]
    hold_by_spec = cohorts["hold_by_spec"]

    print("\n=== REGIME 2: TRAINING M=8 REAL WEIGHT-SPACE STAGECRAFT SPECIALISTS (RANK 8) ===", flush=True)
    rollout_step_caps = {1: 24, 2: 48, 3: 80, 4: 110}
    base_arena_ev = evaluate_panel_action_metrics(model, arena_panel, None)
    base_rollout_ev = evaluate_closed_loop_rollouts(model, cohorts["arena_cases"], max_steps_by_w=rollout_step_caps, batch_size=32)
    print(
        f"  [Frozen Base] arena_acc={base_arena_ev['action_acc']:.4f} "
        f"gold_nll={base_arena_ev['gold_nll']:.4f} "
        f"closed_loop_pass={base_rollout_ev['full_trajectory_correctness']:.4f}",
        flush=True,
    )

    spec_factors: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]] = {}
    spec_records: dict[str, Any] = {}

    for idx, sp in enumerate(SPECIALIST_SPECS):
        sid = sp["id"]
        ts = time.perf_counter()
        base_home = evaluate_panel_action_metrics(model, hold_by_spec[sid], None)
        adapter = _train_lora_adapter(
            model,
            dev_by_spec[sid],
            rank=adapter_rank,
            alpha=16.0,
            steps=train_steps,
            batch_size=8,
            lr=5.5e-3,
            seed=seed + 100 + idx,
        )
        fac = adapter.export_factors()
        spec_factors[sid] = fac
        home_ev = evaluate_panel_action_metrics(model, hold_by_spec[sid], adapter)
        arena_ev = evaluate_panel_action_metrics(model, arena_panel, adapter)
        spec_records[sid] = {
            "id": sid,
            "desc": sp["desc"],
            "train_wall_s": round(time.perf_counter() - ts, 2),
            "home_base_acc": base_home["action_acc"],
            "home_spec_acc": home_ev["action_acc"],
            "home_acc_gain": round(home_ev["action_acc"] - base_home["action_acc"], 5),
            "home_nll_gain": round(base_home["gold_nll"] - home_ev["gold_nll"], 5),
            "arena_acc": arena_ev["action_acc"],
            "arena_nll": arena_ev["gold_nll"],
            "arena_nll_gain": round(base_arena_ev["gold_nll"] - arena_ev["gold_nll"], 5),
        }
        print(
            f"  [{sid:18s}] home_acc: {base_home['action_acc']:.3f} -> {home_ev['action_acc']:.3f} "
            f"({spec_records[sid]['home_acc_gain']:+.3f}) | arena_acc={arena_ev['action_acc']:.3f} "
            f"({spec_records[sid]['train_wall_s']:.1f}s)",
            flush=True,
        )

    assert hash_model_weights_sha256(model) == base_sha_before, "Base model weights mutated during adapter training!"

    # ------------------------------------------------------------------
    # Extract Screening Signals strictly on DEV (measuring exact compute cost per method!)
    # ------------------------------------------------------------------
    print("\n=== REGIME 2B: EXTRACTING CHEAP SCREENING vs LOCAL GATED vs UNGATED GLOBAL D (DEV ONLY) ===", flush=True)
    spec_ids = [sp["id"] for sp in SPECIALIST_SPECS]
    pairs: list[tuple[str, str]] = [(spec_ids[i], spec_ids[j]) for i in range(len(spec_ids)) for j in range(i + 1, len(spec_ids))]
    dev_probes = ret_dev[:48]
    dev_jvp_anchors = select_diverse_anchors(ret_dev, n_anchors=3, seed=seed + 303)

    # 1. Cheap screening: ordinary_adapter_sim (0 forward passes!)
    t_sim = time.perf_counter()
    pair_weight_sims = {f"{a}__{b}": compute_ordinary_adapter_sim(spec_factors[a], spec_factors[b]) for a, b in pairs}
    wall_ordinary_sim = round(time.perf_counter() - t_sim, 4)

    # 2. Cheap activation screening: O(M) plain DEV forward passes (0 JVPs!)
    t_act = time.perf_counter()
    with torch.no_grad():
        b_dev = collate_transition_samples(dev_probes)
        base_cap = capture_all_visit_states(model, b_dev)
        base_y_final = _pool_ctrl(base_cap["ys"][-1])  # [48, d]
        base_y_v1 = _pool_ctrl(base_cap["ys"][2])      # [48, d]
        Q_global = _fit_pca_basis(base_y_final, max_rank=probe_rank)
        Q_local = _fit_pca_basis(base_y_v1, max_rank=probe_rank)

        act_shifts_global: dict[str, torch.Tensor] = {}
        for sid in spec_ids:
            dw = {p: s * (B @ A) for p, (B, A, s) in spec_factors[sid].items()}
            with ActiveLoRAContext(model, dw):
                cap_s = capture_all_visit_states(model, b_dev)
            act_shifts_global[sid] = _pool_ctrl(cap_s["ys"][-1]) - base_y_final  # [48, d]
    wall_act_extract = round(time.perf_counter() - t_act, 3)

    # Compute PCA & CCA screening scores from activation shifts
    t_pca = time.perf_counter()
    pair_pca_scores: dict[str, float] = {}
    pair_cca_scores: dict[str, float] = {}
    for a, b in pairs:
        sa = act_shifts_global[a].double()
        sb = act_shifts_global[b].double()
        # PCA screen: cosine similarity inside top-16 PCA subspace + norm compatibility
        pa = sa @ Q_global.double()
        pb = sb @ Q_global.double()
        cos_pca = float((pa * pb).sum().item() / (math.sqrt(float((pa * pa).sum().item()) * float((pb * pb).sum().item())) + 1e-12))
        pair_pca_scores[f"{a}__{b}"] = cos_pca

        # Regularized CCA top canonical correlation between activation shifts
        x1 = sa - sa.mean(dim=0, keepdim=True)
        x2 = sb - sb.mean(dim=0, keepdim=True)
        # Project to shared 32-dim PCA of [x1; x2] for stable small-N CCA
        _, _, vt_ab = torch.linalg.svd(torch.cat([x1, x2], dim=0), full_matrices=False)
        U_ab = vt_ab[: min(probe_rank, vt_ab.shape[0]), :].T
        z1 = x1 @ U_ab
        z2 = x2 @ U_ab
        r_ab = z1.shape[1]
        reg = 1e-2 * torch.eye(r_ab, dtype=torch.float64)
        s11 = (z1.T @ z1) / len(z1) + reg
        s22 = (z2.T @ z2) / len(z2) + reg
        s12 = (z1.T @ z2) / len(z1)
        e1, v1 = torch.linalg.eigh(0.5 * (s11 + s11.T))
        e2, v2 = torch.linalg.eigh(0.5 * (s22 + s22.T))
        k_cca = ((v1 * e1.clamp_min(1e-8).rsqrt()) @ v1.T) @ s12 @ ((v2 * e2.clamp_min(1e-8).rsqrt()) @ v2.T)
        sv_cca = torch.linalg.svdvals(k_cca)
        pair_cca_scores[f"{a}__{b}"] = float(sv_cca[: min(8, len(sv_cca))].mean().item()) * (1.0 if cos_pca >= 0 else -1.0)
    wall_pca_cca = round(wall_act_extract + (time.perf_counter() - t_pca), 3)

    # 3. Local Gated JVP screening (1-visit V1_1vis) vs Ungated Global JVP screening (4-visit V0_4vis_global)
    def _extract_adapter_jvps(scope_id: str, Q_basis: torch.Tensor) -> tuple[dict[str, list[torch.Tensor]], float, float]:
        tj = time.perf_counter()
        jvps: dict[str, list[torch.Tensor]] = {}
        captures: list[float] = []
        for sid in spec_ids:
            dw = {p: s * (B @ A) for p, (B, A, s) in spec_factors[sid].items()}
            mats: list[torch.Tensor] = []
            with ActiveLoRAContext(model, dw):
                for anc in dev_jvp_anchors:
                    Y = extract_probe_jvp_matrix(model, anc, scope_id, Q_basis)
                    J_k = Q_basis.T @ Y  # [k, k]
                    cap_frac = float(((J_k) ** 2).sum().item() / (float((Y ** 2).sum().item()) + 1e-12))
                    captures.append(cap_frac)
                    mats.append(J_k)
            jvps[sid] = mats
        return jvps, round(time.perf_counter() - tj, 2), round(float(np.mean(captures)), 5)

    local_jvps, wall_local_jvp, local_energy_cap = _extract_adapter_jvps("V1_1vis", Q_local)
    global_jvps, wall_global_jvp, global_energy_cap = _extract_adapter_jvps("V0_4vis_global", Q_global)
    print(
        f"  [Screening Compute] ordinary_sim={wall_ordinary_sim:.3f}s | pca/cca={wall_pca_cca:.2f}s | "
        f"local_1vis_jvp={wall_local_jvp:.1f}s (E_cap={local_energy_cap:.3f}) | "
        f"global_4vis_jvp={wall_global_jvp:.1f}s (E_cap={global_energy_cap:.3f})",
        flush=True,
    )

    def _intertwiner_compat_score(
        j1_list: list[torch.Tensor],
        j2_list: list[torch.Tensor],
        Q_basis: torch.Tensor,
        *,
        rotate_j2: torch.Tensor | None = None,
    ) -> float:
        j2_use = [rotate_j2 @ j @ rotate_j2.T for j in j2_list] if rotate_j2 is not None else j2_list
        D_amb = _fit_d_adapter_style_pca_intertwiner(j1_list, j2_use, Q1=Q_basis, Q2=Q_basis, rank=probe_rank, steps=120)
        D_k = Q_basis.T @ D_amb @ Q_basis
        # Negative scale-invariant relative intertwining residual (higher = predicted more compatible!)
        num = sum(float(((D_k @ j1 - j2 @ D_k) ** 2).sum().item()) for j1, j2 in zip(j1_list, j2_use))
        den = float((D_k ** 2).sum().item()) * sum(0.5 * (float((j1 ** 2).sum().item()) + float((j2 ** 2).sum().item())) for j1, j2 in zip(j1_list, j2_use)) + 1e-12
        return -math.sqrt(num / den)

    g_r = torch.Generator().manual_seed(seed + 888)
    R_k, _ = torch.linalg.qr(torch.randn((probe_rank, probe_rank), generator=g_r))

    preds_by_method: dict[str, dict[str, float]] = {
        "ordinary_adapter_sim": {},
        "cheap_pca_act_screen": {},
        "cheap_cca_act_screen": {},
        "local_gated_jvp_screen": {},
        "ungated_global_d": {},
        "shuffled_dir_d": {},
        "shuffled_pred_null": {},
    }
    rng_null = np.random.default_rng(seed + 909)
    null_perm = rng_null.normal(size=len(pairs))

    for pi, (a, b) in enumerate(pairs):
        pk = f"{a}__{b}"
        preds_by_method["ordinary_adapter_sim"][pk] = round(pair_weight_sims[pk]["weight_cosine"], 6)
        preds_by_method["cheap_pca_act_screen"][pk] = round(pair_pca_scores[pk], 6)
        preds_by_method["cheap_cca_act_screen"][pk] = round(pair_cca_scores[pk], 6)
        preds_by_method["local_gated_jvp_screen"][pk] = round(_intertwiner_compat_score(local_jvps[a], local_jvps[b], Q_local), 6)
        preds_by_method["ungated_global_d"][pk] = round(_intertwiner_compat_score(global_jvps[a], global_jvps[b], Q_global), 6)
        preds_by_method["shuffled_dir_d"][pk] = round(_intertwiner_compat_score(global_jvps[a], global_jvps[b], Q_global, rotate_j2=R_k), 6)
        preds_by_method["shuffled_pred_null"][pk] = round(float(null_perm[pi]), 6)

    # Cryptographic Pre-Arena Lock BEFORE running the 28-pair held-out arena!
    pre_arena_lock_ts = datetime.now(timezone.utc).isoformat()
    pre_arena_sha = hashlib.sha256(
        json.dumps(preds_by_method, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # ------------------------------------------------------------------
    # Run Fresh Held-Out 28-Pair Adapter Arena (Transition Acc + Gold NLL + Closed-Loop Rollout!)
    # ------------------------------------------------------------------
    print(f"\n=== REGIME 2C: RUNNING 28-PAIR HELD-OUT ARENA (PRE-ARENA SHA={pre_arena_sha[:16]}...) ===", flush=True)
    arena_start_ts = datetime.now(timezone.utc).isoformat()
    t_arena = time.perf_counter()

    pair_arena_results: dict[str, Any] = {}
    truth_acc: list[float] = []
    truth_synergy: list[float] = []
    truth_nll_gain: list[float] = []
    truth_rollout: list[float] = []

    for pi, (a, b) in enumerate(pairs):
        pk = f"{a}__{b}"
        dw_blend = blend_adapter_deltas(spec_factors[a], spec_factors[b], w_a=0.5, w_b=0.5)
        ev = evaluate_panel_action_metrics(model, arena_panel, dw_blend)
        # Also evaluate closed-loop verified Stagecraft rollout on the pair's combined cases!
        with ActiveLoRAContext(model, dw_blend):
            rv = evaluate_closed_loop_rollouts(model, cohorts["arena_cases"], max_steps_by_w=rollout_step_caps, batch_size=32)
        ro_pass = float(rv["full_trajectory_correctness"])
        parent_mean_acc = 0.5 * (spec_records[a]["arena_acc"] + spec_records[b]["arena_acc"])
        syn_acc = round(ev["action_acc"] - parent_mean_acc, 5)
        nll_gain = round(base_arena_ev["gold_nll"] - ev["gold_nll"], 5)

        pair_arena_results[pk] = {
            "spec_a": a,
            "spec_b": b,
            "blend_arena_acc": ev["action_acc"],
            "blend_full26_exact": ev["full26_exact"],
            "blend_gold_nll": ev["gold_nll"],
            "blend_nll_gain_vs_base": nll_gain,
            "parent_mean_arena_acc": round(parent_mean_acc, 5),
            "synergy_vs_parent_mean": syn_acc,
            "delta_vs_frozen_base_acc": round(ev["action_acc"] - base_arena_ev["action_acc"], 5),
            "closed_loop_pass_rate": round(ro_pass, 5),
            "delta_vs_base_closed_loop": round(ro_pass - float(base_rollout_ev["full_trajectory_correctness"]), 5),
        }
        truth_acc.append(ev["action_acc"])
        truth_synergy.append(syn_acc)
        truth_nll_gain.append(nll_gain)
        truth_rollout.append(ro_pass)
        if (pi + 1) % 7 == 0 or pi == len(pairs) - 1:
            print(
                f"  [Arena {pi+1:2d}/28] {pk:36s}: acc={ev['action_acc']:.3f} (syn={syn_acc:+.3f}) | "
                f"rollout={ro_pass:.3f} (base={base_rollout_ev['full_trajectory_correctness']:.3f})",
                flush=True,
            )

    wall_arena = round(time.perf_counter() - t_arena, 2)
    pair_keys = [f"{a}__{b}" for a, b in pairs]
    y_acc = np.asarray(truth_acc, dtype=np.float64)
    y_syn = np.asarray(truth_synergy, dtype=np.float64)
    y_nll = np.asarray(truth_nll_gain, dtype=np.float64)
    y_ro = np.asarray(truth_rollout, dtype=np.float64)

    n_below_base_acc = int(np.sum(y_acc < base_arena_ev["action_acc"]))
    n_below_base_ro = int(np.sum(y_ro < float(base_rollout_ev["full_trajectory_correctness"])))
    print(
        f"  [Arena Summary] mean_acc={y_acc.mean():.4f} (base={base_arena_ev['action_acc']:.4f}, {n_below_base_acc}/28 below base) | "
        f"mean_rollout={y_ro.mean():.4f} (base={base_rollout_ev['full_trajectory_correctness']:.4f}, {n_below_base_ro}/28 below base)",
        flush=True,
    )

    # Score every screening method against all 4 ground-truth arena targets
    screening_leaderboard: dict[str, Any] = {}
    targets = {
        "arena_action_acc": y_acc,
        "arena_synergy_vs_parents": y_syn,
        "arena_gold_nll_gain": y_nll,
        "arena_closed_loop_pass": y_ro,
    }
    for tname, y_vec in targets.items():
        rows = {}
        for mname, pmap in preds_by_method.items():
            p_vec = np.asarray([pmap[k] for k in pair_keys], dtype=np.float64)
            rho, ci95 = bootstrap_spearman_ci(p_vec, y_vec, n_boot=2000, seed=seed + 55)
            rows[mname] = {
                "spearman_rho": rho,
                "spearman_ci95": ci95,
                "kendall_tau": round(kendall_tau_b(p_vec, y_vec), 5),
                "pearson_r": round(pearson_r(p_vec, y_vec), 5),
                "regret": topk_regret(p_vec, y_vec, ks=(1, 3, 5)),
            }
        # Holm-Bonferroni contrasts: ungated_global_d vs cheap screening & shuffled_dir_d
        p_global = np.asarray([preds_by_method["ungated_global_d"][k] for k in pair_keys], dtype=np.float64)
        contrasts = []
        raw_ps = []
        for other in ("ordinary_adapter_sim", "cheap_pca_act_screen", "cheap_cca_act_screen", "local_gated_jvp_screen", "shuffled_dir_d"):
            p_o = np.asarray([preds_by_method[other][k] for k in pair_keys], dtype=np.float64)
            cs = paired_spearman_contrast(p_global, p_o, y_vec, n_boot=2000, seed=seed + 77)
            raw_ps.append(cs["p_value"])
            contrasts.append({"contrast": f"ungated_global_d_vs_{other}", **cs})
        for c, ph in zip(contrasts, holm_bonferroni(raw_ps)):
            c["p_holm"] = ph
            c["significant_05"] = bool(ph < 0.05)

        screening_leaderboard[tname] = {"methods": rows, "global_d_contrasts_holm": contrasts}

    # Fail-closed promotion check for ungated_global_d & local_gated_jvp_screen
    def _beats_cheap_and_shuffle(mname: str, target_key: str) -> bool:
        tb = screening_leaderboard[target_key]["methods"]
        rho_m = tb[mname]["spearman_rho"]
        reg3_m = tb[mname]["regret"]["top3"]["mean_topk_regret"]
        cheap_best_rho = max(tb["ordinary_adapter_sim"]["spearman_rho"], tb["cheap_pca_act_screen"]["spearman_rho"])
        shuf_rho = tb["shuffled_dir_d"]["spearman_rho"]
        cheap_best_reg3 = min(tb["ordinary_adapter_sim"]["regret"]["top3"]["mean_topk_regret"], tb["cheap_pca_act_screen"]["regret"]["top3"]["mean_topk_regret"])
        return bool(rho_m > cheap_best_rho + 0.05 and rho_m > shuf_rho + 0.05 and reg3_m < cheap_best_reg3)

    global_d_promoted = bool(
        _beats_cheap_and_shuffle("ungated_global_d", "arena_action_acc")
        and _beats_cheap_and_shuffle("ungated_global_d", "arena_closed_loop_pass")
    )

    receipt = {
        "regime": "cheap_screening_vs_global_intertwiner_28pair_arena",
        "base_weights_sha256": base_sha_before,
        "base_weights_bit_identical": True,
        "pre_arena_lock_utc": pre_arena_lock_ts,
        "arena_start_utc": arena_start_ts,
        "pre_arena_predictions_sha256": pre_arena_sha,
        "frozen_base_arena": {
            "action_acc": base_arena_ev["action_acc"],
            "full26_exact": base_arena_ev["full26_exact"],
            "gold_nll": base_arena_ev["gold_nll"],
            "closed_loop_pass_rate": round(float(base_rollout_ev["full_trajectory_correctness"]), 5),
        },
        "arena_interference_summary": {
            "n_pairs": len(pairs),
            "mean_blend_action_acc": round(float(y_acc.mean()), 5),
            "pairs_below_frozen_base_acc": n_below_base_acc,
            "mean_blend_synergy_vs_parents": round(float(y_syn.mean()), 5),
            "mean_blend_closed_loop_pass": round(float(y_ro.mean()), 5),
            "pairs_below_frozen_base_rollout": n_below_base_ro,
        },
        "screening_compute_seconds": {
            "ordinary_adapter_sim": wall_ordinary_sim,
            "cheap_pca_act_screen": wall_pca_cca,
            "cheap_cca_act_screen": wall_pca_cca,
            "local_gated_jvp_screen": wall_local_jvp,
            "ungated_global_d": wall_global_jvp,
            "full_28pair_arena_eval": wall_arena,
        },
        "jvp_pca_energy_capture": {
            "local_1vis_r16": local_energy_cap,
            "global_4vis_r16": global_energy_cap,
        },
        "specialists": spec_records,
        "pre_arena_predictions": preds_by_method,
        "pair_arena_results": pair_arena_results,
        "screening_leaderboard": screening_leaderboard,
        "global_d_promotion_decision": "PROMOTED" if global_d_promoted else "PROMOTION_DENIED_RETAIN_CHEAP_SCREENING",
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    return receipt, spec_factors, spec_records


# ---------------------------------------------------------------------------
# 5. Regime 3 Runner: Explicit Anti-Interference & Retention Training vs Naive Composition
# ---------------------------------------------------------------------------
REGIME3_PAIRS: tuple[tuple[str, str], ...] = (
    ("spec_k4_ood", "spec_automaton_ood"),
    ("spec_k4_ood", "spec_w2_nav"),
    ("spec_k4_ood", "spec_repair_unsat"),
    ("spec_automaton_ood", "spec_w4_hard"),
    ("spec_automaton_ood", "spec_decide_unsat"),
    ("spec_w2_nav", "spec_repair_unsat"),
    ("spec_w4_hard", "spec_jacobean"),
    ("spec_assign_mrv", "spec_decide_unsat"),
)


def run_regime3_anti_interference_retention(
    model: CompactFaithfulTRM,
    cohorts: dict[str, Any],
    spec_factors: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor, float]]],
    *,
    combined_rank: int = 16,
    train_steps: int = 60,
    seed: int = 2027,
) -> dict[str, Any]:
    """Benchmark 6 matched-budget composition strategies across 8 diverse specialist pairs on a
    non-compensatory 3D EvalMath frontier: (Slice_A, Slice_B, Slice_Retain) + Closed-Loop Rollouts!
    """
    t0 = time.perf_counter()
    base_sha = hash_model_weights_sha256(model)
    dev_by_spec = cohorts["dev_by_spec"]
    hold_by_spec = cohorts["hold_by_spec"]
    hold_cases_by_spec = cohorts["hold_cases_by_spec"]
    ret_dev = cohorts["ret_dev_panel"]
    ret_hold = cohorts["ret_hold_panel"]
    ret_hold_cases = cohorts["ret_hold_cases"]

    print("\n=== REGIME 3: EXPLICIT ANTI-INTERFERENCE / RETENTION TRAINING vs NAIVE COMPOSITION ===", flush=True)
    # Pre-cache frozen base logits on retention DEV slice and clean accuracy on retention HOLDOUT
    rollout_step_caps = {1: 24, 2: 48, 3: 80, 4: 110}
    base_ret_dev_logits = _capture_action_logits(model, ret_dev, None)
    base_ret_hold_ev = evaluate_panel_action_metrics(model, ret_hold, None)
    base_ret_ro_ev = evaluate_closed_loop_rollouts(model, ret_hold_cases, max_steps_by_w=rollout_step_caps, batch_size=32)

    # Pre-cache single-specialist teacher logits on their own DEV slices (for anti-interference distillation!)
    spec_dev_teacher_logits: dict[str, torch.Tensor] = {}
    for sid, fac in spec_factors.items():
        dw = {p: s * (B @ A) for p, (B, A, s) in fac.items()}
        spec_dev_teacher_logits[sid] = _capture_action_logits(model, dev_by_spec[sid], dw)

    methods_order = (
        "frozen_base",
        "naive_linear_blend",
        "zero_shot_local_orth_conj",
        "naive_joint_sft",
        "anti_interference_retention_sft",
        "gated_local_d_plus_retention_sft",
    )

    per_pair_records: list[dict[str, Any]] = []
    agg_lists: dict[str, dict[str, list[float]]] = {
        m: {"acc_a": [], "acc_b": [], "acc_ret": [], "mean_3": [], "worst_slice": [], "zero_reg": [], "rollout": [], "wall_s": []}
        for m in methods_order
    }

    for pi, (sa, sb) in enumerate(REGIME3_PAIRS):
        pair_id = f"{sa}__{sb}"
        hold_a = hold_by_spec[sa]
        hold_b = hold_by_spec[sb]
        dev_joint = list(dev_by_spec[sa][:48]) + list(dev_by_spec[sb][:48])
        rollout_cases = list(hold_cases_by_spec[sa][:4]) + list(hold_cases_by_spec[sb][:4]) + list(ret_hold_cases[:4])

        # Prepare all 6 composition adapters
        t1 = time.perf_counter()
        dw_blend = blend_adapter_deltas(spec_factors[sa], spec_factors[sb], w_a=0.5, w_b=0.5)
        w_blend = time.perf_counter() - t1

        t2 = time.perf_counter()
        dw_orth = orthogonalized_local_merge_deltas(spec_factors[sa], spec_factors[sb], w_a=0.65, w_b=0.65, orth_strength=0.85)
        w_orth = time.perf_counter() - t2

        t3 = time.perf_counter()
        ad_naive_joint = _train_lora_adapter(
            model,
            dev_joint,
            rank=combined_rank,
            alpha=32.0,
            steps=train_steps,
            batch_size=8,
            lr=4.0e-3,
            seed=seed + 500 + pi,
            init_deltas=dw_blend,
        )
        w_naive_joint = time.perf_counter() - t3

        t4 = time.perf_counter()
        ad_air = _train_lora_adapter(
            model,
            dev_joint,
            rank=combined_rank,
            alpha=32.0,
            steps=train_steps,
            batch_size=8,
            lr=4.0e-3,
            seed=seed + 600 + pi,
            init_deltas=dw_blend,
            retain_samples=ret_dev,
            base_retain_logits=base_ret_dev_logits,
            anti_slices=[(dev_by_spec[sa], spec_dev_teacher_logits[sa]), (dev_by_spec[sb], spec_dev_teacher_logits[sb])],
            lambda_retain_ce=0.80,
            lambda_retain_kl=0.50,
            lambda_anti_kl=0.40,
        )
        w_air = time.perf_counter() - t4

        t5 = time.perf_counter()
        ad_gated_air = _train_lora_adapter(
            model,
            dev_joint,
            rank=combined_rank,
            alpha=32.0,
            steps=train_steps,
            batch_size=8,
            lr=4.0e-3,
            seed=seed + 600 + pi,  # exact same batch/training seed to isolate initialization effect!
            init_deltas=dw_orth,
            retain_samples=ret_dev,
            base_retain_logits=base_ret_dev_logits,
            anti_slices=[(dev_by_spec[sa], spec_dev_teacher_logits[sa]), (dev_by_spec[sb], spec_dev_teacher_logits[sb])],
            lambda_retain_ce=0.80,
            lambda_retain_kl=0.50,
            lambda_anti_kl=0.40,
        )
        w_gated_air = time.perf_counter() - t5

        method_objs: dict[str, tuple[Any, float]] = {
            "frozen_base": (None, 0.0),
            "naive_linear_blend": (dw_blend, w_blend),
            "zero_shot_local_orth_conj": (dw_orth, w_orth),
            "naive_joint_sft": (ad_naive_joint, w_naive_joint),
            "anti_interference_retention_sft": (ad_air, w_air),
            "gated_local_d_plus_retention_sft": (ad_gated_air, w_gated_air),
        }

        pair_res: dict[str, Any] = {"pair_id": pair_id, "spec_a": sa, "spec_b": sb, "methods": {}}
        base_m3 = 0.0
        base_ret_acc = base_ret_hold_ev["action_acc"]

        for mname in methods_order:
            obj, ws = method_objs[mname]
            ev_a = evaluate_panel_action_metrics(model, hold_a, obj)
            ev_b = evaluate_panel_action_metrics(model, hold_b, obj)
            ev_r = base_ret_hold_ev if mname == "frozen_base" else evaluate_panel_action_metrics(model, ret_hold, obj)
            with ActiveLoRAContext(model, obj):
                ro = evaluate_closed_loop_rollouts(model, rollout_cases, max_steps_by_w=rollout_step_caps, batch_size=32)
            ro_pass = float(ro["full_trajectory_correctness"])

            aa, ab, ar = ev_a["action_acc"], ev_b["action_acc"], ev_r["action_acc"]
            m3 = (aa + ab + ar) / 3.0
            worst = min(aa, ab, ar)
            if mname == "frozen_base":
                base_m3 = m3
            zero_reg = int((ar >= base_ret_acc - 0.01) and (m3 > base_m3 + 1e-5))

            pair_res["methods"][mname] = {
                "acc_slice_a": aa,
                "acc_slice_b": ab,
                "acc_slice_retain": ar,
                "mean_3slice_acc": round(m3, 5),
                "worst_slice_acc": round(worst, 5),
                "retain_delta_vs_base": round(ar - base_ret_acc, 5),
                "zero_regression_pass": bool(zero_reg),
                "closed_loop_rollout_pass": round(ro_pass, 5),
                "train_wall_s": round(ws, 2),
            }
            agg_lists[mname]["acc_a"].append(aa)
            agg_lists[mname]["acc_b"].append(ab)
            agg_lists[mname]["acc_ret"].append(ar)
            agg_lists[mname]["mean_3"].append(m3)
            agg_lists[mname]["worst_slice"].append(worst)
            agg_lists[mname]["zero_reg"].append(float(zero_reg))
            agg_lists[mname]["rollout"].append(ro_pass)
            agg_lists[mname]["wall_s"].append(ws)

        per_pair_records.append(pair_res)
        fb = pair_res["methods"]["frozen_base"]
        nb = pair_res["methods"]["naive_linear_blend"]
        nj = pair_res["methods"]["naive_joint_sft"]
        ar_m = pair_res["methods"]["anti_interference_retention_sft"]
        ga_m = pair_res["methods"]["gated_local_d_plus_retention_sft"]
        print(
            f"  [{pi+1}/8 {pair_id:34s}] worst_slice: base={fb['worst_slice_acc']:.3f} | "
            f"blend={nb['worst_slice_acc']:.3f} | joint={nj['worst_slice_acc']:.3f}(ret={nj['acc_slice_retain']:.3f}) | "
            f"AIR={ar_m['worst_slice_acc']:.3f}(ret={ar_m['acc_slice_retain']:.3f}, ro={ar_m['closed_loop_rollout_pass']:.2f}) | "
            f"Gated+AIR={ga_m['worst_slice_acc']:.3f}(ro={ga_m['closed_loop_rollout_pass']:.2f})",
            flush=True,
        )

    assert hash_model_weights_sha256(model) == base_sha, "Base model weights mutated in Regime 3!"

    # Aggregate 3D non-compensatory EvalMath frontier + paired Holm-Bonferroni contrasts
    summary_by_method: dict[str, Any] = {}
    for mname in methods_order:
        al = agg_lists[mname]
        summary_by_method[mname] = {
            "mean_acc_slice_a": round(float(np.mean(al["acc_a"])), 5),
            "mean_acc_slice_b": round(float(np.mean(al["acc_b"])), 5),
            "mean_acc_slice_retain": round(float(np.mean(al["acc_ret"])), 5),
            "mean_3slice_acc": round(float(np.mean(al["mean_3"])), 5),
            "mean_worst_slice_acc": round(float(np.mean(al["worst_slice"])), 5),
            "zero_regression_pass_rate": round(float(np.mean(al["zero_reg"])), 5),
            "mean_closed_loop_rollout": round(float(np.mean(al["rollout"])), 5),
            "mean_train_wall_s": round(float(np.mean(al["wall_s"])), 2),
        }

    # Paired bootstrap contrasts on worst_slice_acc AND mean_3slice_acc AND closed_loop_rollout
    contrasts_by_metric: dict[str, list[dict[str, Any]]] = {}
    for metric_key in ("worst_slice", "mean_3", "acc_ret", "rollout"):
        clist = []
        raw_ps = []
        for other in ("frozen_base", "naive_linear_blend", "zero_shot_local_orth_conj", "naive_joint_sft", "gated_local_d_plus_retention_sft"):
            bs = paired_root_bootstrap(
                agg_lists["anti_interference_retention_sft"][metric_key],
                agg_lists[other][metric_key],
                n_boot=2500,
                seed=seed + 707,
            )
            raw_ps.append(bs["p_value"])
            clist.append({"contrast": f"air_sft_vs_{other}", **bs})
        for c, ph in zip(clist, holm_bonferroni(raw_ps)):
            c["p_holm"] = ph
            c["significant_05"] = bool(ph < 0.05)
        contrasts_by_metric[metric_key] = clist

    return {
        "regime": "anti_interference_and_retention_adapter_composition",
        "base_weights_sha256": base_sha,
        "base_weights_bit_identical": True,
        "n_pairs": len(REGIME3_PAIRS),
        "combined_adapter_rank": combined_rank,
        "train_steps": train_steps,
        "base_retention_holdout_acc": base_ret_hold_ev["action_acc"],
        "base_retention_closed_loop": round(float(base_ret_ro_ev["full_trajectory_correctness"]), 5),
        "summary_by_method": summary_by_method,
        "paired_contrasts_holm": contrasts_by_metric,
        "per_pair_records": per_pair_records,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
