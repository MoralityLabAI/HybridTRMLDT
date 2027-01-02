"""Conditional BAE/BPD Causal Visit Localization & Caterpillar Comparison for Dendritic TRMs.

Invoked ONLY IF an open dendritic arm passes a preregistered fresh held-out win gate.

Measures where dendritic residual contributions act across recurrent visits V0..V_{S-1}
of CompactFaithfulTRM:
  1. Per-visit dendritic delta L2 norm & relative energy across V0..V3.
  2. Visit-selective dendritic ablation (zeroing dendritic delta ONLY during visit v)
     vs dose-matched orthogonal sham injection (rotating dendritic delta by a random
     norm-preserving orthogonal matrix at visit v) on closed-loop exact solve & action prob.
  3. Cross-visit Caterpillar residual-reuse test (compared against BPD-caterpillar-cache-01
     @ 2bf1f2d1): tests whether caching dendritic deltas from early visits and reusing them
     on later visits (`delta_v := alpha * delta_prev`) recovers the dendritic gain or whether
     dendrites compute visit-specific non-stationary corrections.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM
from research_gym.stagecraft_trm_compact.trajectory_env import (
    TOK_ACT_ASSIGN_BASE,
    TOK_ACT_DECIDE_UNSAT,
    EvalPuzzleCase,
    StagecraftTransitionSample,
    collate_transition_samples,
)

from .accounting import holm_bonferroni, paired_root_cluster_bootstrap
from .dendritic_modules import iter_dendritic_modules
from .device_eval import evaluate_closed_loop_rollouts_device


def _random_orthogonal_matrix(d: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn((d, d), generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(a)
    sign = torch.sign(torch.diag(r))
    sign[sign == 0] = 1.0
    q = q * sign.unsqueeze(0)
    return q.to(device=device, dtype=dtype)


@torch.no_grad()
def localize_dendritic_causal_visits(
    model: CompactFaithfulTRM,
    panel: list[StagecraftTransitionSample],
    rollout_cases: list[EvalPuzzleCase],
    *,
    device: torch.device,
    seed: int = 9001,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Localize causal dendritic contribution per recurrent visit V0..V_{S-1} with dose-matched shams
    and test Caterpillar-style cross-visit dendritic residual reuse."""
    model.eval()
    dmods = list(iter_dendritic_modules(model))
    if not dmods:
        return {"skipped": True, "reason": "no_dendritic_modules"}

    S = int(model.spec.supervision_steps)
    passes_per_visit = int(model.spec.t_cycles * (model.spec.n_inner + 1))
    n_wrapped = len(dmods)
    calls_per_visit = passes_per_visit * n_wrapped

    # 1. Measure per-visit dendritic norm & cosine similarity across visits on fresh panel
    sub = panel[: min(128, len(panel))]
    batch = collate_transition_samples(sub)
    x_in = batch["input_ids"].to(device)
    t_in = batch["task_ids"].to(device)
    tgt_act = batch["target_ids"][:, 0].to(device) - TOK_ACT_ASSIGN_BASE

    visit_norms = [[] for _ in range(S)]
    visit_vecs: dict[tuple[int, str], list[torch.Tensor]] = {}
    call_counter = {"n": 0}

    def _probe_hook(layer_name: str, delta: torch.Tensor) -> torch.Tensor:
        v = min(S - 1, call_counter["n"] // calls_per_visit)
        call_counter["n"] += 1
        visit_norms[v].append(float(delta.detach().norm(dim=-1).mean().item()))
        visit_vecs.setdefault((v, layer_name), []).append(delta.detach().mean(dim=1).cpu())
        return delta

    for _, dm in dmods:
        dm._delta_intervention_fn = _probe_hook
    try:
        clean_out = model(x_in, task_ids=t_in)
    finally:
        for _, dm in dmods:
            dm._delta_intervention_fn = None

    clean_probs = F.softmax(
        clean_out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1
    )
    clean_p_tgt = clean_probs[torch.arange(len(sub), device=device), tgt_act]
    clean_acc = float((clean_probs.argmax(dim=-1) == tgt_act).float().mean().item())

    # Inter-visit cosine similarity of dendritic deltas (Caterpillar reuse alignment metric)
    inter_visit_cos: dict[str, float] = {}
    for v in range(1, S):
        coss = []
        for lname, _ in dmods:
            prev_list = visit_vecs.get((v - 1, lname), [])
            cur_list = visit_vecs.get((v, lname), [])
            if prev_list and cur_list:
                p_vec = torch.stack(prev_list).mean(dim=0).reshape(-1)
                c_vec = torch.stack(cur_list).mean(dim=0).reshape(-1)
                denom = (p_vec.norm() * c_vec.norm()).clamp_min(1e-8)
                coss.append(float((p_vec @ c_vec / denom).item()))
        inter_visit_cos[f"V{v-1}_to_V{v}"] = round(float(np.mean(coss)) if coss else 0.0, 5)

    # 2. Visit-selective ablation vs dose-matched orthogonal sham on panel + rollout subset
    q_orth = _random_orthogonal_matrix(model.spec.d_model, seed=seed, device=device, dtype=torch.float32)
    visit_reports: list[dict[str, Any]] = []
    raw_ps: list[float] = []

    # Clean rollout baseline on subset for fast exact verification
    ro_subset = rollout_cases[: min(64, len(rollout_cases))]
    clean_ro = evaluate_closed_loop_rollouts_device(model, ro_subset, device=device, batch_size=batch_size)

    # Global ablation (zero all dendrites at all visits)
    def _zero_all(lname: str, delta: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(delta)

    for _, dm in dmods:
        dm._delta_intervention_fn = _zero_all
    try:
        all_ab_out = model(x_in, task_ids=t_in)
        all_ab_ro = evaluate_closed_loop_rollouts_device(model, ro_subset, device=device, batch_size=batch_size)
    finally:
        for _, dm in dmods:
            dm._delta_intervention_fn = None

    all_ab_probs = F.softmax(
        all_ab_out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1
    )
    all_ab_p_tgt = all_ab_probs[torch.arange(len(sub), device=device), tgt_act]
    all_ab_drop = float((clean_p_tgt - all_ab_p_tgt).mean().item())

    for v in range(S):
        # (a) Ablate dendrites ONLY at visit v
        ctr = {"n": 0}

        def _ablate_v(lname: str, delta: torch.Tensor, target_v: int = v) -> torch.Tensor:
            cur_v = min(S - 1, ctr["n"] // calls_per_visit)
            ctr["n"] += 1
            if cur_v == target_v:
                return torch.zeros_like(delta)
            return delta

        for _, dm in dmods:
            dm._delta_intervention_fn = _ablate_v
        try:
            ctr["n"] = 0
            out_ab = model(x_in, task_ids=t_in)
        finally:
            for _, dm in dmods:
                dm._delta_intervention_fn = None

        p_ab = F.softmax(
            out_ab.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1
        )
        p_ab_tgt = p_ab[torch.arange(len(sub), device=device), tgt_act]
        ab_prob_drop = (clean_p_tgt - p_ab_tgt).detach().cpu().tolist()

        # (b) Dose-matched orthogonal sham at visit v (exact identical L2 norm, orthogonal direction)
        def _sham_v(lname: str, delta: torch.Tensor, target_v: int = v) -> torch.Tensor:
            cur_v = min(S - 1, ctr["n"] // calls_per_visit)
            ctr["n"] += 1
            if cur_v == target_v:
                rot = torch.matmul(delta, q_orth.to(dtype=delta.dtype))
                # Exact per-token norm preservation
                n_orig = delta.norm(dim=-1, keepdim=True)
                n_rot = rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                return rot * (n_orig / n_rot)
            return delta

        for _, dm in dmods:
            dm._delta_intervention_fn = _sham_v
        try:
            ctr["n"] = 0
            out_sh = model(x_in, task_ids=t_in)
        finally:
            for _, dm in dmods:
                dm._delta_intervention_fn = None

        p_sh = F.softmax(
            out_sh.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1
        )
        p_sh_tgt = p_sh[torch.arange(len(sub), device=device), tgt_act]
        sh_prob_drop = (clean_p_tgt - p_sh_tgt).detach().cpu().tolist()

        # Closed-loop rollout under visit-v ablation (resets counter before each forward call via wrapper!)
        ro_ab_scores = _rollout_with_visit_intervention(
            model, dmods, ro_subset, device=device, batch_size=batch_size, mode="ablate", target_v=v, q_orth=q_orth,
            calls_per_visit=calls_per_visit, S=S,
        )
        ro_sh_scores = _rollout_with_visit_intervention(
            model, dmods, ro_subset, device=device, batch_size=batch_size, mode="sham", target_v=v, q_orth=q_orth,
            calls_per_visit=calls_per_visit, S=S,
        )

        # Statistical contrast: real visit-v ablation drop vs zero (and vs sham)
        bs_ab = paired_root_cluster_bootstrap(
            [clean_p_tgt.detach().cpu().tolist()],
            [p_ab_tgt.detach().cpu().tolist()],
            n_boot=2000,
            seed=seed + v,
        )
        raw_ps.append(bs_ab["p_value"])
        visit_reports.append(
            {
                "visit": f"V{v}",
                "mean_dendritic_delta_l2": round(float(np.mean(visit_norms[v])) if visit_norms[v] else 0.0, 5),
                "ablation_prob_drop": round(float(np.mean(ab_prob_drop)), 5),
                "dose_matched_sham_prob_drop": round(float(np.mean(sh_prob_drop)), 5),
                "causal_specificity_ablation_minus_sham": round(
                    float(np.mean(ab_prob_drop) - np.mean(sh_prob_drop)), 5
                ),
                "ablation_rollout_rate": round(float(np.mean(ro_ab_scores)), 5),
                "sham_rollout_rate": round(float(np.mean(ro_sh_scores)), 5),
                "clean_rollout_rate": clean_ro["full_trajectory_correctness"],
                "rollout_drop_on_ablation": round(
                    float(clean_ro["full_trajectory_correctness"] - float(np.mean(ro_ab_scores))), 5
                ),
                "p_value_ablation": bs_ab["p_value"],
            }
        )

    adj_ps = holm_bonferroni(raw_ps)
    for rec, pa in zip(visit_reports, adj_ps):
        rec["p_holm_ablation"] = pa

    # 3. Caterpillar Cross-Visit Dendritic Reuse Test (cache V0/V1 dendritic delta, reuse on V2/V3)
    cache_state: dict[tuple[int, str], torch.Tensor] = {}
    ctr_cat = {"n": 0}

    def _caterpillar_reuse_hook(lname: str, delta: torch.Tensor) -> torch.Tensor:
        idx = ctr_cat["n"]
        cur_v = min(S - 1, idx // calls_per_visit)
        sub_call = (idx % calls_per_visit) // n_wrapped  # which inner pass 0..n_inner
        ctr_cat["n"] += 1
        key = (sub_call, lname)
        if cur_v <= 1:
            cache_state[key] = delta
            return delta
        # Reuse cached V1 dendritic residual on V2..V_{S-1} (Caterpillar hypothesis test)
        return cache_state.get(key, delta)

    for _, dm in dmods:
        dm._delta_intervention_fn = _caterpillar_reuse_hook
    try:
        ctr_cat["n"] = 0
        cat_out = model(x_in, task_ids=t_in)
    finally:
        for _, dm in dmods:
            dm._delta_intervention_fn = None

    cat_probs = F.softmax(
        cat_out.final_logits[:, 0, TOK_ACT_ASSIGN_BASE : TOK_ACT_DECIDE_UNSAT + 1].float(), dim=-1
    )
    cat_p_tgt = cat_probs[torch.arange(len(sub), device=device), tgt_act]
    cat_ro_scores = _rollout_with_visit_intervention(
        model, dmods, ro_subset, device=device, batch_size=batch_size, mode="caterpillar_reuse",
        target_v=2, q_orth=q_orth, calls_per_visit=calls_per_visit, S=S,
    )

    # Identify dominant visit
    peak_visit = max(visit_reports, key=lambda r: r["ablation_prob_drop"])["visit"]
    early_drop = sum(r["ablation_prob_drop"] for r in visit_reports[: S // 2])
    late_drop = sum(r["ablation_prob_drop"] for r in visit_reports[S // 2 :])
    regime_label = (
        "LATE_REFINEMENT_LOCALIZED"
        if late_drop > 1.25 * max(1e-6, early_drop)
        else ("EARLY_ENCODING_LOCALIZED" if early_drop > 1.25 * max(1e-6, late_drop) else "DISTRIBUTED_ACROSS_VISITS")
    )

    return {
        "skipped": False,
        "n_panel": len(sub),
        "n_rollout_subset": len(ro_subset),
        "clean_panel_action_acc": round(clean_acc, 5),
        "clean_rollout_rate": clean_ro["full_trajectory_correctness"],
        "all_dendrites_ablated_prob_drop": round(all_ab_drop, 5),
        "all_dendrites_ablated_rollout_rate": all_ab_ro["full_trajectory_correctness"],
        "inter_visit_dendritic_cosine": inter_visit_cos,
        "per_visit_localization": visit_reports,
        "peak_causal_visit": peak_visit,
        "localization_regime": regime_label,
        "caterpillar_comparison": {
            "caterpillar_pin": "BPD-caterpillar-cache-01 @ 2bf1f2d1",
            "reuse_V1_delta_on_V2_V3_panel_prob_drop": round(float((clean_p_tgt - cat_p_tgt).mean().item()), 5),
            "reuse_V1_delta_on_V2_V3_rollout_rate": round(float(np.mean(cat_ro_scores)), 5),
            "clean_rollout_rate": clean_ro["full_trajectory_correctness"],
            "all_ablated_rollout_rate": all_ab_ro["full_trajectory_correctness"],
            "reuse_recovery_fraction_vs_ablation": round(
                float(
                    (float(np.mean(cat_ro_scores)) - all_ab_ro["full_trajectory_correctness"])
                    / max(1e-6, clean_ro["full_trajectory_correctness"] - all_ab_ro["full_trajectory_correctness"])
                )
                if clean_ro["full_trajectory_correctness"] > all_ab_ro["full_trajectory_correctness"] + 1e-6
                else 0.0,
                4,
            ),
        },
    }


def _rollout_with_visit_intervention(
    model: CompactFaithfulTRM,
    dmods: list[tuple[str, Any]],
    cases: list[EvalPuzzleCase],
    *,
    device: torch.device,
    batch_size: int,
    mode: str,
    target_v: int,
    q_orth: torch.Tensor,
    calls_per_visit: int,
    S: int,
) -> list[int]:
    """Run closed-loop rollout with a per-forward-call reset visit intervention hook."""
    n_wrapped = len(dmods)
    orig_forward = model.forward

    def _wrapped_forward(*args, **kwargs):
        ctr = {"n": 0}
        cache: dict[tuple[int, str], torch.Tensor] = {}

        def _hook(lname: str, delta: torch.Tensor) -> torch.Tensor:
            idx = ctr["n"]
            cur_v = min(S - 1, idx // calls_per_visit)
            sub_call = (idx % calls_per_visit) // n_wrapped
            ctr["n"] += 1
            if mode == "ablate" and cur_v == target_v:
                return torch.zeros_like(delta)
            if mode == "sham" and cur_v == target_v:
                rot = torch.matmul(delta, q_orth.to(dtype=delta.dtype))
                return rot * (delta.norm(dim=-1, keepdim=True) / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            if mode == "caterpillar_reuse":
                key = (sub_call, lname)
                if cur_v <= 1:
                    cache[key] = delta
                    return delta
                return cache.get(key, delta)
            return delta

        for _, dm in dmods:
            dm._delta_intervention_fn = _hook
        try:
            return orig_forward(*args, **kwargs)
        finally:
            for _, dm in dmods:
                dm._delta_intervention_fn = None

    model.forward = _wrapped_forward  # type: ignore[method-assign]
    try:
        ro = evaluate_closed_loop_rollouts_device(model, cases, device=device, batch_size=batch_size)
        return list(ro["per_case_scores"])
    finally:
        model.forward = orig_forward  # type: ignore[method-assign]
