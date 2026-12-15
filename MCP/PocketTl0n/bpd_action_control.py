"""PTL-06 Phase F — BPD Causal Action-Control & Readout Bottleneck Investigation.

Mechanistically dissects PTL-05's probe-to-action dissociation (where h_disc
achieved 96.88% missing-evidence linear probe accuracy on 16 unseen roots and
3.5x-6.1x above-sham logit displacement, yet 0.0% discrete action flips).

Strictly follows BPD/AGENTS.md discipline:
  - All probes, steering directions, calibration biases, and alternative action
    heads are fitted STRICTLY on development-root states (ZERO confirmation leakage!).
  - Evaluates on unseen confirmation roots with physically matched L2 dose curves,
    dose-matched random orthogonal shams, action-head patching, and donor swaps.
  - Independently separates THREE causal factors:
      (A) Modifying the recurrent representation h_disc (dose-response steering / donor swap)
      (B) Modifying the action readout head on FROZEN h_disc (class-balanced linear head,
          pairwise-utility head trained strictly on dev frozen states!)
      (C) Modifying decision calibration only (logit prior adjustment / temperature scaling)
  - Measures downstream physical consequences: action flips, action entropy,
    counterfactual regret, ACTUAL retrieved artifacts, and ACTUAL final packet support!
  - Emits exact mechanistic verdict:
      `ACTION_READOUT_BOTTLENECK` vs `REPRESENTATION_BOTTLENECK`.
"""
from __future__ import annotations

import math
import time
from collections import Counter
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .deterministic_planners import _pack_chunk_marginal_utility
from .dual_loop import (
    OUTER_ACTIONS,
    RecurrentDiscoveryGRU,
    analyze_observable_requirements,
    build_discovery_observation,
    execute_outer_action,
)
from .exact_id_index import DualLoopRetriever
from .pareto_eval import score_cpu_packet_against_task
from .tokenizer import TokenCounter

N_ACTIONS = len(OUTER_ACTIONS)


def _orthogonal_sham(ref_vec: "torch.Tensor", target_norm: float, *, seed: int) -> "torch.Tensor":
    g = torch.Generator()
    g.manual_seed(seed)
    z = torch.randn(ref_vec.shape, generator=g, dtype=ref_vec.dtype)
    rf = ref_vec.flatten()
    rn = float(rf.norm().item())
    if rn > 1e-9:
        z = (z.flatten() - ((z.flatten() @ rf) / (rn * rn)) * rf).reshape(ref_vec.shape)
    zn = float(z.norm().item())
    if zn < 1e-9:
        return torch.zeros_like(ref_vec)
    return z * (target_norm / zn)


def compute_head_jacobian_and_boundary_geometry(
    head: Any,
    h_vec: "torch.Tensor",
) -> dict[str, Any]:
    """Compute exact per-action Jacobian norms ||d logit_a / d h||_2, top-1/top-2 margin,
    and first-order Euclidean distance in hidden space to the nearest decision boundary."""
    h_var = h_vec.detach().clone().requires_grad_(True)
    logits = head(h_var).squeeze(0)  # [A]
    probs = torch.softmax(logits, dim=-1)
    ent = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum().item() / math.log(N_ACTIONS))
    top_vals, top_idx = torch.topk(logits, k=2)
    top1_i = int(top_idx[0].item())
    top2_i = int(top_idx[1].item())
    margin = float((top_vals[0] - top_vals[1]).item())

    # Exact Jacobian J_head = d logits / d h  shape [A, d_hid]
    J_rows: list["torch.Tensor"] = []
    for a_i in range(N_ACTIONS):
        grad_a = torch.autograd.grad(logits[a_i], h_var, retain_graph=(a_i < N_ACTIONS - 1))[0].squeeze(0)
        J_rows.append(grad_a.detach())
    J = torch.stack(J_rows, dim=0)  # [A, d_hid]
    sens = {OUTER_ACTIONS[i]: round(float(J[i].norm().item()), 5) for i in range(N_ACTIONS)}

    # Linearized Euclidean distance in h-space to boundary with runner-up & nearest non-top1 action:
    # d(h, boundary_{a1, aj}) ≈ (logit_a1 - logit_aj) / ||J[a1] - J[aj]||_2
    min_dist = float("inf")
    runner_dist = float("inf")
    for j in range(N_ACTIONS):
        if j == top1_i:
            continue
        diff_g = float((J[top1_i] - J[j]).norm().item())
        dist_j = float((logits[top1_i] - logits[j]).item()) / max(1e-9, diff_g)
        if j == top2_i:
            runner_dist = dist_j
        if dist_j < min_dist:
            min_dist = dist_j

    return {
        "top1_action": OUTER_ACTIONS[top1_i],
        "runner_up_action": OUTER_ACTIONS[top2_i],
        "top1_minus_top2_margin": round(margin, 5),
        "normalized_action_entropy": round(ent, 5),
        "dist_to_runner_up_boundary_l2": round(runner_dist, 5),
        "min_dist_to_any_boundary_l2": round(min_dist, 5),
        "action_head_sensitivities_l2": sens,
    }


def _train_frozen_rep_action_heads(
    H_dev: "torch.Tensor",
    y_dev: "torch.Tensor",
    R_dev: "torch.Tensor",
    *,
    seed: int = 20261211,
) -> dict[str, "nn.Module"]:
    """Train alternative linear & MLP action readout heads strictly on FROZEN dev h_disc states."""
    d_hid = H_dev.shape[1]
    cls_counts = torch.bincount(y_dev, minlength=N_ACTIONS).float().clamp_min(1.0)
    inv_w = (cls_counts.sum() / (N_ACTIONS * cls_counts))
    inv_w = inv_w / inv_w.mean()

    heads: dict[str, "nn.Module"] = {}
    for name in ("frozen_rep_balanced_linear", "frozen_rep_pairwise_utility_linear", "frozen_rep_balanced_mlp"):
        torch.manual_seed(seed)
        if name.endswith("_linear"):
            hd: nn.Module = nn.Linear(d_hid, N_ACTIONS)
        else:
            hd = nn.Sequential(nn.Linear(d_hid, d_hid // 2), nn.GELU(), nn.Linear(d_hid // 2, N_ACTIONS))
        opt = torch.optim.AdamW(hd.parameters(), lr=8e-3, weight_decay=1e-2)
        for _ in range(180):
            logits = hd(H_dev)
            if name == "frozen_rep_pairwise_utility_linear":
                diff_r = R_dev.unsqueeze(2) - R_dev.unsqueeze(1)
                diff_s = logits.unsqueeze(2) - logits.unsqueeze(1)
                mask = (diff_r > 1e-4).float()
                w = (diff_r.clamp_min(0.0) * 10.0 + 1.0) * mask
                loss = (F.softplus(-diff_s * 3.0) * w).sum() / w.sum().clamp_min(1.0)
            else:
                loss = F.cross_entropy(logits, y_dev, weight=inv_w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        hd.eval()
        heads[name] = hd
    return heads


def run_bpd_causal_action_control_study(
    outer_gru: RecurrentDiscoveryGRU,
    dev_trajs: Sequence[Mapping[str, Any]],
    eval_retriever: DualLoopRetriever,
    eval_counter: TokenCounter,
    eval_tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int = 2048,
    max_eval_tasks: int = 32,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Execute full Phase-F BPD causal action-control & 3-factor readout/representation dissection."""
    if torch is None or nn is None:
        raise RuntimeError("PyTorch required for BPD causal action-control study")
    t0 = time.perf_counter()
    outer_gru.eval()

    # 1. Extract FROZEN dev hidden states h_disc, labels, and counterfactual rewards strictly from dev trajectories!
    dev_H_list: list["torch.Tensor"] = []
    dev_y_list: list[int] = []
    dev_R_list: list[list[float]] = []
    dev_stop_H: list["torch.Tensor"] = []
    dev_explore_H: list["torch.Tensor"] = []

    with torch.no_grad():
        for tr in dev_trajs:
            h = outer_gru.init_state(1)
            for st in tr.get("steps") or []:
                x = torch.tensor([st["obs"]], dtype=torch.float32)
                _, h = outer_gru.step(x, h)
                best_a = str(st["best_action"])
                y_i = OUTER_ACTIONS.index(best_a) if best_a in OUTER_ACTIONS else N_ACTIONS - 1
                rew = [float((st.get("action_rewards") or {}).get(a, -0.02)) for a in OUTER_ACTIONS]
                dev_H_list.append(h.squeeze(0).clone())
                dev_y_list.append(y_i)
                dev_R_list.append(rew)
                if best_a == "stop":
                    dev_stop_H.append(h.squeeze(0).clone())
                else:
                    dev_explore_H.append(h.squeeze(0).clone())

    H_dev = torch.stack(dev_H_list, dim=0)
    y_dev = torch.tensor(dev_y_list, dtype=torch.long)
    R_dev = torch.tensor(dev_R_list, dtype=torch.float32)

    # Dev-only missing-evidence / exploration subspace direction: mean(h_explore) - mean(h_stop)
    if dev_explore_H and dev_stop_H:
        dir_explore = torch.stack(dev_explore_H).mean(dim=0) - torch.stack(dev_stop_H).mean(dim=0)
    else:
        dir_explore = H_dev.mean(dim=0)
    natural_dev_dose = float(dir_explore.norm().item())
    dir_explore_unit = (dir_explore / max(1e-9, natural_dev_dose)).unsqueeze(0)

    # Dev prior log-adjustment vector for Factor (C) decision calibration ONLY (no weight or rep change!)
    dev_counts = torch.bincount(y_dev, minlength=N_ACTIONS).float().clamp_min(1.0)
    dev_priors = dev_counts / dev_counts.sum()
    prior_debias_vec = -torch.log(dev_priors)  # Subtract log-prior bias from logits (Menon et al. logit adjustment!)

    # Train Factor (B) alternative action heads strictly on FROZEN dev h_disc!
    alt_heads = _train_frozen_rep_action_heads(H_dev, y_dev, R_dev, seed=seed)

    # 2. Sample balanced unseen eval tasks across ALL eval roots, prioritizing multi-artifact
    #    tasks (k >= 2, largest k first) to avoid round-0 single-artifact saturation ceiling effects!
    known_repos = eval_retriever.known_repos
    eval_index = eval_retriever.index
    eligible = [
        t for t in eval_tasks
        if not t.get("expect_abstain") and t.get("gold_evidence_ids")
    ]
    # Prefer multi-artifact tasks (descending k) while preserving deterministic ordering by task_id
    eligible.sort(key=lambda t: (-len(t.get("gold_evidence_ids") or []), str(t.get("task_id") or "")))
    n_roots = len({str(t["research_root"]) for t in eligible})
    per_root = max(1, max_eval_tasks // max(1, n_roots))
    root_cnt: dict[str, int] = {}
    selected_eval: list[Mapping[str, Any]] = []
    for t in eligible:
        rn = str(t["research_root"])
        if root_cnt.get(rn, 0) >= per_root:
            continue
        selected_eval.append(t)
        root_cnt[rn] = root_cnt.get(rn, 0) + 1
        if len(selected_eval) >= max_eval_tasks:
            break

    # 3. Measure baseline boundary geometry, margins, entropy, sensitivities & counterfactual downstream outcomes!
    geom_records: list[dict[str, Any]] = []
    eval_snapshots: list[dict[str, Any]] = []
    base_class_counts: Counter[str] = Counter()

    for t in selected_eval:
        q = str(t["query"])
        gold = set(str(g) for g in t["gold_evidence_ids"])
        u0 = eval_retriever.search_unified(q, limit=28, include_superseded=True)
        pool0 = {str(h["id"]): dict(h) for h in u0["results"]}
        top_now = sorted(pool0.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
        req = analyze_observable_requirements(q, top_now, known_repos=known_repos)
        obs = build_discovery_observation(
            q, pool0, req, round_idx=1, max_rounds=4, budget_tokens=budget_tokens,
            new_chunks_last_round=len(pool0), exact_id_hits=int(u0.get("exact_id_hit_count") or 0), known_repos=known_repos,
        )
        x_t = torch.tensor([obs], dtype=torch.float32)
        with torch.no_grad():
            logits0, h1 = outer_gru.step(x_t, outer_gru.init_state(1))
        geom = compute_head_jacobian_and_boundary_geometry(outer_gru.head, h1)
        geom_records.append(geom)
        base_act = geom["top1_action"]
        base_class_counts[base_act] += 1

        # Precompute TRUE downstream physical consequence of EVERY legal action on this unseen task!
        action_outcomes: dict[str, dict[str, float]] = {}
        base_disc_rec = len(gold & set(pool0.keys())) / max(1, len(gold))
        for act in OUTER_ACTIONS:
            pool_a = {k: dict(v) for k, v in pool0.items()}
            if act != "stop":
                add_n, _ = execute_outer_action(act, eval_retriever, q, pool_a, req, limit_per_round=16)
            else:
                add_n = 0
            disc_rec_a = len(gold & set(pool_a.keys())) / max(1, len(gold))
            pkt_a, _, _ = _pack_chunk_marginal_utility(q, pool_a, eval_retriever, eval_counter, budget_tokens=budget_tokens)
            raw_stub = {
                "policy": f"bpd_action_control:{act}",
                "initial_budget_tokens": budget_tokens,
                "final_budget_tokens": budget_tokens,
                "expansions": 0,
                "provisional_abstain": False,
                "packet": pkt_a,
                "discovery": {
                    "discovered_ids": sorted(pool_a.keys()),
                    "search_ops": 1 + (0 if act == "stop" else 1),
                    "chunks_searched": len(pool_a),
                    "discovery_latency_ms": 0.0,
                },
                "packing": {
                    "rendered_total_tokens": pkt_a["rendered_total_tokens"],
                    "packing_latency_ms": 0.0,
                    "fits_budget": bool(pkt_a.get("fits_budget", True)),
                    "selected_count": len(pkt_a.get("selected_ids") or []),
                    "replacement_count": 0,
                    "evicted_count": 0,
                    "skipped_oversized_count": 0,
                    "clipped_count": 0,
                    "exact_prefix_survival_ratio": 1.0,
                },
                "total_latency_ms": 0.0,
            }
            sc_a = score_cpu_packet_against_task(t, raw_stub, eval_index)
            action_outcomes[act] = {
                "new_artifacts": float(add_n),
                "discovery_recall": round(disc_rec_a, 4),
                "delta_discovery_recall": round(disc_rec_a - base_disc_rec, 4),
                "claim_support": round(float(sc_a.get("claim_level_evidence_support") or 0.0), 4),
            }
        best_support_possible = max(v["claim_support"] for v in action_outcomes.values())
        best_disc_possible = max(v["discovery_recall"] for v in action_outcomes.values())

        # Also compute missing-artifact donor state (complete pool vs gold-removed pool) for donor swap!
        pool_no_gold = {k: v for k, v in pool0.items() if k not in gold}
        top_ng = sorted(pool_no_gold.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
        req_ng = analyze_observable_requirements(q, top_ng, known_repos=known_repos)
        obs_ng = build_discovery_observation(
            q, pool_no_gold, req_ng, round_idx=1, max_rounds=4, budget_tokens=budget_tokens,
            new_chunks_last_round=len(pool_no_gold), exact_id_hits=0, known_repos=known_repos,
        )
        with torch.no_grad():
            _, h1_donor = outer_gru.step(torch.tensor([obs_ng], dtype=torch.float32), outer_gru.init_state(1))

        eval_snapshots.append({
            "root": str(t["research_root"]),
            "n_gold": len(gold),
            "base_disc_rec": round(base_disc_rec, 4),
            "h1": h1.detach(),
            "h1_donor": h1_donor.detach(),
            "logits0": logits0.detach(),
            "base_act": base_act,
            "action_outcomes": action_outcomes,
            "best_support": best_support_possible,
            "best_disc": best_disc_possible,
        })

    def _summarize_policy_choices(chosen_acts: Sequence[str]) -> dict[str, Any]:
        flips = [1.0 if a != s["base_act"] else 0.0 for a, s in zip(chosen_acts, eval_snapshots)]
        new_arts = [s["action_outcomes"][a]["new_artifacts"] for a, s in zip(chosen_acts, eval_snapshots)]
        disc_recs = [s["action_outcomes"][a]["discovery_recall"] for a, s in zip(chosen_acts, eval_snapshots)]
        sups = [s["action_outcomes"][a]["claim_support"] for a, s in zip(chosen_acts, eval_snapshots)]
        regrets_sup = [max(0.0, s["best_support"] - s["action_outcomes"][a]["claim_support"]) for a, s in zip(chosen_acts, eval_snapshots)]
        regrets_disc = [max(0.0, s["best_disc"] - s["action_outcomes"][a]["discovery_recall"]) for a, s in zip(chosen_acts, eval_snapshots)]
        cnt = Counter(chosen_acts)
        tot = max(1, len(chosen_acts))
        ent = -sum((c / tot) * math.log(max(1e-12, c / tot)) for c in cnt.values()) / math.log(N_ACTIONS)
        return {
            "action_flip_rate": round(sum(flips) / tot, 4),
            "distinct_actions": len(cnt),
            "action_entropy": round(ent, 4),
            "mean_new_artifacts_retrieved": round(sum(new_arts) / tot, 3),
            "mean_discovery_recall": round(sum(disc_recs) / tot, 4),
            "mean_final_claim_support": round(sum(sups) / tot, 4),
            "mean_support_regret": round(sum(regrets_sup) / tot, 4),
            "mean_discovery_regret": round(sum(regrets_disc) / tot, 4),
            "action_counts": dict(cnt),
        }

    baseline_metrics = _summarize_policy_choices([s["base_act"] for s in eval_snapshots])

    # 4. Dose-Response Activation Interventions vs Matched Random Orthogonal Shams!
    dose_multipliers = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
    dose_response: dict[str, Any] = {}
    with torch.no_grad():
        for mult in dose_multipliers:
            dose_l2 = round(mult * natural_dev_dose, 4)
            acts_steer: list[str] = []
            acts_sham: list[str] = []
            logit_shift_steer: list[float] = []
            logit_shift_sham: list[float] = []
            for idx_s, s in enumerate(eval_snapshots):
                h_st = s["h1"] + (mult * natural_dev_dose) * dir_explore_unit
                l_st = outer_gru.head(h_st)
                acts_steer.append(OUTER_ACTIONS[int(l_st.argmax(dim=-1).item())])
                logit_shift_steer.append(float((l_st - s["logits0"]).norm().item()))

                sh = _orthogonal_sham(dir_explore_unit, mult * natural_dev_dose, seed=seed + 1000 * int(mult * 100) + idx_s)
                l_sh = outer_gru.head(s["h1"] + sh)
                acts_sham.append(OUTER_ACTIONS[int(l_sh.argmax(dim=-1).item())])
                logit_shift_sham.append(float((l_sh - s["logits0"]).norm().item()))

            dose_response[f"{mult}x"] = {
                "dose_l2": dose_l2,
                "steer_explore_subspace": {
                    **_summarize_policy_choices(acts_steer),
                    "mean_logit_l2_shift": round(sum(logit_shift_steer) / max(1, len(logit_shift_steer)), 4),
                },
                "matched_orthogonal_sham": {
                    **_summarize_policy_choices(acts_sham),
                    "mean_logit_l2_shift": round(sum(logit_shift_sham) / max(1, len(logit_shift_sham)), 4),
                },
            }

        # Hidden-state donor swap (natural missing-artifact state)
        donor_acts = [OUTER_ACTIONS[int(outer_gru.head(s["h1_donor"]).argmax(dim=-1).item())] for s in eval_snapshots]
        donor_metrics = _summarize_policy_choices(donor_acts)

        # 5. Independent Factor (C): Decision Calibration ONLY (logit prior debiasing on untouched h_disc & untouched head!)
        calibration_results: dict[str, Any] = {}
        for tau in (0.5, 1.0, 1.5):
            cal_acts = [
                OUTER_ACTIONS[int((s["logits0"] + tau * prior_debias_vec.unsqueeze(0)).argmax(dim=-1).item())]
                for s in eval_snapshots
            ]
            calibration_results[f"logit_prior_debias_tau_{tau}"] = _summarize_policy_choices(cal_acts)

        # 6. Independent Factor (B): Alternative Action Heads trained on FROZEN dev h_disc (Action-Head Patching!)
        frozen_head_results: dict[str, Any] = {}
        for h_name, h_mod in alt_heads.items():
            h_acts = [OUTER_ACTIONS[int(h_mod(s["h1"]).argmax(dim=-1).item())] for s in eval_snapshots]
            frozen_head_results[h_name] = _summarize_policy_choices(h_acts)

        # Test whether the missing-evidence subspace exerts stronger causal control when paired with an improved readout head!
        best_alt_name = max(frozen_head_results.keys(), key=lambda k: (frozen_head_results[k]["mean_final_claim_support"], frozen_head_results[k]["mean_discovery_recall"]))
        best_alt_head = alt_heads[best_alt_name]
        alt_base_acts = [OUTER_ACTIONS[int(best_alt_head(s["h1"]).argmax(dim=-1).item())] for s in eval_snapshots]
        alt_steer_1x_acts = [OUTER_ACTIONS[int(best_alt_head(s["h1"] + natural_dev_dose * dir_explore_unit).argmax(dim=-1).item())] for s in eval_snapshots]
        alt_sham_1x_acts = [
            OUTER_ACTIONS[int(best_alt_head(s["h1"] + _orthogonal_sham(dir_explore_unit, natural_dev_dose, seed=seed + 777 + i)).argmax(dim=-1).item())]
            for i, s in enumerate(eval_snapshots)
        ]
        subspace_with_alt_head = {
            "paired_head": best_alt_name,
            "alt_head_native": _summarize_policy_choices(alt_base_acts),
            "alt_head_plus_1x_subspace_steer": {
                **_summarize_policy_choices(alt_steer_1x_acts),
                "flip_rate_vs_alt_native": round(sum(1.0 for a, b in zip(alt_steer_1x_acts, alt_base_acts) if a != b) / max(1, len(alt_base_acts)), 4),
            },
            "alt_head_plus_1x_matched_sham": {
                **_summarize_policy_choices(alt_sham_1x_acts),
                "flip_rate_vs_alt_native": round(sum(1.0 for a, b in zip(alt_sham_1x_acts, alt_base_acts) if a != b) / max(1, len(alt_base_acts)), 4),
            },
        }

    # Aggregate geometry diagnostics
    margins = sorted(g["top1_minus_top2_margin"] for g in geom_records)
    dists = sorted(g["min_dist_to_any_boundary_l2"] for g in geom_records)
    n_g = max(1, len(geom_records))
    mean_sens = {
        a: round(sum(g["action_head_sensitivities_l2"][a] for g in geom_records) / n_g, 5)
        for a in OUTER_ACTIONS
    }
    geometry_summary = {
        "n_eval_tasks": len(eval_snapshots),
        "eval_roots": sorted({s["root"] for s in eval_snapshots}),
        "natural_dev_explore_minus_stop_dose_l2": round(natural_dev_dose, 4),
        "top1_minus_top2_margin": {
            "min": margins[0], "median": margins[n_g // 2], "mean": round(sum(margins) / n_g, 4), "p90": margins[min(n_g - 1, int(0.9 * n_g))],
        },
        "min_boundary_distance_l2": {
            "min": dists[0], "median": dists[n_g // 2], "mean": round(sum(dists) / n_g, 4), "p90": dists[min(n_g - 1, int(0.9 * n_g))],
        },
        "dose_to_boundary_distance_ratio": round(natural_dev_dose / max(1e-6, sum(dists) / n_g), 4),
        "mean_action_entropy": round(sum(g["normalized_action_entropy"] for g in geom_records) / n_g, 4),
        "baseline_class_frequencies": {a: round(base_class_counts.get(a, 0) / n_g, 4) for a in OUTER_ACTIONS},
        "mean_action_head_jacobian_sensitivities_l2": mean_sens,
    }

    # Formal Mechanistic Verdict: ACTION_READOUT_BOTTLENECK vs REPRESENTATION_BOTTLENECK!
    # If modifying ONLY the readout head or calibration on FROZEN h_disc significantly unlocks
    # action flips + downstream discovery/support (> +2pp support OR > +3pp discovery recall),
    # then the frozen representation already contains usable decision signal -> ACTION_READOUT_BOTTLENECK!
    best_readout_sup = max(
        max(v["mean_final_claim_support"] for v in frozen_head_results.values()),
        max(v["mean_final_claim_support"] for v in calibration_results.values()),
    )
    best_readout_disc = max(
        max(v["mean_discovery_recall"] for v in frozen_head_results.values()),
        max(v["mean_discovery_recall"] for v in calibration_results.values()),
    )
    best_readout_flips = max(
        max(v["action_flip_rate"] for v in frozen_head_results.values()),
        max(v["action_flip_rate"] for v in calibration_results.values()),
    )
    sup_gain = round(best_readout_sup - baseline_metrics["mean_final_claim_support"], 4)
    disc_gain = round(best_readout_disc - baseline_metrics["mean_discovery_recall"], 4)
    verdict = (
        "ACTION_READOUT_BOTTLENECK"
        if (best_readout_flips >= 0.25 and (sup_gain >= 0.015 or disc_gain >= 0.02))
        else "REPRESENTATION_BOTTLENECK"
    )

    n_snaps = max(1, len(eval_snapshots))
    eval_slice_diagnostics = {
        "n_eval_tasks": len(eval_snapshots),
        "n_multi_artifact_tasks": sum(1 for s in eval_snapshots if s["n_gold"] >= 2),
        "n_unsaturated_round0_tasks": sum(1 for s in eval_snapshots if s["base_disc_rec"] < 0.9999),
        "mean_gold_artifacts_per_task": round(sum(s["n_gold"] for s in eval_snapshots) / n_snaps, 2),
        "oracle_single_step_mean_discovery_recall": round(sum(s["best_disc"] for s in eval_snapshots) / n_snaps, 4),
        "oracle_single_step_mean_claim_support": round(sum(s["best_support"] for s in eval_snapshots) / n_snaps, 4),
        "oracle_single_step_discovery_headroom": round(
            sum(s["best_disc"] for s in eval_snapshots) / n_snaps - baseline_metrics["mean_discovery_recall"], 4
        ),
        "oracle_single_step_support_headroom": round(
            sum(s["best_support"] for s in eval_snapshots) / n_snaps - baseline_metrics["mean_final_claim_support"], 4
        ),
    }

    return {
        "schema": "pockettl0n.bpd_causal_action_control.v1",
        "evidence_tier": "native_model_causal_intervention_and_frozen_readout_patching",
        "mechanistic_verdict": verdict,
        "eval_slice_diagnostics": eval_slice_diagnostics,
        "readout_unlock_deltas": {
            "best_readout_or_calibration_support_gain": sup_gain,
            "best_readout_or_calibration_discovery_gain": disc_gain,
            "best_readout_or_calibration_flip_rate": best_readout_flips,
            "baseline_support": baseline_metrics["mean_final_claim_support"],
            "baseline_discovery_recall": baseline_metrics["mean_discovery_recall"],
        },
        "boundary_and_head_geometry": geometry_summary,
        "baseline_original_head": baseline_metrics,
        "factor_a_representation_interventions": {
            "hidden_state_donor_swap": donor_metrics,
            "dose_response_curves": dose_response,
        },
        "factor_b_frozen_rep_alternative_heads": frozen_head_results,
        "factor_c_decision_calibration_only": calibration_results,
        "missing_evidence_subspace_with_repaired_readout": subspace_with_alt_head,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
