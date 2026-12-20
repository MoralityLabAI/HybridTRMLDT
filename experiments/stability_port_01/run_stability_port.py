"""3-seed matched-parameter & matched-measured-time recurrence stability port benchmark.

Evaluates Arm 4B's recurrence stability package (4-RMSNorm Sandwich + identity-centered
ContractiveAdapter ||W_s||_2 <= 0.92 + RMS-normalized input anchor) across both
HybridTRMLDT recurrent targets on CPU:
  - Benchmark A: RuleLoop Horn derivation depth extrapolation (K = 4 -> 24) +
                 reversible skill-adapter RADIUS=0.05 perturbation stability.
  - Benchmark B: trm_skill_gym core extrapolation (trm vs trm_stab across visits
                 V = 2 -> 24) on deduction, retrieval, repair, and repair+RLT.

Usage:
    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python experiments/stability_port_01/run_stability_port.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_gym.loop_gym import horn, model as lm
from research_gym.skill_infusion import probe, skill as skill_inf
from research_gym.trm_skill_gym import dsl, modules as M, tasks as T, train as TR

OUT_DIR = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)

# Benchmark A settings (RuleLoop Horn Derivation)
RL_WIDTH = 48
RL_TRAIN_N = 1536
RL_EVAL_N = 256
RL_STEPS = 400
RL_BATCH = 32
RL_LR = 3e-3
RL_WD = 0.05
RL_K_TRAIN = 6
RL_K_EVAL = (4, 6, 8, 12, 16, 24)
RL_PERT_DIRS = 5
RL_MODELS = (
    ("RuleLoop_rlt_Base", False, "rlt", False),
    ("RuleLoop_rlt_Stab", False, "rlt", True),
    ("RuleLoop_direct_Base", False, "direct", False),
    ("RuleLoop_direct_Stab", False, "direct", True),
)

# Benchmark B settings (trm_skill_gym)
TRM_HIDDEN = 32
TRM_TRAIN_N = 2048
TRM_EVAL_N = 256
TRM_STEPS = 250
TRM_VISITS_TRAIN = 4
TRM_CYCLES_TRAIN = 2
TRM_GRAD_CYCLES = 2
TRM_LATENT_STEPS = 2
TRM_LR = 3e-3
TRM_WD = 0.05
TRM_V_EVAL = (2, 4, 8, 16, 24)
TRM_TASKS = (
    ("deduction", "deduction", "direct"),
    ("retrieval", "retrieval", "direct"),
    ("repair", "repair", "direct"),
    ("repair_rlt", "repair", "rlt"),
)


def _mean_std(vals: list[float]) -> dict[str, float]:
    m = float(statistics.fmean(vals))
    sd = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "std": round(sd, 6)}


def _interp_frontier(times: list[float], ys: list[float], target_t: float) -> float:
    """Piecewise-linear interpolation on monotonic measured time-vs-accuracy frontier (clamped at ends)."""
    pairs = sorted(zip(times, ys), key=lambda p: p[0])
    xs = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    if target_t <= xs[0]:
        return float(vs[0])
    if target_t >= xs[-1]:
        return float(vs[-1])
    for i in range(len(xs) - 1):
        if xs[i] <= target_t <= xs[i + 1]:
            span = xs[i + 1] - xs[i]
            if span <= 1e-12:
                return float(max(vs[i], vs[i + 1]))
            frac = (target_t - xs[i]) / span
            return float(vs[i] + frac * (vs[i + 1] - vs[i]))
    return float(vs[-1])


# ===========================================================================
# Benchmark A: RuleLoop Horn Derivation Extrapolation & Perturbation Stability
# ===========================================================================


def build_horn_splits() -> dict[str, list[horn.Graph]]:
    seen: set[str] = set()
    splits: dict[str, list[horn.Graph]] = {}
    spec = (
        ("train", RL_TRAIN_N, (3, 4, 5)),
        ("id_d4", RL_EVAL_N, (4,)),
        ("ood_d7", RL_EVAL_N, (7,)),
        ("ood_d10", RL_EVAL_N, (10,)),
    )
    for name, count, depths in spec:
        rows: list[horn.Graph] = []
        for i in range(count):
            depth = depths[i % len(depths)]
            for retry in range(1000):
                root = f"stability_port_01/{name}/{i}/{retry}"
                g = horn.generate(root, depth)
                sig = horn.signature(g)
                if sig not in seen:
                    seen.add(sig)
                    rows.append(g)
                    break
            else:
                raise RuntimeError(f"failed to generate unique Horn graph for {name}/{i}")
        splits[name] = rows
    return splits


def train_ruleloop(
    molt: bool,
    feedback: str,
    stabilized: bool,
    seed: int,
    pub: lm.Inputs,
    tgt: torch.Tensor,
) -> tuple[lm.RuleLoop, dict[str, Any]]:
    torch.manual_seed(seed)
    net = lm.RuleLoop(RL_WIDTH, molt, feedback, stabilized=stabilized, max_ws_sigma=0.92, exec_depth=12)
    opt = torch.optim.AdamW(net.parameters(), lr=RL_LR, weight_decay=RL_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RL_STEPS, eta_min=RL_LR * 0.1)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    losses: list[float] = []
    for _ in range(RL_STEPS):
        ids = torch.randint(len(tgt), (RL_BATCH,), generator=gen)
        inp = lm.Inputs(*(field[ids] for field in pub))
        opt.zero_grad(set_to_none=True)
        val = lm.loss(net(inp, RL_K_TRAIN), tgt[ids])
        val.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if stabilized:
            net.enforce_stability(0.92)
        sched.step()
        losses.append(float(val.detach().item()))
    train_s = time.perf_counter() - t0
    net.eval()
    return net, {
        "params": net.count_params(),
        "train_seconds": round(train_s, 3),
        "final_loss": round(sum(losses[-20:]) / 20.0, 5),
        "spectral_audit": net.spectral_audit(),
    }


@torch.no_grad()
def eval_ruleloop_split(
    net: lm.RuleLoop,
    graphs: list[horn.Graph],
    encoded: lm.Inputs,
    target: torch.Tensor,
    depth: int,
    K: int,
) -> tuple[dict[str, Any], torch.Tensor, dict[str, list[float]]]:
    logits_all, trace = net(encoded, K, return_trace=True)
    logits = logits_all[-1]
    mask = target >= 0
    rule_acc = float(((logits[mask] > 0).float() == target[mask]).float().mean().item())
    costs = (-F.logsigmoid(logits)).clamp_min(0).tolist()
    cap_std = 2 * depth + 1
    cap_wide = 6 * depth
    solved = solved_wide = first_ok = 0
    expansions = 0
    for g, row in zip(graphs, costs):
        c = row[: len(g.rules)]
        active = frozenset(range(len(c)))
        path, spent = horn.search(g, c, active, cap_std)
        solved += int(bool(path))
        expansions += spent
        path_w, _ = horn.search(g, c, active, cap_wide)
        solved_wide += int(bool(path_w))
        choice = min(g.producers()[g.goal], key=c.__getitem__)
        first_ok += int(math.isfinite(horn.teacher(g)[choice]))
    n = len(graphs)
    metrics = {
        "proof_completion": solved / n,
        "proof_completion_wide": solved_wide / n,
        "first_choice_acc": first_ok / n,
        "rule_acc": rule_acc,
        "mean_expansions": expansions / n,
        "state_norm": trace["state_norms"][-1],
        "pre_post_norm": trace["pre_post_norms"][-1],
    }
    return metrics, logits, trace


@torch.no_grad()
def eval_ruleloop_perturbation(
    net: lm.RuleLoop,
    graphs: list[horn.Graph],
    encoded: lm.Inputs,
    target: torch.Tensor,
    depth: int,
    base_logits_by_k: dict[int, torch.Tensor],
    base_proof_by_k: dict[int, float],
    base_hnorm_by_k: dict[int, float],
    seed: int,
) -> dict[str, dict[str, float]]:
    """Apply RADIUS=0.05 rank-4 out.weight perturbations in probe.basis(net) coordinates."""
    v_basis = probe.basis(net)
    w_norm = net.out.weight.norm()
    mask = target >= 0
    cap_std = 2 * depth + 1
    root_indices = [g.producers()[g.goal] for g in graphs]

    per_k: dict[int, dict[str, list[float]]] = {
        K: {"mean_abs_logit_drift": [], "p95_abs_logit_drift": [], "root_flip_rate": [], "proof_delta": [], "hnorm_drift": []}
        for K in RL_K_EVAL
    }
    gen = torch.Generator().manual_seed(seed * 1009 + depth * 31)
    for _ in range(RL_PERT_DIRS):
        a_rand = torch.randn(net.width, 4, generator=gen)
        delta = a_rand @ v_basis
        # Exact RADIUS=0.05 norm scaling (with tiny eps margin under skill.apply check)
        scale = float((probe.RADIUS * (1.0 - 1e-6)) * w_norm / delta.norm().clamp_min(1e-12))
        a_scaled = a_rand * scale
        pert_net = skill_inf.apply(net, a_scaled)
        for K in RL_K_EVAL:
            logits_all, trace = pert_net(encoded, K, return_trace=True)
            pl = logits_all[-1]
            diff = (pl - base_logits_by_k[K]).abs()[mask]
            per_k[K]["mean_abs_logit_drift"].append(float(diff.mean().item()))
            per_k[K]["p95_abs_logit_drift"].append(float(torch.quantile(diff.float(), 0.95).item()))
            per_k[K]["hnorm_drift"].append(abs(float(trace["pre_post_norms"][-1]) - base_hnorm_by_k[K]))

            base_costs = (-F.logsigmoid(base_logits_by_k[K])).clamp_min(0).tolist()
            pert_costs = (-F.logsigmoid(pl)).clamp_min(0).tolist()
            flips = 0
            solved = 0
            for idx_g, (g, bc, pc) in enumerate(zip(graphs, base_costs, pert_costs)):
                r_ids = root_indices[idx_g]
                if min(r_ids, key=bc.__getitem__) != min(r_ids, key=pc.__getitem__):
                    flips += 1
                c = pc[: len(g.rules)]
                path, _ = horn.search(g, c, frozenset(range(len(c))), cap_std)
                solved += int(bool(path))
            per_k[K]["root_flip_rate"].append(flips / len(graphs))
            per_k[K]["proof_delta"].append(solved / len(graphs) - base_proof_by_k[K])

    return {
        str(K): {k: float(statistics.fmean(v)) for k, v in d.items()}
        for K, d in per_k.items()
    }


@torch.no_grad()
def calibrate_ruleloop_latency(
    models_by_name: dict[str, lm.RuleLoop],
    encoded_batch: lm.Inputs,
    batch_size: int,
    warmup: int = 2,
    rounds: int = 9,
) -> dict[str, dict[str, float]]:
    """Interleaved round-robin wall-clock CPU latency calibration (median ms/graph)."""
    names = list(models_by_name.keys())
    for _ in range(warmup):
        for name in names:
            for K in RL_K_EVAL:
                models_by_name[name](encoded_batch, K)

    samples: dict[str, dict[int, list[float]]] = {n: {K: [] for K in RL_K_EVAL} for n in names}
    for rnd in range(rounds):
        order = names[rnd % len(names) :] + names[: rnd % len(names)]
        for name in order:
            net = models_by_name[name]
            for K in RL_K_EVAL:
                t0 = time.perf_counter()
                net(encoded_batch, K)
                ms_per_graph = (time.perf_counter() - t0) * 1000.0 / batch_size
                samples[name][K].append(ms_per_graph)

    return {
        name: {str(K): round(float(statistics.median(samples[name][K])), 4) for K in RL_K_EVAL}
        for name in names
    }


def run_benchmark_a() -> dict[str, Any]:
    print("=== Benchmark A: RuleLoop Horn Derivation Extrapolation (3 seeds) ===", flush=True)
    splits = build_horn_splits()
    pub_tr, tgt_tr = lm.encode(splits["train"]), lm.labels(splits["train"])
    eval_splits = {
        "id_d4": (splits["id_d4"], lm.encode(splits["id_d4"]), lm.labels(splits["id_d4"]), 4),
        "ood_d7": (splits["ood_d7"], lm.encode(splits["ood_d7"]), lm.labels(splits["ood_d7"]), 7),
        "ood_d10": (splits["ood_d10"], lm.encode(splits["ood_d10"]), lm.labels(splits["ood_d10"]), 10),
    }

    per_seed: dict[str, dict[str, Any]] = {name: {} for name, *_ in RL_MODELS}
    latency_models: dict[str, lm.RuleLoop] = {}
    params_by_model: dict[str, int] = {}

    for seed in SEEDS:
        for name, molt, fb, stab in RL_MODELS:
            net, tinfo = train_ruleloop(molt, fb, stab, seed, pub_tr, tgt_tr)
            params_by_model[name] = tinfo["params"]
            if seed == SEEDS[0]:
                latency_models[name] = net

            split_out: dict[str, Any] = {}
            pert_out: dict[str, Any] = {}
            norm_traj_d10: dict[str, list[float]] = {}
            for sname, (gs, enc, tgt, depth) in eval_splits.items():
                by_k: dict[str, Any] = {}
                logits_k: dict[int, torch.Tensor] = {}
                proof_k: dict[int, float] = {}
                hnorm_k: dict[int, float] = {}
                for K in RL_K_EVAL:
                    metrics, lg, trace = eval_ruleloop_split(net, gs, enc, tgt, depth, K)
                    by_k[str(K)] = metrics
                    logits_k[K] = lg
                    proof_k[K] = metrics["proof_completion"]
                    hnorm_k[K] = metrics["pre_post_norm"]
                    if sname == "ood_d10" and K == max(RL_K_EVAL):
                        norm_traj_d10 = {
                            "state_norms": [round(v, 4) for v in trace["state_norms"]],
                            "pre_post_norms": [round(v, 4) for v in trace["pre_post_norms"]],
                        }
                split_out[sname] = by_k
                if sname in ("ood_d7", "ood_d10"):
                    pert_out[sname] = eval_ruleloop_perturbation(
                        net, gs, enc, tgt, depth, logits_k, proof_k, hnorm_k, seed
                    )

            per_seed[name][str(seed)] = {
                "train": tinfo,
                "splits": split_out,
                "perturbation": pert_out,
                "norm_trajectory_d10_K24": norm_traj_d10,
            }
            d7_24 = split_out["ood_d7"]["24"]["proof_completion"] * 100
            d10_24 = split_out["ood_d10"]["24"]["proof_completion"] * 100
            p10_12 = pert_out["ood_d10"]["12"]["mean_abs_logit_drift"]
            h24 = split_out["ood_d10"]["24"]["pre_post_norm"]
            print(
                f"  [A] seed={seed} {name:20s} | loss={tinfo['final_loss']:.4f} "
                f"d7@24={d7_24:5.1f}% d10@24={d10_24:5.1f}% ||h||@24={h24:5.2f} pert12={p10_12:.4f} ({tinfo['train_seconds']:.1f}s)",
                flush=True,
            )

    # Interleaved wall-clock latency calibration (64 graphs on d7 and d10)
    print("  [A] Calibrating interleaved CPU wall-clock latency (9 rounds)...", flush=True)
    lat_d7 = calibrate_ruleloop_latency(latency_models, lm.encode(splits["ood_d7"][:64]), 64)
    lat_d10 = calibrate_ruleloop_latency(latency_models, lm.encode(splits["ood_d10"][:64]), 64)

    # Aggregate 3-seed means & stds
    agg: dict[str, Any] = {}
    for name, *_ in RL_MODELS:
        agg_splits: dict[str, Any] = {}
        for sname in ("id_d4", "ood_d7", "ood_d10"):
            agg_splits[sname] = {}
            for K in RL_K_EVAL:
                ks = str(K)
                agg_splits[sname][ks] = {
                    m: _mean_std([per_seed[name][str(s)]["splits"][sname][ks][m] for s in SEEDS])
                    for m in (
                        "proof_completion",
                        "proof_completion_wide",
                        "first_choice_acc",
                        "rule_acc",
                        "mean_expansions",
                        "state_norm",
                        "pre_post_norm",
                    )
                }
        agg_pert: dict[str, Any] = {}
        for sname in ("ood_d7", "ood_d10"):
            agg_pert[sname] = {}
            for K in RL_K_EVAL:
                ks = str(K)
                agg_pert[sname][ks] = {
                    m: _mean_std([per_seed[name][str(s)]["perturbation"][sname][ks][m] for s in SEEDS])
                    for m in ("mean_abs_logit_drift", "p95_abs_logit_drift", "root_flip_rate", "proof_delta", "hnorm_drift")
                }

        traj_s = np.mean([per_seed[name][str(s)]["norm_trajectory_d10_K24"]["state_norms"] for s in SEEDS], axis=0)
        traj_h = np.mean([per_seed[name][str(s)]["norm_trajectory_d10_K24"]["pre_post_norms"] for s in SEEDS], axis=0)
        audits = [per_seed[name][str(s)]["train"]["spectral_audit"] for s in SEEDS]
        ws_vals = [a["ws_sigma1"] for a in audits if a["ws_sigma1"] is not None]
        sv_vals = [a["ws_sv_gt1"] for a in audits if a["ws_sv_gt1"] is not None]
        agg[name] = {
            "params": params_by_model[name],
            "ws_sigma1_max": round(max(ws_vals), 6) if ws_vals else None,
            "ws_sv_gt1_total": sum(sv_vals) if sv_vals else None,
            "splits": agg_splits,
            "perturbation": agg_pert,
            "norm_trajectory_d10_K24_mean": {
                "state_norms": [round(float(v), 4) for v in traj_s],
                "pre_post_norms": [round(float(v), 4) for v in traj_h],
            },
        }

    # Matched measured wall-clock time scoreboards (anchored to RuleLoop_rlt_Stab K=6, 12, 24 on d10 & d7)
    matched_time: dict[str, Any] = {}
    for sname, lat_map in (("ood_d7", lat_d7), ("ood_d10", lat_d10)):
        anchor_budgets = {f"t_K{K}": lat_map["RuleLoop_rlt_Stab"][str(K)] for K in (6, 12, 24)}
        rows: dict[str, Any] = {}
        for label, t_budget in anchor_budgets.items():
            rows[label] = {"budget_ms_per_graph": t_budget, "models": {}}
            for name, *_ in RL_MODELS:
                ts = [lat_map[name][str(K)] for K in RL_K_EVAL]
                seed_proofs = [
                    _interp_frontier(
                        ts,
                        [per_seed[name][str(s)]["splits"][sname][str(K)]["proof_completion"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                seed_first = [
                    _interp_frontier(
                        ts,
                        [per_seed[name][str(s)]["splits"][sname][str(K)]["first_choice_acc"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                seed_racc = [
                    _interp_frontier(
                        ts,
                        [per_seed[name][str(s)]["splits"][sname][str(K)]["rule_acc"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                rows[label]["models"][name] = {
                    "proof_completion": _mean_std(seed_proofs),
                    "first_choice_acc": _mean_std(seed_first),
                    "rule_acc": _mean_std(seed_racc),
                }
        matched_time[sname] = rows

    p_min = min(params_by_model.values())
    p_max = max(params_by_model.values())
    return {
        "config": {
            "width": RL_WIDTH,
            "k_train": RL_K_TRAIN,
            "k_eval": list(RL_K_EVAL),
            "steps": RL_STEPS,
            "batch": RL_BATCH,
            "lr": RL_LR,
            "weight_decay": RL_WD,
            "train_n": RL_TRAIN_N,
            "eval_n_per_split": RL_EVAL_N,
            "perturbation_radius": probe.RADIUS,
            "perturbation_dirs": RL_PERT_DIRS,
            "param_spread_pct": round(100.0 * (p_max - p_min) / p_min, 4),
        },
        "latency_ms_per_graph": {"ood_d7": lat_d7, "ood_d10": lat_d10},
        "matched_time": matched_time,
        "aggregate": agg,
        "per_seed": per_seed,
    }


# ===========================================================================
# Benchmark B: trm_skill_gym Core Extrapolation (trm vs trm_stab)
# ===========================================================================


@torch.no_grad()
def calibrate_trm_latency(
    models_by_core: dict[str, tuple[M.SkillModule, dict[str, Any]]],
    skill: str,
    batch: dict[str, torch.Tensor],
    warmup: int = 2,
    rounds: int = 9,
) -> dict[str, dict[str, float]]:
    """Interleaved round-robin CPU latency calibration (median ms/task)."""
    cores = list(models_by_core.keys())
    n_tasks = int(batch["cand"].shape[0])
    for _ in range(warmup):
        for core in cores:
            mod, cfg = models_by_core[core]
            for V in TRM_V_EVAL:
                M.episode(mod, skill, batch, cfg, visits=V)

    samples: dict[str, dict[int, list[float]]] = {c: {V: [] for V in TRM_V_EVAL} for c in cores}
    for rnd in range(rounds):
        order = cores[rnd % len(cores) :] + cores[: rnd % len(cores)]
        for core in order:
            mod, cfg = models_by_core[core]
            for V in TRM_V_EVAL:
                t0 = time.perf_counter()
                M.episode(mod, skill, batch, cfg, visits=V)
                samples[core][V].append((time.perf_counter() - t0) * 1000.0 / n_tasks)

    return {
        core: {str(V): round(float(statistics.median(samples[core][V])), 4) for V in TRM_V_EVAL}
        for core in cores
    }


def run_benchmark_b() -> dict[str, Any]:
    print("=== Benchmark B: trm_skill_gym Core Extrapolation (3 seeds) ===", flush=True)
    tasks_out: dict[str, Any] = {}
    params_by_core: dict[str, int] = {}

    for task_label, skill, feedback in TRM_TASKS:
        print(f"  [B] Task={task_label} (skill={skill}, feedback={feedback})", flush=True)
        pool_train = T.make_batch(skill, T.FAMILIES[skill]["dev"], "train", 0, TRM_TRAIN_N)
        pool_dev = T.make_batch(skill, T.FAMILIES[skill]["dev"], "frozen_eval", 0, TRM_EVAL_N)
        pool_ood = T.make_batch(skill, T.FAMILIES[skill]["withheld"], "frozen_eval", 50_000, TRM_EVAL_N)

        per_seed: dict[str, dict[str, Any]] = {"trm": {}, "trm_stab": {}}
        latency_models: dict[str, tuple[M.SkillModule, dict[str, Any]]] = {}

        for seed in SEEDS:
            for core in ("trm", "trm_stab"):
                cfg = dsl.validate(
                    {
                        "core": core,
                        "hidden": TRM_HIDDEN,
                        "visits": TRM_VISITS_TRAIN,
                        "cycles": TRM_CYCLES_TRAIN,
                        "grad_cycles": TRM_GRAD_CYCLES,
                        "latent_steps": TRM_LATENT_STEPS,
                        "feedback": feedback,
                        "lr": TRM_LR,
                        "weight_decay": TRM_WD,
                        "supervision": "deep",
                        "verifier_visits": 1,
                    }
                )
                mod, tinfo = TR.train_module(skill, cfg, TRM_STEPS, seed, pool_train)
                mod.eval()
                params_by_core[core] = mod.n_params()
                if seed == SEEDS[0]:
                    latency_models[core] = (mod, cfg)

                splits_eval: dict[str, Any] = {}
                full_traj_ood: dict[str, list[float]] = {}
                with torch.no_grad():
                    for sp_name, pool in (("frozen_dev", pool_dev), ("frozen_withheld", pool_ood)):
                        by_v: dict[str, Any] = {}
                        for V in TRM_V_EVAL:
                            ep = M.episode(mod, skill, pool, cfg, visits=V, return_trace=True)
                            ok = T.verify(skill, pool, ep["pred"][-1])[0].float().mean().item()
                            by_v[str(V)] = {
                                "exact": float(ep["exact"][-1].mean().item()),
                                "repair_success": float(ok),
                                "y_norm": float(ep["state_norms"][-1]),
                                "z_norm": float(ep["latent_norms"][-1]),
                            }
                            if sp_name == "frozen_withheld" and V == max(TRM_V_EVAL):
                                full_traj_ood = {
                                    "exact_by_visit": [round(float(e.mean().item()), 5) for e in ep["exact"]],
                                    "y_norms": [round(float(v), 4) for v in ep["state_norms"]],
                                    "z_norms": [round(float(v), 4) for v in ep["latent_norms"]],
                                }
                        splits_eval[sp_name] = by_v

                audit = mod.spectral_audit()
                per_seed[core][str(seed)] = {
                    "params": mod.n_params(),
                    "train": {
                        "steps": tinfo["steps"],
                        "train_seconds": round(float(tinfo["train_seconds"]), 3),
                        "final_loss": round(float(tinfo["final_loss"]), 5),
                    },
                    "spectral_audit": {
                        "has_adapter": audit["has_adapter"],
                        "ws_sigma1": audit["ws_sigma1"],
                        "ws_sv_gt1": audit["ws_sv_gt1"],
                    },
                    "splits": splits_eval,
                    "trajectory_ood_V24": full_traj_ood,
                }
                v4 = splits_eval["frozen_withheld"]["4"]["exact"] * 100
                v24 = splits_eval["frozen_withheld"]["24"]["exact"] * 100
                yn24 = splits_eval["frozen_withheld"]["24"]["y_norm"]
                zn24 = splits_eval["frozen_withheld"]["24"]["z_norm"]
                print(
                    f"    seed={seed} {core:8s} | loss={tinfo['final_loss']:.4f} "
                    f"ood@4={v4:5.1f}% ood@24={v24:5.1f}% y24={yn24:5.2f} z24={zn24:6.2f} ({tinfo['train_seconds']:.1f}s)",
                    flush=True,
                )

        # Interleaved latency calibration on 128 OOD tasks
        lat_batch = {k: v[:128] for k, v in pool_ood.items()}
        lat = calibrate_trm_latency(latency_models, skill, lat_batch)

        agg: dict[str, Any] = {}
        for core in ("trm", "trm_stab"):
            agg_splits: dict[str, Any] = {}
            for sp_name in ("frozen_dev", "frozen_withheld"):
                agg_splits[sp_name] = {}
                for V in TRM_V_EVAL:
                    vs = str(V)
                    agg_splits[sp_name][vs] = {
                        m: _mean_std([per_seed[core][str(s)]["splits"][sp_name][vs][m] for s in SEEDS])
                        for m in ("exact", "repair_success", "y_norm", "z_norm")
                    }
            traj_ex = np.mean([per_seed[core][str(s)]["trajectory_ood_V24"]["exact_by_visit"] for s in SEEDS], axis=0)
            traj_y = np.mean([per_seed[core][str(s)]["trajectory_ood_V24"]["y_norms"] for s in SEEDS], axis=0)
            traj_z = np.mean([per_seed[core][str(s)]["trajectory_ood_V24"]["z_norms"] for s in SEEDS], axis=0)
            auds = [per_seed[core][str(s)]["spectral_audit"] for s in SEEDS]
            ws_vals = [a["ws_sigma1"] for a in auds if a["ws_sigma1"] is not None]
            sv_vals = [a["ws_sv_gt1"] for a in auds if a["ws_sv_gt1"] is not None]
            agg[core] = {
                "params": params_by_core[core],
                "ws_sigma1_max": round(max(ws_vals), 6) if ws_vals else None,
                "ws_sv_gt1_total": sum(sv_vals) if sv_vals else None,
                "splits": agg_splits,
                "trajectory_ood_V24_mean": {
                    "exact_by_visit": [round(float(v), 5) for v in traj_ex],
                    "y_norms": [round(float(v), 4) for v in traj_y],
                    "z_norms": [round(float(v), 4) for v in traj_z],
                },
            }

        # Matched measured wall-clock time interpolation anchored to trm_stab V={4, 8, 16, 24}
        matched_time: dict[str, Any] = {}
        for V_anchor in (4, 8, 16, 24):
            t_budget = lat["trm_stab"][str(V_anchor)]
            entry = {"budget_ms_per_task": t_budget, "cores": {}}
            for core in ("trm", "trm_stab"):
                ts = [lat[core][str(V)] for V in TRM_V_EVAL]
                seed_ood = [
                    _interp_frontier(
                        ts,
                        [per_seed[core][str(s)]["splits"]["frozen_withheld"][str(V)]["exact"] for V in TRM_V_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                seed_dev = [
                    _interp_frontier(
                        ts,
                        [per_seed[core][str(s)]["splits"]["frozen_dev"][str(V)]["exact"] for V in TRM_V_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                entry["cores"][core] = {
                    "frozen_dev_exact": _mean_std(seed_dev),
                    "frozen_withheld_exact": _mean_std(seed_ood),
                }
            matched_time[f"t_V{V_anchor}"] = entry

        tasks_out[task_label] = {
            "skill": skill,
            "feedback": feedback,
            "dev_families": T.FAMILIES[skill]["dev"],
            "withheld_families": T.FAMILIES[skill]["withheld"],
            "latency_ms_per_task": lat,
            "matched_time": matched_time,
            "aggregate": agg,
            "per_seed": per_seed,
        }

    p_min = min(params_by_core.values())
    p_max = max(params_by_core.values())
    return {
        "config": {
            "hidden": TRM_HIDDEN,
            "visits_train": TRM_VISITS_TRAIN,
            "cycles_train": TRM_CYCLES_TRAIN,
            "grad_cycles": TRM_GRAD_CYCLES,
            "latent_steps": TRM_LATENT_STEPS,
            "visits_eval": list(TRM_V_EVAL),
            "steps": TRM_STEPS,
            "lr": TRM_LR,
            "weight_decay": TRM_WD,
            "train_n": TRM_TRAIN_N,
            "eval_n": TRM_EVAL_N,
            "params_by_core": params_by_core,
            "param_spread_pct": round(100.0 * (p_max - p_min) / p_min, 4),
        },
        "tasks": tasks_out,
    }


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    bench_a = run_benchmark_a()
    bench_b = run_benchmark_b()

    total_s = time.perf_counter() - t0
    summary = {
        "experiment": "stability_port_01",
        "seeds": list(SEEDS),
        "torch_version": torch.__version__,
        "num_threads": 1,
        "deterministic_algorithms": True,
        "total_wall_seconds": round(total_s, 2),
        "benchmark_a_ruleloop": bench_a,
        "benchmark_b_trm_skill_gym": bench_b,
    }
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path.name} in {total_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
