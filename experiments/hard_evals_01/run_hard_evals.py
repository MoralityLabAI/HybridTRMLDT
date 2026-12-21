"""Hard non-saturating OOD stress-evaluation suite (`hard_evals_01`) on deterministic CPU.

Evaluates Arm 4B recurrence stability (822775ea) and BPD reversible skill infusion
(e2f67005) on non-saturating OOD stress tasks across 3 seeds (17, 29, 43):
  - Suite 1: Complete 6-skill trm_skill_gym coverage (including withheld research,
             curation, stopping) + 4 new brutal zero-shot adversarial OOD stress
             families across V in {2, 4, 8, 16, 32, 48} at matched CPU time.
  - Suite 2A: Adversarial deep-trap Horn DAGs (d = 10, 12, 16) across
              K in {6, 12, 16, 24, 32} at matched CPU time for param-matched
              RuleLoop (Base vs Stab, rlt & direct, 0.00% param spread).
  - Suite 2B: Reversible Skill Infusion (Frozen vs Score-only tied vs BPD
              Null-Space Protected, keep_leak <= 1e-12, RADIUS <= 0.05) on BOTH
              RuleLoop(rlt, Base) and RuleLoop(rlt, Stab), with Lean 4.19.0
              kernel verification of curated & evaluation proofs.

Usage:
    CUDA_VISIBLE_DEVICES="" python experiments/hard_evals_01/run_hard_evals.py
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.hard_evals_01 import adversarial_horn as AH
from experiments.hard_evals_01 import bpd_infusion as BI
from experiments.hard_evals_01 import hard_tasks as HT
from research_gym.loop_gym import horn, model as lm
from research_gym.trm_skill_gym import dsl, modules as M, tasks as T, train as TR

OUT_DIR = Path(__file__).resolve().parent
SEEDS = (17, 29, 43)

# ---------------------------------------------------------------------------
# Suite 1 Config (trm_skill_gym, 6 skills + 4 adversarial stress families)
# ---------------------------------------------------------------------------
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
TRM_V_EVAL = (2, 4, 8, 16, 32, 48)
TRM_SKILLS = ("deduction", "repair", "retrieval", "stopping", "research", "curation")

# ---------------------------------------------------------------------------
# Suite 2 Config (RuleLoop Adversarial Horn Traps + BPD Skill Infusion)
# ---------------------------------------------------------------------------
RL_WIDTH = 48
RL_TRAIN_N = 1536
RL_EVAL_N = 256
RL_STEPS = 400
RL_BATCH = 32
RL_LR = 3e-3
RL_WD = 0.05
RL_K_TRAIN = 6
RL_K_EVAL = (6, 12, 16, 24, 32)
RL_ADV_DEPTHS = (10, 12, 16)
RL_MODELS = (
    ("RuleLoop_rlt_Base", False, "rlt", False),
    ("RuleLoop_rlt_Stab", False, "rlt", True),
    ("RuleLoop_direct_Base", False, "direct", False),
    ("RuleLoop_direct_Stab", False, "direct", True),
)

# Suite 2B Infusion Config
BPD_KEEP_N = 64
BPD_INFUSE_PER_DEPTH = 64  # 64 at d=10 + 64 at d=12 = 128 pool
BPD_MAX_PAIRS = 24
BPD_INFUSE_LOOPS = 12
BPD_INFUSE_STEPS = 24
BPD_INFUSE_LR = 0.015
BPD_ENERGY_FRAC = 0.98
BPD_MIN_NULL_DIM = 12


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    m = float(statistics.fmean(vals))
    sd = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
    return {"mean": round(m, 6), "std": round(sd, 6)}


def _interp_frontier(times: Sequence[float], ys: Sequence[float], target_t: float) -> float:
    """Piecewise-linear interpolation on measured time-vs-metric frontier (clamped at ends)."""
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
# Suite 1: Hard Non-Saturating trm_skill_gym Stress Suite (V = 2 -> 48)
# ===========================================================================


@torch.no_grad()
def calibrate_trm_latency(
    models_by_core: Dict[str, Tuple[M.SkillModule, Dict[str, Any]]],
    skill: str,
    batch: Dict[str, torch.Tensor],
    warmup: int = 2,
    rounds: int = 9,
) -> Dict[str, Dict[str, float]]:
    """Interleaved round-robin CPU latency calibration (median ms/task)."""
    cores = list(models_by_core.keys())
    n_tasks = int(batch["cand"].shape[0])
    for _ in range(warmup):
        for core in cores:
            mod, cfg = models_by_core[core]
            for V in TRM_V_EVAL:
                M.episode(mod, skill, batch, cfg, visits=V)

    samples: Dict[str, Dict[int, List[float]]] = {c: {V: [] for V in TRM_V_EVAL} for c in cores}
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


def _slot_acc(skill: str, pool: Dict[str, torch.Tensor], pred: torch.Tensor) -> float:
    if T.LABEL_KIND[skill] == "single":
        return float(T.exact(skill, pool, pred).mean().item())
    m = pool["mask"] > 0
    return float((pred[m] == pool["label"][m]).float().mean().item())


def run_suite_1() -> Dict[str, Any]:
    print("=== Suite 1: Hard Non-Saturating trm_skill_gym Stress Suite (3 seeds, V=2..48) ===", flush=True)
    skills_out: Dict[str, Any] = {}
    params_by_core: Dict[str, int] = {}

    for skill in TRM_SKILLS:
        hard_fam = HT.HARD_FAMILIES.get(skill)
        print(f"  [S1] Skill={skill} | withheld={T.FAMILIES[skill]['withheld']} | stress={hard_fam}", flush=True)
        pool_train = T.make_batch(skill, T.FAMILIES[skill]["dev"], "train", 0, TRM_TRAIN_N)
        pool_dev = T.make_batch(skill, T.FAMILIES[skill]["dev"], "frozen_eval", 0, TRM_EVAL_N)
        pool_withheld = T.make_batch(skill, T.FAMILIES[skill]["withheld"], "frozen_eval", 50_000, TRM_EVAL_N)

        eval_pools: Dict[str, Dict[str, torch.Tensor]] = {
            "frozen_dev": pool_dev,
            "frozen_withheld": pool_withheld,
        }
        if hard_fam is not None:
            t_gen = time.perf_counter()
            eval_pools[hard_fam] = HT.make_hard_batch(hard_fam, 0, TRM_EVAL_N)
            print(f"    Generated {TRM_EVAL_N} {hard_fam} instances in {time.perf_counter() - t_gen:.2f}s", flush=True)

        per_seed: Dict[str, Dict[str, Any]] = {"trm": {}, "trm_stab": {}}
        latency_models: Dict[str, Tuple[M.SkillModule, Dict[str, Any]]] = {}
        primary_stress = hard_fam if hard_fam is not None else "frozen_withheld"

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
                        "feedback": "direct",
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

                splits_eval: Dict[str, Any] = {}
                traj_primary_V48: Dict[str, List[float]] = {}
                with torch.no_grad():
                    for sp_name, pool in eval_pools.items():
                        by_v: Dict[str, Any] = {}
                        for V in TRM_V_EVAL:
                            ep = M.episode(mod, skill, pool, cfg, visits=V, return_trace=True)
                            pred_last = ep["pred"][-1]
                            ok = T.verify(skill, pool, pred_last)[0].float().mean().item()
                            by_v[str(V)] = {
                                "exact": float(ep["exact"][-1].mean().item()),
                                "repair_success": float(ok),
                                "slot_acc": _slot_acc(skill, pool, pred_last),
                                "y_norm": float(ep["state_norms"][-1]),
                                "z_norm": float(ep["latent_norms"][-1]),
                            }
                            if sp_name == primary_stress and V == max(TRM_V_EVAL):
                                traj_primary_V48 = {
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
                    "trajectory_primary_V48": traj_primary_V48,
                }
                wd16 = splits_eval["frozen_withheld"]["16"]["exact"] * 100
                st4 = splits_eval[primary_stress]["4"]["exact"] * 100
                st16 = splits_eval[primary_stress]["16"]["exact"] * 100
                st48 = splits_eval[primary_stress]["48"]["exact"] * 100
                zn48 = splits_eval[primary_stress]["48"]["z_norm"]
                print(
                    f"    seed={seed} {core:8s} | wd@16={wd16:5.1f}% | {primary_stress}: "
                    f"V4={st4:5.1f}% V16={st16:5.1f}% V48={st48:5.1f}% ||z||@48={zn48:7.2f} ({tinfo['train_seconds']:.1f}s)",
                    flush=True,
                )

        # Interleaved wall-clock latency calibration on 128 primary stress tasks
        lat_batch = {k: v[:128] for k, v in eval_pools[primary_stress].items()}
        lat = calibrate_trm_latency(latency_models, skill, lat_batch)

        # Aggregate 3-seed stats
        agg: Dict[str, Any] = {}
        for core in ("trm", "trm_stab"):
            agg_splits: Dict[str, Any] = {}
            for sp_name in eval_pools:
                agg_splits[sp_name] = {}
                for V in TRM_V_EVAL:
                    vs = str(V)
                    agg_splits[sp_name][vs] = {
                        m: _mean_std([per_seed[core][str(s)]["splits"][sp_name][vs][m] for s in SEEDS])
                        for m in ("exact", "repair_success", "slot_acc", "y_norm", "z_norm")
                    }
            traj_ex = np.mean([per_seed[core][str(s)]["trajectory_primary_V48"]["exact_by_visit"] for s in SEEDS], axis=0)
            traj_y = np.mean([per_seed[core][str(s)]["trajectory_primary_V48"]["y_norms"] for s in SEEDS], axis=0)
            traj_z = np.mean([per_seed[core][str(s)]["trajectory_primary_V48"]["z_norms"] for s in SEEDS], axis=0)
            auds = [per_seed[core][str(s)]["spectral_audit"] for s in SEEDS]
            ws_vals = [a["ws_sigma1"] for a in auds if a["ws_sigma1"] is not None]
            sv_vals = [a["ws_sv_gt1"] for a in auds if a["ws_sv_gt1"] is not None]
            agg[core] = {
                "params": params_by_core[core],
                "ws_sigma1_max": round(max(ws_vals), 6) if ws_vals else None,
                "ws_sv_gt1_total": sum(sv_vals) if sv_vals else None,
                "splits": agg_splits,
                "trajectory_primary_V48_mean": {
                    "exact_by_visit": [round(float(v), 5) for v in traj_ex],
                    "y_norms": [round(float(v), 4) for v in traj_y],
                    "z_norms": [round(float(v), 4) for v in traj_z],
                },
            }

        # Matched measured wall-clock time anchored to trm_stab V in (4, 16, 32, 48)
        matched_time: Dict[str, Any] = {}
        for sp_name in eval_pools:
            if sp_name == "frozen_dev":
                continue
            sp_mt: Dict[str, Any] = {}
            for V_anchor in (4, 16, 32, 48):
                t_budget = lat["trm_stab"][str(V_anchor)]
                entry = {"budget_ms_per_task": t_budget, "cores": {}}
                for core in ("trm", "trm_stab"):
                    ts = [lat[core][str(V)] for V in TRM_V_EVAL]
                    seed_ex = [
                        _interp_frontier(
                            ts,
                            [per_seed[core][str(s)]["splits"][sp_name][str(V)]["exact"] for V in TRM_V_EVAL],
                            t_budget,
                        )
                        for s in SEEDS
                    ]
                    seed_ok = [
                        _interp_frontier(
                            ts,
                            [per_seed[core][str(s)]["splits"][sp_name][str(V)]["repair_success"] for V in TRM_V_EVAL],
                            t_budget,
                        )
                        for s in SEEDS
                    ]
                    seed_slot = [
                        _interp_frontier(
                            ts,
                            [per_seed[core][str(s)]["splits"][sp_name][str(V)]["slot_acc"] for V in TRM_V_EVAL],
                            t_budget,
                        )
                        for s in SEEDS
                    ]
                    entry["cores"][core] = {
                        "exact": _mean_std(seed_ex),
                        "repair_success": _mean_std(seed_ok),
                        "slot_acc": _mean_std(seed_slot),
                    }
                sp_mt[f"t_V{V_anchor}"] = entry
            matched_time[sp_name] = sp_mt

        skills_out[skill] = {
            "dev_families": T.FAMILIES[skill]["dev"],
            "withheld_families": T.FAMILIES[skill]["withheld"],
            "stress_family": hard_fam,
            "primary_stress_split": primary_stress,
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
        "skills": skills_out,
    }


# ===========================================================================
# Suite 2A & 2B: Adversarial Deep-Trap Horn DAGs + BPD Reversible Skill Infusion
# ===========================================================================


def build_suite2_splits() -> Dict[str, List[horn.Graph]]:
    """Build strictly signature-deduplicated disjoint Horn splits for Suite 2A & 2B."""
    seen: set[str] = set()
    splits: Dict[str, List[horn.Graph]] = {}

    # Standard Horn splits: train (d=3..5), id_d4 (eval), id_keep_ref (for BPD X_keep)
    std_spec = (
        ("train", RL_TRAIN_N, (3, 4, 5)),
        ("id_d4", RL_EVAL_N, (4,)),
        ("id_keep_ref", BPD_KEEP_N, (4,)),
    )
    for name, count, depths in std_spec:
        rows: List[horn.Graph] = []
        for i in range(count):
            depth = depths[i % len(depths)]
            for retry in range(1000):
                g = horn.generate(f"hard_evals_01/{name}/{i}/{retry}", depth)
                sig = horn.signature(g)
                if sig not in seen:
                    seen.add(sig)
                    rows.append(g)
                    break
            else:
                raise RuntimeError(f"Failed unique Horn graph for {name}/{i}")
        splits[name] = rows

    # Adversarial deep-trap evaluation splits: d = 10, 12, 16 (256 each)
    for d in RL_ADV_DEPTHS:
        splits[f"adv_trap_d{d}"] = AH.build_adversarial_horn_split(
            f"hard_evals_01/eval_adv", d, RL_EVAL_N, seen, verify=True
        )

    # Disjoint infusion curation pool (64 d=10 + 64 d=12 = 128 graphs)
    inf_d10 = AH.build_adversarial_horn_split("hard_evals_01/infuse", 10, BPD_INFUSE_PER_DEPTH, seen, verify=True)
    inf_d12 = AH.build_adversarial_horn_split("hard_evals_01/infuse", 12, BPD_INFUSE_PER_DEPTH, seen, verify=True)
    splits["infuse_pool"] = inf_d10 + inf_d12
    return splits


def train_ruleloop(
    molt: bool,
    feedback: str,
    stabilized: bool,
    seed: int,
    pub: lm.Inputs,
    tgt: torch.Tensor,
) -> Tuple[lm.RuleLoop, Dict[str, Any]]:
    torch.manual_seed(seed)
    net = lm.RuleLoop(RL_WIDTH, molt, feedback, stabilized=stabilized, max_ws_sigma=0.92, exec_depth=12)
    opt = torch.optim.AdamW(net.parameters(), lr=RL_LR, weight_decay=RL_WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=RL_STEPS, eta_min=RL_LR * 0.1)
    gen = torch.Generator().manual_seed(seed)
    t0 = time.perf_counter()
    losses: List[float] = []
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
    graphs: Sequence[horn.Graph],
    encoded: lm.Inputs,
    target: torch.Tensor,
    depth: int,
    K: int,
    *,
    return_per_graph: bool = False,
) -> Tuple[Dict[str, Any], torch.Tensor, Dict[str, List[float]], List[Tuple[int, ...]]]:
    logits_all, trace = net(encoded, K, return_trace=True)
    logits = logits_all[-1]
    mask = target >= 0
    rule_acc = float(((logits[mask] > 0).float() == target[mask]).float().mean().item())
    costs = (-F.logsigmoid(logits)).clamp_min(0).tolist()
    cap_std = 2 * depth + 1
    cap_wide = 4 * depth
    solved = solved_wide = decoy_chased = 0
    expansions = 0
    solved_flags: List[int] = []
    proved_paths: List[Tuple[int, ...]] = []

    for g, row in zip(graphs, costs):
        c = row[: len(g.rules)]
        active = frozenset(range(len(c)))
        path, spent = horn.search(g, c, active, cap_std)
        is_ok = int(bool(path))
        solved += is_ok
        solved_flags.append(is_ok)
        proved_paths.append(tuple(path) if path else ())
        expansions += spent
        path_w, _ = horn.search(g, c, active, cap_wide)
        solved_wide += int(bool(path_w))
        choice = min(g.producers()[g.goal], key=c.__getitem__)
        decoy_chased += int(not math.isfinite(horn.teacher(g)[choice]))

    n = len(graphs)
    metrics: Dict[str, Any] = {
        "proof_completion": solved / n,
        "proof_completion_wide": solved_wide / n,
        "decoy_chase_rate": decoy_chased / n,
        "first_choice_acc": 1.0 - (decoy_chased / n),
        "rule_acc": rule_acc,
        "mean_expansions": expansions / n,
        "state_norm": trace["state_norms"][-1],
        "pre_post_norm": trace["pre_post_norms"][-1],
    }
    if return_per_graph:
        metrics["_solved_flags"] = solved_flags
    return metrics, logits, trace, proved_paths


@torch.no_grad()
def calibrate_ruleloop_latency(
    models_by_name: Dict[str, lm.RuleLoop],
    encoded_batch: lm.Inputs,
    batch_size: int,
    warmup: int = 2,
    rounds: int = 9,
) -> Dict[str, Dict[str, float]]:
    """Interleaved round-robin CPU latency calibration (median ms/graph)."""
    names = list(models_by_name.keys())
    for _ in range(warmup):
        for name in names:
            for K in RL_K_EVAL:
                models_by_name[name](encoded_batch, K)

    samples: Dict[str, Dict[int, List[float]]] = {n: {K: [] for K in RL_K_EVAL} for n in names}
    for rnd in range(rounds):
        order = names[rnd % len(names) :] + names[: rnd % len(names)]
        for name in order:
            net = models_by_name[name]
            for K in RL_K_EVAL:
                t0 = time.perf_counter()
                net(encoded_batch, K)
                samples[name][K].append((time.perf_counter() - t0) * 1000.0 / batch_size)

    return {
        name: {str(K): round(float(statistics.median(samples[name][K])), 4) for K in RL_K_EVAL}
        for name in names
    }


def run_suite_2() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print("=== Suite 2A & 2B: Adversarial Deep-Trap Horn DAGs + BPD Skill Infusion (3 seeds) ===", flush=True)
    t_sp = time.perf_counter()
    splits = build_suite2_splits()
    print(f"  [S2] Built & verified all signature-disjoint splits in {time.perf_counter() - t_sp:.2f}s", flush=True)

    pub_tr, tgt_tr = lm.encode(splits["train"]), lm.labels(splits["train"])
    eval_splits = {
        "id_d4": (splits["id_d4"], lm.encode(splits["id_d4"]), lm.labels(splits["id_d4"]), 4),
        "adv_trap_d10": (splits["adv_trap_d10"], lm.encode(splits["adv_trap_d10"]), lm.labels(splits["adv_trap_d10"]), 10),
        "adv_trap_d12": (splits["adv_trap_d12"], lm.encode(splits["adv_trap_d12"]), lm.labels(splits["adv_trap_d12"]), 12),
        "adv_trap_d16": (splits["adv_trap_d16"], lm.encode(splits["adv_trap_d16"]), lm.labels(splits["adv_trap_d16"]), 16),
    }

    per_seed_2a: Dict[str, Dict[str, Any]] = {name: {} for name, *_ in RL_MODELS}
    latency_models: Dict[str, lm.RuleLoop] = {}
    params_by_model: Dict[str, int] = {}
    rlt_trained: Dict[Tuple[str, int], lm.RuleLoop] = {}

    # ------------------------------------------------------------------
    # Suite 2A: Depth Extrapolation on Adversarial Deep-Trap Horn DAGs
    # ------------------------------------------------------------------
    for seed in SEEDS:
        for name, molt, fb, stab in RL_MODELS:
            net, tinfo = train_ruleloop(molt, fb, stab, seed, pub_tr, tgt_tr)
            params_by_model[name] = tinfo["params"]
            if seed == SEEDS[0]:
                latency_models[name] = net
            if name in ("RuleLoop_rlt_Base", "RuleLoop_rlt_Stab"):
                rlt_trained[(name, seed)] = net

            split_out: Dict[str, Any] = {}
            norm_traj_d16: Dict[str, List[float]] = {}
            for sname, (gs, enc, tgt, depth) in eval_splits.items():
                by_k: Dict[str, Any] = {}
                for K in RL_K_EVAL:
                    metrics, _lg, trace, _paths = eval_ruleloop_split(net, gs, enc, tgt, depth, K)
                    by_k[str(K)] = metrics
                    if sname == "adv_trap_d16" and K == max(RL_K_EVAL):
                        norm_traj_d16 = {
                            "state_norms": [round(v, 4) for v in trace["state_norms"]],
                            "pre_post_norms": [round(v, 4) for v in trace["pre_post_norms"]],
                        }
                split_out[sname] = by_k

            per_seed_2a[name][str(seed)] = {
                "train": tinfo,
                "splits": split_out,
                "norm_trajectory_d16_K32": norm_traj_d16,
            }
            p10 = split_out["adv_trap_d10"]["16"]["proof_completion"] * 100
            p12 = split_out["adv_trap_d12"]["16"]["proof_completion"] * 100
            p16 = split_out["adv_trap_d16"]["32"]["proof_completion"] * 100
            dec16 = split_out["adv_trap_d16"]["32"]["decoy_chase_rate"] * 100
            h32 = split_out["adv_trap_d16"]["32"]["pre_post_norm"]
            print(
                f"  [2A] seed={seed} {name:20s} | d10@16={p10:5.1f}% d12@16={p12:5.1f}% "
                f"d16@32={p16:5.1f}% (dec={dec16:4.1f}%) ||h||@32={h32:5.2f} ({tinfo['train_seconds']:.1f}s)",
                flush=True,
            )

    print("  [2A] Calibrating interleaved CPU wall-clock latency (9 rounds on d10, d12, d16)...", flush=True)
    lat_map_by_split: Dict[str, Dict[str, Dict[str, float]]] = {}
    for d in RL_ADV_DEPTHS:
        sname = f"adv_trap_d{d}"
        lat_map_by_split[sname] = calibrate_ruleloop_latency(
            latency_models, lm.encode(splits[sname][:64]), 64
        )

    # Aggregate Suite 2A
    agg_2a: Dict[str, Any] = {}
    for name, *_ in RL_MODELS:
        agg_splits: Dict[str, Any] = {}
        for sname in eval_splits:
            agg_splits[sname] = {}
            for K in RL_K_EVAL:
                ks = str(K)
                agg_splits[sname][ks] = {
                    m: _mean_std([per_seed_2a[name][str(s)]["splits"][sname][ks][m] for s in SEEDS])
                    for m in (
                        "proof_completion",
                        "proof_completion_wide",
                        "decoy_chase_rate",
                        "first_choice_acc",
                        "rule_acc",
                        "mean_expansions",
                        "state_norm",
                        "pre_post_norm",
                    )
                }
        traj_s = np.mean([per_seed_2a[name][str(s)]["norm_trajectory_d16_K32"]["state_norms"] for s in SEEDS], axis=0)
        traj_h = np.mean([per_seed_2a[name][str(s)]["norm_trajectory_d16_K32"]["pre_post_norms"] for s in SEEDS], axis=0)
        audits = [per_seed_2a[name][str(s)]["train"]["spectral_audit"] for s in SEEDS]
        ws_vals = [a["ws_sigma1"] for a in audits if a["ws_sigma1"] is not None]
        sv_vals = [a["ws_sv_gt1"] for a in audits if a["ws_sv_gt1"] is not None]
        agg_2a[name] = {
            "params": params_by_model[name],
            "ws_sigma1_max": round(max(ws_vals), 6) if ws_vals else None,
            "ws_sv_gt1_total": sum(sv_vals) if sv_vals else None,
            "splits": agg_splits,
            "norm_trajectory_d16_K32_mean": {
                "state_norms": [round(float(v), 4) for v in traj_s],
                "pre_post_norms": [round(float(v), 4) for v in traj_h],
            },
        }

    # Matched measured wall-clock time scoreboards anchored to RuleLoop_rlt_Stab at K=12, 16, 24, 32
    matched_time_2a: Dict[str, Any] = {}
    for d in RL_ADV_DEPTHS:
        sname = f"adv_trap_d{d}"
        lat_map = lat_map_by_split[sname]
        rows: Dict[str, Any] = {}
        for K_anchor in (12, 16, 24, 32):
            t_budget = lat_map["RuleLoop_rlt_Stab"][str(K_anchor)]
            rows[f"t_K{K_anchor}"] = {"budget_ms_per_graph": t_budget, "models": {}}
            for name, *_ in RL_MODELS:
                ts = [lat_map[name][str(K)] for K in RL_K_EVAL]
                s_proof = [
                    _interp_frontier(
                        ts,
                        [per_seed_2a[name][str(s)]["splits"][sname][str(K)]["proof_completion"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                s_dec = [
                    _interp_frontier(
                        ts,
                        [per_seed_2a[name][str(s)]["splits"][sname][str(K)]["decoy_chase_rate"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                s_ra = [
                    _interp_frontier(
                        ts,
                        [per_seed_2a[name][str(s)]["splits"][sname][str(K)]["rule_acc"] for K in RL_K_EVAL],
                        t_budget,
                    )
                    for s in SEEDS
                ]
                rows[f"t_K{K_anchor}"]["models"][name] = {
                    "proof_completion": _mean_std(s_proof),
                    "decoy_chase_rate": _mean_std(s_dec),
                    "rule_acc": _mean_std(s_ra),
                }
        matched_time_2a[sname] = rows

    p_min = min(params_by_model.values())
    p_max = max(params_by_model.values())
    suite_2a = {
        "config": {
            "width": RL_WIDTH,
            "k_train": RL_K_TRAIN,
            "k_eval": list(RL_K_EVAL),
            "adv_depths": list(RL_ADV_DEPTHS),
            "steps": RL_STEPS,
            "batch": RL_BATCH,
            "lr": RL_LR,
            "weight_decay": RL_WD,
            "train_n": RL_TRAIN_N,
            "eval_n_per_split": RL_EVAL_N,
            "param_spread_pct": round(100.0 * (p_max - p_min) / p_min, 4),
        },
        "latency_ms_per_graph": lat_map_by_split,
        "matched_time": matched_time_2a,
        "aggregate": agg_2a,
        "per_seed": per_seed_2a,
    }

    # ------------------------------------------------------------------
    # Suite 2B: Reversible Skill Infusion (Frozen vs Score-only vs BPD)
    #           on BOTH RuleLoop_rlt_Base and RuleLoop_rlt_Stab
    # ------------------------------------------------------------------
    print("=== Suite 2B: BPD Reversible Skill Infusion on Base vs Stab RuleLoop (3 seeds) ===", flush=True)
    inf_targets = ("RuleLoop_rlt_Base", "RuleLoop_rlt_Stab")
    inf_arms = ("frozen", "score_only_tied", "bpd_nullspace")
    eval_spec_2b = (
        ("adv_trap_d10_K12", "adv_trap_d10", 10, 12),
        ("adv_trap_d10_K16", "adv_trap_d10", 10, 16),
        ("adv_trap_d12_K12", "adv_trap_d12", 12, 12),
        ("adv_trap_d12_K16", "adv_trap_d12", 12, 16),
        ("id_d4_K6", "id_d4", 4, 6),
        ("id_d4_K12", "id_d4", 4, 12),
    )

    per_seed_2b: Dict[str, Dict[str, Any]] = {m: {} for m in inf_targets}
    lean_curated_sample: List[BI.CuratedTrapPair] = []
    lean_eval_proofs: List[Tuple[horn.Graph, Tuple[int, ...]]] = []
    lean_retention_receipts: List[Tuple[str, float]] = []

    for base_name in inf_targets:
        for seed in SEEDS:
            base_net = rlt_trained[(base_name, seed)].eval().requires_grad_(False)
            pairs = BI.curate_trap_pairs(
                base_net,
                splits["infuse_pool"],
                loops=BPD_INFUSE_LOOPS,
                search_cap=48,
                max_pairs=BPD_MAX_PAIRS,
            )
            n_err_pairs = sum(1 for p in pairs if p.was_error)
            # Sample 2 curated pairs per (model, seed) = 12 unique curated pairs for full Lean refutation check
            lean_curated_sample.extend(pairs[:2])

            X_keep = BI.collect_keep_activations(
                base_net, splits["id_keep_ref"], loops_list=(6, BPD_INFUSE_LOOPS)
            )
            delta_sc, info_sc = BI.infuse_score_only(
                base_net,
                pairs,
                loops=BPD_INFUSE_LOOPS,
                steps=BPD_INFUSE_STEPS,
                lr=BPD_INFUSE_LR,
                X_keep=X_keep,
            )
            delta_bpd, info_bpd = BI.infuse_bpd_nullspace(
                base_net,
                pairs,
                X_keep,
                loops=BPD_INFUSE_LOOPS,
                steps=BPD_INFUSE_STEPS,
                lr=BPD_INFUSE_LR,
                keep_energy_frac=BPD_ENERGY_FRAC,
                min_null_dim=BPD_MIN_NULL_DIM,
                rank=4,
            )
            lean_retention_receipts.append((f"{base_name}_s{seed}", float(info_bpd["keep_leak_subspace_f64"])))

            nets = {
                "frozen": base_net,
                "score_only_tied": BI.apply_delta(base_net, delta_sc),
                "bpd_nullspace": BI.apply_delta(base_net, delta_bpd),
            }
            arm_infos = {
                "frozen": {
                    "mode": "frozen",
                    "use_bpd": False,
                    "keep_leak_subspace_f64": 0.0,
                    "keep_leak_full_f64": 0.0,
                    "energy_protected": 1.0,
                    "relative_write": 0.0,
                    "reversible_exact": True,
                },
                "score_only_tied": info_sc,
                "bpd_nullspace": info_bpd,
            }

            # Evaluate Frozen first to capture baseline per-graph flags & logits for exact gain/regression/drift
            arm_evals: Dict[str, Dict[str, Any]] = {a: {} for a in inf_arms}
            frozen_flags: Dict[str, List[int]] = {}
            frozen_logits: Dict[str, torch.Tensor] = {}

            for arm in inf_arms:
                net_a = nets[arm]
                for eval_key, sname, depth, K in eval_spec_2b:
                    gs, enc, tgt, _ = eval_splits[sname]
                    m_dict, lg, _tr, paths = eval_ruleloop_split(
                        net_a, gs, enc, tgt, depth, K, return_per_graph=True
                    )
                    flags = m_dict.pop("_solved_flags")
                    if arm == "frozen":
                        frozen_flags[eval_key] = flags
                        frozen_logits[eval_key] = lg
                        gained = regressed = 0
                        mean_dlogit = 0.0
                    else:
                        bf = frozen_flags[eval_key]
                        gained = sum(1 for a_ok, b_ok in zip(flags, bf) if a_ok == 1 and b_ok == 0)
                        regressed = sum(1 for a_ok, b_ok in zip(flags, bf) if a_ok == 0 and b_ok == 1)
                        mask = tgt >= 0
                        mean_dlogit = float((lg - frozen_logits[eval_key]).abs()[mask].mean().item())
                    n_g = len(gs)
                    m_dict["delta_proof_vs_frozen"] = m_dict["proof_completion"] - (sum(frozen_flags[eval_key]) / n_g)
                    m_dict["gained_count"] = gained
                    m_dict["regressed_count"] = regressed
                    m_dict["regression_rate"] = regressed / n_g
                    m_dict["net_gain_count"] = gained - regressed
                    m_dict["mean_abs_logit_drift"] = mean_dlogit
                    arm_evals[arm][eval_key] = m_dict

                    # Collect certified evaluation proofs proved by BPD-adapted models for Lean 4.19.0 verification
                    if arm == "bpd_nullspace" and eval_key in ("adv_trap_d10_K12", "adv_trap_d12_K12"):
                        for g, pth in zip(gs, paths):
                            if pth:
                                lean_eval_proofs.append((g, pth))

            per_seed_2b[base_name][str(seed)] = {
                "curated_pairs": len(pairs),
                "curated_error_pairs": n_err_pairs,
                "arms": {a: {"infusion": arm_infos[a], "eval": arm_evals[a]} for a in inf_arms},
            }

            f10 = arm_evals["frozen"]["adv_trap_d10_K12"]["proof_completion"] * 100
            sc10 = arm_evals["score_only_tied"]["adv_trap_d10_K12"]["proof_completion"] * 100
            bp10 = arm_evals["bpd_nullspace"]["adv_trap_d10_K12"]["proof_completion"] * 100
            f12 = arm_evals["frozen"]["adv_trap_d12_K12"]["proof_completion"] * 100
            sc12 = arm_evals["score_only_tied"]["adv_trap_d12_K12"]["proof_completion"] * 100
            bp12 = arm_evals["bpd_nullspace"]["adv_trap_d12_K12"]["proof_completion"] * 100
            sc_reg = arm_evals["score_only_tied"]["id_d4_K6"]["regressed_count"]
            bp_reg = arm_evals["bpd_nullspace"]["id_d4_K6"]["regressed_count"]
            print(
                f"  [2B] seed={seed} {base_name:18s} (err={n_err_pairs:2d}/{len(pairs)}) | "
                f"d10@12: F={f10:5.1f}% Sc={sc10:5.1f}% BPD={bp10:5.1f}% | "
                f"d12@12: F={f12:5.1f}% Sc={sc12:5.1f}% BPD={bp12:5.1f}% | "
                f"id_d4 reg: Sc={sc_reg} BPD={bp_reg} leak={info_bpd['keep_leak_subspace_f64']:.1e}",
                flush=True,
            )

    # Aggregate Suite 2B across seeds
    agg_2b: Dict[str, Any] = {}
    for base_name in inf_targets:
        agg_2b[base_name] = {}
        for arm in inf_arms:
            eval_agg: Dict[str, Any] = {}
            for eval_key, *_ in eval_spec_2b:
                eval_agg[eval_key] = {
                    m: _mean_std([per_seed_2b[base_name][str(s)]["arms"][arm]["eval"][eval_key][m] for s in SEEDS])
                    for m in (
                        "proof_completion",
                        "delta_proof_vs_frozen",
                        "decoy_chase_rate",
                        "rule_acc",
                        "gained_count",
                        "regressed_count",
                        "regression_rate",
                        "net_gain_count",
                        "mean_abs_logit_drift",
                    )
                }
            inf_rows = [per_seed_2b[base_name][str(s)]["arms"][arm]["infusion"] for s in SEEDS]
            agg_2b[base_name][arm] = {
                "keep_leak_subspace_f64_max": max(float(r["keep_leak_subspace_f64"]) for r in inf_rows),
                "keep_leak_full_f64_mean": round(statistics.fmean(float(r["keep_leak_full_f64"]) for r in inf_rows), 6),
                "energy_protected_mean": round(statistics.fmean(float(r["energy_protected"]) for r in inf_rows), 6),
                "relative_write_mean": round(statistics.fmean(float(r["relative_write"]) for r in inf_rows), 6),
                "all_reversible_exact": all(bool(r["reversible_exact"]) for r in inf_rows),
                "eval": eval_agg,
            }

    # Lean 4.19.0 certification of curated pairs + unique BPD eval proofs + retention receipts
    lean_bin = BI.find_lean_419()
    lean_cert: Dict[str, Any] = {"verified": False, "reason": "lean 4.19.0 not found"}
    if lean_bin is not None:
        # Deduplicate eval proofs and cap at 200 unique theorems for fast deterministic Lean compilation
        unique_eval: List[Tuple[horn.Graph, Tuple[int, ...]]] = []
        seen_ep: set[Tuple[horn.Graph, Tuple[int, ...]]] = set()
        for item in lean_eval_proofs:
            if item not in seen_ep:
                seen_ep.add(item)
                unique_eval.append(item)
            if len(unique_eval) >= 200:
                break
        print(
            f"  [2B] Certifying {len(lean_curated_sample)} curated pairs + {len(unique_eval)} unique eval proofs "
            f"+ {len(lean_retention_receipts)} BPD retention bounds in Lean 4.19.0...",
            flush=True,
        )
        lean_cert = BI.certify_suite2b_lean(
            lean_bin, lean_curated_sample, unique_eval, lean_retention_receipts
        )
        print(
            f"  [2B] Lean 4.19.0 PASSED: {lean_cert['total_theorems']} theorems "
            f"in {lean_cert['compile_seconds']}s (sha256={lean_cert['sha256'][:12]}...)",
            flush=True,
        )

    suite_2b = {
        "config": {
            "keep_ref_n": BPD_KEEP_N,
            "infuse_pool_n": 2 * BPD_INFUSE_PER_DEPTH,
            "max_pairs": BPD_MAX_PAIRS,
            "infuse_loops": BPD_INFUSE_LOOPS,
            "infuse_steps": BPD_INFUSE_STEPS,
            "infuse_lr": BPD_INFUSE_LR,
            "radius": BI.RADIUS,
            "keep_energy_frac": BPD_ENERGY_FRAC,
            "min_null_dim": BPD_MIN_NULL_DIM,
            "rank": 4,
        },
        "aggregate": agg_2b,
        "per_seed": per_seed_2b,
        "lean_certification": lean_cert,
    }
    return suite_2a, suite_2b


def main() -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t0 = time.perf_counter()

    suite_1 = run_suite_1()
    suite_2a, suite_2b = run_suite_2()

    total_s = time.perf_counter() - t0
    summary = {
        "experiment": "hard_evals_01",
        "seeds": list(SEEDS),
        "torch_version": torch.__version__,
        "num_threads": 1,
        "deterministic_algorithms": True,
        "total_wall_seconds": round(total_s, 2),
        "suite_1_trm_skill_gym": suite_1,
        "suite_2a_adversarial_horn": suite_2a,
        "suite_2b_bpd_infusion": suite_2b,
    }
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {out_path.name} in {total_s:.1f}s", flush=True)


if __name__ == "__main__":
    main()
