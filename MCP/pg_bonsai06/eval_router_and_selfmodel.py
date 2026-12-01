"""Stage E/G/H + EvalMath Power Preflight:
- Joint resource router & SelfModel-conditioned compute allocation vs greedy, fixed recurrence, macro lookahead, exact oracle (full resource vector including internal passes)
- Strengthened 6-target SelfModel evaluation (Brier, MAE, 10-bin ECE, selective risk) vs constant, empirical, logistic obs-only, and explicit-state baselines
- BPD component linear/Ridge probes and single-dimension selectivity for source identity, revision epoch, unresolved obligations, workflow position, and remaining resource budget
- EvalMath power preflight + powered 96-null BPD donor contrast
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06 = Path(__file__).resolve().parent
EVALMATH_BPD = Path(os.environ.get("EVALMATH_BPD", str(REPO_ROOT.parent / "EvalMath" / "mechinterp-reverb")))
if EVALMATH_BPD.exists():
    sys.path.insert(0, str(EVALMATH_BPD))
from mechinterp.bpd.nulls import empirical_upper_rank_p, holm_adjust  # noqa: E402

sys.path.insert(0, str(PG06))
from gym import ACTIONS, PgBonsai06Env, exact_oracle_action, make_world  # noqa: E402
from models import Pg06Controller, SelfModel06  # noqa: E402

SELFMODEL_TARGETS = (
    "repairability",
    "pass_utility",
    "sufficient_evidence",
    "marginal_tool_value",
    "remaining_verify_cost",
    "valid_completion",
)


def peak_rss_mib() -> float:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        h = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
        except Exception:
            pass
    return 0.0


def greedy_acquisition_action(env: PgBonsai06Env) -> int:
    """Myopic baseline: prefers cheap memory_retrieve/internal_recur without tracking aliased delayed clues."""
    s = env.s
    if not s.discovered:
        return ACTIONS.index("tool_discover")
    if s.unknown_detected:
        return ACTIONS.index("abstain")
    if not s.acquired:
        return ACTIONS.index("memory_retrieve") if s.step % 2 == 1 else ACTIONS.index("evidence_acquire")
    if s.conflict_active:
        return ACTIONS.index("local_repair")
    if not s.macro_staged:
        return ACTIONS.index("workflow_macro")
    if not s.verified:
        return ACTIONS.index("cert_verify")
    return ACTIONS.index("final_commit")


@torch.no_grad()
def eval_policy_resource_vector(name: str, policy_fn, n_worlds: int = 64) -> dict:
    t0 = time.perf_counter()
    acc = fa = ext = comp = rec = ver = mem = rep = tot_passes = tot_steps = 0
    for i in range(n_worlds):
        w = make_world("test_locked", i)
        env = PgBonsai06Env(w)
        state = {"h": None, "passes": 0}
        while not env.s.done:
            a = policy_fn(env, state)
            act_name = ACTIONS[a]
            if act_name == "internal_recur":
                rec += 1
            elif act_name == "cert_verify":
                ver += 1
            elif act_name == "memory_retrieve":
                mem += 1
            elif act_name == "local_repair":
                rep += 1
            env.step(a)
        acc += int(env.s.accepted)
        fa += int(env.s.false_auth)
        ext += env.s.ext_used
        comp += env.s.comp_used
        tot_passes += int(state.get("passes", 0))
        tot_steps += env.s.step
    return {
        "policy": name,
        "n": n_worlds,
        "accepted": acc,
        "success_rate": round(acc / n_worlds, 4),
        "false_auth": fa,
        "resource_vector": {
            "ext_calls": ext,
            "comp_units": comp,
            "internal_recur_actions": rec,
            "internal_passes": tot_passes,
            "mean_passes_per_step": round(tot_passes / max(1, tot_steps), 3),
            "verify_calls": ver,
            "mem_reads": mem,
            "repairs": rep,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        "ext_cost_per_accept": round(ext / acc, 2) if acc else None,
    }


def _ece_10(probs: torch.Tensor, targets: torch.Tensor) -> float:
    ece = 0.0
    n = float(len(probs))
    for b in range(10):
        lo, hi = b * 0.1, (b + 1) * 0.1
        mask = (probs >= lo) & (probs <= hi if b == 9 else probs < hi)
        if mask.any():
            ece += (float(mask.sum().item()) / n) * abs(float(probs[mask].mean().item()) - float(targets[mask].mean().item()))
    return round(ece, 4)


def _selective_risk(probs: torch.Tensor, targets: torch.Tensor) -> dict[str, float]:
    conf = (probs - 0.5).abs()
    order = torch.argsort(conf, descending=True)
    err = ((probs >= 0.5).float() != (targets >= 0.5).float()).float()
    out = {}
    for cov in ("1.00", "0.80", "0.50"):
        k = max(1, int(round(float(cov) * len(order))))
        idx = order[:k]
        out[f"cov_{cov}_risk"] = round(float(err[idx].mean().item()), 4)
    return out


@torch.no_grad()
def evaluate_bpd_component_probes(model: Pg06Controller) -> dict:
    """Test whether BPD/workspace coordinates independently encode the 5 latent control factors."""
    factor_names = (
        "source_identity",
        "revision_epoch",
        "unresolved_obligations",
        "workflow_position",
        "remaining_budget",
    )

    def collect(split: str, n_worlds: int) -> tuple[torch.Tensor, torch.Tensor]:
        hs, ys = [], []
        for i in range(n_worlds):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            h, hm, em = model.init_state(1)
            while not env.s.done:
                out = model.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                if env.s.discovered:
                    hs.append(h.squeeze(0).clone())
                    ys.append(torch.tensor([
                        float(w["target_slot"]),
                        1.0 if env.s.need_cold_refresh else 0.0,
                        1.0 if env.s.conflict_active else 0.0,
                        float(env.s.step) / 64.0,
                        float(w["ext_budget"] - env.s.ext_used) / 64.0,
                    ], dtype=torch.float32))
                env.step(int(out["action_logits"].argmax(dim=-1).item()))
        return torch.stack(hs), torch.stack(ys)

    X_tr, Y_tr = collect("train", 96)
    X_te, Y_te = collect("test_locked", 64)

    # Fit Ridge linear probe with bias on train
    ones_tr = torch.ones(len(X_tr), 1)
    ones_te = torch.ones(len(X_te), 1)
    A_tr = torch.cat([X_tr, ones_tr], dim=1)
    A_te = torch.cat([X_te, ones_te], dim=1)
    reg = torch.eye(A_tr.shape[1]) * 1.0
    reg[-1, -1] = 1e-4
    W = torch.linalg.solve(A_tr.T @ A_tr + reg, A_tr.T @ Y_tr)
    pred_te = A_te @ W

    # Per-neuron |Pearson r| matrix on held-out test_locked for independence / selectivity
    Xc = X_te - X_te.mean(dim=0, keepdim=True)
    Yc = Y_te - Y_te.mean(dim=0, keepdim=True)
    std_x = Xc.std(dim=0, unbiased=False).clamp_min(1e-6)
    std_y = Yc.std(dim=0, unbiased=False).clamp_min(1e-6)
    corr_abs = ((Xc.T @ Yc) / (len(X_te) * std_x[:, None] * std_y[None, :])).abs()  # [d, 5]

    probe_res = {}
    top_dims_seen: dict[int, list[str]] = {}
    for j, name in enumerate(factor_names):
        y = Y_te[:, j]
        p = pred_te[:, j]
        mae = round(float((p - y).abs().mean().item()), 4)
        var_y = float(((y - y.mean()) ** 2).mean().item())
        r2 = round(1.0 - float(((p - y) ** 2).mean().item()) / max(1e-8, var_y), 4)
        top_dim = int(corr_abs[:, j].argmax().item())
        top_corr = round(float(corr_abs[top_dim, j].item()), 4)
        other_mask = [k for k in range(len(factor_names)) if k != j]
        cross_max = round(float(corr_abs[top_dim, other_mask].max().item()), 4)
        top_dims_seen.setdefault(top_dim, []).append(name)
        entry = {
            "n_test_steps": len(Y_te),
            "test_r2": r2,
            "test_mae": mae,
            "top_component_idx": top_dim,
            "top_component_abs_corr": top_corr,
            "top_component_max_cross_corr": cross_max,
        }
        if j < 3:
            acc = float(((p >= 0.5).float() == (y >= 0.5).float()).float().mean().item())
            entry["test_acc"] = round(acc, 4)
        probe_res[name] = entry

    return {
        "n_train_steps": len(X_tr),
        "n_test_steps": len(X_te),
        "distinct_top_components": len(top_dims_seen),
        "factors": probe_res,
    }


def main() -> int:
    ckpts = PG06 / "runs" / "pg06_campaign" / "checkpoints"
    m_fixed = Pg06Controller(d=48, loops=4, persistent=True)
    m_fixed.load_state_dict(torch.load(ckpts / "persistent_trm_k4_d48.pt", map_location="cpu", weights_only=True))
    m_fixed.eval()

    m_hier = Pg06Controller(d=48, loops=4, persistent=True, hierarchical=True, use_ldt=True, use_clocks=True)
    m_hier.load_state_dict(torch.load(ckpts / "hierarchical_trm_d48.pt", map_location="cpu", weights_only=True))
    m_hier.eval()

    m_ldt = Pg06Controller(d=48, loops=4, persistent=True, use_ldt=True, use_clocks=True, use_episodic_mem=True)
    m_ldt.load_state_dict(torch.load(ckpts / "persistent_trm_ldt_mem_d48.pt", map_location="cpu", weights_only=True))
    m_ldt.eval()

    def collect_onpolicy(split: str, n_w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        hs, obss, exps, ys = [], [], [], []
        for i in range(n_w):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            h, hm, em = m_hier.init_state(1)
            disc_seen = rev_seen = conf_seen = ver_seen = macro_seen = unk_seen = 0.0
            ep_buf = []
            while not env.s.done:
                obs_list = env.obs_vector()
                obs_t = torch.tensor([obs_list], dtype=torch.float32)
                with torch.no_grad():
                    o1 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=1)
                    o4 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=4)
                    h, hm, em = o4["h"], o4["h_macro"], o4["ep_mem"]
                    opt_a = exact_oracle_action(env)
                    p1 = F.softmax(o1["action_logits"], dim=-1)[0, opt_a].item()
                    p4 = F.softmax(o4["action_logits"], dim=-1)[0, opt_a].item()
                if env.s.last_outcome in (1, 2):
                    disc_seen = 1.0
                if env.s.last_outcome == 4:
                    rev_seen = 1.0
                if env.s.last_outcome == 5:
                    conf_seen = 1.0
                if env.s.last_outcome == 6:
                    ver_seen = 1.0
                if env.s.last_outcome == 7:
                    macro_seen = 1.0
                if env.s.last_outcome == 9:
                    unk_seen = 1.0
                exp_vec = torch.tensor(obs_list + [disc_seen, rev_seen, conf_seen, ver_seen, macro_seen, unk_seen], dtype=torch.float32)
                tg = [
                    1.0 if env.s.conflict_active else 0.0,
                    max(0.0, min(1.0, 0.5 + (p4 - p1))),
                    1.0 if env.s.acquired else 0.0,
                    1.0 if not env.s.discovered else 0.3,
                    min(1.0, float(max(0, w["n_subgoals"] - env.s.subgoal_idx)) / 4.0),
                ]
                ep_buf.append((h.squeeze(0).clone(), obs_t.squeeze(0).clone(), exp_vec, tg))
                env.step(int(o4["action_logits"].argmax(dim=-1).item()))
            comp = 1.0 if env.s.accepted else 0.0
            for hh, oo, ee, tg in ep_buf:
                hs.append(hh)
                obss.append(oo)
                exps.append(ee)
                ys.append(torch.tensor(tg + [comp], dtype=torch.float32))
        return torch.stack(hs), torch.stack(obss), torch.stack(exps), torch.stack(ys)

    H_tr, O_tr, E_tr, Y_tr = collect_onpolicy("train", 96)
    H_te, O_te, E_te, Y_te = collect_onpolicy("test_locked", 64)

    # Train 6-target SelfModel on on-policy m_hier rollouts (same data split as baselines)
    torch.manual_seed(7)
    sm = SelfModel06(48)
    opt = torch.optim.AdamW(sm.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(200):
        opt.zero_grad()
        F.mse_loss(torch.sigmoid(sm(H_tr, O_tr)), Y_tr).backward()
        opt.step()
    sm.eval()

    log_head = torch.nn.Linear(O_tr.shape[1], 6)
    exp_head = torch.nn.Linear(E_tr.shape[1], 6)
    opt_log = torch.optim.AdamW(log_head.parameters(), lr=5e-3)
    opt_exp = torch.optim.AdamW(exp_head.parameters(), lr=5e-3)
    for _ in range(200):
        opt_log.zero_grad()
        F.mse_loss(torch.sigmoid(log_head(O_tr)), Y_tr).backward()
        opt_log.step()
        opt_exp.zero_grad()
        F.mse_loss(torch.sigmoid(exp_head(E_tr)), Y_tr).backward()
        opt_exp.step()

    with torch.no_grad():
        emp = Y_tr.mean(dim=0, keepdim=True).expand_as(Y_te)
        preds = {
            "self_model": torch.sigmoid(sm(H_te, O_te)),
            "explicit_state_baseline": torch.sigmoid(exp_head(E_te)),
            "logistic_obs_only": torch.sigmoid(log_head(O_te)),
            "empirical_frequency": emp,
            "constant_0.5": torch.full_like(Y_te, 0.5),
        }

    self_model_detailed = {"n_train_steps": len(Y_tr), "n_test_steps": len(Y_te), "models": {}}
    for m_name, p in preds.items():
        per_target = {}
        briers, maes, eces = [], [], []
        for idx, t_name in enumerate(SELFMODEL_TARGETS):
            b = round(float(((p[:, idx] - Y_te[:, idx]) ** 2).mean().item()), 4)
            m = round(float((p[:, idx] - Y_te[:, idx]).abs().mean().item()), 4)
            e = _ece_10(p[:, idx], Y_te[:, idx])
            per_target[t_name] = {"brier": b, "mae": m, "ece": e}
            briers.append(b)
            maes.append(m)
            eces.append(e)
        self_model_detailed["models"][m_name] = {
            "mean_brier": round(sum(briers) / len(briers), 4),
            "mean_mae": round(sum(maes) / len(maes), 4),
            "mean_ece": round(sum(eces) / len(eces), 4),
            "selective_risk_valid_completion": _selective_risk(p[:, 5], Y_te[:, 5]),
            "per_target": per_target,
        }

    def make_neural_fn(model: Pg06Controller, use_sm: bool = False):
        def fn(env: PgBonsai06Env, st: dict) -> int:
            if st["h"] is None:
                st["h"], st["hm"], st["em"] = model.init_state(1)
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            k_ov = None
            if use_sm:
                with torch.no_grad():
                    sm_p = torch.sigmoid(sm(st["h"], obs_t))[0]
                k_ov = 4 if float(sm_p[1].item()) > 0.515 else 1
            with torch.no_grad():
                out = model.step_forward(obs_t, st["h"], st["hm"], st["em"], ext_step=env.s.step, k_override=k_ov)
            st["passes"] = st.get("passes", 0) + int(out["passes"].item())
            st["h"], st["hm"], st["em"] = out["h"], out["h_macro"], out["ep_mem"]
            return int(out["action_logits"].argmax(dim=-1).item())
        return fn

    routers = [
        eval_policy_resource_vector("exact_oracle", lambda e, _: exact_oracle_action(e)),
        eval_policy_resource_vector("greedy_acquisition", lambda e, _: greedy_acquisition_action(e)),
        eval_policy_resource_vector("fixed_recur_trm_k4", make_neural_fn(m_fixed)),
        eval_policy_resource_vector("macro_lookahead_hier_trm", make_neural_fn(m_hier)),
        eval_policy_resource_vector("selfmodel_adaptive_router", make_neural_fn(m_hier, use_sm=True)),
    ]

    bpd_probes = evaluate_bpd_component_probes(m_ldt)

    # EvalMath power preflight calculation
    n_contrasts = 4
    preflight = {
        "n_contrasts": n_contrasts,
        "alpha": 0.05,
        "min_nulls_required_for_holm_0_05": int((n_contrasts / 0.05)),
        "pg06_pilot_nulls_used": 32,
        "pilot_min_possible_holm_p": round(n_contrasts / 33.0, 4),
    }

    # Powered 96-null confirmation on opposite_slot_donor vs random_subspace_orth
    H_by_slot: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    for i in range(64):
        env = PgBonsai06Env(make_world("test_locked", i))
        h, hm, em = m_ldt.init_state(1)
        while not env.s.done:
            out = m_ldt.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
            h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
            if env.s.step == 2:
                H_by_slot[env.w["target_slot"]].append(h.clone())
                break
            env.step(int(out["action_logits"].argmax(dim=-1).item()))

    def run_iv(mode: str, sd: int) -> float:
        gen = torch.Generator().manual_seed(sd)
        acc = 0
        for i in range(64):
            w = make_world("test_locked", i)
            env = PgBonsai06Env(w)
            h, hm, em = m_ldt.init_state(1)
            while not env.s.done:
                out = m_ldt.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                if env.s.step == 2:
                    if mode == "orth":
                        n_v = torch.randn(h.shape, generator=gen)
                        orth = n_v - ((n_v * h).sum() / h.norm().square().clamp_min(1e-6)) * h
                        h = orth * (h.norm() / orth.norm().clamp_min(1e-6))
                    elif mode == "opp":
                        pool = H_by_slot[1 - w["target_slot"]]
                        h = pool[i % len(pool)].clone()
                    elif mode == "same":
                        pool = H_by_slot[w["target_slot"]]
                        h = pool[(i + 1) % len(pool)].clone()
                env.step(int(out["action_logits"].argmax(dim=-1).item()))
            acc += int(env.s.accepted)
        return float(64 - acc)

    nulls_96 = [run_iv("orth", 2000 + k) for k in range(96)]
    opp_drop = run_iv("opp", 0)
    same_drop = run_iv("same", 0)
    p_opp = empirical_upper_rank_p(opp_drop, nulls_96)
    p_same = empirical_upper_rank_p(same_drop, nulls_96)
    p_adj = holm_adjust([p_opp, p_same])

    out = {
        "peak_rss_mib": peak_rss_mib(),
        "resource_routers": routers,
        "self_model_detailed": self_model_detailed,
        "bpd_component_probes": bpd_probes,
        "evalmath_power_preflight": preflight,
        "powered_96null_donor_contrast": {
            "n_nulls": 96,
            "opp_slot_drop": opp_drop,
            "same_slot_drop": same_drop,
            "orth_null_mean_drop": round(sum(nulls_96) / len(nulls_96), 2),
            "p_opp_raw": round(p_opp, 4),
            "p_same_raw": round(p_same, 4),
            "holm_p_opp": round(p_adj[0], 4),
            "holm_p_same": round(p_adj[1], 4),
        },
    }
    out_p = PG06 / "runs" / "pg06_campaign" / "router_and_power.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
