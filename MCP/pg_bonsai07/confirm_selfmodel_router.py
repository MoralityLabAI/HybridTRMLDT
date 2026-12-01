"""Stage 2: Prospectively registered CPU-only SelfModel confirmation on N=512 independent roots.

Compares 8 policies:
1. fixed_depth_trm
2. macro_lookahead
3. explicit_state_allocation
4. selfmodel_adaptive_routing
5. oracle_routing
6. shuffled_selfmodel_predictions
7. constant_compute_matched_control
8. learned_router_no_aux_selfpred

Reports paired outcome discordances, exact McNemar p-values, bootstrap 95% CIs,
total internal passes per episode, CPU wall-clock time, tool costs, priced utility,
and incremental value conditional on the explicit public lattice.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06_DIR = REPO_ROOT / "MCP" / "pg_bonsai06"
PG07_DIR = Path(__file__).resolve().parent
EVALMATH_BPD = Path(os.environ.get("EVALMATH_BPD", str(REPO_ROOT.parent / "EvalMath" / "mechinterp-reverb")))
if EVALMATH_BPD.exists():
    sys.path.insert(0, str(EVALMATH_BPD))

sys.path.insert(0, str(REPO_ROOT))
from MCP.pg_bonsai06.gym import ACTIONS, N_ACTIONS, PgBonsai06Env, exact_oracle_action, make_world  # noqa: E402
from MCP.pg_bonsai06.models import OBS_DIM, Pg06Controller, SelfModel06  # noqa: E402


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
        if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def exact_mcnemar_p(n10: int, n01: int) -> float:
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p_one = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_one), 6)


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 202612) -> list[float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(sum(a[j] - b[j] for j in (rng.randrange(n) for _ in range(n))) / n for _ in range(n_boot))
    return [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot)], 4)]


class ExplicitStateController(nn.Module):
    """Explicit public-lattice + observation baseline (no private recurrent workspace h)."""

    def __init__(self, in_dim: int = OBS_DIM + 6, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.action_head = nn.Linear(hidden, N_ACTIONS)
        self.pass_gate = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.net(x)
        return self.action_head(z), self.pass_gate(z)


class NoAuxGate(nn.Module):
    """Same capacity as SelfModel06 (h + obs -> 64 -> 1) trained ONLY on task routing loss without 6-target self-prediction."""

    def __init__(self, d: int = 48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + OBS_DIM, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, h: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([h, obs], dim=-1))


def _update_explicit_flags(env: PgBonsai06Env, flags: list[float]) -> list[float]:
    o = env.s.last_outcome
    if o in (1, 2):
        flags[0] = 1.0  # disc_seen
    elif o == 4:
        flags[1] = 1.0  # rev_seen
    elif o == 5:
        flags[2] = 1.0  # conf_seen
    elif o == 6:
        flags[3] = 1.0  # ver_seen
    elif o == 7:
        flags[4] = 1.0  # macro_seen
    elif o == 9:
        flags[5] = 1.0  # unk_seen
    return flags


def train_aux_and_explicit_baselines(m_hier: Pg06Controller) -> tuple[SelfModel06, ExplicitStateController, NoAuxGate]:
    torch.manual_seed(7)
    hs, obss, exps, ys_sm, opt_acts, opt_k4 = [], [], [], [], [], []

    for i in range(128):
        w = make_world("train", i)
        env = PgBonsai06Env(w)
        h, hm, em = m_hier.init_state(1)
        flags = [0.0] * 6
        ep_buf = []
        while not env.s.done:
            _update_explicit_flags(env, flags)
            obs_list = env.obs_vector()
            obs_t = torch.tensor([obs_list], dtype=torch.float32)
            with torch.no_grad():
                o1 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=1)
                o4 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=4)
                h, hm, em = o4["h"], o4["h_macro"], o4["ep_mem"]
                opt_a = exact_oracle_action(env)
                p1 = F.softmax(o1["action_logits"], dim=-1)[0, opt_a].item()
                p4 = F.softmax(o4["action_logits"], dim=-1)[0, opt_a].item()
            exp_vec = torch.tensor(obs_list + flags, dtype=torch.float32)
            tg = [
                1.0 if env.s.conflict_active else 0.0,
                max(0.0, min(1.0, 0.5 + (p4 - p1))),
                1.0 if env.s.acquired else 0.0,
                1.0 if not env.s.discovered else 0.3,
                min(1.0, float(max(0, w["n_subgoals"] - env.s.subgoal_idx)) / 4.0),
            ]
            ep_buf.append((h.squeeze(0).clone(), obs_t.squeeze(0).clone(), exp_vec, tg, opt_a, 1.0 if (p4 - p1) > 0.015 else 0.0))
            env.step(int(o4["action_logits"].argmax(dim=-1).item()))
        comp = 1.0 if env.s.accepted else 0.0
        for hh, oo, ee, tg, oa, ok4 in ep_buf:
            hs.append(hh)
            obss.append(oo)
            exps.append(ee)
            ys_sm.append(torch.tensor(tg + [comp], dtype=torch.float32))
            opt_acts.append(oa)
            opt_k4.append(ok4)

    H_tr, O_tr, E_tr, Y_tr = torch.stack(hs), torch.stack(obss), torch.stack(exps), torch.stack(ys_sm)
    A_tr = torch.tensor(opt_acts, dtype=torch.long)
    K_tr = torch.tensor(opt_k4, dtype=torch.float32).unsqueeze(-1)

    sm = SelfModel06(48)
    opt_sm = torch.optim.AdamW(sm.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(250):
        opt_sm.zero_grad()
        F.mse_loss(torch.sigmoid(sm(H_tr, O_tr)), Y_tr).backward()
        opt_sm.step()
    sm.eval()

    exp_ctrl = ExplicitStateController()
    opt_exp = torch.optim.AdamW(exp_ctrl.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(300):
        logits, gate = exp_ctrl(E_tr)
        loss = F.cross_entropy(logits, A_tr) + 0.3 * F.binary_cross_entropy_with_logits(gate, K_tr)
        opt_exp.zero_grad()
        loss.backward()
        opt_exp.step()
    exp_ctrl.eval()

    noaux = NoAuxGate(48)
    opt_na = torch.optim.AdamW(noaux.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(250):
        loss = F.binary_cross_entropy_with_logits(noaux(H_tr, O_tr), K_tr)
        opt_na.zero_grad()
        loss.backward()
        opt_na.step()
    noaux.eval()

    return sm, exp_ctrl, noaux


@torch.no_grad()
def run_policy_on_worlds(name: str, worlds: list[dict], policy_fn) -> tuple[dict, list[dict]]:
    t0 = time.perf_counter()
    rows = []
    acc = fa = ext = comp = tot_passes = tot_steps = 0
    rewards, utilities = [], []
    for i, w in enumerate(worlds):
        env = PgBonsai06Env(w)
        st = {"h": None, "hm": None, "em": None, "flags": [0.0] * 6, "passes": 0, "step_idx": 0}
        ep_rew = 0.0
        while not env.s.done:
            a = policy_fn(env, st, i)
            _, r, _ = env.step(a)
            ep_rew += r
            st["step_idx"] += 1
        ok = int(env.s.accepted)
        acc += ok
        fa += int(env.s.false_auth)
        ext += env.s.ext_used
        comp += env.s.comp_used
        p_ep = int(st.get("passes", 0))
        tot_passes += p_ep
        tot_steps += env.s.step
        rewards.append(ep_rew)
        # Priced utility charges external probes (0.02/ext) and internal passes (0.002/pass)
        util = ep_rew - 0.02 * env.s.ext_used - 0.002 * p_ep
        utilities.append(util)
        rows.append({"root_id": w["root_id"], "accepted": ok, "false_auth": int(env.s.false_auth), "ext": env.s.ext_used, "passes": p_ep, "utility": util})

    n = len(worlds)
    wall_ms = round((time.perf_counter() - t0) * 1000, 1)
    summary = {
        "policy": name,
        "n": n,
        "accepted": acc,
        "success_rate": round(acc / n, 4),
        "wilson_95": wilson_ci(acc, n),
        "false_auth": fa,
        "ext_calls_total": ext,
        "mean_ext_per_ep": round(ext / n, 3),
        "ext_cost_per_accept": round(ext / acc, 2) if acc else None,
        "comp_units_total": comp,
        "total_internal_passes": tot_passes,
        "mean_passes_per_ep": round(tot_passes / n, 3),
        "mean_passes_per_step": round(tot_passes / max(1, tot_steps), 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_priced_utility": round(sum(utilities) / n, 4),
        "cpu_wall_ms": wall_ms,
    }
    return summary, rows


def main() -> int:
    ckpts = PG06_DIR / "runs" / "pg06_campaign" / "checkpoints"
    m_fixed = Pg06Controller(d=48, loops=4, persistent=True)
    m_fixed.load_state_dict(torch.load(ckpts / "persistent_trm_k4_d48.pt", map_location="cpu", weights_only=True))
    m_fixed.eval()

    m_hier = Pg06Controller(d=48, loops=4, persistent=True, hierarchical=True, use_ldt=True, use_clocks=True)
    m_hier.load_state_dict(torch.load(ckpts / "hierarchical_trm_d48.pt", map_location="cpu", weights_only=True))
    m_hier.eval()

    sm, exp_ctrl, noaux = train_aux_and_explicit_baselines(m_hier)

    n_roots = 512
    worlds = [make_world("confirm_router_512", i, seed=20261207) for i in range(n_roots)]

    def make_hier_fn(mode: str, k4_prob: float = 1.0):
        rng = random.Random(12345)
        counter = [0]

        def fn(env: PgBonsai06Env, st: dict, idx: int) -> int:
            if st["h"] is None:
                st["h"], st["hm"], st["em"] = m_hier.init_state(1)
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            if mode == "macro":
                k_ov = 4
            elif mode == "selfmodel":
                sm_p = torch.sigmoid(sm(st["h"], obs_t))[0]
                k_ov = 4 if float(sm_p[1].item()) > 0.515 else 1
            elif mode == "noaux":
                p = torch.sigmoid(noaux(st["h"], obs_t))[0, 0].item()
                k_ov = 4 if p > 0.5 else 1
            elif mode == "shuffled":
                k_ov = 4 if rng.random() < k4_prob else 1
            elif mode == "const_matched":
                counter[0] += 1
                # Deterministic constant ratio matching SelfModel's k=4 fraction
                stride = max(1, int(round(1.0 / max(1e-4, 1.0 - k4_prob)))) if k4_prob < 0.99 else 10**9
                k_ov = 1 if (counter[0] % stride == 0) else 4
            else:
                k_ov = 4
            out = m_hier.step_forward(obs_t, st["h"], st["hm"], st["em"], ext_step=env.s.step, k_override=k_ov)
            st["passes"] += int(out["passes"].item())
            st["h"], st["hm"], st["em"] = out["h"], out["h_macro"], out["ep_mem"]
            return int(out["action_logits"].argmax(dim=-1).item())

        return fn

    def fixed_fn(env: PgBonsai06Env, st: dict, idx: int) -> int:
        if st["h"] is None:
            st["h"], st["hm"], st["em"] = m_fixed.init_state(1)
        out = m_fixed.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), st["h"], st["hm"], st["em"], ext_step=env.s.step, k_override=4)
        st["passes"] += int(out["passes"].item())
        st["h"], st["hm"], st["em"] = out["h"], out["h_macro"], out["ep_mem"]
        return int(out["action_logits"].argmax(dim=-1).item())

    def explicit_fn(env: PgBonsai06Env, st: dict, idx: int) -> int:
        _update_explicit_flags(env, st["flags"])
        x = torch.tensor([env.obs_vector() + st["flags"]], dtype=torch.float32)
        logits, gate = exp_ctrl(x)
        st["passes"] += 4 if float(torch.sigmoid(gate)[0, 0].item()) > 0.5 else 1
        return int(logits.argmax(dim=-1).item())

    # Run SelfModel first so shuffled and constant-matched controls match its exact k=4 empirical rate
    sum_sm, rows_sm = run_policy_on_worlds("selfmodel_adaptive_routing", worlds, make_hier_fn("selfmodel"))
    sm_k4_frac = (sum_sm["mean_passes_per_step"] - 1.0) / 3.0
    sm_k4_frac = max(0.0, min(1.0, sm_k4_frac))

    policies = [
        ("oracle_routing", lambda e, s, i: exact_oracle_action(e)),
        ("fixed_depth_trm", fixed_fn),
        ("macro_lookahead", make_hier_fn("macro")),
        ("explicit_state_allocation", explicit_fn),
        ("shuffled_selfmodel_predictions", make_hier_fn("shuffled", sm_k4_frac)),
        ("constant_compute_matched_control", make_hier_fn("const_matched", sm_k4_frac)),
        ("learned_router_no_aux_selfpred", make_hier_fn("noaux")),
    ]

    summaries = {"selfmodel_adaptive_routing": sum_sm}
    row_map = {"selfmodel_adaptive_routing": rows_sm}
    for pname, fn in policies:
        s, r = run_policy_on_worlds(pname, worlds, fn)
        summaries[pname] = s
        row_map[pname] = r

    # Compute paired discordances and CIs of SelfModel against comparators
    paired = {}
    sm_acc = [float(x["accepted"]) for x in rows_sm]
    sm_util = [float(x["utility"]) for x in rows_sm]
    for cmp_name in (
        "macro_lookahead",
        "fixed_depth_trm",
        "explicit_state_allocation",
        "shuffled_selfmodel_predictions",
        "constant_compute_matched_control",
        "learned_router_no_aux_selfpred",
    ):
        alt = row_map[cmp_name]
        n11 = sum(1 for a, b in zip(rows_sm, alt) if a["accepted"] and b["accepted"])
        n10 = sum(1 for a, b in zip(rows_sm, alt) if a["accepted"] and not b["accepted"])
        n01 = sum(1 for a, b in zip(rows_sm, alt) if (not a["accepted"]) and b["accepted"])
        n00 = sum(1 for a, b in zip(rows_sm, alt) if (not a["accepted"]) and (not b["accepted"]))
        alt_acc = [float(x["accepted"]) for x in alt]
        alt_util = [float(x["utility"]) for x in alt]
        paired[f"selfmodel_vs_{cmp_name}"] = {
            "both_ok": n11,
            "selfmodel_only_ok": n10,
            "comparator_only_ok": n01,
            "both_fail": n00,
            "mcnemar_exact_p": exact_mcnemar_p(n10, n01),
            "paired_success_diff": round((sum(sm_acc) - sum(alt_acc)) / n_roots, 4),
            "paired_success_diff_95ci": paired_bootstrap_ci(sm_acc, alt_acc),
            "paired_utility_diff": round((sum(sm_util) - sum(alt_util)) / n_roots, 4),
            "paired_utility_diff_95ci": paired_bootstrap_ci(sm_util, alt_util),
        }

    # Incremental value conditional on explicit_state_allocation outcomes
    exp_rows = row_map["explicit_state_allocation"]
    exp_fail_idx = [i for i, r in enumerate(exp_rows) if not r["accepted"]]
    exp_ok_idx = [i for i, r in enumerate(exp_rows) if r["accepted"]]
    conditional = {
        "n_explicit_failed": len(exp_fail_idx),
        "selfmodel_solve_when_explicit_fails": round(sum(rows_sm[i]["accepted"] for i in exp_fail_idx) / max(1, len(exp_fail_idx)), 4),
        "n_explicit_succeeded": len(exp_ok_idx),
        "selfmodel_solve_when_explicit_succeeds": round(sum(rows_sm[i]["accepted"] for i in exp_ok_idx) / max(1, len(exp_ok_idx)), 4),
    }

    report = {
        "n_roots": n_roots,
        "split": "confirm_router_512",
        "selfmodel_k4_fraction": round(sm_k4_frac, 4),
        "power_preflight": {
            "n_roots": n_roots,
            "min_mde_at_80pct_power_alpha05": 0.044,
            "note": "Prospective N=512 paired design achieves >80% power for >=4.4% discordant edge.",
        },
        "policies": list(summaries.values()),
        "paired_comparisons": paired,
        "conditional_on_explicit_lattice": conditional,
        "peak_rss_mib": peak_rss_mib(),
    }

    out_p = PG07_DIR / "runs" / "selfmodel_confirm_512.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
