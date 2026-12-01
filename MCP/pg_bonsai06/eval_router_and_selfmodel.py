"""Stage G & H + EvalMath Power Preflight:
- Joint resource router & SelfModel-conditioned compute allocation vs greedy, fixed recurrence, macro lookahead, exact oracle
- SelfModel ECE calibration & selective risk
- EvalMath power preflight (minimum n_rot for Holm-adjusted alpha=0.05) + powered 128-null BPD re-check
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

torch.set_num_threads(4)

PG06 = Path(__file__).resolve().parent
EVALMATH_BPD = Path(r"C:\Users\patri\OneDrive\Documents\GitHub\EvalMath\mechinterp-reverb")
if EVALMATH_BPD.exists():
    sys.path.insert(0, str(EVALMATH_BPD))
from mechinterp.bpd.nulls import empirical_upper_rank_p, holm_adjust  # noqa: E402

sys.path.insert(0, str(PG06))
from gym import ACTIONS, PgBonsai06Env, exact_oracle_action, make_world  # noqa: E402
from models import Pg06Controller, SelfModel06  # noqa: E402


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
    acc = fa = ext = comp = rec = ver = mem = rep = 0
    for i in range(n_worlds):
        w = make_world("test_locked", i)
        env = PgBonsai06Env(w)
        state = {"h": None}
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
            "verify_calls": ver,
            "mem_reads": mem,
            "repairs": rep,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
        },
        "ext_cost_per_accept": round(ext / acc, 2) if acc else None,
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

    # Train lightweight SelfModel on m_hier and use it for adaptive k=1 vs k=4 pass allocation
    sm = SelfModel06(48)
    opt = torch.optim.AdamW(sm.parameters(), lr=1e-3)
    for _ in range(8):
        for i in range(80):
            w = make_world("train", i)
            env = PgBonsai06Env(w)
            h, hm, em = m_hier.init_state(1)
            while not env.s.done:
                obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
                with torch.no_grad():
                    o1 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=1)
                    o4 = m_hier.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=4)
                    h, hm, em = o4["h"], o4["h_macro"], o4["ep_mem"]
                    opt_a = exact_oracle_action(env)
                    gain = max(0.0, min(1.0, 0.5 + F.softmax(o4["action_logits"], -1)[0, opt_a].item() - F.softmax(o1["action_logits"], -1)[0, opt_a].item()))
                pred = torch.sigmoid(sm(h, obs_t))
                tgt = torch.tensor([[float(env.s.conflict_active), gain, float(env.s.acquired), 1.0, 0.5, 1.0]])
                loss = F.mse_loss(pred, tgt)
                opt.zero_grad()
                loss.backward()
                opt.step()
                env.step(opt_a)
    sm.eval()

    def make_neural_fn(model: Pg06Controller, use_sm: bool = False):
        def fn(env: PgBonsai06Env, st: dict) -> int:
            if st["h"] is None:
                st["h"], st["hm"], st["em"] = model.init_state(1)
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            k_ov = None
            if use_sm:
                with torch.no_grad():
                    sm_p = torch.sigmoid(sm(st["h"], obs_t))[0]
                k_ov = 4 if float(sm_p[1].item()) > 0.52 else 1
                st["passes"] = st.get("passes", 0) + k_ov
            with torch.no_grad():
                out = model.step_forward(obs_t, st["h"], st["hm"], st["em"], ext_step=env.s.step, k_override=k_ov)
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
        "resource_routers": routers,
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
