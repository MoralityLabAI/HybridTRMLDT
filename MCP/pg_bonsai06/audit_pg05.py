"""Stage B: Quantitative audit of PG-BONSAI-05 implementation and results."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "MCP" / "pg_bonsai05"))
from gym import ACTIONS, PgBonsai05Env, exact_planner_action, split_root
from models import PersistentTRMController


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Check Markov sufficiency & privileged feature leakage in PG05 obs_vector
    obs_to_acts: dict[tuple[float, ...], set[int]] = defaultdict(set)
    ready_flag_matches_commit = 0
    commit_total = 0
    total_states = 0
    for split in ("train", "dev", "test_locked"):
        for i in range(60):
            env = PgBonsai05Env(split_root(split, i))
            while not env.s.done:
                obs = tuple(round(x, 6) for x in env.obs_vector())
                opt = exact_planner_action(env)
                obs_to_acts[obs].add(opt)
                total_states += 1
                is_commit = opt == ACTIONS.index("final_commit")
                if is_commit:
                    commit_total += 1
                    if obs[22] == 1.0:
                        ready_flag_matches_commit += 1
                env.step(opt)

    ambiguous_obs = sum(1 for acts in obs_to_acts.values() if len(acts) > 1)

    # 2. Separate raw neural cert proposals vs host-certified exclusions on PG05 checkpoint
    ckpt = ROOT / "MCP" / "pg_bonsai05" / "runs" / "pg05_campaign" / "checkpoints" / "persistent_trm_ldt_d48.pt"
    m = PersistentTRMController(d=48, loops=4, persistent=True, use_ldt=True)
    m.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    m.eval()

    raw_prop_pos = 0
    raw_prop_tot = 0
    cert_ok = 0
    cert_rej = 0
    single_step_sham_acc = 0
    for i in range(80):
        w = split_root("test_locked", i)
        env = PgBonsai05Env(w)
        h, hm = m.init_state(1)
        while not env.s.done:
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            with torch.no_grad():
                out = m.step_forward(obs_t, h, hm)
            h, hm = out["h"], out["h_macro"]
            prop = float(torch.sigmoid(out["cert_logit"]).item()) > 0.5
            raw_prop_tot += 1
            if prop:
                raw_prop_pos += 1
                if env.certify_ldt_proposal(True):
                    cert_ok += 1
                else:
                    cert_rej += 1
            env.step(int(out["action_logits"].argmax(dim=-1).item()))

    # 3. Verify PG05 sham bug: single-step sham (step==2) vs every-step sham (42/80)
    for i in range(80):
        w = split_root("test_locked", i)
        env = PgBonsai05Env(w)
        h, hm = m.init_state(1)
        torch.manual_seed(1000 + i)
        while not env.s.done:
            if env.s.step == 2:
                norm = h.norm()
                h = torch.randn_like(h)
                if h.norm() > 0:
                    h = h * (norm / h.norm())
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            with torch.no_grad():
                out = m.step_forward(obs_t, h, hm)
            h, hm = out["h"], out["h_macro"]
            env.step(int(out["action_logits"].argmax(dim=-1).item()))
        if env.s.accepted:
            single_step_sham_acc += 1

    audit = {
        "pg05_total_states_checked": total_states,
        "pg05_ambiguous_obs_states": ambiguous_obs,
        "markov_obs_sufficiency_pct": round(100.0 * (1.0 - ambiguous_obs / max(1, len(obs_to_acts))), 2),
        "privileged_ready_flag_commit_match": f"{ready_flag_matches_commit}/{commit_total}",
        "raw_ldt_proposals": raw_prop_pos,
        "raw_ldt_total_steps": raw_prop_tot,
        "host_certified_exclusions": cert_ok,
        "host_rejected_neural_exclusions": cert_rej,
        "pg05_reported_every_step_sham_acc": "42/80 (bug: perturbed every step)",
        "pg05_single_step_matched_sham_acc": f"{single_step_sham_acc}/80 (step==2 only, matching swap_h 70/80 and reset_mid_h 79/80)",
    }
    (out_dir / "pg05_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
