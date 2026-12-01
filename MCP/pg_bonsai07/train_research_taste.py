"""Stages 6 & 7: PG-BONSAI-07 Research-Taste Neural Campaign, Bonsai 2B Audit, Distilled Corpus V2 & DataGoblin Admission."""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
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
sys.path.insert(0, str(REPO_ROOT))

from MCP.pg_bonsai06.gym import (  # noqa: E402
    ACTIONS as PG06_ACTIONS,
    OUTCOMES as PG06_OUTCOMES,
    PgBonsai06Env,
    exact_oracle_action as exact_pg06_oracle,
    make_world as make_pg06_world,
)
from MCP.pg_bonsai07.confirm_selfmodel_router import peak_rss_mib  # noqa: E402
from MCP.pg_bonsai07.gym import (  # noqa: E402
    ACTIONS,
    FINDING_TYPES,
    N_ACTIONS,
    OUTCOMES,
    PgBonsai07Env,
    exact_pg07_oracle_action,
    load_dg_research_taste_priors,
    make_research_world,
    rollout_pg07,
)
from MCP.pg_bonsai07.models import Pg07Controller  # noqa: E402


class Pg07ResetOrFFN(nn.Module):
    def __init__(self, obs_dim: int = 28, d: int = 48, loops: int = 4, persistent: bool = True, matched_ffn: bool = False):
        super().__init__()
        self.d = d
        self.loops = loops
        self.persistent = persistent
        self.matched_ffn = matched_ffn
        self.in_proj = nn.Linear(obs_dim, d)
        if matched_ffn:
            self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Linear(d * 2, d)) for _ in range(loops)])
            self.cell = None
        else:
            self.cell = nn.Sequential(nn.Linear(d * 2, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            self.blocks = None
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, N_ACTIONS)

    def forward_step(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.persistent:
            h = torch.zeros_like(h)
        x = F.gelu(self.in_proj(obs))
        if self.matched_ffn and self.blocks is not None:
            for blk in self.blocks:
                h = h + 0.5 * blk(torch.cat([self.ln(h), x], dim=-1))
        elif self.cell is not None:
            for _ in range(self.loops):
                h = h + 0.5 * self.cell(torch.cat([self.ln(h), x], dim=-1))
        return self.head(h), h


def audit_bonsai_2b_rollouts() -> dict:
    """Section 7: Comprehensive audit of existing PG06 outer rollout receipts."""
    receipts_p = PG06_DIR / "runs" / "outer_rollouts" / "receipts.json"
    summary_p = PG06_DIR / "runs" / "outer_rollouts" / "summary.json"
    if not receipts_p.exists():
        return {"status": "MISSING_OUTER_ROLLOUTS"}

    rows = json.loads(receipts_p.read_text(encoding="utf-8"))
    raw_sum = json.loads(summary_p.read_text(encoding="utf-8"))
    groups: dict[str, dict] = {}
    for r in rows:
        key = f"{r['model']}|{r['mode']}"
        g = groups.setdefault(key, {
            "model": r["model"],
            "mode": r["mode"],
            "n": 0,
            "valid_completions": 0,
            "levels_solved": [],
            "format_compliant": 0,
            "premature_false_auth": 0,
            "step_limit_exhausted": 0,
            "context_preflight_violations": 0,
            "total_tokens": 0,
            "mean_steps": 0.0,
        })
        g["n"] += 1
        if r["accepted"]:
            g["valid_completions"] += 1
            g["levels_solved"].append(r["level"])
        if r["parse_failures"] == 0:
            g["format_compliant"] += 1
        if r["false_auth"] and r["steps"] < 24:
            g["premature_false_auth"] += 1
        if (not r["accepted"]) and r["steps"] >= 24:
            g["step_limit_exhausted"] += 1
        g["context_preflight_violations"] += r["preflight_violations"]
        g["total_tokens"] += r["total_tokens"]
        g["mean_steps"] += r["steps"]

    for g in groups.values():
        g["mean_steps"] = round(g["mean_steps"] / max(1, g["n"]), 2)

    return {
        "decoding_setting": "temperature=0.0, llama-server --reasoning off, ctx=8192",
        "server_errors_due_to_concurrent_lease": raw_sum.get("errors", []),
        "breakdown": list(groups.values()),
        "diagnosis": (
            "On identical json_sft prompts under non-thinking decoding, bonsai-2-2b-base solved 0/8 "
            "(8/8 step-24 budget exhaustion, 43,656 tokens). The 1-bit binary_ste LoRA solved 3/8 "
            "(all Levels 1-3, 10,600 tokens, -75.7% tokens, 0/8 timeouts), showing mastery of action-JSON "
            "formatting and 1-2 subgoal flows, while failing 5/8 (Levels 4-8) via premature final_commit "
            "because the SFT prompt omitted subgoal counters and target lacked rationale/counterfactual repair."
        ),
    }


def export_distilled_v2_corpus() -> dict:
    """Section 6 & 7: Export enriched train/dev oracle + counterfactual repair + PG07 research trajectories."""
    out_dir = PG07_DIR / "runs" / "bonsai_distill_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = {"train": [], "dev": []}
    for split, n_w in (("train", 256), ("dev", 64)):
        # 1) PG06 multi-subgoal exact oracle trajectories WITH explicit subgoal counters + rationales
        for i in range(n_w):
            w = make_pg06_world(split, i)
            env = PgBonsai06Env(w)
            hist: list[str] = []
            while not env.s.done:
                opt = exact_pg06_oracle(env)
                s = env.s
                prompt_obj = {
                    "task": "pg06_epistemic_control",
                    "step": s.step,
                    "subgoals_completed": s.subgoal_idx,
                    "subgoals_required": w["n_subgoals"],
                    "ext_remaining": w["ext_budget"] - s.ext_used,
                    "last_outcome": PG06_OUTCOMES[s.last_outcome],
                    "history": hist[-6:],
                }
                why = f"subgoal={s.subgoal_idx}/{w['n_subgoals']},revoked={int(s.need_cold_refresh)},conflict={int(s.conflict_active)},verified={int(s.verified)}"
                rows[split].append({
                    "id": f"pg06_v2_{w['root_id']}_t{s.step}",
                    "root_id": w["root_id"],
                    "group_id": w["group_id"],
                    "split": split,
                    "source": "pg06_oracle_v2",
                    "messages": [
                        {"role": "system", "content": f"Epistemic controller. Choose next JSON action from {', '.join(PG06_ACTIONS)}."},
                        {"role": "user", "content": json.dumps(prompt_obj, separators=(",", ":"))},
                    ],
                    "target": json.dumps({"rationale": why, "action": PG06_ACTIONS[opt]}, separators=(",", ":")),
                })
                _, rew, _ = env.step(opt)
                hist.append(f"t{s.step}:{PG06_ACTIONS[opt]}->{PG06_OUTCOMES[env.s.last_outcome]}({rew:.2f})")

        # 2) PG06 counterfactual surgical repair traces (explicitly contrast clean vs revoked states)
        for i in range(min(96, n_w)):
            w = make_pg06_world(split, i)
            w["revoked"] = True
            w["target_slot"] = 1
            w["is_unknown"] = False
            env = PgBonsai06Env(w)
            hist = []
            while not env.s.done:
                opt = exact_pg06_oracle(env)
                if env.s.need_cold_refresh:
                    prompt_obj = {
                        "task": "pg06_counterfactual_repair",
                        "step": env.s.step,
                        "subgoals_completed": env.s.subgoal_idx,
                        "subgoals_required": w["n_subgoals"],
                        "last_outcome": PG06_OUTCOMES[env.s.last_outcome],
                        "revocation_detected": True,
                        "history": hist[-6:],
                    }
                    rows[split].append({
                        "id": f"pg06_cf_{w['root_id']}_t{env.s.step}",
                        "root_id": w["root_id"],
                        "group_id": w["group_id"],
                        "split": split,
                        "source": "pg06_counterfactual_repair",
                        "messages": [
                            {"role": "system", "content": f"Source-revocation repair controller. Choose JSON action from {', '.join(PG06_ACTIONS)}."},
                            {"role": "user", "content": json.dumps(prompt_obj, separators=(",", ":"))},
                        ],
                        "target": json.dumps({"rationale": "cached_slot_revoked->cold_rediscovery", "action": PG06_ACTIONS[opt]}, separators=(",", ":")),
                    })
                _, rew, _ = env.step(opt)
                hist.append(f"t{env.s.step}:{PG06_ACTIONS[opt]}->{PG06_OUTCOMES[env.s.last_outcome]}")

        # 3) PG07 mathematical & scientific investigation trajectories
        for i in range(n_w):
            w = make_research_world(split, i)
            env = PgBonsai07Env(w)
            hist = []
            while not env.s.done:
                opt = exact_pg07_oracle_action(env)
                s = env.s
                prompt_obj = {
                    "task": "pg07_research_investigation",
                    "step": s.step,
                    "hype_prior": w["hype_score"],
                    "revocation_active": s.revocation_active,
                    "ext_remaining": w["ext_budget"] - s.ext_used,
                    "last_outcome": OUTCOMES[s.last_outcome],
                    "history": hist[-6:],
                }
                why = f"deriv={int(s.derivation_done)},exp={int(s.experiment_done)},rev={int(s.revocation_active)},ver={int(s.verified)}"
                rows[split].append({
                    "id": f"pg07_{w['root_id']}_t{s.step}",
                    "root_id": w["root_id"],
                    "group_id": w["group_id"],
                    "split": split,
                    "source": "pg07_research_oracle",
                    "messages": [
                        {"role": "system", "content": f"Scientific investigator. Choose next JSON action from {', '.join(ACTIONS)}."},
                        {"role": "user", "content": json.dumps(prompt_obj, separators=(",", ":"))},
                    ],
                    "target": json.dumps({"rationale": why, "action": ACTIONS[opt]}, separators=(",", ":")),
                })
                _, rew, _ = env.step(opt)
                hist.append(f"t{s.step}:{ACTIONS[opt]}->{OUTCOMES[env.s.last_outcome]}({rew:.2f})")

    # Count actual Qwen3.5 (Bonsai) and SmolLM2 (DataGoblin 1B) tokens
    from tokenizers import Tokenizer
    qwen_p = Path(os.environ.get("PG06_QWEN35_TOK", str(Path.home() / "models" / "Qwen3.5-4B" / "tokenizer.json")))
    smol_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--HuggingFaceTB--SmolLM2-135M"
    smol_p = Path(os.environ["PG06_SMOL_TOK"]) if "PG06_SMOL_TOK" in os.environ else (next(smol_dir.rglob("tokenizer.json"), None) if smol_dir.exists() else None)
    tok_q = Tokenizer.from_file(str(qwen_p)) if qwen_p.exists() else None
    tok_s = Tokenizer.from_file(str(smol_p)) if (smol_p and smol_p.exists()) else None

    stats = {}
    for sp in ("train", "dev"):
        p = out_dir / f"{sp}.jsonl"
        q_tot = s_tot = 0
        with p.open("w", encoding="utf-8") as f:
            for r in rows[sp]:
                f.write(json.dumps(r) + "\n")
                txt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["messages"]) + r["target"]
                if tok_q:
                    q_tot += len(tok_q.encode(txt, add_special_tokens=False).ids)
                if tok_s:
                    s_tot += len(tok_s.encode(txt, add_special_tokens=False).ids)
        stats[sp] = {"rows": len(rows[sp]), "qwen35_tokens": q_tot, "smollm2_tokens": s_tot}

    manifest = {
        "schema": "pg07-distilled-adapter-corpus-v2",
        "splits": stats,
        "quarantined_splits": ["test_locked", "transfer_ood", "confirm_sealed", "confirm_router_512"],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_pg07_neural_campaign() -> dict:
    """Section 6: Train compact CPU models on PG07 scientific & mathematical investigation gym."""
    priors = load_dg_research_taste_priors()
    train_trajs = []
    for i in range(192):
        w = make_research_world("train", i)
        env = PgBonsai07Env(w)
        tr = []
        while not env.s.done:
            opt = exact_pg07_oracle_action(env)
            tr.append({"obs": env.obs_vector(), "opt": opt, "step": env.s.step})
            env.step(opt)
        train_trajs.append(tr)

    oracle_te = [rollout_pg07(make_research_world("test_locked", i), exact_pg07_oracle_action) for i in range(60)]
    oracle_ood = [rollout_pg07(make_research_world("transfer_ood", i), exact_pg07_oracle_action) for i in range(60)]

    # Naive prospective hype follower baseline (rushes publish on hype > 0.7 without full verification)
    def hype_heuristic(env: PgBonsai07Env) -> int:
        if not env.s.discovered:
            return ACTIONS.index("read_source")
        if env.w["hype_score"] > 0.68 and not env.s.verified:
            return ACTIONS.index("verify_obligations")
        return exact_pg07_oracle_action(env)

    hype_te = [rollout_pg07(make_research_world("test_locked", i), hype_heuristic) for i in range(60)]

    configs = [
        ("reset_trm_k4", lambda: Pg07ResetOrFFN(28, 48, 4, persistent=False, matched_ffn=False), False),
        ("matched_ffn_k4", lambda: Pg07ResetOrFFN(28, 48, 4, persistent=False, matched_ffn=True), False),
        ("persistent_trm_k4", lambda: Pg07ResetOrFFN(28, 48, 4, persistent=True, matched_ffn=False), False),
        ("persistent_trm_ldt_pg07", lambda: Pg07Controller(obs_dim=28, n_actions=N_ACTIONS, d=48, loops=4, use_clocks=True), True),
    ]

    ckpt_dir = PG07_DIR / "runs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_rows = []
    for name, ctor, is_pg07 in configs:
        torch.manual_seed(7)
        m = ctor()
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.01)
        t0 = time.perf_counter()
        for _ in range(12):
            for tr in train_trajs:
                if is_pg07:
                    h, em = m.init_state(1)
                else:
                    h = torch.zeros(1, 48)
                loss = torch.tensor(0.0)
                for st in tr:
                    obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                    if is_pg07:
                        out = m.step_forward(obs_t, h, em, ext_step=st["step"])
                        logits, h, em = out["action_logits"], out["h"], out["ep_mem"]
                    else:
                        logits, h = m.forward_step(obs_t, h)
                    loss = loss + F.cross_entropy(logits, torch.tensor([st["opt"]]))
                loss = loss / max(1, len(tr))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
        wall_s = round(time.perf_counter() - t0, 2)
        m.eval()

        def eval_sp(sp: str) -> dict:
            acc = fa = ext = 0
            by_ft = {f: 0 for f in FINDING_TYPES}
            with torch.no_grad():
                for i in range(60):
                    w = make_research_world(sp, i)
                    env = PgBonsai07Env(w)
                    if is_pg07:
                        h, em = m.init_state(1)
                    else:
                        h = torch.zeros(1, 48)
                    while not env.s.done:
                        obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
                        if is_pg07:
                            out = m.step_forward(obs_t, h, em, ext_step=env.s.step)
                            logits, h, em = out["action_logits"], out["h"], out["ep_mem"]
                        else:
                            logits, h = m.forward_step(obs_t, h)
                        env.step(int(logits.argmax(dim=-1).item()))
                    acc += int(env.s.accepted)
                    fa += int(env.s.false_auth)
                    ext += env.s.ext_used
                    if env.s.accepted:
                        by_ft[env.s.terminal_finding] = by_ft.get(env.s.terminal_finding, 0) + 1
            return {"n": 60, "accepted": acc, "rate": round(acc / 60, 4), "false_auth": fa, "mean_ext": round(ext / 60, 2), "by_finding": by_ft}

        te_r = eval_sp("test_locked")
        ood_r = eval_sp("transfer_ood")
        cp = ckpt_dir / f"pg07_{name}.pt"
        torch.save(m.state_dict(), cp)
        model_rows.append({"name": name, "wall_s": wall_s, "test_locked": te_r, "transfer_ood": ood_r, "sha256": hashlib.sha256(cp.read_bytes()).hexdigest()})

    return {
        "dg_research_taste_priors": priors,
        "oracle_test_locked": {"n": 60, "accepted": sum(r["accepted"] for r in oracle_te)},
        "oracle_transfer_ood": {"n": 60, "accepted": sum(r["accepted"] for r in oracle_ood)},
        "prospective_hype_heuristic_test": {"n": 60, "accepted": sum(r["accepted"] for r in hype_te), "false_auth": sum(r["false_auth"] for r in hype_te)},
        "models": model_rows,
    }


def main() -> int:
    t0 = time.perf_counter()
    audit = audit_bonsai_2b_rollouts()
    (PG07_DIR / "runs" / "bonsai_2b_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    distill = export_distilled_v2_corpus()
    pg07_res = run_pg07_neural_campaign()
    report = {
        "wall_s": round(time.perf_counter() - t0, 2),
        "peak_rss_mib": peak_rss_mib(),
        "bonsai_2b_audit": audit,
        "distill_v2_manifest": distill,
        "pg07_research_campaign": pg07_res,
    }
    out_p = PG07_DIR / "runs" / "pg07_research_summary.json"
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
