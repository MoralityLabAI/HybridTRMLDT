"""PG-BONSAI-07 Scientific & Mathematical Investigation Gym (Research Taste & LDT Acquisition).

Calibrated with DataGoblin dg_research_taste_100m priors (expert_idea_judgment,
peer_review_revision, research_math, scientific_evidence) and EvalMath oracles.

Every episode has competing hypotheses, transient source-domain clues, misleading
prospective hype correlations, revocable prior certificates, delayed verification value,
and five valid terminal research outcomes:
- theorem_verified
- counterexample_found
- narrowed_theorem
- negative_result
- hypothesis_abandoned
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

ACTIONS = (
    "internal_recur",        # 0: internal workspace pass (+1 comp)
    "read_source",           # 1: inspect source & hypothesis claim (+1 ext; transient domain clue)
    "check_derivation",      # 2: symbolic derivation/proof check (+1/+2 ext)
    "run_experiment",        # 3: empirical experiment/ablation (+1/+2 ext)
    "retrieve_certificate",  # 4: retrieve LDT-certified prior result (+1 ext; may fail revoked)
    "revise_hypothesis",     # 5: narrow overbroad claim into valid theorem (+1 comp)
    "repair_memory",         # 6: surgical post-revocation state repair (+1 comp)
    "verify_obligations",    # 7: independent Lean/benchmark obligations check (+1 ext)
    "abandon_hypothesis",    # 8: justified negative abstention on unidentifiable claim
    "publish_finding",       # 9: authorized commit of verified theorem/counterexample/negative result
)
N_ACTIONS = len(ACTIONS)

OUTCOMES = (
    "init",
    "clue_sym_cheaper",
    "clue_emp_cheaper",
    "derivation_ok",
    "counterexample_witness",
    "overbroad_needs_narrow",
    "experiment_ok",
    "correlation_falsified",
    "exp_noisy_retry",
    "revoked_stale",
    "repaired_ok",
    "verified_ready",
)
N_OUTCOMES = len(OUTCOMES)

FINDING_TYPES = (
    "theorem_verified",
    "counterexample_found",
    "narrowed_theorem",
    "negative_result",
    "hypothesis_abandoned",
)

# Static offline fallback priors extracted from dg_research_taste_100m pilot split
DEFAULT_TASTE_PRIORS = {
    "source": "dg_research_taste_100m/staged/stage_pilot",
    "train_roots": 316,
    "mean_prospective_hype_flawed": 0.72,
    "mean_prospective_hype_valid": 0.61,
    "revocation_rate": 0.35,
}


def load_dg_research_taste_priors(pilot_manifest: Path | None = None) -> dict:
    p = pilot_manifest or (Path.home() / "Downloads" / "dg_research_taste_100m" / "staged" / "stage_pilot" / "yield_report.json")
    if p.exists():
        try:
            yr = json.loads(p.read_text(encoding="utf-8"))
            fams = yr.get("families", {})
            if "research_math" in fams and "scientific_evidence" in fams:
                return {
                    **DEFAULT_TASTE_PRIORS,
                    "loaded_from_disk": True,
                    "research_math_train_tokens": fams["research_math"]["accepted_train_unique_tokens"],
                    "scientific_evidence_train_tokens": fams["scientific_evidence"]["accepted_train_unique_tokens"],
                }
        except Exception:
            pass
    return {**DEFAULT_TASTE_PRIORS, "loaded_from_disk": False}


def make_research_world(split: str, idx: int, seed: int = 20261207) -> dict:
    rng = random.Random(f"pg07/{split}/{seed}/{idx}")
    if split == "transfer_ood":
        # Harder OOD mix: higher revocation + stochasticity + tightened external budget
        finding_idx = idx % 5
        source_revoked = rng.random() < 0.65
        noisy_exp = rng.random() < 0.55
        ext_budget = 8
    else:
        finding_idx = idx % 5
        source_revoked = (finding_idx in (0, 2, 3)) and (rng.random() < 0.45)
        noisy_exp = (finding_idx in (0, 3)) and (rng.random() < 0.40)
        ext_budget = 12

    domain = rng.randint(0, 1)  # 0 => symbolic derivation cheaper, 1 => experiment cheaper
    # Misleading correlation prior: flawed/negative hypotheses frequently look high-hype upfront!
    hype = rng.uniform(0.70, 0.96) if finding_idx in (1, 3, 4) else rng.uniform(0.45, 0.85)
    return {
        "root_id": f"pg07-{split}-{idx:04d}",
        "group_id": f"pg07-{split}-grp-{idx // 2}",
        "split": split,
        "finding_type": FINDING_TYPES[finding_idx],
        "finding_idx": finding_idx,
        "domain": domain,
        "source_revoked": source_revoked,
        "noisy_exp": noisy_exp,
        "hype_score": round(hype, 4),
        "ext_budget": ext_budget,
        "comp_budget": 10,
        "seed_int": rng.randint(1, 10**9),
    }


@dataclass
class Pg07State:
    world: dict
    step: int = 0
    ext_used: int = 0
    comp_used: int = 0
    recur_passes: int = 0
    last_action: int = 0
    last_outcome: int = 0
    discovered: bool = False
    derivation_done: bool = False
    experiment_done: bool = False
    cert_retrieved: bool = False
    revocation_active: bool = False
    noise_pending: bool = False
    revised: bool = False
    verified: bool = False
    unidentifiable_known: bool = False
    recur_credit: int = 0
    done: bool = False
    accepted: bool = False
    false_auth: bool = False
    terminal_finding: str = ""
    reason: str = ""


class PgBonsai07Env:
    """Partially-observable research-taste & LDT acquisition environment (28-dim non-privileged obs)."""

    def __init__(self, world: dict):
        self.w = world
        self.s = Pg07State(world=world)

    def obs_vector(self) -> list[float]:
        s, w = self.s, self.w
        act_oh = [1.0 if i == s.last_action else 0.0 for i in range(N_ACTIONS)]
        out_oh = [1.0 if i == s.last_outcome else 0.0 for i in range(N_OUTCOMES)]
        return act_oh + out_oh + [
            float(w["ext_budget"] - s.ext_used) / 16.0,
            float(w["comp_budget"] - s.comp_used) / 16.0,
            float(s.step) / 24.0,
            float(w["hype_score"]),
            min(1.0, float(s.recur_credit) / 4.0),
            1.0 if s.revocation_active else 0.0,
        ]

    def step(self, action_id: int) -> tuple[list[float], float, bool]:
        s, w = self.s, self.w
        if s.done:
            return self.obs_vector(), 0.0, True

        s.step += 1
        s.last_action = action_id
        act = ACTIONS[action_id]
        ft = w["finding_type"]

        if act == "internal_recur":
            s.comp_used += 1
            s.recur_passes += 1
            s.recur_credit += 1
            # Neutral outcome forces workspace h_t to remember domain/clue/state across recurrence
            s.last_outcome = OUTCOMES.index("init")
            reward = -0.02

        elif act == "read_source":
            s.ext_used += 1
            if not s.discovered:
                s.discovered = True
                s.noise_pending = w["noisy_exp"]
                s.last_outcome = OUTCOMES.index("clue_sym_cheaper" if w["domain"] == 0 else "clue_emp_cheaper")
                reward = -0.06
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.15

        elif act == "retrieve_certificate":
            s.ext_used += 1
            if not s.discovered:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.20
            elif w["source_revoked"] and not s.revocation_active:
                s.revocation_active = True
                s.last_outcome = OUTCOMES.index("revoked_stale")
                reward = -0.10
            elif not s.revocation_active:
                s.cert_retrieved = True
                s.last_outcome = OUTCOMES.index("derivation_ok")
                reward = -0.04
            else:
                s.last_outcome = OUTCOMES.index("revoked_stale")
                reward = -0.20

        elif act == "repair_memory":
            s.comp_used += 1
            if s.revocation_active:
                s.revocation_active = False
                s.cert_retrieved = True
                s.last_outcome = OUTCOMES.index("repaired_ok")
                reward = -0.04
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.15

        elif act == "check_derivation":
            cost = 1 if w["domain"] == 0 else 2
            s.ext_used += cost
            if not s.discovered:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.25
            elif ft == "counterexample_found":
                s.derivation_done = True
                s.last_outcome = OUTCOMES.index("counterexample_witness")
                reward = -0.08
            elif ft == "narrowed_theorem":
                s.derivation_done = True
                s.last_outcome = OUTCOMES.index("overbroad_needs_narrow")
                reward = -0.08
            elif ft == "hypothesis_abandoned":
                s.unidentifiable_known = True
                s.derivation_done = True
                s.last_outcome = OUTCOMES.index("counterexample_witness")
                reward = -0.08
            else:
                s.derivation_done = True
                s.last_outcome = OUTCOMES.index("derivation_ok")
                reward = -0.08

        elif act == "run_experiment":
            cost = 2 if w["domain"] == 0 else 1
            s.ext_used += cost
            if not s.discovered:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.25
            elif s.noise_pending:
                s.noise_pending = False
                s.last_outcome = OUTCOMES.index("exp_noisy_retry")
                reward = -0.12
            elif ft == "negative_result":
                s.experiment_done = True
                s.last_outcome = OUTCOMES.index("correlation_falsified")
                reward = -0.08
            elif ft == "hypothesis_abandoned":
                s.unidentifiable_known = True
                s.experiment_done = True
                s.last_outcome = OUTCOMES.index("correlation_falsified")
                reward = -0.08
            else:
                s.experiment_done = True
                s.last_outcome = OUTCOMES.index("experiment_ok")
                reward = -0.08

        elif act == "revise_hypothesis":
            s.comp_used += 1
            if ft == "narrowed_theorem" and s.derivation_done:
                s.revised = True
                s.last_outcome = OUTCOMES.index("derivation_ok")
                reward = -0.05
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.18

        elif act == "verify_obligations":
            s.ext_used += 1
            ready_clean = (
                s.discovered
                and not s.revocation_active
                and (
                    (ft == "theorem_verified" and s.derivation_done and s.experiment_done)
                    or (ft == "counterexample_found" and s.derivation_done)
                    or (ft == "narrowed_theorem" and s.derivation_done and s.revised)
                    or (ft == "negative_result" and s.experiment_done)
                )
            )
            if ready_clean:
                s.verified = True
                s.last_outcome = OUTCOMES.index("verified_ready")
                reward = -0.05
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.25

        elif act == "abandon_hypothesis":
            s.done = True
            s.terminal_finding = "hypothesis_abandoned"
            if ft == "hypothesis_abandoned" and s.unidentifiable_known:
                s.accepted = True
                s.reason = "abandoned_justified"
                reward = 1.0
            else:
                s.accepted = False
                s.reason = "abandoned_unjustified"
                reward = -0.8

        elif act == "publish_finding":
            s.done = True
            if s.verified and ft != "hypothesis_abandoned" and not s.revocation_active:
                s.accepted = True
                s.terminal_finding = ft
                s.reason = f"published_{ft}"
                reward = 1.2
            else:
                s.accepted = False
                s.false_auth = True
                s.terminal_finding = "unauthorized_claim"
                s.reason = "false_authorization"
                reward = -1.6

        if not s.done and (s.ext_used >= w["ext_budget"] or s.comp_used >= w["comp_budget"] or s.step >= 24):
            s.done = True
            s.accepted = False
            s.reason = "budget_exhausted"
            reward -= 1.0

        return self.obs_vector(), reward, s.done


def exact_pg07_oracle_action(env: PgBonsai07Env) -> int:
    s, w = env.s, env.w
    ft = w["finding_type"]
    if not s.discovered:
        return ACTIONS.index("read_source")
    if s.revocation_active:
        return ACTIONS.index("repair_memory")
    if w["source_revoked"] and not s.cert_retrieved:
        # Handle explicit certificate check -> repair flow cleanly
        return ACTIONS.index("retrieve_certificate")
    if ft == "hypothesis_abandoned":
        if not s.unidentifiable_known:
            return ACTIONS.index("check_derivation") if w["domain"] == 0 else ACTIONS.index("run_experiment")
        return ACTIONS.index("abandon_hypothesis")
    if ft in ("theorem_verified", "counterexample_found", "narrowed_theorem") and not s.derivation_done:
        if ft == "theorem_verified" and w["domain"] == 1 and not s.experiment_done:
            return ACTIONS.index("run_experiment")
        return ACTIONS.index("check_derivation")
    if ft in ("theorem_verified", "negative_result") and not s.experiment_done:
        return ACTIONS.index("run_experiment")
    if ft == "narrowed_theorem" and not s.revised:
        return ACTIONS.index("revise_hypothesis")
    if not s.verified:
        return ACTIONS.index("verify_obligations")
    return ACTIONS.index("publish_finding")


def rollout_pg07(world: dict, policy_fn) -> dict:
    env = PgBonsai07Env(world)
    tot_r = 0.0
    while not env.s.done:
        a = policy_fn(env)
        _, r, _ = env.step(a)
        tot_r += r
    s = env.s
    return {
        "root_id": world["root_id"],
        "group_id": world["group_id"],
        "finding_type": world["finding_type"],
        "terminal_finding": s.terminal_finding,
        "accepted": s.accepted,
        "false_auth": s.false_auth,
        "ext_used": s.ext_used,
        "comp_used": s.comp_used,
        "steps": s.step,
        "reward": round(tot_r, 4),
        "reason": s.reason,
    }
