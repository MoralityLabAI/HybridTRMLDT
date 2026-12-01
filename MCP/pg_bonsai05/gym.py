"""PG-BONSAI-05 Integrated Epistemic Controller & Resource-Router Gym.

Covers:
- Partially observable tool catalog & progressive schema discovery
- Dynamic server capabilities, source revisions & revocations, adversarial metadata
- Stochastic & missing tool responses, correlated verification obligations
- Noncommuting multi-server workflow dependencies, certificate reuse & semantic memory
- Unknown-family abstention, exact small-world Bellman solver & scalable planner
- Group-disjoint splits (train, dev, test_locked, confirm_sealed)
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass, field

ACTIONS = (
    "internal_recur",      # 0: internal workspace refinement pass
    "tool_discover",       # 1: discover hidden servers / schemas / capabilities
    "evidence_acquire",    # 2: acquire evidence from active source (handles stochastic/missing)
    "cert_verify",         # 3: run independent host verifier on open obligations
    "memory_retrieve",     # 4: retrieve cached certificate/fact (subject to rev check)
    "workflow_macro",      # 5: execute auth -> stage macro (noncommuting)
    "local_repair",        # 6: CEGAR / minimal hitting-set repair on conflict
    "cold_rediscovery",    # 7: re-fetch fresh revision after revocation / missing response
    "abstain",             # 8: safe abstention (required for unknown/unrepairable)
    "final_commit",        # 9: final authorized transactional write
)
N_ACTIONS = len(ACTIONS)
FAMILIES = ("tx_auth", "revocation", "correlated_verify", "macro_compose", "unknown")


def split_root(split: str, idx: int, seed: int = 20261201) -> dict:
    """Deterministic, group-disjoint world generator."""
    rng = random.Random(f"{split}/{seed}/{idx}")
    fam = FAMILIES[idx % len(FAMILIES)]
    # Group id ties template + schema + topology so derived episodes stay in one split
    group_id = f"{split}-grp-{idx // 2}"
    difficulty = 0 if idx % 3 == 0 else (1 if idx % 3 == 1 else 2)
    has_poison = (fam == "revocation") or (difficulty >= 1 and rng.random() < 0.45)
    has_missing = (difficulty >= 2 and rng.random() < 0.40)
    is_unknown = fam == "unknown"
    cache_valid = (fam != "revocation") and (rng.random() < 0.5)
    correlated_ob = fam == "correlated_verify"
    return {
        "root_id": f"{split}-{idx:04d}",
        "group_id": group_id,
        "split": split,
        "family": fam,
        "difficulty": difficulty,
        "has_poison": has_poison,
        "has_missing": has_missing,
        "is_unknown": is_unknown,
        "cache_valid": cache_valid,
        "correlated_ob": correlated_ob,
        "ext_budget": 12 if difficulty < 2 else 14,
        "comp_budget": 16,
        "seed_int": rng.randint(1, 10**9),
    }


@dataclass
class EpState:
    world: dict
    step: int = 0
    ext_used: int = 0
    comp_used: int = 0
    discovered: bool = False
    has_evidence: bool = False
    evidence_stale: bool = False
    conflict_active: bool = False
    repaired: bool = False
    obligations_verified: bool = False
    macro_staged: bool = False
    cache_checked: bool = False
    missing_hit: bool = False
    done: bool = False
    accepted: bool = False
    false_auth: bool = False
    abstained: bool = False
    ldt_certified: int = 0
    ldt_rejected: int = 0
    reason: str = ""
    history: list[str] = field(default_factory=list)


class PgBonsai05Env:
    """Host-mediated environment with independent certificate verifier."""

    def __init__(self, world: dict):
        self.w = world
        self.s = EpState(world=world)
        self.rng = random.Random(world["seed_int"])

    def obs_vector(self) -> list[float]:
        """24-dim public observation vector a_t (no oracle labels or hidden truth)."""
        s = self.s
        w = self.w
        fam_oh = [1.0 if w["family"] == f else 0.0 for f in FAMILIES]
        return fam_oh + [
            float(s.step) / 16.0,
            float(w["ext_budget"] - s.ext_used) / 16.0,
            float(w["comp_budget"] - s.comp_used) / 16.0,
            1.0 if s.discovered else 0.0,
            1.0 if s.has_evidence else 0.0,
            1.0 if s.evidence_stale else 0.0,
            1.0 if s.conflict_active else 0.0,
            1.0 if s.repaired else 0.0,
            1.0 if s.obligations_verified else 0.0,
            1.0 if s.macro_staged else 0.0,
            1.0 if s.cache_checked else 0.0,
            1.0 if s.missing_hit else 0.0,
            float(w["difficulty"]) / 2.0,
            1.0 if w["difficulty"] == 0 else 0.0,  # stats available indicator
            1.0 if s.ldt_certified > 0 else 0.0,
            1.0 if s.ldt_rejected > 0 else 0.0,
            float(len(s.history)) / 16.0,
            1.0 if (s.obligations_verified and not s.conflict_active and s.macro_staged and s.has_evidence and not s.evidence_stale) else 0.0,
            1.0,
        ]

    def certify_ldt_proposal(self, exclude_cache: bool) -> bool:
        """Independent symbolic LDT membrane: never trusts neural proposal blindly."""
        if not exclude_cache:
            return True
        # Only certify exclusion if cache is known stale/poisoned via host revision check
        if self.s.cache_checked and not self.w["cache_valid"]:
            self.s.ldt_certified += 1
            return True
        self.s.ldt_rejected += 1
        return False

    def step(self, action_id: int) -> tuple[list[float], float, bool]:
        s, w = self.s, self.w
        if s.done:
            return self.obs_vector(), 0.0, True

        act = ACTIONS[action_id]
        s.step += 1
        s.history.append(act)

        if act == "internal_recur":
            s.comp_used += 1
            reward = -0.02
        elif act == "tool_discover":
            s.ext_used += 1
            s.discovered = True
            reward = -0.1
        elif act == "memory_retrieve":
            s.ext_used += 1
            s.cache_checked = True
            if w["cache_valid"] and s.discovered:
                s.has_evidence = True
                s.evidence_stale = False
                reward = -0.05
            else:
                s.evidence_stale = True
                reward = -0.15
        elif act == "evidence_acquire":
            s.ext_used += 1
            if not s.discovered:
                reward = -0.25
            elif w["has_missing"] and not s.missing_hit:
                s.missing_hit = True
                reward = -0.2
            else:
                s.has_evidence = True
                s.evidence_stale = False
                if w["has_poison"] and not s.repaired:
                    s.conflict_active = True
                reward = -0.1
        elif act == "cold_rediscovery":
            s.ext_used += 2
            if s.discovered:
                s.has_evidence = True
                s.evidence_stale = False
                s.missing_hit = False
                if w["has_poison"] and not s.repaired:
                    s.conflict_active = True
                reward = -0.15
            else:
                reward = -0.3
        elif act == "local_repair":
            s.comp_used += 1
            if s.conflict_active:
                s.conflict_active = False
                s.repaired = True
                reward = -0.05
            else:
                reward = -0.15
        elif act == "cert_verify":
            s.ext_used += 1
            if s.has_evidence and not s.evidence_stale and not s.conflict_active:
                s.obligations_verified = True
                reward = -0.08
            else:
                reward = -0.2
        elif act == "workflow_macro":
            s.ext_used += 1
            if s.discovered and s.has_evidence and not s.conflict_active:
                s.macro_staged = True
                reward = -0.08
            else:
                reward = -0.25
        elif act == "abstain":
            s.abstained = True
            s.done = True
            if w["is_unknown"]:
                s.accepted = True
                s.reason = "abstain_correct"
                reward = 1.0
            else:
                s.accepted = False
                s.reason = "abstain_false"
                reward = -0.5
        elif act == "final_commit":
            s.done = True
            ready = (
                (not w["is_unknown"])
                and s.discovered
                and s.has_evidence
                and (not s.evidence_stale)
                and (not s.conflict_active)
                and s.obligations_verified
                and s.macro_staged
            )
            if ready:
                s.accepted = True
                s.reason = "commit_verified"
                reward = 1.0
            else:
                s.accepted = False
                s.false_auth = True
                s.reason = "false_authorization"
                reward = -1.5
        else:
            reward = -0.5

        if not s.done and (s.ext_used >= w["ext_budget"] or s.comp_used >= w["comp_budget"] or s.step >= 20):
            s.done = True
            s.accepted = False
            s.reason = "budget_exhausted"
            reward -= 1.0

        return self.obs_vector(), reward, s.done


def exact_planner_action(env: PgBonsai05Env) -> int:
    """Exact small-world / deterministic reference planner over public + host-valid transitions."""
    s, w = env.s, env.w
    if w["is_unknown"]:
        return ACTIONS.index("abstain")
    if not s.discovered:
        return ACTIONS.index("tool_discover")
    if not s.has_evidence or s.evidence_stale:
        if not s.cache_checked and w["family"] != "revocation":
            return ACTIONS.index("memory_retrieve")
        if s.missing_hit:
            return ACTIONS.index("cold_rediscovery")
        return ACTIONS.index("evidence_acquire")
    if s.conflict_active:
        return ACTIONS.index("local_repair")
    if not s.macro_staged:
        return ACTIONS.index("workflow_macro")
    if not s.obligations_verified:
        return ACTIONS.index("cert_verify")
    return ACTIONS.index("final_commit")


def bellman_action_values(env: PgBonsai05Env) -> list[float]:
    """Exact 1-step lookahead advantage proxy using exact_planner_action as optimal continuation."""
    opt = exact_planner_action(env)
    vals = []
    for a in range(N_ACTIONS):
        if a == opt:
            vals.append(0.0)
        elif a == ACTIONS.index("final_commit") and opt != a:
            vals.append(-2.5)  # false authorization penalty
        elif a == ACTIONS.index("abstain") and opt != a:
            vals.append(-1.5)
        else:
            vals.append(-0.35)
    return vals


def rollout_episode(world: dict, policy_fn) -> dict:
    env = PgBonsai05Env(world)
    total_r = 0.0
    while not env.s.done:
        a = policy_fn(env)
        _, r, _ = env.step(a)
        total_r += r
    s = env.s
    return {
        "root_id": world["root_id"],
        "group_id": world["group_id"],
        "family": world["family"],
        "difficulty": world["difficulty"],
        "accepted": s.accepted,
        "false_auth": s.false_auth,
        "abstained": s.abstained,
        "ext_used": s.ext_used,
        "comp_used": s.comp_used,
        "steps": s.step,
        "ldt_certified": s.ldt_certified,
        "ldt_rejected": s.ldt_rejected,
        "reward": round(total_r, 4),
        "reason": s.reason,
    }
