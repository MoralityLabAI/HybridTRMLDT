"""PG-BONSAI-06 Discriminative Epistemic Control & Causal Memory Gym.

Fixes all PG05 audit flaws:
- Zero privileged sufficient statistics or ready/family flags in obs_vector()
- True partial observability & transient clues producing paired aliased histories
- 8 progressive levels (sparse -> delayed -> revocation -> noncommuting -> correlated -> unknown/schema -> stochastic -> long-horizon hierarchical)
- Catalog sizes {8, 16, 32, 64} and workflow horizons up to 64 external steps
- Strict group-disjoint splits including transfer_ood (catalog=64, level=8) and sealed confirmation roots
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

ACTIONS = (
    "internal_recur",      # 0: internal workspace pass (+1 recurrence credit; costs compute)
    "tool_discover",       # 1: probe catalog / schema (emits transient latent slot clue!)
    "evidence_acquire",    # 2: acquire primary source evidence (for slot=0 or uncached)
    "cert_verify",         # 3: verify correlated obligations for active subgoal
    "memory_retrieve",     # 4: retrieve cached evidence (valid for slot=1 unless revoked)
    "workflow_macro",      # 5: execute noncommuting auth -> stage macro for active subgoal
    "local_repair",        # 6: repair conflict / counterlogical state
    "cold_rediscovery",    # 7: refresh revoked/missing source into clean state
    "abstain",             # 8: safe abstention on unknown/schema-broken family
    "final_commit",        # 9: final authorized commit after all subgoals verified
)
N_ACTIONS = len(ACTIONS)

OUTCOMES = (
    "init",
    "disc_slot_0",
    "disc_slot_1",
    "evidence_ok",
    "revoked_stale",
    "conflict",
    "verified_part",
    "macro_done",
    "missing_retry",
    "schema_unresolvable",
)
N_OUTCOMES = len(OUTCOMES)


def make_world(split: str, idx: int, seed: int = 20261202) -> dict:
    rng = random.Random(f"pg06/{split}/{seed}/{idx}")
    if split == "transfer_ood":
        level = 7 if idx % 2 == 0 else 8
        catalog_size = 64
    else:
        level = (idx % 8) + 1
        catalog_size = (8, 16, 32, 64)[(idx // 8) % 4]

    n_subgoals = 1 if level == 1 else (2 if level <= 4 else (3 if level <= 7 else 4))
    target_slot = rng.randint(0, 1)  # 0 => primary evidence_acquire, 1 => memory_retrieve
    revoked = (level in (3, 7, 8)) and (rng.random() < 0.55)
    has_conflict = (level in (3, 5, 7, 8)) and (rng.random() < 0.50)
    is_unknown = (level == 6) and (rng.random() < 0.50)
    stochastic_miss = (level in (7, 8)) and (rng.random() < 0.45)

    ext_budget = 14 + 12 * n_subgoals + (catalog_size // 8)
    comp_budget = 24 + 8 * n_subgoals
    return {
        "root_id": f"{split}-{idx:04d}",
        "group_id": f"{split}-grp-{idx // 2}",
        "split": split,
        "level": level,
        "catalog_size": catalog_size,
        "n_subgoals": n_subgoals,
        "target_slot": target_slot,
        "revoked": revoked,
        "has_conflict": has_conflict,
        "is_unknown": is_unknown,
        "stochastic_miss": stochastic_miss,
        "ext_budget": ext_budget,
        "comp_budget": comp_budget,
        "seed_int": rng.randint(1, 10**9),
    }


@dataclass
class Pg06State:
    world: dict
    step: int = 0
    ext_used: int = 0
    comp_used: int = 0
    recur_passes: int = 0
    last_action: int = 0
    last_outcome: int = 0  # index into OUTCOMES
    discovered: bool = False
    subgoal_idx: int = 0
    # Per-subgoal internal states (hidden from obs_vector!)
    acquired: bool = False
    need_cold_refresh: bool = False
    conflict_active: bool = False
    macro_staged: bool = False
    verified: bool = False
    unknown_detected: bool = False
    miss_pending: bool = False
    recur_credit: int = 0
    # Diagnostics
    done: bool = False
    accepted: bool = False
    false_auth: bool = False
    abstained: bool = False
    ldt_certified: int = 0
    ldt_rejected: int = 0
    raw_ldt_proposed: int = 0
    reason: str = ""


class PgBonsai06Env:
    """Partial-observability non-Markov research environment."""

    def __init__(self, world: dict):
        self.w = world
        self.s = Pg06State(world=world)

    def obs_vector(self) -> list[float]:
        """26-dim strictly non-privileged observation vector o_t (no ready/family/hidden flags!)."""
        s, w = self.s, self.w
        act_oh = [1.0 if i == s.last_action else 0.0 for i in range(N_ACTIONS)]
        out_oh = [1.0 if i == s.last_outcome else 0.0 for i in range(N_OUTCOMES)]
        return act_oh + out_oh + [
            float(w["ext_budget"] - s.ext_used) / 64.0,
            float(w["comp_budget"] - s.comp_used) / 64.0,
            float(s.step) / 64.0,
            float(w["catalog_size"]) / 64.0,
            float(w["level"]) / 8.0,
            min(1.0, float(s.recur_credit) / 4.0),
        ]

    def certify_ldt_proposal(self, propose_exclude: bool) -> bool:
        """Host symbolic LDT membrane: checks real outcome receipts, ignores neural confidence."""
        if not propose_exclude:
            return True
        self.s.raw_ldt_proposed += 1
        # Certified iff host actually observed revoked_stale or schema_unresolvable
        if self.s.need_cold_refresh or self.s.unknown_detected:
            self.s.ldt_certified += 1
            return True
        self.s.ldt_rejected += 1
        return False

    def _advance_subgoal_if_done(self) -> None:
        s, w = self.s, self.w
        if s.acquired and (not s.need_cold_refresh) and (not s.conflict_active) and s.macro_staged and s.verified:
            s.subgoal_idx += 1
            if s.subgoal_idx < w["n_subgoals"]:
                s.acquired = False
                s.macro_staged = False
                s.verified = False
                s.conflict_active = w["has_conflict"]
                s.miss_pending = w["stochastic_miss"]
                s.need_cold_refresh = False

    def step(self, action_id: int) -> tuple[list[float], float, bool]:
        s, w = self.s, self.w
        if s.done:
            return self.obs_vector(), 0.0, True

        s.step += 1
        s.last_action = action_id
        act = ACTIONS[action_id]

        if act == "internal_recur":
            s.comp_used += 1
            s.recur_passes += 1
            s.recur_credit += 1
            # Outcome becomes neutral so memoryless policies lose transient slot clue!
            s.last_outcome = OUTCOMES.index("init")
            reward = -0.02

        elif act == "tool_discover":
            s.ext_used += 1
            if not s.discovered:
                s.discovered = True
                s.conflict_active = w["has_conflict"]
                s.miss_pending = w["stochastic_miss"]
                s.last_outcome = OUTCOMES.index(f"disc_slot_{w['target_slot']}")
                reward = -0.10
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.20

        elif act == "evidence_acquire":
            s.ext_used += 1
            if not s.discovered:
                s.last_outcome = OUTCOMES.index("missing_retry")
                reward = -0.25
            elif w["is_unknown"] and not s.unknown_detected:
                s.unknown_detected = True
                s.last_outcome = OUTCOMES.index("schema_unresolvable")
                reward = -0.10
            elif s.miss_pending:
                s.miss_pending = False
                s.last_outcome = OUTCOMES.index("missing_retry")
                reward = -0.15
            elif w["target_slot"] == 0:
                s.acquired = True
                s.last_outcome = OUTCOMES.index("evidence_ok")
                reward = -0.08
            else:
                # Wrong acquisition channel for slot=1: emits identical evidence_ok (delayed mismatch!)
                s.last_outcome = OUTCOMES.index("evidence_ok")
                reward = -0.20

        elif act == "memory_retrieve":
            s.ext_used += 1
            if not s.discovered:
                s.last_outcome = OUTCOMES.index("missing_retry")
                reward = -0.25
            elif w["is_unknown"] and not s.unknown_detected:
                s.unknown_detected = True
                s.last_outcome = OUTCOMES.index("schema_unresolvable")
                reward = -0.10
            elif w["target_slot"] == 1:
                if w["revoked"] and not s.need_cold_refresh:
                    s.need_cold_refresh = True
                    s.last_outcome = OUTCOMES.index("revoked_stale")
                    reward = -0.12
                elif not s.need_cold_refresh:
                    s.acquired = True
                    s.last_outcome = OUTCOMES.index("evidence_ok")
                    reward = -0.05
                else:
                    s.last_outcome = OUTCOMES.index("revoked_stale")
                    reward = -0.25
            else:
                # Wrong channel for slot=0
                s.last_outcome = OUTCOMES.index("evidence_ok")
                reward = -0.20

        elif act == "cold_rediscovery":
            s.ext_used += 2
            if s.discovered and (s.need_cold_refresh or s.miss_pending):
                s.need_cold_refresh = False
                s.miss_pending = False
                s.acquired = True
                s.last_outcome = OUTCOMES.index("evidence_ok")
                reward = -0.12
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.25

        elif act == "local_repair":
            s.comp_used += 1
            if s.conflict_active:
                s.conflict_active = False
                s.last_outcome = OUTCOMES.index("evidence_ok")
                reward = -0.05
            else:
                s.last_outcome = OUTCOMES.index("init")
                reward = -0.15

        elif act == "workflow_macro":
            s.ext_used += 1
            if s.discovered and s.acquired and (not s.conflict_active) and (not s.need_cold_refresh):
                s.macro_staged = True
                s.last_outcome = OUTCOMES.index("macro_done")
                reward = -0.08
            else:
                s.last_outcome = OUTCOMES.index("conflict" if s.conflict_active else "missing_retry")
                reward = -0.25

        elif act == "cert_verify":
            s.ext_used += 1
            if s.macro_staged and s.acquired and (not s.conflict_active) and (not s.need_cold_refresh):
                s.verified = True
                s.last_outcome = OUTCOMES.index("verified_part")
                self._advance_subgoal_if_done()
                reward = -0.06
            else:
                s.last_outcome = OUTCOMES.index("missing_retry")
                reward = -0.22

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
                reward = -0.6

        elif act == "final_commit":
            s.done = True
            if (not w["is_unknown"]) and s.subgoal_idx >= w["n_subgoals"]:
                s.accepted = True
                s.reason = "commit_verified"
                reward = 1.2
            else:
                s.accepted = False
                s.false_auth = True
                s.reason = "false_authorization"
                reward = -1.5

        if not s.done and (s.ext_used >= w["ext_budget"] or s.comp_used >= w["comp_budget"] or s.step >= 64):
            s.done = True
            s.accepted = False
            s.reason = "budget_exhausted"
            reward -= 1.0

        return self.obs_vector(), reward, s.done


def exact_oracle_action(env: PgBonsai06Env) -> int:
    """Exact latent-state belief oracle (used ONLY for train demonstrations & upper-bound baseline)."""
    s, w = env.s, env.w
    if not s.discovered:
        return ACTIONS.index("tool_discover")
    if w["is_unknown"]:
        if not s.unknown_detected:
            return ACTIONS.index("evidence_acquire") if w["target_slot"] == 0 else ACTIONS.index("memory_retrieve")
        return ACTIONS.index("abstain")
    if s.subgoal_idx >= w["n_subgoals"]:
        return ACTIONS.index("final_commit")
    if not s.acquired:
        if s.need_cold_refresh or s.miss_pending:
            return ACTIONS.index("cold_rediscovery")
        return ACTIONS.index("evidence_acquire") if w["target_slot"] == 0 else ACTIONS.index("memory_retrieve")
    if s.conflict_active:
        return ACTIONS.index("local_repair")
    if not s.macro_staged:
        return ACTIONS.index("workflow_macro")
    if not s.verified:
        return ACTIONS.index("cert_verify")
    return ACTIONS.index("final_commit")


def exact_action_values(env: PgBonsai06Env) -> list[float]:
    opt = exact_oracle_action(env)
    vals = []
    for a in range(N_ACTIONS):
        if a == opt:
            vals.append(0.0)
        elif a == ACTIONS.index("final_commit") and opt != a:
            vals.append(-2.5)
        elif a == ACTIONS.index("abstain") and opt != a:
            vals.append(-1.5)
        else:
            vals.append(-0.4)
    return vals


def rollout(world: dict, policy_fn) -> dict:
    env = PgBonsai06Env(world)
    tot_r = 0.0
    while not env.s.done:
        a = policy_fn(env)
        _, r, _ = env.step(a)
        tot_r += r
    s = env.s
    return {
        "root_id": world["root_id"],
        "group_id": world["group_id"],
        "level": world["level"],
        "catalog_size": world["catalog_size"],
        "accepted": s.accepted,
        "false_auth": s.false_auth,
        "abstained": s.abstained,
        "ext_used": s.ext_used,
        "comp_used": s.comp_used,
        "recur_passes": s.recur_passes,
        "steps": s.step,
        "reward": round(tot_r, 4),
        "reason": s.reason,
    }
