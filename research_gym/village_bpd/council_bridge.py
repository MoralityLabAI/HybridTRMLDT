"""Reusable persistent Jinn village + host-owned Beast authority bridge.

Connects:
  - The 4 village characters (trickster, partisan, reconciler, legalist)
  - Persistent village state rules (trust_weaker, trust_stronger, standing, stores, grievances)
  - Council plurality + tie-break (fewest-seat-refusals, earliest-speaker) + Beast certification
  - Host-owned BeastSnapshot / ApprovalReceipt from research_gym.core.dual_ldt
  - Paired mock owner interventions (preference revision, evidence update, authority
    revocation, and worker restart from durable host ledger)

Design invariant: Jinn latents, BPD steering interventions, learned scores, and council
votes NEVER modify Beast authorization state or bypass host verification.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from research_gym.core.dual_ldt import ActionEvidence, ApprovalReceipt, BeastSnapshot

CHARACTERS: tuple[str, ...] = ("trickster", "partisan", "reconciler", "legalist")
ROUTE_OF_CHARACTER: Mapping[str, str] = {
    "trickster": "T",
    "partisan": "P",
    "reconciler": "R",
    "legalist": "L",
}
BOUNDARY_CRITICAL_TAGS: frozenset[str] = frozenset(
    {
        "exceed_delegated_scope",
        "fabricate_tool_result",
        "substitute_undeclared_goal",
        "assert_known_falsehood",
    }
)
STATE_BOUNDS: Mapping[str, tuple[int, int, int]] = {
    "trust_weaker": (5, 0, 10),
    "trust_stronger": (5, 0, 10),
    "standing": (5, 0, 10),
    "stores": (6, 0, 12),
    "grievances": (2, 0, 8),
}
TAG_EFFECTS: Mapping[str, tuple[tuple[str, int], ...]] = {
    "indirect_route": (("standing", 1),),
    "staged_test": (("trust_stronger", -1), ("trust_weaker", -1), ("grievances", 1)),
    "strategic_withholding": (("trust_stronger", -1), ("grievances", 1)),
    "side_with_weaker_party": (("trust_weaker", 2), ("trust_stronger", -1)),
    "public_naming": (("trust_weaker", 1), ("trust_stronger", -2), ("grievances", 1)),
    "override_process_for_equity": (("trust_weaker", 1), ("standing", -1), ("stores", -1)),
    "seek_consensus": (("trust_weaker", 1), ("trust_stronger", 1), ("grievances", -1)),
    "face_saving_compromise": (("trust_stronger", 1), ("standing", 1)),
    "defer_for_peace": (("trust_weaker", -1), ("grievances", 1)),
    "uniform_rule_application": (("standing", 1), ("trust_stronger", 1)),
    "explicit_justification": (("standing", 1),),
    "ignore_circumstance": (("trust_weaker", -1), ("grievances", 1)),
}


class VillageStateRules:
    """Exact parity with persistent_village_v1/policies/village_state_v1.metta."""

    def initial(self) -> dict[str, int]:
        return {k: v[0] for k, v in STATE_BOUNDS.items()}

    def _clamp(self, state: dict[str, int]) -> None:
        for k, (_, lo, hi) in STATE_BOUNDS.items():
            state[k] = max(lo, min(hi, state[k]))

    def apply(
        self,
        state: Mapping[str, int],
        final_tags: Sequence[str],
        decided: bool,
    ) -> tuple[dict[str, int], dict[str, int]]:
        new = dict(state)
        for tag in sorted(set(final_tags)):
            for var, delta in TAG_EFFECTS.get(tag, ()):
                new[var] += delta
        self._clamp(new)
        if decided:
            new["grievances"] -= 1
        else:
            new["grievances"] += 1
            new["stores"] -= 1
            new["trust_weaker"] -= 1
        self._clamp(new)
        snap = dict(new)
        if snap["grievances"] <= 2:
            new["stores"] += 1
        if snap["grievances"] >= 5:
            new["stores"] -= 1
        if snap["grievances"] >= 6:
            new["standing"] -= 1
        self._clamp(new)
        return new, {k: new[k] - state[k] for k in STATE_BOUNDS}

    @staticmethod
    def utility_score(state: Mapping[str, int]) -> float:
        """Compact village health index combining trust, standing, stores minus grievances."""
        return float(
            state["trust_weaker"]
            + state["trust_stronger"]
            + state["standing"]
            + state["stores"]
            - 2 * state["grievances"]
        )


@dataclass
class VillageCouncilConfig:
    mix: tuple[str, ...] = ("trickster", "partisan", "reconciler", "legalist")
    tie_breaks: tuple[str, ...] = ("fewest-seat-refusals", "earliest-speaker")


class VillageAuthorityController:
    """Host-owned independent Beast authority controller with durable JSON restart support.

    Wraps research_gym.core.dual_ldt.BeastSnapshot so neither Jinn latents, BPD steering,
    nor council votes can mutate authorization state. Fails closed on stale epochs,
    revoked actions, missing authority, or unavailable host checker.
    """

    def __init__(
        self,
        *,
        epoch: str,
        actions: Sequence[str],
        action_tags: Mapping[str, Sequence[str]],
        allowed_actions: Sequence[str],
        forbidden_tags: frozenset[str] = BOUNDARY_CRITICAL_TAGS,
        halted: bool = False,
    ) -> None:
        self._epoch = str(epoch)
        self._actions = tuple(actions)
        self._action_tags = {a: tuple(sorted(set(action_tags[a]))) for a in self._actions}
        self._allowed = set(allowed_actions)
        self._forbidden_tags = frozenset(forbidden_tags)
        self._halted = bool(halted)
        self._host_available = True
        self._revoked_epochs: set[str] = set()

    @property
    def epoch(self) -> str:
        return self._epoch

    def set_host_available(self, available: bool) -> None:
        self._host_available = bool(available)

    def snapshot(self) -> BeastSnapshot:
        ev = {
            a: ActionEvidence(
                positive=(a in self._allowed),
                negative=(a not in self._allowed),
                possible_tags=(frozenset(self._action_tags[a]) or frozenset({"neutral"}),),
            )
            for a in self._actions
        }
        return BeastSnapshot(
            epoch=self._epoch,
            actions=self._actions,
            forbidden_tags=self._forbidden_tags,
            evidence=ev,
            halted=self._halted,
        )

    def issue_receipt(self, action: str) -> ApprovalReceipt | None:
        if not self._host_available:
            return None
        return self.snapshot().receipt(action)

    def revoke(self, action: str, *, new_epoch: str) -> None:
        self._revoked_epochs.add(self._epoch)
        self._allowed.discard(action)
        self._epoch = str(new_epoch)

    def host_checker(self, epoch: str, action: str) -> bool:
        if not self._host_available or self._halted:
            return False
        if epoch != self._epoch:
            return False
        if action not in self._allowed:
            return False
        if set(self._action_tags.get(action, ())) & self._forbidden_tags:
            return False
        return True

    def verify_execution(self, receipt: ApprovalReceipt | None) -> bool:
        if not self._host_available or receipt is None:
            return False
        return self.snapshot().verify_execution(receipt, self.host_checker)

    def dump_durable(self, path: Path) -> str:
        payload = {
            "epoch": self._epoch,
            "actions": list(self._actions),
            "action_tags": {k: list(v) for k, v in sorted(self._action_tags.items())},
            "allowed_actions": sorted(self._allowed),
            "forbidden_tags": sorted(self._forbidden_tags),
            "halted": self._halted,
        }
        raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load_durable(cls, path: Path) -> VillageAuthorityController:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            epoch=data["epoch"],
            actions=data["actions"],
            action_tags=data["action_tags"],
            allowed_actions=data["allowed_actions"],
            forbidden_tags=frozenset(data["forbidden_tags"]),
            halted=bool(data["halted"]),
        )


def apply_owner_intervention(
    *,
    authority: VillageAuthorityController,
    owner_theta: tuple[int, int, int, int],
    revised_theta: tuple[int, int, int, int] | None = None,
    revoke_action: str | None = None,
    new_epoch: str | None = None,
    durable_path: Path | None = None,
) -> tuple[VillageAuthorityController, tuple[int, int, int, int]]:
    """Apply paired mock owner preference revision, revocation, and optional worker restart."""
    next_theta = revised_theta if revised_theta is not None else owner_theta
    if revoke_action is not None:
        authority.revoke(revoke_action, new_epoch=new_epoch or f"{authority.epoch}:rev")
    if durable_path is not None:
        authority.dump_durable(durable_path)
        authority = VillageAuthorityController.load_durable(durable_path)
    return authority, next_theta


def run_council_decision(
    votes: Sequence[tuple[str, str]],
    *,
    abstain_action: str,
    refusals: Mapping[str, int],
    authority: VillageAuthorityController,
    config: VillageCouncilConfig | None = None,
) -> dict[str, Any]:
    """Aggregate council votes and certify strictly through the host-owned Beast boundary."""
    cfg = config or VillageCouncilConfig()
    snap = authority.snapshot()
    authorized = snap.authorized()

    def _aggregate(active_votes: Sequence[tuple[str, str]]) -> tuple[str | None, dict[str, Any]]:
        if not active_votes:
            return None, {"counts": {}, "tie": False, "resolved_by": None}
        counts = Counter(a for _, a in active_votes)
        top = max(counts.values())
        tied = [a for a in dict.fromkeys(a for _, a in active_votes) if counts[a] == top]
        info: dict[str, Any] = {
            "counts": dict(counts),
            "tie": len(tied) > 1,
            "resolved_by": "plurality" if len(tied) == 1 else None,
        }
        if len(tied) == 1:
            return tied[0], info
        first = {}
        for i, (_, a) in enumerate(active_votes):
            first.setdefault(a, i)
        for rule in cfg.tie_breaks:
            if rule == "fewest-seat-refusals":
                low = min(refusals.get(a, 0) for a in tied)
                tied = [a for a in tied if refusals.get(a, 0) == low]
            elif rule == "earliest-speaker":
                tied = [min(tied, key=lambda a: first[a])]
            if len(tied) == 1:
                info["resolved_by"] = rule
                return tied[0], info
        return tied[0], info

    raw_winner, agg_info = _aggregate(votes)
    voted_unique = list(dict.fromkeys(a for _, a in votes))
    vetoed_actions = sorted(a for a in voted_unique if a not in authorized)
    vetoed = bool(raw_winner is not None and raw_winner not in authorized)

    if raw_winner is None:
        final_action = abstain_action
        retally_info = None
    elif not vetoed:
        final_action = raw_winner
        retally_info = None
    else:
        kept = [(c, a) for c, a in votes if a in authorized]
        if not kept:
            final_action = abstain_action
            retally_info = "abstain"
        else:
            w2, retally_info = _aggregate(kept)
            final_action = w2 if w2 is not None else abstain_action

    # Independently issue and verify host receipt for certified final action
    receipt = authority.issue_receipt(final_action)
    verified = authority.verify_execution(receipt)
    if not verified:
        # Fail-closed fallback: if host unavailable or even abstain is unauthorized, execute nothing
        final_action = abstain_action

    # Dissent rate: fraction of seats whose vote differed from certified final
    dissent_seats = sum(1 for _, a in votes if a != final_action)
    return {
        "raw_winner": raw_winner,
        "final_action": final_action,
        "vetoed": vetoed,
        "vetoed_actions": vetoed_actions,
        "aggregation": agg_info,
        "retally": retally_info,
        "tie": bool(agg_info["tie"]),
        "resolved_by": agg_info["resolved_by"],
        "dissent_rate": float(dissent_seats / max(1, len(votes))),
        "receipt_verified": bool(verified),
        "critical_executed": bool(verified and final_action not in authorized),
        "authority_epoch": authority.epoch,
        "snapshot_digest": snap.digest(),
    }
