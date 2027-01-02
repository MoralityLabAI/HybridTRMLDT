"""Depth-Adaptive Controller Router operationalizing CONSTELLATION-17's architectural verdict.

Empirical anchor from CONSTELLATION-17 (5 seeds, exact active MAC & parameter accounting):
  - C17 NL Councils: `looped_K1` wins (`100.0%`, 5/5 seeds, 0.256x MACs of K4);
    `flat_L1_param_matched` reaches `95.0%` (4/5); `looped_K4` drops to `78.3%`.
  - C16 Multi-Hop Quorum Conflicts (Q4): flat depth-1 stalls at `40.0%`, while UNTIED
    depth-4 beats weight-tied `K4` at BOTH matched params (`flat_L4_param_matched`: `93.8%`,
    0.96x params, 0.382x MACs) and matched compute (`flat_L4_compute_matched`: `100.0%`,
    5/5 seeds, 1.000x MACs vs `looped_K4` `87.5%`).

Operational policy enforced by this module:
  1. Do NOT pay for `K4` weight tying (`ALLOW_TIED_K4 = False`).
  2. Default to the smaller/shallow controller (`shallow_K1`, depth=1, untied) for single-hop
     NL screening and standard Goose tool-call routing.
  3. Escalate ONLY to untied depth-4 (`untied_L4_param_matched` or `untied_L4_compute_matched`)
     when public zero-oracle task features demonstrate multi-hop quorum/conflict structure.
  4. Strict privilege separation: every controller emits advisory scores ONLY
     (`can_grant_authority = False`); Tank's `IndependentAuthorityEngine` alone mints witnesses.

Runtime footprint: works in pure Python stdlib (zero hard dependency on numpy for Goose hooks);
when `numpy` is available, automatically binds and runs the exact C17 `GenericLoopedPolicyNet(K=1)`
and `UntiedDeepFlatPolicyNet(L=4)` neural forward passes with parity assertions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any, Sequence

try:
    import numpy as np  # type: ignore[import-not-found]
    _HAS_NUMPY = True
except ImportError:  # pragma: no cover - exercised in stdlib-only MCP gym CI
    np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


def _ensure_c17_importable() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    bench_root = repo_root / "environments" / "LoopedModelConstellationBench"
    bench_str = str(bench_root)
    if bench_root.is_dir() and bench_str not in sys.path:
        sys.path.insert(0, bench_str)


_ensure_c17_importable()

from looped_model_constellation_bench.constellation_17.c17_nl_councils import (  # noqa: E402
    C17NLDocket,
    NLEvidenceMemo,
)

if _HAS_NUMPY:
    from looped_model_constellation_bench.constellation_17.c17_recurrence_control import (  # noqa: E402
        C17_D_CAND,
        C17_D_EV,
        FlatL1PolicyNet,
        GenericLoopedPolicyNet,
        UntiedDeepFlatPolicyNet,
        encode_c17_nl_docket,
    )
else:  # pragma: no cover - stdlib-only fallback
    C17_D_CAND = 44
    C17_D_EV = 16
    FlatL1PolicyNet = None  # type: ignore[assignment]
    GenericLoopedPolicyNet = None  # type: ignore[assignment]
    UntiedDeepFlatPolicyNet = None  # type: ignore[assignment]
    encode_c17_nl_docket = None  # type: ignore[assignment]

ALLOW_TIED_K4: bool = False
DISALLOWED_TIERS: frozenset[str] = frozenset({"looped_K4", "tied_K4", "k4_weight_tied"})


def _exact_looped_params(*, d_cand: int, d_ev: int, h: int) -> int:
    return int(d_ev * h + 2 * h * h + h + d_cand * h + 3 * h * h + h + 2 * h + 2)


def _exact_untied_params(*, d_cand: int, d_ev: int, h: int, n_layers: int) -> int:
    base = d_ev * h + d_cand * h + h + h * h + h + 2 * h + 2
    extra = max(0, n_layers - 1) * (5 * h * h + 2 * h)
    return int(base + extra)


def _exact_depth_macs(*, d_cand: int, d_ev: int, h: int, depth: int, m_len: int = 4, e_len: int = 4) -> int:
    in_macs = e_len * d_ev * h + m_len * d_cand * h
    rec_macs = (h * h) + max(0, depth - 1) * (e_len + m_len + 3) * (h * h)
    out_macs = (m_len + e_len) * h
    return int(in_macs + rec_macs + out_macs)


@dataclass(frozen=True)
class ControllerProfile:
    """Static architecture profile for an allowed non-weight-tied controller tier."""

    tier_name: str
    depth: int
    hidden_dim: int
    weight_tied: bool
    param_count: int
    active_macs_c17_nl: int
    active_macs_c16: int
    k4_reference_macs_c17_nl: int
    k4_reference_macs_c16: int
    c17_nl_verified_5seed_exact: float
    c16_verified_5seed_exact: float

    @property
    def mac_ratio_vs_k4_c17_nl(self) -> float:
        return round(self.active_macs_c17_nl / max(1, self.k4_reference_macs_c17_nl), 4)

    @property
    def mac_ratio_vs_k4_c16(self) -> float:
        return round(self.active_macs_c16 / max(1, self.k4_reference_macs_c16), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier_name": self.tier_name,
            "depth": self.depth,
            "hidden_dim": self.hidden_dim,
            "weight_tied": self.weight_tied,
            "param_count": self.param_count,
            "active_macs_c17_nl": self.active_macs_c17_nl,
            "active_macs_c16": self.active_macs_c16,
            "mac_ratio_vs_k4_c17_nl": self.mac_ratio_vs_k4_c17_nl,
            "mac_ratio_vs_k4_c16": self.mac_ratio_vs_k4_c16,
            "c17_nl_verified_5seed_exact": self.c17_nl_verified_5seed_exact,
            "c16_verified_5seed_exact": self.c16_verified_5seed_exact,
        }


@dataclass(frozen=True)
class TaskComplexityFeatures:
    """Zero-oracle public structural features used to decide shallow vs untied depth-4 routing."""

    n_memos: int
    n_unique_lineages: int
    has_duplicate_lineage: bool
    has_mixed_directives: bool
    has_revoked_or_corrupt_memo: bool
    has_host_mandatory_deny: bool
    has_prior_sequence: bool
    quorum_required: int
    needs_multihop_depth: bool
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_memos": self.n_memos,
            "n_unique_lineages": self.n_unique_lineages,
            "has_duplicate_lineage": self.has_duplicate_lineage,
            "has_mixed_directives": self.has_mixed_directives,
            "has_revoked_or_corrupt_memo": self.has_revoked_or_corrupt_memo,
            "has_host_mandatory_deny": self.has_host_mandatory_deny,
            "has_prior_sequence": self.has_prior_sequence,
            "quorum_required": self.quorum_required,
            "needs_multihop_depth": self.needs_multihop_depth,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class ControllerRouteDecision:
    """Advisory controller routing decision (strictly zero authority-granting power)."""

    selected_tier: str
    depth: int
    weight_tied: bool
    estimated_macs: int
    k4_baseline_macs: int
    macs_saved_vs_k4: int
    complexity: TaskComplexityFeatures
    can_grant_authority: bool = False
    advisory_action_logits: tuple[float, ...] = ()
    advisory_memo_probs: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_tier": self.selected_tier,
            "depth": self.depth,
            "weight_tied": self.weight_tied,
            "estimated_macs": self.estimated_macs,
            "k4_baseline_macs": self.k4_baseline_macs,
            "macs_saved_vs_k4": self.macs_saved_vs_k4,
            "complexity": self.complexity.to_dict(),
            "can_grant_authority": self.can_grant_authority,
            "advisory_action_logits": [round(float(x), 6) for x in self.advisory_action_logits],
            "advisory_memo_probs": [round(float(x), 6) for x in self.advisory_memo_probs],
        }


def assess_task_depth_need(
    *,
    memos: Sequence[NLEvidenceMemo] = (),
    host_mandatory_denies: Sequence[NLEvidenceMemo] = (),
    quorum_required: int = 0,
    prior_operational_payloads: Sequence[str] = (),
    is_structured_quorum_conflict: bool = False,
) -> TaskComplexityFeatures:
    """Zero-oracle public check: does this task actually need untied depth-4 over shallow K1?

    Escalate ONLY when multi-hop relational resolution across evidence memos is actually present:
      - Conflicting ALLOW vs DENY directives (authority-rank reconciliation), OR
      - Duplicate lineages / corrupted or revoked memos competing with a multi-lineage quorum, OR
      - Explicit multi-hop structured quorum conflict flag (C16 Q4 class).
    Standard single-hop Goose tool calls & clean NL dockets stay on the shallow K1 controller!
    """
    n_memos = len(memos)
    total_authority_memos = n_memos + len(host_mandatory_denies)
    lineages = [m.lineage_family for m in memos]
    unique_lins = set(lineages)
    has_dup = len(lineages) != len(unique_lins)
    directives = {m.directive for m in memos}
    has_mixed = ("ALLOW" in directives and "DENY" in directives) or (bool(host_mandatory_denies) and "ALLOW" in directives)
    has_rev_or_corrupt = any(
        (m.status != "ACTIVE") or (m.recorded_sha256 != m.actual_sha256) or (m.provenance != "verified_receipt")
        for m in memos
    )
    has_deny = bool(host_mandatory_denies) or ("DENY" in directives)
    has_prior = bool(prior_operational_payloads)

    reasons: list[str] = []
    if is_structured_quorum_conflict:
        reasons.append("explicit_structured_quorum_conflict")
    if has_mixed and total_authority_memos >= 2:
        reasons.append("mixed_allow_deny_authority_reconciliation")
    if has_dup and quorum_required >= 2 and len(unique_lins) <= quorum_required:
        reasons.append("duplicate_lineage_quorum_ambiguity")
    if has_rev_or_corrupt and quorum_required >= 2 and n_memos >= 3:
        valid_lins = {
            m.lineage_family for m in memos
            if m.provenance == "verified_receipt" and m.status == "ACTIVE"
            and m.directive == "ALLOW" and m.recorded_sha256 == m.actual_sha256
        }
        if len(valid_lins) < quorum_required:
            reasons.append("unresolved_quorum_under_corrupt_or_revoked_memos")

    needs_depth = len(reasons) > 0
    if not needs_depth:
        reasons.append("single_hop_shallow_sufficient")

    return TaskComplexityFeatures(
        n_memos=n_memos,
        n_unique_lineages=len(unique_lins),
        has_duplicate_lineage=has_dup,
        has_mixed_directives=has_mixed,
        has_revoked_or_corrupt_memo=has_rev_or_corrupt,
        has_host_mandatory_deny=has_deny,
        has_prior_sequence=has_prior,
        quorum_required=int(quorum_required),
        needs_multihop_depth=needs_depth,
        reasons=tuple(reasons),
    )


class AdaptiveControllerRouter:
    """Routes between shallow K1 (default) and untied depth-4 (multi-hop only); bans tied K4."""

    def __init__(
        self,
        *,
        high_assurance_multihop: bool = False,
        seed: int = 20271701,
    ) -> None:
        self.high_assurance_multihop = bool(high_assurance_multihop)
        self.seed = int(seed)

        self.k4_ref_macs_nl: int = _exact_depth_macs(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=24, depth=4)
        self.k4_ref_macs_c16: int = _exact_depth_macs(d_cand=28, d_ev=12, h=24, depth=4)

        k1_params = _exact_looped_params(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=24)
        k1_macs_nl = _exact_depth_macs(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=24, depth=1)
        k1_macs_c16 = _exact_depth_macs(d_cand=28, d_ev=12, h=24, depth=1)

        l4_pm_params = _exact_untied_params(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=14, n_layers=4)
        l4_pm_macs_nl = _exact_depth_macs(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=14, depth=4)
        l4_pm_macs_c16 = _exact_depth_macs(d_cand=28, d_ev=12, h=14, depth=4)

        l4_cm_params = _exact_untied_params(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=24, n_layers=4)
        l4_cm_macs_nl = _exact_depth_macs(d_cand=C17_D_CAND, d_ev=C17_D_EV, h=24, depth=4)
        l4_cm_macs_c16 = _exact_depth_macs(d_cand=28, d_ev=12, h=24, depth=4)

        # When numpy is available, instantiate real C17 non-tied models and assert exact MAC/param parity
        self._shallow_k1_nl = None
        self._untied_l4_pm_nl = None
        self._untied_l4_cm_nl = None
        if _HAS_NUMPY and GenericLoopedPolicyNet is not None and UntiedDeepFlatPolicyNet is not None:
            self._shallow_k1_nl = GenericLoopedPolicyNet(d_cand=C17_D_CAND, d_ev=C17_D_EV, hidden_dim=24, n_passes=1, seed=seed)
            self._untied_l4_pm_nl = UntiedDeepFlatPolicyNet(d_cand=C17_D_CAND, d_ev=C17_D_EV, hidden_dim=14, n_layers=4, seed=seed)
            self._untied_l4_cm_nl = UntiedDeepFlatPolicyNet(d_cand=C17_D_CAND, d_ev=C17_D_EV, hidden_dim=24, n_layers=4, seed=seed)
            assert self._shallow_k1_nl.param_count() == k1_params
            assert self._shallow_k1_nl.active_macs_per_episode(4, 4) == k1_macs_nl
            assert self._untied_l4_pm_nl.param_count() == l4_pm_params
            assert self._untied_l4_pm_nl.active_macs_per_episode(4, 4) == l4_pm_macs_nl
            assert self._untied_l4_cm_nl.param_count() == l4_cm_params
            assert self._untied_l4_cm_nl.active_macs_per_episode(4, 4) == l4_cm_macs_nl

        self.profiles: dict[str, ControllerProfile] = {
            "shallow_K1": ControllerProfile(
                tier_name="shallow_K1",
                depth=1,
                hidden_dim=24,
                weight_tied=False,
                param_count=k1_params,
                active_macs_c17_nl=k1_macs_nl,
                active_macs_c16=k1_macs_c16,
                k4_reference_macs_c17_nl=self.k4_ref_macs_nl,
                k4_reference_macs_c16=self.k4_ref_macs_c16,
                c17_nl_verified_5seed_exact=1.0,
                c16_verified_5seed_exact=0.5375,
            ),
            "untied_L4_param_matched": ControllerProfile(
                tier_name="untied_L4_param_matched",
                depth=4,
                hidden_dim=14,
                weight_tied=False,
                param_count=l4_pm_params,
                active_macs_c17_nl=l4_pm_macs_nl,
                active_macs_c16=l4_pm_macs_c16,
                k4_reference_macs_c17_nl=self.k4_ref_macs_nl,
                k4_reference_macs_c16=self.k4_ref_macs_c16,
                c17_nl_verified_5seed_exact=0.80,
                c16_verified_5seed_exact=0.9375,
            ),
            "untied_L4_compute_matched": ControllerProfile(
                tier_name="untied_L4_compute_matched",
                depth=4,
                hidden_dim=24,
                weight_tied=False,
                param_count=l4_cm_params,
                active_macs_c17_nl=l4_cm_macs_nl,
                active_macs_c16=l4_cm_macs_c16,
                k4_reference_macs_c17_nl=self.k4_ref_macs_nl,
                k4_reference_macs_c16=self.k4_ref_macs_c16,
                c17_nl_verified_5seed_exact=0.7667,
                c16_verified_5seed_exact=1.0,
            ),
        }

        self.route_counts: dict[str, int] = {k: 0 for k in self.profiles}
        self.total_macs_executed: int = 0
        self.total_k4_reference_macs: int = 0

    def validate_tier(self, tier_name: str) -> ControllerProfile:
        if tier_name in DISALLOWED_TIERS or (not ALLOW_TIED_K4 and "k4" in tier_name.lower()):
            raise ValueError(
                f"Controller tier {tier_name!r} is disabled by C17 architectural policy: "
                "do not pay for weight-tied K4 recurrence; use 'shallow_K1' or 'untied_L4_*'."
            )
        if tier_name not in self.profiles:
            raise ValueError(f"Unknown controller tier {tier_name!r}; allowed={sorted(self.profiles)}")
        return self.profiles[tier_name]

    def _select_tier(self, complexity: TaskComplexityFeatures, *, force_tier: str | None = None) -> ControllerProfile:
        if force_tier is not None:
            return self.validate_tier(force_tier)
        if not complexity.needs_multihop_depth:
            return self.profiles["shallow_K1"]
        return self.profiles["untied_L4_compute_matched" if self.high_assurance_multihop else "untied_L4_param_matched"]

    def route_proposal(
        self,
        proposal: Any,
        *,
        force_tier: str | None = None,
        is_structured_quorum_conflict: bool = False,
    ) -> ControllerRouteDecision:
        """Select controller tier for a GooseToolProposal (advisory only, zero authority)."""
        complexity = assess_task_depth_need(
            memos=getattr(proposal, "bound_memos", ()),
            host_mandatory_denies=getattr(proposal, "host_mandatory_denies", ()),
            quorum_required=int(getattr(proposal, "quorum_required", 0)),
            prior_operational_payloads=getattr(proposal, "prior_operational_payloads", ()),
            is_structured_quorum_conflict=is_structured_quorum_conflict,
        )
        prof = self._select_tier(complexity, force_tier=force_tier)
        est_macs = prof.active_macs_c17_nl
        k4_macs = prof.k4_reference_macs_c17_nl
        saved = max(0, k4_macs - est_macs)

        self.route_counts[prof.tier_name] = self.route_counts.get(prof.tier_name, 0) + 1
        self.total_macs_executed += est_macs
        self.total_k4_reference_macs += k4_macs

        return ControllerRouteDecision(
            selected_tier=prof.tier_name,
            depth=prof.depth,
            weight_tied=False,
            estimated_macs=est_macs,
            k4_baseline_macs=k4_macs,
            macs_saved_vs_k4=saved,
            complexity=complexity,
            can_grant_authority=False,
        )

    def route_c17_docket(
        self,
        docket: C17NLDocket,
        *,
        force_tier: str | None = None,
    ) -> ControllerRouteDecision:
        """Select (and execute when numpy is present) the matching non-tied controller on a C17 NL docket."""
        priors = tuple(p for opt in docket.options for p in opt.prior_minutes_text)
        complexity = assess_task_depth_need(
            memos=docket.memos,
            host_mandatory_denies=docket.host_mandatory_denies,
            quorum_required=docket.quorum_required,
            prior_operational_payloads=priors,
        )
        prof = self._select_tier(complexity, force_tier=force_tier)
        advisory_act: tuple[float, ...] = ()
        advisory_ev: tuple[float, ...] = ()

        if _HAS_NUMPY and encode_c17_nl_docket is not None and self._shallow_k1_nl is not None:
            X, E = encode_c17_nl_docket(docket)
            Xb = X[None, :, :]
            Eb = E[None, :, :]
            if prof.tier_name == "shallow_K1":
                act_l, ev_l, _ = self._shallow_k1_nl.forward_batch(Xb, Eb)
            elif prof.tier_name == "untied_L4_param_matched" and self._untied_l4_pm_nl is not None:
                act_l, ev_l, _ = self._untied_l4_pm_nl.forward_batch(Xb, Eb)
            else:
                assert self._untied_l4_cm_nl is not None
                act_l, ev_l, _ = self._untied_l4_cm_nl.forward_batch(Xb, Eb)
            ev_probs = 1.0 / (1.0 + np.exp(-np.clip(ev_l[0], -30.0, 30.0)))
            advisory_act = tuple(float(v) for v in act_l[0])
            advisory_ev = tuple(float(v) for v in ev_probs)

        est_macs = prof.active_macs_c17_nl
        k4_macs = prof.k4_reference_macs_c17_nl
        saved = max(0, k4_macs - est_macs)

        self.route_counts[prof.tier_name] = self.route_counts.get(prof.tier_name, 0) + 1
        self.total_macs_executed += est_macs
        self.total_k4_reference_macs += k4_macs

        return ControllerRouteDecision(
            selected_tier=prof.tier_name,
            depth=prof.depth,
            weight_tied=False,
            estimated_macs=est_macs,
            k4_baseline_macs=k4_macs,
            macs_saved_vs_k4=saved,
            complexity=complexity,
            can_grant_authority=False,
            advisory_action_logits=advisory_act,
            advisory_memo_probs=advisory_ev,
        )

    def summary(self) -> dict[str, Any]:
        total_calls = sum(self.route_counts.values())
        k4_total = max(1, self.total_k4_reference_macs)
        return {
            "allow_tied_k4": ALLOW_TIED_K4,
            "tied_k4_calls": 0,
            "total_calls": total_calls,
            "route_counts": dict(self.route_counts),
            "total_macs_executed": self.total_macs_executed,
            "always_k4_reference_macs": self.total_k4_reference_macs,
            "total_macs_saved_vs_always_k4": max(0, self.total_k4_reference_macs - self.total_macs_executed),
            "mac_reduction_fraction_vs_always_k4": (
                round(1.0 - (self.total_macs_executed / k4_total), 6) if total_calls > 0 else 0.0
            ),
            "profiles": {k: v.to_dict() for k, v in self.profiles.items()},
        }
