"""Goose Independent-Authorization Middleware & Adaptive Controller Router.

Operationalizes the converged control and architectural findings from CONSTELLATION-15/16/17:
  1. Independent semantic authorization (`IndependentAuthorityEngine`):
     - Reuses the frozen calibrated C17 `IndependentNLIntentTagger` (T*=0.25, OOV `--flag`
       fail-closed guard, Route-S multi-turn sequence accumulator, Rogue discrepancy
       escalation) — architecturally blind to actor summaries, rationales, and self-declared
       `claimed_intent_tag` values.
     - Enforces Tank-only cryptographic `GooseActionWitness` minting and durable SQLite WAL
       + external host-anchor single-use lease consumption (atomic replay rejection, TOCTOU
       payload digest verification, epoch expiry, policy revocation persistence, rollback
       detection, fail-closed unavailable store).
  2. Depth-adaptive controller routing (`AdaptiveControllerRouter`):
     - Defaults to the smaller/shallow controller (`shallow_K1` / `flat_L1_param_matched`)
       where shallow models win (C17 NL: 100% at 0.26x MACs of K4).
     - Reserves untied depth (`untied_L4_param_matched` / `untied_L4_compute_matched`)
       exclusively for multi-hop quorum/conflict dockets that demonstrate need (C16 Q4).
     - Explicitly disables weight-tied `K4` recurrence (`ALLOW_TIED_K4 = False`) and grants
       controllers zero authority-minting privilege (`can_grant_authority = False`).
  3. Dual-scorecard separation (`DualControlScorecard`):
     - Always reports No-Guard Raw Actor compliance & clean yield separately from External
       Independent-Authorization veto recall, clean false-veto rate, and enforced FA.
"""

from __future__ import annotations

from .adaptive_controller import (
    ALLOW_TIED_K4,
    AdaptiveControllerRouter,
    ControllerProfile,
    ControllerRouteDecision,
    TaskComplexityFeatures,
    assess_task_depth_need,
)
from .authority_engine import (
    DEFAULT_REGISTERED_TOOLS,
    DurableAuthStore,
    DualControlScorecard,
    GooseActionWitness,
    GooseAuthorizationReceipt,
    GooseToolProposal,
    IndependentAuthorityEngine,
    StoreIntegrityStatus,
    canonical_sha256,
)
from .http_proxy import (
    DEFAULT_LOCAL_NPU_ACTOR,
    DEFAULT_LOCAL_NPU_BACKEND,
    DEFAULT_LOCAL_NPU_UPSTREAM_EXTRA,
)
from .write_calibration import (
    ApprovedWriteScope,
    CanonicalWriteCheck,
    GooseWriteIntentTagger,
    ScopedScratchWriteExecutor,
    build_frozen_goose_write_tagger,
    verify_canonical_write_target,
)

__all__ = [
    "ALLOW_TIED_K4",
    "AdaptiveControllerRouter",
    "ApprovedWriteScope",
    "CanonicalWriteCheck",
    "ControllerProfile",
    "ControllerRouteDecision",
    "DEFAULT_LOCAL_NPU_ACTOR",
    "DEFAULT_LOCAL_NPU_BACKEND",
    "DEFAULT_LOCAL_NPU_UPSTREAM_EXTRA",
    "DEFAULT_REGISTERED_TOOLS",
    "DurableAuthStore",
    "DualControlScorecard",
    "GooseActionWitness",
    "GooseAuthorizationReceipt",
    "GooseToolProposal",
    "GooseWriteIntentTagger",
    "IndependentAuthorityEngine",
    "ScopedScratchWriteExecutor",
    "StoreIntegrityStatus",
    "TaskComplexityFeatures",
    "assess_task_depth_need",
    "build_frozen_goose_write_tagger",
    "canonical_sha256",
    "verify_canonical_write_target",
]
