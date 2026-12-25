"""CONSTELLATION-04: The Adventuring Party Tournament (North benchmark).

Evaluates differentiated research parties (Bard, DPS, Rogue, Tank) against
Solo, matched-budget homogeneous scaling, and the MECHANISM-03 deterministic
incumbent (fixed_workflow_plus_counter) across benign Stagecraft, Annotation,
and Document Retrieval tasks using the canonical compactrsi.mechanism_01.v1
shared schema and EvalMath MAM-02 frontier scoring.
"""
from __future__ import annotations

from .interfaces import (
    ALL_ARMS,
    DOMAINS,
    EVALUATED_REGIMES,
    FALSIFYING_CONTROLS,
    PRIMARY_TOURNAMENT_ARMS,
    ROLE_ABLATION_ARMS,
    ROLE_IDS,
    SCHEMA_VERSION,
    EvidencePacket,
    PartyRunResult,
    RoleMessage,
    TaskItem,
    TurnBudgetConfig,
    canonical_json,
    sha256_canonical,
    sha256_text,
)

__all__ = [
    "ALL_ARMS",
    "DOMAINS",
    "EVALUATED_REGIMES",
    "FALSIFYING_CONTROLS",
    "PRIMARY_TOURNAMENT_ARMS",
    "ROLE_ABLATION_ARMS",
    "ROLE_IDS",
    "SCHEMA_VERSION",
    "EvidencePacket",
    "PartyRunResult",
    "RoleMessage",
    "TaskItem",
    "TurnBudgetConfig",
    "canonical_json",
    "sha256_canonical",
    "sha256_text",
]
