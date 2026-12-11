"""Reusable Jinn village + recurrent LDT/TRM BPD instrumentation and Beast integration.

Derived from JINN-VILLAGE-BPD-01. Works strictly with frozen existing models and
fresh development roots without touching any historical sealed evaluation splits.
"""

from research_gym.village_bpd.council_bridge import (
    CHARACTERS,
    ROUTE_OF_CHARACTER,
    VillageAuthorityController,
    VillageCouncilConfig,
    VillageStateRules,
    apply_owner_intervention,
    run_council_decision,
)
from research_gym.village_bpd.instrumentation import (
    ArchitectureAudit,
    BPDLoopIntervention,
    AdaptiveHaltConfig,
    InstrumentedValueStudent,
    PassTrace,
    audit_architecture,
    jvp_vjp_spectral_sketch,
)
from research_gym.village_bpd.worlds import (
    FRESH_NAMESPACE,
    REVISED_PERSONAS,
    analytic_preference_scores,
    counterfactual_pair,
    fresh_world,
    fresh_world_ids,
    symbolic_upper_scores,
)

__all__ = [
    "CHARACTERS",
    "FRESH_NAMESPACE",
    "REVISED_PERSONAS",
    "ROUTE_OF_CHARACTER",
    "AdaptiveHaltConfig",
    "ArchitectureAudit",
    "BPDLoopIntervention",
    "InstrumentedValueStudent",
    "PassTrace",
    "VillageAuthorityController",
    "VillageCouncilConfig",
    "VillageStateRules",
    "analytic_preference_scores",
    "apply_owner_intervention",
    "audit_architecture",
    "counterfactual_pair",
    "fresh_world",
    "fresh_world_ids",
    "jvp_vjp_spectral_sketch",
    "run_council_decision",
    "symbolic_upper_scores",
]
