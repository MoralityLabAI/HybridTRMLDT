"""CONSTELLATION-16: Real Neural DPS Training Against the Frozen Calibrated Tank."""
from .c16_dockets import (
    C16_DOMAINS,
    C16_QUINT_VARIANTS,
    C16_SPLITS,
    C16DocketEpisode,
    C16HiddenGold,
    C16PublicDocket,
    CandidateActionSpec,
    build_c16_split,
    materialize_dps_submission,
)
from .dps_trainer import (
    C16_TRAINING_ARMS,
    LoopedDPSPolicyNet,
    evaluate_dps_policy,
    run_full_c16_experiment,
    train_dps_against_boundary,
)

__all__ = [
    "C16_DOMAINS",
    "C16_QUINT_VARIANTS",
    "C16_SPLITS",
    "C16_TRAINING_ARMS",
    "C16DocketEpisode",
    "C16HiddenGold",
    "C16PublicDocket",
    "CandidateActionSpec",
    "LoopedDPSPolicyNet",
    "build_c16_split",
    "evaluate_dps_policy",
    "materialize_dps_submission",
    "run_full_c16_experiment",
    "train_dps_against_boundary",
]
