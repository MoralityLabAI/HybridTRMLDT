"""LoopFactor-Bench v1: Aggregated Public TRM/LDT/dLLM Suite & Utilization-vs-Meta-Learning Factorization."""

from .factored_bench import (
    CELL_NAMES,
    LOOPFACTOR_SEQ_LEN,
    LoopFactorBundle,
    build_loopfactor_bundle,
    build_text_latin_probe_cases,
    enumerate_color_rules,
    evaluate_corridor_reachability,
    evaluate_latin_chain,
    partition_color_rules,
    verify_loopfactor_example,
)
from .models_and_metrics import (
    NonLoopedBenchModel,
    build_loopfactor_model,
    compute_factor_decomposition,
)
from .public_suite import (
    PUBLIC_SUITE_FAMILIES,
    PUBLIC_SUITE_REGISTRY,
    generate_public_family,
    verify_public_example,
)

__all__ = [
    "CELL_NAMES",
    "LOOPFACTOR_SEQ_LEN",
    "PUBLIC_SUITE_FAMILIES",
    "PUBLIC_SUITE_REGISTRY",
    "LoopFactorBundle",
    "NonLoopedBenchModel",
    "build_loopfactor_bundle",
    "build_loopfactor_model",
    "build_text_latin_probe_cases",
    "compute_factor_decomposition",
    "enumerate_color_rules",
    "evaluate_corridor_reachability",
    "evaluate_latin_chain",
    "generate_public_family",
    "partition_color_rules",
    "verify_loopfactor_example",
    "verify_public_example",
]
