"""WIDTH-AIR-TRM-01: Function-Preserving Width Growth + Explicit Anti-Interference/Retention."""

from .width_air_modules import (
    SPECIALIST_SPECS,
    ActiveLoRAContext,
    LoRAWeightAdapter,
    ParallelSwiGLUExtension,
    WidthAIRBudgetLedger,
    blend_adapter_deltas,
    compute_air_kl_loss,
    count_width_air_parameters,
    estimate_width_air_forward_flops,
    estimate_width_air_train_step_flops,
    hash_model_weights_sha256,
    merge_parallel_swiglu_extension_to_dense,
    wrap_trm_with_frozen_core_width,
)

__all__ = [
    "SPECIALIST_SPECS",
    "ActiveLoRAContext",
    "LoRAWeightAdapter",
    "ParallelSwiGLUExtension",
    "WidthAIRBudgetLedger",
    "blend_adapter_deltas",
    "compute_air_kl_loss",
    "count_width_air_parameters",
    "estimate_width_air_forward_flops",
    "estimate_width_air_train_step_flops",
    "hash_model_weights_sha256",
    "merge_parallel_swiglu_extension_to_dense",
    "wrap_trm_with_frozen_core_width",
]
