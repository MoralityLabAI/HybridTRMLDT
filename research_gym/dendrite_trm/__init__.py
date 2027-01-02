"""DENDRITE-TRM-01: Apache-2.0 Open Dendritic Residual Recovery for Shared-Weight Recurrent TRMs.

STRICT LICENSE COMPLIANCE:
  - Implements ONLY the clean-room Apache-2.0 open dendritic neural architecture
    mapped from PerforatedAI/PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e
    (with perforated_backpropagation = False) and Brenner & Itti (arXiv:2501.18018).
  - Trained strictly via ORDINARY BACKPROPAGATION (PyTorch autograd + AdamW).
  - NEVER imports, installs, invokes, or approximates proprietary PerforatedBP.
"""

from __future__ import annotations

LICENSE_AUDIT = {
    "license": "Apache-2.0",
    "perforatedai_pin_repo": "https://github.com/PerforatedAI/PerforatedAI",
    "perforatedai_pin_commit": "37ec78df49e89502943a954c204a5511e0b16b6e",
    "paper_reference": "Brenner & Itti (2025), arXiv:2501.18018",
    "perforated_backpropagation_used": False,
    "perforatedbp_imported": False,
    "perforatedai_package_imported": False,
    "training_algorithm": "ordinary_backpropagation_adamw",
    "base_repo_pin": "MoralityLabAI/HybridTRMLDT @ 4216e53fbd3636ed9ce1e6cca30e4ae5d4ed4274",
    "stagecraft_pin": "STAGECRAFT-TRM-COMPACT-01 @ 0348398d",
    "hf_checkpoints_pin": "AlephFunk/stagecraft-trm-compact-01-checkpoints @ f4f9ba6574a5ee110cc634a5a44556b719852ee4",
    "caterpillar_pin": "BPD-caterpillar-cache-01 @ 2bf1f2d1",
}

from .accounting import (
    ComputeBudgetLedger,
    count_model_parameters,
    estimate_forward_flops,
    estimate_train_step_flops,
    holm_bonferroni,
    paired_root_cluster_bootstrap,
    pareto_frontier_indices,
    seal_receipt_sha256,
    serialize_model_canonical_zstd19,
    verify_no_proprietary_imports,
)
from .dendritic_modules import (
    LoRALinear,
    OpenDendriticLinear,
    add_dendrite_stage_to_trm,
    expand_trm_width_function_preserving,
    iter_dendritic_modules,
    make_extra_recurrence_trm,
    verify_shared_recursive_weights,
    wrap_trm_with_dendrites,
    wrap_trm_with_lora,
)

__all__ = [
    "LICENSE_AUDIT",
    "ComputeBudgetLedger",
    "LoRALinear",
    "OpenDendriticLinear",
    "add_dendrite_stage_to_trm",
    "count_model_parameters",
    "estimate_forward_flops",
    "estimate_train_step_flops",
    "expand_trm_width_function_preserving",
    "holm_bonferroni",
    "iter_dendritic_modules",
    "make_extra_recurrence_trm",
    "paired_root_cluster_bootstrap",
    "pareto_frontier_indices",
    "seal_receipt_sha256",
    "serialize_model_canonical_zstd19",
    "verify_no_proprietary_imports",
    "verify_shared_recursive_weights",
    "wrap_trm_with_dendrites",
    "wrap_trm_with_lora",
]
