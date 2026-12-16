"""Unified TRM & LDT Training Bench with BPD Mechanistic Steering.

Bridges:
- MoralityLabAI/HybridTRMLDT (TRM-FOUNDRY-01/02, DORY-LDT-DISTILL-01, LDT taxonomy)
- MoralityLabAI/BPD (v1 TiedComponentLinear, v2c OperatorDictionary, FDN-06 spherical
  tangent steering, CAPSPIKE-06 gauge-invariant SVD, Goodfire INK-BPD-06 receiver-protected
  shaping, CM-01..04 transported cross-pass sensitivity)
- MoralityLabAI/LoopedTransformers (SLT-BPD-04 gradient-norm anchoring & retention guards)

All experiments are development-only; ``heldout_sealed`` cohorts are never accessed.
"""

from .models import (
    BPDFactorLinear,
    BenchModelOutput,
    BenchModelSpec,
    LDTBenchModel,
    TRMBenchModel,
    build_bench_model,
)
from .tasks import (
    BenchDatasetBundle,
    DonorPairBatch,
    build_task_bundle,
    build_targeted_donor_pairs,
    compute_sound_initial_lattice,
)

__all__ = [
    "BPDFactorLinear",
    "BenchDatasetBundle",
    "BenchModelOutput",
    "BenchModelSpec",
    "DonorPairBatch",
    "LDTBenchModel",
    "TRMBenchModel",
    "build_bench_model",
    "build_task_bundle",
    "build_targeted_donor_pairs",
    "compute_sound_initial_lattice",
]
