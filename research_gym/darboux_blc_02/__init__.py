"""DARBOUX-BLC-02: Locality Capacity Gates, Cheap Screening, and Anti-Interference Adapter Retention.

Extends DARBOUX-BLC-01 (HybridTRMLDT PR #82 @ 4216e53f) in direct response to the global rank-16
intertwiner rejection in D-ADAPTER-01 (DataGoblin @ 163c73d9, 5.7% 2-pass 34-layer JVP energy,
calibrated NLL surviving direction shuffling, 18.1% combined-adapter pass rate < 19.4% frozen base).

Core principles operationalized in this package:
  1. Stop fitting ungated global D across deep composed stacks.
  2. Test locality first via per-layer, per-visit, and multi-visit JVP energy curves + live
     subspace causal retention ablations; enforce a preregistered Locality Capacity Gate before
     fitting any transport operator D.
  3. Retain cheap zero/low-cost screening (ordinary adapter cosine similarity, activation PCA/CCA)
     and benchmark it head-to-head against gated local transport, ungated global D, and
     coordinate-rotated shuffled_dir_d controls.
  4. Never assume adapter composition helps: compare naive blending and zero-shot conjugation
     against explicit anti-interference & retention training on a non-compensatory 3D EvalMath
     frontier (Specialist A, Specialist B, Frozen-Base Retention).
"""

from __future__ import annotations

STUDY_ID = "DARBOUX-BLC-02"

UPSTREAM_PINS = {
    "darboux_blc_01_pr": "MoralityLabAI/HybridTRMLDT#82",
    "darboux_blc_01_commit": "4216e53fbd3636ed9ce1e6cca30e4ae5d4ed4274",
    "d_adapter_01_branch": "MoralityLabAI/DataGoblin@163c73d9 (research/d-adapter-01-intertwiner-arena)",
    "stagecraft_trm_compact_01_pr": "MoralityLabAI/HybridTRMLDT#78",
    "stagecraft_trm_compact_01_commit": "0348398d30e31c008f2db2e4f993f1a6bc657781",
    "stagecraft_checkpoints_hf": "AlephFunk/stagecraft-trm-compact-01-checkpoints@f4f9ba6574a5ee110cc634a5a44556b719852ee4",
    "stagecraft_engine_pin": "MoralityLabAI/GPTStoryworld@acda4eb9f0fd9025ca277b0d91084239aa36c950",
}
