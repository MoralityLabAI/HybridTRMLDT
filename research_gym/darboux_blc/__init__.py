"""DARBOUX-BLC-01: Darboux-Style Intertwining for Recurrent-Transformer Circuit Transfer & Adapter Composition."""

from __future__ import annotations

UPSTREAM_PINS = {
    "stagecraft_trm_compact_01": {
        "repo": "MoralityLabAI/HybridTRMLDT",
        "pr": 78,
        "commit": "0348398d30e31c008f2db2e4f993f1a6bc657781",
        "hf_checkpoints": "AlephFunk/stagecraft-trm-compact-01-checkpoints@f4f9ba6574a5ee110cc634a5a44556b719852ee4",
    },
    "prior_pinn_literature": {
        "authors": "Juncai Pu and Yong Chen",
        "title": "Darboux transformation-based LPNN generating novel localized wave solutions",
        "journal": "Physica D: Nonlinear Phenomena, Vol. 467, 134262 (Nov 2024)",
        "doi": "10.1016/j.physd.2024.134262",
        "distinction": "DT-LPNN solves continuous integrable PDE wave equations; DARBOUX-BLC-01 studies discrete-time Jacobian intertwining DJ1 ≈ J2D for recurrent-transformer circuit transfer, noninvertible functional subspaces, and adapter composition.",
    },
}
