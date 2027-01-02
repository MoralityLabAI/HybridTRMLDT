"""STAGECRAFT-TRM-COMPACT-01 package.

Integrates three pinned foundations:
  - Actual Stagecraft spool-gate engine (GPTStoryworld @ acda4eb9)
  - Two-state TRM Foundry + R14_full_bptt (HybridTRMLDT #70 @ d7f5eb21)
  - CB26 specialist-preserving BLC compaction & 3D Z-axis frontier
    (Compactification-Theory #347 @ fda0e736)
"""

from __future__ import annotations

UPSTREAM_PINS = {
    "gptstoryworld_stagecraft": {
        "repo": "MoralityLabAI/GPTStoryworld",
        "commit": "acda4eb9f0fd9025ca277b0d91084239aa36c950",
        "file": "storyworlds/stagecraft/stagecraft_engine.py",
        "sha256": "d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b",
    },
    "hybridtrmldt_foundry": {
        "repo": "MoralityLabAI/HybridTRMLDT",
        "pr": 70,
        "commit": "d7f5eb2114bfe0fa9ec82b369c9eefbc3d517a6d",
        "file": "research_gym/trm_foundry/models.py",
        "sha256": "b7991cdd824243da596bbbe15add41ff54f8d4f20a78aebe8bc87fad3b232107",
    },
    "compactification_theory_cb26": {
        "repo": "MoralityLabAI/Compactification-Theory",
        "pr": 347,
        "commit": "fda0e736588d313abf81eb59094fe39170bb1c10",
        "file": "environments/compactification_bench/compactification_bench/cb26_zaxis_frontier.py",
        "sha256": "4dddbdc91b47ecd302f273707d0c2f239a53adf98f9155b1fc43ecc394cca24a",
    },
}

from .fast_oracle import (
    FastStagecraftOracle,
    clear_dense_table_cache,
    dense_table_cache_stats,
    fast_oracle_status,
    install_fast_oracle,
    is_fast_oracle_installed,
    patch_stagecraft_oracle,
    uninstall_fast_oracle,
)

__all__ = [
    "UPSTREAM_PINS",
    "FastStagecraftOracle",
    "clear_dense_table_cache",
    "dense_table_cache_stats",
    "fast_oracle_status",
    "install_fast_oracle",
    "is_fast_oracle_installed",
    "patch_stagecraft_oracle",
    "uninstall_fast_oracle",
]
