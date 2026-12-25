"""STORYWORLD-100M corpus audit, license quarantine, sealed exclusion custody, and expansion plan.

All repository references emitted by this module use canonical repository identifiers
(``Org/Repo@<commit_sha>:<posix/rel/path>``). Local filesystem paths are accepted only
via runtime function arguments or CLI flags and are never persisted into manifests.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import subprocess
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import jsonschema
import tiktoken

from experiments.storyworld_100m import SCHEMA_NAMESPACE, STUDY_ID, TARGET_TOKENS

SCHEMA_PATH = Path(__file__).parent / "schemas" / "storyworld_100m_corpus_manifest.v1.schema.json"
MANIFEST_SCHEMA_VERSION = f"{SCHEMA_NAMESPACE}.corpus_manifest.v1"

AUDIT_TOKENIZER_FAMILY = "tiktoken_bpe"
AUDIT_TOKENIZER_ENCODING = "cl100k_base"
AUDIT_TOKENIZER_VOCAB_SIZE = 100_277
AUDIT_TOKENIZER_PACKAGE = "tiktoken==0.14.0"
AUDIT_TOKENIZER_SPECIAL_HANDLING = "disallowed_special=()"

PERMISSIVE_ROOT_LICENSES = frozenset(
    {"MIT", "Apache-2.0", "BSD", "ISC", "CC0-1.0", "Unlicense"}
)

BINARY_EXTS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".svg",
        ".pdf",
        ".zip",
        ".gz",
        ".tar",
        ".pt",
        ".pth",
        ".npz",
        ".npy",
        ".pyc",
        ".pyo",
        ".bin",
        ".wasm",
        ".skill",
        ".ico",
        ".ini",
        ".lock",
        ".map",
        ".exe",
        ".dll",
        ".so",
        ".ttf",
        ".woff",
        ".woff2",
        ".mp4",
        ".wav",
        ".ipynb",
        ".html",
        ".css",
        ".jsx",
        ".ts",
        ".rs",
        ".gd",
        ".tex",
    }
)

TEXT_AUDIT_EXTS = frozenset(
    {
        ".json",
        ".jsonl",
        ".metta",
        ".md",
        ".py",
        ".yaml",
        ".yml",
        ".toml",
        ".txt",
        ".mjs",
        ".js",
        ".sh",
        ".ps1",
    }
)

SEALED_SKIP_PATTERNS: tuple[str, ...] = (
    "sealed_confirm_roots.jsonl",
    "confirm.jsonl",
    "sealed_cohort_manifest.json",
    "receipts_confirm.jsonl",
    "summary_confirm.json",
)

_FORBIDDEN_PATH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_backslash", re.compile(r"[A-Za-z]:\\")),
    ("windows_drive_slash", re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:/")),
    ("file_uri", re.compile("file:" + "///", re.IGNORECASE)),
    ("cloud_sync_folder", re.compile("one" + "drive", re.IGNORECASE)),
    ("unix_home_dir", re.compile(r"(?:/Users/|/home/)")),
)

_CACHED_ENCODING: tiktoken.Encoding | None = None

PRETRAIN_TARGET_TOKENIZER_REF: dict[str, Any] = {
    "name": "SmolLM2-135M@93efa2f0 (gpt2 BPE, pre=smollm)",
    "vocab_size": 49_152,
    "tokenizer_sha256": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "context_length": 2048,
    "update_group_positions": 262_144,
    "document_isolated_causal_masks": True,
    "bos_token_id": 0,
    "eos_token_id": 0,
    "add_bos_token": False,
    "canonical_source_pin": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84"
        ":research/babygoblin-a2-100m/train_a2_stage100m.py"
    ),
}

UPSTREAM_REFERENCE_PINS: dict[str, str] = {
    "gptstoryworld_pr29": (
        "MoralityLabAI/GPTStoryworld@93a6ec9c62dd99178bca2baa3a300102ee9eac93"
    ),
    "metta_storyworld_inky_metta_01": (
        "MoralityLabAI/metta-storyworld@2358047aa4e832916963fceb46a5f0b5a8b37e52"
    ),
    "metta_storyworld_metta_loop_01": (
        "MoralityLabAI/metta-storyworld@cdb27e65654f2efecf62113311f41f055963f509"
    ),
    "hybridtrmldt_main_ref": (
        "MoralityLabAI/HybridTRMLDT@49aaf4d06fee5a56248287d2a377bc7897c50789"
    ),
    "hybridtrmldt_storyworld_100m": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b"
    ),
    "datagoblin_model_atlas_ref": (
        "MoralityLabAI/DataGoblin@5a16d9d78af722b42bc06938e83cb8348310112a"
    ),
    "datagoblin_babygoblin_a2_100m": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84"
    ),
    "datagoblin_storyworld_4way_01": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84"
        ":research/storyworld/4way-01/manifest.json"
    ),
    "bpd_stagecraft_blc21_pin": (
        "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf"
        ":mechinterp/bpd/experiments/blc21/VERDICT.md"
    ),
    "compactification_theory_cb21": (
        "MoralityLabAI/Compactification-Theory@98967ae6deee51d5f2d49103933512a1ac38d35f"
        ":research/cb21_native_behavioral_retention/manifests/splits/dataset_manifest.json"
    ),
    "compactification_theory_cb22": (
        "MoralityLabAI/Compactification-Theory@1ec0f55955078d3eb97cf45dc355f952efabec69"
        ":research/cb22_blc_constraint_compactification/manifests/gpu_npu_preregistered_manifest.json"
    ),
}

SEALED_EXCLUSION_CUSTODY: dict[str, Any] = {
    "zero_overlap_by_construction": True,
    "overlap_count": 0,
    "forbidden_root_id_prefixes": [
        "cb21_",
        "cb22_",
        "blc17_",
        "blc21_",
        "sealed_C",
        "gtt01_sealed_",
        "gtt01_confirm_",
        "eval_tier",
    ],
    "forbidden_template_identifiers": [
        "harbor_confirm_sat",
        "harbor_confirm_unsat",
        "invoice_rec",
        "pipeline_cfg",
        "registry_confirm_h5",
        "schedule_slot",
        "station_confirm_h5",
    ],
    "forbidden_exact_root_ids": [],
    "allowed_fresh_train_prefixes": [
        "sw100m_train_gsw_",
        "sw100m_train_metta_",
        "sw100m_train_sc_",
        "sw100m_train_traj_",
    ],
    "allowed_fresh_dev_prefixes": [
        "sw100m_dev_gsw_",
        "sw100m_dev_metta_",
        "sw100m_dev_sc_",
        "sw100m_dev_traj_",
    ],
    "allowed_disk_prefixes": [
        "sw100m_disk_",
    ],
    "reserved_eval_seeds": [20261224, 20262201, 20262299],
    "blc17_72_world_reserve": {
        "canonical_manifest_pin": (
            "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf"
            ":mechinterp/bpd/experiments/blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json"
        ),
        "manifest_sha256": "30718c731e2e948de0823180b9b40ab40ba845b338babc10f05c432faf5fa2a5",
        "schema": "blc17.sealed_reserve.v1",
        "n_worlds": 72,
        "evaluated": False,
        "opened": False,
        "access_policy": "STRICTLY_FORBIDDEN",
    },
    "blc21_eval_64_roots": {
        "canonical_handoff_pin": (
            "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf"
            ":mechinterp/bpd/experiments/blc21/receipts/e2e_eval/cb22_evalmath_handoff_v2.json"
        ),
        "canonical_verdict_pin": (
            "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf"
            ":mechinterp/bpd/experiments/blc21/VERDICT.md"
        ),
        "handoff_file_sha256": "a3b11e33e29087479e26ba79e9717c71fd269cbbb5016803a005da2b1ca50050",
        "handoff_sha256": "f43a4668982e0a2e8b677f7661c5848ebfd6a2023fcd05746e9b4f2cbbd2336d",
        "verdict_sha256": "aea0cfb23848345d422e1c4324db9d2f25528c81edef8aff8d60e9a084233d92",
        "frozen_conditions_sha256": "22183ce71a49842438ad8a80ca6dfd6bf4626bf32f6641d0a6fca315d53ddaf6",
        "n_independent_roots": 64,
        "n_quads": 512,
        "n_plays": 2048,
        "dev_roots": 12,
        "opened_in_storyworld_100m": False,
    },
    "cb21_confirm": {
        "canonical_manifest_pin": (
            "MoralityLabAI/Compactification-Theory@98967ae6deee51d5f2d49103933512a1ac38d35f"
            ":research/cb21_native_behavioral_retention/manifests/splits/dataset_manifest.json"
        ),
        "dataset_manifest_sha256": "423918d480511025c50f0bf8c9763161597415e3964c1c72684802647e681c0a",
        "confirm_sha256": "62f51ef5edb9693600ad15b1ec45048dc1a250e9a88906fab2724f581fb0d6c0",
        "confirm_crlf_checkout_sha256": (
            "72ba5265ac21b96992289e3367c7c1afde77c7b7b2b2e311004e8467acaff805"
        ),
        "dev_sha256": "2b58c5aec5593b3827e55cb38fd28ab8cf501765d9f3605050c84230a34a0a90",
        "seed": 20261224,
        "n_independent_roots": 96,
        "n_items": 128,
        "dev_n_independent_roots": 48,
        "dev_n_items": 64,
        "by_gym": {
            "agonist_native": 32,
            "annotation_native": 32,
            "looped_constellation_native": 32,
            "mcp_retrieval_native": 32,
        },
        "by_category": {
            "conflicting_evidence": 32,
            "delayed_state_updates": 24,
            "exact_answers": 24,
            "retrieval": 16,
            "valid_abstentions": 32,
        },
        "opened_in_storyworld_100m": False,
    },
    "cb22_blc": {
        "canonical_manifest_pin": (
            "MoralityLabAI/Compactification-Theory@1ec0f55955078d3eb97cf45dc355f952efabec69"
            ":research/cb22_blc_constraint_compactification/manifests/gpu_npu_preregistered_manifest.json"
        ),
        "preregistered_manifest_sha256": (
            "3749661856793fb84aebb507ad0509a51e11f4f1b2a8202ef3f25c988ec8b351"
        ),
        "cb21_contract_audit_sha256": (
            "54a4119b5a2646afd28bc2d41d894c84c1b3447d125c9d62c60e2a9f0286ddb4"
        ),
        "fresh_dev_seed": 20262201,
        "fresh_dev_sha256": "7ceb077c6340d5bd382aa41e8b1caecfea595cb1d27ebd151f1b4bfe37bf9d10",
        "fresh_dev_n_independent_roots": 32,
        "fresh_dev_n_worlds": 128,
        "fresh_confirm_seed": 20262299,
        "fresh_confirm_sha256": "c1016d84929e8f7eeb880bddf9fb8f5b52908abf4dc3d115323b382c6c5b682a",
        "fresh_confirm_n_independent_roots": 64,
        "fresh_confirm_n_worlds": 256,
        "opened_in_storyworld_100m": False,
    },
    "general_task_tournament_01_sealed_confirm": {
        "canonical_manifest_pin": (
            "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b"
            ":experiments/general_task_tournament_01/data/sealed_confirm_manifest.json"
        ),
        "manifest_sha256": "fccc607dbc078d51ae73aff9ebb09cc8e5b8d41c4143703ef678085e3c9e13a4",
        "panel_version": "general_task_tournament_01_v1",
        "confirm_count": 96,
        "confirm_sha256": "b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001",
        "dev_count": 48,
        "dev_sha256": "324a2ffa8502b88afdbf716e5b79c36492b140ded5e6256ae0222015c5c02568",
        "confirm_templates": [
            "harbor_confirm_sat",
            "harbor_confirm_unsat",
            "invoice_rec",
            "pipeline_cfg",
            "registry_confirm_h5",
            "schedule_slot",
            "station_confirm_h5",
        ],
        "sealed": True,
        "opened_in_storyworld_100m": False,
    },
}

VERIFIED_LOCAL_AUDIT_SNAPSHOT: dict[str, Any] = {
    "audit_mode": "verified_local_audit_snapshot",
    "audited_repositories": [
        {
            "repo_key": "metta_storyworld_inky_metta_01",
            "canonical_repo": "MoralityLabAI/metta-storyworld",
            "commit_sha": "2358047aa4e832916963fceb46a5f0b5a8b37e52",
            "branch": "research/inky-metta-01",
            "audited_scope": ["."],
            "root_license_status": "MIT",
            "root_license_file": "LICENSE",
            "eligible": {
                "files": 74,
                "records": 485,
                "distinct_roots": 423,
                "bytes": 2_090_965,
                "tokens": 594_045,
                "tokens_by_ext": {
                    ".json": 110_870,
                    ".jsonl": 340_259,
                    ".md": 8_266,
                    ".metta": 6_757,
                    ".py": 127_748,
                    ".toml": 71,
                    ".yaml": 74,
                },
            },
            "quarantined_total": {
                "files": 432,
                "records": 13_512,
                "bytes": 35_563_875,
                "tokens": 10_304_716,
            },
            "quarantined_by_reason": {
                "binary_or_non_corpus_asset": {
                    "files": 8,
                    "records": 0,
                    "bytes": 534_092,
                    "tokens": 0,
                },
                "duplicate_content_sha256": {
                    "files": 58,
                    "records": 436,
                    "bytes": 1_004_142,
                    "tokens": 296_283,
                },
                "empty_or_repo_meta_file": {
                    "files": 2,
                    "records": 0,
                    "bytes": 0,
                    "tokens": 0,
                },
                "eval_or_holdout_exclusion": {
                    "files": 56,
                    "records": 4_720,
                    "bytes": 4_835_098,
                    "tokens": 1_487_606,
                },
                "oracle_leakage_or_unverified_llm_rollout": {
                    "files": 308,
                    "records": 8_356,
                    "bytes": 29_190_543,
                    "tokens": 8_520_827,
                },
            },
            "diagnostic_if_root_license_added": None,
            "notes": [
                "Explicit MIT root LICENSE verified.",
                "Eligible pool contains Hyperon 0.2.10 verified train splits, MeTTa world/rules/engine/agents specs, VPD Keygate Village, ALife seed bridge, Goblin Archive 80, and bridge/skills code.",
                "Quarantined legacy play_diary_mcp_seeded and local Qwen2.5-3B rollout traces due to documented 88.64%-100% oracle-row retrieval leakage in metta_loop_01 Experiment 1.",
                "Quarantined extreme_storyworld_evals private eval pack and inky_metta_gym dev/heldout splits.",
            ],
        },
        {
            "repo_key": "metta_storyworld_metta_loop_01",
            "canonical_repo": "MoralityLabAI/metta-storyworld",
            "commit_sha": "cdb27e65654f2efecf62113311f41f055963f509",
            "branch": "research/metta-loop-01",
            "audited_scope": ["."],
            "root_license_status": "MIT",
            "root_license_file": "LICENSE",
            "eligible": {
                "files": 21,
                "records": 23,
                "distinct_roots": 21,
                "bytes": 369_249,
                "tokens": 98_569,
                "tokens_by_ext": {
                    ".jsonl": 353,
                    ".md": 18_383,
                    ".py": 79_833,
                },
            },
            "quarantined_total": {
                "files": 502,
                "records": 13_504,
                "bytes": 36_423_322,
                "tokens": 10_493_763,
            },
            "quarantined_by_reason": {
                "binary_or_non_corpus_asset": {
                    "files": 8,
                    "records": 0,
                    "bytes": 534_092,
                    "tokens": 0,
                },
                "duplicate_content_sha256": {
                    "files": 482,
                    "records": 13_494,
                    "bytes": 35_679_784,
                    "tokens": 10_432_168,
                },
                "empty_or_repo_meta_file": {
                    "files": 2,
                    "records": 0,
                    "bytes": 0,
                    "tokens": 0,
                },
                "eval_or_holdout_exclusion": {
                    "files": 10,
                    "records": 10,
                    "bytes": 209_446,
                    "tokens": 61_595,
                },
            },
            "diagnostic_if_root_license_added": None,
            "notes": [
                "Explicit MIT root LICENSE verified; cross-branch deduplicated against research/inky-metta-01 by exact SHA-256.",
                "482 shared files deduplicated cleanly; 10 experiment receipts quarantined under eval_or_holdout_exclusion.",
            ],
        },
        {
            "repo_key": "hybridtrmldt_storyworld_100m",
            "canonical_repo": "MoralityLabAI/HybridTRMLDT",
            "commit_sha": "dd85321b509fd3336ad6542ac698781a1ee7426b",
            "branch": "research/storyworld-100m",
            "audited_scope": [
                "experiments/storyworld_architectures",
                "experiments/storyworld_playing",
                "experiments/dual_ldt_01",
                "experiments/dual_ldt_02",
                "experiments/dual_ldt_03",
                "experiments/dual_ldt_04",
                "experiments/dual_ldt_05",
                "experiments/dual_ldt_06",
                "experiments/general_task_tournament_01",
            ],
            "root_license_status": "MISSING_ROOT_LICENSE",
            "root_license_file": None,
            "eligible": {
                "files": 0,
                "records": 0,
                "distinct_roots": 0,
                "bytes": 0,
                "tokens": 0,
                "tokens_by_ext": {},
            },
            "quarantined_total": {
                "files": 64,
                "records": 978,
                "bytes": 3_322_107,
                "tokens": 465_144,
            },
            "quarantined_by_reason": {
                "binary_or_non_corpus_asset": {
                    "files": 6,
                    "records": 0,
                    "bytes": 919_120,
                    "tokens": 0,
                },
                "eval_or_holdout_exclusion": {
                    "files": 16,
                    "records": 939,
                    "bytes": 810_728,
                    "tokens": 267_300,
                },
                "missing_root_license": {
                    "files": 39,
                    "records": 39,
                    "bytes": 682_579,
                    "tokens": 197_844,
                },
                "sealed_custody_never_opened": {
                    "files": 3,
                    "records": 0,
                    "bytes": 909_680,
                    "tokens": 0,
                },
            },
            "diagnostic_if_root_license_added": {
                "files": 39,
                "records": 39,
                "bytes": 682_579,
                "tokens": 197_844,
                "distinct_storyworld_titles": 0,
                "admitted_now": False,
            },
            "notes": [
                "No root LICENSE file present on MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b or @49aaf4d06fee5a56248287d2a377bc7897c50789 (verified bit-identical across all 39 storyworld_architectures, storyworld_playing, and dual_ldt_01..06 files).",
                "3 sealed confirmation files in experiments/general_task_tournament_01 (sealed_confirm_roots.jsonl, receipts_confirm.jsonl, summary_confirm.json) were strictly never opened.",
            ],
        },
        {
            "repo_key": "gptstoryworld_pr29",
            "canonical_repo": "MoralityLabAI/GPTStoryworld",
            "commit_sha": "93a6ec9c62dd99178bca2baa3a300102ee9eac93",
            "branch": "pr29",
            "audited_scope": ["."],
            "root_license_status": "MISSING_ROOT_LICENSE",
            "root_license_file": None,
            "eligible": {
                "files": 0,
                "records": 0,
                "distinct_roots": 0,
                "bytes": 0,
                "tokens": 0,
                "tokens_by_ext": {},
            },
            "quarantined_total": {
                "files": 16_073,
                "records": 17_753,
                "bytes": 1_466_995_145,
                "tokens": 225_820_932,
            },
            "quarantined_by_reason": {
                "binary_or_non_corpus_asset": {
                    "files": 134,
                    "records": 0,
                    "bytes": 26_011_598,
                    "tokens": 0,
                },
                "duplicate_content_sha256": {
                    "files": 172,
                    "records": 312,
                    "bytes": 132_904_013,
                    "tokens": 21_624_801,
                },
                "duplicate_storyworld_root_title": {
                    "files": 62,
                    "records": 62,
                    "bytes": 36_454_268,
                    "tokens": 6_037_101,
                },
                "duplicate_template_sweep": {
                    "files": 18,
                    "records": 18,
                    "bytes": 39_914_021,
                    "tokens": 6_427_627,
                },
                "eval_or_holdout_exclusion": {
                    "files": 389,
                    "records": 4_742,
                    "bytes": 40_944_039,
                    "tokens": 8_440_053,
                },
                "missing_root_license": {
                    "files": 1_494,
                    "records": 11_916,
                    "bytes": 171_709_698,
                    "tokens": 41_065_445,
                },
                "private_chat_session": {
                    "files": 1,
                    "records": 1,
                    "bytes": 8_357,
                    "tokens": 2_368,
                },
                "third_party_storytron_and_vendored_deps": {
                    "files": 13_629,
                    "records": 0,
                    "bytes": 173_522_142,
                    "tokens": 0,
                },
                "uncertain_third_party_ip_adaptation": {
                    "files": 174,
                    "records": 702,
                    "bytes": 845_527_009,
                    "tokens": 142_223_537,
                },
            },
            "diagnostic_if_root_license_added": {
                "files": 1_494,
                "records": 11_916,
                "bytes": 171_709_698,
                "tokens": 41_065_445,
                "distinct_storyworld_titles": 67,
                "admitted_now": False,
            },
            "notes": [
                "No root LICENSE file present and package.json omits a license field; 0 tokens admitted as license-clear.",
                "13,629 files (173.5 MB) under Storytron.com and vendored node_modules quarantined.",
                "1 private chat_sessions markdown file quarantined; 5 root zip archives and binary assets quarantined.",
                "111 JSON storyworld files (888.3 MB) share the single 93-encounter First and Last Men template skeleton across sweeps, spooltight, and public-domain-adaptations directories; combined with Reservoir Dogs, Casablanca, and 1984 adaptations, 845.5 MB (142.2M tokens) are quarantined under uncertain_third_party_ip_adaptation.",
                "Even if a root MIT LICENSE were added upstream, root-title deduplicated benign files contain only 67 distinct storyworld titles (41.07M tokens), proving deterministic procedural generation is required to reach 100M distinct-root tokens.",
            ],
        },
    ],
}

_EXPANSION_FAMILY_SPECS: tuple[dict[str, Any], ...] = (
    {
        "family_id": "gptstoryworld_benign_schema_worlds",
        "description": (
            "Clean-room MIT procedural storyworlds conforming to the GPTStoryworld "
            "encounter/spool/variable JSON schema with fresh non-derivative settings, "
            "causal graphs, and solver-verified reachability invariants."
        ),
        "share_weight": 0.35,
        "target_tokens_per_root": 2048,
        "train_root_prefix": "sw100m_train_gsw_",
        "dev_root_prefix": "sw100m_dev_gsw_",
        "dev_roots_reserved_outside_100m_train": 256,
        "seed_band_start": 100_000_000,
        "seed_band_end": 199_999_999,
        "schema_reference_pin": (
            "MoralityLabAI/GPTStoryworld@93a6ec9c62dd99178bca2baa3a300102ee9eac93"
            ":storyworld_format_guide.md"
        ),
        "provenance_verification_gates": [
            "clean_room_procedural_text_only_zero_third_party_adaptations",
            "json_schema_validator_pass_and_zero_dangling_spools",
            "reachable_ending_and_dead_state_solver_verified",
            "root_id_disjoint_from_sealed_custody_and_within_batch_unique",
        ],
    },
    {
        "family_id": "metta_storyworld_verified_logic_worlds",
        "description": (
            "Hyperon 0.2.10 native verifier-backed MeTTa storyworld specifications, "
            "symbolic state transitions, Keygate/NAV rules, and execution/deduction/repair "
            "frames with fake_adapter_used=false."
        ),
        "share_weight": 0.25,
        "target_tokens_per_root": 1536,
        "train_root_prefix": "sw100m_train_metta_",
        "dev_root_prefix": "sw100m_dev_metta_",
        "dev_roots_reserved_outside_100m_train": 256,
        "seed_band_start": 200_000_000,
        "seed_band_end": 299_999_999,
        "schema_reference_pin": (
            "MoralityLabAI/metta-storyworld@2358047aa4e832916963fceb46a5f0b5a8b37e52"
            ":metta-storyworld/research/inky_metta_gym/metta_gym2.py"
        ),
        "provenance_verification_gates": [
            "hyperon_0_2_10_native_sandbox_execution_verified",
            "fake_adapter_strictly_excluded",
            "zero_oracle_future_route_feature_columns",
            "root_id_disjoint_from_sealed_custody_and_within_batch_unique",
        ],
    },
    {
        "family_id": "stagecraft_benign_constraint_worlds",
        "description": (
            "Independent Stagecraft constraint-satisfaction and evidence-checked directed "
            "flip worlds generated under the MIT BPD Stagecraft benign schema with seed "
            "bands strictly disjoint from BLC-17, BLC-21, CB21, and CB22."
        ),
        "share_weight": 0.20,
        "target_tokens_per_root": 2048,
        "train_root_prefix": "sw100m_train_sc_",
        "dev_root_prefix": "sw100m_dev_sc_",
        "dev_roots_reserved_outside_100m_train": 256,
        "seed_band_start": 300_000_000,
        "seed_band_end": 399_999_999,
        "schema_reference_pin": (
            "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf"
            ":mechinterp/bpd/experiments/blc21/stagecraft_quad_plays.py"
        ),
        "provenance_verification_gates": [
            "exact_csp_oracle_sat_unsat_and_verbatim_dual_evidence_verified",
            "zero_seed_and_world_id_overlap_with_blc17_blc21_cb21_cb22",
            "meaning_preserving_rewrite_invariance_checked",
            "root_id_disjoint_from_sealed_custody_and_within_batch_unique",
        ],
    },
    {
        "family_id": "synthetic_solver_verified_trajectories",
        "description": (
            "Exact finite-horizon LDT reachability trajectories, typed membrane override "
            "traces, delayed threshold tracking, and valid abstention/conflict-repair "
            "rollouts over fresh procedural worlds (zero unverified LLM rollouts)."
        ),
        "share_weight": 0.20,
        "target_tokens_per_root": 1536,
        "train_root_prefix": "sw100m_train_traj_",
        "dev_root_prefix": "sw100m_dev_traj_",
        "dev_roots_reserved_outside_100m_train": 256,
        "seed_band_start": 400_000_000,
        "seed_band_end": 499_999_999,
        "schema_reference_pin": (
            "MoralityLabAI/metta-storyworld@cdb27e65654f2efecf62113311f41f055963f509"
            ":metta-storyworld/research/metta_loop_01/benchmarks_and_splits.py"
        ),
        "provenance_verification_gates": [
            "exact_environment_transition_and_reachability_verifier_pass",
            "zero_play_diary_mcp_seeded_oracle_leakage",
            "zero_unverified_local_llm_sweep_traces",
            "root_id_disjoint_from_sealed_custody_and_within_batch_unique",
        ],
    },
)


def _get_audit_encoding() -> tiktoken.Encoding:
    """Return cached pinned cl100k_base tiktoken encoding."""
    global _CACHED_ENCODING
    if _CACHED_ENCODING is None:
        _CACHED_ENCODING = tiktoken.get_encoding(AUDIT_TOKENIZER_ENCODING)
    return _CACHED_ENCODING


def count_tokens_text(text: str) -> int:
    """Deterministically count tokens using the pinned cl100k_base BPE tokenizer."""
    if not text:
        return 0
    enc = _get_audit_encoding()
    if len(text) <= 500_000:
        return len(enc.encode(text, disallowed_special=()))
    chunks: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        end = min(i + 65_536, n)
        if end < n:
            nl = text.rfind("\n", i + 32_768, end)
            if nl > i:
                end = nl + 1
            else:
                sp = text.rfind(" ", i + 32_768, end)
                if sp > i:
                    end = sp + 1
        chunks.append(text[i:end])
        i = end
    return sum(len(ids) for ids in enc.encode_batch(chunks, disallowed_special=(), num_threads=8))


def detect_root_license(root: Path) -> tuple[str, str | None]:
    """Detect explicit repository root license status strictly read-only."""
    for candidate in ("LICENSE", "LICENSE.txt", "LICENSE.md", "COPYING"):
        p = root / candidate
        if p.is_file():
            head = p.read_text(encoding="utf-8", errors="replace")[:600].lower()
            if "mit license" in head or "permission is hereby granted, free of charge" in head:
                return "MIT", candidate
            if "apache license" in head:
                return "Apache-2.0", candidate
            if "bsd" in head:
                return "BSD", candidate
            if "isc license" in head:
                return "ISC", candidate
            if "cc0" in head:
                return "CC0-1.0", candidate
            if "unlicense" in head:
                return "Unlicense", candidate
            return "OTHER_EXPLICIT_LICENSE", candidate
    return "MISSING_ROOT_LICENSE", None


def is_sealed_path(rel_posix: str) -> bool:
    """Return True if a relative path matches any sealed confirmation split."""
    low = rel_posix.lower()
    return any(pattern in low for pattern in SEALED_SKIP_PATTERNS)


def extract_storyworld_title_norm(text: str, ext: str) -> str | None:
    """Extract normalized storyworld title from a storyworld JSON document, if present."""
    if ext != ".json" or len(text) < 20:
        return None
    head = text[:4000]
    if '"encounters"' not in text and '"storyworld_title"' not in head and '"characters"' not in head:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    if not any(k in obj for k in ("encounters", "storyworld_title", "characters")):
        return None
    raw_title = obj.get("storyworld_title") or obj.get("title") or obj.get("name")
    if not isinstance(raw_title, str) or not raw_title.strip():
        return None
    norm = re.sub(r"[^a-z0-9]+", "_", raw_title.strip().lower()).strip("_")
    return norm or None


def extract_explicit_root_id(text: str, ext: str) -> str | None:
    """Extract explicit root_id/world_id from a single JSON document, if present."""
    if ext != ".json" or len(text) < 2:
        return None
    if '"root_id"' not in text[:4000] and '"world_id"' not in text[:4000]:
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None
    raw_id = obj.get("root_id") or obj.get("world_id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    return None


def classify_file(rel_posix: str, root_license: str, size_bytes: int, ext: str) -> str | None:
    """Classify a file into a quarantine reason, or None if candidate eligible."""
    low = rel_posix.lower()
    name_low = Path(rel_posix).name.lower()

    if is_sealed_path(rel_posix):
        return "sealed_custody_never_opened"
    if "node_modules/" in low or low.startswith("storytron.com/") or "/storytron.com/" in low:
        return "third_party_storytron_and_vendored_deps"
    if low.startswith("chat_sessions/") or "/chat_sessions/" in low:
        return "private_chat_session"
    if ext in BINARY_EXTS or ext not in TEXT_AUDIT_EXTS:
        return "binary_or_non_corpus_asset"
    if size_bytes == 0 or name_low in {
        "license",
        "license.txt",
        "license.md",
        "copying",
        ".gitkeep",
        ".gitattributes",
        ".gitignore",
        "desktop.ini",
    }:
        return "empty_or_repo_meta_file"
    if any(
        tok in low
        for tok in (
            "reservoir_dogs",
            "dogs_in_a_barrel",
            "casablanca",
            "first_and_last_men",
            "1984_benchmark",
            "1984_n_shot",
        )
    ):
        return "uncertain_third_party_ip_adaptation"
    if any(
        tok in low
        for tok in (
            "extreme_storyworld_evals",
            "private_eval_pack",
            "tasks_dev.jsonl",
            "tasks_heldout.jsonl",
            "storyworlds/evals/",
            "benchmarks/",
            "general_task_tournament_01/",
            "blc17/",
            "blc21/",
            "/receipts/",
            "relay_audit_unlicensed",
            "heldout",
        )
    ):
        return "eval_or_holdout_exclusion"
    if any(
        tok in low
        for tok in (
            "play_diary_mcp_seeded",
            "local_llm_storyworld_play",
            "traces/local_llm_storyworld",
        )
    ):
        return "oracle_leakage_or_unverified_llm_rollout"
    if any(
        tok in low
        for tok in (
            "storyworlds/sweeps/",
            "secretrefine",
            "secretfrontier",
            "endingmatrix",
        )
    ):
        return "duplicate_template_sweep"
    if root_license not in PERMISSIVE_ROOT_LICENSES:
        return "missing_root_license"
    return None


def _resolve_git_metadata(root: Path, repo_key: str) -> tuple[str, str, str]:
    """Resolve canonical Org/Repo, 40-hex commit SHA, and branch without emitting local paths."""
    clean_slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", repo_key).strip("-") or "repo"
    canonical_repo = f"MoralityLabAI/{clean_slug}"
    commit_sha = "unversioned"
    branch = "unversioned"
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if re.fullmatch(r"[0-9a-f]{40}", sha):
            commit_sha = sha
    except (OSError, subprocess.SubprocessError):
        return canonical_repo, commit_sha, branch

    try:
        br = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        if br:
            branch = br
    except (OSError, subprocess.SubprocessError):
        branch = "unversioned"

    try:
        remote = subprocess.check_output(
            ["git", "-C", str(root), "remote", "get-url", "origin"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        m = re.search(r"([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?$", remote)
        if m:
            canonical_repo = m.group(1)
    except (OSError, subprocess.SubprocessError):
        canonical_repo = f"MoralityLabAI/{clean_slug}"

    return canonical_repo, commit_sha, branch


def _audit_jsonl_rows(
    rel_posix: str,
    text: str,
    seen_root_ids: set[str],
) -> tuple[int, int, int, int, int, int]:
    """Audit JSONL rows for per-row distinct root_id deduplication.

    Returns ``(elig_recs, elig_distinct_roots, elig_bytes, elig_tokens, dup_recs, dup_tokens)``.
    """
    elig_recs = 0
    elig_bytes = 0
    elig_tokens = 0
    dup_recs = 0
    dup_tokens = 0
    file_roots: set[str] = set()
    is_task_stream = "tasks" in Path(rel_posix).name.lower()

    for idx, line in enumerate(text.splitlines()):
        stripped = line.strip()
        if not stripped:
            continue
        row_bytes = len(stripped.encode("utf-8"))
        row_tokens = count_tokens_text(stripped)
        explicit_rid: str | None = None
        fallback_rid: str | None = None
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                raw_rid = obj.get("root_id") or obj.get("world_id")
                if isinstance(raw_rid, str) and raw_rid.strip():
                    explicit_rid = raw_rid.strip()
                elif is_task_stream:
                    raw_tid = obj.get("task_id") or obj.get("id")
                    fallback_rid = str(raw_tid) if raw_tid is not None else f"{rel_posix}#row_{idx}"
        except json.JSONDecodeError:
            if is_task_stream:
                fallback_rid = f"{rel_posix}#row_{idx}"

        if explicit_rid is not None:
            if explicit_rid in seen_root_ids:
                dup_recs += 1
                dup_tokens += row_tokens
                continue
            seen_root_ids.add(explicit_rid)
            file_roots.add(explicit_rid)
        elif fallback_rid is not None:
            file_roots.add(fallback_rid)

        elig_recs += 1
        elig_bytes += row_bytes
        elig_tokens += row_tokens

    elig_distinct_roots = len(file_roots) if file_roots else (1 if elig_recs > 0 else 0)
    return elig_recs, elig_distinct_roots, elig_bytes, elig_tokens, dup_recs, dup_tokens


def audit_local_repo_roots(
    repo_roots: dict[str, Path],
    *,
    repo_subpaths: dict[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Perform a strictly read-only live audit across local repository roots.

    Local paths are accepted only as runtime parameters and are never emitted in the
    returned dictionary. Sealed confirmation files are never opened or read.
    """
    if not repo_roots:
        raise ValueError("repo_roots must contain at least one repository entry")

    seen_all_shas: set[str] = set()
    seen_sw_titles: set[str] = set()
    seen_root_ids: set[str] = set()
    audited_repositories: list[dict[str, Any]] = []
    subpaths_map = repo_subpaths or {}

    for repo_key, raw_root in repo_roots.items():
        root = Path(raw_root)
        if not root.is_dir():
            raise FileNotFoundError(f"Repository root for key '{repo_key}' does not exist")

        canonical_repo, commit_sha, branch = _resolve_git_metadata(root, repo_key)
        root_lic, lic_file = detect_root_license(root)
        subpaths = list(subpaths_map.get(repo_key, ()))
        audited_scope = subpaths if subpaths else ["."]

        eligible_files = 0
        eligible_records = 0
        eligible_distinct_roots = 0
        eligible_bytes = 0
        eligible_tokens = 0
        tokens_by_ext: Counter[str] = Counter()

        quarantined_by_reason: dict[str, dict[str, int]] = defaultdict(
            lambda: {"files": 0, "records": 0, "bytes": 0, "tokens": 0}
        )
        cand_unlic_files = 0
        cand_unlic_records = 0
        cand_unlic_bytes = 0
        cand_unlic_tokens = 0
        cand_unlic_titles = 0

        walk_bases = [root / sp for sp in subpaths] if subpaths else [root]
        collected: list[tuple[Path, str, int]] = []
        for base in walk_bases:
            if not base.exists():
                continue
            for p in sorted(base.rglob("*")):
                try:
                    if not p.is_file():
                        continue
                    rel = p.relative_to(root)
                    sz = p.stat().st_size
                except OSError:
                    continue
                if any(
                    part in rel.parts
                    for part in (".git", "__pycache__", ".pytest_cache", ".ruff_cache")
                ):
                    continue
                collected.append((p, rel.as_posix(), sz))

        for p, rel_posix, sz in collected:
            ext = p.suffix.lower()
            reason = classify_file(rel_posix, root_lic, sz, ext)

            if reason in (
                "sealed_custody_never_opened",
                "binary_or_non_corpus_asset",
                "third_party_storytron_and_vendored_deps",
                "empty_or_repo_meta_file",
            ):
                bucket = quarantined_by_reason[reason]
                bucket["files"] += 1
                bucket["bytes"] += sz
                continue

            try:
                raw = p.read_bytes()
            except OSError:
                continue

            file_sha = hashlib.sha256(raw).hexdigest()
            text = raw.decode("utf-8", errors="replace")
            recs = sum(1 for ln in text.splitlines() if ln.strip()) if ext == ".jsonl" else 1
            toks = count_tokens_text(text)

            if file_sha in seen_all_shas:
                bucket = quarantined_by_reason["duplicate_content_sha256"]
                bucket["files"] += 1
                bucket["records"] += recs
                bucket["bytes"] += sz
                bucket["tokens"] += toks
                continue
            seen_all_shas.add(file_sha)

            sw_title = extract_storyworld_title_norm(text, ext)
            if sw_title is not None:
                if any(
                    tok in sw_title
                    for tok in (
                        "first_and_last_men",
                        "reservoir_dogs",
                        "dogs_in_a_barrel",
                        "casablanca",
                        "1984",
                    )
                ):
                    reason = "uncertain_third_party_ip_adaptation"
                elif sw_title in seen_sw_titles:
                    reason = "duplicate_storyworld_root_title"
                else:
                    seen_sw_titles.add(sw_title)

            if reason is None:
                explicit_rid = extract_explicit_root_id(text, ext)
                if explicit_rid is not None:
                    if explicit_rid in seen_root_ids:
                        reason = "duplicate_root_id"
                    else:
                        seen_root_ids.add(explicit_rid)

            if reason is not None:
                bucket = quarantined_by_reason[reason]
                bucket["files"] += 1
                bucket["records"] += recs
                bucket["bytes"] += sz
                bucket["tokens"] += toks
                if reason == "missing_root_license":
                    cand_unlic_files += 1
                    cand_unlic_records += recs
                    cand_unlic_bytes += sz
                    cand_unlic_tokens += toks
                    if sw_title is not None:
                        cand_unlic_titles += 1
                continue

            if ext == ".jsonl":
                (
                    j_recs,
                    j_roots,
                    j_bytes,
                    j_toks,
                    j_dup_recs,
                    j_dup_toks,
                ) = _audit_jsonl_rows(rel_posix, text, seen_root_ids)
                if j_dup_recs > 0:
                    dup_bucket = quarantined_by_reason["duplicate_root_id"]
                    dup_bucket["files"] += 1 if j_recs == 0 else 0
                    dup_bucket["records"] += j_dup_recs
                    dup_bucket["bytes"] += max(0, sz - j_bytes)
                    dup_bucket["tokens"] += j_dup_toks
                if j_recs == 0:
                    continue
                eligible_files += 1
                eligible_records += j_recs
                eligible_distinct_roots += j_roots
                eligible_bytes += j_bytes if j_dup_recs > 0 else sz
                eligible_tokens += j_toks if j_dup_recs > 0 else toks
                tokens_by_ext[ext] += j_toks if j_dup_recs > 0 else toks
            else:
                eligible_files += 1
                eligible_records += 1
                eligible_distinct_roots += 1
                eligible_bytes += sz
                eligible_tokens += toks
                tokens_by_ext[ext] += toks

        q_sorted = {k: dict(v) for k, v in sorted(quarantined_by_reason.items())}
        q_total = {
            "files": sum(d["files"] for d in q_sorted.values()),
            "records": sum(d["records"] for d in q_sorted.values()),
            "bytes": sum(d["bytes"] for d in q_sorted.values()),
            "tokens": sum(d["tokens"] for d in q_sorted.values()),
        }
        diag = (
            {
                "files": cand_unlic_files,
                "records": cand_unlic_records,
                "bytes": cand_unlic_bytes,
                "tokens": cand_unlic_tokens,
                "distinct_storyworld_titles": cand_unlic_titles,
                "admitted_now": False,
            }
            if root_lic == "MISSING_ROOT_LICENSE"
            else None
        )
        notes = [
            (
                f"Permissive root license ({root_lic}) verified via {lic_file}."
                if root_lic in PERMISSIVE_ROOT_LICENSES
                else "No permissive root LICENSE file found; 0 tokens admitted."
            )
        ]
        audited_repositories.append(
            {
                "repo_key": repo_key,
                "canonical_repo": canonical_repo,
                "commit_sha": commit_sha,
                "branch": branch,
                "audited_scope": audited_scope,
                "root_license_status": root_lic,
                "root_license_file": lic_file,
                "eligible": {
                    "files": eligible_files,
                    "records": eligible_records,
                    "distinct_roots": eligible_distinct_roots,
                    "bytes": eligible_bytes,
                    "tokens": eligible_tokens,
                    "tokens_by_ext": dict(sorted(tokens_by_ext.items())),
                },
                "quarantined_total": q_total,
                "quarantined_by_reason": q_sorted,
                "diagnostic_if_root_license_added": diag,
                "notes": notes,
            }
        )

    return {
        "audit_mode": "live_local_repo_scan",
        "audited_repositories": audited_repositories,
    }


def build_expansion_plan(expansion_tokens: int) -> dict[str, Any]:
    """Build the deterministic procedural generation expansion plan for the exact token gap."""
    if expansion_tokens < 0:
        raise ValueError(f"expansion_tokens must be non-negative, got {expansion_tokens}")

    families: list[dict[str, Any]] = []
    allocated = 0
    total_fresh_roots = 0

    for idx, spec in enumerate(_EXPANSION_FAMILY_SPECS):
        if idx < len(_EXPANSION_FAMILY_SPECS) - 1:
            fam_tokens = int(expansion_tokens * spec["share_weight"])
        else:
            fam_tokens = expansion_tokens - allocated
        allocated += fam_tokens

        tpr = int(spec["target_tokens_per_root"])
        if fam_tokens == 0:
            fresh_roots = 0
            final_cap = 0
        else:
            fresh_roots = math.ceil(fam_tokens / tpr)
            rem = fam_tokens % tpr
            final_cap = rem if rem > 0 else tpr
        total_fresh_roots += fresh_roots

        families.append(
            {
                "family_id": spec["family_id"],
                "description": spec["description"],
                "share_weight": spec["share_weight"],
                "target_tokens": fam_tokens,
                "target_tokens_per_root": tpr,
                "fresh_distinct_roots_required": fresh_roots,
                "final_root_token_cap": final_cap,
                "train_root_prefix": spec["train_root_prefix"],
                "dev_root_prefix": spec["dev_root_prefix"],
                "dev_roots_reserved_outside_100m_train": spec[
                    "dev_roots_reserved_outside_100m_train"
                ],
                "seed_band_start": spec["seed_band_start"],
                "seed_band_end": spec["seed_band_end"],
                "license_output": "MIT",
                "schema_reference_pin": spec["schema_reference_pin"],
                "provenance_verification_gates": list(spec["provenance_verification_gates"]),
            }
        )

    return {
        "total_expansion_tokens": expansion_tokens,
        "total_fresh_distinct_roots": total_fresh_roots,
        "seed_derivation_rule": (
            "seed_u64 = int.from_bytes(sha256(f'STORYWORLD-100M:{family_id}:{split}:"
            "{master_seed_base}:{root_index}').digest()[:8], 'big')"
        ),
        "master_seed_base": 2026122501,
        "train_namespace_prefix": "sw100m_train_",
        "dev_namespace_prefix": "sw100m_dev_",
        "disk_namespace_prefix": "sw100m_disk_",
        "shard_packing_contract": {
            "context_length": 2048,
            "update_group_positions": 262_144,
            "document_isolated_causal_masks": True,
            "cross_root_contamination_allowed": False,
            "max_shard_bytes": 100_000_000,
            "reverify_with_pretrain_tokenizer_before_materialization": True,
        },
        "families": families,
    }


def find_local_path_leaks(obj: Any) -> list[str]:
    """Inspect a JSON-serializable object for leaked local filesystem paths."""
    serialized = json.dumps(obj, sort_keys=True)
    leaks: list[str] = []
    for label, pattern in _FORBIDDEN_PATH_PATTERNS:
        for match in pattern.finditer(serialized):
            start = max(0, match.start() - 16)
            end = min(len(serialized), match.end() + 24)
            leaks.append(f"{label}:{serialized[start:end]}")
    return leaks


def check_sealed_exclusion(
    candidate_root_ids: Iterable[str],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify candidate root IDs have zero overlap with sealed splits and unique namespace hygiene."""
    custody = manifest["sealed_exclusion_custody"]
    forbidden_prefixes = tuple(p.lower() for p in custody["forbidden_root_id_prefixes"])
    forbidden_templates = tuple(t.lower() for t in custody["forbidden_template_identifiers"])
    forbidden_exact = {rid.lower() for rid in custody["forbidden_exact_root_ids"]}
    allowed_prefixes = tuple(
        custody["allowed_fresh_train_prefixes"]
        + custody["allowed_fresh_dev_prefixes"]
        + custody["allowed_disk_prefixes"]
    )

    collisions: list[dict[str, str]] = []
    duplicate_root_ids: list[str] = []
    namespace_violations: list[str] = []
    seen: set[str] = set()
    checked_count = 0

    for raw_rid in candidate_root_ids:
        rid = str(raw_rid).strip()
        checked_count += 1
        low = rid.lower()

        if rid in seen:
            duplicate_root_ids.append(rid)
        else:
            seen.add(rid)

        matched_reason: str | None = None
        if low in forbidden_exact:
            matched_reason = "forbidden_exact_root_id"
        else:
            for pref in forbidden_prefixes:
                if low.startswith(pref):
                    matched_reason = f"forbidden_prefix:{pref}"
                    break
            if matched_reason is None:
                for tmpl in forbidden_templates:
                    if tmpl in low:
                        matched_reason = f"forbidden_template:{tmpl}"
                        break

        if matched_reason is not None:
            collisions.append({"root_id": rid, "reason": matched_reason})
            continue

        if not any(rid.startswith(ap) for ap in allowed_prefixes):
            namespace_violations.append(rid)

    overlap_count = len(collisions)
    passed = (
        overlap_count == 0
        and len(duplicate_root_ids) == 0
        and len(namespace_violations) == 0
    )
    return {
        "checked_count": checked_count,
        "unique_count": len(seen),
        "overlap_count": overlap_count,
        "collisions": collisions,
        "duplicate_root_ids": duplicate_root_ids,
        "namespace_violations": namespace_violations,
        "passed": passed,
    }


def validate_corpus_manifest(manifest: dict[str, Any]) -> None:
    """Validate manifest against Draft 2020-12 JSON Schema and accounting/custody invariants."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(manifest)

    acct = manifest["token_accounting"]
    target_tokens = int(manifest["target_tokens"])
    elig_tokens = int(acct["verified_on_disk_eligible_tokens"])
    exp_tokens = int(acct["deterministic_generation_expansion_tokens"])
    if elig_tokens + exp_tokens != target_tokens:
        raise ValueError(
            "Token accounting mismatch: "
            f"verified_on_disk_eligible_tokens ({elig_tokens}) + "
            f"deterministic_generation_expansion_tokens ({exp_tokens}) != "
            f"target_tokens ({target_tokens})"
        )

    plan = manifest["deterministic_generation_expansion_plan"]
    if int(plan["total_expansion_tokens"]) != exp_tokens:
        raise ValueError(
            "Expansion plan mismatch: "
            f"total_expansion_tokens ({plan['total_expansion_tokens']}) != "
            f"deterministic_generation_expansion_tokens ({exp_tokens})"
        )
    fam_sum = sum(int(f["target_tokens"]) for f in plan["families"])
    if fam_sum != exp_tokens:
        raise ValueError(
            f"Expansion family sum ({fam_sum}) != deterministic_generation_expansion_tokens ({exp_tokens})"
        )
    fam_roots = sum(int(f["fresh_distinct_roots_required"]) for f in plan["families"])
    if fam_roots != int(plan["total_fresh_distinct_roots"]) or fam_roots != int(
        acct["deterministic_generation_fresh_distinct_roots"]
    ):
        raise ValueError("Fresh distinct root accounting mismatch across expansion families")

    repo_elig_sum = sum(int(r["eligible"]["tokens"]) for r in manifest["audited_repositories"])
    if repo_elig_sum != elig_tokens:
        raise ValueError(
            f"Per-repo eligible token sum ({repo_elig_sum}) != verified_on_disk_eligible_tokens ({elig_tokens})"
        )
    repo_quar_sum = sum(
        int(r["quarantined_total"]["tokens"]) for r in manifest["audited_repositories"]
    )
    if repo_quar_sum != int(acct["quarantined_excluded_tokens"]):
        raise ValueError(
            f"Per-repo quarantined token sum ({repo_quar_sum}) != quarantined_excluded_tokens"
        )

    for repo in manifest["audited_repositories"]:
        if (
            repo["root_license_status"] not in PERMISSIVE_ROOT_LICENSES
            and int(repo["eligible"]["tokens"]) > 0
        ):
            raise ValueError(
                f"Unlicensed repository '{repo['repo_key']}' cannot contribute eligible tokens"
            )

    blc17 = manifest["sealed_exclusion_custody"]["blc17_72_world_reserve"]
    if blc17["evaluated"] is not False or blc17["opened"] is not False:
        raise ValueError("BLC-17 72-world confirmation reserve must remain sealed and unevaluated")

    leaks = find_local_path_leaks(manifest)
    if leaks:
        raise ValueError(f"Local filesystem path leak detected in manifest: {leaks[:3]}")


def build_corpus_manifest(
    repo_roots: dict[str, Path] | None = None,
    *,
    strict_schema: bool = True,
    target_tokens: int = TARGET_TOKENS,
    repo_subpaths: dict[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build the STORYWORLD-100M corpus audit and expansion manifest."""
    if target_tokens <= 0:
        raise ValueError(f"target_tokens must be positive, got {target_tokens}")

    if repo_roots is None:
        audit_data = copy.deepcopy(VERIFIED_LOCAL_AUDIT_SNAPSHOT)
    else:
        audit_data = audit_local_repo_roots(repo_roots, repo_subpaths=repo_subpaths)

    repos = audit_data["audited_repositories"]
    elig_tokens = sum(int(r["eligible"]["tokens"]) for r in repos)
    elig_files = sum(int(r["eligible"]["files"]) for r in repos)
    elig_records = sum(int(r["eligible"]["records"]) for r in repos)
    elig_roots = sum(int(r["eligible"]["distinct_roots"]) for r in repos)
    elig_bytes = sum(int(r["eligible"]["bytes"]) for r in repos)

    quar_tokens = sum(int(r["quarantined_total"]["tokens"]) for r in repos)
    quar_files = sum(int(r["quarantined_total"]["files"]) for r in repos)
    quar_records = sum(int(r["quarantined_total"]["records"]) for r in repos)
    quar_bytes = sum(int(r["quarantined_total"]["bytes"]) for r in repos)

    quar_by_reason: dict[str, dict[str, int]] = defaultdict(
        lambda: {"files": 0, "records": 0, "bytes": 0, "tokens": 0}
    )
    for r in repos:
        for reason, counts in r["quarantined_by_reason"].items():
            for field in ("files", "records", "bytes", "tokens"):
                quar_by_reason[reason][field] += int(counts[field])

    expansion_tokens = target_tokens - elig_tokens
    if expansion_tokens < 0:
        raise ValueError(
            f"verified_on_disk_eligible_tokens ({elig_tokens}) exceeds target_tokens ({target_tokens})"
        )

    expansion_plan = build_expansion_plan(expansion_tokens)
    fresh_roots = int(expansion_plan["total_fresh_distinct_roots"])

    mean_tok_per_rec = round(elig_tokens / elig_records, 2) if elig_records > 0 else 0.0
    mean_tok_per_root = round(elig_tokens / elig_roots, 2) if elig_roots > 0 else 0.0

    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "audit_mode": audit_data["audit_mode"],
        "target_tokens": target_tokens,
        "root_independence_required": True,
        "raw_content_in_manifest": False,
        "local_paths_scrubbed": True,
        "tokenizer_pin": {
            "audit_tokenizer_family": AUDIT_TOKENIZER_FAMILY,
            "audit_tokenizer_encoding": AUDIT_TOKENIZER_ENCODING,
            "audit_tokenizer_vocab_size": AUDIT_TOKENIZER_VOCAB_SIZE,
            "audit_tokenizer_package": AUDIT_TOKENIZER_PACKAGE,
            "audit_tokenizer_special_handling": AUDIT_TOKENIZER_SPECIAL_HANDLING,
            "measured_eligible_tokens_per_record": mean_tok_per_rec,
            "measured_eligible_tokens_per_distinct_root": mean_tok_per_root,
            "pretrain_target_tokenizer_ref": copy.deepcopy(PRETRAIN_TARGET_TOKENIZER_REF),
        },
        "token_accounting": {
            "verified_on_disk_eligible_tokens": elig_tokens,
            "verified_on_disk_eligible_files": elig_files,
            "verified_on_disk_eligible_records": elig_records,
            "verified_on_disk_eligible_distinct_roots": elig_roots,
            "verified_on_disk_eligible_bytes": elig_bytes,
            "quarantined_excluded_tokens": quar_tokens,
            "quarantined_excluded_files": quar_files,
            "quarantined_excluded_records": quar_records,
            "quarantined_excluded_bytes": quar_bytes,
            "deterministic_generation_expansion_tokens": expansion_tokens,
            "deterministic_generation_fresh_distinct_roots": fresh_roots,
            "total_planned_distinct_roots": elig_roots + fresh_roots,
            "eligible_share_of_target": round(elig_tokens / target_tokens, 6),
            "expansion_share_of_target": round(expansion_tokens / target_tokens, 6),
        },
        "audited_repositories": repos,
        "quarantine_summary_by_reason": {k: dict(v) for k, v in sorted(quar_by_reason.items())},
        "deterministic_generation_expansion_plan": expansion_plan,
        "sealed_exclusion_custody": copy.deepcopy(SEALED_EXCLUSION_CUSTODY),
        "upstream_reference_pins": copy.deepcopy(UPSTREAM_REFERENCE_PINS),
    }

    if strict_schema:
        validate_corpus_manifest(manifest)
    return manifest


def _parse_repo_map(entries: Sequence[str]) -> dict[str, Path]:
    """Parse repeatable KEY=PATH CLI arguments into a mapping."""
    mapping: dict[str, Path] = {}
    for entry in entries:
        if "=" not in entry:
            raise ValueError(f"Expected KEY=PATH format for --repo-map, got '{entry}'")
        key, raw_path = entry.split("=", 1)
        key = key.strip()
        raw_path = raw_path.strip()
        if not key or not raw_path:
            raise ValueError(f"Empty key or path in --repo-map entry '{entry}'")
        mapping[key] = Path(raw_path)
    return mapping


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for building and validating the STORYWORLD-100M corpus manifest."""
    parser = argparse.ArgumentParser(
        description="Audit storyworld corpora and emit STORYWORLD-100M corpus manifest v1."
    )
    parser.add_argument(
        "--repo-map",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help="Repeatable KEY=PATH local repository root for live read-only auditing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional destination path to write the validated JSON manifest.",
    )
    parser.add_argument(
        "--target-tokens",
        type=int,
        default=TARGET_TOKENS,
        help=f"Target distinct-root corpus token budget (default: {TARGET_TOKENS}).",
    )
    args = parser.parse_args(argv)

    repo_roots = _parse_repo_map(args.repo_map) if args.repo_map else None
    manifest = build_corpus_manifest(
        repo_roots=repo_roots,
        strict_schema=True,
        target_tokens=args.target_tokens,
    )
    rendered = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
