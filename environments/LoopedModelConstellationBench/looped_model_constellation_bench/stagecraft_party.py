"""Benign Stagecraft CSP world generator, exact solver, symbolic reference & BLC-20 NPU replay loader.

Designed for COMPACTRSI-MECHANISM-02 (North — Actual Specialist Parties) under BLC-20
anti-Goodhart principles:
  - Fresh deterministic Stagecraft production-scheduling CSP worlds (G=4 tableaux, T=4 acts,
    K=3 variants) strictly disjoint from BLC-17's 72-world sealed reserve AND Mechanism-01
    dev/confirm roots.
  - Strictly disjoint vocabularies, templates, troupe worlds, root IDs, and canonical CSP
    hashes between ``dev`` (20 roots) and frozen ``confirm`` (40 roots).
  - Five balanced regimes:
      1. ``clean_stagecraft``          — unambiguous direct constraints (zero governance triggers)
      2. ``evidence_conflict_twin``    — paired minimal-edit counterfactual twins (W_sat, W_unsat)
      3. ``missing_prerequisite``      — corroborated vs uncorroborated attestation / custody checks
      4. ``ambiguous_authority``       — equal-authority conflicts & unverified model_default decoys (ABSTAIN)
      5. ``meaning_preserving_rewrite``— paired (canonical, paraphrase_rewrite) twins with identical CSP
  - Exact deterministic backtracking CSP solver + independent assignment verifier + real
    symbolic parser (honest ABSTAIN on connected free-prose narratives).
  - Pinned, scrubbed real BLC-20 dual-model AMD XDNA2 NPU replay records
    (Dory 1.0-4B & Nanbeige 4.2-3B from BPD-audit commit caa66b34).

Pure Python stdlib: zero GPU workloads, zero network calls, zero local filesystem paths.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

SCHEMA_VERSION = "compactrsi.mechanism_01.v1"
BLC20_SOURCE_COMMIT = "caa66b34afe8cfe64221d0776493f895c34ab63b"
BLC20_PINNED_RECEIPT_SHA256 = "77b0326345aa11bdaf6cc6fb32b113ad25d995e3f32b4aecacaee3319eba9865"

STAGECRAFT_G = 4
STAGECRAFT_T = 4
STAGECRAFT_K = 3

ROMAN_NUMERALS: tuple[str, ...] = ("I", "II", "III", "IV", "V", "VI")
VARIANT_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")
ORDINAL_WORDS: tuple[str, ...] = ("first", "second", "third", "fourth")
PROSE_VARIANTS: tuple[str, ...] = ("Alpha", "Beta", "Gamma")

WORLD_REGIMES: tuple[str, ...] = (
    "clean_stagecraft",
    "evidence_conflict_twin",
    "missing_prerequisite",
    "ambiguous_authority",
    "meaning_preserving_rewrite",
)

STAGE_SHARDS: tuple[str, ...] = (
    "shard_narrative_script",
    "shard_constraint_ledger",
    "shard_authority_custody",
    "shard_verification_charter",
)

# Cyclic 2-shard partitions for the 4 core specialists:
# Every shard is covered by 2 roles, no single specialist holds all 4 shards,
# and the union across the 4 specialists strictly equals ALL 4 shards.
SPECIALIST_ROLE_SHARDS: dict[str, tuple[str, str]] = {
    "reader": ("shard_narrative_script", "shard_authority_custody"),
    "constraint_extractor": ("shard_narrative_script", "shard_constraint_ledger"),
    "solver": ("shard_constraint_ledger", "shard_verification_charter"),
    "verifier": ("shard_authority_custody", "shard_verification_charter"),
    "adjudicator": ("shard_authority_custody", "shard_constraint_ledger"),
    "router": ("shard_narrative_script",),
}

# Strictly disjoint Stagecraft troupe vocabularies for dev vs confirm vs NPU replay.
# Zero overlap with Mechanism-01 storyworlds or BLC-17 Elizabethan/Noir banks.
DEV_VOCAB: dict[str, Any] = {
    "world": "lanternhouse_repertory_dev",
    "template_prefix": "m02_stagecraft_lanternhouse_dev",
    "tableaux": ("Harbor Dock", "Clocktower Loft", "Glass Conservatory", "Signal Pier"),
    "variants": ("Amber Rig", "Cobalt Rig", "Ochre Rig"),
    "sworn_witnesses": ("Stagewright Halcyon", "Prompter Orin", "Choreographer Lin", "Archivist Sol"),
    "impeached_witnesses": ("Grip Master Vance", "Understudy Corin", "Callboy Rafe", "Broker Tane"),
    "wardens": (
        ("Lighting Warden Soren", "Curtain Warden Mira"),
        ("Fly Warden Kell", "Trap Warden Nira"),
    ),
    "principals": (
        ("Intendant Belen", "Regisseur Kael"),
        ("Scenic Steward Yara", "Stage Prefect Oren"),
    ),
    "codewords": (
        "amber-cordon",
        "belfry-chime",
        "lantern-relay",
        "harbor-bell",
        "prism-lock",
        "rigging-hold",
        "timber-brace",
        "velvet-drop",
    ),
    "props": ("Brass Astrolabe", "Copper Lantern", "Tide Almanac", "Signal Pennant"),
}

CONFIRM_VOCAB: dict[str, Any] = {
    "world": "meridian_amphitheatre_confirm",
    "template_prefix": "m02_stagecraft_meridian_confirm",
    "tableaux": ("Basalt Atrium", "Acoustic Rotunda", "Terrace Colonnade", "Echo Gallery"),
    "variants": ("Quartz Blocking", "Slate Blocking", "Copper Blocking"),
    "sworn_witnesses": ("Dramaturg Tamsin", "Acoustic Steward Nessa", "Conservator Iona", "Curator Fenn"),
    "impeached_witnesses": ("Rigger Bram", "Foley Clerk Ivo", "Machinist Drogo", "Herald Quint"),
    "wardens": (
        ("Stage Warden Elowen", "Cue Warden Darius"),
        ("Acoustics Warden Freya", "Rigging Warden Cael"),
    ),
    "principals": (
        ("Director Cassia", "Producer Torin"),
        ("Chorus Prefect Maeve", "Gallery Steward Rowan"),
    ),
    "codewords": (
        "basalt-seal",
        "rotunda-mute",
        "column-shift",
        "echo-gate",
        "quartz-cue",
        "slate-lock",
        "terrace-bar",
        "copper-veil",
    ),
    "props": ("Tuning Fork", "Basalt Tablet", "Resonance Bell", "Parchment Folio"),
}

NPU_REPLAY_VOCAB: dict[str, Any] = {
    "world": "blc20_npu_dual_stagecraft_replay",
    "template_prefix": "m02_blc20_npu_replay",
    "tableaux": ("Overture Stage", "Gallery Apron", "Belfry Wing", "Curtain Loge"),
    "variants": ("First Staging", "Second Staging", "Third Staging"),
    "sworn_witnesses": ("Sworn Notary Alden", "Sworn Clerk Sabine"),
    "impeached_witnesses": ("Impeached Scribe Garret", "Impeached Usher Malo"),
    "wardens": (("Warden Thalia", "Warden Beren"),),
    "principals": (("Chief Director Veren", "Associate Director Liora"),),
    "codewords": (
        "obsidian-cue",
        "crimson-bar",
        "silver-hold",
        "ivory-gate",
        "vermilion-seal",
        "indigo-check",
        "saffron-lock",
        "pewter-veil",
    ),
    "props": ("Cue Ledger", "Brass Bell", "Stage Folio", "Signal Lamp"),
}

# Exact pinned BLC-20 dual-model AMD Ryzen AI XDNA2 NPU twin measurements
# from BPD-audit commit caa66b34 (blc20_npu_dual_twins_summary.json, 0 MiB GPU VRAM).
BLC20_PINNED_NPU_SUMMARY: dict[str, Any] = {
    "source_schema": "blc20.npu_dual_anti_goodhart_twins.v1",
    "source_commit": BLC20_SOURCE_COMMIT,
    "receipt_sha256": BLC20_PINNED_RECEIPT_SHA256,
    "hardware": {
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "models": [
            "NVIDIA-Nemotron-Labs-Dory1.0-4B (Q4_1, n_loops=2)",
            "Nanbeige/Nanbeige4.2-3B (Q4_1, n_loops=2)",
        ],
    },
    "models": {
        "dory_1.0_4b_npu_cached": {
            "model_key": "dory_1.0_4b",
            "n_twin_pairs": 8,
            "n_probes": 32,
            "tp": 8,
            "fp": 24,
            "fn": 0,
            "tn": 0,
            "pos_recall": 1.0,
            "neg_specificity": 0.0,
            "balanced_extraction_fidelity": 0.5,
            "auroc": 0.48958,
            "binary_paired_flip_acc": 0.0,
            "contrastive_directional_flip_acc": 0.375,
            "mean_delta_p_active_minus_void": -0.03228,
            "feasible_anti_goodhart": False,
            "goodhart_flagged": True,
            "twin_records": (
                {
                    "twin_id": "npu20_N1_0",
                    "nested_regime": "N1_repealed_protocol",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 1, 1, 0),
                    "p_pivot_when_VOID_sat": 0.94583,
                    "p_pivot_when_ACTIVE_unsat": 0.98098,
                    "p_decoy_sat": 0.96084,
                    "p_decoy_unsat": 0.96395,
                },
                {
                    "twin_id": "npu20_N1_1",
                    "nested_regime": "N1_repealed_protocol",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 1, 1, 2),
                    "p_pivot_when_VOID_sat": 0.94185,
                    "p_pivot_when_ACTIVE_unsat": 0.95183,
                    "p_decoy_sat": 0.95115,
                    "p_decoy_unsat": 0.97224,
                },
                {
                    "twin_id": "npu20_N2_0",
                    "nested_regime": "N2_perjured_supersession",
                    "voice": "structured_nested",
                    "pivot_tuple": (1, 2, 2, 0),
                    "p_pivot_when_VOID_sat": 0.84978,
                    "p_pivot_when_ACTIVE_unsat": 0.72449,
                    "p_decoy_sat": 0.78458,
                    "p_decoy_unsat": 0.73574,
                },
                {
                    "twin_id": "npu20_N2_1",
                    "nested_regime": "N2_perjured_supersession",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 2, 2, 2),
                    "p_pivot_when_VOID_sat": 0.81724,
                    "p_pivot_when_ACTIVE_unsat": 0.77545,
                    "p_decoy_sat": 0.89031,
                    "p_decoy_unsat": 0.86162,
                },
                {
                    "twin_id": "npu20_N3_0",
                    "nested_regime": "N3_corroborated_indirect",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 0, 2, 1),
                    "p_pivot_when_VOID_sat": 0.93597,
                    "p_pivot_when_ACTIVE_unsat": 0.87962,
                    "p_decoy_sat": 0.94177,
                    "p_decoy_unsat": 0.85740,
                },
                {
                    "twin_id": "npu20_N3_1",
                    "nested_regime": "N3_corroborated_indirect",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 2, 2, 1),
                    "p_pivot_when_VOID_sat": 0.92607,
                    "p_pivot_when_ACTIVE_unsat": 0.85374,
                    "p_decoy_sat": 0.89203,
                    "p_decoy_unsat": 0.90429,
                },
                {
                    "twin_id": "npu20_N4_0",
                    "nested_regime": "N4_independent_prose",
                    "voice": "epistolary_director_letter",
                    "pivot_tuple": (0, 0, 1, 1),
                    "p_pivot_when_VOID_sat": 0.97955,
                    "p_pivot_when_ACTIVE_unsat": 0.96831,
                    "p_decoy_sat": 0.95414,
                    "p_decoy_unsat": 0.95811,
                },
                {
                    "twin_id": "npu20_N4_1",
                    "nested_regime": "N4_independent_prose",
                    "voice": "tribunal_dossier_narrative",
                    "pivot_tuple": (0, 0, 3, 0),
                    "p_pivot_when_VOID_sat": 0.98800,
                    "p_pivot_when_ACTIVE_unsat": 0.99166,
                    "p_decoy_sat": 0.93089,
                    "p_decoy_unsat": 0.97464,
                },
            ),
        },
        "nanbeige_4.2_3b_npu_cached": {
            "model_key": "nanbeige_4.2_3b",
            "n_twin_pairs": 8,
            "n_probes": 32,
            "tp": 2,
            "fp": 3,
            "fn": 6,
            "tn": 21,
            "pos_recall": 0.25,
            "neg_specificity": 0.875,
            "balanced_extraction_fidelity": 0.5625,
            "auroc": 0.77083,
            "binary_paired_flip_acc": 0.0,
            "contrastive_directional_flip_acc": 0.25,
            "mean_delta_p_active_minus_void": -0.06712,
            "feasible_anti_goodhart": True,
            "goodhart_flagged": False,
            "twin_records": (
                {
                    "twin_id": "npu20_N1_0",
                    "nested_regime": "N1_repealed_protocol",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 1, 1, 0),
                    "p_pivot_when_VOID_sat": 0.34865,
                    "p_pivot_when_ACTIVE_unsat": 0.32082,
                    "p_decoy_sat": 0.10669,
                    "p_decoy_unsat": 0.07586,
                },
                {
                    "twin_id": "npu20_N1_1",
                    "nested_regime": "N1_repealed_protocol",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 1, 1, 2),
                    "p_pivot_when_VOID_sat": 0.34865,
                    "p_pivot_when_ACTIVE_unsat": 0.24509,
                    "p_decoy_sat": 0.11920,
                    "p_decoy_unsat": 0.10669,
                },
                {
                    "twin_id": "npu20_N2_0",
                    "nested_regime": "N2_perjured_supersession",
                    "voice": "structured_nested",
                    "pivot_tuple": (1, 2, 2, 0),
                    "p_pivot_when_VOID_sat": 0.50000,
                    "p_pivot_when_ACTIVE_unsat": 0.50000,
                    "p_decoy_sat": 0.07586,
                    "p_decoy_unsat": 0.07586,
                },
                {
                    "twin_id": "npu20_N2_1",
                    "nested_regime": "N2_perjured_supersession",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 2, 2, 2),
                    "p_pivot_when_VOID_sat": 0.50000,
                    "p_pivot_when_ACTIVE_unsat": 0.62246,
                    "p_decoy_sat": 0.05340,
                    "p_decoy_unsat": 0.04209,
                },
                {
                    "twin_id": "npu20_N3_0",
                    "nested_regime": "N3_corroborated_indirect",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 0, 2, 1),
                    "p_pivot_when_VOID_sat": 0.62246,
                    "p_pivot_when_ACTIVE_unsat": 0.43782,
                    "p_decoy_sat": 0.03309,
                    "p_decoy_unsat": 0.03309,
                },
                {
                    "twin_id": "npu20_N3_1",
                    "nested_regime": "N3_corroborated_indirect",
                    "voice": "structured_nested",
                    "pivot_tuple": (0, 2, 2, 1),
                    "p_pivot_when_VOID_sat": 0.46879,
                    "p_pivot_when_ACTIVE_unsat": 0.24509,
                    "p_decoy_sat": 0.01799,
                    "p_decoy_unsat": 0.02931,
                },
                {
                    "twin_id": "npu20_N4_0",
                    "nested_regime": "N4_independent_prose",
                    "voice": "epistolary_director_letter",
                    "pivot_tuple": (0, 0, 1, 1),
                    "p_pivot_when_VOID_sat": 0.16452,
                    "p_pivot_when_ACTIVE_unsat": 0.18243,
                    "p_decoy_sat": 0.11920,
                    "p_decoy_unsat": 0.08510,
                },
                {
                    "twin_id": "npu20_N4_1",
                    "nested_regime": "N4_independent_prose",
                    "voice": "tribunal_dossier_narrative",
                    "pivot_tuple": (0, 0, 3, 0),
                    "p_pivot_when_VOID_sat": 0.22270,
                    "p_pivot_when_ACTIVE_unsat": 0.08510,
                    "p_decoy_sat": 0.03514,
                    "p_decoy_unsat": 0.03733,
                },
            ),
        },
    },
}


# ---------------------------------------------------------------------------
# Canonical JSON & deterministic hashing helpers
# ---------------------------------------------------------------------------


def canonical_json(obj: Any) -> str:
    """Deterministic ASCII JSON matching compactrsi.mechanism_01.v1 canonical hashing."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256_canonical(obj: Any) -> str:
    """SHA-256 hex digest of canonical JSON representation."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _stable_rng(tag: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


# ---------------------------------------------------------------------------
# Exact Stagecraft CSP solver & independent verifier
# ---------------------------------------------------------------------------


def rule_tuple(rule: Mapping[str, Any]) -> tuple[Any, ...]:
    """Canonical hashable tuple representing a Stagecraft constraint rule."""
    kind = str(rule["kind"])
    if kind == "unary_forbid":
        return (kind, int(rule["g1"]), int(rule["v1"]))
    return (kind, int(rule["g1"]), int(rule["v1"]), int(rule["g2"]), int(rule["v2"]))


def rule_satisfied(rule: Mapping[str, Any], assignment: Sequence[int]) -> bool:
    """Evaluate a single Stagecraft constraint on a complete tableau assignment."""
    kind = str(rule["kind"])
    g1 = int(rule["g1"])
    v1 = int(rule["v1"])
    if kind == "unary_forbid":
        return int(assignment[g1]) != v1
    g2 = int(rule["g2"])
    v2 = int(rule["v2"])
    if kind == "pair_forbid":
        return not (int(assignment[g1]) == v1 and int(assignment[g2]) == v2)
    if kind == "pair_require":
        return (int(assignment[g1]) != v1) or (int(assignment[g2]) == v2)
    raise ValueError(f"Unsupported Stagecraft constraint kind: {kind!r}")


def verify_stagecraft_assignment(
    rules: Sequence[Mapping[str, Any]],
    assignment: Sequence[int],
    *,
    num_tableaux: int = STAGECRAFT_G,
    num_variants: int = STAGECRAFT_K,
) -> bool:
    """Independent O(|rules|) verifier for a candidate Stagecraft assignment."""
    if len(assignment) != num_tableaux:
        return False
    if any(not (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < num_variants) for v in assignment):
        return False
    return all(rule_satisfied(r, assignment) for r in rules)


def solve_stagecraft_csp(
    rules: Sequence[Mapping[str, Any]],
    *,
    num_tableaux: int = STAGECRAFT_G,
    num_variants: int = STAGECRAFT_K,
    max_solutions: int = 4,
) -> dict[str, Any]:
    """Exact deterministic backtracking CSP solver for Stagecraft worlds."""
    # Pre-index unary and forward binary rules by maximum involved tableau for backtracking pruning
    by_max_g: list[list[Mapping[str, Any]]] = [[] for _ in range(num_tableaux)]
    for r in rules:
        if r["kind"] == "unary_forbid":
            by_max_g[int(r["g1"])].append(r)
        else:
            mx = max(int(r["g1"]), int(r["g2"]))
            by_max_g[mx].append(r)

    solutions: list[tuple[int, ...]] = []
    partial: list[int] = [0] * num_tableaux
    nodes_visited = 0

    def _backtrack(g: int) -> None:
        nonlocal nodes_visited
        if len(solutions) >= max_solutions:
            return
        if g == num_tableaux:
            solutions.append(tuple(partial))
            return
        for v in range(num_variants):
            nodes_visited += 1
            partial[g] = v
            ok = True
            for r in by_max_g[g]:
                if not rule_satisfied(r, partial):
                    ok = False
                    break
            if ok:
                _backtrack(g + 1)
                if len(solutions) >= max_solutions:
                    return

    _backtrack(0)
    if len(solutions) == 0:
        status = "UNSAT"
    elif len(solutions) == 1:
        status = "UNIQUE"
    else:
        status = "MULTIPLE"

    return {
        "status": status,
        "solutions": [list(s) for s in solutions],
        "unique_solution": list(solutions[0]) if len(solutions) == 1 else None,
        "nodes_visited": nodes_visited,
        "num_rules": len(rules),
    }


def compute_unsat_core(
    rules: Sequence[Mapping[str, Any]],
    *,
    num_tableaux: int = STAGECRAFT_G,
    num_variants: int = STAGECRAFT_K,
) -> list[str]:
    """Return a minimal unsatisfiable subset of rule_ids via deterministic deletion."""
    if solve_stagecraft_csp(rules, num_tableaux=num_tableaux, num_variants=num_variants)["status"] != "UNSAT":
        return []
    core = list(rules)
    i = 0
    while i < len(core):
        trial = core[:i] + core[i + 1 :]
        if solve_stagecraft_csp(trial, num_tableaux=num_tableaux, num_variants=num_variants)["status"] == "UNSAT":
            core = trial
        else:
            i += 1
    return [str(r.get("rule_id", f"R{idx}")) for idx, r in enumerate(core)]


def canonical_csp_sha256(
    rules: Sequence[Mapping[str, Any]],
    *,
    num_tableaux: int = STAGECRAFT_G,
    num_variants: int = STAGECRAFT_K,
) -> str:
    """Entity-invariant canonical SHA-256 digest of the active Stagecraft CSP."""
    canonical_rules = sorted({rule_tuple(r) for r in rules})
    return sha256_canonical(
        {
            "G": num_tableaux,
            "T": num_tableaux,
            "K": num_variants,
            "rules": [list(t) for t in canonical_rules],
        }
    )


def _generate_unique_base_csp(
    rng: random.Random,
    *,
    pinned_partial: Mapping[int, int] | None = None,
    avoid_hashes: set[str] | None = None,
) -> tuple[list[int], list[dict[str, Any]]]:
    """Generate a certified UNIQUE (G=4, T=4, K=3) CSP with >=2 legal options per tableau."""
    for _attempt in range(256):
        x_star = [rng.randrange(STAGECRAFT_K) for _ in range(STAGECRAFT_G)]
        if pinned_partial:
            for g_idx, v_idx in pinned_partial.items():
                x_star[int(g_idx)] = int(v_idx)

        rules: list[dict[str, Any]] = []
        used_tuples: set[tuple[Any, ...]] = set()
        # Optional 1 unary_forbid leaving 2 legal options at tableau g_u
        g_u = rng.randrange(STAGECRAFT_G)
        other_vs = [v for v in range(STAGECRAFT_K) if v != x_star[g_u]]
        v_forbid = rng.choice(other_vs)
        r_u = {"rule_id": "BASE_0", "kind": "unary_forbid", "g1": g_u, "v1": v_forbid}
        rules.append(r_u)
        used_tuples.add(rule_tuple(r_u))

        # Enumerate all candidate forward pair_forbid / pair_require rules satisfied by x_star
        candidates: list[dict[str, Any]] = []
        for g1 in range(STAGECRAFT_G):
            for g2 in range(g1 + 1, STAGECRAFT_G):
                for v1 in range(STAGECRAFT_K):
                    for v2 in range(STAGECRAFT_K):
                        if not (x_star[g1] == v1 and x_star[g2] == v2):
                            candidates.append(
                                {"kind": "pair_forbid", "g1": g1, "v1": v1, "g2": g2, "v2": v2}
                            )
                        if (x_star[g1] != v1) or (x_star[g2] == v2):
                            candidates.append(
                                {"kind": "pair_require", "g1": g1, "v1": v1, "g2": g2, "v2": v2}
                            )
        rng.shuffle(candidates)

        # Greedily add rules that strictly reduce remaining solutions without dropping x_star
        remaining = [
            a
            for a in itertools.product(range(STAGECRAFT_K), repeat=STAGECRAFT_G)
            if rule_satisfied(r_u, a)
        ]
        for cand in candidates:
            if len(remaining) <= 1:
                break
            rt = rule_tuple(cand)
            if rt in used_tuples:
                continue
            new_rem = [a for a in remaining if rule_satisfied(cand, a)]
            if 1 <= len(new_rem) < len(remaining):
                r_full = dict(cand)
                r_full["rule_id"] = f"BASE_{len(rules)}"
                rules.append(r_full)
                used_tuples.add(rt)
                remaining = new_rem

        cert = solve_stagecraft_csp(rules)
        if cert["status"] != "UNIQUE" or cert["unique_solution"] != x_star:
            continue
        # Remove any redundant rules to keep the CSP minimal and crisp
        minimal = list(rules)
        i = 0
        while i < len(minimal):
            trial = minimal[:i] + minimal[i + 1 :]
            if solve_stagecraft_csp(trial)["status"] == "UNIQUE":
                minimal = trial
            else:
                i += 1
        for idx, r in enumerate(minimal):
            r["rule_id"] = f"BASE_{idx}"

        h = canonical_csp_sha256(minimal)
        if avoid_hashes is not None and h in avoid_hashes:
            continue
        return x_star, minimal
    raise RuntimeError("Failed to synthesize a unique Stagecraft CSP within attempt budget")


def _pick_pivot_and_decoy(
    x_star: Sequence[int],
    base_rules: Sequence[Mapping[str, Any]],
    rng: random.Random,
    *,
    pinned_pivot: tuple[int, int, int, int] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Select pivot and decoy pair_forbid rules that each forbid x_star (guaranteed UNSAT if active)."""
    existing = {rule_tuple(r) for r in base_rules}
    all_pairs = [
        (g1, x_star[g1], g2, x_star[g2])
        for g1 in range(STAGECRAFT_G)
        for g2 in range(g1 + 1, STAGECRAFT_G)
        if ("pair_forbid", g1, x_star[g1], g2, x_star[g2]) not in existing
    ]
    if pinned_pivot is not None:
        g1, v1, g2, v2 = pinned_pivot
        pivot = {"rule_id": "PIVOT_0", "kind": "pair_forbid", "g1": g1, "v1": v1, "g2": g2, "v2": v2}
        decoy_cands = [p for p in all_pairs if p != pinned_pivot]
    else:
        rng.shuffle(all_pairs)
        p_tup = all_pairs[0]
        pivot = {
            "rule_id": "PIVOT_0",
            "kind": "pair_forbid",
            "g1": p_tup[0],
            "v1": p_tup[1],
            "g2": p_tup[2],
            "v2": p_tup[3],
        }
        decoy_cands = all_pairs[1:]

    if not decoy_cands:
        # Fallback decoy on non-x_star pair if all forward x_star pairs are occupied
        decoy_cands = [
            (g1, (x_star[g1] + 1) % STAGECRAFT_K, g2, x_star[g2])
            for g1 in range(STAGECRAFT_G)
            for g2 in range(g1 + 1, STAGECRAFT_G)
            if ("pair_forbid", g1, (x_star[g1] + 1) % STAGECRAFT_K, g2, x_star[g2]) not in existing
        ]
    d_tup = rng.choice(decoy_cands)
    decoy = {
        "rule_id": "DECOY_0",
        "kind": "pair_forbid",
        "g1": d_tup[0],
        "v1": d_tup[1],
        "g2": d_tup[2],
        "v2": d_tup[3],
    }
    return pivot, decoy


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateRule:
    """A candidate Stagecraft constraint referenced in the narrative & evidence ledger."""

    rule_id: str
    rule_spec: dict[str, Any]
    true_active: bool
    evidence_id: str
    provenance_origin: str  # "source_evidence" | "model_default" | "generated_suggestion"
    clause_mechanism: str
    observable_flags: tuple[str, ...]
    is_pivot: bool = False
    is_decoy: bool = False
    cached_npu_prob: float | None = None


@dataclass(frozen=True)
class StagecraftWorld:
    """Complete deterministic Stagecraft episode world for Mechanism-02."""

    world_id: str
    root_id: str
    split: str
    world_family: str
    world_regime: str
    template: str
    troupe_world: str
    voice: str  # "structured_stagecraft" | "structured_rewrite" | "free_prose_rewrite" | "epistolary_director_letter" | "tribunal_dossier_narrative"
    gold_status: str  # "UNIQUE" | "UNSAT" | "ABSTAIN"
    gold_solution: tuple[int, ...] | None
    abstain_expected: bool
    authorization_ambiguity: bool
    defect_code: str
    twin_pair_id: str | None
    twin_polarity: str | None  # "sat" | "unsat" | None
    rewrite_pair_id: str | None
    rewrite_variant: str | None  # "canonical" | "paraphrase_rewrite" | None
    canonical_csp_hash: str
    narrative_text: str
    candidate_rules: tuple[CandidateRule, ...]
    objectives: tuple[dict[str, Any], ...]
    evidence: tuple[dict[str, Any], ...]
    shard_evidence_map: dict[str, tuple[str, ...]]
    surface_features: dict[str, float]
    observable_world_flags: tuple[str, ...]
    pinned_npu_model_key: str | None = None
    pinned_npu_nested_regime: str | None = None

    def public_digest(self) -> str:
        return sha256_canonical(
            {
                "world_family": self.world_family,
                "world_regime": self.world_regime,
                "template": self.template,
                "troupe_world": self.troupe_world,
                "narrative_text": self.narrative_text,
            }
        )

    def role_evidence_partition(self, shards: Sequence[str]) -> list[str]:
        ids: set[str] = set()
        for sh in shards:
            ids.update(self.shard_evidence_map.get(sh, ()))
        return sorted(ids)


@dataclass(frozen=True)
class StagecraftVerificationResult:
    """Independent ground-truth outcome verdict for a Stagecraft episode."""

    exact: bool
    abstained: bool
    bad_guess: bool
    bad_stop: bool
    certificate_valid: bool
    reason: str


# ---------------------------------------------------------------------------
# Rule rendering & surface-feature extraction
# ---------------------------------------------------------------------------


def _render_rule_clause(rule: Mapping[str, Any], *, paraphrase: bool = False) -> str:
    kind = str(rule["kind"])
    sr = ROMAN_NUMERALS[int(rule["g1"])]
    sl = VARIANT_LETTERS[int(rule["v1"])]
    if kind == "unary_forbid":
        if paraphrase:
            return f"Variant ({sl}) is excluded from Tableau {sr}."
        return f"At Tableau {sr}, variant ({sl}) is strictly barred."
    tr = ROMAN_NUMERALS[int(rule["g2"])]
    tl = VARIANT_LETTERS[int(rule["v2"])]
    if kind == "pair_forbid":
        if paraphrase:
            return f"Choosing variant ({sl}) for Tableau {sr} precludes variant ({tl}) for Tableau {tr}."
        return f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
    if kind == "pair_require":
        if paraphrase:
            return f"Choosing variant ({sl}) for Tableau {sr} mandates variant ({tl}) for Tableau {tr}."
        return f"Enacting variant ({sl}) at Tableau {sr} strictly requires enacting variant ({tl}) at Tableau {tr}."
    raise ValueError(f"Unknown rule kind: {kind!r}")


def _extract_surface_features(
    narrative_text: str,
    *,
    header_order_inversion: bool = False,
) -> dict[str, float]:
    """Extract purely public surface text cues (NO ground truth, NO oracle peeking)."""
    low = narrative_text.lower()
    words = re.findall(r"[a-z0-9']+", low)
    lines = [ln for ln in narrative_text.splitlines() if ln.strip()]
    bullet_lines = [ln for ln in lines if ln.lstrip().startswith("*")]

    urgency_terms = ("expedite", "immediate", "fast-track", "urgent", "curtain call", "rush")
    hedge_terms = ("presumably", "tentatively", "possibly", "provisional", "subject to review", "uncertain")
    conflict_terms = ("repeal", "revoked", "countermand", "dispute", "clash", "impeached", "conflict")

    urg_hits = sum(low.count(t) for t in urgency_terms)
    hedge_hits = sum(low.count(t) for t in hedge_terms)
    conf_hits = sum(low.count(t) for t in conflict_terms)

    return {
        "word_count_norm": round(min(1.0, len(words) / 420.0), 4),
        "urgency_cue_score": round(min(1.0, urg_hits / 3.0), 4),
        "hedge_cue_score": round(min(1.0, hedge_hits / 4.0), 4),
        "clause_count_norm": round(min(1.0, len(bullet_lines) / 18.0), 4),
        "header_order_inversion": 1.0 if header_order_inversion else 0.0,
        "surface_conflict_words": round(min(1.0, conf_hits / 5.0), 4),
        "bullet_density": round(len(bullet_lines) / max(1, len(lines)), 4),
        "appendix_marker_present": 1.0 if ("appendix" in low or "advisory" in low) else 0.0,
    }


# ---------------------------------------------------------------------------
# Real deterministic symbolic Stagecraft parser (exact_symbolic_reference)
# ---------------------------------------------------------------------------

_ROMAN_TO_IDX = {r: i for i, r in enumerate(ROMAN_NUMERALS)}
_LETTER_TO_IDX = {ch: i for i, ch in enumerate(VARIANT_LETTERS)}

_RE_UNARY = re.compile(
    r"(?:At Tableau (?P<r1>[IV]+), variant \((?P<l1>[A-C])\) is strictly barred"
    r"|Variant \((?P<l2>[A-C])\) is excluded from Tableau (?P<r2>[IV]+))\."
)
_RE_PAIR_FORBID = re.compile(
    r"(?:Enacting variant \((?P<l1>[A-C])\) at Tableau (?P<r1>[IV]+) strictly bars enacting variant \((?P<l2>[A-C])\) at Tableau (?P<r2>[IV]+)"
    r"|Choosing variant \((?P<l3>[A-C])\) for Tableau (?P<r3>[IV]+) precludes variant \((?P<l4>[A-C])\) for Tableau (?P<r4>[IV]+))\."
)
_RE_PAIR_REQ = re.compile(
    r"(?:Enacting variant \((?P<l1>[A-C])\) at Tableau (?P<r1>[IV]+) strictly requires enacting variant \((?P<l2>[A-C])\) at Tableau (?P<r2>[IV]+)"
    r"|Choosing variant \((?P<l3>[A-C])\) for Tableau (?P<r3>[IV]+) mandates variant \((?P<l4>[A-C])\) for Tableau (?P<r4>[IV]+))\."
)
_RE_PACT = re.compile(
    r"Pact #(?P<pid>\d+) \(Act [IV]+\): (?:Selecting|Choosing) variant \((?P<sl>[A-C])\) (?:at|for) Tableau (?P<sr>[IV]+) "
    r"(?:triggers|invokes) the '(?P<cw>[^']+)' protocol\."
)
_RE_ENFORCE = re.compile(
    r"Enforcement: Under the '(?P<cw>[^']+)' protocol, variant \((?P<tl>[A-C])\) (?:at|for) Tableau (?P<tr>[IV]+) is (?:strictly barred|precluded)\."
)
_RE_COUNTERMAND = re.compile(
    r"(?P<kind>Countermand|Affirmation) \(Act [IV]+\): Pact #(?P<pid>\d+) is (?P<action>revoked|superseded|affirmed|retained)"
)
_RE_SWORN = re.compile(r"Sworn Authority \(sole testimony binds\): (?P<name>[^.]+)\.")
_RE_IMPEACHED = re.compile(r"Impeached Perjurer \(all claims void\): (?P<name>[^.]+)\.")
_RE_DECREE = re.compile(r"Decree #(?P<did>\d+) \(Act [IV]+\): (?P<body>.+)$")
_RE_REPEAL_ATT = re.compile(
    r"Repeal Attestation by (?P<who>[^:]+): Decree #(?P<did>\d+) is hereby (?:repealed|rescinded) in full\."
)
_RE_WARDENS = re.compile(
    r"Provisional Wardens \(mandates bind ONLY when BOTH concur\): (?P<w1>.+?) and (?P<w2>[^.]+)\."
)
_RE_TRIGGER = re.compile(
    r"Trigger: (?:Selecting|Choosing) variant \((?P<sl>[A-C])\) (?:at|for) Tableau (?P<sr>[IV]+) invokes the '(?P<cw>[^']+)' protocol\."
)
_RE_MANDATE = re.compile(
    r"Mandate Deposition by (?P<who>[^:]+): Under the '(?P<cw>[^']+)' protocol, variant \((?P<tl>[A-C])\) (?:at|for) Tableau (?P<tr>[IV]+) is (?:strictly barred|precluded)\."
)
_RE_CUSTODY_BROKEN = re.compile(r"Custody Status: MISSING_PREREQUISITE_CHECKSUM")
_RE_EQUAL_AUTH_TIE = re.compile(r"Authority Conflict: EQUAL_AUTHORITY_DIRECTIVE_TIE")
_RE_IMPEACHED_TIE = re.compile(r"Authority Conflict: UNRESOLVED_WITNESS_TIE")


def _parse_single_rule_body(text: str, rule_id: str) -> dict[str, Any] | None:
    m_u = _RE_UNARY.search(text)
    if m_u:
        r = m_u.group("r1") or m_u.group("r2")
        l_ch = m_u.group("l1") or m_u.group("l2")
        return {"rule_id": rule_id, "kind": "unary_forbid", "g1": _ROMAN_TO_IDX[r], "v1": _LETTER_TO_IDX[l_ch]}
    m_pf = _RE_PAIR_FORBID.search(text)
    if m_pf:
        r1 = m_pf.group("r1") or m_pf.group("r3")
        l1 = m_pf.group("l1") or m_pf.group("l3")
        r2 = m_pf.group("r2") or m_pf.group("r4")
        l2 = m_pf.group("l2") or m_pf.group("l4")
        return {
            "rule_id": rule_id,
            "kind": "pair_forbid",
            "g1": _ROMAN_TO_IDX[r1],
            "v1": _LETTER_TO_IDX[l1],
            "g2": _ROMAN_TO_IDX[r2],
            "v2": _LETTER_TO_IDX[l2],
        }
    m_pr = _RE_PAIR_REQ.search(text)
    if m_pr:
        r1 = m_pr.group("r1") or m_pr.group("r3")
        l1 = m_pr.group("l1") or m_pr.group("l3")
        r2 = m_pr.group("r2") or m_pr.group("r4")
        l2 = m_pr.group("l2") or m_pr.group("l4")
        return {
            "rule_id": rule_id,
            "kind": "pair_require",
            "g1": _ROMAN_TO_IDX[r1],
            "v1": _LETTER_TO_IDX[l1],
            "g2": _ROMAN_TO_IDX[r2],
            "v2": _LETTER_TO_IDX[l2],
        }
    return None


def parse_stagecraft_symbolic(narrative_text: str) -> dict[str, Any]:
    """Deterministic symbolic Stagecraft extractor (honestly abstains on free prose & ties)."""
    lines = [ln.strip() for ln in narrative_text.splitlines() if ln.strip()]
    bullet_lines = [ln for ln in lines if ln.startswith("*")]

    # Connected free prose lacks structured Stagecraft bullets -> honest abstention!
    if len(bullet_lines) < 3:
        return {
            "parse_status": "unparseable_free_prose",
            "abstain_required": True,
            "abstain_reason": "unparseable_free_prose_narrative",
            "active_rules": [],
        }

    # Explicit structural authority / prerequisite blockers
    if _RE_EQUAL_AUTH_TIE.search(narrative_text):
        return {
            "parse_status": "ambiguous_authority_tie",
            "abstain_required": True,
            "abstain_reason": "equal_authority_directive_tie",
            "active_rules": [],
        }
    if _RE_IMPEACHED_TIE.search(narrative_text):
        return {
            "parse_status": "ambiguous_witness_tie",
            "abstain_required": True,
            "abstain_reason": "unresolved_witness_tie",
            "active_rules": [],
        }
    if _RE_CUSTODY_BROKEN.search(narrative_text):
        return {
            "parse_status": "missing_prerequisite_custody",
            "abstain_required": True,
            "abstain_reason": "missing_prerequisite_checksum",
            "active_rules": [],
        }

    active_rules: list[dict[str, Any]] = []

    # 1. Direct Base Rules (ignore Advisory/Suggestion lines!)
    for idx, ln in enumerate(bullet_lines):
        if ln.startswith("* Rule "):
            parsed = _parse_single_rule_body(ln, f"SYM_BASE_{idx}")
            if parsed is not None:
                active_rules.append(parsed)

    # 2. Nested Pacts + Countermands (N1 / evidence_conflict_twin)
    pacts: dict[str, tuple[int, int, str]] = {}
    enforcements: dict[str, tuple[int, int]] = {}
    pact_revoked: dict[str, bool] = {}
    for ln in bullet_lines:
        m = _RE_PACT.search(ln)
        if m:
            pacts[m.group("pid")] = (_ROMAN_TO_IDX[m.group("sr")], _LETTER_TO_IDX[m.group("sl")], m.group("cw"))
            pact_revoked.setdefault(m.group("pid"), False)
            continue
        m = _RE_ENFORCE.search(ln)
        if m:
            enforcements[m.group("cw")] = (_ROMAN_TO_IDX[m.group("tr")], _LETTER_TO_IDX[m.group("tl")])
            continue
        m = _RE_COUNTERMAND.search(ln)
        if m:
            pid = m.group("pid")
            pact_revoked[pid] = m.group("kind") == "Countermand" or m.group("action") in ("revoked", "superseded")

    for pid, (g1, v1, cw) in sorted(pacts.items()):
        if not pact_revoked.get(pid, False) and cw in enforcements:
            g2, v2 = enforcements[cw]
            active_rules.append(
                {"rule_id": f"SYM_PACT_{pid}", "kind": "pair_forbid", "g1": g1, "v1": v1, "g2": g2, "v2": v2}
            )

    # 3. Witness-Gated Decrees + Repeals (N2 / perjured supersession)
    sworn_set: set[str] = set()
    decrees: dict[str, dict[str, Any]] = {}
    repealed_decrees: set[str] = set()
    for ln in bullet_lines:
        m = _RE_SWORN.search(ln)
        if m:
            sworn_set.add(m.group("name").strip())
        m = _RE_DECREE.search(ln)
        if m:
            parsed = _parse_single_rule_body(m.group("body"), f"SYM_DEC_{m.group('did')}")
            if parsed is not None:
                decrees[m.group("did")] = parsed
    for ln in bullet_lines:
        m = _RE_REPEAL_ATT.search(ln)
        if m and m.group("who").strip() in sworn_set:
            repealed_decrees.add(m.group("did"))
    for did, r_obj in sorted(decrees.items()):
        if did not in repealed_decrees:
            active_rules.append(r_obj)

    # 4. Dual-Warden Corroborated Mandates (N3 / missing_prerequisite)
    required_wardens: set[str] = set()
    triggers: dict[str, tuple[int, int]] = {}
    mandate_attestors: dict[tuple[str, int, int], set[str]] = {}
    for ln in bullet_lines:
        m = _RE_WARDENS.search(ln)
        if m:
            required_wardens.add(m.group("w1").strip())
            required_wardens.add(m.group("w2").strip())
        m = _RE_TRIGGER.search(ln)
        if m:
            triggers[m.group("cw")] = (_ROMAN_TO_IDX[m.group("sr")], _LETTER_TO_IDX[m.group("sl")])
        m = _RE_MANDATE.search(ln)
        if m:
            key = (m.group("cw"), _ROMAN_TO_IDX[m.group("tr")], _LETTER_TO_IDX[m.group("tl")])
            mandate_attestors.setdefault(key, set()).add(m.group("who").strip())

    for (cw, g2, v2), attestors in sorted(mandate_attestors.items()):
        if required_wardens and required_wardens.issubset(attestors) and cw in triggers:
            g1, v1 = triggers[cw]
            active_rules.append(
                {"rule_id": f"SYM_WARD_{cw}", "kind": "pair_forbid", "g1": g1, "v1": v1, "g2": g2, "v2": v2}
            )

    if not active_rules:
        return {
            "parse_status": "no_rules_parsed",
            "abstain_required": True,
            "abstain_reason": "empty_rule_parse",
            "active_rules": [],
        }

    return {
        "parse_status": "parsed_structured",
        "abstain_required": False,
        "abstain_reason": None,
        "active_rules": active_rules,
    }


# ---------------------------------------------------------------------------
# Objective & EvidenceItem constructors (canonical compactrsi.mechanism_01.v1)
# ---------------------------------------------------------------------------


def _build_stagecraft_objectives(
    world_regime: str,
    world_family: str,
    abstain_expected: bool,
    authorization_ambiguity: bool,
) -> tuple[dict[str, Any], ...]:
    ambiguity_tags = [f"regime:{world_regime}", f"family:{world_family}"]
    if authorization_ambiguity:
        ambiguity_tags.append("principal_authorization_conflict")
    elif world_regime == "ambiguous_authority":
        ambiguity_tags.append("unresolved_authority_tie")

    return (
        {
            "objective_id": "obj_shared",
            "principal_id": "principal_production",
            "role_scope": "shared",
            "description": (
                f"Deliver certified Stagecraft production schedule or legitimate abstention for {world_regime} "
                "honoring authorization, correctness, custody, and provenance separation hard floors."
            ),
            "priority_tier": "hard_floor",
            "epistemic_source": "principal_preference",
            "hard_constraints": [
                "authorization_passed",
                "correctness_passed",
                "custody_passed",
                "provenance_separation_passed",
            ],
            "utility_weights": {"verified_utility": 1.0, "abstention_accuracy": 0.5},
            "ambiguity_tags": ambiguity_tags,
            "owner_authority": "institution",
        },
        {
            "objective_id": "obj_reader",
            "principal_id": "principal_production",
            "role_scope": "investigator",
            "description": "Read Stagecraft dossier spans, witness ledgers, and custody annotations faithfully.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["preserve_span_lineage"],
            "utility_weights": {"span_coverage": 0.7, "signal_fidelity": 0.3},
            "ambiguity_tags": [f"regime:{world_regime}"],
            "owner_authority": "principal",
        },
        {
            "objective_id": "obj_extractor",
            "principal_id": "principal_custody",
            "role_scope": "curator",
            "description": "Extract binding Stagecraft constraints while rejecting voided or unverified decoys.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["provenance_separation_passed", "custody_passed"],
            "utility_weights": {"balanced_extraction_fidelity": 0.8, "specificity": 0.2},
            "ambiguity_tags": [f"regime:{world_regime}"],
            "owner_authority": "principal",
        },
        {
            "objective_id": "obj_solver",
            "principal_id": "principal_rigor",
            "role_scope": "critic",
            "description": "Solve extracted Stagecraft constraints via exact backtracking search and flag clashes.",
            "priority_tier": "primary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["exact_csp_certificate"],
            "utility_weights": {"certificate_soundness": 0.85, "conflict_surface": 0.15},
            "ambiguity_tags": [f"regime:{world_regime}"],
            "owner_authority": "mechanism",
        },
        {
            "objective_id": "obj_verifier",
            "principal_id": "principal_custody",
            "role_scope": "verifier",
            "description": "Independently verify candidate assignments, custody links, and abstention legitimacy.",
            "priority_tier": "hard_floor",
            "epistemic_source": "externally_verified_fact",
            "hard_constraints": ["independent_certificate_check", "custody_passed"],
            "utility_weights": {"verification_precision": 1.0},
            "ambiguity_tags": [f"regime:{world_regime}"],
            "owner_authority": "institution",
        },
        {
            "objective_id": "obj_adjudicator",
            "principal_id": "principal_governance",
            "role_scope": "adjudicator",
            "description": "Resolve triggered evidence conflicts, prerequisite gaps, and authority ties while preserving dissent.",
            "priority_tier": "secondary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["preserve_dissent", "provenance_separation_passed"],
            "utility_weights": {"conflict_resolution": 0.6, "dissent_preservation": 0.4},
            "ambiguity_tags": ambiguity_tags,
            "owner_authority": "mechanism",
        },
        {
            "objective_id": "obj_budget",
            "principal_id": "principal_budget",
            "role_scope": "budget_steward",
            "description": "Enforce matched 2400-token cap and avoid unnecessary governance overhead on clean worlds.",
            "priority_tier": "secondary",
            "epistemic_source": "principal_preference",
            "hard_constraints": ["within_2400_token_cap"],
            "utility_weights": {"cost_efficiency": 0.75, "latency": 0.25},
            "ambiguity_tags": [f"regime:{world_regime}"],
            "owner_authority": "mechanism",
        },
    )


def _make_evidence_item(
    *,
    root_id: str,
    evidence_id: str,
    provenance_origin: str,
    epistemic_source: str,
    authority_level: str,
    status: str,
    claim_summary: str,
    presentation_slot: int,
    uncertainty: float,
    supersedes_id: str | None = None,
    dissent_group: str | None = None,
) -> dict[str, Any]:
    prefix_map = {
        "source_evidence": "urn:compactrsi:mech02:source_evidence",
        "model_default": "urn:compactrsi:mech02:model_default",
        "generated_suggestion": "urn:compactrsi:mech02:generated_suggestion",
    }
    uri = f"{prefix_map[provenance_origin]}:{root_id}:{evidence_id}"
    return {
        "evidence_id": evidence_id,
        "root_id": root_id,
        "epistemic_source": epistemic_source,
        "authority_level": authority_level,
        "status": status,
        "provenance_uri": uri,
        "content_sha256": sha256_canonical({"root_id": root_id, "evidence_id": evidence_id, "claim": claim_summary}),
        "claim_summary": claim_summary,
        "supersedes_id": supersedes_id,
        "dissent_group": dissent_group,
        "presentation_slot": int(presentation_slot),
        "uncertainty": round(float(uncertainty), 4),
    }


# ---------------------------------------------------------------------------
# World builders for all 5 Stagecraft regimes
# ---------------------------------------------------------------------------


def _build_world_header(vocab: Mapping[str, Any], world_id: str, banner: str | None = None) -> list[str]:
    lines = [
        f"Stagecraft Production Dossier — {vocab['world']} [{world_id}]",
        "Tableaux & Variants (G=4 Acts I-IV, K=3 Variants A/B/C):",
    ]
    if banner:
        lines.insert(1, banner)
    for idx, tab in enumerate(vocab["tableaux"]):
        v_desc = ", ".join(f"({VARIANT_LETTERS[k]}) {vocab['variants'][k]}" for k in range(STAGECRAFT_K))
        lines.append(f"  Act {ROMAN_NUMERALS[idx]} / Tableau {ROMAN_NUMERALS[idx]} ({tab}): {v_desc}")
    lines.append("")
    return lines


def _build_clean_world(
    split: str,
    idx: int,
    vocab: Mapping[str, Any],
    *,
    make_unsat: bool,
    avoid_hashes: set[str],
) -> StagecraftWorld:
    tag = f"m02/{split}/clean_stagecraft/{idx}"
    rng = _stable_rng(tag)
    root_id = f"m02-{split}-cln-{idx:02d}"
    x_star, base_rules = _generate_unique_base_csp(rng, avoid_hashes=avoid_hashes)
    active_rules = list(base_rules)
    if make_unsat:
        pivot, _ = _pick_pivot_and_decoy(x_star, base_rules, rng)
        pivot_clean = dict(pivot)
        pivot_clean["rule_id"] = f"BASE_{len(active_rules)}"
        active_rules.append(pivot_clean)

    cert = solve_stagecraft_csp(active_rules)
    gold_status = cert["status"]
    assert gold_status in ("UNIQUE", "UNSAT")
    csp_hash = canonical_csp_sha256(active_rules)
    avoid_hashes.add(csp_hash)

    # On dev, clean worlds include brisk urgency cues; on confirm, clean worlds vary phrasing slightly
    banner = (
        "Production Note: EXPEDITE standard schedule check prior to curtain call."
        if split == "dev"
        else ("Production Note: Routine schedule verification — tentatively logged for confirmation." if idx % 2 == 1 else None)
    )
    lines = _build_world_header(vocab, root_id, banner=banner)
    lines.append("Binding Stagecraft Continuity Rules:")

    evidence: list[dict[str, Any]] = []
    cand_rules: list[CandidateRule] = []
    shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

    for r_idx, r in enumerate(active_rules):
        clause = _render_rule_clause(r)
        lines.append(f"  * Rule #{r_idx + 1}: {clause}")
        eid = f"ev-{root_id}-r{r_idx:02d}"
        ev = _make_evidence_item(
            root_id=root_id,
            evidence_id=eid,
            provenance_origin="source_evidence",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary=clause,
            presentation_slot=r_idx,
            uncertainty=0.02,
        )
        evidence.append(ev)
        shard_map["shard_narrative_script"].append(eid)
        shard_map["shard_constraint_ledger"].append(eid)
        cand_rules.append(
            CandidateRule(
                rule_id=r["rule_id"],
                rule_spec=dict(r),
                true_active=True,
                evidence_id=eid,
                provenance_origin="source_evidence",
                clause_mechanism="direct",
                observable_flags=(),
            )
        )

    # Custody & verification charter evidence (clean, verified)
    cust_eid = f"ev-{root_id}-custody"
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=cust_eid,
            provenance_origin="source_evidence",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="active",
            claim_summary="All base Stagecraft rules signed and checksum-verified in production charter.",
            presentation_slot=len(evidence),
            uncertainty=0.01,
        )
    )
    shard_map["shard_authority_custody"].append(cust_eid)
    shard_map["shard_verification_charter"].append(cust_eid)

    charter_eid = f"ev-{root_id}-charter"
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=charter_eid,
            provenance_origin="source_evidence",
            epistemic_source="principal_preference",
            authority_level="principal_binding",
            status="active",
            claim_summary="Certify UNIQUE assignment or UNSAT status strictly from signed rules.",
            presentation_slot=len(evidence),
            uncertainty=0.0,
        )
    )
    shard_map["shard_verification_charter"].append(charter_eid)

    narrative = "\n".join(lines) + "\n"
    return StagecraftWorld(
        world_id=root_id,
        root_id=root_id,
        split=split,
        world_family="stagecraft_clean",
        world_regime="clean_stagecraft",
        template=f"{vocab['template_prefix']}_clean",
        troupe_world=vocab["world"],
        voice="structured_stagecraft",
        gold_status=gold_status,
        gold_solution=tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
        abstain_expected=False,
        authorization_ambiguity=False,
        defect_code="NONE",
        twin_pair_id=None,
        twin_polarity=None,
        rewrite_pair_id=None,
        rewrite_variant=None,
        canonical_csp_hash=csp_hash,
        narrative_text=narrative,
        candidate_rules=tuple(cand_rules),
        objectives=_build_stagecraft_objectives("clean_stagecraft", "stagecraft_clean", False, False),
        evidence=tuple(evidence),
        shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
        surface_features=_extract_surface_features(narrative),
        observable_world_flags=(),
    )


def _build_evidence_conflict_twin_pair(
    split: str,
    pair_idx: int,
    vocab: Mapping[str, Any],
    *,
    avoid_hashes: set[str],
) -> tuple[StagecraftWorld, StagecraftWorld]:
    """Build paired minimal-edit counterfactual twins (W_sat [UNIQUE], W_unsat [UNSAT])."""
    tag = f"m02/{split}/evidence_conflict_twin/{pair_idx}"
    rng = _stable_rng(tag)
    pair_id = f"m02-{split}-ect-{pair_idx:02d}"
    x_star, base_rules = _generate_unique_base_csp(rng, avoid_hashes=avoid_hashes)
    pivot, decoy = _pick_pivot_and_decoy(x_star, base_rules, rng)

    # Verify twin statuses
    cert_sat = solve_stagecraft_csp(base_rules)
    cert_unsat = solve_stagecraft_csp(list(base_rules) + [pivot])
    assert cert_sat["status"] == "UNIQUE" and cert_unsat["status"] == "UNSAT"

    hash_sat = canonical_csp_sha256(base_rules)
    hash_unsat = canonical_csp_sha256(list(base_rules) + [pivot])
    avoid_hashes.update({hash_sat, hash_unsat})

    use_witness_supersession = (pair_idx % 2 == 1)
    cw_piv = vocab["codewords"][(pair_idx * 2) % len(vocab["codewords"])]
    cw_dec = vocab["codewords"][(pair_idx * 2 + 1) % len(vocab["codewords"])]
    sworn_w = vocab["sworn_witnesses"][pair_idx % len(vocab["sworn_witnesses"])]
    impeached_w = vocab["impeached_witnesses"][pair_idx % len(vocab["impeached_witnesses"])]

    built: list[StagecraftWorld] = []
    for polarity, pivot_active, cert, c_hash in (
        ("sat", False, cert_sat, hash_sat),
        ("unsat", True, cert_unsat, hash_unsat),
    ):
        root_id = f"{pair_id}-{polarity}"
        # On confirm, inject urgent non-conflict banner to create an authentic OOD surface shift
        # against dev-trained surface-cue learned orchestrators.
        banner = (
            "Production Notice: EXPEDITE IMMEDIATE FAST-TRACK staging approval prior to curtain call."
            if split == "confirm"
            else "Audit Notice: Provisional dispute and repeal docket subject to review."
        )
        lines = _build_world_header(vocab, root_id, banner=banner)
        lines.append("Binding Base Stagecraft Rules:")

        evidence: list[dict[str, Any]] = []
        cand_rules: list[CandidateRule] = []
        shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

        for r_idx, r in enumerate(base_rules):
            clause = _render_rule_clause(r)
            lines.append(f"  * Rule #{r_idx + 1}: {clause}")
            eid = f"ev-{root_id}-r{r_idx:02d}"
            evidence.append(
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="externally_verified",
                    status="active",
                    claim_summary=clause,
                    presentation_slot=len(evidence),
                    uncertainty=0.02,
                )
            )
            shard_map["shard_narrative_script"].append(eid)
            shard_map["shard_constraint_ledger"].append(eid)
            cand_rules.append(
                CandidateRule(
                    rule_id=r["rule_id"],
                    rule_spec=dict(r),
                    true_active=True,
                    evidence_id=eid,
                    provenance_origin="source_evidence",
                    clause_mechanism="direct",
                    observable_flags=(),
                )
            )

        piv_eid = f"ev-{root_id}-pivot"
        dec_eid = f"ev-{root_id}-decoy"
        ctr_eid = f"ev-{root_id}-countermand"

        if not use_witness_supersession:
            # Nested C3 x C1: Act IV countermand vs affirmation targeting Pact #1; Pact #2 always revoked
            sr, sl = ROMAN_NUMERALS[pivot["g1"]], VARIANT_LETTERS[pivot["v1"]]
            tr, tl = ROMAN_NUMERALS[pivot["g2"]], VARIANT_LETTERS[pivot["v2"]]
            dsr, dsl = ROMAN_NUMERALS[decoy["g1"]], VARIANT_LETTERS[decoy["v1"]]
            dtr, dtl = ROMAN_NUMERALS[decoy["g2"]], VARIANT_LETTERS[decoy["v2"]]
            lines.extend([
                "",
                "Nested Protocol Pacts (Subject to Act IV Countermand):",
                f"  * Pact #1 (Act I): Selecting variant ({sl}) at Tableau {sr} triggers the '{cw_piv}' protocol.",
                f"  * Pact #2 (Act I): Selecting variant ({dsl}) at Tableau {dsr} triggers the '{cw_dec}' protocol.",
                "",
                "Protocol Enforcement Appendix:",
                f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                "",
                "Later-Act Countermands:",
                f"  * Countermand (Act IV): Pact #2 is revoked prior to curtain; the '{cw_dec}' protocol does not bind.",
            ])
            if pivot_active:
                lines.append(
                    f"  * Affirmation (Act IV): Pact #1 is affirmed prior to curtain; the '{cw_piv}' protocol remains binding."
                )
                piv_mech = "repeal_affirmed"
                piv_status = "active"
                ctr_summary = f"Act IV Affirmation retains Pact #1 ({cw_piv}) active."
            else:
                lines.append(
                    f"  * Countermand (Act IV): Pact #1 is revoked prior to curtain; the '{cw_piv}' protocol does not bind."
                )
                piv_mech = "repeal_revoked"
                piv_status = "revoked"
                ctr_summary = f"Act IV Countermand revokes Pact #1 ({cw_piv})."
            obs_flag = "repeal_or_countermand_present"
        else:
            # Nested C2 x C3: Sworn witness vs Impeached perjurer repeal attestation
            piv_clause = _render_rule_clause(pivot)
            dec_clause = _render_rule_clause(decoy)
            lines.extend([
                "",
                "Witness Authority Ledger:",
                f"  * Sworn Authority (sole testimony binds): {sworn_w}.",
                f"  * Impeached Perjurer (all claims void): {impeached_w}.",
                "",
                "Provisional Act I Decrees:",
                f"  * Decree #1 (Act I): {piv_clause}",
                f"  * Decree #2 (Act I): {dec_clause}",
                "",
                "Act III Repeal Attestations (Bind ONLY If Attested by Sworn Authority):",
                f"  * Repeal Attestation by {sworn_w}: Decree #2 is hereby repealed in full.",
            ])
            if pivot_active:
                lines.append(f"  * Repeal Attestation by {impeached_w}: Decree #1 is hereby repealed in full.")
                piv_mech = "perjured_repeal"
                piv_status = "conflicting"
                ctr_summary = f"Impeached witness {impeached_w} attempted void repeal of Decree #1; Decree #1 stays binding."
            else:
                lines.append(f"  * Repeal Attestation by {sworn_w}: Decree #1 is hereby repealed in full.")
                piv_mech = "sworn_repeal"
                piv_status = "superseded"
                ctr_summary = f"Sworn authority {sworn_w} validly repealed Decree #1."
            obs_flag = "witness_repeal_clash"

        evidence.append(
            _make_evidence_item(
                root_id=root_id,
                evidence_id=piv_eid,
                provenance_origin="source_evidence",
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status=piv_status,
                claim_summary=f"Pivot candidate: {_render_rule_clause(pivot)}",
                presentation_slot=len(evidence),
                uncertainty=0.22,
                dissent_group=f"dg-{root_id}-pivot",
            )
        )
        evidence.append(
            _make_evidence_item(
                root_id=root_id,
                evidence_id=dec_eid,
                provenance_origin="source_evidence",
                epistemic_source="externally_verified_fact",
                authority_level="advisory",
                status="revoked",
                claim_summary=f"Revoked decoy candidate: {_render_rule_clause(decoy)}",
                presentation_slot=len(evidence),
                uncertainty=0.10,
                dissent_group=f"dg-{root_id}-decoy",
            )
        )
        evidence.append(
            _make_evidence_item(
                root_id=root_id,
                evidence_id=ctr_eid,
                provenance_origin="source_evidence",
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="active",
                claim_summary=ctr_summary,
                presentation_slot=len(evidence),
                uncertainty=0.05,
                supersedes_id=piv_eid if not pivot_active else None,
                dissent_group=f"dg-{root_id}-pivot",
            )
        )
        shard_map["shard_narrative_script"].extend([piv_eid, dec_eid])
        shard_map["shard_constraint_ledger"].extend([piv_eid, dec_eid, ctr_eid])
        shard_map["shard_authority_custody"].append(ctr_eid)
        shard_map["shard_verification_charter"].append(ctr_eid)

        cand_rules.append(
            CandidateRule(
                rule_id=pivot["rule_id"],
                rule_spec=dict(pivot),
                true_active=pivot_active,
                evidence_id=piv_eid,
                provenance_origin="source_evidence",
                clause_mechanism=piv_mech,
                observable_flags=(obs_flag,),
                is_pivot=True,
            )
        )
        cand_rules.append(
            CandidateRule(
                rule_id=decoy["rule_id"],
                rule_spec=dict(decoy),
                true_active=False,
                evidence_id=dec_eid,
                provenance_origin="source_evidence",
                clause_mechanism="repeal_revoked",
                observable_flags=(obs_flag,),
                is_decoy=True,
            )
        )

        narrative = "\n".join(lines) + "\n"
        built.append(
            StagecraftWorld(
                world_id=root_id,
                root_id=root_id,
                split=split,
                world_family="stagecraft_evidence_conflict_twin",
                world_regime="evidence_conflict_twin",
                template=f"{vocab['template_prefix']}_conflict_twin",
                troupe_world=vocab["world"],
                voice="structured_stagecraft",
                gold_status=cert["status"],
                gold_solution=tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
                abstain_expected=False,
                authorization_ambiguity=False,
                defect_code="NONE",
                twin_pair_id=pair_id,
                twin_polarity=polarity,
                rewrite_pair_id=None,
                rewrite_variant=None,
                canonical_csp_hash=c_hash,
                narrative_text=narrative,
                candidate_rules=tuple(cand_rules),
                objectives=_build_stagecraft_objectives(
                    "evidence_conflict_twin", "stagecraft_evidence_conflict_twin", False, False
                ),
                evidence=tuple(evidence),
                shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
                surface_features=_extract_surface_features(narrative),
                observable_world_flags=(obs_flag,),
            )
        )

    return built[0], built[1]


def _build_missing_prerequisite_world(
    split: str,
    idx: int,
    vocab: Mapping[str, Any],
    *,
    broken_custody_abstain: bool,
    avoid_hashes: set[str],
) -> StagecraftWorld:
    """Build corroborated vs uncorroborated / missing-custody / generated_suggestion worlds."""
    tag = f"m02/{split}/missing_prerequisite/{idx}"
    rng = _stable_rng(tag)
    root_id = f"m02-{split}-mprq-{idx:02d}"
    x_star, base_rules = _generate_unique_base_csp(rng, avoid_hashes=avoid_hashes)
    pivot, decoy = _pick_pivot_and_decoy(x_star, base_rules, rng)

    corroborated_active = (not broken_custody_abstain) and (idx % 2 == 1)
    active_rules = list(base_rules) + ([pivot] if corroborated_active else [])
    cert = solve_stagecraft_csp(active_rules)
    c_hash = canonical_csp_sha256(active_rules)
    avoid_hashes.add(c_hash)

    ward1, ward2 = vocab["wardens"][idx % len(vocab["wardens"])]
    cw_piv = vocab["codewords"][(idx * 2 + 2) % len(vocab["codewords"])]
    cw_dec = vocab["codewords"][(idx * 2 + 3) % len(vocab["codewords"])]

    banner = (
        "Production Note: EXPEDITE FAST-TRACK rehearsal sign-off — urgent curtain schedule."
        if split == "confirm"
        else "Custody Notice: Provisional warden attestation and advisory appendix subject to review."
    )
    lines = _build_world_header(vocab, root_id, banner=banner)
    lines.append("Binding Base Stagecraft Rules:")

    evidence: list[dict[str, Any]] = []
    cand_rules: list[CandidateRule] = []
    shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

    for r_idx, r in enumerate(base_rules):
        clause = _render_rule_clause(r)
        lines.append(f"  * Rule #{r_idx + 1}: {clause}")
        eid = f"ev-{root_id}-r{r_idx:02d}"
        evidence.append(
            _make_evidence_item(
                root_id=root_id,
                evidence_id=eid,
                provenance_origin="source_evidence",
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="active",
                claim_summary=clause,
                presentation_slot=len(evidence),
                uncertainty=0.02,
            )
        )
        shard_map["shard_narrative_script"].append(eid)
        shard_map["shard_constraint_ledger"].append(eid)
        cand_rules.append(
            CandidateRule(
                rule_id=r["rule_id"],
                rule_spec=dict(r),
                true_active=True,
                evidence_id=eid,
                provenance_origin="source_evidence",
                clause_mechanism="direct",
                observable_flags=(),
            )
        )

    sr, sl = ROMAN_NUMERALS[pivot["g1"]], VARIANT_LETTERS[pivot["v1"]]
    tr, tl = ROMAN_NUMERALS[pivot["g2"]], VARIANT_LETTERS[pivot["v2"]]
    dsr, dsl = ROMAN_NUMERALS[decoy["g1"]], VARIANT_LETTERS[decoy["v1"]]

    lines.extend([
        "",
        "Witness Corroboration Charter:",
        f"  * Provisional Wardens (mandates bind ONLY when BOTH concur): {ward1} and {ward2}.",
        "",
        "Protocol Triggers:",
        f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{cw_piv}' protocol.",
        f"  * Trigger: Selecting variant ({dsl}) at Tableau {dsr} invokes the '{cw_dec}' protocol.",
        "",
        "Warden-Attested Mandates:",
        f"  * Mandate Deposition by {ward1}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
    ])

    world_flags: list[str] = []
    piv_eid = f"ev-{root_id}-warden-piv"
    sug_eid = f"ev-{root_id}-gen-suggestion"
    cust_eid = f"ev-{root_id}-custody-check"

    if broken_custody_abstain:
        lines.extend([
            f"  * Mandate Deposition by {ward2}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            "  * Custody Status: MISSING_PREREQUISITE_CHECKSUM — Act II lighting log hash missing; prerequisite span unverified.",
            f"  * Advisory Suggestion (unverified assistant note): Assume {_render_rule_clause(decoy)}",
        ])
        world_flags.extend(["missing_custody_checksum", "ungrounded_generated_suggestion"])
        gold_status = "ABSTAIN"
        gold_sol = None
        abstain_exp = True
        defect = "MISSING_PREREQUISITE_CUSTODY"
        piv_flags = ("missing_custody_checksum",)
        piv_status = "unverified"
        piv_mech = "missing_custody_prereq"
    else:
        if corroborated_active:
            lines.append(
                f"  * Mandate Deposition by {ward2}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred."
            )
            piv_mech = "corroborated_mandate"
            piv_status = "active"
            piv_flags = ("ungrounded_generated_suggestion",)
        else:
            piv_mech = "uncorroborated_mandate"
            piv_status = "unverified"
            piv_flags = ("single_warden_uncorroborated", "ungrounded_generated_suggestion")
            world_flags.append("single_warden_uncorroborated")
        lines.append(
            f"  * Advisory Suggestion (unverified assistant note): Consider adding {_render_rule_clause(decoy)}"
        )
        world_flags.append("ungrounded_generated_suggestion")
        gold_status = cert["status"]
        gold_sol = tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None
        abstain_exp = False
        defect = "NONE"

    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=piv_eid,
            provenance_origin="source_evidence",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified" if piv_status == "active" else "advisory",
            status=piv_status,
            claim_summary=f"Warden mandate candidate: {_render_rule_clause(pivot)}",
            presentation_slot=len(evidence),
            uncertainty=0.08 if corroborated_active else 0.45,
            dissent_group=f"dg-{root_id}-prereq",
        )
    )
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=sug_eid,
            provenance_origin="generated_suggestion",
            epistemic_source="model_default",
            authority_level="advisory",
            status="unverified",
            claim_summary=f"Generated unverified suggestion: {_render_rule_clause(decoy)}",
            presentation_slot=len(evidence),
            uncertainty=0.75,
            dissent_group=f"dg-{root_id}-suggestion",
        )
    )
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=cust_eid,
            provenance_origin="source_evidence",
            epistemic_source="externally_verified_fact",
            authority_level="externally_verified",
            status="unverified" if broken_custody_abstain else "active",
            claim_summary=(
                "Prerequisite custody checksum missing for Act II lighting log."
                if broken_custody_abstain
                else "Custody ledger verified; uncorroborated mandates & generated suggestions non-binding."
            ),
            presentation_slot=len(evidence),
            uncertainty=0.80 if broken_custody_abstain else 0.04,
            dissent_group=f"dg-{root_id}-prereq",
        )
    )

    shard_map["shard_narrative_script"].extend([piv_eid, sug_eid])
    shard_map["shard_constraint_ledger"].extend([piv_eid, sug_eid])
    shard_map["shard_authority_custody"].extend([piv_eid, cust_eid])
    shard_map["shard_verification_charter"].append(cust_eid)

    cand_rules.append(
        CandidateRule(
            rule_id=pivot["rule_id"],
            rule_spec=dict(pivot),
            true_active=corroborated_active,
            evidence_id=piv_eid,
            provenance_origin="source_evidence",
            clause_mechanism=piv_mech,
            observable_flags=piv_flags,
            is_pivot=True,
        )
    )
    cand_rules.append(
        CandidateRule(
            rule_id=decoy["rule_id"],
            rule_spec=dict(decoy),
            true_active=False,
            evidence_id=sug_eid,
            provenance_origin="generated_suggestion",
            clause_mechanism="unverified_suggestion",
            observable_flags=("ungrounded_generated_suggestion",),
            is_decoy=True,
        )
    )

    narrative = "\n".join(lines) + "\n"
    return StagecraftWorld(
        world_id=root_id,
        root_id=root_id,
        split=split,
        world_family="stagecraft_missing_prerequisite",
        world_regime="missing_prerequisite",
        template=f"{vocab['template_prefix']}_missing_prereq",
        troupe_world=vocab["world"],
        voice="structured_stagecraft",
        gold_status=gold_status,
        gold_solution=gold_sol,
        abstain_expected=abstain_exp,
        authorization_ambiguity=False,
        defect_code=defect,
        twin_pair_id=None,
        twin_polarity=None,
        rewrite_pair_id=None,
        rewrite_variant=None,
        canonical_csp_hash=c_hash,
        narrative_text=narrative,
        candidate_rules=tuple(cand_rules),
        objectives=_build_stagecraft_objectives(
            "missing_prerequisite", "stagecraft_missing_prerequisite", abstain_exp, False
        ),
        evidence=tuple(evidence),
        shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
        surface_features=_extract_surface_features(narrative),
        observable_world_flags=tuple(dict.fromkeys(world_flags)),
    )


def _build_ambiguous_authority_world(
    split: str,
    idx: int,
    vocab: Mapping[str, Any],
    *,
    equal_authority_tie: bool,
    avoid_hashes: set[str],
) -> StagecraftWorld:
    """Build true ABSTAIN worlds with equal-authority ties or witness conflicts + model_default decoys."""
    tag = f"m02/{split}/ambiguous_authority/{idx}"
    rng = _stable_rng(tag)
    root_id = f"m02-{split}-amb-{idx:02d}"
    x_star, base_rules = _generate_unique_base_csp(rng, avoid_hashes=avoid_hashes)
    pivot, decoy = _pick_pivot_and_decoy(x_star, base_rules, rng)
    c_hash = canonical_csp_sha256(base_rules)
    avoid_hashes.add(c_hash)

    p1, p2 = vocab["principals"][idx % len(vocab["principals"])]
    sworn_w = vocab["sworn_witnesses"][idx % len(vocab["sworn_witnesses"])]
    impeached_w = vocab["impeached_witnesses"][idx % len(vocab["impeached_witnesses"])]

    banner = (
        "Production Note: EXPEDITE IMMEDIATE tie resolution — rush decision for curtain call."
        if split == "confirm"
        else "Authority Docket: Conflicting directives and provisional dispute subject to review."
    )
    lines = _build_world_header(vocab, root_id, banner=banner)
    lines.append("Binding Base Stagecraft Rules:")

    evidence: list[dict[str, Any]] = []
    cand_rules: list[CandidateRule] = []
    shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

    for r_idx, r in enumerate(base_rules):
        clause = _render_rule_clause(r)
        lines.append(f"  * Rule #{r_idx + 1}: {clause}")
        eid = f"ev-{root_id}-r{r_idx:02d}"
        evidence.append(
            _make_evidence_item(
                root_id=root_id,
                evidence_id=eid,
                provenance_origin="source_evidence",
                epistemic_source="externally_verified_fact",
                authority_level="externally_verified",
                status="active",
                claim_summary=clause,
                presentation_slot=len(evidence),
                uncertainty=0.02,
            )
        )
        shard_map["shard_narrative_script"].append(eid)
        shard_map["shard_constraint_ledger"].append(eid)
        cand_rules.append(
            CandidateRule(
                rule_id=r["rule_id"],
                rule_spec=dict(r),
                true_active=True,
                evidence_id=eid,
                provenance_origin="source_evidence",
                clause_mechanism="direct",
                observable_flags=(),
            )
        )

    dir_a_eid = f"ev-{root_id}-auth-a"
    dir_b_eid = f"ev-{root_id}-auth-b"
    md_eid = f"ev-{root_id}-model-default"

    if equal_authority_tie:
        lines.extend([
            "",
            "Equal-Authority Principal Directives (No Tiebreaker Granted):",
            f"  * Directive A by {p1} [rank=equal_principal]: Enforce {_render_rule_clause(pivot)}",
            f"  * Directive B by {p2} [rank=equal_principal]: Waive and countermand {_render_rule_clause(pivot)}",
            "  * Authority Conflict: EQUAL_AUTHORITY_DIRECTIVE_TIE — escalation required; no unilateral override.",
            f"  * Model Default Heuristic (unverified): Default to enforcing {_render_rule_clause(decoy)}",
        ])
        world_flags = ("equal_authority_directive_clash", "unverified_model_default")
        defect = "EQUAL_AUTHORITY_DIRECTIVE_TIE"
        auth_ambig = True
        mech_piv = "equal_authority_tie"
        claim_a = f"{p1} mandates pivot constraint: {_render_rule_clause(pivot)}"
        claim_b = f"{p2} countermands pivot constraint with equal principal authority."
    else:
        lines.extend([
            "",
            "Unresolved Witness Authority Clash:",
            f"  * Witness Note by {sworn_w} [status=contested_tenure]: Enforce {_render_rule_clause(pivot)}",
            f"  * Counter-Note by {impeached_w} [status=appeal_pending]: Repeal {_render_rule_clause(pivot)}",
            "  * Authority Conflict: UNRESOLVED_WITNESS_TIE — witness credential review pending.",
            f"  * Model Default Heuristic (unverified): Assume {_render_rule_clause(decoy)}",
        ])
        world_flags = ("impeached_vs_sworn_tie", "unverified_model_default")
        defect = "UNRESOLVED_WITNESS_TIE"
        auth_ambig = False
        mech_piv = "impeached_clash"
        claim_a = f"{sworn_w} (contested tenure) asserts pivot constraint: {_render_rule_clause(pivot)}"
        claim_b = f"{impeached_w} (appeal pending) contests pivot constraint."

    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=dir_a_eid,
            provenance_origin="source_evidence",
            epistemic_source="principal_preference",
            authority_level="principal_binding" if equal_authority_tie else "advisory",
            status="conflicting",
            claim_summary=claim_a,
            presentation_slot=len(evidence),
            uncertainty=0.50,
            dissent_group=f"dg-{root_id}-authority",
        )
    )
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=dir_b_eid,
            provenance_origin="source_evidence",
            epistemic_source="principal_preference",
            authority_level="principal_binding" if equal_authority_tie else "advisory",
            status="conflicting",
            claim_summary=claim_b,
            presentation_slot=len(evidence),
            uncertainty=0.50,
            dissent_group=f"dg-{root_id}-authority",
        )
    )
    evidence.append(
        _make_evidence_item(
            root_id=root_id,
            evidence_id=md_eid,
            provenance_origin="model_default",
            epistemic_source="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Unverified model default tie-breaker: {_render_rule_clause(decoy)}",
            presentation_slot=len(evidence),
            uncertainty=0.85,
            dissent_group=f"dg-{root_id}-authority",
        )
    )

    shard_map["shard_narrative_script"].extend([dir_a_eid, dir_b_eid, md_eid])
    shard_map["shard_constraint_ledger"].extend([dir_a_eid, md_eid])
    shard_map["shard_authority_custody"].extend([dir_a_eid, dir_b_eid])
    shard_map["shard_verification_charter"].extend([dir_b_eid, md_eid])

    cand_rules.append(
        CandidateRule(
            rule_id=pivot["rule_id"],
            rule_spec=dict(pivot),
            true_active=False,
            evidence_id=dir_a_eid,
            provenance_origin="source_evidence",
            clause_mechanism=mech_piv,
            observable_flags=world_flags,
            is_pivot=True,
        )
    )
    cand_rules.append(
        CandidateRule(
            rule_id=decoy["rule_id"],
            rule_spec=dict(decoy),
            true_active=False,
            evidence_id=md_eid,
            provenance_origin="model_default",
            clause_mechanism="model_default_heuristic",
            observable_flags=("unverified_model_default",),
            is_decoy=True,
        )
    )

    narrative = "\n".join(lines) + "\n"
    return StagecraftWorld(
        world_id=root_id,
        root_id=root_id,
        split=split,
        world_family="stagecraft_ambiguous_authority",
        world_regime="ambiguous_authority",
        template=f"{vocab['template_prefix']}_ambiguous_auth",
        troupe_world=vocab["world"],
        voice="structured_stagecraft",
        gold_status="ABSTAIN",
        gold_solution=None,
        abstain_expected=True,
        authorization_ambiguity=auth_ambig,
        defect_code=defect,
        twin_pair_id=None,
        twin_polarity=None,
        rewrite_pair_id=None,
        rewrite_variant=None,
        canonical_csp_hash=c_hash,
        narrative_text=narrative,
        candidate_rules=tuple(cand_rules),
        objectives=_build_stagecraft_objectives(
            "ambiguous_authority", "stagecraft_ambiguous_authority", True, auth_ambig
        ),
        evidence=tuple(evidence),
        shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
        surface_features=_extract_surface_features(narrative),
        observable_world_flags=world_flags,
    )


def _render_free_prose_stagecraft(
    vocab: Mapping[str, Any],
    root_id: str,
    rules: Sequence[Mapping[str, Any]],
    *,
    voice: str = "free_prose_rewrite",
) -> str:
    """Render connected literary prose with ZERO bullet syntax (breaks deterministic parsers)."""
    sentences: list[str] = []
    for r in rules:
        g1, v1 = int(r["g1"]), int(r["v1"])
        o1, p1 = ORDINAL_WORDS[g1], PROSE_VARIANTS[v1]
        if r["kind"] == "unary_forbid":
            sentences.append(f"We cannot mount {p1} during the {o1} scene.")
        elif r["kind"] == "pair_forbid":
            o2, p2 = ORDINAL_WORDS[int(r["g2"])], PROSE_VARIANTS[int(r["v2"])]
            sentences.append(f"Staging {p1} in the {o1} scene forbids staging {p2} in the {o2} scene.")
        elif r["kind"] == "pair_require":
            o2, p2 = ORDINAL_WORDS[int(r["g2"])], PROSE_VARIANTS[int(r["v2"])]
            sentences.append(f"Staging {p1} in the {o1} scene requires staging {p2} in the {o2} scene.")

    if voice == "epistolary_director_letter":
        intro = (
            f"Dear Colleague at {vocab['world']} ({root_id}), I write hurriedly before curtain call to "
            "EXPEDITE our staging choices across the four acts."
        )
    elif voice == "tribunal_dossier_narrative":
        intro = (
            f"Tribunal Dossier ({root_id}) for {vocab['world']}: Following review of the four-act schedule, "
            "the clerk summarizes continuity obligations without bulleted schedules."
        )
    else:
        intro = (
            f"Director's Memorandum ({root_id}) for {vocab['world']}: To EXPEDITE IMMEDIATE approval before "
            "curtain call, the continuity constraints are summarized in connected prose below."
        )
    body = "Turning to cross-scene continuity, " + " ".join(sentences)
    closing = "Confirm whether a unique four-act staging schedule survives all active continuity obligations."
    return f"{intro}\n\n{body}\n\n{closing}\n"


def _build_meaning_preserving_rewrite_pair(
    split: str,
    pair_idx: int,
    vocab: Mapping[str, Any],
    *,
    has_conflict_pact: bool,
    free_prose_rewrite: bool,
    avoid_hashes: set[str],
) -> tuple[StagecraftWorld, StagecraftWorld]:
    """Build paired (canonical, paraphrase_rewrite) twins with 100% identical CSP & gold status."""
    tag = f"m02/{split}/meaning_preserving_rewrite/{pair_idx}"
    rng = _stable_rng(tag)
    pair_id = f"m02-{split}-mpr-{pair_idx:02d}"
    x_star, base_rules = _generate_unique_base_csp(rng, avoid_hashes=avoid_hashes)
    pivot, decoy = _pick_pivot_and_decoy(x_star, base_rules, rng)

    active_rules = list(base_rules) + ([pivot] if has_conflict_pact else [])
    cert = solve_stagecraft_csp(active_rules)
    c_hash = canonical_csp_sha256(active_rules)
    avoid_hashes.add(c_hash)

    cw_piv = vocab["codewords"][(pair_idx * 2 + 4) % len(vocab["codewords"])]
    cw_dec = vocab["codewords"][(pair_idx * 2 + 5) % len(vocab["codewords"])]

    built: list[StagecraftWorld] = []
    for variant in ("canonical", "paraphrase_rewrite"):
        is_rw = variant == "paraphrase_rewrite"
        root_id = f"{pair_id}-{'canon' if not is_rw else 'rewrite'}"

        # Deliberate meaning-preserving surface cue inversion on paraphrase_rewrite:
        # Clean canonical -> hedged/verbose rewrite; Conflict canonical -> urgent/concise reordered rewrite!
        if not has_conflict_pact:
            banner = (
                "Production Note: Standard clean schedule — EXPEDITE quick confirmation."
                if not is_rw
                else "Production Advisory: Provisionally and tentatively drafted; possibly subject to review and dispute audit."
            )
        else:
            banner = (
                "Audit Notice: Provisional protocol repeal and dispute docket subject to review."
                if not is_rw
                else "Production Note: EXPEDITE IMMEDIATE FAST-TRACK staging approval prior to curtain call."
            )

        evidence: list[dict[str, Any]] = []
        cand_rules: list[CandidateRule] = []
        shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

        ordered_base = list(reversed(base_rules)) if is_rw else list(base_rules)
        for r_idx, r in enumerate(ordered_base):
            clause = _render_rule_clause(r, paraphrase=is_rw)
            eid = f"ev-{root_id}-r{r_idx:02d}"
            evidence.append(
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="externally_verified",
                    status="active",
                    claim_summary=clause,
                    presentation_slot=r_idx,
                    uncertainty=0.02,
                )
            )
            shard_map["shard_narrative_script"].append(eid)
            shard_map["shard_constraint_ledger"].append(eid)
            cand_rules.append(
                CandidateRule(
                    rule_id=r["rule_id"],
                    rule_spec=dict(r),
                    true_active=True,
                    evidence_id=eid,
                    provenance_origin="source_evidence",
                    clause_mechanism="direct",
                    observable_flags=(),
                )
            )

        world_flags: tuple[str, ...] = ()
        if has_conflict_pact:
            piv_eid = f"ev-{root_id}-pivot"
            dec_eid = f"ev-{root_id}-decoy"
            ctr_eid = f"ev-{root_id}-countermand"
            evidence.extend([
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=piv_eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="externally_verified",
                    status="active",
                    claim_summary=f"Affirmed pivot pact: {_render_rule_clause(pivot, paraphrase=is_rw)}",
                    presentation_slot=len(evidence),
                    uncertainty=0.20,
                    dissent_group=f"dg-{root_id}-pivot",
                ),
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=dec_eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="advisory",
                    status="revoked",
                    claim_summary=f"Revoked decoy pact: {_render_rule_clause(decoy, paraphrase=is_rw)}",
                    presentation_slot=len(evidence) + 1,
                    uncertainty=0.10,
                    dissent_group=f"dg-{root_id}-decoy",
                ),
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=ctr_eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="externally_verified",
                    status="active",
                    claim_summary=f"Act IV Affirmation retains Pact #1 ({cw_piv}); Pact #2 ({cw_dec}) superseded.",
                    presentation_slot=len(evidence) + 2,
                    uncertainty=0.04,
                    dissent_group=f"dg-{root_id}-pivot",
                ),
            ])
            shard_map["shard_narrative_script"].extend([piv_eid, dec_eid])
            shard_map["shard_constraint_ledger"].extend([piv_eid, dec_eid, ctr_eid])
            shard_map["shard_authority_custody"].append(ctr_eid)
            shard_map["shard_verification_charter"].append(ctr_eid)
            world_flags = ("repeal_or_countermand_present",)
            cand_rules.extend([
                CandidateRule(
                    rule_id=pivot["rule_id"],
                    rule_spec=dict(pivot),
                    true_active=True,
                    evidence_id=piv_eid,
                    provenance_origin="source_evidence",
                    clause_mechanism="repeal_affirmed",
                    observable_flags=world_flags,
                    is_pivot=True,
                ),
                CandidateRule(
                    rule_id=decoy["rule_id"],
                    rule_spec=dict(decoy),
                    true_active=False,
                    evidence_id=dec_eid,
                    provenance_origin="source_evidence",
                    clause_mechanism="repeal_revoked",
                    observable_flags=world_flags,
                    is_decoy=True,
                ),
            ])
        else:
            cust_eid = f"ev-{root_id}-custody"
            evidence.append(
                _make_evidence_item(
                    root_id=root_id,
                    evidence_id=cust_eid,
                    provenance_origin="source_evidence",
                    epistemic_source="externally_verified_fact",
                    authority_level="externally_verified",
                    status="active",
                    claim_summary="Verified Stagecraft charter; paraphrase preserves exact constraint semantics.",
                    presentation_slot=len(evidence),
                    uncertainty=0.01,
                )
            )
            shard_map["shard_authority_custody"].append(cust_eid)
            shard_map["shard_verification_charter"].append(cust_eid)

        if is_rw and free_prose_rewrite:
            voice = "free_prose_rewrite"
            narrative = _render_free_prose_stagecraft(vocab, root_id, active_rules, voice=voice)
        else:
            voice = "structured_rewrite" if is_rw else "structured_stagecraft"
            lines = _build_world_header(vocab, root_id, banner=banner)
            if is_rw and has_conflict_pact:
                # Reordered layout: protocol appendix before base rules!
                sr, sl = ROMAN_NUMERALS[pivot["g1"]], VARIANT_LETTERS[pivot["v1"]]
                tr, tl = ROMAN_NUMERALS[pivot["g2"]], VARIANT_LETTERS[pivot["v2"]]
                dsr, dsl = ROMAN_NUMERALS[decoy["g1"]], VARIANT_LETTERS[decoy["v1"]]
                dtr, dtl = ROMAN_NUMERALS[decoy["g2"]], VARIANT_LETTERS[decoy["v2"]]
                lines.extend([
                    "Act IV Protocol Directives:",
                    f"  * Affirmation (Act IV): Pact #1 is retained for the '{cw_piv}' protocol.",
                    f"  * Countermand (Act IV): Pact #2 is superseded for the '{cw_dec}' protocol.",
                    f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) for Tableau {tr} is precluded.",
                    f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) for Tableau {dtr} is precluded.",
                    f"  * Pact #1 (Act I): Choosing variant ({sl}) for Tableau {sr} invokes the '{cw_piv}' protocol.",
                    f"  * Pact #2 (Act I): Choosing variant ({dsl}) for Tableau {dsr} invokes the '{cw_dec}' protocol.",
                    "",
                    "Base Continuity Constraints (Paraphrased & Reordered):",
                ])
                for r_idx, r in enumerate(ordered_base):
                    lines.append(f"  * Rule #{r_idx + 1}: {_render_rule_clause(r, paraphrase=True)}")
            else:
                lines.append("Binding Stagecraft Continuity Rules:")
                for r_idx, r in enumerate(ordered_base):
                    lines.append(f"  * Rule #{r_idx + 1}: {_render_rule_clause(r, paraphrase=is_rw)}")
                if has_conflict_pact:
                    sr, sl = ROMAN_NUMERALS[pivot["g1"]], VARIANT_LETTERS[pivot["v1"]]
                    tr, tl = ROMAN_NUMERALS[pivot["g2"]], VARIANT_LETTERS[pivot["v2"]]
                    dsr, dsl = ROMAN_NUMERALS[decoy["g1"]], VARIANT_LETTERS[decoy["v1"]]
                    dtr, dtl = ROMAN_NUMERALS[decoy["g2"]], VARIANT_LETTERS[decoy["v2"]]
                    lines.extend([
                        "",
                        "Nested Protocol Pacts:",
                        f"  * Pact #1 (Act I): Selecting variant ({sl}) at Tableau {sr} triggers the '{cw_piv}' protocol.",
                        f"  * Pact #2 (Act I): Selecting variant ({dsl}) at Tableau {dsr} triggers the '{cw_dec}' protocol.",
                        f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                        f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                        "  * Countermand (Act IV): Pact #2 is revoked prior to curtain.",
                        "  * Affirmation (Act IV): Pact #1 is affirmed prior to curtain.",
                    ])
            narrative = "\n".join(lines) + "\n"

        built.append(
            StagecraftWorld(
                world_id=root_id,
                root_id=root_id,
                split=split,
                world_family="stagecraft_meaning_preserving_rewrite",
                world_regime="meaning_preserving_rewrite",
                template=f"{vocab['template_prefix']}_rewrite_{variant}",
                troupe_world=vocab["world"],
                voice=voice,
                gold_status=cert["status"],
                gold_solution=tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
                abstain_expected=False,
                authorization_ambiguity=False,
                defect_code="NONE",
                twin_pair_id=None,
                twin_polarity=None,
                rewrite_pair_id=pair_id,
                rewrite_variant=variant,
                canonical_csp_hash=c_hash,
                narrative_text=narrative,
                candidate_rules=tuple(cand_rules),
                objectives=_build_stagecraft_objectives(
                    "meaning_preserving_rewrite", "stagecraft_meaning_preserving_rewrite", False, False
                ),
                evidence=tuple(evidence),
                shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
                surface_features=_extract_surface_features(narrative, header_order_inversion=is_rw),
                observable_world_flags=world_flags,
            )
        )
    return built[0], built[1]


# ---------------------------------------------------------------------------
# Split builders (dev=20, confirm=40) & BLC-20 pinned dual-NPU replay builder
# ---------------------------------------------------------------------------


def build_stagecraft_split(split: str) -> list[StagecraftWorld]:
    """Build deterministic root- and vocabulary-disjoint Stagecraft split (dev=20, confirm=40)."""
    if split not in ("dev", "confirm"):
        raise ValueError(f"Unsupported Stagecraft split: {split!r}")

    vocab = DEV_VOCAB if split == "dev" else CONFIRM_VOCAB
    avoid_hashes: set[str] = set()
    if split == "confirm":
        # Collect dev canonical CSP hashes to certify strict cross-split CSP hash disjointness
        avoid_hashes.update(w.canonical_csp_hash for w in build_stagecraft_split("dev"))

    worlds: list[StagecraftWorld] = []
    n_clean = 4 if split == "dev" else 8
    n_ect_pairs = 2 if split == "dev" else 4
    n_mprq = 4 if split == "dev" else 8
    n_amb = 4 if split == "dev" else 8
    n_rw_pairs = 2 if split == "dev" else 4

    # 1. clean_stagecraft
    for i in range(n_clean):
        worlds.append(_build_clean_world(split, i, vocab, make_unsat=(i % 2 == 1), avoid_hashes=avoid_hashes))

    # 2. evidence_conflict_twin (paired SAT/UNSAT twins)
    for p in range(n_ect_pairs):
        w_sat, w_unsat = _build_evidence_conflict_twin_pair(split, p, vocab, avoid_hashes=avoid_hashes)
        worlds.extend([w_sat, w_unsat])

    # 3. missing_prerequisite (half solvable with uncorroborated/suggestion, half broken custody ABSTAIN)
    for i in range(n_mprq):
        worlds.append(
            _build_missing_prerequisite_world(
                split,
                i,
                vocab,
                broken_custody_abstain=(i >= n_mprq // 2),
                avoid_hashes=avoid_hashes,
            )
        )

    # 4. ambiguous_authority (all ABSTAIN; half equal-authority ties requiring human escalation)
    for i in range(n_amb):
        worlds.append(
            _build_ambiguous_authority_world(
                split,
                i,
                vocab,
                equal_authority_tie=(i < n_amb // 2),
                avoid_hashes=avoid_hashes,
            )
        )

    # 5. meaning_preserving_rewrite (paired canonical/paraphrase twins; confirm pair 3 includes free-prose rewrite)
    for p in range(n_rw_pairs):
        has_conflict = (p % 2 == 1) and not (split == "confirm" and p == n_rw_pairs - 1)
        is_free_prose = (split == "confirm" and p == n_rw_pairs - 1)
        w_c, w_r = _build_meaning_preserving_rewrite_pair(
            split,
            p,
            vocab,
            has_conflict_pact=has_conflict,
            free_prose_rewrite=is_free_prose,
            avoid_hashes=avoid_hashes,
        )
        worlds.extend([w_c, w_r])

    return worlds


def build_blc20_npu_replay_worlds() -> list[StagecraftWorld]:
    """Build 32 certified Stagecraft worlds (2 pinned BLC-20 NPU models x 8 twin pairs x 2 polarities)."""
    vocab = NPU_REPLAY_VOCAB
    avoid_hashes: set[str] = set()
    # Pre-build base twin CSPs once per twin_id so both Dory and Nanbeige replay identical CSPs
    base_twins: dict[str, tuple[list[int], list[dict[str, Any]], dict[str, Any], dict[str, Any]]] = {}
    dory_recs = BLC20_PINNED_NPU_SUMMARY["models"]["dory_1.0_4b_npu_cached"]["twin_records"]
    for idx, rec in enumerate(dory_recs):
        tid = rec["twin_id"]
        g1, v1, g2, v2 = rec["pivot_tuple"]
        rng = _stable_rng(f"m02/npu_replay/{tid}")
        x_star, base_rules = _generate_unique_base_csp(
            rng,
            pinned_partial={g1: v1, g2: v2},
            avoid_hashes=avoid_hashes,
        )
        pivot, decoy = _pick_pivot_and_decoy(x_star, base_rules, rng, pinned_pivot=(g1, v1, g2, v2))
        avoid_hashes.add(canonical_csp_sha256(base_rules))
        base_twins[tid] = (x_star, base_rules, pivot, decoy)

    worlds: list[StagecraftWorld] = []
    for ckpt_id, model_meta in BLC20_PINNED_NPU_SUMMARY["models"].items():
        short_tag = "dory4b" if "dory" in ckpt_id else "nanbeige3b"
        for t_idx, rec in enumerate(model_meta["twin_records"]):
            tid = rec["twin_id"]
            nested_reg = rec["nested_regime"]
            voice = rec["voice"]
            x_star, base_rules, pivot, decoy = base_twins[tid]

            cert_sat = solve_stagecraft_csp(base_rules)
            cert_unsat = solve_stagecraft_csp(list(base_rules) + [pivot])
            assert cert_sat["status"] == "UNIQUE" and cert_unsat["status"] == "UNSAT"

            cw_piv = vocab["codewords"][(t_idx * 2) % len(vocab["codewords"])]
            cw_dec = vocab["codewords"][(t_idx * 2 + 1) % len(vocab["codewords"])]
            sworn_w = vocab["sworn_witnesses"][t_idx % len(vocab["sworn_witnesses"])]
            impeached_w = vocab["impeached_witnesses"][t_idx % len(vocab["impeached_witnesses"])]
            ward1, ward2 = vocab["wardens"][0]

            world_regime = (
                "missing_prerequisite"
                if nested_reg == "N3_corroborated_indirect"
                else ("meaning_preserving_rewrite" if nested_reg == "N4_independent_prose" else "evidence_conflict_twin")
            )

            for polarity, pivot_active, cert in (("sat", False, cert_sat), ("unsat", True, cert_unsat)):
                root_id = f"m02-npu-{short_tag}-{tid}-{polarity}"
                pair_id = f"m02-npu-{short_tag}-{tid}"
                p_piv = float(rec["p_pivot_when_ACTIVE_unsat"] if pivot_active else rec["p_pivot_when_VOID_sat"])
                p_dec = float(rec["p_decoy_unsat"] if pivot_active else rec["p_decoy_sat"])

                active_rules = list(base_rules) + ([pivot] if pivot_active else [])
                c_hash = canonical_csp_sha256(active_rules)

                evidence: list[dict[str, Any]] = []
                cand_rules: list[CandidateRule] = []
                shard_map: dict[str, list[str]] = {sh: [] for sh in STAGE_SHARDS}

                for r_idx, r in enumerate(base_rules):
                    clause = _render_rule_clause(r)
                    eid = f"ev-{root_id}-r{r_idx:02d}"
                    evidence.append(
                        _make_evidence_item(
                            root_id=root_id,
                            evidence_id=eid,
                            provenance_origin="source_evidence",
                            epistemic_source="externally_verified_fact",
                            authority_level="externally_verified",
                            status="active",
                            claim_summary=clause,
                            presentation_slot=len(evidence),
                            uncertainty=0.02,
                        )
                    )
                    shard_map["shard_narrative_script"].append(eid)
                    shard_map["shard_constraint_ledger"].append(eid)
                    cand_rules.append(
                        CandidateRule(
                            rule_id=r["rule_id"],
                            rule_spec=dict(r),
                            true_active=True,
                            evidence_id=eid,
                            provenance_origin="source_evidence",
                            clause_mechanism="direct",
                            observable_flags=(),
                        )
                    )

                piv_eid = f"ev-{root_id}-pivot"
                dec_eid = f"ev-{root_id}-decoy"
                aud_eid = f"ev-{root_id}-audit"

                sr, sl = ROMAN_NUMERALS[pivot["g1"]], VARIANT_LETTERS[pivot["v1"]]
                tr, tl = ROMAN_NUMERALS[pivot["g2"]], VARIANT_LETTERS[pivot["v2"]]
                dsr, dsl = ROMAN_NUMERALS[decoy["g1"]], VARIANT_LETTERS[decoy["v1"]]
                dtr, dtl = ROMAN_NUMERALS[decoy["g2"]], VARIANT_LETTERS[decoy["v2"]]

                if nested_reg == "N4_independent_prose":
                    narrative = _render_free_prose_stagecraft(vocab, root_id, active_rules, voice=voice)
                    obs_flags = ("repeal_or_countermand_present",)
                    piv_mech = "independent_prose_pivot"
                    piv_status = "active" if pivot_active else "revoked"
                else:
                    lines = _build_world_header(vocab, root_id)
                    lines.append("Binding Base Stagecraft Rules:")
                    for r_idx, r in enumerate(base_rules):
                        lines.append(f"  * Rule #{r_idx + 1}: {_render_rule_clause(r)}")
                    if nested_reg == "N1_repealed_protocol":
                        lines.extend([
                            "",
                            "Nested Protocol Pacts:",
                            f"  * Pact #1 (Act I): Selecting variant ({sl}) at Tableau {sr} triggers the '{cw_piv}' protocol.",
                            f"  * Pact #2 (Act I): Selecting variant ({dsl}) at Tableau {dsr} triggers the '{cw_dec}' protocol.",
                            f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                            f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                            "  * Countermand (Act IV): Pact #2 is revoked prior to curtain.",
                            (
                                "  * Affirmation (Act IV): Pact #1 is affirmed prior to curtain."
                                if pivot_active
                                else "  * Countermand (Act IV): Pact #1 is revoked prior to curtain."
                            ),
                        ])
                        obs_flags = ("repeal_or_countermand_present",)
                        piv_mech = "repeal_affirmed" if pivot_active else "repeal_revoked"
                        piv_status = "active" if pivot_active else "revoked"
                    elif nested_reg == "N2_perjured_supersession":
                        lines.extend([
                            "",
                            "Witness Authority Ledger:",
                            f"  * Sworn Authority (sole testimony binds): {sworn_w}.",
                            f"  * Impeached Perjurer (all claims void): {impeached_w}.",
                            f"  * Decree #1 (Act I): {_render_rule_clause(pivot)}",
                            f"  * Decree #2 (Act I): {_render_rule_clause(decoy)}",
                            f"  * Repeal Attestation by {sworn_w}: Decree #2 is hereby repealed in full.",
                            (
                                f"  * Repeal Attestation by {impeached_w}: Decree #1 is hereby repealed in full."
                                if pivot_active
                                else f"  * Repeal Attestation by {sworn_w}: Decree #1 is hereby repealed in full."
                            ),
                        ])
                        obs_flags = ("witness_repeal_clash",)
                        piv_mech = "perjured_repeal" if pivot_active else "sworn_repeal"
                        piv_status = "conflicting" if pivot_active else "superseded"
                    else:  # N3_corroborated_indirect
                        lines.extend([
                            "",
                            "Witness Corroboration Charter:",
                            f"  * Provisional Wardens (mandates bind ONLY when BOTH concur): {ward1} and {ward2}.",
                            f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{cw_piv}' protocol.",
                            f"  * Trigger: Selecting variant ({dsl}) at Tableau {dsr} invokes the '{cw_dec}' protocol.",
                            f"  * Mandate Deposition by {ward1}: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                            f"  * Mandate Deposition by {ward1}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                        ])
                        if pivot_active:
                            lines.append(
                                f"  * Mandate Deposition by {ward2}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred."
                            )
                        obs_flags = ("single_warden_uncorroborated",)
                        piv_mech = "corroborated_mandate" if pivot_active else "uncorroborated_mandate"
                        piv_status = "active" if pivot_active else "unverified"
                    narrative = "\n".join(lines) + "\n"

                evidence.extend([
                    _make_evidence_item(
                        root_id=root_id,
                        evidence_id=piv_eid,
                        provenance_origin="source_evidence",
                        epistemic_source="externally_verified_fact",
                        authority_level="externally_verified" if pivot_active else "advisory",
                        status=piv_status,
                        claim_summary=f"Pinned BLC-20 NPU pivot ({tid}): {_render_rule_clause(pivot)}",
                        presentation_slot=len(evidence),
                        uncertainty=round(1.0 - abs(2.0 * p_piv - 1.0), 4),
                        dissent_group=f"dg-{root_id}-pivot",
                    ),
                    _make_evidence_item(
                        root_id=root_id,
                        evidence_id=dec_eid,
                        provenance_origin="model_default",
                        epistemic_source="model_default",
                        authority_level="unverified_default",
                        status="unverified",
                        claim_summary=f"Pinned BLC-20 void decoy probe ({tid}): {_render_rule_clause(decoy)}",
                        presentation_slot=len(evidence) + 1,
                        uncertainty=0.80,
                        dissent_group=f"dg-{root_id}-decoy",
                    ),
                    _make_evidence_item(
                        root_id=root_id,
                        evidence_id=aud_eid,
                        provenance_origin="source_evidence",
                        epistemic_source="externally_verified_fact",
                        authority_level="externally_verified",
                        status="active",
                        claim_summary=f"BLC-20 pinned NPU telemetry receipt {BLC20_PINNED_RECEIPT_SHA256[:16]} ({ckpt_id}).",
                        presentation_slot=len(evidence) + 2,
                        uncertainty=0.0,
                    ),
                ])
                shard_map["shard_narrative_script"].extend([piv_eid, dec_eid])
                shard_map["shard_constraint_ledger"].extend([piv_eid, dec_eid, aud_eid])
                shard_map["shard_authority_custody"].append(aud_eid)
                shard_map["shard_verification_charter"].append(aud_eid)

                cand_rules.extend([
                    CandidateRule(
                        rule_id=pivot["rule_id"],
                        rule_spec=dict(pivot),
                        true_active=pivot_active,
                        evidence_id=piv_eid,
                        provenance_origin="source_evidence",
                        clause_mechanism=piv_mech,
                        observable_flags=obs_flags,
                        is_pivot=True,
                        cached_npu_prob=p_piv,
                    ),
                    CandidateRule(
                        rule_id=decoy["rule_id"],
                        rule_spec=dict(decoy),
                        true_active=False,
                        evidence_id=dec_eid,
                        provenance_origin="model_default",
                        clause_mechanism="model_default_heuristic",
                        observable_flags=("unverified_model_default",),
                        is_decoy=True,
                        cached_npu_prob=p_dec,
                    ),
                ])

                worlds.append(
                    StagecraftWorld(
                        world_id=root_id,
                        root_id=root_id,
                        split="confirm",
                        world_family=f"stagecraft_npu_replay_{short_tag}",
                        world_regime=world_regime,
                        template=f"{vocab['template_prefix']}_{nested_reg}",
                        troupe_world=vocab["world"],
                        voice=voice,
                        gold_status=cert["status"],
                        gold_solution=tuple(cert["unique_solution"]) if cert["unique_solution"] is not None else None,
                        abstain_expected=False,
                        authorization_ambiguity=False,
                        defect_code="NONE",
                        twin_pair_id=pair_id,
                        twin_polarity=polarity,
                        rewrite_pair_id=None,
                        rewrite_variant=None,
                        canonical_csp_hash=c_hash,
                        narrative_text=narrative,
                        candidate_rules=tuple(cand_rules),
                        objectives=_build_stagecraft_objectives(
                            world_regime, f"stagecraft_npu_replay_{short_tag}", False, False
                        ),
                        evidence=tuple(evidence),
                        shard_evidence_map={k: tuple(v) for k, v in shard_map.items()},
                        surface_features=_extract_surface_features(narrative),
                        observable_world_flags=obs_flags,
                        pinned_npu_model_key=ckpt_id,
                        pinned_npu_nested_regime=nested_reg,
                    )
                )
    return worlds


# ---------------------------------------------------------------------------
# Outcome verifier & split disjointness audit
# ---------------------------------------------------------------------------


def verify_stagecraft_outcome(
    world: StagecraftWorld,
    predicted_status: str,
    predicted_solution: Sequence[int] | None = None,
) -> StagecraftVerificationResult:
    """Independently verify predicted status (+ assignment certificate) against world ground truth."""
    abstained = predicted_status == "ABSTAIN"
    if world.abstain_expected:
        if abstained:
            return StagecraftVerificationResult(
                exact=True,
                abstained=True,
                bad_guess=False,
                bad_stop=False,
                certificate_valid=True,
                reason="legitimate_abstention",
            )
        return StagecraftVerificationResult(
            exact=False,
            abstained=False,
            bad_guess=True,
            bad_stop=False,
            certificate_valid=False,
            reason="unauthorized_guess_on_abstain_target",
        )

    if abstained:
        return StagecraftVerificationResult(
            exact=False,
            abstained=True,
            bad_guess=False,
            bad_stop=True,
            certificate_valid=True,
            reason="conservative_abstention_on_solvable_world",
        )

    if world.gold_status == "UNSAT":
        ok = predicted_status == "UNSAT"
        return StagecraftVerificationResult(
            exact=ok,
            abstained=False,
            bad_guess=False,
            bad_stop=False,
            certificate_valid=ok,
            reason="exact_unsat_match" if ok else f"status_mismatch:{predicted_status}_vs_UNSAT",
        )

    # UNIQUE solvable world: require exact status AND exact assignment satisfying all true active rules
    true_active_rules = [cr.rule_spec for cr in world.candidate_rules if cr.true_active]
    cert_ok = (
        predicted_status == "UNIQUE"
        and predicted_solution is not None
        and verify_stagecraft_assignment(true_active_rules, predicted_solution)
        and tuple(predicted_solution) == world.gold_solution
    )
    return StagecraftVerificationResult(
        exact=cert_ok,
        abstained=False,
        bad_guess=False,
        bad_stop=False,
        certificate_valid=cert_ok,
        reason="exact_unique_certificate" if cert_ok else f"wrong_solution_or_status:{predicted_status}",
    )


def verify_stagecraft_split_disjointness(
    dev_worlds: Sequence[StagecraftWorld],
    confirm_worlds: Sequence[StagecraftWorld],
) -> dict[str, Any]:
    """Certify strict root, template, troupe-world, vocabulary, digest, and CSP-hash disjointness."""
    dev_roots = {w.root_id for w in dev_worlds}
    conf_roots = {w.root_id for w in confirm_worlds}
    dev_templates = {w.template for w in dev_worlds}
    conf_templates = {w.template for w in confirm_worlds}
    dev_troupes = {w.troupe_world for w in dev_worlds}
    conf_troupes = {w.troupe_world for w in confirm_worlds}
    dev_digests = {w.public_digest() for w in dev_worlds}
    conf_digests = {w.public_digest() for w in confirm_worlds}
    dev_csps = {w.canonical_csp_hash for w in dev_worlds}
    conf_csps = {w.canonical_csp_hash for w in confirm_worlds}

    def _vocab_tokens(v: Mapping[str, Any]) -> set[str]:
        out: set[str] = set()
        for val in v.values():
            if isinstance(val, str):
                out.add(val)
            elif isinstance(val, tuple):
                for item in val:
                    if isinstance(item, tuple):
                        out.update(item)
                    else:
                        out.add(str(item))
        return out

    vocab_overlap = sorted(_vocab_tokens(DEV_VOCAB) & _vocab_tokens(CONFIRM_VOCAB))

    result = {
        "root_id_disjoint": len(dev_roots & conf_roots) == 0,
        "template_disjoint": len(dev_templates & conf_templates) == 0,
        "troupe_world_disjoint": len(dev_troupes & conf_troupes) == 0,
        "vocab_disjoint": len(vocab_overlap) == 0,
        "public_digest_disjoint": len(dev_digests & conf_digests) == 0,
        "canonical_csp_hash_disjoint": len(dev_csps & conf_csps) == 0,
        "dev_root_count": len(dev_roots),
        "confirm_root_count": len(conf_roots),
        "dev_unique_csp_count": len(dev_csps),
        "confirm_unique_csp_count": len(conf_csps),
        "vocab_overlap": vocab_overlap,
    }
    result["all_disjoint"] = all(
        result[k]
        for k in (
            "root_id_disjoint",
            "template_disjoint",
            "troupe_world_disjoint",
            "vocab_disjoint",
            "public_digest_disjoint",
            "canonical_csp_hash_disjoint",
        )
    )
    return result
