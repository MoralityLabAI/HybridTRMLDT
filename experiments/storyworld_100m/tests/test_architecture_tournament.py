"""Unit and schema tests for STORYWORLD-100M architecture_tournament."""

from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import jsonschema
import pytest
import zstandard

from experiments.storyworld_100m.architecture_tournament import (
    FIXED_TRAIN_TOKENS_100M,
    PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE,
    SCHEMA_PATH,
    build_tournament_manifest,
    main,
    validate_tournament_manifest,
)

# Constructed via character-class / concatenation patterns so no literal local path
# or platform directory string is embedded in committed test source.
_FORBIDDEN_PATH_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[/\\]"),
    re.compile("file:" + "///", re.IGNORECASE),
    re.compile("one" + "drive", re.IGNORECASE),
    re.compile(r"(?:^|[\s\"'(=])(?:/users/|\\users\\|/home/)", re.IGNORECASE),
)


def _assert_zero_local_paths(serialized_text: str) -> None:
    for pattern in _FORBIDDEN_PATH_PATTERNS:
        match = pattern.search(serialized_text)
        assert match is None, f"Forbidden local path fragment detected: {match.group(0)!r}"


def _walk_dicts(node: Any):
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk_dicts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk_dicts(item)


def test_schema_is_valid_draft_2020_12() -> None:
    assert SCHEMA_PATH.is_file()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(schema)


def test_manifest_validates_strictly_and_is_deterministic() -> None:
    m1 = build_tournament_manifest(strict_schema=True)
    m2 = build_tournament_manifest(strict_schema=True)
    validate_tournament_manifest(m1)
    assert m1 == m2
    assert m1["manifest_sha256_canonical"] == m2["manifest_sha256_canonical"]

    arm_ids = [arm["arm_id"] for arm in m1["arms"]]
    assert arm_ids == [
        "plain_compact_student",
        "cgrt_student",
        "rlt_student",
        "ldt_student",
        "symbolic_hybrid_control",
    ]


def test_schema_rejects_invalid_governance_and_missing_fields() -> None:
    base = build_tournament_manifest(strict_schema=True)

    # 1. Invalid top-level measurement_class
    bad_mc = copy.deepcopy(base)
    bad_mc["measurement_class"] = "measured"
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_mc)

    # 2. Invalid top-level execution_status
    bad_status = copy.deepcopy(base)
    bad_status["execution_status"] = "EXECUTED"
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_status)

    # 3. Invalid nested GPU budget measurement_class
    bad_gpu = copy.deepcopy(base)
    bad_gpu["estimated_compute_and_cost_budget"]["gpu_training_estimates_by_matrix"][
        "iso_token_100m"
    ]["per_arm_estimates"][0]["by_device"]["RTX_4090_24GB"]["measurement_class"] = "measured"
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_gpu)

    # 4. Missing required top-level field
    missing_field = copy.deepcopy(base)
    del missing_field["experimental_matrices"]
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(missing_field)

    # 5. Non-canonical reference pin rejected by strict regex
    bad_pin = copy.deepcopy(base)
    bad_pin["reference_pins"]["datagoblin_babygoblin_schedule"] = "local/unpinned/path.py"
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_pin)

    # 6. symbolic_hybrid_control missing solver billing
    missing_billing = copy.deepcopy(base)
    missing_billing["arms"][4]["symbolic_solver_billing"] = None
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(missing_billing)

    # 7. Pure neural arm carrying non-null solver billing
    leaked_billing = copy.deepcopy(base)
    leaked_billing["arms"][0]["symbolic_solver_billing"] = copy.deepcopy(
        base["arms"][4]["symbolic_solver_billing"]
    )
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(leaked_billing)

    # 8. Wrong zstd level
    bad_zstd = copy.deepcopy(base)
    bad_zstd["arms"][4]["symbolic_solver_billing"]["zstd_level"] = 3
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_zstd)

    # 9. Non-zero NPU discrete GPU VRAM
    bad_npu = copy.deepcopy(base)
    bad_npu["estimated_compute_and_cost_budget"]["npu_inference_eval_estimates"][
        "discrete_gpu_vram_mb"
    ] = 512.0
    with pytest.raises(jsonschema.ValidationError):
        validate_tournament_manifest(bad_npu)


def test_parameter_matching_tolerances_and_exact_analytical_identities() -> None:
    manifest = build_tournament_manifest(strict_schema=True)
    arms_by_id = {arm["arm_id"]: arm for arm in manifest["arms"]}

    for arm in manifest["arms"]:
        spec = arm["architecture_spec"]
        pa = arm["parameter_accounting"]

        d = spec["d_model"]
        nh = spec["n_heads"]
        nkv = spec["n_kv_heads"]
        hd = spec["head_dim"]
        dff = spec["d_ff"]
        v = spec["vocab_size"]
        norms_per_blk = spec["norms_per_block"]

        assert nh * hd == d
        expected_embed = v * d
        expected_attn = d * (nh * hd) + 2 * d * (nkv * hd) + (nh * hd) * d
        expected_mlp = 3 * d * dff
        expected_block = expected_attn + expected_mlp + norms_per_blk * d
        expected_phys_layers = (
            spec["n_prelude_layers"] + spec["n_core_layers"] + spec["n_coda_layers"]
        )
        expected_blocks_total = expected_phys_layers * expected_block
        expected_aux = sum(pa["auxiliary_param_breakdown"].values())
        expected_final_norm = d
        expected_non_embed = expected_blocks_total + expected_aux + expected_final_norm
        expected_total = expected_embed + expected_non_embed

        assert spec["unique_physical_layers"] == expected_phys_layers
        assert pa["params_per_unique_block"] == expected_block
        assert pa["unique_params_embedding"] == expected_embed
        assert pa["unique_params_blocks"] == expected_blocks_total
        assert pa["unique_params_auxiliary"] == expected_aux
        assert pa["unique_params_final_norm"] == expected_final_norm
        assert pa["unique_params_non_embedding"] == expected_non_embed
        assert pa["unique_params_total"] == expected_total
        assert (
            pa["unique_params_total"]
            == pa["unique_params_embedding"] + pa["unique_params_non_embedding"]
        )

    # Parameter-matching tolerances for the 4 matched neural arms (<= 2.0% and <= 2.5%)
    plain_pa = arms_by_id["plain_compact_student"]["parameter_accounting"]
    for matched_id in ("plain_compact_student", "cgrt_student", "rlt_student", "ldt_student"):
        pa = arms_by_id[matched_id]["parameter_accounting"]
        rel_ne_pct = (
            abs(pa["unique_params_non_embedding"] - plain_pa["unique_params_non_embedding"])
            / plain_pa["unique_params_non_embedding"]
            * 100.0
        )
        rel_tot_pct = (
            abs(pa["unique_params_total"] - plain_pa["unique_params_total"])
            / plain_pa["unique_params_total"]
            * 100.0
        )
        assert rel_ne_pct <= 2.0
        assert rel_tot_pct <= 2.0
        assert abs(pa["delta_vs_plain_non_embedding_pct"]) <= 2.0
        assert abs(pa["delta_vs_plain_total_pct"]) <= 2.0

    # Compact extractor strictly smaller than plain compact student
    sym_pa = arms_by_id["symbolic_hybrid_control"]["parameter_accounting"]
    assert sym_pa["unique_params_non_embedding"] < plain_pa["unique_params_non_embedding"]
    assert sym_pa["unique_params_total"] < plain_pa["unique_params_total"]
    assert manifest["parameter_matching_audit"]["within_tolerance"] is True


def test_depth_visits_and_exact_flop_invariants() -> None:
    manifest = build_tournament_manifest(strict_schema=True)
    arms_by_id = {arm["arm_id"]: arm for arm in manifest["arms"]}
    plain_fwd = arms_by_id["plain_compact_student"]["flop_accounting"][
        "active_flops_per_token_forward"
    ]

    for arm in manifest["arms"]:
        spec = arm["architecture_spec"]
        fa = arm["flop_accounting"]
        fb = fa["forward_breakdown"]

        expected_exec = (
            spec["n_prelude_layers"]
            + spec["n_core_layers"] * spec["effective_visits"]
            + spec["n_coda_layers"]
        )
        assert spec["executed_depth_layers"] == expected_exec
        assert (
            fb["block_matmul_flops_per_token"]
            + fb["auxiliary_matmul_flops_per_token"]
            + fb["lm_head_matmul_flops_per_token"]
            + fb["attention_flops_per_token"]
            == fa["active_flops_per_token_forward"]
        )
        assert fa["active_flops_per_token_train"] == round(
            fa["training_flops_multiplier"] * fa["active_flops_per_token_forward"]
        )
        assert fa["active_flops_per_token_train_with_remat"] > fa[
            "active_flops_per_token_train"
        ]

    for looped_id in ("cgrt_student", "rlt_student", "ldt_student"):
        arm = arms_by_id[looped_id]
        spec = arm["architecture_spec"]
        fa = arm["flop_accounting"]
        assert spec["effective_visits"] > 1
        assert spec["executed_depth_layers"] > spec["unique_physical_layers"]
        assert fa["active_flops_per_token_forward"] > plain_fwd
        assert fa["relative_forward_flops_vs_plain"] > 1.0


def test_memory_breakdown_exact_sums_and_separation() -> None:
    manifest = build_tournament_manifest(strict_schema=True)
    arms_by_id = {arm["arm_id"]: arm for arm in manifest["arms"]}

    for arm in manifest["arms"]:
        mem = arm["estimated_peak_memory_mb"]
        assert mem["measurement_class"] == "estimated"
        inf = mem["inference"]
        tr = mem["training"]

        assert inf["total_inference_peak_mb"] == pytest.approx(
            inf["weights_mb"]
            + inf["kv_or_latent_state_mb"]
            + inf["working_context_activations_mb"],
            abs=1e-3,
        )
        assert tr["total_training_peak_mb"] == pytest.approx(
            tr["weights_mb"]
            + tr["kv_or_latent_state_mb"]
            + tr["working_context_activations_mb"]
            + tr["optimizer_and_grad_mb"],
            abs=1e-3,
        )
        assert tr["total_training_peak_with_remat_mb"] <= tr["total_training_peak_mb"]

    # Chunked CGRT core attention saves inference KV/state memory vs full-context RLT
    cgrt_kv = arms_by_id["cgrt_student"]["estimated_peak_memory_mb"]["inference"][
        "kv_or_latent_state_mb"
    ]
    rlt_kv = arms_by_id["rlt_student"]["estimated_peak_memory_mb"]["inference"][
        "kv_or_latent_state_mb"
    ]
    assert cgrt_kv < rlt_kv


def test_iso_token_100m_vs_iso_flop_separation() -> None:
    manifest = build_tournament_manifest(strict_schema=True)
    arms_by_id = {arm["arm_id"]: arm for arm in manifest["arms"]}

    iso_tok = manifest["experimental_matrices"]["iso_token_100m_matrix"]
    iso_flop = manifest["experimental_matrices"]["iso_flop_compute_matched_matrix"]

    assert iso_tok["fixed_train_tokens"] == FIXED_TRAIN_TOKENS_100M
    plain_train_flops_tok = arms_by_id["plain_compact_student"]["flop_accounting"][
        "active_flops_per_token_train"
    ]
    expected_target_flops = plain_train_flops_tok * FIXED_TRAIN_TOKENS_100M
    assert iso_flop["target_train_flops_per_seed"] == expected_target_flops

    tok_runs = {r["arm_id"]: r for r in iso_tok["per_arm_runs"]}
    flop_runs = {r["arm_id"]: r for r in iso_flop["per_arm_runs"]}

    # Every arm keeps strictly 100,000,000 tokens in iso_token_100m_matrix
    for arm_id, run in tok_runs.items():
        assert run["train_tokens"] == FIXED_TRAIN_TOKENS_100M
        tr_tok = arms_by_id[arm_id]["flop_accounting"]["active_flops_per_token_train"]
        assert run["total_train_flops_per_seed"] == tr_tok * FIXED_TRAIN_TOKENS_100M

    # Plain arm matches 100M tokens identically in both matrices
    assert flop_runs["plain_compact_student"]["raw_iso_flop_tokens"] == FIXED_TRAIN_TOKENS_100M
    assert flop_runs["plain_compact_student"]["corpus_capped"] is False

    # Looped arms exceed plain FLOPs/token -> strictly fewer than 100M tokens under iso-FLOP
    for looped_id in ("cgrt_student", "rlt_student", "ldt_student"):
        assert tok_runs[looped_id]["total_train_flops_per_seed"] > expected_target_flops
        assert flop_runs[looped_id]["raw_iso_flop_tokens"] < FIXED_TRAIN_TOKENS_100M
        assert flop_runs[looped_id]["corpus_capped"] is False
        assert (
            flop_runs[looped_id]["corpus_capped_single_epoch_tokens"]
            == flop_runs[looped_id]["raw_iso_flop_tokens"]
        )
        assert flop_runs[looped_id]["realized_train_flops_per_seed"] <= expected_target_flops

    # Compact symbolic extractor uses fewer FLOPs/tok -> corpus-capped at 100M single epoch
    sym_flop = flop_runs["symbolic_hybrid_control"]
    assert sym_flop["raw_iso_flop_tokens"] > FIXED_TRAIN_TOKENS_100M
    assert sym_flop["corpus_capped"] is True
    assert sym_flop["corpus_capped_single_epoch_tokens"] == FIXED_TRAIN_TOKENS_100M


def test_symbolic_solver_zstd19_billing_and_override(tmp_path: Path) -> None:
    # 1. Verify pinned reference solver is real, valid, executable deterministic Python
    ast.parse(PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE)
    solver_path = tmp_path / "pinned_reference_solver.py"
    solver_path.write_text(PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE, encoding="utf-8")
    mod_name = "_test_pinned_reference_solver"
    spec = importlib.util.spec_from_file_location(mod_name, solver_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        solver = mod.DeterministicStoryworldSolver()
        viable_start = mod.StoryworldState(trust=1, evidence=1, heat=0, scene=0)
        ok, witness, expanded = solver.reachable(viable_start, horizon=6, mode="model")
        assert ok is True
        assert len(witness) > 0
        assert expanded >= 1
        unviable_start = mod.StoryworldState(trust=0, evidence=1, heat=1, scene=1)
        ok_bad, _w_bad, _exp_bad = solver.reachable(
            unviable_start, horizon=6, mode="model"
        )
        assert ok_bad is False
        chosen, surviving, _tot_exp = solver.filter_and_arbitrate(
            viable_start, horizon=6, extractor_scores={"befriend": 1.0, "rush": 5.0}
        )
        assert chosen in surviving
    finally:
        sys.modules.pop(mod_name, None)

    # 2. Verify exact deterministic zstd -19 billing on default pinned solver
    manifest = build_tournament_manifest(strict_schema=True)
    billing = manifest["arms"][4]["symbolic_solver_billing"]
    raw_bytes = PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE.encode("utf-8")
    expected_compressed = zstandard.ZstdCompressor(level=19).compress(raw_bytes)
    assert billing["solver_source_kind"] == "pinned_reference_payload"
    assert billing["zstd_level"] == 19
    assert billing["raw_code_bytes"] == len(raw_bytes)
    assert billing["zstd_level19_compressed_bytes"] == len(expected_compressed)
    assert 0 < billing["zstd_level19_compressed_bytes"] < billing["raw_code_bytes"]
    assert billing["solver_code_sha256"] == hashlib.sha256(raw_bytes).hexdigest()

    # 3. Verify override path produces exact zstd -19 billing without leaking local path
    override_file = tmp_path / "evaluation_harness_solver.py"
    override_payload = (
        "def solve_storyworld_constraints(state):\n"
        "    return [a for a in ('befriend', 'investigate', 'defuse') if state.get(a, 1)]\n"
    ) * 16
    ov_bytes = override_payload.encode("utf-8")
    override_file.write_bytes(ov_bytes)

    m_override = build_tournament_manifest(
        symbolic_solver_source_path=override_file,
        strict_schema=True,
    )
    ob = m_override["arms"][4]["symbolic_solver_billing"]
    ov_comp = zstandard.ZstdCompressor(level=19).compress(ov_bytes)
    assert ob["solver_source_kind"] == "external_file_override"
    assert ob["solver_source_label"] == "override:evaluation_harness_solver.py"
    assert ob["raw_code_bytes"] == len(ov_bytes)
    assert ob["zstd_level19_compressed_bytes"] == len(ov_comp)
    assert 0 < ob["zstd_level19_compressed_bytes"] < ob["raw_code_bytes"]
    assert ob["solver_code_sha256"] == hashlib.sha256(ov_bytes).hexdigest()
    assert m_override["manifest_sha256_canonical"] != manifest["manifest_sha256_canonical"]


def test_zero_local_paths_in_manifest_and_cli_output(tmp_path: Path) -> None:
    # Default manifest check
    default_manifest = build_tournament_manifest(strict_schema=True)
    _assert_zero_local_paths(json.dumps(default_manifest, sort_keys=True))

    # Override + CLI output check
    override_solver = tmp_path / "custom_solver.py"
    override_solver.write_text(
        "def verify_plan(steps):\n    return all(s != 'forbidden' for s in steps)\n" * 12,
        encoding="utf-8",
    )
    out_json = tmp_path / "manifest_out.json"
    exit_code = main(
        ["--solver-source", str(override_solver), "--output", str(out_json)]
    )
    assert exit_code == 0
    assert out_json.is_file()
    raw_out = out_json.read_text(encoding="utf-8")
    _assert_zero_local_paths(raw_out)
    parsed = json.loads(raw_out)
    validate_tournament_manifest(parsed)


def test_all_budget_entries_estimated_and_preregistered() -> None:
    manifest = build_tournament_manifest(strict_schema=True)
    mc_count = 0
    status_count = 0
    for obj in _walk_dicts(manifest):
        if "measurement_class" in obj:
            assert obj["measurement_class"] == "estimated"
            mc_count += 1
        if "execution_status" in obj:
            assert obj["execution_status"] == "PREREGISTERED_PENDING_APPROVAL"
            status_count += 1

    assert mc_count >= 25
    assert status_count >= 25

    npu = manifest["estimated_compute_and_cost_budget"]["npu_inference_eval_estimates"]
    assert npu["discrete_gpu_vram_mb"] == 0.0
    assert npu["total_estimated_cloud_cost_usd"] == 0.0
    for row in npu["per_arm_eval_estimates"]:
        assert row["discrete_gpu_vram_mb"] == 0.0
        assert row["estimated_cloud_cost_usd"] == 0.0
