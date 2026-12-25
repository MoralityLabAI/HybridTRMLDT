"""Tests for STORYWORLD-100M corpus audit, schema validation, quarantine, and sealed custody."""

from __future__ import annotations

import copy
import json
import re
from pathlib import Path

import jsonschema
import pytest
import tiktoken

from experiments.storyworld_100m.corpus_audit import (
    AUDIT_TOKENIZER_ENCODING,
    SCHEMA_PATH,
    audit_local_repo_roots,
    build_corpus_manifest,
    check_sealed_exclusion,
    count_tokens_text,
    find_local_path_leaks,
    main,
    validate_corpus_manifest,
)


def _exact_cl100k_tokens(text: str) -> int:
    enc = tiktoken.get_encoding(AUDIT_TOKENIZER_ENCODING)
    return len(enc.encode(text, disallowed_special=()))


def test_schema_is_valid_draft_2020_12() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    jsonschema.Draft202012Validator.check_schema(schema)


def test_default_manifest_passes_draft_2020_12_and_accounting() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    validate_corpus_manifest(manifest)

    acct = manifest["token_accounting"]
    assert manifest["target_tokens"] == 100_000_000
    assert acct["verified_on_disk_eligible_tokens"] == 692_614
    assert acct["quarantined_excluded_tokens"] == 247_084_555
    assert acct["deterministic_generation_expansion_tokens"] == 99_307_386
    assert (
        acct["verified_on_disk_eligible_tokens"]
        + acct["deterministic_generation_expansion_tokens"]
        == manifest["target_tokens"]
    )
    assert acct["verified_on_disk_eligible_files"] == 95
    assert acct["verified_on_disk_eligible_records"] == 508
    assert acct["verified_on_disk_eligible_distinct_roots"] == 444

    plan = manifest["deterministic_generation_expansion_plan"]
    assert sum(f["target_tokens"] for f in plan["families"]) == 99_307_386
    assert plan["total_fresh_distinct_roots"] == 55_765
    assert acct["total_planned_distinct_roots"] == 56_209

    blc17 = manifest["sealed_exclusion_custody"]["blc17_72_world_reserve"]
    assert blc17["evaluated"] is False
    assert blc17["opened"] is False
    assert blc17["n_worlds"] == 72


def test_schema_rejects_missing_required_field() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    bad = copy.deepcopy(manifest)
    del bad["sealed_exclusion_custody"]
    with pytest.raises(jsonschema.ValidationError):
        validate_corpus_manifest(bad)


def test_schema_rejects_negative_expansion_gap() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    bad = copy.deepcopy(manifest)
    bad["token_accounting"]["deterministic_generation_expansion_tokens"] = -1
    with pytest.raises(jsonschema.ValidationError):
        validate_corpus_manifest(bad)


def test_validator_rejects_fake_token_inflation() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    bad = copy.deepcopy(manifest)
    bad["token_accounting"]["verified_on_disk_eligible_tokens"] += 1_000_000
    with pytest.raises(ValueError, match="Token accounting mismatch"):
        validate_corpus_manifest(bad)


def test_validator_rejects_unlicensed_repo_eligible_tokens() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    bad = copy.deepcopy(manifest)
    bad["audited_repositories"][3]["eligible"]["tokens"] = 100
    bad["token_accounting"]["verified_on_disk_eligible_tokens"] += 100
    bad["token_accounting"]["deterministic_generation_expansion_tokens"] -= 100
    bad["deterministic_generation_expansion_plan"]["total_expansion_tokens"] -= 100
    bad["deterministic_generation_expansion_plan"]["families"][-1]["target_tokens"] -= 100
    with pytest.raises(ValueError, match="Unlicensed repository"):
        validate_corpus_manifest(bad)


def test_schema_rejects_opened_blc17_reserve() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    bad = copy.deepcopy(manifest)
    bad["sealed_exclusion_custody"]["blc17_72_world_reserve"]["evaluated"] = True
    with pytest.raises(jsonschema.ValidationError):
        validate_corpus_manifest(bad)


def test_live_audit_local_repo_roots_on_synthetic_fixture(tmp_path: Path) -> None:
    mit_repo = tmp_path / "mit_storyworld_fixture"
    mit_repo.mkdir()
    (mit_repo / "LICENSE").write_text(
        "MIT License\n\nPermission is hereby granted, free of charge.\n",
        encoding="utf-8",
    )

    world_a_text = json.dumps(
        {
            "root_id": "sw100m_disk_alpha",
            "storyworld_title": "Clockwork Harbor",
            "encounters": [{"id": "e1", "text": "Inspect the tide gate."}],
        }
    )
    world_dup_root_text = json.dumps(
        {
            "root_id": "sw100m_disk_alpha",
            "storyworld_title": "Clockwork Harbor Variant Two",
            "encounters": [{"id": "e2", "text": "Different bytes, duplicate root_id."}],
        }
    )
    metta_text = "(= (gate-open $x) (and (has-key $x) (calm-tide $x)))\n"
    row_1 = json.dumps({"root_id": "sw100m_disk_row1", "prompt": "verify step 1", "answer": "ok"})
    row_2_dup = json.dumps(
        {"root_id": "sw100m_disk_row1", "prompt": "duplicate row id", "answer": "drop"}
    )
    row_3 = json.dumps({"root_id": "sw100m_disk_row2", "prompt": "verify step 2", "answer": "ok"})
    jsonl_text = f"{row_1}\n{row_2_dup}\n{row_3}\n"

    (mit_repo / "world_a.json").write_text(world_a_text, encoding="utf-8")
    (mit_repo / "world_dup_root.json").write_text(world_dup_root_text, encoding="utf-8")
    (mit_repo / "rules.metta").write_text(metta_text, encoding="utf-8")
    (mit_repo / "train_tasks.jsonl").write_text(jsonl_text, encoding="utf-8")

    # Sealed and private files that must NEVER be admitted (and sealed never opened)
    sealed_dir = mit_repo / "splits"
    sealed_dir.mkdir()
    (sealed_dir / "confirm.jsonl").write_text('{"secret": "DO_NOT_READ"}\n', encoding="utf-8")
    (mit_repo / "chat_sessions").mkdir()
    (mit_repo / "chat_sessions" / "private.md").write_text("private chat log\n", encoding="utf-8")
    (mit_repo / "Storytron.com").mkdir()
    (mit_repo / "Storytron.com" / "legacy.js").write_text("console.log('legacy');\n", encoding="utf-8")

    # Second repo with NO root LICENSE -> 100% quarantined
    unlic_repo = tmp_path / "unlicensed_fixture"
    unlic_repo.mkdir()
    unlic_text = json.dumps(
        {
            "storyworld_title": "Unlicensed Manuscript",
            "encounters": [{"id": "u1", "text": "Must stay quarantined."}],
        }
    )
    (unlic_repo / "manuscript.json").write_text(unlic_text, encoding="utf-8")

    audit = audit_local_repo_roots(
        {
            "mit_fixture": mit_repo,
            "unlicensed_fixture": unlic_repo,
        }
    )
    assert audit["audit_mode"] == "live_local_repo_scan"
    by_key = {r["repo_key"]: r for r in audit["audited_repositories"]}

    mit_res = by_key["mit_fixture"]
    assert mit_res["root_license_status"] == "MIT"
    expected_elig_tokens = (
        _exact_cl100k_tokens(world_a_text)
        + _exact_cl100k_tokens(metta_text)
        + _exact_cl100k_tokens(row_1)
        + _exact_cl100k_tokens(row_3)
    )
    assert mit_res["eligible"]["tokens"] == expected_elig_tokens
    assert mit_res["eligible"]["files"] == 3
    assert mit_res["eligible"]["records"] == 4
    assert mit_res["eligible"]["distinct_roots"] == 4

    # Duplicate root_id caught across both single JSON and JSONL rows
    dup_bucket = mit_res["quarantined_by_reason"]["duplicate_root_id"]
    assert dup_bucket["records"] == 2
    assert dup_bucket["tokens"] == (
        _exact_cl100k_tokens(world_dup_root_text) + _exact_cl100k_tokens(row_2_dup)
    )

    # Sealed confirm.jsonl recorded as never opened (0 tokens read)
    sealed_bucket = mit_res["quarantined_by_reason"]["sealed_custody_never_opened"]
    assert sealed_bucket["files"] == 1
    assert sealed_bucket["tokens"] == 0

    assert "private_chat_session" in mit_res["quarantined_by_reason"]
    assert "third_party_storytron_and_vendored_deps" in mit_res["quarantined_by_reason"]

    # Missing-license repo contributes 0 eligible tokens and records diagnostic
    unlic_res = by_key["unlicensed_fixture"]
    assert unlic_res["root_license_status"] == "MISSING_ROOT_LICENSE"
    assert unlic_res["eligible"]["tokens"] == 0
    assert unlic_res["quarantined_by_reason"]["missing_root_license"]["tokens"] == (
        _exact_cl100k_tokens(unlic_text)
    )
    assert unlic_res["diagnostic_if_root_license_added"]["admitted_now"] is False

    # Full manifest built from live fixture validates cleanly and leaks zero local paths
    live_manifest = build_corpus_manifest(
        repo_roots={"mit_fixture": mit_repo, "unlicensed_fixture": unlic_repo},
        strict_schema=True,
    )
    assert live_manifest["token_accounting"]["verified_on_disk_eligible_tokens"] == expected_elig_tokens
    assert (
        live_manifest["token_accounting"]["deterministic_generation_expansion_tokens"]
        == 100_000_000 - expected_elig_tokens
    )
    assert find_local_path_leaks(live_manifest) == []


def test_sealed_exclusion_verifier_catches_forbidden_and_passes_fresh_roots() -> None:
    manifest = build_corpus_manifest(strict_schema=True)

    fresh_roots = [
        "sw100m_train_gsw_000001",
        "sw100m_train_metta_000001",
        "sw100m_train_sc_000001",
        "sw100m_train_traj_000001",
        "sw100m_dev_gsw_000001",
    ]
    clean_res = check_sealed_exclusion(fresh_roots, manifest)
    assert clean_res["passed"] is True
    assert clean_res["overlap_count"] == 0
    assert clean_res["collisions"] == []
    assert clean_res["duplicate_root_ids"] == []
    assert clean_res["namespace_violations"] == []

    contaminated = [
        "sw100m_train_gsw_000001",
        "cb21_agonist_root_01",
        "cb22_confirm_world_04",
        "blc17_reserve_07",
        "blc21_quad_root_12",
        "sealed_C01_w00",
        "gtt01_sealed_root_03",
        "sw100m_train_sc_harbor_confirm_sat_09",
    ]
    bad_res = check_sealed_exclusion(contaminated, manifest)
    assert bad_res["passed"] is False
    assert bad_res["overlap_count"] == 7
    colliding_ids = {c["root_id"] for c in bad_res["collisions"]}
    assert colliding_ids == set(contaminated[1:])

    dup_res = check_sealed_exclusion(
        ["sw100m_train_gsw_000001", "sw100m_train_gsw_000001"], manifest
    )
    assert dup_res["passed"] is False
    assert dup_res["duplicate_root_ids"] == ["sw100m_train_gsw_000001"]


def test_path_scrub_zero_local_paths_in_manifest_and_rejection_of_leaks() -> None:
    manifest = build_corpus_manifest(strict_schema=True)
    serialized = json.dumps(manifest, sort_keys=True)

    forbidden_checks = [
        re.compile(r"[A-Za-z]:\\"),
        re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:/"),
        re.compile("one" + "drive", re.IGNORECASE),
        re.compile("file:" + "///", re.IGNORECASE),
        re.compile(r"(?:/Users/|/home/)"),
    ]
    for pat in forbidden_checks:
        assert pat.search(serialized) is None, f"Unexpected local path pattern match: {pat.pattern}"
    assert find_local_path_leaks(manifest) == []

    # Verify validator catches an injected local path
    leaked = copy.deepcopy(manifest)
    fake_win_path = "C" + ":\\Users\\example\\repo"
    leaked["audited_repositories"][0]["notes"].append(f"leaked {fake_win_path}")
    assert len(find_local_path_leaks(leaked)) >= 1
    with pytest.raises(ValueError, match="Local filesystem path leak"):
        validate_corpus_manifest(leaked)


def test_count_tokens_text_matches_exact_cl100k() -> None:
    sample = "(= (storyworld-step $state $act) (apply-rule $state $act))\n" * 5
    assert count_tokens_text(sample) == _exact_cl100k_tokens(sample)
    assert count_tokens_text("") == 0


def test_cli_main_writes_validated_manifest(tmp_path: Path) -> None:
    repo_dir = tmp_path / "cli_mit_repo"
    repo_dir.mkdir()
    (repo_dir / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    (repo_dir / "world.metta").write_text("(storyworld-root sw100m_disk_cli)\n", encoding="utf-8")

    out_file = tmp_path / "out" / "manifest.json"
    rc = main(["--repo-map", f"cli_mit={repo_dir}", "--output", str(out_file)])
    assert rc == 0
    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    validate_corpus_manifest(loaded)
    assert find_local_path_leaks(loaded) == []
