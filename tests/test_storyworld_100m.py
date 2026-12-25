"""End-to-end PI integration tests for STORYWORLD-100M.

Enforces Draft 2020-12 JSON Schema validation (never bypassed), verifies
SHA-256 ledger integrity, corpus zero-inflation & sealed-reserve custody,
architecture parameter/FLOP/memory & matrix separation, CPU anti-Goodhart
qualification traps, and zero local-path/secret scrub leaks across all
added study files.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema

from experiments.storyworld_100m import TARGET_TOKENS
from experiments.storyworld_100m.architecture_tournament import (
    SCHEMA_PATH as TOURNAMENT_SCHEMA_PATH,
)
from experiments.storyworld_100m.architecture_tournament import (
    validate_tournament_manifest,
)
from experiments.storyworld_100m.corpus_audit import (
    SCHEMA_PATH as CORPUS_SCHEMA_PATH,
)
from experiments.storyworld_100m.corpus_audit import (
    validate_corpus_manifest,
)
from experiments.storyworld_100m.evaluation_harness import (
    SCHEMA_PATH as QUALIFICATION_SCHEMA_PATH,
)
from experiments.storyworld_100m.evaluation_harness import (
    validate_qualification_receipt,
)
from experiments.storyworld_100m.run_storyworld_100m import (
    MANIFESTS_DIR,
    REPORT_PATH,
    STUDY_DIR,
    compute_eval_solver_zstd19_billing,
    run_all,
    scan_paths_for_scrub_violations,
    scan_text_for_scrub_violations,
    sha256_file,
    verify_cross_module_custody,
)

REPO_ROOT = STUDY_DIR.parent.parent


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _strict_draft202012_validate(instance: dict[str, Any], schema_path: Path) -> None:
    schema = _load_json(schema_path)
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(instance)


def test_committed_manifests_pass_draft202012_schemas() -> None:
    corpus_manifest = _load_json(MANIFESTS_DIR / "corpus_manifest_100m.json")
    tournament_manifest = _load_json(MANIFESTS_DIR / "tournament_run_manifest.json")
    qual_receipt = _load_json(MANIFESTS_DIR / "cpu_qualification_receipt.json")

    _strict_draft202012_validate(corpus_manifest, CORPUS_SCHEMA_PATH)
    _strict_draft202012_validate(tournament_manifest, TOURNAMENT_SCHEMA_PATH)
    _strict_draft202012_validate(qual_receipt, QUALIFICATION_SCHEMA_PATH)

    validate_corpus_manifest(corpus_manifest)
    validate_tournament_manifest(tournament_manifest)
    validate_qualification_receipt(qual_receipt)


def test_sha256sums_ledger_matches_committed_artifacts() -> None:
    sums_path = MANIFESTS_DIR / "SHA256SUMS.json"
    assert sums_path.exists()
    sums = _load_json(sums_path)
    assert sums["schema_version"] == "storyworld_100m.sha256sums.v1"
    assert sums["cross_module_custody_audit"]["all_passed"] is True
    assert sums["eval_solver_zstd19_billing"] == compute_eval_solver_zstd19_billing()

    for rel_posix, entry in sums["files"].items():
        target = STUDY_DIR / rel_posix
        assert target.exists(), f"Missing tracked artifact: {rel_posix}"
        assert target.stat().st_size == entry["bytes"]
        assert sha256_file(target) == entry["sha256"]


def test_honest_corpus_accounting_and_sealed_custody() -> None:
    cm = _load_json(MANIFESTS_DIR / "corpus_manifest_100m.json")
    acct = cm["token_accounting"]

    assert cm["target_tokens"] == TARGET_TOKENS == 100_000_000
    assert acct["verified_on_disk_eligible_tokens"] == 692_614
    assert acct["deterministic_generation_expansion_tokens"] == 99_307_386
    assert (
        acct["verified_on_disk_eligible_tokens"]
        + acct["deterministic_generation_expansion_tokens"]
        == TARGET_TOKENS
    )
    assert acct["quarantined_excluded_tokens"] > 200_000_000

    for repo in cm["audited_repositories"]:
        if repo["root_license_status"] != "MIT":
            assert repo["eligible"]["tokens"] == 0

    blc17 = cm["sealed_exclusion_custody"]["blc17_72_world_reserve"]
    assert blc17["n_worlds"] == 72
    assert blc17["evaluated"] is False
    assert blc17["opened"] is False
    assert cm["sealed_exclusion_custody"]["overlap_count"] == 0


def test_tournament_parameter_matching_matrix_separation_and_governance() -> None:
    tm = _load_json(MANIFESTS_DIR / "tournament_run_manifest.json")

    assert tm["measurement_class"] == "estimated"
    assert tm["execution_status"] == "PREREGISTERED_PENDING_APPROVAL"
    assert tm["parameter_matching_audit"]["within_tolerance"] is True
    assert tm["parameter_matching_audit"]["max_observed_non_embedding_delta_pct"] <= 0.5
    assert len(tm["arms"]) == 5

    matrices = tm["experimental_matrices"]
    iso_tok = matrices["iso_token_100m_matrix"]["per_arm_runs"]
    iso_flop = {
        r["arm_id"]: r for r in matrices["iso_flop_compute_matched_matrix"]["per_arm_runs"]
    }
    for run in iso_tok:
        assert run["train_tokens"] == TARGET_TOKENS
        assert run["measurement_class"] == "estimated"
        assert run["execution_status"] == "PREREGISTERED_PENDING_APPROVAL"

    assert iso_flop["plain_compact_student"]["raw_iso_flop_tokens"] == TARGET_TOKENS
    assert iso_flop["cgrt_student"]["raw_iso_flop_tokens"] < TARGET_TOKENS
    assert iso_flop["rlt_student"]["raw_iso_flop_tokens"] < TARGET_TOKENS
    assert iso_flop["ldt_student"]["raw_iso_flop_tokens"] < TARGET_TOKENS

    sym_arm = next(a for a in tm["arms"] if a["arm_id"] == "symbolic_hybrid_control")
    bill = sym_arm["symbolic_solver_billing"]
    assert 0 < bill["zstd_level19_compressed_bytes"] < bill["raw_code_bytes"]
    assert bill["zstd_level"] == 19


def test_cross_module_custody_and_cpu_qualification_traps() -> None:
    cm = _load_json(MANIFESTS_DIR / "corpus_manifest_100m.json")
    qr = _load_json(MANIFESTS_DIR / "cpu_qualification_receipt.json")

    custody = verify_cross_module_custody(cm, qr)
    assert custody["all_passed"] is True
    assert custody["eval_sealed_overlap_count"] == 0
    assert custody["eval_rejected_from_train_namespace"] is True

    assert qr["all_checks_passed"] is True
    assert all(qr["qualification_checks"].values())
    assert qr["authorship_independence_audit"]["structured_vs_cross_author_3gram_jaccard"] < 0.05
    assert qr["authorship_independence_audit"]["template_marker_jaccard"] == 0.0

    struct = qr["splits"]["structured_heldout"]["contestants"]
    ood = qr["splits"]["cross_author_ood"]["contestants"]

    assert struct["goodhart_polarity_collapse_control"]["anti_goodhart_gate"]["goodhart_flagged"]
    assert (
        struct["goodhart_polarity_collapse_control"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 0.0
    )
    assert struct["ungrounded_control"]["solver_and_joint_metrics"]["solver_accuracy"] == 1.0
    assert (
        struct["ungrounded_control"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 0.0
    )
    assert struct["rewrite_fragile_control"]["solver_and_joint_metrics"]["evid_flip_orig"] == 1.0
    assert struct["rewrite_fragile_control"]["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
    assert (
        struct["rewrite_fragile_control"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 0.0
    )
    assert (
        struct["exact_symbolic_hybrid"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 1.0
    )
    assert ood["exact_symbolic_hybrid"]["extraction_metrics"]["abstention_rate"] == 1.0
    assert (
        ood["exact_symbolic_hybrid"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 0.0
    )
    assert (
        ood["oracle_extraction_ceiling"]["solver_and_joint_metrics"][
            "joint_evid_flip_and_rewrite_invariance"
        ]
        == 1.0
    )


def test_run_all_end_to_end_in_tmp_path(tmp_path: Path) -> None:
    out_dir = tmp_path / "manifests"
    rep_path = tmp_path / "REPORT.md"
    summary = run_all(
        output_dir=out_dir,
        report_path=rep_path,
        seed=20261225,
        n_structured_roots=4,
        n_cross_author_roots=2,
    )
    assert summary["scrub_violations"] == 0
    assert summary["custody_audit"]["all_passed"] is True
    assert (out_dir / "corpus_manifest_100m.json").exists()
    assert (out_dir / "tournament_run_manifest.json").exists()
    assert (out_dir / "cpu_qualification_receipt.json").exists()
    assert (out_dir / "SHA256SUMS.json").exists()
    assert rep_path.exists()


def test_scrub_scanner_catches_synthetic_leaks_and_repo_additions_are_clean() -> None:
    synthetic_leak = "bad_path=" + "C" + ":\\" + "Us" + "ers\\" + "alice\\" + "One" + "Drive"
    hits = scan_text_for_scrub_violations(synthetic_leak, label="synthetic")
    assert len(hits) >= 3

    study_files = [
        p
        for p in STUDY_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".py", ".json", ".md"} and "__pycache__" not in p.parts
    ]
    all_targets = [*study_files, Path(__file__).resolve()]
    violations = scan_paths_for_scrub_violations(all_targets, REPO_ROOT)
    assert violations == [], f"Scrub violations found: {violations}"

    total_bytes = sum(p.stat().st_size for p in study_files) + Path(__file__).resolve().stat().st_size
    assert total_bytes <= 100 * 1024 * 1024
    assert REPORT_PATH.exists()
