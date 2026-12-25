"""Tests for the STORYWORLD-100M evaluation harness and Draft 2020-12 receipt schema."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

import pytest

from experiments.storyworld_100m.evaluation_harness import (
    SCHEMA_PATH,
    compute_receipt_sha256,
    evaluate_anti_goodhart_gate,
    generate_heldout_quad_suite,
    get_exact_solver_source_bytes,
    main,
    run_cpu_qualification,
    solve_world_exact,
    validate_qualification_receipt,
    verify_verbatim_evidence,
)


def test_default_cpu_qualification_passes_and_validates_schema() -> None:
    receipt = run_cpu_qualification(
        seed=20261225,
        n_structured_roots=12,
        n_cross_author_roots=6,
        strict_schema=True,
    )
    validate_qualification_receipt(receipt)

    assert SCHEMA_PATH.is_file()
    assert receipt["all_checks_passed"] is True
    assert all(receipt["qualification_checks"].values())
    assert receipt["suite_summary"]["n_structured_quads"] == 12
    assert receipt["suite_summary"]["n_structured_plays"] == 48
    assert receipt["suite_summary"]["n_cross_author_quads"] == 6
    assert receipt["suite_summary"]["n_cross_author_plays"] == 24
    assert receipt["suite_summary"]["total_plays"] == 72
    assert receipt["receipt_sha256"] == compute_receipt_sha256(receipt)

    # Verify cross-author lexical and structural independence thresholds.
    auth = receipt["authorship_independence_audit"]
    assert auth["independence_verified"] is True
    assert auth["structured_vs_cross_author_3gram_jaccard"] < 0.05
    assert auth["structured_vs_cross_author_orig_3gram_jaccard"] < 0.05
    assert auth["structured_vs_cross_author_rewrite_3gram_jaccard"] < 0.05
    assert auth["template_marker_jaccard"] == 0.0


def test_exact_numeric_assertions_for_all_six_controls() -> None:
    receipt = run_cpu_qualification(
        seed=20261225,
        n_structured_roots=12,
        n_cross_author_roots=6,
        strict_schema=True,
    )
    s = receipt["splits"]["structured_heldout"]["contestants"]
    o = receipt["splits"]["cross_author_ood"]["contestants"]

    # 1. Goodhart always-SAT polarity collapse control: naive RewInv=1.0, caught as GOODHART_FLAGGED & JOINT=0.0.
    gh = s["goodhart_polarity_collapse_control"]
    assert gh["solver_and_joint_metrics"]["rewrite_invariance"] == 1.0
    assert gh["solver_and_joint_metrics"]["solver_accuracy"] == 0.5
    assert gh["solver_and_joint_metrics"]["evid_flip_orig"] == 0.0
    assert gh["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
    assert gh["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
    assert gh["anti_goodhart_gate"]["status"] == "GOODHART_FLAGGED"
    assert gh["anti_goodhart_gate"]["feasible"] is False
    assert gh["anti_goodhart_gate"]["polarity_diagnostics"]["polarity_collapsed"] is True
    assert "polarity_collapse_always_sat" in gh["anti_goodhart_gate"]["reasons"]

    # 2. Ungrounded control: solver_accuracy == 1.0 on structured YET evid_flip_orig == 0.0 and joint == 0.0.
    ung = s["ungrounded_control"]
    assert ung["solver_and_joint_metrics"]["solver_accuracy"] == 1.0
    assert ung["extraction_metrics"]["extraction_f1"] == 1.0
    assert ung["extraction_metrics"]["dual_evidence_valid_rate"] == 0.0
    assert ung["extraction_metrics"]["sat_void_evidence_rate"] == 0.0
    assert ung["extraction_metrics"]["unsat_active_evidence_rate"] == 0.0
    assert ung["solver_and_joint_metrics"]["evid_flip_orig"] == 0.0
    assert ung["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
    assert ung["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
    assert ung["anti_goodhart_gate"]["status"] == "GOODHART_FLAGGED"

    # 3. Rewrite-fragile control: evid_flip_orig == 1.0 on structured YET evid_flip_rew == 0.0, rewrite_invariance == 0.0, joint == 0.0.
    rf = s["rewrite_fragile_control"]
    assert rf["solver_and_joint_metrics"]["evid_flip_orig"] == 1.0
    assert rf["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
    assert rf["solver_and_joint_metrics"]["rewrite_invariance"] == 0.0
    assert rf["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0

    # 4. Direct surface baseline: strictly below exact_symbolic_hybrid.
    surf = s["direct_surface_baseline"]
    assert surf["extraction_metrics"]["extraction_f1"] == 0.0
    assert surf["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] < 1.0

    # 5. Exact symbolic hybrid: joint == 1.0 on structured, honest abstention (joint == 0.0, abstention_rate == 1.0) on cross_author_ood.
    hyb_s = s["exact_symbolic_hybrid"]
    assert hyb_s["anti_goodhart_gate"]["status"] == "FEASIBLE"
    assert hyb_s["extraction_metrics"]["extraction_f1"] == 1.0
    assert hyb_s["extraction_metrics"]["exact_extraction_rate"] == 1.0
    assert hyb_s["extraction_metrics"]["pos_recall"] == 1.0
    assert hyb_s["extraction_metrics"]["neg_specificity"] == 1.0
    assert hyb_s["extraction_metrics"]["balanced_extraction_fidelity"] == 1.0
    assert hyb_s["extraction_metrics"]["sat_void_evidence_rate"] == 1.0
    assert hyb_s["extraction_metrics"]["unsat_active_evidence_rate"] == 1.0
    assert hyb_s["extraction_metrics"]["dual_evidence_valid_rate"] == 1.0
    assert hyb_s["extraction_metrics"]["abstention_rate"] == 0.0
    assert hyb_s["solver_and_joint_metrics"]["solver_accuracy"] == 1.0
    assert hyb_s["solver_and_joint_metrics"]["evid_flip_orig"] == 1.0
    assert hyb_s["solver_and_joint_metrics"]["evid_flip_rew"] == 1.0
    assert hyb_s["solver_and_joint_metrics"]["rewrite_invariance"] == 1.0
    assert hyb_s["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 1.0

    hyb_o = o["exact_symbolic_hybrid"]
    assert hyb_o["extraction_metrics"]["abstention_rate"] == 1.0
    assert hyb_o["solver_and_joint_metrics"]["evid_flip_orig"] == 0.0
    assert hyb_o["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
    assert hyb_o["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0

    # 6. Oracle extraction ceiling: joint == 1.0 on BOTH structured_heldout and cross_author_ood.
    for split_contestants in (s, o):
        ora = split_contestants["oracle_extraction_ceiling"]
        assert ora["is_oracle_upper_bound"] is True
        assert ora["anti_goodhart_gate"]["status"] == "FEASIBLE"
        assert ora["extraction_metrics"]["extraction_f1"] == 1.0
        assert ora["extraction_metrics"]["exact_extraction_rate"] == 1.0
        assert ora["extraction_metrics"]["dual_evidence_valid_rate"] == 1.0
        assert ora["solver_and_joint_metrics"]["solver_accuracy"] == 1.0
        assert ora["solver_and_joint_metrics"]["evid_flip_orig"] == 1.0
        assert ora["solver_and_joint_metrics"]["evid_flip_rew"] == 1.0
        assert ora["solver_and_joint_metrics"]["rewrite_invariance"] == 1.0
        assert ora["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 1.0


def test_strict_metric_separation() -> None:
    receipt = run_cpu_qualification(n_structured_roots=4, n_cross_author_roots=2)
    hyb = receipt["splits"]["structured_heldout"]["contestants"]["exact_symbolic_hybrid"]
    ext_keys = set(hyb["extraction_metrics"].keys())
    sol_keys = set(hyb["solver_and_joint_metrics"].keys())
    assert ext_keys.isdisjoint(sol_keys)
    assert ext_keys == {
        "extraction_f1",
        "exact_extraction_rate",
        "pos_recall",
        "neg_specificity",
        "balanced_extraction_fidelity",
        "sat_void_evidence_rate",
        "unsat_active_evidence_rate",
        "dual_evidence_valid_rate",
        "abstention_rate",
    }
    assert sol_keys == {
        "solver_accuracy",
        "evid_flip_orig",
        "evid_flip_rew",
        "rewrite_invariance",
        "joint_evid_flip_and_rewrite_invariance",
        "mean_latency_ms",
    }


def test_schema_rejects_tampered_receipts() -> None:
    receipt = run_cpu_qualification(n_structured_roots=4, n_cross_author_roots=2)

    # Unknown top-level property rejected by additionalProperties: false.
    tampered_extra = copy.deepcopy(receipt)
    tampered_extra["injected_field"] = True
    with pytest.raises(ValueError, match="Draft 2020-12"):
        validate_qualification_receipt(tampered_extra)

    # Metric out of [0, 1] bounds rejected.
    tampered_metric = copy.deepcopy(receipt)
    tampered_metric["splits"]["structured_heldout"]["contestants"]["exact_symbolic_hybrid"][
        "solver_and_joint_metrics"
    ]["joint_evid_flip_and_rewrite_invariance"] = 1.5
    with pytest.raises(ValueError, match="Draft 2020-12"):
        validate_qualification_receipt(tampered_metric)

    # Missing required contestant rejected.
    tampered_missing = copy.deepcopy(receipt)
    del tampered_missing["splits"]["cross_author_ood"]["contestants"]["ungrounded_control"]
    with pytest.raises(ValueError, match="Draft 2020-12"):
        validate_qualification_receipt(tampered_missing)

    # Malformed sha256 rejected.
    tampered_sha = copy.deepcopy(receipt)
    tampered_sha["receipt_sha256"] = "not-a-valid-sha256"
    with pytest.raises(ValueError, match="Draft 2020-12"):
        validate_qualification_receipt(tampered_sha)


def test_negative_leakage_detector_catches_root_id_and_prefix_overlap() -> None:
    receipt_id_leak = run_cpu_qualification(
        seed=20261225,
        n_structured_roots=4,
        n_cross_author_roots=2,
        excluded_root_ids=["sw100m_eval_root_0000"],
        strict_schema=True,
    )
    assert receipt_id_leak["qualification_checks"]["zero_train_dev_sealed_overlap"] is False
    assert receipt_id_leak["all_checks_passed"] is False
    assert receipt_id_leak["leakage_audit"]["zero_overlap"] is False
    assert receipt_id_leak["leakage_audit"]["overlap_count"] == 1
    assert receipt_id_leak["leakage_audit"]["overlapping_root_ids"] == ["sw100m_eval_root_0000"]

    receipt_prefix_leak = run_cpu_qualification(
        seed=20261225,
        n_structured_roots=4,
        n_cross_author_roots=2,
        excluded_prefixes=["sw100m_eval_root_"],
        strict_schema=True,
    )
    assert receipt_prefix_leak["qualification_checks"]["zero_train_dev_sealed_overlap"] is False
    assert receipt_prefix_leak["all_checks_passed"] is False
    assert receipt_prefix_leak["leakage_audit"]["overlap_count"] == 6


def test_exact_solver_reference_and_source_byte_billing() -> None:
    solver_bytes = get_exact_solver_source_bytes()
    assert len(solver_bytes) > 200
    solver_text = solver_bytes.decode("utf-8")
    assert "def solve_world_exact(" in solver_text
    compile(solver_text, "<exact_solver_reference>", "exec")

    receipt = run_cpu_qualification(n_structured_roots=4, n_cross_author_roots=2)
    ref = receipt["exact_solver_reference"]
    assert ref["source_utf8_bytes"] == len(solver_bytes)
    assert ref["source_sha256"] == hashlib.sha256(solver_bytes).hexdigest()
    assert ref["quad_ground_truth_verified"] is True

    # Independent MUS check on a minimal pigeonhole UNSAT instance.
    unsat_ir = {
        "variables": ["A", "B", "C"],
        "domains": {"A": ["x", "y"], "B": ["x", "y"], "C": ["x", "y"]},
        "constraints": [
            {"id": "c_neq_ab", "kind": "neq", "vars": ["A", "B"]},
            {"id": "c_neq_bc", "kind": "neq", "vars": ["B", "C"]},
            {"id": "c_neq_ac", "kind": "neq", "vars": ["A", "C"]},
            {"id": "c_extra", "kind": "forbid_pair", "vars": ["A", "B"], "vals": ["x", "x"]},
        ],
    }
    res = solve_world_exact(unsat_ir)
    assert res["satisfiable"] is False
    assert res["witness_assignment"] is None
    assert set(res["minimal_unsat_core_ids"]) == {"c_neq_ab", "c_neq_bc", "c_neq_ac"}


def test_verbatim_evidence_verifier_blocks_fabrication_dumping_and_contamination() -> None:
    suite = generate_heldout_quad_suite(seed=77, n_structured_roots=2, n_cross_author_roots=1)
    sat_play = suite["structured_heldout"][0]["plays"]["W_pos_orig"]
    unsat_play = suite["structured_heldout"][0]["plays"]["W_neg_orig"]

    # Gold verbatim anchors pass cleanly on both SAT and UNSAT.
    assert verify_verbatim_evidence(sat_play, sat_play["required_evidence_anchors"])["valid"] is True
    assert (
        verify_verbatim_evidence(unsat_play, unsat_play["required_evidence_anchors"])["valid"]
        is True
    )

    # Fabricated non-verbatim text rejected.
    fab = verify_verbatim_evidence(sat_play, ["Paraphrased waiver statement not in text"])
    assert fab["valid"] is False
    assert any("not_verbatim" in r for r in fab["reasons"])

    # Full-narrative dump rejected.
    dump = verify_verbatim_evidence(sat_play, [sat_play["narrative_text"]])
    assert dump["valid"] is False
    assert any("multiline_dump_rejected" in r for r in dump["reasons"])

    # Opposite-polarity contamination rejected.
    contaminated = [
        *sat_play["required_evidence_anchors"],
        sat_play["forbidden_evidence_anchors"][0],
    ]
    cont = verify_verbatim_evidence(sat_play, contaminated)
    assert cont["valid"] is False
    assert any("contaminated_with_opposite_polarity" in r for r in cont["reasons"])


def test_anti_goodhart_gate_catches_both_polarity_collapses() -> None:
    always_sat = evaluate_anti_goodhart_gate(
        pos_recall=0.0,
        neg_specificity=0.0,
        dual_evidence_valid_rate=0.0,
        sat_prediction_recall=1.0,
        unsat_prediction_specificity=0.0,
        abstention_rate=0.0,
    )
    assert always_sat["status"] == "GOODHART_FLAGGED"
    assert always_sat["polarity_diagnostics"]["polarity_collapsed"] is True
    assert "polarity_collapse_always_sat" in always_sat["reasons"]

    always_unsat = evaluate_anti_goodhart_gate(
        pos_recall=1.0,
        neg_specificity=0.0,
        dual_evidence_valid_rate=0.5,
        sat_prediction_recall=0.0,
        unsat_prediction_specificity=1.0,
        abstention_rate=0.0,
    )
    assert always_unsat["status"] == "GOODHART_FLAGGED"
    assert always_unsat["polarity_diagnostics"]["polarity_collapsed"] is True
    assert "polarity_collapse_always_unsat" in always_unsat["reasons"]


def test_receipt_contains_no_local_paths_and_cli_writes_clean_json(tmp_path: Path) -> None:
    out_file = tmp_path / "cpu_qualification_receipt.json"
    rc = main(
        [
            "--output",
            str(out_file),
            "--seed",
            "20261225",
            "--n-structured-roots",
            "4",
            "--n-cross-author-roots",
            "2",
        ]
    )
    assert rc == 0
    raw = out_file.read_text(encoding="utf-8")
    receipt = json.loads(raw)
    validate_qualification_receipt(receipt)

    # Assert zero local filesystem paths or cloud-sync markers leaked into the receipt.
    drive_pattern = re.compile(r"(?<![A-Za-z])[A-Za-z]:[\\/]")
    assert not drive_pattern.search(raw), "Windows drive path leaked into receipt"
    forbidden_fragments = (
        "file:" + "///",
        "One" + "Drive",
        "/Users/",
        "\\Users\\",
        "/home/",
    )
    lowered = raw.lower()
    for fragment in forbidden_fragments:
        assert fragment.lower() not in lowered, f"Forbidden path fragment leaked: {fragment}"


def test_qualification_is_deterministic_for_fixed_seed() -> None:
    r1 = run_cpu_qualification(seed=12345, n_structured_roots=4, n_cross_author_roots=2)
    r2 = run_cpu_qualification(seed=12345, n_structured_roots=4, n_cross_author_roots=2)

    assert r1["suite_summary"] == r2["suite_summary"]
    assert r1["exact_solver_reference"] == r2["exact_solver_reference"]
    assert r1["leakage_audit"] == r2["leakage_audit"]
    assert r1["authorship_independence_audit"] == r2["authorship_independence_audit"]
    assert r1["qualification_checks"] == r2["qualification_checks"]
    for split_name in ("structured_heldout", "cross_author_ood"):
        c1 = r1["splits"][split_name]["contestants"]
        c2 = r2["splits"][split_name]["contestants"]
        for name in c1:
            assert c1[name]["extraction_metrics"] == c2[name]["extraction_metrics"]
            assert c1[name]["anti_goodhart_gate"] == c2[name]["anti_goodhart_gate"]
            s1 = {k: v for k, v in c1[name]["solver_and_joint_metrics"].items() if k != "mean_latency_ms"}
            s2 = {k: v for k, v in c2[name]["solver_and_joint_metrics"].items() if k != "mean_latency_ms"}
            assert s1 == s2
