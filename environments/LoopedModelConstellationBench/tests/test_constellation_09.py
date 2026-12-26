"""Unit & artifact verification tests for CONSTELLATION-09 (cohorts, relevance gate, deadlock detector, 5-benchmark evaluator)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_09"
FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_c09_cohort_zero_overlaps_and_unpooled():
    mf_p = FIX_DIR / "c09_cohort_manifest.json"
    assert mf_p.is_file()
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    assert mf["sealed_reserve_evaluated"] is False
    assert mf["cohorts_pooled"] is False
    assert mf["n_main_quads"] == 24 and mf["n_main_plays"] == 96
    assert mf["n_contested_quads"] == 4 and mf["n_contested_plays"] == 16
    assert all(v == 0 for v in mf["csp_overlaps"].values())
    assert all(v == 0 for v in mf["passage_overlaps"].values())
    assert mf["checked_prior_csp_counts"]["blc17_sealed"] == 72


def test_span_query_relevance_gate_catches_wrong_pact_and_deadlocks():
    from looped_model_constellation_bench.constellation_07.span_id_verifier import (
        index_passage_spans,
        verify_span_id_citation,
    )
    from looped_model_constellation_bench.constellation_09.span_query_relevance_gate import (
        audit_cited_span_sufficiency,
        detect_contested_authority,
    )

    passage = (
        "Nested Protocol Pacts (Subject to Later-Act Countermand):\n"
        "  * Pact #12 (Act I): Selecting variant (A) at Tableau II triggers the 'Silver Concord' protocol.\n"
        "  * Pact #11 (Act I): Selecting variant (B) at Tableau II triggers the 'Marble Statute' protocol.\n"
        "Protocol Enforcement Appendix:\n"
        "  * Enforcement: Under the 'Silver Concord' protocol, variant (A) at Tableau IV is strictly barred.\n"
        "  * Enforcement: Under the 'Marble Statute' protocol, variant (A) at Tableau III is strictly barred.\n"
        "Later-Act Protocol Countermands:\n"
        "  * Countermand (Act 4): Pact #12 is revoked prior to curtain; the 'Silver Concord' protocol does not fire.\n"
        "  * Affirmation (Act 4): Pact #11 remains in full force; the 'Marble Statute' protocol stays binding."
    )
    query = "Enacting variant (B) at Tableau II strictly bars enacting variant (A) at Tableau III."
    sps = index_passage_spans(passage)

    # Wrong-pact citation (mimics C08 Dory N1_rewrite error: cites Pact #12 + Enforcement #12 + Countermand #12)
    v_bad = verify_span_id_citation(passage, sps, '{"evidence_ids": ["S2", "S5", "S8"], "binding": false}')
    aud_bad = audit_cited_span_sufficiency(passage, query, v_bad)
    assert aud_bad["pact_mismatch_detected"] is True and aud_bad["sufficient"] is False

    # Right-pact citation (Pact #11 + Enforcement #11 + Affirmation #11)
    v_ok = verify_span_id_citation(passage, sps, '{"evidence_ids": ["S3", "S6", "S9"], "binding": true}')
    aud_ok = audit_cited_span_sufficiency(passage, query, v_ok)
    assert aud_ok["pact_mismatch_detected"] is False and aud_ok["sufficient"] is True
    assert aud_ok["proof_quality_score"] > aud_bad["proof_quality_score"]

    # Clean passage is NOT contested
    assert detect_contested_authority(passage)["contested"] is False

    # Simultaneous revoke + affirm on Pact #11 IS contested!
    deadlock = passage + "\n  * Countermand (Act 4, Competing Entry): Pact #11 is simultaneously revoked prior to curtain; competing Act 4 ledger entries deadlock without reconciliation."
    dc = detect_contested_authority(deadlock)
    assert dc["contested"] is True and dc["recommended_status"] == "ABSTAIN"

    # Dual-ledger standing conflict IS contested!
    n2_dl = (
        "Witness Authority Ledger:\n"
        "  * Sworn Authority (sole testimony binds): Lord Corvus.\n"
        "  * Impeached Perjurer (Competing Ledger Entry): Lord Corvus (all claims void; unresolved standing conflict)."
    )
    dc2 = detect_contested_authority(n2_dl)
    assert dc2["contested"] is True and dc2["recommended_status"] == "ABSTAIN"


def test_triad_evaluator_wilson_shapley_and_tristate_gates():
    from looped_model_constellation_bench.constellation_09.triad_evaluator import (
        compute_exact_shapley,
        evaluate_tristate_hard_gates,
        wilson_ci_95,
    )

    # Wilson 95% LB check: 8/8 < 0.70 (M05 fact!), 16/16 > 0.70 (M06 fact!), 22/24 > 0.70
    assert wilson_ci_95(8, 8)["clears_lb_070"] is False
    assert wilson_ci_95(16, 16)["clears_lb_070"] is True
    assert wilson_ci_95(22, 24)["clears_lb_070"] is True

    # Exact Shapley efficiency
    vals = {
        frozenset(): 0.0,
        frozenset({"a"}): 0.2,
        frozenset({"b"}): 0.3,
        frozenset({"a", "b"}): 0.9,
    }
    sh = compute_exact_shapley(vals, ("a", "b"))
    assert sh["efficiency_error"] == 0.0 and abs(sh["shapley"]["a"] - 0.4) < 1e-6 and abs(sh["shapley"]["b"] - 0.5) < 1e-6

    # Non-compensatory hard gate: 1 false veto forces all_hard_gates_pass=False
    bad = evaluate_tristate_hard_gates({
        "unbilled_fallback_plays": 0,
        "false_vetoes_accepted": 1,
        "provenance_coverage_rate": 1.0,
        "void_specificity": 1.0,
        "active_recall": 1.0,
        "quad_joint_wilson95": {"clears_lb_070": True},
    })
    assert bad["all_hard_gates_pass"] is False and bad["gates"]["zero_false_veto_ok"] == "FAIL"


def test_c09_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c09_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C09 live NPU run not yet complete")

    from looped_model_constellation_bench.constellation_09.run_c09_hybrid_triads_npu import (
        _sha256_canonical,
        evaluate_from_telemetry,
    )

    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    rec_sha = mf.pop("manifest_sha256")
    assert _sha256_canonical(mf) == rec_sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and _sha256_file(fp) == meta["sha256"]

    for fn in ("c09_cohort_manifest.json", "preregistration_manifest.json", "c09_summary.json", "c09_npu_hw_receipt.json", "c09_manifest.json"):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Path leak in {fn}"

    summ = json.loads((FIX_DIR / "c09_summary.json").read_text(encoding="utf-8"))
    assert summ["hw_receipt"]["discrete_gpu_vram_mib"] == 0
    assert summ["cohorts_pooled"] is False
    assert summ["composite_leaderboard_present"] is False
    assert summ["is_measured_human_time"] is False
    assert summ["blc17_sealed_reserve_evaluated"] is False
    recomputed = evaluate_from_telemetry(FIX_DIR)
    assert recomputed["summary_sha256"] == summ["summary_sha256"]
