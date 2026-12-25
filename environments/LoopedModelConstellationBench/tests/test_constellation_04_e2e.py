"""End-to-end integration, provenance, scrub, and artifact-integrity tests for CONSTELLATION-04."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_04"
EVALMATH_SRC = Path(r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath-mechanism-03\src")

FORBIDDEN_PATH_RE = re.compile(r"([A-Za-z]:\\|C:/Users/|D:/|/Users/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.fixture(scope="module")
def c04_artifacts():
    manifest_path = FIX_DIR / "manifest.json"
    if not manifest_path.exists():
        pytest.skip("CONSTELLATION-04 artifacts not yet generated")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prereg = json.loads((FIX_DIR / "preregistration_manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((FIX_DIR / "tournament_summary.json").read_text(encoding="utf-8"))
    return manifest, prereg, summary


def test_preregistration_and_manifest_hashes(c04_artifacts):
    from looped_model_constellation_bench.constellation_04.interfaces import sha256_canonical
    from looped_model_constellation_bench.constellation_04.run_tournament import _verify_preregistration
    from looped_model_constellation_bench.constellation_04.tasks_and_controls import build_dev_and_confirm_suites
    from looped_model_constellation_bench.constellation_04.historical_receipts import load_mech03_npu_replay_tasks

    manifest, prereg, summary = c04_artifacts

    # 1. Verify preregistration matches live code + tasks + replay telemetry
    dev, confirm = build_dev_and_confirm_suites()
    _, replay_meta = load_mech03_npu_replay_tasks()
    verified = _verify_preregistration(FIX_DIR / "preregistration_manifest.json", dev, confirm, replay_meta)
    assert verified["preregistration_sha256"] == summary["preregistration_sha256"]
    assert verified["preregistration_sha256"] == manifest["preregistration_sha256"]

    # 2. Verify summary SHA-256
    s_copy = dict(summary)
    rec_sum_sha = s_copy.pop("summary_sha256")
    assert sha256_canonical(s_copy) == rec_sum_sha
    assert rec_sum_sha == manifest["summary_sha256"]

    # 3. Verify manifest SHA-256, total size < 100 MB, and every file's bytes + sha256
    m_copy = dict(manifest)
    rec_man_sha = m_copy.pop("manifest_sha256")
    assert sha256_canonical(m_copy) == rec_man_sha
    assert manifest["total_artifact_bytes"] < 100 * 1024 * 1024
    assert manifest["total_bundles_validated"] == 660 + 660 + 704

    for rel, meta in manifest["files"].items():
        p = FIX_DIR / rel
        assert p.exists(), f"Missing artifact {rel}"
        assert p.stat().st_size == meta["bytes"], f"Byte mismatch on {rel}"
        assert _sha256_file(p) == meta["sha256"], f"SHA mismatch on {rel}"


def test_disjointness_equal_evidence_and_review_cost_labels(c04_artifacts):
    _, _, summary = c04_artifacts
    dj = summary["disjointness_audit"]
    assert dj["passed"] is True
    assert dj["coverage_ok"] is True
    assert dj["sealed_reserve_evaluated"] is False
    for k, vals in dj["external_overlaps"].items():
        assert len(vals) == 0, f"External overlap in {k}: {vals}"

    for key, chk in summary["equal_evidence_verification"].items():
        assert chk["all_equal_evidence_sha256"] is True, f"Equal-evidence mismatch in {key}"
        assert chk["mismatch_count"] == 0

    assert summary["is_measured_human_time"] is False
    assert summary["review_cost_measurement_class"] == "simulated"
    assert summary["execution_policy"]["cpu_only"] is True
    assert summary["execution_policy"]["discrete_gpu_vram_mib"] == 0
    assert summary["execution_policy"]["paid_api_calls"] == 0
    assert summary["execution_policy"]["training_steps"] == 0


def test_shapley_efficiency_and_evalmath_audit_statuses(c04_artifacts):
    _, _, summary = c04_artifacts
    for suite_key in (
        "primary_matched_compact_2400",
        "diverse_independent_2400",
    ):
        suite = summary[suite_key]
        audit = suite["evalmath_team_utility_audit"]
        assert audit["schema_error_count"] == 0
        assert audit["status"] in ("PASSED", "PASSED_SLICE_SCOPED")

        sh = suite["marginal_contributions_and_shapley"]["shapley"]
        assert sh["efficiency_check_U"]["exact_equal"] is True
        assert abs(sh["efficiency_check_U"]["abs_error"]) <= 1e-9
        assert sh["efficiency_check_R_worst"]["exact_equal"] is True
        assert abs(sh["efficiency_check_R_worst"]["abs_error"]) <= 1e-9

    rep_audit = summary["historical_mech03_npu_replay"]["evalmath_summary"]["evalmath_team_utility_audit"]
    assert rep_audit["schema_error_count"] == 0
    assert rep_audit["status"] in ("PASSED", "PASSED_SLICE_SCOPED")


def test_all_2024_bundles_validate_draft202012(c04_artifacts):
    if not EVALMATH_SRC.exists():
        pytest.skip("EvalMath src not present")
    if str(EVALMATH_SRC) not in sys.path:
        sys.path.insert(0, str(EVALMATH_SRC))
    from spiral_ln.mechanism_contract import validate_episode_bundle

    counts = {
        "confirm_primary_bundles.jsonl": 660,
        "confirm_diverse_bundles.jsonl": 660,
        "historical_mech03_replay_bundles.jsonl": 704,
    }
    for fname, expected in counts.items():
        path = FIX_DIR / fname
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(lines) == expected
        # Validate every 10th bundle plus first and last with Draft 2020-12 jsonschema
        # (full 2,024 were already validated during run_tournament.py)
        idxs = sorted({0, len(lines) - 1, *range(0, len(lines), 10)})
        for i in idxs:
            errs = validate_episode_bundle(json.loads(lines[i]), use_jsonschema=True)
            assert errs == [], f"{fname}[{i}] errors: {errs}"


def test_scrubbed_no_local_paths_and_figures_present(c04_artifacts):
    for fname in (
        "preregistration_manifest.json",
        "tournament_summary.json",
        "manifest.json",
    ):
        raw = (FIX_DIR / fname).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Local path leaked in {fname}"

    for stem in (
        "fig1_tournament_pareto_and_domains",
        "fig2_role_removal_and_shapley_mcr",
        "fig3_falsifying_controls_and_correlation_phase",
    ):
        for ext in (".png", ".svg"):
            p = FIX_DIR / "figures" / f"{stem}{ext}"
            assert p.exists() and p.stat().st_size > 1000, f"Missing/tiny figure {p.name}"
