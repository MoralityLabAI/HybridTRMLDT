"""Unit & artifact verification tests for CONSTELLATION-11 prospective 5/5 certification."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_11"
FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt)", re.IGNORECASE)


def test_c11_cohort_zero_overlaps_across_8_cohorts():
    mf = json.loads((FIX_DIR / "c11_cohort_manifest.json").read_text(encoding="utf-8"))
    assert mf["n_main_quads"] == 24 and mf["n_contested_quads"] == 12
    assert mf["cohorts_pooled"] is False and mf["sealed_reserve_evaluated"] is False
    assert all(v == 0 for v in mf["csp_overlaps"].values())
    assert all(v == 0 for v in mf["passage_overlaps"].values())
    assert mf["checked_prior_csp_counts"]["blc17_sealed"] == 72
    assert mf["checked_prior_csp_counts"]["c09"] == 56


def test_c11_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c11_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C11 live NPU run not yet complete")
    from looped_model_constellation_bench.constellation_11.run_c11_certification_npu import _sha256_canonical, evaluate_from_telemetry
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    sha = mf.pop("manifest_sha256")
    assert _sha256_canonical(mf) == sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"]
    for fn in ("c11_cohort_manifest.json", "preregistration_manifest.json", "c11_summary.json", "c11_npu_hw_receipt.json", "c11_manifest.json"):
        assert FORBIDDEN_PATH_RE.search((FIX_DIR / fn).read_text(encoding="utf-8")) is None
    summ = json.loads((FIX_DIR / "c11_summary.json").read_text(encoding="utf-8"))
    assert summ["blc17_sealed_reserve_evaluated"] is False and summ["is_measured_human_time"] is False
    assert evaluate_from_telemetry(FIX_DIR)["summary_sha256"] == summ["summary_sha256"]
