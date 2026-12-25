"""Verification tests for CONSTELLATION-05 (disjointness, calibration, AGONIST-05 bridge, replay & scrub)."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_05"
MECH03_DIR = Path(r"C:\Users\patri\.gemini\antigravity\scratch\EvalMath-mechanism-03\experiments\compactrsi_mechanism_03")
FORBIDDEN_PATH_RE = re.compile(r"([A-Za-z]:\\|C:/Users/|D:/|/Users/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_fresh_quads_disjoint_and_witness_counter_scoped():
    mf = json.loads((FIX_DIR / "c05_fresh_quads_manifest.json").read_text(encoding="utf-8"))
    assert mf["n_independent_quad_roots"] == 16
    assert mf["n_fresh_unseen_plays"] == 64
    assert mf["sealed_reserve_evaluated"] is False
    for k, v in mf["overlap_checks"].items():
        if k.endswith("_overlap"):
            assert v == 0, f"Overlap found: {k}={v}"

    if str(MECH03_DIR) not in sys.path:
        sys.path.insert(0, str(MECH03_DIR))
    import witness_counter as wc

    quads = json.loads((FIX_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    n3_ok = 0
    for q in quads:
        for pl in q["plays"]:
            r = wc.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
            if pl["nested_regime"] == "N3_corroborated_indirect":
                assert r["applicable"] is True and r["provenance_verified"] is True
                assert r["status"] == pl["ground_truth_status"]
                n3_ok += 1
            else:
                assert r["applicable"] is False
    assert n3_ok == 16


def test_prereg_calibration_and_agonist05_bridge_scrubbed():
    from looped_model_constellation_bench.constellation_05.run_npu_qualification import _sha256_canonical

    for fn in (
        "preregistration_manifest.json",
        "c05_fresh_quads_manifest.json",
        "blc22_calibration_rho_matrix.json",
        "agonist05_bard_scope_bridge.json",
    ):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Local path leak in {fn}"

    prereg = json.loads((FIX_DIR / "preregistration_manifest.json").read_text(encoding="utf-8"))
    rec_sha = prereg.pop("preregistration_sha256")
    assert _sha256_canonical(prereg) == rec_sha
    assert prereg["execution_policy"]["discrete_gpu_vram_mib"] == 0
    assert prereg["execution_policy"]["blc17_sealed_reserve_evaluated"] is False

    bridge = json.loads((FIX_DIR / "agonist05_bard_scope_bridge.json").read_text(encoding="utf-8"))
    b_sha = bridge.pop("bridge_sha256")
    assert _sha256_canonical(bridge) == b_sha
    assert bridge["training_launched"] is False
    assert bridge["paid_inference_launched"] is False

    cal = json.loads((FIX_DIR / "blc22_calibration_rho_matrix.json").read_text(encoding="utf-8"))
    assert abs(cal["oracle_complementarity_vs_nanbeige"]["hrm_text_1b"]["med_cal_rho_err"]) < 0.05
    assert cal["oracle_complementarity_vs_nanbeige"]["huginn_0125"]["med_cal_rho_err"] > 0.65


def test_live_npu_outputs_and_deterministic_replay():
    manifest_p = FIX_DIR / "c05_manifest.json"
    if not manifest_p.is_file():
        pytest.skip("Live XDNA2 NPU run not yet finished")

    from looped_model_constellation_bench.constellation_05.run_npu_qualification import (
        _sha256_canonical,
        evaluate_from_telemetry,
    )

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    m_sha = manifest.pop("manifest_sha256")
    assert _sha256_canonical(manifest) == m_sha
    for fn, meta in manifest["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file()
        assert fp.stat().st_size == meta["bytes"]
        assert _sha256_file(fp) == meta["sha256"]

    summary = json.loads((FIX_DIR / "c05_summary.json").read_text(encoding="utf-8"))
    assert FORBIDDEN_PATH_RE.search(json.dumps(summary)) is None
    assert summary["hw_receipt"]["discrete_gpu_vram_mib"] == 0
    assert summary["is_measured_human_time"] is False
    assert summary["hw_receipt"]["n_plays"] == 64

    recomputed = evaluate_from_telemetry(FIX_DIR)
    assert recomputed["summary_sha256"] == summary["summary_sha256"]

    # Confirm raw logit precision preserved (HRM logit_diff values are distinct, not collapsed to 0.9994!)
    telem_rows = [json.loads(l) for l in (FIX_DIR / "c05_npu_telemetry.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    hrm_diffs = {round(r["models"]["hrm_text_1b"]["dps_pivot"]["logit_diff"], 6) for r in telem_rows}
    assert len(hrm_diffs) > 20
