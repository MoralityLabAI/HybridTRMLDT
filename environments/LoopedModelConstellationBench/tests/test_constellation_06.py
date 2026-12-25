"""Unit & artifact verification tests for CONSTELLATION-06 (strict proof-span verifier, scrub, replay)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_06"
FORBIDDEN_PATH_RE = re.compile(r"([A-Za-z]:\\|C:/Users/|D:/|/Users/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_proof_span_verifier_strict_ellipsis_and_self_contradiction():
    from looped_model_constellation_bench.constellation_06.proof_span_verifier import verify_autonomous_proof_span

    passage = (
        "Witness Authority Ledger:\n"
        "  * Sworn Authority: Lord Corvus.\n"
        "  * Repeal Attestation by Lord Corvus: Decree #1 is hereby repealed in full.\n"
        "  * Final clause remains binding tonight."
    )
    # 1. Valid exact verbatim VOID
    r1 = verify_autonomous_proof_span(
        passage,
        '{"binding": false, "verbatim_evidence": "Decree #1 is hereby repealed in full."}',
    )
    assert r1["json_valid"] and r1["strict_verbatim_ok"] and r1["accepted"] and r1["predicted_status"] == "VOID"

    # 2. Self-contradictory ACTIVE citing a repealing span -> rejected!
    r2 = verify_autonomous_proof_span(
        passage,
        '{"binding": true, "verbatim_evidence": "Decree #1 is hereby repealed in full."}',
    )
    assert r2["strict_verbatim_ok"] and r2["self_contradictory_active"] and not r2["accepted"]

    # 3. Ellipsis splice rejected in strict mode, accepted in diagnostic ordered-ellipsis mode
    ell_raw = '{"binding": false, "verbatim_evidence": "Sworn Authority: Lord Corvus...hereby repealed in full."}'
    r3_strict = verify_autonomous_proof_span(passage, ell_raw, allow_ordered_ellipsis=False)
    r3_ell = verify_autonomous_proof_span(passage, ell_raw, allow_ordered_ellipsis=True)
    assert r3_strict["ellipsis_spliced"] and not r3_strict["accepted"] and r3_strict["reject_reason"] == "ellipsis_spliced_disallowed"
    assert r3_ell["ellipsis_ordered_ok"] and r3_ell["accepted"]

    # 4. Malformed JSON -> ABSTAIN
    r4 = verify_autonomous_proof_span(passage, "I think it is binding because reasons.")
    assert not r4["json_valid"] and r4["predicted_status"] == "ABSTAIN" and not r4["accepted"]

    # 5. Fabricated paraphrase not in passage -> rejected
    r5 = verify_autonomous_proof_span(
        passage,
        '{"binding": true, "verbatim_evidence": "The council unanimously approved this clause."}',
    )
    assert r5["json_valid"] and not r5["strict_verbatim_ok"] and not r5["accepted"]


def test_c06_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c06_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C06 live NPU run not yet complete")

    from looped_model_constellation_bench.constellation_06.run_c06_proof_span_npu import (
        _sha256_canonical,
        evaluate_from_telemetry,
    )

    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    rec_sha = mf.pop("manifest_sha256")
    assert _sha256_canonical(mf) == rec_sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and _sha256_file(fp) == meta["sha256"]

    for fn in ("preregistration_manifest.json", "c06_summary.json", "c06_npu_hw_receipt.json", "c06_manifest.json"):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Path leak in {fn}"

    summ = json.loads((FIX_DIR / "c06_summary.json").read_text(encoding="utf-8"))
    assert summ["hw_receipt"]["discrete_gpu_vram_mib"] == 0
    assert summ["is_measured_human_time"] is False
    recomputed = evaluate_from_telemetry(FIX_DIR)
    assert recomputed["summary_sha256"] == summ["summary_sha256"]
