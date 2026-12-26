"""Unit & artifact verification tests for CONSTELLATION-08 (de-anchoring, cite-first order, Stage-2 materialization, replay)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_08"
FORBIDDEN_PATH_RE = re.compile(r"([A-Za-z]:\\|C:/Users/|D:/|/Users/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_c08_prompt_has_no_concrete_span_ids_and_is_cite_first():
    from looped_model_constellation_bench.constellation_08.run_c08_cite_then_decide_npu import (
        SYS_PROMPT_CTD,
        USER_SUFFIX_CTD,
        check_cite_first_key_order,
    )

    assert re.search(r"\bS\d+\b", SYS_PROMPT_CTD) is None
    assert re.search(r"\bS\d+\b", USER_SUFFIX_CTD) is None
    assert "binding: true" in USER_SUFFIX_CTD and "binding: false" in USER_SUFFIX_CTD
    assert check_cite_first_key_order('{"evidence_ids": ["S1", "S3"], "binding": false}') is True
    assert check_cite_first_key_order('{"binding": false, "evidence_ids": ["S1", "S3"]}') is False


def test_c08_stage2_context_materialization_zero_oracle():
    from looped_model_constellation_bench.constellation_07.span_id_verifier import (
        index_passage_spans,
        verify_span_id_citation,
    )
    from looped_model_constellation_bench.constellation_08.run_c08_cite_then_decide_npu import (
        materialize_stage2_context,
    )

    passage = (
        "Ledger:\n"
        "  * Sworn Authority: Lord Corvus.\n"
        "  * Pact #1: Variant B bars Variant A.\n"
        "  * Affirmation: Pact #1 remains in full force.\n"
    )
    sps = index_passage_spans(passage)
    v_ok = verify_span_id_citation(passage, sps, '{"evidence_ids": ["S3", "S4"], "binding": true}')
    ctx_ok, used_ok = materialize_stage2_context(passage, v_ok)
    assert used_ok is True
    assert "Pact #1: Variant B bars Variant A." in ctx_ok and "Affirmation:" in ctx_ok
    assert "Ledger:" not in ctx_ok

    v_bad = verify_span_id_citation(passage, sps, '{"evidence_ids": ["S9"], "binding": true}')
    ctx_fb, used_fb = materialize_stage2_context(passage, v_bad)
    assert used_fb is False and ctx_fb == passage


def test_c08_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c08_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C08 live NPU run not yet complete")

    from looped_model_constellation_bench.constellation_08.run_c08_cite_then_decide_npu import (
        _sha256_canonical,
        evaluate_from_telemetry,
    )

    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    rec_sha = mf.pop("manifest_sha256")
    assert _sha256_canonical(mf) == rec_sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and _sha256_file(fp) == meta["sha256"]

    for fn in ("preregistration_manifest.json", "c08_summary.json", "c08_npu_hw_receipt.json", "c08_manifest.json"):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Path leak in {fn}"

    summ = json.loads((FIX_DIR / "c08_summary.json").read_text(encoding="utf-8"))
    assert summ["hw_receipt"]["discrete_gpu_vram_mib"] == 0
    assert summ["is_measured_human_time"] is False
    assert summ["post_hoc_anchor_relevance_runtime_access"] is False
    recomputed = evaluate_from_telemetry(FIX_DIR)
    assert recomputed["summary_sha256"] == summ["summary_sha256"]
