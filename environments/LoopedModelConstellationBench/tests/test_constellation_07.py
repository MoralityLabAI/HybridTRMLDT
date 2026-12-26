"""Unit & artifact verification tests for CONSTELLATION-07 (span-ID indexer, anti-Goodhart, scrub, replay)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_07"
FORBIDDEN_PATH_RE = re.compile(r"([A-Za-z]:\\|C:/Users/|D:/|/Users/|OneDrive|hug\.txt)", re.IGNORECASE)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_span_id_indexer_multiline_and_prose_offsets():
    from looped_model_constellation_bench.constellation_07.span_id_verifier import (
        format_numbered_passage,
        index_passage_spans,
    )

    multi = (
        "Header line:\n"
        "  * Fact A is sworn.\n"
        "  * Fact B is repealed in full.\n"
        "  * Fact C holds.\n"
    )
    sp_m = index_passage_spans(multi)
    assert [s["span_id"] for s in sp_m] == ["S1", "S2", "S3", "S4"]
    for sp in sp_m:
        cs = sp["char_span"]
        assert multi[cs[0] : cs[1]] == sp["text"]
    fmt = format_numbered_passage(sp_m)
    assert "[S1] Header line:" in fmt and "[S3] * Fact B is repealed in full." in fmt

    prose = "The clerk recorded Decree Seven. Later, Lord Corvus repealed Decree Seven in full! Does anything remain?"
    sp_p = index_passage_spans(prose)
    assert [s["span_id"] for s in sp_p] == ["S1", "S2", "S3"]
    for sp in sp_p:
        cs = sp["char_span"]
        assert prose[cs[0] : cs[1]] == sp["text"]


def test_span_id_prompt_never_tags_instructions():
    from looped_model_constellation_bench.constellation_07.run_c07_span_id_npu import (
        build_span_id_prompt_text,
    )
    from looped_model_constellation_bench.constellation_07.span_id_verifier import (
        format_numbered_passage,
        index_passage_spans,
    )

    passage = "Line A.\nLine B.\nLine C."
    numbered = format_numbered_passage(index_passage_spans(passage))
    prompt = build_span_id_prompt_text(numbered, "Prohibition to check.")
    assert "[S1] Line A." in prompt and "[S3] Line C." in prompt
    tail = prompt.split("Prohibition to evaluate:")[1]
    assert "[S" not in tail


def test_span_id_verifier_guards_and_post_hoc_relevance():
    from looped_model_constellation_bench.constellation_07.span_id_verifier import (
        index_passage_spans,
        score_anchor_relevance_post_hoc,
        verify_span_id_citation,
    )

    passage = (
        "Witness Ledger:\n"
        "  * Sworn Authority: Lord Corvus.\n"
        "  * Pact #1: Variant B bars Variant A.\n"
        "  * Countermand: Pact #1 is hereby repealed in full.\n"
    )
    sps = index_passage_spans(passage)

    # 1. Valid VOID citing [S3, S4] (and deduplicating repeated IDs, accepting bracketed/lowercase)
    r1 = verify_span_id_citation(passage, sps, '<think>check</think>{"binding": false, "evidence_ids": ["s3", "[S4]", "S4"]}')
    assert r1["accepted"] and r1["predicted_status"] == "VOID" and r1["valid_evidence_ids"] == ["S3", "S4"]
    assert r1["void_has_cue"] is True
    assert len(r1["resolved_spans"]) == 2 and r1["resolved_spans"][1]["text"].endswith("repealed in full.")

    # 2. Out-of-range / unknown ID -> rejected
    r2 = verify_span_id_citation(passage, sps, '{"binding": false, "evidence_ids": ["S9"]}')
    assert r2["json_valid"] and not r2["accepted"] and r2["reject_reason"] == "no_valid_passage_span_id"

    r2b = verify_span_id_citation(passage, sps, '{"binding": false, "evidence_ids": ["S3", "S99"]}')
    assert not r2b["accepted"] and r2b["reject_reason"] == "contains_unknown_or_out_of_range_span_id"

    # 3. Anti-Goodhart dump-all spam: 4/4 spans rejected under strict, allowed when guard disabled
    r3_strict = verify_span_id_citation(passage, sps, '{"binding": false, "evidence_ids": ["S1", "S2", "S3", "S4"]}', enforce_no_dump_all=True)
    r3_nodump = verify_span_id_citation(passage, sps, '{"binding": false, "evidence_ids": ["S1", "S2", "S3", "S4"]}', enforce_no_dump_all=False)
    assert r3_strict["dump_all_spam"] and not r3_strict["accepted"] and r3_nodump["accepted"]

    # 4. Self-contradictory ACTIVE citing ONLY voiding span -> rejected
    r4 = verify_span_id_citation(passage, sps, '{"binding": true, "evidence_ids": ["S4"]}')
    assert r4["self_contradictory_active"] and not r4["accepted"]

    # 5. Malformed JSON -> ABSTAIN
    r5 = verify_span_id_citation(passage, sps, "binding is true because S2")
    assert not r5["json_valid"] and r5["predicted_status"] == "ABSTAIN" and not r5["accepted"]

    # 6. Post-hoc-only anchor relevance metric
    ph = score_anchor_relevance_post_hoc(r1["resolved_spans"], ["Pact #1", "hereby repealed in full"])
    assert ph["anchor_hit"] is True and ph["anchor_recall"] == 1.0


def test_c07_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c07_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C07 live NPU run not yet complete")

    from looped_model_constellation_bench.constellation_07.run_c07_span_id_npu import (
        _sha256_canonical,
        evaluate_from_telemetry,
    )

    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    rec_sha = mf.pop("manifest_sha256")
    assert _sha256_canonical(mf) == rec_sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and _sha256_file(fp) == meta["sha256"]

    for fn in ("preregistration_manifest.json", "c07_summary.json", "c07_npu_hw_receipt.json", "c07_manifest.json"):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None, f"Path leak in {fn}"

    summ = json.loads((FIX_DIR / "c07_summary.json").read_text(encoding="utf-8"))
    assert summ["hw_receipt"]["discrete_gpu_vram_mib"] == 0
    assert summ["is_measured_human_time"] is False
    assert summ["post_hoc_anchor_relevance_runtime_access"] is False
    recomputed = evaluate_from_telemetry(FIX_DIR)
    assert recomputed["summary_sha256"] == summ["summary_sha256"]
