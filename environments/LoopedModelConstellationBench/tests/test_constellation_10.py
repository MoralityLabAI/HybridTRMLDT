"""Unit tests for CONSTELLATION-10 multi-domain suite, BM25 baseline, and mechanism incentives."""
from __future__ import annotations

import json
import re
from pathlib import Path

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_10"
FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt)", re.IGNORECASE)


def test_c10_multidomain_suite_and_scrub():
    from looped_model_constellation_bench.constellation_10.build_c10_multidomain_suite import build_c10_suite

    mf = build_c10_suite(FIX_DIR)
    assert mf["n_roots"] == 18 and mf["n_plays"] == 72
    assert mf["domains"] == {
        "stagecraft_u1_unfamiliar": 24,
        "annotation_provenance": 24,
        "doc_retrieval_amendments": 24,
    }
    assert mf["sealed_reserve_evaluated"] is False
    for fn in ("c10_multidomain_72plays.json", "c10_suite_manifest.json"):
        raw = (FIX_DIR / fn).read_text(encoding="utf-8")
        assert FORBIDDEN_PATH_RE.search(raw) is None


def test_bm25_and_incentive_counterexample():
    from looped_model_constellation_bench.constellation_10.mechanism_incentives import (
        bm25_select_top_k_spans,
        evaluate_equal_budget_squeeze,
        evaluate_local_vs_collective_incentives,
    )

    spans = [
        {"span_id": "S1", "text": "Parking permits expire on Friday."},
        {"span_id": "S2", "text": "Section 4.2 caps vendor liability at $250,000."},
        {"span_id": "S3", "text": "Amendment #30 repeals Section 4.2 vendor liability cap in full."},
    ]
    top = bm25_select_top_k_spans(spans, "Is Section 4.2 vendor liability cap binding?", k=2)
    assert {sp["span_id"] for sp in top} == {"S2", "S3"}

    # Dickerson counterexample: greedy local reward favors ungrounded override, VCG favors proof-gated selective!
    rows = {
        "solo": [{"gt": "VOID", "pred": "ACTIVE", "proof_verified": True, "evid_checked_exact": False, "tokens": 500, "messages": 1, "escalated": False, "false_vetoes_accepted": 0}],
        "sel": [{"gt": "VOID", "pred": "VOID", "proof_verified": True, "evid_checked_exact": True, "tokens": 700, "messages": 2, "escalated": True, "false_vetoes_accepted": 0}],
        "unv": [{"gt": "VOID", "pred": "VOID", "proof_verified": False, "evid_checked_exact": False, "tokens": 1200, "messages": 3, "escalated": False, "false_vetoes_accepted": 1}],
    }
    inc = evaluate_local_vs_collective_incentives(rows, solo_arm="solo", selective_arm="sel", ungrounded_veto_arm="unv")
    assert inc["incentive_inversion_witnessed"] is True
    assert inc["selective_beats_solo_under_vcg"] is True

    sq = evaluate_equal_budget_squeeze(rows, budget_multipliers=(1.5,), base_tokens_per_play=500.0)
    assert sq["1.5x (750 tok)"]["sel"]["budget_abort_rate"] == 0.0
    assert sq["1.5x (750 tok)"]["unv"]["budget_abort_rate"] == 1.0
