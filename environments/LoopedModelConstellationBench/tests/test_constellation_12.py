"""Unit & artifact verification tests for CONSTELLATION-12 (`OptimalHybridArchitecture`)."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from looped_model_constellation_bench.constellation_12.optimal_hybrid_arch import (
    OptimalHybridArchitecture,
    resolve_3way_majority,
    sha256_canonical,
)

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_12"
FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt)", re.IGNORECASE)


def _mock_m7(decision_map: Mapping[str, tuple[str, str | None]]):
    def _adj(passage: str, _q: str) -> dict[str, Any]:
        gd, fv = decision_map[passage]
        return {"gate_decision": gd, "final_verdict": fv, "certificate_sha256": "abc123"}

    def _ver(_passage: str, _cert: Mapping[str, Any]) -> dict[str, Any]:
        return {"gate_certificate_verified": True}

    return _adj, _ver


def test_lazy_tier0_never_loads_npu_models():
    calls: list[str] = []

    def _runner(mk: str, items: Sequence[Mapping[str, Any]], _ck: Path | None):
        calls.append(mk)
        raise AssertionError("Should never load NPU models when Tier-0 resolves all queries!")

    p = "Rule X stands affirmed."
    arch = OptimalHybridArchitecture(batch_runner=_runner, m7_gate=_mock_m7({p: ("CERTIFIED_CLOSED_WORLD_COMPLETE", "ACTIVE")}))
    recs, hw = arch.run_batch([{"play_id": "t0", "passage": p, "pivot_query": "Rule X?", "ground_truth_status": "ACTIVE"}])
    assert calls == [] and hw["models_loaded"] == []
    assert recs[0]["tier_resolved"] == "tier0a_m7" and recs[0]["prediction"] == "ACTIVE" and recs[0]["exact"] is True


def test_lazy_n4_clean_skips_tier2_and_tier3():
    calls: list[str] = []
    p = "Staging beta in the first scene is sworn active.\nStaging gamma in the third scene remains binding tonight."
    q = "Staging beta in the first scene forbids staging gamma in the third scene."

    def _runner(mk: str, items: Sequence[Mapping[str, Any]], _ck: Path | None):
        calls.append(mk)
        return (
            {str(it["play_id"]): {"raw_output": '{"evidence_ids": ["S1", "S2"], "binding": true}', "prompt_tokens": 100, "gen_tokens": 12, "latency_ms": 500} for it in items},
            {"model_key": mk, "loaded": True, "resumed": 0, "generated": len(items), "load_s": 0.1, "gen_s": 0.2},
        )

    arch = OptimalHybridArchitecture(
        batch_runner=_runner,
        enable_tier0b_cb24=False,
        m7_gate=_mock_m7({p: ("ABSTAIN_UNDERLYING_OUT_OF_SCOPE", None)}),
    )
    recs, hw = arch.run_batch([{"play_id": "n4", "passage": p, "pivot_query": q, "ground_truth_status": "ACTIVE"}])
    assert calls == ["dory_1.0_4b"] and hw["models_skipped"] == ["nanbeige_4.2_3b", "nanbeige_4.3_3b"]
    assert recs[0]["tier_resolved"] == "tier1_dory" and recs[0]["prediction"] == "ACTIVE"


def test_out_of_scope_open_domain_never_bypasses_tier2_cross_check():
    """Regression test: M07 emits ABSTAIN_UNDERLYING_OUT_OF_SCOPE on ALL unfamiliar open prose."""
    calls: list[str] = []
    p = "Dr. Sen kept manual hemolysis screening enforced.\nResident proposal was turned down."

    def _runner(mk: str, items: Sequence[Mapping[str, Any]], _ck: Path | None):
        calls.append(mk)
        return (
            {str(it["play_id"]): {"raw_output": '{"evidence_ids": ["S1"], "binding": true}', "prompt_tokens": 90, "gen_tokens": 10, "latency_ms": 400} for it in items},
            {"model_key": mk, "loaded": True, "resumed": 0, "generated": len(items), "load_s": 0.1, "gen_s": 0.1},
        )

    arch = OptimalHybridArchitecture(
        batch_runner=_runner,
        enable_tier0b_cb24=False,
        m7_gate=_mock_m7({p: ("ABSTAIN_UNDERLYING_OUT_OF_SCOPE", None)}),
    )
    recs, hw = arch.run_batch([{"play_id": "open1", "passage": p, "pivot_query": "Is screening enforced?", "ground_truth_status": "ACTIVE"}])
    assert calls == ["dory_1.0_4b", "nanbeige_4.2_3b"] and hw["models_skipped"] == ["nanbeige_4.3_3b"]
    assert recs[0]["tier_resolved"] == "tier2_agree"


def test_open_domain_agreement_skips_tier3_and_disagreement_invokes_tier3():
    calls: list[str] = []
    p_agree = "Alpha note says yes.\nBeta note gives detail."
    p_dis = "Gamma note flips rule.\nDelta note clarifies rule."

    def _runner(mk: str, items: Sequence[Mapping[str, Any]], _ck: Path | None):
        calls.append(mk)
        out = {}
        for it in items:
            pid = str(it["play_id"])
            if mk == "dory_1.0_4b":
                b = "true"
            elif mk == "nanbeige_4.2_3b":
                b = "true" if pid == "agree" else "false"
            else:
                b = "false"
            out[pid] = {"raw_output": f'{{"evidence_ids": ["S1"], "binding": {b}}}', "prompt_tokens": 80, "gen_tokens": 10, "latency_ms": 300}
        return out, {"model_key": mk, "loaded": True, "resumed": 0, "generated": len(items), "load_s": 0.1, "gen_s": 0.1}

    arch = OptimalHybridArchitecture(
        batch_runner=_runner,
        enable_tier0b_cb24=False,
        m7_gate=_mock_m7({
            p_agree: ("OPEN_DOMAIN_UNSUPPORTED", None),
            p_dis: ("OPEN_DOMAIN_UNSUPPORTED", None),
        }),
    )
    recs, _ = arch.run_batch([
        {"play_id": "agree", "passage": p_agree, "pivot_query": "Yes?", "ground_truth_status": "ACTIVE"},
        {"play_id": "dis", "passage": p_dis, "pivot_query": "Yes?", "ground_truth_status": "VOID"},
    ])
    by_id = {r["play_id"]: r for r in recs}
    assert calls == ["dory_1.0_4b", "nanbeige_4.2_3b", "nanbeige_4.3_3b"]
    assert by_id["agree"]["tier_resolved"] == "tier2_agree" and by_id["agree"]["tiers_invoked"] == ["tier0a_m7", "tier1_dory", "tier2_nb42"]
    assert by_id["dis"]["tier_resolved"] == "tier3_nb43_majority" and by_id["dis"]["prediction"] == "VOID" and by_id["dis"]["exact"] is True


def test_resolve_3way_majority_fails_closed():
    assert resolve_3way_majority({"accepted": True, "predicted_status": "ACTIVE"}, {"accepted": True, "predicted_status": "VOID"}, {"accepted": False, "predicted_status": "VOID"})[0] == "ABSTAIN"
    assert resolve_3way_majority({"accepted": False}, {"accepted": False}, {"accepted": False}) == ("ABSTAIN", False, "zero_valid_proofs")


def test_c12_cohort_and_audit_disjoint_scrubbed():
    mf_p = FIX_DIR / "c12_cohort_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C12 cohort not built yet")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    assert mf["n_plays_total"] == 152 and mf["cohorts_pooled"] is False and mf["blc17_sealed_reserve_evaluated"] is False
    assert all(v == 0 for v in mf["csp_overlaps"].values())
    assert all(v == 0 for v in mf["passage_overlaps"].values())
    assert mf["checked_prior_csp_counts"]["blc17_sealed"] == 72
    assert mf["checked_prior_csp_counts"]["c11"] == 72
    for fn in ("c12_cohort_manifest.json", "c12_natural_dory_failure_audit.json", "preregistration_manifest.json"):
        fp = FIX_DIR / fn
        if fp.is_file():
            assert FORBIDDEN_PATH_RE.search(fp.read_text(encoding="utf-8")) is None


def test_c12_live_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c12_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C12 live NPU run not yet complete")
    from looped_model_constellation_bench.constellation_12.run_c12_specialist_economics import evaluate_from_receipts

    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    sha = mf.pop("manifest_sha256")
    assert sha256_canonical(mf) == sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"]
    for fn in ("c12_summary.json", "c12_npu_hw_receipt.json", "c12_manifest.json", "c12_live_receipts.jsonl"):
        assert FORBIDDEN_PATH_RE.search((FIX_DIR / fn).read_text(encoding="utf-8")) is None
    summ = json.loads((FIX_DIR / "c12_summary.json").read_text(encoding="utf-8"))
    assert summ["blc17_sealed_reserve_evaluated"] is False and summ["is_measured_human_time"] is False
    assert evaluate_from_receipts(FIX_DIR)["summary_sha256"] == summ["summary_sha256"]
