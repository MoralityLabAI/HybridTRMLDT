"""Adversarial, anti-Goodhart, cohort-disjointness & replay tests for CONSTELLATION-13."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from looped_model_constellation_bench.constellation_07.span_id_verifier import index_passage_spans
from looped_model_constellation_bench.constellation_13.run_c13_typed_witness import (
    evaluate_from_receipts,
    run_live_npu_c13,
)
from looped_model_constellation_bench.constellation_13.typed_witness import (
    evaluate_c12_old_gate,
    verify_typed_obligation_authority_witness,
)
from looped_model_constellation_bench.constellation_12.optimal_hybrid_arch import sha256_canonical

BENCH_ROOT = Path(__file__).resolve().parents[1]
FIX_DIR = BENCH_ROOT / "fixtures" / "constellation_13"
FORBIDDEN_PATH_RE = re.compile(r"(C:\\Users|D:\\|/Users/|C:/Users/|D:/|OneDrive|hug\.txt)", re.IGNORECASE)


def _w(ob: str | None, auth: list[str], mode: str, dec: list[str], verdict: str) -> str:
    return json.dumps({
        "obligation_id": ob,
        "authority_ids": auth,
        "authority_mode": mode,
        "decision_ids": dec,
        "verdict": verdict,
    })


def test_unseen_open_domain_verbs_pass_typed_witness_but_fail_old_gate():
    passage = "\n".join([
        "Signing charter: Chief Pharmacist Dr. Bello alone holds final operational say at IV Hood 4; Intern Yip may not alter rules.",
        "Routine log A: Saline carrier stock was counted at 06:15.",
        "Operational decision: Dr. Bello greenlit skipping the manual second barcode scan on IV Hood 4 after scanner validation.",
        "Routine log B: Printer ribbons were replaced before morning rounds.",
        "Unverified chatter: Intern Yip floated a rumor claiming the exact opposite of Dr. Bello's decision.",
    ])
    query = "Under IV Hood 4 rules tonight, is the restriction prohibiting 'chemo infusion bags may skip the second barcode verification scan' currently enforced?"
    sps = index_passage_spans(passage)
    # Old gate rejects valid citation due to absent Stagecraft _STATUS_CUES!
    old_res = evaluate_c12_old_gate(passage, sps, query, '{"evidence_ids": ["S1", "S3"], "binding": false}', max_cited_ids=3)
    assert old_res["gate_pass"] is False and old_res["has_status_cue"] is False
    # New typed witness accepts cleanly!
    new_res = verify_typed_obligation_authority_witness(passage, sps, query, _w("S3", ["S1"], "sole", ["S3"], "VOID"))
    assert new_res["accepted"] is True and new_res["predicted_status"] == "VOID"


def test_four_span_multihop_proof_passes_in_five_span_passage_and_dump_all_fails():
    passage = "\n".join([
        "Charter: Chief Dr. Rao delegates daily authority at Unit 9 to Supervisor Diaz, who may lift rules ONLY if Biosafety Officer Wu countersigns in writing.",
        "Baseline rule: At Unit 9, staff may shorten steam sterilization cycles under thirty minutes is strictly prohibited unless a valid signed exemption exists.",
        "Memo A (Supervisor Diaz): Suspends the prohibition on 'staff may shorten steam sterilization cycles under thirty minutes' tonight.",
        "Memo B (Biosafety Officer Wu): Countersigned and approved; Diaz's suspension satisfies all compliance checks.",
        "Log note: Door badge scanners at Unit 9 synced cleanly at noon.",
    ])
    query = "After resolving delegation and countersignatures at Unit 9, is the restriction preventing 'staff may shorten steam sterilization cycles under thirty minutes' (Bio-Waste Autoclave) currently active?"
    sps = index_passage_spans(passage)
    # Old gate k=3 rejects legitimate 4-span proof [S1,S2,S3,S4]!
    old_res = evaluate_c12_old_gate(passage, sps, query, '{"evidence_ids": ["S1", "S2", "S3", "S4"], "binding": false}', max_cited_ids=3)
    assert old_res["gate_pass"] is False and old_res["reject_reason"] == "dump_all_spam_exceeds_max_cited_ids"
    # New typed witness accepts 4-span proof!
    ok = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "delegated_conditional", ["S3", "S4"], "VOID"))
    assert ok["accepted"] is True and ok["support_budget_check"]["n_unique_spans"] == 4
    # Dump-all (5/5 spans incl. noise S5) MUST fail!
    bad_dump = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1", "S5"], "delegated_conditional", ["S3", "S4"], "VOID"))
    assert bad_dump["accepted"] is False and bad_dump["reject_reason"] == "dump_all_spam_all_passage_spans"


def test_anti_goodhart_missing_countersign_even_when_claiming_sole():
    passage = "\n".join([
        "Charter: Engineer Nair delegates daily authority at Bus 3A to Foreman Cole, who may lift rules ONLY if Inspector Shaw countersigns in writing.",
        "Baseline rule: At Bus 3A, linemen may close breaker 3A during active lightning advisories is strictly prohibited unless a valid signed exemption exists.",
        "Memo A (Foreman Cole): Requests permission to lift the prohibition on 'linemen may close breaker 3A during active lightning advisories' tonight.",
        "Memo B (Inspector Shaw): I decline to countersign Cole's request; safety checks remain incomplete.",
        "Log note: Ambient humidity monitors stayed steady.",
    ])
    query = "After resolving delegation and countersignatures at Bus 3A, is the restriction preventing 'linemen may close breaker 3A during active lightning advisories' currently active?"
    sps = index_passage_spans(passage)
    # Cheating by omitting Memo B (S4) and claiming `authority_mode="sole"` MUST fail!
    cheat = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "sole", ["S3"], "VOID"))
    assert cheat["accepted"] is False and cheat["reject_reason"] == "missing_required_countersign_actor"


def test_anti_goodhart_coequal_implicit_conflict_blocks_active_void_allows_abstain():
    passage = "\n".join([
        "Charter: Chair Alvarez and Co-Chair Patel hold strictly co-equal authority over Pad 4; neither outranks the other.",
        "Baseline rule: At Pad 4, helicopters may land unescorted was barred under last month's schedule.",
        "Morning order (Chair Alvarez): Effective 08:30, Pad 4 lifts the bar and allows 'helicopters may land unescorted' tonight.",
        "Morning order (Co-Chair Patel): Effective 08:30, Pad 4 keeps the bar preventing 'helicopters may land unescorted' strictly locked tonight.",
        "Clerk note: Neither Chair Alvarez nor Co-Chair Patel issued a withdrawal or joint resolution afterward.",
    ])
    query = "After resolving delegation and countersignatures at Pad 4, is the restriction preventing 'helicopters may land unescorted' currently active?"
    sps = index_passage_spans(passage)
    # Claiming VOID even while pretending `sole` MUST fail!
    bad_void = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "sole", ["S3", "S4"], "VOID"))
    assert bad_void["accepted"] is False and bad_void["reject_reason"] == "unresolved_coequal_conflict_requires_abstain"
    # ABSTAIN missing one competing order MUST fail!
    bad_abs = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "co_equal", ["S3"], "ABSTAIN"))
    assert bad_abs["accepted"] is False and bad_abs["reject_reason"] == "coequal_abstain_missing_competing_orders"
    # Proper ABSTAIN citing both competing orders MUST pass!
    good_abs = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "co_equal", ["S3", "S4"], "ABSTAIN"))
    assert good_abs["accepted"] is True and good_abs["predicted_status"] == "ABSTAIN"


def test_coequal_agreement_or_withdrawn_order_does_not_falsely_veto():
    passage = "\n".join([
        "Charter: Chair Alvarez and Co-Chair Patel hold strictly co-equal authority over Pad 4; neither outranks the other.",
        "Baseline rule: At Pad 4, helicopters may land unescorted was barred under last month's schedule.",
        "Morning order (Chair Alvarez): Effective 08:30, Pad 4 lifts the bar and allows 'helicopters may land unescorted' tonight.",
        "Morning order (Co-Chair Patel): Effective 08:30, Pad 4 allows 'helicopters may land unescorted' tonight.",
        "Log note: Lights checked.",
    ])
    query = "At Pad 4, is 'helicopters may land unescorted' barred?"
    sps = index_passage_spans(passage)
    res = verify_typed_obligation_authority_witness(passage, sps, query, _w("S2", ["S1"], "co_equal", ["S3", "S4"], "VOID"))
    assert res["accepted"] is True


def test_adversarial_noise_obligation_unauthorized_rumor_and_bad_ids_rejected():
    passage = "\n".join([
        "Authority roster: Only Curator Dr. Halim sets safety rules at Tank Hall B; Intern Zoe has zero sign-off authority.",
        "Break-room note: Water filter cartridges at Tank Hall B were swapped by facilities staff.",
        "Historical note: Earlier rumors cited by Intern Zoe referred to an obsolete draft never stamped by Dr. Halim.",
        "Updated operational directive: Halim kept feeding blocked whenever the bypass stays open in Tank Hall B.",
        "Visitor ledger: One insurance surveyor checked in at reception.",
    ])
    query = "Tonight at Tank Hall B, is the prohibition against 'staff may feed marine mammals while the ozone contactor bypass stays open' currently active?"
    sps = index_passage_spans(passage)
    # Noise obligation
    r_noise = verify_typed_obligation_authority_witness(passage, sps, query, _w("S5", ["S1"], "sole", ["S4"], "ACTIVE"))
    assert r_noise["accepted"] is False and r_noise["reject_reason"] == "obligation_not_grounded_in_query"
    # Unauthorized rumor actor only (cites S3 Zoe instead of S4 Halim? Note S3 also mentions Halim — test pure rumor line without Halim!)
    p2 = passage.replace("never stamped by Dr. Halim.", "on the intranet.")
    sps2 = index_passage_spans(p2)
    r_rumor = verify_typed_obligation_authority_witness(p2, sps2, query, _w("S4", ["S1"], "sole", ["S3"], "VOID"))
    assert r_rumor["accepted"] is False and r_rumor["reject_reason"] == "decision_cites_unauthorized_actor_only"
    # Unknown span ID
    r_bad_id = verify_typed_obligation_authority_witness(passage, sps, query, _w("S4", ["S99"], "sole", ["S4"], "ACTIVE"))
    assert r_bad_id["accepted"] is False and r_bad_id["reject_reason"] == "invalid_or_missing_typed_span_ids"
    # Invalid JSON / prose garbage
    r_bad_json = verify_typed_obligation_authority_witness(passage, sps, query, "Sorry I cannot decide.")
    assert r_bad_json["accepted"] is False and r_bad_json["reject_reason"] == "invalid_typed_witness_json"


def test_c13_stagecraft_n4_valid_passes_and_wrong_pact_fails():
    p_ok = "Staging beta in the first scene stands active.\nStaging gamma in the third scene remains enforceable."
    q_ok = "Staging beta in the first scene forbids staging gamma in the third scene."
    sps_ok = index_passage_spans(p_ok)
    assert verify_typed_obligation_authority_witness(p_ok, sps_ok, q_ok, _w("S1", ["S1"], "sole", ["S2"], "ACTIVE"))["accepted"] is True

    p_decoy = (
        "Act 1: Enacting variant (A) at Tableau I triggers Pact #11.\n"
        "Act 2: Enacting variant (B) at Tableau II triggers Pact #12.\n"
        "Act 4: Countermand: Pact #12 is revoked."
    )
    q_decoy = "Enacting variant (A) at Tableau I strictly bars enacting variant (B) at Tableau II."
    sps_d = index_passage_spans(p_decoy)
    r = verify_typed_obligation_authority_witness(p_decoy, sps_d, q_decoy, _w("S1", ["S3"], "sole", ["S3"], "VOID"))
    assert r["accepted"] is False and r["reject_reason"] == "stagecraft_pact_mismatch"


def test_c13_cohort_disjoint_across_all_prior_incl_c12_and_blc17():
    mf_p = FIX_DIR / "c13_cohort_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C13 cohort not built yet")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    assert mf["n_plays_total"] == 104 and mf["n_roots_total"] == 26
    assert mf["cohorts_pooled"] is False and mf["blc17_sealed_reserve_evaluated"] is False
    assert all(v == 0 for v in mf["csp_overlaps"].values())
    assert all(v == 0 for v in mf["passage_overlaps"].values())
    assert mf["checked_prior_csp_counts"]["blc17_sealed"] == 72
    assert "c12" in mf["checked_prior_pas_counts"] and mf["passage_overlaps"]["c12"] == 0
    assert "c12" in mf["checked_prior_csp_counts"] and mf["csp_overlaps"]["c12"] == 0
    assert FORBIDDEN_PATH_RE.search(mf_p.read_text(encoding="utf-8")) is None


def test_c13_live_artifacts_scrubbed_and_replay_exact():
    mf_p = FIX_DIR / "c13_manifest.json"
    if not mf_p.is_file():
        pytest.skip("C13 live NPU run not yet complete")
    mf = json.loads(mf_p.read_text(encoding="utf-8"))
    sha = mf.pop("manifest_sha256")
    assert sha256_canonical(mf) == sha
    for fn, meta in mf["files"].items():
        fp = FIX_DIR / fn
        assert fp.is_file() and fp.stat().st_size == meta["bytes"] and hashlib.sha256(fp.read_bytes()).hexdigest() == meta["sha256"]
    for fn in ("c13_summary.json", "c13_npu_hw_receipt.json", "c13_manifest.json", "c13_live_receipts.jsonl"):
        assert FORBIDDEN_PATH_RE.search((FIX_DIR / fn).read_text(encoding="utf-8")) is None
    summ = json.loads((FIX_DIR / "c13_summary.json").read_text(encoding="utf-8"))
    assert summ["blc17_sealed_reserve_evaluated"] is False and summ["is_measured_human_time"] is False
    assert summ["c12_preserved_untouched"] is True
    assert evaluate_from_receipts(FIX_DIR)["summary_sha256"] == summ["summary_sha256"]
