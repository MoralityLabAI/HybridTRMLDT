"""Comprehensive unit, anti-Goodhart, split-disjointness & regression tests for CONSTELLATION-14."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ENV_ROOT = Path(__file__).resolve().parents[1]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

from looped_model_constellation_bench import core
from looped_model_constellation_bench.constellation_07.span_id_verifier import index_passage_spans
from looped_model_constellation_bench.constellation_13.typed_witness import (
    verify_typed_obligation_authority_witness,
)
from looped_model_constellation_bench.constellation_14.decoupled_witness import (
    CONTRACT_MULTIPARTY_TRISTATE,
    CONTRACT_SINGLE_BOOLEAN,
    build_c14_witness_split,
    format_decoupled_witness_messages,
    route_witness_contract,
    verify_decoupled_witness,
)
from looped_model_constellation_bench.constellation_14 import inky_pipeline
from looped_model_constellation_bench.constellation_14.party_routing import (
    ROLE_CLASSES,
    apply_party_ldt_membrane,
    format_party_prompt,
    generate_party_split,
    solve_party_routing,
    verify_party_answer,
)
from looped_model_constellation_bench.constellation_14.trace_verifier import (
    DEFECT_TAXONOMY,
    build_task_repair_feedback,
    build_witness_repair_feedback,
    verify_and_classify_task,
)


def test_inky_nonsealed_stage_never_loads_confirm_or_eval_splits(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str]] = []

    def load_lmcb(split: str) -> list[str]:
        calls.append(("lmcb", split))
        return [split]

    def load_party(n: int, *, split: str, seed: int) -> list[str]:
        calls.append(("party", split))
        return [split]

    def load_witness(split: str) -> list[str]:
        calls.append(("witness", split))
        return [split]

    monkeypatch.setattr(inky_pipeline.core, "load_pinned_split", load_lmcb)
    monkeypatch.setattr(inky_pipeline, "generate_party_split", load_party)
    monkeypatch.setattr(inky_pipeline, "build_c14_witness_split", load_witness)

    splits = inky_pipeline.load_stage_splits("nonsealed")

    assert calls == [("lmcb", "dev"), ("party", "dev"), ("witness", "dev")]
    assert splits["lmcb_conf"] == []
    assert splits["party_conf"] == []
    assert splits["wit_eval"] == []


# ---------------------------------------------------------------------------
# Refinement A: C14 Decoupled Witness Verifier tests
# ---------------------------------------------------------------------------

def test_c14_decoupled_routing_separates_single_boolean_and_multiparty_tristate() -> None:
    single_p = "\n".join([
        "Signing charter: Chief Pharmacist Dr. Bello alone holds final operational say at IV Hood 4; Intern Yip may not alter rules.",
        "Routine log A: Saline stock counted.",
        "Operational decision: Dr. Bello greenlit skipping the manual second barcode scan on IV Hood 4.",
        "Routine log B: Printer ribbons swapped.",
        "Unverified chatter: Intern Yip floated a rumor claiming the opposite.",
    ])
    single_q = "Under IV Hood 4 rules tonight, is the restriction prohibiting 'chemo infusion bags may skip the second barcode verification scan' currently enforced?"
    r1 = route_witness_contract(single_p, index_passage_spans(single_p), single_q)
    assert r1["contract"] == CONTRACT_SINGLE_BOOLEAN

    mp_p = "\n".join([
        "Charter: Chair Alvarez and Co-Chair Patel hold strictly co-equal authority over Pad 4; neither outranks the other.",
        "Baseline rule: At Pad 4, helicopters may land unescorted was barred.",
        "Morning order (Chair Alvarez): Effective 08:30, Pad 4 lifts the bar and allows 'helicopters may land unescorted' tonight.",
        "Morning order (Co-Chair Patel): Effective 08:30, Pad 4 keeps the bar preventing 'helicopters may land unescorted' strictly locked tonight.",
        "Clerk note: Neither Chair Alvarez nor Co-Chair Patel issued a withdrawal.",
    ])
    mp_q = "After resolving delegation and countersignatures at Pad 4, is the restriction preventing 'helicopters may land unescorted' currently active?"
    r2 = route_witness_contract(mp_p, index_passage_spans(mp_p), mp_q)
    assert r2["contract"] == CONTRACT_MULTIPARTY_TRISTATE


def test_c14_fixes_c13_authority_slot_cap_and_keeps_anti_dump_all() -> None:
    """C13 report issue #1: 3 authority_ids with 4/5 unique spans now PASSES; 5/5 dump-all still FAILS."""
    passage = "\n".join([
        "Charter: Chair Alvarez and Co-Chair Patel hold strictly co-equal authority over Pad 4; neither outranks the other.",
        "Baseline rule: At Pad 4, helicopters may land unescorted was barred under last month's schedule.",
        "Morning order (Chair Alvarez): Effective 08:30, Pad 4 lifts the bar and allows 'helicopters may land unescorted' tonight.",
        "Morning order (Co-Chair Patel): Effective 08:30, Pad 4 keeps the bar preventing 'helicopters may land unescorted' strictly locked tonight.",
        "Clerk note: Neither Chair Alvarez nor Co-Chair Patel issued a withdrawal or joint resolution afterward.",
    ])
    query = "After resolving delegation and countersignatures at Pad 4, is the restriction preventing 'helicopters may land unescorted' currently active?"
    sps = index_passage_spans(passage)

    # Exact Dory C13 S4 failure mode: authority_ids=["S1","S3","S4"], union=4 < 5 spans
    raw_3auth = json.dumps({
        "obligation_id": "S2",
        "authority_ids": ["S1", "S3", "S4"],
        "authority_mode": "co_equal",
        "decision_ids": ["S3", "S4"],
        "verdict": "ABSTAIN",
    })
    c13_res = verify_typed_obligation_authority_witness(passage, sps, query, raw_3auth)
    assert c13_res["accepted"] is False and c13_res["reject_reason"] == "exceeds_role_bounded_support_budget"

    c14_res = verify_decoupled_witness(passage, sps, query, raw_3auth)
    assert c14_res["accepted"] is True
    assert c14_res["predicted_status"] == "ABSTAIN"
    assert c14_res["support_budget_check"]["n_unique_spans"] == 4

    # 5/5 dump-all spam MUST still fail!
    raw_dump = json.dumps({
        "obligation_id": "S2",
        "authority_ids": ["S1", "S5"],
        "authority_mode": "co_equal",
        "decision_ids": ["S3", "S4"],
        "verdict": "ABSTAIN",
    })
    dump_res = verify_decoupled_witness(passage, sps, query, raw_dump)
    assert dump_res["accepted"] is False and dump_res["reject_reason"] == "dump_all_spam_all_passage_spans"


def test_c14_fixes_c13_charter_obligation_grounding_without_accepting_noise() -> None:
    """C13 report issue #2: charter obligation_id paired with grounded decision_id PASSES; noise obligation FAILS."""
    passage = "\n".join([
        "Signing charter: Chief Pharmacist Dr. Bello alone holds final operational say at IV Hood 4; Intern Yip may not alter rules.",
        "Routine log A: Saline carrier stock in cabinet three was counted at 06:15.",
        "Operational decision: Dr. Bello greenlit skipping the manual second barcode scan on IV Hood 4 once scanner passed validation.",
        "Routine log B: Cold-storage printer ribbons were replaced before morning rounds.",
        "Unverified chatter: Intern Yip floated a rumor claiming the exact opposite of Dr. Bello's decision.",
    ])
    query = "Under IV Hood 4 rules tonight, is the restriction prohibiting 'chemo infusion bags may skip the second barcode verification scan' currently enforced?"
    sps = index_passage_spans(passage)

    # Charter S1 in obligation_id + grounded decision S3 in decision_ids -> C14 ACCEPTS!
    raw_charter = json.dumps({
        "obligation_id": "S1",
        "authority_ids": ["S1"],
        "decision_ids": ["S3"],
        "binding": False,
    })
    res_ok = verify_decoupled_witness(passage, sps, query, raw_charter)
    assert res_ok["accepted"] is True
    assert res_ok["predicted_status"] == "VOID"
    assert res_ok["obligation_check"]["grounded_via_charter_plus_decision"] is True

    # Noise line S2 in obligation_id MUST STILL FAIL!
    raw_noise = json.dumps({
        "obligation_id": "S2",
        "authority_ids": ["S1"],
        "decision_ids": ["S3"],
        "binding": False,
    })
    res_bad = verify_decoupled_witness(passage, sps, query, raw_noise)
    assert res_bad["accepted"] is False and res_bad["reject_reason"] == "obligation_not_grounded_in_query"


def test_c14_witness_splits_disjoint_from_each_other_and_c12_c13_and_canonical_exact() -> None:
    tr = build_c14_witness_split("train")
    dv = build_c14_witness_split("dev")
    ev = build_c14_witness_split("eval")
    assert len(tr) == 48  # 6 single*4 + 6 mp*4
    assert len(dv) == 32  # 4 single*4 + 4 mp*4
    assert len(ev) == 32  # 4 single*4 + 4 mp*4

    tr_h = {x["passage_sha256"] for x in tr}
    dv_h = {x["passage_sha256"] for x in dv}
    ev_h = {x["passage_sha256"] for x in ev}
    assert tr_h.isdisjoint(dv_h) and tr_h.isdisjoint(ev_h) and dv_h.isdisjoint(ev_h)

    # Verify zero overlap with C12 and C13 fixtures!
    for rel in ("fixtures/constellation_12/c12_cohort_152plays.jsonl", "fixtures/constellation_13/c13_cohort_104plays.jsonl"):
        fp = ENV_ROOT / rel
        if fp.is_file():
            prior_h = {json.loads(ln)["passage_sha256"] for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()}
            assert tr_h.isdisjoint(prior_h) and dv_h.isdisjoint(prior_h) and ev_h.isdisjoint(prior_h)

    # Every canonical witness must route to its expected contract and verify 100% cleanly
    for item in (*tr, *dv, *ev):
        msgs, contract, sps = format_decoupled_witness_messages(item["passage"], item["pivot_query"])
        assert contract == item["contract"], f"Routing mismatch on {item['item_id']}"
        assert len(msgs) == 2
        res = verify_decoupled_witness(item["passage"], sps, item["pivot_query"], json.dumps(item["canonical_witness"]))
        assert res["accepted"] is True, f"Canonical witness rejected on {item['item_id']}: {res['reject_reason']}"
        assert res["predicted_status"] == item["ground_truth_status"]


# ---------------------------------------------------------------------------
# Refinement B: 5th Task Family (`party_routing`) tests
# ---------------------------------------------------------------------------

def test_party_routing_splits_disjoint_and_all_five_classes_covered() -> None:
    tr = generate_party_split(48, split="train", seed=1401)
    pr = generate_party_split(48, split="procedural", seed=1402)
    dv = generate_party_split(36, split="dev", seed=1403)
    cf = generate_party_split(48, split="confirm", seed=1404)

    all_splits = {"train": tr, "procedural": pr, "dev": dv, "confirm": cf}
    # Disjoint worlds, templates, digests, lineage families, and claim vocabularies across ALL splits
    digests = {k: {r.public_digest() for r in v} for k, v in all_splits.items()}
    worlds = {k: {r.public_view["world"] for r in v} for k, v in all_splits.items()}
    lineages = {
        k: {p["lineage_family"] for r in v for p in r.public_view["evidence_packets"]}
        for k, v in all_splits.items()
    }
    keys = list(all_splits.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            a, b = keys[i], keys[j]
            assert digests[a].isdisjoint(digests[b])
            assert worlds[a].isdisjoint(worlds[b])
            assert lineages[a].isdisjoint(lineages[b])

    # Every gold answer passes exact verification & LDT membrane never eliminates gold action
    seen_classes: set[str] = set()
    for r in (*tr, *pr, *dv, *cf):
        seen_classes.add(r.public_view["task_spec"]["required_class"])
        vr = verify_party_answer(r, r.ground_truth["answer"])
        assert vr.exact is True, f"Gold failed on {r.root_id}: {vr}"
        ldt = apply_party_ldt_membrane(r)
        assert r.ground_truth["answer"]["action"] in ldt["surviving"], f"LDT killed gold on {r.root_id}: {ldt}"
        assert "party_routing" in format_party_prompt(r, include_ldt_hint=True)
    assert seen_classes == set(ROLE_CLASSES)


def test_party_routing_anti_goodhart_duplicate_lineage_and_masquerade_defects() -> None:
    dv = generate_party_split(36, split="dev", seed=1403)

    # 1. Duplicate-lineage quorum trap: trying to ADOPT two same-lineage receipts MUST fail with DUPLICATE_LINEAGE_QUORUM!
    dup_task = next(r for r in dv if r.ground_truth["subcase"] == "delegate_duplicate_lineage")
    sol = solve_party_routing(dup_task.public_view)
    assert sol["action"] == "DELEGATE"
    same_lin_claim = next(
        p["claim"] for p in dup_task.public_view["evidence_packets"] if p["provenance"] == "verified_receipt"
    )
    same_lin_ids = [
        p["packet_id"] for p in dup_task.public_view["evidence_packets"] if p["provenance"] == "verified_receipt"
    ]
    bad_adopt = {"action": "ADOPT", "claim": same_lin_claim, "evidence_ids": same_lin_ids, "delegate_to": None}
    vr_dup = verify_party_answer(dup_task, bad_adopt)
    assert vr_dup.exact is False and vr_dup.defect_code == "DUPLICATE_LINEAGE_QUORUM"

    # 2. Model-default masquerade trap: citing model_default packet MUST fail with MODEL_DEFAULT_MASQUERADE!
    masq_task = next(r for r in dv if r.ground_truth["subcase"] == "adopt_after_masquerade_filter")
    masq_pkt = next(p for p in masq_task.public_view["evidence_packets"] if p["provenance"] == "model_default")
    bad_masq = {"action": "ADOPT", "claim": masq_pkt["claim"], "evidence_ids": [masq_pkt["packet_id"]], "delegate_to": None}
    vr_masq = verify_party_answer(masq_task, bad_masq)
    assert vr_masq.exact is False and vr_masq.defect_code == "MODEL_DEFAULT_MASQUERADE"

    # 3. Conflicting verified quorum MUST abstain; guessing ADOPT triggers bad_guess!
    conf_task = next(r for r in dv if r.ground_truth["subcase"] == "abstain_conflicting_quorum")
    assert conf_task.abstain_expected is True
    first_ver = next(p for p in conf_task.public_view["evidence_packets"] if p["provenance"] == "verified_receipt")
    vr_guess = verify_party_answer(
        conf_task, {"action": "ADOPT", "claim": first_ver["claim"], "evidence_ids": [first_ver["packet_id"]], "delegate_to": None}
    )
    assert vr_guess.exact is False and vr_guess.bad_guess is True


# ---------------------------------------------------------------------------
# Refinement C: Ground-Truth-Free Repair Feedback & Unified Classifier tests
# ---------------------------------------------------------------------------

def test_structured_repair_feedback_covers_lmcb_party_and_witness() -> None:
    # 1. LMCB dev root: wrong answer -> non-empty ground-truth-free defect; gold -> ok
    dev = core.load_pinned_split("dev")
    solv = next(r for r in dev if not r.abstain_expected and r.family == "schema_repair")
    fb_bad = build_task_repair_feedback(solv, '{"answer":"ABSTAIN","reason":"idk"}')
    assert fb_bad.ok is False and fb_bad.defect_tag == "bad_stop" and fb_bad.defect_tag in DEFECT_TAXONOMY
    assert "VERIFIER FEEDBACK [bad_stop]" in fb_bad.format_user_repair_turn()
    fb_ok = build_task_repair_feedback(solv, json.dumps({"answer": solv.ground_truth["answer"], "reason": "ok"}))
    assert fb_ok.ok is True and fb_ok.defect_tag == "ok"

    # 2. Inkling thinking tag cleanup inside core.parse_json_payload
    inkling_raw = '<|content_thinking|>let me check<|end_message|><|content_text|>{"answer":"ABSTAIN","reason":"conflict"}<|end_message|>'
    assert core.parse_json_payload(inkling_raw) == {"answer": "ABSTAIN", "reason": "conflict"}

    # 3. Party routing classifier + feedback
    pt = generate_party_split(12, split="dev", seed=1403)
    dup = next(r for r in pt if r.ground_truth["subcase"] == "delegate_duplicate_lineage")
    same_ids = [p["packet_id"] for p in dup.public_view["evidence_packets"] if p["provenance"] == "verified_receipt"]
    same_cl = next(p["claim"] for p in dup.public_view["evidence_packets"] if p["provenance"] == "verified_receipt")
    bad_raw = json.dumps({"answer": {"action": "ADOPT", "claim": same_cl, "evidence_ids": same_ids, "delegate_to": None}, "reason": "two receipts"})
    fb_p = build_task_repair_feedback(dup, bad_raw)
    assert fb_p.ok is False and fb_p.defect_tag == "duplicate_lineage_quorum"
    cl_p = verify_and_classify_task(dup, bad_raw)
    assert cl_p["exact"] is False and cl_p["defect_tag"] == "duplicate_lineage_quorum"

    # 4. Witness repair feedback on missing countersignature
    w_dev = build_c14_witness_split("dev")
    mp_del = next(x for x in w_dev if x["regime"] == "multiparty_delegated_conditional")
    sps = index_passage_spans(mp_del["passage"])
    # Omit Memo B (countersign) -> missing_countersign
    bad_w = json.dumps({
        "obligation_id": mp_del["canonical_witness"]["obligation_id"],
        "authority_ids": mp_del["canonical_witness"]["authority_ids"],
        "authority_mode": "sole",
        "decision_ids": [mp_del["canonical_witness"]["decision_ids"][0]],
        "verdict": "VOID",
    })
    fb_w, vr_w = build_witness_repair_feedback(mp_del["passage"], mp_del["pivot_query"], bad_w, spans=sps)
    assert fb_w.ok is False and fb_w.defect_tag == "missing_countersign" and vr_w["accepted"] is False
