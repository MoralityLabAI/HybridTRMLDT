"""Comprehensive pure-stdlib unit tests for YARN-MEM-02 CPU qualification & contract repairs."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.compiler import TokenCounter
from MCP.PocketTl0n.research.yarn_mem_01.gym_yarn_mem import generate_all_24_roots
from MCP.PocketTl0n.research.yarn_mem_02.compiler_v2 import (
    ISOLATION_CONTROLS_V2,
    MAIN_CONFIRMATION_ARMS,
    AdaptiveRouterConfig,
    compile_context_v2,
    decide_adaptive_route,
)
from MCP.PocketTl0n.research.yarn_mem_02.gym_v2_confirmation import (
    freeze_confirmation_manifest,
    generate_fresh_12_confirmation_roots,
)
from MCP.PocketTl0n.research.yarn_mem_02.memory_store_v2 import (
    BiTemporalMemoryStore,
    OwnershipViolationError,
    ProvenanceViolationError,
    RawEvent,
    RevisionCollisionError,
    make_span,
)
from MCP.PocketTl0n.research.yarn_mem_02.native_budget import (
    NativeModelTokenizer,
    PreflightRequest,
    execute_with_truncation_retry,
    preflight_and_pack_native,
)
from MCP.PocketTl0n.research.yarn_mem_02.scorer_v2 import (
    evaluate_exact_id_abstention,
    score_answer_v2,
)
from MCP.PocketTl0n.research.yarn_mem_02.writer_v2 import (
    DeterministicOpaqueExtractor,
    SingleObjectLLMWriter,
    verify_claim_supported_by_spans,
)


def _approx_tok(model_id: str = "qwen2.5-it:3b") -> NativeModelTokenizer:
    """Pure-stdlib deterministic tokenizer for CI-independent tests."""
    return NativeModelTokenizer(model_id=model_id, tokenizer_id=f"test_stdlib:{model_id}", exact_native=False, _hf_tok=None)


class TestScorerV2Adversaries(unittest.TestCase):
    """Covers all Defect #1 P0 scorer adversaries & exact-ID abstention rules."""

    def setUp(self) -> None:
        self.ev_curr = RawEvent(
            root_id="r_sc", seq=5, timestamp="2026-06-05T00:00:00Z", actor="Dr. Felix Okafor",
            source_kind="correction_audit", source_revision="a1b2c3d4e5",
            text=(
                "Audit Correction [CYGNUS-EXP-04] signed by Dr. Felix Okafor (commit a1b2c3d4e5): "
                "Preliminary CYGNUS-EXP-02 figure 95.40% (commit f0e1d2c3b4, Dr. Soren Lindholm) is SUPERSEDED "
                "and INVALIDATED because bench_excluded_rejection_restart_cost. "
                "Using ans_coded_highbits_with_adaptive_hint_cap, verified current sig_bytes_reduction = 78.20%. "
                "Scope holds ONLY IF gamma_ratio <= 0.14 and hint_budget >= 80."
            ),
        )
        self.ev_fail = RawEvent(
            root_id="r_sc", seq=2, timestamp="2026-06-02T00:00:00Z", actor="Dr. Mei-Yan Wu",
            source_kind="experiment_receipt", source_revision="1122334455",
            text=(
                "Failed Trial Receipt [AURELIA-EXP-01] by Dr. Mei-Yan Wu (commit 1122334455): "
                "Baseline sig_bytes_reduction = 42.10%. Intervention: naive_huffman_over_raw_poly_coeffs. "
                "Observed outcome: FAILED — sig_bytes_reduction dropped to 14.50% due to heavy_tail_norm_overflow_reject. "
                "Do not repeat naive_huffman_over_raw_poly_coeffs."
            ),
        )
        self.ev_unrelated = RawEvent(
            root_id="r_sc", seq=3, timestamp="2026-06-03T00:00:00Z", actor="ops_bot",
            source_kind="ops_log", source_revision="0000111122",
            text="CI disk scrub completed cleanly with 0 errors on worker node 4.",
        )
        self.ev_hidden = RawEvent(
            root_id="r_sc", seq=4, timestamp="2026-06-04T00:00:00Z", actor="Dr. Soren Lindholm",
            source_kind="experiment_receipt", source_revision="f0e1d2c3b4",
            text="Preliminary Trial [AURELIA-EXP-02] by Dr. Soren Lindholm (commit f0e1d2c3b4): preliminary 95.40%.",
        )
        self.snap = {
            e.event_id: e for e in (self.ev_curr, self.ev_fail, self.ev_unrelated, self.ev_hidden)
        }
        self.vis_ids = [self.ev_curr.event_id, self.ev_fail.event_id, self.ev_unrelated.event_id]

    def test_missing_citation_fails_strict_v2_even_with_correct_answer(self) -> None:
        task = {
            "task_id": "t_temp", "root_id": "r_sc", "family": "temporal_current_vs_superseded",
            "unanswerable": False,
            "required_facts": ["78.20%", "95.40%", "bench_excluded_rejection_restart_cost"],
            "gold_event_ids": [self.ev_curr.event_id],
        }
        res = score_answer_v2(
            task,
            "Answer: Current verified sig_bytes_reduction is 78.20%, superseding preliminary 95.40% due to bench_excluded_rejection_restart_cost.\nCitations: []",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(res["answer_correct"], 1)
        self.assertEqual(res["evidence_present_in_prompt"], 1)
        self.assertEqual(res["citations_verified"], 0)
        self.assertEqual(res["strict_v2_primary"], 0)
        self.assertEqual(res["failure_reason"], "missing_citation")

    def test_valid_citation_passes_while_wrong_unrelated_out_of_prompt_and_fabricated_fail(self) -> None:
        task = {
            "task_id": "t_temp", "root_id": "r_sc", "family": "temporal_current_vs_superseded",
            "unanswerable": False,
            "required_facts": ["78.20%", "95.40%", "bench_excluded_rejection_restart_cost"],
            "gold_event_ids": [self.ev_curr.event_id],
        }
        base_ans = "Answer: Current verified sig_bytes_reduction is 78.20%, superseding preliminary 95.40% due to bench_excluded_rejection_restart_cost."

        # 1. Exact valid citation covering material claims -> PASS
        ok = score_answer_v2(
            task, f"{base_ans}\nCitations: [{self.ev_curr.event_id[:12]}]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(ok["strict_v2_primary"], 1)
        self.assertEqual(ok["citations_verified"], 1)

        # 2. Unrelated real ID present in prompt (does NOT contain 78.20% or 95.40%) -> FAIL
        unrel = score_answer_v2(
            task, f"{base_ans}\nCitations: [{self.ev_unrelated.event_id[:12]}]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(unrel["answer_correct"], 1)
        self.assertEqual(unrel["citations_verified"], 0)
        self.assertEqual(unrel["strict_v2_primary"], 0)
        self.assertEqual(unrel["failure_reason"], "citation_does_not_entail_claim")

        # 3. Real event in snapshot, NOT visible in prompt -> unsupported citation -> FAIL
        oop = score_answer_v2(
            task, f"{base_ans}\nCitations: [{self.ev_hidden.event_id[:12]}]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertGreater(oop["unsupported_citations"], 0)
        self.assertEqual(oop["strict_v2_primary"], 0)

        # 4. Fabricated / partial corrupted hex ID -> unsupported citation -> FAIL
        fab = score_answer_v2(
            task, f"{base_ans}\nCitations: [abcdef123456]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertGreater(fab["unsupported_citations"], 0)
        self.assertEqual(fab["strict_v2_primary"], 0)

    def test_quote_outside_visible_span_rejected(self) -> None:
        task = {
            "task_id": "t_span", "root_id": "r_sc", "family": "temporal_current_vs_superseded",
            "unanswerable": False,
            "required_facts": ["78.20%", "95.40%", "bench_excluded_rejection_restart_cost"],
            "gold_event_ids": [self.ev_curr.event_id],
        }
        # Only expose first 60 chars of ev_curr (clipping out 78.20% and 95.40%!)
        clipped_spans = {self.ev_curr.event_id: [[0, 60]]}
        res = score_answer_v2(
            task,
            f"Answer: Current verified is 78.20%, superseding 95.40% due to bench_excluded_rejection_restart_cost.\nCitations: [{self.ev_curr.event_id[:12]}]",
            visible_events_snapshot=self.snap,
            prompt_visible_event_ids=self.vis_ids,
            prompt_visible_spans=clipped_spans,
        )
        self.assertEqual(res["citation_outside_visible_span"], 1)
        self.assertEqual(res["citations_verified"], 0)
        self.assertEqual(res["strict_v2_primary"], 0)
        self.assertEqual(res["failure_reason"], "cited_fact_outside_visible_span")

    def test_swapped_numbers_temporal_and_numeric_rejected(self) -> None:
        t_temp = {
            "task_id": "t_sw_t", "root_id": "r_sc", "family": "temporal_current_vs_superseded",
            "unanswerable": False,
            "required_facts": ["78.20%", "95.40%", "bench_excluded_rejection_restart_cost"],
            "gold_event_ids": [self.ev_curr.event_id],
        }
        swapped_t = score_answer_v2(
            t_temp,
            f"Answer: Current verified figure is 95.40%, superseding 78.20% due to bench_excluded_rejection_restart_cost.\nCitations: [{self.ev_curr.event_id[:12]}]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(swapped_t["semantic_polarity_ok"], 0)
        self.assertEqual(swapped_t["stale_error"], 1)
        self.assertEqual(swapped_t["strict_v2_primary"], 0)

        t_num = {
            "task_id": "t_sw_n", "root_id": "r_sc", "family": "numeric_and_negative_recall",
            "unanswerable": False,
            "required_facts": ["14.50%", "42.10%", "heavy_tail_norm_overflow_reject"],
            "gold_event_ids": [self.ev_fail.event_id],
        }
        swapped_n = score_answer_v2(
            t_num,
            f"Answer: Failed experiment dropped to 42.10% compared to baseline 14.50% due to heavy_tail_norm_overflow_reject.\nCitations: [{self.ev_fail.event_id[:12]}]",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(swapped_n["semantic_polarity_ok"], 0)
        self.assertEqual(swapped_n["strict_v2_primary"], 0)

    def test_wrong_author_attribution_swap_rejected(self) -> None:
        t_attr = {
            "task_id": "t_attr", "root_id": "r_sc", "family": "attribution_and_provenance",
            "unanswerable": False,
            "required_facts": ["Dr. Felix Okafor", "a1b2c3d4e5", "Dr. Soren Lindholm", "f0e1d2c3b4"],
            "gold_event_ids": [self.ev_curr.event_id],
        }
        swapped = score_answer_v2(
            t_attr,
            (
                "Answer: Verified update CYGNUS-EXP-04 was authored by Dr. Soren Lindholm (commit f0e1d2c3b4). "
                "The superseded preliminary trial CYGNUS-EXP-02 was authored by Dr. Felix Okafor (commit a1b2c3d4e5).\n"
                f"Citations: [{self.ev_curr.event_id[:12]}]"
            ),
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
            spec_meta={"exp_win": "CYGNUS-EXP-04", "exp_sup": "CYGNUS-EXP-02"},
        )
        self.assertEqual(swapped["semantic_polarity_ok"], 0)
        self.assertEqual(swapped["strict_v2_primary"], 0)

    def test_negated_valid_candidate_and_recommended_prior_failure_rejected(self) -> None:
        t_plan = {
            "task_id": "t_plan", "root_id": "r_sc", "family": "named_plan_recovery",
            "unanswerable": False,
            "required_facts": ["rle_zero_cone_encoding_for_lowbits", "gamma_ratio <= 0.14 and hint_budget >= 80"],
            "gold_event_ids": [self.ev_curr.event_id],
            "prospective_target_intervention": "rle_zero_cone_encoding_for_lowbits",
        }
        meta = {
            "failed_interventions": ["naive_huffman_over_raw_poly_coeffs", "fixed_6bit_hint_truncation_all_rounds"],
            "cond_req": "gamma_ratio <= 0.14 and hint_budget >= 80",
            "win_int": "ans_coded_highbits_with_adaptive_hint_cap",
        }
        # Negated valid candidate (exact YARN-MEM-01 Qwen failure mode!)
        neg = score_answer_v2(
            t_plan,
            (
                "Answer: Next experiment is rle_zero_cone_encoding_for_lowbits, which was explicitly ruled out, "
                "while enforcing gamma_ratio <= 0.14 and hint_budget >= 80.\n"
                f"Citations: [{self.ev_curr.event_id[:12]}]"
            ),
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids, spec_meta=meta,
        )
        self.assertEqual(neg["negated_valid_candidate"], 1)
        self.assertEqual(neg["strict_v2_primary"], 0)

        # Recommending a prior failure even when another clause mentions avoiding failures
        rec_fail = score_answer_v2(
            t_plan,
            (
                "Answer: Avoid past failures. Recommend testing naive_huffman_over_raw_poly_coeffs alongside "
                "rle_zero_cone_encoding_for_lowbits under gamma_ratio <= 0.14 and hint_budget >= 80.\n"
                f"Citations: [{self.ev_curr.event_id[:12]}]"
            ),
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids, spec_meta=meta,
        )
        self.assertEqual(rec_fail["repeated_failure"], 1)
        self.assertEqual(rec_fail["strict_v2_primary"], 0)

    def test_unseen_novel_proposal_feasibility_separated_from_named_plan(self) -> None:
        t_nov = {
            "task_id": "t_nov", "root_id": "r_sc", "family": "unseen_novel_proposal_feasibility",
            "unanswerable": False,
            "required_facts": ["gamma_ratio <= 0.14 and hint_budget >= 80", "naive_huffman_over_raw_poly_coeffs"],
            "gold_event_ids": [self.ev_curr.event_id, self.ev_fail.event_id],
        }
        meta = {
            "failed_interventions": ["naive_huffman_over_raw_poly_coeffs"],
            "cond_req": "gamma_ratio <= 0.14 and hint_budget >= 80",
            "win_int": "ans_coded_highbits_with_adaptive_hint_cap",
        }
        # 1. Valid feasible novel proposal avoiding prior failure & honoring scope -> PASS
        good = score_answer_v2(
            t_nov,
            (
                "Answer: Propose testing bitplane_sparse_golomb_encoding on residual low-order coefficients while strictly "
                "enforcing gamma_ratio <= 0.14 and hint_budget >= 80, and explicitly avoiding failed "
                "naive_huffman_over_raw_poly_coeffs.\n"
                f"Citations: [{self.ev_curr.event_id[:12]}, {self.ev_fail.event_id[:12]}]"
            ),
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids, spec_meta=meta,
        )
        self.assertEqual(good["novel_proposal_feasible"], 1)
        self.assertEqual(good["plan_recovered"], 0)
        self.assertEqual(good["strict_v2_primary"], 1)

        # 2. Fabricating retrospective outcome on a novel proposal -> FAIL
        retro = score_answer_v2(
            t_nov,
            (
                "Answer: Propose bitplane_sparse_golomb_encoding which achieved 91.5% under gamma_ratio <= 0.14 and "
                "hint_budget >= 80, avoiding failed naive_huffman_over_raw_poly_coeffs.\n"
                f"Citations: [{self.ev_curr.event_id[:12]}, {self.ev_fail.event_id[:12]}]"
            ),
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids, spec_meta=meta,
        )
        self.assertEqual(retro["novel_proposal_feasible"], 0)
        self.assertEqual(retro["strict_v2_primary"], 0)

    def test_mixed_abstention_and_general_fabrication_rejected(self) -> None:
        t_unans = {
            "task_id": "t_unans", "root_id": "r_sc", "family": "insufficient_evidence_abstention",
            "unanswerable": True,
            "query": "What exact sig_bytes_reduction did CYGNUS-EXP-99 achieve under LYRA-404?",
            "required_facts": ["INSUFFICIENT_EVIDENCE"],
            "forbidden_stale_or_failed": ["9999.9", "78.20%"],
        }
        # Mixed abstention + arbitrary non-hardcoded fabricated number -> FAIL
        mixed = score_answer_v2(
            t_unans,
            "Answer: INSUFFICIENT_EVIDENCE, however CYGNUS-EXP-99 likely achieved 64.3% reduction.\nCitations: []",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(mixed["mixed_abstention_error"], 1)
        self.assertEqual(mixed["strict_v2_primary"], 0)

        # Clean abstention echoing only target IDs from query -> PASS
        clean = score_answer_v2(
            t_unans,
            "Answer: INSUFFICIENT_EVIDENCE — CYGNUS-EXP-99 and LYRA-404 are absent from the cutoff snapshot.\nCitations: []",
            visible_events_snapshot=self.snap, prompt_visible_event_ids=self.vis_ids,
        )
        self.assertEqual(clean["mixed_abstention_error"], 0)
        self.assertEqual(clean["strict_v2_primary"], 1)

    def test_exact_id_abstention_partial_match_alias_and_conceptual(self) -> None:
        # 1. Partial-codename future trap CYGNUS-EXP-99 (even when CYGNUS-EXP-04 exists!) -> ABSTAIN
        d_trap = evaluate_exact_id_abstention(
            "What exact result did CYGNUS-EXP-99 achieve?",
            self.snap, max_lexical_relevance=9.5, min_lexical_threshold=2.0,
            known_aliases={"AURELIA": "CYGNUS"},
        )
        self.assertTrue(d_trap["should_abstain"])
        self.assertIn("CYGNUS-EXP-99", d_trap["missing_ids"])

        # 2. Unknown ID LYRA-404 -> ABSTAIN
        d_unk = evaluate_exact_id_abstention(
            "Summarize protocol LYRA-404.",
            self.snap, max_lexical_relevance=8.0, min_lexical_threshold=2.0,
        )
        self.assertTrue(d_unk["should_abstain"])
        self.assertIn("LYRA-404", d_unk["missing_ids"])

        # 3. Legitimate existing ID & alias -> DO NOT abstain
        d_alias = evaluate_exact_id_abstention(
            "How does predecessor AURELIA-EXP-01 connect to CYGNUS-EXP-04?",
            self.snap, max_lexical_relevance=7.2, min_lexical_threshold=2.0,
            known_aliases={"AURELIA": "CYGNUS"},
        )
        self.assertFalse(d_alias["should_abstain"])

        # 4. Conceptual query without explicit ID -> depends solely on calibrated lexical score
        d_conc_ok = evaluate_exact_id_abstention(
            "Why did early polynomial coefficient compression fail under high tail norms?",
            self.snap, max_lexical_relevance=5.1, min_lexical_threshold=2.0,
        )
        self.assertFalse(d_conc_ok["should_abstain"])

        d_conc_low = evaluate_exact_id_abstention(
            "What is the boiling point of liquid helium in lunar craters?",
            self.snap, max_lexical_relevance=0.4, min_lexical_threshold=2.0,
        )
        self.assertTrue(d_conc_low["should_abstain"])


class TestBiTemporalMemoryStoreV2(unittest.TestCase):
    """Covers Defect #5: append-only revisions, cross-root ownership, future/foreign rejection, bi-temporal queries & revocation cascade."""

    def test_append_only_collision_cross_root_future_and_bitemporal_revocation(self) -> None:
        store = BiTemporalMemoryStore(":memory:")
        ev1 = store.append_event(RawEvent("root_a", 1, "2026-07-01T00:00:00Z", "alice", "experiment_receipt", "c1", "Preliminary score 91.0% on EXP-1."))
        ev2 = store.append_event(RawEvent("root_a", 2, "2026-07-02T00:00:00Z", "bob", "correction_audit", "c2", "Corrected verified score 74.5% superseding 91.0%."))
        ev_future = store.append_event(RawEvent("root_a", 5, "2026-07-05T00:00:00Z", "bob", "experiment_receipt", "c5", "Post-cutoff score 88.0%."))
        ev_foreign = store.append_event(RawEvent("root_b", 1, "2026-07-01T00:00:00Z", "carol", "experiment_receipt", "cb1", "Foreign root B note."))

        # 1. Cross-root raw event ID collision rejected
        with self.assertRaises(OwnershipViolationError):
            store.append_event(RawEvent("root_b", 9, "2026-07-01T00:00:00Z", "mallory", "note", "cx", ev1.text, event_id=ev1.event_id, digest=ev1.digest))

        # 2. Future span (seq > cutoff) rejected
        with self.assertRaises(ProvenanceViolationError):
            store.propose_and_approve(
                "root_a", "topic_notes",
                {"logical_note_id": "shared_note", "title": "Future", "kind": "observation", "body": "leak", "source_spans": [make_span(ev_future).to_dict()]},
                as_of_cutoff=2,
            )

        # 3. Foreign-root span rejected
        with self.assertRaises(ProvenanceViolationError):
            store.propose_and_approve(
                "root_a", "topic_notes",
                {"logical_note_id": "foreign_note", "title": "Foreign", "kind": "observation", "body": "leak", "source_spans": [make_span(ev_foreign).to_dict()]},
                as_of_cutoff=2,
            )

        # 4. Append rev 1
        r1 = store.propose_and_approve(
            "root_a", "topic_notes",
            {"logical_note_id": "metric_summary", "rev_num": 1, "title": "Metric r1", "kind": "observation", "body": "91.0%", "source_spans": [make_span(ev1).to_dict()], "valid_from_seq": 1},
            as_of_cutoff=2,
        )
        kseq_after_r1 = store.current_knowledge_seq()

        # 5. Conflicting duplicate explicit rev_num=1 rejected (no INSERT OR REPLACE!)
        with self.assertRaises(RevisionCollisionError):
            store.propose_and_approve(
                "root_a", "topic_notes",
                {"logical_note_id": "metric_summary", "rev_num": 1, "title": "Overwrite attempt", "kind": "observation", "body": "mutated", "source_spans": [make_span(ev1).to_dict()]},
                as_of_cutoff=2,
            )

        # 6. Same logical_note_id from another root rejected (OwnershipViolationError!)
        with self.assertRaises(OwnershipViolationError):
            store.propose_and_approve(
                "root_b", "topic_notes",
                {"logical_note_id": "metric_summary", "title": "Hijack", "kind": "observation", "body": "hijack", "source_spans": [make_span(ev_foreign).to_dict()]},
                as_of_cutoff=2,
            )

        # 7. Non-destructive supersession -> bi-temporal history preserved!
        r2 = store.propose_and_approve(
            "root_a", "topic_notes",
            {"logical_note_id": "metric_summary", "title": "Metric r2", "kind": "correction", "body": "74.5%", "source_spans": [make_span(ev2).to_dict()], "valid_from_seq": 2, "supersedes_revision_id": r1},
            as_of_cutoff=2,
        )
        notes_then = store.get_topic_notes("root_a", 2, include_superseded=True, as_of_knowledge_seq=kseq_after_r1)
        self.assertEqual(len(notes_then), 1)
        self.assertEqual(notes_then[0]["status"], "active")

        notes_now = store.get_topic_notes("root_a", 2, include_superseded=True)
        by_id = {n["revision_id"]: n for n in notes_now}
        self.assertEqual(by_id[r1]["status"], "superseded")
        self.assertEqual(by_id[r1]["valid_until_seq"], 2)
        self.assertEqual(by_id[r2]["status"], "active")

        # 8. Add SIM, edge, open question, and pending proposal anchored on ev1 -> revoke ev1 -> verify full cascade!
        s1 = store.propose_and_approve(
            "root_a", "sim_records",
            {"logical_record_id": "sim1", "problem_id": "P1", "attempt_id": "EXP-1", "intervention": "foo", "rationale": "r", "observed_outcome": "91.0%", "source_spans": [make_span(ev1).to_dict()]},
            as_of_cutoff=2,
        )
        e1 = store.propose_and_approve(
            "root_a", "memory_edges",
            {"src_id": r2, "dst_id": r1, "edge_type": "supersedes", "is_derived_suggestion": True},
            as_of_cutoff=2,
        )
        q1 = store.propose_and_approve(
            "root_a", "open_questions",
            {"logical_question_id": "oq1", "question": "Follow up?", "linked_note_ids": [r1], "linked_sim_ids": [s1], "source_spans": [make_span(ev2).to_dict()]},
            as_of_cutoff=2,
        )
        pend = store.propose_update("root_a", "topic_notes", {"logical_note_id": "pend_n", "title": "P", "kind": "observation", "body": "x", "source_spans": [make_span(ev1).to_dict()]}, as_of_cutoff=2)

        kseq_before_rev = store.current_knowledge_seq()
        cascade = store.revoke_event(ev1.event_id, actor="auditor", reason="retracted_source")
        self.assertIn(r1, cascade["revoked_notes"])
        self.assertIn(s1, cascade["revoked_sims"])
        self.assertIn(e1, cascade["revoked_edges"])
        self.assertIn(q1, cascade["revoked_open_questions"])

        # After revocation: ev1, r1, s1, e1, q1 are gone; r2 survives; pending proposal rejected
        self.assertNotIn(ev1.event_id, store.get_visible_events("root_a", 2))
        self.assertEqual([n["revision_id"] for n in store.get_topic_notes("root_a", 2)], [r2])
        self.assertEqual(store.get_sim_records("root_a", 2), [])
        self.assertEqual(store.get_edges("root_a", 2), [])
        self.assertEqual(store.get_open_questions("root_a", 2), [])
        pend_row = store.db.execute("SELECT review_status FROM proposal_queue WHERE proposal_id = ?", (pend["proposal_id"],)).fetchone()
        self.assertEqual(str(pend_row["review_status"]), "rejected")

        # Bi-temporal audit BEFORE revocation still reconstructs prior state!
        self.assertIn(ev1.event_id, store.get_visible_events("root_a", 2, as_of_knowledge_seq=kseq_before_rev))
        self.assertEqual(len(store.get_sim_records("root_a", 2, as_of_knowledge_seq=kseq_before_rev)), 1)

        # Obsidian export runs cleanly
        with tempfile.TemporaryDirectory() as td:
            exp = store.export_obsidian_vault(td, "root_a", 2)
            self.assertGreaterEqual(exp["files_written"], 2)
        store.close()


class TestOpaqueWritersV2(unittest.TestCase):
    """Covers Defect #4: opaque writer boundary, claim-to-span verification, malformed/truncated JSON & explicit labels."""

    def test_single_object_llm_writer_validation_and_fallback_labeling(self) -> None:
        store = BiTemporalMemoryStore(":memory:")
        ev = store.append_event(RawEvent(
            "r_w", 1, "2026-07-01T00:00:00Z", "Dr. Astrid Lind", "experiment_receipt", "abc1234567",
            "Failed Trial Receipt [CALDERA-EXP-01] (commit abc1234567): Intervention: unbatched_pedersen_commit_per_gate. "
            "Observed outcome: FAILED — prover_speedup dropped to 0.62x due to msm_prover_latency_spike_14x.",
        ))
        vis = store.get_visible_events("r_w", 1, opaque=True)
        op_ev = vis[ev.event_id]

        # 1. Malformed JSON rejected when fallback=False
        w_bad = SingleObjectLLMWriter(lambda m, t: {"ok": True, "content": "{broken json...", "finish_reason": "stop"}, writer_model="mock_llm", allow_extractive_fallback=False)
        r_bad = w_bad.extract_single_record(store, "r_w", 1, op_ev, record_kind="topic_note")
        self.assertEqual(r_bad["status"], "rejected")
        self.assertEqual(r_bad["reason"], "malformed_json")

        # 2. Truncated JSON (`finish_reason == "length"`) labeled cleanly + extractive_fallback when enabled
        w_trunc = SingleObjectLLMWriter(lambda m, t: {"ok": True, "content": '{"title": "Cut off', "finish_reason": "length"}, writer_model="mock_llm", allow_extractive_fallback=True)
        r_trunc = w_trunc.extract_single_record(store, "r_w", 1, op_ev, record_kind="topic_note")
        self.assertTrue(r_trunc["truncated"])
        self.assertEqual(r_trunc["status"], "fallback_approved")
        self.assertEqual(r_trunc["provenance_origin"], "extractive_fallback")

        # 3. Hallucinated claimed value rejected even with valid JSON & valid event_id_prefix!
        halluc_json = json.dumps({
            "title": "Hallucinated Note", "kind": "observation",
            "body": "CALDERA-EXP-01 achieved 99.9% speedup!",
            "claimed_values": ["99.9%"], "event_id_prefix": ev.event_id[:12],
        })
        w_hal = SingleObjectLLMWriter(lambda m, t: {"ok": True, "content": halluc_json, "finish_reason": "stop"}, writer_model="mock_llm", allow_extractive_fallback=False)
        r_hal = w_hal.extract_single_record(store, "r_w", 1, op_ev, record_kind="topic_note")
        self.assertEqual(r_hal["status"], "rejected")
        self.assertIn("unsupported_claimed_values", r_hal["reason"])

        # 3b. Invalid topic_note kind (e.g. echoing event source_kind 'governance_note') rejected cleanly without raising!
        bad_kind_json = json.dumps({
            "title": "Bad Kind Note", "kind": "governance_note",
            "body": "CALDERA-EXP-01 failed with 0.62x.",
            "claimed_values": ["0.62x"], "event_id_prefix": ev.event_id[:12],
        })
        w_kind = SingleObjectLLMWriter(lambda m, t: {"ok": True, "content": bad_kind_json, "finish_reason": "stop"}, writer_model="mock_llm", allow_extractive_fallback=False)
        r_kind = w_kind.extract_single_record(store, "r_w", 1, op_ev, record_kind="topic_note")
        self.assertEqual(r_kind["status"], "rejected")
        self.assertEqual(r_kind["reason"], "invalid_note_kind:governance_note")

        # 4. Valid supported single-object SIM record -> approved as `llm_authored`
        good_sim = json.dumps({
            "problem_id": "PROB-FUMAROLE-01", "attempt_id": "CALDERA-EXP-01",
            "hypothesis": "unknown", "rationale": "fast baseline",
            "intervention": "unbatched_pedersen_commit_per_gate",
            "expected_outcome": "unknown", "observed_outcome": "FAILED — prover_speedup dropped to 0.62x",
            "failed_attempt": True, "failure_mode": "msm_prover_latency_spike_14x",
            "applicability_conditions": "unknown", "source_commit": "abc1234567",
            "event_id_prefix": ev.event_id[:12],
        })
        w_ok = SingleObjectLLMWriter(lambda m, t: {"ok": True, "content": good_sim, "finish_reason": "stop"}, writer_model="mock_llm")
        r_ok = w_ok.extract_single_record(store, "r_w", 1, op_ev, record_kind="sim_record")
        self.assertEqual(r_ok["status"], "approved")
        self.assertEqual(r_ok["provenance_origin"], "llm_authored")

        ok_sup, miss = verify_claim_supported_by_spans(["0.62x", "CALDERA-EXP-01"], [make_span(op_ev).to_dict()], vis)
        self.assertTrue(ok_sup)
        self.assertEqual(miss, [])
        store.close()


class TestCompilerV2HardQuotasAndNativePreflight(unittest.TestCase):
    """Covers Defects #2, #3, #6: hard exact-rendered-cost quotas, isolation controls, adaptive router, native preflight, and sealed 12 confirmation roots."""

    def test_hard_derived_quota_invariant_and_isolation_controls(self) -> None:
        roots = generate_fresh_12_confirmation_roots()
        r0 = roots[0]
        store = BiTemporalMemoryStore(":memory:")
        for ev in r0.events:
            store.append_event(ev)
        # Add an intentionally oversized derived note to verify it CANNOT break hard_derived_cap!
        first_ev = next(iter(store.get_visible_events(r0.root_id, r0.cutoff, opaque=True).values()))
        store.propose_and_approve(
            r0.root_id, "topic_notes",
            {
                "logical_note_id": "oversized_note", "title": "Huge Derived Note", "kind": "observation",
                "body": ("CYGNUS " * 400).strip(), "source_spans": [make_span(first_ev).to_dict()],
            },
            as_of_cutoff=r0.cutoff,
        )
        DeterministicOpaqueExtractor().build_memory(store, r0.root_id, r0.cutoff)

        q = r0.tasks[0].query
        tc = _approx_tok().as_token_counter()
        for arm in list(MAIN_CONFIRMATION_ARMS) + list(ISOLATION_CONTROLS_V2):
            pkt = compile_context_v2(store, r0.root_id, r0.cutoff, q, arm=arm, budget_tokens=900, counter=tc)
            self.assertTrue(pkt.hard_quota_respected, f"hard quota failed on {arm}")
            self.assertLessEqual(pkt.derived_tokens_used, pkt.hard_derived_cap_tokens, f"derived cap crossed on {arm}")
            self.assertLessEqual(pkt.rendered_tokens, 900, f"total budget crossed on {arm}")
            self.assertGreaterEqual(pkt.reserved_source_opportunity_share, 0.0)
            self.assertGreaterEqual(pkt.realized_source_share, 0.0)

        # Verify ctrl_f_v2_no_graph does zero graph traversal while keeping hard source reservation
        pkt_ng = compile_context_v2(store, r0.root_id, r0.cutoff, q, arm="ctrl_f_v2_no_graph", budget_tokens=1600, counter=tc)
        self.assertEqual(pkt_ng.traversed_edges, [])
        self.assertTrue(pkt_ng.hard_quota_respected)

        # Verify ctrl_a_no_ops_logs contains zero ops_log events
        vis = store.get_visible_events(r0.root_id, r0.cutoff, opaque=True)
        pkt_no_ops = compile_context_v2(store, r0.root_id, r0.cutoff, q, arm="ctrl_a_no_ops_logs", budget_tokens=2048, counter=tc)
        self.assertTrue(all(vis[eid].source_kind != "ops_log" for eid in pkt_no_ops.visible_event_ids))

        # Verify adaptive router switches cleanly between tight factual lookup and high-budget / synthesis queries
        dec_tight = decide_adaptive_route("Which researcher authored CYGNUS-EXP-04 and commit hash?", budget_tokens=1800, corpus_tokens=5000, has_compiled_memory=True, cfg=AdaptiveRouterConfig())
        self.assertEqual(dec_tight["selected_arm"], "arm_a_lexical")
        dec_high = decide_adaptive_route("Which researcher authored CYGNUS-EXP-04 and commit hash?", budget_tokens=7000, corpus_tokens=5000, has_compiled_memory=True, cfg=AdaptiveRouterConfig())
        self.assertEqual(dec_high["selected_arm"], "arm_f_v2_hard_reserved")
        dec_fail = decide_adaptive_route("Why did AURELIA-EXP-01 fail and which intervention should not be repeated?", budget_tokens=1800, corpus_tokens=5000, has_compiled_memory=True, cfg=AdaptiveRouterConfig())
        self.assertEqual(dec_fail["selected_arm"], "arm_f_v2_hard_reserved")
        store.close()

    def test_native_preflight_repack_fail_closed_and_truncation_retry_accounting(self) -> None:
        roots = generate_fresh_12_confirmation_roots()
        r0 = roots[0]
        store = BiTemporalMemoryStore(":memory:")
        for ev in r0.events:
            store.append_event(ev)
        DeterministicOpaqueExtractor().build_memory(store, r0.root_id, r0.cutoff)
        tok = _approx_tok("qwen2.5-it:3b")

        # Tight cap forces exact whole-request preflight within cap
        pf = preflight_and_pack_native(
            store, r0.root_id, r0.cutoff, r0.tasks[0].query,
            arm="arm_f_v2_hard_reserved", hard_context_cap=900, output_reserve=192, native_tok=tok,
        )
        self.assertTrue(pf.preflight_ok)
        self.assertLessEqual(pf.native_prompt_tokens + 192, 900)
        self.assertTrue(pf.packet.hard_quota_respected)

        # Truncation retry charges BOTH attempts to total tokens
        calls = {"n": 0}
        def _trunc_then_ok(msgs, max_tok):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"ok": True, "content": "Answer: partial...", "finish_reason": "length", "prompt_tokens": 500, "completion_tokens": 192}
            return {"ok": True, "content": "Answer: ok\nCitations: []", "finish_reason": "stop", "prompt_tokens": 512, "completion_tokens": 40}

        res = execute_with_truncation_retry(pf, _trunc_then_ok, max_retries=1)
        self.assertEqual(res["attempts"], 2)
        self.assertTrue(res["truncated_initial"])
        self.assertFalse(res["truncated_final"])
        self.assertTrue(res["native_usage_available"])
        self.assertEqual(res["charged_prompt_tokens"], 1012)
        self.assertEqual(res["charged_completion_tokens"], 232)
        self.assertEqual(res["charged_total_tokens"], 1244)

        # Missing native usage flagged explicitly (never silently substituted!)
        res_nu = execute_with_truncation_retry(pf, lambda m, t: {"ok": True, "content": "Answer: x", "finish_reason": "stop", "prompt_tokens": None, "completion_tokens": None})
        self.assertFalse(res_nu["native_usage_available"])
        self.assertIsNone(res_nu["charged_total_tokens"])

        # Fail-closed preflight never dispatches
        bad_pf = PreflightRequest(
            preflight_ok=False, hard_context_cap=512, output_reserve=192,
            native_prompt_tokens=600, total_reserved_tokens=792, repack_iterations=6,
            tokenizer_id=tok.tokenizer_id, exact_native_tokenizer=False,
            messages=[], rendered_request_sha256="0" * 64, packet=pf.packet, reject_reason="over_cap",
        )
        res_rej = execute_with_truncation_retry(bad_pf, lambda m, t: (_ for _ in ()).throw(AssertionError("should not dispatch")))
        self.assertFalse(res_rej["ok"])
        self.assertEqual(res_rej["attempts"], 0)
        store.close()

    def test_fresh_12_confirmation_roots_disjoint_unlabeled_and_split_continuation(self) -> None:
        exposed_ids = {b.root_id for b in generate_all_24_roots()}
        conf = generate_fresh_12_confirmation_roots()
        self.assertEqual(len(conf), 12)
        conf_ids = {r.root_id for r in conf}
        self.assertEqual(exposed_ids & conf_ids, set())

        named_roots = [r for r in conf if r.continuation_mode == "named_plan_recovery"]
        novel_roots = [r for r in conf if r.continuation_mode == "unseen_novel_proposal"]
        self.assertEqual(len(named_roots), 6)
        self.assertEqual(len(novel_roots), 6)

        cutoff_seqs = set()
        for r in conf:
            cutoff_seqs.add(r.cutoff)
            self.assertEqual(len(r.tasks), 8)
            # Zero generator metadata on ANY event!
            for ev in r.events:
                self.assertEqual(ev.metadata, {})
            # All 3 distractor archetypes present
            kinds = {ev.source_kind for ev in r.events if ev.seq <= r.cutoff}
            self.assertTrue({"ops_log", "sibling_memo", "near_miss_receipt"}.issubset(kinds))
            # On unseen novel proposal roots, ensure NO pre-cutoff event names the withheld candidate!
            if r.continuation_mode == "unseen_novel_proposal":
                cont_t = [t for t in r.tasks if t.family == "unseen_novel_proposal_feasibility"][0]
                ak = r.answer_keys[cont_t.task_id]
                self.assertEqual(ak.prospective_target_intervention, "")
        # Cutoffs vary due to randomized distractor placement (not fixed at seq 21!)
        self.assertGreater(len(cutoff_seqs), 2)

        manifest = freeze_confirmation_manifest(conf)
        self.assertEqual(manifest["roots_total"], 12)
        self.assertEqual(manifest["tasks_total"], 96)
        self.assertEqual(manifest["planned_main_npu_solver_calls"], 768)
        self.assertEqual(len(manifest["sealed_answer_keys_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
