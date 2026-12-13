"""Comprehensive pure-stdlib unit tests for YARN-MEM-01 longitudinal research memory & gym."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

try:
    from .research.yarn_mem_01.compiler import (
        PHASE2_STRATEGIES,
        PRIMARY_ARMS,
        SECONDARY_CONTROLS,
        TokenCounter,
        compile_context,
        protect_and_fold_text,
    )
    from .research.yarn_mem_01.evaluator import (
        holm_bonferroni_adjust,
        paired_root_comparison,
        score_generated_answer,
        score_packet_proxy,
    )
    from .research.yarn_mem_01.gym_yarn_mem import (
        TASK_FAMILIES,
        freeze_gym_manifest,
        generate_all_24_roots,
        ingest_root_and_build_deterministic_memory,
    )
    from .research.yarn_mem_01.memory_store import (
        RawEvent,
        ResearchMemoryStore,
        SourceSpan,
        make_span,
        verify_span_against_snapshot,
    )
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.research.yarn_mem_01.compiler import (  # type: ignore[no-redef]
        PHASE2_STRATEGIES,
        PRIMARY_ARMS,
        SECONDARY_CONTROLS,
        TokenCounter,
        compile_context,
        protect_and_fold_text,
    )
    from MCP.PocketTl0n.research.yarn_mem_01.evaluator import (  # type: ignore[no-redef]
        holm_bonferroni_adjust,
        paired_root_comparison,
        score_generated_answer,
        score_packet_proxy,
    )
    from MCP.PocketTl0n.research.yarn_mem_01.gym_yarn_mem import (  # type: ignore[no-redef]
        TASK_FAMILIES,
        freeze_gym_manifest,
        generate_all_24_roots,
        ingest_root_and_build_deterministic_memory,
    )
    from MCP.PocketTl0n.research.yarn_mem_01.memory_store import (  # type: ignore[no-redef]
        RawEvent,
        ResearchMemoryStore,
        SourceSpan,
        make_span,
        verify_span_against_snapshot,
    )


def _approx_tok() -> TokenCounter:
    return TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)


class TestYarnMem01StoreAndProvenance(unittest.TestCase):
    def setUp(self) -> None:
        self.store = ResearchMemoryStore(":memory:")
        self.ev1 = self.store.append_event(
            RawEvent("root-a", 1, "2026-01-01T00:00:00Z", "Dr. A", "experiment_receipt", "abc1111", "Trial 1 failed; 0/12 exact matches with λ🙂 marker.")
        )
        self.ev2 = self.store.append_event(
            RawEvent("root-a", 2, "2026-01-02T00:00:00Z", "Dr. B", "correction_audit", "def2222", "Correction: Trial 1 used stale cache; verified 9/12.")
        )
        self.ev_future = self.store.append_event(
            RawEvent("root-a", 4, "2026-01-05T00:00:00Z", "Dr. B", "experiment_receipt", "fut4444", "Future event strictly after cutoff 2.")
        )
        self.ev_other = self.store.append_event(
            RawEvent("root-b", 1, "2026-01-01T00:00:00Z", "Dr. C", "experiment_receipt", "oth9999", "Foreign root evidence.")
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_immutable_spans_cutoff_isolation_and_unicode(self) -> None:
        snap = self.store.get_visible_events("root-a", cutoff=2)
        self.assertEqual(set(snap.keys()), {self.ev1.event_id, self.ev2.event_id})
        self.assertNotIn(self.ev_future.event_id, snap)
        self.assertNotIn(self.ev_other.event_id, snap)

        # Unicode codepoint slice verification
        idx = self.ev1.text.index("λ🙂")
        sp_uni = make_span(self.ev1, idx, idx + 2)
        self.assertEqual(sp_uni.quote, "λ🙂")
        self.assertTrue(verify_span_against_snapshot(sp_uni, snap))

        # Tamper, bool offset, future, and foreign-root rejections
        self.assertFalse(verify_span_against_snapshot(SourceSpan(self.ev1.event_id, self.ev1.digest, True, 5, self.ev1.text[1:5]), snap))  # type: ignore[arg-type]
        self.assertFalse(verify_span_against_snapshot(SourceSpan(self.ev1.event_id, self.ev1.digest, 0, 5, "WRONG"), snap))
        self.assertFalse(verify_span_against_snapshot(make_span(self.ev_future), snap))
        self.assertFalse(verify_span_against_snapshot(make_span(self.ev_other), snap))

        # Reject conflicting overwrite of same event_id
        with self.assertRaises(ValueError):
            self.store.append_event(
                RawEvent(
                    "root-a", 1, "2026-01-01T00:00:00Z", "Dr. A", "experiment_receipt", "abc1111",
                    "Tampered text", event_id=self.ev1.event_id,
                )
            )

    def test_proposal_queue_and_transitive_revocation(self) -> None:
        # Unapproved proposal must not appear in canonical reads
        p1 = self.store.propose_update(
            "root-a", "topic_notes",
            {
                "note_id": "n_fail",
                "title": "Failed Trial 1",
                "kind": "observation",
                "body": "Trial 1 failed 0/12.",
                "source_spans": [make_span(self.ev1).to_dict()],
            },
            as_of_cutoff=2,
        )
        self.assertEqual(len(self.store.get_topic_notes("root-a", 2)), 0)

        # Reject silent elevation of proposed_only to observation
        p_bad = self.store.propose_update(
            "root-a", "topic_notes",
            {
                "note_id": "n_bad",
                "title": "Silent upgrade",
                "kind": "observation",
                "proposed_only": True,
                "body": "Unverified",
                "source_spans": [make_span(self.ev1).to_dict()],
            },
            as_of_cutoff=2,
        )
        with self.assertRaises(ValueError):
            self.store.review_proposal(p_bad["proposal_id"], approve=True)

        # Reject future-event reference inside cutoff=2 proposal
        p_fut = self.store.propose_update(
            "root-a", "topic_notes",
            {
                "note_id": "n_fut",
                "title": "Leak",
                "kind": "observation",
                "body": "Leaked future.",
                "source_spans": [make_span(self.ev_future).to_dict()],
            },
            as_of_cutoff=2,
        )
        with self.assertRaises(ValueError):
            self.store.review_proposal(p_fut["proposal_id"], approve=True)

        # Approve valid note, SIM record, edge, and open question
        self.store.review_proposal(p1["proposal_id"], approve=True)
        n2_id = self.store.propose_and_approve(
            "root-a", "topic_notes",
            {
                "note_id": "n_corr",
                "revision": 2,
                "title": "Correction",
                "kind": "correction",
                "body": "Supersedes Trial 1.",
                "supersedes": "n_fail",
                "source_spans": [make_span(self.ev2).to_dict()],
            },
            as_of_cutoff=2,
        )
        sim_id = self.store.propose_and_approve(
            "root-a", "sim_records",
            {
                "record_id": "sim_1",
                "problem_id": "P1",
                "attempt_id": "A1",
                "hypothesis": "Cache helps",
                "rationale": "Fastest test",
                "intervention": "bypass_cache",
                "expected_outcome": "12/12",
                "observed_outcome": "0/12 failed",
                "failed_attempt": True,
                "failure_mode": "stale_cache",
                "applicability_conditions": "fresh_cache == true",
                "source_spans": [make_span(self.ev1).to_dict()],
                "verification_status": "failed_verified",
            },
            as_of_cutoff=2,
        )
        edge_id = self.store.propose_and_approve(
            "root-a", "memory_edges",
            {"src_id": n2_id, "dst_id": sim_id, "edge_type": "explains_failure_of", "is_derived_suggestion": True, "rationale": "linked"},
            as_of_cutoff=2,
        )
        oq_id = self.store.propose_and_approve(
            "root-a", "open_questions",
            {"question_id": "oq_1", "question": "Next step?", "linked_sim_ids": [sim_id], "source_spans": [make_span(self.ev2).to_dict()]},
            as_of_cutoff=2,
        )
        self.assertEqual(len(self.store.get_topic_notes("root-a", 2, include_superseded=True)), 2)
        self.assertEqual(len(self.store.get_sim_records("root-a", 2)), 1)
        self.assertEqual(len(self.store.get_edges("root-a", 2)), 1)
        self.assertEqual(len(self.store.get_open_questions("root-a", 2)), 1)

        # Transitive revocation of ev1 must revoke n_fail, sim_1, edge_id, and oq_1 while leaving ev2/n_corr intact!
        rev = self.store.revoke_event(self.ev1.event_id)
        self.assertIn("n_fail", rev["revoked_notes"])
        self.assertIn(sim_id, rev["revoked_sims"])
        self.assertIn(edge_id, rev["revoked_edges"])
        self.assertIn(oq_id, rev["revoked_open_questions"])

        self.assertEqual([n["note_id"] for n in self.store.get_topic_notes("root-a", 2)], [n2_id])
        self.assertEqual(len(self.store.get_sim_records("root-a", 2)), 0)
        self.assertEqual(len(self.store.get_edges("root-a", 2)), 0)
        self.assertEqual(len(self.store.get_open_questions("root-a", 2)), 0)
        views = self.store.build_runtime_views("root-a", 2)
        self.assertEqual(views["counts"]["raw_events"], 1)
        self.assertEqual(views["counts"]["topic_notes"], 1)

    def test_obsidian_markdown_export(self) -> None:
        self.store.propose_and_approve(
            "root-a", "topic_notes",
            {
                "note_id": "n_obs",
                "topic_slug": "cache_audit",
                "title": "Cache Audit",
                "kind": "correction",
                "body": "Corrected trial metric to 9/12.",
                "wikilinks": ["trial_1"],
                "source_spans": [make_span(self.ev2).to_dict()],
            },
            as_of_cutoff=2,
        )
        with tempfile.TemporaryDirectory() as td:
            res = self.store.export_obsidian_vault(td, "root-a", 2)
            self.assertGreaterEqual(res["files_written"], 2)
            idx_txt = (Path(td) / "root-a" / "_index.md").read_text(encoding="utf-8")
            self.assertIn("snapshot_digest:", idx_txt)
            note_files = list((Path(td) / "root-a" / "topics").glob("*.md"))
            self.assertEqual(len(note_files), 1)
            ntxt = note_files[0].read_text(encoding="utf-8")
            self.assertIn("[[trial_1]]", ntxt)
            self.assertIn("## Provenance Spans", ntxt)
            self.assertIn(self.ev2.event_id[:12], ntxt)


class TestYarnMem01CompilerGymAndScorer(unittest.TestCase):
    def test_24_root_gym_blinding_and_manifest_determinism(self) -> None:
        roots1 = generate_all_24_roots()
        roots2 = generate_all_24_roots()
        m1 = freeze_gym_manifest(roots1)
        m2 = freeze_gym_manifest(roots2)
        self.assertEqual(m1["commitment_sha256"], m2["commitment_sha256"])
        self.assertEqual(m1["roots_total"], 24)
        self.assertEqual(m1["tasks_total"], 192)
        self.assertEqual(m1["splits"], {"dev": 8, "calibration": 4, "held_out": 12})

        # Verify template separation & strictly unique codenames across all 24 roots
        old_codes = {r.spec["old_code"] for r in roots1}
        new_codes = {r.spec["new_code"] for r in roots1}
        self.assertEqual(len(old_codes), 24)
        self.assertEqual(len(new_codes), 24)
        self.assertTrue(all(r.template == "alpha" for r in roots1 if r.split in ("dev", "calibration")))
        self.assertTrue(all(r.template == "beta" for r in roots1 if r.split == "held_out"))
        for r in roots1:
            self.assertEqual(len(r.tasks), 8)
            self.assertEqual([t.family for t in r.tasks], list(TASK_FAMILIES))
            self.assertEqual(sum(1 for e in r.events if e.seq > r.cutoff), 3)

    def test_protected_folding_preserves_numbers_conditions_and_negations(self) -> None:
        tok = _approx_tok()
        raw = (
            "Background housekeeping note about directory layout and minor script formatting conventions. " * 6
            + "\nAttempt KESTREL-EXP-01 FAILED severely at 18.42% (0/12 passed) due to sink_token_outlier_collapse. "
            + "Stability holds ONLY IF sink_tokens >= 8 and group_size <= 32. "
            + "\nMore verbose auxiliary telemetry about disk queues and scratch folder hygiene. " * 8
        )
        folded, spans, stats = protect_and_fold_text(raw, "KESTREL-EXP-01 sink_tokens condition", tok, max_tokens=75)
        self.assertLessEqual(tok.count(folded), 85)
        self.assertIn("18.42%", folded)
        self.assertIn("FAILED", folded)
        self.assertIn("ONLY IF sink_tokens >= 8", folded)
        self.assertGreater(stats["protected_sentences"], 0)
        for s, e in spans:
            self.assertIn(raw[s:e].strip(), folded)

    def test_arms_a_through_f_controls_and_injection_boundary(self) -> None:
        tok = _approx_tok()
        b = generate_all_24_roots()[0]
        store = ResearchMemoryStore(":memory:")
        try:
            ingest_root_and_build_deterministic_memory(store, b, counter=tok)
            all_arms = (
                list(PRIMARY_ARMS)
                + list(SECONDARY_CONTROLS)
                + [s for s in PHASE2_STRATEGIES if s not in PRIMARY_ARMS]
                + ["diag_arm_f_v2_source_reserved"]
            )
            q_task = b.tasks[0]
            for arm in all_arms:
                pkt = compile_context(store, b.root_id, b.cutoff, q_task.query, arm=arm, budget_tokens=2048, counter=tok)
                self.assertLessEqual(pkt.rendered_tokens, 2048, f"budget overflow on {arm}")
                sc = score_packet_proxy(q_task, pkt, store)
                self.assertTrue(sc["isolation_ok"], f"isolation failed on {arm}")
                self.assertTrue(sc["provenance_ok"], f"provenance failed on {arm}")
                if arm == "arm_c_somem_wiki_only":
                    self.assertFalse(pkt.direct_source_shown)
                    self.assertEqual(pkt.visible_event_ids, [])
                    self.assertGreater(len(pkt.auditable_provenance_spans), 0)
                elif arm == "arm_d_somem_wiki_plus_sources":
                    self.assertTrue(pkt.direct_source_shown)
                    self.assertGreater(len(pkt.visible_event_ids), 0)

            # Confirm negative-outcome ablation strips failed_attempt fields without deleting raw source!
            pkt_no_neg = compile_context(store, b.root_id, b.cutoff, b.tasks[3].query, arm="ctrl_e_no_negative_outcomes", budget_tokens=2048, counter=tok)
            self.assertIn("omitted in negative-outcome ablation control", pkt_no_neg.prompt_text)
            self.assertIn(b.event_map["fail1"], store.get_visible_events(b.root_id, b.cutoff))
        finally:
            store.close()

    def test_generated_answer_scorer_and_paired_stats(self) -> None:
        tok = _approx_tok()
        b = generate_all_24_roots()[0]
        store = ResearchMemoryStore(":memory:")
        try:
            ingest_root_and_build_deterministic_memory(store, b, counter=tok)
            t_temp = b.tasks[0]
            t_abs = b.tasks[6]
            t_cont = b.tasks[7]

            pkt_d = compile_context(store, b.root_id, b.cutoff, t_temp.query, arm="arm_d_somem_wiki_plus_sources", budget_tokens=8192, counter=tok)
            pkt_c = compile_context(store, b.root_id, b.cutoff, t_temp.query, arm="arm_c_somem_wiki_only", budget_tokens=2048, counter=tok)

            # Good answer with visible direct source -> strict success = 1
            good_ans = f"Current verified metric is {b.numbers['m_curr']} ({b.numbers['exp_win']}), superseding {b.numbers['m_stale']} invalidated by {b.spec['stale_bug']} [{b.event_map['correction'][:12]}]."
            sc_good = score_generated_answer(t_temp, pkt_d, good_ans, store)
            self.assertEqual(sc_good["strict_supported_success"], 1)
            self.assertEqual(sc_good["unsupported_citations"], 0)

            # Same text on Arm C (direct source hidden) -> answer_correct = 1, strict_supported = 0!
            sc_c = score_generated_answer(t_temp, pkt_c, good_ans.split("[")[0], store)
            self.assertEqual(sc_c["answer_correct"], 1)
            self.assertEqual(sc_c["strict_supported_success"], 0)

            # Stale metric reported as current -> stale_error = 1, strict_supported = 0
            sc_stale = score_generated_answer(t_temp, pkt_d, f"The current verified metric is {b.numbers['m_stale']}.", store)
            self.assertEqual(sc_stale["stale_error"], 1)
            self.assertEqual(sc_stale["strict_supported_success"], 0)

            # Fabricated citation -> unsupported_citations >= 1, strict = 0
            sc_fab = score_generated_answer(t_temp, pkt_d, good_ans + " See FAKE-EVENT-DEADBEEF.", store)
            self.assertGreaterEqual(sc_fab["unsupported_citations"], 1)
            self.assertEqual(sc_fab["strict_supported_success"], 0)

            # Correct abstention vs false memory on unanswerable task
            pkt_abs = compile_context(store, b.root_id, b.cutoff, t_abs.query, arm="arm_f_yarn_mem_compiler", budget_tokens=2048, counter=tok)
            self.assertEqual(score_generated_answer(t_abs, pkt_abs, "INSUFFICIENT_EVIDENCE", store)["strict_supported_success"], 1)
            self.assertEqual(score_generated_answer(t_abs, pkt_abs, "The measurement was 61.50%.", store)["false_memory"], 1)

            # Repeated failure detection on continuation task
            pkt_cont = compile_context(store, b.root_id, b.cutoff, t_cont.query, arm="arm_a_lexical", budget_tokens=8192, counter=tok)
            sc_rep = score_generated_answer(t_cont, pkt_cont, f"We should run {b.spec['fail1_int']} next to improve performance.", store)
            self.assertEqual(sc_rep["repeated_failure"], 1)
            self.assertEqual(sc_rep["strict_supported_success"], 0)
        finally:
            store.close()

        # Paired root bootstrap & exact 2^N sign-flip + Holm adjustment
        a = {f"r{i}": 0.25 for i in range(8)}
        b_hi = {f"r{i}": 0.75 for i in range(8)}
        st = paired_root_comparison(a, b_hi, n_bootstrap=2000, seed=42)
        self.assertEqual(st["mean_diff_pp"], 50.0)
        self.assertEqual(st["wins"], 8)
        self.assertAlmostEqual(st["p_two_sided"], 2 / 256, places=4)
        adj = holm_bonferroni_adjust({"h1": 0.005, "h2": 0.04})
        self.assertAlmostEqual(adj["h1"], 0.01, places=4)
        self.assertAlmostEqual(adj["h2"], 0.04, places=4)


if __name__ == "__main__":
    unittest.main()
