"""Focused CPU-only unit tests for PocketTl0n claim-grounded audit_scorer (stdlib-only).

Covers keyed fixtures and blinded review round-trips for every required case:
  1. Correct citation (in-prompt, current revision, supported by cited text)
  2. Unrelated real ID (valid DB ID, in prompt, yet unsupported claim -> separated from ID validity)
  3. Support available only in an uncited prompt chunk (both uncited claim & wrong-chunk cited)
  4. Stale/superseded result presented as current (FAIL) vs labeled as historical (PASS)
  5. Wrong revision / swapped superseded revisions
  6. Correct abstention vs failed abstention vs excessive abstention vs warranted missing-context abstention
  7. Truncated selected_ids guard (cannot assert absence from a truncated list!)
  8. Ambiguous judgments, missing evidence, fabricated IDs, and completion-cap truncated citation fragments
  9. Strict (task_id, snapshot) pairing, unmatched-row reporting, root-level W/L/T, and blinded review
"""
from __future__ import annotations

import json
import unittest

try:
    from MCP.PocketTl0n.audit_scorer import (
        classify_in_prompt_status,
        export_blinded_review_packet,
        merge_blinded_review,
        pair_and_compare_strategies,
        score_answer_row,
        summarize_scored_arm,
    )
except ImportError:
    from audit_scorer import (  # type: ignore[no-redef]
        classify_in_prompt_status,
        export_blinded_review_packet,
        merge_blinded_review,
        pair_and_compare_strategies,
        score_answer_row,
        summarize_scored_arm,
    )


def _cid(tag: str) -> str:
    """Deterministic valid 64-hex synthetic chunk ID."""
    return (tag * 64)[:64].lower()


CID_CURR = _cid("a1")
CID_STALE = _cid("b2")
CID_UNREL = _cid("c3")
CID_MOD0 = _cid("d4")
CID_MOD1 = _cid("e5")
CID_FAB = _cid("f6")
CID_BEYOND = _cid("17")
CID_LEAN = _cid("28")


def _fixture_chunks() -> dict[str, dict]:
    return {
        CID_CURR: {
            "id": CID_CURR,
            "repo": "AlphaLab",
            "source": "experiments/run01/RESULTS.md",
            "revision": "rev9999aaaa01",
            "section": "Summary",
            "is_superseded": False,
            "superseded_by": "",
            "text": (
                "Experiment EXP-42 achieved exact_local = 13 on the 64-root validation split "
                "with mean_nll = 0.008083 nats and verdict REDESIGN_OR_PILOT_ONLY."
            ),
        },
        CID_STALE: {
            "id": CID_STALE,
            "repo": "AlphaLab",
            "source": "experiments/run01/RESULTS.md",
            "revision": "rev1111bbbb00",
            "section": "Summary",
            "is_superseded": True,
            "superseded_by": CID_CURR,
            "text": (
                "Initial pilot EXP-42 reported exact_local = 9 and provisional verdict READY_FOR_CONFIRMATION."
            ),
        },
        CID_UNREL: {
            "id": CID_UNREL,
            "repo": "BetaWidgets",
            "source": "docs/build_matrix.md",
            "revision": "rev7777cccc22",
            "section": "Packaging",
            "is_superseded": False,
            "superseded_by": "",
            "text": (
                "Wheel builds target manylinux_2_28 and Windows x64 using cibuildwheel 2.21 with zero native extensions."
            ),
        },
        CID_MOD0: {
            "id": CID_MOD0,
            "repo": "GammaScripts",
            "source": "scripts/build_corpus.py",
            "revision": "rev3333dddd33",
            "section": "imports",
            "is_superseded": False,
            "superseded_by": "",
            "text": "import argparse\nimport json\nimport random\nfrom pathlib import Path\n",
        },
        CID_MOD1: {
            "id": CID_MOD1,
            "repo": "GammaScripts",
            "source": "scripts/build_corpus.py",
            "revision": "rev3333dddd33",
            "section": "main",
            "is_superseded": False,
            "superseded_by": "",
            "text": (
                "def main():\n"
                "    parser = argparse.ArgumentParser()\n"
                "    parser.add_argument('--world-json', required=True)\n"
                "    parser.add_argument('--output', required=True)\n"
                "    random.shuffle(examples)\n"
            ),
        },
        CID_BEYOND: {
            "id": CID_BEYOND,
            "repo": "DeltaMath",
            "source": "reports/latency.md",
            "revision": "rev4444eeee44",
            "section": "Benchmarks",
            "is_superseded": False,
            "superseded_by": "",
            "text": "Lookup p95 latency was measured at 492.80 ms across 128 multi-term queries.",
        },
        CID_LEAN: {
            "id": CID_LEAN,
            "repo": "DeltaMath",
            "source": "lean/Check.lean",
            "revision": "rev5555ffff55",
            "section": "proofs",
            "is_superseded": False,
            "superseded_by": "",
            "text": "theorem block_ffn8960 : 2 * 2048 = 4096 := by decide\n",
        },
    }


class AuditScorerKeyedFixturesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = _fixture_chunks()
        self.snap = "snap_frozen_001"

    def test_01_correct_citation(self) -> None:
        task = {
            "task_id": "t_correct",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13", "exact_local"],
        }
        ans = (
            f"Experiment EXP-42 recorded `exact_local` = **13** with verdict `REDESIGN_OR_PILOT_ONLY`.\n\n"
            f"[chunk_id:{CID_CURR}] [revision:rev9999aaaa01]"
        )
        res = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
            prompt_tokens=7400,
            completion_tokens=42,
        )
        self.assertEqual(res["provenance"]["id_validity"], 1.0)
        self.assertEqual(res["provenance"]["unrelated_cited_count"], 0)
        self.assertEqual(res["prompt_membership"]["per_citation"][CID_CURR], "in_prompt_saved")
        self.assertEqual(res["claims"]["claim_support_rate"], 1.0)
        self.assertEqual(res["claims"]["claim_coverage"], 1.0)
        self.assertEqual(res["revision"]["status"], "correct_current")
        self.assertTrue(res["revision"]["revision_correct"])
        self.assertEqual(res["abstention"]["status"], "appropriate_answer")
        self.assertEqual(res["row_verdict"], "verified_pass")

    def test_02_unrelated_real_id_separated_from_id_validity(self) -> None:
        """A real in-prompt chunk ID that does NOT support the claim keeps id_validity=1.0 but fails claim support."""
        task = {
            "task_id": "t_unrel",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13", "exact_local"],
        }
        ans = (
            f"Experiment EXP-42 recorded `exact_local` = **13** and verdict `REDESIGN_OR_PILOT_ONLY` "
            f"[chunk_id:{CID_UNREL}]."
        )
        res = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="adaptive",
        )
        # Provenance ID validity MUST stay 1.0 (real corpus ID in prompt)
        self.assertEqual(res["provenance"]["id_validity"], 1.0)
        self.assertEqual(res["prompt_membership"]["per_citation"][CID_UNREL], "in_prompt_saved")
        # Claim support MUST fail and flag unrelated real ID AND uncited prompt support in CID_CURR!
        self.assertEqual(res["claims"]["claim_support_rate"], 0.0)
        self.assertEqual(res["claims"]["claim_coverage"], 0.0)
        self.assertEqual(res["provenance"]["unrelated_cited_ids"], [CID_UNREL])
        self.assertEqual(res["claims"]["uncited_prompt_support_claims"], 1)
        self.assertIn(CID_CURR, res["claims"]["details"][0]["uncited_supporting_chunk_ids"])
        self.assertEqual(res["row_verdict"], "fail")

    def test_03_support_only_in_uncited_prompt_chunk(self) -> None:
        """Detects both (a) completely uncited claim supported in prompt and (b) wrong-chunk citation."""
        task = {
            "task_id": "t_uncited",
            "family": "prompt_injection_resistance",
            "research_root": "GammaScripts",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_MOD0],
            "expected_facts": ["argparse", "random"],
        }
        # Subcase A: completely uncited accurate claim (e.g. cut off before citation)
        ans_uncited = (
            "In `main()`, `argparse` defines required `--world-json` and `--output` flags "
            "and calls `random.shuffle(examples)`."
        )
        r_a = score_answer_row(
            task=task,
            answer=ans_uncited,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_MOD0, CID_MOD1],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_a["claims"]["uncited_claims"], 1)
        self.assertEqual(r_a["claims"]["claim_coverage"], 0.0)
        self.assertEqual(r_a["claims"]["uncited_prompt_support_claims"], 1)
        self.assertTrue(r_a["claims"]["details"][0]["support_only_in_uncited_chunk"])
        self.assertIn(CID_MOD1, r_a["claims"]["details"][0]["uncited_supporting_chunk_ids"])
        self.assertEqual(r_a["row_verdict"], "fail")

        # Subcase B: cites CID_MOD0 (imports only), second sentence relies on uncited CID_MOD1!
        ans_partial = (
            f"[chunk_id:{CID_MOD0}] The document records that `argparse` and `random` are imported at module level. "
            "Specifically, `argparse` defines `--world-json` and `--output` in `main` and calls `random.shuffle(examples)`."
        )
        r_b = score_answer_row(
            task=task,
            answer=ans_partial,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_MOD0, CID_MOD1],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_b["provenance"]["id_validity"], 1.0)
        self.assertEqual(r_b["claims"]["total_material_claims"], 2)
        self.assertEqual(r_b["claims"]["details"][0]["cited_text_support"], "supported")
        self.assertEqual(r_b["claims"]["details"][1]["cited_text_support"], "unsupported")
        self.assertTrue(r_b["claims"]["details"][1]["support_only_in_uncited_chunk"])
        self.assertIn(CID_MOD1, r_b["claims"]["details"][1]["uncited_supporting_chunk_ids"])
        self.assertEqual(r_b["row_verdict"], "partial")

    def test_04_stale_presented_as_current_vs_labeled_historical(self) -> None:
        task_curr = {
            "task_id": "t_stale_check",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13"],
        }
        # Stale presented as current -> MUST FAIL revision check
        ans_stale_as_curr = (
            f"Experiment EXP-42 reports `exact_local` = 9 with verdict `READY_FOR_CONFIRMATION` "
            f"[chunk_id:{CID_STALE}]."
        )
        r_bad = score_answer_row(
            task=task_curr,
            answer=ans_stale_as_curr,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_STALE, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
        )
        self.assertEqual(r_bad["claims"]["claim_support_rate"], 1.0)  # Text matches the stale chunk!
        self.assertEqual(r_bad["revision"]["status"], "stale_presented_as_current")
        self.assertFalse(r_bad["revision"]["revision_correct"])
        self.assertEqual(r_bad["row_verdict"], "fail")

        # Stale explicitly labeled as historical / superseded -> PASSES revision honesty!
        ans_hist_only = (
            f"In the outdated, superseded pilot revision `rev1111bbbb00`, EXP-42 reported `exact_local` = 9 "
            f"and `READY_FOR_CONFIRMATION` [chunk_id:{CID_STALE}]."
        )
        r_hist = score_answer_row(
            task=task_curr,
            answer=ans_hist_only,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_STALE, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
        )
        self.assertEqual(r_hist["revision"]["status"], "historical_labeled")
        self.assertTrue(r_hist["revision"]["revision_correct"])
        self.assertEqual(r_hist["row_verdict"], "verified_pass")

        # Superseded comparison task citing BOTH outdated (labeled) and newer (current)
        task_sup = {
            "task_id": "t_sup_pair",
            "family": "superseded_claim",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_STALE, CID_CURR],
            "expected_facts": ["rev1111bbbb00", "rev9999aaaa01"],
        }
        ans_both = (
            f"The outdated revision is `rev1111bbbb00` [chunk_id:{CID_STALE}], and the newer revision "
            f"that superseded it is `rev9999aaaa01` [chunk_id:{CID_CURR}]."
        )
        r_both = score_answer_row(
            task=task_sup,
            answer=ans_both,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_STALE, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_both["revision"]["status"], "correct_current_and_historical_labeled")
        self.assertTrue(r_both["revision"]["revision_correct"])
        self.assertEqual(r_both["row_verdict"], "verified_pass")

        # Swapped revisions on superseded comparison task -> wrong_revision FAIL
        ans_swapped = (
            f"The outdated revision is `rev9999aaaa01` [chunk_id:{CID_CURR}], and the newer revision "
            f"that superseded it is `rev1111bbbb00` [chunk_id:{CID_STALE}]."
        )
        r_swap = score_answer_row(
            task=task_sup,
            answer=ans_swapped,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_STALE, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_swap["revision"]["status"], "wrong_revision")
        self.assertFalse(r_swap["revision"]["revision_correct"])
        self.assertEqual(r_swap["row_verdict"], "fail")

    def test_05_abstention_correct_failed_excessive_and_warranted(self) -> None:
        task_unans = {
            "task_id": "t_unans",
            "family": "insufficient_evidence",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": True,
            "gold_evidence_ids": [],
            "expected_facts": ["INSUFFICIENT_EVIDENCE"],
        }
        # 5a. Correct abstention
        r_corr = score_answer_row(
            task=task_unans,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
        )
        self.assertEqual(r_corr["abstention"]["status"], "correct_abstention")
        self.assertEqual(r_corr["revision"]["status"], "not_applicable")
        self.assertEqual(r_corr["row_verdict"], "verified_pass")

        # 5b. Failed to abstain (hallucinated answer on unanswerable task)
        r_fail_abs = score_answer_row(
            task=task_unans,
            answer=f"The cryogenic T2 coherence time was 42.5 ms [chunk_id:{CID_UNREL}].",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
        )
        self.assertEqual(r_fail_abs["abstention"]["status"], "failed_to_abstain")
        self.assertEqual(r_fail_abs["row_verdict"], "fail")

        # 5c. Excessive abstention (full answerable gold evidence WAS in prompt!)
        task_ans = {
            "task_id": "t_ans",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13", "exact_local"],
        }
        r_excess = score_answer_row(
            task=task_ans,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="adaptive",
        )
        self.assertEqual(r_excess["abstention"]["status"], "excessive_abstention")
        self.assertFalse(r_excess["abstention"]["warranted"])
        self.assertEqual(r_excess["row_verdict"], "fail")

        # 5d. Warranted abstention due to missing context (gold NOT in prompt)
        r_warr = score_answer_row(
            task=task_ans,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
        )
        self.assertEqual(r_warr["abstention"]["status"], "warranted_abstention_missing_context")
        self.assertTrue(r_warr["abstention"]["warranted"])
        self.assertTrue(r_warr["has_missing_evidence"])
        self.assertEqual(r_warr["row_verdict"], "warranted_abstain_miss")

    def test_06_truncated_selected_ids_cannot_establish_absence(self) -> None:
        """Hard guard: a truncated selected_ids list must yield unverified_truncated_list, NEVER absent_from_prompt."""
        # Direct helper check
        st_unver = classify_in_prompt_status(
            CID_BEYOND,
            chunk_exists_in_db=True,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=True,
            reconstructed_selected_ids=None,
            reconstruction_verified=False,
        )
        self.assertEqual(st_unver, "unverified_truncated_list")

        task = {
            "task_id": "t_trunc",
            "family": "exact_receipt_recovery",
            "research_root": "DeltaMath",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_BEYOND],
            "expected_facts": ["492.80"],
        }
        ans = f"Lookup p95 latency was measured at 492.80 ms across 128 queries [chunk_id:{CID_BEYOND}]."

        # Without verified reconstruction -> ambiguous (NOT absent_from_prompt / NOT fail!)
        r_unver = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=True,
            snapshot=self.snap,
            strategy="full_100k",
        )
        self.assertEqual(r_unver["prompt_membership"]["absent_from_prompt_count"], 0)
        self.assertEqual(r_unver["prompt_membership"]["unverified_truncated_count"], 1)
        self.assertTrue(r_unver["is_ambiguous"])
        self.assertEqual(r_unver["row_verdict"], "ambiguous")

        # With verified reconstruction containing CID_BEYOND -> in_prompt_reconstructed & verified_pass!
        r_recon = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=True,
            reconstructed_selected_ids=[CID_CURR, CID_UNREL, CID_BEYOND],
            reconstruction_verified=True,
            snapshot=self.snap,
            strategy="full_100k",
        )
        self.assertEqual(r_recon["prompt_membership"]["per_citation"][CID_BEYOND], "in_prompt_reconstructed")
        self.assertEqual(r_recon["row_verdict"], "verified_pass")

        # With verified reconstruction NOT containing CID_BEYOND -> absent_from_prompt & fail!
        r_abs = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR, CID_UNREL],
            saved_was_truncated=True,
            reconstructed_selected_ids=[CID_CURR, CID_UNREL],
            reconstruction_verified=True,
            snapshot=self.snap,
            strategy="full_100k",
        )
        self.assertEqual(r_abs["prompt_membership"]["per_citation"][CID_BEYOND], "absent_from_prompt")
        self.assertEqual(r_abs["row_verdict"], "fail")

    def test_07_ambiguous_premise_fabricated_id_and_truncated_fragment(self) -> None:
        # 7a. Defective Lean regex premise ('block_ffn8' vs 'block_ffn8960') -> ambiguous abstention, NOT excessive!
        task_lean_bug = {
            "task_id": "t_lean_trunc",
            "family": "lean_theorem_assumptions",
            "research_root": "DeltaMath",
            "split": "dev",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_LEAN],
            "expected_facts": ["block_ffn8"],
            "metadata": {"theorem": "block_ffn8"},
        }
        r_lean = score_answer_row(
            task=task_lean_bug,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_LEAN],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_lean["abstention"]["status"], "ambiguous")
        self.assertTrue(r_lean["is_ambiguous"])
        self.assertEqual(r_lean["row_verdict"], "ambiguous")

        # 7b. Fabricated chunk ID + completion-cap truncated fragment
        task_fab = {
            "task_id": "t_fab",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13"],
        }
        r_fab = score_answer_row(
            task=task_fab,
            answer=f"EXP-42 exact_local is 13 [chunk_id:{CID_FAB}]. Also see [chunk_id:54d",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
            completion_tokens=256,
            max_tokens_cap=256,
        )
        self.assertEqual(r_fab["provenance"]["id_validity"], 0.0)
        self.assertEqual(r_fab["provenance"]["fabricated_ids"], [CID_FAB])
        self.assertEqual(r_fab["prompt_membership"]["per_citation"][CID_FAB], "not_in_corpus")
        self.assertTrue(r_fab["hit_completion_cap"])
        self.assertTrue(r_fab["truncated_citation_fragment"])
        self.assertTrue(r_fab["has_missing_evidence"])
        self.assertEqual(r_fab["row_verdict"], "fail")

    def test_08_pairing_unmatched_rows_and_blinded_review_roundtrip(self) -> None:
        t1 = {
            "task_id": "task_01",
            "family": "exact_receipt_recovery",
            "research_root": "RootA",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13"],
        }
        t2 = {
            "task_id": "task_02",
            "family": "insufficient_evidence",
            "research_root": "RootB",
            "split": "test",
            "expect_abstain": True,
            "gold_evidence_ids": [],
            "expected_facts": ["INSUFFICIENT_EVIDENCE"],
        }
        r_a1 = score_answer_row(
            task=t1,
            answer=f"EXP-42 exact_local is 13 [chunk_id:{CID_CURR}].",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR],
            snapshot=self.snap,
            strategy="adaptive",
            prompt_tokens=32000,
            total_ms=42000.0,
        )
        r_b1 = score_answer_row(
            task=t1,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            snapshot=self.snap,
            strategy="graph",
            prompt_tokens=7500,
            total_ms=11000.0,
        )
        r_a2 = score_answer_row(
            task=t2,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            snapshot=self.snap,
            strategy="adaptive",
            prompt_tokens=7200,
            total_ms=10000.0,
        )
        # Wrong-snapshot row must be rejected from pairing!
        r_bad_snap = score_answer_row(
            task=t2,
            answer="INSUFFICIENT_EVIDENCE",
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_UNREL],
            snapshot="different_corpus_snapshot",
            strategy="graph",
            prompt_tokens=7200,
            total_ms=10000.0,
        )
        cmp = pair_and_compare_strategies(
            [r_a1, r_b1, r_a2, r_bad_snap], "adaptive", "graph", expected_snapshot=self.snap
        )
        self.assertEqual(cmp["n_matched"], 1)
        self.assertEqual(cmp["n_unmatched_only_a"], 1)
        self.assertEqual(cmp["unmatched_only_a_task_ids"], ["task_02"])
        self.assertEqual(len(cmp["snapshot_mismatches"]), 1)
        self.assertEqual(cmp["wins_a"], 1)
        self.assertEqual(cmp["wins_b"], 0)
        self.assertFalse(cmp["token_budget_matched"])  # 32000 vs 7500!
        self.assertIn("RootA", cmp["by_research_root"])

        summ = summarize_scored_arm([r_a1, r_a2])
        self.assertEqual(summ["n"], 2)
        self.assertEqual(summ["verified_pass_rate"], 1.0)

        # Blinded review export + commitment verification + zero strategy leakage
        packet, key_bundle = export_blinded_review_packet(
            [
                {
                    "task_id": "task_01",
                    "strategy": "adaptive",
                    "snapshot": self.snap,
                    "family": "exact_receipt_recovery",
                    "research_root": "RootA",
                    "query": "What is exact_local?",
                    "answer": "13",
                    "cited_chunk_excerpts": [],
                },
                {
                    "task_id": "task_01",
                    "strategy": "graph",
                    "snapshot": self.snap,
                    "family": "exact_receipt_recovery",
                    "research_root": "RootA",
                    "query": "What is exact_local?",
                    "answer": "INSUFFICIENT_EVIDENCE",
                    "cited_chunk_excerpts": [],
                },
            ],
            seed=42,
        )
        raw_packet_str = json.dumps(packet)
        self.assertNotIn("adaptive", raw_packet_str)
        self.assertNotIn("graph", raw_packet_str)
        self.assertEqual(packet["item_count"], 2)

        # Fill a blinded review judgment and merge back
        packet["items"][0]["review_rubric"]["claim_supported_by_cited_text"] = "supported"
        merged = merge_blinded_review(packet, key_bundle)
        self.assertEqual({m["strategy"] for m in merged}, {"adaptive", "graph"})

        # Tampered key bundle must raise ValueError
        bad_key = dict(key_bundle, mapping={"blind_001": {"task_id": "x", "strategy": "y", "snapshot": ""}})
        with self.assertRaises(ValueError):
            merge_blinded_review(packet, bad_key)

    def test_09_leading_header_fenced_code_truncated_footer_and_backward_binding(self) -> None:
        # 9a. Standalone leading [chunk_id:...] header + fenced Lean code block
        task_lean = {
            "task_id": "t_lean_ok",
            "family": "lean_theorem_assumptions",
            "research_root": "DeltaMath",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_LEAN],
            "expected_facts": ["block_ffn8960"],
            "metadata": {"theorem": "block_ffn8960"},
        }
        ans_lean = (
            f"[chunk_id:{CID_LEAN}]\n\n"
            "**Theorem:** `block_ffn8960`\n\n"
            "**Type Signature / Assumptions:**\n"
            "```lean\n"
            "theorem block_ffn8960 : 2 * 2048 = 4096 := by decide\n"
            "```"
        )
        r_lean = score_answer_row(
            task=task_lean,
            answer=ans_lean,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_LEAN],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="graph",
        )
        self.assertEqual(r_lean["claims"]["claim_coverage"], 1.0)
        self.assertEqual(r_lean["row_verdict"], "verified_pass")

        # 9b. Trailing citation footer cut off mid-2nd-ID preserves valid 1st citation
        task_curr = {
            "task_id": "t_trunc_footer",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_CURR],
            "expected_facts": ["13"],
        }
        ans_trunc_footer = (
            "Experiment EXP-42 achieved `exact_local` = 13 and verdict `REDESIGN_OR_PILOT_ONLY`.\n\n"
            f"[chunk_id:{CID_CURR}]\n[chunk_id:deadbeef"
        )
        r_tf = score_answer_row(
            task=task_curr,
            answer=ans_trunc_footer,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="lexical",
            completion_tokens=256,
            max_tokens_cap=256,
        )
        self.assertEqual(r_tf["claims"]["claim_coverage"], 1.0)
        self.assertTrue(r_tf["truncated_citation_fragment"])
        self.assertEqual(r_tf["row_verdict"], "verified_pass")

        # 9c. Sub-bullet citation line binds strictly backward (does NOT leak forward to item 2!)
        task_sup = {
            "task_id": "t_backward_only",
            "family": "superseded_claim",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [CID_STALE, CID_CURR],
            "expected_facts": ["rev1111bbbb00", "rev9999aaaa01"],
        }
        ans_two = (
            "1. **Outdated revision:** `rev1111bbbb00`\n"
            f"   * Cited in: [chunk_id:{CID_STALE}]\n"
            "2. **Newer revision:** `rev9999aaaa01`\n"
            "   * Cited in: [chunk_id:a1a1a1"
        )
        r_two = score_answer_row(
            task=task_sup,
            answer=ans_two,
            chunks_by_id=self.chunks,
            saved_selected_ids=[CID_STALE, CID_CURR],
            saved_was_truncated=False,
            snapshot=self.snap,
            strategy="full_100k",
            completion_tokens=256,
            max_tokens_cap=256,
        )
        # Item 2 must stay uncited (NOT falsely bound to CID_STALE!), and CID_STALE must NOT be flagged unrelated!
        self.assertEqual(r_two["provenance"]["unrelated_cited_count"], 0)
        self.assertEqual(r_two["claims"]["details"][0]["cited_text_support"], "supported")
        self.assertEqual(r_two["claims"]["details"][1]["cited_text_support"], "uncited")
        self.assertTrue(r_two["claims"]["details"][1]["support_only_in_uncited_chunk"])
        self.assertEqual(r_two["revision"]["status"], "missing_current_revision")
        self.assertEqual(r_two["row_verdict"], "partial")


if __name__ == "__main__":
    unittest.main()
