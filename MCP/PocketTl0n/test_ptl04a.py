"""Pure-stdlib unittest + optional PyTorch tests for PTL-04A Oracle-Guided Research Memory Compression."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from MCP.PocketTl0n.evidence_units import (
    UNIT_TYPES,
    expand_candidates_to_units,
    extract_evidence_units_from_chunk,
    pack_evidence_units,
    score_unit_packet_against_task,
    verify_unit_citation,
)
from MCP.PocketTl0n.ptl04a_compression import (
    D_UNIT_OBS,
    LinearUnitAndActionRanker,
    PTL04A_VERDICT_ENUM,
    build_unit_training_examples,
    compute_ptl04a_verdict,
    decompose_oracle_gap,
    evaluate_fine_grained_oracle,
    export_datagoblin_ptl04a_bundle,
    extract_observable_unit_features,
    select_greedy_coverage_maximization,
    select_marginal_utility_per_token,
    select_pocketgoblin_unit_router,
)
from MCP.PocketTl0n.recurrent_selector import count_parameters
from MCP.PocketTl0n.store import ResearchIndex, build_research_db
from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer


def _build_rich_granularity_db(db_path: Path) -> ResearchIndex:
    commit = "12ab34cd56ef7890"
    lean_text = (
        "-- Header documentation\n"
        "This file formalizes key secp256k1 identities.\n\n"
        "theorem secp256k1_add_assoc (a b c : Point) (h_valid : on_curve a) : (a + b) + c = a + (b + c) := by\n"
        "  ring\n\n"
        "Footer note: EXCLUDED_FOOTER_SECRET_FACT_9911 appears only in the trailing appendix.\n"
        + " ".join(f"filler_word_{i}" for i in range(60))
    )
    receipt_text = (
        "# Experiment Receipt PTL-04A-R1\n\n"
        "The experiment measured 91.4% recall at 2048 tokens with latency 42.5 ms.\n\n"
        '{"recall": 0.914, "tokens": 2048, "latency_ms": 42.5, "commit": "12ab34cd56"}\n\n'
        "def score_compact_packet(units, budget_tokens):\n"
        "    '''Select highest utility units under budget.'''\n"
        "    return units[:budget_tokens]\n"
    )
    chunks = [
        {
            "repo": "ECDSA_Lean",
            "commit_sha": commit,
            "source": "src/Secp256k1.lean",
            "artifact_type": "proof",
            "section": "theorems",
            "revision": commit[:10],
            "ordinal": 0,
            "text": lean_text,
            "bonsai_tokens": 180,
            "is_superseded": False,
            "superseded_by": "",
            "metadata": {},
        },
        {
            "repo": "HybridTRMLDT",
            "commit_sha": commit,
            "source": "reports/ptl04a_receipt.py",
            "artifact_type": "code",
            "section": "receipt",
            "revision": commit[:10],
            "ordinal": 0,
            "text": receipt_text,
            "bonsai_tokens": 140,
            "is_superseded": False,
            "superseded_by": "",
            "metadata": {},
        },
    ]
    build_research_db(db_path, chunks, claims=[], edges=[], projects=[
        {"repo": "ECDSA_Lean", "commit_sha": commit, "branch": "main"},
        {"repo": "HybridTRMLDT", "commit_sha": commit, "branch": "main"},
    ])
    idx = ResearchIndex(db_path)
    return idx


class TestPTL04AStdlib(unittest.TestCase):
    """Pure-stdlib PTL-04A tests runnable under hosted unittest CI without torch/numpy/pytest."""

    def test_01_all_six_evidence_granularities_and_strict_span_citation_guard(self) -> None:
        counter = load_bonsai_tokenizer(allow_fallback=True)
        with tempfile.TemporaryDirectory() as td:
            idx = _build_rich_granularity_db(Path(td) / "gran.db")
            try:
                rows = [idx.get_chunk(r["id"]) for r in idx.db.execute("SELECT id FROM chunks ORDER BY repo").fetchall()]
                chunks = [c for c in rows if c is not None]
                units = expand_candidates_to_units(chunks, idx, counter, mode="hybrid_multi_granularity", max_units_per_chunk=14)
                found_types = {u["unit_type"] for u in units}
                # Confirm fine-grained extractors fire across Lean, receipts, claims, code, paragraphs
                self.assertIn("lean_theorem", found_types)
                self.assertIn("receipt_field", found_types)
                self.assertIn("code_symbol", found_types)
                self.assertIn("paragraph_section", found_types)
                self.assertTrue(found_types.issubset(set(UNIT_TYPES)))

                # Exact character-span provenance invariant: parent_text[start:end] == visible_text!
                cmap = {c["id"]: c for c in chunks}
                for u in units:
                    ptxt = cmap[u["parent_chunk_id"]]["text"]
                    self.assertEqual(ptxt[u["visible_char_start"] : u["visible_char_end"]], u["visible_text"])

                # HARD NEGATIVE CITATION GUARD:
                # Pack ONLY the lean_theorem unit (excluding EXCLUDED_FOOTER_SECRET_FACT_9911 from parent!)
                lean_units = [u for u in units if u["unit_type"] == "lean_theorem"]
                self.assertGreaterEqual(len(lean_units), 1)
                pkt = pack_evidence_units(lean_units[:1], budget_tokens=512, counter=counter, user_query="Check secp256k1_add_assoc")
                self.assertTrue(pkt["fits_budget"])

                # Text INSIDE rendered unit span -> verified!
                ok_cite = verify_unit_citation(
                    pkt, idx,
                    parent_chunk_id=lean_units[0]["parent_chunk_id"],
                    quoted_span="theorem secp256k1_add_assoc",
                    expected_revision="12ab34cd56",
                )
                self.assertTrue(ok_cite["supported_in_rendered_packet"])
                self.assertFalse(ok_cite["excluded_by_granularity_clip"])
                self.assertTrue(ok_cite["revision_match"])

                # Text OUTSIDE rendered unit span (present in parent chunk!) -> MUST BE DENIED!
                denied_cite = verify_unit_citation(
                    pkt, idx,
                    parent_chunk_id=lean_units[0]["parent_chunk_id"],
                    quoted_span="EXCLUDED_FOOTER_SECRET_FACT_9911",
                )
                self.assertTrue(denied_cite["parent_in_packet"])
                self.assertFalse(denied_cite["supported_in_rendered_packet"])
                self.assertTrue(denied_cite["excluded_by_granularity_clip"])

                # Task scorer also denies credit for excluded fact even though parent_chunk_id matches!
                task_excluded = {
                    "task_id": "t_excl", "research_root": "ECDSA_Lean", "family": "lean_theorem_assumptions",
                    "gold_evidence_ids": [lean_units[0]["parent_chunk_id"]],
                    "expected_facts": ["EXCLUDED_FOOTER_SECRET_FACT_9911"],
                    "expect_abstain": False,
                }
                sc = score_unit_packet_against_task(task_excluded, pkt, discovered_parent_ids=[lean_units[0]["parent_chunk_id"]])
                self.assertEqual(sc["visible_fact_coverage"], 0.0)
                self.assertEqual(sc["complete_evidence_set_recovery"], 0.0)
            finally:
                idx.close()

    def test_02_six_way_oracle_gap_decomposition_and_stdlib_selectors(self) -> None:
        counter = load_bonsai_tokenizer(allow_fallback=True)
        with tempfile.TemporaryDirectory() as td:
            idx = _build_rich_granularity_db(Path(td) / "sel.db")
            try:
                chunks = [idx.get_chunk(r["id"]) for r in idx.db.execute("SELECT id FROM chunks ORDER BY repo").fetchall()]
                chunks = [c for c in chunks if c is not None]
                q = "What are the hypotheses of theorem secp256k1_add_assoc in ECDSA_Lean?"
                task = {
                    "task_id": "t1", "research_root": "ECDSA_Lean", "split": "dev", "family": "lean_theorem_assumptions",
                    "query": q, "gold_evidence_ids": [chunks[0]["id"]], "expected_facts": ["secp256k1_add_assoc", "on_curve"],
                    "expect_abstain": False,
                }
                # 6-way oracle gap decomposition
                gap = decompose_oracle_gap(
                    [task], idx, counter,
                    cand_pools_by_tid={"t1": chunks},
                    policy_packets_by_tid={"t1": {"selected_chunks": chunks[1:], "rendered_total_tokens": 160, "skipped_oversized_ids": []}},
                    budget_tokens=512,
                )
                comp = gap["six_way_gap_components"]
                self.assertEqual(comp["1_candidate_discovery_failure_recall"], 0.0)
                self.assertGreater(comp["2_candidate_ranking_failure_recall"], 0.5)
                self.assertGreaterEqual(comp["4b_granularity_oracle_token_savings"], 0.0)

                units = expand_candidates_to_units(chunks, idx, counter, mode="hybrid_multi_granularity")
                _prof, feats = extract_observable_unit_features(q, units, budget_tokens=512, known_repos=["ECDSA_Lean"])
                self.assertTrue(all(len(v) == D_UNIT_OBS for v in feats))

                # Deterministic & PocketGoblin & Linear selectors all pack cleanly within budget
                for pkt in (
                    select_marginal_utility_per_token(q, units, budget_tokens=512, counter=counter),
                    select_greedy_coverage_maximization(q, units, budget_tokens=512, counter=counter),
                    select_pocketgoblin_unit_router(q, units, budget_tokens=512, counter=counter),
                ):
                    self.assertTrue(pkt["fits_budget"])
                    self.assertLessEqual(pkt["rendered_total_tokens"], 512)

                dev_ex = build_unit_training_examples([task], idx, counter, cand_pools_by_tid={"t1": chunks}, allowed_split="dev", budgets=(512,))
                lin = LinearUnitAndActionRanker()
                tr_u = lin.fit_unit_ranker(dev_ex, epochs=40)
                self.assertGreater(tr_u["n_units"], 0)
                pkt_lin = lin.select_packet(q, units, budget_tokens=512, counter=counter)
                self.assertTrue(pkt_lin["fits_budget"])

                # Train on real 95 PTL-03R dev counterfactual trajectories if present in repo
                ptl03r_traj = Path(__file__).resolve().parent / "results" / "ptl03r" / "counterfactual_dev_trajectories.jsonl"
                if ptl03r_traj.is_file():
                    tr_a = lin.fit_ptl03r_action_ranker(ptl03r_traj, epochs=40)
                    self.assertEqual(tr_a["n_ptl03r_dev_trajectories"], 95)
                    self.assertGreater(tr_a["dev_top1_action_acc"], 0.3)

                # Phase F DataGoblin regret export & safety invariants
                or_u = evaluate_fine_grained_oracle(task, units, budget_tokens=512, counter=counter)
                self.assertGreater(or_u["claim_support"], 0.5)
                verdict = compute_ptl04a_verdict(
                    fresh_n_roots=6, fresh_n_tasks=94, best_2k_learned_name="linear_unit_ranker",
                    best_2k_vs_4k_fixed_ci={"point_delta": 0.01, "ci95_low": -0.02, "ci95_high": 0.04},
                    best_2k_vs_2k_fixed_ci={"point_delta": 0.05, "ci95_low": 0.02, "ci95_high": 0.08},
                    best_4k_vs_4k_fixed_ci={"point_delta": 0.05, "ci95_low": 0.02, "ci95_high": 0.08},
                    best_1k_vs_1k_fixed_ci={"point_delta": 0.04, "ci95_low": 0.01, "ci95_high": 0.07},
                    false_abstain_rate=0.0,
                )
                self.assertEqual(verdict["verdict"], "COMPACT_1K_2K_RECOVERS_4K_READY_FOR_PILOT")
                self.assertIn(verdict["verdict"], PTL04A_VERDICT_ENUM)

                dg = export_datagoblin_ptl04a_bundle(
                    Path(td) / "dg_out",
                    corpus_snapshot="a" * 64, gym_commitment_hash="b" * 64,
                    dev_unit_examples=dev_ex,
                    regret_records=[{"task_id": "t1", "budget_tokens": 512, "rendered_tokens": 200, "terminal_support": 0.8, "oracle_support": 1.0, "counterfactual_regret": 0.2}],
                    dev_roots=["ECDSA_Lean"], fresh_confirmation_roots=["BitVMArena"], verdict=verdict,
                )
                h = dg["handoff"]
                self.assertEqual(h["schema_version"], "1.0")
                self.assertFalse(h["raw_content_in_manifest"])
                self.assertFalse(h["evaluation_items_exported_to_training"])
                self.assertFalse(h["sorter_output_is_authority"])
                self.assertFalse(h["larger_model_training_permitted"])

                # Leakage guard must refuse non-dev split
                with self.assertRaisesRegex(ValueError, "LEAKAGE GUARD"):
                    build_unit_training_examples([dict(task, split="fresh_confirmation")], idx, counter, cand_pools_by_tid={"t1": chunks}, allowed_split="dev")
            finally:
                idx.close()


class TestPTL04ATorch(unittest.TestCase):
    """Optional PyTorch tests for MLP (~65K) and multi-step GRU (~185K) unit selectors."""

    @unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
    def test_03_mlp_and_gru_unit_selectors_train_and_infer(self) -> None:
        from MCP.PocketTl0n.ptl04a_compression import (
            GRUUnitPolicySelector,
            MLPUnitSelector,
            select_torch_unit_packet,
            train_torch_unit_selector,
        )

        counter = load_bonsai_tokenizer(allow_fallback=True)
        mlp = MLPUnitSelector(d_hid=192)
        gru = GRUUnitPolicySelector(d_emb=64, d_hid=144, n_steps=3)
        self.assertGreaterEqual(count_parameters(mlp), 40_000)
        self.assertGreaterEqual(count_parameters(gru), 100_000)

        with tempfile.TemporaryDirectory() as td:
            idx = _build_rich_granularity_db(Path(td) / "nn.db")
            try:
                chunks = [c for c in (idx.get_chunk(r["id"]) for r in idx.db.execute("SELECT id FROM chunks ORDER BY repo").fetchall()) if c is not None]
                q = "What are the hypotheses of theorem secp256k1_add_assoc in ECDSA_Lean?"
                tasks = [
                    {
                        "task_id": f"t{i}", "research_root": "ECDSA_Lean", "split": "dev", "family": "lean_theorem_assumptions",
                        "query": q, "gold_evidence_ids": [chunks[0]["id"]], "expected_facts": ["secp256k1_add_assoc"],
                        "expect_abstain": False,
                    }
                    for i in range(4)
                ]
                pools = {t["task_id"]: chunks for t in tasks}
                dev_ex = build_unit_training_examples(tasks, idx, counter, cand_pools_by_tid=pools, allowed_split="dev", budgets=(512,))
                tr_m = train_torch_unit_selector(mlp, dev_ex, dev_ex[:2], epochs=3, batch_size=2, seed=7)
                tr_g = train_torch_unit_selector(gru, dev_ex, dev_ex[:2], epochs=3, batch_size=2, seed=7)
                self.assertEqual(tr_m["epochs"], 3)
                self.assertEqual(tr_g["epochs"], 3)

                units = expand_candidates_to_units(chunks, idx, counter, mode="hybrid_multi_granularity")
                for mod in (mlp, gru):
                    pkt = select_torch_unit_packet(mod, q, units, budget_tokens=512, counter=counter)
                    self.assertTrue(pkt["fits_budget"])
                    self.assertLessEqual(pkt["rendered_total_tokens"], 512)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
