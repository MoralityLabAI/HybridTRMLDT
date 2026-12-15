"""PTL-05 Dual-Loop Research Memory & Active Discovery Tests.

100% pure-stdlib unittest.TestCase compatible (hosted CI has no torch/numpy/pytest);
PyTorch controller & BPD causal-intervention tests cleanly skip when torch is absent.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from MCP.PocketTl0n.dual_loop import (
    MLPUnitSelectorMatched,
    RecurrentDiscoveryGRU,
    StatelessDiscoveryMLP,
    analyze_observable_requirements,
    build_discovery_training_trajectories,
    run_dual_loop,
    train_outer_discovery_model,
)
from MCP.PocketTl0n.dual_loop_mechinterp import run_bpd_dual_loop_mechinterp
from MCP.PocketTl0n.dual_loop_sessions import PersistentResearchSessionStore, run_persistent_session_benchmark
from MCP.PocketTl0n.exact_id_index import (
    EXACT_ID_TYPES,
    DualLoopRetriever,
    ExactIdentifierIndex,
    extract_exact_identifiers,
)
from MCP.PocketTl0n.fresh_roots_gym import PREREGISTERED_HYPOTHESES, prospective_root_power_analysis
from MCP.PocketTl0n.ptl04a_compression import GRUUnitPolicySelector, build_unit_training_examples, train_torch_unit_selector
from MCP.PocketTl0n.retrieval import HybridRetriever
from MCP.PocketTl0n.run_ptl05_dual_loop import compute_dual_loop_verdicts
from MCP.PocketTl0n.store import ResearchIndex, build_research_db, digest, wire
from MCP.PocketTl0n.tokenizer import TokenCounter, load_bonsai_tokenizer


def _make_mini_dual_loop_corpus(tmp: Path) -> tuple[ResearchIndex, ExactIdentifierIndex, DualLoopRetriever, TokenCounter, list[dict]]:
    db_path = tmp / "mini_dl.db"
    sidecar = tmp / "mini_dl_exact.db"
    counter = load_bonsai_tokenizer(allow_fallback=True)

    c1_txt = (
        "theorem dualLoopSoundness (n : Nat) : n = n := rfl\n"
        "Experiment PTL-05 evaluated checkpoint gru_unit_selector.pt on commit a6568ace6cc1.\n"
        "Measured claim_level_evidence_support = 0.6395 at 2048 tokens in repo AlphaRoot."
    )
    c2_txt = (
        "Dependent module alpha_dep.py consumes dualLoopSoundness and verifies revision_v2_metric = 0.8842.\n"
        "Supersedes preliminary estimate 0.412 from v1_superseded."
    )
    c1_v1_txt = (
        "[REVISION v1 — HISTORICAL SUPERSEDED]\n"
        "Preliminary estimate in AlphaRoot reported 0.412 before dualLoopSoundness v2 correction."
    )
    c3_txt = (
        "Repository BetaRoot defines lemma betaContractivity (x : Nat) : x <= x := Nat.le_refl x\n"
        "Experiment NC09 baseline receipt_key visible_fact_coverage = 0.7120 in beta/eval.py."
    )
    c4_txt = (
        "Repository GammaRoot implements gamma_verifier.rs with experiment EXP-771 and model bonsai-27b.gguf.\n"
        "Negative result: naive heuristic failed with delta -0.142."
    )

    def _cid(repo: str, src: str, rev: str, txt: str) -> str:
        import hashlib
        bsha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        return digest(wire([repo, src, rev, 0, bsha]))

    cid1 = _cid("AlphaRoot", "proofs/DualLoop.lean", "v2", c1_txt)
    cid2 = _cid("AlphaRoot", "src/alpha_dep.py", "v2", c2_txt)
    cid1_v1 = _cid("AlphaRoot", "proofs/DualLoop.lean", "v1_superseded", c1_v1_txt)
    cid3 = _cid("BetaRoot", "beta/eval.py", "v1", c3_txt)
    cid4 = _cid("GammaRoot", "gamma_verifier.rs", "v1", c4_txt)

    chunks = [
        {"repo": "AlphaRoot", "commit_sha": "a6568ace6cc1", "source": "proofs/DualLoop.lean", "artifact_type": "lean_proof", "section": "thm", "revision": "v2", "ordinal": 0, "text": c1_txt, "bonsai_tokens": 45},
        {"repo": "AlphaRoot", "commit_sha": "a6568ace6cc1", "source": "src/alpha_dep.py", "artifact_type": "code", "section": "dep", "revision": "v2", "ordinal": 0, "text": c2_txt, "bonsai_tokens": 35},
        {"repo": "AlphaRoot", "commit_sha": "a6568ace6cc1", "source": "proofs/DualLoop.lean", "artifact_type": "receipt", "section": "v1", "revision": "v1_superseded", "ordinal": 0, "text": c1_v1_txt, "bonsai_tokens": 30, "is_superseded": True, "superseded_by": cid1},
        {"repo": "BetaRoot", "commit_sha": "b123456789ab", "source": "beta/eval.py", "artifact_type": "code", "section": "eval", "revision": "v1", "ordinal": 0, "text": c3_txt, "bonsai_tokens": 40},
        {"repo": "GammaRoot", "commit_sha": "c987654321ef", "source": "gamma_verifier.rs", "artifact_type": "negative_result", "section": "neg", "revision": "v1", "ordinal": 0, "text": c4_txt, "bonsai_tokens": 38},
    ]
    edges = [
        {"src_id": cid1, "dst_id": cid2, "edge_type": "depends_on", "repo": "AlphaRoot", "weight": 1.0},
        {"src_id": cid1, "dst_id": cid1_v1, "edge_type": "supersedes", "repo": "AlphaRoot", "weight": 1.0},
    ]
    projects = [
        {"repo": "AlphaRoot", "commit_sha": "a6568ace6cc1"},
        {"repo": "BetaRoot", "commit_sha": "b123456789ab"},
        {"repo": "GammaRoot", "commit_sha": "c987654321ef"},
    ]
    build_research_db(db_path, chunks=chunks, edges=edges, projects=projects)
    idx = ResearchIndex(db_path)
    ex = ExactIdentifierIndex(sidecar)
    ex.build_from_research_index(idx)
    ret = DualLoopRetriever(HybridRetriever(idx, dense=None, cache_searches=False), exact_index=ex)

    tasks = [
        {
            "task_id": "t_alpha_1", "split": "dev", "research_root": "AlphaRoot", "family": "branching_discovery", "k_artifacts": 2,
            "query": "Verify theorem dualLoopSoundness in proofs/DualLoop.lean and its dependent revision_v2_metric 0.8842 in src/alpha_dep.py.",
            "gold_evidence_ids": [cid1, cid2], "expected_facts": ["dualLoopSoundness", "0.8842"],
            "expected_current_id": cid1, "expect_abstain": False,
        },
        {
            "task_id": "t_alpha_2", "split": "dev", "research_root": "AlphaRoot", "family": "revision_conflict", "k_artifacts": 1,
            "query": "What superseded preliminary estimate 0.412 in AlphaRoot commit a6568ace6cc1?",
            "gold_evidence_ids": [cid1], "expected_facts": ["0.6395"], "expected_current_id": cid1, "expect_abstain": False,
        },
        {
            "task_id": "t_beta_1", "split": "dev", "research_root": "BetaRoot", "family": "single_artifact_exact", "k_artifacts": 1,
            "query": "Locate lemma betaContractivity and NC09 visible_fact_coverage 0.7120 in beta/eval.py.",
            "gold_evidence_ids": [cid3], "expected_facts": ["betaContractivity", "0.7120"], "expect_abstain": False,
        },
        {
            "task_id": "t_beta_2", "split": "dev", "research_root": "BetaRoot", "family": "single_artifact_exact", "k_artifacts": 1,
            "query": "Check BetaRoot commit b123456789ab measurement 0.7120.",
            "gold_evidence_ids": [cid3], "expected_facts": ["0.7120"], "expect_abstain": False,
        },
        {
            "task_id": "t_gamma_1", "split": "dev", "research_root": "GammaRoot", "family": "abandoned_hypothesis", "k_artifacts": 1,
            "query": "Find EXP-771 and bonsai-27b.gguf negative result -0.142 in gamma_verifier.rs.",
            "gold_evidence_ids": [cid4], "expected_facts": ["-0.142", "EXP-771"], "expect_abstain": False,
        },
        {
            "task_id": "t_gamma_2", "split": "dev", "research_root": "GammaRoot", "family": "abandoned_hypothesis", "k_artifacts": 1,
            "query": "Inspect GammaRoot negative result delta -0.142.",
            "gold_evidence_ids": [cid4], "expected_facts": ["-0.142"], "expect_abstain": False,
        },
    ]
    return idx, ex, ret, counter, tasks


class TestPTL05DualLoopStdlib(unittest.TestCase):
    def test_01_exact_id_all_six_classes_and_deterministic_dual_loop(self) -> None:
        sample = (
            "theorem dualLoopSoundness : True := trivial\n"
            "PTL-05 commit a6568ace6cc1 in MCP/PocketTl0n/dual_loop.py "
            "claim_level_evidence_support gru_unit_selector.pt"
        )
        ext = extract_exact_identifiers(sample, repo="HybridTRMLDT", source="MCP/PocketTl0n/dual_loop.py", commit_sha="a6568ace6cc1")
        for id_type in EXACT_ID_TYPES:
            self.assertTrue(ext[id_type], f"Expected non-empty extraction for {id_type}")

        with tempfile.TemporaryDirectory() as td:
            idx, ex, ret, counter, tasks = _make_mini_dual_loop_corpus(Path(td))
            try:
                hits = ret.search_exact_ids("dualLoopSoundness gru_unit_selector.pt a6568ace6cc1")
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0]["repo"], "AlphaRoot")

                # Run deterministic multi-pass dual loop (pure stdlib!)
                dl = run_dual_loop(
                    tasks[0]["query"], ret, counter,
                    discovery_mode="multi_pass_deterministic",
                    selection_mode="fixed_replacement",
                    budget_tokens=1024, max_rounds=4,
                )
                self.assertLessEqual(dl["rendered_total_tokens"], 1024)
                self.assertGreaterEqual(len(dl["discovered_parent_ids"]), 1)

                # Power analysis & preregistered hypotheses check
                pw = prospective_root_power_analysis()
                self.assertLess(
                    pw["expected_ci95_half_width_by_n_roots"]["n=16_acquired"],
                    pw["expected_ci95_half_width_by_n_roots"]["n=6_prior"],
                )
                self.assertEqual(set(PREREGISTERED_HYPOTHESES.keys()), {"H1", "H2", "H3", "H4"})
            finally:
                ex.close()
                idx.close()

    def test_02_persistent_sessions_revision_invalidation_and_exact_reset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            idx, ex, ret, counter, tasks = _make_mini_dual_loop_corpus(tmp)
            try:
                bench = run_persistent_session_benchmark(idx, ret, counter, tasks, tmp / "sess.db", budget_tokens=1024)
                self.assertEqual(bench["n_episodes"], 3)
                self.assertEqual(bench["stale_state_contamination_rate"], 0.0)
                self.assertEqual(bench["revision_invalidation_accuracy"], 1.0)
                self.assertEqual(bench["exact_reset_parity_rate"], 1.0)
                self.assertGreater(bench["cumulative_token_savings_ratio"], 0.0)

                # Verify verdict taxonomy helper cleanly handles both >=12 roots and <12 roots
                v_insuff = compute_dual_loop_verdicts(
                    n_fresh_roots=6,
                    h1_ci={"point_delta": 0.05, "ci95_low": 0.01, "ci95_high": 0.09, "roots_win_a": 5, "roots_win_b": 1, "roots_tie": 0},
                    h2_ci={"point_delta": 0.08, "ci95_low": 0.02, "ci95_high": 0.14, "roots_win_a": 5, "roots_win_b": 1, "roots_tie": 0},
                    h3_ci={"point_delta": 0.01, "ci95_low": -0.02, "ci95_high": 0.04, "roots_win_a": 4, "roots_win_b": 2, "roots_tie": 0},
                    h4_ci={"point_delta": 0.02, "ci95_low": 0.005, "ci95_high": 0.04, "roots_win_a": 4, "roots_win_b": 2, "roots_tie": 0},
                    gru_vs_matched_mlp_1k_ci={"point_delta": 0.02, "ci95_low": 0.001},
                    gru_vs_matched_mlp_2k_ci={"point_delta": 0.02, "ci95_low": 0.001},
                    oracle_disc_gap_2k=0.05, dual_loop_synergy_delta=0.02,
                )
                self.assertEqual(v_insuff["discovery_verdict"], "INSUFFICIENT_CONFIRMATION_ROOTS")
                self.assertFalse(v_insuff["bounded_gpu_pilot_justified"])
            finally:
                ex.close()
                idx.close()


@unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
class TestPTL05DualLoopTorch(unittest.TestCase):
    def test_03_learned_dual_loop_controls_and_bpd_mechinterp(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx, ex, ret, counter, tasks = _make_mini_dual_loop_corpus(Path(td))
            try:
                disc_trajs = build_discovery_training_trajectories(tasks, ret, allowed_split="dev", max_rounds=3)
                self.assertGreaterEqual(len(disc_trajs), 4)

                outer_mlp = StatelessDiscoveryMLP(d_hid=48)
                outer_gru = RecurrentDiscoveryGRU(d_hid=32)
                tr_m = train_outer_discovery_model(outer_mlp, disc_trajs, disc_trajs, is_recurrent=False, epochs=5, seed=7)
                tr_g = train_outer_discovery_model(outer_gru, disc_trajs, disc_trajs, is_recurrent=True, epochs=5, seed=7)
                self.assertGreater(tr_m["step_flops"], 0)
                self.assertGreater(tr_g["step_flops"], 0)

                pools = {t["task_id"]: ret.search_unified(t["query"], limit=8)["results"] for t in tasks}
                u_ex = build_unit_training_examples(tasks, idx, counter, cand_pools_by_tid=pools, allowed_split="dev", budgets=(512,), known_repos=ret.known_repos)
                inner_mlp = MLPUnitSelectorMatched(d_hid=48)
                inner_gru = GRUUnitPolicySelector(d_emb=24, d_hid=32, n_steps=2)
                train_torch_unit_selector(inner_mlp, u_ex, u_ex, epochs=4, batch_size=4, seed=7)
                train_torch_unit_selector(inner_gru, u_ex, u_ex, epochs=4, batch_size=4, seed=7)

                # Dual-loop execution + FLOPs accounting + GRU controls
                dl = run_dual_loop(
                    tasks[0]["query"], ret, counter,
                    discovery_mode="learned_recurrent_multipass",
                    selection_mode="gru_unit_selector",
                    budget_tokens=512, max_rounds=3,
                    outer_model=outer_gru, inner_model=inner_gru,
                )
                self.assertGreater(dl["total_flops"], 0)
                self.assertLessEqual(dl["rendered_total_tokens"], 512)

                # BPD dual-loop mechinterp (all 8 interventions + exact Jacobians + probe audit!)
                mi = run_bpd_dual_loop_mechinterp(
                    outer_gru, inner_gru, ret, counter,
                    dev_tasks=tasks, eval_tasks=tasks, budget_tokens=512, seed=7, max_pairs=4,
                )
                self.assertIn("1_discovery_state_donor_swap", mi["causal_interventions"])
                self.assertIn("7_sham_intervention_dose_matched", mi["causal_interventions"])
                self.assertIn("8_observation_order_control", mi["causal_interventions"])
                self.assertIn("outer_discovery_gru", mi["finite_time_jacobians"])
                self.assertIn("probe_leakage_and_shortcut_audit", mi)
            finally:
                ex.close()
                idx.close()


if __name__ == "__main__":
    unittest.main()
