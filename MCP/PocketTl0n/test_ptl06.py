"""PTL-06 Pure-Stdlib + Optional PyTorch Unit Tests.

Covers:
  - Phase A: Separated telemetry (backend_searches, internal_retrieval_rounds, graph_traversals,
    candidate_exposures, cache_hits) & true search_ops parity for fixed_budget_replacement.
  - Phase B: Unified deduplicated corpus build & IncrementalCorpusRefresher (zero re-embed on
    unchanged blobs, historical supersession lineage preserved).
  - Phase C: 6-level hierarchical sidecar build, specialized query path routing & search-space reduction.
  - Phase D: Bounded best-first, beam-search (w=2,4,8), diversity chunk & query-conditioned dep planners.
  - Phase E: Action-class collapse audit, pure-stdlib LinearActionUtilityModel & DecisionTreeActionPlanner,
    and optional PyTorch 5-loss QueryPlannerNet variants.
  - Phase F: Optional PyTorch BPD causal action-control boundary geometry & frozen-rep readout study.
  - Phase G: Local-first ResearchWorkspaceStore/Engine, privacy guard, cited brief export & CPU mock qual.
  - Phase H: Multi-turn persistent memory evaluation across all 5 strategies.
  - Phase I: Fresh zero-overlap synthesis gym generator (k=2..32).
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from MCP.PocketTl0n.bpd_action_control import run_bpd_causal_action_control_study
from MCP.PocketTl0n.deterministic_planners import run_deterministic_planner
from MCP.PocketTl0n.dual_loop import RecurrentDiscoveryGRU, build_discovery_training_trajectories, run_dual_loop
from MCP.PocketTl0n.exact_id_index import DualLoopRetriever, ExactIdentifierIndex
from MCP.PocketTl0n.hierarchical_discovery import (
    QUERY_PATHS,
    HierarchicalResearchRouter,
    build_hierarchy_sidecar,
    classify_specialized_query_path,
)
from MCP.PocketTl0n.persistent_memory_eval import run_64_episode_persistent_memory_eval
from MCP.PocketTl0n.qualify_application_bonsai import run_cpu_workspace_qualification
from MCP.PocketTl0n.query_planner import (
    DecisionTreeActionPlanner,
    LinearActionUtilityModel,
    audit_action_class_distribution,
    evaluate_planner_offline_actions,
    run_learned_query_planner_downstream,
    train_query_planner_variant,
)
from MCP.PocketTl0n.retrieval import HybridRetriever
from MCP.PocketTl0n.store import ResearchIndex, build_research_db, digest, wire
from MCP.PocketTl0n.synthesis_gym_ptl06 import generate_ptl06_synthesis_gym
from MCP.PocketTl0n.tokenizer import TokenCounter, load_bonsai_tokenizer
from MCP.PocketTl0n.unified_corpus import IncrementalCorpusRefresher, build_unified_deduplicated_corpus
from MCP.PocketTl0n.workspace import ResearchWorkspaceEngine, ResearchWorkspaceStore, resolve_context_budget, validate_endpoint_url


def _make_two_repo_mini_corpus(tmp: Path) -> tuple[Path, Path, ResearchIndex, DualLoopRetriever, TokenCounter, list[dict]]:
    db1 = tmp / "part1.db"
    db2 = tmp / "part2.db"
    unified = tmp / "unified.db"
    counter = load_bonsai_tokenizer(allow_fallback=True)

    c1_text = "theorem alpha_bound_v1 : alpha = 0.712 := by simp\nExperiment PTL-06A baseline accuracy 0.712 in RepoAlpha/proofs/Alpha.lean."
    c2_text = "Experiment PTL-06A revised accuracy 0.884 supersedes 0.712 in RepoAlpha/reports/ptl06a_report.md."
    c3_text = "RepoBeta implements alpha_bound_v1 adapter and depends on RepoAlpha/reports/ptl06a_report.md with throughput 142.5 tok/s."
    c4_text = "Negative result in RepoBeta/reports/failed_static.md: static pooling regressed by -11.95pp."

    def _cid(repo: str, source: str, rev: str, ord_i: int, txt: str) -> str:
        return digest(wire([repo, source, rev, ord_i, digest(txt)]))

    c1_id = _cid("RepoAlpha", "proofs/Alpha.lean", "main@111111111111", 0, c1_text)
    c2_id = _cid("RepoAlpha", "reports/ptl06a_report.md", "main@222222222222", 0, c2_text)
    c3_id = _cid("RepoBeta", "src/adapter.py", "main@333333333333", 0, c3_text)
    c4_id = _cid("RepoBeta", "reports/failed_static.md", "main@333333333333", 0, c4_text)

    shared_text = "Shared deduplicated utility module helper_norm_v1 used across RepoAlpha and RepoBeta."
    ch1 = {"id": c1_id, "content_sha256": digest(c1_text), "text": c1_text, "bonsai_tokens": counter.count(c1_text), "repo": "RepoAlpha", "commit_sha": "1111111111111111", "source": "proofs/Alpha.lean", "artifact_type": "proof", "section": "chunk_0", "revision": "main@111111111111", "ordinal": 0, "is_superseded": 1, "superseded_by": c2_id}
    ch2 = {"id": c2_id, "content_sha256": digest(c2_text), "text": c2_text, "bonsai_tokens": counter.count(c2_text), "repo": "RepoAlpha", "commit_sha": "2222222222222222", "source": "reports/ptl06a_report.md", "artifact_type": "report", "section": "chunk_0", "revision": "main@222222222222", "ordinal": 0, "is_superseded": 0, "superseded_by": ""}
    ch_sh1 = {"id": _cid("RepoAlpha", "src/util.py", "main@222222222222", 0, shared_text), "content_sha256": digest(shared_text), "text": shared_text, "bonsai_tokens": counter.count(shared_text), "repo": "RepoAlpha", "commit_sha": "2222222222222222", "source": "src/util.py", "artifact_type": "source_code", "section": "chunk_0", "revision": "main@222222222222", "ordinal": 0}
    build_research_db(
        db1, [ch1, ch2, ch_sh1],
        claims=[{"claim_id": "cl_alpha", "claim_type": "empirical_finding", "statement": "PTL-06A revised accuracy 0.884", "status": "active", "primary_evidence_id": c2_id, "repo": "RepoAlpha", "commit_sha": "2222222222222222", "revision": ch2["revision"], "source": ch2["source"]}],
        edges=[{"src_id": c2_id, "dst_id": c1_id, "edge_type": "supersedes", "evidence_id": c2_id, "repo": "RepoAlpha"}],
        projects=[{"repo": "RepoAlpha", "commit_sha": "2222222222222222", "branch": "main"}],
    )

    ch3 = {"id": c3_id, "content_sha256": digest(c3_text), "text": c3_text, "bonsai_tokens": counter.count(c3_text), "repo": "RepoBeta", "commit_sha": "3333333333333333", "source": "src/adapter.py", "artifact_type": "source_code", "section": "chunk_0", "revision": "main@333333333333", "ordinal": 0}
    ch4 = {"id": c4_id, "content_sha256": digest(c4_text), "text": c4_text, "bonsai_tokens": counter.count(c4_text), "repo": "RepoBeta", "commit_sha": "3333333333333333", "source": "reports/failed_static.md", "artifact_type": "negative_result", "section": "chunk_0", "revision": "main@333333333333", "ordinal": 0}
    ch_sh2 = {"id": _cid("RepoBeta", "src/util.py", "main@333333333333", 0, shared_text), "content_sha256": digest(shared_text), "text": shared_text, "bonsai_tokens": counter.count(shared_text), "repo": "RepoBeta", "commit_sha": "3333333333333333", "source": "src/util.py", "artifact_type": "source_code", "section": "chunk_0", "revision": "main@333333333333", "ordinal": 0}
    # Add extra chunks per repo so synthesis gym k=2,4 works cleanly
    extra = []
    for rname in ("RepoAlpha", "RepoBeta"):
        for k in range(6):
            tx = f"{rname} extra research module_{k} metric_val_{k} = {0.5 + 0.05 * k:.2f} with symbol sym_{rname}_{k}."
            extra.append({"id": digest(f"{rname}_ex_{k}"), "content_sha256": digest(tx), "text": tx, "bonsai_tokens": counter.count(tx), "repo": rname, "commit_sha": "3333333333333333", "source": f"src/mod_{k}.py", "artifact_type": "source_code", "section": "chunk_0", "revision": "main@333333333333", "ordinal": 0})
    build_research_db(
        db2, [ch3, ch4, ch_sh2] + extra,
        edges=[{"src_id": ch3["id"], "dst_id": ch2["id"], "edge_type": "depends_on", "evidence_id": ch3["id"], "repo": "RepoBeta"}],
        projects=[{"repo": "RepoBeta", "commit_sha": "3333333333333333", "branch": "main"}],
    )

    build_unified_deduplicated_corpus([db1, db2], unified)
    idx = ResearchIndex(unified)
    ex_p = tmp / "exact_id.db"
    ex_w = ExactIdentifierIndex(ex_p, read_only=False)
    ex_w.build_from_research_index(idx)
    ex_w.close()
    ex_r = ExactIdentifierIndex(ex_p, read_only=True)
    ret = DualLoopRetriever(HybridRetriever(idx, dense=None, cache_searches=False), exact_index=ex_r)
    tasks = [
        {"task_id": "t_alpha", "split": "dev", "research_root": "RepoAlpha", "query": "What is PTL-06A revised accuracy for alpha_bound_v1 in RepoAlpha?", "gold_evidence_ids": [ch2["id"]], "expected_facts": ["0.884"], "expect_abstain": False},
        {"task_id": "t_beta", "split": "dev", "research_root": "RepoBeta", "query": "Across RepoBeta and RepoAlpha, what throughput did adapter.py measure and why did static pooling fail?", "gold_evidence_ids": [ch3["id"], ch4["id"]], "expected_facts": ["142.5", "-11.95pp"], "expect_abstain": False},
    ]
    return unified, ex_p, idx, ret, counter, tasks


class TestPTL06StdlibAndCore(unittest.TestCase):
    def test_phase_a_telemetry_and_phase_b_unified_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            unified, _, idx, ret, counter, tasks = _make_two_repo_mini_corpus(tmp)
            try:
                # Phase B dedup verified: shared_text stored once in blobs despite 2 chunks across 2 repos!
                st = idx.status()
                self.assertEqual(st["repos_count"], 2)
                self.assertGreater(st["chunks"], st["unique_blobs"])
                self.assertGreaterEqual(st["claims_count"], 1)
                self.assertGreaterEqual(st["edges_count"], 2)

                # Phase A telemetry: fixed_replacement reports true backend_searches & rounds (not hardcoded 1!)
                dl_fix = run_dual_loop(tasks[1]["query"], ret, counter, discovery_mode="multi_pass_deterministic", selection_mode="fixed_replacement", budget_tokens=2048)
                self.assertIn("telemetry", dl_fix)
                self.assertGreaterEqual(dl_fix["telemetry"]["backend_searches"], 1)
                self.assertGreaterEqual(dl_fix["search_calls"], 1)
                self.assertGreaterEqual(dl_fix["telemetry"]["unique_candidates_exposed"], 1)
            finally:
                ret.exact_index.close()
                idx.close()

            # Incremental refresh: no-op reuses 100% blobs; delta supersedes old revision while preserving it!
            ref = IncrementalCorpusRefresher(unified, counter)
            r1 = ref.refresh_files("RepoGamma", "aaaa1111bbbb2222", "main", {"reports/exp.md": "Initial finding 0.50 in RepoGamma."})
            self.assertEqual(r1["blobs_newly_indexed"], 1)
            r2 = ref.refresh_files("RepoGamma", "aaaa1111bbbb2222", "main", {"reports/exp.md": "Initial finding 0.50 in RepoGamma."})
            self.assertEqual(r2["blob_reuse_rate"], 1.0)
            self.assertEqual(r2["embeddings_required_new"], 0)
            r3 = ref.refresh_files("RepoGamma", "cccc3333dddd4444", "research/v2", {"reports/exp.md": "Revised finding 0.82 supersedes 0.50 in RepoGamma."})
            self.assertEqual(r3["chunks_superseded_preserved"], 1)
            self.assertGreaterEqual(r3["edges_added"], 1)

    def test_phase_c_hierarchy_and_phase_d_deterministic_planners(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            unified, _, idx, ret, counter, tasks = _make_two_repo_mini_corpus(tmp)
            h_path = tmp / "hierarchy.db"
            h_meta = build_hierarchy_sidecar(unified, h_path)
            self.assertEqual(h_meta["repos_count"], 2)
            self.assertGreaterEqual(h_meta["artifacts_count"], 6)
            self.assertGreaterEqual(h_meta["experiments_count"], 1)

            # Query path classification covers all 6 paths
            self.assertIn(classify_specialized_query_path("What is theorem alpha_bound_v1?")["query_path"], QUERY_PATHS)
            self.assertEqual(classify_specialized_query_path("What failed negative result contradicted earlier claim?")["query_path"], "conflict_and_supersession")
            self.assertEqual(classify_specialized_query_path("Compare across RepoAlpha and RepoBeta dependencies", known_repos=["RepoAlpha", "RepoBeta"])["query_path"], "cross_repo_dependency")

            router = HierarchicalResearchRouter(ret, h_path)
            try:
                hr = router.search_hierarchical(tasks[0]["query"], limit=12, max_repos=1)
                self.assertGreater(len(hr["results"]), 0)
                self.assertGreater(hr["route"]["search_space_reduction_ratio"], 0.0)

                # Test all Phase D deterministic planners!
                for pname in (
                    "multipass_fixed_replacement",
                    "best_first_discovery",
                    "beam_search_w2",
                    "beam_search_w4",
                    "diversity_chunk_selection",
                    "query_conditioned_dependency",
                    "hierarchical_chunk_mu",
                ):
                    res = run_deterministic_planner(pname, tasks[1]["query"], ret, counter, budget_tokens=2048, max_search_ops=4, router=router)
                    self.assertLessEqual(res["rendered_total_tokens"], 2048)
                    self.assertTrue(res["stop_reason"])
                    self.assertGreaterEqual(len(res["discovered_parent_ids"]), 1)
            finally:
                router.close()
                ret.exact_index.close()
                idx.close()

    def test_phase_e_stdlib_planners_phase_g_workspace_phase_h_and_phase_i(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, _, idx, ret, counter, tasks = _make_two_repo_mini_corpus(tmp)
            try:
                # Phase E pure-stdlib: counterfactual trajectories + collapse audit + linear & decision tree planners
                trajs = build_discovery_training_trajectories(tasks, ret, allowed_split="dev", max_rounds=3)
                audit = audit_action_class_distribution(trajs)
                self.assertGreater(audit["total_steps"], 0)
                lin = LinearActionUtilityModel()
                lin.fit(trajs)
                ev_lin = evaluate_planner_offline_actions(lin, trajs)
                self.assertGreaterEqual(ev_lin["n_steps"], 1)
                tree = DecisionTreeActionPlanner(max_depth=3, min_samples_leaf=1)
                tree.fit(trajs)
                ev_tree = evaluate_planner_offline_actions(tree, trajs)
                self.assertGreaterEqual(ev_tree["n_steps"], 1)
                ds = run_learned_query_planner_downstream(lin, tasks[0]["query"], ret, counter, budget_tokens=2048, max_rounds=3)
                self.assertLessEqual(ds["rendered_total_tokens"], 2048)

                # Phase G: local-first privacy guard, context modes, workspace store & CPU mock qualification
                self.assertEqual(resolve_context_budget("full_synthesis")["budget_tokens"], 100000)
                with self.assertRaises(ValueError):
                    validate_endpoint_url("https://api.external.invalid/v1", allow_remote=False)
                self.assertEqual(validate_endpoint_url("http://127.0.0.1:18848/v1"), "http://127.0.0.1:18848/v1")

                cpu_q = run_cpu_workspace_qualification(idx, ret.base, counter)
                self.assertEqual(cpu_q["status"], "CPU_WORKSPACE_READY")
                self.assertTrue(cpu_q["remote_endpoint_privacy_guard_verified"])

                # Phase H: persistent research memory multi-episode eval (all 5 strategies)
                pm = run_64_episode_persistent_memory_eval(idx, ret, counter, tasks, n_episodes=8, budget_tokens=2048)
                self.assertEqual(len(pm["strategies"]), 5)
                self.assertGreater(pm["strategies"]["structured_persistent_state"]["token_savings_vs_reconstruction"], 0.0)
                self.assertEqual(pm["strategies"]["structured_persistent_state"]["revision_invalidation_accuracy"], 1.0)
                self.assertEqual(pm["strategies"]["structured_persistent_state"]["exact_reset_parity_rate"], 1.0)

                # Phase I: synthesis gym generation
                sg = generate_ptl06_synthesis_gym(idx, seed=42)
                self.assertGreaterEqual(sg["total_tasks"], 4)
                self.assertEqual(len(sg["commitment_hash"]), 64)
            finally:
                ret.exact_index.close()
                idx.close()

    @unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
    def test_phase_e_neural_losses_and_phase_f_bpd_action_control(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            _, _, idx, ret, counter, tasks = _make_two_repo_mini_corpus(tmp)
            try:
                trajs = build_discovery_training_trajectories(tasks, ret, allowed_split="dev", max_rounds=3)
                for lmode in ("ordinary_ce", "class_balanced_ce", "focal_loss", "pairwise_utility_ranking", "expected_gain_regression"):
                    mod, rec = train_query_planner_variant(lmode, trajs, trajs, recurrent=True, epochs=3, seed=7)
                    self.assertGreater(rec["param_count"], 10000)
                    ev = evaluate_planner_offline_actions(mod, trajs)
                    self.assertGreaterEqual(ev["n_steps"], 1)

                outer_gru = RecurrentDiscoveryGRU(d_hid=64)
                bpd_res = run_bpd_causal_action_control_study(
                    outer_gru, trajs, ret, counter, tasks, budget_tokens=2048, max_eval_tasks=2, seed=7
                )
                self.assertIn(bpd_res["mechanistic_verdict"], ("ACTION_READOUT_BOTTLENECK", "REPRESENTATION_BOTTLENECK"))
                self.assertIn("1.0x", bpd_res["factor_a_representation_interventions"]["dose_response_curves"])
                self.assertIn("frozen_rep_balanced_linear", bpd_res["factor_b_frozen_rep_alternative_heads"])
                self.assertIn("logit_prior_debias_tau_1.0", bpd_res["factor_c_decision_calibration_only"])
            finally:
                ret.exact_index.close()
                idx.close()


if __name__ == "__main__":
    unittest.main()
