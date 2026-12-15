"""Pure-stdlib unittest + optional PyTorch tests for PTL-05 iterative discovery & closed-loop recurrence."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from MCP.PocketTl0n.ptl05_iterative import (
    D_CAND_V5,
    D_GAP_V5,
    D_QUERY_V5,
    ITERATIVE_ACTIONS,
    PTL05_VERDICT_ENUM,
    compute_ptl05_verdict,
    execute_discovery_action,
    extract_dynamic_round_features,
    parse_observable_synthesis_intent,
    run_fixed_budget_replacement_v2_gated,
)
from MCP.PocketTl0n.identifier_retrieval import classify_query_profile
from MCP.PocketTl0n.policies import diagnose_query_gaps
from MCP.PocketTl0n.recurrent_selector import count_parameters
from MCP.PocketTl0n.retrieval import HybridRetriever
from MCP.PocketTl0n.store import ResearchIndex, build_research_db
from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer


def _build_multi_artifact_db(db_path: Path) -> ResearchIndex:
    chunks: list[dict[str, Any]] = []
    commit = "ab12cd34ef567890"
    for j in range(14):
        chunks.append({
            "repo": "BitVMArena",
            "commit_sha": commit,
            "source": f"docs/stage_{j:02d}_report.md",
            "artifact_type": "report",
            "section": f"sec_{j}",
            "revision": commit[:10],
            "ordinal": 0,
            "text": (
                f"# BitVMArena Stage {j:02d} Verification Report\n"
                f"Experiment BVM-0{j} measured recall 0.{70 + (j % 20)} at 4096 tokens using gate alpha_{j}.\n"
                + " ".join([f"stage{j}_token_{w}" for w in range(35)])
            ),
            "bonsai_tokens": 95,
            "is_superseded": False,
            "superseded_by": "",
            "metadata": {},
        })
    build_research_db(db_path, chunks, claims=[], edges=[], projects=[{"repo": "BitVMArena", "commit_sha": commit, "branch": "main"}])
    return ResearchIndex(db_path)


class TestPTL05Stdlib(unittest.TestCase):
    """Pure-stdlib PTL-05 tests (runs in hosted CI with no torch, numpy, or pytest)."""

    def test_01_synthesis_intent_and_distinct_artifact_discovery(self) -> None:
        si = parse_observable_synthesis_intent(
            "Reconstruct the multi-stage timeline in BitVMArena across 8 independent artifacts (stage_00_report.md, stage_01_report.md)."
        )
        self.assertTrue(si["is_multi_artifact_request"])
        self.assertEqual(si["requested_artifact_count"], 8)

        with tempfile.TemporaryDirectory() as td:
            idx = _build_multi_artifact_db(Path(td) / "bvm.db")
            try:
                ret = HybridRetriever(idx, dense=None, cache_searches=False)
                counter = load_bonsai_tokenizer(allow_fallback=True)
                q = (
                    "Synthesize 8 independent artifacts in BitVMArena including docs/stage_00_report.md, "
                    "docs/stage_05_report.md, docs/stage_11_report.md covering BVM-05 and alpha_11."
                )
                res = run_fixed_budget_replacement_v2_gated(ret, counter, q, budget_tokens=2048, max_rounds=3)
                self.assertEqual(res["policy"], "fixed_budget_replacement_v2_gated")
                self.assertTrue(res["packing"]["fits_budget"])
                self.assertLessEqual(res["packing"]["rendered_total_tokens"], 2048)
                # Multi-round distinct-source discovery should uncover >= 8 distinct artifacts!
                self.assertGreaterEqual(res["discovery"]["distinct_sources_discovered"], 8)

                # Observable dynamic round features must have exact dims and ZERO oracle keys
                prof = classify_query_profile(q, known_repos=["BitVMArena"])
                pool = idx.get_chunks(res["discovery"]["discovered_ids"])
                gaps = diagnose_query_gaps(prof["parsed_query"], res["packet"]["selected_chunks"], idx)
                obs = extract_dynamic_round_features(
                    q, prof, si, pool, res["packet"]["selected_chunks"], gaps,
                    budget_tokens=2048, round_idx=1, max_rounds=4, last_added=4, last_added_distinct=4,
                )
                self.assertEqual(len(obs["q_vec"]), D_QUERY_V5)
                self.assertEqual(len(obs["gap_vec"]), D_GAP_V5)
                self.assertTrue(all(len(v) == D_CAND_V5 for v in obs["cand_vecs"]))
                forbidden = {"gold_evidence_ids", "expected_facts", "expect_abstain", "is_gold"}
                self.assertTrue(forbidden.isdisjoint(set(obs.keys())))

                # Direct execute_discovery_action for missing files
                small_pool: dict[str, dict[str, Any]] = {}
                step = execute_discovery_action(
                    "fetch_missing_files_exact", ret, q, prof,
                    {"missing_files": ["docs/stage_11_report.md"]},
                    small_pool, [], round_idx=1,
                )
                self.assertGreaterEqual(step["added"], 1)
                self.assertTrue(any("stage_11_report.md" in c["source"] for c in small_pool.values()))
            finally:
                idx.close()

    def test_02_all_four_ptl05_verdict_branches(self) -> None:
        pos = {"point_delta": 0.05, "ci95_low": 0.02, "ci95_high": 0.08}
        zero = {"point_delta": 0.002, "ci95_low": -0.02, "ci95_high": 0.025}

        v_rec = compute_ptl05_verdict(
            fresh_n_roots=6, v2_vs_v1_ci=pos, iter_rec_vs_v1_ci=pos,
            iter_rec_vs_v2_ci=pos, iter_rec_vs_iter_ff_ci=pos, iter_ff_vs_v2_ci=zero,
            v2_false_abstain=0.0, iter_rec_false_abstain=0.0,
        )
        self.assertEqual(v_rec["verdict"], "ITERATIVE_RECURRENT_WINS")
        self.assertTrue(v_rec["cpu_confirmation_gate_passed_for_gpu"])

        v_ff = compute_ptl05_verdict(
            fresh_n_roots=6, v2_vs_v1_ci=pos, iter_rec_vs_v1_ci=pos,
            iter_rec_vs_v2_ci=pos, iter_rec_vs_iter_ff_ci=zero, iter_ff_vs_v2_ci=pos,
            v2_false_abstain=0.0, iter_rec_false_abstain=0.0,
        )
        self.assertEqual(v_ff["verdict"], "ITERATIVE_FEEDFORWARD_SUFFICIENT")

        v_det = compute_ptl05_verdict(
            fresh_n_roots=6, v2_vs_v1_ci=pos, iter_rec_vs_v1_ci=pos,
            iter_rec_vs_v2_ci=zero, iter_rec_vs_iter_ff_ci=zero, iter_ff_vs_v2_ci=zero,
            v2_false_abstain=0.0, iter_rec_false_abstain=0.0,
        )
        self.assertEqual(v_det["verdict"], "GATED_DETERMINISTIC_WINS")
        self.assertEqual(v_det["recommended_default_policy"], "fixed_budget_replacement_v2_gated")

        v_base = compute_ptl05_verdict(
            fresh_n_roots=6, v2_vs_v1_ci=zero, iter_rec_vs_v1_ci=zero,
            iter_rec_vs_v2_ci=zero, iter_rec_vs_iter_ff_ci=zero, iter_ff_vs_v2_ci=zero,
            v2_false_abstain=0.0, iter_rec_false_abstain=0.0,
        )
        self.assertEqual(v_base["verdict"], "BASELINE_V1_WINS")
        self.assertFalse(v_base["cpu_confirmation_gate_passed_for_gpu"])
        for v in (v_rec, v_ff, v_det, v_base):
            self.assertIn(v["verdict"], PTL05_VERDICT_ENUM)

    def test_02b_dashboard_ptl05_endpoints(self) -> None:
        import json
        import threading
        import urllib.request
        from MCP.PocketTl0n.dashboard import DASHBOARD_HTML, create_dashboard_server
        from MCP.PocketTl0n.server import PocketTl0nService

        self.assertIn("/api/ptl05/summary", DASHBOARD_HTML)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            idx = _build_multi_artifact_db(root / "dash5.db")
            p5 = root / "results" / "ptl05"
            p5.mkdir(parents=True)
            (p5 / "ptl05_summary.json").write_text(json.dumps({"primary_verdict": {"verdict": "ITERATIVE_FEEDFORWARD_SUFFICIENT"}}), encoding="utf-8")
            (p5 / "ptl05_closed_loop_trajectory.json").write_text(json.dumps({"task_id": "t1"}), encoding="utf-8")
            svc = PocketTl0nService(idx, counter=load_bonsai_tokenizer(allow_fallback=True))
            srv = create_dashboard_server(svc, host="127.0.0.1", port=0, results_dir=root / "results")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                for ep, key in (("/api/ptl05/summary", "summary"), ("/api/ptl05/trajectory", "trajectory")):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{ep}", timeout=3) as r:
                        self.assertIsNotNone(json.loads(r.read().decode("utf-8"))[key])
            finally:
                srv.shutdown()
                srv.server_close()
                idx.close()


class TestPTL05Torch(unittest.TestCase):
    """Optional PyTorch-backed PTL-05 closed-loop controller tests."""

    @unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
    def test_03_iterative_controllers_param_matched_training_and_closed_loop_episode(self) -> None:
        from MCP.PocketTl0n.ptl05_iterative import (
            FeedforwardIterativeSelector,
            IterativeRecurrentController,
            build_iterative_counterfactual_trajectories,
            measure_dynamic_closed_loop_jacobians,
            run_iterative_neural_episode,
            score_pool_with_feedforward_matched,
            train_iterative_controller,
        )

        rec = IterativeRecurrentController()
        ff = FeedforwardIterativeSelector()
        pr = count_parameters(rec)
        pf = count_parameters(ff)
        self.assertGreaterEqual(pr, 100_000)
        self.assertLessEqual(abs(pf - pr) / pr, 0.05)

        with tempfile.TemporaryDirectory() as td:
            idx = _build_multi_artifact_db(Path(td) / "loop.db")
            try:
                ret = HybridRetriever(idx, dense=None, cache_searches=False)
                counter = load_bonsai_tokenizer(allow_fallback=True)
                all_ids = [r["id"] for r in idx.db.execute("SELECT id FROM chunks ORDER BY source").fetchall()]
                tasks = [
                    {
                        "task_id": f"dev_t{i}",
                        "research_root": "BitVMArena",
                        "split": "dev",
                        "query": f"Synthesize 4 independent artifacts in BitVMArena including docs/stage_{i:02d}_report.md and docs/stage_{i+4:02d}_report.md covering BVM-0{i}.",
                        "gold_evidence_ids": [all_ids[i], all_ids[i + 4], all_ids[i + 6], all_ids[i + 8]],
                        "expect_abstain": False,
                    }
                    for i in range(4)
                ]
                trajs = build_iterative_counterfactual_trajectories(tasks, ret, counter, allowed_split="dev", budgets=(2048,), max_rounds=3)
                self.assertEqual(len(trajs), 4)
                # Leakage guard must refuse non-dev splits!
                with self.assertRaisesRegex(ValueError, "LEAKAGE GUARD"):
                    build_iterative_counterfactual_trajectories([dict(tasks[0], split="fresh_confirmation")], ret, counter, allowed_split="dev")

                tr = train_iterative_controller(rec, trajs, trajs[:2], epochs=2, lr=1e-3, seed=7)
                self.assertEqual(tr["epochs"], 2)
                tr_ff = train_iterative_controller(ff, trajs, trajs[:2], epochs=2, lr=1e-3, seed=7)
                self.assertEqual(tr_ff["epochs"], 2)

                ep = run_iterative_neural_episode(rec, ret, counter, tasks[0]["query"], budget_tokens=2048, max_rounds=3, record_trace=True)
                self.assertTrue(ep["packing"]["fits_budget"])
                self.assertGreaterEqual(ep["rounds_executed"], 1)
                self.assertEqual(len(ITERATIVE_ACTIONS), 6)

                ff_ep = score_pool_with_feedforward_matched(ff, ep["final_pool"], ret, counter, tasks[0]["query"], budget_tokens=2048, max_rounds=3)
                self.assertTrue(ff_ep["packing"]["fits_budget"])

                jac = measure_dynamic_closed_loop_jacobians(rec, trajs)
                self.assertIsInstance(jac, dict)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
