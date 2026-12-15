"""Unit & property tests for PTL-04B modules (pure stdlib unittest CI + optional PyTorch tests)."""
from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]

from MCP.PocketTl0n.dashboard import DASHBOARD_HTML, create_dashboard_server
from MCP.PocketTl0n.datagoblin_export import (
    build_datagoblin_skill_contract,
    export_datagoblin_ptl04b_package,
)
from MCP.PocketTl0n.identifier_retrieval import (
    LearnedRetrievalGate,
    char_ngram_similarity,
    classify_query_profile,
    conditional_fused_search,
    deterministic_gate_weights,
    evaluate_hard_negative_stress_cases,
    search_char_ngram,
)
from MCP.PocketTl0n.recurrent_selector import (
    D_CAND_OBS,
    D_GAP_OBS,
    D_QUERY_OBS,
    count_parameters,
    estimate_controller_flops,
    evaluate_candidate_constrained_oracle,
    evaluate_unrestricted_oracle,
    extract_observable_episode,
    score_candidates_pocketgoblin,
)
from MCP.PocketTl0n.retrieval import HybridRetriever
from MCP.PocketTl0n.scaling_and_memory import (
    PTL04B_VERDICT_ENUM,
    build_nested_scaling_corpus,
    compute_ptl04b_verdict,
    fit_scaling_relationship,
)
from MCP.PocketTl0n.server import PocketTl0nService
from MCP.PocketTl0n.store import ResearchIndex, build_research_db
from MCP.PocketTl0n.synthesis_gym import (
    SYNTHESIS_GYM_SCHEMA,
    build_ptl04b_synthesis_gym,
    verify_four_way_zero_leakage,
)
from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer


def _build_synthetic_multiroot_db(db_path: Path) -> ResearchIndex:
    """Build a small deterministic multi-root corpus DB for pure-stdlib PTL-04B tests."""
    repos = [
        ("HybridTRMLDT", "dev"),
        ("TradeLayer-Rust", "dev"),
        ("DataGoblin", "val"),
        ("Compactification", "regression"),
        ("BitVMArena", "fresh"),
        ("mandrel-oss", "fresh"),
    ]
    chunks: list[dict[str, Any]] = []
    projects: list[dict[str, Any]] = []

    for r_idx, (repo, _grp) in enumerate(repos):
        commit = f"{r_idx + 1:02x}ab34cd56ef7890"
        projects.append({"repo": repo, "commit_sha": commit, "branch": "main"})
        for j in range(10):
            art = "lean_proof" if j == 0 else ("report" if j % 2 == 0 else "code")
            src = f"src/module_{j}.lean" if art == "lean_proof" else f"reports/exp_{repo}_{j}.md"
            if art == "lean_proof":
                text = (
                    f"-- Lean theorem for {repo}\n"
                    f"theorem {repo.replace('-', '_')}_bound_{j} (h_pos : n > 0) (h_cap : k <= 16) : n + k > 0 := by\n"
                    f"  omega\n"
                    f"Additional verification note for {repo} experiment PTL-{r_idx}0{j} with accuracy 91.{j}% and 4096 tokens.\n"
                    + " ".join([f"proof_detail_{repo}_{j}_{w}" for w in range(35)])
                )
            elif j == 1:
                text = (
                    f"# Experiment Receipt {repo}-EXP-{j}\n"
                    f"Result failed negative outcome: baseline latency regressed to 412.{j} ms at 8192 context tokens.\n"
                    f"Falsified hypothesis H{j} under commit {commit} with recall 0.{50 + j}.\n"
                    + " ".join([f"receipt_detail_{repo}_{j}_{w}" for w in range(35)])
                )
            elif j == 2:
                text = (
                    f"# Contradictory Measurement {repo}-EXP-{j}\n"
                    f"However, revised benchmark contradicts prior claim and shows throughput 38.{j} tok/s.\n"
                    f"Prior baseline in paper section 3 achieved 22.{j} tok/s; commit {commit} supersedes v1.\n"
                    + " ".join([f"contra_detail_{repo}_{j}_{w}" for w in range(35)])
                )
            else:
                text = (
                    f"# Technical Artifact {repo} Unit {j}\n"
                    f"Experiment ID {repo.upper()[:4]}-0{j} measured 84.{j}% support at 2048 tokens under commit {commit}.\n"
                    f"Compared against prior work on recurrent memory compression and adaptive context packing.\n"
                    + " ".join([f"artifact_body_{repo}_{j}_{w}" for w in range(40)])
                )
            chunks.append({
                "repo": repo,
                "commit_sha": commit,
                "source": src,
                "artifact_type": art,
                "section": f"sec_{j}",
                "revision": commit[:10],
                "ordinal": j,
                "text": text,
                "bonsai_tokens": 90 + j * 5,
                "is_superseded": False,
                "superseded_by": "",
                "metadata": {},
            })

    build_research_db(db_path, chunks, claims=[], edges=[], projects=projects)
    return ResearchIndex(db_path)


class TestPTL04BStdlib(unittest.TestCase):
    """Pure-stdlib PTL-04B tests runnable under both unittest discover and pytest."""

    def test_01_identifier_query_classification_and_char_boundary_precision(self) -> None:
        p_commit = classify_query_profile("What changed at commit 8faba29d6321 in MCP/PocketTl0n/controller.py?")
        self.assertEqual(p_commit["query_class"], "commit_hash")
        self.assertEqual(len(p_commit["feature_vector"]), 12)

        p_lean = classify_query_profile("What are the assumptions of theorem secp256k1_add_assoc in Lean?")
        self.assertEqual(p_lean["query_class"], "exact_identifier")

        p_num = classify_query_profile("What exact throughput in tok/s and recall % was measured at 4096 tokens?")
        self.assertEqual(p_num["query_class"], "numerical_result")

        p_cross = classify_query_profile(
            "How does BPD depend on HybridTRMLDT recurrent checkpoints?",
            known_repos=["BPD", "HybridTRMLDT"],
        )
        self.assertEqual(p_cross["query_class"], "cross_project_dependency")

        p_conc = classify_query_profile("Explain why iterative latent refinement helps assemble compact evidence packets.")
        self.assertEqual(p_conc["query_class"], "conceptual")

        s_exact = char_ngram_similarity(["PTL-03R"], "Verified PTL-03R confirmation receipt at 4K.")
        s_near = char_ngram_similarity(["PTL-03R"], "Verified PTL-03R2 confirmation receipt at 4K.")
        self.assertGreater(s_exact, s_near + 0.5)

        w_commit = deterministic_gate_weights(p_commit)
        w_conc = deterministic_gate_weights(p_conc)
        self.assertLess(abs(sum(w_commit.values()) - 1.0), 1e-3)
        self.assertGreater(w_commit["char_ngram"], w_commit["dense"] * 5.0)
        self.assertGreater(w_conc["dense"], w_commit["dense"])

    def test_02_learned_retrieval_gate_and_hard_negative_stress(self) -> None:
        gate = LearnedRetrievalGate()
        feats = [
            [1, 0, 0, 1, 0, 0, 0, 0, 0, 0.5, 0.3, 0.5],
            [0, 0, 0, 0, 0, 0, 1, 0, 0, 0.0, 0.0, 0.1],
        ] * 8
        utils = [
            [0.5, 1.0, 0.1, 0.2],
            [0.4, 0.1, 1.0, 0.5],
        ] * 8
        fit = gate.fit(feats, utils, epochs=120, lr=0.4)
        self.assertEqual(fit["trained_examples"], 16)
        w_hash = gate.predict_weights(feats[0])
        w_conc = gate.predict_weights(feats[1])
        self.assertGreater(w_hash["char_ngram"], w_conc["char_ngram"])
        self.assertGreater(w_conc["dense"], w_hash["dense"])

        gate2 = LearnedRetrievalGate.from_dict(gate.to_dict())
        self.assertEqual(gate2.predict_weights(feats[0]), w_hash)

        hn = evaluate_hard_negative_stress_cases(embedder=None)
        self.assertGreaterEqual(hn["n_cases"], 6)
        self.assertGreaterEqual(hn["hit_at_1"]["conditional_fusion"], hn["hit_at_1"]["bm25_tok"])
        self.assertGreaterEqual(hn["hit_at_1"]["char_ngram"], 0.8)

    def test_03_search_char_ngram_and_conditional_fusion_on_db(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = _build_synthetic_multiroot_db(Path(td) / "synth.db")
            try:
                ret = HybridRetriever(idx, dense=None, cache_searches=False)
                hits = search_char_ngram(ret, "At commit 05ab34cd56 in BitVMArena, check theorem BitVMArena_bound_0")
                self.assertGreater(len(hits), 0)
                self.assertEqual(hits[0]["repo"], "BitVMArena")

                fused = conditional_fused_search(ret, "At commit 05ab34cd56 in BitVMArena, check theorem BitVMArena_bound_0")
                self.assertIn(fused["query_class"], ("commit_hash", "exact_identifier"))
                self.assertGreater(len(fused["results"]), 0)
                self.assertEqual(fused["results"][0]["repo"], "BitVMArena")
            finally:
                idx.close()

    def test_04_synthesis_gym_four_way_zero_leakage_and_k_units(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = _build_synthetic_multiroot_db(Path(td) / "gym.db")
            try:
                gym = build_ptl04b_synthesis_gym(idx, seed=42, max_standard_per_root=8, include_synthesis=True)
                self.assertEqual(gym["schema"], SYNTHESIS_GYM_SCHEMA)
                self.assertTrue(gym["leakage_audit"]["passed"])
                recheck = verify_four_way_zero_leakage(idx, gym)
                self.assertTrue(recheck["passed"])
                self.assertEqual(set(gym["active_roots_by_split"]["fresh_confirmation"]), {"BitVMArena", "mandrel-oss"})
                self.assertIn("Compactification", gym["active_roots_by_split"]["regression"])
                for k_str in ("2", "4", "8"):
                    self.assertGreaterEqual(gym["synthesis_counts_by_k"].get(k_str, 0), 2)
                for t in gym["tasks"]:
                    if t["is_synthesis"]:
                        self.assertEqual(len(t["gold_evidence_ids"]), int(t["required_evidence_units"]))
                        gmap = idx.get_chunks(t["gold_evidence_ids"])
                        distinct_srcs = {(c["repo"], c["source"]) for c in gmap.values()}
                        self.assertEqual(len(distinct_srcs), int(t["required_evidence_units"]))
            finally:
                idx.close()

    def test_05_observable_episode_zero_oracle_leakage_and_oracles(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idx = _build_synthetic_multiroot_db(Path(td) / "obs.db")
            try:
                ret = HybridRetriever(idx, dense=None, cache_searches=False)
                counter = load_bonsai_tokenizer(allow_fallback=True)
                q = "What did BitVMArena measure in BitVMArena_bound_0?"
                cands = conditional_fused_search(ret, q, limit=12)["results"]
                ep = extract_observable_episode(q, cands, budget_tokens=2048, index=idx)
                self.assertEqual(len(ep["query_vec"]), D_QUERY_OBS)
                self.assertEqual(len(ep["gap_vec"]), D_GAP_OBS)
                self.assertEqual(len(ep["cand_vecs"]), len(ep["candidates"]))
                self.assertTrue(all(len(v) == D_CAND_OBS for v in ep["cand_vecs"]))
                forbidden = {"gold_evidence_ids", "expected_facts", "expect_abstain", "is_gold", "family"}
                self.assertTrue(forbidden.isdisjoint(set(ep.keys())))
                for c in ep["candidates"]:
                    self.assertTrue(forbidden.isdisjoint(set(c.keys())))

                pg_scores = score_candidates_pocketgoblin(q, ep["candidates"])
                self.assertEqual(len(pg_scores), len(ep["candidates"]))

                all_rows = idx.db.execute("SELECT id FROM chunks WHERE repo='BitVMArena' LIMIT 4").fetchall()
                task = {"task_id": "t1", "query": q, "gold_evidence_ids": [r["id"] for r in all_rows], "expect_abstain": False}
                cc = evaluate_candidate_constrained_oracle(task, cands, budget_tokens=1024, counter=counter)
                ur = evaluate_unrestricted_oracle(task, idx, budget_tokens=1024, counter=counter)
                self.assertLessEqual(cc["gold_recall"], ur["gold_recall"] + 1e-6)
            finally:
                idx.close()

    def test_06_nested_scaling_corpus_fit_and_all_six_verdicts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            db_full = Path(td) / "full.db"
            idx = _build_synthetic_multiroot_db(db_full)
            try:
                gold_ids = [r["id"] for r in idx.db.execute("SELECT id FROM chunks WHERE repo='BitVMArena' LIMIT 3").fetchall()]
            finally:
                idx.close()

            db_small = Path(td) / "small.db"
            st = build_nested_scaling_corpus(
                db_small, base_10m_db=db_full, extra_100m_db=None,
                target_unique_tokens=1500, required_chunk_ids=gold_ids,
            )
            self.assertGreaterEqual(st["unique_bonsai_tokens"], 1500)
            s_idx = ResearchIndex(db_small)
            try:
                found = s_idx.get_chunks(gold_ids)
                self.assertEqual(set(found.keys()), set(gold_ids))
            finally:
                s_idx.close()

        fit_bad = fit_scaling_relationship([1, 2], [0.5, 0.6], x_name="k", y_name="y", min_points=4)
        self.assertEqual(fit_bad["status"], "inadequately_sampled")
        fit_ok = fit_scaling_relationship([512, 1024, 2048, 4096], [0.4, 0.55, 0.70, 0.85], x_name="B", y_name="y")
        self.assertEqual(fit_ok["status"], "fit_ok")
        self.assertGreater(fit_ok["r_squared"], 0.99)

        pos_ci = {"point_delta": 0.06, "ci95_low": 0.02, "ci95_high": 0.10}
        zero_ci = {"point_delta": 0.002, "ci95_low": -0.02, "ci95_high": 0.025}
        neg_ci = {"point_delta": -0.03, "ci95_low": -0.06, "ci95_high": -0.005}

        v1 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=2, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=pos_ci, recurrent_vs_feedforward_ci=pos_ci,
            recurrent_vs_compute_matched_ci=pos_ci, feedforward_vs_deterministic_ci=zero_ci,
            candidate_constrained_oracle_recall=0.9, unrestricted_oracle_recall=0.95,
            unrestricted_512_granularity_blocked_rate=0.1, recurrent_false_abstain_rate=0.0,
        )
        self.assertEqual(v1["verdict"], "INSUFFICIENT_CONFIRMATION_ROOTS")

        v2 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=6, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=pos_ci, recurrent_vs_feedforward_ci=pos_ci,
            recurrent_vs_compute_matched_ci=pos_ci, feedforward_vs_deterministic_ci=zero_ci,
            candidate_constrained_oracle_recall=0.9, unrestricted_oracle_recall=0.95,
            unrestricted_512_granularity_blocked_rate=0.1, recurrent_false_abstain_rate=0.02,
        )
        self.assertEqual(v2["verdict"], "RECURRENT_SELECTOR_WINS")
        self.assertTrue(v2["cpu_confirmation_gate_passed_for_gpu"])

        v3 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=6, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=pos_ci, recurrent_vs_feedforward_ci=zero_ci,
            recurrent_vs_compute_matched_ci=zero_ci, feedforward_vs_deterministic_ci=pos_ci,
            candidate_constrained_oracle_recall=0.9, unrestricted_oracle_recall=0.95,
            unrestricted_512_granularity_blocked_rate=0.1, recurrent_false_abstain_rate=0.02,
        )
        self.assertEqual(v3["verdict"], "FEEDFORWARD_SELECTOR_SUFFICIENT")

        v4 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=6, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=zero_ci, recurrent_vs_feedforward_ci=zero_ci,
            recurrent_vs_compute_matched_ci=zero_ci, feedforward_vs_deterministic_ci=zero_ci,
            candidate_constrained_oracle_recall=0.45, unrestricted_oracle_recall=0.85,
            unrestricted_512_granularity_blocked_rate=0.1, recurrent_false_abstain_rate=0.02,
        )
        self.assertEqual(v4["verdict"], "RETRIEVAL_DISCOVERY_BOTTLENECK")

        v5 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=6, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=zero_ci, recurrent_vs_feedforward_ci=zero_ci,
            recurrent_vs_compute_matched_ci=zero_ci, feedforward_vs_deterministic_ci=zero_ci,
            candidate_constrained_oracle_recall=0.82, unrestricted_oracle_recall=0.88,
            unrestricted_512_granularity_blocked_rate=0.65, recurrent_false_abstain_rate=0.02,
        )
        self.assertEqual(v5["verdict"], "EVIDENCE_GRANULARITY_BOTTLENECK")

        v6 = compute_ptl04b_verdict(
            fresh_confirmation_n_roots=6, zero_leakage_passed=True,
            recurrent_vs_deterministic_ci=neg_ci, recurrent_vs_feedforward_ci=zero_ci,
            recurrent_vs_compute_matched_ci=zero_ci, feedforward_vs_deterministic_ci=neg_ci,
            candidate_constrained_oracle_recall=0.85, unrestricted_oracle_recall=0.90,
            unrestricted_512_granularity_blocked_rate=0.15, recurrent_false_abstain_rate=0.02,
        )
        self.assertEqual(v6["verdict"], "DETERMINISTIC_SELECTOR_WINS")
        self.assertEqual(v6["recommended_default_policy"], "fixed_budget_replacement")
        for v in (v1, v2, v3, v4, v5, v6):
            self.assertIn(v["verdict"], PTL04B_VERDICT_ENUM)

    def test_07_datagoblin_export_contract_and_safety_invariants(self) -> None:
        contract = build_datagoblin_skill_contract()
        self.assertEqual(contract["observation_space"]["query_features_dim"], D_QUERY_OBS)
        self.assertEqual(contract["observation_space"]["gap_and_budget_features_dim"], D_GAP_OBS)
        self.assertEqual(contract["observation_space"]["candidate_features_dim"], D_CAND_OBS)
        self.assertFalse(contract["environment"]["oracle_access_at_inference"])

        dev_ex = [{
            "task_id": "t_dev_1",
            "research_root": "TradeLayer-Rust",
            "split": "dev",
            "budget_tokens": 2048,
            "q_vec": [0.1] * D_QUERY_OBS,
            "gap_vec": [0.2] * D_GAP_OBS,
            "cand_vecs": [[0.3] * D_CAND_OBS, [0.1] * D_CAND_OBS],
            "cand_targets": [0.95, 0.05],
            "action_label": 2,
            "stop_target": 0.25,
            "expect_abstain": False,
        }]
        with tempfile.TemporaryDirectory() as td:
            res = export_datagoblin_ptl04b_package(
                Path(td),
                corpus_snapshot="a" * 64,
                gym_commitment_hash="b" * 64,
                dev_examples=dev_ex,
                dev_roots=["TradeLayer-Rust"],
                fresh_confirmation_roots=["BitVMArena"],
                checkpoint_records=[{"arch_name": "recurrent_trm_selector", "param_count": 247688, "sha256": "c" * 64}],
                transfer_summary={"delta": 0.01, "fresh_confirmation_task_count": 10},
                verdict={"verdict": "DETERMINISTIC_SELECTOR_WINS", "recommended_default_policy": "fixed_budget_replacement"},
            )
            handoff = res["handoff"]
            self.assertEqual(handoff["schema_version"], "1.0")
            self.assertFalse(handoff["raw_content_in_manifest"])
            self.assertFalse(handoff["evaluation_items_exported_to_training"])
            self.assertFalse(handoff["sorter_output_is_authority"])
            self.assertFalse(handoff["larger_model_training_permitted"])
            self.assertFalse(handoff["checkpoints_external_registry"]["weights_committed_to_git"])

            bad_ex = [dict(dev_ex[0], split="fresh_confirmation")]
            with self.assertRaisesRegex(ValueError, "LEAKAGE GUARD"):
                export_datagoblin_ptl04b_package(
                    Path(td), corpus_snapshot="a" * 64, gym_commitment_hash="b" * 64,
                    dev_examples=bad_ex, dev_roots=["TradeLayer-Rust"], fresh_confirmation_roots=["BitVMArena"],
                    checkpoint_records=[], transfer_summary={},
                    verdict={"verdict": "DETERMINISTIC_SELECTOR_WINS", "recommended_default_policy": "fixed_budget_replacement"},
                )

    def test_08_dashboard_ptl04b_endpoints_and_ui(self) -> None:
        self.assertIn("PTL-04B Recurrent &amp; MechInterp", DASHBOARD_HTML)
        self.assertIn("/api/ptl04b/trajectory", DASHBOARD_HTML)
        self.assertIn("/api/ptl04b/mechinterp", DASHBOARD_HTML)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            idx = _build_synthetic_multiroot_db(root / "dash.db")
            p4_dir = root / "results" / "ptl04b"
            p4_dir.mkdir(parents=True)
            (p4_dir / "ptl04b_summary.json").write_text(json.dumps({"verdict": {"verdict": "DETERMINISTIC_SELECTOR_WINS"}}), encoding="utf-8")
            (p4_dir / "dashboard_trajectory_sample.json").write_text(json.dumps({"loop_steps": [{"loop": 1, "action": "stop"}]}), encoding="utf-8")
            (p4_dir / "compression_scaling_results.json").write_text(json.dumps({"budget_ladder_fresh_confirmation": {}}), encoding="utf-8")
            (p4_dir / "bpd_mechinterp_receipt.json").write_text(json.dumps({"probe_to_causal_correspondence": {"total_concepts": 6}}), encoding="utf-8")

            svc = PocketTl0nService(idx, counter=load_bonsai_tokenizer(allow_fallback=True))
            srv = create_dashboard_server(svc, host="127.0.0.1", port=0, results_dir=root / "results")
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            try:
                for ep, key in (
                    ("/api/ptl04b/overview", "summary"),
                    ("/api/ptl04b/trajectory", "trajectory"),
                    ("/api/ptl04b/scaling", "scaling"),
                    ("/api/ptl04b/mechinterp", "mechinterp"),
                ):
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}{ep}", timeout=3) as r:
                        body = json.loads(r.read().decode("utf-8"))
                        self.assertIsNotNone(body[key])
            finally:
                srv.shutdown()
                srv.server_close()
                idx.close()


class TestPTL04BTorch(unittest.TestCase):
    """Optional PyTorch-backed PTL-04B tests (cleanly skipped in pure stdlib CI)."""

    @unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
    def test_09_neural_selectors_param_and_compute_matching_and_hooks(self) -> None:
        from MCP.PocketTl0n.recurrent_selector import (
            ComputeMatchedFeedforwardSelector,
            FeedforwardSelector,
            GRUEvidenceSelector,
            RecurrentEvidenceSelector,
            build_counterfactual_training_examples,
            train_selector_model,
        )

        rec = RecurrentEvidenceSelector()
        ff = FeedforwardSelector()
        cm = ComputeMatchedFeedforwardSelector()
        gru = GRUEvidenceSelector()

        p_rec = count_parameters(rec)
        p_ff = count_parameters(ff)
        p_gru = count_parameters(gru)
        p_cm = count_parameters(cm)

        for p in (p_rec, p_ff, p_gru, p_cm):
            self.assertGreaterEqual(p, 100_000)
            self.assertLessEqual(p, 5_000_000)
        self.assertLessEqual(abs(p_ff - p_rec) / p_rec, 0.05)
        self.assertLessEqual(abs(p_gru - p_rec) / p_rec, 0.05)
        self.assertEqual(
            estimate_controller_flops(rec.arch_name, 32, 4),
            estimate_controller_flops(cm.arch_name, 32, 4),
        )

        q = torch.randn(2, D_QUERY_OBS)
        g = torch.randn(2, D_GAP_OBS)
        c = torch.randn(2, 6, D_CAND_OBS)
        m = torch.ones(2, 6, dtype=torch.bool)
        for k in (1, 2, 4, 8, 16):
            out = rec(q, g, c, m, n_loops=k, record_states=True)
            self.assertEqual(len(out["trace"]), k)
            self.assertEqual(tuple(out["cand_logits"].shape), (2, 6))

        base_out = rec(q, g, c, m, n_loops=4)

        def _zero_req(loop_idx: int, slots: dict[str, Any]) -> dict[str, Any]:
            if loop_idx == 1:
                slots = dict(slots)
                slots["h_req"] = torch.zeros_like(slots["h_req"]) + 5.0
            return slots

        int_out = rec(q, g, c, m, n_loops=4, intervention_fn=_zero_req)
        self.assertFalse(torch.allclose(base_out["cand_logits"], int_out["cand_logits"]))

        out_fresh1 = rec(q, g, c, m, n_loops=4, prev_state=None)
        out_carry = rec(q, g, c, m, n_loops=4, prev_state=base_out["final_state"])
        out_reset = rec(q, g, c, m, n_loops=4, prev_state=None)
        self.assertTrue(torch.allclose(out_fresh1["cand_logits"], out_reset["cand_logits"]))
        self.assertFalse(torch.allclose(out_fresh1["cand_logits"], out_carry["cand_logits"]))

        with self.assertRaisesRegex(ValueError, "SPLIT LEAKAGE"):
            build_counterfactual_training_examples([{"split": "fresh_confirmation", "query": "x"}], None, None)  # type: ignore[arg-type]

        ex = [{
            "task_id": f"e{i}", "research_root": "r0", "split": "dev", "budget_tokens": 2048,
            "q_vec": [0.1 * ((i % 3) + 1)] * D_QUERY_OBS,
            "gap_vec": [0.2] * D_GAP_OBS,
            "cand_vecs": [[0.9 if j == 0 else 0.1] * D_CAND_OBS for j in range(4)],
            "cand_targets": [0.95, 0.05, 0.05, 0.05],
            "action_label": 4, "stop_target": 0.9,
        } for i in range(12)]
        tr = train_selector_model(rec, ex, ex[:4], epochs=3, batch_size=6, lr=1e-3, train_loops=2, seed=7)
        self.assertEqual(tr["epochs"], 3)
        self.assertEqual(tr["param_count"], p_rec)

    @unittest.skipIf(torch is None, "PyTorch unavailable in pure-stdlib CI")
    def test_10_bpd_mechinterp_and_persistent_state_end_to_end(self) -> None:
        from MCP.PocketTl0n.bpd_mechinterp import run_bpd_mechanistic_campaign
        from MCP.PocketTl0n.recurrent_selector import RecurrentEvidenceSelector
        from MCP.PocketTl0n.scaling_and_memory import evaluate_persistent_state_memory

        torch.manual_seed(11)
        model = RecurrentEvidenceSelector()
        init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        with torch.no_grad():
            for p in model.shared_loop.parameters():
                p.add_(0.02 * torch.randn_like(p))

        eps = [{
            "task_id": f"ep_{i}",
            "research_root": f"root_{i % 3}",
            "split": "dev" if i < 6 else "fresh_confirmation",
            "q_vec": [0.2 if (i + j) % 2 == 0 else 0.0 for j in range(D_QUERY_OBS)],
            "gap_vec": [0.3 if j < 7 else 0.7 for j in range(D_GAP_OBS)],
            "cand_vecs": [[0.1 * ((j + k) % 5) for k in range(D_CAND_OBS)] for j in range(5)],
        } for i in range(12)]

        mech = run_bpd_mechanistic_campaign(model, eps[:6], eps[6:], init_state_dict=init_sd, n_loops=4, patch_loop=2, seed=11)
        self.assertTrue(mech["bpd_protocol_compliance"]["probes_trained_dev_only"])
        self.assertTrue(mech["bpd_protocol_compliance"]["sealed_bpd_cohorts_untouched"])
        self.assertEqual(len(mech["observational_probes"]["by_concept"]), 6)
        self.assertEqual(len(mech["native_model_causal_interventions"]["by_concept"]), 6)
        c0 = next(iter(mech["native_model_causal_interventions"]["by_concept"].values()))["interventions"]
        for key in (
            "activation_patching",
            "shuffled_state_control",
            "subspace_ablation_probe",
            "subspace_ablation_random_sham",
            "recurrent_state_swap",
            "rank_one_probe",
            "rank_one_random_sham",
        ):
            self.assertIn(key, c0)
        self.assertIn("effective_recurrent_jacobians", mech["spectral_and_jacobian_witnesses"])
        self.assertIn("loop_4", mech["spectral_and_jacobian_witnesses"]["effective_recurrent_jacobians"])

        with tempfile.TemporaryDirectory() as td:
            idx = _build_synthetic_multiroot_db(Path(td) / "persist.db")
            try:
                ret = HybridRetriever(idx, dense=None, cache_searches=False)
                counter = load_bonsai_tokenizer(allow_fallback=True)
                gym = build_ptl04b_synthesis_gym(idx, seed=42, max_standard_per_root=6, include_synthesis=False)
                fresh_std = [t for t in gym["tasks"] if t["split"] == "fresh_confirmation"]
                per = evaluate_persistent_state_memory(model, ret, counter, fresh_std, budget_tokens=1024, n_loops=2)
                self.assertEqual(
                    set(per["aggregate_by_mode"].keys()),
                    {"recurrent_state_persistence", "structured_external_session", "complete_reconstruction"},
                )
                self.assertEqual(per["aggregate_by_mode"]["recurrent_state_persistence"]["reset_correctness"], 1.0)
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
