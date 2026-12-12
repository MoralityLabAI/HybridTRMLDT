"""PTL-03R Comprehensive CPU & Stdlib-Only Property and Unit Tests.

Covers:
  1. CodeQL clear-text logging fix in corpus.py (_public_cli_receipt strips secret/exclusion details)
  2. PTL-03R v2 Gym: whole-identifier Lean extraction, premise audit rejections, Union-Find
     common-root grouping, zero cross-split leakage, and observable-only query stripping
  3. 3-tier context packer property tests:
     - Exact rendered budget overflow invariant across random budgets & chunk sizes
     - Duplicate ID deduplication keeping highest retention tier
     - Budget-aware skipping of oversized candidates (continue, not break)
     - Clipped evidence visible-span provenance in XML, verify_citation, and audit_scorer
     - Stale-revision demotion/skipping vs historical comparison preservation
     - Deterministic eviction & replacement (mandatory NEVER evicted, protected preserved,
       replaceable evicted strictly on positive utility gain)
  4. All 9 interchangeable policies (A-H + M):
     - Zero oracle leakage guard (non-oracle policies reject oracle_gold_ids)
     - Search-before-expansion closes observable gaps within fixed budget before expanding
     - Provisional abstention triggers on absent distinctive symbols without blind expansion
  5. Pareto metrics, root-level paired bootstrap CIs, and 9-action counterfactual trajectories
  6. Next GPU harness (CPU mock dry-run): full selected_ids & visible_spans, prompt SHA-256,
     output_reserve >= 512 enforcement, Latin-square randomized order balance, cold vs warm
     cache modes, fail-closed uncontended GPU lease, and genuine_relevant_100k vs
     distractor_padded_100k controls.
"""
from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from MCP.PocketTl0n.audit_scorer import score_answer_row
from MCP.PocketTl0n.controller import (
    RETENTION_MANDATORY,
    RETENTION_PROTECTED,
    RETENTION_REPLACEABLE,
    pack_context_packet_v2,
    replace_low_value_evidence,
)
from MCP.PocketTl0n.corpus import _public_cli_receipt
from MCP.PocketTl0n.gpu_harness_v2 import (
    GpuHarnessConfig,
    GpuLeaseSpec,
    build_100k_packet_arms,
    build_balanced_randomized_schedule,
    run_matched_gpu_pilot,
    verify_uncontended_gpu_lease,
)
from MCP.PocketTl0n.gym_v2 import (
    audit_task_premise,
    build_research_gym_v2,
    compute_leakage_free_roots,
    observable_task_input,
    verify_zero_split_leakage,
)
from MCP.PocketTl0n.pareto_eval import (
    COUNTERFACTUAL_ACTIONS,
    compute_ptl03r_verdict,
    evaluate_counterfactual_actions_for_task,
    evaluate_policy_on_tasks,
    export_counterfactual_bundle,
    paired_root_bootstrap_ci,
)
from MCP.PocketTl0n.policies import (
    ControllerConfig,
    POLICY_NAMES,
    diagnose_query_gaps,
    parse_observable_query,
    run_policy,
)
from MCP.PocketTl0n.retrieval import DenseIndex, HashEmbedder, HybridRetriever
from MCP.PocketTl0n.store import ResearchIndex, build_research_db, digest, wire
from MCP.PocketTl0n.tokenizer import TokenCounter


def _cid(tag: str) -> str:
    return (tag * 64)[:64].lower()


def _make_rich_fixture_db(td: Path) -> tuple[Path, Path, dict]:
    db_path = td / "ptl03r_fixture.db"
    dense_dir = td / "dense"

    def _mk(repo: str, root: str, src: str, rev: str, atype: str, sec: str, text: str, *, sup: bool = False, sup_by: str = "") -> dict:
        csha = digest(text)
        cid = digest(wire([repo, src, rev, 0, csha]))
        return {
            "_id": cid,
            "id": cid,
            "repo": repo,
            "commit_sha": rev + "000000",
            "source": src,
            "artifact_type": atype,
            "section": sec,
            "revision": rev,
            "ordinal": 0,
            "text": text,
            "bonsai_tokens": max(16, len(text.split()) + 8),
            "is_superseded": sup,
            "superseded_by": sup_by,
            "metadata": {"root": root, "is_head": not sup},
        }

    # Build 6 distinct roots (plus 2 repos sharing duplicated blobs to test Union-Find!)
    # Root 1: AlphaLab + AlphaMirror (share 6 identical blobs -> MUST merge into ONE common root!)
    c_new = _mk(
        "AlphaLab", "AlphaLab", "experiments/exp42/RESULTS.md", "rev_new_42a", "receipt", "Summary",
        "Experiment EXP-42 achieved exact_local=13 and mean_nll=0.008083 on the 64-root cohort; "
        "superseded prior pilot rev_old_42a. Builds on prior work arXiv:1807.03819. "
        "This updated run explicitly contradicts the provisional pilot verdict READY_FOR_CONFIRMATION with REDESIGN_OR_PILOT_ONLY. "
        + ("background measurement notes " * 14),
    )
    c_old = _mk(
        "AlphaLab", "AlphaLab", "experiments/exp42/RESULTS.md", "rev_old_42a", "receipt", "Summary",
        "Initial pilot EXP-42 reported exact_local=9 and provisional verdict READY_FOR_CONFIRMATION before calibration. "
        + ("pilot notes " * 14),
        sup=True, sup_by=c_new["_id"],
    )
    # 6 identical blobs mirrored into AlphaMirror to verify Union-Find merges AlphaLab + AlphaMirror
    shared_blobs = []
    for k in range(6):
        txt = f"Shared mirrored research protocol note {k} describing AlphaLab calibration and exact_local checks " + ("detail " * 25)
        shared_blobs.append(_mk("AlphaLab", "AlphaLab", f"shared/note_{k}.md", "rev_new_42a", "report", f"Note {k}", txt))
        shared_blobs.append(_mk("AlphaMirror", "AlphaMirror", f"mirror/note_{k}.md", "rev_mir_01", "report", f"Note {k}", txt))

    c_alpha_dep = _mk(
        "AlphaMirror", "AlphaMirror", "docs/integration.md", "rev_mir_01", "report", "Integration",
        "AlphaMirror depends on AlphaLab experiments/exp42/RESULTS.md for EXP-42 calibration and exact_local verification. "
        + ("cross repo integration context " * 14),
    )

    # Root 2: BetaLean (Lean theorems including block_ffn8960 to verify zero regex truncation!)
    c_lean_1 = _mk(
        "BetaLean", "BetaLean", "lean/GW01.lean", "rev_lean_01", "proof", "block_ffn8960",
        "theorem block_ffn8960 : 2 * 2048 * 2048 = 8388608 := by decide\n"
        "theorem modal_sound (h_pos : Nat) (h_wf : h_pos > 0) : h_pos >= 1 := by omega\n"
        + ("-- proof comment padding " * 10),
    )
    c_lean_2 = _mk(
        "BetaLean", "BetaLean", "lean/Neg.lean", "rev_lean_01", "negative_result", "FailedProof",
        "Negative result: BetaLean theorem search failed to converge under 16-loop depth; "
        "redesign_or_pilot_only after veto on latency_ms=412.5 and regression of 4.2pp. "
        + ("analysis details " * 12),
    )

    # Root 3: GammaSys (fresh independent root)
    c_gam_1 = _mk(
        "GammaSys", "GammaSys", "reports/bench_g1.md", "rev_gam_01", "receipt", "Throughput",
        "GammaSys hardware benchmark recorded decode_tps=47.5 and p95_latency_ms=142.8 across 128 queries. "
        "Follow-up to prior work arXiv:1909.11942 on shared-weight recurrence. "
        + ("system telemetry " * 14),
    )
    c_gam_2 = _mk(
        "GammaSys", "GammaSys", "reports/conflict_g1.md", "rev_gam_01", "negative_result", "Discrepancy",
        "Numeric portability failure: cross-host CPU replay diverged from reference and changed 27/49152 bits; "
        "explicitly contradicts prior exact-replay claim and failed to reproduce zero-diff lock. "
        + ("portability audit " * 14),
    )

    # Root 4: DeltaTopo (fresh independent root)
    c_del_1 = _mk(
        "DeltaTopo", "DeltaTopo", "papers/sheaf_v2.md", "rev_del_01", "paper", "SheafBounds",
        "DeltaTopo sheaf_gap_score=0.842 extends prior work arXiv:1603.08983 with adaptive halting. "
        + ("topological derivations " * 14),
    )
    c_del_2 = _mk(
        "DeltaTopo", "DeltaTopo", "lean/Sheaf.lean", "rev_del_01", "proof", "sheaf_exact_bound",
        "lemma sheaf_exact_bound (n : Nat) (hn : n >= 2) : n + 1 >= 3 := by omega\n"
        + ("-- sheaf lemma commentary " * 10),
    )

    # Root 5: EpsilonCtrl (fresh independent root + false-positive git log that MUST be rejected by premise audit!)
    c_eps_1 = _mk(
        "EpsilonCtrl", "EpsilonCtrl", "reports/ctrl_eval.md", "rev_eps_01", "receipt", "Control",
        "EpsilonCtrl closed-loop run achieved control_regret=0.031 and stability_margin=0.914. "
        "This result falsified the earlier open-loop hypothesis that failed to stabilize under noise. "
        + ("control analysis " * 14),
    )
    c_eps_git_fp = _mk(
        "EpsilonCtrl", "EpsilonCtrl", "reports/commit_status.md", "rev_eps_01", "report", "Commit status",
        "## Commit status\nNo commit was created because path is not a git repository: fatal: not a git repository.",
    )

    # Root 6: ZetaInterp (fresh independent root)
    c_zet_1 = _mk(
        "ZetaInterp", "ZetaInterp", "reports/percolation_r1.md", "rev_zet_01", "receipt", "Percolation",
        "ZetaInterp recorded critical_pc=0.5927 and cluster_ratio=0.774. "
        "Pilot run was interrupted with negative result below threshold on sparse regime. "
        + ("percolation measurements " * 14),
    )

    chunks = [c_new, c_old, *shared_blobs, c_alpha_dep, c_lean_1, c_lean_2, c_gam_1, c_gam_2, c_del_1, c_del_2, c_eps_1, c_eps_git_fp, c_zet_1]
    edges = [
        {"edge_id": digest("e_sup"), "src_id": c_new["_id"], "dst_id": c_old["_id"], "edge_type": "supersedes", "evidence_id": c_new["_id"], "repo": "AlphaLab"},
        {"edge_id": digest("e_dep"), "src_id": c_alpha_dep["_id"], "dst_id": c_new["_id"], "edge_type": "depends_on", "evidence_id": c_alpha_dep["_id"], "repo": "AlphaMirror", "metadata": {"cross_repo": True}},
        {"edge_id": digest("e_con1"), "src_id": c_gam_2["_id"], "dst_id": c_gam_1["_id"], "edge_type": "contradicts", "evidence_id": c_gam_2["_id"], "repo": "GammaSys"},
        {"edge_id": digest("e_con_fp"), "src_id": c_eps_git_fp["_id"], "dst_id": c_eps_git_fp["_id"], "edge_type": "contradicts", "evidence_id": c_eps_git_fp["_id"], "repo": "EpsilonCtrl"},
        {"edge_id": digest("e_fal"), "src_id": c_eps_1["_id"], "dst_id": c_eps_1["_id"], "edge_type": "falsifies", "evidence_id": c_eps_1["_id"], "repo": "EpsilonCtrl"},
    ]
    claims = [
        {"claim_id": "cl_exp42_new", "claim_type": "empirical_finding", "statement": "EXP-42 exact_local=13 REDESIGN_OR_PILOT_ONLY", "status": "active", "primary_evidence_id": c_new["_id"], "repo": "AlphaLab", "commit_sha": c_new["commit_sha"], "revision": c_new["revision"], "source": c_new["source"]},
        {"claim_id": "cl_exp42_old", "claim_type": "empirical_finding", "statement": "EXP-42 exact_local=9 READY_FOR_CONFIRMATION", "status": "superseded", "primary_evidence_id": c_old["_id"], "repo": "AlphaLab", "commit_sha": c_old["commit_sha"], "revision": c_old["revision"], "source": c_old["source"]},
        {"claim_id": "cl_gam_con", "claim_type": "empirical_finding", "statement": "Cross-host CPU replay changed 27/49152 bits", "status": "disputed", "primary_evidence_id": c_gam_2["_id"], "repo": "GammaSys", "commit_sha": c_gam_2["commit_sha"], "revision": c_gam_2["revision"], "source": c_gam_2["source"]},
    ]
    projects = [
        {"repo": r, "commit_sha": "abc123", "branch": "main"}
        for r in ("AlphaLab", "AlphaMirror", "BetaLean", "GammaSys", "DeltaTopo", "EpsilonCtrl", "ZetaInterp")
    ]
    build_research_db(db_path, chunks, claims=claims, edges=edges, projects=projects)
    idx = ResearchIndex(db_path)
    try:
        DenseIndex.build(idx, dense_dir, embedder=HashEmbedder(dim=128))
    finally:
        idx.close()
    return db_path, dense_dir, {
        "c_new": c_new, "c_old": c_old, "c_alpha_dep": c_alpha_dep,
        "c_lean_1": c_lean_1, "c_gam_1": c_gam_1, "c_gam_2": c_gam_2,
        "c_eps_git_fp": c_eps_git_fp, "c_zet_1": c_zet_1,
    }


class TestPTL03R(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.db_path, self.dense_dir, self.fx = _make_rich_fixture_db(Path(self.td.name))
        self.idx = ResearchIndex(self.db_path)
        self.addCleanup(self.idx.close)
        self.dense = DenseIndex(self.dense_dir, embedder=HashEmbedder(dim=128))
        self.addCleanup(self.dense.close)
        self.counter = TokenCounter("test:regex", False, 0)
        self.ret = HybridRetriever(self.idx, dense=self.dense)

    # ------------------------------------------------------------------
    # 1. CodeQL clear-text logging repair test
    # ------------------------------------------------------------------
    def test_01_public_cli_receipt_strips_sensitive_exclusion_details(self) -> None:
        raw_receipt = {
            "snapshot": "abc",
            "chunks": 100,
            "unique_blobs": 90,
            "total_bonsai_tokens": 50000,
            "unique_bonsai_tokens": 45000,
            "claims": 12,
            "edges": 8,
            "build_seconds": 1.2,
            "db_bytes": 4096,
            "manifest_sha256": "deadbeef",
            "excluded_files_total": 3,
            "exclusions": {"secret_types": {"bip32_xprv": 1}, "secret_content": 1},
        }
        pub = _public_cli_receipt(raw_receipt)
        self.assertNotIn("exclusions", pub)
        self.assertNotIn("secret_types", json.dumps(pub))
        self.assertEqual(pub["excluded_files_total"], 3)

    # ------------------------------------------------------------------
    # 2. PTL-03R v2 Gym: Union-Find root grouping, Lean regex, premise audit & zero leakage
    # ------------------------------------------------------------------
    def test_02_gym_v2_root_grouping_premise_audit_and_zero_leakage(self) -> None:
        rinfo = compute_leakage_free_roots(self.idx)
        # AlphaLab and AlphaMirror share 6 blobs -> MUST be merged into ONE common root!
        self.assertEqual(
            rinfo["repo_to_common_root"]["AlphaLab"],
            rinfo["repo_to_common_root"]["AlphaMirror"],
        )

        # False-positive git status chunk MUST be rejected by premise audit!
        fp_task = {
            "task_id": "t_fp",
            "family": "contradictory_results",
            "expect_abstain": False,
            "gold_evidence_ids": [self.fx["c_eps_git_fp"]["_id"]],
            "expected_facts": ["Commit", "status"],
            "metadata": {},
        }
        self.assertFalse(audit_task_premise(self.idx, fp_task)["valid"])

        # Truncated Lean theorem name 'block_ffn8' MUST be rejected while 'block_ffn8960' passes!
        bad_lean = {
            "task_id": "t_bad_lean",
            "family": "lean_theorem_assumptions",
            "expect_abstain": False,
            "gold_evidence_ids": [self.fx["c_lean_1"]["_id"]],
            "expected_facts": ["block_ffn8"],
            "metadata": {"theorem": "block_ffn8"},
        }
        good_lean = {
            "task_id": "t_good_lean",
            "family": "lean_theorem_assumptions",
            "expect_abstain": False,
            "gold_evidence_ids": [self.fx["c_lean_1"]["_id"]],
            "expected_facts": ["block_ffn8960"],
            "metadata": {"theorem": "block_ffn8960"},
        }
        self.assertFalse(audit_task_premise(self.idx, bad_lean)["valid"])
        self.assertTrue(audit_task_premise(self.idx, good_lean)["valid"])

        # Build full v2 gym on fixture DB and verify zero split leakage & observable-only stripping
        bundle = build_research_gym_v2(self.idx, min_tasks=18, max_per_root=12, seed=42)
        self.assertEqual(bundle["schema"], "pockettl0n.research_memory_gym_tasks.v2")
        self.assertTrue(bundle["leakage_audit"]["passed"])
        self.assertTrue(verify_zero_split_leakage(self.idx, bundle)["passed"])
        # Verify Lean tasks extracted whole identifier (never truncated!)
        for t in bundle["tasks"]:
            if t["family"] == "lean_theorem_assumptions":
                self.assertTrue(audit_task_premise(self.idx, t)["valid"])
                self.assertNotEqual(t["metadata"]["theorem"], "block_ffn8")
            obs = observable_task_input(t)
            self.assertEqual(set(obs.keys()), {"task_id", "query"})

    # ------------------------------------------------------------------
    # 3. Property tests for 3-tier context packer: overflow, duplicates, skip, clipping, stale, eviction
    # ------------------------------------------------------------------
    def test_03_packer_property_budget_overflow_and_duplicate_ids(self) -> None:
        rng = random.Random(20261210)
        for trial in range(15):
            budget = rng.choice([512, 768, 1024, 2048, 4096])
            cands = []
            for j in range(12):
                words = [f"tok{trial}_{j}_{w}" for w in range(rng.randint(20, 320))]
                cands.append(
                    {
                        "id": _cid(f"{trial:02x}{j:02x}"),
                        "repo": "R",
                        "source": f"f{j}.md",
                        "revision": "rev1",
                        "section": f"s{j}",
                        "artifact_type": "report",
                        "text": " ".join(words),
                        "bonsai_tokens": len(words),
                        "is_superseded": False,
                        "superseded_by": "",
                        "retrieval_score": round(1.0 / (j + 1), 4),
                    }
                )
            # Inject duplicate IDs with conflicting classes
            dup = dict(cands[0], retrieval_score=0.01)
            cands_with_dups = [cands[0], dup, cands[1], dict(cands[1])] + cands[2:]
            pkt = pack_context_packet_v2(
                cands_with_dups,
                budget_tokens=budget,
                counter=self.counter,
                mandatory_ids=[cands[0]["id"]],
                protected_ids=[cands[1]["id"]],
                user_query="Find tok0_0 exact metric",
                conversation_text="Previous turn summary about experiments.",
            )
            # Property 1: NEVER overflows exact rendered budget!
            self.assertLessEqual(
                pkt["rendered_total_tokens"],
                budget,
                f"budget overflow on trial {trial}: {pkt['rendered_total_tokens']} > {budget}",
            )
            self.assertTrue(pkt["fits_budget"])
            # Property 2: Zero duplicate IDs in selected_ids!
            self.assertEqual(len(pkt["selected_ids"]), len(set(pkt["selected_ids"])))
            self.assertGreaterEqual(len(pkt["duplicate_ids_dropped"]), 2)
            # Property 3: Tier order invariant (mandatory before protected before replaceable)
            tiers = [pkt["visible_spans"][cid]["retention_class"] for cid in pkt["selected_ids"]]
            prio_seq = [{"mandatory": 3, "protected": 2, "replaceable": 1}[t] for t in tiers]
            self.assertEqual(prio_seq, sorted(prio_seq, reverse=True))

    def test_04_packer_skips_oversized_instead_of_break(self) -> None:
        small_a = {"id": _cid("11"), "repo": "R", "source": "a.md", "revision": "r1", "section": "a", "text": "alpha " * 30, "bonsai_tokens": 35}
        huge_b = {"id": _cid("22"), "repo": "R", "source": "b.md", "revision": "r1", "section": "b", "text": "oversized " * 700, "bonsai_tokens": 710}
        small_c = {"id": _cid("33"), "repo": "R", "source": "c.md", "revision": "r1", "section": "c", "text": "gamma target metric=42 " * 12, "bonsai_tokens": 45}
        pkt = pack_context_packet_v2(
            [small_a, huge_b, small_c],
            budget_tokens=520,
            counter=self.counter,
            user_query="gamma metric",
        )
        self.assertIn(small_a["id"], pkt["selected_ids"])
        self.assertIn(huge_b["id"], pkt["skipped_oversized_ids"])
        # Critical repair: small_c AFTER huge_b MUST be packed instead of stopped by break!
        self.assertIn(small_c["id"], pkt["selected_ids"])
        self.assertLessEqual(pkt["rendered_total_tokens"], 520)

    def test_05_clipped_visible_span_provenance_and_citation_verification(self) -> None:
        # Build a DB chunk where secret_metric=999 appears ONLY in the tail (beyond char 400)!
        cid_clip = self.fx["c_new"]["_id"]
        ch_full = self.idx.get_chunk(cid_clip)
        assert ch_full is not None
        # Add a synthetic long chunk to verify clipping + verify_citation + audit_scorer
        long_text = (
            "VISIBLE_HEAD_FACT metric_head=13 confirmed in summary. "
            + ("filler prose segment " * 140)
            + " HIDDEN_TAIL_FACT secret_tail=9999."
        )
        long_chunk = {
            "id": cid_clip,
            "repo": ch_full["repo"],
            "source": ch_full["source"],
            "revision": ch_full["revision"],
            "section": "Summary",
            "text": long_text,
            "bonsai_tokens": self.counter.count(long_text),
            "is_superseded": False,
        }
        pkt = pack_context_packet_v2(
            [long_chunk],
            budget_tokens=360,
            counter=self.counter,
            mandatory_ids=[cid_clip],
            user_query="metric_head",
        )
        self.assertIn(cid_clip, pkt["clipped_ids"])
        self.assertIn('clipped="true"', pkt["packet_text"])
        self.assertIn('visible_span="0:', pkt["packet_text"])
        vsp = pkt["visible_spans"][cid_clip]
        self.assertTrue(vsp["is_clipped"])
        self.assertLess(vsp["visible_char_end"], len(long_text))
        self.assertLessEqual(pkt["rendered_total_tokens"], 360)

        # verify_citation on real DB chunk with clipped visible_char_span rejects hidden tail quote!
        full_real = ch_full["text"]
        vr_head = self.idx.verify_citation(cid_clip, quoted_span="exact_local=13", visible_char_span=(0, 80))
        self.assertTrue(vr_head["verified"])
        vr_tail = self.idx.verify_citation(
            cid_clip, quoted_span="REDESIGN_OR_PILOT_ONLY", visible_char_span=(0, 80)
        )
        self.assertFalse(vr_tail["verified"])
        self.assertEqual(vr_tail["status"], "quote_clipped_outside_visible_span")

        # audit_scorer with visible_spans rejects claim grounded ONLY in clipped-off invisible tail!
        t_clip = {
            "task_id": "t_clip",
            "family": "exact_receipt_recovery",
            "research_root": "AlphaLab",
            "split": "test",
            "expect_abstain": False,
            "gold_evidence_ids": [cid_clip],
            "expected_facts": ["9999"],
        }
        sc_hidden = score_answer_row(
            task=t_clip,
            answer=f"The hidden value is `secret_tail` = 9999 [chunk_id:{cid_clip}].",
            chunks_by_id={cid_clip: long_chunk},
            saved_selected_ids=[cid_clip],
            saved_was_truncated=False,
            visible_spans=pkt["visible_spans"],
            snapshot=self.idx.snapshot,
            strategy="test",
        )
        self.assertEqual(sc_hidden["claims"]["claim_support_rate"], 0.0)
        self.assertEqual(sc_hidden["row_verdict"], "fail")

    def test_06_stale_revision_skipping_and_deterministic_eviction(self) -> None:
        c_old = self.idx.get_chunk(self.fx["c_old"]["_id"])
        c_new = self.idx.get_chunk(self.fx["c_new"]["_id"])
        assert c_old and c_new

        # Default current-state packing skips stale replaceable chunk when active replacement is present
        pkt_curr = pack_context_packet_v2(
            [c_old, c_new], budget_tokens=2048, counter=self.counter, allow_historical_pairs=False
        )
        self.assertIn(c_new["id"], pkt_curr["selected_ids"])
        self.assertIn(c_old["id"], pkt_curr["superseded_skipped_ids"])
        self.assertNotIn(c_old["id"], pkt_curr["selected_ids"])

        # Historical comparison preserves BOTH!
        pkt_hist = pack_context_packet_v2(
            [c_old, c_new], budget_tokens=2048, counter=self.counter, allow_historical_pairs=True
        )
        self.assertIn(c_old["id"], pkt_hist["selected_ids"])
        self.assertIn(c_new["id"], pkt_hist["selected_ids"])

        # Deterministic eviction: mandatory NEVER evicted, protected preserved, low-value replaceable evicted!
        c_mand = {"id": _cid("aa"), "repo": "R", "source": "m.md", "revision": "r1", "section": "m", "text": "mandatory pin " * 55, "bonsai_tokens": 115}
        c_prot = {"id": _cid("bb"), "repo": "R", "source": "p.md", "revision": "r1", "section": "p", "text": "protected support " * 55, "bonsai_tokens": 115}
        c_low = {"id": _cid("cc"), "repo": "R", "source": "l.md", "revision": "r1", "section": "l", "text": "low value filler " * 55, "bonsai_tokens": 115}
        c_high = {"id": _cid("dd"), "repo": "R", "source": "h.md", "revision": "r1", "section": "h", "text": "high value target " * 55, "bonsai_tokens": 115}

        base_pkt = pack_context_packet_v2(
            [c_mand, c_prot, c_low],
            budget_tokens=700,
            counter=self.counter,
            mandatory_ids=[c_mand["id"]],
            protected_ids=[c_prot["id"]],
            utilities={c_mand["id"]: 0.1, c_prot["id"]: 0.2, c_low["id"]: 0.15},
        )
        self.assertEqual(base_pkt["selected_ids"], [c_mand["id"], c_prot["id"], c_low["id"]])

        # Replace with high-utility c_high -> MUST evict c_low ONLY, NEVER c_mand or c_prot!
        rep = replace_low_value_evidence(
            base_pkt,
            [c_high],
            utilities={c_mand["id"]: 0.1, c_prot["id"]: 0.2, c_low["id"]: 0.15, c_high["id"]: 0.95},
            budget_tokens=700,
            counter=self.counter,
        )
        self.assertEqual(rep["replacement_count"], 1)
        self.assertEqual(rep["evicted_ids"], [c_low["id"]])
        self.assertIn(c_mand["id"], rep["packet"]["selected_ids"])
        self.assertIn(c_prot["id"], rep["packet"]["selected_ids"])
        self.assertIn(c_high["id"], rep["packet"]["selected_ids"])
        self.assertLessEqual(rep["packet"]["rendered_total_tokens"], 700)

        # Trying to replace when only mandatory/protected remain MUST NOT evict them!
        c_huge_hi = {"id": _cid("ee"), "repo": "R", "source": "e.md", "revision": "r1", "section": "e", "text": "another " * 140, "bonsai_tokens": 285}
        rep2 = replace_low_value_evidence(
            rep["packet"],
            [c_huge_hi],
            utilities={c_mand["id"]: 0.01, c_prot["id"]: 0.01, c_high["id"]: 0.95, c_huge_hi["id"]: 5.0},
            budget_tokens=700,
            counter=self.counter,
            allow_evict_protected=False,
        )
        self.assertIn(c_mand["id"], rep2["packet"]["selected_ids"])
        self.assertIn(c_prot["id"], rep2["packet"]["selected_ids"])

    # ------------------------------------------------------------------
    # 4. All 9 policies + oracle leakage guard + provisional abstention
    # ------------------------------------------------------------------
    def test_07_all_9_policies_and_oracle_leakage_guard(self) -> None:
        # Non-oracle policies MUST raise ValueError if oracle_gold_ids is passed!
        for pol in POLICY_NAMES:
            if pol == "offline_oracle":
                continue
            with self.assertRaises(ValueError):
                run_policy(pol, self.ret, self.counter, "EXP-42 exact_local", oracle_gold_ids=[self.fx["c_new"]["_id"]])

        # All 9 policies execute cleanly with separated discovery & packing stats
        for pol in POLICY_NAMES:
            kw = {"oracle_gold_ids": [self.fx["c_new"]["_id"]]} if pol == "offline_oracle" else {}
            res = run_policy(pol, self.ret, self.counter, "In AlphaLab experiments/exp42/RESULTS.md what is exact_local?", budget_tokens=2048, max_budget_tokens=8192, **kw)
            self.assertIn("discovery", res)
            self.assertIn("packing", res)
            self.assertGreaterEqual(res["packing"]["selected_count"], 1)

        # Unanswerable query with distinctive absent ID triggers provisional abstention & ZERO expansion!
        res_abs = run_policy(
            "search_before_expand",
            self.ret,
            self.counter,
            "What cryogenic T2 coherence time did experiment QCFQ-9941 achieve?",
            budget_tokens=2048,
            max_budget_tokens=16384,
        )
        self.assertTrue(res_abs["provisional_abstain"])
        self.assertEqual(res_abs["expansions"], 0)
        self.assertEqual(res_abs["final_budget_tokens"], 2048)

    # ------------------------------------------------------------------
    # 5. Pareto evaluation, root bootstrap CIs, counterfactual trajectories & verdict gate
    # ------------------------------------------------------------------
    def test_08_pareto_bootstrap_counterfactuals_and_verdict_gate(self) -> None:
        bundle = build_research_gym_v2(self.idx, min_tasks=18, max_per_root=12, seed=42)
        tasks = bundle["tasks"]
        ev_f = evaluate_policy_on_tasks("fixed_budget_replacement", self.ret, self.counter, tasks, budget_tokens=4096)
        ev_g = evaluate_policy_on_tasks("search_before_expand", self.ret, self.counter, tasks, budget_tokens=4096, max_budget_tokens=8192)
        self.assertEqual(ev_f["aggregate"]["n_tasks"], len(tasks))
        self.assertIn("NOT generated-answer accuracy", ev_f["aggregate"]["metric_scope_warning"])

        ci = paired_root_bootstrap_ci(ev_g["rows"], ev_f["rows"], "claim_level_evidence_support", n_boot=200, seed=7)
        self.assertGreaterEqual(ci["n_roots"], 2)
        self.assertLessEqual(ci["ci95_low"], ci["ci95_high"])

        # Counterfactual trajectories on dev tasks ONLY, sanitized (no raw text/queries!)
        dev_tasks = [t for t in tasks if t["split"] == "dev"][:4]
        cf_out = Path(self.td.name) / "cf"
        cf = export_counterfactual_bundle(dev_tasks, self.ret, self.counter, cf_out, base_budget=4096)
        self.assertEqual(cf["manifest"]["trajectory_count"], len(dev_tasks))
        self.assertFalse(cf["manifest"]["val_or_test_exported"])
        self.assertFalse(cf["manifest"]["training_executed"])
        self.assertEqual(len(cf["trajectories"][0]["actions"]), len(COUNTERFACTUAL_ACTIONS))
        # Verify strict sanitization (zero raw query strings in exported trajectories!)
        raw_jsonl = Path(cf["trajectories_path"]).read_text(encoding="utf-8")
        self.assertNotIn("EXP-42 achieved", raw_jsonl)

        # Verdict gate check
        v_fixed = compute_ptl03r_verdict(
            confirmation_n_roots=6,
            gym_leakage_passed=True,
            premise_defect_rate=0.0,
            best_adaptive_policy="search_before_expand",
            best_fixed_policy="fixed_budget_replacement",
            adaptive_vs_matched_fixed_ci={"point_delta": 0.005, "ci95_low": -0.02, "ci95_high": 0.03},
            best_fixed_vs_baseline_ci={"point_delta": 0.08, "ci95_low": 0.02, "ci95_high": 0.14},
            adaptive_false_abstain_rate=0.04,
            fixed_false_abstain_rate=0.03,
            adaptive_token_ratio_vs_matched=1.02,
        )
        self.assertEqual(v_fixed["verdict"], "FIXED_BUDGET_BASELINE_WINS")
        self.assertFalse(v_fixed["launch_gpu_pilot"])

    # ------------------------------------------------------------------
    # 6. Section 8 GPU Harness (100% CPU mock dry-run!)
    # ------------------------------------------------------------------
    def test_09_gpu_harness_v2_cpu_dry_run_all_guards(self) -> None:
        # Enforce output_reserve >= 512!
        with self.assertRaises(ValueError):
            GpuHarnessConfig(output_reserve_tokens=256).validate()

        # Fail-closed uncontended GPU lease check
        bad_lease = verify_uncontended_gpu_lease(
            {"vram_used_mib": 15800, "external_vram_mib": 7100, "external_compute_processes": 1},
            GpuLeaseSpec(),
        )
        self.assertFalse(bad_lease["uncontended"])

        # Latin-square schedule balance check
        sched = build_balanced_randomized_schedule(["t1", "t2", "t3", "t4"], ["sA", "sB", "sC", "sD"], seed=9)
        pos_by_s = {s: [] for s in ("sA", "sB", "sC", "sD")}
        for item in sched:
            pos_by_s[item["strategy"]].append(item["slot_position"])
        for s, positions in pos_by_s.items():
            self.assertEqual(sorted(positions), [0, 1, 2, 3], f"unbalanced slot positions for {s}")

        # Genuine relevant 100K vs distractor-padded 100K explicit labeling
        arms100 = build_100k_packet_arms(self.ret, self.counter, "EXP-42 exact_local", target_tokens=4096)
        self.assertFalse(arms100["genuine_relevant_100k"]["contains_distractor_padding"])
        self.assertEqual(arms100["genuine_relevant_100k"]["relevant_token_share"], 1.0)
        self.assertTrue(arms100["distractor_padded_100k"]["contains_distractor_padding"])

        # End-to-end CPU dry-run of BOTH cold_cache and warm_cache modes with mock transport!
        bundle = build_research_gym_v2(self.idx, min_tasks=6, max_per_root=4, seed=42)
        sample_tasks = bundle["tasks"][:3]

        def mock_infer(messages, max_tokens, temperature, cache_mode):
            assert max_tokens >= 512
            assert temperature == 0.0
            # Echo first chunk_id found in system prompt if present
            import re as _re
            m = _re.search(r'chunk_id="([0-9a-f]{64})"', messages[0]["content"])
            ans = f"Grounded answer [chunk_id:{m.group(1)}]." if m else "INSUFFICIENT_EVIDENCE"
            return {
                "content": ans,
                "prompt_tokens": self.counter.count(messages[0]["content"] + messages[1]["content"]),
                "completion_tokens": 24,
                "finish_reason": "stop",
                "cache_reused_tokens": 0 if cache_mode == "cold_cache" else 128,
                "ttft_ms": 10.0,
                "total_ms": 15.0,
            }

        def mock_clean_tel():
            return {"vram_used_mib": 8600, "external_vram_mib": 0, "external_compute_processes": 0}

        for cmode in ("cold_cache", "warm_cache"):
            hcfg = GpuHarnessConfig(
                strategies=("fixed_lexical", "search_before_expand"),
                base_budget_tokens=2048,
                max_adaptive_budget_tokens=4096,
                output_reserve_tokens=512,
                uniform_format_reserve_tokens=512,
                cache_mode=cmode,
                include_matched_fixed_control=True,
                include_100k_arms=True,
                target_100k_tokens=4096,
                seed=11,
            )
            res = run_matched_gpu_pilot(
                self.ret,
                self.counter,
                sample_tasks,
                harness_cfg=hcfg,
                inference_fn=mock_infer,
                telemetry_fn=mock_clean_tel,
                private_out_dir=Path(self.td.name) / "priv_out",
            )
            self.assertEqual(res["cache_mode"], cmode)
            self.assertEqual(res["lease_violations_during_run"], 0)
            self.assertIn("genuine_relevant_100k", res["strategies_evaluated"])
            self.assertIn("distractor_padded_100k", res["strategies_evaluated"])
            self.assertTrue(any(s.startswith("fixed_graph_matched_") for s in res["strategies_evaluated"]))
            for row in res["rows"]:
                self.assertFalse(row["selected_ids_truncated"])
                self.assertEqual(len(row["rendered_prompt_sha256"]), 64)
                self.assertGreaterEqual(row["output_reserve_tokens"], 512)
                self.assertIn("visible_spans", row)

    def test_10_server_default_fixed_policy_and_no_auto_pin_all(self) -> None:
        from MCP.PocketTl0n.server import DEFAULT_POLICY, PocketTl0nService
        from MCP.PocketTl0n.store import SessionStore

        sess_path = Path(self.td.name) / "srv_sessions.db"
        sessions = SessionStore(sess_path)
        self.addCleanup(sessions.close)
        svc = PocketTl0nService(self.idx, dense=self.dense, sessions=sessions, counter=self.counter)

        status = svc.call_tool("corpus_status", {})
        self.assertEqual(status["default_policy"], "fixed_budget_replacement")
        self.assertEqual(DEFAULT_POLICY, "fixed_budget_replacement")

        snap = self.idx.snapshot
        c_new = self.fx["c_new"]["_id"]
        res = svc.call_tool(
            "expand_context",
            {
                "snapshot": snap,
                "query": "exact_local AlphaLab",
                "session_id": "ptl03r_sess",
                "initial_budget_tokens": 2048,
                "max_budget_tokens": 8192,
            },
        )
        self.assertEqual(res["policy"], "fixed_budget_replacement")
        self.assertEqual(res["expansions"], 0)
        self.assertGreaterEqual(len(res["selected_ids"]), 1)
        # Critical PTL-03R invariant: session does NOT automatically permanently pin replaceable chunks!
        self.assertEqual(res["mandatory_ids"], [])
        sess_row = sessions.get_or_create_session("ptl03r_sess", snap)
        for rep_id in res["replaceable_ids"]:
            self.assertNotIn(rep_id, sess_row["pinned_ids"])
        self.assertLessEqual(len(sess_row["pinned_ids"]), len(res["protected_ids"]))

        # Verify visible_char_span plumbing in MCP verify_citation tool
        vr_vis = svc.call_tool(
            "verify_citation",
            {"snapshot": snap, "chunk_id": c_new, "quoted_span": "exact_local=13", "visible_char_span": [0, 80]},
        )
        self.assertTrue(vr_vis["verified"])
        vr_clip = svc.call_tool(
            "verify_citation",
            {"snapshot": snap, "chunk_id": c_new, "quoted_span": "REDESIGN_OR_PILOT_ONLY", "visible_char_span": [0, 80]},
        )
        self.assertFalse(vr_clip["verified"])
        self.assertEqual(vr_clip["status"], "quote_clipped_outside_visible_span")


if __name__ == "__main__":
    unittest.main()
