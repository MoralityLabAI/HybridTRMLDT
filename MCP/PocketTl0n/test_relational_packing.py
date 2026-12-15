"""Pure-stdlib unit tests for PocketTl0n toggleable 2025 relational packing features."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

try:
    from .dashboard import create_dashboard_server
    from .relational_packing import (
        TOGGLE_DESCRIPTIONS,
        RelationalPackingConfig,
        ZettelkastenOverlayStore,
        extractive_span_prune,
        hipporag_ppr_expand,
        pathrag_prune_and_order,
        run_relational_context_pack,
    )
    from .repo_rag import RepoAnnotationStore, RepoRAGLookup, build_repo_rag_index
    from .retrieval import HybridRetriever
    from .server import TOOLS, PocketTl0nService
    from .store import ResearchIndex, build_research_db, digest, wire
    from .tokenizer import TokenCounter
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.dashboard import create_dashboard_server  # type: ignore[no-redef]
    from MCP.PocketTl0n.relational_packing import (  # type: ignore[no-redef]
        TOGGLE_DESCRIPTIONS,
        RelationalPackingConfig,
        ZettelkastenOverlayStore,
        extractive_span_prune,
        hipporag_ppr_expand,
        pathrag_prune_and_order,
        run_relational_context_pack,
    )
    from MCP.PocketTl0n.repo_rag import RepoAnnotationStore, RepoRAGLookup, build_repo_rag_index  # type: ignore[no-redef]
    from MCP.PocketTl0n.retrieval import HybridRetriever  # type: ignore[no-redef]
    from MCP.PocketTl0n.server import TOOLS, PocketTl0nService  # type: ignore[no-redef]
    from MCP.PocketTl0n.store import ResearchIndex, build_research_db, digest, wire  # type: ignore[no-redef]
    from MCP.PocketTl0n.tokenizer import TokenCounter  # type: ignore[no-redef]


def _approx_counter() -> TokenCounter:
    return TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)


def _build_fixture_env(tmp_dir: Path) -> tuple[Path, Path, Path]:
    """Create a synthetic multi-repo corpus DB + repo_rag sidecar + annotations/zettel DB."""
    counter = _approx_counter()
    chunks = [
        {
            "id": "chk_hybrid_ctrl",
            "repo": "HybridTRMLDT",
            "commit_sha": "abc1111",
            "source": "MCP/PocketTl0n/controller.py",
            "artifact_type": "source_code",
            "section": "FixedBudgetController",
            "revision": "abc1111",
            "ordinal": 0,
            "text": (
                '"""PTL-06 deterministic context controller."""\n'
                "class FixedBudgetController:\n"
                "    def pack(self, query, budget=4096):\n"
                "        # Observed claim_level_evidence_support = 0.8747 at 4096 tokens reproducing PTL-03R.\n"
                "        # Cross-referenced with DataGoblin Muon schedule and BPD LoopScope probe.\n"
                "        return budget\n\n"
                "def filler_unrelated_logging():\n"
                "    # Boilerplate diagnostic helper for unrelated disk formatting metrics.\n"
                "    return 'ok'\n" * 4
            ),
        },
        {
            "id": "chk_hybrid_rep",
            "repo": "HybridTRMLDT",
            "commit_sha": "abc1111",
            "source": "MCP/PocketTl0n/report_ptl06.md",
            "artifact_type": "report",
            "section": "PTL-06 Summary",
            "revision": "abc1111",
            "ordinal": 1,
            "text": (
                "# PTL-06 Report\n\n"
                "PTL-06 supersedes PTL-05 fixed routing and reproduces 87.47% evidence support on confirmation roots.\n\n"
                "The weather outside was mild while cleaning temporary log directories.\n\n"
                "Unrelated formatting note about indentation width in legacy shell scripts.\n\n"
                "FixedBudgetController depends_on DataGoblin Muon pretraining trajectories and BPD LoopScope readout checks.\n"
            ),
        },
        {
            "id": "chk_dg_muon",
            "repo": "DataGoblin",
            "commit_sha": "def2222",
            "source": "training/muon_sieve.py",
            "artifact_type": "source_code",
            "section": "muon_orthogonal_update",
            "revision": "def2222",
            "ordinal": 0,
            "text": (
                '"""DataGoblin Muon pre-training sieve."""\n'
                "def muon_orthogonal_update(grad, lr=0.02):\n"
                "    # DataGoblin Muon sieve selects high-signal Prime-RL and reasoning trajectories.\n"
                "    # Supports FixedBudgetController offline trajectory export.\n"
                "    return grad * lr\n"
            ),
        },
        {
            "id": "chk_bpd_loop",
            "repo": "BPD",
            "commit_sha": "ghi3333",
            "source": "mechinterp/loopscope.py",
            "artifact_type": "source_code",
            "section": "LoopScopeProbe",
            "revision": "ghi3333",
            "ordinal": 0,
            "text": (
                '"""BPD LoopScope causal action intervention probe."""\n'
                "class LoopScopeProbe:\n"
                "    def measure_margin(self, logits):\n"
                "        # Falsifies naive single-layer probe assumption for discrete retrieval action control.\n"
                "        # Benchmarks readout bottleneck vs representation bottleneck.\n"
                "        return 0.42\n"
            ),
        },
    ]
    cids: dict[str, str] = {}
    for ch in chunks:
        ch["bonsai_tokens"] = counter.count(ch["text"])
        csha = hashlib.sha256(ch["text"].encode("utf-8")).hexdigest()
        cids[ch["id"]] = digest(wire([ch["repo"], ch["source"], ch["revision"], ch["ordinal"], csha]))

    edges = [
        {
            "edge_id": "e_hd_1",
            "src_id": cids["chk_hybrid_ctrl"],
            "dst_id": cids["chk_dg_muon"],
            "edge_type": "depends_on",
            "evidence_id": cids["chk_hybrid_ctrl"],
            "repo": "HybridTRMLDT",
            "weight": 1.0,
        },
        {
            "edge_id": "e_db_1",
            "src_id": cids["chk_dg_muon"],
            "dst_id": cids["chk_bpd_loop"],
            "edge_type": "benchmarks",
            "evidence_id": cids["chk_dg_muon"],
            "repo": "DataGoblin",
            "weight": 1.0,
        },
        {
            "edge_id": "e_hb_1",
            "src_id": cids["chk_hybrid_rep"],
            "dst_id": cids["chk_bpd_loop"],
            "edge_type": "reproduces",
            "evidence_id": cids["chk_hybrid_rep"],
            "repo": "HybridTRMLDT",
            "weight": 1.0,
        },
    ]

    db_path = tmp_dir / "corpus.db"
    build_research_db(db_path, chunks=chunks, edges=edges)
    rag_db = db_path.with_suffix(".repo_rag.db")
    build_repo_rag_index(db_path, rag_db)
    ann_db = tmp_dir / "overlay_annotations.db"
    return db_path, rag_db, ann_db


class RelationalPackingTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.db_path, self.rag_db, self.ann_db = _build_fixture_env(self.tmp_path)
        self.counter = _approx_counter()
        self.idx = ResearchIndex(self.db_path)
        self.ann = RepoAnnotationStore(self.ann_db)
        self.rag = RepoRAGLookup(self.rag_db, annotations=self.ann)
        self.zettel = ZettelkastenOverlayStore(self.ann_db)
        self.ret = HybridRetriever(self.idx)

    def tearDown(self) -> None:
        self.zettel.close()
        self.rag.close()
        self.ann.close()
        self.idx.close()
        self._tmp.cleanup()

    def test_1_hipporag_ppr_and_dde_discovery(self) -> None:
        base = self.ret.search("FixedBudgetController PTL-06", mode="lexical", limit=4)
        res = hipporag_ppr_expand(
            self.idx,
            base,
            query="FixedBudgetController DataGoblin Muon LoopScopeProbe",
            repo_rag=self.rag,
            alpha=0.25,
            iters=4,
            max_nodes=16,
        )
        self.assertGreater(res["graph_edges_traversed"], 0)
        self.assertGreater(len(res["ranked_chunks"]), 0)
        # Verify SubgraphRAG DDE hop distances are populated and multi-hop repos reached
        repos_found = {c["repo"] for c in res["ranked_chunks"]}
        self.assertIn("HybridTRMLDT", repos_found)
        self.assertTrue(any(c.get("d_fwd") == 0 for c in res["ranked_chunks"]))
        self.assertTrue(all("ppr_score" in c and "d_fwd" in c and "d_rev" in c for c in res["ranked_chunks"]))

    def test_2_pathrag_flow_pruning_and_u_order(self) -> None:
        base = self.ret.search("FixedBudgetController Muon LoopScope", mode="lexical", limit=8)
        ppr = hipporag_ppr_expand(self.idx, base, query="FixedBudgetController Muon LoopScope", repo_rag=self.rag)
        pr = pathrag_prune_and_order(self.idx, ppr["ranked_chunks"], max_hops=2, flow_threshold=0.10)
        self.assertGreaterEqual(len(pr["ordered_chunks"]), 2)
        self.assertGreaterEqual(len(pr["relational_paths"]), 1)
        # Top-ranked path must report reliability in (0, 1] and readable summary
        top_path = pr["relational_paths"][0]
        self.assertGreater(top_path["reliability"], 0.0)
        self.assertLessEqual(top_path["reliability"], 1.0)
        self.assertIn("--[", top_path["summary"])

    def test_3_bitemporal_zettelkasten_evolution_and_point_in_time(self) -> None:
        t1 = 1_700_000_000.0
        t2 = 1_700_010_000.0
        n1 = self.zettel.add_note(
            "PTL-05 Baseline Hypothesis",
            "Assumed unweighted dense fusion improves theorem recall.",
            repo="HybridTRMLDT",
            tags=["ptl05", "dense"],
            valid_at=t1,
        )
        self.assertEqual(n1["status"], "active")
        self.assertIsNone(n1["invalid_at"])

        n2 = self.zettel.add_note(
            "PTL-06 Identifier-Gated Revision",
            "Identifier-aware sparse retrieval supersedes unweighted dense fusion.",
            repo="HybridTRMLDT",
            tags=["ptl06", "sparse"],
            valid_at=t2,
            supersedes_note_ids=[n1["note_id"]],
        )
        self.assertIn(n1["note_id"], n2["evolved_note_ids"])

        old_reloaded = self.zettel.get_note(n1["note_id"])
        self.assertIsNotNone(old_reloaded)
        assert old_reloaded is not None
        self.assertEqual(old_reloaded["status"], "superseded")
        self.assertEqual(old_reloaded["superseded_by_note_id"], n2["note_id"])
        self.assertEqual(old_reloaded["invalid_at"], t2)
        self.assertGreaterEqual(len(old_reloaded["evolution_log"]), 1)
        self.assertGreaterEqual(len(old_reloaded["links"]), 2)

        # Point-in-time query at t1 + 500 should see ONLY n1 as valid!
        hist = self.zettel.query_notes("dense fusion", as_of_ts=t1 + 500.0)
        self.assertEqual([n["note_id"] for n in hist], [n1["note_id"]])

        # Point-in-time query at t2 + 500 should see ONLY n2 as valid!
        curr = self.zettel.query_notes("dense fusion", as_of_ts=t2 + 500.0)
        self.assertEqual([n["note_id"] for n in curr], [n2["note_id"]])

        # Contradiction marks note contested without setting invalid_at
        n3 = self.zettel.add_note(
            "Edge-Case Dense Counterexample",
            "Paraphrase-only conceptual queries still benefit from gated dense fusion.",
            repo="HybridTRMLDT",
            valid_at=t2 + 1000.0,
            contradicts_note_ids=[n2["note_id"]],
        )
        n2_after = self.zettel.get_note(n2["note_id"])
        assert n2_after is not None
        self.assertEqual(n2_after["status"], "contradicted")
        self.assertIsNone(n2_after["invalid_at"])
        self.assertIn("contested", n2_after["tags"])
        self.assertTrue(n3["note_id"].startswith("zn_"))

    def test_4_extractive_pruning_preserves_verbatim_visible_spans(self) -> None:
        raw = (
            "Unrelated preamble about coffee cups and desk chairs in an office.\n\n"
            "Observed claim_level_evidence_support = 0.8747 at 4096 tokens using FixedBudgetController.\n\n"
            "This adjacent sentence confirms PTL-03R confirmation roots stayed sealed during tuning.\n\n"
            "Another irrelevant paragraph describing ancient sailing knots and maritime weather.\n\n"
            "Trailing boilerplate about generic whitespace formatting conventions.\n"
        )
        prn = extractive_span_prune(raw, "FixedBudgetController 0.8747 PTL-03R", keep_ratio=0.45, min_chars=80)
        self.assertLess(prn["pruned_chars"], prn["raw_chars"])
        self.assertIn("0.8747", prn["pruned_text"])
        # Every emitted visible_char_span must slice verbatim from raw text
        for s, e in prn["visible_char_spans"]:
            self.assertGreaterEqual(s, 0)
            self.assertLessEqual(e, len(raw))
            self.assertGreater(e, s)
            self.assertIn(raw[s:e].strip(), prn["pruned_text"])

    def test_5_and_6_full_stack_context_folding_and_canonical_kv_reuse(self) -> None:
        self.zettel.add_note(
            "Active Muon Link",
            "DataGoblin Muon trajectories feed FixedBudgetController training.",
            repo="DataGoblin",
            tags=["muon"],
        )
        all_on = RelationalPackingConfig(
            hipporag_ppr=True,
            pathrag_pruning=True,
            bitemporal_zettelkasten=True,
            extractive_pruning=True,
            context_folding=True,
            canonical_kv_blocks=True,
        )
        all_chunks = self.idx.db.execute("SELECT id FROM chunks LIMIT 2").fetchall()
        mand_ids = [str(r["id"]) for r in all_chunks]

        turn1 = run_relational_context_pack(
            self.idx,
            self.ret,
            self.counter,
            "FixedBudgetController DataGoblin Muon LoopScopeProbe",
            budget_tokens=4096,
            mandatory_ids=mand_ids,
            config=all_on,
            repo_rag=self.rag,
            zettel_store=self.zettel,
            session_id="test-sess",
        )
        self.assertEqual(set(turn1["active_toggles"]), set(TOGGLE_DESCRIPTIONS.keys()))
        self.assertLessEqual(turn1["rendered_total_tokens"], 4096)
        self.assertIsNotNone(turn1["hipporag_ppr"])
        self.assertIsNotNone(turn1["pathrag"])
        self.assertGreaterEqual(turn1["bitemporal_zettelkasten"]["notes_count"], 1)
        self.assertIsNotNone(turn1["folded_branch"])
        self.assertIn("branch_id", turn1["folded_branch"])
        self.assertGreater(turn1["folded_branch"]["folded_tokens"], 0)
        self.assertEqual(len(self.zettel.list_folded_branches(session_id="test-sess")), 1)

        # Turn 2 with reversed mandatory_ids order MUST achieve canonical prefix reuse when canonical_kv_blocks=True!
        prev_shas = [b["content_sha256"] for b in turn1["kv_block_receipt"]["blocks"]]
        turn2 = run_relational_context_pack(
            self.idx,
            self.ret,
            self.counter,
            "FixedBudgetController DataGoblin Muon LoopScopeProbe",
            budget_tokens=4096,
            mandatory_ids=list(reversed(mand_ids)),
            prev_block_shas=prev_shas,
            config=all_on,
            repo_rag=self.rag,
            zettel_store=self.zettel,
            session_id="test-sess",
        )
        self.assertEqual(turn2["kv_block_receipt"]["prefix_reuse_ratio"], 1.0)
        self.assertEqual(turn2["kv_block_receipt"]["prefix_blocks_reused"], len(prev_shas))

    def test_mcp_stdio_and_dashboard_http_toggles(self) -> None:
        # 1. Verify MCP JSON-RPC stdio server exposes 16 tools and executes fold_context & manage_zettel_memory
        cmd = [
            sys.executable,
            "-m",
            "MCP.PocketTl0n.server",
            str(self.db_path),
            "--repo-rag-db",
            str(self.rag_db),
            "--annotations-db",
            str(self.ann_db),
        ]
        reqs = [
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "corpus_status", "arguments": {}}},
        ]
        p = subprocess.run(
            cmd,
            input="\n".join(json.dumps(r) for r in reqs) + "\n",
            text=True,
            capture_output=True,
            timeout=25,
            check=True,
        )
        lines = [json.loads(ln) for ln in p.stdout.splitlines() if ln.strip()]
        tool_names = {t["name"] for t in lines[0]["result"]["tools"]}
        self.assertEqual(len(tool_names), len(TOOLS))
        self.assertGreaterEqual(len(tool_names), 16)
        self.assertIn("fold_context", tool_names)
        self.assertIn("manage_zettel_memory", tool_names)
        st = lines[1]["result"]["structuredContent"]
        self.assertTrue(st["zettel_attached"])
        self.assertEqual(len(st["relational_toggle_keys"]), 6)

        # 2. Verify live HTTP dashboard toggle endpoints
        svc = PocketTl0nService(self.idx, counter=self.counter, repo_rag=self.rag, annotations=self.ann)
        srv = create_dashboard_server(svc, host="127.0.0.1", port=0)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/explorer/relational_toggles", timeout=10) as r:
                meta = json.loads(r.read().decode("utf-8"))
            self.assertEqual(set(meta["toggles"].keys()), set(TOGGLE_DESCRIPTIONS.keys()))
            self.assertTrue(meta["zettel_attached"])

            # Add note via HTTP POST /api/explorer/zettel
            req_z = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/explorer/zettel",
                data=json.dumps({
                    "action": "add",
                    "title": "HTTP Zettel Smoke",
                    "body": "LoopScopeProbe confirms readout margin.",
                    "repo": "BPD",
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_z, timeout=10) as r:
                zres = json.loads(r.read().decode("utf-8"))
            self.assertEqual(zres["action"], "add")
            self.assertTrue(zres["note"]["note_id"].startswith("zn_"))

            # Run relational pack via HTTP POST /api/explorer/relational_pack with toggles ON vs OFF
            req_p = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/explorer/relational_pack",
                data=json.dumps({
                    "query": "FixedBudgetController Muon LoopScopeProbe",
                    "budget_tokens": 4096,
                    "toggles": {
                        "hipporag_ppr": True,
                        "pathrag_pruning": True,
                        "bitemporal_zettelkasten": True,
                        "extractive_pruning": True,
                        "context_folding": True,
                        "canonical_kv_blocks": True,
                    },
                }).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_p, timeout=10) as r:
                pres = json.loads(r.read().decode("utf-8"))
            self.assertEqual(len(pres["active_toggles"]), 6)
            self.assertGreaterEqual(pres["bitemporal_zettelkasten"]["notes_count"], 1)
            self.assertIsNotNone(pres["folded_branch"])

            # Confirm expand_context via MCP tool works both with toggles OFF (legacy default) and toggles ON
            off_res = svc.call_tool("expand_context", {
                "snapshot": self.idx.snapshot,
                "query": "FixedBudgetController",
                "initial_budget_tokens": 2048,
            })
            self.assertNotEqual(off_res.get("router"), "ptl07:relational_packing")

            on_res = svc.call_tool("expand_context", {
                "snapshot": self.idx.snapshot,
                "query": "FixedBudgetController Muon LoopScopeProbe",
                "initial_budget_tokens": 4096,
                "relational_toggles": {"hipporag_ppr": True, "extractive_pruning": True},
            })
            self.assertEqual(on_res["router"], "ptl07:relational_packing")
            self.assertEqual(set(on_res["active_toggles"]), {"hipporag_ppr", "extractive_pruning"})
            self.assertGreater(on_res["hipporag_ppr"]["graph_edges_traversed"], 0)
            self.assertGreater(on_res["extractive_pruning"]["tokens_saved_pct"], 0.0)
        finally:
            srv.shutdown()
            srv.server_close()
            if svc.zettel_store:
                svc.zettel_store.close()


if __name__ == "__main__":
    unittest.main()
