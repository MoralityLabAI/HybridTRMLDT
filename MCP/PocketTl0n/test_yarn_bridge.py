"""Synthetic MCP/HTTP protocol and YARN-01B unit tests. No external inference or private archive."""
import json
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

try:
    from .tokenizer import TokenCounter
    from .yarn01b_longitudinal_gym import (
        SYNTHETIC_CONVERSATIONS,
        build_frozen_longitudinal_tasks,
        build_paired_pockettl0n_index,
        export_synthetic_yarn_jsonl,
    )
    from .yarn_bridge import (
        Bridge,
        BridgeError,
        HindsightRecall,
        HonchoRecall,
        StdioPeer,
        account_combined_prompt_tokens,
        fuse_memory_entries_rrf,
        link_memory_citations,
        memory_result,
        pack_memory_entries_to_token_budget,
    )
except ImportError:
    from tokenizer import TokenCounter  # type: ignore[no-redef]
    from yarn01b_longitudinal_gym import (  # type: ignore[no-redef]
        SYNTHETIC_CONVERSATIONS,
        build_frozen_longitudinal_tasks,
        build_paired_pockettl0n_index,
        export_synthetic_yarn_jsonl,
    )
    from yarn_bridge import (  # type: ignore[no-redef]
        Bridge,
        BridgeError,
        HindsightRecall,
        HonchoRecall,
        StdioPeer,
        account_combined_prompt_tokens,
        fuse_memory_entries_rrf,
        link_memory_citations,
        memory_result,
        pack_memory_entries_to_token_budget,
    )


SCRIPT = '''import json,sys
for line in sys.stdin:
    m=json.loads(line)
    if 'id' not in m: continue
    method=m['method']; p=m.get('params',{})
    if method=='initialize': r={'protocolVersion':'2025-06-18'}
    elif method=='tools/list': r={'tools':[{'name':n,'inputSchema':{'type':'object'}} for n in ['archive_status','search','get_conversation','ingest_export','distill_yarn','corpus_status']]}
    elif method=='tools/call':
        if p['name']=='search':
            r={'structuredContent':{'name':p['name'],'args':p.get('arguments',{}),'cite':'[c:fixture01]','hits':[{'id':'fixture01','cite':'[c:fixture01]','title':'Fixture Borealis Note','created':'2026-01-19','snippet':'BOREALIS-EXP-01 failed with 61.2% support; see borealis_eviction.py'}]},'isError':False}
        else:
            r={'structuredContent':{'name':p['name'],'args':p.get('arguments',{}),'cite':'[c:fixture01]','home':'/private/archive'},'isError':False}
    else: r={}
    print(json.dumps({'jsonrpc':'2.0','id':m['id'],'result':r}),flush=True)
'''


class TestBridge(unittest.TestCase):
    def setUp(self):
        self.peer = StdioPeer([sys.executable, "-u", "-c", SCRIPT], timeout=2)
        self.addCleanup(self.peer.close)
        self.bridge = Bridge(self.peer)

    def test_tools_allowlist(self):
        names = {t["name"] for t in self.bridge.tools}
        self.assertEqual(names, {"yarn_status", "yarn_recall", "yarn_get_conversation"})
        for name in ("ingest_export", "yarn_ingest_export", "distill_yarn", "yarn_distill_yarn"):
            with self.assertRaises(BridgeError):
                self.bridge.call(name, {})

    def test_citations_and_query_cap(self):
        result = self.bridge.call("yarn_recall", {"query": "abandoned proof", "limit": 999})["structuredContent"]
        self.assertEqual(result["trust"], "unverified_history")
        self.assertEqual(result["data"]["cite"], "[c:fixture01]")
        self.assertEqual(result["data"]["args"]["limit"], 8)
        self.assertNotIn("home", self.bridge.call("yarn_status", {})["structuredContent"]["data"])

    def test_conversation_cap(self):
        r = self.bridge.call("yarn_get_conversation", {"conversation": "fixture01", "max_tokens": 99999})
        self.assertEqual(r["structuredContent"]["data"]["args"]["max_tokens"], 1024)

    def test_byte_limit(self):
        with self.assertRaises(BridgeError):
            memory_result("yarn", {"text": "界" * 6000})

    def test_error_is_sanitized(self):
        r = self.bridge.dispatch(
            {"id": 5, "method": "tools/call", "params": {"name": "yarn_recall", "arguments": {"query": "x" * 9000}}}
        )
        self.assertTrue(r["result"]["isError"])
        self.assertNotIn("xxxx", json.dumps(r))

    def test_pocket_passthrough(self):
        class Pocket:
            tools = [{"name": "corpus_status", "inputSchema": {}}]

            def request(self, method, params):
                return {"method": method, "params": params}

        b = Bridge(self.peer, pocket=Pocket())
        self.assertEqual(
            b.call("corpus_status", {}),
            {"method": "tools/call", "params": {"name": "corpus_status", "arguments": {}}},
        )

    def test_hindsight_local_read(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                calls.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                if self.path.endswith("/recall"):
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(
                        b'{"results":[{"id":"m1","document_id":"fixture01","text":"fixture BOREALIS-EXP-01","context":"[c:fixture01]"}]}'
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        b = Bridge(self.peer, hindsight=HindsightRecall(server.server_port, "research"))
        r = b.call("yarn_hindsight_recall", {"query": "history"})["structuredContent"]
        self.assertEqual(r["data"]["results"][0]["id"], "m1")
        self.assertEqual(r["data"]["source_citations"][0]["yarn_cite"], "[c:fixture01]")
        self.assertTrue(r["data"]["source_citations"][0]["not_a_scientific_citation"])
        self.assertIn("combined_rendered_tokens", r["data"]["token_accounting"])
        self.assertEqual(calls, [("/v1/default/banks/research/memories/recall", {"query": "history"})])
        with self.assertRaises(BridgeError):
            b.call("yarn_hindsight_recall", {"query": "history", "bank": "other"})
        with self.assertRaises(ValueError):
            HindsightRecall(server.server_port, "../other")

    def test_honcho_local_read_and_combined_recall(self):
        calls = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, body))
                if self.path == "/v3/workspaces/research/search":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(
                        json.dumps(
                            [
                                {
                                    "id": "ho-1",
                                    "session_id": "borealis-20260119-02",
                                    "content": "Dr. Ada Chen noted BOREALIS-EXP-01 failed at 61.2% in borealis_eviction.py [c:borealis-20260119-02]",
                                    "metadata": {"source_conversation_id": "borealis-20260119-02", "speaker": "Dr. Ada Chen"},
                                }
                            ]
                        ).encode("utf-8")
                    )
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        ho = HonchoRecall(server.server_port, "research")
        b = Bridge(self.peer, honcho=ho)
        tool_names = {t["name"] for t in b.tools}
        self.assertIn("yarn_honcho_recall", tool_names)
        self.assertIn("yarn_combined_recall", tool_names)

        r_ho = b.call("yarn_honcho_recall", {"query": "BOREALIS-EXP-01"})["structuredContent"]
        self.assertEqual(r_ho["source"], "honcho")
        self.assertEqual(r_ho["data"]["source_citations"][0]["yarn_cite"], "[c:borealis-20260119-02]")
        self.assertTrue(r_ho["data"]["source_citations"][0]["not_a_scientific_citation"])

        r_comb = b.call("yarn_combined_recall", {"query": "BOREALIS-EXP-01", "max_tokens": 256, "limit": 4})["structuredContent"]
        self.assertEqual(r_comb["source"], "combined_memory")
        self.assertTrue(r_comb["data"]["token_accounting"]["fits_budget"])
        self.assertLessEqual(r_comb["data"]["token_accounting"]["combined_rendered_tokens"], 256)
        self.assertIn("BOREALIS-EXP-01", r_comb["data"]["pockettl0n_handoff_hints"])
        self.assertTrue(all(c["not_a_scientific_citation"] is True for c in r_comb["data"]["source_citations"]))

        with self.assertRaises(ValueError):
            HonchoRecall(server.server_port, "../bad")
        with self.assertRaises(ValueError):
            HonchoRecall(server.server_port, "research", peer="../bad")
        self.assertTrue(any(path == "/v3/workspaces/research/search" for path, _ in calls))

    def test_upstream_timeout(self):
        with self.assertRaises(BridgeError):
            StdioPeer([sys.executable, "-c", "import time; time.sleep(5)"], timeout=0.1)


class TestMemoryAccountingAndGym(unittest.TestCase):
    def test_source_linked_citations_and_statuses(self):
        known = {"borealis-20260105-01", "cinder-20260212-07"}
        items = [
            {"id": "h1", "document_id": "borealis-20260105-01", "text": "Dr. Ada Chen ran BOREALIS-EXP-01 on 2026-01-19"},
            {"id": "h2", "text": "See [c:cinder-20260212-07] for CINDER-EXP-02"},
            {"id": "h3", "document_id": "unknown-9999", "text": "Out-of-archive ID"},
            {"id": "h4", "text": "Unlinked memory fragment"},
        ]
        cites = link_memory_citations(items, source_backend="hindsight", known_conversation_ids=known)
        self.assertEqual([c["citation_status"] for c in cites], ["source_linked", "source_linked", "unverified_link", "unlinked_memory"])
        self.assertEqual(cites[0]["yarn_cite"], "[c:borealis-20260105-01]")
        self.assertEqual(cites[0]["speaker"], "Dr. Ada Chen")
        self.assertEqual(cites[0]["timestamp"], "2026-01-19")
        self.assertIn("BOREALIS-EXP-01", cites[0]["primary_evidence_hints"])
        self.assertTrue(all(c["not_a_scientific_citation"] is True for c in cites))

    def test_combined_prompt_token_accounting_and_exact_packing(self):
        counter = TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)
        acct = account_combined_prompt_tokens(
            "Memory line about BOREALIS-EXP-01.",
            evidence_text="Primary artifact borealis_eviction.py states 87.9% support.",
            query="What happened in BOREALIS-EXP-01?",
            budget_tokens=512,
            counter=counter,
        )
        self.assertTrue(acct["fits_budget"])
        self.assertEqual(
            acct["combined_rendered_tokens"] - acct["sum_of_parts_tokens"],
            acct["bpe_boundary_delta"],
        )

        # Pack entries including duplicate and long entry under a tight 140-token budget
        entries = [
            {"source_backend": "yarn_archive", "yarn_cite": "[c:doc1]", "timestamp": "2026-01-05", "text": "Short verified fact about H-BOR-1."},
            {"source_backend": "hindsight", "yarn_cite": "[c:doc1]", "timestamp": "2026-01-05", "text": "Short verified fact about H-BOR-1."},
            {"source_backend": "hindsight", "yarn_cite": "[c:doc2]", "timestamp": "2026-02-01", "text": " ".join([f"token{i}" for i in range(400)])},
        ]
        packed, final_acct = pack_memory_entries_to_token_budget(
            entries,
            budget_tokens=140,
            counter=counter,
            query="Summarize H-BOR-1",
        )
        self.assertTrue(final_acct["fits_budget"])
        self.assertLessEqual(final_acct["combined_rendered_tokens"], 140)
        self.assertGreaterEqual(len(packed), 1)
        # Duplicate entry removed; long entry clipped cleanly if included
        self.assertLessEqual(len(packed), 2)
        if len(packed) == 2:
            self.assertTrue(packed[1].get("clipped"))
            self.assertIsInstance(packed[1].get("visible_char_end"), int)

    def test_rrf_cross_backend_dedup_and_consensus(self):
        yarn_entries = [
            {"memory_id": "y1", "source_backend": "yarn_archive", "source_conversation_id": "doc-a", "yarn_cite": "[c:doc-a]", "text": "Short snippet A", "primary_evidence_hints": ["EXP-1"]},
            {"memory_id": "y2", "source_backend": "yarn_archive", "source_conversation_id": "doc-b", "yarn_cite": "[c:doc-b]", "text": "Short snippet B", "primary_evidence_hints": []},
        ]
        sem_entries = [
            {"memory_id": "h1", "source_backend": "hindsight", "source_conversation_id": "doc-b", "yarn_cite": "[c:doc-b]", "text": "Full verbatim conversation B with speaker and date", "primary_evidence_hints": ["EXP-2"]},
            {"memory_id": "h2", "source_backend": "hindsight", "source_conversation_id": "doc-c", "yarn_cite": "[c:doc-c]", "text": "Full verbatim conversation C", "primary_evidence_hints": []},
        ]
        fused = fuse_memory_entries_rrf(yarn_entries, sem_entries)
        cids = [e["source_conversation_id"] for e in fused]
        self.assertEqual(len(cids), len(set(cids)))
        self.assertEqual(cids[0], "doc-b")  # Corroborated by both backends -> ranked first!
        self.assertEqual(set(fused[0]["corroborated_by"]), {"yarn_archive", "hindsight"})
        self.assertIn("Full verbatim conversation B", fused[0]["text"])
        self.assertIn("EXP-2", fused[0]["primary_evidence_hints"])

    def test_synthetic_longitudinal_gym_determinism_and_index(self):
        counter = TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)
        self.assertEqual(len(SYNTHETIC_CONVERSATIONS), 24)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            export_meta = export_synthetic_yarn_jsonl(root / "synth.jsonl")
            self.assertEqual(export_meta["conversations_count"], 24)
            path_to_cid, pocket_meta = build_paired_pockettl0n_index(root / "pocket.db", counter)
            self.assertEqual(pocket_meta["chunks_count"], 20)
            self.assertEqual(pocket_meta["edges_count"], 6)
            gym1 = build_frozen_longitudinal_tasks(path_to_cid)
            gym2 = build_frozen_longitudinal_tasks(path_to_cid)
            self.assertEqual(gym1["total_tasks"], 32)
            self.assertEqual(gym1["commitment_hash"], gym2["commitment_hash"])
            self.assertEqual(gym1["counts_by_family"]["absent_history_trap"], 4)
            self.assertEqual(gym1["counts_by_family"]["evolving_hypothesis"], 6)


if __name__ == "__main__":
    unittest.main()
