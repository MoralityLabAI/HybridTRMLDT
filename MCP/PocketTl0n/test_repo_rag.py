"""Pure-stdlib unit tests for Repo RAG annotation, indexing, symbol lookup & MCP routing."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from .repo_rag import (
        RepoAnnotationStore,
        RepoRAGLookup,
        build_repo_rag_index,
        extract_chunk_symbols,
    )
    from .server import TOOLS
    from .store import ResearchIndex, build_research_db, wire
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.repo_rag import (  # type: ignore[no-redef]
        RepoAnnotationStore,
        RepoRAGLookup,
        build_repo_rag_index,
        extract_chunk_symbols,
    )
    from MCP.PocketTl0n.server import TOOLS  # type: ignore[no-redef]
    from MCP.PocketTl0n.store import ResearchIndex, build_research_db, wire  # type: ignore[no-redef]

ROOT = Path(__file__).resolve().parents[2]


def _build_fixture_corpus(db_path: Path) -> dict[str, str]:
    chunks = [
        {
            "repo": "HybridTRMLDT",
            "commit_sha": "a1b2c3d4e5f601",
            "source": "README.md",
            "artifact_type": "report",
            "section": "Overview",
            "revision": "a1b2c3d4e5f601",
            "ordinal": 0,
            "bonsai_tokens": 120,
            "text": "# HybridTRMLDT\n\nPocketTl0n persistent research memory MCP server and Bonsai ternary local inference engine. Experiment PTL-06 validated 191M tokens.",
        },
        {
            "repo": "HybridTRMLDT",
            "commit_sha": "a1b2c3d4e5f601",
            "source": "MCP/PocketTl0n/controller.py",
            "artifact_type": "source_code",
            "section": "AdaptiveContextController",
            "revision": "a1b2c3d4e5f601",
            "ordinal": 0,
            "bonsai_tokens": 110,
            "text": "class AdaptiveContextController:\n    pass\n\ndef pack_context_packet(chunks, budget):\n    return chunks\n",
        },
        {
            "repo": "TradeLayer-Rust",
            "commit_sha": "f0e1d2c3b4a599",
            "source": "Cargo.toml",
            "artifact_type": "config",
            "section": "package",
            "revision": "f0e1d2c3b4a599",
            "ordinal": 0,
            "bonsai_tokens": 60,
            "text": '[package]\nname = "tradelayer-core"\ndescription = "Deterministic Bitcoin UTXO derivatives and DLC settlement engine in Rust."\n',
        },
        {
            "repo": "TradeLayer-Rust",
            "commit_sha": "f0e1d2c3b4a599",
            "source": "src/settlement.rs",
            "artifact_type": "source_code",
            "section": "SettlementEngine",
            "revision": "f0e1d2c3b4a599",
            "ordinal": 0,
            "bonsai_tokens": 90,
            "text": "pub struct SettlementEngine { pub epoch: u64 }\npub fn verify_dlc_payout(epoch: u64) -> bool { epoch > 0 }\n",
        },
        {
            "repo": "LeanFDT",
            "commit_sha": "11223344556677",
            "source": "Proofs/Soundness.lean",
            "artifact_type": "proof",
            "section": "fdt_equilibrium_sound",
            "revision": "11223344556677",
            "ordinal": 0,
            "bonsai_tokens": 95,
            "text": "import Mathlib\ntheorem fdt_equilibrium_sound (n : Nat) : n = n := rfl\ndef FDTAgent := Nat\n-- Experiment FDT-CAT-01 verified in HybridTRMLDT.\n",
        },
        {
            "repo": "2026-12-11",
            "commit_sha": "2026-12-11--sieve.tar",
            "source": "research_prose/note.md",
            "artifact_type": "conversation_export",
            "section": "Discussion",
            "revision": "2026-12-11--sieve.tar",
            "ordinal": 0,
            "bonsai_tokens": 85,
            "text": "Discussion of HybridTRMLDT and HybridTRMLDT PTL-06 retrieval scaling with HybridTRMLDT Bonsai results.",
            "metadata": {"hf_dataset": "LocalTest/sieve", "lane": "research_prose"},
        },
    ]
    meta = build_research_db(db_path, chunks=chunks)
    return {"snapshot": meta["snapshot"]}


class TestRepoRAG(unittest.TestCase):
    def test_symbol_extractor_covers_languages_and_experiments(self):
        lean_syms = extract_chunk_symbols(
            "theorem alpha_sound : True := trivial\ndef BetaModel := Nat\n-- PTL-06\n",
            source="Proofs/A.lean",
            artifact_type="proof",
            ordinal=0,
        )
        kinds = {k: n for k, n in lean_syms}
        self.assertEqual(kinds.get("lean_theorem"), "alpha_sound")
        self.assertEqual(kinds.get("lean_def"), "BetaModel")
        self.assertEqual(kinds.get("experiment_id"), "PTL-06")

        rs_syms = extract_chunk_symbols(
            "pub struct OrderBook {}\npub fn match_order() {}\n",
            source="src/lib.rs",
            artifact_type="source_code",
            ordinal=0,
        )
        rk = {k: n for k, n in rs_syms}
        self.assertEqual(rk.get("rust_type"), "OrderBook")
        self.assertEqual(rk.get("rust_fn"), "match_order")
        self.assertEqual(rk.get("entry_file"), "src/lib.rs")

    def test_build_annotate_lookup_and_stdio_mcp_14_tools(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            db_path = root / "corpus.db"
            sidecar_path = db_path.with_suffix(".repo_rag.db")
            ann_path = db_path.with_name(f"{db_path.stem}_annotations.db")
            info = _build_fixture_corpus(db_path)
            snap = info["snapshot"]

            # 1. Build non-destructive Repo RAG sidecar
            receipt = build_repo_rag_index(db_path, sidecar_path)
            self.assertEqual(receipt["repos_count"], 4)
            self.assertEqual(receipt["git_repos_count"], 3)
            self.assertGreaterEqual(receipt["symbols_count"], 8)
            self.assertGreaterEqual(receipt["links_count"], 2)

            # 2. Direct lookup & domain/kind filtering
            ann = RepoAnnotationStore(ann_path)
            lkp = RepoRAGLookup(sidecar_path, annotations=ann)
            try:
                git_only = lkp.lookup_repos("Bitcoin UTXO settlement", source_kind="git_repo", limit=5)
                self.assertEqual(git_only["repos"][0]["repo"], "TradeLayer-Rust")
                self.assertEqual(git_only["repos"][0]["domain"], "bitcoin_cryptography_protocols")
                self.assertIn("tradelayer-core", git_only["repos"][0]["aliases"])

                # Exact symbol jump across Lean + Python + Rust + Experiment ID
                sym_lean = lkp.lookup_symbol("fdt_equilibrium_sound")
                self.assertTrue(sym_lean["symbols"][0]["exact_match"])
                self.assertEqual(sym_lean["symbols"][0]["repo"], "LeanFDT")
                self.assertEqual(sym_lean["symbols"][0]["symbol_kind"], "lean_theorem")

                sym_rs = lkp.lookup_symbol("SettlementEngine", kind="rust_type")
                self.assertEqual(sym_rs["symbols"][0]["repo"], "TradeLayer-Rust")

                # Repo structure shows linked sieve session & directions
                st = lkp.lookup_repo_structure("HybridTRMLDT")
                self.assertEqual(st["repo_card"]["source_kind"], "git_repo")
                self.assertTrue(any(lk["dst_repo"] == "2026-12-11" for lk in st["sieve_links"]))
            finally:
                lkp.close()
                ann.close()

            # 3. Full MCP stdio JSON-RPC test (auto-discovers *.repo_rag.db and *_annotations.db!)
            reqs = [
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "corpus_status", "arguments": {}}},
                {
                    "jsonrpc": "2.0", "id": 4, "method": "tools/call",
                    "params": {
                        "name": "annotate_repo",
                        "arguments": {
                            "snapshot": snap,
                            "repo": "TradeLayer-Rust",
                            "tags": ["dlc-production", "canonical-btc"],
                            "aliases": ["tlsr"],
                            "priority": 2.0,
                            "notes": "Primary Rust Bitcoin derivatives settlement engine.",
                        },
                    },
                },
                {
                    "jsonrpc": "2.0", "id": 5, "method": "tools/call",
                    "params": {
                        "name": "lookup_repos",
                        "arguments": {"snapshot": snap, "query": "tlsr dlc-production", "source_kind": "git_repo"},
                    },
                },
                {
                    "jsonrpc": "2.0", "id": 6, "method": "tools/call",
                    "params": {
                        "name": "lookup_repo_structure",
                        "arguments": {"snapshot": snap, "repo": "tlsr"},
                    },
                },
                {
                    "jsonrpc": "2.0", "id": 7, "method": "tools/call",
                    "params": {
                        "name": "lookup_symbol",
                        "arguments": {"snapshot": snap, "query": "pack_context_packet"},
                    },
                },
                {
                    "jsonrpc": "2.0", "id": 8, "method": "tools/call",
                    "params": {
                        "name": "search_evidence",
                        "arguments": {
                            "snapshot": snap,
                            "query": "fdt_equilibrium_sound Lean theorem",
                            "mode": "repo_routed",
                            "limit": 5,
                        },
                    },
                },
            ]
            proc = subprocess.run(
                [sys.executable, "-m", "MCP.PocketTl0n.server", str(db_path)],
                cwd=str(ROOT),
                input="\n".join(map(wire, reqs)) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=20,
            )
            resps = [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(len(resps), 8)
            self.assertEqual(len(resps[1]["result"]["tools"]), len(TOOLS))
            self.assertGreaterEqual(len(resps[1]["result"]["tools"]), 14)
            for r in resps[2:]:
                self.assertFalse(r["result"]["isError"], f"unexpected error: {r}")

            status = resps[2]["result"]["structuredContent"]
            self.assertTrue(status["repo_rag_attached"])
            self.assertTrue(status["annotations_attached"])

            # Curated annotation persisted and resolved alias "tlsr" -> "TradeLayer-Rust"
            lkp_res = resps[4]["result"]["structuredContent"]
            self.assertEqual(lkp_res["repos"][0]["repo"], "TradeLayer-Rust")
            self.assertTrue(lkp_res["repos"][0]["annotated"])
            self.assertIn("dlc-production", lkp_res["repos"][0]["tags"])

            struct_res = resps[5]["result"]["structuredContent"]
            self.assertEqual(struct_res["repo_card"]["repo"], "TradeLayer-Rust")
            self.assertEqual(struct_res["repo_card"]["notes"], "Primary Rust Bitcoin derivatives settlement engine.")

            sym_res = resps[6]["result"]["structuredContent"]
            self.assertEqual(sym_res["symbols"][0]["symbol_name"], "pack_context_packet")
            self.assertEqual(sym_res["symbols"][0]["repo"], "HybridTRMLDT")

            routed_res = resps[7]["result"]["structuredContent"]
            self.assertEqual(routed_res["mode"], "repo_routed")
            self.assertEqual(routed_res["evidence"][0]["repo"], "LeanFDT")
            self.assertEqual(routed_res["evidence"][0]["retrieval_mode"], "repo_routed:symbol_jump")
            self.assertGreaterEqual(len(routed_res["routed_repos"]), 1)


if __name__ == "__main__":
    unittest.main()
