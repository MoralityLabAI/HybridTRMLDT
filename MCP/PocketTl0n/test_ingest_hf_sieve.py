"""Pure-stdlib unit tests for MCP.PocketTl0n.ingest_hf_sieve (no network or HF credentials)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from .ingest_hf_sieve import (
        extract_text_and_meta_from_row,
        infer_repo_from_attribution,
        ingest_hf_sieve_to_pockettl0n,
        load_sieve_manifest,
    )
    from .store import ResearchIndex
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.ingest_hf_sieve import (  # type: ignore[no-redef]
        extract_text_and_meta_from_row,
        infer_repo_from_attribution,
        ingest_hf_sieve_to_pockettl0n,
        load_sieve_manifest,
    )
    from MCP.PocketTl0n.store import ResearchIndex  # type: ignore[no-redef]


class TestIngestHfSieve(unittest.TestCase):
    def test_infer_repo_from_attribution(self):
        repo, src, rev = infer_repo_from_attribution(
            {
                "source_archive": "2026-12-04--fdt-cat-01-completion-and-fdt.tar",
                "source_path": "fdt-cat-01-completion-and-fdt/work/SelfModel/Proof.lean",
                "family": "drive_repo:abc",
            },
            default_repo="Fallback",
        )
        self.assertEqual(repo, "fdt-cat-01-completion-and-fdt")
        self.assertEqual(src, "fdt-cat-01-completion-and-fdt/work/SelfModel/Proof.lean")
        self.assertEqual(rev, "2026-12-04--fdt-cat-01-completion-and-fdt.tar")

        repo2, src2, rev2 = infer_repo_from_attribution(None, default_repo="Fallback")
        self.assertEqual((repo2, src2, rev2), ("Fallback", "", "sieve-v1"))

    def test_extract_and_end_to_end_offline_ingest(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cache_dir = root / "cache"
            repo_dir = cache_dir / "LocalTest__sieve"
            repo_dir.mkdir(parents=True)

            docs_path = repo_dir / "pretrain_docs.jsonl"
            attr_path = repo_dir / "attribution.jsonl"
            docs_path.write_text(
                "\n".join([
                    json.dumps({
                        "root": "doc:1",
                        "family": "fam:1",
                        "lane": "lean_formal",
                        "is_lean": True,
                        "positions": 120,
                        "text": "import Mathlib\ntheorem test_soundness (n : Nat) : n = n := rfl\n-- Verified Lean proof artifact for PocketTl0n.",
                    }),
                    json.dumps({
                        "root": "doc:2",
                        "family": "fam:2",
                        "lane": "research_prose",
                        "is_lean": False,
                        "positions": 90,
                        "text": "Experiment MUON-01 measured dev_nll = 2.4499 across 3.961B tokens with Prime-RL Muon. Contact: synthetic.researcher@gmail.com",
                    }),
                    json.dumps({
                        "root": "doc:secret",
                        "family": "fam:3",
                        "lane": "research_prose",
                        "is_lean": False,
                        "positions": 40,
                        "text": "leaked token ghp_123456789012345678901234567890123456 must never enter index",
                    }),
                ]) + "\n",
                encoding="utf-8",
            )
            attr_path.write_text(
                "\n".join([
                    json.dumps({"root": "doc:1", "source_archive": "2026-12-05--LeanLab.tar", "source_path": "LeanLab/Proofs/Soundness.lean"}),
                    json.dumps({"root": "doc:2", "source_archive": "2026-12-11--DataGoblin.tar", "source_path": "DataGoblin/reports/muon_report.md"}),
                    json.dumps({"root": "doc:secret", "source_archive": "2026-12-11--DataGoblin.tar", "source_path": "DataGoblin/secret.txt"}),
                ]) + "\n",
                encoding="utf-8",
            )

            spec = {
                "id": "local_test_sieve",
                "repo_id": "LocalTest/sieve",
                "filename": "pretrain_docs.jsonl",
                "attribution_filename": "attribution.jsonl",
                "kind": "personal_sieve_jsonl",
                "lane": "research_prose",
                "default_repo": "DefaultRepo",
                "default_artifact": "report",
            }
            manifest_p = root / "manifest.json"
            manifest_p.write_text(
                json.dumps({
                    "sources": [spec],
                    "optional_sources": [{
                        "id": "optional_code",
                        "repo_id": "LocalTest/sieve",
                        "filename": "code.jsonl",
                        "kind": "generic_jsonl",
                        "lane": "code",
                        "default_repo": "CodeRepo",
                        "default_artifact": "source_code",
                    }],
                }),
                encoding="utf-8",
            )
            self.assertEqual(len(load_sieve_manifest(manifest_p, include_optional=False)), 1)
            self.assertEqual(len(load_sieve_manifest(manifest_p, include_optional=True)), 2)

            db_path = root / "out.db"
            receipt = ingest_hf_sieve_to_pockettl0n(
                db_path=db_path,
                cache_dir=cache_dir,
                manifest_path=manifest_p,
                extract_graph=True,
            )
            self.assertEqual(receipt["docs_by_source"]["local_test_sieve"], 2)
            self.assertEqual(receipt["skipped_secret_docs"], 1)
            self.assertGreaterEqual(receipt["chunks_count"], 2)
            self.assertGreaterEqual(receipt["claims_count"], 2)

            idx = ResearchIndex(db_path)
            try:
                hits = idx.lexical_search("test_soundness", limit=5)
                self.assertGreaterEqual(len(hits), 1)
                self.assertEqual(hits[0][1]["repo"], "LeanLab")
                self.assertEqual(hits[0][1]["artifact_type"], "proof")
                self.assertIn("test_soundness", hits[0][1]["text"])
                # Email redacted cleanly and secret doc excluded
                m_hits = idx.lexical_search("MUON-01", limit=5)
                self.assertGreaterEqual(len(m_hits), 1)
                self.assertIn("MUON-01", m_hits[0][1]["text"])
                self.assertNotIn("synthetic.researcher@gmail.com", m_hits[0][1]["text"])
                self.assertIn("<redacted-email>", m_hits[0][1]["text"])
                self.assertEqual(idx.lexical_search("ghp_123456789012345678901234567890123456", limit=5), [])
            finally:
                idx.close()


if __name__ == "__main__":
    unittest.main()
