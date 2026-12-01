import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gdk_app"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai07.gym import make_research_world
from pg07_gdk.app import JointResearchGDK


class TestPg07Gdk(unittest.TestCase):
    def test_packets_selective_revoke_replay_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            app = JointResearchGDK(tmp_p / "state", checkpoint=None)
            self.assertTrue(app.mode.startswith("deterministic_fallback"))

            e_tr = app.run_episode(make_research_world("train", 0))
            e_te = app.run_episode(make_research_world("test_locked", 0))
            self.assertTrue(e_tr["receipt"]["accepted"])
            self.assertTrue(e_te["receipt"]["accepted"])
            self.assertTrue(app.replay(0))
            self.assertTrue(app.replay(1))

            # Selective revocation deletes only targeted source, keeps independent memory!
            removed = app.revoke_source(e_te["source_id"], 1)
            self.assertEqual(removed, 1)
            self.assertIn(e_tr["source_id"], app.source_memory)
            self.assertNotIn(e_te["source_id"], app.source_memory)

            # Export admits train/dev only (quarantines test_locked)
            n_exp = app.export_corpus(tmp_p / "export.jsonl")
            self.assertEqual(n_exp, 1)


if __name__ == "__main__":
    unittest.main()
