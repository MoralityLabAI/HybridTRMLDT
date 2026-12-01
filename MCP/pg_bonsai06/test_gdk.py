import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gdk_app"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai06.gym import make_world
from pg06_gdk.app import ResearchControllerGDK


class TestGdkApp(unittest.TestCase):
    def test_persistent_state_revoke_export_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp) / "state"
            app = ResearchControllerGDK(state_dir, checkpoint=None)
            self.assertTrue(app.mode.startswith("deterministic_fallback"))
            res = app.run_episode(make_world("dev", 0))
            self.assertTrue(res["receipt"]["accepted"])
            self.assertEqual(len(app.ledger), 1)
            # Reload from persistent state
            app2 = ResearchControllerGDK(state_dir, checkpoint=None)
            self.assertEqual(len(app2.ledger), 1)
            removed = app2.revoke_source(res["receipt"]["root_id"], 1)
            self.assertEqual(removed, 1)
            self.assertEqual(len(app2.ledger), 0)
            # Export corpus
            app2.run_episode(make_world("dev", 1))
            n_exp = app2.export_corpus(Path(tmp) / "export.jsonl")
            self.assertEqual(n_exp, 1)


if __name__ == "__main__":
    unittest.main()
