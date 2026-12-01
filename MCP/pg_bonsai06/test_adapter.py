import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from MCP.pg_bonsai06.gym import make_world


class TestPg06AdapterPipeline(unittest.TestCase):
    def test_split_quarantine_and_export_schema(self):
        from MCP.pg_bonsai06.adapter_trainer import export_gym_and_gdk_datasets
        from MCP.pg_bonsai06.gdk_app.pg06_gdk.app import ResearchControllerGDK

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            app = ResearchControllerGDK(tmp_p / "state", checkpoint=None)
            app.run_episode(make_world("train", 0))
            app.run_episode(make_world("test_locked", 0))
            app.run_episode(make_world("confirm_sealed", 0))

            exp = export_gym_and_gdk_datasets(tmp_p / "data", gdk_ledger_path=app.ledger_path, n_train=4, n_dev=2, tokenize_check=False)
            self.assertEqual(exp["admitted_gdk_sessions"], 1)
            self.assertEqual(exp["quarantined_gdk_sessions"], 2)

            rows = [json.loads(l) for l in (tmp_p / "data" / "bonsai_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertTrue(any(r["source"] == "pg06_gdk" for r in rows))
            self.assertFalse(any("test_locked" in r["root_id"] or "confirm_sealed" in r["root_id"] for r in rows))

    def test_zero_init_and_binary_ste_adapter(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        from MCP.pg_bonsai06.adapter_trainer import attach_controller_lora, load_lora_state_dict, lora_state_dict
        from MCP.pg_bonsai06.models import Pg06Controller

        base = Pg06Controller(d=48, loops=2, persistent=True)
        base.eval()
        obs = torch.randn(1, 26)
        h, hm, em = base.init_state(1)
        with torch.no_grad():
            ref_logits = base.step_forward(obs, h, hm, em)["action_logits"]

        attach_controller_lora(base, rank=4, alpha=8.0, quant="binary_ste")
        with torch.no_grad():
            zero_logits = base.step_forward(obs, h, hm, em)["action_logits"]
        self.assertTrue(torch.allclose(ref_logits, zero_logits, atol=1e-6))

        sd = lora_state_dict(base)
        self.assertGreater(len(sd), 0)
        load_lora_state_dict(base, sd)


if __name__ == "__main__":
    unittest.main()
