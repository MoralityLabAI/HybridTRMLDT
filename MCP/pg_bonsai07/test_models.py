import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import torch
except ImportError:
    torch = None

from MCP.pg_bonsai07.models import LatentRepairNet, Pg07Controller


@unittest.skipIf(torch is None, "torch required for Pg07Controller tests")
class TestPg07Models(unittest.TestCase):
    def test_controller_and_repair_shapes(self):
        m = Pg07Controller(obs_dim=28, n_actions=8, d=48, loops=4, use_clocks=True)
        h, em = m.init_state(2)
        obs = torch.zeros(2, 28)
        out = m.step_forward(obs, h, em, ext_step=3)
        self.assertEqual(out["h"].shape, (2, 48))
        self.assertEqual(out["action_logits"].shape, (2, 8))
        self.assertEqual(out["probe_pred"].shape, (2, 5))
        rep = LatentRepairNet(d=48, obs_dim=28)
        h2 = rep(out["h"], obs)
        self.assertEqual(h2.shape, (2, 48))


if __name__ == "__main__":
    unittest.main()
