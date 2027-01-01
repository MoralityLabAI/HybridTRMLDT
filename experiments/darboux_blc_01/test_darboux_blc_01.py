"""Unit & verification tests for DARBOUX-BLC-01."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
torch.set_num_threads(4)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from research_gym.darboux_blc.operators import (
    audit_operator_nondegeneracy,
    compute_intertwining_residuals,
    conjugate_adapter_darboux,
)
from research_gym.darboux_blc.synthetic_witness import run_synthetic_witness
from research_gym.darboux_blc.trm_intertwining import (
    capture_all_visit_states,
    extract_local_visit_jacobian,
    run_single_visit,
)
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM, CompactTRMSpec
from research_gym.stagecraft_trm_compact.trajectory_env import SEQ_LEN, VOCAB_SIZE, SafeStagecraftKeyring


class TestDarbouxBLC01(unittest.TestCase):
    def test_01_zero_operator_strictly_ruled_out(self) -> None:
        D0 = torch.zeros((24, 32), dtype=torch.float32)
        nd = audit_operator_nondegeneracy(D0, target_rank=8)
        self.assertTrue(nd["is_zero_degenerate"])
        self.assertFalse(nd["non_degenerate_pass"])
        J1 = [torch.eye(32)]
        J2 = [torch.eye(24)]
        res = compute_intertwining_residuals(D0, J1, J2)
        self.assertGreater(res["rel_residual_1step"], 1e6)

    def test_02_exact_noninvertible_intertwining_and_conjugation_algebra(self) -> None:
        torch.manual_seed(7)
        d1, d2, r = 12, 9, 4
        Q1, _ = torch.linalg.qr(torch.randn(d1, d1))
        Q2, _ = torch.linalg.qr(torch.randn(d2, d2))
        S, _ = torch.linalg.qr(torch.randn(r, r))
        B = torch.randn(r, r)
        J1 = Q1 @ torch.block_diag(B, torch.eye(d1 - r) * 0.3) @ Q1.T
        J2 = Q2 @ torch.block_diag(S @ B @ S.T, torch.eye(d2 - r) * 0.7) @ Q2.T
        D = Q2[:, :r] @ S @ Q1[:, :r].T
        res = compute_intertwining_residuals(D, [J1], [J2])
        self.assertLess(res["rel_residual_1step"], 1e-5)
        self.assertLess(res["rel_residual_2step"], 1e-5)

        # Adapter conjugation algebra: D (J1 + Delta1) == (J2 + D Delta1 D^+) D
        A = torch.randn(r, r) * 0.2
        Delta1 = Q1[:, :r] @ A @ Q1[:, :r].T
        Delta2 = conjugate_adapter_darboux(D, Delta1)
        err = float(torch.linalg.norm(D @ (J1 + Delta1) - (J2 + Delta2) @ D).item())
        self.assertLess(err, 1e-4)

    def test_03_synthetic_dark_mode_mirage_and_darboux_blc_win(self) -> None:
        out = run_synthetic_witness(seed=2027, rank=8)
        m = out["methods"]
        # 1. D=0 rejected
        self.assertFalse(m["zero_operator_rejected"]["nondegeneracy"]["non_degenerate_pass"])
        # 2. Pure Darboux achieves low intertwining residual yet suffers Dark-Mode Mirage (zero functional energy & failed flip)!
        self.assertLess(m["darboux_pure"]["intertwining_holdout"]["rel_residual_1step"], 0.12)
        self.assertLess(m["darboux_pure"]["functional_subspace_energy_frac"], 0.15)
        self.assertLess(m["darboux_pure"]["ood_3step_cf_flip_acc"], 0.35)
        # 3. BLC-guided Darboux discards dark modes and beats PCA, CCA, LoRA, and pure Darboux on OOD 3-step intervention!
        blc_acc = m["darboux_blc"]["ood_3step_cf_flip_acc"]
        self.assertGreater(blc_acc, 0.70)
        self.assertGreater(m["darboux_blc"]["functional_subspace_energy_frac"], 0.75)
        for other in ("darboux_pure", "pca_matched", "cca_matched", "lora_matched", "random_orth_sham"):
            self.assertGreater(blc_acc, m[other]["ood_3step_cf_flip_acc"] + 0.15, f"Failed vs {other}: {blc_acc} vs {m[other]['ood_3step_cf_flip_acc']}")

    def test_04_trm_local_jacobian_matches_exact_autograd_jvp(self) -> None:
        torch.manual_seed(13)
        spec = CompactTRMSpec(
            name="tiny_jac_test", vocab_size=VOCAB_SIZE, max_seq_len=64, num_tasks=8,
            d_model=24, head_dim=6, n_heads_per_layer=(4, 4), ffn_dims_per_layer=(48, 48),
            n_inner=2, t_cycles=1, supervision_steps=4,
        )
        model = CompactFaithfulTRM(spec)
        model.eval()
        x_ids = torch.randint(0, VOCAB_SIZE, (1, SEQ_LEN))
        t_ids = torch.tensor([0], dtype=torch.long)

        J_fd = extract_local_visit_jacobian(model, x_ids, t_ids, visit_idx=1, channel="y", eps=1e-3, col_chunk=8)

        # Verify against exact analytical torch.func.jvp on 4 random directions
        cap = capture_all_visit_states(model, {"input_ids": x_ids, "task_ids": t_ids})
        x_emb, y_base, z_base = cap["x_emb"], cap["ys"][1], cap["zs"][1]
        pos_ctrl = torch.tensor([0, 1, 2, 3, 4, 7, 10, 13, 16, 19], dtype=torch.long)

        def _f(delta: torch.Tensor) -> torch.Tensor:
            yb = y_base + delta.view(1, 1, -1).expand(1, SEQ_LEN, -1)
            yo, _ = run_single_visit(model, x_emb, yb, z_base)
            return 0.5 * yo[0, 0, :] + 0.5 * yo[0, pos_ctrl, :].mean(dim=0)

        for _ in range(4):
            v = torch.randn(24)
            _, jvp_exact = torch.func.jvp(_f, (torch.zeros(24),), (v,))
            rel_err = float((J_fd @ v - jvp_exact).norm().item() / max(float(jvp_exact.norm().item()), 1e-6))
            self.assertLess(rel_err, 2e-3, f"FD Jacobian diverged from exact torch.func.jvp: rel_err={rel_err}")

    def test_05_sealed_firewall_preserved(self) -> None:
        kr = SafeStagecraftKeyring()
        with self.assertRaises(PermissionError):
            kr.derive_root_key("sealed_confirm", 0)


if __name__ == "__main__":
    unittest.main()
