"""Unit tests for DARBOUX-BLC-02 locality capacity gates, LoRA adapters, screening, and firewall."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from research_gym.darboux_blc_02.adapter_screening_and_retention import (
    ActiveLoRAContext,
    LoRAWeightAdapter,
    compute_ordinary_adapter_sim,
    hash_model_weights_sha256,
    spearman_rho,
    topk_regret,
)
from research_gym.darboux_blc_02.locality_gate import (
    _scope_forward_and_continuation,
    extract_exact_causal_vjp_jacobian,
)
from research_gym.darboux_blc.trm_intertwining import capture_all_visit_states
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM, CompactTRMSpec
from research_gym.stagecraft_trm_compact.trajectory_env import (
    ROOT_BANDS,
    SafeStagecraftKeyring,
    build_eval_suite,
    build_transition_panel,
    collate_transition_samples,
)


def _tiny_trm(seed: int = 123) -> CompactFaithfulTRM:
    torch.manual_seed(seed)
    spec = CompactTRMSpec(
        name="tiny_d2_test_trm",
        d_model=64,
        head_dim=16,
        n_heads_per_layer=(4, 4),
        ffn_dims_per_layer=(128, 128),
        n_inner=2,
        supervision_steps=4,
    )
    m = CompactFaithfulTRM(spec)
    m.eval()
    return m


class TestDarbouxBLC02(unittest.TestCase):
    def test_01_exact_causal_vjp_matches_finite_difference(self) -> None:
        m = _tiny_trm(11)
        kr = SafeStagecraftKeyring()
        cases = build_eval_suite(kr, cohort="ut_d2", root_start=ROOT_BANDS["dev"][0] + 77_000, structures=("venetian_clockwork",), widths=(1,), modes=("unique",), n_per_cell=1)
        samp = build_transition_panel(cases, max_samples_per_case=2, seed=7)[0]

        for scope in ("L0_1blk", "V1_1vis", "V0_4vis_global"):
            J_vjp = extract_exact_causal_vjp_jacobian(m, samp, scope)  # [27, 64]
            self.assertEqual(tuple(J_vjp.shape), (27, 64))

            # Compare against central finite difference along a random unit direction v
            g = torch.Generator().manual_seed(99)
            v = torch.randn((64,), generator=g)
            v = v / v.norm()
            eps = 1e-3
            b = collate_transition_samples([samp])
            with torch.no_grad():
                cap = capture_all_visit_states(m, b)
                L = b["input_ids"].shape[1]
                dv = v.view(1, 1, 64).expand(1, L, 64)
                _, lg_p = _scope_forward_and_continuation(m, cap, scope, eps * dv)
                _, lg_m = _scope_forward_and_continuation(m, cap, scope, -eps * dv)
                fd_jvp = (lg_p[0] - lg_m[0]) / (2.0 * eps)
            vjp_dir = J_vjp @ v
            rel_err = float((fd_jvp - vjp_dir).norm().item() / (vjp_dir.norm().item() + 1e-8))
            self.assertLess(rel_err, 5e-3, f"VJP vs central FD mismatch on {scope}: rel_err={rel_err}")

    def test_02_ordinary_adapter_sim_exact_trace_matches_dense(self) -> None:
        m = _tiny_trm(22)
        ad1 = LoRAWeightAdapter(m, rank=4, alpha=8.0, seed=1)
        ad2 = LoRAWeightAdapter(m, rank=4, alpha=8.0, seed=2)
        with torch.no_grad():
            for p in ad1.B.values():
                p.normal_(0.0, 0.1)
            for p in ad2.B.values():
                p.normal_(0.0, 0.1)
        fast = compute_ordinary_adapter_sim(ad1.export_factors(), ad2.export_factors())
        dw1 = ad1.delta_weights()
        dw2 = ad2.delta_weights()
        dot = sum(float((dw1[k].double() * dw2[k].double()).sum().item()) for k in dw1)
        n1 = sum(float((dw1[k].double() ** 2).sum().item()) for k in dw1) ** 0.5
        n2 = sum(float((dw2[k].double() ** 2).sum().item()) for k in dw2) ** 0.5
        dense_cos = dot / (n1 * n2)
        self.assertAlmostEqual(fast["weight_cosine"], dense_cos, places=5)
        self.assertAlmostEqual(fast["norm_a"], n1, places=4)
        self.assertAlmostEqual(fast["norm_b"], n2, places=4)

    def test_03_active_lora_context_leaves_base_weights_bit_identical(self) -> None:
        m = _tiny_trm(33)
        sha_before = hash_model_weights_sha256(m)
        ad = LoRAWeightAdapter(m, rank=4, alpha=8.0, seed=5)
        with torch.no_grad():
            for p in ad.B.values():
                p.normal_(0.0, 0.05)
        kr = SafeStagecraftKeyring()
        cases = build_eval_suite(kr, cohort="ut_d2_ctx", root_start=ROOT_BANDS["dev"][0] + 78_000, structures=("venetian_clockwork",), widths=(1,), modes=("unique",), n_per_cell=1)
        b = collate_transition_samples(build_transition_panel(cases, max_samples_per_case=2, seed=8)[:2])
        with torch.no_grad():
            out_base = m(b["input_ids"], task_ids=b["task_ids"]).final_logits.clone()
            with ActiveLoRAContext(m, ad):
                out_lora = m(b["input_ids"], task_ids=b["task_ids"]).final_logits.clone()
            out_after = m(b["input_ids"], task_ids=b["task_ids"]).final_logits.clone()
        self.assertGreater(float((out_lora - out_base).abs().max().item()), 1e-4)
        self.assertEqual(float((out_after - out_base).abs().max().item()), 0.0)
        self.assertEqual(hash_model_weights_sha256(m), sha_before)

    def test_04_tie_safe_regret_and_spearman_invariants(self) -> None:
        truth = np.array([0.1, 0.2, 0.3, 0.4, 0.5], dtype=np.float64)
        const_pred = np.ones_like(truth)
        reg_const = topk_regret(const_pred, truth, ks=(1, 3))
        self.assertAlmostEqual(reg_const["top1"]["mean_topk_regret"], 0.2, places=5)
        self.assertAlmostEqual(reg_const["top3"]["mean_topk_regret"], 0.1, places=5)
        self.assertAlmostEqual(spearman_rho(truth, truth), 1.0, places=5)
        self.assertAlmostEqual(spearman_rho(-truth, truth), -1.0, places=5)

    def test_05_sealed_confirm_firewall_enforced(self) -> None:
        kr = SafeStagecraftKeyring()
        with self.assertRaises(PermissionError):
            kr.derive_root_key("sealed_confirm", 0)
        self.assertEqual(kr.sealed_confirm_attempts, 1)


if __name__ == "__main__":
    unittest.main()
