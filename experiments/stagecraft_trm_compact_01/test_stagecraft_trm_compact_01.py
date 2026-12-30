"""Comprehensive unit & integration tests for STAGECRAFT-TRM-COMPACT-01."""

from __future__ import annotations

import hashlib
import os
import sys
import tempfile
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

from research_gym.stagecraft_trm_compact import UPSTREAM_PINS
from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    CompactTRMSpec,
    compact_faithful_trm,
    compute_blc_specialist_profile,
    evaluate_yz_causal_fidelity,
    make_foundry_5m_stagecraft_spec,
)
from research_gym.stagecraft_trm_compact.trainer import (
    StrictCPUResourceGuard,
    atomic_save_checkpoint,
    load_compact_trm_checkpoint,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    ALL_STRUCTURES,
    SEQ_LEN,
    VOCAB_SIZE,
    SafeStagecraftKeyring,
    StagecraftSearchEnv,
    build_eval_suite,
    build_transition_panel,
    evaluate_symbolic_oracle_on_cases,
    generate_verified_trajectory_samples,
    make_stagecraft_puzzle_item,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import (
    holm_bonferroni,
    hypervolume_3d,
    paired_root_bootstrap,
    serialize_model_canonical_zstd19,
    z_norm,
)
from research_gym.trm_foundry.models import ModelSpec, build_model


class TestStagecraftTRMCompact01(unittest.TestCase):
    def test_01_upstream_stagecraft_pin_sha256_and_sealed_firewall(self) -> None:
        eng_path = ROOT / "research_gym" / "stagecraft_trm_compact" / "stagecraft_engine_pinned.py"
        got_sha = hashlib.sha256(eng_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        self.assertEqual(got_sha, UPSTREAM_PINS["gptstoryworld_stagecraft"]["sha256"])

        kr = SafeStagecraftKeyring()
        with self.assertRaises(PermissionError):
            kr.derive_root_key("sealed_confirm", 0)
        with self.assertRaises(PermissionError):
            kr.derive_root_key("sealed_confirm", 0, unseal_attestation={"hmac_signature": "dummy"})
        self.assertEqual(kr.sealed_confirm_attempts, 2)

    def test_02_stagecraft_verified_trajectories_all_widths_topologies_and_repair(self) -> None:
        kr = SafeStagecraftKeyring()
        root_id = 910_000
        for W in (1, 2, 3, 4):
            st = ALL_STRUCTURES[W - 1]
            for mode in ("unique", "multi", "unsat", "repair_ok", "repair_unsat"):
                pub, man, actual_mode = make_stagecraft_puzzle_item(
                    kr, "dev", root_id, structure_id=st, W=W, K=3, mode=mode
                )
                root_id += 1
                self.assertEqual(pub["measured_primal_treewidth"], W)
                samps, info = generate_verified_trajectory_samples(pub, actual_mode, max_steps=340)
                self.assertTrue(info["hard_floor_pass"])
                self.assertGreater(len(samps), 0)
                self.assertEqual(len(samps[0].input_ids), SEQ_LEN)
                # Verify oracle completeness on our env
                res = evaluate_symbolic_oracle_on_cases(
                    build_eval_suite(kr, cohort="unit", root_start=root_id + 1000, structures=(st,), widths=(W,), modes=(mode,), n_per_cell=1, K=3)
                )
                self.assertEqual(res["full_trajectory_correctness"], 1.0)
                root_id += 5

        # Verify locked-past tampering is strictly rejected by StagecraftSearchEnv
        pub, _, _ = make_stagecraft_puzzle_item(kr, "dev", 920_000, structure_id="red_proscenium", W=2, K=3, mode="repair_ok")
        env = StagecraftSearchEnv(pub)
        # Gate 0 is locked past; trying to assign gate 0 must fail immediately
        from research_gym.stagecraft_trm_compact.trajectory_env import encode_action
        ok, reason = env.step(encode_action("ASSIGN", 0, 0))
        self.assertFalse(ok)
        self.assertIn("locked_past", reason)

    def test_03_exact_1x_parity_with_hybridtrmldt_foundry_5m(self) -> None:
        torch.manual_seed(7)
        c_spec = make_foundry_5m_stagecraft_spec()
        c_model = CompactFaithfulTRM(c_spec)
        self.assertGreater(c_model.count_trainable_parameters(), 5_000_000)
        self.assertLess(c_model.count_trainable_parameters(), 5_300_000)

        f_spec = ModelSpec(
            name="foundry_5m_ref",
            arch_family="faithful_trm",
            vocab_size=VOCAB_SIZE,
            max_seq_len=64,
            num_tasks=8,
            d_model=448,
            n_layers=2,
            n_heads=8,
            ffn_dim=1240,
            n_inner=2,
            t_cycles=1,
            supervision_steps=4,
            grad_schedule="full_bptt",
            use_halting_head=True,
        )
        f_model = build_model(f_spec)
        self.assertEqual(c_model.count_trainable_parameters(), f_model.count_trainable_parameters())
        # Copy exact state dict from HybridTRMLDT FaithfulTRM into CompactFaithfulTRM
        c_model.load_state_dict(f_model.state_dict())
        c_model.eval()
        f_model.eval()

        x = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN))
        tids = torch.tensor([0, 5], dtype=torch.long)
        with torch.no_grad():
            o_c = c_model(x, task_ids=tids)
            o_f = f_model(x, task_ids=tids)
        max_diff = float((o_c.final_logits - o_f.final_logits).abs().max().item())
        self.assertLess(max_diff, 1e-5, f"CompactFaithfulTRM diverged from Foundry FaithfulTRM: {max_diff}")

    def test_04_rmsnorm_folded_1x_invariance_and_physical_2x_4x_excision(self) -> None:
        torch.manual_seed(11)
        kr = SafeStagecraftKeyring()
        cases = build_eval_suite(
            kr, cohort="dev_unit", root_start=930_000, structures=("venetian_clockwork",),
            widths=(1, 2), modes=("unique", "unsat"), n_per_cell=1, K=3
        )
        panel = build_transition_panel(cases, max_samples_per_case=8, seed=11)

        # Test exact 1x RMSNorm-folded identity invariance on a compactable 5M-shaped model
        spec = make_foundry_5m_stagecraft_spec()
        m = CompactFaithfulTRM(spec)
        # Perturb RMSNorm weights away from 1.0 to verify exact folding!
        with torch.no_grad():
            for blk in m.net.blocks:
                blk.norm1.weight.uniform_(0.7, 1.3)
                blk.norm2.weight.uniform_(0.7, 1.3)
            m.net.out_norm.weight.uniform_(0.7, 1.3)
        prof = compute_blc_specialist_profile(m, panel, batch_size=8, max_samples=16)

        m_1x, meta_1x = compact_faithful_trm(m, prof, target_ratio=1.0, method="blc_specialist")
        self.assertAlmostEqual(meta_1x["actual_z_param"], 1.0, places=4)
        x = torch.randint(0, VOCAB_SIZE, (2, SEQ_LEN))
        tids = torch.tensor([0, 1], dtype=torch.long)
        m.eval()
        m_1x.eval()
        with torch.no_grad():
            d1 = float((m(x, task_ids=tids).final_logits - m_1x(x, task_ids=tids).final_logits).abs().max().item())
        self.assertLess(d1, 1e-4, f"1x RMSNorm-folded compaction failed invariance: {d1}")

        # Physical weight excision at 2x and 4x (actual tensor shapes shrink!)
        m_2x, meta_2x = compact_faithful_trm(m, prof, target_ratio=2.0, method="blc_specialist")
        m_4x, meta_4x = compact_faithful_trm(m, prof, target_ratio=4.0, method="blc_specialist")
        self.assertAlmostEqual(meta_2x["actual_z_param"], 2.0, delta=0.05)
        self.assertAlmostEqual(meta_4x["actual_z_param"], 4.0, delta=0.05)
        self.assertEqual(m_2x.spec.d_model, 320)
        self.assertEqual(m_4x.spec.d_model, 224)
        self.assertEqual(sum(m_2x.spec.n_heads_per_layer), 12)
        self.assertEqual(sum(m_4x.spec.n_heads_per_layer), 8)
        self.assertEqual(m_4x.net.blocks[0].attn.qkv.weight.shape[1], 224)
        self.assertEqual(m_4x.net.blocks[0].mlp.w_gate.weight.shape[0], m_4x.spec.ffn_dims_per_layer[0])

        # Verify causal fidelity & MDL & atomic checkpoint roundtrip
        cf = evaluate_yz_causal_fidelity(m_4x, panel, n_pairs=8, seed=11)
        self.assertIn("causal_fidelity", cf)
        mdl = serialize_model_canonical_zstd19(m_4x, m_4x.spec.to_dict())
        self.assertGreater(mdl["raw_bytes"], mdl["mdl_zstd19_bytes"])

        guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=4)
        snap = guard.check(m_4x)
        self.assertEqual(snap["gpu_vram_mib"], 0)
        self.assertLess(snap["peak_rss_gib"], 5.0)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test_ckpt.pt"
            rec = atomic_save_checkpoint(p, model=m_4x, optimizer=None, step=7, stage_name="unit", meta={"ok": True}, include_optimizer=False)
            m_re, ck = load_compact_trm_checkpoint(p)
            self.assertEqual(ck["step"], 7)
            self.assertEqual(m_re.count_trainable_parameters(), m_4x.count_trainable_parameters())
            self.assertEqual(len(rec["sha256"]), 64)

    def test_05_zaxis_frontier_and_stats(self) -> None:
        self.assertAlmostEqual(z_norm(1.0), 0.0)
        self.assertAlmostEqual(z_norm(2.0), 0.25)
        self.assertAlmostEqual(z_norm(4.0), 0.50)
        self.assertAlmostEqual(z_norm(16.0), 1.0)
        hv1 = hypervolume_3d([(0.8, 0.7, 0.5)])
        hv2 = hypervolume_3d([(0.8, 0.7, 0.5), (0.6, 0.9, 0.75)])
        self.assertGreater(hv2, hv1)
        b = paired_root_bootstrap([1.0] * 20, [0.0] * 20, n_boot=500, seed=1)
        self.assertEqual(b["delta"], 1.0)
        self.assertEqual(holm_bonferroni([0.01, 0.04]), [0.02, 0.04])


if __name__ == "__main__":
    unittest.main()
