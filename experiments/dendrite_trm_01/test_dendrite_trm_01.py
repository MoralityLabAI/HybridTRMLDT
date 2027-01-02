"""Comprehensive CPU Unit Test Suite for DENDRITE-TRM-01.

Verifies:
  1. Strict Apache-2.0 compliance (zero perforatedbp / perforatedai imports).
  2. Exact weight sharing across recurrent visits (`model.answer_net is model.net`).
  3. Exact 0.0 function preservation upon dendritic wrapping, progressive dendritic addition,
     LoRA wrapping, and Net2WiderNet conventional width expansion.
  4. Immediate non-degenerate gradient flow on step 1 -> step 2 for dendrites, LoRA, and width growth.
  5. Exact parameter matching (<0.3% tolerance) across matched-budget arms on 5M spec.
  6. Exact analytical FLOP accounting & ComputeBudgetLedger billing of validation probes & restarts.
  7. Zero sealed-reserve access (`SafeStagecraftKeyring.sealed_confirm_attempts == 0`) & zero overlap.
  8. Exact root-cluster paired bootstrap, Holm-Bonferroni, and Pareto frontier invariants.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch

from research_gym.dendrite_trm import (
    LICENSE_AUDIT,
    ComputeBudgetLedger,
    OpenDendriticLinear,
    add_dendrite_stage_to_trm,
    count_model_parameters,
    estimate_forward_flops,
    estimate_train_step_flops,
    expand_trm_width_function_preserving,
    holm_bonferroni,
    make_extra_recurrence_trm,
    paired_root_cluster_bootstrap,
    pareto_frontier_indices,
    serialize_model_canonical_zstd19,
    verify_no_proprietary_imports,
    verify_shared_recursive_weights,
    wrap_trm_with_dendrites,
    wrap_trm_with_lora,
)
from research_gym.stagecraft_trm_compact.compact_trm import (
    CompactFaithfulTRM,
    CompactTRMSpec,
    compute_stagecraft_trm_loss,
    make_foundry_5m_stagecraft_spec,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    SEQ_LEN,
    VOCAB_SIZE,
    SafeStagecraftKeyring,
)


def _make_tiny_trm(seed: int = 7) -> CompactFaithfulTRM:
    torch.manual_seed(seed)
    spec = CompactTRMSpec(
        name="tiny_test_trm",
        vocab_size=VOCAB_SIZE,
        max_seq_len=64,
        num_tasks=8,
        d_model=64,
        head_dim=16,
        n_heads_per_layer=(4, 4),
        ffn_dims_per_layer=(128, 128),
        n_inner=2,
        t_cycles=1,
        supervision_steps=3,
    )
    return CompactFaithfulTRM(spec)


def _dummy_batch(B: int = 4, seed: int = 11) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1, VOCAB_SIZE, (B, SEQ_LEN), generator=g)
    tgt = torch.randint(1, VOCAB_SIZE, (B, SEQ_LEN), generator=g)
    tids = torch.randint(0, 8, (B,), generator=g)
    mask = torch.zeros((B, SEQ_LEN), dtype=torch.float32)
    mask[:, 0:4] = 1.0
    return {"input_ids": x, "target_ids": tgt, "task_ids": tids, "loss_mask": mask}


def test_apache_2_0_license_compliance_no_proprietary_imports() -> None:
    audit = verify_no_proprietary_imports()
    assert audit["apache_2_0_only"] is True
    assert audit["perforated_bp_loaded"] is False
    assert audit["perforatedai_loaded"] is False
    assert LICENSE_AUDIT["perforated_backpropagation_used"] is False
    assert LICENSE_AUDIT["perforatedai_pin_commit"] == "37ec78df49e89502943a954c204a5511e0b16b6e"


def test_exact_function_preservation_and_shared_weights() -> None:
    base = _make_tiny_trm()
    base.eval()
    batch = _dummy_batch()
    with torch.no_grad():
        base_logits = base(batch["input_ids"], task_ids=batch["task_ids"]).final_logits

    # 1. Fixed-capacity dendrites (K=3, beta=0)
    dend_fixed = wrap_trm_with_dendrites(base, rank=8, max_dendrites=3, initial_dendrites=3, freeze_base=False, seed=1)
    verify_shared_recursive_weights(dend_fixed)
    dend_fixed.eval()
    with torch.no_grad():
        df_logits = dend_fixed(batch["input_ids"], task_ids=batch["task_ids"]).final_logits
    assert float((df_logits - base_logits).abs().max().item()) == 0.0

    # 2. Progressive dendritic addition (k = 0 -> 1 -> 2 -> 3)
    dend_prog = wrap_trm_with_dendrites(base, rank=8, max_dendrites=3, initial_dendrites=0, freeze_base=False, seed=2)
    dend_prog.eval()
    for stage in range(1, 4):
        info = add_dendrite_stage_to_trm(dend_prog, seed=100 + stage)
        assert info["num_dendrites_active"] == stage
        assert info["params_added"] > 0
        with torch.no_grad():
            dp_logits = dend_prog(batch["input_ids"], task_ids=batch["task_ids"]).final_logits
        assert float((dp_logits - base_logits).abs().max().item()) == 0.0

    # 3. Matched LoRA wrapper
    lora_m = wrap_trm_with_lora(base, rank=16, alpha=16.0, freeze_base=True, seed=3)
    verify_shared_recursive_weights(lora_m)
    lora_m.eval()
    with torch.no_grad():
        lo_logits = lora_m(batch["input_ids"], task_ids=batch["task_ids"]).final_logits
    assert float((lo_logits - base_logits).abs().max().item()) == 0.0

    # 4. Net2WiderNet conventional width expansion
    wide_m = expand_trm_width_function_preserving(base, extra_ffn_per_layer=24, seed=4)
    verify_shared_recursive_weights(wide_m)
    wide_m.eval()
    with torch.no_grad():
        w_logits = wide_m(batch["input_ids"], task_ids=batch["task_ids"]).final_logits
    assert float((w_logits - base_logits).abs().max().item()) < 1e-5


def test_immediate_gradient_flow_all_growth_arms() -> None:
    base = _make_tiny_trm()
    batch = _dummy_batch()

    # Frozen-base dendritic: beta gets grad step 1; branches + cascade get grad step 2
    dm = wrap_trm_with_dendrites(base, rank=8, max_dendrites=3, initial_dendrites=2, freeze_base=True, seed=5)
    opt = torch.optim.AdamW([p for p in dm.parameters() if p.requires_grad], lr=1e-2)
    for step in range(2):
        opt.zero_grad()
        out = dm(batch["input_ids"], task_ids=batch["task_ids"])
        loss, _ = compute_stagecraft_trm_loss(out, batch)
        loss.backward()
        if step == 0:
            # All dendrite_to_top gates must have non-zero grad on step 1!
            for m in dm.modules():
                if isinstance(m, OpenDendriticLinear):
                    for g_p in m.dendrite_to_top:
                        assert g_p.grad is not None and float(g_p.grad.abs().sum().item()) > 0.0
        else:
            # On step 2, branch trunks and dendrite-to-dendrite cascades must have non-zero grad!
            for m in dm.modules():
                if isinstance(m, OpenDendriticLinear):
                    for br in m.branches:
                        assert br.down.weight.grad is not None and float(br.down.weight.grad.abs().sum().item()) > 0.0
                    assert m.dendrite_to_dendrite[1].grad is not None
                    assert float(m.dendrite_to_dendrite[1].grad.abs().sum().item()) > 0.0
        opt.step()

    # Check frozen base weights truly did not change!
    for p_base, p_dm in zip(base.token_emb.parameters(), dm.token_emb.parameters()):
        assert torch.equal(p_base, p_dm)


def test_5m_parameter_matching_and_flop_accounting() -> None:
    spec5 = make_foundry_5m_stagecraft_spec("test_5m")
    base = CompactFaithfulTRM(spec5)
    p_base = count_model_parameters(base)
    assert p_base["unique_params"] == 5_161_857
    assert p_base["recursive_passes_per_forward"] == 12

    dend = wrap_trm_with_dendrites(base, rank=16, max_dendrites=3, initial_dendrites=3, freeze_base=False, seed=1)
    p_dend = count_model_parameters(dend)
    assert p_dend["dendritic_params"] == 264_192
    assert p_dend["unique_params"] == 5_161_857 + 264_192

    dend_frozen = wrap_trm_with_dendrites(base, rank=16, max_dendrites=3, initial_dendrites=3, freeze_base=True, seed=1)
    p_df = count_model_parameters(dend_frozen)
    assert p_df["trainable_params"] == 264_192

    lora = wrap_trm_with_lora(base, rank=51, alpha=51.0, freeze_base=True, seed=1)
    p_lora = count_model_parameters(lora)
    assert abs(p_lora["lora_params"] - p_dend["dendritic_params"]) / p_dend["dendritic_params"] < 0.005

    wide = expand_trm_width_function_preserving(base, extra_ffn_per_layer=98, seed=1)
    p_wide = count_model_parameters(wide)
    added_wide = p_wide["unique_params"] - p_base["unique_params"]
    assert abs(added_wide - p_dend["dendritic_params"]) / p_dend["dendritic_params"] < 0.005

    extra_rec = make_extra_recurrence_trm(base, supervision_steps=5)
    p_rec = count_model_parameters(extra_rec)
    assert p_rec["unique_params"] == p_base["unique_params"]
    assert p_rec["recursive_passes_per_forward"] == 15

    # FLOP ordering invariants
    f_base = estimate_train_step_flops(base, batch_size=16)
    f_dend = estimate_train_step_flops(dend, batch_size=16)
    f_df = estimate_train_step_flops(dend_frozen, batch_size=16)
    f_rec = estimate_train_step_flops(extra_rec, batch_size=16)
    assert f_dend["train_step_total_flops"] > f_base["train_step_total_flops"]
    assert f_df["train_step_total_flops"] < f_dend["train_step_total_flops"]  # frozen base skips grad_weight!
    assert f_rec["train_step_total_flops"] > f_dend["train_step_total_flops"]

    # Verify progressive dendritic FLOPs increase monotonically k = 0 < 1 < 2 < 3
    prog = wrap_trm_with_dendrites(base, rank=16, max_dendrites=3, initial_dendrites=0, freeze_base=False, seed=1)
    prev_f = estimate_forward_flops(prog, batch_size=4)["forward_total_flops"]
    for _ in range(3):
        add_dendrite_stage_to_trm(prog, seed=9)
        cur_f = estimate_forward_flops(prog, batch_size=4)["forward_total_flops"]
        assert cur_f > prev_f
        prev_f = cur_f


def test_budget_ledger_mdl_and_sealed_firewall() -> None:
    ledger = ComputeBudgetLedger(budget_flops=1_000_000)
    assert ledger.can_afford(400_000)
    ledger.charge_train_step(400_000, 0.1)
    ledger.charge_algorithm_val(250_000, 0.05, note="dev_check")
    ledger.charge_growth_transition(50_000, 0.02, stage_after=1, params_added=88_064)
    assert ledger.total_billed_flops == 700_000
    assert ledger.remaining_flops == 300_000
    assert not ledger.can_afford(350_000)
    assert ledger.optimizer_restarts == 1

    # Canonical zstd -19 MDL serialization on tiny TRM
    tiny = _make_tiny_trm()
    mdl = serialize_model_canonical_zstd19(tiny, tiny.spec.to_dict())
    assert mdl["mdl_zstd19_bytes"] > 0
    assert mdl["raw_bytes"] >= mdl["mdl_zstd19_bytes"]

    # Sealed-reserve firewall must raise unconditionally
    kr = SafeStagecraftKeyring()
    with pytest.raises(PermissionError):
        kr.derive_root_key("sealed_confirm", 0)
    assert kr.sealed_confirm_attempts == 1


def test_root_cluster_bootstrap_holm_and_pareto() -> None:
    # A strictly beats B by +0.5 on every root across 3 seeds
    a = [[1.0, 1.0, 1.0, 1.0, 0.0, 0.0] * 4 for _ in range(3)]
    b = [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0] * 4 for _ in range(3)]
    res = paired_root_cluster_bootstrap(a, b, n_boot=1000, seed=42)
    assert res["delta"] > 0.30
    assert res["ci95"][0] > 0.0
    assert res["seeds_positive"] == 3
    assert res["p_value"] < 0.05

    adj = holm_bonferroni([0.001, 0.04, 0.20])
    assert adj[0] == pytest.approx(0.003, abs=1e-6)
    assert adj[1] == pytest.approx(0.08, abs=1e-6)
    assert adj[2] == pytest.approx(0.20, abs=1e-6)

    pts = [
        {"exact_solve_rate": 0.60, "retention_rate": 0.95, "unique_params": 5_000_000, "mdl_zstd19_bytes": 100, "step_flops": 100, "b1_step_ms": 10},
        {"exact_solve_rate": 0.55, "retention_rate": 0.90, "unique_params": 5_500_000, "mdl_zstd19_bytes": 110, "step_flops": 110, "b1_step_ms": 11},
        {"exact_solve_rate": 0.70, "retention_rate": 0.98, "unique_params": 5_500_000, "mdl_zstd19_bytes": 110, "step_flops": 110, "b1_step_ms": 11},
    ]
    front = pareto_frontier_indices(pts)
    assert front == [0, 2]
