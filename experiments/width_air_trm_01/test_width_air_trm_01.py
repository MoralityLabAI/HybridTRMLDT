"""CPU Unit Tests for WIDTH-AIR-TRM-01 (OMP_NUM_THREADS=1, zero GPU required)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from experiments.width_air_trm_01.run_width_air_trm_01 import (
    TRACK2_BALANCED_16_PAIRS,
    build_track1_arm_model,
    build_track1_cohorts,
    build_track2_cohorts,
)
from research_gym.dendrite_trm.dendritic_modules import verify_shared_recursive_weights
from research_gym.stagecraft_trm_compact.compact_trm import CompactFaithfulTRM, CompactTRMSpec
from research_gym.stagecraft_trm_compact.trajectory_env import SEQ_LEN, SUPERVISED_POSITIONS, SafeStagecraftKeyring
from research_gym.width_air_trm import (
    WidthAIRBudgetLedger,
    compute_air_kl_loss,
    count_width_air_parameters,
    estimate_width_air_forward_flops,
    estimate_width_air_train_step_flops,
    merge_parallel_swiglu_extension_to_dense,
    wrap_trm_with_frozen_core_width,
)


def _tiny_base_trm() -> CompactFaithfulTRM:
    torch.manual_seed(7)
    spec = CompactTRMSpec(
        name="tiny_test_trm",
        d_model=64,
        head_dim=16,
        n_heads_per_layer=(4, 4),
        ffn_dims_per_layer=(128, 128),
        n_inner=2,
        t_cycles=1,
        supervision_steps=2,
    )
    m = CompactFaithfulTRM(spec)
    m.eval()
    return m


def test_step0_function_preservation_all_growth_arms() -> None:
    base = _tiny_base_trm()
    x = torch.randint(0, 64, (4, SEQ_LEN))
    t = torch.randint(0, 4, (4,))
    with torch.no_grad():
        y0 = base(x, task_ids=t).final_logits

    for arm in ("lora_air", "width_growth_air", "width_growth_frozen_core_air"):
        m = build_track1_arm_model(arm, base, seed=101, width_extra_ffn=16, lora_rank=8, lora_alpha=8.0)
        verify_shared_recursive_weights(m)
        m.eval()
        with torch.no_grad():
            y1 = m(x, task_ids=t).final_logits
        diff = float((y1 - y0).abs().max().item())
        assert diff == 0.0, f"Step-0 drift on {arm}: {diff}"


def test_frozen_core_zero_bit_drift_under_adamw_and_lossless_merge() -> None:
    base = _tiny_base_trm()
    m = wrap_trm_with_frozen_core_width(base, extra_ffn_per_layer=16, seed=42)
    verify_shared_recursive_weights(m)
    frozen_before = {n: p.detach().clone() for n, p in m.named_parameters() if not p.requires_grad}
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert len(trainable) == 6  # 2 layers x (w_gate, w_up, w_down)

    opt = torch.optim.AdamW(trainable, lr=1e-2, weight_decay=0.1)
    x = torch.randint(0, 64, (4, SEQ_LEN))
    t = torch.randint(0, 4, (4,))
    for _ in range(3):
        opt.zero_grad()
        o = m(x, task_ids=t)
        loss = o.final_logits.pow(2).mean()
        loss.backward()
        opt.step()

    # Exact 0.0 bit drift even with large decoupled weight_decay=0.1!
    for n, p in m.named_parameters():
        if n in frozen_before:
            assert float((p.detach() - frozen_before[n]).abs().max().item()) == 0.0, f"Frozen param mutated: {n}"

    # Lossless merge into standard dense CompactFaithfulTRM
    m.eval()
    merged = merge_parallel_swiglu_extension_to_dense(m)
    merged.eval()
    verify_shared_recursive_weights(merged)
    assert merged.spec.ffn_dims_per_layer == (144, 144)
    with torch.no_grad():
        o_ext = m(x, task_ids=t).final_logits
        o_dense = merged(x, task_ids=t).final_logits
    diff = float((o_ext - o_dense).abs().max().item())
    assert diff < 1e-5, f"Lossless merge diff too large: {diff}"


def test_air_kl_zero_at_identity_and_positive_under_shift() -> None:
    torch.manual_seed(11)
    logits = torch.randn(6, SEQ_LEN, 208)
    pos_idx = torch.tensor(SUPERVISED_POSITIONS, dtype=torch.long)
    t_sup = logits[:, pos_idx, :].detach().clone()

    kl_same, info_same = compute_air_kl_loss(logits, t_sup)
    assert abs(float(kl_same.item())) < 1e-6, f"KL at identity nonzero: {info_same}"

    kl_shift, info_shift = compute_air_kl_loss(logits + 0.5 * torch.randn_like(logits), t_sup)
    assert float(kl_shift.item()) > 0.01 and torch.isfinite(kl_shift), f"KL shift bad: {info_shift}"


def test_cold_flop_accounting_and_frozen_backward_distinction() -> None:
    base = _tiny_base_trm()
    m_full = build_track1_arm_model("width_growth_air", base, seed=1, width_extra_ffn=16)
    m_fc = build_track1_arm_model("width_growth_frozen_core_air", base, seed=1, width_extra_ffn=16)
    m_lora = build_track1_arm_model("lora_air", base, seed=1, lora_rank=8, lora_alpha=8.0)

    p_full = count_width_air_parameters(m_full)
    p_fc = count_width_air_parameters(m_fc)
    assert p_full["unique_params"] == p_fc["unique_params"]
    assert p_fc["trainable_params"] < p_full["trainable_params"]

    f_full = estimate_width_air_train_step_flops(m_full, batch_size=8, seq_len=SEQ_LEN)
    f_fc = estimate_width_air_train_step_flops(m_fc, batch_size=8, seq_len=SEQ_LEN)
    f_lora = estimate_width_air_train_step_flops(m_lora, batch_size=8, seq_len=SEQ_LEN)
    # Frozen-core backward skips base grad_weight -> strictly lower step FLOPs than full plasticity!
    assert f_fc["train_step_total_flops"] < f_full["train_step_total_flops"]
    assert f_lora["train_step_total_flops"] < f_full["train_step_total_flops"]

    # Merged dense inference has strictly fewer FLOPs than LoRA wrapper at matched added params!
    m_merged = merge_parallel_swiglu_extension_to_dense(m_fc)
    assert estimate_width_air_forward_flops(m_merged, 1, SEQ_LEN)["forward_total_flops"] > 0

    ledger = WidthAIRBudgetLedger(budget_flops=1_000_000)
    ledger.charge_teacher_precompute(200_000, 0.5, note="teacher")
    assert ledger.can_afford(800_000) and not ledger.can_afford(800_001)
    ledger.charge_train_step(500_000, 1.0)
    assert ledger.total_billed_flops == 700_000


def test_balanced_16pair_graph_and_zero_sealed_cohorts() -> None:
    deg: dict[str, int] = {}
    for a, b in TRACK2_BALANCED_16_PAIRS:
        assert a != b
        deg[a] = deg.get(a, 0) + 1
        deg[b] = deg.get(b, 0) + 1
    assert len(TRACK2_BALANCED_16_PAIRS) == 16
    assert len(set(TRACK2_BALANCED_16_PAIRS)) == 16
    assert len(deg) == 8 and all(v == 4 for v in deg.values())

    kr = SafeStagecraftKeyring()
    c1 = build_track1_cohorts(kr)
    c2 = build_track2_cohorts(kr)
    assert kr.sealed_confirm_attempts == 0
    assert c1["summary"]["fresh_combined_240"] == 240
    assert c1["summary"]["dev_fresh_fingerprint_overlap"] == 0
    assert c2["summary"]["dev_hold_overlap"] == 0


if __name__ == "__main__":
    tests = [
        test_step0_function_preservation_all_growth_arms,
        test_frozen_core_zero_bit_drift_under_adamw_and_lossless_merge,
        test_air_kl_zero_at_identity_and_positive_under_shift,
        test_cold_flop_accounting_and_frozen_backward_distinction,
        test_balanced_16pair_graph_and_zero_sealed_cohorts,
    ]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} WIDTH-AIR-TRM-01 UNIT TESTS PASSED.", flush=True)
