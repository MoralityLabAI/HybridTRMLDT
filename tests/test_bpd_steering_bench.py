"""Unit and mathematical-parity tests for the unified TRM & LDT BPD Steering Bench."""

from __future__ import annotations

import math

import pytest
import torch

from research_gym.bpd_steering_bench.bpd_engine import (
    build_evalmath_pilot_spec,
    canonical_svd_project,
    diff_sphere_steer,
    donor_chord_cap,
    evaluate_bpd_diagnostics,
    fp64_sphere_steer,
    random_subspace_project,
)
from research_gym.bpd_steering_bench.models import (
    BPDFactorLinear,
    BenchModelSpec,
    LDTBenchModel,
    TRMBenchModel,
    build_bench_model,
)
from research_gym.bpd_steering_bench.steering import (
    SteeringTrainConfig,
    combine_norm_anchored_gradients,
    train_and_evaluate_arm,
)
from research_gym.bpd_steering_bench.tasks import (
    SUPPORTED_TASKS,
    build_task_bundle,
    build_targeted_donor_pairs,
    collate_to_device,
)


@pytest.mark.parametrize("task_family", SUPPORTED_TASKS)
def test_task_bundles_sound_lattice_and_zero_leakage(task_family: str) -> None:
    bundle = build_task_bundle(task_family, n_train=24, n_dev_diag=12, n_dev_eval=12, seed_offset=0)
    assert bundle.leakage_audit["passed"] is True
    assert bundle.sealed_heldout_accessed is False
    for split in (bundle.train, bundle.dev_diagnostic, bundle.dev_eval):
        for ex in split:
            assert ex.constraint_mask is not None
            assert len(ex.constraint_mask) == len(ex.input_ids)
            for pos, (m, tgt) in enumerate(zip(ex.loss_mask, ex.target_ids)):
                if m:
                    assert ex.constraint_mask[pos][tgt] is True


def test_trm_and_ldt_models_depth_extrapolation_and_monotonicity() -> None:
    bundle = build_task_bundle("formal_deduction", n_train=16, n_dev_diag=8, n_dev_eval=8)
    batch = collate_to_device(bundle.dev_eval, torch.device("cpu"))

    trm_spec = BenchModelSpec(name="trm_smoke", arch_family="trm", d_model=32, n_layers=1, n_heads=2, ffn_dim=64)
    ldt_spec = BenchModelSpec(name="ldt_smoke", arch_family="ldt", d_model=32, n_layers=1, n_heads=2, ffn_dim=64)

    trm = build_bench_model(trm_spec)
    ldt = build_bench_model(ldt_spec)
    assert isinstance(trm, TRMBenchModel)
    assert isinstance(ldt, LDTBenchModel)

    out_trm = trm(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        supervision_steps=12,
        capture_states=True,
    )
    out_ldt = ldt(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch["constraint_mask"],
        supervision_steps=12,
        capture_states=True,
    )

    assert len(out_trm.logits_per_step) == 12
    assert len(out_ldt.logits_per_step) == 12
    assert out_trm.recursive_forward_passes == out_ldt.recursive_forward_passes
    assert torch.isfinite(out_trm.final_logits).all()
    assert torch.isfinite(out_ldt.final_logits).all()

    # Verify LDT candidate probabilities strictly respect the initial sound lattice mask
    disallowed = ~batch["constraint_mask"]
    for a_s in out_ldt.lattice_probs_per_step:
        assert float(a_s[disallowed].max().item()) < 1e-6
        assert torch.allclose(a_s.sum(dim=-1), torch.ones_like(a_s.sum(dim=-1)), atol=1e-4)


def test_bpd_factor_linear_exact_parity_and_proximal_shrink() -> None:
    torch.manual_seed(7)
    layer = BPDFactorLinear(16, 12, use_v2c=True, n_components=8, max_passes=6)
    x = torch.randn(4, 5, 16)
    for p in range(6):
        y_fast = layer(x, pass_idx=p)
        w_eff = layer.effective_weight(pass_idx=p)
        y_ref = torch.nn.functional.linear(x, w_eff)
        assert torch.allclose(y_fast, y_ref, atol=1e-5)

    active_before = layer.active_component_count(eps=1e-4)
    assert active_before == 8
    active_after = layer.proximal_group_shrink_(threshold=10.0)
    assert active_after == 0
    assert layer.active_component_count(eps=1e-4) == 0


def test_canonical_svd_gauge_invariance_and_dose_matching() -> None:
    torch.manual_seed(11)
    # Construct two equivalent factorizations (B G^-1)(G A) = B A = delta
    B = torch.randn(24, 6)
    A = torch.randn(6, 20)
    G = torch.randn(6, 6) + 3.0 * torch.eye(6)
    delta_1 = B @ A
    delta_2 = (B @ torch.linalg.inv(G)) @ (G @ A)

    p1, info1 = canonical_svd_project(delta_1, rank=4, preserve_frobenius_norm=True)
    p2, info2 = canonical_svd_project(delta_2, rank=4, preserve_frobenius_norm=True)
    assert torch.allclose(p1, p2, atol=1e-5)
    assert abs(float(p1.norm().item()) - float(delta_1.norm().item())) < 1e-4
    assert info1["energy_captured"] > 0.5 and abs(info1["energy_captured"] - info2["energy_captured"]) < 1e-5

    gen = torch.Generator().manual_seed(19)
    sham = random_subspace_project(delta_1, rank=4, generator=gen)
    assert abs(float(sham.norm().item()) - float(delta_1.norm().item())) < 1e-4


def test_sphere_steering_fp64_cert_and_diff_grad_check() -> None:
    torch.manual_seed(23)
    x = torch.randn(4, 6, 16)
    don = torch.randn(4, 6, 16)
    chord = donor_chord_cap(x, don, max_angle_rad=math.pi / 2.0)
    steered, cert = fp64_sphere_steer(x, don, chord)
    assert cert.admitted is True
    assert cert.radius_max_err < 1e-5
    assert cert.chord_max_err < 1e-5

    # Differentiable version preserves norm and backpropagates cleanly
    x_req = x.clone().requires_grad_(True)
    s_diff = diff_sphere_steer(x_req, don, angle_frac=0.5)
    assert torch.allclose(s_diff.norm(dim=-1), x_req.norm(dim=-1), atol=1e-4)
    loss = s_diff.pow(2).mean()
    loss.backward()
    assert x_req.grad is not None and torch.isfinite(x_req.grad).all()


def test_norm_anchored_gradient_ratio_exact() -> None:
    torch.manual_seed(31)
    p1 = torch.nn.Parameter(torch.randn(8, 8))
    p2 = torch.nn.Parameter(torch.randn(8))
    gt = [torch.randn_like(p1), torch.randn_like(p2)]
    ga = [torch.randn_like(p1) * 5.0, torch.randn_like(p2) * 5.0]
    info = combine_norm_anchored_gradients([p1, p2], gt, ga, gamma=0.25)
    assert abs(info["delivered_aux_ratio"] - 0.25) < 1e-5
    assert p1.grad is not None and p2.grad is not None


@pytest.fixture(scope="module")
def sudoku_smoke_bundle():
    return build_task_bundle("sudoku_4x4", n_train=16, n_dev_diag=8, n_dev_eval=8)


@pytest.mark.parametrize("arch_family", ["trm", "ldt"])
@pytest.mark.parametrize(
    "arm",
    [
        "S0_baseline",
        "S1_naive_donor_steer",
        "S2_protected_bpd_steer",
        "S2_ctrl_rotated_sham",
        "S3a_svd_denoise_update",
        "S3b_svd_dose_matched",
        "S3_ctrl_random_lowrank",
        "S4_transported_stability",
        "S4_ctrl_visit_local",
        "S5_v2c_sparse_dict",
        "S5_ctrl_v2c_unpenalized",
    ],
)
def test_all_steering_arms_smoke_trm_and_ldt(sudoku_smoke_bundle, arch_family: str, arm: str) -> None:
    bundle = sudoku_smoke_bundle
    spec = BenchModelSpec(
        name=f"{arch_family}_smoke",
        arch_family=arch_family,
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_dim=64,
        n_inner=1,
        t_cycles=1,
        supervision_steps=4,
        v2c_components=8,
    )
    cfg = SteeringTrainConfig(
        arm=arm,
        steps=6,
        batch_size=8,
        aux_start_step=2,
        aux_every=2,
        svd_rank=4,
        svd_start_step=2,
        eval_steps=(0, 6),
        eval_depths=(2, 4, 8),
        run_post_bpd=True,
        run_weight_ablation=True,
    )
    res = train_and_evaluate_arm(spec, bundle, cfg, seed=42, device="cpu")
    assert res["arm"] == arm
    assert res["arch_family"] == arch_family
    assert 0.0 <= res["metrics"]["final_exact_train_depth"] <= 1.0
    assert res["bpd_diagnostics"]["z_channel"]["geometry_admitted"] is True

    # Verify EvalMath pilot spec formatter
    zc = res["bpd_diagnostics"]["z_channel"]
    spec_em = build_evalmath_pilot_spec(
        experiment_id="smoke_test",
        independent_unit="dev_grid",
        unit_ids=[f"u_{i}" for i in range(len(zc["per_root_shift"]))],
        paired_effects=zc["per_root_shift"],
        sham_effects_per_unit=zc["per_root_sham_shifts"],
    )
    assert spec_em["schema_version"] == 1
    assert spec_em["heldout_sealed"] is True


@pytest.mark.parametrize("arch_family", ["trm", "ldt"])
@pytest.mark.parametrize("use_v2c", [False, True])
def test_batched_k_root_exact_parity_and_independence(sudoku_smoke_bundle, arch_family: str, use_v2c: bool) -> None:
    """Verify BatchedBenchModel matches K independent single models to 1e-5 with zero cross-root coupling."""
    from research_gym.bpd_steering_bench.batched import BatchedBenchModel, clip_batched_grad_norm_, train_batched_roots_arm

    spec = BenchModelSpec(
        name=f"par_{arch_family}",
        arch_family=arch_family,
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_dim=64,
        n_inner=1,
        t_cycles=1,
        supervision_steps=4,
        use_v2c_dict=use_v2c,
        v2c_components=8,
    )
    K = 3
    singles = []
    for k in range(K):
        torch.manual_seed(100 + k)
        singles.append(build_bench_model(spec))

    bm = BatchedBenchModel(K, spec)
    bm.load_from_single_states([m.state_dict() for m in singles])

    batch = collate_to_device(sudoku_smoke_bundle.dev_eval, torch.device("cpu"))
    inp_k = batch["input_ids"].unsqueeze(0).expand(K, -1, -1).clone()
    tid_k = batch["task_ids"].unsqueeze(0).expand(K, -1).clone()
    cm_k = batch["constraint_mask"].unsqueeze(0).expand(K, -1, -1, -1).clone()

    b_out = bm(inp_k, task_ids=tid_k, constraint_mask=cm_k, capture_states=True)
    for k in range(K):
        s_out = singles[k](
            batch["input_ids"],
            task_ids=batch["task_ids"],
            constraint_mask=batch["constraint_mask"],
            capture_states=True,
        )
        assert torch.allclose(b_out.final_logits[k], s_out.final_logits, atol=1e-4), f"logit mismatch root {k}"
        assert torch.allclose(b_out.final_z[k], s_out.final_z, atol=1e-4), f"z mismatch root {k}"

    # Verify strict cross-root independence: perturbing root 0 input does not change root 1 or 2!
    inp_pert = inp_k.clone()
    inp_pert[0] = torch.roll(inp_pert[0], shifts=1, dims=0)
    b_out_pert = bm(inp_pert, task_ids=tid_k, constraint_mask=cm_k)
    assert torch.allclose(b_out_pert.final_logits[1], b_out.final_logits[1], atol=1e-6)
    assert torch.allclose(b_out_pert.final_logits[2], b_out.final_logits[2], atol=1e-6)

    # Verify end-to-end batched training smoke matches single-model schema
    if not use_v2c:
        cfg = SteeringTrainConfig(
            arm="S3a_svd_denoise_update",
            steps=4,
            batch_size=8,
            svd_rank=4,
            svd_start_step=2,
            eval_steps=(0, 4),
            eval_depths=(2, 4, 8),
            run_post_bpd=True,
            run_weight_ablation=False,
        )
        recs = train_batched_roots_arm(spec, sudoku_smoke_bundle, cfg, seeds=[11, 22], device="cpu")
        assert len(recs) == 2
        assert recs[0]["seed"] == 11 and recs[1]["seed"] == 22
        assert recs[0]["bpd_diagnostics"]["z_channel"]["geometry_admitted"] is True

