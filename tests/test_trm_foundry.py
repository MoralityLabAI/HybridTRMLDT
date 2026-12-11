"""Comprehensive unit and integration tests for research_gym.trm_foundry."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from research_gym.trm_foundry.bpd_analysis import (
    analyze_activation_pca,
    analyze_gradient_covariance,
    analyze_injection_sensitivity,
    build_evalmath_preflight_spec,
    fp64_sphere_steer,
    run_weight_svd_ablation,
    run_yz_causal_patching,
)
from research_gym.trm_foundry.checkpoint import default_checkpoint_steps, hash_state_dict
from research_gym.trm_foundry.curation import CURATION_POLICIES, build_curated_dataset
from research_gym.trm_foundry.datasets import (
    TASK_FAMILIES,
    audit_split_leakage,
    collate_examples,
    generate_dataset,
    verify_prediction,
)
from research_gym.trm_foundry.datagoblin_export import export_datagoblin_bundle
from research_gym.trm_foundry.engine import evaluate_model, train_foundry_model
from research_gym.trm_foundry.influence import analyze_step_influence
from research_gym.trm_foundry.models import build_model
from research_gym.trm_foundry.registry import TrainingRecipe, audit_parameter_counts, get_model_spec
from research_gym.trm_foundry.scheduler import ResourcePolicy, assert_cpu_only, configure_cpu_threads
from research_gym.trm_foundry.traces import build_2d_learning_atlas, collect_reasoning_traces


def test_parameter_budgets_and_architecture_families():
    configure_cpu_threads(2)
    rows = {r["name"]: r for r in audit_parameter_counts()}
    for name, budget in (
        ("foundry_5m", 5_000_000),
        ("foundry_7m", 7_000_000),
        ("foundry_12m", 12_000_000),
        ("foundry_20m", 20_000_000),
    ):
        actual = rows[name]["actual_trainable_params"]
        assert abs(actual - budget) / budget < 0.03, f"{name}: {actual} too far from {budget}"
        assert rows[name]["arch_family"] == "faithful_trm"

    assert rows["eng_small_ldt"]["arch_family"] == "ldt_hybrid"
    assert rows["eng_small_tied"]["arch_family"] == "tied_transformer"
    assert rows["eng_small_gru"]["arch_family"] == "gru_recurrent"


def test_all_seven_verified_task_families_and_zero_leakage():
    for fam in TASK_FAMILIES:
        n = 4 if fam == "sudoku_9x9" else 8
        tr = generate_dataset(fam, "train", n)
        dv = generate_dataset(fam, "dev_eval", n)
        sh = generate_dataset(fam, "heldout_sealed", n)
        assert len(tr) == n and len(dv) == n and len(sh) == n
        for ex in tr + dv + sh:
            assert ex.verifier_passed, f"Unverified example in {fam}: {ex.example_id}"
            ver = verify_prediction(ex, ex.target_ids)
            assert ver["solved"], f"Verifier rejected ground-truth target for {fam}"
            assert len(ex.intermediate_targets) >= 2
        audit = audit_split_leakage({"train": tr, "dev_eval": dv, "heldout_sealed": sh})
        assert audit["passed"], f"Leakage detected for {fam}: {audit}"


def test_all_curation_policies_and_controls():
    tr = generate_dataset("pointer_chasing", "train", 40)
    acq = generate_dataset("pointer_chasing", "acquisition_pool", 24)
    dev = generate_dataset("pointer_chasing", "dev_eval", 16)
    protected = {"dev_eval": dev}

    c1 = build_curated_dataset("C1_curriculum_easy_to_hard", tr, budget_size=32, seed=7, protected_splits=protected)
    c1_ctrl = build_curated_dataset("C1_ctrl_shuffled", tr, budget_size=32, seed=7, protected_splits=protected)
    # Identical multiset for C1 and its shuffled control
    assert sorted(ex.example_id for ex in c1.examples) == sorted(ex.example_id for ex in c1_ctrl.examples)
    assert [ex.difficulty for ex in c1.examples] == sorted(ex.difficulty for ex in c1.examples)

    for pol in CURATION_POLICIES:
        ds = build_curated_dataset(
            pol,
            tr,
            budget_size=24,
            seed=11,
            acquisition_pool=acq if pol == "C9_adaptive_student" else None,
            protected_splits=protected,
        )
        m = ds.manifest()
        assert m["total_examples"] == 24
        assert len(m["dataset_sha256"]) == 64

    # Verify C9 refuses dev/sealed acquisition pools
    with pytest.raises(RuntimeError):
        build_curated_dataset("C9_adaptive_student", tr, budget_size=16, seed=1, acquisition_pool=dev)


def test_all_architectures_forward_and_grad_schedules():
    exs = generate_dataset("sudoku_4x4", "train", 4)
    batch = collate_examples(exs)
    for m_name in ("eng_micro", "eng_small_ldt", "eng_small_tied", "eng_small_gru"):
        for sched in ("trm_1step_grad", "full_bptt"):
            spec = get_model_spec(m_name, grad_schedule=sched, supervision_steps=2, t_cycles=2, n_inner=2)
            model = build_model(spec)
            assert_cpu_only(model)
            out = model(
                batch["input_ids"],
                task_ids=batch["task_ids"],
                attn_mask=batch["attn_mask"],
                constraint_mask=batch.get("constraint_mask"),
                record_trace=True,
                capture_states=True,
            )
            assert len(out.logits_per_step) == 2
            assert out.final_logits.shape[:2] == batch["input_ids"].shape
            assert len(out.traces) >= 2


def test_end_to_end_training_atlas_bpd_influence_and_export(tmp_path: Path):
    configure_cpu_threads(2)
    tr = generate_dataset("sudoku_4x4", "train", 32)
    diag = generate_dataset("sudoku_4x4", "dev_diagnostic", 8)
    dev = generate_dataset("sudoku_4x4", "dev_eval", 12)
    ds = build_curated_dataset("C6_intermediate_exact", tr, seed=42)
    spec = get_model_spec("eng_micro", supervision_steps=2, t_cycles=2, n_inner=2)
    rec = TrainingRecipe(name="test_rec", microbatch_size=8, supervision_steps=2, t_cycles=2, n_inner=2, ema_decay=0.9)

    res = train_foundry_model(
        run_id="unit_test_run",
        model_spec=spec,
        recipe=rec,
        train_dataset=ds,
        dev_eval_examples=dev,
        total_steps=6,
        init_seed=42,
        checkpoint_storage_dir=tmp_path / "ckpts",
        checkpoint_manifest_path=tmp_path / "manifests" / "ckpt.json",
        checkpoint_steps=[0, 1, 6],
        diagnostic_panel=diag,
        activation_storage_dir=tmp_path / "acts",
        influence_capture_steps={3},
        influence_storage_dir=tmp_path / "inf",
        eval_depths=(1, 2, 2),
        resource_policy=ResourcePolicy(min_os_free_ram_gib=0.5),
    )
    assert res.status == "ok"
    assert res.steps_completed == 6
    assert 0.0 <= res.final_dev_metrics["exact_acc"] <= 1.0
    assert 0.0 <= res.final_dev_metrics["cell_acc"] <= 1.0
    assert res.learning_atlas is not None
    assert len(res.learning_atlas["checkpoint_steps"]) == 3
    assert (tmp_path / "manifests" / "ckpt.json").exists()
    assert len(res.influence_captures) == 1

    # FDN-06 spherical geometry certificate check
    x = torch.randn(4, 16, 64)
    y = torch.randn(4, 16, 64)
    chord = torch.full((4, 16, 1), 1.5)
    steered, cert = fp64_sphere_steer(x, y, chord)
    assert cert.admitted and cert.radius_max_err < 1e-4

    # BPD suite check
    gcov = analyze_gradient_covariance(res.model, tr[:16], rec, n_batches=2, batch_size=4)
    assert gcov["n_batches"] == 2
    pca_sum, pca_bases = analyze_activation_pca(res.model, dev[:8])
    assert "final_y" in pca_sum and "final_z" in pca_sum
    inj = analyze_injection_sensitivity(res.model, dev[:8], pca_bases)
    assert inj["y_pca_top1"]["geometry_admitted"]
    donors = dev[1:] + dev[:1]
    patch = run_yz_causal_patching(res.model, dev, donors, sham_seeds=(11, 23))
    assert patch["arms"]["patch_yz_both"]["geometry_all_admitted"]
    wab = run_weight_svd_ablation(res.model, dev[:8], ranks=(4,))
    assert "r4_top_svd" in wab["ablations"]

    # Step influence & counterfactual replay check
    cap_path = Path(res.influence_captures[0]["capture_path"])
    inf = analyze_step_influence(cap_path, diag, {"alt_a": tr[:8], "alt_b": tr[8:16]}, tinylora_ranks=(1, 2), random_seeds=(7,))
    assert "rank_2" in inf["tinylora"]
    assert "alt_a" in inf["counterfactual_replays"]

    # EvalMath preflight spec + DataGoblin export
    pf = build_evalmath_preflight_spec(
        experiment_id="unit_test_pf",
        independent_unit="sudoku_grid",
        root_ids=patch["raw_per_root"]["root_ids"],
        paired_effects=patch["raw_per_root"]["patch_yz_margin"],
        sham_effects_per_root=[[patch["raw_per_root"]["sham_yz_margins"][0][i]] for i in range(len(dev))],
    )
    assert pf["schema_version"] == 1 and len(pf["pilot"]) == len(dev)

    dg = export_datagoblin_bundle(
        out_dir=tmp_path / "dg",
        experiment_id="UNIT-TEST",
        curation_summary={"arms": [{"arm": "C0_uniform", "mean_exact_acc": 0.5, "beats_c0": False}]},
        recipe_rows=[res.summary_dict()],
        influence_reports=[inf],
        bpd_summary={"series": []},
        evalmath_receipts={},
    )
    assert dg["row_count"] >= 1
    assert (tmp_path / "dg" / "datagoblin_training_episodes.jsonl").exists()
