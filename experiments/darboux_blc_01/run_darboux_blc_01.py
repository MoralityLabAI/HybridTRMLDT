"""DARBOUX-BLC-01 End-to-End CPU Experiment Runner.

Tests Darboux-style intertwining (D J1 ≈ J2 D) vs matched-rank PCA, CCA, ordinary LoRA,
pure spectral Darboux, random orthogonal sham, and rejected D=0 across four regimes:
  Regime A: Exact controlled noninvertible synthetic witness (dark-mode mirage + 3-step OOD)
  Regime B: Real frozen 5M Stagecraft TRM cross-visit transfer (V0->V1, V1->V2, and zero-shot
            transitive composition D_21 @ D_10 vs direct D_20) on 64 fresh unseen counterfactuals
  Regime C: Real cross-model noninvertible rectangular transfer from frozen 5M TRM (d=448) into:
            - Independently trained scratch_2x (d=320, independent random init!)
            - Compacted mag_uniform_2x (d=320)
            - 4x compacted mag_uniform_4x (d=224)
  Regime D: Zero-shot recurrent-transformer adapter composition (Delta_2 = D Delta_1 D^+) across
            visits (5M V1->V2) and across independently trained models (5M -> scratch_2x)

Strict compliance: CPU-only (0 MiB GPU), 4 threads, < 5 GiB hard RAM cap, zero sealed-reserve access.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from research_gym.darboux_blc import UPSTREAM_PINS
from research_gym.darboux_blc.operators import audit_operator_nondegeneracy, compute_intertwining_residuals
from research_gym.darboux_blc.synthetic_witness import run_synthetic_witness
from research_gym.darboux_blc.trm_intertwining import (
    build_counterfactual_pairs,
    evaluate_live_circuit_transfer,
    extract_anchor_jacobians,
    run_adapter_composition_benchmark,
    run_transfer_benchmark,
    select_diverse_anchors,
)
from research_gym.stagecraft_trm_compact.trainer import (
    StrictCPUResourceGuard,
    atomic_write_json,
    load_compact_trm_checkpoint,
)
from research_gym.stagecraft_trm_compact.trajectory_env import (
    CURRICULUM_FRESH_STRUCTURE,
    HELD_OUT_OOD_STRUCTURE,
    ROOT_BANDS,
    TRAIN_BASE_STRUCTURES,
    SafeStagecraftKeyring,
    build_eval_suite,
    build_transition_panel,
)
from research_gym.stagecraft_trm_compact.zaxis_metrics import (
    holm_bonferroni,
    paired_root_bootstrap,
    seal_receipt_sha256,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
HF_REPO_ID = "AlephFunk/stagecraft-trm-compact-01-checkpoints"
HF_REV = "f4f9ba6574a5ee110cc634a5a44556b719852ee4"


def resolve_checkpoint(rel_path: str, local_ckpt_root: Path | None) -> Path:
    """Resolve pinned Stagecraft TRM checkpoint from local sibling cache or Hugging Face Hub."""
    if local_ckpt_root is not None:
        cand = local_ckpt_root / rel_path
        if cand.exists():
            return cand
    from huggingface_hub import hf_hub_download
    return Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            revision=HF_REV,
            filename=f"checkpoints/{rel_path}",
            repo_type="model",
        )
    )


def build_disjoint_dev_and_holdout_panels(keyring: SafeStagecraftKeyring) -> tuple[list, list, dict[str, Any]]:
    """Build strictly disjoint DEV (fitting D & adapters) and HOLDOUT/OOD (fresh counterfactual eval) panels."""
    dev_cases = build_eval_suite(
        keyring,
        cohort="darboux_dev",
        root_start=ROOT_BANDS["dev"][0] + 10_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    # Fresh unseen HOLDOUT + OOD unseen topology (`automaton_promptbook`) + OOD counterfactual repair!
    hold_nav = build_eval_suite(
        keyring,
        cohort="darboux_hold_nav",
        root_start=ROOT_BANDS["holdout"][0] + 10_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "multi", "unsat"),
        n_per_cell=1,
        K=3,
    )
    hold_ood_topo = build_eval_suite(
        keyring,
        cohort="darboux_ood_topo",
        root_start=ROOT_BANDS["ood"][0] + 40_000,
        structures=(HELD_OUT_OOD_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok", "repair_unsat"),
        n_per_cell=1,
        K=3,
    )
    hold_cases = hold_nav + hold_ood_topo

    dev_fps = {c.fingerprint for c in dev_cases}
    hold_fps = {c.fingerprint for c in hold_cases}
    assert len(dev_fps & hold_fps) == 0, "Dev/Holdout structural fingerprint collision!"

    dev_panel = build_transition_panel(dev_cases, max_samples_per_case=8, seed=9101)
    hold_panel = build_transition_panel(hold_cases, max_samples_per_case=8, seed=9201)

    summary = {
        "dev_cases": len(dev_cases),
        "dev_transitions": len(dev_panel),
        "holdout_cases": len(hold_cases),
        "holdout_transitions": len(hold_panel),
        "dev_holdout_fingerprint_overlap": 0,
        "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
    }
    return dev_panel, hold_panel, summary


def main() -> None:
    p = argparse.ArgumentParser(description="DARBOUX-BLC-01 Experiment Runner")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--local-ckpt-root",
        type=str,
        default=str(
            Path(__file__).resolve().parents[3]
            / "HybridTRMLDT-stagecraft-trm-compact-01"
            / "experiments"
            / "stagecraft_trm_compact_01"
            / "checkpoints_local"
        ),
    )
    p.add_argument("--ranks", type=str, default="16,32")
    p.add_argument("--n-dev-anchors", type=int, default=6)
    p.add_argument("--n-hold-anchors", type=int, default=4)
    p.add_argument("--n-hold-pairs", type=int, default=64)
    args = p.parse_args()

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    ranks = tuple(int(x) for x in args.ranks.split(","))
    local_root = Path(args.local_ckpt_root) if args.local_ckpt_root else None
    t_all = time.perf_counter()

    # ------------------------------------------------------------------
    # Regime A: Exact Controlled Noninvertible Synthetic Witness
    # ------------------------------------------------------------------
    print("\n=== REGIME A: SYNTHETIC NONINVERTIBLE DARK-MODE WITNESS ===", flush=True)
    synth = run_synthetic_witness(seed=2027, rank=8)
    for mname, mv in synth["methods"].items():
        print(
            f"  [Synth] {mname:22s}: nondeg={mv['nondegeneracy']['non_degenerate_pass']} "
            f"rho_hold={mv['intertwining_holdout']['rel_residual_1step']:.4f} "
            f"cf_flip={mv['ood_3step_cf_flip_acc']:.3f} dyn_cos3={mv['ood_3step_dyn_transport_cos']:.3f} "
            f"funcE={mv['functional_subspace_energy_frac']:.3f} darkE={mv['dark_subspace_energy_frac']:.3f} "
            f"adapt_acc={mv['adapter_composition_acc']:.3f}",
            flush=True,
        )
    atomic_write_json(RECEIPTS_DIR / "regime_a_synthetic_witness.json", seal_receipt_sha256({"study": "DARBOUX-BLC-01", "upstream_pins": UPSTREAM_PINS, **synth}))

    # Load frozen real Stagecraft recurrent TRM models
    kr = SafeStagecraftKeyring()
    dev_panel, hold_panel, cohort_summary = build_disjoint_dev_and_holdout_panels(kr)
    print(f"\n[COHORTS] {cohort_summary}", flush=True)

    m5_path = resolve_checkpoint("foundry_5m_stagecraft/step_0700_weights.pt", local_root)
    m5, _ = load_compact_trm_checkpoint(m5_path)
    m5.eval()
    guard.check(m5)

    # Shared diverse anchors & Jacobian cache so every (model, visit, channel) Jacobian is extracted ONCE!
    jac_cache: dict[tuple, list[torch.Tensor]] = {}
    shared_dev_anchors = select_diverse_anchors(dev_panel, n_anchors=args.n_dev_anchors, seed=2101)
    shared_hold_anchors = select_diverse_anchors(hold_panel, n_anchors=args.n_hold_anchors, seed=2151)

    # ------------------------------------------------------------------
    # Regime B: Real 5M TRM Cross-Visit Intertwining & Transitive Composition
    # ------------------------------------------------------------------
    print("\n=== REGIME B: REAL 5M TRM CROSS-VISIT TRANSFER & TRANSITIVE COMPOSITION ===", flush=True)
    b_v0_v1, ops_v0_v1 = run_transfer_benchmark(
        transfer_id="5m_visit0_to_visit1",
        model_src=m5, visit_src=0,
        model_dst=m5, visit_dst=1,
        dev_panel=dev_panel, holdout_panel=hold_panel,
        ranks=ranks, n_dev_anchors=args.n_dev_anchors, n_hold_anchors=args.n_hold_anchors,
        n_dev_pairs=96, n_hold_pairs=args.n_hold_pairs, fit_z_channel=True, seed=2101,
        jac_cache=jac_cache, shared_dev_anchors=shared_dev_anchors, shared_hold_anchors=shared_hold_anchors,
    )
    b_v1_v2, ops_v1_v2 = run_transfer_benchmark(
        transfer_id="5m_visit1_to_visit2",
        model_src=m5, visit_src=1,
        model_dst=m5, visit_dst=2,
        dev_panel=dev_panel, holdout_panel=hold_panel,
        ranks=ranks, n_dev_anchors=args.n_dev_anchors, n_hold_anchors=args.n_hold_anchors,
        n_dev_pairs=96, n_hold_pairs=args.n_hold_pairs, fit_z_channel=True, seed=2201,
        jac_cache=jac_cache, shared_dev_anchors=shared_dev_anchors, shared_hold_anchors=shared_hold_anchors,
    )
    b_v0_v2_direct, ops_v0_v2 = run_transfer_benchmark(
        transfer_id="5m_visit0_to_visit2_direct",
        model_src=m5, visit_src=0,
        model_dst=m5, visit_dst=2,
        dev_panel=dev_panel, holdout_panel=hold_panel,
        ranks=(ranks[0],), n_dev_anchors=args.n_dev_anchors, n_hold_anchors=args.n_hold_anchors,
        n_dev_pairs=96, n_hold_pairs=args.n_hold_pairs, fit_z_channel=True, seed=2301,
        jac_cache=jac_cache, shared_dev_anchors=shared_dev_anchors, shared_hold_anchors=shared_hold_anchors,
    )

    # Zero-shot transitive composition test: D_20^comp = D_21 @ D_10 (NO refitting on V0->V2!)
    r_comp = ranks[0]
    hold_J0_y = extract_anchor_jacobians(m5, shared_hold_anchors, 0, channel="y", cache=jac_cache)
    hold_J2_y = extract_anchor_jacobians(m5, shared_hold_anchors, 2, channel="y", cache=jac_cache)
    hold_J0_z = extract_anchor_jacobians(m5, shared_hold_anchors, 0, channel="z", cache=jac_cache)
    hold_J2_z = extract_anchor_jacobians(m5, shared_hold_anchors, 2, channel="z", cache=jac_cache)
    hold_pa, hold_pb = build_counterfactual_pairs(hold_panel, n_pairs=args.n_hold_pairs, seed=2321)

    transitive_results: dict[str, Any] = {}
    for mname in ("darboux_blc", "darboux_pure", "lora_matched", "cca_matched", "pca_matched", "random_orth_sham"):
        d10_y, d10_z = ops_v0_v1[r_comp][mname]
        d21_y, d21_z = ops_v1_v2[r_comp][mname]
        D_comp_y = (d21_y @ d10_y).detach()
        D_comp_z = (d21_z @ d10_z).detach() if (d10_z is not None and d21_z is not None) else None
        ev = evaluate_live_circuit_transfer(
            model_src=m5, visit_src=0, model_dst=m5, visit_dst=2,
            D_y=D_comp_y, D_z=D_comp_z, pairs_a=hold_pa, pairs_b=hold_pb,
            hold_J1_y=hold_J0_y, hold_J2_y=hold_J2_y, hold_J1_z=hold_J0_z, hold_J2_z=hold_J2_z,
            target_rank=r_comp, batch_size=16,
        )
        transitive_results[mname] = {k: v for k, v in ev.items() if not k.startswith("per_pair_")}
        print(
            f"  [Transitive D21@D10 r={r_comp}] {mname:18s}: cf_yz={ev['cf_yz_prob_shift']:.3f} "
            f"flip={ev['cf_yz_flip_acc']:.3f} rho={ev['intertwining_holdout_y']['rel_residual_1step']:.3f} "
            f"dyn_cos={ev['nonlinear_dyn_transport_cos']:.3f}",
            flush=True,
        )

    regime_b = {
        "study": "DARBOUX-BLC-01",
        "regime": "real_5m_trm_cross_visit",
        "cohort_summary": cohort_summary,
        "v0_to_v1": b_v0_v1,
        "v1_to_v2": b_v1_v2,
        "v0_to_v2_direct": b_v0_v2_direct,
        "v0_to_v2_transitive_composed": {"rank": r_comp, "methods": transitive_results},
        "resource": guard.check(m5),
    }
    atomic_write_json(RECEIPTS_DIR / "regime_b_cross_visit_5m.json", seal_receipt_sha256(regime_b))

    # ------------------------------------------------------------------
    # Regime C: Real Cross-Model Noninvertible Rectangular Transfer
    # ------------------------------------------------------------------
    print("\n=== REGIME C: REAL CROSS-MODEL NONINVERTIBLE RECTANGULAR TRANSFER ===", flush=True)
    c_models_spec = [
        ("5m_to_scratch_2x_indep", "scratch_2x/step_0700_weights.pt", 2401),
        ("5m_to_mag_uniform_2x", "mag_uniform_2x/step_0100_weights.pt", 2501),
        ("5m_to_mag_uniform_4x", "mag_uniform_4x/step_0100_weights.pt", 2601),
    ]
    regime_c_transfers: dict[str, Any] = {}
    scratch2_ops_for_adapter = None
    scratch2_model_path = None

    for tid, rel_ckpt, tseed in c_models_spec:
        mp = resolve_checkpoint(rel_ckpt, local_root)
        m_dst, _ = load_compact_trm_checkpoint(mp)
        m_dst.eval()
        guard.check(m_dst)
        res_c, ops_c = run_transfer_benchmark(
            transfer_id=tid,
            model_src=m5, visit_src=1,
            model_dst=m_dst, visit_dst=1,
            dev_panel=dev_panel, holdout_panel=hold_panel,
            ranks=ranks, n_dev_anchors=args.n_dev_anchors, n_hold_anchors=args.n_hold_anchors,
            n_dev_pairs=96, n_hold_pairs=args.n_hold_pairs, fit_z_channel=True, seed=tseed,
            jac_cache=jac_cache, shared_dev_anchors=shared_dev_anchors, shared_hold_anchors=shared_hold_anchors,
        )
        regime_c_transfers[tid] = res_c
        if tid == "5m_to_scratch_2x_indep":
            scratch2_ops_for_adapter = ops_c[ranks[0]]
            scratch2_model_path = mp
        del m_dst
        gc.collect()

    regime_c = {
        "study": "DARBOUX-BLC-01",
        "regime": "real_cross_model_noninvertible_transfer",
        "cohort_summary": cohort_summary,
        "transfers": regime_c_transfers,
        "resource": guard.check(m5),
    }
    atomic_write_json(RECEIPTS_DIR / "regime_c_cross_model_transfer.json", seal_receipt_sha256(regime_c))

    # ------------------------------------------------------------------
    # Regime D: Live Recurrent-Transformer Adapter Composition (Delta_2 = D Delta_1 D^+)
    # ------------------------------------------------------------------
    print("\n=== REGIME D: LIVE ADAPTER COMPOSITION VIA DARBOUX CONJUGATION ===", flush=True)
    comp_v1_v2 = run_adapter_composition_benchmark(
        comp_id="adapter_5m_visit1_to_visit2",
        model_src=m5, visit_src=1,
        model_dst=m5, visit_dst=2,
        operators_by_method=ops_v1_v2[ranks[0]],
        dev_panel=dev_panel, holdout_panel=hold_panel,
        adapter_rank=ranks[0], seed=3101,
    )
    print(f"  [Adapter 5M V1->V2] donor clean->adapt: {comp_v1_v2['donor_holdout_clean']['action_acc']:.3f} -> {comp_v1_v2['donor_holdout_adapted']['action_acc']:.3f}", flush=True)
    for mn, mv in comp_v1_v2["zero_shot_conjugated_transfers"].items():
        print(f"    {mn:22s}: d_prob={mv['delta_target_prob']:+.4f} d_ce={mv['delta_ce_loss']:+.4f} acc={mv['adapted_action_acc']:.3f}", flush=True)

    m_sc2, _ = load_compact_trm_checkpoint(scratch2_model_path)
    m_sc2.eval()
    comp_5m_sc2 = run_adapter_composition_benchmark(
        comp_id="adapter_5m_to_scratch_2x_indep",
        model_src=m5, visit_src=1,
        model_dst=m_sc2, visit_dst=1,
        operators_by_method=scratch2_ops_for_adapter,
        dev_panel=dev_panel, holdout_panel=hold_panel,
        adapter_rank=ranks[0], seed=3201,
    )
    print(f"  [Adapter 5M->Scratch2x] target clean acc={comp_5m_sc2['target_holdout_clean']['action_acc']:.3f}", flush=True)
    for mn, mv in comp_5m_sc2["zero_shot_conjugated_transfers"].items():
        print(f"    {mn:22s}: d_prob={mv['delta_target_prob']:+.4f} d_ce={mv['delta_ce_loss']:+.4f} acc={mv['adapted_action_acc']:.3f}", flush=True)
    del m_sc2
    gc.collect()

    regime_d = {
        "study": "DARBOUX-BLC-01",
        "regime": "live_adapter_composition_conjugation",
        "adapter_5m_v1_to_v2": comp_v1_v2,
        "adapter_5m_to_scratch_2x": comp_5m_sc2,
        "total_campaign_wall_s": round(time.perf_counter() - t_all, 2),
        "resource_final": guard.check(m5),
    }
    atomic_write_json(RECEIPTS_DIR / "regime_d_adapter_composition.json", seal_receipt_sha256(regime_d))
    print(f"\n[DARBOUX-BLC-01 COMPLETE] total_wall={regime_d['total_campaign_wall_s']:.1f}s peak_rss={regime_d['resource_final']['peak_rss_mib']:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
