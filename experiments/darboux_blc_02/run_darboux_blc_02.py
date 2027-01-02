"""DARBOUX-BLC-02 End-to-End CPU Experiment Runner.

Executes all three preregistered regimes under strict CPU-only compute (0 MiB GPU VRAM,
4 threads, < 5 GiB hard RAM cap, $0.00 paid API, zero sealed-reserve access):
  - Regime 1: Per-layer / per-visit / multi-visit JVP energy curves (1L -> 36L), live subspace
              causal retention ablations, preregistered Locality Capacity Gate, and gated local
              vs ungated global transport (+ D-ADAPTER-01 style PCA global D & shuffled_dir_d).
  - Regime 2: M=8 real weight-space multi-layer Stagecraft specialist LoRAs + cryptographically
              pre-committed 28-pair screening arena comparing cheap zero/low-cost screening
              (ordinary_adapter_sim, PCA, CCA) vs local gated JVP vs ungated global D & shuffled_dir_d.
  - Regime 3: Explicit anti-interference & retention training vs naive linear blending, zero-shot
              local orthogonalized conjugation, naive joint SFT, and gated-local-init + retention SFT
              on a non-compensatory 3D EvalMath frontier + closed-loop StagecraftOracle rollouts.
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research_gym.darboux_blc_02 import STUDY_ID, UPSTREAM_PINS
from research_gym.darboux_blc_02.adapter_screening_and_retention import (
    build_specialist_and_retention_cohorts,
    run_regime2_cheap_screening_vs_global_d,
    run_regime3_anti_interference_retention,
)
from research_gym.darboux_blc_02.locality_gate import run_regime1_locality_capacity_gate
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
from research_gym.stagecraft_trm_compact.zaxis_metrics import seal_receipt_sha256

EXP_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = EXP_DIR / "receipts"
HF_REPO_ID = "AlephFunk/stagecraft-trm-compact-01-checkpoints"
HF_REV = "f4f9ba6574a5ee110cc634a5a44556b719852ee4"


def resolve_checkpoint(rel_path: str, local_ckpt_root: Path | None) -> Path:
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


def build_regime1_panels(keyring: SafeStagecraftKeyring) -> tuple[list, list, dict]:
    dev_cases = build_eval_suite(
        keyring,
        cohort="d2_r1_dev",
        root_start=ROOT_BANDS["dev"][0] + 60_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE,),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    hold_cases = build_eval_suite(
        keyring,
        cohort="d2_r1_hold",
        root_start=ROOT_BANDS["holdout"][0] + 60_000,
        structures=TRAIN_BASE_STRUCTURES + (CURRICULUM_FRESH_STRUCTURE, HELD_OUT_OOD_STRUCTURE),
        widths=(1, 2, 3, 4),
        modes=("unique", "unsat", "repair_ok"),
        n_per_cell=1,
        K=3,
    )
    assert len({c.fingerprint for c in dev_cases} & {c.fingerprint for c in hold_cases}) == 0
    dev_panel = build_transition_panel(dev_cases, max_samples_per_case=6, seed=7101)
    hold_panel = build_transition_panel(hold_cases, max_samples_per_case=6, seed=7201)
    return dev_panel, hold_panel, {
        "dev_cases": len(dev_cases),
        "dev_transitions": len(dev_panel),
        "holdout_cases": len(hold_cases),
        "holdout_transitions": len(hold_panel),
        "dev_holdout_overlap": 0,
        "sealed_confirm_attempts": keyring.sealed_confirm_attempts,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="DARBOUX-BLC-02 CPU Experiment Runner")
    p.add_argument("--threads", type=int, default=1)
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
    args = p.parse_args()

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    guard = StrictCPUResourceGuard(hard_cap_gib=5.0, threads=args.threads)
    local_root = Path(args.local_ckpt_root) if args.local_ckpt_root else None
    t_all = time.perf_counter()

    # Load frozen 5M and Mag-2x Stagecraft TRMs
    m5, _ = load_compact_trm_checkpoint(resolve_checkpoint("foundry_5m_stagecraft/step_0700_weights.pt", local_root))
    m_mag2x, _ = load_compact_trm_checkpoint(resolve_checkpoint("mag_uniform_2x/step_0100_weights.pt", local_root))
    m5.eval()
    m_mag2x.eval()
    guard.check(m5)

    kr = SafeStagecraftKeyring()

    # ------------------------------------------------------------------
    # Regime 1: Locality Energy Curves, Live Causal Retention & Capacity Gate
    # ------------------------------------------------------------------
    r1_path = RECEIPTS_DIR / "regime1_locality_capacity_gate.json"
    if not r1_path.exists():
        r1_dev, r1_hold, r1_cohort = build_regime1_panels(kr)
        print(f"[R1 COHORTS] {r1_cohort}", flush=True)
        reg1 = run_regime1_locality_capacity_gate(
            m5,
            m_mag2x,
            r1_dev,
            r1_hold,
            n_anchors=4,
            n_dev_pairs=48,
            n_hold_pairs=64,
            seed=2027,
        )
        r1_res = guard.check(m5)
        atomic_write_json(
            r1_path,
            seal_receipt_sha256(
                {
                    "study": STUDY_ID,
                    "upstream_pins": UPSTREAM_PINS,
                    "cohorts": r1_cohort,
                    "resource_snapshot": r1_res,
                    **reg1,
                }
            ),
        )
    else:
        print(f"[RESUME] Skipping Regime 1 (exists: {r1_path.name})", flush=True)
    del m_mag2x
    gc.collect()

    # ------------------------------------------------------------------
    # Regime 2: 8 Specialist LoRAs + Pre-Committed 28-Pair Screening Arena
    # ------------------------------------------------------------------
    cohorts = build_specialist_and_retention_cohorts(kr)
    print(f"\n[R2/R3 COHORTS] {cohorts['summary']}", flush=True)
    reg2, spec_factors, _ = run_regime2_cheap_screening_vs_global_d(
        m5,
        cohorts,
        adapter_rank=8,
        train_steps=36,
        probe_rank=16,
        seed=2027,
    )
    r2_res = guard.check(m5)
    atomic_write_json(
        RECEIPTS_DIR / "regime2_cheap_screening_arena.json",
        seal_receipt_sha256(
            {
                "study": STUDY_ID,
                "upstream_pins": UPSTREAM_PINS,
                "cohorts": cohorts["summary"],
                "resource_snapshot": r2_res,
                **reg2,
            }
        ),
    )

    # ------------------------------------------------------------------
    # Regime 3: Explicit Anti-Interference & Retention Training Frontier
    # ------------------------------------------------------------------
    reg3 = run_regime3_anti_interference_retention(
        m5,
        cohorts,
        spec_factors,
        combined_rank=16,
        train_steps=36,
        seed=2027,
    )
    r3_res = guard.check(m5)
    total_wall = round(time.perf_counter() - t_all, 2)
    atomic_write_json(
        RECEIPTS_DIR / "regime3_anti_interference_retention.json",
        seal_receipt_sha256(
            {
                "study": STUDY_ID,
                "upstream_pins": UPSTREAM_PINS,
                "cohorts": cohorts["summary"],
                "sealed_confirm_attempts": kr.sealed_confirm_attempts,
                "resource_final": r3_res,
                "total_campaign_wall_s": total_wall,
                **reg3,
            }
        ),
    )
    print(
        f"\n[DARBOUX-BLC-02 COMPLETE] total_wall={total_wall}s | "
        f"peak_rss={r3_res['peak_rss_mib']} MiB | "
        f"sealed_attempts={kr.sealed_confirm_attempts}",
        flush=True,
    )


if __name__ == "__main__":
    main()
