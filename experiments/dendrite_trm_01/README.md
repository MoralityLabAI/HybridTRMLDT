# DENDRITE-TRM-01: Parameter-Efficient Residual Recovery via Apache-2.0 Open Dendritic Branches

Controlled multi-seed (`101, 202, 303`), equal-total-cost (`65.0 TFLOPs` billing ALL validation probes, growth transitions, and optimizer restarts) evaluation of clean-room **Apache-2.0 open dendritic architectures** (`PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e`, `perforated_backpropagation = False`; Brenner & Itti `arXiv:2501.18018`) trained strictly with **ordinary backpropagation (`AdamW`)** on shared-weight `CompactFaithfulTRM` (`foundry_5m_stagecraft @ step 700`).

- **Outcome:** **`HONEST_NEGATIVE_BANKED`** (`Gate A = FAIL`, `Gate B = FAIL`). See [`VERDICT.md`](VERDICT.md) and [`REPORT.md`](REPORT.md).
- **Strict Compliance:** Apache-2.0 only (`perforated_backpropagation_used = False`, zero `perforatedbp` or `perforatedai` imports), `sealed_confirm_attempts = 0`, `dev_fresh_fingerprint_overlap = 0`, `$0.00` paid compute.

## Artifact Map

- Package: `research_gym/dendrite_trm/` (`dendritic_modules.py`, `accounting.py`, `device_eval.py`, `causal_localization.py`)
- Architecture & Billing Spec: [`THEORY_AND_ARCHITECTURE.md`](THEORY_AND_ARCHITECTURE.md)
- Preregistration: [`PREREGISTRATION.json`](PREREGISTRATION.json)
- Full Report & Verdict: [`REPORT.md`](REPORT.md), [`VERDICT.md`](VERDICT.md)
- Sealed SHA-256 Receipts (`receipts/`):
  - `receipts/phase0_preflight_baseline.json` (CPU preflight, 8-arm param/MDL/FLOP accounting, PR #78 DEV parity, smoke tests)
  - `receipts/phase1_train_5m.json` (21 equal-budget runs, full compute ledgers & learning curves)
  - `receipts/phase2_eval_5m.json` (204 fresh K=3 + 36 K=4 evaluation, PR #78 `n=156` parity, 3-seed canonical `zstd -19` MDL, root-cluster paired bootstrap CIs, Holm-Bonferroni p-values, Pareto frontiers)
  - `receipts/phase3_conditional_gates_status.json` (preregistered Gate A / Gate B evaluation & honest negative record)
- Figures (`figures/`):
  - `figures/fig1_learning_curves_equal_flops.png`
  - `figures/fig2_fresh_holdout_scorecard_and_slices.png`
  - `figures/fig3_pareto_frontier_and_paired_cis.png`
  - `figures/fig4_width_scaling_and_cost_audit.png`
- Integrity & Tests: [`test_dendrite_trm_01.py`](test_dendrite_trm_01.py), [`generate_manifest.py`](generate_manifest.py), [`SHA256SUMS.txt`](SHA256SUMS.txt)

## Reproducing

```bash
# 1. Unit tests (CPU-only, Apache-2.0 compliance, 0.0 function preservation, FLOP & ledger checks)
OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE pytest experiments/dendrite_trm_01/test_dendrite_trm_01.py -v

# 2. CPU preflight (accounting, DEV parity, deterministic 3-seed batch streams, smoke test)
OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python experiments/dendrite_trm_01/run_dendrite_trm_01.py --phase preflight --device cpu

# 3. Matched-budget multi-seed training, fresh evaluation & conditional gates (GPU or CPU)
python experiments/dendrite_trm_01/run_dendrite_trm_01.py --phase gpu_pipeline --device cuda

# 4. Canonical zstd-19 MDL audit (CPU-only) + publication figures + SHA-256 manifest
python experiments/dendrite_trm_01/run_dendrite_trm_01.py --phase mdl_cpu --device cpu
python experiments/dendrite_trm_01/plot_dendrite_trm_01.py
python experiments/dendrite_trm_01/generate_manifest.py
```
