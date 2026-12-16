# TRM & LDT Training Bench — BPD Mechanistic Training-Steering Preregistration

**Date:** 2026-12-16  
**Branch:** `MoralityLabAI/HybridTRMLDT` (`research/trm-ldt-bpd-steering-bench-01`, stacked on `origin/research/trm-foundry-02@b6ec73b`)  
**Scope:** Strictly development-only (`sealed_heldout_accessed = false`, `confirmation_authorized = false`). Zero historical confirmation or sealed `ARG-03-N` / `TRM-FOUNDRY` cohorts accessed.  
**Hardware / Scheduling:** Local NVIDIA GeForce RTX 5080 Laptop GPU scheduled exclusively via `vramorama run`.

## Research Motivation & Prior Failure Synthesis

Synthesizing prior empirical evidence across `MoralityLabAI/BPD`, `MoralityLabAI/HybridTRMLDT`, and `MoralityLabAI/LoopedTransformers`:

1. **RP03 / RP04 / NCG-02 (`BPD`)**: Static warmup-selected donor state-patch auxiliary losses gave null/negative task accuracy (`+0.12 pp`, `p=1` in RP03; `-1.37 pp` in NCG-02) because frozen subspaces missed `77.1%` of the desired write and caused `22.45%` collateral corruption on unaffected answers.
2. **Goodfire `INK-BPD-06` (`BPD/mechinterp/bpd/docs/GOODFIRE_LOOPED_MECHINTERP_20261126.md`)**: Proposed receiver-protected shaping (`L_task + lambda * targeted + mu * ||Delta R_unaffected||^2`) with online refresh.
3. **SLT-BPD-04 (`LoopedTransformers`)**: Demonstrated that uncalibrated auxiliary credit gradients destabilize base behavior unless strictly gradient-norm-anchored (`||g_aux|| = gamma * ||g_task||`).
4. **TRM-FOUNDRY-01 & DORY-LDT-DISTILL-01 (`HybridTRMLDT`)**: Found that causal `z` circuits emerge 50+ steps before accuracy, mature solvers concentrate in top-4 weight singular vectors, and single-step TinyLoRA SVD projections (`r=1..8`) recover 87%–99% (and up to `2.91x` dev loss denoising on LDT!) of full AdamW updates.
5. **CAPSPIKE-06 (`BPD`)**: Proved naive QR-core factor edits suffer `~100%` gauge drift under invertible reparameterizations, whereas sign-canonicalized physical SVD edits are gauge-invariant to `~1e-15`.
6. **CGC-02 / BPD-DT01 / CM-01..04 (`BPD`) & `trm-set-02` (`LoopedTransformers`)**: Highlighted cross-depth subspace rotation collapse (`S_train=4 -> S_eval=8, 12`), cross-pass transported sensitivity vs visit-local sensitivity, and the monotonicity obstruction in irreversible lattice pruning.

## Registered Benches & Experimental Matrix

### Two Matched Training Benches
- **TRM Training Bench (`TRMBenchModel`)**: Faithful two-state `(y, z)` Tiny Recursive Model (`d=128, L=2, H=4, FFN=352, S=4`, `~428K` params) with pure neural readout and BPD linear/state hooks.
- **LDT Training Bench (`LDTBenchModel`)**: Neural Lattice Deduction Transformer `S_{t+1} = Pi(F_theta(S_t, X))` maintaining explicit sound candidate-set lattice `a_s` + latent workspace `z_s` (`~445K` params), with explicit architectural ablations comparing `gated_revision` vs `monotone_soft` vs `identity_no_proj` vs `uninformed_init`.

### Tasks (Disjoint Canonical-Hash Splits, Independent Exact Verifiers)
1. `sudoku_4x4` (coupled 16-cell constraint satisfaction, dense supervision, `S=4 -> 6, 8, 12`).
2. `horn_lattice` (guaranteed `depth in {2, 3, 4}` multi-hop Horn-clause monotone lattice closure, `0%` trivial depth-0 baseline, `S=4 -> 6, 8, 12`).
3. `boolean_world_repair` (6-var XOR/OR minimal-Hamming SAT repair, `S=4 -> 6, 8, 12`).

### 11 Paired-Init Steering Arms & Matched Controls (Campaign 1)
- `S0_baseline`: Standard AdamW + R14 full-BPTT.
- `S1_naive_donor_steer`: Frozen early-subspace donor state-patch aux loss (unprotected RP03/NCG-02 control).
- `S2_protected_bpd_steer` vs `S2_ctrl_rotated_sham`: Online-refreshed, receiver-protected (`target_mask` CE + `unaffected_mask` KL), norm-anchored (`gamma=0.25`) steering vs matched-norm/chord random orthogonal rotation.
- `S3a_svd_denoise_update` & `S3b_svd_dose_matched` vs `S3_ctrl_random_lowrank`: Sign-canonicalized physical SVD rank-`r` update filtering (denoising vs full-Frobenius dose-matched) vs matched-rank/norm random subspace projection.
- `S4_transported_stability` vs `S4_ctrl_visit_local`: Multi-pass transported Jacobian contraction + fixed-point consistency steering vs matched-norm visit-local control.
- `S5_v2c_sparse_dict` vs `S5_ctrl_v2c_unpenalized`: BPD `v2c` shared-component dictionary with proximal group-lasso + coherence vs identical unpenalized factorization.

### Campaigns 2 & 3
- **Campaign 2 (64-Independent-Root EvalMath Audit)**: 64 strictly independent training roots (`BatchedBenchModel` verified to `<1e-4` parity & `<1e-6` cross-root isolation) comparing top mechanisms against `S0_baseline` and matched shams, audited via pinned `EvalMath/preflight.py --strict --report` (order-statistic rank 64 = 95/95 sham calibration).
- **Campaign 3**: Closed-loop BPD-triggered adaptive curriculum (`z_excess` threshold) vs loss-only adaptive vs exact-multiset shuffled schedule + orthogonal mechanism composition (`S7_combo_steer`) + 5M-parameter GPU scale check.
