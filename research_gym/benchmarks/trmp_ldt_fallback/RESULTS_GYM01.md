# TRMP-LDT-FALLBACK-GYM-01 — Execution Report (Stages A–E)

**Repository:** `MoralityLabAI/HybridTRMLDT` (PR #55, branch `research/trmp-ldt-fallback-gym01-20261201`)  
**Research Provenance:** `MoralityLabAI/BPD` PR #219  
**Working Directory:** `research_gym/benchmarks/trmp_ldt_fallback/`  
**Compute Envelope:** CPU-only, max 3 workers (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`), peak process RSS 373.1 MiB (estimated 3-worker + coordinator aggregate peak 1.06 GiB, strictly below the 6 GiB limit).  
**Sealed Custody:** `ARG-03-N` and reserved seeds `610000..610063` strictly untouched and programmatically blocked (`families.assert_seed_custody`).

---

## Executive Verdict

- **Stage A (Qualification):** **PASSED.** Original 9 staged files SHA-256 verified; `native.so` built against pinned `z3-solver==4.13.3.0` (`native_version: 4.13.3.0`); 6/6 contract tests, 36/36 smoke episodes, 180 exhaustive truth-table parity checks, 20 reset-isolation pairs, and 200 incremental search invariant checks passed. Ubuntu 24.04 system `libz3-4` (`4.8.12-3.1build1`) ABI gap (missing `Z3_solver_set_initial_value`) recorded in the failure ledger.
- **Stage B (Gym Extension):** **PASSED.** Integrated `start`, `advance`, `fallback`, `abstain` with the repository's native LDT host membrane (`research_gym.core.dual_ldt.BeastSnapshot` + `research_gym.core.hybrid.certify_and_apply_verified`), general k-CNF C++ incremental local search (`native_ext.cpp`), standalone independent C++17 DRAT (RUP + RAT) UNSAT proof verifier (`drat_verify`), hard subprocess deadlines and POSIX `RLIMIT_AS` memory limits returning explicit `UNKNOWN`, and 5 canonical-hashed constraint families (`random_3sat`, `planted_3sat`, `circuit_equiv`, `exact_cover`, `graph_coloring`) with unseen size/structure strata.
- **Stage C (Controller Training):** **EXECUTED.** Fitted lightweight pure-NumPy Bellman VOI metareasoner (`VOIController`) with 5-fold epistemic uncertainty and restart-allocation head on 10 dev-only roots (250 formulas, 3,413 continuation counterfactual rows, 197 restart rows; fit CPU 23.75 s). Independently tuned `tuned_static` (per public structural bucket across 1/2/4 candidates), `progress_control`, `portfolio_control`, `random_control`, and `voi_metareasoner` thresholds strictly on 6 separate calibration roots (150 formulas; calibration CPU 22.03 s).
- **Stage D (Mechanistic Evaluation — EvalMath Gate):** **`REDESIGN_OR_PILOT_ONLY` (Negative Result Preserved).**
  - EvalMath preflight on **60 disjoint independent pilot roots** (1,500 formulas; calibrated 95%/95% upper-quantile sham floor at order-statistic rank 60) returned **`REDESIGN_OR_PILOT_ONLY`** (`reasons=["target_below_mechanistic_variation_floor", "confirmation_underpowered"]`, `mean_pilot_effect=-13.77%`, `upper_sham_quantile=0.34364`).
  - Prospectively frozen policy (`frozen_controller_manifest.json`, SHA-256 `0642686e5453dcbc724c12ea1648954148b31a3717c6c781bd98b65adda8cf0d`) evaluated live across **16 fresh independent confirmation roots** (544 formulas × 10 policies × 2 counterbalanced reps = **10,880 episodes**, 0 verdict mismatches, 100% independent SAT + DRAT UNSAT certificate verification):
    - **Strongest static comparator (`tuned_static`):** `42.252 ms` mean CPU (`p95 = 192.456 ms`), beating `direct_exact` (`44.441 ms`, `p95 = 205.952 ms`) by `+4.93%` (`11/16` roots).
    - **Learned `voi_metareasoner`:** `46.000 ms` mean CPU (`p95 = 212.632 ms`), **`-8.87%` vs `tuned_static`** (95% paired root t-CI `[-14.30%, -1.56%]`, `5/16` root wins; p95 ratio `1.105x > 1.05x`), beating `sham_permuted_voi` (`47.220 ms`, `-11.76%`).
    - **Phase hints (`voi_phase_hint`):** `48.232 ms` (`-4.85%` vs no-hint VOI; worse than `voi_phase_shuffled` `44.983 ms`), confirming 14C's negative phase-hint control.
    - **Z3 14C random 3-SAT reproduction (144 fresh confirm formulas):** `frozen_14c_static` achieved `11.599 ms` vs `direct_exact` `13.226 ms` (`+12.30%`, `11/16` root wins), while `voi_metareasoner` achieved `12.936 ms` (`-11.52%` vs `frozen_14c_static`, `3/16` wins).
- **Stage E (Integration & Distillation):** **PASSED.** Delivered Goose/GDK callable MCP stdio JSON-RPC `2025-06-18` recipe (`gdk_recipe.py`, `gdk_recipe.json`), DataGoblin-compatible split-custody export (`100` verifier-backed SAT/DRAT training candidates strictly separated from `26` routing-eval records containing `trusted_unsat_verdict_no_proof` and explicit `UNKNOWN`), recurrent TRMP/BPD adapter with exact L2-norm-matched intervention controls (`bpd_trmp_adapter.py`), and `17/17` passing unit & integration tests (`test_gym.py` 6/6 + `test_extended_gym.py` 11/11).

---

## Claim & Evidence Boundary Table

| Claim / Artifact | Epistemic Class | Verified / Executed | Evidence / Scope Boundary |
|---|---|---|---|
| SAT assignments (604/604 per policy on confirm; 57 in DataGoblin export) | **Independent SAT certificate** | Yes | Independently evaluated against original CNF clauses (`verify_cnf_sat`); eligible for verifier-backed training export. |
| UNSAT proofs from `cadical195` / `glucose42` (484/484 per policy on confirm; 43 in DataGoblin export) | **Verified UNSAT DRAT proof** | Yes | Emitted by proof-producing solver and independently replayed by standalone C++17 `drat_verify` (RUP + RAT); tampered proofs rejected (3/3); eligible for training export. |
| Z3 UNSAT outcomes (61 in Z3 confirm block; 11 in routing eval) | **Trusted solver verdict** | Yes | Explicitly labeled `trusted_solver_verdict` / `trusted_unsat_verdict_no_proof`; membrane rejects as hard `env_sound_dead`; **0** leaked into proof-training candidates. |
| Timeout / OOM / Abstention outcomes | **Explicit UNKNOWN** | Yes | Hard subprocess deadline (`hard_timeout`) and soft budget (`abstained`) tested live; labeled `UNKNOWN`; **0** leaked into proof-training candidates; failed local search is never UNSAT. |
| Learned VOI metareasoner vs strongest static | **Prospective confirmation (FAILED GATE -> `REDESIGN_OR_PILOT_ONLY`)** | Yes | Frozen before fresh 16-root evaluation. Mean CPU `-8.87%` vs `tuned_static`, p95 ratio `1.105x`, EvalMath preflight `REDESIGN_OR_PILOT_ONLY`. No confirmation claim made. |
| `tuned_static` vs `direct_exact` & Z3 `frozen_14c_static` vs `direct_exact` | **Empirical benchmark result** | Yes | On proof-producing CaDiCaL+DRAT across 5 families: `+4.93%` (`11/16` roots). On Z3 random 3-SAT: `+12.30%` (`11/16` roots). Hardware-specific. |
| Goose/GDK research-gym recipe (`gdk_recipe.py` / `gdk_recipe.json`) | **Tested GDK-compatible MCP stdio recipe** | Yes | End-to-end JSON-RPC `2025-06-18` stdio pipe test + 10/10 CPU smoke passed. Does **not** claim modification of a globally installed Goose desktop app. |
| Native BPD/TRMP adapter (`bpd_trmp_adapter.py`) | **Adapter + matched controls executed; external BPDTrainer weights NOT executed** | Partial (scoped) | Recurrent TRM-style adapter + exact L2-norm-matched orthogonal/sign-flipped steering controls executed live through LDT Beast membrane (`verdict_consistency=true`, `0` bypasses). `native_bpd_trainer_checkpoint_executed=false` (no external BPD `.pt` checkpoint attributed). |
| Future nonlinear / tree / neural VOI redesigns | **Proposed follow-up (not executed)** | No | Proposed only after diagnosing linear VOI over-prediction on fast structured families. |

---

## Stage D Confirmation Results (16 Fresh Independent Roots, 544 Formulas × 2 Counterbalanced Reps)

Primary backend: `pysat_cadical195_drat` (CaDiCaL 1.9.5 + independent C++17 DRAT replay, all solver + verifier + setup + controller CPU charged).

### Overall Policy Comparison (`n = 1,088` episodes/policy, 0 correctness mismatches)

| Policy | Mean CPU (ms) | p50 (ms) | p95 (ms) | p99 (ms) | SAT Mean (ms) | UNSAT Mean (ms) | Mean Flips | Fallback Rate | Verified SAT / DRAT UNSAT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tuned_static`** *(strongest static)* | **42.252** | **5.481** | 192.456 | 849.028 | 9.087 | **83.639** | 911.4 | 0.588 | 604 / 484 |
| `frozen_14c_static` | 43.312 | 6.060 | **185.838** | 866.827 | 8.508 | 86.745 | 1372.8 | 0.603 | 604 / 484 |
| `progress_control` | 43.473 | 7.253 | 196.119 | 989.589 | **7.793** | 88.001 | 4681.7 | 0.533 | 604 / 484 |
| `portfolio_control` | 44.352 | 8.012 | 186.615 | 913.254 | 10.837 | 86.177 | 1088.1 | 0.596 | 604 / 484 |
| `direct_exact` | 44.441 | 6.441 | 205.952 | 825.686 | 11.781 | 85.200 | 0.0 | 1.000 | 604 / 484 |
| `voi_phase_shuffled` | 44.983 | 10.390 | 201.621 | **760.002** | 10.661 | 87.815 | 2887.1 | 0.546 | 604 / 484 |
| `random_control` | 45.898 | 7.696 | 196.333 | 1042.200 | 11.449 | 88.889 | 732.6 | 0.809 | 604 / 484 |
| `voi_metareasoner` | 46.000 | 9.415 | 212.632 | 855.037 | 10.355 | 90.483 | 2913.5 | 0.539 | 604 / 484 |
| `sham_permuted_voi` | 47.220 | 11.650 | 200.507 | 851.159 | 12.786 | 90.191 | 1079.2 | 0.774 | 604 / 484 |
| `voi_phase_hint` | 48.232 | 9.099 | 230.155 | 787.544 | 8.901 | 97.315 | 2892.6 | 0.547 | 604 / 484 |

- **Amortized training & calibration CPU for `voi_metareasoner`:** Fit `23,748.6 ms` + Calibration `8,290.7 ms` = `32,039.3 ms` total (`+29.45 ms/episode` over 1,088 confirm episodes -> `75.45 ms` amortized; `+3.20 ms/episode` over 10,000 deployment episodes -> `49.20 ms`).

### Paired Independent-Root Comparisons (`n = 16` independent roots)

| Comparison | Aggregate Rel. Saving | 95% Paired Root t-CI | Root Wins | One-Sided `p` (>0) | Holm Adj. `p` (>5%) |
|---|---:|---|---:|---:|---:|
| `tuned_static` vs `direct_exact` | **+4.93%** | `[-1.43%, +9.84%]` | 11 / 16 | 0.0664 | — |
| `voi_metareasoner` vs `tuned_static` (primary) | **-8.87%** | `[-14.30%, -1.56%]` | 5 / 16 | 0.9909 | — |
| `voi_metareasoner` vs `direct_exact` | -3.51% | `[-11.34%, +4.87%]` | 7 / 16 | 0.7962 | — |
| `sham_permuted_voi` vs `tuned_static` | -11.76% | `[-18.65%, -6.38%]` | 1 / 16 | 0.9997 | — |
| `voi_phase_hint` vs `voi_metareasoner` | -4.85% | `[-20.38%, +7.31%]` | 8 / 16 | 0.8349 | — |
| Per-family `random_3sat`: VOI vs `tuned_static` | -5.65% | `[-12.71%, +4.07%]` | 5 / 16 | 0.903 | 1.0000 |
| Per-family `planted_3sat`: VOI vs `tuned_static` | -5.36% | `[-13.07%, +4.04%]` | 5 / 16 | 0.892 | 1.0000 |
| Per-family `circuit_equiv`: VOI vs `tuned_static` | -73.84% | `[-109.39%, -49.19%]` | 2 / 16 | 1.000 | 1.0000 |
| Per-family `exact_cover`: VOI vs `tuned_static` | -32.78% | `[-61.68%, -14.80%]` | 4 / 16 | 0.998 | 1.0000 |
| Per-family `graph_coloring`: VOI vs `tuned_static` | -43.31% | `[-62.57%, -29.13%]` | 1 / 16 | 1.000 | 1.0000 |

### Mechanistic Diagnosis of the Negative Result

1. **Heavy-tailed exact-cost distortion in linear VOI regression:** Across mixed families, exact fallback cost spans `1 ms` (circuit miters, graph coloring, exact cover) to `800+ ms` (phase-transition `n=144..168` UNSAT 3-SAT). Linear Ridge VOI regression over-predicts exact fallback cost on fast structured families, causing `voi_metareasoner` to spend `2,913.5` mean flips vs `911.4` for `tuned_static` (which cleanly chose `cap=0` on `binary_heavy_cnf`).
2. **High root-to-root timing variance (EvalMath sham floor):** Even identical paired `tuned_static` twins exhibited a 95%/95% upper-quantile relative timing swing of `34.36%` across 60 independent roots because a single hard phase-transition `n=144` UNSAT formula dominates a root's mean CPU. EvalMath preflight correctly flagged `target_below_mechanistic_variation_floor` and `confirmation_underpowered` before confirmation.
3. **Z3 14C random 3-SAT parity (144 fresh confirm formulas):** `direct_exact` `13.226 ms` vs `frozen_14c_static` `11.599 ms` (`+12.30%`, `11/16` roots) vs `tuned_static` `11.770 ms` vs `voi_metareasoner` `12.936 ms` (`-11.52%` vs `frozen_14c_static`, `3/16` roots, though lowest SAT mean `7.139 ms` and lowest p95 `42.370 ms`).
4. **Isolated subprocess audit (68 fresh formulas, `timeout_s=2.0`, `max_rss_mb=1024`):** `direct_exact` `52.596 ms` vs `tuned_static` `38.226 ms` (`+27.3%`) vs `voi_metareasoner` `39.127 ms` (`+25.6%`), `100%` completion, `0` timeouts, `0` OOMs. Tight-deadline stress test (`timeout_s=0.001`) returned explicit `UNKNOWN` (`hard_timeout`); tight soft-budget test returned `UNKNOWN` (`abstained`).

---

## Stage E Artifacts & Manifests

- **Stage A qualification receipt:** `results/stage_a_qualification.json`
- **Frozen policy manifest:** `results/frozen_controller_manifest.json` (`manifest_sha256: 0642686e5453dcbc724c12ea1648954148b31a3717c6c781bd98b65adda8cf0d`)
- **EvalMath preflight:** `results/evalmath_preflight.json` (`decision: REDESIGN_OR_PILOT_ONLY`)
- **Prospective registration:** `results/prospective_registration.json`
- **Stage D summary:** `results/stage_d_confirm_summary.json`
- **Raw paired-root receipts (10,880 episodes, gzipped):** `results/stage_d_paired_root_receipts.jsonl.gz` (uncompressed SHA-256 `78704460ab7f6bc8a96336ecb6e14708555b543cfc6e66cfcd3745c853452379`)
- **Failure ledger:** `results/failure_ledger.json`
- **Goose/GDK recipe & smoke receipt:** `gdk_recipe.json`, `gdk_recipe.py`, `results/gdk_smoke_receipt.json` (10/10 episodes across all 5 families)
- **DataGoblin export & manifest:** `results/verifier_backed_training_candidates.jsonl` (100 records: 57 SAT certificates + 43 verified DRAT UNSAT proofs across all 5 families), `results/routing_eval_records.jsonl` (26 records including 11 `trusted_unsat_verdict_no_proof` + 2 explicit `UNKNOWN`), `results/verifier_backed_training_manifest.json`
- **BPD/TRMP matched-intervention audit:** `results/bpd_trmp_adapter_audit.json` (exact `l2_norm=0.35` across `active_bpd_direction`, `matched_norm_orthogonal_sham`, and `matched_norm_sign_flipped`; `100%` verdict consistency; `0` membrane bypasses; `native_bpd_trainer_checkpoint_executed=false`)

---

## Reproducibility Commands (Linux / WSL2 CPU-Only)

```sh
python3 -m venv .venv_trmp_gym01
.venv_trmp_gym01/bin/pip install numpy==2.5.5 scipy==1.18.1 scikit-learn==1.9.1 psutil==7.2.2 z3-solver==4.13.3.0 python-sat

cd research_gym/benchmarks/trmp_ldt_fallback
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Z3LIB=$(.venv_trmp_gym01/bin/python -c 'import z3, pathlib; print(pathlib.Path(z3.__file__).parent / "lib")')

# Stage A build & qualification
g++ -O3 -std=c++17 -shared -fPIC native.cpp -L"$Z3LIB" -Wl,-rpath,"$Z3LIB" -l:libz3.so -o native.so
.venv_trmp_gym01/bin/python -m unittest -v test_gym
.venv_trmp_gym01/bin/python gym.py --out gym_smoke.jsonl

# Stage B-E build, full test suite, and one-command GDK CPU smoke
g++ -O3 -std=c++17 -shared -fPIC native_ext.cpp -o native_ext.so
.venv_trmp_gym01/bin/python -m unittest -v test_extended_gym
.venv_trmp_gym01/bin/python gdk_recipe.py smoke --root-index 0

# Full Stage C-D campaign (max 3 workers, <6 GiB RAM) & Stage E export
.venv_trmp_gym01/bin/python run_campaign.py --dev-roots 10 --cal-tune-roots 6 --pilot-roots 60 --confirm-roots 16 --confirm-reps 2 --workers 3
.venv_trmp_gym01/bin/python datagoblin_export.py --out-dir results --max-per-root 25
```
