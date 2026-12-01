# TRMP-LDT-FALLBACK-GYM-02 — Closeout & Selective-Deliberation Redesign Report

**Repository:** `MoralityLabAI/HybridTRMLDT` (PR #55, branch `research/trmp-ldt-fallback-gym01-20261201`)  
**Research Provenance:** `MoralityLabAI/BPD` PR #219  
**Working Directory:** `research_gym/benchmarks/trmp_ldt_fallback/`  
**Compute Envelope:** CPU-only, max 3 workers (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`), peak process RSS `249.0 MiB` (estimated 3-worker aggregate `888.1 MiB` << `6 GiB` cap), total wall time `98.9 s`.  
**Custody & Seals:** `ARG-03-N` and reserved seeds `610000..610063` strictly untouched; GYM-01's 16 previously evaluated confirmation roots (`confirm_root_000..015`, seeds `8000000..8159999`) permanently reclassified as `exposed_frozen_policy_diagnostics` ([gym01_confirm_reclassification.json](results/gym01_confirm_reclassification.json)) and programmatically blocked from fresh confirmation reuse; fresh `confirm_v2` roots (`9000000+`) remain **100% sealed untouched** (`confirm_v2_roots_touched = 0`). Zero compute spent on phase hints or the previous unrestricted ridge VOI controller.

---

## Executive Closeout Summary

1. **Deployment Reference Frozen (`tuned_static`):** Public-bucket `tuned_static` is preserved as the default deployment policy across the gym, DataGoblin export, and Goose/GDK MCP recipe. Across 60 disjoint independent variance-reduced pilot roots (`1,500` formulas × `3` counterbalanced reps = `4,500` episodes/policy, `31,500` total live episodes, `0` verdict mismatches), `tuned_static` achieved **`7.477 ms`** mean CPU (`+3.65%` vs `direct_exact` `7.761 ms`, `47/60` root wins, 95% t-CI `[+2.40%, +5.26%]`, `p < 0.0001`), matching or outperforming even oracle `family_routed_static` (`7.518 ms`, `-0.55%` vs `tuned_static`).
2. **Hard EvalMath Preflight Gate Enforced:** `run_campaign.py` now hard-blocks confirmation execution whenever `evalmath_preflight()["decision"] != "READY_FOR_CONFIRMATION"` (`EvalMathPreflightBlockedError`). On GYM-02's variance-reduced 60-root × 3-rep pilot, EvalMath preflight reduced the calibrated 95%/95% sham floor **4.2×** (from `34.36%` in GYM-01 down to **`8.16%`**) and returned **`REDESIGN_OR_PILOT_ONLY`** (`reasons = ['target_below_mechanistic_variation_floor', 'confirmation_underpowered']`, `mean_pilot_effect = -0.97%`). Confirmation execution was **hard-blocked** (`confirmation_blocked = true`, `confirm_v2_roots_touched = 0`).
3. **Selective-Deliberation Redesign (`experimental_only`):** Defaulting fast structural regimes (`binary_heavy_cnf`, `mixed_wide_cnf`, `mixed_general_cnf`, `pure_3cnf_high`, `n < 96`) to `tuned_static` and decomposing deliberation into three separate models (conditional search success `P(solve | x_t)` ensemble, log-space continuation chunk cost, and log-space residual exact fallback cost ensemble) with conservative uncertainty thresholds eliminated GYM-01's `-8.87%` degradation down to **`-0.74%`** aggregate (`-0.97%` mean root effect; `7.532 ms` vs `7.477 ms` `tuned_static`, `7.509 ms` `matched_random_intervention`). Because `selective_deliberation` did not clear the `>= 5%` meaningful effect threshold or beat `matched_random_intervention`, it remains explicitly labeled **`experimental_only`** and is NOT promoted.
4. **Hardened DataGoblin CAS Export & Post-Serialization Replay:** `results/datagoblin_v2/` stores `237` content-addressed files (`472 KiB`) containing original canonical DIMACS CNF (`cas/cnf/*.cnf.gz`), complete SAT witnesses (`cas/sat/*.sat.json`), and complete untruncated DRAT proofs (`cas/drat/*.drat.gz`), strictly separating `display_excerpt` (`is_excerpt_only: true`) from authoritative proof artifacts and distinguishing verified terminal outcomes from optimal action labels (`is_optimal_action_label: false`). Independent post-serialization replay verified **100/100** CNFs, **57/57** complete SAT witnesses, and **43/43** complete DRAT proofs (**39,334 DRAT lines**) from disk with `0` errors.
5. **Goose/GDK Recipe & CI Qualified:** `gdk_recipe.py` / `gdk_recipe.json` default to `tuned_static` (`deployment_reference`), flag `selective_deliberation` as `experimental_only`, expose `trmp_fallback_replay_verify`, pass full MCP stdio JSON-RPC `2025-06-18` end-to-end qualification (including sealed-seed denial on `610010`), and pass **22/22** CI unit & integration tests (`test_gym` 6/6 + `test_extended_gym` 11/11 + `test_gym02_closeout` 5/5 in `6.45 s`).

---

## Variance-Reduced Pilot Evaluation (`pilot_v2`: 60 Disjoint Independent Roots × 3 Counterbalanced Reps)

Fixed solver configuration: `pysat_cadical195_drat` (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, single-threaded per worker, 3 workers max). Formula-averaged repeated timings aggregated per independent root (`4,500` episodes/policy, `31,500` episodes total, `0` verdict mismatches).

### Policy Summary Table

| Policy | Mean CPU (ms) | p50 (ms) | p95 (ms) | Mean Flips | Status |
|---|---:|---:|---:|---:|---|
| `sham_static_twin` | 7.462 | 2.001 | 35.237 | 692.2 | Timing sham control |
| **`tuned_static`** | **7.477** | **1.990** | **33.923** | 692.2 | **Deployment reference** |
| `matched_random_intervention` (`p_abort=0.0, p_extend=0.1458`) | 7.509 | 1.964 | 35.173 | 711.2 | Matched randomized control |
| `family_routed_static` | 7.518 | 2.033 | 35.367 | 1501.6 | Oracle-family static control |
| `selective_deliberation` | 7.532 | 2.029 | 35.032 | 745.8 | **Experimental only (blocked at preflight)** |
| `progress_control` | 7.749 | 2.299 | 35.865 | 4208.2 | Heuristic control |
| `direct_exact` | 7.761 | 2.217 | 33.955 | 0.0 | Exact-only baseline |

- **Controller overhead (`selective_deliberation`):** Fit CPU `1.938 s` + Calibration CPU `1.284 s` (`3.222 s` total across 20 dev/cal roots). Pilot interventions (`4,500` episodes): `3,420` fast-regime static dispatches (`none_static_dispatch`), `920` eligible no-intervention episodes, `160` `selective_extend`, `0` early aborts.

### Paired Independent-Root Comparisons (`n = 60` independent roots)

| Comparison | Aggregate Rel. Saving | 95% Paired Root t-CI | Root Wins | One-Sided `p` (>0) |
|---|---:|---|---:|---:|
| `tuned_static` vs `direct_exact` | **+3.65%** | `[+2.40%, +5.26%]` | **47 / 60** | `< 0.0001` |
| `selective_deliberation` vs `direct_exact` | +2.94% | `[+1.79%, +4.31%]` | 41 / 60 | `< 0.0001` |
| `selective_deliberation` vs `progress_control` | +2.80% | `[+0.31%, +4.31%]` | 40 / 60 | `0.0123` |
| `sham_static_twin` vs `tuned_static` | +0.21% | `[-1.07%, +1.12%]` | 26 / 60 | `0.4817` |
| `selective_deliberation` vs `family_routed_static` | -0.19% | `[-2.17%, +0.83%]` | 29 / 60 | `0.8131` |
| `selective_deliberation` vs `matched_random_intervention` | -0.31% | `[-1.63%, +0.94%]` | 28 / 60 | `0.7040` |
| `family_routed_static` vs `tuned_static` | -0.55% | `[-1.87%, +0.90%]` | 23 / 60 | `0.7577` |
| `selective_deliberation` vs `tuned_static` (primary) | **-0.74%** | `[-2.24%, +0.30%]` | 22 / 60 | `0.9347` |

### EvalMath Variance Reduction & Preflight Comparison (GYM-01 vs GYM-02)

| Metric | GYM-01 (Unrestricted Ridge VOI, 1 rep) | GYM-02 (Selective 3-Head, 3 counterbalanced reps) |
|---|---:|---:|
| Pilot independent roots (`q=0.95, conf=0.95`, rank=60) | 60 | 60 |
| Calibrated upper sham floor (`upper_sham_quantile`) | `34.36%` (`0.34364`) | **`8.16%`** (`0.081641`) *(4.2× lower)* |
| Mean pilot paired effect vs `tuned_static` | `-13.77%` | **`-0.97%`** |
| EvalMath Preflight Decision | `REDESIGN_OR_PILOT_ONLY` | `REDESIGN_OR_PILOT_ONLY` |
| Confirmation Execution | Executed (now reclassified exposed diagnostics) | **HARD-BLOCKED (`confirm_v2_touched = 0`)** |

---

## Artifacts & Verification Receipts

- Reclassification notice: `results/gym01_confirm_reclassification.json`
- GYM-02 frozen selective manifest: `results/gym02/frozen_selective_manifest.json`
- GYM-02 EvalMath preflight: `results/gym02/evalmath_preflight_gym02.json`
- GYM-02 pilot paired-root receipts (60 roots): `results/gym02/pilot_root_receipts_gym02.jsonl`
- GYM-02 campaign summary: `results/gym02/gym02_campaign_summary.json`
- GYM-02 GDK smoke receipt (`tuned_static`): `results/gym02/gdk_smoke_receipt_gym02.json`
- Hardened DataGoblin CAS export & manifest: `results/datagoblin_v2/verifier_backed_training_manifest.json`, `results/datagoblin_v2/verifier_backed_training_candidates.jsonl`, `results/datagoblin_v2/routing_eval_records.jsonl`, `results/datagoblin_v2/cas/`
- All GYM-01 artifacts preserved untouched: `results/stage_a_qualification.json`, `results/stage_d_confirm_summary.json`, `results/stage_d_paired_root_receipts.jsonl.gz`, `results/evalmath_preflight.json`, `results/frozen_controller_manifest.json`, `results/failure_ledger.json`, `RESULTS_GYM01.md`

---

## Reproducibility & CI Qualification Commands

```sh
cd research_gym/benchmarks/trmp_ldt_fallback
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
Z3LIB=$(python -c 'import z3, pathlib; print(pathlib.Path(z3.__file__).parent / "lib")')

g++ -O3 -std=c++17 -shared -fPIC native.cpp -L"$Z3LIB" -Wl,-rpath,"$Z3LIB" -l:libz3.so -o native.so
g++ -O3 -std=c++17 -shared -fPIC native_ext.cpp -o native_ext.so

# Full CI suite (22 tests: Stage A contracts + Stage B-E + GYM-02 closeout)
python -m unittest -v test_gym test_extended_gym test_gym02_closeout

# GYM-02 variance-reduced selective pilot + hard EvalMath preflight gate
python run_campaign.py --dev-roots 12 --cal-roots 8 --pilot-roots 60 --pilot-reps 3 --confirm-roots 16 --confirm-reps 3 --workers 3

# Hardened DataGoblin CAS export + independent post-serialization replay + GDK smoke
python datagoblin_export.py --out-dir results/datagoblin_v2 --max-per-root 25
python gdk_recipe.py replay-verify --export-dir results/datagoblin_v2
python gdk_recipe.py smoke --root-index 0
```
