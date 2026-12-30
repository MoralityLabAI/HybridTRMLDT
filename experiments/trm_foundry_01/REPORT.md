# TRM-FOUNDRY-01: Small Recurrent Model Training and Longitudinal Mechanistic Atlas

**Date:** 2026-12-11  
**Repository / Branch:** `MoralityLabAI/HybridTRMLDT` (`research/trm-foundry-01`)  
**Runtime:** CPU-only (`torch==2.15.0+cpu`, `cuda_available=False`, `CUDA_VISIBLE_DEVICES=""`), Intel Core i5-11400H (6 physical / 12 logical cores), 23.77 GiB host RAM, executed independently alongside the active RTX 3050 `THETA-03` run (`~1.39 GiB` sibling RSS; host available RAM maintained at `~10.0 GiB`, strictly above the `2.0 GiB` OS reserve).  
**Local Checkpoint Storage (Outside Git):** `E:\trm-foundry-01\{checkpoints,activations,influence}` with immutable SHA-256 manifests tracked under `experiments/trm_foundry_01/manifests/`.  
**Sealed Confirmation Policy:** All `heldout_sealed` rosters are SHA-256 locked in `receipts/phase0_hardware_scaling.json` and remained **strictly unopened (`sealed_heldout_accessed = false`)** throughout this development laboratory campaign.

---

## Executive Summary & Claim-Level Evidence Verdicts

TRM-FOUNDRY-01 established a reusable, CPU-only 5–20M Tiny Recursive Model (TRM) training laboratory (`research_gym/trm_foundry/`) and executed an end-to-end longitudinal mechanistic campaign spanning hardware calibration, an 18-arm training recipe tournament, a 19-arm multi-seed data curation tournament across two reasoning tasks (`sudoku_4x4` and `pointer_chasing`) with explicit controls, parameter-matched architecture comparisons, converged longitudinal training at **436K, 5.06M, 7.06M, and 12.10M** parameters, 2D `(checkpoint x recursion)` trace atlases, FDN-06 spherical BPD causal interventions across 8 checkpoints, step-level counterfactual minibatch replays + TinyLoRA decompositions, and strict EvalMath preflight auditing.

| Claim / Finding | Quantitative Result | EvalMath Evidence Class |
|---|---|---|
| **Two-state `(y, z)` TRM separation outperforms single-state tied Transformer & GRU at matched params/FLOPs** | `faithful_trm` (`436K`): **`0.8281`** exact (`0.9805` cell) vs `tied_transformer` (`436K`): `0.1562` (`+67.2 pp`) vs `gru_recurrent` (`445K`): `0.0156` (Sudoku 4x4, 250 steps, 64 unseen grids) | `suggestive observational` (single seed dev comparison; awaiting multi-seed confirmation) |
| **Latent reasoning state `z` carries a clean, specific causal channel with low sham susceptibility** | Foundry-5M step 350 (`n = 64` independent dev roots, 3 matched-chord random shams/root): `patch_z_only` mean bounded donor shift **`+0.9655`** vs 95th-pct sham floor **`0.1071`**; strict EvalMath preflight **`READY_FOR_CONFIRMATION` (`exit=0`)** | `READY_FOR_REVIEW` (prospective confirmation ready; sealed split untouched) |
| **Answer state `y` steering has high donor transfer but high random-sham vulnerability** | `patch_y_only` mean **`+0.9936`**, 95th-pct sham floor **`0.5910`**; `patch_yz_both` **`+0.9958`**, sham floor **`0.7909`**; EvalMath strict preflight `BLOCKED` (`TARGET_BELOW_EFFECT_FLOOR` at target `0.20`) | `suggestive observational` / `power-limited` against sham floor |
| **Causal `(y, z)` circuitry emerges 50+ steps *before* exact full-board accuracy rises** | Foundry-5M exact acc = `0.0000` at steps `0, 10, 25, 50` before jumping to `0.7500` (step 100) & `0.9844` (step 175), yet `patch_yz` / `patch_z` already reach `0.329 / 0.186` at step 10 and `0.906 / 0.684` at step 50 | `suggestive observational` (longitudinal developmental finding) |
| **Mature 5M solver concentrates in top-4 weight singular vectors (`6.9%` energy)** | Step 350 `r4_top_svd` ablation collapses exact acc `0.9375 -> 0.0000` (`96.0%` cell corruption), while removing the *exact same* `6.9%` (or `15.4%` at `r=16`) Frobenius energy from random subspaces causes **`0.0000` exact drop** | `suggestive observational` (exact matched-energy ablation on dev panel) |
| **Single-step optimizer updates are strongly low-rank (TinyLoRA `r=4..8`)** | At steps `10, 50, 150`, TinyLoRA `rank-4` recovers `87%–93%` of actual full-rank loss reduction (`-0.1186/-0.1311`, `-0.0159/-0.0171`, `-0.0205/-0.0235`) vs matched-dose random `~0.0000` | `suggestive observational` (step-level causal replay) |
| **Curriculum sorting (`C1`/`C2`) and blank-token intermediate targets (`C6`) underperform controls on Sudoku 4x4** | `C1_curriculum_easy_to_hard` (`0.5078`) trails `C1_ctrl_shuffled` (`0.6250`); `C6_intermediate_exact` (`0.2734`) beats `C6_ctrl_shuffled_intermediate` (`0.0000`) but trails `C6_ctrl_repeated_final` (`0.6406`) | `suggestive observational` (2-seed matched-init development finding) |
| **`C3_balanced_skills` vs `C0_uniform` narrows near ceiling at 5M scale** | At 436K (`200` steps), `C3` beat `C0` on both seeds (`0.6563` vs `0.6406`); at 5.06M (`350` steps, matched init), `C0` (`0.9375`, 60/64) edged `C3` (`0.9219`, 59/64); EvalMath strict preflight `NO_POSITIVE_PILOT_SIGNAL` (`exit=2`) | `refuted` / `power-limited` for 5M superiority at `n=64` |
| **All 7 verified task generators & canonical isomorphism anti-leakage audits** | 0 root overlaps, 0 canonical-hash overlaps, 0 unverified examples across all 8 split families | `exact finite domain` (deterministic software verification) |

---

## 1. Hardware Calibration, CPU Economics, and 5M–20M Scaling

![CPU Hardware Calibration and 5M-20M Scaling](figures/fig1_hardware_and_scaling.png)

### 1.1 Thread Scaling & THETA-03 Coexistence

Starting strictly from 2 CPU threads (`torch.set_num_threads(2)`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`), `scheduler.py::benchmark_cpu_threads` benchmarked `foundry_5m` (`batch=16, L=16`) while monitoring the active sibling `THETA-03` RTX 3050 run (`PID 3284` + `PID 6772`, `~1,388 MB` combined RSS):

| Threads | `foundry_5m` ms/step | Steps/sec | Host CPU % (incl. THETA-03) | Host Free RAM (GiB) | Contended (`>82%`)? |
|---:|---:|---:|---:|---:|---|
| 2 | `769.1` | `1.30` | `45.3%` | `~10.1` | No |
| **4 (Selected)** | **`591.2`** | **`1.69`** | **`66.8%`** | **`~10.1`** | **No** |
| 6 | `531.0` | `1.88` | `83.9%` | `~10.0` | **Yes (capped)** |

The resource-aware scheduler automatically selected **4 threads** (yielding `+30%` throughput over 2 threads while keeping host CPU below the `82%` contention ceiling so THETA-03 never starved). An early engineering profiling pass also uncovered that polling `psutil.process_iter(["cmdline"])` every 0.5 s from a Python guard thread incurred a `~2.7x` Windows WMI/GIL slowdown (`1435 ms` vs `530 ms/step`); throttling sibling scans to 15 s while keeping 2 s fast RSS/available-RAM checks eliminated the overhead completely.

### 1.2 Exact Trainable Parameter Registry & Forward/Backward Throughput (`L=16`, `batch=16`)

| Registered Model | Architecture Family | `d_model` | `ffn_dim` | Target Budget | Actual Trainable Params | Budget Delta | ms/step (4 thr) | Ex/sec | Peak Inc. RSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eng_micro` | `faithful_trm` | 64 | 192 | 120,000 | `124,033` | `+3.36%` | — | — | — |
| `eng_small` | `faithful_trm` | 128 | 352 | 430,000 | `436,481` | `+1.51%` | `91.4` | `175.1` | `0.1 MB` |
| `eng_small_ldt` | `ldt_hybrid` | 128 | 352 | 430,000 | `444,673` | `+3.41%` | — | — | — |
| `eng_small_tied` | `tied_transformer` | 128 | 352 | 430,000 | `436,353` | `+1.48%` | — | — | — |
| `eng_small_gru` | `gru_recurrent` | 128 | 640 | 430,000 | `444,929` | `+3.47%` | — | — | — |
| **`foundry_5m`** | `faithful_trm` | 448 | 1240 | 5,000,000 | **`5,061,505`** | `+1.23%` | `594.8` | `26.9` | `51.7 MB` |
| `foundry_5m_ldt` | `ldt_hybrid` | 448 | 1240 | 5,000,000 | `5,090,177` | `+1.80%` | — | — | — |
| `foundry_5m_tied` | `tied_transformer` | 448 | 1240 | 5,000,000 | `5,061,057` | `+1.22%` | — | — | — |
| `foundry_5m_gru` | `gru_recurrent` | 448 | 2176 | 5,000,000 | `5,055,233` | `+1.10%` | — | — | — |
| **`foundry_7m`** | `faithful_trm` | 544 | 1392 | 7,000,000 | **`7,060,033`** | `+0.86%` | `816.3` | `19.6` | `97.9 MB` |
| **`foundry_12m`** | `faithful_trm` | 704 | 1880 | 12,000,000 | **`12,098,945`** | `+0.82%` | `1,363.2` | `11.7` | `192.6 MB` |
| **`foundry_20m`** | `faithful_trm` | 896 | 2488 | 20,000,000 | **`20,043,521`** | `+0.22%` | `2,163.9` | `7.4` | `423.8 MB` |

On Sudoku 9x9 (`L = 81`, `batch = 4`), `eng_small` ran at `159.4 ms/step` (`25.1 ex/s`) and `foundry_5m` at `748.9 ms/step` (`5.3 ex/s`), confirming feasibility for future 9x9 scaling studies.

---

## 2. Architecture Audit, Engineering Discoveries, and Family Comparison

### 2.1 Critical Early Engineering Diagnostics (Preserved)

Three real engineering bugs/phenomena surfaced and were resolved before freezing results:
1. **Input-to-state variance mismatch (`x` vs `y, z`):** In the initial draft without `input_norm`, problem embedding `x = token_emb + pos_emb` had RMS `~0.028` while `y` and `z` exited `SharedRecursiveNet.out_norm` (`RMSNorm`) at RMS `1.0`, giving `x` only a `~1:70` variance share inside `x + y + z` and causing flat chance collapse (`cell = 0.2674`). Adding `self.input_norm = RMSNorm(d_model)` to `embed_problem` restored `1:1:1` variance balance and immediately jumped `cell_acc` to `0.727` at 120 steps and `0.987` at 300 steps.
2. **Full-board vs blank-only Sudoku supervision:** Masking out given cells during cross-entropy while scoring full-board given preservation in the exact verifier drove `exact_acc` to `0.0000`; supervising the full board (matching Jolicoeur-Martineau 2025's TRM Sudoku setup) resolved this cleanly.
3. **Duplicate evaluation depth bug on `R11_sup_steps_2`:** Passing `eval_depths=(1, 2, rec.supervision_steps)` produced `(1, 2, 2)`, double-counting depth 2 (`1.1250`). Fixed by deduplicating `depths` and asserting `0.0 <= exact_acc <= 1.0` in `engine.py`, verified with a regression test in `tests/test_trm_foundry.py`, and cleanly re-running `R11_sup_steps_2` (`0.5625` exact).

### 2.2 Parameter-Matched Architecture Comparison (Sudoku 4x4, `250` steps, Frozen `R14_full_bptt`)

| Model | Architecture Family | Params | Dataset | Dev Exact | Dev Cell | Depth 1 -> 4 -> 6 |
|---|---|---:|---|---:|---:|---|
| **`eng_small`** | **`faithful_trm`** | `436,481` | `C6_intermediate_exact` | **`0.8281`** | **`0.9805`** | — |
| `eng_small_ldt` | `ldt_hybrid` | `444,673` | `C6_intermediate_exact` | `0.4844` | `0.9277` | — |
| `eng_small_ldt` | `ldt_hybrid` | `444,673` | `C3_balanced_skills` | `0.5469` | `0.9414` | `0.578 -> 0.547 -> 0.547` |
| `eng_small_tied` | `tied_transformer` | `436,353` | `C6_intermediate_exact` | `0.1562` | `0.8428` | — |
| `eng_small_gru` | `gru_recurrent` | `444,929` | `C6_intermediate_exact` | `0.0156` | `0.7148` | — |

**Key finding:** Holding the shared Transformer block `SharedRecursiveNet`, parameter budget (`~436K`), and recursive forward evaluations strictly equal, removing the two-state `(y, z)` factorization (`faithful_trm` $\to$ `tied_transformer`) drops exact solve rate by **`-67.2 percentage points`** (`0.8281 -> 0.1562`). Hard `-1e4` LDT output masking (`ldt_hybrid`) conflicted with `C6` blank-token targets (`0.4844`) and improved on `C3` (`0.5469`), yet still trailed unconstrained `faithful_trm` during gradient training because clamping excluded logits eliminates negative-class contrast gradients.

---

## 3. Section 4 Training Recipe Tournament

![Training Recipe Tournament](figures/fig2_recipe_tournament.png)

All 18 recipes were evaluated on `eng_small` (`436,481` params) from **identical initial weights (`seed=42`)** for `200` optimizer steps on `sudoku_4x4` (`n_dev = 64` disjoint unseen solution grids):

| Recipe | Key Variation | Dev Exact | Dev Cell | Violations | Ex/sec | Steps/sec | Peak RSS | Adaptive Halt (Ex / Steps) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`R14_full_bptt` (Frozen)** | **Full BPTT across `S=4` steps** | **`0.6875`** | **`0.9512`** | **`1.41`** | `128.1` | `4.00` | `103.5 MB` | `0.6719 / 3.64` |
| `R05_microbatch64_accum1` | Batch size 64 | `0.6094` | `0.9424` | `1.91` | `135.6` | `2.12` | `271.7 MB` | `0.5781 / 2.47` |
| `R11_sup_steps_2` | `S=2` supervision steps | `0.5625` | `0.9385` | `2.12` | `228.2` | `7.13` | `127.9 MB` | `0.5625 / 1.84` |
| `R03_warmup_0` | No warmup | `0.4844` | `0.9297` | `2.34` | `126.1` | `3.94` | `144.2 MB` | `0.4688 / 3.66` |
| `R09_inner_n1` | `n_inner=1` | `0.4688` | `0.9160` | `2.64` | `179.6` | `5.61` | `106.6 MB` | `0.4688 / 4.00` |
| `R07_grad_clip_05` | `grad_clip=0.5` | `0.3906` | `0.9072` | `3.20` | `56.0` | `1.75` | `138.1 MB` | `0.3906 / 4.00` |
| `R00_baseline_tc1_trunc` | Baseline (`lr=2e-3, S=4, trunc`) | `0.2969` | `0.8789` | `4.25` | `126.9` | `3.97` | `131.8 MB` | `0.2969 / 4.00` |
| `R04_microbatch16_accum2` | `mb=16, accum=2` | `0.2969` | `0.8789` | `4.25` | `104.0` | `3.25` | **`64.0 MB`** | `0.2969 / 4.00` |
| `R16_fixed_halting` | Halting loss disabled | `0.2656` | `0.8906` | `4.06` | `127.2` | `3.97` | `104.1 MB` | `0.2656 / 4.00` |
| `R06_bf16_autocast` | CPU BF16 autocast | `0.2500` | `0.8721` | `4.50` | **`43.9`** | `1.37` | `138.5 MB` | `0.2500 / 4.00` |
| `R10_inner_n4` | `n_inner=4` | `0.2188` | `0.8662` | `4.77` | `77.5` | `2.42` | `247.4 MB` | `0.2188 / 4.00` |
| `R15_ema_098` | EMA decay `0.98` | `0.1875` | `0.8213` | `6.03` | `124.0` | `3.88` | `111.5 MB` | `0.1875 / 4.00` |
| `R12_sup_steps_6` | `S=6` supervision steps | `0.1094` | `0.8203` | `5.94` | `85.2` | `2.66` | `175.8 MB` | `0.1094 / 6.00` |
| `R02_lr_high_4e3` | `lr=4e-3` | `0.0469` | `0.7588` | `7.41` | `127.0` | `3.97` | `138.6 MB` | `0.0469 / 4.00` |
| `R08_grad_clip_none` | No gradient clipping | `0.0312` | `0.7725` | `8.31` | `114.4` | `3.57` | `149.4 MB` | `0.0312 / 4.00` |
| `R13_trm_nograd_burnin_tc2` | `t_cycles=2` (1 no-grad + 1 grad) | `0.0312` | `0.7148` | `10.80` | `103.0` | `3.22` | `106.7 MB` | `0.0312 / 4.00` |
| `R17_rlt_feedback` | RLT damping `eta=1/(D-u)` | `0.0312` | `0.7207` | `9.03` | `115.8` | `3.62` | `109.5 MB` | `0.0312 / 4.00` |
| `R01_lr_low_5e4` | `lr=5e-4` | `0.0156` | `0.7256` | `11.19` | `127.2` | `3.98` | `135.5 MB` | `0.0156 / 4.00` |

**Training recipe lessons:**
- **Full BPTT across `S=4` outer steps (`R14`)** more than doubled exact solve over truncated outer BPTT (`0.6875` vs `0.2969`) at virtually identical wall speed (`128.1` vs `126.9 ex/s`) and lower RSS (`103.5 MB`), because gradients directly shape how `z` encodes multi-step information for later `y` refinements.
- **Gradient clipping is non-negotiable** (`0.2969` at clip `1.0`, `0.3906` at clip `0.5`, collapse to `0.0312` without clipping).
- **Microbatching + accumulation (`R04`)** reproduced `R00` to 4 decimal places (`0.2969` exact, `0.8789` cell) while cutting peak RSS in half (`64.0 MB` vs `131.8 MB`) — directly enabling our lean 5M–12M runs (`mb=16, accum=2`).
- **FP32 beats emulated CPU BF16 by `2.9x`** (`126.9` vs `43.9 ex/s`) on Intel Tiger Lake (no AVX-512 BF16 hardware).
- **Width-scaled LR for 5M–12M:** A 30-step Foundry-5M probe (`d_model=448`) confirmed `lr=8e-4` outperformed `2e-3` and `4e-4` (`loss 0.5980` vs `0.6195 / 0.6228`, first exact solves by step 30); accordingly we scaled LR to `8e-4` (5M), `7e-4` (7M), and `5.5e-4` (12M).

---

## 4. Verified Reasoning Datasets & Anti-Leakage Audit

Deterministic generators, exact independent verifiers, and intermediate computational state extractors were implemented and verified across all 7 families (`sudoku_4x4`, `sudoku_9x9`, `pointer_chasing`, `maze_solving`, `boolean_world_repair`, `modular_arithmetic`, `storyworld_transitions` reusing `CoupledStoryworldEnv`, and `formal_deduction`).

**Live anti-leakage catches (Section 5):** During Phase 0 dataset scaling (`n_train = 1024`), our canonical-hash leakage auditor caught **two genuine subtle collisions** prior to training:
1. A 1-example digit-relabeling isomorphism collision on `sudoku_4x4` between `train` and `acquisition_pool` despite disjoint solution grids.
2. A 1-example birthday-paradox collision on `pointer_chasing` (`N=8`) between `train` and `dev_eval`.

Enforcing disjoint canonical-hash modulo buckets across all 5 splits (`train: [0,50)`, `acquisition_pool: [50,65)`, `dev_diagnostic: [65,75)`, `dev_eval: [75,88)`, `heldout_sealed: [88,100)`) on top of disjoint root ranges mathematically eliminated both exact and relabeling overlaps (`0` root overlaps, `0` canonical-hash overlaps, `0` unverified examples across all 8 audited task sets).

---

## 5. Section 6 Data Curation Tournament & Controls

![Curation Policies and Architecture Families](figures/fig3_curation_and_architecture.png)

Using the frozen `R14_full_bptt` recipe, matched initial weights per seed (`seeds = [42, 137]`), and equalized compute (`76,800` recursive forward passes on Sudoku 4x4; `115,200` on Pointer Chasing):

### 5.1 Sudoku 4x4 Curation Leaderboard (2-Seed Mean +/- SD, `n_dev = 64` Disjoint Grids)

| Curation Arm | Role | Mean Exact | SD | Delta vs `C0` | Mean Cell | Unique Roots | Supervised Labels |
|---|---|---:|---:|---:|---:|---:|---:|
| **`C3_balanced_skills`** | Stratified skill coverage | **`0.6562`** | `0.0663` | **`+0.0156`** | **`0.9478`** | 112 | 16,384 |
| `C0_uniform` | Uniform baseline | `0.6406` | `0.0663` | `+0.0000` | `0.9414` | 112 | 16,384 |
| `C6_ctrl_repeated_final` | Control (supervision count) | `0.6406` | `0.0663` | `+0.0000` | `0.9414` | 112 | 65,536 |
| `C8_novelty_diversity` | Farthest-point diversity | `0.6328` | `0.0111` | `-0.0078` | `0.9331` | 112 | 16,384 |
| `C1_ctrl_shuffled` | Control (identical multiset) | `0.6250` | `0.0884` | `-0.0156` | `0.9404` | 112 | 16,384 |
| `C9_adaptive_student` | Separate `acquisition_pool` | `0.5859` | `0.0994` | `-0.0547` | `0.9297` | 136 | 16,384 |
| `C1_curriculum_easy_to_hard` | Easy -> Hard curriculum | `0.5078` | `0.0331` | `-0.1328` | `0.9253` | 112 | 16,384 |
| `C6_intermediate_exact` | Exact naked-single waves | `0.2734` | `0.0331` | `-0.3672` | `0.8706` | 112 | 65,536 |
| `C4_error_repair` | 50% near-complete repairs | `0.2109` | `0.0111` | `-0.4297` | `0.8345` | 112 | 16,384 |
| `C2_hard_first` | Hard -> Easy curriculum | `0.1172` | `0.0331` | `-0.5234` | `0.8423` | 112 | 16,384 |
| `C6_ctrl_shuffled_intermediate` | Control (corrupted states) | `0.0000` | `0.0000` | `-0.6406` | `0.6680` | 112 | 65,536 |

### 5.2 Pointer Chasing Curation (`N=8`, hops `2..5`, sparse 1-token loss, `300` steps, 2 seeds)

Chance accuracy is `1/8 = 0.1250`. Under sparse 1-token algorithmic supervision at 300 steps, models sit near the pre-grokking threshold: `C4_error_repair` (`0.1719 +/- 0.0000`) slightly led `C1_ctrl_shuffled` (`0.1562`), `C5_counterfactual_pairs` (`0.1562`), `C0_uniform` (`0.1406`), `C6_intermediate_exact` (`0.1406`), `C6_ctrl_repeated_final` (`0.1406`), `C1_curriculum_easy_to_hard` (`0.1250`), and `C6_ctrl_shuffled_intermediate` (`0.1094`). Scaling Foundry-5M to 250 steps on Pointer Chasing (`C4_error_repair`) likewise reached `0.1719` (`hard 5-hop = 0.2500`), confirming that sparse single-token supervision is far less sample-efficient per optimizer step than dense 16-cell constraint satisfaction.

### 5.3 What the Scientific Controls Proved

1. **Curriculum ordering hurts AdamW TRM optimization:** `C1_curriculum_easy_to_hard` (`0.5078`) trailed its *exact identical-multiset* shuffled control `C1_ctrl_shuffled` (`0.6250`) by `-11.7 pp`, and `C2_hard_first` collapsed to `0.1172`. Monotonic difficulty sorting induces non-stationary minibatch drift.
2. **Intermediate supervision decomposition:** `C6_intermediate_exact` (`0.2734`) beat corrupted intermediates `C6_ctrl_shuffled_intermediate` (`0.0000`) decisively, proving exact intermediate solver states carry real information — *yet* lagged `C6_ctrl_repeated_final` (`0.6406`) because supervising blank token `0` on un-deduced cells at steps `0..2` forces the answer state `y` to suppress candidate digits early instead of maintaining soft posteriors.

---

## 6. Scaling Trajectory (436K -> 5M -> 7M -> 12M) & 2D Learning Atlas

![2D Longitudinal Learning Atlas](figures/fig4_2d_learning_atlas.png)

### 6.1 Converged Scaling Results on Sudoku 4x4 (`n_dev = 64` Disjoint Unseen Grids)

| Run | Params | Steps | Dev Exact | Dev Cell | Depth `1 -> 2 -> 4 -> 6` | Easy / Med / Hard | Wall Time | Peak RSS |
|---|---:|---:|---:|---:|---|---|---:|---:|
| `eng_small` (`C3`) | `436,481` | 200 | `0.7031` | `0.9522` | — | — | `51s` | `132 MB` |
| **`foundry_5m` (`C3`)** | **`5,061,505`** | 350 | **`0.9219`** | `0.9834` | `0.891 -> 0.891 -> 0.922 -> 0.922` | `1.00 / 1.00 / 0.762` | `776s` | `387 MB` |
| **`foundry_5m` (`C0`, matched init)** | **`5,061,505`** | 350 | **`0.9375`** | **`0.9844`** | `0.906 -> 0.922 -> 0.938 -> 0.938` | `1.00 / 1.00 / 0.810` | `767s` | `485 MB` |
| **`foundry_7m` (`C3`)** | **`7,060,033`** | 250 | **`0.9062`** | `0.9775` | `0.875 -> 0.906 -> 0.906 ->` **`0.938`** | `1.00 / 1.00 / 0.714` | `698s` | `758 MB` |
| **`foundry_12m` (`C3` pilot)** | **`12,098,945`** | **120** | **`0.8750`** | `0.9727` | `0.797 -> 0.828 -> 0.875 ->` **`0.891`** | `1.00 / 0.964 / 0.667` | `569s` | `1,085 MB` |

**Scaling findings:**
- **Sample efficiency scales strongly with width:** `foundry_12m` hits **`0.8750` exact in just `120` steps** (vs `0.7031` for `436K` at `200` steps), and both `foundry_7m` (`0.906 -> 0.938`) and `foundry_12m` (`0.875 -> 0.891`) exhibit clean **zero-shot depth extrapolation** from trained depth `S=4` to unseen depth `S=6`!
- **Sharp phase transition & spectral crystallization in `foundry_5m` (`C3`):**
  - Steps `0 -> 50`: `dev_exact = 0.0000`, `cell_acc` rises `0.000 -> 0.734` (copying givens & local frequency priors), while mean weight **`stable_rank` plunges from `132.45` (step 0) $\to$ `68.51` (step 25) $\to$ `51.93` (step 50)** as `sigma1` climbs `0.951 -> 1.599`.
  - **Step `50 -> 100`:** Exact solve explodes `0.0000 -> 0.7500` on `dev_eval` (`0.8542` on diagnostic panel with `+4.17 pp` genuine reasoning progress from recursion step `0 -> 3`).
  - **Step `175`:** Peak `dev_eval` exact accuracy hits **`0.9844` (`63/64` unseen grids!, `cell = 0.9971`)**, jumping from `0.8594` (depth 1) $\to$ `0.9062` (depth 2) $\to$ `0.9844` (depth 4 & 6) — a **`+12.5 pp` recursive reasoning gain**!
  - **Steps `250 -> 350`:** Diagnostic panel hits `1.0000` at step 250 (`+4.17 pp` recursion recovery, `0.00%` corruption), then by step 350 the 5M network largely amortizes 4x4 Sudoku into step 0 (`0.891 -> 0.922` on dev, `0.979 -> 0.979` on diagnostic) while `stable_rank` settles at `41.78`.

---

## 7. BPD Longitudinal Causal Instrumentation (Foundry-5M)

![Longitudinal BPD Causal Instrumentation](figures/fig5_bpd_longitudinal_causality.png)

Across all 8 saved full checkpoints (`0, 10, 25, 50, 100, 175, 250, 350`) of `foundry_5m_s4_C3_balanced_skills`, we ran FDN-06 exact FP64 spherical tangent steering (`geometry_all_admitted = True`, radius error `< 1e-4`) on **`n = 64` independent disjoint-grid dev root pairs** against 3 equal-chord random orthogonal tangent sham seeds per root:

| Step | Dev Exact | `patch_y` (`sham_y`) | `patch_z` (`sham_z`) | `patch_yz` (`don_exact`) | `pca_y / z` Eff. Rank | Grad Eff. Rank | Cross-Ckpt Basis Cos (`y / z`) | Transported `y / z` Causal Shift |
|---:|---:|---|---|---|---|---:|---|---|
| `0` | `0.0000` | `0.015 (-0.000)` | `0.007 (-0.000)` | `0.017 (0.000)` | `47.4 / 38.4` | `2.75` | — | — |
| **`10`** | **`0.0000`** | **`0.304` (`0.012`)** | **`0.186` (`0.007`)** | `0.329 (0.000)` | `40.5 / 33.7` | `4.46` | — | — |
| **`25`** | **`0.0000`** | **`0.687` (`0.075`)** | **`0.504` (`0.036`)** | `0.731 (0.000)` | `27.3 / 28.2` | `3.83` | `10->25: 0.79 / 0.85` | `0.709 / 0.547` |
| **`50`** | **`0.0000`** | **`0.865` (`0.251`)** | **`0.684` (`0.092`)** | `0.906 (0.000)` | `25.0 / 27.4` | `5.59` | `25->50: 0.81 / 0.85` | `0.870 / 0.725` |
| `100` | `0.7500` | `0.957 (0.284)` | `0.851 (0.063)` | `0.972 (0.719)` | `66.9 / 63.3` | `4.45` | `25->100: 0.64 / 0.71` | `0.965 / 0.893` |
| `175` | `0.9844` | `0.983 (0.285)` | `0.918 (0.027)` | `0.989 (0.969)` | `55.0 / 61.1` | `2.11` | `50->175: 0.64 / 0.67` | `0.985 / 0.934` |
| `250` | `0.8750` | `0.986 (0.269)` | `0.937 (0.022)` | `0.990 (0.859)` | `51.2 / 60.9` | `2.45` | `50->250: 0.60 / 0.66` | `0.987 / 0.954` |
| `350` | `0.9219` | `0.994 (0.272)` | **`0.966` (`0.018`)** | `0.996 (0.922)` | `35.3 / 50.5` | `4.32` | `100->350: 0.73 / 0.79` | `0.994 / 0.975` |

### Key Mechanistic Findings

1. **Causal circuits precede accuracy emergence by >50 steps:** At steps `10`, `25`, and `50`, exact solve is `0.0000`, yet `patch_z_only` and `patch_y_only` already transfer `+0.684` and `+0.865` donor margin shift (far above matched random shams). Notably, activation effective rank first **compresses** (`47.4 -> 25.0` at step 50) as the given-copying scaffold forms, then **expands sharply** (`25.0 -> 66.9` at step 100) right when the full constraint-propagation circuit turns on (`exact 0.00 -> 0.75`), before re-compressing (`35.3`) as the mature solver crystallizes!
2. **Causal dissociation between `z` (reasoning workspace) and `y` (readout state):** As the model matures (`step 50 -> 350`), random orthogonal perturbations in **`z`** become *progressively more benign* (`sham_z` drops from `0.0924` $\to$ **`0.0184`**, 95th-pct worst sham `0.1071`), while donor-directed steering in `z` rises to **`+0.9655`** — clearing strict EvalMath preflight (`READY_FOR_CONFIRMATION`, `exit=0`). By contrast, direct random rotations of `y` remain disruptive (`sham_y = 0.272`, 95th-pct `0.5910`) because `y` feeds directly into `lm_head`.
3. **Functional survival across coordinate drift:** Even as the top-8 activation PCA subspace rotates (`principal_cos = 0.60` from step `50 -> 250`), projecting step 250's donor delta onto step 50's frozen 16-dim PCA subspace preserves full causal transfer (`y = 0.987`, `z = 0.954`).
4. **Extreme top-rank weight concentration (`run_weight_svd_ablation`):** At step `350` (`clean_exact = 0.9375`), ablating only the **top-4 singular vectors** of the shared recursive weights (`6.91%` of Frobenius energy) collapses exact accuracy to **`0.0000`** (`96.04%` cell corruption), whereas removing the **identical `6.91%` energy** — or even **`15.37%` energy at `rank=16`** — along norm-matched random subspaces yields **`0.9375` exact (`0.0000` drop, `0.00%`–`0.20%` cell corruption)**!

---

## 8. Section 10 Step-Level Influence, TinyLoRA, and Counterfactual Minibatch Replays

![Step-Level Influence and Counterfactual Replays](figures/fig6_step_influence_replay.png)

We captured exact pre-step weights, post-step weights ($\Delta W = W_{\text{after}} - W_{\text{before}}$), AdamW state, gradients, and minibatch identities at Foundry-5M steps `10, 50, 150, 250`:

| Step (`base loss / exact`) | Actual $\Delta W$ `dloss` | Grad-Aligned `dloss` (`cos`) | Top-1 PCA `dloss` (`cos`) | Random Sham `dloss` | TinyLoRA `r=1 / r=4 / r=8` `dloss` (`r=4` energy) | Best Replay Batch (`dloss` / `dex` / `rec-cor`) |
|---|---:|---:|---:|---:|---|---|
| `10` (`1.151 / 0.000`) | `-0.13112` | `-0.08531` (`0.31`) | `-0.06661` (`0.61`) | `-0.00001` | `-0.0515 / -0.1186 / -0.1298` (`77.8%`) | `easy_only` (`-0.1334`, `+0.005` cell) |
| `50` (`0.597 / 0.000`) | `-0.01714` | `-0.01275` (`0.23`) | `-0.01168` (`0.51`) | `-0.00006` | `-0.0139 / -0.0159 / -0.0168` (`60.1%`) | `uniform_random` (`-0.0181`, `+14.3%` net rec) |
| **`150`** (`0.159 / 0.833`) | **`-0.02355`** | `-0.00495` (`0.29`) | **`-0.02470`** (`0.46`) | `+0.00014` | `-0.0138 / -0.0205 / -0.0225` (`52.3%`) | **`hard_only`** (`-0.0192`, **`+4.17 pp` exact**, `0.00%` cor) |
| `250` (`0.0005 / 1.000`) | `+0.00004` | `-0.00004` (`0.24`) | `+0.00003` (`0.46`) | `+0.00000` | `+0.00001 / +0.00007 / +0.00011` (`53.3%`) | Plateau (reinforcement only) |

**Curation feedback insight for DataGoblin:**
1. **Stage-dependent example value:** Counterfactual replays from the *exact same checkpoint and optimizer state* show that **early in training (step 10)**, `easy_only` batches produce the cleanest loss drop (`-0.1334`, lowest corruption `1.2%` vs `9.2%` for `hard_only`), whereas **during active circuit refinement (step 150)**, **`hard_only` and `uniform_random` batches drive `+4.17 pp` exact-solve gains with `0.00%` cell corruption**, while over-simplified `error_repair` batches *damage* exact accuracy (`-4.17 pp`).
2. **AdamW momentum decouples $\Delta W$ from instantaneous gradients (`cos = 0.23–0.31`)**, yet **`TinyLoRA r=4..8` captures 87%–99% of every active step's diagnostic loss reduction**, confirming that circuit acquisition occurs inside a low-rank update subspace even in a 5M-parameter dense network!

---

## 9. EvalMath Strict Preflight Audit & Reproducibility

All four strict preflights (`EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --strict --report`) on `n = 64` independent disjoint-grid dev roots (`order_statistic_rank = 64`, achieving 95% confidence on the 95th-percentile sham bound):

| Preflight ID | Unit (`n_units`) | Observed Mean | 95th-Pct Sham Floor | Planned Target | Strict Exit | Verdict | Gate |
|---|---|---:|---:|---:|---:|---|---|
| **`bpd_z_only_causal_margin`** | Disjoint 4x4 grid (`64`) | **`+0.9655`** | **`0.1071`** | `0.20` | **`0`** | **`READY_FOR_CONFIRMATION`** | **`READY_FOR_REVIEW`** |
| `bpd_y_only_causal_margin` | Disjoint 4x4 grid (`64`) | `+0.9936` | `0.5910` | `0.20` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` |
| `bpd_yz_causal_margin` | Disjoint 4x4 grid (`64`) | `+0.9958` | `0.7909` | `0.20` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` |
| `curation_5m_vs_c0` | Disjoint 4x4 grid (`64`) | `-0.0156` | `1.0000` | `0.15` | `2` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` |

### Scope, Limitations, and Future Work
- **4x4 Sudoku finite group caveat:** Although all 288 complete 4x4 grids were partitioned disjointly with zero root or canonical-hash overlap, the 4x4 Sudoku state space is finite (`12` digit-relabeling equivalence classes). Extending longitudinal 5M–20M training to `sudoku_9x9` (`L=81`) and longer-horizon `pointer_chasing` (`1,000+` steps) is the immediate next milestone once GPU or multi-session CPU budgets are allocated.
- **Sealed cohorts preserved:** `heldout_sealed` SHA-256 rosters remain completely untouched (`confirmation_authorized = false`). Reviewing the frozen protocol for `bpd_z_only_causal_margin` (which passed strict EvalMath preflight with `approx_worlds_for_80pct_power = 6`) is the sole candidate ready for independent confirmation authorization.
- **DataGoblin export:** Open-development training episodes (`27` rows), `model_fit_manifest.json`, and `datagoblin_adaptive_policy.json` are exported with SHA-256 receipts under `experiments/trm_foundry_01/datagoblin_export/`.
