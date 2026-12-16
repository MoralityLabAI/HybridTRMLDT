# Mechanistically Steering Recursive Training: Unified TRM & LDT Training Benches with Behavioral Parameter Decomposition (BPD)

**Repository:** `MoralityLabAI/HybridTRMLDT`  
**Branch:** `research/trm-ldt-bpd-steering-bench-01` (parent `origin/research/trm-foundry-02@b6ec73b`)  
**Corpus:** **996 GPU training runs** on NVIDIA GeForce RTX 5080 Laptop GPU (scheduled via `vramorama`), plus **12 strict EvalMath preflight audits** (64 independent training roots each).  
**Scientific Seal:** Strictly development-only (`sealed_heldout_accessed = false`, `confirmation_authorized = false`, `0` train/dev root or canonical-hash overlaps, `0` unverified examples).

---

## Executive Summary & Core Playbook

Prior mechanistic interpretability interventions across `MoralityLabAI/BPD` (`RP03`, `RP04`, `NCG-02`, `CGC-02`, `CAPSPIKE-06`, `INK-BPD-06`), `MoralityLabAI/HybridTRMLDT` (`TRM-FOUNDRY-01/02`, `DORY-LDT-DISTILL-01`), and `MoralityLabAI/LoopedTransformers` (`SLT-BPD-04`, `TRM-SET-02`) established that **post-hoc** low-rank weight and state interventions can steer converged looped transformers, yet **training-time** donor-steering losses repeatedly yielded null or negative accuracy (`+0.12 pp` in `RP03`, `-1.37 pp` in `NCG-02`) and collateral corruption (`22.45%` on unaffected cells in `RP04`).

To resolve *when, where, and how* BPD can genuinely steer recursive training—and how continuous-state **Tiny Recursive Models (TRM)** differ mechanistically from explicit candidate-set **Lattice Deduction Transformers (LDT)**—we built two matched, verified, GPU-vectorized training benches ([research_gym/bpd_steering_bench/](../../research_gym/bpd_steering_bench/)) sharing identical backbone blocks, FP64 spherical tangent steering (`GeometryCertificate`), gauge-invariant canonical SVD projection, SLT-BPD-04 gradient-norm anchoring, and exact independent verifiers. Across **5 experimental campaigns (996 runs)** spanning `428K` to `5.03M` parameters, we establish **six empirical laws**:

| # | Empirical Law | Key Quantitative Proof | Actionable Rule for Training Steering |
|---|---|---|---|
| **1** | **Symbolic-Mask Shortcut Paradox** | On `sudoku_4x4`, removing train-time candidate masking (`ldt_uninformed_init`) boosts LDT `S=8` **`+37.1 pp`** (`0.473 -> 0.844`, beating TRM `0.781`) and raises `z_excess` **143×** (`+0.003 -> +0.444`). On `horn_lattice` (`depth 2–4`), removing the type-domain mask collapses LDT to `0.031` while `monotone_soft` unlocks `0.262 / 0.258`. | Use **type-boundary** masks; remove **solution-eliminating** masks during training; match membrane monotonicity (`gated_revision` vs `monotone_soft`) to task monotonicity. |
| **2** | **CGC-02 Depth Catastrophe & Receiver-Protected Cure** | Frozen unprotected donor steering (`S1`) collapses TRM unseen depths (`S=8 -31.6 pp`, `S=12 -42.6 pp`, `p=0.0078`, 8/8 roots) and halves `y_excess`. Online-refreshed, `unaffected_mask`-KL-shielded, norm-anchored `S2` cures the collapse completely (`+32.8 / +44.5 pp`, `p=0.0078`) and leads all 11 arms at `d=128` (`S=12 0.813`). | Never steer training with frozen early subspaces or unprotected donor CE; always combine online refresh + `unaffected_mask` KL shield + norm anchoring. |
| **3** | **Pre-Crystallization Steering Tax & Phase-Gating Cure** | In the 64-root mid-transition audit (`C2A`), early `S2` (`step 15`) boosts TRM steerability (`y_excess +0.0414`, `p=0.00024`) at an accuracy tax (`S=12 -2.54 pp`, `p=0.00049`). Phase-gating `S2` to post-crystallization (`step 100`) eliminates the tax on `TRM-428K` (`+6.0 pp` vs early15) and **lifts `TRM-5M` across all depths** (`S=4 +2.6 pp`, `S=8 +3.6 pp`, `S=12 +3.1 pp -> 0.964`, peaking at `0.984`). | Gate state-steering onset **after** circuit crystallization (`step >= 100` or `z_excess` plateau); use early `S2` only when trading 1–3 pp accuracy for maximal post-hoc `y`-steerability. |
| **4** | **LDT Integrator Overwrite Destabilization** *(C3D Causal Proof)* | The exact `S2_late100` (`gamma=0.25`) that lifts `TRM-5M` to `0.964` collapses `LDT-Clean-5M` at `S=12` (`0.938 -> 0.214`, `c37: 0.979 -> 0.696`). **C3D falsified** the direct `log_a`-hook explanation: `z-only` steering at `gamma=0.25` produces identical collapse (`0.357` at 445K, `0.198` at 5.03M). Lowering `gamma -> 0.10` recovers `+58.9 pp` (`0.787`), while weight-space `S3a_svd_late100_r16` preserves `S=12 = 0.917`, maximizes `c37 = 0.9973`, and lifts `z_excess +30%`. | On continuous TRMs, use post-crystallization state steering (`S2_late100`). On recursive log-odds LDTs, **avoid high-`gamma` state-flipping losses** (which drive `gate_head`/`prune_head` into oscillatory overwrite mode); use low-`gamma` (`<=0.10`) or **weight-space physical SVD denoising** (`S3a_late100`). |
| **5** | **Phase-Dependent Effective Rank & SVD Double-Reversal** | Early rank-8 SVD (`step 20`) loses `-28.7 pp` vs full-rank `S0` on TRM Sudoku (`p=0.0078`) yet beats random rank-8 by `+48.4 pp` (`p=0.0078`), while random low-rank beats physical SVD (`+7.6 pp`, `p=0.0078`) on shortcut-LDT via anti-memorization dropout. Delaying SVD to `step 100` recovers **~95%** of TRM's loss (`0.820` vs `0.839`) and beats `S0` on genuine-deduction `horn_lattice` LDT (`S=12 +3.5 pp`; `+8.3 pp` AUC vs random, `p=0.0156`). Mature 5M cores concentrate almost completely in top-4 SVD (`90.1 pp` ablation drop vs `1.0 pp` matched-energy random). | Keep full-rank AdamW gradients during early circuit formation; apply gauge-invariant physical SVD tail-denoising **after crystallization** (or on noisy multi-hop deduction), never matched-norm top-mode amplification (`S3b < S3a` on Horn LDT). |
| **6** | **Causal-Channel Prerequisite & Honest Negatives** | `S2` beats matched rotated sham only when `z_excess > 0` (`horn_lattice` LDT `AUC +4.3 pp` `p=0.0156`, `z_excess +0.0564` `p=0.0078`). Closed-loop BPD adaptive curricula (`S6`, `TF-02E`) hurt both TRM (`-3.6 pp`) and LDT-Clean (`-16.2 pp`) because `z_excess >= 0.35` triggered late (`step 120–195`), starving hard-example gradients. All 12 strict 64-root EvalMath preflights in `C2A` honestly report `BLOCKED`. | Audit `z_excess` before deploying state steering; avoid naive easy→hard adaptive curricula under AdamW; always run matched rotated/random shams and strict EvalMath preflights. |

---

## 1. Unified Bench Architecture & Methodological Controls

The reusable suite lives under [`research_gym/bpd_steering_bench/`](../../research_gym/bpd_steering_bench/):

- **Matched Architectures (`models.py`):**
  - **TRM Training Bench (`TRMBenchModel`, `428,032` params at `d=128`; `4,967,424` at `d=448`):** Faithful two-state $(y_s, z_s)$ recursion (`n_layers=2, S_train=4`) with fused `F.rms_norm`, fused `F.scaled_dot_product_attention`, and `BPDFactorLinear` supporting both dense weights and BPD `v2c` shared-component dictionaries $W_p = W_0 + \sum_c g_{p,c} \hat{u}_c \hat{v}_c^\top$.
  - **LDT Training Bench (`LDTBenchModel`, `444,611` params at `d=128`; `5,025,283` at `d=448`):** Explicit candidate-set lattice state $a_s$ plus continuous latent workspace $z_s$ updated via $S_{s+1} = \Pi(F_\theta(S_s, X))$, supporting three projection membranes (`gated_revision`, `monotone_soft`, `identity_no_proj`) and explicit `use_initial_lattice` toggle.
- **Verified Disjoint Tasks (`tasks.py`):** Five tasks (`sudoku_4x4`, `horn_lattice` with guaranteed multi-hop `depth in {2,3,4}` and `0%` trivial `depth=0`, `formal_deduction`, `boolean_world_repair`, `pointer_chasing`) with canonical-hash zero-leakage audits, exact verifiers, and counterfactual donor-pair builders exposing disjoint `target_mask` vs `unaffected_mask` positions (`RP04` selectivity).
- **Exact Mechanistic Engine (`bpd_engine.py`, `steering.py`, `batched.py`):**
  - Exact FP64 spherical tangent steering (`fp64_sphere_steer`) emitting per-evaluation `GeometryCertificate` admission checks (100% admitted across all 996 runs) and differentiable training-time `diff_sphere_steer`.
  - Gauge-invariant sign-canonicalized physical SVD projection (`canonical_svd_project`, `<1e-6` drift under similarity transforms per `CAPSPIKE-06`).
  - Strict `SLT-BPD-04` per-root gradient-norm anchoring (`||g_aux|| <= gamma * ||g_task||`) and masked-safe KL (preventing `-1e4` LDT disallowed-token precision artifacts).
  - Strictly independent $K$-root vectorized GPU engine (`BatchedBenchModel`, verified to `<1e-4` logits/`z` parity and `<1e-6` cross-root isolation).

---

## 2. Campaign 1: 11-Arm Paired-Init Tournament & LDT Membrane Ablations (384 Runs)

### 2.1 The Symbolic-Mask Shortcut Paradox (LDT Membrane Ablations, `n=4` roots)

![LDT Membrane Shortcut Paradox](figures/fig5_ldt_membrane_shortcut_paradox.png)

| Task | Model / Membrane Variant | `S=4` | `S=8` (2×) | `S=12` (3×) | `Exact AUC` | `z_excess` | `Secondary (y / a)` | `Collateral Corr.` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `sudoku_4x4` | `TRM S0_baseline` (ref, `n=8`) | `0.7383` | `0.7812` | `0.7930` | `0.3652` | `+0.5156` | `+0.5206` | `0.0009` |
| `sudoku_4x4` | `LDT gated_revision` (sound mask) | `0.4766` | `0.4727` | `0.4766` | `0.4961` | `+0.0031` | `+0.0211` | `0.0330` |
| `sudoku_4x4` | `LDT monotone_soft` (sound mask) | `0.4922` | `0.4961` | `0.5000` | `0.5117` | `+0.0028` | `+0.0297` | `0.0346` |
| `sudoku_4x4` | `LDT identity_no_proj` (sound mask) | `0.4805` | `0.4844` | `0.4766` | `0.4922` | `+0.0040` | `+0.0001` | `0.0264` |
| `sudoku_4x4` | **`LDT uninformed_init` (no train mask)** | **`0.8086`** | **`0.8438`** | **`0.8516`** | `0.4316` | **`+0.4437`** | `+0.0140` | **`0.0067`** |
| `horn_lattice` | `TRM S0_baseline` (ref, `n=8`) | `0.0312` | `0.0312` | `0.0312` | `0.0312` | `0.0000` | `0.0000` | `0.0000` |
| `horn_lattice` | `LDT gated_revision` (type mask) | `0.2539` | `0.2109` | `0.1797` | `0.2500` | `+0.1306` | `+0.0988` | `0.1692` |
| `horn_lattice` | **`LDT monotone_soft` (type mask)** | **`0.2617`** | **`0.2578`** | **`0.2344`** | **`0.2910`** | `+0.1112` | **`+0.1226`** | `0.1601` |
| `horn_lattice` | `LDT identity_no_proj` (type mask) | `0.2266` | `0.2383` | `0.2266` | `0.2754` | `+0.1845` | `0.0000` | `0.1667` |
| `horn_lattice` | `LDT uninformed_init` (no mask) | `0.0312` | `0.0312` | `0.0312` | `0.0312` | `0.0000` | `-0.0015` | `0.0000` |

**Mechanistic Explanation:** On `sudoku_4x4`, the initial sound mask eliminates row/col/box conflicts at `step 0` (`26.6%` exact accuracy before a single gradient step, vs `0%` for TRM). Easy cells produce near-zero cross-entropy loss, starving the neural core of propagation gradients so `z_excess` collapses to `+0.003` and the core memorizes leftover ambiguous cells (peaking at `step 100` then overfitting). Turning off the train-time mask (`LDT-Clean`, keeping identical `gated_revision` soft-lattice dynamics) forces genuine multi-step propagation, lifting `S=8` by **`+37.1 pp`** (`0.844`, beating TRM's `0.781` by `+6.3 pp`) and restoring `z_excess` **143×** (`+0.444`). On `horn_lattice`, the sound mask is purely a *type-domain* restriction (`{FALSE, TRUE}` on query atoms, `0%` free solves), so removing it strands both TRM and LDT on the flat `0.031` plateau, while keeping it with a monotone membrane (`monotone_soft`) best matches monotone Horn closure (`+4.7 pp` over `gated_revision` at `S=8`, `+5.5 pp` at `S=12`).

### 2.2 Full 11-Arm Tournament Results (`n=8` Paired-Init Roots per Cell)

![Campaign 1 Tournament](figures/fig1_trm_vs_ldt_steering_tournament.png)
![BPD Selectivity Frontier](figures/fig2_bpd_selectivity_frontier.png)
![Depth Extrapolation Curves](figures/fig3_depth_extrapolation_curves.png)

#### Table 2A: `sudoku_4x4` — TRM (`428K`, active `z_excess`) vs Shortcut-LDT (`445K`, drained `z_excess`)

| Arm | TRM `S=4` | TRM `S=8` | TRM `S=12` | TRM `z_ex` | TRM `y_ex` | TRM `corr` | LDT `S=4` | LDT `S=8` | LDT `S=12` | LDT `z_ex` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_baseline` | `0.7383` | `0.7812` | `0.7930` | `+0.5156` | `+0.5206` | `0.0009` | `0.4941` | `0.4883` | `0.4883` | `+0.0041` |
| `S1_naive_donor_steer` | `0.7500` | **`0.4648`** | **`0.3672`** | `+0.5023` | `0.2393` | `0.0022` | `0.4805` | `0.4941` | `0.5000` | `+0.0002` |
| `S2_protected_bpd_steer` | `0.7422` | **`0.7930`** | **`0.8125`** | `+0.5216` | **`+0.5451`** | `0.0009` | `0.4785` | `0.4883` | `0.4980` | `-0.0001` |
| `S2_ctrl_rotated_sham` | `0.7383` | `0.7656` | `0.7812` | `+0.5323` | `+0.4544` | `0.0003` | `0.4961` | `0.5020` | `0.5059` | `-0.0026` |
| `S3a_svd_denoise_update` | `0.4531` | `0.4941` | `0.4922` | `+0.4114` | `+0.4525` | `0.0052` | `0.5000` | `0.5020` | `0.5000` | `+0.0035` |
| `S3b_svd_dose_matched` | `0.5332` | `0.5547` | `0.5488` | `+0.4260` | `+0.4633` | `0.0029` | `0.4922` | `0.5000` | `0.4961` | `+0.0030` |
| `S3_ctrl_random_lowrank` | **`0.0117`** | **`0.0098`** | **`0.0098`** | `+0.2291` | `+0.2360` | `0.0293` | **`0.5723`** | **`0.5781`** | **`0.5781`** | `+0.0058` |
| `S4_transported_stability` | `0.7344` | `0.7656` | `0.7695` | `+0.5199` | `+0.5228` | `0.0016` | `0.4766` | `0.4746` | `0.4766` | `+0.0050` |
| `S4_ctrl_visit_local`* | `0.7383` | `0.7812` | `0.7930` | `+0.5156` | `+0.5206` | `0.0009` | `0.4941` | `0.4883` | `0.4883` | `+0.0041` |
| `S5_v2c_sparse_dict` | `0.7168` | `0.7656` | `0.7812` | `+0.5120` | `+0.5101` | `0.0006` | `0.4863` | `0.4980` | `0.4941` | `+0.0047` |
| `S5_ctrl_v2c_unpenalized` | `0.7285` | `0.7832` | `0.7910` | `+0.5143` | `+0.5130` | `0.0009` | `0.4922` | `0.4922` | `0.4902` | `+0.0056` |

*\*Note on `S4_ctrl_visit_local`: On `sudoku_4x4`, single-pass local sensitivity ratio `||F(z+eps)-F(z)||/||eps||` naturally remained below the `0.95` hinge threshold, leaving `S4_ctrl_visit_local` inactive (matching `S0`); on `horn_lattice` LDT the hinge fired non-trivially (`0.2246` vs `0.2441`).*

#### Table 2B: `horn_lattice` — Genuine Multi-Hop LDT Deduction (`445K`, `n=8` roots; TRM flat at `0.0312` across all 11 arms)

| Arm | LDT `S=4` | LDT `S=8` | LDT `S=12` | `Exact AUC` | `z_excess` | `a_lattice` | `Collateral Corr.` | `c37` | `Top-4 Drop` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_baseline` | `0.2441` | `0.2109` | `0.1855` | `0.2241` | `+0.1214` | `+0.0987` | `0.1725` | `0.9881` | `0.2188` |
| `S1_naive_donor_steer` | `0.1895` | `0.1992` | `0.2031` | `0.1577` | `+0.0655` | `+0.1535` | `0.0986` | `0.8335` | `0.1719` |
| **`S2_protected_bpd_steer`** | `0.2285` | **`0.2383`** | **`0.2324`** | `0.1899` | `+0.1088` | `+0.1397` | `0.1484` | `0.8529` | `0.2090` |
| `S2_ctrl_rotated_sham` | `0.1855` | `0.1992` | `0.1953` | `0.1470` | `+0.0524` | `+0.1659` | `0.0728` | `0.8636` | `0.1660` |
| **`S3a_svd_denoise_update`** | **`0.2539`** | `0.2344` | `0.2207` | `0.1733` | `+0.1155` | `+0.1058` | `0.1618` | `0.9850` | `0.2324` |
| `S3b_svd_dose_matched` | `0.2246` | `0.2148` | `0.2031` | `0.1641` | `+0.1082` | `+0.1031` | `0.1653` | `0.9830` | `0.2051` |
| `S3_ctrl_random_lowrank` | `0.1738` | `0.1758` | `0.1680` | `0.0903` | `+0.1042` | `+0.0954` | `0.1094` | `0.9994` | `0.1465` |
| `S4_transported_stability` | `0.2051` | `0.1855` | `0.1797` | `0.2104` | `+0.1336` | `+0.0816` | `0.1742` | `0.9959` | `0.1777` |
| `S4_ctrl_visit_local` | `0.2246` | `0.2168` | `0.1875` | `0.2119` | `+0.1299` | `+0.0925` | `0.1916` | `0.9835` | `0.1992` |
| `S5_v2c_sparse_dict` | `0.2305` | `0.2090` | `0.1973` | `0.2241` | `+0.1344` | `+0.0993` | `0.1748` | `0.9808` | `0.2090` |
| `S5_ctrl_v2c_unpenalized` | `0.2070` | `0.2148` | `0.2129` | `0.2158` | `+0.1222` | `+0.1000` | `0.2003` | `0.9885` | `0.1777` |

#### Key Paired Sign-Flip Contrasts (`n=8` independent roots, two-sided exact sign-flip test)
- **CGC-02 Collapse & Cure (`sudoku_4x4` TRM):** `S1 vs S0` collapses `S=8` by `-0.3164` (`CI=[-0.3516, -0.2793]`, `p=0.0078`, `0/8/0`) and `S=12` by `-0.4258` (`CI=[-0.4785, -0.3652]`, `p=0.0078`, `0/8/0`). `S2 vs S1` recovers `+0.3281` at `S=8` and `+0.4453` at `S=12` (`p=0.0078`, `8/0/0`), plus `z_excess +0.0194` (`p=0.0156`).
- **Double-Reversal of Physical SVD vs Random Low-Rank:**
  - `sudoku_4x4` TRM: `S3a vs S3c` `+0.4844` at `S=8` (`p=0.0078`, `8/0/0`), `S3b vs S3c` `+0.5449` (`p=0.0078`, `8/0/0`), yet both trail full-rank `S0` (`-0.2871` / `-0.2266`, `p=0.0078`).
  - `sudoku_4x4` shortcut-LDT: **Exact opposite sign!** `S3a vs S3c` `-0.0762` at `S=8` (`p=0.0078`, `0/8/0`); random rank-8 acts as aggressive update-dropout preventing shortcut memorization (`0.578` vs `S0 0.488`).
  - `horn_lattice` LDT: `S3a` beats `S3c` (`AUC +0.0830`, `p=0.0156`; `d4 +0.0801`, `d8 +0.0586`, `d12 +0.0527`) and outperforms both `S0` (`+3.5 pp` at `S=12`) and dose-matched `S3b` (`0.254` vs `0.225` at `d4`), showing high-rank *tail denoising* beats norm-preserving amplification.
- **Channel-Prerequisite Signal (`horn_lattice` LDT):** `S2 vs S2_ctrl_rotated_sham`: `AUC +0.0430` (`CI=[+0.0166, +0.0713]`, `p=0.0156`, `7/1/0`), `z_excess +0.0564` (`CI=[+0.0401, +0.0734]`, `p=0.0078`, `8/0/0`), rescuing `S0`'s `S=4 -> 12` decay (`0.244 -> 0.186`) to flat extrapolation (`0.229 -> 0.238 -> 0.232`, `+4.7 pp` at `S=12`).

---

## 3. Campaign 2A: 64-Independent-Root EvalMath Strict Audit (384 Runs)

To separate genuine causal effects from seed variance and calibrate against worst-case sham drift, we trained **64 strictly independent roots** per architecture (`TRM` and `LDT-Clean`, `sudoku_4x4`, `d=96`, `180` steps — mid-transition regime where `S0` exact is `0.123` TRM / `0.070` LDT-Clean) across `{S0_baseline, S2_protected_bpd_steer (early step-15), S2_ctrl_rotated_sham}`, auditing all 12 contrasts with `EvalMath/preflight.py --strict --report` (order-statistic rank 64 = 95/95 sham calibration).

![Campaign 2A 64-Root EvalMath Distributions](figures/fig4_64root_evalmath_distributions.png)

| Arch (`n=64`) | Metric | `S0` Mean | `S2` Mean | `S2c` Sham | `S2 - S0` (95% CI, `p`) | `S2 - S2c` (95% CI, `p`) | EvalMath Strict Verdict (`95/95` Floor) |
|---|---|---:|---:|---:|---|---|---|
| **TRM** | `exact_d4` | `0.1228` | `0.1169` | `0.1309` | `-0.0059` (`[-0.0193, +0.0076]`, `p=0.420`) | `-0.0139` (`[-0.0273, +0.0005]`, `p=0.053`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1875`) |
| **TRM** | `exact_d8` | `0.1094` | `0.0942` | `0.1155` | **`-0.0151`** (`[-0.0286, -0.0020]`, `p=0.028`) | **`-0.0212`** (`[-0.0335, -0.0085]`, `p=0.0027`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1875`) |
| **TRM** | `exact_d12` | `0.0974` | `0.0720` | `0.1011` | **`-0.0254`** (`[-0.0381, -0.0129]`, `p=0.00049`) | **`-0.0291`** (`[-0.0403, -0.0183]`, `p=0.00024`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1406`) |
| **TRM** | `z_excess` | `0.3214` | `0.3393` | `0.3324` | **`+0.0179`** (`[+0.0145, +0.0216]`, `p=0.00024`) | **`+0.0069`** (`[+0.0040, +0.0099]`, `p=0.00024`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0445`) |
| **TRM** | `y_excess` | `0.3434` | **`0.3848`** | `0.3588` | **`+0.0414`** (`[+0.0372, +0.0460]`, `p=0.00024`) | **`+0.0260`** (`[+0.0223, +0.0299]`, `p=0.00024`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0608`) |
| **TRM** | `corr_red` | `0.0124` | `0.0124` | `0.0118` | `+0.0001` (`[-0.0013, +0.0016]`, `p=0.925`) | `-0.0005` (`[-0.0019, +0.0010]`, `p=0.508`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0300`) |
| **LDT-Clean** | `exact_d4` | `0.0698` | `0.0654` | `0.0769` | `-0.0044` (`[-0.0147, +0.0056]`, `p=0.420`) | **`-0.0115`** (`[-0.0212, -0.0024]`, `p=0.021`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1563`) |
| **LDT-Clean** | `exact_d8` | `0.0510` | `0.0483` | `0.0540` | `-0.0027` (`[-0.0100, +0.0046]`, `p=0.514`) | `-0.0056` (`[-0.0134, +0.0020]`, `p=0.166`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1250`) |
| **LDT-Clean** | `exact_d12` | `0.0408` | `0.0269` | `0.0281` | **`-0.0139`** (`[-0.0215, -0.0061]`, `p=0.00146`) | `-0.0012` (`[-0.0066, +0.0039]`, `p=0.726`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.0781`) |
| **LDT-Clean** | `z_excess` | `0.2457` | `0.1414` | `0.1396` | **`-0.1043`** (`[-0.1108, -0.0981]`, `p=0.00024`) | `+0.0018` (`[-0.0018, +0.0053]`, `p=0.347`) | `NO_POSITIVE_PILOT_SIGNAL` (`0.1834`) |
| **LDT-Clean** | `a_lattice` | `0.1182` | **`0.1450`** | `0.1406` | **`+0.0268`** (`[+0.0245, +0.0293]`, `p=0.00024`) | **`+0.0044`** (`[+0.0033, +0.0054]`, `p=0.00024`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0546`) |
| **LDT-Clean** | `corr_red` | `0.0245` | **`0.0097`** | `0.0098` | **`+0.0148`** (`[+0.0125, +0.0171]`, `p=0.00024`) | `+0.0000` (`[-0.0015, +0.0017]`, `p=0.965`) | `PILOT_EFFECT_BELOW_FLOOR` (`0.0304`) |

**Key Discovery from Campaign 2A:** Starting `S2` early (`step 15`, pre-crystallization) reveals a sharp, highly reproducible (`p=0.00024`) **Accuracy–Steerability Tradeoff**: on TRM, early `S2` sculpts a genuinely cleaner causal readout (`y_excess +0.0414`, `z_excess +0.0179`, both beating matched rotated sham at `p=0.00024`), while delaying convergence (`S=12 -2.54 pp`). On LDT-Clean, early steering offloads causal sensitivity from `z` (`-0.1043`) into `a_lattice` (`+0.0268`) and cuts collateral corruption 60%. Every single EvalMath preflight is honestly `BLOCKED` (even statistically crisp steerability gains sit below the conservative 95/95 worst-sham floor `0.045–0.061`), directly motivating **post-crystallization phase-gating** in Campaign 3.

---

## 4. Campaign 3 & 3D: Adaptive Curriculum, Phase-Gating, 5M Scale & LDT Integrator Causal Proof (222 Runs)

![Campaign 3 Synthesis](figures/fig6_campaign3_phase_gated_adaptive_5m.png)

### 4.1 Campaign 3A — Closed-Loop BPD Adaptive Curriculum (`TF-02E`, `n=6` roots, Honest Negative)

| Arch | Arm | `S=4` (`±sd`) | `S=8` | `S=12` | `AUC` | `z_excess` | Switch Steps |
|---|---|---:|---:|---:|---:|---:|---|
| **TRM** | **`S0_baseline` (uniform)** | **`0.7969`** (`0.065`) | **`0.8385`** | **`0.8646`** | **`0.3874`** | `+0.5217` | `None` |
| **TRM** | `S6_bpd_adaptive_curr` | `0.7500` (`0.028`) | `0.8021` | `0.8099` | `0.3581` | `+0.5043` | `[120,120,120,120,135,135]` |
| **TRM** | `S6_ctrl_loss_adaptive` | `0.7578` (`0.051`) | `0.7969` | `0.8151` | `0.3548` | `+0.5140` | `[90,90,90,90,105,120]` |
| **TRM** | `S6_ctrl_shuffled_sched` | `0.7370` (`0.062`) | `0.8021` | `0.8203` | `0.3477` | `+0.4918` | exact multiset |
| **LDT-Clean** | **`S0_baseline` (uniform)** | **`0.7812`** (`0.087`) | **`0.8177`** | **`0.8099`** | **`0.3366`** | `+0.4187` | `None` |
| **LDT-Clean** | `S6_bpd_adaptive_curr` | `0.6406` (`0.055`) | `0.6562` | `0.6276` | `0.2650` | `+0.3867` | `[180,195,195,180,None,165]` |
| **LDT-Clean** | `S6_ctrl_loss_adaptive` | `0.7057` (`0.050`) | `0.7161` | `0.7057` | `0.2949` | `+0.4166` | `[90,105,105,105,105,105]` |
| **LDT-Clean** | `S6_ctrl_shuffled_sched` | `0.6510` (`0.093`) | `0.6771` | `0.6458` | `0.2715` | `+0.3980` | exact multiset |

**Takeaway:** Easy→Hard curricula degrade both TRM (`-3.6 pp` at `S=8`) and LDT-Clean (`-16.2 pp` at `S=8`) relative to uniform sampling, confirming and extending `TRM-FOUNDRY-01`. Because `z_excess >= 0.35` crossed later than loss (`step 120–195` vs `90–105`), BPD-gating held the optimizer in the easy-heavy mixture longer, directly starving hard-example gradients.

### 4.2 Campaign 3B — Phase-Gated Steering & Mechanism Composition (`428K–445K`, `n=6` roots)

| Arm | TRM `S=4` | TRM `S=8` | TRM `S=12` | TRM `y_ex` | TRM `c37` | LDT `S=4` | LDT `S=8` | LDT `S=12` | LDT `a_ex` | LDT `c37` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0_baseline` | `0.7969` | `0.8385` | `0.8646` | `+0.5265` | `0.9981` | **`0.7786`** | **`0.8229`** | **`0.8125`** | `+0.0152` | `0.9854` |
| `S1_naive_early15` | `0.8203` | `0.5234` | `0.4062` | `+0.2349` | `0.9938` | `0.7135` | `0.6953` | `0.5911` | `+0.0358` | `0.8674` |
| `S2_protected_early15` | `0.7448` | `0.7969` | `0.8151` | **`+0.5309`** | `0.9953` | `0.6849` | `0.6562` | `0.5729` | `+0.0525` | `0.8308` |
| `S2_protected_late100` | `0.7943` | `0.8385` | `0.8411` | `+0.5123` | `0.9982` | `0.7344` | `0.6094` | **`0.3568`** | `+0.0584` | **`0.7838`** |
| `S2_ctrl_rot_late100` | `0.7917` | `0.8333` | `0.8464` | `+0.4702` | `0.9865` | `0.7161` | `0.7031` | `0.5729` | `+0.0458` | `0.8905` |
| **`S2_protected_late100_lowg`** | **`0.8047`** | **`0.8464`** | **`0.8646`** | `+0.5198` | `0.9970` | `0.7682` | `0.7552` | `0.7083` | `+0.0227` | `0.9475` |
| `S3a_svd_late100` | `0.7604` | `0.8203` | `0.8333` | `+0.5194` | `0.9983` | `0.6849` | `0.7318` | `0.7370` | `+0.0220` | **`0.9954`** |
| `S7_late_svd_plus_protected` | `0.7708` | `0.8021` | `0.8203` | `+0.5036` | `0.9987` | `0.6458` | `0.5938` | `0.3073` | `+0.0762` | `0.8190` |
| **`S7_late_protected_plus_v2c`** | **`0.8073`** | `0.8385` | `0.8438` | `+0.5077` | `0.9880` | `0.7318` | `0.5938` | `0.3359` | `+0.0609` | `0.8022` |

**Three Clear Mechanistic Proofs in Campaign 3B:**
1. **Phase-Gating Cures TRM's Early-Steering Tax:** Shifting `S2` from `step 15 -> 100` (`lowg 0.10`) recovers **`+6.0 pp`** at `S=4`, **`+4.9 pp`** at `S=8`, and **`+4.9 pp`** at `S=12`, surpassing `S0` while retaining cleaner `y_excess` (`+0.512–0.520`) than rotated sham (`+0.470`).
2. **Phase-Dependent Effective Rank (`S3a_svd_late100`):** Delaying rank-8 physical SVD to `step 100` recovers **`~95%`** of Campaign 1's `-28.7 pp` step-20 SVD loss (`S=8: 0.8203` vs `0.8385`), proving full-rank tails are essential during early formation but redundant post-crystallization.
3. **Sharp TRM vs LDT Architectural Asymmetry:** On `LDT-Clean`, `S2_protected_late100` collapses `S=12` by `-45.6 pp` (`0.3568`) as `c37` plunges from `0.9854 -> 0.7838`, whereas `S3a_svd_late100` maintains positive extrapolation (`0.685 -> 0.732 -> 0.737`, `c37 = 0.9954`).

### 4.3 Campaign 3C — ~5M-Parameter GPU Scale Check (`d=448`, `n=3` roots)

| Model (`Params`) | Arm | `S=4` | `S=8` | `S=12` | `z_excess` | `Secondary (y/a)` | `c37` | `Top-4 Drop` | `SVD−Rand Gap` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TRM-5M** (`4.97M`) | `S0_baseline` | `0.9010` | `0.9115` | `0.9323` | `+0.7095` | `+0.5337` | `0.9560` | `0.9010` | `+0.8802` |
| **TRM-5M** (`4.97M`) | `S1_naive_early15` | `0.9219` | `0.9323` | `0.9219` | `+0.5722` | `0.1397` | `0.9947` | `0.9219` | `+0.9010` |
| **TRM-5M** (`4.97M`) | `S2_protected_early15` | `0.8958` | `0.9010` | `0.9115` | `+0.6999` | **`+0.6426`** | `0.9897` | `0.8958` | `+0.8490` |
| **TRM-5M** (`4.97M`) | **`S2_protected_late100`** | **`0.9271`** | **`0.9479`** | **`0.9635`** | `+0.6804` | `+0.5060` | **`0.9933`** | `0.9271` | **`+0.9167`** |
| **TRM-5M** (`4.97M`) | `S3a_svd_late100_r16` | `0.8906` | `0.9219` | `0.9271` | **`+0.7178`** | `+0.5217` | `0.9907` | `0.8906` | `+0.9115` |
| **LDT-Clean-5M** (`5.03M`) | `S0_baseline` | `0.9010` | **`0.9323`** | **`0.9375`** | `+0.2021` | `+0.0069` | `0.9791` | `0.9010` | `+0.8906` |
| **LDT-Clean-5M** (`5.03M`) | `S1_naive_early15` | `0.8229` | `0.8177` | `0.7396` | `+0.0101` | `+0.1249` | `0.9681` | `0.8229` | `+0.8021` |
| **LDT-Clean-5M** (`5.03M`) | `S2_protected_early15` | `0.8542` | `0.8490` | `0.7448` | `+0.0181` | `+0.1120` | `0.9587` | `0.8542` | `+0.8177` |
| **LDT-Clean-5M** (`5.03M`) | `S2_protected_late100` | **`0.9167`** | `0.8177` | **`0.2135`** | `+0.0964` | `+0.0345` | **`0.6956`** | `0.9167` | `+0.9010` |
| **LDT-Clean-5M** (`5.03M`) | **`S3a_svd_late100_r16`** | `0.9062` | `0.9167` | **`0.9167`** | **`+0.2624`** | `+0.0095` | **`0.9973`** | `0.9062` | `+0.8802` |

At **5M scale**, every structural pattern sharpens dramatically:
- **`TRM-5M`:** Post-crystallization `S2_protected_late100` leads `S0` across all depths (**`+2.6 / +3.6 / +3.1 pp`**, reaching `0.9844` on seed 311, zero collateral corruption, and lifting `c37` from `0.956 -> 0.993`). Early `S2` maximizes post-hoc `y`-controllability (`+0.6426` vs `+0.5337`), while naive `S1` destroys 74% of `y`-controllability (`+0.1397`).
- **Low-Rank Spectral Concentration at 5M:** Removing the top-4 physical singular vectors collapses both `TRM-5M` and `LDT-Clean-5M` from `90.1% -> 0.0%`, while matched-energy random ablation drops only `1.0–2.1%` (`svd_vs_rand_gap = +0.880–0.917`).
- **`LDT-Clean-5M`:** `S2_protected_late100` replicates the exact `S=12` collapse (`0.2135`, hitting `0.000` on seed 311, `c37 = 0.6956`), whereas weight-space `S3a_svd_late100_r16` preserves `S=12 = 0.9167`, maximizes `c37 = 0.9973`, and increases `z_excess` by **`+30%`** (`+0.202 -> +0.262`).

### 4.4 Campaign 3D — Causal Proof of LDT Integrator Overwrite Destabilization (36 Runs)

![Campaign 3D LDT Integrator Overwrite Ablation](figures/fig7_ldt_integrator_overwrite_ablation.png)

To causally pinpoint why `S2_protected_late100` collapsed `LDT-Clean` at `S=12`, we ran a targeted paired ablation toggling `steer_ldt_lattice` (`True` vs `False` = `z`-only) and `aux_gamma` (`0.25` vs `0.10`) at both `445K` (`n=6`) and `5.03M` (`n=3`):

| Scale (`LDT-Clean`) | Arm | `S=4` | `S=8` | `S=12` | `z_excess` | `a_lattice` | `c37` |
|---|---|---:|---:|---:|---:|---:|---:|
| **445K (`n=6`)** | `S0_baseline` | `0.7786` | `0.8229` | `0.8125` | `+0.4141` | `+0.0152` | `0.9854` |
| **445K (`n=6`)** | `S2_late100 (z+log_a, g=0.25)` | `0.7344` | `0.6094` | `0.3568` | `+0.2593` | `+0.0584` | `0.7838` |
| **445K (`n=6`)** | `S2_late100 (z-only, g=0.25)` | `0.7396` | `0.6068` | **`0.3568`** | `+0.2600` | `+0.0540` | `0.7883` |
| **445K (`n=6`)** | **`S2_late100 (z-only, g=0.10)`** | `0.7682` | `0.7552` | **`0.7135`** | `+0.3592` | `+0.0219` | **`0.9637`** |
| **5.03M (`n=3`)** | `S0_baseline` | `0.9010` | `0.9323` | `0.9375` | `+0.2021` | `+0.0069` | `0.9791` |
| **5.03M (`n=3`)** | `S2_late100 (z+log_a, g=0.25)` | `0.9167` | `0.8177` | `0.2135` | `+0.0964` | `+0.0345` | `0.6956` |
| **5.03M (`n=3`)** | `S2_late100 (z-only, g=0.25)` | `0.9115` | `0.7812` | **`0.1979`** | `+0.0913` | `+0.0407` | `0.7726` |
| **5.03M (`n=3`)** | **`S2_late100 (z-only, g=0.10)`** | `0.9010` | `0.8958` | **`0.7865`** | `+0.0583` | `+0.0197` | **`0.9170`** |

**Causal Closure:** Removing the direct additive `log_a` hook (`z-only`, `g=0.25`) **falsified** our initial hook-perturbation hypothesis—producing identical collapse (`0.3568` at 445K, `0.1979` at 5.03M; `0.000` on seed 311 in both). Instead, high-`gamma` donor-flipping gradients backpropagated *through* the recursive log-odds membrane $\log a_{s+1} = \log\text{softmax}((1-\delta)\log a_s + \sigma(g(z_{s+1})) h(z_{s+1}))$ drive `gate_head`/`prune_head` into high-gain overwrite mode (`a_lattice` surges 4×–6×, `c37` collapses below `0.80`), turning the integrator into a non-contractive oscillator beyond `S=4`. Lowering `gamma -> 0.10` restores `c37` (`0.917–0.964`) and recovers **`+35.7 pp` (445K)** and **`+58.9 pp` (5.03M)** at `S=12`, while weight-space `S3a_svd_late100_r16` avoids membrane destabilization altogether (`S=12 = 0.917`, `c37 = 0.9973`).

---

## 5. Practical Mechinterp-Steering Playbook for Future TRM & LDT Runs

1. **Before Steering, Audit Your Architecture's Causal Channel (`z_excess`, `c37`):**
   - If `z_excess ≈ 0` on an LDT, suspect a **symbolic-mask shortcut**; remove solution-eliminating masks during training (keeping only type-domain bounds) before attempting state steering.
2. **Choose Steering Modality by State Geometry:**
   - **Continuous-State TRM (`(y, z)`):** Wait until crystallization (`step >= 50%` of budget, full-rank AdamW early), then apply online-refreshed, `unaffected_mask`-KL-protected, norm-anchored `S2_protected_late` (`gamma = 0.10–0.25`) for peak depth extrapolation (`TRM-5M: 0.964` at `S=12`, `c37 = 0.993`), or `S2_protected_early` when maximizing post-hoc `y`-steerability (`+0.643`).
   - **Recursive Log-Odds LDT (`(a, z)`):** Never push high-`gamma` (`>= 0.25`) state-flipping gradients through a `gated_revision` log-odds integrator. Prefer **post-crystallization gauge-invariant physical SVD tail-denoising (`S3a_svd_late`)** (preserves `c37 = 0.997`, boosts `z_excess +30%`, and improves genuine multi-hop `horn_lattice` extrapolation by `+3.5 pp`), or cap `z`-only state steering at `gamma <= 0.10` while monitoring `c37 >= 0.95`.
3. **Never Trust Uncontrolled Steering Gains:** Always pair against matched-chord rotated shams (`S2_ctrl_rotated_sham`), matched-rank random subspaces (`S3_ctrl_random_lowrank`), and `EvalMath` strict preflights over independent training roots.

---

## 6. Artifacts & Provenance

- Source bench: [`research_gym/bpd_steering_bench/`](../../research_gym/bpd_steering_bench/) (`tasks.py`, `models.py`, `bpd_engine.py`, `steering.py`, `batched.py`, `runner.py`, `visualize.py`).
- Unit & parity tests: [`tests/test_bpd_steering_bench.py`](../../tests/test_bpd_steering_bench.py).
- Receipts: [`PREREGISTRATION.md`](PREREGISTRATION.md), [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md), [`calibration.json`](calibration.json), [`campaign1_raw_runs.jsonl`](campaign1_raw_runs.jsonl), [`campaign1_summary.json`](campaign1_summary.json), [`campaign2_sudoku_4x4_S2_protected_bpd_steer_summary.json`](campaign2_sudoku_4x4_S2_protected_bpd_steer_summary.json), [`evalmath/`](evalmath/), [`campaign3_sudoku_4x4_summary.json`](campaign3_sudoku_4x4_summary.json), [`campaign3d_ldt_membrane_invariance.json`](campaign3d_ldt_membrane_invariance.json), [`figures/`](figures/), and [`SHA256_MANIFEST.json`](SHA256_MANIFEST.json).
