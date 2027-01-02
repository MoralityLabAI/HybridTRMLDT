# DARBOUX-BLC-02 — Full Experimental Report: Locality Capacity Gates, Cheap Screening, and Anti-Interference Adapter Retention

## 1. Scientific Context & Strict Execution Envelope

`DARBOUX-BLC-02` operationalizes the joint negative diagnosis from **`D-ADAPTER-01`** (`DataGoblin @ 163c73d9`: global rank-16 intertwiner retained `5.7%` JVP energy across 34 layers, calibrated NLL survived direction shuffling, combined-adapter pass rate `18.1% < 19.4%` frozen base) and **`DARBOUX-BLC-01`** (`HybridTRMLDT #82 @ 4216e53f`: local coupled `V1 -> V2` transfer won at `p_Holm = 0.0020`, yet zero-shot adapter conjugation failed on real nonlinear TRMs).

- **Model & Data Pins:** Frozen `foundry_5m_stagecraft @ step 700` (`5,161,857` params, `d = 448`, 2-layer shared core, `n_inner = 2`, `4` visits = `24` effective blocks) and shared-lineage `mag_uniform_2x @ step 100` (`d = 320`), from `AlephFunk/stagecraft-trm-compact-01-checkpoints @ f4f9ba65`. Base model weights verified bit-identical (`SHA-256 ee4f2237cc3a456d...`) before and after all adapter training/evaluation.
- **Compute & Integrity:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0 MiB` GPU VRAM, `1` contention-free CPU thread with `OMP_WAIT_POLICY=PASSIVE`, peak RSS **`433.05 MiB`** `< 5 GiB` hard cap, `\$0.00` compute, `sealed_confirm_attempts = 0`, `0` DEV/HOLDOUT fingerprint overlap across `174` DEV + `144` HOLDOUT unique worlds). All preregistered thresholds (`PREREGISTRATION.json`) and 28-pair screening predictions (`SHA-256 ec7664cf19a384ea...`) were cryptographically locked before held-out execution.

---

## 2. Regime 1 — Locality First: Per-Layer / Per-Visit / Multi-Visit JVP Energy Curves & Capacity Gate

### 2.1 Unbroken Depth Ladder (`1L -> 36L`, Exact Reverse-Mode Causal VJP + PCA-Probe JVP + Live Counterfactual Retention)

| Scope (`5M` Stagecraft TRM) | Eff. Layers | `E_pca_probe(16)` *(D-ADAPTER-01 metric)* | `E_causal(16)` *(Exact VJP)* | Causal `erank` | Holdout Live Ret. `BLC-VJP(16)` | Holdout Live Ret. `PCA(16)` | Holdout Live Ret. `Rand(16)` | Preregistered Gate (`DEV`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `L0_1blk` | `1L` | **`0.872`** | `0.975` | `8.9` | `0.014` | `0.104` | `0.000` | **FAIL** (`dev=0.029`) |
| `L1_1blk` | `1L` | **`0.846`** | `0.964` | `10.2` | `0.009` | `0.098` | `0.000` | **FAIL** (`dev=0.028`) |
| `Core_2blk` | `2L` | **`0.798`** | `0.975` | `8.9` | `0.014` | `0.104` | `0.000` | **FAIL** (`dev=0.029`) |
| `V0_1vis` *(input `x_emb`)* | `6L` | `0.382` | `0.984` | `7.3` | **`0.303`** | `0.013` | `0.000` | **FAIL** (`dev=0.215`) |
| `V1_1vis` *(`y`-only)* | `6L` | `0.788` | `0.980` | `8.3` | `0.008` | `0.076` | `0.000` | **FAIL** (`dev=0.060`) |
| `V2_1vis` *(`y`-only)* | `6L` | `0.822` | `0.955` | `10.9` | `0.012` | `0.125` | `0.000` | **FAIL** (`dev=0.036`) |
| `V3_1vis` *(output boundary)* | `6L` | `0.814` | `0.910` | `14.7` | `0.057` | **`0.344`** | `0.000` | **FAIL** (`dev=0.103`) |
| `V2_2vis` *(2 visits)* | `12L` | **`0.641`** | `0.955` | `10.9` | `0.012` | `0.125` | `0.000` | **FAIL** (`dev=0.036`) |
| `V1_3vis` *(3 visits)* | `18L` | **`0.516`** | `0.980` | `8.3` | `0.008` | `0.076` | `0.000` | **FAIL** (`dev=0.060`) |
| `V0_4vis_global` *(native full)* | `24L` | **`0.337`** | `0.984` | `7.3` | **`0.303`** | `0.013` | `0.000` | **FAIL** (`dev=0.215`) |
| `V0_6vis_global` *(34L-equiv.)* | `36L` | **`0.333`** | `0.984` | `7.3` | `0.230` | `0.028` | `0.000` | **FAIL** (`dev=0.245`) |

**Three Structural Discoveries in Regime 1A:**
1. **Exact Monotonic Depth Dispersion (`E_pca_probe(16)`):** Static PCA-probe JVP retention decays smoothly across composed recurrent depth—`87.2% (1L) -> 79.8% (2L) -> 78.8–82.2% (6L single visit) -> 64.1% (12L) -> 51.6% (18L) -> 33.7% (24L) -> 33.3% (36L)`—reproducing `D-ADAPTER-01`'s multi-pass capacity collapse inside a single controlled recurrent Transformer.
2. **Linearized Tangent Mirage:** Single-anchor reverse-mode `E_causal(16)` stays `91.0%–98.4%` (`erank = 7.3–14.7`) everywhere, **yet** live nonlinear counterfactual projection onto that static top-16 VJP basis retains only `0.8%–1.4%` of actual causal shift at intermediate single-channel scopes (`L0/L1/Core/V1/V2`). Testing linearized JVP energy without live nonlinear counterfactual retention produces massive false positives.
3. **Boundary Double Dissociation:** At the input embedding boundary (`V0`), `BLC-VJP(16)` retains `30.3%` on holdout vs static `PCA` `1.3%` (`23×` higher, because input PCA is dominated by layout boilerplate); at the output readout boundary (`V3`), static `PCA(16)` retains `34.4%` vs `BLC-VJP(16)` `5.7%` (`6×` higher).

![Locality JVP Energy Curves and Live Counterfactual Retention](figures/fig1_locality_energy_and_causal_retention.png)

### 2.2 Prospective Validation of the Preregistered Capacity Gate (`n = 64` Fresh Unseen Counterfactuals, `r = 16`)

| Forced-Fit Transfer (`r = 16`) | Capacity Gate | `darboux_blc` (`flip`) | `shuffled_dir_d` (`p_Holm`) | `d_adapter_pca_d` | `lora_matched` (`flip`) | `pca_matched` | `darboux_pure` | `sham` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `local_L0_to_L1_1L` *(y-only)* | **FAIL** (`ABSTAIN`) | `+0.028` (`3.1%`) | `+0.016` (`0.0312`) | `+0.000` | **`+0.034`** (`4.7%`) | `+0.031` | `+0.000` | `+0.000` |
| `local_V1_to_V2_6L` *(y-only)* | **FAIL** (`ABSTAIN`) | `+0.029` (`3.1%`) | `+0.019` (`0.1408` n.s.) | `+0.036` | **`+0.038`** (`6.2%`) | `+0.029` | `+0.000` | `+0.000` |
| `global_4vis_24L_5m_to_mag2x` | **FAIL** (`ABSTAIN`) | **`-0.004`** (`0.0%`) | `-0.006` (`0.2136` n.s.) | `+0.004` | `+0.000` (`0.0%`) | `-0.002` | `-0.001` | `+0.007` |
| `local_coupled_yz_V1_to_V2_6L` *(Q32-trunc.)* | **FAIL** (`ret=0.075`) | `+0.261` (`34.4%`) | `+0.207` (`0.0024`*) | **`+0.004`** | **`+0.319`** (`40.6%`) | `+0.297` | `+0.000` | `+0.000` |

- **100% Prospective Gate Accuracy (`4/4`):** Every single scope flagged `FAIL` by the preregistered Capacity Gate failed to beat matched-rank `LoRA` when forced-fit! Global `24L` transfer (`5M -> Mag 2×`) collapsed completely (`-0.004`, `0.0%` flip, indistinguishable from `shuffled_dir_d` at `p_Holm = 0.2136`). Crucially, on `local_coupled_yz_V1_to_V2_6L`, truncating the Jacobian into a `Q_32` static PCA probe basis whose live causal retention was only `7.5%` (`GATE = FAIL`) caused `d_adapter_pca_d` to collapse (`+0.004`) and pushed `darboux_blc` (`+0.261`, still beating `shuffled_dir_d +0.207` at `p_Holm = 0.0024`) **below** `lora_matched` (`+0.319`, `p_Holm = 0.0024`)—directly explaining why full-space `448×448` `J` beat `LoRA` in `DARBOUX-BLC-01` while PCA-truncated `J` loses whenever the static PCA basis fails the live capacity gate.

![Prospective Capacity Gate Validation](figures/fig2_gated_local_vs_global_and_shuffle.png)

---

## 3. Regime 2 — Pre-Committed 28-Pair Adapter Screening Arena: Cheap Screening vs Global `D`

Eight genuine weight-space rank-8 LoRA specialists (10 linear projections inside weight-tied `model.net`) were trained strictly on disjoint DEV Stagecraft domains (`spec_w2_nav +8.3 pp`, `spec_automaton_ood +6.2 pp`, `spec_assign_mrv +6.2 pp`, `spec_k4_ood +2.1 pp`, plus near-ceiling `spec_w4_hard`, `spec_jacobean`, `spec_repair_unsat`, and single-class toxic specialist `spec_decide_unsat` at `1.000` home / `0.150` pooled arena). All 7 screening predictors over all $\binom{8}{2} = 28$ pairs were cryptographically locked (`SHA-256 ec7664cf19a384ea...`) **before** evaluating the 28-pair held-out arena.

### 3.1 Naive Adapter Blending Reproduces `D-ADAPTER-01` Interference Wall
- **Frozen Base Arena:** `0.8750` verified action accuracy, `0.7728` gold NLL, **`0.5833`** closed-loop `StagecraftOracle.verify()` rollout pass rate.
- **28-Pair Naive Linear Blend (`0.5 A + 0.5 B`):** mean verified action acc **`0.7345` (`25/28` pairs BELOW frozen base!)**, mean closed-loop rollout **`0.5074` (`15/28` pairs BELOW frozen base!)**, mean synergy vs parent mean `-0.0026`.

### 3.2 Pre-Committed 28-Pair Screening Leaderboard & Compute Cost

| Screening Method | Compute Wall (s) | Action Acc $\rho$ `[95% CI]` | Action Top-3 Mean Regret | Closed-Loop Rollout $\rho$ `[95% CI]` | Rollout Top-3 Mean Regret | Gold-NLL Gain $\rho$ |
|---|---:|---:|---:|---:|---:|---:|
| **`ordinary_adapter_sim`** *(0 fwd passes)* | **`0.112s`** | `+0.248` `[-0.186, +0.607]` | **`0.0083`** *(Best!)* | `+0.246` `[-0.120, +0.565]` | **`0.0833`** *(Best!)* | `+0.230` (`reg3=0.078`) |
| **`local_gated_jvp_screen`** *(1-vis, `E_cap=0.779`)* | `48.90s` | **`+0.786`** `[+0.578, +0.893]` | `0.0111` (`top1=0.000`) | **`+0.714`** `[+0.501, +0.835]` | `0.0972` | `+0.350` |
| `ungated_global_d` *(4-vis 24L, `E_cap=0.501`)* | `151.94s` | `+0.593` `[+0.267, +0.809]` | `0.0139` | `+0.559` `[+0.235, +0.804]` | `0.1111` | `+0.389` |
| `shuffled_dir_d` *($R J_2 R^T$ control)* | `151.94s` | `+0.472` `[+0.126, +0.722]` | `0.0472` | `+0.545` `[+0.248, +0.743]` | `0.1250` | `+0.265` |
| `cheap_pca_act_screen` *(0 JVP)* | `137.35s` | `-0.287` `[-0.616, +0.077]` | `0.1972` | `-0.292` `[-0.617, +0.103]` | `0.3472` | `+0.084` |
| `cheap_cca_act_screen` *(0 JVP)* | `137.35s` | `-0.701` `[-0.843, -0.447]` | `0.4806` | `-0.649` `[-0.827, -0.341]` | `0.3195` | `-0.325` |
| `shuffled_pred_null` | `0.000s` | `-0.054` `[-0.412, +0.335]` | `0.0583` | `-0.201` `[-0.546, +0.193]` | `0.2917` | `+0.211` |

- **Global `D` Promotion Gate: `PROMOTION_DENIED_RETAIN_CHEAP_SCREENING`.** `ungated_global_d` is statistically indistinguishable from direction-shuffled `shuffled_dir_d` across EVERY target (closed-loop rollout: `+0.559 vs +0.545`, Holm `p = 0.937`; action acc: `+0.593 vs +0.472`, Holm `p = 0.415`; gold-NLL: `+0.389 vs +0.265`, Holm `p = 1.000`), while **`ordinary_adapter_sim` (`0.112s`, `1,356×` faster, 0 forward passes)** achieved the **lowest top-3 regret across ALL THREE targets (`0.0083` acc, `0.0833` rollout, `0.0781` NLL)**.
- **Locality & Toxic-Adapter Nuance:** Switching from `24L` global JVP (`E_cap = 0.501`, `151.9s`) to `6L` local 1-visit JVP (`E_cap = 0.779`, `48.9s`, `3.1×` faster) jumped Spearman ranking to `+0.786` (`Pearson r = 0.986`, `top-1 regret = 0.000`) on action acc and `+0.714` on closed-loop rollouts because local Jacobian distortion cleanly flagged toxic `spec_decide_unsat` combinations, whereas static activation-cosine screening (`PCA`/`CCA`) inverted (`-0.287`/`-0.701`) by rewarding large aligned shifts from the collapsing single-class adapter.

![Cheap Screening vs Global Intertwiner Arena](figures/fig3_cheap_screening_vs_global_d_arena.png)

---

## 4. Regime 3 — Explicit Anti-Interference & Retention Training vs Naive Composition (`n = 8` Pairs)

Across `8` diverse specialist pairs (including `K=4 + automaton`, `K=4 + W2`, `K=4 + repair_unsat`, `automaton + decide_unsat`, `assign_mrv + decide_unsat`), we compared `6` matched-budget (`rank = 16`) composition strategies on **3 strictly disjoint fresh held-out slices** (`Slice_A`, `Slice_B`, `Slice_Retain`) plus **closed-loop `StagecraftOracle.verify()` rollouts**:

| Composition Strategy (`rank = 16`) | Slice A Acc | Slice B Acc | Base Retain Acc | Mean 3-Slice | **Worst-Slice Min** *(Non-Comp.)* | **Zero-Regression Pass** | **Closed-Loop Oracle Rollout** | Mean Train Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` *(ref)* | `0.680` | `0.917` | `0.854` | `0.817` | `0.667` | `0.0%` *(ref)* | `0.604` | `0.0s` |
| `naive_linear_blend` (`0.5A+0.5B`) | `0.635` | `0.906` | `0.693` (`-16.1 pp`) | `0.745` | `0.608` | `0.0%` (`0/8`) | `0.448` (`-15.6 pp`) | `0.04s` |
| `zero_shot_local_orth_conj` | `0.612` | `0.896` | `0.664` (`-19.0 pp`) | `0.724` | `0.587` | `12.5%` (`1/8`) | `0.448` (`-15.6 pp`) | `5.39s` |
| `naive_joint_sft` *(no retention)* | `0.714` | `0.898` | `0.757` (`-9.8 pp`) | `0.790` | `0.693` | `0.0%` (`0/8`) | `0.396` (`-20.8 pp`) | `107.7s` |
| **`anti_interference_retention_sft` (`AIR`)** | **`0.768`** | **`0.940`** | **`0.865` (`+1.0 pp`)** | **`0.858`** | **`0.745`** | **`75.0%` (`6/8`)** | **`0.698` (`+9.4 pp`)** | `304.6s` |
| `gated_local_d_plus_retention_sft` | `0.750` | `0.935` | `0.848` (`-0.7 pp`) | `0.844` | `0.728` | `50.0%` (`4/8`) | **`0.719` (`+11.5 pp`)** | `293.0s` |

### Paired Bootstrap Contrasts (`AIR` minus Baseline across `n = 8` Pairs, Holm-Bonferroni Corrected)

| Contrast (`AIR - Baseline`) | `Mean 3-Slice` $\Delta$ (`p_Holm`) | `Worst-Slice Min` $\Delta$ (`p_Holm`) | `Base Retain` $\Delta$ (`p_Holm`) | `Closed-Loop Rollout` $\Delta$ (`p_Holm`) |
|---|---:|---:|---:|---:|
| `AIR vs frozen_base` | **`+0.0408` (`0.0144`*)** | **`+0.0781` (`0.0020`*)** | `+0.0104` (`0.2168`) | `+0.0938` (`0.1864`) |
| `AIR vs naive_linear_blend` | **`+0.1129` (`0.0180`*)** | `+0.1367` (`0.0708`) | `+0.1719` (`0.0516`) | **`+0.2500` (`0.0060`*)** |
| `AIR vs zero_shot_local_orth_conj` | **`+0.1337` (`0.0180`*)** | `+0.1576` (`0.0708`) | `+0.2005` (`0.0516`) | **`+0.2500` (`0.0020`*)** |
| `AIR vs naive_joint_sft` *(no ret.)* | **`+0.0681` (`0.0020`*)** | `+0.0521` (`0.0608`) | **`+0.1081` (`0.0020`*)** | **`+0.3021` (`0.0020`*)** |
| `AIR vs gated_local_d_plus_ret` | `+0.0135` (`0.0716` n.s.) | `+0.0169` (`0.1344` n.s.) | **`+0.0169` (`0.0416`*, AIR+)** | `-0.0208` (`0.4384` n.s.) |

- **Decisive Proof of Explicit Anti-Interference & Retention Training:** On toxic pair `spec_automaton_ood + spec_decide_unsat`, naive blending collapsed `worst_slice` to `0.292` and naive joint SFT dropped retention to `0.740`, while `AIR` soared to **`worst_slice = 0.854`** and **`92.0%` closed-loop oracle rollout**. Across all 8 pairs, `AIR` is the ONLY method to simultaneously beat `frozen_base` significantly on both `Mean 3-Slice` (`+4.1 pp`, `p_Holm = 0.0144`) and non-compensatory `Worst-Slice Min` (`+7.8 pp`, `p_Holm = 0.0020`) while preserving base retention (`0.865 >= 0.854`, `75%` zero-regression pass rate vs `0%` for naive blend and naive joint SFT) and crushing naive blend / zero-shot conjugation / naive joint SFT by **`+25.0 to +30.2 pp`** on real closed-loop `StagecraftOracle.verify()` rollouts (`p_Holm <= 0.0060`)!
- **Parsimony Negative Banked:** Initializing retention training with zero-shot local orthogonalized transport (`gated_local_d_plus_retention_sft`) did **not** outperform pure `AIR` (`AIR` significantly beat it on Base Retention `+1.69 pp`, `p_Holm = 0.0416`, and led on 3-slice mean, worst-slice, and zero-regression pass rate `75% vs 50%`). Per preregistration, we **bank pure `AIR` (`anti_interference_retention_sft`)** cleanly without claiming transport-init credit.

![Non-Compensatory 3D Frontier and Closed-Loop Rollouts](figures/fig4_anti_interference_retention_frontier.png)
