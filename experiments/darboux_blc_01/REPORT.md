# DARBOUX-BLC-01 — Full Experimental Report

## 1. Scientific Objective & Prior Art Distinction

This study tests whether **Darboux-style intertwining ($D J_1 \approx J_2 D$)** over local loop linearizations $(J_1, J_2)$ provides a faithful low-rank formulation of **Bidirectional Latent Compactification (BLC)**, recurrent-transformer circuit transfer, and adapter composition—and rigorously falsifies it against matched-rank **PCA**, **CCA**, **ordinary LoRA**, **pure spectral Darboux**, **norm-matched random orthogonal shams**, and an explicit **$D = 0$ rejection gate**.

- **Literature Distinction:** Prior neural-network research combining Darboux transformations and Lax pairs—**Pu & Chen (2024)**, *Darboux transformation-based LPNN generating novel localized wave solutions* (*Physica D: Nonlinear Phenomena*, Vol. 467, 134262, DOI `10.1016/j.physd.2024.134262`)—uses analytical Darboux transformations inside physics-informed neural networks (DT-LPNN) to solve continuous integrable PDE soliton equations. `DARBOUX-BLC-01` transfers the algebraic intertwining principle to **discrete-time local Jacobians of frozen recurrent Transformers** (`CompactFaithfulTRM`, pinned from `STAGECRAFT-TRM-COMPACT-01`, `HybridTRMLDT #78 @ 0348398d`, HF checkpoints `AlephFunk/stagecraft-trm-compact-01-checkpoints @ f4f9ba6574a5ee110cc634a5a44556b719852ee4`).
- **Strict Experimental Protocol:** CPU-only (`0 MiB` GPU VRAM, `4` threads, peak RSS **`470.9 MiB`** < `5 GiB` cap, `\$0.00` paid API, `sealed_confirm_attempts = 0`, `dev_holdout_fingerprint_overlap = 0`). All operators are fitted **strictly on `DEV`** (`36` puzzles, `232` transitions, `4` anchor Jacobians) and judged on **actual live counterfactual intervention fidelity** across **`64` fresh unseen `HOLDOUT` + OOD (`automaton_promptbook` & counterfactual repair) Stagecraft pairs** (`52` unseen puzzles, `359` transitions, `3` unseen holdout anchor Jacobians).

---

## 2. Regime A — Exact Noninvertible Synthetic Witness & Dark-Mode Mirage (`d1=32 -> d2=24, r*=8, r_dark=6`)

We construct a rectangular system (`32 -> 24`) with an `8`-dimensional coupled functional circuit (`4` directly observed readout modes + `4` hidden recurrent modes coupled via $J_1, J_2$ with `eps = 0.015` mismatch), a `6`-dimensional **causally inert dark eigenspace** (`W_out|_{dark} = 0`) with **exact** shared eigenvalues and `3.5×` higher static activation variance, and `18 / 10` unshared noise modes. Operators are fitted at rank `r = 8` on `DEV` and tested on `128` OOD `3`-step counterfactual rollouts and zero-shot adapter conjugation $\Delta_2 = D \Delta_1 D^+$.

| Method (`r = 8`) | Non-Degenerate | Held-Out $\rho_{\text{int}}$ | 3-Step OOD CF Flip Acc | 3-Step CF Prob Shift | 3-Step Dyn Cos | Functional Energy | Dark Leakage | Conjugated Adapter Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `darboux_oracle_star` *(ceiling)* | Yes | `0.0037` | `1.000` | `+0.592` | `0.999` | `1.000` | `0.000` | `1.000` |
| **`darboux_blc`** | **Yes** | **`0.0037`** | **`1.000`** | **`+0.591`** | **`0.999`** | **`1.000`** | **`0.000`** | **`1.000`** |
| `lora_matched` *(static)* | Yes | `0.1808` | `0.367` | `+0.144` | `0.750` | `0.505` | `0.491` | `0.500` |
| `pca_matched` | Yes | `0.1271` | `0.352` | `+0.150` | `0.931` | `0.213` | `0.763` | `0.570` |
| `cca_matched` | Yes | `0.1068` | `0.250` | `+0.068` | `0.888` | `0.260` | `0.740` | `0.398` |
| `darboux_pure` *(Dark Mirage!)* | Yes | `0.0308` | `0.195` | `-0.000` | `0.999` | **`0.000`** | `0.255` | `0.508` |
| `random_orth_sham` | Yes | `0.1869` | `0.180` | `+0.000` | `0.177` | `0.236` | `0.205` | `0.531` |
| `zero_operator_rejected` (`D=0`) | **No (Rejected)** | `1e9` | `0.195` | `+0.000` | `0.000` | `0.000` | `0.000` | `0.000` |

![Synthetic Dark-Mode Mirage & Noninvertible Subspace Recovery](figures/fig1_synthetic_dark_mode_mirage.png)

- **Denominator-Inflation Cheat Discovered & Eliminated:** During development, dividing $\|D J_1 - J_2 D\|_F^2$ by unconstrained $\|D\|_F^2$ alongside a scale-fixed task loss allowed $D$ to inflate a single dark shared mode (`||D_dark|| -> 20`, dropping `funcE` to `0.023` while shrinking the ratio). Replacing the training denominator with a fixed target scale + mild Frobenius dark-mode shrinkage restored exact `1.000` functional recovery (`funcE = 1.000`, `darkE = 0.000`).

---

## 3. Regime B — Real Frozen `5M` Recurrent TRM Cross-Visit Transfer & Transitive Composition (`448 -> 448`)

Exact full-dimension `448 × 448` local visit Jacobians (`y` and `z` channels, verified `< 2e-3` relative error against analytical `torch.func.jvp`) were extracted on `foundry_5m_stagecraft @ step 700` across Visits `V0`, `V1`, `V2`. Live counterfactual transfer injects `(dy2, dz2) = (D_y dy1, D_z dz1)` directly into the frozen 5M TRM on `64` fresh unseen counterfactual pairs and runs all remaining recursive loops to final Stagecraft action logits.

### Cross-Visit Live Intervention Fidelity (`n = 64` Fresh Unseen Counterfactuals)

| Transfer & Rank | `darboux_blc` `cf_yz` (`flip`, $\rho_h$, `dyn_cos`) | `lora_matched` `cf_yz` (`flip`, $\rho_h$) | `cca_matched` `cf_yz` (`flip`) | `pca_matched` `cf_yz` (`flip`) | `darboux_pure` `cf_yz` ($\rho_h$) | `sham` `cf_yz` | `darboux_blc` vs `LoRA` (`p_Holm`) |
|---|---|---|---|---|---|---|---:|
| **`5M V0 -> V1` (`r=16`)** | `+0.0625` (`6.2%`, `0.051`, `0.853`) | **`+0.0695`** (`7.8%`, `0.060`) | `+0.0342` (`7.8%`) | `+0.0195` (`1.6%`) | `-0.0004` (**`0.0105`**) | `-0.0000` | `-0.0070` (`0.5820`) |
| **`5M V0 -> V1` (`r=32`)** | **`+0.1636`** (`20.3%`, `0.048`, `0.915`) | `+0.1461` (`23.4%`, `0.051`) | `+0.0850` (`10.9%`) | `+0.1571` (`18.8%`) | `-0.0004` (**`0.0105`**) | `+0.0022` | **`+0.0176` (`0.0464`*)** |
| **`5M V1 -> V2` (`r=16`)** | **`+0.2981`** (**`42.2%`**, `0.036`, `0.879`) | `+0.2500` (`29.7%`, `0.041`) | `+0.0893` (`9.4%`) | `+0.0946` (`7.8%`) | `+0.0000` (**`0.0063`**) | `+0.0003` | **`+0.0481` (`0.0020`*)** |
| **`5M V1 -> V2` (`r=32`)** | **`+0.5019`** (**`65.6%`**, `0.030`, `0.926`) | `+0.4621` (`62.5%`, `0.033`) | `+0.3657` (`43.8%`) | `+0.4081` (`56.2%`) | `-0.0000` (**`0.0061`**) | `+0.0004` | **`+0.0398` (`0.0020`*)** |
| **`5M V0 -> V2` Direct (`r=16`)** | `+0.2115` (`23.4%`, `0.044`, `0.867`) | `+0.2153` (`21.9%`, `0.051`) | `+0.0439` (`4.7%`) | `+0.0584` (`7.8%`) | `-0.0000` (**`0.0109`**) | `+0.0002` | `-0.0038` (`0.5864`) |
| **`5M V0 -> V2` Transitive `D21@D10` (`r=16`)** | **`+0.2050`** (**`25.0%`**, `0.051`, `0.867`) | `+0.2080` (`23.4%`, `0.060`) | `+0.0550` (`7.8%`) | `+0.0570` (`9.4%`) | `+0.0000` (**`0.0110`**) | `+0.0000` | Zero-shot `97.0%` retention |

![Real 5M Cross-Visit & Transitive Composition](figures/fig2_real_5m_cross_visit_transfer.png)

---

## 4. Regime C — Real Cross-Model Noninvertible Rectangular Circuit Transfer (`448 -> 320` & `448 -> 224`)

Donor counterfactual perturbations $(\delta y^{(5\text{M})}, \delta z^{(5\text{M})})$ from frozen `foundry_5m_stagecraft` (`d1 = 448`, `V1`) are transported via rectangular noninvertible $D \in \mathbb{R}^{d_2 \times 448}$ into three distinct recipient TRMs at `V1`:
1. **`scratch_2x`** (`d2 = 320`, `2.58M`, trained independently from random seed `3026` — completely unaligned basis).
2. **`mag_uniform_2x`** (`d2 = 320`, `2.58M`, shared-lineage `2×` compacted model).
3. **`mag_uniform_4x`** (`d2 = 224`, `1.29M`, shared-lineage `4×` compacted model).

| Cross-Model Transfer & Rank | `darboux_blc` `cf_yz` (`flip`, $\rho_h$, `dyn_cos`) | `lora_matched` `cf_yz` (`flip`, $\rho_h$) | `cca_matched` `cf_yz` (`flip`) | `pca_matched` `cf_yz` (`flip`) | `darboux_pure` `cf_yz` ($\rho_h$) | `darboux_blc` vs `LoRA` (`p_Holm`) | `darboux_blc` vs `CCA`/`PCA` (`p_Holm`) |
|---|---|---|---|---|---|---:|---:|
| **`5M -> Mag 2×` (`448->320, r=16`)** | **`+0.0929`** (`9.4%`, `0.034`, `0.872`) | `+0.0726` (`7.8%`, `0.037`) | `+0.0220` (`4.7%`) | `+0.0137` (`3.1%`) | `+0.0001` (`0.0074`) | **`+0.0202` (`0.0292`*)** | **`0.0040` / `0.0040`** |
| **`5M -> Mag 2×` (`448->320, r=32`)** | **`+0.1857`** (**`25.0%`**, `0.032`, `0.903`) | `+0.1670` (`17.2%`, `0.035`) | `+0.0883` (`12.5%`) | `+0.1155` (`12.5%`) | `+0.0001` (`0.0069`) | `+0.0188` (`0.0544`) | **`0.0020` / `0.0020`** |
| **`5M -> Mag 4×` (`448->224, r=16`)** | **`+0.0889`** (`6.2%`, `0.034`, `0.896`) | `+0.0848` (`7.8%`, `0.038`) | `+0.0318` (`1.6%`) | `+0.0273` (`0.0%`) | `+0.0001` (`0.0084`) | `+0.0041` (`0.4432`) | **`0.0020` / `0.0020`** |
| **`5M -> Mag 4×` (`448->224, r=32`)** | **`+0.1946`** (`18.8%`, `0.033`, `0.919`) | `+0.1843` (`18.8%`, `0.035`) | `+0.0853` (`9.4%`) | `+0.1182` (`14.1%`) | `-0.0000` (`0.0078`) | `+0.0103` (`0.1284`) | **`0.0020` / `0.0020`** |
| **`5M -> Scratch 2×` (`448->320, r=16`)** | `+0.0437` (`3.1%`, `0.027`, `0.837`) | `+0.0482` (`3.1%`, `0.031`) | `+0.0295` (`4.7%`) | `+0.0143` (`1.6%`) | `+0.0001` (`0.0076`) | `-0.0045` (`0.2616`) | `0.2616` / `0.0240` |
| **`5M -> Scratch 2×` (`448->320, r=32`)** | `+0.0772` (`7.8%`, `0.029`, `0.831`) | **`+0.0900`** (`9.4%`, `0.030`) | `+0.0589` (`4.7%`) | `+0.0252` (`3.1%`) | `-0.0000` (`0.0072`) | **`-0.0128` (`0.0200`*, LoRA+)** | **`0.0244` / `0.0200`** |

![Real Cross-Model Noninvertible Rectangular Transfer](figures/fig3_real_cross_model_rectangular.png)

---

## 5. Regime D — Zero-Shot Adapter Composition ($\Delta_2 = D \Delta_1 D^+$) & Residual-vs-Fidelity Audit

A rank-`16` residual state-steering adapter $\Delta_1 = B_1 A_1$ was trained on frozen `5M` `V1` on `DEV` (`donor holdout acc: 0.859 -> 0.867`), then conjugated zero-shot (`0` target gradient steps) onto `5M V2` (`clean acc = 0.859`) and independently trained `scratch_2x` (`clean acc = 0.914`) via $\Delta_2 = D \Delta_1 D^+$:
- **Outcome (Banked Negative):** On `5M V1 -> V2`, `darboux_blc` (`d_prob = -0.0003`, `acc = 0.852`), `lora_matched` (`-0.0006`, `0.852`), `cca_matched` (`+0.0000`, `0.828`), and `darboux_pure` (`-0.0000`, `0.859`) all produced negligible net steering shifts (`pH = 1.000`). On `5M -> Scratch 2×`, `darboux_blc` (`-0.0005`, `0.914`) and `lora_matched` (`-0.0003`, `0.914`) preserved target accuracy cleanly whereas naive `pca_matched` conjugation significantly degraded target probability (`-0.0127`, `acc = 0.898`, `darboux_blc` vs `PCA` `pH = 0.0080`).
- **Mechanism:** Because `5M` and `scratch_2x` are already near-saturated on single-step action CE (`0.859` / `0.914`), $\Delta_1$ is a tiny fine-tuning polish (`+0.8 pp` on donor), and projecting it through a rank-`16` rectangular pseudoinverse attenuates it below the noise floor. Meaningful zero-shot adapter conjugation in nonlinear recurrent Transformers requires a high-leverage functional steering task (e.g., counterfactual behavioral flip or unlearned-skill infusion) rather than saturated CE polishing.

![Residual vs Live Fidelity and Zero-Shot Adapter Conjugation](figures/fig4_residual_vs_fidelity_and_adapters.png)
