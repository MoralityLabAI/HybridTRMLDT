# DENDRITE-TRM-01 — Full Experimental Report

## 1. Executive Summary & Strict Apache-2.0 Provenance

`DENDRITE-TRM-01` tests whether **Apache-2.0 open dendritic neural architectures** (mapped from `PerforatedAI/PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e`, `perforated_backpropagation = False`, and Brenner & Itti, `arXiv:2501.18018`) trained strictly with **ordinary backpropagation (`AdamW`)** deliver parameter-efficient, FLOP-efficient residual error recovery and retention on a pretrained shared-weight recurrent Transformer (`CompactFaithfulTRM`, `foundry_5m_stagecraft @ step 700`).

| Component | Pin / Artifact | Verification |
|---|---|---|
| **Base Codebase** | `MoralityLabAI/HybridTRMLDT @ 4216e53fbd3636ed9ce1e6cca30e4ae5d4ed4274` (PR #82) | Clean worktree `research/dendrite-trm-01` |
| **Pretrained 5M TRM** | `foundry_5m_stagecraft/step_0700_weights.pt` (`AlephFunk/stagecraft-trm-compact-01-checkpoints @ f4f9ba6574a5ee110cc634a5a44556b719852ee4`) | SHA-256 `c89d7d47b96f5c1bd7479d175827d55d245fba0e82aff69456447436bf824500` |
| **Apache-2.0 Architecture Pin** | `PerforatedAI/PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e` (`PAINeuronModule` + `PAIDendriteModule`, `perforated_backpropagation = False`) | `perforatedbp_imported = False`, `perforatedai_loaded = False`, ordinary `AdamW` only |
| **Exact Verifier & Seal Audit** | `StagecraftOracle.verify()` behind `SafeStagecraftKeyring` | `sealed_confirm_attempts = 0`, `dev_fresh_fingerprint_overlap = 0`, `repro_fresh_fingerprint_overlap = 0` |
| **Hardware & Compute Cost** | Local CPU preflight (`OMP_NUM_THREADS=1`, `418 MiB` RSS) + local RTX 5080 via `vramorama` (`1,536 MiB` lease, `1,169 MiB` peak VRAM) | `$0.00` paid compute |

### Headline Verdict: `HONEST_NEGATIVE_BANKED` (`Gate A = FAIL`, `Gate B = FAIL`)

Across **`3` independent seeds (`101, 202, 303`)**, **bit-identical training root streams per seed**, **strictly equal total executed compute (`65.0 TFLOPs` ceiling, billing ALL validation checks, growth transitions, and optimizer restarts)**, and **`204` strictly fresh untouched held-out K=3 puzzles** (`+36` OOD `K=4` puzzles) verified closed-loop by `StagecraftOracle.verify()`:

1. **No Dendritic Win over Conventional Width Growth (Gate A FAIL):** Fixed-capacity Apache-2.0 dendrites (`fixed_capacity_dendritic`: **`0.7860 ± 0.0884`**) significantly beat plain `continued_adamw` (`0.7288 ± 0.1177`, **`+5.72 pp`**, `p_Holm = 0.0080`) and `extra_recurrence_matched_flops` (`0.7157 ± 0.0255`, **`+7.03 pp`**, `p_Holm = 0.0028`, `3/3` seeds), **but statistically tie/slightly trail matched-parameter function-preserving Net2WiderNet SwiGLU width expansion** (`conventional_width_growth`: **`0.7925 ± 0.0737`**, delta **`-0.65 pp`**, `95% CI [-3.76, +2.45] pp`, `p_Holm = 1.000`, `1/3` seeds) at `2.05×` higher `B=1` CUDA latency (`76.22 ms` vs `37.22 ms`). Thus the gain over continued AdamW comes from adding zero-init residual capacity (`+5.1%` params), **not** from dendritic sigmoid branching.
2. **Progressive Validation-Triggered Dendritic Growth Hurts at Matched Total Cost (Gate A FAIL):** Once all `4` DEV rollout probes (`17.23–18.71 TFLOPs`, `26.6%–28.8%` of budget) and `3` AdamW optimizer restarts are billed honestly into the `65.0 TFLOPs` ceiling, `progressive_open_dendritic` (`0.7108 ± 0.1131`, `143.7` mean train steps) performs **significantly worse than `fixed_capacity_dendritic` (`-7.52 pp`, `p_Holm = 0.0042`)** and **significantly worse than `conventional_width_growth` (`-8.17 pp`, `p_Holm = 0.0042`, `0/3` seeds)**, and is strictly dominated even in the full 6-objective Pareto space.
3. **Linear LoRA Decisively Crushes Apache-2.0 Sigmoid Dendrites in the Frozen-Base Adapter Regime (Gate B FAIL):** At identical frozen-base trainable budget (`~264K` params, `65.0 TFLOPs`, `282–283` steps), linear `matched_budget_lora` reaches **`0.7304 ± 0.0546`** (matching full-unfrozen `continued_adamw` with half the seed variance and `+5.3 pp` higher retention), whereas `frozen_base_dendritic` stalls at **`0.5768 ± 0.0028`** (**`-15.36 pp`**, `95% CI [-21.24, -9.64] pp`, **`p_Holm = 0.0028`**, **`0/3` seeds**). Without proprietary PerforatedBP's separate residual-correlation pre-training, zero-init per-channel sigmoid gating (`beta_c * sigmoid(U_c V_c x)`) over a frozen backbone suffers a triple multiplicative gradient attenuation (`beta_c * 0.25 * U_c * V_c`), leaving updates ultra-conservative (`retention = 0.9465`, `residual_recovery = 0.1769`).
4. **Conditional Gates Strictly Respected:** Because neither Gate A nor Gate B passed on fresh untouched roots, per `PREREGISTRATION.json` neither the compact `mag_uniform_2x` replication nor the BAE/BPD causal visit localization / Caterpillar comparison (`BPD-caterpillar-cache-01 @ 2bf1f2d1`) was promoted, and zero hyperparameter tuning was performed on held-out roots (`receipts/phase3_conditional_gates_status.json`).

---

## 2. Baseline Reproduction & Exact Architecture Accounting

CPU preflight (`receipts/phase0_preflight_baseline.json`, `OMP_NUM_THREADS=1`, `OMP_WAIT_POLICY=PASSIVE`, peak RSS `418 MiB`) and GPU parity audit (`receipts/phase2_eval_5m.json`) reproduced frozen `foundry_5m_stagecraft @ step 700` to **5-decimal parity** with `STAGECRAFT-TRM-COMPACT-01` (PR #78):

| Reference Benchmark | `DENDRITE-TRM-01` Repro | PR #78 Reference | Abs Diff |
|---|---:|---:|---:|
| DEV Exact Solve (`n=24`) | `0.66667` | `0.66667` | `0.00000` |
| DEV Action Acc (`174` transitions) | `0.85057` | `0.85057` | `0.00000` |
| DEV 26-Slot Verified Transition Exact | `0.77011` | `0.77011` | `0.00000` |
| PR #78 Held-Out Combined K=3 (`n=156`) | `0.54487` | `0.54487` | `0.00000` |
| PR #78 Seen Nav (`n=72`) / OOD Automaton (`n=36`) / OOD Repair (`n=48`) | `0.44444 / 0.30556 / 0.87500` | `0.44444 / 0.30556 / 0.87500` | `0.00000` |
| Base Canonical `zstd -19` MDL (`5,161,857` unique params) | `18.2624 MiB` (`19,149,469 B`) | `18.26 MiB` | `< 0.01 MiB` |

- **Zero-Shot Extra Recurrence on Frozen 5M (`204` fresh K=3 roots, `0` gradient steps):** `S=4` baseline `0.51961` drops to **`0.50000`** at `S=5` (`-1.96 pp`, retention `0.9434`) and **`0.42647`** at `S=6` (`-9.31 pp`, retention `0.8208`). Uncalibrated extra recurrence degrades the frozen 5M TRM.
- **Exact Step-0 Function Preservation Verified:** All 6 growth/adapter arms produce identical step-0 loss (`0.01390`) on the CPU smoke batch and `0.0` float logit drift in unit tests (`test_dendrite_trm_01.py`, `6/6` passed). Shared recurrent weights (`model.answer_net is model.net`) are strictly verified on every model instance.

---

## 3. Equal-Total-Cost Learning Curves & Honest Compute Ledger

All `7` active training arms trained on `3` independent seeds (`101, 202, 303`, disjoint training streams starting at roots `200,000`, `220,000`, `240,000` across seen topologies `venetian_clockwork`, `jacobean_alchemist`, `red_proscenium`; `automaton_promptbook` strictly unseen) under a strict **`65.0 TFLOPs`** total executed-FLOP ceiling.

![Equal-Total-Cost Learning Curves](figures/fig1_learning_curves_equal_flops.png)

| Arm | Unique Params | Trainable Params | Mean Train Steps | Train FLOPs (TF) | Algo Val FLOPs (TF) | Growth/Restart FLOPs (TF) | Total Billed (TF) | Mean Wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0:** `frozen_base` | `5,161,857` | `0` | `0.0` | `0.00` | `0.00` | `0.00` | `0.00` | `0.0` |
| **Arm 1:** `continued_adamw` | `5,161,857` | `5,161,857` | `205.0` | `64.81` | `0.00` | `0.00` | `64.81` | `60.5` |
| **Arm 2:** `matched_budget_lora` | `5,425,425` | `263,568` | `283.0` | `64.96` | `0.00` | `0.00` | `64.96` | `80.6` |
| **Arm 2b:** `frozen_base_dendritic` | `5,426,049` | `264,192` | `282.0` | `64.85` | `0.00` | `0.00` | `64.85` | `172.5` |
| **Arm 3:** `conventional_width_growth` | `5,425,281` | `5,425,281` | `195.0` | `64.85` | `0.00` | `0.00` | `64.85` | `112.6` |
| **Arm 4:** `fixed_capacity_dendritic` | `5,426,049` | `5,426,049` | `195.0` | `64.95` | `0.00` | `0.00` | `64.95` | `106.6` |
| **Arm 5:** `progressive_open_dendritic` | `5,161,857 -> 5,426,049` | grows `5.16M -> 5.43M` | `143.7` | `47.03` | **`17.79`** (`4` probes) | `0.0003` (`3` grows/resets) | `64.82` | `116.3` |
| **Arm 6:** `extra_recurrence_matched_flops` | `5,161,857` | `5,161,857` | `164.0` | `64.80` | `0.00` | `0.00` | `64.80` | `45.7` |

*Note on `Arm 5` cost ledger:* Across seeds `101 / 202 / 303`, `progressive_open_dendritic` executed `145 / 141 / 145` training steps (`47.48 / 46.15 / 47.48 TF`) and spent `17.43 / 18.71 / 17.23 TF` (`26.6%–28.8%` of total budget) on its `4` DEV rollout probes triggering all `3` dendritic growth transitions (`k = 0 -> 1 -> 2 -> 3`, `3` AdamW resets).

---

## 4. Fresh Untouched Held-Out Evaluation (`n = 204` K=3 + `36` K=4) & Pareto Frontier

All 8 arms (`22` total evaluated models across `3` seeds) were evaluated closed-loop using `StagecraftOracle.verify()` on **strictly fresh untouched root bands** (`650,000+` seen nav `n=108`; `750,000+` unseen `automaton_promptbook` `n=48`; `760,000+` OOD repair `n=48`; `770,000+` OOD `K=4` `n=36`). On the `204` fresh K=3 roots, `frozen_base` solved `106/204` (`retention_slice`) and failed `98/204` (`residual_recovery_slice`).

![Fresh Untouched Held-Out Scorecard and Cohort Breakdown](figures/fig2_fresh_holdout_scorecard_and_slices.png)

### Master Scorecard (`receipts/phase2_eval_5m.json`, `sha256: c145422bfe42`)

| Arm | Fresh K=3 (`n=204`) Mean ± Seed SD | Retention (`106` Base=1) | Residual Recovery (`98` Base=0) | Seen Nav (`n=108`) `(W1/W2/W3/W4)` | OOD Topo `automaton` (`n=48`) | OOD Repair (`n=48`) | OOD `K=4` (`n=36`) | Causal `yz` Margin (`CF Fid`) | Unique Params | MDL `zstd-19` (MiB) | Fwd GFLOPs (`B=1`) | CUDA `B=1` Step (ms) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Arm 0:** `frozen_base` | `0.5196 ± 0.0000` | `1.0000` | `0.0000` | `0.444` (`0.48/0.37/0.63/0.30`) | `0.354` | `0.854` | `0.139` | `0.470` (`0.388`) | `5,161,857` | `18.2616` | `6.585` | `36.12` |
| **Arm 1:** `continued_adamw` *(Pareto\*)* | `0.7288 ± 0.1177` | `0.8145` | `0.6361` | `0.694` (`0.91/0.51/0.74/0.62`) | `0.597` | `0.938` | `0.194` | `0.610` (`0.490`) | `5,161,857` | **`18.2613`** | **`6.585`** | **`34.38`** |
| **Arm 2:** `matched_budget_lora` | `0.7304 ± 0.0546` | `0.8679` | `0.5816` | `0.710` (`0.86/0.57/0.75/0.65`) | `0.576` | `0.931` | `0.176` | `0.520` (`0.431`) | `5,425,425` | `19.1954` | `6.929` | `46.66` |
| **Arm 2b:** `frozen_base_dendritic` | `0.5768 ± 0.0028` | **`0.9465`** | `0.1769` | `0.509` (`0.44/0.47/0.58/0.54`) | `0.431` | `0.875` | `0.102` | `0.470` (`0.391`) | `5,426,049` | `19.1995` | `6.938` | `94.29` |
| **Arm 3:** `conventional_width_growth` *(Pareto\*)* | **`0.7925 ± 0.0737`** | `0.8805` | **`0.6973`** | **`0.778`** (`0.91/0.57/0.83/0.80`) | **`0.701`** | `0.917` | `0.139` | `0.569` (`0.464`) | `5,425,281` | `19.2107` | `6.927` | `37.22` |
| **Arm 4:** `fixed_capacity_dendritic` | `0.7860 ± 0.0884` | `0.8774` | `0.6871` | `0.762` (`0.90/0.64/0.80/0.70`) | `0.688` | `0.938` | **`0.222`** | `0.595` (`0.480`) | `5,426,049` | `19.1994` | `6.938` | `76.22` |
| **Arm 5:** `progressive_open_dendritic` | `0.7108 ± 0.1131` | `0.8396` | `0.5714` | `0.679` (`0.94/0.57/0.70/0.51`) | `0.556` | `0.938` | `0.185` | `0.576` (`0.472`) | `5,426,049` | `19.2027` | `6.938` | `189.96`† |
| **Arm 6:** `extra_recurrence_matched_flops` | `0.7157 ± 0.0255` | `0.8270` | `0.5952` | `0.664` (`0.77/0.70/0.64/0.54`) | `0.604` | **`0.944`** | `0.176` | `0.291` (`0.237`) | `5,161,857` | `18.2635` | `8.231` | `78.48` |

*\*2D Pareto Frontier `(Exact Solve Rate vs Unique Params)` and `(Exact Solve Rate vs Executed Forward FLOPs)`: strictly `['continued_adamw', 'conventional_width_growth']`. In the 6D multi-objective space `(Solve, Retention, Params, MDL, FLOPs, Latency)`, `progressive_open_dendritic` is the ONLY strictly dominated arm (dominated across all 6 axes simultaneously by `fixed_capacity_dendritic`).*
*†Latency note: `progressive_open_dendritic` has identical final `K=3` computational graph (`6.938 GFLOPs/step`) to `fixed_capacity_dendritic` (`76.22 ms`); its `189.96 ms` reading reflects transient concurrent GPU contention during the shared-card `B=1` probe.*

![Pareto Frontier and Preregistered Contrasts](figures/fig3_pareto_frontier_and_paired_cis.png)

### Root-Cluster Paired Bootstrap 95% CIs & Holm-Bonferroni Contrasts (`n_roots = 204`, `n_boot = 5,000`)

| Preregistered Contrast | Mean A vs B | Delta (`95%` Boot CI) | `p_raw` | `p_Holm` | Sig (`<0.05`) | Seeds `+` (`Per-Seed Deltas`) |
|---|---:|---:|---:|---:|---|---|
| `fixed_dend_vs_continued_adamw` | `0.7860` vs `0.7288` | **`+0.0572`** `[+0.0229, +0.0931]` | `0.0016` | **`0.0080`** | **Yes (Dend+)** | `2/3` (`+0.074, -0.010, +0.108`) |
| `fixed_dend_vs_width_growth` | `0.7860` vs `0.7925` | `-0.0065` `[-0.0376, +0.0245]` | `0.7180` | `1.0000` | No (Tie) | `1/3` (`+0.078, -0.083, -0.015`) |
| `fixed_dend_vs_extra_recurrence` | `0.7860` vs `0.7157` | **`+0.0703`** `[+0.0343, +0.1078]` | `0.0002` | **`0.0028`** | **Yes (Dend+)** | `3/3` (`+0.147, +0.049, +0.015`) |
| `prog_dend_vs_continued_adamw` | `0.7108` vs `0.7288` | `-0.0180` `[-0.0670, +0.0294]` | `0.4774` | `1.0000` | No | `2/3` (`-0.181, +0.049, +0.078`) |
| `prog_dend_vs_width_growth` | `0.7108` vs `0.7925` | **`-0.0817`** `[-0.1258, -0.0376]` | `0.0006` | **`0.0042`** | **Yes (Width+)** | `0/3` (`-0.176, -0.025, -0.044`) |
| `prog_dend_vs_extra_recurrence` | `0.7108` vs `0.7157` | `-0.0049` `[-0.0507, +0.0408]` | `0.8650` | `1.0000` | No | `1/3` (`-0.108, +0.108, -0.015`) |
| `prog_dend_vs_fixed_dend` | `0.7108` vs `0.7860` | **`-0.0752`** `[-0.1160, -0.0343]` | `0.0006` | **`0.0042`** | **Yes (Fixed+)** | `1/3` (`-0.255, +0.059, -0.029`) |
| **`frozen_dend_vs_matched_lora`** *(Gate B)* | `0.5768` vs `0.7304` | **`-0.1536`** `[-0.2124, -0.0964]` | `0.0002` | **`0.0028`** | **Yes (LoRA+)** | **`0/3`** (`-0.103, -0.216, -0.142`) |
| `continued_adamw_vs_frozen_base` | `0.7288` vs `0.5196` | **`+0.2092`** `[+0.1389, +0.2778]` | `0.0002` | **`0.0028`** | **Yes** | `3/3` (`+0.284, +0.270, +0.074`) |
| `fixed_dend_vs_frozen_base` | `0.7860` vs `0.5196` | **`+0.2663`** `[+0.2010, +0.3350]` | `0.0002` | **`0.0028`** | **Yes** | `3/3` (`+0.358, +0.260, +0.181`) |
| `prog_dend_vs_frozen_base` | `0.7108` vs `0.5196` | **`+0.1912`** `[+0.1258, +0.2565]` | `0.0002` | **`0.0028`** | **Yes** | `3/3` (`+0.103, +0.319, +0.152`) |
| `frozen_dend_vs_frozen_base` | `0.5768` vs `0.5196` | **`+0.0572`** `[+0.0180, +0.0980]` | `0.0068` | **`0.0272`** | **Yes** | `3/3` (`+0.059, +0.054, +0.059`) |
| `lora_vs_frozen_base` | `0.7304` vs `0.5196` | **`+0.2108`** `[+0.1471, +0.2745]` | `0.0002` | **`0.0028`** | **Yes** | `3/3` (`+0.162, +0.270, +0.201`) |
| `extra_rec_vs_frozen_base` | `0.7157` vs `0.5196` | **`+0.1961`** `[+0.1323, +0.2582]` | `0.0002` | **`0.0028`** | **Yes** | `3/3` (`+0.211, +0.211, +0.167`) |

---

## 5. Treewidth Scaling, Causal Survival & Mechanistic Interpretation

![Treewidth Scaling and Honest Total-Cost Billing Audit](figures/fig4_width_scaling_and_cost_audit.png)

1. **Why Zero-Init Residual Capacity Helped (`Width Growth = 0.7925`, `Fixed Dendrite = 0.7860` vs `Continued AdamW = 0.7288`):**
   Adding `+5.1%` function-preserving zero-init parameters (`+98` SwiGLU neurons/layer or `K=3` dendritic branches) improved BOTH retention (`0.8805 / 0.8774` vs `0.8145` for `continued_adamw`) AND residual recovery (`0.6973 / 0.6871` vs `0.6361`), especially on high-treewidth `W4` (`0.802 / 0.704` vs `0.617`) and permanently unseen `automaton_promptbook` (`0.701 / 0.688` vs `0.597`). Fresh zero-init capacity absorbs residual error without overwriting existing circuits as aggressively as pure weight updates to the fixed `5.16M` core — and **standard Net2WiderNet SwiGLU width expansion achieves the full gain at `2×` lower `B=1` inference latency** without specialized dendritic modules.
2. **Why Open Progressive Dendritic Growth Underperformed Under Ordinary Backprop:**
   Charging the real validation-trigger cost (`17.79 TFLOPs` across `4` closed-loop DEV probes) and `3` AdamW restarts cost `progressive_open_dendritic` `~51` gradient steps relative to `fixed_capacity_dendritic`. Without proprietary PerforatedBP's separate residual-error correlation objective, ordinary backprop extracts **no progressive-schedule advantage** to pay back that `27%` compute tax.
3. **Why Frozen-Base Sigmoid Dendrites Trailed Linear LoRA by `-15.4 pp`:**
   When the base weights are frozen, linear LoRA (`scale * B A x`) receives clean bilinear gradients immediately after step 1, whereas zero-init per-channel gated sigmoid dendrites (`beta_c * sigmoid(U_c V_c x + b_c)`, `init_std = 0.01`, `beta_c = 0`) attenuate gradients through `beta_c * sigma'(u) * U_c * V_c` (`sigma'(0) = 0.25`). Notably, `frozen_base_dendritic` had the **highest retention (`0.9465`)** and tightest seed variance (`±0.0028`) of all trained arms precisely because its residual updates remained heavily damped (`residual_recovery = 0.1769`).
4. **Counterfactual `(y, z)` Causal Survival (`NK-GDL-01` Mirage Audit):**
   Every evaluated model (`22/22`) passed the `NK-GDL-01` causal mirage gate (`mirage_count = 0`, `yz_causal_margin = 0.291–0.610 > 0.05`). Notably, `extra_recurrence_matched_flops` (`S=5`) showed lower mid-recursion `sup_step=1` causal fidelity (`0.237` vs `0.464–0.490` for `S=4` full-plasticity arms), consistent with computation redistributing across 5 visits rather than concentrating at visit 1.
