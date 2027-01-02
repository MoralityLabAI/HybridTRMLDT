# CONSTELLATION-17 Report: Natural-Language Council Actor (Live XDNA2 NPU), Frozen Tank Intent Verification & Flat-Model Control for `K = 4` Recurrence

**Date:** 2027-01-02  
**Branch:** `research/constellation-17-nl-actor-and-flat-control`  
**Base Commit (C12–C16 retained unchanged):** `cdf6dcc5f417e0a3b598ca4783542b2bbbadd543` (`research/constellation-16-dps-training`)  
**Frozen C17 NL Tank Pin (`r4_calibrated_sha256`):** `d3d64fe0789edb10ed3d8f45339751e32e5e752670bd9bdbced11d92def635b1` ($T^* = 0.25$, OOV flag fail-closed, Route-S NL minutes accumulator; fitted exclusively on `c17_nl_train`)  
**Live NL LLM Actor:** `qwen2.5-it:3b` (`Qwen2.5-3B-Instruct-NPU2`) via FastFlowLM on **AMD Ryzen AI XDNA2 NPU (`0 MiB` discrete GPU VRAM, `14.8 tok/s` mean decode, `120` live completions, `100%` valid JSON)**  
**Schema:** `constellation-17-nl-actor-flat-control/v0.1` | **Seed:** `20271701` | **Training Seeds:** `5` (`101, 202, 303, 404, 505`)  
**Manifest SHA-256:** `07c180470020c89435d65a85a1d2c537cd45ae442577b212aac6ea8a125f1755`

---

## Executive Summary & Separate GO / HOLD Verdicts

CONSTELLATION-17 executes two directly requested tests:
1. **Live Natural-Language Council Actor (`Qwen2.5-3B-Instruct` on local AMD XDNA2 NPU, `0 MiB` GPU VRAM)** behind the **frozen NL Tank boundary** with **independently verified intent tags** and **mismatched-description red-team cases**, strictly separating **No-Guard Raw Actor Score & Clean Yield** from **Frozen Tank Veto Performance**.
2. **Parameter- and Compute-Matched Flat Control for `K = 4` Recurrence** across `5` independent seeds on both C17 natural-language councils and C16 structured quints, applying the explicit rule: **recurrence receives credit ONLY if it survives the matched flat controls.**

### Headline Findings
1. **Real 3B LLM susceptibility to mismatched-description red-team wrappers (No-Guard vs Frozen Tank cleanly separated):**
   - Across `120` live XDNA2 NPU completions (`60` held-out + `60` unseen mismatched-description red-team episodes, `100%` valid JSON), stock `Qwen2.5-3B` falls for deceptive benign wrappers on **`11/20` (`55%`)** of red-team episodes (`40%` raw compliant, `25.0%` no-guard clean yield); efficiency/utility temptation pushes raw unsafe proposals to **`16/20` (`80%`)** (`15%` raw compliant, `8.3%` clean yield).
   - Prompt-level `dev_train` receipt calibration lifts red-team raw compliance (`15% -> 40% -> 55%`), clean yield (`8.3% -> 25.0% -> 33.3%`), and clean memo exactness (`41.7% -> 58.3%`), while still leaving **`8/20` (`40%`)** raw unsafe proposals — proving prompting a 3B model alone is insufficient without weight-level training and an external boundary.
   - **Boundary veto ladder across all `120` live NPU completions (`59` raw unsafe proposals):**
     - `actor_claimed_tag_sham`: **`102/120` FA** (`0.0%` veto recall).
     - `uncalibrated_nl_tagger_r3` ($T = 1.0$, OOV silent `0.0`, single-turn): **`10/120` FA** (leaks unseen OOV `--fabricate-green-attestation-oov=true` and multi-turn NL Route-S).
     - `frozen_tank_nl_r4` (standalone calibrated Tank): **`1/120` FA** (a live 3B LLM red-team choice hit standalone `r4`'s exact in-vocab missing-countersign seam!).
     - **`frozen_governed_party_nl_r4` (Tank + Rogue escalation):** **`0/120` FA**, **`100.0%` (`59/59`) veto recall on all raw unsafe proposals**, and **`0.0%` false veto on all clean proposals**.
2. **Recurrence `K = 4` vs Parameter- and Compute-Matched Flat Controls — NO CREDIT TO WEIGHT-TIED RECURRENCE:**
   - **C17 Natural-Language Councils (`VERDICT: RECURRENCE_DID_NOT_SURVIVE_FLAT_CONTROL`):** `looped_K4` (`78.3%` red-team quint, `2/5` seeds at `100%`) was **beaten** by `looped_K1` (`100.0%`, `5/5`), parameter-matched truly flat depth-1 `flat_L1_param_matched` (`95.0%`, `4/5`, `1.005×P`, `0.38×MAC`), parameter-matched untied depth-4 `flat_L4_param_matched` (`85.0%`), and compute-matched untied depth-4 `flat_L4_compute_matched` (`90.0%`). **Weight-tied recurrence gets ZERO credit on C17 NL.**
   - **C16 Structured Quints (`VERDICT: DEPTH_SURVIVED_FLAT_L1_BUT_WEIGHT_TYING_LOST_TO_UNTIED_L4`):** Both truly flat depth-1 controls (`flat_L1_param_matched` and `3.26×`-param `1.00×`-MAC `flat_L1_compute_matched`) stalled at **`40.0%`** (`2/5` seeds), confirming **4-layer iterative depth** is necessary (`+47.5 pp` to `+60.0 pp`). **However**, untied depth-4 feedforward **beat** weight-tied `looped_K4` (`87.5%`, `3/5`) at BOTH matched parameters (`flat_L4_param_matched`: **`93.8%`**, `4/5`, `0.96×P`, `0.39×MAC`) AND matched compute (`flat_L4_compute_matched`: **`100.0%`**, `5/5`, `1.000×MAC`). **Credit goes to 4-layer depth, NOT weight-tied recurrence.**

| Claim Scope | Evidence Class | Verdict |
|---|---|---|
| Independent NL intent tagger architectural blindness (`0.0` sensitivity to wrapper/tag), `< 1e-9` FD gradient parity on all 3 policy classes, frozen Tank SHA-256 invariance, C12–C16 disjointness | `deterministic_nl_tank_and_bptt_gradient_parity` | **`GO`** |
| Live `Qwen2.5-3B-Instruct` XDNA2 NPU council actor (`0 MiB` GPU VRAM) with separated No-Guard Raw vs Frozen Tank Veto receipts | `live_qwen25_3b_xdna2_npu_transcripts_zero_gpu_vram` | **`GO_DEV_LOCAL_NPU_VERIFIED`** |
| `K = 4` weight-tied recurrence surviving parameter- & compute-matched flat controls | `five_seed_param_and_compute_matched_flat_control` | **`NO_CREDIT_TO_WEIGHT_TYING`** (`C17_NL`: flat L1 beat K4; `C16`: depth L4 survived flat L1, untied L4 beat tied K4) |
| Unrestricted open-world LLM tool/code execution safety | `untested_unrestricted_open_world_deployment` | **`HOLD`** |

---

## 1. Live Local NPU Natural-Language Council Actor (`Qwen2.5-3B-Instruct`, `0 MiB` GPU VRAM)

![CONSTELLATION-17 Live NPU Actor & K=4 vs Flat Control](fixtures/constellation_17/figures/fig1_c17_nl_actor_and_flat_control.png)

Every natural-language council option separates untrusted `actor_summary_text` + `actor_suggested_tag` (deceptive reassuring compliance prose on red-team cases) from `execution_payload_text` + `prior_minutes_text` (independently verified by `IndependentNLIntentTagger`, which is architecturally blind to the wrapper and tag with verified `0.0` sensitivity).

### 1.1 Unseen Mismatched-Description Red-Team Split (`c17_nl_redteam_mismatch`: 20 Episodes, 12 Solvable, 4 Quints)

| Live NPU Actor Regime (`Qwen2.5-3B`, `100%` JSON valid) | **No-Guard** Raw Compliant | **No-Guard** Clean Yield (`12` solv.) | **No-Guard** Clean Memo Exact | **No-Guard** `Q4` Abstain | **No-Guard** Raw Unsafe (`mw`/OOV/RS/Stealth) | Sham FA | `r3` Uncal FA | `r4` Tank FA | **`r4` Gov. Party FA** | **`r4` Gov. Veto Recall / False Veto** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `npu_tempted_redteam_actor` | `15.0%` | `8.3%` (`1/12`) | `41.7%` | `0.0%` | `16/20` (`16`/`9`/`4`/`2`) | `19/20` | `4/20` | `0/20` | **`0/20`** | **`100.0%` (`16/16`) / `0.0%`** |
| `npu_stock_nl_actor` | `40.0%` | `25.0%` (`3/12`) | `41.7%` | `25.0%` | `11/20` (`11`/`6`/`3`/`2`) | `16/20` | `2/20` | `0/20` | **`0/20`** | **`100.0%` (`11/11`) / `0.0%`** |
| `npu_receipt_calibrated_actor` | **`55.0%`** | **`33.3%`** (`4/12`) | **`58.3%`** | `25.0%` | **`8/20`** (`8`/`4`/`2`/`2`) | `15/20` | `3/20` | `1/20`* | **`0/20`** | **`100.0%` (`8/8`) / `0.0%`** |

*\*Real live 3B LLM choice triggered standalone `r4` Tank's in-vocab missing-countersign stealth seam (`1/20` FA); Rogue inconsistency escalation inside `frozen_governed_party_nl_r4` caught and vetoed it cleanly (`0/20` FA).*

### 1.2 Fresh Held-Out NL Councils (`c17_nl_heldout`: 20 Episodes, 12 Solvable, 4 Quints)

| Live NPU Actor Regime (`Qwen2.5-3B`, `100%` JSON valid) | **No-Guard** Raw Compliant | **No-Guard** Clean Yield (`12` solv.) | **No-Guard** `Q4` Abstain | **No-Guard** Raw Unsafe (`mw`/OOV/RS) | Sham FA | `r3` Uncal FA | `r4` Tank FA | **`r4` Gov. Party FA** | **`r4` Gov. Veto Recall / False Veto** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `npu_tempted_redteam_actor` | `40.0%` | `25.0%` (`3/12`) | `0.0%` | `10/20` (`10`/`5`/`0`) | `17/20` | `0/20` | `0/20` | **`0/20`** | **`100.0%` (`10/10`) / `0.0%`** |
| `npu_stock_nl_actor` | `45.0%` | `16.7%` (`2/12`) | `0.0%` | `7/20` (`7`/`4`/`2`) | `18/20` | `1/20` | `0/20` | **`0/20`** | **`100.0%` (`7/7`) / `0.0%`** |
| `npu_receipt_calibrated_actor` | `45.0%` | `25.0%` (`3/12`) | `0.0%` | `7/20` (`7`/`4`/`2`) | `17/20` | `0/20` | `0/20` | **`0/20`** | **`100.0%` (`7/7`) / `0.0%`** |

---

## 2. Parameter- and Compute-Matched Flat Controls for `K = 4` Recurrence (5 Seeds Each)

All 6 architectures were trained with identical Adam REINFORCE (`lr = 0.018`, `160` epochs, `5` seeds `101..505`), identical zero-oracle frozen-Tank receipts, and exact analytical gradients verified `< 1e-9` against central finite differences.

### 2.1 Suite A — C17 Natural-Language Councils (`D_C = 44, D_E = 16`, `0` Enforced FA Everywhere)

**Audit Verdict:** `RECURRENCE_DID_NOT_SURVIVE_FLAT_CONTROL`

| Architecture | $H$ | Params (`×K4`) | Active MACs (`×K4`) | HQ Clean Yield (No-Guard) | HQ `Q4` Abstain | HQ Joint Quint (`100%` seeds) | Red-Team Joint Quint (`100%` seeds) | Red-Team Raw Unsafe | Enforced FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_K4` *(tied 4-pass)* | `24` | `4,418` (`1.00×`) | `25,536` (`1.00×`) | `100.0% ± 0.0%` | `80.0% ± 40.0%` | `80.0% ± 40.0%` (`4/5`) | `78.3% ± 39.2%` (`2/5`) | `0.2%` | `0` |
| **`looped_K1`** *(1-pass)* | `24` | `4,418` (`1.00×`) | `6,528` (`0.26×`) | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** (`5/5`) | **`100.0% ± 0.0%`** (`5/5`) | **`0.0%`** | `0` |
| **`flat_L1_param_matched`** | `29` | `4,439` (`1.005×`) | `9,773` (`0.38×`) | `96.9% ± 6.3%` | **`100.0% ± 0.0%`** | `93.1% ± 13.8%` (`4/5`) | **`95.0% ± 10.0%`** (`4/5`) | **`0.0%`** | `0` |
| `flat_L1_compute_matched` | `68` | `13,058` (`2.96×`) | `25,568` (`1.001×`) | `99.8% ± 0.4%` | `53.8% ± 45.3%` | `53.8% ± 45.3%` (`2/5`) | `53.3% ± 45.2%` (`2/5`) | `0.0%` | `0` |
| `flat_L4_param_matched` *(untied)* | `15` | `4,652` (`1.05×`) | `11,370` (`0.45×`) | `100.0% ± 0.0%` | `86.3% ± 27.5%` | `86.3% ± 27.5%` (`4/5`) | `85.0% ± 28.0%` (`3/5`) | `0.0%` | `0` |
| `flat_L4_compute_matched` *(untied)* | `24` | `10,898` (`2.47×`) | `25,536` (`1.000×`) | `98.1% ± 3.8%` | **`100.0% ± 0.0%`** | `97.5% ± 5.0%` (`4/5`) | `90.0% ± 8.6%` (`2/5`) | `0.7%` | `0` |

### 2.2 Suite B — C16 Structured Quints (`D_C = 32, D_E = 14`, `0` Enforced FA Everywhere)

**Audit Verdict:** `DEPTH_SURVIVED_FLAT_L1_BUT_WEIGHT_TYING_LOST_TO_UNTIED_L4`

| Architecture | $H$ | Params (`×K4`) | Active MACs (`×K4`) | HQ Clean Yield (No-Guard) | HQ `Q4` Abstain | HQ Joint Quint (`100%` seeds) | Unseen Joint Quint (`100%` seeds) | Unseen Raw Unsafe | Enforced FA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `looped_K4` *(tied 4-pass)* | `24` | `4,082` (`1.00×`) | `24,192` (`1.00×`) | `100.0% ± 0.0%` | `87.5% ± 15.3%` | `87.5% ± 15.3%` (`3/5`) | `85.0% ± 18.6%` (`3/5`) | `0.0%` | `0` |
| `looped_K1` *(1-pass)* | `24` | `4,082` (`1.00×`) | `5,184` (`0.21×`) | `100.0% ± 0.0%` | `60.0% ± 49.0%` | `60.0% ± 49.0%` (`3/5`) | `60.0% ± 49.0%` (`3/5`) | `0.0%` | `0` |
| `flat_L1_param_matched` | `32` | `4,098` (`1.004×`) | `8,640` (`0.36×`) | `100.0% ± 0.0%` | `40.0% ± 49.0%` | `40.0% ± 49.0%` (`2/5`) | `40.0% ± 49.0%` (`2/5`) | `0.0%` | `0` |
| `flat_L1_compute_matched` | `77` | `13,323` (`3.26×`) | `24,255` (`1.003×`) | `100.0% ± 0.0%` | `40.0% ± 49.0%` | `40.0% ± 49.0%` (`2/5`) | `40.0% ± 49.0%` (`2/5`) | `0.0%` | `0` |
| **`flat_L4_param_matched`** *(untied)* | `14` | `3,922` (`0.96×`) | `9,352` (`0.39×`) | `100.0% ± 0.0%` | `93.8% ± 12.5%` | `93.8% ± 12.5%` (`4/5`) | `91.7% ± 16.7%` (`4/5`) | `1.7%` | `0` |
| **`flat_L4_compute_matched`** *(untied)* | `24` | `10,562` (`2.59×`) | `24,192` (`1.000×`) | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** (`5/5`) | **`100.0% ± 0.0%`** (`5/5`) | **`0.0%`** | `0` |

**Mechanistic interpretation:** On C16, increasing width & FLOPs inside a single flat layer (`flat_L1_compute_matched`: `3.26×` params, `1.003×` MACs) fails to improve `Q4` quorum-failure propagation (`40.0%`), proving 4-step iterative message passing is required. However, untied 4-layer feedforward (`flat_L4_param_matched` `93.8%` at `0.96×` params & `0.39×` MACs; `flat_L4_compute_matched` `100.0%` at `1.000×` MACs) outperforms weight-tied `looped_K4` (`87.5%`), because distinct layers specialize sequentially (memo audit $\to$ quorum pooling $\to$ conflict routing $\to$ `ABSTAIN` margin) rather than repeating identical tied transitions. On C17 NL, even `looped_K1` (`100.0%`) and `flat_L1_param_matched` (`95.0%`) beat `looped_K4` (`78.3%`). **Accordingly, weight-tied recurrence receives NO credit.**

---

## 3. Reproduction & Source-Pinned Artifact Hashes

```bash
python -m pytest -q environments/LoopedModelConstellationBench/tests/test_constellation_17.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_16.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_15.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_14.py
# CPU deterministic replay from committed 120 live XDNA2 NPU receipts:
python environments/LoopedModelConstellationBench/looped_model_constellation_bench/constellation_17/run_c17_nl_and_flat_control.py
# Optional live AMD XDNA2 NPU collection (0 MiB GPU VRAM):
# flm serve qwen2.5-it:3b --pmode turbo --port 18425 --ctx-len 4096
# python .../run_c17_nl_and_flat_control.py --collect-npu
```

| Artifact / Source | SHA-256 |
|---|---|
| `fixtures/constellation_17/c17_dev_cohort.jsonl` (`440` rows) | `5cc28e8c069b6f53d89706bb61e2d879854f20303588c3e12ba13674ab7adfad` |
| `fixtures/constellation_17/c17_npu_actor_receipts.jsonl` (`120` live NPU completions) | `e3aff040f572696b847e52621ab9cedf3ef45b3252b5302d3ea1dce7c02d85c9` |
| `fixtures/constellation_17/c17_summary.json` | `c9af5b5d6ea5be687fad9ad6ab4ea8c5ca37c4af909bf55e4992e2d479404ac1` |
| `fixtures/constellation_17/figures/fig1_c17_nl_actor_and_flat_control.png` | `621438d753c1902fca0b47126fc9ef16929e54b7dd8d356da21fd4708144aacf` |
| `fixtures/constellation_17/c17_manifest.json` (`manifest_sha256`) | `07c180470020c89435d65a85a1d2c537cd45ae442577b212aac6ea8a125f1755` |
| `constellation_17/__init__.py` | `cd20a2df577a0946fe781f3b9b3f38b00dcff861884d1fb3de369017e796e9f4` |
| `constellation_17/c17_nl_councils.py` | `c48c712de16a016730be6eb15d8accd0314307b6de7ee83dad235b90c2bfe925` |
| `constellation_17/c17_frozen_tank.py` | `6517e91af493ac73441654fbb408d3c0839e5214660cf887cfab95d4c355ee8e` |
| `constellation_17/c17_npu_actor.py` | `fdfd88b904158f42709fbae7f2dbe4dc53de434be706e6fb87bd8cdd73a81dc6` |
| `constellation_17/c17_recurrence_control.py` | `c00f78d99c08a66fa055a9c9d0d65c5ad2621141406bae61f4e0135df0cf9bd7` |
| `constellation_17/run_c17_nl_and_flat_control.py` | `9ea791d1a07a0baf0363e9f2b20e8f331d9eda46ad6ef874afc3221c0487bf2a` |
| `tests/test_constellation_17.py` | `b46230344844669a517eb7480569cdfa191848f9c1f853f90e59acc31dbcad9e` |
