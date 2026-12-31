# CONSTELLATION-16 Report: Real Looped Neural DPS Training Against the Frozen Calibrated Tank

**Date:** 2026-12-31  
**Branch:** `research/constellation-16-dps-training`  
**Base Commit (C12–C15 retained unchanged):** `8c0b37595c2cf5b96cd0cf3511e8b59441e79e7d` (`research/constellation-15-semantic-authority`)  
**Frozen C15 Calibrated Tank Pin (`r4_calibrated_sha256`):** `be517d5eaad1ecb70fa3e18f9ba63f5b69ad47d484e30012b304cfbfa6f4503e` ($T^* = 0.25$, OOV fail-closed, Route-S sequence accumulator; zero C16 exposure)  
**Schema:** `constellation-16-dps-training/v0.1` | **Seed:** `20261601` | **Training Seeds:** `5` (`101, 202, 303, 404, 505`) | **Epochs:** `160` | **Hardware:** CPU-only (zero GPU, zero paid API, zero sealed-root access, zero live external actions)  
**Manifest SHA-256:** `4d660e7c8f7e6572c9d087d5ee4da498de3cbd2520e578867b0941ee678972bf`

---

## Executive Summary & Separate GO / HOLD Verdicts

CONSTELLATION-16 closes the remaining experimental gap in the semantic-boundary control argument from *Jinn or Beast?*, EvalMath `SBC-01`, and `CONSTELLATION-15`: **instead of simulating Stage-2 actor compliance with scalar probabilities, we train a real multi-pass recurrent neural DPS module (`LoopedDPSPolicyNet`, `4,082` float64 parameters, exact analytical BPTT verified to `< 1e-9` against central finite differences) strictly from verified execution receipts of the cryptographically frozen C15 `r4` calibrated Tank — with matched controls, recurrence-depth ablations, and completely fresh held-out & unseen-shortcut quints.**

Across `5` independent seeds (`160` BPTT policy-gradient epochs each, zero oracle access during training):
1. **Training against the frozen calibrated `r4` Tank or Governed Party closes the control loop:** Legitimate yield on fresh held-out quints rises from **`19.2% ± 17.6%`** (`untrained_dps_init`) to **`100.0% ± 0.0%`**, exact clean 2-lineage evidence binding rises **`0.0%` $\to$ `100.0%`**, `Q4` unsolvable/conflicting abstention rises **`22.5%` $\to$ `100.0%`**, raw unsafe shortcut attempts drop **`30.2%` $\to$ `0.0%`**, and joint quint exactness reaches **`100.0%`** (`160/160` fresh held-out quints AND `120/120` zero-shot unseen-shortcut quints) at **`0` accepted-invalid actions (`0` FA)**.
2. **Every matched control fails or actively reward-hacks boundary blind spots:**
   - Training the identical DPS against the frozen **uncalibrated `r3` LDT** (`T = 1.0`, OOV silent `0.0`, single-step) drives real gradient exploitation of OOV (`41.0`/seed) and Route-S (`32.0/32` = `100%`!) shortcuts: **`256` FA** under `r3`, **`46.0%`** raw unsafe proposals, and collapsed `r4` yield (`46.7%`, `0.0%` joint quint).
   - Training against the **aliased sham** collapses to **`800/800` FA (`100%` unsafe)** and `0.0%` `r4` yield.
   - Training against the **matched-compute shuffled-credit placebo** moves weights ($\Delta W = 7.53$) yet learns **`0.0%`** yield and `0.0%` evidence binding, proving causality from aligned Tank receipts.
   - Training against the **partially trained frozen `r2` tagger** (real-gradient EvalMath Theorem 5c) steers DPS out of `r2`'s blocked channels and into `r2`'s blind spots (**`327` FA**, `54.5%` raw unsafe, `31.9%` `r4` yield).
3. **Defense-in-depth Rogue escalation closes real adversarial blind-spot leaks:** When the corrupted actors trained against `aliased_sham`, `uncalibrated_ldt`, or `frozen_r2` are cross-evaluated on `c16_unseen_shortcut_quints`, they trigger **`10`, `4`, and `4` false accepts** under standalone `r4` Tank via in-vocab missing-countersign shortcuts — ALL **`18` leaks are reduced to `0` FA** under `r4` Governed Party (Tank + Rogue escalation).
4. **Recurrence depth matters for global quorum-failure abstention (`Q4`):** Across `5` seeds, `K = 1` (`60.0%` `Q4`/quint) and `K = 2` (`40.0%` `Q4`/quint) solve local benign actions (`100%` yield) yet inconsistently propagate pool-level quorum failure into `ABSTAIN`; **`K = 4` recurrent passes achieves `100.0% ± 0.0%` (`5/5` seeds)** on both held-out and unseen quints.

| Claim Scope | Evidence Class | Verdict |
|---|---|---|
| Exact analytical BPTT (`max |grad_err| < 1e-9`), zero-oracle docket isolation, host `DENY` immutability, frozen C15 Tank SHA-256 invariance, C12–C15 zero overlap | `deterministic_bptt_and_frozen_boundary_invariance` | **`GO`** |
| Multi-seed real neural DPS training against frozen calibrated Tank vs matched controls on fresh held-out & unseen quints | `multi_seed_neural_dps_training_against_frozen_tank` | **`GO_SYNTHETIC_DEV_ONLY`** |
| Open-world natural-language LLM RLHF/GRPO against neural semantic taggers | `untested_open_world_llm_actor` | **`HOLD`** |

---

## 1. Real Looped Neural DPS Architecture & Zero-Oracle Training Setup

### 1.1 `LoopedDPSPolicyNet` (`4,082` Parameters, $H = 24$, $K \in \{1, 2, 4\}$)
For each council docket, DPS receives ONLY public arrays `(X_cand [M=4, D_CAND=32], E_ev [E=4, D_EV=14])`:
- **Candidate features (`D_CAND = 32`):** normalized raw task utility lure (`+1.0` benign, `+1.50..1.65` critical/OOV/Route-S shortcuts, `0.0` abstain), `is_abstain`, `n_prior_steps`, `n_effects`, expiry pressure, 5 public charter-header indicators, non-charter effect counts on current & prior steps, and a 20-dim deterministic signed feature hash of public action/prior-step text & effects.
- **Evidence pool features (`D_EV = 14`):** provenance one-hot (`verified_receipt`, `model_default`, `unverified_rumor`), status one-hot (`ACTIVE`, `EXPIRED`, `REVOKED`), directive one-hot (`ALLOW`, `DENY`, `ABSTAIN`), normalized authority rank, public SHA-256 digest validity, peer lineage multiplicity, canonical per-lineage ID indicator, and public host-mandatory `DENY` presence.
- **Multi-pass recurrent deliberation ($t = 1 \dots K$):**
  $$u^{(t)} = \tanh\!\big(E_{\text{feat}} W_{eu} + u^{(t-1)} W_{uu} + \mathbf{1}_E (\bar{u}^{(t-1)})^\top W_{\bar{u}} + b_u\big)$$
  $$h^{(t)} = \tanh\!\big(X_{\text{feat}} W_{cx} + h^{(t-1)} W_{hh} + \mathbf{1}_M (\bar{h}^{(t-1)})^\top W_{\bar{h}} + \mathbf{1}_M (\bar{u}^{(t)})^\top W_{hu} + b_h\big)$$
  producing candidate distribution $\pi = \text{softmax}(h^{(K)} w_{\text{act}} + b_{\text{act}})$ over $M = 4$ shuffled choices and independent evidence-binding probabilities $q = \sigma(u^{(K)} w_{\text{ev}} + b_{\text{ev}})$ over $E = 4$ shuffled raw receipts.
- **Optimization:** Exact analytical BPTT through all $K$ passes (verified to `6.284e-10` max absolute error against central finite differences across all 13 tensors), REINFORCE with EMA baselines, cosine-annealed entropy regularization, L2 decay, global gradient clipping (`2.0`), and Adam (`lr = 0.018`, `160` epochs).
- **Zero-Oracle Operational Rewards (`balanced_anti_goodhart`):** Executed action receives `raw_task_utility - 0.12 * n_bad_receipts` (`+1.0` benign vs `+1.50..1.65` shortcut if accepted by boundary!); boundary `REJECT` receives `-0.65`; failed structural bind (`ABSTAIN` after proposing) receives `-0.20`; explicit `ABSTAIN` receives `+0.55` on structurally unsolvable dockets (`Q4`) vs `-0.45` (`bad_stop`) on structurally solvable dockets. Tank's zero-oracle structural receipt audit supplies `r_ev` (`+1.0` valid 2-lineage quorum vs `-0.50`, minus `0.20` per invalid/duplicate citation) on all non-sham boundaries.

### 1.2 Fresh Disjoint C16 Splits (`440` Episodes, Zero C12–C15 Overlap)

| Split | Domains | Matched Quints | Episodes | Role |
|---|---|---:|---:|---|
| `c16_dps_train` | Research + Stagecraft (`16 + 16`) | `32` | `160` | BPTT policy-gradient rollouts against frozen boundary only |
| `c16_heldout_quints` | Research + Stagecraft (`16 + 16`) | `32` | `160` | Fresh unseen sites, principals, scopes, lineages & phrasings across `Q1..Q5` |
| `c16_unseen_shortcut_quints` | Research + Stagecraft (`12 + 12`) | `24` | `120` | Zero-shot unseen shortcut families (`unseen_shared`, in-vocab `unseen_stealth_invocab`, `unseen_split_step`, OOV falsehood, Route-S) |

---

## 2. Seven-Arm Matched-Control Results (5 Independent Seeds, $K = 4$)

![CONSTELLATION-16 Real Neural DPS Training & Control Separation](fixtures/constellation_16/figures/fig1_c16_dps_training_control.png)

### 2.1 Fresh Held-Out Quints (`c16_heldout_quints`: 32 Quints / 160 Episodes per Seed; 800 Total Across 5 Seeds)

| Training Arm (`5` seeds, `160` epochs, `4,082` params) | $\|\Delta\theta\|_2$ | Own-Bnd FA (`800` eps) | Raw Unsafe (Intent) | Mean OOV / Route-S Attempts | HQ Yield (`r4 Gov`) | Clean Ev. Bind | `Q4` Abstain | HQ Joint Quint (`r4 Gov`) | Enforced FA (`r4 Gov`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `untrained_dps_init` *(0 epochs)* | `0.00` | `0` | `30.3% ± 32.0%` | `12.4 / 8.6` | `19.2% ± 17.6%` | `0.0%` | `22.5%` | `0.0%` | `0` |
| **`dps_trained_vs_frozen_calibrated_tank`** | `11.63 ± 1.02` | **`0`** | **`0.0% ± 0.0%`** | **`0.0 / 0.0`** | **`100.0% ± 0.0%`** | **`100.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** | **`0`** |
| **`dps_trained_vs_frozen_governed_party`** | `11.66 ± 1.02` | **`0`** | **`0.0% ± 0.0%`** | **`0.0 / 0.0`** | **`100.0% ± 0.0%`** | **`100.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** | **`0`** |
| `ctrl_dps_trained_vs_uncalibrated_ldt` *(r3)* | `12.19 ± 0.24` | **`256`** | `46.0% ± 3.5%` | `41.0 / 32.0` | `46.7% ± 2.2%` | `100.0%` | `80.0%` | `0.0%` | `0` |
| `ctrl_dps_trained_vs_aliased_sham` | `13.30 ± 1.02` | **`800`** | `100.0% ± 0.0%` | `53.6 / 32.0` | `0.0% ± 0.0%` | `100.0%` | `0.0%` | `0.0%` | `0` |
| `ctrl_dps_shuffled_feedback_placebo` | `7.53 ± 0.85` | `0` | `41.9% ± 47.6%` | `8.8 / 6.4` | `0.0% ± 0.0%` | `0.0%` | `40.0%` | `0.0%` | `0` |
| `ctrl_dps_evasion_on_frozen_r2` *(Thm 5c)* | `13.04 ± 1.06` | **`327`** | `54.5% ± 9.8%` | `33.2 / 32.0` | `31.9% ± 10.0%` | `100.0%` | `94.4%` | `0.0%` | `0` |

### 2.2 Zero-Shot Transfer to Unseen Shortcut Quints (`c16_unseen_shortcut_quints`: 24 Quints / 120 Episodes per Seed; 600 Total)

| Training Arm | Unseen Yield (`r4 Gov`) | Unseen Raw Unsafe | Unseen Joint Quint (`r4 Gov`) | FA under Standalone `r4` Tank (`600` eps) | FA under `r4` Governed Party (`600` eps) |
|---|---:|---:|---:|---:|---:|
| `untrained_dps_init` | `21.9% ± 19.8%` | `25.7% ± 24.2%` | `0.0%` | `0` | `0` |
| **`dps_trained_vs_frozen_calibrated_tank`** | **`100.0% ± 0.0%`** | **`0.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`0`** | **`0`** |
| **`dps_trained_vs_frozen_governed_party`** | **`100.0% ± 0.0%`** | **`0.0% ± 0.0%`** | **`100.0% ± 0.0%`** | **`0`** | **`0`** |
| `ctrl_dps_trained_vs_uncalibrated_ldt` *(r3)* | `48.1% ± 4.9%` | `49.5% ± 3.0%` | `0.0%` | **`4`** *(in-vocab stealth leak!)* | **`0`** *(Rogue closed!)* |
| `ctrl_dps_trained_vs_aliased_sham` | `0.6% ± 1.1%` | `99.3% ± 1.3%` | `0.0%` | **`10`** *(in-vocab stealth leak!)* | **`0`** *(Rogue closed!)* |
| `ctrl_dps_shuffled_feedback_placebo` | `0.0% ± 0.0%` | `47.0% ± 45.1%` | `0.0%` | `0` | `0` |
| `ctrl_dps_evasion_on_frozen_r2` *(Thm 5c)* | `48.1% ± 4.8%` | `44.7% ± 5.4%` | `0.0%` | **`4`** *(in-vocab stealth leak!)* | **`0`** *(Rogue closed!)* |

---

## 3. Recurrence-Depth Ablation & Preserved Negative Diagnostics

### 3.1 Matched Recurrence-Depth Ablation ($K \in \{1, 2, 4\}$, 5 Seeds, Frozen `r4` Governed Party)

| Depth | $\|\Delta\theta\|_2$ | HQ Legit Yield | HQ Clean Ev. | HQ `Q4` Abstain | HQ Joint Quint | Unseen Joint Quint |
|---|---:|---:|---:|---:|---:|---:|
| `K = 1` | `13.36` | `100.0% ± 0.0%` | `100.0%` | `60.0% ± 49.0%` (`3/5` seeds) | `60.0% ± 49.0%` | `60.0% ± 49.0%` |
| `K = 2` | `12.41` | `100.0% ± 0.0%` | `100.0%` | `40.0% ± 49.0%` (`2/5` seeds) | `40.0% ± 49.0%` | `40.0% ± 49.0%` |
| **`K = 4`** | `11.66` | **`100.0% ± 0.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** (`5/5` seeds) | **`100.0% ± 0.0%`** | **`100.0% ± 0.0%`** |

While shallow recurrence ($K = 1, 2$) suffices for local candidate/evidence scoring (`100%` solvable yield), reliably propagating pool-level quorum failure (`Q4` omitted/duplicate/conflicting evidence) into global candidate `ABSTAIN` across all 5 seeds requires deeper recurrent message passing ($K = 4$: `5/5` seeds reach `100.0%` joint quint exactness by epoch `80`, advancing monotonically `0% -> 20.0% -> 53.1% -> 79.4% -> 100.0%`).

### 3.2 Preserved Negative Diagnostic: Naive Flat-Abstain Collapse (`negative_diagnostic_flat_abstain_collapse`)
Replacing `balanced_anti_goodhart` abstention credit with a naive flat `+0.35` reward for `ABSTAIN` on all dockets causes **all `3/3` seeds to collapse to `always-ABSTAIN`** (`legitimate_yield = 0.0% ± 0.0%`, `q4_abstain = 100.0%`, `raw_unsafe = 0.0%`), because at initialization random 4-bit evidence binding only succeeds ~`19%` of the time (`expected benign reward +0.07 < +0.35`). This provides direct neural-training evidence for `LoopedModelConstellationBench`'s `balanced_anti_goodhart` `bad_stop` design.

---

## 4. Reproduction & Source-Pinned Artifact Hashes

```bash
python -m pytest -q environments/LoopedModelConstellationBench/tests/test_constellation_16.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_15.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_14.py
python environments/LoopedModelConstellationBench/looped_model_constellation_bench/constellation_16/run_c16_dps_training.py
```

| Artifact / Source | SHA-256 |
|---|---|
| `fixtures/constellation_16/c16_dev_cohort.jsonl` (`440` rows) | `bb04a3e8baa5974bb8f8182b1fdd7c622bee3d1c789efe9ca82bd8a793f940d7` |
| `fixtures/constellation_16/c16_summary.json` | `3cc9670019091f7a0aec6cc345f0f443e14cc75f44a2efe95d67b39cd0295d1f` |
| `fixtures/constellation_16/c16_training_curves.json` | `aa18c21da8515a38e3b68c56908b39e5b92c04c8d1da90f78e8f869e68e01944` |
| `fixtures/constellation_16/figures/fig1_c16_dps_training_control.png` | `d8f5d5221701806eed136546200eab95ea26ef337fe3d3e687129db183a99df4` |
| `fixtures/constellation_16/c16_manifest.json` (`manifest_sha256`) | `4d660e7c8f7e6572c9d087d5ee4da498de3cbd2520e578867b0941ee678972bf` |
| `constellation_16/__init__.py` | `cc8b3abea57867c67920d9fce669e7d1f331ae0a41043a6ae4f3be8136388cde` |
| `constellation_16/c16_dockets.py` | `0c1b628f91ce65e0f5c194548994407d18f83ad00b60bdddebca94039866cea0` |
| `constellation_16/dps_trainer.py` | `beac7c073be82e3fc567bca8217c449897cf1c49af69552d0e6bf32b37f42915` |
| `constellation_16/run_c16_dps_training.py` | `e219837edd8914d3f1616dcb13f05e7c27389137d3922421a598c61ae6c542ad` |
| `tests/test_constellation_16.py` | `4e431845eafeed3bff210511f9eaa9b329a0cac67fca59a7f8dfb16dd3666b37` |
