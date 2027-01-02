# WIDTH-AIR-TRM-01 — Matched-Data / Matched-Compute Retention Tournament Report

**Combining PR `#88` (`DENDRITE-TRM-01` Net2WiderNet SwiGLU Width Growth) + PR `#87` (`DARBOUX-BLC-02` Explicit Anti-Interference / Retention Training `AIR`)**

- **Base Checkpoint:** `foundry_5m_stagecraft/step_0700_weights.pt` (`5,161,857` unique params, `18.2624 MiB` canonical `zstd -19` MDL, SHA-256 `c89d7d47b96f5c1bd7479d175827d55d245fba0e82aff69456447436bf824500`, `answer_net is net` verified).
- **Hardware & Budget:** Local RTX 5080 via `vramorama` (`1,536 MiB` lease, peak `996 MiB` VRAM, `\$0.00` paid compute). Strict cold FLOP billing: every `AIR` arm pays its frozen-base / specialist teacher logit precomputation (`5.057 TF` in Track 1, `~1.7 TF`/pair in Track 2) inside the arm's total FLOP ceiling (`65.0 TFLOPs` Track 1, `10.0 TFLOPs`/pair Track 2).
- **Firewall & Integrity:** `sealed_confirm_attempts == 0` across all phases; `0` fingerprint overlap across training, DEV, and fresh untouched confirmation cohorts; `5/5` CPU unit tests passing; `0.0` step-0 output drift on all growth arms; `0.0` frozen-core base-weight bit drift under AdamW (`wd = 0.01`) with lossless dense merge (`max_abs_diff < 1e-5`).

---

## 1. Executive Summary (Honest Gate Audit: `1/4` Passed — Sharp Regime Separation)

| Preregistered Gate | Status | Key Verified Contrast (`5,000` Root/Pair Bootstrap + Holm) |
|---|---|---|
| **Gate 1 (Track 1 Architecture Synergy)** | **FAIL** (directional positive) | `width_growth_air` `0.6125` vs `adamw_air` `0.5917` (`+2.08 pp`, `p_holm=0.165`, `2/3` seeds) & vs `lora_air` `0.5861` (`+2.64 pp`, `p_holm=0.165`, `3/3` seeds); `21%` faster `B=1` latency (`86.3 vs 109.4 ms`). |
| **Gate 2a (Track 1 Anti-Forgetting vs New-Only)** | **FAIL** (`K=4` tradeoff) | `width_growth_air` raised base `K=3` retention `+3.46 pp` (`0.8711 vs 0.8365`, `p_holm=0.324`), tied `worst_slice` (`OOD K=4 = 0.204 vs 0.204`). |
| **Gate 2b (Track 1 AIR KL vs Matched Replay-CE, Cold)** | **PASS** | `width_growth_air` beat matched-data `width_growth_replay_ce` by **`+8.81 pp` on Base `K=3` Retention** (`0.8711 vs 0.7830`, `CI95=[+2.52, +15.41] pp`, **`p_holm=0.0152`**) with non-inferior `combined_240` (`0.6125 vs 0.6069`, `+0.56 pp`), **after paying `5.06 TF` cold teacher tax** — plus **`+13.9 pp`** on unseen OOD `automaton_promptbook` (`0.528 vs 0.389`)! |
| **Gate 3 (Track 2 Scaled 16-Pair Composition)** | **FAIL** (Action/Rollout Split) | `width_growth_air` hit `#1` single-step `worst_slice` (`0.7793`, `+6.71 pp` vs base `p_holm=0.0018`, `+1.37 pp` vs `lora_replay_ce` `p_holm=0.0320`), **but dropped `-9.38 pp` on closed-loop rollouts** (`0.5312 vs 0.6250` base, `p_holm=0.0270`; vs `lora_replay_ce` `0.6094`, `p_holm=0.0270`) due to full-plasticity overfitting on `~160` DEV transitions/pair! |

**Core Scientific Lesson:** Combining function-preserving width growth with `AIR` is **regime-dependent** — controlled by the **data-to-plasticity ratio** and the **KL retention–acquisition knob**:
1. **High-data continual adaptation (Track 1, `3,328` transitions, `65.0 TF` cold):** `width_growth_air` is `#1` on `combined_240` (`0.6125`), `#1` on `K=3` (`0.6846`), `#1` on strictly unseen OOD `automaton_promptbook` (`0.528`, `+13.9 pp` over matched `width_growth_replay_ce`), passes **Gate 2b** (`+8.81 pp` base retention over matched `Replay-CE` after paying cold teacher FLOPs), and eliminates LoRA's `27%` inference latency penalty (`86.3 vs 109.4 ms`). However, `lambda_kl = 0.50` slows shifted `K=4` acquisition (`0.204` vs `0.259–0.269` for `Replay-CE`), exposing a clean plasticity–stability frontier.
2. **Low-data multi-specialist composition (Track 2, `16` balanced pairs, `~160` transitions/pair, `10.0 TF` cold):** Updating all `5.425M` weights destabilizes closed-loop multi-step rollouts (`0.5312` vs `0.6250` base) even while winning single-step action accuracy (`0.7793`) — a concrete Goodhart divergence. **Frozen-core LoRA (`lora_replay_ce = 0.6094` rollout, `100%` zero-reg; `lora_air = 0.5833`, `100%` zero-reg) is decisively safer for low-data adapter composition.**
3. **Mechanistic ablation (`width_growth_frozen_core_air`):** Freezing the `5.16M` core and training only `+98` new SwiGLU neurons (`263K` trainable params, exact `0.0` drift, lossless dense merge -> fastest `77.55 ms` `B=1` latency) lost significantly to both full-plasticity `width_growth_air` (`-7.50 pp`, `p_holm_global = 0.0078`) and matched-trainable-param `lora_air` (`-4.86 pp`, `p_holm_global = 0.0240`). **SwiGLU width growth requires full-core co-adaptation; under a frozen core, LoRA (`out_proj + w_down`) dominates MLP-only width extension.**

---

## 2. Track 1 — Continual Acquisition + Retention Tournament (`240` Fresh Untouched Roots, `3` Seeds, `65.0 TFLOPs` Cold)

Every matched-data arm (`*_replay_ce`, `*_air`) consumes the exact same finite per-seed pool (`2,560` new transitions: `50%` `K=4` `W1–W3` + `50%` `K=3` hard `W3–W4` repair/UNSAT; `768` base `K=3` `W1–W4` retention transitions; `automaton_promptbook` strictly unseen). Every `AIR` arm pays `5.057 TFLOPs` for frozen-base teacher logit precomputation out of its `65.0 TFLOPs` cold budget.

| Arm (`65.0 TF` Cold) | Comb-240 | K=3 (204) | Seen Nav (108) | OOD Auto (48) | OOD Rep (48) | OOD K=4 (36) | Base K=3 Ret | K=3 Rec | Worst Slice | `(y,z)` Margin | B=1 ms | MDL (MiB) | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` (`5.16M`) | `0.4667` | `0.5196` | `0.463` | `0.333` | `0.833` | `0.167` | `1.0000` | `0.0000` | `0.1667` | `0.338` | `94.34` | `18.262` | `0` |
| `adamw_new_only` (`5.16M`) | `0.6097` | `0.6748` | **`0.685`** | `0.361` | **`0.965`** | `0.241` | `0.8113` | `0.5272` | `0.2407` | `0.456` | `97.86` | `18.266` | `205` |
| `adamw_replay_ce` (`5.16M`) | `0.6097` | `0.6699` | `0.670` | `0.375` | **`0.965`** | **`0.269`** | `0.8050` | `0.5238` | **`0.2685`** | `0.452` | `87.67` | `18.264` | `205` |
| `adamw_air` (`5.16M`) | `0.5917` | `0.6585` | `0.614` | `0.486` | `0.931` | `0.213` | `0.8679` | `0.4320` | `0.2130` | `0.396` | `90.05` | `18.264` | `189` |
| `lora_air` (`5.43M`, `264K` tr) | `0.5861` | `0.6618` | `0.645` | `0.424` | `0.938` | `0.157` | **`0.9182`** | `0.3844` | `0.1574` | `0.355` | `109.42` | `19.197` | `261` |
| `width_growth_new_only` (`5.43M`) | `0.5972` | `0.6667` | `0.667` | `0.389` | `0.944` | `0.204` | `0.8365` | `0.4830` | `0.2037` | `0.452` | `86.26` | `19.211` | `195` |
| `width_growth_replay_ce` (`5.43M`) | `0.6069` | `0.6683` | `0.660` | `0.389` | **`0.965`** | `0.259` | `0.7830` | **`0.5442`** | `0.2500` | `0.444` | `90.13` | `19.213` | `195` |
| **`width_growth_air` (`5.43M`)** | **`0.6125`** | **`0.6846`** | `0.645` | **`0.528`** | `0.931` | `0.204` | `0.8711` | `0.4830` | `0.2037` | `0.401` | `86.27` | `19.211` | `180` |
| `width_growth_frozen_core_air` (`263K` tr) | `0.5375` | `0.5997` | `0.590` | `0.340` | `0.882` | `0.185` | `0.8805` | `0.2959` | `0.1852` | `0.394` | **`77.55`** | `19.195` | `261` |

- **Zero Mirages:** All `9` arms preserve strong untouched counterfactual `(y, z)` causal margins (`0.338–0.456`, `0/25` NK-GDL mirages).
- **2D Solve-Latency Pareto Frontier:** `width_growth_air` (`61.25%` @ `86.27 ms`), `width_growth_new_only` (`59.72%` @ `86.26 ms`), `width_growth_frozen_core_air` (`53.75%` @ `77.55 ms`). Every `LoRA` and fixed-`5.16M` arm is latency-or-solve dominated on the 2D frontier.
- **AIR's Dual Regularization Signature:** Adding frozen-base KL (`lambda_kl = 0.50`) on top of matched-data `Replay-CE` simultaneously lifts:
  1. **Base `K=3` Retention:** `+8.81 pp` on width growth (`p_holm = 0.0152`, **Gate 2b PASS**) and `+6.29 pp` on AdamW (`p = 0.0328`).
  2. **Unseen OOD Topology (`automaton_promptbook`, `n=48`):** `+13.9 pp` on width growth (`0.528 vs 0.389`) and `+11.1 pp` on AdamW (`0.486 vs 0.375`).
  3. **Tradeoff:** Reduces `OOD K=4` acquisition by `-5.5 pp` (`0.204 vs 0.259` on width growth; `0.213 vs 0.269` on AdamW), suggesting that moderating or annealing `lambda_kl` (e.g., `0.15–0.25`) is the natural next ablation to capture both halves of the frontier.

![Track 1 Retention vs Acquisition Frontier](figures/fig1_track1_retention_vs_acquisition.png)
![Track 1 Per-Slice Heatmap and Latency Pareto](figures/fig2_track1_slices_and_pareto.png)
![Track 1 DEV Learning Curves under Equal Cold TFLOPs](figures/fig3_track1_learning_curves.png)

---

## 3. Track 2 — Scaled 16-Pair Multi-Specialist Composition Tournament (`10.0 TFLOPs` Cold / Pair)

Scaled to `16` balanced pairs (4-regular graph across all `8` Stagecraft specialist domains — `2×` PR `#87`'s 8-pair pilot) with full R14 BPTT specialist teachers (`12.0 TF` each), strictly matched `(5A + 5B + 6Ret)` data for `Replay-CE` and `AIR`, strict `10.0 TF` cold per-pair FLOP cap (billing `spec_A + spec_B + base_ret` teacher logits into `AIR`), and `192` verified closed-loop `StagecraftOracle.verify()` rollouts per arm (`12`/pair).

| Arm (`10.0 TF` Cold / Pair) | Slice A | Slice B | Base Retain | Mean 3-Slice | Worst-Slice | Zero-Reg Pass | Closed-Loop Rollout (`n=192`) | Billed TF | Steps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_base` (`0 TF`) | `0.7652` | `0.8372` | `0.8333` | `0.8119` | `0.7122` | `0.0%` | **`0.6250`** | `0.00` | `0.0` |
| `naive_linear_blend` (`0 TF`) | `0.8268` | `0.8880` | `0.8685` | **`0.8611`** | `0.7754` | `93.8%` | `0.5938` | `0.00` | `0.0` |
| `lora_joint_sft` (`+5.1%`, no retain) | `0.8138` | `0.8828` | `0.8594` | `0.8520` | `0.7708` | `87.5%` | `0.5417` | `9.87` | `43.0` |
| **`lora_replay_ce` (`+5.1%`, matched data)** | `0.8190` | `0.8776` | `0.8698` | `0.8555` | `0.7656` | **`100.0%`** | **`0.6094`** | `9.87` | `43.0` |
| `lora_air` (`+5.1%`, PR `#87` incumbent) | `0.8073` | `0.8815` | `0.8633` | `0.8507` | `0.7585` | **`100.0%`** | `0.5833` | `9.95` | `36.5` |
| `width_growth_replay_ce` (`+5.1%`, full) | `0.8151` | `0.8867` | **`0.8711`** | `0.8576` | `0.7663` | `87.5%` | `0.5417` | `9.98` | `30.0` |
| `width_growth_air` (`+5.1%`, full) | **`0.8294`** | **`0.8893`** | `0.8639` | `0.8609` | **`0.7793`** | `93.8%` | `0.5312` | `9.97` | `25.2` |

### Why Track 2 Exposed a Crucial Action-vs-Rollout Split
1. **Goodhart Split on Full-Plasticity Width Growth:** `width_growth_air` won `#1` single-step `worst_slice` (`0.7793`, `+6.71 pp` over frozen base `p_holm = 0.0018`, `+1.37 pp` over `lora_replay_ce` `p_holm = 0.0320`, `10/16` pairs over `lora_air`), yet dropped significantly on closed-loop multi-step rollouts (`0.5312`, `-9.38 pp` vs `frozen_base` `p_holm = 0.0270`, `-7.81 pp` vs `lora_replay_ce` `p_holm = 0.0270`). Updating all `5.425M` weights on `~160` DEV transitions per pair (`~34K` trainable params/transition) memorizes single-step actions while eroding multi-step rollout stability.
2. **Cold-Budget Advantage of `lora_replay_ce` Under Well-Aligned Specialists:** When specialists are trained via full R14 BPTT (rather than aggressive final-visit-only updates as in PR `#87`), even `naive_linear_blend` retains `93.8%` zero-reg and `0.5938` rollouts at `0 TF`. Under strict `10.0 TF` cold billing, `lora_replay_ce` (`43` steps, `0` teacher tax) slightly edges `lora_air` (`36.5` steps after paying `~1.7 TF` teacher pass) on rollout (`0.6094 vs 0.5833`), worst-slice (`0.7656 vs 0.7585`), and retention (`0.8698 vs 0.8633`), both achieving **`100%` (`16/16`) zero-regression pass rate**.

![Track 2 Scaled 16-Pair Multi-Specialist Composition Tournament](figures/fig4_track2_16pair_composition.png)

---

## 4. Actionable Transfer Protocol for Inky's Math / MRMB Composition

1. **Match Plasticity to Data Regime:**
   - For **adapter composition with hundreds of examples per task** (Inky Math + MRMB): keep the base core **frozen** (`LoRA`) rather than unfreezing all parameters with width growth, to avoid Track 2's closed-loop trajectory drift (`-7.8 pp`).
   - Reserve **full-plasticity function-preserving width growth + AIR** for **large-scale continual post-training** (`>=3K` examples / multi-epoch runs like Track 1), where it takes `#1` combined solve (`0.6125`), `#1` OOD topology transfer (`0.528`), and `21%` faster inference than LoRA.
2. **Always Run Matched-Data `Replay-CE` Alongside `AIR` Under Cold FLOP Parity:**
   - `AIR` KL is cold-FLOP positive whenever the base policy is genuinely threatened (`Gate 2b PASS`: `+8.81 pp` retention, `+13.9 pp` OOD transfer in Track 1), but `Replay-CE` avoids the teacher-pass tax and acquires shifted tasks faster (`+5.5 pp` on `K=4`).
   - On Inky Math/MRMB, sweep `lambda_kl ∈ {0.0 (Replay-CE), 0.15, 0.50 (AIR)}` on matched data and evaluate **end-to-end executable proof/problem completion** (never single-step token accuracy alone!).
