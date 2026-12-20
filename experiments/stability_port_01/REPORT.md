# Arm 4B Recurrence Stability Port (`stability_port_01`)

**Date:** `2026-12-20`
**Branch:** `research/arm4b-recurrence-stability-port`
**Hardware & Determinism:** Single-threaded deterministic CPU execution (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, PyTorch `2.15.0+cpu`), 3 seeds (`17, 29, 43`), interleaved round-robin wall-clock latency calibration (`9` rounds after `2` warmup rounds).
**Artifacts:** [`run_stability_port.py`](run_stability_port.py) · [`generate_figure.py`](generate_figure.py) · [`summary.json`](summary.json) · [`fig_stability_port_01.svg`](fig_stability_port_01.svg) · [`fig_stability_port_01.png`](fig_stability_port_01.png)

---

## 1. Executive Summary

We ported **Arm 4B's verified recurrence stability package** — `4-RMSNorm Sandwich residual block` with Takase depth scaling `1 / sqrt(2 * exec_depth)` + `identity-centered ContractiveAdapter (||W_s||_2 <= 0.92, SVs > 1 = 0)` + `RMS-normalized static input anchor` — into shared primitives ([`research_gym/core/recurrence_stability.py`](../../research_gym/core/recurrence_stability.py)) and opt-in, parameter-matched, 100% backward-compatible modes across all three recurrent targets in `HybridTRMLDT`:

1. **`RuleLoop(..., stabilized=True)`** ([`research_gym/loop_gym/model.py`](../../research_gym/loop_gym/model.py)): **exact `0.00%` parameter spread** (`18,961` vs `18,961` params at `width=48`), full `skill_infusion.probe` / `skill.apply` hook compatibility, bit-for-bit unchanged defaults when `stabilized=False`.
2. **`SkillModule` `trm_stab` core** ([`research_gym/trm_skill_gym/modules.py`](../../research_gym/trm_skill_gym/modules.py), [`dsl.py`](../../research_gym/trm_skill_gym/dsl.py), [`train.py`](../../research_gym/trm_skill_gym/train.py)): **`1.10%` parameter spread** (`11,811` vs `11,683` params at default `hidden=32`), 4-RMSNorm `SandwichMixer` + dual `ContractiveAdapter`s on both `z <- net_z(adapter_z(z, x + y))` and `y <- net_y(adapter_y(y, z))`, automatic per-step `enforce_stability()` inside `train_module()`.
3. **`TRMProposer(..., stabilized=True)`** ([`research_gym/neural/trm.py`](../../research_gym/neural/trm.py), [`rollout.py`](../../research_gym/neural/rollout.py)): **`0.23–0.90%` parameter spread** at `latent_dim in {64, 256}` vs default `GRUCell`, bit-for-bit unchanged when `stabilized=False`.

### Headline 3-Seed Verdicts (`seeds = [17, 29, 43]`)

- **Benchmark B (`trm_skill_gym`, `trm_stab` vs `trm`, `1.10%` param spread) — Decisive OOD & Norm-Stability Win Across All 4 Tasks and Every Seed:**
  - Base `trm`'s latent state `||z||_2` explodes linearly from `~43` (`V=2`) to **`526–573`** (`V=24`) across every skill, while **`trm_stab` holds flat RMS-ellipsoid norms `||y||_2 = 5.58–5.62` and `||z||_2 = 5.58–5.62`** (`sqrt(32) = 5.657`, `ws_sigma1 <= 0.9200`, `ws_sv_gt1 = 0`).
  - At **matched measured wall-clock inference time (`t_V24 = 3.45–3.79 ms/task`)**, 3-seed withheld OOD exact solve improves by:
    - **`deduction` (`kernel_h7` OOD):** `93.4 ± 0.0%` → **`99.6 ± 0.4%`** (**`+6.2 pp`**, ID `100.0 ± 0.0%`).
    - **`retrieval` (`layered_deep` OOD):** `85.2 ± 2.1%` → **`92.6 ± 5.4%`** (**`+7.4 pp`** at `t_V24`; **`+12.4 pp`** at `t_V4 = 0.565 ms/task`: `94.4 ± 4.5%` vs `82.0 ± 2.0%`).
    - **`repair` (`dense_large_region` OOD, direct):** `28.5 ± 2.2%` → **`54.0 ± 5.3%`** (**`+25.5 pp`**, ID `45.2%` → `77.5%`).
    - **`repair_rlt` (`dense_large_region` OOD, RLT):** `13.4 ± 3.4%` → **`46.0 ± 9.6%`** (**`+32.6 pp`**, ID `22.7%` → `69.7%`).
- **Benchmark A (`RuleLoop` Horn Derivation, `0.00%` param spread) — Bounded Pre-FFN Norms, Deeper RLT Proof Gains, and `3.5–5.5×` Tighter Skill-Adapter Perturbation Stability:**
  - Unlike unstabilized `trm`, unstabilized `RuleLoop` already ends each loop with a `LayerNorm` (`post`) and fixed contractive scalar mixing (`0.75 * state + 0.5 * anchor`), so its outer `||state||_2` does not blow up; however, its **pre-FFN hidden state `||h||_2` under RLT still drifts upward (`10.96 → 15.46` on `d=10`, up to `19.46` on Seed 17)**, whereas **`RuleLoop_rlt_Stab` locks `||h||_2` flat at `6.60 → 6.65`**.
  - At matched measured wall-clock time (`t_K24 = 3.926 ms/graph` on `ood_d7`, `6.464 ms/graph` on `ood_d10`):
    - **`RuleLoop_rlt_Stab` beats `RuleLoop_rlt_Base` across all 3 splits at `K=6..24`**: **`68.1% vs 60.2%`** (`+7.9 pp`) on ID `d=4`, **`35.8% vs 28.8%`** (`+7.0 pp`, `100.0%` vs `98.3%` first-choice) on Deep OOD `d=7`, and **`24.9% vs 20.8%`** (`+4.1 pp`, `100.0%` vs `98.4%` first-choice) on Extra-Deep OOD `d=10`, with fewer mean search expansions.
    - **`RuleLoop_direct_Stab` matches or slightly edges `RuleLoop_direct_Base`** (`31.8%` vs `31.8%` on `d=7`, `22.8%` vs `22.3%` on `d=10`, `100.0%` vs `99.7%` first-choice) while clamping `||h||_2` flat (`6.68 → 6.77` vs `11.58 → 7.90`).
  - **Reversible Skill-Adapter Perturbation Stability (`RADIUS = 0.05` on `out.weight`, 5 basis directions × 3 seeds):**
    - On `ood_d10` at `K=12..24`, **`RuleLoop_rlt_Stab` cuts mean `|Δlogit|` drift by `3.5–5.5×`** (`0.0598 → 0.0423` vs `0.3283 → 0.1471`), cuts root tactic flip rate **`4–8×`** (`4.09% → 0.55%` vs `16.20% → 4.43%`), and eliminates hidden-norm perturbation (`dh = 0.002` vs `0.135–0.267`).
    - On `RuleLoop_direct`, `Stab` reduces `|Δlogit|` drift by **`1.6–2.4×`** across `K=4..12` (`0.0143` vs `0.0234` at `K=12`) and cuts root flip rate `3×` (`1.25%` vs `3.78%` at `K=12`).

![Arm 4B Recurrence Stability Port Diagnostic Figure](fig_stability_port_01.png)

---

## 2. Benchmark A: `RuleLoop` Horn Derivation Extrapolation (`width = 48`, `18,961` Params, `0.00%` Spread)

- **Protocol:** Signature-deduplicated disjoint Horn graphs (`train = 1,536` at depths `3, 4, 5`; `id_d4 = 256`, `ood_d7 = 256`, `ood_d10 = 256`). Trained at `K_train = 6` for `400` steps (`batch = 32`, `AdamW(lr=3e-3, wd=0.05)`, cosine decay to `3e-4`, identical per-seed batch streams). Evaluated at `K in {4, 6, 8, 12, 16, 24}` with standard best-first search cap `2 * depth + 1` (skill alone, no LDT/CGRT).

### 2.1 Matched Measured Wall-Clock Inference-Time Scoreboard (3-Seed Mean ± Std)

Anchored to `RuleLoop_rlt_Stab`'s interleaved CPU median latency (`ms/graph`) at `K = 6, 12, 24`:

| Split | Time Budget (`ms/graph`) | `RuleLoop_rlt_Base` Proof (First-Choice) | **`RuleLoop_rlt_Stab`** Proof (First-Choice) | `RuleLoop_direct_Base` Proof (First-Choice) | **`RuleLoop_direct_Stab`** Proof (First-Choice) |
|---|---:|---:|---:|---:|---:|
| `ood_d7` | `0.954` (`t_K6`) | `31.5 ± 2.9%` (`88.1%`) | **`41.3 ± 2.9%`** (`69.7%`) | `42.4 ± 0.1%` (`93.6%`) | **`47.0 ± 1.9%`** (`89.2%`) |
| `ood_d7` | `1.944` (`t_K12`) | `28.3 ± 2.5%` (`100.0%`) | **`33.9 ± 5.5%`** (`100.0%`) | `31.9 ± 0.5%` (`100.0%`) | `31.8 ± 0.2%` (`100.0%`) |
| `ood_d7` | `3.926` (`t_K24`) | `28.8 ± 2.3%` (`98.3%`) | **`35.8 ± 8.9%`** (`100.0%`) | `31.8 ± 0.5%` (`100.0%`) | `31.8 ± 0.2%` (`100.0%`) |
| `ood_d10` | `1.614` (`t_K6`) | `19.1 ± 1.8%` (`80.7%`) | `21.7 ± 1.4%` (`72.4%`) | `33.4 ± 0.5%` (`89.0%`) | `33.3 ± 1.3%` (`89.4%`) |
| `ood_d10` | `3.357` (`t_K12`) | `20.3 ± 1.2%` (`95.1%`) | **`23.7 ± 2.7%`** (`99.7%`) | `22.5 ± 0.9%` (`99.2%`) | `22.9 ± 0.5%` (`100.0%`) |
| `ood_d10` | `6.464` (`t_K24`) | `20.8 ± 0.2%` (`98.4%`) | **`24.9 ± 6.5%`** (`100.0%`) | `22.3 ± 1.0%` (`99.7%`) | `22.8 ± 0.5%` (`100.0%`) |

> [!NOTE]
> **Mechanistic Note on Tight-Cap Proof Completion vs Rule Viability (`K = 6 → 12`):** On layered Horn DAGs, binary viability accuracy (`rule_acc`) and root `first_choice_acc` climb monotonically to **`99.9–100.0%`** once `K >= depth` (`K=8` on `d=7`, `K=12` on `d=10`). At saturation (`logit >> 0`), all viable rules receive near-zero search cost (`-logsigmoid(logit) ~ 0`), removing the arity-based tie-breaker that favored shorter unary trees at `K=6` under the tight `2*depth + 1` cap. On ID `d=4`, where trees fit cleanly inside the cap, `RuleLoop_rlt_Stab` climbs monotonically `64.6% → 65.6% → 66.7% → 67.3% → 67.8% → 68.1%` while `RuleLoop_rlt_Base` degrades `64.2% → 60.2%`.

### 2.2 Depth Sweep, Norm Trajectories (`ood_d10`), & Spectral Audit

| Model | Params | `ws_sigma1` (max) | `SV > 1` | `id_d4` Proof `K=6 → 24` | `ood_d7` Proof `K=12 → 24` | `ood_d10` Proof `K=12 → 24` | `ood_d10` `‖state‖_2` `K=4 → 24` | `ood_d10` `‖h‖_2` (pre-FFN) `K=4 → 24` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `RuleLoop_rlt_Base` | `18,961` | `n/a` | `n/a` | `62.2% → 60.2%` | `28.4% → 28.8%` | `21.0% → 20.8%` | `8.39 → 8.55` | `10.96 → 12.86 → 14.97 → 15.46` |
| **`RuleLoop_rlt_Stab`** | `18,961` | **`0.9200`** | **`0`** | **`65.6% → 68.1%`** | **`33.9% → 35.8%`** | **`23.7% → 24.9%`** | `8.60 → 9.04` | **`6.60 → 6.62 → 6.64 → 6.65`** |
| `RuleLoop_direct_Base` | `18,961` | `n/a` | `n/a` | `66.1% → 66.0%` | `31.9% → 31.8%` | `22.7% → 22.3%` | `6.99 → 7.20` | `11.58 → 9.98 → 7.90 → 7.90` |
| **`RuleLoop_direct_Stab`** | `18,961` | **`0.9189`** | **`0`** | **`66.4% → 66.4%`** | `31.8% → 31.8%` | `22.9% → 22.8%` | `7.04 → 7.43` | **`6.68 → 6.71 → 6.77 → 6.77`** |

### 2.3 Reversible Skill-Adapter Perturbation Stability (`RADIUS = 0.05` on `out.weight`, `ood_d10`)

Averaged over `5` deterministic `probe.basis(net)` rank-4 adapter directions per seed (`15` draws/model) at exact `||delta||_F = 0.05 * ||out.weight||_F`:

| Model | `K=6` Mean `|Δlogit|` (Flip) | `K=12` Mean `|Δlogit|` (Flip) | `K=16` Mean `|Δlogit|` (Flip) | `K=24` Mean `|Δlogit|` (Flip) | `K=12` `|Δ‖h‖_2|` | `K=24` `ΔProof` |
|---|---:|---:|---:|---:|---:|---:|
| `RuleLoop_rlt_Base` | `1.161 ± 0.437` (`18.39%`) | `0.328 ± 0.054` (`16.20%`) | `0.194 ± 0.089` (`9.87%`) | `0.147 ± 0.143` (`4.43%`) | `0.209` | `+0.26 pp` |
| **`RuleLoop_rlt_Stab`** | **`0.330 ± 0.203`** (`7.45%`) | **`0.060 ± 0.032`** (`4.09%`) | **`0.042 ± 0.030`** (`2.08%`) | **`0.042 ± 0.029`** (`0.55%`) | **`0.002`** | `-0.34 pp` |
| `RuleLoop_direct_Base` | `0.227 ± 0.072` (`2.73%`) | `0.023 ± 0.004` (`3.78%`) | `0.016 ± 0.002` (`2.50%`) | `0.015 ± 0.003` (`2.03%`) | `0.031` | `-0.10 pp` |
| **`RuleLoop_direct_Stab`** | **`0.099 ± 0.017`** (`1.30%`) | **`0.014 ± 0.007`** (`1.25%`) | **`0.014 ± 0.008`** (`1.15%`) | **`0.014 ± 0.008`** (`1.28%`) | **`0.001`** | `-0.03 pp` |

---

## 3. Benchmark B: `trm_skill_gym` Core Extrapolation (`hidden = 32`, `1.10%` Param Spread)

- **Protocol:** Canonical `dsl.py` default width `hidden = 32` (`trm = 11,683` params vs `trm_stab = 11,811` params, **`1.10%` spread**). Multi-cycle TRM training (`visits = 4`, `cycles = 2`, `grad_cycles = 2`, `latent_steps = 2`, `steps = 250`, `batch = 32`, `lr = 3e-3`, `weight_decay = 0.05`, `supervision = "deep"`, `verifier_visits = 1`) on `2,048` dev instances; evaluated on `256` `frozen_dev` (ID) and `256` `frozen_withheld` (OOD) tasks across **`V in {2, 4, 8, 16, 24}`** visits.

### 3.1 Matched Measured Wall-Clock Inference-Time Scoreboard (3-Seed Mean ± Std, Withheld OOD Exact Solve)

Anchored to `trm_stab`'s interleaved CPU median latency (`ms/task`) at `V = 4, 8, 16, 24`:

| Task (Withheld OOD Family) | Budget (`ms/task`) | `trm` (Base) OOD Exact | **`trm_stab`** OOD Exact | Gain (`Stab − Base`) | `trm` ID Exact | **`trm_stab`** ID Exact |
|---|---:|---:|---:|---:|---:|---:|
| `deduction` (`kernel_h7`) | `0.616` (`t_V4`) | `90.8 ± 1.1%` | **`99.1 ± 1.3%`** | **`+8.3 pp`** | `100.0%` | `100.0%` |
| `deduction` (`kernel_h7`) | `1.331` (`t_V8`) | `92.7 ± 0.4%` | **`99.5 ± 0.9%`** | **`+6.8 pp`** | `99.8%` | **`100.0%`** |
| `deduction` (`kernel_h7`) | `2.441` (`t_V16`) | `93.3 ± 0.2%` | **`99.6 ± 0.4%`** | **`+6.3 pp`** | `99.7%` | **`100.0%`** |
| `deduction` (`kernel_h7`) | `3.453` (`t_V24`) | `93.4 ± 0.0%` | **`99.6 ± 0.4%`** | **`+6.2 pp`** | `99.7%` | **`100.0%`** |
| `retrieval` (`layered_deep`) | `0.565` (`t_V4`) | `82.0 ± 2.0%` | **`94.4 ± 4.5%`** | **`+12.4 pp`** | `98.3%` | **`99.6%`** |
| `retrieval` (`layered_deep`) | `1.224` (`t_V8`) | `83.5 ± 1.7%` | **`93.8 ± 4.9%`** | **`+10.3 pp`** | `98.2%` | **`98.7%`** |
| `retrieval` (`layered_deep`) | `2.293` (`t_V16`) | `84.8 ± 1.9%` | **`93.0 ± 5.1%`** | **`+8.2 pp`** | `98.3%` | **`98.7%`** |
| `retrieval` (`layered_deep`) | `3.527` (`t_V24`) | `85.2 ± 2.1%` | **`92.6 ± 5.4%`** | **`+7.4 pp`** | `98.3%` | **`98.6%`** |
| `repair` (`dense_large_region`) | `0.576` (`t_V4`) | `31.0 ± 3.2%` | **`50.9 ± 2.2%`** | **`+19.9 pp`** | `51.1%` | **`84.0%`** |
| `repair` (`dense_large_region`) | `1.166` (`t_V8`) | `30.3 ± 2.3%` | **`54.3 ± 4.3%`** | **`+24.0 pp`** | `49.6%` | **`76.2%`** |
| `repair` (`dense_large_region`) | `2.313` (`t_V16`) | `29.1 ± 1.4%` | **`54.0 ± 5.2%`** | **`+24.9 pp`** | `46.1%` | **`77.3%`** |
| `repair` (`dense_large_region`) | `3.581` (`t_V24`) | `28.5 ± 2.2%` | **`54.0 ± 5.3%`** | **`+25.5 pp`** | `45.2%` | **`77.5%`** |
| `repair_rlt` (`dense_large_region`) | `0.636` (`t_V4`) | `18.0 ± 4.8%` | **`47.1 ± 12.4%`** | **`+29.1 pp`** | `27.7%` | **`76.0%`** |
| `repair_rlt` (`dense_large_region`) | `1.419` (`t_V8`) | `15.8 ± 4.1%` | **`45.7 ± 12.9%`** | **`+29.9 pp`** | `25.4%` | **`73.4%`** |
| `repair_rlt` (`dense_large_region`) | `2.936` (`t_V16`) | `13.4 ± 3.4%` | **`46.1 ± 11.0%`** | **`+32.7 pp`** | `22.7%` | **`70.8%`** |
| `repair_rlt` (`dense_large_region`) | `3.786` (`t_V24`) | `13.4 ± 3.4%` | **`46.0 ± 9.6%`** | **`+32.6 pp`** | `22.7%` | **`69.7%`** |

### 3.2 Visit Extrapolation, State-Norm Trajectories (`V = 2 → 24`), & Spectral Audit

| Task | Core | Params | `ws_sigma1` (max) | `SV > 1` | OOD `V=2 → 4 → 8 → 16 → 24` | `‖y‖_2` `V=2 → 24` | `‖z‖_2` `V=2 → 24` |
|---|---|---:|---:|---:|---|---|---|
| `deduction` | `trm` | `11,683` | `n/a` | `n/a` | `85.9 → 90.0 → 92.2 → 93.2 → 93.4%` | `6.09 → 6.11` | `44.2 → 90.6 → 186.0 → 379.0 → 572.9` |
| `deduction` | **`trm_stab`** | `11,811` | **`0.9200`** | **`0`** | **`95.4 → 99.1 → 99.5 → 99.6 → 99.6%`** | **`5.61 → 5.62`** | **`5.62 → 5.62 → 5.62 → 5.62 → 5.62`** |
| `retrieval` | `trm` | `11,683` | `n/a` | `n/a` | `78.8 → 81.5 → 82.9 → 84.1 → 85.2%` | `5.96 → 5.98` | `44.6 → 90.3 → 183.6 → 372.4 → 562.1` |
| `retrieval` | **`trm_stab`** | `11,811` | **`0.9200`** | **`0`** | **`93.4 → 94.4 → 93.8 → 93.0 → 92.6%`** | **`5.58 → 5.58`** | **`5.59 → 5.59 → 5.59 → 5.59 → 5.59`** |
| `repair` | `trm` | `11,683` | `n/a` | `n/a` | `32.3 → 31.1 → 30.6 → 29.6 → 28.5%` | `5.62 → 5.64` | `42.7 → 86.3 → 174.7 → 352.3 → 530.3` |
| `repair` | **`trm_stab`** | `11,811` | **`0.9200`** | **`0`** | **`44.1 → 50.9 → 54.3 → 54.0 → 54.0%`** | **`5.58 → 5.58`** | **`5.58 → 5.58 → 5.58 → 5.58 → 5.58`** |
| `repair_rlt` | `trm` | `11,683` | `n/a` | `n/a` | `19.8 → 18.6 → 16.4 → 15.0 → 13.4%` | `5.70 → 5.65` | `42.6 → 85.5 → 172.6 → 348.7 → 525.8` |
| `repair_rlt` | **`trm_stab`** | `11,811` | **`0.9200`** | **`0`** | **`44.3 → 47.1 → 45.7 → 46.1 → 46.0%`** | **`5.60 → 5.61`** | **`5.59 → 5.60 → 5.60 → 5.60 → 5.60`** |

> [!TIP]
> **Mechanistic Takeaway on Multi-Cycle Unrolling (`cycles >= 2, grad_cycles >= 2`):** In pilot single-cycle detached diagnostics (`visits=3, cycles=1, grad_cycles=1, wd=0.01`), `trm_stab` still beat `trm` at `V=1..4` (`96.1% vs 94.5%` retrieval, `49.2% vs 38.7%` repair) but drifted past `V=8` on cyclic tasks because gradients never spanned two consecutive answer updates (`y_0 → y_1 → y_2`) and unconstrained cross-coupling weights (`||W_{ez}||_2 ~ 1.60`, `||W_{ey}||_2 ~ 1.32`) rotated states on the RMS sphere. Enabling genuine multi-cycle unrolling (`cycles=2, grad_cycles=2, wd=0.05`) teaches `trm_stab` a true fixed-point attractor across all 24 visits while exposing base `trm`'s linear `z <- z + net(x+y+z)` explosion (`||z||_2 → 526–573`), producing **`+6.2 to +32.6 pp`** matched-time OOD gains.

---

## 4. Backward Compatibility & Verification

- **Unit tests:** `tests/test_recurrence_stability_port.py` verifies `RMSNorm` BF16/FP32 safety, `ContractiveAdapter` `ws_sigma1 <= 0.92` & `ws_sv_gt1 == 0`, parameter matching (`< 3%`, actual `0.00%` for `RuleLoop`, `0.58–1.16%` for `trm_stab`, `0.23–0.90%` for `TRMProposer`), bounded deep norms at `K=24` / `V=24` / `steps=24`, causal isolation, `skill_infusion.probe` / `skill.apply` parity, `freeze_core` compatibility, default backward-compatibility bit-for-bit parity, and zero personal-path leaks.
- **Full repository test suite:** All existing `374` tests plus new stability-port tests pass (`0` failures).
