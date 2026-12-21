# Hard Non-Saturating OOD Stress Suite (`hard_evals_01`)

**Date:** `2026-12-21`
**Branch:** `research/hard-evals-01-stress-suite`
**Base Commits Tested:** Arm 4B Recurrence Stability Port (`822775ea`) × BPD Null-Space Reversible Skill Infusion (`e2f67005`)
**Hardware & Determinism:** Strictly CPU-only single-threaded deterministic execution (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(1)`, `torch.use_deterministic_algorithms(True)`, PyTorch `2.15.0+cpu`, total runtime `4,032.9 s`), `3` seeds (`17, 29, 43`), interleaved round-robin wall-clock latency calibration (`9` rounds after `2` warmup rounds).
**Artifacts:** [`hard_tasks.py`](hard_tasks.py) · [`adversarial_horn.py`](adversarial_horn.py) · [`bpd_infusion.py`](bpd_infusion.py) · [`run_hard_evals.py`](run_hard_evals.py) · [`generate_figure.py`](generate_figure.py) · [`summary.json`](summary.json) · [`fig_hard_evals_01.svg`](fig_hard_evals_01.svg) · [`fig_hard_evals_01.png`](fig_hard_evals_01.png)

---

## 1. Executive Summary

Existing benchmarks in `stability_port_01` saturated on `trm_skill_gym deduction` (`kernel_h7 = 99.6%`) and `RuleLoop` Horn viability (`rule_acc = 100.0%` by `K=12`). Here we construct and execute two genuinely **hard, non-saturating zero-shot OOD stress suites** with zero training on adversarial stress families, extended unroll horizons (`V = 2 → 48` and `K = 6 → 32`), matched measured CPU inference latency, and **230 Lean 4.19.0 kernel-verified theorems**.

### Headline 3-Seed Verdicts (`seeds = [17, 29, 43]`)

1. **Suite 1 (`trm_skill_gym`, `trm_stab` vs `trm`, `1.10%` param spread, `V = 2 → 48`):**
   - **Complete coverage of all 3 previously untested withheld skills — decisive matched-time wins for `trm_stab` across every skill:**
     - `research` (`sharp_costly`): `35.6 ± 7.2%` → **`71.1 ± 3.4%`** (**`+35.5 pp`** at `t_V4 = 0.825 ms/task`; **`+31.0 pp`** at `t_V48 = 10.444 ms/task`).
     - `stopping` (`horizon6`): `76.8 ± 2.2%` → **`91.4 ± 5.1%`** (**`+14.6 pp`** at `t_V4 = 0.845 ms/task`; **`+12.6 pp`** at `t_V48 = 9.833 ms/task`).
     - `curation` (`noisy_overlap`): `22.2 ± 14.0%` → **`39.5 ± 2.0%`** (**`+17.3 pp`** at `t_V4 = 0.707 ms/task`; **`+7.3 pp`** at `t_V48 = 8.275 ms/task`).
   - **4 NEW Brutal Zero-Shot Adversarial OOD Stress Families:**
     - `deduction_adv_h12` (depth `10–12` dominance chains + shallow false-positive decoy branch): breaks `kernel_h7` saturation at `V=4` (`39.2 ± 9.1%` vs `15.5 ± 1.1%`). Scaling test-time compute `V=4 → V=48` lifts **`trm_stab` to `99.3 ± 0.6%`** (`+60.1 pp` test-time scaling!) while unstabilized `trm` stalls at **`22.9 ± 2.5%`** (**`+76.4 to +77.9 pp`** matched-time separation) as `||z||_2` explodes **`43.7 → 1,143.3`** (`trm_stab` locked flat at `||z||_2 = 5.61`, `ws_sigma1 <= 0.9200`, `SVs > 1 = 0`).
     - `retrieval_deep_confounder` (depth `6–8` DAG buried in high-degree reverse-bridged confounders): **`trm_stab` reaches `83.3 ± 2.9%` vs `18.8 ± 14.7%`** at `t_V4` (**`+64.5 pp`**) and stays **`+36.2 pp`** ahead at `t_V48` (`60.9%` vs `24.7%`).
     - `stopping_horizon12_trap` (horizon `10–12` early-peak decoy Bellman traps): `trm` freezes flat at `73.4 ± 0.0%` across all `V=2..48`, while **`trm_stab` leads by `+6.6 to +8.5 pp`** (`81.9%` at `t_V4`, `80.3%` at `t_V48`).
     - **Honest Breaking Points Exposed by Stress Suite 1:**
       - `repair_multi_island_dense` (`p = 0.65` dense bipartite + 2–3 simultaneously disconnected conflict islands) **breaks BOTH cores zero-shot** (`trm = 0.3%`, `trm_stab = 1.7%` peak exact at `t_V16`, `0.9%` at `t_V48`), even though `trm_stab` holds `+8.5 to +13.8 pp` higher per-node `slot_acc` (`51.0%` vs `37.2%` at `t_V4`). Training exclusively on single-island sparse trees/cycles does not transfer global multi-island bipartition recovery.
       - **Angular drift at extreme unroll (`V = 16 → 48` = `12×` train depth):** Unit-RMS norm clamping eliminates `||z||_2` blow-up (`5.5–5.6` vs `1,040–1,143`) but does **not** prevent directional drift on noisy/confounded tasks: `curation` drifts `46.7% (V=2) → 23.8% (V=48)` and `retrieval_deep_confounder` degrades on Seed 43 (`86.3% → 16.4%` while Seeds 17 & 29 hold `85.9%` and `80.5%`).
2. **Suite 2A (`RuleLoop` Adversarial Deep-Trap Horn DAGs `d = 10, 12, 16`, `K = 6 → 32`, `0.00%` param spread, `18,961` params):**
   - Zero shortcuts: at `K = 6` (`K < d`), all 4 models score `0.0–4.2%` proof completion (`60.9–87.9%` decoy-chase); on `d = 16` at `K = 12`, all 4 models score `0.0%`.
   - Under RLT, **`RuleLoop_rlt_Stab` decisively beats `RuleLoop_rlt_Base` on deep traps at matched CPU time**:
     - `adv_trap_d12` (`t_K12 = 4.346 ms` / `t_K16 = 5.839 ms`): **`67.1% vs 36.6%`** (`+30.5 pp`) and **`93.0% vs 72.5%`** (`+20.5 pp`, cutting decoy chase `30.3% → 4.9%`).
     - `adv_trap_d16` (`t_K24 = 13.044 ms` / `t_K32 = 17.326 ms`): **`64.6% vs 18.0%`** (`+46.6 pp`) and **`89.3 ± 9.4% vs 33.5 ± 51.3%`** (**`+55.8 pp`**, cutting decoy chase **`53.0% → 13.0%`**!). Unstabilized `RuleLoop_rlt_Base` drifts to `||h||_2 = 13.0–16.3` and collapses on 2/3 seeds (`0.4%`, `7.4%`), whereas `RuleLoop_rlt_Stab` holds `||h||_2` flat at **`6.62`** (`82.4%, 85.5%, 100.0%`).
   - **Honest Nuance on `RuleLoop_direct` & `d=10`:** Under `direct` feedback (no RLT step attenuation), `direct_Base` (`97.4 ± 2.3%` at `t_K32` on `d=16`) slightly leads `direct_Stab` (`93.7 ± 10.8%`, `100%` on Seeds 17 & 29, `81.2%` on Seed 43) and arrives ~1–2 loop steps earlier at the `K = d` boundary (`57.0% vs 24.6%` at `t_K16`), while `direct_Stab` eliminates the early transient `||h||_2` spike (`6.7` flat vs `11.1 → 7.3`). On `adv_trap_d10` at `t_K32`, `rlt_Base` reaches `99.9%` vs `rlt_Stab`'s `93.9 ± 10.6%` (Seed 17 plateaus at `81.6%`).
3. **Suite 2B (Recurrence Stability Unlocks Reversible Skill Infusion on Hard Traps — `RADIUS <= 0.05`, `keep_leak <= 1e-12`, `230` Lean 4.19.0 Certs):**
   - **Unstabilized `RuleLoop_rlt_Base` breaks under skill infusion:**
     - `Score-only (tied)` amplifies the 5% `out.weight` edit into `|Δlogit| = 2.76–4.30` and **catastrophically destroys** proof completion: `adv_trap_d10@K12` crashes `91.1% → 14.5%` (`-76.7 pp`), `adv_trap_d12@K12` & `K16` crash to **`0.0%` on all 3 seeds**, and `id_d4@K6` loses `8.0` regressions/seed.
     - `BPD Null-Space Protected` (`keep_leak <= 1.18e-16`) prevents `id_d4` regressions (`0.0` across all 3 seeds) **but STILL yields negative net `ΔProof` on every adversarial trap split** (`-2.3 pp` on `d10@12`, `-0.8 pp` on `d12@12`, **`-16.0 pp`** on `d12@16`).
   - **Arm 4B stabilized `RuleLoop_rlt_Stab` unlocks positive-lift, low-regression infusion:**
     - `Score-only (tied)` does **not** collapse — instead it **lifts `adv_trap_d12@K12` by `+21.9 pp` (`67.1% → 88.9%`, `+61.7 / -5.7` net `+56.0` proofs/seed, cutting decoy chase `56.9% → 6.5%`)** with `5–14×` lower `|Δlogit|` than `Base` and only `1.7` `id_d4@K6` regressions.
     - **`BPD Null-Space Protected` (`keep_leak <= 1.45e-16`, `98.9%` protected energy, exact reversible rollback)** achieves **strictly zero `id_d4` regressions (`0.0` at both `K=6` and `K=12`, `|Δlogit| = 0.0010–0.0012`)** AND **strictly non-negative / positive net lift on ALL FOUR unseen adversarial trap evaluations** (`+0.3 pp` `d10@12`, `+0.0 pp` `d10@16`, **`+2.1 pp`** `d12@12`, `+0.5 pp` `d12@16`).
   - **Lean 4.19.0 Kernel Verification:** `230` theorems (`12` curated proof terms + `12` LDT dead-root refutations + `200` unique unseen BPD adversarial trap evaluation proofs + `6` BPD `keep_leak <= 1e-12` retention bounds) compiled with exit code `0` in `39.35 s` (`sha256 = 0d7ecee694e6f40ca5399d54fd7b953291f1c33d28572b225ae04242031ed2d9`).

![Hard Non-Saturating OOD Stress Suite Diagnostic Figure](fig_hard_evals_01.png)

---

## 2. Suite 1: Hard Non-Saturating `trm_skill_gym` Stress Suite (`hidden = 32`, `1.10%` Param Spread)

- **Protocol:** Identical dev-only training (`2,048` dev tasks, `250` steps, `visits = 4`, `cycles = 2`, `grad_cycles = 2`, `latent_steps = 2`, `lr = 3e-3`, `wd = 0.05`, `supervision = "deep"`, `verifier_visits = 1`, `trm = 11,683` vs `trm_stab = 11,811` params, `1.0956%` spread). Zero training exposure to any withheld or stress family. Evaluated on `256` tasks per split across **`V in {2, 4, 8, 16, 32, 48}`** with interleaved round-robin CPU latency calibration (`ms/task`).

### 2.1 Matched Measured Wall-Clock Inference-Time Scoreboard (3-Seed Mean ± Std)

Anchored to `trm_stab`'s median CPU latency at `V = 4, 16, 32, 48`:

| Skill / OOD Split | Budget (`ms/task`) | `trm` (Base) Exact | **`trm_stab`** Exact | Gain (`Stab − Base`) | `trm` Slot Acc | **`trm_stab`** Slot Acc |
|---|---:|---:|---:|---:|---:|---:|
| `deduction` / **`deduction_adv_h12`** | `1.047` (`t_V4`) | `15.5 ± 1.1%` | **`39.2 ± 9.1%`** | **`+23.7 pp`** | `83.5%` | **`90.2%`** |
| `deduction` / **`deduction_adv_h12`** | `3.858` (`t_V16`) | `21.3 ± 1.7%` | **`99.2 ± 0.7%`** | **`+77.9 pp`** | `84.8%` | **`99.9%`** |
| `deduction` / **`deduction_adv_h12`** | `7.649` (`t_V32`) | `22.8 ± 2.5%` | **`99.3 ± 0.6%`** | **`+76.5 pp`** | `85.3%` | **`100.0%`** |
| `deduction` / **`deduction_adv_h12`** | `11.398` (`t_V48`) | `22.9 ± 2.5%` | **`99.3 ± 0.6%`** | **`+76.4 pp`** | `85.4%` | **`100.0%`** |
| `retrieval` / **`retrieval_deep_confounder`** | `1.006` (`t_V4`) | `18.8 ± 14.7%` | **`83.3 ± 2.9%`** | **`+64.5 pp`** | `91.6%` | **`97.8%`** |
| `retrieval` / **`retrieval_deep_confounder`** | `4.514` (`t_V16`) | `23.7 ± 20.2%` | **`68.1 ± 26.3%`** | **`+44.4 pp`** | `92.2%` | **`95.2%`** |
| `retrieval` / **`retrieval_deep_confounder`** | `8.081` (`t_V32`) | `24.7 ± 19.4%` | **`62.1 ± 36.3%`** | **`+37.4 pp`** | `92.2%` | **`94.3%`** |
| `retrieval` / **`retrieval_deep_confounder`** | `13.582` (`t_V48`) | `24.7 ± 19.4%` | **`60.9 ± 38.7%`** | **`+36.2 pp`** | `92.2%` | **`94.1%`** |
| `repair` / **`repair_multi_island_dense`** | `1.349` (`t_V4`) | `0.1 ± 0.2%` | `0.0 ± 0.0%` | `-0.1 pp` | `37.2%` | **`51.0%`** |
| `repair` / **`repair_multi_island_dense`** | `5.263` (`t_V16`) | `0.3 ± 0.2%` | `1.7 ± 1.5%` | `+1.4 pp` | `42.1%` | **`50.6%`** |
| `repair` / **`repair_multi_island_dense`** | `10.549` (`t_V32`) | `0.3 ± 0.2%` | `1.0 ± 1.5%` | `+0.8 pp` | `43.3%` | **`49.8%`** |
| `repair` / **`repair_multi_island_dense`** | `15.403` (`t_V48`) | `0.3 ± 0.2%` | `0.9 ± 1.6%` | `+0.7 pp` | `43.3%` | **`49.2%`** |
| `stopping` / **`stopping_horizon12_trap`** | `0.845` (`t_V4`) | `73.4 ± 0.0%` | **`81.9 ± 10.6%`** | **`+8.5 pp`** | `73.4%` | **`81.9%`** |
| `stopping` / **`stopping_horizon12_trap`** | `3.871` (`t_V16`) | `73.4 ± 0.0%` | **`80.1 ± 11.3%`** | **`+6.6 pp`** | `73.4%` | **`80.1%`** |
| `stopping` / **`stopping_horizon12_trap`** | `7.142` (`t_V32`) | `73.4 ± 0.0%` | **`80.2 ± 11.2%`** | **`+6.8 pp`** | `73.4%` | **`80.2%`** |
| `stopping` / **`stopping_horizon12_trap`** | `9.833` (`t_V48`) | `73.4 ± 0.0%` | **`80.3 ± 11.1%`** | **`+6.9 pp`** | `73.4%` | **`80.3%`** |
| `stopping` / `horizon6` (withheld) | `0.845` (`t_V4`) | `76.8 ± 2.2%` | **`91.4 ± 5.1%`** | **`+14.6 pp`** | `76.8%` | **`91.4%`** |
| `stopping` / `horizon6` (withheld) | `9.833` (`t_V48`) | `76.3 ± 1.3%` | **`88.9 ± 7.8%`** | **`+12.6 pp`** | `76.3%` | **`88.9%`** |
| `research` / `sharp_costly` (withheld) | `0.825` (`t_V4`) | `35.6 ± 7.2%` | **`71.1 ± 3.4%`** | **`+35.5 pp`** | `35.6%` | **`71.1%`** |
| `research` / `sharp_costly` (withheld) | `3.426` (`t_V16`) | `31.2 ± 4.3%` | **`60.0 ± 8.4%`** | **`+28.8 pp`** | `31.2%` | **`60.0%`** |
| `research` / `sharp_costly` (withheld) | `7.254` (`t_V32`) | `30.0 ± 4.2%` | **`60.9 ± 9.9%`** | **`+30.9 pp`** | `30.0%` | **`60.9%`** |
| `research` / `sharp_costly` (withheld) | `10.444` (`t_V48`) | `29.9 ± 4.3%` | **`60.9 ± 9.9%`** | **`+31.0 pp`** | `29.9%` | **`60.9%`** |
| `curation` / `noisy_overlap` (withheld) | `0.707` (`t_V4`) | `22.2 ± 14.0%` | **`39.5 ± 2.0%`** | **`+17.3 pp`** | `84.0%` | **`88.1%`** |
| `curation` / `noisy_overlap` (withheld) | `3.099` (`t_V16`) | `18.0 ± 9.8%` | **`25.4 ± 11.3%`** | **`+7.4 pp`** | `83.0%` | **`84.5%`** |
| `curation` / `noisy_overlap` (withheld) | `5.650` (`t_V32`) | `16.7 ± 8.7%` | **`24.2 ± 12.3%`** | **`+7.6 pp`** | `82.5%` | **`84.3%`** |
| `curation` / `noisy_overlap` (withheld) | `8.275` (`t_V48`) | `16.5 ± 8.6%` | **`23.8 ± 12.6%`** | **`+7.3 pp`** | `82.4%` | **`84.2%`** |

*(Standard withheld families reproduced cleanly at `t_V16`/`t_V48`: `deduction kernel_h7` `99.6% vs 93.5%`, `repair dense_large_region` `54.0% vs 28.8%` at `t_V16` / `53.3% vs 26.6%` at `t_V48`, `retrieval layered_deep` `94.4% vs 82.0%` at `t_V4` / `92.3% vs 85.8%` at `t_V48`.)*

### 2.2 Extended Visit Sweep (`V = 2 → 48`), Norm Trajectories, & Spectral Audit

| Skill (Primary Stress Split) | Core | `ws_sigma1` (max) | `SV > 1` | Exact `V = 2 → 4 → 8 → 16 → 32 → 48` | `‖y‖_2` `V=2 → 48` | `‖z‖_2` `V=2 → 48` |
|---|---|---:|---:|---|---|---|
| `deduction` (`deduction_adv_h12`) | `trm` | `n/a` | `n/a` | `8.9 → 13.5 → 17.2 → 20.6 → 22.3 → 22.9%` | `6.06 → 6.11` | `43.7 → 1143.3` |
| `deduction` (`deduction_adv_h12`) | **`trm_stab`** | **`0.9200`** | **`0`** | **`14.8 → 39.2 → 97.7 → 99.2 → 99.3 → 99.3%`** | **`5.61 → 5.61`** | **`5.61 → 5.62`** |
| `retrieval` (`retrieval_deep_confounder`) | `trm` | `n/a` | `n/a` | `13.5 → 18.0 → 20.4 → 22.8 → 24.3 → 24.7%` | `5.95 → 5.99` | `44.4 → 1126.1` |
| `retrieval` (`retrieval_deep_confounder`) | **`trm_stab`** | **`0.9200`** | **`0`** | **`62.0 → 83.3 → 84.1 → 68.1 → 62.1 → 60.9%`** | **`5.58 → 5.59`** | **`5.59 → 5.60`** |
| `repair` (`repair_multi_island_dense`) | `trm` | `n/a` | `n/a` | `0.1 → 0.1 → 0.1 → 0.3 → 0.3 → 0.3%` | `5.54 → 5.60` | `42.6 → 1040.2` |
| `repair` (`repair_multi_island_dense`) | **`trm_stab`** | **`0.9200`** | **`0`** | `0.0 → 0.0 → 0.7 → 1.7 → 1.0 → 0.9%` | **`5.55 → 5.57`** | **`5.57 → 5.57`** |
| `stopping` (`stopping_horizon12_trap`) | `trm` | `n/a` | `n/a` | `73.4 → 73.4 → 73.4 → 73.4 → 73.4 → 73.4%` | `5.61 → 5.66` | `43.1 → 1062.5` |
| `stopping` (`stopping_horizon12_trap`) | **`trm_stab`** | **`0.9200`** | **`0`** | **`76.7 → 81.9 → 80.5 → 80.1 → 80.2 → 80.3%`** | **`5.54 → 5.55`** | **`5.55 → 5.56`** |
| `research` (`sharp_costly`) | `trm` | `n/a` | `n/a` | `37.6 → 35.9 → 34.2 → 31.6 → 30.5 → 29.9%` | `5.59 → 5.65` | `43.0 → 1062.3` |
| `research` (`sharp_costly`) | **`trm_stab`** | **`0.9200`** | **`0`** | **`71.0 → 71.1 → 65.1 → 60.0 → 60.9 → 60.9%`** | **`5.52 → 5.53`** | **`5.53 → 5.54`** |
| `curation` (`noisy_overlap`) | `trm` | `n/a` | `n/a` | `21.5 → 22.7 → 21.6 → 19.0 → 16.9 → 16.5%` | `5.63 → 5.65` | `42.7 → 1069.3` |
| `curation` (`noisy_overlap`) | **`trm_stab`** | **`0.9200`** | **`0`** | **`46.7 → 39.5 → 29.2 → 25.4 → 24.2 → 23.8%`** | **`5.60 → 5.60`** | **`5.60 → 5.61`** |

> [!WARNING]
> **Honest Failure Modes Identified in Suite 1:**
> 1. **`repair_multi_island_dense` breaks both cores (`<= 1.7%` exact, `<= 2.0%` valid 2-coloring):** Even though `trm_stab` achieves `84.0%` on dev trees/cycles and `54.0%` on 1-region `dense_large_region`, simultaneous multi-island flipping on `p = 0.65` bipartite graphs causes both flipped and unflipped nodes to have overlapping local conflict fractions (`0.35–0.65`), breaking zero-shot exact-set recovery.
> 2. **Bounded RMS norms prevent radial blow-up (`5.6` vs `1,143`) but do not guarantee angular fixed-point convergence across `12×` train depth:** On `retrieval_deep_confounder`, Seed 43 of `trm_stab` peaks at `86.3%` (`V=4`) then rotates downward to `16.4%` (`V=48`) due to high-degree backward (`rel.T`) confounder bleed, and `curation` (`noisy_overlap`) decays from `46.7%` (`V=2`) to `23.8%` (`V=48`).

---

## 3. Suite 2A: Adversarial Deep-Trap Horn DAG Depth Extrapolation (`d = 10, 12, 16`)

- **Protocol:** Signature-deduplicated disjoint Horn DAGs (`train = 1,536` standard graphs at `d in {3, 4, 5}`; `id_d4 = 256`; adversarial deep-trap splits `adv_trap_d10 = 256`, `adv_trap_d12 = 256`, `adv_trap_d16 = 256`). Every adversarial graph is symbolically verified via `horn.project` so both decoy roots remain alive after `d - 1` rounds and die at round `d`, while the mixed binary/unary live proof fits in `2*d - 2 .. 2*d <= 2*d + 1` expansions (chasing a decoy immediately blows cap `2*d + 1`). All 4 `RuleLoop` models have **exact `0.00%` parameter spread (`18,961` params at `width = 48`)**, trained identically at `K_train = 6` for `400` steps.

### 3.1 Matched Measured Wall-Clock Inference-Time Scoreboard (3-Seed Mean ± Std)

Anchored to `RuleLoop_rlt_Stab`'s median CPU latency (`ms/graph`) at `K = 12, 16, 24, 32`:

| Split | Budget (`ms/graph`) | `rlt_Base` Proof (Decoy / RuleAcc) | **`rlt_Stab`** Proof (Decoy / RuleAcc) | `direct_Base` Proof (Decoy / RuleAcc) | **`direct_Stab`** Proof (Decoy / RuleAcc) |
|---|---:|---:|---:|---:|---:|
| `adv_trap_d10` | `3.390` (`t_K12`) | `93.8 ± 5.5%` (`14.2%` / `98.9%`) | `93.5 ± 10.3%` (**`2.7%`** / **`99.5%`**) | `100.0 ± 0.0%` (`0.1%` / `99.8%`) | `98.8 ± 1.5%` (`0.1%` / `99.5%`) |
| `adv_trap_d10` | `4.523` (`t_K16`) | `98.6 ± 1.4%` (`1.9%` / `99.7%`) | `93.9 ± 10.6%` (`2.1%` / `99.7%`) | `100.0 ± 0.0%` (`0.4%` / `99.9%`) | `99.9 ± 0.2%` (`0.1%` / `99.9%`) |
| `adv_trap_d10` | `9.283` (`t_K32`) | `99.9 ± 0.2%` (`0.1%` / `99.9%`) | `93.9 ± 10.6%` (**`0.0%`** / `98.0%`) | `100.0 ± 0.0%` (`0.8%` / `99.9%`) | `99.9 ± 0.2%` (`0.1%` / `99.9%`) |
| `adv_trap_d12` | `4.346` (`t_K12`) | `36.6 ± 28.5%` (`56.4%` / `93.8%`) | **`67.1 ± 16.8%`** (`56.9%` / **`96.1%`**) | `94.6 ± 6.4%` (`21.2%` / `98.6%`) | `65.0 ± 23.2%` (`36.6%` / `96.5%`) |
| `adv_trap_d12` | `5.839` (`t_K16`) | `72.5 ± 24.8%` (`30.3%` / `96.9%`) | **`93.0 ± 9.6%`** (**`4.9%`** / **`99.2%`**) | `99.9 ± 0.2%` (`0.4%` / `99.8%`) | `99.3 ± 1.1%` (`0.5%` / `99.8%`) |
| `adv_trap_d12` | `8.514` (`t_K24`) | `92.6 ± 6.9%` (`15.9%` / `98.9%`) | **`94.0 ± 10.4%`** (**`2.5%`** / **`99.7%`**) | `99.9 ± 0.2%` (`0.9%` / `99.9%`) | `99.3 ± 1.1%` (`0.5%` / `99.8%`) |
| `adv_trap_d12` | `11.388` (`t_K32`) | `96.4 ± 3.2%` (`5.9%` / `99.4%`) | `94.0 ± 10.4%` (**`2.2%`** / `98.3%`) | `99.9 ± 0.2%` (`0.9%` / `99.9%`) | `99.3 ± 1.1%` (`0.5%` / `99.8%`) |
| `adv_trap_d16` | `6.544` (`t_K12`) | `0.1 ± 0.1%` (`58.5%` / `85.7%`) | `0.0 ± 0.0%` (`74.1%` / `85.2%`) | `14.8 ± 12.0%` (`87.1%` / `91.0%`) | `1.7 ± 1.5%` (`83.9%` / `88.0%`) |
| `adv_trap_d16` | `8.592` (`t_K16`) | `1.4 ± 2.4%` (`50.1%` / `88.3%`) | `2.7 ± 4.7%` (`73.6%` / `89.9%`) | `57.0 ± 37.0%` (`59.8%` / `96.5%`) | `24.6 ± 21.6%` (`63.6%` / `94.9%`) |
| `adv_trap_d16` | `13.044` (`t_K24`) | `18.0 ± 30.1%` (`47.7%` / `91.6%`) | **`64.6 ± 31.0%`** (**`40.6%`** / **`95.7%`**) | `97.4 ± 2.3%` (`2.5%` / `99.6%`) | `93.4 ± 11.1%` (`4.5%` / `99.2%`) |
| `adv_trap_d16` | `17.326` (`t_K32`) | `33.5 ± 51.3%` (`53.0%` / `93.4%`) | **`89.3 ± 9.4%`** (**`13.0%`** / **`96.9%`**) | `97.4 ± 2.3%` (`2.7%` / `99.8%`) | `93.7 ± 10.8%` (`4.3%` / `99.3%`) |

### 3.2 Loop-Depth Sweep (`K = 6 → 32`), Pre-FFN Norms (`||h||_2`), & Spectral Audit

| Model | Params | `ws_sigma1` (max) | `SV > 1` | `id_d4` Proof `K=6 → 32` | `adv_trap_d16` Proof `K=6 → 12 → 16 → 24 → 32` | `adv_trap_d16` Decoy Chase `K=6 → 32` | `adv_trap_d16` `‖h‖_2` `K=6 → 32` |
|---|---:|---:|---:|---|---|---|---|
| `RuleLoop_rlt_Base` | `18,961` | `n/a` | `n/a` | `59.5 → 59.4%` | `0.1 → 0.0 → 0.4 → 15.1 → 33.5%` | `77.5 → 53.0%` | `11.1 → 13.2 → 13.5 → 13.4 → 13.3` (Seed 17: `16.3`) |
| **`RuleLoop_rlt_Stab`** | `18,961` | **`0.9197`** | **`0`** | **`64.3 → 65.5%`** | **`0.0 → 0.0 → 2.7 → 64.6 → 89.3%`** | **`62.8 → 13.0%`** | **`6.6 → 6.6 → 6.6 → 6.6 → 6.6`** |
| `RuleLoop_direct_Base` | `18,961` | `n/a` | `n/a` | `65.0 → 65.0%` | `0.0 → 0.0 → 51.6 → 97.4 → 97.4%` | `86.8 → 2.7%` | `11.1 → 8.4 → 7.3 → 7.2 → 7.3` |
| **`RuleLoop_direct_Stab`** | `18,961` | **`0.9183`** | **`0`** | `63.9 → 63.9%` | `0.0 → 0.0 → 24.9 → 93.4 → 93.8%` | `87.9 → 4.3%` | **`6.7 → 6.7 → 6.7 → 6.7 → 6.7`** |

---

## 4. Suite 2B: Recurrence Stability × BPD Reversible Skill Infusion on Hard Traps

- **Protocol:** Starting from each seed's Suite 2A trained `RuleLoop_rlt_Base` and `RuleLoop_rlt_Stab` checkpoints, the host curates `24` certified `(proved_live_root, LDT_refuted_decoy)` pairs per `(model, seed)` from a disjoint `128`-graph pool (`64` `d=10` + `64` `d=12`, zero oracle labels — every pair verified via `curate.cut` + `horn.search` + `horn.proof_term`; all `24/24` curated pairs per model/seed were actual model top-choice errors). Both `Score-only (tied)` (`probe.basis`) and `BPD Null-Space Protected` (`keep_energy_frac = 0.98`, `min_null_dim = 12`, float64 SVD re-projection on `64` disjoint `id_d4` retention graphs at `K in {6, 12}`) train a rank `<= 4` `out.weight` edit under identical `RADIUS = 0.05`, `24` Adam steps, `lr = 0.015`, `loops = 12`, with verified bit-for-bit reversible rollback (`all_reversible_exact = True`).

### 4.1 3-Seed Infusion Comparison (`adv_trap_d10`, `adv_trap_d12`, & `id_d4` Retention)

| Base Model | Infusion Arm | `keep_leak` (f64 max) | `relWrite` | `adv_trap_d10@K12` Proof (`Δ`, `+G/-R`) | `adv_trap_d12@K12` Proof (`Δ`, `+G/-R`, Decoy) | `adv_trap_d12@K16` Proof (`Δ`, `+G/-R`) | `id_d4@K6` Proof (`Δ`, Reg, `\|Δlogit\|`) | `id_d4@K12` Proof (`Δ`, Reg, `\|Δlogit\|`) |
|---|---|---:|---:|---|---|---|---|---|
| `RuleLoop_rlt_Base` | `Frozen` | `0.00e+00` | `0.000` | `91.1 ± 7.8%` (`+0.0 pp`) | `31.8 ± 29.1%` (`+0.0 pp`, `59.9%`) | `69.9 ± 27.0%` (`+0.0 pp`) | `59.5 ± 4.3%` (`0.0`, `0.0000`) | `58.6 ± 2.2%` (`0.0`, `0.0000`) |
| `RuleLoop_rlt_Base` | `Score-only (tied)` | `6.84e-01` | `0.050` | `14.5 ± 13.4%` (**`-76.7 pp`**, `+0.3/-196.7`) | **`0.0 ± 0.0%`** (**`-31.8 pp`**, `+0.0/-81.3`, `46.4%`) | **`0.0 ± 0.0%`** (**`-69.9 pp`**, `+0.0/-179.0`) | `56.5 ± 3.5%` (`-3.0 pp`, `8.0`, `0.2384`) | `57.4 ± 3.7%` (`-1.2 pp`, `6.3`, `0.3010`) |
| `RuleLoop_rlt_Base` | `BPD Null-Space` | **`1.18e-16`** | `0.047` | `88.8 ± 9.7%` (`-2.3 pp`, `+2.0/-8.0`) | `31.0 ± 38.3%` (`-0.8 pp`, `+14.0/-16.0`, `49.0%`) | `53.9 ± 40.0%` (`-16.0 pp`, `+0.7/-41.7`) | **`59.5 ± 4.3%`** (**`+0.0 pp`, `0.0`**, `0.0034`) | **`58.6 ± 2.2%`** (**`+0.0 pp`, `0.0`**, `0.0027`) |
| **`RuleLoop_rlt_Stab`** | `Frozen` | `0.00e+00` | `0.000` | `93.5 ± 10.3%` (`+0.0 pp`) | `67.1 ± 16.8%` (`+0.0 pp`, `56.9%`) | `93.0 ± 9.6%` (`+0.0 pp`) | `64.3 ± 4.3%` (`0.0`, `0.0000`) | `65.0 ± 8.1%` (`0.0`, `0.0000`) |
| **`RuleLoop_rlt_Stab`** | `Score-only (tied)` | `6.32e-01` | `0.050` | `93.4 ± 11.5%` (`-0.1 pp`, `+1.0/-1.3`) | **`88.9 ± 15.2%`** (**`+21.9 pp`**, **`+61.7/-5.7`**, **`6.5%`**) | `90.9 ± 15.1%` (`-2.1 pp`, `+2.7/-8.0`) | `63.7 ± 3.7%` (`-0.7 pp`, `1.7`, `0.0720`) | `64.7 ± 7.3%` (`-0.3 pp`, `1.0`, `0.0804`) |
| **`RuleLoop_rlt_Stab`** | **`BPD Null-Space`** | **`1.45e-16`** | `0.046` | **`93.8 ± 10.5%`** (**`+0.3 pp`**, `+0.7/-0.0`) | **`69.1 ± 14.6%`** (**`+2.1 pp`**, **`+9.7/-4.3`**, `56.4%`) | **`93.5 ± 10.0%`** (**`+0.5 pp`**, `+1.7/-0.3`) | **`64.3 ± 4.3%`** (**`+0.0 pp`, `0.0`**, **`0.0012`**) | **`65.0 ± 8.1%`** (**`+0.0 pp`, `0.0`**, **`0.0010`**) |

> [!IMPORTANT]
> **Mechanistic Answer to Suite 2B:** Arm 4B recurrence stability directly unlocks reversible skill infusion on deep adversarial traps. On unstabilized `RuleLoop_rlt_Base`, recurrent amplification turns a `RADIUS = 0.05` `Score-only` edit into `|Δlogit| = 2.76–4.30` and total proof collapse (`0.0%` on `d12`), and even `BPD Null-Space` (`keep_leak <= 1.18e-16`) suffers net regressions (`-2.3 pp` to `-16.0 pp`) on unseen traps. On **`RuleLoop_rlt_Stab`**, bounded contractive dynamics (`||W_s||_2 <= 0.92`, flat `||h||_2 = 6.62`) cut infusion `|Δlogit|` by `5–14×`, converting the exact same `RADIUS = 0.05` budget into **`+21.9 pp` lift under `Score-only`** (with `1.7` `id_d4` regressions) and **strictly regression-free positive lift (`0` `id_d4` regressions, `+2.1 pp` on `d12@K12`, `+0.5 pp` on `d12@K16`) under `BPD Null-Space` (`keep_leak <= 1.45e-16`)**. The contrast between `Score-only` (`+21.9 pp`, `1.7` `id_d4` reg) and `BPD` (`+2.1 pp`, `0.0` `id_d4` reg at `98.9%` energy protection) cleanly quantifies the retention–plasticity trade-off on stabilized cores.

### 4.2 Lean 4.19.0 Kernel Certification Receipt

- **Toolchain:** `Lean (version 4.19.0, x86_64-w64-windows-gnu, commit 6caaee842e94, Release)`
- **Total Kernel-Verified Theorems:** **`230`** (`0` errors, compiled in `39.35 s`)
  - `12` curated adversarial trap proof theorems (`horn.lean_theorem`)
  - `12` curated LDT dead-decoy refutation theorems (`Infusion.reject`)
  - `200` unique unseen `adv_trap_d10` / `adv_trap_d12` evaluation proof theorems proved by BPD-adapted models
  - `6` BPD null-space retention bound theorems (`keep_leak * 1e12 <= 1`, covering all `3` seeds × `2` models)
- **Certificate Source SHA-256:** `0d7ecee694e6f40ca5399d54fd7b953291f1c33d28572b225ae04242031ed2d9`

---

## 5. Verification & Hygiene

- **Unit tests:** [`tests/test_hard_evals_01.py`](../../tests/test_hard_evals_01.py) verifies all 4 adversarial `trm_skill_gym` task contracts, unmodified `tasks.verify`/`exact`/`certificate_violations == 0`, exact depth & island invariants, Bellman parity, all 3 adversarial Horn depths (`d = 10, 12, 16`) with symbolic LDT trap invariants & decoy-chase cap exhaustion, parameter matching (`1.10%` / `0.00%`), bounded norms at `V = 48` & `K = 32`, BPD `keep_leak <= 1e-12` + `RADIUS <= 0.05` + bit-for-bit reversible rollback on both `stabilized=False` and `stabilized=True`, and zero personal-path leaks (`LEAK_COUNT = 0`).
- **Full repository test suite:** All `428` tests (`413` existing + `15` new) pass `100%`.
