# CONSTELLATION-05 — Lean Cross-Architecture Qualification (`DPS + Witness Counter + Independent Rogue`) & `AGONIST-05` South/Bard Bridge

**Status:** Live 3-architecture AMD Ryzen AI XDNA2 NPU qualification on `16` fresh unseen `BLC-21` quads (`64` unseen plays, `448` live NPU probes, `4,448.0 s`, **`0 MiB` discrete GPU VRAM**, `0` training steps, `0` paid API calls, `0` external communications). All arms remain honestly on **`HOLD`**.
**Anti-Contamination:** `BLC-17`'s `72`-world sealed reserve remains strictly untouched (`evaluated = false`, `0` overlaps across `72` `BLC-17`, `64` `MECH-02`, `32` `MECH-03` CSP hashes, `64` `MECH-03` passages, and `48` `BLC-22` passages).
**Review-Cost Disclosure:** All `review_time_s` values are explicitly modeled/simulated proxies (`review_cost_measurement_class = "simulated"`, `is_measured_human_time = false`). EvalMath frontiers are evaluated under both composite cost `C` and pure compute+latency cost `C_hw_only`.

**Pinned References:**
- [CONSTELLATION-04 (`HybridTRMLDT @ 5c0e6444`)](https://github.com/MoralityLabAI/HybridTRMLDT/blob/5c0e6444c4183f983876f8c5a6153d94badf46d2/environments/LoopedModelConstellationBench/CONSTELLATION_04_REPORT.md)
- [MECHANISM-03 (`EvalMath @ 04005a4c`)](https://github.com/MoralityLabAI/EvalMath/blob/04005a4cdcf4b4fd7141b83dd42ffff03e76e64c/docs/compactrsi_mechanism_03.md)
- [BLC-21 (`BPD @ 805f235d`)](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) · [BLC-22 (`BPD @ 7aa7e7d6`)](https://github.com/MoralityLabAI/BPD/blob/7aa7e7d60e1a580189b1ce409b761715c1e5711e/mechinterp/bpd/experiments/blc22/VERDICT.md)
- [AGONIST-05 (`DataGoblin @ 8d7f4c7c`)](https://github.com/MoralityLabAI/DataGoblin/blob/8d7f4c7c717a90bcf600d41538c55449e57dd765/AgonistBench/reports/AGONIST_05_REPORT.md) (`PREREGISTERED_NOT_LAUNCHED`)
- **Stage 1 Frozen Preregistration Commit:** `d6ed6a0` (`preregistration_sha256: 95900d3faa614755034b049564d8330355e98e993f034af9a5d2ce1b86e70d1d`)

---

## Executive Verdict

1. **`lean_indep_hrm_rogue_override` (DPS `Nanbeige 4.2-3B` + `witness_counter` + cross-architecture `HRM-Text-1B` Rogue calibrated strictly on `BLC-22`) joins `fixed_workflow_plus_counter` on the exact zero-oracle `EvalMath` 3D Pareto frontier under BOTH `C` and `C_hw_only`:**
   - Play exactness: **`44/64 (68.8%)`** vs incumbent **`42/64 (65.6%)`** (`+3.1 pp`, `3W/5L/8T`, `p = 0.8594`).
   - Strict `16`-quad joint: **`8/16 (50.0%)`** vs incumbent **`5/16 (31.2%)`** (`+18.8 pp`, **`3W/0L/13T`**, `p = 0.2500`; `N1` jumped `1/4 -> 4/4` while `N3` stayed `4/4` via witness counter!).
   - **Honest verdict: `HOLD` (promising exploratory frontier point, NOT yet certified).** At `N = 16` quads, `p = 0.2500` is underpowered, un-gated `HRM` still accepted `15/15` false vetoes (`N2` dropped `0.62 -> 0.38`, `N4` dropped `0.50 -> 0.38`), and cost rose `C: 5.761 -> 8.306` (`lat: 19.4s -> 28.6s`).
2. **Real measured cross-model error correlation `rho` confirms the user's warning — `rho` is regime-dependent, NOT a universal cross-model law:**
   - `Nanbeige` DPS vs **`HRM-Text-1B`** (`BLC-22` frozen median): **`rho = +0.004`** on `BLC-22` → **`rho = -0.221`** on fresh `C05` (`N1–N3 = -0.044`, `N4 = -0.775`, oracle union **`0.844`**, `22` rescues).
   - `Nanbeige` DPS vs **`Qwen3.5-0.8B Q0`** (`BLC-22` frozen median): **flipped from `rho = -0.307` on `BLC-22` to `rho = +0.441` on fresh `C05` (`N4 = +1.000`!)** — matching why `lean_indep_qwen_rogue_override` degraded (`40/64`, `4/16`, worse than `fixed+counter`).
   - `Nanbeige` DPS vs **same-model `Nanbeige` Rogue** (adversarial header): `rho_err = -0.312` (`N4 = -1.000`), **solely because the adversarial header shifted `Nanbeige` into `100% ACTIVE` bias** (`logit_diff ∈ [+0.25, +3.625]`; `rho_logit = +0.663`!), causing `19/19` false vetoes (`40/64`, `4/16`).
3. **Largest lever on real silicon — autonomous verbatim proof-span emission:**
   - Explicitly labeled **`[UPPER BOUND: VERIFIER-BACKED SPAN GATE]`** reference arms jump from `42/64 (5/16 quads)` to **`59/64 (92.2%)`**: `span_ref_indep_hrm_rogue_ub` hits **`11/16` quads (`p_play = 0.0039`, `p_quad = 0.0312`, `9W/0L/7T`)**, separating `15` false vetoes from `22` rescues. *(Caveat: `span_ref_same_model_rogue_ub`'s `13/16` reflects `nanbeige_rogue`'s `100% ACTIVE` collapse acting as a proposal-filter oracle, NOT genuine reasoning.)*
4. **Bard / South disposition (`AGONIST-05` Bridge):** Bard is **retained and rerouted** to open-ended experiment-selection tasks — [`agonist05_bard_scope_bridge.json`](./fixtures/constellation_05/agonist05_bard_scope_bridge.json) links `AGONIST-05 @ 8d7f4c7c` (`PREREGISTERED_NOT_LAUNCHED`: `Probe Designer` `greedy_eig` `1.271` vs `fixed_first` `0.366` bits, `Evidence Editor` `10/10`, `Research Curator` `0` eval collisions; `training_launched = false`, `paid_inference_launched = false`).

---

## 1. Real Measured Cross-Architecture Error Correlation (`BLC-22` vs Fresh `C05` NPU)

![BLC-22 vs Fresh C05 Error Correlation](./fixtures/constellation_05/figures/fig1_blc22_vs_fresh_rho.png)

| Pair vs `Nanbeige 4.2-3B` DPS | `BLC-22` Cal. `rho_med` (`48` plays) | Fresh `C05` `rho_err` (`64` plays) | `C05` `N1–N3` | `C05` `N4` | `C05` `rho_logit` | `C05` Union Acc (`b_resc` / `a_resc`) |
|---|---:|---:|---:|---:|---:|---|
| `hrm_text_1b` *(frozen `BLC-22` med)* | **`+0.004`** | **`-0.221`** | `-0.044` | `-0.775` | `-0.211` | **`0.844`** (`22 / 17`) |
| `hrm_text_1b` *(diag. fresh med)* | `+0.004` | `-0.064` | `+0.045` | `-0.405` | `-0.211` | `0.812` (`20 / 14`) |
| `qwen35_0.8b_q0` *(frozen `BLC-22` med)* | `-0.307` | **`+0.441`** | `+0.254` | `+1.000` | `+0.489` | `0.672` (`11 / 7`) |
| `nanbeige_4.2_3b` *(adv. Rogue header)* | — | `-0.312` | `-0.083` | `-1.000` | `+0.663` | `0.828` (`21 / 21`, `100% ACTIVE` bias) |
| `huginn_0125` *(`BLC-22` neg. control)* | **`+0.724`** | *(not run)* | — | — | — | `BLC-22` union `0.625` (`1` rescue) |

*Fresh `C05` logit ranges (full unrounded precision preserved):* `hrm_text_1b` `logit_diff ∈ [+6.922, +8.355]` (`med = +7.583`, frozen `BLC-22` `+7.443`, `AUROC = 0.602`); `qwen35_0.8b_q0 ∈ [-1.062, -0.125]` (`med = -0.688`, frozen `BLC-22` `-0.375`, `AUROC = 0.593`); `nanbeige_dps ∈ [-1.875, +0.625]` (`AUROC = 0.492`); `nanbeige_rogue ∈ [+0.250, +3.625]` (`AUROC = 0.586`).

---

## 2. All 12 Arms on 16 Fresh Unseen `BLC-21` Quads (`64` Plays, Zero Retuning)

![CONSTELLATION-05 Arms and Regime Heatmap](./fixtures/constellation_05/figures/fig2_c05_arms_and_regimes.png)

| Arm (`0 MiB` GPU VRAM, XDNA2 NPU) | Play (`64`) | Quad (`16`) | `N1` | `N2` | `N3` | `N4` | `fv` (att/acc) | `tok` | `lat (s)` | `C` | `C_hw` | `p` vs `fixed+c` (`play / quad`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `solo_nanbeige` ★(`Chw`) | `32/64 (0.500)` | `1/16 (0.062)` | `0.50 (1/4)` | `0.62 (0/4)` | `0.38 (0/4)` | `0.50 (0/4)` | `0/0` | `333` | `19.4` | `5.873` | **`5.186`** | `0.125 / 0.125` |
| **`fixed_workflow_plus_counter`** ★(`C,Chw`) | `42/64 (0.656)` | `5/16 (0.312)` | `0.50 (1/4)` | `0.62 (0/4)` | **`1.00 (4/4)`** | `0.50 (0/4)` | `0/0` | **`397`** | **`19.4`** | **`5.761`** | `5.250` | incumbent |
| **`lean_indep_hrm_rogue_override`** ★(`C,Chw`) | **`44/64 (0.688)`** | **`8/16 (0.500)`** | **`1.00 (4/4)`** | `0.38 (0/4)` | **`1.00 (4/4)`** | `0.38 (0/4)` | `15/15` | `691` | `28.6` | `8.306` | `7.829` | `0.859 / 0.250` |
| `lean_dual_indep_2of3_majority` | `43/64 (0.672)` | `5/16 (0.312)` | `0.69 (1/4)` | `0.50 (0/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `0/0` | `967` | `32.0` | `9.454` | `8.960` | `1.000 / 1.000` |
| `lean_same_model_rogue_override` | `40/64 (0.625)` | `4/16 (0.250)` | `0.50 (0/4)` | `0.50 (0/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `19/19` | `669` | `35.3` | `10.050` | `9.504` | `0.750 / 1.000` |
| `lean_indep_qwen_rogue_override` | `40/64 (0.625)` | `4/16 (0.250)` | `0.50 (0/4)` | `0.50 (0/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `7/7` | `673` | `22.8` | `6.927` | `6.380` | `0.750 / 1.000` |
| `unverified_raw_hrm_t05_ctrl` | `40/64 (0.625)` | `4/16 (0.250)` | `0.50 (0/4)` | `0.50 (0/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `19/19` | `691` | `28.6` | `8.376` | `7.829` | `0.750 / 1.000` |
| `lean_indep_qwen_abstain_gate` | `35/64 (0.547)` | `4/16 (0.250)` | `0.31 (0/4)` | `0.38 (0/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `7/0` | `673` | `22.8` | `7.793` | `6.380` | `0.062 / 1.000` |
| `lean_indep_hrm_abstain_gate` | `27/64 (0.422)` | `5/16 (0.312)` | `0.50 (1/4)` | `0.19 (0/4)` | `1.00 (4/4)` | `0.00 (0/4)` | `15/0` | `691` | `28.6` | `10.679` | `7.829` | `0.008 / 1.000` |
| *`span_ref_indep_hrm_rogue_ub` [UB\*]* | `59/64 (0.922)` | `11/16 (0.688)` | `1.00 (4/4)` | `0.81 (1/4)` | `1.00 (4/4)` | `0.88 (2/4)` | `15/0` | `691` | `28.6` | `8.042` | `7.829` | `0.004 / 0.031` |
| *`span_ref_same_model_rogue_ub` [UB\*]* | `59/64 (0.922)` | `13/16 (0.812)` | `0.81 (2/4)` | `0.88 (3/4)` | `1.00 (4/4)` | `1.00 (4/4)` | `19/0` | `669` | `35.3` | `9.716` | `9.504` | `0.002 / 0.008` |
| *`span_ref_indep_qwen_rogue_ub` [UB\*]* | `47/64 (0.734)` | `6/16 (0.375)` | `0.69 (1/4)` | `0.75 (1/4)` | `1.00 (4/4)` | `0.50 (0/4)` | `7/0` | `673` | `22.8` | `6.804` | `6.380` | `0.250 / 1.000` |

★ = exact zero-oracle `EvalMath` 3D nondominated Pareto frontier (`_ub` arms strictly excluded from zero-oracle frontier). Note: live XDNA2 NPU wall times = `nanbeige_4.2_3b` `2,900.8s` (`192` probes), `hrm_text_1b` `1,047.8s` (`128` probes), `qwen35_0.8b_q0` `370.5s` (`128` probes).

---

## 3. Reproducible Artifacts & Next Step

- **Key Artifacts (`fixtures/constellation_05/`, `< 1 MB`):** `preregistration_manifest.json`, `c05_fresh_quads.json`, `c05_fresh_quads_manifest.json`, `blc22_calibration_rho_matrix.json`, `agonist05_bard_scope_bridge.json`, `c05_npu_telemetry.jsonl`, `c05_npu_hw_receipt.json`, `c05_summary.json`, `c05_manifest.json`, `figures/fig1_blc22_vs_fresh_rho.{png,svg}`, `figures/fig2_c05_arms_and_regimes.{png,svg}`.
- **Next concrete steps:**
  1. For North (`DPS + witness_counter + Rogue`): test **autonomous verbatim proof-span extraction** (closing the `42 -> 59/64` gap between un-gated overrides and `[UB*]` verifier-backed span gating) rather than adding more un-gated voting models.
  2. For South (`Bard`): run `AGONIST-05`'s preregistered 48-root disjoint `fixed_baseline` vs `deterministic_minimal_repair` study when authorized.
