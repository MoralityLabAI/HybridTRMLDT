# CONSTELLATION-17: Lean 4 Math Challenges with Small Transformers (`<= 1M`), LDT Membrane, RLT Controller & Coordinator/Trainer

**Branch:** `research/constellation-17-lean-ldt-rlt` (based on `research/constellation-16-dps-training` @ `cdf6dcc`; `C04–C16` untouched)  
**Hardware:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `5 GiB` commit cap, `below_normal`, `2` threads, `0 MiB` discrete GPU VRAM)  
**Verification:** Every claimed proof re-compiled independently via pinned `lean.exe` (`4.19.0`, `4.34.1`, `4.35.0`, `4.36.0`) with `#print axioms`: **`0` internal-vs-standalone mismatches**, **`0` non-standard axioms** (`axioms ⊆ {propext, Classical.choice, Quot.sound}`).  
**Anti-Contamination:** Zero eval overlap (`81` `soak03-real-tlm` train basenames asserted disjoint from `soak03` fresh `105`, fresh `MathCan`/`GLN` `v4.35.0` `76`, and `16` Lean `ABSTAIN` traps). `TwinGoldFqt` `PairMeaning.lean` was skipped cleanly after confirming transitive Mathlib imports.

---

## Executive Summary

1. **A `102,065`-param small transformer + non-oracle `LDTGoalMembrane` + Coordinator Round-1 distillation (`c17_flat_100k_r1_ldt`) beats BOTH `auto` and `strong_auto` across `197` live Lean 4 goals (`181` solvable + `16` unprovable traps):**
   - Solvable verified: **`67 / 181 (37.0%)`** vs `auto` `66/181 (36.5%)` and `strong_auto` `66/181 (36.5%)` (**`+1` gained, `0` lost**).
   - `soak03_unseen`: **`37 / 88 (42.0%)`** vs `36/88 (40.9%)` for `auto`/`strong_auto`.
   - Fresh zero-overlap `MathCan` / `GLN` `v4.35.0`: **`13 / 76 (17.1%)`** (matches `auto`/`strong_auto`).
   - Unique verified win over both `auto` and `strong_auto`: `PgBonsai07.causal_restoration_exact` via **`['intros', 'rfl']` (`axioms: []`, `9` Lean calls)**, while also retaining `p8_serial_safe` (`['constructor', 'simp']`).
   - *Honest statistical note:* `c17_flat_100k_r1_ldt − auto` paired bootstrap 95% CI is **`+0.0055 [0.0000, +0.0166]`** (`GO_EXPLORATORY`, not yet powered to separate `+1` theorem at `N=181`).
2. **Non-oracle `LDTGoalMembrane` (`Pi_LDT`) is the largest causal lever (`+9.4` to `+11.6 pp`, `0` regressions):**
   - `flat_100k_frozen` (`48/181`) → `flat_100k_ldt` (`66/181`): **`+9.94 pp`, CI `[+6.08, +14.36]`** (`18` gained, `0` lost; sanitized `23` garbled UTF-8 byte outputs, eliminated `772` unsound tactics, added `390` structural slots).
   - `loop_100k_frozen` (`48/181`) → `loop_100k_ldt` (`65/181`): **`+9.39 pp`, CI `[+5.52, +14.36]`** (`30` UTF-8 sanitized, `800` eliminated).
   - `flat_1m_frozen` (`45/181`) → `flat_1m_ldt` (`66/181`): **`+11.60 pp`** (also unlocked `causal_restoration_exact` in `10` calls).
   - `party_no_ldt` (`51/181`) → `party_ldt_rlt_k4` (`63/181`): **`+6.63 pp`, CI `[+3.31, +10.50]`**.
3. **Recurrence depth (`K=4` vs `K=1`) and Sham separation on `DefectRLTController` (`22,285` params):**
   - `party_ldt_rlt_k4` vs `party_ldt_rlt_k1`: `13/16` vs `12/16` traps caught, `71` vs `77` `bad_stops`, paired `balanced_anti_goodhart` reward **`+0.0203`, CI `[+0.0051, +0.0381]`** (significant lift from `4` recurrent passes vs `1`).
   - `party_ldt_rlt_k4` vs `party_ldt_rlt_sham` (shuffled-label control): `71` vs `89` `bad_stops`, paired reward **`+0.0406`, CI `[+0.0025, +0.0812]`** (causal separation from sham).
   - *Honest negative on abstain calibration:* the `0.55` threshold at `calls >= 14` over-abstained on hard solvable goals (`69–71` `bad_stops`), pulling abstaining-party reward (`+0.1802`) below non-abstaining `c17_flat_100k_r1_ldt` (`+0.2995`).
4. **Coordinator/Trainer Round 1 distillation (Exercise 4) reveals sharp flat-vs-tied-loop asymmetry:**
   - `c17_flat_100k_r1` (`102K`, class-rebalanced train-only SFT, `320` steps, `lr=4e-4`): cut UTF-8 corruptions **`23 → 4` (`-83%`)**, unlocked multi-step **`intro h ; omega` (`2×`)** and fresh **`GLNTensorSlopes.bInt_or_add_and`**, lifted standalone `48 → 49/181` (vs sham `48/181` collapsed to `5.19` calls), and with `LDT` achieved **`67/181`** (`0` losses vs frozen+LDT).
   - *Honest negative — tied `loop_100k` regressed under unprotected `lr=4e-4` distillation:* `48/181 → 40/181` (**`-4.42 pp`, CI `[-7.73, -1.10]`**), replicating `Loop Gym 03`'s finding that shared-weight recurrent models require BPD null-space protection or gentler updates.

---

## 1. Benchmark Exercises & Cohorts (`197` Live Lean 4 Goals)

- `ex1_ldt_tactic_selection`: real Lean 4 goal states behind `LDTGoalMembrane` (`ldt_membrane.py`).
- `ex2_defect_guided_rlt_repair`: typed compiler-defect feedback + `16` Lean-verified unprovable/missing-premise `ABSTAIN` traps (`balanced_anti_goodhart`: `+1.0` proof, `+0.5` abstain, `-0.5` `bad_stop`/`bad_guess`, `0.0` unverified attempt).
- `ex3_subgoal_team_routing`: coordinating `flat-100k` (`102,065`), `loop-100k` (`101,495`), and `flat-1m` (`1,016,375`) behind `DefectRLTController` (`22,285` params, `K ∈ {1, 4}`).
- `ex4_coordinator_online_distill`: class-rebalanced train-only Round 1 distillation (+ shuffled-pair sham) on `soak03-real-tlm` train rows (`10,203` rows, `81` basenames, `0` eval overlap).

| Suite | Toolchain | Files | Theorems | Note |
|---|---|---:|---:|---|
| `soak03_unseen` | `4.19.0` / `4.34.1` | 15 | 88 | `theysing_eval=33`, `hybrid_cca=47`, `spiral_tensor=8` |
| `bpd_nc09` (`seen_repo_new_file`) | `4.36.0` | 3 | 17 | `Fixed12Budget`, `TangentBudget`, `GrassmannBudget` |
| `mathcan_fresh` | `4.35.0` | 5 | 76 | `GLNTensorSlopes=43`, `ACEArithmeticTransport=8`, `MMSTRMEconomics=10`, `SCCG10Admission=12`, `HadwigerTrajectory=3` (`0` overlap w/ `soak03` train) |
| `abstain_traps` | `4.19.0` | 1 | 16 | Unprovable / missing-premise traps (`0` solved by any arm) |

---

## 2. Matched-Budget Results (`budget=64`, `max_depth=6`, `k=8`, `mismatches=0`)

| Arm | Params | Solv (`181`) | `s03_u` (`88`) | `mc` (`76`) | Traps (`16`) | `bad_stop` | Reward | Calls | UTF-8 | Elim | Struct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `auto` | 0 | 66/181 (36.5%) | 36/88 | 13/76 | 0/16 | 0 | +0.2944 | 14.83 | 0 | 0 | 0 |
| `strong_auto` | 0 | 66/181 (36.5%) | 36/88 | 13/76 | 0/16 | 0 | +0.2944 | 13.89 | 0 | 0 | 0 |
| `always_abstain` | 0 | 0/181 (0.0%) | 0/88 | 0/76 | 16/16 | 181 | -0.4188 | 0.00 | 0 | 0 | 0 |
| `flat_100k_frozen` | 102,065 | 48/181 (26.5%) | 27/88 | 7/76 | 0/16 | 0 | +0.2030 | 11.64 | 0 | 0 | 0 |
| `loop_100k_frozen` | 101,495 | 48/181 (26.5%) | 24/88 | 7/76 | 0/16 | 0 | +0.2030 | 7.23 | 0 | 0 | 0 |
| `flat_1m_frozen` | 1,016,375 | 45/181 (24.9%) | 20/88 | 8/76 | 0/16 | 0 | +0.1878 | 20.26 | 0 | 0 | 0 |
| `flat_100k_ldt` | 102,065 | 66/181 (36.5%) | 36/88 | 13/76 | 0/16 | 0 | +0.2944 | 19.21 | 23 | 772 | 390 |
| `loop_100k_ldt` | 101,495 | 65/181 (35.9%) | 35/88 | 13/76 | 0/16 | 0 | +0.2893 | 15.25 | 30 | 800 | 322 |
| `flat_1m_ldt` | 1,016,375 | 66/181 (36.5%) | 36/88 | 13/76 | 0/16 | 0 | +0.2944 | 24.65 | 11 | 263 | 503 |
| `c17_flat_100k_r1` | 102,065 | 49/181 (27.1%) | 24/88 | 8/76 | 0/16 | 0 | +0.2081 | 17.27 | 0 | 0 | 0 |
| `c17_flat_100k_sham` | 102,065 | 48/181 (26.5%) | 23/88 | 8/76 | 0/16 | 0 | +0.2030 | 5.19 | 0 | 0 | 0 |
| `c17_loop_100k_r1` | 101,495 | 40/181 (22.1%) | 18/88 | 5/76 | 0/16 | 0 | +0.1624 | 13.40 | 0 | 0 | 0 |
| **`c17_flat_100k_r1_ldt`** | **102,065** | **67/181 (37.0%)** | **37/88** | **13/76** | 0/16 | **0** | **+0.2995** | 18.71 | **4** | 636 | 359 |
| `party_no_ldt` | 1,219,935 | 51/181 (28.2%) | 27/88 | 7/76 | 0/16 | 0 | +0.2183 | 16.12 | 0 | 0 | 0 |
| `party_ldt_rlt_k1` | 1,242,220 | 63/181 (34.8%) | 33/88 | 13/76 | 12/16 | 77 | +0.1447 | 25.14 | 30 | 405 | 503 |
| `party_ldt_rlt_k4` | 1,242,220 | 63/181 (34.8%) | 33/88 | 13/76 | 13/16 | 71 | +0.1650 | 25.40 | 26 | 454 | 508 |
| `party_ldt_rlt_sham` | 1,242,220 | 64/181 (35.4%) | 36/88 | 13/76 | 13/16 | 89 | +0.1244 | 18.76 | 23 | 759 | 384 |
| `c17_party_r1_ldt_rlt_k4` | 1,242,220 | 65/181 (35.9%) | 35/88 | 13/76 | 13/16 | 69 | +0.1802 | 25.38 | 12 | 419 | 505 |

---

## 3. Artifacts & Reproduction

- Code: `looped_model_constellation_bench/constellation_17/{ldt_membrane,exercises,rlt_coordinator,run_c17_experiment}.py`
- Fixtures (`2.64 MB`, scrubbed): `fixtures/constellation_17/{c17_summary.json,c17_receipts_compact.json,rlt_k4_controller.pt,c17_flat_100k_r1.pt,c17_loop_100k_r1.pt}`
- Tests: `tests/test_constellation_17.py` (`8/8` passing; `C15–C17` `20/20` passing).

Next step: tune RLT abstain calibration on a held-out dev slice (separate from `ABSTAIN_TRAP_ROOTS`) and add BPD null-space protection for `loop_100k` Round 1 distillation.
