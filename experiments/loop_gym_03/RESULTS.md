# Loop Gym 03 Results — Correctability and Retention in Reversible Skill Infusion

**BPD float64 null-space projection (`keep_leak_subspace_f64 <= 1.30e-16`) prevented the catastrophic deep-search collapse of unprotected correctability writes (`30.66%` -> `39.55%`, `+8.89 pp`) and eliminated 100% of depth-4 regressions (`0/0` across 1,024 evaluations), but none of the correctability arms cleared the exploratory promotion gate against score-only prioritization (`42.09%`) or the norm-matched random-edit sham (`39.84%`). All adapters remain development-only and disabled by default (`promotion_authorized = false`).**

[Design and four-signal protocol](DESIGN.md) · [Try the reversible skill](SKILL.md) · [Per-seed metrics](metrics.csv) · [Summary receipt](summary.json) · [Execution plan](plan.json)

---

## Cohort Disjointness and Certification Receipts

- **Fresh disjoint cohorts (`namespace = "loop-gym-03"`):** `1,728` unique unfolded Horn graph signatures across 8 internal splits (`train=768`, `calibration=64`, `retention_short=64`, `retention_deep=64`, `round1=128`, `round2=128`, `short=256`, `deep=256`).
- **Overlap audit:** **`0` overlap** with all `1,600` Loop Gym 02 (`infusion01`) graphs and **`0` overlap** with all `512` `infusion-gate01` graphs.
- **Lean 4.19.0 certification (`0` failures, `0` `sorry`, `0` custom axioms):**
  - **1,438 training theorems** compiled across all 4 seeds × 2 rounds (`341` positive Horn proofs, `341` closed countermodels `reject`, `341` mechanistic `Robust` contrasts, `192` `LateContrast` proofs, `207` counterfactual `RescueContrast` proofs, `16` BPD `RetentionBound <= 1e-12` receipts).
  - **348 unique evaluation proof terms** independently replayed and compiled by Lean 4.19.0 across all 7 arms × 4 seeds (`source_sha256 = 856bd4ee7b839c84f8f7953a86328d7359d04bb624d3cc0d98005a7c02d2687d`).
- **Matched pair budget:** Every trained arm consumed the exact same number of Lean-certified training pairs per seed and round (`84` total certified pairs per arm across 4 seeds: `24` each on seeds 17, 29, 71; `9 + 3 = 12` on seed 43 where `scores`/`visit` yielded 3 early-contrast pairs in round 2).

---

## Main 4-Seed × 7-Arm Comparison

Evaluated standalone (`K=6`, no LDT, no CGRT, no teacher) on 256 fresh depth-4 roots (cap 9) and 256 fresh depth-7 roots (cap 15), averaged across seeds `17, 29, 43, 71` (`1,024` seed×root observations per depth). Paired counts report `improved / regressed / tied` both on seed-averaged roots (out of 256, matching Loop Gym 02) and in parentheses on individual `(seed, root)` observations (out of 1,024).

| Arm | D4 Solved | D4 Δ vs Frozen | D4 Regress (roots / obs) | D7 Solved | D7 Δ vs Frozen | D7 Δ vs Scores | D7 Paired vs Frozen (roots; obs) | D7 Paired vs Scores (roots; obs) | D7 Live Top-1 | Mean D7 Exp | Max BPD Subspace Leak (f64) | Max Full Leak (f64) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1. Frozen RLT | 64.26% | 0.00 pp | 0 / 0 | 38.96% | 0.00 pp | −3.13 pp | 0/0/256 (0/0) | 23/44/189 (48/80) | 81.15% | 13.57 | `0.00e+00` | `0.00e+00` |
| 2. Score-only (tied) | 64.45% | +0.20 pp | 4 / 6 | **42.09%** | **+3.13 pp** | 0.00 pp | 44/23/189 (80/48) | 0/0/256 (0/0) | 72.27% | 13.49 | `7.41e-01` | `7.41e-01` |
| 3. Visit-sensitivity (tied) | 64.55% | +0.29 pp | 2 / 3 | 41.70% | +2.73 pp | −0.39 pp | 45/27/184 (73/45) | 13/17/226 (18/22) | 73.93% | 13.49 | `6.49e-01` | `6.49e-01` |
| 4. Correctability (tied) | 63.77% | −0.49 pp | 5 / 6 | 30.66% | −8.30 pp | −11.43 pp | 7/60/189 (18/103) | 13/77/166 (40/157) | **82.42%** | 13.90 | `6.48e-01` | `6.48e-01` |
| 5. Correctability + Matched Sham | 64.16% | −0.10 pp | 1 / 1 | 39.84% | +0.88 pp | −2.25 pp | 15/6/235 (15/6) | 24/36/196 (50/73) | 80.96% | 13.49 | `3.21e-01` | `3.21e-01` |
| 6. Correctability + BPD Null-Space | 64.26% | **0.00 pp** | **0 / 0** | 39.55% | +0.59 pp | −2.54 pp | 11/5/240 (11/5) | 25/40/191 (50/76) | **82.42%** | 13.57 | **`1.30e-16`** | `3.77e-02` |
| 7. Correctability + `late_only` + BPD | 64.26% | **0.00 pp** | **0 / 0** | 38.87% | −0.10 pp | −3.22 pp | 0/1/255 (0/1) | 22/44/190 (47/80) | 81.25% | 13.57 | **`9.48e-17`** | `3.57e-02` |

### Per-Seed Depth-7 Solved Counts (out of 256) and Depth-4 Retention Counts (out of 256)

| Arm | D7 Seeds (`17, 29, 43, 71`) | D4 Seeds (`17, 29, 43, 71`) | Qualified Pairs | Extra Fallback Checks | Search Rescues Selected | Early-Visit Invariant |
| --- | --- | --- | ---: | ---: | ---: | :---: |
| Frozen RLT | 104, 104, 110, 81 | 162, 168, 166, 162 | — | 0 | 0 | Yes |
| Score-only (tied) | 109, 107, 104, 111 | 163, 163, 165, 169 | 370 | 0 | 0 | N/A (tied) |
| Visit-sensitivity (tied) | 108, 113, 99, 107 | 163, 165, 166, 167 | 371 | 0 | 0 | N/A (tied) |
| Correctability (tied) | 94, 64, 99, 57 | 159, 168, 165, 161 | 104 | 3,861 | 14 | N/A (tied) |
| Correctability + Matched Sham | 104, 103, 122, 79 | 162, 167, 166, 162 | 104 | 3,861 | 14 | N/A (tied) |
| Correctability + BPD Null-Space | **104, 105, 112, 84** | **162, 168, 166, 162** | 108 | 4,354 | 21 | N/A (tied) |
| Correctability + `late_only` + BPD | 104, 104, 109, 81 | **162, 168, 166, 162** | 165 | **0** | 10 | **Yes (exact)** |

---

## Key Mechanistic Findings

1. **Replication of Loop Gym 02 baseline ordering on fresh disjoint roots.** Score-only prioritization (`42.09%`, `+3.13 pp` over Frozen) again outperformed visit-sensitivity prioritization (`41.70%`, `+2.73 pp`) by `+0.39 pp` on completely fresh graphs, reproducing the Loop Gym 02 ranking (`scores > visit > frozen`).
2. **Root-accuracy vs deep-search paradox (why unprotected `correctable_tied` collapsed).** Focusing root-only pairwise pressure on hard competitive mistakes (`correctable_tied`) **succeeded at its root objective** — raising depth-7 live top-1 root accuracy from `81.15%` to `82.42%` (`+1.27 pp`) — yet **collapsed depth-7 proof completion by `−8.30 pp`** (`38.96%` -> `30.66%`, `18` rescues / `103` regressions, crashing seed 29 from `104 -> 64` and seed 71 from `81 -> 57`) and caused `6` depth-4 regressions. Conversely, `scores` **dropped** live top-1 root accuracy by `−8.89 pp` (`81.15%` -> `72.27%`) while **gaining** `+3.13 pp` depth-7 completion. Because `RuleLoop` shares one `out.weight` across all rules at all depths, strong root-mistake gradients on unprotected tied weights distort internal subgoal priorities deeper in the proof tree.
3. **BPD float64 null-space protection completely arrested the collapse and achieved zero depth-4 regressions.** Comparing `correctable_bpd` directly against `correctable_tied` (same 4-signal curriculum, same rank-4 capacity, same `RADIUS = 0.05`):
   - **Depth-7 recovery:** `+8.89 pp` over `correctable_tied` (`30.66%` -> `39.55%`), cutting depth-7 regressions **`20.6x`** (`103 -> 5` observations; `60 -> 5` roots) and improving monotonically on **4/4 seeds** vs Frozen (`104->104`, `104->105`, `110->112`, `81->84`) while retaining the exact same `+1.27 pp` root live-top1 gain (`82.42%`).
   - **Depth-4 retention:** **Exact `0` regressions** across all 4 seeds × 256 roots (`1,024` evaluations, `64.26%`, `0.00 pp` loss vs `correctable_tied`'s `6` regressions and `scores`'s `6` regressions).
   - **Verified orthogonality:** `max_keep_leak_subspace_f64 = 1.30e-16 <= 1e-12` (Lean-certified via `RetentionBound`; float32-materialized `7.50e-09`; full un-truncated empirical leak reduced `17.2x` from `0.648` to `0.038`).
4. **Visit-decoupled `late_only` + BPD confirmed local late-visit leverage and exact early-visit invariance, but over-constrained transfer.** Restricting temporary edits to late visits `4..6` yielded **`165` qualified pairs with `0` fallback checks** (vs `104` / `3,861` fallback checks for `correctable_tied`), confirming higher single-root correctability on late visits. In deployment, `correctable_late_bpd` verified bit-for-bit early-visit invariance (`earlyVisitsUnchanged`), `0/0` depth-4 regressions, and `keep_leak_subspace_f64 <= 9.48e-17`, but combining `late_only` (half the visits) with `98%` BPD projection suppressed out-of-distribution logit movement too strongly (`38.87%`, `0` rescues / `1` regression).
5. **The norm-matched random-edit sham exposed seed-level noise.** `correctable_sham` (`39.84%`, `+0.88 pp` vs Frozen) benefited from a single lucky tie-break jump on seed 43 (`110 -> 122`, while seeds 17, 29, 71 were `0`, `-1`, `-2`), exceeding `correctable_bpd` (`39.55%`) by `+0.29 pp`. This confirms why matched random-edit shams are mandatory before claiming directional gains at small effect sizes.

---

## Honest Decision Gate

| Criterion | `correctable_tied` | `correctable_bpd` | `correctable_late_bpd` |
| --- | :---: | :---: | :---: |
| Depth-7 gain `>= +5.0 pp` vs Frozen | FAIL (`-8.30 pp`) | FAIL (`+0.59 pp`) | FAIL (`-0.10 pp`) |
| Depth-7 beats Score-only (`42.09%`) | FAIL (`-11.43 pp`) | FAIL (`-2.54 pp`) | FAIL (`-3.22 pp`) |
| Depth-7 beats Matched Random Sham (`39.84%`) | FAIL (`-9.18 pp`) | FAIL (`-0.29 pp`) | FAIL (`-0.98 pp`) |
| Depth-4 retention loss `<= 2.0 pp` | PASS (`-0.49 pp`) | PASS (`0.00 pp`, 0 reg) | PASS (`0.00 pp`, 0 reg) |
| BPD subspace `keep_leak <= 1e-12` | N/A (`0.648`) | PASS (`1.30e-16`) | PASS (`9.48e-17`) |
| Early-visit invariance (`k < K // 2`) | N/A (tied) | N/A (tied) | PASS (exact) |
| Lean 4.19.0 zero failures | PASS | PASS | PASS |
| **Exploratory gate passed** | **NO** | **NO** | **NO** |

- **`promotion_authorized`:** `false` (all bundles remain opt-in research artifacts, disabled by default).
- **Next scientific hypothesis (Loop Gym 04):** The failure mode of `correctable_tied` and the root-vs-search divergence of `scores` both point to the same architectural bottleneck: `skill.py` supervises **only the 3 terminal root rules**, while depth-7 best-first search is governed by **internal subgoal priorities** sharing the same narrow `width = 24` projection. Testing **full proof-path vs refuted-cone internal subgoal supervision** paired with **BPD null-space retention** (and evaluating `late_only` without double-constraining via `98%` BPD) is the clean next test.
