# TRMP-GYM-14A–C: native exact fallback and learned stopping

Exploratory CPU engineering study following BPD PR #219. Classical incremental stochastic local search, persistent native Z3 (libz3 4.13.3.0), independent SAT witness checks. Unconditioned random distinct-clause 3-CNF, no SAT conditioning. Each test formula run twice in randomized policy order. Persistent context allocation effects remain possible. CPU times include solver dispatch, candidate/search setup, exact fallback and witness verification, but exclude common persistent backend startup, generator construction, controller fit and report processing. No hard deadline for exact calls. All results machine-specific.

## 14A
60 development formulas, 45 calibration, 192 test formulas across 8 independent roots (108 SAT/84 UNSAT). Sizes/densities 48/3.9, 80/4.25, 120/4.55. Selected default-reset solver. Compare static caps, plateau and backwards ridge value iteration.
| Policy | Mean ms | p95 ms |
|---|---:|---:|
| Direct | 2.8702 | 7.7866 |
| Tuned static | 2.5550 | 7.6577 |
| Adaptive ridge | 2.5335 | 7.8394 |
| Plateau | 2.5763 | 7.9212 |
| Long 8192 | 2.9150 | 9.2685 |
Adaptive improvement over static only 0.84%, six of eight root wins. 180 exhaustive comparisons, 1080 incremental-state checks, 20 reset-isolation pairs.

## 14B
Crossed size/density: train 48/96, test 48/96/144, densities 3.9/4.25/4.6. 96 dev, 72 calibration, 216 fresh test formulas across 8 roots (122 SAT/94 UNSAT). Select noise, static/progress/tree thresholds; calibration objective mean + .1*p95; inherited default-reset backend. Every test verdict cross-checked with SAT tactic.
| Policy | Mean ms | p95 ms |
|---|---:|---:|
| Direct | 4.5566 | 16.2088 |
| Tuned static | 3.4709 | 17.0230 |
| Progress | 3.5116 | 16.0434 |
| Portfolio | 3.5381 | 16.9468 |
| Tree | 3.7579 | 16.8635 |
| Long 8192 | 4.1966 | 17.4267 |
Static 1.313x vs direct, 8/8 roots. Tree loses to static on all roots. Unseen size 144: direct 10.2435ms, static 7.9534ms.

## 14C
108 dev formulas across all nine strata, 216 new test formulas, 8 roots (119 SAT/97 UNSAT). Compare default/SAT tactic/simple/QF_FD native exact backends; choose QF_FD in eight strata, simple in largest/highest density. Independently tune static plain and phase-hint prepasses; match hint cap/noise without hint and with shuffled hint. Hints influence preferences only.
| Policy | Mean ms | p95 ms |
|---|---:|---:|
| Direct default | 4.9558 | 17.8535 |
| Direct selected | 4.1361 | 15.3791 |
| Tuned static | 3.4731 | 15.7360 |
| Hint tuned | 3.5773 | 16.5976 |
| Hint-matched no hint | 3.5768 | 14.9527 |
| Hint-matched shuffled | 3.6418 | 15.2519 |
Static 1.191x faster than stronger direct solver, eight of eight root wins, slightly higher p95. Phase preferences fail to improve the same-cap/no-hint baseline. All 216 verdicts cross-checked with alternate backend.

## Scope and custody
624 fresh formulas, 24 independent evaluation roots, 349 SAT/275 UNSAT. 7104 measured repetition/policy records, 3972 SAT assignment records independently replayed; 432 alternate-backend verdict checks. Repeated certificates not independent cases. Large UNSAT claims remain trusted verdicts without independently checked proofs. Main experimental CPU 45.739s, peak RSS 287992 KiB. Full raw JSON receipts and exact historical runners in local research archive. Six standalone gym contract tests and 36/36 completed smoke episodes reproduced in a clean extraction; smoke is not a benchmark. Prior exposed sets remain development. No native upstream TRMP/BPD, prospective power gate or general solver speed claim. Preserve reserved seeds 610000..610063 and ARG-03-N seal. Learned stopping: REDESIGN_OR_PILOT_ONLY.
