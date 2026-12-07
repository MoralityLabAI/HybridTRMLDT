# MANDREL-03: native CPU development results (2026-12-07)

Experiment source: `0504567cfcf86817d9722ad53bb81f9e18cf3e2c`.
[Hosted run](https://github.com/MoralityLabAI/HybridTRMLDT/actions/runs/47745799388), job 146387182841, artifact 16027987066 (430216 bytes). The test step passed 17/17; native three-seed training and report upload succeeded.

96 train roots, 64 separate calibration roots, 96 development roots, of which 82 are answerable and 14 absent. Same public development roots across three model fit seeds (7, 19, 91); 246 answerable seed-root observations are **not** 246 independent graph roots. No sealed test or real project histories. All arms use host-verified acceptance and identical seven-open caps. The cascade reranks the dense top three, with a nine-TRM-candidate hard cap; the threshold is chosen on calibration under a 25% full-TRM mean forward-FLOP criterion. Source and split digests appear in the artifact.

## Per seed

| Seed | Frozen threshold | Random escalation probability | Dense | Margin cascade | Full TRM | Cascade/full mean forward FLOPs |
|---|---:|---:|---:|---:|---:|---:|
| 7 | 0.768658 | 0.5 | 63/82 | 68/82 | 73/82 | 17.62% |
| 19 | 0.335217 | 0.25 | 67/82 | 73/82 | 71/82 | 11.43% |
| 91 | 0.509496 | 0.5 | 64/82 | 65/82 | 73/82 | 15.40% |

All three chosen thresholds met the calibration FLOP constraint. Development fractions above were measured after freezing the threshold.

## Pooled descriptive costs (repeated roots)

All failed and absent attempts are included in the numerators of costs per success. Timing is a single pass on the hosted CPU, excluding model fitting and threshold search, and is not a deployed network-latency measurement.

| Arm | Successes | Recall | Opens/success | Forward MFLOPs/success | Wall ms/success | Poison reads |
|---|---:|---:|---:|---:|---:|---:|
| dense | 194/246 | 78.86% | 6.789 | 0.227 | 2.886 | 61 |
| trm | 217/246 | 88.21% | 6.005 | 157.062 | 11.367 | 12 |
| margin | 206/246 | 83.74% | 6.393 | 24.473 | 5.659 | 31 |
| random | 198/246 | 80.49% | 6.657 | 23.798 | 5.728 | 42 |
| early | 198/246 | 80.49% | 6.692 | 40.102 | 7.612 | 47 |
| rerank | 207/246 | 84.15% | 6.333 | 61.417 | 10.066 | 17 |

BM25 recovered 59/82 (71.95%), with 7.610 opens/success, 0.309 wall ms/success and 31 poison reads on the single shared control pass. Typed greedy recovered 59/82, with 8.661 opens/success. The private shortest-path oracle recovered 82/82 with 4.293 opens/success. BM25 and the oracle have zero counted neural forward FLOPs, not zero compute.

Margin cascade versus dense: +12/246 (4.88 pp), at 107.6x forward FLOPs/success and 1.96x wall time/success. Margin versus full TRM: -11/246 (-4.47 pp), 84.42% lower forward FLOPs/success and 50.21% lower measured wall time/success. Margin versus randomized escalation: +8/246; actual random and margin candidate counts differ, so this is an active comparator, not exact FLOP matching.

## Paired outcomes (cascade relative to each control)

| Control | Seed 7 gains/losses | Seed 19 gains/losses | Seed 91 gains/losses | Pooled descriptive gains/losses |
|---|---:|---:|---:|---:|
| dense | 5/0 | 6/0 | 4/3 | 15/3 |
| trm | 0/5 | 3/1 | 1/9 | 4/15 |
| random | 3/0 | 5/0 | 2/2 | 10/2 |
| bm25 | 9/0 | 15/1 | 9/3 | 33/4 |

All arms selected zero poisoned records because acceptance is enforced by the host. All absent roots remained unresolved. The expensive router's causal contribution beyond depth-one has not been demonstrated. The calibration thresholds and performance vary materially across seeds; only seed 19 exceeded full TRM in recall. No promotion. Next freeze an equal-candidate-budget active comparison and train a value-of-escalation predictor on separate calibration trajectories, then test on independently sourced project families. A live MCP network run needs actual authorization, independent receipt checks and genuine end-to-end costs. The raw report includes training costs, all threshold sweeps and root-level tapes; this summary is derived from the CI log rather than a fresh read of the uploaded artifact.
