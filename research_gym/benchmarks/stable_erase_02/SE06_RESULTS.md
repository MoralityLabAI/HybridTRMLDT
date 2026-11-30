# SE-06: durable/plastic memory with rare-event routing

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python lanes.py`. Synthetic float64, seeds 500–507, widths 32/64/128, two regimes, 12 arms, six checkpoints, 576 trajectories, 3456 records. 4096 ordinary and 16 durable writes per trajectory; eight new durable keys inserted after step 2048 without resetting old memory. All arms share raw key/value streams. Shift changes the hot-key distribution. The stationary and shift worlds both have 10% amplitude leakage into their respective cold subspaces.

Each step is a normalized-key residual delta write. Single bank and dual partitions hold d*16 float64 values. Fixed and tracking controls reduce width to floor(d*16/24) to pay for one rank-eight frame from the same recurrent state cap. They receive explicit durable-write tags, calibrate on 1024 past hot keys, and track after the current hot write. Static router parameters, scratch space and input/output buffers are excluded; no equal-FLOP or peak-RAM claim. Dual partitions slice and normalize input keys, writing one lane at a time.

Independent synthetic intent cues: train logistic regression on 16384 balanced examples; thresholds calibrated on 32768 hot cues. Read cues independent of write cues given intent; read uses zero-logit decision. Explicit tags are a privileged write control. Shuffle uses independent probability 16/4112, not exact count matching. Error controls use 5% cold false negatives and designated hot false-positive rates.

Final shift results (percent, learned cue read for dual arms):

| arm | old | new | recent | hot FPR | cold FNR |
|---|---:|---:|---:|---:|---:|
| single | 0 | .52 | 72.53 | n/a | n/a |
| fixed8 | 37.50 | 4.17 | 46.61 | n/a | n/a |
| track8 | 6.25 | 2.08 | 51.17 | n/a | n/a |
| dual_tag25 | 42.71 | 84.38 | 61.07 | 0 | 0 |
| dual_tag50 | 81.25 | 96.88 | 49.61 | 0 | 0 |
| dual_tag75 | 96.88 | 98.96 | 32.16 | 0 | 0 |
| dual_learn001 | 60.42 | 84.90 | 49.87 | .126 | 13.54 |
| dual_learn01 | 14.06 | 55.73 | 50.65 | 1.105 | 4.43 |
| dual_shuffle | 0 | .52 | 49.35 | .414 | 100 |
| dual_err001 | 69.27 | 92.71 | 49.61 | .100 | 4.43 |
| dual_err01 | 11.98 | 58.85 | 48.57 | 1.012 | 4.43 |
| dual_err05 | 0 | 2.60 | 48.83 | 5.027 | 4.43 |

Strict learned write router: 332 true and 124 false durable admissions (72.81% precision). Relaxed: 367 true and 1086 false (25.26%). Strict blind read 26.04/47.92/39.45; true query intent 62.50/85.94/51.04. Seed-block bootstrap (20000 draws): tag50 vs fixed8 old +43.75 pp [35.42,51.56]; strict learned vs fixed8 +22.92 [17.19,29.17]; strict vs relaxed +46.35 [37.50,55.21]; tag50 vs single recent -22.92 [-26.17,-19.79].

Audit: all 3456 records unique and complete; zero state-budget and routing-accounting violations. 17.332 s across six experiment cells, single BLAS thread, excluding router training and audit. Executed source Git blob bee6d7f01096e4e7b75cb28c333197ffaee0d3b5 verified byte-for-byte. SHA256 f5bc4ee68fe60195d7f5786f8842c9ecbdf3f0a69239ffeec2e7290280e38649. Raw receipts in local package; replay generates lane_results.json.

Energy identity for unit-key delta write: E' = E - ||k^T S||² + ||v||². Under independent isotropic normalized false-write keys and independent zero-mean values, expected durable state decays by factor (1-f/p)^T for independent false admissions of probability f and lane width p. At p=32,T=4096, 90% expected alignment requires f <= .0823%. Not a worst-case retention or recall guarantee.

Next: two-stage admission, independent and correlated confirmation errors, cue distribution shift, graded writes and fixed-byte candidate buffer. Synthetic cue classifier is not a real-model intent estimator. Checkpoint integration and equal-compute qualification pending.
