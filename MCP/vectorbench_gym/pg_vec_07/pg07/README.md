# PG-VEC-07: variable-length query training and dispatch

Status: PUBLIC_PILOT_ONLY. Two independent experiments on the PG06 parent, synthetic corpus generator only. CPU, one Torch/BLAS thread, sampled 2 GiB per-worker RSS watchdog, 4 GiB cgroup. No GPU or cloud job. Parent archive and manifest verified. Existing checkpoint redistribution clearance remains outstanding; full archive and newly trained derivatives stay access-controlled. Public source overlay excludes weights and raw receipts.

## Variable query training

Same frozen initialization for recurrent weights, new 121-parameter term gate (906 total parameters), two paired seeds 17 and 29, AdamW, three epochs; rank-only and rank plus 0.5 membership BCE. Training roots 2401–2404, development 2501–2503, audit 2601–2606. Two variants per training query (0 or 6 uniformly sampled additional distinct corpus terms), three audit variants (0,3,6). 247/256 train variants contain judged positive evidence among the frozen candidate builder's 96 candidates. All arms scored even for candidate misses. Original-query membership labels are synthetic, including native noisy-query terms; neither label nor original query is fed to model at inference. The same ranking loss and architecture for both learned arms. No development selection, primary comparison auxiliary vs rank-only on +6 terms. Bootstrap resamples six roots, averaging paired seeds, conditional on these fits and generator. No multiple-comparison correction for secondary contrasts. New model is shared-weight recurrent attention, not native TRM/BPD. Training and evaluation run separately, checkpoint and source hashes frozen before public audit.

| Arm | 0 extra | 3 extra | 6 extra |
|---|---:|---:|---:|
| BM25 | 23.370% | 13.021% | 8.626% |
| Full-term graph | 45.409% | 28.869% | 20.471% |
| Frozen neural | 51.133% | 24.852% | 14.642% |
| Frozen router | 52.612% | 26.321% | 8.626% |
| Rank only (seed mean) | 53.635% | 32.724% | 23.159% |
| Auxiliary (seed mean) | 52.438% | 34.251% | 25.661% |

Auxiliary-minus-rank at +6 terms +2.503 pp, 95% root bootstrap [1.673,3.290]; +3 terms +1.527 pp [0.175,2.926]; original -1.196 pp [-1.763,-0.758]. The membership probabilities weakly separate original and appended terms (both means >.5 at six appended terms); do not interpret as semantic identification. The 192 original queries and paired corruptions are clustered by root. Actual SciFact HEAD blocked by DNS (curl 6). Transfer remains untested.

## Dispatch

Dev roots 2701–2702; audit 2801–2803. 1,008, 10K, 32K docs. For larger corpora either unrelated distractors or synthetic overlapping vocabulary documents. Six fixed query indices per corpus; two timing repetitions with randomized arm order. Synthetic scale overlap lane may change judgment completeness, so use rank/action parity and CPU rather than general relevance claims. Compare dense and compact using frozen PG06 ranking policy; 20 predeclared rules (two constants, three size rules, fifteen size+density rules), minimize dev total observed CPU including estimator overhead. Selected size threshold 10000; density estimation not used. Audit 15 corpus configurations, 90 matched queries, 720 timing records including estimation. All 90 dense/compact rankings/actions match. Live dispatch CPU 1.137591636s vs dense 2.910266898s and compact 1.140943665s (60.911% and 0.294% aggregate savings). 32K overlap lane support ~22440.3 docs, 26.447% saving vs dense. Single-worker sampled RSS max for dispatch 418.61 MiB, all watchdogs passed, max all workers 480.63 MiB. Timing excludes building shared index; no cloud required for measured tasks. Rule cannot be claimed optimal outside tested distributions.

## Defect and patch

Initial suite: 10 passed, one failed. Frozen model used x[...,0,3] as BM prior, assumes first term active; random channel permutation exposing a padding slot caused differences. Keep registered source and receipts unchanged. MaskSafeRanker separately reads max over valid BM channels and supports one-channel topk. Final test suite 12 passed, one strict expected failure documenting frozen defect. Post-audit patch replay: exact original score delta 0, 2304/2304 original neural rankings match, 2303/2304 permuted rankings match; max permuted score difference 4.768e-6. No universal permutation/rank guarantee. Patch tested with inherited trained weights, not refit. Use contiguous/canonical channel ordering for reproducibility. No hosted CI.

## Replay

From a private fresh extraction of PG-VEC-07 archive (or source overlay applied to verified PG06 parent), run:

```sh
sha256sum -c SHA256SUMS
sha256sum -c EXECUTION_SHA256SUMS
sha256sum -c PG05_SHA256SUMS
sha256sum -c PG06_SHA256SUMS
sha256sum -c PG07_SHA256SUMS
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q MCP/vectorbench_gym/test_pilot04.py MCP/vectorbench_gym/test_pilot05.py MCP/vectorbench_gym/test_pilot06.py MCP/vectorbench_gym/test_pilot07.py
python -m pg07.audit07
```

Audit recomputes nDCG/recall from generated root judgments, verifies raw cardinalities, fit/dispatch freezes and checkpoint hashes, recomputes policy selection from dev times, verifies timing cardinalities/parity and all five watchdog receipts. For a fresh replay, use a separate directory and move prior outputs aside; wrap each command with `python pg07/watch.py --log <log> --receipt <receipt> --` and retain all receipts. `python -m MCP.vectorbench_gym.pilot07 --stage fit --out pg07/variable` then `--stage audit --out pg07/variable`; `python -m MCP.vectorbench_gym.maskfix07 --out pg07/variable`; `python -m MCP.vectorbench_gym.dispatch07 --stage dev --out pg07/dispatch` then `--stage audit --out pg07/dispatch`. Refit and timing differences expected; never overwrite archived results. Checkpoint bytes may differ across environments. Watchdog samples RSS, hard memory ceiling requires cgroup. The code is a controlled synthetic pilot, not a complete RL/MCP service or official VectorBench. Next: contextual distractor calibration, a natural-language development dataset, explicit coverage-aware candidate retrieval, and independent confirmation.
