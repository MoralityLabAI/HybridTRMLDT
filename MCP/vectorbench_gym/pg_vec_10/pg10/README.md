# PG-VEC-10: matched ranking objectives

Status: PUBLIC_PILOT_ONLY. Parent PG09 archive SHA256 32200943cf114427ba54b0c4c549f9bab48bc90baab400fe8a6dc9f10177b8e7; all seven inherited manifests verified and PG09 audit reproduced byte-for-byte. CPU only, one Torch/BLAS thread, sampled 2048 MiB watchdog, 4 GiB cgroup. No cloud expenditure. Synthetic corpus generator only; SciFact download failed DNS (curl 6). Direct Git also failed DNS; publish shareable source/report via connector. Inherited checkpoint redistribution clearance is outstanding; keep full bundle private.

## Protocol

Train roots 3801–3808, dev 3901–3904, audit 4001–4008. Fixed 96 IDF candidates per training example, 768 variants per fit (0/3/6 added terms), all have a positive candidate. Parent initialization is PG09 uniform-trained seeds 17/29. Six matched fits, two epochs, batch 16, AdamW lr .003, weight decay .01, gradient clip 1, 96 steps. Identical shuffle schedule within seed and 250250 strict preference pairs per epoch. All three objectives average per-query losses; listwise uses normalized exponential relevance gains, pairwise uses softplus of lower-grade minus higher-grade score over all strict grade pairs; hard uses the same pairs with normalized detached weight 1+3*sigmoid(score difference). No dynamic subsampling, auxiliary membership loss, hyperparameter tuning or model selection. Different objectives may have different effective gradient magnitudes; equal optimizer steps do not imply equal gradient exposure. Primary hard minus listwise on IDF pool at +6 terms, clean floor -0.02 vs listwise. Pairwise secondary. Evaluate all six fits and both frozen parents on identical uniform, IDF and learned pools. Paired bootstrap of eight roots (10000 draws), averaging seeds, conditional on these fits and generator. Secondary intervals descriptive, no multiplicity adjustment. Design choices made by implementer before training; protocol frozen before fits, weights frozen before dev/audit.

## Results (nDCG@10, percent)

| Pool | Added terms | Frozen | Listwise | Pairwise | Hard |
|---|---:|---:|---:|---:|---:|
| Uniform | 0 | 60.53 | 60.37 | 61.95 | 56.96 |
| Uniform | 3 | 42.51 | 46.52 | 46.43 | 46.82 |
| Uniform | 6 | 32.47 | 34.53 | 35.62 | 36.31 |
| IDF | 0 | 60.21 | 60.12 | 60.95 | 55.98 |
| IDF | 3 | 41.76 | 45.48 | 45.99 | 46.67 |
| IDF | 6 | 32.91 | 35.63 | 36.90 | 38.14 |
| Learned | 0 | 60.05 | 59.99 | 61.51 | 56.38 |
| Learned | 3 | 42.02 | 45.32 | 45.60 | 46.34 |
| Learned | 6 | 33.86 | 36.61 | 37.03 | 37.49 |

Primary hard minus listwise +2.5018 pp (95% root bootstrap [1.3956,3.5669]); clean -4.1341 pp [-5.3667,-3.0268], misses clean floor. Pairwise minus listwise +1.2659 pp [0.0018,2.6924] on +6 terms; clean +0.8345 pp [-0.5088,2.1725]. Pairwise secondary comparison needs fresh confirmation. Hard improves over frozen on IDF +6 terms +5.2235 pp [3.9139,6.4361]. Clean exact-match nDCG IDF: frozen 88.19%, listwise 87.93%, pairwise 90.53%, hard 64.75%. The hard arm loses much of its clean exact-match competence despite improving noisy queries. Candidate recall/ideal nDCG at +6: uniform 62.99/72.25%, IDF 79.79/88.63%, learned 76.17/81.77%. Unweighted full-corpus BM25 9.32% and graph 20.72%. No deployment admission. No claim about real queries or official VectorBench.

## Verification

18/18 watchdog workers complete, maximum sampled RSS 594.56 MiB and max self-reported RSS 597.48 MiB; six fits process CPU 46.254 s including feature collection. 22 tests passed, one inherited strict xfail (PG07 frozen padding defect). Receipt auditor checks all 27,648 rank outputs and 3,456 candidate pools (18,432 and 2,304 on audit roots), recomputes grades from generator, checks schedule, parent and checkpoint hashes and recomputes contrasts. Audit is a receipt replay, not fresh inference. No controlled latency benchmark. No hosted CI. Public source overlay requires authorized private parent archive to replay; do not upload inherited/derived checkpoint bytes to public Git pending clearance.

## Replay

From a fresh authorized extraction, verify all eight *SHA256SUMS files. Set OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''. Run `python -m pytest -q MCP/vectorbench_gym/test_pilot{04,05,06,07,08,09,10}.py` (bash brace expansion) and `python -m pg10.audit10`; compare with pg10/RESULTS.json. To refit, use a separate extraction, move pg10/run and pg10/logs aside and create pg10/logs. `python -m MCP.vectorbench_gym.pilot10 protocol --out pg10/run`. For each arm listwise/pairwise/hard and seed 17/29 use `python pg07/watch.py --log pg10/logs/ARM_SEED.log --receipt pg10/logs/ARM_SEED.watch.json -- python -m MCP.vectorbench_gym.pilot10 fit --out pg10/run --arm ARM --seed SEED`. Freeze using `python -m MCP.vectorbench_gym.pilot10 freeze --out pg10/run`. For each dev/audit root run `python pg07/watch.py --log pg10/logs/root_ROOT.log --receipt pg10/logs/root_ROOT.watch.json -- python -m MCP.vectorbench_gym.pilot10 eval --out pg10/run --root ROOT`. Replace placeholders. Audit; preserve old receipts and report any drift. Hard RSS cap requires cgroup, watchdog samples at 50 ms. Parent source hashes and model bytes can vary with platform; retain tested parent.

Next: freeze pairwise and hard experts and test a label-free query-reliability router or a clean-query-preserving objective on fresh roots. Compare against a cheap deterministic confidence rule and the single pairwise expert at matched inference budget; use development roots only for threshold choice. Real natural-language dev lane remains a prerequisite for external generalization. Retain negative clean-exact result.
