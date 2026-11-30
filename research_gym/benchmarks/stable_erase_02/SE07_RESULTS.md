# SE-07: delayed confirmation under dependent errors

Run in this directory with NumPy (and set OPENBLAS_NUM_THREADS=1): `python admission.py independent; python admission.py correlated; python admission.py shift; python admission.py`.

72 width/seed/regime roots (seeds 600–607, widths 32/64/128), seven arms, six checkpoints, 504 trajectories and 3024 records. Each trajectory receives 4096 ordinary and 16 durable writes. Eight old and eight new durable keys are spaced by 16 ordinary writes to avoid a privileged burst. Cue tapes are paired across widths, so there are eight independent cue seed blocks, not 24. The separate score stress test uses one million ordinary and 100000 durable examples per condition.

All arms accept all writes immediately into plastic memory. Durable admission uses residual delta writes, with a two-slot candidate buffer and eight-event delay for two-stage arms. Charge each slot p+16+3 float64-equivalent words, where p=d/2 is durable width. All controls reserve the same state cap; one-stage controls do not reclaim the unused reservation. Python object overhead, scratch space and simulated cue tapes are excluded. Second scores are supplied by the synthetic environment; fused sees both immediately, while confirmation uses its second score only at maturity. Score calls are counts, not measured inference cost.

Final independent cue results (percent):
| arm | admission precision | TPR | old | new | recent | second calls |
|---|---:|---:|---:|---:|---:|---:|
| oracle | 100 | 100 | 78.125 | 99.479 | 42.708 | 0 |
| single_relaxed | 80.405 | 92.969 | 65.625 | 89.583 | 42.708 | 0 |
| single_strict | 100 | 56.25 | 57.812 | 51.562 | 42.708 | 0 |
| fused | 99.206 | 97.656 | 78.646 | 94.271 | 42.708 | 98688 |
| confirm | 98.374 | 94.531 | 79.688 | 90.104 | 42.708 | 1353 |
| confirm_robust | 100 | 39.062 | 44.271 | 32.812 | 42.708 | 1353 |
| confirm_graded | 98.374 | 94.531 | 75 | 77.083 | 42.708 | 1353 |

Correlated (rho=.75): confirm precision 75.796%, TPR 92.969%, old/new 67.188/86.979%; graded false mass 30.75 instead of 114, old/new 70.312/75.521%. Shifted cues (post-midpoint ordinary offsets +.4,+1; durable offsets -.5,-.5): confirm precision 92%, TPR 89.844%, old/new 78.125/80.729%; fused precision 88.971%, TPR 94.531%. Candidate queue overflow/pending counts are 3/3 in each independent/correlated run and 24/9 in shift (counts repeated across widths); plastic writes never stall.

Score-only independent confirmation: 26/1M false admissions, 93310/100000 true admissions. At 1 durable per 256 ordinary writes, precision 99.292%, conservative joint 95% lower bound 98.964% (one-sided exact-binomial 97.5% bounds on FPR and TPR). Fused estimate 99.587%, lower bound 99.331%, TPR 98.787%. Correlated confirmation precision 76.884%, TPR 94.34%; shifted post-phase precision 79.56%, TPR 82.804%. Robust confirmation precision lower bounds 99.689% correlated and 99.136% shifted post-phase, but TPR 46.082% and 26.029%. No two-stage arm meets both targets across these distributions.

For prevalence 1/257, precision >=.99 at TPR .85 requires FPR <= .85/(99*256)=3.353851e-5. At stage-one FPR .01, the conditional stage-two FPR must be <=.003353851. Multiplication of marginal FPRs assumes conditional independence. In the equal-covariance Gaussian synthetic model, the optimal likelihood-ratio separation is d'=4.5 sqrt(2/(1+rho)). At rho=.75, d'=4.810702 and the Neyman–Pearson minimum FPR at 85% recall is 8.023878e-5. Any classifier of these scores at recall >=.85 has precision <=1/(1+256*8.023878e-5)=97.9873%. Meeting both targets at .85 recall requires d'>=5.022856; an additional independent standardized Gaussian signal needs separation >=1.444377 under this idealized model.

Audit: 3024 complete unique records, zero state-cap violations, zero queue-accounting violations, zero plastic-write violations. Three regime runs totaled 3.42955 s on one CPU thread; excludes stress/audit. Paired eight-seed bootstrap for confirm minus strict single old recall in independent cues +21.875 pp [12.5,32.292]. Exploratory thresholds and synthetic cues only. No claim of actual verifier independence, real checkpoint performance, exact peak memory or inference cost.

Executed source Git blob 16683eb8c6146f406c44a4a961063861d89098a7 verified identical to committed source. SHA256 e5568215e4b1714a9bf4f0a6fe74fff129589d90afa17fbb746cd98a51feeb44. Raw combined receipt SHA256 61a53b2a0212c7363ced47661d71268b58b93f0268d8936d4c0632ccdde9899d. Re-run source to regenerate raw records. Next: genuinely distinct evidence sources or typed certificates, prospective rare-event audit and actual recurrent checkpoint instrumentation.
