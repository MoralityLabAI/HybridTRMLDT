# PG-VEC-09: matched candidate-distribution ranking training

Status: PUBLIC_PILOT_ONLY. Parent PG-VEC-08 archive SHA256 846bf1bd9f017eb8872c5a92a27c0a91d22f56894b026f1716065778bd827c0f; all six inherited manifests and the PG08 receipt audit passed. CPU one thread, sampled 2048 MiB watchdog; no GPU/cloud. Fresh synthetic train roots 3401–3408, dev 3501–3504, audit 3601–3608. Each root contains 32 underlying queries, with 0/3/6 appended terms. No natural-language dataset results or sealed confirmation.

## Protocol

Freeze candidate pools and parent PG07 mask-safe auxiliary checkpoints (seeds 17,29). Uniform, IDF-squared and PG08 learned candidate pools retain exactly 96 documents. All rankers receive unweighted features on the selected candidates. Train three arms per seed from the same parent weights: uniform candidates, IDF candidates, or a deterministic 50/50 mixture of uniform and IDF queries using (root+qi+noise//3)%2. Mixed selects one pool per query, never joins pools. Train 768 variants per fit, AdamW lr .003, weight decay .01, batch 16, two epochs, 96 optimizer steps, grade-weighted listwise cross-entropy with gradient norm clip 1. Missing-positive queries contribute zero rank loss; no auxiliary membership BCE in this continuation. Same permutation schedule within each seed, verified hashes. Nonempty-positive train variants 746 uniform, 768 IDF, 758 mixed per seed. This compares fine-tuning distributions at equal step and candidate budgets, not equal positive examples. Protocol saved before fitting; checkpoint freeze before dev/audit; no dev selection. Evaluate all six fits and two frozen parent seeds on all three pools. Primary IDF-trained minus uniform-trained on IDF candidates with six added terms; clean nDCG floor -0.02 vs frozen same-pool. Two seed means and paired eight-root bootstrap; secondary contrasts descriptive, no multiplicity adjustment. Training choices (two epochs, listwise loss, balanced alternating mix) were fixed by implementer prior to runs.

## Results

| Pool | Noise | Frozen | Uniform-trained | IDF-trained | Mixed-trained |
|---|---:|---:|---:|---:|---:|
| Uniform | 0 | .54212 | .60042 | .59664 | .59198 |
| Uniform | 3 | .36241 | .40361 | .40343 | .40489 |
| Uniform | 6 | .27252 | .32700 | .31295 | .31941 |
| IDF | 0 | .53931 | .59892 | .59435 | .59142 |
| IDF | 3 | .36913 | .41001 | .40598 | .41339 |
| IDF | 6 | .28451 | .33419 | .32298 | .33104 |
| Learned | 0 | .52933 | .58302 | .57847 | .57683 |
| Learned | 3 | .35447 | .40744 | .40359 | .40850 |
| Learned | 6 | .26682 | .34760 | .32352 | .33518 |

Primary delta -.0112096379 (95% root bootstrap [-.0347582508,.0093198828]); mixed vs uniform on same pool/noise -.0031542400 [-.0208896289,.0141432407]. Clean primary IDF-trained gain vs frozen .0550396447 [.0395990372,.0700897238], clears floor. No support for superior IDF-specific training. Best observed secondary combination learned pool/uniform training improves over same-pool frozen .0807813235 [.0626300687,.0968706922]; post-audit combination choice requires fresh confirmation. At +6 terms, candidate recall/ideal nDCG: uniform .628906/.716412, IDF .790039/.878704, learned .773438/.818869. Frozen full-corpus lexical BM25 .076602 and graph .203298. All fits improve clean mean nDCG on all pools, but remaining ranking headroom is large. No production admission, causal claim or claim of generalization to official VectorBench. Synthetic appended-term distribution may differ from real queries. No controlled end-to-end latency comparison.

## Integrity and replay

18 worker receipts complete; max sampled RSS 536.141 MiB, total six fit process CPU seconds 44.2753 (includes feature collection; excludes startup). Audit regenerated relevance judgments and validated 18,432 audit ranking rows and 2,304 audit candidate rows; including dev 27,648 ranking and 3,456 candidate rows. Receipt audit does not rerun inference. Test suite 18 passed, 1 inherited strict xfail (PG07 frozen padding bug). SciFact HEAD and direct git access failed DNS (curl 6, git could not resolve github.com). Full bundle includes parent restricted checkpoints and derived weights; keep private until redistribution cleared. Public source/report overlay only. Hosted CI not run.

In fresh authorized extraction, verify all seven SHA256SUMS manifests, then:

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q MCP/vectorbench_gym/test_pilot04.py MCP/vectorbench_gym/test_pilot05.py MCP/vectorbench_gym/test_pilot06.py MCP/vectorbench_gym/test_pilot07.py MCP/vectorbench_gym/test_pilot08.py MCP/vectorbench_gym/test_pilot09.py
python -m pg09.audit09
```

Compare with pg09/RESULTS.json. For a fresh fit, work in a separate extraction, move pg09/run and pg09/logs aside and create pg09/logs. Run `python -m MCP.vectorbench_gym.pilot09 protocol --out pg09/run`, then for each arm uniform/idf/mixed and seed 17/29 run `python pg07/watch.py --log pg09/logs/ARM_SEED.log --receipt pg09/logs/ARM_SEED.watch.json -- python -m MCP.vectorbench_gym.pilot09 fit --out pg09/run --arm ARM --seed SEED`. Run `python -m MCP.vectorbench_gym.pilot09 freeze --out pg09/run`. For every root in 3501–3504 and 3601–3608 run `python pg07/watch.py --log pg09/logs/root_ROOT.log --receipt pg09/logs/root_ROOT.watch.json -- python -m MCP.vectorbench_gym.pilot09 eval --out pg09/run --root ROOT`. Replace placeholders. Audit again; keep old receipts. Watchdog samples RSS, use cgroup/Docker for hard cap. Timing and checkpoint bytes can differ across environments.

Next: predeclare pairwise/hard-negative ranking loss comparison on new disjoint roots with fixed candidate budget, compare against matched listwise continuation and frozen controls, include ideal ranking ceiling and candidate-coverage bounds. Evaluate on natural-language development data when available; no test-label tuning or cloud before measured need.
