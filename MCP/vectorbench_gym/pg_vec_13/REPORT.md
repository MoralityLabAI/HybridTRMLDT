# PG-VEC-13: frozen score decomposition and graph saturation

Status: SYNTHETIC_PREFLIGHT_ONLY. External development result remains pending. Parent external-dev commit b0d1f991536561a3eceb8588971702c4f393e503, draft PR #65. The committed PG12 report establishes that SciFact eligible nDCG@10 is .800979 BM25 and graph, .222679 and .106062 for frozen pairwise seeds 17 and 29, with candidate recall .960377 and attainable nDCG .963706. The underlying private raw data and receipt were not available in this container. The external-dev aggregate reports equal per-query nDCG, not necessarily identical document rankings. The new diagnostic compares both actual rankings and scores.

## Structural hypothesis

In the unweighted graph arm, the score before min-max normalization is a*b + .025*(a+b) + .01*BM25, where a,b are the strongest two max-product term channels. For queries of at least two known terms, direct matches have channel value 1; paths involving graph edges have value at most .85. A document with two direct matches has score 1.05 + .01*BM25. A document without two direct matches has score at most .85+.025*(1+.85)+.01=.90625. Thus, in exact arithmetic, if all BM25 top ten have at least two direct matches, the graph preserves their ordering (subject to finite precision ties). This is a sufficient condition, not a proof that it explains all SciFact ties. Measure exact rank identity, top-ten overlap, direct-match saturation, and graph stage 0 versus 2 on the actual external queries.

The frozen mask-safe ranker returns 4 times the min-max-normalized gated top-two prior plus the final neural readout. A forward hook extracts the actual readout and the diagnostic reconstructs the prior with the original tensor operations, asserting exact equality with the model score. It ranks BM25, graph, prior only, readout only and full model on the same candidate pool. No fitting or selection.

## Local synthetic diagnostic

All 768 variants from the PG10 training roots 3801–3808 (0,3,6 appended terms) regenerated with the identical corruption seed and IDF candidate pool. This is a training-distribution diagnostic, not held-out generalization evidence.

| Statistic | Value |
|---|---:|
| Queries with all BM25 top-ten documents saturated | 34/768 |
| Exact graph/BM25 rank identity conditional on saturation | 34/34 |
| Exact graph/BM25 rank identity overall | 34/768 |
| Mean direct density | .025554 |
| Mean expanded density | .417388 |
| Mean known query terms | 5.75 |
| Candidate recall | .874349 |
| Mean BM25 top-ten fraction in pool | .999870 |

| Component | Seed 17 | Seed 29 |
|---|---:|---:|
| Mean within-query prior/BM25 Pearson correlation | .426577 | .421913 |
| Readout/BM25 correlation | -.666929 | -.658693 |
| Final score/BM25 correlation | -.262930 | -.200144 |
| Prior range | 4.000 | 4.000 |
| Mean readout range | 4.007384 | 3.356409 |
| Prior-only nDCG | .317580 | .334103 |
| Readout-only nDCG | .289499 | .324050 |
| Full nDCG | .468061 | .463608 |

The training distribution rewards lexical downweighting; this is a plausible transfer failure mechanism, not yet measured on real queries. Compare the frozen components on SciFact before training any new model. Same-pool BM25 is required to separate candidate effects from ranking effects; the parent full-index BM25 / neural candidate ceiling ratio is not strictly a same-pool measure.

Runtime 6.368642193 process CPU seconds, 381.90625 MiB process high-water RSS; one CPU thread, GPU disabled. Three new regression tests passed (3.39 s), covering exact parent fixture rank/pool parity, synthetic invocation parity and saturation, single-term score decomposition. The inherited 29 passed / 1 xfailed status is from the parent PG12 run, not a new full-suite execution. Hosted CI unrun. The aggregate-only complete local diagnostic is synthetic_full.json.gz: compressed SHA256 59f0bb665cee480d8071c9463ef01b65addf0248c09e7d7d7990320c5104eeee; decompressed JSON SHA256 4a9b917c0810416604f22b6e6c8f5d9fa3a13b3f523fea9713bd863ba6e4c64e. Source SHA256 00824cc9328d566ad626445bdda583f9c936c2104dfc13a3ac72a2a3dceadffa, test SHA256 f02e03b29f45dc4ae3bfa113a923fbff3b83a00330131fc9959e16d53cebbf18. No dataset content or individual query/document records in the diagnostic.

## NEON external diagnostic

Read applicable AGENTS.md. Fetch the research branch. Use the existing verified PG12 extraction (WORK), original converted SciFact development folder (DATASET), and original private full development receipt (PARENT_RECEIPT). No new download, refit, checkpoint or archive search is needed. Keep the licensed corpus and raw receipt private. Use the same Python CPU environment from PG12. Set PG13 to the absolute path of this directory in the public checkout.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export PG13_WORK="$WORK"
python -m pytest -q "$PG13/test_diagnose.py"
mkdir -p "$WORK/runs/pg13"
python "$WORK/pg07/watch.py" --log "$WORK/runs/pg13/diagnostic.log" --receipt "$WORK/runs/pg13/diagnostic.watch.json" --rss-mib 2048 --seconds 600 -- python "$PG13/diagnose.py" --work "$WORK" --dataset "$DATASET" --parent-receipt "$PARENT_RECEIPT" --out "$WORK/runs/pg13/diagnostic.json"
```

The script checks all three dataset digests, original private PG12 receipt digest, expected cardinalities and checkpoint hashes; reproduces 188 original query rankings and the candidate pools (159 neural-eligible, 29 fallback). Records parity for all arms and exits nonzero on rank/pool drift after preserving aggregate diagnostic. A digest or assertion failure is a blocker; do not weaken checks silently. Use no test labels, training, or hyperparameter selection. Report saturation conditional rank parity, graph/BM25 exact order and overlap, stage 0 vs 2, same-pool BM25 and graph, prior-only and readout-only nDCG, full ranking, feature distributions and component/BM25 correlations on the synthetic and external subsets. Confirm memory/watchdog; report environment and timings separately. If external prior or readout collapse is confirmed, propose a residual-over-BM25 ranker trained on separate natural-text training data, with zero residual initialization, matched nonrecurrent and recurrent controls, and BM25-preserving rank/margin tests. This is a proposed next experiment; no fit until this diagnostic completes. Keep CPU local.

Commit public aggregate-only diagnostic, watchdog summary, tests, report and checksums to PG13 research folder, push and verify remote commit and receipt hashes, update draft PR #65. Do not commit dataset text, per-query records or private paths. Verdict DIAGNOSTIC_EXTERNAL_COMPLETE or PARENT_RANK_DRIFT, or exact blocker. Do not merge.
