# PG-VEC-06: compact support and long-query stress

Status: PUBLIC_PILOT_ONLY. Source overlay on PG-VEC-05 archive (checkpoint redistribution clearance still outstanding). Frozen graph, gate and weights; no training. On root-disjoint public synthetic audits, 768/768 rank/action/term/metric comparisons passed across 384 queries (router and neural-only). Scale added 32/32 comparisons. 22 workers completed with 5,760 timing records (4,608 standard; 128 scale; 1,024 long). Eight local regression tests passed, receipt consistency and prior manifests passed. No hosted CI run.

| Corpus | Router05 median ms | Compact median ms | Aggregate CPU saving | Peak worker RSS MiB |
|---|---:|---:|---:|---:|
| 1,008 | 2.332708 | 2.276850 | -2.32% | 375.35 |
| 10,000 | 10.515742 | 2.540783 | 74.56% | 385.34 |
| 100,000 | 108.829911 | 2.862552 | 97.37% | 493.19 |

Standard router nDCG 0.557865643 and recall 0.61328125 unchanged, compact mean support 822.29 documents. The scale lane uses one root, eight exact queries per size, two repetitions, support 1,008 docs. Warm CPU excludes indexing; 100K index CPU 2.041s. Synthetic unrelated distractors deliberately preserve sparse support; real large corpora may have dense overlap. 1K aggregate CPU gate missed, others passed. The 2 GiB watchdog polls worker RSS every 50 ms; use cgroup/Docker for hard enforcement. No cloud expenditure.

Long query lane: 256 synthetic queries on eight fresh roots, appended six uniformly sampled distinct corpus-vocabulary terms absent from query, one timing repetition. nDCG: BM25 fallback .0887364, full graph .2023811, variable-channel frozen neural .1490904, IDF-five .0357347. The full graph wins descriptively; no training or policy selection, natural transfer unmeasured. Neural arm supports up to 16 known terms, fallback above 16. Do not deploy as an admitted long-query router. Four-query local BEIR-format fixture completed, not a real dataset. SciFact HEAD request failed DNS (curl code 6); no natural corpus result.

Compact support includes all postings from reachable term states and first K document IDs for zero-score ties; reductions use implicit zero coordinates for global moments. Scratch mapping mutable, single worker; do not share across concurrent queries. Query scoring may materialize full support with frequent terms. Keep dense path available; adaptive dispatch remains to be validated. No universal floating-point parity claim.

## Replay
Extract full archive into authorized private directory. Verify SHA256SUMS, EXECUTION_SHA256SUMS, PG05_SHA256SUMS, PG06_SHA256SUMS. Set OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''. Run `python -m pytest -q MCP/vectorbench_gym/test_pilot04.py MCP/vectorbench_gym/test_pilot05.py MCP/vectorbench_gym/test_pilot06.py` and `python pg06/audit06.py`. Compare JSON with pg06/RESULTS.json. For fresh timing replay, move old pg06/audit, pg06/long and pg06/scale directories aside in a separate extracted copy, then run `python pg06/run06.py audit --count 12`, `python pg06/run06.py scale --count 2`, `python pg06/run06.py long --count 8`. Batches can use --start and --count. Source-only overlay can be copied onto pinned PG05 archive preserving relative paths. Timing variation expected. Keep all results and negative findings, never overwrite archived receipts.

Next: density crossover benchmark with fresh roots; variable-length query training on roots and real corpora with distractor controls; hard memory cap and independently sealed evaluation.

## Archive provenance

- PG-VEC-06_completed_cpu_pilot.zip (479713 bytes): SHA256 `50a9d55d87f9d492c672dcc1a1375571bbc056e62becb08b98b4383cb6043b8a`
- PG06_SHA256SUMS (78 entries): SHA256 `ca51bc776a63f9069312c2a5ba9051c9cad3a665ad242b3747c80206e672dded`
- pg06/RESULTS.json: SHA256 `9afb026f2f001f97e06e5873d4afc64597464f24229cee3b72dba84c69f19faa`
- Parent PG-VEC-05 archive: SHA256 `a16f928bb3330aef0860624998e5bdc61f90a30a723bc612a0e23d872397e6bb`

All source overlay file Git blob IDs checked against tested local source. Full archive remains access-controlled due to inherited checkpoint redistribution restriction.
