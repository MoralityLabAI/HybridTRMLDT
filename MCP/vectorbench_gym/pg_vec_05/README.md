# PG-VEC-05 public CPU pilot (2026-12-07)

Scope: source-only overlay on the pinned PG-VEC-04 archive, whose checkpoint public redistribution is not cleared. Do not put the complete archive or checkpoint into this public repo. Use the access-controlled bundle provided to the maintainer. No refit and no external natural-language corpus tested.

## Reproduction
Complete local archive: PG-VEC-05_completed_cpu_pilot.zip, 336456 bytes, SHA256 a16f928bb3330aef0860624998e5bdc61f90a30a723bc612a0e23d872397e6bb.
PG05_SHA256SUMS SHA256 66030edebda4591c33e5b4e4be1651382f9d469000ec91631610952740cb920f.
Previous PG-VEC-04 archive SHA256 f304b1c345bceb29c34a969cadca333c49d004fea93614689a3cfa4bf795d8e0. Both previous manifests verified. New source, tests, audit, freeze and watchdog are byte-identical to the local run files. Extract the completed archive into a fresh private directory. From its root:

```sh
sha256sum -c SHA256SUMS
sha256sum -c EXECUTION_SHA256SUMS
sha256sum -c PG05_SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
python -m pytest -q MCP/vectorbench_gym/test_pilot04.py MCP/vectorbench_gym/test_pilot05.py
python pg05/audit05.py pg05
python pg05/run05_batch.py --mode smoke --out runs/pg05_smoke --rss-mib 2048 --reps 1
python pg05/run05_batch.py --mode scale --out runs/pg05_scale --rss-mib 2048 --reps 2
```

For an authorized SciFact dataset, preflight: python pg05/run05_batch.py --mode natural --beir datasets/scifact --limit 8 --out runs/pg05_scifact_smoke --rss-mib 2048 --reps 1. Record dataset provenance and hashes first. Public test labels are not sealed confirmation.

## Results
Development roots 1701–1704, audit roots 1801–1812, 384 queries, 5760 timed runs, 1152 optimized-reference parity checks. One frozen checkpoint. Index CPU summed over 12 roots .162626 s. CPU warm-index cost only; shared augmented index. Peak worker RSS 375.92 MiB. Main audit and scale ran in separate sequential workers under a 4 GiB cgroup, no 2 GiB watchdog. Independent watchdog smoke passed at 2 GiB and killed intentional 64 MiB run. Six regression tests and all 12 receipt audits passed. Two tool timeouts resumed from durable per-root receipts without changing the freeze. Preliminary dev-only cache-counter bug fixed before freeze; preliminary receipt retained.

| Arm | nDCG@10 | Median CPU ms | P95 CPU ms | Total CPU s |
|---|---:|---:|---:|---:|
| neural04 | .492507 | 2.720115 | 3.616911 | 3.295681395 |
| router04 | .519664 | 2.968810 | 4.028023 | 3.102023706 |
| neural05 | .492507 | 2.072286 | 2.874649 | 2.534870838 |
| cold05 | .519664 | 2.242920 | 3.122679 | 2.334808397 |
| cache05 | .519664 | 2.211993 | 3.032991 | 2.254005235 |

Cold router saved 24.73% vs original router (root-bootstrap 95% 24.14–25.38%); 29.16% vs original neural, 7.89% vs equally optimized neural. Cached router saved 27.34%, 31.61% and 11.08% vs the same arms, respectively. Cache hit rate 30.78%, peak cache array bytes 1572480, cache reset at the start of each randomized query stream. Exact quality .897007; nDCG .519664. Both quality gates missed; median <=2.5ms and >=20% savings against original neural passed; >=20% savings vs equally optimized neural failed. PUBLIC_PILOT_ONLY.

Profile (128 dev queries, 84 neural): lexical 74.472 ms, graph 84.951 ms, gate 27.187 ms, candidate reference 19.147 ms, neural 143.218 ms total. New postings, changed-frontier expansion, final-only read. Static index; clear/rebuild cache on index change.

Scale stress: 8 exact queries, 2 streams, one root each, not quality benchmark. 10K docs 388.21 MiB RSS, 0.1957s build CPU, original router 205.71ms total, cold 194.09ms, cached 181.90ms, optimized neural 138.53ms. 100K docs 519.73 MiB RSS, 2.0352s build, original router 1896.26ms, cold 1830.61ms, cached 1845.34ms, optimized neural 1362.92ms. Cache adds overhead vs cold at 100K (28.8MB cache); keep optional. No cloud allocation. Local 96-document BEIR fixture passes parity but 2/4 queries fall back on unsupported query lengths. Actual SciFact download blocked by DNS (curl exit 6). Git DNS blocked as well; connector transferred source-only overlay. Remaining work: sparse union reductions, long query extension, natural corpus, independent confirmation and outer RL agent.

Results.json in local archive SHA256 f539736a21da8f130f375fe86d3a7b42a34b43bb0add289397fc440664b5f411. Receipt hashes:
```
51ca7a6f967ae47c42b0d52e97a3cbe44e6d0dd27f7619a4bf463b32887128bb  pg05/audit/1801.json
e85a16fbf6b0bda50866c3e7427c2a7172c538310b6bd68cac1cbf038ad9f453  pg05/audit/1802.json
6d373dd0dda01e9e8a56c66481ae0be090df421264081b8b474b5ae90db96272  pg05/audit/1803.json
0c298372d7b455422be47e3d0cc9a637433ebe4512f99deaf9898a42b3803799  pg05/audit/1804.json
350d70ae2789629313fbcd5ff7f0dd62d45621c85effeffaf235652b35eb3a53  pg05/audit/1805.json
f818d99f95cfcace40a1c230d6a02cadf60c194c3051b56dde175cb8899d685c  pg05/audit/1806.json
c7ea8a141bcd00f589f3b3b891dc12942d59dc2f5d62e874d979db7a9f5f410c  pg05/audit/1807.json
e6da734c254e0522320ffcd75f0652888e9d02b2b097044091e4cc4d3dde806c  pg05/audit/1808.json
5fcc79e04de52f6aeebd01d0af40d5bae518f165944dcc2f521e96cd5b75c7ce  pg05/audit/1809.json
e8c0830f725538c7e0a2ef764f8582aad16075ce9b3a72fa49ae03cf297f0312  pg05/audit/1810.json
d097e7e1d3e479928f653da2dc1bad0d5790285b66ed565db931380aa3721922  pg05/audit/1811.json
ced9aaff24d015e0758378234402af9501a158d7b8dba4e570f342897b957a2e  pg05/audit/1812.json
```

Remote CI not run; full archive and raw receipts are provided privately. No checkpoint upload or merge.
