# PG-VEC-10 archive integrity and continuation

Parent PG-VEC-09 archive SHA256: 32200943cf114427ba54b0c4c549f9bab48bc90baab400fe8a6dc9f10177b8e7.
PG-VEC-10_completed_cpu_pilot.zip: 3471586 bytes; SHA256 ace992a7d6765de676489d4f94fe2e700ba1b3914d61fef2da2e7408633879ea.
All eight archive manifests verified against ZIP contents (443 checks: 374 inherited + 69 new); ZIP CRC verified.
PG10_SHA256SUMS: 4fb087933826cf47e2101397653ff499841f2ef52cffcb99c9f4ad1ff8e11caa.
pg10/run/protocol.json: badea1f4b40ecb276f88d173a0dad31f3344cc29dd065cbd1a90479543b2e41f.
pg10/run/freeze.json: e0b256521465dbe3dab2d5676d5ec207c9816c1fac044958c255f92f7bf33d15.
pg10/RESULTS.json: 81d2cc2d8907745a68075d467e6258090373cb6ad73ec3895918e87ab82ffa6e.

Receipt hashes under pg10/run:
```
cecd3dc5b7de48e42b11c756d54b35d2d800edad766bed36fc97af52c213ae2e  root_3901.json
257a9bccc7b4e8467f6af338dd86cf578015c7e4a2b73fdf66279089d8dd56ed  root_3902.json
9bf8e5b535f1dff0810b42cb082026079998b67f707e27caedc79e2ea9f212fe  root_3903.json
e527f122383d7d8cba9ea2b6fdaaecaec6461365e04ae0e613677ba7bfcae449  root_3904.json
7fdca996c5ccd6dd2880d9a58c3bc501c2db13a46b7c000fc9ab5944502cb424  root_4001.json
aef3f99abcbfd616f661406bb77045bc01893b94eae767d0a61b54360bdfa0ae  root_4002.json
dbd143eab45fff0df5a2a164f1437a0d304771498f01a34e4e2f7fb79bd98cc4  root_4003.json
3ea5ffab9000b1b9058f312dc69bb14e8876c148c3574a001b177232fb8ef1e7  root_4004.json
5ad936d42f6d77864d2e7b22874205f8ca53e2f374b9fef286dc80f5fce8ece2  root_4005.json
73f19383cb06efc7c7d971e2393a89d28476d55544179f9284e2a3dd9c80899c  root_4006.json
ca036462b8a2024d7dab73b3873cf8d8cdb45d47a225b3512552492c2d9f0524  root_4007.json
0ce42fdae9d3ac669812025f46296d861c0ddc2b90d93d1cfe3e019c4945358f  root_4008.json
```

Source, tests, auditor, protocol and report matched local Git blob hashes. Full archive remains access-controlled pending inherited checkpoint redistribution clearance. 22 tests passed, one inherited strict expected failure. 18/18 watchdog workers; maximum sampled RSS 594.56 MiB, maximum recorded process high-water RSS 597.48 MiB. Audit verified 27,648 rank outputs and 3,456 candidate pools including development. Hosted CI unrun. SciFact and direct Git DNS failures; source published via connector. PUBLIC_PILOT_ONLY.

## PG-VEC-11 continuation

Start from commit-pinned report https://github.com/MoralityLabAI/HybridTRMLDT/tree/727efe36f5a69a18034fa69cf6e01cb217414945/MCP/vectorbench_gym/pg_vec_10 and authorized private archive above. Read applicable AGENTS.md if present. Verify all manifests and replay PG10 audit. Freeze pairwise and hard experts; use fresh train/dev/audit roots (e.g. 4101–4108, 4201–4204, 4301–4308). Predeclare comparison of single pairwise, single hard, deterministic confidence rule and learned label-free reliability gate, with hard expert selected before neural scoring and exactly one expert invoked per query. Fix candidate pool and budget, matched seeds, evaluation and latency protocol. Primary six-added-term gain vs pairwise subject to clean nDCG loss <=2 pp, and report clean exact family separately. No oracle membership at inference. Include routing frequencies, root-level intervals, per-query regret, CPU/RSS and timing coverage. Select gate only using development roots. Keep CPU-only and 2 GiB sampled watchdog; no cloud before measured need. Actual natural-language corpus and hashes required for external claims. Preserve the negative hard-negative clean gate. Commit/push public-safe source and reports, verify remote and tests, update draft PR #65; keep restricted checkpoints outside public Git.
