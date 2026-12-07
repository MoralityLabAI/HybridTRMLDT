# PG-VEC-11 archive integrity and continuation

Parent PG-VEC-10 archive SHA256: ace992a7d6765de676489d4f94fe2e700ba1b3914d61fef2da2e7408633879ea.
PG-VEC-11_completed_cpu_pilot.zip: 4244074 bytes; SHA256 616ee2053794c7ed20b9090d810523e6c3bfe5f3b9eb4bc3ac7bbeff58849a6b.
All nine archive manifests verified against ZIP contents (485 checks: 443 inherited + 42 new); ZIP CRC verified.
PG11_SHA256SUMS: 09b39aa94a918d9bc3486046a4d6924e70f59b007b3d7ec9e0006052a7f141cb.
pg11/run/protocol.json: de37f3d43bc96887e079a1c19c6930534e5848afd6feb2b8774f9efc4d4d5ba0.
pg11/run/freeze.json: 7328a345142c6f0d3bd8a8468bffbe9c974bf8fe3eca23c89b56f38e4474755d.
pg11/RESULTS.json: 49a8fe9c8cf7f4e87bfea05c9ae8cafb732424fbc6cb7caa4e02ce964b2e66ab.

Audit receipt SHA256 under pg11/run:
```
314f5ebde854a35e50c28df43c2f1de768692e7db10e7c6d48141cd9dfd07f24  4301.json
604987d03e7dafe74858b5a32f0f2aa3c69960345bd44820107edab46fe5c1af  4302.json
96f4d1b38c8537467edb1bbe737d9e175b13418393946748319070c2dcd51db5  4303.json
e96cd7e07398b0f9a3f45d5950f7732738fda171fe15f61866267d17e29f0558  4304.json
0ecec3c29f03d0251eef8ceb5e81229eba9f2a0975e11d18d1dfd649e5dc6e31  4305.json
5428d3a8fe28beeb2dc178381027dd16be4f08354ff15017b8861cfa3d58df01  4306.json
4de3c832656bfe97cd69d133dafb4c96d9daa0d67071cacafb8954410945a1a8  4307.json
08b2cf5f3a22bf854c4fcb315259a9d736bcd8ba469adfdf88505b233d83a838  4308.json
```

Public source, test, auditor, protocol and report verified against local Git blob IDs. Full archive remains access-controlled pending inherited checkpoint redistribution clearance. Tests 25 passed, one inherited strict xfail. Nine watchdog workers completed; peak sampled RSS 379.74 MiB. Root 4308 interrupted receipt preserved and replayed; ranking and candidate arrays exactly matched. Auditor verifies 768 candidate pools, 6,144 ranking outputs and 12,288 timing rows. SciFact DNS failed (curl 6); direct Git ls-remote timed out (124). Hosted CI unrun. PUBLIC_PILOT_ONLY.

## PG-VEC-12 continuation

Start from commit-pinned PG11 source/report https://github.com/MoralityLabAI/HybridTRMLDT/tree/dbad13d500bfd153b4ed3ee060e79c004cf8be1b/MCP/vectorbench_gym/pg_vec_11 and authorized private archive above. Read applicable AGENTS.md where present; verify all manifests and replay PG11 audit. Retain frozen pairwise expert as default. Gate primary +0.34 pp, interval includes zero, with 16.16% measured reranking-stage overhead. Pause further synthetic-only gate tuning. On an authorized network-enabled local machine obtain licensed natural-language retrieval data (SciFact or comparable corpus), pin download and label hashes, keep public test judgments out of development selection. Start with 8-query smoke and report index size/time, OOV and known term lengths, fallback rates, candidate recall/ceiling, nDCG and whole-query CPU against BM25 and graph controls. Run judged development split if resource limits permit. CPU one thread, sampled 2 GiB watchdog and hard cgroup where available. If no judged dev split, explicitly construct source-disjoint development lane or report blocker. Next build minimal budgeted MCP fit/evaluate/submit surface with isolated hidden roots. No cloud allocation before measured need. Commit/push public-safe code, reports and integrity records; verify remote and test status; update draft PR #65. Keep restricted checkpoint bytes private. No merge.
