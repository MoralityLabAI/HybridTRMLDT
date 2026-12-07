# PG-VEC-12 archive verification and continuation

Parent PG11 private archive SHA256: 616ee2053794c7ed20b9090d810523e6c3bfe5f3b9eb4bc3ac7bbeff58849a6b.
PG-VEC-12_completed_mcp_pilot.zip: 4277980 bytes; SHA256 235f9269354a5eb7774cee300160c505d21300c89d1634c6ebf2bcccf8202256.
All ten archive manifests verified against ZIP contents (515 checks: 485 inherited + 30 new); ZIP CRC verified.
PG12_SHA256SUMS: 1dcd53b3cf6af85d0f8a0ea6d443ec5c923c27a684a6f636cf063efd4f7b0f20.
pg12/RESULTS.json: c20a4ed47e69a49077c5a7e9fa8e17042f09eb16fdbf5735b991ddaf30db6b56.
PG11 receipt audit replay SHA256: 49a8fe9c8cf7f4e87bfea05c9ae8cafb732424fbc6cb7caa4e02ce964b2e66ab.

Receipt digests:
```
a00e00aee1ff5b2092147e3adf429cd3302a2c7068df4263d9809cd8c58e3222  pg12/fixture.json
7c8dedeae6d86ea403dbf9a241686f3b624d7b4531702c98886a1695d3128f5a  pg12/fixture.watch.json
b2918b1068e2ba3df0f9950ebf917540071acbcc4bea36adfd45a5d037fec4da  pg12/mcp_smoke/episode.json
df891a048abdf59e6a8bae33c9d84dd16d92cc3cd7860101632c1c25ca433ae4  pg12/mcp_smoke/transcript.json
9775355f31e2db9b3e67bd9a9fe14523e52f9f1143b5233061a9dd43fc991f1b  pg12/mcp_smoke/watchdog.json
c0f06081c8cc873c317545b0014536bf886f65363e46fc11d54b794ed4d08c15  pg12/tests.log
4ba500a7f59fd341709eb6e8efcd7f6d2ff20771869023292910f715f6f9da06  pg12/download_probe.log
```

Local source and remote Git blob IDs matched for adapter, MCP episode, tests, stdio smoke, auditor, README and handoff. Tests: 29 passed, one inherited strict xfail; two sampled watchdogs passed. Final MCP smoke 14 RPC calls, 384/384 deterministic units, single submission, peak sampled RSS 371.875 MiB. Fixture 16 ranking records and 32 timing records audited, peak 375.699 MiB. The synthetic fixture is not external-corpus evidence. Initial submission-reservation failure and intermediate replay retained. Original SciFact S3 and HF DNS failure (curl 6), BEIR resolution timeout (curl 28); direct Git DNS failure (exit 128). Hosted CI unrun. Full ZIP remains access-controlled pending inherited checkpoint redistribution clearance. No GPU or cloud expenditure. Status: EXTERNAL_CORPUS_BLOCKED_MCP_SMOKE_PASS.

## Network-enabled continuation

Use the source overlay and report at https://github.com/MoralityLabAI/HybridTRMLDT/tree/d574f38e171c566e46c7c70fde514019d3e834e2/MCP/vectorbench_gym/pg_vec_12 plus the maintainer-provided private archive above. Read applicable AGENTS.md if present. Verify all manifests; run the regression suite and python -m pg12.audit12. Follow pg12/README.md and pg12/NEON_HANDOFF.md for original SciFact validation evidence acquisition, license review, digest recording, conversion, eight-query smoke and full dev if within budget. Preserve failed runs. Keep public test judgments unused for tuning. The MCP pilot is a constrained family-search environment, not a security sandbox or actual RL training result. Independent hidden evaluation needs evaluator isolation from agent filesystem/network access. CPU one thread, sampled 2 GiB watchdog, hard cgroup if available. No cloud allocation before measured need and user approval. Commit/push public-safe source and aggregate reports, verify remote commit and tests, update draft PR #65. Keep data and restricted checkpoints private; no merge.
