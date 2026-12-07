# PG-VEC-04 public CPU pilot (2026-12-07)

Completed 12/12 roots 1601–1612, 384 queries, five arms, three repetitions (5760 timed executions). Frozen single-gate router nDCG@10 0.5228286543, exact nDCG 0.9078471005, recall@10 0.583984375. Always-neural nDCG 0.4987419748; paired root bootstrap difference 0.0240866795, 95% interval [0.0184078555, 0.0296646066]. Old and new routers matched ranks/actions on 384/384. 121 graph-only and 263 neural selections. Peak sampled/worker RSS 375.543 MiB; local 2048 MiB watchdog admission passed. Zero GPU. CPU Torch 2.10.0+cpu; Python 3.13.5; 4 GiB cgroup. Index CPU 0.24181347 s total (12 indexes). Warm query CPU over all three repeats: 5.018292281 s router04 versus 5.338206435 s neural2, 5.9929146% saving. Median 4.5065645 ms, P95 7.067722 ms. Three regression tests passed; receipt audit verified all 12 receipt hashes and score aggregates. Gates: exact ≥0.90 passed, nDCG ≥0.53 failed, median ≤2.5 ms failed, savings ≥20% failed. PUBLIC_PILOT_ONLY, no refitting or confirmation.

| Arm | nDCG@10 | Recall@10 | Median CPU ms | P95 CPU ms | Total CPU s (3 reps) |
|---|---:|---:|---:|---:|---:|
| BM25 | .2288436212 | .1438802083 | .419938 | .868714 | .570530120 |
| graph2 | .4528992283 | .5631510417 | 1.4143585 | 2.819002 | 1.894181004 |
| neural2 | .4987419748 | .5188802083 | 4.2961575 | 6.506158 | 5.338206435 |
| router03 | .5228286543 | .583984375 | 4.5837015 | 7.020277 | 5.073799231 |
| router04 | .5228286543 | .583984375 | 4.5065645 | 7.067722 | 5.018292281 |

Execution session terminated after four durable receipts. Preserved the interrupted supervisor and orphan root-1605 files. Resumed unchanged workers sequentially. Input manifest verified. External SciFact blocked by DNS (curl exit 6). No external corpus or cloud allocation. Runtime Git network also blocked by DNS. The full local archive contains frozen source, weights, preflight results, all complete and interrupted receipts, and manifest. GitHub connector accepts literal text/blob content rather than a local archive path; this commit records results and verification hashes, and full bundle transfer requires a local agent with Git access. Next: profile graph/feature/neural segments without selecting on pilot roots, and run SciFact preflight on authorized machine.

## Bundle verification and continuation

Download PG-VEC-04_completed_pilot.zip from the originating chat. Verify SHA256 before extracting. Archive SHA256:
f304b1c345bceb29c34a969cadca333c49d004fea93614689a3cfa4bf795d8e0

From the extracted directory, run `sha256sum -c SHA256SUMS` and `sha256sum -c EXECUTION_SHA256SUMS`. Then `python -m pytest -q MCP/vectorbench_gym/test_pilot04.py` and `python audit_report.py runs/pilot`. Audit verifies local archived receipts; no external confirmation. Preserve the full archive contents at MCP/vectorbench_gym/pg_vec_04/ in this branch; do not overwrite existing work. After adding the archive contents, run tests and audit again, commit, push, and verify remote. No cloud job authorized.

| File | SHA256 |
|---|---|
| Original input zip | 2419f3e46ad407c3bb2d99b995c523a846b454a30dd669c375c8f71e8766dc4f |
| PILOT_RESULTS.json | 93a8944efb64b6cbb661ca094212e7997987a8ad7a3ad80803180e16efe50917 |
| resume_pilot.py | dc4c6146a81746ecd1102d623b267b9f36f29a626eabf820ba45b1bdce33d194 |
| pilot04.py | fd4654dc1b00720eabdcf05c16190f98642b865be7d6b64809f0ce261d0d73c2 |
| checkpoint | e9c34f8a58b38fc9320b663e31ee93351f10eddb14c581a5ac626c5dc2144054 |
| router freeze | 19e31fd49a42b7eb9f0bf816f0c917e794ed03999f20629a5e24ccef0a138ee2 |

Receipt SHA256, under runs/pilot:
```
f65151f5e9c5ba676a45b81c1e8be735b1fd7478fc222c77142f1a2b286faa0f  root_1601.json
329e80b966c93dc20389b42b24efc19c38720e08ce61d5abac6641b0f1a41b2d  root_1602.json
107aac00a1810daf2bbd52a6ed3bfeba7f3f01556e2781c42a7cea109718aa9b  root_1603.json
ce1290b2ff587455017b7a984af28ce401e172e29f63f597685847e818d610f3  root_1604.json
fd7856cb5f3ebb84ba561fb46a5d2c868ec007687c239e9bb7ad6f1038ff4ccf  root_1605.json
cdb1d8a96905095fdcd360694a86b23199af79b21c9b71669ca88de392e9c317  root_1606.json
272995ee7280d408fc130dce5797f7d64eed9793d5f5367fc6841eeb7b5018ac  root_1607.json
229f5faab2964b0de1a3fd2ad01a8afbf33de06f434b60150cfc076f9ecbb41f  root_1608.json
08c83590873909e93ee516ec72de0235c1a23e72b75bec8fd1d1983ff0574087  root_1609.json
bc957b6d1ffa1d9506db4b0c7a09529ffd2caf1d9db7a717ca4e14d85a6600a5  root_1610.json
7cd40756964f156575b04084be4bbe489f50508b7a30c151619a5bcab559e28e  root_1611.json
912526027b165cce9df45bafe1c4a844d6b6d372c1ac20e256d4c19039f41020  root_1612.json
```
