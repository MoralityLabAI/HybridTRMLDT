# PG-VEC-08 archive and replay integrity

Parent PG-VEC-07 archive: SHA256 2891254e37d34e6959c09ba2462195b88f6ab61932b14ba2c6738a1760330e33.
PG-VEC-08_completed_cpu_pilot.zip: 1554970 bytes, SHA256 846bf1bd9f017eb8872c5a92a27c0a91d22f56894b026f1716065778bd827c0f.
ZIP integrity and all six manifest checks passed directly against archive entries (304 files/check entries: 40+75+35+78+39+37).
PG08_SHA256SUMS: ccffce1a32b55f8cc1bf160ad46aab64ff329caba8499da3e12fe578b4f0527d.
pg08/coverage/freeze.json: 5486d6ab70176a807726e4f88b54a49d71a9f9a2711f05e733fd8ff5d4d3c4c7.
pg08/RESULTS.json: 536fd813cb17d7fd1e72efdecff24b1b8c7f5d06045c0a81c0cae9e48d30cc8f.

Audit receipt SHA256s (pg08/coverage):
```
0fb83359916a375b8ca0122eb3a10609fba169550e11c308a4bc680e2db824ae  3201.json
174394926ef2a896dd1985e66e8d7db537e2b3b561fa7938766bc920b9bf8f0c  3202.json
175f933407f883dbd194784f9e9cb0096b41c96522980efab54dd1259e72bc2a  3203.json
305fc8e7c77ba96f7cd29abd9c5015dae26ea29aabd809f1882a48d59b9751c5  3204.json
364a73b5258af6a61b473a4fff3534408d2a84e92c60a4fd92b859ff24b47a05  3205.json
64a92d47ac66ba0aa853683b11f31c5b81eb627e52eaac53494da80f31fd38d1  3206.json
9c64900b88289c844b38224b5dd0e6e4e4ca745a7f89512a423b4d846a91a1a6  3207.json
8492a3f11c9a9e9752c230f0179670166d81f5e9349f05796a7ccf08e076e201  3208.json
```

Remote source, test, audit script, synthetic-only logistic fit freeze, and report blob hashes matched tested local files. Full archive and raw receipts are available privately from maintainer; inherited checkpoint redistribution clearance pending. Tests 15 passed, one strict inherited xfail; all nine sampled watchdog workers passed; peak 380.02 MiB. Audit validated 3840 candidate records and 7680 rank outputs. Hosted CI unrun. SciFact DNS failed; PUBLIC_PILOT_ONLY.

## PG-VEC-09 continuation

Use the commit-pinned PG08 report at https://github.com/MoralityLabAI/HybridTRMLDT/tree/31c4f810b58911c8f1a64335cdd74b681fd32e5d/MCP/vectorbench_gym/pg_vec_08 and the verified private archive above. Read AGENTS.md where present. Recompute the PG08 audit; preserve old results. Use fresh disjoint train/dev/audit roots (3401–3408, 3501–3504, 3601–3608 proposed); predeclare primary nDCG with six appended terms and clean floor. Train matched recurrent rankers on uniform, IDF and mixed candidate distributions with same initialization, steps, seed pairs and budget. Cross-evaluate on all candidate distributions; report attainable nDCG ceilings, coverage, final rankings and family/noise metrics. Keep frozen PG07 and graph/lexical controls. Privileged membership/grade oracles are separate. CPU only, one thread, 2 GiB sampled watchdog, hard cgroup limit if needed. No cloud until measured need. Actual BEIR data requires download and hash; no public test judgment selection. Commit/push source and reports, keep restricted weights private, verify remote and test status; update draft PR #65. No merge.
