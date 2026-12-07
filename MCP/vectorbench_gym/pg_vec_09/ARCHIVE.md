# PG-VEC-09 archive integrity and continuation

Parent PG-VEC-08 archive SHA256: 846bf1bd9f017eb8872c5a92a27c0a91d22f56894b026f1716065778bd827c0f.
PG-VEC-09_completed_cpu_pilot.zip: 2520810 bytes; SHA256 32200943cf114427ba54b0c4c549f9bab48bc90baab400fe8a6dc9f10177b8e7.
All seven archive manifests verified against ZIP contents (374 checks: 40+75+35+78+39+37+70); ZIP CRC verified.
PG09_SHA256SUMS: cddd3d600ab264c457cba41dada6540f387ccc40adac6467a4f6f8e2fc137b47.
pg09/run/protocol.json: 97387234b45eab6474fd2986796f1d5f5c2c378840943aba3a6350e47c3b59de.
pg09/run/freeze.json: 0896edca9a6729806bdffcf63dc87d47db6047dd42604abd7df61e3e7a6942ae.
pg09/RESULTS.json: 0b97191a94189619e2483e59c5bf2e42048ac3f09977a2b4bba77fc488407259.

Receipt hashes under pg09/run:
```
16621a33f03141381ad79249be605ce7320b6663b9504dec8522dffe7602e693  root_3501.json
9975e98a30b5e15a5d20778085cb65d286002015b4071bb294f63a3e1eb87e5d  root_3502.json
e52018e325f4bf8d0022daf88174e6abf412112f74c94648c11d7423af249f0a  root_3503.json
2c95ac847eb9f876ffc4353060c39a5183d74efed8d2a45da03bc522901145ce  root_3504.json
dc9c58fd5507b22c01d590701ef1f523da2986ddf79859e44e08d570530087bf  root_3601.json
4a435f3f958bef721cdbe1c38ac33cea0240f0ebc80f4da68d120e69c17c1dd2  root_3602.json
a5091ee150bd6a0906e2a30ad71797c67c8a42d293f593ada1285bf76683b316  root_3603.json
4baf02d42b11bcba1d2cedb420c9e34f4099934504a32d8dd82e6dce736b4be5  root_3604.json
b1c70b146a0f2b0d75155a99eed4cc1c2b92a5e75332851653f4006a1fe261ff  root_3605.json
be5814b30b1f9e869a63ecaa12ee501c9bbf36387d758a0cfd3758da866c7cab  root_3606.json
84f0045d5ee74e48e8b43a5a034e06febfd73108fc27b343d2cdccfde757de0e  root_3607.json
7007e8e3c569a6e3a09be063db2c0dbea4e3ef5943bc5a69278936e44f15b7cb  root_3608.json
```

Public source, tests, audit script, protocol and report matched local Git blob hashes. Full archive and raw receipts remain private pending inherited checkpoint redistribution clearance. Test suite: 18 passed, one inherited strict xfail. All 18 watchdog workers completed, peak 536.141 MiB. Audit recomputed metrics for 27,648 rank rows and 3,456 candidate rows (18,432 and 2,304 on audit roots). Hosted CI unrun. SciFact and Git DNS blocked; source transferred via connector. PUBLIC_PILOT_ONLY.

## PG-VEC-10 continuation

Use the verified source overlay at https://github.com/MoralityLabAI/HybridTRMLDT/tree/8e10e40d01e3c6adeec40e509adfeb1e92851229/MCP/vectorbench_gym/pg_vec_09 and the authorized private archive above. Read applicable AGENTS.md; replay PG09 audit and preserve negative results. Predeclare a new matched listwise versus pairwise ranking objective, optionally a hard-negative arm; fix the candidate budget (96), parent initialization, seeds, query examples and optimizer-step schedule. Use fresh disjoint roots (e.g. 3801–3808 train, 3901–3904 dev, 4001–4008 audit); report primary six-distractor nDCG and clean floor, cross-pool performance and ideal ranking ceiling. Keep frozen and listwise controls. Distinguish post-audit selection from confirmation. CPU one thread, 2 GiB watchdog, no cloud until measured need. Obtain real corpus and hash before any natural-language claims. Commit/push shareable source and reports, verify remote and tests, update draft PR #65; keep restricted weights outside public Git.
