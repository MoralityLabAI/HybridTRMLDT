# PG-VEC-07 archive integrity

Parent: PG-VEC-06_completed_cpu_pilot.zip SHA-256 50a9d55d87f9d492c672dcc1a1375571bbc056e62becb08b98b4383cb6043b8a.

Completed PG-VEC-07 archive: 1,045,287 bytes; SHA-256 2891254e37d34e6959c09ba2462195b88f6ab61932b14ba2c6738a1760330e33. Local zip integrity passed, all four inherited manifests passed, all 39 new manifest entries passed. Full archive remains access-controlled pending checkpoint redistribution clearance. Obtain it from the maintainer, not public Git.

- PG07_SHA256SUMS: f43ea5116d5bce7136943e6a77c45a2a68a1b138b92a1f0616c1120fbc5c30a5
- pg07/RESULTS.json: 53b938841e52f733994a4aec14338d4b781ebe525127fa6d5c60c98bb0f1192d
- pg07/variable/freeze.json: cfd54ce4f267423f7fe6dd7c622c466af767eab91d3a870b50d093a49f25cb46
- pg07/variable/audit.json: 1d39587cf4573349ff9c436aba9479c5f68ca8cbb3ce603e8ae367b9218652c1
- pg07/variable/maskfix_replay.json: f027a7a108a4bf1b18fe73265a51271d84a56008ed06a07ee275ef7b6ec905af
- pg07/dispatch/freeze.json: fb7602b35e9a5f490c39b640cdbe8bc823403287d979ec2b163ef93f5957ef97
- pg07/dispatch/audit.json: b61c8f8e21a0f7417a04b2cf50f2b55f29ad0b613e3ff23d7808d6edcb6ef441

Remote source overlay files and report were matched by Git blob ID against the local tested files. Tests: 12 passed, 1 strict expected failure for the retained frozen-model padding defect. Five watchdog runs completed. Independent audit recomputed all 4,608 public variable-query audit rows, checked 90 dispatch comparisons and 720 audit timing rows. Mask-safe patch replay: 2304/2304 canonical rankings; 2303/2304 randomly permuted rankings. No hosted CI; synthetic public pilot only. See pg07/README.md for limitations and replay commands.
