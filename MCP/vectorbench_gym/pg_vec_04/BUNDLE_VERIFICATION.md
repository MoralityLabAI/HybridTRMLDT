# PG-VEC-04 bundle verification

The original `PG-VEC-04_completed_pilot.zip` (228,343 bytes) was recovered from the author's saved files. Its measured SHA-256 is `f304b1c345bceb29c34a969cadca333c49d004fea93614689a3cfa4bf795d8e0`. The original ZIP stays in access-controlled storage; it includes a frozen checkpoint whose public redistribution has not been verified. Request the pinned ZIP from the maintainer before attempting a full replay.

## Independent checks

- `SHA256SUMS`: 40/40 entries matched. `EXECUTION_SHA256SUMS`: 75/75 entries matched.
- Frozen `checkpoints/loop_17.pt` SHA-256: `e9c34f8a58b38fc9320b663e31ee93351f10eddb14c581a5ac626c5dc2144054`.
- Independently matched all 12 pilot root receipt hashes from `runs/pilot/supervisor.json`, counted 384 queries and 5,760 timed executions, and recomputed nDCG and CPU aggregates from the raw rows.
- Router nDCG@10 0.5228286543 vs always-neural 0.4987419748; aggregate warm-query CPU 5.018292281 s vs 5.338206435 s. Median CPU per query: 4.5066 ms vs 4.2962 ms. Recorded peak worker RSS: 375.54 MiB.
- Verdict remains `PUBLIC_PILOT_ONLY`. Three of four gates missed; SciFact and independent confirmation remain unrun. No inference or new pilot was run for this archive audit. The three archived PyTorch regression results were not rerun.

## Replay

Verify the ZIP digest before extracting into a separate directory. From its root, run `sha256sum -c SHA256SUMS` and `sha256sum -c EXECUTION_SHA256SUMS`. With the documented CPU dependencies, run `python audit_report.py runs/pilot` to audit the saved receipts and `python -m pytest -q MCP/vectorbench_gym/test_pilot04.py` for code-level regression checks. These steps do not require a fresh pilot. Preserve the public synthetic pilot designation and keep frozen weights and private files out of public Git history unless cleared.
