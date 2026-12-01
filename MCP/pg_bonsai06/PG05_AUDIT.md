# PG-BONSAI-05 Implementation & Results Audit

Reproduction command (`MCP/pg_bonsai05`, commit `457b426`):
- `python MCP/pg_bonsai05/math/test_oracles.py -v` -> 5/5 ok
- `python MCP/pg_bonsai05/test_gym.py -v` -> 3/3 ok
- `python MCP/pg_bonsai05/qualify_mcp.py` -> 8/8 (`all_ok: true`)
- `python MCP/pg_bonsai06/audit_pg05.py` -> see `runs/pg05_audit.json`

## Verified Root Causes for 80/80 Ceiling & Sham Anomaly

1. **100% Markov Observation Sufficiency (`0/851` ambiguous states):** `PgBonsai05Env.obs_vector()` exposed all internal flags (`discovered`, `has_evidence`, `evidence_stale`, `conflict_active`, `obligations_verified`, `macro_staged`, `cache_checked`, `missing_hit`) plus the 5-way family one-hot (`unknown` directly visible). Because `exact_planner_action` depended only on those visible flags, `reset_trm_k4_d48` needed zero cross-call memory (`80/80`).
2. **Privileged Feature Leakage (`144/144` exact match):** `obs_vector[22]` encoded `1.0 if (obligations_verified and not conflict_active and macro_staged and has_evidence and not evidence_stale) else 0.0`, directly signaling `final_commit` readiness.
3. **Insufficient Horizon & Template Overlap:** Mean episode length was ~6 steps over 5 deterministic family templates shared across `train`, `dev`, `test_locked`, and `confirm_sealed`.
4. **Intervention Sham Bug (`42/80` vs `74/80`):** In `MCP/pg_bonsai05/train_and_eval.py`, `swap_h` and `reset_mid_h` triggered once at `step == 2`, whereas `matched_sham_h` replaced `h` with a random vector at **every step**, inflating sham damage (`42/80`) beyond targeted single-step interventions (`70/80` swap, `74/80` step-2 matched sham).
5. **Windows RSS Counter Bug (`0.0 MiB`):** `ctypes.windll.psapi.GetProcessMemoryInfo` failed silently (`0.0 MiB`); fixed in PG06 via `K32GetProcessMemoryInfo`.
6. **Raw vs Membrane Separation:** PG05 logged `cert_logit` proposals only as host-certified counts (`91/91` certified, `0` rejected on `test_locked`) without separating raw neural predictions from host fallback.
