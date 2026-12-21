# LoopedModelConstellationBench

Self-contained **Verifiers v1/v2** (`verifiers>=0.3.0`) taskset package built from `experiments/general_task_tournament_01` for evaluating and RL-training **Intellect 4** (or any single-model harness on Prime Hub) across 4 deterministically verifiable reasoning families with explicit `ABSTAIN` / `STOP` detection.

## Task Families (All Checkable, All Include `ABSTAIN`)

1. **`rule_switching`** — conditional mode-switching + sequential rule deduction (`CONFLICT` / `MISSING_PREMISE` abstain cases).
2. **`multihop_evidence`** — multi-hop provenance chains with `REVOKED` / `SUPERSEDES` overrides and distractors (`BROKEN_CHAIN` / `CONFLICTING_EVIDENCE` abstain cases).
3. **`schema_repair`** — JSON schema + cross-field invariant repair with minimal locked-field preservation (`UNSAT_SCHEMA` abstain cases).
4. **`state_planning`** — deterministic discrete state-transition planning with locks, hazards, and tight step budgets (`KEY_BEHIND_LOCK` / `TIGHT_BUDGET` abstain cases).

## Disjoint Splits

| Split | Count | Templates / Worlds | Use |
|---|---:|---|---|
| `procedural` (default) | configurable (`num_tasks`) | `synth_rl`, `graph_rl`, `worker_cfg`, `batch_rec`, `grid_rl` | High-volume RL / Intellect 4 spamming (zero eval overlap) |
| `train` | configurable (`num_tasks`) | `circuit_train`, `net_train`, `job_spec`, `sensor_cfg`, `maze_train` | Disjoint synthetic train pool |
| `dev` | `48` (pinned SHA-256) | `grid_dev`, `custody_dev`, `deploy_spec`, `ledger_tx`, `facility_dev` | Pinned dev benchmark (`324a2ffa...`) |
| `confirm` | `96` (pinned SHA-256) | `station_confirm`, `registry_confirm`, `pipeline_cfg`, `invoice_rec`, `schedule_slot`, `harbor_confirm` | Sealed evaluation (`b4f9ee2b...`) |

## Reward & Metrics

- **`exact_verified_reward` (`weight = 1.0`):** `1.0` iff the final JSON `"answer"` passes the exact deterministic verifier (or equals `"ABSTAIN"` on provably unsatisfiable/ambiguous roots); `0.0` otherwise.
- **Logged metrics (zero weight hacking):** `valid_json`, `bad_stop`, `bad_guess`, `abstained`, `abstain_expected`, `is_truncated`, `defect_aligned`, `ldt_eliminated_count`, `num_output_tokens`, and per-family `exact_<family>`.
- **Optional LDT A/B toggle:** `include_ldt_hint = false` (default) vs `true` appends only soundness-certified local precondition eliminations from `core.apply_local_ldt_membrane` (never eliminates the gold answer).
- **Optional helper tools (`toolset.py`):** `verify_draft_json` and `ldt_local_check_json` for multi-turn tool-enabled rollouts without leaking ground truth.

## Usage (Linux / WSL2 / Prime Hub / Intellect 4)

```bash
# Install locally or push to Prime Hub
cd environments/LoopedModelConstellationBench
uv pip install -e .
prime env push

# Dev / Sealed Confirm / LDT A/B / RL Procedural spamming
verifiers eval @ configs/eval_intellect4_dev.toml
verifiers eval @ configs/eval_intellect4_confirm.toml
verifiers eval @ configs/eval_intellect4_confirm_ldt.toml
verifiers eval @ configs/rl_intellect4_train.toml
```

> **Windows note:** Installed `verifiers.v1` imports Unix-only `fcntl` inside `limiters.py`. Run `prime env push` / `verifiers eval` from WSL2/Linux; pure-Python core tests pass natively on Windows.
