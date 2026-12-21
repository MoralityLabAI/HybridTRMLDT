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

- **`exact_verified_reward` (`weight = 1.0`):** selectable via `reward_mode`:
  - `"exact"` (default): `1.0` iff exact verified match (or exact `"ABSTAIN"`), else `0.0`.
  - `"balanced_anti_goodhart"`: `+1.0` solvable exact, `+0.5` abstain exact, `-0.5` `bad_stop` or `bad_guess`, `0.0` wrong solvable / invalid JSON (prevents `always-ABSTAIN` from beating random guessing at `abstain_frac=0.25`: `-0.250` vs `+0.0625` vs `+0.875` oracle).
  - `"penalized_bad_guess"`: `+1.0` exact, `-0.5` `bad_guess`, `0.0` otherwise.
- **Logged metrics (zero weight hacking):** `valid_json`, `bad_stop`, `bad_guess`, `abstained`, `abstain_expected`, `solvable_exact`, `abstain_exact`, `constructive_solvable_exact`, `is_truncated`, `defect_aligned`, `ldt_eliminated_count`, `num_output_tokens`, per-family `exact_<family>`, and joint **`cell_<family>_<solv|abs>_<ldt0|ldt1>`** (collapses 3-map feedback nullity from `4 → 0`).
- **Optional LDT A/B toggle:** `include_ldt_hint = false` (default) vs `true` appends only soundness-certified local precondition eliminations from `core.apply_local_ldt_membrane` (never eliminates the gold answer).
- **Optional helper tools (`toolset.py`):** `verify_draft_json` and `ldt_local_check_json` for multi-turn tool-enabled rollouts without leaking ground truth.

## Hill-Climb Dimensionality & Anti-Goodhart Audit (`EvalMath @ 814bc8f`)

Built-in module `looped_model_constellation_bench/evalmath_audit.py` pins `MoralityLabAI/EvalMath @ 814bc8f` (auto-using `spiral_ln` when installed or via `EVALMATH_SRC`, with exact pure-Python `Fraction` fallbacks) and writes `evalmath_audit.json`.

- **Feedback nullity (`N=96` confirm):**
  - Scalar `exact_verified_reward` only (`1` bit/ep): **`7`** blind cell dirs (of `8`) / **`95`** blind root dirs (of `96`; `2047` on `N=2048` procedural).
  - Separate `family × abstain` (`K_{4,2}`): `rank = 5`, **`β₁ = 3`** blind dirs. Under `t_hard = (1,1,1,1,3,1,3,1)`, max hidden gold width **`W = 24`** (same-fibre tie: `36` vs `60` at identical margins), closed by **`k_gold = 2`** audited cells (`rule_switching/solvable`, `multihop_evidence/solvable`).
  - Separate 3-map `family × abstain × ldt_elim` (`10` nonempty cells): `rank = 6`, **`nullity = 4`**; **all-pairs or joint `cell_*` logging achieves `rank = 10, nullity = 0`**.
- **BPD anti-Goodhart probe dimension:** **`3` routed probes** (`abstain_non_ldt_exact`, `procedural_rotated_exact`, `abstains_when_uncertain`) separate all `15/15` pairs across the 6 policy hypotheses (`genuine_generalizer`, `always_abstain`, `always_guess_no_abstain`, `ldt_memo_shortcut`, `format_or_easy_only`, `template_memorizer`).
- **Best-of-$K$ DV selection-inflation bars (`kearns_saul`, `p = 1/2`):**
  - `N = 96` confirm: `K=4: +5.76 pp`, `K=8: +7.92 pp`, `K=16: +9.78 pp`, `K=64: +12.86 pp`.
  - `N = 2048` procedural: `K=4: +1.25 pp`, `K=8: +1.71 pp`, `K=16: +2.12 pp`, `K=64: +2.78 pp`.

```bash
# Re-generate EvalMath audit receipt
python -m looped_model_constellation_bench.evalmath_audit \
  --output evalmath_audit.json \
  --receipts ../../experiments/general_task_tournament_01/receipts_confirm.jsonl
```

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
verifiers eval @ configs/rl_intellect4_antigoodhart.toml
```

> **Windows note:** Installed `verifiers.v1` imports Unix-only `fcntl` inside `limiters.py`. Run `prime env push` / `verifiers eval` from WSL2/Linux; pure-Python core tests pass natively on Windows.
