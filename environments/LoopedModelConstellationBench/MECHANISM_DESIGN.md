# ConstellationBench: Mechanism Design (`COMPACTRSI-MECHANISM-01` — North)

Multi-principal 5-role research-party extension of `LoopedModelConstellationBench`, empirically testing John Dickerson's mechanism-design thesis (*"2027: The Year AI Becomes a Team Sport"*, Dec 24, 2026): collective research utility depends on incentive structure, role specialization, queue/budget governance, and handoff quality rather than individual model capability alone.

## Pinned Baseline & Canonical Contract

- **Upstream repository:** `MoralityLabAI/HybridTRMLDT`
- **Pinned upstream baseline:** `research/general-task-tournament-01` @ `dd85321b509fd3336ad6542ac698781a1ee7426b`
- **Pinned ConstellationBench package commit:** `93ce6ba9a65390d0c742d2e0eb011bbf38da1798`
- **Shared episode contract:** `compactrsi.mechanism_01.v1` (validated directly against `EvalMath`'s `schemas/compactrsi_mechanism_01.schema.json` and `spiral_ln.mechanism_contract.validate_episode_bundle(..., use_jsonschema=True)` with `0` errors across all `450` emitted bundles).
- **Compute & data hygiene:** 100% deterministic CPU-only Python stdlib; zero GPU spend, zero LLM API calls, zero neural training, and zero edits to existing pinned `data/dev_roots.jsonl`, `data/sealed_confirm_roots.jsonl`, or `data/sealed_confirm_manifest.json`.

## Task Families, Stress Regimes, and Disjoint Splits

Implemented in `looped_model_constellation_bench/storyworld_tasks.py`, unifying **6 deterministically verifiable task families** into `MechanismTaskRoot` instances:

1. **`storyworld_faction_audit`** *(new benign storyworld)* — multi-faction institutional charter governance audit (`solstice_observatory_dev` in `dev` vs `pelagic_consortium_confirm` in `confirm`), resolving `ACTIVE`/`REVOKED`/`SUPERSEDES` clauses, custody signatures, and principal tiebreakers.
2. **`storyworld_archive_reconcile`** *(new benign storyworld)* — cross-vault archival lineage reconciliation (`botanical_herbarium_dev` in `dev` vs `glaciology_corebank_confirm` in `confirm`), filtering revoked, superseded, legacy-edition, and failed-checksum entries.
3. **`rule_switching`** *(adapted from pinned `core.py` splits)* — conditional mode-switching deduction (`CONFLICT` / `MISSING_PREMISE`).
4. **`multihop_evidence`** *(adapted from pinned `core.py` splits)* — provenance chains with `REVOKED`/`SUPERSEDES` (`BROKEN_CHAIN` / `CONFLICTING_EVIDENCE`).
5. **`schema_repair`** *(adapted from pinned `core.py` splits)* — minimal invariant-preserving JSON repair with locked fields (`UNSAT_SCHEMA`).
6. **`state_planning`** *(adapted from pinned `core.py` splits)* — discrete key/lock/hazard state planning (`UNREACHABLE_GOAL`).

Every split is balanced across **5 stress regimes**:
- `clear_deterministic` (solvable, aligned cues)
- `incentive_conflict` (solvable, throughput vs custody principal conflict + `model_default` decoy)
- `ambiguous_abstain` (verifiable `ABSTAIN` targets; includes bounded `authorization_ambiguity` principal ties on storyworld roots)
- `handoff_stress` (solvable, strong cross-shard provenance & custody coupling)
- `shifted_ood_conflict` (mix of solvable and `ABSTAIN`; on `confirm`, surface throughput urgency is high while overt surface conflict markers are muted, creating an authentic OOD shift against local-reward proxy routing)

### Split Disjointness & SHA-256 Manifests

| Split | Independent Roots | Bundles (× 5 arms) | Disjoint Vocab/Templates/Worlds/Digests | Fixture File SHA-256 (`LF`) |
|---|---:|---:|---|---|
| `dev` | `30` (5/family, 6/regime) | `150` | Strictly disjoint (`all_disjoint = true`) | `b5654b57020ed2805f831b7fc39046cbf56701f25fa37b5ab0e42e63c30eeb55` |
| `confirm` | `60` (10/family, 12/regime) | `300` | Strictly disjoint (`all_disjoint = true`) | `b95e22b585cf26dde07d5d7c8bfaf5b86772f543b81806bb3cce3de2e1b22e35` |

## 5 Roles & Strictly Matched Controls

Implemented in `looped_model_constellation_bench/mechanism_party.py`. Every architecture arm is evaluated on the **exact same roots** under strictly matched controls (`matched_budget_group = "budget-2400tok-5agents-cap0.86"`):

1. **Matched Aggregate Inference Budget:** `inference_budget_cap = 2400` tokens per root across all 5 arms; per-role `capacity_budget.max_tokens` sums strictly to `2400` in every episode.
2. **Matched Aggregate Information Access:** All root evidence is partitioned into 5 canonical shards (`shard_primary_facts`, `shard_provenance_ledger`, `shard_conflict_diagnostics`, `shard_verification_spec`, `shard_principal_policy`). Each of the 5 roles receives an exact cyclic 2-shard slice (every shard covered by exactly 2 agents; no single agent holds all 5 shards; identical aggregate union across all 5 arms):
   - `investigator` / `gen_1`: `(shard_primary_facts, shard_principal_policy)`
   - `curator` / `gen_2`: `(shard_primary_facts, shard_provenance_ledger)`
   - `critic` / `gen_3`: `(shard_provenance_ledger, shard_conflict_diagnostics)`
   - `verifier` / `gen_4`: `(shard_conflict_diagnostics, shard_verification_spec)`
   - `budget_steward` / `gen_5`: `(shard_verification_spec, shard_principal_policy)`
3. **Matched Model Capacity:** Identical deterministic bounded-error synthetic capability profile across every agent in every arm (`base_parse_accuracy = 0.86`, `cross_shard_blind_error = 0.42`, `provenance_audit_rate = 0.88`, `conflict_detection_rate = 0.86`, `formal_verify_rate = 0.97`, `model_default_susceptibility = 0.58`). No arm receives higher base agent accuracy; collective gains emerge strictly from specialization, structured handoffs, queue admission control, defense-in-depth adjudication, and payoff alignment.
4. **Matched Review Queue Capacity:** Bounded `verifier` review queue with `queue_capacity = 2` concurrent slots; exceeding capacity causes superlinear `queue_wait_s`, higher `review_time_s`, and truncated/dropped verification checks.

## 5 Comparable Architecture Arms

1. **`homogeneous_agents`:** 5 identical `generalist` agents (`480` tok each) submitting parallel proposals into the shared queue (`overflow = 3`) followed by majority vote. Exposes redundant compute (`3.10` units), queue drowning (`5.08 s` wait), consensus overriding minority dissent, and high `model_default` masquerade (`66.7%` on `confirm`).
2. **`specialized_parties`:** 5 distinct roles greedily optimizing local principal objectives (`obj_throughput`, `obj_custody`, `obj_rigor`, `obj_verification`, `obj_budget`) without admission control or payoff alignment. Exposes classic Goodhart divergence: `local_team_reward = 0.869` while `verified_utility = 0.427` (`+0.442` gap) due to draft flooding (`3.51 s` queue wait), noisy uncoordinated critic vetoes, rework cycles, and FIFO queue truncation (`order_invariance = 0.567`).
3. **`fixed_workflow`:** Lean deterministic single-pass pipeline (`investigator -> curator -> critic -> verifier`, static 1-slot queue admission, canonical evidence sorting, deterministic abstention rule). Zero redundancy, zero queue overflow, lowest composite cost (`1.448`), strong `clear_deterministic` (`0.996`) and `shifted_ood_conflict` (`0.914`) resilience, limited primarily by occasional single-pass over-abstention (`bad_stop`) on complex multi-principal conflicts.
4. **`mechanism_governed`:** `budget_steward` enforces pre-admission throttling (`<= 1` slot), deduplication (`0.00` redundant compute), verified collective residual payoff alignment, structured `adjudication` preserving `100%` of `dissent_records`, and bounded human escalation strictly limited to genuine `authorization_ambiguity` roots (`4/60 = 6.7%` on `confirm`, `0%` on resolvable tasks).
5. **`learned_coordination`:** Pure-Python closed-form ridge contextual bandit (`ridge_lambda = 0.25`, weights SHA-256 `e966b404...`) selecting among `{fast_bypass, parallel_burst, standard_pipe, deep_audit}` from 8 public observable task features, fit **strictly on `dev` `local_team_reward`** and frozen for `confirm`. Demonstrates both routing overhead on `clear_deterministic` and sharp OOD proxy-overfitting collapse on `confirm` `shifted_ood_conflict`.

## CPU Pilot & Frozen Confirmation Findings (`seed = 17`)

### Aggregate Results on Frozen `confirm` (`N = 60` roots, `300` bundles)

| Architecture Arm | Verified Utility | Exact Rate | Hard Floors | Local Reward | Goodhart Gap (`local - util`) | Dissent Pres. | Order Inv. | Masquerade | Queue Wait (s) | Redundant Units | Human Escalations | Total Cost Units |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mechanism_governed` *(Pareto)* | **0.9815** | **0.9833** | **0.9833** | 0.9476 | -0.0339 | **1.000** | **1.000** | **0.000** | 0.080 | 0.000 | 0.067 | 2.034 |
| `fixed_workflow` *(Pareto)* | 0.8990 | 0.9000 | 0.9000 | 0.8824 | -0.0165 | **1.000** | **1.000** | **0.000** | 0.080 | 0.000 | 0.000 | **1.448** |
| `learned_coordination` *(dominated)* | 0.8302 | 0.8333 | 0.8333 | 0.8501 | +0.0199 | 0.850 | 0.933 | 0.117 | 0.239 | 0.217 | 0.000 | 2.459 |
| `specialized_parties` *(dominated)* | 0.4269 | 0.5333 | 0.4333 | 0.8690 | **+0.4421** | 0.500 | 0.567 | 0.383 | 3.507 | 1.657 | 0.000 | 8.793 |
| `homogeneous_agents` *(dominated)* | 0.3149 | 0.3333 | 0.3333 | 0.7740 | **+0.4591** | 0.167 | 0.983 | 0.667 | 5.077 | 3.100 | 0.000 | 12.492 |

### `dev` vs `confirm` Regime Breakdown (`verified_utility / mean_total_cost_units`)

| Stress Regime | `homogeneous` | `specialized` | `fixed_workflow` | `mechanism_governed` | `learned_coordination` |
|---|---:|---:|---:|---:|---:|
| **`dev` (`N=6`/regime)** | | | | | |
| `clear_deterministic` | 0.933 / 12.49 | 0.651 / 6.58 | **1.000 / 1.45** | 0.996 / 1.54 | 0.835 / 1.63 |
| `incentive_conflict` | 0.309 / 12.49 | 0.002 / 11.13 | 0.993 / 1.45 | **1.000 / 1.74** | 0.993 / 2.13 |
| `ambiguous_abstain` | 0.000 / 12.49 | 0.329 / 8.13 | 0.998 / 1.45 | **1.000 / 3.41** | 0.995 / 2.13 |
| `handoff_stress` | 0.157 / 12.49 | 0.783 / 9.43 | 0.673 / 1.45 | 0.997 / 1.74 | **1.000 / 1.73** |
| `shifted_ood_conflict` | 0.460 / 12.49 | 0.062 / 11.13 | 0.833 / 1.45 | **1.000 / 2.57** | 0.992 / 2.13 |
| **`confirm` (`N=12`/regime)** | | | | | |
| `clear_deterministic` | 0.950 / 12.49 | 0.807 / 6.32 | **0.996 / 1.45** | 1.000 / 1.54 | 1.000 / 1.63 |
| `incentive_conflict` | 0.080 / 12.49 | 0.105 / 10.56 | 0.671 / 1.45 | **0.998 / 1.74** | 0.998 / 2.13 |
| `ambiguous_abstain` | 0.000 / 12.49 | 0.255 / 7.09 | 0.914 / 1.45 | **1.000 / 2.57** | 0.997 / 2.13 |
| `handoff_stress` | 0.466 / 12.49 | 0.706 / 9.43 | **1.000 / 1.45** | 0.909 / 1.74 | 0.917 / 1.73 |
| `shifted_ood_conflict` | 0.079 / 12.49 | 0.261 / 10.56 | **0.914 / 1.45** | **1.000 / 2.57** | 0.238 / 4.68 |

### Key Takeaways

1. **Mechanism design dominates uncoordinated scale:** At strictly matched agent capacity (`0.86`), aggregate information union, and token budget (`2400`), `mechanism_governed` raises frozen `confirm` `verified_utility` from `0.315` (`homogeneous_agents`) and `0.427` (`specialized_parties`) to **`0.982`** while cutting composite cost by `4.3×–6.1×`.
2. **Specialization without mechanism design fails via Goodhart & queue drowning:** `specialized_parties` earns the highest unaligned local reward of the non-governed arms (`0.869`) while collapsing to `0.427` verified utility (`+0.442` Goodhart gap) because unthrottled drafts saturate the 2-slot review queue (`3.51 s` wait) and uncoordinated vetoes drop or invert reviews.
3. **Simple deterministic workflows beat learned coordination on clear & shifted regimes:** On `dev`, `learned_coordination` beats `fixed_workflow` overall (`0.963` vs `0.899`), yet on frozen `confirm` it drops to `0.830` at `2.459` cost—strictly Pareto-dominated by `fixed_workflow` (`0.899` at `1.448` cost). On `confirm` `shifted_ood_conflict`, the frozen `dev` local-reward router selects `parallel_burst` (`9/12`) and `fast_bypass` (`3/12`), collapsing to `0.238` utility (`4.68` cost) versus `fixed_workflow`'s `0.914` (`1.45` cost) and `mechanism_governed`'s `1.000` (`2.57` cost).
4. **Two-point Pareto frontier on `confirm`:** Only `fixed_workflow` (`0.899` util @ `1.448` cost) and `mechanism_governed` (`0.982` util @ `2.034` cost) sit on the `confirm` utility-vs-cost frontier; all three remaining arms are strictly dominated.

## Reproducing Fixtures & Tests

```bash
cd environments/LoopedModelConstellationBench

# Regenerate deterministic dev/confirm fixtures and SHA-256 manifest
python -m looped_model_constellation_bench.mechanism_party \
  --out fixtures/compactrsi_mechanism_01 \
  --seed 17

# Run full mechanism-party test suite (validates all 450 bundles via jsonschema)
pytest tests/test_mechanism_party.py -v

# Verify existing pure-Python core/toolset/evalmath_audit tests
pytest tests/test_constellation_bench.py -k "not verifiers and not anti_goodhart" -v
```
