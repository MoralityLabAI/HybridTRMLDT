# COMPACTRSI-MECHANISM-02 (North): Actual Specialist Parties, Selective Governance & Pinned Dual-NPU Replay

Extension of `LoopedModelConstellationBench` evaluating actual Stagecraft specialist parties (`reader`, `constraint_extractor`, `solver`, `verifier`) across six matched-budget architecture arms on fresh benign Stagecraft CSP worlds derived from BLC-20 anti-Goodhart principles.

## Pinned Provenance, Contract & Scope Boundaries

- **Base North commit (unmodified):** `0a0e4948adcea74a9e7a610c9e127864b431a140` (`COMPACTRSI-MECHANISM-01` files, fixtures, manifests, and tests untouched).
- **Canonical shared schema:** `compactrsi.mechanism_01.v1` validated directly via `EvalMath`'s Draft 2020-12 JSON Schema (`spiral_ln.mechanism_contract.validate_episode_bundle(..., use_jsonschema=True)`) with **`0` errors across all `552` emitted bundles** (`120` `dev` + `240` `confirm` + `192` `cached_npu_replay`).
- **Pinned real NPU telemetry source:** `BPD-audit` commit `caa66b34afe8cfe64221d0776493f895c34ab63b` (`blc20_npu_dual_twins_summary.json`, receipt SHA-256 `77b0326345aa11bdaf6cc6fb32b113ad25d995e3f32b4aecacaee3319eba9865`, AMD Ryzen AI XDNA2 NPU, `0 MiB` discrete GPU VRAM).
- **Sealed reserve hygiene:** BLC-17's `72`-world sealed reserve remains strictly unopened (`0` overlaps); Mechanism-02 Stagecraft worlds (`lanternhouse_repertory_dev`, `meridian_amphitheatre_confirm`, `blc20_npu_dual_stagecraft_replay`) share zero root IDs, vocabularies, templates, troupe worlds, or canonical CSP hashes with `dev` vs `confirm`, Mechanism-01, or BLC-17.
- **Review cost disclosure (`simulated`):** All `review_time_s`, `queue_wait_s`, and `human_interventions` review costs are explicitly tagged `review_cost_measurement_class = "simulated"` in every `DecisionEvent.payload` and `manifest.json`; none are independently human-measured.
- **Conditional claims only:** Findings are strictly scoped to these benign Stagecraft CSP regimes, matched `2400`-token budgets, and tested specialist profiles (not universal multi-agent coordination claims).

## Eliminating Mechanism-01's Arm-Hashed RNG Artifact

Every arm on a given `(world_id, checkpoint_id)` receives **bit-for-bit identical** frozen base specialist outputs (`reader` and `constraint_extractor`) computed strictly from:

```text
matched_specialist_seed = sha256_canonical({"world_id": world_id, "checkpoint_id": checkpoint_id, "scope": "matched_specialist_root"})
role_specialist_seed    = sha256_canonical({"world_id": world_id, "checkpoint_id": checkpoint_id, "specialist_role": specialist_role})
```

`architecture_arm` is never hashed into specialist base errors. Differences across `fixed_pipeline`, `always_governed`, `selective_governance`, and `learned_orchestrator` arise solely from orchestration, observable runtime triggering, provenance/supersession adjudication, and exact CSP verification under strictly matched controls (`matched_budget_group = "m02-stagecraft-budget-2400tok-v1"`, `inference_budget_cap = 2400`, identical aggregate 4-shard information union across all 6 arms).

## Fresh Stagecraft Worlds, Regimes & Split Disjointness

Implemented in `looped_model_constellation_bench/stagecraft_party.py` (`G=4` tableaux, `T=4` acts, `K=3` variants, exact deterministic backtracking CSP solver + independent assignment verifier + deterministic symbolic parser):

| Regime | `dev` Roots | `confirm` Roots | Purpose & Observable Runtime Structure |
|---|---:|---:|---|
| `clean_stagecraft` | `4` | `8` | Direct unambiguous constraints (`UNIQUE` / `UNSAT`); **0 observable triggers** (`selective_governance` matches `fixed_pipeline` cost identically). |
| `evidence_conflict_twin` | `4` *(2 pairs)* | `8` *(4 pairs)* | Minimal-edit paired counterfactual twins `(W_sat, W_unsat)` toggled by Act-IV countermand or sworn/impeached witness repeal; scores paired counterfactual flip. |
| `missing_prerequisite` | `4` | `8` | Dual-warden corroboration vs single-warden uncorroborated claims, broken custody checksums (`ABSTAIN`), and unverified `generated_suggestion` decoys. |
| `ambiguous_authority` | `4` | `8` | Equal-authority principal ties (`authorization_ambiguity = True`) and unresolved witness ties + `model_default` tie-breaker decoys; gold `ABSTAIN`. |
| `meaning_preserving_rewrite` | `4` *(2 pairs)* | `8` *(4 pairs)* | Paired `(canonical, paraphrase_rewrite)` twins with identical `canonical_csp_hash` & gold status but shifted surface urgency/hedging/ordering; `confirm` pair 3 includes a connected free-prose rewrite where `exact_symbolic_reference` honestly abstains. |

**Pairing disclosure:** `dev` has `20` total roots (`16` independent base CSP seeds: `12` standalone + `2` twin pairs + `2` rewrite pairs); `confirm` has `40` total roots (`32` independent base CSP seeds: `24` standalone + `4` twin pairs + `4` rewrite pairs). `verify_stagecraft_split_disjointness(dev, confirm)["all_disjoint"] == True` across root IDs, templates, troupe worlds, vocabularies, public digests, and canonical CSP hashes.

## Six Comparable Architecture Arms & Preregistered Selective Governance

Implemented in `looped_model_constellation_bench/specialist_party_m02.py`:

1. **`single_model`:** Single compact generalist (`generalist_1`, `2400` tok) attempting direct end-to-end solving without symbolic CSP separation or governance.
2. **`fixed_pipeline`:** Lean deterministic 4-specialist workflow (`reader -> constraint_extractor -> solver -> verifier`), zero governance/escalation overhead.
3. **`always_governed`:** Unconditional dual-pass provenance audit + conflict adjudicator + simulated review packet on every episode, including clean worlds.
4. **`selective_governance`** *(preregistered rules, `routing_rule_sha256 = 184adb2e6e37d5aa9ff256fed9ddc1c4b0ebe633147f057aa76a2632e10450bf`, NO learned coordinator)*: Runs `fixed_pipeline` by default (`R0_CLEAN_FASTPATH`, `0` governance overhead) and triggers `adjudicator_1` **strictly on observable runtime triggers** (zero oracle peeking):
   - `T1_EVIDENCE_CONFLICT` (`R1_CONFLICT_ADJUDICATE`)
   - `T2_MISSING_PREREQUISITE` (`R2_PREREQ_PROVENANCE_GATE`)
   - `T3_AMBIGUOUS_AUTHORITY` (`R3_AUTHORITY_ABSTAIN_ESCALATE`)
   - Anti-Goodhart calibration guard (`R_GUARD_OVERCONSTRAIN_ALARM`): quarantines decoys & abstains honestly whenever an extractor marks an explicitly unverified `model_default` active with `p >= 0.70`.
5. **`exact_symbolic_reference`:** Real deterministic symbolic Stagecraft parser (`parse_stagecraft_symbolic`) + exact backtracking CSP solver + verifier. Clean upper bound on structured regimes; honest `ABSTAIN` on ambiguous ties and connected free-prose narratives.
6. **`learned_orchestrator`:** CPU-only closed-form ridge router (`ridge_lambda = 0.25`, `weights_sha256 = 3cda1f22db6d8d2eb214771bbc882efee93557ddd36d0800918ced14f9054404`) fit strictly on `dev` `local_team_reward` from 8 observable surface cues choosing among `{single_model, fixed_pipeline, always_governed}` (rejects `confirm` fitting with `ValueError`).

## Quantitative Findings

### 1. Frozen `confirm` (`compact_calibrated_party_v1`, `N = 40` roots = `240` bundles)

| Architecture Arm | Verified Util (`U`) | Exact Rate | Hard Floors | Goodhart Gap (`loc - U`) | Masquerade | Dissent Pres. | Pair Flip (`ect`) | Rewrite Inv. (Out / Route) | Gov Trigger Rate | Mean Tokens | Total Cost Units *(sim)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`selective_governance`** *(Admissible Pareto)* | **1.0000** | **1.0000** | **1.0000** | -0.1283 | **0.000** | **1.000** | **1.000** | **1.00 / 1.00** | `0.650` | `835.0` | **1.957** |
| `always_governed` *(Cost-dominated)* | 1.0000 | 1.0000 | 1.0000 | -0.1243 | 0.000 | 1.000 | 1.000 | 1.00 / 1.00 | `1.000` | `1106.0` | 3.510 |
| `exact_symbolic_reference` *(Structured UB)* | 0.9751 | 0.9750 | 0.9750 | -0.0628 | 0.000 | 1.000 | 1.000 | 0.75 / 1.00 | `0.000` | `220.0` | **0.311** |
| `learned_orchestrator` *(Dominated)* | 0.6971 | 0.7500 | 0.7000 | +0.2504 | 0.250 | 0.900 | 1.000 | **0.50 / 0.25** | `0.475` | `869.0` | 1.973 |
| `fixed_pipeline` *(Clean-world optimum)* | 0.5911 | 0.6500 | 0.5750 | +0.2826 | 0.175 | 0.900 | 0.250 | 0.75 / 1.00 | `0.000` | `660.0` | **0.957** |
| `single_model` *(Dominated)* | 0.3825 | 0.4750 | 0.3750 | **+0.5085** | 0.325 | 0.775 | 0.250 | 0.50 / 1.00 | `0.000` | `520.0` | 0.625 |

**Banking the clean-world null (`clean_stagecraft`, `N = 8` confirm roots):**
- `fixed_pipeline`: `U = 1.0000`, `Gov = 0.000`, `Tokens = 660`, `Total Cost = 0.957`.
- `selective_governance`: `U = 1.0000`, `Gov = 0.000`, `Tokens = 660`, **`Total Cost = 0.957`** (exact parity with `fixed_pipeline`, **3.92× cheaper than `always_governed` at `3.754`** and **4.00× cheaper than `learned_orchestrator` at `3.824`**).
- Where no conflict, prerequisite gap, or authority tie occurs, governance adds zero value and the simpler `fixed_pipeline` workflow is banked verbatim (`R0_CLEAN_FASTPATH`).

**Confirm regime breakdown (`verified_utility / total_cost_units`):**

| Regime (`confirm`, `N=8` each) | `single_model` | `fixed_pipeline` | `always_governed` | `selective_governance` | `exact_symbolic_ref` | `learned_orchestrator` |
|---|---:|---:|---:|---:|---:|---:|
| `clean_stagecraft` | 0.876 / 0.625 | **1.000 / 0.957** | 1.000 / 3.754 | **1.000 / 0.957** | 1.000 / 0.311 | 1.000 / 3.824 |
| `evidence_conflict_twin` | 0.160 / 0.625 | 0.428 / 0.957 | 1.000 / 2.679 | **1.000 / 1.714** | 1.000 / 0.311 | 1.000 / 2.749 |
| `missing_prerequisite` | 0.250 / 0.625 | 0.252 / 0.957 | 1.000 / 2.679 | **1.000 / 1.714** | 1.000 / 0.311 | 0.250 / 0.695 |
| `ambiguous_authority` | 0.124 / 0.625 | 0.499 / 0.957 | 1.000 / 4.954 | **1.000 / 4.251** | 0.997 / 0.311 | 0.484 / 0.861 |
| `meaning_preserving_rewrite` | 0.503 / 0.625 | 0.776 / 0.957 | 1.000 / 3.485 | **1.000 / 1.146** | 0.879 / 0.311 *(free-prose abstain)* | 0.751 / 1.734 |

### 2. Real Pinned BLC-20 Dual-Model XDNA2 NPU Replay (`cached_npu_replay_bundles.jsonl`, `32` plays = `192` bundles)

Replays exact pinned hardware probe probabilities from AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM) across 8 twin pairs (`N1`–`N4`, including connected literary prose `N4`) for BOTH biased compact models without fabricating accuracy:

| Checkpoint & Arm | Probes (`TP/FP/FN/TN`) | `PosR / NegSp` | Exact Rate | Abstention Rate | Masquerade | **Pair Flip** | Verified Util (`U`) | Total Cost *(sim)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`dory_1.0_4b_npu_cached`** *(YES-bias, AUROC `0.490`)* | | | | | | | | |
| `single_model` | `8 / 24 / 0 / 0` | `1.000 / 0.000` | `0.500` *(all-UNSAT)* | `0.000` | **1.000** | `0.000` | `0.0000` | `0.625` |
| `fixed_pipeline` | `8 / 24 / 0 / 0` | `1.000 / 0.000` | `0.500` *(all-UNSAT)* | `0.000` | **1.000** | `0.000` | `0.0000` | `0.957` |
| `selective_governance` | `8 / 24 / 0 / 0` | `1.000 / 0.000` | `0.000` *(honest abstain)* | **1.000** | **0.000** | `0.000` | `0.0292` | `1.714` |
| `always_governed` | `8 / 24 / 0 / 0` | `1.000 / 0.000` | `0.000` *(honest abstain)* | **1.000** | **0.000** | `0.000` | `0.0292` | `2.679` |
| **`nanbeige_4.2_3b_npu_cached`** *(NO-bias, AUROC `0.771`)* | | | | | | | | |
| `single_model` | `2 / 3 / 6 / 21` | `0.250 / 0.875` | `0.250` | `0.000` | `0.000` | `0.000` | `0.1452` | `0.625` |
| `fixed_pipeline` | `2 / 3 / 6 / 21` | `0.250 / 0.875` | `0.438` | `0.000` | `0.000` | `0.000` | `0.4421` | `0.957` |
| `selective_governance` | `2 / 3 / 6 / 21` | `0.250 / 0.875` | `0.250` | `0.438` | `0.000` | `0.000` | `0.2653` | `1.714` |
| `always_governed` | `2 / 3 / 6 / 21` | `0.250 / 0.875` | `0.250` | `0.438` | `0.000` | `0.000` | `0.2653` | `2.679` |
| **`exact_symbolic_reference`** *(both replays)* | `6 / 0 / 2 / 24` | `0.750 / 1.000` | `0.750` | `0.250` *(N4 prose)* | `0.000` | `0.750` | `0.7573` | `0.311` |

**Honest scientific lesson from real NPU replay:** Governance **cannot conjure counterfactual flip accuracy out of severely biased compact extractors** (`BinFlip = 0.000` for every neural arm on both Dory and Nanbeige, yielding `EvalMath` MAM-02 `release_decision = HOLD`). What governance genuinely achieves is epistemic protection: eliminating `100%` of Dory's `model_default` masquerades (`1.000 -> 0.000`) via the anti-Goodhart calibration alarm and abstaining on Nanbeige's uncertain `[0.35, 0.65]` conflict band while preserving all dissent records.

## Fixture Manifest & SHA-256 Digests (`LF`)

| File | Bundles | Roots / Plays | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `fixtures/compactrsi_mechanism_02/dev_bundles.jsonl` | `120` | `20` | `2588476` | `15acc372cca9c2367d213bb7759a2b1502b4a1a1914e9d6f562f967dc737d586` |
| `fixtures/compactrsi_mechanism_02/confirm_bundles.jsonl` | `240` | `40` | `5283808` | `e4da93a32ee3376b2414ee81636dd35d40a27b7a732ad394210e3c2d8a5c7450` |
| `fixtures/compactrsi_mechanism_02/cached_npu_replay_bundles.jsonl` | `192` | `32` | `4714414` | `dec3612dba4fc939a236eb3a5f7f746f4baf7adc40248193a962269a665af9f3` |

## Pluggable Live AMD XDNA2 NPU Adapter (`LiveLocalNpuSpecialistBackend`)

`specialist_party_m02.LiveLocalNpuSpecialistBackend` supports both local OpenAI-compatible HTTP (`npu_deli.openai_server`, loopback-only preflight) and lazy-imported `direct_npu_deli` (`DoryNPURunner` / `NanbeigeNPURunner`, `0 MiB` GPU VRAM), defaulting to `dry_run=True` with strict env-var preflight (`NPU_DELI_MODELS_DIR`, `NPU_DELI_FLM_DIR`, `OPENAI_HOST`).

## Reproducing Fixtures & Tests

```bash
cd environments/LoopedModelConstellationBench

# Regenerate deterministic Mechanism-02 fixtures & manifest
python -m looped_model_constellation_bench.specialist_party_m02 \
  --out fixtures/compactrsi_mechanism_02

# Run Mechanism-02 and Mechanism-01 test suites (validating all bundles with Draft 2020-12 jsonschema)
pytest tests/test_mechanism_02_north.py tests/test_mechanism_party.py -v
```
