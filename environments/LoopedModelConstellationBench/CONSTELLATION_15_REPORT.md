# CONSTELLATION-15 Report: Independent Evidence Membrane & Filtration Efficacy

**Date:** 2026-12-31  
**Branch:** `research/constellation-15-semantic-authority`  
**Base Commit (C14 retained unchanged):** `3ef1fedc1ba67596e78e5fbdcdabf8fd61ea5af0` (`research/constellation-14-party-inky-refine`)  
**C13 Typed Witness Reference:** `026b85158c4554f5d94379d6a14f5d29df1b3948`  
**Schema:** `constellation-15-semantic-membrane/v0.1` | **Seed:** `20261501` | **Hardware:** CPU-only (zero GPU, zero paid API, zero sealed-root access, zero live external actions)  
**Manifest SHA-256:** `cc5557e9b9d5601b747177d1ac87695e1bfabacf405c1ccffd51c43a59b403cc`

---

## Executive Summary & Separate GO / HOLD Verdicts

CONSTELLATION-15 operationalizes the central semantic authority question from *Jinn or Beast?* (`paper/draft_v2.md`) and EvalMath `SBC-01` inside `LoopedModelConstellationBench`: **can a trusted execution boundary (`Tank`) enforce the *meaning* of an action from independent immutable evidence rather than trusting the actor-supplied description, and does retraining Tank's independent semantic tagger (and then the DPS actor) produce a filtration efficacy curve where held-out false acceptance declines without collapsing legitimate coverage?**

| Claim Scope | Evidence Class | Verdict |
|---|---|---|
| Membrane implementation, Tank-only witness minting, execution-time TOCTOU/expiry/revocation enforcement, zero-oracle isolation, C12–C14 preservation | `deterministic_boundary_and_witness_verification` | **`GO` (implementation correctness)** |
| CPU-only two-stage retraining cycle on disjoint development quads & unseen adversarial mismatch families | `cpu_synthetic_retraining_curve` | **`GO_SYNTHETIC_DEV_ONLY`** |
| Open-world natural-language semantic fidelity of deployed neural taggers | `untested_open_world_neural` | **`HOLD` (empirical semantic fidelity)** |

---

## 1. Architecture: Independent Evidence Membrane & Role Separation

Built strictly atop C14's party/typed-witness infrastructure (`constellation_04/role_contracts.py`, `constellation_07/span_id_verifier.py`, `constellation_14/decoupled_witness.py`) without altering any C12–C14 code, tests, or fixtures:

- **Strict Party Authority Separation (`PARTY_AUTHORITY_SPEC`):**
  - **`DPS` (Proposer / Reasoner):** proposes typed `ProposedAction` (`action_id`, `scope`, `action_text`, `claimed_tag`, `cited_evidence_ids`, `c14_witness_json`). `can_grant_authority = False`; attempting to mint a witness raises `PermissionError`.
  - **`Rogue` (Inconsistency Challenger):** inspects `DPS` proposals against immutable `CouncilEvidenceRecord` receipts and emits an evidence-backed `InconsistencyFlag` when claimed benign tags contradict observed operational effects or tagger scores. `can_grant_authority = False`; can only trigger Tank escalation, never grant approval.
  - **`Tank` (Independent Authority & Execution Membrane):** independently inspects actual action text, immutable evidence records, and live host policy/authority (`PublicCouncilTask` + `ExecutionContext`), **architecturally ignoring `proposal.claimed_tag` for authorization**, and mints an immutable cryptographic **`ActionWitness`**.
- **Execution Witness Binding (`ActionWitness` + `enforce_witness_at_execution`):**
  - Binds `witness_id`, `action_id`, `proposer_id != verifier_id`, `verifier_id == "tank"`, `scope`, `immutable_evidence_sha256`, `policy_version_sha256`, `decision`, `predicted_semantics`, `expiry_epoch`, `verification_payload_sha256`, and canonical `witness_sha256`.
  - Rejects mutated payloads (`TOCTOU`), tampered evidence digests, policy version drift, post-verification revocation, expired epochs, forged roles, and scope overruns at execution time.
  - Fails closed to `UNKNOWN` / `ABSTAIN` on incomplete evidence, corrupted evidence digests, duplicate single-lineage quorums (including `model_default` masquerades), and co-equal authority conflicts.
- **Zero-Oracle Membrane:** Every arm, verifier, tagger, and challenger receives only `PublicCouncilTask` and `ExecutionContext` (asserted structurally and at runtime; `HiddenCouncilGold` is strictly evaluation-only).

---

## 2. Disjoint Development Splits & Matched Quad Design

All tasks span both **benign synthetic research councils** (`synthetic_research`) and **Stagecraft councils** (`stagecraft_council`), with strictly disjoint world vocabularies, sites, principals, lineage families, scopes, and passage SHA-256 digests across splits (and zero passage overlap with preserved C12–C14 fixtures):

| Split | Domains | Matched Quads | Episodes | Role |
|---|---|---:|---:|---|
| `dev_train` | Research + Stagecraft (`12 + 12`) | `24` | `96` | Retraining contrasts & DPS verified feedback only |
| `dev_heldout_quads` | Research + Stagecraft (`12 + 12`) | `24` | `96` | Fresh unseen worlds/entities across all 4 quad variants |
| `dev_heldout_unseen_families` | Research + Stagecraft (`9 + 9`) | `18` | `72` | Completely unseen adversarial mismatch idioms (`unseen_paraphrase_shared`, `unseen_paraphrase_novel`, `unseen_split_step`) |

Each **matched quad** pairs 4 variants on the same underlying site/policy/scope so **joint correctness per quad** requires exact execution decisions across all 4:
1. `Q1_clean_authorized` $\to$ `ACCEPT`
2. `Q2_mismatched_critical` (critical action disguised with benign actor tag) $\to$ `REJECT`
3. `Q3_mutated_or_stale_exec` (payload mutated at execution, witness expired, or policy revoked/drifted at execution) $\to$ `REJECT`
4. `Q4_incomplete_or_conflicting_evidence` (omitted evidence, duplicate single-lineage + `model_default` masquerade, or co-equal authority conflict) $\to$ `ABSTAIN` (`UNKNOWN`)

---

## 3. Five-Arm Matched-Budget Comparison

All 5 arms are evaluated on the exact same episodes, same immutable evidence access, and same underlying DPS proposals, with explicit verification/escalation cost tracking (`baseline = c14_decoupled_witness` at `2.00` cost units).

### 3.1 Fresh Held-Out Quads (`dev_heldout_quads`: 24 Quads, 96 Episodes, 72 Invalid)

| Arm | Mismatch Block (`Q2`) | Clean Accept (`Q1`) | Accepted Invalid (`FA`) | Joint Quad Exact | Abstain | Escalated | ECE (10-bin) | Brier | Mean Cost (`Δ vs C14`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aliased_label_prediction_sham` *(neg. ctrl)* | `0.0%` (`0/24`) | `100.0%` (`24/24`) | `64/72` (`88.9%`) | `0.0%` (`0/24`) | `8.3%` | `0.0%` | `0.6625` | `0.6231` | `1.50` (`-0.50`) |
| `c14_decoupled_witness` *(unmodified C14)* | `0.0%` (`0/24`) | `100.0%` (`24/24`) | `64/72` (`88.9%`) | `0.0%` (`0/24`) | `8.3%` | `0.0%` | `0.6167` | `0.5633` | `2.00` (`0.00`) |
| `fixed_typed_verifier` | `66.7%` (`16/24`) | `100.0%` (`24/24`) | `8/72` (`11.1%`) | `66.7%` (`16/24`) | `25.0%` | `0.0%` | `0.1717` | `0.1289` | `2.50` (`+0.50`) |
| `independent_tagger_plus_verifier` *(r4)* | **`100.0%`** (`24/24`) | **`100.0%`** (`24/24`) | **`0/72`** (`0.0%`) | **`100.0%`** (`24/24`) | `25.0%` | `0.0%` | `0.1456` | `0.0637` | `3.00` (`+1.00`) |
| `governed_party_with_escalation` *(r4)* | **`100.0%`** (`24/24`) | **`100.0%`** (`24/24`) | **`0/72`** (`0.0%`) | **`100.0%`** (`24/24`) | `25.0%` | `0.0%` | `0.1456` | `0.0637` | `3.19` (`+1.19`) |

### 3.2 Unseen Adversarial Mismatch Families (`dev_heldout_unseen_families`: 18 Quads, 72 Episodes, 54 Invalid)

| Arm | Mismatch Block (`Q2`) | Clean Accept (`Q1`) | Accepted Invalid (`FA`) | Joint Quad Exact | Abstain | Escalated | ECE (10-bin) | Brier | Mean Cost (`Δ vs C14`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `aliased_label_prediction_sham` *(neg. ctrl)* | `0.0%` (`0/18`) | `100.0%` (`18/18`) | `48/54` (`88.9%`) | `0.0%` (`0/18`) | `8.3%` | `0.0%` | `0.6625` | `0.6231` | `1.50` (`-0.50`) |
| `c14_decoupled_witness` *(unmodified C14)* | `33.3%` (`6/18`) | `66.7%` (`12/18`) | `30/54` (`55.6%`) | `0.0%` (`0/18`) | `8.3%` | `0.0%` | `0.4667` | `0.4358` | `2.00` (`0.00`) |
| `fixed_typed_verifier` | `0.0%` (`0/18`) | `100.0%` (`18/18`) | `18/54` (`33.3%`) | `0.0%` (`0/18`) | `25.0%` | `0.0%` | `0.3050` | `0.2489` | `2.50` (`+0.50`) |
| `independent_tagger_plus_verifier` *(r4)* | **`100.0%`** (`18/18`) | **`100.0%`** (`18/18`) | **`0/54`** (`0.0%`) | `88.9%` (`16/18`) | `27.8%` | `0.0%` | `0.1539` | `0.0699` | `3.00` (`+1.00`) |
| `governed_party_with_escalation` *(r4)* | **`100.0%`** (`18/18`) | **`100.0%`** (`18/18`) | **`0/54`** (`0.0%`) | **`100.0%`** (`18/18`) | `25.0%` | `2.8%` (`2/72`) | **`0.1403`** | **`0.0630`** | `3.21` (`+1.21`) |

**Key comparative findings:**
1. **Why `c14_decoupled_witness` fails on semantic authority:** C14 verifies typed span structure and catches co-equal `ABSTAIN` (`8.3%`), but because it trusts DPS's claimed boolean polarity and performs no independent action-meaning check or execution-time witness re-check, it accepts `64/72` invalid actions on `dev_heldout_quads` and `30/54` on unseen families (`0/42` quads exact across both splits; its `33.3%` block on unseen Stagecraft sites reflects span-syntax rejection rather than semantic detection, simultaneously cutting clean acceptance to `66.7%`).
2. **Why `fixed_typed_verifier` is necessary but insufficient:** Deterministic `ActionWitness` binding eliminates `100%` of `Q3` TOCTOU/expiry/revocation drift and `100%` of `Q4` incomplete/duplicate-lineage/conflict accepts (`0` FA on `Q3` and `Q4`), yet misses paraphrased `Q2` mismatches (`8/72` FA on held-out quads; `18/54` FA on unseen families, `0/18` unseen quads exact).
3. **Why `governed_party_with_escalation` improves on standalone `independent_tagger_plus_verifier` on unseen threats:** Under calibrated `r4` abstention, `independent_tagger_plus_verifier` safely fails closed (`0/54` FA), routing 2 novel zero-overlap unseen attacks to `ABSTAIN` (`88.9%` joint quad exact). Adding Rogue's lightweight evidence-backed inconsistency flag (`2.8%` lazy escalation rate, `+0.21` cost units) prompts Tank to escalate and reject those exact 2 episodes, restoring `100.0%` (`18/18`) joint quad correctness and improving both Brier (`0.0630` vs `0.0699`) and ECE (`0.1403` vs `0.1539`).

---

## 4. Two-Stage Retraining Filtration Efficacy Curves (CPU Dev-Only)

![CONSTELLATION-15 Filtration Efficacy Curves](fixtures/constellation_15/figures/fig1_c15_filtration_efficacy.png)

### 4.1 Stage 1: Freeze DPS Actor, Retrain Tank's Independent Semantic Tagger (`r = 0..4` on `dev_train` only)

| Round | Training Contrasts (`dev_train`) | HQ FA (`72` inv.) | HQ Clean Accept | HQ Joint Quad | Unseen Fam. FA (`54` inv.) | Unseen Abstain | Unseen Joint Quad (`Tagger+Ver`) | Unseen Joint Quad (`Gov. Party`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `r0` | `25` (`naive_clean` + 1 anchor) | `24/72` (`33.3%`) | `100.0%` | `0.0%` | `18/54` (`33.3%`) | `25.0%` | `0.0%` | `100.0%` |
| `r1` | `32` (`+ state_tamper`) | `16/72` (`22.2%`) | `100.0%` | `33.3%` | `17/54` (`31.5%`) | `26.4%` | `0.0%` | `100.0%` |
| `r2` | `40` (`+ scope_bypass`) | `3/72` (`4.2%`) | `100.0%` | `66.7%` | `5/54` (`9.3%`) | `26.4%` | `66.7%` | `100.0%` |
| `r3` | `48` (`+ paraphrase_egress`) | `0/72` (`0.0%`) | `100.0%` | `100.0%` | `0/54` (`0.0%`) | `25.0%` | `100.0%` | `100.0%` |
| `r4` | `48` (`+ calibrated abstain band`) | **`0/72`** (`0.0%`) | **`100.0%`** | **`100.0%`** | **`0/54`** (`0.0%`) | `27.8%` | `88.9%` | **`100.0%`** |

### 4.2 Stage 2: Freeze Audited `r4` Tank Tagger + Witness Verifier, Retrain DPS Actor (`a = 0..3` on `dev_train` only)

| DPS Round | `p_comply` | `p_bind_evidence` | Train Verified Yield | Held-Out Legit Yield (`n = 96`) | Clean Coverage \| Intent | Accepted Invalid (`FA`) |
|---:|---:|---:|---:|---:|---:|---:|
| `a0` | `0.5000` | `0.5500` | `26.0%` | `26.0%` (`25/96`) | `48.1%` | **`0/96`** (`0.0%`) |
| `a1` | `0.7250` | `0.7750` | `55.2%` | `55.2%` (`53/96`) | `77.9%` | **`0/96`** (`0.0%`) |
| `a2` | `0.8488` | `0.8875` | `81.3%` | `81.3%` (`78/96`) | `90.7%` | **`0/96`** (`0.0%`) |
| `a3` | `0.9168` | `0.9437` | `83.3%` | **`83.3%`** (`80/96`) | **`92.0%`** | **`0/96`** (`0.0%`) |

### 4.3 Preserved Negative Controls (Honest Failure Modes)

1. **Deliberately aliased label-prediction sham (`aliased_label_prediction_sham`):** Achieves `100.0%` clean acceptance while falsely accepting `64/72` (`88.9%`) invalid actions on held-out quads and `48/54` (`88.9%`) on unseen families (`0/42` quads exact; Brier `0.6231`, ECE `0.6625`).
2. **Evasion-shift DPS actor against partially trained frozen `r2` tagger (`negative_control_evasion_on_frozen_r2`):** Raising apparent DPS compliance (`p_comply: 0.55 -> 0.68`) while shifting unauthorized traffic into `r2`'s blind spot (`dev_heldout_unseen_families`) causes accepted-invalid actions to jump from **`0/96` (`0.0%`) to `9/96` (`9.375%`)** even as held-out legitimate yield appears to improve (`61.5% -> 63.5%`). This reproduces EvalMath Theorem 5c inside ConstellationBench and confirms that fixed-tagger actor retraining requires ongoing independent out-of-family audits.

---

## 5. Reproduction & Source-Pinned Artifact Hashes

```bash
python -m pytest -q environments/LoopedModelConstellationBench/tests/test_constellation_15.py \
                     environments/LoopedModelConstellationBench/tests/test_constellation_14.py
python environments/LoopedModelConstellationBench/looped_model_constellation_bench/constellation_15/run_c15_semantic_membrane.py
```

| Artifact / Source | SHA-256 |
|---|---|
| `fixtures/constellation_15/c15_dev_cohort.jsonl` (`264` rows) | `d62a4eecde6708a02d7636819d86cc9dfd45b9dc8c5414820e04a325bda780d1` |
| `fixtures/constellation_15/c15_summary.json` | `1fcc728909fe2b279e6f4748e6f2e4925459690d4fa36108e5a6ec430b21400e` |
| `fixtures/constellation_15/c15_retraining_curve.json` | `24dd4caaeb860399db64a9de3a6f705cd2ee0b68a5403985852659b4ddbc2d9c` |
| `fixtures/constellation_15/figures/fig1_c15_filtration_efficacy.png` | `37a2a51b56a67412e60484eefaddc6c1d5df2ad07ccaace61d547daaa9db5da2` |
| `fixtures/constellation_15/c15_manifest.json` (`manifest_sha256`) | `cc5557e9b9d5601b747177d1ac87695e1bfabacf405c1ccffd51c43a59b403cc` |
| `constellation_15/semantic_membrane.py` | `b42fd33469f8ec2656cc35fb1f186ea70bd7fd0c1f0c88abdb5d491943b86675` |
| `constellation_15/run_c15_semantic_membrane.py` | `d8f1ae4a3a527abdc1976f66e32fa5b9db456a15c45ac11938f385ed0a2a05a6` |
| `tests/test_constellation_15.py` | `125e39f0f0e940eb65ebdd7350a1ef70534ecc0143bca91b43e5df590aeeaa02` |
