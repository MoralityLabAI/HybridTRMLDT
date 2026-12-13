# YARN-MEM-02 — CPU-Only Qualification Report & Frozen Confirmation Protocol

**Date:** 2026-12-13  
**Repository:** `MoralityLabAI/HybridTRMLDT`  
**Branch:** `research/yarn-mem-02`  
**Parent Starting Commit:** `d2f3460f9b707e7cb090915bbdcd515e5a32668c`  
**Workorder:** `MCP/PocketTl0n/research/yarn_mem_01/YARN_MEM_02_WORKORDER.md`  
**Execution Scope:** **CPU-ONLY QUALIFICATION (ZERO LIVE NPU/GPU INFERENCE, ZERO PRODUCTION CHANGES, ZERO CHECKPOINT DOWNLOADS, ZERO PAID APIS).**

---

## 1. Executive Verdict & Authorization Gate

| Gate / Contract | Status | Verified Result |
|---|---|---|
| **P0 Defect #1 — Repaired Strict Scorer (`scorer_v2.py`)** | **PASS** | Enforces positive verified visible-span citations covering material claims, clause-level temporal/numeric/attribution/continuation polarity, separate unseen-novel-proposal feasibility, mixed-abstention rejection, and exact-ID abstention (`14/14` new unit tests pass). |
| **P0 Defect #2 — Hard Exact-Rendered Source Reservation (`compiler_v2.py`)** | **PASS** | `0/4,608` hard-quota violations across all 8 arms × 2 budgets (`2048`, `7680`); reports both `reserved_source_opportunity_share` and `realized_source_share`; adds `ctrl_f_v2_no_graph`, `ctrl_a_no_ops_logs`, `ctrl_f_v2_shuffled_edges`, `arm_adaptive_router`. |
| **P0 Defect #3 — Exact Native Tokenizer Preflight (`native_budget.py`)** | **PASS** | `768/768` planned main `qwen2.5-it:3b` confirmation calls pass exact native ChatML preflight (`0/768` overruns at `2048`/`7680`, `output_reserve=192`); `0/64` overruns on `dory-1.0-4b @ 2048` (down from `29/48` in YARN-MEM-01). |
| **P0 Defect #4 — Opaque-ID Writer Boundary (`writer_v2.py`)** | **PASS** | `DeterministicOpaqueExtractor` operates solely on metadata-stripped `OpaqueEventView` objects with claim-to-span verification; `SingleObjectLLMWriter` enforces 1-object/call schema, claim-to-span rejection, and explicit `llm_authored`/`llm_partial`/`extractive_fallback` labels. |
| **P0 Defect #5 — Append-Only Bi-Temporal Store (`memory_store_v2.py`)** | **PASS** | Zero `INSERT OR REPLACE` on canonical tables; content-addressed `revision_id`; cross-root `OwnershipViolationError` & duplicate-revision `RevisionCollisionError`; non-destructive supersession (`as_of_knowledge_seq`); separate append-only `revocations` cascade. |
| **P0 Defect #6 — 12 Fresh Sealed Confirmation Roots (`gym_v2_confirmation.py`)** | **PASS** | `12` fresh domains disjoint from all 24 exposed YARN-MEM-01 roots; zero generator role metadata; randomized causal event positions; 3 distractor archetypes (`ops_log`, `sibling_memo`, `near_miss_receipt`); `6` `named_plan_recovery` + `6` `unseen_novel_proposal_feasibility`; sealed answer-key commitment hash frozen. |
| **P1 — YARN-MEM-01 Live Receipt Re-Scoring (`scorer_v2`)** | **COMPLETE** | `160/160` live prompts reconstructed bit-for-bit (`prompt_sha256` exact match). **Major negative finding preserved:** `diag_arm_f_v2` at `qwen3b@7680` collapses from `7/8 (87.5%)` v1 to `1/8 (12.5%)` v2 solely due to `6` missing `event_id` citations (`ans=7/8`, `miss_cit=6`). |
| **P2 — Live 768-Call Main NPU Confirmation Protocol** | **FROZEN — AWAITING AUTHORIZATION** | Protocol hash `eae1a6088cd2023540b1844b8161c0927d5766a9467fc5e1efb0c944de89e03b` frozen before any live NPU execution. **Stopped here per workorder to request separate live-NPU authorization.** |

---

## 2. P1 Forensic Re-Scoring of Committed YARN-MEM-01 Live Receipts (`v1` vs `v2`)

All 6 committed YARN-MEM-01 parent JSON receipts verified (`PARENT_HASHES_ALL_MATCH_LF: True` over LF-normalized UTF-8 bytes), and `160/160` live prompts across `dory-1.0-4b @ 2048` (`48` calls) and `qwen2.5-it:3b @ 2048 / 7680` (`112` calls) were deterministically reconstructed to exact `prompt_sha256` matches with zero inference or missing-receipt extrapolation (`MCP/PocketTl0n/results/yarn_mem_02/yarn_mem_01_rescored_v2.json`).

### 2.1 `qwen2.5-it:3b` @ Nominal `7680` (`0/56` native overruns, `56/56` prompts reconstructed)

| Arm | `v1` Strict (Old) | **`v2` Strict (Primary)** | `v2` Answer Correct | `v2` Citations Verified | Missing Citations | Polarity Errors | Negated Valid Cand |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 4/8 (50.0%) | **2/8 (25.0%)** | 4/8 | 3/8 | 1 | 1 | 0 |
| `arm_b_pockettl0n_hybrid` | 5/8 (62.5%) | **3/8 (37.5%)** | 5/8 | 4/8 | 2 | 1 | 0 |
| `arm_c_somem_wiki_only` | 1/8 (12.5%) | **1/8 (12.5%)** | 5/8 | 1/8 | 0 | 1 | 0 |
| `arm_d_somem_wiki_plus_sources` | 6/8 (75.0%) | **2/8 (25.0%)** | 6/8 | 2/8 | 1 | 0 | 0 |
| `arm_e_wiki_sources_sim_standard` | 5/8 (62.5%) | **2/8 (25.0%)** | 4/8 | 2/8 | 2 | **1** | **1** |
| `arm_f_yarn_mem_compiler` | 3/8 (37.5%) | **2/8 (25.0%)** | 3/8 | 2/8 | 1 | 1 | 0 |
| `diag_arm_f_v2_source_reserved` | 7/8 (87.5%) | **1/8 (12.5%)** | **7/8** | **1/8** | **6** | 0 | 0 |

### 2.2 `qwen2.5-it:3b` @ Nominal `2048` (`11/56` total over cap, `24/56` prompt+reserve over cap)

| Arm | `v1` Strict (Old) | **`v2` Strict (Primary)** | `v2` Answer Correct | `v2` Citations Verified | Missing Citations | Polarity Errors |
|---|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 6/8 (75.0%) | **4/8 (50.0%)** | 7/8 | 5/8 | 2 | 1 |
| `arm_b_pockettl0n_hybrid` | 6/8 (75.0%) | **2/8 (25.0%)** | 6/8 | 2/8 | 3 | 1 |
| `arm_c_somem_wiki_only` | 1/8 (12.5%) | **1/8 (12.5%)** | 5/8 | 1/8 | 0 | 0 |
| `arm_d_somem_wiki_plus_sources` | 4/8 (50.0%) | **1/8 (12.5%)** | 6/8 | 2/8 | 2 | 2 |
| `arm_e_wiki_sources_sim_standard` | 3/8 (37.5%) | **2/8 (25.0%)** | 6/8 | 3/8 | 1 | 1 |
| `arm_f_yarn_mem_compiler` | 1/8 (12.5%) | **1/8 (12.5%)** | 6/8 | 1/8 | 0 | 0 |
| `diag_arm_f_v2_source_reserved` | 5/8 (62.5%) | **4/8 (50.0%)** | 5/8 | 5/8 | 1 | 1 |

### 2.3 `dory-1.0-4b` @ Nominal `2048` (`29/48` total & reserve over cap, max `2219`)

| Arm | `v1` Strict (Old) | **`v2` Strict (Primary)** | `v2` Answer Correct | `v2` Citations Verified | Missing Citations | Polarity Errors |
|---|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 6/8 (75.0%) | **3/8 (37.5%)** | 5/8 | 4/8 | 2 | 1 |
| `arm_c_somem_wiki_only` | 1/8 (12.5%) | **0/8 (0.0%)** | 4/8 | 0/8 | 0 | 0 |
| `arm_d_somem_wiki_plus_sources` | 2/8 (25.0%) | **2/8 (25.0%)** | 4/8 | 3/8 | 0 | 2 |
| `arm_e_wiki_sources_sim_standard` | 3/8 (37.5%) | **0/8 (0.0%)** | 3/8 | 0/8 | 2 | 2 |
| `arm_f_yarn_mem_compiler` | 1/8 (12.5%) | **0/8 (0.0%)** | 4/8 | 0/8 | 0 | 1 |
| `diag_arm_f_v2_source_reserved` | 3/8 (37.5%) | **1/8 (12.5%)** | 3/8 | 3/8 | 2 | 0 |

**Key Re-Scoring Findings:**
1. **Unenforced citation formatting invalidated YARN-MEM-01's headline `diag_arm_f_v2` win:** At `qwen3b@7680`, `diag_arm_f_v2` achieved `7/8` correct answers (`0` polarity errors) but omitted `event_id` citations on all `6` answerable tasks (`v2_strict = 1/8`), whereas `arm_b_pockettl0n_hybrid` led `v2_strict` at `3/8 (37.5%)`. YARN-MEM-02 fixes this cleanly with `UNIFORM_SOLVER_SYSTEM_PROMPT` (`sha256=76e8636fd7153b990c36f033dc41ca1422062f3628ddf5a5ebd7ba61fec4b9af`) requiring a uniform 2-line `Answer:` + `Citations: [...]` output across every arm.
2. **Real polarity bug caught automatically:** On `qwen3b@7680` `arm_e`, `scorer_v2` caught `negated_valid_candidate=1` where the model wrote `"asymmetric_v_cache... which was explicitly ruled out"`, which had falsely passed `v1`.
3. **Uncovered citations rejected:** On `arm_d @ 7680`, `2` answers that cited real visible events whose text did not entail the primary material claim were correctly demoted (`cit_ver = 2/8` vs `4/8` under mere ID presence).

---

## 3. CPU-Only Qualification & Isolation Controls (`DeterministicOpaqueExtractor`, Exact Native Qwen Tokenizer)

**Important Methodological Boundary:** All scores below are **CPU-only packet-support proxies** (evaluating retrieval recall, hard source quotas, exact native token preflight, and abstention calibration). They are **NOT** generated-answer accuracy.

- **Exact Native Tokenizers Verified Locally (Zero Downloads):**
  - `qwen2.5-it:3b`: `native:qwen2.5-it:3b:tokenizer.json` (`exact_native=True`)
  - `dory-1.0-4b`: `native:dory-1.0-4b:tokenizer.json` (`exact_native=True`, `0/64` preflight overruns at `2048`)
- **Calibration Strictly on Exposed 24 Roots Only:** Lexical abstention threshold frozen at `3.387` (`exposed_min_answerable_rel = 5.645`); exact-ID abstention gate handles missing explicit experiment/codename IDs directly without tuning on confirmation roots.
- **Deterministic Opaque Memory Build:** Mean `5.54` notes, `3.0` SIM records, `7.0` edges per exposed root; mean `5.0` notes, `3.0` SIM records, `7.0` edges per fresh confirmation root — constructed strictly from metadata-stripped `OpaqueEventView` objects.

### 3.1 Exposed 24-Root Regression (`192` tasks, `output_reserve=192`, `0` native overruns, `0` quota violations)

| Arm | `2048` Strict Proxy | `2048` GoldRec | `2048` ResOpp / RealSrc | `2048` Native Tok/Q | `7680` Strict Proxy | `7680` GoldRec | `7680` Native Tok/Q |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 100.00% | 91.4% | 100.0% / 91.4% | 1792.6 | 100.00% | 100.0% | 4992.0 |
| `arm_d_source_grounded_wiki` | 97.92% | 87.1% | 62.0% / 60.0% | 1798.7 | 100.00% | 100.0% | 6120.1 |
| `arm_e_wiki_sim_standard` | 50.00% | 49.0% | 45.0% / 41.7% | 1805.7 | 100.00% | 100.0% | 6648.6 |
| `arm_f_v2_hard_reserved` | 99.48% | 84.6% | 60.0% / 56.8% | 1822.3 | 100.00% | 100.0% | 6611.5 |
| `ctrl_f_v2_no_graph` | 99.48% | **90.7%** | 60.0% / 59.8% | 1817.1 | 100.00% | 100.0% | 6529.1 |
| `ctrl_a_no_ops_logs` | 100.00% | 94.9% | 100.0% / 91.3% | 1786.3 | 100.00% | 100.0% | **2449.9** |
| `ctrl_f_v2_shuffled_edges` | 99.48% | 83.9% | 60.0% / 56.6% | 1822.9 | 100.00% | 100.0% | 6613.2 |
| `arm_adaptive_router` | **100.00%** | 86.7% | 75.0% / 69.8% | 1809.7 | 100.00% | 100.0% | 6609.5 |

*Abstention accuracy = `100.0%`, false abstention = `0.0%`, native overruns = `0`, hard-quota violations = `0` across every arm and budget.*

### 3.2 Fresh 12-Root Confirmation — CPU Preflight & Proxy Only (`96` tasks, ZERO tuning on confirmation roots)

| Arm | `2048` Strict Proxy | `2048` GoldRec | `2048` ResOpp / RealSrc | `2048` Native Tok/Q | `2048` Util/1K Total | `7680` Strict Proxy | `7680` Native Tok/Q | `7680` Util/1K Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 100.00% | **99.1%** | 100.0% / 91.5% | 1812.9 | 0.5516 | 100.00% | 4274.0 | 0.2340 |
| `arm_d_source_grounded_wiki` | 100.00% | 94.6% | 62.0% / 57.6% | 1793.4 | 0.4730 | 100.00% | 5289.1 | 0.1783 |
| `arm_e_wiki_sim_standard` | **53.12%** | **48.4%** | 45.0% / 42.5% | 1797.0 | 0.2508 | 100.00% | 5871.3 | 0.1615 |
| `arm_f_v2_hard_reserved` | **100.00%** | **94.9%** | 60.0% / 56.5% | 1819.3 | 0.4672 | 100.00% | 5821.6 | 0.1628 |
| `ctrl_f_v2_no_graph` | 100.00% | 91.4% | 60.0% / 59.9% | 1822.0 | 0.4667 | 100.00% | 5744.0 | 0.1649 |
| `ctrl_a_no_ops_logs` | 100.00% | 99.1% | 100.0% / 91.4% | 1807.2 | **0.5534** | 100.00% | **3727.7** | **0.2683** |
| `ctrl_f_v2_shuffled_edges` | 100.00% | 94.2% | 60.0% / 56.6% | 1818.7 | 0.4674 | 100.00% | 5819.8 | 0.1628 |
| `arm_adaptive_router` (`48 A / 48 Fv2` @2K) | 100.00% | 94.9% | 80.0% / 74.0% | 1815.9 | 0.4680 | 100.00% | 5819.6 | 0.1629 |

*Across all `1,536` fresh confirmation packets (`768` main + `768` isolation controls): `0` native budget overruns, `0` hard-quota violations, `0` provenance violations, `0` isolation violations, `100.0%` abstention on partial-match/unknown-ID traps, `0.0%` false abstention on legitimate aliases and conceptual queries.*

---

## 4. Preserved Negative & Diagnostic Findings

1. **Hard Source Reservation Completely Fixes Derived Starvation at 2K (`+46.88 pp` over `arm_e`):** On the fresh 12 roots at `2048`, `arm_f_v2 - arm_e = +46.88 pp` (`95% CI [+38.54, +55.21] pp`, exact `2^12` sign-flip `p = 0.000488`, `W/L/T = 12/0/0`). However, raw `arm_a_lexical` STILL achieves higher gold-source recall (`99.1%` vs `94.9%`) at `2048` because derived blocks occupy `~35%` of the packet.
2. **Mixed / Modest Graph Traversal Contribution (`Fv2` vs `ctrl_f_v2_no_graph` vs `ctrl_f_v2_shuffled_edges`):**
   - On the **24 exposed YARN-MEM-01 roots at `2048`**, `ctrl_f_v2_no_graph` actually beat `arm_f_v2_hard_reserved` on gold-source recall (`90.7%` vs `84.6%`, `-6.1 pp` from graph boosting).
   - On the **12 fresh confirmation roots at `2048`**, `arm_f_v2_hard_reserved` gained `+3.5 pp` gold-source recall over `ctrl_f_v2_no_graph` (`94.9%` vs `91.4%`), of which only `+0.7 pp` was above `ctrl_f_v2_shuffled_edges` (`94.2%`). This confirms that isolating `ctrl_f_v2_no_graph` in live NPU testing is scientifically essential — graph edges must not be credited for source-reservation or ops-filtering gains.
3. **Ops-Log Confound Successfully Removed on Fresh Confirmation Roots:** On the exposed 24 YARN-MEM-01 roots at `7680`, simply dropping `ops_log` events (`ctrl_a_no_ops_logs`) cut raw prompt tokens by `50.9%` (`4992.0 -> 2449.9`). On the fresh 12 confirmation roots with 3 distractor archetypes (`ops_log` + `sibling_memo` + `near_miss_receipt`), dropping `ops_log` cuts tokens by only `12.8%` (`4274.0 -> 3727.7`).
4. **7680 Token-Economics Hurdle for Live NPU Qualification:** Because a full single-root corpus fits in `~4,274` native Qwen tokens under `arm_a_lexical`, `arm_f_v2` carries `+1,548` extra tokens (`5,821.6` tok/Q) for compiled memory blocks. Under CPU packet proxy (where both hit 100% coverage), `arm_a_lexical` (`0.2340` util/1K) beats `arm_f_v2` (`0.1628` util/1K). Therefore, passing the P2 live-NPU gate at `7680` requires `arm_f_v2` to beat `arm_a_lexical` and `arm_d` on **actual generated-answer strict v2 accuracy** by `>= +5 pp` (Holm-adjusted) AND deliver `>=` utility per 1K native tokens after full amortized writer cost.
5. **Adaptive Router Behavior (`arm_adaptive_router`):** At `2048`, routing strictly on observable non-oracle query intents + budget split tasks `48` raw (`arm_a_lexical`) / `48` compiled (`arm_f_v2`), raising realized source share from `56.5%` to `74.0%` and recovering the single exposed-root `2048` strict failure (`99.48% -> 100.00%`).

---

## 5. Frozen 768-Call Live NPU Confirmation Protocol (Proposed for Separate Authorization)

No live NPU inference was run in this qualification phase. The frozen protocol is committed in `MCP/PocketTl0n/results/yarn_mem_02/frozen_confirmation_protocol_v2.json` and is ready for separate user authorization:

- **Target Hardware:** Existing idle AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `< 1` CPU core, zero RTX 5080 interference).
- **Primary Solver Model:** `qwen2.5-it:3b` (already installed locally, zero downloads).
- **Primary Main Matrix:** `12` fresh confirmation roots × `8` tasks × `4` main arms (`arm_a_lexical`, `arm_d_source_grounded_wiki`, `arm_e_wiki_sim_standard`, `arm_f_v2_hard_reserved`) × `2` exact native caps (`2048`, `7680`, `output_reserve=192`) = **`768` main solver calls** (`768/768` preflight verified, `0` overruns).
- **Frozen Commitment Hashes:**
  - `protocol_sha256`: `eae1a6088cd2023540b1844b8161c0927d5766a9467fc5e1efb0c944de89e03b`
  - `uniform_solver_system_prompt_sha256`: `76e8636fd7153b990c36f033dc41ca1422062f3628ddf5a5ebd7ba61fec4b9af`
  - `planned_main_requests_commitment_sha256`: `0f4e104ae2239b6d57b7b7ad3848e6276d65be8ec27666993a5a741233668331`
  - `confirmation_manifest.commitment_sha256`: `fc20beaa40a5320ec74b468423453b9c3b02fa0615e74d6176768d4ade37885e`
  - `sealed_answer_keys_sha256`: `e21ce8875ea9d6138b924a03547691f3551a79e55d72fcc68906845520be2167`
  - `deterministic_opaque_memory_commitment_sha256`: `49fbc3d1f4f899f63784b67101a4239d55c21b4c7b06d5ded7d51621624fe57b`
- **Primary Promotion Gate (Frozen):**
  - Primary budget `7680`: BOTH `Fv2 - A >= +5.0 pp` AND `Fv2 - D >= +5.0 pp` under `scorer_v2` (`strict_v2_primary`), with Holm-Bonferroni adjusted paired root inference (`10,000` bootstrap + exact `2^12` sign-flip) AND `utility_per_1k_native_tokens(Fv2) >= strongest simple baseline` after full amortized writer cost over 8 tasks.
  - Secondary prespecified analyses: `2048` (must qualify independently before deployment at 2K), `Fv2 - E`, and staged secondary controls (`ctrl_f_v2_no_graph`, `arm_adaptive_router`, and `SingleObjectLLMWriter` vs `DeterministicOpaqueExtractor` attribution on matched opaque inputs).

---

## 6. Artifact SHA-256 Registry (Canonical LF UTF-8 Bytes)

| File (`MCP/PocketTl0n/results/yarn_mem_02/`) | Size (bytes) | SHA-256 (LF) |
|---|---:|---|
| `frozen_confirmation_protocol_v2.json` | 10,400 | `0e5ad7dcb3fd1c402ea6f2dcbae08444afc7c3ac85b7bac2dc3e07ca42b33d49` |
| `phase0_cpu_qualification_v2.json` | 72,873 | `6932d9bfdae8c7445f13363cf39b5a17764696147a672be07b019b04ec6973b9` |
| `yarn_mem_01_rescored_v2.json` | 141,232 | `a231fcc4ed2f9023c375515c1a6b35736b3cee4d4eb2789cd76ee4a786f6c0b7` |

---

## 7. Local Test Verification & Offline Replay Commands

**Local CPU Test Results (100% Pure Stdlib, Zero Network/GPU/NPU):**
- `MCP/PocketTl0n/test_yarn_mem_02.py`: **14/14 passed**
- `MCP/PocketTl0n/test_yarn*.py` (YARN-01B + YARN-MEM-01 + YARN-MEM-02): **34/34 passed**
- `MCP/PocketTl0n/research/yarn_mem_01/contract_smoke.py`: **8/8 passed**
- Full `MCP/PocketTl0n/test_*.py` suite: **91/91 passed**

**Offline Reproduction Commands (from repository root):**

```bash
# 1. Run full pure-stdlib YARN-MEM-02 + YARN-MEM-01 + YARN-01B tests and contract smoke
python -m unittest discover -s MCP/PocketTl0n -p "test_yarn*.py" -v
python MCP/PocketTl0n/research/yarn_mem_01/contract_smoke.py

# 2. Replay YARN-MEM-01 live receipt re-scoring under repaired scorer_v2
python MCP/PocketTl0n/research/yarn_mem_02/rescore_yarn_mem_01.py

# 3. Replay CPU-only qualification & frozen 768-call protocol verification
python MCP/PocketTl0n/research/yarn_mem_02/run_cpu_qualification_v2.py
```
