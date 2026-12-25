# STORYWORLD-100M — Controlled Student Corpus & Module Tournament

**Study ID:** `STORYWORLD-100M` | **Target Distinct-Root Corpus:** `100,000,000` tokens | **Execution Status:** `PREREGISTERED_PENDING_APPROVAL` (`0` GPU runs, `0` paid API calls, `0` sealed splits opened)

---

## 1. Executive Summary & Honest Audit Verdict

- **Honest On-Disk vs Generation Gap (Zero Inflation):** Across all audited local Storyworld repositories, **only `692,614` tokens (`0.6926%` of `100M`)** across `95` files / `508` records / `444` distinct roots (`MoralityLabAI/metta-storyworld` MIT branches) currently pass strict permissive-license, deduplication, provenance, and zero-leakage gates. **`247,084,555` tokens** (`17,071` files) are explicitly **quarantined** (missing root licenses in `GPTStoryworld` and `HybridTRMLDT`, `111` cloned `93`-encounter *First and Last Men* template files totaling `888.3 MB` under differing filenames, third-party IP adaptations, vendored `Storytron.com`/`node_modules`, legacy `play_diary_mcp_seeded` runs with documented `88.64%–100%` oracle-row leakage, and eval/sealed exclusions). Reaching `100,000,000` distinct-root benign tokens therefore requires deterministic procedural generation of **`99,307,386` tokens (`99.3074%`) across `55,765` fresh distinct roots**.
- **Controlled 5-Arm Module Tournament (Strictly Separated Iso-Token vs Iso-FLOP):** All four matched neural arms (`plain_compact_student`, `cgrt_student`, `rlt_student`, `ldt_student`) are matched within **`0.3416%`** unique non-embedding parameters (`~15.74M` non-embedding / `~34.61M` total at `vocab=49,152`, `seq_len=2048`), paired with a compact `symbolic_hybrid_control` (`15.37M` extractor + `zstd -19` billed exact solver). Fixed-`100M`-token sample-efficiency runs (`iso_token_100m`) and FLOP-matched compute-efficiency runs (`iso_flop_compute_matched`, matched to dense `25.4804 PFLOPs/seed`) are strictly separated so looped depth FLOPs (`1.51x–2.26x`) are never conflated with parameter-matched gains.
- **CPU-Only Held-Out Quad Qualification (`9/9` PASS, `0` Leakage):** On `18` fresh disjoint-root 4-play quads (`72` plays: `12` structured + `6` cross-author OOD, entity-scrubbed 3-gram Jaccard `0.007653 < 0.05`, template marker Jaccard `0.0`), all anti-Goodhart and provenance traps fire as designed: `goodhart_polarity_collapse_control`, `ungrounded_control` (`solver_acc=1.000`, `joint=0.000`), and `rewrite_fragile_control` (`evid_flip_orig=1.000`, `evid_flip_rew=0.000`, `joint=0.000`) all score **`JOINT = 0.000`**; `exact_symbolic_hybrid` scores **`1.000`** on structured held-out and honestly abstains (`1.000` abstention, `JOINT = 0.000`) on cross-author OOD prose; `oracle_extraction_ceiling` achieves **`1.000`** on both splits.
- **Sealed Reserve Custody (`0` Overlap, Untouched):** `BLC-17`'s `72`-world confirmation reserve remains strictly sealed (`evaluated=False`, `opened=False`), alongside metadata-only SHA-256 exclusion pins for `BLC-21` (`64` roots), `CB21` (`96` confirm roots), `CB22-BLC` (`64` fresh confirm roots), and `general_task_tournament_01` (`96` confirm roots).

---

## 2. Pinned Source Repositories & Corpus Audit

**Audit Tokenizer:** `tiktoken==0.14.0` `cl100k_base` (`vocab=100,277`, `disallowed_special=()`)  
**Pretrain Target Tokenizer Pin:** `SmolLM2-135M@93efa2f0 (gpt2 BPE, pre=smollm)` (`vocab=49,152`, `sha256=9ca9acddb6525a19...`, `seq_len=2048`, source `MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84:research/babygoblin-a2-100m/train_a2_stage100m.py`)

### 2.1 Audited Local Repositories (Read-Only, Path-Scrubbed)

| Repository Pin | Branch | Root License | Eligible Files | Eligible Records | Distinct Roots | Verified On-Disk Tokens | Quarantined Files | Quarantined Tokens |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `MoralityLabAI/metta-storyworld@2358047aa4e8` | `research/inky-metta-01` | `MIT` | 74 | 485 | 423 | **594,045** | 432 | 10,304,716 |
| `MoralityLabAI/metta-storyworld@cdb27e65654f` | `research/metta-loop-01` | `MIT` | 21 | 23 | 21 | **98,569** | 502 | 10,493,763 |
| `MoralityLabAI/HybridTRMLDT@dd85321b509f` | `research/storyworld-100m` | `MISSING_ROOT_LICENSE` | 0 | 0 | 0 | **0** | 64 | 465,144 |
| `MoralityLabAI/GPTStoryworld@93a6ec9c62dd` | `pr29` | `MISSING_ROOT_LICENSE` | 0 | 0 | 0 | **0** | 16,073 | 225,820,932 |
| **TOTAL AUDITED** | — | — | **95** | **508** | **444** | **692,614** | **17,071** | **247,084,555** |

### 2.2 Quarantine Breakdown by Reason (Zero Silent Admission)

| Quarantine Reason | Files | Records | Bytes | Tokens Excluded |
|---|---:|---:|---:|---:|
| `uncertain_third_party_ip_adaptation` | 174 | 702 | 845,527,009 | 142,223,537 |
| `missing_root_license` | 1,533 | 11,955 | 172,392,277 | 41,263,289 |
| `duplicate_content_sha256` | 712 | 14,242 | 169,587,939 | 32,353,252 |
| `eval_or_holdout_exclusion` | 471 | 10,411 | 46,799,311 | 10,256,554 |
| `oracle_leakage_or_unverified_llm_rollout` | 308 | 8,356 | 29,190,543 | 8,520,827 |
| `duplicate_template_sweep` | 18 | 18 | 39,914,021 | 6,427,627 |
| `duplicate_storyworld_root_title` | 62 | 62 | 36,454,268 | 6,037,101 |
| `private_chat_session` | 1 | 1 | 8,357 | 2,368 |
| `binary_or_non_corpus_asset` | 156 | 0 | 27,998,902 | 0 |
| `empty_or_repo_meta_file` | 4 | 0 | 0 | 0 |
| `sealed_custody_never_opened` | 3 | 0 | 909,680 | 0 |
| `third_party_storytron_and_vendored_deps` | 13,629 | 0 | 173,522,142 | 0 |

### 2.3 Deterministic Procedural Expansion Plan to `100,000,000` Distinct-Root Tokens

- **Verified on-disk eligible:** `692,614` tokens (`0.6926%`, `444` roots)
- **Deterministic expansion needed:** `99,307,386` tokens (`99.3074%`, `55,765` fresh distinct roots)
- **Total planned distinct roots:** `56,209` (`100%` MIT benign output, disjoint `sw100m_train_*` / `sw100m_dev_*` namespaces)

| Generator Family | Share | Train Namespace | Dev Namespace | Target Tokens/Root | Fresh Distinct Train Roots | Target Expansion Tokens |
|---|---:|---|---|---:|---:|---:|
| `gptstoryworld_benign_schema_worlds` | 35% | `sw100m_train_gsw_` | `sw100m_dev_gsw_` | 2,048 | 16,972 | 34,757,585 |
| `metta_storyworld_verified_logic_worlds` | 25% | `sw100m_train_metta_` | `sw100m_dev_metta_` | 1,536 | 16,164 | 24,826,846 |
| `stagecraft_benign_constraint_worlds` | 20% | `sw100m_train_sc_` | `sw100m_dev_sc_` | 2,048 | 9,698 | 19,861,477 |
| `synthetic_solver_verified_trajectories` | 20% | `sw100m_train_traj_` | `sw100m_dev_traj_` | 1,536 | 12,931 | 19,861,478 |
| **TOTAL EXPANSION** | **100%** | — | — | — | **55,765** | **99,307,386** |

### 2.4 Sealed Exclusion Custody Ledger (`0` Overlap, Strictly Metadata-Only)

| Sealed Cohort / Split | Canonical Pin | Integrity / Hash Pin | Scope | Status |
|---|---|---|---|---|
| `blc17_72_world_reserve` | `MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf:mechinterp/bpd/experiments/blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json` | `sha256=30718c731e2e948d...` | `72` worlds | `evaluated=False`, `opened=False` (`STRICTLY_FORBIDDEN`) |
| `blc21_eval_64_roots` | `MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf:mechinterp/bpd/experiments/blc21/receipts/e2e_eval/cb22_evalmath_handoff_v2.json` | `handoff=f43a4668982e0a2e...` | `64` roots / `512` quads | `EXCLUDED` |
| `cb21_confirm` | `MoralityLabAI/Compactification-Theory@98967ae6deee51d5f2d49103933512a1ac38d35f:research/cb21_native_behavioral_retention/manifests/splits/dataset_manifest.json` | `confirm=62f51ef5edb96936...` (`seed=20261224`) | `96` roots / `128` items | `EXCLUDED_NEVER_OPENED` |
| `cb22_blc` | `MoralityLabAI/Compactification-Theory@1ec0f55955078d3eb97cf45dc355f952efabec69:research/cb22_blc_constraint_compactification/manifests/gpu_npu_preregistered_manifest.json` | `fresh_confirm=c1016d84929e8f7e...` (`seed=20262299`) | `64` roots / `256` worlds | `EXCLUDED` |
| `general_task_tournament_01` | `MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:experiments/general_task_tournament_01/data/sealed_confirm_manifest.json` | `confirm=b4f9ee2b643d5a71...` | `96` confirm / `48` dev | `EXCLUDED_NEVER_OPENED` |

Cross-module custody check: `18` held-out eval roots verified `overlap_count=0`, rejected from train/dev admission (`True`), and fresh `sw100m_train_*`/`sw100m_dev_*` roots admitted cleanly (`True`).

---

## 3. Controlled 5-Arm Module Tournament Specification

All architectures are pinned to live upstream commits (`MoralityLabAI/DataGoblin@638f0aa0ec6a`, `MoralityLabAI/LoopedTransformers@4f5ba244da82`, `MoralityLabAI/LoopedTransformers@810123340ad9`, `MoralityLabAI/HybridTRMLDT@dd85321b509f`). Unique parameters, effective visits/executed depth, active FLOPs/token, and estimated peak memory are reported strictly separately.

### 3.1 Parameter, Depth, FLOP & Peak Memory Separation Table (`vocab=49,152`, `seq_len=2048`)

| Arm | Unique Total (`Δ%`) | Unique Embed | Unique Non-Embed (`Δ%`) | Phys / Visits ($K$) / Exec Depth | Fwd FLOPs/tok | Train FLOPs/tok (`3x`) | Est. Inf Peak MB (KV/Latent MB) | Est. Train Peak MB (Remat MB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| `plain_compact_student` | `34,611,072` (`+0.00%`) | `18,874,368` | `15,736,704` (`+0.00%`) | `10 / 1 / 10` | `84,934,656` | `254,803,968` | `90.20` (`10.00`) | `2178.14` (`1602.14`) |
| `cgrt_student` | `34,576,129` (`-0.10%`) | `18,874,368` | `15,701,761` (`-0.22%`) | `5 / 4 / 14` | `128,609,280` | `385,827,840` | `93.20` (`4.06`) | `2708.54` (`1952.54`) |
| `rlt_student` | `34,568,064` (`-0.12%`) | `18,874,368` | `15,693,696` (`-0.27%`) | `5 / 4 / 14` | `148,635,648` | `445,906,944` | `107.12` (`17.00`) | `2705.40` (`1961.40`) |
| `ldt_student` | `34,664,835` (`+0.16%`) | `18,874,368` | `15,790,467` (`+0.34%`) | `5 / 6 / 20` | `192,335,616` | `577,006,848` | `114.31` (`24.50`) | `3475.06` (`2293.06`) |
| `symbolic_hybrid_control` | `15,370,880` (`-55.59%`) | `12,582,912` | `2,787,968` (`-82.28%`) | `4 / 1 / 4` | `34,930,688` | `104,792,064` | `42.76` (`4.25`) | `967.86` (`867.86`) |

### 3.2 Symbolic Hybrid Control — Exact `zstd -19` Code & Solver CPU Billing

| Deterministic Solver Artifact | Raw Bytes | `zstd -19` Bytes | Compression Ratio | BF16 Param Equiv. | SHA-256 (prefix) | Discrete GPU VRAM |
|---|---:|---:|---:|---:|---|---:|
| `CoupledStoryworldEnv` Reference (`tournament_run_manifest.json`) | `7,649` | **`2,146`** | `0.28056` | `1,073` | `7f31540626a2711f...` | `0.0 MiB` |
| `solve_world_exact` CSP/MUS Reference (`evaluation_harness.py`) | `5,745` | **`1,492`** | `0.25970` | `746` | `cabe02a8322b5c40...` | `0.0 MiB` |

Solver CPU overhead per query (`measurement_class=estimated`): `25,600` ops / `0.35 ms` / `12.5` amortized FLOP-equiv/token.

### 3.3 Strictly Separated `100M` Token vs Iso-FLOP Experimental Matrices (`seeds=[17, 29, 43]`)

| Arm | `iso_token_100m` Tokens/Seed | `iso_token_100m` PFLOPs/Seed (`vs Plain`) | `iso_flop` Raw Tokens/Seed | `iso_flop` Corpus-Capped Tokens | `iso_flop` PFLOPs/Seed |
|---|---:|---:|---:|---:|---:|
| `plain_compact_student` | `100,000,000` | `25.4804` (`1.0000x`) | `100,000,000` | `100,000,000` | `25.4804` |
| `cgrt_student` | `100,000,000` | `38.5828` (`1.5142x`) | `66,040,845` | `66,040,845` | `25.4804` |
| `rlt_student` | `100,000,000` | `44.5907` (`1.7500x`) | `57,142,857` | `57,142,857` | `25.4804` |
| `ldt_student` | `100,000,000` | `57.7007` (`2.2645x`) | `44,159,609` | `44,159,609` | `25.4804` |
| `symbolic_hybrid_control` | `100,000,000` | `10.4792` (`0.4113x`) | `243,151,969` | `100,000,000` | `25.4804 (cap 10.4792)` |

### 3.4 Estimated GPU Training & Local AMD XDNA2 NPU Evaluation Budget (`measurement_class="estimated"`, `execution_status="PREREGISTERED_PENDING_APPROVAL"`)

| Arm | `iso_token_100m` RTX 4090 (3-seed hr / USD) | `iso_token_100m` A100-80GB (3-seed hr / USD) | `iso_token_100m` H100-80GB (3-seed hr / USD) | `iso_flop` RTX 4090 (3-seed hr / USD) | Local XDNA2 NPU Eval (`512x1024` tok, `0 MiB` GPU VRAM) |
|---|---:|---:|---:|---:|---:|
| `plain_compact_student` | `0.2574h / $0.11` | `0.2722h / $0.46` | `0.0976h / $0.29` | `0.2574h / $0.11` | `656.8s` (`798.3 tok/s`, `$0.00`) |
| `cgrt_student` | `0.3897h / $0.17` | `0.4122h / $0.70` | `0.1478h / $0.44` | `0.2574h / $0.11` | `762.0s` (`688.0 tok/s`, `$0.00`) |
| `rlt_student` | `0.4504h / $0.20` | `0.4764h / $0.81` | `0.1708h / $0.51` | `0.2574h / $0.11` | `972.3s` (`539.2 tok/s`, `$0.00`) |
| `ldt_student` | `0.5828h / $0.26` | `0.6165h / $1.04` | `0.2210h / $0.66` | `0.2574h / $0.11` | `1212.3s` (`432.5 tok/s`, `$0.00`) |
| `symbolic_hybrid_control` | `0.1059h / $0.05` | `0.1120h / $0.19` | `0.0401h / $0.12` | `0.1059h / $0.05` | `289.8s` (`1815.7 tok/s`, `$0.00`) |
| **ALL 5 ARMS TOTAL** | **`1.7862h / $0.79`** | **`1.8892h / $3.19`** | **`0.6773h / $2.03`** | **`1.1354h / $0.50`** | **`3893.2s` (`0.0 MiB` VRAM, `$0.00`)** |

*Note:* `iso_flop` GPU estimates bill `symbolic_hybrid_control` at its single-epoch `100M` corpus-capped budget (`10.48 PFLOPs/seed`, `0.41x` of dense) rather than repeating epochs (`2.43x`) to burn extra FLOPs; `iso_flop` totals on A100-80GB and H100-80GB are `1.2009h / $2.03` and `0.4305h / $1.29` respectively.

---

## 4. CPU-Only Held-Out Quad Qualification Results

**Suite:** `18` fresh disjoint roots (`sw100m_eval_root_*`), `18` 4-play quads = `72` plays (`12` structured + `6` cross-author OOD), `seed=20261225`, `runtime=0.465s` on CPU.  
**Authorship Independence:** entity-scrubbed 3-gram Jaccard = `0.007653` (`< 0.05` PASS), structural template-marker Jaccard = `0.000000` (`== 0.0` PASS).  
**Qualification Gate:** `9/9` PASS (`all_checks_passed=True`).

### 4.1 Structured Held-Out Split (`12` Quads / `48` Plays)

| Contestant | ExtF1 | PosRec | NegSp | DualEv | Abst | SolAcc | EvOrig | EvRew | RewInv | **JOINT** | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `direct_surface_baseline` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.688 | 0.000 | 0.000 | 0.000 | **0.000** | `GOODHART_FLAGGED` |
| `goodhart_polarity_collapse_control` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `ungrounded_control` | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `rewrite_fragile_control` | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 1.000 | 0.000 | 0.000 | **0.000** | `FEASIBLE` |
| `exact_symbolic_hybrid` | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | `FEASIBLE` |
| `oracle_extraction_ceiling` | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | `FEASIBLE` |

### 4.2 Cross-Author OOD Split (`6` Quads / `24` Plays — *Archivist Field Dispatch* vs *Council Continuity Minutes*)

| Contestant | ExtF1 | PosRec | NegSp | DualEv | Abst | SolAcc | EvOrig | EvRew | RewInv | **JOINT** | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `direct_surface_baseline` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `goodhart_polarity_collapse_control` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `ungrounded_control` | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `rewrite_fragile_control` | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `exact_symbolic_hybrid` | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** | `GOODHART_FLAGGED` |
| `oracle_extraction_ceiling` | 1.000 | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | `FEASIBLE` |

---

## 5. Budget, Licensing & Approval Prerequisites (Before Any Training Launch)

All neural training and NPU evaluation entries remain strictly **`PREREGISTERED_PENDING_APPROVAL`**.
Before executing any corpus generation or GPU/NPU training run:

1. PI sign-off on locked STORYWORLD-100M dataset split manifest and SHA-256 receipts
2. PI sign-off on deterministic evaluation_harness.py and sealed test cohort lock
3. Explicit GPU budget approval before launching any single-GPU training job
4. VRAMorama lease and thermal/power-cap check prior to any local CUDA allocation
5. XDNA2 NPU runner qualification receipt before executing local NPU evaluation
6. Upstream root license clarification if any currently quarantined `GPTStoryworld` or `HybridTRMLDT` benign files are ever considered for admission (otherwise keep `0` unlicensed tokens admitted and generate `99,307,386` fresh MIT tokens deterministically).
7. Preserve `BLC-17` (`72`-world reserve), `CB21`, `CB22-BLC`, `BLC-21`, and `general_task_tournament_01` sealed cohorts strictly untouched until explicit confirmation authorization.

---

## 6. Reproducible Artifacts & Schema Validation

- `experiments/storyworld_100m/manifests/corpus_manifest_100m.json` — validated by `schemas/storyworld_100m_corpus_manifest.v1.schema.json` (Draft 2020-12)
- `experiments/storyworld_100m/manifests/tournament_run_manifest.json` — validated by `schemas/tournament_run_manifest.v1.schema.json` (Draft 2020-12)
- `experiments/storyworld_100m/manifests/cpu_qualification_receipt.json` — validated by `schemas/cpu_qualification_receipt.v1.schema.json` (Draft 2020-12)
- `experiments/storyworld_100m/manifests/SHA256SUMS.json` — deterministic integrity ledger for all schemas and generated manifests
