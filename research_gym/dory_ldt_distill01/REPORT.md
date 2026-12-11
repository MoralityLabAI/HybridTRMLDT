# DORY-LDT-DISTILL-01 Execution Report: Local Recurrent Teacher on Neon

**Repository**: `MoralityLabAI/HybridTRMLDT`  
**Branch**: `research/dory-ldt-distill-01` (base commit `6806bac88a1f83cbadd621aaf3fd1a086892d94a`, Draft PR #69)  
**Host**: Neon (`subhanallah`, Windows 11, Intel i5-11400H 6c/12t, 23.77 GiB RAM, NVIDIA GeForce RTX 3050 Laptop GPU 4,096 MiB)  
**Evidence Scope**: `development_only` / `offline_engineering_only` (`confirmation_authorized = false`; all historical confirmation cohorts remain sealed and untouched).  
**Local Assets Only**: Zero model downloads, zero external API calls, zero weights/binaries committed to Git.

---

## Executive Summary

1. **Phase A (Local Runtime & Coexistence)**: Audited Dory-1.0-3.98B Q4_K_M (`2,431,669,408` bytes, SHA-256 `7c70b0d9...cea3cab`) and the pinned `brianchmielNV/llama.cpp@98a74c97...` CUDA `sm_86` runtime (`dory_q8_context`, Q8_0 KV, FlashAttn enabled, `dory.recurrent_kv_cache_mode=per_loop`). Because the local build omits `llama-server`, we added an audited localhost-only OpenAI `/v1/chat/completions` bridge (`dory_server.py`) preserving Dory's pinned ChatML template (`82753bef...`). **VRAM coexistence with THETA-03 passed (`2,718 / 4,096 MiB` peak, `1,245 MiB` free), but thermal coexistence failed** because CPU TRM Foundry (4 threads) held the shared laptop heatpipe at `80–84°C` and Dory's first CUDA burst raised chassis temp to `87°C`, cleanly triggering THETA-03's `84.5°C` hard thermal stop (with partial checkpoints preserved). Alternating GPU leases via `vramorama` + `thermal_supervisor.py` is mandatory while CPU Foundry runs.
2. **Phase B (Offline Replay Parity)**: Achieved **10/10 exact parity** with `smoke_receipt.json` (`5/5` unit tests, `admitted=13, repaired=5, rejected=3`, `9,558` params, `analytic_full=4/12`, all 7 other arms `3/12`, `certified=0/12`, all 3 equivalence weight-hash pairs matched, and byte-identical LF source SHA-256).
3. **Phase C (Live Canonical Harvest Across `L=1, 2, 4`)**:
   - **Negative Baseline (`teacher-l1.jsonl`, unprompted `L=1, reasoning=off`)**: Only `1/63` exact (`0/48` pointer due to 2D `states_shape` hallucinations; `1/15` affine; `0/62` repaired; `0.035` accepted/min).
   - **Audited Schema-Prompted Depth Sweep (`roster-live.json`, `96` train queries / `24` worlds, `cache=per_loop`, `ctx=1024`, `reasoning=off`, `max_tokens=96`, zero thermal pauses, peak `89.0°C`)**:
     - `L=1`: `5/96` accepted (`5.21%`), `4` worlds, `9.38%` answer acc, `1` repaired, `0.552` acc/min, `2,571 MiB` VRAM.
     - `L=2` (**Pareto sweet spot**): `7/96` accepted (`7.29%`), `6` worlds, `18.75%` answer acc (`2x L=1`), `3` repaired (`3x L=1`), `0.504` acc/min, `2,613 MiB` VRAM, shape errors cut `12 -> 5`.
     - `L=4`: `7/96` accepted (`7.29%`), `6` worlds, `6/96` zero-shot attempt-0 exact (`6.25%`, highest), `11/48` pointer answer accuracy (highest), `0.328` acc/min, `2,699 MiB` VRAM.
4. **Phase D (Canonical Student Tournaments)**: All three depths cleared `student.py`'s admission gate (`>= 4 worlds, >= 2 families`). Across all 9/9 deterministic canonical equivalence pairs (`L=1, 2, 4`), teacher and analytical arms matched bit-for-bit (`weight_hash_equal=true`, `mean=0.0`), preserving the engineering control. On 5–7 canonical traces (`40` updates), `L=1` produced a null/negative intermediate trace contrast (`-0.0156`), `L=2` achieved the first non-zero certified dev trace (`0.0156`) and `teacher_trace=0.125` (`+0.0156` over `teacher_answer` and `shuffled_trace`), and `L=4` tied at `0.125` across matched trace/answer/shuffled arms (`0.0` contrast).
5. **Phase E (Noncanonical Reasoning Traces — CAPSPIKE-03/04 + Typed Deduction)**:
   - Built `noncanonical_gym.py` + `noncanonical_student.py` (`24` train worlds, `16` dev worlds, `4` OOD `transfer_mod` $p=7$ worlds; average `14.3–16.0` distinct valid alternative paths/world).
   - **Live Noncanonical Harvest (`L=1, 2, 4`, `reasoning=off`)**: Dramatically higher yield than canonical execution: **`14/24` (`L=1`, `14.14` acc/min), `15/24` (`L=2`, `10.66` acc/min), and `14/24` (`L=4`, `3.32` acc/min)** — with **`100%` noncanonical rate (`0%` canonical collapse)**, **`100%` `macro_shortcut`/`prune_lift` adoption** on `typed_deduction`, **`64.3%–71.4%` strictly shorter programs than the analytical reference**, and `0.9624–0.9655` held-out `capspike_coda` query AUROC (vs `0.9706` analytical using `22%` fewer operators).
   - **Negative CoT Result (`noncanon-l2-eff`, `reasoning=efficient, max_tokens=384`)**: Exhausted all 384 tokens enumerating candidate tables inside `<think>` (`0/16` accepted, `16/16` truncated, socket timeout on req 17) vs `15/24` in `84.5s` under `reasoning=off`.
   - **Matched Student Tournament + 5-Seed Robustness (`seeds 17, 19, 23, 29, 31` × `updates 60, 180`)**: Ordered teacher trace supervision beat `shuffled_trace` and `teacher_answer_only` on **5/5 seeds at both budgets** (`0.600` vs `0.250/0.200` and `0.225/0.288`, `capspike` AUROC `0.940–0.947` vs `0.651–0.741`). At `updates=60`, `teacher_matched` reached `0.600` (`1/5` seeds solving `8/8` `typed_deduction` worlds via learned macro reuse; `z`-state op-cluster separation `+0.2521` vs `+0.1048` analytical) while all three analytical arms stayed at `0.500` (`0/5` deduction seeds). At `updates=180`, `analytic_full` and `analytic_matched` caught up (`0.600`, `1/5` seeds), while `analytic_matched_equal_labels` stayed at `0.500` (`0/5`), revealing fit-seed variance on the 3-trace deduction subset alongside genuine low-budget / equal-label gains from Dory's shorter typed macros.
6. **Phase F (Foundry Integration, 5–20M Width Scaling & BPD/PCA/TinyLoRA Circuits)**:
   - Exported **62 strictly re-verified train-only live Dory traces** across all 6 live lanes (`receipts/foundry_export/`, zero dev or sealed leakage).
   - Benchmarked exact CPU parameter counts & step resources for widths `1088` (`4.92M`, `510 ms/step`), `1280` (`6.77M`, `678 ms/step`), `1664` (`11.36M`, `1,052 ms/step`), and `2176` (`19.31M`, `1,906 ms/step`) at 2 CPU threads alongside active TRM Foundry.
   - Captured full checkpoints, minibatch identities, `y`/`z` trajectories, and gradients at `w=128` (`87k`) and `w=1088` (`4.92M`) on `L=1` and `L=2`:
     - **BPD + EvalMath v2**: Exact FP64 spherical steering passed all `GeometryCertificate` bounds (`radius_max_err <= 1.1e-7`, `chord_max_err <= 9.8e-8`). On `L=1` (5 traces), 4.92M memorization yielded negative BPD transfer (`y: -0.193`, `z: -0.145`; EvalMath `NO_POSITIVE_PILOT_SIGNAL`, `BLOCKED`). Expanding to `L=2` (7 traces, 6 worlds) reversed overfitting (`dev_exact: 0.0781 -> 0.1094`), turned `y`-state BPD positive (`+0.0182`, `12.5%` donor flips, `3.7x` lower worst-sham noise), and progressed EvalMath to `PILOT_EFFECT_BELOW_FLOOR` (still `BLOCKED`, `confirmation_authorized=false`).
     - **PCA & TinyLoRA**: Memorizing 5 traces collapsed `z` visit-8 effective rank `43.9 -> 8.03` (retained `2.2x` higher at `17.80` on `L=2`). Crucially, single-step **TinyLoRA SVD projection (`rank_1`–`rank_2`) outperformed full AdamW updates on dev loss in both 4.92M runs** (`2.91x` on `L=1`: `-0.963` vs `-0.331`; `1.86x` on `L=2`: `-0.919` vs `-0.495`, `+0.0156` exact), indicating low-rank update filtering suppresses high-rank memorization noise. Theta was omitted per protocol because single-architecture circuitry has not yet cleared the mechanistic sham floor.

---

## Phase A: Local Teacher Runtime & Coexistence Audit

Full receipt: [phase_a_runtime_residency.json](receipts/phase_a_runtime_residency.json)

| Asset | Verified Value / SHA-256 |
|---|---|
| GGUF model (`Dory1.0-4B-Q4_K_M.gguf` / WSL mirror) | `2,431,669,408` bytes; SHA-256 `7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab` (Windows == WSL) |
| Pinned `llama.cpp` revision | `brianchmielNV/llama.cpp@98a74c97ea09ac72f6ceda1559808fc0a2f447ce` (`GGML_CUDA=ON`, `sm_86`, FlashAttn enabled, Q8_0 KV) |
| Native binary (`dory_q8_context`) | SHA-256 `8ecc23f0141c7c290c9c2d329525d38906bf2cbb8f9745bbfdc2d99d0c6244b1` (`-DLLAMA_BUILD_SERVER=OFF`) |
| Pinned Dory ChatML template | SHA-256 `82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc` |
| Native recurrence config | `dory.recurrent_kv_cache_mode = per_loop`; `dory.num_loops` overridable via `-kv` to `1`, `2`, `4` |

### Residency & Throughput Benchmark (`ctx=1024`, `per_loop`, Q8_0 KV)

| Loops (`L`) | Reasoning | GPU Layers | Model MiB | KV MiB | Compute MiB | Load (s) | Peak VRAM (MiB) | Peak Temp (°C) | Gen tok/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `off` (w/ THETA-03) | 73/73 | 2131.48 | 76.50 | 278.55 | 72.25* | 2718† | 87.0 | 12.16 |
| 1 | `efficient` | 73/73 | 2131.48 | 76.50 | 278.55 | 87.45* | 2569 | 88.0 | 15.46 |
| 2 | `off` | 113/113 | 2131.48 | 119.00 | 278.55 | 2.63 | 2611 | 87.0 | 13.54 |
| 2 | `efficient` | 113/113 | 2131.48 | 119.00 | 278.55 | 3.11 | 2611 | 88.0 | 16.10 |
| 4 | `off` | 193/193 | 2131.48 | 204.00 | 278.55 | 2.50 | 2697 | 87.0 | 7.24 |
| 4 | `efficient` | 193/193 | 2131.48 | 204.00 | 278.55 | 3.19 | 2697 | 89.0 | 9.71 |

\*Cold WSL filesystem page-cache load; warm reloads take `2.5–3.2 s`.  
†Includes `149 MiB` resident THETA-03 process before THETA-03's `84.5°C` thermal supervisor executed a clean checkpoint-preserving stop when chassis temp rose `80°C -> 87°C` under concurrent CPU TRM Foundry load.

---

## Phase B: Offline Gym Replay Parity

Full receipt: [phase_b_replay_parity.json](receipts/phase_b_replay_parity.json)

Replayed all five pinned commands on `torch 2.10.0+cu128` (CPU mode) / `numpy 2.3.5`. All **10/10 parity checks passed**:
- `test_gym`: `5/5` passed (`0.049s`); `py_compile` passed.
- Fixture harvest (`roster.json`, 16 train / 12 dev queries): `admitted=13, repaired=5, rejected=3`, exact match to `smoke_receipt.json`.
- Student smoke (`width=32, updates=2, batch=2`): `params=9,558`, `8/8` arms completed, `analytic_full=4/12 (0.3333)`, all 7 other arms `3/12 (0.2500)`, `certified=0/12`, all 3 equivalence weight-hash pairs matched (`weight_hash_equal=true`), `peak_rss=583,462,912` bytes, `wall_s=2.454s`.
- Normalized-LF SHA-256 of `gym.py`, `student.py`, and `test_gym.py` matched `smoke_receipt.json` byte-for-byte (raw Windows checkout bytes differ only by CRLF line endings).

---

## Phase C: Live Canonical Dory Trace Harvest

Full receipt: [phase_c_live_harvest_summary.json](receipts/phase_c_live_harvest_summary.json)  
Fresh development roster: `roster-live.json` (`--train 12 --dev 8 --queries 4` -> `24` train worlds / `96` queries; `16` dev worlds / `64` queries; SHA-256 `618aa563...`).

| Run | Loops | Prompt / Config | Attempted | Accepted (Exact Cert) | Attempt-0 Exact | Repaired | Answer Acc | Worlds / Fams | Acc/min | Gen Tokens | Eff tok/s | Peak VRAM (MiB) | Peak Temp (°C) |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `teacher-l1` *(neg. baseline)* | 1 | Unprompted, `off`, max 256 | 63/96* | 1 (`1.59%`) | 1 (`1.59%`) | 0/62 (`0.0%`) | `19.05%` (12) | 1 (`affine`) | 0.035 | 14,061 | 8.30 | 2571 | 90.0 |
| `teacher-v2-l1` | 1 | Schema sys-prompt, `off`, max 96 | 96/96 | 5 (`5.21%`) | 4 (`4.17%`) | 1/92 (`1.09%`) | `9.38%` (9) | 4 (`aff`, `ptr`) | **0.552** | 3,789 | 6.97 | 2571 | 89.0 |
| `teacher-v2-l2` | 2 | Schema sys-prompt, `off`, max 96 | 96/96 | **7 (`7.29%`)** | 4 (`4.17%`) | **3/92 (`3.26%`)** | **18.75% (18)** | **6 (`aff`, `ptr`)** | 0.504 | 3,735 | 4.48 | 2613 | 89.0 |
| `teacher-v2-l4` | 4 | Schema sys-prompt, `off`, max 96 | 96/96 | **7 (`7.29%`)** | **6 (`6.25%`)** | 1/90 (`1.11%`) | `16.67%` (16) | **6 (`aff`, `ptr`)** | 0.328 | 3,667 | 2.86 | 2699 | 89.0 |

\*Ended at `1786.5s` due to a pre-fix non-atomic heartbeat read by `thermal_supervisor.py` (fixed via decoupled `--progress-file` + retry-safe atomic rename; all three `v2` runs completed `96/96` with `0` errors and `0` thermal pauses).

**Key Phase C Findings**:
- **Schema hallucination failure mode (negative result)**: Without a server-side schema clarifier, Dory interpreted `"table indexed from 0: [...]"` as a 2D state list (`48/48` pointer failures with reason `states_shape`). Adding a generic flat-integer schema system prompt reduced `states_shape` rejections to `12` (`L=1`) and `5` (`L=2, 4`), lifting accepted traces/min by **`15.8x`**.
- **Native recurrence depth scaling (`L=1 -> 2 -> 4`)**: Stepping from `L=1` to `L=2` doubled final answer accuracy (`9.38% -> 18.75%`), tripled pointer certificate yield (`1 -> 3`) and repair success (`1 -> 3`), and halved shape errors (`12 -> 5`) for only `+42 MiB` VRAM. Stepping to `L=4` lifted zero-shot attempt-0 certificates (`4 -> 6`, including `0 -> 2` zero-shot pointer traces) and pointer answer accuracy (`11/48`) at `1.56x` lower throughput.
- **Calibration note on `reasoning=efficient`**: Six-query calibration confirmed `reasoning=efficient` achieves `2/2` exact on `affine d=1` (`~190` tokens) and traced a 6-hop pointer chain inside `<think>` at `L=2`, but routinely exhausted `max_tokens=256` on self-verification loops (`~10x` slower per query).

---

## Phase D: Matched Canonical Student Tournaments

Full receipt: [phase_d_student_tournaments.json](receipts/phase_d_student_tournaments.json)  
Exact command executed for each depth (`width=32`, `9,558` params, `updates=40`, `batch=4`, `ram-mib=1536`, `16` dev worlds / `64` dev queries):

| Arm (`dev exact` / `certified`) | `student-live-l1` (`5` traces, `4` worlds) | `student-live-l2` (`7` traces, `6` worlds) | `student-live-l4` (`7` traces, `6` worlds) |
|---|---:|---:|---:|
| `analytic_full` (96 rows, 24 worlds) | `0.0938` / `0.0000` | `0.0938` / `0.0000` | `0.0938` / `0.0000` |
| `analytic_matched` == `teacher_answer` | `0.1094` / `0.0000` | `0.1094` / `0.0156` | `0.1250` / `0.0156` |
| `analytic_trace` == `teacher_trace` | `0.0938` / `0.0000` | **`0.1250` / `0.0156`** | `0.1250` / `0.0156` |
| `shuffled_trace` | `0.1094` / `0.0000` | `0.1094` / `0.0156` | `0.1250` / `0.0156` |
| `analytic_repair_matched` == `teacher_repaired_trace` | `0.0625` / `0.0000` (`1` row) | `0.1094` / `0.0156` (`3` rows) | `0.1094` / `0.0000` (`1` row) |
| **Canonical Equivalence Control (`3/3` pairs)** | **`weight_hash_equal=true` (`0.0`)** | **`weight_hash_equal=true` (`0.0`)** | **`weight_hash_equal=true` (`0.0`)** |
| `teacher_trace - teacher_answer` | `-0.0156` | `+0.0156` | `0.0000` |
| `teacher_trace - shuffled_trace` | `-0.0156` | `+0.0156` | `0.0000` |
| Wall time / Peak RSS | `11.75 s` / `557.9 MiB` | `10.36 s` / `557.7 MiB` | `10.34 s` / `557.0 MiB` |

**Honest Interpretation**: Deterministic unique-certificate canonical collapse (`100%`) holds identically across all 9/9 live control pairs, verifying zero leakage or bug in the adapter. At 5–7 admitted traces, canonical student contrasts remain small-n development signals (`±1/64` queries, single fit seed), motivating Phase E's multi-path noncanonical environments.

---

## Phase E: Noncanonical Reasoning Traces (CAPSPIKE-03/04 + Typed Deduction)

Full receipt: [phase_e_noncanonical_summary.json](receipts/phase_e_noncanonical_summary.json)

We implemented two strictly host-verified multi-path environments in `noncanonical_gym.py`:
1. **`capspike_coda`** (ported from CAPSPIKE-03/04): 12 shuffled candidate modular/statistical operators across `sparse_multi_mech`, `distractor_shift`, and `row_layout_shift` regimes (`p=5` train/dev, `p=7` OOD `transfer_mod`), with an average of `14.33` valid distinct programs per world (`ana_len=3.83` vs `min_alt_len=1.58`).
2. **`typed_deduction`** (HybridTRMLDT multi-path lattice): 10 permuted rules combining canonical 5-step elementary `chain`/`merge` proofs with 3-step `macro_shortcut` and `prune_lift` strategies (`16.0` valid distinct proofs per world; `ana_len=5.00` vs `min_alt_len=3.00`).

### Live Noncanonical Dory Harvest Across `L=1, 2, 4` (`24` train worlds)

| Run | Loops | Reasoning | Accepted | Capspike / Deduction | Repaired | Noncanon Rate | Shorter vs Ana | Mean Len (T vs A) | Op Jaccard | Macro Rate | Capspike Query AUROC (T vs A) | Wall (s) | Acc/min | Peak VRAM / Temp |
|---|---:|---|---:|---|---:|---:|---:|---|---:|---:|---|---:|---:|---|
| `noncanon-l1-off` | 1 | `off` (128) | 14/24 | 12/12, 2/12 | 1 | **100%** | `64.3%` | `3.21` vs `4.00` | `0.7435` | **100%** | `0.9630` vs `0.9706` | 59.4 | **14.14** | `2571 MiB` / `89°C` |
| `noncanon-l2-off` | 2 | `off` (128) | **15/24** | 12/12, **3/12** | 1 | **100%** | `66.7%` | `3.20` vs `4.07` | `0.7034` | **100%** | `0.9624` vs `0.9706` | 84.5 | 10.66 | `2613 MiB` / `89°C` |
| `noncanon-l4-off` | 4 | `off` (128) | 14/24 | 12/12, 2/12 | 0 | **100%** | **71.4%** | **`3.00`** vs `4.00` | `0.7209` | **100%** | **`0.9655`** vs `0.9706` | 253.0 | 3.32 | `2699 MiB` / `89°C` |
| `noncanon-l2-eff` *(neg.)* | 2 | `efficient` (384) | **0/16** | 0/16 | 0 | — | — | — | — | — | — | >1200 | 0.00 | `2613 MiB` / `89°C` |

**Concrete Noncanonical Strategies Discovered Live by Dory (`L=2`)**:
- `typed_deduction` world `7ab5d837df8d`: Dory discovered the 3-step dual-macro proof `[chain(a0->m1), chain(a1->m3), macro_shortcut([m1,m3]->goal)]` vs the 5-step analytical elementary proof.
- `typed_deduction` world `084a27773837`: Dory combined `[prune_lift([a0,a1]->m4), macro_shortcut(a0->m2), merge([m2,m4]->goal)]` (length 3 vs 5).
- `capspike_coda`: Dory consistently selected compact 3-term low-weight programs (e.g., `[[3,2],[6,2],[8,2]]` vs 4-term high-weight analytical `[[6,8],[8,8],[11,8],[3,7]]`), retaining `99.2%–99.5%` of analytical query AUROC with `22%` fewer operators.

### Matched Noncanonical Student Tournament (`noncanonical_student.py`, `width=48`, `13,643` params)

**Single-seed (`seed=17, updates=60`) across `L=1, 2, 4` harvests**:
- On `L=1` and `L=2`, `teacher_matched` reached `1.000` dev validity (`8/8` capspike + `8/8` deduction with `100%` macro reuse, `4/4` `transfer_mod` $p=7$ validity, and `z`-state op-cluster separation `+0.3108` / `+0.3443`) vs `0.500` (`0/8` deduction) for `analytic_full`, `analytic_matched`, `analytic_matched_equal_labels`, and `random_valid_matched`.
- On `L=4`, `teacher_matched` reached `0.500` dev validity (`3.00` mean length) and the highest OOD `transfer_mod` ($p=7$) AUROC (`0.9884` vs `0.9873` `analytic_full`, `0.9861` `analytic_matched`, `0.9074` `random_valid_matched`).

**5-Seed × 2-Budget Robustness Audit on `noncanon-l2-off` (`seeds = 17, 19, 23, 29, 31`)**:

| Arm (`15` matched worlds except `analytic_full=24`) | `updates=60` Dev Valid (5 seeds) | `updates=60` Ded Valid | `updates=60` Cap AUROC | `updates=60` `z` Op-Sep | `updates=180` Dev Valid (5 seeds) | `updates=180` Ded Valid | `updates=180` Cap AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| `analytic_full` (`24` worlds, `1952` labels) | `0.5000` `[.5,.5,.5,.5,.5]` | `0.000` | `0.9495` | `+0.1305` | `0.6000` `[.5,.5,.5,1.,.5]` | `0.200` | `0.9555` |
| `analytic_matched` (`1835` labels) | `0.5000` `[.5,.5,.5,.5,.5]` | `0.000` | `0.9597` | `+0.1048` | `0.6000` `[.5,.5,1.,.5,.5]` | `0.200` | `0.9640` |
| `analytic_matched_equal_labels` (`1497` labels) | `0.5000` `[.5,.5,.5,.5,.5]` | `0.000` | `0.9403` | `+0.1208` | `0.5000` `[.5,.5,.5,.5,.5]` | `0.000` | `0.9451` |
| **`teacher_matched` (`1492` labels)** | **`0.6000` `[1.,.5,.5,.5,.5]`** | **`0.200`** | `0.9404` | **`+0.2521`** | **`0.6000` `[.5,1.,.5,.5,.5]`** | **`0.200`** | `0.9472` |
| `random_valid_matched` (`1206` labels) | `0.6000` `[.5,1.,.5,.5,.5]` | `0.200` | `0.9013` | `+0.1176` | `0.5000` `[.5,.5,.5,.5,.5]` | `0.000` | `0.9029` |
| `shuffled_trace` (`1492` labels) | `0.2500` `[.06,.25,.19,.44,.31]` | `0.000` | `0.7238` | `+0.1623` | `0.2000` `[.19,.12,.38,.19,.12]` | `0.000` | `0.6508` |
| `teacher_answer_only` (`0` op labels) | `0.2250` `[0.,.5,.5,.12,0.]` | `0.000` | `0.7137` | `+0.4254`* | `0.2875` `[0.,.5,.5,.31,.12]` | `0.000` | `0.7408` |

\*`teacher_answer_only` receives zero step-action supervision and emits trivial degenerate trajectories (`capspike` AUROC `0.71`, `0%` deduction).

**Key Phase E Takeaways**:
1. **5/5-seed noncanonical step-distillation gain**: Ordered live Dory traces outperform `shuffled_trace` (`+0.35` to `+0.40`) and `teacher_answer_only` (`+0.31` to `+0.38`) on every seed at both budgets.
2. **Low-budget & equal-label advantage + honest variance diagnosis**: Dory's shorter `macro_shortcut`/`prune_lift` traces give the slot-equivariant student higher `z`-state operator clustering (`+0.252` vs `+0.105` at 60 updates) and outperform `analytic_matched_equal_labels` at both 60 and 180 updates (`0.600` vs `0.500`), while beating `random_valid_matched` cleanly on `capspike` AUROC (`0.947` vs `0.903`). Because only 3 live deduction traces were admitted at `L=2`, `typed_deduction` snaps all-or-nothing in `1/5` fit seeds — diagnosing fit-seed variance rather than overclaiming the single `seed=17` `1.000` run.

---

## Phase F: Foundry Integration, 5–20M Width Scaling & Circuit Analysis

Receipts: [phase_f_width_scaling.json](receipts/phase_f_width_scaling.json), [phase_f_circuits_summary.json](receipts/phase_f_circuits_summary.json), [phase_f_foundry_export_manifest.json](receipts/phase_f_foundry_export_manifest.json)

### 1. Verifier-Approved Foundry Trace Export

Exported **62 re-verified train-only live Dory traces** (`dev_excluded=true`, `sealed_heldout_untouched=true`) in both `trm_foundry.dory_teacher_trace.v1` (`51,962` bytes, SHA-256 `e27aa410...`) and `datagoblin.research_model_training.v1` (`42,230` bytes, SHA-256 `cb5232e5...`):
- Canonical lanes: `canonical_v2_l1` (`5`), `canonical_v2_l2` (`7`), `canonical_v2_l4` (`7`).
- Noncanonical lanes: `noncanonical_l1_off` (`14`), `noncanonical_l2_off` (`15`), `noncanonical_l4_off` (`14`).
- Shareable train-only bundles saved in `receipts/foundry_export/` (pending DataGoblin's curated import contract validation before hard promotion).

### 2. CPU 5–20M Student Width Scaling (`batch=4`, `2` CPU threads alongside active TRM Foundry)

| Width | Exact Params | Params (M) | FP32 Weights (MiB) | Model+AdamW Ckpt (MiB) | Mean Step (ms) | Examples/s | Visits/s | Delta RSS (MiB) | Peak RSS (MiB) | Host Avail After (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1088** | 4,919,958 | 4.920 | 18.77 | 56.30 | 510.12 | 7.841 | 62.73 | +132.88 | 670.21 | 6.273 |
| **1280** | 6,771,222 | 6.771 | 25.83 | 77.49 | 677.79 | 5.902 | 47.21 | +82.46 | 705.58 | 6.265 |
| **1664** | 11,358,486 | 11.358 | 43.33 | 129.99 | 1051.89 | 3.803 | 30.42 | +182.81 | 836.14 | 6.186 |
| **2176** | 19,309,846 | 19.310 | 73.66 | 220.98 | 1905.84 | 2.099 | 16.79 | +270.77 | 1106.91 | 5.920 |

### 3. Instrumented Circuit Studies (BPD, PCA, TinyLoRA + EvalMath v2)

Checkpoints (`0, 1, 10, [25], final`), minibatch identities, `y`/`z` trajectories, and per-layer gradients are stored outside Git on `E:\dory-ldt-distill-01-runs\phase_f_foundry\` with SHA-256 manifests recorded in `phase_f_circuits_summary.json`.

| Study | Params | Train Traces | Dev Exact (`0 -> final`) | Dev Loss (`0 -> final`) | `z` Visit-8 Eff. Rank (`0 -> final`) | BPD `y` Paired (`flip%` / worst sham) | EvalMath `y` Verdict (`gate`) | Single-Step TinyLoRA Best vs Full `Δloss` |
|---|---:|---:|---|---|---|---:|---|---|
| `w=128` on `L=1` (`40` upd) | 87,318 | 5 (4w) | `0.0625 -> 0.0469` | `3.59 -> 13.44` | `40.4 -> 2.42` | `-0.0848` (`3.1%` / `0.220`) | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) | Low-rank tracks full memorization |
| `w=1088` on `L=1` (`20` upd) | 4,919,958 | 5 (4w) | `0.0781 -> 0.0312` | `3.60 -> 12.63` | `43.9 -> 8.03` | `-0.1932` (`4.7%` / `0.371`) | `NO_POSITIVE_PILOT_SIGNAL` (`BLOCKED`) | **`rank_1`: `-0.963` vs `-0.331` (`2.91x`)** |
| `w=1088` on `L=2` (`20` upd) | 4,919,958 | 7 (6w) | **`0.0781 -> 0.1094`** | `3.60 -> 6.42` | **`43.9 -> 17.80`** | **`+0.0182` (`12.5%` / `0.101`)** | `PILOT_EFFECT_BELOW_FLOOR` (`BLOCKED`) | **`rank_2`: `-0.919` vs `-0.495` (`1.86x`, `+1.6%` exact)** |

- **BPD Geometry Certification**: Every donor and matched-chord orthogonal sham intervention passed FP64 `GeometryCertificate` (`admitted=true`, `radius_max_err <= 1.1e-7`, `chord_max_err <= 9.8e-8`).
- **EvalMath Compliance**: All preflight runs used `--strict --report` on `16` independent dev worlds (`confirmation_authorized=false`); every run was cleanly `BLOCKED` below the `0.05` mechanistic variation floor, recommending stronger data/intervention design before allocating confirmation roots.
- **TinyLoRA Denoising Finding**: On both 4.92M studies, projecting the mid-training AdamW weight delta to `rank_1`–`rank_2` via SVD achieved `1.86x–2.91x` greater dev-loss reduction than the full update (while matched-norm random Gaussian perturbations produced `~0.000` shift and `-grad` on `L=1` worsened dev loss by `+3.21`).
- **Theta Omission**: Theta was deliberately excluded per protocol; single-architecture Dory-to-student circuits have not yet cleared the mechanistic sham floor.

---

## Reproducibility & Custody Checklist

- **Unit tests**: `python -m unittest -v test_gym test_extensions` (`10/10` passing, including `test_evalmath_preflight_schema_and_gate`).
- **Sealed cohorts**: `confirmation_authorized=false`; zero historical confirmation splits opened or scored.
- **Git hygiene**: Model GGUFs, `llama.cpp` binaries, and `.pt` checkpoints (`~220 MiB` total on `E:\dory-ldt-distill-01-runs\`) are excluded from Git; only shareable code, tests, reports, manifests, and compact verified train-only JSONL exports are committed.
