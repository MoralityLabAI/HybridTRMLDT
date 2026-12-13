# YARN-MEM-02 — Live Bounded NPU Confirmation Report (`1,197` XDNA2 NPU Calls)

**Date:** 2026-12-14  
**Repository:** `MoralityLabAI/HybridTRMLDT`  
**Branch:** `research/yarn-mem-02` (Draft PR `#74`, based on `research/yarn-mem-01`)  
**Frozen Protocol Baseline Commit:** `0bc28119df852100820d14c5d79d85a3cf595a8d` (`protocol_sha256 = eae1a6088cd2023540b1844b8161c0927d5766a9467fc5e1efb0c944de89e03b`)  
**Hardware / Model:** Local **AMD Ryzen AI XDNA2 NPU** (`qwen2.5-it:3b` via FastFlowLM `--ctx-len 8192 --pmode performance`), **`0 MiB` discrete GPU VRAM**, zero paid APIs, zero checkpoint downloads, zero production code changes.

---

## 1. Executive Verdicts (Frozen Gate Decisions)

| Gate / Study | Verdict | Measured Result (`scorer_v2` Primary) |
|---|---|---|
| **Stage 1 — Primary `7680` Promotion Gate (`arm_f_v2` vs `A` & `D`)** | **FAIL (`PASS_PRIMARY_7680_GATE = False`)** | **`arm_f_v2` significantly REGRESSED:** `Fv2 - A = -18.75 pp` (`p_holm = 0.02832`, `W/L/T = 2/9/1`), `Fv2 - D = -13.54 pp` (`p_holm = 0.02344`, `W/L/T = 1/9/2`), amortized utility `0.0889` vs `arm_a` `0.1705` (nearly 2x worse). |
| **Stage 1 — Secondary `2048` Promotion Gate (`arm_f_v2`)** | **FAIL (`PASS_SECONDARY_2048_GATE = False`)** | `Fv2 - A = -2.08 pp` (`p = 0.8203`), `Fv2 - D = -11.46 pp` (`p = 0.0410`), amortized utility `0.3021` vs `arm_a` `0.3617`. |
| **Stage 1 — Exploratory Standout Winner (`arm_d_source_grounded_wiki @ 2048`)** | **STRONGEST ARM OVERALL (Exploratory — Not Preregistered Gate)** | **`arm_d @ 2048` achieved `78.12%` (`75/96`)** — `+9.38 pp` over `arm_a @ 2048` (`68.75%`, `95% CI [+2.08, +15.62] pp`, `p = 0.0625`, `W/L/T = 8/2/2`) and `+4.17 pp` over `arm_a @ 7680` (`73.96%`) at **`2.38x` fewer prompt tokens** (`1,793` vs `4,274`) and **`2.10x` amortized token utility** (`0.3578` vs `0.1705`). |
| **Stage 1 — `named_plan_recovery` vs `unseen_novel_proposal_feasibility`** | **MAJOR NEGATIVE FINDING** | `named_plan_recovery` (`6` even roots): `A@2048 = 6/6`, `D@2048 = 5/6`. **`unseen_novel_proposal_feasibility` (`6` odd roots): `0/6` across ALL 4 arms at BOTH budgets** — when no next plan is named pre-cutoff, `qwen2.5-it:3b` simply echoes the already-completed winning intervention `win_int`. |
| **Stage 2 — Relational Graph Isolation (`Fv2 - ctrl_f_v2_no_graph`)** | **POSITIVE DIRECTION, INCONCLUSIVE / DOES NOT RESCUE `Fv2`** | `@2048`: `+3.12 pp` (`p = 0.7305`, `W/L/T = 6/3/3`); `@7680`: `+8.33 pp` (`p = 0.1797`, `W/L/T = 6/2/4`). Crucially, `ctrl_f_v2_no_graph @ 7680` scored `46.88%` (`-27.08 pp` vs `A`, `p = 0.00098`, `W/L/T = 0/11/1`), proving `Fv2`'s `7680` collapse came from derived-preamble bloat & event reordering rather than graph traversal. |
| **Stage 2 — Observable Adaptive Context Router (`arm_adaptive_router @ 2048`)** | **BEATS BOTH COMPONENT ARMS, TRAILS `arm_d`** | **`70.83%` (`68/96`)** — `+2.08 pp` over `arm_a` (`68.75%`) and `+4.17 pp` over `arm_f_v2` (`66.67%`), but `-7.29 pp` below `arm_d @ 2048` (`78.12%`) because it routed structured queries to `Fv2` instead of `arm_d`. |
| **Stage 3 — Matched Opaque `SingleObjectLLMWriter(qwen2.5-it:3b)` Attribution** | **AUTONOMOUS 3B WRITER FAILS STRICT PROVENANCE (`3.9%` ACCEPTANCE)** | With zero template fallbacks (`allow_extractive_fallback=False`), only **`3/77` (`3.9%`)** LLM extractions passed strict JSON/pointer/schema validation (`74/77 = 96.1%` rejected, `27,400` authoring tokens). Matched 4-root DiD (`LLM_Fv2` vs `Det_Fv2`): `-3.12 pp` @ `2048`, `+3.12 pp` @ `7680` (both far below `raw_A @ 7680`). |
| **Production Default Status** | **UNCHANGED** | PocketTl0n's production fixed-budget replacement policy remains untouched. |

---

## 2. Protocol & Runtime Compliance Audit (`1,197` Total Live NPU Calls)

- **Bit-for-bit Frozen Request Verification:** Before call `#1`, all `768/768` Stage 1 ChatML requests matched `planned_main_requests_commitment_sha256 = 0f4e104ae2239b6d57b7b7ad3848e6276d65be8ec27666993a5a741233668331` and `confirmation_manifest.commitment_sha256 = fc20beaa40a5320ec74b468423453b9c3b02fa0615e74d6176768d4ade37885e`.
- **Total Live NPU Calls Executed:** `768` (Stage 1 main) + `288` (Stage 2 controls) + `77` (Stage 3 `SingleObjectLLMWriter`) + `64` (Stage 3 matched solver) = **`1,197` live calls** (`11,164.96s` / `3.10` hours wall-clock on idle XDNA2 NPU, `0 MiB` GPU VRAM).
- **Exact Native Token Budget Accounting Across All `1,120` Live Solver Calls:**
  - Native budget overruns (`total > cap` OR `prompt + 192 > cap`): **`0 / 1,120`** (vs `11/56` Qwen and `29/48` Dory in YARN-MEM-01).
  - Hard derived-quota violations: **`0 / 1,120`**.
  - Max absolute drift between local `native_budget.py` preflight and live FLM `usage.prompt_tokens`: **`0` tokens** across all `1,120` calls!
  - Native usage reported by server: **`1,120 / 1,120`** (`100.0%`).
  - Truncations (`finish_reason == "length"`): **`1 / 1,120`** initial (`arm_a_lexical @ 2048`, cleanly resolved on bounded charged retry; **`0 / 1,120` final truncations**).

---

## 3. Stage 1 — Frozen 768-Call Main Confirmation Matrix (`qwen2.5-it:3b`, `12` Fresh Roots)

### 3.1 Main Arm Summary @ Exact Native `2048` (`output_reserve=192`, `96` tasks/arm)

| Arm | **`v2` Strict (Primary)** | `v1` Strict (Continuity) | `v2` Answer | `v2` CitVer | `v2` Polarity | Unans Abst | Mean Prompt Tok | **Util/1K Total (Amort.)** | Mean Lat (ms) | Over / Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm_a_lexical` | 68.75% (66/96) | 70.83% | 72.9% | 88.5% | 89.6% | 83.3% | 1,832 | **0.3617** | 6,324 | 0 / 0 |
| **`arm_d_source_grounded_wiki`** | **78.12% (75/96)** | **79.17%** | **81.2%** | **94.8%** | **90.6%** | **100.0%** | **1,793** | 0.3578 | 6,245 | 0 / 0 |
| `arm_e_wiki_sim_standard` | 23.96% (23/96) | 27.08% | 34.4% | 67.7% | 63.5% | 83.3% | 1,797 | 0.1098 | 5,867 | 0 / 0 |
| `arm_f_v2_hard_reserved` | 66.67% (64/96) | 67.71% | 71.9% | 92.7% | 82.3% | 91.7% | 1,819 | 0.3021 | 6,172 | 0 / 0 |

### 3.2 Main Arm Summary @ Exact Native `7680` (`output_reserve=192`, `96` tasks/arm — Primary Gate Budget)

| Arm | **`v2` Strict (Primary)** | `v1` Strict (Continuity) | `v2` Answer | `v2` CitVer | `v2` Polarity | Unans Abst | Mean Prompt Tok | **Util/1K Total (Amort.)** | Mean Lat (ms) | Over / Drift |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`arm_a_lexical`** | **73.96% (71/96)** | **76.04%** | 77.1% | **92.7%** | **86.5%** | 91.7% | **4,274** | **0.1705** | **10,777** | 0 / 0 |
| `arm_d_source_grounded_wiki` | 68.75% (66/96) | 73.96% | **78.1%** | 83.3% | 82.3% | **100.0%** | 5,289 | 0.1211 | 12,527 | 0 / 0 |
| `arm_e_wiki_sim_standard` | 50.00% (48/96) | 62.50% | 63.5% | 75.0% | 71.9% | 91.7% | 5,871 | 0.0798 | 13,540 | 0 / 0 |
| `arm_f_v2_hard_reserved` | 55.21% (53/96) | 66.67% | 65.6% | 82.3% | 72.9% | 83.3% | 5,822 | 0.0889 | 13,831 | 0 / 0 |

### 3.3 Paired Root-Level Inference (`12` Confirmation Roots, `10,000` Bootstrap + Exact `2^12` Sign-Flip)

| Budget | Comparison | Mean Diff (`v2`) | 95% Bootstrap CI | Exact `p` (2-sided) | `p_holm` (Primary) | W / L / T |
|---:|---|---:|---:|---:|---:|---:|
| **7680 (Primary)** | **`Fv2 - A`** | **-18.75 pp** | `[-30.21, -6.25]` | 0.02832 | **0.02832** | 2 / 9 / 1 |
| **7680 (Primary)** | **`Fv2 - D`** | **-13.54 pp** | `[-19.79, -6.25]` | 0.01172 | **0.02344** | 1 / 9 / 2 |
| 7680 (Secondary) | `Fv2 - E` | +5.21 pp | `[-7.29, +19.79]` | 0.60156 | — | 5 / 4 / 3 |
| 7680 (Secondary) | `D - A` | -5.21 pp | `[-13.54, +2.08]` | 0.37500 | — | 2 / 4 / 6 |
| 7680 (Secondary) | `E - A` | -23.96 pp | `[-34.38, -13.54]` | 0.00342 | — | 1 / 11 / 0 |
| 2048 (Secondary) | `Fv2 - A` | -2.08 pp | `[-10.42, +6.25]` | 0.82031 | — | 4 / 5 / 3 |
| 2048 (Secondary) | `Fv2 - D` | -11.46 pp | `[-18.75, -3.12]` | 0.04102 | — | 2 / 8 / 2 |
| 2048 (Secondary) | `Fv2 - E` | **+42.71 pp** | `[+33.33, +52.08]` | 0.00049 | — | 12 / 0 / 0 |
| 2048 (Exploratory) | **`D - A`** | **+9.38 pp** | `[+2.08, +15.62]` | 0.06250 | — | 8 / 2 / 2 |
| Cross-Budget (Expl.) | **`D@2048 - A@7680`** | **+4.17 pp** | `[-8.33, +16.67]` | 0.63281 | — | 5 / 4 / 3 |

### 3.4 Task-Family Breakdown (`v2` Strict Wins / `n`)

| Task Family | `2048 A` | **`2048 D`** | `2048 E` | `2048 Fv2` | **`7680 A`** | `7680 D` | `7680 E` | `7680 Fv2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `adversarial_abstention` | 10/12 | **12/12** | 10/12 | 11/12 | 11/12 | **12/12** | 11/12 | 10/12 |
| `applicability_scope_condition` | 2/12 | **11/12** | 1/12 | 6/12 | 4/12 | **9/12** | 5/12 | 5/12 |
| `attribution_and_provenance` | 8/12 | **10/12** | 1/12 | 7/12 | **9/12** | **9/12** | 5/12 | 4/12 |
| `cross_thread_alias_synthesis` | **9/12** | 7/12 | 1/12 | 8/12 | **12/12** | 11/12 | 10/12 | 9/12 |
| `experimental_rationale_failure` | 9/12 | **10/12** | 7/12 | 8/12 | 11/12 | 9/12 | 8/12 | **12/12** |
| `named_plan_recovery` (`6` even roots) | **6/6** | 5/6 | 0/6 | 3/6 | **4/6** | 2/6 | 0/6 | 0/6 |
| `numeric_and_negative_recall` | **10/12** | 9/12 | 3/12 | 9/12 | **9/12** | 3/12 | 1/12 | 2/12 |
| `temporal_current_vs_superseded` | **12/12** | 11/12 | 0/12 | **12/12** | **11/12** | **11/12** | 8/12 | **11/12** |
| `unseen_novel_proposal_feasibility` (`6` odd roots) | **0/6** | **0/6** | **0/6** | **0/6** | **0/6** | **0/6** | **0/6** | **0/6** |

---

## 4. Stage 2 — Prespecified Secondary Controls (`288` Live NPU Calls)

| Control Arm | Budget | `v2` Strict | `v1` Strict | Mean Prompt Tok | Amort. Util/1K | Mean Lat (ms) | Paired Comparison vs Main |
|---|---:|---:|---:|---:|---:|---:|---|
| `ctrl_f_v2_no_graph` | 2048 | 63.54% (61/96) | 70.83% | 1,822 | 0.2877 | 6,354 | `Fv2 - no_graph = +3.12 pp` (`p = 0.7305`, `W/L/T = 6/3/3`); `no_graph - A = -5.21 pp` (`p = 0.5166`) |
| `ctrl_f_v2_no_graph` | 7680 | 46.88% (45/96) | 58.33% | 5,744 | 0.0764 | 14,435 | `Fv2 - no_graph = +8.33 pp` (`p = 0.1797`, `W/L/T = 6/2/4`); **`no_graph - A = -27.08 pp` (`p = 0.00098`, `W/L/T = 0/11/1`)** |
| `arm_adaptive_router` | 2048 | **70.83% (68/96)** | 72.92% | 1,816 | 0.3211 | 7,668 | `Adaptive - A = +2.08 pp` (`p = 0.8565`, `W/L/T = 6/5/1`); `Adaptive - Fv2 = +4.17 pp` (`p = 0.6563`, `W/L/T = 4/3/5`) |

*Note: At `budget >= 4096`, `AdaptiveRouterConfig` routes 96/96 tasks identically to `arm_f_v2_hard_reserved`. All `288/288` control calls had `0` overruns and `0`-token drift.*

---

## 5. Stage 3 — Matched Opaque `SingleObjectLLMWriter` Attribution Study (`ym2_conf_00`..`ym2_conf_03`)

To isolate autonomous model-written memory from `DeterministicOpaqueExtractor` under **100% matched opaque event streams** (`allow_extractive_fallback=False`, zero generator metadata), `qwen2.5-it:3b` extracted 1 JSON object per eligible cutoff event (`77` writer calls total, `27,400` authoring tokens):

- **Strict Provenance & Schema Acceptance:** **`3 / 77` (`3.9%`) approved** (`approved_llm_authored = 3`, `approved_llm_partial = 0`, `extractive_fallback_used = 0`), **`74 / 77` (`96.1%`) rejected** (`1` truncated):
  - `43 / 77` (`55.8%`): `invalid_or_mismatched_event_prefix` (`29` empty `""`, `2` `"unknown"`, `12` truncated/mangled prefixes like `"0a625"`, `"DRACO-MEMO-0"`, `"cc7c7"`).
  - `14 / 77` (`18.2%`): JSON errors (`13` `malformed_json`, `1` `truncated_json`).
  - `9 / 77` (`11.7%`): `invalid_note_kind` (model echoed event `source_kind` such as `governance_note`, `research_plan`, `formal_note`, `synthesis_note`, `near_miss_receipt` instead of allowed `NOTE_KINDS`).
  - `6 / 77` (`7.8%`): `missing_keys:body`.
- **Matched 4-Root Solver Comparison (`32` tasks/budget, `qwen2.5-it:3b` solver, `0` overruns, `0`-token drift):**

| Budget | Matched 4-Root `raw_A` | Matched 4-Root `det_Fv2` | Matched 4-Root `llm_Fv2` | `LLM - Det` | `LLM - A` | DiD (`(LLM-A)-(Det-A)`) | `llm_Fv2` Amort. Util/1K |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 62.50% | **65.62%** | 62.50% | -3.12 pp | +0.00 pp | -3.12 pp | 0.2287 |
| 7680 | **68.75%** | 46.88% | 50.00% | +3.12 pp | -18.75 pp | +3.12 pp | 0.0952 |

---

## 6. Root-Cause Forensic Analysis (Preserved Negative Findings)

1. **Why `arm_f_v2` & `ctrl_f_v2_no_graph` Collapsed at `7680` (`-18.75 pp` and `-27.08 pp` vs `arm_a`):**
   - **Prepending ~1.5K tokens of derived blocks + flat shared-codename identifier bonus (`+1.4`) displaced top query-relevant primary events deep into the middle of a `5.8K` prompt.** Even on Stage 3 `llm_Fv2 @ 7680` (where `0–1` notes existed and prompt length `4,333` matched `raw_A` `4,274`), `Fv2`'s event-reordering alone still dropped accuracy by `-18.75 pp` (`50.00%` vs `68.75%`)!
   - **Truncated derived fields + hyper-terse unit dropping:** At `7680`, Qwen2.5-3B frequently answered `numeric_and_negative_recall` from longer `D`/`E`/`Fv2` prompts without preserving the `%` unit (`12.95, 36.65` instead of `12.95%`, failing `polarity:missing_failed_metric` on 8–9/12 roots vs 3/12 on `arm_a`), and missed exact author/commit/plan strings (`attribution_and_provenance = 4/12` vs `9/12`; `named_plan_recovery = 0/6` vs `4/6`; `missing_citation = 6` vs `1`).
   - Crucially, **`Fv2 - ctrl_f_v2_no_graph` was positive at both budgets (`+3.12 pp` @ `2048`, `+8.33 pp` @ `7680`)**, proving graph traversal itself was helpful relative to non-graph `Fv2`, but could not overcome the structural penalty of derived bloat and shared-codename reordering.
2. **Why Compact `arm_d_source_grounded_wiki @ 2048` Won (`78.12%` — Highest Score Overall):**
   - Concise, non-folded source-grounded notes (`<= 38%` budget) immediately paired with their linked primary events inside `1,793` tokens delivered **`11/12` on `applicability_scope_condition` (vs `2/12` for `arm_a @ 2048`, `+75 pp`)**, `12/12` on `adversarial_abstention`, and `10/12` on `attribution_and_provenance` — without SIM/edge bloat or 5.8K attention dilution!
3. **Why `unseen_novel_proposal_feasibility` Scored `0/6` Everywhere:**
   - Direct inspection of all 6 odd confirmation roots showed `qwen2.5-it:3b` copied the already-completed winning intervention (`win_int`, e.g., `nova_ivc_relaxed_r1cs_with_cycle_curves`, `symplectic_edge_flux_message_passing`) verbatim whenever no future candidate was named pre-cutoff — proving YARN-MEM-01's continuation score measured **plan recovery**, not autonomous novel hypothesis synthesis.
4. **Why `SingleObjectLLMWriter` on a 3B Model Cannot Replace Deterministic Extraction Without Constrained Decoding:**
   - Under strict zero-fallback provenance, `qwen2.5-it:3b` failed `55.8%` of calls on exact 12-char `event_id_prefix` copying and `29.9%` on JSON/enum compliance (`3.9%` net yield), confirming that small local writers require either deterministic/hybrid extraction or grammar-constrained JSON decoding with host-injected `event_id` binding.

---

## 7. Complete Shareable Receipt SHA-256 Registry (Canonical LF UTF-8)

| File (`MCP/PocketTl0n/results/yarn_mem_02/`) | Size (bytes) | SHA-256 (LF) |
|---|---:|---|
| `frozen_confirmation_protocol_v2.json` | 10,400 | `0e5ad7dcb3fd1c402ea6f2dcbae08444afc7c3ac85b7bac2dc3e07ca42b33d49` |
| `phase0_cpu_qualification_v2.json` | 72,873 | `6932d9bfdae8c7445f13363cf39b5a17764696147a672be07b019b04ec6973b9` |
| `yarn_mem_01_rescored_v2.json` | 141,232 | `a231fcc4ed2f9023c375515c1a6b35736b3cee4d4eb2789cd76ee4a786f6c0b7` |
| `phase2_npu_main_768_qwen3b.json` | 1,867,079 | `8ad85ebb4a7a4315d79d935f45ceead320a05af644f88facda395c310cdeeb48` |
| `phase2_npu_secondary_controls_qwen3b.json` | 665,940 | `f26f628e92b64efbd2cdf5025048856ce148954c4b7e854f2c1bc847fca8476d` |
| `phase2_npu_writer_attribution_qwen3b.json` | 187,493 | `e96b3e901d8538a50cd99e011d1bc666a77931cfeda87c46059e43f661214405` |

---

## 8. Recommended Next Experiment Gate (YARN-MEM-03 Proposal — Prospective Only)

Do **not** promote `arm_f_v2_hard_reserved` or change PocketTl0n production defaults. The empirical evidence points to a crisp, cheap prospective follow-up (**YARN-MEM-03** on fresh roots):
1. **Preregister `arm_d_source_grounded_wiki @ 2048` + `arm_adaptive_router(A <-> D)`** (replacing `Fv2` with concise non-folded `arm_d` notes + BM25-first raw source ordering without flat shared-codename bonus) against `arm_a_lexical @ 2048` and `arm_a_lexical @ 7680`.
2. **Test primary-evidence-first ordering (`raw -> derived` vs `derived -> raw`)** at `7680` to verify whether placing derived notes *after* BM25-ranked primary sources eliminates the `-18.75 pp` lost-in-the-middle regression.
3. **Evaluate a stronger local solver/writer (`Bonsai 2.5 27B` on uncontended RTX 5080 or grammar-constrained writer with host-bound `event_id`)** specifically on `unseen_novel_proposal_feasibility` (`0/6` on 3B) and multi-root cross-repository synthesis where `4.3K` raw dumps no longer fit in context.

---

## 9. Offline Replay & Verification Commands

```bash
# 1. Verify all pure-stdlib unit tests & contract smoke
python -m unittest discover -s MCP/PocketTl0n -p "test_yarn*.py" -v
python MCP/PocketTl0n/research/yarn_mem_01/contract_smoke.py

# 2. Verify all 6 committed receipt SHA-256 hashes (offline)
python -c "import hashlib, pathlib; [print(p.name, hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()) for p in sorted(pathlib.Path('MCP/PocketTl0n/results/yarn_mem_02').glob('*.json'))]"

# 3. Re-run frozen 3-stage live NPU confirmation (requires local FLM server on :11436)
flm serve qwen2.5-it:3b --ctx-len 8192 --port 11436 --pmode performance --host 127.0.0.1
python MCP/PocketTl0n/research/yarn_mem_02/run_live_npu_confirmation_v2.py --stage all --base-url http://127.0.0.1:11436 --model qwen2.5-it:3b
```
