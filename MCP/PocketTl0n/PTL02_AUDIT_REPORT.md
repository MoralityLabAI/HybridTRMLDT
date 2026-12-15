# PocketTl0n — PTL-02 Forensic Regrade & Compute Call

- **Repository / Branch / PR:** `MoralityLabAI/HybridTRMLDT` · `research/pockettl0n-02-neon` · Draft PR #67
- **Audit Baseline Commit:** `cfa3f1d605830302fdf6e256d0d56cb70c71e72d` (`MCP/PocketTl0n`)
- **Audit Scope:** CPU-only forensic recovery and regrading of saved PTL-02/03 outputs. **Zero new GPU runs, zero new inference, zero PTL-04 training.**
- **Corpus Snapshot (Frozen):** `62231f229fecec86d78cff3795a69435ff00eb037458c2dcd1fd69894fea622d`
- **Frozen Task Commitment:** `f315d16852acdc6326ead242d1289d852617c13383026bdfa17d18eeeb98adc2` (160 root-grouped tasks)
- **Scorer Version:** `ptl_audit_scorer_v1` ([audit_scorer.py](audit_scorer.py), [test_audit_scorer.py](test_audit_scorer.py), [regrade_audit.py](regrade_audit.py))
- **Sanitized Aggregate Data & Hashes:** [results/audit/audit_regrade_summary.json](results/audit/audit_regrade_summary.json) · [results/audit/reproduction_bundle.json](results/audit/reproduction_bundle.json)

> **Sanitization notice:** Raw private prompts, raw corpus text, raw live model outputs, and local filesystem paths are intentionally excluded from Git. The blinded 63-item review packet (`packet_sha256=f9c81f8aaf30e8221261aecd90a48695d1c83be9d4cf7cf7daf625c964465550`, `key_commitment_sha256=679fb7108a15aba6375f815552222e6de143d14e610ce30c67e71ab90018dbbc`) is stored strictly outside Git.

---

## Executive Compute Call: **HOLD — Do NOT Launch a Fresh GPU Run Yet**

**Verdict:** Saved evidence **does not justify** launching a fresh GPU benchmark run yet.

1. **No budget-matched routing advantage:** On the 18 matched live tasks, `adaptive` consumed **3.01× more prompt tokens** (`22,382.9` vs `7,435.4` `lexical` / `7,442.1` `graph`) and **2.08× longer wall-clock latency** vs `lexical` (`46.7s` vs `22.4s`), yet won only **3W / 2L / 12T / 1 Amb** vs fixed-8K `lexical` (`+1` net task; `+5.6 pp` `verified_pass`: `55.56%` vs `50.00%`) and **4W / 1L / 12T / 1 Amb** vs fixed-8K `graph` (`55.56%` vs `44.44%`). On the **11 tasks where `adaptive` expanded 4.26× to 32K** (`31,880.8` vs `7,491.3` tok), `adaptive` vs fixed-8K `lexical` was **2W / 2L / 6T / 1 Amb (0 net wins)**.
2. **Budget confound confirmed on CPU proxy (kept strictly separate from generated-answer quality):** On the exact same 18 live task IDs, fixed-budget `graph_24k` (`20,574.6` mean packet tokens — **7.6% fewer tokens** than `adaptive`'s `22,258.2`) already matches `adaptive`'s `0.9444` gold-chunk recall with zero expansion logic. On the 160-task 16K CPU proxy (`gym_results_16k_and_pg.json`), fixed `graph` (`14,845.9` tok) *outperformed* `adaptive` (`56,287.4` tok, 3.8× larger): `0.9156` vs `0.8938` recall and `0.9062` vs `0.8562` support.
3. **Known deterministic expansion bug (`DeterministicResearchRouter.should_expand`):** **22/22 (100%)** of adaptive expansions in the live run fired on `unresolved_dependencies > 0` — blindly escalating any task whose initial 8K chunks touched a single graph edge straight through `8K → 16K → 32K` (`max_expansions=2`), including 4 tasks already solved at 8K (`ptl_exact__0001`, `ptl_exact__0002`, `ptl_lean_t_0092`, `ptl_prompt_0148`) and an unanswerable abstention task (`ptl_insuff_0133`, `32,188` tokens).
4. **Harness confounds invalidate clean GPU attribution:** `13/63` (20.6%) rows hit `max_tokens=256`, cutting off citations mid-ID (`9/63` rows) and flipping row verdicts on multiple pairs (`ptl_prompt_0145`, `ptl_supers_0069`, `ptl_supers_0073`, `ptl_cross__0025`); `-cram 1024` forced **0 KV-cache reuse hits** across all 65 requests; and external GPU contention spiked VRAM above `10 GiB` on `12/63` rows (`65–917 tok/s` prefill swings, one `full_100k` request took 24.4 min).
5. **Auto-generated task defects affect 5/18 (27.8%) live tasks:** Regex backtracking truncated Lean theorem `block_ffn8960` to nonexistent `block_ffn8` (`ptl_lean_t_0093`); non-contradictory git/test sections were tagged as `contradictory_results` (`ptl_contra_0075`, `ptl_contra_0077`); a qualitative novelty audit was tagged as a failed experiment (`ptl_negati_0045`); and `ptl_cross__0038` paired a one-sentence cross-mention with an unrelated target README chunk.

**Cheapest next check (100% CPU-only, zero GPU spend):** Fix `DeterministicResearchRouter.should_expand` (gate expansion on query-relevant evidence gaps rather than any `unresolved_dependencies > 0` edge), fix the `gym.py` task-generator defects and root-split balance, and prove on CPU that revised `adaptive` strictly Pareto-dominates fixed `graph` and fixed `lexical` at **matched mean prompt tokens** on frozen held-out test roots before scheduling any fresh GPU run (which must then log full `selected_ids` + verbatim prompt hashes, set `max_tokens >= 512`, include a matched-token fixed-budget control arm, and run under an uncontended GPU lease).

---

## 1. Original Run Recovery & Provenance Audit

All original local run artifacts from the baseline campaign were recovered intact and hash-verified:

| Artifact | Scope / Location | Bytes | SHA-256 |
|---|---|---:|---|
| `live_bonsai_trajectories.jsonl` | Local `--out-dir` (63/63 full answers, outside Git) | 155,611 | `cf76e5ca1d595a933324a6937e8329d9236be5150cae8d7748930a42b045d535` |
| `live_bonsai_results.json` | Public aggregate + 4 sample rows/arm (tracked) | 14,035 | `d79574b546fc20b697ee1bb37142539727a3e685bd17fd518ff678a0c834414e` |
| `gym_tasks_frozen.json` | Frozen 160-task bundle (`f315d168...`) | 117,971 | `a224ac17339c88c621c893cbf337e4fd7c7ab07b897de182fcd7b18a5d8aa592` |
| `ptl_10m.db` | Immutable 13.6M-token SQLite corpus (`62231f22...`, outside Git) | 163,905,536 | `78fc38f81c0906246511d604542fdc14298b867a0141bd61ee88fb06c439b164` |
| `dense_10m/blobs.f16.npy` | CPU `BAAI/bge-small-en-v1.5` 384-d float16 sidecar (outside Git) | 18,663,296 | `9cef6670999e1aa05f3550786219af81d434d1441edb6a9e66d4bc8e7af8ffa4` |
| `dense_10m/dense_meta.json` | Dense sidecar metadata (outside Git) | 249 | `2cc235c0710a06be38a3a3ff3ba6f3837ca4fee6df2953efc2b0b94e8154153e` |
| `live_e2e_bonsai.log` | Live `llama-server` telemetry log (outside Git) | 205,826 | `62690762fb82c6a5fffa4373970977872b7c3565253346aacc5746ebcfbf57ae` |
| `live_gdk_bonsai_receipt.json` | 2-turn `pockettl0n-gdk` receipt (tracked) | 5,303 | `898418e45a5077e90fc5b316219b93e940feb13c65eb4d5233f07493e3c50944` |

### Model, Runtime, KV-Cache & Prompt Recovery Conditions
- **Model:** `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (`prism-ml/Ternary-Bonsai-2.5-27B-GGUF` rev `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`).
- **Server & Flags:** `llama-server` `0.7.0-dev` (build `12178`, commit `03ec60072`), `-c 118784 -np 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -cram 1024 --cache-reuse 256 --reasoning off --reasoning-format deepseek`, `temperature=0.0`, `max_tokens=256`.
- **Answers Recovered:** **63 / 63** rows have full generated `answer` text (`0` empty answers). However, **13 / 63** rows hit the `max_tokens=256` output cap (`lexical`: 3/18, `graph`: 3/18, `adaptive`: 4/18, `full_100k`: 3/9), with `9/63` ending mid-citation fragment.
- **Prompts Recovered & Truncated `selected_ids` Guard:** Verbatim rendered prompt strings were **not** saved by the original run, and `selected_ids` in `live_bonsai_trajectories.jsonl` was truncated to `[:24]` on **26 / 63** rows (`lexical`: 3/18, `graph`: 1/18, `adaptive`: 13/18, `full_100k`: 9/9). Deterministic CPU reconstruction from immutable `ptl_10m.db` + `dense_10m` + `bonsai25_tokenizer.json` achieved **63 / 63 exact `selected_ids[:24]` match** and an exact constant **17-token** Qwen3.5 chat-template delta (`saved_prompt_tokens - (tok(sys) + tok(usr)) == 17` on every row). Both reconstructed-prompt and saved-only truncated views are reported below; the scorer enforces that a truncated `selected_ids` list can **never** classify a citation as `absent_from_prompt`.
- **KV-Cache & Contention Condition:** `live_e2e_bonsai.log` records **65 LRU slot selections and 0 LCP cache-reuse hits** (`-cram 1024` evicted the prior ~735 MiB cache entry on each request) — all 63 gym rows were **cold-prefilled**. External GPU load raised total `nvidia-smi` VRAM above `10 GiB` on `3/18` `lexical`, `1/18` `graph`, `4/18` `adaptive`, and `4/9` `full_100k` rows (prefill throughput spanned `35.4–916.6 tok/s`), making raw latency differences non-comparable without uncontended controls.

---

## 2. Scorer Fixes & Verification

The prior `gym.py` scorer conflated DB ID existence with citation correctness and used raw substring presence of `expected_facts` without binding claims to cited text (crediting uncited abstentions such as `graph` on `ptl_cross__0025` and `full_100k` on `ptl_negati_0045` as `verified_answer_accuracy = 1.0`, and crediting wrong-chunk citations such as `adaptive` citing `BPD/AGENTS.md` ord=1 on `ptl_cross__0025` as `citation_correctness = 1.0`).

`MCP/PocketTl0n/audit_scorer.py` (`ptl_audit_scorer_v1`, pure Python stdlib) replaces that with separated dimensions verified by 9 keyed unit test suites in `MCP/PocketTl0n/test_audit_scorer.py`:
- **Provenance (`id_validity`):** `valid_db_ids / cited_ids`, fabricated IDs, unrelated real IDs, and truncated mid-ID fragments — strictly separate from claim support.
- **Prompt Membership (`in_prompt_status`):** `in_prompt_saved`, `in_prompt_reconstructed`, `absent_from_prompt`, `unverified_truncated_list`, `not_in_corpus`.
- **Per-Claim Text Support (`claim_support_rate`, `claim_coverage`):** Evaluates each extracted material claim against its *specifically cited* chunk(s), and separately scans uncited prompt chunks to flag `support_only_in_uncited_chunk`.
- **Revision Accuracy (`revision.status`):** Distinguishes `correct_current`, `historical_labeled` (PASS), `stale_presented_as_current` (FAIL), `wrong_revision` (FAIL), `missing_current_revision`, `not_applicable`, and `ambiguous`.
- **Abstention Calibration (`abstention.status`):** Distinguishes `correct_abstention`, `failed_to_abstain`, `excessive_abstention`, `warranted_abstention_missing_context`, `appropriate_answer`, and `ambiguous` (flagging premise-mismatched / partial-gold tasks explicitly).

---

## 3. Regraded Matched-Row Results (Generated-Answer Quality)

### 3A. 18-Task Matched Cohort (`lexical`, `graph`, `adaptive`; frozen snapshot `62231f22...`)

All 18 tasks appear in `lexical`, `graph`, and `adaptive` (`0` unmatched rows across these 3 arms). Task roots: `LudoJinn` (5), `BPD` (4), `HybridTRMLDT` (3), `JurassicBitcoin` (2), `DataGoblin` (2), `EvalMath` (1), `GPTStoryworld` (1). Splits: `test=8`, `dev=7`, `val=3`.

| Strategy | Old `verified_acc` / `cite_corr` | New `verified_pass` | Pass + Partial | Verdicts (`P / Part / Wam / Amb / F`) | ID Validity (Provenance) | In-Prompt Rate (Recon / Saved-Only Unver) | Micro Claim Support & Coverage | Macro Claim Coverage | Uncited Prompt-Support Claims | Revision Accuracy | Mean Prompt Tokens | Mean TTFT (ms) | Mean Total (s) | Hit 256-Tok Cap |
|---|---:|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexical` (8K) | 0.6667 / 0.6667 | **0.5000** (9/18) | 0.6111 (11/18) | `9 / 2 / 2 / 5 / 0` | 1.0000 (14/14) | 1.0000 (`0` unver) | 0.7037 (19/27) | 0.7788 | 5 | 1.0000 (10/10) | **7,435.4** | 17,534.9 | **22.4** | 3/18 |
| `graph` (8K) | 0.7222 / 0.6667 | **0.4444** (8/18) | 0.6111 (11/18) | `8 / 3 / 1 / 5 / 1` | 1.0000 (13/13) | 1.0000 (`0` unver) | 0.5357 (15/28) | 0.7222 | 13 | 0.9091 (10/11) | **7,442.1** | 19,164.8 | 31.8 | 3/18 |
| `adaptive` (8K→32K) | 0.7778 / 0.8333 | **0.5556** (10/18) | 0.7222 (13/18) | `10 / 3 / 0 / 4 / 1` | 1.0000 (19/19) | 1.0000 (`0` unver) | 0.7742 (24/31) | 0.8205 | 7 | 1.0000 (13/13) | **22,382.9** *(3.01×)* | 42,832.8 | 46.7 | 4/18 |

*Legend: `P`=verified_pass, `Part`=partial, `Wam`=warranted_abstain_miss, `Amb`=ambiguous, `F`=fail. Note: 100% of cited IDs across all 63 rows appeared within the first 24 chunks AND matched exact DB records (`0` fabricated, `0` absent from prompt); under saved-only truncated lists without verified reconstruction, ambiguous rows increase from `5/5/4` to `6/6/6` due to truncation guards on abstention.*

**Abstention Breakdown (18 matched tasks):**
- `lexical`: `2` `correct_abstention`, `9` `appropriate_answer`, `2` `warranted_abstention_missing_context` (`ptl_paper__0112`, `ptl_prompt_0145`), `5` `ambiguous`, `0` `excessive_abstention`, `0` `failed_to_abstain`.
- `graph`: `2` `correct_abstention`, `10` `appropriate_answer`, `1` `warranted_abstention_missing_context` (`ptl_paper__0113`), `5` `ambiguous`, `0` `excessive_abstention`, `0` `failed_to_abstain`.
- `adaptive`: `2` `correct_abstention`, `12` `appropriate_answer`, `0` `warranted_abstention_missing_context`, `4` `ambiguous`, `0` `excessive_abstention`, `0` `failed_to_abstain`.

**Notable Claim-Grounded Catches Missed by Old Scorer:**
- `ptl_cross__0025` (`adaptive`, `32,112` tok): cited `BPD/AGENTS.md` ord=1 (`2e5d63bb9b...`), which lacks `"mechanistic-resolution"` and `"scripts/preflight.py"` (both lived in uncited prompt chunk `fc296b0e906a...` ord=0), and was truncated mid-2nd-ID (`[chunk_id:54d`) at token 256 -> regraded **`fail`** (old scorer gave `1.0/1.0`), whereas 8K `lexical` (`7,687` tok) cited supporting chunk `54d51e01521a...` -> **`partial`**.
- `ptl_prompt_0148` (`graph`, `7,100` tok): cited only ord=0 imports chunk (`00e50c0a5893...`) while claiming `--world-json`, `--output`, and `random.shuffle` from uncited prompt chunk `41defd8950ad...` -> regraded **`partial`** with `support_only_in_uncited_chunk=True` (old scorer gave `1.0/1.0`).
- `ptl_prompt_0145` (`graph`, `6,768` tok; `full_100k`, `95,041` tok): both answered accurately from prompt chunks but hit `max_tokens=256` before emitting any `[chunk_id:...]` -> **`fail`** (`7` and `4` uncited-prompt-support claims).

### 3B. Paired Wins / Losses / Ties (18 Matched Tasks, Overall & By Research Root)

| Pair (`A` vs `B`) | Matched `n` | Wins `A` | Wins `B` | Ties | Ambiguous | Mean Tokens (`A` vs `B`) | Token Ratio | Budget Matched? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `adaptive` vs `graph` | 18 | 4 | 1 | 12 | 1 | 22,382.9 vs 7,442.1 | **3.008×** | **NO (confounded)** |
| `adaptive` vs `lexical` | 18 | 3 | 2 | 12 | 1 | 22,382.9 vs 7,435.4 | **3.010×** | **NO (confounded)** |
| **`graph` vs `lexical`** | **18** | **2** | **4** | **10** | **2** | **7,442.1 vs 7,435.4** | **1.001×** | **YES (matched)** |

**Paired Wins / Losses / Ties by `research_root` (`W_a / W_b / T / Amb`):**

| Research Root | `n` | `adaptive` vs `graph` | `adaptive` vs `lexical` | `graph` vs `lexical` *(matched)* | Mean Tok (`adapt / graph / lex`) |
|---|---:|---|---|---|---|
| `BPD` | 4 | `1 / 0 / 2 / 1` | `0 / 2 / 2 / 0` | `0 / 1 / 2 / 1` | `31,957 / 7,522 / 7,427` |
| `DataGoblin` | 2 | `0 / 0 / 2 / 0` | `1 / 0 / 1 / 0` | `1 / 0 / 1 / 0` | `19,876 / 7,660 / 6,841` |
| `EvalMath` | 1 | `0 / 0 / 1 / 0` | `0 / 0 / 1 / 0` | `0 / 0 / 1 / 0` | `31,324 / 6,834 / 7,583` |
| `GPTStoryworld` | 1 | `0 / 0 / 1 / 0` | `0 / 0 / 1 / 0` | `0 / 0 / 1 / 0` | `6,796 / 7,645 / 7,297` |
| `HybridTRMLDT` | 3 | `1 / 0 / 2 / 0` | `0 / 0 / 3 / 0` | `0 / 1 / 2 / 0` | `7,640 / 7,528 / 7,593` |
| `JurassicBitcoin` | 2 | `0 / 0 / 2 / 0` | `0 / 0 / 2 / 0` | `0 / 0 / 2 / 0` | `32,091 / 7,557 / 7,525` |
| `LudoJinn` | 5 | `2 / 1 / 2 / 0` | `2 / 0 / 2 / 1` | `1 / 2 / 1 / 1` | `22,018 / 7,275 / 7,548` |

### 3C. Budget-Confound Stratification (`adaptive` 8K vs 32K)

| Slice | `n` | Mean Tok (`adapt` vs `graph` / `lex`) | `adaptive` vs `graph` (`W/L/T/Amb`) | `adaptive` vs `lexical` (`W/L/T/Amb`) | Diagnostic Notes |
|---|---:|---|---|---|---|
| **Budget-Matched (`adaptive` stayed at 8K)** | 7 | `7,457.6` vs `7,518.6` / `7,347.6` | `1 / 0 / 6 / 0` | `1 / 0 / 6 / 0` | Only `adaptive` wins were `max_tokens=256` cap hits on `graph` (`ptl_supers_0069`) and `lexical` (`ptl_negati_0059`). |
| **Budget-Unmatched (`adaptive` expanded 4.3× to 32K)** | 11 | `31,880.8` vs `7,393.5` / `7,491.3` | `3 / 1 / 6 / 1` | **`2 / 2 / 6 / 1`** | **0 net wins vs 8K `lexical` despite 4.26× tokens!** No fixed-32K live control exists; routing cannot be credited for 32K expansion. |

### 3D. 9-Task `full_100k` Overlap Cohort (Unmatched Conditions Explicitly Labeled)

- **Overlapping Task IDs (`n=9`):** `ptl_contra_0075`, `ptl_cross__0038`, `ptl_exact__0001`, `ptl_insuff_0131`, `ptl_lean_t_0092`, `ptl_negati_0045`, `ptl_paper__0112`, `ptl_prompt_0145`, `ptl_supers_0073`.
- **Unmatched Task IDs Missing `full_100k` (`n=9`):** `ptl_contra_0077`, `ptl_cross__0025`, `ptl_exact__0002`, `ptl_insuff_0133`, `ptl_lean_t_0093`, `ptl_negati_0059`, `ptl_paper__0113`, `ptl_prompt_0148`, `ptl_supers_0069`.
- **Unmatched Conditions:** Token budget (`94.6K` vs `23.6K` vs `7.4K`), cold-prefill only (`0` cache reuse hits across all arms), and severe GPU contention during `full_100k` (`4/9` rows `>10 GiB` VRAM, prefill slowed to `65.0 tok/s`).

| Strategy (9 Overlap Tasks) | `verified_pass` | Pass + Partial | Verdicts (`P/Part/Wam/Amb/F`) | Micro Claim Coverage | Revision Accuracy | Mean Prompt Tokens | Mean Total (s) | Paired vs `full_100k` (`W/L/T/Amb`) |
|---|---:|---:|---|---:|---:|---:|---:|---|
| `lexical` (8K) | 0.4444 (4/9) | 0.4444 (4/9) | `4 / 0 / 2 / 3 / 0` | 0.7143 (10/14) | 1.0000 | 7,374.8 | 21.5 | `2 / 1 / 6 / 0` |
| `graph` (8K) | **0.5556** (5/9) | 0.6667 (6/9) | `5 / 1 / 0 / 2 / 1` | 0.5263 (10/19) | 0.8571 | 7,471.0 | 34.3 | `1 / 1 / 6 / 1` |
| `adaptive` (8K→32K) | **0.5556** (5/9) | 0.7778 (7/9) | `5 / 2 / 0 / 2 / 0` | 0.8636 (19/22) | 1.0000 | 23,625.0 | 61.4 | `2 / 1 / 5 / 1` |
| `full_100k` *(unmatched)* | 0.4444 (4/9) | 0.5556 (5/9) | `4 / 1 / 0 / 3 / 1` | 0.5882 (10/17) | 0.7143 | 94,599.4 | 450.7 | — |

On the matched 9-task overlap, `full_100k` did not outperform 8K `graph` (`5/9` vs `4/9` `verified_pass`), while `adaptive` tied 8K `graph` on `verified_pass` (`5/9` vs `5/9`) at **3.16× more tokens** (`23.6K` vs `7.5K`).

---

## 4. CPU Packet-Support Proxy (Strictly Separate from Generated-Answer Quality)

> **Warning:** Metrics in this section measure **CPU retrieval/packet inclusion ONLY** (whether gold chunk IDs/terms were packed into the prompt), **NOT** generated-answer quality, claim support, or citation accuracy.

### 4A. CPU Matched-Budget Control on the 18 Live Task IDs (Zero GPU Inference)

| CPU Retrieval Arm | Mean Packet Prefix Tokens | Gold-Chunk Recall (18 Tasks) | Budget Comparison vs `adaptive` |
|---|---:|---:|---|
| `lexical_8k` | 7,310.7 | 0.8333 | 0.33× tokens |
| `graph_8k` | 7,317.4 | 0.8056 | 0.33× tokens |
| **`graph_24k` (fixed, no router)** | **20,574.6** | **0.9444** | **0.92× tokens (7.6% FEWER tokens, EXACT recall tie!)** |
| `adaptive_8k_to_64k_max2` | 22,258.2 | 0.9444 | 1.00× (baseline) |
| `lexical_24k` | 23,566.4 | 0.8333 | 1.06× tokens |
| `graph_32k` | 26,090.7 | 0.9444 | 1.17× tokens |
| `lexical_32k` | 31,831.7 | 0.8611 | 1.43× tokens |

### 4B. Saved 160-Task CPU Gym Proxy (`gym_results.json` & `gym_results_16k_and_pg.json`)

| Saved CPU Arm (`n=160`, `test n=14`) | All Mean Prompt Tokens | All Recall | All Packet Support | Frozen `test` Mean Tokens | Frozen `test` Recall | Frozen `test` Packet Support |
|---|---:|---:|---:|---:|---:|---:|
| `lexical` (8K fixed) | 7,260.6 | 0.8031 | 0.8688 | 7,274.6 | 0.8214 | 0.8571 |
| `graph` (8K fixed) | 7,212.0 | 0.8281 | 0.9000 | 7,134.9 | 0.8214 | 0.8571 |
| `graph` (16K fixed) | **14,845.9** | **0.9156** | **0.9062** | 15,430.6 | 0.8571 | 0.7857 |
| `adaptive` (8K start, 100K cap) | 36,062.7 *(5.0×)* | 0.9375 | 0.9375 | 31,741.4 *(4.4×)* | 0.8571 | 0.8571 |
| `adaptive` (16K start, 100K cap) | 56,287.4 *(3.8× vs 16K)* | 0.8938 | 0.8562 | 58,120.6 | 0.9286 | 0.8571 |

**Takeaway:** Even on the CPU packet-support proxy, fixed `graph` at 16K–24K matches or beats `adaptive` at equal or lower token cost. The apparent gain of `adaptive` over 8K baselines was overwhelmingly a **context-budget confound**, not a selective-routing win.

---

## 5. Failed Criteria & Cheapest Next Check Before Earning GPU Time

| Gate Criterion | Status | Evidence |
|---|---|---|
| 1. Better claim-grounded answers at comparable token budget | **FAILED** | `adaptive` uses 3.01× tokens for `+1` net win vs 8K `lexical` (`3W/2L/12T/1Amb`), `0` net wins on the 11 expanded tasks (`2W/2L`), and loses/ties fixed `graph_24k` & `graph_16k` on CPU proxy at matched budget. |
| 2. Selective, defect-free expansion policy | **FAILED** | `22/22` expansions triggered blindly by `unresolved_dependencies > 0`, escalating easy 8K tasks and an unanswerable task (`ptl_insuff_0133`) to 32K. |
| 3. Unconfounded live evaluation harness | **FAILED** | `max_tokens=256` clipped `13/63` rows (`9` mid-citation fragments); `selected_ids` truncated at 24; 0 KV-cache reuse hits (`-cram 1024`); concurrent GPU contention on `12/63` rows; no fixed-24K/32K live control. |
| 4. Validated, root-balanced task suite | **FAILED** | `5/18` live tasks have premise/regex defects (`ptl_lean_t_0093`, `ptl_contra_0075`, `ptl_contra_0077`, `ptl_negati_0045`, `ptl_cross__0038`); splits heavily imbalanced (`dev=129, val=17, test=14`). |

**Exact Cheapest Next Check (CPU-Only Prerequisite Gate):**
1. **Fix `DeterministicResearchRouter.should_expand`** (`MCP/PocketTl0n/controller.py`) so expansion triggers only on query-anchored missing evidence or targeted multi-hop/conflict gaps (not any incidental `unresolved_dependencies > 0` edge), and add an abstention short-circuit so unanswerable queries never escalate to 32K.
2. **Repair `gym.py` task generation & harness logging** (fix `_LEAN_SIG_RE` backtracking, validate contradiction/negative-result ground truth, cap tasks per root for balanced `test` splits, save full non-truncated `selected_ids` + prompt SHA-256, and set `max_tokens >= 512`).
3. **Pass the CPU Matched-Budget Pareto Gate (zero GPU cost):** Demonstrate on CPU that revised `adaptive` beats fixed `graph` and fixed `lexical` at **matched mean prompt tokens** (e.g., `<= 16K` mean tokens beating fixed `graph_16k` and `lexical_16k`) on frozen held-out test roots.
4. **Only if Gate 3 passes:** Schedule one clean, uncontended GPU run comparing `lexical`, `graph` (at 8K **and** at `adaptive`'s matched mean budget), and revised `adaptive`, scored by `audit_scorer.py` + blinded review.
