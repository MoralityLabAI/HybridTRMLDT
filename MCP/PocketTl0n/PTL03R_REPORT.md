# PTL-03R — Query-Conditioned Research Memory & Fixed-Budget Context Repair

> [!IMPORTANT]
> **Metric Scope Warning:** All evaluation metrics reported in this campaign are **CPU evidence-support and retrieval proxies ONLY** — they are **NOT** generated-answer accuracy. Zero new GPU inference and zero PTL-04/controller training were executed. Original PTL-02 audit artifacts (`PTL02_AUDIT_REPORT.md`, `results/audit/*`) and the frozen 160-task gym (`gym.py`, `results/gym_tasks_frozen.json`, `results/gym_results*.json`, `results/live_bonsai_results.json`) are preserved untouched.

## Executive Summary & Compute Verdict

| Field | Value |
|---|---|
| **Formal Compute Verdict** | **`FIXED_BUDGET_BASELINE_WINS`** |
| **Adopted Default Policy** | **`fixed_budget_replacement`** (synced in `MCP/PocketTl0n/server.py` and `MCP/goose_gdk_app/src/bin/pockettl0n_gdk.rs`) |
| **Launch Next GPU Pilot Now?** | **No** (for dynamic context expansion; repaired fixed-budget retrieval matches or dominates dynamic expansion at matched tokens across 2K–32K) |
| **Pinned Audit Baseline** | `415a9d11df45251ab9ae42232e44327faa7c7111` (`MCP/PocketTl0n`) |
| **25-Repo Corpus Snapshot** | `fc8594b8b14525b0408da97675e5e4f2d960f540d158d97cfbff05291a87eeac` (`18,010` chunks, `16,870` unique blobs, `8,062,242` unique Bonsai tokens, `10,179` claims, `6,506` edges) |
| **Dense Sidecar (CPU)** | `BAAI/bge-small-en-v1.5` (`384`-d float16, `16,870` blobs, `max_seq_length=256`, `12.96 MB`) |
| **PTL-03R v2 Gym Commitment** | `59f8c4507601b7dc9fa7b65cf4f12e618eb9885248de7927f13ad18abf5b5984` (`220` tasks: `95` dev / `7` roots, `52` val / `3` roots, `73` test / `6` fresh unseen confirmation roots; `0` defects, zero split leakage) |
| **Frozen Controller Config** | `c0_default` (`sha256: e37c0f39bb495370e57b2b438e4e0629a67180a219cffc13b4da78d00872f4dd`, selected strictly on `dev → val`) |
| **CodeQL Repair** | Repaired `py/clear-text-logging-sensitive-data` at `MCP/PocketTl0n/corpus.py:866` at the root cause (no suppression) |

**Headline Findings (Frozen Confirmation Split — 6 Fresh Unseen Repositories, 73 Tasks):**

1. **Dynamic working-context expansion does NOT reliably beat repaired fixed-budget retrieval at matched token budgets.** At 8K base (`8,166.0` mean rendered tokens, `1.015×` matched budget), `search_before_expand` achieves `0.8898` root-grouped CPU claim support vs `0.8747` for matched fixed-budget `fixed_budget_replacement` (`delta = +0.0152`, `95% root bootstrap CI [0.0000, +0.0455]`, `W/L/T = 1/0/5` roots) and `cpu_utility` delta `+0.0118` (`95% CI [-0.0005, +0.0360]`, `W/L/T = 1/5/0` roots). At 4K, 16K, 24K, and 32K, `search_before_expand` ties `fixed_budget_replacement` identically on claim support (`0.8747`, `0.9201`, `0.9277`, `0.9428`).
2. **All genuine retrieval-frontier gains came from separating external CPU search, weighted lexical-dominant fusion, marginal-utility-per-token diversity packing, and 3-tier fixed-budget replacement — NOT from expanding context tiers.** At **4K tokens**, fixed-budget `fixed_budget_replacement` (`3,979.3` tok) reaches **`0.8747` claim support**, beating legacy 4K `fixed_graph` (`0.6738`) by **`+0.2009` (`95% CI [+0.0390, +0.3905]`, `W/L/T = 4/0/2`, irrelevant density `-0.1334`, `CI [-0.2291, -0.0609]`, `6/6` roots)**, beating 4K `fixed_lexical` (`0.7796`) by `+0.0951`, matching 8K `fixed_lexical` (`0.8724` at `8,079` tok) at **half the prompt tokens**, and beating legacy `adaptive_v1` (`0.8403` at `12,885` tok) by `+0.0344` at **`3.24×` fewer tokens**.
3. **Counterfactual routing on `dev` confirms why fixed-budget replacement dominates:** across `95` development tasks from the same observable state, `evict_and_replace` (targeted external CPU search + fixed-budget replacement) was optimal on **`58/95` (`61.1%`)** tasks, `stop` on `17/95` (`17.9%`), `provisionally_abstain` on `10/95` (`10.5%`), and `expand_working_context` on only **`10/95` (`10.5%`)**.
4. **Historical 160-task & 18-live-task verification confirms the exact same conclusion:** on the untouched PTL-02 160-task gym (`ptl_10m.db`), fixed-budget `marginal_utility_diversity` (`8,030` tok, `0` expansions) hits **`0.9514` per-task / `0.9343` root-grouped claim support** and `0.9444` gold recall, beating `adaptive_v1` (`0.9375` / `0.8936` at `20,317` tok — **`2.53×` more tokens**). On the 18 live-audited tasks, fixed-budget `marginal_utility_diversity` (`8,064` tok) matches `adaptive_v1` (`22,322` tok) identically on recall, claim support, and complete recovery (`0.9375`) at **`2.77×` fewer tokens** while lifting abstention accuracy from `0.8889` to `0.9444`.

---

## 1. Baseline Reproduction, Discrepancy Log & CodeQL Repair

Before modifying any controller logic, we reproduced the pinned baseline (`415a9d1`) on the untouched `ptl_10m.db` corpus and `results/gym_tasks_frozen.json` (receipt: [historical_160_comparison.json](results/ptl03r/historical_160_comparison.json)):

1. **Bit-exact `adaptive_v1` reproduction on the 18 live-audited PTL-02 tasks:** reproduced `22,258.22` mean prefix tokens (vs saved `22,258.2`), `0.9375` gold recall, and unconditional expansion triggered exclusively by raw graph edge counts (`unresolved_dependencies`).
2. **Legacy `pack_context_packet` premature `break`-on-oversized token waste:** on the 18 live-audited tasks, encountering a single oversized chunk halted packing via `break`, stranding fit-able subsequent chunks on:
   - **2K budget:** `18/18` tasks affected, `837.7` mean stranded tokens
   - **4K budget:** `18/18` tasks affected, `1,075.7` mean stranded tokens
   - **8K budget:** `17/18` tasks affected, `881.3` mean stranded tokens
3. **Original 160-task v1 gym premise & leakage defects:**
   - `9/20` Lean theorem tasks suffered regex identifier truncation (e.g., backtracking inside theorem names).
   - Cross-split mirrored-blob leakage: `975` shared blobs between `HybridTRMLDT` (`val`) and `LoopedTransformers` (`dev`); `179` between `BPD` and `LoopedTransformers`; `insufficient_evidence` tasks used repository names rather than canonical roots, leaking `LudoJinn`, `ECDSA_Lean`, and `JurassicBitcoin` across splits.
4. **Rust GDK permanent auto-pin-all defect:** `MCP/goose_gdk_app/src/bin/pockettl0n_gdk.rs` unconditionally appended every `selected_id` into `pinned_ids` after each attempt, permanently freezing low-utility initial candidates.
5. **SQLite FTS5 eager-blob-join bottleneck:** `ResearchIndex.lexical_search` joined `blobs.text` across all FTS5 `OR` hits before sorting and applying `LIMIT`, reading up to 18K blobs per query (`377 ms/query`). Deferring `JOIN blobs` via a `WITH top_hits` CTE in `MCP/PocketTl0n/store.py` preserved bit-identical BM25 ranking while slashing uncached `fixed_lexical` latency to `89.0 ms` mean (`85.8 ms` p50).
6. **CodeQL Alert Root Cause & Genuine Repair (`MCP/PocketTl0n/corpus.py:866`):**
   - **Root cause:** `sec_hit = has_secret_or_private_content(raw_text)` flowed into `exclusions["secret_types"][sec_hit]`, then into `build_receipt`, and was printed to stdout via `print(json.dumps(res["build_receipt"], indent=2))`, triggering `py/clear-text-logging-sensitive-data` (clear-text logging of local secret-category inventory).
   - **Repair (zero alert suppression):** converted the exclusion filter to a boolean guard incrementing an aggregate integer `exclusions["content_policy_excluded"]`, summarized as `excluded_files_total`, and added `_public_cli_receipt(...)` emitting only safe numeric/hash allowlist fields. Covered by regression test `test_01_codeql_corpus_cli_emits_no_secret_category_inventory` in `MCP/PocketTl0n/test_ptl03r.py`.

---

## 2. Versioned PTL-03R v2 Gym (Root-Grouped, Premise-Audited, Zero Leakage)

Implemented in [gym_v2.py](gym_v2.py) (`pockettl0n.research_memory_gym_tasks.v2`, manifest: [gym_v2_manifest.json](results/ptl03r/gym_v2_manifest.json)) without modifying `gym.py` or `results/gym_tasks_frozen.json`:

- **Whole-identifier Lean extraction (`_LEAN_DECL_V2_RE`):** eliminates regex backtracking truncation (`24/24` Lean tasks verified whole-identifier matches).
- **Strict premise auditing (`audit_task_premise`):** rejects generic metadata keys, requires explicit failure/falsification markers for negative results, rejects git/test false positives on contradictions (`100` weak candidates rejected), enforces explicit cross-repo textual references (`19` rejected) and same-split gold sets (`133` cross-split gold candidates rejected), and verifies exact substring absence in `blobs` for all `24/24` `insufficient_evidence` tasks. **Emitted premise defect rate: `0.0` (`0/220`).**
- **Union-Find common-root clustering (`16` independent roots across `25` repositories):**
  - Merged mirrored/shared-blob families: `BPD+HybridTRMLDT+LoopedTransformers` (`4` repos merged on `217` and `96` shared blobs), `LudoJinn` (`4` repos), `ECDSA_Lean` (`3` repos), `JurassicBitcoin` (`2` repos).
  - Identified **`8` fresh tier-3 independent roots** absent from PTL-02 `ptl_10m.db` and held out **`6` fresh independent confirmation roots** strictly into `test`:
    - **`dev` (95 tasks, 7 roots):** `BPD+HybridTRMLDT+LoopedTransformers`, `EvalMath`, `FurlingExperiments`, `JurassicBitcoin`, `ParamDecomp`, `SatsHedgeZero`, `TradeLayer-Rust`
    - **`val` (52 tasks, 3 roots):** `DataGoblin`, `ECDSA_Lean`, `LudoJinn`
    - **`test` confirmation (73 tasks, 6 fresh unseen roots):** `Compactification` (24), `ConstitutionalAlignment` (14), `RSITopology` (12), `PercolationInterp` (9), `ControlHarness` (8), `SelfModels` (6) — covering `9` families including `9` unanswerable tasks distributed across all `6` confirmation roots (`2, 2, 2, 1, 1, 1`).
- **Zero split leakage verified (`leakage_audit.passed == true`):** `0` root overlaps, `0` repo overlaps, `0` gold blob SHA-256 overlaps across `(dev, val)`, `(dev, test)`, and `(val, test)`.
- **Zero oracle leakage invariant:** all non-oracle policies receive `observable_task_input(task)` only (`query`, `task_id` — never gold IDs, expected facts, family labels, or `expect_abstain`); passing `oracle_gold_ids` to any non-oracle policy raises `ValueError`.

---

## 3. Context Packing Repair, Search-Before-Expansion & Dev→Val Selection

- **3-tier context packer (`pack_context_packet_v2` in [controller.py](controller.py)):**
  - Enforces strict retention classes: `mandatory` (user/session pins only), `protected` (verified material-claim supporting evidence, capped at `max_protected_chunks=6`), and `replaceable` (evictable candidates). Automatic permanent pinning of every retrieved chunk is removed across Python (`server.py`, `policies.py`) and Rust (`pockettl0n_gdk.rs`).
  - Replaces `break` with budget-aware skipping (`continue`) of oversized candidates; enforces exact rendered token budgets including XML wrappers, system instructions, conversation, query, and 17-token chat-template framing (**`0` budget overflows across all confirmation & historical runs**).
  - Tracks explicit `visible_spans` (`visible_char_start`, `visible_char_end`, `full_char_len`, `is_clipped`) on clipped chunks, evaluated strictly by `ResearchIndex.verify_citation(..., visible_char_span=...)` (`status="quote_clipped_outside_visible_span"` if hidden) and `audit_scorer.score_answer_row(..., visible_spans=...)`.
  - Deterministic fixed-budget eviction/replacement (`replace_low_value_evidence`) swaps only `replaceable` chunks on strict positive utility margin and never evicts `mandatory` chunks.
- **Search-before-expansion & 9 policies ([policies.py](policies.py)):**
  - Separates external CPU search budget (`max_search_ops=6`, `max_search_rounds=3`) from Bonsai working-context token budget.
  - Diagnoses observable query-specific gaps (missing symbols, named repos, file paths, measurements, superseded revision pairs, relevant dependencies, weak/redundant support) — never triggering expansion on raw graph-edge counts.
  - Supports bounded retrieval exhaustion and provisional abstention (`0.0` false abstentions on answerable tasks across `dev`, `val`, and `test`).
- **Strict `dev → val` config selection ([dev_val_selection_receipt.json](results/ptl03r/dev_val_selection_receipt.json)):**
  - Evaluated `7` principled `ControllerConfig` candidates strictly on `dev` (`95` tasks) and `val` (`52` tasks) without touching `test`.
  - Froze `c0_default` (`sha256=e37c0f39bb495370e57b2b438e4e0629a67180a219cffc13b4da78d00872f4dd`, `val_obj=0.8061`, `dev` claim support `0.9649`, `val` claim support `0.9069`, `0.0` false abstentions). Notably, on `val`, `search_before_expand` and `fixed_budget_replacement` achieved identical `0.8061` utility.

---

## 4. Frozen Confirmation Pareto Frontier (2K–32K) & Root-Level Bootstrap Uncertainty

All values below are **root-grouped aggregates across the 6 fresh unseen confirmation roots (`73` tasks: `64` answerable, `9` unanswerable)** from [pareto_frontier_confirmation.json](results/ptl03r/pareto_frontier_confirmation.json). Zero budget overflows occurred in any row.

### 4.1 Pareto Frontier Across 2K, 4K, 8K, 16K, 24K, and 32K Working-Context Budgets

| Budget | Policy | Claim Sup (CPU proxy) | Gold Recall | Complete Set | Curr Rev | Counterev | Abs Acc (PT F1) | False Abs | Irrel Density | Mean Tok | Replacements | Prefix Surv | CPU Util |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2,048** | `fixed_lexical` | 0.7127 | 0.7008 | 0.6889 | 0.7127 | 0.6214 | 0.9537 (0.875) | 0.0000 | 0.5172 | 1,954.5 | 0.00 | 1.0000 | 0.6839 |
| **2,048** | `fixed_hybrid` | 0.5582 | 0.5463 | 0.5305 | 0.5619 | 0.3107 | 0.9537 (0.889) | 0.0238 | 0.7121 | 1,957.3 | 0.00 | 1.0000 | 0.5606 |
| **2,048** | `fixed_graph` | 0.5881 | 0.5762 | 0.5605 | 0.5919 | 0.5512 | 0.9537 (0.875) | 0.0000 | 0.5951 | 1,962.3 | 0.00 | 1.0000 | 0.5784 |
| **2,048** | `adaptive_v1` | 0.6507 | 0.6388 | 0.6269 | 0.6507 | 0.6262 | 0.8620 (0.000) | 0.0000 | 0.5950 | 4,793.7 | 0.00 | 1.0000 | 0.5169 |
| **2,048** | `repaired_trigger_only` | 0.6633 | 0.6514 | 0.6395 | 0.6633 | 0.8762 | 0.9537 (0.875) | 0.0000 | 0.5896 | 3,177.3 | 0.00 | 0.9557 | 0.6326 |
| **2,048** | **`fixed_budget_replacement`** | **0.7683** | **0.7564** | **0.7407** | **0.7721** | 0.6750 | 0.9537 (0.875) | 0.0000 | **0.4062** | **1,954.7** | 0.30 | 0.9466 | **0.7275** |
| **2,048** | `search_before_expand` | 0.7721 | 0.7601 | 0.7482 | 0.7721 | 0.7000 | 0.9537 (0.875) | 0.0000 | 0.4071 | 2,190.4 | 0.30 | 0.9448 | 0.7295 |
| **2,048** | `marginal_utility_diversity` | 0.7683 | 0.7564 | 0.7407 | 0.7721 | 0.6750 | 0.9537 (0.875) | 0.0000 | 0.4021 | 1,959.3 | 0.00 | 1.0000 | 0.7264 |
| **4,096** | `fixed_lexical` | 0.7796 | 0.7677 | 0.7558 | 0.7796 | 0.6500 | 0.9537 (0.875) | 0.0000 | 0.6292 | 3,994.8 | 0.00 | 1.0000 | 0.7272 |
| **4,096** | `fixed_hybrid` | 0.6564 | 0.6445 | 0.6327 | 0.6564 | 0.6881 | 0.9722 (0.941) | 0.0000 | 0.7835 | 3,984.4 | 0.00 | 1.0000 | 0.6369 |
| **4,096** | `fixed_graph` | 0.6738 | 0.6619 | 0.6500 | 0.6738 | 0.7667 | 0.9537 (0.875) | 0.0000 | 0.6948 | 3,998.7 | 0.00 | 1.0000 | 0.6371 |
| **4,096** | `adaptive_v1` | 0.7755 | 0.7636 | 0.7517 | 0.7755 | 0.8333 | 0.8620 (0.000) | 0.0000 | 0.6947 | 5,845.5 | 0.00 | 1.0000 | 0.6190 |
| **4,096** | `repaired_trigger_only` | 0.7214 | 0.7095 | 0.6976 | 0.7214 | 0.8667 | 0.9537 (0.875) | 0.0000 | 0.6881 | 4,677.7 | 0.00 | 0.9898 | 0.6732 |
| **4,096** | **`fixed_budget_replacement`** | **0.8747** | **0.8628** | **0.8509** | **0.8747** | 0.8000 | 0.9537 (0.875) | 0.0000 | **0.5615** | **3,979.3** | 0.40 | 0.9563 | **0.8047** |
| **4,096** | `search_before_expand` | 0.8747 | 0.8628 | 0.8509 | 0.8747 | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.5615 | 4,033.8 | 0.40 | 0.9493 | 0.8042 |
| **4,096** | `marginal_utility_diversity` | 0.8747 | 0.8628 | 0.8509 | 0.8747 | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.5494 | 3,981.1 | 0.00 | 1.0000 | 0.8035 |
| **8,192** | `fixed_lexical` | 0.8724 | 0.8590 | 0.8433 | 0.8671 | 0.7750 | 0.9537 (0.875) | 0.0000 | 0.7114 | 8,079.4 | 0.00 | 1.0000 | 0.7746 |
| **8,192** | `fixed_hybrid` | 0.7796 | 0.7677 | 0.7558 | 0.7796 | 0.7667 | 0.9537 (0.875) | 0.0000 | 0.8095 | 8,075.8 | 0.00 | 1.0000 | 0.6974 |
| **8,192** | `fixed_graph` | 0.8089 | 0.7970 | 0.7851 | 0.8089 | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.7335 | 8,070.8 | 0.00 | 1.0000 | 0.7220 |
| **8,192** | `adaptive_v1` | 0.8403 | 0.8403 | 0.8403 | 0.8403 | 0.9333 | 0.8620 (0.000) | 0.0000 | 0.7628 | 12,885.1 | 0.00 | 1.0000 | 0.6286 |
| **8,192** | `repaired_trigger_only` | 0.8327 | 0.8208 | 0.8089 | 0.8327 | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.7320 | 8,468.1 | 0.00 | 0.9816 | 0.7395 |
| **8,192** | **`fixed_budget_replacement`** | **0.8747** | **0.8628** | **0.8509** | **0.8747** | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.7122 | **8,059.9** | 0.48 | 0.9613 | **0.7748** |
| **8,192** | `search_before_expand` | 0.8898 | 0.8779 | 0.8660 | 0.8898 | 0.8667 | 0.9537 (0.875) | 0.0000 | 0.7125 | 8,166.0 | 0.48 | 0.9500 | 0.7867 |
| **8,192** | `marginal_utility_diversity` | 0.8747 | 0.8628 | 0.8509 | 0.8747 | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.7118 | 8,034.6 | 0.00 | 1.0000 | 0.7739 |
| **16,384** | `fixed_lexical` | 0.8974 | 0.8855 | 0.8736 | 0.8974 | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.7847 | 16,264.3 | 0.00 | 1.0000 | 0.7383 |
| **16,384** | `fixed_graph` | 0.8974 | 0.8974 | 0.8974 | 0.8974 | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.7947 | 14,955.5 | 0.00 | 1.0000 | 0.7544 |
| **16,384** | **`fixed_budget_replacement`** | **0.9201** | **0.9082** | **0.8963** | **0.9201** | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.8042 | 16,217.6 | 0.46 | 0.9634 | 0.7543 |
| **16,384** | `search_before_expand` | 0.9201 | 0.9082 | 0.8963 | 0.9201 | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.8042 | 16,217.6 | 0.46 | 0.9634 | 0.7542 |
| **24,576** | `fixed_lexical` | 0.8974 | 0.8855 | 0.8736 | 0.8974 | 0.8000 | 0.9537 (0.875) | 0.0000 | 0.8196 | 24,444.7 | 0.00 | 1.0000 | 0.6784 |
| **24,576** | **`fixed_budget_replacement`** | **0.9277** | **0.9158** | **0.9039** | **0.9277** | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.8380 | 24,421.5 | 0.55 | 0.9524 | 0.7014 |
| **24,576** | `search_before_expand` | 0.9277 | 0.9158 | 0.9039 | 0.9277 | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.8380 | 24,421.5 | 0.55 | 0.9524 | 0.7012 |
| **32,768** | `fixed_lexical` | **0.9610** | **0.9491** | **0.9372** | **0.9610** | 0.9333 | 0.9537 (0.875) | 0.0000 | 0.8365 | 32,621.0 | 0.00 | 1.0000 | 0.6720 |
| **32,768** | `fixed_budget_replacement` | 0.9428 | 0.9310 | 0.9191 | 0.9428 | 1.0000 | 0.9409 (0.800) | 0.0000 | 0.8627 | 32,602.8 | 0.70 | 0.9600 | 0.6416 |
| **32,768** | `search_before_expand` | 0.9428 | 0.9310 | 0.9191 | 0.9428 | 1.0000 | 0.9409 (0.800) | 0.0000 | 0.8627 | 32,602.8 | 0.70 | 0.9600 | 0.6416 |
| **Headroom** | `offline_oracle` (headroom only) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 (1.000) | 0.0000 | 0.0000 | 773.1 | 0.00 | 1.0000 | 0.9943 |

### 4.2 Matched-Token Fixed-Budget Controls & Paired Root-Level Bootstrap 95% CIs (`B = 2,000`)

| Comparison (A minus B, 6 independent confirmation roots) | Claim Support Delta [95% CI] (W/L/T) | CPU Utility Delta [95% CI] (W/L/T) | Rendered Tokens Delta [95% CI] |
|---|---|---|---|
| `search_before_expand (8K)` vs matched `fixed_budget_replacement (8,178)` | `+0.0152` `[+0.0000, +0.0455]` (`1/0/5`) | `+0.0118` `[-0.0005, +0.0360]` (`1/5/0`) | `+122.1` `[+9.2, +330.2]` |
| `search_before_expand (8K)` vs matched `fixed_lexical (8,178)` | `+0.0174` `[+0.0000, +0.0477]` (`2/0/4`) | `+0.0120` `[-0.0039, +0.0346]` (`2/4/0`) | `+101.9` `[-24.9, +321.3]` |
| `search_before_expand (8K)` vs matched `fixed_graph (8,178)` | `+0.0810` `[+0.0000, +0.1762]` (`2/0/4`) | `+0.0647` `[-0.0066, +0.1503]` (`2/4/0`) | `+102.9` `[-31.7, +329.5]` |
| `search_before_expand (4K)` vs matched `fixed_budget_replacement (4,038)` | `+0.0238` `[+0.0000, +0.0714]` (`1/0/5`) | `+0.0200` `[-0.0015, +0.0621]` (`2/4/0`) | `+103.0` `[+29.2, +222.0]` |
| **`search_before_expand (4K)` vs matched `fixed_graph (4,038)`** | **`+0.2009` `[+0.0390, +0.3905]` (`4/0/2`)** | **`+0.1666` `[+0.0281, +0.3293]` (`4/2/0`)** | `+103.9` `[+30.1, +223.5]` |
| `fixed_budget_replacement (8K)` vs `fixed_lexical (8K)` | `+0.0023` `[+0.0000, +0.0068]` (`1/0/5`) | `+0.0002` `[-0.0056, +0.0099]` (`1/5/0`) | `-19.5` `[-40.0, -2.7]` |
| `fixed_budget_replacement (8K)` vs `fixed_graph (8K)` | `+0.0658` `[-0.0303, +0.1762]` (`2/1/3`) | `+0.0528` `[-0.0302, +0.1505]` (`2/4/0`) | `-10.9` `[-43.8, +9.5]` |
| `repaired_trigger_only (8K)` vs `adaptive_v1 (8K)` | `-0.0076` `[-0.0714, +0.0639]` (`1/2/3`) | **`+0.1109` `[+0.0534, +0.1664]` (`5/1/0`)** | **`-4,417.0` `[-7,989.2, -1,636.7]`** |
| **`search_before_expand (8K)` vs `adaptive_v1 (8K)`** | `+0.0496` `[-0.0152, +0.1238]` (`2/1/3`) | **`+0.1581` `[+0.1302, +0.1829]` (`6/0/0`)** | **`-4,719.2` `[-8,223.0, -1,911.8]`** |

At `adaptive_v1`'s exact aggregate 8K expenditure (`matched_to_adaptive_v1_8k = 14,232` tokens), EVERY fixed-budget control outperforms `adaptive_v1` (`0.8403` claim support, `0.6286` utility):
- `fixed_budget_replacement (14,083 tok)`: `0.9201` claim support (`+0.0798`), `0.7700` utility (`+0.1414`)
- `fixed_graph (13,498 tok)`: `0.8974` claim support (`+0.0571`), `0.7586` utility (`+0.1300`)
- `fixed_lexical (14,127 tok)`: `0.8974` claim support (`+0.0571`), `0.7540` utility (`+0.1254`)

### 4.3 Uncached Single-Pass CPU Latency Probe (20 Confirmation Queries, `cache_queries=False`)

| Policy | Mean Total (ms) | p50 Total (ms) | p95 Total (ms) | Discovery (ms) | Packing (ms) |
|---|---:|---:|---:|---:|---:|
| `fixed_lexical` | **89.00** | 85.75 | 167.44 | 81.89 | 4.43 |
| `marginal_utility_diversity` | 228.48 | 226.69 | 304.87 | 215.92 | 10.09 |
| `fixed_graph` | 250.82 | 248.16 | 388.19 | 247.31 | 0.84 |
| `fixed_hybrid` | 281.07 | 205.75 | 1,708.60 | 277.29 | 0.86 |
| `search_before_expand` | 371.84 | 264.48 | 913.99 | 306.91 | 24.23 |
| `fixed_budget_replacement` | 375.37 | 245.73 | 1,086.65 | 314.27 | 23.94 |

### 4.4 Historical 160-Task & 18-Live-Task Comparison (`ptl_10m.db`, 8K Budget)

| Policy (8K base, untouched `ptl_10m.db`) | 160-Task Claim Sup (PT / RG) | 160-Task Gold Recall (PT / RG) | 160-Task Complete (PT) | 160-Task Mean Tok | 160-Task CPU Util (PT / RG) | 18-Live Claim Sup | 18-Live Mean Tok |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed_lexical` | 0.8542 / 0.8616 | 0.7847 / 0.7983 | 0.7153 | 8,049.3 | 0.7235 / 0.7019 | 0.8750 | 8,045.2 |
| `fixed_hybrid` | 0.8174 / 0.8088 | 0.7535 / 0.7459 | 0.6875 | 8,070.8 | 0.6929 / 0.6765 | 0.8125 | 8,055.1 |
| `fixed_graph` | 0.8889 / 0.8589 | 0.8160 / 0.7918 | 0.7431 | 8,070.4 | 0.7525 / 0.7016 | 0.8750 | 8,059.1 |
| `adaptive_v1` (legacy) | 0.9375 / 0.8936 | 0.9375 / 0.8936 | 0.9375 | **20,317.4** | 0.6845 / 0.2997 | 0.9375 | **22,321.6** |
| `repaired_trigger_only` | 0.9028 / 0.8890 | 0.8333 / 0.8259 | 0.7639 | 9,228.1 | 0.7578 / 0.7128 | 0.8750 | 8,499.5 |
| **`fixed_budget_replacement`** | **0.9514 / 0.9343** | 0.9028 / 0.8791 | 0.8542 | **8,015.1** | 0.8212 / 0.7338 | **0.9375** | **8,027.1** |
| `search_before_expand` | 0.9514 / 0.9343 | 0.9028 / 0.8791 | 0.8542 | 8,015.1 | 0.8209 / 0.7337 | 0.9375 | 8,027.1 |
| **`marginal_utility_diversity`** | **0.9514 / 0.9343** | **0.9444 / 0.9325** | **0.9375** | **8,029.6** | **0.8456 / 0.7549** | **0.9375** | **8,064.3** |

---

## 5. Strongest Negative Results (Preserved Explicitly)

1. **Dynamic working-context expansion failed to justify a GPU pilot at matched token budgets:**
   - Legacy `adaptive_v1` at 8K (`12,885` tok) scored **below** every matched-budget fixed control at `14,232` tok (`0.8403` vs `0.9201` for `fixed_budget_replacement`, `0.8974` for `fixed_lexical`/`fixed_graph`) and even scored below **4K** `fixed_budget_replacement` (`0.8747` at `3,979` tok — `3.24×` fewer tokens) while failing abstention completely (`0.0` TPR).
   - Repaired `search_before_expand` expanded on only `1/73` confirmation tasks (`1.37%`) at 8K and `0/160` historical tasks, gaining a non-significant `+0.0152` claim support (`95% CI [0.0000, +0.0455]`, `W/L/T = 1/0/5`) and losing on `5/6` roots on CPU utility (`+0.0118`, `95% CI [-0.0005, +0.0360]`, `W/L/T = 1/5/0`).
2. **Unweighted CPU dense RRF (`fixed_hybrid`) actively degraded retrieval on identifier-rich research tasks:** at 2K–8K confirmation, `fixed_hybrid` (`0.5582`, `0.6564`, `0.7796`) trailed `fixed_lexical` (`0.7127`, `0.7796`, `0.8724`) by `-0.09` to `-0.15` because `256`-token semantic embeddings displaced exact Lean identifiers, filenames, and metric keys.
3. **At generous 8K–32K budgets on single-repo confirmation roots, pure `fixed_lexical` nearly catches (8K: `0.8724` vs `0.8747`, `4.2×` faster) and at 32K slightly exceeds (`0.9610` vs `0.9428`) `fixed_budget_replacement`:** the major frontier lift of `fixed_budget_replacement` and `marginal_utility_diversity` is concentrated in **compact 2K–4K working contexts** (`+0.056` to `+0.095` over `fixed_lexical`; `+0.180` to `+0.201` over `fixed_graph`) and **multi-repo/historical-graph workloads** (160-task gym at 8K: `+0.097` over `fixed_lexical`, `+0.063` over `fixed_graph`).
4. **Massive packing-efficiency headroom remains:** `offline_oracle` reaches `1.0000` across all metrics in just **`773.1` rendered tokens** (`0.0` irrelevant density), whereas `8K` fixed packets still carry `~71%` irrelevant chunk density.

---

## 6. Counterfactual 9-Action Routing Trajectories (`dev` Split Only)

Exported strictly from the `95` `dev` tasks (`7` development roots; `val` and `test` excluded; zero raw corpus text or queries; zero training executed) to [counterfactual_dev_trajectories.jsonl](results/ptl03r/counterfactual_dev_trajectories.jsonl) and [counterfactual_routing_manifest.json](results/ptl03r/counterfactual_routing_manifest.json) (`sha256: b58617f1e4616fd8b72ed7dd4cbb2988915849caaeb72f29c72f33fa097c75b3`):

| Counterfactual Action | Optimal Count (`dev`, n=95) | Share | Mean Regret vs Optimal |
|---|---:|---:|---:|
| `evict_and_replace` | **58** | **61.1%** | 0.150919 |
| `stop` | 17 | 17.9% | **0.148922** |
| `expand_working_context` | 10 | 10.5% | 0.161510 |
| `provisionally_abstain` | 10 | 10.5% | 0.704185 |
| `retrieve_counterevidence` | 0 | 0.0% | 0.149299 |
| `traverse_relevant_dependency` | 0 | 0.0% | 0.153883 |
| `retrieve_current_revision` | 0 | 0.0% | 0.153922 |
| `reformulate_query` | 0 | 0.0% | 0.153932 |
| `search_again` | 0 | 0.0% | 0.154225 |

Schema compatibility verified for future offline controllers (not trained here): **DataGoblin** (`DataCorpusHandoff.v1`, `evaluation_items_exported_to_training: false`), **BPD** (`bpd.context_controller.v1`, 19 observable state features × 9 actions), **TRM** (`trm.routing_regret_ranking.v1`), and **PocketGoblin** (`mcp02.action_ranking.v1`).

---

## 7. Next GPU Harness v2 CPU Dry-Run Receipt

Implemented in [gpu_harness_v2.py](gpu_harness_v2.py) and CPU-tested without GPU inference ([gpu_harness_v2_dryrun.json](results/ptl03r/gpu_harness_v2_dryrun.json)) on `6` confirmation tasks across `5` strategies (`fixed_lexical`, `fixed_graph`, `fixed_budget_replacement`, `search_before_expand`, plus auto-matched `fixed_graph_matched_8192`):

- `gpu_inference_executed`: `false` (`deterministic_cpu_mock`)
- `all_output_reserves_ge_512`: `true` (`output_reserve_tokens = 768`)
- `all_rows_have_full_ids_and_visible_spans`: `true` (`selected_ids_truncated = false` on all 60 executions across `cold_cache` and `warm_cache`)
- `all_rows_have_rendered_prompt_sha256`: `true` (`64`-hex SHA-256 on every row)
- `cold_and_warm_cache_prompts_distinct`: `true` (nonce separation verified)
- `pre_run_gpu_lease_cold.uncontended`: `true`, `lease_violations_during_run = 0` (fail-closed rejection of contested GPU states also unit-tested in `test_ptl03r.py`)
- `latin_square_slot_balance_cold`: every strategy appears across all 5 temporal slots `0..4`
- `arms_100k_verification.separate_labeling_verified`: `true` (`genuine_relevant_100k` has `contains_distractor_padding=false`, `26` relevant / `0` distractor chunks, `1.0` relevant token share; `distractor_padded_100k` has `contains_distractor_padding=true`, `24` relevant / `27` distractor chunks, `0.4809` relevant token share).

---

## 8. Reproduction Commands

```bash
# 1. Run full CPU test suite (33 tests)
python -m pytest -q MCP/PocketTl0n

# 2. Verify pure Python stdlib-only compatibility (matches mcp-gym.yml CI)
python -c "import sys, unittest; sys.modules['numpy']=None; sys.modules['torch']=None; r=unittest.TextTestRunner().run(unittest.defaultTestLoader.discover('MCP/PocketTl0n', pattern='test_*.py', top_level_dir='.')); assert r.wasSuccessful()"

# 3. Run Rust Goose GDK app unit tests
cd MCP/goose_gdk_app && cargo test

# 4. Reproduce full PTL-03R CPU campaign against local corpus DB & CPU dense sidecar
python -m MCP.PocketTl0n.run_ptl03r_campaign \
  --db /path/to/ptl_03r_25repo.db \
  --dense-dir /path/to/dense_03r_25repo \
  --out-dir MCP/PocketTl0n/results/ptl03r \
  --private-out-dir /path/outside/git/ptl03r_private \
  --tokenizer-cache /path/to/bonsai25_tokenizer.json \
  --legacy-db /path/to/ptl_10m.db \
  --legacy-dense-dir /path/to/dense_10m \
  --legacy-tasks MCP/PocketTl0n/results/gym_tasks_frozen.json \
  --legacy-live-results MCP/PocketTl0n/results/audit/audit_regrade_summary.json \
  --min-tasks 220 --max-per-root 24 --n-boot 2000
```
