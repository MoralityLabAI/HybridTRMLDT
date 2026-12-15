# PTL-04A Report — Oracle-Guided Research Memory Compression

- **Repository / Branch:** `MoralityLabAI/HybridTRMLDT` / `research/pockettl0n-02-neon` (Draft PR `#67`)
- **Pinned PTL-03R Baseline:** `8faba29d6321878734ecd92b6149f57abc4d3ec5` (`FIXED_BUDGET_BASELINE_WINS`)
- **Parent Branch Commit (Preserved):** `963816b83f343c6469adc1cfe0d6bd64184a0e25` (PTL-04B + PTL-05 preserved intact)
- **Compute Scope:** **100% CPU-only** (`3,102.75 s` wall clock; zero GPU inference launched; zero interference with concurrent RTX 5080 jobs)
- **Metric Scope Warning:** All support scores below measure **CPU visible-span evidence support** (strictly denying credit for parent-chunk text omitted by fine-grained spans), **NOT** generated-answer accuracy.
- **Production Default Preserved:** `fixed_budget_replacement` remains PocketTl0n's default until a compact selector passes the pre-committed non-inferiority gate on unseen roots.
- **Compute Verdict:** **`GRANULARITY_WINS_AT_TIGHT_BUDGETS_ONLY`** (`cpu_confirmation_gate_passed_for_gpu = false`, `primary_question_2k_recovers_4k_fixed = false`)
- **Trained Checkpoints (External Registry, outside Git):** [AlephFunk/pockettl0n-ptl04b-selectors/tree/a6568ace6cc129018c283a2b461517c17cd7fc8e/ptl04a](https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/a6568ace6cc129018c283a2b461517c17cd7fc8e/ptl04a)

---

## Executive Answer to Primary Research Question

> **Can a learned 1K–2K evidence selector recover the support achieved by the current 4K fixed-budget replacement policy on unseen confirmation roots?**

**Point estimate yes at 2K, statistical non-inferiority gate NOT yet cleared (`GRANULARITY_WINS_AT_TIGHT_BUDGETS_ONLY`):**
- On the **6 unseen `fresh_confirmation` roots** (`94` tasks, `89` answerable, commitment SHA-256 `e0099927c14e8650...`, zero leakage), the best learned selector — **`gru_unit_selector` (`148,405` params, 3-step recurrent, `25.19 s` CPU train)** operating over provenance-preserving multi-granularity evidence units — achieved **`0.6395` root-grouped claim support at 2,048 tokens** (`1,965.7` rendered tokens) versus **`0.6324` for `fixed_budget_replacement` at 4,096 tokens** (`3,944.7` rendered tokens): a **`+0.0072` (`+0.72 pp`) point gain at 49.8% of the token cost**, winning **4 of 6 independent roots** (`4W / 2L / 0T`).
- However, with `n_roots = 6`, the paired root-level bootstrap 95% confidence interval (`B = 2,000`) is **`[-0.0821, +0.0875]`**, whose lower bound crosses our pre-frozen `-0.05` non-inferiority floor (`ci95_low = -0.0821 < -0.05`). Under pre-committed confirmation discipline, the gate therefore **does not** certify 2K→4K equivalence and **preserves `fixed_budget_replacement` as default**.
- At **tight matched budgets (`512`–`1K`)**, learned fine-grained unit compression **statistically beats** chunk-level `fixed_budget_replacement`: at **1,024 tokens**, `gru_unit_selector` reaches **`0.5617`** vs **`0.4741`** fixed (**`+0.0876`**, 95% CI **`[+0.0190, +0.1508]`**, **5/6 roots won**, statistically significant) — and even exceeds 2K fixed (`0.5549`) in half the tokens.
- Against deterministic heuristics on the **exact same multi-granularity unit pool** (`2,048` tokens), **`gru_unit_selector` wins 6/6 roots** over `marginal_utility_per_token` (`0.6395` vs `0.4738`, **`+0.1658`**, 95% CI **`[+0.1265, +0.2006]`**), and `mlp_unit_selector` wins 5/6 roots (`+0.1413`, 95% CI `[+0.0754, +0.1951]`).

---

## Phase A — Six-Way Oracle Gap Decomposition (`fresh_confirmation`, `n = 89` answerable)

Artifact: [oracle_gap_decomposition.json](results/ptl04a/oracle_gap_decomposition.json)

| Budget | Unrestricted Chunk Oracle Recall (tok) | Unrestricted Unit Oracle Recall / Support (tok) | Candidate-Constrained Chunk Oracle Recall | Candidate-Constrained Unit Oracle Support (tok) | Policy Chunk Recall (`fixed`, tok) | 1. Discovery Failure | 2. Ranking Failure | 3. Redundant Token Frac | 4. Chunk Granularity Gain | 5. Packing Inefficiency | 6. Missing Dep Edge Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | 0.7679 (478.6) | 0.7911 / 0.7306 (416.2) | 0.7567 | 0.7035 (409.2) | 0.4958 (481.9) | 0.0112 | **0.2609** | 0.0000 | +0.0344 | **0.3057** | 0.0056 |
| **1,024** | 0.7876 (799.4) | 0.8585 / 0.8450 (853.0) | 0.7626 | 0.8041 (833.3) | 0.5709 (958.0) | 0.0249 | **0.1917** | 0.1201 | **+0.0709** | 0.2155 | 0.0056 |
| **2,048** | 0.8564 (1,176.1) | 0.9140 / 0.8969 (1,471.3) | 0.8013 | 0.8182 (1,415.1) | 0.6299 (1,945.1) | 0.0551 | **0.1728** | 0.2429 | +0.0579 | 0.1637 | 0.0056 |
| **4,096** | 0.9185 (1,620.2) | 0.9568 / 0.9333 (2,028.3) | 0.8244 | 0.8207 (1,778.9) | 0.7114 (3,974.7) | 0.0941 | 0.1131 | **0.3272** | +0.0383 | 0.0604 | 0.0056 |
| **8,192** | 0.9635 (2,238.4) | 0.9772 / 0.9550 (2,747.6) | 0.8258 | 0.8213 (1,880.2) | 0.7704 (8,049.5) | **0.1376** | 0.0639 | **0.3474** | +0.0137 | 0.0307 | 0.0056 |

**Regime transition discovered:**
1. **Tight budgets (`512`–`2K`):** **Candidate ranking failure (`0.1728`–`0.2609`)**, **packing inefficiency (`0.1637`–`0.3057`)**, and **excessive chunk granularity (`+0.0344` to `+0.0709` recall headroom)** dominate — candidate discovery failure is minor (`0.0112`–`0.0551`).
2. **Medium/large budgets (`4K`–`8K`):** **Candidate discovery failure grows 12× (`0.0112 -> 0.1376`)** and **redundant packed tokens grow to `32.7%`–`34.7%`**, while chunk granularity headroom shrinks to `+0.0137`. Better ranking alone cannot close the 8K gap without expanding candidate discovery.

---

## Phase B — Provenance-Preserving Multi-Granularity Evidence (`fresh_confirmation`)

Implemented in [evidence_units.py](evidence_units.py) (100% pure Python stdlib). Every extracted unit retains `unit_id`, `parent_chunk_id`, `revision`, `unit_type`, and exact character span `[visible_char_start, visible_char_end]` satisfying `parent_text[s:e] == visible_text`. Citation verification (`verify_unit_citation`) strictly checks ONLY `visible_text` and refuses credit for omitted parent text.

**Extracted unit distribution (`hybrid_multi_granularity`, `11,588` total units across 94 fresh tasks):**
- `paragraph_section`: `8,495` | `receipt_field`: `1,821` | `chunk`: `584` | `code_symbol`: `403` | `verified_claim`: `235` | `lean_theorem`: `50`.

**Root-grouped claim support across granularities (deterministic `marginal_utility_per_token`, [granularity_comparison.json](results/ptl04a/granularity_comparison.json)):**

| Granularity Mode | 512 tok | 1,024 tok | 2,048 tok | 4,096 tok | 8,192 tok |
|---|---:|---:|---:|---:|---:|
| `chunk_only` | 0.0656 | 0.1966 | 0.4512 | **0.6418** | **0.7090** |
| `paragraph_section` | 0.2278 | 0.3318 | 0.4420 | 0.5657 | 0.6681 |
| `structured_units` (`claim`/`lean`/`receipt`/`code`) | 0.1774 | 0.2829 | 0.4267 | 0.5458 | 0.5897 |
| `hybrid_multi_granularity` | **0.2410** | **0.3534** | **0.4738** | 0.5691 | 0.6673 |

At `512`–`2K`, `hybrid_multi_granularity` beats `chunk_only` by `3.67×` (`512`) and `1.80×` (`1K`) because unclipped whole chunks overflow small budgets. At `4K`–`8K`, heuristic ranking on fine-grained fragments drops behind `chunk_only` because partial spans miss facts located elsewhere in the same chunk (e.g., at `1K`, `hybrid` parent chunk recall is `0.5157` while strict `visible_fact_coverage` is `0.2660`).

---

## Phases C & E — Selector Training (`dev`-only) & Independent Confirmation (`512`–`8K`)

All learned models were trained **strictly on the 7 `dev` roots** (`119` tasks, `33,654` unit rows across `1K/2K/4K`, plus the `95` PTL-03R dev counterfactual trajectories) with early stopping on the 3 `val` roots (`57` tasks). Neither oracle IDs nor expected answers are accessible at inference (`D_UNIT_OBS = 24` observable features only).

| Trained Selector | Params | Training Source | Train Time (CPU) | Dev / Val Receipt | Checkpoint SHA-256 (external HF) |
|---|---:|---|---:|---|---|
| `LinearUnitAndActionRanker` | 196 | 33,654 dev units + 95 PTL-03R dev trajs | < 1 s | Unit BCE `0.2652`; PTL-03R top-1 action acc **`0.9158`** (mean regret `0.02614`) | pure Python JSON weights |
| `MLPUnitSelector` | 63,649 | 33,654 dev units (`dev` only) | 21.94 s | Best val loss `2.94942` | `1a1c0a0dcaa22bd2...` (`259,699 B`) |
| `GRUUnitPolicySelector` | 148,405 | 33,654 dev units (`dev` only, 3-step recurrent) | 25.19 s | Best val loss `3.04530` | `60e1c1f794020f55...` (`601,003 B`) |

### Fresh Confirmation Frontier (`6` unseen independent roots, `94` tasks — root-grouped)

| Budget | `fixed_budget_replacement` | `marginal_utility` | `greedy_coverage` | `linear_unit_ranker` | `pocketgoblin_router` | `mlp_unit_selector` | **`gru_unit_selector`** |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | 0.3387 (479.5t, 230ms) | 0.2410 (427.8t, 112ms) | 0.2857 (430.2t, 96ms) | 0.1938 (449.7t, 76ms) | 0.1958 (438.1t, 5.2ms) | 0.4164 (448.4t, 70ms) | **0.4194** (444.3t, 65ms) |
| **1,024** | 0.4741 (957.9t, 50ms) | 0.3534 (913.1t, 62ms) | 0.3749 (912.5t, 67ms) | 0.3269 (923.0t, 64ms) | 0.2391 (915.9t, 3.5ms) | 0.5527 (953.3t, 63ms) | **0.5617** (957.6t, 54ms) |
| **2,048** | 0.5549 (1,950.1t, 57ms) | 0.4738 (1,924.2t, 66ms) | 0.4219 (1,930.0t, 68ms) | 0.5087 (1,922.4t, 61ms) | 0.3421 (1,917.2t, 5.3ms) | 0.6150 (1,938.7t, 71ms) | **0.6395** (1,965.7t, 72ms) |
| **4,096** | 0.6324 (3,944.7t, 103ms) | 0.5691 (4,004.5t, 77ms) | 0.5461 (3,996.3t, 72ms) | 0.5927 (4,017.0t, 75ms) | 0.4737 (3,997.5t, 13ms) | 0.6286 (4,022.2t, 81ms) | **0.6575** (4,011.6t, 103ms) |
| **8,192** | **0.6858** (8,046.6t, 376ms) | 0.6673 (8,068.7t, 118ms) | 0.6516 (8,057.9t, 97ms) | 0.6637 (8,066.7t, 88ms) | 0.5686 (8,032.3t, 83ms) | 0.6528 (8,070.1t, 175ms) | 0.6776 (8,080.7t, 424ms) |

**Secondary metrics at 2,048 tokens (`fresh_confirmation`, root-grouped):**
- `gru_unit_selector`: gold recall `0.6819`, complete-set recovery `0.5282`, irrelevant density `0.6426`, false-abstain rate `0.0000`, abstention accuracy `0.9073`.
- `fixed_budget_replacement` (2K / 4K): gold recall `0.5290 / 0.6007`, complete-set recovery `0.4909 / 0.5511`, irrelevant density `0.3620 / 0.5044`, current-revision recovery `0.6516 / 0.7224`, false-abstain rate `0.0000`, abstention accuracy `0.9629`.

### Paired Root-Level Bootstrap 95% CIs (`B = 2,000`, `6` unseen confirmation roots)

| Comparison (`claim_level_evidence_support`) | Mean A | Mean B | Point Delta | 95% Bootstrap CI | Root W/L/T | Significant? |
|---|---:|---:|---:|---:|---:|---|
| **`gru` 2K vs `fixed` 4K (Primary Question)** | **0.6395** | 0.6324 | **+0.0072** | `[-0.0821, +0.0875]` | 4 / 2 / 0 | No (CI low `< -0.05`) |
| **`gru` 1K vs `fixed` 1K (Matched Tight)** | **0.5617** | 0.4741 | **+0.0876** | **`[+0.0190, +0.1508]`** | **5 / 1 / 0** | **Yes (+)** |
| **`gru` 2K vs `fixed` 2K (Matched 2K)** | **0.6395** | 0.5548 | +0.0847 | `[-0.0210, +0.1890]` | 4 / 2 / 0 | No |
| **`gru` 4K vs `fixed` 4K (Matched 4K)** | **0.6575** | 0.6324 | +0.0251 | `[-0.0462, +0.0927]` | 4 / 2 / 0 | No |
| **`gru` 2K vs `marginal_det` 2K (Learned vs Det)** | **0.6395** | 0.4738 | **+0.1658** | **`[+0.1265, +0.2006]`** | **6 / 0 / 0** | **Yes (+)** |
| `mlp` 2K vs `fixed` 4K | 0.6150 | 0.6324 | -0.0173 | `[-0.0922, +0.0598]` | 2 / 3 / 1 | No |
| `mlp` 1K vs `fixed` 1K | 0.5527 | 0.4741 | +0.0786 | `[-0.0039, +0.1754]` | 5 / 1 / 0 | No |
| `mlp` 2K vs `marginal_det` 2K | 0.6150 | 0.4738 | **+0.1413** | **`[+0.0754, +0.1951]`** | **5 / 0 / 1** | **Yes (+)** |
| `linear` 2K vs `fixed` 4K | 0.5087 | 0.6324 | -0.1237 | `[-0.2218, -0.0156]` | 1 / 5 / 0 | Yes (-) |
| `pocketgoblin` 2K vs `fixed` 4K | 0.3421 | 0.6324 | -0.2903 | `[-0.4390, -0.1105]` | 1 / 5 / 0 | Yes (-) |

### Exposed PTL-03R Regression Fixtures (`6` prior roots, `106` tasks — sanity check only)

| Budget | `fixed_budget_replacement` | `marginal_utility` | `linear_unit_ranker` | `mlp_unit_selector` | `gru_unit_selector` |
|---:|---:|---:|---:|---:|---:|
| **1,024** | 0.5409 | 0.3928 | 0.3221 | **0.6254** | 0.5639 |
| **2,048** | 0.6599 | 0.5241 | 0.4467 | **0.6904** | 0.6794 |
| **4,096** | **0.7775** | 0.6659 | 0.6033 | 0.7338 | 0.7273 |

---

## Phase D — Corpus Scaling to `101M`–`182M` Genuine Bonsai Tokens & Hardware Benchmark

- **Indexed scale ladder (exact Bonsai BPE unique token counts, SSD-backed SQLite FTS5, outside Git):** `1,500,221` (`1M`), `10,697,328` (`10M`), `30,500,053` (`30M`), **`101,002,123` (`100M` scale rung)**, and **`182,068,384` unique Bonsai tokens** (authorized local ceiling index).
- **Hardware audit:** `20` logical CPU cores (`Windows-11`), zero GPU interference (`gpu_interference = false`), optional NPU runtimes absent (`onnxruntime = not_installed`, `openvino = not_installed`; CPU/SSD path validated cleanly without touching RTX 5080 residency).

| Scale Rung | Unique Bonsai Tokens | Total Tokens | Chunks | SSD Size (MB) | BM25 R@16 (ms) | Char-ngram R@16 (ms) | Gated Sparse+Dense R@24 (ms) | `mlp` 2K Unit Support (Selector CPU ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1M** | 1,500,221 | 1,504,533 | 2,425 | 18.28 | 1.0000 (178.5 ms) | 0.9583 (1,137.3 ms) | **1.0000** (1,439.9 ms) | 0.8906 (604.3 ms) |
| **10M** | 10,697,328 | 11,301,278 | 22,106 | 130.08 | 0.9167 (401.3 ms) | 0.9583 (1,189.8 ms) | **0.9583** (1,451.7 ms) | 0.8906 (353.3 ms) |
| **30M** | 30,500,053 | 40,930,082 | 44,818 | 305.75 | 0.9167 (1,232.6 ms) | 0.9583 (2,365.5 ms) | **0.9583** (3,197.8 ms) | 0.8906 (512.7 ms) |
| **100M** | **101,002,123** | 119,159,526 | 117,047 | 916.47 | 0.9167 (2,720.0 ms) | 0.9583 (3,340.6 ms) | **0.9583** (4,885.5 ms) | 0.8906 (288.6 ms) |

**Hard-distractor stress test (`6` near-identical identifier / conflicting-numeric / superseded-result cases, live CPU `bge-small-en-v1.5`):**
- `bm25_tok`: Hit@1 `0.8333`, MRR `0.9167` | `char_ngram`: Hit@1 `0.8333`, MRR `0.9167` | **`dense` (unweighted):** Hit@1 **`0.6667`**, MRR **`0.8056`** | **`conditional_fusion` (identifier-gated):** Hit@1 **`0.8333`**, MRR **`0.9167`**.

---

## Phase F — DataGoblin Export

Sanitized `dev`-only bundle written to [datagoblin_ptl04a_handoff_v1.json](results/ptl04a/datagoblin_ptl04a_handoff_v1.json) (`DataCorpusHandoff v1`, `evaluation_items_exported_to_training = false`, `raw_content_in_manifest = false`) + [datagoblin_ptl04a_dev_trajectories.jsonl](results/ptl04a/datagoblin_ptl04a_dev_trajectories.jsonl) (`357` sanitized `dev` trajectories with 24-d candidate unit observations, 4-action multi-step space `{select_unit, evict_redundant, issue_search, stop}`, rendered token costs, terminal support scores, and counterfactual regret).

---

## Strongest Negative Results & Remaining Bottlenecks

1. **Non-inferiority CI did not clear 2K→4K (`[-0.0821, +0.0875]`):** Even though 2K `gru_unit_selector` exceeded 4K `fixed_budget_replacement` in point estimate (`0.6395` vs `0.6324`, 4/6 roots), `n_roots = 6` yields wide root-level uncertainty; `fixed_budget_replacement` stays default and no Bonsai GPU pilot is launched here.
2. **Single-pass discovery ceiling (`0.7393` vs `0.8839`):** Unit selectors received a single-pass `limit=32` candidate pool (`discovery_gold_recall = 0.7393`), whereas `fixed_budget_replacement` performs multi-round search-before-expansion (`0.8839`). That `-14.46 pp` discovery handicap caused learned unit selectors to trail `fixed` at `8K` (`0.6776` vs `0.6858`) and on `regression` at `4K` (`0.7273` vs `0.7775`).
3. **High irrelevant unit density without early stopping (`0.6426` at 2K, `0.8751` at 8K):** Packing fine-grained units greedily to the budget ceiling fills leftover budget with low-value snippets instead of stopping once evidence is sufficient.
4. **Heuristic fine-grained selection fails without learned scoring:** Deterministic `marginal_utility_per_token` (`0.4738`), `greedy_coverage` (`0.4219`), `linear_unit_ranker` (`0.5087`), and `pocketgoblin_unit_router` (`0.3421`) all scored significantly **worse** than chunk-level `fixed_budget_replacement` (`0.5549`) at `2K`.
5. **Latency scaling at `101M` tokens:** Uncached SQLite FTS5 + char-ngram latency rose from `1.44 s` (`1M`) to `4.89 s` (`101M`) per query, whereas `mlp`/`gru` selector inference stayed fast (`54–289 ms` CPU).

---

## Recommended Next Experiment

Feed **multi-round search-before-expansion candidate discovery** (`discovery_gold_recall = 0.88+`) into the **3-step `GRUUnitPolicySelector` with a learned early-stopping threshold** (to cut irrelevant unit density from `0.64 -> <0.35`) and expand independent unseen confirmation roots from `6 -> >=12` before running the matched 2K-compact vs 4K/8K-fixed Bonsai 2.5 27B GPU pilot.
