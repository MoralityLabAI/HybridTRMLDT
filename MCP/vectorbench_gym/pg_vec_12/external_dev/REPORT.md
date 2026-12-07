# PG-VEC-12 External Corpus Admission Report (Original SciFact Dev)

**Verdict:** `EXTERNAL_DEV_COMPLETE`

## 1. Execution Scope, Environment & Integrity Gates

- **Repository / Branch / PR:** `MoralityLabAI/HybridTRMLDT` · `research/pg-vec-04-local-pilot` · Draft PR `#65` (no merge).
- **Protocol Commit:** `9f25554645b87626a9bf96e046b2e28bd0f59695` (`MCP/vectorbench_gym/pg_vec_12/pg12/NEON_PROMPT.md`).
- **Runner SHA-256 (`neon_run.sh`):** `cbb7f789edc4aaecaec7345425a5fc5554f984631a0c677467badaa4933391e2` (verified).
- **Private Parent Archive SHA-256 (`PG-VEC-12_completed_mcp_pilot.zip`):** `235f9269354a5eb7774cee300160c505d21300c89d1634c6ebf2bcccf8202256` (verified; kept private).
- **Environment:** Linux WSL2 (`6.18.58.1-microsoft-standard-WSL2 x86_64`), Python `3.13.18` isolated CPU-only venv (`torch==2.10.0+cpu`, `cuda_available=False`, `numpy==2.3.5`, `scipy==1.17.0`, `scikit-learn==1.8.0`, `psutil==7.2.2`, `pytest==9.2.0`, `threadpoolctl==3.8.0`).
- **Hardware & Limits:** 19,999 MiB total RAM (~19,137 MiB available), `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=''`, GPU idle, sampled `2048 MiB` worker watchdog (`cgroup memory.max: max`, `cpu.max: max 100000`). No cloud allocation.

### Preflight & Stage Gates

| Gate | Result | Details |
| :--- | :--- | :--- |
| Archive manifests (`prepare`) | **PASS** | `515 / 515` SHA-256 checks OK |
| Regression suite (`prepare`) | **PASS** | `29 passed, 1 xfailed` (13.48s; inherited PG07 strict xfail). Hosted CI: **UNRUN**. |
| Parent receipt audit (`prepare`) | **PASS** | Byte-identical to `pg12/RESULTS.json` (`c20a4ed47e69a49077c5a7e9fa8e17042f09eb16fdbf5735b991ddaf30db6b56`) |
| Live MCP stdio smoke (`prepare`) | **PASS** | `SUBMITTED`, 384/384 units, `373.22 MiB` peak RSS (synthetic fixture only; not external evidence) |
| SciFact archive digest (`acquire`) | **PASS** | `11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be` (matches HF `dataset_infos.json`) |
| 8-query smoke (`smoke`) | **PASS** | 32 ranking rows, 64 timing rows, `0.0` recomputation error, `422.38 MiB` peak RSS (`20.62%` of 2048 MiB; `<= 70%`) |
| Full judged dev (`dev`) | **PASS** | 188 judged queries, 752 ranking rows, 1,504 timing rows, `0.0` recomputation error, `427.08 MiB` peak RSS (`20.85%` of 2048 MiB) |

## 2. Dataset Provenance, License Discrepancy & Corpus Statistics

- **Source:** Original SciFact S3 release (`https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`), extracted `corpus.jsonl` and `claims_dev.jsonl` only. Train and test splits were never read.
- **License Discrepancy:** Upstream `allenai/scifact` `LICENSE.md` specifies **CC BY 4.0** for claims/evidence, **ODC-By 1.0** for corpus abstracts, and **Apache-2.0** for code; the Hugging Face dataset card lists **CC BY-NC 2.0**. Both the discrepancy and original converter metadata are preserved privately; dataset content and raw query records remain out of public Git.
- **Split Denominators:**
  - Corpus documents: `5,183`
  - Original dev claims with nonempty `SUPPORT`/`CONTRADICT` evidence (judged): **`188`** (`209` positive query-document pairs; cited-only IDs excluded)
  - Excluded dev claims (no positive evidence): **`112`**
- **Shared Graph-Capable Index Construction (full dev run):**
  - Vocabulary size: `35,899` (`13,936` eligible vocab)
  - Binary nnz: `613,302` · Conjunctive graph edges: `70,618` · Block size: `64` · Peak block nnz: `156,026`
  - Index construction CPU: **`1.537 s`** total (`0.354 s` lexical + `1.177 s` conjunctive graph; excluded from warm query timings)
- **Vocabulary Coverage (188 judged dev queries):**
  - Total unique analyzer terms: `2,227` (`2,186` known = **`98.16%`**, `41` OOV = `1.84%`)
  - Queries with `>= 1` OOV term: `36` (`19.15%`); all-OOV queries: **`0`**
  - Known terms per query: min `5`, median `11.0`, max `25` (`29` queries > neural cap `16`; `0` queries > graph cap `32`)

## 3. Full Judged Development Split Results (n = 188; Descriptive Only)

All retrieval metrics were independently recomputed from original `qrels/dev.tsv` via `audit_external.py` (`max_abs_err = 0.0` across nDCG@10, Recall@10, candidate recall, and candidate ceiling). Warm whole-query CPU timings average two repetitions and exclude startup, model loading, and index construction.

### Per-Arm Quality, Candidate Pool, Fallback & Latency

| Arm | nDCG@10 (All, n=188) | Recall@10 (All, n=188) | nDCG@10 (Eligible, n=159) | Recall@10 (Eligible, n=159) | nDCG@10 (Fallback, n=29) | Candidate Recall (n=159) | Attainable nDCG@10 (n=159) | Fallbacks | Median CPU (ms) | p95 CPU (ms) | Aggregate CPU (s/rep) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | `0.8140` | `0.9295` | `0.8010` | `0.9167` | `0.8854` | — | — | `0 (0.0%)` | `0.218` | `0.349` | `0.043` |
| `graph` | `0.8140` | `0.9295` | `0.8010` | `0.9167` | `0.8854` | — | — | `0 (0.0%)` | `2.515` | `4.355` | `0.508` |
| `pairwise_17` | `0.3249` | `0.4814` | `0.2227` | `0.3868` | `0.8854` | `0.9604` | `0.9637` | `29 (15.4%)` | `4.823` | `7.161` | `0.861` |
| `pairwise_29` | `0.2263` | `0.3178` | `0.1061` | `0.1934` | `0.8854` | `0.9604` | `0.9637` | `29 (15.4%)` | `4.857` | `7.286` | `0.848` |

- **Fallback breakdown (`pairwise_17` & `pairwise_29`):** `29 / 188` (`15.43%`), **100% `length` cap (`known_terms > 16`)**, `0` `oov` fallbacks. All `58 / 58` fallback rows matched `bm25` top-10 rankings identically.
- **Candidate pool integrity:** Pool cardinality was `96` on all `159` neural-eligible queries, with exact pool ID parity between `pairwise_17` and `pairwise_29`.
- **Ranking efficiency on neural-eligible queries (`achieved / attainable nDCG@10`):** `pairwise_17` = `23.11%`, `pairwise_29` = `11.01%` (vs `bm25` = `83.11%` of the neural pool ceiling).
- **Peak RSS & Wall Time:** `426.58 MiB` (eval) / `427.08 MiB` (watchdog, `20.85%` of `2048 MiB`), `11.08 s` wall time.

### Paired Per-Query nDCG@10 Contrasts (Descriptive Only)

| Contrast | Split | n | Mean Diff | Median Diff | Std Diff | Wins / Ties / Losses |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| `graph - bm25` | All | 188 | `+0.0000` | `0.0000` | `0.0000` | `0 / 188 / 0` |
| `pairwise_17 - bm25` | All | 188 | `-0.4891` | `-0.5639` | `0.4218` | `5 / 57 / 126` |
| `pairwise_17 - bm25` | Eligible | 159 | `-0.5783` | `-0.6309` | `0.3983` | `5 / 28 / 126` |
| `pairwise_29 - bm25` | All | 188 | `-0.5877` | `-0.6309` | `0.4143` | `1 / 48 / 139` |
| `pairwise_29 - bm25` | Eligible | 159 | `-0.6949` | `-0.9218` | `0.3581` | `1 / 19 / 139` |
| `pairwise_17 - pairwise_29` | Eligible | 159 | `+0.1166` | `0.0000` | `0.2524` | `52 / 101 / 6` |

*(Contrasts against `graph` are identical to contrasts against `bm25` because `graph` tied `bm25` on all 188 queries.)*

## 4. Principal Transfer Bottleneck Diagnosis (Negative Result Preserved)

The frozen transfer failure on SciFact dev is **decisively a neural ranking bottleneck**, not a vocabulary, candidate-recall, or fallback bottleneck:

1. **Vocabulary is NOT the bottleneck:** `98.16%` of unique query terms are in-vocabulary (`0` all-OOV queries).
2. **Candidate generation is NOT the bottleneck:** The 96-document candidate pool captures `96.04%` of relevant documents with an attainable nDCG@10 ceiling of `0.9637`.
3. **Fallback is NOT the bottleneck:** `15.43%` length-cap fallback (`>16` known terms) routes to BM25 (`0.8854` nDCG@10), which *raises* overall neural nDCG@10 (`0.3249` / `0.2263`) compared to the neural-eligible subset (`0.2227` / `0.1061`).
4. **Frozen neural reranking is the bottleneck:** On the 159 eligible queries where positives are already inside the 96-doc pool (`0.9637` ceiling), both synthetic-trained pairwise recurrent rankers severely degrade ordering relative to BM25 (`-0.5783` and `-0.6949` nDCG@10, losing on `126/159` and `139/159` queries) while costing `~22x` BM25 median CPU (`4.82–4.86 ms` vs `0.22 ms`). Seed variance is also large (`pairwise_17` beats `pairwise_29` by `+0.1166` on eligible queries), consistent with fragile out-of-distribution feature calibration.
5. **Secondary finding (conjunctive graph):** The frozen conjunctive graph arm achieves `0.0000` nDCG@10 lift over BM25 (`188/188` exact ties) at `11.5x` median query CPU (`2.515 ms` vs `0.218 ms`) plus `1.177 s` graph build CPU.

## 5. Proposed Next Experiment (No Tuning Started Here)

Based on the measured failure mode (high candidate ceiling `0.9637`, severe OOD neural reranking collapse `-0.58` to `-0.69` nDCG@10, and zero conjunctive-graph lift), the next experiment should **not** widen the candidate pool or adjust OOV/length caps. Instead:

1. **Feature-distribution & calibration audit (offline diagnostic):** Compare the distribution of the pairwise ranker's input features (BM25 score spread, IDF/length statistics, conjunctive-edge overlap density, and score margin distributions) on synthetic training queries vs SciFact dev queries to isolate whether the collapse stems from unnormalized feature scale shift or spurious synthetic-only conjunctive cues.
2. **Domain-generalizable reranker training / regularization ablation (on a separate training split, keeping SciFact test untouched):** Test scale-invariant rank/z-score feature normalization and residual-over-BM25 scoring (initializing the neural delta near zero) trained on a disjoint natural-text or multi-regime corpus before any further external transfer evaluation.
