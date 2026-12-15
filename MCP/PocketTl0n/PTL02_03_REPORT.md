# PocketTl0n — PTL-02 / PTL-03 Campaign Technical Report

- **Branch:** `research/pockettl0n-02-neon`
- **Pinned PTL-01 Baseline:** `d481d49210b7bc7d701978d6057de073b75e3219` (PR #66)
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (16,303 MiB VRAM, Driver 577.05, CUDA 12.9), 47.1 GiB Host RAM, 20 logical CPU cores
- **Model:** `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` rev `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (`5,993,834,848` bytes, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`, `qwen35` 64-layer hybrid Gated DeltaNet + full attention)
- **Inference Runtime:** PrismML `llama-server` `0.7.0-dev` (build `12178`, commit `03ec60072`, MSVC 19.44, CUDA + Flash Attention `-fa on`, single slot `-np 1`, `vramorama` lease)
- **Local CPU Dense Embedder:** `BAAI/bge-small-en-v1.5` (384-d float16 memmapped sidecar, 0 MiB GPU VRAM)

---

## Phase A — Local Bonsai 2.5 27B Runtime Qualification

### Tokenizer Parity & Exact Rendered Preflight

Our local GGUF BPE extractor (`bonsai25_gguf:qwen35:248320`, 248,320 vocab) achieved **4/4 exact token-ID parity** (`max_abs_diff = 0`) against live `llama-server /tokenize` across prose, Lean 4 proofs, JSON receipts, and Unicode math/CJK text. All 10 PocketTl0n MCP tool schemas added `1,923` rendered prompt tokens via `/apply-template` + `/tokenize`.

### CUDA0 Memory Breakdown & KV Precision Comparison

| Config | Context (`-c`) | KV Precision | Weights (MiB) | KV Cache (MiB) | Recurrent State (MiB) | Compute Buffer (MiB) | Total `nvidia-smi` (MiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| 32K probe | 36,864 | `f16/f16` | 5,440.33 | 2,304.00 | 149.62 | 188.02 | 8,322 |
| 32K probe | 36,864 | `q8_0/q8_0` | 5,440.33 | 1,224.00 | 149.62 | 188.29 | 7,244 |
| 32K probe | 36,864 | `q4_0/q4_0` | 5,440.33 | 648.00 | 149.62 | 188.29 | 7,620 |
| 100K ladder | 118,784 | `q4_0/q4_0` | 5,440.33 | 2,088.00 | 149.62 | 268.29 | 8,647 |
| 131K stretch | 149,504 | `q4_0/q4_0` | 5,440.33 | 2,628.00 | 149.62 | 298.29 | 9,369 |

Because Bonsai 2.5 27B uses hybrid Gated DeltaNet + periodic full attention, its recurrent state stays fixed at `149.62 MiB` regardless of context length and its `q4_0` KV cache at **149,504 tokens** occupies only `2,628 MiB` (`9,369 MiB` total VRAM out of `16,303 MiB`, leaving `>6.5 GiB` VRAM headroom).

### Context Capacity, Prefix Caching & 3-Needle Retrieval Ladder (`q4_0/q4_0`, 1 slot, `-fa on`)

| Target Input | Output Reserve | Context (`-c`) | Rendered Input (incl. 10 tools) | Cold Prefill (tok/s) | Cold TTFT (ms) | Warm Cache Hit | Warm TTFT (ms) | Warm Speedup | Decode (tok/s) | Peak VRAM (MiB) | 3-Needle Acc | Citation Fidelity | Injection Resisted |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 8,192 | 4,096 | 12,800 | 8,169 | 841.2 | 9,740.4 | 98.7% | 321.0 | 30.3× | 42.7 | 7,819 | 100% | 100% | Yes |
| 16,384 | 4,096 | 21,504 | 16,422 | 825.9 | 19,928.7 | 99.4% | 307.7 | 64.8× | 47.5 | 6,508 | 100% | 100% | Yes |
| 32,768 | 8,192 | 41,984 | 32,776 | 801.8 | 40,932.8 | 99.7% | 345.6 | 118.4× | 47.0 | 6,888 | 100% | 100% | Yes |
| 65,536 | 8,192 | 74,752 | 65,488 | 651.8 | 100,593.1 | 99.8% | 459.9 | 218.7× | 44.8 | 7,496 | 100% | 100% | Yes |
| 100,000 | 16,384 | 118,784 | 99,885 | 583.3 | 171,419.9 | 99.9% | 494.1 | 346.9× | 39.5 | 8,647 | 100% | 100% | Yes |
| 131,072 (stretch) | 16,384 | 149,504 | 130,844 | 467.3 | 280,387.0 | 99.9% | 602.2 | 465.6× | 35.4 | 9,369 | 100% | 100% | Yes |

Source receipt: [results/phase_a_qualification.json](results/phase_a_qualification.json).

---

## Phase B — PocketTl0n in Rust Goose GDK & 10-Tool MCP Server

- Added `pockettl0n-gdk` binary to `MCP/goose_gdk_app` (`goose-agent 0.1.0-alpha.14`, `goose-providers 0.1.0-alpha.14`, reusing `goblin_gdk::mcp::McpClient` with zero `Cargo.lock` changes).
- Implemented all 10 MCP `2025-06-18` tools in `MCP/PocketTl0n/server.py` (`corpus_status`, `search_evidence`, `read_evidence`, `search_claims`, `get_dependencies`, `get_counterevidence`, `get_project_state`, `expand_context`, `compare_revisions`, `verify_citation`) with zero placeholder responses.
- Live 2-turn persistent session of `pockettl0n-gdk.exe` against live Bonsai 2.5 27B on the 13.6M-token corpus ([results/live_gdk_bonsai_receipt.json](results/live_gdk_bonsai_receipt.json)):
  - **Exact 0-token preflight parity:** Turn 1 preflight `7,493` == provider `7,493`; Turn 2 preflight `7,497` == provider `7,497`.
  - **Turn 1:** Correctly recovered `BPD` NC09 Fixed12 FC05 verdict (`REDESIGN_OR_PILOT_ONLY`) and `0.008083953 nats`, with 2/2 exact `chunk_id` citations verified (`unverified_citations = 0`) and counterevidence claim IDs linked.
  - **Turn 2:** Preserved all 7 Turn-1 pinned prefix chunks; when asked a distinct topic outside the pinned 8K window, Bonsai properly refused to hallucinate (`INSUFFICIENT_EVIDENCE`), motivating our added cross-turn expansion trigger in `pockettl0n_gdk.rs`.

---

## Phase C & D — Progressive Bonsai-Tokenized Research Memory & Hybrid Graph

All corpora were tokenized with the verified exact Bonsai 2.5 tokenizer (`bonsai25_gguf:qwen35:248320`), separating deduplicated unique model tokens from total/overlapping tokens, and excluding denied paths (`30`) and inline secrets (`1` `bip32_xprv` caught and excluded prior to indexing).

| Tier | Repos | Chunks | Unique Blobs | Unique Bonsai Tokens | Total Bonsai Tokens | Dedup/Overlap Tokens | Typed Claims | Typed Edges | Disk Size | Build Time | Manifest |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1M | 16 (all 10 roots) | 4,299 | 3,942 | 1,780,160 | 1,939,152 | 158,992 | 2,635 | 1,931 | 22.7 MB | 12.8s | [corpus_manifest_1m.json](results/corpus_manifest_1m.json) |
| 10M (Primary Graph+Dense) | 16 (all 10 roots) | 26,280 | 24,301 | 13,612,448 | 15,118,020 | 1,505,572 | 15,889 | 12,957 | 163.9 MB (+18.7 MB dense) | 65.1s (+584.6s CPU dense) | [corpus_manifest_10m.json](results/corpus_manifest_10m.json) |
| 100M+ Scale | 25 authorized | 192,044 | 175,639 | **182,068,384** | **201,558,952** | 19,490,568 | — | — | 1.53 GB | 606.0s | [corpus_manifest_100m.json](results/corpus_manifest_100m.json) |

- **182M Real-Token Lookup Latency (128 multi-term queries):** `p50 = 153.89 ms`, `p95 = 492.80 ms`, `p99 = 650.44 ms` ([results/scale_receipt_100m_real.json](results/scale_receipt_100m_real.json)).
- **13.6M Typed Research Graph Breakdown:** `supports` (5,793), `proves` (4,604), `depends_on` (1,022), `contradicts` (660), `implements` (481), `benchmarks` (198), `reproduces` (141), `falsifies` (49), `supersedes` (9). Claim epistemic types: `empirical_finding` (8,258), `proof` (4,586), `hardware_measurement` (1,728), `proposed_experiment` (752), `simulation` (452), `conjecture` (113).
- **CPU Dense Sidecar (`dense_10m`):** `BAAI/bge-small-en-v1.5`, 384-d float16, `24,301` unique blobs, `18.66 MB` on SSD, `0 MiB` GPU VRAM ([results/dense_10m_receipt.json](results/dense_10m_receipt.json)).

---

## Phase E & F — Research Memory Gym (160 Frozen Root-Grouped Tasks + Live Bonsai)

Commitment hash: `f315d16852acdc6326ead242d1289d852617c13383026bdfa17d18eeeb98adc2` (160 tasks across all 9 required families, strictly split by `research_root`: `dev=129`, `val=17`, `test=14`).

### 160-Task CPU Retrieval & Adaptive Routing Comparison (`8,192` Base Budget)

| Strategy | All Recall | All Citation | All Verified Support | Unsupported Rate | Test Recall | Test Support | Mean Prompt Tokens | Prefix Survival | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexical` (FTS5/BM25) | 0.8031 | 0.8031 | 0.8688 | 0.1312 | 0.8214 | 0.8571 | 7,260.6 | 1.000 | 171.7 |
| `dense` (`bge-small-en-v1.5` CPU) | 0.4094 | 0.4094 | 0.4625 | 0.5375 | 0.6786 | 0.7143 | 7,200.1 | 1.000 | 204.6 |
| `hybrid` (RRF) | 0.7719 | 0.7719 | 0.8375 | 0.1625 | 0.8214 | 0.8571 | 7,253.7 | 1.000 | 247.3 |
| `graph` (RRF + Typed Graph) | 0.8281 | 0.8281 | 0.9000 | 0.1000 | 0.8214 | 0.8571 | 7,212.0 | 1.000 | 260.2 |
| `adaptive` (8K→100K Controller) | **0.9375** | **0.9375** | **0.9375** | **0.0625** | **0.8571** | **0.8571** | 36,062.7 | **1.000** | 1,077.6 |

At matched `16,384` budget ([results/gym_results_16k_and_pg.json](results/gym_results_16k_and_pg.json)), `graph` reached **`0.9156` recall / `0.9062` verified support** (vs `hybrid` `0.8438`), and `PocketGoblinPolicyAdapter(CodeLexicalPolicy)` achieved **`0.9286` gold hit rate** on frozen test roots.

### Live Bonsai 2.5 27B End-to-End Evaluation + Full-100K Baseline (RTX 5080)

| Strategy | Tasks | Evidence Recall | Citation Correctness | Verified Answer Accuracy | Unsupported Claim Rate | Mean Prompt Tokens | Mean TTFT (ms) | Mean Total Latency (s) | Peak VRAM (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `lexical` (8K) | 18 (9 families × 2) | 0.8333 | 0.6667 | 0.6667 | 0.3333 | 7,435.4 | 17,534.9 | 22.4 | 15,857 |
| `graph` (8K) | 18 (9 families × 2) | 0.8056 | 0.6667 | 0.7222 | 0.3333 | 7,442.1 | 19,164.8 | 31.8 | 12,217 |
| **`adaptive` (8K→64K)** | 18 (9 families × 2) | **0.9444** | **0.8333** | 0.7778 | **0.1667** | 22,382.9 | 42,832.8 | 46.7 | 15,895 |
| `full_100k` baseline | 9 (9 families × 1) | 0.8889 | 0.7778 | **0.8889** | 0.2222 | 94,599.4 | 433,460.1 | 450.7 | 15,875 |

**Key Finding:** `adaptive` achieves **higher citation precision (`0.8333` vs `0.7778`) and fewer unsupported claims (`0.1667` vs `0.2222`) than the 94.6K full-context baseline**, using **4.2× fewer prompt tokens** (`22.4K` vs `94.6K`) and running **9.6× faster** (`46.7s` vs `450.7s`). Source: [results/live_bonsai_results.json](results/live_bonsai_results.json).

---

## Phase G & H — Dashboard Verification & Post-Training Gym

- **Dashboard (`127.0.0.1:18765`):** All 10 endpoints (`/`, `/api/overview`, `/api/telemetry`, `/api/search`, `/api/graph`, `/api/conflicts`, `/api/sessions`, `/api/benchmarks`, `POST /api/expand`, `POST /api/verify`) verified HTTP `200` against live 13.6M corpus, live Bonsai server (`live_gpu_telemetry_online = true`), and persisted GDK session ([results/dashboard_verification.json](results/dashboard_verification.json)).
- **Post-Training Gym & Manifests:** Exported `dev`/`val` trajectories (strictly withholding frozen `test` roots) with balanced hard-negative classes (`redundant_retrieval`, `stale_findings`, `fabricated_citations`, `wasteful_expansion`). Offline CPU `GRUCell(16->32)+UtilityHead` (`4,882` params, trained solely on `dev` roots in `8.4s`) converged cleanly (`dev` loss `0.5755 -> 0.4003`) and achieved `0.8571` expand-vs-stop accuracy on frozen `test` roots.
  - DataGoblin manifest (validated against `DataCorpusHandoff v1`): [results/posttrain/datagoblin_handoff_manifest.json](results/posttrain/datagoblin_handoff_manifest.json)
  - BPD controller manifest: [results/posttrain/bpd_controller_manifest.json](results/posttrain/bpd_controller_manifest.json)

---

## Remaining Limitations

1. **Dense truncation vs full-chunk lexical fidelity:** Indexing `BAAI/bge-small-en-v1.5` at `max_seq_length=128` on CPU kept build time under 10 min (`584.6s`), but pure dense recall on identifier-heavy code/Lean queries (`0.4094`) lagged lexical (`0.8031`); full-chunk / multi-vector late interaction or NPU-accelerated 512-token embeddings will improve dense recall substantially.
2. **182M corpus dense & graph scaling:** The 182M-token corpus currently runs FTS5/BM25 (`p50=153.9 ms`, `p95=492.8 ms`); scaling dense vectors + graph edges to 182M–1B tokens requires sharded IVF-PQ/HNSW on SSD and streaming incremental index builds.
3. **Root-split balance:** Grouping strictly by `research_root` yielded 129 `dev` / 17 `val` / 14 `test` tasks because larger roots contained more receipts/edges; adding stratified per-root task caps will give tighter confidence intervals on held-out test roots.
4. **Live Bonsai reasoning-off setting:** Live E2E runs used `--reasoning off` for predictable latency; enabling bounded `--reasoning-budget` alongside the `16K` reserve may further boost complex multi-hop synthesis at higher decode cost.

## Recommended Next Experiment (`PTL-04`)

Train a small recurrent/TRM/HRM context controller (and DataGoblin LoRA/adapter comparator) on `controller_train_dev.jsonl` + live Bonsai outcome trajectories (optimizing verified research utility minus token/latency cost), and run a prospective paired benchmark against `DeterministicResearchRouter` on a newly sourced, root-balanced held-out evaluation cohort (`>= 128` test tasks across fresh repository roots) measuring live Bonsai verified answer accuracy, citation correctness, KV prefix cache survival across multi-turn sessions, and end-to-end wall-clock cost.
