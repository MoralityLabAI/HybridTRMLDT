# YaRN, Relational Memory, and Context Packing in the 2025 Era of Reasoners

**PocketTl0n Literature Synthesis & Architectural Inspiration Blueprint (PTL-07 Prep)**

This report synthesizes 16 foundational papers and technical reports spanning RoPE/YaRN context scaling, 2025 long-context failure modes, relational/bi-temporal memory graphs, flow-pruned graph context packing, extractive pruning, KV-cache-aware RAG serving, and RL-trained context folding — mapped directly onto PocketTl0n's existing modules (`store.py`, `repo_rag.py`, `retrieval.py`, `policies.py`, `dual_loop.py`, `server.py`) and DataGoblin's controller training loop.

---

## 1. Corpus of Verified Papers (2023–2025)

### A. Positional Scaling (YaRN) & Why Raw Long Context Still Collapses

| Paper | Venue / ID | Core Mechanism | Direct Signal for PocketTl0n + Bonsai 2.5 27B |
|---|---|---|---|
| **YaRN: Efficient Context Window Extension of LLMs** (Peng et al.) | ICLR 2024 · [`arXiv:2309.00071`](https://arxiv.org/abs/2309.00071) | **NTK-by-parts** frequency-band RoPE interpolation (preserving high-frequency local positional resolution while interpolating low frequencies) + **attention temperature scaling** ($\sqrt{1/t}$) to prevent attention entropy flattening. | Explains why Bonsai 2.5 27B runs stably out to 100K–131K structurally, yet attention entropy still diffuses when packing noisy chunks. |
| **LongRoPE2: Near-Lossless LLM Context Window Scaling** (Microsoft Research) | Feb 2025 · [`arXiv:2502.20082`](https://arxiv.org/abs/2502.20082) | Identifies under-trained high RoPE dimensions as the OOD culprit; uses **needle-driven evolutionary search** for non-uniform per-dimension scaling + **mixed short/long window fine-tuning**, retaining >98.5% short-context reasoning at 128K with ~10B tokens. | Sets the blueprint if we ever extend a local DataGoblin / Bonsai checkpoint's native context without paying a short-context reasoning tax. |
| **Qwen3 Technical Scaling (YaRN + Thinking Budgets)** (Alibaba Qwen Team) | 2025 | Dual thinking/non-thinking modes with explicit reasoning token budgets + official YaRN RoPE scaling up to 1M tokens in vLLM/SGLang. | Mirrors PocketTl0n's explicit `output_reserve` / reasoning-budget accounting and confirms that reasoning effort must be budgeted separately from retrieved context. |
| **NoLiMa: Long-Context Evaluation Beyond Literal Matching** (Modarressi et al.) | ICML 2025 · [`arXiv:2502.05167`](https://arxiv.org/abs/2502.05167) | Removes lexical overlap between query and needle; **11 of 13 >=128K models drop below 50% of short-context accuracy by 32K**, and Chain-of-Thought does not rescue them. | Directly corroborates our live RTX 5080 Bonsai 2.5 27B qualification (`100%` citation validity at `4K–32K` vs `0` chunk citations at `96K`). |
| **Context Rot** (Hong, Troynikov, Huber — Chroma) | Jul 2025 · Chroma Technical Report | Measures non-uniform accuracy decay across 18 frontier models driven by **topical distractor density**, middle-position bias, and unstructured history accumulation. | Validates PocketTl0n's PTL-03R/06 finding: keep Bonsai inside `4K–32K` dense, low-distractor packets and solve 100M–1B scale in external memory. |

---

### B. Relational Memory Architectures (Bi-Temporal Graphs & Zettelkasten Evolution)

| Paper | Venue / ID | Core Mechanism | Direct Signal for PocketTl0n |
|---|---|---|---|
| **Zep / Graphiti: A Temporal Knowledge Graph Architecture for Agent Memory** (Rasmussen et al.) | Jan 2025 · [`arXiv:2501.13956`](https://arxiv.org/abs/2501.13956) | **Bi-temporal 4-timestamp model** (`created_at`, `valid_at`, `invalid_at`, `expired_at`) tracking *event validity time* separately from *ingestion/invalidation time*; resolves contradictions without erasing history. | Upgrades PocketTl0n's binary `is_superseded` flag on chunks/claims into exact **bi-temporal validity windows** (`valid_from_commit_ts`, `invalid_at_commit_ts`, `ingested_at`, `expired_at`) for chronological research reconstruction. |
| **A-MEM: Agentic Memory for LLM Agents** (Xu et al.) | Feb 2025 · [`arXiv:2502.12110`](https://arxiv.org/abs/2502.12110) | **Zettelkasten-inspired** atomic notes with dynamic bidirectional linking and **retroactive memory evolution** (ingesting a new note triggers updates to tags/descriptions of earlier related notes). | Maps directly onto our writable `RepoAnnotationStore` overlay (`annotate_repo`): new experiments/falsifications can attach retroactive Zettelkasten backlinks & context refinements to older repos/claims without mutating the immutable DB. |
| **Mem0 & Mem0g: Scalable Long-Term Memory** (Chhikara et al.) | Apr 2025 · [`arXiv:2504.19413`](https://arxiv.org/abs/2504.19413) | Fact extraction + `ADD/UPDATE/DELETE/NOOP` consolidation + directed labeled entity-relation graph (`Mem0g`); cuts token expenditure by >90% and p95 latency by ~91% vs full-history context on LOCOMO. | Complements our `YARN-01B` episodic memory bridge (YaRN-MCP + Hindsight) with explicit graph-level consolidation for multi-session research state. |

---

### C. Relational Graph Retrieval & Flow-Pruned Context Packing

| Paper | Venue / ID | Core Mechanism | Direct Signal for PocketTl0n |
|---|---|---|---|
| **HippoRAG 2: From RAG to Memory (Non-Parametric Continual Learning)** (Gutiérrez et al.) | Feb 2025 · [`arXiv:2502.14802`](https://arxiv.org/abs/2502.14802) | **Personalized PageRank (PPR)** over a unified **phrase + passage** graph with online filtering; recovers associative multi-hop memory *without* sacrificing single-hop factual recall. | PocketTl0n already indexes `63,653` symbols, `208,472` typed claims, `227,768` typed edges, and `565,610` chunks. Running lightweight sparse PPR from exact-ID/symbol seeds over `(symbol <-> chunk <-> claim <-> edge <-> chunk)` adds true associative multi-hop recall on CPU in milliseconds. |
| **PathRAG: Pruning Graph-based RAG with Relational Paths** (Chen et al.) | Feb/Nov 2025 · [`arXiv:2502.14902`](https://arxiv.org/abs/2502.14902) | Replaces redundant graph-neighborhood dumping with **flow-based pruning of reliable relational paths**, serialized as structured sequences and **ordered to place highest-reliability paths at prompt boundaries** (defeating Lost-in-the-Middle). | **High-leverage upgrade for `policies.py`:** serialize compact `(Entity/Symbol -> Claim -> Counterevidence/Revision)` chains with U-shaped reliability ordering (strongest support at start & end, lower-priority context in the middle). |
| **SubgraphRAG: Simple is Effective in KG-Based RAG** (Li et al.) | ICLR 2025 · [`arXiv:2410.20724`](https://arxiv.org/abs/2410.20724) | Lightweight MLP parallel triple scorer equipped with **Directional Structural Distance Encoding (DDE)** — explicitly encoding forward/reverse hop distance from query entities so small models (8B–27B) reason cleanly over right-sized subgraphs. | Explains why our PTL-04A/06 selectors hit a readout ceiling without topological features; adding `(d_fwd, d_rev)` from symbol/ID seeds directly enriches selector state representations. |

---

### D. Extractive Span Pruning & Side-Model Distillation

| Paper | Venue / ID | Core Mechanism | Direct Signal for PocketTl0n |
|---|---|---|---|
| **Provence: Efficient & Robust Context Pruning for RAG** (Chirkova et al.) | ICLR 2025 · [`arXiv:2501.16214`](https://arxiv.org/abs/2501.16214) | Unified DeBERTa-class **reranker + sentence-level binary sequence pruner** running in a single fast pass; drops irrelevant sentences before generation with near-zero quality loss. | Directly addresses PTL-04A's finding (`71%` irrelevant tokens in 8K packets vs `~773`-token oracle). Extractive span pruning preserves exact `visible_char_span` provenance so `verify_citation` stays airtight. |
| **EXIT: Context-Aware Extractive Compression for RAG** (Hwang et al.) | Dec 2024 / 2025 · [`arXiv:2412.12559`](https://arxiv.org/abs/2412.12559) | Parallelizable sentence classification conditioned on *both* local passage context and query complexity, avoiding both slow abstractive rewriting and context-blind sentence clipping. | Clean CPU/NPU-friendly blueprint for fine-grained evidence selection inside `evidence_units.py` without sacrificing verbatim quote fidelity. |
| **Search-o1: Agentic Search-Enhanced Large Reasoning Models** (Li et al.) | EMNLP 2025 · [`arXiv:2501.05366`](https://arxiv.org/abs/2501.05366) | **Reason-in-Documents** side-module analyzes and distills raw retrieved documents *outside* the primary reasoning trace, injecting only clean distilled findings back into the main chain. | Ideal **NPU + GPU split**: run a local XDNA2 NPU model (`dory-1.0-4b` / `bonsai-2:4b` at `0 MiB` GPU VRAM) as a citation-bound Reason-in-Documents reader feeding clean evidence packets to Bonsai 2.5 27B on the RTX 5080. |

---

### E. Context Folding, Multi-Conv RL & KV-Cache-Preserving Packing

| Paper | Venue / ID | Core Mechanism | Direct Signal for PocketTl0n + DataGoblin |
|---|---|---|---|
| **Search-R1** (Jin et al.) | Mar 2025 · [`arXiv:2503.09516`](https://arxiv.org/abs/2503.09516) | Pure RL (GRPO/PPO) for interleaved reasoning + search with **retrieved-token loss masking** so external environment tokens do not destabilize policy gradients. | Essential gradient-masking rule when training DataGoblin controllers on PocketTl0n multi-round retrieval rollouts. |
| **MEM1: Synergizing Memory and Reasoning** (Zhou et al.) | Jun 2025 · [`arXiv:2506.15841`](https://arxiv.org/abs/2506.15841) | RL-trained **constant-size internal working memory state** updated every turn to jointly consolidate new observations and evict stale ones, bounding prompt growth across long horizons. | Validates constant-budget state maintenance over unbounded chat-history concatenation. |
| **MemAgent** (Yu et al.) | Jul 2025 · ICLR 2026 Oral · [`arXiv:2507.02259`](https://arxiv.org/abs/2507.02259) | Reads ultra-long documents in segments with a dynamic **memory-overwrite** loop trained via multi-conversation DAPO; 8K–32K trained models extrapolate to **3.5M tokens**. | Directly applicable to scanning huge repositories or 100K+ papers through Bonsai 27B in fixed 8K–16K chunks without suffering `96K` Context Rot. |
| **ReSum / ReSum-GRPO** (Tongyi Lab / CUHK et al.) | Sep 2025 · [`arXiv:2509.13313`](https://arxiv.org/abs/2509.13313) | Periodic context summarization for indefinite exploration + **advantage broadcasting** across segmented trajectory summaries so mid-sized (30B) reasoners match frontier search agents. | Directly transferable to Bonsai 2.5 27B + PocketTl0n long investigations (`workspace.py` / `SessionStore`). |
| **Context-Folding / FoldGRPO** (Sun et al.) | Oct 2025 · [`arXiv:2510.11967`](https://arxiv.org/abs/2510.11967) | Procedural **branch-and-fold** working memory: spawn a sub-trajectory to investigate a sub-question, collapse raw search clutter, and fold only a structured, verified outcome back into the main thread (**10× smaller active context**). | **Top MCP architectural addition (`fold_context`):** branch a sub-investigation on a repo/theorem, keep full provenance in `SessionStore`, and fold back a compact citation-pinned brief into the main Bonsai prompt. |
| **CacheBlend** (Yao et al.) & **Block-Attention** (Ma et al.) | EuroSys 2025 Best Paper [`arXiv:2405.16444`](https://arxiv.org/abs/2405.16444) · [`arXiv:2409.15355`](https://arxiv.org/abs/2409.15355) | **CacheBlend** reuses precomputed per-chunk KV caches (even from CPU RAM/SSD) regardless of prefix order by selectively recomputing ~15% high-deviation tokens (`2.2–3.3×` lower TTFT); **Block-Attention** uses RoPE re-rotation over independent cached blocks (`98.7%` TTFT drop at 32K). | Inspires **canonical block-ordered packing** in `policies.py` (immutable Mandatory -> stably ordered Protected -> Replaceable tail) to maximize `llama.cpp` KV slot reuse now and expose clean per-block offsets for future KV blending. |

---

## 2. Six Concrete Inspirations to Build Into PocketTl0n (PTL-07 Roadmap)

Ordered by **highest signal-to-engineering-cost ratio** on our existing `268.97M`-token unified corpus & 14-tool MCP server:

1. **PathRAG Flow-Pruned Relational Path Packing + U-Shaped Ordering (`policies.py` / `retrieval.py`)**
   - *Inspired by:* PathRAG (`2502.14902`), Chroma Context Rot (2025), NoLiMa (`2502.05167`).
   - *Design:* Add a `path_pruned_pack` mode that traces reliability-weighted multi-hop chains (`Symbol -> Chunk -> Typed Claim -> Superseding/Contradicting Chunk`), prunes redundant sibling chunks from the same path, and orders selected blocks in a **U-shape** (top-reliability primary evidence at the *start* and *end* of the packet, supporting background in the middle, canonical stable prefix order for Mandatory/Protected blocks to preserve KV cache reuse).
   - *Cost:* Pure stdlib Python; immediately testable against PTL-03R/05/06 frozen confirmation tasks.

2. **HippoRAG-2 Sparse Personalized PageRank over Symbols + Claims + Chunks (`retrieval.py` / `repo_rag.py`)**
   - *Inspired by:* HippoRAG 2 (`2502.14802`), SubgraphRAG DDE (`2410.20724`).
   - *Design:* Seed a sparse bipartite/tripartite random walk from `lookup_symbol` / `ExactIdentifierIndex` hits + top BM25 anchors across `repo_symbols`, `claims`, and `edges` (`proves`, `depends_on`, `contradicts`, `supersedes`, `reproduces`), recording directional hop distance `(d_fwd, d_rev)` as explicit features for both deterministic ranking and learned selectors.
   - *Cost:* Pure stdlib CPU (`< 20 ms` over local SQLite neighborhood), `0 MiB` GPU VRAM.

3. **Bi-Temporal Validity & Zettelkasten Retroactive Evolution (`store.py` / `repo_rag.py`)**
   - *Inspired by:* Zep / Graphiti (`2501.13956`), A-MEM (`2502.12110`), Mem0g (`2504.19413`).
   - *Design:* Extend our writable annotation overlay (`RepoAnnotationStore`) into a **Zettelkasten Note & Bi-Temporal Claim Ledger** storing `(created_at, valid_at, invalid_at, expired_at)` plus retroactive bidirectional links whenever a newer commit/experiment supersedes, reproduces, or falsifies an older claim — surfacing both *"what is currently true"* and *"what was known as of date/commit T"* without mutating the immutable corpus DB.

4. **Context-Folding MCP Primitive (`fold_context` / Sub-Thread Branching in `server.py` & `SessionStore`)**
   - *Inspired by:* Context-Folding / FoldGRPO (`2510.11967`), ReSum (`2509.13313`), MEM1 (`2506.15841`), MemAgent (`2507.02259`).
   - *Design:* Expose a `fold_context` MCP tool (and 3D Library Reading-Desk action) that branches a bounded sub-investigation (e.g., traversing 32 chunks across 4 repos), compresses intermediate tool clutter into a **citation-pinned folded state** (`folded_summary`, `pinned_chunk_ids`, `visible_char_spans`, `unresolved_gaps`), and restores a compact `<= 8K` working context for Bonsai 2.5 27B.

5. **Span-Preserving Extractive Sentence Pruner + NPU Reason-in-Documents (`evidence_units.py` + XDNA2 NPU)**
   - *Inspired by:* Provence (`2501.16214`), EXIT (`2412.12559`), Search-o1 (`2501.05366`).
   - *Design:* Two-tier compression before Bonsai 27B:
     - *Fast CPU tier:* Context-aware sentence/block scoring that clips boilerplate while emitting exact `(visible_char_start, visible_char_end)` intervals for `verify_citation`.
     - *Optional XDNA2 NPU tier (`0 MiB` GPU VRAM):* Serve `dory-1.0-4b` or `bonsai-2:4b` via Dexy's NPU Runner as a Search-o1 Reason-in-Documents distiller that turns noisy multi-file dumps into citation-anchored evidence notes.

6. **Canonical Prefix-Block Packing & KV-Aware Replacement (`controller.py` / `policies.py`)**
   - *Inspired by:* CacheBlend (`2405.16444`), Block-Attention (`2409.15355`).
   - *Design:* Keep `Mandatory` and stably sorted `Protected` chunks strictly pinned at the front of the rendered prompt in deterministic `content_sha256` block order so `llama-server` retains >90% KV cache reuse across turns even while `Replaceable` tail chunks swap; emit exact `block_token_spans` in every packet receipt for future CacheBlend/LMCache selective recomputation.
