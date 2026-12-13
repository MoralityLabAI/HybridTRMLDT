# PocketTl0n / YaRN: 2025-era reading shelf

Curated 2026-12-12 for the longitudinal research-memory layer and context-packing system. 30 publications (including earlier foundations and 2025 preprints published later); four unchanged CC BY 4.0 ICML PDFs in `pdfs/`; the remaining works have original publisher/preprint links in [catalog.json](catalog.json). This shelf is distinct from the researcher's private conversation archive. It contains no private chat material.

**Naming:** Peng et al.'s YaRN is a rotary position-embedding extension method. PocketTl0n's YaRN-MCP is a conversation-history and longitudinal research-memory application that also plans context windows. The two are complementary engineering layers. The relationality literature is conceptual or empirical work on human–AI interaction; it does not establish model consciousness or an intrinsic enduring relationship in the weights.

## Reading index

### relationality

- **Know Me, Respond to Me: Benchmarking LLMs for Dynamic User Profiling and Personalized Responses at Scale** (Jiang et al.; COLM 2025). [Original](https://arxiv.org/abs/2504.14225) · [PDF source](https://arxiv.org/pdf/2504.14225). Model evolving research preferences from explicit, reviewable evidence; evaluate outdated preferences.
- **PersonaMem-v2: Towards Personalized Intelligence via Learning Implicit User Personas and Agentic Memory** (Jiang et al.; 2025 preprint). [Original](https://arxiv.org/abs/2512.06688) · [PDF source](https://arxiv.org/pdf/2512.06688). Compare a bounded, readable researcher card with raw histories and test implicit preference errors.
- **4E cognition and the coevolution of human–AI interaction** (Noller; Discover Artificial Intelligence 5:323). [Original](https://link.springer.com/article/10.1007/s44163-025-00595-0) · [PDF source](https://link.springer.com/content/pdf/10.1007/s44163-025-00595-0.pdf). Conceptual framing: track the changing interaction and artifacts, rather than assigning a fixed persona.
- **Human-AI coevolution** (Pedreschi et al.; Artificial Intelligence 339 (2025), 104244). [Original](https://doi.org/10.1016/j.artint.2024.104244). Treat researcher-model feedback as a measurable longitudinal process; log corrections and changes in research choices.
- **Co-Creative Learning via Metropolis-Hastings Interaction between Humans and AI** (Okumura et al.; 2025 preprint). [Original](https://arxiv.org/abs/2506.15468) · [PDF source](https://arxiv.org/pdf/2506.15468). Use explicit proposal/acceptance events to study shared representations; this paper's naming game is not an LLM memory result.

### relational-memory

- **Zep: A Temporal Knowledge Graph Architecture for Agent Memory** (Rasmussen et al.; 2025 preprint). [Original](https://arxiv.org/abs/2501.13956) · [PDF source](https://arxiv.org/pdf/2501.13956). Bitemporal claims and entity links across chats and scientific artifacts.
- **A-MEM: Agentic Memory for LLM Agents** (Xu et al.; 2025 preprint). [Original](https://arxiv.org/abs/2502.12110) · [PDF source](https://arxiv.org/pdf/2502.12110). Zettelkasten-like notes with evolving links; keep original sources immutable.
- **Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory** (Chhikara et al.; 2025 preprint). [Original](https://arxiv.org/abs/2504.19413) · [PDF source](https://arxiv.org/pdf/2504.19413). Compare simple memory extraction/consolidation with the YaRN archive and graph variants.
- **Hindsight is 20/20: Building Agent Memory that Retains, Recalls, and Reflects** (Latimer et al.; 2025 preprint). [Original](https://arxiv.org/abs/2512.12818) · [PDF source](https://arxiv.org/pdf/2512.12818). Keep world facts, experiences, summaries and beliefs separate; source-bound recall before reflection.
- **From RAG to Memory: Non-Parametric Continual Learning for Large Language Models** (Jimenez Gutierrez et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/gutierrez25a.html) · [PDF](pdfs/2025-hipporag2.pdf). Personalized PageRank over passage/entity relationships, gated against lexical controls.
- **Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning** (Yan et al.; 2025 preprint; ACL 2026). [Original](https://arxiv.org/abs/2508.19828) · [PDF source](https://arxiv.org/pdf/2508.19828). Separate memory update proposals from answering; evaluate with human approval before enabling writes.

### packing

- **LongLLMLingua: Accelerating and Enhancing LLMs in Long Context Scenarios via Prompt Compression** (Jiang et al.; ACL 2024). [Original](https://aclanthology.org/2024.acl-long.91/) · [PDF source](https://aclanthology.org/2024.acl-long.91.pdf). Use query-aware pruning and reordering as a control, with exact protected source spans.
- **LLMLingua-2: Data Distillation for Efficient and Faithful Task-Agnostic Prompt Compression** (Pan et al.; Findings ACL 2024). [Original](https://aclanthology.org/2024.findings-acl.57/) · [PDF source](https://aclanthology.org/2024.findings-acl.57.pdf). CPU token-classification compression baseline; test loss of numbers, negations and citations.
- **Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory** (Suzgun et al.; 2025 preprint). [Original](https://arxiv.org/abs/2504.07952) · [PDF source](https://arxiv.org/pdf/2504.07952). Maintain validated reusable research strategies and counterexamples as versioned procedural memory.
- **Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models** (Zhang et al.; 2025 preprint). [Original](https://arxiv.org/abs/2510.04618) · [PDF source](https://arxiv.org/pdf/2510.04618). Incremental playbook edits, avoiding wholesale summary rewrites; evaluate preservation of hard-won details.
- **MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents** (Zhou et al.; 2025 preprint). [Original](https://arxiv.org/abs/2506.15841) · [PDF source](https://arxiv.org/pdf/2506.15841). Bound working state across turns and test reconstruction/abstention on research histories.
- **ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization** (Wu et al.; 2025 preprint). [Original](https://arxiv.org/abs/2509.13313) · [PDF source](https://arxiv.org/pdf/2509.13313). Segment an evidence investigation into resumable reasoning checkpoints with source references.
- **Scaling Long-Horizon LLM Agent via Context-Folding** (Sun et al.; 2025 preprint; ICML 2026). [Original](https://arxiv.org/abs/2510.11967) · [PDF source](https://arxiv.org/pdf/2510.11967). Branch research subtasks, fold completed branches into concise evidence receipts, keep raw branches recoverable.
- **AgentFold: Long-Horizon Web Agents with Proactive Context Management** (Ye et al.; 2025 preprint). [Original](https://arxiv.org/abs/2510.24699) · [PDF source](https://arxiv.org/pdf/2510.24699). Use fine versus coarse folding based on the needs of the remaining research task.
- **Agent Workflow Memory** (Wang et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/wang25bx.html) · [PDF](pdfs/2025-agent-workflow-memory.pdf). Retrieve reusable workflow recipes independently of historical facts.

### window

- **YaRN: Efficient Context Window Extension of Large Language Models** (Peng et al.; ICLR 2024). [Original](https://arxiv.org/abs/2309.00071) · [PDF source](https://arxiv.org/pdf/2309.00071). Use model-specific RoPE scaling only after native-window quality and rendered-token qualification.
- **LongRoPE2: Near-Lossless LLM Context Window Scaling** (Shang et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/shang25a.html) · [PDF](pdfs/2025-longrope2.pdf). Compare short/long quality and effective context, not advertised limits.

### runtime

- **DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads** (Xiao et al.; ICLR 2025). [Original](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5c1ddd2e59df46fd2aa85c833b1b36ed-Abstract-Conference.html) · [PDF source](https://proceedings.iclr.cc/paper_files/paper/2025/file/5c1ddd2e59df46fd2aa85c833b1b36ed-Paper-Conference.pdf). Investigate head-selective caching only if the local runtime and architecture support it.
- **KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction** (Kim et al.; NeurIPS 2025). [Original](https://arxiv.org/abs/2505.23416) · [PDF source](https://arxiv.org/pdf/2505.23416). Test repeated questions over one compressed cache against full prefill; separate KV compression from text selection.
- **CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion** (Yao et al.; EuroSys 2025). [Original](https://arxiv.org/abs/2405.16444) · [PDF source](https://arxiv.org/pdf/2405.16444). Stable document blocks and measured selective recomputation; do not assume arbitrary chunk KV caches are composable.
- **ParallelComp: Parallel Long-Context Compressor for Length Extrapolation** (Xiong et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/xiong25b.html) · [PDF source](https://raw.githubusercontent.com/mlresearch/v267/main/assets/xiong25b/xiong25b.pdf). Compare chunk-aware KV eviction with the existing native inference baseline.
- **RAPID: Long-Context Inference with Retrieval-Augmented Speculative Decoding** (Chen et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/chen25s.html) · [PDF source](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chen25s/chen25s.pdf). Explore a compact retrieval-conditioned drafter as a later performance study; require runtime support.

### evaluation

- **NoLiMa: Long-Context Evaluation Beyond Literal Matching** (Modarressi et al.; ICML 2025). [Original](https://proceedings.mlr.press/v267/modarressi25a.html) · [PDF](pdfs/2025-nolima.pdf). Add semantic bridges, distractors and low lexical overlap to the Bonsai context ladder.
- **LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory** (Wu et al.; ICLR 2025). [Original](https://arxiv.org/abs/2410.10813) · [PDF source](https://arxiv.org/pdf/2410.10813). Evaluate retrieval, updates, temporal reasoning, multi-session synthesis and abstention separately.

### survey

- **A Survey of Context Engineering for Large Language Models** (Mei et al.; 2025 preprint). [Original](https://arxiv.org/abs/2507.13334) · [PDF source](https://arxiv.org/pdf/2507.13334). Use as a map of acquisition, processing and management; prioritize primary experiments.

### Companion engineering note (not a peer-reviewed paper)

[Honcho / Plastic Labs, Memory as Reasoning (19 Aug 2025)](https://honcho.dev/blog/blog/memory-as-reasoning). Compare its evolving peer representations to our evidence-backed researcher card. Treat inferred profiles as hypotheses and keep them user-editable.

## Suggested reading order and concrete implementation experiments

Read Hindsight, Zep, A-MEM and PersonaMem-v2 for memory semantics; ACE, Context-Folding, ReSum, MEM1 and Dynamic Cheatsheet for working-state management; HippoRAG 2 and NoLiMa for associative retrieval and honest long-context evaluation. The 4E and coevolution papers motivate longitudinal study, not a claim about agent sentience. Paper benchmark numbers are author-reported and do not transfer automatically to Bonsai.

### YARN-PACK-01: source-grounded dual memory

Keep the existing PocketTl0n deterministic retrieval policy. Add an explicitly enabled, read-only longitudinal recall path. Store immutable conversation events (conversation/message IDs, actor, event time, source hash) separately from derived notes. Derived notes should carry a kind (user-stated intent, assistant suggestion, hypothesis, observation, procedure, correction), evidence pointers, recorded_at, valid_from/valid_until, and approval status. Preserve disagreement and history; a failed experiment stays searchable. Graphiti/Zep's temporal model and Hindsight's fact/experience/belief distinctions motivate this proposed schema. A-MEM motivates links that can be revised without rewriting source events.

Build a query-specific packet with a short researcher-approved card, selected conversation spans, primary research evidence, and a small list of unresolved requirements. The card can suggest direction, never certify a result. Use exact Bonsai tokenizer counts over the whole rendered input; keep output/reasoning reserve. Start with 512–2,048 tokens of longitudinal recall inside a total 4K–16K budget. Compare allocation ratios rather than simply adding tokens. Maintain user review and deletion propagation, project scoping, and local-only processing.

### YARN-PACK-02: foldable research workspace

Borrow the hierarchical branch/fold idea from Context-Folding and AgentFold, checkpointed state from ReSum/MEM1, and incremental playbook changes from ACE/Dynamic Cheatsheet. For each completed research subtask, retain the question, conclusion, exact evidence IDs/spans, uncertainty, and unresolved dependencies; leave raw events accessible by reference. Keep procedures separate from facts and use validation receipts before proposing a reusable procedure. Test no folding, periodic summary, source-linked fold, and extractive compression at matched total tokens. Protect theorem hypotheses, numeric values, negative findings, citation IDs, and negation. A compact summary is an index into evidence, not a substitute for evidence.

### YARN-PACK-03: associative retrieval and long-context efficiency

Try a bounded personalized PageRank or query-seeded graph walk (HippoRAG 2) over conversation themes and project artifacts, with identifier-aware lexical routing as a control. Evaluate on obscure associations, renamed experiments and cross-project transfer without giving the router answer labels. Keep text packing, positional scaling and KV compression as separate experimental axes. Compare native Bonsai 4K/16K/32K/64K/100K input where supported; only try alternative RoPE or cache methods after checking model/runtime compatibility. NoLiMa-style low-overlap questions help avoid easy exact-marker retrieval. CacheBlend, DuoAttention, KVzip, ParallelComp and RAPID are candidate runtime projects, not currently implemented in PocketTl0n.

### Evaluation and gates

Use fresh synthetic longitudinal research histories, split by independent researcher/project roots; preserve earlier exposed PTL roots as regression fixtures. Compare archive-only YaRN, corpus-only PocketTl0n, combined read-only retrieval, Hindsight, and source-linked folding. Record historical/temporal recall, speaker attribution, current-vs-superseded accuracy, false memory rate, primary-evidence support, generated answer quality, exact rendered tokens, local latency and deletion/correction fidelity. Add a blinded novelty task: ask for a testable connection between previously separate ideas, have a reviewer check whether it is genuinely new relative to the source history, and separate proposed novelty from verified results. Do not use GPU until a bounded experiment is authorized and the GPU is free.

## Copies and reproducibility

The four full PDFs are unchanged publisher versions copied from the PMLR volume's official GitHub assets. PMLR's [publication agreement](https://proceedings.mlr.press/pmlr-license-agreement.html) grants CC BY 4.0 with attribution linking to the original PMLR paper; each catalog entry supplies the author/title/publication link. Original source and destination Git blob hashes matched. The other sources remain links because direct downloads from this runtime fail DNS/connection checks and redistribution terms have not been confirmed per edition. Open access alone is not a license to republish. No papers were altered.

Run `python MCP/PocketTl0n/papers/fetch_papers.py --verify` to verify the bundled PDFs against the manifest. Run with `--list` to see availability, or `--fetch` on a network-enabled machine to retrieve missing PDF links for local reading into the ignored `local/` directory. `--fetch` never commits or uploads anything; check licenses before adding any downloaded file to Git. The downloaded copies are not promised to be the same preprint revision indefinitely; the script records local hashes and final URLs. Bibliographic metadata and design notes derive from abstracts and publisher records, not a full-text audit of every paper. No benchmark or application code changed.
