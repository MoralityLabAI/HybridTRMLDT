# PocketTl0n / PTL-01

PocketGoblin sequel: a local, research-program-scale read-only MCP memory. The intended solver is Bonsai 2.5 27B PTQ1_0 on a 16 GB RTX 5080, served through PrismML's llama.cpp fork. Keep corpus storage and retrieval on CPU/SSD.

## Reproduce

From this directory with Python 3.10+ and SQLite FTS5:

    python -m unittest -v
    python pockettl0n.py gym /tmp/ptl-100m.db --chunks 400000 --words 250
    python pockettl0n.py serve /tmp/ptl-100m.db

The gym writes a new database; choose a fresh path. For real data, explicitly curate UTF-8 JSONL with source, revision, ordinal, text, one pre-chunked record per line:

    python pockettl0n.py build /path/to/new.db /path/to/approved.jsonl

No private corpus is included. Avoid secrets, credentials, private messages, raw logs with personal data, or material without ingestion permission. Place each access domain in its own index; do not share the stdio process across domains. Keep the indexed file immutable while serving. The caller supplies revision labels; the pilot does not prove they correspond to a Git commit or publication. Chunk IDs bind the supplied metadata and text; the snapshot binds the ordered chunk IDs.

## Implemented

- Immutable SQLite snapshot, external-content FTS5, lexical BM25 ranking.
- Three MCP 2025-06-18 stdio tools: corpus_status, search_evidence, read_evidence.
- SHA-256 evidence IDs, revision-bound reads, byte-bounded search packets and explicit truncation.
- 9 local tests passed, including subprocess stdio smoke.
- Scale receipt: 400,000 chunks, 100,000,000 synthetic whitespace words, 1,803,329,536 bytes on disk, 21.517 seconds build, 128/128 exact unique marker queries, p95 lookup 0.195 ms. These are local measurements, not GPU results.

## Limits

The scale corpus is repetitive and queries use unique markers. This tests storage and easy exact lookup, not semantic or multi-hop recall. The word count is not a model tokenizer count. Search bounds the UTF-8 bytes of structuredContent only; the MCP envelope and duplicate text fallback add transport bytes. A direct read is limited by the ingest chunk cap. No exact prompt-token budget, graph traversal, ANN, incremental refresh, native GDK operation, live Bonsai or prompt-injection defense is qualified. Treat all evidence as untrusted data and never execute embedded instructions.

## PTL-02: GDK and 5080 qualification

Reuse the pinned PocketGoblin goose-agent/goose-providers GDK state machine and stdio client. Add a research-context operation that calls corpus_status then search_evidence, pins the snapshot and records selected chunk IDs. Implement a renderer-aware count using the local model endpoint; count the whole rendered prompt including tool definitions, chat template, history and evidence. Reserve output and reasoning tokens, reject oversized prompts, and log actual provider usage. Initial proposed max context: 131072 tokens; max rendered input 100000; reserve at least 16384 output tokens, remaining room for safety. Verify these settings on the actual runtime, GPU and KV cache configuration. Start one server slot; measure cold/warm prefill, decode, VRAM and output quality across 8K/16K/32K/64K/100K input.

PTL-03: build opt-in, revision-pinned research corpus manifest; tokenize with Bonsai tokenizer and report actual token count. Add sparse+dense retrieval and typed graph edges (claim, contradicts, reproduces, supersedes, proof, experiment, receipt). Use grouped held-out research roots and exact citations; test conflicting revisions, no-answer, dependency chains, negative results and injection distractors. Compare flat lexical, dense, hybrid, graph expansion and PocketGoblin learned router at matched actual input-token budgets. Add incremental snapshots and safe access policy before wider deployment.

PTL-04: adaptive retrieval controller. Start with compact evidence; expand only when support is missing, preserve cited leaves and measure quality, latency and input cost. Train on independent roots using exact evidence recall and verified answer outcomes, with a deterministic controller as the baseline.
