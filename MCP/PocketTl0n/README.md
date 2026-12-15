# PocketTl0n — PTL-01 / PTL-02 / PTL-03

PocketGoblin's research-program-scale successor: an immutable, revision-bound external research memory engine, hybrid CPU/SSD retrieval + typed research graph, adaptive prefix-preserving context controller, localhost observability dashboard, post-training controller gym, and Rust Goose GDK app (`pockettl0n-gdk`) qualified end-to-end against **Ternary Bonsai 2.5 27B (`PTQ1_0`)** on a 16 GB RTX 5080 Laptop GPU.

Full measured results, tables, receipts, and limitations are recorded in [PTL02_03_REPORT.md](PTL02_03_REPORT.md).

## Architecture

| Component | Path | Role |
|---|---|---|
| PTL-01 baseline | `MCP/PocketTl0n/pockettl0n.py` | Preserved immutable SQLite FTS5 3-tool pilot (9/9 original tests intact) |
| Exact Bonsai tokenizer | `MCP/PocketTl0n/tokenizer.py` | Reconstructs exact 248,320-token BPE directly from GGUF (4/4 ID parity with `llama-server /tokenize`) + `/apply-template` + `/tokenize` preflight |
| Immutable store & sessions | `MCP/PocketTl0n/store.py` | Content-addressed deduplicated `blobs`, provenance-bound `chunks`, FTS5, 6-type `claims`, 9-type `edges`, injection flagging, separate writable `SessionStore` |
| Opt-in corpus builder | `MCP/PocketTl0n/corpus.py` | Multi-repo Git provenance, secret/credential/PII exclusion filter, prior-revision history, structure-aware chunking, claim & graph extraction |
| Hybrid retrieval & graph | `MCP/PocketTl0n/retrieval.py` | CPU/SSD `BAAI/bge-small-en-v1.5` float16 memmap sidecar (0 MiB GPU VRAM), FTS5/BM25, Reciprocal Rank Fusion (RRF), multi-hop typed graph traversal |
| Adaptive context controller | `MCP/PocketTl0n/controller.py` | Deterministic 8K–100K ladder with append-only prefix-cache preservation, interchangeable `ResearchRouter` ABC, `PocketGoblinPolicyAdapter` (MCP-02/03 compatible) |
| 10-tool MCP 2025-06-18 server | `MCP/PocketTl0n/server.py` | `corpus_status`, `search_evidence`, `read_evidence`, `search_claims`, `get_dependencies`, `get_counterevidence`, `get_project_state`, `expand_context`, `compare_revisions`, `verify_citation` |
| Rust Goose GDK app | `MCP/goose_gdk_app/src/bin/pockettl0n_gdk.rs` | `ResearchContextOperation`, exact `/apply-template` + `/tokenize` preflight, output/reasoning reserves, persistent sessions, citation verification, incremental expansion |
| GPU qualification harness | `MCP/PocketTl0n/qualify_bonsai.py` | Qualified `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` across 8K–131K stretch context ladder under `vramorama` |
| Research memory gym | `MCP/PocketTl0n/gym.py` | 160 independently sourced tasks grouped by research root across 9 task families, frozen splits, live Bonsai + 100K baseline |
| Localhost dashboard | `MCP/PocketTl0n/dashboard.py` | Lightweight stdlib HTTP server bound to `127.0.0.1:18765` covering corpus, GPU telemetry, context bar, graph SVG, conflicts, sessions & benchmarks |
| Post-training gym | `MCP/PocketTl0n/posttrain.py` | Verified-utility trajectory exporter, 4 hard-negative classes, CPU GRU recurrent controller smoke, DataGoblin (`DataCorpusHandoff v1`) & BPD manifests |

## Quick Reproduce (CPU-Only, No GPU Required)

```bash
# 1. All PTL-01 (9/9) and PTL-02/03 (5/5) Python unit & integration tests
python -m unittest discover -s MCP/PocketTl0n -p "test_*.py" -v

# 2. Rust Goose GDK build, unit tests (15/15), and end-to-end scripted smoke tests
cd MCP/goose_gdk_app
cargo build --release --locked
cargo test --release --locked
cd ../..
python MCP/goose_gdk_app/pockettl0n_smoke.py MCP/goose_gdk_app/target/release/pockettl0n-gdk
```

## Full Local Research Program Workflow (RTX 5080 + Bonsai 2.5 27B)

```bash
# Phase A: Qualify Bonsai 2.5 27B ternary across 8K–131K context ladder
python -m MCP.PocketTl0n.qualify_bonsai \
  --out MCP/PocketTl0n/results/phase_a_qualification.json --port 18847

# Phase C: Build progressive exact-Bonsai corpora outside Git (1M / 10M / 100M+ tokens)
python -m MCP.PocketTl0n.corpus /path/outside/git/ptl_10m.db \
  --target-tokens 14000000 --max-tier 2 \
  --manifest-out MCP/PocketTl0n/results/corpus_manifest_10m.json

# Phase B: Serve 10-tool MCP server or run Rust pockettl0n-gdk against local Bonsai
python -m MCP.PocketTl0n.server /path/outside/git/ptl_10m.db \
  --dense-dir /path/outside/git/dense_10m --session-db /path/outside/git/sessions.db

./target/release/pockettl0n-gdk \
  --db /path/outside/git/ptl_10m.db --dense-dir /path/outside/git/dense_10m \
  --session-db /path/outside/git/sessions.db --session-id sess_01 \
  --task "What was the registered verdict of BPD NC09 Fixed12 after FC05 calibration?" \
  --base-url http://127.0.0.1:18848/v1/ --model bonsai-2.5-27b --mode graph

# Phase F: Run 160-task frozen Research Memory Gym
python -m MCP.PocketTl0n.gym /path/outside/git/ptl_10m.db \
  --dense-dir /path/outside/git/dense_10m --out-dir /path/outside/git/gym_run --min-tasks 160

# Phase G: Launch localhost browser dashboard (127.0.0.1:18765)
python -m MCP.PocketTl0n.dashboard /path/outside/git/ptl_10m.db \
  --dense-dir /path/outside/git/dense_10m --session-db /path/outside/git/sessions.db \
  --results-dir MCP/PocketTl0n/results --port 18765

# Phase H: Export post-training trajectories, hard negatives & DataGoblin/BPD manifests
python -m MCP.PocketTl0n.posttrain /path/outside/git/ptl_10m.db \
  --gym-tasks /path/outside/git/gym_run/gym_tasks_frozen.json \
  --trajectories /path/outside/git/gym_run/trajectories_v2.jsonl \
  --out-dir /path/outside/git/posttrain
```

## Security & Corpus Hygiene

- Keep model weights, private corpus contents, credentials, and generated SQLite/dense databases strictly outside Git.
- All retrieved evidence is enclosed in `<untrusted_research_evidence ...>` envelopes with active prompt-injection flagging and explicit instruction-data separation.
- Secret/credential scanners exclude private paths (`denied_path`) and inline secrets (`bip32_xprv`, API keys, tokens, private keys) prior to indexing.
