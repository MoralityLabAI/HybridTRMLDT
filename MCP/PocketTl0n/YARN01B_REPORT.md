# YARN-01B — Live Open-Source Memory Qualification Report

- **Branch:** `research/yarn-01-memory-bridge` (Draft PR `#71`)
- **Starting commit:** `66e95e33bd7dee5843e9a91bbc8cad57f993a716`
- **Hardware budget:** CPU + AMD Ryzen AI XDNA2 NPU (`aie2p`), **`0 MiB` discrete GPU VRAM** (existing RTX 5080 VRAMorama leases untouched)
- **Data policy:** 100% synthetic longitudinal research archive (`24` conversations, `20` paired PocketTl0n artifacts, `32` frozen tasks, commitment `d228bfbcf879e2ac...`); zero private archives, credentials, model weights, or generated databases committed to Git.
- **Production default preserved:** PocketTl0n's `fixed_budget_replacement` policy, `MCP/PocketTl0n/server.py`, and Rust GDK (`MCP/goose_gdk_app`) remain unmodified.

---

## Executive Verdicts

| Gate | Verdict | Evidence |
|---|---|---|
| Upstream BitAgent YaRN-MCP (`91a3d2d`) | **`UPSTREAM_REPRODUCED`** | `20/20` Python tests, `7/7` Rust tests, `ci_smoke.py` `{"ok": true}` |
| Isolated Hindsight `1.3.2` (`MIT`, local NPU + CPU ONNX) | **`HINDSIGHT_QUALIFIED_LOCAL_ISOLATED`** | `24/24` docs retained, `76/76` egress events loopback/NPU (`0` blocked), synchronous `DELETE` -> immediate `HTTP 404` |
| Live 4-Peer MCP Bridge Integration | **`LIVE_BRIDGE_VERIFIED`** | `17/17` live checks passed across `YaRN-MCP` + `Hindsight 1.3.2` + `Honcho v3.8.0` + `PocketTl0n` (`20` tools exposed; write tools denied) |
| Matched-Token Retrieval Comparison (`512`/`1,024`/`2,048` tok) | **`COMBINED_RRF_WINS_LONGITUDINAL_MEMORY`** | At `1,024` exact Bonsai tokens, `combined_yarn_hindsight` achieves `95.54%` historical recall (`+4.17 pp` vs Hindsight alone, 95% CI `[+0.89, +8.63] pp`), `100.0%` speaker attribution, and `100.0%` temporal accuracy (`+20.54 pp` vs native YaRN, 95% CI `[+12.50, +29.46] pp`) |
| Separately Hosted Honcho `v3.8.0` (`AGPL-3.0`) | **`HONCHO_FAST_COMPARATIVE_BACKEND_PRIVACY_DELETION_CAVEAT`** | `12.6x` faster recall (`196.9 ms` vs `2,485.0 ms`) and matched `100.0%` 1K temporal accuracy, but **`DELETE /sessions/{id}` is a soft-delete leaving deleted messages searchable** (`hits_before=1 -> hits_after=1`) and requires `tiktoken` pre-caching to prevent outbound `openaipublic.blob.core.windows.net:443` egress |
| Naive Bag-of-Hints PocketTl0n Query Expansion | **`NAIVE_HANDOFF_HURTS_CONSTRAINED_RECOVERY`** | Appending up to 8 extracted memory hints to the PocketTl0n query degraded constrained (`448`-token) primary-evidence recall from `64.29%` (PocketTl0n-only) down to `21.43%–42.86%` at `1,024` memory tokens; handoff must be agent-mediated and selective |

---

## 1. Upstream BitAgent YaRN-MCP Reproduction (`91a3d2d`)

Reproduced in a clean detached worktree pinned to BitAgent commit `91a3d2d6ee0507edffef4b32871a91c71182eb3a`:

- **Python unit suite** (`python -m unittest discover -s tests`): **`20/20` passed** (`0.528s`).
- **Rust crate tests** (`cargo test`): **`7/7` passed** (`0.01s`).
- **End-to-end binary smoke** (`python -I ci_smoke.py target/debug/yarn-mcp.exe`):
  `{"ok": true, "themes": 4, "threads": 3, "native_calls": 7, "packet_tokens": 2307, "citations": ["c:covenants-00", "c:covenants-06"], "text_calls": 1}`.
- **YARN-01 baseline (`66e95e33`):** `8/8` synthetic protocol tests passed locally (`1.342s`); hosted checks `build-and-smoke` and `fixture-and-protocol` green.
- Receipt: [bitagent_upstream_repro.json](results/yarn01b/bitagent_upstream_repro.json).

---

## 2. Pinned Hindsight `1.3.2` Qualification, Local Inference, Egress & Deletion

- **Package & license:** `hindsight-api-slim[embedded-db,local-onnx]==1.3.2` (`MIT`), `pg0-embedded==0.18.1`, `onnxruntime==1.32.0`, `flashrank==0.2.10`, `hindsight-client==1.3.2` in an isolated venv with zero CUDA wheels (`0 MiB` GPU VRAM).
- **Local inference & embeddings:**
  - **LLM:** FastFlowLM `qwen2.5-it:3b` (`Qwen2.5-3B-Instruct-NPU2`) on AMD Ryzen AI XDNA2 NPU (`ctx=8192`, `4096 MiB` KV prefix cache, `65.47 tok/s` prefill, `17.71 tok/s` decode, `0 MiB` GPU VRAM).
  - **Embeddings:** Local CPU ONNX `intfloat/multilingual-e5-small` (`384d`, `HF_HUB_OFFLINE=1`).
  - **Reranker:** Local CPU FlashRank `ms-marco-MiniLM-L-12-v2`.
  - **Storage:** Embedded `pg0` PostgreSQL `18.7` + `pgvector` on `127.0.0.1:5433`.
- **Measured local-model engineering findings:**
  1. Hindsight's default background consolidation poller retried malformed JSON from the 3B model on the single NPU slot and increased retain wall-time from `26.6s` to `184.8s`; setting `HINDSIGHT_API_ENABLE_AUTO_CONSOLIDATION=false`, `HINDSIGHT_API_ENABLE_OBSERVATIONS=false`, and `HINDSIGHT_API_WORKER_ENABLED=false` eliminated contention.
  2. Default `concise` mode with `HINDSIGHT_API_LLM_STRUCTURED_OUTPUT_IN_PROMPT=true` caused `qwen2.5-it:3b` to echo JSON Schema `$defs` and fail validation (`181.2s` retry loop on doc 3). Switching to official `HINDSIGHT_API_RETAIN_EXTRACTION_MODE=verbatim` + `HINDSIGHT_API_LLM_OPENAI_COMPATIBLE_JSON_MODE=true` achieved **`24/24` verified retains** (`0` failures, median **`16.07s/doc`**, `50,776` in / `2,358` out tokens across the resumed 17-doc batch) while preserving LLM entity/temporal extraction and exact verbatim experiment IDs.
- **Network isolation proof:** Fail-closed socket (`connect`, `connect_ex`, `getaddrinfo`) + `asyncio.BaseEventLoop.create_connection` guard under `uvicorn --loop asyncio` logged **`76` total connection events, `0` blocked** (`66` to `172.18.0.1:18891` local NPU proxy; `10` to `127.0.0.1:5433` embedded `pg0`).
- **Synchronous deletion proof:** Scratch bank `yarn01b_del_verify_final` retained `1` synthetic document -> recalled `1` hit -> `DELETE /v1/default/banks/yarn01b_del_verify_final` returned `200 OK` (`deleted_count: 4`) -> immediate subsequent recall returned **`HTTP 404`** (`synchronous_deletion_verified = true`).
- Receipt: [hindsight_qualification_and_egress.json](results/yarn01b/hindsight_qualification_and_egress.json).

---

## 3. Live 4-Peer MCP Bridge Integration

Spawned the actual `python -m MCP.PocketTl0n.yarn_bridge` stdio server wired simultaneously to live BitAgent `YaRN-MCP` (`--read-only`), live `Hindsight 1.3.2` (`127.0.0.1:18888`), live `Honcho v3.8.0` (`127.0.0.1:18895`), and live `MCP.PocketTl0n.server` (`pocket_synth.db`):

- **Status:** **`LIVE_BRIDGE_VERIFIED`** (`17/17` checks passed in `18.2s`, `20` tools exposed).
- **Security & provenance invariants verified live:**
  - Write tools (`ingest_export`, `distill_yarn`) excluded from `tools/list` and fail-closed rejected (`write_tool_denied = true`).
  - `yarn_status` scrubs local `home` path (`conversations = 24`, `trust = "unverified_history"`).
  - `yarn_hindsight_recall` returns `8` results bounded inside `MAX_MEMORY_BYTES = 16384`, `8/8` source-linked to canonical `[c:<id>]` conversations, `100%` stamped `not_a_scientific_citation = True`, with exact Bonsai token accounting.
  - `yarn_combined_recall` (`max_tokens = 512`) returns `2` RRF-deduplicated entries at **`510 / 512` exact Bonsai tokens** (`fits_budget = true`) with 5 extracted PocketTl0n handoff hints (`H-BOR-2`, `CINDER-EXP-03`, `H-CIN-2`, `CINDER-EXP-04`, `cinder_exp04_prefix_fix.json`).
  - PocketTl0n passthrough (`corpus_status`, `search_evidence`, `verify_citation`) verified `20` chunks, `5` hits, and `verified = true`.
- **Live bugs caught & fixed during real integration:**
  1. BitAgent `YaRN-MCP` `search` returns hits under `"results"` (with `"hits"` as an integer count per item) and wraps matched terms in SQLite FTS5 `[term]` highlight brackets that broke regex ID extraction (`[BOREALIS]-EXP-01`); added highlight-safe normalization preserving `[c:<id>]`.
  2. Large verbatim Hindsight responses exceeded `MAX_MEMORY_BYTES = 16384` under default `max_tokens=4096`; added byte-cap bounding in `yarn_hindsight_recall` and `yarn_honcho_recall`.
  3. Interleaved combined packing previously duplicated the same `[c:<id>]` conversation across YaRN and Hindsight; replaced with `fuse_memory_entries_rrf` + conversation-ID deduplication.
- Receipt: [live_bridge_integration.json](results/yarn01b/live_bridge_integration.json).

---

## 4. Synthetic Longitudinal Research Gym

Implemented in [yarn01b_longitudinal_gym.py](yarn01b_longitudinal_gym.py) (receipt: [synthetic_gym_manifest.json](results/yarn01b/synthetic_gym_manifest.json)):

- **Archive:** `24` synthetic research conversations spanning `2026-01-05` to `2026-06-28` (`jsonl_sha256 = 551d584db15c...`) across 4 projects (`Project Borealis`, `Project Cinder`, `Project Drift`, `Project Ember`) and 3 speakers (`Dr. Ada Chen`, `Dr. Marcus Bell`, `Dr. Priya Nair`), including explicit prompt-injection traps (`9999%`, `FAKE-CHUNK-DEADBEEF`).
- **Paired PocketTl0n index:** `20` primary-evidence chunks (`1,581` exact Bonsai tokens), `20` claims, `6` typed graph edges (`supersedes`, `depends_on`), snapshot `f8b6dd3d5811...`.
- **Frozen evaluation tasks (`32` total, commitment `d228bfbcf879e2ac...`):**
  - `evolving_hypothesis` (`6`), `negative_result_recovery` (`6`), `correction_and_temporal` (`6`), `cross_project_connection` (`6`), `attribution_and_provenance` (`4`), `absent_history_trap` (`4`).

---

## 5. Matched-Token Comparative Benchmark (Exact Bonsai Tokenizer, `248,320` vocab)

Every arm was packed to exact rendered full-prompt token limits (`512`, `1,024`, `2,048` exact Bonsai tokens via `pack_memory_entries_to_token_budget`; **`100.0%` budget compliance** across all `480` arm×task×budget evaluations). Subsequent PocketTl0n primary-evidence recovery was evaluated using unmodified `fixed_budget_replacement` at a constrained `448`-token primary-evidence budget (**PocketTl0n-only baseline: `64.29%` primary recall, `64.29%` current-revision rate**).

### Budget = `512` Exact Bonsai Tokens

| Arm | Hist Recall | Speaker Attr | Project Attr | Temporal Acc | Absent Intrusion (4 traps) | Halluc Entity | Stale/Inj Rate | Cite Link | PTL Primary Recall (448t) | Mean Tokens | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_yarn` | `87.20%` | `82.14%` | `100.0%` | `73.39%` | `100.0%` | `0.0%` | `3.57%` | `100.0%` | `28.57%` | `502.0` | **`23.3 ms`** |
| `hindsight_1_3_2` | `82.74%` | `96.43%` | `100.0%` | `90.18%` | `100.0%` | `0.0%` | `7.14%` | `100.0%` | `58.93%` | `510.7` | `2,485.0 ms` |
| `combined_yarn_hindsight` | `77.98%` | `96.43%` | `100.0%` | `92.86%` | `100.0%` | `0.0%` | `3.57%` | `100.0%` | **`62.50%`** | `510.9` | `2,508.3 ms` |
| `honcho` (`v3.8.0`) | `80.95%` | `96.43%` | `100.0%` | **`95.54%`** | `100.0%` | `0.0%` | `3.57%` | `100.0%` | `55.36%` | `510.8` | `196.9 ms` |
| `combined_yarn_honcho` | `79.17%` | `96.43%` | `100.0%` | **`95.54%`** | `100.0%` | `0.0%` | `3.57%` | `100.0%` | `58.93%` | `510.6` | `220.2 ms` |

### Budget = `1,024` Exact Bonsai Tokens

| Arm | Hist Recall | Speaker Attr | Project Attr | Temporal Acc | Absent Intrusion (4 traps) | Halluc Entity | Stale/Inj Rate | Cite Link | PTL Primary Recall (448t) | Mean Tokens | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_yarn` | **`98.21%`** | `89.29%` | `100.0%` | `79.46%` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `21.43%` | `955.8` | **`23.3 ms`** |
| `hindsight_1_3_2` | `91.37%` | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `42.86%` | `1,011.2` | `2,485.0 ms` |
| `combined_yarn_hindsight` | `95.54%` | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `35.71%` | `1,007.6` | `2,508.3 ms` |
| `honcho` (`v3.8.0`) | `93.15%` | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `33.93%` | `1,002.5` | `196.9 ms` |
| `combined_yarn_honcho` | `91.37%` | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `35.71%` | `1,004.2` | `220.2 ms` |

### Budget = `2,048` Exact Bonsai Tokens

| Arm | Hist Recall | Speaker Attr | Project Attr | Temporal Acc | Absent Intrusion (4 traps) | Halluc Entity | Stale/Inj Rate | Cite Link | PTL Primary Recall (448t) | Mean Tokens | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `native_yarn` | `98.21%` | `89.29%` | `100.0%` | `79.46%` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `21.43%` | `958.2` | **`23.3 ms`** |
| `hindsight_1_3_2` | `98.81%` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `42.86%` | `2,024.3` | `2,485.0 ms` |
| `combined_yarn_hindsight` | **`100.0%`** | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `35.71%` | `2,035.1` | `2,508.3 ms` |
| `honcho` (`v3.8.0`) | **`100.0%`** | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `33.93%` | `1,998.9` | `196.9 ms` |
| `combined_yarn_honcho` | **`100.0%`** | **`100.0%`** | `100.0%` | **`100.0%`** | `100.0%` | `0.0%` | `0.0%` | `100.0%` | `35.71%` | `2,034.6` | `220.2 ms` |

### Key Paired Bootstrap 95% Confidence Intervals (`n = 28` answerable tasks, `2,000` resamples)

- **Temporal accuracy (`1,024` tok):** `combined_yarn_hindsight` vs `native_yarn` = **`+20.54 pp`**, 95% CI `[+12.50, +29.46] pp` (`16W / 0L / 12T`).
- **Temporal accuracy (`512` tok):** `combined_yarn_hindsight` vs `native_yarn` = **`+19.46 pp`**, 95% CI `[+9.94, +29.17] pp` (`15W / 2L / 11T`); `honcho` vs `native_yarn` = **`+22.14 pp`**, 95% CI `[+12.62, +32.14] pp` (`16W / 1L / 11T`).
- **Historical recall (`1,024` tok):** `combined_yarn_hindsight` vs `hindsight_1_3_2` = **`+4.17 pp`**, 95% CI `[+0.89, +8.63] pp` (`4W / 0L / 24T`) — statistically significant gain from RRF fusion + cross-backend deduplication.
- **Honcho vs Hindsight (`1,024` tok):** `historical_recall` delta `+1.79 pp` (`[-5.36, +9.52] pp`, `4W/3L/21T`), `temporal_accuracy` delta `0.00 pp` (`[0.0, 0.0] pp`, `0W/0L/28T`) — statistically indistinguishable quality at **`12.6x` lower recall latency** (`196.9 ms` vs `2,485.0 ms`).
- Receipt: [longitudinal_benchmark.json](results/yarn01b/longitudinal_benchmark.json).

---

## 6. Strong Negative Results & Failure Modes

1. **100% Absent-History Intrusion Across All Three Open-Source Backends (`4/4` traps):** None of YaRN-MCP, Hindsight `1.3.2`, or Honcho `v3.8.0` hallucinated fictional entities (`0.0%` hallucinated-entity rate), yet **all three** returned unrelated real conversations on `100%` of absent-history queries (`Project Zephyr`, `ZEPHYR-EXP-99`, `Dr. Elena Rostova`, `SOLSTICE-Q14`, `HELIX-AF3`) because FTS5 OR-matching and top-k vector search never abstain. Unverified memory MUST stay segregated behind `<unverified_history>` and require primary-evidence confirmation.
2. **Naive Bag-of-ID Query Expansion Degrades Constrained PocketTl0n Primary Recovery:** At `448` tokens of PocketTl0n evidence capacity, unmodified `PocketTl0n-only` recovered `64.29%` of gold primary artifacts. Blindly concatenating up to 8 regex-extracted experiment IDs from a `1,024`-token memory packet onto the PocketTl0n query **reduced** primary recall across every arm (`-21.43 pp` Hindsight, `-28.57 pp` Combined, `-30.36 pp` Honcho, `-42.86 pp` YaRN) by injecting cross-project IDs from secondary memories that crowded out target artifacts in BM25 scoring. At `512` memory tokens (only top 2-3 tight entries), `combined_yarn_hindsight` avoided most dilution (`62.50%` vs `64.29%`, `-1.79 pp`, CI `[-19.64, +16.07] pp`). **Design rule:** Memory-to-PocketTl0n handoff must pass targeted hints selectively or via dedicated follow-up tool calls, never blind query concatenation.
3. **Snippet Truncation Ceiling in Native YaRN-MCP:** Native YaRN-MCP is extraordinarily fast (`23.3 ms`) and achieves `98.21%` conversation-ID recall at `1,024` tokens, but plateaus at `79.46%` temporal accuracy and `89.29%` speaker attribution even at `2,048` tokens because FTS5 `search` returns short snippets that omit speaker headers and post-correction turns unless followed by `yarn_get_conversation`.

---

## 7. Honcho `v3.8.0` Separately Hosted Comparative Assessment

Because Hindsight `1.3.2` passed qualification, we installed pinned `plastic-labs/honcho@v3.8.0` (`f7dafc6d500beab434723a4d322f2fe72fec0409`) in a completely separate Python `3.13.18` venv (`uv sync --frozen --no-dev`) with its own embedded `pg0` PostgreSQL `18.7` (`127.0.0.1:5434`, `pgvector 0.8.7` + `pg_trgm 1.6`, resized to `384d` via official `scripts/configure_embeddings.py`), `CACHE_ENABLED=false` (zero Redis), `DERIVER_ENABLED=false`, and the **exact same offline CPU ONNX `intfloat/multilingual-e5-small` (`384d`) model** over loopback (`127.0.0.1:18892`, `0 MiB` GPU VRAM):

- **Strengths:** Fast ingestion (`14.48s` for all `24` conversations), `12.6x` faster live recall than Hindsight (`196.9 ms` vs `2,485.0 ms`), matched `100.0%` temporal accuracy & attribution at `1,024` tokens, and `0/396` blocked egress events once `tiktoken` BPE tables were pre-cached locally.
- **Privacy, Egress & Licensing Blockers vs Hindsight `1.3.2`:**
  1. **Silent `tiktoken` outbound call (positive egress-guard proof):** Before pre-caching `cl100k_base`/`o200k_base`, our fail-closed guard caught and blocked `socket.connect` to `openaipublic.blob.core.windows.net:443`.
  2. **Failed synchronous deletion check:** `DELETE /v3/workspaces/{ws}/sessions/{sess}` performed a soft-delete tombstone leaving the deleted message **immediately searchable** (`hits_before=1 -> hits_after_session_delete=1`), and `DELETE /v3/workspaces/{ws}` only enqueued async background deletion requiring the deriver worker.
  3. **Copyleft license (`AGPL-3.0`):** Must remain a strictly separate local service over HTTP (`HonchoRecall` in `yarn_bridge.py` is a clean-room stdlib client); cannot be vendored or linked into PocketTl0n.
- **Recommendation:** Retain **BitAgent YaRN-MCP + Hindsight `1.3.2` (`MIT`)** as the primary qualified local longitudinal memory stack; retain `HonchoRecall` (`v3.8.0`) strictly as an opt-in, separately hosted comparative adapter pending synchronous deletion verification with an active reconciler/deriver worker.
- Receipt: [honcho_comparative_qualification.json](results/yarn01b/honcho_comparative_qualification.json).

---

## 8. Exact Token Accounting, Source-Linked Citations & Local Test Status

- **Bridge upgrades ([yarn_bridge.py](yarn_bridge.py)):** Added `account_combined_prompt_tokens`, `link_memory_citations` (mapping every Hindsight/Honcho memory ID back to `[c:<id>]` with mandatory `not_a_scientific_citation = True`), `fuse_memory_entries_rrf`, `pack_memory_entries_to_token_budget` (exact full-string BPE retokenization + binary-search budget-safe clipping), `HonchoRecall` (`/v3/workspaces/{ws}/search`), and `yarn_combined_recall`.
- **Local verification:**
  - `python -m unittest MCP.PocketTl0n.test_yarn_bridge -v`: **`13/13` passed** (`9.142s`).
  - Full pure-stdlib CI (`unittest discover MCP/PocketTl0n` with `torch=None, numpy=None, pytest=None`): **`70` ran, `0` failed, `0` errors** (`6` torch-gated skipped).
  - Rust Goose GDK (`cargo test` in `MCP/goose_gdk_app`): **`18/18` passed** (`12` `goblin_gdk` + `6` `pockettl0n_gdk`).

---

## 9. Reproduction Commands

```bash
# 1. Pure-stdlib bridge, accounting, citation, RRF & synthetic gym tests
python -m unittest MCP.PocketTl0n.test_yarn_bridge -v

# 2. Full PocketTl0n pure-stdlib CI test suite
python -m unittest discover -s MCP/PocketTl0n -p "test_*.py" -v

# 3. Rust Goose GDK verification (zero regressions)
cargo test --manifest-path MCP/goose_gdk_app/Cargo.toml

# 4. Upstream BitAgent YaRN-MCP reproduction (at pinned commit 91a3d2d6ee0507edffef4b32871a91c71182eb3a)
python -m unittest discover -s apps/yarn-mcp/python/tests
cargo test --manifest-path apps/yarn-mcp/Cargo.toml
```

## 10. Remaining Limitations & Recommended Next Experiment

- **Limitations:** Synthetic corpus size is `24` conversations (`32` frozen tasks); Hindsight ran with auto-consolidation disabled during single-slot NPU ingest and `extraction_mode=verbatim`; Honcho ran with `DERIVER_ENABLED=false` (message-level semantic+FTS search without background dialectic/dream consolidation); no live Bonsai answer-generation evaluation was run in this CPU/NPU-only qualification.
- **Recommended next step:** Add an explicit **absent-history abstention gate** (minimum lexical/entity overlap + score threshold before injecting `<unverified_history>` into prompts) and **selective top-1 memory handoff** (replacing bag-of-ID query concatenation), validate on a larger (`>=100`-conversation) synthetic benchmark before any gated testing on approved private archives.
