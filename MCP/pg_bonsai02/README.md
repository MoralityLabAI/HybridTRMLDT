# PG-BONSAI-02 — active Pocket Goblin navigation

## Ready-to-ingest corpus (no teacher inference required)

Use **only** `pretrain/train-*.jsonl` for pretraining. It contains 4,096 verified roots, 25,568 assistant decisions, 11,116,596 UTF-8 bytes of rendered transcript text in 16 shards (13,517,495 JSONL bytes). See [manifest](pretrain/manifest.json). The message-format `data/train-*.jsonl` preview duplicates the first 512 roots; do not ingest it as additional data. `assistant_spans` are half-open character offsets, not token positions. Measure positions with the actual DataGoblin tokenizer and preserve each root's split and dedup key. These are synthetic tool-navigation examples with recurring templates, so control mixture weight. No exact token count is claimed.

Pinned dataset source: https://github.com/MoralityLabAI/HybridTRMLDT/tree/ae89f5461dbb98fcb1c2699a568a8b262d6f6038/MCP/pg_bonsai02/pretrain

All 16 committed shards were fetched back and checked against the deterministic generator, including every root and exact transcript. The generator qualified 4,096 train, 512 dev and 1,024 test roots, totaling 35,164 navigation decisions, with successful teacher verification and replay. No PG01 platformer test traces appear in this corpus. Train/dev/test use disjoint IDs and seeds, but reuse template families; unseen semantic transfer has not been demonstrated.

## Deterministic fixture

Node 20+ (no dependencies) and Python 3.10+ with CPU PyTorch for the navigator. From `MCP/pg_bonsai02`:

```sh
node generate.mjs verify-pretrain
node generate.mjs generate --split train --n 4096 --out runs/pg02
node generate.mjs generate --split dev --n 512 --out runs/pg02
python train_router.py fit --data runs/pg02 --out runs/pg02/router.pt --threads 4 --width 48 --visits 4 --steps 1000
python train_router.py evaluate --out runs/pg02/router.pt --split dev --n 512 --threads 4
```

Once the recipe is frozen, run `python train_router.py evaluate --out runs/pg02/router.pt --split test --n 1024 --locked-test`. Test generation is optional and requires `--locked-test`; the fitting script reads train only. Keep checkpoints and generated local runs outside Git. A 3 GiB RSS cap should be enforced by the local OS/job wrapper; `--threads` is enforced by the trainer.

The fixture covers 12 families: lookup, sum, difference, product, min/max, stale revision, revoked source, unknown metadata, missing evidence, conflicting records and unit mismatch. Each action sees only public observations. The teacher is a deterministic legal traversal policy; the independent terminal judge uses full fixture records. Pagination enforces serialized UTF-8 byte caps; unknown metadata stays eligible. Conflict or missing evidence requires exhaustive search and reading unresolved candidates. A same-prefix incorrect terminal answer is checked and exported as a preference negative. No native model inference, real token budget or real MCP network calls are involved in this fixture.

## TRM/LDT recipe

`train_router.py` implements a small pooled SetTRM-style two-level recurrent navigator with episode-persistent hidden state and a three-way LDT proposal head (keep / unknown / exclude). It consumes `nav-*.jsonl` decisions from the generator. Fit widths 48 and 96, visits 2/4/8, AdamW 3e-4, weight decay .01, clip 1, batch 8 roots, truncated BPTT 16. Start at 1,000 optimizer steps; continue to 10,000 only on a development improvement. Compare matched oracle, TRM, state-reset, exact certificate gate and learned-proposal gate. The learned head never hard-removes candidates without an independent certificate. Report failure-inclusive observation bytes and calls, blocked proposals, successful tasks and time. The fixture model is a separate checkpoint format from MCP-02; use the native MCP-02 trainer and `MCP03_ROUTER_CHECKPOINT` for production code navigation. Do not swap checkpoint types.

## Locally served model evaluations

`rollout.mjs` runs Bonsai or Inky Mini over the synthetic fixture using a loopback OpenAI-compatible endpoint. Requires working /apply-template and /tokenize endpoints for strict preflight; diagnostic flag permits missing tokenizer preflight but does not export those episodes to training. It stores exact provider-reported token usage when supplied, checks context admission, and exports accepted qualified train-only traces.

```sh
node rollout.mjs --base-url http://127.0.0.1:8080/v1/ --model bonsai-2-4b --split dev --n 32 --out runs/pg02/bonsai-dev
```

`native_active.py` adds bounded model-controlled retrieval with the existing in-process MCP-03 `GoblinService` (compact_context/read_symbol). It binds the repository path in the host, caps external turns and retrieval budgets, uses provider preflight, prohibits test-file changes and requires fail-to-pass and regression test IDs. It excludes PG01 instance IDs and rejects overlap across native repo groups. This adapter assumes a trusted local fixture test suite, an offline disposable OS sandbox, and fresh train/dev/test instance files with bare clones in MCP-03's existing format. The Python adapter is not itself an OS sandbox, and is not yet integrated into the Goose state machine.

```sh
python native_active.py --work ../pg_bonsai01/runs/platformer --out runs/pg02/native-train --model bonsai-2-4b --base-url http://127.0.0.1:18191 --split train --n 32 --trusted-local-fixtures
```

For native learned routing, pass a native MCP-02 checkpoint via `--router-ckpt`. The native pilot contains issue-only, static 512-token and interactive conditions; full-source/equal-token/oracle comparison extensions remain to be run. The native runner requires fresh fixture groups, available local weights, and a supported tokenizer endpoint. Inky Mini may have a different tokenizer/preflight API and must be qualified before exporting traces.

## Bonsai training and promotion

Use only verified train rows. Pretraining consumes rendered text; SFT consumes assistant actions and final answers, masking observations. Native traces are a distinct format and should be kept separately. Same-prefix DPO is initially limited to the verified synthetic terminal contrast; do not import PG01's cross-packet pairs. Start with 64K labeled assistant tokens and rank-16 adapters for trainable 2B/4B variants. Verify adapter compatibility and quantized export before evaluating; inference-only GGUF files cannot be presumed trainable. Freeze Bonsai 8B as a control. Report per-root paired success, provider tokens, retrieval cost, wall time and errors. Require no unauthorized actions or false certified exclusions; retain deterministic/BM25 fallback until the learned router meets success and cost gates on fresh native tasks.

**Status:** the synthetic corpus, exact judge and replay were executed and published. The trainer, rollout and native adapter code are provided for local execution; no new native model, optimizer run, adapter weights or real-tool success is asserted. Do not use this corpus as evidence of native promotion.
