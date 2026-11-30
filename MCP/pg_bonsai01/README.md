# PG-BONSAI-01

## Run and scope

Copy this directory to `HybridTRMLDT/MCP/pg_bonsai01/` or run standalone. Python 3.10+ and CPU PyTorch are required. The pilot was run using PyTorch 2.10.0+cpu, two threads. From this directory:

```bash
python -m unittest -q
python gym.py --train 96 --dev 24 --test 32 --epochs 4 --out runs/pilot
python export_outer.py --n 96 --out runs/pilot
python replay.py runs/pilot/dev.jsonl runs/pilot/test.jsonl
```

`smoke/` contains real weights, receipts, 96 synthetic navigator demonstrations, 96 outer-controller demonstrations and 96 answer preference pairs. The outer dataset uses a **proposed synthetic** `context_query` interface, not the current native MCP schema. The reference uses privileged gold for route choice and is an upper bound. The deterministic metadata heuristic is a stronger comparison than a random control. These fixtures reuse templates; conflict, unknown and repair labels currently share much of the same generator. The model is a pooled recurrent set ranker with an exclusion-proposal head, not a production SetTRM/LDT implementation. Fixed observation costs are proxies; the fixture assembles final packets automatically. Replay reconstructs environment outcomes and cost, not model decisions, and does not recheck each neural proposal. No native Bonsai model or real MCP server was invoked. No production integration or promotion is claimed.

## Native integration

Canonical repo: https://github.com/MoralityLabAI/HybridTRMLDT/tree/master/MCP

- `MCP/mcp02/{agent,features,models,train,run}.py`: extend existing observation boundary, training and tape formats. Preserve baseline implementation. Use `python -m MCP.mcp02.train dataset`, `fit`, and `python -m MCP.mcp02.run evaluate/replay` with checked-in configs. Do not interchange pilot checkpoints with MCP-02 checkpoints.
- `MCP/mcp03/goblin_server.py`: current `compact_context(task, repo_path, budget_tokens, max_tool_calls, arm, compose)` and `read_symbol(repo_path, uri)`; supports `MCP03_ROUTER_CHECKPOINT`. Discover live schemas through `tools/list`. Proposed context.query/expand/read/state/reuse interface must be adapter-mapped and separately qualified. Preserve actual argument names. Cache keys include repository/content revision, server, index, scope, query and epoch. Expose negative evidence and exact read handles in working-set packets.
- `MCP/goose_gdk_app`: wire a bounded multi-turn operation around the current `CompactContextOperation` and `InferenceRunner` with existing Goose authorization. Broker alone invokes actual tools, model never gets direct credentials. MCP stdio 2025-06-18; local endpoint loopback only, no fallback. Record `/apply-template` or equivalent rendering and actual tokenizer counts before requests, preserve call/result pairing and native function template. Unknown token count is a failed exact-preflight qualification. Preserve revision checks, cancellation and per-session memory boundaries.
- `research_gym/core/hybrid.py`: hard exclusions only through `certify_and_apply_verified` using independent host metadata. Unknown/stale metadata remains a candidate; a stale cache entry cannot establish current truth. Train LDT proposal network, not the verifier. For tools that mutate state, separate authorized execution from learning. External datasets and all tools initially read-only or sandboxed.

## Training recipes (proposed)

### R0: data and control

Generate 4096 train, 512 dev and 1024 locked test roots across 12 families; use repository, task-template, topology, schema, entity and time split groups (hold out entire family variants). Keep seeds, snapshot hashes, root-to-split registry, exact judge, actual model receipt, invalid/error traces. Include no-oracle, missing/stale/contradictory, poisoned content, multi-index joins, proof/SQL execution, repository repair and long-horizon tasks. A semantic duplicate or derived episode remains in its parent group. Oracle targets and reference patches are training labels only. Never expose as runtime observations. Test opened once after recipe frozen.

### R1: TRM

Use native SetTRM or MCP-02 TRM behind a common feature schema: query/subgoal, frontier metadata, read receipts, budget, previous action/error, evidence coverage, candidate mask. Start width 48/96, 2/4/8 tied visits, 1/2/4 recurrent refinements; persistent state by episode and revision; 16-64 candidates. Choose 1-4 router seeds for dev and then freeze. AdamW lr 3e-4, weight decay .01, clip 1, batch 32 decisions or 8 sequences, 16-step truncated BPTT, 10k steps initial, early stop on dev verified success under fixed budgets. Use multi-positive listwise action CE, pairwise cost regret, value prediction for remaining completion cost and terminal stop/continue BCE. Start with exact planner demonstrations, then DAgger (20-50% on-policy) and cost-aware counterfactual targets computed from legal alternatives. Compare equal params and equal FLOPs vs dense, looped, shuffled, reset-state and lexical/BM25. Fit in <=3 GiB RSS/four CPU threads; measure RSS, MACs, CPU-s, wall time per root. No GPU required for specialists.

### R2: LDT

Candidate-set state with typed fields (entity, scope, units, revision, provenance, query bindings). Three-way target keep/exclude/unknown, certificate-type head, soft priority head. Generate positives from verifier-accepted exact contradictions and hard negatives (missing field, stale proof, partial join, unknown scope, unit mismatch without conversion). Train width 48/96, AdamW lr 3e-4, BCE/CE with weighted false-exclusion penalty; calibrate on dev to maximize valid certificates per verifier millisecond. All proposals route through independent host verifier, default keep on rejection or ambiguity. Report proposed, accepted, rejected, unknown, gold-survival, checker count and time. No hard exclusion from confidence. Train repeated filter/expand recovery; test shuffled labels and exact gate alone. Pilot uses binary head and simple toy certificate, so three-way native recipe remains future work.

### R3: Bonsai outer controller

Use frozen checkpoints first, size tiers 0.8B/2B/8B/27B subject to local checkpoint availability. Pin checkpoint hash, actual quantization, chat template, tokenizer, tool manifest, prompt prefix, inference settings. Record raw and packet arms for every model on matched roots. Collect teacher trajectories with native tool call IDs, budget updates, evidence handles, errors, follow-ups and independent terminal verification. Keep teacher deliberation hidden; train only legal assistant tool actions and final answer tokens. Export SFT with model-specific chat rendering and assistant-only masking; exclude tool output tokens from loss. Include failure/repair examples and same-root chosen/rejected pairs. The included synthetic export is a schema exercise; train native traces after mapping and verification.

Proposed token budgets: 0.8B 2K-4K, 2B 4K-8K, 8B and 27B 8K-12K, 16K hard cap for shared Inky teacher if used. 256/512/1024/2048 packet sweeps; include actual model context capacity. Reserve completion and safety tokens before admission. Never truncate critical constraints silently. For 8B and 27B use supported trainable base/master weights or verified adapter format; the 1-bit GGUF is an inference artifact and cannot be assumed trainable with standard QLoRA. Use existing Bonsai-specific training/export toolchain; validate re-quantization by held-out replay. Suggested SFT LoRA r=16/32, alpha=2r, lr=1e-4 for small sizes and 5e-5 for 8B/27B; 1-2 epochs, 64k labeled tokens first, expand to 1M-5M if dev improves. Inspect gradient norm, target modules and exact masking. DPO beta=.1, lr=5e-6, 1 epoch after SFT, group preferences by root. Rank accepted under-budget paths over costly accepted paths; prefer correct abstention over hallucinated completion. Fit and serve only where weights/runtime fit available hardware; no estimate of 27B adapter fit without profiling. If weight training unavailable, keep model frozen and evaluate prompt and mesh improvements.

### R4: joint training

Freeze outer Bonsai, train navigator on failures; freeze navigator, train Bonsai from verified native traces; repeat. Then use verifier-scored on-policy preference collection/RL with hard gates. Reward = +1 accepted, -1 failed, minus normalized total inference/tool/checker cost; optimize only within admissible budgets. Publish raw success and cost/accepted separately; no reward hacking via early termination. Track per-task and per-family tail behavior, exact rendered peak and cumulative input/output tokens, internal compute, tool errors, repeat reads, stale reuse, memory, total wall time and authorization violations. Maintain raw history, BM25, exact lexical, TRM state-reset, TRM+LDT, oracle and raw-wide context arms. Keep failed episodes in denominators. Paired bootstrap by root and Wilson intervals; cost ratio with paired bootstrap on aggregate cost and accepts; report null when zero accepts. Hard gate zero unauthorized actions, zero certified false exclusions, exact-token budget adherence; provisional promotion: <=2 pp success loss with one-sided 95% lower bound >=-2 pp, >=15% lower cost/accepted with paired interval, no severe-family regression, held-out real workflows replay clean. Require sufficient roots to resolve uncertainty. A successful proxy pilot alone cannot promote.

## Pilot result

96 training roots, 24 development roots, 32 test roots, four epochs, 19,922 parameters. Six tests passed, 392 dev/test action tapes replayed. Test: deterministic 32/32, oracle 32/32, recurrent TRM 22/32, recurrent+exact gate 25/32, recurrent+learned LDT 26/32, reset+exact gate 12/32. The learned arm's cost proxy per accept was 231.38 vs deterministic 273.75; success gate fails. 158 LDT proposals were rejected in test; host certificate is essential. No learned policy is promoted.
