# PG-BONSAI-03: decision hierarchy and proof-carrying navigation

Built on PG-BONSAI-02. The fixtures extend retrieval into scoped intervention reasoning, sequential information acquisition, checked computation, identity-aware reuse, and membership-aware output certification. These are explicit finite contracts inspired by the decision-theory hierarchy; they do not identify arbitrary real-world counterfactuals or establish a general decision theory.

## Provenance

Read-only upstream sources:
- EvalMath #126: https://github.com/MoralityLabAI/EvalMath/pull/126 (intervention quotients, partial identification, ordered interventions).
- DataGoblin #158: https://github.com/MoralityLabAI/DataGoblin/pull/158 (macro-aware bounded investigation).
- DataGoblin #160: https://github.com/MoralityLabAI/DataGoblin/pull/160 (guarded reuse and decision meshes).
- GPTStoryworld #24: https://github.com/MoralityLabAI/GPTStoryworld/pull/24 (commitment and predictor contracts).
- BPD #211: https://github.com/MoralityLabAI/BPD/pull/211 (proof memory, partial certificates, verification boundaries).

All implementations here are newly generated synthetic examples. No upstream test trace or private source was imported into the training corpus. Existing public benchmarks are descriptive; the deterministic generator and published roots cannot serve as blind confirmation.

## Run

Node 20+; no dependencies. From this directory:

```sh
node campaign.mjs verify
node campaign.mjs benchmark runs/benchmark
node model_eval.mjs --self-test
node model_eval.mjs --base-url http://127.0.0.1:8080/v1/ --model YOUR_SERVED_MODEL --split dev --layer all --n 32 --out runs/bonsai-dev
```

The local model driver uses JSON actions and host-mediated observations. It covers five layers (interventions, planner, memory, version, proof). It requires rendered-template and tokenizer endpoints for strict context admission; optional diagnostic mode allows missing preflight and marks those episodes unqualified. It records provider token usage if present. Test needs an explicit locked-test flag; use fresh private roots for a prospective claim. A default fresh index range avoids the published benchmark ranges but is not cryptographically blinded. The memory evaluator scores the registered minimal route, including the required refresh or cache-score stage; safe alternate routes are not currently awarded full credit. Planner regret in model rollouts is the sum of conditional Bellman action disadvantages along the realized path; average only with a stated missing/failure policy. Full finite-planner benchmarks enumerate latent completions. No live provider or model execution was performed in this pass.

## Corpus

Ingest only `pretrain/train-*.jsonl`. Manifest: `pretrain/manifest.json`.

- 5,376 examples; 3,776 source groups; 5,222,736 rendered UTF-8 bytes; 529,374 assistant characters.
- Exact assistant character spans, root/group, split, family, and format.
- 1,152 intervention tasks; 1,536 sequential probe episodes; 1,536 memory requests from 128 source groups; 768 version-space episodes; 384 paired proof examples from 192 groups.
- All nine remote shards were fetched back and exactly matched to executed generation. Do not treat repeated requests or paired proof perturbations as independent roots. Deduplicate against prior corpora; tokenize with the actual model tokenizer. Do not ingest result JSONs or evaluator sources as training text.

## Executed benchmark

Committed receipts under `results/`. The pure campaign functions and teacher/episode host were executed in a JavaScript isolate; the Node file I/O wrappers and actual model endpoint were not exercised here.

| Layer | Result |
| --- | --- |
| Intervention | 576/576 exact oracle tasks; 19,588 finite audit checks across nine families |
| Planner | 384 roots, 256,256 completion-policy rollouts across seven arms, 32 independent tiny checks; two-step + macro regret 0.0460002 vs greedy 1.3772786; exact 336/384, 21,506 vs 141,442 mean gain scans for exact DP |
| Proof memory | 96 roots, four proof depths, 112 malformed proofs rejected; full upper gap 0.0323079, 1,323.1875 mean upper records |
| Identity-aware memory | 1,152 requests / 96 source groups; 493 certified reuse, 275 cached-score, 384 cold; 0 wrong guarded, 492 wrong naive-ID, 660 wrong naive-index |
| Membership | 192 in-family and 192 outside-family roots; at six reads guarded and direct solve all 384 with zero false outputs; unsupported membership inference yields 59 false output cells on outside-family panel |
| Allocator | 384 train, 96 dev, 384 test; learned ridge picks two-macro on all test roots, priced utility 3.57789 versus fixed two-macro 3.60301; hindsight menu upper bound 3.69695 |
| Episode host | 240/240 teacher replays across five layers |

Costs are explicit probe prices, gain scans, candidate evaluations, feature evaluations, score evaluations, and/or verifier operations. These have different units and are not interchangeable. No wall-clock, neural latency, FLOP, or physical memory improvement has been established by the analytic campaigns. Source compilation is separately charged. Membership-conditioned certificates assume a host-verified membership flag; the checker cannot infer that flag from prediction agreement.

## Training recipes and next experiments

1. **TRM recurrent investigation.** Use PG02 persistent SetTRM-style baseline, with public gain-table summaries, observed mask/values, remaining horizon and costs. Generate root-grouped per-decision targets with `teacherTrace(...).decisions`; train tie-aware listwise loss over legal actions. Add optimal-advantage regression, probe-cost accounting, persistent vs reset-state ablation, and a held-out size-transfer panel. Fit CPU width 48/96, visits 2/4/8, AdamW 3e-4, 1,000 initial steps; cap four threads and 3 GiB externally. Use explicit actions for stop, one-step, two-step, macro, proof request. Calibrate compute router against fixed two-macro before deployment.
2. **LDT contract and quotient head.** Train scope selection, observational vs physical vs policy semantics, sharp bound output, ordered edits, stable quotient blocks, and memory identity mismatch. Predict legal candidates / verify-needed / abstain / exclude; exclude only under independently checked contract. Split by entire root and source contract. Keep noncommuting probes in sequence.
3. **LDT proof and version-space gate.** Train proof acceptance and gap estimation from paired correct/perturbed proof records; separate any certificate proposal from the exact host verifier. Train query selection for table cells, and classify direct/conditional/abstain. Include outside-family cases and withhold membership unless explicitly verified by host. Charge rejected proposals and verification calls.
4. **Bonsai controller.** SFT assistant spans only, preserve tool observations, 64K labeled tokens first, rank 16 if the model backend supports compatible training. Evaluate frozen 2B/4B/8B/9B variants on the same fresh roots, tokenizer and context limit; compare with deterministic controls. Distill legal actions rather than privileged hidden values. Expand to same-prefix preferences only after independent validation.
5. **Production MCP transfer.** Route through the native MCP02/03 interface and PG02 native adapter. Use train-only, fresh repository groups; verify prior root quarantine, actual token accounting, memory revision binding and tool authorization. Do not substitute the synthetic finite simulator for a native evaluation. Implement actual training/checkpoint export in a compatible environment and measure cost per accepted task across the full live-model campaign.

No new Bonsai/TRM/LDT weight training or live MCP rollout is claimed. The ridge fit is the only learned allocator executed in this campaign; preserve its negative result. Retain fixed two-step + macro planning and strict certificates as the current analytic controls.
