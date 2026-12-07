# MANDREL-02: bounded retrieval frontier / utility curriculum

Stacked on MANDREL-01, HybridTRMLDT PR #62, commit 56b1595a60a07623a639b3d67624ed12eed6c8d6. [Native MANDREL-01 run](https://github.com/MoralityLabAI/HybridTRMLDT/actions/runs/47743778058): 6/6 adapter tests, 24 train / 16 dev, single seed, 0/16 recall for dense, looped and TRM. Verified full graph 16/16 packet inclusion. Low cost came from early termination, not useful retrieval.

## Protocol

New public synthetic roots contain hidden descendants, stale claims, unrelated receipts and counterfeit matches. One correct verified leaf or an absent target. A candidate is just a public preview and structural features; the private target and receipt status stay behind the open action. Root reveal is free for every arm. Each further expansion/read costs one open; hard cap seven. Graph may be larger than the budget. A correct answer must be independently verified by the environment. No claim of absence when the frontier remains unsearched. Packet max 2048 UTF-8 bytes. The toy receipt oracle stands for a future independently authenticated artifact checker.

Teacher uses exact minimum open distance to the hidden correct leaf and provides a nonnegative budget-aware utility per legal action. No reachable gold means explore rather than learning privileged STOP. Three train-only rollouts per root, including fixed seeded exploration, supply off-path recovery examples. Native model architecture, encoder and optimizer are reused. Horizon marker is present in both training and inference. Utility and binary supervision share the same data and seeds; looped depth-one is separately trained and utility-shuffle keeps the optimizer/state schedule. Guarded evaluation masks STOP before success or exhaustion, for every arm; unguarded readout measures premature learned stops. Models do not certify receipts. Guarded success is a joint host + policy outcome, not a claim of model-native verification.

Controls: breadth-first, BM25, typed greedy with same frontier and open budget, private shortest-path oracle as structural ceiling. Full-graph enumeration from MANDREL-01 is an unbounded diagnostic, not a budget-matched competitor. Metrics: answerable-root recall, total opens per root, failure-inclusive opens per success, router FLOPs and tokens, poison reads, premature stops, absence and unresolved counts derivable from raw rows. Zero successes yields null cost/success. All data and models are public synthetic development; seeds are visible, confirmation has not been generated. Families share templates. No production promotion; no causal claim from a shared model seed or from the utility-vs-depth contrast. No RAM cap is asserted by the script; use external hard resource supervision for local fits.

## Run from HybridTRMLDT

    python -m pytest -q MCP/test_mandrel_frontier.py
    python -m MCP.pocketgoblin_bench.mandrel_frontier --out /tmp/m02 --train-roots 64 --dev-roots 64 --families dense looped trm --seeds 7 --epochs 3 --max-steps 128

The CI config is an inexpensive pilot, not a full multi-seed gate. Retain all raw development outcomes and all arms. Next use externally sealed independent project families, true heldout model checkpoints, and EvalMath preflight before confirmation. Ingest authorized real Mandrel snapshots and Codex logs locally only after redaction and ancestry grouping; synthetic labels must not be treated as verified real trajectories.

## Real-data mapping

Mandrel full recall exports are bounded already-visible graphs; use them only for static ranking until a live host can serve incremental reads. The next production adapter should use read-only discover/graph/context APIs, record public previews before each action, independently check retrieved evidence, charge every network query and local ranking, and emit receipt-bound context to PocketGoblin. Do not infer private leaf labels from model prose or a Mandrel green claim. For training on real project histories, group by repository plus commit ancestry plus task thread; split before creating query paraphrases. Keep code-context checkpoint separate. DataGoblin hillclimb may run this as a research_loop development recipe with no incumbent metric change.
