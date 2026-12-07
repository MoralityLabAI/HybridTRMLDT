# MANDREL-03: calibrated cost-aware retrieval cascade

Parent: MANDREL-02 commit 0c873d3e3d43890db336abf438dc0150b0605d91. Its public pilot measured 44/54 dense-utility vs 46/54 TRM-binary successes; dense used far less forward compute. MANDREL-03 asks whether selective TRM reranking helps enough to pay for its extra inference.

## Frozen development contract

Fresh synthetic graph seeds for training, threshold calibration, and development readout (96/64/96 roots); model seeds 7, 19, 91. Root is the observation unit conditional on the fitted models. Repeating a root across seeds does not create independent worlds. All three splits use the same public template generator, so this is not cross-project confirmation. No heldout is generated or promoted. Dense utility and TRM binary use the MANDREL-02 native training interface, same train rows and fit budget; this is a system-level comparison between two established configurations, not an isolated recurrence claim.

At each of at most seven paid graph opens, dense scores the entire currently visible slate. If its top-two softmax probability gap is small, TRM reranks only the top three dense candidates. Each capped cascade may score at most nine TRM candidates per episode (including failures). Reranking omits candidates outside dense top three: this is a deliberate retrieval risk. The host verifies accepted evidence and owns STOP; absent targets remain unresolved unless the frontier was exhausted.

Calibrate the threshold using six quantiles of margins on dense-only calibration trajectories plus an explicit off arm. Select highest successes among arms with mean forward FLOPs at most 25% of full TRM on calibration, then lowest FLOPs, then lowest failure-inclusive opens/success, then threshold order. If no arm is feasible, explicitly return the dense-off fallback. The threshold is frozen before development evaluation. The 25% fraction is a calibration criterion, not a promise for a new distribution; nine candidate evaluations is the per-episode hard cap. All threshold measurements remain in the receipt.

Controls: BM25, typed greedy, oracle (private structural ceiling), dense only, full TRM, first eligible decisions until the same cap, random escalation with probability calibrated to approximate chosen mean candidate usage, and uncapped top-three reranking. Random/early are active controls, not null shams; realized cost may differ. Compare actual candidate counts and cost. The full TRM and uncapped rerank are cost reference arms, not cap-matched controls.

Primary economic readouts: verified answerable-root success, total router forward FLOPs per success (all failed/absent cases charged), paid opens/success, poison reads, candidate counts. Also report process CPU and wall time per success on the current host including graph operations, ranking and gate decisions; these timings are single-pass diagnostics. Forward FLOP accounting does not count lexical or Python gate arithmetic, and does not substitute for measured end-to-end cost. All fits and calibration cost are separate receipts; no free training assumption. No network queries are executed.

Report paired gains/losses vs dense, full TRM, random and BM25 per model seed. Keep all arms and all roots. Gate threshold optimization is confined to calibration; the public dev readout is still development. Before any confirmation, use EvalMath preflight on independent project/root contrasts, define a meaningful economic threshold, justify matched shams for any causal claim, account for multiple comparisons and hold fresh families externally. This experiment cannot establish recurrence mediation. The next candidate must be chosen on development only. Production activation remains prohibited by this protocol until real receipt-bound data and independent evaluation exist.

## Run

    python -m pytest -q MCP/test_mandrel_cascade.py MCP/test_mandrel_frontier.py MCP/test_mandrel_memory.py
    python -m MCP.pocketgoblin_bench.mandrel_cascade --out /tmp/m03 --train-roots 96 --cal-roots 64 --dev-roots 96 --seeds 7 19 91 --epochs 3 --max-steps 128

CPU only, two Torch threads, no real model server. Use an operator-enforced hard RAM cap outside CI. The checkpoint and data remain public synthetic; output weights are local temporary files. CI publishes the report containing split digests, training receipts, calibration sweeps, root outcomes, routing tapes, counters and paired summaries. No production GDK or checkpoint loader edits.
