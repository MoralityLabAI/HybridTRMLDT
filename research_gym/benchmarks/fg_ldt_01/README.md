# FG-LDT-01: budgeted adaptive drafting controller

Source: arXiv:2611.33896v1. Canonical experiment: MoralityLabAI/DataGoblin branch research/fg-ldt-01-20261201.

The latent policy proposes (draft width, elastic passes, cache transport, shallow depth). The explicit state tracks verified prefix, cache lineage, model/tokenizer/runtime hashes, available context, remaining token budget, deadline and action admissibility. Host verifier has sole commit authority. On rejection discard the full uncommitted suffix, including speculative cache; fall back to AR on any audit violation.

Use observable confidence, entropy, margins, recent acceptance, transport residual and cache bandwidth counters. Never provide future verifier outcomes to the policy. Record all counterfactual actions on identical committed prefix with measured wall times including dispatch, verification and rollback. Fit expected committed tokens and time separately; choose a ratio-of-expectations (or renewal reward rate) under latency and memory bounds. Evaluate full trajectories, not just one-step rewards. Compare AR, prompt lookup, fixed widths, fixed elastic, bandit and learned controller. Oracle labels report as offline upper bound; oracle wall time includes its search.

Development-only fit and selection; independent sealed roots. Log action, feasible set, reason, prediction, actual accepted/committed, cache rollback digest, wall time, budget, fallback and verifier authority. GDK/MCP tool design: propose_draft_action(state) -> constrained recommendation, verify_commit(proposal, state_id) -> host receipt, audit_action(receipt) -> immutable training row. The policy must not own host mutation permissions.

Reference pilot: learned ridge controller test surrogate 0.18635 vs dev-selected fixed 0.19460 and oracle 0.27696. It did not beat fixed policy; adaptive measured wall time also worse than fixed transport. Train with measured cost, more roots and state coverage before promotion. Actual native GDK/MCP server and teacher calls pending; no GPU or paid job.
