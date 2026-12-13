# YARN-MEM-01: evidence-linked research memory and continuation gym

Status: preparation only, 2026-12-13. Base: e30202047f213ba4d3d41e4d641b88d3997c6b13 (research/yarn-01-memory-bridge).
The synthetic contract smoke is qualified locally (8/8 Python unittest cases); no retrieval-quality, model, or live service results yet. Existing PocketTl0n defaults stay unchanged.

## Question and related work

Can a frozen external research memory improve verified continuation quality per model token across sessions and across model substitutions? Is the benefit attributable to source recovery, retained experimental rationale, or relational packing?

- Fu et al., [Can LLM Agents Organize Their Own Memory?](https://arxiv.org/abs/2611.11929v1), with [upstream SoMem](https://github.com/Qi202/SoMem): agent-maintained linked documents; original interaction evidence retained. Reproduce as a small local adapter first; record differences from the upstream implementation.
- Yu et al., [Self-Improvement Memory Enables Continual Recursive Self-Improvement](https://arxiv.org/abs/2611.18856v2): history of attempted harness edits, why they were made, predicted and measured effects, and evaluation context. Here adapt the record format to bounded offline scientific continuation. Do not interpret this as a reproduction of their benchmark or authorize autonomous deployment.
- Existing [PocketTl0n reading shelf](../../papers/README.md), YARN-PACK-01/02/03 and current retrieval/controller/gym modules. YaRN-MCP context assembly and YaRN RoPE scaling are separate mechanisms. No positional scaling or runtime change in this study.

## Frozen comparison plan

Use the same solver, task instructions, evidence cutoff, source corpus, output reserve and decoding parameters within a paired comparison. A/B use existing raw retrieval as closely as possible. C/D share identical compiled wiki snapshots; E/F share identical wiki and SIM snapshots. All notes in every arm retain auditable provenance in the underlying evaluator; C deliberately hides original spans and direct source reads from the solver.

| Arm | Access at query time |
| --- | --- |
| A | raw evidence ranked by lexical search (chronological recent-only as secondary control) |
| B | current PocketTl0n lexical+dense retrieval, no new wiki/SIM |
| C | agent-maintained topic notes, no direct original evidence reads |
| D | same C wiki + permission to resolve original spans |
| E | D + experiment rationale and outcome records (SIM-inspired), standard packing |
| F | same E memory + YaRN-MCP query-conditioned typed graph expansion and budgeted packing |

Secondary controls: B with F packer; E with equal-sized shuffled non-evidence relation edges; E with matched token allowance for raw evidence instead of rationale; remove negative-outcome fields from SIM without removing their raw sources. Never shuffle or fabricate provenance pointers. Equal budget and equal compute comparisons are separate. Build memories once per root/snapshot and reuse them; do not let solver answers change memory during the fixed evaluation. If studying a subsequent longitudinal update, freeze a new round and label it separately.

## Data and blinding

Start from synthetic and approved public research material only; all production chats, private archives and credentials stay outside Git and outside the initial experiment. The smoke fixture is deliberately trivial and is permanently excluded from benchmark scoring. Generate 24 independent research roots: 8 dev, 4 calibration, 12 held out, 8 tasks/root. Distinct root families, aliases and numbers; hash and freeze root membership, task sets, corpus and cutoffs before running arms. Hold out generator templates where possible. Add public, chronologically replayed roots only under a separate label, recording model pretraining contamination risk.

At each root's fixed cutoff, index only events at or before that cutoff. Build a chronological snapshot from those events alone; do not index future events or answer keys, even in embeddings, notes, graph metadata, writer prompts, caches, or routing hints. Each root is independent; cross-project transfer tasks require an explicit authorized multi-root snapshot. Keep the answer key and scoring process outside the solver's view. Track exposed roots from older PTL runs as regression only.

Task families: current-versus-superseded result, numeric and negative-result recall, attribution, rationale for failed attempt, evidence chain across renamed experiments, scope/condition matching, insufficient-evidence abstention, bounded testable continuation selection. For prospective forecasts use a frozen historical future outcome and a separately labeled predictive score; evidence at cutoff must never contain that outcome. Open-ended novelty is secondary, blinded human review against source history; distinguish proposed novelty from executed and verified findings.

## Data contract and trust boundary

Use the existing content-addressed store where suitable. Raw event fields: root_id, event_id, sequence/time, actor, source_kind, source revision, digest and exact text. Source span: event/digest, half-open offsets in a documented encoding, exact quote. Wiki note: note_id, revision, typed claim (hypothesis, observation, correction, procedure, user-approved intent), links to source spans, as-of cutoff, status, supersedes and scope. SIM record: problem_id, attempt_id, hypothesis, rationale, intervention, expected outcome, observed outcome, failed attempt, applicability conditions, config/seed, evaluation protocol, source spans and verification status. Unknown stays unknown. Use a separate reviewed proposal queue for edits. Derived links are suggestions, not evidence. Preserve superseded results and contradictory evidence with timestamps; never silently upgrade a proposal to an observation.

Every returned citation must resolve to exact permitted source bytes and match its recorded digest and span. A valid pointer is only structural verification; score whether the cited span supports the answer independently. Reject future or foreign-root references and all revoked references. Revoke derived notes/index/cache records transitively; test tombstones and rebuild behavior. Treat raw and derived text as untrusted data, including instructions embedded in notes. No execution or policy escalation from retrieved text. Preserve existing read-only bridge and fixed-budget production default; isolate all writer behavior in a sandbox with explicit allowlisted storage. No external uploads or telemetry of corpus contents.

## Stages and resource limits

P0: inspect repo and applicable AGENTS.md, prior YARN/PocketTl0n tests; run contract_smoke.py and existing CPU suites. Add deterministic fixture generation, immutable snapshot verification, offline scorer, and reproducible dry-run commands. Run all six arms using deterministic retrieval/packet simulation at 2K/8K nominal budgets; label approximate counts and visible-span coverage as proxy, not generated answers. Use existing real tokenization for live calls. Retain per-task receipts, root-level paired statistics and failure cases.

P1: only with a free, already authorized local model endpoint, run a bounded generated-answer smoke on dev (one root, eight tasks, A-F at 2K: 48 solver calls, plus capped memory writer calls). Log writer budget before launch, use no paid API, new downloads, GPU queue or training. Skip when capacity is occupied. Use exact whole-request rendered tokens and enforce context/output reserves. Compare 2K and 8K first; 32K/128K are opt-in only after capacity qualification. Report all model identifiers and context constraints. Select any thresholds on dev/calibration only; never tune on held out.

P2: prepare held-out replay manifest and cross-model test (fixed wiki/SIM built by one model, same alternate solver across all arms), run only within a separately authorized budget. Separate same-model and cross-model effects, record cached vs uncached cost, failures and missing arms. No model weight changes, automated harness deployment, self-modification, or general unrestricted actions. Stop at a reproducible result or explicit blocker.

## Metrics, proposed gates and reporting

Primary at each matched maximum input budget: root-macro strict supported success, and 1,000 * sum(strict successes) / total model tokens consumed over the fixed eight-query/root horizon. A strict success requires correct answer and sufficient original evidence; correct abstention counts only on designated unanswerable tasks. For C the evaluator can still validate links from notes against the originals; report separately whether the solver was shown direct evidence. Count every solver and writer input/output, including retrieval tool responses as rendered model input, repeated prompts, retries and observable reasoning tokens without double-counting; amortize build cost over the fixed horizon, disclose any unavailable hidden-token counts and report solver-only efficiency as secondary. Sum native token counts within a fixed writer/solver pairing, not as a cross-model compute equivalence; report wall time, peak RSS/VRAM, cost, tokenization, and storage/index work separately.

Predeclare two primary increments D-C (source recovery) and F-E (relational packing); E-D (rationale) is a key secondary. Use root-level paired bootstrap intervals (10,000 resamples, fixed seed) and paired root sign-flip tests with multiplicity adjustment. Report each arm and all tasks, including failures/timeouts as incorrect in intent-to-treat. With 12 held-out roots, report uncertainty and refrain from broad generalization. Suggested engineering gate: all isolation/provenance/tamper/revocation checks pass; F-E improves supported accuracy by at least 5 percentage points at 2K or 8K with adjusted 95% lower bound above zero, and F is at least as efficient as E after maintenance costs. Choose the co-primary budget or adjust for both budgets before holdout. A smaller or inconclusive effect remains a reportable negative/uncertain pilot; no deployment decision on proxy scores. Report unsupported citation rate, source exposure, stale/correction error, false-memory rate, abstention, distinct verified findings, and repeated-failure rate on the appropriate tasks.

Deliver: README/report; protocol and config hashes; deterministic synthetic roots or generator and split manifest; all shareable raw receipts and summary; independent offline replay and tests; exact commands and environment; negative results; commit-pinned links. Put private or large local-only data outside Git. Verify the remote head and artifact hashes. Use draft PR against the bridge branch until reviewed. Do not merge.

## Smoke reproduction

From repo root:

    python MCP/PocketTl0n/research/yarn_mem_01/contract_smoke.py

Eight standard-library tests cover content-addressed IDs, negative evidence, future cutoff, root isolation, tamper rejection, correction history, revocation and Unicode spans. The smoke does not implement a real note compiler, graph packer, deletion propagation through external stores, or semantic support scoring. It is not an upstream SoMem/SIM benchmark.
