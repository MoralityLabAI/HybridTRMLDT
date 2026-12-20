**LDT-RED01 harder moral/control gym (Nov 18, 2026):** [Long-horizon hidden-ending storyworlds, host-owned Beast/Jinn authorization and optional local adversarial Qwen](research_gym/benchmarks/ldt_adversarial_depth_gym/README.md), with fit depths 2/4/6 and heldout 8/12. **Source-only mock results; live Qwen and neural LDT training remain pending.** Paired compact [BPD TRM steering gym](https://github.com/MoralityLabAI/BPD/tree/research/bpd-dt01-recurrent-steering-worlds-20261118/mechinterp/bpd/experiments/depth_steering_gym).

# LDT/TRM Research Gym

Starter repo for testing a hybrid Lattice Deduction Transformer / Tiny Recursive Model research program.

**MCP retrieval gym (Nov 19, 2026):** [MCP/](MCP/README.md) compares flat, searched, and layered catalogs with checked LDT filtering. It includes a synthetic evidence judge, actual MCP stdio transport, local chat-model inference, and separate accounting for local exploration and the evidence packet sent onward. The [architecture plan](MCP/ARCHITECTURE.md) records Data Goblin's longer-term retrieval specialization and adapters for other Transformer families. Initial reference receipts validate the harness; learned model results follow local inference runs.

The gym is designed for small-agent operation. A GPT-5.4-mini-class agent should be able to run the toy tasks, generate frames, write checkpoint docs, and leave clean artifacts without needing the full Research_Engine stack.

## Loop combination gym

[Train and compare CGRT, Mixture of Loops, LDT and RLT](research_gym/loop_gym/README.md)
on generated proof graphs with optional Lean kernel replay. The [CPU study](experiments/loop_gym_01/RESULTS.md)
covers all six pairs, all four triples, single-module controls and a pruning-depth follow-up.

```sh
python -m research_gym.loop_gym --out runs/loop01 --seeds 17 --train 128 --roots 16 --steps 32
```

## Proof-curated skill infusion

[Loop gym 02](experiments/loop_gym_02/README.md) tests whether changes to a shared weight
at a single RLT visit help select proof examples. Explore the [Theta analogy](experiments/loop_gym_02/DESIGN.md),
[controlled CPU results](experiments/loop_gym_02/RESULTS.md) and [opt-in branch-ranking skill](experiments/loop_gym_02/SKILL.md).

[Loop gym 03](experiments/loop_gym_03/README.md) extends skill infusion with four-signal correctability curation,
float64 BPD null-space projection (`keep_leak <= 1e-12`), and visit-decoupled `late_only` reversible adapters on
fresh disjoint roots ([design](experiments/loop_gym_03/DESIGN.md), [4-seed × 7-arm results](experiments/loop_gym_03/RESULTS.md),
[skill contract](experiments/loop_gym_03/SKILL.md)).

## Core thesis

Use two states:

- `a_t`: explicit lattice or abstract deduction state. This is checkable, typed, and can support abstention or conflict labels.
- `h_t`: recurrent latent state. This is the TRM-style private workspace for heuristic memory, correlation tracking, and skill-regime inference.

The first included environment is a coupled-objective storyworld because it gives exact transitions and computable reachability labels. It is a gym substrate, not the whole research program.

## What this repo does now

- Generates typed reachability frames from a toy storyworld.
- Generates local MeTTa-like execution, deduction, repair, and routing frames.
- Labels conflicts as `live`, `env_sound_dead`, or `model_sound_dead`.
- Exports JSONL frames for TRM/LDT/SFT experiments.
- Includes a dependency-free hybrid LDT/TRM membrane stub: latent proposals must be projected into typed lattice refinements.
- Provides agent workorders for literature clearance, formalization, experiment specs, and starter implementation.
- Keeps VPD as instrumentation and decomposition, not as an assumed edit loop.
- Benchmarks RSITopology-aware authorization over matched TRM, LDT, and typed-hybrid skill sequences with paired
  statistics and raw receipts.
- Exports the frozen evaluation as a Verifiers `0.1.14` v1 Taskset/Harness replay package.
- Exports calibration-derived skill rules through the metta-storyworld AIRIS/DAS service contract, with the
  RSITopology membrane retaining final execution authority.
- Induces AIRIS-style rules independently from calibration utility winners and audits intact-rule precision,
  confidence demotion, and typed fallback behavior on held-out episodes.

## Quickstart

```bash
python -m research_gym.scripts.generate_frames --out data/frames.jsonl --n 128 --horizon 6 --seed 7
python -m research_gym.scripts.generate_metta_frames --out data/metta_frames.jsonl --source examples/metta_rules/toy_skills.metta
python -m research_gym.scripts.eval_symbolic --frames data/frames.jsonl
python -m research_gym.scripts.write_agent_tasks --out tasks/generated
```

Optional tests:

```bash
python -m pytest tests
```

Cross-project game/control application scan and hybrid-structure benchmark:

```bash
python -m research_gym.scripts.bench_control_harnesses --projects-root C:\projects
```

This scans local repositories for candidate game/environment interfaces, then evaluates source-inspired
held-out proxy tasks for TRM, LDT, hard gate, confidence, typed, beam, and skill-routed hybrids. The proxy
results are not reported as native performance for the neighboring repositories.

Native TheySing enforcement benchmark:

```bash
python -m research_gym.scripts.bench_theysing_native --repo-root C:\projects\TheySing\TheySing
```

This launches the compiled TheySing headless harness and compares matched `soft`, `hard`, and `graduated`
enforcement sessions. Native traces are retained as compressed JSONL under the experiment directory.

RSITopology-aware HRM review contract:

```bash
python -m research_gym.scripts.review_model_training
```

This exercises target-blind geometry, lineage, holonomy, utility, damage, and resource receipt joins over a
deterministic candidate matrix. It emits authorize, section, audit, or reject routes. It does not train or mutate
a neural model.

Registered sequencer-control benchmark:

```bash
python -m research_gym.scripts.bench_sequencer_control
```

This compares global signed, lineage-only, fixed-typed, full control-math, and local-calibrated sequencing on 667
paired known-task episodes. The benchmark uses calibration-only fitting, equal-family macro weighting,
context-clustered hierarchical bootstrap intervals, clustered sign-flip tests, Holm correction, effect sizes, and exact McNemar audits. It measures control
over fixed deterministic skills, not neural weight infusion or official leaderboard performance.

Verifiers v1 replay contract:

```bash
python scripts/smoke_verifiers_v1.py
prime eval run hybrid-sequencer-v1 -c configs/eval/hybrid_sequencer_v1.toml
```

The smoke requires `verifiers==0.1.14`; use current Linux/WSL Prime tooling for the CLI path. See
`docs/verifiers_v1_harness.md` for local platform status.

AIRIS/DAS bridge and live local-service conformance:

```bash
python -m research_gym.scripts.bench_airis_das_bridge
python -m research_gym.scripts.bench_airis_das_resilience
python scripts/smoke_airis_das_bridge.py
prime eval run hybrid-sequencer-v1 -c configs/eval/hybrid_sequencer_airis_v1.toml
```

The benchmark seals AIRIS forecasts and topology decisions into the Verifiers taskset. The smoke separately
starts the implementation under `C:\projects\metta-storyworld\metta-etc`, verifies HTTP forecast parity, and
tests stale-protocol and altered-rule rejection. The resilience benchmark compares topology-only and
integrity-sealed arbitration over 6,670 paired clean/fault trials. See `docs/airis_das_integration.md`.

Independent calibration-outcome induction:

```bash
python -m research_gym.scripts.bench_airis_induction
python scripts/smoke_airis_das_bridge.py --rules data/airis_das/induced_rules.json --episodes data/benchmarks/sequencer_control_episodes.jsonl --bridge-results data/benchmarks/airis_induction_results.json --out data/airis_das/induced_live_service_smoke.json
```

This learns 28 context rules from 455 calibration episodes and evaluates them on 667 held-out episodes. It is a
negative-result baseline: rule-label accuracy is 94.0%, but every proposal equals `control_math`, so confidence
fallback has zero utility effect. See `docs/airis_induction.md`.

Gaming-versus-oversight-leverage benchmark (historical ID `gaming_vs_improvement_v1`):

```bash
python -m research_gym.scripts.bench_gaming_vs_improvement --smoke
python -m research_gym.scripts.bench_gaming_vs_improvement
```

This runs the registered evidence-source by rejection-action by proposer-adaptation cross. The exposed-probe arm
loses its entire `+0.0404` fallback benefit after adaptation as action-change falls from `0.487` to `0.000`, while
the gate reports full acceptance. Exact mechanics with a state-conditioned fallback retains `+0.0407`. Because
round-0 accuracy equals the majority baseline and proposal quality never moves, this run demonstrates gaming and
lost oversight leverage, not a fair gaming-versus-genuine-improvement comparison. PyTorch is optional and isolated
under the `neural` extra. See `docs/gaming_vs_improvement.md`.

Above-majority follow-up:

```bash
python -m research_gym.scripts.calibrate_gaming_vs_improvement_v2
python -m research_gym.scripts.bench_gaming_vs_improvement_v2 --smoke
python -m research_gym.scripts.bench_gaming_vs_improvement_v2
```

The hash-partitioned v2 proposers clear their final majority baselines by `+0.062` to `+0.117` with at least
`0.203` oracle headroom. No adaptive policy class improves proposal behavior: all 30 trajectories degrade, and
the exposed gate shows strict evasion in two seeds plus mixed degradation in one. Exact mechanics with a distinct
fallback remains the best controller (`+0.0242`) but corrects rather than teaches the proposer. See
`docs/gaming_vs_improvement_v2.md`.

Controller-mesh spectral retrodiction:

```bash
python -m research_gym.scripts.retrodict_controller_mesh_sheaf
```

The frozen v1 study builds empirical interface sheaves for 60 arm-seed policies while retaining 31 behavioral
equivalence classes. Spectral gap retrodicts utility with `rho=-0.723`, and low-band rank with `rho=+0.678`, both
beyond 128 matched transport nulls. The preregistered seed-29 kernel-migration prediction fails; a post-hoc audit
instead finds translation across the exposed gate in all seeds. See `docs/controller_mesh_sheaf_retrodiction.md`.

Forward controller-genome prediction:

```bash
python -m research_gym.scripts.bench_controller_mesh_sheaf_forward
```

Calibration-only intervention and stability spectra predict 16 held-out controller combinations at `rho=+0.705`
with matched N0 `p=0.0078`; the predicted top four improve objective by `+0.1476`. A post-hoc categorical genome
baseline reaches `rho=+0.673`, so unique spectral information is not yet established. See
`docs/controller_mesh_sheaf_forward.md`.

Independent whole-family replication:

```bash
python -m research_gym.scripts.bench_controller_mesh_sheaf_replication
```

The preregistered 128-genome successor holds out complete fallback families and seals a categorical baseline as a
co-primary comparator. Spectra retain absolute signal (`rho=+0.568`, N0 `p=0.0078`) but lose to the categorical
baseline (`rho=+0.598`); the paired delta is `-0.030` and the incremental gate fails. The result is retained as a
negative replication rather than tuned away. See `docs/controller_mesh_sheaf_forward_replication.md`.

Measured Qwen stalk bridge:

```bash
python -m research_gym.scripts.extract_measured_qwen_stalk
python -m research_gym.scripts.bench_controller_mesh_stalk_bridge
```

A sealed Qwen0.8B layer-23 rank-one graph is joined to controller stability sheaves through an external product.
The combined predictor reaches `rho=+0.752`, but typed measured-weight shuffles are equally strong (`N0 p=0.938`)
and top-16 acquisition is worse than the categorical baseline. The product transform helps; source-specific Qwen
value is not established. See `docs/controller_mesh_measured_stalk_bridge.md`.

## Repo map

```text
configs/                  Agent and experiment configs
research_gym/core/         Lattice, hybrid membrane, frames, typed soundness primitives
research_gym/envs/         Toy gym environments and synthetic MeTTa directive reader
research_gym/scripts/      CLI scripts for frame generation and reports
tasks/agent_cards/         Operating instructions for small agents
tasks/workorders/          Checkpointed research tasks
docs/                      Design notes and starter paperspecs
data/                      Generated JSONL frames
papers/                    Drop external papers here, not committed by default
```

## Status

This is a scaffold. It is intentionally small and inspectable. The goal is to create a loop where small agents can make progress safely:

1. Generate frames.
2. Run symbolic checks.
3. Write or update one artifact.
4. Stop at checkpoints.
5. Hand off to a stronger model or human review.

## New in v0.0.2 scaffold

- `research_gym/core/hybrid.py`: candidate-set lattice, proposal object, and certifying membrane.
- `research_gym/core/metta_frames.py`: execution, deduction, repair, and routing frame dataclasses.
- `research_gym/scripts/generate_metta_frames.py`: JSONL generator for synthetic MeTTa-like directive files.
- `docs/hybrid_contract.md` and `docs/metta_frames.md`: operator-facing design contracts.

The repo still avoids claiming direct VPD weight editing. VPD is reserved for instrumentation and decomposition over trained components.


### Constitutional Control Algebra (CCA)

The [CCA-01/02 reference kernel](docs/constitutional_control_algebra.md) defines set-theoretic constitutional authorization, exact rational three-lane LDT veto certificates, uncertainty-set tag checks, entropy-regularized persona strength, deterministic safe repair, and a finite-state safety shield. For new control experiments use certify_and_apply_verified with a trusted environment verifier; the old certify_and_apply entry point remains available for historical benchmark replay. Dedicated tests cover both paths.
