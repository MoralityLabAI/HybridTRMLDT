# Loop combination gym

Compare four switches on the same CPU proof task. A dyad enables two, a triad
enables three. Run from the repository root with Python 3.10+ and CPU PyTorch,
NumPy and psutil (the existing `trm-skill-gym` dependencies). The optional proof
replay uses Lean 4.19.0 and needs no Mathlib or network access.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install numpy psutil pytest
python -m pytest -q tests/test_loop_gym.py

# Try two combinations and their common baseline. Use a new output path each time.
python -m research_gym.loop_gym --out runs/try01 --arms plain molt+ldt cgrt+molt+ldt \
  --seeds 17 --train 128 --roots 16 --steps 32 --budgets 6

# Full CPU panel, four one-thread workers, plus kernel replay
python -m research_gym.loop_gym --out runs/full01 --workers 4 --lean lean

# Check saved proof terms without fitting anything
python -m research_gym.loop_gym --replay --out experiments/loop_gym_01/cpu --lean lean
```

Omit `--lean` during training for Python verification alone. The default is one
worker. Each worker trains one seed at a time and holds its own dataset. Use
`--help` for the arm list and controls. Write names in the order
`cgrt+molt+ldt+rlt`, selecting at most three. Use `--namespace` for new data,
`--seeds` for new model initializations and minibatch streams, `--loops` for
training depth, `--budgets` for inference block counts, and `--rounds` for
the maximum number of verified lattice refinements. The default study used
[these settings and outcomes](../../experiments/loop_gym_01/RESULTS.md).

## What each switch does

The common loop is a tied transformer over a typed Horn proof graph. A token
is a hypothesis. Its two attention heads read the producers of its first and
second premise respectively. A zero K/V entry makes an empty premise group
well-defined. The embedding encodes arity. The recurrent control reinjects
the input as `0.5 * embedding + 0.75 * state`, then applies masked attention,
a residual MLP and post-normalization. These fixed coefficients follow the
identity-centered initialization in Lean-CGRT v3. No claim of contractivity.

| Switch | Change to the plain loop |
| --- | --- |
| `cgrt` | Run two fresh contexts at ⌊K/3⌋ and K−⌊K/3⌋. Average their rule probabilities, then expand **one** best-first proof tree with a shared expansion cap. The control runs once at K. |
| `molt` | Use an immutable input query and previous-pass K/V from strict-prefix dependencies. Each head also attends over its prefix reads from all passes so far with a query–read softmax. |
| `ldt` | Between scoring and search, refine the surviving rule domain. A rule can be removed if some premise has no producer left at the start of the pass. The [strict verifier](../core/hybrid.py) checks every change. Search can only use remaining actions. |
| `rlt` | Interpolate toward the shared block endpoint with `1/(K-step)` at zero-based steps, ending in full replacement. The [existing feedback helper](../trm_skill_gym/modules.py) also supplies matched damping with the same coefficient sum. |

All variants have identical parameter counts. MoLT spends extra work on depth
attention. CGRT restarts twice, LDT incurs symbolic checks, and the number of
search expansions can vary. Equal block budgets do not imply equal latency.
RLT and depth mixing change the recurrence, so strict-prefix graph validation
alone gives no finite stabilization guarantee for the combined model.

The model predicts whether each rule has a proof beneath it. Training applies
binary cross-entropy at every loop with padded rules excluded. The same fit and
cached predictions serve all applicable search controls. Each sample has an
immutable graph, so the scores are computed once per context and reused across
all goal stacks. Branch cost is cumulative negative log probability. A search
expansion pops one nonempty stack and considers all surviving tactics for its
first goal. A completed proof must replay to the empty stack. Failures are
charged the cap. The first-ranked tactic can differ from the first action of
the eventual proof.

## Data and receipts

The generator randomizes atom names and within-layer order. At each layer it
samples unary and binary rules, including competing producers. The goal has
three tactics, including both viable and dead choices. The independent dynamic
program used for supervision and the shortest-proof ceiling is outside the
model and search. Training uses depths 3–5, evaluation uses fresh depth-4 and
depth-7 problems with caps of 9 and 15. Duplicate unfolded graph signatures
are rejected across splits. Evaluation uses the same problems for every seed
and budget. All problems are development data.

* `plan.json` records configuration, software versions and gym source hashes.
* `metrics.csv` gives per-fit counts. Random priorities with and without LDT use
  passes and seed zero. `paired.csv` compares available arms with plain and
  their subsets. It averages fits within each root before counting better,
  worse and tied roots. Use the seed rows to check fit variability.
* `outcomes.jsonl.gz` stores one row per root. Each `arm/passes/seed` value has
  four entries in order — top-ranked rule, its viability bit, capped expansions
  and index into that root's deduplicated proof paths (null for failure).
  `removed` and `ldt_checks` describe the LDT condition only.
* `run.json` marks completion and records fit times, loss samples, weight
  digests, outcome digest and optional Lean replay. Peak RSS samples sum the
  parent and child processes every 100 ms, so shared pages can be double
  counted and short peaks missed. No model checkpoints are required for replay.

## Lineage and scope

This is a compact adaptation of the
[typed graph and shared-frontier design](https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/research/lean_cgrt_hrm400/HRM_CGRT_ARCHITECTURE.md),
[Lean-CGRT v3 Arm 2](https://github.com/MoralityLabAI/LoopedTransformers/tree/bed6fb7e5d39e30052ce3a1078a8bbb55111c6b0/research/lean_cgrt_hrm400/lcgrt_v3/arm2_cross_step_cgrt),
[MoLT prefix pilot](https://github.com/MoralityLabAI/LoopedTransformers/tree/ff72b1352736075e6b045dbf7959821b6738a999/experiments/molt_goblin_v1),
[local prefix contract](../../docs/molt_prefix_memory_hybrid_v1.md) and
[RLT controls](https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/research/lean_cgrt_hrm400/RLT_ABLATION_MATRIX.md).
It omits slow HRM slots, protected carry, the fitted CGRT branch scorer and
live Lean tactic expansion. Lean checks explicit generated proof terms after
search. Results measure this synthetic fragment only.
