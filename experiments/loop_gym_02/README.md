# Loop gym 02 — proof-curated skill infusion

[Theta and recurrent interpretability](DESIGN.md) · [Results](RESULTS.md) ·
[Skill contract](SKILL.md) · [Study protocol](PROTOCOL.md) ·
[Admission follow-up](GATE.md)

Can interventions on a particular use of a shared weight help an RLT
decide what to verify and learn? This study separates **which rival to
check**, **which evidence admits an example** and **what survives in the
weights**. The last question is evaluated with the search helpers off.

## Run it

Use the [CPU setup](../../research_gym/loop_gym/README.md) with Lean
4.19.0 on PATH. The run uses local PyTorch and Lean without Mathlib,
remote inference or native Theta weights. Run from the repository root.
Use new output directories for training.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_skill_infusion.py
python -m experiments.loop_gym_02.branch_skill --root infusion01/deep/27/0
python -m experiments.loop_gym_02.branch_skill --root infusion01/deep/27/0 --enable

python -m research_gym.skill_infusion --smoke --out runs/infusion-smoke
python -m research_gym.skill_infusion --workers 4 --out runs/infusion
python -m experiments.loop_gym_02.audit --out runs/infusion --csv runs/infusion/metrics.csv
```

The main run took 194 seconds on a four-core Linux CPU quota, with 8.26 GiB
sampled peak summed process-tree RSS. The meter samples every 100 ms and
counts shared pages in each process. Use one worker for a smaller memory
footprint. The [plan](cpu/plan.json) records software versions and source
hashes. The [execution receipt](cpu/run.json) records the outcome digest,
timing and Lean verification. The one-round follow-up took 51 seconds.

## Verify the checked-in study

```sh
python -m experiments.loop_gym_02.audit --csv checked.csv --pilot pilot.json
cmp checked.csv experiments/loop_gym_02/metrics.csv
# Also recompile all training and evaluation obligations
python -m experiments.loop_gym_02.audit --lean lean
# Reuse the checked-in base bundles and first-round router decisions
python -m experiments.loop_gym_02.gate --workers 4 --out runs/admission
```

The default audit regenerates the cohorts, replays selected LDT cuts and
proofs, rebuilds Lean input hashes and repeats base and packaged-adapter
evaluations. Use the original training command to recompute all FP32
interventions and alternative fits. CPU library and SVD conventions can
affect bytewise reproducibility. Bundle loading checks the exact materialized
model digest and fails on a mismatch.

The optional [EvalMath](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a)
planner consumes the pilot emitted above. For this unsealed development
study strict mode exits 2. See the [report](preflight.json).

```sh
python ../EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py \
  --pilot pilot.json --report --strict --out planning.json
```

## Files and boundaries

* [probe.py](../../research_gym/skill_infusion/probe.py) measures a head
  at one visit and checks the final-proposal clamp.
* [loop.py](../../research_gym/skill_infusion/loop.py) trains the scorer,
  calibrates verification priorities and refreshes the feedback loop.
* [curate.py](../../research_gym/skill_infusion/curate.py) builds bounded
  CGRT/LDT proof pairs and instantiates [Lean statements](../../research_gym/skill_infusion/Certificates.lean).
* [skill.py](../../research_gym/skill_infusion/skill.py) fits and loads the
  reversible low-rank update. The four `cpu/visit-*.npz` bundles each store
  one frozen RLT and its visit-priority update. Loading defaults to frozen.
* [Raw records](cpu/records.json.gz) are a gzipped JSON array, one entry
  per training seed. Each round logs attempted actions, rounded early
  measurements, rejection reasons, selected proof paths, countermodels,
  model and certificate hashes, and mean absolute effects by visit/head.
  Each evaluation logs root, depth, proof path, expansion count and
  viability of the first-ranked move. Empty paths are failures.
* [metrics.csv](metrics.csv) includes a row per seed, policy and depth.
  Curation totals repeat across evaluation depths. Count them once.
  The two admission columns count pairs meeting the host criteria before
  the 12-pair cap. The Lean compiler sees the selected batches.
