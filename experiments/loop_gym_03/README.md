# Loop Gym 03 — Correctability and Retention in Reversible Skill Infusion

[Design and protocol](DESIGN.md) · [Results](RESULTS.md) · [Reversible skill contract](SKILL.md) · [Per-seed metrics](metrics.csv) · [Summary JSON](summary.json)

Tests a four-signal correctability curriculum (Lean-certified logical validity, head×visit mechanistic contrast, competitive mistake + counterfactual temporary-edit search rescue vs norm-matched random sham) paired with two opt-in retention protections: **float64 Tikhonov BPD null-space projection** (`keep_leak_subspace_f64 <= 1e-12`) and **visit-decoupled `late_only` writes** (`step >= K // 2`, leaving early visits `1..3` untouched).

## Reproduce (CPU-only, Lean 4.19.0)

```sh
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
python -m pytest -q tests/test_loop_gym_03.py tests/test_skill_infusion.py
python -m experiments.loop_gym_03.run_experiment --smoke --out runs/lg03-smoke
python -m experiments.loop_gym_03.run_experiment --workers 4 --out runs/lg03-full
```

## Artifacts

- `plan.json` — configuration, disjointness receipt (`0` overlap with `loop_gym_02` and `infusion-gate01`), source SHA-256 hashes, Lean 4.19.0 version.
- `metrics.csv` — per-seed × per-arm × per-depth outcomes, paired rescues/regressions vs Frozen and Score-only, curation counts, and BPD `keep_leak`.
- `summary.json` — aggregated 4-seed × 7-arm table, Lean certification counts (`1,438` training theorems + `348` unique evaluation proofs), and honest decision gate (`promotion_authorized = false`).
- `records.json.gz` — full compressed per-seed paired trajectories and evaluation traces.
- `bundles/` — opt-in reversible `.npz` bundles (`correctable_tied`, `correctable_bpd`, `correctable_late_bpd` × 4 seeds, disabled by default).
