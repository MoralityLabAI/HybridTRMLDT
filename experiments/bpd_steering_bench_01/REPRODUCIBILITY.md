# Reproducibility Guide — TRM & LDT BPD Training-Steering Bench

**Repository:** `MoralityLabAI/HybridTRMLDT`  
**Branch:** `research/trm-ldt-bpd-steering-bench-01` (stacked on `origin/research/trm-foundry-02@b6ec73b`)  
**Scope:** Strictly development-only (`sealed_heldout_accessed = false`, `confirmation_authorized = false`).

## 1. Verified Environment

| Component | Version / Specification |
|---|---|
| OS | Windows (PowerShell) |
| GPU | NVIDIA GeForce RTX 5080 Laptop GPU (16,003 MiB VRAM) |
| GPU Scheduler | `vramorama run` (`--max-commit 92`, FIFO VRAM leasing, power-cap gating) |
| Python | `3.12.14` |
| PyTorch | `2.11.0+cu128` (`CUDA 12.8`) |
| NumPy | `2.5.3` |
| Matplotlib | `3.11.2` |

## 2. Dataset Determinism & Zero-Leakage Manifest

All task bundles are generated deterministically from `research_gym/bpd_steering_bench/tasks.py` and audited automatically via `audit_bundle_leakage` (zero `root_id` overlaps, zero canonical-hash overlaps, zero unverified examples, `sealed_heldout_accessed = false`):

- **`sudoku_4x4` (Campaign 1, `seed_offset=0`):** `n_train=512`, `n_dev_diagnostic=64`, `n_dev_eval=64`, `manifest_sha256 = a77f59673712ee72b6c9b819f2141e2c0f0137c6211fcdc15c044a2f4570e23e`.
- **`horn_lattice` (Campaign 1, `seed_offset=0`):** `n_train=512`, `n_dev_diagnostic=64`, `n_dev_eval=64`, `depth in {2, 3, 4}` (`0%` trivial `depth=0`), `manifest_sha256 = 3cc9c01f80c5da28c5f0f4a1408f6b7d2ff424709477635be4266413c97a693c`.
- **Campaign 2A (`seed_offset=10`) & Campaign 3/3D (`seed_offset=20`):** Disjoint `sudoku_4x4` bundles (`n_train=512`, `n_dev_diagnostic=64`, `n_dev_eval=64`), cached under `.bundle_cache/` (excluded from Git via `.gitignore`).

## 3. Verification Suite

```bash
python -m py_compile research_gym/bpd_steering_bench/*.py
pytest tests/test_bpd_steering_bench.py tests/test_trm_foundry.py -v
```

Verifies:
1. Soundness & zero split leakage across all 5 task families (`sudoku_4x4`, `horn_lattice`, `formal_deduction`, `boolean_world_repair`, `pointer_chasing`).
2. `LDTBenchModel` candidate-set lattice projection modes (`gated_revision`, `monotone_soft`, `identity_no_proj`) and `use_initial_lattice` flag.
3. `BPDFactorLinear` dense/v2c exact forward parity and proximal group shrinkage.
4. CAPSPIKE-06 gauge invariance of `canonical_svd_project` (`<1e-6` under invertible similarity transforms).
5. FP64 spherical tangent steering (`fp64_sphere_steer`, `GeometryCertificate`) and differentiable `diff_sphere_steer` gradients.
6. SLT-BPD-04 gradient-norm anchoring (`||g_aux|| <= gamma * ||g_task||`) and all 11 steering arms on both TRM and LDT.
7. `BatchedBenchModel` exact single-root parity (`<1e-4` logits/`z`) and zero cross-root coupling (`<1e-6`).

## 4. Exact Campaign Commands

All GPU runs were wrapped in `vramorama run --vram <SIZE> --owner <LABEL> --max-commit 92 -- <CMD>`.

### Calibration (6 runs)
```bash
vramorama run --vram 2048M --owner bpd-bench-cal --max-commit 92 -- \
  python -u -m research_gym.bpd_steering_bench.runner calibrate \
  --tasks sudoku_4x4,horn_lattice,boolean_world_repair --steps 200 --lr 1.5e-3 \
  --device cuda --out-dir experiments/bpd_steering_bench_01
```

### Campaign 1: 11-Arm Paired-Init Tournament + LDT Membrane Ablations (384 runs)
```bash
vramorama run --vram 3072M --owner bpd-bench-c1 --max-commit 92 -- \
  python -u -m research_gym.bpd_steering_bench.runner campaign1 \
  --tasks sudoku_4x4,horn_lattice --archs trm,ldt --arms all \
  --seeds 101,103,107,109,211,223,227,229 --n-train 512 \
  --steps-sudoku 200 --steps-deduction 240 --lr 1.5e-3 --aux-gamma 0.25 --svd-rank 8 \
  --batched-k 4 --device cuda --out-dir experiments/bpd_steering_bench_01
```

### Campaign 2A: 64-Independent-Root EvalMath Strict Audit (384 runs + 12 preflights)
Set `EVALMATH_PREFLIGHT=/path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py` (optional; defaults to `~/.gemini/antigravity/scratch/EvalMath-pinned/...`):
```bash
vramorama run --vram 4096M --owner bpd-bench-c2 --max-commit 92 -- \
  python -u -m research_gym.bpd_steering_bench.runner campaign2 \
  --task sudoku_4x4 --archs trm,ldt --ldt-uninformed \
  --treat-arm S2_protected_bpd_steer --sham-arm S2_ctrl_rotated_sham \
  --n-roots 64 --steps 180 --d-model 96 --ffn-dim 256 --lr 1.5e-3 \
  --batched-k 16 --device cuda --out-dir experiments/bpd_steering_bench_01
```

### Campaign 3: Adaptive Curriculum (`TF-02E`), Phase-Gated Steering & 5M Scale Check (186 runs)
```bash
vramorama run --vram 4096M --owner bpd-bench-c3 --max-commit 92 -- \
  python -u -m research_gym.bpd_steering_bench.runner campaign3 \
  --task sudoku_4x4 --seeds 301,307,311,313,317,331 \
  --steps 200 --scale-steps 200 --svd-rank 8 --n-inner 1 \
  --device cuda --out-dir experiments/bpd_steering_bench_01
```

### Campaign 3D: LDT Membrane-Invariance Causal Ablation (36 runs: 445K `n=6` + 5.03M `n=3`)
```bash
vramorama run --vram 4096M --owner bpd-bench-c3d --max-commit 92 -- \
  python -u -m research_gym.bpd_steering_bench.runner campaign3d \
  --task sudoku_4x4 --seeds 301,307,311,313,317,331 \
  --steps 200 --n-inner 1 --device cuda --out-dir experiments/bpd_steering_bench_01
```

### Figure Generation
```bash
python -c "from pathlib import Path; from research_gym.bpd_steering_bench.visualize import generate_figures; print(generate_figures(Path('experiments/bpd_steering_bench_01')))"
```
