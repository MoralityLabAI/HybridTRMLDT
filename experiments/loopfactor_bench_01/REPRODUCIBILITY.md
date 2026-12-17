# Reproducibility Guide: LoopFactor-Bench v1

All experiments in `experiments/loopfactor_bench_01/` are fully deterministic given the fixed seeds below and require zero private data or sealed test splits.

## 1. Unit Tests & Static Checks

```bash
pytest -v tests/test_loopfactor_bench.py tests/test_bpd_steering_bench.py
ruff check research_gym/loopfactor_bench tests/test_loopfactor_bench.py
```

## 2. Campaign A — Aggregated 8-Family Public + Internal Suite (72 GPU Runs)

```bash
python -u -m research_gym.loopfactor_bench.runner public-suite \
  --out experiments/loopfactor_bench_01 \
  --seeds 101,102,103 \
  --steps 350 \
  --train-size 1000 \
  --dev-size 128 \
  --batch-size 64 \
  --lr 2.5e-3
```

## 3. Campaign B — `LoopFactor-2x2` Utilization vs. Meta-Learning Factorization (25 GPU Runs)

```bash
python -u -m research_gym.loopfactor_bench.runner loopfactor \
  --out experiments/loopfactor_bench_01 \
  --seeds 201,202,203,204,205 \
  --steps 600 \
  --train-size 4800 \
  --eval-per-cell 128 \
  --ttt-rules 12 \
  --d-model 128 \
  --batch-size 64 \
  --lr 2.5e-3
```

## 4. Campaign C — Live `Basil-1B` Elastic-Loop Probe on AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM)

Requires `Dexys-NPU-Runners` (`shared/xdna2-deli-engine`) and a converted `basil-1b-npu` checkpoint:

```bash
python -u -m research_gym.loopfactor_bench.runner basil-npu-probe \
  --model-dir "$NPU_DELI_MODELS_DIR/basil-1b-npu" \
  --dexy-repo /path/to/Dexys-NPU-Runners \
  --out experiments/loopfactor_bench_01 \
  --loops-list 1,2,4,8 \
  --per-cell 16 \
  --batch-size 8 \
  --max-new-tokens 16
```

## 5. Publication Figure Generation

```bash
python -m research_gym.loopfactor_bench.visualize \
  --public experiments/loopfactor_bench_01/public_suite_report.json \
  --loopfactor experiments/loopfactor_bench_01/loopfactor_2x2_report.json \
  --basil experiments/loopfactor_bench_01/basil_npu_elastic_probe_report.json \
  --out experiments/loopfactor_bench_01/figures
```
