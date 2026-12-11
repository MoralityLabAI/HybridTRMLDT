# TRM-FOUNDRY-01 Reproducibility Guide

## Environment

- **Repository:** `MoralityLabAI/HybridTRMLDT`, branch `research/trm-foundry-01`
- **Python / PyTorch:** Python `3.12.5`, `torch==2.15.0+cpu` (`cuda_available=False`), `numpy==2.5.5`, `scipy==1.18.1`, `matplotlib==3.11.2`, `psutil==7.2.2`, `pytest==9.2.0`
- **Isolated CPU venv:** `E:\trm-foundry-01\venv` (pure CPU wheel; zero CUDA runtime linked)
- **Hardware:** Intel Core i5-11400H (6 cores / 12 logical), 23.77 GiB RAM, Windows 11, coordinated alongside sibling RTX 3050 `THETA-03` run.

## Local Storage Outside Git

Full checkpoint weights (`.pt`), full activation samples, and step-level replay captures are stored outside Git under `E:\trm-foundry-01\`:
- `E:\trm-foundry-01\checkpoints\<run_id>\step_XXXXXX.pt`
- `E:\trm-foundry-01\activations\<run_id>\acts_step_XXXXXX.pt`
- `E:\trm-foundry-01\influence\<run_id>\influence_step_XXXXXX.pt`

Immutable SHA-256 digests of every checkpoint's weights, optimizer state, and `.pt` file are recorded in Git under `experiments/trm_foundry_01/manifests/*_checkpoints.json`.

## Commands to Reproduce

```powershell
# 1. Enforce CPU-only environment
$env:CUDA_VISIBLE_DEVICES = ""

# 2. Run full unit and integration test suite
E:\trm-foundry-01\venv\Scripts\python.exe -m pytest tests/test_trm_foundry.py -v

# 3. Run fast smoke verification (all phases 0..5 in ~30 seconds)
E:\trm-foundry-01\venv\Scripts\python.exe -m research_gym.trm_foundry.campaign `
  --out experiments/trm_foundry_01_smoke --storage E:\trm-foundry-01-smoke --smoke --phase all

# 4. Reproduce full TRM-FOUNDRY-01 campaign (resumable by phase 0..5)
E:\trm-foundry-01\venv\Scripts\python.exe -m research_gym.trm_foundry.campaign `
  --out experiments/trm_foundry_01 --storage E:\trm-foundry-01 `
  --evalmath-repo C:\Users\patri\.gemini\antigravity\scratch\EvalMath `
  --hours 6.0 --reserve-minutes 30.0 --phase all
```

## Provenance & Integrity Verification

All Git-tracked receipts, manifests, figures, EvalMath preflight outputs, and DataGoblin exports are checksummed in `experiments/trm_foundry_01/SHA256_MANIFEST.json`. Verify that zero binary checkpoints (`.pt`, `.safetensors`, `.npz`) or credentials are staged in Git before pushing.
