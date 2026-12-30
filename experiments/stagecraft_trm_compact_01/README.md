# STAGECRAFT-TRM-COMPACT-01

Integrating the verbatim Stagecraft spool-gate engine (`GPTStoryworld @ acda4eb9`), the 5M two-state TRM Foundry (`HybridTRMLDT #70 @ d7f5eb21`), and CB26 specialist-preserving compaction + 3D Z-axis frontier auditing (`Compactification-Theory #347 @ fda0e736`) under strict CPU-only FP32 `R14_full_bptt` compute (`4` threads, `< 5 GiB` hard RAM cap, `0 MiB` GPU VRAM, `$0.00` paid compute, `0` sealed-reserve reads).

## Contents

- **Reusable Package (`research_gym/stagecraft_trm_compact/`):**
  - `stagecraft_engine_pinned.py`: Verbatim pinned Stagecraft spool-gate engine (`sha256 = d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b`).
  - `trajectory_env.py`: Strict sealed-reserve firewall (`SafeStagecraftKeyring`), zero-leakage closed-loop `StagecraftSearchEnv`, position-aligned `L=54` / 26-slot verified transition supervisor, streaming curriculum batcher, and independent `StagecraftOracle.verify()` rollout evaluator.
  - `compact_trm.py`: `CompactFaithfulTRM` (`1×` byte-exact parity with `FaithfulTRM`), DEV-only CB26 BLC forward-backward specialist decomposition, physical RMSNorm-folded weight excision (`2×`, `4×`), and two-state `(y, z)` counterfactual patching causal auditor.
  - `trainer.py`: Strict CPU-only, 4-thread, `< 5 GiB` RAM-capped, sibling-yielding FP32 `R14_full_bptt` streaming trainer with atomic checkpointing & resume.
  - `zaxis_metrics.py`: Canonical `zstd -19` MDL billing, 3D `HV_3D` frontier, paired root-bootstrap CIs, Holm-Bonferroni correction, and receipt SHA-256 sealing.
- **Experiment Artifacts (`experiments/stagecraft_trm_compact_01/`):**
  - `REPORT.md` — Full quantitative report, width/OOD/causality/MDL/latency tables, and banked negatives.
  - `VERDICT.md` — Claim-local verdict and double-dissociation diagnosis.
  - `CHECKPOINT_MANIFEST.json` — Pinned Hugging Face URIs & SHA-256 hashes for all 20 weights-only checkpoints (`270.9 MiB`).
  - `receipts/` — SHA-256-sealed JSON receipts (`phase0_pilot_5m.json` through `phase4_full_eval.json`).
  - `figures/` — 4 publication figures (`fig1`..`fig4`).
  - `SHA256SUMS.txt` — Integrity manifest covering all committed experiment & library files.

## Reproduction

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

# 1. Verify all unit & integration invariants (pins, firewall, 1x parity, physical 2x/4x excision)
python -u -m unittest -v experiments/stagecraft_trm_compact_01/test_stagecraft_trm_compact_01.py

# 2. Reproduce full resumable CPU pipeline (train_5m -> compact -> scratch -> eval)
python -u experiments/stagecraft_trm_compact_01/run_stagecraft_trm_compact_01.py \
  --phase all --steps-5m 700 --cal-steps 100 --steps-scratch 700 \
  --threads 4 --microbatch 8 --accum 2 --lr 1.0e-3 --cal-lr 6.0e-4

# 3. Render figures & verify SHA-256 manifest
python -u experiments/stagecraft_trm_compact_01/plot_results.py
python -u experiments/stagecraft_trm_compact_01/generate_manifest.py
```
