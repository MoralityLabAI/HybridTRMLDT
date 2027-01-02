# DARBOUX-BLC-02 — Locality Capacity Gates, Cheap Screening, and Explicit Anti-Interference Adapter Retention

Reproducible CPU-only (`0 MiB` GPU VRAM, `1` contention-free thread, `< 500 MiB` peak RSS, `\$0.00` compute, `0` sealed-reserve reads) follow-up to [`DARBOUX-BLC-01`](../darboux_blc_01/VERDICT.md) (`HybridTRMLDT #82 @ 4216e53f`) and `D-ADAPTER-01` (`DataGoblin @ 163c73d9`).

## Contents
- [THEORY_NOTE.md](THEORY_NOTE.md) — Mathematical synthesis of depth dispersion vs. skip-identity inflation, live nonlinear capacity gate $\mathcal{G}(\mathcal{S}, r)$, and explicit anti-interference/retention objective $\mathcal{L}_{\text{AIR}}$.
- [PREREGISTRATION.json](PREREGISTRATION.json) — Frozen gate thresholds, controls, and honest-negative commitments locked prior to execution.
- [REPORT.md](REPORT.md) — Full experimental tables, paired bootstrap 95% CIs, Holm-Bonferroni p-values, and 4 figures across Regimes 1–3.
- [VERDICT.md](VERDICT.md) — Claim-local verdicts and banked negatives.
- `receipts/` — SHA-256 sealed receipts for Regime 1 (`regime1_locality_capacity_gate.json`), Regime 2 (`regime2_cheap_screening_arena.json`), and Regime 3 (`regime3_anti_interference_retention.json`).
- `figures/` — 4 two-panel publication figures (`fig1`–`fig4`).
- `SHA256SUMS.txt` — Full manifest verified with `0` hygiene violations, `0` CRLF, and `0` raw binary weights.

## Reproduction
```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python -u -m unittest -v experiments/darboux_blc_02/test_darboux_blc_02.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python -u experiments/darboux_blc_02/run_darboux_blc_02.py --threads 1
CUDA_VISIBLE_DEVICES="" python -u experiments/darboux_blc_02/plot_darboux_blc_02.py
python -u experiments/darboux_blc_02/generate_manifest.py
```
