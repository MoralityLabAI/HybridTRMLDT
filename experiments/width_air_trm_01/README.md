# WIDTH-AIR-TRM-01 — Function-Preserving Width Growth + AIR Matched-Data / Matched-Compute Retention Tournament

Combines PR `#88` (`DENDRITE-TRM-01` Net2WiderNet SwiGLU width growth) with PR `#87` (`DARBOUX-BLC-02` Explicit Anti-Interference / Retention Training `AIR`) on frozen `foundry_5m_stagecraft @ step 700` under strict matched-data and cold-FLOP accounting (`0` sealed-reserve access, `\$0.00` paid compute).

## Key Files
- `PREREGISTRATION.json` — Frozen pre-training protocol, root bands, and 4 Holm-Bonferroni gates.
- `THEORY_NOTE.md` — Formal SwiGLU parallel-extension merge identity and cold-vs-amortized AIR FLOP economics.
- `REPORT.md` — Complete Track 1 (`240` fresh untouched roots × `3` seeds) and Track 2 (`16` balanced specialist pairs) results, figures, and Inky Math/MRMB transfer protocol.
- `VERDICT.md` — Claim-local gate audit (`Gate 2b PASS`; `Gates 1, 2a, 3 FAIL` — regime separation & action-vs-rollout split).
- `run_width_air_trm_01.py` — Resumable runner (`preflight`, `track1_train`, `track1_eval`, `track2_composition`, `all_gpu`).
- `test_width_air_trm_01.py` — CPU unit tests (`5/5` passing).
- `plot_width_air_trm_01.py` — Reproduces `figures/fig1`–`fig4` from sealed receipts.
- `generate_manifest.py` / `SHA256SUMS.txt` — Hygiene scanner and SHA-256 verification manifest.
- `research_gym/width_air_trm/` — `ParallelSwiGLUExtension`, lossless dense merge, cold FLOP ledger, and bounded AIR KL loss.

## Reproduce
```bash
# 1. CPU unit tests + Phase 0 preflight
OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python experiments/width_air_trm_01/test_width_air_trm_01.py
OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE python experiments/width_air_trm_01/run_width_air_trm_01.py --phase preflight --device cpu --cpu-threads 1

# 2. Full GPU tournament via vramorama (1,536 MiB lease)
vramorama run --vram 1536M --owner width-air-trm-01 --max-commit 92 --guard-power 60 --restart 3 -- \
  python -u experiments/width_air_trm_01/run_width_air_trm_01.py --phase all_gpu --device cuda

# 3. Figures & SHA-256 manifest
python experiments/width_air_trm_01/plot_width_air_trm_01.py
python experiments/width_air_trm_01/generate_manifest.py
```
