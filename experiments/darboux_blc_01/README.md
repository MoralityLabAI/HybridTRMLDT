# DARBOUX-BLC-01 — Darboux-Style Intertwining for Recurrent-Transformer Circuit Transfer

Evaluates discrete-time **Darboux intertwining ($D J_1 \approx J_2 D$)** across local recurrent-loop linearizations $(J_1, J_2)$ against matched-rank **PCA**, **CCA**, **ordinary LoRA**, **pure spectral Darboux**, **random orthogonal shams**, and an explicit **$D = 0$ non-degeneracy gate** on both a controlled noninvertible synthetic witness and real frozen Stagecraft recurrent TRMs (`5M`, `2×`, `4×` from `STAGECRAFT-TRM-COMPACT-01`).

## Key Files

- `research_gym/darboux_blc/operators.py` — Matched-rank operators (`darboux_blc`, `darboux_pure`, `lora_matched`, `cca_matched`, `pca_matched`, `random_orth_sham`), exact $O(r d^2)$ factorized trace intertwining objective, `D=0` non-degeneracy audit, and Darboux adapter conjugation $\Delta_2 = D \Delta_1 D^+$.
- `research_gym/darboux_blc/synthetic_witness.py` — Controlled rectangular (`32 -> 24`, `r*=8`, `r_dark=6`) Dark-Mode Mirage & 3-step OOD witness.
- `research_gym/darboux_blc/trm_intertwining.py` — Exact local visit Jacobian extractor (verified `< 2e-3` rel err vs `torch.func.jvp`), live frozen-TRM counterfactual intervention & nonlinear dynamical transport evaluator, transitive composition (`D21@D10`), and zero-shot adapter conjugation benchmark.
- `experiments/darboux_blc_01/THEORY_NOTE.md` — Formal theorem, Dark-Mode Mirage counterexample, denominator-inflation cheat analysis, and literature distinction from Pu & Chen (*Physica D*, 2024).
- `experiments/darboux_blc_01/REPORT.md` & `VERDICT.md` — Complete quantitative tables, Holm-Bonferroni tests, and honest banked negatives.
- `experiments/darboux_blc_01/receipts/` — SHA-256-sealed JSON receipts (`regime_a` through `regime_d`).
- `experiments/darboux_blc_01/figures/` — 4 publication figures (`fig1`..`fig4`).

## Reproduction

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u -m unittest -v experiments/darboux_blc_01/test_darboux_blc_01.py
python -u experiments/darboux_blc_01/run_darboux_blc_01.py --threads 4 --ranks 16,32 --n-dev-anchors 4 --n-hold-anchors 3 --n-hold-pairs 64
python -u experiments/darboux_blc_01/plot_darboux_blc_01.py
python -u experiments/darboux_blc_01/generate_manifest.py
```
