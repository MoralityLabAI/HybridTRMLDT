# SE-05: shadow tracking, drift budgets and quarantine

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python shadow.py`. Synthetic float64, seeds 400–407, widths 32/64/128, 3 regimes, 9 arms, 4096 writes, 648 trajectories, 3888 checkpoint records. Rank 8, 1024 calibration keys, 32-step QR blocks. Switch worlds share identical key/value tapes and all pre-switch checkpoints; switch_new replaces the entire state at step 2049, switch_old retains it. Oracle receives true cold frame. Projected arms modify both writes and erase directions.

Admission uses past-block candidate excitation < .8 times active excitation and < .035; scores the same block used for learning, so not held-out. Charge ||(P_new-P_old)S||_F / ||S_initial||_F to cumulative cap. Quarantine freezes all writes after active excitation > .05 until promotion after two low-excitation blocks. Discards skipped writes; no buffer. No budget reset. External new-bank reset not charged.

| Arm | Static cold | Static recent | New cold | New recent | Old cold | Old recent |
|---|---:|---:|---:|---:|---:|---:|
| sym | 0.00 | 72.66 | 1.04 | 71.88 | 1.04 | 72.40 |
| fixed8 | 92.19 | 70.18 | 4.17 | 67.58 | 93.23 | 62.24 |
| track8 | 97.40 | 71.09 | 30.73 | 71.35 | 30.21 | 71.22 |
| budget025 | 93.75 | 70.57 | 4.69 | 67.19 | 94.27 | 61.98 |
| budget1 | 94.27 | 70.57 | 5.73 | 67.19 | 95.31 | 62.37 |
| budget4 | 97.40 | 71.61 | 6.25 | 72.14 | 27.60 | 71.88 |
| quarantine1 | 94.27 | 70.57 | 100.00 | 0.39 | 95.83 | 0.26 |
| quarantine_free | 97.40 | 71.61 | 96.88 | 49.87 | 35.42 | 49.87 |
| oracle | 100.00 | 70.57 | 100.00 | 71.61 | 100.00 | 60.81 |

All 3888 records audited, zero cap violations, max projection residual 6.513e-16. 648 pre-switch checkpoint pairs identical. Oracle cold recall 100% throughout. All strict quarantine switched roots detect at 32 post-switch writes and skip 2016 subsequent writes; all remain frozen at end. No static false alerts. Uncapped quarantine remains frozen in 7/24 roots per switch world. One CPU thread, 22.239 s. Stationary median charged drift continuous 4.078, budget4 1.852. Seed-block bootstrap, budget1 vs continuous old cold +65.104 pp [57.813,72.917]; static -3.125 pp [-6.25,-.521]; new -25 pp [-29.167,-20.313]. Exploratory.

No-reset certificate: moving projected observable drift bounded by cumulative charged drift times initial norm plus sum of per-step residual norms. A state reset adds an external jump. This is not a certificate of true cold-memory retention. Key-only estimator cannot determine which retention objective is wanted from shared key tapes; complete admission also sees state and can differ after reset.

Next: separate durable and plastic memory lanes; explicit persistence intent; fixed total bytes, compare fixed and tracking single-bank controls, non-oracle query routing, false routing rate, retention error and write liveness. Thresholds chosen as exploratory defaults. No actual model checkpoint or real-time deployment qualification.

Locally executed source verified against Git blob 4f6fa20d7c0bb3b902736ac0718fa20b879fefb2. SHA256 72dc2dff6bca0a75d9239a585abd28454a3dd96707f8410a09461b3622240dab.
