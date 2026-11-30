# STABLE-ERASE-02

Reference: https://arxiv.org/abs/2611.34051 . Standalone synthetic experiment; no claim of trained-model reproduction.

Run from this directory: `OPENBLAS_NUM_THREADS=1 python matched.py`. NumPy and Python only. Generates 120 retrieval records, 240 random replay records, 360 planted replay records. Widths 32,64,128; seeds 100–107; 256 writes and 32 most recent queries per root; every arm has identical additive writes. First 64 real synthetic writes initialize arm-specific warm states. From step 65 onward, writes are suppressed. Random full-dimensional replay to 8192; fixed rational pair embedded in first two coordinates to 65536. Scaled arithmetic measures hypothetical mathematical amplification/decay, not raw hardware overflow. Float64 only.

Local execution receipt:
| arm | correct/768 | random 8192 median log10 ratio | planted 65536 median log10 ratio |
|---|---:|---:|---:|
| asym | 273 | -18.748839 | +2061.404863 |
| sym | 286 | -20.739070 | -0.006450 |
| normalized | 341 | -192.255546 | -2021.257841 |
| projection | 423 | -27.995826 | -0.006794 |
| sym_decay | 423 | -56.203220 | -285.778786 |

The projection arm uses the same additive writes as the other arms. Spectral normalization acts on the whole state, including untouched coordinates. Symmetric plus decay multiplies the entire erased state by 0.99. Random replay alone fails to expose the switching instability. Large negative growth is also a retention concern. Retrieval scores share roots and queries; do not treat 768 queries as independent observations.

Exact pair: A1=[[16/25,0],[-12/25,1]], A2=[[1,-12/25],[0,16/25]]. Conjugate their product by diag(1,-1): [[544,300],[192,400]]/625. On v=(3,2), this is componentwise >=1.1v. Nonnegative matrix induction proves exponential growth. Each A_i has spectral radius 1. MathCan branch research/stable-erase-02-20261130 holds finite-coordinate proof candidates.

## Next checkpoint qualification

- HybridTRMLDT: add float32/raw replay, finite flags, matched wall time, retrieval-age sweep and matched residual-write comparison. Then instrument actual latent state transition. Keep explicit typed state separate.
- DataGoblin / Floodgates: inspect checkpoint update, distinguish recurrence, residual, gate and write. Log hidden state norms and read/write-disabled replay separately. Do not modify existing checkpoint weights or change trained architecture until parity and held-out evaluation.
- LoopedTransformers: use local JVP/VJP power iteration for pass and cumulative Jacobian singular gain, with fixed inputs and pass 3/4 comparison. A shared norm certificate is required before promoting an erase fix.
- BPD: evaluate cumulative gain as a routing feature under equal compute against shuffled, loss-only and uniform selectors. Keep calibration/evaluation roots disjoint.
- SelfModels: test controller switching with reset and forcing isolated; compare common quadratic metric certificates to per-mode eigenvalue tests. Include retention and policy reward alongside stability.

No real model checkpoint experiments were run. No architectural claim beyond the stated mathematical update is supported.

## Numerical follow-up

Run `OPENBLAS_NUM_THREADS=1 python regression.py` after matched.py. All 300 randomized matrix/energy oracle cases passed in the local environment; the exact rational pair certificate also passed. One width-32 seed-100 raw replay, storing state at the specified dtype every step: asymmetric first nonfinite state at token 1299 (float32) and 9861 (float64); all other arms finite through 65536. Symmetric final norm ratio 0.975423 in both. Normalized and symmetric-decay states reach tiny values; a zero reported float64 norm may be squared-norm underflow and is not evidence of an exactly zero state.

Seed-block bootstrap (eight seeds, widths kept together, 20000 resamples): symmetric +1.693 pp [0.391, 2.995], normalized +8.854 [5.208, 12.760], projection +19.531 [16.927, 22.396], symmetric-decay +19.531 [16.016, 23.307]. Exploratory synthetic intervals only. The regression script generates the raw result file.

## STABLE-ERASE-03: coordinate leakage and protected memory

Run `OPENBLAS_NUM_THREADS=1 python protected.py`. The script emits 2,592 root/checkpoint rows for nine arms, 72 shared width/seed/geometry roots, four horizons. Eight seeds 200–207, widths 32/64/128, value dimension 16, cold rank 8. Three geometries: coordinate-aligned orthogonal hot keys; randomly rotated orthogonal hot keys; rotated hot keys with 10% cold-subspace amplitude. All arms use matched additive writes except protected_both, which projects writes as well as erase directions. Protected arms receive the true cold basis as an oracle.

At 8192 writes:
| arm | rotated cold | rotated recent | leaky cold | leaky recent |
|---|---:|---:|---:|---:|
| symmetric | 0% | 72.27% | 0.52% | 70.70% |
| global decay .99 | 0% | 79.69% | 0% | 78.52% |
| selective .1 | 0% | 74.35% | 0.52% | 72.66% |
| selective .5 | 0.52% | 74.74% | 0% | 74.22% |
| masked projection | 1.56% | 69.53% | 0% | 68.10% |
| key projection | 100% | 70.70% | 0% | 69.66% |
| scalar key | 100% | 76.04% | 0.52% | 73.96% |
| protected erase | 100% | 72.01% | 5.73% | 65.62% |
| protected both | 100% | 72.01% | 100% | 70.18% |

Coordinate global decay yields 100% cold top-1 recall but median alignment 1.7519e-36. Rotated scalar-key gate yields median cold relative error 7.525e-15. Leaky protected-erase-only error 3.172; protected-both 8.53e-15. The overlap receipt field refers to the unmodified masked erase direction.

Exact witness: k=(3/5,4/5), z=(-4/5,3/5), u=(3/5,0). k dot z=0; u dot z=-12/25. One symmetric erase reduces z-alignment to 481/625. For normalized k, scalar-key A=I-c kk^T where c=sum b_i k_i^2 is non-expansive and preserves the key's orthogonal complement. With unit q and aligned write qw^T, energy injection is bounded by ||w||²/[lambda(2-lambda)] for 0<lambda<2 (complete the square). 2000 float64 randomized checks passed, max absolute identity residual 5.12e-13. A perpendicular forcing sequence can grow linearly even for symmetric erase. For an orthogonal protected projector P, Pq=0 and PW=0 imply PS'=PS.

All results are synthetic and exploratory, not model or checkpoint validation. Scalar-key and protected-subspace arms have different erase direction semantics from channel gating. Protected-both also changes the write. No learned cold-subspace estimator is tested.

## STABLE-ERASE-04: learned minor-component projection

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python learned.py`. 48 width/seed/regime roots (seeds 300–307, widths 32/64/128), 13 arms, 4,096 writes, six checkpoints, 3,744 records. The stationary and switched worlds share the entire first half, so they are paired, not independent. Before the first write, 1,024 separate past hot keys calibrate a rank-16 streaming minor-component frame. Rank prefixes 2/4/8/16 are shared comparisons, with QR every 32 steps. Fixed uses the calibration frame, track uses learning rate .1, fast8 uses .8; coldstart8 has no calibration. No estimator observes cold keys, values, correctness, or future keys. Oracle gets the true cold frame. The switch at write 2,049 resets the memory bank to a new cold bank while retaining the estimator. This tests new-bank retention, not old-bank survival.

At 4,096 writes:

| Arm | Stationary cold | Stationary recent | Switch cold | Switch recent | Switch coverage |
|---|---:|---:|---:|---:|---:|
| sym | .52% | 72.01% | 1.04% | 71.88% | 0 |
| scalar | 1.04% | 76.30% | 2.60% | 75.13% | 0 |
| oracle | 100% | 71.74% | 100% | 71.35% | 1 |
| fixed8 | 93.23% | 71.88% | 5.21% | 64.97% | .133 |
| track2 | 8.33% | 72.66% | 2.60% | 72.14% | .243 |
| track4 | 32.81% | 72.53% | 8.85% | 72.01% | .477 |
| track8 | 97.92% | 71.74% | 34.38% | 70.44% | .898 |
| track16 | 100% | 60.03% | 62.50% | 60.03% | .988 |
| fast8 | 1.56% | 70.70% | 3.65% | 70.44% | .950 |
| coldstart8 | 23.96% | 72.53% | 31.25% | 70.96% | .865 |

Stationary track8 median coverage .996, cold relative error .281; switch error .907. Stationary coldstart8 reaches .996 coverage but .891 error. Final coverage is not a certificate of historical retention. Total local wall 16.375 s, aggregate shared estimator time 1.698 s (not a per-rank production timing). Projected arms change write directions, and the higher-rank arm uses more storage. Synthetic float64 results, exploratory.

For fixed ground-truth orthogonal projector P*, and active projector P_t satisfying P_t ΔS_t=0, ||P*(S_T-S_0)||_F <= sum_t ||P*-P_t||_2 ||ΔS_t||_F. For the moving observable P_t S_t, the exact step change is (P_{t+1}-P_t)S_{t+1}, hence its drift is bounded by sum_t ||P_{t+1}-P_t||_2 ||S_{t+1}||_F. These inequalities motivate a separate history-aware budget for active-projector changes, and an estimator that can train in shadow without changing the active erase/write basis. They do not establish that a small drift budget suffices after an unobserved regime shift.
