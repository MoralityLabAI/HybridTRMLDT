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
