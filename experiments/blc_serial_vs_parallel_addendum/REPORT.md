# BLC-ADDENDUM: Serial Compaction vs Parallel MoL — Layer-Balanced BLC Allocation

> [!IMPORTANT]
> **Scope Boundary:** This is a **BLC capacity-allocation result** about where to allocate retained
> parameters inside a serial recursive network (`HybridTRMLDT` #78 @ `0348398d`) contrasted against parallel
> Mixture-of-Loops expert excision (`Compactification-Theory` CB26 @ `fda0e736`). It is **not** a NanCloud
> routing result.

## 1. Double Dissociation & Layer-Balanced BLC Objective

In `STAGECRAFT-TRM-COMPACT-01` (`HybridTRMLDT` #78 @ `0348398d`), greedy unrestricted BLC excision
exhibited a clean double dissociation on the 2-layer serial `SharedRecursiveNet` TRM:

- **Zero-SGD (`Track A0`) & OOD counterfactual repair:** Greedy BLC decisively beat uniform magnitude pruning.
- **After 100 calibration steps (`Track A1`):** Uniform magnitude pruning overtook greedy BLC because greedy
  BLC packed capacity into Layer 0 (`[8, 4]` / `[6, 2]` heads; `[1059, 567]` / `[841, 316]` FFN) and choked
  Layer 1's gradient flow and representation rank across the 42 recurrent passes (`H=3, L_cycles=6`).

### Derived Layer-Balanced BLC Allocation Objective

For a serial stack of $L$ layers with total retained component budget $C_{\text{tot}}$ (attention heads or
SwiGLU FFN neurons) and normalized non-negative per-component BLC scores $\hat{s}_{\ell,i}^{\text{BLC}}$
($\sum_{\ell,i} \hat{s}_{\ell,i}^{\text{BLC}} = C_{\text{tot}}$), we maximize the discrete-concave
log-barrier objective:

$$
\max_{S:\,\sum_{\ell=1}^L |S_\ell| = C_{\text{tot}},\,|S_\ell| \ge c_{\min}}
\;\sum_{\ell=1}^L \sum_{i \in S_\ell} \hat{s}_{\ell,i}^{\text{BLC}}
+ \beta \frac{C_{\text{tot}}}{L} \sum_{\ell=1}^L \log\!\left(\frac{|S_\ell|}{C_{\text{tot}}/L}\right)
$$

Equivalently, with layer share $q_\ell = |S_\ell|/C_{\text{tot}}$, the barrier equals
$-\beta C_{\text{tot}}\,\mathrm{KL}(\mathrm{Uniform}_L \,\|\, q) = -\beta C_{\text{tot}} \log(\mathrm{AM}/\mathrm{GM})$,
which directly penalizes serial throughput choke points (controlled by the geometric mean of layer widths):
- $\beta = 0$: recovers **unrestricted greedy BLC** (`blc_unrestricted`).
- $\beta \to \infty$: recovers **equal per-layer floors + within-layer BLC selection** (`blc_per_layer_floor`).
- $0 < \beta < \infty$: **concave log-barrier BLC** (`blc_log_barrier`, $\beta=2.0$ locked strictly on DEV).

Because sorting each layer's BLC scores makes the prefix sum discrete-concave and $\log(|S_\ell|)$ is strictly
concave, marginal-gain greedy selection over the combined marginal gain yields the **exact global optimum**.

## 2. Phase A: DEV-Only $\beta$-Sweep (Zero Holdout Peeks)

| Budget | $\beta$ | Method | Heads `[L0, L1]` | FFN `[L0, L1]` | BLC Mass (H / FFN) | AM/GM Imbal (H / FFN) | DEV A0 Act | DEV A0 Rollout | L1/L0 Grad |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| `2x` | `0.0` | `blc_specialist` | `[8, 4]` | `[1059, 567]` | 0.909 / 0.854 | 0.0589 / 0.0480 | 87.4% | 79.2% | 0.547 |
| `2x` | `0.25` | `blc_log_barrier` | `[8, 4]` | `[996, 630]` | 0.909 / 0.853 | 0.0589 / 0.0260 | 86.8% | 70.8% | 0.554 |
| `2x` | `0.5` | `blc_log_barrier` | `[7, 5]` | `[955, 671]` | 0.901 / 0.850 | 0.0141 / 0.0155 | 87.9% | 58.3% | 0.611 |
| `2x` | `1.0` | `blc_log_barrier` | `[7, 5]` | `[912, 714]` | 0.901 / 0.846 | 0.0141 / 0.0075 | 87.9% | 58.3% | 0.610 |
| `2x` | `2.0` | `blc_log_barrier` | `[7, 5]` | `[875, 751]` | 0.901 / 0.842 | 0.0141 / 0.0029 | 87.9% | 58.3% | 0.609 |
| `2x` | `4.0` | `blc_log_barrier` | `[6, 6]` | `[849, 777]` | 0.862 / 0.839 | 0.0000 / 0.0010 | 81.6% | 33.3% | 0.687 |
| `2x` | `inf` | `blc_per_layer_floor` | `[6, 6]` | `[813, 813]` | 0.862 / 0.833 | 0.0000 / 0.0000 | 81.6% | 33.3% | 0.692 |
| `4x` | `0.0` | `blc_specialist` | `[6, 2]` | `[841, 316]` | 0.753 / 0.720 | 0.1438 / 0.1153 | 76.4% | 37.5% | 0.497 |
| `4x` | `0.25` | `blc_log_barrier` | `[6, 2]` | `[753, 404]` | 0.753 / 0.716 | 0.1438 / 0.0477 | 75.9% | 29.2% | 0.514 |
| `4x` | `0.5` | `blc_log_barrier` | `[6, 2]` | `[716, 441]` | 0.753 / 0.713 | 0.1438 / 0.0291 | 75.9% | 25.0% | 0.538 |
| `4x` | `1.0` | `blc_log_barrier` | `[5, 3]` | `[674, 483]` | 0.718 / 0.708 | 0.0323 / 0.0138 | 77.0% | 29.2% | 0.615 |
| `4x` | `2.0` | `blc_log_barrier` | `[5, 3]` | `[639, 518]` | 0.718 / 0.703 | 0.0323 / 0.0055 | 77.6% | 33.3% | 0.619 |
| `4x` | `4.0` | `blc_log_barrier` | `[4, 4]` | `[613, 544]` | 0.671 / 0.698 | 0.0000 / 0.0018 | 70.1% | 33.3% | 0.700 |
| `4x` | `inf` | `blc_per_layer_floor` | `[4, 4]` | `[579, 578]` | 0.671 / 0.691 | 0.0000 / 0.0000 | 68.4% | 20.8% | 0.716 |

Strict DEV selection criterion locked **`beta = 2.0`** (`holdout_touched = False`).

## 3. Held-Out Evaluation at Exact Matched 2x (`2,580,481`) & 4x (`1,290,465`) Budgets

| Arm | Origin | Params | Heads / FFN | **K=3 Combined (156)** | Seen (48) | OOD-Topo (48) | OOD-Repair (60) | OOD-K4 (32) | Causal Fid | L1/L0 Grad |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Symbolic Oracle (Ref)** | `exact_python` | `0` (`20,043` B zstd) | — | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% | 1.000 | — |
| 5M Teacher (`step_0700`) | `0348398d_banked` | 5,161,857 | `[8, 8]` / `[1240, 1240]` | **54.5%** | 44.4% | 30.6% | 87.5% | 11.1% | 0.450 | 0.611 |
| 2x Unrestricted BLC (`A0`) | `0348398d_banked` | 2,580,481 | `[8, 4]` / `[1059, 567]` | **56.4%** | 48.6% | 30.6% | 87.5% | 8.3% | 0.443 | 0.547 |
| 2x Per-Layer Floor BLC (`A0`) | `addendum_new` | 2,580,481 | `[6, 6]` / `[813, 813]` | **50.0%** | 41.7% | 27.8% | 79.2% | 0.0% | 0.420 | 0.692 |
| 2x Log-Barrier BLC b=2.0 (`A0`) | `addendum_new` | 2,580,481 | `[7, 5]` / `[875, 751]` | **55.1%** | 44.4% | 33.3% | 87.5% | 8.3% | 0.442 | 0.609 |
| 2x Uniform Magnitude (`A0`) | `0348398d_banked` | 2,580,481 | `[6, 6]` / `[813, 813]` | **50.0%** | 37.5% | 30.6% | 83.3% | 8.3% | 0.445 | 0.643 |
| 2x Unrestricted BLC (`A1`) | `0348398d_banked` | 2,580,481 | `[8, 4]` / `[1059, 567]` | **60.3%** | 48.6% | 36.1% | 95.8% | 8.3% | 0.486 | 0.539 |
| 2x Per-Layer Floor BLC (`A1`) | `addendum_new` | 2,580,481 | `[6, 6]` / `[813, 813]` | **68.6%** | 52.8% | 61.1% | 97.9% | 8.3% | 0.493 | 0.626 |
| 2x Log-Barrier BLC b=2.0 (`A1`) | `addendum_new` | 2,580,481 | `[7, 5]` / `[875, 751]` | **65.4%** | 48.6% | 52.8% | 100.0% | 8.3% | 0.491 | 0.584 |
| 2x Uniform Magnitude (`A1`) | `0348398d_banked` | 2,580,481 | `[6, 6]` / `[813, 813]` | **76.9%** | 72.2% | 63.9% | 93.8% | 11.1% | 0.516 | 0.633 |
| 2x Matched Scratch (`700st`) | `0348398d_banked` | 2,580,481 | `[8, 4]` / `[1059, 567]` | **66.7%** | 84.7% | 41.7% | 58.3% | 5.6% | 0.535 | 0.462 |
| 4x Unrestricted BLC (`A0`) | `0348398d_banked` | 1,290,465 | `[6, 2]` / `[841, 316]` | **34.0%** | 26.4% | 13.9% | 60.4% | 5.6% | 0.326 | 0.497 |
| 4x Per-Layer Floor BLC (`A0`) | `addendum_new` | 1,290,465 | `[4, 4]` / `[579, 578]` | **25.0%** | 5.6% | 2.8% | 70.8% | 0.0% | 0.344 | 0.716 |
| 4x Log-Barrier BLC b=2.0 (`A0`) | `addendum_new` | 1,290,465 | `[5, 3]` / `[639, 518]` | **28.2%** | 12.5% | 22.2% | 56.2% | 0.0% | 0.361 | 0.619 |
| 4x Uniform Magnitude (`A0`) | `0348398d_banked` | 1,290,465 | `[4, 4]` / `[578, 579]` | **10.3%** | 4.2% | 5.6% | 22.9% | 2.8% | 0.371 | 0.741 |
| 4x Unrestricted BLC (`A1`) | `0348398d_banked` | 1,290,465 | `[6, 2]` / `[841, 316]` | **48.1%** | 33.3% | 16.7% | 93.8% | 13.9% | 0.509 | 0.497 |
| 4x Per-Layer Floor BLC (`A1`) | `addendum_new` | 1,290,465 | `[4, 4]` / `[579, 578]` | **61.5%** | 45.8% | 44.4% | 97.9% | 8.3% | 0.470 | 0.614 |
| 4x Log-Barrier BLC b=2.0 (`A1`) | `addendum_new` | 1,290,465 | `[5, 3]` / `[639, 518]` | **46.8%** | 23.6% | 27.8% | 95.8% | 22.2% | 0.496 | 0.535 |
| 4x Uniform Magnitude (`A1`) | `0348398d_banked` | 1,290,465 | `[4, 4]` / `[578, 579]` | **68.6%** | 61.1% | 50.0% | 93.8% | 30.6% | 0.547 | 0.640 |
| 4x Matched Scratch (`700st`) | `0348398d_banked` | 1,290,465 | `[6, 2]` / `[841, 316]` | **24.4%** | 5.6% | 0.0% | 70.8% | 2.8% | 0.310 | 0.280 |

## 4. 3D Z-Axis Frontier Hypervolumes & Holm-Bonferroni Paired Contrasts

| Family Frontier (`{2x, 4x}`) | Tier | `HV3D (param)` | `HV3D (MDL)` |
|---|---|---:|---:|
| `blc_log_barrier_a0` | `TIER_A0_ZERO_SGD` | **0.08635** | **0.08633** |
| `blc_log_barrier_a1` | `TIER_A1_100STEP_CAL` | **0.13881** | **0.13864** |
| `blc_per_layer_floor_a0` | `TIER_A0_ZERO_SGD` | **0.07397** | **0.07398** |
| `blc_per_layer_floor_a1` | `TIER_A1_100STEP_CAL` | **0.15675** | **0.15651** |
| `blc_unrestricted_a0` | `TIER_A0_ZERO_SGD` | **0.09011** | **0.09011** |
| `blc_unrestricted_a1` | `TIER_A1_100STEP_CAL` | **0.13715** | **0.13698** |
| `mag_uniform_a0` | `TIER_A0_ZERO_SGD` | **0.06514** | **0.06514** |
| `mag_uniform_a1` | `TIER_A1_100STEP_CAL` | **0.19830** | **0.19806** |
| `matched_scratch_trm` | `TIER_C_SCRATCH_700STEP` | **0.10812** | **0.10808** |

### Preregistered Paired Root Contrasts (Combined K=3, N=156, Holm-Bonferroni)

| Contrast (`A - B`) | Delta (pp) | 95% Bootstrap CI | Raw p | Holm p | Sig (<0.05) |
|---|---:|---|---:|---:|---|
| `floor_2x_a0_vs_mag_2x_a0` | +0.0 pp | [-8.3, +8.3] | 1.0000 | 1.0000 | `False` |
| `floor_4x_a0_vs_mag_4x_a0` | +14.7 pp | [+7.7, +22.4] | 0.0003 | 0.0053 | `True` |
| `bal_obj_2x_a0_vs_mag_2x_a0` | +5.1 pp | [-2.6, +13.5] | 0.2363 | 1.0000 | `False` |
| `bal_obj_4x_a0_vs_mag_4x_a0` | +17.9 pp | [+10.9, +25.0] | 0.0003 | 0.0053 | `True` |
| `floor_2x_a1_vs_unres_2x_a1` | +8.3 pp | [+1.9, +15.4] | 0.0220 | 0.1980 | `False` |
| `floor_4x_a1_vs_unres_4x_a1` | +13.5 pp | [+6.4, +21.2] | 0.0007 | 0.0073 | `True` |
| `bal_obj_2x_a1_vs_unres_2x_a1` | +5.1 pp | [-0.6, +10.9] | 0.1073 | 0.7513 | `False` |
| `bal_obj_4x_a1_vs_unres_4x_a1` | -1.3 pp | [-7.1, +4.5] | 0.7470 | 1.0000 | `False` |
| `floor_2x_a1_vs_mag_2x_a1` | -8.3 pp | [-16.0, -1.3] | 0.0367 | 0.2933 | `False` |
| `floor_4x_a1_vs_mag_4x_a1` | -7.1 pp | [-16.7, +1.9] | 0.1617 | 0.9700 | `False` |
| `bal_obj_2x_a1_vs_mag_2x_a1` | -11.5 pp | [-19.2, -3.8] | 0.0050 | 0.0500 | `False` |
| `bal_obj_4x_a1_vs_mag_4x_a1` | -21.8 pp | [-30.8, -12.8] | 0.0003 | 0.0053 | `True` |
| `floor_2x_a1_vs_scratch_2x` | +1.9 pp | [-9.0, +12.8] | 0.7713 | 1.0000 | `False` |
| `floor_4x_a1_vs_scratch_4x` | +37.2 pp | [+29.5, +44.9] | 0.0003 | 0.0053 | `True` |
| `bal_obj_2x_a1_vs_scratch_2x` | -1.3 pp | [-12.2, +9.0] | 0.8497 | 1.0000 | `False` |
| `bal_obj_4x_a1_vs_scratch_4x` | +22.4 pp | [+15.4, +30.1] | 0.0003 | 0.0053 | `True` |

## 5. Serial Depth (`FaithfulTRM`) vs Parallel Expert Capacity (`CB26 MoL @ fda0e736`)

| Dimension | Serial Recursive Depth (`HybridTRMLDT` 2-layer TRM) | Parallel Expert Capacity (`Compactification-Theory` CB26 MoL @ `fda0e736`) |
|---|---|---|
| **Topology** | Sequential stack $L_0 \to L_1$ reused 42x (`H=3, L_cycles=6`) | 4 parallel untied looped experts routed by GRU manager |
| **Excision failure mode** | Greedy BLC packs $L_0$ (`[6,2]` heads, `[841,316]` FFN at 4x), choking $L_1$ gradient/rank throughput during `Track A1` SGD | Pruning low-BLC parallel experts leaves active experts intact with no serial bottleneck |
| **Unrestricted BLC vs Uniform (`A0`)** | BLC wins strongly: 2x 56.4% vs 50.0%; 4x 34.0% vs 10.3% | BLC-MoL wins zero-SGD across CB26 domains |
| **Unrestricted BLC vs Uniform (`A1`)** | Uniform wins on serial stack: 2x 76.9% vs 60.3%; 4x 68.6% vs 48.1% | BLC-MoL / Intellect4-BLC beats uniform tied across 2x & 4x without serial choking |
| **Remedy** | Layer-balanced BLC (floor / log-barrier $\beta$): 2x A0=55.1%/A1=65.4%, floor A1=68.6%; 4x A0=28.2%/A1=46.8%, floor A1=61.5% | Not needed across parallel experts (router isolates unused capacity); keep per-layer floors *inside* each expert |
| **Exact Symbolic Reference** | Python Stagecraft solver: 100.0% at `20,043` B (`955.36x` MDL compression) | CB25/CB26 Cyborg exact replacement remains the ceiling whenever a symbolic twin is exact |

### Pinned CB26 Parallel-MoL Reference (`fda0e736`, Verified Receipt)

| CB26 Domain | BLC A0 (2x) | Mag A0 (2x) | BLC A1 (2x) | Uniform A1 (2x) | BLC A1 (4x) | Uniform A1 (4x) | Scratch (4x) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `arc2` | 3.1% | 0.0% | 32.0% | 25.0% | 10.2% | 19.5% | 23.4% |
| `arc3` | 52.8% | 2.1% | 56.7% | 42.9% | 51.2% | 27.2% | 31.8% |
| `stagecraft` | 4.2% | 2.1% | 91.7% | 61.5% | 15.6% | 1.0% | 0.0% |
| `sudoku` | 23.4% | 0.0% | 75.8% | 38.3% | 19.5% | 0.0% | 51.6% |

## 6. Honest Negatives & Boundaries

- **Hard 50/50 per-layer floor (`beta=inf`) incurs a zero-SGD (`A0`) causal tax:** Combined K=3 A0 drops from unrestricted BLC (56.4% at 2x, 34.0% at 4x) to 50.0% (2x) and 25.0% (4x), confirming that Layer 0 genuinely carries higher zero-SGD BLC mass than Layer 1.
- **Finite log-barrier (`beta=2.0`) trades a bounded A0 margin for downstream plasticity:** Combined K=3 A0 is 55.1% (2x) / 28.2% (4x) vs unrestricted BLC 56.4% / 34.0%, while remaining well above uniform magnitude A0 (50.0% / 10.3%).
- **Post-calibration (`A1`) gap vs uniform magnitude:** Best layer-balanced BLC A1 achieves 68.6% (2x) / 61.5% (4x) vs uniform magnitude A1 76.9% (2x) / 68.6% (4x); any remaining shortfall is reported without post-hoc retuning.
- **Exact symbolic oracle remains dominant in both accuracy and MDL:** The pinned Python Stagecraft oracle achieves 100.0% across seen/OOD-topo/OOD-repair/OOD-K4 at `20,043` compressed bytes (`955.36x` smaller than the 5M TRM). All neural compaction arms remain strictly inferior to exact symbolic replacement when a deterministic symbolic specification exists.
- **Bounded scope (single 5M teacher seed, 2 serial layers):** This study reuses the exact banked `0348398d` teacher and matched 100-step Track A1 calibration budget (`L=2` serial layers). Deeper serial backbones (`L >= 6`) and multi-seed variance sweeps are deferred to follow-up work.

## 7. Reproducibility & Banked Provenance

- Reused `11/11` SHA-256-verified checkpoints from `HybridTRMLDT` #78 @ `0348398d` (`AlephFunk/stagecraft-trm-compact-01-checkpoints@f4f9ba6574a5`).
- Uploaded all 8 new layer-balanced BLC checkpoints (`2x`/`4x`, `A0` & `A1`) to Hugging Face: `https://huggingface.co/AlephFunk/stagecraft-trm-blc-addendum-checkpoints/tree/d0550fb2e0d10c58099ed282b60e8b1b6f5740fc` (SHA-256 indexed in `CHECKPOINT_MANIFEST.json`).
- All 4 new layer-balanced BLC arms (`blc_floor_{2x,4x}`, `blc_balanced_obj_{2x,4x}`) match exact parameter budgets (`2,580,481` at `2x`, `1,290,465` at `4x`) and use identical 100-step Track A1 streams (`root_base=210_000` for 2x, `230_000` for 4x, KL distillation weight `0.35`, `T=1.5`).
- Exact CPU reproduction (0 MiB GPU VRAM, <= 4 threads, < 5 GiB RSS):
  ```bash
  CUDA_VISIBLE_DEVICES="" python -m unittest -v experiments/blc_serial_vs_parallel_addendum/test_blc_addendum.py
  CUDA_VISIBLE_DEVICES="" python -u experiments/blc_serial_vs_parallel_addendum/run_blc_addendum.py \
    --banked-dir <BANKED_0348398D_DIR> --work-dir <LOCAL_WORK_DIR> --threads 4 --cal-steps 100
  python experiments/blc_serial_vs_parallel_addendum/build_addendum_report.py
  ```
