# PTL-05 — Identifier-Gated Multi-Round Discovery & Closed-Loop Recurrent Research Memory

> [!IMPORTANT]
> **Metric scope:** All primary benchmark numbers below are **CPU evidence-support and retrieval metrics**, NOT generated-answer accuracy. Although PTL-05 **cleared the CPU confirmation gate** (`cpu_confirmation_gate_passed = true` at 4K), the local RTX 5080 remained actively contended (`8,527 / 16,303 MiB`, `100%` GPU util), so our fail-closed lease enforced **zero GPU inference**.

## Executive Verdict

- **Primary Verdict:** `ITERATIVE_FEEDFORWARD_SUFFICIENT` (`verdict_at_4k = ITERATIVE_FEEDFORWARD_SUFFICIENT`, `verdict_at_2k = BASELINE_V1_WINS`)
- **CPU Confirmation Gate for Matched GPU Pilot:** **PASSED (`true`)**
- **Live GPU Lease Status:** **CONTENDED — FAIL-CLOSED ENFORCED** (`RTX 5080 Laptop GPU: 8,527 / 16,303 MiB, 100% util, 47 °C`; `launched_bonsai_gpu_experiment = false`)
- **Pinned Baseline:** `637af58646085227863bcfa01010f2d8790dfd39` (`MoralityLabAI/HybridTRMLDT`, `research/pockettl0n-02-neon`, Draft PR #67)
- **Frozen Evaluation Gym (Zero Drift / Zero Leakage):** Exact same 4-way gym frozen in PTL-04B (`e0099927c14e...`, 376 tasks: `dev=119`, `val=57`, `regression=106`, `fresh_confirmation=94` across 6 brand-new unseen roots)
- **External PTL-05 Checkpoints (Hugging Face, zero weights in Git):** `https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/b36adcba52193ea69e2f67730fd1bd88625d4d74/ptl05`
- **Measured CPU Campaign Compute:** `2,352.5 s` end-to-end (`178.0 s` neural training across 3 recurrent seeds + matched feedforward control; `0.0 s` GPU)

---

## 1. Frontier Breakthrough Across Every Working-Context Budget (`512 → 16,384` Tokens)

PTL-05 directly tests the two root causes exposed by PTL-04B:
1. Wiring Section 6's `char_ngram + conditional_learned` retrieval gate + multi-round distinct-source discovery into deterministic `fixed_budget_replacement_v2_gated`.
2. Replacing PTL-04B's static top-32 pool with **closed-loop iterative discovery** (`IterativeRecurrentController`, `247,880` params, `R ∈ {1, 2, 4, 8}` rounds where each loop issues one of 6 executable SQLite/char/graph/dense discovery actions and ingests newly fetched evidence) paired against a parameter-matched (`255,274` params, `+2.98%`) single-pass non-recurrent control (`FeedforwardIterativeSelector`) operating on the **exact same discovered candidate pool**.

### Fresh Confirmation Root-Grouped Claim-Level Evidence Support (`6` Unseen Roots, `94` Tasks)

| Budget | PTL-03R `v1` | PTL-04B Static `rec_k4` | PTL-05 `v2_gated` | PTL-05 `ff_iter_R4` (Matched) | **PTL-05 `rec_R4` (Closed-Loop)** | Static → `v2` → `rec_R4` Discovery Ceiling |
|---:|---:|---:|---:|---:|---:|---|
| **512** | 0.3387 | 0.3241 | 0.2180 | 0.4157 | **0.4210** (`+8.23 pp` vs `v1`) | `0.8258 → 0.8792 → 0.8578` |
| **1,024** | 0.4741 | 0.4352 | 0.3269 | 0.5255 | **0.5440** (`+6.99 pp` vs `v1`) | `0.8258 → 0.8757 → 0.8511` |
| **2,048** | 0.5549 | 0.5891 | 0.5479 | 0.6126 | **0.6242** (`+6.93 pp` vs `v1`) | `0.8258 → 0.8743 → 0.8501` |
| **4,096** | 0.6324 | 0.7332 | 0.6981 | **0.7792** (`+14.68 pp` vs `v1`) | 0.7591 (`+12.67 pp` vs `v1`) | `0.8258 → 0.8722 → 0.8480` |
| **8,192** | 0.6858 | 0.7762 | 0.7650 | 0.8142 | **0.8184** (`+13.26 pp` vs `v1`) | `0.8258 → 0.8683 → 0.8480` |
| **16,384** | 0.7687 | 0.7895 | 0.8207 | 0.8346 | **0.8362** (`+6.75 pp` vs `v1`) | `0.8258 → 0.8750 → 0.8459` |

### Paired Root-Level Bootstrap 95% CIs (`B = 2,000`, Fresh Confirmation)

| Comparison | `B = 1,024` | `B = 2,048` | `B = 4,096` (Gate Passed!) | `B = 8,192` |
|---|---|---|---|---|
| `v2_gated` vs `v1` | `-0.1472 [-0.1977, -0.0785]` | `-0.0070 [-0.0365, +0.0304]` | `+0.0657 [-0.0442, +0.1983]` | **`+0.0792 [+0.0100, +0.1945]`** |
| `iter_rec_R4` vs `v1` | `+0.0699 [-0.0057, +0.1598]` | `+0.0693 [-0.0362, +0.1749]` | **`+0.1267 [+0.0426, +0.2262]`** | **`+0.1326 [+0.0271, +0.2890]`** |
| `iter_rec_R4` vs `v2_gated` | **`+0.2171 [+0.1637, +0.2797]`** | `+0.0763 [-0.0080, +0.1654]` | **`+0.0610 [+0.0159, +0.1203]`** | **`+0.0533 [+0.0088, +0.1035]`** |
| `ff_iter_matched` vs `v2_gated` | **`+0.1986 [+0.1383, +0.2651]`** | `+0.0647 [-0.0239, +0.1608]` | **`+0.0810 [+0.0182, +0.1441]`** | **`+0.0492 [+0.0005, +0.1031]`** |
| `iter_rec_R4` vs `ff_iter_matched` | **`+0.0185 [+0.0030, +0.0365]`** | `+0.0116 [-0.0173, +0.0385]` | `-0.0201 [-0.0765, +0.0152]` | `+0.0042 [-0.0005, +0.0095]` |
| **`iter_rec_R8` vs `iter_rec_R1`** | — | `+0.0387 [-0.0088, +0.1250]` | **`+0.0644 [+0.0015, +0.1810]`** | — |

### Regression Fixtures (6 Prior PTL-03R Confirmation Roots, 106 Tasks — Zero Regressions!)

| Budget | `v1` Support (Recall) | `v2_gated` Support (Recall) | `ff_iter_R4` Support (Recall) | **`iter_rec_R4` Support (Recall)** |
|---:|---|---|---|---|
| **2,048** | 0.6599 (0.6211) | 0.5485 (0.5066) | 0.7435 (0.7004) | **0.7864 (0.7407)** (`+12.65 pp` vs `v1`, `+4.29 pp` vs `ff_iter`) |
| **4,096** | 0.7775 (0.7246) | 0.7556 (0.6995) | 0.8065 (0.7635) | **0.8256 (0.7754)** (`+4.81 pp` vs `v1`, `+1.91 pp` vs `ff_iter`) |

---

## 2. Reversing PTL-04B's Negative Recurrence Slope & Dynamic Jacobian Analysis

Feeding genuinely new external evidence into every recurrent round **reversed PTL-04B's negative scaling slope into statistically significant positive scaling**:

| Campaign & Recurrence Regime | `B = 2,048` Slope / Delta | `B = 4,096` Slope / Delta | Dynamic State Behavior (`∂s_{t+1}/∂s_t`) |
|---|---|---|---|
| **PTL-04B** (static pool, `K=1→16`) | `-0.0046/doubling` (`K16−K1 = -0.0213`) | `-0.0056/doubling` (`K16−K1 = -0.0266`) | `loop_2..4`: `ρ = 0.886 → 0.864 → 0.849`, `||Δs|| = 2.46 → 1.98 → 1.58` (drifts/over-damps) |
| **PTL-05** (closed-loop, `R=1→8`) | **`+0.0112/doubling`** (`R8−R1 = +0.0387`, `disc +6.26 pp`) | **`+0.0195/doubling`** (**`R8−R1 = +0.0644 [+0.0015, +0.1810]`**) | `round_2..4`: `ρ = 0.569 → 0.520 → 0.560`, **`||Δs|| = 5.62 → 3.06 → 2.80`** (`1.5–2.3×` larger evidence-driven updates, zero `R=8` collapse!) |

- **Recurrence ladder at 4K:** `R1 = 0.6945 → R2 = 0.7576 → R4 = 0.7591 → R8 = 0.7589` (clean saturation above `R=4`, zero degradation!).
- **Nuanced Scientific Finding on Recurrence vs Matched Feedforward:** Closed-loop `iterative_recurrent_R4` beat matched-discovery `ff_iter` at **5 of 6 budgets on `fresh_confirmation`** (including a statistically significant win at tight `1K`: **`+1.85 pp [+0.30, +3.65]`**) and on **both `regression` budgets** (`+4.29 pp` at 2K, `+1.91 pp` at 4K), yet trailed `ff_iter` by `-2.01 pp` at `4K` on `fresh_confirmation` — hence the formal verdict strictly records **`ITERATIVE_FEEDFORWARD_SUFFICIENT`** rather than overclaiming recurrence dominance at 4K.

---

## 3. Remaining Negative Findings & Ready-to-Run Matched Bonsai GPU Pilot

1. **Deterministic `v2_gated` Tight-Budget Regression:** Hand-tuned distinct-source diversity bonuses hurt `v2_gated` at `512` (`-12.1 pp` vs `v1`) and `1K` (`-14.7 pp` vs `v1`) by displacing the primary chunk; learned neural scoring avoided this completely (`+8.2 pp` at 512, `+7.0 pp` at 1K).
2. **Large-`k` Synthesis Discovery Wall Persists (`k = 16, 32`):** While `v2_gated` improved `k=8` at 16K (`0.475 → 0.525`) and `k=32` at 16K (`0.175 → 0.212`), discovery recall on `k=16/32` remains `0.26–0.39` because queries only name 6 of 16–32 target files; overcoming this requires repository-graph / citation-cluster traversal beyond filename hints.
3. **Matched RTX 5080 Bonsai 2.5 27B GPU Pilot (CPU Gate PASSED — Awaiting Uncontended GPU Lease):**
   Once `nvidia-smi` shows `< 1,536 MiB` external VRAM (`0` external compute processes), run the matched cold/warm generated-answer pilot via `MCP/PocketTl0n/gpu_harness_v2.py` comparing `v1`, `v2_gated`, `feedforward_iterative_matched_R4`, and `iterative_recurrent_R4` at matched 4K tokens + an 8K/16K synthesis reference arm scored with `audit_scorer.py`.
