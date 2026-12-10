# PTL-04B — Recurrent Research Memory, Compression Scaling, and Mechanistic Interpretation

> [!IMPORTANT]
> **Metric scope:** All primary benchmark figures below are **CPU evidence-support and retrieval metrics**, NOT generated-answer accuracy. Because the frozen CPU confirmation gate failed (`DETERMINISTIC_SELECTOR_WINS`) and the local RTX 5080 was actively contended (`9,569 / 16,303 MiB`), **zero GPU inference was launched**, and `fixed_budget_replacement` remains PocketTl0n's production default.

## Executive Verdict

- **Formal Verdict:** `DETERMINISTIC_SELECTOR_WINS`
- **Production Default Policy:** `fixed_budget_replacement` (preserved; `adopt_learned_as_default = false`)
- **GPU Qualification Gate:** **BLOCKED** (`cpu_confirmation_gate_passed = false` AND live RTX 5080 contended at `9,569 / 16,303 MiB`, `72.0 °C`; fail-closed lease enforced, zero GPU compute spent)
- **Baseline Commit:** `8faba29d6321878734ecd92b6149f57abc4d3ec5` (`MoralityLabAI/HybridTRMLDT`, branch `research/pockettl0n-02-neon`, Draft PR #67)
- **Cross-Repo Research Integrations:**
  - `MoralityLabAI/BPD` (`research/ptl04b-selector-mechinterp-20261210`): `f36f3fc0b6c40a4306d61eb29bf65aa7d5770237`
  - `MoralityLabAI/DataGoblin` (`research/ptl04b-research-memory-skill-20261210`): `492b36cf5b613e3ab0cfbb8167f61659ac08f25c`
  - External Checkpoint Registry (Hugging Face, zero weights in Git): `https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/fe4989fb609a644f1460477395157e83370bdd49`
- **Measured CPU Campaign Compute:** `1,329.0 s` end-to-end (`127.3 s` neural training across 4 controller architectures; `378.1 s` delta CPU dense indexing for 3,835 new blobs; `98.9 s` 33-repo corpus build)

---

## 1. Frozen 4-Way Custody & Research Program Synthesis Gym

To eliminate split leakage and evaluate generalization to truly unseen repositories, PTL-04B builds a separately versioned gym (`pockettl0n.ptl04b_synthesis_gym.v1`, commitment hash `ad76063406c16769829638fa3c8ba727624c9ee765924e544e712e72c51de6b7` on the 33-repo, `10,697,328` unique Bonsai-token corpus snapshot `2c55013fa751bf04ada1f8dd5eeb9c5e3005d52ef58ceaf56545af49bfdb4610`) with **strict 4-way root custody** frozen before any model training:

| Split | Roots | Total Tasks | Synthesis Tasks (`k ∈ {2,4,8,16,32}`) | Role |
|---|---:|---:|---:|---|
| `dev` | 7 | 119 | 34 | Counterfactual training & BPD probe training ONLY |
| `val` | 3 | 57 | 15 | Checkpoint / seed selection ONLY |
| `regression` | 6 | 106 | 30 | Previously exposed PTL-03R confirmation roots (regression fixtures) |
| `fresh_confirmation` | 6 | 94 | 26 (`k=2:6, 4:5, 8:5, 16:5, 32:5`) | Never-seen-before repositories frozen before training |

- **Fresh Confirmation Roots (6 independent clusters):** `BitVMArena`, `BlightedGalaxy`, `ComplicencyBench`, `DexyNPURunners`, `GarbledSnarkVerifier+ZkRustoNoBitcoino`, `MandrelOSS`.
- **Automated Leakage Audit:** `passed = true` (`0` root overlaps, `0` repo overlaps, `0` gold blob `content_sha256` overlaps across all 6 split pairs; `Spiral-collab-proving` shared exact boilerplate blobs with `EvalMath` and was automatically union-clustered into `dev`, preserving zero leakage).
- **Observable-Only Router Isolation:** All controllers observe strictly `[query_vec (20d), gap_vec (14d), cand_vecs (M × 24d)]`; oracle IDs, family labels, and answerability flags are structurally excluded and unit-tested.

---

## 2. Research-Memory Compression Frontier & Matched Controls (Fresh Confirmation)

All 4 CPU-trainable neural controllers lie in the `100K–5M` parameter band and were trained strictly on `dev` counterfactual trajectories (`epochs = 35`), with parameter-matched controls within `±3.0%` of the recurrent model and compute-matched feedforward matching `K=4` recurrence FLOPs identically:

| Controller Architecture | Parameters | FLOPs (`K=4, M=32`) | Best `val` Loss | Train Time (CPU) |
|---|---:|---:|---:|---:|
| `recurrent_trm_selector` (shared-weight 6-slot loop) | 247,688 | 10,703,872 | 3.2460 | 26.91 s |
| `feedforward_param_matched` (`K=1`) | 240,248 (`-3.0%`) | 6,410,240 | 3.4081 | 13.26 s |
| `gru_param_matched` (`d_hid=180`) | 244,096 (`-1.45%`) | 9,457,024 | 3.3447 | 47.79 s |
| `feedforward_compute_matched` (4 unshared blocks) | 564,107 | 10,703,872 (`exact`) | 3.1883 | 39.37 s |

### Fresh Confirmation Root-Grouped Claim-Level Evidence Support (`512 → 16,384` Tokens)

| Budget | Fixed Repl. (`det`) | PocketGoblin (`mcp03`) | Feedforward (PM) | Feedforward (CM) | GRU (`K=4`) | Rec `K=1` | Rec `K=4` | Rec `K=16` | CC-Oracle Recall | UR-Oracle Recall | Discovery Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **512** | 0.3387 | 0.1317 | 0.3140 | **0.3649** | 0.2811 | 0.3034 | 0.3241 | 0.3220 | 0.7567 | 0.7679 | 0.0112 |
| **1,024** | 0.4741 | 0.2124 | 0.4439 | **0.4784** | 0.4504 | 0.4226 | 0.4352 | 0.4142 | 0.7644 | 0.7876 | 0.0232 |
| **2,048** | 0.5549 | 0.3264 | 0.6093 | **0.6249** | 0.5967 | 0.5886 | 0.5891 | 0.5673 | 0.8055 | 0.8564 | 0.0509 |
| **4,096** | 0.6324 | 0.4726 | **0.7509** | 0.7384 | 0.7188 | 0.7325 | 0.7332 | 0.7059 | 0.8406 | 0.9185 | 0.0779 |
| **8,192** | 0.6858 | 0.5688 | 0.7721 | 0.7758 | 0.7755 | **0.7784** | 0.7762 | 0.7694 | 0.8466 | 0.9635 | 0.1169 |
| **16,384** | 0.7687 | 0.7363 | **0.7910** | 0.7897 | 0.7894 | 0.7896 | 0.7895 | 0.7847 | 0.8473 | 0.9898 | 0.1426 |

### Paired Root-Level Bootstrap 95% CIs (`B = 2,000`, Fresh Confirmation)

| Comparison | Budget 1,024 | Budget 2,048 (Primary Gate) | Budget 4,096 |
|---|---|---|---|
| `recurrent_k4` vs `fixed_budget_replacement` | `-0.0389 [-0.0657, -0.0082]` | `+0.0342 [-0.0952, +0.1667]` | **`+0.1008 [+0.0164, +0.1823]`** |
| `feedforward_pm` vs `fixed_budget_replacement` | `-0.0302 [-0.0878, +0.0483]` | `+0.0545 [-0.0875, +0.1935]` | **`+0.1185 [+0.0450, +0.1905]`** |
| `recurrent_k4` vs `feedforward_param_matched` | `-0.0087 [-0.0613, +0.0329]` | `-0.0203 [-0.0443, +0.0023]` | `-0.0176 [-0.0387, +0.0018]` |
| `recurrent_k4` vs `feedforward_compute_matched` | **`-0.0432 [-0.0747, -0.0107]`** | **`-0.0358 [-0.0729, -0.0041]`** | `-0.0051 [-0.0191, +0.0043]` |
| `recurrent_k4` vs `gru_k4` | `-0.0153 [-0.0719, +0.0485]` | `-0.0076 [-0.0417, +0.0285]` | `+0.0144 [-0.0184, +0.0473]` |
| `recurrent_k16` vs `recurrent_k1` | `-0.0084 [-0.0741, +0.0546]` | `-0.0213 [-0.0703, +0.0134]` | `-0.0266 [-0.0734, +0.0158]` |

### Key Finding: Recurrence Does NOT Substitute for Context Tokens (Yet Packing Efficiency Improves at 4K)

1. **No recurrence advantage over feedforward:** Single-pass `feedforward_param_matched` (`K=1`, `6.41M` FLOPs) outperformed `recurrent_trm_k4` (`K=4`, `10.70M` FLOPs) at `2K` (`+2.03 pp`), `4K` (`+1.76 pp`), and on `regression` fixtures (`0.7445` vs `0.6816` at `2K`; `0.8087` vs `0.7972` at `4K`). Compute-matched 4-layer unshared feedforward beat `recurrent_trm_k4` significantly at `1K` (`+4.32 pp`) and `2K` (`+3.58 pp`).
2. **Negative recurrence scaling past `K_train=4`:** Increasing `K` from `1 → 2 → 4 → 8 → 16` yielded negative log-linear slopes (`-0.0046/doubling` at `2K`, `R² = 0.593`; `-0.0056/doubling` at `4K`, `R² = 0.572`), with `K=16` degrading `-2.13 pp` to `-2.66 pp` below `K=1`.
3. **Genuine packing-efficiency signal at 4K (and why `fixed_budget_replacement` lagged there):** Despite having a **12.0 pp lower** candidate discovery ceiling (`0.7582` single-shot conditional pool vs `0.8779` multi-pass search in `fixed_budget_replacement`), `feedforward_param_matched` cut irrelevant evidence density at 4K from `0.5044 → 0.3181` (`-18.63 pp`), lifting 4K claim support by `+11.85 pp` (`[+4.50 pp, +19.05 pp]`). At the primary `2K` compression gate, however, the cross-root bootstrap CI crossed zero (`[-0.0952, +0.1667]`), and at `512–1K` `fixed_budget_replacement` matched or beat both neural selectors — yielding `DETERMINISTIC_SELECTOR_WINS`.

---

## 3. External Corpus-Size Scaling (`1M → 100M` Genuine Bonsai Tokens) & Synthesis-`k` Breakdown

Nested monotone superset databases were built from authorized local repositories (all sharing identical frozen gold chunk IDs; controlled ceteris-paribus uncached `BM25 + char_ngram + graph` stack across all 4 scales). Total authorized local unique Bonsai token ceiling is **`~192.77M`** (`< 300M`; no synthetic padding was added).

| Scale | Unique Bonsai Tokens | Chunks | Uncached Search Mean / p95 (ms) | 2K Det / Rec `K=4` | 4K Det / Rec `K=1` / `K=4` / `K=16` | 4K CC-Oracle |
|---|---:|---:|---:|---:|---:|---:|
| **1M** | 1,500,221 | 2,425 | 191.0 / 233.1 | 0.7500 / 0.7500 | 0.7500 / 0.7500 / 0.7500 / 0.7500 | 1.0000 |
| **10M** | 10,697,328 | 22,106 | 295.8 / 371.6 | 0.6421 / 0.6875 | 0.6875 / 0.6875 / 0.6875 / 0.6875 | 1.0000 |
| **30M** | 30,500,053 | 44,818 | 521.2 / 664.3 | 0.6421 / 0.6648 | 0.6875 / 0.6875 / 0.6875 / 0.6875 | 1.0000 |
| **100M** | 101,002,123 | 117,047 | 1,699.8 / 2,183.1 | 0.6421 / 0.6875 | 0.6875 / 0.6875 / 0.6875 / 0.6875 | 1.0000 |

- **Empirical Scaling Fits & Breakdown Regimes:**
  - *Support vs Working Budget:* Deterministic `fixed_budget_replacement` obeys `support = -0.3648 + 0.0818 * log2(B)` cleanly (`R² = 0.9795`, max residual `0.0326`). Recurrent `K=4` obeys `support = -0.5402 + 0.0998 * log2(B)` (`R² = 0.9291`) with an explicit breakdown/saturation regime above `8,192` tokens (`cc_oracle` ceiling at `0.8473`).
  - *Support vs Corpus Scale:* Drops `-6.25 pp` from `1M → 10M` and saturates completely flat (`0.6875`) from `10M → 100M` (breakdown flag `saturation_above_30.5M`).
  - *Search Latency vs Corpus Scale:* Breaks down super-logarithmically at `100M` (`residual = +404.7 ms`, `1.70 s` mean / `2.18 s` p95) due to FTS5 posting-list growth across `117,047` chunks.

### Multi-Artifact Synthesis Thresholds (`k ∈ {2, 4, 8, 16, 32}`, Fresh Confirmation)

| Units `k` | `B=2K` (Det / Rec4 / CC / UR) | `B=4K` (Det / Rec4 / CC / UR) | `B=8K` (Det / Rec4 / CC / UR) | `B=16K` (Det / Rec4 / CC / UR) | Min Context for 100% UR-Oracle Complete |
|---:|---|---|---|---|---|
| `k = 2` | 0.33 / 0.50 / 0.67 / 0.83 | 0.33 / 0.67 / 0.75 / **1.00** | 0.42 / 0.75 / 0.75 / 1.00 | 0.67 / 0.75 / 0.75 / 1.00 | **4K** |
| `k = 4` | 0.20 / 0.35 / 0.50 / 0.65 | 0.40 / 0.50 / 0.80 / 0.95 | 0.50 / 0.75 / 0.80 / **1.00** | 0.50 / 0.80 / 0.80 / 1.00 | **8K** |
| `k = 8` | 0.28 / 0.20 / 0.33 / 0.48 | 0.25 / 0.28 / 0.43 / 0.73 | 0.38 / 0.33 / 0.45 / **1.00** | 0.48 / 0.38 / 0.45 / 1.00 | **8K** (55 pp discovery gap!) |
| `k = 16` | 0.08 / 0.06 / 0.19 / 0.31 | 0.13 / 0.11 / 0.25 / 0.51 | 0.21 / 0.19 / 0.28 / 0.79 | 0.28 / 0.21 / 0.28 / **1.00** | **16K** (72.5 pp discovery gap!) |
| `k = 32` | 0.06 / 0.04 / 0.13 / 0.21 | 0.09 / 0.06 / 0.19 / 0.36 | 0.13 / 0.08 / 0.24 / 0.56 | 0.18 / 0.11 / 0.26 / 0.82 | **≥ 32K** (56.2 pp discovery gap at 16K!) |

Larger Bonsai working contexts become strictly necessary at `k ≥ 8` (`≥ 8K`), `k = 16` (`≥ 16K`), and `k = 32` (`≥ 32K`), AND single-shot candidate pools (`M = 32`) collapse on `k ≥ 8` — proving **iterative multi-query discovery** must precede neural selection.

---

## 4. BPD Mechanistic Interpretation & Dose-Matched Causal Interventions

Following `BPD/AGENTS.md`, observational probes (`dev`-trained ridge classifiers evaluated on fresh confirmation), native model-causal interventions (5 families paired with matched-L2 shams and root-grouped bootstrap CIs), and linear-algebraic spectral/Jacobian witnesses are reported strictly separately. Zero sealed BPD cohorts were touched.

| Concept | Target Slot | Heldout Probe AUROC | Patch − Shuffled (Δ Act Rec, 95% CI) | Rank-1 − Sham (Δ Act Rec) | Ablation − Sham (Δ TV) | State Swap (TV) | Causal Control |
|---|---|---:|---|---:|---:|---:|---|
| `evidence_requirement` | `h_req` | 1.0000 | **`+0.2176 [+0.1932, +0.2478]`** | `+0.0514` | `+0.0001` | 0.0076 | **VERIFIED** |
| `satisfied_requirement` | `h_mem` | 1.0000 | **`+0.0510 [+0.0263, +0.0739]`** | `+0.1094` | `-0.0005` | 0.0050 | **VERIFIED** |
| `unresolved_contradiction` | `h_req` | 1.0000 | **`+0.0969 [+0.0721, +0.1326]`** | `+0.0235` | `-0.0002` | 0.0066 | **VERIFIED** |
| `redundancy` | `h_mem` | 1.0000 | `-0.0224 [-0.0591, +0.0144]` | `-0.3159` | `+0.0002` | 0.0049 | **NULL / EPIPHENOMENAL** |
| `budget_pressure` | `h_budget` | 1.0000 | **`+0.0956 [+0.0633, +0.1475]`** | `+0.0271` | `+0.0002` | 0.0102 | **VERIFIED** |
| `readiness_to_stop` | `h_conf` | 1.0000 | **`+0.2600 [+0.0170, +0.6916]`** | `+0.2735` | `+0.0008` | 0.0055 | **VERIFIED** |

- **Probe-vs-Causal Dissociation:** Every concept achieves `AUROC = 1.00` linearly on heldout roots, yet **`redundancy` fails causal control completely** (`-0.0224`, rank-1 `-0.3159`), demonstrating why linear probe accuracy cannot substitute for dose-matched causal intervention. Rank-1 ablation effects are near zero (`~0.0002`), consistent with high effective rank in the shared loop weights (`60.98 / 64` in `slot_ffn.0`).
- **Training Weight Change vs Inference Activation Dynamics & Exact Recurrent Jacobians:**
  - Training moved shared loop weights by `16.0%–26.9%` relative Frobenius norm (`slot_ffn.0`: `Δ_F = 1.287`, `Δ_σ = +0.825`; `slot_ffn.2`: `Δ_F = 1.244`; `slot_gate`: `Δ_F = 1.149`).
  - During inference, exact autograd Jacobians `∂s_{t+1}/∂s_t` reveal **front-loaded computation followed by rapid contraction**:
    - `loop_1`: `ρ = 2.4041`, `σ_max = 2.7637`, `||Δs|| = 11.735` (expansive encoding pass)
    - `loop_2`: `ρ = 0.8856`, `σ_max = 0.9665`, `||Δs|| = 2.462` (contractive)
    - `loop_3`: `ρ = 0.8638`, `σ_max = 0.9370`, `||Δs|| = 1.984` (contractive)
    - `loop_4`: `ρ = 0.8491`, `σ_max = 0.9180`, `||Δs|| = 1.578` (strongly contractive)
  - This directly explains why `K=1` already captures nearly all scoring capacity and `K=16` over-damps past `K_train=4`.

---

## 5. Identifier-Aware Retrieval (Section 6) & Persistent-State Memory (Section 5)

### Identifier-Aware Conditional Fusion (`Recall@12` & Hard-Negative Stress Benchmark)

| Method | Fresh Confirmation `Recall@12` | Regression `Recall@12` | Mean Latency (ms) | Hard-Neg Hit@1 (`n=6`) | Hard-Neg MRR |
|---|---:|---:|---:|---:|---:|
| `dense` (`BAAI/bge-small-en-v1.5`) | 0.3290 | 0.2788 | 27.3 | 0.6667 | 0.8056 |
| `graph` (unweighted hybrid + edges) | 0.5407 | 0.6300 | 99.6 | — | — |
| `bm25` (FTS5) | 0.6805 | 0.7011 | 51.9 | 0.8333 | 0.9167 |
| `conditional_deterministic` | 0.7546 | 0.7454 | 192.2 | 0.8333 | 0.9167 |
| `conditional_learned` (`dev`-trained gate) | **0.7616** (`+8.11 pp` vs BM25) | 0.7457 | 139.5 | — | — |
| `char_ngram` (boundary + FTS5/indexed) | **0.7795** (`+9.90 pp` vs BM25) | **0.7803** | 177.4 | 0.8333 | 0.9167 |

### Persistent-State 6-Transition Multi-Turn Memory (Fresh Confirmation, `B = 2,048`)

Sequences exercise all 6 transitions: follow-up theorem → revised result → contradictory paper → cross-repo shift → return to earlier problem → explicit session reset.

| Memory Mode | Mean Turn Recall | Return/Followup Retention | Stale Contamination (Repo Shift) | Reset Correctness | Cumulative Tokens |
|---|---:|---:|---:|---:|---:|
| `recurrent_state_persistence` | **0.4857** | 0.0000 | **0.0000** | **1.0000** | 13,619.6 |
| `structured_external_session` | 0.3429 | **0.1000** | **0.4267** (severe!) | 1.0000 | 13,650.0 |
| `complete_reconstruction` | 0.4286 | 0.0000 | 0.0000 | 1.0000 | 13,512.8 |

Carrying explicit pinned chunks across a repository shift (`structured_external_session`) caused `42.67%` stale-repo contamination and dropped mean turn recall by `-14.28 pp` relative to gated recurrent state (`0.4857`, `0.0%` contamination, `100%` exact reset invariance).

---

## 6. Strongest Negative Results & Recommended Continuation

1. **Strongest Negative Result #1 (Recurrence vs Feedforward):** Shared-weight recurrence (`K=1..16`) did **not** beat a parameter-matched `K=1` feedforward selector or compute-matched unshared 4-layer network on static candidate pools, and degraded monotonically past `K_train=4` (`-2.66 pp` at `K=16`) due to rapid Jacobian contraction (`ρ < 0.89` from loop 2 onward).
2. **Strongest Negative Result #2 (Multi-Artifact Discovery Wall):** On `k ∈ {8, 16, 32}` program synthesis tasks, single-shot retrieval misses `55%–74%` of required gold artifacts regardless of selector architecture.
3. **Strongest Negative Result #3 (Probe-vs-Causal Failure on `redundancy`):** `1.0000` heldout probe AUROC coexisted with `-0.0224` patch effect and `-0.3159` rank-1 effect.
4. **Strongest Positive Signal to Carry Forward:** Integrating Section 6's `char_ngram + conditional_learned` retrieval gate (`+8.1` to `+9.9 pp` Recall@12) into multi-pass `fixed_budget_replacement`, paired with a **learned iterative query-reformulation / multi-round candidate-discovery loop** (so each recurrence loop actually fetches *new* evidence rather than re-scoring a static candidate list!), is the highest-leverage next CPU experiment (`PTL-05`) before revisiting a matched RTX 5080 Bonsai pilot.

---

## 7. Reproduction Commands

```powershell
# 1. Pure-stdlib + PyTorch unit tests (43 tests; 41 pass + 2 skip with torch=None, numpy=None)
python -m pytest -q MCP/PocketTl0n

# 2. Rust GDK unit tests (17 tests)
cd MCP/goose_gdk_app && cargo test

# 3. Full PTL-04B CPU campaign (requires local private 10M + 100M DBs outside Git)
python -m MCP.PocketTl0n.run_ptl04b_campaign `
  --db-10m <CACHE>/ptl_04b_10m.db `
  --dense-10m <CACHE>/dense_04b_10m `
  --extra-100m-db <CACHE>/ptl_100m.db `
  --cache-dir <CACHE> `
  --out-dir MCP/PocketTl0n/results/ptl04b `
  --private-out-dir <CACHE>/ptl04b_private `
  --tokenizer-cache <CACHE>/bonsai25_tokenizer.json `
  --seed 20261210 --epochs 35 --n-boot 2000

# 4. Launch localhost dashboard with PTL-04B Recurrent & MechInterp tab
python -m MCP.PocketTl0n.dashboard <CACHE>/ptl_04b_10m.db --results-dir MCP/PocketTl0n/results
```
