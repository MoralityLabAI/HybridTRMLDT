# PTL-05 — Dual-Loop Research Memory and Active Evidence Discovery

> **Metric scope notice:** Every evidence-support number in this report measures **CPU visible-span evidence support** on frozen corpus snapshots — **NOT** generated-answer accuracy. No Bonsai GPU inference was launched because both the CPU confirmation gate (`bounded_gpu_pilot_justified = false`) and the uncontended RTX 5080 lease gate (`external_compute_processes = 3`, `vram_used_mib = 2094 / 16303`) failed. Production default remains `fixed_budget_replacement`.

## Executive Verdict

| Axis | Formal Verdict / Outcome | Evidence Basis (`n = 16` Unseen Fresh Roots, `176` Tasks) |
|---|---|---|
| **Outer Discovery** | **`DISCOVERY_LIMITED`** | Unit-level multi-round vs single-pass (`H1`): `+0.25 pp` (`[-1.79, +2.22]`, 9W/4L/3T); recurrent vs stateless outer (`H4`, `k>=2`): `0.00 pp` (0W/0L/16T); **chunk-level** multi-round vs single-pass (`2_mp_fix` vs `1_sp_fix` at 2K): **`+25.12 pp` (`[+19.41, +31.36]`, 16W/0L)**; oracle discovery gap at 2K: **`+29.48 pp`** (`0.7484` vs `0.4536`). |
| **Inner Selection** | **`DISCOVERY_LIMITED`** | Learned 1K GRU (`0.3545`) vs fixed 1K replacement (`0.4740`): **`-11.95 pp` (`[-18.10, -4.85]`, 3W/13L)** (`H2` failed). Parameter-matched 148K MLP (`0.4230`) significantly beat 148K GRU (`0.3545`) by **`+6.85 pp`** (`13W/1L/2T` at 1K) and **`+5.27 pp`** (`12W/2L/2T` at 2K). |
| **2K vs 4K Non-Inferiority (`H3`)** | **FAILED (`-24.58 pp`)** | 2K GRU (`0.4536`) vs 4K fixed (`0.6994`): `[-32.21, -17.48]` (`0W/16L`, well below `-5.0 pp` margin). |
| **Dual-Loop Synergy** | **NONE (`-24.88 pp` interaction)** | Multi-round discovery expands the candidate pool with distractors that zero-shot fine-grained unit rankers fail to filter without in-domain retraining. |
| **Bounded RTX 5080 GPU Pilot** | **`NOT JUSTIFIED` & `CONTENDED`** | `bounded_gpu_pilot_justified = false`; RTX 5080 also contended (`ext_procs = 3`). Zero GPU inference launched. |
| **Production Default Policy** | **`fixed_budget_replacement`** | Dominates every learned zero-shot unit policy from `1K` through `100K` on 16 unseen domains; only beaten at `512` tokens (`0.2662` vs `0.2484`). |

---

## 1. Reconciliation of PTL-04A, PTL-04B, and Corpus Token Estimates

Receipt: [ptl04_reconciliation.json](results/ptl05_dual_loop/ptl04_reconciliation.json), [corpus_and_exact_id_audit.json](results/ptl05_dual_loop/corpus_and_exact_id_audit.json).

1. **Shared Confirmation Roots Retired:** PTL-04A, PTL-04B, and prior PTL-05 all evaluated on the exact same frozen 6-root confirmation gym (`e0099927c14e865047640a5b75262c36e887871a7cea583ed9933b8d9a37255a`: `BitVMArena`, `BlightedGalaxy`, `ComplicencyBench`, `DexyNPURunners`, `GarbledSnarkVerifier+ZkRustoNoBitcoino`, `MandrelOSS`), with identical `fixed_budget_replacement` anchor parity (`1K=0.4741`, `2K=0.5549`, `4K=0.6324`). All six exposed roots are now retired to regression fixtures only.
2. **Why PTL-04A and PTL-04B Diverged:**
   - **Discovery pool mismatch (`-14.46 pp`):** Fixed multi-round discovery recovered `0.8839` gold recall vs PTL-04A single-pass `0.7393`.
   - **Granularity & feature mismatch:** PTL-04B/prior PTL-05 scored whole chunks (16-d features, `FF 4K = 0.7509 / 0.7792`), whereas PTL-04A scored 6-type fine-grained units (24-d features, `GRU 1K = 0.5617` vs `0.4741` fixed, `+8.76 pp`) with strict visible-span verification.
   - **Recurrence conditioning:** PTL-04B's TRM iterated over a static chunk tensor without conditioning on selected-packet state (causing drift), whereas PTL-04A's `GRUUnitPolicySelector` attended over candidate embeddings conditioned on `h_sel`.
3. **Exact Deduplicated Corpus Token Reconciliation (`182.07M` vs `192.77M`):**

| Snapshot / Union | Repositories | Unique Blobs | Unique Bonsai Tokens | Notes |
|---|---:|---:|---:|---|
| `ptl_100m.db` (PTL-04A estimate) | 25 | 175,639 | `182,068,384` | Prior large authorized archive |
| `ptl_04b_100m.db` (101M prod index) | 33 | 101,926 | `101,002,123` | Active 101M production corpus (`119,159,526` total tokens, `117,047` chunks, `916.47 MB`) |
| `ptl_04b_10m.db` (10M dev index) | 33 | 20,704 | `10,697,328` | Shares `8,031,628` tokens with `ptl_100m.db` |
| PTL-04B `192.77M` estimate | — | — | `192,765,712` | Naive un-deduplicated sum `182,068,384 + 10,697,328` |
| True deduplicated prior 33-repo union | 33 | 179,537 | `184,734,084` | Exact content-SHA-256 union |
| **`ptl_05_fresh16.db` (NEW unseen roots)** | **16** | **7,167** | **`6,303,390`** | **Verified `0` blob overlap** with all 33 prior repos (`c577300f9d05...`) |
| **True deduplicated 49-repo authorized ceiling** | **49** | **186,704** | **`191,037,474`** | Exact SHA-256 deduplicated unique Bonsai tokens |

---

## 2. Production Exact-Identifier Sidecars & 101M Cold vs Warm Profile

Implemented non-destructive O(log N) SQLite sidecars (`exact_id_index.py`) covering all six required identifier classes without rebuilding existing FTS5/corpus DBs:

| Index | Total Entries | `commit_hash` | `experiment_id` | `lean_theorem` | `model_checkpoint` | `receipt_key` | `repo_path` | Sidecar Size |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `10M_dev` | 194,068 | 56,493 | 82 | 2,746 | 1,686 | 62,342 | 70,719 | 82.02 MB |
| `fresh16` | 49,392 | 17,200 | 10 | 54 | 775 | 8,315 | 23,038 | 19.98 MB |
| **`101M_prod`** | **1,539,361** | **414,304** | **2,159** | **6,121** | **10,237** | **736,516** | **370,024** | **643.77 MB** |

**101M Production Retrieval Profile (`n = 16` identifier-rich queries, snapshot `500c5b584981...`):**

| Channel | Cold Latency (ms) | Warm Latency (ms) | Recall | Speedup vs BM25 |
|---|---:|---:|---:|---:|
| FTS5 BM25 (`@16`) | `1,486.91` | `1,322.25` | `0.8750` | `1.0×` |
| **Exact-ID Sidecar (`@16`)** | **`14.42`** | **`5.78`** | `0.8125` | **`103.1×` cold / `228.8×` warm** |
| **Unified Gated Dual-Loop (`@24`)** | `4,032.37` | `1,006.31` | **`0.9375` (`+6.25 pp`)** | `4.01×` cold→warm cache gain |

---

## 3. Dual-Loop Architecture & Dev-Only Trained Controllers

Implemented in [dual_loop.py](dual_loop.py) with independently replaceable outer active discovery (`single_pass`, `multi_pass_deterministic`, `learned_stateless_multipass`, `learned_recurrent_multipass`, `oracle_discovery`) and inner selection (`fixed_replacement`, `mlp_unit_selector`, `gru_unit_selector`, `oracle_selection`), coupled via a typed `EvidenceRequest` channel.

All learned models were trained **strictly on 10M dev/val roots** (`0` overlap with the 16 fresh confirmation roots). Checkpoints are hosted externally on Hugging Face (`weights_committed_to_git = false`):
- **PTL-05 dual-loop checkpoints:** `https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/a0abf53cad181aa45db1bf40c51f7000d5769c5b/ptl05_dual_loop`
  - `mlp_unit_selector_matched_148k.pt`: `144,301` params, `582,429` B, SHA-256 `42e6d2266412d3089332e7c384ce6cc51b0e6673a825a8a9b22cfc0418f92525` (`best_val_loss=2.9944`, `47.06s`)
  - `stateless_discovery_mlp_148k.pt`: `147,575` params, `289,984` FLOPs/step, `595,705` B, SHA-256 `22ef279341c1862b80a0336bae0e2ada7efd0fa67ac2f105043149f9af6f6c09` (`dev_acc=0.8993`, `val_acc=0.8088`, `157.81s`)
  - `recurrent_discovery_gru_148k.pt`: `245,862` params, `488,064` FLOPs/step, `988,857` B, SHA-256 `f4da304d79f965f984171ea1361a1d62d27156df17f16ec38135c56b9032c9a8` (`dev_acc=0.8849`, `val_acc=0.8088`, `369.09s`)
- **Reused PTL-04A inner checkpoints:** `https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/a6568ace6cc129018c283a2b461517c17cd7fc8e/ptl04a` (`MLPUnitSelector` 63.6K, `GRUUnitPolicySelector` 148.4K).

---

## 4. Fresh 16-Root Confirmation Campaign & 9-Configuration Factorial Matrix

Receipt: [factorial_comparison_fresh16.json](results/ptl05_dual_loop/factorial_comparison_fresh16.json), [ptl05_dual_loop_summary.json](results/ptl05_dual_loop/ptl05_dual_loop_summary.json).

- **Fresh Unseen Cohort (`a7a2a509bcda33ff...`):** `16` completely unseen repositories (`Bisq-Agent-Network`, `CoupBench`, `CryptoSwarmArena`, `P2P-Settlement-Arena`, `adapter-bits`, `airsign`, `alpen-bridge-lab`, `arke`, `bitcoin-defi-bench`, `blossom-storage-bonds`, `btc-header-fold`, `cryptanalytic-discovery-lab`, `inner-war`, `loop-capacity`, `p2poolv2`, `pq-conditional-disclosure`), `176` frozen tasks (`k=0: 16`, `k=1: 64`, `k=2: 48`, `k=4: 16`, `k=8: 16`, `k=16: 8`, `k=32: 8`) spanning single-artifact exact, branching discovery, revision conflict, abandoned hypothesis, misleading identifier, multi-artifact synthesis, cross-repo synthesis (`k=16, 32`), and insufficient evidence.
- **Prospective Power Analysis (`sd=0.085`, `alpha=0.05`, `80%` power):** `n=10` roots needed for H2 superiority, `n=20` for H3 `-5 pp` non-inferiority; acquiring `16` fresh roots tightened expected 95% CI half-width by `1.97×` (`0.0892` at `n=6` → `0.0453` at `n=16`).

### 9-Configuration Factorial Comparison (Root-Grouped Claim-Level Visible-Span Support, `n = 16` Roots / `176` Tasks)

| Configuration (Outer Discovery × Inner Selection) | 1K Sup | 2K Sup | 4K Sup | 2K Disc Rec | 2K Rev Fid | 2K Irr Dens | 2K Tok | 2K Calls | 2K Latency (ms) | 2K FLOPs (M) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. Single-pass × Fixed replacement` | 0.2367 | 0.3428 | 0.4806 | 0.7639 | 0.4437 | 0.6679 | 1,906 | 1.00 | 138.4 | 0.00 |
| **`2. Multi-pass det × Fixed replacement`** | **0.4740** | **0.5941** | **0.6994** | 0.8340 | 0.7188 | **0.5232** | 1,925 | 1.00 | 159.7 | 0.00 |
| `3. Multi-pass det × MLP (64K)` | 0.3901 | 0.4501 | 0.5120 | 0.8342 | 0.7708 | 0.8228 | 1,979 | 3.95 | 238.5 | 19.33 |
| `3b. Multi-pass det × MLP matched (144K)` | 0.4230 | 0.5063 | 0.5993 | 0.8342 | 0.8333 | 0.7596 | 1,976 | 3.95 | 243.2 | 44.09 |
| `4. Multi-pass det × GRU (148K)` | 0.3545 | 0.4536 | 0.5649 | 0.8342 | 0.6667 | 0.7835 | 1,979 | 3.95 | 245.9 | 29.00 |
| `5. Learned stateless MLP × MLP matched` | 0.4270 | 0.5080 | 0.6113 | 0.8058 | 0.8542 | 0.7614 | 1,964 | 1.00 | 179.7 | 34.53 |
| `6. Learned recurrent GRU × MLP matched` | 0.4270 | 0.5080 | 0.6113 | 0.8058 | 0.8542 | 0.7614 | 1,964 | 1.00 | 182.9 | 34.73 |
| `7. Learned recurrent GRU × GRU (148K)` | 0.3446 | 0.4511 | 0.5546 | 0.8058 | 0.6667 | 0.7979 | 1,969 | 1.00 | 189.8 | 23.14 |
| `8. Oracle discovery × GRU (148K)` | 0.6219 | 0.7484 | 0.8017 | 1.0000 | 1.0000 | 0.4393 | 1,971 | 1.00 | 199.6 | 20.99 |
| `9. Actual discovery × Oracle selection` | 0.6785 | 0.7240 | 0.7370 | 0.8342 | 0.9792 | 0.0000 | 1,134 | 3.95 | 9.4 | 0.00 |

### Preregistered Hypotheses & Root-Level Paired Bootstrap Uncertainty (`B = 2,000`, `n = 16` Roots)

| Hypothesis / Comparison | Mean A | Mean B | Point Delta | 95% Root Bootstrap CI | Roots W/L/T | Outcome |
|---|---:|---:|---:|---|---|---|
| **`H1` (Unit multi-round vs single-pass, 2K)** | 0.4536 | 0.4511 | `+0.0025` | `[-0.0179, +0.0222]` | `9 / 4 / 3` | **FAIL** |
| `H1-chunk` (Fixed multi-round vs single-pass, 2K) | 0.5941 | 0.3428 | **`+0.2512`** | **`[+0.1941, +0.3136]`** | **`16 / 0 / 0`** | Strong chunk gain |
| **`H2` (Learned 1K GRU vs Fixed 1K)** | 0.3545 | 0.4740 | **`-0.1195`** | **`[-0.1810, -0.0485]`** | `3 / 13 / 0` | **FAIL (sig neg)** |
| `H2-mlp` (Matched 144K MLP vs Fixed 1K) | 0.4230 | 0.4740 | `-0.0510` | `[-0.1030, +0.0099]` | `3 / 13 / 0` | Non-sig neg |
| **`H3` (Learned 2K GRU vs Fixed 4K, `-5pp` NI)** | 0.4536 | 0.6994 | **`-0.2458`** | **`[-0.3221, -0.1748]`** | `0 / 16 / 0` | **FAIL (sig neg)** |
| **`H4` (Recurrent vs Stateless outer, `k>=2`, 2K)** | 0.3206 | 0.3206 | `0.0000` | `[+0.0000, +0.0000]` | `0 / 0 / 16` | **FAIL (exact tie)** |
| `GRU vs Matched MLP (1K)` | 0.3545 | 0.4230 | **`-0.0685`** | **`[-0.0891, -0.0461]`** | `1 / 13 / 2` | **MLP wins** |
| `GRU vs Matched MLP (2K)` | 0.4536 | 0.5063 | **`-0.0527`** | **`[-0.0786, -0.0289]`** | `2 / 12 / 2` | **MLP wins** |

### GRU Sequential Memory vs Ordering Controls (`1K`, `n = 16` Roots / `176` Tasks)

| Control Condition | Claim Support | Delta vs Native | Irrelevant Density | Interpretation |
|---|---:|---:|---:|---|
| `gru_native` | `0.3545` | `0.00 pp` | `0.7010` | Baseline sequential evaluation |
| **`gru_state_reset`** | **`0.3610`** | **`+0.65 pp`** | `0.6996` | **Resetting `h_sel` every step slightly *improved* support!** |
| `gru_repeated_observations` | `0.3545` | `0.00 pp` | `0.7010` | Exact tie |
| **`gru_shuffled_candidates`** | **`0.3366`** | **`-1.79 pp`** | **`0.7935`** | **Shuffling input order degraded support & raised irrelevant density by `+9.25 pp`** |

### Full Working-Context Frontier (`512` to `100K`) & `k = 1..32` Synthesis Scaling

- **Dev round screen (`R = 1, 2, 4, 8, 16`, 2K GRU, `24` dev tasks):** Discovery recall saturated at `R = 4` (`R=1: 0.9643`, `R=2: 0.9643`, `R=4..16: 1.0000`), while support *dropped* from `0.7987` (`R=1,2`) to `0.7488` (`R=4..16`) as irrelevant density grew (`0.6878 → 0.7153`).

| Budget | `n` Tasks | Fixed Replacement | Multi-Pass GRU | Learned Rec GRU | Candidate-Constrained Oracle (`Tok`) | Unrestricted Unit Oracle |
|---:|---:|---:|---:|---:|---:|---:|
| `512` | 176 | 0.2484 | **0.2662** | 0.2646 | 0.5620 (`364`) | 0.5609 |
| `1,024` | 176 | **0.4740** | 0.3545 | 0.3446 | 0.6785 (`717`) | 0.7061 |
| `2,048` | 176 | **0.5941** | 0.4536 | 0.4511 | 0.7240 (`1,134`) | 0.7843 |
| `4,096` | 176 | **0.6994** | 0.5649 | 0.5546 | 0.7370 (`1,499`) | 0.8279 |
| `8,192` | 176 | **0.7689** | 0.6347 | 0.6384 | 0.7640 (`1,795`) | 0.8517 |
| `16,384` | 64 (`k>=4` + strat) | **0.5088** | 0.4367 | 0.4115 | 0.4922 (`3,386`) | 0.8943 |
| `32,768` | 64 (`k>=4` + strat) | **0.6023** | 0.4709 | 0.4302 | 0.4922 (`3,386`) | 0.9022 |
| `65,536` | 64 (`k>=4` + strat) | **0.7005** | 0.4922 | 0.4327 | 0.4922 (`3,386`) | 0.9022 |
| `100,000` | 64 (`k>=4` + strat) | **0.7360** | 0.4922 | 0.4327 | 0.4922 (`3,386`) | 0.9022 |

- **Artifact count scaling (`k = 1..32`, 2K/4K):**
  - `k=1` (`n=64`): `2K fixed 0.8906` vs `GRU 0.6840`; `4K fixed 0.9375` vs `GRU 0.7937`.
  - `k=2` (`n=48`): `2K fixed 0.6583` vs `GRU 0.4708`; `4K fixed 0.8229` vs `GRU 0.6266`.
  - `k=4` (`n=16`): `2K fixed 0.1875` vs `GRU 0.2406`; `4K fixed 0.3844` vs `GRU 0.3602`.
  - `k=8` (`n=16`): `2K fixed 0.2016` vs `GRU 0.1297`; `4K fixed 0.3453` vs `GRU 0.2082`.
  - `k=16` (`n=8`) / `k=32` (`n=8`): `4K` collapses below `5%` (`0.0484 / 0.0422`), requiring `32K–100K` working contexts where fixed replacement climbs to `0.6023 → 0.7360` while 4-round unit discovery hits its `0.4922` candidate ceiling (`UR_or = 0.9022`).

---

## 5. BPD Dual-Loop Mechanistic Interpretation (`n = 32` Pairs Across All 16 Fresh Roots)

Receipt: [bpd_dual_loop_mechinterp.json](results/ptl05_dual_loop/bpd_dual_loop_mechinterp.json). Directions and probes were trained **strictly on 24 dev pairs from the 10M dev corpus** (`0` confirmation leakage) and evaluated on `32` matched complete-vs-missing-artifact pairs across **all 16 unseen fresh roots** at physically matched L2 displacement doses (`mean ||delta_h_disc||_2 = 0.2857`, `mean ||delta_h_sel||_2 = 0.7225`).

### All 8 Causal Interventions (`baseline_complete_support = 0.8258`)

| Intervention | Outer Logit L2 Shift | Outer Action Flip Rate | Inner Support Delta | Inner Top-K Jaccard Shift | Ratio vs Dose-Matched Sham |
|---|---:|---:|---:|---:|---:|
| `1. Discovery-state donor swap` | `0.1182` | `0.0000` | — | — | **`4.55×` sham logit shift** |
| `2. Selection-state donor swap` | — | — | `0.0000` | `0.0000` | `1.00×` (zero shift) |
| `3. Joint state swap` | `0.1182` | `0.0000` | `0.0000` | `0.0000` | — |
| `4. Rank-1 activation intervention` | `0.1584` | `0.0000` | `0.0000` | `0.0000` | **`6.09×` sham logit shift** |
| `5. Cross-loop patching (EvidenceRequest -> outer)` | `0.0920` | `0.0000` | — | — | **`3.54×` sham logit shift** |
| `6. Recurrent-state reset (inner GRU)` | — | — | `0.0000` | `0.0208` | Tiny top-K change |
| `7. Dose-matched orthogonal sham` | `0.0260` | `0.0000` | `0.0000` | `0.0000` | Reference null (`1.0×`) |
| `8. Observation-order control` | — | — | `0.0000` | `0.0000` | Reference order null |

### Exact Finite-Time Jacobians, Contraction Causality & Probe Leakage Audit

- **Finite-time Jacobians:**
  - `outer_discovery_gru` (`192×192`): `mean_sigma_max = 1.0688`, `mean_sigma_min = 0.0205`, `mean_effective_rank = 153.40`, `contractive_fraction = 0.00`.
  - `inner_selection_gru` (`144×144`): `mean_sigma_max = 1.0120`, `mean_sigma_min = 0.0015`, `mean_effective_rank = 70.13`, `contractive_fraction = 0.00`.
- **Causal contraction scaling test** (scaling top right singular vector of `J_sel` at step 0):
  - `0.7× damped = 0.9458` | `1.0× native = 0.9458` | `1.3× amplified = 0.9458` (**zero causal sensitivity** — directly falsifies assuming contraction explains selection performance).
- **Diagnostic probe vs causal control dissociation (strongest mechanistic finding):**
  - `hidden_state_probe_dev_acc = 1.0000`, **`hidden_state_probe_eval_acc = 0.9688`** on 16 unseen roots (vs `raw_input_shortcut_probe_eval_acc = 0.5469` and `permuted_label_null_probe_eval_acc = 0.5781`).
  - **Yet `probe_direction_causal_action_flip_rate = 0.0000`!**
  - **Mechanistic explanation of `H4 = 0.0000`:** `RecurrentDiscoveryGRU` genuinely encodes missing-artifact state nonlinearly inside `h_disc` (96.88% linearly decodable across unseen repos, and causal interventions displace outer logits `3.5×–6.1×` more than matched orthogonal shams), **but its argmax action margin is dominated by the dev-majority action logit**, preventing those hidden-state signals from flipping the discrete next query action. Likewise, `GRUUnitPolicySelector` ranking is overwhelmingly feed-forward (`u_enc(x)`), explaining both `sel_donor_swap = 0.0` and `gru_state_reset = +0.65 pp`.

---

## 6. Persistent Research Sessions, DataGoblin Skill, and Product Integration

1. **Persistent Research Sessions ([persistent_sessions_eval.json](results/ptl05_dual_loop/persistent_sessions_eval.json)):** Across `8` multi-turn episodes with intervening unrelated-repository turns, revision supersedes, and explicit session resets:
   - Full reconstruction: `31,735` tokens vs persistent session: `24,100` tokens (**`24.06%` cumulative token savings**).
   - Return retention: **`1.0000`**, stale-state contamination: **`0.0000`**, revision invalidation accuracy: **`1.0000`**, exact reset parity: **`1.0000`**.
2. **DataGoblin Dual-Loop Skill ([datagoblin_dual_loop_handoff_v1.json](results/ptl05_dual_loop/datagoblin_dual_loop_handoff_v1.json)):** Preserves `DataCorpusHandoff v1` (`0576be4cc3af8730a5d489fa9fc3a04f704560a50b58a35c923ffa983ccf2371`), exports `61` sanitized dev discovery trajectories (`63` steps, `0` evaluation items, `0` raw text), and ships `DualLoopResearchMemorySkill` + `OuterDiscoveryOfflineEnv` in `MoralityLabAI/DataGoblin`.
3. **Dashboard, MCP Server & Rust GDK:**
   - `server.py`: extended `expand_context` with optional `dual_loop: bool` and `research_mode: compact | standard | deep_research` while preserving exact `10` MCP tools and `fixed_budget_replacement` as default.
   - `dashboard.py`: added `/api/ptl05/dual_loop`, `POST /api/dual_loop/query`, and the Dual-Loop Research Workspace panel.
   - `MCP/goose_gdk_app/src/bin/pockettl0n_gdk.rs`: added `--research-mode` and `--dual-loop` CLI flags with unit coverage (`18/18` Rust tests pass).

---

## 7. Strongest Negative Results & Recommended Next Experiment

1. **Zero-shot domain transfer failure of fine-grained unit rankers:** PTL-04A's `+8.76 pp` 1K GRU win on the exposed 6-root set inverted to **`-11.95 pp`** (`3W/13L`) on 16 completely unseen repositories, and a parameter-matched feedforward MLP beat the GRU by **`+6.85 pp`** (`13W/1L/2T`) at 1K and **`+5.27 pp`** (`12W/2L/2T`) at 2K.
2. **Order dependence instead of recurrent memory:** Resetting `GRUUnitPolicySelector`'s hidden state every step *improved* 1K support (`0.3610` vs `0.3545`), whereas shuffling candidate order hurt support (`0.3366`, `-1.79 pp`) and jumped irrelevant density (`0.7935`).
3. **Probe-to-action bottleneck in outer discovery:** `96.88%` probe accuracy on `h_disc` and `4.55×–6.09×` above-sham logit shifts produced **`0.0%` action flips** because dev-imbalanced stop-action margins suppressed exploration (`H4 = 0.0000`).
4. **Recommended next CPU experiment (before any GPU pilot):** Train a **class-balanced / focal-loss outer query-planner** paired with **chunk-level (not over-fragmented unit-level) domain-invariant marginal-utility reranking** that targets the `29.48 pp` oracle discovery gap on multi-artifact (`k=4..32`) synthesis queries, and require clearing H1–H3 on a fresh unseen root split before allocating RTX 5080 time.
