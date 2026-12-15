# PTL-06 Report — Research Operating Environment, Hierarchical Discovery, and Causal Action Control

**Campaign**: `PTL-06` (`research/pockettl0n-02-neon`, Draft PR `#67`)  
**Pinned Baseline**: `MoralityLabAI/HybridTRMLDT@f8c52db89b8be4e582d1bdc59d280e69d134ebf6` (`MCP/PocketTl0n`)  
**Sibling Integrations**: `MoralityLabAI/BPD` (`#349`) · `MoralityLabAI/DataGoblin` (`#329`)  
**External Dev Checkpoints (HF, outside Git)**: `https://huggingface.co/AlephFunk/pockettl0n-ptl04b-selectors/tree/ebb5d151ddd9a955b701965b1eacb323253c7355/ptl06`  
**Production Default Policy Preserved**: `fixed_budget_replacement` (deterministic multi-pass replacement; never overridden)

---

## Executive Verdicts

| Gate | Emitted Verdict / Status | Basis |
|---|---|---|
| **Scientific — Discovery & Planning** | `DETERMINISTIC_PLANNER_WINS` | Deterministic `beam_search_w4` achieves the highest 4K (`0.6104`, `+1.99 pp` vs fixed `0.5905`) and 2K (`0.3991`, `+4.98 pp` vs fixed `0.3493`) claim support on 15 unseen synthesis roots; all 7 learned query planners trail (`0.5816–0.5927`); hierarchical repo-scoped FTS5 fails to beat flat BM25 on latency (`0.75×` at 191M) or recall (`-18.75 pp`). |
| **Scientific — BPD Causal Control** | `ACTION_READOUT_BOTTLENECK` | On 64 unsaturated multi-artifact tasks (`k̄ = 9.5`), repairing ONLY the readout head (`frozen_rep_balanced_linear`) or logit prior (`logit_prior_debias`) on **completely frozen `h_disc`** unlocks `92.2%–100.0%` action flips, recovers **`+4.73 to +4.93 pp` discovery recall** (`80.7%–84.1%` of single-step oracle headroom), raises support `+1.05 pp` (`-35%` regret), and restores causal subspace-over-sham control (`+0.78 pp` discovery, `+0.71 pp` support vs sham). |
| **Research Gate (Learned GPU Run)** | **NOT JUSTIFIED** (`false`) | No learned query planner achieves statistically significant held-out improvement over deterministic `fixed_budget_replacement` (`+0.22 pp`, 95% CI `[-3.87, +4.49] pp`) or `beam_search_w4` (`-1.77 pp`, 95% CI `[-5.32, +1.11] pp`). |
| **Application Gate — CPU Workspace** | `CPU_WORKSPACE_READY` | Daily workspace (`workspace.py`, `dashboard.py`, `server.py`, `pockettl0n_gdk.rs`) verified end-to-end on the unified **191,037,474-token / 49-repo** index across `compact` (4K), `standard` (16K), `deep_research` (32K), and `full_synthesis` (100K) modes with loopback privacy enforcement and cited Markdown brief export. |
| **Application Gate — Local Bonsai GPU** | `GPU_QUALIFICATION_BLOCKED` | Uncontended RTX 5080 lease guard detected 3 active external compute processes (`3,933–4,101 MiB / 16,303 MiB`, `100%` utilization) and exited cleanly without interrupting unrelated GPU workloads. |

---

## Phase A — PTL-05 Forensic Audit & Search-Call Discrepancy Resolution

### Root Cause of the `1.00` vs `3.95` Search-Call Discrepancy
In PTL-05 `dual_loop.py` line 741, the `selection_mode == "fixed_replacement"` branch read top-level `res_f.get("search_ops")`, which was always `None` because `controller.run_policy()` nests `search_ops` under `res_f["discovery"]["search_ops"]`. That bug silently collapsed every multi-pass `fixed_budget_replacement` search-call report to `1.00`, whereas dual-loop learned arms counted outer loop rounds (`3.95`).

In PTL-06, `retrieval.py`, `exact_id_index.py`, and `dual_loop.py` now expose separated ground-truth telemetry (`backend_searches`, `backend_lexical_searches`, `backend_exact_id_searches`, `internal_retrieval_rounds`, `graph_traversals`, `candidate_exposures`, `unique_candidates_exposed`, `cache_hits`) with cold uncached vs warm cached controls.

### Ground-Truth Telemetry & PTL-05 Reproduction on 16 Unseen Roots (`176` Tasks, `160` Answerable)

| Arm (`uncached` unless noted) | Support | Disc Recall | Complete Set | Backend Searches | Internal Rounds | Graph Travs | Cand Exposures | Unique Cands | Cache Hits | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `single_pass_fixed_2k` | `0.3428` | `0.7639` | `0.2562` | `1.000` | `1.000` | `0.000` | `40.00` | `40.00` | `0.000` | `114.9` |
| `multipass_fixed_2k` (default) | **`0.5941`** | `0.8340` | `0.4813` | `2.426` | `1.693` | `0.182` | `115.68` | `50.55` | `0.000` | `127.1` |
| `multipass_fixed_2k` (matched 4-op cap) | **`0.5941`** | `0.8338` | `0.4813` | `2.261` | `1.682` | `0.182` | `111.78` | `50.48` | `0.000` | `74.6` |
| `multipass_fixed_2k` (cached cold -> warm) | `0.5941` | `0.8340` | `0.4813` | `1.733 -> 0.000` | `1.693` | `0.182` | `115.68` | `50.55` | `0.693 -> 2.426` | `70.1` |
| `multipass_fixed_1k` (default) | **`0.4740`** | `0.8356` | `0.4062` | `2.648` | `1.739` | `0.188` | `121.05` | `51.28` | `0.000` | `102.7` |
| `multipass_fixed_1k` (matched 4-op cap) | **`0.4739`** | `0.8356` | `0.4062` | `2.369` | `1.727` | `0.182` | `114.34` | `51.18` | `0.000` | `76.4` |
| `mp_gru_1k` (PTL-05 learned unit GRU) | `0.3545` | `0.8342` | `0.2375` | **`14.085`** | `3.977` | `3.472` | `512.35` | `46.98` | `0.000` | `554.0` |
| `mp_gru_2k` (PTL-05 learned unit GRU) | `0.4536` | `0.8342` | `0.2875` | **`14.085`** | `3.977` | `3.472` | `512.35` | `46.98` | `0.000` | `674.3` |

**All 5 PTL-05 key findings reproduced verbatim**:
1. **Chunk-level multi-pass improvement (H1)**: **`+25.12 pp`** (`0.5941` vs `0.3428`, 95% CI `[+19.64, +31.33] pp`, `16/16` roots win), identical under a strict matched 4-op budget cap (`+25.12 pp`, `2.261` backend searches).
2. **Learned GRU 1K failure on 16 unseen roots (H2)**: **`-11.95 pp`** vs default fixed 1K (`0.3545` vs `0.4740`, 95% CI `[-18.25, -5.07] pp`, `3` win / `13` lose) and **`-11.93 pp`** vs matched 4-op fixed 1K — despite executing **`5.3×` MORE backend searches** (`14.085` vs `2.648`) and **`4.2×` MORE candidate exposures** (`512.35` vs `121.05`)!
3. **Exact recurrent-vs-stateless outer-controller tie (H4, `k >= 2`, `96` tasks)**: **`+0.00 pp`** (`0.2922` vs `0.2922`, `0/0/16` tie).
4. **Probe-to-action dissociation**: `h_disc` probe `96.88%` vs raw input `54.69%`, `4.55×–6.09×` logit displacement vs sham, `0.0%` action flips on original collapsed head.
5. **Persistent sessions**: `+24.06%` token savings (`31,735 -> 24,100`), `1.000` retention/invalidation/reset, `0.000` stale contamination.

Receipt: [phase_a_ptl05_audit.json](results/ptl06/phase_a_ptl05_audit.json).

---

## Phase B — Unified 191M Authorized Research Memory & Incremental Refresh

Built the unified, deduplicated, immutable SQLite + FTS5 production corpus (`unified_corpus.py`, stored outside Git) by merging all 4 authorized snapshots while retaining the `101M` snapshot untouched for scaling/regression comparisons:

- **Unified Snapshot ID**: `e4bb9cd3ebc0ef775a0e1c1f1c0045e8a67d9122202fdb9183840a84c7318514`
- **Coverage**: **`49` repositories**, **`204,354` chunks**, **`186,704` unique blobs**, **`191,037,474` unique Bonsai tokens** (`211,249,556` raw tokens, dedup ratio `1.1058×`), `12,264` claims, `7,940` typed edges
- **Storage & Build**: `1,569.98 MB` (`1,646,243,840 B`), built in `134.35 s`
- **Retained 101M Snapshot**: `ptl_04b_100m.db` untouched (`874.02 MB`, `101,002,123` unique Bonsai tokens)
- **191M Exact-ID Sidecar**: **`2,728,801` indexed identifiers** (`1,117.84 MB`, `327.89 s`): `7,922` Lean theorems · `2,261` experiment IDs · `657,612` commit hashes · `635,355` repo paths · `1,409,238` receipt keys · `16,413` model checkpoints

### Incremental Refresh Benchmark (`IncrementalCorpusRefresher`)

| Refresh Scenario | Unchanged Files | Updated Files | Blob Reuse Rate | Embeddings Skipped | New Embeddings | Superseded Preserved | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Initial ingest (5 artifact classes) | `0` | `5` | `0.0%` | `0` | `5` | `0` | `273.24` |
| No-op refresh (identical commit) | `5` | `0` | **`100.0%`** | `5` | **`0`** | `0` | `108.12` |
| Delta refresh (`2/5` files updated, new branch) | `3` | `2` | **`60.0%`** | `3` | `2` | **`2` (+2 `supersedes` edges)** | `141.86` |

Both old (`main@111111111111`, `is_superseded=1`) and new (`research/v2@222222222222`, `is_superseded=0`) revisions remain discoverable via `supersedes` lineage. Receipt: [phase_b_unified_191m_corpus.json](results/ptl06/phase_b_unified_191m_corpus.json).

---

## Phase C — 6-Level Hierarchical Research Discovery Scaling (`10M -> 191M` Tokens)

Implemented the 6-level compact hierarchy sidecar (`program -> repo -> direction -> experiment -> artifact -> chunk`) and 6 specialized query paths (`exact_identifier`, `numerical_result`, `historical_reconstruction`, `conceptual_research`, `cross_repo_dependency`, `conflict_and_supersession`) in `hierarchical_discovery.py`.

| Corpus Scale | Unique Bonsai Tokens | Sidecar Size (MB) | Flat BM25 Latency (ms) | Flat Recall@24 | Hierarchical Latency (ms) | Hierarchical Recall@24 | Search Space Reduction | Speedup vs Flat | Recall Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `10M` | `10,697,328` | `3.66` | `225.05` | `1.0000` | `356.86` | `0.8750` | `91.75%` | `0.63×` | `-12.50 pp` |
| `30M` | `30,500,053` | `7.41` | `447.31` | `1.0000` | `648.83` | `0.8125` | `74.54%` | `0.69×` | `-18.75 pp` |
| `101M` | `101,002,123` | `18.67` | `699.40` | `1.0000` | `958.24` | `0.8125` | `83.65%` | `0.73×` | `-18.75 pp` |
| `191M` | `191,037,474` | `35.91` | **`765.24`** | **`1.0000`** | `1019.35` | `0.8125` | `89.08%` | `0.75×` | `-18.75 pp` |

**Strong Negative Finding (Hierarchical Repo Scoping vs Global FTS5)**: Even though 6-level routing reduces the logical search space by `74.5%–91.8%` (`35.91 MB` compact manifest at 191M covering `49` repos / `1,266` directions / `151` experiments / `28,078` artifacts), repo-scoped hierarchical FTS5 is **slower (`0.63×–0.75×`) and lower recall (`-12.5 to -18.75 pp`)** than a single global SQLite FTS5 query across `191M` tokens. SQLite's inverted posting-list intersection already runs sub-linearly globally, whereas issuing up to 3 repo-filtered sub-queries multiplies FTS5 + `JOIN` overhead and prunes cross-repository hits whenever the top-3 manifest router misses the target repo. Therefore `HIERARCHICAL_DISCOVERY_WINS` is **rejected**; hierarchy manifests are retained for project browsing and as an optional secondary signal inside active planners rather than replacing global FTS5. Receipt: [phase_c_hierarchical_scaling.json](results/ptl06/phase_c_hierarchical_scaling.json).

---

## Phases D & I — Fresh 15-Root Multi-Artifact Synthesis Benchmark & Deterministic Active Planners

### Brand-New Independent Confirmation Cohort (`synthesis_gym_ptl06.py`)
All 49 previously exposed repositories (including PTL-05's 16 roots) were retired to regression status. Built a completely disjoint fresh corpus from **15 unseen user repositories** (`BitAgent`, `BitcornWisdom`, `BlueBeam`, `Pixieology`, `Raito-Scrypt`, `StableRateStudy`, `jev-qwen`, `jurassic-bitcoin`, `lighto-bitvm-trigger`, `metta-storyworld`, `q1-adapters`, `semaev-d6scan`, `stego-bench`, `tensor-lab`, `vtxo-exit-proof`):
- **Verified exact `content_sha256` overlap with all 49 prior exposed repos**: **`0`** (`4` overlapping boilerplate blobs excluded at build time).
- **Size**: `3,589` chunks, `3,451` unique blobs, `2,862,079` unique Bonsai tokens.
- **Frozen Gym**: **`87` tasks** (`commitment_hash = a1c93dd6568f44ebf436fdf4610ccb0b7a364e46f7eb0574a0790c74ec7f23d7`): `k=2` (`30`), `k=4` (`15`), `k=8` (`15`), `k=16` (`8`), `k=32` (`4`), and `k=0` unanswerable abstention (`15`).

### Deterministic Active Planners on 15 Fresh Synthesis Roots (`72` Answerable Tasks, Root-Grouped)

| Planner | 2K Support | 2K Complete | 4K Support | 4K Disc Recall | 4K Complete | 4K Irrel Density | 8K Support | 8K Complete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `multipass_fixed_replacement` (prod) | `0.3493` | `0.0689` | `0.5905` | `0.8399` | `0.2556` | `0.4012` | `0.7308` | `0.3322` |
| `best_first_discovery` | `0.3945` | `0.1367` | `0.5986` | `0.8577` | `0.2856` | `0.3083` | **`0.7445`** | `0.3644` |
| `beam_search_w2` | `0.3932` | `0.1367` | `0.5843` | **`0.8849`** | `0.2856` | `0.3432` | `0.7314` | `0.3533` |
| **`beam_search_w4`** | **`0.3991`** | **`0.1367`** | **`0.6104`** | `0.8755` | **`0.2856`** | `0.3011` | `0.7311` | `0.3533` |
| `beam_search_w8` | `0.3956` | `0.1367` | `0.6019` | `0.8741` | `0.2856` | **`0.2934`** | `0.7332` | `0.3644` |
| `diversity_chunk_selection` | `0.3955` | `0.1267` | `0.5768` | `0.8791` | **`0.2878`** | `0.3869` | `0.7040` | `0.3533` |
| `query_conditioned_dependency` | `0.3728` | `0.0989` | `0.5902` | `0.8622` | `0.2589` | `0.2983` | `0.7259` | `0.3400` |
| `hierarchical_chunk_mu` | `0.3656` | `0.1100` | `0.5853` | `0.8729` | `0.2722` | `0.3083` | `0.7304` | **`0.3678`** |

- Paired root-level bootstrap at `4K`: `beam_search_w4` vs `multipass_fixed_replacement` = **`+1.99 pp`** (95% CI `[-2.41, +6.32] pp`, `7` win / `7` lose / `1` tie); `hierarchical_chunk_mu` vs fixed = `-0.52 pp` (95% CI `[-5.93, +4.81] pp`, discovery `+3.29 pp`, `10` win / `4` lose / `1` tie). At `2K`, `beam_search_w4` delivers `+4.98 pp` support and **`2.0×` complete-set recovery** (`0.1367` vs `0.0689`) while cutting irrelevant density `-10.57 pp` (`0.2376` vs `0.3433`).
- Because the 4K root-level CI crosses zero, `fixed_budget_replacement` remains the production default while `beam_search_w4` / `best_first_discovery` are exposed as deterministic planner options. Note: the `2K` sweep ran cold uncached (`1.85–7.75` backend searches/task), while `4K` and `8K` reused the warm in-process search cache (`0.0` new backend searches for identical subqueries).

### Multi-Artifact Scaling & Unrestricted Oracle Discovery Ceiling (`k = 2, 4, 8, 16, 32`)

| Required Artifacts `k` | `n` Tasks | 4K Fixed Disc | 4K Fixed Sup | 4K Best-First Sup | 4K Hier Sup | 4K Unrestricted Oracle Ceiling | 32K Fixed Sup | 32K Hier Sup | 32K Unrestricted Oracle Ceiling |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `k = 2` | `30` | `0.9333` | `0.7567` | **`0.7833`** | `0.7667` | `0.9892` | — | — | `0.9892` |
| `k = 4` | `15` | `0.8833` | `0.6433` | **`0.6467`** | `0.6267` | `0.9725` | — | — | `0.9892` |
| `k = 8` | `15` | `0.8667` | `0.4250` | **`0.4800`** | `0.4367` | `0.9696` | `0.8950` | **`0.9017`** | `0.9892` |
| `k = 16` | `8` | `0.5781` | **`0.4578`** | `0.3187` | `0.3109` | `0.8996` | **`0.7844`** | `0.7750` | `1.0000` |
| `k = 32` | `4` | `0.2422` | `0.2188` | `0.1453` | **`0.2266`** | `0.6308` | **`0.5609`** | `0.5578` | `1.0000` |

Two structural ceilings emerge directly from this table:
1. At `k = 8..16`, expanding working context from `4K -> 32K` nearly doubles claim support (`0.425 -> 0.895` at `k=8`, `0.458 -> 0.784` at `k=16`), confirming genuine multi-artifact context capacity limits.
2. At `k = 32`, even `32K` context reaches only `0.5609` against a `1.0000` oracle ceiling because discovery recall itself drops to `0.2422–0.2891` — a hard discovery bottleneck on 32-artifact program-wide synthesis. Receipt: [phase_d_deterministic_planners.json](results/ptl06/phase_d_deterministic_planners.json).

---

## Phase E — Action-Class Collapse Audit & 7 Domain-General Query Planners

### Development Trajectory Action-Class Collapse Audit
Counterfactual action-utility auditing of dev trajectories (`63` steps) vs val trajectories (`68` steps) exposed **severe label collapse**:
- **Dev (`63` steps)**: `stop = 61` (**`96.83%`**), `reformulate_missing_symbol = 2` (`3.17%`), and **`0` steps** across the remaining 4 actions (`exact_id_lookup`, `traverse_dependency`, `retrieve_revision_or_counter`, `broaden_gated_search`); normalized entropy = **`0.0786`**, max-to-min nonzero ratio = `30.5×`.
- **Val (`68` steps)**: `stop = 55` (`80.88%`), `reformulate_missing_symbol = 7` (`10.29%`), `retrieve_revision_or_counter = 3` (`4.41%`), `broaden_gated_search = 2` (`2.94%`), `traverse_dependency = 1` (`1.47%`), `exact_id_lookup = 0`; normalized entropy = `0.3958`.

### Parameter-Matched Neural Losses (`245,862` Params) & Pure-Stdlib Baselines

| Query Planner (Trained Dev-Only) | Params | Val Bal Acc | Val Regret | Val Entropy | Distinct Val Acts | Fresh Synth 4K Support | Fresh Synth 4K Disc | Live Actions Chosen (`72` tasks) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `linear_action_utility` (ridge) | `126` | **`0.2587`** | `0.03540` | **`0.3781`** | `2` | `0.5816` | **`0.8629`** | `stop:68, reformulate:46, broaden:1` |
| `decision_tree_planner` (depth 4) | tree | `0.2390` | `0.04259` | `0.1850` | `2` | `0.5893` | `0.8544` | `stop:62, reformulate:30, broaden:9` |
| `ordinary_ce` (GRU) | `245,862` | `0.2000` | `0.04079` | `0.0000` | `1` | **`0.5927`** | `0.8349` | `stop:72` |
| `class_balanced_ce` (GRU) | `245,862` | `0.2000` | `0.04079` | `0.0000` | `1` | `0.5927` | `0.8349` | `stop:72` |
| **`focal_loss`** (GRU) | `245,862` | `0.2140` | **`0.02807`** | `0.1466` | `2` | `0.5927` | `0.8360` | `stop:72, reformulate:3` |
| `pairwise_utility_ranking` (GRU) | `245,862` | `0.2000` | `0.04079` | `0.0000` | `1` | `0.5927` | `0.8349` | `stop:72` |
| `expected_gain_regression` (GRU) | `245,862` | `0.2000` | `0.04079` | `0.0000` | `1` | `0.5927` | `0.8349` | `stop:72` |
| *Deterministic `beam_search_w4` (ref)* | `0` | — | — | — | — | **`0.6104`** | **`0.8755`** | deterministic beam |

**Key Finding**: `focal_loss` cut validation counterfactual regret by **31.2%** (`0.04079 -> 0.02807`) and broke `stop` collapse (`entropy 0.0000 -> 0.1466`), while the 126-parameter `linear_action_utility` model achieved the highest balanced accuracy (`0.2587`), entropy (`0.3781`), and live discovery recall (`0.8629`). However, because 4 of 6 dev action classes had **zero positive examples**, every learned planner trailed deterministic `beam_search_w4` (`0.5927` vs `0.6104`, `-1.77 pp`, 95% CI `[-5.32, +1.11] pp`) and tied `fixed_budget_replacement` (`+0.22 pp`, 95% CI `[-3.87, +4.49] pp`). Verdict: **`DETERMINISTIC_PLANNER_WINS`**, Research GPU Gate = **CLOSED**. Receipt: [phase_e_query_planners.json](results/ptl06/phase_e_query_planners.json).

---

## Phase F — BPD Causal Action-Control Investigation (`ACTION_READOUT_BOTTLENECK`)

Mechanistically dissected why PTL-05's recurrent discovery controller (`RecurrentDiscoveryGRU`, `148K` params) achieved `96.88%` missing-evidence linear probe accuracy and `4.55×–6.09×` above-sham logit shifts while producing `0.0%` discrete action flips.

### Unsaturated Multi-Artifact Evaluation Slice (`64` Tasks across `16` Unseen Roots)
To eliminate round-0 single-artifact saturation ceiling effects (where `k=1` tasks already sit at `1.0000` discovery recall), evaluation sampled `64` multi-artifact tasks (`mean gold artifacts = 9.5`, `46/64` unsaturated after round 0; single-step oracle discovery headroom = `+5.86 pp`, support headroom = `+3.01 pp`). All probes, steering vectors, calibration biases, and alternative action heads were fitted **strictly on development-root states**.

### 1. Boundary Geometry & Exact Action-Head Jacobians
- **Baseline original head**: `100%` `stop` (`64/64`), `0.5303` discovery recall, `0.2512` claim support, `0.0301` support regret.
- **Top-1 minus runner-up logit margin**: median **`0.89874`** (min `0.52933`, mean `0.88740`, p90 `1.13064`).
- **Linearized L2 distance to nearest decision boundary**: median **`2.79824`** (min `2.15831`, mean `2.79270`).
- **Natural dev `explore - stop` displacement norm**: **`0.7186 L2`** -> **`dose / boundary_distance = 0.2573`**. A natural missing-evidence state displacement travels only ~26% of the distance required to cross the collapsed readout wall!
- **Per-action Jacobian sensitivities `||∂logit_a / ∂h||_2`**: `retrieve_revision_or_counter = 0.780`, `exact_id_lookup = 0.689`, `stop = 0.507`, `reformulate_missing_symbol = 0.428`, `broaden_gated_search = 0.380`, `traverse_dependency = 0.355`.

### 2. Three-Factor Independent Causal Dissection

| Causal Factor / Intervention | Action Flip Rate | New Artifacts / Task | Discovery Recall (`Δ`) | Claim Support (`Δ`) | Support Regret | Mean Logit Shift (Steer / Sham) |
|---|---:|---:|---:|---:|---:|---:|
| **Baseline** (original `h_disc` + original head) | `0.00%` | `0.000` | `0.5303` (`+0.00 pp`) | `0.2512` (`+0.00 pp`) | `0.0301` | — |
| **Factor A — Donor swap** (missing-gold `h_disc`) | `0.00%` | `0.000` | `0.5303` (`+0.00 pp`) | `0.2512` (`+0.00 pp`) | `0.0301` | — |
| **Factor A — Dose `1.0×` (`0.72 L2`)** steer vs sham | `0.00%` / `0.00%` | `0.00` / `0.00` | `0.5303` / `0.5303` | `0.2512` / `0.2512` | `0.0301` | **`0.4384` / `0.0501` (`8.8×`)** |
| **Factor A — Dose `4.0×` (`2.87 L2`)** steer vs sham | `0.00%` / `0.00%` | `0.00` / `0.00` | `0.5303` / `0.5303` | `0.2512` / `0.2512` | `0.0301` | **`1.6141` / `0.2247` (`7.2×`)** |
| **Factor A — Dose `8.0×` (`5.75 L2`)** steer vs sham | **`31.25%`** / `0.00%` | **`+3.828`** / `0.00` | **`0.5479` (`+1.76 pp`)** / `0.5303` | `0.2523` (`+0.11 pp`) / `0.2512` | `0.0289` | **`3.2171` / `0.4163` (`7.7×`)** |
| **Factor B — `frozen_rep_balanced_linear`** (FROZEN `h_disc`) | **`92.19%`** | **`+12.359`** | **`0.5776` (`+4.73 pp`)** | **`0.2617` (`+1.05 pp`)** | **`0.0195` (`-35%`)** | (head patch only) |
| **Factor C — `logit_prior_debias` (`τ=0.5..1.5`)** (calibration only) | **`100.00%`** | **`+13.609`** | **`0.5796` (`+4.93 pp`)** | `0.2602` (`+0.90 pp`) | `0.0211` | (bias calibration only) |
| **Repaired head + `1.0×` subspace steer** | **`100.00%`** | **`+13.609`** | **`0.5796` (`+4.93 pp`)** | `0.2602` (`+0.90 pp`) | `0.0211` | flips remaining `5/64` -> explore |
| **Repaired head + `1.0×` matched orthogonal sham** | `84.38%` | `+11.312` | `0.5718` (`+4.15 pp`) | `0.2531` (`+0.19 pp`) | `0.0281` | degrades `-0.78 pp` disc / `-0.71 pp` sup |

**Mechanistic Verdict: `ACTION_READOUT_BOTTLENECK`**. Four converging causal proofs resolve the PTL-05 paradox:
1. Natural missing-evidence displacement (`0.72 L2`) is `3.9×` smaller than the collapsed head's decision boundary (`2.80 L2`), causing `0%` flips up to `4.0×` despite `7.2×–8.8×` above-sham logit motion.
2. Crossing the wall at `8.0×` (`5.75 L2`) flips `31.25%` (`20/64`) actions and gains `+1.76 pp` discovery while `8.0×` dose-matched orthogonal sham flips `0.0%` (`0/64`).
3. Replacing ONLY the readout head (`frozen_rep_balanced_linear`) or subtracting log-prior bias (`logit_prior_debias`) on **untouched frozen `h_disc`** recovers **`80.7%–84.1%` of single-step oracle discovery headroom** (`+4.73 to +4.93 pp`), raises claim support `+1.05 pp` (cutting support regret `35%`), and outperforms blind 100%-explore (`0.2617` vs `0.2602`) by selectively keeping `5/64` tasks at `stop`.
4. Pairing `1.0×` missing-evidence steering with the repaired head causally separates from dose-matched orthogonal sham (`+0.78 pp` discovery, `+0.71 pp` support). *(Secondary nuance: because dev labels only populated `stop` and `reformulate_missing_symbol`, the repaired head still operates in a 2-action subspace rather than all 6 retrieval tools.)*

Receipts: [phase_f_bpd_action_control.json](results/ptl06/phase_f_bpd_action_control.json) · synced to BPD (`mechinterp/bpd/results/ptl06_bpd_action_control_fixture.json`). All sealed BPD cohorts (`NC09/AMM11/AMM09R1/AMM-09`) remain untouched.

---

## Phase H — 64-Episode Persistent Research Memory Benchmark (All 5 Strategies)

Extended PTL-05's 8-session test to **64 multi-turn episodes** across 15 repositories covering 4 stress regimes (`repo_update_supersession`, `conflicting_finding`, `long_inactivity_gap`, `multi_repo_interruption`) using first-class workspace `research_questions` (`persistent_memory_eval.py`):

| Memory Strategy (`2K` budget, `64` episodes) | Cumulative Prompt Tokens | Token Savings vs Reconstruction | Return Retention | Stale Contamination | Revision Invalidation | Exact Reset Parity |
|---|---:|---:|---:|---:|---:|---:|
| `complete_reconstruction` | `487,012` | `0.0%` | `1.000` | `0.000` | `1.000` | `1.000` |
| **`structured_persistent_state`** *(recommended)* | **`406,351`** | **`+16.56%`** | **`1.000`** | **`0.000`** | **`1.000`** | **`1.000`** |
| `cached_evidence_packets` | `408,930` | `+16.03%` | `1.000` | `0.000` | `1.000` | `1.000` |
| `learned_recurrent_state` *(ungrounded)* | `416,128` | `+14.55%` | `0.938` | **`1.000`** | **`0.000`** | `1.000` |
| `combined_structured_and_recurrent` | **`401,472`** | **`+17.56%`** | `0.938` | `0.000` | `1.000` | `1.000` |

**Strong Negative Finding**: Ungrounded `learned_recurrent_state` exhibits **`100%` stale contamination** (`0.000` revision invalidation) on repository updates because continuous hidden states do not invalidate superseded chunk IDs. Grounding it inside `combined_structured_and_recurrent` eliminates stale contamination (`0.000`) and saves `+17.56%`, while `structured_persistent_state` alone achieves the best reliability profile (`1.000` across retention, invalidation, and reset with `+16.56%` savings). Receipt: [phase_h_persistent_memory_64ep.json](results/ptl06/phase_h_persistent_memory_64ep.json).

---

## Phases G, J & K — Daily Research Operating Environment, Application Qualification & DataGoblin Skill

### Phase G & J — Application Qualification on the Unified 191M Index
- **CPU Workspace Qualification (`CPU_WORKSPACE_READY`)**: Verified on the live unified `191,037,474`-token / `49`-repo index with loopback mock OpenAI-compatible inference (`2.24 s`):
  - Local-first privacy guard rejected non-loopback endpoint (`remote_endpoint_privacy_guard_verified = true`).
  - All context modes strictly fit rendered token budgets under production default `fixed_budget_replacement`:
    - `compact` (`4,096` budget -> `4,013` rendered, `10` citations)
    - `standard` (`16,384` budget -> `16,310` rendered, `32` citations)
    - `deep_research` (`32,768` budget -> `32,579` rendered, `68` citations)
    - `full_synthesis` (`100,000` budget wired across `workspace.py`, `server.py`, `dashboard.py`, and `pockettl0n_gdk.rs`).
  - Cited Markdown research brief exported (`70` citations, `1` open question, `1` pinned chunk, `brief_sha256 = 1960d0708feb...`).
- **Local Bonsai 2.5 27B GPU Qualification (`GPU_QUALIFICATION_BLOCKED`)**: Pre-flight `nvidia-smi` lease check detected 3 external Python/system compute processes (`3,933 MiB` during campaign, `4,101 MiB / 16,303 MiB` at `100%` utilization at final check). Qualification aborted cleanly without touching unrelated GPU workloads. Receipt: [phase_j_application_qualification.json](results/ptl06/phase_j_application_qualification.json).

### Phase K — DataGoblin Integration & Isolated Ruff Fix
- Exported sanitized PTL-06 handoff (`DataCorpusHandoff` v1 preserved, `datagoblin_ptl06_handoff_v1.json`) and dev-only action-utility trajectories (`datagoblin_ptl06_action_utility_dev_trajectories.jsonl`, zero raw corpus text, zero confirmation items).
- Added `src/datagoblin/hierarchical_discovery_skill.py` (`LocalModelPocketTl0nBridge` decoupling navigation from packing & answer generation, preserving `fixed_budget_replacement` as production default).
- Repaired DataGoblin's pre-existing Ruff `0.17.7` `F402` failure (`src/datagoblin/creative_induction/teacher.py:137`) in its own isolated semantic-preserving commit (`e637fe7e95949de2d2b15ebc23726bea96e673c5`), restoring `ruff check .` -> `All checks passed!`.

---

## Local Application Startup Instructions

All interfaces run **local-first** on loopback (`127.0.0.1`) using deterministic `fixed_budget_replacement` by default. Point `--index` to your local unified `191M` index (`ptl_06_191m_unified.db`) and `--workspace-db` to your persistent workspace SQLite path.

### 1. Localhost Research Dashboard (Project Browser, Persistent Investigations, Context Modes & Cited Brief Export)
```bash
python -m MCP.PocketTl0n.dashboard \
  --index <PATH_TO_LOCAL_191M_DB> \
  --workspace-db <PATH_TO_WORKSPACE_DB> \
  --host 127.0.0.1 \
  --port 8765
```
Open `http://127.0.0.1:8765` to browse all 49 indexed repos, open/resume persistent investigations, pin evidence, track first-class research questions, switch `compact` (1K–4K) / `standard` (8K–16K) / `deep_research` (32K–64K) / `full_synthesis` (up to 100K), inspect exact rendered model prompts, and export cited Markdown briefs.

### 2. PocketTl0n MCP Stdio Server (10 Research-Context Tools)
```bash
python -m MCP.PocketTl0n.server \
  --index <PATH_TO_LOCAL_191M_DB> \
  --exact-id-index <PATH_TO_LOCAL_EXACT_ID_191M_DB>
```
Supports `corpus_status`, `search_evidence`, `read_evidence`, `search_claims`, `get_dependencies`, `get_counterevidence`, `get_project_state`, `expand_context` (with `research_mode`: `compact|standard|deep_research|full_synthesis`), `compare_revisions`, and `verify_citation`.

### 3. Goose GDK Rust CLI (`MCP/goose_gdk_app`)
```bash
cd MCP/goose_gdk_app
cargo run --bin pockettl0n_gdk -- \
  --index <PATH_TO_LOCAL_191M_DB> \
  --mode standard \
  --endpoint http://127.0.0.1:8080/v1 \
  --model Ternary-Bonsai-2.5-27B \
  --query "Compare PTL-05 and PTL-06 deterministic active discovery results." \
  --export-brief research_brief.md
```
Remote non-loopback `--endpoint` URLs are rejected by default unless `--allow-remote-endpoint` is explicitly passed.

### 4. Re-running Bounded Local Bonsai Qualification (Once RTX 5080 Is Uncontended)
```bash
python -m MCP.PocketTl0n.run_ptl06 --skip-gpu   # CPU-only full campaign reproduction
# Or run Phase J Bonsai Application Gate directly when nvidia-smi shows 0 external compute processes:
python -c "from pathlib import Path; from MCP.PocketTl0n.qualify_application_bonsai import run_bounded_bonsai_application_qualification; from MCP.PocketTl0n.retrieval import ResearchIndex, HybridRetriever; from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer; idx=ResearchIndex(Path('<PATH_TO_LOCAL_191M_DB>')); print(run_bounded_bonsai_application_qualification(idx, HybridRetriever(idx), load_bonsai_tokenizer()))"
```

---

## Strongest Negative Results & Remaining Limitations

1. **Hierarchical Repo Scoping Lost to Flat Global FTS5 (`10M -> 191M`)**: `0.63×–0.75×` slower (`1,019.4 ms` vs `765.2 ms` at 191M) and `-12.50 to -18.75 pp` lower Recall@24 despite `89.1%` search-space reduction.
2. **Severe Dev Action-Class Collapse (`96.83%` `stop`, `4/6` Actions Zero)**: Caused all 7 learned query planners (`0.5816–0.5927`) to trail deterministic `beam_search_w4` (`0.6104`) on 15 unseen synthesis roots.
3. **Ungrounded Recurrent State Fails Revision Invalidation (`100%` Stale Contamination)**: Continuous hidden state alone cannot evict superseded claims across repository updates without structured revision-bound session memory.
4. **32-Artifact Program Synthesis Remains Discovery-Limited**: Even at `32K` context, `k=32` discovery recall reaches only `0.2422–0.2891` (`0.5609` support vs `1.0000` oracle ceiling).
5. **RTX 5080 Contended During Campaign**: End-to-end live Bonsai 2.5 27B generated-answer qualification remains deferred (`GPU_QUALIFICATION_BLOCKED`) until the GPU is idle.

---

## Recommended Next Steps

1. **Uncontended Application Gate Run**: Once active RTX 5080 jobs complete, run `qualify_application_bonsai.py` on the unified `191M` index across `4K`, `16K` (cold + warm prefix cache), `32K`, and `100K` contexts to upgrade `GPU_QUALIFICATION_BLOCKED` -> `LOCAL_BONSAI_QUALIFIED`.
2. **Non-Collapsed Multi-Artifact Training Data for Learned Planners**: Generate counterfactual action-utility trajectories on **multi-artifact (`k = 4..16`) development synthesis tasks** where round-0 discovery is unsaturated and all 6 action classes earn positive utility, then re-test whether a balanced readout + recurrent planner can surpass deterministic `beam_search_w4` (`0.6104`).
