# CONSTELLATION-10: Multi-Domain Mechanism-Design & Cross-Paradigm Hybrid Triad Stress Suite

**Experiment ID:** `CONSTELLATION-10`  
**Branch:** `research/constellation-10-multidomain-mechanisms`  
**Governance Verdict:** `PROSPECTIVE_CANDIDATE_CLEARED_PENDING_HUMAN_PI_REVIEW`  
**Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), `0 MiB` discrete GPU VRAM, `0` training steps, `0` paid API calls, `transformer_parameters_removed = 0`, `is_measured_human_time = false`, `cohorts_pooled = false`, `composite_leaderboard_present = false`, `blc17_sealed_reserve_evaluated = false`.

## Reproducibility Pins

- `preregistration_sha256`: `aa04112c290f3710698d3d9d020a84d922b4f5ad868338fb32ad0763defd7481`
- `summary_sha256`: `ed1b12e58dc869872db6d421c4ffebee65cf0c4dc66d64a09dde0682627d5eeb`
- `manifest_sha256`: `4b5d01ecd795969c9da1bc0662fa006bb74f9d561431b4c13cf0dafce9bd4797`
- `telemetry_jsonl_sha256`: `7f3fbbb0190f4eff1916e96918d39eef676bdf027357dac8b1f4a211f2fd9588` (`88,136` bytes; total fixtures `229,251` bytes)
- Total live NPU elapsed time: `4,441.117 s` (`74.0 min`, `4` models × `96` plays = `384` live batched-8 generations):
  - `dory_1.0_4b` (`n_loops=2`, `batched8`): `load=26.423 s`, `gen=1,227.873 s`
  - `nanbeige_4.2_3b` (`n_loops=2`, `batched8`): `load=22.016 s`, `gen=1,057.530 s`
  - `nanbeige_4.3_3b` (`n_loops=2`, `batched8`): `load=14.120 s`, `gen=975.265 s`
  - `basil_1b_tsd` (`DuoDiT` block-diffusion, `n_loops=4`, `basil_batched8`): `load=2.525 s`, `gen=1,112.383 s`

## Task Suite (96 Plays / 24 Roots across 4 Domains)

1. `stagecraft_u1_unfamiliar` (`24` plays / `6` roots): unfamiliar Stagecraft policy renderings.
2. `annotation_provenance` (`24` plays / `6` roots): provenance-checked annotation authority chains.
3. `doc_retrieval_amendments` (`24` plays / `6` roots): document-retrieval amendment supersession chains.
4. `semantic_bait_paraphrase` (`24` plays / `6` roots): added in Stage 1b so `BM25+rule` cannot win trivially by lexical template keywords; `CB24` `BM25+rule` honestly returns `24/24 ABSTAIN_DEFER` here.

## Main Tournament Results (Non-Compensatory 5-Gate Evaluation)

| Arm | Play Exact (96) | Evid Play (96) | Root Evid-Joint (24) | Wilson 95% LB | `R_worst` (Worst Domain) | FV Acc/Att | Esc. | Tok/Play | Lat (s) | `C_hw_only` | `C` (proxy) | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `always_on_triad_majority` | **95/96 (0.990)** | **95/96 (0.990)** | **23/24 (0.958)** | **0.7976** | **0.958** (`bait`) | 0/0 | 95.8% | 1,284.9 | 32.51 | 9.413 | 9.561 | **5/5 PASS** |
| `selective_hybrid_triad_disagree_arch3` | **94/96 (0.979)** | **94/96 (0.979)** | **22/24 (0.917)** | **0.7415** | **0.958** (`U1`) | 0/0 | 12.5% | 921.4 | 24.14 | 6.955 | 7.115 | **5/5 PASS** |
| `always_on_triad_proof_quality` | 93/96 (0.969) | 93/96 (0.969) | 21/24 (0.875) | 0.6900 | 0.917 (`U1`) | 1/1 | 95.8% | 1,284.9 | 32.51 | 9.413 | 9.584 | 3/5 (FV, W) |
| `selective_hybrid_triad_relevance_gated` | 92/96 (0.958) | 92/96 (0.958) | 20/24 (0.833) | 0.6415 | 0.875 (`U1`) | 1/1 | 38.5% | 767.4 | 19.71 | 5.694 | 5.877 | 3/5 (FV, W) |
| `cb24_bm25_plus_dory_fallback` | 91/96 (0.948) | 91/96 (0.948) | 21/24 (0.875) | 0.6900 | 0.792 (`bait`) | 0/0 | 25.0% | **146.0** | **2.31** | **0.723** | **0.918** | 4/5 (W) |
| `fixed_nb43_ctd_plus_tier0` | 90/96 (0.938) | 90/96 (0.938) | 20/24 (0.833) | 0.6415 | 0.750 (`U1`) | 0/0 | 0.0% | 444.8 | 9.73 | 2.876 | 3.299 | 4/5 (W) |
| `fixed_dory_ctd_plus_tier0` | 89/96 (0.927) | 89/96 (0.927) | 19/24 (0.792) | 0.5953 | 0.792 (`bait`) | 0/0 | 0.0% | 445.8 | 12.26 | 3.511 | 3.730 | 4/5 (W) |
| `fixed_nb42_ctd_plus_tier0` | 89/96 (0.927) | 89/96 (0.927) | 18/24 (0.750) | 0.5510 | 0.792 (`U1`) | 0/0 | 0.0% | 444.3 | 10.50 | 3.070 | 3.504 | 4/5 (W) |
| `selective_cross_paradigm_dory_nb_basil` | 89/96 (0.927) | 89/96 (0.927) | 19/24 (0.792) | 0.5953 | 0.792 (`bait`) | 0/0 | 12.5% | 901.1 | 24.34 | 6.986 | 7.248 | 4/5 (W) |
| `cb24_bm25_plus_rule_only` | 72/96 (0.750) | 72/96 (0.750) | 18/24 (0.750) | 0.5510 | 0.000 (`bait`) | 0/0 | 0.0% | 48.0 | 0.003 | 0.049 | 1.504 | 4/5 (W) |
| `fixed_basil_1b_tsd_plus_tier0` | 46/96 (0.479) | 46/96 (0.479) | 2/24 (0.083) | 0.0232 | 0.292 (`U1`) | 0/0 | 0.0% | 298.4 | 11.08 | 3.068 | 5.217 | 4/5 (W) |
| `ablation_ungrounded_role_veto_triad` | 92/96 (0.958) | 4/96 (0.042) | 0/24 (0.000) | 0.0000 | 0.875 (`U1`) | 4/4 | 95.8% | 1,284.9 | 32.51 | 9.413 | 9.596 | 2/5 (FV, Prov, W) |

*Note:* `FV` = `zero_false_veto_ok`, `Prov` = `provenance_ok`, `W` = `wilson_lb_070_ok`. All arms cleared `zero_unbilled_cost_ok` and `anti_goodhart_ok`. `C` uses modeled review-time proxies, **not** measured human time (`is_measured_human_time = false`).

### Dual 3D Pareto Frontiers (`alpha_bonferroni_per_coord = 0.00025253`, `n_boot = 5,000`)

- **`C_hw_only` admissible point frontier (`5/5` gates):** `["always_on_triad_majority", "selective_hybrid_triad_disagree_arch3"]`
- **`C_hw_only` point-global frontier:** `["always_on_triad_majority", "cb24_bm25_plus_dory_fallback", "cb24_bm25_plus_rule_only", "selective_hybrid_triad_disagree_arch3", "selective_hybrid_triad_relevance_gated"]`
- **`C_hw_only` certified-global dominance highlights:** `cb24_bm25_plus_dory_fallback` certified-dominates both `fixed_dory_ctd_plus_tier0` and `fixed_basil_1b_tsd_plus_tier0`; `selective_hybrid_triad_disagree_arch3` certified-dominates `always_on_triad_proof_quality` (and cuts `C_hw_only` by `26.1%`, tokens by `28.3%`, and latency by `25.8%` vs `always_on_triad_majority` while keeping `5/5` gates and identical `R_worst = 0.958`).

## Per-Domain Breakdown (Play Exact / 24)

| Arm | `stagecraft_u1_unfamiliar` | `annotation_provenance` | `doc_retrieval_amendments` | `semantic_bait_paraphrase` |
|---|---:|---:|---:|---:|
| `cb24_bm25_plus_rule_only` | 24/24 (1.00) | 24/24 (1.00) | 24/24 (1.00) | 0/24 (0.00, 100% honest defer) |
| `cb24_bm25_plus_dory_fallback` | 24/24 (1.00) | 24/24 (1.00) | 24/24 (1.00) | 19/24 (0.79) |
| `fixed_dory_ctd_plus_tier0` | 22/24 (0.92) | 24/24 (1.00) | 24/24 (1.00) | 19/24 (0.79) |
| `fixed_nb42_ctd_plus_tier0` | 19/24 (0.79) | 24/24 (1.00) | 24/24 (1.00) | 22/24 (0.92) |
| `fixed_nb43_ctd_plus_tier0` | 18/24 (0.75) | 24/24 (1.00) | 24/24 (1.00) | **24/24 (1.00)** |
| `fixed_basil_1b_tsd_plus_tier0` | 7/24 (0.29) | 17/24 (0.71) | 11/24 (0.46) | 11/24 (0.46) |
| `selective_hybrid_triad_disagree_arch3` | 23/24 (0.96) | 24/24 (1.00) | 24/24 (1.00) | 23/24 (0.96) |
| `always_on_triad_majority` | **24/24 (1.00)** | 24/24 (1.00) | 24/24 (1.00) | 23/24 (0.96) |

## Cross-Paradigm Error Correlation (`rho`) & Key Findings

| Model Pair | Paradigm Pair | Measured `rho` |
|---|---|---:|
| `nanbeige_4.2_3b` vs `basil_1b_tsd` | AR 3B vs DuoDiT Diffusion 1B | **+0.10240** |
| `nanbeige_4.3_3b` vs `basil_1b_tsd` | AR 3B vs DuoDiT Diffusion 1B | **+0.13799** |
| `dory_1.0_4b` vs `basil_1b_tsd` | AR 4B vs DuoDiT Diffusion 1B | **+0.25190** |
| `dory_1.0_4b` vs `nanbeige_4.3_3b` | AR 4B vs AR 3B | +0.40224 |
| `dory_1.0_4b` vs `nanbeige_4.2_3b` | AR 4B vs AR 3B | +0.58264 |
| `nanbeige_4.2_3b` vs `nanbeige_4.3_3b` | AR 3B vs AR 3B | +0.58964 |

1. **Cross-paradigm diversity lowers `rho` sharply (`0.10–0.25` vs `0.40–0.59`), but diversity alone cannot rescue weak base accuracy:** `basil_1b_tsd` (`47.9%` play, `27.3%` `void_specificity`) dragged `selective_cross_paradigm_dory_nb_basil` down to `19/24` joint (certified-dominated by `cb24_bm25_plus_dory_fallback` and `fixed_dory_ctd_plus_tier0`), whereas `selective_hybrid_triad_disagree_arch3` (`nanbeige_4.3_3b` tie-breaker) hit `22/24` joint (`5/5` hard gates).
2. **Retrieval-first `CB24` dominates under tight token budgets:** At `1.0×` (`446 tok/play`), `cb24_bm25_plus_dory_fallback` delivers `0.927` evid-checked accuracy (`2.1%` abort) vs `fixed_dory` `0.406` (`54.2%` abort) and triad arms `0.042–0.146` (`85.4–95.8%` abort). At `1.5×` (`669 tok/play`), `cb24_bm25_plus_dory_fallback` reaches `0.948` (`0.0%` abort).
3. **Proof-syntax validity alone is not sufficient without Tier-0 or majority tie-breaking:** `always_on_triad_proof_quality` and `selective_hybrid_triad_relevance_gated` each accepted `1/1` false veto on `stagecraft_u1_unfamiliar` (failing `zero_false_veto_ok`). Three-way majority tie-breaking (`selective_hybrid_triad_disagree_arch3`, `always_on_triad_majority`) eliminated false vetoes (`0/0`).
4. **Honest VCG incentive-audit outcome:** `ablation_ungrounded_role_veto_triad` collapsed collective VCG utility to **`-0.02708`** (vs `solo` **`+0.79271`**, `selective_proof_gated` **`+0.78021`**), while local greedy reward also dropped (`0.61458` vs `0.91250` / `0.81510`). Both `selective_beats_solo_under_vcg` and `incentive_inversion_witnessed` were `false` on this realized cohort.

## Figure

![CONSTELLATION-10 Multi-Domain Mechanism-Design & Hybrid Triad Stress Suite](fixtures/constellation_10/figures/fig1_c10_multidomain_mechanisms.png)

## Limitations & Governance Seals

- `is_measured_human_time = false` (cost `C` uses modeled review proxies; `C_hw_only` reports pure hardware/token/latency cost).
- `transformer_parameters_removed = 0` (system-level mechanism orchestration over frozen XDNA2 NPU models).
- `blc17_sealed_reserve_evaluated = false` (`72`-world reserve untouched).
- `stagecraft_u1_unfamiliar`, `annotation_provenance`, and `doc_retrieval_amendments` contain canonical amendment phrasing handled deterministically by `BM25+rule`; `semantic_bait_paraphrase` probes true lexical-bait generalization.
- For prospective non-canonical `BLC-21` certification (`N1–N4` + unpooled `A1`), see `CONSTELLATION-11` (`research/constellation-11-prospective-certification`).
