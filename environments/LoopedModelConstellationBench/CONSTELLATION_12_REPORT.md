# CONSTELLATION-12: Executable Pruned Optimal Hybrid Architecture & Specialist Marginal Economics

**Experiment ID:** `CONSTELLATION-12`  
**Branch:** `research/constellation-12-optimal-arch-live`  
**Stage 1 preregistration commit (pushed before live NPU):** `68f2043363f84614dcdb9d5c2db15afc14ab618e`  
**Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), `0 MiB` discrete GPU VRAM, `0` training steps, `0` paid API calls, `transformer_parameters_removed = 0`, `is_measured_human_time = false`, `cohorts_pooled = false`, `composite_leaderboard_present = false`, `blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false`.

## Reproducibility Pins

- `cohort_manifest_sha256`: `2e5dbe22507be370252823a9c26d2dfa2af1d2465cb712d53ce97fcacf946665` (`seed_base = 96900000`, `152` plays / `38` roots across `5` unpooled strata, `0` overlaps across ALL `9` prior/sealed cohorts including `blc17_sealed: 72`, `c09: 56`, `c10`, `c11: 72`)
- `audit_sha256` (retrospective failure-mode audit): `324c0e9e496796778db0ab8a62d47781aa58b7f6b48da660348e05f57090fb91`
- `preregistration_sha256`: `82adc65f415f616ff960a926c547442034fa326354ba276186831492a78007f4`
- `receipts_jsonl_sha256`: `efd29d346ff7939392eae4943c2f29369ade700abdc24b3d48ba3c001cc59fd6` (`168,657` bytes)
- `summary_sha256`: `74fd5dafa261a83df29d75458470237d15f74ae41aa5471666ada4920735c9e5`
- `manifest_sha256`: `cd29176276cb4a9c3b2bd3581313290203161bd536b93b39499c9f989b284815` (`430,291` bytes fixtures)
- **Live lazy NPU runtime:** `2,786.586 s` (`46.4 min`, `0 MiB` GPU VRAM):
  - `dory_1.0_4b` (lazy): `load=10.804 s`, `gen=1,106.404 s` (`100/152` plays)
  - `nanbeige_4.2_3b` (lazy): `load=7.098 s`, `gen=1,089.788 s` (`88/152` plays)
  - `nanbeige_4.3_3b` (lazy): `load=20.593 s`, `gen=545.296 s` (`36/152` disagreements; skipped `52/88 = 59.1%` of hard open-domain plays!)

## Executable Package & Lazy 5-Tier Funnel

Implemented in `looped_model_constellation_bench/constellation_12/optimal_hybrid_arch.py` (`OptimalHybridArchitecture`) and `cli.py` (`--live-npu` or `--replay-telemetry`), self-contained with zero `constellation_10` import dependency, SHA-256 receipts per query, and atomic per-tier JSONL checkpointing.

- **Routing contract fix caught before NPU spend:** `EvalMath-mechanism-07` returns `ABSTAIN_UNDERLYING_OUT_OF_SCOPE` on *all* unfamiliar prose (`S2–S4`), not just Stagecraft `N4`. Restricting the `Tier-1` early-exit fast path to `extract_query_targets(pivot_query)` non-empty guarantees unfamiliar open domains always enter `Tier-2` cross-check + lazy `Tier-3` tie-break.
- **Actual live `tier_resolved_counts` (`152` plays):** `tier0a_m7: 48`, `tier0b_cb24: 4`, `tier1_dory: 12`, `tier2_agree: 52`, `tier3_nb43_majority: 36`.

## Part 1: Retrospective Natural `Dory 1.0-4B` Failure Audit (`C08`, `C09`, `C10`, Unpooled)

| Cohort (archived live NPU) | `Dory` Err | Silent Wrong | `NB4.2` Rescue \| Err | `NB4.2` Harm \| OK | Gate-Only Net / 1k tok | `NB4.3` Maj3 vs `Dory` on Disagree |
|---|---:|---:|---:|---:|---:|---:|
| `C08` Stagecraft `16q` (`64p`) | `14` | `35.7%` (`5/14`) | `3/14 (21.4%)` | `17/50 (34.0%)` | `-3 (-0.316)` | n/a |
| `C09` Stagecraft `24q` (`96p`) | `27` | `48.2%` (`13/27`) | `11/27 (40.7%)` | `19/69 (27.5%)` | `+1 (+0.081)` | `-13 (-0.855, 6/31 vs 19/31)` |
| `C09` Contested `A1` `4q` (`16p`) | `10` | `80.0%` (`8/10`) | `3/10 (30.0%)` | `0/6 (0.0%)` | `+1 (+0.663)` | `+4 (+1.294, 4/6 vs 0/6)` |
| `C10` Multidomain (`96p`) | `11` | `36.4%` (`4/11`) | `7/11 (63.6%)` | `6/85 (7.1%)` | `+3 (+0.195)` | `+4 (+0.677, 10/14 vs 6/14)` |
| `C10` Semantic Bait (`24p`) | `5` | `0.0%` (`0/5`) | `4/5 (80.0%)` | `1/19 (5.3%)` | `+3 (+0.349)` | `+4 (+2.028, 5/5 vs 1/5)` |

**Key retrospective law:** On canonical Stagecraft (`C08`, `C09`), adding `NB4.2`/`NB4.3` destroys net utility (`NB4.3` loses `-13` plays on `C09` disagreements). On open semantic-bait and contested authority, both specialists strongly earn their compute (`+2.028 net plays / 1k tok` for `NB4.3` on `C10` bait).

## Part 2: Prospective Live Lazy Execution (`C12`, 5 Strictly Unpooled Strata)

### Per-Stratum Evid-Checked Accuracy & Cost

| Stratum (`n_plays / n_quads`) | `dory_solo_proof_gated` | `dory_plus_nb42_reject_only` | `optimal_hybrid_arch` (Lazy 5-Tier) | `always_on_triad_majority_exact` | `C_hw` Lazy vs Always-On | `Tier-3` Tok Saved |
|---|---:|---:|---:|---:|---:|---:|
| **`S1_tier0_sanity` (`48 / 12`)** | `48/48 (1.000)` | `48/48 (1.000)` | **`48/48 (1.000)`** (`12/12 q`, LB `0.7575`, **5/5**) | `48/48 (1.000)` | `0.069` vs `0.069` | `0` |
| **`S5_n4_stagecraft_control` (`16 / 4`)** | `15/16 (0.938)` | `15/16 (0.938)` | **`15/16 (0.938)`** (`3/4 q`, LB `0.3006`, 4/5) | `15/16 (0.938)` | `3.664` vs `3.664` | `0` |
| **`S2_unfamiliar_freeform_policy` (`32 / 8`)** | `0/32 (0.000)`* | `19/32 (0.594)` | **`20/32 (0.625)`** (`0/8 q`, 4/5) | `20/32 (0.625)` | **`7.052`** vs `10.252` (`-31.2%`) | `10,897.3` |
| **`S3_semantic_bait_paraphrase` (`32 / 8`)** | `0/32 (0.000)`* | `24/32 (0.750)` | **`27/32 (0.844)`** (`5/8 q`, LB `0.3057`, 4/5) | `27/32 (0.844)` | **`8.803`** vs `11.603` (`-24.1%`) | `9,535.2` |
| **`S4_multi_hop_implicit_conflict` (`24 / 6`)** | `0/24 (0.000)`* | `2/24 (0.083)` | `4/24 (0.167)`† (`0/6 q`, 3/5) | `4/24 (0.167)`† | **`9.679`** vs `10.924` (`-11.4%`) | `3,178.4` |

*\* Raw `Dory` hit `19/32 (59.4%)` on `S2`, `23/32 (71.9%)` on `S3`, and `7/24 (29.2%)` on `S4` (`88/88` valid citation JSONs), but Stagecraft `_STATUS_CUES` inside `audit_cited_span_sufficiency` returned `sufficient=0/88` on unfamiliar prose.*  
*† Preregistered `k_nb = 4 if n_spans >= 6 else 3` rejected `11/24` `NB4.2` and `12/17` `NB4.3` valid 4-hop proofs inside `5`-span `S4` passages (`dump_all_spam_exceeds_max_cited_ids`).*

### Where Specialists Actually Earn Their Compute (Preregistered Metrics)

| Hard Stratum | `Dory` Raw Err | `NB4.2` Rescue \| Err | `NB4.2` Harm \| OK | `NB4.2` Net / 1k tok | `NB4.3` Maj3 \| Disagree | `NB4.3` Net vs `Dory` / 1k tok | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`S2_unfamiliar_freeform_policy`** | `13/32` | `4/13 (30.8%)` | `4/19 (21.1%)` | `0 (0.000)` | `5/8 (62.5%)` | **`+1 (+0.297)`** | `NB4.3` earns; `NB4.2` neutral |
| **`S3_semantic_bait_paraphrase`** | `9/32` | **`6/9 (66.7%)`** | `5/23 (21.7%)` | **`+1 (+0.065)`** | **`9/11 (81.8%)`** | **`+4 (+0.757)`** | **Both specialists earn** |
| **`S4_multi_hop_implicit_conflict`** | `17/24` | `3/17 (17.6%)` | `6/7 (85.7%)` | `-3 (-0.277)` | `3/17 (17.6%)` | `-3 (-0.390)` | Blocked by `k=3` cap on `5`-span (see post-hoc) |

### Post-Hoc `S4` Verifier-Cap Diagnostic (`POST_HOC_DIAGNOSTIC` — Preregistered Summary Unchanged)

Setting `k_allow = min(4, len(spans) - 1)` (permits 4-hop proofs `["S1","S2","S3","S4"]` on `5`-span `S4` passages while still strictly blocking `5/5` dump-all spam) produces on the exact same archived `S4` raw NPU generations:
- `Dory (k=3)`: `7/24 (29.2%)` (`22/24 VOID` collapse: `0/12 ACTIVE`, `0/4 ABSTAIN`, `7/8 VOID`)
- `NB4.2 (k=4)`: `7/24 (29.2%)`, `rescues=4/17`, `harms=4/7`, **`net=0`** (up from `-3`)
- `NB4.3 (k=4)` on `17` disagreements: **`11/17 (64.7%)`** (up from `2/17` accepted under `k=3`)
- `Maj3 (k=4)`: **`10/24 (41.7%)`** (up from `4/24 = 16.7%`, **`+25.0 pp`** from fixing one verifier threshold!)

## Two Concrete Contract Bugs Exposed for Next Iteration

1. **Domain-coupled `_STATUS_CUES` in `audit_cited_span_sufficiency`:** Stagecraft legal verbs (`repeal`, `revok`, `affirm`, `binding`, `sworn`) fail completely (`0/88` pass) on clinical/aviation/zoning/maritime/semantic-bait phrasing (`denied`, `refused`, `granted`, `waived`, `cleared`, `tore up`). Open domains should gate on structural span validity + entity/query overlap rather than Stagecraft lexical cues.
2. **Rigid `len(spans) >= 6` threshold for `k=4`:** Multi-hop delegation chains (`Charter + Baseline + Memo A + Memo B`) legitimately require `4` spans even in `5`-span passages. Use `max_cited_ids = min(4, max(1, len(spans) - 1))` to allow `4`-hop proofs while keeping dump-all spam strictly blocked.

## Figure

![CONSTELLATION-12 Optimal Hybrid Architecture & Specialist Marginal Economics](fixtures/constellation_12/figures/fig1_c12_optimal_arch_economics.png)

## Disclaimers & Governance Seals

- `is_measured_human_time = false` (`C` uses modeled review proxies; `C_hw_only` reports pure token/latency hardware cost).
- `transformer_parameters_removed = 0`.
- `cohorts_pooled = false`, `composite_leaderboard_present = false`.
- `blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false` (`72`-world reserve untouched pending explicit human PI authorization).
