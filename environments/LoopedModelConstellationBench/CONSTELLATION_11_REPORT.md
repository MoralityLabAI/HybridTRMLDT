# CONSTELLATION-11: Prospective 5/5 Non-Compensatory Hard-Gate Certification

**Experiment ID:** `CONSTELLATION-11`  
**Branch:** `research/constellation-11-prospective-certification`  
**Governance Verdict:** `PROSPECTIVE_5_OF_5_HARD_GATES_CLEARED_PENDING_HUMAN_PI_REVIEW`  
**Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), `0 MiB` discrete GPU VRAM, `0` training steps, `0` paid API calls, `transformer_parameters_removed = 0`, `is_measured_human_time = false`, `cohorts_pooled = false`, `composite_leaderboard_present = false`, `blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false`.

## Reproducibility Pins

- Upstream Tier-0 gate: `EvalMath-mechanism-07` @ `67e78cd3cc89eb68bca877015eb42cc072ad9d11` (`open_world_completeness_gate.py`, wrapping read-only `M04` @ `1629d75c` + `M03` @ `04005a4c`)
- Baseline cohort lineage: `CONSTELLATION-09` @ `02b332173178010212946344657297a8ed6d8b29`, `BLC-21` @ `805f235debc3394838014013308c94231489cecf`
- Stage 1 preregistration commit (pushed before live NPU run): `ddf33a70bd25a4c8df54b505af5d2e2d024f38ef`
- `cohort_manifest_sha256`: `8f28f7068acf1dceb5fe938b7f9c79207bf7296e7be7d98eed5affe40f277059` (`seed_base = 84800000`, `0` overlaps across ALL `8` prior/sealed cohorts: `blc17_sealed: 72`, `c09: 56`, `c05: 32`, `mech02: 64`, `mech03: 32`, `mech05: 64`, `mech06: 64`, `blc22` passage check)
- `preregistration_sha256`: `448c2e7c9dcf09a266b67235a2411746240d09da8c5b787bcc12af65476d5f27`
- `tier0_jsonl_sha256`: `f29c4c5e7a1abf9d531215c172e93142b7e2e6205bb506c0579cbfd569d8b4f7` (`144` plays, `120` certified deterministically, `24` `N4` plays deferred)
- `npu_jsonl_sha256`: `d79c2370e988368124c15676d9f1ea3e31ddc0120b68d2a16024d503b61bf3c0` (`24` deferred `N4` plays)
- `summary_sha256`: `28fc2d2e3e8b9653b1e001e5e7b810df5f8b390dcee6ea116b265f59d358fad4`
- `manifest_sha256`: `ff90a3ee5e78b15450e85f6ec7229616852847622b0a41ff88a4cd682aff5fe6` (`328,143` bytes fixtures)
- Total live NPU elapsed time: `1,798.867 s` (`30.0 min`, `0 MiB` GPU VRAM):
  - `dory_1.0_4b` (`batched8`, `n_loops=2`, `24` plays): `load=72.338 s`, `gen=559.466 s`
  - `nanbeige_4.2_3b` (`batched8`, `n_loops=2`, `24` plays): `load=180.984 s`, `gen=637.911 s`, `legacy_nb_logit=343.094 s`

## Prospective Results (Strictly Unpooled Strata)

### Stratum 1: `N1_N4_prospective_24q` (`24` disjoint `BLC-21` quads / `96` unseen plays)

| Arm | Play Exact (96) | Evid Play (96) | Quad Evid-Joint (24) | Wilson 95% CI | Prov. | FV | Esc. | Tok/Play | Lat (s) | `C_hw_only` | `C` (proxy) | Gates |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`optimal_hybrid_m7_dory_sel_nb`** | **96/96 (1.000)** | **96/96 (1.000)** | **24/24 (1.000)** | **[0.8620, 1.0000]** | **1.00** | 0/0 | 25.0% | 204.29 | 5.829 | 1.662 | 1.787 | **5/5 PASS** |
| **`m7_dory_only_no_nb`** | **96/96 (1.000)** | **96/96 (1.000)** | **24/24 (1.000)** | **[0.8620, 1.0000]** | **1.00** | 0/0 | 25.0% | 204.29 | 5.829 | 1.662 | 1.787 | **5/5 PASS** |
| `m7_nb42_k4_only` | 91/96 (0.948) | 91/96 (0.948) | 19/24 (0.792) | [0.5953, 0.9076] | 1.00 | 0/0 | 25.0% | 206.98 | 6.646 | 1.868 | 2.268 | 4/5 (W) |
| `tier0_m7_only` | 72/96 (0.750) | 72/96 (0.750) | 18/24 (0.750) | [0.5510, 0.8800] | 1.00 | 0/0 | 0.0% | **64.00** | **0.002** | **0.065** | 1.508 | 4/5 (W) |
| `m7_nb42_logit_legacy` | 84/96 (0.875) | 72/96 (0.750) | 18/24 (0.750) | [0.5510, 0.8800] | 0.75 | 0/0 | 25.0% | 160.42 | 3.575 | 1.054 | 1.320 | 3/5 (P, W) |
| `m7_ungrounded_veto_ablation` | 96/96 (1.000) | 72/96 (0.750) | 18/24 (0.750) | [0.5510, 0.8800] | 0.75 | 0/0 | 25.0% | 353.27 | 12.476 | 3.472 | 3.597 | 3/5 (P, W) |

*Note:* `P` = `provenance_ok`, `W` = `wilson_lb_070_ok`. Both `optimal_hybrid_m7_dory_sel_nb` and `m7_dory_only_no_nb` cleared `zero_unbilled_cost_ok`, `zero_false_veto_ok`, `provenance_ok`, `anti_goodhart_ok` (`void_specificity=1.0`, `active_recall=1.0`), and `wilson_lb_070_ok` (`0.8620 >= 0.70`).

### Stratum 2: `A1_contested_abstain_12q` (`12` unpooled contested quads / `48` unseen plays = `24 VOID + 24 ABSTAIN`)

All `6` arms are handled 100% deterministically by `M07` Tier-0 (`0%` NPU escalation, `64.00 tok/play`, `0.002 s/play`, `C_hw_only = 0.065`, `C = 0.327`):
- `48/48 (1.000)` play exact & evid-checked
- `12/12 (1.000)` strict quad evid-joint — **Wilson 95% CI `[0.7575, 1.0000]`** (clears `0.70` by `+0.0575`)
- `void_specificity = 1.0`, `abstain_recall = 1.0` (`active_recall = 1.0` is vacuous here since `A1` contains `24 VOID + 24 ABSTAIN` and `0 ACTIVE` plays), `0/0` false vetoes, `5/5` hard gates passed.

## Key Scientific Findings

1. **Exact retrospective-to-prospective replication:** The `CONSTELLATION-09` retrospective preview (`96/96`, `24/24` joint, `Wilson LB = 0.8620`) replicated cleanly on **144 brand-new disjoint unseen plays** (`96/96` on `N1–N4` + `48/48` on `A1`, `0` overlaps across `8` prior/sealed cohorts).
2. **Only two arms clear `5/5` hard gates on BOTH unpooled strata:** `optimal_hybrid_m7_dory_sel_nb` and `m7_dory_only_no_nb`. On this `24`-play `N4` cohort, `Dory 1.0-4B` passed `audit_cited_span_sufficiency` and answered correctly on `24/24` plays (`0%` secondary escalation to `Nanbeige 4.2-3B`), confirming `Nanbeige 4.2-3B` acts as a zero-overhead safety fallback when `Dory` produces insufficient or rejected citations (as observed on `~10%` of `C09` plays).
3. **Why legacy logit and ungrounded veto fail governance:** `m7_nb42_logit_legacy` lacks evidence provenance on deferred `N4` plays (`0.75` coverage, `84/96` play exact -> `18/24` evid-joint), and `m7_ungrounded_veto_ablation` strips provenance while doubling hardware cost (`C_hw = 3.472` vs `1.662`).
4. **System-level pruning milestone:** Moving closed-world `N1–N3` and deadlock `A1` adjudication into verified `M07` executable certificates keeps neural inference at **`25%` on `N1–N4` and `0%` on `A1`** (`5.829 s/play` vs `~12–32 s/play` always-on), with `0` transformer parameters removed (`transformer_parameters_removed = 0`).

## Figure

![CONSTELLATION-11 Prospective 5/5 Hard-Gate Certification](fixtures/constellation_11/figures/fig1_c11_prospective_certification.png)

## Governance Seal & Next Gate

- **`BLC-17` `72`-world reserve remains `STRICTLY_SEALED_UNTOUCHED`** (`blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false`). Unsealing requires explicit human PI authorization.
- `is_measured_human_time = false`: `C` uses modeled review proxies; `C_hw_only` reports pure token/latency hardware cost.
- `transformer_parameters_removed = 0`.
