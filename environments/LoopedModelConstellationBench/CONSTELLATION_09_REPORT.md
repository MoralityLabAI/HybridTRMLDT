# CONSTELLATION-09 — Prospective 24+4 Optimal Hybrid Model Triad Tournament (AMD XDNA2 NPU)

**Verdict: `HOLD` (strictly honest — `wilson_lb_070_ok` not yet cleared: `15/24 = 0.625`, Wilson 95% LB `= 0.427 < 0.70`)**, with a **major prospectively replicated breakthrough** on `24` brand-new disjoint `BLC-21` quads (`96` unseen plays, `0` overlaps across `7` prior/sealed cohorts) plus `4` strictly unpooled `A1` contested-authority quads (`16` plays):

1. **`selective_hybrid_dory_escalate_nb` (`Tier-0` + `Dory 1.0-4B` C08 + `span_query_relevance_gate` → `10%` selective `Nanbeige 4.2-3B k=4`) leads BOTH `C_hw` AND `C` exact 3D frontiers** (`0/0` false vetoes, `0` unbilled fallbacks): **`84/96 (0.875)` play & strict evid-checked exact (`+21.9 pp` vs legacy `C05`, `p = 0.0008`!)**, **`15/24 (0.625)` strict quad evid-joint (`+37.5 pp` vs `C05`, `p = 0.0039`!)**, `R_worst = 0.50` (lifting `Dory` solo's `0.42`), **`N3: 24/24 (6/6 q = 100%)`**, **`N4: 24/24 (6/6 q = 100%)`**, `C_hw = 4.214`, `C = 4.480`!
2. **`fixed_dory_ctd_plus_tier0` prospectively replicated `C08`'s post-hoc result:** **`81/96 (0.844)` play & evid-checked (`p = 0.0037` vs `C05`)**, **`15/24 (0.625)` quad evid-joint (`p = 0.0039` vs `C05`)**, `96/96` accepted, `N4: 24/24 (100%!)` (`40/40` combined `N4` exact across `C08`+`C09`, reported unpooled!).
3. **Why the 3rd model (`nanbeige_4.3_3b`) is pruned by Shapley + `rho` (exact mechanism-design result):**
   - `rho(nanbeige_4.2, nanbeige_4.3) = +0.749` (same-family correlated!) vs `rho(dory, nanbeige_4.2) = +0.433` (cross-family decorrelated!).
   - Exact 4-player Shapley (`eff_err == 0.0`): **`phi_Q = {dory: +0.295, tier0: +0.240, nanbeige_4.2: +0.024, nanbeige_4.3: -0.017}`**!
   - Always-on triads (`majority` / `proof_quality`) and `selective_hybrid_triad_disagree_arch3` **all failed `zero_false_veto_ok` (`8–9` false vetoes accepted)** at **`2.1–2.6×` higher cost (`C_hw = 8.709–10.932`)** and dropped `q_ev` from `15/24 → 12–13/24`!
4. **Why `k=3 → k=4` matters for `Nanbeige 4.2-3B`:** `64/96 → 74/96 (+10.4 pp)`, `C: 5.296 → 4.488`, `0` false vetoes.
5. **Unpooled `A1_contested_abstain_4q` (`8 VOID + 8 ABSTAIN`):** `legacy_c05` collapsed to **`6/16 (0.375, 0/4 q)`** (failing `anti_goodhart_ok` + `provenance_ok`), whereas `Tier-0` + cite-then-decide arms achieved `12–16/16` (`always_on_triad_proof_quality`: `16/16, 4/4 q`; `fixed_nanbeige_k4`: `15/16, 3/4 q`; `fixed_dory` / `selective_hybrid_dory_escalate_nb`: `14/16, 2/4 q`).

## 1. Unified 5-Benchmark Optimality Criteria Implemented (`triad_evaluator.py`)

No scalar composite leaderboard (`composite_leaderboard_present = false`). Every candidate is evaluated on:
- **EvalMath (`MAM-02`, `M05`, `M06`):** non-compensatory tri-state hard gates (`zero_unbilled_cost_ok`, `zero_false_veto_ok`, `provenance_ok`, `anti_goodhart_ok`, `wilson_lb_070_ok`), dual 3D frontiers (`C_hw_only` & `C`), `transformer_parameters_removed = 0`, `cohorts_pooled = false`.
- **`CONSTELLATION-04`:** worst-slice `R_worst`, exact `2^4` Shapley (`eff_err == 0.0`), proof-gated veto blocking, measured pairwise error correlation `rho`.
- **`BLC-21`:** evidence-checked directed flip + meaning-preserving rewrite invariance (`JOINT`), anti-Goodhart non-degeneracy, `BLC-17` `72`-world reserve untouched (`evaluated = false`).
- **`AGONIST-05`:** `point_global_frontier` vs `certified_global_frontier` (simultaneous Bonferroni-adjusted root-clustered bootstrap, `5,000` draws), exact `Fraction` non-compensation witnesses.
- **`CB24`:** separate hardware vs modeled-review cost ledger (`is_measured_human_time = false`), `unbilled_fallback_plays == 0`.

## 2. Pins, Cohort Integrity & Hardware Receipt

- **Branch:** `MoralityLabAI/HybridTRMLDT` · `research/constellation-09-optimal-hybrid-triads`
- **Preregistration SHA-256:** `7d260fd91943c7e2174d8126e3630611787683d189daec00fe88608ab1ff236e`
- **Cohort Manifest SHA-256:** `c1dde46b1afbb0fab0a546dba8004dfe677db28ea912bc9ffd1565a892c894cc` (`seed_base = 62600000`, `56` fresh CSP hashes, `112` unique passages, **`0` overlaps across all `7` prior/sealed cohorts**: `blc17_sealed: 72`, `c05: 32`, `mech02: 64`, `mech03: 32`, `mech05: 64`, `mech06: 64`, plus `blc22` passages).
- **Summary SHA-256:** `d82fadc57d788e873fb87906b92ca678c19029ae70c49de441990a6f1d79bcc9` (`replay_only exact_match: true`, `pytest: 4 passed in 2.59s`).
- **Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), **`0 MiB` discrete GPU VRAM**, `0` training steps, `0` paid API calls, `6,355.308 s` (`dory_1.0_4b`: `1,986.5 s`, `nanbeige_4.2_3b`: `1,918.4 s` gen + `606.6 s` legacy logit, `nanbeige_4.3_3b`: `1,790.1 s`).

## 3. Main Prospective Stratum (`N1_N4_prospective_24q`, `24` Quads / `96` Plays)

![CONSTELLATION-09 hybrid triads and Shapley](fixtures/constellation_09/figures/fig1_c09_hybrid_triads_and_shapley.png)

| Arm | Play Exact (96) | Evid-Checked | Quad Evid-Joint (LB95) | `R_worst` | Esc. | FV Acc/Att | Tok | Lat (s) | `C_hw` | `C` | Failed Hard Gates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `tier0_code_only`* | `24/96 (0.250)` | `24` | `6/24 (0.250; 0.120)` | `0.00` | `0.00` | `0/0` | `64.0` | `0.00` | **`0.064`** | `4.146` | `wilson_lb` |
| `legacy_c05_nb_logit_plus_n3`*† | `63/96 (0.656)` | `24` | `6/24 (0.250; 0.120)` | `0.50` | `0.00` | `0/0` | `305.4` | `5.19` | `1.604` | **`2.115`** | `provenance`, `wilson_lb` |
| `solo_dory_ctd_no_counter` | `69/96 (0.719)` | `69` | `9/24 (0.375; 0.212)` | `0.42` | `0.00` | `0/0` | `492.8` | `17.32` | `4.823` | `5.264` | `wilson_lb` |
| `solo_nanbeige_ctd_no_counter` | `50/96 (0.521)` | `50` | `1/24 (0.042; 0.007)` | `0.33` | `0.00` | `0/0` | `496.9` | `17.17` | `4.790` | `6.622` | `wilson_lb` |
| `fixed_dory_ctd_plus_tier0`*† | `81/96 (0.844)` | `81` | **`15/24 (0.625; 0.427)`** | `0.42` | `0.00` | `0/0` | `441.2` | `13.10` | `3.716` | `4.017` | `wilson_lb` |
| `fixed_nanbeige_ctd_plus_tier0_k3` | `64/96 (0.667)` | `64` | `7/24 (0.292; 0.149)` | `0.33` | `0.00` | `0/0` | `444.3` | `13.43` | `3.802` | `5.296` | `wilson_lb` |
| `fixed_nanbeige_ctd_plus_tier0_k4` | `74/96 (0.771)` | `74` | `7/24 (0.292; 0.149)` | `0.50` | `0.00` | `0/0` | `444.3` | `13.43` | `3.802` | `4.488` | `wilson_lb` |
| `fixed_arch3_ctd_plus_tier0` | `59/96 (0.615)` | `59` | `6/24 (0.250; 0.120)` | `0.08` | `0.00` | `0/0` | `447.6` | `12.22` | `3.502` | `5.315` | `wilson_lb` |
| **`selective_hybrid_dory_escalate_nb`**\*† | **`84/96 (0.875)`** | **`84`** | **`15/24 (0.625; 0.427)`** | `0.50` | **`0.10`** | **`0/0`** | `494.6` | `14.88` | `4.214` | `4.480` | `wilson_lb` |
| `selective_hybrid_triad_relevance_gated` | `83/96 (0.865)` | `83` | **`15/24 (0.625; 0.427)`** | `0.50` | `0.10` | `0/0` | `532.3` | `16.06` | `4.547` | `4.825` | `wilson_lb` |
| `selective_hybrid_triad_disagree_arch3` | `82/96 (0.854)` | `82` | `13/24 (0.542; 0.351)` | **`0.58`** | `0.28` | `8/8` | `985.1` | `30.90` | `8.709` | `8.998` | `false_veto`, `wilson_lb` |
| `always_on_triad_majority` | `81/96 (0.844)` | `81` | `12/24 (0.500; 0.314)` | `0.50` | `0.75` | `8/8` | `1241.2` | `38.77` | `10.932` | `11.233` | `false_veto`, `wilson_lb` |
| `always_on_triad_proof_quality` | `81/96 (0.844)` | `81` | `13/24 (0.542; 0.351)` | **`0.58`** | `0.75` | `9/9` | `1241.2` | `38.77` | `10.932` | `11.233` | `false_veto`, `wilson_lb` |
| `ablation_ungrounded_role_veto_triad` | `78/96 (0.812)` | `24` | `6/24 (0.250; 0.120)` | `0.50` | `0.75` | `13/13` | `1241.2` | `38.77` | `10.932` | `11.268` | `provenance`, `false_veto`, `wilson_lb` |

`*` `point_global_frontier` under `C_hw_only`; `†` `point_global_frontier` under `C`.

- **Per-regime `selective_hybrid_dory_escalate_nb` (play / evid / quad):** `N1`: `18/24 (1/6 q)`, `N2`: `18/24 (2/6 q)`, **`N3`: `24/24 (6/6 q)`**, **`N4`: `24/24 (6/6 q)`**.
- **Exact Stage-1 diagnostics (`96` plays):** `dory_1.0_4b` (`96/96` accepted, `100%` cite-first, `10` pact-mismatches flagged by `span_query_relevance_gate`, `87/96` post-hoc anchor hit, `59 ACTIVE / 37 VOID`); `nanbeige_4.2_3b` (`69/96` k3 → `86/96` k4, `50 → 61` evid-exact, `43 ACTIVE / 53 VOID`); `nanbeige_4.3_3b` (`34/96` k3 → `56/96` k4, `24 → 38` evid-exact, `41 ACTIVE / 55 VOID`).

## 4. Path to Clearing Wilson 95% LB `>= 0.70` (`CONSTELLATION-10` → `11`)

- `N3` (`6/6`) and `N4` (`6/6`, **`40/40` combined `C08`+`C09`**) are already solved at **`100%`**.
- **All `12` remaining misses in `selective_hybrid_dory_escalate_nb` sit in structured `N1` (`6`) and `N2` (`6`)** — proving why combining **Tier-0 open-world-gated `proof_carrying_n1n2` (`M05/M07`)** + **Tier-1 `Dory 1.0-4B` C08** + **Tier-2 selective `Nanbeige 4.2-3B k=4`** (dropping redundant `nanbeige_4.3_3b`!) is the concrete candidate to clear **all `5/5` hard gates (including `wilson_lb_070_ok`)** on fresh unseen prospective worlds while keeping `BLC-17` strictly sealed!
- **Next:** Run `CONSTELLATION-10` (multi-domain `U1` unfamiliar + `Annotation` provenance + `Doc` amendments + `Semantic-Bait` paraphrase, **including `basil_1b_tsd` block-diffusion cross-paradigm `rho`**), then `CONSTELLATION-11` (prospective certification of the pruned optimal hybrid architecture with open-world-gated Tier-0 + `Dory` + selective `Nanbeige 4.2`).
