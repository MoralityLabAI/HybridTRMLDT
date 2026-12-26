# CONSTELLATION-13: Typed Obligation/Authority Witness vs Old Gate vs Ungated Dory

**Experiment ID:** `CONSTELLATION-13`  
**Branch:** `research/constellation-13-typed-witness`  
**Stage 1 preregistration commit (pushed before live NPU):** `487fca076d1db7a2865ffc7f0ca9cba95fe0cd69`  
**Preserved C12 baseline (untouched):** `research/constellation-12-optimal-arch-live` @ `18b26f90c46738f1abd5b0de0835701fc0e24a6e`  
**Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), `0 MiB` discrete GPU VRAM, `0` training steps, `0` paid API calls, `transformer_parameters_removed = 0`, `is_measured_human_time = false`, `cohorts_pooled = false`, `composite_leaderboard_present = false`, `blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false`.

## Reproducibility Pins

- `cohort_manifest_sha256`: `d2a6f98e15b452d580eba17f754f6ae8e15a6995fbbc81c3c90dca4cc41001e6` (`seed_base = 97900000`, `104` fresh plays / `26` matched quads across `5` unpooled strata, `0` CSP or passage overlaps across ALL `10` prior/sealed cohorts incl. `blc17_sealed: 72` and `c12: 152` passages / `32` CSPs)
- `preregistration_sha256`: `7679984e7a42b6d59dd5e6fc6b3b2ef7dc9c7e94e4e479d65acca5c10ec15d1f`
- `receipts_jsonl_sha256`: `3c1596bc6a7ab05deb8ee89bfa36ab8df39b8c6384f42199849ad92ad460bf55`
- `summary_sha256`: `904294c29241f7de669ba2ff47214927bf012964e7be2799e93ee8a8936dce22`
- **Total live NPU runtime:** `4,479.771 s` (`74.7 min`, `0 MiB` GPU VRAM):
  - `dory_mode_a_c10` (`84` plays, legacy C10 `{evidence_ids, binding}`): `load = 12.767 s`, `gen = 1,020.539 s`
  - `dory_mode_b_witness` (`84` plays, typed witness JSON): `load = 6.467 s`, `gen = 1,351.764 s`
  - `nb42_mode_b_witness` (`72` plays, typed witness JSON; `0` `N4` fallbacks): `load = 330.980 s` *(one-time init outside per-play charged ms)*, `gen = 1,138.655 s`
  - `nb43_mode_b_witness` (`35` disagreements, typed witness JSON): `load = 39.031 s`, `gen = 574.710 s`

## What Changed in C13 (`constellation_13/typed_witness.py`)

Replaced both C12 genre-coupled verifier bugs with a pure-stdlib, zero-oracle typed witness DAG:

```json
{"obligation_id": "S#", "authority_ids": ["S#"], "authority_mode": "sole|delegated_conditional|co_equal|missing", "decision_ids": ["S#"], "verdict": "ACTIVE|VOID|ABSTAIN"}
```

1. **No Stagecraft `_STATUS_CUES` legal-verb requirement:** acceptance depends on closed span-ID validity + UTF-8 char-slice SHA-256 re-materialization, domain-general query anchor grounding (or Stagecraft target/pact consistency when Stagecraft anchors exist), and authority-to-decision actor graph connectivity (blocking unrelated noise lines and unauthorized rumor-only citations). Unseen decision verbs (`greenlit`, `turned down`, `held back`, `dropped`, `waived`, `barred`) never trigger lexical false vetoes.
2. **No fixed `k=3` / `len(spans)>=6` threshold:** uses role-bounded typed slots (`auth<=2`, `dec<=2`) plus strict anti-dump-all (`len(E) < len(spans)` for `>=4` spans), permitting legitimate 4-span proofs inside 5-span passages while strictly rejecting 5/5 dump-all spam.
3. **Anti-Goodhart multi-party integrity:** independently scans the passage for conditional delegation (requiring the countersigning actor even if the model claims `authority_mode="sole"`) and unresolved co-equal opposite-polarity orders (requiring `ABSTAIN` citing both competing orders even if the model claims `"sole"`).
4. **Preflight sanity:** `16/16` unit & replay tests pass; `0/72` canonical false vetoes on C13 (`72/72` under old gate) and `0/88` on C12 (`88/88` under old gate). Also fixed C12's `cited_ids` logging bug (`valid_evidence_ids` now recorded in every receipt).

## Headline Results (Strictly Unpooled Strata; Fresh Matched Quads)

*Note: `ungated_dory` reports raw `play_exact` / `q_raw` honestly with `proof_verified = false` on non-Tier-0 plays (`ev = 0/24` on open prose; `4/16` on `S5` from Tier-0b `CB24` hits). `old_gate_k_fix_modeA` was identical to `old_gate_dory_modeA` on every stratum because `_STATUS_CUES` blocked all open-domain citations before the `k` check. `wilson_lb_070_ok` fails on every arm because `n_quads = 4–6` (`6/6` LB `0.610 < 0.70`, `5/6` LB `0.436 < 0.70`, `4/4` LB `0.510 < 0.70`); these quads power paired mechanism comparisons, not `LB>=0.70` certification.*

### 1. Same-Output Gate Comparison (`Mode B` Dory — Zero Prompt Confound!) & End-to-End Controls

| Stratum (`n_p / n_q`) | Arm | Play Exact | Evid-Checked | `q_raw` | `q_ev` | False Vetoes (`FV \| raw_ok`) | Blocked Wrongs | Silent Wrongs | Charged Lat (`s`) | `C_hw` | `C` | Gates |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`S1_tier0_sanity`** (`16/4`) | All arms (`Tier-0a` M07) | `16/16 (1.000)` | `16/16 (1.000)` | `4/4` | `4/4` | `0 (0.00)` | `0` | `0` | `0.29` | `0.069` | `0.228` | `4/5` |
| **`S2_unfamiliar_freeform`** (`24/6`) | `ungated_dory_modeA` | `16/24 (0.667)` | `0/24 (0.000)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `8` | `223.57` | `2.817` | `3.317` | `3/5` |
| | `old_gate_dory_modeA` | `0/24 (0.000)` | `0/24 (0.000)` | `0/6` | `0/6` | **`16 (1.00)`** | `8` | `0` | `223.57` | `2.817` | `8.217` | `3/5` |
| | `ungated_dory_modeB` | **`21/24 (0.875)`** | `0/24 (0.000)` | **`4/6`** | `0/6` | `0 (0.00)` | `0` | `3` | `342.14` | `4.163` | `4.428` | `3/5` |
| | `old_gate_on_modeB_union` | `0/24 (0.000)` | `0/24 (0.000)` | `0/6` | `0/6` | **`21 (1.00)`** | `3` | `0` | `342.14` | `4.163` | `9.563` | `3/5` |
| | **`typed_witness_dory_modeB`** | **`17/24 (0.708)`** | **`17/24 (0.708)`** | `2/6` | **`2/6`** | **`4 (0.19)`** | `0` | `3` | **`342.15`** | `4.163` | `5.308` | `4/5` |
| | `typed_witness + nb42_rej_only` | **`18/24 (0.750)`** | **`18/24 (0.750)`** | `2/6` | **`2/6`** | **`0 (0.00)`** | `0` | `3` | `403.64` | `4.899` | `5.478` | `4/5` |
| | `typed_witness_selective` | **`18/24 (0.750)`** | **`18/24 (0.750)`** | `2/6` | **`2/6`** | `0 (0.00)` | `0` | `3` | `467.19` | `5.658` | `6.410` | `4/5` |
| | `typed_witness_lazy_hybrid` | `14/24 (0.583)` | `14/24 (0.583)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `3` | `890.05` | `10.735` | `12.194` | `4/5` |
| | `always_on_triad_majority` | `14/24 (0.583)` | `14/24 (0.583)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `3` | `1,087.24` | `13.095` | `14.554` | `4/5` |
| **`S3_semantic_bait_7span`** (`24/6`) | `ungated_dory_modeA` | **`20/24 (0.833)`** | `0/24 (0.000)` | **`3/6`** | `0/6` | `0 (0.00)` | `0` | `4` | `368.22` | `4.390` | `4.702` | `3/5` |
| | `old_gate_dory_modeA` | `0/24 (0.000)` | `0/24 (0.000)` | `0/6` | `0/6` | **`20 (1.00)`** | `4` | `0` | `368.22` | `4.390` | `9.790` | `3/5` |
| | `ungated_dory_modeB` | `15/24 (0.625)` | `0/24 (0.000)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `9` | `393.86` | `4.763` | `5.310` | `3/5` |
| | `old_gate_on_modeB_union` | `0/24 (0.000)` | `0/24 (0.000)` | `0/6` | `0/6` | **`15 (1.00)`** | `9` | `0` | `393.87` | `4.763` | `10.163` | `3/5` |
| | **`typed_witness_dory_modeB`** | **`15/24 (0.625)`** | **`15/24 (0.625)`** | `0/6` | `0/6` | **`0 (0.00)`** | `0` | `9` | **`393.88`** | `4.764` | `5.311` | `4/5` |
| | `typed_witness + nb42_rej_only` | `15/24 (0.625)` | `15/24 (0.625)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `9` | `393.88` | `4.764` | `5.311` | `4/5` |
| | `typed_witness_selective` | `12/24 (0.500)` | `12/24 (0.500)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `9` | `897.32` | `10.797` | `11.657` | `3/5` |
| | `typed_witness_lazy_hybrid` | `12/24 (0.500)` | `12/24 (0.500)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `9` | `897.32` | `10.797` | `11.657` | `3/5` |
| | `always_on_triad_majority` | `12/24 (0.500)` | `12/24 (0.500)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `9` | `1,193.11` | `14.337` | `15.198` | `3/5` |
| **`S4_multi_hop_implicit`** (`24/6`) | `ungated_dory_modeA` | `4/24 (0.167)` | `0/24 (0.000)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `20` | `239.16` | `3.015` | `4.077` | `2/5` |
| | `old_gate_dory_modeA` | `6/24 (0.250)` | `0/24 (0.000)` | `0/6` | `0/6` | **`4 (1.00)`** | `20` | `0` | `239.16` | `3.015` | `7.165` | `3/5` |
| | `ungated_dory_modeB` | `9/24 (0.375)` | `0/24 (0.000)` | `0/6` | `0/6` | `0 (0.00)` | `0` | `15` | `355.97` | `4.339` | `5.190` | `3/5` |
| | `old_gate_on_modeB_union` | `6/24 (0.250)` | `0/24 (0.000)` | `0/6` | `0/6` | **`9 (1.00)`** | `15` | `0` | `355.97` | `4.339` | `8.489` | `3/5` |
| | **`typed_witness_dory_modeB`** | `13/24 (0.542)` | **`7/24 (0.292)`** | `0/6` | `0/6` | **`2 (0.22)`** | `4` | `11` | `355.99` | `4.340` | `5.049` | `4/5` |
| | `typed_witness + nb42_rej_only` | `13/24 (0.542)` | `12/24 (0.500)` | `0/6` | `0/6` | `0 (0.00)` | `1` | `14` | `451.86` | `5.495` | `6.205` | `4/5` |
| | **`typed_witness_selective`** | **`24/24 (1.000)`** | **`23/24 (0.958)`** | **`6/6`** | **`5/6`** | **`0 (0.00)`** | `1` | `14` | **`1,019.35`** | `12.301` | `12.495` | `4/5` |
| | **`typed_witness_lazy_hybrid`** | **`24/24 (1.000)`** | **`23/24 (0.958)`** | **`6/6`** | **`5/6`** | **`0 (0.00)`** | `1` | `14` | `1,019.35` | `12.301` | `12.495` | `4/5` |
| | `always_on_triad_majority` | `24/24 (1.000)` | `23/24 (0.958)` | `6/6` | `5/6` | `0 (0.00)` | `1` | `14` | `1,134.38` | `13.678` | `13.872` | `4/5` |
| **`S5_n4_stagecraft_control`** (`16/4`) | `ungated_dory_modeA` | `16/16 (1.000)` | `4/16 (0.250)` | `4/4` | `0/4` | `0 (0.00)` | `0` | `0` | `190.06` | `3.473` | `3.598` | `3/5` |
| | **`old_gate_dory_modeA`** | **`16/16 (1.000)`** | **`16/16 (1.000)`** | **`4/4`** | **`4/4`** | `0 (0.00)` | `0` | `0` | **`190.06`** | `3.473` | `3.598` | `4/5` |
| | `old_gate_on_modeB_union` | `8/16 (0.500)` | `8/16 (0.500)` | `0/4` | `0/4` | `0 (0.00)` | `4` | `4` | `260.24` | `4.655` | `6.380` | `3/5` |
| | `typed_witness_dory_modeB` | `8/16 (0.500)` | `8/16 (0.500)` | `0/4` | `0/4` | `0 (0.00)` | `0` | `8` | `260.26` | `4.656` | `5.343` | `3/5` |

### 2. Paired Quad-Level Rescues & Exact Sign-Flip Tests (`5,000` Bootstrap Resamples)

- **`S2` (`typed_witness_dory_modeB` vs `old_gate_on_modeB_union`, exact same outputs):** **`+17` rescues / `0` regressions**, **`+0.708 [+0.500, +0.917] (6W/0L, p = 0.03125)`** | `q_ev`: `+0.333 [0.000, +0.667] (2W/0L)`.
- **`S3` (`typed_witness_dory_modeB` vs `old_gate_on_modeB_union`, exact same outputs):** **`+15` rescues / `0` regressions**, **`+0.625 [+0.542, +0.708] (6W/0L, p = 0.03125)`**.
- **`S4` (`typed_witness_dory_modeB` vs `old_gate_on_modeB_union`, exact same outputs):** **`+7` rescues / `0` regressions**, `+0.292 [+0.083, +0.542] (3W/0L, p = 0.25)`.
- **`S4` (`typed_witness_lazy_hybrid` vs `typed_witness_dory_modeB`):** **`+0.667 [+0.458, +0.875] (6W/0L, p = 0.03125)`**.
- **Total across all `72` hard open-domain plays (same Mode B Dory outputs):** **`0/72 → 39/72`**, false vetoes **`45/45 (100%) → 6/45 (13.3%)`**, **`+39` rescues / `0` regressions**, verifier CPU overhead **`<= 0.02 s` per stratum**.

### 3. Specialist Marginal Economics Under Mode B (Honest Reversal vs C12 Mode A!)

| Hard Stratum (`Mode B`) | `Dory` Typed Err | `NB4.2` Rescue \| Err | `NB4.2` Harm \| OK | `NB4.2` Net / 1k tok | `NB4.3` Maj3 \| Disagree | `NB4.3` Net / 1k tok | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| **`S2_unfamiliar_freeform_policy`** | `7/24` | `3/7 (42.9%)` | **`6/17 (35.3%)`** | **`-3 (-0.227)`** | `3/12 (25.0%)` | **`-3 (-0.447)`** | **Harmful** (`NB` collapsed to `ACTIVE`-heavy) |
| **`S3_semantic_bait_paraphrase`** | `9/24` | `1/9 (11.1%)` | **`4/15 (26.7%)`** | **`-3 (-0.207)`** | `1/6 (16.7%)` | **`-3 (-0.804)`** | **Harmful** (`NB4.2`: `12/12 ACTIVE, 0/12 VOID`!) |
| **`S4_multi_hop_implicit_conflict`** | `11/24` | **`11/11 (100%)`** | **`0/13 (0.0%)`** | **`+11 (+0.780)`** | **`17/17 (100%)`** | **`+11 (+1.083)`** | **Massive specialist win!** (`23/24`, `q_ev=5/6`) |

## Prospective Check of C12's Post-Hoc `S4` Hypothesis

C12's post-hoc `S4` recovery (`+25 pp`, `4/24 → 10/24`) is **exceeded prospectively** on fresh `C13` `S4` (`24p / 6q`), with an important attribution caveat:
- Under `old_gate` (`k_nb = 4 if n_spans >= 6 else 3`) on the **exact same** `C13` `S4` Mode B generations: `Dory = 0/24`, **`NB4.2` accepted = `0/24`** (`22` `dump_all_spam_exceeds_max_cited_ids`, `2` `legacy_boolean_contract_cannot_certify_abstain`).
- Under `typed_witness`: `Dory = 7/24` (`29.2%`), **`NB4.2` = `23/24` (`95.8%`, `23/24` accepted — only `Q01__reordered__primary` missed `ABSTAIN` and was caught by `unresolved_coequal_conflict_requires_abstain`!)**, **`NB4.3` = `17/17` raw correct** (`11/11` `ACTIVE` accepted; `6/6` `ABSTAIN` rejected for `dump_all_spam_all_passage_spans` because `NB4.3` included the clerk note), and **`Maj3` = `23/24` evid-checked (`q_raw = 6/6`, `q_ev = 5/6`)**!
- **Attribution caveat:** `NB4.2`/`NB4.3` were run only in Mode B on `C13` (not Mode A), so `S4`'s leap reflects **both** removing the verifier cap/cue contract **and** Mode B's explicit typed witness roles (`delegated_conditional` / `co_equal` / `ABSTAIN`).

## Crucial Honest Negative Finding: Prompt-Label Polarity Shift Under Mode B

Switching Dory/Nanbeige from Mode A's boolean `{"binding": true/false}` to Mode B's string `{"verdict": "ACTIVE|VOID|ABSTAIN"}` produced **severe, systematic class collapse** on non-`S4` strata:
- **`S5` `N4` (`Dory`):** Mode A = **`16/16 (8/8 ACTIVE, 4/4 VOID)`** vs Mode B = **`8/16 (0/8 ACTIVE, 4/4 VOID)`** (every single `ACTIVE` flipped to `"VOID"`!).
- **`S3` semantic bait:** Mode A `Dory` raw = **`20/24 (10/12 ACTIVE, 10/12 VOID)`** vs Mode B `Dory` `15/24 (11/12 ACTIVE, 4/12 VOID)`, Mode B `NB4.2` `12/24 (12/12 ACTIVE, 0/12 VOID, 1 ABSTAIN)`, Mode B `NB4.3` `1/6 (6/6 ACTIVE, 0/5 VOID)`.
- **`S2` freeform:** Mode B **helped** `Dory` (`16/24 → 21/24` raw, `17/24` evid-checked), while Mode B `NB4.2` shifted `ACTIVE`-heavy (`12/12 ACTIVE, 2/12 VOID, 3 ABSTAIN`).
- **Two tiny verifier refinements identified for C14 (NOT retroactively applied to C13!):**
  1. `S4` Dory emitted `authority_ids: ["S1","S3","S4"]` with valid union `['S2','S1','S3','S4']` (`4 < 5` spans!) on `3` plays (incl. `2` correct `ABSTAIN`s) — rejected strictly by `len(authority_ids) <= 2` (`exceeds_role_bounded_support_budget`).
  2. `S2` Dory emitted `obligation_id: "S1"` (charter) instead of `"S3"` (decision) on `4` plays (`obligation_not_grounded_in_query`), all `4` raw-correct.

## Architectural Takeaway for C14 (Decoupled Witness + Selective Routing)

1. **Keep the typed obligation/authority verifier** — same-output proof eliminated `39/45` (`86.7%`) of C12's false vetoes with `0` regressions and `<= 0.02s` CPU overhead while catching genuine co-equal deadlocks (`NB4.2`'s only `S4` miss) and `NB4.3`'s `6/6` `5/5` dump-all bloat.
2. **Decouple decision head/prompt from string labels:** on single-authority `S2`/`S3`/`S5`, use `binding: true/false` (retaining `Dory`'s `16/16` `S5` and `20/24` `S3`!) with typed span-ID slots; reserve explicit `ACTIVE|VOID|ABSTAIN` typed witnesses (and `NB4.2` + lazy `NB4.3`) for **multi-party / delegation / co-equal** routing (`S4`), where `NB` earns `+0.780` to `+1.083` net plays per 1k tokens (`23/24`, `q_ev=5/6`)!
3. **Never blindly run `NB` under Mode B on `S2`/`S3`** — reject-only `NB4.2` beat all-open `NB` on both `S2` (`18/24` at `403.6s` vs `14/24` at `890.1s`) and `S3` (`15/24` at `393.9s` vs `12/24` at `897.3s`).

## Figure

![CONSTELLATION-13 Typed Obligation/Authority Witness vs Old Gate vs Ungated Dory](fixtures/constellation_13/figures/fig1_c13_typed_witness_vs_old_gate.png)

## Disclaimers & Governance Seals

- `c12_preserved_untouched = true` (`18b26f90c46738f1abd5b0de0835701fc0e24a6e`).
- `is_measured_human_time = false` (`C` uses modeled review proxies; `C_hw_only` and `total_charged_latency_s` report hardware cost/latency).
- `transformer_parameters_removed = 0`.
- `cohorts_pooled = false`, `composite_leaderboard_present = false`.
- `blc17_sealed_reserve_evaluated = false`, `blc17_unsealing_authorized = false`.
