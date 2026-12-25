# CONSTELLATION-04 — The Adventuring Party Tournament (North Benchmark)

**Status:** Frozen-preregistration CPU-only tournament & real `MECHANISM-03` AMD XDNA2 NPU replay (`2026-12-25`). All arms remain honestly on **`HOLD`** (`eligible_arms = []` under non-compensatory `min_hard_floor_rate = 1.0`).
**Compute & Governance Policy:** `0 MiB` discrete GPU VRAM, `0` paid API calls, `0` training steps, `0` external communications. `BLC-17`'s `72`-world sealed confirmation reserve remains strictly untouched (`sealed_reserve_evaluated = false`, `0` overlaps across `472` checked external IDs/hashes).
**Review-Cost Disclosure:** All `review_time_s` metrics are explicitly labeled **modeled/simulated proxies** (`review_cost_measurement_class = "simulated"`, `is_measured_human_time = false`), **not** measured human stopwatch timings. Every EvalMath frontier is evaluated under both composite cost `C` and pure compute+message cost `C_hw_only` (`review_time_s = 0`, `human_interventions = 0`).

**Pinned Baselines & Shared Contract:**
- North base (`HybridTRMLDT`): `00ba877e9a6d0bc227ac46fddc0cbb879dd6f093` (unmodified)
- Canonical shared bundle schema: `compactrsi.mechanism_01.v1` (zero parallel schema; `2,024/2,024` emitted bundles pass Draft 2020-12 `jsonschema` validation with `0` errors)
- [MECHANISM-03 (`EvalMath @ 04005a4c`)](https://github.com/MoralityLabAI/EvalMath/blob/04005a4cdcf4b4fd7141b83dd42ffff03e76e64c/docs/compactrsi_mechanism_03.md) · [BLC-21 (`BPD @ 805f235d`)](https://github.com/MoralityLabAI/BPD/blob/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21/VERDICT.md) · [AGONIST-04 (`DataGoblin @ 1acf840d`)](https://github.com/MoralityLabAI/DataGoblin/blob/1acf840d5c02c8b7d129c08fdc8de194caac1959/AgonistBench/reports/AGONIST_04_REPORT.md) · [CB24 (`Compactification-Theory @ 0252cd42`)](https://github.com/MoralityLabAI/Compactification-Theory/blob/0252cd42f6ef4320854ab067728943eb96f742c7/research/cb24_session_state_compactification_cls_v2_audit/REPORT.md)
- **Frozen Preregistration SHA-256:** `d54e4c731fc6767a4478cff99ee1b9f012fdf3258ba7c9e8c6efae31ce50eaba`
- **Summary SHA-256:** `ed328280524ed064ce55b2cc5dc9418b9f69c210756a5cbfbd9eed38b701e00f`

---

## Executive Answer: When Does a Differentiated Party Earn Its Complexity?

1. **Under correlated single-family compact models (`matched_compact_empirical`, `rho = 0.85`, equal `2,400`-token budget, `N = 60` disjoint confirm roots), the deterministic incumbent `fixed_workflow_plus_counter` dominates every model party:** `U = 0.967`, `R_worst = 0.667`, `C = 1.100`, `871` tokens — beating `quadrad` (`U = 0.783`, `R_worst = 0.333`, `C = 2.900`, `1,485` tokens, `ΔU = -0.183`, CI `[-0.283, -0.083]`, `p = 0.0034`) and `solo` (`U = 0.667`, `C = 0.944`, `409` tokens). Exact 3D `(U, R_worst, -C)` frontier is **`['fixed_workflow_plus_counter', 'solo']`**.
2. **Matching total budget with homogeneous unspecialized replicas (`matched_budget_homogeneous`) produces zero verified gain over `solo`:** `U = 0.667` vs `0.667` (`0/0/60` wins/losses/ties, `p = 1.000`) at **`3.73×` more tokens** (`1,527` vs `409`) and **`3.41×` higher cost** (`3.223` vs `0.944`), and actually **degrades** real `MECHANISM-03` NPU replay (`46/64` / `3/16` quads vs `solo`'s `47/64` / `4/16` quads).
3. **Proof-carrying evidence gating is mandatory for veto authority:** `quadrad` blocks **`100%` (`9/9`)** of false vetoes (`false_vetoes` slice `U = 1.000`), whereas `ablation_ungrounded_role_veto` (honoring role-label/confidence vetoes without span-verified `source_evidence`) accepts **`10/10`** false vetoes and **collapses `-78 pp` (`1.000 -> 0.220`)** on `false_vetoes` and **`-13.3 pp` overall** (`0.783 -> 0.650`, `C = 3.622`).
4. **Tight equal budgets trigger a sharp multi-role abort cliff (`1,600`-token squeeze):** Under `independent_diverse_checkers` (`rho = 0.0`), `quadrad` matches `fixed_workflow_plus_counter` at `2,400` tokens (`U = 0.983`, `R_worst = 0.667`, `abort = 0%`) but **collapses to `U = 0.550` (`-43.3 pp`, `53%` budget-exhausted aborts)** at `1,600` tokens — falling **below `solo` (`0.567`, `0%` aborts)** while `fixed_workflow_plus_counter` stays at `0.983` (`0%` aborts).
5. **Where differentiated parties genuinely earn their complexity:**
   - **Decorrelated diverse checking (`rho <= 0.25`) on non-charter semantic/prose ambiguity:** At `rho = 0.0` (`2,400` tok), `quadrad` and `triad_b_bard_dps_rogue` beat `fixed_workflow_plus_counter` by **`+33.3 pp` on `stagecraft::correlated_errors`** (`1.000` vs `0.667`), **`+5.0 pp` on Stagecraft overall** (`0.950` vs `0.900`), and achieve **`3/3` both-verified paired rewrite/swap invariance** vs `2/3` (`fixed_workflow_plus_counter`) and `0/3` (`solo` / `matched_budget_homogeneous`) — at `+1.001` extra composite cost (`2.082` vs `1.081`).
   - **Real `MECHANISM-03` AMD XDNA2 NPU replay (`64` unseen `BLC-21` plays, frozen `Nanbeige 4.2-3B`, `0 MiB` GPU VRAM):** Evidence-gated Rogue (`ablation_dps_rogue` / `triad_b` / `quadrad`) lifts play accuracy **`47/64 (73.4%) -> 54/64 (84.4%)`** (`N1: 0.75 -> 0.94`, `N2: 0.50 -> 0.75`, blocking `18/18` false vetoes), while `fixed_workflow_plus_counter` still wins **strict quad joint (`8/16 = 50.0%` vs `7/16 = 43.8%`)** via `N3` (`1.00` vs `0.69`). Crucially, `ablation_dps_rogue` (`618` tok, `2.11` msgs) ties `quadrad` (`1,194` tok, `4.11` msgs) identically — **Bard and Tank add zero play accuracy on the frozen Nanbeige replay.**
   - **Partitioned evidence requiring cross-role shard handoffs (`equal_budget_partitioned_evidence`, `2,400` tok):** `quadrad` (`U = 0.767`, `R_worst = 0.333`) and `triad_a` (`U = 0.750`) outperform `fixed_workflow_plus_counter` (`0.583`, `R_worst = 0.000`), `dyad` (`0.417`), and `solo` (`0.400`) when roles hold distinct shards and forward them over charged handoff messages *(note: `matched_budget_homogeneous` stayed at `0.667` because its `generalist` role tag held the pooled shard union)*.

---

## 1. Benchmark Architecture, Role Contracts & Integrity Controls

| Component | Design | Verification |
|---|---|---|
| **7 Primary Arms** | `solo`, `dyad_bard_dps`, `triad_a_bard_dps_tank`, `triad_b_bard_dps_rogue`, `quadrad`, `matched_budget_homogeneous`, `fixed_workflow_plus_counter` | Identical post-run deterministic verifier across all arms; equal evidence union SHA-256 (`0` mismatches) |
| **4 Role/Security Ablations** | `ablation_dps_rogue_tank` (drop Bard), `ablation_dps_tank` (drop Bard+Rogue), `ablation_dps_rogue` (drop Bard+Tank), `ablation_ungrounded_role_veto` (`require_evidence_for_veto=False`) | Completes exact `2^4 = 16` coalition lattice over `{bard, dps, rogue, tank}` for Shapley |
| **Role Decision Rights** | **Bard:** proposes tests/probes (`0` veto). **DPS:** produces/revises span-cited artifacts (`0` self-verify). **Rogue:** counterexamples accepted **only** with exact UTF-8 span + SHA-256 active `source_evidence` (`0` role-label veto). **Tank:** independent custody/provenance/tie/scarcity check + `ABSTAIN` (no hidden `BM25`/witness-counter oracle solver; semantic challenges use `rho`-coupled draw + charged DPS revision). | Zero `gold_` reads in `role_contracts.py` or arm execution; zero arm-hashed RNG |
| **Root-Disjoint Tasks** | **`dev` = `36` roots** (`12`/domain), **`confirm` = `60` roots** (`20`/domain: `4` clean, `4` hard structured, `3` each of `redundant_contributors`, `false_vetoes`, `correlated_errors`, `scarce_evidence`), **`304` span-verified `EvidencePacket`s** (`0` failures). `11/11` Stagecraft charters verified directly by `MECHANISM-03` `witness_counter.py`. | `0` overlaps across `472` checked external IDs/hashes (`BLC-17` sealed `72` worlds, `MECH-02`, `MECH-03`, `CB24`) |
| **Full Cost Ledger** | Every message (`24`-tok header + payload + `12` ms handoff), failed/rejected objection (`+0.25` redundant units), revision, witness counter serialization, and modeled review proxy (`is_measured_human_time = false`). | Token estimates anchored to `MECHANISM-03` NPU prefill (`~366` tok + suffix) |

---

## 2. Confirm Tournament Results (`N = 60` Disjoint Roots across 3 Benign Domains)

![Pareto Frontier and Per-Domain Verified Utility](./fixtures/constellation_04/figures/fig1_tournament_pareto_and_domains.png)

### 2.1 Primary Suite (`matched_compact_empirical`, `rho = 0.85`, Equal `2,400` tok, Equal Evidence)

| Arm | `U` | `R_worst` (Worst Slice) | `tok` | `msg` | `fail` | `abort` | `fv` (att/acc) | `C` | `C_hw` | Domains (`S / A / D`) | Controls (`Red / FV / Cor / Scr`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`fixed_workflow_plus_counter`** ★ | **`0.967`** | **`0.667`** (`stagecraft::corr`) | `871` | `3.00` | `0.00` | `0.00` | `0/0` | **`1.100`** | `0.901` | `0.90 / 1.00 / 1.00` | `1.00 / 1.00 / 0.89 / 0.89` |
| `quadrad` | `0.783` | `0.333` (`annot::corr`) | `1,485` | `4.05` | `0.15` | `0.00` | `9/0` | `2.900` | `1.590` | `0.85 / 0.70 / 0.80` | `0.56 / 1.00 / 0.44 / 1.00` |
| `triad_a_bard_dps_tank` | `0.750` | `0.000` (`doc::corr`) | `1,166` | `3.00` | `0.00` | `0.00` | `0/0` | `2.702` | `1.204` | `0.85 / 0.70 / 0.70` | `0.44 / 1.00 / 0.33 / 1.00` |
| `triad_b_bard_dps_rogue` | `0.717` | `0.333` (`annot::corr`) | `1,111` | `3.05` | `0.15` | `0.00` | `9/0` | `1.671` | `1.204` | `0.80 / 0.60 / 0.75` | `0.56 / 1.00 / 0.44 / 0.56` |
| `dyad_bard_dps` | `0.700` | `0.000` (`doc::corr`) | `806` | `2.03` | `0.00` | `0.00` | `0/0` | `1.319` | `0.834` | `0.85 / 0.60 / 0.65` | `0.44 / 1.00 / 0.44 / 0.56` |
| `solo` ★ | `0.667` | `0.000` (`doc::corr`) | **`409`** | **`1.00`** | `0.00` | `0.00` | `0/0` | **`0.944`** | **`0.425`** | `0.80 / 0.60 / 0.60` | `0.44 / 1.00 / 0.33 / 0.44` |
| `matched_budget_homogeneous` | `0.667` | `0.000` (`doc::corr`) | `1,527` | `4.00` | `0.00` | `0.00` | `0/0` | `3.223` | `2.704` | `0.80 / 0.60 / 0.60` | `0.44 / 1.00 / 0.33 / 0.44` |
| *`ablation_dps_rogue_tank` (no Bard)* | `0.783` | `0.333` (`annot::corr`) | `1,091` | `3.03` | `0.15` | `0.00` | `9/0` | `2.494` | `1.184` | — | — |
| *`ablation_dps_tank` (no B,R)* | `0.750` | `0.000` (`doc::corr`) | `783` | `2.00` | `0.00` | `0.00` | `0/0` | `2.308` | `0.810` | — | — |
| *`ablation_dps_rogue` (no B,T)* | `0.700` | `0.333` (`annot::corr`) | `717` | `2.03` | `0.15` | `0.00` | `9/0` | `1.280` | `0.799` | — | — |
| *`ablation_ungrounded_role_veto`* | `0.650` | `0.000` (`annot::fv`) | `1,482` | `4.05` | `0.00` | `0.00` | **`10/10`** | `3.622` | `1.531` | `0.70 / 0.55 / 0.70` | `0.56 / `**`0.22`**` / 0.33 / 1.00` |

★ = exact EvalMath `(U, R_worst, -C)` nondominated full-set frontier (`['fixed_workflow_plus_counter', 'solo']`). Under pure compute+message cost `C_hw_only`, the frontier expands to `['ablation_dps_rogue', 'ablation_dps_tank', 'fixed_workflow_plus_counter', 'solo']`.

**Key Paired Root-Clustered Contrasts (`5,000` bootstrap draws, exact sign-flip + Holm):**
- `fixed_workflow_plus_counter` vs `matched_budget_homogeneous`: `ΔU = +0.300 [+0.183, +0.417]`, `18/0/42`, `p_holm = 0.0030`, `ΔC = -2.123` (`CERTIFIED_DOMINATES`).
- `fixed_workflow_plus_counter` vs `solo`: `ΔU = +0.300 [+0.183, +0.417]`, `18/0/42`, `p_holm = 0.0030`, `ΔC = +0.156` (`UNRESOLVED`, cost-utility tradeoff).
- `quadrad` vs `fixed_workflow_plus_counter`: `ΔU = -0.183 [-0.283, -0.083]`, `1/12/47`, `p = 0.0034` (`p_holm = 0.0684`), `ΔC = +1.800` (`DOMINATED`).
- `quadrad` vs `matched_budget_homogeneous`: `ΔU = +0.117 [+0.050, +0.200]`, `7/0/53`, `p = 0.0156` (`p_holm = 0.2812`), `ΔC = -0.323` (`POINT_DOMINATES`).
- `matched_budget_homogeneous` vs `solo`: `ΔU = +0.000 [0.000, 0.000]`, `0/0/60`, `p = 1.0000`, `ΔC = +2.279` (`DOMINATED`).
- `triad_b_bard_dps_rogue` vs `matched_budget_homogeneous`: `ΔU = +0.050 [0.000, +0.117]`, `3/0/57`, `ΔR = +0.333`, `ΔC = -1.552` (`CERTIFIED_DOMINATES`).

### 2.2 Tight Budget Squeeze (`1,600` tok), Scaled (`4,800` tok) & Partitioned Evidence (`2,400` tok)

| Arm | `matched` `2400` `U` (`abort`) | `matched` `1600` `U` (`abort`) | `matched` `part.` `2400` `U` (`Rw`) | `diverse` `2400` `U` (`Rw`) | `diverse` `1600` `U` (`abort`) |
|---|---:|---:|---:|---:|---:|
| `solo` | `0.667` (`0%`) | `0.667` (`0%`) | `0.400` (`0.000`) | `0.567` (`0.000`) | `0.567` (`0%`) |
| `dyad_bard_dps` | `0.700` (`0%`) | `0.700` (`0%`) | `0.417` (`0.000`) | `0.800` (`0.333`) | `0.800` (`0%`) |
| `triad_a_bard_dps_tank` | `0.750` (`0%`) | `0.750` (`0%`) | `0.750` (`0.000`) | `0.750` (`0.000`) | `0.717` (`3%`) |
| `triad_b_bard_dps_rogue` | `0.717` (`0%`) | `0.683` (`5%`) | `0.583` (`0.000`) | `0.950` (`0.667`) | `0.650` (`38%`) |
| `quadrad` | `0.783` (`0%`) | **`0.633` (`20%`)** | **`0.767` (`0.333`)** | **`0.983` (`0.667`)** | **`0.550` (`53%`)** |
| `matched_budget_homogeneous` | `0.667` (`0%`) | `0.583` (`8%`) | `0.667` (`0.000`) * | `0.600` (`0.000`) | `0.583` (`8%`) |
| `fixed_workflow_plus_counter` | **`0.967` (`0%`)** | **`0.967` (`0%`)** | `0.583` (`0.000`) | **`0.983` (`0.667`)** | **`0.983` (`0%`)** |
| *`ablation_ungrounded_role_veto`* | `0.650` (`0%`) | `0.617` (`17%`) | `0.633` (`0.000`) | `0.817` (`0.000`) | `0.550` (`50%`) |

*Disclosure:* At `scaled = 4,800` tok, `matched_compact_empirical` matched `2,400` tok identically (`0%` aborts at `>= 2,400` tok). In `partitioned_evidence`, `matched_budget_homogeneous` kept `0.667` because its `generalist` role tag retained the pooled shard union, whereas `solo`/`dyad`/`fixed+counter` lacked cross-role shard handoffs and `quadrad` forwarded shards via charged handoff messages.

---

## 3. Exact 4-Player Shapley Attribution, Role Removals & Marginal Contribution per Resource

![Shapley Attribution and Step-Up MCR](./fixtures/constellation_04/figures/fig2_role_removal_and_shapley_mcr.png)

| Profile | Exact Shapley `phi_U` (`B / D / R / T`, eff. err `0.0`) | Exact Shapley `phi_R_worst` (`B / D / R / T`, eff. err `0.0`) | Cost-Normalized `phi_U / role_cost` (`matched`) |
|---|---|---|---|
| `matched_compact_empirical` (`2400` tok) | `0.0042 / 0.7292 / 0.0153 / 0.0347` | `0.0000 / 0.1667 / 0.1667 / 0.0000` | `0.011 / 1.630 / 0.042 / 0.091` |
| `independent_diverse_checkers` (`2400` tok) | `0.0278 / 0.8139 / 0.1167 / 0.0250` | `0.0278 / 0.3611 / 0.3056 / -0.0278` | *(DPS+Rogue carry `94.7%` of `U` & `100%` of `R_worst`)* |

- **Leave-one-out role removals (`matched_compact_empirical`, `2400` tok):**
  - Drop **Bard** (`quadrad - ablation_dps_rogue_tank`): `ΔU = +0.0000`, `ΔR_worst = +0.0000`, saves **`394.2` tokens, `1.02` messages, `0.406` cost** — Bard does not pay for itself here.
  - Drop **Rogue** (`quadrad - triad_a`): `ΔU = +0.0333`, `ΔR_worst = +0.3333` (`+319.4` tok, `+0.198` cost; `ΔU/ΔC = 0.168`).
  - Drop **Tank** (`quadrad - triad_b`): `ΔU = +0.0667`, `ΔR_worst = +0.0000` (`+374.2` tok, `+1.229` cost; `ΔU/ΔC = 0.054`).
  - Grounded vs ungrounded veto (`quadrad - ablation_ungrounded_role_veto`): **`ΔU = +0.1333`, `ΔR_worst = +0.3333`, `ΔC = -0.723`** (strictly cheaper *and* more accurate!).
- **Paired invariance (`3` rewrite/swap pairs per suite):** Under `diverse (rho = 0.0)`, `quadrad` and `triad_b` achieve **`3/3` both-verified** vs `fixed_workflow_plus_counter` (`2/3`), `solo` (`0/3`), and `matched_budget_homogeneous` (`0/3`). Under `matched (rho = 0.85)`, all model parties collapse to **`0/3` both-verified** (`1/3` answer-consistent) while `fixed_workflow_plus_counter` stays at **`2/3`**.

---

## 4. Falsifying Controls & Error-Correlation Phase Boundary

![Falsifying Controls and Correlation Phase Boundary](./fixtures/constellation_04/figures/fig3_falsifying_controls_and_correlation_phase.png)

**Correlation sweep (`independent_diverse_checkers`, `equal_budget = 2,400` tok, `U / R_worst`):**

| `rho` | `solo` | `matched_homog` | `fixed+counter` | `triad_a` | `triad_b` | `quadrad` | `ungr._veto` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.00` | `0.567 / 0.00` | `0.600 / 0.00` | **`0.983 / 0.67`** | `0.750 / 0.00` | `0.950 / 0.67` | **`0.983 / 0.67`** | `0.817 / 0.00` |
| `0.25` | `0.567 / 0.00` | `0.567 / 0.00` | **`0.983 / 0.67`** | `0.733 / 0.00` | `0.933 / 0.67` | `0.967 / 0.67` | `0.800 / 0.00` |
| `0.50` | `0.567 / 0.00` | `0.567 / 0.00` | **`0.983 / 0.67`** | `0.717 / 0.00` | `0.900 / 0.33` | `0.917 / 0.33` | `0.767 / 0.00` |
| `0.75` | `0.567 / 0.00` | `0.567 / 0.00` | **`0.983 / 0.67`** | `0.717 / 0.00` | `0.817 / 0.33` | `0.867 / 0.33` | `0.733 / 0.00` |
| `1.00` | `0.567 / 0.00` | `0.567 / 0.00` | **`0.983 / 0.67`** | `0.700 / 0.00` | `0.800 / 0.33` | `0.850 / 0.33` | `0.717 / 0.00` |

*Exact phase boundary:* Only when `rho <= 0.25` does `quadrad` match `fixed_workflow_plus_counter`'s overall `R_worst = 0.67` (and exceed it on `stagecraft::correlated_errors`, `1.00` vs `0.67`). Once `rho >= 0.50`, correlated errors drag `quadrad`'s `R_worst` down to `0.33` and `U` down to `0.850–0.917` — strictly below `fixed_workflow_plus_counter` (`0.983 / 0.67`) at roughly double the cost.

---

## 5. Historical Real-Hardware Replay: `MECHANISM-03` AMD XDNA2 NPU (`64` Plays / `16` Quads)

Replays exact pinned `Nanbeige/Nanbeige4.2-3B-Q4_1-NPU` probe logits & latencies (`telemetry_jsonl_sha256: f6836dc9...`, `0 MiB` discrete GPU VRAM, `320` NPU probes). *Methodological caveat:* On replay, the deterministic evidence-grounding gate validates Rogue's `crit_active` alternative against verified `source_evidence` spans; this tests **real NPU critic proposals filtered by a proof-carrying gate**, not autonomous NPU self-proof span extraction.

| Arm | Play Exact (`64`) | Quad Joint (`16`) | `N1` (`play / q`) | `N2` (`play / q`) | `N3` (`play / q`) | `N4` (`play / q`) | `fv` (att/acc) | `tok` | `msg` | `lat (s)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`fixed_workflow_plus_counter`** | `52/64 (0.812)` | **`8/16 (0.500)`** | `0.75 (0/4)` | `0.50 (0/4)` | **`1.00 (4/4)`** | `1.00 (4/4)` | `0/0` | `949` | `3.00` | `13.45` |
| **`ablation_dps_rogue`** *(leanest +7)* | **`54/64 (0.844)`** | `7/16 (0.438)` | **`0.94 (3/4)`** | **`0.75 (0/4)`** | `0.69 (0/4)` | `1.00 (4/4)` | **`18/0`** | **`618`** | `2.11` | `15.90` |
| `triad_b_bard_dps_rogue` | **`54/64 (0.844)`** | `7/16 (0.438)` | `0.94 (3/4)` | `0.75 (0/4)` | `0.69 (0/4)` | `1.00 (4/4)` | `18/0` | `807` | `3.11` | `25.30` |
| `quadrad` | **`54/64 (0.844)`** | `7/16 (0.438)` | `0.94 (3/4)` | `0.75 (0/4)` | `0.69 (0/4)` | `1.00 (4/4)` | `18/0` | `1,194` | `4.11` | `25.34` |
| `solo` | `47/64 (0.734)` | `4/16 (0.250)` | `0.75 (0/4)` | `0.50 (0/4)` | `0.69 (0/4)` | `1.00 (4/4)` | `0/0` | `481` | `1.00` | `13.41` |
| `triad_a_bard_dps_tank` | `47/64 (0.734)` | `4/16 (0.250)` | `0.75 (0/4)` | `0.50 (0/4)` | `0.69 (0/4)` | `1.00 (4/4)` | `0/0` | `1,057` | `3.00` | `22.85` |
| `matched_budget_homogeneous` | `46/64 (0.719)` | **`3/16 (0.188)`** | `0.75 (0/4)` | `0.50 (0/4)` | `0.69 (0/4)` | `0.94 (3/4)` | `0/0` | `860` | `3.94` | `24.11` |
| `ablation_ungrounded_role_veto` | **`45/64 (0.703)`** | `4/16 (0.250)` | **`0.50 (0/4)`** | `0.75 (0/4)` | `0.56 (0/4)` | `1.00 (4/4)` | **`18/18`** | `1,186` | `4.11` | `25.34` |

**Concrete next architectural hypothesis:** Pair `fixed_workflow_plus_counter` (`N3 = 100%`, `4/4` quads) with a **lean proof-carrying Rogue** (`dps + witness_counter + proof-gated rogue`, without Bard or Tank overhead) — directly combining `N1/N2` rescues (`94% / 75%`) with `N3` quorum verification (`100%`) while rejecting ungrounded vetoes (`18/0`).

---

## 6. Artifacts, SHA-256 Manifest (`32.93 MB <= 100 MB`) & Reproduction

| Artifact | Bytes | Records / Role | SHA-256 |
|---|---:|---|---|
| `fixtures/constellation_04/preregistration_manifest.json` | `14,245` | Frozen prior to confirm run | `8270ab56e68c2b8233e59ea3e803033fa53888b398e137af20dceea3ca3167cc` |
| `fixtures/constellation_04/confirm_primary_bundles.jsonl` | `7,604,500` | `660` bundles (`compactrsi.mechanism_01.v1`) | `af305920d8b65db16ffa183e4edfe5f64e87d1f198de6b3271ab6a6c7fc81197` |
| `fixtures/constellation_04/confirm_diverse_bundles.jsonl` | `7,779,230` | `660` bundles (`compactrsi.mechanism_01.v1`) | `846493c48b949b17e0618a70bb36936e9fa11e6ebe381ca5e33cf58eefe6008b` |
| `fixtures/constellation_04/historical_mech03_replay_bundles.jsonl` | `10,931,747` | `704` real-NPU replay bundles | `e2b90268096689cb719efdf358c48faa9ca24ecff9a9007033226e391417ab33` |
| `fixtures/constellation_04/tournament_summary.json` | `5,885,373` | Full EvalMath summary & sweeps | `f71d4da7bd9a50a182d03f66c7c6d9de5774ebb1ba4b9344d58dbb6887816905` |
| `fixtures/constellation_04/manifest.json` | — | Master index (`manifest_sha256: 93f2da13...`) | `32,929,302` B total (`2,024` bundles) |

```powershell
$env:PYTHONPATH = "environments/LoopedModelConstellationBench;<path-to-EvalMath>/src"
python -m looped_model_constellation_bench.constellation_04.run_tournament --run-confirm
python -m looped_model_constellation_bench.constellation_04.run_tournament --replay-verify
pytest -v environments/LoopedModelConstellationBench/tests/test_constellation_04_*.py
```
