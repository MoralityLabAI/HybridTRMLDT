# CONSTELLATION-08 — De-Anchored Cite-Then-Decide & Two-Stage Calibrated Verdict on Live AMD XDNA2 NPU

**Verdict: `HOLD`** (massive, verified breakthrough on the reused `C05` 16-quad / 64-play panel, held at `HOLD` strictly because `C05`'s 16 quads are reused across `C05–C08` and `fixed_dory_ctd_plus_counter_strict` is a post-hoc exploratory finding requiring fresh prospective quads in `CONSTELLATION-09`).

**Headline results (`0 MiB` discrete GPU VRAM, `0` training, `0` paid API calls, `BLC-17` 72-world reserve untouched):**
1. **De-anchoring + cite-then-decide + balanced criteria completely cured `C07`'s `["S2","S6"]` priming AND `VOID` prior collapse on both 3B–4B models:**
   - `dory_1.0_4b`: `31/64 (0.484)` → **`50/64 (0.781, +29.7 pp)`** strict evidence-checked (`64/64` accepted, **`100%` cite-first**, `28 VOID / 36 ACTIVE`, **`N2: 15/16 = 93.8%`**, **`N4: 16/16 = 100.0%`**, post-hoc anchor hit **`59/64 = 92.2%`** with `N2/N3/N4 = 100%`).
   - `nanbeige_4.2_3b`: `60/4 VOID/ACTIVE` → **`36/28 VOID/ACTIVE`**, `49/64 ('S2','S6')` priming → **`25` unique tuples / `3.02` bits entropy** (top tuple `S5,S8,S9`: `6/64`), raw acc `0.562 → 0.719 (+15.6 pp)`, **`N4: 16/16 = 100.0%`** raw exact!
2. **Preregistered `fixed_ctd_plus_counter_raw` knocked `C06 Raw` off the exact 3D frontier (`C`):** **`53/64 (0.828)`** play, **`10/16 (0.625)` strict 16-quad joint** (`+6/0/10, p = 0.0312` vs `C07 Strict`; `+5/0/11, p = 0.0625` vs `C06 Raw`; `C = 4.532`).
3. **Preregistered `lean_ctd_counter_dory_strict_proof` (100% evidence-checked, zero oracle):** **`52/64 (0.812)`** play & evidence-checked exact, **`8/16 (0.500)`** strict quad & evid-joint (`N3: 4/4, N4: 4/4`, up from `4/16` in `C07` and `5/16` in `C05`/`C06`).
4. **Post-hoc exploratory diagnostic `fixed_dory_ctd_plus_counter_strict` (NOT in preregistered arms):** **`57/64 (0.891)`** play & strict evidence-checked exact, **`11/16 (0.688)`** strict quad & evid-joint (`N1: 10/16 (0/4 q)`, `N2: 15/16 (3/4 q)`, `N3: 16/16 (4/4 q)`, `N4: 16/16 (4/4 q)`) — **matching `C05 [UB*]`'s `11/16` quad joint with zero oracle!**
5. **Crucial negative result (Stage 2):** Feeding *only* the cited spans into `BLC-22`'s frozen `YES/NO` logit heads (`Nanbeige`, `HRM-Text-1B @ 0.999415`) **collapsed right back into `VOID` bias** (`39–44/64`, `4–5/16` quads; `Nanbeige<-Dory`: `62 VOID / 2 ACTIVE`; `HRM<-Dory`: `63 VOID / 1 ACTIVE`), proving the gain comes from **cite-then-decide generative reasoning + balanced criteria**, not merely shortening the passage for a frozen logit head.

## 1. Pins & Hardware Receipt

- **Repository / branch:** `MoralityLabAI/HybridTRMLDT` · `research/constellation-08-cite-then-decide-npu`
- **Upstream pins:** `C07 @ a807de3253a52b0e515d72611342e8a4dc25a4fc`, `C06 @ cc62ff9b096cbdd2ac0addde0fe5c43347719499`, `C05 @ 3e5692b0138d106e25b67ce9c02c4168aa0001cc`, `BLC-22 @ 7aa7e7d60e1a580189b1ce409b761715c1e5711e`, `BLC-21 @ 805f235debc3394838014013308c94231489cecf`, `MECH-03 @ 04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`
- **Hashes (`fixtures/constellation_08/`):**
  - `preregistration_sha256`: `954f33f32d57bb5c7b56c11336c2acaafe6c1b0b590364195b6aed84557233d1`
  - `stage1_telemetry_sha256`: `bf16b61488746cbaec5521682670b7bd1047317566c6ed9389fe84a2b4327f98` (`54,117 B`)
  - `stage2_telemetry_sha256`: `9c35794087d43c3d8cce7679db708ebaaff0e24738dfba2d2afac72f264f3a13` (`53,011 B`)
  - `summary_sha256`: `0fbe91ff119fac058b76b03f84a0bad1dd2f9b379ca957f35c9a5c2bf5a1c689`
  - `manifest_sha256`: `4f213e3c4e4f1a8936f908e5f5adc0fde747c4e9ba624e4f9da96535dd589bb5` (`226,752 B`, `<= 100 MB` in-repo)
- **Accelerator:** AMD Ryzen AI XDNA2 NPU (`aie2p`), **`0 MiB` discrete GPU VRAM**, `0` training steps, `0` paid API calls, `BLC-17` 72-world reserve untouched (`evaluated = false`), `is_measured_human_time = false` (`simulated`), `post_hoc_anchor_relevance_runtime_access = false`.
- **Total elapsed:** `3,266.446 s` (`Stage 1`: `192` generations — `Nanbeige` `934.7 s`, `Dory` `897.2 s`, `Qwen` `454.1 s`; `Stage 2`: `256` cited-span logit probes — `Nanbeige` `522.1 s`, `HRM-Text-1B` `422.3 s`).

## 2. Stage-1 Quality (`C07` → `C08`: De-Anchored, Cite-First, Balanced)

| Model | `C07` Evid-Checked | `C08` Cite-First | `C08` All IDs Valid | `C08` Strict Accepted | `C08` Raw Acc | `C08` Evid-Checked Exact | ID Entropy / Top Tuple | `ACTIVE / VOID / ABSTAIN` | Post-Hoc Anchor Hit (`N4`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: |
| `dory_1.0_4b` | `31/64 (0.484)` | `1.000` | `1.000` | **`64/64 (1.000)`** | **`50/64 (0.781)`** | **`50/64 (0.781, +29.7 pp)`** | `2.79 b` / `S4,S7,S8 (12)` | **`36 / 28 / 0`** | **`59/64 (0.922; N4: 1.000)`** |
| `nanbeige_4.2_3b` | `35/64 (0.547)` | `1.000` | `1.000` | `41/64 (0.641)`† | `46/64 (0.719)` | `27/64 (0.422)`† | **`3.02 b`** / `S5,S8,S9 (6)` | **`28 / 36 / 0`** | `40/64 (0.625; rec 0.776)` |
| `qwen35_0.8b_q0` | `26/64 (0.406)` | `0.609` | `0.422` | `17/64 (0.266)` | `18/64 (0.281)` | `10/64 (0.156)` | `2.96 b` / `S1,S2,S3 (7)` | `5 / 24 / 35` | `11/64 (0.172)` |

`†` `Nanbeige` cited `4–6` valid span IDs on **`23/64` plays** (`{2:8, 3:33, 4:12, 5:8, 6:3}`), tripping `max_cited_ids=3` (`dump_all_spam`: including `4` full `5/5` N4 dumps, `4` `4/6` N4 dumps, `8` `4/9`, `2` `5/8`, `2` `5/9`, `3` `6/9`). `0/192` prompt echoes and `0/192` self-contradictory `ACTIVE` calls across all models.  
*Scale threshold:* `3B–4B` architectures thrive under symmetric cite-then-decide; `0.8B` (`Qwen3.5-0.8B Q0`) degrades under the longer symmetric prompt + strict key-order contract (`35/64` invalid JSON, `10/64` dump-all).

## 3. Tournament Results (18 Preregistered Arms, Exact 3D Frontier)

![CONSTELLATION-08 results](fixtures/constellation_08/figures/fig1_c08_cite_then_decide_and_twostage.png)

| Arm | Play Exact (64) | Evid-Checked Exact (64) | Quad Joint (16) | Quad Evid-Joint | Abst. | FV Acc/Att | Tokens | Lat (s) | `C` | `C_hw` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c05_logit_fixed_plus_counter` | `42/64 (0.656)` | `16/64 (0.250)` | `5/16 (0.312)` | `4/16` | `0.000` | `0/0` | `397.1` | `19.41` | `5.762` | `5.250` |
| `c06_string_fixed_plus_counter_raw` | `49/64 (0.766)` | `36/64 (0.562)` | `5/16 (0.312)` | `5/16` | `0.016` | `0/0` | `500.2` | `16.35` | `5.042` | `4.589` |
| `c06_string_fixed_plus_counter_strict` | `36/64 (0.562)` | `36/64 (0.562)` | `5/16 (0.312)` | `5/16` | `0.250` | `0/0` | `500.2` | `16.35` | `6.243` | `4.589` |
| `c07_sid_fixed_plus_counter_strict`* | `43/64 (0.672)` | `43/64 (0.672)` | `4/16 (0.250)` | `4/16` | `0.016` | `0/0` | `510.1` | **`11.16`** | **`3.859`** | **`3.300`** |
| `solo_nanbeige_ctd_raw`† | `46/64 (0.719)` | `27/64 (0.422)` | `6/16 (0.375)` | `1/16` | `0.000` | `0/0` | `497.6` | `14.61` | `4.590` | `4.149` |
| `solo_nanbeige_ctd_strict` | `27/64 (0.422)` | `27/64 (0.422)` | `1/16 (0.062)` | `1/16` | `0.359` | `0/0` | `497.6` | `14.61` | `6.416` | `4.149` |
| `fixed_ctd_plus_counter_raw`* | **`53/64 (0.828)`** | `40/64 (0.625)` | **`10/16 (0.625)`** | `5/16` | `0.000` | `0/0` | `561.5` | `14.61` | `4.532` | `4.213` |
| `fixed_ctd_plus_counter_strict` | `40/64 (0.625)` | `40/64 (0.625)` | `5/16 (0.312)` | `5/16` | `0.250` | `0/0` | `561.5` | `14.61` | `5.798` | `4.213` |
| `lean_ctd_counter_dory_strict_proof` | **`52/64 (0.812)`** | **`52/64 (0.812)`** | **`8/16 (0.500)`** | **`8/16`** | `0.000` | `2/3` | `956.0` | `25.36` | `7.631` | `7.295` |
| `lean_ctd_counter_qwen_strict_proof` | `42/64 (0.656)` | `42/64 (0.656)` | `5/16 (0.312)` | `5/16` | `0.156` | `0/1` | `958.0` | `20.01` | `7.120` | `5.960` |
| `lean_ctd_counter_3arch_majority_strict` | `48/64 (0.750)` | `48/64 (0.750)` | `5/16 (0.312)` | `5/16` | `0.047` | `2/4` | `1352.4` | `30.76` | `9.642` | `9.041` |
| `twostage_dory_spans_to_nanbeige_t05` | `39/64 (0.609)` | `39/64 (0.609)` | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `700.3` | `16.44` | `5.375` | `4.810` |
| `twostage_dory_spans_to_nanbeige_blc22` | `39/64 (0.609)` | `39/64 (0.609)` | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `700.3` | `16.44` | `5.375` | `4.810` |
| `twostage_nb_spans_to_nanbeige_t05` | `40/64 (0.625)` | `35/64 (0.547)` | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `749.5` | `18.33` | `5.879` | `5.332` |
| `twostage_nb_spans_to_hrm_blc22` | `44/64 (0.688)` | `32/64 (0.500)` | `5/16 (0.312)` | `4/16` | `0.000` | `0/0` | `765.2` | `17.74` | `5.677` | `5.201` |
| `twostage_dory_spans_to_hrm_blc22` | `41/64 (0.641)` | `41/64 (0.641)` | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `708.8` | `16.18` | `5.283` | `4.753` |
| `twostage_dory_nb_hrm_consensus_or_abstain` | `39/64 (0.609)` | `39/64 (0.609)` | `4/16 (0.250)` | `4/16` | `0.031` | `0/0` | `851.9` | `18.62` | `6.202` | `5.508` |
| `twostage_dory_hrm_if_nb_ctd_disagrees` | `41/64 (0.641)` | `41/64 (0.641)` | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `1158.0` | `28.97` | `8.930` | `8.401` |

`*` Exact 3D EvalMath frontier (`C`): `['c07_sid_fixed_plus_counter_strict', 'fixed_ctd_plus_counter_raw']`.  
`†` Joins exact 3D frontier (`C_hw_only`): adds `'solo_nanbeige_ctd_raw'`.

- **Key paired exact sign-flip contrasts (16 quads):**
  - `fixed_ctd_plus_counter_raw` vs `c07_sid_fixed_plus_counter_strict`: **`+0.1562` play (`[7, 1, 8]`, `p = 0.0391`)**, **`+0.3750` quad (`[6, 0, 10]`, `p = 0.0312`)**.
  - `fixed_ctd_plus_counter_raw` vs `c06_string_fixed_plus_counter_raw`: `+0.0625` play (`[5, 1, 10]`, `p = 0.2188`), **`+0.3125` quad (`[5, 0, 11]`, `p = 0.0625`)**.
  - `fixed_ctd_plus_counter_raw` vs `c05_logit_fixed_plus_counter`: `+0.1719` play (`[7, 3, 6]`, `p = 0.1094`), `+0.3125` quad (`[6, 1, 9]`, `p = 0.1250`).
  - `lean_ctd_counter_dory_strict_proof` vs `c05_logit_fixed_plus_counter`: **`+0.1562` play (`[7, 2, 7]`, `p = 0.0625`)**, `+0.1875` quad (`[4, 1, 11]`, `p = 0.3750`).
- **Stage-2 negative result diagnostics (`p_yes` balance vs `32/32` truth):**
  - `nanbeige_4.2_3b <- dory_1.0_4b` (`64/64` cited spans): `p_yes ∈ [0.037, 0.651]`, med `0.223` → **`2 ACTIVE / 62 VOID`** (`t=0.5`, `30/64`), `5/59` (`0.40733`, `29/64`).
  - `hrm_text_1b <- dory_1.0_4b` (`64/64` cited spans): `p_yes ∈ [0.99839, 0.99942]`, med `0.99911` → **`1 ACTIVE / 63 VOID`** (`0.999415`, `33/64`).
  - `nanbeige_4.2_3b <- nanbeige_4.2_3b` (`41/64` cited spans): `22/42` (`0.40733`, `40/64`).
  - `hrm_text_1b <- nanbeige_4.2_3b` (`41/64` cited spans): `23/41` (`0.999415`, `37/64`).

## 4. Post-Hoc Exploratory Finding (`fixed_dory_ctd_plus_counter_strict`)

> Strictly **post-hoc exploratory** (not in preregistered arms; recorded transparently as the candidate to preregister on fresh unseen quads in `CONSTELLATION-09`, NOT a certified promotion).

- **`fixed_dory_ctd_plus_counter_strict` (`Dory 1.0-4B` C08 cite-then-decide + `witness_counter`, zero oracle, 100% strict verified):** **`57/64 (0.891)`** play & evidence-checked exact, **`11/16 (0.688)`** strict quad & evid-joint:
  - `N1_repealed_protocol`: `10/16` plays, `0/4` quads — **all `6` misses were `['S2', 'S5', 'S8'/'S9']` (`4/4` `N1_rewrite__unsat_active` plus `Q00` `sat_void`)**, pointing directly to a pact/countermand cross-reference swap sensitivity when pact order flips.
  - `N2_perjured_supersession`: **`15/16` plays (`3/4` quads)** (`1` miss: `N2_Q00_elizabethan__rewrite__unsat_active`).
  - `N3_corroborated_indirect`: **`16/16` plays (`4/4` quads)**.
  - `N4_independent_prose`: **`16/16` plays (`4/4` quads)**.

## 5. Reproduction & Next Experiment (`CONSTELLATION-09`)

```powershell
python -m pytest environments/LoopedModelConstellationBench/tests/test_constellation_08.py -v
# 3 passed in 0.57s
python -m looped_model_constellation_bench.constellation_08.run_c08_cite_then_decide_npu --replay-only
# exact_match: true, summary_sha256: 0fbe91ff119fac058b76b03f84a0bad1dd2f9b379ca957f35c9a5c2bf5a1c689
```

**Recommended `CONSTELLATION-09` (Prospective Fresh Replication):**
Generate **`16–32` brand-new disjoint `BLC-21` quads (`64–128` unseen plays, zero overlap with `C05` and `BLC-17` 72-world reserve)** and **preregister `fixed_dory_ctd_plus_counter_strict` vs `fixed_nanbeige_ctd_plus_counter_strict` (strictly capped prompt/format or `max_cited_ids=4` tested separately on `N>=8`-span passages) vs `c05_logit_fixed_plus_counter` vs `lean_ctd_counter_dory_strict_proof`**, checking `N1` rewrite order-swap robustness and statistical significance (`p < 0.05`) before any decision on unsealing `BLC-17`.
