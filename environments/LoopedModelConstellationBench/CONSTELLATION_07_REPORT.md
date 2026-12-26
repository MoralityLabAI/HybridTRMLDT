# CONSTELLATION-07 — Closed-Vocabulary Span-ID Citations on Live AMD XDNA2 NPU

**Verdict: `HOLD`** (citation-format crisis eliminated by construction; `0/192` prompt echoes, `0/192` dump-all spam, `0/192` self-contradictory `ACTIVE` calls; `1.95×` faster wall-clock than `CONSTELLATION-06`; however, literal `["S2", "S6"]` prompt-example anchoring and `VOID` prior collapse prevent any strict 16-quad joint gain over `C05`/`C06` `5/16`).

## 1. Pins & Hardware Receipt

- **Repository / branch:** `MoralityLabAI/HybridTRMLDT` · `research/constellation-07-span-id-citations-npu`
- **Upstream pins:**
  - `CONSTELLATION-06`: `cc62ff9b096cbdd2ac0addde0fe5c43347719499`
  - `CONSTELLATION-05`: `3e5692b0138d106e25b67ce9c02c4168aa0001cc`
  - `BLC-22`: `7aa7e7d60e1a580189b1ce409b761715c1e5711e`
  - `BLC-21`: `805f235debc3394838014013308c94231489cecf`
  - `MECHANISM-03`: `04005a4cdcf4b4fd7141b83dd42ffff03e76e64c`
- **Hashes (`fixtures/constellation_07/`):**
  - `preregistration_sha256`: `aab782857434fc26174231a60fb137cd93382c9ac503e0a6dc76471adece58a1`
  - `telemetry_jsonl_sha256`: `5780c4da266349b4d4b0e84aaaa6d7163600e113088062717d480fbde04fce5d` (`51,565 B`)
  - `summary_sha256`: `9466c0e610849dd6fd0d33d1ef8133c1e1c9c6f6b1688505c47f9346ba26c43f`
  - `manifest_sha256`: `c38fcb86dd17c35dc0fcaaa2ffc867eb5389c3bac0e0778a978ee09ac5146daa` (`139,660 B`, `<= 100 MB` in-repo)
- **Execution receipt:** AMD Ryzen AI XDNA2 NPU (`aie2p`), **`0 MiB` discrete GPU VRAM**, `0` training steps, `0` paid API calls, `0` external communications, `BLC-17` 72-world reserve untouched (`evaluated = false`), `max_new_tokens = 48`.
- **Total elapsed:** **`1,841.983 s`** (vs `C06`'s `3,587.8 s`, **`1.95×` faster**):
  - `nanbeige_4.2_3b` (`n_loops=2`, `B=8`): `4.842 s` load, `714.050 s` gen (`11.157 s/play`, `21.00` mean gen tok)
  - `dory_1.0_4b` (`n_loops=2`, `B=8`): `5.458 s` load, `803.343 s` gen (`12.552 s/play`, `23.50` mean gen tok)
  - `qwen35_0.8b_q0` (`n_loops=1`, greedy): `2.613 s` load, `309.614 s` gen (`4.838 s/play`, `21.39` mean gen tok)
- **Review-cost disclosure:** `is_measured_human_time = false` (`review_cost_measurement_class = "simulated"`). `post_hoc_anchor_relevance_runtime_access = false` (required anchors are evaluator-only and never passed to models or the runtime verifier).
- **Span counts across all 64 unseen `C05` plays:** `N1`: `9–9` (`9.0`), `N2`: `9–9` (`9.0`), `N3`: `8–9` (`8.5`), `N4`: `4–6` (`5.25`). All passages have `>= 4` spans, strictly exceeding `max_cited_ids = 3`.

## 2. Per-Model Span-ID Extraction Quality vs `CONSTELLATION-06`

| Model | `C06` Strict Evid-Checked | `C07` JSON Valid | `C07` All IDs Valid | `C07` Raw Status Acc | `C07` Strict Accepted | `C07` Evid-Checked Exact | `C07` vs `C06` Δ | Post-Hoc Anchor Hit (`N4`) | Post-Hoc Recall (Acc.) | `VOID / ACTIVE / NONE` (`C06`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `nanbeige_4.2_3b` (DPS) | `21/64 (0.328)` | `64/64 (1.000)` | `63/64 (0.984)` | `36/64 (0.562)` | `63/64 (0.984)` | **`35/64 (0.547)`** | **`+21.9 pp`** | `47/64 (0.734)` (`0.938`) | `0.439` | `60 / 4 / 0` (`53 / 10 / 1`) |
| `dory_1.0_4b` (Rogue A) | `14/64 (0.219)` | `63/64 (0.984)` | `63/64 (0.984)` | `31/64 (0.484)` | `63/64 (0.984)` | **`31/64 (0.484)`** | **`+26.6 pp`** | **`53/64 (0.828)` (`1.000`)** | **`0.696`** | `60 / 0 / 4` → **`62 / 1 / 1`** |
| `qwen35_0.8b_q0` (Rogue B) | `0/64 (0.000)` | `56/64 (0.875)` | `54/64 (0.844)` | `27/64 (0.422)` | `54/64 (0.844)` | **`26/64 (0.406)`** | **`+40.6 pp`** | `49/64 (0.766)` (`0.812`) | `0.648` | `60 / 1 / 3` → `32 / 24 / 8` |

*(Ground-truth balance: `32 VOID / 32 ACTIVE`.)*

- **Structural verifier guarantees (`192/192` outputs):** `0` prompt echoes, `0` dump-all spam rejections, `0` self-contradictory `ACTIVE` calls.
- **Exact rejections (`12/192`):**
  - `nanbeige_4.2_3b` (`1`): emitted `["S2", "S6"]` on `N4_Q02_noir__orig__sat_void` (`n_spans=4`) → `contains_unknown_or_out_of_range_span_id`.
  - `dory_1.0_4b` (`1`): trailing extra brace `}}` on `N3_Q02_noir__orig__unsat_active` → `invalid_json`.
  - `qwen35_0.8b_q0` (`10`): `8` `invalid_json` (garbled multilingual tokens/syntax) and `2` malformed IDs (`"Sreat"`, `"S S6"`).

## 3. Critical Diagnostic Disclosures

1. **Prompt-example ID anchoring (`["S2", "S6"]`):** `SYS_PROMPT_SID` illustrated JSON format using `["S2", "S6"]`. Post-run inspection revealed concrete priming:
   - `nanbeige_4.2_3b` emitted the exact tuple `('S2', 'S6')` on **`49/64` (`76.6%`)** of plays (`S2`: `62`, `S6`: `55`), directly causing its sole out-of-range rejection on a 4-span `N4` passage and inflating its strict-acceptance and anchor-hit numbers.
   - `qwen35_0.8b_q0` emitted `('S2', 'S5', 'S6')` on `26/56` JSON-valid plays (`46.4%`; `S2`: `48`, `S5`: `38`, `S6`: `38`).
   - **`dory_1.0_4b` resisted example anchoring**: cited IDs spread across the full passage (`S9: 31`, `S7: 27`, `S6: 24`, `S2: 20`, `S8: 19`, `S5: 15`; top tuple `('S2', 'S6', 'S7')` only `13/63`), achieving the highest genuine **post-hoc anchor hit rate (`53/64 = 82.8%`, `N2: 15/16 = 93.8%`, `N4: 16/16 = 100.0%`)** and **mean anchor recall on accepted spans (`0.696`)**.
2. **`VOID` prior collapse explains `C07` vs `C06 Raw` play-accuracy drop:** In both `C06` and `C07`, `binding` is generated as the **first token before any evidence** under a prompt warning about repeal/countermand/uncorroborated/perjurer rules (`binding: false`). `Nanbeige` shifted from `53 VOID / 10 ACTIVE` (`C06`, `49/64` with counter, `N4: 13/16`) to **`60 VOID / 4 ACTIVE`** (`C07`, `44/64` with counter, `N4: 10/16`), though **all `4/4` `Nanbeige` `ACTIVE` calls were true `ACTIVE` (`100%` precision)**.

## 4. Zero-Oracle Tournament Results (16 Unseen Quads / 64 Plays)

![CONSTELLATION-07 results](fixtures/constellation_07/figures/fig1_c07_span_id_results.png)

| Arm | Play Exact (64) | Evid-Checked Exact (64) | Quad Joint (16) | Quad Evid-Joint | Abst. | FV Acc/Att | Tokens | Lat (s) | `C` | `C_hw` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `c05_logit_fixed_plus_counter` | `42/64 (0.656)` | `16/64 (0.250)` | **`5/16 (0.312)`** | `4/16` | `0.000` | `0/0` | `397.1` | `19.41` | `5.762` | `5.250` |
| `c06_string_fixed_plus_counter_raw`* | **`49/64 (0.766)`** | `36/64 (0.562)` | **`5/16 (0.312)`** | **`5/16`** | `0.016` | `0/0` | `500.2` | `16.35` | `5.042` | `4.589` |
| `c06_string_fixed_plus_counter_strict` | `36/64 (0.562)` | `36/64 (0.562)` | **`5/16 (0.312)`** | **`5/16`** | `0.250` | `0/0` | `500.2` | `16.35` | `6.243` | `4.589` |
| `solo_nanbeige_sid_raw`† | `36/64 (0.562)` | `35/64 (0.547)` | `0/16 (0.000)` | `0/16` | `0.000` | `0/0` | `446.1` | `11.16` | `3.852` | **`3.235`** |
| `solo_nanbeige_sid_strict` | `35/64 (0.547)` | `35/64 (0.547)` | `0/16 (0.000)` | `0/16` | `0.016` | `0/0` | `446.1` | `11.16` | `3.935` | `3.235` |
| `fixed_sid_plus_counter_raw`* | `44/64 (0.688)` | **`43/64 (0.672)`** | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `510.1` | **`11.16`** | **`3.776`** | `3.300` |
| `fixed_sid_plus_counter_strict` | `43/64 (0.672)` | **`43/64 (0.672)`** | `4/16 (0.250)` | `4/16` | `0.016` | `0/0` | `510.1` | **`11.16`** | `3.859` | `3.300` |
| `fixed_sid_plus_counter_no_dump_guard` | `43/64 (0.672)` | **`43/64 (0.672)`** | `4/16 (0.250)` | `4/16` | `0.016` | `0/0` | `510.1` | **`11.16`** | `3.859` | `3.300` |
| `lean_sid_counter_dory_unverified_ctrl` | `39/64 (0.609)` | `16/64 (0.250)` | `4/16 (0.250)` | `4/16` | `0.000` | `5/5` | `875.5` | `21.03` | `6.697` | `6.133` |
| `lean_sid_counter_dory_strict_proof` | `40/64 (0.625)` | `40/64 (0.625)` | `4/16 (0.250)` | `4/16` | `0.016` | `3/5` | `875.5` | `21.03` | `6.744` | `6.133` |
| `lean_sid_counter_qwen_unverified_ctrl` | `43/64 (0.672)` | `16/64 (0.250)` | `4/16 (0.250)` | `4/16` | `0.000` | `11/11` | `868.2` | `14.85` | `5.074` | `4.579` |
| `lean_sid_counter_qwen_strict_proof` | `39/64 (0.609)` | `39/64 (0.609)` | `4/16 (0.250)` | `4/16` | `0.125` | **`0/11`** | `868.2` | `14.85` | `5.663` | `4.579` |
| `lean_sid_counter_3arch_majority_strict` | `39/64 (0.609)` | `39/64 (0.609)` | `4/16 (0.250)` | `4/16` | `0.000` | `5/12` | `1233.7` | `24.71` | `7.977` | `7.412` |
| `hybrid_sid_strict_else_logit_counter` | `44/64 (0.688)` | **`43/64 (0.672)`** | `4/16 (0.250)` | `4/16` | `0.000` | `0/0` | `515.8` | `11.42` | `3.847` | `3.371` |

`*` Exact 3D EvalMath Pareto frontier under **`C`**: `['c06_string_fixed_plus_counter_raw', 'fixed_sid_plus_counter_raw']`.  
`†` Joins exact 3D frontier under **`C_hw_only`**: `['c06_string_fixed_plus_counter_raw', 'fixed_sid_plus_counter_raw', 'solo_nanbeige_sid_raw']`.

- **Paired exact sign-flip contrasts (16 quads):**
  - `fixed_sid_plus_counter_raw` vs `c06_string_fixed_plus_counter_strict`: **`+0.1250` play (`[8, 2, 6]`, `p = 0.1367`)**, `-0.0625` quad (`[0, 1, 15]`, `p = 1.0000`).
  - `fixed_sid_plus_counter_raw` vs `c06_string_fixed_plus_counter_raw`: `-0.0781` play (`[0, 4, 12]`, `p = 0.1250`), `-0.0625` quad (`p = 1.0000`).
  - `fixed_sid_plus_counter_raw` vs `c05_logit_fixed_plus_counter`: `+0.0312` play (`[4, 3, 9]`, `p = 0.7656`), `-0.0625` quad (`p = 1.0000`).
  - Multi-arch `lean_sid_counter_{3arch_majority,dory,qwen}_strict*` all trail `c06_string_fixed_plus_counter_raw` significantly on play exact (`-0.1406` to `-0.1562`, `p = 0.0039–0.0078`) because `VOID`-collapsed Rogue proofs overwrite true `ACTIVE` calls (`Dory`: `3/5` FV accepted) or abstain (`Qwen`: `0/11` FV accepted, `12.5%` abstention).
- **Per-regime `fixed_sid_plus_counter_raw` (play / evid-checked / quad / q-evid):** `N1`: `0.625 / 0.625 / 0 / 0`, `N2`: `0.500 / 0.500 / 0 / 0`, `N3`: `1.000 / 1.000 / 4 / 4`, `N4`: `0.625 / 0.562 / 0 / 0`.

## 5. Reproduction & Next Experiment (`CONSTELLATION-08`)

```powershell
python -m pytest environments/LoopedModelConstellationBench/tests/test_constellation_07.py -v
# 4 passed in 0.38s
python -m looped_model_constellation_bench.constellation_07.run_c07_span_id_npu --replay-only
# exact_match: true, summary_sha256: 9466c0e610849dd6fd0d33d1ef8133c1e1c9c6f6b1688505c47f9346ba26c43f
```

**Recommended `CONSTELLATION-08` (cite-then-decide & debiased span handoff):**
1. Remove literal concrete span IDs from the system prompt schema (`["<id1>", "<id2>"]`) so `Nanbeige`/`Qwen` cannot anchor on example IDs.
2. Flip JSON order to **`evidence_ids` first, `binding` second** (cite-then-decide) and add a balanced-prior calibration arm (plus a two-stage **`Dory` span-locator (`N4` `100%` anchor hit!) → calibrated `Nanbeige` / `HRM-Text-1B` verdict** arm), keeping `BLC-17`'s 72-world reserve sealed until a candidate passes `C05`/`C06` on strict 16-quad joint correctness.
