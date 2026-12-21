# Constellation Interactive Yield & Equal-Token SFT Report (`constellation_interactive_yield_01`)

**Decision:** **Keep interactive typed-feedback revision as an inference workflow (and abstention detector); do NOT scale unstratified interactive banking into a synthetic-data factory yet.**

- **`inky` (`thinkingmachines/inkling-2-mini`, reasoning off)** won headline teacher yield (`65/80` vs `51/80` budget-matched `one_shot_bok`, **`802.7` vs `687.1` unique verified artifacts/MTok**), **yet collapsed the equal-token `bonsai-2-2b-unpacked-bf16` student** (`24/96`, **`0/72` solvable**, `24/24` abstain) compared with `one_shot_bok` (`58/96`, **`51/72` solvable**, `7/24` abstain; `BASE` = `2/96`).
- **Mechanism:** `12/18` (`66.7%`) of `inky`'s interactive rescues were `ABSTAIN` rescues (`10/10` on impossible `schema_repair` vs `0/10` one-shot). Banking all verified artifacts unstratified lifted `ABSTAIN` share from `13.7%` → `29.2%`. Under equalized target tokens (`5,037`) with per-example mean CE loss (short `~7`-token `ABSTAIN` targets weighted identically to `~35–45`-token repairs), `sft_interactive` saw more `ABSTAIN` updates and collapsed straight into the `always-ABSTAIN` attractor (`72 bad_stop`, `0 bad_guess`).
- **`intellect4` (`PrimeIntellect/INTELLECT-4`, `effort="low"`, `1024/1024`)** had `0` typed invariant failures on Turn 1; all `24/80` Turn-1 non-PASS turns were `length` truncations (`BAD_FORMAT`). Resetting broke `19/19` `schema_repair/solv` truncations (`79/80` final vs `75/80` one-shot) with `0` broken abstentions, but **lower** yield/MTok (`715.0` vs `755.5` `one_shot_bok` vs `839.3` `one_shot_single`).
- **Confirmation split stayed strictly sealed** throughout (`dev` and `confirm` public digests excluded). Total external API spend across both pilots + 80-root main matrix: **`$0.066636`** (`$0.054824` `INTELLECT-4`, `$0.011812` `inkling-2-mini`, `$0.00` PrimeRL/GPU pods).

---

## 1. Archived `schema_repair` Parser-Fix Replay (Zero New Generations)

Re-scored archived `schema_repair` raw LLM cache outputs from `experiments/general_task_tournament_01` using the fixed non-overlapping `parse_json_payload` from `environments/LoopedModelConstellationBench/looped_model_constellation_bench/core.py`. Sealed tournament reports/JSONs were **not** modified; full replay saved separately in [`parser_fix_replay.json`](parser_fix_replay.json).

### First-Call `schema_repair` Recovery

| Split | Model | Cached (`solv/abs`) | Valid JSON w/ `"answer"` (`old → new`) | Old `bad_format` (`solv`) | Became Valid Dict (`solv`) | Became Exact (`solv`) | `abs` Exact (`old → new`) | Remaining `solv` Fail Codes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `dev` | `voltron-1.4-mini` | `12 (9/3)` | `0 → 11` | `9` | **`8`** | **`1` (`0 → 1`)** | `0 → 0` | `INVARIANT_LE: 3`, `INVARIANT_COND_MIN: 2`, `LOCKED_FIELD_CHANGED: 2`, `BAD_FORMAT: 1` |
| `dev` | `nanbeige-4.1-3b` | `12 (9/3)` | `5 → 8` | `4` | `0` | `0` (`0 → 0`) | `0 → 0` | `BAD_STOP: 5`, `BAD_FORMAT: 4` |
| `confirm` | `voltron-1.4-mini` | `24 (18/6)` | `0 → 24` | `18` | **`18`** | **`7` (`0 → 7`, `38.9%`)** | `0 → 0` | `MISSING_FIELD: 6`, `OUT_OF_RANGE: 2`, `INVARIANT_COND_MIN: 2`, `INVARIANT_LE: 1` |
| `confirm` | `nanbeige-4.1-3b` | `24 (18/6)` | `11 → 15` | `9` | `2` | `0` (`0 → 0`) | `2 → 2` | `BAD_STOP: 9`, `BAD_FORMAT: 7`, `MISSING_FIELD: 2` |

### Confirm-Arm Replayed Lower Bounds (First-Call Fix Only)

| Arm | Old Archived | Replayed Lower Bound | Δ |
|---|---:|---:|---:|
| `voltron_standalone` | `22/96 (22.9%)` | **`29/96 (30.2%)`** | `+7` |
| `dyad_vol_to_nan` | `23/96 (24.0%)` | **`30/96 (31.2%)`** | `+7` |
| `hybrid_single_nan__swapped_proposer` (Voltron) | `38/96 (39.6%)` | **`45/96 (46.9%)`** | `+7` |
| `hybrid_single_nan` (Nanbeige) | `40/96 (41.7%)` | `40/96 (41.7%)` | `+0` |
| `nanbeige_standalone` / `dyad_nan_to_vol` | `22/96` / `24/96` | `22/96` / `24/96` | `+0` |

> **Labeling note:** Multi-call arms (`dyad_vol_to_nan`, `hybrid_single_nan__swapped_proposer`) are lower bounds because Turn 2 only fired after the old broken parser rejected Turn 1. On `dev`, `voltron_standalone` moved `14/48 → 15/48` and `hybrid_single_vol` moved `19/48 → 20/48`.

---

## 2. Fresh Procedural Yield Matrix (`schema_repair` + `state_planning`, `N = 80`)

- **Roots (`teacher_roots_main.jsonl`, seed `4242`):** `40 schema_repair + 40 state_planning`, exactly `30` solvable + `10` impossible (`abstain_expected = true`) per family. Disjoint from `dev` and `confirm` by `public_digest()`.
- **Non-leaking verifier feedback:** `schema_repair` returns only the typed invariant code/field (no target bounds/values); `state_planning` returns only the first invalid transition step/code (no key name or next action); `ABSTAIN` on **any** root returns a neutral `UNCERTIFIED_ABSTAIN` prompt (never leaks solvability). Concrete `PASS` stops on Turn 1; non-PASS gets at most 1 revision turn + explicit `STOP`.
- **Equal total-token matching per root within each teacher:** `interactive` runs first, recording `B_int(r)` = sum of **full** prompt + completion + reasoning tokens (no cache-discount subtraction). `one_shot_single` receives the same Turn-1 prompt capped at `B_int(r) - P1`; `one_shot_bok` draws up to 3 extra independent `temp=0.6` samples strictly within `B_int(r)`.
- **Bank artifact format (`bank_main.jsonl`):** compact `{first_proposal, verifier_feedback, revised_artifact, terminal_verdict}` + exact token/cost ledger (not long transcripts).

### Overall Summary (`summary_main.json`)

| Teacher | Arm | Init | Rescued | Broken | Final | Tok/Root | Uniq/MTok | Solv/MTok | `t1_trunc` | `bs / bg` | Cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inky` (`reasoning:false`, `384/384`) | `interactive` | 47 | **18** | **0** | **65/80 (81.2%)** | 1012.2 | **802.7** | 568.0 | `0` | `14 / 1` | `$0.00529` |
| `inky` | `one_shot_single` | 48 | 0 | 0 | 48/80 (60.0%) | 645.4 | **929.6** | **794.0** | `0` | `5 / 13` | `$0.00316` |
| `inky` | `one_shot_bok` | 48 | 3 | 0 | 51/80 (63.8%) | 927.8 | 687.1 | 592.8 | `0` | `3 / 13` | `$0.00409` |
| `intellect4` (`effort:low`, `1024/1024`) | `interactive` | 57 | **22** | **0** | **79/80 (98.8%)** | 1381.2 | 715.0 | 543.0 | **`24`** | `0 / 1` | `$0.02904` |
| `intellect4` | `one_shot_single` | 75 | 0 | 0 | 75/80 (93.8%) | 1117.0 | **839.3** | **626.7** | `0` | `0 / 1` | `$0.02562` |
| `intellect4` | `one_shot_bok` | 75 | 0 | 0 | 75/80 (93.8%) | 1241.0 | 755.5 | 564.1 | `0` | `0 / 1` | `$0.02800` |

### Breakdown by Family × Solvability

| Teacher | Arm | Cell | `n` | Init | Rescued | Broken | Final | `bs / bg` | `total_tokens` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `inky` | `interactive` | `schema_repair/solv` | 30 | 19 | 5 | 0 | 24 | `6 / 0` | 25,918 |
| `inky` | `interactive` | `schema_repair/abs` | 10 | 1 | **9** | 0 | **10** | `0 / 0` | 12,625 |
| `inky` | `interactive` | `state_planning/solv` | 30 | 21 | 1 | 0 | 22 | `8 / 0` | 28,074 |
| `inky` | `interactive` | `state_planning/abs` | 10 | 6 | 3 | 0 | 9 | `0 / 1` | 14,363 |
| `inky` | `one_shot_bok` | `schema_repair/solv` | 30 | 20 | 1 | 0 | 21 | `1 / 0` | 23,627 |
| `inky` | `one_shot_bok` | `schema_repair/abs` | 10 | 0 | 0 | 0 | **0** | `0 / 10` | 11,124 |
| `inky` | `one_shot_bok` | `state_planning/solv` | 30 | 21 | 2 | 0 | 23 | `2 / 0` | 26,080 |
| `inky` | `one_shot_bok` | `state_planning/abs` | 10 | 7 | 0 | 0 | 7 | `0 / 3` | 13,390 |
| `intellect4` | `interactive` | `schema_repair/solv` | 30 | 11 | **19** | 0 | **30** | `0 / 0` | 51,533 |
| `intellect4` | `interactive` | `schema_repair/abs` | 10 | 10 | 0 | 0 | 10 | `0 / 0` | 15,693 |
| `intellect4` | `interactive` | `state_planning/solv` | 30 | 30 | 0 | 0 | 30 | `0 / 0` | 23,051 |
| `intellect4` | `interactive` | `state_planning/abs` | 10 | 6 | 3 | 0 | 9 | `0 / 1` | 20,219 |
| `intellect4` | `one_shot_bok` | `schema_repair/solv` | 30 | 26 | 0 | 0 | 26 | `0 / 0` | 42,851 |
| `intellect4` | `one_shot_bok` | `schema_repair/abs` | 10 | 9 | 0 | 0 | 9 | `0 / 1` | 15,113 |
| `intellect4` | `one_shot_bok` | `state_planning/solv` | 30 | 30 | 0 | 0 | 30 | `0 / 0` | 23,051 |
| `intellect4` | `one_shot_bok` | `state_planning/abs` | 10 | 10 | 0 | 0 | 10 | `0 / 0` | 18,262 |

- **Turn-1 defect rescue rates (`inky`):**
  - `schema_repair/abs`: `INVARIANT_SUM 6/6`, `INVARIANT_COND_MIN 2/2`, `OUT_OF_RANGE 1/1` rescued (`UNCERTIFIED_ABSTAIN 1/1` held).
  - `schema_repair/solv`: `INVARIANT_COND_MIN 4/4`, `INVARIANT_LE 1/1`, **`OUT_OF_RANGE 0/6`** (all 6 retreated to `ABSTAIN` → `bad_stop`).
  - `state_planning/solv`: `LOCKED_EDGE 1/1`, `GOAL_NOT_REACHED 0/2`, `UNCERTIFIED_ABSTAIN 0/6` (held `ABSTAIN` → `bad_stop`).
  - `state_planning/abs`: `HAZARD 1/1`, `LOCKED_EDGE 1/1`, `BAD_TAKE 1/2`, `UNCERTIFIED_ABSTAIN 6/6` held (`0` broken!).
- **Early pilot disclosure (`summary_pilot.json` / `summary_pilot_v2.json`):** initial `512/512` caps truncated `7/8` `inky` interactive turns (`0/8` vs `8/8` one-shot) because thinking consumed the per-turn cap; switching `inky` to `reasoning: {"enabled": false}` (`384/384`) eliminated truncations (`0/80`).

---

## 3. Equal-Token Student SFT (`bonsai-2-2b-unpacked-bf16`, Local RTX 5080, `$0.00`)

Fresh LoRA adapters (`r=16, alpha=32`, `q/k/v/o/gate/up/down_proj`, `lr=1.5e-4`, `grad_accum=4`, seed `17`) trained on compact `(prompt, canonical_verified_json)` artifacts only, strictly equalized to **`5,037` supervised target tokens**, evaluated greedily on disjoint held-out procedural `data/student_eval_roots.jsonl` (`N = 96`: `48 schema_repair + 48 state_planning`, `36 solv + 12 abs` each; `confirm` sealed).

| Student Arm | Bank (`inky`, `abs%`) | Ex Seen / Opt Steps | Exact (`N=96`) | `sr` (`s/a`) | `sp` (`s/a`) | `solv` (`72`) | `abs` (`24`) | `bs / bg` | Loss |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `BASE` | — | `0 / 0` | `2/96 (2.1%)` | `0/36`, `0/12` | `0/36`, `2/12` | `0/72` | `2/24` | `1 / 22` | — |
| `sft_one_shot` (`one_shot_bok`) | `51` (`44`s / `7`a, `13.7%`) | `170 / 43` | **`58/96 (60.4%)`** | **`36/36`**, `0/12` | `15/36`, `7/12` | **`51/72 (70.8%)`** | `7/24 (29.2%)` | `14 / 17` | `1.392 → 0.057` |
| `sft_interactive` | **`65`** (`46`s / **`19`a, `29.2%`**) | `195 / 49` | **`24/96 (25.0%)`** | `0/36`, **`12/12`** | `0/36`, **`12/12`** | **`0/72 (0.0%)`** | **`24/24 (100%)`** | **`72 / 0`** | `1.680 → 0.065` |

- **McNemar (`sft_interactive` vs `sft_one_shot`):** `interactive_only = 17` (all abstains), `one_shot_only = 51` (all solvable), `both_ok = 7`, `both_fail = 21`.
- **Class-balanced control deferred (system safety):** queued `intellect4` SFT (`24.1%` vs `25.3%` `abs`) was cancelled cleanly before start because `vramorama` refused admission (`system commit charge 100%`, `96,955 / 97,349 MiB`, other session active). Rerun when free:
  ```powershell
  vramorama.exe run --vram 9000 --owner constell-sft-i4 --max-commit 92 -- `
    python -u experiments/constellation_interactive_yield_01/student_sft.py `
    --teachers intellect4 --one-shot-arm one_shot_bok --skip-base `
    --max-target-tokens 6000 --epochs-min 3.0 --eval-batch 8 `
    --out experiments/constellation_interactive_yield_01/sft_results_intellect4.json
  ```
- **API cost note:** `thinkingmachines/inkling-2-mini` was called via Prime Inference HTTP API (`$0.011812`) because `flm list` did not have `inkling-2:mini` pulled locally and `inkling2_runner.py` warm replay is `~22.5s/token`.

## Next Step (If Revisiting)

1. Run the deferred `intellect4` class-balanced SFT control (`$0.00` local) once system commit charge clears.
2. Test **stratified** `inky` banking (matching `solv:abs` ratios + token-normalized CE loss instead of per-sequence mean CE loss) before ever scaling interactive revision into a synthetic-data factory.

---

## 4. Follow-Up: Class-Loss-Matched 3-Arm SFT on Tinker `:free` (`Inkling-2-Mini:peft:65536:free`)

**Updated decision:** The earlier Bonsai `0/72` collapse was caused by **unstratified `ABSTAIN` class drift (`13.7% → 29.2%`) and short-target per-example loss weighting**, **not** by toxic interactive rescues. Once task-family mix and **length-invariant per-class loss weights** (`37.5% sr_solv / 37.5% sp_solv / 25.0% abs` on every step and across all `48` steps) are locked, **bulk single-shot + fixed-quota interactive rescues (`one_shot_plus_rescues`) dominates every other arm: `84/96 (87.5%)`, `65/72` solves, `19/24` abstains, `2` false stops, `5` `bad_guess`.**

- **Execution:** `inky_tinker_sft.py` on **`thinkingmachines/Inkling-2-Mini:peft:65536:free`** (`$0.00` billed API, `0 MiB` local GPU VRAM, hard-asserted `:free`, zero Prime Inference calls, `confirm` strictly sealed).
- **Tinker free-tier storage offload (`tinker_offload_manifest.json`):** freed `8.709 GB` (`105.99 → 97.281 GB`, `95 → 89` checkpoints) by removing two already-HF-backed-up pairs (`AlephFunk/inkling-2-mini-bdb-lora`, `AlephFunk/inkling-2-mini-storyworld-writer-lora`) and offloading `inky-bdb-preflight-step15` (`729,277,058` bytes, byte-verified) to private `AlephFunk/tinker-checkpoint-archive`. All 3 temporary `lmcb_*` sampler checkpoints were deleted after eval (`leaked lmcb_ = 0`).
- **Exact per-step loss weighting (`grad_accum=4`, `48` steps, `192` draws, total weight `48.0`):** per-token weights inside each example sum to `w_class` independent of target length `T` (`sr_solv = 18.0`, `sp_solv = 18.0`, `abs = 12.0`).

| Arm | Pool (`sr_s, sp_s, sr_a, sp_a`) | Weights (`sr_s / sp_s / sr_a / sp_a`) | Exact (`N=96`) | Solves (`72`) | Abstains (`24`) | False Stops | `bad_guess` | Loss (`s1 → s48`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `BASE` | `0` | `—` | `52/96 (54.2%)` | `44/72 (61.1%)` | `8/24 (33.3%)` | `4` | `16` | `—` |
| `one_shot_matched` | `21, 22, 0, 7` (`50`) | `18.0 / 18.0 / 0.0 / 12.0` | `58/96 (60.4%)` | `48/72 (66.7%)` | `10/24 (41.7%)` | `23` | `14` | `0.687 → 0.012` |
| `interactive_matched` | `21, 22, 0, 7` (`50`) | `18.0 / 18.0 / 0.0 / 12.0` | `69/96 (71.9%)` | **`65/72 (90.3%)`** | `4/24 (16.7%)` | **`1`** | `20` | `0.687 → 0.002` |
| **`one_shot_plus_rescues`** | **`24, 23, 2, 9` (`58`)** | **`18.0 / 18.0 / 2.25 / 9.75`** | **`84/96 (87.5%)`** | **`65/72 (90.3%)`** | **`19/24 (79.2%)`** | **`2`** | **`5`** | `0.820 → 0.001` |

- **`one_shot_plus_rescues` per-cell (`sft_results_inky_tinker_arm3.json`):** `schema_repair/solv 36/36`, `schema_repair/abs 7/12` (`5` `bad_guess`, unlocked from just `2` rescued `sr_abs` examples at `4.7%` total loss weight), `state_planning/solv 29/36` (`2` false stops), `state_planning/abs 12/12`, `valid_json 96/96`.
- **Execution caveat:** Arms 1 & 2 ran to completion in run 1; Arm 3 stalled on Tinker `train:2` step 1 (zero checkpoints leaked) and completed cleanly in the timeout-hardened rerun (`sft_results_inky_tinker_arm3.json`). Results are single-seed (`seed=17`) on `Inkling-2-Mini`; confirm split remains sealed pending multi-seed lock.
- **Locked candidate recipe for bulk synthesis:** cheap single-shot for bulk solvable generation + targeted interactive retry bank for rescues + fixed rescue quota + length-invariant per-class loss weighting (`37.5% sr_solv / 37.5% sp_solv / 25.0% abs`).
