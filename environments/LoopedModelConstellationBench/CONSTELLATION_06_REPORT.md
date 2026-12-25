# CONSTELLATION-06 — Autonomous Verbatim Proof-Span Extraction on Live AMD XDNA2 NPU

**Status:** Live 3-architecture AMD Ryzen AI XDNA2 NPU generative extraction (`64` fresh `C05` plays × `3` models = `192` autonomous JSON generations, `3,587.8 s`, **`0 MiB` discrete GPU VRAM**, `0` training steps, `0` paid API calls, `0` prompt tuning on `C05`). All arms remain honestly on **`HOLD`**.
**Anti-Contamination:** Exact `C05` `16`-quad panel (`seed_base = 51500000`, `BLC-17` `72`-world sealed reserve untouched, `0` overlaps). Frozen extraction prompt carried verbatim from `BLC-22 @ 7aa7e7d6`.
**Review-Cost Disclosure:** All `review_time_s` values are explicitly modeled/simulated proxies (`review_cost_measurement_class = "simulated"`, `is_measured_human_time = false`). EvalMath 3D frontiers evaluated under both composite cost `C` and pure compute+latency cost `C_hw_only`.

**Pinned References:**
- [CONSTELLATION-05 (`HybridTRMLDT @ 3e5692b0`)](https://github.com/MoralityLabAI/HybridTRMLDT/blob/3e5692b0138d106e25b67ce9c02c4168aa0001cc/environments/LoopedModelConstellationBench/CONSTELLATION_05_REPORT.md)
- [BLC-22 (`BPD @ 7aa7e7d6`)](https://github.com/MoralityLabAI/BPD/blob/7aa7e7d60e1a580189b1ce409b761715c1e5711e/mechinterp/bpd/experiments/blc22/VERDICT.md)
- [MECHANISM-03 (`EvalMath @ 04005a4c`)](https://github.com/MoralityLabAI/EvalMath/blob/04005a4cdcf4b4fd7141b83dd42ffff03e76e64c/docs/compactrsi_mechanism_03.md)
- **Stage 1 Frozen Preregistration Commit:** `f9db75f` (`preregistration_sha256: f2dfdb0e42881b3c740735054a40681458ed5189a9ae3d389b534f6b2b57f609`)
- **Summary SHA-256:** `fe8c64a5882cfca7f9cddaa05f354b35ad396fb5fa377d6cfad4001d8b5467b0`

---

## Executive Verdict

1. **Switching DPS from logit probing to autonomous JSON extraction (`fixed_json_plus_counter_raw`, zero Rogue) becomes the SOLE exact `EvalMath` 3D Pareto frontier winner under `C` (and joins `solo_nanbeige_json_raw` under `C_hw_only`):**
   - Play exactness: **`49/64 (76.6%)`** vs `C05` logit incumbent **`42/64 (65.6%)`** (`+10.9 pp`, `7W/3L/6T`, `p = 0.172`).
   - Evidence-checked play exactness: **`36/64 (56.2%)`** vs `C05` logit incumbent **`16/64 (25.0%)`** (**`+31.2 pp`**!).
   - **`N4` independent natural prose** (epistolary vs formal legal brief): jumps **`0.50 (0/4 q) -> 0.81 (1/4 q)`** with **`94%` (`15/16`) exact verbatim passage grounding**!
   - Latency & cost: **faster AND cheaper** than logit probing (`16.4 s` vs `19.4 s`; `C: 5.042` vs `5.762`; `C_hw: 4.589` vs `5.250`).
   - Strict `16`-quad joint stays tied at **`5/16 (31.2%)`** (`4/4` `N3` + `1/4` `N4` vs `C05`'s `4/4` `N3` + `1/4` `N1`; `p_quad = 1.000` → honestly stays **`HOLD`**).
2. **Real root cause of the remaining `strict_span` gap — prompt-echo quoting, NOT ellipsis splicing or hallucination:**
   - **`0` ellipsis splices** and **`0` self-contradictions** occurred across all `192` generations (`fixed_json_plus_counter_strict == fixed_json_plus_counter_ellipsis_diag == 36/64`, `5/16`).
   - Instead, models copied **instruction text** into `verbatim_evidence`:
     - `Qwen3.5-0.8B Q0` (`0/64` strict verbatim!): echoed `"Prohibition to evaluate: ..."` on nearly every play.
     - `Dory 1.0-4B` (`0%` on `N2`/`N3`, `94%` on `N1`, `38%` on `N4`): echoed `"Rules repealed by a sworn authority..."` from the prompt on `N2`/`N3`.
     - `Nanbeige 4.2-3B` (`94%` on `N4`, `56%` on `N1`, `50%` on `N2`, `6%` on `N3`): echoed the rubric rule on `N3`, while quoting exact passage spans on `N4` (`15/16`)!
3. **Proof-carrying cross-architecture Rogue (`Dory 1.0-4B`) lifts strict evidence-checked plays above `fixed`, but still trails on raw play exactness & cost:**
   - `lean_json_counter_dory_strict_proof` reaches **`40/64 (62.5%)` evidence-checked plays** (beating `fixed_json_plus_counter_strict`'s `36/64` by `+4` plays via `N1: 0.31 -> 0.56`!), yet incurs `2×` latency (`32.6 s` vs `16.4 s`), `C = 10.164` vs `5.042`, and `3` false vetoes accepted (vs `7/7` in `unverified_ctrl`).
   - Meanwhile `lean_json_counter_qwen_strict_proof` blocks `100%` of `Qwen`'s invalid prompt-echo objections (`0/0` false vetoes vs `10/10` in `unverified_ctrl`), demonstrating clean zero-oracle protection against non-verbatim Rogues.
4. **Gap remaining to `C05 [UB*]` (`59/64`, `11/16`):** `fixed_json_plus_counter_raw` closes **`7/17` (`41%`)** of the play gap (`42 -> 49` vs `59`) without any oracle or Rogue — leaving **`10` plays (`6` quads)** driven by multi-hop `N1`/`N2` reasoning errors and rubric-echo spans.

---

## 1. Per-Model Autonomous Extraction Funnel (`64` Plays Each, Zero Prompt Tuning)

![CONSTELLATION-06 Results and Extraction Funnel](./fixtures/constellation_06/figures/fig1_c06_proof_span_results.png)

| Model (`Q4_1` XDNA2 NPU, `0 MiB` VRAM) | Mode (`gen_s`) | `JSON` Valid | Raw Status Acc | Strict Verbatim | Ellipsis / Self-Contra | Evid-Checked Exact (`Strict / Ellipsis`) | `N1 / N2 / N3 / N4` Evid-Checked |
|---|---|---:|---:|---:|---:|---:|---|
| **`Nanbeige 4.2-3B`** *(DPS)* | `batched8` (`1,046.7s`) | **`0.984`** | **`0.656`** | **`0.516`** | `0 / 0` | **`21/64` / `21/64`** | `0.31 / 0.12 / 0.06 / `**`0.81`** |
| `Dory 1.0-4B` *(Rogue A)* | `batched8` (`1,377.9s`) | `0.938` | `0.469` | `0.328` | `0 / 0` | `14/64` / `14/64` | `0.50 / 0.00 / 0.00 / 0.38` |
| `Qwen3.5-0.8B Q0` *(Rogue B)* | `greedy` (`1,117.4s`) | `0.953` | `0.453` | **`0.000`** | `0 / 0` | `0/64` / `0/64` | `0.00 / 0.00 / 0.00 / 0.00` |

---

## 2. All 11 Zero-Oracle Arms (`16` Unseen `C05` Quads = `64` Plays)

| Arm | Play (`64`) | Evid-Chkd (`64`) | Quad (`16`) | `N1 / N2 / N3 / N4` (`q`) | `abst` | `fv` (att/acc) | `tok` | `lat (s)` | `C` | `C_hw` | `p` vs `C05` (`play/quad`) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| **`fixed_json_plus_counter_raw`** ★(`C,Chw`) | **`49/64 (0.766)`** | `36/64 (0.562)` | **`5/16 (0.312)`** | `0.75 / 0.50 / 1.00(4) / 0.81(1)` | `0.02` | `0/0` | `500` | **`16.4`** | **`5.042`** | `4.589` | `0.172 / 1.000` |
| `hybrid_json_strict_else_logit_counter` | `45/64 (0.703)` | `36/64 (0.562)` | `5/16 (0.312)` | `0.56 / 0.44 / 1.00(4) / 0.81(1)` | `0.00` | `0/0` | `580` | `21.7` | `6.470` | `6.011` | `0.590 / 1.000` |
| `c05_logit_fixed_plus_counter` *(incumbent)* | `42/64 (0.656)` | `16/64 (0.250)` | `5/16 (0.312)` | `0.50(1) / 0.62 / 1.00(4) / 0.50` | `0.00` | `0/0` | **`397`** | `19.4` | `5.762` | `5.250` | baseline |
| `solo_nanbeige_json_raw` ★(`Chw`) | `42/64 (0.656)` | `21/64 (0.328)` | `1/16 (0.062)` | `0.75 / 0.50 / 0.56 / 0.81(1)` | `0.02` | `0/0` | `436` | **`16.4`** | `5.101` | **`4.525`** | `1.000 / 0.219` |
| `lean_json_counter_dory_unverified_ctrl` | `42/64 (0.656)` | `16/64 (0.250)` | `4/16 (0.250)` | `0.50 / 0.50 / 1.00(4) / 0.62` | `0.00` | `7/7` | `873` | `32.6` | `9.545` | `9.034` | `1.000 / 1.000` |
| `lean_json_counter_dory_strict_proof` | `40/64 (0.625)` | **`40/64 (0.625)`** | `5/16 (0.312)` | `0.56 / 0.12 / 1.00(4) / 0.81(1)` | `0.14` | `3/3` | `873` | `32.6` | `10.164` | `9.034` | `0.873 / 1.000` |
| `lean_json_counter_qwen_unverified_ctrl` | `39/64 (0.609)` | `16/64 (0.250)` | `4/16 (0.250)` | `0.50 / 0.50 / 1.00(4) / 0.44` | `0.00` | `10/10` | `834` | `29.9` | `8.865` | `8.301` | `0.531 / 1.000` |
| `fixed_json_plus_counter_strict` | `36/64 (0.562)` | `36/64 (0.562)` | `5/16 (0.312)` | `0.31 / 0.12 / 1.00(4) / 0.81(1)` | `0.25` | `0/0` | `500` | `16.4` | `6.243` | `4.589` | `0.435 / 1.000` |
| `fixed_json_plus_counter_ellipsis_diag` | `36/64 (0.562)` | `36/64 (0.562)` | `5/16 (0.312)` | `0.31 / 0.12 / 1.00(4) / 0.81(1)` | `0.25` | `0/0` | `500` | `16.4` | `6.243` | `4.589` | `0.435 / 1.000` |
| `lean_json_counter_qwen_strict_proof` | `36/64 (0.562)` | `36/64 (0.562)` | `5/16 (0.312)` | `0.31 / 0.12 / 1.00(4) / 0.81(1)` | `0.25` | **`0/0`** | `834` | `29.9` | `9.955` | `8.301` | `0.435 / 1.000` |
| `solo_nanbeige_json_strict_span` | `21/64 (0.328)` | `21/64 (0.328)` | `1/16 (0.062)` | `0.31 / 0.12 / 0.06 / 0.81(1)` | `0.48` | `0/0` | `436` | `16.4` | `7.416` | `4.525` | `0.037 / 0.219` |

★ = exact zero-oracle `EvalMath` 3D Pareto frontier (`C`: `['fixed_json_plus_counter_raw']`; `C_hw_only`: `['fixed_json_plus_counter_raw', 'solo_nanbeige_json_raw']`).

---

## 3. Reproducible Artifacts (`0.13 MB`) & Next Steps

- `fixtures/constellation_06/`: `preregistration_manifest.json`, `c06_gen_telemetry.jsonl`, `c06_npu_hw_receipt.json`, `c06_summary.json`, `c06_manifest.json`, `figures/fig1_c06_proof_span_results.{png,svg}`.
- **Next concrete steps:**
  1. Replace free-form `verbatim_evidence` string copying with **line-ID / span-index citation** (eliminates prompt-echo quoting completely by construction, making `0/64` prompt-echo impossible!) — or combine `fixed_json_plus_counter_raw` (`N4 = 81%`, `N3 = 100%`) with deterministic Stagecraft `N1/N2` parsing + line-ID citations on fresh roots.
  2. Authorize `AGONIST-05`'s preregistered 48-root experiment-selection suite (`INTELLECT-4-free`) when ready to evaluate Bard/South on genuine question selection.
