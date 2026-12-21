# General-Task Hybrid Tournament (`general_task_tournament_01`) — Voltron 1.4 Mini & Nanbeige 4.1 3B

**Date:** `2026-12-21`
**Branch:** `research/general-task-tournament-01` (base `5ccf479fb84d6c0c8cd58ab6572a554040db279e`, Hard Evals; reference `e2f670058d6b944d65e2b57f4a62af40181d23f3`, Loop Gym 03; **no merges, no default changes**)
**Artifacts:** [`config.json`](config.json) · [`locked_config.json`](locked_config.json) · [`summary_dev.json`](summary_dev.json) · [`summary_confirm.json`](summary_confirm.json) · [`receipts_dev.jsonl`](receipts_dev.jsonl) · [`receipts_confirm.jsonl`](receipts_confirm.jsonl) · [`verified_corrections_dg.jsonl`](verified_corrections_dg.jsonl) · [`fig_tournament.svg`](fig_tournament.svg) · [`fig_tournament.png`](fig_tournament.png)

---

## 1. Executive Decision

**Question:** *Can a small hybrid solve more general tasks per minute by delegating specific steps than a standalone model or a plain two-model team? Which module earns its keep?*

**Clear Decision (Confirmed ONCE on 96 Sealed, Disjoint-Template Confirmation Roots):**
- **Keep for peak exact accuracy:** **`hybrid_single_nan`** (`trm_stab` + `MoLT` + `LDT` + `Nanbeige 4.1 3B` on unresolved decisions only) — **`41.7%` exact** (`27.8%` solvable, `83.3%` abstain, **`0` bad stops**, `4` bad guesses, **`99.4` verified/hr**). Beats the strongest simple arm (`dyad_nan_to_vol` `25.0%`, `27.1` v/hr) by **`+16.7 pp` and `3.67×` throughput**, beats both standalone LLMs (`22.9%`) by **`+18.8 pp`**, beats incumbent `trm_stab` (`20.8%`) by **`+20.9 pp`**, and beats 0-LLM `trm_stab_molt_ldt` (`37.5%`) by **`+4.2 pp`**.
- **Keep for peak LLM-enabled throughput:** **`hybrid_single_vol`** (`hybrid_single_nan__swapped_proposer` — `trm_stab` + `MoLT` + `LDT` + `Voltron 1.4 Mini`) — **`39.6%` exact** (`29.2%` solvable, **`0` bad stops**, **`186.1` verified/hr**, `p95 = 18.4 s`, **`86.8` tok/root**), **`1.87×` faster than `hybrid_single_nan`** and **`6.87×` faster than `dyad_nan_to_vol`**.
- **Keep for sub-200 ms zero-LLM routing:** **`trm_stab_molt_ldt`** — **`37.5%` exact**, **`12,937.6` verified/hr**, `p95 = 153.3 ms`, `0` tokens.
- **Modules that EARNED their keep (leave-one-out on 96 sealed roots):**
  - **`MoLT` strict-prefix visit-depth mixing:** removing it dropped exact success **`−10.5 pp`** (`41.7% → 31.2%`, solvable `27.8% → 11.1%`, `v/hr` `99.4 → 65.5`).
  - **`LDT` certified local membrane (`certify_and_apply_verified`):** removing it dropped exact success **`−3.2 pp`** (`41.7% → 38.5%`), exploded **bad stops `0 → 28`**, and slowed throughput (`99.4 → 90.6 v/hr`).
- **Modules to DROP:**
  - **`CGRT` dual-context restart:** `+0.0 pp` on dev over both `trm_stab` (`39.6%`) and `trm_stab_molt_ldt` (`54.2%`), slower `p95` (`+127 ms`).
  - **`RLT` feedback schedule:** regressed dev from `54.2% → 27.1%` (**`−27.1 pp`**, `rule_switching` `83.3% → 16.7%`) under equal 12-visit budget.
  - **2nd LLM checker (`Voltron` checking `Nanbeige` inside the hybrid):** **`+0.0 pp`** on both dev (`45.8% vs 45.8%`) and sealed confirm (`41.7% vs 41.7%`), slowed `p95` (`37.5 s → 42.7 s`), cut `v/hr` (`99.4 → 86.0`).
- **Did Voltron or Nanbeige buy useful work beyond simpler arms?**
  - **YES — both bought distinct work on standalone & hybrid comparisons.** Across standalone models on the 96 sealed roots, unique solves were `trm_stab: 7`, `voltron_standalone: 9`, `nanbeige_standalone: 5`. Inside the hybrid stack (`hybrid_single_nan` vs all 3 standalones), **`hybrid_single_nan` produced `11` unique solves** no standalone achieved. On `dyad_nan_to_vol`, `Voltron` checker caught `4` real `rule_switching` defects (`22.9% → 25.0%`), and `Voltron` executed **`27/43`** verified `public_verifier` self-repairs (vs `10/43` for `Nanbeige`). However, **once `MoLT + LDT` was enabled, adding a 2nd LLM checker added `0` net solves.**

![General-Task Tournament Results](fig_tournament.png)

---

## 2. Pinned Code, Checkpoints, Runtimes, & Recorded Gaps

- **Repository commits:** base `5ccf479fb84d6c0c8cd58ab6572a554040db279e` (`research/hard-evals-01-stress-suite`); Loop Gym 03 ref `e2f670058d6b944d65e2b57f4a62af40181d23f3` (`gym/loop-gym-03-correctable-infusion`).
- **LLM Checkpoints (pinned in `config.json`):**
  - **Voltron 1.4 Mini (`Q4_K_M`):** `Akahsizrr/voltron-1.4-mini-GGUF` @ `4b4c07641a69` (`1,247,083,840` bytes, `sha256: 9ef7408c4b362cf51e25c8bec592a5246ad7d7d04f31e08dcd50b25e007b1f37`).
  - **Nanbeige 4.1 3B (`Q4_K_M`):** `Edge-Quant/Nanbeige4.1-3B-Q4_K_M-GGUF` @ `e43eda3d0c71` (`2,443,112,576` bytes, `sha256: 043246350c952877b38958a9e35c480419008b6b2d52bedaf2b805ed2447b4df`).
- **Stabilized TRM Checkpoints:** `SkillModule(core="trm_stab", hidden=32, max_ws_sigma=0.92)` (`11,796` params without `MoLTDepthHead`, `11,825` with `MoLTDepthHead`; `ws_sigma1 <= 0.9200`, `ws_sv_gt1 = 0`). Freshly trained strictly on disjoint `train` templates (`512` synthetic roots, `220` steps, seed `17`) because `hard_evals_01` did not commit `.pt` weight files. Exact SHA-256 digests recorded in `config.json`.
- **Runtimes & Hardware (uncontended CPU, `0 MiB` own GPU VRAM):**
  - Because two concurrent jobs held the RTX 5080 during execution, all tournament runs executed cleanly on CPU with `CUDA_VISIBLE_DEVICES=-1` and `GGML_CUDA_ENABLE=0` (`0 MiB` own GPU VRAM; `peak_rss_mb = 11,541.2 MB` confirm / `9,415.9 MB` dev).
  - Voltron 1.4 Mini (`Lfm3ForCausalLM`): `llama-b12686` (`commit 82dd97047`, `-t 10`, `-c 4096`, `/completion`, `cache_prompt=False`, `temp=0`).
  - Nanbeige 4.1 3B (`LlamaForCausalLM`): `llama-prism-b12178-cpu` (`commit 03ec60072`, `-t 10`, `-c 4096`, `/completion`, `cache_prompt=False`, `temp=0`; `2×` faster than `b12686` on CPU at `12.9 t/s`).
  - *Runtime diagnostic note:* `llama-server b13132`'s `--jinja` chat parser hung on Nanbeige 4.1's special tokens, and `-fa on` / `--seed` caused stalls with Voltron under WDDM contention; raw `/completion` with explicit ChatML tags (`--no-jinja --no-warmup`, `cache_prompt=False`) ran deterministically with zero hangs.
- **Recorded Module & Integration Gaps (no lookalikes built under existing names):**
  1. **`Voltron 1.4 Mini` `transmute_m85/` memory sidecar** requires `vLLM` + Linux/SM80 Triton kernels (`vllm_transmute_plugin.py`, `sm80_m85_megakernel.py`); absent on this Windows host, so standalone GGUF was tested.
  2. **`Nanbeige 4.1 3B` vs XDNA2 NPU runner:** `Nanbeige 4.1 3B` is a **32-layer `LlamaForCausalLM`**, incompatible with `Dexy-s-NPU-Runners`'s 22-layer looped `Nanbeige 4.2/4.3` runner.
  3. **Black-box LLM boundaries:** `llama-server` exposes text completion only; `MoLT`/`RLT` do not inject into internal LLM transformer weights.
  4. **`SkillModule` vs `RuleLoop` `molt` flag:** `RuleLoop` has a built-in `molt=True/False` flag; `SkillModule` does not, so `MoLTDepthHead` implements explicit strict-prefix visit-depth mixing over `SkillModule` visit logits.
- **Shared Caps & Symmetric Evidence:** Identical public JSON view/prompt, identical `JSON_SYSTEM_MSG`, `max_total_tokens = 1024` (`first = 180`, `check = 80`, `repair = 180`), `max_loop_visits = 12`, `max_tool_calls = 2` (LDT consumes `1` tool call inside the same cap!). Deterministic `temp=0` exact-prompt calls are memoized on disk (`CachedLLMProxy`); **sealed confirmation sums true measured per-call `elapsed_ms` for every arm even on cache hits.**

---

## 3. Sealed Confirmation Results (96 Roots, Disjoint Templates — Opened Once)

- **Panel:** `4` checkable families × `24` roots (`18` solvable + `6` `ABSTAIN`), strictly disjoint by world/template vocabulary (`harbor_confirm`, `invoice_rec`, `pipeline_cfg`, `registry_confirm_h5`, `schedule_slot`, `station_confirm_h5`) and SHA-256 (`b4f9ee2b643d5a716b715eb7e9e2b179a69adae1dce22dd1217d31758897d001`).

| Arm | Exact | Solv | Abstain | Verified/hr | p95 (ms) | Mean Tok | Esc | Reg vs Best Simple | Bad Stops | Bad Guesses | None | Rule Sw | Multi-Hop | Schema | Plan |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trm_stab` (0-LLM base) | `20.8%` | `0.0%` | `83.3%` | `8,348.9` | `151.7` | `0.0` | `0` | `11` | `28` | `4` | `38` | `16.7%` | `25.0%` | `25.0%` | `16.7%` |
| `trm_stab_molt_ldt` (0-LLM ctl) | `37.5%` | `23.6%` | `79.2%` | **`12,937.6`** | `153.3` | `0.0` | `0` | `10` | `9` | `5` | `38` | `54.2%` | `54.2%` | `25.0%` | `16.7%` |
| `voltron_standalone` | `22.9%` | `15.3%` | `45.8%` | `58.7` | `24,723.6` | `137.9` | `0` | `9` | `17` | `13` | `31` | `41.7%` | `50.0%` | `0.0%` | `0.0%` |
| `nanbeige_standalone` | `22.9%` | `6.9%` | `70.8%` | `29.9` | `47,790.1` | `186.3` | `0` | `3` | `43` | `7` | `31` | `33.3%` | `37.5%` | `8.3%` | `12.5%` |
| `dyad_nan_to_vol` (best simple) | `25.0%` | `9.7%` | `70.8%` | `27.1` | `53,328.8` | `210.0` | `0` | `0` | `0` | `7` | `57` | `41.7%` | `37.5%` | `8.3%` | `12.5%` |
| `dyad_vol_to_nan` (swap) | `24.0%` | `16.7%` | `45.8%` | `29.5` | `42,106.9` | `218.2` | `0` | `9` | `1` | `13` | `31` | `45.8%` | `50.0%` | `0.0%` | `0.0%` |
| **`hybrid_single_nan` (LOCKED)** | **`41.7%`** | `27.8%` | `83.3%` | `99.4` | `37,520.4` | `119.5` | `52` | `6` | **`0`** | **`4`** | `39` | **`54.2%`** | **`66.7%`** | **`25.0%`** | `20.8%` |
| `hybrid_single_nan__no_ldt` | `38.5%` | `23.6%` | `83.3%` | `90.6` | `37,994.7` | `117.4` | `51` | `7` | `28` | `4` | `18` | `50.0%` | `54.2%` | `25.0%` | **`25.0%`** |
| `hybrid_single_nan__no_molt` | `31.2%` | `11.1%` | `91.7%` | `65.5` | `37,529.3` | `124.4` | `62` | `4` | `6` | `2` | `39` | `33.3%` | `45.8%` | `25.0%` | `20.8%` |
| `hybrid_single_nan__with_checker` | `41.7%` | `27.8%` | `83.3%` | `86.0` | `42,692.3` | `129.6` | `52` | `6` | `0` | `4` | `39` | `54.2%` | `66.7%` | `25.0%` | `20.8%` |
| **`hybrid_single_nan__swapped_proposer`** | **`39.6%`** | **`29.2%`** | `70.8%` | **`186.1`** | **`18,377.2`** | **`86.8`** | `52` | `10` | **`0`** | `7` | `20` | **`54.2%`** | **`66.7%`** | **`25.0%`** | `12.5%` |

---

## 4. Dev One-Change-at-a-Time Ladder (48 Roots, Disjoint Templates)

- **Neural/hybrid ladder (0 LLM tokens):** `trm_stab` **`39.6%`** → `+RLT` `39.6%` → **`+MoLT` `45.8%`** (`+6.2 pp`) → `+CGRT` `39.6%` → `+LDT` `39.6%` → `+MoLT+CGRT` `45.8%` → **`+MoLT+LDT` `54.2%`** (`+14.6 pp`) → `+MoLT+CGRT+LDT` `54.2%` (`+0.0 pp`) → `+MoLT+CGRT+LDT+RLT` **`27.1%`** (`−27.1 pp`!).
- **LLM & escalating arms on dev (`48` roots):** `voltron_standalone` `29.2%` (`98.4%` clean EOS stop, `1.6%` truncated), `nanbeige_standalone` `20.8%` (`36.9%` hit 180-token cap emitting `<reason>` prose!), `dyad_nan_to_vol` `20.8%`, `dyad_vol_to_nan` `29.2%`, `hybrid_single_nan` **`45.8%`** (`esc=28/48`), `hybrid_single_vol` `39.6%`, `hybrid_nan_to_vol` `45.8%` (`+0.0 pp` from checker), `hybrid_vol_to_nan` `39.6%` (`+0.0 pp` from checker).
- *Dev `wall_ms` accounting note:* During the dev run, `CachedLLMProxy` returned measured `elapsed_ms` while `summarize_arm` read outer `t0` wall time on cache hits (making cached `dyad`/`hybrid` dev `v/hr` artificially high); this bug was fixed **before** the sealed confirmation run, so all Section 3 `v/hr` and `p95_ms` figures sum true per-call measured latencies.

---

## 5. Unique Repairs & Saved DG Corrections (No DG Training Performed)

- **Standalone unique solves (confirm):** `trm_stab: 7`, `voltron_standalone: 9`, `nanbeige_standalone: 5`.
- **Hybrid vs standalones unique solves (confirm):** **`hybrid_single_nan: 11`**, `voltron_standalone: 5`, `trm_stab: 1`, `nanbeige_standalone: 0`.
- **Hybrid-variant unique solves (confirm):** `hybrid_single_nan: 4`, `hybrid_single_nan__swapped_proposer` (Voltron): `3`, `trm_stab_molt_ldt` (0-LLM): `2`.
- **Verified corrections preserved for future DG training (`verified_corrections_dg.jsonl`, `43` confirm + `20` dev = `63` pairs; ZERO DG training performed):**
  - Confirm (`43`): `voltron-1.4-mini` repaired `27` via `public_verifier` (`7` `rule_switching`, `20` `multihop_evidence`) + `2` via `nanbeige` checker; `nanbeige-4.1-3b` repaired `10` via `public_verifier` (`2` `rule_switching`, `8` `multihop_evidence`) + `4` via `voltron` checker.

---

## 6. Key Failure Modes & Honest Limitations

- **Constructive generation ceiling under `180`-token non-thinking cap:** On `schema_repair` and `state_planning`, both small Q4_K_M models frequently violated exact formatting (`nested "broken_record"` or `"move(u,v) from ..."` prose) or exhausted the 180-token cap (`Nanbeige` emitted `<reason>` prose on `36.9%` of dev calls even with `JSON_SYSTEM_MSG`).
- **Single-seed neural weights (`seed=17`) & CPU-only throughput:** Results establish clear mechanism ordering (`MoLT + LDT + 1-LLM > 1-LLM > Dyad > Solo`), and `hybrid_single_nan` vs `hybrid_single_vol` shows the exact accuracy–throughput frontier (`41.7% @ 99.4 v/hr` vs `39.6% @ 186.1 v/hr`). Running multi-seed training and uncontended GPU latency checks (plus higher token caps or JSON grammar constraints) are the clean next experiments.

---

## 7. Verification

- **Unit tests:** `tests/test_general_task_tournament_01.py` verifies panel sealing/disjointness, exact deterministic verifiers, LDT never eliminating gold, zero ground-truth leak in tensor encoding, JSON/think stripping, `trm_stab` spectral bounds (`ws_sigma1 <= 0.92`, `ws_sv_gt1 == 0`), CGRT contexts `[4, 8]`, and `unique_repairs_matrix`.
- **Hygiene:** Zero personal paths, zero secrets, zero model weights committed (`<= 100 MB` git repo budget), zero merges, zero default changes.
