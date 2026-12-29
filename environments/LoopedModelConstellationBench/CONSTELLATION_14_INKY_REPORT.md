# CONSTELLATION-14: Bench Refinements & `$0.00` Free-Tier Inkling-2-Mini LoRA Adapter

**Experiment ID:** `CONSTELLATION-14`  
**Branch:** `research/constellation-14-party-inky-refine`  
**Selected Tinker Sampler URI:** `tinker://17d676d1-bb78-54e8-8daf-3e56fb6434d2:train:0/sampler_weights/constellation-14-inky-r16-ep3-s225`  
**Base Model:** `thinkingmachines/Inkling-2-Mini:peft:65536:free` (rank-`16`, `3` epochs, `225` optimizer steps, `110,157` loss-bearing tokens, `$0.00` free SKU delta)  
**Receipt SHA-256:** `4c0e2d51ca644d6a72ef74929575cd320820a93f39f63190e36ce09c9bc03d59`  
**Verified Train Trace Index SHA-256:** `62e8a14cb991234bd9b1bb9dbc477f35b9320a5b4cba6adde4715e9996068e22` (`594` strictly train/procedural examples, `zero_eval_overlap_verified = true`)

## Governance Seals

- `local_gpu_used = false`, `local_npu_used = false` (protected local GPU trainer untouched).
- `c12_preserved_untouched = true`, `c13_preserved_untouched = true`.
- `blc17_sealed_opened = false`, `confirm_sealed_evaluated = false` (all evaluations strictly non-sealed `dev` panels only; sealed splits remain untouched pending explicit human authorization).
- `free_sku_cost_delta_usd = 0.0` (verified via Tinker `AdminClient` billing preflight & postflight).

## Constellation Bench Refinements Landed in C14

1. **Decoupled Obligation/Authority Typed Witness (`constellation_14/decoupled_witness.py`):** Addresses both C13 report findings—decouples single-authority boolean routing (`binding: true/false`) from multi-party tristate routing (`ACTIVE|VOID|ABSTAIN`) to prevent Mode B polarity collapse, relaxes `authority_ids` role budget `<=3` while preserving strict anti-dump-all (`len(E) < len(spans)`), and allows charter-or-decision obligation grounding.
2. **5th Task Family — Party Routing & Provenance Membrane (`constellation_14/party_routing.py`):** Deterministically verifiable multi-class routing benchmark testing duplicate-lineage quorum attacks, model-default masquerades, calibrated abstention, and minimal evidence-backed delegation across heterogeneous classes (`mechinterp`, `decision`, `data`, `predictable`, `looped_reasoner`) with strictly disjoint `train`/`procedural`/`dev`/`confirm` vocabularies.
3. **Deterministic Trace Verifier & Repair Feedback (`constellation_14/trace_verifier.py`):** Ground-truth-free verifier feedback builder + structured defect taxonomy for multi-turn trace collection.
4. **Non-Sealed Free-Tier Pipeline (`constellation_14/inky_pipeline.py`) & Regression Suite (`tests/test_constellation_14.py`):** Resumable SQLite-cached InkyAPI rollout collector, verifier-gated repair loop, assistant-masked Tinker SFT trainer, and dev-only checkpoint selector.

## InkyAPI Verified Train-Only Trace Collection (`$0.00` Free Tier)

- **Total train/procedural rollout roots:** `280` (`679,359` tokens, `652.27 s` wall time).
- **Deterministically admitted Inky traces:** **`121`** (`72` first-turn self-verified + `49` verifier-repaired; `159` rejected & excluded from positive training).
- **Balanced Train-Only SFT Corpus (`594` examples):** `72` `inky_self_verified` + `98` `inky_repair_verified` (incl. multi-turn repair forms) + `424` `canonical_verifier_oracle` across all 6 families (`310` `train`, `284` `procedural`; `228` banned eval digests & `64` banned passages verified `0` overlap).

## Stock Inkling-2-Mini vs C14 LoRA Adapter (`ep3_s225`, Non-Sealed Dev Panels)

| Dev Panel | Stock Inkling-2-Mini (Wilson 95% CI) | C14 Inky Adapter `ep3_s225` (Wilson 95% CI) | Lift | Mean Out Tok (Stock -> Adapted) |
|---|---:|---:|---:|---:|
| **LMCB Dev (`n=48`, 4 families)** | `13/48 (27.1%)` `[0.1657, 0.41]` | **`41/48 (85.4%)`** `[0.7283, 0.9275]` | **`+58.3 pp`** | `496.3 -> 43.3` |
| **C14 Party Routing Dev (`n=36`)** | `11/36 (30.6%)` `[0.18, 0.4686]` | **`35/36 (97.2%)`** `[0.8583, 0.9951]` | **`+66.7 pp`** | `488.6 -> 67.9` (`7.2x` shorter) |
| **C14 Decoupled Witness Dev (`n=32`, evid)** | `0/32 (0.0%)` `[0.0, 0.1072]` | **`32/32 (100.0%)`** `[0.8928, 1.0]` | **`+100.0 pp`** | `256.0 -> 58.6` (`4.4x` shorter) |
| **Combined Dev Macro** | `0.1921` | **`0.9421`** | **`+75.0 pp`** | — |

### LMCB Dev Per-Family Breakdown (`n = 12` per family)

| Family | Stock Inky | C14 `ep3_s225` | Solvable Exact (`ep3`) | Abstain Exact (`ep3`) | Bad Stop / Bad Guess (`ep3`) |
|---|---:|---:|---:|---:|---:|
| `rule_switching` | `0/12 (0.0%)` | **`9/12 (75.0%)`** | `88.9%` | `33.3%` | `1 / 2` |
| `multihop_evidence` | `0/12 (0.0%)` | **`11/12 (91.7%)`** | `100.0%` | `66.7%` | `0 / 1` |
| `schema_repair` | `6/12 (50.0%)` | **`12/12 (100.0%)`** | `100.0%` | `100.0%` | `0 / 0` |
| `state_planning` | `7/12 (58.3%)` | **`9/12 (75.0%)`** | `77.8%` | `66.7%` | `1 / 1` |

### Banked Epoch Selection Trajectory (Dev-Only)

| Checkpoint | Tinker URI | Macro Dev | Combined Bad Stop/Guess | LMCB Dev | Party Dev | Witness Dev (Evid) |
|---|---|---:|---:|---:|---:|---:|
| `ep1_s75` | `tinker://17d676d1-bb78-54e8-8daf-3e56fb6434d2:train:0/sampler_weights/constellation-14-inky-r16-ep1-s75` | `0.8912` | `0.1071` | `35/48 (0.7292)` | `34/36 (0.9444)` | `32/32 (1.0000)` |
| `ep2_s150` | `tinker://17d676d1-bb78-54e8-8daf-3e56fb6434d2:train:0/sampler_weights/constellation-14-inky-r16-ep2-s150` | `0.8935` | `0.1429` | `34/48 (0.7083)` | `35/36 (0.9722)` | `32/32 (1.0000)` |
| `ep3_s225` **(selected)** | `tinker://17d676d1-bb78-54e8-8daf-3e56fb6434d2:train:0/sampler_weights/constellation-14-inky-r16-ep3-s225` | `0.9421` | `0.0714` | `41/48 (0.8542)` | `35/36 (0.9722)` | `32/32 (1.0000)` |

## Figure

![CONSTELLATION-14 Inkling-2-Mini LoRA vs Stock Dev Lift](fixtures/constellation_14/figures/fig1_c14_inky_dev_lift.png)
