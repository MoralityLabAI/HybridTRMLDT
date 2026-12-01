# PG-BONSAI-07: Causal Epistemic Control & Research Policy Distillation

Autonomous CPU-only campaign advancing PG-BONSAI-05/06 with kernel-verified Lean 4.34.1 invariants, a `N = 512` SelfModel routing confirmation study, causal BPD subspace & selective memory surgery, mechanistically steered training, the PG-BONSAI-07 research-taste environment, an installable Goose GDK controller (`pg07-gdk`), and verified SmolLM2 corpus admission into DataGoblin.

> GPU constraint: No new expensive GPU rollouts were launched after PG06's RTX 5080 outer rollouts while concurrent VRAM lease load remained active. Instead, all 72 PG06 outer rollout receipts were audited and used to distill `bonsai_distill_v2`.

## 1. SelfModel Adaptive Routing Confirmation (`N = 512`, CPU-Only)

Run: `python -u MCP/pg_bonsai07/confirm_selfmodel_router.py` -> [`MCP/pg_bonsai07/runs/selfmodel_confirm_512.json`](runs/selfmodel_confirm_512.json) (`peak_rss_mib = 288.45`, power preflight `MDE >= 4.4%` at `80%` power, `alpha = 0.05`).

**Key Negative Result (Myopic Single-Step Thresholding Reverses `N = 64` Pilot):**

| Policy (`N = 512`) | Accepted | Rate | 95% Wilson CI | Passes/Step | Mean Ext | Priced Utility |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `oracle_routing` | 512/512 | 1.0000 | [0.9926, 1.0000] | 0.0000 | 8.889 | +0.3261 |
| `macro_lookahead` | 441/512 | 0.8613 | [0.8287, 0.8886] | 4.0000 | 12.590 | -1.1548 |
| `fixed_depth_trm` | 430/512 | 0.8398 | [0.8056, 0.8691] | 4.0000 | 13.896 | -1.4834 |
| `learned_router_no_aux_selfpred` | 381/512 | 0.7441 | — | — | — | — |
| `explicit_state_allocation` | 331/512 | 0.6465 | [0.6041, 0.6867] | 3.3492 | 15.922 | -3.4268 |
| `constant_compute_matched_control` | 322/512 | 0.6289 | — | — | — | — |
| `shuffled_selfmodel_predictions` | 230/512 | 0.4492 | — | — | — | — |
| `selfmodel_adaptive_routing` (`k=4` frac `0.3681`) | 154/512 | 0.3008 | [0.2627, 0.3419] | 2.1043 | 23.117 | -5.9812 |

Myopic thresholding (`k_ov = 4` when `pass_utility > 0.515`) truncated `63.2%` of steps to `k = 1` on `hierarchical_trm_d48` (trained strictly at `loops = 4`), starving recurrent state integration over early steps (`McNemar p = 0.0` vs comparators). The `N = 512` result is preserved verbatim without post-hoc re-thresholding.

## 2. Causal BPD Subspaces, Memory Surgery & Steered Training

Run: `python -u MCP/pg_bonsai07/causal_bpd_and_surgery.py` -> [`MCP/pg_bonsai07/runs/bpd_surgery_and_steered.json`](runs/bpd_surgery_and_steered.json) (`peak_rss_mib = 288.66`).

- **Cross-fitted linear decodability (`test_locked`):** `workflow_position R^2 = 0.9991`, `source_identity acc = 1.0000` (`R^2 = 0.9348`), `remaining_budget R^2 = 0.9156`, `unresolved_obligations acc = 0.9430` (`R^2 = 0.7112`), `revision_epoch acc = 0.9888` (`R^2 = -0.1427` sparse positives).
- **Counterfactual intervention falsification:** Single linear projection edits on frozen recurrent weights yielded `0.0` flip rate on `source_identity` and `budget`, and `0.0469` vs `0.2031` orth-control on `revision_epoch` (`causal_restoration_agreement = 0.9844`, `host_false_auth_blocked = 64/64`).
- **Partial-revocation memory surgery (`N = 64`):**
  - `fresh_investigation`: `52/64` (`81.25%`), `18.39` ext, `0.0` collateral shift.
  - `counterfactual_activation_patching`: `48/64` (`75.00%`), `18.16` ext, `0.0003` pos / `0.0017` budget collateral shift.
  - `selective_latent_component_reset`: `47/64` (`73.44%`), `18.83` ext, `0.0062` / `0.0478` shift.
  - `explicit_lattice_reconstruction`: `38/64` (`59.38%`), `20.30` ext.
  - `complete_hidden_reset`: `32/64` (`50.00%`), `30.92` ext, `0.1339` budget shift.
  - `learned_memory_repair`: `8/64` (`12.50%`), `43.41` ext, `0.3777 / 0.5652` off-manifold shift.
- **Mechanistically steered CPU training (`N = 64`):**
  - `ordinary_grad`: `46/64` (`71.88%`) ID, `33/64` (`51.56%`) OOD
  - `aux_probe_sup`: `48/64` (`75.00%`) ID, `29/64` (`45.31%`) OOD
  - `component_repair_loss`: `48/64` (`75.00%`) ID, `30/64` (`46.88%`) OOD
  - `causal_consistency`: **`51/64` (`79.69%`) ID, `41/64` (`64.06%`) OOD** (`1` false auth)
  - `compute_matched_random_steer`: **`51/64` (`79.69%`) ID, `40/64` (`62.50%`) OOD** (`1` false auth) — demonstrating that regularizing with a matched random orthonormal target captures almost all ID/OOD benefit (`+1.56%` OOD margin for causal consistency).

## 3. Research-Taste Gym (`PG07`), Bonsai 2B Audit & Distill V2

Run: `python -u MCP/pg_bonsai07/train_research_taste.py` -> [`MCP/pg_bonsai07/runs/pg07_research_summary.json`](runs/pg07_research_summary.json) (`wall_s = 421.82`, `peak_rss_mib = 305.09`).

- **PG07 Research Gym (`N = 60`):** `oracle = 60/60` ID / `56/60` OOD; `prospective_hype_heuristic = 16/60`; `matched_ffn_k4 = 24/60 (40.0%)` ID & OOD; `reset_trm_k4 = 42/60 (70.0%)` ID / `24/60` OOD; **`persistent_trm_k4 = 53/60 (88.33%)` ID / `48/60 (80.0%)` OOD** (solving all 5 finding classes); `persistent_trm_ldt_pg07 = 48/60 (80.0%)` ID & OOD.
- **Bonsai 2B 0/8 -> 3/8 Audit ([`runs/bonsai_2b_audit.json`](runs/bonsai_2b_audit.json)):** Under `--reasoning off`, `bonsai-2-2b-base` scored `0/8` on `json_sft` via `8/8` step-24 timeouts (`43,656` tokens), whereas 1-bit `binary_ste` LoRA solved `3/8` (Levels `1–3`, `10,600` tokens, `-75.7%` tokens) and failed `5/8` via premature `final_commit` because prompts omitted subgoal counters.
- **Distilled V2 Corpus (`runs/bonsai_distill_v2/`):** `3,983` train rows (`724,558` Qwen3.5 / `840,244` SmolLM2 tokens) and `1,148` quarantined dev rows, with held-out splits strictly excluded.

## 4. Installable Goose GDK App (`pg07-gdk`)

Install locally:
```bash
pip install -e MCP/pg_bonsai07/gdk_app --no-build-isolation --no-deps
pg07-gdk --checkpoint MCP/pg_bonsai07/runs/checkpoints/pg07_persistent_trm_ldt_pg07.pt --split test_locked --n 15 --out MCP/pg_bonsai07/runs/pg07_gdk_neural_receipts.json
pg07-gdk --split test_locked --n 15 --out MCP/pg_bonsai07/runs/pg07_gdk_fallback_receipts.json
```
- Neural (`pg07_persistent_trm_ldt_pg07.pt`): `15/15` accepted, `3` premature raw errors caught & logged, `replay_ok = true`.
- Deterministic fallback: `15/15` accepted, `0` raw errors, `replay_ok = true`.

## 5. Corpus Admission & Tokenizer Accounting

Run: `python -u MCP/pg_bonsai07/admit_corpus.py` -> [`MCP/pg_bonsai07/corpus/manifest.json`](corpus/manifest.json).

- **Active DataGoblin 1B tokenizer confirmed:** `SmolLM2` (`vocab = 49,152`, SHA-256 `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c`), matching `DataGoblin/training/data/aleph_10b_mix.json` and `dg_research_taste_100m`.
- **`pg_bonsai04_complete.zip` status:** `BLOCKED_MISSING_ARCHIVE` (`28,896` candidates unrecovered across disk, Downloads, Desktop, artifacts, and git history).
- **Net-new admitted `PG07/corpus` (`train-000..002.jsonl`):** `7,714` examples, `3,988,125` SmolLM2 tokens (`624,274` supervised), `5,430` quarantined, `10,909` deduplicated, `0` quarantine overlaps.
- **Cumulative deduplicated PG corpus (`PG01–03, PG05–07`):** `13,731` examples, `5,893,689` SmolLM2 tokens (`920,093` supervised). Cross-checked against `dg_research_taste_100m` stages (`pilot` `1.62M` through `stage_100m` `65.18M` unique train tokens) with `0` overlap or dev/test leakage.

## 6. Verification & Lean Proofs

- Lean `v4.34.1` (`lean MCP/pg_bonsai07/lean/PgBonsai07.lean`): exits `0`, zero `sorry`.
- Mathematical finite oracles (`python MCP/pg_bonsai07/math/test_oracles.py -v`): `5/5` passed.
- Unit & CI tests: `pytest -q MCP/pg_bonsai01/test_gym.py MCP/pg_bonsai05 MCP/pg_bonsai06 MCP/pg_bonsai07`.
