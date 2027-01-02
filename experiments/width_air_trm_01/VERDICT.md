# WIDTH-AIR-TRM-01 — Claim-Local Verdict

- **Overall Verdict:** **CONDITIONAL / REGIME-SEPARATED RESULT (`1/4` Preregistered Gates Passed — `Gate 2b PASS`, `Gates 1, 2a, 3 FAIL`)**
- **Sealed Receipts:**
  - `receipts/phase0_preflight.json` (`b386548f45421719a986c05d12b805430f3f615185aff060a1a32d42290877bb`)
  - `receipts/phase1_track1_train.json` (`e8acf0532478c28c6f4dd5b61d3febdd34b4f14b782cca1c3d3543033193c93f`)
  - `receipts/phase2_track1_eval.json` (`2381c9d5039726550e579dfc2a478c88d9f0657cddb99c2f0640211ba0113f7e`)
  - `receipts/phase3_track2_composition.json` (`612a028641efb6391afc9c6267049d0b880c06931279690decef2f570e8f5ffb`)

## What Is Banked (Positive, Reproducible, Cold-FLOP-Honest)
1. **Gate 2b PASS — Explicit AIR KL Anchoring Beats Matched-Data Replay-CE on Base Retention Under Strict Cold FLOP Parity:** Even after billing `5.06 TFLOPs` for frozen-base teacher logit precomputation out of its `65.0 TFLOPs` ceiling, `width_growth_air` beats matched-data `width_growth_replay_ce` by **`+8.81 pp` on Base `K=3` Retention** (`0.8711 vs 0.7830`, `CI95 = [+2.52, +15.41] pp`, `p_holm = 0.0152`) while staying non-inferior on `combined_240` (`0.6125 vs 0.6069`, `#1` overall) and boosting strictly unseen OOD `automaton_promptbook` by **`+13.9 pp`** (`0.528 vs 0.389`, replicated on AdamW `+11.1 pp`: `0.486 vs 0.375`).
2. **Dense Inference Speed Advantage:** Function-preserving SwiGLU width growth (`+5.1%` params) eliminates LoRA's runtime wrapper overhead (`86.27 ms` vs `109.42 ms`, **`21%` faster `B=1` inference**), sitting on the 2D solve-latency Pareto frontier alongside `width_growth_new_only` and `width_growth_frozen_core_air`.

## What Is Rejected / Scoped (Honest Negatives)
1. **Gate 1 FAIL (Underpowered Architecture Margin Under Shifted Continual Budget):** `width_growth_air` beat both `adamw_air` (`+2.08 pp`, `2/3` seeds) and `lora_air` (`+2.64 pp`, `3/3` seeds) on `combined_240`, but neither crossed `p_holm < 0.05` (`p_holm = 0.165`) once cold teacher FLOPs and `K=4` shift were imposed.
2. **Gate 2a FAIL (Plasticity–Stability Tradeoff on `OOD K=4`):** Fixed `lambda_kl = 0.50` slowed `K=4` acquisition (`0.204` vs `0.259` `width_growth_replay_ce` and `0.269` `adamw_replay_ce`), making `Replay-CE` better on `worst_slice` (`OOD K=4`) while `AIR` dominated retention and OOD topology transfer.
3. **Mechanistic Rejection of Frozen-Core SwiGLU Extension (`width_growth_frozen_core_air`):** Despite `0.0` base-weight drift and lossless dense merge (`77.55 ms` fastest inference), training only `+98` added SwiGLU neurons lost significantly to both full-plasticity `width_growth_air` (`-7.50 pp`, `p_holm_global = 0.0078`) and matched-trainable-param `lora_air` (`-4.86 pp`, `p_holm_global = 0.0240`).
4. **Gate 3 FAIL (Track 2 Low-Data Action-vs-Rollout Divergence):** Across `16` balanced specialist pairs (`~160` DEV transitions/pair, `10.0 TF` cold), full-plasticity `width_growth_air` won `#1` single-step `worst_slice` (`0.7793`, `p_holm = 0.0018` vs base; `p_holm = 0.0320` vs `lora_replay_ce`) but **degraded closed-loop rollouts (`0.5312 vs 0.6250` base, `p_holm = 0.0270`; vs `lora_replay_ce` `0.6094`, `p_holm = 0.0270`)**. Do **not** use full-plasticity width growth for low-data adapter composition; use frozen-core `LoRA + Replay-CE / AIR` instead.

## Next Step
- **Inky Math/MRMB Composition:** Use frozen-core `LoRA` with a matched-data sweep over `lambda_kl ∈ {0.0 (Replay-CE), 0.15, 0.50 (AIR)}` scored on end-to-end verified completion (never single-step accuracy alone).
- **Stagecraft Continual Scaling:** Test annealed/lower `lambda_kl ∈ [0.15, 0.25]` on full-plasticity `width_growth_air` to retain the `+14 pp` OOD `automaton_promptbook` and `+8.8 pp` retention gains without throttling `K=4` acquisition.
