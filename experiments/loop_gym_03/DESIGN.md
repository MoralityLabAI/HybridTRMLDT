# Loop Gym 03 — Correctable Skill Infusion with BPD Null-Space and Late-Visit Retention

## Motivation from Loop Gym 02

In [Loop Gym 02](../loop_gym_02/RESULTS.md) (`4efc55b8`), two diagnostic findings motivated this follow-up:

1. **Non-mistake selection waste.** Visit-sensitivity prioritization improved depth-7 proof completion over the frozen RLT (`39.75%` vs `37.11%`, `+2.64 pp`), but trailed score-only prioritization (`41.02%`) by `-1.27 pp`. Inspection of selected examples revealed that a large local intervention response often flagged dead rivals the model already strongly disfavored (e.g., clean logit `-5.9750`), spending gradient budget on already-solved rankings rather than active errors.
2. **Unprotected tied-weight interference.** Writing a shared rank-4 update to `out.weight` across all six visits produced `41` depth-7 rescues alongside `25` regressions (`41/25`). At the same time, single-visit interventions showed `5.18x` larger mean logit leverage at visit 6 (`0.58373`) than at visit 3 (`0.11277`) on head 0, suggesting that early-visit writes risk corrupting trajectories that already converge.

Loop Gym 03 tests whether replacing raw visit-sensitivity curation with a **four-signal correctability curriculum** and protecting the reversible `out.weight` write via **float64 BPD null-space projection** and **visit-decoupled `late_only` execution** improves deep proof completion while suppressing regressions.

---

## Architecture and Module Boundaries

To preserve 100% backward compatibility with all existing tests **and** keep Loop Gym 02's recorded SHA-256 source receipts ([`experiments/loop_gym_02/cpu/plan.json`](../loop_gym_02/cpu/plan.json)) intact, Loop Gym 03 extends `research_gym/skill_infusion/` via four additive sibling modules:

| Module | Role |
| --- | --- |
| [`research_gym/skill_infusion/Certificates03.lean`](../../research_gym/skill_infusion/Certificates03.lean) | Lean 4.19.0 kernel obligations (`Derives`, `reject`, `Robust`, `LateContrast`, `RescueContrast`, `rescue_directional`, `earlyVisitsUnchanged`, `RetentionBound`), zero `sorry`, zero custom axioms. |
| [`research_gym/skill_infusion/retention.py`](../../research_gym/skill_infusion/retention.py) | Float64 Tikhonov BPD null-space projector (`bpd_nullspace_basis`, `bpd_nullspace_update`, `bpd_nullspace_project`, `keep_leak`), `LateOnlyRuleLoop` (`step >= K // 2`), opt-in reversible bundle I/O (`save_protected`, `load_protected`). |
| [`research_gym/skill_infusion/correctable.py`](../../research_gym/skill_infusion/correctable.py) | Signals 1–3 curation (`counterfactual_rescue`, `attempt_correctable`, `priority_key`) and fail-closed Lean 4.19.0 batch certification (`certify_03`). |
| [`research_gym/skill_infusion/loop03.py`](../../research_gym/skill_infusion/loop03.py) | Fresh disjoint cohort generator (`dataset03`), calibration routers, 7-arm × 4-seed closed-loop runner (`run_seed03`). |

---

## The Four Signals

### Signal 1 — Logical Validity (Host + Lean 4.19.0)
LDT restricts elimination proposals to the chosen root rival's premise cone (`curate.cut`) via the verified membrane (`research_gym.core.hybrid`). Only independently refuted rivals advance; CGRT (`K=2, 4`) searches the surviving rule frontier under the 18-expansion curation cap for a positive Horn proof `path` starting with root rule `good = path[0] != bad`. Lean 4.19.0 checks both the positive derivation (`proof_i`) and the closed countermodel (`dead_i : reject`).

### Signal 2 — Mechanistic Relevance (Head × Visit Contrast)
Single-token, single-head, single-visit interventions (`probe.observe`, dose `0.30` of head Frobenius norm, with sibling-zero and terminal-proposal clamp checks) measure early (`visit 3`) and late (`visit 6`) logit shifts against equal-dose random rank-1 controls. Admission requires quantized contrast excess `>= 14` (`Robust`, certified under `±1` rounding error in Lean 4.19.0) and explicitly certifies `LateContrast` whenever visit-6 contrast strictly dominates visit-3 contrast by `>= 9` quantized units.

### Signal 3 — Correctability (Competitive Mistake + Counterfactual Rescue vs Matched Sham)
Requires **both**:
1. **Competitive mistake (3a):** Under standalone `K=6` RLT scoring (no LDT, no CGRT, cap `2*depth + 1 = 13`), the refuted rival `bad` either competes closely with or outranks `good` (`z[good] - z[bad] <= 1.0`), causes standalone bounded search to fail, or degrades search relative to masking `bad` out.
2. **Counterfactual temporary-edit rescue (3b):** Without mutating the model, compute a 1-step projected gradient temporary edit `delta_cf` along `basis(net)` (`rank <= 4`, exact norm `RADIUS * ||W||_F = 0.05 * ||W||_F`) and a norm-matched random-edit sham `delta_sham = a_rand @ basis(net)` rescaled to `||delta_sham||_F == ||delta_cf||_F`. Run standalone `K=6` bounded search under both temporary edits. Admission requires quantized margin gain `cf_gain_q >= sham_gain_q + 14` (Lean-certified `RescueContrast`) AND either a strict bounded-search win over both frozen base and sham (`search_rescued`), or a non-degrading directional margin gain `>= 0.05` above the norm-matched sham. Eligible pairs are prioritized with strict search rescues and root-ranking flips first.

### Signal 4 — Retention (BPD Float64 Null-Space + Visit-Decoupled `late_only`)
All adapters preserve the Loop Gym 02 safety contract: `rank <= 4`, `||delta||_F <= RADIUS * ||W_base||_F` (`RADIUS = 0.05`), exact `base_id` / `net_id` SHA-256 verification, and `enable=False` default rollback.

1. **BPD Float64 Tikhonov Null-Space Projection (`mode = "bpd_nullspace"`):**
   - Collect non-padded pre-`out.weight` activations `X_keep` (`[M, 24]`, float64) from **strictly disjoint** depth-4 (`retention_short`, 64 roots) and depth-7 (`retention_deep`, 64 roots) retention pools, filtered to roots already solved by the frozen RLT (zero overlap with evaluation roots `short` and `deep`).
   - Extract the float64 SVD orthogonal complement `N` (`[24, d_null]`, `min_null_dim = 8`) of the top `98%` energy subspace `X_keep_sub` (capturing `>= 98%` of solved retention variance while preserving active steering leverage in `N`).
   - Optimize `Z` (`[24, d_null]`) strictly inside `span(N)`, cap to `rank <= 4` in float64, re-project `D = N @ (N.T @ D)`, and clamp `||D||_F <= RADIUS * ||W_base||_F`.
   - Guarantees exact float64 protected-subspace leak `keep_leak_subspace_f64 <= 1e-12` (certified via Lean `RetentionBound`), while transparently logging both `keep_leak_subspace_f64`, float32-materialized `keep_leak_subspace_f32`, and un-truncated empirical `keep_leak_full_f64`.
2. **Visit-Decoupled `late_only` + BPD Null-Space (`mode = "late_only_bpd"`):**
   - `LateOnlyRuleLoop` applies `delta` **only** on visits `step >= K // 2` (`step in {3, 4, 5}`, i.e., 1-based visits `4..6` of `K=6`). Early visits `1..3` run the frozen `base.out` untouched (bit-for-bit invariant, formalized by induction in `Certificates03.lean::earlyVisitsUnchanged`).
   - Collects `X_keep_late` only on late visits `4..6` of solved retention roots so the entire null-space budget protects late-visit readouts directly where leverage is highest.

---

## Controlled 7-Arm Protocol

- **Seeds:** `17, 29, 43, 71` (CPU-only, `CUDA_VISIBLE_DEVICES=""`, deterministic PyTorch).
- **Disjoint Fresh Cohorts (`namespace = "loop-gym-03"`):** Verified `0` unfolded-graph signature overlap with all 1,600 `loop_gym_02` (`infusion01`) roots, all 512 `infusion-gate01` roots, and across all internal splits (`train=768`, `calibration=64`, `retention_short=64`, `retention_deep=64`, `round1=128`, `round2=128`, `short=256`, `deep=256`).
- **Matched Pair Budget:** Every trained arm uses the exact same number of Lean-certified training pairs per round (`min(12, min_arm_eligible)` across 2 rounds = up to 24 pairs/seed, matching Loop Gym 02).
- **Seven Arms:**
  1. `frozen`: Frozen RLT (`K=6`).
  2. `scores`: Score-only prioritization, unprotected tied `out.weight` (reproduces Loop Gym 02 champion on fresh roots).
  3. `visit`: Visit-sensitivity prioritization, unprotected tied `out.weight` (Loop Gym 02 mechanistic baseline).
  4. `correctable_tied`: Signals 1+2+3, unprotected tied `out.weight`.
  5. `correctable_sham`: Norm-matched random rank-4 edit (`||delta_sham||_F == ||delta_correctable_tied||_F` per round) verifying whether rescue is directional rather than random weight jitter.
  6. `correctable_bpd`: Signals 1+2+3+4, BPD null-space protected tied `out.weight`.
  7. `correctable_late_bpd`: Signals 1+2+3+4, visit-decoupled `late_only` (`k >= K // 2`) + BPD null-space protected reversible write.

## What Lean 4.19.0 Certifies — and Does Not Certify

- **Certified by Lean 4.19.0:** Every admitted positive Horn derivation, every refuted rival countermodel, every quantized mechanistic contrast (`Robust`, `LateContrast`), every quantized counterfactual rescue contrast (`RescueContrast`), every abstract early-visit schedule invariance proof (`earlyVisitsUnchanged`), every quantized BPD subspace leak bound (`RetentionBound <= 1e-12`), and every distinct evaluation proof term found across all 7 arms × 4 seeds.
- **Conditional caveats:** PyTorch and NumPy compute the FP32 logits and FP64 SVD projections; Lean verifies the finite arithmetic and logical obligations over host-recorded measurements and does not formally verify PyTorch/NumPy execution or out-of-distribution generalization. All exploratory runs remain development-only (`promotion_authorized = false`) with bundles disabled by default.
