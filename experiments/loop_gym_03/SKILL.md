# Skill — rank Horn proof branches with a BPD null-space and late-visit reversible RLT adapter

## Trigger

Use for a bounded synthetic Horn proof search in the loop combination gym when testing opt-in reversible branch-ranking adapters with BPD null-space retention (`bpd_nullspace`) or visit-decoupled late-visit writes (`late_only_bpd`). This is an exploratory research skill; the frozen base RLT remains the default (`enable=False`).

## Objective

Return nonnegative per-rule priority costs for host-owned best-first Horn proof search while preserving exact base-model rollback, exact SHA-256 tamper verification, zero hard deletion authority, and documented retention bounds (`keep_leak_subspace_f64 <= 1e-12`, and bit-for-bit early-visit invariance `k < K // 2` for `late_only_bpd`).

## Required inputs

A topologically ordered `research_gym.loop_gym.horn.Graph` with nullary, unary, or binary rules and three terminal root tactics, plus a compatible Loop Gym 03 `.npz` bundle under `experiments/loop_gym_03/bundles/`. No oracle labels, teacher lengths, or countermodels are model inputs.

## Action schema

`experiments.loop_gym_03.branch_skill.rank(bundle, graph, enable=False)` returns:

- `costs`: nonnegative per-rule priority costs in graph order (lower cost = higher priority),
- `model`: exact SHA-256 digest (`base_id` when disabled, `net_id` when enabled),
- `adapter_enabled`: boolean activation flag,
- `late_only`: whether the active model uses visit-decoupled `LateOnlyRuleLoop`,
- `early_visits_unchanged`: (when `enable=True` and `late_only=True`) runtime verification that visits `1..3` match the frozen base bit-for-bit.

## Procedure

1. Load the bundle via `research_gym.skill_infusion.retention.load_protected(bundle, enable=enable)`. Verify `base_id` unconditionally; when `enable=True`, validate `||delta||_F <= (0.05 + 1e-6) * ||W_base||_F`, materialize the recorded `mode` (`tied`, `bpd_nullspace`, or `late_only_bpd`), and verify `net_id`. Reject tampered bundles fail-closed.
2. Score the graph in a single standalone `K=6` RLT forward pass (no LDT, no CGRT).
3. Hand costs to the host search loop (`horn.search` with cap `2 * depth + 1`). Missing proofs within the cap are abstentions.

## Verifier contract

- Runtime CLI calls perform Python proof-term replay (`horn.proof_term`) only and never emit training certificates.
- All training bundles under `experiments/loop_gym_03/bundles/` were produced strictly after fail-closed Lean 4.19.0 certification (`Certificates03.lean`: `1,438` training theorems + `348` unique evaluation proofs, zero `sorry`, zero custom axioms).

## Termination and rollback

Stop upon a replayed proof or exhaustion of the expansion cap. Roll back instantaneously by omitting `--enable` (or passing `enable=False`): `load_protected` returns the exact unmodified frozen `RuleLoop` (`weights_id == base_id`). Because the exploratory gate was not met (`promotion_authorized = false`), keep all adapters disabled by default.

## Reproducible examples

Run from the repository root (`CUDA_VISIBLE_DEVICES=""`):

```sh
# 1. Seed 71 BPD rescue over Frozen RLT on fresh depth-7 root loop-gym-03/deep/30/0
python -m experiments.loop_gym_03.branch_skill \
  --bundle experiments/loop_gym_03/bundles/correctable_bpd-seed71.npz \
  --root loop-gym-03/deep/30/0
python -m experiments.loop_gym_03.branch_skill \
  --bundle experiments/loop_gym_03/bundles/correctable_bpd-seed71.npz \
  --root loop-gym-03/deep/30/0 --enable

# 2. Seed 71 regression prevented by BPD vs unprotected tied write on loop-gym-03/deep/13/0
python -m experiments.loop_gym_03.branch_skill \
  --bundle experiments/loop_gym_03/bundles/correctable_tied-seed71.npz \
  --root loop-gym-03/deep/13/0 --enable
python -m experiments.loop_gym_03.branch_skill \
  --bundle experiments/loop_gym_03/bundles/correctable_bpd-seed71.npz \
  --root loop-gym-03/deep/13/0 --enable

# 3. Verify exact early-visit invariance on visit-decoupled late_only + BPD bundle
python -m experiments.loop_gym_03.branch_skill \
  --bundle experiments/loop_gym_03/bundles/correctable_late_bpd-seed17.npz \
  --root loop-gym-03/deep/0/0 --enable
```

On `loop-gym-03/deep/30/0`, the frozen base exhausts 15 expansions (`replayed_term: null`), while `correctable_bpd-seed71.npz --enable` finds a valid depth-7 proof. On `loop-gym-03/deep/13/0`, unprotected `correctable_tied-seed71.npz` regresses to exhaustion (`15` expansions, `null`), while `correctable_bpd-seed71.npz` preserves the frozen 9-expansion proof.
