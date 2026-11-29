# Survey: gyms and mathematics behind LOOP-ARCHITECT-01 (2026-11-29)

This is a read-only survey of the DataGoblin gyms, the LoopedTransformers mathematics, and
the Compactification-Theory mathematics, together with the MOLT-GOBLIN results in this
repository. Each item names its source. "Gym family" says how the item became an exercise
in `gym.py`. Survey items not re-checked here are marked *(survey)*.

## 1. DataGoblin training gyms

| Gym / module | What it provides | Used for |
| --- | --- | --- |
| `training_gym/` (docs/training_gym.md, evaluation.py, candidate.py) | `looping_transformer_jack_in_box` candidate: shared block, persistent state token, learned halt, hard loop cap, ponder cost. Controls: one pass, untied depth, shuffled loop state, fixed loops. Scorer: decision accuracy, F1, Brier, ECE, AURC, nontermination. Only stage 0 executes *(survey)* | Control vocabulary behind `matched_control` and `attribution` |
| `rlt_gym/tasks.py` | Seven synthetic families with exact `verify()`. `experiment_plan` checks arms, replicates, run cap, split custody and an independent verifier, making it the closest existing experiment-design verifier *(survey)* | Pattern for `frontier_select` and `attribution` |
| `rlt_gym/rlt_revision.py`, `rlt_trm*.py`, `rlt_hrm_*.py` | Two-turn rule revision; TRM refinement loops; LDT stopping at depths 6/10 *(survey)* | Background; earlier work in this series used these directly (molt_retention, molt_episode) |
| `rlt_gym/inkling.py`, `nnsight_probe.py` | Inkling pass-count sweeps (1–10 passes), per-pass probes and lesion interventions *(survey)* | Background |
| `training_gym/molt_goblin.py`, `molt_retention.py`, `molt_episode.py` | MOLT-GOBLIN-01 planning, retention and episode fixtures | MOLT-02/03 lineage |
| Exports: `rlt_gym/corpus.py` (aleph_corpus.v1), `research_model_exports.py` (research_model_training.v1), `teachers.py` | Row formats for verified demonstrations and research traces | MOLT-02/03 trajectory exports |

Gap the survey found: **no DataGoblin gym had an exact verifier for architecture design**.
LOOP-ARCHITECT-01 adds one: `design_budget` and `matched_control` compile every answer
through the MOLT-GOBLIN factory.

## 2. LoopedTransformers mathematics

| Statement | Source | Status | Gym family |
| --- | --- | --- | --- |
| Training token-block visits = S·B·T·R; forward block calls = S·R | experiments/molt_goblin_v1/README.md §2 | Checked (262,144 at S=256, B=32, T=8, R=4) | `visit_accounting` |
| Prefix K/V projections: T(T−1)/2 for the sequential reference, T−1 for the append-only cache | molt_goblin_v1/STUDY_V2.md | Parity tests (120 vs 15 at T=16) | `visit_accounting` |
| Strict-prefix recurrence reaches the topological fixed point after D synchronous updates, with D = max(1 + max over parents) | molt_goblin_v1 pilot, HybridTRMLDT docs/molt_prefix_memory_hybrid_v1.md, `prefix_memory.bound` | Executable tests | `prefix_depth`, `invalidation` |
| Analytic loop FLOPs = 24·T·d² + 4·T²·d | experiments/compute_retain_reuse_v1/crrbench/flops.py | Checked *(survey)* | `visit_accounting` |
| NRF-01 contraction certificate: r_i = 1 − η_i + 2η_i q_i, q_i = Σ_k \|a_ik\|(\|u_i\|/2)^k, Γ = Π r_i; if Γ < 1, error ≤ ‖Q(y) − y‖/(1 − Γ) | LoopedTransformers-inkfp02 experiments/numerical_range_fixed_point_v1 | Exact-rational unittests *(survey)* | `contraction_certificate` |
| Spectral sampling rank m·\|offsets\|, nullity m(d − \|offsets\|) | spectral_state_cost_v0 | unittest *(survey)* | not used |
| AF08 margin \|Δm\| ≤ K‖δ‖; AF14 bounded progress T(v) ≤ b·d(v) | docs/research/AF08, AF14 | Hand proofs; abstract Lean chain *(survey)* | not used |
| Empirical: at matched FLOPs real layers beat loops (KL 0.29 vs 0.46); controller gain does not transfer to held-out lengths | recurrent_recovery_laco_v1, compute_retain_reuse_v1 *(survey)* | Reports | Consistent with MOLT-03 below |

## 3. Compactification-Theory mathematics

| Statement | Source | Status | Gym family |
| --- | --- | --- | --- |
| Recursive AND/OR depth bound cost(head) ≤ 1 + max(cost(premises)) (h-max) | research/refutation_bench/fc09 README and PREREGISTRATION | Exact shortest-proof oracle; Lean-compiled references *(survey)* | `proof_depth` (AND takes max, OR takes min) |
| Exact quotient contract: q(x) = q(y) ⇒ o(x) = o(y) and q(F_a x) = q(F_a y) | branch research/molt-goblin-01-20261126: 6GW/THEORY.md §2–3, finite_model.py, compaction.py | Exact partition-refinement checker *(survey)* | `quotient_check` (held out from training) |
| Dense vs rank-r work: B·d² vs 2·B·d·r | DCF01 (research/dcf01_dense_compute_frontier) | benchmark 54/54 *(survey)* | `lowrank_crossover` (with an overhead term) |
| Sparse intertwining repair: min_B ‖D + KB‖_F = ‖(I − KK⁺)D‖_F, exact iff im D ⊆ im K | research/algernon/algebraic_machine/THEOREMS.md §D | sparse.py checker *(survey)* | candidate for v2 |
| Semiconjugacy / quotient congruence theorems | algebraic_machine/lean/Algernon/Semiconjugacy.lean | No literal `sorry` found; CI not re-checked *(survey)* | candidate for a Lean-backed family |

## 4. MOLT-GOBLIN results that shape the design exercises

* **MOLT-02 (adf4e17).** Soft HRM routing over four typed modules beat prefix memory on
  dependency and selection tasks, and beat visit- and parameter-matched controls on
  proof_deps. The router did not specialize, and top-1 routing at evaluation collapsed.
* **MOLT-03 (5b8cba5), 8 seeds on hidden roots.**
  - The gain holds only at a fixed number of updates. A single block given B's CPU budget
    beat B everywhere (proof_resolve +0.434).
  - At fixed updates, separate module weights are needed and the manager is not (B ≈ C).
  - Sequential untied blocks have the best fixed-update mean.
  - Sparse routing matched one block; distillation retained −0.26 of the gain.

These rules are what `attribution` encodes: matched resources first (updates, params, flops,
visits), then structure (separate weights, manager). `matched_control` encodes the
discriminating controls (manager → mix, weights → tie_modules, composition → sequential,
params → width-matched single block). `frontier_select` encodes the deployment choice
under budgets with tie-aware intervals.
