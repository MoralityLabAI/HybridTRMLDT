# TRM-FOUNDRY-01 Preregistration

**Registered:** 2026-12-11 (prior to executing the TRM-FOUNDRY-01 training campaign)  
**Repository / Branch:** `MoralityLabAI/HybridTRMLDT` on `research/trm-foundry-01`  
**Hardware Contract:** CPU-only execution (`torch==2.15.0+cpu`, `CUDA_VISIBLE_DEVICES=""`, zero GPU allocations), Intel Core i5-11400H (6 cores / 12 logical), 23.77 GiB RAM, starting with 2 CPU threads and scaling only after empirical throughput/contention benchmarking alongside the sibling RTX 3050 THETA-03 process. Hard guardrails: coordinated shared host RAM <= 6.0 GiB (never double-counted with THETA-03), local incremental RSS <= 3.5 GiB, host available OS RAM >= 2.25 GiB (strictly > 2.0 GiB), 6-hour bounded session with final 30-minute verification reserve.  
**Local Weight Storage (Outside Git):** `E:\trm-foundry-01\{checkpoints,activations,influence}` with immutable SHA-256 manifests committed to Git.

## 1. Research Questions

1. **Convergence & Training Economics (Section 4):** Across AdamW LR/warmup, microbatch/accumulation, FP32 vs CPU BF16 autocast, gradient clipping, inner recurrence $n$, outer supervision steps $S$, truncated TRM 1-step-grad vs full BPTT, EMA, and fixed vs learned halting, which recipe achieves the strongest verified accuracy-per-compute frontier on CPU?
2. **Data Curation & Controls (Section 6):** Under matched initial weights, frozen recipe, and matched optimizer/data budgets, do curriculum ordering (`C1`), error-driven repair (`C4`), exact intermediate deduction supervision (`C6`), counterfactual pairs (`C5`), diversity selection (`C8`), or training-pool adaptive acquisition (`C9`) improve held-out development exact-solve accuracy over uniform verified examples (`C0_uniform`) AND over their exact scientific controls (`C1_ctrl_shuffled`, `C6_ctrl_repeated_final`, `C6_ctrl_shuffled_intermediate`)?
3. **Architecture Separation & Scaling (Section 3):** How does a faithful two-state TRM (`x, y, z` shared recursive weights) compare against parameter-matched `ldt_hybrid`, `tied_transformer`, and `gru_recurrent` baselines, and how do throughput, memory, and exact accuracy scale across Engineering (~430K), Foundry-5M (~5M), Foundry-7M (~7M), Foundry-12M (~12M), and Foundry-20M (~20M)?
4. **Longitudinal Reasoning Dynamics & Emerging Causal Circuitry (Sections 7–10):**
   - At which training checkpoint does additional recursion step depth begin to deliver genuine reasoning progress (exact-solve & violation improvement) rather than contraction, saturation, or drift?
   - Under FDN-06 exact FP64 spherical tangent steering (radius-preserving, chord-matched) against equal-chord random tangent shams on $n = 64$ independent development roots, do causal $y$-state and $z$-state donor directions emerge *before* final exact task accuracy rises? Do directions discovered at an intermediate checkpoint remain causally functional at a mature checkpoint?
   - At the individual optimizer step level ($\Delta W = W_{\text{after}} - W_{\text{before}}$), how much of a training step's diagnostic skill change is captured by TinyLoRA low-rank projections ($r \in \{1, 2, 4, 8\}$), gradient alignment, or PCA, and which counterfactual alternative minibatches (`easy_only`, `hard_only`, `error_repair`, `uniform_random`) produce constructive circuit gains versus collateral corruption?

## 2. Independent Units, Splits, and Anti-Leakage Locks

- **Primary tasks:** `sudoku_4x4` ($L=16$) and `pointer_chasing` ($N=12$, hops $2..6$, $L=16$).
- **Additional verified families implemented and audited:** `sudoku_9x9`, `maze_solving`, `boolean_world_repair`, `modular_arithmetic`, `storyworld_transitions`, `formal_deduction`.
- **Independent root partitioning:**
  - `sudoku_4x4`: All 288 complete 4x4 grids are partitioned with zero overlap across `train` (112 grids), `acquisition_pool` (24 grids), `dev_diagnostic` (24 grids), `dev_eval` (64 independent grids), and `heldout_sealed` (64 independent grids).
  - `pointer_chasing`: Disjoint integer root ranges and distinct canonical permutation hashes across all five splits ($n = 64$ independent roots in `dev_eval` and `heldout_sealed`).
- **Sealed cohort rule:** `heldout_sealed` SHA-256 rosters are locked in Phase 0 and **never opened or scored** during this development laboratory run.

## 3. EvalMath Mechanistic-Resolution Controls

- Primary causal endpoint: per-root bounded donor logit-margin transfer $\tanh(\Delta \text{margin} / 4) \in [-1, 1]$ under FDN-06 spherical steering vs matched-chord random orthogonal shams (3 seeds per root, worst-case sham magnitude per independent root).
- Independent pilot roots: $n = 64 \ge 59$, meeting the nonparametric 95th-percentile sham tolerance bound at 95% confidence.
- Scientific minimum effect: $\Delta_{\text{scientific}} = 0.05$; target effect: $0.20$; measurement resolution: $0.01$.
- Strict `EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --strict --report` is executed prior to drawing any causal claims; all blocked/power-limited/negative outcomes are preserved verbatim with explicit EvalMath evidence classes.
