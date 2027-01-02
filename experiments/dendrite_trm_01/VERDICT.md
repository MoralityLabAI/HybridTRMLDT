# DENDRITE-TRM-01 — Candid Scientific Verdict

## Verdict: `HONEST_NEGATIVE_BANKED` (`Gate A = FAIL`, `Gate B = FAIL`)

Under **Apache-2.0 open dendritic architectures** (`PerforatedAI @ 37ec78df49e89502943a954c204a5511e0b16b6e`, `perforated_backpropagation = False`; Brenner & Itti `arXiv:2501.18018`) trained strictly with **ordinary backpropagation (`AdamW`)** on shared-weight `CompactFaithfulTRM` (`foundry_5m_stagecraft @ step 700`) at **strictly equal total executed compute (`65.0 TFLOPs`)** across **`3` seeds (`101, 202, 303`)** and **`204` strictly fresh untouched held-out K=3 puzzles** (`StagecraftOracle.verify()`):

### 1. Preregistered Gate Outcomes

| Gate | Criterion (`PREREGISTRATION.json`) | Observed Result | Outcome |
|---|---|---|---|
| **Gate A** *(Full-Plasticity Dendrite Win)* | `fixed_capacity_dendritic` or `progressive_open_dendritic` beats ALL of `{continued_adamw, conventional_width_growth, extra_recurrence_matched_flops}` by `>= +2.0 pp`, `p_Holm < 0.05`, `>= 2/3` seeds, with `retention >= 0.90` and `yz_margin > 0.05` | `fixed_capacity_dendritic` (`0.7860`) beats `continued_adamw` (`+5.72 pp`, `pH=0.0080`) and `extra_recurrence` (`+7.03 pp`, `pH=0.0028`), but trails `conventional_width_growth` (`0.7925`, **`-0.65 pp`**, `pH=1.000`, `1/3` seeds; `ret=0.877 < 0.90`). `progressive_open_dendritic` (`0.7108`) trails ALL full-plasticity controls (`-8.17 pp` vs width growth, **`pH=0.0042`**, `0/3` seeds). | **FAIL** |
| **Gate B** *(Frozen-Base Adapter Win)* | `frozen_base_dendritic` beats `matched_budget_lora` by `>= +2.0 pp`, `p_Holm < 0.05`, `>= 2/3` seeds, with `retention >= 0.90` and `yz_margin > 0.05` | `frozen_base_dendritic` (`0.5768`) **loses decisively** to `matched_budget_lora` (`0.7304`) by **`-15.36 pp`** (`CI [-21.24, -9.64] pp`, **`pH=0.0028`**, **`0/3` seeds**). | **FAIL** |
| **Conditional Extensions** | Run `mag_uniform_2x` compact replication & BAE/BPD visit localization vs Caterpillar (`2bf1f2d1`) ONLY IF Gate A or Gate B passes | Neither gate passed -> both conditional extensions skipped cleanly without tuning on held-out roots (`receipts/phase3_conditional_gates_status.json`). | **NOT TRIGGERED (BANKED)** |

### 2. Concrete Takeaways for Future Recurrent TRM Research

1. **Do NOT use Apache-2.0 open progressive dendritic growth under ordinary backprop for Stagecraft residual recovery:** Once validation probes (`~27%` of total FLOPs) and optimizer restarts are billed honestly, progressive dendritic growth loses **`-7.52 pp`** (`pH = 0.0042`) vs fixed-capacity dendrites and **`-8.17 pp`** (`pH = 0.0042`) vs conventional Net2WiderNet width expansion, and is strictly Pareto-dominated across all 6 measured axes.
2. **Use function-preserving Net2WiderNet SwiGLU width growth (`+5.1%` params) when full plasticity is allowed:** It topped the entire benchmark (**`0.7925`** overall, **`0.802`** on `W4`, **`0.701`** on unseen `automaton_promptbook`, `+6.37 pp` over `continued_adamw`) while adding only `+8.3%` `B=1` CUDA latency (`37.22 ms` vs `34.38 ms`) vs `2.2×` for sequential sigmoid dendritic branches (`76.22 ms`).
3. **Use linear LoRA (`0.7304 ± 0.0546`) rather than zero-init sigmoid dendritic branches (`0.5768 ± 0.0028`) when the base recurrent core must remain frozen:** LoRA matches full-unfrozen continued AdamW (`0.7288`) with half the cross-seed variance and `+5.3 pp` higher retention (`0.868` vs `0.814`).
4. **Scope Boundary (Apache-2.0 vs Proprietary PerforatedBP):** This negative verdict specifically falsifies the **Apache-2.0 open dendritic architecture trained with ordinary backpropagation** (`perforated_backpropagation = False`) on shared-weight Stagecraft TRMs. It makes **zero** claim about proprietary PerforatedBP (which was strictly excluded by license boundary).
