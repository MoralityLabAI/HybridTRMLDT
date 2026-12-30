# Topology-Conditioned BLC Compaction Policy

> [!IMPORTANT]
> **Not a universal BLC rule:** Optimal BLC capacity allocation depends on whether retained capacity sits in a
> **serial bottleneck** (sequential layers reused in a residual stack) or in a **parallel expert bank** (routed
> Mixture-of-Loops experts).

## Decision Matrix (`select_blc_compaction_policy`)

| Architectural Topology | Post-Compaction SGD | Policy Method | Parameters | Empirical Basis |
|---|---|---|---|---|
| **Exact symbolic twin exists** | Any | Exact symbolic replacement (reference ceiling) | `0` neural params | `HybridTRMLDT` #79 (`100.0%` at `20,043` B zstd, `955.36x` MDL); `CB25/CB26` Cyborg |
| **`serial_recursive_stack`** | `calibration_steps > 0` | **`blc_per_layer_floor`** | `floor_frac = 1 / L`, `beta = inf`, within-layer BLC selection | `HybridTRMLDT` #79: unchokes Layer-1 gradient flow (`L1/L0_grad: 0.497 -> 0.614`), `+13.5 pp` at `4x` A1 (`p_holm = 0.0073`), `+37.2 pp` over scratch (`p_holm = 0.0053`), `2.4x` A0 vs uniform mag (`p_holm = 0.0053`), `97.9%` OOD-Repair |
| **`serial_recursive_stack`** | `calibration_steps == 0` | **`blc_specialist`** (or `blc_log_barrier` `beta=2.0`) | `beta = 0.0`, `floor_frac = None` | `HybridTRMLDT` #78 @ `0348398d` & #79: maximizes zero-SGD causal fidelity (`56.4%` at `2x`, `34.0%` at `4x`) |
| **`parallel_expert_bank`** | Any (`A0` or `A1`) | **`blc_specialist`** across experts | `beta = 0.0`, `floor_frac = None` across experts; `inside_expert_serial_floor = (L > 1)` | `Compactification-Theory` CB26 @ `fda0e736`: router isolates pruned experts with no serial bottleneck; BLC-MoL beats uniform tied across Stagecraft (`91.7%` vs `61.5%` at `2x`), Sudoku (`75.8%` vs `38.3%`), and ARC3 (`56.7%` vs `42.9%`) |

## Operational Guardrails
1. Never apply greedy unrestricted BLC across **serial layers** when post-compaction calibration (`Track A1` or fine-tuning) will follow — even a mild `[5, 3]` head asymmetry at `4x` left Layer 1 partially choked (`L1/L0_grad = 0.535`, `A1 = 46.8%`).
2. Never impose artificial uniform floors **across parallel routed experts** — doing so forces capacity onto redundant experts instead of concentrating capacity on active specialist branches.
3. For hybrid architectures (a parallel bank of multi-layer serial experts), apply **greedy BLC across experts** and **per-layer floors (`1/L`) inside each retained expert**.
4. Preserve the exact symbolic oracle as the non-negotiable reference ceiling whenever a deterministic solver exists.
