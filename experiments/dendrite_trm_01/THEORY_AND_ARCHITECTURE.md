# DENDRITE-TRM-01 — Theory, Apache-2.0 Architecture Mapping & Cost Billing

## 1. Scientific Objective & Strict License Boundary

`DENDRITE-TRM-01` tests whether **open-source dendritic residual branching** (trained strictly with **ordinary backpropagation**) delivers parameter-efficient, FLOP-efficient residual error recovery and retention on a pretrained shared-weight recurrent Transformer (`CompactFaithfulTRM` on Stagecraft spool-gate navigation and counterfactual repair), relative to matched-budget controls.

### Explicit Apache-2.0 Provenance & Non-Use of Proprietary PerforatedBP

We inspected two primary references strictly to map the open dendritic architecture:
1. **PerforatedAI Open-Source Repository (`Apache-2.0`):** `https://github.com/PerforatedAI/PerforatedAI/tree/37ec78df49e89502943a954c204a5511e0b16b6e`
   - `LICENSE`: Apache License, Version 2.0.
   - `README.md` (*Alternative Training Mechanisms*): explicitly states that the Apache-2.0 open-source repository provides the **dendritic architecture trained with standard backpropagation** (`perforated_backpropagation = False`), whereas `Perforated Backpropagation (perforatedbp)` is a separate proprietary, non-open-source training library.
   - `perforatedai/modules_perforatedai.py`: defines `PAINeuronModule` (lines `400–1001`) and `PAIDendriteModule` (lines `1192–1701`).
   - `perforatedai/globals_perforatedai.py`: default `perforated_backpropagation = False`, `pai_forward_function = torch.sigmoid`, `candidate_weight_initialization_multiplier = 0.01`, `switch_mode = DOING_HISTORY`.
2. **Brenner & Itti (2025):** *Perforated Backpropagation: A Neuroscience Inspired Extension to Artificial Neural Networks*, `arXiv:2501.18018`.

**Non-Negotiable Compliance Statement:**
- This implementation (`research_gym/dendrite_trm/`) is a **100% clean-room Apache-2.0 PyTorch implementation** of the open dendritic architecture and validation-triggered progressive dendritic growth schedule.
- It **NEVER** installs, imports, invokes, or approximates the proprietary `perforatedbp` library, closed-source residual-correlation candidate objectives, or proprietary backward hooks (`filter_backward_pb`).
- Every parameter in every experimental arm trains strictly via **ordinary PyTorch autograd backpropagation (`AdamW`)**.
- Runtime compliance (`verify_no_proprietary_imports()`) is unit-tested and recorded inside every sealed JSON receipt.

---

## 2. Exact Mathematical Mapping to Shared-Weight Recurrent TRMs

### 2.1 Preserving Weight Sharing Across Recurrent Visits

In `CompactFaithfulTRM` (`HybridTRMLDT #82 @ 4216e53f`, `foundry_5m_stagecraft @ step 700`):
- `model.net` is a 2-layer shared Transformer (`d_model = 448`, `n_heads = (8, 8)`, `head_dim = 56`, `ffn_dims = (1240, 1240)`).
- `model.answer_net is model.net` (exact pointer identity).
- One forward step executes `S = 4` supervision visits, each consisting of `n_inner = 2` latent `z`-updates and `1` answer `y`-update (`12` recursive calls to `model.net` per Stagecraft decision step).

To preserve **strict weight sharing across recurrent visits**, `OpenDendriticLinear` wraps the **four residual-writing projections inside `model.net`**:
- `net.blocks[0].attn.out_proj` (`448 -> 448`)
- `net.blocks[0].mlp.w_down` (`1240 -> 448`)
- `net.blocks[1].attn.out_proj` (`448 -> 448`)
- `net.blocks[1].mlp.w_down` (`1240 -> 448`)

Every recurrent visit (`V0, V1, V2, V3`) shares the exact same base weights AND dendritic weights (`verify_shared_recursive_weights(model)`).

### 2.2 Open Dendritic Forward Pass (`OpenDendriticLinear`)

Mirroring `PAINeuronModule.forward` and `PAIDendriteModule.forward` (`37ec78df`, `perforated_backpropagation = False`), let $f_{\text{main}}(x) = W_{\text{main}} x \in \mathbb{R}^{\dots \times d_{\text{out}}}$ denote a wrapped projection and $k \in \{0, 1, \dots, K_{\max}\}$ ($K_{\max} = 3$) the number of active dendritic branches. For parameter efficiency on a 5M recurrent model, each branch $c \in \{0, \dots, k-1\}$ uses a factorized bottleneck trunk of rank $r_d = 16$:

$$u_c(x) = U_c (V_c x) + b_c, \qquad V_c \in \mathbb{R}^{r_d \times d_{\text{in}}},\; U_c \in \mathbb{R}^{d_{\text{out}} \times r_d},\; b_c \in \mathbb{R}^{d_{\text{out}}}$$

with the `PAIDendriteModule` **dendrite-to-dendrite cascade** ($\gamma_{c,j} \in \mathbb{R}^{d_{\text{out}}}$, initialized to `0`) and **dendritic nonlinearity** $\phi = \sigma$ (`torch.sigmoid`):

$$\tilde{u}_c(x) = u_c(x) + \sum_{j=0}^{c-1} \gamma_{c,j} \odot a_j(x), \qquad a_c(x) = \sigma(\tilde{u}_c(x))$$

and the `PAINeuronModule` **per-output-neuron dendritic readout** ($\beta_c \in \mathbb{R}^{d_{\text{out}}}$, initialized to `0`):

$$y = f_{\text{main}}(x) + \sum_{c=0}^{k-1} \beta_c \odot a_c(x)$$

**Properties:**
1. **Exact Function Preservation at Growth:** Initializing $V_c, U_c \sim \mathcal{N}(0, 0.01^2)$ (exact `candidate_weight_initialization_multiplier = 0.01` from `37ec78df`), $b_c = 0$, $\gamma_{c,j} = 0$, and $\beta_c = 0$ ensures $y_{\text{after}}(x) \equiv y_{\text{before}}(x)$ to **`0.0` float error** whenever a branch is added.
2. **Immediate Non-Degenerate Gradient Flow:** Because $\sigma(\tilde{u}_c) \approx 0.5 + 0.25 \tilde{u}_c \neq 0$, $\frac{\partial \mathcal{L}}{\partial \beta_c} = \frac{\partial \mathcal{L}}{\partial y} \odot a_c \neq 0$ immediately on step 1, activating gradients to $(U_c, V_c, b_c, \gamma_{c,j})$ on step 2 under standard `AdamW`.
3. **Parameter Footprint (`foundry_5m_stagecraft`, $K_{\max} = 3, r_d = 16$):**
   - `attn.out_proj` (`448 -> 448`): $3 \times (16 \cdot 448 + 448 \cdot 16 + 448 + 448) + 3 \cdot 448 = 47,040$ params per layer.
   - `mlp.w_down` (`1240 -> 448`): $3 \times (16 \cdot 1240 + 448 \cdot 16 + 448 + 448) + 3 \cdot 448 = 85,056$ params per layer.
   - Total across 2 shared layers: **`+264,192` unique parameters** (`+5.12%` of `5,161,857`, total `5,426,049`).

---

## 3. Matched-Budget Experimental Arms & Exact Cost Billing

To separate (i) dendritic architecture, (ii) validation-triggered progressive growth, (iii) parameter count, (iv) base plasticity, and (v) extra recurrent compute, we compare **8 arms** on identical training root streams (bit-identical batches per seed across `3` independent seeds `101, 202, 303`) under a **strict equal total executed-FLOP ceiling $B_{\text{FLOP}}$**:

| Arm | Base Core | Added Mechanism | Added Params | Final Unique Params |
|---|---|---|---:|---:|
| **Arm 0** (`frozen_base`) | Frozen | None (`foundry_5m_stagecraft @ step 700`) | `0` | `5,161,857` |
| **Arm 1** (`continued_adamw`) | Unfrozen | Continued ordinary `AdamW` | `0` | `5,161,857` |
| **Arm 2** (`matched_budget_lora`) | Frozen | Linear LoRA (`r = 51`) on same 4 projections | `+263,568` (`+5.11%`) | `5,425,425` |
| **Arm 2b** (`frozen_base_dendritic`) | Frozen | Open dendrites (`K = 3, r_d = 16`) on frozen base | `+264,192` (`+5.12%`) | `5,426,049` |
| **Arm 3** (`conventional_width_growth`) | Unfrozen | Function-preserving Net2WiderNet SwiGLU (`+98` neurons/layer) | `+263,424` (`+5.10%`) | `5,425,281` |
| **Arm 4** (`fixed_capacity_dendritic`) | Unfrozen | Open dendrites (`K = 3, r_d = 16`) present from step `0` | `+264,192` (`+5.12%`) | `5,426,049` |
| **Arm 5** (`progressive_open_dendritic`) | Unfrozen | Open progressive growth (`k = 0 -> 1 -> 2 -> 3` on DEV plateau + AdamW reset) | `0 -> +264,192` | `5,426,049` |
| **Arm 6** (`extra_recurrence_matched_flops`) | Unfrozen | Extra recurrent visit (`S = 5`, `15` passes vs `12`; `0` extra params) | `0` | `5,161,857` |

### Exact Total Executed-FLOP Billing Formula

For every arm, total billed FLOPs are strictly capped at $B_{\text{FLOP}} = 65.0\text{ TFLOPs}$:

$$\text{FLOPs}_{\text{billed}} = \sum_{t=1}^{T_{\text{arm}}} F_{\text{train\_step}}(m_t) + \sum_{q=1}^{Q_{\text{val}}} F_{\text{algo\_val}}(m_q) + \sum_{g=1}^{G_{\text{grow}}} F_{\text{growth\_transition}}(g) \le B_{\text{FLOP}}$$

- **Forward FLOPs ($F_{\text{fwd}}$):** Exact sum of `2 * MACs` across all base linear layers, $QK^\top$ and $AV$ attention matmuls, RMSNorms, SwiGLU gating, LoRA projections, and active dendritic branches ($V_c, U_c$, cascade $\gamma_{c,j}$, $\sigma$, $\beta_c$) across all `S * T * (n_inner + 1)` recursive passes + embeddings/`lm_head`/`halt_head`.
- **Backward FLOPs ($F_{\text{bwd}}$):** `2.0 * F_fwd` for trainable linear projections (`grad_input + grad_weight`), `1.0 * F_fwd` for frozen linear projections (`grad_input` only, faithfully crediting frozen-base adapter compute savings!), plus `10 * P_trainable` AdamW elementwise update FLOPs.
- **Algorithm Validation & Growth Billing (Arm 5):** Every DEV rollout probe (`evaluate_closed_loop_rollouts_device` on DEV puzzles) executed by `progressive_open_dendritic` to detect DEV plateau and trigger $k \to k+1$ (as well as best-checkpoint selection and optimizer restart transitions) is explicitly counted sample-by-sample and debited from $B_{\text{FLOP}}$. Offline diagnostic curve logging (which never influences training or checkpoint selection) is tracked separately and reported transparently.
