# DARBOUX-BLC-02 — Theory Note: Locality Capacity Gates, Cheap Screening, and Anti-Interference Adapter Retention

## 1. Scientific Synthesis: Reconciling `DARBOUX-BLC-01` and `D-ADAPTER-01`

Two independent empirical studies converged on the same structural boundary for Darboux-style intertwining ($D J_1 \approx J_2 D$) in recurrent Transformers:

1. **`D-ADAPTER-01` (`DataGoblin @ 163c73d9`, `Nanbeige4.3-3B`, 34 effective layers across 2 passes):** Fitting a global rank-16 intertwiner $D \in \mathbb{R}^{16 \times 16}$ inside a frozen-base activation PCA probe basis $Q_{16}$ failed promotion (`PROMOTION_DENIED_BELOW_BASELINE`):
   - **Subspace Capacity Collapse:** Rank-16 JVP capture dropped from `13.3%` (Pass 0) and `10.8%` (Pass 1) to **`5.7%`** across the coupled 2-pass 34-layer system.
   - **Direction-Shuffling Refutation:** Held-out JVP relative error sat near the $\sqrt{2}$ orthogonality floor (`1.3990`), and calibrated gold-NLL ranking (`rho = +0.577`) survived random coordinate rotation `shuffled_dir_d` ($R J_2 R^T$, `rho = +0.553`, Holm $p = 1.0000$).
   - **Cheap Screening Beat Global $D$:** Zero-JVP `ordinary_adapter_sim` (`rho = +0.235`) and activation `equal_rank_pca` (`+0.482` zero-shot NLL) outperformed global $D$ at `>100×` lower compute.
   - **Adapter Composition Interference:** Combined `NANCLOUD-02` adapters averaged **`18.1%`** verified pass rate—*below* the frozen base (`19.4%`).
2. **`DARBOUX-BLC-01` (`HybridTRMLDT #82 @ 4216e53f`, `5M` 2-layer Stagecraft TRM):**
   - **Local Shallow Success:** Across a single 1-visit transition (`5M V1 -> V2`), BLC-anchored rank-16/32 $D$ achieved genuine counterfactual intervention transfer (`+0.298` / `+0.502` target-action prob shift, `65.6%` exact action flips at `r = 32`, significantly beating matched `LoRA` at $p_{\text{Holm}} = 0.0020$, `CCA`, `PCA`, and `darboux_pure`).
   - **Independent Adapter-Composition Negative (Regime D):** Zero-shot pseudoinverse conjugation ($\Delta_2 = D \Delta_1 D^+$) failed on real nonlinear TRMs (`-0.0003` to `-0.0005`, $p_{\text{Holm}} = 1.000$), while naive `PCA` conjugation degraded target accuracy (`-1.27 pp`, $p_{\text{Holm}} = 0.0080$).

---

## 2. Theoretical Framework: Why Global Low-Rank $D$ Fails While Local Causal Subspaces May Pass

### 2.1 Skip-Connection Identity Inflation vs. Depth Dispersion
Consider a residual recurrent block $F(h) = h + g(h)$ on $\mathbb{R}^d$. Its local Jacobian is $J = I_d + J_g$.
1. **Single-block raw JVP dispersion:** Because $\|I_d\|_F^2 = d$, even a strictly rank-$r^\star$ nonlinear update $J_g$ has raw top-$r$ singular energy bounded near $r/d$ whenever $\|J_g\|_F \lesssim \sqrt{d}$ (e.g., $16 / 448 = 3.57\%$). Thus **unweighted raw JVP energy** $E_{\text{raw}}(r) = \frac{\sum_{i=1}^r \sigma_i^2(J)}{\|J\|_F^2}$ can appear tiny on a single skip-connected block even when the *task-causal* operator $W_{\text{out}} J$ is sharply low-rank!
2. **Multi-layer / multi-visit rotational mixing:** When composing $L$ nonlinear layers or $K$ recurrent visits $J^{(K)} = J_K \cdots J_1$, each layer rotates tangent vectors out of any fixed static activation PCA basis $Q_r$. Thus the **PCA-probe JVP retention** measured in `D-ADAPTER-01`,
   $$E_{\text{PCA-probe}}(r; J) := \frac{\|Q_r^T J Q_r\|_F^2}{\|J Q_r\|_F^2},$$
   decays sharply with composed depth $K$, pushing any fixed rank-$r$ intertwiner fitted inside $Q_r$ toward the isotropic orthogonality floor $\rho_{\text{int}} \to \sqrt{2}$ where $D$ is statistically indistinguishable from coordinate-rotated `shuffled_dir_d` ($R J_2 R^T$).
3. **BLC Causal Observability Energy vs. Live Causal Subspace Retention:** Define the BLC readout-weighted causal Jacobian $J_{\text{BLC}} := W_{\text{out}} J \in \mathbb{R}^{|\mathcal{A}| \times d}$ (extractable exactly in $|\mathcal{A}|$ reverse-mode VJPs regardless of depth!). Its top-$r$ energy is
   $$E_{\text{causal}}(r; J) := \frac{\sum_{i=1}^r \sigma_i^2(W_{\text{out}} J)}{\|W_{\text{out}} J\|_F^2}.$$
   However, spectral concentration of $W_{\text{out}} J$ alone is still a *linearized* quantity. To test whether a rank-$r$ subspace $U_r \in \mathbb{R}^{d \times r}$ **actually carries the nonlinear causal effect**, we define the **Live Subspace Causal Retention Ratio** on fresh counterfactual perturbations $\delta h = h(x_B) - h(x_A)$:
   $$C_{\text{live}}(U_r) := \frac{\mathbb{E}\big[\Delta p_{\text{target}}(h_A + U_r U_r^T \delta h)\big]}{\mathbb{E}\big[\Delta p_{\text{target}}(h_A + \delta h)\big]}.$$

### 2.2 The Locality Capacity Gate (Preregistered Before Fitting Any Transport Map $D$)
Stop fitting global $D$ blindly. For any candidate scope $\mathcal{S}$ (single block, 2-block core, 1-visit, or $K$-visit global stack) and rank budget $r$:
- Compute strictly on `DEV`:
  1. $E_{\text{PCA-probe}}(r; \mathcal{S})$ (`D-ADAPTER-01` metric),
  2. $E_{\text{raw}}(r; \mathcal{S})$ (full Jacobian singular energy) and $E_{\Delta\text{-raw}}(r; \mathcal{S})$ (update Jacobian $J - c I$),
  3. $E_{\text{causal}}(r; \mathcal{S})$ (BLC readout-weighted Jacobian energy), and
  4. $C_{\text{live}}(U_{\text{BLC}, r}; \mathcal{S})$ (live nonlinear counterfactual retention inside the top-$r$ BLC subspace vs. random rank-$r$ sham $C_{\text{live}}(Q_{\text{rand}, r}; \mathcal{S})$).
- **Hard Capacity Gate $\mathcal{G}(\mathcal{S}, r)$:** A scope passes **iff** BOTH:
  - $E_{\text{causal}}(r; \mathcal{S}) \ge 0.70$ (a compact rank-$r$ linear subspace captures $\ge 70\%$ of BLC causal Jacobian energy), **AND**
  - $C_{\text{live}}(U_{\text{BLC}, r}; \mathcal{S}) - C_{\text{live}}(Q_{\text{rand}, r}; \mathcal{S}) \ge 0.25$ (injecting ONLY the top-$r$ projected perturbation retains $\ge 25\%$ of the full live counterfactual decision shift above random rank-$r$ projection!).
- **Policy:** Fit a dynamical transport map $D$ **ONLY** on scopes passing $\mathcal{G}(\mathcal{S}, r)$. On failing scopes, abstain from transport fitting and fall back to zero-JVP cheap screening (`ordinary_adapter_sim` / `PCA`). To rigorously validate the gate itself, `DARBOUX-BLC-02` also evaluates forced-fit negative controls on failing deep scopes (plus `shuffled_dir_d`) to verify prospectively whether the gate separates real transport wins from direction-shuffle mirages.

---

## 3. Why Adapter Composition Fails Without Explicit Anti-Interference & Retention Training

Suppose two specialist LoRA adapters $\Delta W_A, \Delta W_B$ are trained independently on disjoint narrow slices $\mathcal{D}_A, \mathcal{D}_B$ on top of frozen base weights $W_0$.
1. **Linear-Merge Destructive Interference:** Applying $\frac{1}{2}(\Delta W_A + \Delta W_B)$ halves each specialist's functional projection on its home slice while summing off-slice collateral drift on both the partner slice and the frozen base's general capabilities $\mathcal{D}_{\text{retain}}$:
   $$\text{Acc}_{\text{blend}} < \min\big(\text{mean}(\text{Acc}_A, \text{Acc}_B),\; \text{Acc}_{\text{base}}\big)$$
   (exactly reproducing `D-ADAPTER-01`'s `18.1% < 19.4%`).
2. **Naive Joint SFT Forgetting:** Re-training a combined adapter on $\mathcal{D}_A \cup \mathcal{D}_B$ alone recovers specialist scores but actively overwrites frozen-base representations on $\mathcal{D}_{\text{retain}}$.
3. **Explicit Anti-Interference & Retention Objective:** Training a composed adapter $\Delta W_{AB}$ on explicit **specialist + retention + anti-interference examples**,
   $$\mathcal{L}_{\text{AIR}}(\Delta W_{AB}) = \mathcal{L}_{\text{CE}}(\mathcal{D}_A \cup \mathcal{D}_B) + \lambda_{\text{ret}}\big[\mathcal{L}_{\text{CE}}(\mathcal{D}_{\text{ret}}) + \beta_{\text{KL}}\operatorname{KL}(p_{\text{base}} \,\|\, p_{AB};\,\mathcal{D}_{\text{ret}})\big] + \lambda_{\text{anti}}\big[\operatorname{KL}(p_A \,\|\, p_{AB};\,\mathcal{D}_A) + \operatorname{KL}(p_B \,\|\, p_{AB};\,\mathcal{D}_B)\big],$$
   directly prevents both cross-specialist destructive interference and base-capability regression.
4. **Non-Compensatory 3D EvalMath Frontier:** A composition method is judged simultaneously on `(Acc_A, Acc_B, Acc_Retain)` via the non-compensatory worst-slice floor $\min(\text{Acc}_A, \text{Acc}_B, \text{Acc}_{\text{retain}})$, zero-regression pass rate ($\text{Acc}_{\text{retain}} \ge \text{Acc}_{\text{retain}}^{\text{base}} - 0.01$ and mean gain $> 0$), closed-loop `StagecraftOracle.verify()` rollout pass rate, and total wall-clock CPU seconds. We test explicitly whether **capacity-gated local transport initialization + explicit anti-interference/retention training** adds anything above **explicit anti-interference/retention training alone**—banking an honest negative if pure anti-interference/retention training already achieves the frontier!
