# DARBOUX-BLC-01 — Theory Note: Darboux-Style Intertwining for Recurrent-Transformer Circuit Transfer and Adapter Composition

## 1. Motivation & Distinction from Existing Darboux/Lax Neural-Net Literature

In integrable PDE theory, a **Darboux transformation** maps solutions and linear spectral operators of one dynamical system onto another via an intertwining relation. Prior neural-network work—notably **Pu & Chen (2024)**, *Darboux transformation-based LPNN generating novel localized wave solutions* (*Physica D*, Vol. 467, 134262, DOI `10.1016/j.physd.2024.134262`)—embeds analytical Darboux transformations and Lax pairs into physics-informed neural networks (DT-LPNN) to generate soliton solutions of continuous nonlinear PDEs such as the Kraenkel–Manna–Merle system.

**DARBOUX-BLC-01** applies a distinct, discrete-time algebraic analogue to **mechanistic interpretability, Bidirectional Latent Compactification (BLC), and adapter composition in recurrent Transformers**. Let $F_1: \mathbb{R}^{d_1} \to \mathbb{R}^{d_1}$ and $F_2: \mathbb{R}^{d_2} \to \mathbb{R}^{d_2}$ denote two recurrent loop transition maps (either two visits $s_1, s_2$ of the same looped Transformer, or a donor model and a differently sized/trained recipient model), with local linearizations (Jacobians) at anchor states $h_1^{(i)}, h_2^{(i)}$:
$$J_1^{(i)} = \left.\frac{\partial F_1}{\partial h_1}\right|_{h_1^{(i)}} \in \mathbb{R}^{d_1 \times d_1}, \qquad J_2^{(i)} = \left.\frac{\partial F_2}{\partial h_2}\right|_{h_2^{(i)}} \in \mathbb{R}^{d_2 \times d_2}.$$
We seek a low-rank operator $D \in \mathbb{R}^{d_2 \times d_1}$ ($\operatorname{rank}(D) \le r \le \min(d_1, d_2)$) satisfying the **multi-anchor Darboux intertwining relation**:
$$D J_1^{(i)} \approx J_2^{(i)} D \qquad (i = 1, \dots, N).$$
Unlike static representation-alignment methods (PCA+Procrustes, CCA, or activation-matching LoRA), which merely match point-cloud snapshots $h_2 \approx D h_1$, Darboux intertwining asks whether $D$ **transports the local tangent dynamics themselves**: applying $D$ before a recurrent step commutes with applying $D$ after a recurrent step.

---

## 2. Theorem 1 — Exact Noninvertible Functional-Subspace Intertwining

**Setup.** Suppose $F_1$ and $F_2$ decompose linearly (locally around an operating manifold) into $J$-invariant **functional** subspaces $\mathcal{V}_1 \subseteq \mathbb{R}^{d_1}$, $\mathcal{V}_2 \subseteq \mathbb{R}^{d_2}$ of equal dimension $r^\star < \min(d_1, d_2)$ and complementary **dark/irrelevant** subspaces $\mathcal{K}_1, \mathcal{K}_2$ that lie in the nullspace of downstream task readouts ($W_{\text{out}, m}|_{\mathcal{K}_m} = 0$):
$$\mathbb{R}^{d_1} = \mathcal{V}_1 \oplus \mathcal{K}_1, \quad \mathbb{R}^{d_2} = \mathcal{V}_2 \oplus \mathcal{K}_2, \quad J_m(\mathcal{V}_m) \subseteq \mathcal{V}_m, \quad J_m(\mathcal{K}_m) \subseteq \mathcal{K}_m.$$
Assume the restricted functional dynamics are linearly conjugate via an invertible map $S: \mathcal{V}_1 \xrightarrow{\sim} \mathcal{V}_2$, i.e. $S (J_1|_{\mathcal{V}_1}) = (J_2|_{\mathcal{V}_2}) S$.

**Statement.** Define the **noninvertible** rank-$r^\star$ operator $D: \mathbb{R}^{d_1} \to \mathbb{R}^{d_2}$ by $D|_{\mathcal{V}_1} = S$ and $D|_{\mathcal{K}_1} = 0$. Then:
1. *(Exact Intertwining)* $D J_1 = J_2 D$ identically on all of $\mathbb{R}^{d_1}$, even though $D$ is rectangular and noninvertible ($\ker(D) = \mathcal{K}_1 \neq \{0\}$).
2. *(Multi-Step Counterfactual Transport)* For any infinitesimal counterfactual perturbation $\delta h_1 = \delta v_1 + \delta k_1$ ($\delta v_1 \in \mathcal{V}_1, \delta k_1 \in \mathcal{K}_1$) and every recurrent depth $t \ge 1$:
   $$J_2^t (D\,\delta h_1) = D (J_1^t\,\delta h_1) = S (J_1|_{\mathcal{V}_1}^t\,\delta v_1),$$
   so all irrelevant dark modes $\delta k_1$ are annihilated while functional counterfactual trajectories are transported faithfully across arbitrarily many loop visits.
3. *(Compositional Closure)* If $D_{21} J_1 = J_2 D_{21}$ and $D_{32} J_2 = J_3 D_{32}$, then the composition $D_{31} := D_{32} D_{21}$ automatically intertwines $J_1$ and $J_3$:
   $$D_{31} J_1 = D_{32} (D_{21} J_1) = D_{32} (J_2 D_{21}) = J_3 D_{31}.$$
4. *(Conjugated Adapter Composition)* If a task adapter induces a functional-subspace dynamical perturbation $\Delta_1: \mathcal{V}_1 \to \mathcal{V}_1$ (with $\Delta_1(\mathcal{K}_1)=0$) and $D^+$ denotes the Moore–Penrose pseudoinverse on $\mathcal{V}_2$ ($D^+ D = P_{\mathcal{V}_1}$, $D D^+ = P_{\mathcal{V}_2}$), then the conjugated adapter $\Delta_2 := D \Delta_1 D^+$ satisfies:
   $$D (J_1 + \Delta_1) = (J_2 + \Delta_2) D.$$
   Hence an adapter trained on Visit 1 / Model 1 composes dynamically onto Visit 2 / Model 2 via $\Delta_2 = D \Delta_1 D^+$ without retraining Model 2.

---

## 3. Two Mandatory Failure Modes & Exact Counterexamples

A small intertwining residual $\|D J_1 - J_2 D\|_F$ is **necessary** for exact dynamical transport, **not sufficient**. Two degeneracies must be explicitly ruled out:

### Failure Mode A — Trivial Collapse ($D = 0$ or Rank-1 Spectral Collapse)
The homogeneous equation $D J_1 - J_2 D = 0$ always admits $D = 0$ with zero residual. We rule this out via:
1. Scale-invariant relative intertwining residual:
   $$\rho_{\text{int}}(D) = \frac{\sqrt{\sum_{i=1}^N \|D J_1^{(i)} - J_2^{(i)} D\|_F^2}}{\|D\|_F \sqrt{\sum_{i=1}^N \tfrac{1}{2}(\|J_1^{(i)}\|_F^2 + \|J_2^{(i)}\|_F^2)}},$$
2. Explicit norm & effective-rank non-degeneracy gates ($\|D\|_F \ge \tau_{\text{norm}}$, $r_{\text{eff}}(D) = \exp(H(\sigma / \sum\sigma)) \ge 0.25\,r$), and
3. Explicit unit-test rejection of $D = 0$.

### Failure Mode B — The Dark-Eigenspace Intertwining Mirage (Exact Counterexample)
Even when $\|D\|_F = \sqrt{r}$ and $r_{\text{eff}}(D) = r$, **pure spectral intertwining ($\min_D \rho_{\text{int}}(D)$ alone) can fail completely on counterfactual intervention fidelity**.

**Exact Finite Counterexample.** Let $\mathcal{V}_1, \mathcal{V}_2$ share eigenvalues $\{\lambda_1, \dots, \lambda_{r^\star}\}$ with slight mismatch $\epsilon > 0$ (e.g., due to nonlinear state drift or different model widths: $\lambda_j^{(2)} = \lambda_j^{(1)} + \epsilon$), while two **causally inert dark subspaces** $\mathcal{K}_1^{\text{shared}}, \mathcal{K}_2^{\text{shared}}$ ($W_{\text{out}}|_{\mathcal{K}} = 0$) share exact eigenvalues $\mu_k^{(1)} = \mu_k^{(2)}$ (for example, residual identity-pass modes with eigenvalue $\approx 1$ in residual Transformers!). Then any non-zero map $D_{\text{dark}}: \mathcal{K}_1^{\text{shared}} \to \mathcal{K}_2^{\text{shared}}$ satisfies:
$$\rho_{\text{int}}(D_{\text{dark}}) = 0 < \rho_{\text{int}}(D_{\text{func}}) = O(\epsilon), \qquad \text{yet} \qquad \text{InterventionFidelity}(D_{\text{dark}}) = 0!$$

**Consequence for BLC-Guided Darboux Intertwining (`darboux_blc`) & Denominator-Inflation Guard.** To select the **functional** intertwiner over dark shared eigenspaces, Darboux intertwining MUST be coupled with **BLC forward–backward task sensitivity** (anchored strictly on `DEV` states/readouts via the multi-step observability chain $W_{\text{out}, 2} J_2^k D \delta_1 \approx W_{\text{out}, 2} J_2^k \delta_2$, never `HOLDOUT` counterfactuals). Moreover, when pairing an intertwining term with a scale-fixed task loss, dividing $\|D J_1 - J_2 D\|_F^2$ by unconstrained $\|D\|_F^2$ introduces a **denominator-inflation cheat** (inflating a dark shared mode pushes $\|D\|_F^2 \to \infty$ to shrink the ratio without improving functional intertwining). Replacing $\|D\|_F^2$ in the training denominator with a fixed target scale plus mild Frobenius shrinkage eliminates the cheat while keeping $D = 0$ strictly impossible:
$$\mathcal{L}_{\text{Darboux-BLC}}(D) = \alpha_{\text{dyn}} \frac{\|D J_1 - J_2 D\|_F^2}{\tau^2 \bar{s}_1^2} + \alpha_{\text{multi}} \frac{\|D J_1^2 - J_2^2 D\|_F^2}{\tau^2 \bar{s}_2^2} + \alpha_{\text{blc}} \mathcal{L}_{\text{BLC-obs}}(D) + \lambda_{\text{spec}} \mathcal{R}_{\text{nondeg}}(D),$$
and **judged on fresh unseen counterfactual intervention fidelity** (live state injection into the frozen recipient Transformer + norm-matched random orthogonal sham controls).

---

## 4. Falsifiable Experimental Hypotheses Tested in `DARBOUX-BLC-01`

1. **H1 (Synthetic Dark-Mode Mirage & Dynamical Separation):** On a controlled noninvertible system (`d_1=32 -> d_2=24`, `r*=8` functional, `r_dark=6` exact shared dark modes), `darboux_pure` achieves $\rho_{\text{int}} \approx 0$ yet collapses on counterfactual intervention fidelity; `PCA`/`CCA`/`LoRA` fail multi-step dynamical transport under OOD perturbations; `darboux_blc` uniquely achieves both low $\rho_{\text{int}}$ and high multi-step intervention fidelity.
2. **H2 (Real 5M Recurrent TRM Cross-Visit Transfer & Transitive Composition):** On the frozen `5M` Stagecraft TRM (`foundry_5m_stagecraft @ step 700`), test `Visit 0 -> Visit 1`, `Visit 1 -> Visit 2`, and zero-shot transitive composition $D_{21} D_{10}$ (`Visit 0 -> Visit 2`) on `64` fresh unseen Stagecraft counterfactuals against matched-rank `PCA`, `CCA`, `LoRA`, `darboux_pure`, and norm-matched random shams.
3. **H3 (Real Cross-Model Noninvertible Rectangular Transfer):** Transport counterfactual interventions from the frozen `5M` TRM (`d_1=448`) into (a) an **independently trained** `2×` TRM (`scratch_2x`, `d_2=320`, independent random seed), (b) a `2×` compacted TRM (`mag_uniform_2x`, `d_2=320`), and (c) a `4×` compacted TRM (`mag_uniform_4x`, `d_2=224`).
4. **H4 (Adapter Composition via Darboux Conjugation):** Compose a rank-$r$ counterfactual steering adapter $\Delta_1$ fitted on Visit 1 / 5M onto Visit 2 / `scratch_2x` via $\Delta_2 = D \Delta_1 D^+$ with zero retraining on the target, benchmarking actual steering fidelity against PCA, CCA, and LoRA conjugation.
5. **Strict Preservation of Negatives:** If ordinary `LoRA` or `CCA` matches or beats `darboux_blc` on real nonlinear TRM interventions—or if pure Darboux collapses into residual identity dark modes—we report that result explicitly rather than smoothing over it.
