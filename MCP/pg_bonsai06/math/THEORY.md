# PG-BONSAI-06 Mathematical Foundations: Discriminative Epistemic Control & Causal Memory

Let $o_t = \Omega(s_t)$ be the **partial** public observation (without privileged sufficient statistics or gold family flags), $a_t$ the host-verified public receipt ledger, and $h_{t,k} \in \mathbb{R}^d$ the persistent private recurrent state.

## 1. Continuation-Relative Memory Lower Bound (Aliased Histories)
**Theorem.** Suppose two reachable histories $\tau_0, \tau_1$ satisfy $o_t(\tau_0) = o_t(\tau_1)$ for all $t \ge t_0$, while optimal continuation actions satisfy $A^*(\tau_0) \cap A^*(\tau_1) = \emptyset$. Then any memoryless or state-reset policy $\pi(o_t)$ achieves at most $\max_{\pi} \mathbb{P}(\text{match}) \le \frac{1}{2}$ on an equiprobable mixture of $\{\tau_0, \tau_1\}$. More generally, if $M$ equiprobable continuation classes share observation $o_t$ and the persistent workspace has capacity $C(h) < \log_2 M$ bits, Fano's inequality forces error $P_e \ge 1 - \frac{C(h) + 1}{\log_2 M}$.

## 2. Approximate Quotient Regret Bound
For a policy-relative quotient $\phi: \mathcal{S} \to \bar{\mathcal{S}}$ preserving authorization predicates $\mathrm{Auth}(s)=\mathrm{Auth}(\phi(s))$ and $\varepsilon$-bounded one-step reward and transition distortion ($\varepsilon_R + \gamma \varepsilon_P \le \varepsilon$), the optimal quotient policy $\hat{\pi}$ obeys ground regret
$$V^*(s) - V^{\hat{\pi}}(s) \le \frac{2\varepsilon}{(1-\gamma)^2}.$$

## 3. Authority-Preserving Abstraction
An abstraction $\phi$ is authority-preserving iff $\phi(s)=\phi(s') \implies (\mathrm{CanCommit}(s) \iff \mathrm{CanCommit}(s'))$.
**Counterexample:** Merging two states with identical numerical ledger sums (`val=10`) where one has an active noncommuting workflow violation (`auth=False`) yields false authorization under $\phi$.

## 4. Higher-Order Conflict Hypergraph Planning
Minimal conflict hypergraph $H=(V,E)$ requires minimal hitting-set repair $\min \{|R| : \forall e \in E,\, R \cap e \neq \emptyset\}$.
**Counterexample:** A 3-way unit/scope/epoch conflict $\{v_1, v_2, v_3\}$ has empty pairwise conflict graph $G_2(H) = (V, \emptyset)$, so pairwise consistency checks pass while the joint state is inconsistent.

## 5. Stochastic Evidence Acquisition with Revocable Provenance
When source $s$ at revision $r$ is revoked (`Revoke(s, r)`), any derived certificate $\kappa$ with dependency $(s, r) \in \mathrm{Dep}(\kappa)$ must be invalidated, restoring open obligations $O_t \leftarrow O_t \cup \mathrm{Oblig}(\kappa)$.

## 6. Hierarchical Bellman Recurrence over Workflow Macros
Given macro options $\mathcal{M}$ with duration $L_m \ge 1$, cumulative discounted cost $C_m(s)$, and terminal distribution $P_m(\cdot \mid s)$:
$$V^*(s) = \max_{m \in \mathcal{M}(s)} \left[ -C_m(s) + \mathbb{E}_{s' \sim P_m(\cdot \mid s)} \gamma^{L_m} V^*(s') \right].$$
**Delayed-Value Counterexample:** A greedy myopic probe with immediate reward $-0.05$ and zero downstream disambiguation loses to an initial discovery probe costing $-0.20$ that unlocks an aliased continuation saving $> 1.0$ cost.

## 7. Joint Internal Recurrence & External Investigation Optimization
At $(a_t, h_{t,k})$ with internal pass cost $c_{\text{rec}}$ and external probe cost $c_{\text{ext}}$, internal recurrence is optimal iff $\mathbb{E}[\Delta V(h_{t,k} \to h_{t,k+1})] > c_{\text{rec}}$ and external probing cannot strictly dominate.
**Erasure Counterexample:** If persistent memory $h_{t,0}$ is reset/erased after an aliased clue, arbitrarily large internal recurrence $K \to \infty$ on $o_t$ alone has zero mutual information $I(h_{t,K}; \text{clue} \mid o_t) = 0$ and cannot recover the erased clue.

## 8. Counterexample-Guided Memory Expansion (CEGAR)
When an abstraction $\phi_n$ merges states $(\tau_0, \tau_1)$ with diverging optimal continuations, the host verifier witness $w$ adds a distinguishing coordinate $\psi_w$ to $\phi_{n+1} = (\phi_n, \psi_w)$, strictly decreasing conflict ambiguity until convergence on finite horizons.
