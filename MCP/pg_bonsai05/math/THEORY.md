# PG-BONSAI-05 Mathematical Foundations: Resource-Bounded Epistemic Controller

Let $a_t \in \mathcal{A}_{\text{lat}}$ be the public host-verified lattice state (evidence records with `(source, rev, scope, unit, trust)`, active verification obligations $O_t$, certified exclusions $X_t$, and tool-capability mask $\Gamma_t$), and let $h_{t,k} \in \mathbb{R}^d$ be the controller's private recurrent workspace after $k$ internal passes at step $t$.

## 1. Continuation-Relative State Equivalence ($\sim_C$)
**Definition.** Under continuation family $C = (\Gamma, G, \Sigma, \mathrm{Auth})$ (toolset, goal, schema, authority), two histories $s, s'$ are continuation-equivalent ($s \sim_C s'$) iff for every admissible continuation $\tau \in C$, the host verifier outcome and optimal continuation value coincide: $\mathrm{Ver}(s, \tau) = \mathrm{Ver}(s', \tau)$ and $V^*_C(s) = V^*_C(s')$.
**Counterexample to static bisimulation:** Two histories with identical evidence values for `scope=staging` vs `scope=prod` are equivalent under read-only `staging` queries, but diverge once `Auth` upgrades to `prod` write capability.

## 2. Minimal Conflict Hypergraphs & Higher-Order BPD Separation
**Definition.** A conflict hypergraph $H = (V, E)$ has evidence atoms $V$ and minimal inconsistent subsets $e \in E$ ($|e| \ge 2$). A minimal repair is a minimal hitting set $R \subseteq V$ intersecting every $e \in E$.
**Higher-order BPD separation:** Pairwise projections $G_2(H)$ cannot distinguish $\{v_1, v_2, v_3\}$ being jointly inconsistent ($e=\{v_1,v_2,v_3\}$ with every pair consistent) from a conflict-free triple.

## 3. Action-Equivalent Compactification & Stochastic Intervention Quotients
**Theorem (Action-Equivalent Quotient).** Let $\phi: \mathcal{S} \to \bar{\mathcal{S}}$ collapse states only when (i) public obligations $O(s)=O(s')$, (ii) capability/authority $\mathrm{Auth}(s)=\mathrm{Auth}(s')$, and (iii) $\forall a \in \mathcal{A}(s)$, $\max_{s,s':\phi(s)=\phi(s')} |R(s,a)-R(s',a)| + \gamma \|P(\cdot|s,a)\circ\phi^{-1} - P(\cdot|s',a)\circ\phi^{-1}\|_1 \le \varepsilon$. Then $|V^*(s) - V^*(\phi(s))| \le \frac{\varepsilon}{1-\gamma}$.
**Counterexample:** Merging states with identical observations/rewards but different unverified obligations violates authorization safety ($\mathrm{AuthError} > 0$).

## 4. Evidence Revocation & Source-Dependent Memory
**Operation.** `Revoke(src, r_old)` retracts all cached claims $c$ with $\mathrm{source}(c)=\mathrm{src} \land \mathrm{rev}(c) \le r_{\text{old}}$, re-opens any obligation $o$ whose sole witness was retracted, and invalidates derived certificates depending on $c$.
**Counterexample to monotonic-only cache:** Retaining a cached `rev=1` approval after `rev=2` revocation yields false authorization on the next write.

## 5. Noncommuting Workflow Composition
Tool operators $T_1, T_2$ with schema/capability side effects do not commute: $T_{\text{auth}} \circ T_{\text{write}} \neq T_{\text{write}} \circ T_{\text{auth}}$ (authorization before write succeeds; write before authorization fails with `E_UNAUTH`).

## 6. Counterlogical Repair & CEGAR
When the neural LDT proposes exclusion $x \notin \mathrm{Cert}(a_t)$, the host verifier rejects $x$ and returns a minimal counterexample witness $w$; CEGAR refines $a_t \leftarrow a_t \sqcup \mathrm{Oblig}(w)$ so subsequent passes must resolve $w$ rather than re-proposing $x$.

## 7. Verification-Obligation Selection under Correlated Failures
For obligations $O = \{o_1, \dots, o_m\}$ with joint failure distribution $P(F_1,\dots,F_m)$ and check costs $c_i$, selecting $k$ checks greedily by marginal failure-coverage $\Delta_i(S) / c_i$ avoids redundant correlated checks that independent ranking $\mathbb{P}(F_i)/c_i$ wastes budget on.

## 8. Joint Resource Allocation $(K, E, V, M)$
At state $(a_t, h_{t,k})$ with remaining external budget $B_{\text{ext}}$ and compute budget $B_{\text{comp}}$, the Bellman equation chooses among internal recurrence ($K$), external probe ($E$), certificate verification ($V$), memory retrieval ($M$), repair, macro, cold rediscovery, abstention, or final action:
$$V^*(s) = \max_{u \in \mathcal{U}(s)} \left[ -c(u) + \mathbb{E}_{s' \sim P(\cdot|s,u)} V^*(s') \right].$$

## 9. Information-Theoretic Bounds on Continuation-Sufficient Memory
By the Data Processing Inequality and Fano's inequality, if a compressed workspace $h_{t,k}$ has capacity $C(h) < I(S_t; A^*_{\ge t} \mid a_t)$ nats, any decoder $\hat{\pi}(a_t, h_{t,k})$ incurs error probability $P_e \ge \frac{H(A^*_{\ge t} \mid a_t) - C(h) - \log 2}{\log |\mathcal{A}|}$.

## 10. Policy-Relative Abstraction with Bounded Utility Regret
If $\hat{\pi}$ is optimal on an $\varepsilon$-approximate policy-relative quotient $\phi_{\hat{\pi}}$, its value regret on the ground MDP satisfies $V^*(s) - V^{\hat{\pi}}(s) \le \frac{2\varepsilon}{(1-\gamma)^2}$ when authorization constraints are preserved in $a_t$.
