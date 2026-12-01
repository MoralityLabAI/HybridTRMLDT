# PG-BONSAI-07 Mathematical Foundations

## 1. Selective Evidence Invalidation & Memory Repairability
Under a latent workspace decomposition $h = h_{\text{pos}} \oplus h_{\text{src}}$, suppose a source revision `(src_0, rev_0)` invalidates only the source slot coordinate while continuation transitions for unaffected subgoals depend solely on `(a_t, h_{\text{pos}})`. A surgical operator $\mathcal{R}(h) = (I - P_{\text{src}}) h + \hat{h}_{\text{src}}$ incurs strictly bounded repair cost $c_{\text{patch}} \ll c_{\text{reset}}$ with **zero** collateral loss on unaffected coordinates. See `PgBonsai07.selective_revocation_preserves_independent` and `PgBonsai07.continuation_equiv_repair_sound` (`PgBonsai07.lean`, kernel-checked in Lean 4.34.1).

## 2. SelfModel Approximate Bellman Regret
For greedy/adaptive pass allocation $\hat{k}(s)$ guided by SelfModel estimates $\hat{u}(s, k)$ with $|\hat{u}(s, k) - Q^*(s, k)| \le \varepsilon$ and horizon $H$, total discounted return regret obeys:
$$V^*(s) - V^{\hat{\pi}}(s) \le \frac{2\varepsilon(1 - \gamma^H)}{1 - \gamma}.$$

## 3. Spurious Probe vs Causal Subspace Dissociation
High held-out linear probe correlation ($R^2 \approx 1$) is **necessary but not sufficient** for causal mediation: two correlated directions $v_{\text{causal}}, v_{\text{spurious}}$ can achieve identical probe accuracy while counterfactual intervention along $v_{\text{spurious}}$ yields $0\%$ behavioral shift vs $100\%$ along $v_{\text{causal}}$. Causal confirmation therefore requires paired counterfactual trajectories + norm/covariance-matched controls + exact orthogonal restoration (`PgBonsai07.causal_restoration_exact`).

## 4. Scientific & Mathematical Investigation MDP
An epistemic researcher choosing among `read_source`, `check_derivation`, `run_experiment`, `retrieve_certificate`, `revise_hypothesis`, `repair_memory`, `verify_obligations`, `abandon_hypothesis`, and `publish_finding` must distinguish genuine proofs (`theorem_verified`), counterexamples (`counterexample_found`), narrowed theorems (`narrowed_theorem`), falsifying negative results (`negative_result`), and justified abstentions (`hypothesis_abandoned`) from high-prior-correlation false alarms.
