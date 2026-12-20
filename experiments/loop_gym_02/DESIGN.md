# From a weight coordinate to a skill

**The useful unit of interpretation in a rectified looped transformer is a weight direction at a particular visit, input and budget.** A stored matrix can do different work on its third and sixth uses. The useful unit of training is a verified choice whose effect can be retested on a new problem.

## What the Theta analogy buys us

[Weight Space Labs' Theta](https://github.com/weightspacelabs/theta/tree/e389fc60f3961e72bec04a58a647c07d8971f879)
learns to reconstruct neural weights with a conditional VAE. Its encoder maps
parameter tensors to latents. A differentiable decoder turns nearby latents
back into candidate weight changes. Layer names and shapes supply context.
This gives an investigator coordinates for comparing checkpoints and
proposing perturbations. The reconstruction objective by itself says little
about which circuit causes a decision. A decoded edit can change many
components simultaneously.

| Question | Dense untied network | Rectified looped transformer |
| --- | --- | --- |
| What is stored? | Distinct weights for successive layers | One shared block and a feedback schedule |
| Where might a behavior live? | A parameter group and an activation path | A parameter group **and the state when a particular visit reads it** |
| What does a weight edit change? | One layer and its downstream computations | Every visit using the block, including the states seen on later visits |
| How to isolate it? | Edit a component, patch activations and compare matched controls | Temporarily edit one visit, replay later visits, clamp the final proposal, compare with a tied edit |
| What survives as a skill? | A tested weight delta or routing rule | A reversible shared update tested at the intended budgets, plus a separate verification policy |

For a native Theta experiment, anchor the decoded displacement at the original
weights. With latent code z₀ and decoder D, use

    W(a) = W₀ + D(z₀ + a) − D(z₀).

At zero this recovers the exact input model even if reconstruction is lossy.
A small latent direction maps to a physical edit via the decoder Jacobian.
Match the actual decoded tensor displacement across methods. Equal latent
lengths can give very different weight changes. Keep the embedding and final
readout fixed when testing the recurrent core. Check zero-edit functional
parity, finite differences and action preservation across budgets first.

For an RLT with K visits, the update at one-based visit t is

    uₜ = F(W, xₜ₋₁, input)
    xₜ = (1 − ηₜ) xₜ₋₁ + ηₜ uₜ,    ηₜ = 1/(K − t + 1).

Write Jₜ for the state Jacobian of this entire update. With a readout y,
the first-order effect of a one-visit weight change Δ is

    Iₜ(Δ) = J_read J_K … J_{t+1} ηₜ (∂Fₜ/∂W) Δ.

For tied weights the differential is the sum over visits. Finite edits can
interact through the changed trajectory. The experiment measures finite
logit differences directly. A perturbation seen mainly at visit 3 might
cancel when written to all visits. Conversely, an apparently quiet early
write can change a later choice. Changing K also changes the preceding
feedback coefficients, so every context restarts the model.

There is one especially useful check. At the last visit η_K = 1, so the
final state is the last **proposal**. An early intervention that survives
to the final logit must have changed that proposal, assuming a fixed readout
and deterministic execution. Replacing the last proposal by its clean value
should erase the effect. This is a sanity check on the intervention and a
narrow statement about mediation. It cannot reveal a unique intermediate
path.

### Why start with local coordinates

The [LMT-03 experiments](https://github.com/MoralityLabAI/LoopedTransformers/blob/85eee03222ce7604819a5075031fe1f71a899a32/research/loop_muon_theta_03/REPORT.md)
found a native Theta representation eight times larger than the tiny target
matrix and no useful incremental improvement from its cross-checkpoint prior.
The [BPD functional study](https://github.com/MoralityLabAI/BPD/blob/090e6e87770fb9cecd440a93b019ec524b2c8938/research/bpd_foundations/theta02_functional/RESULTS.md)
found that reconstruction error and task preservation could diverge.
Its local PCA and small LoRA controls were competitive. The
[triadic learning study](https://github.com/MoralityLabAI/BPD/blob/336ca7a239ad0d74f54200f6c353f7f969571ce2/research/bpd_foundations/triad_cl01/RESULTS.md)
separates reached-state gating, anchored latent updates and verifier-gated teaching.

This gym uses **no Theta weights**. Its explicit, cheap comparator takes the
leading singular direction of each attention output block as a candidate
intervention. An equal-Frobenius random rank-one edit tests direction
specificity. The directions are recomputed on each live checkpoint. This
lets us test the value of the proposed feedback loop before paying for a
learned chart. It cannot estimate a Theta advantage. A native extension
would compare anchored Theta, local SVD, fit-only PCA and random directions
on the same frozen graphs, with separate wall-clock and matched-dose panels.

## One complete feedback cycle

1. **The RLT identifies diagnostic sites.** For each of three competing root
   rules, perturb just that token's projection on one attention head at
   visit 3 or 6. Editing a single use is a diagnostic intervention. A weight
   change in the saved model would affect all tokens and visits. Restart
   for each test, check unchanged sibling logits and clamp the last proposal
   for each early mode edit. Measure the signed final logit shifts.
2. **CGRT and the RLT propose what to check.** The compact CGRT from
   [loop gym 01](../loop_gym_01/RESULTS.md) pools probabilities from fresh
   K=2 and K=4 trajectories into one ranking. A ridge model trained on a separate
   calibration set combines this ranking, K=6 logits and visit effects to
   prioritize one rival per graph. It predicts the yield of a usable proof
   pair. This optimizes how LDT spends its checks. The checker stays fixed.
3. **LDT limits what can be rejected.** Try to disprove that one action by
   following its dependencies. Each proposed deletion must have a premise
   with no producer in the previous domain. The existing host
   [verification membrane](../../research_gym/core/hybrid.py) decides.
   If the rival survives, record an abstention. Otherwise CGRT searches
   the surviving frontier for a positive proof under the expansion cap.
4. **Lean checks the proposed training evidence.** A successful record has
   a compositional Horn proof, a closed set witnessing why one rival
   cannot fire, and, in the mechanistic arms, an intervention contrast about
   that same rival. The complete batch compiles before any update. A failed
   certificate aborts the round. Search proposes the Horn derivation.
   A fixed compiler builds the other statements from the graph and trace.
5. **Infuse one small skill.** Train a 24×4 adapter A with
   W_out = W_base + A V. The four rows of V are the two leading input
   singular directions of each frozen head, embedded in disjoint slots.
   A starts at zero. The loss softplus(1 + rejected logit − proved logit)
   trains a preference between independently checked actions. Each step
   projects the total write to at most 5% of the base projection norm.
   Only these 96 coefficients learn. The same update operates at every
   visit. No label, proof path or controller score is supplied at deployment.
6. **Recompute and test.** Rebuild the diagnostic directions and traces
   using the updated model on fresh programs. Compare with stale routing
   from the original model while requiring current evidence for admission.
   Repeat one update. Finally turn off the controllers and evaluate the
   skill on disjoint problems. A higher acceptance rate alone never justifies
   enabling the adapter.

## What Lean certifies

The [Lean definitions](../../research_gym/skill_infusion/Certificates.lean)
give three different kinds of evidence.

* A generated proof term solves a concrete Horn goal. The countermodel is
  closed under every rule and omits at least one premise of the rejected
  action. By induction every derivable atom is in any such closed set.
  A different rule can still prove the same goal.
* For the same rival, let b, p and s be logit readings for clean, targeted
  and matched-control executions, rounded in units of 0.0001. Lean checks
  that |p−b| exceeds |s−b| by at least 14 units. It proves a margin of at
  least 10 even with one integer unit of error on each reading. The head
  with larger excess is selected, which limits what this screen establishes.
* Given a fixed readout and exact terminal replacement, holding the final
  proposal fixed erases any earlier carry difference. Under those premises
  a robust observed contrast implies different last proposals. The theorem
  is conditional. PyTorch supplied the readings, weight hashes and runtime
  clamp checks. Lean does not execute or verify the FP32 neural network,
  certify the choice of hypothesis, or prove transfer.

## Skill-infusion contract

Keep three roles separate in the [Hermes research structure](https://github.com/MoralityLabAI/Hermes-Skills/blob/374ea72930ab9bac387ef809df58b805878596a1/research/README.md).
The task contract is proof-branch ranking. The research overlay is compound
observability and routing. The operations layer owns receipts, fresh-root
evaluation, rollback and adoption. The [development skill](SKILL.md) follows
the existing [skill template](../../research_gym/trm_skill_gym/skill_templates.py).
It is a distinct task from the existing dominance-graph deduction exercise.

Retain the frozen model as the fallback. The injected skill may change the
order in which actions are tried. Only independently verified symbolic
evidence can remove an action. Keep generation, calibration, two curation
pools and evaluation separate. Recheck retained tasks at any new K and
invalidate old diagnostic priorities when the checkpoint changes.
