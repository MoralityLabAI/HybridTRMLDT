# Can an RLT learn a skill from proofs about its own behavior?

**Keep the logical checks. Use mechanistic evidence for diagnosis, with
its value for admission still open.** The RLT with visit-assisted curation
improved deep proof completion by 2.64 percentage points over its frozen base.
It fell 1.27 points behind a policy that used ordinary scores to decide
which action to check. The intervention was measurable. Giving those
measurements to the router did not produce the hoped-for advantage.

[Design and Theta analogy](DESIGN.md) · [Protocol](PROTOCOL.md) ·
[Try the reversible skill](SKILL.md) · [Per-seed metrics](metrics.csv)

## How the feedback loop worked

A small RLT scored candidate rules. We changed a single head's output
projection for one token at one visit and reran the model. The learned
priority policy used those measurements to allocate one LDT verification
request per graph. LDT removed only independently refuted actions.
CGRT used two fresh contexts, K=2 and K=4, to find a proof on a shared
frontier. Lean checked the positive derivation, the countermodel for a
rejected rival and, where required, an intervention contrast on that rival.
A 96-coefficient adapter trained the RLT to prefer the proved action.
The updated RLT supplied new evidence for the next round.

The fitted network uses an analytic local singular-vector representation.
The [Theta method](https://github.com/weightspacelabs/theta) motivated the
weight-coordinate question. No native Theta checkpoint was run. CGRT searched
Horn derivations. A fixed compiler instantiated the mechanistic and lattice
proof obligations. The [Lean code](../../research_gym/skill_infusion/Certificates.lean)
proves finite and conditional statements about the readings. PyTorch is
responsible for their measurement.

## Main comparison

Each row uses the same 256 short and 256 deep development roots, averaged
over seeds 17, 29, 43 and 71. Every trained policy took two rounds of 12
certified pairs per seed. Evaluation used the RLT alone, K=6, with caps of
9 and 15 expansions. Training and evaluation graphs were disjoint. Every
attempted verification appears in the [raw records](cpu/records.json.gz).

| Verification priority | Qualified pairs¹ | Depth 4 solved | Depth 7 solved | Depth 7 live first choice |
| --- | ---: | ---: | ---: | ---: |
| Frozen model | — | 70.41% | 37.11% | 82.62% |
| Visit effects + scores | 386 | 71.00% | 39.75% | 82.52% |
| Scores only | 405 | 70.70% | 41.02% | 81.64% |
| Matched random directions | 376 | 71.09% | 37.40% | 82.52% |
| Original checkpoint priorities | 387 | 70.90% | 40.72% | 83.79% |
| Most uncertain action | 379 | 71.09% | 39.45% | 78.71% |
| Random action | 209 | 70.61% | 37.01% | 85.74% |
| Logical checks only | 639 | 70.51% | 38.48% | 83.20% |

¹ Each policy had 1,024 requests across two rounds and four fits on 256
curation roots. Counts repeat problems across seeds. Qualified means
eligible before the cap. The first 12 per seed and round entered the
Lean-compiled batches. The logic policy skips the contrast and uses a
router calibrated for that different target. All other policies require
the same contrast at admission, even when selecting by scores alone.
There were 672 training pair uses across the seven policies, comprising
98 distinct (root, proof, rejected rule) triples.

* **Primary readout.** Visit-assisted completion counts were 94, 114, 98
  and 101 out of 256, versus 106, 104, 109 and 101 with scores alone.
  Averaging seeds within each deep root, 20 improved, 29 regressed and
  207 tied. Against the base, 41 improved, 25 regressed and 190 tied.
  The visit arm retained short performance, gaining 0.59 points on average.
* **LDT scheduling.** Both the visit and score policies refuted 751 of
  1,024 rivals. They used 5,486 and 5,494 strict lattice checks, respectively,
  and 8,955 and 8,903 search expansions. Their first-round training sets
  shared 42 of 48 root selections. Fresh diagnostics also trailed stale
  priorities by 0.98 points on deep completion. Changes in policy often
  made little difference to the data the model actually saw.
* **Behavior.** The visit arm's live first choice count was 845/1,024
  seed/problem observations, versus 846 for the base. Its mean capped
  expansions fell from 13.64 to 13.47. Improved proof completion need not
  mean improved top-choice accuracy. See [one rescue and one regression](SKILL.md).
* **Verification.** Lean 4.19.0 checked 358 distinct evaluation proof terms
  across 329 solved roots. Different policies can solve the same problem
  with different terms. See the [run receipt](cpu/run.json).

## What the intervention measured

Mean absolute final logit movement during the first round, averaged across
the same three root actions per graph, 128 graphs and four fitted models.
Every edit had 30% of the chosen output head block's Frobenius norm and
lasted one visit. Shape and dose were matched. The leading mode carries
more weight-aligned signal by construction, so the contrast alone cannot
identify a semantic feature.

| Changed site | Leading mode | Random control |
| --- | ---: | ---: |
| Head 0 at visit 3 | 0.11277 | 0.00401 |
| Head 0 at visit 6 | 0.58373 | 0.03279 |
| Head 1 at visit 3 | 0.01790 | 0.00471 |
| Head 1 at visit 6 | 0.24367 | 0.01346 |

For example, seed 17 on `infusion01/round1/5/0` produced a proof beginning
with rule 43 and a countermodel for rule 45. On rule 45 at visit 3, head 0,
the clean, edited and control logits rounded to −5.9750, −5.9383 and
−5.9716. The excess movement was 0.0333. The final-proposal clamp restored
the baseline. The rule was already strongly disfavored. A large local
response can select an example the model already ranks correctly.

## Follow-up with the same router

The [follow-up](GATE.md) held the initial logic router's requests fixed and
reproduced its logged outcomes and first-round weight hashes. It compared
one update from the first 12 logical pairs with one from the first 12
that also passed the contrast. The two sets shared 35/48 selections.
Evaluation used 512 fresh graphs, disjoint from the main study.

| One-round policy | Depth 4 | Depth 7 | Depth 7 solved by seed |
| --- | ---: | ---: | --- |
| Frozen | 61.72% | 38.48% | 87, 95, 112, 100 |
| Logic | 61.91% | 40.04% | 105, 105, 101, 99 |
| Logic plus intervention certificate | 62.30% | 39.65% | 106, 105, 93, 102 |

The extra condition changed deep completion by −0.39 points, with 19
roots improving, 22 worsening and 215 tying. The result is inconclusive.
It gives little reason to require the extra computation for this skill.
Lean checked [322 distinct evaluation proofs](gate_cpu/run.json).
[Paired outcomes](gate_cpu/records.json.gz) include the exact selected indices.

## Decision and limits

This development pilot missed the +5 point primary improvement criterion.
The [EvalMath preflight](preflight.json) found no positive signal. Its
seven-comparison planning check used 256 deep programs conditional on
these fits, a 10-point target and a per-root random-direction versus
score-only sham. The 95/95 upper tolerance bound was 50 points at rank
250/256. Binary outcomes and four repeated fits make this a coarse
instrument. The design has no sealed confirmation partition and cannot
establish equivalence, a causal mechanism for transfer or any gain on
Mathlib. All bundles remain development-only and disabled by default.

A better next hypothesis is to prioritize **correctable mistakes**. Require
a verified rival to compete with the proof under the current ranking, then
test whether a small temporary edit actually rescues a bounded search
against matched random edits without breaking previously solved examples.
Use fresh calibration and assessment roots before considering promotion.
