# Loop combinations 01

Exploratory CPU development study. No external evaluation splits or pre-trained weights.
Use independently seeded layered Horn programs. A root is one program, including all
its subgoals, search paths, budgets, controls and fits. Compare results on the same
roots. Multiple fits describe optimization variability. They do not increase the
number of independent problems.

* Fit one shared rule transformer per memory mode and feedback schedule. Use the
  same initial weights and minibatch order within seed. Train on depths 3 through 5,
  score depth 4 and separately depth 7. Rejection sampling requires live and dead
  root moves. Keep every generated evaluation root irrespective of proof length.
* Screen plain looping, four single modules, all six dyads and all four triads.
  Also fit matched damping in both memory modes. Include random search, random
  with two verified projection passes, and the exact shortest-tree ceiling.
* Primary readout is completed proofs at depth 7 within 15 expansions, six total
  neural passes, averaged across fits. Primary comparison is CGRT + MoLT + LDT
  against MoLT + LDT. Compare the same total number of block calls (2 + 4 vs 6).
  The context sham permutes the merged scores within sibling groups. Compare RLT
  arms with the corresponding matched damping as an additional control. Secondary
  readouts include depth 4 within nine expansions and doubled inference compute
  on the very same roots. Count a failure as the full cap.
* A five percentage point increase warrants further study. Treat all 14 nonempty
  combinations vs plain as a descriptive screen in addition to the primary
  contrast. Use 15 planned contrasts for resolution planning, family alpha 0.05.
  No significance or causal claims. Record both directions of paired changes,
  resource use and every outcome. Only independently generated development data
  may be used here. Any confirmation needs fresh roots and a new protocol.
* Abort on a nonfinite gradient, an uncertified deletion, a malformed solution
  or a failed requested Lean replay. Lean checks explicit terms after search.
  CPU only. No GPU, remote training, search-time Lean server or Mathlib.

Use 1,536 training roots and 512 evaluation roots per depth, dataset namespace
`loop01`. Four seeds (17, 29, 43, 71), 192 AdamW updates each, batch 32,
width 24, learning rate 0.003, six training loops, two lattice passes. Full
command and code hashes are recorded with the results. The planning target
is +10 points. No sealed confirmation cohort is part of this study.
