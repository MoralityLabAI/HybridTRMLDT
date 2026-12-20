# Can proofs about RLT interventions improve an infused branch-ranking skill?

This is a development pilot with fresh synthetic programs. It uses a local
singular-vector coordinate system. No pretrained Theta checkpoint participates.
The engineering runs used separate roots and seeds before this protocol.

**Primary contrast.** At K=6 on 256 depth-7 development problems, compare the
standalone RLT's proof completion after visit-assisted curation with the same
adapter procedure using score-only curation. Test on the same problems at a
15-expansion cap without a lattice, multiple contexts or a teacher. Average
four fits (17, 29, 43, 71) within a problem. Retention is standalone depth-4
completion on 256 more roots with a nine-expansion cap. Record live first
choices, rescues, regressions and verification yield. The meaningful
improvement is +5 percentage points with at most 2 points of retention loss
against the frozen model. Planning target +10 points. There are seven planned
comparisons of the visit policy with six alternatives and the frozen base,
family alpha .05. All comparisons are exploratory. No sealed confirmation,
automatic adoption or protected evaluation. Use a per-root matched random-axis
minus score-only contrast to size the sham floor. The unit is a generated
program conditional on these fits.

**Two rounds.** Start from 768 training graphs of depths 3–5 and a frozen RLT
trained for 128 updates. Calibrate a ridge priority for verified-pair yield on
all three options of 64 separate depth-6 graphs. Freeze the coefficients.
For each of two fresh pools of 128 depth-6 graphs, choose just one rival to
check per graph. CGRT scores one frontier with contexts 2+4. LDT proposals
are restricted to the rival's dependency cone. Allow 18 proof expansions.
Record actual work. Equal requests do not imply equal verification latency.

The visit priority augments raw scores with head-local probes at visits 3
and 6, each with 30% of the corresponding head block's Frobenius norm.
The alternatives use scores, equal-dose random directions, original checkpoint
diagnostics, uncertainty, random ordering or score-only priority calibrated
for ordinary logical certificates without a mechanism gate. All but that last
policy need a visit-3 effect on the rejected action exceeding a random
control by 14 integer units of 0.0001. Take the better of two heads, so
this is a selection criterion and cannot establish a unique mechanism.
The stale policy must still pass the current checkpoint's gate.

Use the first 12 accepted pairs per round or the smallest available count
across policies if lower. Stop on zero. Compile the complete round in Lean
before learning. Take 12 Adam steps on each batch, with a shared, tied
rank-at-most-four update confined to 5% of the frozen output projection
norm. Check the final model on disjoint problems only after both rounds.
