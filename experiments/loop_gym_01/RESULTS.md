# How much loop depth should a proof search share?

**Splitting the budget helped on deeper proofs at twelve passes and hurt at six.**
With two rounds of verified pruning, CGRT + MoLT + LDT solved 57.76% of the
depth-7 problems at twelve passes, compared with 44.29% for MoLT + LDT.
At six passes the same triad solved 47.31% versus 52.98% for the pair. All four
training seeds showed both directions. The strongest twelve-pass result among
the six dyads and four triads, **58.69% for CGRT + LDT**, tied CGRT alone.

These are exploratory results from 1,024 generated Horn problems. Lean verified
1,069 distinct problem/proof pairs across both runs, covering 777 different
problems solved by at least one policy. The other reported outcomes include
repeated searches and failures. This experiment tests bounded search on a
synthetic fragment. It gives no estimate of Mathlib performance.

## Two verified pruning rounds

Each cell is the mean percentage of problems solved over four paired fits
(17, 29, 43, 71). Each depth has 512 distinct roots. The search can expand
nine goal stacks at depth 4 and fifteen at depth 7. A CGRT entry splits six
passes into 2+4 or twelve into 4+8, scoring one shared frontier. A single
context uses all passes in one recurrent trajectory. Only the neural block
count is matched.

| Modules | Depth 4, K=6 | Depth 4, K=12 | Depth 7, K=6 | Depth 7, K=12 |
| --- | ---: | ---: | ---: | ---: |
| Plain loop | 68.41 | 68.75 | 51.76 | 45.41 |
| CGRT | 79.93 | 69.48 | 48.14 | 58.69 |
| MoLT | 68.02 | 67.82 | 52.98 | 44.29 |
| LDT | 68.41 | 68.75 | 51.76 | 45.41 |
| RLT | 68.02 | 67.48 | 45.61 | 46.29 |
| CGRT + MoLT | 79.54 | 70.17 | 47.31 | 57.76 |
| CGRT + LDT | 79.93 | 69.48 | 48.14 | 58.69 |
| CGRT + RLT | 76.81 | 69.53 | 51.42 | 48.63 |
| MoLT + LDT | 68.02 | 67.82 | 52.98 | 44.29 |
| MoLT + RLT | 69.24 | 67.77 | 41.89 | 43.41 |
| LDT + RLT | 68.02 | 67.48 | 45.61 | 46.29 |
| CGRT + MoLT + LDT | 79.54 | 70.17 | 47.31 | 57.76 |
| CGRT + MoLT + RLT | 76.22 | 71.04 | 49.37 | 46.14 |
| CGRT + LDT + RLT | 76.81 | 69.53 | 51.42 | 48.63 |
| MoLT + LDT + RLT | 69.24 | 67.82 | 41.89 | 43.41 |

**Primary comparison.** On deep problems at K=6, the CGRT + MoLT + LDT
triad solved 235, 252, 241 and 241 problems by seed. MoLT + LDT solved 265,
288, 260 and 272. With fits averaged within each root, the triad improved
43 roots, lost 74 and tied 395 (−5.66 percentage points). Capped expansions
averaged 13.24 versus 12.74. At K=12 the triad improved 100, lost 8 and tied
404 (+13.48 points), with 12.55 versus 13.44 expansions. On short problems
it gained 11.52 and 2.34 points respectively.

**Controls.** The shortest proof fit the cap for 456/512 short and 414/512
deep roots, which bounds any strategy using this proof language and budget.
Random priorities solved 25 short and one deep root. With two LDT passes
they solved 62 and two. Shuffling the triad's scores among sibling rules
reduced deep completion to 14.21% and 18.12% at K=6 and 12. RLT showed no
consistent advantage over matched damping. For instance, on deep problems at
K=6, MoLT + RLT scored 41.89% versus 37.16% with damping, while CGRT + RLT
scored 51.42% versus 52.10% with damping. MoLT + RLT varied from 30.08% to
53.52% across fits. [Counts for every fit and control](cpu/metrics.csv)
and [paired differences](cpu/paired.csv) include all seven damping controls.

## Follow-up on the same roots

The [two follow-up questions](FOLLOWUP.md) were chosen after reviewing the
first run. All eight re-trained models matched the first run's weight hashes.
The 25,600 overlapping outcomes without LDT, including random search, matched
exactly. These repeats add no independent evidence.

**Do both contexts help?** Without LDT, the combined 4+8 MoLT search solved
57.76% at depth 7. Single contexts solved 50.29% at four passes, 47.17% at
eight, and 44.29% at twelve. The combined search outscored both cheaper
constituents for every fit. Only the twelve-pass comparison matches its
total block calls. On the shorter problems the four-pass MoLT score of
70.80% slightly exceeded the 4+8 score of 70.17%.

**Does more pruning help?** On depth 7, moving from two to six LDT rounds
removed an average of 27.61 rules instead of 9.32 from 54 rules per graph.
This extra work mattered most for the shorter neural budget.

| Depth-7 policy | K=6, two rounds | K=6, six rounds | K=12, two rounds | K=12, six rounds |
| --- | ---: | ---: | ---: | ---: |
| MoLT + LDT | 52.98 | 53.32 | 44.29 | 44.29 |
| CGRT + MoLT + LDT | 47.31 | 55.66 | 57.76 | 57.91 |
| MoLT + LDT + RLT | 41.89 | 46.09 | 43.41 | 45.17 |

At K=6 the CGRT triad gained 8.35 points with deeper pruning, improving 56
roots and losing none after averaging fits. At K=12 it gained 0.15 points.
Deep random search with LDT rose from 0.39% to 31.84%. On depth 4 the
symbolic process reached its fixed point after four strict refinements and
random search reached 68.55%. The verifier supplies substantial information
by itself. The next useful comparison would charge both neural inference
and symbolic pruning against the same elapsed-time budget.

## Evidence and limits

The [protocol](PROTOCOL.md) fixes one primary contrast and a 14-arm screen
against plain. All 15 are reported. Subset, damping, depth and follow-up
comparisons are descriptive. Training used 1,536 separate graphs of depths
3–5. A root is a generated program, conditional on the fitted models. Depth
sweeps, fit repeats and subgoals are correlated observations. The 190,464
initial and 100,352 follow-up outcomes provide 512 roots each for the primary
and secondary depths. There was no sealed confirmation readout.

The [EvalMath planning check](preflight.json) found **no positive pilot
signal** for the primary contrast. The scientific minimum was +5 points
and the target +10. The mean contrast was negative. The 95% upper tolerance
bound for the 95th percentile of absolute per-root shuffled-minus-baseline
effects saturated at 100 points (order statistic 495/512). A sibling shuffle
is a severe intervention on binary outcomes. That floor cannot resolve a
10-point gain or give a useful confirmation sample size. The gate also
flags the unsealed sample. No positive causal claim or equivalence follows
from these data. A new confirmation would need fresh independent programs
and a more informative matched control.

## Execution and replay

The four-core, 16 GiB Linux environment ran CPU float32, four workers and
one PyTorch thread per worker. All models had 4,873 learned parameters.
The first run took 147.8 s including Lean, with 372.4 process CPU seconds
in fitting and evaluation and 1.92 GiB sampled peak summed RSS. The
follow-up took 67.3 s, 136.1 fit/eval CPU seconds and 1.90 GiB peak.
Concurrent tests and separate replay can affect timings. RSS includes shared
pages. Study timings include setup and checks. Fit/eval CPU times exclude
data preparation, output and Lean.

| Run | Configuration | Per-root outcomes | Fit and Lean receipts |
| --- | --- | --- | --- |
| Initial | [Plan](cpu/plan.json) | [JSONL gzip](cpu/outcomes.jsonl.gz) | [990 verified terms](cpu/run.json) |
| Follow-up | [Plan](followup/plan.json) | [JSONL gzip](followup/outcomes.jsonl.gz) | [973 verified terms](followup/run.json) |

See the [gym instructions and source pins](../../research_gym/loop_gym/README.md).
From the repository root, run the following with fresh output directories
and Lean 4.19.0 on PATH. The original used Python 3.12.14 and torch 2.16.0+cpu.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m research_gym.loop_gym --out runs/main --workers 4 --lean lean
python -m research_gym.loop_gym --out runs/followup --workers 4 --lean lean \
  --rounds 6 --budgets 4 6 8 12 \
  --arms molt molt+ldt cgrt+molt cgrt+molt+ldt molt+rlt molt+ldt+rlt

# Audit the committed data, including graph regeneration, proof references,
# paired tables, source hashes and overlapping predictions.
python -m experiments.loop_gym_01.audit --pilot pilot.json
python -m research_gym.loop_gym --replay --out experiments/loop_gym_01/cpu --lean lean
python -m research_gym.loop_gym --replay --out experiments/loop_gym_01/followup --lean lean
```

For the optional planning check, use [EvalMath at 6410885](https://github.com/MoralityLabAI/EvalMath/tree/641088594873f15eb01d3880449c56867b6d788a)
as a sibling checkout. The strict command exits 2 for this development pilot.

```sh
python ../EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py \
  --pilot pilot.json --strict --report --out planning.json
```
