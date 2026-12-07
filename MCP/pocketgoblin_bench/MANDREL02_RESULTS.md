# MANDREL-02 development result (2026-12-07)

Source commit: ff3aa532bbec4c295590dace3d21df3f82987639.
[Hosted run](https://github.com/MoralityLabAI/HybridTRMLDT/actions/runs/47744321339), job 146382525902, artifact 16026803843. All 11 adapter tests passed. Native training finished successfully on CPU. Source-only results summary; raw paired rows and training receipts remain in the hosted artifact.

64 train roots / 64 development roots (54 answerable, 10 absent); one model seed (7). Seven paid opens maximum. Guarded readout below. Failure-inclusive opens/success sums all 64 episodes, including absent and failed cases.

| Arm | Success /54 | Opens/success | Poison reads | Mean router FLOPs |
|---|---:|---:|---:|---:|
| BFS | 2 | 223.5 | 0 | 0 |
| BM25 | 40 | 7.25 | 17 | 0 |
| Typed greedy | 40 | 7.90 | 17 | 0 |
| Oracle | 54 | 3.94 | 2 | 0 |
| Dense utility | 44 | 6.43 | 15 | 139877 |
| Dense binary | 39 | 7.49 | 19 | 134602.5 |
| Looped utility | 41 | 7.39 | 8 | 83303215 |
| Looped binary | 45 | 6.40 | 8 | 79377735 |
| Looped utility depth 1 | 42 | 7.00 | 10 | 25610475 |
| Looped utility shuffled targets | 0 | undefined | 0 | 154905480 |
| TRM utility | 43 | 6.70 | 8 | 101958450 |
| TRM binary | 46 | 5.98 | 6 | 99140250 |

All arms had zero proven absence; the ten absent roots remain unresolved at their budget. The host guard and independent synthetic receipt oracle own acceptance; poison read reduction is not evidence of independent neural verification. Unguarded TRM binary also scored 46/54 with zero premature stops. The shuffled utility arm scored 0/54 and stopped prematurely on all 64 unguarded roots. Other unguarded metrics are in the artifact.

TRM binary vs BM25 is +6/54 = +11.11 pp on this development set, with 17.54% fewer graph opens per success. These are descriptive, selected after evaluating multiple arms, not a confirmatory effect. Router FLOPs do not include lexical/control work; this is not an end-to-end cost win. Dense utility is two successes behind TRM binary at about 709x lower measured router forward FLOPs. Utility looped depth 1 scored one more success than three passes; the corresponding recurrence claim remains unsupported. No architecture promotion, no hidden test generated, no live Mandrel or real Codex corpus. Relative to MANDREL-01 both data and environment changed; the runs are not controlled before/after comparisons.

Next: preregister paired TRM-binary vs dense-utility vs BM25 under matched evidence and compute budgets across independent project families and model seeds; evaluate binary depth-one and FLOP-matched controls before interpreting recurrence. Use EvalMath preflight on development root-level contrasts and hold confirmation externally. Add a real snapshot receipt verifier and an incremental live adapter before production use. Full DataGoblin registration is research-only in PR #304, and does not replace the existing looped_modules metric.
