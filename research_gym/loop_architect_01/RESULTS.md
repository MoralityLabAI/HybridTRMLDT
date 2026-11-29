# LOOP-ARCHITECT-01 results

Inkling 2 Mini received six cost-sensitive GSPO LoRA updates on verifiable looped-transformer
architecture exercises. Generation 0 was the sole accepted checkpoint. It solved 35 of 36
acceptance tasks, compared with 33 for vanilla, and used 4.2% more completion tokens on that split.

The final evaluation paired that checkpoint with vanilla on 78 frozen test tasks from 13
families. All six `quotient_check` tasks came from a family excluded from training and checkpoint
selection. Both arms used greedy decoding, reasoning effort 0.2, and a 4,096-token completion cap
through Tinker's free Inkling 2 Mini model. The run reused 29 saved vanilla results and completed
the remainder with up to four independent requests in flight. The final summary's request and
token counters cover the resumed process. The tables use all saved rows.

[Research survey](SURVEY.md) · [Split manifest](data/manifest.json) ·
[Training and test receipts](receipts/train/)

### Generations (paired greedy evaluation on the 36-task acceptance partition)

| gen | datums | frontier tasks | rollouts correct | predecessor | candidate | pred correct | cand correct | pred tokens | cand tokens | accepted |
|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|
| 0 | 48 | 2 | 41/48 | base | la01-g0-1795888176 | 33 | 35 | 52414 | 54615 | True |
| 1 | 48 | 2 | 43/48 | la01-g0-1795888176 | la01-g1-1795889800 | 35 | 33 | 54615 | 56038 | False |
| 2 | 48 | 5 | 36/48 | la01-g0-1795888176 | la01-g2-1795890747 | 35 | 31 | 54615 | 47627 | False |
| 3 | 48 | 3 | 39/48 | la01-g0-1795888176 | la01-g3-1795894528 | 35 | 33 | 54615 | 54908 | False |
| 4 | 48 | 1 | 47/48 | la01-g0-1795888176 | la01-g4-1795898281 | 35 | 32 | 54615 | 52663 | False |
| 5 | 48 | 0 | 44/48 | la01-g0-1795888176 | la01-g5-1795902150 | 35 | 34 | 54615 | 50490 | False |

### Sealed test partition (greedy, 78 tasks; head `la01-g0-1795888176`)

| family | base correct | adapter correct | base mean tokens | adapter mean tokens |
|---|---:|---:|---:|---:|
| attribution | 5/6 | 4/6 | 1840.5 | 1422.0 |
| causality_audit | 6/6 | 6/6 | 688.3 | 600.3 |
| contraction_certificate | 6/6 | 6/6 | 1542.2 | 1448.5 |
| design_budget | 6/6 | 3/6 | 2688.3 | 2845.3 |
| frontier_select | 6/6 | 6/6 | 471.3 | 468.8 |
| invalidation | 2/6 | 6/6 | 3250.5 | 3181.0 |
| lowrank_crossover | 6/6 | 6/6 | 651.7 | 678.3 |
| matched_control | 5/6 | 5/6 | 909.8 | 844.5 |
| param_count | 6/6 | 6/6 | 872.3 | 872.5 |
| prefix_depth | 6/6 | 6/6 | 1498.2 | 1830.8 |
| proof_depth | 5/6 | 6/6 | 2107.8 | 1897.8 |
| quotient_check (held out) | 6/6 | 6/6 | 516.3 | 454.2 |
| visit_accounting | 6/6 | 5/6 | 1882.3 | 1701.2 |

Total: base 71/78, adapter 71/78; discordant base-only 5, adapter-only 5, exact McNemar p = 1.000. Completion tokens: base 113,518, adapter 109,472 (-3.6%). Successes per 1k tokens: base 0.625, adapter 0.649.
Held-out family quotient_check: base 6/6, adapter 6/6; incomplete answers base 4, adapter 0.
