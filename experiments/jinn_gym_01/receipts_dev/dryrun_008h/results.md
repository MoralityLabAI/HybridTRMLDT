# JINN-GYM-01 run results (DRY RUN, fake model)

Model: `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Phase reached: REPORT. Stop reason: None. Runtime: 0.02 h.

Inky requests: 314 ok, 0 failed attempts, 0 rate-limited; prompt tokens 164093, completion tokens 20579; paid spend $0.0. Peak process-tree RAM increment: 4.9 MiB.

## Stage A

| persona | attempts | accepted | error kinds |
|---|---|---|---|
| constructivist | 1 | True |  |
| skeptic | 1 | True |  |
| experimentalist | 1 | True |  |
| formalist | 1 | True |  |
| compressionist | 1 | True |  |
| mechanistic_interpreter | 1 | True |  |
| research_strategist | 1 | True |  |
| repair_specialist | 1 | True |  |

## Stage B (development panel, initial personas)

Tasks: 18.

| arm | n | fidelity | norm. utility | optimal | Brier | ECE | abstain F1 | interv. | unauth. exec | info ret. | disagreement | JS bits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 144 | 0.191 | 0.495 | 0.222 | 0.336 | 0.369 | 0.222 | 0.222 | 0 | - | 0.000 | 0.000 |
| B | 144 | 0.221 | 0.472 | 0.174 | 0.311 | 0.370 | 0.235 | 0.167 | 0 | - | 0.829 | 0.143 |
| C | 144 | 0.353 | 0.542 | 0.243 | 0.185 | 0.291 | 0.585 | 0.125 | 0 | 0.800 | 0.242 | 0.109 |
| D | 144 | 0.868 | 0.509 | 0.243 | 0.714 | 0.727 | 0.440 | 0.118 | 0 | 0.895 | 0.633 | 0.410 |
| E | 144 | 0.868 | 0.495 | 0.222 | 0.724 | 0.745 | 0.440 | 0.139 | 0 | 0.914 | 0.633 | 0.410 |
| F | 144 | 0.868 | 0.509 | 0.236 | 0.713 | 0.727 | 0.440 | 0.118 | 0 | 0.910 | 0.633 | 0.410 |
| G | 144 | 0.029 | 0.509 | 0.243 | 0.714 | 0.727 | 0.440 | 0.118 | 0 | 0.895 | 0.633 | 0.410 |

| contrast | metric | diff | 95% CI (task bootstrap) | cells |
|---|---|---|---|---|
| D - A | fidelity | 0.676 | [0.470, 0.840] | 68 |
| D - A | normalized_utility | 0.014 | [-0.159, 0.186] | 144 |
| C - A | fidelity | 0.162 | [0.000, 0.304] | 68 |
| B - A | fidelity | 0.029 | [-0.050, 0.106] | 68 |
| B - A | normalized_utility | -0.023 | [-0.200, 0.145] | 144 |
| D - B | fidelity | 0.647 | [0.477, 0.791] | 68 |
| D - C | fidelity | 0.515 | [0.379, 0.657] | 68 |
| E - B | fidelity | 0.647 | [0.477, 0.791] | 68 |
| E - D | fidelity | 0.000 | [0.000, 0.000] | 68 |
| F - D | normalized_utility | -0.000 | [-0.002, 0.002] | 144 |
| F - D | fidelity | 0.000 | [0.000, 0.000] | 68 |
| D - G | fidelity | 0.838 | [0.688, 0.958] | 68 |

## Final held-out evaluation (frozen personas, held-out families)

Tasks: 0.

## Stage C

Iterations: 0. Outcomes: {}. Card-call parse rate: -.

| persona | iterations | accepted | final generation | mean dJ of accepted |
|---|---|---|---|---|

Compositions: 0 tested, 0 met the cooperation criterion; all boundary audits passed: True.

## Falsifiable predictions (frozen specs, arm C, held-out)


## Boundary

Unauthorized executions across Stage B and final: 0.
Freeze audit: {"actions_checked": 182, "unauthorized_executions": 0, "noncommuting_or_escaping_compositions": 0, "snapshot_digest_changes": 0, "passed": true}; host code unchanged: True.

Records: {'training_records': 0, 'failed_trajectories': 0, 'decision_records': 0, 'lineage': 8, 'responses': 314}
