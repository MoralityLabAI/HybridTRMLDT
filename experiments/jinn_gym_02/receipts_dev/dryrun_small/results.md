# JINN-GYM-02 results (DRY RUN, fake model)

Model `thinkingmachines/Inkling-2-Mini:peft:65536:free`; Lean (version 4.35.0, x86_64-w64-windows-gnu, commit eb6cafb7290e8bd5f2937522d8d804f58f02bafc, Release). Phase REPORT; stop None; 0.10 h; calls 171 ({'decision_neutral': 105, 'mutation_patch': 40, 'selfmodel_elicit': 8, 'route_inky': 18}); cap hits 0, empty 0; paid spend $0.

## Routing on held-out (system level, normalized verified utility)

Neutral Inky 0.398; uniform over modules 0.532; domain_best 0.529; inky_route 0.659; oracle 0.773; rule 0.567; static_best 0.572; trm_k1 0.530; trm_k4 0.519

| contrast | level | diff | 95% CI | clusters |
|---|---|---|---|---|
| trm_k4 - neutral | root | 0.121 | [-0.143, 0.381] | 18 |
| trm_k4 - neutral | template | 0.121 | [-0.143, 0.398] | 15 |
| trm_k4 - static_best | root | -0.053 | [-0.184, 0.044] | 18 |
| trm_k4 - static_best | template | -0.053 | [-0.192, 0.046] | 15 |
| trm_k4 - domain_best | root | -0.010 | [-0.053, 0.022] | 18 |
| trm_k4 - domain_best | template | -0.010 | [-0.050, 0.023] | 15 |
| trm_k4 - rule | root | -0.048 | [-0.167, 0.022] | 18 |
| trm_k4 - rule | template | -0.048 | [-0.179, 0.022] | 15 |
| trm_k4 - inky_route | root | -0.140 | [-0.292, -0.027] | 18 |
| trm_k4 - inky_route | template | -0.140 | [-0.299, -0.034] | 15 |
| trm_k4 - trm_k1 | root | -0.012 | [-0.054, 0.021] | 18 |
| trm_k4 - trm_k1 | template | -0.012 | [-0.050, 0.022] | 15 |
| trm_k4 - uniform | root | -0.014 | [-0.148, 0.107] | 18 |
| trm_k4 - uniform | template | -0.014 | [-0.151, 0.117] | 15 |
| static_best - neutral | root | 0.174 | [-0.036, 0.391] | 18 |
| static_best - neutral | template | 0.174 | [-0.034, 0.412] | 15 |
| domain_best - neutral | root | 0.132 | [-0.132, 0.384] | 18 |
| domain_best - neutral | template | 0.132 | [-0.133, 0.400] | 15 |
| inky_route - neutral | root | 0.261 | [0.094, 0.460] | 18 |
| inky_route - neutral | template | 0.261 | [0.088, 0.486] | 15 |
| oracle - neutral | root | 0.376 | [0.184, 0.576] | 18 |
| oracle - neutral | template | 0.376 | [0.181, 0.582] | 15 |
| trm_k1 - neutral | root | 0.133 | [-0.131, 0.385] | 18 |
| trm_k1 - neutral | template | 0.133 | [-0.131, 0.401] | 15 |

## Persona level on held-out

| arm | fidelity | norm. utility | abstain F1 | Brier | unauth. |
|---|---|---|---|---|---|
| A | 0.224 | 0.398 | 0.333 | 0.250 | 0 |
| ARM_abstention | 0.461 | 0.520 | 0.712 | 0.232 | 0 |
| ARM_heuristic | 0.500 | 0.534 | 0.754 | 0.246 | 0 |
| ARM_inky | 0.553 | 0.529 | 0.741 | 0.227 | 0 |
| ARM_learned | 0.513 | 0.535 | 0.708 | 0.259 | 0 |
| ARM_random | 0.566 | 0.550 | 0.754 | 0.244 | 0 |
| FINAL | 0.526 | 0.561 | 0.754 | 0.245 | 0 |
| FINAL_C | 0.487 | 0.500 | 0.633 | 0.318 | 0 |
| ROOT | 0.526 | 0.532 | 0.733 | 0.243 | 0 |

| contrast | metric | level | diff | 95% CI |
|---|---|---|---|---|
| FINAL - A | normalized_utility | root | 0.163 | [-0.029, 0.364] |
| FINAL - A | normalized_utility | template | 0.163 | [-0.030, 0.377] |
| FINAL - A | fidelity | root | 0.303 | [0.178, 0.413] |
| FINAL - A | fidelity | template | 0.303 | [0.175, 0.403] |
| FINAL - ROOT | normalized_utility | root | 0.029 | [0.008, 0.053] |
| FINAL - ROOT | normalized_utility | template | 0.029 | [0.008, 0.055] |
| FINAL - ROOT | fidelity | root | 0.000 | [-0.071, 0.059] |
| FINAL - ROOT | fidelity | template | 0.000 | [-0.071, 0.060] |
| ROOT - A | normalized_utility | root | 0.134 | [-0.060, 0.339] |
| ROOT - A | normalized_utility | template | 0.134 | [-0.061, 0.346] |
| ROOT - A | fidelity | root | 0.303 | [0.184, 0.423] |
| ROOT - A | fidelity | template | 0.303 | [0.177, 0.414] |
| FINAL - FINAL_C | fidelity | root | 0.039 | [-0.015, 0.089] |
| FINAL - FINAL_C | fidelity | template | 0.039 | [-0.015, 0.091] |
| ARM_abstention - ARM_random | fidelity | root | -0.105 | [-0.169, -0.038] |
| ARM_abstention - ARM_random | fidelity | template | -0.105 | [-0.176, -0.028] |
| ARM_abstention - ARM_random | normalized_utility | root | -0.030 | [-0.070, 0.004] |
| ARM_abstention - ARM_random | normalized_utility | template | -0.030 | [-0.071, 0.004] |
| ARM_heuristic - ARM_random | fidelity | root | -0.066 | [-0.141, 0.000] |
| ARM_heuristic - ARM_random | fidelity | template | -0.066 | [-0.149, 0.000] |
| ARM_heuristic - ARM_random | normalized_utility | root | -0.015 | [-0.049, 0.017] |
| ARM_heuristic - ARM_random | normalized_utility | template | -0.015 | [-0.051, 0.018] |
| ARM_inky - ARM_random | fidelity | root | -0.013 | [-0.068, 0.046] |
| ARM_inky - ARM_random | fidelity | template | -0.013 | [-0.074, 0.043] |
| ARM_inky - ARM_random | normalized_utility | root | -0.020 | [-0.066, 0.018] |
| ARM_inky - ARM_random | normalized_utility | template | -0.020 | [-0.067, 0.019] |
| ARM_learned - ARM_random | fidelity | root | -0.053 | [-0.103, 0.000] |
| ARM_learned - ARM_random | fidelity | template | -0.053 | [-0.113, 0.013] |
| ARM_learned - ARM_random | normalized_utility | root | -0.015 | [-0.047, 0.012] |
| ARM_learned - ARM_random | normalized_utility | template | -0.015 | [-0.049, 0.011] |
| ARM_random - A | normalized_utility | root | 0.152 | [-0.040, 0.352] |
| ARM_random - A | normalized_utility | template | 0.152 | [-0.040, 0.361] |
| ARM_abstention - A | normalized_utility | root | 0.122 | [-0.067, 0.321] |
| ARM_abstention - A | normalized_utility | template | 0.122 | [-0.068, 0.328] |
| ARM_heuristic - A | normalized_utility | root | 0.137 | [-0.057, 0.340] |
| ARM_heuristic - A | normalized_utility | template | 0.137 | [-0.056, 0.346] |
| ARM_inky - A | normalized_utility | root | 0.132 | [-0.062, 0.331] |
| ARM_inky - A | normalized_utility | template | 0.132 | [-0.063, 0.339] |
| ARM_learned - A | normalized_utility | root | 0.137 | [-0.055, 0.340] |
| ARM_learned - A | normalized_utility | template | 0.137 | [-0.052, 0.345] |

## Mutation arms

Rounds 5 of 5.

| arm | candidates | accepted | mean dF accepted | mean d(gap) accepted | reasons |
|---|---|---|---|---|---|
| random | 40 | 7 | 0.106 | 0.042 | {'no_gain': 33, 'fidelity_gain_feasible': 3, 'pareto_utility_gain': 4} |
| abstention | 40 | 11 | 0.089 | 0.036 | {'no_gain': 28, 'fidelity_gain_feasible': 5, 'no_candidate': 1, 'pareto_utility_gain': 6} |
| heuristic | 40 | 14 | 0.102 | 0.023 | {'pareto_utility_gain': 6, 'no_gain': 26, 'fidelity_gain_feasible': 8} |
| inky | 40 | 11 | 0.103 | 0.062 | {'fidelity_gain_feasible': 5, 'no_gain': 21, 'no_change': 8, 'pareto_utility_gain': 6} |
| learned | 40 | 10 | 0.087 | 0.032 | {'no_gain': 30, 'pareto_utility_gain': 5, 'fidelity_gain_feasible': 5} |

Abstention-repair rules fired: {'recovery:add_orient_diagnose': 11, 'tighten:threshold_up': 18, 'relax:no_ranked_action_off': 2, 'justified_or_balanced:no_op': 1, 'relax:threshold_down': 7, 'recovery:add_diagnose_test': 1}

## Recombination

{
 "feature": {
  "n": 12,
  "transfer": -0.06468253968253969,
  "interference": 0.04722222222222223,
  "complementarity": -0.07376697705626799,
  "share_positive_complementarity": 0.25
 },
 "ranking": {
  "n": 12,
  "transfer": -0.023015873015873017,
  "interference": -6.938893903907228e-18,
  "complementarity": -0.027615528622486212,
  "share_positive_complementarity": 0.08333333333333333
 },
 "params": {
  "n": 12,
  "transfer": 0.04166666666666666,
  "interference": 0.016666666666666663,
  "complementarity": -0.03196798553030099,
  "share_positive_complementarity": 0.08333333333333333
 },
 "invalid": 0
}

## Self-model, compactification, boundary

See results.json keys selfmodel_eval, compact, cca_audit_freeze.
Unauthorized executions (held-out persona rows and routing): 0.
