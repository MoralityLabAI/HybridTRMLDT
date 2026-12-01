# Gym contract

Objective: learn the allocation of inference computation between inexpensive heuristic search and complete symbolic fallback. Compete against the frozen 14C static hybrid and optimized native exact backend.

Public observations: formula dimensions, optional clauses, remaining shared flip and candidate allowances, current and best unsatisfied counts, last improvement, stall and charged CPU. No planted assignment, oracle status, future runtime or future trace. The host owns action validity and verification.

| Action | Parameters | Transition |
|---|---|---|
| start | noise .15/.35/.55 | Initialize a deterministic candidate |
| advance | candidate ID, positive flips | Spend shared flip budget, early SAT certificate check |
| fallback | phase none/best/shuffled | Single terminal complete solver call, optional phase preference |
| abstain | none | UNKNOWN |

Defaults: 8192 total actual flips, four candidates. Terminal episodes reject further actions. Invalid budget actions reject. SAT requires independent original-clause verification; UNSAT is distinctly labelled trusted_solver_verdict and excluded from proof export. UNKNOWN remains explicit. A phase preference is never asserted as a constraint. Native fallback can exceed the soft CPU admission limit. Resource cleanup via close/context manager.

Reward is completion minus .01 per charged CPU millisecond by default, configurable. Evaluate completion and correctness, SAT/UNSAT-stratified CPU, p50/p95/p99, actual flips, fallback use, timeouts, abstention and paired root effects separately. Include observation serialization, orchestration and backend setup amortized over actual pool lifetime in deployment costs. Never use a scalar reward alone as evidence of progress.

The frozen policy selects exact backend and static prepass cap/noise by size/density from prior development. CLI runs direct, static and matched hint/shuffled-hint controls. All existing roots exposed; reserve fresh independent generator roots and families prospectively. Keep seeds 610000..610063 and ARG-03-N seal untouched. Seed guard is not cryptographic custody.

Extensions: hard subprocess time/RSS limits and UNKNOWN; proof-producing SAT backend with independent DRAT/LRAT verification; structured circuit, exact-cover and coloring encodings; persistent vs isolated solver timing; lightweight continuation-value controller, tuned static/portfolio/progress/random controls; EvalMath preregistered minimum meaningful effect, power and calibrated sham floor. No native BPD/TRMP attribution or automatic training export. See AGENT_PROMPT.md.
