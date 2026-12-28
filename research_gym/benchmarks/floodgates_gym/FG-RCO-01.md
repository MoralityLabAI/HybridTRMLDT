# FG-RCO-01 — Certified Curriculum Selection for Self-Speculative Decoding

## Pins and scope

- HybridTRMLDT base: `6a50a934857bab41257acaf5741c09b97fc5f4d2` (gym/gsf10-floodgates-20261128).
- [FATE-ANNEAL-01 reference implementation](https://github.com/MoralityLabAI/Compactification-Theory/blob/e8229914989c1b22513997d552f4479222c6bf72/experiments/fate-anneal-01/src/rco_selector.py), commit `e8229914989c1b22513997d552f4479222c6bf72`.
- [Helcig & Alistarh, RCO](https://arxiv.org/abs/2605.00649), upstream revision reported by FATE: `9a1e09c07d468109cbe60a1b87d5036034a79d10`.
- TGR-OMEGA-01 is reported local on codex/tgr-omega-01. Its full receipt and commit were not accessible here; this integration does not treat reported results as independent qualification.

A fixed-cost RCO specialization selects a frozen list of world-index/cut batches before adapter training. Each example contributes exactly four supervised target tokens. No separate replay lane exists in the original gym: zero replay is explicit for every arm. The incumbent with-replacement codepath is unchanged. The new uniform comparator samples without replacement to have the same feasible batch set as RCO. Train-only class labels are period=1 or period=2 from the existing synthetic generator. These two classes do not establish compositional generalization.

Expected coverage is a weighted sum of `1 - product(1-p_i)` over class members. Repeated exposure is penalized using historical schedule counts; optimization is in logit space with tangent projection and bisection retraction onto exact expected cardinality. Independent stable top-k rounding gives exact **discrete cardinality**, not global coverage optimality. TGR may supply exact rational finite class masses, but this code does not certify the source grammar or compute universal Omega. Preserve uniform and primitive-only control; do not conflate the reported synthetic TGR primitive effect with a demonstrated Omega effect.

## Check now

```sh
cd research_gym/benchmarks/floodgates_gym
python -m unittest -v test_curriculum
python -m py_compile curriculum.py gym.py fg_rco.py
```

Seven CPU tests passed, including exact budgets, deterministic scheduling, held-out pool rejection, rehashed false metrics, invalid class masses and retraction. On 96 synthetic roots (48 per period), seed 137, 180 batches of 16, both schedules spent exactly 11,520 supervised tokens; uniform covered 829 distinct root/cut pairs; RCO primitive covered 864, with max expected-cardinality drift 7.11e-15. This is schedule coverage only, not a measured model advantage.

## Next local step

On a CPU with PyTorch available:

```sh
python gym.py --selftest
python fg_rco.py --smoke --out /tmp/fg-rco-smoke
```

This trains the **same** synthetic target and deep rank-4 draft with identical initialization and matched budgets. The exact verifier/cache rollback path remains unchanged. Charge the teacher stream and cache build and report acceptance / emitted-per-verification, total block-token visits, task accuracy and wall time. Use the original root-disjoint cal/dev/shift partitions; only CAL selects speculative block length. No GPU or paid compute. This smoke was not executed in the current environment (PyTorch unavailable).

After the TGR agent publishes a verified grammar-to-class receipt, export a JSON mapping from the exact gym class names to rational subprobability masses, e.g. `{"period:1":"1/4","period:2":"1/8"}` (format example, **not** qualified masses). Pass `--class-masses FILE` to enable weighted RCO as a third arm. The gym verifies the supplied rational mass contract, not the upstream proof. Freeze the TGR receipt/hash first. Only a meaningful comparison on independently compositional, benign held-out tasks and the actual downstream adapter workload should qualify the technique.
