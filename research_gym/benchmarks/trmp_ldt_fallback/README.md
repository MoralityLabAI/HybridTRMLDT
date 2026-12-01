# TRMP-LDT-FALLBACK-GYM-01

Independent CPU-only certificate-aware stochastic-search / native SAT fallback gym, following the exploratory results in [BPD PR #219](https://github.com/MoralityLabAI/BPD/pull/219). The native source, ctypes binding, Episode runner, tests and frozen policy are byte-identical to the tested local source archive.

From this directory on Linux, with Python, NumPy, g++ and a compatible libz3.so.4:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
g++ -O3 -std=c++17 -shared -fPIC native.cpp -l:libz3.so.4 -o native.so
python -m unittest -v test_gym
python gym.py --out gym_receipts.jsonl
```

Tested Python 3.13.5, libz3 4.13.3.0. Clean extraction/rebuild, six passing contract tests and 36 completed policy episodes on nine formulas. Native API declarations require ABI verification on other platforms. The smoke is exploratory and small, not an independent performance claim.

See GYM_SPEC.md, RESEARCH_REPORT.md, RESULTS_GYM01.md and AGENT_PROMPT.md.

## Stage B–E Extensions (LDT Membrane, DRAT Proofs, EvalMath, GDK/DataGoblin)

All original Stage A files (`native.cpp`, `native_api.py`, `gym.py`, `test_gym.py`, `frozen_policy.json`) are preserved untouched. Extended modules add:

- `native_ext.cpp`: general k-CNF incremental WalkSAT + standalone independent C++17 DRAT (RUP + RAT) UNSAT proof verifier.
- `families.py`: 5 canonical-hashed constraint families (`random_3sat`, `planted_3sat`, `circuit_equiv`, `exact_cover`, `graph_coloring`) with unseen structures and strict seed custody (`610000..610063` and `ARG-03-N` blocked).
- `solver_backends.py` & `ldt_env.py`: `BeastSnapshot` + `certify_and_apply_verified` LDT host membrane, proof-producing CaDiCaL195/Glucose42 + independent DRAT replay, Z3 persistent backend, and hard-timeout/RLIMIT_AS isolated subprocess backend.
- `controller.py`, `evalmath_protocol.py`, `run_campaign.py`: dev-only counterfactual VOI metareasoner, independently tuned static/progress/portfolio/random/sham controls, and EvalMath mechanistic-power preflight + prospective confirmation (`RESULTS_GYM01.md`: honest `REDESIGN_OR_PILOT_ONLY` verdict preserved).
- `gdk_recipe.py` / `gdk_recipe.json`, `datagoblin_export.py`, `bpd_trmp_adapter.py`, `test_extended_gym.py`: Goose/GDK MCP stdio (`2025-06-18`) recipe, split-custody DataGoblin exporter (strictly separating verified SAT/DRAT candidates from trusted-UNSAT and `UNKNOWN` routing records), and matched-norm BPD/TRMP intervention controls.

```sh
g++ -O3 -std=c++17 -shared -fPIC native_ext.cpp -o native_ext.so
python -m unittest -v test_gym test_extended_gym
python gdk_recipe.py smoke --root-index 0
```

This repository module exposes a tested GDK/Goose-callable MCP recipe rather than modifying a globally installed Goose desktop app, and executes a recurrent TRM-style adapter with matched controls without attributing external BPDTrainer checkpoints (`native_bpd_trainer_checkpoint_executed=false`). Reserved seeds `610000..610063` and `ARG-03-N` remain untouched.
