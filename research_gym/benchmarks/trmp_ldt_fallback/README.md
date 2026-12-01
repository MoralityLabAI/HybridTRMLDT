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

See GYM_SPEC.md, RESEARCH_REPORT.md and AGENT_PROMPT.md. This is a standalone benchmark staged for integration with the existing LDT controller and GDK/Goose, not an installed GDK app. No native TRMP/BPDTrainer experiment or independently replayed large UNSAT proof. Complete solver calls are not preemptible; the CPU limit is soft. The full historical runners and raw receipts are in the accompanying local archive. Do not use historical exposed roots for confirmation.
