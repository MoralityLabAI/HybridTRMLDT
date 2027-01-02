# STAGECRAFT-FAST-ORACLE-01: Compiled C11 Scope-BT Exact Stagecraft Oracle Drop-In

## Summary

Integrates a portable, thread-safe **C11 `-O2` scope-ordered backtracking (`Scope-BT`)** exact Stagecraft oracle (`ctypes` in-process shared library with automatic pure-Python `Scope-BT` fallback) into `research_gym/stagecraft_trm_compact/` **without modifying the SHA-256 pinned `stagecraft_engine_pinned.py`**.

This follows the 6-arm algorithmic attribution study in `TranscendgramReals` PR #12 (`TGR-HVM-OMEGA-01`), which established that Stagecraft solving speedups come from **scope-ordered backtracking (`Scope-BT`) + native compilation** rather than interaction-net sharing, making a compiled C11 `Scope-BT` oracle the right production accelerator for Stagecraft RLVR verification and corpus generation.

- **Hardware / Cost / Isolation:** CPU-only (`0 MiB` discrete GPU VRAM, `\$0.00` API cost, `0` `sealed_confirm` reads via `SafeStagecraftKeyring`).
- **Pinned Engine Integrity:** `research_gym/stagecraft_trm_compact/stagecraft_engine_pinned.py` is completely untouched (LF-normalized SHA-256 `d3262a89921c00f0fbe67f4e6730df8687293ba0fac47236f2aaa6c7c098f68b`, exact match to `UPSTREAM_PINS["gptstoryworld_stagecraft"]`).
- **Exact Parity:** `48/48` isolated `enumerate_solutions` puzzles, `96/96` RLVR `"UNSAT"` verdicts, `32/32` strictly matched corpus/repair generation items, and `8/8` unit/thread-safety/cache-mutation tests pass with `0` discrepancies and `0` mutations of caller `public_puzzle` dictionaries.

---

## Architecture

| Component | Path | Role |
|---|---|---|
| C11 Exact Solver | `research_gym/stagecraft_trm_compact/stagecraft_scope_bt.c` | Stack-only (zero global mutable state) C11 shared library exporting `stagecraft_scope_bt_abi_version`, `stagecraft_scope_bt_build_dense`, and `stagecraft_scope_bt_solve_dense`. Folds unary constraints into domain bitmasks, orders domain-size-1 (locked/forced) gates first, greedily orders remaining gates by immediate constraint closure + degree + MRV, and evaluates constraints at their scope-closing depth. |
| Python Drop-In & Hooks | `research_gym/stagecraft_trm_compact/fast_oracle.py` | Content-hashed temp-dir compilation (`msvc-direct-cl`, `vcvars64`, `cc`/`clang`/`gcc`) with automatic pure-Python `Scope-BT` fallback; mutation-proof 2-hit admission bounded LRU dense-table cache (zero cyclic-GC snapshot allocations on 1-shot cold queries; full snapshot equality check on warm hits); non-invasive `patch_stagecraft_oracle()` / `install_fast_oracle()` / `uninstall_fast_oracle()` hooks on `StagecraftOracle.enumerate_solutions`. |
| Package Exports | `research_gym/stagecraft_trm_compact/__init__.py` | Exports `FastStagecraftOracle`, `patch_stagecraft_oracle`, `install_fast_oracle`, `uninstall_fast_oracle`, `is_fast_oracle_installed`, `fast_oracle_status`, `clear_dense_table_cache`, `dense_table_cache_stats` while keeping `UPSTREAM_PINS` untouched. |
| Parity & Stress Tests | `experiments/stagecraft_fast_oracle_01/test_fast_oracle.py` | 8 test groups covering upstream pin verification, 33-puzzle × 4-limit × 4-backend grid parity (`G ∈ {6, 8}`, `K ∈ {3, 4}`, `W ∈ {1..4}`, all 4 topologies), counterfactual repairs & synthetic edge cases, in-place mutation cache soundness, bit-for-bit corpus/repair generation parity, RLVR `verify` + `trajectory_env` integration, 8-thread concurrency, and artifact leak checks. |
| Benchmark Harness | `experiments/stagecraft_fast_oracle_01/bench_fast_oracle.py` | Reproducible 3-workload CPU-only benchmark writing and validating `experiments/stagecraft_fast_oracle_01/receipt.json`. |

### Usage

```python
from research_gym.stagecraft_trm_compact import patch_stagecraft_oracle
from research_gym.stagecraft_trm_compact import stagecraft_engine_pinned as sce

with patch_stagecraft_oracle():
    # Accelerates StagecraftOracle.enumerate_solutions, StagecraftOracle.verify(..., "UNSAT"),
    # generate_stagecraft_puzzle, generate_counterfactual_repair_task, and trajectory_env pipelines.
    pub, man = sce.generate_stagecraft_puzzle(kr, "train", 0, G=6, T=2, K=4, W=4, target_ambiguity="unique")
    ver = sce.StagecraftOracle.verify(pub, "UNSAT")
```

---

## Measured Results (`receipt.json`, Windows x64, Python 3.12.10, MSVC C11 `-O2`)

### Workload 1: Isolated `enumerate_solutions` Panel (48 Puzzles, 48/48 Exact Parity)

Includes 24 `G=6` base puzzles (`W=1..4 × K=3..4 × {unique, multi, unsat}`), 16 `G=6` counterfactual repairs (`W=1..4 × K=3..4 × {repair_ok, repair_unsat}`), and 8 `G=8, K=3` transfer puzzles (`W=2..4`).

| Slice | Count | Py GAC+MRV (ms) | Py Scope-BT (ms) | C11 Cold (ms) | C11 Warm (ms) | Cold vs Py GAC | Warm vs Py GAC | Warm vs Py Scope-BT |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **All 48 puzzles** | 48 | 1,239.956 | 45.238 | 8.450 | 2.183 | **146.7×** | **567.9×** | **20.7×** |
| `W=1` | 10 | 2.713 | 0.880 | 0.901 | 0.284 | 3.0× | 9.6× | 3.1× |
| `W=2` | 12 | 57.272 | 2.650 | 1.592 | 0.420 | 36.0× | 136.3× | 6.3× |
| `W=3` | 13 | 127.083 | 8.934 | 1.649 | 0.504 | 77.1× | 251.9× | 17.7× |
| `W=4` | 13 | 1,052.888 | 32.774 | 4.308 | 0.975 | **244.4×** | **1,080.1×** | **33.6×** |
| `G=6` base | 24 | 953.996 | 27.562 | 3.949 | 0.993 | 241.6× | 960.4× | 27.7× |
| `G=6` repair | 16 | 20.275 | 9.327 | 2.850 | 0.707 | 7.1× | 28.7× | 13.2× |
| `G=8, K=3` base | 8 | 265.685 | 8.348 | 1.651 | 0.483 | 160.9× | 549.6× | 17.3× |
| **Peak (`G=6, W=4, K=4`)** | 5 | 661.622 | 20.487 | 2.449 | 0.490 | **270.2×** | **1,351.1×** | **41.8×** |

### Workload 2: RLVR `"UNSAT"` Verification (96 Distinct Puzzles, 96/96 Exact Verdict Parity)

48 true-UNSAT certifications + 48 false-UNSAT traps across `W=1..4, K=3..4`:

| Mode | Wall Time (ms) | Throughput (queries/s) | Speedup vs Unpatched |
|---|---:|---:|---:|
| Unpatched `StagecraftOracle.verify` (`Py GAC+MRV`) | 2,851.566 | 33.7 | 1.0× |
| Patched C11 Cold (1-shot, empty cache) | 17.570 | 5,463.7 | **162.3×** |
| Patched C11 Warm (GRPO/RLVR multi-rollout reuse) | 13.174 | 7,286.8 | **216.4×** |

### Workload 3: End-to-End Corpus Generation & Verified Trajectory Pipeline (Amdahl's-Law Accounting)

| Pipeline | Unpatched (ms) | Patched C11 (ms) | End-to-End Speedup | Notes / Amdahl Bound |
|---|---:|---:|---:|---|
| **3A. Corpus + Repair Gen** (`40` items: `W=1..4 × K=3..4 × 5 modes`, `80` oracle calls) | 3,108.406 | 593.404 | **5.24×** | Oracle share drops from `80.87%` (`2,513.75 ms`) to `14.75%` (`87.54 ms`, **28.7×** oracle speedup); non-oracle Python work (`~506–595 ms` for prose generation, treewidth certification, and GAC diagnostics) caps total speedup at the **5.23×** Amdahl ceiling. |
| **3B. Verified Trajectory Pipeline** (`20` `K=3` items, `501` transitions) | 1,152.974 | 413.293 | **2.79×** | Puzzle generation accelerates **3.46×** (`948.21 ms → 274.39 ms`); `StagecraftSearchEnv` step-by-step GAC+MRV teacher trace (`204.77 ms → 138.91 ms` incl. terminal verify) is intentionally preserved verbatim because those traces are the neural training targets. |

---

## Design Notes & Honest Caveats

1. **2-Hit Admission Cache vs Cyclic GC:** Naive per-constraint list-snapshot caching on first sight initially slowed 1-shot cold RLVR runs by triggering Python cyclic-GC scans over thousands of cached inner lists (`148 ms` cold). Adding a lightweight 2-hit admission filter (`_SEEN_ONCE` storing only `id(tups)` integers on first sight) eliminated cold snapshot overhead completely (`17.57 ms` cold, **162.3×**) while retaining full mutation-proof snapshot equality checks (`tups == snap`) on warm hits (`13.17 ms`, **216.4×**).
2. **Solution Ordering on `multi` Base Puzzles:** Both `Py GAC+MRV` and `C11 Scope-BT` return the exact same solution set whenever `len(solutions) < limit` (always true for `unique`, `multi` (`2..8 < 16`), and `unsat`), while `FastStagecraftOracle` sorts returned solutions lexicographically. All `unique`, `multi`, and `unsat` puzzles produce bit-for-bit identical constraints, counts, and `best_verified_quality`; for `generate_counterfactual_repair_task`, passing an identical `(public_puzzle, private_manifest)` pair produces bit-for-bit identical repair tasks (note that if a `multi` puzzle's `solutions[0]` differs between MRV order and lexicographic order, a repair constructed directly from `solutions[0]` locks a different valid base solution while satisfying all structural and exactness invariants).
3. **Fallback & Scope Limits:** The C11 fast path covers `G <= 32`, `K <= 8`, `n_constraints <= 256`, `arity <= 10`, `K^arity <= 65,536`, and in-range `locked_gates`. Puzzles outside these bounds or environments without a C11 compiler fall back transparently to exact pure-Python `Scope-BT`.

---

## Reproduction

```bash
python -B -m unittest -v experiments/stagecraft_fast_oracle_01/test_fast_oracle.py
python -B -m unittest -v experiments/stagecraft_trm_compact_01/test_stagecraft_trm_compact_01.py
python -B experiments/stagecraft_fast_oracle_01/bench_fast_oracle.py --write
python -B experiments/stagecraft_fast_oracle_01/bench_fast_oracle.py --check
```
