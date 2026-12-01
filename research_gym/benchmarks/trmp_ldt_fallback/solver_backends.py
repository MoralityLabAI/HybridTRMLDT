"""Solver backends, independent SAT/DRAT verification, and hard subprocess limits.

Strict epistemic labeling:
  - SAT: independently checked against original clauses -> 'independent_sat_certificate'
  - UNSAT with DRAT proof replayed & accepted by independent C++ drat_verify -> 'verified_unsat_drat_proof'
  - UNSAT without independently replayed proof (e.g. Z3) -> 'trusted_solver_verdict'
  - Hard timeout / memory cap / abstention / verification failure -> 'UNKNOWN'
"""
from __future__ import annotations

import ctypes as C
import hashlib
import multiprocessing as mp
import os
import resource
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from families import pack_csr

HERE = Path(__file__).resolve().parent
EXT_SO = HERE / "native_ext.so"

_ext_lib = None


def get_ext_lib() -> C.CDLL:
    global _ext_lib
    if _ext_lib is None:
        if not EXT_SO.exists():
            raise FileNotFoundError(
                f"Missing {EXT_SO}. Build with: g++ -O3 -std=c++17 -shared -fPIC native_ext.cpp -o native_ext.so"
            )
        lib = C.CDLL(str(EXT_SO))
        P = C.c_void_p
        I = C.c_int
        specs = [
            ("ksearch_new", [I, I, P, P, C.c_uint64, C.c_double], P),
            ("ksearch_free", [P], None),
            ("ksearch_advance", [P, I, P], None),
            ("ksearch_check", [P], I),
            ("ksearch_answer", [P, P], None),
            ("drat_verify", [I, I, P, P, C.c_char_p, P], I),
        ]
        for name, args, ret in specs:
            fn = getattr(lib, name)
            fn.argtypes = args
            fn.restype = ret
        _ext_lib = lib
    return _ext_lib


def verify_cnf_sat(clauses: Sequence[Sequence[int]], assignment: Sequence[int], n: int) -> bool:
    """Independent SAT witness verifier against original clauses (any clause width >= 1)."""
    if len(assignment) != n:
        return False
    if not all(x in (0, 1) for x in assignment):
        return False
    for cl in clauses:
        if not any(bool(assignment[abs(int(l)) - 1]) == (int(l) > 0) for l in cl):
            return False
    return True


def verify_drat_proof(
    n: int,
    clauses: Sequence[Sequence[int]],
    proof_lines: Sequence[str],
) -> Tuple[bool, Dict[str, Any]]:
    """Independently replay a DRAT UNSAT proof in C++ against the original CNF."""
    t0 = time.process_time_ns()
    lib = get_ext_lib()
    offsets, lits = pack_csr(clauses)
    proof_text = "\n".join(proof_lines) + "\n"
    proof_bytes = proof_text.encode("ascii")
    stats = np.zeros(4, dtype=np.int32)
    rc = lib.drat_verify(
        int(n),
        len(clauses),
        offsets.ctypes.data,
        lits.ctypes.data,
        proof_bytes,
        stats.ctypes.data,
    )
    verify_cpu_ns = time.process_time_ns() - t0
    proof_sha256 = hashlib.sha256(proof_bytes).hexdigest()
    meta = {
        "drat_rc": int(rc),
        "proof_lines": len(proof_lines),
        "proof_bytes": len(proof_bytes),
        "proof_sha256": proof_sha256,
        "additions_checked": int(stats[0]),
        "rup_steps": int(stats[1]),
        "rat_steps": int(stats[2]),
        "deletions_applied": int(stats[3]),
        "verify_cpu_ns": int(verify_cpu_ns),
    }
    return (rc == 1), meta


class KSearchCandidate:
    """General k-CNF incremental WalkSAT candidate backed by native_ext.so."""

    def __init__(self, n: int, offsets: np.ndarray, lits: np.ndarray, seed: int, noise: float):
        lib = get_ext_lib()
        self.lib = lib
        self.n = int(n)
        self.m = int(len(offsets) - 1)
        self.noise = float(noise)
        self.seed = int(seed)
        self._offsets = offsets
        self._lits = lits
        self.ptr = lib.ksearch_new(
            self.n,
            self.m,
            offsets.ctypes.data,
            lits.ctypes.data,
            int(seed),
            float(noise),
        )
        self.stats = np.zeros(5, dtype=np.int32)
        self.advance(0)

    def advance(self, k: int) -> None:
        self.lib.ksearch_advance(self.ptr, int(k), self.stats.ctypes.data)

    def check_invariant(self) -> bool:
        return bool(self.lib.ksearch_check(self.ptr) == 1)

    def best(self) -> np.ndarray:
        a = np.empty(self.n, dtype=np.int8)
        self.lib.ksearch_answer(self.ptr, a.ctypes.data)
        return a

    def close(self) -> None:
        if self.ptr:
            self.lib.ksearch_free(self.ptr)
            self.ptr = None


@dataclass
class ExactSolveResult:
    status: str  # 'SAT', 'UNSAT', 'UNKNOWN'
    assignment: Optional[List[int]]
    evidence: str
    solver_cpu_ns: int
    verify_cpu_ns: int
    wall_ns: int
    backend_name: str
    proof_meta: Dict[str, Any] = field(default_factory=dict)
    drat_proof_lines: Optional[List[str]] = None

    @property
    def proof_export_eligible(self) -> bool:
        return self.evidence in ("independent_sat_certificate", "verified_unsat_drat_proof")


# ---------------- In-Process Persistent Backends ----------------

class ProofProducingExactBackend:
    """Proof-producing CDCL SAT backend (PySAT cadical195 / glucose42) + independent C++ DRAT verifier."""

    def __init__(self, solver_name: str = "cadical195", verify_proofs: bool = True, retain_proof_lines: bool = False):
        t0 = time.process_time_ns()
        self.solver_name = solver_name
        self.mode = f"pysat_{solver_name}_drat"
        self.verify_proofs = verify_proofs
        self.retain_proof_lines = retain_proof_lines
        # Import lazily so module loads cleanly even if pysat checked separately
        from pysat.solvers import Solver

        self._Solver = Solver
        self.setup_cpu_ns = time.process_time_ns() - t0

    def solve(
        self,
        n: int,
        clauses: Sequence[Sequence[int]],
        hint: Optional[np.ndarray] = None,
    ) -> ExactSolveResult:
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        with self._Solver(name=self.solver_name, with_proof=True) as s:
            for cl in clauses:
                s.add_clause([int(x) for x in cl])
            if hint is not None and hasattr(s, "set_phases"):
                phases = [i + 1 if int(hint[i]) else -(i + 1) for i in range(n)]
                try:
                    s.set_phases(phases)
                except Exception:
                    pass
            sat = s.solve()
            if sat:
                model = s.get_model() or []
                solver_cpu_ns = time.process_time_ns() - c0
                v0 = time.process_time_ns()
                assign = [0] * n
                for lit in model:
                    v = abs(int(lit))
                    if 1 <= v <= n:
                        assign[v - 1] = 1 if lit > 0 else 0
                ok = verify_cnf_sat(clauses, assign, n)
                verify_cpu_ns = time.process_time_ns() - v0
                wall_ns = time.perf_counter_ns() - w0
                if not ok:
                    return ExactSolveResult(
                        status="UNKNOWN",
                        assignment=None,
                        evidence="invalid_solver_sat_witness",
                        solver_cpu_ns=solver_cpu_ns,
                        verify_cpu_ns=verify_cpu_ns,
                        wall_ns=wall_ns,
                        backend_name=self.mode,
                    )
                return ExactSolveResult(
                    status="SAT",
                    assignment=assign,
                    evidence="independent_sat_certificate",
                    solver_cpu_ns=solver_cpu_ns,
                    verify_cpu_ns=verify_cpu_ns,
                    wall_ns=wall_ns,
                    backend_name=self.mode,
                )
            proof = s.get_proof() or []
            solver_cpu_ns = time.process_time_ns() - c0
            if not self.verify_proofs:
                wall_ns = time.perf_counter_ns() - w0
                return ExactSolveResult(
                    status="UNSAT",
                    assignment=None,
                    evidence="trusted_solver_verdict",
                    solver_cpu_ns=solver_cpu_ns,
                    verify_cpu_ns=0,
                    wall_ns=wall_ns,
                    backend_name=self.mode,
                )
            ok, meta = verify_drat_proof(n, clauses, proof)
            wall_ns = time.perf_counter_ns() - w0
            if not ok:
                return ExactSolveResult(
                    status="UNKNOWN",
                    assignment=None,
                    evidence="drat_verification_failed",
                    solver_cpu_ns=solver_cpu_ns,
                    verify_cpu_ns=meta["verify_cpu_ns"],
                    wall_ns=wall_ns,
                    backend_name=self.mode,
                    proof_meta=meta,
                )
            return ExactSolveResult(
                status="UNSAT",
                assignment=None,
                evidence="verified_unsat_drat_proof",
                solver_cpu_ns=solver_cpu_ns,
                verify_cpu_ns=meta["verify_cpu_ns"],
                wall_ns=wall_ns,
                backend_name=self.mode,
                proof_meta=meta,
                drat_proof_lines=list(proof) if self.retain_proof_lines else None,
            )

    def close(self) -> None:
        pass

    def __enter__(self) -> "ProofProducingExactBackend":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


class Z3NativeExactBackend:
    """Wraps native.so Z3 persistent solver for 3-CNF and z3-solver Python C-API for general k-CNF.
    UNSAT is ALWAYS labeled 'trusted_solver_verdict' (never proof-export-eligible).
    """

    def __init__(self, mode: str = "qffd_reset"):
        t0 = time.process_time_ns()
        self.mode = mode
        import native_api as f
        from gym import NativeBackend as OrigZ3Backend

        self._orig = OrigZ3Backend(mode)
        self._z3_ctx = None
        self._z3_solver = None
        self._z3_vars: List[Any] = []
        self.setup_cpu_ns = time.process_time_ns() - t0

    def _ensure_general_z3(self, n: int) -> None:
        import z3

        if self._z3_ctx is None:
            self._z3_ctx = z3.Context()
            if self.mode == "qffd_reset":
                self._z3_solver = z3.SolverFor("QF_FD", ctx=self._z3_ctx)
            elif self.mode == "simple_reset":
                self._z3_solver = z3.SimpleSolver(ctx=self._z3_ctx)
            elif self.mode == "sat_reset":
                self._z3_solver = z3.Tactic("sat", ctx=self._z3_ctx).solver()
            else:
                self._z3_solver = z3.Solver(ctx=self._z3_ctx)
        while len(self._z3_vars) < n:
            self._z3_vars.append(z3.Bool(f"x{len(self._z3_vars)}", ctx=self._z3_ctx))

    def solve(
        self,
        n: int,
        clauses: Sequence[Sequence[int]],
        hint: Optional[np.ndarray] = None,
    ) -> ExactSolveResult:
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        # Fast path: pure 3-CNF uses native.so directly
        is_3cnf = len(clauses) > 0 and all(len(cl) == 3 for cl in clauses)
        if is_3cnf:
            arr = np.ascontiguousarray(clauses, dtype=np.int32)
            st, assign, ev = self._orig.solve(n, arr, hint)
            total_cpu = time.process_time_ns() - c0
            wall_ns = time.perf_counter_ns() - w0
            return ExactSolveResult(
                status=st,
                assignment=assign,
                evidence=ev,
                solver_cpu_ns=total_cpu,
                verify_cpu_ns=0,
                wall_ns=wall_ns,
                backend_name=f"z3_{self.mode}",
            )
        # General k-CNF via persistent z3 context
        import z3

        self._ensure_general_z3(n)
        self._z3_solver.reset()
        vs = self._z3_vars
        for cl in clauses:
            lits = [vs[l - 1] if l > 0 else z3.Not(vs[-l - 1], ctx=self._z3_ctx) for l in cl]
            self._z3_solver.add(lits[0] if len(lits) == 1 else z3.Or(*lits))
        res = self._z3_solver.check()
        solver_cpu_ns = time.process_time_ns() - c0
        if res == z3.sat:
            v0 = time.process_time_ns()
            m = self._z3_solver.model()
            assign = [1 if z3.is_true(m.eval(vs[i], model_completion=True)) else 0 for i in range(n)]
            ok = verify_cnf_sat(clauses, assign, n)
            verify_cpu_ns = time.process_time_ns() - v0
            wall_ns = time.perf_counter_ns() - w0
            if not ok:
                return ExactSolveResult("UNKNOWN", None, "invalid_solver_sat_witness", solver_cpu_ns, verify_cpu_ns, wall_ns, f"z3_{self.mode}")
            return ExactSolveResult("SAT", assign, "independent_sat_certificate", solver_cpu_ns, verify_cpu_ns, wall_ns, f"z3_{self.mode}")
        if res == z3.unsat:
            wall_ns = time.perf_counter_ns() - w0
            return ExactSolveResult("UNSAT", None, "trusted_solver_verdict", solver_cpu_ns, 0, wall_ns, f"z3_{self.mode}")
        wall_ns = time.perf_counter_ns() - w0
        return ExactSolveResult("UNKNOWN", None, "solver_unknown", solver_cpu_ns, 0, wall_ns, f"z3_{self.mode}")

    def close(self) -> None:
        self._orig.close()

    def __enter__(self) -> "Z3NativeExactBackend":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


# ---------------- Hard Subprocess Deadline & Memory-Capped Backend ----------------

def _subprocess_worker(
    conn: Any,
    backend_kind: str,
    n: int,
    clauses: List[Tuple[int, ...]],
    hint_list: Optional[List[int]],
    max_rss_mb: int,
    cpu_limit_s: float,
    verify_proofs: bool,
    retain_proof_lines: bool,
) -> None:
    """Child process entrypoint enforcing POSIX RLIMIT_AS and RLIMIT_CPU."""
    try:
        if max_rss_mb > 0 and hasattr(resource, "RLIMIT_AS"):
            limit_bytes = int(max_rss_mb) * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except Exception:
                pass
        if cpu_limit_s > 0 and hasattr(resource, "RLIMIT_CPU"):
            lim_s = max(1, int(np.ceil(cpu_limit_s)))
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (lim_s, lim_s + 1))
            except Exception:
                pass

        hint_arr = None if hint_list is None else np.array(hint_list, dtype=np.int8)
        if backend_kind.startswith("pysat:"):
            sname = backend_kind.split(":", 1)[1]
            with ProofProducingExactBackend(sname, verify_proofs=verify_proofs, retain_proof_lines=retain_proof_lines) as b:
                r = b.solve(n, clauses, hint_arr)
        elif backend_kind.startswith("z3:"):
            zmode = backend_kind.split(":", 1)[1]
            with Z3NativeExactBackend(zmode) as b:
                r = b.solve(n, clauses, hint_arr)
        else:
            raise ValueError(f"Unknown backend_kind: {backend_kind}")

        usage = resource.getrusage(resource.RUSAGE_SELF)
        child_cpu_ns = int((usage.ru_utime + usage.ru_stime) * 1e9)
        child_rss_kib = int(usage.ru_maxrss)
        conn.send(
            {
                "ok": True,
                "status": r.status,
                "assignment": r.assignment,
                "evidence": r.evidence,
                "solver_cpu_ns": r.solver_cpu_ns,
                "verify_cpu_ns": r.verify_cpu_ns,
                "child_total_cpu_ns": child_cpu_ns,
                "child_max_rss_kib": child_rss_kib,
                "proof_meta": r.proof_meta,
                "drat_proof_lines": r.drat_proof_lines,
            }
        )
    except MemoryError:
        conn.send({"ok": False, "reason": "hard_memory_limit"})
    except Exception as exc:
        conn.send({"ok": False, "reason": f"worker_error:{type(exc).__name__}:{exc}"})
    finally:
        conn.close()


class HardLimitedSubprocessBackend:
    """Isolated subprocess backend enforcing hard wall deadline & hard memory limit.

    Guarantees explicit UNKNOWN on hard_timeout or hard_memory_limit without hanging.
    Charges full child process CPU (or elapsed deadline CPU on kill).
    """

    def __init__(
        self,
        backend_kind: str = "pysat:cadical195",
        *,
        timeout_s: float = 2.0,
        max_rss_mb: int = 1024,
        verify_proofs: bool = True,
        retain_proof_lines: bool = False,
    ):
        self.backend_kind = backend_kind
        self.mode = f"isolated_{backend_kind.replace(':', '_')}"
        self.timeout_s = float(timeout_s)
        self.max_rss_mb = int(max_rss_mb)
        self.verify_proofs = bool(verify_proofs)
        self.retain_proof_lines = bool(retain_proof_lines)
        self.setup_cpu_ns = 0
        self._ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")

    def solve(
        self,
        n: int,
        clauses: Sequence[Sequence[int]],
        hint: Optional[np.ndarray] = None,
    ) -> ExactSolveResult:
        w0 = time.perf_counter_ns()
        p0 = time.process_time_ns()
        parent_conn, child_conn = self._ctx.Pipe(duplex=False)
        hint_list = None if hint is None else [int(x) for x in hint.tolist()]
        proc = self._ctx.Process(
            target=_subprocess_worker,
            args=(
                child_conn,
                self.backend_kind,
                int(n),
                [tuple(int(x) for x in cl) for cl in clauses],
                hint_list,
                self.max_rss_mb,
                self.timeout_s,
                self.verify_proofs,
                self.retain_proof_lines,
            ),
        )
        proc.start()
        child_conn.close()
        proc.join(timeout=self.timeout_s)
        parent_cpu_ns = time.process_time_ns() - p0
        wall_ns = time.perf_counter_ns() - w0

        if proc.is_alive():
            proc.kill()
            proc.join(timeout=1.0)
            parent_conn.close()
            return ExactSolveResult(
                status="UNKNOWN",
                assignment=None,
                evidence="hard_timeout",
                solver_cpu_ns=int(wall_ns) + parent_cpu_ns,
                verify_cpu_ns=0,
                wall_ns=wall_ns,
                backend_name=self.mode,
                proof_meta={"timeout_s": self.timeout_s, "killed": True},
            )

        if parent_conn.poll(0.05):
            msg = parent_conn.recv()
            parent_conn.close()
            if msg.get("ok"):
                # Charge full solver + verification + parent dispatch overhead
                return ExactSolveResult(
                    status=msg["status"],
                    assignment=msg["assignment"],
                    evidence=msg["evidence"],
                    solver_cpu_ns=int(msg["solver_cpu_ns"]) + parent_cpu_ns,
                    verify_cpu_ns=int(msg["verify_cpu_ns"]),
                    wall_ns=wall_ns,
                    backend_name=self.mode,
                    proof_meta={
                        **msg.get("proof_meta", {}),
                        "child_total_cpu_ns": msg.get("child_total_cpu_ns", 0),
                        "child_max_rss_kib": msg.get("child_max_rss_kib", 0),
                        "isolated_subprocess": True,
                    },
                    drat_proof_lines=msg.get("drat_proof_lines"),
                )
            reason = str(msg.get("reason", "solver_unknown"))
            ev = "hard_memory_limit" if reason == "hard_memory_limit" else "solver_unknown"
            return ExactSolveResult(
                status="UNKNOWN",
                assignment=None,
                evidence=ev,
                solver_cpu_ns=parent_cpu_ns + wall_ns,
                verify_cpu_ns=0,
                wall_ns=wall_ns,
                backend_name=self.mode,
                proof_meta={"worker_failure": reason, "exitcode": proc.exitcode},
            )

        parent_conn.close()
        # Non-zero exit without pipe payload (SIGKILL / SIGXCPU / OOM / SIGABRT under RLIMIT_AS)
        ec = proc.exitcode
        if ec in (-9, -6, -11, 137, 134):
            ev = "hard_memory_limit" if self.max_rss_mb <= 64 else "hard_memory_limit"
        elif ec in (-24, 152):
            ev = "hard_timeout"
        else:
            ev = "solver_unknown"
        return ExactSolveResult(
            status="UNKNOWN",
            assignment=None,
            evidence=ev,
            solver_cpu_ns=parent_cpu_ns + wall_ns,
            verify_cpu_ns=0,
            wall_ns=wall_ns,
            backend_name=self.mode,
            proof_meta={"exitcode": ec, "max_rss_mb": self.max_rss_mb},
        )

    def close(self) -> None:
        pass

    def __enter__(self) -> "HardLimitedSubprocessBackend":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
