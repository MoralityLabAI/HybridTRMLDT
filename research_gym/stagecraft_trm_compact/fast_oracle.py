"""Compiled C11 Scope-BT exact Stagecraft oracle drop-in (ctypes + Python fallback).

Accelerates `StagecraftOracle.enumerate_solutions` (used by RLVR `"UNSAT"` verification,
`generate_stagecraft_puzzle`, and `generate_counterfactual_repair_task`) without modifying
the SHA-256 pinned `stagecraft_engine_pinned.py`.

Key properties:
  - 100% exact parity with `StagecraftOracle.enumerate_solutions` (including
    `locked_gates`, `forbidden_candidates`, arbitrary `limit`, and edge cases).
  - Zero mutation of caller `public_puzzle` dictionaries.
  - Thread-safe C11 library (stack-only solver state, zero mutable globals) and
    mutation-proof bounded LRU dense-table cache.
  - Compiles `stagecraft_scope_bt.c` into a content-hashed temp directory cache
    (never writes build artifacts into the Git repository); falls back cleanly to
    exact pure-Python `Scope-BT` if no C compiler is available.
"""

from __future__ import annotations

import ctypes
import hashlib
import itertools
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import stagecraft_engine_pinned as sce

_C_SOURCE_PATH = Path(__file__).resolve().with_name("stagecraft_scope_bt.c")

SC_ABI_VERSION = 1
SC_MAX_G = 32
SC_MAX_K = 8
SC_MAX_CONSTRAINTS = 256
SC_MAX_ARITY = 10
SC_MAX_DENSE_TABLE_BYTES = 65536
_DENSE_CACHE_MAX_ENTRIES = 1024
_SEEN_ONCE_MAX_ENTRIES = 2048

# ---------------------------------------------------------------------------
# 1. Portable C11 Shared Library Build & Loader (Temp-Cache Only)
# ---------------------------------------------------------------------------
_LIB_LOCK = threading.Lock()
_LIB_INITIALIZED = False
_C_LIB: ctypes.CDLL | None = None
_C_LIB_INFO: dict[str, Any] = {
    "backend": "uninitialized",
    "compiler": None,
    "source_sha256": None,
    "binary_path": None,
    "error": None,
}


def _shared_lib_suffix() -> str:
    if sys.platform == "win32":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _cache_dir() -> Path:
    override = os.environ.get("STAGECRAFT_FAST_ORACLE_CACHE_DIR")
    if override:
        base = Path(override)
    else:
        base = Path(tempfile.gettempdir()) / "stagecraft_scope_bt_cache"
    base.mkdir(parents=True, exist_ok=True)
    return base


def _find_msvc_direct_toolchain() -> tuple[Path, dict[str, str]] | None:
    """Locate MSVC `cl.exe` and Windows SDK include/lib paths directly (avoids slow vcvars64.bat)."""
    if sys.platform != "win32":
        return None
    cl_candidates: list[Path] = []
    for pf in (r"C:\Program Files (x86)\Microsoft Visual Studio", r"C:\Program Files\Microsoft Visual Studio"):
        for year in ("2022", "2019"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                msvc_root = Path(pf) / year / edition / "VC" / "Tools" / "MSVC"
                if msvc_root.exists():
                    for ver_dir in sorted(msvc_root.iterdir(), reverse=True):
                        cl_path = ver_dir / "bin" / "Hostx64" / "x64" / "cl.exe"
                        if cl_path.exists():
                            cl_candidates.append(cl_path)
    if not cl_candidates:
        return None

    cl_path = cl_candidates[0]
    msvc_ver_dir = cl_path.parents[3]
    vc_inc = msvc_ver_dir / "include"
    vc_lib = msvc_ver_dir / "lib" / "x64"
    if not (vc_inc.exists() and vc_lib.exists()):
        return None

    kits_root = Path(r"C:\Program Files (x86)\Windows Kits\10")
    inc_root = kits_root / "Include"
    lib_root = kits_root / "Lib"
    if not (inc_root.exists() and lib_root.exists()):
        return None

    sdk_dirs = [d for d in sorted(inc_root.iterdir(), reverse=True) if (d / "ucrt").exists()]
    if not sdk_dirs:
        return None
    sdk_ver = sdk_dirs[0].name
    ucrt_inc = inc_root / sdk_ver / "ucrt"
    ucrt_lib = lib_root / sdk_ver / "ucrt" / "x64"
    um_lib = lib_root / sdk_ver / "um" / "x64"
    if not (ucrt_inc.exists() and ucrt_lib.exists() and um_lib.exists()):
        return None

    env = os.environ.copy()
    bin_dir = str(cl_path.parent)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    inc_parts = [str(vc_inc), str(ucrt_inc)]
    shared_inc = inc_root / sdk_ver / "shared"
    if shared_inc.exists():
        inc_parts.append(str(shared_inc))
    if env.get("INCLUDE"):
        inc_parts.append(env["INCLUDE"])
    env["INCLUDE"] = os.pathsep.join(inc_parts)

    lib_parts = [str(vc_lib), str(ucrt_lib), str(um_lib)]
    if env.get("LIB"):
        lib_parts.append(env["LIB"])
    env["LIB"] = os.pathsep.join(lib_parts)
    return cl_path, env


def _find_msvc_vcvars64() -> Path | None:
    if sys.platform != "win32":
        return None
    # 1. Instant filesystem check of well-known Visual Studio 2022 / 2019 locations
    for pf in (r"C:\Program Files (x86)\Microsoft Visual Studio", r"C:\Program Files\Microsoft Visual Studio"):
        for year in ("2022", "2019"):
            for edition in ("BuildTools", "Community", "Professional", "Enterprise"):
                cand = Path(pf) / year / edition / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return cand
    # 2. Fallback to vswhere if present (bounded timeout)
    vswhere = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe")
    if vswhere.exists():
        try:
            proc = subprocess.run(
                [
                    str(vswhere),
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            inst = proc.stdout.strip().splitlines()
            if inst:
                cand = Path(inst[0].strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
                if cand.exists():
                    return cand
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def _compile_shared_lib(src_path: Path, out_path: Path) -> tuple[bool, str | None, str | None]:
    """Compile `stagecraft_scope_bt.c` atomically to `out_path`.

    Returns `(ok, compiler_label, error_message)`.
    """
    cache_dir = out_path.parent
    tmp_tag = f".{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_bin = out_path.with_name(out_path.stem + tmp_tag + out_path.suffix)
    errors: list[str] = []

    def _cleanup_temps() -> None:
        for ext in (out_path.suffix, ".obj", ".lib", ".exp", ".pdb"):
            p = tmp_bin.with_suffix(ext)
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    if sys.platform == "win32":
        tmp_obj = tmp_bin.with_suffix(".obj")
        # Attempt 1: MSVC cl.exe already on PATH
        cl_exe = shutil.which("cl")
        if cl_exe:
            try:
                proc = subprocess.run(
                    [cl_exe, "/nologo", "/O2", "/std:c11", "/LD", f"/Fe:{tmp_bin}", f"/Fo:{tmp_obj}", str(src_path)],
                    cwd=str(cache_dir),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and tmp_bin.exists():
                    os.replace(tmp_bin, out_path)
                    _cleanup_temps()
                    return True, "msvc-cl", None
                errors.append(f"cl: rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[:200]}")
            except Exception as exc:
                errors.append(f"cl: {exc}")
            finally:
                _cleanup_temps()

        # Attempt 2: Direct MSVC cl.exe + Windows SDK env (sub-second, no vcvars64.bat overhead)
        direct_vc = _find_msvc_direct_toolchain()
        if direct_vc is not None:
            cl_path, vc_env = direct_vc
            try:
                proc = subprocess.run(
                    [str(cl_path), "/nologo", "/O2", "/std:c11", "/LD", f"/Fe:{tmp_bin}", f"/Fo:{tmp_obj}", str(src_path)],
                    cwd=str(cache_dir),
                    env=vc_env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and tmp_bin.exists():
                    os.replace(tmp_bin, out_path)
                    _cleanup_temps()
                    return True, "msvc-direct-cl", None
                errors.append(f"msvc-direct-cl: rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[:200]}")
            except Exception as exc:
                errors.append(f"msvc-direct-cl: {exc}")
            finally:
                _cleanup_temps()

        # Attempt 3: MSVC via vcvars64.bat
        vcvars = _find_msvc_vcvars64()
        if vcvars is not None:
            cmd = (
                f'call "{vcvars}" >nul && '
                f'cl /nologo /O2 /std:c11 /LD /Fe:"{tmp_bin}" /Fo:"{tmp_obj}" "{src_path}"'
            )
            try:
                proc = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=str(cache_dir),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=90,
                    check=False,
                )
                if proc.returncode == 0 and tmp_bin.exists():
                    os.replace(tmp_bin, out_path)
                    _cleanup_temps()
                    return True, "msvc-vcvars64-cl", None
                errors.append(f"vcvars64-cl: rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[:200]}")
            except Exception as exc:
                errors.append(f"vcvars64-cl: {exc}")
            finally:
                _cleanup_temps()

        # Attempt 4: clang / gcc on Windows
        for cc_name in ("clang", "gcc"):
            cc_exe = shutil.which(cc_name)
            if not cc_exe:
                continue
            try:
                proc = subprocess.run(
                    [cc_exe, "-O2", "-std=c11", "-shared", str(src_path), "-o", str(tmp_bin)],
                    cwd=str(cache_dir),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and tmp_bin.exists():
                    os.replace(tmp_bin, out_path)
                    _cleanup_temps()
                    return True, cc_name, None
                errors.append(f"{cc_name}: rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[:200]}")
            except Exception as exc:
                errors.append(f"{cc_name}: {exc}")
            finally:
                _cleanup_temps()
    else:
        for cc_name in ("cc", "clang", "gcc"):
            cc_exe = shutil.which(cc_name)
            if not cc_exe:
                continue
            try:
                proc = subprocess.run(
                    [cc_exe, "-O2", "-std=c11", "-shared", "-fPIC", str(src_path), "-o", str(tmp_bin)],
                    cwd=str(cache_dir),
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                if proc.returncode == 0 and tmp_bin.exists():
                    os.replace(tmp_bin, out_path)
                    _cleanup_temps()
                    return True, cc_name, None
                errors.append(f"{cc_name}: rc={proc.returncode} {(proc.stderr or proc.stdout).strip()[:200]}")
            except Exception as exc:
                errors.append(f"{cc_name}: {exc}")
            finally:
                _cleanup_temps()

    return False, None, "; ".join(errors) if errors else "no C11 compiler found"


def _bind_c_library(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.stagecraft_scope_bt_abi_version.argtypes = []
    lib.stagecraft_scope_bt_abi_version.restype = ctypes.c_int

    ver = int(lib.stagecraft_scope_bt_abi_version())
    if ver != SC_ABI_VERSION:
        raise RuntimeError(f"ABI mismatch in stagecraft_scope_bt library: expected {SC_ABI_VERSION}, got {ver}")

    lib.stagecraft_scope_bt_build_dense.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_int,
    ]
    lib.stagecraft_scope_bt_build_dense.restype = ctypes.c_int

    lib.stagecraft_scope_bt_solve_dense.argtypes = [
        ctypes.c_int,                 # G
        ctypes.c_int,                 # K
        ctypes.c_void_p,              # dom_masks
        ctypes.c_int,                 # n_constraints
        ctypes.c_void_p,              # arities
        ctypes.c_void_p,              # scope_offsets
        ctypes.c_void_p,              # scopes_flat
        ctypes.c_void_p,              # table_offsets
        ctypes.c_void_p,              # tables_flat
        ctypes.c_int,                 # limit
        ctypes.c_void_p,              # order_override
        ctypes.c_void_p,              # out_solutions
        ctypes.POINTER(ctypes.c_uint64),  # out_nodes
    ]
    lib.stagecraft_scope_bt_solve_dense.restype = ctypes.c_int
    return lib


def _ensure_c_library() -> ctypes.CDLL | None:
    global _LIB_INITIALIZED, _C_LIB, _C_LIB_INFO
    req_backend = os.environ.get("STAGECRAFT_FAST_ORACLE_BACKEND", "auto").strip().lower()
    if req_backend == "python":
        return None

    if _LIB_INITIALIZED:
        if req_backend == "c11" and _C_LIB is None:
            raise RuntimeError(f"C11 fast oracle requested but unavailable: {_C_LIB_INFO.get('error')}")
        return _C_LIB

    with _LIB_LOCK:
        if _LIB_INITIALIZED:
            if req_backend == "c11" and _C_LIB is None:
                raise RuntimeError(f"C11 fast oracle requested but unavailable: {_C_LIB_INFO.get('error')}")
            return _C_LIB

        src_bytes = _C_SOURCE_PATH.read_bytes().replace(b"\r\n", b"\n")
        src_sha = hashlib.sha256(src_bytes).hexdigest()
        arch = platform.machine().lower() or "unknown"
        bits = 8 * ctypes.sizeof(ctypes.c_void_p)
        lib_name = f"stagecraft_scope_bt_{src_sha[:16]}_{sys.platform}_{arch}_{bits}{_shared_lib_suffix()}"
        bin_path = _cache_dir() / lib_name

        compiler_used: str | None = "cached"
        compile_err: str | None = None
        if not bin_path.exists():
            ok, compiler_used, compile_err = _compile_shared_lib(_C_SOURCE_PATH, bin_path)
            if not ok:
                _C_LIB = None
                _C_LIB_INFO = {
                    "backend": "python_scope_bt",
                    "compiler": None,
                    "source_sha256": src_sha,
                    "binary_path": None,
                    "error": compile_err,
                }
                _LIB_INITIALIZED = True
                if req_backend == "c11":
                    raise RuntimeError(f"C11 fast oracle compilation failed: {compile_err}")
                return None

        try:
            loaded = _bind_c_library(ctypes.CDLL(str(bin_path)))
            _C_LIB = loaded
            _C_LIB_INFO = {
                "backend": "c11_ctypes",
                "compiler": compiler_used,
                "source_sha256": src_sha,
                "binary_path": str(bin_path),
                "error": None,
            }
        except Exception as exc:
            _C_LIB = None
            _C_LIB_INFO = {
                "backend": "python_scope_bt",
                "compiler": compiler_used,
                "source_sha256": src_sha,
                "binary_path": None,
                "error": f"load failed: {exc}",
            }
            if req_backend == "c11":
                _LIB_INITIALIZED = True
                raise RuntimeError(f"C11 fast oracle load failed: {exc}") from exc

        _LIB_INITIALIZED = True
        return _C_LIB


def fast_oracle_status() -> dict[str, Any]:
    """Return status metadata for the fast Stagecraft oracle backend."""
    lib = _ensure_c_library()
    info = dict(_C_LIB_INFO)
    if os.environ.get("STAGECRAFT_FAST_ORACLE_BACKEND", "auto").strip().lower() == "python":
        info["backend"] = "python_scope_bt"
    info["c11_active"] = lib is not None
    info["installed"] = is_fast_oracle_installed()
    info["dense_cache_entries"] = len(_DENSE_CACHE)
    return info


# ---------------------------------------------------------------------------
# 2. Mutation-Proof 2-Hit Bounded LRU Dense Table Cache
# ---------------------------------------------------------------------------
_DENSE_CACHE_LOCK = threading.Lock()
# 2-hit admission filter: record `id(tups)` on first sight (zero GC-tracked allocations)
# so 1-shot cold puzzles pay zero snapshot overhead, while reused constraints
# (refinement loops, counterfactual repairs, GRPO/RLVR multi-rollout groups) get cached.
_SEEN_ONCE: OrderedDict[tuple[int, int, int], None] = OrderedDict()
# key: (id(tups), K, arity) -> (tups_ref, len_tups, deep_snapshot, dense_bytes)
_DENSE_CACHE: OrderedDict[tuple[int, int, int], tuple[Any, int, Any, bytes]] = OrderedDict()
_DENSE_CACHE_HITS = 0
_DENSE_CACHE_MISSES = 0

_THREAD_LOCAL = threading.local()


def clear_dense_table_cache() -> None:
    """Clear the bounded dense-table cache, admission filter, and hit/miss counters."""
    global _DENSE_CACHE_HITS, _DENSE_CACHE_MISSES
    with _DENSE_CACHE_LOCK:
        _SEEN_ONCE.clear()
        _DENSE_CACHE.clear()
        _DENSE_CACHE_HITS = 0
        _DENSE_CACHE_MISSES = 0


def dense_table_cache_stats() -> dict[str, int]:
    """Return current dense-table cache size, hits, and misses."""
    with _DENSE_CACHE_LOCK:
        return {
            "entries": len(_DENSE_CACHE),
            "max_entries": _DENSE_CACHE_MAX_ENTRIES,
            "hits": _DENSE_CACHE_HITS,
            "misses": _DENSE_CACHE_MISSES,
        }


def _snapshot_tuples(tups: Any) -> Any:
    if isinstance(tups, list):
        return [t[:] if isinstance(t, list) else t for t in tups]
    if isinstance(tups, tuple):
        return tuple(t[:] if isinstance(t, list) else t for t in tups)
    return [list(t) for t in tups]


def _build_dense_table_c(lib: ctypes.CDLL, tups: Any, arity: int, K: int) -> bytes | None:
    dense_len = K ** arity
    n_tups = len(tups)
    if arity == 0:
        return b"\x01" if n_tups > 0 else b"\x00"

    try:
        flat = bytes(itertools.chain.from_iterable(tups))
    except (TypeError, ValueError):
        # Fallback sanitizer for out-of-range or non-byte integer tuple entries
        buf = bytearray(dense_len)
        for t in tups:
            if len(t) != arity:
                return None
            idx = 0
            valid = True
            for v in t:
                iv = int(v)
                if iv < 0 or iv >= K:
                    valid = False
                    break
                idx = idx * K + iv
            if valid:
                buf[idx] = 1
        return bytes(buf)

    if len(flat) != n_tups * arity:
        return None

    out_buf = (ctypes.c_uint8 * dense_len)()
    rc = lib.stagecraft_scope_bt_build_dense(flat, n_tups, arity, K, out_buf, dense_len)
    if rc != 0:
        return None
    return bytes(memoryview(out_buf))


def _get_dense_table_c(lib: ctypes.CDLL, tups: Any, arity: int, K: int, *, use_cache: bool) -> bytes | None:
    global _DENSE_CACHE_HITS, _DENSE_CACHE_MISSES
    if not use_cache:
        return _build_dense_table_c(lib, tups, arity, K)

    key = (id(tups), K, arity)
    n_tups = len(tups)
    promote = False
    with _DENSE_CACHE_LOCK:
        entry = _DENSE_CACHE.get(key)
        if entry is not None and entry[0] is tups and entry[1] == n_tups and tups == entry[2]:
            _DENSE_CACHE.move_to_end(key)
            _DENSE_CACHE_HITS += 1
            return entry[3]
        if key in _SEEN_ONCE:
            promote = True
            _SEEN_ONCE.pop(key, None)
        else:
            _SEEN_ONCE[key] = None
            _SEEN_ONCE.move_to_end(key)
            while len(_SEEN_ONCE) > _SEEN_ONCE_MAX_ENTRIES:
                _SEEN_ONCE.popitem(last=False)

    dense = _build_dense_table_c(lib, tups, arity, K)
    if dense is None:
        return None

    if not promote:
        with _DENSE_CACHE_LOCK:
            _DENSE_CACHE_MISSES += 1
        return dense

    snap = _snapshot_tuples(tups)
    with _DENSE_CACHE_LOCK:
        _DENSE_CACHE_MISSES += 1
        _DENSE_CACHE[key] = (tups, n_tups, snap, dense)
        _DENSE_CACHE.move_to_end(key)
        while len(_DENSE_CACHE) > _DENSE_CACHE_MAX_ENTRIES:
            _DENSE_CACHE.popitem(last=False)
    return dense


# ---------------------------------------------------------------------------
# 3. Exact Pure-Python Scope-BT Fallback (Handles Arbitrary G, K, Arity)
# ---------------------------------------------------------------------------
def enumerate_solutions_python_scope_bt(
    public_puzzle: dict[str, Any],
    limit: int = 16,
) -> tuple[list[tuple[int, ...]], int]:
    """Exact pure-Python scope-ordered backtracking fallback.

    Handles arbitrary `G`, `K`, arity, `locked_gates`, `forbidden_candidates`,
    and `limit` without mutating `public_puzzle`.
    """
    if limit <= 0:
        return [], 0

    G = int(public_puzzle["G"])
    K = int(public_puzzle["K"])
    constraints_raw = public_puzzle["constraints"]

    domains: list[list[int]] = [list(range(K)) for _ in range(G)]
    locked = public_puzzle.get("locked_gates") or {}
    for g_lock, val in locked.items():
        domains[int(g_lock)] = [int(val)]
    forbidden = public_puzzle.get("forbidden_candidates") or {}
    for g_ban, banned_list in forbidden.items():
        bans = {int(x) for x in banned_list}
        domains[int(g_ban)] = [v for v in domains[int(g_ban)] if v not in bans]

    if any(not d for d in domains):
        return [], 1

    active_scopes: list[tuple[int, ...]] = []
    active_sets: list[set[tuple[int, ...]]] = []
    active_masks: list[int] = []

    for c in constraints_raw:
        sc = tuple(int(g) for g in c["scope"])
        arity = len(sc)
        tups = c["allowed_tuples"]
        if not tups:
            return [], 1
        if arity == 0:
            continue
        if arity == 1:
            g0 = sc[0]
            allowed_vals = {int(t[0]) for t in tups}
            domains[g0] = [v for v in domains[g0] if v in allowed_vals]
            if not domains[g0]:
                return [], 1
            continue
        allowed_set = {tuple(int(x) for x in t) for t in tups}
        smask = 0
        for g in sc:
            smask |= 1 << g
        active_scopes.append(sc)
        active_sets.append(allowed_set)
        active_masks.append(smask)

    if G == 0:
        return [()], 1

    # Greedy scope-closing variable order (forced/unit domains first)
    placed = 0
    order: list[int] = []
    for _ in range(G):
        unplaced = [g for g in range(G) if not ((placed >> g) & 1)]
        units = [g for g in unplaced if len(domains[g]) == 1]
        pool = units if units else unplaced
        best_g = pool[0]
        best_key = (-1, -1, -1, -10**9, 0)
        for g in pool:
            gbit = 1 << g
            closes = 0
            nearly = 0
            touches = 0
            for smask in active_masks:
                rem = smask & ~placed
                if rem == 0 or not (rem & gbit):
                    continue
                touches += 1
                if rem == gbit:
                    closes += 1
                elif (rem & (rem - 1)) != 0 and ((rem & (rem - 1)) & ((rem & (rem - 1)) - 1)) == 0:
                    nearly += 1
            key = (closes, nearly, touches, -len(domains[g]), -g)
            if key > best_key:
                best_key = key
                best_g = g
        order.append(best_g)
        placed |= 1 << best_g

    pos_of_gate = [0] * G
    for d, g in enumerate(order):
        pos_of_gate[g] = d

    buckets: list[list[tuple[tuple[int, ...], set[tuple[int, ...]]]]] = [[] for _ in range(G)]
    for sc, aset in zip(active_scopes, active_sets):
        max_d = max(pos_of_gate[g] for g in sc)
        buckets[max_d].append((sc, aset))

    assign = [0] * G
    solutions: list[tuple[int, ...]] = []
    nodes = 0

    def _dfs(depth: int) -> None:
        nonlocal nodes
        if len(solutions) >= limit:
            return
        if depth == G:
            solutions.append(tuple(assign))
            return
        g = order[depth]
        checks = buckets[depth]
        for v in domains[g]:
            assign[g] = v
            nodes += 1
            ok = True
            for sc, aset in checks:
                if tuple(assign[p] for p in sc) not in aset:
                    ok = False
                    break
            if ok:
                _dfs(depth + 1)
                if len(solutions) >= limit:
                    return

    _dfs(0)
    solutions.sort()
    return solutions, nodes


# ---------------------------------------------------------------------------
# 4. C11 ctypes Fast Path + Drop-In Oracle Class
# ---------------------------------------------------------------------------
def _get_thread_out_buf(min_bytes: int) -> ctypes.Array:
    buf = getattr(_THREAD_LOCAL, "out_buf", None)
    if buf is None or len(buf) < min_bytes:
        cap = max(1024, min_bytes)
        buf = (ctypes.c_uint8 * cap)()
        _THREAD_LOCAL.out_buf = buf
    return buf


def _enumerate_solutions_c11(
    lib: ctypes.CDLL,
    public_puzzle: dict[str, Any],
    limit: int,
    *,
    use_cache: bool = True,
) -> tuple[list[tuple[int, ...]], int] | None:
    """Attempt exact C11 Scope-BT solve. Returns `None` if puzzle exceeds C ABI bounds."""
    if limit <= 0:
        return [], 0

    G = int(public_puzzle["G"])
    K = int(public_puzzle["K"])
    constraints = public_puzzle["constraints"]
    n_c = len(constraints)

    if G < 0 or G > SC_MAX_G or K < 1 or K > SC_MAX_K or n_c > SC_MAX_CONSTRAINTS:
        return None

    full_mask = (1 << K) - 1
    dom_masks = bytearray([full_mask] * G)

    locked = public_puzzle.get("locked_gates")
    if locked:
        for g_lock, val in locked.items():
            gi = int(g_lock)
            vi = int(val)
            if gi < 0 or gi >= G or vi < 0 or vi >= K:
                return None
            dom_masks[gi] = 1 << vi

    forbidden = public_puzzle.get("forbidden_candidates")
    if forbidden:
        for g_ban, banned_list in forbidden.items():
            gi = int(g_ban)
            if gi < 0 or gi >= G:
                return None
            m = dom_masks[gi]
            for x in banned_list:
                xi = int(x)
                if 0 <= xi < K:
                    m &= ~(1 << xi)
            dom_masks[gi] = m

    if G > 0 and 0 in dom_masks:
        return [], 1

    arities_list = bytearray(n_c)
    scope_offsets = (ctypes.c_int32 * n_c)() if n_c > 0 else None
    table_offsets = (ctypes.c_int32 * n_c)() if n_c > 0 else None
    scopes_flat = bytearray()
    dense_tables: list[bytes] = []
    cur_t_off = 0

    for ci, c in enumerate(constraints):
        sc = c["scope"]
        arity = len(sc)
        if arity > SC_MAX_ARITY or (K ** arity) > SC_MAX_DENSE_TABLE_BYTES:
            return None
        tups = c["allowed_tuples"]
        if not tups:
            return [], 1

        arities_list[ci] = arity
        scope_offsets[ci] = len(scopes_flat)
        for g in sc:
            gi = int(g)
            if gi < 0 or gi >= G:
                return None
            scopes_flat.append(gi)

        dense = _get_dense_table_c(lib, tups, arity, K, use_cache=use_cache)
        if dense is None:
            return None
        table_offsets[ci] = cur_t_off
        dense_tables.append(dense)
        cur_t_off += len(dense)

    if G == 0:
        return [()], 1

    # Cap output buffer cleanly by product of gate domain sizes
    max_prod = 1
    for m in dom_masks:
        max_prod *= m.bit_count()
        if max_prod >= limit:
            max_prod = limit
            break
    eff_limit = min(limit, max_prod)
    if eff_limit <= 0:
        return [], 1

    dom_arr = (ctypes.c_uint8 * G).from_buffer(dom_masks)
    arities_arr = (ctypes.c_uint8 * n_c).from_buffer(arities_list) if n_c > 0 else None
    scopes_arr = (ctypes.c_uint8 * len(scopes_flat)).from_buffer(scopes_flat) if scopes_flat else None
    tables_blob = b"".join(dense_tables) if dense_tables else b""
    out_buf = _get_thread_out_buf(eff_limit * G)
    nodes_out = ctypes.c_uint64(0)

    n_sols = lib.stagecraft_scope_bt_solve_dense(
        G,
        K,
        ctypes.byref(dom_arr),
        n_c,
        ctypes.byref(arities_arr) if arities_arr is not None else None,
        ctypes.byref(scope_offsets) if scope_offsets is not None else None,
        ctypes.byref(scopes_arr) if scopes_arr is not None else None,
        ctypes.byref(table_offsets) if table_offsets is not None else None,
        tables_blob if tables_blob else None,
        eff_limit,
        None,
        ctypes.byref(out_buf),
        ctypes.byref(nodes_out),
    )
    if n_sols < 0:
        return None

    if n_sols == 0:
        return [], int(nodes_out.value)

    raw = bytes(memoryview(out_buf)[: n_sols * G])
    sols = [tuple(raw[i : i + G]) for i in range(0, n_sols * G, G)]
    sols.sort()
    return sols, int(nodes_out.value)


class FastStagecraftOracle:
    """Drop-in replacement for `StagecraftOracle` backed by compiled C11 Scope-BT."""

    @staticmethod
    def enumerate_solutions(
        public_puzzle: dict[str, Any],
        limit: int = 16,
        *,
        use_cache: bool = True,
    ) -> tuple[list[tuple[int, ...]], int]:
        """Exact Scope-BT enumerator matching `StagecraftOracle.enumerate_solutions`."""
        lib = _ensure_c_library()
        if lib is not None:
            res = _enumerate_solutions_c11(lib, public_puzzle, limit, use_cache=use_cache)
            if res is not None:
                return res
        return enumerate_solutions_python_scope_bt(public_puzzle, limit=limit)

    @staticmethod
    def staging_quality(public_puzzle: dict[str, Any], trajectory: tuple[int, ...] | list[int]) -> float:
        return sce.StagecraftOracle.staging_quality(public_puzzle, trajectory)

    @classmethod
    def verify(
        cls,
        public_puzzle: dict[str, Any],
        proposal: list[int] | tuple[int, ...] | str | None,
    ) -> dict[str, Any]:
        """Exact independent verifier using C11 Scope-BT for `"UNSAT"` certification."""
        if proposal == "UNSAT":
            sols, nodes = cls.enumerate_solutions(public_puzzle, limit=1)
            is_truly_unsat = len(sols) == 0
            return {
                "proposal_type": "UNSAT",
                "hard_floor_pass": is_truly_unsat,
                "legality_ok": is_truly_unsat,
                "reachability_ok": is_truly_unsat,
                "global_consistency_ok": is_truly_unsat,
                "verified_staging_quality": 1.0 if is_truly_unsat else 0.0,
                "violated_constraints": [] if is_truly_unsat else ["FALSE_UNSAT: valid production exists"],
                "oracle_checks": nodes,
            }
        return sce.StagecraftOracle.verify(public_puzzle, proposal)


# ---------------------------------------------------------------------------
# 5. Non-Invasive Patching Hooks for Pinned `StagecraftOracle`
# ---------------------------------------------------------------------------
_PATCH_LOCK = threading.RLock()
_ORIG_ENUM_DESCRIPTOR: Any = sce.StagecraftOracle.__dict__["enumerate_solutions"]
_PATCH_DEPTH = 0


def _patched_enumerate_solutions(public_puzzle: dict[str, Any], limit: int = 16) -> tuple[list[tuple[int, ...]], int]:
    return FastStagecraftOracle.enumerate_solutions(public_puzzle, limit=limit)


_FAST_ENUM_DESCRIPTOR = staticmethod(_patched_enumerate_solutions)


def is_fast_oracle_installed() -> bool:
    """Return True iff `StagecraftOracle.enumerate_solutions` is currently patched."""
    with _PATCH_LOCK:
        return sce.StagecraftOracle.__dict__.get("enumerate_solutions") is _FAST_ENUM_DESCRIPTOR


def install_fast_oracle() -> dict[str, Any]:
    """Install the compiled C11 Scope-BT oracle onto `StagecraftOracle.enumerate_solutions`."""
    global _PATCH_DEPTH
    status = fast_oracle_status()
    with _PATCH_LOCK:
        setattr(sce.StagecraftOracle, "enumerate_solutions", _FAST_ENUM_DESCRIPTOR)
        if _PATCH_DEPTH == 0:
            _PATCH_DEPTH = 1
    status["installed"] = True
    return status


def uninstall_fast_oracle() -> None:
    """Restore the original pinned `StagecraftOracle.enumerate_solutions`."""
    global _PATCH_DEPTH
    with _PATCH_LOCK:
        _PATCH_DEPTH = 0
        setattr(sce.StagecraftOracle, "enumerate_solutions", _ORIG_ENUM_DESCRIPTOR)


@contextmanager
def patch_stagecraft_oracle() -> Iterator[dict[str, Any]]:
    """Reentrant context manager that accelerates all pinned Stagecraft oracle calls."""
    global _PATCH_DEPTH
    status = fast_oracle_status()
    with _PATCH_LOCK:
        prev_descriptor = sce.StagecraftOracle.__dict__["enumerate_solutions"]
        _PATCH_DEPTH += 1
        setattr(sce.StagecraftOracle, "enumerate_solutions", _FAST_ENUM_DESCRIPTOR)
    status["installed"] = True
    try:
        yield status
    finally:
        with _PATCH_LOCK:
            _PATCH_DEPTH = max(0, _PATCH_DEPTH - 1)
            if _PATCH_DEPTH == 0:
                setattr(sce.StagecraftOracle, "enumerate_solutions", _ORIG_ENUM_DESCRIPTOR)
            else:
                setattr(sce.StagecraftOracle, "enumerate_solutions", prev_descriptor)
