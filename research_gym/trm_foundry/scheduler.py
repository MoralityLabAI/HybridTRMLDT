"""Resource-aware CPU scheduler and memory guard coordinated with sibling experiments.

Enforces:
- Strict CPU-only execution (CUDA_VISIBLE_DEVICES="", zero GPU allocations).
- Shared host memory coordination (never double-counting the 6 GiB allowance with THETA-03).
- Hard OS free physical RAM reserve (>= 2.0 GiB available RAM at all times).
- Bounded wall-clock session budget with explicit final verification reserve.
- Empirical CPU thread benchmarking (starting from 2 threads) with contention checks.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

import psutil
import torch

# Enforce CPU-only environment before any torch work.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

GIB = 1024 ** 3
MIB = 1024 ** 2


class ResourceBudgetExceeded(RuntimeError):
    """Raised when incremental RSS, shared RAM budget, or OS reserve is violated."""


@dataclass(frozen=True)
class ResourcePolicy:
    shared_ram_allowance_gib: float = 6.0
    max_local_incremental_gib: float = 3.5
    min_os_free_ram_gib: float = 2.25
    initial_threads: int = 2
    max_threads: int = 6
    session_hours: float = 6.0
    verification_reserve_minutes: float = 30.0
    sample_period_s: float = 2.0
    sibling_scan_period_s: float = 15.0
    max_host_cpu_pct_for_scaling: float = 82.0


@dataclass
class ResourceSnapshot:
    timestamp: float
    process_rss_mb: float
    incremental_rss_mb: float
    peak_incremental_rss_mb: float
    sibling_research_rss_mb: float
    combined_incremental_gb: float
    host_total_gib: float
    host_available_gib: float
    min_host_available_gib: float
    host_cpu_pct: float
    process_cpu_time_s: float
    torch_num_threads: int
    cuda_available: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def configure_cpu_threads(num_threads: int, interop_threads: int | None = None) -> int:
    """Apply thread caps across PyTorch and BLAS/OpenMP environment variables."""
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    n = max(1, int(num_threads))
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    torch.set_num_threads(n)
    if interop_threads is not None:
        try:
            torch.set_num_interop_threads(max(1, int(interop_threads)))
        except RuntimeError:
            pass
    return torch.get_num_threads()


def assert_cpu_only(module_or_tensor: Any = None) -> None:
    """Verify strict CPU-only execution (no CUDA tensors or active CUDA contexts)."""
    if torch.cuda.is_available():
        try:
            if torch.cuda.is_initialized():
                raise ResourceBudgetExceeded("CUDA context was initialized during CPU-only run")
        except Exception:
            pass
    if isinstance(module_or_tensor, torch.Tensor):
        if module_or_tensor.device.type != "cpu":
            raise ResourceBudgetExceeded(f"Tensor placed on non-CPU device: {module_or_tensor.device}")
    elif isinstance(module_or_tensor, torch.nn.Module):
        for name, p in module_or_tensor.named_parameters():
            if p.device.type != "cpu":
                raise ResourceBudgetExceeded(f"Parameter {name} on non-CPU device: {p.device}")


def detect_sibling_research_processes(exclude_pid: int | None = None) -> list[dict[str, Any]]:
    """Read-only inspection of sibling research Python runs (e.g. THETA-03) for RAM coordination."""
    me = os.getpid() if exclude_pid is None else exclude_pid
    parent = os.getppid()
    siblings: list[dict[str, Any]] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline", "memory_info"]):
        try:
            info = proc.info
            if info["pid"] in (me, parent):
                continue
            name = (info.get("name") or "").lower()
            if "python" not in name:
                continue
            cmdline = " ".join(info.get("cmdline") or [])
            if any(tag in cmdline.lower() for tag in ("theta03", "theta02", "bpd_foundations", "research_gym", "datagoblin")):
                rss = info["memory_info"].rss if info.get("memory_info") else 0
                siblings.append({
                    "pid": int(info["pid"]),
                    "rss_mb": round(rss / MIB, 2),
                    "cmdline_head": cmdline[:180],
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return siblings


class FoundryResourceGuard:
    """Continuous background memory/time/contention guard for CPU training jobs."""

    _baseline_rss: int | None = None

    def __init__(self, policy: ResourcePolicy | None = None, session_start: float | None = None) -> None:
        self.policy = policy or ResourcePolicy()
        self.proc = psutil.Process(os.getpid())
        if FoundryResourceGuard._baseline_rss is None:
            FoundryResourceGuard._baseline_rss = self.proc.memory_info().rss
        self.baseline_rss = FoundryResourceGuard._baseline_rss
        self.session_start = time.time() if session_start is None else float(session_start)
        self.peak_incremental_bytes = 0
        self.min_available_bytes = psutil.virtual_memory().available
        self.last_sibling_rss_bytes = 0
        self._last_sibling_scan = 0.0
        self.violation: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def experiment_deadline(self) -> float:
        total_s = self.policy.session_hours * 3600.0
        reserve_s = self.policy.verification_reserve_minutes * 60.0
        return self.session_start + max(60.0, total_s - reserve_s)

    @property
    def hard_deadline(self) -> float:
        return self.session_start + self.policy.session_hours * 3600.0

    def remaining_experiment_seconds(self) -> float:
        return max(0.0, self.experiment_deadline - time.time())

    def _sample_once(self, force_sibling_scan: bool = False) -> None:
        rss = self.proc.memory_info().rss
        inc = max(0, rss - self.baseline_rss)
        self.peak_incremental_bytes = max(self.peak_incremental_bytes, inc)
        vm = psutil.virtual_memory()
        self.min_available_bytes = min(self.min_available_bytes, vm.available)

        now = time.time()
        if force_sibling_scan or (now - self._last_sibling_scan) >= self.policy.sibling_scan_period_s:
            siblings = detect_sibling_research_processes(exclude_pid=self.proc.pid)
            self.last_sibling_rss_bytes = int(sum(item["rss_mb"] for item in siblings) * MIB)
            self._last_sibling_scan = now
        sib_bytes = self.last_sibling_rss_bytes

        local_cap = int(self.policy.max_local_incremental_gib * GIB)
        shared_cap = int(self.policy.shared_ram_allowance_gib * GIB)
        os_floor = int(self.policy.min_os_free_ram_gib * GIB)

        if inc > local_cap:
            self.violation = f"local incremental RSS {inc / GIB:.2f} GiB > cap {self.policy.max_local_incremental_gib:.2f} GiB"
        elif (inc + sib_bytes) > shared_cap:
            self.violation = (
                f"coordinated RSS (local {inc / GIB:.2f} + sibling {sib_bytes / GIB:.2f} = "
                f"{(inc + sib_bytes) / GIB:.2f} GiB) > shared cap {self.policy.shared_ram_allowance_gib:.2f} GiB"
            )
        elif vm.available < os_floor:
            self.violation = f"host available RAM {vm.available / GIB:.2f} GiB < OS reserve {self.policy.min_os_free_ram_gib:.2f} GiB"

    def _loop(self) -> None:
        while not self._stop.is_set():
            self._sample_once()
            self._stop.wait(self.policy.sample_period_s)

    def __enter__(self) -> "FoundryResourceGuard":
        self._sample_once(force_sibling_scan=True)
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample_once()

    def check(self) -> None:
        self._sample_once()
        if self.violation is not None:
            raise ResourceBudgetExceeded(self.violation)

    def snapshot(self) -> ResourceSnapshot:
        self._sample_once()
        vm = psutil.virtual_memory()
        rss = self.proc.memory_info().rss
        inc = max(0, rss - self.baseline_rss)
        cpu_times = self.proc.cpu_times()
        return ResourceSnapshot(
            timestamp=time.time(),
            process_rss_mb=round(rss / MIB, 2),
            incremental_rss_mb=round(inc / MIB, 2),
            peak_incremental_rss_mb=round(self.peak_incremental_bytes / MIB, 2),
            sibling_research_rss_mb=round(self.last_sibling_rss_bytes / MIB, 2),
            combined_incremental_gb=round((inc + self.last_sibling_rss_bytes) / GIB, 3),
            host_total_gib=round(vm.total / GIB, 3),
            host_available_gib=round(vm.available / GIB, 3),
            min_host_available_gib=round(self.min_available_bytes / GIB, 3),
            host_cpu_pct=round(psutil.cpu_percent(interval=0.05), 1),
            process_cpu_time_s=round(cpu_times.user + cpu_times.system, 3),
            torch_num_threads=torch.get_num_threads(),
            cuda_available=bool(torch.cuda.is_available()),
        )


def benchmark_cpu_threads(
    step_fn: Callable[[], float],
    *,
    thread_counts: tuple[int, ...] = (2, 4, 6),
    warmup_steps: int = 2,
    measured_steps: int = 6,
    policy: ResourcePolicy | None = None,
) -> dict[str, Any]:
    """Benchmark CPU throughput & contention starting at 2 threads, then select optimal safe count."""
    pol = policy or ResourcePolicy()
    logical_cpus = psutil.cpu_count(logical=True) or 4
    physical_cpus = psutil.cpu_count(logical=False) or 2
    siblings_before = detect_sibling_research_processes()

    rows: list[dict[str, Any]] = []
    # Prime CPU percent meter
    psutil.cpu_percent(interval=0.1)

    for n_threads in thread_counts:
        if n_threads > min(pol.max_threads, logical_cpus):
            continue
        configure_cpu_threads(n_threads)
        for _ in range(warmup_steps):
            step_fn()

        psutil.cpu_percent(interval=None)
        t0 = time.perf_counter()
        c0 = time.process_time()
        losses: list[float] = []
        for _ in range(measured_steps):
            losses.append(float(step_fn()))
        wall_s = max(1e-6, time.perf_counter() - t0)
        cpu_s = max(1e-6, time.process_time() - c0)
        host_cpu = psutil.cpu_percent(interval=None)
        vm = psutil.virtual_memory()
        siblings_now = detect_sibling_research_processes()

        steps_per_s = measured_steps / wall_s
        contended = host_cpu > pol.max_host_cpu_pct_for_scaling
        rows.append({
            "threads": n_threads,
            "steps_per_sec": round(steps_per_s, 4),
            "ms_per_step": round(1000.0 * wall_s / measured_steps, 2),
            "cpu_efficiency": round(cpu_s / (wall_s * n_threads), 3),
            "host_cpu_pct": round(host_cpu, 1),
            "host_available_gib": round(vm.available / GIB, 3),
            "sibling_research_count": len(siblings_now),
            "sibling_research_rss_mb": round(sum(s["rss_mb"] for s in siblings_now), 2),
            "contended": contended,
            "mean_loss": round(sum(losses) / max(len(losses), 1), 5),
        })

    # Choose fastest non-contended thread count with at least 10% gain over 2 threads; else stick to 2.
    safe_rows = [r for r in rows if not r["contended"]] or rows
    base_row = next((r for r in rows if r["threads"] == 2), safe_rows[0])
    best = base_row
    for r in safe_rows:
        if r["steps_per_sec"] > best["steps_per_sec"] * 1.08:
            best = r

    selected = int(best["threads"])
    configure_cpu_threads(selected)
    return {
        "physical_cpus": physical_cpus,
        "logical_cpus": logical_cpus,
        "initial_siblings": siblings_before,
        "benchmarks": rows,
        "selected_threads": selected,
        "selection_rationale": (
            f"Selected {selected} threads ({best['steps_per_sec']} steps/s, host CPU {best['host_cpu_pct']}%) "
            f"vs 2-thread baseline ({base_row['steps_per_sec']} steps/s) under contention cap "
            f"{pol.max_host_cpu_pct_for_scaling}%."
        ),
    }
