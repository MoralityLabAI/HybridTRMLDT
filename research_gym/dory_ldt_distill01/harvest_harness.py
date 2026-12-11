"""Supervised live Dory harvest runner combining dory_server.py with gym.py / noncanonical_gym.py.

Intended to be launched under VRAMorama + thermal_supervisor.py. Starts the pinned
localhost Dory server, runs the unmodified harvest CLI against http://127.0.0.1:8080,
records live server telemetry & heartbeat updates, and computes complete harvest metrics.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

LOCAL_Q4_GGUF = r"C:\Users\patri\Documents\Codex\2026-11-28\get-dor\outputs\Dory1.0-4B-Q4_K_M.gguf"
LOCAL_Q4_SHA256 = "7c70b0d949722201a5af6bc42c1d2552a300901d93d194f13c3fe1fb1cea3cab"
PINNED_REV = "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"


def wait_for_health(url: str, timeout_s: float = 180.0) -> dict[str, Any]:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with urlopen(url.rstrip("/") + "/health", timeout=5) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except (URLError, OSError, ValueError):
            time.sleep(1.0)
    raise TimeoutError(f"Dory server at {url} did not become healthy within {timeout_s}s")


def _write_json_atomic(path: Path, obj: dict[str, Any]) -> None:
    payload = json.dumps(obj) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    for _ in range(5):
        try:
            tmp.write_text(payload, encoding="utf-8")
            tmp.replace(path)
            return
        except OSError:
            time.sleep(0.05)


def fetch_health(url: str) -> dict[str, Any] | None:
    try:
        with urlopen(url.rstrip("/") + "/health", timeout=5) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (URLError, OSError, ValueError):
        return None


def summarize_phase_c_harvest(roster_path: Path, harvest_path: Path) -> dict[str, Any]:
    rows = json.loads(roster_path.read_text(encoding="utf-8"))
    train = {r["id"]: r for r in rows if r["split"] == "train"}
    recs = [json.loads(ln) for ln in harvest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    by_id: dict[str, list[dict[str, Any]]] = {}
    for rec in recs:
        by_id.setdefault(rec["id"], []).append(rec)

    accepted = 0
    attempt0_accepted = 0
    repair_attempted = 0
    repair_succeeded = 0
    answer_correct_final = 0
    reject_reasons: Counter[str] = Counter()
    by_family: dict[str, dict[str, int]] = {}
    by_depth: dict[int, dict[str, int]] = {}

    prompt_tokens = 0
    gen_tokens = 0
    inference_s = 0.0
    tps_samples: list[float] = []
    gpu_used_samples: list[float] = []
    temp_samples: list[float] = []

    for rec in recs:
        u = rec.get("usage", {})
        t = rec.get("timings", {})
        prompt_tokens += int(u.get("prompt_tokens", 0))
        gen_tokens += int(u.get("completion_tokens", 0))
        inference_s += float(rec.get("seconds", 0.0))
        if isinstance(t.get("predicted_per_second"), (int, float)):
            tps_samples.append(float(t["predicted_per_second"]))
        if isinstance(t.get("gpu_used_mib"), (int, float)):
            gpu_used_samples.append(float(t["gpu_used_mib"]))
        if isinstance(t.get("temp_c"), (int, float)):
            temp_samples.append(float(t["temp_c"]))

    accepted_worlds: set[str] = set()
    accepted_families: set[str] = set()
    for rid, attempts in by_id.items():
        r = train[rid]
        fam = r["family"]
        dep = int(r["depth"])
        fstat = by_family.setdefault(fam, {"total": 0, "accepted": 0, "attempt0_ok": 0, "repaired": 0, "answer_ok": 0})
        dstat = by_depth.setdefault(dep, {"total": 0, "accepted": 0, "answer_ok": 0})
        fstat["total"] += 1
        dstat["total"] += 1

        att0 = attempts[0]
        v0 = att0.get("verification", {})
        final_v = attempts[-1].get("verification", {})
        if v0.get("valid"):
            accepted += 1
            attempt0_accepted += 1
            fstat["accepted"] += 1
            fstat["attempt0_ok"] += 1
            dstat["accepted"] += 1
            accepted_worlds.add(r["world"])
            accepted_families.add(fam)
        else:
            if len(attempts) > 1:
                repair_attempted += 1
                v1 = attempts[1].get("verification", {})
                if v1.get("valid"):
                    accepted += 1
                    repair_succeeded += 1
                    fstat["accepted"] += 1
                    fstat["repaired"] += 1
                    dstat["accepted"] += 1
                    accepted_worlds.add(r["world"])
                    accepted_families.add(fam)
                else:
                    reject_reasons[str(v1.get("reason", "error"))] += 1
            else:
                reject_reasons[str(v0.get("reason", "error"))] += 1
        if final_v.get("answer_correct"):
            answer_correct_final += 1
            fstat["answer_ok"] += 1
            dstat["answer_ok"] += 1

    n_queries = len(by_id)
    minutes = max(inference_s / 60.0, 1e-6)
    return {
        "train_queries_total": len(train),
        "train_queries_attempted": n_queries,
        "total_requests": len(recs),
        "accepted": accepted,
        "exact_certificate_accuracy": round(accepted / max(1, n_queries), 4),
        "attempt0_accepted": attempt0_accepted,
        "attempt0_accuracy": round(attempt0_accepted / max(1, n_queries), 4),
        "answer_correct_final": answer_correct_final,
        "answer_accuracy_final": round(answer_correct_final / max(1, n_queries), 4),
        "repair_attempted": repair_attempted,
        "repair_succeeded": repair_succeeded,
        "repair_success_rate": round(repair_succeeded / max(1, repair_attempted), 4) if repair_attempted else 0.0,
        "accepted_worlds": len(accepted_worlds),
        "accepted_families": sorted(accepted_families),
        "accepted_traces_per_minute": round(accepted / minutes, 3),
        "rejection_reasons_final": dict(reject_reasons),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": gen_tokens,
        "mean_generated_tokens_per_request": round(gen_tokens / max(1, len(recs)), 2),
        "total_request_wall_s": round(inference_s, 3),
        "effective_tok_per_s": round(gen_tokens / max(inference_s, 1e-6), 3),
        "mean_reported_tok_per_s": round(sum(tps_samples) / len(tps_samples), 3) if tps_samples else None,
        "peak_gpu_used_mib": max(gpu_used_samples) if gpu_used_samples else None,
        "peak_temp_c": max(temp_samples) if temp_samples else None,
        "by_family": by_family,
        "by_depth": {str(k): v for k, v in sorted(by_depth.items())},
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("canonical", "noncanonical"), default="canonical")
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--loops", type=int, choices=(1, 2, 4), required=True)
    p.add_argument("--cache", choices=("per_loop", "last_loop"), default="per_loop")
    p.add_argument("--ctx-size", type=int, default=1024)
    p.add_argument("--reasoning", choices=("off", "on", "efficient"), default="off")
    p.add_argument("--system-prompt", default="")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--max-seconds", type=int, default=1800)
    p.add_argument("--thermal-pause-c", type=float, default=90.0)
    p.add_argument("--thermal-resume-c", type=float, default=87.0)
    p.add_argument("--thermal-max-wait-s", type=float, default=8.0)
    p.add_argument("--heartbeat", type=Path, default=None)
    p.add_argument("--progress-file", type=Path, default=None)
    p.add_argument("--gguf", type=Path, default=Path(LOCAL_Q4_GGUF))
    p.add_argument("--sha256", default=LOCAL_Q4_SHA256)
    a = p.parse_args()

    here = Path(__file__).resolve().parent
    url = f"http://127.0.0.1:{a.port}"
    ready_file = a.server_log.with_suffix(".ready.json")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.server_log.parent.mkdir(parents=True, exist_ok=True)

    srv_cmd = [
        sys.executable,
        str(here / "dory_server.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(a.port),
        "--loops",
        str(a.loops),
        "--ctx-size",
        str(a.ctx_size),
        "--reasoning",
        a.reasoning,
        "--system-prompt",
        a.system_prompt,
        "--server-log",
        str(a.server_log),
        "--ready-file",
        str(ready_file),
        "--thermal-pause-c",
        str(a.thermal_pause_c),
        "--thermal-resume-c",
        str(a.thermal_resume_c),
        "--thermal-max-wait-s",
        str(a.thermal_max_wait_s),
    ]

    t0 = time.monotonic()
    srv_proc = subprocess.Popen(srv_cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        startup_health = wait_for_health(url, timeout_s=240.0)
        if a.heartbeat:
            _write_json_atomic(a.heartbeat, {"stage": "server_ready", "loops": a.loops, "ts": time.time()})

        target_script = here / ("gym.py" if a.mode == "canonical" else "noncanonical_gym.py")
        harv_cmd = [
            sys.executable,
            str(target_script),
            "harvest",
            "--roster",
            str(a.roster),
            "--out",
            str(a.out),
            "--url",
            url,
            "--gguf",
            str(a.gguf),
            "--sha256",
            a.sha256,
            "--server-log",
            str(a.server_log),
            "--runtime-revision",
            PINNED_REV,
            "--loops",
            str(a.loops),
            "--cache",
            a.cache,
            "--max-seconds",
            str(a.max_seconds),
            "--max-tokens",
            str(a.max_tokens),
        ]
        harv_proc = subprocess.Popen(harv_cmd)
        prog_target = a.progress_file or a.heartbeat
        while harv_proc.poll() is None:
            if prog_target:
                h = fetch_health(url) or {}
                lines = 0
                if a.out.exists():
                    lines = sum(1 for _ in a.out.open("rb"))
                _write_json_atomic(
                    prog_target,
                    {"stage": "harvesting", "loops": a.loops, "records": lines, "server_stats": h.get("stats", {})},
                )
            time.sleep(3.0)
        rc = harv_proc.returncode
        end_health = fetch_health(url) or {}
        wall_total = time.monotonic() - t0
        if rc != 0:
            raise RuntimeError(f"Harvest exited with code {rc}")

        ready_meta = json.loads(ready_file.read_text(encoding="utf-8")) if ready_file.exists() else {}
        if a.mode == "canonical":
            metrics = summarize_phase_c_harvest(a.roster, a.out)
        else:
            metrics = json.loads(a.out.with_suffix(".summary.json").read_text(encoding="utf-8"))
        full_report = {
            "mode": a.mode,
            "loops": a.loops,
            "cache": a.cache,
            "reasoning": a.reasoning,
            "ctx_size": a.ctx_size,
            "max_tokens": a.max_tokens,
            "total_wall_s": round(wall_total, 3),
            "startup": ready_meta,
            "startup_health": startup_health,
            "end_health": end_health,
            "metrics": metrics,
        }
        metrics_path = a.out.with_suffix(".metrics.json")
        metrics_path.write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(full_report, indent=2), flush=True)
        return 0
    finally:
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            srv_proc.kill()
            srv_proc.wait(timeout=10)


if __name__ == "__main__":
    raise SystemExit(main())
