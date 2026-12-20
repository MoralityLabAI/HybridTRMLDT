"""Run a two-round, CPU-only skill infusion experiment. Lean 4 is required."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import subprocess
import threading
import time

import torch

from research_gym.loop_gym import horn, report
from research_gym.loop_gym.__main__ import sample_rss
from .loop import Settings, run_seed


def replay_rows(results):
    proofs = {}
    for result in results:
        for rows in result["evaluations"].values():
            for r in rows:
                key = (r["root"], r["depth"])
                paths = proofs.setdefault(key, [])
                if r["path"] and r["path"] not in paths:
                    paths.append(r["path"])
    return [dict(root=root, depth=d, graph=horn.signature(horn.generate(root, d)), proofs=paths)
            for (root, d), paths in proofs.items()]


def run(cfg, out, workers, lean):
    if not 1 <= workers <= len(cfg.seeds):
        raise ValueError("choose between one and len(seeds) workers")
    version = subprocess.check_output([lean, "--version"], text=True).strip()
    out.mkdir(parents=True)
    start = time.perf_counter()
    here = Path(__file__).parent
    files = [p for p in here.iterdir() if p.suffix in (".lean", ".py")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}
    plan = dict(config=asdict(cfg), workers=workers, hashes=hashes, lean=version,
                torch=torch.__version__, python=platform.python_version())
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    stats = {}
    stop = threading.Event()
    monitor = threading.Thread(target=sample_rss, args=(stop, stats), daemon=True)
    monitor.start()
    try:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_seed, cfg, seed, lean, out) for seed in cfg.seeds]
            results = [job.result() for job in jobs]
        raw = json.dumps(results, separators=(",", ":"), allow_nan=False).encode()
        (out / "records.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        stats["records_sha256"] = hashlib.sha256(raw).hexdigest()
        stats["evaluation"] = report.certify(replay_rows(results), lean)
    finally:
        stop.set()
        monitor.join()
    stats.update(wall_s=time.perf_counter() - start, promotion_authorized=False)
    (out / "run.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=1)
    cli.add_argument("--lean", default="lean")
    cli.add_argument("--seeds", type=int, nargs="+", default=Settings.seeds)
    cli.add_argument("--namespace", default=Settings.namespace)
    cli.add_argument("--smoke", action="store_true", help="small implementation check on separate roots")
    args = cli.parse_args()
    if args.smoke:
        cfg = Settings(namespace=args.namespace + "-smoke", seeds=(103,), steps=80, train=256,
                       calibration=20, proposals=48, pairs=3, evaluation=8)
    else:
        cfg = Settings(namespace=args.namespace, seeds=tuple(args.seeds))
    run(cfg, args.out, args.workers, args.lean)


if __name__ == "__main__":
    main()
