"""Train and evaluate a paired CPU panel, or replay a finished panel in Lean."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import threading
import time

import psutil
import torch

from . import report
from .study import ARMS, Config, dataset, run_seed, symbolic


def sample_rss(stop, stats):
    process = psutil.Process()
    while not stop.is_set():
        total = 0
        for p in [process, *process.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        stats["peak_tree_rss_bytes"] = max(stats.get("peak_tree_rss_bytes", 0), total)
        stop.wait(0.1)


def run(cfg: Config, out: Path, workers: int, lean: str | None):
    if workers < 1 or workers > len(cfg.seeds):
        raise ValueError("choose 1 to len(seeds) workers")
    out.mkdir(exist_ok=False, parents=True)
    start = time.perf_counter()
    here = Path(__file__).parent
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(here.glob("*.py"))}
    meta = dict(config=asdict(cfg), code_sha256=code, workers=workers, threads_per_worker=1,
                torch=torch.__version__, python=platform.python_version(), device="cpu", dtype="float32")
    (out / "plan.json").write_text(json.dumps(meta, indent=2) + "\n")
    stats = {}
    stop = threading.Event()
    monitor = threading.Thread(target=sample_rss, args=(stop, stats), daemon=True)
    monitor.start()
    try:
        train, cases = dataset(cfg)
        fits, results = [], {}
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            jobs = [pool.submit(run_seed, cfg, seed, train, cases) for seed in cfg.seeds]
            for job in jobs:
                records, outcomes = job.result()
                fits.extend(records)
                results.update(outcomes)
        for name, values in symbolic(cases).items():
            results[name, 0, 0] = values
        rows = list(report.records(cases, results))
        stats["outcomes_sha256"] = report.save(rows, out)
        stats["fits"] = fits
        stats["study_wall_s"] = time.perf_counter() - start
        if lean:
            stats["lean"] = report.certify(rows, lean)
    finally:
        stop.set()
        monitor.join()
    stats["total_wall_s"] = time.perf_counter() - start
    (out / "run.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"{len(fits)} fits, {len(cases)} development roots. See {out / 'metrics.csv'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new output directory, or existing for --replay")
    parser.add_argument("--lean", help="Lean executable for proof checking")
    parser.add_argument("--replay", action="store_true", help="only check saved proofs with --lean")
    parser.add_argument("--workers", type=int, default=1)
    for name in ("train", "roots", "steps", "batch", "width", "loops", "rounds"):
        parser.add_argument("--" + name, type=int, default=getattr(Config, name))
    for name in ("seeds", "budgets"):
        parser.add_argument("--" + name, type=int, nargs="+", default=getattr(Config, name))
    parser.add_argument("--lr", type=float, default=Config.lr)
    parser.add_argument("--namespace", default=Config.namespace, help="data generation seed prefix")
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = vars(parser.parse_args())
    out, lean, workers = args.pop("out"), args.pop("lean"), args.pop("workers")
    if args.pop("replay"):
        if not lean:
            parser.error("--replay requires --lean")
        print(json.dumps(report.certify(report.load(out), lean), indent=2))
        return
    for field in ("seeds", "arms", "budgets"):
        args[field] = tuple(args[field])
    run(Config(**args), out, workers, lean)


if __name__ == "__main__":
    main()
