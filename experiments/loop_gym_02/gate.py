"""Hold the logic router fixed and change only admission to the first skill update."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import multiprocessing
from pathlib import Path
import time

import torch

from research_gym.loop_gym import horn, report
from research_gym.skill_infusion import curate, loop, probe, skill
from research_gym.skill_infusion.__main__ import replay_rows

HERE = Path(__file__).parent


def holdout(cfg, data):
    used = {horn.signature(g) for rows in data.values() for _, g in rows}
    tests = []
    for depth in (4, 7):
        rows = []
        for i in range(cfg.evaluation):
            root = f"infusion-gate01/d{depth}/{i}"
            graph = horn.generate(root, depth)
            sig = horn.signature(graph)
            assert sig not in used
            used.add(sig)
            rows.append((root, graph))
        tests.append((depth, rows))
    return tests


def run_one(cfg, old, lean):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = old["seed"]
    base = skill.load(HERE / f"cpu/visit-{seed}.npz")
    rec = next(r for r in old["rounds"] if r["arm"] == "logic" and r["epoch"] == 1)
    assert probe.weights_id(base) == rec["before"]
    data = loop.dataset(cfg)
    tests = holdout(cfg, data)
    rows = data["round1"]
    proposals = loop.propose(base, rows, seed)
    choices = [a["bad"] - len(g.rules) + 3 for a, (_, g) in zip(rec["attempts"], rows, strict=True)]
    results = loop.check(rows, proposals, choices)
    assert [log for _, log in results] == rec["attempts"]
    batches = {}
    for policy in ("logic", "gate"):
        ids = [i for i, (pair, r) in enumerate(results)
               if pair and (policy == "logic" or r["status"] == "contrast")]
        assert len(ids) >= cfg.pairs
        batches[policy] = ids[:cfg.pairs]
    training = {a: [(rows[i][1], results[i][0]) for i in ids] for a, ids in batches.items()}
    digest = curate.certify([(batch, arm == "gate") for arm, batch in training.items()], lean)
    evaluations, hashes = {}, {}
    for arm in ("base", "logic", "gate"):
        net = base
        if arm != "base":
            a = skill.infuse(base, torch.zeros(loop.WIDTH, 4), training[arm])
            net = skill.apply(base, a)
        hashes[arm] = probe.weights_id(net)
        evaluations[arm] = [r for d, cohort in tests for r in loop.evaluate(net, cohort, d)]
    assert hashes["logic"] == rec["after"]
    return dict(seed=seed, indices=batches, certificate=digest, weights=hashes, evaluations=evaluations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lean", default="lean")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    start = time.perf_counter()
    cfg = loop.Settings(**json.loads((HERE / "cpu/plan.json").read_text())["config"])
    raw = gzip.decompress((HERE / "cpu/records.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == json.loads((HERE / "cpu/run.json").read_text())["records_sha256"]
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(run_one, cfg, r, args.lean) for r in json.loads(raw)]
        results = [job.result() for job in jobs]
    raw = json.dumps(results, separators=(",", ":")).encode()
    (args.out / "records.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = dict(evaluation=report.certify(replay_rows(results), args.lean),
                   wall_s=time.perf_counter() - start, records_sha256=hashlib.sha256(raw).hexdigest())
    (args.out / "run.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
