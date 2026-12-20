"""Compact per-root records, paired summaries and optional kernel replay."""
from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import subprocess
import tempfile

from .horn import generate, lean_theorem, signature, teacher


def records(cases, results):
    for i, case in enumerate(cases):
        sizes = teacher(case.graph)
        proofs = []
        outcomes = {}
        for (arm, budget, seed), runs in sorted(results.items()):
            first, used, path = runs[i]
            if path and path not in proofs:
                proofs.append(path)
            outcomes[f"{arm}/{budget}/{seed}"] = [
                first, int(math.isfinite(sizes[first])), used, proofs.index(path) if path else None
            ]
        yield dict(root=case.root, depth=case.depth, graph=signature(case.graph),
                   shortest=min(sizes[j] for j in case.graph.producers()[case.graph.goal]),
                   cap=case.cap, ldt_checks=case.checks,
                   removed=len(case.graph.rules) - len(case.active),
                   proofs=proofs, outcomes=outcomes)


def summarize(rows, out: Path):
    """Aggregate by fit and by root. The same case is never counted as a new seed."""
    by_key = {}
    for row in rows:
        for key, (_, live, used, proof) in row["outcomes"].items():
            arm, budget, seed = key.split("/")
            group = (row["depth"], int(budget), arm, int(seed))
            stats = by_key.setdefault(group, [0, 0, 0, 0])
            stats[0] += 1
            stats[1] += proof is not None
            stats[2] += live
            stats[3] += used
    with (out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["depth", "passes", "arm", "seed", "roots", "solved", "live_top1",
                         "capped_expansions_total"])
        for key, counts in sorted(by_key.items()):
            writer.writerow([*key, *counts])


def comparisons(rows, out):
    """Pair within a root and seed, then average seeds before counting wins."""
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["depth", "passes", "arm", "control", "solved_pct", "control_pct",
                         "delta_pp", "roots_better", "roots_worse", "roots_tied"])
        for depth in sorted({r["depth"] for r in rows}):
            group = [r for r in rows if r["depth"] == depth]
            rates = {}
            for key in group[0]["outcomes"]:
                arm, budget, seed = key.split("/")
                if budget != "0":
                    rates.setdefault((int(budget), arm), {})[seed] = [
                        int(r["outcomes"][key][-1] is not None) for r in group
                    ]
            for (budget, arm), per_seed in sorted(rates.items()):
                names = arm.split("+")
                refs = {"plain", *("+".join(n for n in names if n != drop) for drop in names)}
                if "rlt" in names:
                    refs.add(arm.replace("rlt", "damping"))
                for ref in sorted(refs - {arm}):
                    if (budget, ref) not in rates:
                        continue
                    baseline = rates[budget, ref]
                    a = [mean(v) for v in zip(*per_seed.values())]
                    b = [mean(v) for v in zip(*(baseline[s] for s in per_seed))]
                    wins = sum(x > y for x, y in zip(a, b))
                    losses = sum(x < y for x, y in zip(a, b))
                    writer.writerow([depth, budget, arm, ref, mean(a)*100, mean(b)*100,
                                     (mean(a)-mean(b))*100, wins, losses, len(group)-wins-losses])


def save(rows, out):
    summarize(rows, out)
    comparisons(rows, out)
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode()
    (out / "outcomes.jsonl.gz").write_bytes(gzip.compress(data, mtime=0))
    return hashlib.sha256(data).hexdigest()


def load(out):
    with gzip.open(Path(out) / "outcomes.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def certify(rows, lean: str):
    """Check each distinct successful (root, path) in Lean once, in bounded chunks."""
    source_hash = hashlib.sha256()
    count = 0
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "Proofs.lean"
        for start in range(0, len(rows), 64):
            terms = []
            for row in rows[start:start + 64]:
                graph = generate(row["root"], row["depth"])
                if signature(graph) != row["graph"]:
                    raise ValueError("graph regeneration drift")
                for path in row["proofs"]:
                    terms.append(lean_theorem(graph, tuple(path), count))
                    count += 1
            if terms:
                data = ("set_option linter.unusedVariables false\n" + "".join(terms)).encode()
                source.write_bytes(data)
                source_hash.update(data)
                subprocess.run([lean, "-j1", str(source)], check=True)
    return dict(version=subprocess.check_output([lean, "--version"], text=True).strip(),
                unique_proofs=count, source_sha256=source_hash.hexdigest())
