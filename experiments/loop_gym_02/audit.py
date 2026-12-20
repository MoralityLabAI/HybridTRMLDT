"""Replay the development study's certificates and aggregate paired outcomes."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path

from research_gym.loop_gym import horn, report
from research_gym.skill_infusion import curate, loop, probe, skill
from research_gym.skill_infusion.__main__ import replay_rows


def audit(out, lean=None):
    plan = json.loads((out / "plan.json").read_text())
    for name, digest in plan["hashes"].items():
        assert hashlib.sha256(Path(loop.__file__).with_name(name).read_bytes()).hexdigest() == digest
    cfg = loop.Settings(**plan["config"])
    receipt = json.loads((out / "run.json").read_text())
    raw = gzip.decompress((out / "records.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == receipt["records_sha256"]
    runs = json.loads(raw)
    assert [r["seed"] for r in runs] == cfg.seeds
    data = loop.dataset(cfg)
    seen = set()
    for run in runs:
        previous = {a: run["base"] for a in loop.ARMS}
        for epoch in (1, 2):
            rows = data[f"round{epoch}"]
            cases = dict(rows)
            logs = [rec for rec in run["rounds"] if rec["epoch"] == epoch]
            assert [rec["arm"] for rec in logs] == list(loop.ARMS)
            limit = min(cfg.pairs, *(rec["eligible"] for rec in logs))
            batches = []
            for rec in logs:
                arm = rec["arm"]
                assert previous[arm] == rec["before"]
                previous[arm] = rec["after"]
                assert rec["relative_write"] <= probe.RADIUS + 1e-6
                assert [a["root"] for a in rec["attempts"]] == list(cases)
                candidates = [r for r in rec["attempts"]
                              if r["status"] == "contrast" or (arm == "logic" and r["status"] == "weak")]
                assert len(candidates) == rec["eligible"] and len(rec["selected"]) == limit
                batch = []
                for entry, log in zip(rec["selected"], candidates[:limit], strict=True):
                    assert entry["root"] == log["root"]
                    g = cases[entry["root"]]
                    pair = curate.Pair(tuple(entry["path"]), entry["bad"], tuple(entry["world"]),
                                       entry["head"], tuple(entry["readings"]))
                    assert all(type(i) is int for i in (*pair.path, *pair.readings, *pair.world))
                    assert pair.bad == log["bad"] and list(pair.readings) == log["observations"][pair.head]
                    assert arm == "logic" or curate.gap(pair.readings) >= 14
                    active, checks = curate.cut(g, pair.bad)
                    assert pair.bad not in active and checks == log["checks"]
                    assert set(pair.path) <= active and len(pair.path) <= log["expansions"] <= 3*loop.DEPTH
                    assert set(pair.world) == {g.rules[j].head for j in active}
                    assert math.isinf(horn.teacher(g)[pair.bad])
                    batch.append((g, pair))
                    seen.add((entry["root"], pair.path, pair.bad))
                batches.append((batch, arm != "logic"))
            source = curate.certificate_source(batches)
            digest = hashlib.sha256(source.encode()).hexdigest()
            assert {r["certificate"] for r in logs} == {digest}
            if lean:
                assert curate.certify(batches, lean) == digest
        bundle = out / f"visit-{run['seed']}.npz"
        assert probe.weights_id(skill.load(bundle)) == run["base"]
        assert probe.weights_id(skill.load(bundle, enable=True)) == previous["visit"]
        assert set(run["evaluations"]) == set(loop.ARMS) | {"base"}
        for name, rows in run["evaluations"].items():
            for record, (root, graph) in zip(rows, data["short"]+data["deep"], strict=True):
                assert record["root"] == root
                assert record["depth"] == (4 if "/short/" in root else 7)
                assert len(record["path"]) <= record["expansions"] <= 2*record["depth"]+1
                if record["path"]:
                    horn.proof_term(graph, record["path"])
        for name in ("base", "visit"):
            net = skill.load(bundle, enable=name == "visit")
            fresh = loop.evaluate(net, data["short"], 4) + loop.evaluate(net, data["deep"], 7)
            assert json.loads(json.dumps(fresh)) == run["evaluations"][name]
    terms = replay_rows(runs)
    assert sum(len(t["proofs"]) for t in terms) == receipt["evaluation"]["unique_proofs"]
    if lean:
        assert report.certify(terms, lean)["source_sha256"] == receipt["evaluation"]["source_sha256"]
    print(f"{len(seen)} distinct training (root, path, rival) triples, {len(terms)} evaluation roots")
    return runs


def summarize(runs, path):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["seed", "arm", "depth", "roots", "solved", "live", "rescued", "lost",
                         "expansions", "admitted_r1", "admitted_r2", "checks", "curation_expansions"])
        for r in runs:
            base = r["evaluations"]["base"]
            for name, rows in r["evaluations"].items():
                logs = [e for e in r["rounds"] if e["arm"] == name]
                checks = sum(t["checks"] for e in logs for t in e["attempts"])
                search = sum(t["expansions"] for e in logs for t in e["attempts"])
                for d in (4, 7):
                    outcomes = [x for x in rows if x["depth"] == d]
                    hits = [bool(x["path"]) for x in outcomes]
                    deltas = [int(x)-int(bool(y["path"])) for x, y in
                              zip(hits, [x for x in base if x["depth"] == d], strict=True)]
                    writer.writerow([r["seed"], name, d, len(hits), sum(hits),
                                     sum(x["live"] for x in outcomes), deltas.count(1), deltas.count(-1),
                                     sum(x["expansions"] for x in outcomes),
                                     *([e["eligible"] for e in logs] or [0, 0]), checks, search])


def preflight_input(runs):
    pilot = []
    for i, row in enumerate(runs[0]["evaluations"]["base"]):
        if row["depth"] != 7:
            continue

        def effect(arm):
            def solved(r, a):
                return int(bool(r["evaluations"][a][i]["path"]))
            return str(Fraction(sum(solved(r, arm)-solved(r, "scores") for r in runs), len(runs)))

        pilot.append(dict(unit_id=row["root"], paired_effect=effect("visit"),
                          sham_effects=[effect("random_axes")]))
    return dict(schema_version=1, experiment_id="infusion01-visit-scores",
                independent_unit="depth-7 program, conditional on these fitted models",
                alpha="0.05", scientific_min_effect="0.05", target_effect="0.10",
                measurement_resolution=str(Fraction(1, len(pilot))), sham_quantile="0.95",
                sham_confidence="0.95", planned_comparisons=7, confirm_units_planned=len(pilot),
                pilot_from_development_only=True, heldout_sealed=False, units_independent=True, pilot=pilot)


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "cpu")
    parser.add_argument("--lean", help="also recompile the training and evaluation certificates")
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    results = audit(args.out, args.lean)
    if args.csv:
        summarize(results, args.csv)
    if args.pilot:
        args.pilot.write_text(json.dumps(preflight_input(results), indent=2) + "\n")
