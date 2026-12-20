"""Recompute the development study's invariants and emit an EvalMath pilot."""
from __future__ import annotations

import argparse
from fractions import Fraction
import gzip
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from research_gym.loop_gym import horn, report, study


def audit(out: Path):
    plan = json.loads((out / "plan.json").read_text())
    stats = json.loads((out / "run.json").read_text())
    cfg = study.Config(**plan["config"])
    raw = gzip.decompress((out / "outcomes.jsonl.gz").read_bytes())
    assert stats["outcomes_sha256"] == hashlib.sha256(raw).hexdigest()
    for name, digest in plan["code_sha256"].items():
        assert hashlib.sha256(Path(study.__file__).with_name(name).read_bytes()).hexdigest() == digest
    rows = report.load(out)
    _, cases = study.dataset(cfg)
    assert len(rows) == len(cases)
    fits = {(s, *study.fit_key(a)) for s in cfg.seeds for a in cfg.arms}
    assert fits == {(r["seed"], r["molt"], r["feedback"]) for r in stats["fits"]}
    expected = {f"{a}/{k}/{s}" for a in cfg.arms for k in cfg.budgets for s in cfg.seeds}
    expected.update(("random/0/0", "random+ldt/0/0"))
    successes = unique = 0
    pilot = []
    for row, case in zip(rows, cases):
        g = case.graph
        assert (row["root"], row["depth"], row["graph"]) == (case.root, case.depth, horn.signature(g))
        assert row["ldt_checks"] == case.checks and row["removed"] == len(g.rules) - len(case.active)
        sizes = horn.teacher(g)
        assert row["shortest"] == min(sizes[j] for j in g.producers()[g.goal])
        assert row["outcomes"].keys() == expected
        assert len(set(map(tuple, row["proofs"]))) == len(row["proofs"])
        for path in row["proofs"]:
            horn.proof_term(g, path)
        unique += len(row["proofs"])
        used_ids = set()
        for key, (first, live, spent, proof) in row["outcomes"].items():
            assert first in g.producers()[g.goal] and bool(live) == math.isfinite(sizes[first])
            assert row["cap"] == case.cap and 0 < spent <= case.cap
            if "ldt" in key:
                assert first in case.active
            if proof is None:
                assert spent == case.cap
            else:
                successes += 1
                used_ids.add(proof)
                path = row["proofs"][proof]
                assert row["shortest"] <= len(path) <= spent
                if "ldt" in key:
                    assert set(path) <= case.active
        assert used_ids == set(range(len(row["proofs"])))
        if out.name == "cpu" and case.depth == 7:
            def rate(arm):
                ok = sum(row["outcomes"][f"{arm}/6/{s}"][-1] is not None for s in cfg.seeds)
                return Fraction(ok, len(cfg.seeds))
            baseline = rate("molt+ldt")
            pilot.append(dict(unit_id=case.root, paired_effect=str(rate(study.PRIMARY) - baseline),
                              sham_effects=[str(rate(study.SHAM) - baseline)]))
    if "lean" in stats:
        assert unique == stats["lean"]["unique_proofs"]
    with TemporaryDirectory() as tmp:
        report.summarize(rows, Path(tmp))
        report.comparisons(rows, Path(tmp))
        for name in ("metrics.csv", "paired.csv"):
            assert (Path(tmp) / name).read_bytes() == (out / name).read_bytes()
    print(f"{len(rows)} roots, {len(expected)*len(rows)} outcomes, {successes} successful, "
          f"{unique} distinct proof terms")
    if not pilot:
        return None
    return dict(schema_version=1, experiment_id="loop01-cgrt-molt-ldt",
                independent_unit="generated depth-7 development root conditional on these fits",
                alpha="0.05", scientific_min_effect="0.05", target_effect="0.10",
                measurement_resolution=str(Fraction(1, len(pilot))), sham_quantile="0.95",
                sham_confidence="0.95", planned_comparisons=15, confirm_units_planned=len(pilot),
                pilot_from_development_only=True, heldout_sealed=False, units_independent=True,
                pilot=pilot)


def audit_followup(study_dir: Path):
    first, second = study_dir / "cpu", study_dir / "followup"
    audit(second)

    def weights(path):
        fits = json.loads((path / "run.json").read_text())["fits"]
        return {(f["seed"], f["molt"], f["feedback"]): f["weights_sha256"] for f in fits}

    baseline = weights(first)
    reruns = weights(second)
    assert all(baseline[k] == digest for k, digest in reruns.items())
    overlap = 0
    for a, b in zip(report.load(first), report.load(second), strict=True):
        assert a["root"] == b["root"] and a["graph"] == b["graph"]
        for key in a["outcomes"].keys() & b["outcomes"].keys():
            if "ldt" in key:
                continue

            def resolved(row):
                choice, live, used, proof = row["outcomes"][key]
                return choice, live, used, None if proof is None else row["proofs"][proof]

            assert resolved(a) == resolved(b)
            overlap += 1
    assert overlap == 1024 * (3 * 2 * 4 + 1)
    print(f"{len(reruns)} matching fits, {overlap} identical no-LDT outcomes including random")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    study_dir = Path(__file__).parent
    pilot = audit(study_dir / "cpu")
    audit_followup(study_dir)
    if args.pilot:
        args.pilot.write_text(json.dumps(pilot, indent=2) + "\n")
