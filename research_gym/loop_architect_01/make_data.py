"""Write the disjoint train / accept / test partitions as JSONL (with a digest manifest)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from . import gym as G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train", type=int, default=40)
    ap.add_argument("--accept", type=int, default=3)
    ap.add_argument("--test", type=int, default=6)
    a = ap.parse_args()
    parts = G.build_partitions(a.train, a.accept, a.test)
    a.out.mkdir(parents=True, exist_ok=True)
    man = {"families": list(G.FAMILIES), "heldout_families": list(G.HELDOUT_FAMILIES), "counts": {}, "sha256": {}}
    for name, tasks in parts.items():
        p = a.out / f"{name}.jsonl"
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for t in tasks:
                f.write(json.dumps(t.to_dict(), sort_keys=True) + "\n")
        man["counts"][name] = len(tasks)
        man["sha256"][name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(man["counts"]))


if __name__ == "__main__":
    main()
