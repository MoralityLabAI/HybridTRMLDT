"""Merge bonsai_goblin_base, bonsai_goblin_learned, and inky_teacher into runs/bonsai_goblin."""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
OUT = RUNS / "bonsai_goblin"
OUT.mkdir(parents=True, exist_ok=True)


def load_json(p: Path, default):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


def main() -> int:
    rows = []
    manifest_by_id = {}
    for sub in ("bonsai_goblin_base", "bonsai_goblin_learned", "inky_teacher"):
        d = RUNS / sub
        rows.extend(load_json(d / "receipts.json", []))
        for m in load_json(d / "models_manifest.json", []):
            manifest_by_id[m["id"]] = m

    # Summary table (failure-inclusive)
    summary = {}
    for r in rows:
        key = f"{r['model']}|{r['arm']}|{r['budget']}"
        s = summary.setdefault(key, {
            "model": r["model"], "arm": r["arm"], "budget": r["budget"],
            "n": 0, "accepted": 0, "total_tokens": 0, "packet_tokens": 0,
        })
        s["n"] += 1
        s["accepted"] += int(r["accepted"])
        s["total_tokens"] += r["total_tokens"]
        s["packet_tokens"] += r["packet_tokens"]
    for s in summary.values():
        s["success_rate"] = round(s["accepted"] / s["n"], 4) if s["n"] else 0.0
        s["cost_per_accept"] = round(s["total_tokens"] / s["accepted"], 1) if s["accepted"] else None

    # SFT & DPO from verified traces across all three runs
    traces = []
    for sub in ("bonsai_goblin_base", "bonsai_goblin_learned"):
        p = RUNS / sub / "bonsai_native_sft.jsonl"
        if p.exists():
            traces.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
    inky_tr = RUNS / "inky_teacher" / "traces.jsonl"
    if inky_tr.exists():
        traces.extend(json.loads(l) for l in inky_tr.read_text(encoding="utf-8").splitlines() if l.strip())

    sft_rows = [t for t in traces if t.get("accepted")]
    by_root: dict[str, list[dict]] = {}
    for t in traces:
        by_root.setdefault(t["root"], []).append(t)
    dpo_rows = []
    for root, group in by_root.items():
        wins = sorted([g for g in group if g.get("accepted")], key=lambda x: x["total_tokens"])
        losses = [g for g in group if not g.get("accepted")]
        if wins and losses:
            dpo_rows.append({"root": root, "prompt": wins[0]["messages"][:-1], "chosen": [wins[0]["messages"][-1]], "rejected": [losses[0]["messages"][-1]]})
        elif len(wins) >= 2 and wins[0]["total_tokens"] < wins[-1]["total_tokens"]:
            dpo_rows.append({"root": root, "prompt": wins[0]["messages"][:-1], "chosen": [wins[0]["messages"][-1]], "rejected": [wins[-1]["messages"][-1]]})

    (OUT / "models_manifest.json").write_text(json.dumps(list(manifest_by_id.values()), indent=2) + "\n", encoding="utf-8")
    (OUT / "receipts.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(list(summary.values()), indent=2) + "\n", encoding="utf-8")
    with (OUT / "bonsai_native_sft.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")
    with (OUT / "bonsai_native_dpo.jsonl").open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row) + "\n")

    print(f"Merged: {len(rows)} eval runs, {len(sft_rows)} verified SFT traces, {len(dpo_rows)} DPO pairs")
    for s in sorted(summary.values(), key=lambda x: (x["model"], x["arm"], x["budget"])):
        print(f"  {s['model']:12s} {s['arm']:8s} @{s['budget']:4d}: {s['accepted']}/{s['n']} ({s['success_rate']:.3f}) cost/acc={s['cost_per_accept']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
