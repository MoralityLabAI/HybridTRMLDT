"""Tables for LOOP-ARCHITECT-01 from the ledger, rollouts and final evaluation receipts."""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


def rows(path: Path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()] if path.exists() else []


def exact_mcnemar(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def render(train: Path) -> str:
    led = rows(train / "ledger.jsonl")
    out = ["### Generations (paired greedy evaluation on the 36-task acceptance partition)", "",
           "| gen | datums | frontier tasks | rollouts correct | predecessor | candidate | pred correct | cand correct | pred tokens | cand tokens | accepted |",
           "|---:|---:|---:|---|---|---|---:|---:|---:|---:|---|"]
    gens = {r["body"]["generation"]: r["body"] for r in led if r["kind"] == "generation_done"}
    decs = {r["body"]["generation"]: r["body"] for r in led if r["kind"] == "decision"}
    for g in sorted(gens):
        gd, dc = gens[g], decs.get(g, {})
        ro = rows(train / f"rollouts_g{g}.jsonl")
        out.append(f"| {g} | {gd.get('datums', '—')} | {gd.get('frontier_tasks', '—')} | "
                   f"{sum(r['correct'] for r in ro)}/{len(ro)} | {dc.get('predecessor', '—')} | {dc.get('candidate', '—')} | "
                   f"{dc.get('pred_correct', '—')} | {dc.get('cand_correct', '—')} | {dc.get('pred_tokens', '—')} | "
                   f"{dc.get('cand_tokens', '—')} | {dc.get('accepted', gd.get('reason', '—'))} |")
    errs = [r["body"] for r in led if r["kind"] == "train_error"]
    if errs:
        out += ["", f"Training request errors (retried): {errs}"]
    final = train / "final_summary.json"
    if final.exists():
        f = json.loads(final.read_text(encoding="utf-8"))
        base = rows(train / "test_base.jsonl")
        head = rows(train / f"test_{f['head']}.jsonl") if f["head"] != "base" else base
        bi = {r["task_id"]: r for r in base}
        out += ["", f"### Sealed test partition (greedy, {f['paired']['n']} tasks; head `{f['head']}`)", "",
                "| family | base correct | adapter correct | base mean tokens | adapter mean tokens |", "|---|---:|---:|---:|---:|"]
        for fam in sorted(f["base"]):
            b, a = f["base"][fam], f["adapter"][fam]
            mark = " (held out)" if fam == "quotient_check" else ""
            out.append(f"| {fam}{mark} | {b['correct']}/{b['n']} | {a['correct']}/{a['n']} | {b['mean_tokens']} | {a['mean_tokens']} |")
        bc = sum(r["correct"] for r in base)
        ac = sum(r["correct"] for r in head)
        bt = sum(r["completion_tokens"] for r in base)
        at = sum(r["completion_tokens"] for r in head)
        p = f["paired"]
        out += ["", f"Total: base {bc}/{p['n']}, adapter {ac}/{p['n']}; discordant base-only {p['base_only']}, "
                f"adapter-only {p['adapter_only']}, exact McNemar p = {exact_mcnemar(p['base_only'], p['adapter_only']):.3f}. "
                f"Completion tokens: base {bt:,}, adapter {at:,} ({(at - bt) / bt:+.1%}). Successes per 1k tokens: "
                f"base {1000 * bc / bt:.3f}, adapter {1000 * ac / at:.3f}."]
        trained = [r for r in head if r["family"] != "quotient_check"]
        held = [r for r in head if r["family"] == "quotient_check"]
        hb = [bi[r["task_id"]] for r in held]
        out.append(f"Held-out family quotient_check: base {sum(r['correct'] for r in hb)}/{len(hb)}, "
                   f"adapter {sum(r['correct'] for r in held)}/{len(held)}; incomplete answers base "
                   f"{sum(not r['completed'] for r in base)}, adapter {sum(not r['completed'] for r in head)}.")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    md = render(a.train)
    if a.out:
        a.out.write_text(md + "\n", encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
