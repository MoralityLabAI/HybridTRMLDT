"""MANDREL-03: development-only, calibrated dense-to-TRM retrieval cascade.

Reuses the MANDREL-02 frontier environment and native MCP-02 RouterPolicy.
The gate only sees public scores and its remaining local compute allowance.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

from MCP.mcp02.textutil import digest
from MCP.pocketgoblin_bench.mandrel_memory import config
from MCP.pocketgoblin_bench.mandrel_frontier import (
    BUDGET, Env, dataset, evaluate, make_world,
)

TRAIN, CAL, DEV = 2026120730, 2026120731, 2026120732
SEEDS = (7, 19, 91)
TOP_K = 3
TRM_CANDIDATE_CAP = 9
CAL_FLOP_FRACTION = .25
QUANTILES = (0., .2, .4, .6, .8, 1.)
RANDOM_PROBS = (0., .25, .5, .75, 1.)


def rank(scores):
    if not scores or not all(math.isfinite(x) for x in scores):
        raise ValueError("bad router scores")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def margin(scores):
    """Top-two softmax probability gap on the full public slate."""
    order = rank(scores)
    if len(order) < 2:
        return 1.
    m = scores[order[0]]
    e = [math.exp(x-m) for x in scores]
    return (e[order[0]] - e[order[1]]) / sum(e)


def subset(obs, indices):
    return dict(obs, candidates=[obs["candidates"][i] for i in indices])


def run_episode(world, dense=None, trm=None, *, mode="dense", threshold=None, probability=0.,
                cap=TRM_CANDIDATE_CAP):
    """Same graph-read/packet limits for all arms. Never read private oracle fields."""
    if mode not in ("dense", "trm", "margin", "random", "early", "rerank"):
        raise ValueError("unknown arm")
    if mode == "margin" and threshold is not None and not 0 <= threshold <= 1:
        raise ValueError("bad threshold")
    if not 0 <= probability <= 1 or type(cap) is not int or not 0 <= cap <= TRM_CANDIDATE_CAP:
        raise ValueError("bad gate bounds")
    env = Env(world)
    # Random control depends only on root ID, not labels or gold outcomes.
    rng = random.Random(world["root_id"] + "/mandrel03/random")
    flops = tokens = dense_calls = trm_calls = trm_candidates = dense_candidates = 0
    gate_checks = 0
    tape = []
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    while not env.terminated:
        obs, acts = env.observation()
        if acts == ["STOP"]:
            env.step("STOP")
            continue
        record = {"slate": len(acts), "remaining_opens": env.remaining, "margin": None,
                  "dense_top": None, "trm_top": None, "escalated": False}
        if mode == "trm":
            scores = trm.score(obs)
            if len(scores) != len(acts):
                raise ValueError("TRM score count")
            idx = rank(scores)[0]
            cost = trm.last_cost()
            trm_calls += 1
            trm_candidates += len(acts)
            flops += cost["flops"]
            tokens += cost["router_tokens"]
            record.update(trm_top=acts[idx], escalated=True)
        else:
            scores = dense.score(obs)
            if len(scores) != len(acts):
                raise ValueError("dense score count")
            order = rank(scores)
            idx = order[0]
            cost = dense.last_cost()
            dense_calls += 1
            dense_candidates += len(acts)
            flops += cost["flops"]
            tokens += cost["router_tokens"]
            gap = margin(scores)
            record.update(margin=gap, dense_top=acts[idx])
            if mode != "dense":
                gate_checks += 1
            k = min(TOP_K, len(acts))
            permitted = k >= 2 and (mode == "rerank" or trm_candidates + k <= cap)
            want = (mode == "rerank" or mode == "early" or
                    (mode == "margin" and threshold is not None and gap <= threshold) or
                    (mode == "random" and rng.random() < probability))
            if permitted and want:
                picks = order[:k]
                ts = trm.score(subset(obs, picks))
                if len(ts) != k:
                    raise ValueError("rerank score count")
                idx = picks[rank(ts)[0]]
                cost = trm.last_cost()
                trm_calls += 1
                trm_candidates += k
                flops += cost["flops"]
                tokens += cost["router_tokens"]
                record.update(trm_top=acts[idx], escalated=True)
        record["chosen"] = acts[idx]
        tape.append(record)
        env.step(acts[idx])
    result = env.receipt()
    if mode in ("margin", "early", "random") and trm_candidates > cap:
        raise AssertionError("TRM candidate cap")
    return {**result, "router_flops": flops, "router_tokens": tokens,
            "dense_calls": dense_calls, "dense_candidates": dense_candidates,
            "trm_calls": trm_calls, "trm_candidates": trm_candidates,
            "gate_checks": gate_checks, "cpu_ns": time.process_time_ns()-cpu0,
            "wall_ns": time.perf_counter_ns()-wall0, "routing_tape": tape}


def control(world, mode):
    cpu0, wall0 = time.process_time_ns(), time.perf_counter_ns()
    row = evaluate(world, mode=mode)
    return {**row, "dense_calls": 0, "dense_candidates": 0, "trm_calls": 0,
            "trm_candidates": 0, "gate_checks": 0, "cpu_ns": time.process_time_ns()-cpu0,
            "wall_ns": time.perf_counter_ns()-wall0}


def summary(rows):
    n = sum(r["answerable"] for r in rows)
    wins = sum(r["success"] for r in rows)
    def total(k):
        return sum(r[k] for r in rows)
    return {"n_roots": len(rows), "n_answerable": n, "successes": wins,
            "recall": wins/n if n else None,
            "opens_per_success": total("opens")/wins if wins else None,
            "flops_per_success": total("router_flops")/wins if wins else None,
            "cpu_ms_per_success": total("cpu_ns")/1e6/wins if wins else None,
            "wall_ms_per_success": total("wall_ns")/1e6/wins if wins else None,
            "mean_router_flops": total("router_flops")/len(rows),
            "mean_trm_candidates": total("trm_candidates")/len(rows),
            "trm_calls": total("trm_calls"), "dense_calls": total("dense_calls"),
            "gate_checks": total("gate_checks"), "mean_router_tokens": total("router_tokens")/len(rows),
            "poison_reads": total("poison_reads"), "poison_selected": total("poison_selected"),
            "proven_absent": total("proven_absent")}


def quantile(values, q):
    v = sorted(values)
    if not v:
        raise ValueError("no calibration margins")
    return v[round(q*(len(v)-1))]


def select_gate(cal, dense, trm):
    """Frozen threshold grid, selected only on calibration worlds."""
    d = [run_episode(w, dense, trm) for w in cal]
    t = [run_episode(w, dense, trm, mode="trm") for w in cal]
    baseline, full = summary(d), summary(t)
    margins = [s["margin"] for r in d for s in r["routing_tape"] if s["slate"] >= 2]
    thresholds = [None] + sorted(set(quantile(margins, q) for q in QUANTILES))
    sweep = []
    for x in thresholds:
        rows = d if x is None else [run_episode(w, dense, trm, mode="margin", threshold=x) for w in cal]
        s = summary(rows)
        s["threshold"] = x
        s["within_calibration_flop_fraction"] = (
            s["mean_router_flops"] <= CAL_FLOP_FRACTION*full["mean_router_flops"])
        sweep.append(s)
    feasible = [s for s in sweep if s["within_calibration_flop_fraction"]]
    # No silent cost-infeasible promotion. Dense-off remains an explicit fallback.
    chosen = min(feasible, key=lambda s: (-s["successes"], s["mean_router_flops"],
                                         s["opens_per_success"] if s["opens_per_success"] is not None else math.inf,
                                         -1. if s["threshold"] is None else s["threshold"])) if feasible else sweep[0]
    random_sweep = []
    for p in RANDOM_PROBS:
        s = summary([run_episode(w, dense, trm, mode="random", probability=p) for w in cal])
        random_sweep.append(dict(s, probability=p))
    # Active comparator with closest mean candidate usage, same hard cap.
    rchosen = min(random_sweep, key=lambda s: (
        abs(s["mean_trm_candidates"]-chosen["mean_trm_candidates"]), s["probability"]))
    return {"dense": baseline, "full_trm": full, "threshold_sweep": sweep,
            "selected": chosen, "random_sweep": random_sweep, "random_selected": rchosen,
            "calibration_roots": len(cal)}


def paired(rows_a, rows_b):
    aa = {r["root"]: r for r in rows_a if r["answerable"]}
    bb = {r["root"]: r for r in rows_b if r["answerable"]}
    if set(aa) != set(bb):
        raise ValueError("paired root mismatch")
    return {"answerable": len(aa), "gains": sum(aa[k]["success"] > bb[k]["success"] for k in aa),
            "losses": sum(aa[k]["success"] < bb[k]["success"] for k in aa),
            "both_correct": sum(aa[k]["success"] and bb[k]["success"] for k in aa),
            "both_wrong": sum(not aa[k]["success"] and not bb[k]["success"] for k in aa)}


def fit_router(family, data, seed, args):
    from MCP.mcp02.models import RouterPolicy
    from MCP.mcp02.train import fit, save_checkpoint
    c = config(family)
    c["use_horizon"] = True
    if family == "dense":
        c["single_utility"] = True
    model, receipt = fit(c, data, epochs=args.epochs, lr=.003, batch_states=16,
                         device="cpu", seed=seed, threads=2, max_steps=args.max_steps)
    key = f"{family}-{seed}"
    sha = save_checkpoint(model, receipt, args.out / f"{key}.pt")
    return RouterPolicy(key, model, device="cpu", checkpoint=sha), dict(receipt, checkpoint_sha256=sha)


def run(args):
    train = [make_world(TRAIN, i) for i in range(args.train_roots)]
    cal = [make_world(CAL, i) for i in range(args.cal_roots)]
    dev = [make_world(DEV, i) for i in range(args.dev_roots)]
    roots = [[w["root_id"] for w in split] for split in (train, cal, dev)]
    if len(set(sum(roots, []))) != sum(map(len, roots)):
        raise AssertionError("split overlap")
    data = dataset(train)
    controls = {k: [control(w, k) for w in dev] for k in ("bm25", "typed_greedy", "oracle")}
    results = {}
    for seed in args.seeds:
        dense, dr = fit_router("dense", data, seed, args)
        trm, tr = fit_router("trm", data, seed, args)
        start = time.process_time_ns()
        calibration = select_gate(cal, dense, trm)
        calibration_cpu_ns = time.process_time_ns()-start
        t = calibration["selected"]["threshold"]
        p = calibration["random_selected"]["probability"]
        # Freeze threshold and active comparator rate before touching dev.
        rows = {}
        for mode in ("dense", "trm", "margin", "random", "early", "rerank"):
            rows[mode] = [run_episode(w, dense, trm, mode=mode, threshold=t, probability=p) for w in dev]
        stats = {k: summary(v) for k, v in rows.items()}
        results[str(seed)] = {"training": {"dense": dr, "trm": tr},
            "calibration": calibration, "calibration_cpu_ns": calibration_cpu_ns,
            "summary": stats, "rows": rows,
            "paired": {k: paired(rows["margin"], v) for k,v in {
                "dense": rows["dense"], "trm": rows["trm"], "random": rows["random"],
                "bm25": controls["bm25"]}.items()}}
    return {"schema": "mandrel03/development-v1", "promotion": False,
            "confirmation": "not generated", "independent_unit": "graph root, conditional on fitted models",
            "splits": {k: {"n": len(v), "root_digest": digest(v)} for k,v in zip(("train","cal","dev"),roots)},
            "graph_open_cap": BUDGET, "trm_candidate_cap": TRM_CANDIDATE_CAP,
            "calibration_flop_fraction": CAL_FLOP_FRACTION, "top_k": TOP_K,
            "control_rows": controls, "control_summary": {k:summary(v) for k,v in controls.items()},
            "seeds": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--train-roots", type=int, default=96)
    p.add_argument("--cal-roots", type=int, default=64)
    p.add_argument("--dev-roots", type=int, default=96)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-steps", type=int, default=128)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    a = p.parse_args()
    if (not 8 <= a.train_roots <= 256 or not 8 <= a.cal_roots <= 128 or
        not 8 <= a.dev_roots <= 128 or not 1 <= a.epochs <= 6 or
        not 1 <= a.max_steps <= 512 or len(set(a.seeds)) != len(a.seeds)):
        p.error("resource bounds or duplicate seeds")
    a.out.mkdir(parents=True, exist_ok=True)
    report = run(a)
    (a.out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    compact = {"splits": report["splits"], "controls": report["control_summary"],
               "seeds": {k: {"chosen":v["calibration"]["selected"],
                            "random_probability":v["calibration"]["random_selected"]["probability"],
                            "summary":v["summary"], "paired":v["paired"]}
                         for k,v in report["seeds"].items()}}
    print(json.dumps(compact, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
