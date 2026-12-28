"""FG-RCO-01: frozen, exact-cardinality adapter curriculum.

Fixed-cost draft blocks allow exact top-k rounding (rather than general
knapsack). Geometry follows the binary budget manifold of Helcig–Alistarh
arXiv:2605.00649 and FATE-ANNEAL-01 e8229914. This is an independent
fixed-cost implementation, not the FATE selector itself.
"""
from __future__ import annotations
from collections import Counter
from fractions import Fraction
import hashlib
import json
import random

import numpy as np

PIN = "e8229914989c1b22513997d552f4479222c6bf72"

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()

def sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -40, 40)))

def retract(a, k):
    if not 0 < k < len(a):
        raise ValueError("interior cardinality required")
    lo, hi = -80., 80.
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(a + mid).sum() < k:
            lo = mid
        else:
            hi = mid
    out = a + (lo + hi) / 2
    if abs(float(sigmoid(out).sum()) - k) > 1e-8:
        raise ArithmeticError("budget retraction failed")
    return out

def primitive(w):
    # Train-only semantic labels in the existing exact synthetic generator.
    return f"period:{w['period']}"

def read_weights(raw, classes):
    if raw is None:
        return {c: Fraction(1, len(classes)) for c in classes}
    if set(raw) != set(classes):
        raise ValueError("weight classes do not match adapter-training pool")
    result = {c: Fraction(raw[c]) for c in classes}
    if any(v < 0 for v in result.values()) or not 0 < sum(result.values()) <= 1:
        raise ValueError("weights must be nonnegative subprobability mass")
    return result

def choose_rco(groups, weights, visits, k, rng, *, steps=24):
    """Maximize weighted expected class coverage minus repeated exposure.

    The objective is a surrogate on the train-only pool, not held-out accuracy.
    For each disjoint class g, expected coverage is 1-prod(1-p_i).
    Exact k-cardinality rounding uses stable ordering of logits.
    """
    n = len(visits)
    if k == n:
        return list(range(n)), 0.
    a = retract(np.array([rng.uniform(-.05, .05) for _ in range(n)]), k)
    maxdrift = 0.
    penalty = np.asarray(visits, dtype=np.float64) / (1 + max(visits))
    for _ in range(steps):
        p = sigmoid(a)
        grad = -.25 * penalty
        for c, idx in groups.items():
            q = np.clip(1 - p[idx], 1e-12, 1.)
            grad[idx] += float(weights[c]) * np.prod(q) / q
        normal = p * (1 - p)
        g = grad * normal
        denom = float(normal @ normal)
        if denom > 1e-24:
            g -= normal * float(g @ normal) / denom
        a = retract(np.clip(a + .5 * g, -30, 30), k)
        maxdrift = max(maxdrift, abs(float(sigmoid(a).sum()) - k))
    order = sorted(range(n), key=lambda i: (-float(a[i]), i))
    return order[:k], maxdrift

def build_schedule(worlds, cfg, seed, *, mode="uniform", weights=None,
                   prefix=8, generate=12, block=4):
    if mode not in ("uniform", "rco_primitive", "rco_weighted"):
        raise ValueError("unknown curriculum")
    if mode == "rco_weighted" and weights is None:
        raise ValueError("weighted RCO requires explicitly provided class masses")
    if mode != "rco_weighted" and weights is not None:
        raise ValueError("external masses allowed only in weighted RCO")
    if not worlds or any(w.get("split") != "adapter_train" for w in worlds):
        raise ValueError("training-only pool required")
    if len({w["root"] for w in worlds}) != len(worlds):
        raise ValueError("duplicate training roots")
    classes = sorted({primitive(w) for w in worlds})
    masses = read_weights(weights, classes)
    labels = [primitive(w) for w in worlds]
    group = {c: np.array([i for i, label in enumerate(labels) if label == c])
             for c in classes}
    # Identical cut schedule in every arm. Independent root randomness.
    cuts = random.Random(seed + 300)
    rng = random.Random(seed + 301)
    n, k = len(worlds), cfg["batch"]
    if not 1 <= k <= n:
        raise ValueError("matched no-replacement batch must fit training pool")
    rows, counts, visits = [], Counter(), Counter()
    drift = 0.
    for _ in range(cfg["adapter_steps"]):
        cut = cuts.randrange(prefix, prefix + generate - block + 1)
        if mode == "uniform":
            ids = rng.sample(range(n), k)
        else:
            prior = [visits[i, cut] for i in range(n)]
            ids, d = choose_rco(group, masses, prior, k, rng)
            drift = max(drift, d)
        for i in ids:
            counts[labels[i]] += 1
            visits[i, cut] += 1
        rows.append({"cut": cut, "ids": ids})
    receipt = {
        "schema": "fg.rco.schedule.v1", "mode": mode, "seed": seed,
        "reference_rco_commit": PIN, "weights": {c: str(masses[c]) for c in classes},
        "pool_hash": digest(worlds), "steps": len(rows), "batch": k,
        "supervised_tokens": len(rows) * k * block,
        "replay_tokens": 0,  # incumbent gym has no separate replay lane
        "root_cut_coverage": len(visits), "class_exposures": dict(counts),
        "initial_weighted_mass": str(sum(masses.values())),
        "max_expected_cardinality_drift": drift, "rows": rows,
    }
    receipt["schedule_hash"] = digest(receipt)
    validate_schedule(receipt, worlds, cfg, prefix=prefix, generate=generate, block=block)
    return receipt

def validate_schedule(receipt, worlds, cfg, *, prefix=8, generate=12, block=4):
    if any(w.get("split") != "adapter_train" for w in worlds):
        raise ValueError("training-only pool required")
    if receipt["schedule_hash"] != digest({k:v for k,v in receipt.items() if k!="schedule_hash"}):
        raise ValueError("schedule digest")
    if receipt["pool_hash"] != digest(worlds):
        raise ValueError("pool digest")
    rows = receipt["rows"]
    if len(rows) != cfg["adapter_steps"] or receipt["steps"] != len(rows):
        raise ValueError("schedule length")
    if receipt["batch"] != cfg["batch"] or receipt["replay_tokens"] != 0:
        raise ValueError("budget or replay mismatch")
    actual_counts, actual_pairs = Counter(), set()
    for row in rows:
        ids, cut = row["ids"], row["cut"]
        if (len(ids) != cfg["batch"] or len(ids) != len(set(ids))
            or any(type(i) is not int or not 0 <= i < len(worlds) for i in ids)
            or type(cut) is not int or not prefix <= cut <= prefix+generate-block):
            raise ValueError("invalid schedule row")
        for i in ids:
            actual_counts[primitive(worlds[i])] += 1
            actual_pairs.add((i, cut))
    if receipt["class_exposures"] != dict(actual_counts) or receipt["root_cut_coverage"] != len(actual_pairs):
        raise ValueError("schedule metrics mismatch")
    if receipt["supervised_tokens"] != len(rows) * cfg["batch"] * block:
        raise ValueError("supervised budget mismatch")
    return True
