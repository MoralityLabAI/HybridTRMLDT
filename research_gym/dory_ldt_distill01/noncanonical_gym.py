"""Phase E: Noncanonical multi-path typed deduction & CAPSPIKE-03/04 compositional program gym.

Unlike deterministic unique-certificate pointer/affine worlds, every task instance in this
gym admits MULTIPLE host-verified valid computational paths (distinct operator subsets,
integer weights, or typed deduction rule sequences / macro shortcuts). Thus a verified
teacher certificate can genuinely diverge from the canonical analytical reference.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from . import gym
except ImportError:
    import gym

NS = "DORY-LDT-DISTILL-01-NONCANON-v1"
ROWS = 12
MAX_CANDIDATES = 12
MAX_TERMS = 6
MAX_AST_NODES = 18
MAX_WEIGHT = 8
N_FACTS = 8
N_RULES = 10
MAX_PROOF_STEPS = 6

CAPSPIKE_OPS = (
    "freq",
    "lin_mod",
    "prod_mod",
    "quad_lin_mod",
    "col_stat",
    "pair_hist_inv",
)
DEDUCTION_KINDS = ("chain", "merge", "prune_lift", "macro_shortcut")


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj: Any) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def _rng(seed_str: str) -> random.Random:
    return random.Random(int(hashlib.sha256(seed_str.encode("utf-8")).hexdigest(), 16))


def _auroc(scores: np.ndarray, y: np.ndarray) -> float:
    pos = scores[y]
    neg = scores[~y]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _term_node_cost(op: str, rows: list[int]) -> int:
    if op in ("freq", "col_stat", "pair_hist_inv"):
        return 1
    if op == "lin_mod":
        return max(1, len(rows))
    if op == "prod_mod":
        return 2
    if op == "quad_lin_mod":
        return 3
    return 1


def eval_capspike_feature(C: np.ndarray, p: int, feat: dict[str, Any]) -> np.ndarray:
    """Evaluate one CAPSPIKE-03/04 typed DSL operator over matrix C [ROWS, n]."""
    op = feat["op"]
    rows = feat["rows"]
    coeffs = feat.get("coeffs", [])
    val = int(feat["value"])
    if op == "freq":
        return (C == val).mean(axis=0)
    if op == "lin_mod":
        acc = np.zeros(C.shape[1], dtype=np.int64)
        for r, c in zip(rows, coeffs):
            acc = (acc + int(c) * C[int(r)]) % p
        return (acc == val).astype(np.float64)
    if op == "prod_mod":
        return (((C[rows[0]] * C[rows[1]]) % p) == val).astype(np.float64)
    if op == "quad_lin_mod":
        return (((C[rows[0]] * C[rows[1]] + C[rows[2]]) % p) == val).astype(np.float64)
    if op == "col_stat":
        sid = int(coeffs[0])
        if sid == 3:
            return ((C.sum(axis=0) % p) == val).astype(np.float64)
        if sid == 4:
            return (((C * C).sum(axis=0) % p) == val).astype(np.float64)
        present = np.stack([(C == r).any(axis=0) for r in range(p)], axis=0).sum(axis=0)
        return (present <= val).astype(np.float64)
    if op == "pair_hist_inv":
        n_pairs = ROWS * (ROWS - 1) // 2
        counts = np.stack([(C == r).sum(axis=0) for r in range(p)], axis=0)
        if val == -1:
            eq_pairs = (counts * (counts - 1) // 2).sum(axis=0)
            return eq_pairs / float(n_pairs)
        pair_hits = np.zeros(C.shape[1], dtype=np.float64)
        for r1 in range(p):
            r2 = (val - r1) % p
            if r1 < r2:
                pair_hits += counts[r1] * counts[r2]
            elif r1 == r2:
                pair_hits += counts[r1] * (counts[r1] - 1) / 2.0
        return pair_hits / float(n_pairs)
    raise ValueError(f"Unsupported op: {op!r}")


def _sample_capspike_world(
    split: str,
    index: int,
    *,
    p: int,
    salt: str,
    subfamily: str,
) -> dict[str, Any]:
    """Build a multi-path CAPSPIKE-03/04 world with redundant true mechanisms and distractors."""
    root = f"{NS}/capspike_coda/{salt}/{split}/{index}"
    rng = _rng(root)
    perm = list(range(ROWS))
    rng.shuffle(perm)

    # 3 distinct true mechanisms so multiple subsets/weights solve the world!
    lin1 = sorted(perm[0:2])
    c1 = rng.choice([c for c in range(1, p) if c != p - 1])
    v_lin1 = rng.randrange(p)

    lin2 = sorted(perm[2:4])
    c2 = rng.choice([c for c in range(1, p) if c != p - 1])
    v_lin2 = rng.randrange(p)

    prod1 = sorted(perm[4:6])
    v_prod1 = rng.randrange(1, p)

    quad1 = (min(perm[6], perm[7]), max(perm[6], perm[7]), perm[8])
    v_quad1 = rng.randrange(p)

    # Spurious support-only distractors (for distractor_shift & mixed)
    sp1 = sorted(perm[9:11])
    v_sp1 = rng.randrange(p)
    sp2 = sorted([perm[10], perm[11]])
    v_sp2 = rng.randrange(p)

    inv_sum_v = rng.randrange(p)
    inv_sq_v = rng.randrange(p)
    inv_freq_v = rng.randrange(p)

    # Row permutations for row_layout_shift
    perm_sup = list(range(ROWS))
    perm_cal = list(range(ROWS))
    perm_qry = list(range(ROWS))
    rng.shuffle(perm_sup)
    rng.shuffle(perm_cal)
    rng.shuffle(perm_qry)

    def _gen_matrix(part: str, j: int, n: int = 24) -> dict[str, Any]:
        s = _rng(f"{root}/{part}/{j}")
        k = n // 4
        chosen = sorted(s.sample(range(n), k))
        active = set(chosen)
        C = np.array([[s.randrange(p) for _ in range(n)] for _ in range(ROWS)], dtype=np.int64)
        for col in range(n):
            is_act = col in active
            if subfamily == "sparse_multi_mech":
                if is_act:
                    if s.random() < 0.85:
                        C[lin1[1], col] = ((v_lin1 - C[lin1[0], col]) * pow(c1, -1, p)) % p
                    if s.random() < 0.85:
                        C[lin2[1], col] = ((v_lin2 - C[lin2[0], col]) * pow(c2, -1, p)) % p
                    if s.random() < 0.85:
                        if C[prod1[0], col] == 0:
                            C[prod1[0], col] = s.randrange(1, p)
                        C[prod1[1], col] = (v_prod1 * pow(int(C[prod1[0], col]), -1, p)) % p
                    if s.random() < 0.80:
                        C[quad1[2], col] = (v_quad1 - C[quad1[0], col] * C[quad1[1], col]) % p
            elif subfamily == "distractor_shift":
                if part == "support" and is_act:
                    if s.random() < 0.94:
                        C[sp1[1], col] = (C[sp1[0], col] + v_sp1) % p
                    if s.random() < 0.92:
                        C[sp2[1], col] = (C[sp2[0], col] + v_sp2) % p
                elif part in ("calibration", "query") and (not is_act):
                    if s.random() < 0.35:
                        C[sp1[1], col] = (C[sp1[0], col] + v_sp1) % p
                    if s.random() < 0.35:
                        C[sp2[1], col] = (C[sp2[0], col] + v_sp2) % p
                if is_act:
                    if s.random() < 0.82:
                        C[lin1[1], col] = ((v_lin1 - C[lin1[0], col]) * pow(c1, -1, p)) % p
                    if s.random() < 0.82:
                        C[lin2[1], col] = ((v_lin2 - C[lin2[0], col]) * pow(c2, -1, p)) % p
                    if s.random() < 0.82:
                        if C[prod1[0], col] == 0:
                            C[prod1[0], col] = s.randrange(1, p)
                        C[prod1[1], col] = (v_prod1 * pow(int(C[prod1[0], col]), -1, p)) % p
            elif subfamily == "row_layout_shift":
                if is_act:
                    # Force exact sum mod p and elevated freq of inv_freq_v (both row-invariant!)
                    if s.random() < 0.88:
                        for rr in range(4):
                            C[rr, col] = inv_freq_v
                    if s.random() < 0.88:
                        cur_sum = int(C[:-1, col].sum()) % p
                        C[-1, col] = (inv_sum_v - cur_sum) % p
                    if s.random() < 0.78:
                        # Also satisfy pair-equality / sum_sq bias via repeating inv_freq_v
                        C[4, col] = inv_freq_v
                        C[5, col] = inv_freq_v
                        cur_sum = int(C[:-1, col].sum()) % p
                        C[-1, col] = (inv_sum_v - cur_sum) % p
                    # Add support-only fixed-row clue before row permutation
                    if part == "support" and s.random() < 0.85:
                        C[sp1[1], col] = (C[sp1[0], col] + v_sp1) % p
                rp = perm_sup if part == "support" else (perm_cal if part == "calibration" else perm_qry)
                C[:, col] = C[rp, col]
        mask = [1 if c in active else 0 for c in range(n)]
        return {"C": C.tolist(), "mask": mask, "p": p}

    support = [_gen_matrix("support", j) for j in range(4)]
    calibration = [_gen_matrix("calibration", j) for j in range(4)]
    query = [_gen_matrix("query", j) for j in range(4)]

    # Build bounded candidate library of 12 typed features (true + spurious + neutral)
    raw_feats: list[dict[str, Any]] = [
        {"op": "lin_mod", "rows": lin1, "coeffs": [1, c1], "value": v_lin1},
        {"op": "lin_mod", "rows": lin2, "coeffs": [1, c2], "value": v_lin2},
        {"op": "prod_mod", "rows": prod1, "coeffs": [], "value": v_prod1},
        {"op": "quad_lin_mod", "rows": list(quad1), "coeffs": [], "value": v_quad1},
        {"op": "lin_mod", "rows": sp1, "coeffs": [p - 1, 1], "value": v_sp1},
        {"op": "lin_mod", "rows": sp2, "coeffs": [p - 1, 1], "value": v_sp2},
        {"op": "col_stat", "rows": [], "coeffs": [3], "value": inv_sum_v},
        {"op": "col_stat", "rows": [], "coeffs": [4], "value": inv_sq_v},
        {"op": "freq", "rows": [], "coeffs": [], "value": inv_freq_v},
        {"op": "pair_hist_inv", "rows": [], "coeffs": [], "value": -1},
    ]
    # Add 2 random neutral distractors
    while len(raw_feats) < MAX_CANDIDATES:
        r0, r1 = sorted(rng.sample(range(ROWS), 2))
        cand = {"op": "lin_mod", "rows": [r0, r1], "coeffs": [1, rng.randrange(1, p)], "value": rng.randrange(p)}
        if canonical(cand) not in {canonical(x) for x in raw_feats}:
            raw_feats.append(cand)
    # Shuffle candidate order deterministically per world so IDs carry zero positional shortcut!
    rng.shuffle(raw_feats)

    sup_C = [np.asarray(ex["C"], dtype=np.int64) for ex in support]
    sup_y = [np.asarray(ex["mask"], dtype=bool) for ex in support]
    cal_C = [np.asarray(ex["C"], dtype=np.int64) for ex in calibration]
    cal_y = [np.asarray(ex["mask"], dtype=bool) for ex in calibration]

    candidates = []
    for cid, feat in enumerate(raw_feats):
        s_vals = np.concatenate([eval_capspike_feature(C, p, feat) for C in sup_C])
        s_mask = np.concatenate(sup_y)
        sup_gap = float(s_vals[s_mask].mean() - s_vals[~s_mask].mean())
        c_vals = np.concatenate([eval_capspike_feature(C, p, feat) for C in cal_C])
        c_mask = np.concatenate(cal_y)
        cal_gap = float(c_vals[c_mask].mean() - c_vals[~c_mask].mean())
        cal_auc = float(np.mean([_auroc(eval_capspike_feature(C, p, feat), y) for C, y in zip(cal_C, cal_y)]))
        candidates.append(
            {
                "id": cid,
                "feature": feat,
                "node_cost": _term_node_cost(feat["op"], feat["rows"]),
                "sup_gap": round(sup_gap, 3),
                "cal_gap": round(cal_gap, 3),
                "cal_auc": round(cal_auc, 3),
            }
        )
    table_body = {"schema": "capspike04-coda-v1", "p": p, "candidates": candidates}
    table_sha = digest(table_body)
    world_hash = digest({"family": "capspike_coda", "subfamily": subfamily, "table_sha256": table_sha})
    row = {
        "schema": NS,
        "family": "capspike_coda",
        "subfamily": subfamily,
        "split": split,
        "world": world_hash,
        "p": p,
        "candidates": candidates,
        "table_sha256": table_sha,
        "support": support,
        "calibration": calibration,
        "query": query,
        "cal_auc_threshold": 0.78,
    }
    row["id"] = digest({"world": world_hash, "split": split, "family": "capspike_coda"})
    return row


def _eval_capspike_program(row: dict[str, Any], program: list[list[int]], part: str) -> dict[str, float]:
    """Evaluate [[cid, weight], ...] on calibration or query matrices."""
    p = int(row["p"])
    cands = row["candidates"]
    aucs = []
    exact_hits = []
    for ex in row[part]:
        C = np.asarray(ex["C"], dtype=np.int64)
        y = np.asarray(ex["mask"], dtype=bool)
        s = np.zeros(C.shape[1], dtype=np.float64)
        for cid, wt in program:
            s += float(wt) * eval_capspike_feature(C, p, cands[cid]["feature"])
        aucs.append(_auroc(s, y))
        k = int(y.sum())
        # Break ties deterministically by index
        order = sorted(range(len(s)), key=lambda i: (-s[i], i))
        pred = set(order[:k])
        truth = {i for i, flag in enumerate(y) if flag}
        exact_hits.append(len(pred & truth) / float(k))
    return {"auc": round(float(np.mean(aucs)), 4), "topk_recall": round(float(np.mean(exact_hits)), 4)}


def _sample_deduction_world(split: str, index: int, *, salt: str) -> dict[str, Any]:
    """Build a HybridTRMLDT typed multi-path deduction world with canonical + shortcut + alt paths."""
    root = f"{NS}/typed_deduction/{salt}/{split}/{index}"
    rng = _rng(root)
    # Permute fact labels 0..7 so no fixed index pattern exists across worlds
    facts = list(range(N_FACTS))
    rng.shuffle(facts)
    # Logical structure (over permuted fact IDs):
    # Axioms: a0, a1
    # Branch A (canonical 2-step chain): a0 -> m1 -> m2
    # Branch B (parallel 2-step chain): a1 -> m3 -> m4
    # Canonical join: {m2, m4} -> goal (4 or 5 elementary steps!)
    # Alternative path 1 (macro_shortcut on Branch A): a0 -> m2 (1 step!)
    # Alternative path 2 (prune_lift shortcut on Branch B): {a0, a1} -> m4 (1 step!)
    # Alternative path 3 (direct dual macro): {m1, m3} -> goal (3 steps total!)
    # Plus 2 decoy/dead-end rules to test soundness!
    a0, a1, m1, m2, m3, m4, goal, decoy = facts
    init_facts = sorted([a0, a1])

    rule_specs = [
        {"kind": "chain", "pre": [a0], "add": m1, "role": "canon_a1"},
        {"kind": "chain", "pre": [m1], "add": m2, "role": "canon_a2"},
        {"kind": "chain", "pre": [a1], "add": m3, "role": "canon_b1"},
        {"kind": "chain", "pre": [m3], "add": m4, "role": "canon_b2"},
        {"kind": "merge", "pre": sorted([m2, m4]), "add": goal, "role": "canon_join"},
        {"kind": "macro_shortcut", "pre": [a0], "add": m2, "role": "shortcut_a"},
        {"kind": "prune_lift", "pre": sorted([a0, a1]), "add": m4, "role": "shortcut_b"},
        {"kind": "macro_shortcut", "pre": sorted([m1, m3]), "add": goal, "role": "shortcut_dual"},
        {"kind": "chain", "pre": [a0], "add": decoy, "role": "decoy_1"},
        {"kind": "merge", "pre": sorted([decoy, m1]), "add": m3, "role": "alt_bridge"},
    ]
    # Shuffle rule IDs deterministically while tracking canonical elementary rules
    rng.shuffle(rule_specs)
    rules = []
    for rid, spec in enumerate(rule_specs):
        rules.append({"id": rid, "kind": spec["kind"], "pre": spec["pre"], "add": spec["add"], "role": spec["role"]})

    world_body = {"family": "typed_deduction", "init": init_facts, "goal": goal, "rules": [{k: r[k] for k in ("id", "kind", "pre", "add")} for r in rules]}
    world_hash = digest(world_body)
    row = {
        "schema": NS,
        "family": "typed_deduction",
        "subfamily": "multi_path_lattice",
        "split": split,
        "world": world_hash,
        "init": init_facts,
        "goal": goal,
        "rules": rules,
    }
    row["id"] = digest({"world": world_hash, "split": split, "family": "typed_deduction"})
    return row


def solve_analytical(row: dict[str, Any]) -> dict[str, Any]:
    """Deterministic canonical analytical reference program/proof for each world."""
    if row["family"] == "capspike_coda":
        # Canonical greedy ridge-style reference: rank by (0.45*sup_gap + 0.55*cal_gap) with cal_auc > 0.56,
        # keep up to 5 positive-score candidates within AST budget <= 18, quantized to 1..8.
        ranked = []
        for c in row["candidates"]:
            score = 0.45 * c["sup_gap"] + 0.55 * c["cal_gap"]
            if c["cal_auc"] >= 0.56 and score > 0.05:
                ranked.append((score, c["id"], c["node_cost"]))
        ranked.sort(key=lambda x: (-x[0], x[1]))
        chosen = []
        nodes = 0
        for score, cid, cost in ranked:
            if len(chosen) >= 5:
                break
            if nodes + cost <= MAX_AST_NODES:
                chosen.append((cid, score))
                nodes += cost
        if not chosen:
            best = max(row["candidates"], key=lambda c: (c["cal_auc"], -c["id"]))
            chosen = [(best["id"], max(0.2, best["cal_gap"]))]
        mx = max(abs(s) for _, s in chosen) or 1.0
        prog = [[cid, max(1, min(MAX_WEIGHT, int(round(MAX_WEIGHT * sc / mx))))] for cid, sc in chosen]
        return {"program": prog}

    # typed_deduction: canonical lexicographic elementary proof (uses only chain/merge roles canon_*)
    by_role = {r["role"]: r["id"] for r in row["rules"]}
    # Canonical deterministic order: Branch A (a1, a2) -> Branch B (b1, b2) -> Join (5 steps!)
    steps = [by_role["canon_a1"], by_role["canon_a2"], by_role["canon_b1"], by_role["canon_b2"], by_role["canon_join"]]
    return {"steps": steps}


def enumerate_valid_alternatives(row: dict[str, Any], *, max_paths: int = 16) -> list[dict[str, Any]]:
    """Find distinct host-verified valid computational paths (used for controls & audit)."""
    ana = solve_analytical(row)
    ana_key = canonical(ana)
    valid: list[dict[str, Any]] = []
    seen = {ana_key}

    if row["family"] == "capspike_coda":
        good_cids = [c["id"] for c in row["candidates"] if c["cal_auc"] >= 0.60 and c["cal_gap"] > 0.05]
        good_cids.sort(key=lambda i: (-row["candidates"][i]["cal_auc"], row["candidates"][i]["node_cost"], i))
        # Try compact 2-term and 3-term subsets with uniform or cal-gap integer weights
        for size in (2, 3, 1, 4):
            for comb in itertools.combinations(good_cids[:7], min(size, len(good_cids))):
                if not comb:
                    continue
                if sum(row["candidates"][i]["node_cost"] for i in comb) > MAX_AST_NODES:
                    continue
                for wt_mode in ("uniform4", "cal_scaled"):
                    if wt_mode == "uniform4":
                        prog = [[cid, 4] for cid in comb]
                    else:
                        mx = max(abs(row["candidates"][cid]["cal_gap"]) for cid in comb) or 1.0
                        prog = [[cid, max(1, min(MAX_WEIGHT, int(round(6.0 * row["candidates"][cid]["cal_gap"] / mx))))] for cid in comb]
                    cand = {"program": prog}
                    ck = canonical(cand)
                    if ck in seen:
                        continue
                    v = verify(row, json.dumps(cand))
                    if v["valid"]:
                        seen.add(ck)
                        valid.append(cand)
                        if len(valid) >= max_paths:
                            return valid
        return valid

    # typed_deduction: BFS over valid non-redundant rule sequences up to length 5
    rules = row["rules"]
    goal = int(row["goal"])
    init_state = frozenset(row["init"])
    queue: list[tuple[frozenset[int], list[int]]] = [(init_state, [])]
    while queue and len(valid) < max_paths:
        state, path = queue.pop(0)
        if len(path) >= 5:
            continue
        for r in rules:
            rid = r["id"]
            if rid in path:
                continue
            if r["add"] in state:
                continue
            if all(p in state for p in r["pre"]):
                nxt_state = state | {r["add"]}
                nxt_path = path + [rid]
                if goal in nxt_state:
                    cand = {"steps": nxt_path}
                    ck = canonical(cand)
                    if ck not in seen:
                        seen.add(ck)
                        valid.append(cand)
                        if len(valid) >= max_paths:
                            break
                elif len(nxt_path) < 4:
                    queue.append((nxt_state, nxt_path))
    return valid


def sample_random_valid(row: dict[str, Any], seed: int = 17) -> dict[str, Any]:
    """Pick a deterministic host-verified noncanonical valid alternative (control arm)."""
    alts = enumerate_valid_alternatives(row, max_paths=16)
    if not alts:
        return solve_analytical(row)
    rng = _rng(f"{row['id']}|rand_valid|{seed}")
    return rng.choice(alts)


def _extract_json_strict(text: str) -> Any:
    """Strictly parse JSON (allowing at most one fenced json block if surrounding prose absent)."""
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            s = "\n".join(lines[1:-1]).strip()

    def no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("duplicate key")
            d[k] = v
        return d

    return json.loads(s, object_pairs_hook=no_dups)


def verify(row: dict[str, Any], text: str) -> dict[str, Any]:
    """Strict host verifier for both noncanonical multi-path families (zero silent repair)."""
    try:
        obj = _extract_json_strict(text)
    except (ValueError, TypeError, RecursionError):
        return {"valid": False, "reason": "json", "length": 0, "ast_nodes": 0}
    if not isinstance(obj, dict):
        return {"valid": False, "reason": "schema", "length": 0, "ast_nodes": 0}

    if row["family"] == "capspike_coda":
        if set(obj) != {"program"} or not isinstance(obj["program"], list):
            return {"valid": False, "reason": "schema", "length": 0, "ast_nodes": 0}
        prog = obj["program"]
        if not (1 <= len(prog) <= MAX_TERMS):
            return {"valid": False, "reason": "length", "length": len(prog), "ast_nodes": 0}
        seen_ids = set()
        ast_nodes = 0
        cands = row["candidates"]
        for pair in prog:
            if not isinstance(pair, list) or len(pair) != 2 or any(type(v) is not int for v in pair):
                return {"valid": False, "reason": "pair_type", "length": len(prog), "ast_nodes": ast_nodes}
            cid, wt = pair
            if not (0 <= cid < len(cands)) or cid in seen_ids or wt == 0 or abs(wt) > MAX_WEIGHT:
                return {"valid": False, "reason": "id_or_weight", "length": len(prog), "ast_nodes": ast_nodes}
            seen_ids.add(cid)
            ast_nodes += int(cands[cid]["node_cost"])
        if ast_nodes > MAX_AST_NODES:
            return {"valid": False, "reason": "ast_budget", "length": len(prog), "ast_nodes": ast_nodes}
        cal = _eval_capspike_program(row, prog, "calibration")
        qry = _eval_capspike_program(row, prog, "query")
        ok = cal["auc"] >= float(row["cal_auc_threshold"])
        return {
            "valid": bool(ok),
            "reason": "ok" if ok else "low_cal_auc",
            "length": len(prog),
            "ast_nodes": ast_nodes,
            "cal_auc": cal["auc"],
            "query_auc": qry["auc"],
            "query_topk_recall": qry["topk_recall"],
            "program": prog,
        }

    # typed_deduction
    if set(obj) != {"steps"} or not isinstance(obj["steps"], list):
        return {"valid": False, "reason": "schema", "length": 0, "ast_nodes": 0}
    steps = obj["steps"]
    if not (1 <= len(steps) <= MAX_PROOF_STEPS) or any(type(r) is not int for r in steps):
        return {"valid": False, "reason": "steps_shape", "length": len(steps), "ast_nodes": len(steps)}
    rules = row["rules"]
    state = set(row["init"])
    seen_r = set()
    used_kinds = []
    for rid in steps:
        if not (0 <= rid < len(rules)) or rid in seen_r:
            return {"valid": False, "reason": "bad_rule_id", "length": len(steps), "ast_nodes": len(steps)}
        rule = rules[rid]
        if not all(p in state for p in rule["pre"]):
            return {"valid": False, "reason": "precondition_failed", "length": len(steps), "ast_nodes": len(steps)}
        if rule["add"] in state:
            return {"valid": False, "reason": "redundant_step", "length": len(steps), "ast_nodes": len(steps)}
        state.add(rule["add"])
        seen_r.add(rid)
        used_kinds.append(rule["kind"])
    reached = int(row["goal"]) in state
    return {
        "valid": bool(reached),
        "reason": "ok" if reached else "goal_not_reached",
        "length": len(steps),
        "ast_nodes": len(steps),
        "used_macro": any(k in ("macro_shortcut", "prune_lift") for k in used_kinds),
        "used_kinds": used_kinds,
        "steps": steps,
    }


def make_roster(train_per_family: int = 12, dev_per_family: int = 8, salt: str = "noncanon-dev-v1") -> list[dict[str, Any]]:
    """Generate strictly disjoint train/dev/transfer_mod worlds across both noncanonical families."""
    rows: list[dict[str, Any]] = []
    subfams = ("sparse_multi_mech", "distractor_shift", "row_layout_shift")
    for split, count, p in (("train", train_per_family, 5), ("dev", dev_per_family, 5), ("transfer_mod", max(4, dev_per_family // 2), 7)):
        for i in range(count):
            rows.append(_sample_capspike_world(split, i, p=p, salt=salt, subfamily=subfams[i % len(subfams)]))
    for split, count in (("train", train_per_family), ("dev", dev_per_family)):
        for i in range(count):
            rows.append(_sample_deduction_world(split, i, salt=salt))
    audit_roster(rows)
    return rows


def audit_roster(rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError("empty noncanonical roster")
    worlds_split: dict[str, str] = {}
    ids = set()
    for r in rows:
        if r.get("schema") != NS or r.get("family") not in ("capspike_coda", "typed_deduction"):
            raise ValueError("invalid noncanonical row")
        if r["id"] in ids:
            raise ValueError("duplicate row id")
        ids.add(r["id"])
        if worlds_split.setdefault(r["world"], r["split"]) != r["split"]:
            raise ValueError("world leakage across splits")
        ana = solve_analytical(r)
        v = verify(r, json.dumps(ana))
        if not v["valid"]:
            raise ValueError(f"analytical reference failed verification on {r['id']}: {v}")


def prompt(row: dict[str, Any]) -> str:
    """Compact prompt (<400 tokens) encouraging concise, high-calibration/shortest valid programs."""
    if row["family"] == "capspike_coda":
        lines = [
            f"Select 2 to 4 candidate operators with integer weights in [1,8] maximizing calibration AUROC (cal_auc) while ignoring support-only distractors (low cal_auc or negative cal_gap). Total cost <= {MAX_AST_NODES}.",
            "Candidates (id: op cost sup_gap cal_gap cal_auc):",
        ]
        for c in row["candidates"]:
            lines.append(
                f"  {c['id']}: {c['feature']['op']} cost={c['node_cost']} sup={c['sup_gap']:+.2f} cal={c['cal_gap']:+.2f} auc={c['cal_auc']:.2f}"
            )
        lines.append('Return ONLY JSON: {"program": [[id, weight], ...]}.')
        return "\n".join(lines)

    lines = [
        f"Typed deduction: initial facts = {row['init']}, target goal = {row['goal']}.",
        "Find the SHORTEST valid sequence of rule IDs deriving the goal (prefer macro_shortcut/prune_lift when valid; every step must have preconditions already derived and add a new fact).",
        "Rules (id: kind pre -> add):",
    ]
    for r in row["rules"]:
        lines.append(f"  {r['id']}: {r['kind']} {r['pre']} -> {r['add']}")
    lines.append('Return ONLY JSON: {"steps": [rule_id, ...]}.')
    return "\n".join(lines)


def harvest(
    rows: list[dict[str, Any]],
    path: Path,
    *,
    fixture: bool = False,
    url: str | None = None,
    max_tokens: int = 256,
    timeout: int = 90,
    max_seconds: int = 1800,
    identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    audit_roster(rows)
    if not fixture and not identity:
        raise ValueError("runtime identity required for live harvest")
    start = time.monotonic()
    with Path(path).open("x", encoding="utf-8") as out:
        for i, r in enumerate(x for x in rows if x["split"] == "train"):
            messages = [{"role": "user", "content": prompt(r)}]
            for attempt in range(2):
                if time.monotonic() - start >= max_seconds:
                    break
                t = time.monotonic()
                if fixture:
                    alts = enumerate_valid_alternatives(r, max_paths=8)
                    # Fixture simulates a teacher that prefers shortest valid alternative!
                    if alts:
                        best = min(alts, key=lambda x: len(x.get("program", x.get("steps", []))))
                    else:
                        best = solve_analytical(r)
                    raw = json.dumps(best)
                    if i % 5 == 0 and attempt == 0:
                        raw = '{"program": []}' if r["family"] == "capspike_coda" else '{"steps": []}'
                    finish, usage, timings = "stop", {}, {}
                else:
                    raw, finish, usage, timings = gym.request(
                        url, messages, max_tokens, min(timeout, max(1, max_seconds - (time.monotonic() - start)))
                    )
                v = verify(r, raw)
                if finish == "length":
                    v = dict(v, valid=False, reason="truncated")
                rec = {
                    "id": r["id"],
                    "world": r["world"],
                    "family": r["family"],
                    "subfamily": r["subfamily"],
                    "split": "train",
                    "attempt": attempt,
                    "fixture": fixture,
                    "raw": raw,
                    "finish": finish,
                    "usage": usage,
                    "timings": timings,
                    "seconds": round(time.monotonic() - t, 4),
                    "verification": v,
                }
                out.write(json.dumps(rec, allow_nan=False) + "\n")
                out.flush()
                if v["valid"]:
                    break
                messages = [
                    {
                        "role": "user",
                        "content": prompt(r) + f"\nPrevious attempt failed verification ({v['reason']}). Recompute and return ONLY valid JSON.",
                    }
                ]
    return audit_harvest(rows, path)


def audit_harvest(rows: list[dict[str, Any]], path: Path) -> dict[str, Any]:
    """Audit accepted noncanonical traces, canonical collapse rate, length delta, and strategy diversity."""
    train = {r["id"]: r for r in rows if r["split"] == "train"}
    accepted: dict[str, dict[str, Any]] = {}
    repaired: set[str] = set()
    tries: set[tuple[str, int]] = set()
    fixture = None
    attempts_total = 0
    gen_tokens = 0
    wall_s = 0.0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid, att = rec["id"], rec["attempt"]
        if rid not in train or (rid, att) in tries:
            raise ValueError("invalid noncanonical harvest custody")
        tries.add((rid, att))
        attempts_total += 1
        gen_tokens += int(rec.get("usage", {}).get("completion_tokens", 0))
        wall_s += float(rec.get("seconds", 0.0))
        if fixture is None:
            fixture = rec["fixture"]
        v = verify(train[rid], rec["raw"])
        if rec["finish"] == "length":
            v = dict(v, valid=False, reason="truncated")
        if v["valid"]:
            parsed = _extract_json_strict(rec["raw"])
            accepted[rid] = {"cert": parsed, "verification": v, "attempt": att}
            if att == 1:
                repaired.add(rid)

    exact_matches = 0
    shorter = 0
    jaccards = []
    t_lens, a_lens = [], []
    t_qaucs, a_qaucs = [], []
    macro_used = 0
    ded_count = 0
    for rid, info in accepted.items():
        r = train[rid]
        ana = solve_analytical(r)
        t_cert = info["cert"]
        if canonical(t_cert) == canonical(ana):
            exact_matches += 1
        if r["family"] == "capspike_coda":
            t_ids = {x[0] for x in t_cert["program"]}
            a_ids = {x[0] for x in ana["program"]}
            tl, al = len(t_cert["program"]), len(ana["program"])
            t_qaucs.append(info["verification"]["query_auc"])
            a_qaucs.append(_eval_capspike_program(r, ana["program"], "query")["auc"])
        else:
            t_ids = set(t_cert["steps"])
            a_ids = set(ana["steps"])
            tl, al = len(t_cert["steps"]), len(ana["steps"])
            ded_count += 1
            if info["verification"].get("used_macro"):
                macro_used += 1
        t_lens.append(tl)
        a_lens.append(al)
        if tl < al:
            shorter += 1
        jaccards.append(len(t_ids & a_ids) / float(len(t_ids | a_ids) or 1))

    n_acc = len(accepted)
    return {
        "train_total": len(train),
        "accepted": n_acc,
        "repaired": len(repaired),
        "attempts_total": attempts_total,
        "generated_tokens": gen_tokens,
        "wall_seconds": round(wall_s, 3),
        "fixture": bool(fixture),
        "canonical_collapse_count": exact_matches,
        "canonical_collapse_rate": round(exact_matches / max(1, n_acc), 4),
        "noncanonical_rate": round((n_acc - exact_matches) / max(1, n_acc), 4),
        "shorter_than_analytical_count": shorter,
        "shorter_than_analytical_rate": round(shorter / max(1, n_acc), 4),
        "mean_teacher_length": round(sum(t_lens) / max(1, len(t_lens)), 3),
        "mean_analytical_length": round(sum(a_lens) / max(1, len(a_lens)), 3),
        "mean_op_jaccard_vs_analytical": round(sum(jaccards) / max(1, len(jaccards)), 4),
        "deduction_macro_shortcut_rate": round(macro_used / max(1, ded_count), 4) if ded_count else None,
        "capspike_teacher_mean_query_auc": round(sum(t_qaucs) / max(1, len(t_qaucs)), 4) if t_qaucs else None,
        "capspike_analytical_mean_query_auc": round(sum(a_qaucs) / max(1, len(a_qaucs)), 4) if a_qaucs else None,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--train", type=int, default=12)
    m.add_argument("--dev", type=int, default=8)
    m.add_argument("--salt", default="noncanon-dev-v1")

    h = sub.add_parser("harvest")
    h.add_argument("--roster", type=Path, required=True)
    h.add_argument("--out", type=Path, required=True)
    h.add_argument("--fixture", action="store_true")
    h.add_argument("--url", default="http://127.0.0.1:8080")
    h.add_argument("--gguf", type=Path)
    h.add_argument("--sha256")
    h.add_argument("--server-log", type=Path)
    h.add_argument("--runtime-revision")
    h.add_argument("--loops", type=int, choices=(1, 2, 4))
    h.add_argument("--cache", choices=("per_loop", "last_loop"), default="per_loop")
    h.add_argument("--max-seconds", type=int, default=1800)
    h.add_argument("--max-tokens", type=int, default=256)
    a = p.parse_args()

    if a.cmd == "make":
        rows = make_roster(a.train, a.dev, salt=a.salt)
        with a.out.open("x", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        print(json.dumps({"rows": len(rows), "train": sum(r["split"] == "train" for r in rows), "dev": sum(r["split"] == "dev" for r in rows), "transfer_mod": sum(r["split"] == "transfer_mod" for r in rows)}))
        return 0

    if a.out.exists():
        raise FileExistsError(a.out)
    rows = json.loads(a.roster.read_text(encoding="utf-8"))
    identity = None
    if not a.fixture:
        if not all((a.gguf, a.sha256, a.server_log, a.runtime_revision, a.loops, a.cache)):
            p.error("live run requires explicit local runtime identity and model hash")
        if gym.sha(a.gguf) != a.sha256 or a.server_log.stat().st_size == 0:
            raise ValueError("runtime inventory mismatch")
        gym.endpoint(a.url)
        identity = {
            "model_sha256": a.sha256,
            "model_bytes": a.gguf.stat().st_size,
            "server_log_sha256": gym.sha(a.server_log),
            "runtime_revision": a.runtime_revision,
            "operator_reported_loops": a.loops,
            "cache": a.cache,
            "latent_access": False,
        }
    gym.dump(
        a.out.with_suffix(".manifest.json"),
        {
            "schema": NS,
            "roster_sha256": gym.sha(a.roster),
            "fixture": a.fixture,
            "identity": identity,
            "max_seconds": a.max_seconds,
            "max_tokens": a.max_tokens,
        },
    )
    summary = harvest(rows, a.out, fixture=a.fixture, url=a.url, max_tokens=a.max_tokens, max_seconds=a.max_seconds, identity=identity)
    gym.dump(a.out.with_suffix(".summary.json"), summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
