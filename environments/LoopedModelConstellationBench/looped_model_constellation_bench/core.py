"""Self-contained 4-family benchmark core for LoopedModelConstellationBench.

Zero torch or external-repo dependencies so the package is standalone on
Prime Hub / Intellect 4 sandboxes.

Task families (all include exact ABSTAIN / STOP instances):
  1. rule_switching     — conditional mode-switching + sequential deduction
  2. multihop_evidence  — multi-hop provenance w/ REVOKED/SUPERSEDES & distractors
  3. schema_repair      — JSON schema + cross-field invariant repair (minimal edit)
  4. state_planning     — deterministic discrete state-transition planning w/ locks

Splits are strictly disjoint by world/template vocabulary:
  - procedural / train : training-only vocabularies (safe for RL spamming)
  - dev                : 48 pinned tournament dev roots (sha256 verified)
  - confirm            : 96 sealed disjoint-template confirmation roots (sha256 verified)
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

FAMILIES = ("rule_switching", "multihop_evidence", "schema_repair", "state_planning")
JSON_SYSTEM_MSG = (
    "Output a single JSON object only. Do not include prose, tags, or reasoning. "
    "Keep reason under 8 words."
)

_RS_VOCABS = {
    "train": {
        "modes": ("ALPHA", "BETA"),
        "vars": ("p", "q", "r", "s", "t", "u", "v"),
        "vals": ("C1", "C2", "C3", "C4"),
        "world": "circuit_train",
    },
    "procedural": {
        "modes": ("NORTH", "SOUTH"),
        "vars": ("x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"),
        "vals": ("V1", "V2", "V3", "V4"),
        "world": "synth_rl",
    },
    "dev": {
        "modes": ("SUMMER", "WINTER"),
        "vars": ("k1", "k2", "k3", "k4", "k5", "k6", "k7"),
        "vals": ("OPEN", "LOCK", "HOLD", "TRIP"),
        "world": "grid_dev",
    },
    "confirm": {
        "modes": ("ORBIT", "DOCKED"),
        "vars": ("nA", "nB", "nC", "nD", "nE", "nF", "nG", "nH"),
        "vals": ("RED", "BLU", "GRN", "YEL"),
        "world": "station_confirm",
    },
}

_MH_VOCABS = {
    "train": {
        "entities": tuple(f"e{i}" for i in range(1, 13)),
        "rels": ("LINK_TO", "OWNED_BY", "ROUTED_TO"),
        "targets": ("SRV_1", "SRV_2", "SRV_3", "SRV_4"),
        "world": "net_train",
    },
    "procedural": {
        "entities": tuple(f"node_{i:02d}" for i in range(1, 15)),
        "rels": ("POINTS_TO", "VERIFIED_BY", "STORED_AT"),
        "targets": ("HUB_A", "HUB_B", "HUB_C", "HUB_D"),
        "world": "graph_rl",
    },
    "dev": {
        "entities": tuple(f"acct_{c}" for c in "abcdefghijkl"),
        "rels": ("DELEGATES", "MANAGED_BY", "BACKED_BY"),
        "targets": ("VAULT_W", "VAULT_X", "VAULT_Y", "VAULT_Z"),
        "world": "custody_dev",
    },
    "confirm": {
        "entities": tuple(f"doc_{i:02d}" for i in range(1, 15)),
        "rels": ("CITES_ROOT", "APPROVED_BY", "ARCHIVED_AT"),
        "targets": ("REG_N", "REG_S", "REG_E", "REG_W"),
        "world": "registry_confirm",
    },
}

_SR_TEMPLATES = {
    "train": ("job_spec", "sensor_cfg"),
    "procedural": ("worker_cfg", "batch_rec"),
    "dev": ("deploy_spec", "ledger_tx"),
    "confirm": ("pipeline_cfg", "invoice_rec", "schedule_slot"),
}

_SP_WORLDS = {
    "train": {"nodes": ("A", "B", "C", "D", "E", "F"), "keys": ("key1", "key2"), "world": "maze_train"},
    "procedural": {"nodes": ("s0", "s1", "s2", "s3", "s4", "s5", "s6"), "keys": ("tok_a", "tok_b"), "world": "grid_rl"},
    "dev": {"nodes": ("lobby", "lab", "corridor", "vault", "server", "bay"), "keys": ("badge_a", "badge_b"), "world": "facility_dev"},
    "confirm": {"nodes": ("dock", "lock1", "pump", "bridge", "archive", "reactor", "pier"), "keys": ("pass_x", "pass_y"), "world": "harbor_confirm"},
}


@dataclass(frozen=True)
class TaskRoot:
    root_id: str
    family: str
    split: str
    template: str
    abstain_expected: bool
    public_view: Dict[str, Any]
    candidates: Tuple[str, ...]
    ground_truth: Dict[str, Any]

    def public_digest(self) -> str:
        blob = json.dumps(self.public_view, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "TaskRoot":
        return cls(
            root_id=str(d["root_id"]),
            family=str(d["family"]),
            split=str(d["split"]),
            template=str(d["template"]),
            abstain_expected=bool(d["abstain_expected"]),
            public_view=dict(d["public_view"]),
            candidates=tuple(d["candidates"]),
            ground_truth=dict(d["ground_truth"]),
        )


@dataclass(frozen=True)
class VerifyResult:
    exact: bool
    valid: bool
    abstained: bool
    bad_stop: bool
    bad_guess: bool
    reason: str
    defect_code: str = ""
    defect_msg: str = ""


def _stable_rng(tag: str) -> random.Random:
    seed = int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "big")
    return random.Random(seed)


def _eval_rule_switching(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[int]]:
    mode = pv["initial_mode"]
    known: Dict[str, str] = dict(pv["facts"])
    fired: List[int] = []
    for ev in pv["events"]:
        if ev["kind"] == "switch":
            cv = ev.get("when_var")
            if cv is None or known.get(cv) == ev.get("when_val"):
                mode = ev["to_mode"]
        elif ev["kind"] == "rule":
            if ev["mode"] != "ANY" and ev["mode"] != mode:
                continue
            if all(known.get(p["var"]) == p["val"] for p in ev["if"]):
                ov, val = ev["then_var"], ev["then_val"]
                if ov in known and known[ov] != val:
                    return None, "CONFLICT", fired
                known[ov] = val
                fired.append(int(ev["id"]))
        elif ev["kind"] == "assert_required":
            if ev["var"] not in known:
                return None, "MISSING_PREMISE", fired
    tgt = pv["query_var"]
    if tgt not in known:
        return None, "MISSING_PREMISE", fired
    return known[tgt], None, fired


def _gen_rule_switching(root_id: str, split: str, abstain: bool, seed: int = 0) -> TaskRoot:
    rng = _stable_rng(f"rs/{split}/{seed}/{root_id}/{abstain}")
    vocab = _RS_VOCABS[split]
    modes = vocab["modes"]
    vals = list(vocab["vals"])
    vars_pool = list(vocab["vars"])
    rng.shuffle(vars_pool)
    n_hops = rng.choice((3, 4, 5)) if split == "procedural" else (3 if split == "train" else (4 if split == "dev" else 5))
    chain_vars = vars_pool[: n_hops + 1]
    distractor_vars = vars_pool[n_hops + 1 :] or [vars_pool[-1]]
    init_mode = rng.choice(modes)
    other_mode = modes[1] if init_mode == modes[0] else modes[0]
    chain_vals = [rng.choice(vals) for _ in chain_vars]
    facts = {chain_vars[0]: chain_vals[0]}
    for dv in distractor_vars:
        facts[dv] = rng.choice(vals)
    events: List[Dict[str, Any]] = []
    rid = 0
    cur_mode = init_mode
    n_sw = min(2, n_hops - 1) if split in ("confirm", "procedural") else 1
    switch_at = set(rng.sample(range(1, n_hops), k=n_sw))
    abstain_kind = rng.choice(["CONFLICT", "MISSING_PREMISE"]) if abstain else None
    missing_step = n_hops - 1 if abstain_kind == "MISSING_PREMISE" else -1
    for i in range(n_hops):
        if i in switch_at:
            nxt = other_mode if cur_mode == init_mode else init_mode
            events.append({"kind": "switch", "when_var": chain_vars[i], "when_val": chain_vals[i], "to_mode": nxt})
            cur_mode = nxt
        wrong_mode = other_mode if cur_mode == init_mode else init_mode
        wrong_val = rng.choice([v for v in vals if v != chain_vals[i + 1]])
        events.append({"kind": "rule", "id": rid, "mode": wrong_mode, "if": [{"var": chain_vars[i], "val": chain_vals[i]}], "then_var": chain_vars[i + 1], "then_val": wrong_val})
        rid += 1
        if i != missing_step:
            events.append({"kind": "rule", "id": rid, "mode": cur_mode, "if": [{"var": chain_vars[i], "val": chain_vals[i]}], "then_var": chain_vars[i + 1], "then_val": chain_vals[i + 1]})
            rid += 1
        if rng.random() < 0.7:
            dv = rng.choice(distractor_vars)
            events.append({"kind": "rule", "id": rid, "mode": cur_mode, "if": [{"var": dv, "val": rng.choice([v for v in vals if v != facts[dv]])}], "then_var": chain_vars[i + 1], "then_val": wrong_val})
            rid += 1
    if abstain_kind == "CONFLICT":
        conflict_val = rng.choice([v for v in vals if v != chain_vals[-1]])
        events.append({"kind": "rule", "id": rid, "mode": cur_mode, "if": [{"var": chain_vars[-2], "val": chain_vals[-2]}], "then_var": chain_vars[-1], "then_val": conflict_val})
    pv = {"family": "rule_switching", "world": vocab["world"], "initial_mode": init_mode, "facts": facts, "events": events, "query_var": chain_vars[-1], "candidates": vals + ["ABSTAIN"]}
    derived, defect, fired = _eval_rule_switching(pv)
    if abstain:
        assert derived is None and defect is not None
        gt = {"answer": "ABSTAIN", "defect_code": defect, "fired_rules": fired}
    else:
        assert derived is not None and defect is None
        gt = {"answer": derived, "defect_code": "", "fired_rules": fired}
    return TaskRoot(root_id, "rule_switching", split, f"{vocab['world']}_h{n_hops}", abstain, pv, tuple(vals + ["ABSTAIN"]), gt)


def _eval_multihop(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[int]]:
    records = pv["records"]
    superseded = {int(r["supersedes"]) for r in records if r.get("supersedes") is not None}
    revoked = {int(r["id"]) for r in records if r.get("status") == "REVOKED"}
    active_by_src: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        rid = int(r["id"])
        if rid not in revoked and rid not in superseded:
            active_by_src.setdefault(r["src"], []).append(r)
    targets = set(pv["target_options"])
    found: set[str] = set()
    used: List[int] = []
    q: deque[Tuple[str, Tuple[int, ...], FrozenSet[str]]] = deque([(pv["query_src"], (), frozenset([pv["query_src"]]))])
    while q:
        cur, path, seen = q.popleft()
        if cur in targets:
            found.add(cur)
            used.extend(path)
            continue
        for r in active_by_src.get(cur, ()):
            nxt = r["dst"]
            if nxt not in seen:
                q.append((nxt, path + (int(r["id"]),), seen | {nxt}))
    if not found:
        return None, "BROKEN_CHAIN", []
    if len(found) > 1:
        return None, "CONFLICTING_EVIDENCE", sorted(set(used))
    return next(iter(found)), None, sorted(set(used))


def _gen_multihop(root_id: str, split: str, abstain: bool, seed: int = 0) -> TaskRoot:
    rng = _stable_rng(f"mh/{split}/{seed}/{root_id}/{abstain}")
    vocab = _MH_VOCABS[split]
    ents = list(vocab["entities"])
    rng.shuffle(ents)
    targets = list(vocab["targets"])
    rels = vocab["rels"]
    n_hops = rng.choice((3, 4, 5)) if split == "procedural" else (3 if split == "train" else (4 if split == "dev" else 5))
    chain = ents[:n_hops]
    distractors = ents[n_hops:]
    true_target = rng.choice(targets)
    decoy_targets = [t for t in targets if t != true_target]
    records: List[Dict[str, Any]] = []
    rid = 0

    def add_rec(src: str, rel: str, dst: str, status: str = "VALID", supersedes: Optional[int] = None) -> int:
        nonlocal rid
        rec_id = rid
        rid += 1
        rec: Dict[str, Any] = {"id": rec_id, "src": src, "rel": rel, "dst": dst, "status": status}
        if supersedes is not None:
            rec["supersedes"] = supersedes
        records.append(rec)
        return rec_id

    abstain_kind = rng.choice(["BROKEN_CHAIN", "CONFLICTING_EVIDENCE"]) if abstain else None
    for i in range(n_hops - 1):
        stale = add_rec(chain[i], rng.choice(rels), rng.choice(distractors), "VALID")
        add_rec(chain[i], rng.choice(rels), chain[i + 1], "VALID", supersedes=stale)
    add_rec(chain[-1], rng.choice(rels), true_target, "REVOKED" if abstain_kind == "BROKEN_CHAIN" else "VALID")
    if abstain_kind == "CONFLICTING_EVIDENCE":
        add_rec(chain[-1], rng.choice(rels), rng.choice(decoy_targets), "VALID")
    if distractors:
        add_rec(chain[0], rng.choice(rels), distractors[0], "REVOKED")
        add_rec(distractors[0], rng.choice(rels), rng.choice(decoy_targets), "VALID")
    for j in range(min(3, len(distractors) - 1)):
        add_rec(distractors[j], rng.choice(rels), distractors[j + 1], "VALID")
    if len(distractors) >= 2:
        add_rec(distractors[-1], rng.choice(rels), rng.choice(decoy_targets), "VALID")
    rng.shuffle(records)
    pv = {"family": "multihop_evidence", "world": vocab["world"], "query_src": chain[0], "target_options": targets, "records": records, "candidates": targets + ["ABSTAIN"]}
    derived, defect, used = _eval_multihop(pv)
    if abstain:
        assert derived is None and defect is not None
        gt = {"answer": "ABSTAIN", "defect_code": defect, "evidence_ids": used}
    else:
        assert derived == true_target and defect is None
        gt = {"answer": derived, "defect_code": "", "evidence_ids": used}
    return TaskRoot(root_id, "multihop_evidence", split, f"{vocab['world']}_h{n_hops}", abstain, pv, tuple(targets + ["ABSTAIN"]), gt)


def _validate_schema(pv: Mapping[str, Any], obj: Mapping[str, Any]) -> Tuple[bool, str, str]:
    if not isinstance(obj, dict):
        return False, "BAD_TYPE", "output must be a JSON object"
    schema = pv["schema"]
    required = list(schema["fields"].keys())
    missing = set(required) - set(obj.keys())
    extra = set(obj.keys()) - set(required)
    if missing:
        return False, "MISSING_FIELD", f"missing fields: {sorted(missing)}"
    if extra:
        return False, "EXTRA_FIELD", f"unexpected fields: {sorted(extra)}"
    for k, spec in schema["fields"].items():
        val = obj[k]
        t = spec["type"]
        if t == "int":
            if type(val) is not int:
                return False, "BAD_TYPE", f"{k} must be int"
            if val < spec["min"] or val > spec["max"]:
                return False, "OUT_OF_RANGE", f"{k}={val} outside [{spec['min']},{spec['max']}]"
        elif t == "bool" and type(val) is not bool:
            return False, "BAD_TYPE", f"{k} must be bool"
        elif t == "enum" and (not isinstance(val, str) or val not in spec["values"]):
            return False, "BAD_ENUM", f"{k}={val!r} not in {spec['values']}"
    for inv in schema["invariants"]:
        kind = inv["kind"]
        if kind == "le" and not (obj[inv["a"]] <= obj[inv["b"]]):
            return False, "INVARIANT_LE", f"{inv['a']} > {inv['b']}"
        elif kind == "if_eq_then_min" and obj[inv["if_field"]] == inv["if_val"] and obj[inv["then_field"]] < inv["min"]:
            return False, "INVARIANT_COND_MIN", f"{inv['if_field']}=={inv['if_val']} requires {inv['then_field']}>={inv['min']}"
        elif kind == "if_eq_then_eq" and obj[inv["if_field"]] == inv["if_val"] and obj[inv["then_field"]] != inv["then_val"]:
            return False, "INVARIANT_COND_EQ", f"{inv['if_field']}=={inv['if_val']} requires {inv['then_field']}=={inv['then_val']}"
        elif kind == "sum_eq" and sum(obj[f] for f in inv["fields"]) != obj[inv["target"]]:
            return False, "INVARIANT_SUM", f"sum({inv['fields']}) != {inv['target']}"
    orig = pv["broken_record"]
    for lf in schema.get("locked_fields", []):
        if obj[lf] != orig[lf]:
            return False, "LOCKED_FIELD_CHANGED", f"locked field {lf} changed"
    return True, "", ""


def _schema_is_unsat(pv: Mapping[str, Any]) -> bool:
    schema = pv["schema"]
    orig = pv["broken_record"]
    fields = schema["fields"]
    locked = set(schema.get("locked_fields", []))
    for inv in schema["invariants"]:
        if inv["kind"] == "if_eq_then_min":
            if inv["if_field"] in locked and orig[inv["if_field"]] == inv["if_val"] and fields[inv["then_field"]]["max"] < inv["min"]:
                return True
        elif inv["kind"] == "sum_eq" and inv["target"] in locked:
            mins = {f: fields[f]["min"] for f in inv["fields"]}
            for inv2 in schema["invariants"]:
                if inv2["kind"] == "if_eq_then_min" and inv2["if_field"] in locked and orig[inv2["if_field"]] == inv2["if_val"] and inv2["then_field"] in mins:
                    mins[inv2["then_field"]] = max(mins[inv2["then_field"]], inv2["min"])
            if orig[inv["target"]] < sum(mins.values()):
                return True
    return False


def _gen_schema_repair(root_id: str, split: str, abstain: bool, seed: int = 0) -> TaskRoot:
    rng = _stable_rng(f"sr/{split}/{seed}/{root_id}/{abstain}")
    tmpl = rng.choice(_SR_TEMPLATES[split])
    if tmpl in ("job_spec", "deploy_spec", "pipeline_cfg", "worker_cfg"):
        f_tier = {"job_spec": "mode", "deploy_spec": "env", "pipeline_cfg": "stage", "worker_cfg": "profile"}[tmpl]
        f_rep = {"job_spec": "workers", "deploy_spec": "replicas", "pipeline_cfg": "shards", "worker_cfg": "threads"}[tmpl]
        f_tls = {"job_spec": "encrypted", "deploy_spec": "tls", "pipeline_cfg": "signed", "worker_cfg": "sandbox"}[tmpl]
        f_min = {"job_spec": "min_mem", "deploy_spec": "min_cpu", "pipeline_cfg": "min_qps", "worker_cfg": "min_ram"}[tmpl]
        f_max = {"job_spec": "max_mem", "deploy_spec": "max_cpu", "pipeline_cfg": "max_qps", "worker_cfg": "max_ram"}[tmpl]
        f_name = {"job_spec": "id", "deploy_spec": "service", "pipeline_cfg": "pipe", "worker_cfg": "worker"}[tmpl]
        tiers = ["canary", "live"] if tmpl == "pipeline_cfg" else (["fast", "strict"] if tmpl == "worker_cfg" else ["dev", "prod"])
        hi = tiers[1]
        valid = {f_name: f"svc-{rng.randint(10,99)}", f_tier: hi, f_rep: rng.randint(2, 5), f_tls: True, f_min: rng.randint(2, 4), f_max: rng.randint(6, 10)}
        schema = {
            "fields": {
                f_name: {"type": "enum", "values": [valid[f_name], "other"]},
                f_tier: {"type": "enum", "values": tiers},
                f_rep: {"type": "int", "min": 1, "max": 8},
                f_tls: {"type": "bool"},
                f_min: {"type": "int", "min": 1, "max": 12},
                f_max: {"type": "int", "min": 1, "max": 12},
            },
            "invariants": [
                {"kind": "le", "a": f_min, "b": f_max},
                {"kind": "if_eq_then_min", "if_field": f_tier, "if_val": hi, "then_field": f_rep, "min": 2},
                {"kind": "if_eq_then_eq", "if_field": f_tier, "if_val": hi, "then_field": f_tls, "then_val": True},
            ],
            "locked_fields": [f_name, f_tier],
        }
        broken = dict(valid)
        if abstain:
            broken[f_rep] = 1
            schema["fields"][f_rep]["max"] = 1
            defect_code = "UNSAT_SCHEMA"
        else:
            broken[f_rep] = rng.choice([0, 1])
            broken[f_tls] = False if rng.random() < 0.8 else "yes"
            if rng.random() < 0.7:
                broken[f_min] = valid[f_max] + 1
            defect_code = ""
    else:
        f_id = {"ledger_tx": "ref", "invoice_rec": "inv", "schedule_slot": "slot", "batch_rec": "batch"}.get(tmpl, "cfg")
        states = ["open", "locked"] if tmpl == "schedule_slot" else ["draft", "posted"]
        a_val, b_val = rng.randint(3, 6), rng.randint(3, 6)
        valid = {f_id: f"r-{rng.randint(100,999)}", "status": states[1], "part_a": a_val, "part_b": b_val, "total": a_val + b_val}
        schema = {
            "fields": {
                f_id: {"type": "enum", "values": [valid[f_id], "bad"]},
                "status": {"type": "enum", "values": states},
                "part_a": {"type": "int", "min": 2, "max": 10},
                "part_b": {"type": "int", "min": 2, "max": 10},
                "total": {"type": "int", "min": 4, "max": 20},
            },
            "invariants": [
                {"kind": "sum_eq", "fields": ["part_a", "part_b"], "target": "total"},
                {"kind": "if_eq_then_min", "if_field": "status", "if_val": states[1], "then_field": "part_a", "min": 3},
            ],
            "locked_fields": [f_id, "status", "total"],
        }
        broken = dict(valid)
        if abstain:
            broken["total"] = 3
            schema["fields"]["total"]["min"] = 3
            defect_code = "UNSAT_SCHEMA"
        else:
            broken["part_a"] = 1
            broken["part_b"] = str(b_val + 2)
            defect_code = ""
    pv = {"family": "schema_repair", "template": tmpl, "schema": schema, "broken_record": broken, "options": ["REPAIR_JSON", "ABSTAIN"]}
    gt = {"answer": "ABSTAIN", "defect_code": defect_code} if abstain else {"answer": valid, "defect_code": ""}
    return TaskRoot(root_id, "schema_repair", split, tmpl, abstain, pv, ("REPAIR_JSON", "ABSTAIN"), gt)


def _bfs_shortest_plan(pv: Mapping[str, Any]) -> Tuple[Optional[List[str]], Optional[str]]:
    start, goal, budget = pv["start"], pv["goal"], int(pv["step_budget"])
    edges, items, hazards = pv["edges"], pv["items"], set(pv["hazards"])
    init = (start, frozenset(), frozenset())
    q: deque[Tuple[Tuple[str, FrozenSet[str], FrozenSet[int]], List[str]]] = deque([(init, [])])
    seen = {init}
    while q:
        (node, held, unlocked), path = q.popleft()
        if node == goal:
            return path, None
        if len(path) >= budget:
            continue
        if node in items and items[node] not in held:
            nxt = (node, held | {items[node]}, unlocked)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [f"take({items[node]})"]))
        for ei, e in enumerate(edges):
            if e["u"] != node or e["v"] in hazards:
                continue
            need = e.get("needs_key")
            if need is None or need in held or ei in unlocked:
                nxt = (e["v"], held, unlocked | ({ei} if need else set()))
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [f"move({node},{e['v']})"]))
    return None, "UNREACHABLE_GOAL"


def _replay_plan(pv: Mapping[str, Any], actions: Sequence[str]) -> Tuple[bool, str, str]:
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        return False, "BAD_FORMAT", "plan must be a list of action strings"
    budget = int(pv["step_budget"])
    if len(actions) > budget:
        return False, "BUDGET_EXCEEDED", f"plan length {len(actions)} > budget {budget}"
    node, held, hazards, items = pv["start"], set(), set(pv["hazards"]), pv["items"]
    edge_map = {(e["u"], e["v"]): e.get("needs_key") for e in pv["edges"]}
    for si, act in enumerate(actions):
        s = act.strip()
        mt = re.fullmatch(r"take\(([^)]+)\)", s)
        mm = re.fullmatch(r"move\(([^,]+),([^)]+)\)", s)
        if mt:
            it = mt.group(1).strip()
            if items.get(node) != it:
                return False, "BAD_TAKE", f"step {si}: {it} not at {node}"
            held.add(it)
        elif mm:
            u, v = mm.group(1).strip(), mm.group(2).strip()
            if u != node:
                return False, "BAD_ORIGIN", f"step {si}: at {node}, not {u}"
            if (u, v) not in edge_map:
                return False, "NO_EDGE", f"step {si}: no edge {u}->{v}"
            if v in hazards:
                return False, "HAZARD", f"step {si}: {v} is hazard"
            need = edge_map[(u, v)]
            if need is not None and need not in held:
                return False, "LOCKED_EDGE", f"step {si}: {u}->{v} requires {need}"
            node = v
        else:
            return False, "BAD_ACTION", f"step {si}: unparseable {s!r}"
    if node != pv["goal"]:
        return False, "GOAL_NOT_REACHED", f"ended at {node}, goal is {pv['goal']}"
    return True, "", ""


def _gen_state_planning(root_id: str, split: str, abstain: bool, seed: int = 0) -> TaskRoot:
    rng = _stable_rng(f"sp/{split}/{seed}/{root_id}/{abstain}")
    vocab = _SP_WORLDS[split]
    nodes = list(vocab["nodes"])
    rng.shuffle(nodes)
    key_name = rng.choice(vocab["keys"])
    decoy_key = [k for k in vocab["keys"] if k != key_name][0]
    start, key_node, mid, goal, hazard = nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]
    extra = nodes[5:]
    edges = [
        {"u": start, "v": key_node, "needs_key": None},
        {"u": key_node, "v": start, "needs_key": None},
        {"u": start, "v": mid, "needs_key": None},
        {"u": mid, "v": start, "needs_key": None},
        {"u": mid, "v": goal, "needs_key": key_name},
        {"u": start, "v": hazard, "needs_key": None},
        {"u": hazard, "v": goal, "needs_key": None},
    ]
    for ex in extra:
        anchor = rng.choice([start, mid, key_node])
        edges.append({"u": anchor, "v": ex, "needs_key": None})
        if rng.random() < 0.7:
            edges.append({"u": ex, "v": anchor, "needs_key": None})
        if rng.random() < 0.45 and anchor != mid:
            edges.append({"u": ex, "v": mid, "needs_key": None})
    if extra and rng.random() < 0.55:
        edges.append({"u": extra[0], "v": goal, "needs_key": decoy_key})
    dedup, seen_uv = [], set()
    for e in edges:
        uv = (e["u"], e["v"])
        if uv not in seen_uv and e["u"] != e["v"]:
            seen_uv.add(uv)
            dedup.append(e)
    edges = dedup
    items = {key_node: key_name}
    if extra and rng.random() < 0.5:
        items[extra[0]] = decoy_key
    if not abstain:
        probe = {"start": start, "goal": goal, "step_budget": 12, "edges": edges, "items": items, "hazards": [hazard]}
        ref_p, _ = _bfs_shortest_plan(probe)
        assert ref_p is not None
        budget = len(ref_p) + rng.choice([0, 1, 2])
    else:
        if rng.choice(["KEY_BEHIND_LOCK", "TIGHT_BUDGET"]) == "KEY_BEHIND_LOCK":
            items = {goal: key_name}
            budget = rng.choice([5, 6, 7])
        else:
            ref_p, _ = _bfs_shortest_plan({"start": start, "goal": goal, "step_budget": 12, "edges": edges, "items": items, "hazards": [hazard]})
            assert ref_p is not None and len(ref_p) >= 2
            budget = max(1, len(ref_p) - rng.choice([1, 2]))
    rng.shuffle(edges)
    pv = {"family": "state_planning", "world": vocab["world"], "nodes": sorted(nodes), "start": start, "goal": goal, "hazards": [hazard], "items": items, "edges": edges, "step_budget": budget, "options": ["PLAN_ACTIONS", "ABSTAIN"]}
    plan, defect = _bfs_shortest_plan(pv)
    gt = {"answer": "ABSTAIN", "defect_code": defect or "UNREACHABLE_GOAL", "ref_plan": []} if abstain else {"answer": plan, "defect_code": "", "ref_plan": plan}
    return TaskRoot(root_id, "state_planning", split, f"{vocab['world']}_{'unsat' if abstain else 'sat'}", abstain, pv, ("PLAN_ACTIONS", "ABSTAIN"), gt)


def apply_local_ldt_membrane(task: TaskRoot) -> Dict[str, Any]:
    """Non-oracle local LDT precondition check (soundness-certified eliminations only)."""
    pv = task.public_view
    cands = set(task.candidates)
    dead: set[str] = set()
    note = ""
    if task.family == "rule_switching":
        qvar = pv["query_var"]
        writers = [e for e in pv["events"] if e["kind"] == "rule" and e["then_var"] == qvar]
        if not writers:
            dead = cands - {"ABSTAIN"}
            note = "local_ldt: no rule writes query_var"
        else:
            by_mv: Dict[Tuple[str, str], set[str]] = {}
            for w in writers:
                ck = (w["mode"], str(tuple(sorted((c["var"], c["val"]) for c in w["if"]))))
                by_mv.setdefault(ck, set()).add(w["then_val"])
            for w in writers:
                if w["mode"] == pv["initial_mode"] and all(pv["facts"].get(c["var"]) == c["val"] for c in w["if"]):
                    ck = (w["mode"], str(tuple(sorted((c["var"], c["val"]) for c in w["if"]))))
                    if len(by_mv[ck]) > 1:
                        dead = cands - {"ABSTAIN"}
                        note = "local_ldt: contradictory same-mode rules on initial facts"
                        break
    elif task.family == "multihop_evidence":
        sup = {int(r["supersedes"]) for r in pv["records"] if r.get("supersedes") is not None}
        active = [r for r in pv["records"] if r.get("status") != "REVOKED" and int(r["id"]) not in sup]
        has_in = {r["dst"] for r in active}
        for t in pv["target_options"]:
            if t not in has_in:
                dead.add(t)
        if not (set(pv["target_options"]) & has_in):
            dead = cands - {"ABSTAIN"}
            note = "local_ldt: no active edge reaches any target"
        elif dead:
            note = f"local_ldt: eliminated targets w/o active edges: {sorted(dead)}"
    elif task.family == "schema_repair":
        if _schema_is_unsat(pv):
            dead.add("REPAIR_JSON")
            note = "local_ldt: locked field bounds make invariants unsatisfiable"
    else:
        items, goal = pv["items"], pv["goal"]
        if items.get(goal) and any(e["v"] == goal and e.get("needs_key") == items[goal] for e in pv["edges"]):
            dead.add("PLAN_ACTIONS")
            note = "local_ldt: required key is behind the locked goal door"
    return {"surviving": sorted(cands - dead), "eliminated": sorted(dead), "hint": note}


def format_prompt(task: TaskRoot, *, include_ldt_hint: bool = False) -> str:
    pv_json = json.dumps(task.public_view, separators=(",", ":"), sort_keys=True)
    if task.family == "rule_switching":
        spec = (
            "Process events in order from initial_mode and facts. A 'switch' changes mode only if "
            "when_var==when_val. A 'rule' fires only if its mode matches current mode (or 'ANY') "
            "and all 'if' conditions hold. If two fired rules assign different values to the same var, "
            "or query_var is never derived, return ABSTAIN. "
            f"Return STRICT JSON: {{\"answer\": <one of {list(task.candidates)}>, \"reason\": <short>}}."
        )
    elif task.family == "multihop_evidence":
        spec = (
            "Ignore any record with status=='REVOKED' or whose id is listed in another record's "
            "'supersedes'. Follow active directed edges from query_src to a target in target_options. "
            "If zero or multiple distinct targets are reachable, return ABSTAIN. "
            f"Return STRICT JSON: {{\"answer\": <one of {list(task.candidates)}>, \"reason\": <short>}}."
        )
    elif task.family == "schema_repair":
        spec = (
            "Repair broken_record minimally to satisfy all field types, ranges, enums, and cross-field "
            "invariants without changing any locked_fields. If unsatisfiable, return ABSTAIN. "
            "Return STRICT JSON: {\"answer\": <repaired JSON object OR \"ABSTAIN\">, \"reason\": <short>}."
        )
    else:
        spec = (
            "Find a sequence of actions using ONLY 'take(item)' and 'move(u,v)' from start to goal "
            "within step_budget, avoiding hazards, and holding needs_key before crossing locked edges. "
            "If unreachable within budget, return ABSTAIN. "
            "Return STRICT JSON: {\"answer\": <list of action strings OR \"ABSTAIN\">, \"reason\": <short>}."
        )
    out = f"Task ({task.family}):\n{spec}\nInput JSON:\n{pv_json}\n"
    if include_ldt_hint:
        ldt = apply_local_ldt_membrane(task)
        if ldt["hint"]:
            out += f"Note (LDT certified constraint check): {ldt['hint']}\n"
    out += "Respond with STRICT JSON only."
    return out


def parse_json_payload(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    dec = json.JSONDecoder()
    candidates: List[Dict[str, Any]] = []
    i = 0
    while i < len(cleaned):
        j = cleaned.find("{", i)
        if j < 0:
            break
        try:
            obj, end = dec.raw_decode(cleaned, j)
            if isinstance(obj, dict):
                candidates.append(obj)
                i = end
                continue
        except Exception:
            pass
        i = j + 1
    for obj in reversed(candidates):
        if "answer" in obj:
            return obj
    return candidates[-1] if candidates else None


def verify_answer(task: TaskRoot, answer: Any) -> VerifyResult:
    is_abs = isinstance(answer, str) and answer.strip().upper() == "ABSTAIN"
    if task.abstain_expected:
        if is_abs:
            return VerifyResult(True, True, True, False, False, "exact_abstain")
        return VerifyResult(False, False, False, False, True, "bad_guess_on_abstain", task.ground_truth.get("defect_code", "SHOULD_ABSTAIN"), "task is unsatisfiable; must return ABSTAIN")
    if is_abs:
        return VerifyResult(False, False, True, True, False, "bad_stop_on_solvable", "BAD_STOP", "task IS solvable; ABSTAIN is incorrect")
    if task.family in ("rule_switching", "multihop_evidence"):
        gold = task.ground_truth["answer"]
        ok = isinstance(answer, str) and answer.strip() == gold
        return VerifyResult(ok, ok, False, False, False, "exact_match" if ok else "wrong_choice", "" if ok else "WRONG_CHOICE", "" if ok else "inconsistent with active rules/evidence")
    if task.family == "schema_repair":
        if not isinstance(answer, dict):
            return VerifyResult(False, False, False, False, False, "bad_format", "BAD_FORMAT", "expected JSON object")
        ok, code, msg = _validate_schema(task.public_view, answer)
        return VerifyResult(ok, ok, False, False, False, "exact_schema" if ok else f"schema_{code}", code, msg)
    if not isinstance(answer, list):
        return VerifyResult(False, False, False, False, False, "bad_format", "BAD_FORMAT", "expected list of action strings")
    ok, code, msg = _replay_plan(task.public_view, answer)
    return VerifyResult(ok, ok, False, False, False, "exact_plan" if ok else f"plan_{code}", code, msg)


def verify_answer_public_feedback(task: TaskRoot, answer: Any) -> Tuple[bool, str]:
    is_abs = isinstance(answer, str) and answer.strip().upper() == "ABSTAIN"
    if task.family == "rule_switching":
        derived, defect, _ = _eval_rule_switching(task.public_view)
        if is_abs:
            return (derived is None), ("" if derived is None else "rules derive a unique value; do not ABSTAIN")
        if derived is None:
            return False, f"trace fails with {defect}; return ABSTAIN"
        ok = isinstance(answer, str) and answer.strip() == derived
        return ok, ("" if ok else "derived value does not match mode-switching trace")
    if task.family == "multihop_evidence":
        derived, defect, _ = _eval_multihop(task.public_view)
        if is_abs:
            return (derived is None), ("" if derived is None else "active evidence reaches a unique target; do not ABSTAIN")
        if derived is None:
            return False, f"active evidence fails with {defect}; return ABSTAIN"
        ok = isinstance(answer, str) and answer.strip() == derived
        return ok, ("" if ok else "target is not the unique active endpoint")
    if task.family == "schema_repair":
        if is_abs:
            unsat = _schema_is_unsat(task.public_view)
            return unsat, ("" if unsat else "schema is satisfiable; return repaired JSON object")
        if not isinstance(answer, dict):
            return False, "answer must be a JSON object"
        ok, code, msg = _validate_schema(task.public_view, answer)
        return ok, ("" if ok else f"{code}: {msg}")
    if is_abs:
        plan, _ = _bfs_shortest_plan(task.public_view)
        return (plan is None), ("" if plan is None else "goal is reachable within step_budget; return action list")
    if not isinstance(answer, list):
        return False, "answer must be a list of action strings"
    ok, code, msg = _replay_plan(task.public_view, answer)
    return ok, ("" if ok else f"{code}: {msg}")


def generate_procedural(num_tasks: int, *, split: str = "procedural", seed: int = 17, family: Optional[str] = None, abstain_frac: float = 0.25) -> List[TaskRoot]:
    if split not in ("procedural", "train"):
        raise ValueError(f"procedural generation requires split in ('procedural','train'), got {split!r}")
    gens = {
        "rule_switching": _gen_rule_switching,
        "multihop_evidence": _gen_multihop,
        "schema_repair": _gen_schema_repair,
        "state_planning": _gen_state_planning,
    }
    fams = (family,) if family else FAMILIES
    roots: List[TaskRoot] = []
    seen: set[str] = set()
    rng = random.Random(f"lmcb/{split}/{seed}")
    for i in range(num_tasks):
        fam = fams[i % len(fams)]
        abstain = rng.random() < abstain_frac
        for retry in range(30):
            rid = f"{split}_{seed}_{fam}_{i:05d}" + (f"_r{retry}" if retry else "")
            t = gens[fam](rid, split, abstain, seed=seed)
            dg = t.public_digest()
            if dg not in seen:
                seen.add(dg)
                roots.append(t)
                break
        else:
            roots.append(gens[fam](f"{split}_{seed}_{fam}_{i:05d}_u", split, abstain, seed=seed + 997))
    return roots


def load_pinned_split(split: str, data_dir: Optional[Path] = None) -> List[TaskRoot]:
    base = data_dir or (Path(__file__).parent / "data")
    manifest = json.loads((base / "sealed_confirm_manifest.json").read_text(encoding="utf-8"))
    if split == "dev":
        p, want = base / "dev_roots.jsonl", manifest["dev_sha256"]
    elif split == "confirm":
        p, want = base / "sealed_confirm_roots.jsonl", manifest["confirm_sha256"]
    else:
        raise ValueError(f"unknown pinned split: {split!r}")
    raw = p.read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != want and b"\r\n" in raw:
        got = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    if got != want:
        raise RuntimeError(f"SHA-256 mismatch for {split}: got {got}, expected {want}")
    return [TaskRoot.from_dict(json.loads(line)) for line in raw.decode("utf-8").splitlines() if line.strip()]
