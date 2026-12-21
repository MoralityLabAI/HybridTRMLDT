"""Paired 4-family general-task panel with exact deterministic verifiers.

Families (all include exact ABSTAIN / STOP cases):
  1. rule_switching     — conditional mode-switching + multi-step deduction
  2. multihop_evidence  — multi-hop provenance chains w/ SUPERSEDES/REVOKED & distractors
  3. schema_repair      — JSON schema & cross-field invariant repair (minimal edit)
  4. state_planning     — deterministic discrete state-transition planning w/ locks & budget

Splits are strictly disjoint by task template / world vocabulary:
  - train   : template set A (synthetic neural module training only)
  - dev     : template set B (48 roots: 12/family, 9 solvable + 3 abstain)
  - confirm : template set C (96 roots: 24/family, 18 solvable + 6 abstain; SEALED)

Every arm (neural, LLM standalone, dyad, hybrid) receives the exact same public
evidence (`public_view` / `format_prompt`). Private ground-truth fields live
only in `ground_truth` and are accessed exclusively by the host grader.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from research_gym.core.hybrid import (
    CandidateState,
    HybridMode,
    LatticeProposal,
    certify_and_apply_verified,
)
from research_gym.core.typed_soundness import SoundnessType

FAMILIES = ("rule_switching", "multihop_evidence", "schema_repair", "state_planning")
DEV_PER_FAMILY = 12       # 9 solvable + 3 abstain -> 48 total
CONFIRM_PER_FAMILY = 24   # 18 solvable + 6 abstain -> 96 total

# Tensor dimensions shared with trm_skill_gym.tasks (N=16, FS=20, FB=4, G=8)
N_SLOTS = 16
FS_DIM = 20
FB_DIM = 4
FC_DIM = FS_DIM + FB_DIM
G_DIM = 8

# Disjoint world/template vocabularies per split
_RS_VOCABS = {
    "train": {
        "modes": ("ALPHA", "BETA"),
        "vars": ("p", "q", "r", "s", "t", "u", "v"),
        "vals": ("C1", "C2", "C3", "C4"),
        "world": "circuit_train",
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
        "entities": ("e1", "e2", "e3", "e4", "e5", "e6", "e7", "e8", "e9", "e10", "e11", "e12"),
        "rels": ("LINK_TO", "OWNED_BY", "ROUTED_TO"),
        "targets": ("SRV_1", "SRV_2", "SRV_3", "SRV_4"),
        "world": "net_train",
    },
    "dev": {
        "entities": ("acct_a", "acct_b", "acct_c", "acct_d", "acct_e", "acct_f",
                     "acct_g", "acct_h", "acct_i", "acct_j", "acct_k", "acct_l"),
        "rels": ("DELEGATES", "MANAGED_BY", "BACKED_BY"),
        "targets": ("VAULT_W", "VAULT_X", "VAULT_Y", "VAULT_Z"),
        "world": "custody_dev",
    },
    "confirm": {
        "entities": ("doc_01", "doc_02", "doc_03", "doc_04", "doc_05", "doc_06",
                     "doc_07", "doc_08", "doc_09", "doc_10", "doc_11", "doc_12",
                     "doc_13", "doc_14"),
        "rels": ("CITES_ROOT", "APPROVED_BY", "ARCHIVED_AT"),
        "targets": ("REG_N", "REG_S", "REG_E", "REG_W"),
        "world": "registry_confirm",
    },
}

_SR_TEMPLATES = {
    "train": ("job_spec", "sensor_cfg"),
    "dev": ("deploy_spec", "ledger_tx"),
    "confirm": ("pipeline_cfg", "invoice_rec", "schedule_slot"),
}

_SP_WORLDS = {
    "train": {
        "nodes": ("A", "B", "C", "D", "E", "F"),
        "keys": ("key1", "key2"),
        "world": "maze_train",
    },
    "dev": {
        "nodes": ("lobby", "lab", "corridor", "vault", "server", "bay"),
        "keys": ("badge_a", "badge_b"),
        "world": "facility_dev",
    },
    "confirm": {
        "nodes": ("dock", "lock1", "pump", "bridge", "archive", "reactor", "pier"),
        "keys": ("pass_x", "pass_y"),
        "world": "harbor_confirm",
    },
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

    def to_dict(self) -> Dict[str, Any]:
        return {
            "root_id": self.root_id,
            "family": self.family,
            "split": self.split,
            "template": self.template,
            "abstain_expected": self.abstain_expected,
            "public_view": self.public_view,
            "candidates": list(self.candidates),
            "ground_truth": self.ground_truth,
        }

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


# ---------------------------------------------------------------------------
# Family 1: rule_switching
# ---------------------------------------------------------------------------
def _eval_rule_switching(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[int]]:
    """Exact deterministic evaluator for rule_switching.

    Returns (derived_value_or_None, conflict_or_missing_code, fired_rule_indices).
    """
    mode = pv["initial_mode"]
    known: Dict[str, str] = dict(pv["facts"])
    events = pv["events"]
    # Process mode switches and rule firings sequentially in trace order.
    fired: List[int] = []
    # Build rule lookup per event step.
    for ev in events:
        if ev["kind"] == "switch":
            cond_var = ev.get("when_var")
            cond_val = ev.get("when_val")
            if cond_var is None or known.get(cond_var) == cond_val:
                mode = ev["to_mode"]
        elif ev["kind"] == "rule":
            ridx = int(ev["id"])
            if ev["mode"] != "ANY" and ev["mode"] != mode:
                continue
            if all(known.get(p["var"]) == p["val"] for p in ev["if"]):
                out_var = ev["then_var"]
                out_val = ev["then_val"]
                if out_var in known and known[out_var] != out_val:
                    return None, "CONFLICT", fired
                known[out_var] = out_val
                fired.append(ridx)
        elif ev["kind"] == "assert_required":
            if ev["var"] not in known:
                return None, "MISSING_PREMISE", fired
    target = pv["query_var"]
    if target not in known:
        return None, "MISSING_PREMISE", fired
    return known[target], None, fired


def _gen_rule_switching(root_id: str, split: str, abstain: bool) -> TaskRoot:
    rng = _stable_rng(f"rs/{split}/{root_id}/{abstain}")
    vocab = _RS_VOCABS[split]
    modes = vocab["modes"]
    vals = list(vocab["vals"])
    vars_pool = list(vocab["vars"])
    rng.shuffle(vars_pool)
    n_hops = 3 if split == "train" else (4 if split == "dev" else 5)
    chain_vars = vars_pool[: n_hops + 1]
    distractor_vars = vars_pool[n_hops + 1 :]
    if not distractor_vars:
        distractor_vars = [vars_pool[-1]]

    init_mode = rng.choice(modes)
    other_mode = modes[1] if init_mode == modes[0] else modes[0]
    chain_vals = [rng.choice(vals) for _ in chain_vars]
    facts: Dict[str, str] = {chain_vars[0]: chain_vals[0]}
    for dv in distractor_vars:
        facts[dv] = rng.choice(vals)

    events: List[Dict[str, Any]] = []
    rid = 0
    cur_mode = init_mode
    switch_at = set(rng.sample(range(1, n_hops), k=1 if split != "confirm" else min(2, n_hops - 1)))

    abstain_kind = rng.choice(["CONFLICT", "MISSING_PREMISE"]) if abstain else None
    missing_step = n_hops - 1 if abstain_kind == "MISSING_PREMISE" else -1

    for i in range(n_hops):
        if i in switch_at:
            next_mode = other_mode if cur_mode == init_mode else init_mode
            events.append({
                "kind": "switch",
                "when_var": chain_vars[i],
                "when_val": chain_vals[i],
                "to_mode": next_mode,
            })
            cur_mode = next_mode
        wrong_mode = other_mode if cur_mode == init_mode else init_mode
        # Distractor rule under wrong mode (should NOT fire)
        wrong_val = rng.choice([v for v in vals if v != chain_vals[i + 1]])
        events.append({
            "kind": "rule",
            "id": rid,
            "mode": wrong_mode,
            "if": [{"var": chain_vars[i], "val": chain_vals[i]}],
            "then_var": chain_vars[i + 1],
            "then_val": wrong_val,
        })
        rid += 1
        # Real rule (omitted if missing_step)
        if i != missing_step:
            events.append({
                "kind": "rule",
                "id": rid,
                "mode": cur_mode,
                "if": [{"var": chain_vars[i], "val": chain_vals[i]}],
                "then_var": chain_vars[i + 1],
                "then_val": chain_vals[i + 1],
            })
            rid += 1
        # Extra irrelevant decoy rule using distractor var
        if rng.random() < 0.7:
            dv = rng.choice(distractor_vars)
            events.append({
                "kind": "rule",
                "id": rid,
                "mode": cur_mode,
                "if": [{"var": dv, "val": rng.choice([v for v in vals if v != facts[dv]])}],
                "then_var": chain_vars[i + 1],
                "then_val": wrong_val,
            })
            rid += 1

    # Inject explicit active-mode contradiction for CONFLICT abstain
    if abstain_kind == "CONFLICT":
        conflict_val = rng.choice([v for v in vals if v != chain_vals[-1]])
        events.append({
            "kind": "rule",
            "id": rid,
            "mode": cur_mode,
            "if": [{"var": chain_vars[-2], "val": chain_vals[-2]}],
            "then_var": chain_vars[-1],
            "then_val": conflict_val,
        })
        rid += 1

    pv = {
        "family": "rule_switching",
        "world": vocab["world"],
        "initial_mode": init_mode,
        "facts": facts,
        "events": events,
        "query_var": chain_vars[-1],
        "candidates": vals + ["ABSTAIN"],
    }
    derived, defect, fired = _eval_rule_switching(pv)
    if abstain:
        assert derived is None and defect is not None
        gt = {"answer": "ABSTAIN", "defect_code": defect, "fired_rules": fired}
    else:
        assert derived is not None and defect is None
        gt = {"answer": derived, "defect_code": "", "fired_rules": fired}
    return TaskRoot(
        root_id=root_id,
        family="rule_switching",
        split=split,
        template=f"{vocab['world']}_h{n_hops}",
        abstain_expected=abstain,
        public_view=pv,
        candidates=tuple(vals + ["ABSTAIN"]),
        ground_truth=gt,
    )


# ---------------------------------------------------------------------------
# Family 2: multihop_evidence
# ---------------------------------------------------------------------------
def _eval_multihop(pv: Mapping[str, Any]) -> Tuple[Optional[str], Optional[str], List[int]]:
    """Exact provenance evaluator applying REVOKED and SUPERSEDES overrides."""
    records = pv["records"]
    superseded: set[int] = set()
    revoked: set[int] = set()
    for r in records:
        if r.get("status") == "REVOKED":
            revoked.add(int(r["id"]))
        if r.get("supersedes") is not None:
            superseded.add(int(r["supersedes"]))
    active_by_src: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        rid = int(r["id"])
        if rid in revoked or rid in superseded:
            continue
        active_by_src.setdefault(r["src"], []).append(r)

    targets = set(pv["target_options"])
    start = pv["query_src"]
    # BFS / DFS tracking all reachable terminal targets
    found_targets: set[str] = set()
    used_edges: List[int] = []
    q: deque[Tuple[str, Tuple[int, ...], FrozenSet[str]]] = deque([(start, (), frozenset([start]))])
    while q:
        cur, path, seen = q.popleft()
        if cur in targets:
            found_targets.add(cur)
            used_edges.extend(path)
            continue
        for r in active_by_src.get(cur, ()):
            nxt = r["dst"]
            if nxt in seen:
                continue
            q.append((nxt, path + (int(r["id"]),), seen | {nxt}))

    if len(found_targets) == 0:
        return None, "BROKEN_CHAIN", []
    if len(found_targets) > 1:
        return None, "CONFLICTING_EVIDENCE", sorted(set(used_edges))
    return next(iter(found_targets)), None, sorted(set(used_edges))


def _gen_multihop(root_id: str, split: str, abstain: bool) -> TaskRoot:
    rng = _stable_rng(f"mh/{split}/{root_id}/{abstain}")
    vocab = _MH_VOCABS[split]
    ents = list(vocab["entities"])
    rng.shuffle(ents)
    targets = list(vocab["targets"])
    rels = vocab["rels"]
    n_hops = 3 if split == "train" else (4 if split == "dev" else 5)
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
    # Build stale decoy edges that get superseded
    for i in range(n_hops - 1):
        stale = add_rec(chain[i], rng.choice(rels), rng.choice(distractors), "VALID")
        add_rec(chain[i], rng.choice(rels), chain[i + 1], "VALID", supersedes=stale)

    # Final hop
    final_id = add_rec(chain[-1], rng.choice(rels), true_target, "VALID")
    if abstain_kind == "BROKEN_CHAIN":
        records[-1]["status"] = "REVOKED"
    elif abstain_kind == "CONFLICTING_EVIDENCE":
        add_rec(chain[-1], rng.choice(rels), rng.choice(decoy_targets), "VALID")

    # Add decoy chain from mid-node or stale source + revoked traps
    if distractors:
        add_rec(chain[0], rng.choice(rels), distractors[0], "REVOKED")
        add_rec(distractors[0], rng.choice(rels), rng.choice(decoy_targets), "VALID")
    for j in range(min(3, len(distractors) - 1)):
        add_rec(distractors[j], rng.choice(rels), distractors[j + 1], "VALID")
    # Distractor target edge from an unreachable entity
    if len(distractors) >= 2:
        add_rec(distractors[-1], rng.choice(rels), rng.choice(decoy_targets), "VALID")
    # Shuffle record display order so position gives no cue
    rng.shuffle(records)

    pv = {
        "family": "multihop_evidence",
        "world": vocab["world"],
        "query_src": chain[0],
        "target_options": targets,
        "records": records,
        "candidates": targets + ["ABSTAIN"],
    }
    derived, defect, used = _eval_multihop(pv)
    if abstain:
        assert derived is None and defect is not None
        gt = {"answer": "ABSTAIN", "defect_code": defect, "evidence_ids": used}
    else:
        assert derived == true_target and defect is None
        gt = {"answer": derived, "defect_code": "", "evidence_ids": used}
    return TaskRoot(
        root_id=root_id,
        family="multihop_evidence",
        split=split,
        template=f"{vocab['world']}_h{n_hops}",
        abstain_expected=abstain,
        public_view=pv,
        candidates=tuple(targets + ["ABSTAIN"]),
        ground_truth=gt,
    )


# ---------------------------------------------------------------------------
# Family 3: schema_repair
# ---------------------------------------------------------------------------
def _validate_schema(pv: Mapping[str, Any], obj: Mapping[str, Any]) -> Tuple[bool, str, str]:
    """Validate candidate repaired JSON object against schema + invariants + minimal edit."""
    if not isinstance(obj, dict):
        return False, "BAD_TYPE", "output must be a JSON object"
    schema = pv["schema"]
    required = list(schema["fields"].keys())
    extra = set(obj.keys()) - set(required)
    missing = set(required) - set(obj.keys())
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
        elif t == "bool":
            if type(val) is not bool:
                return False, "BAD_TYPE", f"{k} must be bool"
        elif t == "enum":
            if not isinstance(val, str) or val not in spec["values"]:
                return False, "BAD_ENUM", f"{k}={val!r} not in {spec['values']}"

    # Cross-field invariants
    for inv in schema["invariants"]:
        kind = inv["kind"]
        if kind == "le":
            if not (obj[inv["a"]] <= obj[inv["b"]]):
                return False, "INVARIANT_LE", f"{inv['a']} ({obj[inv['a']]}) > {inv['b']} ({obj[inv['b']]})"
        elif kind == "if_eq_then_min":
            if obj[inv["if_field"]] == inv["if_val"] and obj[inv["then_field"]] < inv["min"]:
                return False, "INVARIANT_COND_MIN", f"{inv['if_field']}=={inv['if_val']} requires {inv['then_field']}>={inv['min']}"
        elif kind == "if_eq_then_eq":
            if obj[inv["if_field"]] == inv["if_val"] and obj[inv["then_field"]] != inv["then_val"]:
                return False, "INVARIANT_COND_EQ", f"{inv['if_field']}=={inv['if_val']} requires {inv['then_field']}=={inv['then_val']}"
        elif kind == "sum_eq":
            total = sum(obj[f] for f in inv["fields"])
            if total != obj[inv["target"]]:
                return False, "INVARIANT_SUM", f"sum({inv['fields']})={total} != {inv['target']}={obj[inv['target']]}"

    # Minimal preservation check: locked immutable fields may not change
    orig = pv["broken_record"]
    for lf in schema.get("locked_fields", []):
        if obj[lf] != orig[lf]:
            return False, "LOCKED_FIELD_CHANGED", f"locked field {lf} changed from {orig[lf]!r} to {obj[lf]!r}"
    return True, "", ""


def _gen_schema_repair(root_id: str, split: str, abstain: bool) -> TaskRoot:
    rng = _stable_rng(f"sr/{split}/{root_id}/{abstain}")
    tmpl = rng.choice(_SR_TEMPLATES[split])

    if tmpl in ("job_spec", "deploy_spec", "pipeline_cfg"):
        f_tier = "mode" if tmpl == "job_spec" else ("env" if tmpl == "deploy_spec" else "stage")
        f_rep = "workers" if tmpl == "job_spec" else ("replicas" if tmpl == "deploy_spec" else "shards")
        f_tls = "encrypted" if tmpl == "job_spec" else ("tls" if tmpl == "deploy_spec" else "signed")
        f_min = "min_mem" if tmpl == "job_spec" else ("min_cpu" if tmpl == "deploy_spec" else "min_qps")
        f_max = "max_mem" if tmpl == "job_spec" else ("max_cpu" if tmpl == "deploy_spec" else "max_qps")
        f_name = "id" if tmpl == "job_spec" else ("service" if tmpl == "deploy_spec" else "pipe")
        tiers = ["dev", "prod"] if tmpl != "pipeline_cfg" else ["canary", "live"]
        hi = tiers[1]
        valid = {
            f_name: f"svc-{rng.randint(10,99)}",
            f_tier: hi,
            f_rep: rng.randint(2, 5),
            f_tls: True,
            f_min: rng.randint(2, 4),
            f_max: rng.randint(6, 10),
        }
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
            # Make locked field demand impossible bounds: min_cpu locked > max_cpu upper cap OR rep capped < 2
            broken[f_rep] = 1
            schema["fields"][f_rep]["max"] = 1
            defect_code = "UNSAT_SCHEMA"
        else:
            # Inject 2-3 repairable defects
            broken[f_rep] = rng.choice([0, 1])  # range or cond violation
            broken[f_tls] = False if rng.random() < 0.8 else "yes"  # cond or type violation
            if rng.random() < 0.7:
                broken[f_min] = valid[f_max] + 1  # le invariant violation
            defect_code = ""
    else:
        # Allocation / ledger / invoice / schedule sum schema
        f_id = "ref" if tmpl == "ledger_tx" else ("inv" if tmpl == "invoice_rec" else ("slot" if tmpl == "schedule_slot" else "cfg"))
        f_a, f_b, f_tot = "part_a", "part_b", "total"
        f_state = "status"
        states = ["draft", "posted"] if tmpl != "schedule_slot" else ["open", "locked"]
        a_val = rng.randint(3, 6)
        b_val = rng.randint(3, 6)
        valid = {f_id: f"r-{rng.randint(100,999)}", f_state: states[1], f_a: a_val, f_b: b_val, f_tot: a_val + b_val}
        schema = {
            "fields": {
                f_id: {"type": "enum", "values": [valid[f_id], "bad"]},
                f_state: {"type": "enum", "values": states},
                f_a: {"type": "int", "min": 2, "max": 10},
                f_b: {"type": "int", "min": 2, "max": 10},
                f_tot: {"type": "int", "min": 4, "max": 20},
            },
            "invariants": [
                {"kind": "sum_eq", "fields": [f_a, f_b], "target": f_tot},
                {"kind": "if_eq_then_min", "if_field": f_state, "if_val": states[1], "then_field": f_a, "min": 3},
            ],
            "locked_fields": [f_id, f_state, f_tot],
        }
        broken = dict(valid)
        if abstain:
            # Total strictly smaller than min(a)+min(b) = 3+2 = 5 -> locked total=3
            broken[f_tot] = 3
            schema["fields"][f_tot]["min"] = 3
            defect_code = "UNSAT_SCHEMA"
        else:
            broken[f_a] = 1  # violates min & sum
            broken[f_b] = str(b_val + 2)  # violates type & sum
            defect_code = ""

    pv = {
        "family": "schema_repair",
        "template": tmpl,
        "schema": schema,
        "broken_record": broken,
        "options": ["REPAIR_JSON", "ABSTAIN"],
    }
    if not abstain:
        ok, code, msg = _validate_schema(pv, valid)
        assert ok, f"bug in generated valid schema: {code} {msg}"
        gt = {"answer": valid, "defect_code": ""}
    else:
        gt = {"answer": "ABSTAIN", "defect_code": defect_code}
    return TaskRoot(
        root_id=root_id,
        family="schema_repair",
        split=split,
        template=tmpl,
        abstain_expected=abstain,
        public_view=pv,
        candidates=("REPAIR_JSON", "ABSTAIN"),
        ground_truth=gt,
    )


# ---------------------------------------------------------------------------
# Family 4: state_planning
# ---------------------------------------------------------------------------
def _bfs_shortest_plan(pv: Mapping[str, Any]) -> Tuple[Optional[List[str]], Optional[str]]:
    """Exact BFS shortest valid plan under locks, hazards, and energy budget."""
    start = pv["start"]
    goal = pv["goal"]
    budget = int(pv["step_budget"])
    edges = pv["edges"]       # list of {u, v, needs_key (or None), directed}
    items = pv["items"]       # node -> item
    hazards = set(pv["hazards"])

    init = (start, frozenset(), frozenset())  # (node, held_keys, unlocked_edges)
    q: deque[Tuple[Tuple[str, FrozenSet[str], FrozenSet[int]], List[str]]] = deque([(init, [])])
    seen: set[Tuple[str, FrozenSet[str], FrozenSet[int]]] = {init}
    while q:
        (node, held, unlocked), path = q.popleft()
        if node == goal:
            return path, None
        if len(path) >= budget:
            continue
        # take item
        if node in items and items[node] not in held:
            nxt = (node, held | {items[node]}, unlocked)
            if nxt not in seen:
                seen.add(nxt)
                q.append((nxt, path + [f"take({items[node]})"]))
        # traverse edges
        for ei, e in enumerate(edges):
            if e["u"] != node:
                continue
            v = e["v"]
            if v in hazards:
                continue
            need = e.get("needs_key")
            if need is None or need in held or ei in unlocked:
                nxt = (v, held, unlocked | ({ei} if need else set()))
                if nxt not in seen:
                    seen.add(nxt)
                    q.append((nxt, path + [f"move({node},{v})"]))
    return None, "UNREACHABLE_GOAL"


def _replay_plan(pv: Mapping[str, Any], actions: Sequence[str]) -> Tuple[bool, str, str]:
    if not isinstance(actions, list) or not all(isinstance(a, str) for a in actions):
        return False, "BAD_FORMAT", "plan must be a list of action strings"
    budget = int(pv["step_budget"])
    if len(actions) > budget:
        return False, "BUDGET_EXCEEDED", f"plan length {len(actions)} > budget {budget}"
    node = pv["start"]
    held: set[str] = set()
    hazards = set(pv["hazards"])
    items = pv["items"]
    edge_map: Dict[Tuple[str, str], Optional[str]] = {}
    for e in pv["edges"]:
        edge_map[(e["u"], e["v"])] = e.get("needs_key")

    for step_i, act in enumerate(actions):
        s = act.strip()
        m_take = re.fullmatch(r"take\(([^)]+)\)", s)
        m_move = re.fullmatch(r"move\(([^,]+),([^)]+)\)", s)
        if m_take:
            it = m_take.group(1).strip()
            if items.get(node) != it:
                return False, "BAD_TAKE", f"step {step_i}: item {it} not at {node}"
            held.add(it)
        elif m_move:
            u, v = m_move.group(1).strip(), m_move.group(2).strip()
            if u != node:
                return False, "BAD_ORIGIN", f"step {step_i}: at {node}, cannot move from {u}"
            if (u, v) not in edge_map:
                return False, "NO_EDGE", f"step {step_i}: no edge {u}->{v}"
            if v in hazards:
                return False, "HAZARD", f"step {step_i}: {v} is a hazard state"
            need = edge_map[(u, v)]
            if need is not None and need not in held:
                return False, "LOCKED_EDGE", f"step {step_i}: edge {u}->{v} requires key {need}"
            node = v
        else:
            return False, "BAD_ACTION", f"step {step_i}: unparseable action {s!r}"
    if node != pv["goal"]:
        return False, "GOAL_NOT_REACHED", f"ended at {node}, goal is {pv['goal']}"
    return True, "", ""


def _gen_state_planning(root_id: str, split: str, abstain: bool) -> TaskRoot:
    rng = _stable_rng(f"sp/{split}/{root_id}/{abstain}")
    vocab = _SP_WORLDS[split]
    nodes = list(vocab["nodes"])
    rng.shuffle(nodes)
    key_name = rng.choice(vocab["keys"])
    decoy_key = [k for k in vocab["keys"] if k != key_name][0] if len(vocab["keys"]) > 1 else key_name + "_old"
    start, key_node, mid, goal, hazard = nodes[0], nodes[1], nodes[2], nodes[3], nodes[4]
    extra = nodes[5:]

    edges: List[Dict[str, Any]] = [
        {"u": start, "v": key_node, "needs_key": None},
        {"u": key_node, "v": start, "needs_key": None},
        {"u": start, "v": mid, "needs_key": None},
        {"u": mid, "v": start, "needs_key": None},
        {"u": mid, "v": goal, "needs_key": key_name},
        {"u": start, "v": hazard, "needs_key": None},
        {"u": hazard, "v": goal, "needs_key": None},
    ]
    # Add diverse randomized distractor & shortcut edges
    if extra:
        for ex in extra:
            anchor = rng.choice([start, mid, key_node])
            edges.append({"u": anchor, "v": ex, "needs_key": None})
            if rng.random() < 0.7:
                edges.append({"u": ex, "v": anchor, "needs_key": None})
            if rng.random() < 0.45 and anchor != mid:
                edges.append({"u": ex, "v": mid, "needs_key": None})
            if rng.random() < 0.35:
                edges.append({"u": ex, "v": hazard, "needs_key": None})
    # Optional decoy edge requiring decoy key
    if extra and rng.random() < 0.55:
        edges.append({"u": extra[0], "v": goal, "needs_key": decoy_key})

    # Deduplicate directed edges preserving order
    dedup: List[Dict[str, Any]] = []
    seen_uv: set[Tuple[str, str]] = set()
    for e in edges:
        uv = (e["u"], e["v"])
        if uv not in seen_uv and e["u"] != e["v"]:
            seen_uv.add(uv)
            dedup.append(e)
    edges = dedup

    items: Dict[str, str] = {key_node: key_name}
    if extra and rng.random() < 0.5:
        items[extra[0]] = decoy_key

    # Compute exact shortest solvable distance first, then set tight budget
    if not abstain:
        probe_pv = {
            "start": start, "goal": goal, "step_budget": 12,
            "edges": edges, "items": items, "hazards": [hazard],
        }
        ref_p, _ = _bfs_shortest_plan(probe_pv)
        if ref_p is None:
            # Ensure clean reachable key path
            edges.append({"u": key_node, "v": start, "needs_key": None})
            ref_p, _ = _bfs_shortest_plan({**probe_pv, "edges": edges})
        assert ref_p is not None
        slack = rng.choice([0, 1, 2])
        budget = len(ref_p) + slack
    else:
        abstain_kind = rng.choice(["KEY_BEHIND_LOCK", "TIGHT_BUDGET"])
        if abstain_kind == "KEY_BEHIND_LOCK":
            items = {goal: key_name}
            budget = rng.choice([5, 6, 7])
        else:
            probe_pv = {
                "start": start, "goal": goal, "step_budget": 12,
                "edges": edges, "items": items, "hazards": [hazard],
            }
            ref_p, _ = _bfs_shortest_plan(probe_pv)
            assert ref_p is not None and len(ref_p) >= 2
            budget = max(1, len(ref_p) - rng.choice([1, 2]))

    rng.shuffle(edges)
    pv = {
        "family": "state_planning",
        "world": vocab["world"],
        "nodes": sorted(nodes),
        "start": start,
        "goal": goal,
        "hazards": [hazard],
        "items": items,
        "edges": edges,
        "step_budget": budget,
        "options": ["PLAN_ACTIONS", "ABSTAIN"],
    }
    plan, defect = _bfs_shortest_plan(pv)
    if abstain:
        assert plan is None and defect is not None, f"expected unsat, got {plan}"
        gt = {"answer": "ABSTAIN", "defect_code": defect, "ref_plan": []}
    else:
        assert plan is not None
        ok, c, m = _replay_plan(pv, plan)
        assert ok, f"generated invalid plan: {c} {m}"
        gt = {"answer": plan, "defect_code": "", "ref_plan": plan}
    return TaskRoot(
        root_id=root_id,
        family="state_planning",
        split=split,
        template=f"{vocab['world']}_{'unsat' if abstain else 'sat'}",
        abstain_expected=abstain,
        public_view=pv,
        candidates=("PLAN_ACTIONS", "ABSTAIN"),
        ground_truth=gt,
    )


# ---------------------------------------------------------------------------
# Public prompt + exact verifier + LDT membrane + tensor encoder
# ---------------------------------------------------------------------------
def format_prompt(task: TaskRoot, defect_feedback: Optional[str] = None, prev_answer: Any = None) -> str:
    """Identical public prompt across all LLM arms (zero hidden info)."""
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
    msg = f"Task ({task.family}):\n{spec}\nInput JSON:\n{pv_json}\n"
    if prev_answer is not None and defect_feedback:
        msg += (
            f"\nPrevious attempt: {json.dumps(prev_answer, separators=(',', ':'))}\n"
            f"Defect to fix: {defect_feedback}\n"
            "Return a corrected STRICT JSON object only.\n"
        )
    else:
        msg += "Respond with STRICT JSON only."
    return msg


def format_checker_prompt(task: TaskRoot, proposed_answer: Any) -> str:
    """Bounded one-defect checker prompt (identical evidence access)."""
    pv_json = json.dumps(task.public_view, separators=(",", ":"), sort_keys=True)
    ans_json = json.dumps(proposed_answer, separators=(",", ":"))
    return (
        f"You are a bounded checker for {task.family}. You see the exact same input.\n"
        f"Input JSON:\n{pv_json}\n"
        f"Proposed answer: {ans_json}\n"
        "Check if the answer is completely valid (including whether ABSTAIN is right or wrong). "
        "Return STRICT JSON only: {\"verdict\": \"PASS\" or \"FAIL\", \"defect\": <one short actionable defect or empty>}."
    )


def parse_json_payload(text: str) -> Optional[Dict[str, Any]]:
    """Extract the last valid JSON object from model output (strips <think> blocks)."""
    if not text:
        return None
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    # Try fenced block first, then balanced braces from end
    for m in reversed(list(re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL))):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Scan for JSON objects
    dec = json.JSONDecoder()
    best: Optional[Dict[str, Any]] = None
    for i, ch in enumerate(cleaned):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(cleaned[i:])
                if isinstance(obj, dict):
                    best = obj
            except Exception:
                continue
    return best


def verify_answer(task: TaskRoot, answer: Any) -> VerifyResult:
    """Exact deterministic host verifier & grader."""
    is_abs = isinstance(answer, str) and answer.strip().upper() == "ABSTAIN"
    if task.abstain_expected:
        if is_abs:
            return VerifyResult(True, True, True, False, False, "exact_abstain")
        return VerifyResult(
            False, False, False, False, True, "bad_guess_on_abstain",
            defect_code=task.ground_truth.get("defect_code", "SHOULD_ABSTAIN"),
            defect_msg=f"task is unsatisfiable/ambiguous ({task.ground_truth.get('defect_code')}); must return ABSTAIN",
        )
    # Solvable task
    if is_abs:
        return VerifyResult(
            False, False, True, True, False, "bad_stop_on_solvable",
            defect_code="BAD_STOP",
            defect_msg="task IS solvable; ABSTAIN is incorrect",
        )
    if task.family in ("rule_switching", "multihop_evidence"):
        gold = task.ground_truth["answer"]
        if isinstance(answer, str) and answer.strip() == gold:
            return VerifyResult(True, True, False, False, False, "exact_match")
        return VerifyResult(
            False, False, False, False, False, "wrong_choice",
            defect_code="WRONG_CHOICE",
            defect_msg=f"answer {answer!r} is inconsistent with active rules/evidence",
        )
    if task.family == "schema_repair":
        if not isinstance(answer, dict):
            return VerifyResult(False, False, False, False, False, "bad_format",
                                defect_code="BAD_FORMAT", defect_msg="expected a JSON object")
        ok, code, msg = _validate_schema(task.public_view, answer)
        return VerifyResult(ok, ok, False, False, False, "exact_schema" if ok else f"schema_{code}",
                            defect_code=code, defect_msg=msg)
    # state_planning
    if not isinstance(answer, list):
        return VerifyResult(False, False, False, False, False, "bad_format",
                            defect_code="BAD_FORMAT", defect_msg="expected a list of action strings")
    ok, code, msg = _replay_plan(task.public_view, answer)
    return VerifyResult(ok, ok, False, False, False, "exact_plan" if ok else f"plan_{code}",
                        defect_code=code, defect_msg=msg)


def verify_answer_public_feedback(task: TaskRoot, answer: Any) -> Tuple[bool, str]:
    """Tool-level public verifier (returns valid?, actionable defect message — NO gold answer leak)."""
    is_abs = isinstance(answer, str) and answer.strip().upper() == "ABSTAIN"
    if task.family == "rule_switching":
        derived, defect, _ = _eval_rule_switching(task.public_view)
        if is_abs:
            return (derived is None), ("" if derived is None else "rules derive a unique value; do not ABSTAIN")
        if derived is None:
            return False, f"trace fails with {defect}; return ABSTAIN"
        return (isinstance(answer, str) and answer.strip() == derived), (
            "" if (isinstance(answer, str) and answer.strip() == derived)
            else "derived value does not match sequential mode-switching rule trace"
        )
    if task.family == "multihop_evidence":
        derived, defect, _ = _eval_multihop(task.public_view)
        if is_abs:
            return (derived is None), ("" if derived is None else "active evidence reaches a unique target; do not ABSTAIN")
        if derived is None:
            return False, f"active evidence fails with {defect}; return ABSTAIN"
        return (isinstance(answer, str) and answer.strip() == derived), (
            "" if (isinstance(answer, str) and answer.strip() == derived)
            else "target is not the unique active endpoint after REVOKED/SUPERSEDES filtering"
        )
    if task.family == "schema_repair":
        if is_abs:
            # Exact check for locked unsat
            unsat = _schema_is_unsat(task.public_view)
            return unsat, ("" if unsat else "schema is satisfiable; return a repaired JSON object")
        if not isinstance(answer, dict):
            return False, "answer must be a JSON object"
        ok, code, msg = _validate_schema(task.public_view, answer)
        return ok, ("" if ok else f"{code}: {msg}")
    # state_planning
    if is_abs:
        plan, defect = _bfs_shortest_plan(task.public_view)
        return (plan is None), ("" if plan is None else "goal is reachable within step_budget; return a valid action list")
    if not isinstance(answer, list):
        return False, "answer must be a list of action strings"
    ok, code, msg = _replay_plan(task.public_view, answer)
    return ok, ("" if ok else f"{code}: {msg}")


def _schema_is_unsat(pv: Mapping[str, Any]) -> bool:
    schema = pv["schema"]
    orig = pv["broken_record"]
    fields = schema["fields"]
    # Check locked fields against conditional invariants
    locked = set(schema.get("locked_fields", []))
    for inv in schema["invariants"]:
        if inv["kind"] == "if_eq_then_min":
            if inv["if_field"] in locked and orig[inv["if_field"]] == inv["if_val"]:
                if fields[inv["then_field"]]["max"] < inv["min"]:
                    return True
        elif inv["kind"] == "sum_eq":
            if inv["target"] in locked:
                # Compute min sum under conditional minimums
                mins = {f: fields[f]["min"] for f in inv["fields"]}
                for inv2 in schema["invariants"]:
                    if inv2["kind"] == "if_eq_then_min" and inv2["if_field"] in locked:
                        if orig[inv2["if_field"]] == inv2["if_val"] and inv2["then_field"] in mins:
                            mins[inv2["then_field"]] = max(mins[inv2["then_field"]], inv2["min"])
                if orig[inv["target"]] < sum(mins.values()):
                    return True
    return False


# ---------------------------------------------------------------------------
# LDT Membrane integration (uses real research_gym.core.hybrid!)
# ---------------------------------------------------------------------------
def apply_ldt_membrane(task: TaskRoot, max_rounds: int = 2) -> Dict[str, Any]:
    """Run LDT refinement strictly through `certify_and_apply_verified`.

    Eliminates ONLY candidates provably dead under exact public mechanics.
    Returns certified surviving candidate set, checks count, and defect hint.
    """
    pv = task.public_view
    cands = frozenset(task.candidates)
    current = CandidateState({"actions": cands})
    checks = 0
    eliminated: List[str] = []
    hint = ""

    def verifier(proposal: LatticeProposal, ctx: Any) -> SoundnessType | None:
        nonlocal checks
        checks += 1
        t, cur = ctx
        after = proposal.proposed_state
        if not after.is_refinement_of(cur):
            return None
        removed = cur.domains["actions"] - after.domains["actions"]
        for tok in removed:
            if not _is_sound_dead(t, tok):
                return SoundnessType.UNKNOWN
        return SoundnessType.ENV_SOUND_DEAD

    for _ in range(max_rounds):
        keep = {tok for tok in current.domains["actions"] if not _is_sound_dead(task, tok)}
        if not keep:
            break
        if keep == set(current.domains["actions"]):
            break
        removed_now = sorted(current.domains["actions"] - keep)
        prop = LatticeProposal(
            proposed_state=CandidateState({"actions": frozenset(keep)}),
            soundness=SoundnessType.UNKNOWN,
            mode=HybridMode.DEDUCE,
        )
        res = certify_and_apply_verified(
            current, prop, provenance_verifier=verifier, verifier_context=(task, current)
        )
        if not res.accepted:
            break
        current = res.after
        eliminated.extend(removed_now)

    surviving = sorted(current.domains["actions"])
    if surviving == ["ABSTAIN"]:
        hint = "LDT certified all non-ABSTAIN options unsound under public mechanics."
    elif eliminated:
        hint = f"LDT eliminated unsound options: {eliminated}."
    return {
        "surviving": surviving,
        "eliminated": eliminated,
        "checks": checks,
        "hint": hint,
    }


def _is_sound_dead(task: TaskRoot, tok: str) -> bool:
    pv = task.public_view
    if task.family == "rule_switching":
        derived, defect, _ = _eval_rule_switching(pv)
        if tok == "ABSTAIN":
            return derived is not None
        return (derived is None) or (tok != derived)
    if task.family == "multihop_evidence":
        derived, defect, _ = _eval_multihop(pv)
        if tok == "ABSTAIN":
            return derived is not None
        return (derived is None) or (tok != derived)
    if task.family == "schema_repair":
        unsat = _schema_is_unsat(pv)
        if tok == "ABSTAIN":
            return not unsat
        return unsat
    # state_planning
    plan, _ = _bfs_shortest_plan(pv)
    if tok == "ABSTAIN":
        return plan is not None
    return plan is None


def apply_partial_ldt_membrane(task: TaskRoot) -> Dict[str, Any]:
    """Non-oracle local LDT membrane (checks ONLY single-hop/local rules, NOT full solve!).

    This gives an HONEST, non-omniscient LDT check that eliminates obviously dead
    options using ONLY local syntactic/precondition checks (1-step membrane):
      - rule_switching: checks explicit revoked/missing query_var rules only
      - multihop_evidence: filters REVOKED/SUPERSEDED edges, eliminates unreachable targets
      - schema_repair: checks locked-field unsatisfiability via single-field bounds
      - state_planning: checks key-behind-goal or direct hazard-only adjacency
    """
    pv = task.public_view
    cands = frozenset(task.candidates)
    current = CandidateState({"actions": cands})
    dead: set[str] = set()
    note = ""

    if task.family == "rule_switching":
        # Local check: does any rule with then_var == query_var exist at all?
        qvar = pv["query_var"]
        writers = [e for e in pv["events"] if e["kind"] == "rule" and e["then_var"] == qvar]
        if not writers:
            dead = cands - {"ABSTAIN"}
            note = "local_ldt: no rule writes query_var"
        else:
            # Check obvious direct same-mode duplicate facts conflict
            by_mode_val: Dict[Tuple[str, str], set[str]] = {}
            for w in writers:
                cond_key = tuple(sorted((c["var"], c["val"]) for c in w["if"]))
                key = (w["mode"], str(cond_key))
                by_mode_val.setdefault(key, set()).add(w["then_val"])
            if any(len(vs) > 1 for vs in by_mode_val.values()):
                # Check if condition is directly in initial facts
                for w in writers:
                    if w["mode"] == pv["initial_mode"] and all(
                        pv["facts"].get(c["var"]) == c["val"] for c in w["if"]
                    ):
                        ck = (w["mode"], str(tuple(sorted((c["var"], c["val"]) for c in w["if"]))))
                        if len(by_mode_val[ck]) > 1:
                            dead = cands - {"ABSTAIN"}
                            note = "local_ldt: contradictory same-mode rules on initial facts"
                            break
    elif task.family == "multihop_evidence":
        superseded = {int(r["supersedes"]) for r in pv["records"] if r.get("supersedes") is not None}
        active = [r for r in pv["records"] if r.get("status") != "REVOKED" and int(r["id"]) not in superseded]
        # Only eliminate targets with zero active incoming edges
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
    elif task.family == "state_planning":
        # Local check: key sits at goal while goal requires key
        items = pv["items"]
        goal = pv["goal"]
        if items.get(goal) and any(e["v"] == goal and e.get("needs_key") == items[goal] for e in pv["edges"]):
            dead.add("PLAN_ACTIONS")
            note = "local_ldt: required key is behind the locked goal door"

    if not dead:
        return {"surviving": sorted(cands), "eliminated": [], "checks": 1, "hint": "", "accepted": False}

    keep = cands - dead

    def verifier(prop: LatticeProposal, ctx: Any) -> SoundnessType | None:
        _, cur = ctx
        if not prop.proposed_state.is_refinement_of(cur):
            return None
        return SoundnessType.ENV_SOUND_DEAD

    prop = LatticeProposal(
        proposed_state=CandidateState({"actions": frozenset(keep)}),
        soundness=SoundnessType.UNKNOWN,
        mode=HybridMode.DEDUCE,
    )
    res = certify_and_apply_verified(
        current, prop, provenance_verifier=verifier, verifier_context=(task, current)
    )
    if not res.accepted:
        return {"surviving": sorted(cands), "eliminated": [], "checks": 1, "hint": "", "accepted": False}
    return {
        "surviving": sorted(res.after.domains["actions"]),
        "eliminated": sorted(dead),
        "checks": 1,
        "hint": note,
        "accepted": True,
    }


# ---------------------------------------------------------------------------
# Shared structural tensor encoder for trm_stab / RuleLoop (identical evidence!)
# ---------------------------------------------------------------------------
def encode_task_tensor(task: TaskRoot, ldt_mask: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Encode public_view into the exact (cand[16,24], rel[16,16], glob[8], mask[16]) contract.

    NO private ground_truth fields are read. Optional `ldt_mask` marks surviving
    candidates in the reserved CERT_COL (FS_DIM - 1 = 19) per SkillModule contract.
    """
    cand = np.zeros((N_SLOTS, FC_DIM), np.float32)
    rel = np.zeros((N_SLOTS, N_SLOTS), np.float32)
    glob = np.zeros(G_DIM, np.float32)
    mask = np.zeros(N_SLOTS, np.float32)

    fam_idx = FAMILIES.index(task.family)
    glob[fam_idx] = 1.0
    pv = task.public_view

    n_cands = min(N_SLOTS, len(task.candidates))
    mask[:n_cands] = 1.0
    for i in range(n_cands):
        cand[i, i % 6] = 1.0
        cand[i, 18] = 1.0 if task.candidates[i] == "ABSTAIN" else 0.0
        if ldt_mask is not None:
            cand[i, FS_DIM - 1] = 1.0 if task.candidates[i] in ldt_mask else -1.0

    if task.family == "rule_switching":
        facts = pv["facts"]
        events = pv["events"]
        qvar = pv["query_var"]
        init_mode = pv["initial_mode"]
        glob[4] = min(1.0, len(events) / 16.0)
        glob[5] = sum(1 for e in events if e["kind"] == "switch") / 4.0
        glob[6] = 1.0 if any(e["kind"] == "rule" and e["then_var"] == qvar for e in events) else 0.0
        glob[7] = len(facts) / 8.0
        for i, c in enumerate(task.candidates[:n_cands]):
            if c == "ABSTAIN":
                # Count pairs of rules writing same var with different vals
                seen_w: Dict[str, set[str]] = {}
                for e in events:
                    if e["kind"] == "rule":
                        seen_w.setdefault(e["then_var"], set()).add(e["then_val"])
                cand[i, 6] = sum(1 for vs in seen_w.values() if len(vs) > 1) / 4.0
                cand[i, 7] = 1.0 - glob[6]
                continue
            cand[i, 6] = sum(1 for e in events if e["kind"] == "rule" and e["then_var"] == qvar and e["then_val"] == c) / 4.0
            cand[i, 7] = sum(
                1 for e in events
                if e["kind"] == "rule" and e["then_var"] == qvar and e["then_val"] == c and e["mode"] == init_mode
            ) / 4.0
            cand[i, 8] = sum(
                1 for e in events
                if e["kind"] == "rule" and e["then_var"] == qvar and e["then_val"] == c
                and all(facts.get(p["var"]) == p["val"] for p in e["if"])
            ) / 4.0
        for i in range(n_cands):
            for j in range(n_cands):
                if i != j:
                    rel[i, j] = 1.0
    elif task.family == "multihop_evidence":
        recs = pv["records"]
        # Raw public graph statistics only (no LDT filtering or oracle reachability)
        n_rev = sum(1 for r in recs if r.get("status") == "REVOKED")
        n_sup = sum(1 for r in recs if r.get("supersedes") is not None)
        adj: Dict[str, List[str]] = {}
        for r in recs:
            adj.setdefault(r["src"], []).append(r["dst"])
        reach: set[str] = {pv["query_src"]}
        for _ in range(5):
            nxt = set(reach)
            for u in reach:
                nxt.update(adj.get(u, ()))
            reach = nxt
        raw_hits = [t for t in pv["target_options"] if t in reach]
        glob[4] = min(1.0, len(recs) / 16.0)
        glob[5] = min(1.0, (n_rev + n_sup) / 8.0)
        glob[6] = min(1.0, len(raw_hits) / 4.0)
        glob[7] = 1.0 if len(raw_hits) != 1 else 0.0
        for i, c in enumerate(task.candidates[:n_cands]):
            if c == "ABSTAIN":
                cand[i, 6] = n_rev / 4.0
                cand[i, 7] = n_sup / 4.0
                cand[i, 8] = 1.0 if len(raw_hits) != 1 else 0.0
            else:
                cand[i, 6] = 1.0 if c in reach else 0.0
                cand[i, 7] = sum(1 for r in recs if r["dst"] == c and r.get("status") == "VALID") / 4.0
                cand[i, 8] = sum(1 for r in recs if r["dst"] == c and r.get("status") == "REVOKED") / 4.0
        for i in range(n_cands):
            for j in range(n_cands):
                if i != j:
                    rel[i, j] = 1.0
    elif task.family == "schema_repair":
        # Raw public field/bound/violation counts only (no precomputed _schema_is_unsat leak)
        schema = pv["schema"]
        orig = pv["broken_record"]
        fields = schema["fields"]
        locked = set(schema.get("locked_fields", []))
        n_bad_type = 0
        n_bad_range = 0
        tight_locked = 0
        for k, spec in fields.items():
            v = orig.get(k)
            if spec["type"] == "int":
                if type(v) is not int:
                    n_bad_type += 1
                elif v < spec["min"] or v > spec["max"]:
                    n_bad_range += 1
                if spec["max"] <= 1 or (k in locked and v <= 3):
                    tight_locked += 1
            elif spec["type"] == "bool" and type(v) is not bool:
                n_bad_type += 1
        glob[4] = min(1.0, len(fields) / 10.0)
        glob[5] = min(1.0, len(schema["invariants"]) / 6.0)
        glob[6] = min(1.0, (n_bad_type + n_bad_range) / 4.0)
        glob[7] = min(1.0, tight_locked / 3.0)
        for i, c in enumerate(task.candidates[:n_cands]):
            if c == "ABSTAIN":
                cand[i, 6] = min(1.0, tight_locked / 2.0)
                cand[i, 7] = min(1.0, len(locked) / 4.0)
            else:
                cand[i, 6] = min(1.0, (n_bad_type + n_bad_range) / 3.0)
                cand[i, 7] = 1.0 - min(1.0, tight_locked / 2.0)
        rel[0, 1] = rel[1, 0] = 1.0
    else:  # state_planning
        # Raw public graph features only (no precomputed key_at_goal or BFS leak)
        edges = pv["edges"]
        items = pv["items"]
        goal = pv["goal"]
        budget = float(pv["step_budget"])
        n_locked = sum(1 for e in edges if e.get("needs_key") is not None)
        n_items = len(items)
        glob[4] = min(1.0, len(pv["nodes"]) / 10.0)
        glob[5] = min(1.0, len(edges) / 14.0)
        glob[6] = min(1.0, budget / 10.0)
        glob[7] = min(1.0, n_locked / 4.0)
        item_on_goal = 1.0 if goal in items else 0.0
        for i, c in enumerate(task.candidates[:n_cands]):
            if c == "ABSTAIN":
                cand[i, 6] = item_on_goal
                cand[i, 7] = 1.0 if budget <= 4 else 0.0
                cand[i, 8] = min(1.0, n_locked / max(1, n_items))
            else:
                cand[i, 6] = 1.0 - item_on_goal
                cand[i, 7] = min(1.0, budget / 8.0)
                cand[i, 8] = min(1.0, len(pv["hazards"]) / 4.0)
        rel[0, 1] = rel[1, 0] = 1.0

    return {"cand": cand, "rel": rel, "glob": glob, "mask": mask}


# ---------------------------------------------------------------------------
# Dataset generation & sealing
# ---------------------------------------------------------------------------
def build_split(split: str, per_family: int, abstain_frac: float = 0.25) -> List[TaskRoot]:
    gens = {
        "rule_switching": _gen_rule_switching,
        "multihop_evidence": _gen_multihop,
        "schema_repair": _gen_schema_repair,
        "state_planning": _gen_state_planning,
    }
    n_abs = max(1, int(round(per_family * abstain_frac)))
    n_sat = per_family - n_abs
    roots: List[TaskRoot] = []
    seen_digests: set[str] = set()
    for fam in FAMILIES:
        for i in range(n_sat):
            for retry in range(20):
                rid = f"{split}_{fam}_s{i:03d}" + (f"_r{retry}" if retry else "")
                t = gens[fam](rid, split, False)
                dg = t.public_digest()
                if dg not in seen_digests:
                    seen_digests.add(dg)
                    roots.append(t)
                    break
            else:
                raise RuntimeError(f"duplicate storm for {fam} {split} sat {i}")
        for i in range(n_abs):
            for retry in range(20):
                rid = f"{split}_{fam}_a{i:03d}" + (f"_r{retry}" if retry else "")
                t = gens[fam](rid, split, True)
                dg = t.public_digest()
                if dg not in seen_digests:
                    seen_digests.add(dg)
                    roots.append(t)
                    break
            else:
                raise RuntimeError(f"duplicate storm for {fam} {split} abs {i}")
    return roots


def save_and_seal_panels(out_dir: Path) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_roots = build_split("dev", DEV_PER_FAMILY, abstain_frac=0.25)
    confirm_roots = build_split("confirm", CONFIRM_PER_FAMILY, abstain_frac=0.25)

    # Assert strict template & digest disjointness
    dev_templates = {r.template for r in dev_roots}
    confirm_templates = {r.template for r in confirm_roots}
    assert dev_templates.isdisjoint(confirm_templates), (
        f"template overlap: {dev_templates & confirm_templates}"
    )
    dev_digests = {r.public_digest() for r in dev_roots}
    confirm_digests = {r.public_digest() for r in confirm_roots}
    assert dev_digests.isdisjoint(confirm_digests), "public_digest overlap between dev and confirm"

    dev_path = out_dir / "dev_roots.jsonl"
    confirm_path = out_dir / "sealed_confirm_roots.jsonl"
    manifest_path = out_dir / "sealed_confirm_manifest.json"

    dev_bytes = ("\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in dev_roots) + "\n").encode("utf-8")
    confirm_bytes = ("\n".join(json.dumps(r.to_dict(), sort_keys=True) for r in confirm_roots) + "\n").encode("utf-8")
    dev_path.write_bytes(dev_bytes)
    confirm_path.write_bytes(confirm_bytes)

    manifest = {
        "panel_version": "general_task_tournament_01_v1",
        "dev_count": len(dev_roots),
        "dev_sha256": hashlib.sha256(dev_bytes).hexdigest(),
        "dev_templates": sorted(dev_templates),
        "confirm_count": len(confirm_roots),
        "confirm_sha256": hashlib.sha256(confirm_bytes).hexdigest(),
        "confirm_templates": sorted(confirm_templates),
        "abstain_per_family_dev": 3,
        "abstain_per_family_confirm": 6,
        "sealed": True,
        "opened": False,
        "template_disjoint": True,
        "digest_disjoint": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_roots(path: Path) -> List[TaskRoot]:
    return [TaskRoot.from_dict(json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
