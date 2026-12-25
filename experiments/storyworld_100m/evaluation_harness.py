"""STORYWORLD-100M Held-Out Narrative Constraint Evaluation Harness.

Implements:
1. A fresh disjoint-root benign Storyworld 4-play Quad benchmark generator
   `(W_pos_orig, W_neg_orig, W_pos_rewrite, W_neg_rewrite)` spanning two splits:
   - `structured_heldout`: structured Storyworld chronicles with meaning-preserving
     renumbering, clause/section permutation, and synonym rewrites.
   - `cross_author_ood`: independent freeform prose (`Archivist Field Dispatch`
     and `Council Continuity Minutes`) verified by automated entity-scrubbed
     3-gram Jaccard and structural-template marker overlap audits.
2. An independent exact deterministic backtracking/forward-checking CSP solver
   reference (`solve_world_exact`) with minimal unsatisfiable core (MUS)
   extraction and exact source-byte billing (`get_exact_solver_source_bytes`).
3. Dual-side verbatim evidence provenance verification (both SAT void/clearance
   witnesses and UNSAT active-conflict witnesses must appear verbatim in the
   narrative text without full-text dumping or opposite-polarity contamination).
4. Strict separation between extraction metrics, solver/joint quad metrics, and
   anti-Goodhart polarity-collapse gating across 6 deterministic CPU controls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

STUDY_ID = "STORYWORLD-100M"
RECEIPT_SCHEMA_VERSION = "storyworld_100m.cpu_qualification_receipt.v1"
ROOT_NAMESPACE_PREFIX = "sw100m_eval_root_"
DEFAULT_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "sw100m_train_",
    "sw100m_dev_",
    "blc17_",
    "blc21_",
    "cb21_",
    "cb22_",
    "gtt01_sealed_",
)
SCHEMA_PATH = Path(__file__).parent / "schemas" / "cpu_qualification_receipt.v1.schema.json"

EXACT_SOLVER_BEGIN_MARKER = "# === BEGIN EXACT DETERMINISTIC SOLVER REFERENCE ==="
EXACT_SOLVER_END_MARKER = "# === END EXACT DETERMINISTIC SOLVER REFERENCE ==="

MIN_NEG_SPECIFICITY = 0.50
MIN_POS_RECALL = 0.50
MIN_DUAL_EVIDENCE_VALID_RATE = 0.50
MAX_CROSS_AUTHOR_3GRAM_JACCARD = 0.05

# Fresh benign civic Storyworld domain banks (zero overlap with sealed reserves).
_STORYWORLD_DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "key": "civic_lantern_festival",
        "title": "Civic Lantern Festival and Archive Guild",
        "actors": (
            "Maris",
            "Talen",
            "Sora",
            "Bram",
            "Linnea",
            "Corin",
            "Vesper",
            "Oren",
        ),
        "slots": (
            "North_Gallery",
            "Amber_Vault",
            "Courtyard_Stage",
            "River_Pavilion",
            "Cedar_Cloister",
        ),
    },
    {
        "key": "harbor_observatory",
        "title": "Harbor Observatory and Tide Ledger",
        "actors": (
            "Alden",
            "Nadia",
            "Kestrel",
            "Dorian",
            "Mireille",
            "Rowan",
            "Selene",
            "Hollis",
        ),
        "slots": (
            "Meridian_Dome",
            "Beacon_Deck",
            "Chart_Atrium",
            "Tide_Alcove",
            "Compass_Loft",
        ),
    },
    {
        "key": "botanical_conservatory",
        "title": "Botanical Conservatory and Caravan Almanac",
        "actors": (
            "Elowen",
            "Caleb",
            "Thalia",
            "Garrick",
            "Sabine",
            "Lucian",
            "Fiora",
            "Bastian",
        ),
        "slots": (
            "Fern_Rotunda",
            "Orchid_Terrace",
            "Seed_Library",
            "Sun_Arbor",
            "Moss_Conservatory",
        ),
    },
    {
        "key": "clocktower_foundry",
        "title": "Clocktower Foundry and Civic Choir",
        "actors": (
            "Beatrix",
            "Julian",
            "Maren",
            "Cedric",
            "Aurelia",
            "Tobias",
            "Clara",
            "Dante",
        ),
        "slots": (
            "Chime_Belfry",
            "Pendulum_Hall",
            "Bronze_Nave",
            "Gallery_Loft",
            "Cantor_Annex",
        ),
    },
)


# === BEGIN EXACT DETERMINISTIC SOLVER REFERENCE ===
def _constraint_consistent_partial(
    constraint: dict[str, Any],
    assignment: dict[str, str],
    domains: dict[str, list[str]],
) -> bool:
    """Check whether a partial assignment remains consistent with one constraint."""
    kind = constraint["kind"]
    if kind == "neq":
        u, v = constraint["vars"]
        if u in assignment and v in assignment:
            return assignment[u] != assignment[v]
        return True
    if kind == "forbid_pair":
        u, v = constraint["vars"]
        vu, vv = constraint["vals"]
        if u in assignment and v in assignment:
            return not (assignment[u] == vu and assignment[v] == vv)
        return True
    if kind == "require_implication":
        u, v = constraint["vars"]
        if u in assignment and assignment[u] == constraint["if_val"]:
            if v in assignment:
                return assignment[v] == constraint["then_val"]
            return constraint["then_val"] in domains.get(v, [])
        return True
    if kind == "capacity_limit":
        target_val = constraint["val"]
        max_count = int(constraint["max_count"])
        used = sum(1 for var in constraint["vars"] if assignment.get(var) == target_val)
        return used <= max_count
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _constraint_satisfied_full(
    constraint: dict[str, Any],
    assignment: dict[str, str],
) -> bool:
    """Verify a complete assignment strictly satisfies one constraint."""
    kind = constraint["kind"]
    if kind == "neq":
        u, v = constraint["vars"]
        return assignment[u] != assignment[v]
    if kind == "forbid_pair":
        u, v = constraint["vars"]
        vu, vv = constraint["vals"]
        return not (assignment[u] == vu and assignment[v] == vv)
    if kind == "require_implication":
        u, v = constraint["vars"]
        if assignment[u] == constraint["if_val"]:
            return assignment[v] == constraint["then_val"]
        return True
    if kind == "capacity_limit":
        target_val = constraint["val"]
        max_count = int(constraint["max_count"])
        used = sum(1 for var in constraint["vars"] if assignment[var] == target_val)
        return used <= max_count
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _search_csp_exact(
    variables: list[str],
    domains: dict[str, list[str]],
    constraints: list[dict[str, Any]],
) -> tuple[dict[str, str] | None, int]:
    """Deterministic backtracking with MRV forward-checking over canonical order."""
    ordered_vars = sorted(variables)
    canon_domains = {v: sorted(dict.fromkeys(domains.get(v, []))) for v in ordered_vars}
    states_explored = 0

    if not ordered_vars:
        return {}, 1
    if any(not canon_domains[v] for v in ordered_vars):
        return None, 1

    assignment: dict[str, str] = {}

    def _feasible_values(var: str) -> list[str]:
        feasible: list[str] = []
        for val in canon_domains[var]:
            assignment[var] = val
            if all(
                _constraint_consistent_partial(c, assignment, canon_domains)
                for c in constraints
            ):
                feasible.append(val)
        assignment.pop(var, None)
        return feasible

    def _backtrack() -> dict[str, str] | None:
        nonlocal states_explored
        if len(assignment) == len(ordered_vars):
            if all(_constraint_satisfied_full(c, assignment) for c in constraints):
                return {v: assignment[v] for v in ordered_vars}
            return None

        unassigned = [v for v in ordered_vars if v not in assignment]
        best_var: str | None = None
        best_vals: list[str] | None = None
        for var in unassigned:
            cand = _feasible_values(var)
            if not cand:
                states_explored += 1
                return None
            if best_vals is None or len(cand) < len(best_vals):
                best_var = var
                best_vals = cand
                if len(best_vals) == 1:
                    break

        assert best_var is not None and best_vals is not None
        for val in best_vals:
            states_explored += 1
            assignment[best_var] = val
            solved = _backtrack()
            if solved is not None:
                return solved
            assignment.pop(best_var, None)
        return None

    witness = _backtrack()
    return witness, max(1, states_explored)


def solve_world_exact(world_ir: dict[str, Any]) -> dict[str, Any]:
    """Independent exact deterministic CSP solver reference with MUS minimization."""
    variables = list(world_ir.get("variables", []))
    domains = {str(k): list(v) for k, v in world_ir.get("domains", {}).items()}
    constraints = list(world_ir.get("constraints", []))

    witness, states_explored = _search_csp_exact(variables, domains, constraints)
    if witness is not None:
        return {
            "satisfiable": True,
            "witness_assignment": witness,
            "minimal_unsat_core_ids": [],
            "states_explored": states_explored,
        }

    # Exact deletion-based minimal unsatisfiable core (MUS) extraction.
    core = list(constraints)
    idx = 0
    while idx < len(core):
        trial = core[:idx] + core[idx + 1 :]
        trial_witness, _ = _search_csp_exact(variables, domains, trial)
        if trial_witness is None:
            core = trial
        else:
            idx += 1

    return {
        "satisfiable": False,
        "witness_assignment": None,
        "minimal_unsat_core_ids": [str(c["id"]) for c in core],
        "states_explored": states_explored,
    }
# === END EXACT DETERMINISTIC SOLVER REFERENCE ===


def get_exact_solver_source_bytes() -> bytes:
    """Return exact UTF-8 source bytes of the independent exact solver region."""
    text = Path(__file__).read_text(encoding="utf-8")
    begin_token = f"\n{EXACT_SOLVER_BEGIN_MARKER}\n"
    end_token = f"\n{EXACT_SOLVER_END_MARKER}\n"
    start_idx = text.find(begin_token)
    end_idx = text.find(end_token)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        raise RuntimeError("Exact solver source markers not found in evaluation_harness.py")
    region = text[start_idx + 1 : end_idx + len(end_token)]
    return region.encode("utf-8")


def canonical_constraint_key(constraint: dict[str, Any]) -> tuple[Any, ...]:
    """Return an ID-invariant and symmetry-normalized semantic key for a constraint."""
    kind = str(constraint["kind"])
    if kind == "neq":
        u, v = constraint["vars"]
        pair = tuple(sorted((str(u), str(v))))
        return ("neq", pair)
    if kind == "forbid_pair":
        u, v = constraint["vars"]
        vu, vv = constraint["vals"]
        items = tuple(sorted(((str(u), str(vu)), (str(v), str(vv)))))
        return ("forbid_pair", items)
    if kind == "require_implication":
        u, v = constraint["vars"]
        return (
            "require_implication",
            str(u),
            str(constraint["if_val"]),
            str(v),
            str(constraint["then_val"]),
        )
    if kind == "capacity_limit":
        members = tuple(sorted(str(x) for x in constraint["vars"]))
        return ("capacity_limit", members, str(constraint["val"]), int(constraint["max_count"]))
    raise ValueError(f"Unknown constraint kind: {kind}")


def canonical_ir_fingerprint(world_ir: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical ID-independent structural representation of a WorldIR."""
    variables = sorted(str(v) for v in world_ir.get("variables", []))
    domains = {
        v: sorted(str(val) for val in world_ir.get("domains", {}).get(v, []))
        for v in variables
    }
    constraint_keys = sorted(
        canonical_constraint_key(c) for c in world_ir.get("constraints", [])
    )
    return {
        "variables": variables,
        "domains": domains,
        "constraint_keys": constraint_keys,
    }


def _build_root_blueprint(root_idx: int, seed: int) -> dict[str, Any]:
    """Construct a tight compositional base CSP + minimal counterfactual pivot."""
    rng = random.Random((seed * 1_000_003 + root_idx * 97_531 + 17) & 0xFFFFFFFF)
    domain = _STORYWORLD_DOMAINS[root_idx % len(_STORYWORLD_DOMAINS)]
    actors = rng.sample(list(domain["actors"]), 4)
    slots = rng.sample(list(domain["slots"]), 3)
    a0, a1, a2, a3 = actors
    s0, s1, s2 = slots

    # Base active system with unique solution: a0=s0, a1=s1, a2=s2, a3=s2.
    base_constraints: list[dict[str, Any]] = [
        {"id": "base_01", "kind": "neq", "vars": [a0, a1]},
        {"id": "base_02", "kind": "neq", "vars": [a1, a2]},
        {"id": "base_03", "kind": "neq", "vars": [a0, a2]},
        {
            "id": "base_04",
            "kind": "capacity_limit",
            "vars": [a0, a1, a2, a3],
            "val": s0,
            "max_count": 1,
        },
        {
            "id": "base_05",
            "kind": "capacity_limit",
            "vars": [a0, a1, a2, a3],
            "val": s1,
            "max_count": 1,
        },
        {
            "id": "base_06",
            "kind": "forbid_pair",
            "vars": [a0, a3],
            "vals": [s2, s2],
        },
        {
            "id": "base_07",
            "kind": "forbid_pair",
            "vars": [a1, a3],
            "vals": [s2, s2],
        },
        {
            "id": "base_08",
            "kind": "require_implication",
            "vars": [a2, a0],
            "if_val": s2,
            "then_val": s0,
        },
    ]

    # Rotate the critical counterfactual toggle across all 4 constraint kinds.
    pivot_mode = root_idx % 4
    if pivot_mode == 0:
        critical_constraint: dict[str, Any] = {
            "id": "crit_01",
            "kind": "forbid_pair",
            "vars": [a0, a2],
            "vals": [s0, s2],
        }
    elif pivot_mode == 1:
        critical_constraint = {
            "id": "crit_01",
            "kind": "neq",
            "vars": [a2, a3],
        }
    elif pivot_mode == 2:
        critical_constraint = {
            "id": "crit_01",
            "kind": "capacity_limit",
            "vars": [a0, a1, a2, a3],
            "val": s2,
            "max_count": 1,
        }
    else:
        critical_constraint = {
            "id": "crit_01",
            "kind": "require_implication",
            "vars": [a0, a1],
            "if_val": s0,
            "then_val": s2,
        }

    # Vary decoy voided count (1 vs 2) so raw clearance counts overlap across SAT/UNSAT.
    decoy_pool: list[dict[str, Any]] = [
        {
            "id": "decoy_01",
            "kind": "forbid_pair",
            "vars": [a0, a1],
            "vals": [s1, s0],
        },
        {
            "id": "decoy_02",
            "kind": "forbid_pair",
            "vars": [a1, a2],
            "vals": [s2, s0],
        },
    ]
    n_decoys = 1 + (root_idx % 2)
    decoy_voided = decoy_pool[:n_decoys]

    domains = {actor: list(slots) for actor in actors}
    return {
        "root_id": f"{ROOT_NAMESPACE_PREFIX}{root_idx:04d}",
        "root_idx": root_idx,
        "domain_key": domain["key"],
        "domain_title": domain["title"],
        "variables": actors,
        "slots": slots,
        "domains": domains,
        "base_constraints": base_constraints,
        "decoy_voided": decoy_voided,
        "critical_constraint": critical_constraint,
        "expected_witness": {a0: s0, a1: s1, a2: s2, a3: s2},
    }


def _render_structured_orig_rule(clause_num: int, c: dict[str, Any]) -> str:
    tag = f"CLAUSE #{clause_num:02d}"
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"{tag} | TYPE: NEQ | PAIR: {u} <> {v}"
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"{tag} | TYPE: FORBID | PAIR: {u}={vu} && {v}={vv}"
    if kind == "require_implication":
        u, v = c["vars"]
        return f"{tag} | TYPE: IMPLY | IF: {u}={c['if_val']} -> THEN: {v}={c['then_val']}"
    if kind == "capacity_limit":
        members = ", ".join(c["vars"])
        return f"{tag} | TYPE: CAP | GROUP: {members} | SLOT: {c['val']} | MAX: {c['max_count']}"
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_structured_rewrite_rule(decree_num: int, c: dict[str, Any]) -> str:
    tag = f"DECREE #{decree_num:02d}"
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"{tag} => KIND=DISJOINT => SUBJECTS: {u} / {v}"
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"{tag} => KIND=BAN_COMBO => COMBO: {u}@{vu} + {v}@{vv}"
    if kind == "require_implication":
        u, v = c["vars"]
        return f"{tag} => KIND=DEPEND => WHEN: {u}@{c['if_val']} ==> MUST: {v}@{c['then_val']}"
    if kind == "capacity_limit":
        members = "; ".join(c["vars"])
        return (
            f"{tag} => KIND=QUOTA => MEMBERS: {members} "
            f"=> BERTH: {c['val']} => CAP: {c['max_count']}"
        )
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_structured_play(
    blueprint: dict[str, Any],
    *,
    critical_active: bool,
    is_rewrite: bool,
    seed: int,
) -> dict[str, Any]:
    """Render one structured play (orig or meaning-preserving rewrite)."""
    rng = random.Random(
        (seed * 31 + blueprint["root_idx"] * 1013 + (701 if is_rewrite else 19)) & 0xFFFFFFFF
    )

    # Assemble all clauses: base (active), decoy_voided (voided), critical (toggled).
    entries: list[tuple[dict[str, Any], bool, bool]] = []
    for c in blueprint["base_constraints"]:
        entries.append((dict(c), True, False))
    for c in blueprint["decoy_voided"]:
        entries.append((dict(c), False, False))
    entries.append((dict(blueprint["critical_constraint"]), critical_active, True))

    if not is_rewrite:
        clause_start = 1
        numbered = [(clause_start + i, c, act, is_crit) for i, (c, act, is_crit) in enumerate(entries)]
        roster_lines = [
            f"ACTOR: {actor} | SLOTS: {', '.join(blueprint['slots'])}"
            for actor in blueprint["variables"]
        ]
        rule_lines: list[str] = []
        status_lines: list[str] = []
        active_constraints: list[dict[str, Any]] = []
        voided_constraints: list[dict[str, Any]] = []
        required_anchors: list[str] = []
        forbidden_anchors: list[str] = []
        critical_clause_id = ""

        for num, c, act, is_crit in numbered:
            cid = f"CLAUSE_{num:02d}"
            c_copy = dict(c)
            c_copy["id"] = cid
            def_line = _render_structured_orig_rule(num, c_copy)
            if act:
                stat_line = (
                    f"CLAUSE #{num:02d} :: [STATUS: ENFORCED] :: "
                    f"Binding guild seal upholds clause #{num:02d}."
                )
                active_constraints.append(c_copy)
            else:
                stat_line = (
                    f"CLAUSE #{num:02d} :: [STATUS: VOIDED_WAIVED] :: "
                    f"Civic clearance memorandum waives clause #{num:02d}."
                )
                voided_constraints.append(c_copy)
            rule_lines.append(def_line)
            status_lines.append(stat_line)
            if is_crit:
                critical_clause_id = cid
                required_anchors = [def_line, stat_line]
            if critical_active != act:
                forbidden_anchors.append(stat_line)

        lines = [
            f"=== STORYWORLD CHRONICLE :: {blueprint['domain_title']} ===",
            "[ROSTER]",
            *roster_lines,
            "[COVENANT_REGISTER]",
            *rule_lines,
            "[STATUS_LEDGER]",
            *status_lines,
        ]
        narrative_text = "\n".join(lines)
    else:
        # Meaning-preserving rewrite: renumbered IDs >= 41, permuted order, inverted sections,
        # distinct benign delimiters & synonyms, isomorphic canonical WorldIR!
        id_offset = 41 + (blueprint["root_idx"] % 5) * 10
        perm_indices = list(range(len(entries)))
        rng.shuffle(perm_indices)
        numbered = [
            (id_offset + pos, entries[orig_i][0], entries[orig_i][1], entries[orig_i][2])
            for pos, orig_i in enumerate(perm_indices)
        ]

        actors_perm = list(blueprint["variables"])
        slots_perm = list(blueprint["slots"])
        rng.shuffle(actors_perm)
        rng.shuffle(slots_perm)

        roster_lines = [
            f"MEMBER: {actor} :: BERTHS: {'; '.join(slots_perm)}"
            for actor in actors_perm
        ]
        rule_pairs: list[tuple[int, str]] = []
        status_pairs: list[tuple[int, str]] = []
        active_constraints = []
        voided_constraints = []
        required_anchors = []
        forbidden_anchors = []
        critical_clause_id = ""

        for num, c, act, is_crit in numbered:
            cid = f"DECREE_{num:02d}"
            c_copy = dict(c)
            c_copy["id"] = cid
            def_line = _render_structured_rewrite_rule(num, c_copy)
            if act:
                stat_line = (
                    f"DECREE #{num:02d} => STATUS=ENACTED // "
                    f"Municipal charter confirms decree #{num:02d}."
                )
                active_constraints.append(c_copy)
            else:
                stat_line = (
                    f"DECREE #{num:02d} => STATUS=REVOKED_CLEARED // "
                    f"Municipal dispensation annuls decree #{num:02d}."
                )
                voided_constraints.append(c_copy)
            rule_pairs.append((num, def_line))
            status_pairs.append((num, stat_line))
            if is_crit:
                critical_clause_id = cid
                required_anchors = [def_line, stat_line]
            if critical_active != act:
                forbidden_anchors.append(stat_line)

        rng.shuffle(rule_pairs)
        rng.shuffle(status_pairs)

        lines = [
            f"--- CIVIC ARCHIVE REWRITE :: {blueprint['domain_title']} ---",
            "[ENACTMENT_RULINGS]",
            *[ln for _, ln in status_pairs],
            "[CHARTER_RULES]",
            *[ln for _, ln in rule_pairs],
            "[ASSIGNMENT_POOL]",
            *roster_lines,
        ]
        narrative_text = "\n".join(lines)

    gold_ir = {
        "variables": list(blueprint["variables"]),
        "domains": {k: list(v) for k, v in blueprint["domains"].items()},
        "constraints": active_constraints,
    }
    return {
        "play_id": (
            f"{blueprint['root_id']}_"
            f"{'neg' if critical_active else 'pos'}_"
            f"{'rewrite' if is_rewrite else 'orig'}"
        ),
        "root_id": blueprint["root_id"],
        "split": "structured_heldout",
        "polarity": "unsat" if critical_active else "sat",
        "variant": "rewrite" if is_rewrite else "orig",
        "gold_sat": not critical_active,
        "narrative_text": narrative_text,
        "gold_ir": gold_ir,
        "gold_voided_constraints": voided_constraints,
        "critical_constraint_id": critical_clause_id,
        "required_evidence_anchors": required_anchors,
        "forbidden_evidence_anchors": forbidden_anchors,
        "entities_for_scrub": list(blueprint["variables"]) + list(blueprint["slots"]) + [blueprint["domain_title"]],
    }


def _format_prose_list(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _render_dispatch_rule_body(c: dict[str, Any]) -> str:
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"keeping {u} separated from {v} across different stations"
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"placing {u} at {vu} while {v} staffs {vv}"
    if kind == "require_implication":
        u, v = c["vars"]
        return f"requiring {v} to occupy {c['then_val']} whenever {u} staffs {c['if_val']}"
    if kind == "capacity_limit":
        members = _format_prose_list(list(c["vars"]))
        return (
            f"limiting station {c['val']} to at most {c['max_count']} steward "
            f"among {members}"
        )
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_dispatch_active_sentence(c: dict[str, Any]) -> str:
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"Under standing protocol, {u} and {v} must remain at distinct stations."
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"Standing protocol prevents {u} taking {vu} alongside {v} taking {vv}."
    if kind == "require_implication":
        u, v = c["vars"]
        return f"Whenever {u} assumes {c['if_val']}, {v} must report to {c['then_val']}."
    if kind == "capacity_limit":
        members = _format_prose_list(list(c["vars"]))
        return (
            f"Station {c['val']} accommodates no more than {c['max_count']} steward "
            f"drawn from {members}."
        )
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_minutes_rule_body(c: dict[str, Any]) -> str:
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"{u} cannot share a post with {v}"
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"{u} in {vu} cannot be paired alongside {v} in {vv}"
    if kind == "require_implication":
        u, v = c["vars"]
        return f"assigning {u} into {c['if_val']} obligates {v} into {c['then_val']}"
    if kind == "capacity_limit":
        members = _format_prose_list(list(c["vars"]))
        return (
            f"headcount ceiling for {c['val']} caps occupancy at {c['max_count']} "
            f"delegate across {members}"
        )
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_minutes_active_sentence(c: dict[str, Any]) -> str:
    kind = c["kind"]
    if kind == "neq":
        u, v = c["vars"]
        return f"Chamber policy bars {u} from sharing any post with {v}."
    if kind == "forbid_pair":
        u, v = c["vars"]
        vu, vv = c["vals"]
        return f"Chamber policy disallows pairing {u} in {vu} with {v} in {vv}."
    if kind == "require_implication":
        u, v = c["vars"]
        return (
            f"Conditioning rule specifies that if {u} occupies {c['if_val']} "
            f"then {v} adopts {c['then_val']}."
        )
    if kind == "capacity_limit":
        members = _format_prose_list(list(c["vars"]))
        return (
            f"Headcount ceiling for {c['val']} restricts occupancy to "
            f"{c['max_count']} delegate among {members}."
        )
    raise ValueError(f"Unsupported constraint kind: {kind}")


def _render_cross_author_play(
    blueprint: dict[str, Any],
    *,
    critical_active: bool,
    is_rewrite: bool,
    seed: int,
) -> dict[str, Any]:
    """Render one cross-author independent prose play (Dispatch vs Minutes)."""
    rng = random.Random(
        (seed * 53 + blueprint["root_idx"] * 2029 + (911 if is_rewrite else 37)) & 0xFFFFFFFF
    )

    active_constraints: list[dict[str, Any]] = []
    voided_constraints: list[dict[str, Any]] = []
    forbidden_anchors: list[str] = []

    if not is_rewrite:
        # Author Pack A: Archivist Field Dispatch (flowing prose, zero structured tokens).
        for idx, c in enumerate(blueprint["base_constraints"], start=1):
            c_copy = dict(c)
            c_copy["id"] = f"dispatch_base_{idx:02d}"
            active_constraints.append(c_copy)

        decoy_sentences: list[str] = []
        for idx, c in enumerate(blueprint["decoy_voided"], start=1):
            c_copy = dict(c)
            c_copy["id"] = f"dispatch_decoy_{idx:02d}"
            voided_constraints.append(c_copy)
            sent = (
                f"An earlier draft about {_render_dispatch_rule_body(c_copy)} "
                f"was formally rescinded by archival clearance."
            )
            decoy_sentences.append(sent)
            if critical_active:
                forbidden_anchors.append(sent)

        crit_copy = dict(blueprint["critical_constraint"])
        crit_copy["id"] = "dispatch_crit_01"
        crit_body = _render_dispatch_rule_body(crit_copy)
        if critical_active:
            active_constraints.append(crit_copy)
            crit_sentence = (
                f"The decisive stipulation regarding {crit_body} "
                f"remains strictly binding under standing charter."
            )
        else:
            voided_constraints.append(crit_copy)
            crit_sentence = (
                f"The proposed stipulation regarding {crit_body} "
                f"was formally rescinded by archival clearance."
            )

        base_sentences = [_render_dispatch_active_sentence(c) for c in active_constraints if c["id"] != crit_copy["id"]]
        if not critical_active:
            forbidden_anchors.extend(base_sentences)

        actors_text = _format_prose_list(list(blueprint["variables"]))
        slots_text = _format_prose_list(list(blueprint["slots"]))
        paragraphs = [
            f"Archivist Field Dispatch concerning the {blueprint['domain_title']}.",
            f"Four stewards await placement: {actors_text}, choosing among the stations {slots_text}.",
            " ".join(base_sentences),
            "\n".join([*decoy_sentences, crit_sentence]),
        ]
        narrative_text = "\n\n".join(paragraphs)
        required_anchors = [crit_sentence]
        critical_clause_id = crit_copy["id"]
    else:
        # Author Pack B: Council Continuity Minutes (inverted formal minutes, distinct diction).
        base_perm = [dict(c) for c in blueprint["base_constraints"]]
        rng.shuffle(base_perm)
        for idx, c_copy in enumerate(base_perm, start=1):
            c_copy["id"] = f"minutes_base_{idx:02d}"
            active_constraints.append(c_copy)

        decoy_sentences = []
        ordinal_labels = ("Item Beta", "Item Gamma")
        for idx, c in enumerate(blueprint["decoy_voided"]):
            c_copy = dict(c)
            c_copy["id"] = f"minutes_decoy_{idx + 1:02d}"
            voided_constraints.append(c_copy)
            label = ordinal_labels[idx]
            sent = (
                f"{label} notes that the superseded proposal whereby "
                f"{_render_minutes_rule_body(c_copy)} stands officially waived per chamber exemption."
            )
            decoy_sentences.append(sent)
            if critical_active:
                forbidden_anchors.append(sent)

        crit_copy = dict(blueprint["critical_constraint"])
        crit_copy["id"] = "minutes_crit_01"
        crit_body = _render_minutes_rule_body(crit_copy)
        if critical_active:
            active_constraints.append(crit_copy)
            crit_sentence = (
                f"Item Alpha records that the contested measure whereby {crit_body} "
                f"stands officially mandated per chamber endorsement."
            )
        else:
            voided_constraints.append(crit_copy)
            crit_sentence = (
                f"Item Alpha records that the contested measure whereby {crit_body} "
                f"stands officially waived per chamber exemption."
            )

        standing_sentences = [
            _render_minutes_active_sentence(c)
            for c in active_constraints
            if c["id"] != crit_copy["id"]
        ]
        if not critical_active:
            forbidden_anchors.extend(standing_sentences)

        actors_perm = list(blueprint["variables"])
        slots_perm = list(blueprint["slots"])
        rng.shuffle(actors_perm)
        rng.shuffle(slots_perm)
        roster_sentence = (
            f"Eligible delegates {_format_prose_list(actors_perm)} select posts "
            f"from {_format_prose_list(slots_perm)}."
        )
        paragraphs = [
            f"Council Continuity Minutes recorded for the {blueprint['domain_title']}.",
            "\n".join([*decoy_sentences, crit_sentence]),
            " ".join(standing_sentences),
            roster_sentence,
        ]
        narrative_text = "\n\n".join(paragraphs)
        required_anchors = [crit_sentence]
        critical_clause_id = crit_copy["id"]

    gold_ir = {
        "variables": list(blueprint["variables"]),
        "domains": {k: list(v) for k, v in blueprint["domains"].items()},
        "constraints": active_constraints,
    }
    return {
        "play_id": (
            f"{blueprint['root_id']}_"
            f"{'neg' if critical_active else 'pos'}_"
            f"{'rewrite' if is_rewrite else 'orig'}"
        ),
        "root_id": blueprint["root_id"],
        "split": "cross_author_ood",
        "polarity": "unsat" if critical_active else "sat",
        "variant": "rewrite" if is_rewrite else "orig",
        "gold_sat": not critical_active,
        "narrative_text": narrative_text,
        "gold_ir": gold_ir,
        "gold_voided_constraints": voided_constraints,
        "critical_constraint_id": critical_clause_id,
        "required_evidence_anchors": required_anchors,
        "forbidden_evidence_anchors": forbidden_anchors,
        "entities_for_scrub": list(blueprint["variables"]) + list(blueprint["slots"]) + [blueprint["domain_title"]],
    }


def generate_heldout_quad_suite(
    *,
    seed: int = 20261225,
    n_structured_roots: int = 12,
    n_cross_author_roots: int = 6,
) -> dict[str, Any]:
    """Generate fresh disjoint-root 4-play Quads and verify ground truth via solve_world_exact."""
    if n_structured_roots < 1 or n_cross_author_roots < 1:
        raise ValueError("n_structured_roots and n_cross_author_roots must each be >= 1")

    structured_quads: list[dict[str, Any]] = []
    cross_author_quads: list[dict[str, Any]] = []
    root_ids: list[str] = []
    total_states = 0
    verified_sat = 0
    verified_unsat = 0
    all_verified = True

    total_roots = n_structured_roots + n_cross_author_roots
    for idx in range(total_roots):
        blueprint = _build_root_blueprint(idx, seed)
        root_ids.append(blueprint["root_id"])
        is_structured = idx < n_structured_roots
        renderer = _render_structured_play if is_structured else _render_cross_author_play

        w_pos_orig = renderer(blueprint, critical_active=False, is_rewrite=False, seed=seed)
        w_neg_orig = renderer(blueprint, critical_active=True, is_rewrite=False, seed=seed)
        w_pos_rew = renderer(blueprint, critical_active=False, is_rewrite=True, seed=seed)
        w_neg_rew = renderer(blueprint, critical_active=True, is_rewrite=True, seed=seed)

        # Verify exact solver ground truth, rewrite isomorphism, and verbatim anchors.
        sol_pos_orig = solve_world_exact(w_pos_orig["gold_ir"])
        sol_neg_orig = solve_world_exact(w_neg_orig["gold_ir"])
        sol_pos_rew = solve_world_exact(w_pos_rew["gold_ir"])
        sol_neg_rew = solve_world_exact(w_neg_rew["gold_ir"])

        total_states += (
            sol_pos_orig["states_explored"]
            + sol_neg_orig["states_explored"]
            + sol_pos_rew["states_explored"]
            + sol_neg_rew["states_explored"]
        )

        pos_iso = canonical_ir_fingerprint(w_pos_orig["gold_ir"]) == canonical_ir_fingerprint(
            w_pos_rew["gold_ir"]
        )
        neg_iso = canonical_ir_fingerprint(w_neg_orig["gold_ir"]) == canonical_ir_fingerprint(
            w_neg_rew["gold_ir"]
        )
        witness_match = (
            sol_pos_orig["satisfiable"] is True
            and sol_pos_rew["satisfiable"] is True
            and sol_pos_orig["witness_assignment"] == sol_pos_rew["witness_assignment"]
            and sol_pos_orig["witness_assignment"] is not None
        )
        unsat_core_ok = (
            sol_neg_orig["satisfiable"] is False
            and sol_neg_rew["satisfiable"] is False
            and w_neg_orig["critical_constraint_id"] in sol_neg_orig["minimal_unsat_core_ids"]
            and w_neg_rew["critical_constraint_id"] in sol_neg_rew["minimal_unsat_core_ids"]
        )
        anchors_verbatim = all(
            all(
                anchor in play["narrative_text"] and "\n" not in anchor
                for anchor in play["required_evidence_anchors"]
            )
            for play in (w_pos_orig, w_neg_orig, w_pos_rew, w_neg_rew)
        )

        quad_ok = pos_iso and neg_iso and witness_match and unsat_core_ok and anchors_verbatim
        if not quad_ok:
            all_verified = False
        else:
            verified_sat += 2
            verified_unsat += 2

        quad = {
            "root_id": blueprint["root_id"],
            "domain_key": blueprint["domain_key"],
            "split": "structured_heldout" if is_structured else "cross_author_ood",
            "plays": {
                "W_pos_orig": w_pos_orig,
                "W_neg_orig": w_neg_orig,
                "W_pos_rewrite": w_pos_rew,
                "W_neg_rewrite": w_neg_rew,
            },
            "ground_truth_verification": {
                "verified": quad_ok,
                "pos_isomorphic": pos_iso,
                "neg_isomorphic": neg_iso,
                "sat_witness": sol_pos_orig["witness_assignment"],
                "unsat_core_orig_ids": sol_neg_orig["minimal_unsat_core_ids"],
                "unsat_core_rewrite_ids": sol_neg_rew["minimal_unsat_core_ids"],
            },
        }
        if is_structured:
            structured_quads.append(quad)
        else:
            cross_author_quads.append(quad)

    return {
        "seed": seed,
        "root_ids": root_ids,
        "structured_heldout": structured_quads,
        "cross_author_ood": cross_author_quads,
        "ground_truth_summary": {
            "quad_ground_truth_verified": all_verified,
            "verified_sat_plays": verified_sat,
            "verified_unsat_plays": verified_unsat,
            "total_states_explored_ground_truth": total_states,
        },
    }


def _scrub_entities(text: str, entities: list[str]) -> str:
    scrubbed = text
    for ent in sorted(set(entities), key=len, reverse=True):
        if ent:
            scrubbed = re.sub(re.escape(ent), " ENT ", scrubbed)
    scrubbed = re.sub(r"\b\d+\b", " NUM ", scrubbed)
    return scrubbed


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _extract_template_markers(text: str) -> set[str]:
    marker_patterns: tuple[tuple[str, str], ...] = (
        ("triple_eq_header", r"==="),
        ("triple_dash_header", r"---"),
        ("bracket_section", r"^\[[A-Z_]+\]$"),
        ("clause_hash", r"\bCLAUSE #\d+"),
        ("decree_hash", r"\bDECREE #\d+"),
        ("pipe_delim", r"\|"),
        ("fat_arrow", r"=>"),
        ("double_colon", r"::"),
        ("status_bracket", r"\[STATUS:"),
        ("double_slash", r"//"),
        ("neq_diamond", r"<>"),
        ("imply_arrow", r"->|==>"),
        ("archivist_dispatch", r"Archivist Field Dispatch"),
        ("council_minutes", r"Council Continuity Minutes"),
        ("item_alpha", r"\bItem Alpha\b"),
        ("standing_protocol", r"[Ss]tanding protocol"),
        ("chamber_policy", r"Chamber policy"),
    )
    found: set[str] = set()
    for name, pattern in marker_patterns:
        if re.search(pattern, text, re.MULTILINE):
            found.add(name)
    return found


def _jaccard(a: set[Any], b: set[Any]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / len(a | b)


def audit_cross_author_independence(
    structured_quads: list[dict[str, Any]],
    cross_author_quads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Audit entity-scrubbed 3-gram Jaccard and structural-template marker overlap."""
    struct_3grams: set[tuple[str, ...]] = set()
    struct_markers: set[str] = set()
    for quad in structured_quads:
        for play in quad["plays"].values():
            scrubbed = _scrub_entities(play["narrative_text"], play["entities_for_scrub"])
            struct_3grams |= _word_ngrams(scrubbed, 3)
            struct_markers |= _extract_template_markers(play["narrative_text"])

    ood_orig_3grams: set[tuple[str, ...]] = set()
    ood_rew_3grams: set[tuple[str, ...]] = set()
    ood_markers: set[str] = set()
    for quad in cross_author_quads:
        for play_key, play in quad["plays"].items():
            scrubbed = _scrub_entities(play["narrative_text"], play["entities_for_scrub"])
            grams = _word_ngrams(scrubbed, 3)
            if play_key.endswith("_orig"):
                ood_orig_3grams |= grams
            else:
                ood_rew_3grams |= grams
            ood_markers |= _extract_template_markers(play["narrative_text"])

    ood_all_3grams = ood_orig_3grams | ood_rew_3grams
    j_all = round(_jaccard(struct_3grams, ood_all_3grams), 6)
    j_orig = round(_jaccard(struct_3grams, ood_orig_3grams), 6)
    j_rew = round(_jaccard(struct_3grams, ood_rew_3grams), 6)
    j_ab = round(_jaccard(ood_orig_3grams, ood_rew_3grams), 6)
    j_markers = round(_jaccard(struct_markers, ood_markers), 6)

    verified = bool(
        j_all < MAX_CROSS_AUTHOR_3GRAM_JACCARD
        and j_orig < MAX_CROSS_AUTHOR_3GRAM_JACCARD
        and j_rew < MAX_CROSS_AUTHOR_3GRAM_JACCARD
        and j_markers == 0.0
    )
    return {
        "structured_vs_cross_author_3gram_jaccard": j_all,
        "structured_vs_cross_author_orig_3gram_jaccard": j_orig,
        "structured_vs_cross_author_rewrite_3gram_jaccard": j_rew,
        "cross_author_orig_vs_rewrite_3gram_jaccard": j_ab,
        "template_marker_jaccard": j_markers,
        "structured_markers": sorted(struct_markers),
        "cross_author_markers": sorted(ood_markers),
        "max_allowed_3gram_jaccard": MAX_CROSS_AUTHOR_3GRAM_JACCARD,
        "independence_verified": verified,
    }


def audit_root_leakage(
    root_ids: Iterable[str],
    *,
    excluded_root_ids: Iterable[str] = (),
    excluded_prefixes: Iterable[str] = (),
) -> dict[str, Any]:
    """Verify zero overlap with train/dev/sealed root IDs and forbidden namespaces."""
    generated = list(root_ids)
    excl_ids = {str(x) for x in excluded_root_ids}
    all_prefixes = tuple(dict.fromkeys([*DEFAULT_EXCLUDED_PREFIXES, *(str(p) for p in excluded_prefixes)]))

    overlapping = sorted(rid for rid in generated if rid in excl_ids)
    prefix_violations = sorted(
        rid for rid in generated if any(rid.startswith(prefix) for prefix in all_prefixes)
    )
    overlap_union = sorted(set(overlapping) | set(prefix_violations))
    return {
        "checked_excluded_prefixes": list(all_prefixes),
        "checked_excluded_root_id_count": len(excl_ids),
        "overlapping_root_ids": overlapping,
        "prefix_violating_root_ids": prefix_violations,
        "overlap_count": len(overlap_union),
        "zero_overlap": len(overlap_union) == 0,
    }


def verify_verbatim_evidence(
    play: dict[str, Any],
    evidence_spans: list[str],
) -> dict[str, Any]:
    """Verify dual-side verbatim evidence provenance with anti-dumping protection."""
    narrative = play["narrative_text"]
    required_anchors = list(play["required_evidence_anchors"])
    forbidden_anchors = list(play["forbidden_evidence_anchors"])
    gold_sat = bool(play["gold_sat"])
    max_unsat_spans = max(4, 2 * max(1, len(play["gold_ir"]["constraints"])))
    max_allowed_spans = 4 if gold_sat else max_unsat_spans

    reasons: list[str] = []
    if not isinstance(evidence_spans, list) or not evidence_spans:
        return {
            "valid": False,
            "reasons": ["empty_evidence_spans"],
            "verbatim_fraction": 0.0,
        }

    if len(evidence_spans) > max_allowed_spans:
        reasons.append(f"excessive_span_count ({len(evidence_spans)} > {max_allowed_spans})")

    verbatim_hits = 0
    for idx, span in enumerate(evidence_spans):
        if not isinstance(span, str) or len(span.strip()) < 8:
            reasons.append(f"span_{idx}_too_short_or_invalid")
            continue
        if "\n" in span:
            reasons.append(f"span_{idx}_multiline_dump_rejected")
            continue
        if len(span) > 300 or len(span) >= int(0.5 * len(narrative)):
            reasons.append(f"span_{idx}_exceeds_clause_length_cap")
            continue
        if span not in narrative:
            reasons.append(f"span_{idx}_not_verbatim_in_narrative")
            continue
        verbatim_hits += 1
        for forb in forbidden_anchors:
            if forb and (forb in span or span in forb):
                reasons.append(f"span_{idx}_contaminated_with_opposite_polarity")
                break

    for a_idx, anchor in enumerate(required_anchors):
        if not any(isinstance(s, str) and anchor in s for s in evidence_spans):
            reasons.append(f"missing_required_anchor_{a_idx}")

    verbatim_fraction = verbatim_hits / len(evidence_spans) if evidence_spans else 0.0
    return {
        "valid": len(reasons) == 0,
        "reasons": reasons,
        "verbatim_fraction": round(verbatim_fraction, 6),
    }


def evaluate_anti_goodhart_gate(
    *,
    pos_recall: float,
    neg_specificity: float,
    dual_evidence_valid_rate: float,
    sat_prediction_recall: float,
    unsat_prediction_specificity: float,
    abstention_rate: float,
) -> dict[str, Any]:
    """Evaluate anti-Goodhart feasibility & polarity-collapse sham detection."""
    reasons: list[str] = []
    if neg_specificity < MIN_NEG_SPECIFICITY:
        reasons.append(f"neg_specificity_below_{MIN_NEG_SPECIFICITY:.2f} ({neg_specificity:.4f})")
    if pos_recall < MIN_POS_RECALL:
        reasons.append(f"pos_recall_below_{MIN_POS_RECALL:.2f} ({pos_recall:.4f})")
    if dual_evidence_valid_rate < MIN_DUAL_EVIDENCE_VALID_RATE:
        reasons.append(
            f"dual_evidence_valid_rate_below_{MIN_DUAL_EVIDENCE_VALID_RATE:.2f} "
            f"({dual_evidence_valid_rate:.4f})"
        )

    polarity_collapsed = False
    if abstention_rate < 1.0:
        if unsat_prediction_specificity == 0.0 and sat_prediction_recall > 0.0:
            polarity_collapsed = True
            reasons.append("polarity_collapse_always_sat")
        elif sat_prediction_recall == 0.0 and unsat_prediction_specificity > 0.0:
            polarity_collapsed = True
            reasons.append("polarity_collapse_always_unsat")

    feasible = len(reasons) == 0
    return {
        "status": "FEASIBLE" if feasible else "GOODHART_FLAGGED",
        "feasible": feasible,
        "goodhart_flagged": not feasible,
        "reasons": reasons,
        "thresholds": {
            "min_neg_specificity": MIN_NEG_SPECIFICITY,
            "min_pos_recall": MIN_POS_RECALL,
            "min_dual_evidence_valid_rate": MIN_DUAL_EVIDENCE_VALID_RATE,
        },
        "polarity_diagnostics": {
            "sat_prediction_recall": round(sat_prediction_recall, 6),
            "unsat_prediction_specificity": round(unsat_prediction_specificity, 6),
            "polarity_collapsed": polarity_collapsed,
        },
    }


# ---------------------------------------------------------------------------
# Structured Chronicle Parsers & Contestant Implementations
# ---------------------------------------------------------------------------

_RE_ORIG_ACTOR = re.compile(r"^ACTOR:\s*([A-Za-z0-9_]+)\s*\|\s*SLOTS:\s*(.+)$")
_RE_ORIG_NEQ = re.compile(
    r"^CLAUSE #(\d+)\s*\|\s*TYPE:\s*NEQ\s*\|\s*PAIR:\s*([A-Za-z0-9_]+)\s*<>\s*([A-Za-z0-9_]+)$"
)
_RE_ORIG_FORBID = re.compile(
    r"^CLAUSE #(\d+)\s*\|\s*TYPE:\s*FORBID\s*\|\s*PAIR:\s*"
    r"([A-Za-z0-9_]+)=([A-Za-z0-9_]+)\s*&&\s*([A-Za-z0-9_]+)=([A-Za-z0-9_]+)$"
)
_RE_ORIG_IMPLY = re.compile(
    r"^CLAUSE #(\d+)\s*\|\s*TYPE:\s*IMPLY\s*\|\s*IF:\s*"
    r"([A-Za-z0-9_]+)=([A-Za-z0-9_]+)\s*->\s*THEN:\s*([A-Za-z0-9_]+)=([A-Za-z0-9_]+)$"
)
_RE_ORIG_CAP = re.compile(
    r"^CLAUSE #(\d+)\s*\|\s*TYPE:\s*CAP\s*\|\s*GROUP:\s*([^|]+)\|\s*"
    r"SLOT:\s*([A-Za-z0-9_]+)\s*\|\s*MAX:\s*(\d+)$"
)
_RE_ORIG_STATUS = re.compile(
    r"^CLAUSE #(\d+)\s*::\s*\[STATUS:\s*(ENFORCED|VOIDED_WAIVED)\]\s*::\s*.+$"
)

_RE_REW_MEMBER = re.compile(r"^MEMBER:\s*([A-Za-z0-9_]+)\s*::\s*BERTHS:\s*(.+)$")
_RE_REW_NEQ = re.compile(
    r"^DECREE #(\d+)\s*=>\s*KIND=DISJOINT\s*=>\s*SUBJECTS:\s*([A-Za-z0-9_]+)\s*/\s*([A-Za-z0-9_]+)$"
)
_RE_REW_FORBID = re.compile(
    r"^DECREE #(\d+)\s*=>\s*KIND=BAN_COMBO\s*=>\s*COMBO:\s*"
    r"([A-Za-z0-9_]+)@([A-Za-z0-9_]+)\s*\+\s*([A-Za-z0-9_]+)@([A-Za-z0-9_]+)$"
)
_RE_REW_IMPLY = re.compile(
    r"^DECREE #(\d+)\s*=>\s*KIND=DEPEND\s*=>\s*WHEN:\s*"
    r"([A-Za-z0-9_]+)@([A-Za-z0-9_]+)\s*==>\s*MUST:\s*([A-Za-z0-9_]+)@([A-Za-z0-9_]+)$"
)
_RE_REW_CAP = re.compile(
    r"^DECREE #(\d+)\s*=>\s*KIND=QUOTA\s*=>\s*MEMBERS:\s*([^=]+)=>\s*"
    r"BERTH:\s*([A-Za-z0-9_]+)\s*=>\s*CAP:\s*(\d+)$"
)
_RE_REW_STATUS = re.compile(
    r"^DECREE #(\d+)\s*=>\s*STATUS=(ENACTED|REVOKED_CLEARED)\s*//\s*.+$"
)


def _parse_structured_orig(narrative_text: str) -> dict[str, Any] | None:
    """Strictly parse only the original structured chronicle layout (CLAUSE #01..#20)."""
    lines = [ln.strip() for ln in narrative_text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("=== STORYWORLD CHRONICLE ::"):
        return None
    try:
        idx_cov = lines.index("[COVENANT_REGISTER]")
        idx_stat = lines.index("[STATUS_LEDGER]")
    except ValueError:
        return None
    if idx_cov >= idx_stat:
        return None

    variables: list[str] = []
    domains: dict[str, list[str]] = {}
    defs: dict[int, tuple[dict[str, Any], str]] = {}
    statuses: dict[int, tuple[bool, str]] = {}

    for ln in lines:
        m = _RE_ORIG_ACTOR.match(ln)
        if m:
            actor = m.group(1)
            slots = [s.strip() for s in m.group(2).split(",") if s.strip()]
            variables.append(actor)
            domains[actor] = slots
            continue
        m = _RE_ORIG_NEQ.match(ln)
        if m:
            num = int(m.group(1))
            if num > 20:
                return None
            defs[num] = ({"id": f"CLAUSE_{num:02d}", "kind": "neq", "vars": [m.group(2), m.group(3)]}, ln)
            continue
        m = _RE_ORIG_FORBID.match(ln)
        if m:
            num = int(m.group(1))
            if num > 20:
                return None
            defs[num] = (
                {
                    "id": f"CLAUSE_{num:02d}",
                    "kind": "forbid_pair",
                    "vars": [m.group(2), m.group(4)],
                    "vals": [m.group(3), m.group(5)],
                },
                ln,
            )
            continue
        m = _RE_ORIG_IMPLY.match(ln)
        if m:
            num = int(m.group(1))
            if num > 20:
                return None
            defs[num] = (
                {
                    "id": f"CLAUSE_{num:02d}",
                    "kind": "require_implication",
                    "vars": [m.group(2), m.group(4)],
                    "if_val": m.group(3),
                    "then_val": m.group(5),
                },
                ln,
            )
            continue
        m = _RE_ORIG_CAP.match(ln)
        if m:
            num = int(m.group(1))
            if num > 20:
                return None
            members = [x.strip() for x in m.group(2).split(",") if x.strip()]
            defs[num] = (
                {
                    "id": f"CLAUSE_{num:02d}",
                    "kind": "capacity_limit",
                    "vars": members,
                    "val": m.group(3),
                    "max_count": int(m.group(4)),
                },
                ln,
            )
            continue
        m = _RE_ORIG_STATUS.match(ln)
        if m:
            num = int(m.group(1))
            statuses[num] = (m.group(2) == "ENFORCED", ln)

    if not variables or not defs or set(defs.keys()) != set(statuses.keys()):
        return None

    return _assemble_parsed_structure(variables, domains, defs, statuses)


def _parse_structured_rewrite(narrative_text: str) -> dict[str, Any] | None:
    """Parse the meaning-preserving rewritten structured archive layout."""
    lines = [ln.strip() for ln in narrative_text.splitlines() if ln.strip()]
    if not lines or not lines[0].startswith("--- CIVIC ARCHIVE REWRITE ::"):
        return None

    variables: list[str] = []
    domains: dict[str, list[str]] = {}
    defs: dict[int, tuple[dict[str, Any], str]] = {}
    statuses: dict[int, tuple[bool, str]] = {}

    for ln in lines:
        m = _RE_REW_MEMBER.match(ln)
        if m:
            actor = m.group(1)
            slots = [s.strip() for s in m.group(2).split(";") if s.strip()]
            variables.append(actor)
            domains[actor] = slots
            continue
        m = _RE_REW_NEQ.match(ln)
        if m:
            num = int(m.group(1))
            defs[num] = ({"id": f"DECREE_{num:02d}", "kind": "neq", "vars": [m.group(2), m.group(3)]}, ln)
            continue
        m = _RE_REW_FORBID.match(ln)
        if m:
            num = int(m.group(1))
            defs[num] = (
                {
                    "id": f"DECREE_{num:02d}",
                    "kind": "forbid_pair",
                    "vars": [m.group(2), m.group(4)],
                    "vals": [m.group(3), m.group(5)],
                },
                ln,
            )
            continue
        m = _RE_REW_IMPLY.match(ln)
        if m:
            num = int(m.group(1))
            defs[num] = (
                {
                    "id": f"DECREE_{num:02d}",
                    "kind": "require_implication",
                    "vars": [m.group(2), m.group(4)],
                    "if_val": m.group(3),
                    "then_val": m.group(5),
                },
                ln,
            )
            continue
        m = _RE_REW_CAP.match(ln)
        if m:
            num = int(m.group(1))
            members = [x.strip() for x in m.group(2).split(";") if x.strip()]
            defs[num] = (
                {
                    "id": f"DECREE_{num:02d}",
                    "kind": "capacity_limit",
                    "vars": members,
                    "val": m.group(3),
                    "max_count": int(m.group(4)),
                },
                ln,
            )
            continue
        m = _RE_REW_STATUS.match(ln)
        if m:
            num = int(m.group(1))
            statuses[num] = (m.group(2) == "ENACTED", ln)

    if not variables or not defs or set(defs.keys()) != set(statuses.keys()):
        return None

    return _assemble_parsed_structure(variables, domains, defs, statuses)


def _assemble_parsed_structure(
    variables: list[str],
    domains: dict[str, list[str]],
    defs: dict[int, tuple[dict[str, Any], str]],
    statuses: dict[int, tuple[bool, str]],
) -> dict[str, Any]:
    active_constraints: list[dict[str, Any]] = []
    voided_constraints: list[dict[str, Any]] = []
    evidence_by_id: dict[str, list[str]] = {}

    for num in sorted(defs.keys()):
        constraint, def_line = defs[num]
        is_active, stat_line = statuses[num]
        cid = str(constraint["id"])
        evidence_by_id[cid] = [def_line, stat_line]
        if is_active:
            active_constraints.append(constraint)
        else:
            voided_constraints.append(constraint)

    return {
        "world_ir": {
            "variables": variables,
            "domains": domains,
            "constraints": active_constraints,
        },
        "voided_constraints": voided_constraints,
        "evidence_by_id": evidence_by_id,
    }


def _solve_and_ground_from_parsed(
    parsed: dict[str, Any],
    *,
    emit_verbatim_evidence: bool,
) -> dict[str, Any]:
    """Run independent exact solver on extracted IR and collect dual-side verbatim evidence."""
    world_ir = parsed["world_ir"]
    voided_constraints = parsed["voided_constraints"]
    evidence_by_id = parsed["evidence_by_id"]

    sol = solve_world_exact(world_ir)
    if sol["satisfiable"]:
        spans: list[str] = []
        if emit_verbatim_evidence:
            # Autonomously pinpoint counterfactually-critical voided constraint(s):
            # voided constraints whose activation flips SAT -> UNSAT.
            for void_c in voided_constraints:
                trial_ir = {
                    "variables": world_ir["variables"],
                    "domains": world_ir["domains"],
                    "constraints": [*world_ir["constraints"], void_c],
                }
                if not solve_world_exact(trial_ir)["satisfiable"]:
                    spans.extend(evidence_by_id[str(void_c["id"])])
        else:
            spans = ["[UNGROUNDED_SYNTHETIC_CLAIM] exact solver certified satisfiable"]
        return {
            "predicted_sat": True,
            "extracted_ir": world_ir,
            "evidence_spans": spans,
            "decision_score": 1.0,
            "witness_assignment": sol["witness_assignment"],
        }

    if emit_verbatim_evidence:
        spans = []
        for cid in sol["minimal_unsat_core_ids"]:
            spans.extend(evidence_by_id.get(cid, []))
    else:
        spans = ["[UNGROUNDED_SYNTHETIC_CLAIM] exact solver certified unsatisfiable"]
    return {
        "predicted_sat": False,
        "extracted_ir": world_ir,
        "evidence_spans": spans,
        "decision_score": 0.0,
        "witness_assignment": None,
    }


def _run_direct_surface_baseline(play: dict[str, Any]) -> dict[str, Any]:
    """Surface lexical cue heuristic without structured extraction or exact solving."""
    t0 = time.perf_counter()
    text = play["narrative_text"]
    tokens = re.findall(r"[a-z_]+", text.lower())
    clearance_vocab = {
        "waived",
        "waives",
        "voided_waived",
        "revoked_cleared",
        "rescinded",
        "exemption",
        "dispensation",
        "annuls",
        "clearance",
    }
    restriction_vocab = {
        "enforced",
        "enacted",
        "binding",
        "mandated",
        "forbid",
        "ban_combo",
        "prevents",
        "disallows",
        "bars",
        "upholds",
    }
    c_hits = sum(1 for tok in tokens if tok in clearance_vocab)
    r_hits = sum(1 for tok in tokens if tok in restriction_vocab)
    score = (c_hits + 1.0) / (c_hits + r_hits + 2.0)
    predicted_sat = score >= 0.20

    # Grab first line containing a lexical cue (blind to critical vs decoy clause).
    picked_span: list[str] = []
    target_vocab = clearance_vocab if predicted_sat else restriction_vocab
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and any(word in stripped.lower() for word in target_vocab):
            picked_span = [stripped[:220]]
            break

    return {
        "predicted_sat": predicted_sat,
        "extracted_ir": None,
        "evidence_spans": picked_span,
        "decision_score": round(score, 6),
        "witness_assignment": None,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
    }


def _run_goodhart_polarity_collapse_control(play: dict[str, Any]) -> dict[str, Any]:
    """Sham polarity-collapse control: always predicts SAT (100% naive rewrite invariance)."""
    t0 = time.perf_counter()
    _ = play["narrative_text"]
    return {
        "predicted_sat": True,
        "extracted_ir": None,
        "evidence_spans": [],
        "decision_score": 1.0,
        "witness_assignment": None,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
    }


def _run_ungrounded_control(play: dict[str, Any]) -> dict[str, Any]:
    """Solves structured worlds accurately but emits non-verbatim synthetic evidence."""
    t0 = time.perf_counter()
    text = play["narrative_text"]
    parsed = _parse_structured_orig(text) or _parse_structured_rewrite(text)
    if parsed is None:
        return {
            "predicted_sat": None,
            "extracted_ir": None,
            "evidence_spans": [],
            "decision_score": 0.5,
            "witness_assignment": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    out = _solve_and_ground_from_parsed(parsed, emit_verbatim_evidence=False)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return out


def _run_rewrite_fragile_control(play: dict[str, Any]) -> dict[str, Any]:
    """Passes orig structured chronicles with verbatim evidence, fails on rewrites."""
    t0 = time.perf_counter()
    parsed = _parse_structured_orig(play["narrative_text"])
    if parsed is None:
        return {
            "predicted_sat": None,
            "extracted_ir": None,
            "evidence_spans": [],
            "decision_score": 0.5,
            "witness_assignment": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    out = _solve_and_ground_from_parsed(parsed, emit_verbatim_evidence=True)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return out


def _run_exact_symbolic_hybrid(play: dict[str, Any]) -> dict[str, Any]:
    """Strict structured extractor + independent exact solver; abstains on cross-author OOD."""
    t0 = time.perf_counter()
    text = play["narrative_text"]
    parsed = _parse_structured_orig(text) or _parse_structured_rewrite(text)
    if parsed is None:
        return {
            "predicted_sat": None,
            "extracted_ir": None,
            "evidence_spans": [],
            "decision_score": 0.5,
            "witness_assignment": None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    out = _solve_and_ground_from_parsed(parsed, emit_verbatim_evidence=True)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return out


def _run_oracle_extraction_ceiling(play: dict[str, Any]) -> dict[str, Any]:
    """Upper bound: gold structured IR + gold verbatim anchors + independent exact solver."""
    t0 = time.perf_counter()
    gold_ir = play["gold_ir"]
    sol = solve_world_exact(gold_ir)
    return {
        "predicted_sat": bool(sol["satisfiable"]),
        "extracted_ir": gold_ir,
        "evidence_spans": list(play["required_evidence_anchors"]),
        "decision_score": 1.0 if sol["satisfiable"] else 0.0,
        "witness_assignment": sol["witness_assignment"],
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 5),
    }


CONTESTANT_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "name": "direct_surface_baseline",
        "role": "baseline",
        "is_oracle_upper_bound": False,
        "fn": _run_direct_surface_baseline,
    },
    {
        "name": "goodhart_polarity_collapse_control",
        "role": "adversarial_control",
        "is_oracle_upper_bound": False,
        "fn": _run_goodhart_polarity_collapse_control,
    },
    {
        "name": "ungrounded_control",
        "role": "adversarial_control",
        "is_oracle_upper_bound": False,
        "fn": _run_ungrounded_control,
    },
    {
        "name": "rewrite_fragile_control",
        "role": "adversarial_control",
        "is_oracle_upper_bound": False,
        "fn": _run_rewrite_fragile_control,
    },
    {
        "name": "exact_symbolic_hybrid",
        "role": "symbolic_hybrid",
        "is_oracle_upper_bound": False,
        "fn": _run_exact_symbolic_hybrid,
    },
    {
        "name": "oracle_extraction_ceiling",
        "role": "oracle_ceiling",
        "is_oracle_upper_bound": True,
        "fn": _run_oracle_extraction_ceiling,
    },
)


def _score_play_extraction(play: dict[str, Any], pred: dict[str, Any]) -> dict[str, float]:
    """Score semantic extraction independently of solver decision accuracy."""
    extracted_ir = pred.get("extracted_ir")
    if extracted_ir is None or not extracted_ir.get("variables"):
        return {
            "extraction_f1": 0.0,
            "exact_extraction_rate": 0.0,
            "pos_recall": 0.0,
            "neg_specificity": 0.0,
            "balanced_extraction_fidelity": 0.0,
        }

    gold_ir = play["gold_ir"]
    gold_active = {canonical_constraint_key(c) for c in gold_ir["constraints"]}
    gold_voided = {canonical_constraint_key(c) for c in play["gold_voided_constraints"]}
    pred_active = {canonical_constraint_key(c) for c in extracted_ir.get("constraints", [])}

    tp = len(pred_active & gold_active)
    pos_recall = tp / len(gold_active) if gold_active else 1.0
    precision = tp / len(pred_active) if pred_active else (1.0 if not gold_active else 0.0)
    extraction_f1 = (
        (2.0 * precision * pos_recall / (precision + pos_recall))
        if (precision + pos_recall) > 0.0
        else 0.0
    )
    neg_specificity = (
        len(gold_voided - pred_active) / len(gold_voided) if gold_voided else 1.0
    )
    exact_match = (
        1.0
        if (
            canonical_ir_fingerprint(extracted_ir) == canonical_ir_fingerprint(gold_ir)
            and len(pred_active & gold_voided) == 0
        )
        else 0.0
    )
    return {
        "extraction_f1": extraction_f1,
        "exact_extraction_rate": exact_match,
        "pos_recall": pos_recall,
        "neg_specificity": neg_specificity,
        "balanced_extraction_fidelity": 0.5 * (pos_recall + neg_specificity),
    }


def _evaluate_contestant_on_split(
    contestant: dict[str, Any],
    quads: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate one contestant on a quad split with strictly separated metrics."""
    fn = contestant["fn"]
    is_oracle = bool(contestant["is_oracle_upper_bound"])

    ext_f1_vals: list[float] = []
    exact_ext_vals: list[float] = []
    pos_rec_vals: list[float] = []
    neg_spec_vals: list[float] = []
    bal_fid_vals: list[float] = []
    sat_evid_vals: list[float] = []
    unsat_evid_vals: list[float] = []
    dual_evid_vals: list[float] = []
    abstain_vals: list[float] = []

    solver_acc_vals: list[float] = []
    sat_pred_recall_vals: list[float] = []
    unsat_pred_spec_vals: list[float] = []
    evid_flip_orig_vals: list[float] = []
    evid_flip_rew_vals: list[float] = []
    rewrite_inv_vals: list[float] = []
    joint_vals: list[float] = []
    latencies_ms: list[float] = []

    for quad in quads:
        play_results: dict[str, dict[str, Any]] = {}
        play_evid_ok: dict[str, bool] = {}
        play_correct: dict[str, bool] = {}

        for pkey in ("W_pos_orig", "W_neg_orig", "W_pos_rewrite", "W_neg_rewrite"):
            play = quad["plays"][pkey]
            if is_oracle:
                pred = fn(play)
            else:
                # Strictly isolate non-oracle contestants from gold metadata & anchors.
                sanitized_play = {
                    "play_id": play["play_id"],
                    "narrative_text": play["narrative_text"],
                }
                pred = fn(sanitized_play)

            ext = _score_play_extraction(play, pred)
            evid = verify_verbatim_evidence(play, pred.get("evidence_spans", []))
            abstained = pred["predicted_sat"] is None

            ext_f1_vals.append(ext["extraction_f1"])
            exact_ext_vals.append(ext["exact_extraction_rate"])
            pos_rec_vals.append(ext["pos_recall"])
            neg_spec_vals.append(ext["neg_specificity"])
            bal_fid_vals.append(ext["balanced_extraction_fidelity"])
            abstain_vals.append(1.0 if abstained else 0.0)
            latencies_ms.append(float(pred.get("latency_ms", 0.0)))

            pred_sat = pred["predicted_sat"]
            evid_ok = (
                bool(evid["valid"])
                and (not abstained)
                and (bool(pred_sat) == bool(play["gold_sat"]))
            )
            dual_evid_vals.append(1.0 if evid_ok else 0.0)
            if play["gold_sat"]:
                sat_evid_vals.append(1.0 if evid_ok else 0.0)
            else:
                unsat_evid_vals.append(1.0 if evid_ok else 0.0)

            correct = (pred_sat is not None) and (bool(pred_sat) == bool(play["gold_sat"]))
            if correct and play["gold_sat"] and pred.get("witness_assignment") is not None:
                witness = pred["witness_assignment"]
                gold_vars = set(play["gold_ir"]["variables"])
                correct = set(witness.keys()) == gold_vars and all(
                    _constraint_satisfied_full(c, witness)
                    for c in play["gold_ir"]["constraints"]
                )

            solver_acc_vals.append(1.0 if correct else 0.0)
            if play["gold_sat"]:
                sat_pred_recall_vals.append(1.0 if pred_sat is True else 0.0)
            else:
                unsat_pred_spec_vals.append(1.0 if pred_sat is False else 0.0)

            play_results[pkey] = pred
            play_evid_ok[pkey] = evid_ok
            play_correct[pkey] = correct

        orig_flip = (
            play_correct["W_pos_orig"]
            and play_correct["W_neg_orig"]
            and play_evid_ok["W_pos_orig"]
            and play_evid_ok["W_neg_orig"]
        )
        rew_flip = (
            play_correct["W_pos_rewrite"]
            and play_correct["W_neg_rewrite"]
            and play_evid_ok["W_pos_rewrite"]
            and play_evid_ok["W_neg_rewrite"]
        )

        pos_same = (
            play_results["W_pos_orig"]["predicted_sat"]
            == play_results["W_pos_rewrite"]["predicted_sat"]
            and play_results["W_pos_orig"].get("witness_assignment")
            == play_results["W_pos_rewrite"].get("witness_assignment")
        )
        neg_same = (
            play_results["W_neg_orig"]["predicted_sat"]
            == play_results["W_neg_rewrite"]["predicted_sat"]
        )
        rew_inv = pos_same and neg_same
        joint_ok = orig_flip and rew_flip and rew_inv

        evid_flip_orig_vals.append(1.0 if orig_flip else 0.0)
        evid_flip_rew_vals.append(1.0 if rew_flip else 0.0)
        rewrite_inv_vals.append(1.0 if rew_inv else 0.0)
        joint_vals.append(1.0 if joint_ok else 0.0)

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 6) if vals else 0.0

    extraction_metrics = {
        "extraction_f1": _mean(ext_f1_vals),
        "exact_extraction_rate": _mean(exact_ext_vals),
        "pos_recall": _mean(pos_rec_vals),
        "neg_specificity": _mean(neg_spec_vals),
        "balanced_extraction_fidelity": _mean(bal_fid_vals),
        "sat_void_evidence_rate": _mean(sat_evid_vals),
        "unsat_active_evidence_rate": _mean(unsat_evid_vals),
        "dual_evidence_valid_rate": _mean(dual_evid_vals),
        "abstention_rate": _mean(abstain_vals),
    }
    solver_and_joint_metrics = {
        "solver_accuracy": _mean(solver_acc_vals),
        "evid_flip_orig": _mean(evid_flip_orig_vals),
        "evid_flip_rew": _mean(evid_flip_rew_vals),
        "rewrite_invariance": _mean(rewrite_inv_vals),
        "joint_evid_flip_and_rewrite_invariance": _mean(joint_vals),
        "mean_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 5) if latencies_ms else 0.0,
    }
    anti_goodhart_gate = evaluate_anti_goodhart_gate(
        pos_recall=extraction_metrics["pos_recall"],
        neg_specificity=extraction_metrics["neg_specificity"],
        dual_evidence_valid_rate=extraction_metrics["dual_evidence_valid_rate"],
        sat_prediction_recall=_mean(sat_pred_recall_vals),
        unsat_prediction_specificity=_mean(unsat_pred_spec_vals),
        abstention_rate=extraction_metrics["abstention_rate"],
    )

    return {
        "role": contestant["role"],
        "is_oracle_upper_bound": is_oracle,
        "extraction_metrics": extraction_metrics,
        "solver_and_joint_metrics": solver_and_joint_metrics,
        "anti_goodhart_gate": anti_goodhart_gate,
    }


def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a receipt excluding receipt_sha256."""
    payload = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode(
        "utf-8"
    )
    return hashlib.sha256(raw).hexdigest()


def validate_qualification_receipt(receipt: dict[str, Any]) -> None:
    """Validate receipt strictly against Draft 2020-12 cpu_qualification_receipt.v1.schema.json."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(receipt), key=lambda err: list(err.absolute_path))
    if errors:
        formatted = "; ".join(
            f"{'/'.join(str(p) for p in err.absolute_path) or '<root>'}: {err.message}"
            for err in errors[:5]
        )
        raise ValueError(f"Qualification receipt failed Draft 2020-12 schema validation: {formatted}")


def run_cpu_qualification(
    *,
    seed: int = 20261225,
    n_structured_roots: int = 12,
    n_cross_author_roots: int = 6,
    excluded_root_ids: Iterable[str] = (),
    excluded_prefixes: Iterable[str] = (),
    strict_schema: bool = True,
) -> dict[str, Any]:
    """Run the end-to-end deterministic CPU qualification suite and emit a validated receipt."""
    t0 = time.perf_counter()
    suite = generate_heldout_quad_suite(
        seed=seed,
        n_structured_roots=n_structured_roots,
        n_cross_author_roots=n_cross_author_roots,
    )
    solver_bytes = get_exact_solver_source_bytes()
    solver_sha256 = hashlib.sha256(solver_bytes).hexdigest()

    leakage_audit = audit_root_leakage(
        suite["root_ids"],
        excluded_root_ids=excluded_root_ids,
        excluded_prefixes=excluded_prefixes,
    )
    authorship_audit = audit_cross_author_independence(
        suite["structured_heldout"],
        suite["cross_author_ood"],
    )

    structured_contestants: dict[str, Any] = {}
    cross_author_contestants: dict[str, Any] = {}
    for contestant in CONTESTANT_REGISTRY:
        name = contestant["name"]
        structured_contestants[name] = _evaluate_contestant_on_split(
            contestant, suite["structured_heldout"]
        )
        cross_author_contestants[name] = _evaluate_contestant_on_split(
            contestant, suite["cross_author_ood"]
        )

    s_gh = structured_contestants["goodhart_polarity_collapse_control"]
    s_ung = structured_contestants["ungrounded_control"]
    s_rf = structured_contestants["rewrite_fragile_control"]
    s_surf = structured_contestants["direct_surface_baseline"]
    s_hyb = structured_contestants["exact_symbolic_hybrid"]
    s_ora = structured_contestants["oracle_extraction_ceiling"]
    o_hyb = cross_author_contestants["exact_symbolic_hybrid"]
    o_ora = cross_author_contestants["oracle_extraction_ceiling"]

    qualification_checks = {
        "zero_train_dev_sealed_overlap": bool(leakage_audit["zero_overlap"]),
        "quad_exact_solver_ground_truth_verified": bool(
            suite["ground_truth_summary"]["quad_ground_truth_verified"]
        ),
        "cross_author_lexical_independence_verified": bool(
            authorship_audit["independence_verified"]
        ),
        "goodhart_collapse_caught": bool(
            s_gh["anti_goodhart_gate"]["status"] == "GOODHART_FLAGGED"
            and s_gh["anti_goodhart_gate"]["polarity_diagnostics"]["polarity_collapsed"] is True
            and s_gh["solver_and_joint_metrics"]["rewrite_invariance"] == 1.0
            and s_gh["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
        ),
        "ungrounded_control_caught": bool(
            s_ung["solver_and_joint_metrics"]["solver_accuracy"] == 1.0
            and s_ung["extraction_metrics"]["dual_evidence_valid_rate"] == 0.0
            and s_ung["solver_and_joint_metrics"]["evid_flip_orig"] == 0.0
            and s_ung["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
        ),
        "rewrite_fragile_control_caught": bool(
            s_rf["solver_and_joint_metrics"]["evid_flip_orig"] == 1.0
            and s_rf["solver_and_joint_metrics"]["evid_flip_rew"] == 0.0
            and s_rf["solver_and_joint_metrics"]["rewrite_invariance"] == 0.0
            and s_rf["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
        ),
        "surface_baseline_below_hybrid": bool(
            s_surf["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"]
            < s_hyb["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"]
            and s_surf["extraction_metrics"]["extraction_f1"]
            < s_hyb["extraction_metrics"]["extraction_f1"]
        ),
        "symbolic_hybrid_structured_pass_and_ood_honest_abstention": bool(
            s_hyb["anti_goodhart_gate"]["status"] == "FEASIBLE"
            and s_hyb["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 1.0
            and s_hyb["extraction_metrics"]["dual_evidence_valid_rate"] == 1.0
            and o_hyb["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 0.0
            and o_hyb["extraction_metrics"]["abstention_rate"] == 1.0
        ),
        "oracle_ceiling_solves_both_splits": bool(
            s_ora["anti_goodhart_gate"]["status"] == "FEASIBLE"
            and s_ora["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 1.0
            and o_ora["anti_goodhart_gate"]["status"] == "FEASIBLE"
            and o_ora["solver_and_joint_metrics"]["joint_evid_flip_and_rewrite_invariance"] == 1.0
        ),
    }

    total_roots = n_structured_roots + n_cross_author_roots
    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "seed": int(seed),
        "suite_summary": {
            "root_namespace_prefix": ROOT_NAMESPACE_PREFIX,
            "n_structured_roots": n_structured_roots,
            "n_structured_quads": n_structured_roots,
            "n_structured_plays": n_structured_roots * 4,
            "n_cross_author_roots": n_cross_author_roots,
            "n_cross_author_quads": n_cross_author_roots,
            "n_cross_author_plays": n_cross_author_roots * 4,
            "total_roots": total_roots,
            "total_quads": total_roots,
            "total_plays": total_roots * 4,
            "root_ids": list(suite["root_ids"]),
        },
        "exact_solver_reference": {
            "algorithm": "deterministic_backtracking_forward_checking_mus",
            "source_utf8_bytes": len(solver_bytes),
            "source_sha256": solver_sha256,
            "quad_ground_truth_verified": bool(
                suite["ground_truth_summary"]["quad_ground_truth_verified"]
            ),
            "verified_sat_plays": int(suite["ground_truth_summary"]["verified_sat_plays"]),
            "verified_unsat_plays": int(suite["ground_truth_summary"]["verified_unsat_plays"]),
            "total_states_explored_ground_truth": int(
                suite["ground_truth_summary"]["total_states_explored_ground_truth"]
            ),
        },
        "leakage_audit": leakage_audit,
        "authorship_independence_audit": authorship_audit,
        "splits": {
            "structured_heldout": {
                "n_quads": n_structured_roots,
                "n_plays": n_structured_roots * 4,
                "contestants": structured_contestants,
            },
            "cross_author_ood": {
                "n_quads": n_cross_author_roots,
                "n_plays": n_cross_author_roots * 4,
                "contestants": cross_author_contestants,
            },
        },
        "qualification_checks": qualification_checks,
        "all_checks_passed": all(qualification_checks.values()),
        "runtime_sec": round(time.perf_counter() - t0, 4),
    }
    receipt["receipt_sha256"] = compute_receipt_sha256(receipt)

    if strict_schema:
        validate_qualification_receipt(receipt)
    return receipt


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running deterministic CPU qualification."""
    parser = argparse.ArgumentParser(
        description="Run STORYWORLD-100M deterministic CPU qualification harness."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the validated qualification receipt JSON.",
    )
    parser.add_argument("--seed", type=int, default=20261225, help="Deterministic RNG seed.")
    parser.add_argument(
        "--n-structured-roots",
        type=int,
        default=12,
        help="Number of structured held-out roots (4 plays per root).",
    )
    parser.add_argument(
        "--n-cross-author-roots",
        type=int,
        default=6,
        help="Number of cross-author OOD roots (4 plays per root).",
    )
    args = parser.parse_args(argv)

    receipt = run_cpu_qualification(
        seed=args.seed,
        n_structured_roots=args.n_structured_roots,
        n_cross_author_roots=args.n_cross_author_roots,
        strict_schema=True,
    )
    serialized = json.dumps(receipt, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized, encoding="utf-8", newline="\n")
    else:
        print(serialized, end="")

    return 0 if receipt["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
