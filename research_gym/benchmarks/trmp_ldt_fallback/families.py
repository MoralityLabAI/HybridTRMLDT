"""Canonical-hashed independent constraint families & split custody for TRMP-LDT-FALLBACK-GYM-01.

Families (all producing public k-CNF without exposing planted assignments or SAT/UNSAT labels):
  1. random_3sat: unconditioned distinct-clause 3-CNF (including 14C strata + unseen size 168)
  2. planted_3sat: quiet/planted 3-CNF mixed with matched-dimension unconditioned controls
  3. circuit_equiv: combinational miter circuit equivalence (UNSAT) vs single-fault inequivalence (SAT)
  4. exact_cover: set-partitioning exact-cover encodings (feasible SAT & obstructed UNSAT)
  5. graph_coloring: k-coloring of structured graphs (k-colorable SAT & clique-obstructed UNSAT)

Custody rules:
  - Reserved seeds 610000..610063 and ARG-03-N identifiers are strictly forbidden.
  - Historical exposed seeds (< 5_000_000) and smoke seed 5_110_000 are rejected for new splits.
  - Development, calibration, and prospectively reserved confirmation splits occupy disjoint root namespaces.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from closeout_guards import assert_confirmation_seed, generation_scope

RESERVED_SEED_MIN = 610000
RESERVED_SEED_MAX = 610063
HISTORICAL_MIN_SAFE_SEED = 5_200_000
EXPOSED_GYM01_CONFIRM_SEED_MIN = 8_000_000
EXPOSED_GYM01_CONFIRM_SEED_MAX = 8_159_999

SPLIT_SEED_BASES: Dict[str, int] = {
    "dev": 6_000_000,
    "calibration": 7_000_000,
    "exposed_gym01_diagnostic": 8_000_000,
    "confirm": 8_000_000,       # Historical GYM-01 namespace; root indices 0..15 are EXPOSED and blocked for fresh confirmation
    "confirm_v2": 9_000_000,    # Prospectively reserved GYM-02 confirmation namespace (sealed until EvalMath preflight passes)
    "dev_v2": 10_000_000,       # GYM-02 development roots
    "pilot_v2": 11_000_000,     # GYM-02 independent pilot roots for EvalMath preflight
    "synthetic_custody_test": 12_000_000,  # unit-test namespace only
}

# Preserve exact 14C 9 strata + unseen size 168
RANDOM_3SAT_STRATA: Tuple[Tuple[int, float], ...] = (
    (48, 3.9),
    (48, 4.25),
    (48, 4.6),
    (96, 3.9),
    (96, 4.25),
    (96, 4.6),
    (144, 3.9),
    (144, 4.25),
    (144, 4.6),
    (168, 4.25),  # unseen larger size
)

FAMILIES: Tuple[str, ...] = (
    "random_3sat",
    "planted_3sat",
    "circuit_equiv",
    "exact_cover",
    "graph_coloring",
)


def assert_seed_custody(seed: int, tag: str = "") -> None:
    """Enforce reserved-seed and ARG-03-N seal custody."""
    s = int(seed)
    assert_confirmation_seed(s)
    if RESERVED_SEED_MIN <= s <= RESERVED_SEED_MAX:
        raise ValueError(
            f"Custody violation: seed {s} is in reserved sealed range {RESERVED_SEED_MIN}..{RESERVED_SEED_MAX}"
        )
    if "arg-03-n" in tag.lower() or "arg03n" in tag.lower():
        raise ValueError(f"Custody violation: tag {tag!r} references sealed ARG-03-N partition")
    if s < HISTORICAL_MIN_SAFE_SEED and tag != "smoke_qualification":
        raise ValueError(
            f"Custody violation: seed {s} < {HISTORICAL_MIN_SAFE_SEED} overlaps historical exposed roots"
        )


def canonicalize_clauses(clauses: Sequence[Sequence[int]]) -> List[Tuple[int, ...]]:
    """Canonical ordering: sort literals within each clause by (abs(l), l), sort unique clauses."""
    canon = set()
    for cl in clauses:
        if not cl:
            raise ValueError("Empty clause is not valid in generator output")
        ordered = tuple(sorted((int(l) for l in cl), key=lambda x: (abs(x), x)))
        # Drop tautologies only if accidentally produced; validate non-zero literals
        if any(l == 0 for l in ordered):
            raise ValueError("Zero literal in clause")
        canon.add(ordered)
    return sorted(canon)


def canonical_formula_hash(n: int, clauses: Sequence[Sequence[int]]) -> str:
    """Cryptographic SHA-256 over canonical CNF representation."""
    canon = canonicalize_clauses(clauses)
    payload = json.dumps({"n": int(n), "clauses": canon}, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def clauses_to_dimacs(n: int, clauses: Sequence[Sequence[int]]) -> str:
    """Serialize canonical CNF to standard DIMACS text (lossless)."""
    canon = canonicalize_clauses(clauses)
    lines = [f"p cnf {int(n)} {len(canon)}"]
    for cl in canon:
        lines.append(" ".join(str(int(l)) for l in cl) + " 0")
    return "\n".join(lines) + "\n"


def dimacs_to_clauses(text: str) -> Tuple[int, List[Tuple[int, ...]]]:
    """Parse standard DIMACS CNF text back into (n, canonical_clauses)."""
    n_vars = 0
    declared_m = None
    clauses: List[Tuple[int, ...]] = []
    cur: List[int] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("c"):
            continue
        if line.startswith("p "):
            parts = line.split()
            if len(parts) < 4 or parts[1] != "cnf":
                raise ValueError(f"Invalid DIMACS header: {line!r}")
            n_vars = int(parts[2])
            declared_m = int(parts[3])
            continue
        for tok in line.split():
            lit = int(tok)
            if lit == 0:
                if not cur:
                    raise ValueError("Empty clause in DIMACS CNF")
                clauses.append(tuple(cur))
                cur = []
            else:
                cur.append(lit)
    if cur:
        raise ValueError("Unterminated clause in DIMACS CNF")
    if declared_m is not None and len(clauses) != declared_m:
        raise ValueError(f"DIMACS clause count mismatch: header={declared_m}, parsed={len(clauses)}")
    return n_vars, canonicalize_clauses(clauses)


def pack_csr(clauses: Sequence[Sequence[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Pack variable-width CNF clauses into contiguous CSR int32 arrays (offsets, lits)."""
    offsets = np.empty(len(clauses) + 1, dtype=np.int32)
    flat: List[int] = []
    pos = 0
    for i, cl in enumerate(clauses):
        offsets[i] = pos
        flat.extend(int(x) for x in cl)
        pos += len(cl)
    offsets[len(clauses)] = pos
    return np.ascontiguousarray(offsets, dtype=np.int32), np.ascontiguousarray(flat, dtype=np.int32)


@dataclass(frozen=True)
class CNFInstance:
    """Public constraint instance. Never stores planted assignment or oracle SAT/UNSAT label."""

    instance_id: str
    split: str
    root_id: str
    root_index: int
    family: str
    stratum: str
    seed: int
    n: int
    clauses: Tuple[Tuple[int, ...], ...]
    formula_sha256: str
    is_unseen_structure: bool = False

    def public_meta(self) -> Dict[str, object]:
        return {
            "instance_id": self.instance_id,
            "split": self.split,
            "root_id": self.root_id,
            "root_index": self.root_index,
            "family": self.family,
            "stratum": self.stratum,
            "seed": self.seed,
            "n": self.n,
            "m": len(self.clauses),
            "formula_sha256": self.formula_sha256,
            "is_unseen_structure": self.is_unseen_structure,
        }


# ---------------- Family 1: Unconditioned Random 3-SAT ----------------

def generate_random_3sat(seed: int, n: int, density: float) -> Tuple[int, List[Tuple[int, ...]]]:
    assert_seed_custody(seed)
    rng = random.Random(seed)
    target_m = round(n * density)
    rows = set()
    while len(rows) < target_m:
        vs = sorted(rng.sample(range(1, n + 1), 3))
        rows.add(tuple(x if rng.randrange(2) else -x for x in vs))
    return n, sorted(rows)


# ---------------- Family 2: Planted 3-SAT + Matched Control ----------------

def generate_planted_3sat(seed: int, n: int, density: float, plant: bool) -> Tuple[int, List[Tuple[int, ...]]]:
    """Generate either a quiet/balanced planted 3-CNF or a matched-dimension unconditioned dense 3-CNF.
    The planted assignment is discarded immediately and never exposed.
    """
    assert_seed_custody(seed)
    rng = random.Random(seed)
    target_m = round(n * density)
    if not plant:
        return generate_random_3sat(seed + 7919, n, density)
    hidden = [rng.randrange(2) for _ in range(n)]
    rows = set()
    # Balanced 3-SAT clause weights (1-true, 2-true, 3-true) to avoid trivial polarity bias
    while len(rows) < target_m:
        vs = sorted(rng.sample(range(1, n + 1), 3))
        lits = tuple(x if rng.randrange(2) else -x for x in vs)
        sat_count = sum(1 for l in lits if bool(hidden[abs(l) - 1]) == (l > 0))
        if sat_count == 0:
            continue
        # Rejection probability to approximate quiet planting (favor 1- or 2-sat clauses over 3-sat)
        if sat_count == 3 and rng.random() > 0.35:
            continue
        rows.add(lits)
    del hidden
    return n, sorted(rows)


# ---------------- Family 3: Structured Circuit Equivalence / Inequivalence ----------------

def _tseitin_and(out: int, a: int, b: int) -> List[Tuple[int, ...]]:
    return [(-out, a), (-out, b), (out, -a, -b)]


def _tseitin_or(out: int, a: int, b: int) -> List[Tuple[int, ...]]:
    return [(out, -a), (out, -b), (-out, a, b)]


def _tseitin_xor(out: int, a: int, b: int) -> List[Tuple[int, ...]]:
    return [(-out, -a, -b), (-out, a, b), (out, -a, b), (out, a, -b)]


def _tseitin_not(out: int, a: int) -> List[Tuple[int, ...]]:
    return [(-out, -a), (out, a)]


def _tseitin_nand(out: int, a: int, b: int) -> List[Tuple[int, ...]]:
    return [(out, a), (out, b), (-out, -a, -b)]


def _tseitin_nor(out: int, a: int, b: int) -> List[Tuple[int, ...]]:
    return [(-out, -a), (-out, -b), (out, a, b)]


def generate_circuit_equiv(
    seed: int,
    n_inputs: int,
    n_gates: int,
    inject_fault: bool,
) -> Tuple[int, List[Tuple[int, ...]]]:
    """Combinational logic miter: Circuit A vs algebraically rewritten Circuit B.
    - inject_fault=False: Circuit B is functionally equivalent via De Morgan / NAND-XOR rewrites -> miter UNSAT.
    - inject_fault=True: Single-gate structural fault in Circuit B -> miter usually SAT (inequivalent).
    """
    assert_seed_custody(seed)
    rng = random.Random(seed)
    next_var = n_inputs + 1
    clauses: List[Tuple[int, ...]] = []

    def alloc() -> int:
        nonlocal next_var
        v = next_var
        next_var += 1
        return v

    # Build Circuit A DAG over inputs 1..n_inputs
    wires_a: List[int] = list(range(1, n_inputs + 1))
    gates: List[Tuple[str, int, int, int]] = []  # (op, idx_a, idx_b, wire_a)
    for g in range(n_gates):
        op = rng.choice(("AND", "OR", "XOR", "NAND"))
        ia = rng.randrange(len(wires_a))
        ib = rng.randrange(len(wires_a))
        if ib == ia:
            ib = (ia + 1) % len(wires_a)
        wa = wires_a[ia]
        wb = wires_a[ib]
        out_a = alloc()
        if op == "AND":
            clauses.extend(_tseitin_and(out_a, wa, wb))
        elif op == "OR":
            clauses.extend(_tseitin_or(out_a, wa, wb))
        elif op == "XOR":
            clauses.extend(_tseitin_xor(out_a, wa, wb))
        else:
            clauses.extend(_tseitin_nand(out_a, wa, wb))
        wires_a.append(out_a)
        gates.append((op, ia, ib, out_a))

    # Build Circuit B using algebraically equivalent De Morgan / dual rewrites
    wires_b: List[int] = list(range(1, n_inputs + 1))
    fault_gate = (n_gates - 1) if inject_fault else -1

    for g_idx, (op, ia, ib, _wa_out) in enumerate(gates):
        wa = wires_b[ia]
        wb = wires_b[ib]
        if g_idx == fault_gate:
            # Inject a genuine functional bug at this gate (guaranteed different truth table)
            out_b = alloc()
            if op == "AND":
                clauses.extend(_tseitin_nor(out_b, wa, wb))
            elif op == "OR":
                clauses.extend(_tseitin_nand(out_b, wa, wb))
            elif op == "XOR":
                clauses.extend(_tseitin_and(out_b, wa, wb))
            else:
                clauses.extend(_tseitin_or(out_b, wa, wb))
            wires_b.append(out_b)
        else:
            # Equivalent algebraic rewrite:
            # AND(a,b) == NOT(OR(NOT a, NOT b))
            # OR(a,b)  == NOT(AND(NOT a, NOT b))
            # NAND(a,b) == OR(NOT a, NOT b)
            # XOR(a,b) == OR(AND(a, NOT b), AND(NOT a, b))
            if op == "AND":
                na, nb, tmp, out_b = alloc(), alloc(), alloc(), alloc()
                clauses.extend(_tseitin_not(na, wa))
                clauses.extend(_tseitin_not(nb, wb))
                clauses.extend(_tseitin_or(tmp, na, nb))
                clauses.extend(_tseitin_not(out_b, tmp))
            elif op == "OR":
                na, nb, tmp, out_b = alloc(), alloc(), alloc(), alloc()
                clauses.extend(_tseitin_not(na, wa))
                clauses.extend(_tseitin_not(nb, wb))
                clauses.extend(_tseitin_and(tmp, na, nb))
                clauses.extend(_tseitin_not(out_b, tmp))
            elif op == "NAND":
                na, nb, out_b = alloc(), alloc(), alloc()
                clauses.extend(_tseitin_not(na, wa))
                clauses.extend(_tseitin_not(nb, wb))
                clauses.extend(_tseitin_or(out_b, na, nb))
            else:  # XOR
                na, nb, t1, t2, out_b = alloc(), alloc(), alloc(), alloc(), alloc()
                clauses.extend(_tseitin_not(na, wa))
                clauses.extend(_tseitin_not(nb, wb))
                clauses.extend(_tseitin_and(t1, wa, nb))
                clauses.extend(_tseitin_and(t2, na, wb))
                clauses.extend(_tseitin_or(out_b, t1, t2))
            wires_b.append(out_b)

    # Miter output: assert at least one of the last 3 outputs differs between A and B
    k_outs = min(3, n_gates)
    diff_vars = []
    for offset in range(1, k_outs + 1):
        dv = alloc()
        clauses.extend(_tseitin_xor(dv, wires_a[-offset], wires_b[-offset]))
        diff_vars.append(dv)
    clauses.append(tuple(diff_vars))

    n_total = next_var - 1
    return n_total, canonicalize_clauses(clauses)


# ---------------- Family 4: Exact Cover ----------------

def generate_exact_cover(
    seed: int,
    universe_size: int,
    n_subsets: int,
    feasible: bool,
) -> Tuple[int, List[Tuple[int, ...]]]:
    """Exact cover: choose subsets x_1..x_S so every element u in 0..U-1 is covered EXACTLY once.
    - feasible=True: embeds a valid exact partition plus random distractor subsets -> SAT.
    - feasible=False: forces an exact-cover parity/pigeonhole obstruction (no element trivially empty!) -> UNSAT.
    """
    assert_seed_custody(seed)
    rng = random.Random(seed)
    subsets: List[Tuple[int, ...]] = []

    if feasible:
        perm = list(range(universe_size))
        rng.shuffle(perm)
        idx = 0
        while idx < universe_size:
            rem = universe_size - idx
            sz = rem if rem <= 4 else rng.choice((2, 3, 4))
            if rem - sz == 1:
                sz = 2
            subsets.append(tuple(sorted(perm[idx : idx + sz])))
            idx += sz
        # Add distractor subsets of size 2..4
        while len(subsets) < n_subsets:
            sz = rng.choice((2, 3, 4))
            sub = tuple(sorted(rng.sample(range(universe_size), sz)))
            if sub not in subsets:
                subsets.append(sub)
    else:
        # Non-trivial UNSAT exact cover: every element has >= 2 covering subsets,
        # but all subsets covering a hidden subset S_odd (size 5) have even cardinality inside S_odd
        # (every subset intersects S_odd in 0 or 2 elements -> parity obstruction: impossible to partition 5 elements by 2s!)
        perm = list(range(universe_size))
        rng.shuffle(perm)
        odd_block = set(perm[:5])
        rest = perm[5:]
        # Ensure every element of odd_block is covered by pairs inside odd_block + elements from rest
        pairs_in_odd = [(perm[i], perm[j]) for i in range(5) for j in range(i + 1, 5)]
        rng.shuffle(pairs_in_odd)
        for p0, p1 in pairs_in_odd[:8]:
            extra = rng.sample(rest, rng.choice((1, 2)))
            sub = tuple(sorted((p0, p1, *extra)))
            if sub not in subsets:
                subsets.append(sub)
        # Ensure all rest elements are covered too, never intersecting odd_block in an odd count
        for elem in rest:
            if not any(elem in s for s in subsets):
                others = rng.sample([r for r in rest if r != elem], min(2, len(rest) - 1))
                sub = tuple(sorted((elem, *others)))
                if sub not in subsets:
                    subsets.append(sub)
        while len(subsets) < n_subsets:
            if rng.random() < 0.45 and len(rest) >= 2:
                p0, p1 = rng.sample(list(odd_block), 2)
                extra = rng.sample(rest, rng.choice((1, 2)))
                sub = tuple(sorted((p0, p1, *extra)))
            else:
                sz = min(len(rest), rng.choice((2, 3, 4)))
                sub = tuple(sorted(rng.sample(rest, sz)))
            if sub not in subsets:
                subsets.append(sub)

    rng.shuffle(subsets)
    n_vars = len(subsets)
    clauses: List[Tuple[int, ...]] = []
    # Map each universe element to covering subset variables (1-indexed)
    for u in range(universe_size):
        cover = [i + 1 for i, s in enumerate(subsets) if u in s]
        if not cover:
            # Safeguard: ensure no trivial empty clause
            pick = rng.randrange(n_vars)
            subsets[pick] = tuple(sorted(set(subsets[pick]) | {u}))
            cover = [pick + 1]
        # At least one
        clauses.append(tuple(cover))
        # At most one (pairwise)
        for a in range(len(cover)):
            for b in range(a + 1, len(cover)):
                clauses.append((-cover[a], -cover[b]))
    return n_vars, canonicalize_clauses(clauses)


# ---------------- Family 5: Graph k-Coloring ----------------

def generate_graph_coloring(
    seed: int,
    n_vertices: int,
    k_colors: int,
    colorable: bool,
) -> Tuple[int, List[Tuple[int, ...]]]:
    """Graph k-coloring encoded in CNF: var(v, c) = v * k_colors + c + 1.
    - colorable=True: dense k-partite graph near threshold (guaranteed k-colorable, hidden coloring discarded).
    - colorable=False: matched-edge-count graph containing a planted (k+1)-clique (guaranteed UNSAT).
    """
    assert_seed_custody(seed)
    rng = random.Random(seed)
    target_edges = int(round(n_vertices * (k_colors + 1.35)))
    edges = set()

    if colorable:
        colors = [i % k_colors for i in range(n_vertices)]
        rng.shuffle(colors)
        candidates = [
            (u, v)
            for u in range(n_vertices)
            for v in range(u + 1, n_vertices)
            if colors[u] != colors[v]
        ]
        rng.shuffle(candidates)
        for e in candidates[: min(target_edges, len(candidates))]:
            edges.add(e)
        del colors
    else:
        # Plant a (k+1)-clique on random vertices + fill remaining edges across random k-partition
        clique = sorted(rng.sample(range(n_vertices), k_colors + 1))
        for i in range(len(clique)):
            for j in range(i + 1, len(clique)):
                edges.add((clique[i], clique[j]))
        colors = [i % k_colors for i in range(n_vertices)]
        rng.shuffle(colors)
        candidates = [
            (u, v)
            for u in range(n_vertices)
            for v in range(u + 1, n_vertices)
            if colors[u] != colors[v] and (u, v) not in edges
        ]
        rng.shuffle(candidates)
        need = max(0, target_edges - len(edges))
        for e in candidates[: min(need, len(candidates))]:
            edges.add(e)
        del colors

    def var(v: int, c: int) -> int:
        return v * k_colors + c + 1

    clauses: List[Tuple[int, ...]] = []
    # Each vertex has at least one color and at most one color
    for v in range(n_vertices):
        clauses.append(tuple(var(v, c) for c in range(k_colors)))
        for c1 in range(k_colors):
            for c2 in range(c1 + 1, k_colors):
                clauses.append((-var(v, c1), -var(v, c2)))
    # Adjacent vertices cannot share a color
    for u, v in sorted(edges):
        for c in range(k_colors):
            clauses.append((-var(u, c), -var(v, c)))

    return n_vertices * k_colors, canonicalize_clauses(clauses)


# ---------------- Suite Builder with Strict Split Custody ----------------

def build_root_suite(
    split: str,
    root_indices: Sequence[int],
    *,
    include_unseen: bool = False,
    allow_exposed_gym01_confirm: bool = False,
    confirmation_registration: dict | None = None,
) -> List[CNFInstance]:
    """Build only within a validated split scope; root 0 of confirm_v2 is retired."""
    roots = tuple(root_indices)
    with generation_scope(split, roots, confirmation_registration):
        return _build_root_suite_impl(
            split, roots, include_unseen=include_unseen,
            allow_exposed_gym01_confirm=allow_exposed_gym01_confirm,
        )


def _build_root_suite_impl(
    split: str,
    root_indices: Sequence[int],
    *,
    include_unseen: bool = False,
    allow_exposed_gym01_confirm: bool = False,
) -> List[CNFInstance]:
    """Generate an independent suite of CNF instances across all 5 families.

    Every root_index produces a completely independent set of instances across
    random_3sat, planted_3sat, circuit_equiv, exact_cover, and graph_coloring.
    Duplicate canonical hashes across roots are verified to be absent.

    Custody: GYM-01 confirm_root_000..015 are reclassified as exposed frozen-policy
    diagnostics (`exposed_gym01_diagnostic`) and cannot be reused for fresh confirmation.
    """
    if split not in SPLIT_SEED_BASES:
        raise ValueError(f"Unknown split {split!r}; expected one of {tuple(SPLIT_SEED_BASES)}")
    if split == "confirm" and not allow_exposed_gym01_confirm:
        exposed_hit = [int(r) for r in root_indices if 0 <= int(r) <= 15]
        if exposed_hit:
            raise ValueError(
                f"Custody violation: GYM-01 confirm_root indices {exposed_hit} are reclassified as "
                f"'exposed_gym01_diagnostic' (frozen-policy diagnostics). Use split='confirm_v2' "
                f"for fresh prospective confirmation or split='exposed_gym01_diagnostic' for diagnostics."
            )
    base = SPLIT_SEED_BASES[split]
    instances: List[CNFInstance] = []
    seen_hashes = set()

    for r_idx in root_indices:
        if r_idx < 0:
            raise ValueError("root_index must be non-negative")
        root_id = f"{split}_root_{r_idx:03d}"
        r_base = base + r_idx * 10_000

        # 1. random_3sat: all 9 14C strata (+ unseen n=168 when include_unseen=True)
        strata_r3 = RANDOM_3SAT_STRATA if include_unseen else RANDOM_3SAT_STRATA[:9]
        for j, (n, d) in enumerate(strata_r3):
            seed = r_base + 100 + j * 10
            assert_seed_custody(seed, root_id)
            nv, cl = generate_random_3sat(seed, n, d)
            h = canonical_formula_hash(nv, cl)
            if h not in seen_hashes:
                seen_hashes.add(h)
                instances.append(
                    CNFInstance(
                        instance_id=f"{root_id}_r3sat_s{j}",
                        split=split,
                        root_id=root_id,
                        root_index=r_idx,
                        family="random_3sat",
                        stratum=f"n{n}_d{d}",
                        seed=seed,
                        n=nv,
                        clauses=tuple(cl),
                        formula_sha256=h,
                        is_unseen_structure=(n == 168),
                    )
                )

        # 2. planted_3sat: paired planted & unconditioned controls at n in {64, 112} (+ unseen 152)
        p_sizes = [(64, 4.25), (112, 4.35)] + ([(152, 4.35)] if include_unseen else [])
        for j, (n, d) in enumerate(p_sizes):
            for idx_p, plant in enumerate((True, False)):
                seed = r_base + 1000 + j * 20 + idx_p
                assert_seed_custody(seed, root_id)
                nv, cl = generate_planted_3sat(seed, n, d, plant=plant)
                h = canonical_formula_hash(nv, cl)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    instances.append(
                        CNFInstance(
                            instance_id=f"{root_id}_p3sat_s{j}_v{idx_p}",
                            split=split,
                            root_id=root_id,
                            root_index=r_idx,
                            family="planted_3sat",
                            stratum=f"n{n}_d{d}",
                            seed=seed,
                            n=nv,
                            clauses=tuple(cl),
                            formula_sha256=h,
                            is_unseen_structure=(n == 152),
                        )
                    )

        # 3. circuit_equiv: miter equiv (UNSAT) & fault (SAT), unseen deeper circuit in confirm
        c_specs = [(8, 12), (10, 18)] + ([(12, 24)] if include_unseen else [])
        for j, (n_in, n_g) in enumerate(c_specs):
            for idx_f, fault in enumerate((False, True)):
                seed = r_base + 2000 + j * 20 + idx_f
                assert_seed_custody(seed, root_id)
                nv, cl = generate_circuit_equiv(seed, n_in, n_g, inject_fault=fault)
                h = canonical_formula_hash(nv, cl)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    instances.append(
                        CNFInstance(
                            instance_id=f"{root_id}_circ_s{j}_v{idx_f}",
                            split=split,
                            root_id=root_id,
                            root_index=r_idx,
                            family="circuit_equiv",
                            stratum=f"in{n_in}_g{n_g}",
                            seed=seed,
                            n=nv,
                            clauses=tuple(cl),
                            formula_sha256=h,
                            is_unseen_structure=(n_g == 24),
                        )
                    )

        # 4. exact_cover: feasible (SAT) & parity-obstructed (UNSAT), unseen larger universe
        ec_specs = [(14, 30), (18, 40)] + ([(22, 50)] if include_unseen else [])
        for j, (u_sz, n_sub) in enumerate(ec_specs):
            for idx_f, feas in enumerate((True, False)):
                seed = r_base + 3000 + j * 20 + idx_f
                assert_seed_custody(seed, root_id)
                nv, cl = generate_exact_cover(seed, u_sz, n_sub, feasible=feas)
                h = canonical_formula_hash(nv, cl)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    instances.append(
                        CNFInstance(
                            instance_id=f"{root_id}_ecov_s{j}_v{idx_f}",
                            split=split,
                            root_id=root_id,
                            root_index=r_idx,
                            family="exact_cover",
                            stratum=f"u{u_sz}_s{n_sub}",
                            seed=seed,
                            n=nv,
                            clauses=tuple(cl),
                            formula_sha256=h,
                            is_unseen_structure=(u_sz == 22),
                        )
                    )

        # 5. graph_coloring: 3-coloring and 4-coloring (+ unseen larger graph)
        gc_specs = [(18, 3), (22, 4)] + ([(28, 4)] if include_unseen else [])
        for j, (v_cnt, k_col) in enumerate(gc_specs):
            for idx_c, col in enumerate((True, False)):
                seed = r_base + 4000 + j * 20 + idx_c
                assert_seed_custody(seed, root_id)
                nv, cl = generate_graph_coloring(seed, v_cnt, k_col, colorable=col)
                h = canonical_formula_hash(nv, cl)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    instances.append(
                        CNFInstance(
                            instance_id=f"{root_id}_gcol_s{j}_v{idx_c}",
                            split=split,
                            root_id=root_id,
                            root_index=r_idx,
                            family="graph_coloring",
                            stratum=f"v{v_cnt}_k{k_col}",
                            seed=seed,
                            n=nv,
                            clauses=tuple(cl),
                            formula_sha256=h,
                            is_unseen_structure=(v_cnt == 28),
                        )
                    )

    return instances


# ---------------- Public-Only Structural Feature Extractor ----------------

PUBLIC_STATIC_FEATURE_NAMES: Tuple[str, ...] = (
    "log_n",
    "log_m",
    "density",
    "frac_unit",
    "frac_binary",
    "frac_ternary",
    "frac_wide",
    "mean_width",
    "frac_horn",
    "frac_all_pos",
    "frac_all_neg",
    "pos_lit_frac",
    "mean_var_deg",
    "std_var_deg",
    "max_var_deg_norm",
    "mean_polarity_imbalance",
)


def extract_public_formula_features(n: int, clauses: Sequence[Sequence[int]]) -> np.ndarray:
    """Fast public-only structural features computed strictly from (n, clauses).
    Zero access to family labels, planted assignments, or oracle verdicts.
    """
    m = len(clauses)
    if m == 0 or n <= 0:
        return np.zeros(len(PUBLIC_STATIC_FEATURE_NAMES), dtype=np.float64)

    unit = 0
    binary = 0
    ternary = 0
    wide = 0
    total_lits = 0
    horn = 0
    all_pos = 0
    all_neg = 0
    pos_lits = 0
    pos_deg = np.zeros(n, dtype=np.int32)
    neg_deg = np.zeros(n, dtype=np.int32)

    for cl in clauses:
        w = len(cl)
        total_lits += w
        if w == 1:
            unit += 1
        elif w == 2:
            binary += 1
        elif w == 3:
            ternary += 1
        else:
            wide += 1
        pc = 0
        for lit in cl:
            if lit > 0:
                pc += 1
                pos_deg[lit - 1] += 1
            else:
                neg_deg[-lit - 1] += 1
        pos_lits += pc
        if pc <= 1:
            horn += 1
        if pc == w:
            all_pos += 1
        if pc == 0:
            all_neg += 1

    deg = pos_deg + neg_deg
    inv_m = 1.0 / m
    mean_deg = float(np.mean(deg))
    std_deg = float(np.std(deg))
    max_deg = float(np.max(deg))
    imbalance = float(np.mean(np.abs(pos_deg - neg_deg) / np.maximum(deg, 1)))

    return np.array(
        [
            math.log1p(n),
            math.log1p(m),
            m / float(n),
            unit * inv_m,
            binary * inv_m,
            ternary * inv_m,
            wide * inv_m,
            total_lits * inv_m,
            horn * inv_m,
            all_pos * inv_m,
            all_neg * inv_m,
            pos_lits / max(1.0, float(total_lits)),
            mean_deg,
            std_deg,
            max_deg / max(1.0, mean_deg),
            imbalance,
        ],
        dtype=np.float64,
    )
