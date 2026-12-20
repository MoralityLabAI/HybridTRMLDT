"""Four-signal correctability curation (Signals 1-3) and Lean 4.19.0 certificate emission."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import torch
from torch.nn import functional as F

from research_gym.loop_gym import horn, model
from . import curate, probe
from .retention import LateOnlyRuleLoop, forward_with_delta


RESCUE_MARGIN_MIN_Q = 14     # 0.0014 logit units -> proves RescueContrast under ±1 rounding
RESCUE_GAIN_MIN_Q = 500      # 0.0500 logit units directional advantage when search ties
LATE_DOM_MIN_Q = 9           # proves LateContrast under ±1 rounding on all 6 readings
COMPETITIVE_MARGIN_Q = 10_000  # 1.0000 logit units: rival competes closely with proved action


def _quant(x: float) -> int:
    return int(round(float(x) * probe.SCALE))


def late_dominates(early: tuple[int, int, int], late: tuple[int, int, int]) -> bool:
    bE, pE, sE = early
    bL, pL, sL = late
    return abs(pE - bE) + abs(sL - bL) + LATE_DOM_MIN_Q <= abs(pL - bL) + abs(sE - bE)


def visit_triples(obs: probe.Observation) -> tuple[torch.Tensor, torch.Tensor]:
    """Return quantized (early_triples, late_triples), each [B, 3, 2, 3] = (base, mode, control)."""
    initial = obs.logits.unsqueeze(-1).expand(-1, -1, 2)
    early_vals = [initial, *(initial + obs.changes[k][:, :, 0] for k in ("mode", "control"))]
    late_vals = [initial, *(initial + obs.changes[k][:, :, 1] for k in ("mode", "control"))]
    early = torch.stack(early_vals, -1).double().mul(probe.SCALE).round().long()
    late = torch.stack(late_vals, -1).double().mul(probe.SCALE).round().long()
    return early, late


@dataclass(frozen=True)
class CorrectablePair:
    path: tuple[int, ...]
    bad: int
    world: tuple[int, ...]
    head: int
    visit: int                           # 3 (early) or 6 (late)
    readings: tuple[int, int, int]       # active (base, mode, control) at (head, visit)
    early_readings: tuple[int, int, int]
    late_readings: tuple[int, int, int]
    late_dominates: bool
    competitive: bool
    base_solved: bool
    base_expansions: int
    base_margin_q: int
    cf_solved: bool
    cf_expansions: int
    cf_gain_q: int
    sham_solved: bool
    sham_expansions: int
    sham_gain_q: int
    search_rescued: bool
    rescue_passed: bool


def counterfactual_rescue(
    net: torch.nn.Module,
    graph: horn.Graph,
    good: int,
    bad: int,
    *,
    depth: int,
    seed: int,
    late_only: bool = False,
    precomputed_base: tuple[torch.Tensor, bool, int] | None = None,
    skip_if_not_competitive: bool = False,
) -> dict[str, Any]:
    """Evaluate Signal 3 (competitive mistake + temporary bounded edit rescue vs norm-matched sham).

    Leaves `net` strictly unchanged: computes a 1-step projected gradient temporary edit
    along the local SVD basis of `out.weight` at norm `RADIUS * ||W||_F`, and compares
    standalone K=6 bounded search and (good - bad) margin against a norm-matched random sham
    in the same subspace.
    """
    is_late_net = isinstance(net, LateOnlyRuleLoop)
    base_net = net.base if is_late_net else net
    existing_delta = net.delta.detach() if is_late_net else torch.zeros_like(base_net.out.weight)
    use_late = late_only or is_late_net

    n = len(graph.rules)
    cap = 2 * depth + 1
    all_rules = frozenset(range(n))
    no_bad_rules = frozenset(i for i in range(n) if i != bad)

    x = None
    if precomputed_base is not None:
        base_z, base_solved, base_exp = precomputed_base
        base_costs = (-F.logsigmoid(base_z)).tolist()
    else:
        x = model.encode([graph])
        with torch.no_grad():
            base_z = net(x, probe.K)[-1][0, :n]
            base_costs = (-F.logsigmoid(base_z)).tolist()
        base_path, base_exp = horn.search(graph, base_costs, all_rules, cap)
        base_solved = bool(base_path)

    nb_path, nb_exp = horn.search(graph, base_costs, no_bad_rules, cap)
    bad_hurts = (int(bool(nb_path)), -nb_exp) > (int(base_solved), -base_exp)
    base_margin = float(base_z[good] - base_z[bad])
    base_margin_q = _quant(base_margin)
    competitive = (not base_solved) or bad_hurts or (base_margin_q <= COMPETITIVE_MARGIN_Q)

    if skip_if_not_competitive and not competitive:
        return {
            "competitive": False,
            "bad_hurts": bad_hurts,
            "base_solved": base_solved,
            "base_expansions": base_exp,
            "base_margin_q": base_margin_q,
            "cf_solved": base_solved,
            "cf_expansions": base_exp,
            "cf_gain_q": 0,
            "sham_solved": base_solved,
            "sham_expansions": base_exp,
            "sham_gain_q": 0,
            "search_rescued": False,
            "rescue_passed": False,
            "cf_norm": 0.0,
            "sham_norm": 0.0,
        }

    if x is None:
        x = model.encode([graph])

    # Construct temporary bounded edit along basis(base_net) without mutating net
    w_eff = base_net.out.weight.detach()
    w_norm = float(w_eff.norm())
    v = probe.basis(base_net)  # [4, width]
    a = torch.zeros(w_eff.shape[0], 4, dtype=w_eff.dtype, requires_grad=True)
    total_delta = existing_delta + a @ v
    logits_grad = forward_with_delta(base_net, x, probe.K, total_delta, late_only=use_late)[-1][0]
    loss = F.softplus(1.0 + logits_grad[bad] - logits_grad[good])
    loss.backward()
    grad_a = a.grad.detach()
    delta_cf = -(grad_a @ v)
    cf_norm = float(delta_cf.norm())
    target_norm = probe.RADIUS * w_norm
    if cf_norm > 1e-12:
        delta_cf = delta_cf * (target_norm / cf_norm)
    else:
        delta_cf = torch.zeros_like(w_eff)

    # Norm-matched random edit sham in the same rank-4 basis subspace
    gen = torch.Generator().manual_seed(seed)
    a_rand = torch.randn(w_eff.shape[0], 4, generator=gen, dtype=w_eff.dtype)
    delta_sham = a_rand @ v
    sham_raw = float(delta_sham.norm())
    if sham_raw > 1e-12 and float(delta_cf.norm()) > 0.0:
        delta_sham = delta_sham * (float(delta_cf.norm()) / sham_raw)
    else:
        delta_sham = torch.zeros_like(w_eff)

    with torch.no_grad():
        cf_z = forward_with_delta(base_net, x, probe.K, existing_delta + delta_cf, late_only=use_late)[-1][0, :n]
        sh_z = forward_with_delta(base_net, x, probe.K, existing_delta + delta_sham, late_only=use_late)[-1][0, :n]

    cf_path, cf_exp = horn.search(graph, (-F.logsigmoid(cf_z)).tolist(), all_rules, cap)
    sh_path, sh_exp = horn.search(graph, (-F.logsigmoid(sh_z)).tolist(), all_rules, cap)
    cf_solved = bool(cf_path)
    sh_solved = bool(sh_path)

    base_rank = (int(base_solved), -base_exp)
    cf_rank = (int(cf_solved), -cf_exp)
    sh_rank = (int(sh_solved), -sh_exp)
    search_rescued = (cf_rank > base_rank) and (cf_rank > sh_rank)

    cf_gain = float(cf_z[good] - cf_z[bad]) - base_margin
    sh_gain = float(sh_z[good] - sh_z[bad]) - base_margin
    cf_gain_q = _quant(cf_gain)
    sh_gain_q = _quant(sh_gain)

    margin_beats_sham = cf_gain_q >= sh_gain_q + RESCUE_MARGIN_MIN_Q
    non_degrading = (cf_rank >= base_rank) and (cf_rank >= sh_rank)
    strong_margin_flip = (cf_gain_q >= sh_gain_q + RESCUE_GAIN_MIN_Q) and (cf_gain_q > 0) and non_degrading
    rescue_passed = margin_beats_sham and (search_rescued or strong_margin_flip)

    return {
        "competitive": competitive,
        "bad_hurts": bad_hurts,
        "base_solved": base_solved,
        "base_expansions": base_exp,
        "base_margin_q": base_margin_q,
        "cf_solved": cf_solved,
        "cf_expansions": cf_exp,
        "cf_gain_q": cf_gain_q,
        "sham_solved": sh_solved,
        "sham_expansions": sh_exp,
        "sham_gain_q": sh_gain_q,
        "search_rescued": search_rescued,
        "rescue_passed": rescue_passed,
        "cf_norm": float(delta_cf.norm()),
        "sham_norm": float(delta_sham.norm()),
    }


def attempt_correctable(
    net: torch.nn.Module,
    graph: horn.Graph,
    cgrt_costs: list[float],
    bad: int,
    early_triples: list[list[int]],
    late_triples: list[list[int]],
    *,
    cap: int,
    depth: int,
    seed: int,
    late_only: bool = False,
    precomputed_base: tuple[torch.Tensor, bool, int] | None = None,
    run_counterfactual: bool = True,
) -> tuple[CorrectablePair | None, dict[str, Any]]:
    """Run Signals 1, 2, and 3 on a single candidate rival `bad`."""
    active, ticks = curate.cut(graph, bad)
    stats: dict[str, Any] = dict(checks=ticks, removed=len(graph.rules) - len(active), expansions=0)
    if bad in active:
        return None, dict(stats, status="unrefuted")
    path, used = horn.search(graph, cgrt_costs, active, cap)
    stats["expansions"] = used
    if not path:
        return None, dict(stats, status="no_proof")

    # Signal 2: check early and late head-specific contrasts
    best_early_h = max(range(2), key=lambda h: curate.gap(early_triples[h]))
    best_late_h = max(range(2), key=lambda h: curate.gap(late_triples[h]))
    early_gap = curate.gap(early_triples[best_early_h])
    late_gap = curate.gap(late_triples[best_late_h])

    # Prefer a head where late contrast exceeds both control (>=14) and early contrast
    late_dom_heads = [
        h for h in range(2)
        if curate.gap(late_triples[h]) >= 14 and late_dominates(tuple(early_triples[h]), tuple(late_triples[h]))
    ]
    if late_dom_heads:
        head = max(late_dom_heads, key=lambda h: curate.gap(late_triples[h]))
        visit = probe.K
        readings = tuple(late_triples[head])
        is_late_dom = True
        sig2_ok = True
    elif early_gap >= 14:
        head = best_early_h
        visit = probe.EARLY
        readings = tuple(early_triples[head])
        is_late_dom = late_dominates(tuple(early_triples[head]), tuple(late_triples[head]))
        sig2_ok = True
    elif late_gap >= 14:
        head = best_late_h
        visit = probe.K
        readings = tuple(late_triples[head])
        is_late_dom = late_dominates(tuple(early_triples[head]), tuple(late_triples[head]))
        sig2_ok = True
    else:
        head = best_early_h
        visit = probe.EARLY
        readings = tuple(early_triples[head])
        is_late_dom = False
        sig2_ok = False

    early_r = tuple(early_triples[head])
    late_r = tuple(late_triples[head])

    # Signal 3: only run expensive counterfactual edit when requested and Signal 2 passes
    if run_counterfactual and sig2_ok:
        cf = counterfactual_rescue(
            net, graph, path[0], bad, depth=depth, seed=seed, late_only=late_only,
            precomputed_base=precomputed_base, skip_if_not_competitive=True,
        )
    else:
        cf = {
            "competitive": False, "bad_hurts": False, "base_solved": False, "base_expansions": 0,
            "base_margin_q": 0, "cf_solved": False, "cf_expansions": 0, "cf_gain_q": 0,
            "sham_solved": False, "sham_expansions": 0, "sham_gain_q": 0,
            "search_rescued": False, "rescue_passed": False,
        }
    world = tuple(sorted({graph.rules[i].head for i in active}))
    pair = CorrectablePair(
        path=path,
        bad=bad,
        world=world,
        head=head,
        visit=visit,
        readings=readings,
        early_readings=early_r,
        late_readings=late_r,
        late_dominates=is_late_dom,
        competitive=cf["competitive"],
        base_solved=cf["base_solved"],
        base_expansions=cf["base_expansions"],
        base_margin_q=cf["base_margin_q"],
        cf_solved=cf["cf_solved"],
        cf_expansions=cf["cf_expansions"],
        cf_gain_q=cf["cf_gain_q"],
        sham_solved=cf["sham_solved"],
        sham_expansions=cf["sham_expansions"],
        sham_gain_q=cf["sham_gain_q"],
        search_rescued=cf["search_rescued"],
        rescue_passed=cf["rescue_passed"],
    )

    early_contrast = early_gap >= 14
    if sig2_ok and pair.competitive and pair.rescue_passed:
        status = "correctable"
    elif early_contrast:
        status = "contrast_only"
    elif sig2_ok:
        status = "late_contrast_only"
    else:
        status = "weak"

    return pair, dict(
        stats,
        status=status,
        early_contrast=early_contrast,
        sig2_ok=sig2_ok,
        late_dominates=is_late_dom,
        competitive=cf["competitive"],
        rescue_passed=cf["rescue_passed"],
        search_rescued=cf["search_rescued"],
        base_solved=cf["base_solved"],
        base_margin_q=cf["base_margin_q"],
        cf_gain_q=cf["cf_gain_q"],
        sham_gain_q=cf["sham_gain_q"],
    )


def priority_key(pair: CorrectablePair) -> tuple[int, int, int, int, int]:
    """Rank eligible correctable pairs: strict search rescues first, then root flips, then largest rescue excess."""
    return (
        int(pair.search_rescued),
        int(not pair.base_solved),
        int(pair.base_margin_q <= 0),
        int(pair.late_dominates),
        pair.cf_gain_q - pair.sham_gain_q,
    )


# ---------------------------------------------------------------------------
# Lean 4.19.0 certificate emission for Loop Gym 03
# ---------------------------------------------------------------------------

def _lean_int(v: int) -> str:
    return f"({v})"


def statement_03(
    graph: horn.Graph,
    pair: Any,
    index: int,
    *,
    require_contrast: bool,
    require_late: bool = False,
    require_rescue: bool = False,
) -> tuple[str, dict[str, int]]:
    """Emit trusted Lean 4.19.0 statements for a single certified training pair."""
    if pair.path[0] == pair.bad or graph.rules[pair.bad].head != graph.goal:
        raise ValueError("positive and rejected actions must be distinct goal rules")
    counts = {"proof": 1, "reject": 1, "probe": 0, "late": 0, "rescue": 0}
    proof = horn.lean_theorem(graph, tuple(pair.path), index)
    rules = [(r.head, list(r.premises)) for r in graph.rules]
    proof += (
        f"\ndef rs{index} : Rules := {rules}\n"
        f"theorem dead_{index} : ¬ (∀ p ∈ (rs{index}[{pair.bad}]!).2, Derives rs{index} p) :=\n"
        f"  reject (w := {list(pair.world)}) (r := rs{index}[{pair.bad}]!) (by decide) (by decide)\n"
    )
    if require_contrast:
        b, p, s = pair.readings
        proof += f"theorem probe_{index} : Robust {_lean_int(b)} {_lean_int(p)} {_lean_int(s)} := robust (by decide)\n"
        counts["probe"] = 1
    if require_late and getattr(pair, "late_dominates", False):
        bE, pE, sE = pair.early_readings
        bL, pL, sL = pair.late_readings
        proof += (
            f"theorem late_{index} : LateContrast "
            f"{_lean_int(bE)} {_lean_int(pE)} {_lean_int(sE)} "
            f"{_lean_int(bL)} {_lean_int(pL)} {_lean_int(sL)} := late_contrast (by decide)\n"
        )
        counts["late"] = 1
    if require_rescue:
        proof += (
            f"theorem rescue_{index} : RescueContrast "
            f"{_lean_int(pair.cf_gain_q)} {_lean_int(pair.sham_gain_q)} := rescue_robust (by decide)\n"
        )
        counts["rescue"] = 1
    return proof, counts


def certificate_source_03(
    batches: list[tuple[list[tuple[horn.Graph, Any]], bool, bool, bool]],
    retention_receipts: list[tuple[str, float]] | None = None,
) -> tuple[str, dict[str, int]]:
    """Build complete Lean 4.19.0 source for one training round across all arms."""
    prelude = Path(__file__).with_name("Certificates03.lean").read_text(encoding="utf-8")
    source = prelude + "\nopen Infusion03\nset_option linter.unusedVariables false\n"
    seen: set[Any] = set()
    totals = {"proof": 0, "reject": 0, "probe": 0, "late": 0, "rescue": 0, "retention": 0}
    for batch, req_contrast, req_late, req_rescue in batches:
        if not batch:
            raise ValueError("empty curriculum")
        for graph, pair in batch:
            key = (graph, pair, req_contrast, req_late, req_rescue)
            if key not in seen:
                idx = len(seen)
                stmt, c = statement_03(
                    graph,
                    pair,
                    idx,
                    require_contrast=req_contrast,
                    require_late=req_late,
                    require_rescue=req_rescue,
                )
                source += stmt
                seen.add(key)
                for k, v in c.items():
                    totals[k] += v
    if retention_receipts:
        for idx, (_tag, leak_val) in enumerate(retention_receipts):
            scaled = int(math.ceil(max(0.0, float(leak_val)) * 1e12))
            source += f"theorem retention_{idx} : RetentionBound {scaled} 1 := retention_ok (by decide)\n"
            totals["retention"] += 1
    totals["total_theorems"] = sum(totals.values())
    return source, totals


def certify_03(
    batches: list[tuple[list[tuple[horn.Graph, Any]], bool, bool, bool]],
    lean: str,
    retention_receipts: list[tuple[str, float]] | None = None,
) -> tuple[str, dict[str, int]]:
    """Compile the complete Loop Gym 03 round in Lean 4.19.0 before committing any update."""
    source, counts = certificate_source_03(batches, retention_receipts=retention_receipts)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "Batch03.lean"
        path.write_bytes(source.encode("utf-8"))
        subprocess.run([lean, "-j1", str(path)], check=True)
    return hashlib.sha256(source.encode("utf-8")).hexdigest(), counts
