"""Loop Gym 03: four-signal correctability curation + BPD null-space & late_only retention experiment."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from research_gym.loop_gym import horn, model, study
from . import correctable, curate, loop, probe, retention, skill

ARMS_03 = (
    "frozen",
    "scores",
    "visit",
    "correctable_tied",
    "correctable_sham",
    "correctable_bpd",
    "correctable_late_bpd",
)

TRAINED_ARMS_03 = tuple(a for a in ARMS_03 if a != "frozen")

ARM_LABELS = {
    "frozen": "Frozen RLT",
    "scores": "Score-only prioritization (tied)",
    "visit": "Visit-sensitivity prioritization (tied)",
    "correctable_tied": "Correctability (tied write)",
    "correctable_sham": "Correctability + Matched Random-Edit Sham",
    "correctable_bpd": "Correctability + BPD Null-Space Retention",
    "correctable_late_bpd": "Correctability + Visit-Decoupled late_only + BPD Null-Space",
}


@dataclass(frozen=True)
class Settings03:
    namespace: str = "loop-gym-03"
    seeds: tuple[int, ...] = (17, 29, 43, 71)
    train: int = 768
    steps: int = 128
    calibration: int = 64
    retention_short: int = 64
    retention_deep: int = 64
    proposals: int = 128
    pairs: int = 12
    evaluation: int = 256
    keep_energy_frac: float = 0.98
    min_null_dim: int = 8
    infuse_steps: int = 12
    infuse_lr: float = 0.01

    def __post_init__(self):
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("need distinct training seeds")
        if min(
            self.train, self.steps, self.calibration, self.retention_short,
            self.retention_deep, self.proposals, self.pairs, self.evaluation,
        ) < 1 or self.pairs > self.proposals:
            raise ValueError("invalid study sizes")


def prior_study_signatures() -> tuple[set[str], set[str]]:
    """Collect exact graph signatures from Loop Gym 02 (infusion01) and infusion-gate01."""
    lg02_data = loop.dataset(loop.Settings())
    lg02_sigs = {horn.signature(g) for rows in lg02_data.values() for _, g in rows}
    gate01_sigs: set[str] = set()
    for depth in (4, 7):
        for i in range(loop.Settings.evaluation):
            g = horn.generate(f"infusion-gate01/d{depth}/{i}", depth)
            gate01_sigs.add(horn.signature(g))
    return lg02_sigs, gate01_sigs


def dataset03(cfg: Settings03, *, check_prior_disjoint: bool = True) -> tuple[dict[str, list[tuple[str, horn.Graph]]], dict[str, int]]:
    """Generate strictly disjoint fresh splits with 0 signature overlap against loop_gym_02 & infusion-gate01."""
    if check_prior_disjoint:
        lg02_sigs, gate01_sigs = prior_study_signatures()
    else:
        lg02_sigs, gate01_sigs = set(), set()
    forbidden = lg02_sigs | gate01_sigs
    seen = set(forbidden)

    def group(name: str, n: int, depths: tuple[int, ...]) -> list[tuple[str, horn.Graph]]:
        rows: list[tuple[str, horn.Graph]] = []
        for i in range(n):
            depth = depths[i % len(depths)]
            for retry in range(2000):
                root = f"{cfg.namespace}/{name}/{i}/{retry}"
                g = horn.generate(root, depth)
                sig = horn.signature(g)
                if sig not in seen:
                    seen.add(sig)
                    rows.append((root, g))
                    break
            else:
                raise RuntimeError(f"could not separate graph signatures for {name}/{i}")
        return rows

    data = dict(
        train=group("train", cfg.train, (3, 4, 5)),
        calibration=group("calibration", cfg.calibration, (loop.DEPTH,)),
        retention_short=group("retention_short", cfg.retention_short, (4,)),
        retention_deep=group("retention_deep", cfg.retention_deep, (7,)),
        round1=group("round1", cfg.proposals, (loop.DEPTH,)),
        round2=group("round2", cfg.proposals, (loop.DEPTH,)),
        short=group("short", cfg.evaluation, (4,)),
        deep=group("deep", cfg.evaluation, (7,)),
    )

    own_sigs = [horn.signature(g) for rows in data.values() for _, g in rows]
    own_set = set(own_sigs)
    if len(own_set) != len(own_sigs):
        raise RuntimeError("duplicate graph signature within loop_gym_03 splits")
    overlap_lg02 = len(own_set & lg02_sigs)
    overlap_gate01 = len(own_set & gate01_sigs)
    if overlap_lg02 != 0 or overlap_gate01 != 0:
        raise RuntimeError(f"signature overlap detected: lg02={overlap_lg02}, gate01={overlap_gate01}")
    receipt = {
        "total_graphs": len(own_sigs),
        "unique_signatures": len(own_set),
        "loop_gym_02_signatures": len(lg02_sigs),
        "infusion_gate01_signatures": len(gate01_sigs),
        "overlap_with_loop_gym_02": overlap_lg02,
        "overlap_with_infusion_gate01": overlap_gate01,
    }
    return data, receipt


@dataclass
class Proposals03:
    costs: torch.Tensor
    diagnostics: probe.Observation
    standalone_failed: torch.Tensor  # [B], float32 in {0.0, 1.0}
    standalone_logits: torch.Tensor  # [B, max_rules]
    standalone_expansions: list[int]

    def features(self, kind: str) -> torch.Tensor:
        z = self.diagnostics.logits  # [B, 3]
        pieces = [z, z.abs(), self.costs[:, -3:]]
        if kind in ("visit", "correctable"):
            for name in ("mode", "control"):
                delta = self.diagnostics.changes[name]
                pieces.extend(torch.asinh(delta.flatten(-2) * 100).unbind(-1))
        if kind == "correctable":
            gap_to_best = z - z.max(dim=-1, keepdim=True).values
            failed = self.standalone_failed.unsqueeze(-1).expand_as(z)
            c_mode = self.diagnostics.changes["mode"].abs()
            c_ctrl = self.diagnostics.changes["control"].abs()
            early_ex = (c_mode[:, :, 0] - c_ctrl[:, :, 0]).amax(dim=-1)
            late_ex = (c_mode[:, :, 1] - c_ctrl[:, :, 1]).amax(dim=-1)
            late_minus_early = torch.asinh((late_ex - early_ex) * 100)
            pieces.extend([gap_to_best, failed, late_minus_early])
        return torch.stack(pieces, -1).double()


@torch.no_grad()
def propose03(net: torch.nn.Module, rows: list[tuple[str, horn.Graph]], seed: int) -> Proposals03:
    graphs = [g for _, g in rows]
    x = model.encode(graphs)
    cgrt_costs = model.score(net, x, study.contexts(probe.K, True))
    obs = probe.observe(net, x, seed)
    # Single batched standalone K=6 forward for self-observable failure flags & counterfactual reuse
    full_logits = net(x, probe.K)[-1]  # [B, max_rules]
    standalone_costs = (-F.logsigmoid(full_logits)).tolist()
    failed = []
    exps = []
    cap = 2 * loop.DEPTH + 1
    for (_, g), cost_row in zip(rows, standalone_costs):
        n = len(g.rules)
        path, used = horn.search(g, cost_row[:n], frozenset(range(n)), cap)
        failed.append(0.0 if path else 1.0)
        exps.append(used)
    return Proposals03(cgrt_costs, obs, torch.tensor(failed, dtype=torch.float32), full_logits, exps)


def check03(
    net: torch.nn.Module,
    rows: list[tuple[str, horn.Graph]],
    proposals: Proposals03,
    chosen: list[int],
    *,
    seed: int,
    round_tag: int,
    late_only: bool = False,
    run_counterfactual: bool = True,
) -> list[tuple[correctable.CorrectablePair | None, dict[str, Any]]]:
    records = []
    early_t, late_t = correctable.visit_triples(proposals.diagnostics)
    early_list = early_t.tolist()
    late_list = late_t.tolist()
    for i, (root, graph) in enumerate(rows):
        j = chosen[i]
        n = len(graph.rules)
        bad = n - 3 + j
        cf_seed = seed * 1_000_000 + round_tag * 100_000 + i * 10 + j
        pre = (
            proposals.standalone_logits[i, :n],
            proposals.standalone_failed[i].item() == 0.0,
            proposals.standalone_expansions[i],
        )
        pair, stats = correctable.attempt_correctable(
            net,
            graph,
            proposals.costs[i].tolist()[:n],
            bad,
            early_list[i][j],
            late_list[i][j],
            cap=3 * loop.DEPTH,
            depth=loop.DEPTH,
            seed=cf_seed,
            late_only=late_only,
            precomputed_base=pre,
            run_counterfactual=run_counterfactual,
        )
        records.append((
            pair,
            dict(
                root=root,
                bad=bad,
                early_observations=early_list[i][j],
                late_observations=late_list[i][j],
                **stats,
            ),
        ))
    return records


def calibrate03(
    base: model.RuleLoop,
    rows: list[tuple[str, horn.Graph]],
    proposals: Proposals03,
    seed: int,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]], dict[str, int]]:
    """Fit verification priority routers on calibration pool only (zero evaluation labels)."""
    outcomes = [
        check03(base, rows, proposals, [j] * len(rows), seed=seed, round_tag=0, late_only=False)
        for j in range(3)
    ]
    routers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for kind in ("scores", "visit", "correctable"):
        if kind in ("scores", "visit"):
            y = torch.tensor(
                [[bool(log.get("early_contrast")) and pair is not None for pair, log in opt] for opt in outcomes]
            ).T.flatten().double()
        else:
            y = torch.tensor(
                [[log["status"] == "correctable" for _, log in opt] for opt in outcomes]
            ).T.flatten().double()
        x = proposals.features(kind).flatten(0, 1)
        center, scale = x.mean(0), x.std(0).clamp_min(1e-6)
        xn = (x - center) / scale
        beta = torch.linalg.solve(xn.T @ xn + 4.0 * torch.eye(xn.size(1)), xn.T @ (y - y.mean()))
        routers[kind] = (center, scale, beta)
    cal_summary = {
        "calibration_graphs": len(rows),
        "early_contrast_options": sum(
            int(bool(log.get("early_contrast")) and pair is not None)
            for opt in outcomes for pair, log in opt
        ),
        "correctable_options": sum(
            int(log["status"] == "correctable")
            for opt in outcomes for _, log in opt
        ),
    }
    return routers, cal_summary


def choose03(
    kind: str,
    proposals: Proposals03,
    routers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> list[int]:
    center, scale, beta = routers[kind]
    scores = ((proposals.features(kind) - center) / scale) @ beta
    return scores.argmax(1).tolist()


def evaluate03(net: torch.nn.Module, rows: list[tuple[str, horn.Graph]], depth: int) -> list[dict[str, Any]]:
    """Standalone K=6 evaluation with cap = 2*depth + 1 (no LDT, no CGRT, no teacher)."""
    costs = model.score(net, model.encode([g for _, g in rows]), (probe.K,)).tolist()
    result = []
    for (root, graph), cost_row in zip(rows, costs):
        n = len(graph.rules)
        cost = cost_row[:n]
        path, spent = horn.search(graph, cost, frozenset(range(n)), 2 * depth + 1)
        first = min(graph.producers()[graph.goal], key=cost.__getitem__)
        result.append(dict(
            root=root,
            depth=depth,
            path=list(path),
            expansions=spent,
            live=int(math.isfinite(horn.teacher(graph)[first])),
        ))
    return result


def _as_legacy_pair(p: correctable.CorrectablePair) -> curate.Pair:
    """Convert to early-visit contrast pair for Loop Gym 02 baseline arms (scores, visit)."""
    return curate.Pair(
        path=p.path,
        bad=p.bad,
        world=p.world,
        head=p.head,
        readings=p.early_readings,
    )


def _select_early_pair(
    graph: horn.Graph,
    pair: correctable.CorrectablePair,
    early_obs: list[list[int]],
) -> curate.Pair:
    """Select the max-gap early-visit head (identical to loop_gym_02)."""
    h = max(range(2), key=lambda idx: curate.gap(early_obs[idx]))
    return curate.Pair(
        path=pair.path,
        bad=pair.bad,
        world=pair.world,
        head=h,
        readings=tuple(early_obs[h]),
    )


def _check_correctable_pool(
    net: torch.nn.Module,
    rows: list[tuple[str, horn.Graph]],
    proposals: Proposals03,
    routers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    seed: int,
    epoch: int,
    late_only: bool,
    min_needed: int,
) -> tuple[list[tuple[correctable.CorrectablePair | None, dict[str, Any]]], list[int], int]:
    """Run router-prioritized correctability curation.

    Primary pass uses the calibrated router's top-1 rival per graph (matching loop_gym_02's
    1-check-per-graph budget). If fewer than `min_needed` graphs qualify in pass 1, a bounded
    second-choice fallback checks the router's second-ranked rival only on remaining unresolved
    graphs and records exact extra check counts transparently.
    """
    center, scale, beta = routers["correctable"]
    rank_scores = ((proposals.features("correctable") - center) / scale) @ beta
    order = rank_scores.argsort(dim=1, descending=True).tolist()
    top1 = [o[0] for o in order]
    attempts = check03(net, rows, proposals, top1, seed=seed, round_tag=epoch, late_only=late_only)
    eligible = [i for i, (p, log) in enumerate(attempts) if p is not None and log["status"] == "correctable"]
    extra_checks = 0

    if len(eligible) < min_needed:
        early_t, late_t = correctable.visit_triples(proposals.diagnostics)
        early_list = early_t.tolist()
        late_list = late_t.tolist()
        for rank_idx in (1, 2):
            if len(eligible) >= min_needed:
                break
            for i, (root, graph) in enumerate(rows):
                if i in eligible:
                    continue
                j = order[i][rank_idx]
                n = len(graph.rules)
                bad = n - 3 + j
                cf_seed = seed * 1_000_000 + epoch * 100_000 + rank_idx * 10_000 + i * 10 + j
                pre = (
                    proposals.standalone_logits[i, :n],
                    proposals.standalone_failed[i].item() == 0.0,
                    proposals.standalone_expansions[i],
                )
                pair, stats = correctable.attempt_correctable(
                    net,
                    graph,
                    proposals.costs[i].tolist()[:n],
                    bad,
                    early_list[i][j],
                    late_list[i][j],
                    cap=3 * loop.DEPTH,
                    depth=loop.DEPTH,
                    seed=cf_seed,
                    late_only=late_only,
                    precomputed_base=pre,
                    run_counterfactual=True,
                )
                extra_checks += stats["checks"]
                if pair is not None and stats["status"] == "correctable":
                    attempts[i] = (
                        pair,
                        dict(
                            root=root,
                            bad=bad,
                            early_observations=early_list[i][j],
                            late_observations=late_list[i][j],
                            fallback_rank=rank_idx,
                            **stats,
                        ),
                    )
                    eligible.append(i)
                    if len(eligible) >= min_needed:
                        break

    # Prioritize genuine search rescues & competitive flips first
    eligible.sort(key=lambda i: correctable.priority_key(attempts[i][0]), reverse=True)
    return attempts, eligible, extra_checks


def run_seed03(
    cfg: Settings03,
    seed: int,
    lean: str | None,
    out: Path,
    data: dict[str, list[tuple[str, horn.Graph]]] | None = None,
) -> dict[str, Any]:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if data is None:
        data, _ = dataset03(cfg, check_prior_disjoint=False)

    train_graphs = [g for _, g in data["train"]]
    fit_cfg = study.Config(width=loop.WIDTH, steps=cfg.steps, loops=probe.K)
    base, losses = study.fit(fit_cfg, seed, (False, "rlt"), model.encode(train_graphs), model.labels(train_graphs))
    base.requires_grad_(False)
    base_id = probe.weights_id(base)

    # Disjoint retention pool: keep ONLY depth-4 and depth-7 retention roots already solved by frozen base
    ret_d4_eval = evaluate03(base, data["retention_short"], 4)
    ret_d7_eval = evaluate03(base, data["retention_deep"], 7)
    solved_ret_d4 = [g for (_, g), e in zip(data["retention_short"], ret_d4_eval) if e["path"]]
    solved_ret_d7 = [g for (_, g), e in zip(data["retention_deep"], ret_d7_eval) if e["path"]]
    solved_ret_graphs = solved_ret_d4 + solved_ret_d7

    X_keep_all = retention.collect_keep_activations(base, solved_ret_graphs, late_only=False)
    X_keep_late = retention.collect_keep_activations(base, solved_ret_graphs, late_only=True)

    cal_prop = propose03(base, data["calibration"], seed)
    routers, cal_summary = calibrate03(base, data["calibration"], cal_prop, seed)

    # State per trained arm: (delta_tensor [width, width], adapter_mode)
    arm_modes = {
        "scores": "tied",
        "visit": "tied",
        "correctable_tied": "tied",
        "correctable_sham": "tied",
        "correctable_bpd": "bpd_nullspace",
        "correctable_late_bpd": "late_only_bpd",
    }
    deltas = {arm: torch.zeros_like(base.out.weight) for arm in TRAINED_ARMS_03}
    round_logs: list[dict[str, Any]] = []
    lean_totals = {"proof": 0, "reject": 0, "probe": 0, "late": 0, "rescue": 0, "retention": 0, "total_theorems": 0}

    for epoch in (1, 2):
        rows = data[f"round{epoch}"]
        initial = propose03(base, rows, seed)
        pending: dict[str, tuple[list, list[int], int]] = {}

        for arm in TRAINED_ARMS_03:
            if arm == "correctable_sham":
                # Shares the exact certified batch count/selection of correctable_tied
                continue
            if epoch == 1 and arm == "correctable_bpd":
                # Round 1 starts from identical frozen base with late_only=False
                pending[arm] = pending["correctable_tied"]
                continue
            net = retention.apply_protected(base, deltas[arm], mode=arm_modes[arm])
            live = initial if epoch == 1 else propose03(net, rows, seed)
            if arm in ("scores", "visit"):
                chosen = choose03(arm, live, routers)
                attempts = check03(
                    net, rows, live, chosen, seed=seed, round_tag=epoch,
                    late_only=False, run_counterfactual=False,
                )
                eligible = [
                    i for i, (p, log) in enumerate(attempts)
                    if p is not None and bool(log.get("early_contrast"))
                ]
                pending[arm] = (attempts, eligible, 0)
            else:
                attempts, eligible, extra_chk = _check_correctable_pool(
                    net,
                    rows,
                    live,
                    routers,
                    seed=seed,
                    epoch=epoch,
                    late_only=(arm == "correctable_late_bpd"),
                    min_needed=cfg.pairs,
                )
                pending[arm] = (attempts, eligible, extra_chk)

        # Matched pair budget across all trained arms
        count = min(cfg.pairs, *(len(ids) for _, ids, _ in pending.values()))
        if count < 1:
            raise RuntimeError(f"seed {seed} round {epoch}: an arm has 0 certifiable pairs")

        # Build Lean batches per arm
        batches_by_arm: dict[str, list[tuple[horn.Graph, Any]]] = {}
        lean_spec: list[tuple[list[tuple[horn.Graph, Any]], bool, bool, bool]] = []
        for arm in ("scores", "visit", "correctable_tied", "correctable_bpd", "correctable_late_bpd"):
            attempts, eligible, _ = pending[arm]
            ids = eligible[:count]
            if arm in ("scores", "visit"):
                batch = [
                    (rows[i][1], _select_early_pair(rows[i][1], attempts[i][0], attempts[i][1]["early_observations"]))
                    for i in ids
                ]
                batches_by_arm[arm] = batch
                lean_spec.append((batch, True, False, False))
            else:
                batch = [(rows[i][1], attempts[i][0]) for i in ids]
                batches_by_arm[arm] = batch
                lean_spec.append((batch, True, True, True))

        # Compute proposed updates in memory first so BPD retention receipts can be certified alongside proofs
        proposed_deltas: dict[str, torch.Tensor] = {}
        update_metrics: dict[str, dict[str, Any]] = {}
        retention_receipts: list[tuple[str, float]] = []

        for arm in ("scores", "visit", "correctable_tied", "correctable_bpd", "correctable_late_bpd"):
            mode = arm_modes[arm]
            xk = X_keep_late if mode == "late_only_bpd" else X_keep_all
            new_delta, info = retention.infuse_protected(
                base,
                deltas[arm],
                batches_by_arm[arm],
                mode=mode,
                X_keep=xk,
                steps=cfg.infuse_steps,
                lr=cfg.infuse_lr,
                keep_energy_frac=cfg.keep_energy_frac,
                min_null_dim=cfg.min_null_dim,
                rank=4,
            )
            proposed_deltas[arm] = new_delta
            update_metrics[arm] = info
            if info["use_bpd"]:
                retention_receipts.append((f"{arm}_r{epoch}", info["keep_leak_subspace_f64"]))

        # Norm-matched random-edit sham matching correctable_tied's exact Frobenius norm
        sham_norm = float(proposed_deltas["correctable_tied"].norm())
        sham_delta = retention.matched_random_sham_delta(
            base, sham_norm, seed=seed * 100 + epoch, rank=4
        )
        proposed_deltas["correctable_sham"] = sham_delta
        sham_lk = retention.keep_leak(X_keep_all, sham_delta.double().numpy().T)
        update_metrics["correctable_sham"] = {
            "mode": "tied",
            "late_only": False,
            "use_bpd": False,
            "keep_rank": 0,
            "null_dim": loop.WIDTH,
            "energy_protected": 0.0,
            "keep_leak_subspace_f64": sham_lk,
            "keep_leak_full_f64": sham_lk,
            "keep_leak_subspace_f32": sham_lk,
            "relative_write": float(sham_delta.norm() / base.out.weight.norm()),
            "edit_frob": float(sham_delta.norm()),
            "matched_to_arm": "correctable_tied",
            "matched_norm_diff": abs(float(sham_delta.norm()) - sham_norm),
        }

        # Fail-closed Lean 4.19.0 certification BEFORE committing any adapter update
        if lean:
            cert_digest, cert_counts = correctable.certify_03(lean_spec, lean, retention_receipts=retention_receipts)
        else:
            src, cert_counts = correctable.certificate_source_03(lean_spec, retention_receipts=retention_receipts)
            cert_digest = hashlib.sha256(src.encode("utf-8")).hexdigest()
        for k, v in cert_counts.items():
            lean_totals[k] = lean_totals.get(k, 0) + v

        # Commit updates after certification succeeds
        for arm in TRAINED_ARMS_03:
            before_net = retention.apply_protected(base, deltas[arm], mode=arm_modes[arm])
            deltas[arm] = proposed_deltas[arm]
            after_net = retention.apply_protected(base, deltas[arm], mode=arm_modes[arm])
            # Verify exact early-visit invariance on late_only_bpd
            early_invariant = True
            if arm == "correctable_late_bpd":
                probe_x = model.encode([rows[0][1]])
                with torch.no_grad():
                    early_invariant = bool(torch.equal(
                        after_net(probe_x, probe.K)[: probe.K // 2],
                        base(probe_x, probe.K)[: probe.K // 2],
                    ))
                if not early_invariant:
                    raise RuntimeError("late_only_bpd violated early-visit invariance")

            src_arm = "correctable_tied" if arm == "correctable_sham" else arm
            attempts, eligible, extra_chk = pending[src_arm]
            chosen_ids = eligible[:count]
            search_rescue_selected = sum(
                int(getattr(attempts[i][0], "search_rescued", False)) for i in chosen_ids
            )
            checks_total = sum(log["checks"] for _, log in attempts) + extra_chk
            curation_exp = sum(log["expansions"] for _, log in attempts)
            round_logs.append(dict(
                epoch=epoch,
                arm=arm,
                mode=arm_modes[arm],
                pairs_used=count,
                eligible=len(eligible),
                search_rescues_selected=search_rescue_selected,
                extra_fallback_checks=extra_chk,
                checks_total=checks_total,
                curation_expansions=curation_exp,
                before=retention.protected_weights_id(before_net),
                after=retention.protected_weights_id(after_net),
                certificate=cert_digest,
                cert_counts=cert_counts,
                early_invariant=early_invariant,
                update=update_metrics[arm],
                selected_roots=[rows[i][0] for i in chosen_ids],
            ))
        print(
            f"seed {seed}, round {epoch}: {count} certified pairs/arm "
            f"(eligible: scores={len(pending['scores'][1])}, visit={len(pending['visit'][1])}, "
            f"corr_tied={len(pending['correctable_tied'][1])}, corr_bpd={len(pending['correctable_bpd'][1])}, "
            f"corr_late_bpd={len(pending['correctable_late_bpd'][1])}; "
            f"lean_theorems={cert_counts['total_theorems']})",
            flush=True,
        )

    # Save opt-in reversible bundles (disabled by default; verified round-trip hash check)
    bundle_dir = out / "bundles"
    bundle_digests: dict[str, dict[str, str]] = {}
    for bundle_arm in ("correctable_bpd", "correctable_late_bpd", "correctable_tied"):
        bpath = bundle_dir / f"{bundle_arm}-seed{seed}.npz"
        meta = {
            "arm": bundle_arm,
            "seed": seed,
            "namespace": cfg.namespace,
            "mode": arm_modes[bundle_arm],
            "keep_leak_subspace_f64": round_logs[-1]["update"]["keep_leak_subspace_f64"]
            if bundle_arm == "correctable_late_bpd" else next(
                r["update"]["keep_leak_subspace_f64"]
                for r in reversed(round_logs)
                if r["arm"] == bundle_arm
            ),
        }
        digests = retention.save_protected(bpath, base, deltas[bundle_arm], mode=arm_modes[bundle_arm], metadata=meta)
        # Verify exact rollback (enable=False) and opt-in activation (enable=True)
        loaded_off = retention.load_protected(bpath, enable=False)
        loaded_on = retention.load_protected(bpath, enable=True)
        if probe.weights_id(loaded_off) != base_id:
            raise RuntimeError(f"bundle rollback failed for {bundle_arm}")
        if retention.protected_weights_id(loaded_on) != digests["net_id"]:
            raise RuntimeError(f"bundle opt-in digest mismatch for {bundle_arm}")
        bundle_digests[bundle_arm] = digests

    # Evaluate all 7 arms on fresh disjoint short (depth-4) and deep (depth-7) cohorts
    evaluations: dict[str, list[dict[str, Any]]] = {}
    evaluations["frozen"] = evaluate03(base, data["short"], 4) + evaluate03(base, data["deep"], 7)
    for arm in TRAINED_ARMS_03:
        net = retention.apply_protected(base, deltas[arm], mode=arm_modes[arm])
        evaluations[arm] = evaluate03(net, data["short"], 4) + evaluate03(net, data["deep"], 7)

    return dict(
        seed=seed,
        base=base_id,
        losses=losses,
        calibration=cal_summary,
        retention_pool={
            "d4_total": len(data["retention_short"]),
            "d4_solved": len(solved_ret_d4),
            "d7_total": len(data["retention_deep"]),
            "d7_solved": len(solved_ret_d7),
            "X_keep_all_rows": int(X_keep_all.shape[0]),
            "X_keep_late_rows": int(X_keep_late.shape[0]),
        },
        lean_training_theorems=lean_totals,
        bundles=bundle_digests,
        rounds=round_logs,
        evaluations=evaluations,
    )
