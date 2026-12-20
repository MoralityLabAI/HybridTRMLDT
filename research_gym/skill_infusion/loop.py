"""Closed-loop developmental experiment with fixed action-check and update budgets."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import random

import torch

from research_gym.loop_gym import horn, model, study
from . import curate, probe, skill

ARMS = ("visit", "scores", "random_axes", "stale", "uncertainty", "random", "logic")
WIDTH = 24
DEPTH = 6


@dataclass(frozen=True)
class Settings:
    namespace: str = "infusion01"
    seeds: tuple[int, ...] = (17, 29, 43, 71)
    train: int = 768
    steps: int = 128
    calibration: int = 64
    proposals: int = 128
    pairs: int = 12
    evaluation: int = 256

    def __post_init__(self):
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("need distinct training seeds")
        if min(self.train, self.steps, self.calibration, self.proposals, self.pairs,
               self.evaluation) < 1 or self.pairs > self.proposals:
            raise ValueError("invalid study sizes")


def dataset(cfg):
    """Each stage gets its own graphs. Paired trajectories always use identical roots."""
    seen = set()
    def group(name, n, depths):
        rows = []
        for i in range(n):
            depth = depths[i % len(depths)]
            for retry in range(1000):
                root = f"{cfg.namespace}/{name}/{i}/{retry}"
                g = horn.generate(root, depth)
                sig = horn.signature(g)
                if sig not in seen:
                    seen.add(sig)
                    rows.append((root, g))
                    break
            else:
                raise RuntimeError("could not separate graph signatures")
        return rows

    return dict(train=group("train", cfg.train, (3, 4, 5)),
                calibration=group("calibration", cfg.calibration, (DEPTH,)),
                round1=group("round1", cfg.proposals, (DEPTH,)),
                round2=group("round2", cfg.proposals, (DEPTH,)),
                short=group("short", cfg.evaluation, (4,)),
                deep=group("deep", cfg.evaluation, (7,)))


@dataclass
class Proposals:
    costs: torch.Tensor
    diagnostics: probe.Observation

    def features(self, arm):
        z = self.diagnostics.logits
        pieces = [z, z.abs(), self.costs[:, -3:]]
        if arm in ("visit", "random_axes", "stale"):
            # Same dimensionality, same sites and weight dose for the random-axis control.
            names = ("random", "random_control") if arm == "random_axes" else ("mode", "control")
            for name in names:
                delta = self.diagnostics.changes[name]
                pieces.extend(torch.asinh(delta.flatten(-2) * 100).unbind(-1))
        return torch.stack(pieces, -1).double()


@torch.no_grad()
def propose(net, rows, seed):
    x = model.encode([g for _, g in rows])
    return Proposals(model.score(net, x, study.contexts(probe.K, True)),
                     probe.observe(net, x, seed))


def check(rows, proposals, chosen):
    records = []
    triples = proposals.diagnostics.triples().tolist()
    for i, (root, graph) in enumerate(rows):
        j = chosen[i]
        bad = len(graph.rules) - 3 + j
        pair, stats = curate.attempt(graph, proposals.costs[i].tolist(), bad,
                                     triples[i][j], cap=3 * DEPTH)
        records.append((pair, dict(root=root, bad=bad, observations=triples[i][j], **stats)))
    return records


def calibrate(rows, proposals):
    """Fit a verification priority, never the truth predicate. No evaluation labels."""
    # Exhaust the three options only in this separate calibration pool.
    outcomes = [check(rows, proposals, [j] * len(rows)) for j in range(3)]
    statuses = [[log["status"] for _, log in option] for option in outcomes]
    routers = {}
    for arm in ("visit", "scores", "random_axes", "logic"):
        accepted = {"contrast", "weak"} if arm == "logic" else {"contrast"}
        y = torch.tensor([[s in accepted for s in option] for option in statuses]).T.flatten().double()
        x = proposals.features(arm).flatten(0, 1)
        center, scale = x.mean(0), x.std(0).clamp_min(1e-6)
        x = (x - center) / scale
        beta = torch.linalg.solve(x.T @ x + 4 * torch.eye(x.size(1)), x.T @ (y - y.mean()))
        routers[arm] = (center, scale, beta)
    return routers, statuses


def choose(arm, rows, proposals, routers):
    if arm == "random":
        return [random.Random("order/" + root).randrange(3) for root, _ in rows]
    if arm == "uncertainty":
        return proposals.diagnostics.logits.abs().argmin(1).tolist()
    center, scale, beta = routers["visit" if arm == "stale" else arm]
    return (((proposals.features(arm) - center) / scale) @ beta).argmax(1).tolist()


def evaluate(net, rows, depth):
    """Skill alone, with the same search cap as loop gym 01. No LDT or CGRT."""
    costs = model.score(net, model.encode([g for _, g in rows]), (probe.K,)).tolist()
    result = []
    for (root, graph), cost in zip(rows, costs):
        path, spent = horn.search(graph, cost, frozenset(range(len(cost))), 2 * depth + 1)
        first = min(graph.producers()[graph.goal], key=cost.__getitem__)
        result.append(dict(root=root, depth=depth, path=path, expansions=spent,
                           live=int(math.isfinite(horn.teacher(graph)[first]))))
    return result


def run_seed(cfg, seed, lean, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data = dataset(cfg)
    train = [g for _, g in data["train"]]
    fit_cfg = study.Config(width=WIDTH, steps=cfg.steps, loops=probe.K)
    base, losses = study.fit(fit_cfg, seed, (False, "rlt"), model.encode(train), model.labels(train))
    base.requires_grad_(False)
    routers, statuses = calibrate(data["calibration"], propose(base, data["calibration"], seed))
    adapters = {a: torch.zeros(WIDTH, 4) for a in ARMS}
    logs = []
    for epoch in (1, 2):
        rows = data[f"round{epoch}"]
        # A stale policy always chooses using the original checkpoint. Its own
        # live checkpoint must still supply the proof, measurements and contrast.
        initial = propose(base, rows, seed)
        pending = {}
        effects = {}
        for arm, a in adapters.items():
            net = skill.apply(base, a)
            live = initial if epoch == 1 else propose(net, rows, seed)
            effects[arm] = {k: v.abs().mean((0, 1)).tolist()
                            for k, v in live.diagnostics.changes.items()}
            chosen = choose(arm, rows, initial if arm == "stale" else live, routers)
            attempts = check(rows, live, chosen)
            eligible = [i for i, (pair, log) in enumerate(attempts)
                        if pair and (arm == "logic" or log["status"] == "contrast")]
            pending[arm] = (attempts, eligible)
        count = min(cfg.pairs, *(len(ids) for _, ids in pending.values()))
        if count < 1:
            raise RuntimeError("an arm has no certifiable pairs, refusing an unmatched update")
        batches = {arm: [(rows[i][1], records[i][0]) for i in ids[:count]]
                   for arm, (records, ids) in pending.items()}
        digest = curate.certify([(batches[arm], arm != "logic") for arm in ARMS], lean)
        for arm, (attempts, eligible) in pending.items():
            chosen_ids = eligible[:count]
            pairs = batches[arm]
            prev = adapters[arm]
            adapters[arm] = skill.infuse(base, prev, pairs)
            logs.append(dict(epoch=epoch, arm=arm, before=probe.weights_id(skill.apply(base, prev)),
                             after=probe.weights_id(skill.apply(base, adapters[arm])),
                             relative_write=float(adapters[arm].norm() / base.out.weight.norm()),
                             certificate=digest, eligible=len(eligible), effects=effects[arm],
                             selected=[dict(root=rows[i][0], **asdict(attempts[i][0])) for i in chosen_ids],
                             attempts=[record for _, record in attempts]))
        print(f"seed {seed}, round {epoch}: {count} certified pairs per arm", flush=True)
    skill.save(out / f"visit-{seed}.npz", base, adapters["visit"])
    if probe.weights_id(skill.load(out / f"visit-{seed}.npz", enable=True)) != probe.weights_id(
            skill.apply(base, adapters["visit"])):
        raise RuntimeError("packaged score model changed")
    evaluations = {}
    for arm, a in {"base": torch.zeros(WIDTH, 4), **adapters}.items():
        net = skill.apply(base, a)
        evaluations[arm] = evaluate(net, data["short"], 4) + evaluate(net, data["deep"], 7)
    return dict(seed=seed, base=probe.weights_id(base), losses=losses, calibration=statuses,
                rounds=logs, evaluations=evaluations)
