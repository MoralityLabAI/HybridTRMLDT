"""Factorial design, paired training and search. All roots are development-only."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from itertools import combinations
import math
import random
import time

import torch

from .horn import Graph, generate, project, search, signature, teacher
from .model import Inputs, RuleLoop, encode, labels, loss, score

MODULES = ("cgrt", "molt", "ldt", "rlt")
PANEL = ["plain"] + ["+".join(c) for n in (1, 2, 3) for c in combinations(MODULES, n)]
DAMPING = [arm.replace("rlt", "damping") for arm in PANEL if "rlt" in arm]
PRIMARY = "cgrt+molt+ldt"
SHAM = PRIMARY + "+shuffle"
ARMS = PANEL + DAMPING + [SHAM]


@dataclass(frozen=True)
class Config:
    seeds: tuple[int, ...] = (17, 29, 43, 71)
    train: int = 1536
    roots: int = 512  # per evaluation depth
    steps: int = 192
    batch: int = 32
    width: int = 24
    loops: int = 6
    budgets: tuple[int, ...] = (6, 12)
    rounds: int = 2
    lr: float = 0.003
    arms: tuple[str, ...] = tuple(ARMS)
    namespace: str = "loop01"

    def __post_init__(self):
        for items in (self.seeds, self.budgets, self.arms):
            if not items or len(set(items)) != len(items):
                raise ValueError("expected nonempty, unique seeds, budgets and arms")
        if set(self.arms) - set(ARMS) or min(self.seeds) < 0:
            raise ValueError("invalid arm or seed")
        if min(self.train, self.roots, self.steps, self.batch, self.rounds, self.loops) < 1:
            raise ValueError("counts must be positive")
        if min(self.budgets) < 3 or self.width < 2 or self.width % 2:
            raise ValueError("need budgets >= 3 and a positive even width")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("invalid learning rate")


@dataclass(frozen=True)
class Case:
    root: str
    depth: int
    graph: Graph
    active: frozenset[int]
    checks: int

    @property
    def cap(self):
        return 2 * self.depth + 1


def dataset(cfg: Config):
    seen = set()
    train, cases = [], []
    for split, count, depths in (("train", cfg.train, (3, 4, 5)),
                                 ("short", cfg.roots, (4,)), ("deep", cfg.roots, (7,))):
        for i in range(count):
            depth = depths[i % len(depths)]
            for retry in range(1000):
                root = f"{cfg.namespace}/{split}/{i}/{retry}"
                graph = generate(root, depth)
                key = signature(graph)
                if key not in seen:
                    seen.add(key)
                    break
            else:
                raise RuntimeError("too many duplicate graphs")
            if split == "train":
                train.append(graph)
            else:
                active, checks = project(graph, cfg.rounds)
                if any(math.isfinite(n) and j not in active for j, n in enumerate(teacher(graph))):
                    raise AssertionError("removed a live rule")
                cases.append(Case(root, depth, graph, active, checks))
    return train, cases


def contexts(budget: int, cgrt: bool):
    return (budget // 3, budget - budget // 3) if cgrt else (budget,)


def fit_key(arm: str):
    names = arm.split("+")
    return "molt" in names, ("rlt" if "rlt" in names else
                             "matched_damping" if "damping" in names else "direct")


def fit(cfg, seed, key, public, target):
    torch.manual_seed(seed)
    model = RuleLoop(cfg.width, *key)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    stream = torch.Generator().manual_seed(seed)
    curve = {}
    for step in range(1, cfg.steps + 1):
        ids = torch.randint(len(target), (cfg.batch,), generator=stream)
        inputs = Inputs(*(field[ids] for field in public))
        optimizer.zero_grad(set_to_none=True)
        value = loss(model(inputs, cfg.loops), target[ids])
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (1, cfg.steps // 2, cfg.steps):
            curve[step] = value.item()
    return model.eval(), curve


def evaluate(case: Case, arm: str, costs: list[float]):
    graph = case.graph
    active = case.active if "ldt" in arm else frozenset(range(len(graph.rules)))
    grouped = graph.producers()
    if arm == SHAM:
        rng = random.Random(f"permute/{case.root}")
        costs = costs.copy()
        for siblings in grouped.values():
            values = [costs[j] for j in siblings]
            rng.shuffle(values)
            for j, v in zip(siblings, values):
                costs[j] = v
    choice = min((i for i in grouped[graph.goal] if i in active), key=costs.__getitem__)
    path, expansions = search(graph, costs, active, case.cap)
    return choice, expansions, path


def symbolic(cases):
    results = {"random": [], "random+ldt": []}
    for case in cases:
        rng = random.Random(f"control/{case.root}")
        costs = [rng.random() for _ in case.graph.rules]
        for arm in results:
            results[arm].append(evaluate(case, arm, costs))
    return results


def run_seed(cfg: Config, seed: int, train: list[Graph], cases: list[Case]):
    """Train once per distinct network. Reuse predictions for search-only changes."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    public, target = encode(train), labels(train)
    batches = [encode([c.graph for c in cases[i:i + cfg.batch]])
               for i in range(0, len(cases), cfg.batch)]
    results, fits = {}, []
    for key in sorted({fit_key(a) for a in cfg.arms}):
        wall, cpu = time.perf_counter(), time.process_time()
        model, curve = fit(cfg, seed, key, public, target)
        record = dict(seed=seed, molt=key[0], feedback=key[1], loss=curve,
                      parameters=sum(p.numel() for p in model.parameters()),
                      weights_sha256=hashlib.sha256(b"".join(
                          p.detach().numpy().tobytes() for p in model.parameters())).hexdigest(),
                      train_wall_s=time.perf_counter() - wall, train_cpu_s=time.process_time() - cpu)
        fits.append(record)
        wall, cpu = time.perf_counter(), time.process_time()
        for budget in cfg.budgets:
            for cgrt in (False, True):
                arms = [a for a in cfg.arms if fit_key(a) == key and ("cgrt" in a) == cgrt]
                if not arms:
                    continue
                costs = []
                for batch in batches:
                    costs.extend(score(model, batch, contexts(budget, cgrt)).tolist())
                for arm in arms:
                    results[arm, budget, seed] = [
                        evaluate(c, arm, row[:len(c.graph.rules)]) for c, row in zip(cases, costs)
                    ]
        record.update(eval_wall_s=time.perf_counter() - wall, eval_cpu_s=time.process_time() - cpu)
        print(f"seed {seed} {key}: loss {curve[cfg.steps]:.4f}", flush=True)
    return fits, results
