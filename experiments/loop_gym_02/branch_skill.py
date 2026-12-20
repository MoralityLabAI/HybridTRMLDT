"""Exercise the optional research skill on a reproducible public Horn problem."""
import argparse
import json
from pathlib import Path

import torch

from research_gym.loop_gym import horn, model
from research_gym.skill_infusion import probe, skill


def rank(bundle, graph, enable=False):
    """Return heuristic priorities. No deletion, certificate or membership label."""
    net = skill.load(bundle, enable=enable)
    costs = model.score(net, model.encode([graph]), (probe.K,))[0].tolist()
    return {"costs": costs, "model": probe.weights_id(net), "adapter_enabled": enable}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, default=Path(__file__).parent / "cpu/visit-17.npz")
    cli.add_argument("--root", default="demo-01")
    cli.add_argument("--depth", type=int, choices=(4, 6, 7), default=7)
    cli.add_argument("--enable", action="store_true", help="explicit development opt-in")
    args = cli.parse_args()
    torch.set_num_threads(1)
    graph = horn.generate(args.root, args.depth)
    result = rank(args.bundle, graph, args.enable)
    legal = graph.producers()[graph.goal]
    order = sorted(legal, key=result["costs"].__getitem__)
    path, used = horn.search(graph, result["costs"], frozenset(range(len(graph.rules))),
                             cap=2 * args.depth + 1)
    print(json.dumps(dict(root=args.root, depth=args.depth, model=result["model"],
                          adapter_enabled=args.enable, ranking=order, expansions=used,
                          replayed_term=horn.proof_term(graph, path) if path else None), indent=2))


if __name__ == "__main__":
    main()
