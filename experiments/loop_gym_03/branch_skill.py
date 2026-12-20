"""Exercise the optional Loop Gym 03 reversible skill adapter on a public Horn graph."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from research_gym.loop_gym import horn, model
from research_gym.skill_infusion import probe, retention


def rank(bundle: Path, graph: horn.Graph, enable: bool = False) -> dict:
    """Return heuristic priorities. Host owns all hard deletions and replay."""
    net = retention.load_protected(bundle, enable=enable)
    x = model.encode([graph])
    costs = model.score(net, x, (probe.K,))[0].tolist()
    out = {
        "costs": costs,
        "model": retention.protected_weights_id(net),
        "adapter_enabled": enable,
        "late_only": isinstance(net, retention.LateOnlyRuleLoop),
    }
    if enable and isinstance(net, retention.LateOnlyRuleLoop):
        base = retention.load_protected(bundle, enable=False)
        with torch.no_grad():
            early_same = bool(torch.equal(net(x, probe.K)[: probe.K // 2], base(x, probe.K)[: probe.K // 2]))
        out["early_visits_unchanged"] = early_same
    return out


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--bundle",
        type=Path,
        default=Path(__file__).parent / "bundles/correctable_late_bpd-seed17.npz",
    )
    cli.add_argument("--root", default="loop-gym-03/deep/0/0")
    cli.add_argument("--depth", type=int, choices=(4, 6, 7), default=7)
    cli.add_argument("--enable", action="store_true", help="explicit development opt-in")
    args = cli.parse_args()
    torch.set_num_threads(1)
    graph = horn.generate(args.root, args.depth)
    result = rank(args.bundle, graph, args.enable)
    legal = graph.producers()[graph.goal]
    order = sorted(legal, key=result["costs"].__getitem__)
    path, used = horn.search(
        graph,
        result["costs"][: len(graph.rules)],
        frozenset(range(len(graph.rules))),
        cap=2 * args.depth + 1,
    )
    payload = {
        "root": args.root,
        "depth": args.depth,
        "model": result["model"],
        "adapter_enabled": args.enable,
        "late_only": result["late_only"],
        "ranking": order,
        "expansions": used,
        "replayed_term": horn.proof_term(graph, path) if path else None,
    }
    if "early_visits_unchanged" in result:
        payload["early_visits_unchanged"] = result["early_visits_unchanged"]
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
