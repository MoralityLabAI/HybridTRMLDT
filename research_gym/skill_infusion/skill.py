"""One opt-in proof-ranking skill. The host retains the model and all hard decisions."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research_gym.loop_gym import model
from .probe import K, RADIUS, basis, weights_id


def apply(base, adapter):
    """Materialize the tied update in a new instance. Disabling it is exact."""
    net = copy.deepcopy(base).eval().requires_grad_(False)
    weight = net.out.weight
    if adapter.shape != (weight.shape[0], 4) or not adapter.isfinite().all():
        raise ValueError("malformed adapter")
    delta = adapter @ basis(base)
    if delta.norm() > (RADIUS + 1e-6) * weight.norm():
        raise ValueError("excessive write")
    weight.add_(delta)
    return net


def infuse(base, previous, pairs, steps=12):
    """Rank the proved action above the independently refuted action. No teacher logits."""
    graphs, answers = zip(*pairs)
    inputs = model.encode(list(graphs))
    row = torch.arange(len(pairs))
    good = torch.tensor([p.path[0] for p in answers])
    bad = torch.tensor([p.bad for p in answers])
    a = previous.clone().requires_grad_()
    v = basis(base)
    w = base.out.weight.detach()
    opt = torch.optim.Adam([a], lr=0.01)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = torch.func.functional_call(base, {"out.weight": w + a @ v}, (inputs, K))[-1]
        loss = F.softplus(1 + logits[row, bad] - logits[row, good]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([a], 1.0, error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            a.mul_(min(1., float(RADIUS * w.norm() / a.norm().clamp_min(1e-12))))
    return a.detach()


def save(path: Path, base, adapter):
    """Standalone development bundle. Use only with the bundled base."""
    net = apply(base, adapter)
    np.savez_compressed(path, **{k: v.detach().numpy() for k, v in base.state_dict().items()},
                        adapter=adapter.detach().numpy(), base_id=weights_id(base), net_id=weights_id(net))


def load(path: Path, *, enable=False):
    with np.load(path, allow_pickle=False) as bundle:
        net = model.RuleLoop(bundle["embed.weight"].shape[1], False, "rlt")
        net.load_state_dict({k: torch.from_numpy(bundle[k]) for k in net.state_dict()})
        net.eval().requires_grad_(False)
        if weights_id(net) != str(bundle["base_id"]):
            raise ValueError("wrong base")
        if enable:
            net = apply(net, torch.from_numpy(bundle["adapter"]))
            if weights_id(net) != str(bundle["net_id"]):
                raise ValueError("adapter or basis mismatch")
        return net
