"""Local output-projection coordinates and controlled single-visit interventions."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib

import torch
from torch.nn import functional as F

from research_gym.loop_gym.model import Inputs, RuleLoop

K = 6
EARLY = 3  # one-based
DOSE = 0.30
SCALE = 10_000
RADIUS = 0.05


def weights_id(net):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()


def basis(net: RuleLoop):
    """Two frozen input directions per head. The adapter learns their output vectors."""
    blocks = net.out.weight.detach().double().chunk(2, dim=1)
    return torch.block_diag(*(torch.linalg.svd(b, full_matrices=False).Vh[:2] for b in blocks)).float()


def directions(weight, seed):
    """For each head, subtract its leading singular mode or a matched random rank one."""
    generator = torch.Generator().manual_seed(seed)
    for slot, block in enumerate(weight.double().chunk(2, dim=1)):
        u, _, vh = torch.linalg.svd(block, full_matrices=False)
        for kind in ("mode", "control", "random", "random_control"):
            if kind == "mode":
                axis = -torch.outer(u[:, 0], vh[0])
            else:
                axis = torch.outer(*(torch.randn(n, generator=generator, dtype=torch.float64)
                                     for n in block.shape))
            delta = torch.zeros_like(weight)
            update = axis * (DOSE * block.norm() / axis.norm())
            delta.chunk(2, dim=1)[slot].copy_(update)
            if abs(float(delta.norm() / block.norm()) - DOSE) > 1e-6:
                raise RuntimeError("intervention dose drift")
            yield slot, kind, delta


@dataclass(frozen=True)
class Observation:
    # Scores of the three root actions. No structural labels or teacher scores.
    logits: torch.Tensor                 # [B, 3]
    changes: dict[str, torch.Tensor]     # [B, 3, visit, head], signed logit shifts

    def triples(self):
        """Return rounded (base, intervention, matched control) per early head."""
        initial = self.logits.unsqueeze(-1).expand(-1, -1, 2)
        values = [initial, *(initial + self.changes[k][:, :, 0] for k in ("mode", "control"))]
        return torch.stack(values, -1).double().mul(SCALE).round().long()


@torch.no_grad()
def observe(net: RuleLoop, inputs: Inputs, seed: int) -> Observation:
    """Patch one token × head × visit. Each batch must have three final, sibling rules.

    Root tokens never supply a K/V read to another token. Verify that the other
    logits do not move and that clamping the final proposal restores the baseline.
    """
    if net.feedback != "rlt" or net.molt or inputs.allowed[..., -3:].any():
        raise ValueError("need a residual RLT with three terminal root rules")
    endpoints = []
    handle = net.post.register_forward_hook(lambda m, args, out: endpoints.append(out))
    try:
        clean = net(inputs, K)[-1]
    finally:
        handle.remove()

    def intervene(delta, visit, token, clamp):
        calls = 0

        def edit(module, args, y):
            nonlocal calls
            calls += 1
            if calls == visit:
                y = y.clone()
                y[:, token] += F.linear(args[0][:, token], delta)
            return y

        def restore(module, args, y):
            return endpoints[-1] if calls == K else y

        edit_hook = net.out.register_forward_hook(edit)
        clamp_hook = net.post.register_forward_hook(restore) if clamp else None
        try:
            logits = net(inputs, K)[-1]
        finally:
            edit_hook.remove()
            if clamp_hook is not None:
                clamp_hook.remove()
        shift = logits - clean
        measured = shift[:, token].clone()
        shift[:, token] = 0
        if calls != K or shift.count_nonzero() or (clamp and measured.count_nonzero()):
            raise RuntimeError("intervention escaped its token or survived terminal clamp")
        return measured

    changes = {}
    for slot, kind, delta in directions(net.out.weight.detach(), seed):
        if kind not in changes:
            changes[kind] = clean.new_empty(len(clean), 3, 2, 2)
        for j, visit in enumerate((EARLY, K)):
            for token in range(-3, 0):
                shift = intervene(delta, visit, token, False)
                changes[kind][:, token, j, slot] = shift
                if visit == EARLY and kind == "mode":
                    intervene(delta, visit, token, True)
    if not all(x.isfinite().all() for x in [clean, *changes.values()]):
        raise FloatingPointError("nonfinite probe")
    return Observation(clean[:, -3:], changes)
