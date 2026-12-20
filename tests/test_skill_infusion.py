from dataclasses import replace
import math
import shutil
import subprocess

import numpy as np
import pytest
import torch

from research_gym.loop_gym import horn, model
from research_gym.skill_infusion import curate, loop, probe, skill


@pytest.fixture(scope="module", autouse=True)
def threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def net():
    torch.manual_seed(22)
    return model.RuleLoop(12, False, "rlt").requires_grad_(False)


@pytest.fixture
def graph():
    # Goal 4 can use the first or last root rule. The middle one needs a dead chain.
    r = horn.Rule
    return horn.Graph((r(1), r(2, (0,)), r(3, (2,)), r(4, (1,)), r(4, (3,)), r(4, (1,))), 4)


def sample(graph):
    return curate.attempt(graph, [0.1] * 6, 4, [(100, 118, 104), (100, 110, 101)], 5)[0]


def test_cone_proposals_are_verified(graph):
    active, ticks = curate.cut(graph, 4)
    assert active == {0, 3, 5} and ticks == 3
    assert curate.cut(graph, 3) == (set(range(6)), 0)
    for i in range(16):
        g = horn.generate(f"skill-test/{i}", 5)
        teacher = horn.teacher(g)
        for bad in g.producers()[g.goal]:
            active, _ = curate.cut(g, bad)
            assert (bad in active) == math.isfinite(teacher[bad])
            assert all(j in active or math.isinf(value) for j, value in enumerate(teacher))


def test_cannot_train_on_an_unproved_pair(graph):
    assert sample(graph).path == (3, 0)
    for bad, cap, verdict in [(3, 5, "unrefuted"), (4, 1, "no_proof")]:
        pair, log = curate.attempt(graph, [1.] * 6, bad, [(0, 21, 1)] * 2, cap)
        assert pair is None and log["status"] == verdict
    with pytest.raises(ValueError):
        curate.statement(graph, replace(sample(graph), bad=3), 0, True)


def test_local_probes_and_matched_dose_leave_no_state(net, graph):
    before = probe.weights_id(net)
    x = model.encode([graph])
    original = net(x, probe.K).clone()
    obs = probe.observe(net, x, 10)
    assert torch.equal(original, net(x, probe.K)) and probe.weights_id(net) == before
    assert torch.equal(obs.logits, original[-1, :, -3:])
    assert obs.triples().shape == (1, 3, 2, 3)
    assert obs.changes["mode"][0, 0, :, 1].count_nonzero() == 0  # unary has no second read
    assert obs.changes["mode"].abs().max() > 0
    for head, _, delta in probe.directions(net.out.weight, 10):
        assert torch.linalg.matrix_rank(delta) == 1
        assert not delta.chunk(2, 1)[1 - head].count_nonzero()
        norm = net.out.weight.chunk(2, 1)[head].norm()
        assert float(delta.norm() / norm) == pytest.approx(probe.DOSE)


def test_zero_anchor_bounded_update_and_reversible_bundle(net, graph, tmp_path):
    original = probe.weights_id(net)
    zero = torch.zeros(12, 4)
    assert probe.weights_id(skill.apply(net, zero)) == original
    trained = skill.infuse(net, zero, [(graph, sample(graph))])
    assert not zero.count_nonzero()
    new = skill.apply(net, trained)
    assert 0 < (net.out.weight - new.out.weight).norm() <= (probe.RADIUS + 1e-6) * net.out.weight.norm()
    path = tmp_path / "bundle.npz"
    skill.save(path, net, trained)
    assert probe.weights_id(skill.load(path)) == probe.weights_id(net) == original
    assert probe.weights_id(skill.load(path, enable=True)) == probe.weights_id(new)
    with pytest.raises(ValueError):
        skill.apply(net, torch.ones_like(trained))
    with np.load(path, allow_pickle=False) as raw:
        tampered = dict(raw)
    tampered["adapter"] = tampered["adapter"] * 0.1
    np.savez(path, **tampered)
    with pytest.raises(ValueError):
        skill.load(path, enable=True)


def test_split_and_priority_controls(net, graph):
    data = loop.dataset(loop.Settings(train=8, proposals=5, calibration=3, evaluation=3, pairs=1))
    ids = [horn.signature(g) for rows in data.values() for _, g in rows]
    assert len(set(ids)) == len(ids)
    rows = [("test", graph)]
    p = loop.propose(net, rows, 17)
    routers, _ = loop.calibrate(rows, p)
    for arm in loop.ARMS:
        assert loop.choose(arm, rows, p, routers)[0] in range(3)
    scores = p.features("scores").clone()
    measured = p.features("visit").clone()
    p.diagnostics.changes["mode"].add_(1)
    assert torch.equal(scores, p.features("scores"))
    assert not torch.equal(measured, p.features("visit"))


@pytest.mark.skipif(not shutil.which("lean"), reason="Lean 4 not installed")
def test_kernel_accepts_boundary_and_rejects_forged_rows(graph):
    pair = sample(graph)
    assert curate.gap(pair.readings) == 14
    assert curate.certify([([(graph, pair)], True)], "lean")
    for forged in [replace(pair, readings=(100, 117, 104)), replace(pair, world=(1, 3, 4))]:
        with pytest.raises(subprocess.CalledProcessError):
            curate.certify([([(graph, forged)], True)], "lean")
