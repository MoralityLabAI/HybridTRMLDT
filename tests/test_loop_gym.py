import csv
import hashlib
import json
import math

import pytest
import torch

from research_gym.core.hybrid import CandidateState, HybridProposal, certify_and_apply_verified
from research_gym.core.typed_soundness import SoundnessType
from research_gym.loop_gym import horn, model, report, study


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def example():
    # h2 needs an absent atom. Its dependent h3 dies only on the next tick.
    r = horn.Rule
    return horn.Graph((r(1), r(2), r(3, (0,)), r(4, (3,)), r(4, (1, 2))), 4)


def test_certified_projection_and_forgery(example):
    assert horn.teacher(example) == [1, 1, math.inf, math.inf, 3]
    assert horn.project(example, 0) == (frozenset(range(5)), 0)
    assert horn.project(example, 1) == ({0, 1, 3, 4}, 1)
    assert horn.project(example, 8) == ({0, 1, 4}, 2)
    before = CandidateState({"rules": frozenset(map(str, range(5)))})
    for removed in ({"0"}, {"4"}, {"2", "3"}):
        fake = HybridProposal(before.eliminate("rules", removed), SoundnessType.ENV_SOUND_DEAD)
        decision = certify_and_apply_verified(before, fake,
                    provenance_verifier=horn.verify_refinement, verifier_context=(example, before))
        assert not decision.accepted and decision.after == before


def test_search_budget_and_term_replay(example):
    active, _ = horn.project(example, 2)
    assert horn.search(example, [1] * 5, active, 2) == ((), 2)
    path, used = horn.search(example, [1] * 5, active, 3)
    assert path == (4, 0, 1) and used == 3
    assert horn.proof_term(example, path) == "(h4 h0 h1)"
    theorem = horn.lean_theorem(example, path, 0)
    assert "(h4 : a1 → a2 → a4)" in theorem and ": a4 := (h4 h0 h1)" in theorem
    for bad in ((), (4, 1, 0), (4, 0), (4, 0, 1, 1), (-1,), (3, 2, 0)):
        with pytest.raises(ValueError):
            horn.proof_term(example, bad)


def test_data_is_paired_disjoint_and_respects_ceiling():
    cfg = study.Config(train=32, roots=12, namespace="test")
    train, cases = study.dataset(cfg)
    assert (train, cases) == study.dataset(cfg)
    keys = [horn.signature(g) for g in train + [c.graph for c in cases]]
    assert len(keys) == len(set(keys))
    for c in cases:
        sizes = horn.teacher(c.graph)
        options = c.graph.producers()[c.graph.goal]
        assert {math.isfinite(sizes[j]) for j in options} == {True, False}
        assert all(j in c.active for j, n in enumerate(sizes) if math.isfinite(n))
        # A fully propagated lattice keeps exactly the viable rules on this DAG.
        full, _ = horn.project(c.graph, c.depth)
        assert full == {j for j, n in enumerate(sizes) if math.isfinite(n)}
        path, _ = horn.search(c.graph, [0] * len(sizes), full, 1024)
        assert len(path) >= min(sizes[j] for j in options)


def test_no_forward_dependencies_or_future_leaks(example):
    r = horn.Rule
    with pytest.raises(ValueError):
        model.encode([horn.Graph((r(0, (1,)), r(1)), 0)])
    short = horn.Graph(example.rules[:3], 3)
    net = model.RuleLoop(12, True, "direct")
    single = net(model.encode([short]), 5)
    batch = net(model.encode([short, example]), 5)
    torch.testing.assert_close(single[:, 0], batch[:, 0, :3])
    torch.testing.assert_close(single[:, 0], batch[:, 1, :3])
    assert batch.isfinite().all()
    assert torch.equal(model.labels([short, example])[0], torch.tensor([1., 1., 0., -1., -1.]))


@pytest.mark.parametrize("molt", [False, True])
def test_schedules_gradients_and_context_restart(example, molt):
    x, y = model.encode([example]), model.labels([example])
    outputs = {}
    for mode in ("direct", "rlt", "matched_damping"):
        torch.manual_seed(11)
        net = model.RuleLoop(8, molt, mode)
        outputs[mode] = net(x, 4)
        model.loss(outputs[mode], y).backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        with torch.no_grad():
            fresh = (net(x, 2)[-1].sigmoid() + net(x, 4)[-1].sigmoid()) / 2
            torch.testing.assert_close(model.score(net, x, (2, 4)), -fresh.log())
            if mode == "rlt":
                assert not torch.allclose(net(x, 2)[-1], outputs[mode][1])
    assert not torch.allclose(outputs["direct"], outputs["rlt"])
    assert not torch.allclose(outputs["matched_damping"], outputs["rlt"])


def test_panel_and_budget_contracts():
    assert [sum(len(a.split("+")) == n for a in study.PANEL[1:]) for n in (1, 2, 3)] == [4, 6, 4]
    assert len(set(study.ARMS)) == 23
    for budget in range(3, 13):
        assert sum(study.contexts(budget, True)) == sum(study.contexts(budget, False)) == budget
    for bad in (dict(seeds=(1, 1)), dict(budgets=(2,)), dict(arms=("invented",)),
                dict(arms=()), dict(steps=0), dict(width=7)):
        with pytest.raises(ValueError):
            study.Config(**bad)


def test_reproducible_panel_and_saved_records(tmp_path):
    cfg = study.Config(train=16, roots=4, namespace="tiny-test", steps=2, width=8, batch=4,
                       budgets=(3,), arms=("plain", "cgrt+ldt", "ldt", "cgrt", "molt+rlt"))
    train, cases = study.dataset(cfg)
    fits, results = study.run_seed(cfg, 9, train, cases)
    rerun, answers = study.run_seed(cfg, 9, train, cases)
    assert len(fits) == 2
    assert [f["weights_sha256"] for f in fits] == [f["weights_sha256"] for f in rerun]
    assert results == answers
    rows = list(report.records(cases, results))
    digest = report.save(rows, tmp_path)
    saved = report.load(tmp_path)
    data = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in saved)
    assert hashlib.sha256(data.encode()).hexdigest() == digest
    assert len(saved) == len(cases) and len(saved[0]["outcomes"]) == len(cfg.arms)
    with (tmp_path / "paired.csv").open() as stream:
        for row in csv.DictReader(stream):
            assert sum(int(row[k]) for k in ("roots_better", "roots_worse", "roots_tied")) == 4
