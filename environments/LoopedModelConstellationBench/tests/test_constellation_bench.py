"""Self-contained tests for LoopedModelConstellationBench."""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ENV_ROOT = Path(__file__).resolve().parents[1]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

# Windows unit-test shim: verifiers.v1.runtimes.limiters imports Unix-only fcntl.
if "fcntl" not in sys.modules:
    _fake_fcntl = types.ModuleType("fcntl")
    _fake_fcntl.LOCK_EX = 2
    _fake_fcntl.LOCK_SH = 1
    _fake_fcntl.LOCK_NB = 4
    _fake_fcntl.LOCK_UN = 8
    _fake_fcntl.flock = lambda *a, **kw: None
    sys.modules["fcntl"] = _fake_fcntl

from looped_model_constellation_bench import core, toolset


def test_pinned_splits_sha256_and_disjointness() -> None:
    dev = core.load_pinned_split("dev")
    conf = core.load_pinned_split("confirm")
    assert len(dev) == 48
    assert len(conf) == 96
    assert {r.template for r in dev}.isdisjoint({r.template for r in conf})
    assert {r.public_digest() for r in dev}.isdisjoint({r.public_digest() for r in conf})
    for r in (*dev, *conf):
        vr = core.verify_answer(r, r.ground_truth["answer"])
        assert vr.exact is True, f"{r.root_id}: {vr}"
        ok_pub, msg = core.verify_answer_public_feedback(r, r.ground_truth["answer"])
        assert ok_pub is True, f"{r.root_id}: {msg}"


def test_procedural_disjoint_from_dev_and_confirm() -> None:
    dev = core.load_pinned_split("dev")
    conf = core.load_pinned_split("confirm")
    eval_tmpls = {r.template for r in dev} | {r.template for r in conf}
    eval_digests = {r.public_digest() for r in dev} | {r.public_digest() for r in conf}

    proc = core.generate_procedural(64, split="procedural", seed=2026)
    assert len(proc) == 64
    assert {r.template for r in proc}.isdisjoint(eval_tmpls)
    assert {r.public_digest() for r in proc}.isdisjoint(eval_digests)
    for r in proc:
        assert core.verify_answer(r, r.ground_truth["answer"]).exact is True
        ldt = core.apply_local_ldt_membrane(r)
        if r.abstain_expected:
            gold_tok = "ABSTAIN"
        elif r.family in ("rule_switching", "multihop_evidence"):
            gold_tok = str(r.ground_truth["answer"])
        elif r.family == "schema_repair":
            gold_tok = "REPAIR_JSON"
        else:
            gold_tok = "PLAN_ACTIONS"
        assert gold_tok in ldt["surviving"], f"LDT eliminated gold on {r.root_id}: {ldt}"


def test_toolset_roundtrip() -> None:
    dev = core.load_pinned_split("dev")
    r = dev[0]
    pv_s = json.dumps(r.public_view)
    ok_res = json.loads(toolset.verify_draft_json(pv_s, json.dumps(r.ground_truth["answer"])))
    assert ok_res["valid"] is True
    ldt_res = json.loads(toolset.ldt_local_check_json(pv_s))
    assert "surviving" in ldt_res and "eliminated" in ldt_res


def test_verifiers_v1_taskset_contract_and_scoring() -> None:
    """Validate real verifiers.v1 Taskset loading, __all__ contract, and scoring."""
    import asyncio
    if "fcntl" not in sys.modules:
        fake_fcntl = types.ModuleType("fcntl")
        fake_fcntl.LOCK_EX = 2
        fake_fcntl.LOCK_SH = 1
        fake_fcntl.LOCK_NB = 4
        fake_fcntl.LOCK_UN = 8
        fake_fcntl.flock = lambda *a, **kw: None
        sys.modules["fcntl"] = fake_fcntl

    import looped_model_constellation_bench as pkg
    import verifiers.v1 as vf
    from verifiers.v1.utils.loaders import _plugin_class

    cls = _plugin_class(pkg, vf.Taskset, "taskset")
    assert cls is pkg.LoopedModelConstellationTaskset

    cfg = pkg.LoopedModelConstellationTasksetConfig(split="dev", num_tasks=8)
    ts = cls(cfg)
    tasks = list(ts)
    assert len(tasks) == 8
    assert len({t.key for t in tasks}) == 8

    # Score one gold reply & one bad-stop reply against real Task.score()
    t0 = next(t for t in tasks if not t.data.abstain_expected)
    gold_json = json.dumps({"answer": t0.data.ground_truth["answer"], "reason": "verified"})

    class _DummyTrace:
        def __init__(self, reply: str) -> None:
            self.last_reply = reply
            self.is_truncated = False
            self.num_output_tokens = 16
            self.metrics: dict = {}
            self.rewards: dict = {}

        def record_metric(self, k: str, v) -> None:
            self.metrics[k] = v

        def record_metrics(self, d: dict) -> None:
            self.metrics.update(d)

        def record_reward(self, k: str, v, w: float) -> None:
            self.rewards[k] = (v, w)

    tr_ok = _DummyTrace(f"<think>checking</think>\n{gold_json}")
    asyncio.run(t0.score(tr_ok))
    assert tr_ok.rewards["exact_verified_reward"] == (1.0, 1.0)
    assert tr_ok.metrics["valid_json"] == 1.0
    assert tr_ok.metrics["bad_stop"] == 0.0
    assert tr_ok.metrics[f"exact_{t0.data.family}"] == 1.0

    tr_bs = _DummyTrace('{"answer": "ABSTAIN", "reason": "unsure"}')
    asyncio.run(t0.score(tr_bs))
    assert tr_bs.rewards["exact_verified_reward"] == (0.0, 1.0)
    assert tr_bs.metrics["bad_stop"] == 1.0
