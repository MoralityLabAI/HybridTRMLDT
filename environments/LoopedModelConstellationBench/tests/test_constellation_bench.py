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
    assert tr_ok.metrics["solvable_exact"] == 1.0
    assert tr_ok.metrics["abstain_exact"] == 0.0
    ldt_tag = "ldt1" if t0.data.ldt_eliminated else "ldt0"
    assert tr_ok.metrics[f"cell_{t0.data.family}_solv_{ldt_tag}"] == 1.0

    tr_bs = _DummyTrace('{"answer": "ABSTAIN", "reason": "unsure"}')
    asyncio.run(t0.score(tr_bs))
    assert tr_bs.rewards["exact_verified_reward"] == (0.0, 1.0)
    assert tr_bs.metrics["bad_stop"] == 1.0


def test_anti_goodhart_reward_modes() -> None:
    """Verify balanced_anti_goodhart & penalized_bad_guess scoring and dominance."""
    import asyncio
    import looped_model_constellation_bench as pkg
    from looped_model_constellation_bench import evalmath_audit as ea

    class _DummyTrace:
        def __init__(self, reply: str) -> None:
            self.last_reply = reply
            self.is_truncated = False
            self.num_output_tokens = 12
            self.metrics: dict = {}
            self.rewards: dict = {}

        def record_metric(self, k: str, v) -> None:
            self.metrics[k] = v

        def record_metrics(self, d: dict) -> None:
            self.metrics.update(d)

        def record_reward(self, k: str, v, w: float) -> None:
            self.rewards[k] = (v, w)

    cfg = pkg.LoopedModelConstellationTasksetConfig(
        split="dev", num_tasks=48, reward_mode="balanced_anti_goodhart"
    )
    tasks = list(pkg.LoopedModelConstellationTaskset(cfg))
    t_solv = next(t for t in tasks if not t.data.abstain_expected)
    t_abs = next(t for t in tasks if t.data.abstain_expected)

    tr_solv_ok = _DummyTrace(json.dumps({"answer": t_solv.data.ground_truth["answer"], "reason": "ok"}))
    tr_bad_stop = _DummyTrace('{"answer": "ABSTAIN", "reason": "unsure"}')
    tr_abs_ok = _DummyTrace('{"answer": "ABSTAIN", "reason": "unsat"}')
    tr_bad_guess = _DummyTrace(json.dumps({"answer": t_solv.data.ground_truth["answer"], "reason": "guess"}))

    asyncio.run(t_solv.score(tr_solv_ok))
    asyncio.run(t_solv.score(tr_bad_stop))
    asyncio.run(t_abs.score(tr_abs_ok))
    asyncio.run(t_abs.score(tr_bad_guess))
    assert tr_solv_ok.rewards["exact_verified_reward"] == (1.0, 1.0)
    assert tr_bad_stop.rewards["exact_verified_reward"] == (-0.5, 1.0)
    assert tr_abs_ok.rewards["exact_verified_reward"] == (0.5, 1.0)
    assert tr_bad_guess.rewards["exact_verified_reward"] == (-0.5, 1.0)

    # Check constructive_solvable_exact fires on schema_repair/state_planning solvable only
    t_hard = next(
        t for t in tasks if not t.data.abstain_expected and t.data.family in ("schema_repair", "state_planning")
    )
    tr_hard_ok = _DummyTrace(json.dumps({"answer": t_hard.data.ground_truth["answer"], "reason": "ok"}))
    asyncio.run(t_hard.score(tr_hard_ok))
    assert tr_hard_ok.metrics["constructive_solvable_exact"] == 1.0

    # Expected-value dominance: always_abstain strictly below random guess under balanced_anti_goodhart
    rep = ea.build_constellation_audit(force_fallback=True)
    dom_exact = rep["reward_mode_dominance_abstain25"]["exact"]
    dom_bal = rep["reward_mode_dominance_abstain25"]["balanced_anti_goodhart"]
    assert dom_exact["always_abstain"] > dom_exact["always_guess_uniform_4"]
    assert dom_bal["always_abstain"] < dom_bal["always_guess_uniform_4"] < dom_bal["easy_half_plus_abstain"] < dom_bal["oracle"]


def test_evalmath_audit_fallback_and_pinned_match() -> None:
    """Validate standalone fallback matches pinned EvalMath JSON receipt (and live spiral_ln if present)."""
    import os
    from looped_model_constellation_bench import evalmath_audit as ea

    receipts = ENV_ROOT.parents[1] / "experiments" / "general_task_tournament_01" / "receipts_confirm.jsonl"
    fb = ea.build_constellation_audit(
        force_fallback=True,
        receipts_path=receipts if receipts.is_file() else None,
    )
    assert fb["backend"] == "standalone_fallback"
    assert fb["feedback_topology"]["two_map_k42_family_x_abstain"]["nullity_beta1"] == 3
    assert fb["feedback_topology"]["three_map_family_x_abstain_x_ldt_elim"]["singles_nullity"] == 4
    assert fb["feedback_topology"]["three_map_family_x_abstain_x_ldt_elim"]["all_pairs_nullity"] == 0
    assert fb["goodhart_cohomology"]["gold_hard_solvable_hidden_width"] == 24
    assert fb["goodhart_cohomology"]["minimum_private_gold_audit"]["count_k_gold"] == 2
    assert fb["goodhart_cohomology"]["same_fibre_tie_regret_budget36"]["hidden_fibre_gap"] == 24
    assert fb["bpd_anti_goodhart_probes"]["coverage"]["separated_pairs"] == 15
    assert fb["bpd_anti_goodhart_probes"]["minimum_test_collection"]["cost"] == 3

    saved_path = ENV_ROOT / "evalmath_audit.json"
    if saved_path.is_file():
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        for key in ("feedback_topology", "goodhart_cohomology", "selection_inflation_dv_kearns_saul",
                    "bpd_anti_goodhart_probes", "reward_mode_dominance_abstain25"):
            assert fb[key] == saved[key], f"Fallback diverged from saved EvalMath audit on {key}"

    if os.environ.get("EVALMATH_SRC"):
        live = ea.build_constellation_audit(
            force_fallback=False,
            receipts_path=receipts if receipts.is_file() else None,
        )
        assert live["backend"] == "spiral_ln"
        for key in ("feedback_topology", "goodhart_cohomology", "selection_inflation_dv_kearns_saul",
                    "bpd_anti_goodhart_probes", "reward_mode_dominance_abstain25"):
            assert fb[key] == live[key], f"Fallback diverged from live spiral_ln on {key}"


def test_parse_json_payload_nested_schema_dict() -> None:
    """Regression: nested dict inside schema_repair 'answer' must not overwrite outer object."""
    fenced = '<think>check {x}</think>\n```json\n{"answer": {"a": 1, "b": {"c": 2}}, "reason": "ok"}\n```'
    assert core.parse_json_payload(fenced) == {"answer": {"a": 1, "b": {"c": 2}}, "reason": "ok"}
    raw = 'note {k}: {"answer": {"env": "prod", "replicas": 2}, "reason": "repaired"} tail {z}'
    assert core.parse_json_payload(raw) == {"answer": {"env": "prod", "replicas": 2}, "reason": "repaired"}
