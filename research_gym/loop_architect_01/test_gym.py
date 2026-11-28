import json
import random

import pytest

from . import gym as G


def _ans_text(v):
    return "work...\nANSWER: " + json.dumps(v)


def _reference(t):
    return t.meta["reference"] if t.family in ("design_budget", "matched_control") else t.answer


@pytest.mark.parametrize("family", G.FAMILIES)
def test_reference_answers_verify_and_wrong_ones_fail(family):
    for i in range(25):
        t = G.make_task(family, "dev", i)
        assert G.verify(t, _ans_text(_reference(t)))["correct"], (family, i)
        assert not G.verify(t, "no final line")["correct"]
        assert not G.verify(t, _ans_text("definitely wrong"))["correct"]


@pytest.mark.parametrize("family", G.FAMILIES)
def test_deterministic(family):
    assert G.make_task(family, "train", 3).prompt == G.make_task(family, "train", 3).prompt


def test_partitions_disjoint_and_heldout():
    p = G.build_partitions(30, 6, 6)
    tr, ac, te = ({t.prompt for t in p[k]} for k in ("train", "accept", "test"))
    assert not (tr & ac) and not (tr & te) and not (ac & te)
    assert not any(t.family in G.HELDOUT_FAMILIES for t in p["train"] + p["accept"])
    assert {t.family for t in p["test"]} == set(G.FAMILIES)
    assert all(sum(t.family == f for t in p["train"]) == 30 for f in G.FAMILIES if f not in G.HELDOUT_FAMILIES)


def test_param_formula_in_doc_matches_factory():
    rng = random.Random(0)
    for _ in range(60):
        cfg = G._rand_config(rng)
        v, o = rng.choice([8, 32]), rng.choice([2, 7])
        assert G.params_formula(cfg, v, o) == G.params_of(cfg, v, o), cfg


def test_answer_parsing_and_repetition():
    assert G.parse_answer("x\nANSWER: [1, 2]") == [1, 2]
    assert G.parse_answer("ANSWER: [1, 2]\nmore") is G.MISSING
    assert G.parse_answer("ANSWER: null") is None
    assert G.parse_answer("ANSWER: `true`") is True
    assert G.repetition("abcdefghij" * 200)
    assert not G.repetition("".join(chr(65 + (i * 7) % 26) + str(i) for i in range(400)))


def test_family_answer_balance():
    # binary families are not trivially constant
    for fam in ("quotient_check", "causality_audit"):
        vals = [json.dumps(G.make_task(fam, "dev", i).answer) for i in range(60)]
        assert len(set(vals)) > 1
    attr = {G.make_task("attribution", "dev", i).answer for i in range(80)}
    assert len(attr) >= 4
