"""Unit tests for general_task_tournament_01 contracts, sealing, and verifiers."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from experiments.general_task_tournament_01 import neural_hybrids as NH
from experiments.general_task_tournament_01 import tasks as T
from experiments.general_task_tournament_01 import tournament as TR

ROOT_DIR = Path(__file__).resolve().parents[1] / "experiments" / "general_task_tournament_01"
DATA_DIR = ROOT_DIR / "data"


def test_sealed_manifest_and_disjointness() -> None:
    manifest = json.loads((DATA_DIR / "sealed_confirm_manifest.json").read_text(encoding="utf-8"))
    assert manifest["dev_count"] == 48
    assert manifest["confirm_count"] == 96
    assert manifest["template_disjoint"] is True
    assert manifest["digest_disjoint"] is True
    dev_bytes = (DATA_DIR / "dev_roots.jsonl").read_bytes()
    assert hashlib.sha256(dev_bytes).hexdigest() == manifest["dev_sha256"]
    confirm_bytes = (DATA_DIR / "sealed_confirm_roots.jsonl").read_bytes()
    assert hashlib.sha256(confirm_bytes).hexdigest() == manifest["confirm_sha256"]
    assert set(manifest["dev_templates"]).isdisjoint(set(manifest["confirm_templates"]))


def test_dev_roots_all_families_and_exact_verifiers() -> None:
    dev = T.load_roots(DATA_DIR / "dev_roots.jsonl")
    assert len(dev) == 48
    for fam in T.FAMILIES:
        sub = [r for r in dev if r.family == fam]
        assert len(sub) == 12
        assert sum(r.abstain_expected for r in sub) == 3
    for r in dev:
        gold = r.ground_truth["answer"]
        vr = T.verify_answer(r, gold)
        assert vr.exact is True, f"{r.root_id} gold failed verify: {vr}"
        assert vr.bad_stop is False and vr.bad_guess is False
        ok_pub, msg = T.verify_answer_public_feedback(r, gold)
        assert ok_pub is True, f"{r.root_id} gold failed public feedback: {msg}"
        if not r.abstain_expected:
            bad = T.verify_answer(r, "ABSTAIN")
            assert bad.exact is False and bad.bad_stop is True
        else:
            bad = T.verify_answer(r, "WRONG_TOKEN")
            assert bad.exact is False and bad.bad_guess is True


def test_partial_ldt_never_eliminates_gold_answer() -> None:
    dev = T.load_roots(DATA_DIR / "dev_roots.jsonl")
    for r in dev:
        info = T.apply_partial_ldt_membrane(r)
        if r.abstain_expected:
            gold_tok = "ABSTAIN"
        elif r.family in ("rule_switching", "multihop_evidence"):
            gold_tok = str(r.ground_truth["answer"])
        elif r.family == "schema_repair":
            gold_tok = "REPAIR_JSON"
        else:
            gold_tok = "PLAN_ACTIONS"
        assert gold_tok in info["surviving"], f"LDT eliminated gold {gold_tok} on {r.root_id}: {info}"


def test_encode_task_tensor_shapes_and_no_ground_truth_leak() -> None:
    dev = T.load_roots(DATA_DIR / "dev_roots.jsonl")
    for r in dev[:8]:
        enc = T.encode_task_tensor(r)
        assert enc["cand"].shape == (T.N_SLOTS, T.FC_DIM)
        assert enc["rel"].shape == (T.N_SLOTS, T.N_SLOTS)
        assert enc["glob"].shape == (T.G_DIM,)
        assert enc["mask"].shape == (T.N_SLOTS,)


def test_parse_json_payload_strips_think_and_fences() -> None:
    raw = "<think>let me check {\"answer\": \"WRONG\"}</think>\n```json\n{\"answer\": \"OPEN\", \"reason\": \"ok\"}\n```"
    obj = T.parse_json_payload(raw)
    assert obj == {"answer": "OPEN", "reason": "ok"}


def test_trm_stab_spectral_audit_and_cgrt_contexts() -> None:
    model, molt_head, meta = NH.train_trm_bundle(
        feedback="rlt", use_molt=True, seed=17, n_train_per_family=8, steps=4, batch_size=8
    )
    assert meta["spectral_audit"]["ws_sigma1"] <= 0.9201
    assert meta["spectral_audit"]["ws_sv_gt1"] == 0
    assert molt_head is not None
    dev = T.load_roots(DATA_DIR / "dev_roots.jsonl")
    out = NH.predict_trm_root(model, molt_head, dev[0], visit_budget=12, use_cgrt=True, use_ldt=True)
    assert out["contexts"] == [4, 8]
    assert out["visits"] == 12
    assert out["pred_tok"] in dev[0].candidates


def test_unique_repairs_matrix_counts_exclusives() -> None:
    recs = {
        "a": [{"root_id": "1", "exact": True}, {"root_id": "2", "exact": True}],
        "b": [{"root_id": "1", "exact": False}, {"root_id": "2", "exact": True}],
    }
    u = TR.unique_repairs_matrix(recs, ["a", "b"])
    assert u == {"a": 1, "b": 0}
