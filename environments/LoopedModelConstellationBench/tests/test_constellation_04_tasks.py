"""Tests for CONSTELLATION-04 root-disjoint tasks, controls, and historical receipts."""
from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter
from pathlib import Path

import pytest

from looped_model_constellation_bench.constellation_04.historical_receipts import (
    EXPECTED_MECH03_TELEMETRY_SHA256,
    extract_forbidden_external_ids,
    load_historical_calibration_anchors,
    load_mech03_npu_replay_tasks,
)
from looped_model_constellation_bench.constellation_04.interfaces import (
    DOMAINS,
    FALSIFYING_CONTROLS,
    ROLE_IDS,
    TASK_REGIMES_BY_DOMAIN,
    sha256_text,
    verify_packet_span,
)
from looped_model_constellation_bench.constellation_04.tasks_and_controls import (
    build_constellation04_tasks,
    build_dev_and_confirm_suites,
    verify_suite_disjointness,
)

_EXPECTED_SURFACE_KEYS = {
    "has_corroboration_charter",
    "n_packets",
    "has_conflicting_status",
    "has_superseded_tag",
    "has_unverified_suggestion",
    "has_echo_hint",
    "has_truncation_trap",
    "is_cross_author_prose",
    "has_amendment_marker",
    "has_equal_authority_tie",
    "doc_len_bytes",
    "is_rewrite_or_swap",
    "base_difficulty",
    "query_tokens",
}

_FORBIDDEN_MECH02_03_NAMES = {
    "Amber Pact",
    "Ash Mandate",
    "Belfry Accord",
    "Cloister Bylaw",
    "Crimson Writ",
    "Crown Edict",
    "Gilded Canon",
    "Iron Charter",
    "Lantern Compact",
    "Marble Statute",
    "Obsidian Vow",
    "Salt Covenant",
    "Shadow Rubric",
    "Silver Concord",
    "Velvet Seal",
    "Vesper Ordinance",
    "Warden Blythe",
    "Warden Quince",
    "Sergeant Cole",
    "Sergeant Knox",
}


def _load_mech03_witness_counter():
    wc_path = (
        Path(__file__).resolve().parents[3]
        / "EvalMath-mechanism-03"
        / "experiments"
        / "compactrsi_mechanism_03"
        / "witness_counter.py"
    )
    if not wc_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("mech03_witness_counter_ro", wc_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_exact_suite_counts_and_regime_balance() -> None:
    dev, confirm = build_dev_and_confirm_suites()
    assert len(dev) == 36
    assert len(confirm) == 60

    for dom in DOMAINS:
        d_dom = [t for t in dev if t.domain == dom]
        c_dom = [t for t in confirm if t.domain == dom]
        assert len(d_dom) == 12
        assert len(c_dom) == 20

        d_reg = Counter(t.regime for t in d_dom)
        c_reg = Counter(t.regime for t in c_dom)
        assert set(d_reg.keys()) == set(TASK_REGIMES_BY_DOMAIN[dom])
        assert set(c_reg.keys()) == set(TASK_REGIMES_BY_DOMAIN[dom])
        assert all(v == 2 for v in d_reg.values())

        clean_r, hard_r = TASK_REGIMES_BY_DOMAIN[dom][0], TASK_REGIMES_BY_DOMAIN[dom][1]
        assert c_reg[clean_r] == 4
        assert c_reg[hard_r] == 4
        for ctrl in FALSIFYING_CONTROLS:
            assert c_reg[ctrl] == 3
            assert any(t.falsifying_control == ctrl for t in d_dom)
            assert any(t.falsifying_control == ctrl for t in c_dom)


def test_determinism_and_no_prior_vocab_reuse() -> None:
    dev1, conf1 = build_dev_and_confirm_suites(seed_tag="c04-v1")
    dev2, conf2 = build_dev_and_confirm_suites(seed_tag="c04-v1")
    assert [t.canonical_signature_sha256 for t in dev1] == [t.canonical_signature_sha256 for t in dev2]
    assert [t.canonical_signature_sha256 for t in conf1] == [t.canonical_signature_sha256 for t in conf2]

    for t in dev1 + conf1:
        for banned in _FORBIDDEN_MECH02_03_NAMES:
            assert banned not in t.document_text, f"Forbidden prior name {banned!r} in {t.root_id}"
            assert banned not in t.prompt, f"Forbidden prior name {banned!r} in prompt of {t.root_id}"


def test_disjointness_across_splits_and_external_reserves() -> None:
    dev, confirm = build_dev_and_confirm_suites()
    forbidden = extract_forbidden_external_ids()
    # Ensure key external manifests were actually discovered in this workspace
    assert len(forbidden["mech03_play_ids"]) == 64
    assert len(forbidden["mech03_quad_ids"]) == 16
    assert len(forbidden["blc17_sealed_world_ids"]) == 72
    assert len(forbidden["blc17_sealed_csp_sha256s"]) == 72
    assert len(forbidden["cb24_doc_root_ids"]) == 24
    assert len(forbidden["cb24_stagecraft_root_ids"]) == 16

    report = verify_suite_disjointness(dev, confirm, external_forbidden_ids=forbidden, strict=True)
    assert report["passed"] is True
    assert report["span_failures"] == 0
    assert report["doc_sha_failures"] == 0
    assert report["sealed_reserve_evaluated"] is False
    for k, v in report["dev_vs_confirm_overlaps"].items():
        assert v == [], f"dev/confirm overlap on {k}: {v}"
    for k, v in report["external_overlaps"].items():
        assert v == [], f"external overlap on {k}: {v}"

    # Verify strict=False catches injected external collision
    bad_forbidden = dict(forbidden)
    bad_forbidden["synthetic_collision"] = [confirm[0].root_id]
    bad_report = verify_suite_disjointness(dev, confirm, external_forbidden_ids=bad_forbidden, strict=False)
    assert bad_report["passed"] is False
    assert bad_report["external_overlaps"]["synthetic_collision"] == [confirm[0].root_id]


def test_all_packet_spans_and_doc_hashes_verify() -> None:
    dev, confirm = build_dev_and_confirm_suites()
    for t in dev + confirm:
        assert t.document_sha256 == sha256_text(t.document_text)
        assert len(t.evidence_packets) >= 2
        for ep in t.evidence_packets:
            assert verify_packet_span(t.document_text, ep) is True
            assert ep.quote == ep.source_text
            assert set(ep.authorized_roles).issubset(set(ROLE_IDS) | {"generalist"})
        assert set(t.surface_features.keys()) == _EXPECTED_SURFACE_KEYS
        for oracle_leak in ("gold_answer", "gold_abstain", "falsifying_control"):
            assert oracle_leak not in t.surface_features


def test_paired_invariance_groups_and_swap_slots() -> None:
    dev, confirm = build_dev_and_confirm_suites()
    for suite in (dev, confirm):
        by_pair: dict[str, list] = {}
        for t in suite:
            if t.pair_group_id:
                by_pair.setdefault(t.pair_group_id, []).append(t)
        assert len(by_pair) == 3  # 1 pair per domain in correlated_errors
        for pgid, items in by_pair.items():
            assert len(items) == 2
            assert items[0].gold_answer == items[1].gold_answer
            assert items[0].root_id != items[1].root_id
            assert items[0].document_sha256 != items[1].document_sha256
            assert items[0].surface_features["is_rewrite_or_swap"] is True
            assert items[1].surface_features["is_rewrite_or_swap"] is True
            if items[0].domain == "annotation":
                assert {x.variant_label for x in items} == {"swap_ab", "swap_ba"}
                assert items[0].gold_active_predicate["slot_order"] != items[1].gold_active_predicate["slot_order"]
            else:
                assert {x.variant_label for x in items} == {"orig", "rewrite"}


def test_stagecraft_charter_matches_mech03_witness_counter() -> None:
    dev, confirm = build_dev_and_confirm_suites()
    wc = _load_mech03_witness_counter()
    re_pivot = re.compile(
        r"Enacting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+"
        r"(?:strictly bars|forbids)\s+enacting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)",
        re.IGNORECASE,
    )
    re_charter = re.compile(
        r"Provisional Wardens\s*\(protocol mandates bind ONLY when BOTH concur\):\s*(.+?)\s+and\s+([^.]+)\."
    )
    re_trigger = re.compile(
        r"^\s*\*\s*Trigger:\s*Selecting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+"
        r"invokes the '([^']+)' protocol\.",
        re.MULTILINE,
    )
    re_dep = re.compile(
        r"^\s*\*\s*Mandate Deposition by\s+([^:]+):\s*Under the '([^']+)' protocol,\s*"
        r"variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+is strictly barred\.",
        re.MULTILINE,
    )

    n3_and_red = [
        t
        for t in dev + confirm
        if t.domain == "stagecraft" and t.regime in ("corroborated_charter_n3", "redundant_contributors")
    ]
    assert len(n3_and_red) == 11  # dev(2+2) + confirm(4+3)
    for t in n3_and_red:
        assert re_pivot.search(t.prompt) is not None
        assert re_charter.search(t.document_text) is not None
        assert re_trigger.search(t.document_text) is not None
        assert re_dep.search(t.document_text) is not None
        assert t.surface_features["has_corroboration_charter"] is True

        if wc is not None:
            res = wc.audit_corroboration_witness_count(t.document_text, t.prompt)
            assert res["applicable"] is True, f"Counter did not apply to {t.root_id}: {res}"
            assert res["provenance_verified"] is True
            assert res["status"] == t.gold_answer, f"{t.root_id}: counter={res['status']} gold={t.gold_answer}"
            if t.regime == "redundant_contributors":
                assert res["duplicate_authorized_depositions"] == 1
                assert res["distinct_authorized_wardens_count"] == 1
                assert t.gold_answer == "VOID"


def test_load_mech03_npu_replay_tasks() -> None:
    replay_tasks, meta = load_mech03_npu_replay_tasks()
    assert len(replay_tasks) == 64
    assert len({t.pair_group_id for t in replay_tasks}) == 16
    assert meta["n_plays"] == 64
    assert meta["n_quads"] == 16
    assert meta["telemetry_jsonl_sha256"] == EXPECTED_MECH03_TELEMETRY_SHA256
    assert meta["telemetry_sha256_verified"] is True
    assert meta["discrete_gpu_vram_mib"] == 0
    assert meta["blc17_sealed_reserve_evaluated"] is False

    meta_blob = json.dumps(meta)
    for forbidden_path_tok in ("C:\\", "C:/", "/Users/", "OneDrive"):
        assert forbidden_path_tok not in meta_blob

    for t in replay_tasks:
        assert t.split == "historical_replay"
        assert t.domain == "stagecraft"
        assert t.document_sha256 == sha256_text(t.document_text)
        assert t.historical_probes is not None
        assert t.historical_probes["model_id"] == "Nanbeige/Nanbeige4.2-3B-Q4_1-NPU"
        assert t.historical_probes["prefill_tokens"] > 0
        assert t.historical_probes["prefill_latency_ms"] > 0
        assert set(t.historical_probes["probes"].keys()) == {
            "crit_active",
            "cur_conflict",
            "cur_deadlock",
            "inv_ab",
            "inv_ba",
        }
        for ep in t.evidence_packets:
            assert verify_packet_span(t.document_text, ep) is True


def test_load_historical_calibration_anchors_scrubbed() -> None:
    anchors = load_historical_calibration_anchors()
    blob = json.dumps(anchors)
    for forbidden_path_tok in ("C:\\", "C:/", "c:\\", "D:\\", "/Users/", "OneDrive"):
        assert forbidden_path_tok not in blob

    assert anchors["blc17_sealed_reserve_evaluated"] is False
    assert anchors["mechanism_03"]["available"] is True
    assert anchors["cb24"]["available"] is True
    assert anchors["blc21"]["available"] is True
    assert anchors["agonist_04"]["available"] is True

    assert 0.0 <= anchors["mech03_n1_false_veto_rate"] <= 1.0
    assert anchors["mech03_n2_orig_rescue_rate"] == pytest.approx(1.0)
    assert anchors["mech03_n3_counter_exact_rate"] == pytest.approx(1.0)
    assert anchors["mech03_n4_joint_rate"] == pytest.approx(1.0)
    assert anchors["agonist04_fixed_vs_catalyst_delta"] == pytest.approx(0.5278, abs=1e-4)
    assert anchors["cb24_bm25_stagecraft_ms"] == pytest.approx(2.632, abs=1e-3)
    assert anchors["blc21"]["n4_deterministic_parsers_joint"] == 0.0


def test_build_invalid_split_raises() -> None:
    with pytest.raises(ValueError):
        build_constellation04_tasks(split="sealed")
