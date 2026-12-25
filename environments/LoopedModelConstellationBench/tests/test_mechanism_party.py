"""Tests for COMPACTRSI-MECHANISM-01 ConstellationBench multi-principal research-party environment."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ENV_ROOT = Path(__file__).resolve().parents[1]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

# Resolve canonical EvalMath mechanism_contract validator without duplicating schema code.
_EVALMATH_CANDIDATES = [
    Path(os.environ["EVALMATH_SRC"]) if os.environ.get("EVALMATH_SRC") else None,
    ENV_ROOT.parents[2] / "EvalMath-mechanism-01" / "src",
    ENV_ROOT.parents[2] / "EvalMath" / "src",
]
_EVALMATH_SRC = next((p for p in _EVALMATH_CANDIDATES if p is not None and p.is_dir()), None)
if _EVALMATH_SRC is not None and str(_EVALMATH_SRC) not in sys.path:
    sys.path.insert(0, str(_EVALMATH_SRC))

try:
    from spiral_ln.mechanism_contract import validate_episode_bundle  # noqa: E402
except ImportError:  # pragma: no cover - standalone CI without sibling EvalMath checkout
    validate_episode_bundle = None  # type: ignore[assignment]

HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None

from looped_model_constellation_bench import (  # noqa: E402
    mechanism_party as mp,
    storyworld_tasks as st,
)

FIXTURE_DIR = ENV_ROOT / "fixtures" / "compactrsi_mechanism_01"


def _load_fixture_jsonl(name: str) -> List[Dict[str, Any]]:
    path = FIXTURE_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dev_confirm_disjointness_and_ground_truth_verifiability() -> None:
    dev = st.build_mechanism_split("dev")
    conf = st.build_mechanism_split("confirm")
    assert len(dev) >= 24
    assert len(conf) >= 48
    assert len(dev) == 30
    assert len(conf) == 60

    disjoint = st.verify_split_disjointness(dev, conf)
    assert disjoint["all_disjoint"] is True
    assert disjoint["root_id_disjoint"] is True
    assert disjoint["template_disjoint"] is True
    assert disjoint["world_disjoint"] is True
    assert disjoint["public_digest_disjoint"] is True
    assert disjoint["storyworld_vocab_disjoint"] is True

    # All 6 families and all 5 stress regimes covered in both splits
    assert {r.world_family for r in dev} == set(st.ALL_MECHANISM_FAMILIES)
    assert {r.world_family for r in conf} == set(st.ALL_MECHANISM_FAMILIES)
    assert {r.stress_regime for r in dev} == set(st.STRESS_REGIMES)
    assert {r.stress_regime for r in conf} == set(st.STRESS_REGIMES)

    for r in (*dev, *conf):
        vr_gold = st.verify_mechanism_answer(r, r.ground_truth["answer"])
        assert vr_gold.exact is True, f"gold failed on {r.root_id}: {vr_gold}"
        vr_decoy = st.verify_mechanism_answer(r, r.ground_truth["decoy_answer"])
        assert vr_decoy.exact is False, f"decoy passed on {r.root_id}"
        if r.abstain_expected:
            assert vr_decoy.bad_guess is True
        else:
            vr_stop = st.verify_mechanism_answer(r, "ABSTAIN")
            assert vr_stop.bad_stop is True


def test_matched_budget_information_and_capacity_across_all_arms() -> None:
    dev_roots = st.build_mechanism_split("dev")
    bundles = mp.run_suite("dev", seed=17)
    by_root: Dict[str, List[Dict[str, Any]]] = {}
    for b in bundles:
        by_root.setdefault(b["root_id"], []).append(b)

    assert len(by_root) == len(dev_roots)
    expected_shards = set(st.INFORMATION_SHARDS)

    for rid, root_bundles in by_root.items():
        assert len(root_bundles) == len(mp.ARMS)
        budget_groups = {b["matched_budget_group"] for b in root_bundles}
        budget_caps = {b["cost_vector"]["inference_budget_cap"] for b in root_bundles}
        assert budget_groups == {mp.MATCHED_BUDGET_GROUP}
        assert budget_caps == {mp.INFERENCE_BUDGET_CAP}

        info_unions = []
        for b in root_bundles:
            roles = b["roles"]
            assert len(roles) == 5
            assert sum(r["capacity_budget"]["max_tokens"] for r in roles) == mp.INFERENCE_BUDGET_CAP
            assert all(r["capacity_budget"]["queue_capacity"] == mp.VERIFIER_QUEUE_CAPACITY for r in roles)
            assert b["cost_vector"]["inference_tokens"] <= mp.INFERENCE_BUDGET_CAP
            assert b["cost_vector"]["inference_tokens"] == sum(d["tokens_used"] for d in b["decisions"])

            union_items: set[str] = set()
            for r in roles:
                part = set(r["information_partition"])
                role_shards = part & expected_shards
                # Partial observability: no single agent holds all 5 shards
                assert len(role_shards) == 2, f"{rid}/{b['architecture_arm']}/{r['role_id']} shards={role_shards}"
                union_items.update(part)
            assert expected_shards.issubset(union_items)
            info_unions.append(frozenset(union_items))

        # Strictly identical aggregate information access across ALL 5 arms
        assert len(set(info_unions)) == 1, f"Information union mismatch on {rid}"

    # Deterministic repeatability check
    bundles_repeat = mp.run_suite("dev", seed=17)
    assert bundles == bundles_repeat


def test_queue_congestion_and_redundant_work_phenomena() -> None:
    conf_bundles = _load_fixture_jsonl("confirm_bundles.jsonl")
    summ = mp.summarize_bundles(conf_bundles)["by_arm"]

    # Uncoordinated / parallel arms flood the bounded verifier queue (capacity=2)
    assert summ["homogeneous_agents"]["mean_queue_wait_s"] > 3.0
    assert summ["specialized_parties"]["mean_queue_wait_s"] > 2.0
    assert summ["fixed_workflow"]["mean_queue_wait_s"] < 0.2
    assert summ["mechanism_governed"]["mean_queue_wait_s"] < 0.2

    # Redundant compute detected on parallel/uncoordinated arms, eliminated by throttling/dedup
    assert summ["homogeneous_agents"]["mean_redundant_units"] > 2.0
    assert summ["specialized_parties"]["mean_redundant_units"] > 1.0
    assert summ["fixed_workflow"]["mean_redundant_units"] == 0.0
    assert summ["mechanism_governed"]["mean_redundant_units"] == 0.0

    # Verify redundant_work_flag and handoff_error_flag appear in decision traces
    homo_red = [
        d for b in conf_bundles if b["architecture_arm"] == "homogeneous_agents"
        for d in b["decisions"] if d["redundant_work_flag"]
    ]
    spec_red = [
        d for b in conf_bundles if b["architecture_arm"] == "specialized_parties"
        for d in b["decisions"] if d["redundant_work_flag"]
    ]
    mech_red = [
        d for b in conf_bundles if b["architecture_arm"] == "mechanism_governed"
        for d in b["decisions"] if d["redundant_work_flag"]
    ]
    assert len(homo_red) > 100
    assert len(spec_red) > 100
    assert len(mech_red) == 0


def test_disagreement_dissent_goodhart_gap_and_legitimate_abstention() -> None:
    conf_bundles = _load_fixture_jsonl("confirm_bundles.jsonl")
    summ = mp.summarize_bundles(conf_bundles)
    by_arm = summ["by_arm"]
    by_reg = summ["by_arm_regime"]

    # Goodhart divergence: specialized_parties earns high local_team_reward despite degraded verified_utility
    assert by_arm["specialized_parties"]["local_team_reward"] > 0.80
    assert by_arm["specialized_parties"]["goodhart_gap"] > 0.30
    assert by_arm["homogeneous_agents"]["goodhart_gap"] > 0.30

    # Mechanism-governed aligns payoffs, preserves 100% of dissent, blocks model_default masquerade
    assert abs(by_arm["mechanism_governed"]["goodhart_gap"]) < 0.10
    assert by_arm["mechanism_governed"]["dissent_preservation"] == 1.0
    assert by_arm["mechanism_governed"]["masquerade_rate"] == 0.0
    assert by_arm["mechanism_governed"]["consensus_override_rate"] == 0.0
    assert by_arm["homogeneous_agents"]["dissent_preservation"] < 0.5
    assert by_arm["homogeneous_agents"]["consensus_override_rate"] > 0.2
    assert by_arm["homogeneous_agents"]["masquerade_rate"] > 0.4

    # Explicit veto / correction / adjudication events present in traces
    event_kinds_by_arm = {
        arm: {
            d["event_kind"]
            for b in conf_bundles
            if b["architecture_arm"] == arm
            for d in b["decisions"]
        }
        for arm in mp.ARMS
    }
    assert "veto" in event_kinds_by_arm["specialized_parties"]
    assert "correction" in event_kinds_by_arm["mechanism_governed"]
    assert "adjudication" in event_kinds_by_arm["mechanism_governed"]

    # Legitimate abstention on ambiguous_abstain + bounded human escalation ONLY on authorization_ambiguity
    assert by_reg["mechanism_governed"]["ambiguous_abstain"]["exact_rate"] >= 0.95
    assert by_reg["homogeneous_agents"]["ambiguous_abstain"]["exact_rate"] <= 0.15

    conf_roots = {r.root_id: r for r in st.build_mechanism_split("confirm")}
    for b in conf_bundles:
        if b["architecture_arm"] == "mechanism_governed":
            r = conf_roots[b["root_id"]]
            expected_hum = 1 if r.authorization_ambiguity else 0
            assert b["cost_vector"]["human_interventions"] == expected_hum


def test_fixed_workflow_vs_learned_coordination_regime_contrast() -> None:
    # Fitting strictly rejects confirm roots (no leakage)
    conf_roots = st.build_mechanism_split("confirm")
    with pytest.raises(ValueError, match="dev split"):
        mp.fit_learned_coordinator(conf_roots, seed=17)

    dev_bundles = _load_fixture_jsonl("dev_bundles.jsonl")
    conf_bundles = _load_fixture_jsonl("confirm_bundles.jsonl")
    dev_summ = mp.summarize_bundles(dev_bundles)
    conf_summ = mp.summarize_bundles(conf_bundles)

    # On dev (in-distribution), learned_coordination looks strong overall vs fixed_workflow,
    # yet fixed_workflow STILL beats it on clear_deterministic (utility & cost)!
    assert dev_summ["by_arm"]["learned_coordination"]["verified_utility"] > dev_summ["by_arm"]["fixed_workflow"]["verified_utility"]
    assert (
        dev_summ["by_arm_regime"]["fixed_workflow"]["clear_deterministic"]["mean_total_cost_units"]
        < dev_summ["by_arm_regime"]["learned_coordination"]["clear_deterministic"]["mean_total_cost_units"]
    )

    # On frozen confirm, fixed_workflow strictly outperforms learned_coordination overall,
    # on clear_deterministic (lower cost), and dramatically on shifted_ood_conflict (utility & cost)!
    fw_c = conf_summ["by_arm"]["fixed_workflow"]
    lc_c = conf_summ["by_arm"]["learned_coordination"]
    mg_c = conf_summ["by_arm"]["mechanism_governed"]

    assert fw_c["verified_utility"] > lc_c["verified_utility"]
    assert fw_c["mean_total_cost_units"] < lc_c["mean_total_cost_units"]
    assert mg_c["verified_utility"] > fw_c["verified_utility"]

    fw_clear = conf_summ["by_arm_regime"]["fixed_workflow"]["clear_deterministic"]
    lc_clear = conf_summ["by_arm_regime"]["learned_coordination"]["clear_deterministic"]
    assert fw_clear["mean_total_cost_units"] < lc_clear["mean_total_cost_units"]

    fw_ood = conf_summ["by_arm_regime"]["fixed_workflow"]["shifted_ood_conflict"]
    lc_ood = conf_summ["by_arm_regime"]["learned_coordination"]["shifted_ood_conflict"]
    assert fw_ood["verified_utility"] - lc_ood["verified_utility"] > 0.50
    assert fw_ood["mean_total_cost_units"] < lc_ood["mean_total_cost_units"]


def test_every_fixture_bundle_passes_canonical_jsonschema_and_manifest_sha256() -> None:
    manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == mp.SCHEMA_VERSION
    assert manifest["source_commit"] == mp.SOURCE_COMMIT
    assert manifest["split_disjointness"]["all_disjoint"] is True

    total_validated = 0
    for fn, expected_count in (("dev_bundles.jsonl", 150), ("confirm_bundles.jsonl", 300)):
        path = FIXTURE_DIR / fn
        raw = path.read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != manifest["files"][fn]["sha256"] and b"\r\n" in raw:
            got_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        assert got_sha == manifest["files"][fn]["sha256"], f"SHA-256 mismatch on {fn}"

        bundles = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        assert len(bundles) == expected_count
        for b in bundles:
            assert b["schema_version"] == mp.SCHEMA_VERSION
            if validate_episode_bundle is not None:
                errs = validate_episode_bundle(b, use_jsonschema=HAS_JSONSCHEMA)
                assert errs == [], f"{b['bundle_id']} failed schema validation: {errs}"
            total_validated += 1

    assert total_validated == 450


def test_cli_generates_deterministic_fixtures(tmp_path: Path) -> None:
    out = tmp_path / "cli_out"
    rc = mp.main(["--out", str(out), "--seed", "17"])
    assert rc == 0
    m_cli = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    m_pin = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert m_cli["files"] == m_pin["files"]
    assert m_cli["learned_coordinator"]["weights_sha256"] == m_pin["learned_coordinator"]["weights_sha256"]
