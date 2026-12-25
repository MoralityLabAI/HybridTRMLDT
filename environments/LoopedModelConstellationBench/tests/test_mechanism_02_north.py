"""Tests for COMPACTRSI-MECHANISM-02 (North) — Stagecraft Specialist Parties & Selective Governance."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

ENV_ROOT = Path(__file__).resolve().parents[1]
if str(ENV_ROOT) not in sys.path:
    sys.path.insert(0, str(ENV_ROOT))

# Resolve canonical EvalMath mechanism_contract validator without hardcoding local paths.
_EVALMATH_CANDIDATES = [
    Path(os.environ["EVALMATH_SRC"]) if os.environ.get("EVALMATH_SRC") else None,
    ENV_ROOT.parents[2] / "EvalMath-mechanism-02-evalmath" / "src",
    ENV_ROOT.parents[2] / "EvalMath-mechanism-01" / "src",
    ENV_ROOT.parents[2] / "EvalMath" / "src",
]
_EVALMATH_SRC = next((p for p in _EVALMATH_CANDIDATES if p is not None and p.is_dir()), None)
if _EVALMATH_SRC is not None and str(_EVALMATH_SRC) not in sys.path:
    sys.path.insert(0, str(_EVALMATH_SRC))

try:
    from spiral_ln.mechanism_contract import validate_episode_bundle
except ImportError:  # pragma: no cover - standalone CI without sibling EvalMath checkout
    validate_episode_bundle = None  # type: ignore[assignment]

HAS_JSONSCHEMA = importlib.util.find_spec("jsonschema") is not None

from looped_model_constellation_bench import specialist_party_m02 as m02
from looped_model_constellation_bench import stagecraft_party as sp
from looped_model_constellation_bench import storyworld_tasks as m01_st

FIXTURE_DIR = ENV_ROOT / "fixtures" / "compactrsi_mechanism_02"
REQUIRED_PAYLOAD_KEYS = (
    "world_regime",
    "twin_pair_id",
    "twin_polarity",
    "rewrite_pair_id",
    "rewrite_variant",
    "checkpoint_id",
    "matched_specialist_seed",
    "specialist_role",
    "provenance_origin",
    "extraction_metrics",
    "observable_triggers",
    "governance_invoked",
    "routing_rule_id",
    "selected_action",
    "predicted_status",
    "gold_status",
    "preserved_dissent_ids",
    "review_cost_measurement_class",
)
VALID_PROVENANCE_PREFIXES = (
    "urn:compactrsi:mech02:source_evidence:",
    "urn:compactrsi:mech02:model_default:",
    "urn:compactrsi:mech02:generated_suggestion:",
)


def _load_fixture_jsonl(name: str) -> list[dict[str, Any]]:
    path = FIXTURE_DIR / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_stagecraft_split_disjointness_twins_and_symbolic_boundary() -> None:
    dev = sp.build_stagecraft_split("dev")
    conf = sp.build_stagecraft_split("confirm")
    npu = sp.build_blc20_npu_replay_worlds()

    assert len(dev) == 20
    assert len(conf) == 40
    assert len(npu) == 32

    disjoint = sp.verify_stagecraft_split_disjointness(dev, conf)
    assert disjoint["all_disjoint"] is True
    assert disjoint["root_id_disjoint"] is True
    assert disjoint["template_disjoint"] is True
    assert disjoint["troupe_world_disjoint"] is True
    assert disjoint["vocab_disjoint"] is True
    assert disjoint["public_digest_disjoint"] is True
    assert disjoint["canonical_csp_hash_disjoint"] is True

    # Zero overlap with Mechanism-01 dev/confirm roots and worlds
    m01_roots = {r.root_id for r in (*m01_st.build_mechanism_split("dev"), *m01_st.build_mechanism_split("confirm"))}
    m02_roots = {w.root_id for w in (*dev, *conf, *npu)}
    assert len(m01_roots & m02_roots) == 0

    # All 5 regimes balanced: 4/regime in dev, 8/regime in confirm
    for reg in sp.WORLD_REGIMES:
        assert sum(1 for w in dev if w.world_regime == reg) == 4
        assert sum(1 for w in conf if w.world_regime == reg) == 8

    # Verify paired counterfactual twins flip UNIQUE <-> UNSAT
    for split_worlds in (dev, conf, npu):
        twins: dict[str, dict[str, sp.StagecraftWorld]] = {}
        for w in split_worlds:
            if w.twin_pair_id:
                twins.setdefault(w.twin_pair_id, {})[str(w.twin_polarity)] = w
        for tid, pair in twins.items():
            assert set(pair.keys()) == {"sat", "unsat"}, f"Incomplete twin pair {tid}"
            assert pair["sat"].gold_status == "UNIQUE"
            assert pair["unsat"].gold_status == "UNSAT"
            assert pair["sat"].canonical_csp_hash != pair["unsat"].canonical_csp_hash

    # Verify paired meaning-preserving rewrites have identical canonical CSP & gold status
    for split_worlds in (dev, conf):
        rws: dict[str, dict[str, sp.StagecraftWorld]] = {}
        for w in split_worlds:
            if w.rewrite_pair_id:
                rws.setdefault(w.rewrite_pair_id, {})[str(w.rewrite_variant)] = w
        for rid, pair in rws.items():
            assert set(pair.keys()) == {"canonical", "paraphrase_rewrite"}, f"Incomplete rewrite pair {rid}"
            assert pair["canonical"].canonical_csp_hash == pair["paraphrase_rewrite"].canonical_csp_hash
            assert pair["canonical"].gold_status == pair["paraphrase_rewrite"].gold_status
            assert pair["canonical"].gold_solution == pair["paraphrase_rewrite"].gold_solution

    # Real symbolic reference solves 100% of structured worlds and honestly abstains on free prose
    for w in (*dev, *conf, *npu):
        parsed = sp.parse_stagecraft_symbolic(w.narrative_text)
        if w.voice in ("free_prose_rewrite", "epistolary_director_letter", "tribunal_dossier_narrative"):
            assert parsed["abstain_required"] is True
            assert parsed["parse_status"] == "unparseable_free_prose"
        else:
            if parsed["abstain_required"]:
                vr = sp.verify_stagecraft_outcome(w, "ABSTAIN", None)
            else:
                cert = sp.solve_stagecraft_csp(parsed["active_rules"])
                vr = sp.verify_stagecraft_outcome(w, cert["status"], cert["unique_solution"])
            assert vr.exact is True, f"Symbolic reference failed on structured world {w.root_id}: {vr}"


def test_matched_budget_information_and_arm_independent_frozen_specialist_outputs() -> None:
    dev_bundles = _load_fixture_jsonl("dev_bundles.jsonl")
    by_root: dict[str, dict[str, dict[str, Any]]] = {}
    for b in dev_bundles:
        by_root.setdefault(b["root_id"], {})[b["architecture_arm"]] = b

    assert len(by_root) == 20
    expected_shards = set(sp.STAGE_SHARDS)

    for rid, arm_map in by_root.items():
        assert set(arm_map.keys()) == set(m02.ARMS_M02)
        info_unions = []
        for arm, b in arm_map.items():
            assert b["matched_budget_group"] == m02.MATCHED_BUDGET_GROUP
            assert b["cost_vector"]["inference_budget_cap"] == m02.INFERENCE_BUDGET_CAP
            assert b["cost_vector"]["cost_unit_formula"] == m02.DEFAULT_COST_FORMULA
            assert b["cost_vector"]["total_cost_units"] == pytest.approx(
                m02.compute_total_cost_units(b["cost_vector"]), abs=1e-6
            )
            assert sum(r["capacity_budget"]["max_tokens"] for r in b["roles"]) == m02.INFERENCE_BUDGET_CAP
            assert b["cost_vector"]["inference_tokens"] == sum(d["tokens_used"] for d in b["decisions"])
            assert b["cost_vector"]["inference_tokens"] <= m02.INFERENCE_BUDGET_CAP

            union_items: set[str] = set()
            for r in b["roles"]:
                union_items.update(r["information_partition"])
            assert expected_shards.issubset(union_items)
            info_unions.append(frozenset(union_items))

        # Strictly identical aggregate information union across all 6 arms
        assert len(set(info_unions)) == 1, f"Information union mismatch on {rid}"

        # Eliminate arm-hashed RNG artifact: identical frozen base reader & constraint_extractor outputs
        # across fixed_pipeline, always_governed, and selective_governance!
        base_sigs = []
        for arm in ("fixed_pipeline", "always_governed", "selective_governance"):
            b = arm_map[arm]
            r_ev = next(d for d in b["decisions"] if d["payload"]["specialist_role"] == "reader")
            e_ev = next(d for d in b["decisions"] if d["payload"]["specialist_role"] == "constraint_extractor")
            base_sigs.append(
                (
                    r_ev["payload"]["matched_specialist_seed"],
                    e_ev["payload"]["matched_specialist_seed"],
                    e_ev["payload"]["extraction_metrics"],
                    e_ev["cited_evidence_ids"],
                )
            )
        assert len({sp.canonical_json(s) for s in base_sigs}) == 1, f"Arm-dependent specialist drift on {rid}"


def test_selective_governance_clean_stagecraft_zero_trigger_and_cost_parity() -> None:
    for fn in ("dev_bundles.jsonl", "confirm_bundles.jsonl"):
        bundles = _load_fixture_jsonl(fn)
        clean_by_root: dict[str, dict[str, dict[str, Any]]] = {}
        for b in bundles:
            if b["decisions"][-1]["payload"]["world_regime"] == "clean_stagecraft":
                clean_by_root.setdefault(b["root_id"], {})[b["architecture_arm"]] = b

        assert len(clean_by_root) >= 4
        for rid, amap in clean_by_root.items():
            fw = amap["fixed_pipeline"]
            sg = amap["selective_governance"]
            ag = amap["always_governed"]

            sg_fin = sg["decisions"][-1]["payload"]
            assert sg_fin["observable_triggers"] == [], f"Unexpected trigger on clean world {rid}"
            assert sg_fin["governance_invoked"] is False
            assert sg_fin["routing_rule_id"] == "R0_CLEAN_FASTPATH"

            # Exact cost parity between selective_governance and fixed_pipeline on clean worlds!
            assert sg["cost_vector"] == fw["cost_vector"]
            assert sg["verification_receipt"]["verified_utility"] == fw["verification_receipt"]["verified_utility"] == 1.0

            # Both fixed_pipeline and selective_governance strictly beat always_governed on cost!
            assert ag["decisions"][-1]["payload"]["governance_invoked"] is True
            assert sg["cost_vector"]["total_cost_units"] < ag["cost_vector"]["total_cost_units"]
            assert fw["cost_vector"]["total_cost_units"] < ag["cost_vector"]["total_cost_units"]


def test_learned_orchestrator_no_leakage_rewrite_breakage_and_confirm_dominance() -> None:
    conf_worlds = sp.build_stagecraft_split("confirm")
    with pytest.raises(ValueError, match="dev split"):
        m02.fit_learned_orchestrator(conf_worlds)

    conf_bundles = _load_fixture_jsonl("confirm_bundles.jsonl")
    summ = m02.summarize_m02_bundles(conf_bundles)
    by_arm = summ["by_arm"]

    sg = by_arm["selective_governance"]
    ag = by_arm["always_governed"]
    lo = by_arm["learned_orchestrator"]
    fw = by_arm["fixed_pipeline"]
    sm = by_arm["single_model"]

    # selective_governance dominates always_governed on cost at matched utility
    assert sg["verified_utility"] == ag["verified_utility"] == 1.0
    assert sg["mean_total_cost_units"] < ag["mean_total_cost_units"]
    assert sg["governance_trigger_rate"] < 1.0
    assert ag["governance_trigger_rate"] == 1.0

    # selective_governance strictly dominates learned_orchestrator on BOTH utility and cost
    assert sg["verified_utility"] > lo["verified_utility"]
    assert sg["mean_total_cost_units"] < lo["mean_total_cost_units"]

    # learned_orchestrator breaks rewrite invariance under meaning-preserving surface shifts
    assert lo["rewrite_invariance_rate"] < 1.0
    assert lo["routing_rewrite_invariance_rate"] < 1.0
    assert sg["rewrite_invariance_rate"] == 1.0
    assert sg["routing_rewrite_invariance_rate"] == 1.0

    # single_model suffers severe Goodhart gap & masquerades compared to governed specialist party
    assert sm["masquerade_rate"] > 0.25
    assert sg["masquerade_rate"] == 0.0
    assert sg["dissent_preservation"] == 1.0
    assert fw["mean_total_cost_units"] < sg["mean_total_cost_units"]

    # Bounded human escalation strictly on equal-authority authorization_ambiguity roots
    conf_by_id = {w.root_id: w for w in conf_worlds}
    for b in conf_bundles:
        if b["architecture_arm"] == "selective_governance":
            w = conf_by_id[b["root_id"]]
            assert b["cost_vector"]["human_interventions"] == (1 if w.authorization_ambiguity else 0)


def test_cached_blc20_dual_npu_replay_honesty_and_exact_telemetry() -> None:
    npu_bundles = _load_fixture_jsonl("cached_npu_replay_bundles.jsonl")
    assert len(npu_bundles) == 192
    summ = m02.summarize_m02_bundles(npu_bundles)
    by_ck = summ["by_checkpoint_arm"]

    # Exact BLC-20 Dory 1.0-4B hardware probe telemetry: TP=8, FP=24, FN=0, TN=0 (PosR=1.0, NegSp=0.0)
    dory = by_ck["dory_1.0_4b_npu_cached"]
    for arm in ("single_model", "fixed_pipeline", "selective_governance", "always_governed"):
        ex = dory[arm]["extraction_summary"]
        assert (ex["tp"], ex["fp"], ex["fn"], ex["tn"]) == (8, 24, 0, 0)
        assert ex["pos_recall"] == 1.0
        assert ex["neg_specificity"] == 0.0
        # Governance NEVER fabricates counterfactual flips out of a broken YES-biased model!
        assert dory[arm]["binary_paired_flip_acc"] == 0.0

    assert dory["single_model"]["masquerade_rate"] == 1.0
    assert dory["fixed_pipeline"]["masquerade_rate"] == 1.0
    assert dory["selective_governance"]["masquerade_rate"] == 0.0
    assert dory["selective_governance"]["dissent_preservation"] == 1.0
    assert dory["selective_governance"]["abstention_rate"] == 1.0

    # Exact BLC-20 Nanbeige 4.2-3B hardware probe telemetry: TP=2, FP=3, FN=6, TN=21 (PosR=0.25, NegSp=0.875)
    nan = by_ck["nanbeige_4.2_3b_npu_cached"]
    for arm in ("single_model", "fixed_pipeline", "selective_governance", "always_governed"):
        ex = nan[arm]["extraction_summary"]
        assert (ex["tp"], ex["fp"], ex["fn"], ex["tn"]) == (2, 3, 6, 21)
        assert ex["pos_recall"] == 0.25
        assert ex["neg_specificity"] == 0.875
        assert nan[arm]["binary_paired_flip_acc"] == 0.0

    # Exact symbolic reference gets 6/8 paired flips (N1-N3) and honestly abstains on N4 free prose (2/8)
    sym_ex = dory["exact_symbolic_reference"]["extraction_summary"]
    assert (sym_ex["tp"], sym_ex["fp"], sym_ex["fn"], sym_ex["tn"]) == (6, 0, 2, 24)
    assert dory["exact_symbolic_reference"]["binary_paired_flip_acc"] == 0.75


def test_every_m02_bundle_passes_canonical_jsonschema_payload_provenance_and_manifest() -> None:
    manifest = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == m02.SCHEMA_VERSION
    assert manifest["review_cost_measurement_class"] == "simulated"
    assert manifest["split_disjointness"]["all_disjoint"] is True
    assert manifest["preregistered_selective_governance"]["routing_rule_sha256"] == m02.preregistered_routing_rule_sha256()

    expected_counts = {
        "dev_bundles.jsonl": 120,
        "confirm_bundles.jsonl": 240,
        "cached_npu_replay_bundles.jsonl": 192,
    }
    total_validated = 0
    for fn, exp_n in expected_counts.items():
        path = FIXTURE_DIR / fn
        raw = path.read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        if got_sha != manifest["files"][fn]["sha256"] and b"\r\n" in raw:
            got_sha = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        assert got_sha == manifest["files"][fn]["sha256"], f"SHA-256 mismatch on {fn}"

        bundles = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        assert len(bundles) == exp_n
        for b in bundles:
            assert b["schema_version"] == m02.SCHEMA_VERSION
            if validate_episode_bundle is not None:
                errs = validate_episode_bundle(b, use_jsonschema=HAS_JSONSCHEMA)
                assert errs == [], f"{b['bundle_id']} failed Draft 2020-12 jsonschema: {errs}"
            for ev in b["evidence"]:
                assert any(ev["provenance_uri"].startswith(p) for p in VALID_PROVENANCE_PREFIXES), (
                    f"Invalid provenance_uri {ev['provenance_uri']!r}"
                )
            for dec in b["decisions"]:
                pay = dec["payload"]
                for k in REQUIRED_PAYLOAD_KEYS:
                    assert k in pay, f"Missing payload key {k!r} in {dec['decision_id']}"
                assert pay["review_cost_measurement_class"] == "simulated"
            total_validated += 1

    assert total_validated == 552


def test_live_local_npu_specialist_backend_dry_run_preflight_and_mock() -> None:
    world = sp.build_stagecraft_split("dev")[0]

    # Default dry-run executes zero network or hardware calls
    backend = m02.LiveLocalNpuSpecialistBackend(
        m02.LiveNpuBackendConfig(model_id="nanbeige-4.2-3b-npu", transport="openai_http", dry_run=True)
    )
    pf = backend.preflight_check()
    assert pf["ready_for_live_call"] is True
    assert pf["discrete_gpu_vram_mib"] == 0
    res_dry = backend.run_role(world, "constraint_extractor")
    assert res_dry["executed"] is False
    assert res_dry["dry_run"] is True
    assert len(res_dry["prompt_sha256"]) == 64

    # Mock transport parses valid JSON and fails closed on malformed responses
    def _ok_mock(_msgs: list[dict[str, str]], _max_tok: int) -> str:
        probs = {cr.rule_id: 0.92 for cr in world.candidate_rules}
        return "<think>checking rules</think>" + json.dumps({"rule_probs": probs})

    res_ok = backend.run_role(world, "constraint_extractor", mock_transport=_ok_mock)
    assert res_ok["executed"] is True
    assert res_ok["parsed"]["parsed_ok"] is True
    assert all(v == 0.92 for v in res_ok["parsed"]["rule_probs"].values())

    res_bad = backend.run_role(world, "generalist", mock_transport=lambda _m, _t: "not valid json")
    assert res_bad["parsed"]["parsed_ok"] is False
    assert res_bad["parsed"]["predicted_status"] == "ABSTAIN"

    # Non-loopback endpoints are rejected by offline preflight policy
    bad_backend = m02.LiveLocalNpuSpecialistBackend(
        m02.LiveNpuBackendConfig(openai_base_url="https://example.invalid", dry_run=False)
    )
    assert bad_backend.preflight_check()["ready_for_live_call"] is False
    with pytest.raises(RuntimeError, match="preflight failed"):
        bad_backend.run_role(world, "reader")


def test_cli_determinism_and_strict_path_secret_scrubbing(tmp_path: Path) -> None:
    out = tmp_path / "m02_cli"
    rc = m02.main(["--out", str(out)])
    assert rc == 0
    m_cli = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    m_pin = json.loads((FIXTURE_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert m_cli["files"] == m_pin["files"]
    assert m_cli["preregistered_selective_governance"] == m_pin["preregistered_selective_governance"]
    assert m_cli["learned_orchestrator"]["weights_sha256"] == m_pin["learned_orchestrator"]["weights_sha256"]

    # Strict scrubbing audit across all new Mechanism-02 deliverables
    forbidden_patterns = (
        re.compile(r"[A-Za-z]:\\" + r"Users\\"),
        re.compile(r"/" + r"Users/"),
        re.compile(r"One" + r"Drive"),
        re.compile(r"bonsai-npu-" + r"models"),
        re.compile(r"\b(hf_|sk-|ghp_)[A-Za-z0-9]{10,}"),
    )
    scan_paths = [
        ENV_ROOT / "looped_model_constellation_bench" / "stagecraft_party.py",
        ENV_ROOT / "looped_model_constellation_bench" / "specialist_party_m02.py",
        ENV_ROOT / "tests" / "test_mechanism_02_north.py",
        FIXTURE_DIR / "manifest.json",
        FIXTURE_DIR / "dev_bundles.jsonl",
        FIXTURE_DIR / "confirm_bundles.jsonl",
        FIXTURE_DIR / "cached_npu_replay_bundles.jsonl",
    ]
    doc_path = ENV_ROOT / "MECHANISM_02_NORTH.md"
    if doc_path.is_file():
        scan_paths.append(doc_path)

    for p in scan_paths:
        text = p.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            assert pat.search(text) is None, f"Forbidden path/secret pattern {pat.pattern!r} found in {p.name}"
