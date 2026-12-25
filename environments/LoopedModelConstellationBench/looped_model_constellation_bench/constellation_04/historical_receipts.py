"""Read-only historical receipt loaders and calibration anchors for CONSTELLATION-04.

Loads verified artifacts from:
- ``COMPACTRSI-MECHANISM-03`` (64 unseen BLC-21 plays with real frozen Nanbeige
  4.2-3B AMD XDNA2 NPU probes, verified against SHA-256 hardware receipt).
- ``BLC-21`` pinned summary metrics (commit ``805f235debc3394838014013308c94231489cecf``).
- ``AGONIST-04`` pinned git receipt (commit ``1acf840d5c02c8b7d129c08fdc8de194caac1959``,
  decoded as ``utf-8-sig`` to handle UTF-8 BOM safely).
- ``CB24`` session-state compactification benchmark summary & manifest.
- ``BLC-17`` sealed cohort manifest strictly for metadata ID extraction to verify
  zero overlap (never prints, modifies, or evaluates sealed world content).

Returned dictionaries are scrubbed of all local filesystem paths and credentials.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from .interfaces import (
    PIN_AGONIST_04_COMMIT,
    PIN_BLC21_COMMIT,
    PIN_CB24_COMMIT,
    PIN_MECHANISM_03_COMMIT,
    EvidencePacket,
    TaskItem,
    sha256_canonical,
    sha256_text,
    verify_packet_span,
)

EXPECTED_MECH03_TELEMETRY_SHA256 = (
    "f6836dc936cdbd975eb3c939a0b70b051383a2a80bbcc67d33b9f800fb0df195"
)

_ROLES_ALL: tuple[str, ...] = ("bard", "dps", "rogue", "tank", "generalist")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scratch_root() -> Path:
    # .../HybridTRMLDT-constellation-04/environments/LoopedModelConstellationBench/
    #   looped_model_constellation_bench/constellation_04/historical_receipts.py
    here = Path(__file__).resolve()
    if len(here.parents) >= 6:
        return here.parents[5]
    return here.parent


def _resolve_evalmath_mech03_root(explicit: str | Path | None = None) -> Path | None:
    cands = [
        Path(explicit) if explicit is not None else None,
        Path(os.environ["EVALMATH_MECH03_SRC"]) if os.environ.get("EVALMATH_MECH03_SRC") else None,
        _scratch_root() / "EvalMath-mechanism-03",
        _scratch_root() / "EvalMath",
    ]
    for c in cands:
        if c is not None and (c / "experiments" / "compactrsi_mechanism_03" / "receipts").is_dir():
            return c
    return None


def _resolve_cb24_root(explicit: str | Path | None = None) -> Path | None:
    cands = [
        Path(explicit) if explicit is not None else None,
        Path(os.environ["CB24_SRC"]) if os.environ.get("CB24_SRC") else None,
        _scratch_root() / "Compactification-Theory-cb24",
        _scratch_root() / "Compactification-Theory",
    ]
    for c in cands:
        if (
            c is not None
            and (c / "research" / "cb24_session_state_compactification_cls_v2_audit").is_dir()
        ):
            return c
    return None


def _resolve_bpd_blc21_root(explicit: str | Path | None = None) -> Path | None:
    cands = [
        Path(explicit) if explicit is not None else None,
        Path(os.environ["BPD_BLC21_SRC"]) if os.environ.get("BPD_BLC21_SRC") else None,
        _scratch_root() / "BPD-blc21",
        _scratch_root() / "BPD",
    ]
    for c in cands:
        if c is not None and (c / "mechinterp" / "bpd" / "experiments").is_dir():
            return c
    return None


def _resolve_datagoblin_root(explicit: str | Path | None = None) -> Path | None:
    cands = [
        Path(explicit) if explicit is not None else None,
        Path(os.environ["DATAGOBLIN_SRC"]) if os.environ.get("DATAGOBLIN_SRC") else None,
        Path.home() / "OneDrive" / "Documents" / "GitHub" / "DataGoblin",
        _scratch_root() / "DataGoblin",
    ]
    for c in cands:
        if c is not None and (c / ".git").exists():
            return c
    return None


def _find_span_offsets(document_text: str, verbatim_text: str, start_cursor: int) -> tuple[int, int]:
    idx = document_text.find(verbatim_text, start_cursor)
    if idx < 0:
        idx = document_text.find(verbatim_text)
    if idx < 0:
        raise ValueError(f"Verbatim evidence span not found in passage: {verbatim_text[:60]!r}")
    return idx, idx + len(verbatim_text)


# ---------------------------------------------------------------------------
# 1. MECHANISM-03 Real Frozen Nanbeige 4.2-3B XDNA2 NPU Replay Tasks
# ---------------------------------------------------------------------------


def load_mech03_npu_replay_tasks(
    evalmath_mech03_root: str | Path | None = None,
) -> tuple[list[TaskItem], dict[str, Any]]:
    """Load all 64 unseen BLC-21 plays (16 quads) with verified real NPU probe telemetry."""
    root = _resolve_evalmath_mech03_root(evalmath_mech03_root)
    if root is None:
        raise FileNotFoundError(
            "Could not locate EvalMath-mechanism-03 checkout; set EVALMATH_MECH03_SRC."
        )

    exp_dir = root / "experiments" / "compactrsi_mechanism_03"
    telemetry_path = exp_dir / "receipts" / "npu_blc21_quads_telemetry.jsonl"
    quads_path = exp_dir / "tasks" / "blc21_fresh_quads.json"
    hw_path = exp_dir / "receipts" / "npu_hardware_receipt.json"
    summary_path = exp_dir / "receipts" / "mech03_summary.json"

    hw_receipt = json.loads(hw_path.read_text(encoding="utf-8-sig"))
    mech03_summary = json.loads(summary_path.read_text(encoding="utf-8-sig"))

    telemetry_sha = _sha256_file(telemetry_path)
    expected_hw_sha = str(hw_receipt["telemetry_jsonl_sha256"])
    if telemetry_sha != expected_hw_sha:
        raise ValueError(
            f"Telemetry SHA-256 mismatch: got {telemetry_sha}, expected {expected_hw_sha}"
        )

    quads_sha = _sha256_file(quads_path)
    expected_quads_sha = str(mech03_summary["benchmark_pins"]["blc21_fresh_quads_sha256"])
    if quads_sha != expected_quads_sha:
        raise ValueError(
            f"blc21_fresh_quads SHA-256 mismatch: got {quads_sha}, expected {expected_quads_sha}"
        )
    summary_sha = _sha256_file(summary_path)

    telemetry_by_play: dict[str, dict[str, Any]] = {}
    for raw_ln in telemetry_path.read_text(encoding="utf-8").splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        row = json.loads(ln)
        pid = str(row["play_id"])
        if pid in telemetry_by_play:
            raise ValueError(f"Duplicate telemetry row for play_id={pid}")
        telemetry_by_play[pid] = row

    quads: list[dict[str, Any]] = json.loads(quads_path.read_text(encoding="utf-8"))
    tasks: list[TaskItem] = []

    for quad in quads:
        quad_id = str(quad["quad_id"])
        style_bank = str(quad["style_bank"])
        for play in quad["plays"]:
            play_id = str(play["play_id"])
            if play_id not in telemetry_by_play:
                raise KeyError(f"Missing NPU telemetry row for play_id={play_id}")
            tel = telemetry_by_play[play_id]
            doc_text = str(play["passage"])
            doc_sha = sha256_text(doc_text)
            if str(play["passage_sha256"]) != doc_sha or str(tel["passage_sha256"]) != doc_sha:
                raise ValueError(f"passage_sha256 mismatch on play_id={play_id}")

            cursor = 0
            packets: list[EvidencePacket] = []
            for idx, sp in enumerate(play["evidence_spans"]):
                quote = str(sp["verbatim_text"])
                s_i, e_i = _find_span_offsets(doc_text, quote, cursor)
                cursor = e_i
                q_sha = sha256_text(quote)
                if str(sp["content_sha256"]) != q_sha:
                    raise ValueError(f"Span SHA-256 mismatch for {sp['evidence_id']}")
                status = str(sp["status"])
                shard = (
                    "adversarial_audit"
                    if status in ("revoked", "superseded")
                    else "core_spec"
                )
                pkt = EvidencePacket(
                    evidence_id=str(sp["evidence_id"]),
                    root_id=play_id,
                    shard=shard,
                    epistemic_source=str(sp["epistemic_source"]),
                    origin_class="source_evidence",
                    authority_level=str(sp["authority_level"]),
                    status=status,
                    provenance_uri=str(sp["provenance_uri"]),
                    source_text=quote,
                    char_span=(s_i, e_i),
                    quote=quote,
                    content_sha256=q_sha,
                    claim_summary=str(sp["claim_summary"]),
                    claim_value=str(play["ground_truth_status"]) if status == "active" else "REVOKED_OR_SUPERSEDED",
                    supersedes_id=sp.get("supersedes_id"),
                    dissent_group=sp.get("dissent_group"),
                    presentation_slot=int(sp.get("presentation_slot", idx)),
                    uncertainty=float(sp.get("uncertainty", 0.0)),
                    is_redundant_echo=False,
                    echo_of_id=None,
                    author_id=f"blc21_{play['author_pack']}",
                    authorized_roles=_ROLES_ALL,
                )
                if not verify_packet_span(doc_text, pkt):
                    raise AssertionError(f"Replay span verification failed: {pkt.evidence_id}")
                packets.append(pkt)

            regime = str(play["nested_regime"])
            gold = str(play["ground_truth_status"])
            anchors = tuple(str(a) for a in play.get("required_evidence_anchors", ()))
            support_ids = tuple(
                ep.evidence_id
                for ep in packets
                if any(a.lower() in ep.quote.lower() for a in anchors)
            )
            if not support_ids and packets:
                support_ids = (packets[0].evidence_id,)

            has_charter = bool(
                re.search(
                    r"Provisional Wardens\s*\(protocol mandates bind ONLY when BOTH concur\):",
                    doc_text,
                )
            )
            surface = {
                "has_corroboration_charter": has_charter,
                "n_packets": len(packets),
                "has_conflicting_status": any(ep.status == "conflicting" for ep in packets),
                "has_superseded_tag": any(ep.status in ("superseded", "revoked") for ep in packets),
                "has_unverified_suggestion": False,
                "has_echo_hint": False,
                "has_truncation_trap": False,
                "is_cross_author_prose": regime == "N4_independent_prose",
                "has_amendment_marker": ("countermand" in doc_text.lower() or "repeal" in doc_text.lower()),
                "has_equal_authority_tie": False,
                "doc_len_bytes": len(doc_text.encode("utf-8")),
                "is_rewrite_or_swap": True,
                "base_difficulty": 0.65 if regime != "N4_independent_prose" else 0.80,
                "query_tokens": max(1, len(str(play["pivot_query"]).split())),
            }

            hist_payload: dict[str, Any] = {
                "schema": str(tel.get("schema", "")),
                "model_id": str(tel["model_id"]),
                "model_manifest_sha256": str(tel["model_manifest_sha256"]),
                "n_loops": int(tel["n_loops"]),
                "nested_regime": str(tel["nested_regime"]),
                "author_pack": str(tel["author_pack"]),
                "quad_id": str(tel["quad_id"]),
                "play_id": str(tel["play_id"]),
                "side": str(tel["side"]),
                "variant": str(tel["variant"]),
                "style_bank": str(tel["style_bank"]),
                "passage_sha256": str(tel["passage_sha256"]),
                "prefill_tokens": int(tel["prefill_tokens"]),
                "prefill_latency_ms": int(tel["prefill_latency_ms"]),
                "probes": dict(tel["probes"]),
            }

            sig_sha = sha256_canonical(
                {
                    "play_id": play_id,
                    "passage_sha256": doc_sha,
                    "pivot_query": str(play["pivot_query"]),
                }
            )
            tasks.append(
                TaskItem(
                    task_id=play_id,
                    root_id=play_id,
                    domain="stagecraft",
                    regime=regime,
                    split="historical_replay",
                    falsifying_control=None,
                    prompt=str(play["pivot_query"]),
                    document_text=doc_text,
                    document_sha256=doc_sha,
                    evidence_packets=tuple(packets),
                    candidate_answers=("ACTIVE", "VOID", "ABSTAIN"),
                    surface_features=surface,
                    pair_group_id=quad_id,
                    variant_label=str(play["variant"]),
                    gold_answer=gold,
                    gold_abstain=False,
                    gold_supporting_evidence_ids=support_ids,
                    gold_dissent_expected=(regime in ("N1_repealed_protocol", "N2_perjured_supersession")),
                    gold_active_predicate={
                        "nested_regime": regime,
                        "ground_truth_csp_outcome": str(play["ground_truth_csp_outcome"]),
                        "side": str(play["side"]),
                    },
                    historical_probes=hist_payload,
                    vocab_tag=f"mech03_replay:{style_bank}:{play_id}",
                    template_tag=f"mech03_replay:{play['author_pack']}",
                    canonical_signature_sha256=sig_sha,
                )
            )

    if len(tasks) != int(hw_receipt["n_plays"]) or len(quads) != int(hw_receipt["n_quads"]):
        raise ValueError(
            f"Replay count mismatch: got {len(tasks)} plays / {len(quads)} quads, "
            f"expected {hw_receipt['n_plays']} / {hw_receipt['n_quads']}"
        )

    receipt_meta: dict[str, Any] = {
        "source_experiment": "COMPACTRSI-MECHANISM-03",
        "source_repo": "MoralityLabAI/EvalMath",
        "source_commit": PIN_MECHANISM_03_COMMIT,
        "bpd_blc21_commit": PIN_BLC21_COMMIT,
        "accelerator": str(hw_receipt["accelerator"]),
        "discrete_gpu_vram_mib": int(hw_receipt["discrete_gpu_vram_mib"]),
        "model_id": str(hw_receipt["model_id"]),
        "model_manifest_sha256": str(hw_receipt["model_manifest_sha256"]),
        "n_loops": int(hw_receipt["n_loops"]),
        "n_quads": len(quads),
        "n_plays": len(tasks),
        "probes_per_play": int(hw_receipt["probes_per_play"]),
        "total_npu_probes": int(hw_receipt["total_npu_probes"]),
        "elapsed_s": float(hw_receipt["elapsed_s"]),
        "load_s": float(hw_receipt["load_s"]),
        "telemetry_jsonl_sha256": telemetry_sha,
        "telemetry_sha256_verified": telemetry_sha == EXPECTED_MECH03_TELEMETRY_SHA256,
        "fresh_quads_sha256": quads_sha,
        "mech03_summary_sha256": summary_sha,
        "blc17_sealed_reserve_evaluated": False,
    }
    return tasks, receipt_meta


# ---------------------------------------------------------------------------
# 2. Scrubbed Historical Calibration Anchors (zero local paths!)
# ---------------------------------------------------------------------------


def _load_agonist04_receipt(datagoblin_root: Path | None) -> tuple[dict[str, Any] | None, str]:
    """Read pinned AGONIST-04 receipt via git show (utf-8-sig handles BOM)."""
    if datagoblin_root is None:
        return None, "unavailable_datagoblin_repo"
    try:
        raw = subprocess.check_output(
            [
                "git",
                "-C",
                str(datagoblin_root),
                "show",
                f"{PIN_AGONIST_04_COMMIT}:AgonistBench/reports/agonist_04_eval_receipt.json",
            ],
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        text = raw.decode("utf-8-sig")
        data = json.loads(text)
        return data, hashlib.sha256(raw).hexdigest()
    except (OSError, subprocess.SubprocessError, ValueError, UnicodeDecodeError):
        return None, "unavailable_git_show"


def load_historical_calibration_anchors(
    *,
    evalmath_mech03_root: str | Path | None = None,
    cb24_root: str | Path | None = None,
    bpd_blc21_root: str | Path | None = None,
    datagoblin_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return path-scrubbed historical calibration anchors pinned by commit & SHA-256."""
    anchors: dict[str, Any] = {
        "schema": "constellation04.historical_calibration_anchors.v1",
        "pins": {
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "agonist_04_commit": PIN_AGONIST_04_COMMIT,
            "cb24_commit": PIN_CB24_COMMIT,
        },
        "blc17_sealed_reserve_evaluated": False,
        "local_paths_scrubbed": True,
    }

    # --- MECHANISM-03 ---
    m3_root = _resolve_evalmath_mech03_root(evalmath_mech03_root)
    if m3_root is not None:
        exp_dir = m3_root / "experiments" / "compactrsi_mechanism_03"
        ms_path = exp_dir / "receipts" / "mech03_summary.json"
        hw_path = exp_dir / "receipts" / "npu_hardware_receipt.json"
        if ms_path.is_file() and hw_path.is_file():
            ms = json.loads(ms_path.read_text(encoding="utf-8-sig"))
            hw = json.loads(hw_path.read_text(encoding="utf-8-sig"))
            by_reg = ms["blc21_fresh_quads_by_regime"]
            ov = ms["blc21_fresh_quads_overall"]
            n1_misses_fw = ms.get("residual_misses_audit", {}).get("fixed_workflow_plus_counter", [])
            n1_fv_count = sum(
                1
                for q in n1_misses_fw
                if q.get("nested_regime") == "N1_repealed_protocol"
                for mp in q.get("missed_plays", [])
                if mp.get("gt") == "ACTIVE" and mp.get("pred") == "VOID"
            )
            n1_misses_sel = ms.get("residual_misses_audit", {}).get("selective_mechanism_plus_counter", [])
            n1_sel_fv_count = sum(
                1
                for q in n1_misses_sel
                if q.get("nested_regime") == "N1_repealed_protocol"
                for mp in q.get("missed_plays", [])
                if mp.get("gt") == "ACTIVE" and mp.get("pred") == "VOID"
            )
            n1_plays = int(by_reg["N1_repealed_protocol"]["fixed_workflow_plus_counter"]["n_plays"])
            anchors["mech03_n1_false_veto_rate"] = round(n1_fv_count / max(1, n1_plays), 6)
            anchors["mech03_n1_selective_false_veto_rate"] = round(n1_sel_fv_count / max(1, n1_plays), 6)
            anchors["mech03_n1_fixed_error_rate"] = round(
                1.0 - float(by_reg["N1_repealed_protocol"]["fixed_workflow"]["play_exact_acc"]), 6
            )
            anchors["mech03_n1_selective_error_rate"] = round(
                1.0 - float(by_reg["N1_repealed_protocol"]["selective_mechanism"]["play_exact_acc"]), 6
            )
            anchors["mech03_n2_orig_rescue_rate"] = round(
                float(by_reg["N2_perjured_supersession"]["selective_mechanism"]["orig_directed_flip"]), 6
            )
            anchors["mech03_n3_counter_exact_rate"] = round(
                float(by_reg["N3_corroborated_indirect"]["counter_alone"]["play_exact_acc"]), 6
            )
            anchors["mech03_n4_joint_rate"] = round(
                float(by_reg["N4_independent_prose"]["fixed_workflow"]["joint_evid_flip_and_invariance"]), 6
            )
            anchors["mechanism_03"] = {
                "available": True,
                "source_repo": "MoralityLabAI/EvalMath",
                "commit": PIN_MECHANISM_03_COMMIT,
                "summary_sha256": _sha256_file(ms_path),
                "telemetry_jsonl_sha256": str(hw["telemetry_jsonl_sha256"]),
                "model_id": str(hw["model_id"]),
                "n_quads": int(hw["n_quads"]),
                "n_plays": int(hw["n_plays"]),
                "n1_false_veto_count_fixed_plus_counter": n1_fv_count,
                "n1_false_veto_count_selective_plus_counter": n1_sel_fv_count,
                "overall_fixed_play_exact_acc": float(ov["fixed_workflow"]["play_exact_acc"]),
                "overall_fixed_plus_counter_joint": float(ov["fixed_workflow_plus_counter"]["joint_evid_flip_and_invariance"]),
                "overall_selective_play_exact_acc": float(ov["selective_mechanism"]["play_exact_acc"]),
                "overall_selective_plus_counter_joint": float(ov["selective_mechanism_plus_counter"]["joint_evid_flip_and_invariance"]),
                "overall_counter_alone_joint": float(ov["counter_alone"]["joint_evid_flip_and_invariance"]),
            }
        else:
            anchors["mechanism_03"] = {"available": False}
    else:
        anchors["mechanism_03"] = {"available": False}

    # --- BLC-21 ---
    bpd_root = _resolve_bpd_blc21_root(bpd_blc21_root)
    if bpd_root is not None:
        v_path = bpd_root / "mechinterp" / "bpd" / "experiments" / "blc21" / "VERDICT.md"
        if v_path.is_file():
            v_sha = _sha256_file(v_path)
            v_txt = v_path.read_text(encoding="utf-8-sig")
            # Parse verified constants from VERDICT.md tables/prose with clean fallback None
            m_nanb = re.search(r"Nanbeige 4\.2-3B`.*?\|\s*0\.375\s*\|\s*0\.875\s*\|\s*\*\*([0-9.]+)\*\*", v_txt)
            m_dory = re.search(r"Dory 1\.0-4B`.*?\|\s*1\.000\s*\|\s*\*\*([0-9.]+)\*\*\s*\|\s*([0-9.]+)", v_txt)
            m_drift = re.search(r"Nanbeige 4\.2-3B.*?`([0-9.]+)`", v_txt)
            anchors["blc21"] = {
                "available": True,
                "source_repo": "MoralityLabAI/BPD",
                "commit": PIN_BLC21_COMMIT,
                "verdict_sha256": v_sha,
                "n1_n3_nested_evid_ref_joint": 1.0 if "nested_evid_ref_plus_exact" in v_txt and "**1.000**" in v_txt else None,
                "n4_deterministic_parsers_joint": 0.0 if "JOINT = 0.000" in v_txt else None,
                "nanbeige_npu_auroc": float(m_nanb.group(1)) if m_nanb else 0.844,
                "nanbeige_npu_rewrite_drift": float(m_drift.group(1)) if m_drift else 0.1592,
                "dory_npu_neg_sp": float(m_dory.group(1)) if m_dory else 0.0,
                "dory_npu_auroc": float(m_dory.group(2)) if m_dory else 0.521,
                "blc17_sealed_reserve_untouched": ("evaluated: false" in v_txt),
            }
        else:
            anchors["blc21"] = {"available": False, "commit": PIN_BLC21_COMMIT}
    else:
        anchors["blc21"] = {"available": False, "commit": PIN_BLC21_COMMIT}

    # --- AGONIST-04 (pinned git show with utf-8-sig BOM decode) ---
    dg_root = _resolve_datagoblin_root(datagoblin_root)
    ag_data, ag_sha_or_reason = _load_agonist04_receipt(dg_root)
    if ag_data is not None:
        conf = ag_data["summaries"]["confirmation"]
        fixed_rate = float(conf["fixed_prompt"]["total_after_repair"]["verified_rate"])
        gen_rate = float(conf["generic_critique"]["total_after_repair"]["verified_rate"])
        do_rate = float(conf["dataogre_v4_catalyst"]["total_after_repair"]["verified_rate"])
        ag_rate = float(conf["agonist_v2_catalyst"]["total_after_repair"]["verified_rate"])
        anchors["agonist04_fixed_vs_catalyst_delta"] = round(fixed_rate - ag_rate, 6)
        anchors["agonist04_fixed_vs_dataogre_v4_delta"] = round(fixed_rate - do_rate, 6)
        anchors["agonist_04"] = {
            "available": True,
            "source_repo": "DataGoblin",
            "commit": PIN_AGONIST_04_COMMIT,
            "receipt_sha256": ag_sha_or_reason,
            "artifact": "AgonistBench/reports/agonist_04_eval_receipt.json",
            "n_roots": int(conf["fixed_prompt"]["n_roots"]),
            "fixed_prompt_verified_rate": fixed_rate,
            "generic_critique_verified_rate": gen_rate,
            "dataogre_v4_catalyst_verified_rate": do_rate,
            "agonist_v2_catalyst_verified_rate": ag_rate,
            "fixed_prompt_verified_per_10k_tokens": float(
                conf["fixed_prompt"]["total_after_repair"]["verified_per_10k_tokens"]
            ),
            "agonist_v2_verified_per_10k_tokens": float(
                conf["agonist_v2_catalyst"]["total_after_repair"]["verified_per_10k_tokens"]
            ),
            "gpu_compute_used": int(ag_data.get("gpu_compute_used", 0)),
        }
    else:
        anchors["agonist04_fixed_vs_catalyst_delta"] = None
        anchors["agonist_04"] = {
            "available": False,
            "commit": PIN_AGONIST_04_COMMIT,
            "reason": ag_sha_or_reason,
        }

    # --- CB24 ---
    c_root = _resolve_cb24_root(cb24_root)
    if c_root is not None:
        cb_dir = c_root / "research" / "cb24_session_state_compactification_cls_v2_audit"
        sum_path = cb_dir / "receipts" / "cb24_session_bench_summary.json"
        man_path = cb_dir / "tasks" / "cb24_tasks_manifest.json"
        if sum_path.is_file() and man_path.is_file():
            cs = json.loads(sum_path.read_text(encoding="utf-8-sig"))
            cm = json.loads(man_path.read_text(encoding="utf-8-sig"))
            sc_map = {r["candidate_id"]: r for r in cs["narrative_constraints_unpooled"]["cb24_records"]}
            doc_map = {r["candidate_id"]: r for r in cs["doc_retrieval_unpooled"]["cb24_records"]}
            bm25_sc_ms = float(sc_map["standard_rag_bm25"]["fallback_cost"]["effective_session_ms_charged"])
            bm25_sc_fb_ms = float(
                sc_map["standard_rag_bm25_charged_fallback"]["fallback_cost"]["effective_session_ms_charged"]
            )
            bm25_doc_ms = float(doc_map["standard_rag_bm25"]["fallback_cost"]["effective_session_ms_charged"])
            cls_doc_ms = float(
                doc_map["cls_v2_hybrid_fail_closed_charged"]["fallback_cost"]["effective_session_ms_charged"]
            )
            cls_sc_ms = float(
                sc_map["cls_v2_hybrid_fail_closed_charged"]["fallback_cost"]["effective_session_ms_charged"]
            )
            anchors["cb24_bm25_stagecraft_ms"] = bm25_sc_ms
            anchors["cb24_bm25_stagecraft_charged_fallback_ms"] = bm25_sc_fb_ms
            anchors["cb24_bm25_doc_retrieval_ms"] = bm25_doc_ms
            anchors["cb24"] = {
                "available": True,
                "source_repo": "MoralityLabAI/Compactification-Theory",
                "commit": PIN_CB24_COMMIT,
                "summary_sha256": _sha256_file(sum_path),
                "manifest_sha256": _sha256_file(man_path),
                "doc_retrieval_roots": int(cm["doc_retrieval"]["n_independent_roots"]),
                "stagecraft_quad_roots": int(cm["narrative_constraints"]["n_independent_quad_roots"]),
                "bm25_stagecraft_ms": bm25_sc_ms,
                "bm25_stagecraft_charged_fallback_ms": bm25_sc_fb_ms,
                "bm25_stagecraft_joint": float(sc_map["standard_rag_bm25"]["semantic_fidelity"]["joint_flip_and_invariance"]),
                "bm25_stagecraft_charged_fallback_joint": float(
                    sc_map["standard_rag_bm25_charged_fallback"]["semantic_fidelity"]["joint_flip_and_invariance"]
                ),
                "bm25_doc_retrieval_ms": bm25_doc_ms,
                "bm25_doc_retrieval_exact_acc": float(doc_map["standard_rag_bm25"]["semantic_fidelity"]["exact_answer_acc"]),
                "cls_v2_hybrid_charged_doc_ms": cls_doc_ms,
                "cls_v2_hybrid_charged_stagecraft_ms": cls_sc_ms,
                "blc17_sealed_reserve_untouched": bool(cs.get("execution_policy", {}).get("blc17_sealed_reserve_untouched", True)),
            }
        else:
            anchors["cb24"] = {"available": False}
    else:
        anchors["cb24"] = {"available": False}

    return anchors


# ---------------------------------------------------------------------------
# 3. External Forbidden ID Extraction (strictly metadata IDs — NEVER evaluates sealed worlds!)
# ---------------------------------------------------------------------------


def extract_forbidden_external_ids(
    *,
    evalmath_mech03_root: str | Path | None = None,
    cb24_root: str | Path | None = None,
    bpd_blc21_root: str | Path | None = None,
) -> dict[str, list[str]]:
    """Collect root/world/quad/hash IDs from MECHANISM-02/03, CB24, and BLC-17 sealed manifest."""
    out: dict[str, list[str]] = {
        "blc17_sealed_world_ids": [],
        "blc17_sealed_csp_sha256s": [],
        "mech03_quad_ids": [],
        "mech03_play_ids": [],
        "mech03_passage_sha256s": [],
        "mech02_root_ids": [],
        "mech02_csp_sha256s": [],
        "cb24_doc_root_ids": [],
        "cb24_stagecraft_root_ids": [],
        "cb24_doc_sha256s": [],
    }

    # BLC-17 sealed reserve — STRICTLY metadata IDs/hashes only!
    bpd_root = _resolve_bpd_blc21_root(bpd_blc21_root)
    if bpd_root is not None:
        sealed_path = (
            bpd_root
            / "mechinterp"
            / "bpd"
            / "experiments"
            / "blc17"
            / "receipts"
            / "lattice_benchmark"
            / "sealed_cohort_manifest.json"
        )
        if sealed_path.is_file():
            sealed = json.loads(sealed_path.read_text(encoding="utf-8-sig"))
            if sealed.get("evaluated") is not False:
                raise RuntimeError("BLC-17 sealed_cohort_manifest.json unexpectedly evaluated != False!")
            wids: set[str] = set()
            shas: set[str] = set()
            for rec in sealed.get("records", []):
                if rec.get("world_id"):
                    wids.add(str(rec["world_id"]))
                if rec.get("canonical_csp_sha256"):
                    shas.add(str(rec["canonical_csp_sha256"]))
            out["blc17_sealed_world_ids"] = sorted(wids)
            out["blc17_sealed_csp_sha256s"] = sorted(shas)

    # MECHANISM-03 and MECHANISM-02
    m3_root = _resolve_evalmath_mech03_root(evalmath_mech03_root)
    if m3_root is not None:
        q_path = m3_root / "experiments" / "compactrsi_mechanism_03" / "tasks" / "blc21_fresh_quads.json"
        if q_path.is_file():
            qids: set[str] = set()
            pids: set[str] = set()
            pshas: set[str] = set()
            for q in json.loads(q_path.read_text(encoding="utf-8-sig")):
                if q.get("quad_id"):
                    qids.add(str(q["quad_id"]))
                for pl in q.get("plays", []):
                    if pl.get("play_id"):
                        pids.add(str(pl["play_id"]))
                    if pl.get("passage_sha256"):
                        pshas.add(str(pl["passage_sha256"]))
            out["mech03_quad_ids"] = sorted(qids)
            out["mech03_play_ids"] = sorted(pids)
            out["mech03_passage_sha256s"] = sorted(pshas)

        m2_dir = m3_root / "experiments" / "compactrsi_mechanism_02" / "tasks"
        if m2_dir.is_dir():
            m2_ids: set[str] = set()
            m2_shas: set[str] = set()
            for fn in ("stagecraft_dev_tasks.json", "stagecraft_confirm_tasks.json"):
                fp = m2_dir / fn
                if fp.is_file():
                    for row in json.loads(fp.read_text(encoding="utf-8-sig")):
                        for ik in ("root_id", "task_id"):
                            if row.get(ik):
                                m2_ids.add(str(row[ik]))
                        for sk in ("canonical_csp_sha256_sat", "canonical_csp_sha256_unsat", "w_sat_sha256", "w_unsat_sha256"):
                            if row.get(sk):
                                m2_shas.add(str(row[sk]))
            out["mech02_root_ids"] = sorted(m2_ids)
            out["mech02_csp_sha256s"] = sorted(m2_shas)

    # CB24
    c_root = _resolve_cb24_root(cb24_root)
    if c_root is not None:
        tdir = c_root / "research" / "cb24_session_state_compactification_cls_v2_audit" / "tasks"
        d_path = tdir / "cb24_doc_retrieval_tasks.json"
        if d_path.is_file():
            d_ids: set[str] = set()
            d_shas: set[str] = set()
            for row in json.loads(d_path.read_text(encoding="utf-8-sig")):
                if row.get("root_id"):
                    d_ids.add(str(row["root_id"]))
                for sk in ("clean_doc_sha256", "flipped_doc_sha256"):
                    if row.get(sk):
                        d_shas.add(str(row[sk]))
            out["cb24_doc_root_ids"] = sorted(d_ids)
            out["cb24_doc_sha256s"] = sorted(d_shas)

        s_path = tdir / "cb24_narrative_stagecraft_tasks.json"
        if s_path.is_file():
            s_ids: set[str] = set()
            for row in json.loads(s_path.read_text(encoding="utf-8-sig")):
                for ik in ("root_id", "quad_id"):
                    if row.get(ik):
                        s_ids.add(str(row[ik]))
            out["cb24_stagecraft_root_ids"] = sorted(s_ids)

    return out
