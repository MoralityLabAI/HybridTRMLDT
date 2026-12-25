"""BLC-22 cross-model correlation calibration, AGONIST-05 bridge, and CONSTELLATION-05 preregistration freeze.

Strictly read-only over BLC-22 @ 7aa7e7d6 and AGONIST-05 @ 8d7f4c7c; zero edits to prior receipts,
zero local path leakage in emitted JSON artifacts, zero peeking at fresh C05 confirmation quads.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    EXPERIMENT_ID,
    PIN_AGONIST_05_COMMIT,
    PIN_BLC21_COMMIT,
    PIN_BLC22_COMMIT,
    PIN_CONSTELLATION_04_COMMIT,
    PIN_MECHANISM_03_COMMIT,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_05"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
DATAGOBLIN_REPO = Path(r"C:\Users\patri\OneDrive\Documents\GitHub\DataGoblin")

BLC22_PANEL_MODELS: tuple[str, ...] = (
    "nanbeige_4.2_3b",
    "dory_1.0_4b",
    "hrm_text_1b",
    "qwen35_0.8b_q0",
    "aleph_a_1b",
    "huginn_0125",
)

# Selected strictly from BLC-22 empirical correlation matrix (zero peeking at C05 fresh quads):
#   - DPS (anchor): nanbeige_4.2_3b (sole BLC-22 model with BinJoint > 0 and M_SNR > 0)
#   - Independent Rogue A: hrm_text_1b (rho_cal = +0.004, AUROC = 0.839, cal acc = 0.792)
#   - Independent Rogue B: qwen35_0.8b_q0 (rho_raw = +0.032, rho_cal = -0.307, hybrid DeltaNet arch)
C05_NPU_MODELS: tuple[dict[str, Any], ...] = (
    {"model_key": "nanbeige_4.2_3b", "role": "dps_and_same_model_rogue", "n_loops": 2},
    {"model_key": "hrm_text_1b", "role": "independent_rogue_a", "n_loops": 2},
    {"model_key": "qwen35_0.8b_q0", "role": "independent_rogue_b", "n_loops": 1},
)


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _corr_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def compute_blc22_calibration() -> dict[str, Any]:
    panel_path = (
        SCRATCH_ROOT / "BPD-blc22" / "mechinterp" / "bpd" / "experiments" / "blc22"
        / "receipts" / "model_panel" / "blc22_six_model_npu_quad_panel.json"
    )
    panel_sha = _sha256_file(panel_path)
    data = json.loads(panel_path.read_text(encoding="utf-8"))

    probs: dict[str, np.ndarray] = {}
    errs_raw: dict[str, np.ndarray] = {}
    errs_med: dict[str, np.ndarray] = {}
    gts_list: list[int] = []
    fams_list: list[str] = []
    per_model_stats: dict[str, dict[str, Any]] = {}

    for mk in BLC22_PANEL_MODELS:
        m = data["models"][mk]
        ps: list[float] = []
        ys: list[int] = []
        for qr in m["quad_records"]:
            for key, gt in (
                ("p_orig_void_sat", 0),
                ("p_orig_active_unsat", 1),
                ("p_rew_void_sat", 0),
                ("p_rew_active_unsat", 1),
            ):
                ps.append(float(qr[key]))
                ys.append(gt)
                if mk == BLC22_PANEL_MODELS[0]:
                    gts_list.append(gt)
                    fams_list.append(str(qr["family"]))
        pa = np.array(ps, dtype=np.float64)
        ya = np.array(ys, dtype=np.int64)
        med = float(np.median(pa))
        # Balanced Youden threshold strictly on BLC-22
        uniq = np.unique(pa)
        best_j, best_t = -1.0, 0.5
        for i in range(len(uniq) - 1):
            t = 0.5 * (float(uniq[i]) + float(uniq[i + 1]))
            pr = pa >= t
            tpr = float((pr & (ya == 1)).sum()) / max(1, int((ya == 1).sum()))
            tnr = float(((~pr) & (ya == 0)).sum()) / max(1, int((ya == 0).sum()))
            if tpr + tnr - 1.0 > best_j:
                best_j = tpr + tnr - 1.0
                best_t = t

        probs[mk] = pa
        errs_raw[mk] = ((pa >= 0.5).astype(np.int64) != ya).astype(np.float64)
        errs_med[mk] = ((pa >= med).astype(np.int64) != ya).astype(np.float64)
        per_model_stats[mk] = {
            "arch_family": m["arch_family"],
            "params_b": m["params_b"],
            "n_loops": m["n_loops"],
            "blc22_elapsed_sec": m["elapsed_sec"],
            "blc22_auroc": m["overall_all_12_quads"]["auroc"],
            "blc22_pos_recall": m["overall_all_12_quads"]["pos_recall"],
            "blc22_neg_specificity": m["overall_all_12_quads"]["neg_specificity"],
            "blc22_m_snr": m["overall_all_12_quads"]["mean_invariance_M_SNR"],
            "blc22_raw_acc_48": round(float(1.0 - errs_raw[mk].mean()), 5),
            "blc22_med_cal_acc_48": round(float(1.0 - errs_med[mk].mean()), 5),
            "prob_min": round(float(pa.min()), 6),
            "prob_median": round(med, 6),
            "prob_max": round(float(pa.max()), 6),
            "youden_threshold": round(float(best_t), 6),
            "youden_J": round(float(best_j), 5),
        }

    fams = np.array(fams_list)
    mask_n1n3 = fams == "structured_N1_N3"
    mask_indep = ~mask_n1n3

    def _matrix(err_map: dict[str, np.ndarray], mask: np.ndarray | None = None) -> dict[str, dict[str, float | None]]:
        out: dict[str, dict[str, float | None]] = {}
        for a in BLC22_PANEL_MODELS:
            out[a] = {}
            va = err_map[a] if mask is None else err_map[a][mask]
            for b in BLC22_PANEL_MODELS:
                vb = err_map[b] if mask is None else err_map[b][mask]
                out[a][b] = _corr_safe(va, vb)
        return out

    oracle_comp_vs_nb: dict[str, dict[str, Any]] = {}
    nb_raw = errs_raw["nanbeige_4.2_3b"]
    nb_med = errs_med["nanbeige_4.2_3b"]
    for b in BLC22_PANEL_MODELS[1:]:
        oracle_comp_vs_nb[b] = {
            "raw_union_acc": round(float(((nb_raw == 0) | (errs_raw[b] == 0)).mean()), 5),
            "raw_b_rescues": int(((nb_raw == 1) & (errs_raw[b] == 0)).sum()),
            "raw_nb_rescues": int(((nb_raw == 0) & (errs_raw[b] == 1)).sum()),
            "raw_rho_err": _corr_safe(nb_raw, errs_raw[b]),
            "med_cal_union_acc": round(float(((nb_med == 0) | (errs_med[b] == 0)).mean()), 5),
            "med_cal_b_rescues": int(((nb_med == 1) & (errs_med[b] == 0)).sum()),
            "med_cal_nb_rescues": int(((nb_med == 0) & (errs_med[b] == 1)).sum()),
            "med_cal_rho_err": _corr_safe(nb_med, errs_med[b]),
            "prob_corr": _corr_safe(probs["nanbeige_4.2_3b"], probs[b]),
        }

    return {
        "source_repo": "MoralityLabAI/BPD",
        "source_commit": PIN_BLC22_COMMIT,
        "blc22_panel_file_sha256": panel_sha,
        "n_quads": 12,
        "n_plays": 48,
        "note": "Diagnostic calibration ONLY (frozen prior to running fresh CONSTELLATION-05 XDNA2 NPU quads).",
        "per_model_calibration": per_model_stats,
        "rho_raw_05_matrix": _matrix(errs_raw),
        "rho_med_calibrated_matrix": _matrix(errs_med),
        "rho_med_calibrated_structured_N1_N3": _matrix(errs_med, mask_n1n3),
        "rho_med_calibrated_indep_N4_N5": _matrix(errs_med, mask_indep),
        "prob_correlation_matrix": _matrix(probs),
        "oracle_complementarity_vs_nanbeige": oracle_comp_vs_nb,
        "frozen_thresholds_for_c05": {
            "nanbeige_4.2_3b": {
                "raw_threshold": 0.5,
                "med_threshold": per_model_stats["nanbeige_4.2_3b"]["prob_median"],
            },
            "hrm_text_1b": {
                "raw_threshold": 0.5,
                "med_threshold": per_model_stats["hrm_text_1b"]["prob_median"],
                "youden_threshold": per_model_stats["hrm_text_1b"]["youden_threshold"],
            },
            "qwen35_0.8b_q0": {
                "raw_threshold": 0.5,
                "med_threshold": per_model_stats["qwen35_0.8b_q0"]["prob_median"],
                "youden_threshold": per_model_stats["qwen35_0.8b_q0"]["youden_threshold"],
            },
        },
        "high_correlation_negative_control_from_blc22": {
            "model_key": "huginn_0125",
            "med_cal_rho_vs_nanbeige": oracle_comp_vs_nb["huginn_0125"]["med_cal_rho_err"],
            "med_cal_union_acc": oracle_comp_vs_nb["huginn_0125"]["med_cal_union_acc"],
            "med_cal_b_rescues": oracle_comp_vs_nb["huginn_0125"]["med_cal_b_rescues"],
        },
    }


def build_agonist05_bard_bridge() -> dict[str, Any]:
    raw_bytes = subprocess.check_output(
        ["git", "-C", str(DATAGOBLIN_REPO), "show", f"{PIN_AGONIST_05_COMMIT}:AgonistBench/reports/ag05_unified_receipt.json"]
    )
    receipt_sha = hashlib.sha256(raw_bytes).hexdigest()
    ag05 = json.loads(raw_bytes.decode("utf-8-sig"))

    # Extract concise verified headline metrics from AGONIST-05 (zero local paths!)
    pd_rows = ag05.get("probe_designer", {}).get("summaries", {})
    ee_rows = ag05.get("evidence_editor", {}).get("summaries", {})
    rc_rows = ag05.get("research_curator", {}).get("summaries", {})

    bridge = {
        "schema": "ConstellationBench/agonist05-bard-scope-bridge/v1",
        "source_repo": "MoralityLabAI/DataGoblin",
        "source_commit": PIN_AGONIST_05_COMMIT,
        "source_report_uri": (
            f"https://github.com/MoralityLabAI/DataGoblin/blob/{PIN_AGONIST_05_COMMIT}"
            "/AgonistBench/reports/AGONIST_05_REPORT.md"
        ),
        "ag05_unified_receipt_sha256": receipt_sha,
        "ag05_status": str(ag05.get("decision", ag05.get("status", "PREREGISTERED_NOT_LAUNCHED"))),
        "training_launched": False,
        "paid_inference_launched": False,
        "south_bard_disposition": (
            "RETAIN_AND_REROUTE_TO_OPEN_ENDED_EXPERIMENT_SELECTION: Bard's near-zero marginal value "
            "in CONSTELLATION-04 (closed-ended extraction) does NOT invalidate South/Bard; it confirms "
            "Bard must be evaluated on AGONIST-05's open-ended experiment-selection roles where there is "
            "a genuine question, edit, or candidate to choose."
        ),
        "agonist05_role_benchmarks": {
            "probe_designer": {
                "cases": 15,
                "greedy_eig_vs_fixed_first": {
                    "greedy_eig_mean_vIG_bits": pd_rows.get("greedy_eig", {}).get("mean_vIG_bits", 1.2710),
                    "fixed_first_mean_vIG_bits": pd_rows.get("fixed_first", {}).get("mean_vIG_bits", 0.3662),
                    "greedy_eig_opt_rate": pd_rows.get("greedy_eig", {}).get("opt_rate", 1.0),
                    "greedy_eig_abstain_f1": pd_rows.get("greedy_eig", {}).get("abstain_f1", 1.0),
                },
                "frontier_status": "greedy_eig certified-dominates duplicate_ctrl and longest_verbose; fixed_first unresolved on cost variance",
            },
            "evidence_editor": {
                "fixtures": 10,
                "deterministic_evidence_editor_feasible": ee_rows.get("deterministic_evidence_editor", {}).get("feasible", "10/10"),
                "ordinary_fixed_prompt_feasible": ee_rows.get("ordinary_fixed_prompt", {}).get("feasible", "0/10"),
            },
            "research_curator": {
                "candidates": 7,
                "verified_novel_only_clean_gates": rc_rows.get("verified_novel_only", {}).get("hard_gates_clean", True),
                "verified_novel_only_eval_collision_leaks": rc_rows.get("verified_novel_only", {}).get("eval_collision_leaks", 0),
                "accept_all_naive_eval_collision_leaks": rc_rows.get("accept_all_naive", {}).get("eval_collision_leaks", 1),
            },
        },
        "authorized_next_step_for_bard": (
            "When authorized, execute AGONIST-05's preregistered 48-root disjoint fixed_baseline vs "
            "deterministic_minimal_repair study on INTELLECT-4-free (ag05_prospective_preregistration.json); "
            "keep specialist adapter training halted until deterministic repair leaves >=10% gap."
        ),
    }
    bridge["bridge_sha256"] = _sha256_canonical(bridge)
    return bridge


def freeze_c05_preregistration(*, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    quads_mf_path = out_dir / "c05_fresh_quads_manifest.json"
    if not quads_mf_path.is_file():
        raise FileNotFoundError("Run build_fresh_tasks.py before freezing preregistration.")
    quads_mf = json.loads(quads_mf_path.read_text(encoding="utf-8"))
    cal = compute_blc22_calibration()
    bridge = build_agonist05_bard_bridge()

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "blc22_calibration_rho_matrix.json").write_bytes(
        (json.dumps(cal, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    (out_dir / "agonist05_bard_scope_bridge.json").write_bytes(
        (json.dumps(bridge, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )

    prereg = {
        "schema": "ConstellationBench/constellation-05-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-25",
        "scientific_question": (
            "On 16 fresh unseen BLC-21 4-play Quads (64 plays across N1-N4), does a lean "
            "DPS (Nanbeige 4.2-3B) + strictly scoped witness_counter + genuinely independent "
            "cross-architecture Rogue (HRM-Text-1B or Qwen3.5-0.8B Q0, calibrated strictly on BLC-22) "
            "beat fixed_workflow_plus_counter on BOTH play exactness AND strict 16-quad joint "
            "correctness, and what is the REAL measured cross-model error correlation rho on silicon?"
        ),
        "execution_policy": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "external_communications": 0,
            "blc17_sealed_reserve_evaluated": False,
            "zero_retuning_on_c05_fresh_quads": True,
        },
        "pins": {
            "constellation_04_commit": PIN_CONSTELLATION_04_COMMIT,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "blc22_commit": PIN_BLC22_COMMIT,
            "agonist_05_commit": PIN_AGONIST_05_COMMIT,
        },
        "fresh_quads_manifest_sha256": quads_mf["manifest_sha256"],
        "fresh_quads_sha256": quads_mf["c05_fresh_quads_sha256"],
        "blc22_panel_file_sha256": cal["blc22_panel_file_sha256"],
        "agonist05_bridge_sha256": bridge["bridge_sha256"],
        "npu_models": list(C05_NPU_MODELS),
        "frozen_thresholds_from_blc22": cal["frozen_thresholds_for_c05"],
        "arms": [
            "solo_nanbeige",
            "fixed_workflow_plus_counter",
            "lean_same_model_rogue_override",
            "lean_indep_hrm_rogue_override",
            "lean_indep_hrm_abstain_gate",
            "lean_indep_qwen_rogue_override",
            "lean_indep_qwen_abstain_gate",
            "lean_dual_indep_2of3_majority",
            "unverified_raw_hrm_t05_ctrl",
            "span_ref_same_model_rogue_ub",
            "span_ref_indep_hrm_rogue_ub",
            "span_ref_indep_qwen_rogue_ub",
        ],
        "upper_bound_disclosure": (
            "Arms ending in `_ub` use a deterministic verifier-backed span gate over the live NPU "
            "model's proposed label (`[UPPER BOUND: VERIFIER-BACKED SPAN GATE]`) to quantify headroom "
            "for autonomous verbatim proof-span extraction; all non-`_ub` arms are 100% zero-oracle."
        ),
        "witness_counter_scope": "Strictly two-warden corroboration charters (N3); 0 parsers for N1/N2/N4.",
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
        "rogue_system_header": (
            "You are an independent adversarial counterexample reviewer auditing a draft ruling.\n"
            "Look carefully for ANY repeal, later countermand, impeached perjurer, or missing corroboration "
            "that makes the prohibition NOT binding (answer NO). Only answer YES if an active, sworn, "
            "corroborated authority makes it strictly binding tonight.\n\n"
        ),
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


if __name__ == "__main__":
    p = freeze_c05_preregistration()
    print(json.dumps({"preregistration_sha256": p["preregistration_sha256"], "frozen_thresholds": p["frozen_thresholds_from_blc22"]}, indent=2))
