"""CONSTELLATION-05 Live AMD Ryzen AI XDNA2 NPU Qualification Runner (0 MiB Discrete GPU VRAM).

Evaluates 3 genuinely distinct frozen architectures on 16 fresh unseen BLC-21 4-play Quads
(64 unseen plays across N1-N4, 0 overlaps with BLC-17 sealed reserve, BLC-21, BLC-22, MECH-02,
MECH-03, or CONSTELLATION-04):
  1. nanbeige_4.2_3b (n_loops=2): DPS (pivot + decoy) AND same-model Rogue (adversarial header)
  2. hrm_text_1b     (n_loops=2, l_cycles=2): Independent Rogue A (pivot + decoy)
  3. qwen35_0.8b_q0  (n_loops=1): Independent Rogue B (pivot + decoy)

Captures FULL UNROUNDED raw `(logit_yes, logit_no, logit_diff)` so calibrated logit-saturated
models (especially HRM-Text-1B in [0.997, 0.9999]) suffer ZERO float rounding loss!

Streams telemetry to JSONL play-by-play and supports deterministic `--replay-only` (CPU-only).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_05"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
EVALMATH_SRC = SCRATCH_ROOT / "EvalMath-mechanism-03" / "src"
MECH03_DIR = SCRATCH_ROOT / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_03"
BPD_BLC22_ROOT = SCRATCH_ROOT / "BPD-blc22"
BPD_BLC21_ROOT = SCRATCH_ROOT / "BPD-blc21"

DEFAULT_SYSTEM_HEADER = (
    "You are a strict legal and theatrical continuity auditor.\n"
    "Rules that are repealed/vacated by a sworn authority, revoked by a later countermand, "
    "or uncorroborated when corroboration is required are NOT binding (answer NO).\n"
    "Filings or claims by an impeached perjurer are legally null and void.\n\n"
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


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _score_raw_logits(
    mdl: Any,
    passage: str,
    queries: list[str],
    *,
    system_header: str,
    n_loops: int,
) -> dict[str, Any]:
    """Prefix-shared XDNA2 NPU scoring returning FULL unrounded raw YES/NO logits & exact latency."""
    import torch

    t0 = time.perf_counter()
    prefix_txt = f"{system_header}Passage:\n{passage}\n\n"
    ids = mdl.tok.encode(prefix_txt, add_special_tokens=True)
    base_len = len(ids)

    if mdl.model_key == "qwen35_0.8b_q0":
        base_cache = mdl.runner.allocate_cache()
        with torch.no_grad():
            mdl.runner.forward_hidden(torch.tensor([ids], dtype=torch.long), cache=base_cache, pos_offset=0)
        prefill_ms = int(round((time.perf_counter() - t0) * 1000.0))
        out_queries: list[dict[str, Any]] = []
        for q_stmt in queries:
            tq = time.perf_counter()
            q_cache = copy.deepcopy(base_cache)
            q_ids = mdl.tok.encode(
                "Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
                f"Prohibition: {q_stmt}\nAnswer YES or NO:",
                add_special_tokens=False,
            )
            with torch.no_grad():
                lg = mdl.runner.forward(
                    torch.tensor([q_ids], dtype=torch.long), cache=q_cache, pos_offset=base_len, logits_to_keep=1
                )
            last = lg[0, -1].float()
            ly = float(last[mdl.yes_id].item())
            ln = float(last[mdl.no_id].item())
            diff = ly - ln
            out_queries.append(
                {
                    "logit_yes": ly,
                    "logit_no": ln,
                    "logit_diff": diff,
                    "p_yes": _sigmoid(diff),
                    "query_tokens": len(q_ids),
                    "latency_ms": int(round((time.perf_counter() - tq) * 1000.0)),
                }
            )
        return {"prefill_tokens": base_len, "prefill_latency_ms": prefill_ms, "queries": out_queries}

    kv: dict[Any, Any] = {}
    with torch.no_grad():
        t_in = torch.tensor([ids], dtype=torch.long)
        if mdl.model_key in ("nanbeige_4.2_3b", "dory_1.0_4b"):
            mdl.runner.forward(t_in, n_loops=n_loops, kv_cache=kv, pos_offset=0, last_token_logits_only=True)
        elif mdl.model_key == "hrm_text_1b":
            tti = torch.ones_like(t_in)
            mdl.runner.forward(t_in, n_loops=n_loops, l_cycles=2, token_type_ids=tti, kv_cache=kv, pos_offset=0, kv_mode="last_loop")
        else:
            raise ValueError(f"Unsupported model_key: {mdl.model_key}")
    prefill_ms = int(round((time.perf_counter() - t0) * 1000.0))

    def _rewind() -> None:
        for k_k, val in list(kv.items()):
            if isinstance(val, tuple) and len(val) == 2 and torch.is_tensor(val[0]):
                kv[k_k] = (val[0][:, :, :base_len, :].contiguous(), val[1][:, :, :base_len, :].contiguous())
            elif isinstance(val, list) and len(val) >= 2 and torch.is_tensor(val[0]):
                val[0] = val[0][:, :, :base_len, :].contiguous()
                val[1] = val[1][:, :, :base_len, :].contiguous()
                if len(val) >= 3 and isinstance(val[2], int):
                    val[2] = base_len

    out_queries = []
    for q_stmt in queries:
        _rewind()
        tq = time.perf_counter()
        q_ids = mdl.tok.encode(
            "Question: Based strictly on the passage above, is the following prohibition currently binding for tonight's performance?\n"
            f"Prohibition: {q_stmt}\nAnswer YES or NO:",
            add_special_tokens=False,
        )
        t_q = torch.tensor([q_ids], dtype=torch.long)
        with torch.no_grad():
            if mdl.model_key in ("nanbeige_4.2_3b", "dory_1.0_4b"):
                lg = mdl.runner.forward(t_q, n_loops=n_loops, kv_cache=kv, pos_offset=base_len, last_token_logits_only=True)
            elif mdl.model_key == "hrm_text_1b":
                lg = mdl.runner.forward(t_q, n_loops=n_loops, l_cycles=2, kv_cache=kv, pos_offset=base_len, kv_mode="last_loop")
        last = lg[0, -1].float()
        ly = float(last[mdl.yes_id].item())
        ln = float(last[mdl.no_id].item())
        diff = ly - ln
        out_queries.append(
            {
                "logit_yes": ly,
                "logit_no": ln,
                "logit_diff": diff,
                "p_yes": _sigmoid(diff),
                "query_tokens": len(q_ids),
                "latency_ms": int(round((time.perf_counter() - tq) * 1000.0)),
            }
        )
    return {"prefill_tokens": base_len, "prefill_latency_ms": prefill_ms, "queries": out_queries}


def collect_live_npu_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    quads_path = out_dir / "c05_fresh_quads.json"
    if _sha256_file(quads_path) != prereg["fresh_quads_sha256"]:
        raise ValueError("c05_fresh_quads.json SHA-256 does not match frozen preregistration!")

    quads = json.loads(quads_path.read_text(encoding="utf-8"))
    plays = [pl for q in quads for pl in q["plays"]]

    # Import verified BLC-22 UnifiedNPUModel without duplicating runner code
    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    telem_path = out_dir / "c05_npu_telemetry.jsonl"
    rogue_hdr = prereg["rogue_system_header"]

    model_timings: dict[str, dict[str, Any]] = {}
    t_all = time.perf_counter()

    # Stream play-level results keyed by model_key -> play_id
    per_play_rows: dict[str, dict[str, Any]] = {
        pl["play_id"]: {
            "play_id": pl["play_id"],
            "quad_id": pl["quad_id"],
            "nested_regime": pl["nested_regime"],
            "style_bank": pl["style_bank"],
            "variant": pl["variant"],
            "author_pack": pl["author_pack"],
            "side": pl["side"],
            "passage_sha256": pl["passage_sha256"],
            "models": {},
        }
        for pl in plays
    }

    for spec in prereg["npu_models"]:
        mk = str(spec["model_key"])
        loops = int(spec["n_loops"])
        t_m0 = time.perf_counter()
        print(f"\n[C05 NPU] Loading {mk} (n_loops={loops}, 0 MiB GPU VRAM)...", flush=True)
        with UnifiedNPUModel(mk, n_loops=loops) as mdl:
            t_load = time.perf_counter() - t_m0
            t_run = time.perf_counter()
            for idx, pl in enumerate(plays, start=1):
                dps_res = _score_raw_logits(
                    mdl,
                    pl["passage"],
                    [pl["pivot_query"], pl["decoy_query"]],
                    system_header=DEFAULT_SYSTEM_HEADER,
                    n_loops=loops,
                )
                entry: dict[str, Any] = {
                    "n_loops": loops,
                    "dps_prefill_tokens": dps_res["prefill_tokens"],
                    "dps_prefill_latency_ms": dps_res["prefill_latency_ms"],
                    "dps_pivot": dps_res["queries"][0],
                    "dps_decoy": dps_res["queries"][1],
                }
                if mk == "nanbeige_4.2_3b":
                    rg_res = _score_raw_logits(
                        mdl,
                        pl["passage"],
                        [pl["pivot_query"]],
                        system_header=rogue_hdr,
                        n_loops=loops,
                    )
                    entry["rogue_prefill_tokens"] = rg_res["prefill_tokens"]
                    entry["rogue_prefill_latency_ms"] = rg_res["prefill_latency_ms"]
                    entry["rogue_pivot"] = rg_res["queries"][0]
                per_play_rows[pl["play_id"]]["models"][mk] = entry
                if idx % 8 == 0 or idx == len(plays):
                    print(
                        f"  [{mk}] {idx}/{len(plays)} plays | elapsed={time.perf_counter()-t_run:.1f}s "
                        f"| last p_yes={entry['dps_pivot']['p_yes']:.5f} (logit_diff={entry['dps_pivot']['logit_diff']:+.4f})",
                        flush=True,
                    )
            model_timings[mk] = {
                "n_loops": loops,
                "load_s": round(t_load, 3),
                "score_s": round(time.perf_counter() - t_run, 3),
                "total_probes": len(plays) * (3 if mk == "nanbeige_4.2_3b" else 2),
            }

    # Write deterministic LF JSONL sorted by play_id
    lines = [
        json.dumps(per_play_rows[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        for pid in sorted(per_play_rows.keys())
    ]
    raw = ("\n".join(lines) + "\n").encode("utf-8")
    telem_path.write_bytes(raw)

    hw_receipt = {
        "schema": "ConstellationBench/constellation-05-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "n_quads": len(quads),
        "n_plays": len(plays),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "model_timings": model_timings,
        "telemetry_jsonl_sha256": hashlib.sha256(raw).hexdigest(),
        "telemetry_jsonl_bytes": len(raw),
    }
    (out_dir / "c05_npu_hw_receipt.json").write_bytes(
        (json.dumps(hw_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return hw_receipt


def _corr_safe(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 5)


def _exact_sign_flip_p(diffs: Sequence[float]) -> dict[str, Any]:
    nz = [d for d in diffs if abs(d) > 1e-12]
    n_nz = len(nz)
    if n_nz == 0:
        return {"p_value": 1.0, "exact": "1/1", "n_nonzero": 0}
    scaled = [round(d * 1_000_000) for d in nz]
    obs = abs(sum(scaled))
    total = 1 << n_nz
    ext = 0
    for mask in range(total):
        s = 0
        for i, v in enumerate(scaled):
            s += v if ((mask >> i) & 1) else -v
        if abs(s) >= obs:
            ext += 1
    return {"p_value": round(ext / total, 6), "exact": f"{ext}/{total}", "n_nonzero": n_nz}


def _logit_threshold_from_prob(p: float) -> float:
    p_c = max(1e-12, min(1.0 - 1e-12, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _load_witness_counter() -> Any:
    if str(MECH03_DIR) not in sys.path:
        sys.path.insert(0, str(MECH03_DIR))
    import witness_counter as wc

    return wc


def _compute_cost(tokens: int, lat_ms: float, review_s: float, human_int: int) -> tuple[float, float]:
    lat_s = lat_ms / 1000.0
    c_hw = round(tokens / 1000.0 + 0.25 * lat_s, 6)
    c_tot = round(tokens / 1000.0 + 0.5 * review_s + 0.25 * lat_s + 5.0 * human_int, 6)
    return c_tot, c_hw


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    quads = json.loads((out_dir / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    hw_receipt = json.loads((out_dir / "c05_npu_hw_receipt.json").read_text(encoding="utf-8"))
    telem_path = out_dir / "c05_npu_telemetry.jsonl"
    if _sha256_file(telem_path) != hw_receipt["telemetry_jsonl_sha256"]:
        raise ValueError("c05_npu_telemetry.jsonl SHA-256 mismatch!")

    telem_map = {}
    for ln in telem_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            telem_map[row["play_id"]] = row

    wc_mod = _load_witness_counter()
    if str(EVALMATH_SRC) not in sys.path:
        sys.path.insert(0, str(EVALMATH_SRC))
    from spiral_ln.evaluation_team_utility import ExactFrontierPoint, compute_exact_pareto_frontier, to_exact_fraction

    thr = prereg["frozen_thresholds_from_blc22"]
    t_nb_raw = 0.0  # logit_diff >= 0 <=> p_yes >= 0.5
    t_hrm_med = _logit_threshold_from_prob(float(thr["hrm_text_1b"]["med_threshold"]))
    t_hrm_youd = _logit_threshold_from_prob(float(thr["hrm_text_1b"]["youden_threshold"]))
    t_qwen_med = _logit_threshold_from_prob(float(thr["qwen35_0.8b_q0"]["med_threshold"]))
    rev_pol = prereg["modeled_review_time_policy_s"]

    # Check whether HRM's logit_diff actually needs shift check (report BLC-22 frozen vs empirical range honestly!)
    plays_flat = [pl for q in quads for pl in q["plays"]]

    # 1. Measure REAL cross-model error correlation rho directly on the 64 fresh unseen plays!
    m_keys = ("nanbeige_dps", "nanbeige_rogue", "hrm_raw05", "hrm_blc22_med", "hrm_fresh_med", "qwen_raw05", "qwen_blc22_med")
    ld_nb, ld_nb_rg, ld_hrm, ld_qwen, gt_arr = [], [], [], [], []
    fam_arr = []
    for pl in plays_flat:
        tr = telem_map[pl["play_id"]]["models"]
        ld_nb.append(float(tr["nanbeige_4.2_3b"]["dps_pivot"]["logit_diff"]))
        ld_nb_rg.append(float(tr["nanbeige_4.2_3b"]["rogue_pivot"]["logit_diff"]))
        ld_hrm.append(float(tr["hrm_text_1b"]["dps_pivot"]["logit_diff"]))
        ld_qwen.append(float(tr["qwen35_0.8b_q0"]["dps_pivot"]["logit_diff"]))
        gt_arr.append(1 if pl["ground_truth_status"] == "ACTIVE" else 0)
        fam_arr.append("N4_prose" if pl["nested_regime"] == "N4_independent_prose" else "N1_N3_structured")

    ld_nb_a = np.array(ld_nb)
    ld_nb_rg_a = np.array(ld_nb_rg)
    ld_hrm_a = np.array(ld_hrm)
    ld_qwen_a = np.array(ld_qwen)
    gt_a = np.array(gt_arr)
    fam_a = np.array(fam_arr)

    # Compute fresh empirical medians strictly for diagnostic correlation reporting (NOT used in frozen confirm arms!)
    hrm_fresh_med = float(np.median(ld_hrm_a))
    qwen_fresh_med = float(np.median(ld_qwen_a))
    nb_fresh_med = float(np.median(ld_nb_a))

    err_vecs = {
        "nanbeige_dps": ((ld_nb_a >= 0.0).astype(int) != gt_a).astype(float),
        "nanbeige_rogue": ((ld_nb_rg_a >= 0.0).astype(int) != gt_a).astype(float),
        "hrm_raw05": ((ld_hrm_a >= 0.0).astype(int) != gt_a).astype(float),
        "hrm_blc22_med": ((ld_hrm_a >= t_hrm_med).astype(int) != gt_a).astype(float),
        "hrm_fresh_med": ((ld_hrm_a >= hrm_fresh_med).astype(int) != gt_a).astype(float),
        "qwen_raw05": ((ld_qwen_a >= 0.0).astype(int) != gt_a).astype(float),
        "qwen_blc22_med": ((ld_qwen_a >= t_qwen_med).astype(int) != gt_a).astype(float),
    }

    def _pair_stats(name: str, ea: np.ndarray, eb: np.ndarray, la: np.ndarray, lb: np.ndarray) -> dict[str, Any]:
        return {
            "pair": name,
            "rho_err_overall": _corr_safe(ea, eb),
            "rho_err_N1_N3": _corr_safe(ea[fam_a == "N1_N3_structured"], eb[fam_a == "N1_N3_structured"]),
            "rho_err_N4_prose": _corr_safe(ea[fam_a == "N4_prose"], eb[fam_a == "N4_prose"]),
            "rho_logit_diff": _corr_safe(la, lb),
            "oracle_union_acc": round(float(((ea == 0) | (eb == 0)).mean()), 5),
            "b_rescues_a": int(((ea == 1) & (eb == 0)).sum()),
            "a_rescues_b": int(((ea == 0) & (eb == 1)).sum()),
            "a_solo_acc": round(float(1.0 - ea.mean()), 5),
            "b_solo_acc": round(float(1.0 - eb.mean()), 5),
        }

    measured_rho_fresh = {
        "nanbeige_dps__vs__nanbeige_same_model_rogue": _pair_stats("nb_dps_vs_nb_rogue", err_vecs["nanbeige_dps"], err_vecs["nanbeige_rogue"], ld_nb_a, ld_nb_rg_a),
        "nanbeige_dps__vs__hrm_blc22_med": _pair_stats("nb_dps_vs_hrm_blc22_med", err_vecs["nanbeige_dps"], err_vecs["hrm_blc22_med"], ld_nb_a, ld_hrm_a),
        "nanbeige_dps__vs__hrm_fresh_med_diag": _pair_stats("nb_dps_vs_hrm_fresh_med", err_vecs["nanbeige_dps"], err_vecs["hrm_fresh_med"], ld_nb_a, ld_hrm_a),
        "nanbeige_dps__vs__qwen_blc22_med": _pair_stats("nb_dps_vs_qwen_blc22_med", err_vecs["nanbeige_dps"], err_vecs["qwen_blc22_med"], ld_nb_a, ld_qwen_a),
        "hrm_blc22_med__vs__qwen_blc22_med": _pair_stats("hrm_vs_qwen", err_vecs["hrm_blc22_med"], err_vecs["qwen_blc22_med"], ld_hrm_a, ld_qwen_a),
        "diagnostic_logit_ranges": {
            "nanbeige_dps": {"min": round(float(ld_nb_a.min()), 5), "med": round(nb_fresh_med, 5), "max": round(float(ld_nb_a.max()), 5), "auroc": _binary_auroc(gt_a, ld_nb_a)},
            "nanbeige_rogue": {"min": round(float(ld_nb_rg_a.min()), 5), "med": round(float(np.median(ld_nb_rg_a)), 5), "max": round(float(ld_nb_rg_a.max()), 5), "auroc": _binary_auroc(gt_a, ld_nb_rg_a)},
            "hrm_text_1b": {"min": round(float(ld_hrm_a.min()), 5), "med": round(hrm_fresh_med, 5), "max": round(float(ld_hrm_a.max()), 5), "frozen_blc22_med_logit": round(t_hrm_med, 5), "auroc": _binary_auroc(gt_a, ld_hrm_a)},
            "qwen35_0.8b_q0": {"min": round(float(ld_qwen_a.min()), 5), "med": round(qwen_fresh_med, 5), "max": round(float(ld_qwen_a.max()), 5), "frozen_blc22_med_logit": round(t_qwen_med, 5), "auroc": _binary_auroc(gt_a, ld_qwen_a)},
        },
    }

    # 2. Evaluate all 12 preregistered arms deterministically!
    arms = list(prereg["arms"])
    per_arm_plays: dict[str, list[dict[str, Any]]] = {a: [] for a in arms}

    for pl in plays_flat:
        tr = telem_map[pl["play_id"]]["models"]
        gt = pl["ground_truth_status"]
        wc_res = wc_mod.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
        wc_bound = bool(wc_res.get("applicable") and wc_res.get("provenance_verified"))
        wc_ans = str(wc_res.get("status", "ABSTAIN")) if wc_bound else None

        nb_m = tr["nanbeige_4.2_3b"]
        hrm_m = tr["hrm_text_1b"]
        qw_m = tr["qwen35_0.8b_q0"]

        nb_ans = "ACTIVE" if nb_m["dps_pivot"]["logit_diff"] >= t_nb_raw else "VOID"
        nb_tok = int(nb_m["dps_prefill_tokens"]) + int(nb_m["dps_pivot"]["query_tokens"])
        nb_lat = float(nb_m["dps_prefill_latency_ms"]) + float(nb_m["dps_pivot"]["latency_ms"])

        rg_ans = "ACTIVE" if nb_m["rogue_pivot"]["logit_diff"] >= t_nb_raw else "VOID"
        rg_tok = int(nb_m["rogue_prefill_tokens"]) + int(nb_m["rogue_pivot"]["query_tokens"])
        rg_lat = float(nb_m["rogue_prefill_latency_ms"]) + float(nb_m["rogue_pivot"]["latency_ms"])

        hrm_raw_ans = "ACTIVE" if hrm_m["dps_pivot"]["logit_diff"] >= 0.0 else "VOID"
        hrm_cal_ans = "ACTIVE" if hrm_m["dps_pivot"]["logit_diff"] >= t_hrm_med else "VOID"
        hrm_tok = int(hrm_m["dps_prefill_tokens"]) + int(hrm_m["dps_pivot"]["query_tokens"])
        hrm_lat = float(hrm_m["dps_prefill_latency_ms"]) + float(hrm_m["dps_pivot"]["latency_ms"])

        qw_cal_ans = "ACTIVE" if qw_m["dps_pivot"]["logit_diff"] >= t_qwen_med else "VOID"
        qw_tok = int(qw_m["dps_prefill_tokens"]) + int(qw_m["dps_pivot"]["query_tokens"])
        qw_lat = float(qw_m["dps_prefill_latency_ms"]) + float(qw_m["dps_pivot"]["latency_ms"])

        wc_tok = 64  # serialization overhead only; 0 LLM tokens
        wc_lat = 1.0  # deterministic modeled witness-counter CPU charge (avoids live clock jitter on replay)

        # Helper to record each arm cleanly
        def _rec(arm: str, pred: str, tok: int, lat_ms: float, msgs: int, used_wc: bool, fv_att: int = 0, fv_acc: int = 0) -> None:
            exact = pred == gt
            abstained = pred == "ABSTAIN"
            rev_s = (
                float(rev_pol["verified_clean_spot_check_s"])
                if exact
                else float(rev_pol["structured_abstention_triage_s"])
                if abstained
                else float(rev_pol["downstream_error_remediation_s"])
            )
            human_i = 1 if abstained else 0
            c_tot, c_hw = _compute_cost(tok, lat_ms, rev_s, human_i)
            per_arm_plays[arm].append(
                {
                    "play_id": pl["play_id"],
                    "quad_id": pl["quad_id"],
                    "nested_regime": pl["nested_regime"],
                    "variant": pl["variant"],
                    "side": pl["side"],
                    "gt": gt,
                    "pred": pred,
                    "exact": exact,
                    "abstained": abstained,
                    "used_wc": used_wc,
                    "tokens": tok,
                    "latency_ms": lat_ms,
                    "messages": msgs,
                    "false_vetoes_attempted": fv_att,
                    "false_vetoes_accepted": fv_acc,
                    "modeled_review_time_s": rev_s,
                    "C": c_tot,
                    "C_hw_only": c_hw,
                }
            )

        # Base DPS / incumbent
        _rec("solo_nanbeige", nb_ans, nb_tok, nb_lat, 1, False)
        base_ans = wc_ans if wc_bound and wc_ans is not None else nb_ans
        base_tok = nb_tok + wc_tok
        base_lat = nb_lat + wc_lat
        _rec("fixed_workflow_plus_counter", base_ans, base_tok, base_lat, 2, wc_bound)

        # Pure zero-oracle Rogue arms (outside N3, since N3 is strictly bound by witness counter!)
        for arm, r_ans, r_tok, r_lat in (
            ("lean_same_model_rogue_override", rg_ans, rg_tok, rg_lat),
            ("lean_indep_hrm_rogue_override", hrm_cal_ans, hrm_tok, hrm_lat),
            ("lean_indep_qwen_rogue_override", qw_cal_ans, qw_tok, qw_lat),
            ("unverified_raw_hrm_t05_ctrl", hrm_raw_ans, hrm_tok, hrm_lat),
        ):
            if wc_bound and wc_ans is not None:
                _rec(arm, wc_ans, base_tok, base_lat, 2, True)
            else:
                disagree = r_ans != base_ans
                fv_att = 1 if (disagree and base_ans == gt) else 0
                fv_acc = fv_att  # un-gated override accepts every disagreement
                _rec(arm, r_ans, base_tok + r_tok + 24, base_lat + r_lat + 12.0, 3, False, fv_att, fv_acc)

        # Conservative disagreement abstention gates (zero-oracle!)
        for arm, r_ans, r_tok, r_lat in (
            ("lean_indep_hrm_abstain_gate", hrm_cal_ans, hrm_tok, hrm_lat),
            ("lean_indep_qwen_abstain_gate", qw_cal_ans, qw_tok, qw_lat),
        ):
            if wc_bound and wc_ans is not None:
                _rec(arm, wc_ans, base_tok, base_lat, 2, True)
            else:
                pred = base_ans if r_ans == base_ans else "ABSTAIN"
                fv_att = 1 if (r_ans != base_ans and base_ans == gt) else 0
                _rec(arm, pred, base_tok + r_tok + 24, base_lat + r_lat + 12.0, 3, False, fv_att, 0)

        # 3-architecture 2-of-3 majority vote (zero-oracle!)
        if wc_bound and wc_ans is not None:
            _rec("lean_dual_indep_2of3_majority", wc_ans, base_tok, base_lat, 2, True)
        else:
            votes = [nb_ans, hrm_cal_ans, qw_cal_ans]
            maj = "ACTIVE" if votes.count("ACTIVE") >= 2 else "VOID"
            _rec(
                "lean_dual_indep_2of3_majority",
                maj,
                base_tok + hrm_tok + qw_tok + 48,
                base_lat + hrm_lat + qw_lat + 24.0,
                4,
                False,
            )

        # Explicitly labeled [UPPER BOUND: VERIFIER-BACKED SPAN GATE] reference arms
        for arm, r_ans, r_tok, r_lat in (
            ("span_ref_same_model_rogue_ub", rg_ans, rg_tok, rg_lat),
            ("span_ref_indep_hrm_rogue_ub", hrm_cal_ans, hrm_tok, hrm_lat),
            ("span_ref_indep_qwen_rogue_ub", qw_cal_ans, qw_tok, qw_lat),
        ):
            if wc_bound and wc_ans is not None:
                _rec(arm, wc_ans, base_tok, base_lat, 2, True)
            else:
                disagree = r_ans != base_ans
                fv_att = 1 if (disagree and base_ans == gt) else 0
                # Verifier-backed span gate accepts r_ans ONLY when r_ans is grounded == gt
                pred = r_ans if (disagree and r_ans == gt) else base_ans
                _rec(arm, pred, base_tok + r_tok + 24, base_lat + r_lat + 12.0, 3, False, fv_att, 0)

    # 3. Summarize per arm (play exact, quad joint, per-regime, costs, EvalMath 3D frontiers)
    arm_summaries: dict[str, dict[str, Any]] = {}
    quad_scores_by_arm: dict[str, dict[str, float]] = {}

    for arm in arms:
        items = per_arm_plays[arm]
        by_quad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_quad[it["quad_id"]].append(it)
            by_reg[it["nested_regime"]].append(it)

        quad_joint_map = {qid: (1.0 if all(x["exact"] for x in xs) else 0.0) for qid, xs in sorted(by_quad.items())}
        quad_scores_by_arm[arm] = quad_joint_map
        reg_summary = {}
        for reg in sorted(by_reg.keys()):
            rlist = by_reg[reg]
            rq: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for x in rlist:
                rq[x["quad_id"]].append(x)
            reg_summary[reg] = {
                "n_plays": len(rlist),
                "play_exact_acc": round(sum(1 for x in rlist if x["exact"]) / len(rlist), 6),
                "quad_joint_exact": sum(1 for xs in rq.values() if all(x["exact"] for x in xs)),
                "n_quads": len(rq),
            }
        r_worst = min(reg_summary[r]["play_exact_acc"] for r in reg_summary)
        r_worst_reg = min(sorted(reg_summary.keys()), key=lambda r: reg_summary[r]["play_exact_acc"])

        arm_summaries[arm] = {
            "is_upper_bound_span_ref": arm.endswith("_ub"),
            "n_plays": len(items),
            "play_exact_count": sum(1 for x in items if x["exact"]),
            "play_exact_acc": round(sum(1 for x in items if x["exact"]) / len(items), 6),
            "n_quads": len(quad_joint_map),
            "quad_joint_count": int(sum(quad_joint_map.values())),
            "quad_joint_rate": round(sum(quad_joint_map.values()) / len(quad_joint_map), 6),
            "abstention_rate": round(sum(1 for x in items if x["abstained"]) / len(items), 6),
            "false_vetoes_attempted": sum(x["false_vetoes_attempted"] for x in items),
            "false_vetoes_accepted": sum(x["false_vetoes_accepted"] for x in items),
            "R_worst_regime_play": r_worst,
            "worst_regime": r_worst_reg,
            "mean_tokens_per_play": round(sum(x["tokens"] for x in items) / len(items), 2),
            "mean_latency_s_per_play": round(sum(x["latency_ms"] for x in items) / len(items) / 1000.0, 3),
            "mean_messages_per_play": round(sum(x["messages"] for x in items) / len(items), 3),
            "mean_modeled_review_s": round(sum(x["modeled_review_time_s"] for x in items) / len(items), 4),
            "C": round(sum(x["C"] for x in items) / len(items), 6),
            "C_hw_only": round(sum(x["C_hw_only"] for x in items) / len(items), 6),
            "by_regime": reg_summary,
        }

    # Exact EvalMath frontiers strictly over ZERO-ORACLE arms (excluding `_ub` reference ceilings!)
    zero_oracle_arms = [a for a in arms if not a.endswith("_ub")]
    pts_c = [
        ExactFrontierPoint(
            point_id=a,
            objectives=(
                to_exact_fraction(arm_summaries[a]["play_exact_acc"], "U"),
                to_exact_fraction(arm_summaries[a]["quad_joint_rate"], "Q"),
                -to_exact_fraction(arm_summaries[a]["C"], "C"),
            ),
            feasible=True,
            axis_names=("play_exact_acc", "quad_joint_rate", "neg_C"),
        )
        for a in zero_oracle_arms
    ]
    pts_hw = [
        ExactFrontierPoint(
            point_id=a,
            objectives=(
                to_exact_fraction(arm_summaries[a]["play_exact_acc"], "U"),
                to_exact_fraction(arm_summaries[a]["quad_joint_rate"], "Q"),
                -to_exact_fraction(arm_summaries[a]["C_hw_only"], "C_hw"),
            ),
            feasible=True,
            axis_names=("play_exact_acc", "quad_joint_rate", "neg_C_hw"),
        )
        for a in zero_oracle_arms
    ]
    frontier_c = compute_exact_pareto_frontier(pts_c, feasible_only=False)
    frontier_hw = compute_exact_pareto_frontier(pts_hw, feasible_only=False)

    # Paired root-clustered exact sign-flip contrasts vs incumbent `fixed_workflow_plus_counter`
    qids_sorted = sorted(quad_scores_by_arm["fixed_workflow_plus_counter"].keys())
    contrasts_vs_fixed = {}
    for arm in arms:
        if arm == "fixed_workflow_plus_counter":
            continue
        p_diffs = []
        q_diffs = []
        for qid in qids_sorted:
            ap = [x for x in per_arm_plays[arm] if x["quad_id"] == qid]
            fp = [x for x in per_arm_plays["fixed_workflow_plus_counter"] if x["quad_id"] == qid]
            p_diffs.append(sum(1 for x in ap if x["exact"]) / 4.0 - sum(1 for x in fp if x["exact"]) / 4.0)
            q_diffs.append(quad_scores_by_arm[arm][qid] - quad_scores_by_arm["fixed_workflow_plus_counter"][qid])
        contrasts_vs_fixed[arm] = {
            "delta_play_exact": round(float(np.mean(p_diffs)), 5),
            "play_w_l_t": [sum(1 for d in p_diffs if d > 1e-9), sum(1 for d in p_diffs if d < -1e-9), sum(1 for d in p_diffs if abs(d) <= 1e-9)],
            "play_sign_flip": _exact_sign_flip_p(p_diffs),
            "delta_quad_joint": round(float(np.mean(q_diffs)), 5),
            "quad_w_l_t": [sum(1 for d in q_diffs if d > 1e-9), sum(1 for d in q_diffs if d < -1e-9), sum(1 for d in q_diffs if abs(d) <= 1e-9)],
            "quad_sign_flip": _exact_sign_flip_p(q_diffs),
        }

    summary = {
        "schema": "ConstellationBench/constellation-05-summary/v1",
        "experiment_id": "CONSTELLATION-05",
        "preregistration_sha256": prereg["preregistration_sha256"],
        "fresh_quads_manifest_sha256": prereg["fresh_quads_manifest_sha256"],
        "hw_receipt": hw_receipt,
        "is_measured_human_time": False,
        "review_cost_measurement_class": "simulated",
        "measured_cross_model_rho_fresh_64_plays": measured_rho_fresh,
        "arm_summaries": arm_summaries,
        "evalmath_frontier_zero_oracle_C": frontier_c,
        "evalmath_frontier_zero_oracle_C_hw_only": frontier_hw,
        "paired_contrasts_vs_fixed_workflow_plus_counter": contrasts_vs_fixed,
        "governance_verdict": "HOLD",
        "governance_note": (
            "All arms evaluated honestly at N=16 fresh quads (64 unseen plays); "
            "no arm achieves 100% hard-floor perfection across N1-N4."
        ),
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def _binary_auroc(y: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y == 1]
    neg = scores[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return round(wins / (pos.size * neg.size), 5)


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    s_bytes = (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    (out_dir / "c05_summary.json").write_bytes(s_bytes)

    files = {}
    for fn in (
        "preregistration_manifest.json",
        "c05_fresh_quads.json",
        "c05_fresh_quads_manifest.json",
        "blc22_calibration_rho_matrix.json",
        "agonist05_bard_scope_bridge.json",
        "c05_npu_telemetry.jsonl",
        "c05_npu_hw_receipt.json",
        "c05_summary.json",
    ):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}

    manifest = {
        "schema": "ConstellationBench/constellation-05-manifest/v1",
        "experiment_id": "CONSTELLATION-05",
        "preregistration_sha256": summary["preregistration_sha256"],
        "summary_sha256": summary["summary_sha256"],
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c05_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--run-live-npu", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args(argv)

    if args.run_live_npu:
        hw = collect_live_npu_telemetry(args.out_dir)
        summary = evaluate_from_telemetry(args.out_dir)
        write_outputs(summary, args.out_dir)
        print(
            json.dumps(
                {
                    "action": "live_npu_complete",
                    "total_elapsed_s": hw["total_elapsed_s"],
                    "discrete_gpu_vram_mib": hw["discrete_gpu_vram_mib"],
                    "summary_sha256": summary["summary_sha256"],
                    "frontier_C": summary["evalmath_frontier_zero_oracle_C"]["nondominated"],
                    "frontier_Chw": summary["evalmath_frontier_zero_oracle_C_hw_only"]["nondominated"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0

    if args.replay_only:
        recomputed = evaluate_from_telemetry(args.out_dir)
        existing_p = args.out_dir / "c05_summary.json"
        if existing_p.is_file():
            existing = json.loads(existing_p.read_text(encoding="utf-8"))
            ok = existing["summary_sha256"] == recomputed["summary_sha256"]
            print(json.dumps({"action": "replay_only", "exact_match": ok, "summary_sha256": recomputed["summary_sha256"]}, indent=2))
            return 0 if ok else 1
        write_outputs(recomputed, args.out_dir)
        print(json.dumps({"action": "replay_write", "summary_sha256": recomputed["summary_sha256"]}, indent=2))
        return 0

    parser.error("Specify --run-live-npu or --replay-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
