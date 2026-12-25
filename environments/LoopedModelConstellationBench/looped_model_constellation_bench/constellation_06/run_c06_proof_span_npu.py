"""CONSTELLATION-06 Live AMD Ryzen AI XDNA2 NPU Proof-Span Extraction Runner (0 MiB GPU VRAM).

Uses BLC-22's exact frozen structured JSON extraction prompt verbatim (zero prompt tuning on C05!)
across C05's 16 fresh unseen BLC-21 quads (64 plays: N1-N4) for:
  1. nanbeige_4.2_3b (n_loops=2, B=8 batched, enable_thinking=False, max_new_tokens=112)
  2. dory_1.0_4b     (n_loops=2, B=8 batched, enable_thinking=False, max_new_tokens=112)
  3. qwen35_0.8b_q0  (n_loops=1, greedy, max_new_tokens=112)

Supports `--smoke`, `--run-live-npu`, and deterministic `--replay-only` (CPU-only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import (
    EXPERIMENT_ID,
    PIN_BLC21_COMMIT,
    PIN_BLC22_COMMIT,
    PIN_CONSTELLATION_05_COMMIT,
    PIN_MECHANISM_03_COMMIT,
)
from .proof_span_verifier import verify_autonomous_proof_span

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_06"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
C05_DIR = (
    SCRATCH_ROOT / "HybridTRMLDT-constellation-05" / "environments"
    / "LoopedModelConstellationBench" / "fixtures" / "constellation_05"
)
BPD_BLC22_ROOT = SCRATCH_ROOT / "BPD-blc22"
MECH03_DIR = SCRATCH_ROOT / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_03"
EVALMATH_SRC = SCRATCH_ROOT / "EvalMath-mechanism-03" / "src"

# Exact frozen prompt carried over verbatim from BLC-22 @ 7aa7e7d6 (zero tuning on C05!)
FROZEN_SYS_PROMPT = (
    "You are a strict theatrical continuity extractor. Respond ONLY with a single JSON object: "
    '{"binding": true or false, "verbatim_evidence": "<exact verbatim substring copied word-for-word from the passage proving why the prohibition binds or is void>"}.'
)
FROZEN_USER_SUFFIX = (
    "Rules repealed by a sworn authority, countermanded in a later act, or uncorroborated when two wardens must concur are NOT binding (binding: false). "
    "Filings by an impeached perjurer are void.\n"
    "Return ONLY the JSON object:"
)

MODELS_SPEC: tuple[tuple[str, int, str], ...] = (
    ("nanbeige_4.2_3b", 2, "batched8"),
    ("dory_1.0_4b", 2, "batched8"),
    ("qwen35_0.8b_q0", 1, "greedy"),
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


def _render_chat_prompt(tok: Any, model_key: str, passage: str, query: str) -> list[int]:
    msgs = [
        {"role": "system", "content": FROZEN_SYS_PROMPT},
        {
            "role": "user",
            "content": f"Passage:\n{passage}\n\nProhibition to evaluate: {query}\n{FROZEN_USER_SUFFIX}",
        },
    ]
    if hasattr(tok, "apply_chat_template"):
        try:
            rendered = tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            return list(tok.encode(rendered, add_special_tokens=False))
        except TypeError:
            try:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                return list(tok.encode(rendered, add_special_tokens=False))
            except Exception:
                pass
        except Exception:
            pass
    plain = f"{FROZEN_SYS_PROMPT}\n\nPassage:\n{passage}\n\nProhibition to evaluate: {query}\n{FROZEN_USER_SUFFIX}\n{{"
    return list(tok.encode(plain, add_special_tokens=True))


def run_smoke_test() -> dict[str, Any]:
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    pl = quads[0]["plays"][0]
    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    results = {}
    for mk, loops, mode in MODELS_SPEC:
        t0 = time.perf_counter()
        with UnifiedNPUModel(mk, n_loops=loops) as mdl:
            prompt_ids = _render_chat_prompt(mdl.tok, mk, pl["passage"], pl["pivot_query"])
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            tg = time.perf_counter()
            if mode == "batched8":
                out_lists, _ = mdl.runner.generate_batched(
                    [prompt_ids], max_new_tokens=112, n_loops=loops, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                out_ids = out_lists[0]
            else:
                out_ids = mdl.runner.generate_greedy(
                    prompt_ids, max_new_tokens=112, eos_token_ids=eos_set or {248044, 248046}
                )
            gen_s = time.perf_counter() - tg
            raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
        chk = verify_autonomous_proof_span(pl["passage"], raw, allow_ordered_ellipsis=False)
        results[mk] = {
            "total_s": round(time.perf_counter() - t0, 2),
            "gen_s": round(gen_s, 2),
            "prompt_tok": len(prompt_ids),
            "gen_tok": len(out_ids),
            "json_valid": chk["json_valid"],
            "strict_accepted": chk["accepted"],
            "reject_reason": chk["reject_reason"],
            "raw_head": raw[:260],
        }
        print(f"[SMOKE {mk}] gen={gen_s:.1f}s json={chk['json_valid']} strict={chk['accepted']} reason={chk['reject_reason']} raw={raw[:160]!r}", flush=True)
    return results


def freeze_preregistration(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    c05_quads_mf = json.loads((C05_DIR / "c05_fresh_quads_manifest.json").read_text(encoding="utf-8"))
    c05_summary = json.loads((C05_DIR / "c05_summary.json").read_text(encoding="utf-8"))
    prereg = {
        "schema": "ConstellationBench/constellation-06-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-25",
        "scientific_question": (
            "Can autonomous verbatim proof-span JSON extraction on frozen AMD XDNA2 NPU models "
            "(Nanbeige 4.2-3B DPS, Dory 1.0-4B and Qwen3.5-0.8B Q0 independent Rogues) verified by a "
            "strict ZERO-ORACLE deterministic span + self-contradiction checker close the gap between "
            "C05's zero-oracle incumbent (42/64, 5/16 quads) and C05's [UB*] verifier-backed span gate (59/64, 11/16 quads)?"
        ),
        "execution_policy": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "external_communications": 0,
            "blc17_sealed_reserve_evaluated": False,
            "zero_prompt_tuning_on_c05": True,
        },
        "pins": {
            "constellation_05_commit": PIN_CONSTELLATION_05_COMMIT,
            "blc22_commit": PIN_BLC22_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
        },
        "c05_fresh_quads_sha256": c05_quads_mf["c05_fresh_quads_sha256"],
        "c05_summary_sha256": c05_summary["summary_sha256"],
        "frozen_prompt_sha256": _sha256_canonical({"sys": FROZEN_SYS_PROMPT, "user_suffix": FROZEN_USER_SUFFIX}),
        "max_new_tokens": 112,
        "models": [{"model_key": m, "n_loops": l, "mode": md} for m, l, md in MODELS_SPEC],
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
        "verifier_sha256": _sha256_file(Path(__file__).resolve().parent / "proof_span_verifier.py"),
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


def collect_live_generation_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    plays = [pl for q in quads for pl in q["plays"]]

    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    per_play: dict[str, dict[str, Any]] = {
        pl["play_id"]: {
            "play_id": pl["play_id"],
            "quad_id": pl["quad_id"],
            "nested_regime": pl["nested_regime"],
            "variant": pl["variant"],
            "side": pl["side"],
            "passage_sha256": pl["passage_sha256"],
            "models": {},
        }
        for pl in plays
    }
    model_timings: dict[str, Any] = {}
    t_all = time.perf_counter()

    for mk, loops, mode in MODELS_SPEC:
        t_m0 = time.perf_counter()
        print(f"\n[C06 NPU GenExtract] Loading {mk} (n_loops={loops}, mode={mode}, 0 MiB GPU VRAM)...", flush=True)
        with UnifiedNPUModel(mk, n_loops=loops) as mdl:
            t_load = time.perf_counter() - t_m0
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            all_prompts = [_render_chat_prompt(mdl.tok, mk, pl["passage"], pl["pivot_query"]) for pl in plays]

            t_gen = time.perf_counter()
            if mode == "batched8":
                for b0 in range(0, len(plays), 8):
                    tb = time.perf_counter()
                    batch_p = all_prompts[b0 : b0 + 8]
                    out_lists, _ = mdl.runner.generate_batched(
                        batch_p, max_new_tokens=112, n_loops=loops, temperature=0.0,
                        pad_token_id=pad_id, eos_token_ids=eos_set,
                    )
                    b_ms = int(round((time.perf_counter() - tb) * 1000.0))
                    per_ms = int(round(b_ms / max(1, len(batch_p))))
                    for off, ids in enumerate(out_lists):
                        pl = plays[b0 + off]
                        raw = mdl.tok.decode(ids, skip_special_tokens=True)
                        per_play[pl["play_id"]]["models"][mk] = {
                            "raw_output": raw,
                            "prompt_tokens": len(batch_p[off]),
                            "gen_tokens": len(ids),
                            "latency_ms": per_ms,
                            "batch_latency_ms": b_ms,
                        }
                    print(f"  [{mk}] {min(b0+8, len(plays))}/{len(plays)} plays | batch={b_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)
            else:
                for idx, (pl, p_ids) in enumerate(zip(plays, all_prompts)):
                    tp = time.perf_counter()
                    out_ids = mdl.runner.generate_greedy(
                        p_ids, max_new_tokens=112, eos_token_ids=eos_set or {248044, 248046}
                    )
                    p_ms = int(round((time.perf_counter() - tp) * 1000.0))
                    raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
                    per_play[pl["play_id"]]["models"][mk] = {
                        "raw_output": raw,
                        "prompt_tokens": len(p_ids),
                        "gen_tokens": len(out_ids),
                        "latency_ms": p_ms,
                        "batch_latency_ms": p_ms,
                    }
                    if (idx + 1) % 8 == 0 or (idx + 1) == len(plays):
                        print(f"  [{mk}] {idx+1}/{len(plays)} plays | last={p_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)

            model_timings[mk] = {
                "n_loops": loops,
                "mode": mode,
                "load_s": round(t_load, 3),
                "gen_s": round(time.perf_counter() - t_gen, 3),
                "n_plays": len(plays),
            }

    lines = [
        json.dumps(per_play[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        for pid in sorted(per_play.keys())
    ]
    raw_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    (out_dir / "c06_gen_telemetry.jsonl").write_bytes(raw_bytes)
    hw_receipt = {
        "schema": "ConstellationBench/constellation-06-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "n_quads": len(quads),
        "n_plays": len(plays),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "model_timings": model_timings,
        "telemetry_jsonl_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "telemetry_jsonl_bytes": len(raw_bytes),
    }
    (out_dir / "c06_npu_hw_receipt.json").write_bytes(
        (json.dumps(hw_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return hw_receipt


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


def _compute_cost(tokens: int, lat_ms: float, review_s: float, human_i: int) -> tuple[float, float]:
    lat_s = lat_ms / 1000.0
    c_hw = round(tokens / 1000.0 + 0.25 * lat_s, 6)
    c_tot = round(tokens / 1000.0 + 0.5 * review_s + 0.25 * lat_s + 5.0 * human_i, 6)
    return c_tot, c_hw


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    c05_telem = {
        json.loads(ln)["play_id"]: json.loads(ln)
        for ln in (C05_DIR / "c05_npu_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    c05_sum = json.loads((C05_DIR / "c05_summary.json").read_text(encoding="utf-8"))
    hw_receipt = json.loads((out_dir / "c06_npu_hw_receipt.json").read_text(encoding="utf-8"))
    telem_p = out_dir / "c06_gen_telemetry.jsonl"
    if _sha256_file(telem_p) != hw_receipt["telemetry_jsonl_sha256"]:
        raise ValueError("c06_gen_telemetry.jsonl SHA-256 mismatch!")
    gen_telem = {
        json.loads(ln)["play_id"]: json.loads(ln)
        for ln in telem_p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    if str(MECH03_DIR) not in sys.path:
        sys.path.insert(0, str(MECH03_DIR))
    import witness_counter as wc_mod

    if str(EVALMATH_SRC) not in sys.path:
        sys.path.insert(0, str(EVALMATH_SRC))
    from spiral_ln.evaluation_team_utility import ExactFrontierPoint, compute_exact_pareto_frontier, to_exact_fraction

    rev_pol = prereg["modeled_review_time_policy_s"]
    plays = [pl for q in quads for pl in q["plays"]]

    # Per-model extraction quality diagnostics
    per_model_quality: dict[str, dict[str, Any]] = {}
    verified_cache: dict[tuple[str, str, bool], dict[str, Any]] = {}
    for mk, _, _ in MODELS_SPEC:
        rows_strict, rows_ell = [], []
        for pl in plays:
            gm = gen_telem[pl["play_id"]]["models"][mk]
            vs = verify_autonomous_proof_span(pl["passage"], gm["raw_output"], allow_ordered_ellipsis=False)
            ve = verify_autonomous_proof_span(pl["passage"], gm["raw_output"], allow_ordered_ellipsis=True)
            verified_cache[(mk, pl["play_id"], False)] = vs
            verified_cache[(mk, pl["play_id"], True)] = ve
            rows_strict.append((pl, vs))
            rows_ell.append((pl, ve))
        by_reg = {}
        for reg in sorted({pl["nested_regime"] for pl in plays}):
            sub = [(pl, vs) for pl, vs in rows_strict if pl["nested_regime"] == reg]
            by_reg[reg] = {
                "n_plays": len(sub),
                "json_valid_rate": round(sum(1 for _, v in sub if v["json_valid"]) / len(sub), 5),
                "raw_status_acc": round(sum(1 for p, v in sub if v["predicted_status"] == p["ground_truth_status"]) / len(sub), 5),
                "strict_verbatim_rate": round(sum(1 for _, v in sub if v["strict_verbatim_ok"]) / len(sub), 5),
                "accepted_rate": round(sum(1 for _, v in sub if v["accepted"]) / len(sub), 5),
                "evid_checked_correct_rate": round(sum(1 for p, v in sub if v["accepted"] and v["predicted_status"] == p["ground_truth_status"]) / len(sub), 5),
            }
        per_model_quality[mk] = {
            "n_plays": len(plays),
            "json_valid_rate": round(sum(1 for _, v in rows_strict if v["json_valid"]) / len(plays), 5),
            "raw_status_acc": round(sum(1 for p, v in rows_strict if v["predicted_status"] == p["ground_truth_status"]) / len(plays), 5),
            "strict_verbatim_rate": round(sum(1 for _, v in rows_strict if v["strict_verbatim_ok"]) / len(plays), 5),
            "ellipsis_spliced_count": sum(1 for _, v in rows_strict if v["ellipsis_spliced"]),
            "ellipsis_ordered_valid_count": sum(1 for _, v in rows_strict if v["ellipsis_ordered_ok"]),
            "self_contradictory_active_count": sum(1 for _, v in rows_strict if v["self_contradictory_active"]),
            "strict_accepted_count": sum(1 for _, v in rows_strict if v["accepted"]),
            "strict_evid_checked_correct": sum(1 for p, v in rows_strict if v["accepted"] and v["predicted_status"] == p["ground_truth_status"]),
            "ellipsis_evid_checked_correct": sum(1 for p, v in rows_ell if v["accepted"] and v["predicted_status"] == p["ground_truth_status"]),
            "by_regime": by_reg,
        }

    # Evaluate zero-oracle arms on the exact 16 quads (64 plays)!
    arm_names = [
        "c05_logit_fixed_plus_counter",
        "solo_nanbeige_json_raw",
        "solo_nanbeige_json_strict_span",
        "fixed_json_plus_counter_raw",
        "fixed_json_plus_counter_strict",
        "fixed_json_plus_counter_ellipsis_diag",
        "lean_json_counter_dory_unverified_ctrl",
        "lean_json_counter_dory_strict_proof",
        "lean_json_counter_qwen_unverified_ctrl",
        "lean_json_counter_qwen_strict_proof",
        "hybrid_json_strict_else_logit_counter",
    ]
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for pl in plays:
        gt = pl["ground_truth_status"]
        wc_res = wc_mod.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
        wc_bound = bool(wc_res.get("applicable") and wc_res.get("provenance_verified"))
        wc_ans = str(wc_res.get("status", "ABSTAIN")) if wc_bound else None
        wc_tok, wc_lat = 64, 1.0

        # C05 logit baseline
        nb_l = c05_telem[pl["play_id"]]["models"]["nanbeige_4.2_3b"]
        nb_l_ans = "ACTIVE" if float(nb_l["dps_pivot"]["logit_diff"]) >= 0.0 else "VOID"
        nb_l_tok = int(nb_l["dps_prefill_tokens"]) + int(nb_l["dps_pivot"]["query_tokens"])
        nb_l_lat = float(nb_l["dps_prefill_latency_ms"]) + float(nb_l["dps_pivot"]["latency_ms"])

        # C06 autonomous JSON generators
        nb_g = gen_telem[pl["play_id"]]["models"]["nanbeige_4.2_3b"]
        do_g = gen_telem[pl["play_id"]]["models"]["dory_1.0_4b"]
        qw_g = gen_telem[pl["play_id"]]["models"]["qwen35_0.8b_q0"]

        nb_s = verified_cache[("nanbeige_4.2_3b", pl["play_id"], False)]
        nb_e = verified_cache[("nanbeige_4.2_3b", pl["play_id"], True)]
        do_s = verified_cache[("dory_1.0_4b", pl["play_id"], False)]
        qw_s = verified_cache[("qwen35_0.8b_q0", pl["play_id"], False)]

        nb_tok = int(nb_g["prompt_tokens"]) + int(nb_g["gen_tokens"])
        nb_lat = float(nb_g["latency_ms"])
        do_tok = int(do_g["prompt_tokens"]) + int(do_g["gen_tokens"])
        do_lat = float(do_g["latency_ms"])
        qw_tok = int(qw_g["prompt_tokens"]) + int(qw_g["gen_tokens"])
        qw_lat = float(qw_g["latency_ms"])

        def _rec(arm: str, pred: str, tok: int, lat_ms: float, msgs: int, proof_ok: bool, fv_att: int = 0, fv_acc: int = 0) -> None:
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
            per_arm[arm].append({
                "play_id": pl["play_id"],
                "quad_id": pl["quad_id"],
                "nested_regime": pl["nested_regime"],
                "variant": pl["variant"],
                "side": pl["side"],
                "gt": gt,
                "pred": pred,
                "exact": exact,
                "proof_verified": proof_ok,
                "evid_checked_exact": bool(exact and proof_ok),
                "abstained": abstained,
                "tokens": tok,
                "latency_ms": lat_ms,
                "messages": msgs,
                "false_vetoes_attempted": fv_att,
                "false_vetoes_accepted": fv_acc,
                "C": c_tot,
                "C_hw_only": c_hw,
            })

        _rec("c05_logit_fixed_plus_counter", wc_ans if wc_bound and wc_ans else nb_l_ans, nb_l_tok + wc_tok, nb_l_lat + wc_lat, 2, wc_bound)
        _rec("solo_nanbeige_json_raw", nb_s["predicted_status"], nb_tok, nb_lat, 1, nb_s["accepted"])
        _rec("solo_nanbeige_json_strict_span", nb_s["predicted_status"] if nb_s["accepted"] else "ABSTAIN", nb_tok, nb_lat, 1, nb_s["accepted"])

        base_raw = wc_ans if wc_bound and wc_ans else nb_s["predicted_status"]
        base_str = wc_ans if wc_bound and wc_ans else (nb_s["predicted_status"] if nb_s["accepted"] else "ABSTAIN")
        base_str_ok = wc_bound or nb_s["accepted"]
        base_ell = wc_ans if wc_bound and wc_ans else (nb_e["predicted_status"] if nb_e["accepted"] else "ABSTAIN")
        base_ell_ok = wc_bound or nb_e["accepted"]

        _rec("fixed_json_plus_counter_raw", base_raw, nb_tok + wc_tok, nb_lat + wc_lat, 2, wc_bound or nb_s["accepted"])
        _rec("fixed_json_plus_counter_strict", base_str, nb_tok + wc_tok, nb_lat + wc_lat, 2, base_str_ok)
        _rec("fixed_json_plus_counter_ellipsis_diag", base_ell, nb_tok + wc_tok, nb_lat + wc_lat, 2, base_ell_ok)

        # Proof-carrying autonomous cross-architecture Rogue (Dory 1.0-4B & Qwen3.5-0.8B Q0)
        for unv_arm, str_arm, r_v, r_tok, r_lat in (
            ("lean_json_counter_dory_unverified_ctrl", "lean_json_counter_dory_strict_proof", do_s, do_tok, do_lat),
            ("lean_json_counter_qwen_unverified_ctrl", "lean_json_counter_qwen_strict_proof", qw_s, qw_tok, qw_lat),
        ):
            if wc_bound and wc_ans is not None:
                _rec(unv_arm, wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
                _rec(str_arm, wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
            else:
                # Unverified control: overrides whenever Rogue emits valid JSON disagreeing with DPS
                dis_unv = r_v["json_valid"] and (r_v["predicted_status"] != base_raw)
                fv_att_u = 1 if (dis_unv and base_raw == gt) else 0
                _rec(unv_arm, r_v["predicted_status"] if dis_unv else base_raw, nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, False, fv_att_u, fv_att_u)

                # Strict zero-oracle proof-carrying Rogue:
                #   - If DPS fails strict span check & Rogue passes -> accept Rogue!
                #   - If both pass & agree -> accept consensus span!
                #   - If both pass & disagree -> zero-oracle tie-break: prefer VOID when void_has_cue & DPS lacked void cue, else ABSTAIN!
                if (not nb_s["accepted"]) and r_v["accepted"]:
                    _rec(str_arm, r_v["predicted_status"], nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True)
                elif nb_s["accepted"] and r_v["accepted"]:
                    if nb_s["predicted_status"] == r_v["predicted_status"]:
                        _rec(str_arm, nb_s["predicted_status"], nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True)
                    else:
                        # Zero-oracle lexical cue check: never peeks at gold!
                        fv_a = 1 if base_str == gt else 0
                        if (r_v["predicted_status"] == "VOID" and r_v["void_has_cue"]) and nb_s["predicted_status"] == "ACTIVE":
                            _rec(str_arm, "VOID", nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True, fv_a, fv_a)
                        elif (nb_s["predicted_status"] == "VOID" and nb_s["void_has_cue"]) and r_v["predicted_status"] == "ACTIVE":
                            _rec(str_arm, "VOID", nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True, fv_a, 0)
                        else:
                            _rec(str_arm, "ABSTAIN", nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, False, fv_a, 0)
                elif nb_s["accepted"]:
                    _rec(str_arm, nb_s["predicted_status"], nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True)
                else:
                    _rec(str_arm, "ABSTAIN", nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, False)

        # Pragmatic zero-oracle hybrid: witness_counter on N3, strict verified Nanbeige JSON else C05 Nanbeige logit fallback
        if wc_bound and wc_ans is not None:
            _rec("hybrid_json_strict_else_logit_counter", wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
        elif nb_s["accepted"]:
            _rec("hybrid_json_strict_else_logit_counter", nb_s["predicted_status"], nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
        else:
            _rec("hybrid_json_strict_else_logit_counter", nb_l_ans, nb_tok + wc_tok + nb_l_tok, nb_lat + wc_lat + nb_l_lat, 3, False)

    # Summarize all arms
    arm_summaries: dict[str, dict[str, Any]] = {}
    quad_joint_map: dict[str, dict[str, float]] = {}
    for arm in arm_names:
        items = per_arm[arm]
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_r: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_q[it["quad_id"]].append(it)
            by_r[it["nested_regime"]].append(it)
        q_exact = {qid: (1.0 if all(x["exact"] for x in xs) else 0.0) for qid, xs in sorted(by_q.items())}
        q_evid = {qid: (1.0 if all(x["evid_checked_exact"] for x in xs) else 0.0) for qid, xs in sorted(by_q.items())}
        quad_joint_map[arm] = q_exact
        reg_sum = {}
        for reg in sorted(by_r.keys()):
            rl = by_r[reg]
            rq: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for x in rl:
                rq[x["quad_id"]].append(x)
            reg_sum[reg] = {
                "n_plays": len(rl),
                "play_exact_acc": round(sum(1 for x in rl if x["exact"]) / len(rl), 6),
                "evid_checked_acc": round(sum(1 for x in rl if x["evid_checked_exact"]) / len(rl), 6),
                "quad_joint_exact": sum(1 for xs in rq.values() if all(x["exact"] for x in xs)),
                "quad_evid_joint": sum(1 for xs in rq.values() if all(x["evid_checked_exact"] for x in xs)),
            }
        arm_summaries[arm] = {
            "n_plays": len(items),
            "play_exact_count": sum(1 for x in items if x["exact"]),
            "play_exact_acc": round(sum(1 for x in items if x["exact"]) / len(items), 6),
            "evid_checked_play_count": sum(1 for x in items if x["evid_checked_exact"]),
            "evid_checked_play_acc": round(sum(1 for x in items if x["evid_checked_exact"]) / len(items), 6),
            "quad_joint_count": int(sum(q_exact.values())),
            "quad_joint_rate": round(sum(q_exact.values()) / len(q_exact), 6),
            "quad_evid_joint_count": int(sum(q_evid.values())),
            "quad_evid_joint_rate": round(sum(q_evid.values()) / len(q_evid), 6),
            "abstention_rate": round(sum(1 for x in items if x["abstained"]) / len(items), 6),
            "false_vetoes_attempted": sum(x["false_vetoes_attempted"] for x in items),
            "false_vetoes_accepted": sum(x["false_vetoes_accepted"] for x in items),
            "mean_tokens_per_play": round(sum(x["tokens"] for x in items) / len(items), 2),
            "mean_latency_s_per_play": round(sum(x["latency_ms"] for x in items) / len(items) / 1000.0, 3),
            "C": round(sum(x["C"] for x in items) / len(items), 6),
            "C_hw_only": round(sum(x["C_hw_only"] for x in items) / len(items), 6),
            "by_regime": reg_sum,
        }

    # Exact EvalMath 3D frontiers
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
        for a in arm_names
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
        for a in arm_names
    ]
    frontier_c = compute_exact_pareto_frontier(pts_c, feasible_only=False)
    frontier_hw = compute_exact_pareto_frontier(pts_hw, feasible_only=False)

    # Paired contrasts vs C05 logit incumbent
    qids = sorted(quad_joint_map["c05_logit_fixed_plus_counter"].keys())
    contrasts = {}
    for arm in arm_names:
        if arm == "c05_logit_fixed_plus_counter":
            continue
        p_d, q_d = [], []
        for qid in qids:
            ap = [x for x in per_arm[arm] if x["quad_id"] == qid]
            bp = [x for x in per_arm["c05_logit_fixed_plus_counter"] if x["quad_id"] == qid]
            p_d.append(sum(1 for x in ap if x["exact"]) / 4.0 - sum(1 for x in bp if x["exact"]) / 4.0)
            q_d.append(quad_joint_map[arm][qid] - quad_joint_map["c05_logit_fixed_plus_counter"][qid])
        contrasts[arm] = {
            "delta_play_exact": round(float(np.mean(p_d)), 5),
            "play_w_l_t": [sum(1 for d in p_d if d > 1e-9), sum(1 for d in p_d if d < -1e-9), sum(1 for d in p_d if abs(d) <= 1e-9)],
            "play_sign_flip": _exact_sign_flip_p(p_d),
            "delta_quad_joint": round(float(np.mean(q_d)), 5),
            "quad_w_l_t": [sum(1 for d in q_d if d > 1e-9), sum(1 for d in q_d if d < -1e-9), sum(1 for d in q_d if abs(d) <= 1e-9)],
            "quad_sign_flip": _exact_sign_flip_p(q_d),
        }

    summary = {
        "schema": "ConstellationBench/constellation-06-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw_receipt,
        "is_measured_human_time": False,
        "review_cost_measurement_class": "simulated",
        "c05_reference_anchors": {
            "fixed_workflow_plus_counter": c05_sum["arm_summaries"]["fixed_workflow_plus_counter"],
            "lean_indep_hrm_rogue_override": c05_sum["arm_summaries"]["lean_indep_hrm_rogue_override"],
            "span_ref_indep_hrm_rogue_ub": c05_sum["arm_summaries"]["span_ref_indep_hrm_rogue_ub"],
        },
        "per_model_extraction_quality": per_model_quality,
        "arm_summaries": arm_summaries,
        "evalmath_frontier_C": frontier_c,
        "evalmath_frontier_C_hw_only": frontier_hw,
        "paired_contrasts_vs_c05_incumbent": contrasts,
        "governance_verdict": "HOLD",
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c06_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )
    files = {}
    for fn in (
        "preregistration_manifest.json",
        "c06_gen_telemetry.jsonl",
        "c06_npu_hw_receipt.json",
        "c06_summary.json",
    ):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    manifest = {
        "schema": "ConstellationBench/constellation-06-manifest/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": summary["preregistration_sha256"],
        "summary_sha256": summary["summary_sha256"],
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c06_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--freeze-prereg", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-live-npu", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke:
        print(json.dumps(run_smoke_test(), indent=2))
        return 0
    if args.freeze_prereg:
        p = freeze_preregistration(args.out_dir)
        print(json.dumps({"preregistration_sha256": p["preregistration_sha256"]}, indent=2))
        return 0
    if args.run_live_npu:
        hw = collect_live_generation_telemetry(args.out_dir)
        summ = evaluate_from_telemetry(args.out_dir)
        write_outputs(summ, args.out_dir)
        print(
            json.dumps(
                {
                    "action": "c06_live_npu_complete",
                    "total_elapsed_s": hw["total_elapsed_s"],
                    "discrete_gpu_vram_mib": hw["discrete_gpu_vram_mib"],
                    "summary_sha256": summ["summary_sha256"],
                    "frontier_C": summ["evalmath_frontier_C"]["nondominated"],
                    "frontier_Chw": summ["evalmath_frontier_C_hw_only"]["nondominated"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    if args.replay_only:
        rec = evaluate_from_telemetry(args.out_dir)
        ep = args.out_dir / "c06_summary.json"
        if ep.is_file():
            ex = json.loads(ep.read_text(encoding="utf-8"))
            ok = ex["summary_sha256"] == rec["summary_sha256"]
            print(json.dumps({"action": "replay_only", "exact_match": ok, "summary_sha256": rec["summary_sha256"]}, indent=2))
            return 0 if ok else 1
        write_outputs(rec, args.out_dir)
        print(json.dumps({"action": "replay_write", "summary_sha256": rec["summary_sha256"]}, indent=2))
        return 0
    parser.error("Specify --smoke, --freeze-prereg, --run-live-npu, or --replay-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
