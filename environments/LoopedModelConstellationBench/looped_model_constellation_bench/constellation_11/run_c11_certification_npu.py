"""CONSTELLATION-11 Prospective Certification Runner (`M7-Tier0 + Dory 1.0-4B C08 + Selective Nanbeige 4.2-3B k=4`).

Executes read-only `EvalMath-mechanism-07 @ 67e78cd3` `open_world_completeness_gate.py`
(wrapping read-only M04 + M03) on 144 brand-new disjoint prospective plays (24 N1-N4 quads
+ 12 strictly unpooled A1 contested quads, 0 overlaps across ALL 8 prior/sealed cohorts!),
and runs live AMD XDNA2 NPU (`0 MiB` GPU VRAM, per-batch checkpointed) strictly on the
deferred plays (expect ~24 N4 plays -> ~12 min total!).

Evaluates 6 clean pruned arms against all 5 non-compensatory hard gates (`wilson_lb_070_ok`,
`zero_false_veto_ok`, `zero_unbilled_cost_ok`, `provenance_ok`, `anti_goodhart_ok`) on BOTH
unpooled strata separately!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import (
    EXPERIMENT_ID,
    PIN_BLC21_COMMIT,
    PIN_CONSTELLATION_09_COMMIT,
    PIN_MECHANISM_03_COMMIT,
    PIN_MECHANISM_04_COMMIT,
    PIN_MECHANISM_07_COMMIT,
)
from ..constellation_07.span_id_verifier import (
    format_numbered_passage,
    index_passage_spans,
    verify_span_id_citation,
)
from ..constellation_08.run_c08_cite_then_decide_npu import (
    MAX_NEW_TOKENS_CTD,
    SYS_PROMPT_CTD,
    USER_SUFFIX_CTD,
    _render_chat_prompt,
)
from ..constellation_09.run_c09_hybrid_triads_npu import _compute_cost, _open_npu_model
from ..constellation_09.span_query_relevance_gate import audit_cited_span_sufficiency
from ..constellation_09.triad_evaluator import (
    compute_point_and_certified_frontier,
    evaluate_tristate_hard_gates,
    wilson_ci_95,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_11"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])
MECH07_ROOT = Path(os.environ.get("EVALMATH_MECH07_SRC") or (SCRATCH_ROOT / "EvalMath-mechanism-07"))


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_m7_gate() -> tuple[Any, Any]:
    if str(MECH07_ROOT) not in sys.path:
        sys.path.insert(0, str(MECH07_ROOT))
    from experiments.compactrsi_mechanism_07.open_world_completeness_gate import (
        adjudicate_open_world_gated,
        verify_open_world_certificate,
    )
    return adjudicate_open_world_gated, verify_open_world_certificate


def freeze_preregistration(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    cmf = json.loads((out_dir / "c11_cohort_manifest.json").read_text(encoding="utf-8"))
    prereg = {
        "schema": "ConstellationBench/constellation-11-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-26",
        "pins": {
            "constellation_09_commit": PIN_CONSTELLATION_09_COMMIT,
            "mechanism_07_commit": PIN_MECHANISM_07_COMMIT,
            "mechanism_04_commit": PIN_MECHANISM_04_COMMIT,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
        },
        "cohort_manifest_sha256": cmf["manifest_sha256"],
        "prompt_sha256": _sha256_canonical({"sys": SYS_PROMPT_CTD, "user_suffix": USER_SUFFIX_CTD}),
        "max_new_tokens": MAX_NEW_TOKENS_CTD,
        "cohorts_pooled": False,
        "blc17_sealed_reserve_evaluated": False,
        "blc17_unsealing_authorized": False,
        "transformer_parameters_removed": 0,
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes((json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    return prereg


def run_tier0_and_live_npu(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    adj_fn, ver_fn = _import_m7_gate()
    main_q = json.loads((out_dir / "c11_prospective_24quads.json").read_text(encoding="utf-8"))
    cont_q = json.loads((out_dir / "c11_contested_12quads.json").read_text(encoding="utf-8"))
    plays = [pl for q in (main_q + cont_q) for pl in q["plays"]]

    t_all = time.perf_counter()
    tier0_records: dict[str, dict[str, Any]] = {}
    deferred: list[dict[str, Any]] = []
    for pl in plays:
        t0 = time.perf_counter()
        cert = adj_fn(pl["passage"], pl["pivot_query"])
        vr = ver_fn(pl["passage"], cert)
        assert vr["gate_certificate_verified"] is True, f"M7 cert verify failed on {pl['play_id']}: {vr}"
        cpu_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        gd = str(cert["gate_decision"])
        tier0_records[pl["play_id"]] = {
            "play_id": pl["play_id"],
            "gate_decision": gd,
            "final_verdict": cert.get("final_verdict"),
            "certificate_sha256": cert["certificate_sha256"],
            "cpu_ms": cpu_ms,
        }
        if gd not in ("CERTIFIED_CLOSED_WORLD_COMPLETE", "ABSTAIN_CONTESTED_AUTHORITY"):
            deferred.append(pl)

    print(f"[C11 Tier-0 M7] Verified {len(plays)} plays: {len(plays)-len(deferred)} handled deterministically, {len(deferred)} deferred to live XDNA2 NPU.", flush=True)

    npu_records: dict[str, dict[str, Any]] = {pl["play_id"]: {"play_id": pl["play_id"], "models": {}, "legacy_nb_logit": {}} for pl in deferred}
    ckpt_dir = out_dir / "_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, Any] = {}

    for mk in ("dory_1.0_4b", "nanbeige_4.2_3b"):
        fp = ckpt_dir / f"{mk}.jsonl"
        cached = {str(json.loads(ln)["play_id"]): json.loads(ln)["data"] for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()} if fp.is_file() else {}
        for pid, d in cached.items():
            if pid in npu_records:
                npu_records[pid]["models"][mk] = d
        todo = [pl for pl in deferred if mk not in npu_records[pl["play_id"]]["models"]]
        lg_fp = ckpt_dir / "legacy_nb_logit.jsonl"
        cached_lg = {str(json.loads(ln)["play_id"]): json.loads(ln)["data"] for ln in lg_fp.read_text(encoding="utf-8").splitlines() if ln.strip()} if (mk == "nanbeige_4.2_3b" and lg_fp.is_file()) else {}
        for pid, d in cached_lg.items():
            if pid in npu_records:
                npu_records[pid]["legacy_nb_logit"] = d
        todo_lg = [pl for pl in deferred if mk == "nanbeige_4.2_3b" and not npu_records[pl["play_id"]]["legacy_nb_logit"]]

        if not todo and not todo_lg:
            timings[mk] = {"resumed": len(cached), "gen_s": 0.0, "logit_s": 0.0}
            continue
        t_m0 = time.perf_counter()
        print(f"\n[C11 NPU] Loading {mk} (deferred={len(deferred)}, todo={len(todo)}, 0 MiB GPU VRAM)...", flush=True)
        with _open_npu_model(mk, 2) as mdl:
            t_load = time.perf_counter() - t_m0
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            prompts = [_render_chat_prompt(mdl.tok, format_numbered_passage(index_passage_spans(pl["passage"])), pl["pivot_query"]) for pl in todo]
            tg = time.perf_counter()
            for b0 in range(0, len(todo), 8):
                tb = time.perf_counter()
                bpl = todo[b0 : b0 + 8]
                bp = prompts[b0 : b0 + 8]
                outs, _ = mdl.runner.generate_batched(bp, max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=2, temperature=0.0, pad_token_id=pad_id, eos_token_ids=eos_set)
                b_ms = int(round((time.perf_counter() - tb) * 1000.0))
                per_ms = int(round(b_ms / max(1, len(bp))))
                with fp.open("a", encoding="utf-8", newline="\n") as f:
                    for off, ids in enumerate(outs):
                        pl = bpl[off]
                        rec = {"raw_output": mdl.tok.decode(ids, skip_special_tokens=True), "prompt_tokens": len(bp[off]), "gen_tokens": len(ids), "latency_ms": per_ms}
                        npu_records[pl["play_id"]]["models"][mk] = rec
                        f.write(json.dumps({"play_id": pl["play_id"], "data": rec}, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n")
                print(f"  [{mk}] {len(cached)+min(b0+8, len(todo))}/{len(deferred)} | batch={b_ms/1000:.1f}s", flush=True)
            gen_s = time.perf_counter() - tg
            logit_s = 0.0
            if mk == "nanbeige_4.2_3b" and todo_lg:
                tl = time.perf_counter()
                with lg_fp.open("a", encoding="utf-8", newline="\n") as f:
                    for pl in todo_lg:
                        tp = time.perf_counter()
                        p_yes = mdl.score_passage_queries(pl["passage"], [pl["pivot_query"]], n_loops=2)[0]
                        l_ms = int(round((time.perf_counter() - tp) * 1000.0))
                        approx_tok = len(mdl.tok.encode(pl["passage"], add_special_tokens=False)) + len(mdl.tok.encode(pl["pivot_query"], add_special_tokens=False)) + 84
                        rec_l = {"p_yes": p_yes, "approx_tokens": approx_tok, "latency_ms": l_ms}
                        npu_records[pl["play_id"]]["legacy_nb_logit"] = rec_l
                        f.write(json.dumps({"play_id": pl["play_id"], "data": rec_l}, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n")
                logit_s = time.perf_counter() - tl
                print(f"  [legacy_nb_logit] {len(deferred)}/{len(deferred)} in {logit_s:.1f}s", flush=True)
            timings[mk] = {"load_s": round(t_load, 3), "gen_s": round(gen_s, 3), "logit_s": round(logit_s, 3), "n_deferred": len(deferred)}

    t0_bytes = ("\n".join(json.dumps(tier0_records[k], sort_keys=True, ensure_ascii=True, separators=(",", ":")) for k in sorted(tier0_records)) + "\n").encode("utf-8")
    npu_bytes = ("\n".join(json.dumps(npu_records[k], sort_keys=True, ensure_ascii=True, separators=(",", ":")) for k in sorted(npu_records)) + "\n").encode("utf-8")
    (out_dir / "c11_tier0_receipts.jsonl").write_bytes(t0_bytes)
    (out_dir / "c11_npu_deferred_telemetry.jsonl").write_bytes(npu_bytes)

    hw = {
        "schema": "ConstellationBench/constellation-11-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "transformer_parameters_removed": 0,
        "n_plays_total": len(plays),
        "n_tier0_deterministic": len(plays) - len(deferred),
        "n_deferred_to_npu": len(deferred),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "model_timings": timings,
        "tier0_jsonl_sha256": hashlib.sha256(t0_bytes).hexdigest(),
        "npu_jsonl_sha256": hashlib.sha256(npu_bytes).hexdigest(),
    }
    (out_dir / "c11_npu_hw_receipt.json").write_bytes((json.dumps(hw, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    return hw


def _eval_stratum(plays: Sequence[Mapping[str, Any]], t0: Mapping[str, Any], npu: Mapping[str, Any], rev_pol: Mapping[str, Any], name: str) -> dict[str, Any]:
    arm_names = [
        "tier0_m7_only",
        "m7_nb42_logit_legacy",
        "m7_nb42_k4_only",
        "m7_dory_only_no_nb",
        "optimal_hybrid_m7_dory_sel_nb",
        "m7_ungrounded_veto_ablation",
    ]
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
    for pl in plays:
        pid, gt = pl["play_id"], pl["ground_truth_status"]
        t0r = t0[pid]
        gd = t0r["gate_decision"]

        def _rec(arm: str, pred: str, tok: int, lat_ms: float, msgs: int, proof_ok: bool, fv_att: int = 0, fv_acc: int = 0, esc: bool = False) -> None:
            exact = pred == gt
            ab = pred == "ABSTAIN"
            rev_s = float(rev_pol["verified_clean_spot_check_s"]) if (exact and not ab) else float(rev_pol["structured_abstention_triage_s"]) if ab else float(rev_pol["downstream_error_remediation_s"])
            hi = 1 if (ab and gt != "ABSTAIN") else 0
            c_tot, c_hw = _compute_cost(tok, lat_ms, rev_s, hi)
            per_arm[arm].append({"play_id": pid, "quad_id": pl["quad_id"], "nested_regime": pl["nested_regime"], "gt": gt, "pred": pred, "exact": exact, "proof_verified": proof_ok, "evid_checked_exact": bool(exact and proof_ok), "abstained": ab, "escalated": esc, "tokens": tok, "latency_ms": lat_ms, "messages": msgs, "unbilled_fallback_plays": 0, "false_vetoes_attempted": fv_att, "false_vetoes_accepted": fv_acc, "C": c_tot, "C_hw_only": c_hw})

        if gd == "CERTIFIED_CLOSED_WORLD_COMPLETE":
            ans = str(t0r["final_verdict"])
            for a in arm_names:
                _rec(a, ans, 64, 2.0, 1, True)
        elif gd == "ABSTAIN_CONTESTED_AUTHORITY":
            for a in arm_names:
                _rec(a, "ABSTAIN", 64, 2.0, 1, True)
        else:
            _rec("tier0_m7_only", "ABSTAIN", 64, 2.0, 1, True)
            nr = npu[pid]
            sps = index_passage_spans(pl["passage"])
            lg = nr["legacy_nb_logit"]
            _rec("m7_nb42_logit_legacy", "ACTIVE" if float(lg["p_yes"]) >= 0.5 else "VOID", 64 + int(lg["approx_tokens"]), 2.0 + float(lg["latency_ms"]), 2, False, esc=True)

            d_g, n_g = nr["models"]["dory_1.0_4b"], nr["models"]["nanbeige_4.2_3b"]
            t1, l1 = int(d_g["prompt_tokens"]) + int(d_g["gen_tokens"]), float(d_g["latency_ms"])
            t2, l2 = int(n_g["prompt_tokens"]) + int(n_g["gen_tokens"]), float(n_g["latency_ms"])
            v1 = verify_span_id_citation(pl["passage"], sps, d_g["raw_output"], enforce_no_dump_all=True, max_cited_ids=3)
            a1 = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], v1)
            v2 = verify_span_id_citation(pl["passage"], sps, n_g["raw_output"], enforce_no_dump_all=True, max_cited_ids=(4 if len(sps) >= 6 else 3))

            _rec("m7_dory_only_no_nb", v1["predicted_status"] if v1["accepted"] else "ABSTAIN", 64 + t1, 2.0 + l1, 2, v1["accepted"], esc=True)
            _rec("m7_nb42_k4_only", v2["predicted_status"] if v2["accepted"] else "ABSTAIN", 64 + t2, 2.0 + l2, 2, v2["accepted"], esc=True)

            if v1["accepted"] and a1["sufficient"]:
                _rec("optimal_hybrid_m7_dory_sel_nb", v1["predicted_status"], 64 + t1, 2.0 + l1, 2, True, esc=True)
            else:
                _rec("optimal_hybrid_m7_dory_sel_nb", v2["predicted_status"] if v2["accepted"] else "ABSTAIN", 64 + t1 + t2 + 24, 2.0 + l1 + l2 + 12.0, 3, v2["accepted"], esc=True)

            unv_dis = v2["json_valid"] and v2["predicted_status"] != v1["predicted_status"]
            pred_u = v2["predicted_status"] if unv_dis else v1["predicted_status"]
            fvu = int(v1["predicted_status"] == gt and pred_u != gt)
            _rec("m7_ungrounded_veto_ablation", pred_u, 64 + t1 + t2 + 24, 2.0 + l1 + l2 + 12.0, 3, False, fvu, fvu, esc=True)

    arm_sum: dict[str, Any] = {}
    for a in arm_names:
        items = per_arm[a]
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_q[it["quad_id"]].append(it)
        q_ev = sum(1 for xs in by_q.values() if all(x["evid_checked_exact"] for x in xs))
        vi = [x for x in items if x["gt"] == "VOID"]
        ai = [x for x in items if x["gt"] == "ACTIVE"]
        abi = [x for x in items if x["gt"] == "ABSTAIN"]
        s = {
            "n_plays": len(items),
            "n_quads": len(by_q),
            "play_exact_count": sum(1 for x in items if x["exact"]),
            "play_exact_acc": round(sum(1 for x in items if x["exact"]) / len(items), 6),
            "evid_checked_play_count": sum(1 for x in items if x["evid_checked_exact"]),
            "evid_checked_play_acc": round(sum(1 for x in items if x["evid_checked_exact"]) / len(items), 6),
            "quad_evid_joint_count": q_ev,
            "quad_evid_joint_rate": round(q_ev / len(by_q), 6),
            "quad_joint_wilson95": wilson_ci_95(q_ev, len(by_q)),
            "void_specificity": round(sum(1 for x in vi if x["exact"]) / len(vi), 6) if vi else 1.0,
            "active_recall": round(sum(1 for x in ai if x["exact"]) / len(ai), 6) if ai else 1.0,
            "abstain_recall": round(sum(1 for x in abi if x["exact"]) / len(abi), 6) if abi else None,
            "provenance_coverage_rate": round(sum(1 for x in items if x["proof_verified"] or x["abstained"]) / len(items), 6),
            "escalation_rate": round(sum(1 for x in items if x["escalated"]) / len(items), 6),
            "unbilled_fallback_plays": 0,
            "false_vetoes_attempted": sum(x["false_vetoes_attempted"] for x in items),
            "false_vetoes_accepted": sum(x["false_vetoes_accepted"] for x in items),
            "mean_tokens_per_play": round(sum(x["tokens"] for x in items) / len(items), 2),
            "mean_latency_s_per_play": round(sum(x["latency_ms"] for x in items) / len(items) / 1000.0, 3),
            "C": round(sum(x["C"] for x in items) / len(items), 6),
            "C_hw_only": round(sum(x["C_hw_only"] for x in items) / len(items), 6),
        }
        s["hard_gates"] = evaluate_tristate_hard_gates(s)
        arm_sum[a] = s

    f_hw = compute_point_and_certified_frontier(arm_names, per_arm, arm_sum, cost_key="C_hw_only")
    f_c = compute_point_and_certified_frontier(arm_names, per_arm, arm_sum, cost_key="C")
    return {"stratum_name": name, "arm_summaries": arm_sum, "frontier_C_hw_only": f_hw, "frontier_C": f_c}


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    hw = json.loads((out_dir / "c11_npu_hw_receipt.json").read_text(encoding="utf-8"))
    t0_p, npu_p = out_dir / "c11_tier0_receipts.jsonl", out_dir / "c11_npu_deferred_telemetry.jsonl"
    if _sha256_file(t0_p) != hw["tier0_jsonl_sha256"] or _sha256_file(npu_p) != hw["npu_jsonl_sha256"]:
        raise ValueError("C11 telemetry SHA-256 mismatch!")
    t0 = {json.loads(ln)["play_id"]: json.loads(ln) for ln in t0_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    npu = {json.loads(ln)["play_id"]: json.loads(ln) for ln in npu_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    main_q = json.loads((out_dir / "c11_prospective_24quads.json").read_text(encoding="utf-8"))
    cont_q = json.loads((out_dir / "c11_contested_12quads.json").read_text(encoding="utf-8"))

    sm = _eval_stratum([p for q in main_q for p in q["plays"]], t0, npu, prereg["modeled_review_time_policy_s"], "N1_N4_prospective_24q")
    sc = _eval_stratum([p for q in cont_q for p in q["plays"]], t0, npu, prereg["modeled_review_time_policy_s"], "A1_contested_abstain_12q")
    adm_main = sm["frontier_C_hw_only"]["hard_gate_admissible_arms"]
    adm_cont = sc["frontier_C_hw_only"]["hard_gate_admissible_arms"]
    cleared_both = sorted(set(adm_main) & set(adm_cont))
    summary = {
        "schema": "ConstellationBench/constellation-11-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw,
        "cohorts_pooled": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "transformer_parameters_removed": 0,
        "blc17_sealed_reserve_evaluated": False,
        "blc17_unsealing_authorized": False,
        "strata": {"N1_N4_prospective_24q": sm, "A1_contested_abstain_12q": sc},
        "arms_clearing_5_of_5_gates_both_strata": cleared_both,
        "governance_verdict": "PROSPECTIVE_5_OF_5_HARD_GATES_CLEARED_PENDING_HUMAN_PI_REVIEW" if cleared_both else "HOLD",
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c11_summary.json").write_bytes((json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8"))
    files = {}
    for fn in ("c11_prospective_24quads.json", "c11_contested_12quads.json", "c11_cohort_manifest.json", "preregistration_manifest.json", "c11_tier0_receipts.jsonl", "c11_npu_deferred_telemetry.jsonl", "c11_npu_hw_receipt.json", "c11_summary.json"):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    mf = {"schema": "ConstellationBench/constellation-11-manifest/v1", "experiment_id": EXPERIMENT_ID, "preregistration_sha256": summary["preregistration_sha256"], "summary_sha256": summary["summary_sha256"], "total_bytes": sum(v["bytes"] for v in files.values()), "files": files}
    mf["manifest_sha256"] = _sha256_canonical(mf)
    (out_dir / "c11_manifest.json").write_bytes((json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--freeze-prereg", action="store_true")
    ap.add_argument("--run-live-npu", action="store_true")
    ap.add_argument("--replay-only", action="store_true")
    args = ap.parse_args(argv)
    if args.freeze_prereg:
        print(json.dumps({"preregistration_sha256": freeze_preregistration(args.out_dir)["preregistration_sha256"]}, indent=2))
        return 0
    if args.run_live_npu:
        hw = run_tier0_and_live_npu(args.out_dir)
        summ = evaluate_from_telemetry(args.out_dir)
        write_outputs(summ, args.out_dir)
        print(json.dumps({"action": "c11_live_complete", "elapsed_s": hw["total_elapsed_s"], "verdict": summ["governance_verdict"], "cleared_both": summ["arms_clearing_5_of_5_gates_both_strata"], "summary_sha256": summ["summary_sha256"]}, indent=2), flush=True)
        return 0
    if args.replay_only:
        rec = evaluate_from_telemetry(args.out_dir)
        ep = args.out_dir / "c11_summary.json"
        if ep.is_file():
            ok = json.loads(ep.read_text(encoding="utf-8"))["summary_sha256"] == rec["summary_sha256"]
            print(json.dumps({"action": "replay_only", "exact_match": ok, "summary_sha256": rec["summary_sha256"]}, indent=2))
            return 0 if ok else 1
        write_outputs(rec, args.out_dir)
        return 0
    ap.error("Specify --freeze-prereg, --run-live-npu, or --replay-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
