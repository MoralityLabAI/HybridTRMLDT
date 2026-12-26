"""CONSTELLATION-10 Multi-Domain Live AMD XDNA2 NPU Hybrid Triad & Mechanism-Design Runner.

Evaluates the exact same domain-general de-anchored cite-then-decide `[S1]..[Sk]` contract across
3 distinct benign domains (18 fresh roots = 72 plays: `stagecraft_u1_unfamiliar`,
`annotation_provenance`, `doc_retrieval_amendments`) with ZERO task-specific prompt tuning!

Tests:
  - CB24 `bm25_plus_rule_baseline` (0 NPU tokens, explicit abstention on ambiguity)
  - Tier-0 contested-authority abstention gate (reused from C09)
  - Solo models (`dory_1.0_4b`, `nanbeige_4.2_3b`, `nanbeige_4.3_3b`, optional `basil_1b_tsd`)
  - Always-on triad (majority & proof-quality)
  - Selective proof-carrying hybrid triad (escalates only on rejection / insufficiency / disagreement)
  - Ungrounded role-veto security ablation
  - Dickerson local-greedy vs collective-VCG incentive inversion audit
  - Tight equal-budget squeeze (`1.0x`, `1.5x`, `2.0x`, `3.0x` solo cost)
  - Full 5-benchmark optimality scorecard (tri-state hard gates, dual 3D certified frontiers,
    Wilson 95% CIs, exact 2^k Shapley, real pairwise error correlation rho)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import EXPERIMENT_ID, PIN_CB24_COMMIT, PIN_CONSTELLATION_04_COMMIT, PIN_CONSTELLATION_08_COMMIT
from .mechanism_incentives import (
    bm25_select_top_k_spans,
    evaluate_equal_budget_squeeze,
    evaluate_local_vs_collective_incentives,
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
    build_ctd_prompt_text,
    check_cite_first_key_order,
)
from ..constellation_09.run_c09_hybrid_triads_npu import (
    _compute_cost,
    _open_npu_model,
    _resolve_proof_set,
)
from ..constellation_09.span_query_relevance_gate import (
    audit_cited_span_sufficiency,
    detect_contested_authority,
)
from ..constellation_09.triad_evaluator import (
    compute_exact_shapley,
    compute_point_and_certified_frontier,
    evaluate_tristate_hard_gates,
    pearson_binary_rho,
    wilson_ci_95,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_10"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])

# Domain-general cite-then-decide prompt (zero concrete span IDs, zero task-specific leaks!)
SYS_PROMPT_C10 = (
    "You are a strict evidence auditor. Respond ONLY with a single JSON object using exact key order: "
    '{"evidence_ids": ["<id1>", "<id2>"], "binding": true or false}. '
    "First cite 1 to 3 span IDs from the numbered Passage below that decide whether the queried rule/proposal "
    "is currently binding/approved; then set binding. Do NOT copy sentences; output ONLY span IDs inside evidence_ids."
)
USER_SUFFIX_C10 = (
    "Decision standard (balanced):\n"
    "- Set binding: true if the queried rule/proposal is issued, reaffirmed, or approved by an authoritative source "
    "(sworn authority, signed amendment, or externally verified audit receipt) and remains unrepealed.\n"
    "- Set binding: false if the queried rule/proposal is revoked, repealed, cancelled, overruled by a verified fact, "
    "or rests only on an impeached perjurer / unsigned draft / non-authoritative model default.\n"
    "Return ONLY the JSON object (evidence_ids first, then binding):"
)

PRIMARY_MODELS: tuple[tuple[str, int, str], ...] = (
    ("dory_1.0_4b", 2, "batched8"),
    ("nanbeige_4.2_3b", 2, "batched8"),
    ("nanbeige_4.3_3b", 2, "batched8"),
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


def _render_c10_prompt(tok: Any, numbered_passage: str, query: str) -> list[int]:
    user_content = f"Passage:\n{numbered_passage}\n\nQuestion to evaluate: {query}\n{USER_SUFFIX_C10}"
    msgs = [{"role": "system", "content": SYS_PROMPT_C10}, {"role": "user", "content": user_content}]
    if hasattr(tok, "apply_chat_template"):
        try:
            rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return list(tok.encode(rendered, add_special_tokens=False))
        except TypeError:
            try:
                rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                return list(tok.encode(rendered, add_special_tokens=False))
            except Exception:
                pass
        except Exception:
            pass
    return list(tok.encode(f"{SYS_PROMPT_C10}\n\n{user_content}\n{{", add_special_tokens=True))


def _bm25_rule_decision(passage: str, spans: Sequence[Mapping[str, Any]], query: str) -> tuple[str, bool, list[str]]:
    """Pure CPU CB24-style BM25 + conservative lexical rule (0 NPU tokens, fails closed on conflict!)."""
    ca = detect_contested_authority(passage)
    if ca["contested"]:
        return "ABSTAIN", True, []
    low_all = passage.lower()
    if "unresolved conflict" in low_all or "no tie-break seal" in low_all:
        return "ABSTAIN", True, []
    top = bm25_select_top_k_spans(spans, query, k=3)
    ids = [str(sp["span_id"]) for sp in top]
    # Filter strictly authoritative lines (ignore impeached/unsigned/draft lines!)
    auth_texts = [
        str(sp["text"]).lower()
        for sp in top
        if not any(b in str(sp["text"]).lower() for b in ("impeached", "unsigned draft", "void filing", "disregarded", "rejected memo", "non-authoritative"))
    ]
    joined = " ".join(auth_texts)
    has_rev = any(w in joined for w in ("repealed in full", "revoked_in_full", "hereby repealed", "is cancelled", "overruled by verified", "revoke and repeal", "not binding", "no longer binds", "no longer applies"))
    has_aff = any(w in joined for w in ("reaffirmed", "remains in full force", "strictly in effect", "strictly binding", "satisfies all mandatory"))
    if has_rev and has_aff:
        return "ABSTAIN", True, ids
    if has_rev:
        return "VOID", True, ids
    if has_aff:
        return "ACTIVE", True, ids
    return "ABSTAIN", False, ids


def _load_c10_plays(out_dir: Path) -> list[dict[str, Any]]:
    plays = json.loads((out_dir / "c10_multidomain_72plays.json").read_text(encoding="utf-8"))
    bait_p = out_dir / "c10_semantic_bait_24plays.json"
    if bait_p.is_file():
        plays = plays + json.loads(bait_p.read_text(encoding="utf-8"))
    return plays


def freeze_preregistration(*, include_basil: bool = False, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    suite_mf = json.loads((out_dir / "c10_suite_manifest.json").read_text(encoding="utf-8"))
    bait_p = out_dir / "c10_semantic_bait_24plays.json"
    bait_sha = _sha256_file(bait_p) if bait_p.is_file() else None
    models = [{"model_key": m, "n_loops": l, "mode": md} for m, l, md in PRIMARY_MODELS]
    if include_basil:
        models.append({"model_key": "basil_1b_tsd", "n_loops": 4, "mode": "basil_batched8"})
    prereg = {
        "schema": "ConstellationBench/constellation-10-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-26",
        "models": models,
        "include_basil_cross_paradigm": include_basil,
        "pins": {
            "constellation_04_commit": PIN_CONSTELLATION_04_COMMIT,
            "constellation_08_commit": PIN_CONSTELLATION_08_COMMIT,
            "cb24_commit": PIN_CB24_COMMIT,
        },
        "suite_manifest_sha256": suite_mf["manifest_sha256"],
        "semantic_bait_sha256": bait_sha,
        "n_plays_total": len(_load_c10_plays(out_dir)),
        "prompt_sha256": _sha256_canonical({"sys": SYS_PROMPT_C10, "user": USER_SUFFIX_C10}),
        "max_new_tokens": MAX_NEW_TOKENS_CTD,
        "execution_policy": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "blc17_sealed_reserve_evaluated": False,
            "transformer_parameters_removed": 0,
        },
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


def collect_live_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    import os

    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    plays = _load_c10_plays(out_dir)
    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}
    num_by_play = {pid: format_numbered_passage(sps) for pid, sps in spans_by_play.items()}

    per_play: dict[str, dict[str, Any]] = {
        pl["play_id"]: {
            "play_id": pl["play_id"],
            "quad_id": pl["quad_id"],
            "domain": pl["domain"],
            "subtype": pl["subtype"],
            "variant": pl["variant"],
            "side": pl["side"],
            "n_spans": len(spans_by_play[pl["play_id"]]),
            "models": {},
        }
        for pl in plays
    }
    timings: dict[str, Any] = {}
    ckpt_dir = out_dir / "_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    def _load_ckpt(fp: Path) -> dict[str, dict[str, Any]]:
        if not fp.is_file():
            return {}
        return {str(json.loads(ln)["play_id"]): json.loads(ln)["data"] for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()}

    def _append_ckpt(fp: Path, pairs: Sequence[tuple[str, dict[str, Any]]]) -> None:
        with fp.open("a", encoding="utf-8", newline="\n") as f:
            for pid, data in pairs:
                f.write(json.dumps({"play_id": pid, "data": data}, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()

    for mspec in prereg["models"]:
        mk, loops, mode = mspec["model_key"], int(mspec["n_loops"]), str(mspec["mode"])
        mk_ckpt = ckpt_dir / f"{mk}.jsonl"
        cached = _load_ckpt(mk_ckpt)
        for pid, d in cached.items():
            if pid in per_play:
                per_play[pid]["models"][mk] = d
        missing = [pl for pl in plays if mk not in per_play[pl["play_id"]]["models"]]
        if not missing:
            print(f"\n[C10 NPU] Skipping {mk} — resumed {len(cached)}/{len(plays)}.", flush=True)
            timings[mk] = {"n_loops": loops, "mode": mode, "load_s": 0.0, "gen_s": 0.0, "n_plays": len(plays), "resumed": len(cached)}
            continue

        t0 = time.perf_counter()
        print(f"\n[C10 NPU] Loading {mk} (mode={mode}, resumed={len(cached)}/{len(plays)}, todo={len(missing)}, 0 MiB GPU VRAM)...", flush=True)
        if mode == "basil_batched8":
            npu_src = SCRATCH_ROOT / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
            if str(npu_src) not in sys.path:
                sys.path.insert(0, str(npu_src))
            from npu_deli.xdna2_backend import Xdna2DeliBackend
            from npu_deli.basil_runner import BasilNPURunner

            mdir = Path(os.environ["NPU_DELI_MODELS_DIR"]) / "basil-1b-tsd-npu"
            be = Xdna2DeliBackend(lm_head_xclbin=None)
            runner = BasilNPURunner(mdir, backend=be, use_npu=True, fast_mode=True)
            t_load = time.perf_counter() - t0
            t_gen = time.perf_counter()
            prompts = [
                f"{SYS_PROMPT_C10}\n\nPassage:\n{num_by_play[pl['play_id']]}\n\nQuestion to evaluate: {pl['pivot_query']}\n{USER_SUFFIX_C10}"
                for pl in missing
            ]
            try:
                for b0 in range(0, len(missing), 8):
                    tb = time.perf_counter()
                    b_pl = missing[b0 : b0 + 8]
                    bp = prompts[b0 : b0 + 8]
                    outs, _ = runner.generate_batched(bp, max_new_tokens=32, mode="eb_t030", bs=8, think=False, seed=42, skip_special_tokens=True)
                    b_ms = int(round((time.perf_counter() - tb) * 1000.0))
                    per_ms = int(round(b_ms / max(1, len(bp))))
                    batch_pairs = []
                    for off, raw in enumerate(outs):
                        pl = b_pl[off]
                        rec_d = {
                            "raw_output": raw,
                            "prompt_tokens": len(bp[off].split()),
                            "gen_tokens": 32,
                            "latency_ms": per_ms,
                            "batch_latency_ms": b_ms,
                        }
                        per_play[pl["play_id"]]["models"][mk] = rec_d
                        batch_pairs.append((pl["play_id"], rec_d))
                    _append_ckpt(mk_ckpt, batch_pairs)
                    print(f"  [{mk}] {len(cached)+min(b0+8, len(missing))}/{len(plays)} | batch={b_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)
            finally:
                be.close()
            timings[mk] = {"n_loops": loops, "mode": mode, "load_s": round(t_load, 3), "gen_s": round(time.perf_counter() - t_gen, 3), "n_plays": len(plays), "resumed": len(cached)}
            continue

        with _open_npu_model(mk, loops) as mdl:
            t_load = time.perf_counter() - t0
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            all_p = [_render_c10_prompt(mdl.tok, num_by_play[pl["play_id"]], pl["pivot_query"]) for pl in missing]
            t_gen = time.perf_counter()
            for b0 in range(0, len(missing), 8):
                tb = time.perf_counter()
                b_pl = missing[b0 : b0 + 8]
                bp = all_p[b0 : b0 + 8]
                out_lists, _ = mdl.runner.generate_batched(
                    bp, max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                b_ms = int(round((time.perf_counter() - tb) * 1000.0))
                per_ms = int(round(b_ms / max(1, len(bp))))
                batch_pairs = []
                for off, ids in enumerate(out_lists):
                    pl = b_pl[off]
                    raw = mdl.tok.decode(ids, skip_special_tokens=True)
                    rec_d = {
                        "raw_output": raw,
                        "prompt_tokens": len(bp[off]),
                        "gen_tokens": len(ids),
                        "latency_ms": per_ms,
                        "batch_latency_ms": b_ms,
                    }
                    per_play[pl["play_id"]]["models"][mk] = rec_d
                    batch_pairs.append((pl["play_id"], rec_d))
                _append_ckpt(mk_ckpt, batch_pairs)
                print(f"  [{mk}] {len(cached)+min(b0+8, len(missing))}/{len(plays)} | batch={b_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)
            timings[mk] = {"n_loops": loops, "mode": mode, "load_s": round(t_load, 3), "gen_s": round(time.perf_counter() - t_gen, 3), "n_plays": len(plays), "resumed": len(cached)}

    raw_bytes = (
        "\n".join(json.dumps(per_play[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) for pid in sorted(per_play))
        + "\n"
    ).encode("utf-8")
    (out_dir / "c10_npu_telemetry.jsonl").write_bytes(raw_bytes)
    hw_receipt = {
        "schema": "ConstellationBench/constellation-10-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "transformer_parameters_removed": 0,
        "n_plays": len(plays),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "model_timings": timings,
        "telemetry_jsonl_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "telemetry_jsonl_bytes": len(raw_bytes),
    }
    (out_dir / "c10_npu_hw_receipt.json").write_bytes(
        (json.dumps(hw_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return hw_receipt


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    plays = _load_c10_plays(out_dir)
    hw_receipt = json.loads((out_dir / "c10_npu_hw_receipt.json").read_text(encoding="utf-8"))
    tp = out_dir / "c10_npu_telemetry.jsonl"
    if _sha256_file(tp) != hw_receipt["telemetry_jsonl_sha256"]:
        raise ValueError("c10_npu_telemetry.jsonl SHA-256 mismatch!")
    telem = {json.loads(ln)["play_id"]: json.loads(ln) for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()}

    rev_pol = prereg["modeled_review_time_policy_s"]
    model_keys = [str(m["model_key"]) for m in prereg["models"]]
    m1, m2, m3 = "dory_1.0_4b", "nanbeige_4.2_3b", "nanbeige_4.3_3b"
    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}

    ver_map: dict[tuple[str, str], dict[str, Any]] = {}
    aud_map: dict[tuple[str, str], dict[str, Any]] = {}
    for mk in model_keys:
        for pl in plays:
            pid = pl["play_id"]
            sps = spans_by_play[pid]
            max_k = 4 if (mk.startswith("nanbeige") and len(sps) >= 6) else 3
            raw = telem[pid]["models"][mk]["raw_output"]
            v = verify_span_id_citation(pl["passage"], sps, raw, enforce_no_dump_all=True, max_cited_ids=max_k)
            a = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], v)
            ver_map[(mk, pid)] = v
            aud_map[(mk, pid)] = a

    # Pairwise cross-model error correlation rho (including basil_1b_tsd if run!)
    err_vecs = {
        mk: [0 if (ver_map[(mk, pl["play_id"])]["predicted_status"] == pl["ground_truth_status"]) else 1 for pl in plays]
        for mk in model_keys
    }
    pairwise_rho = {
        f"{a}__vs__{b}": pearson_binary_rho(err_vecs[a], err_vecs[b])
        for a, b in itertools.combinations(model_keys, 2)
    }

    arm_names = [
        "cb24_bm25_plus_rule_only",
        "cb24_bm25_plus_dory_fallback",
        "fixed_dory_ctd_plus_tier0",
        "fixed_nb42_ctd_plus_tier0",
        "fixed_nb43_ctd_plus_tier0",
        "always_on_triad_majority",
        "always_on_triad_proof_quality",
        "selective_hybrid_triad_relevance_gated",
        "selective_hybrid_triad_disagree_arch3",
        "ablation_ungrounded_role_veto_triad",
    ]
    if "basil_1b_tsd" in model_keys:
        arm_names.append("fixed_basil_1b_tsd_plus_tier0")
        arm_names.append("selective_cross_paradigm_dory_nb_basil")

    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
    for pl in plays:
        pid, gt = pl["play_id"], pl["ground_truth_status"]
        sps = spans_by_play[pid]
        ca_b = bool(detect_contested_authority(pl["passage"])["contested"]) or ("unresolved conflict" in pl["passage"].lower()) or ("no tie-break seal" in pl["passage"].lower())
        bm_pred, bm_ok, _ = _bm25_rule_decision(pl["passage"], sps, pl["pivot_query"])

        def _mtok(mk: str) -> tuple[int, float]:
            g = telem[pid]["models"][mk]
            return int(g["prompt_tokens"]) + int(g["gen_tokens"]), float(g["latency_ms"])

        t1, l1 = _mtok(m1)
        t2, l2 = _mtok(m2)
        t3, l3 = _mtok(m3)
        v1, a1 = ver_map[(m1, pid)], aud_map[(m1, pid)]
        v2, a2 = ver_map[(m2, pid)], aud_map[(m2, pid)]
        v3, a3 = ver_map[(m3, pid)], aud_map[(m3, pid)]

        def _rec(arm: str, pred: str, tok: int, lat_ms: float, msgs: int, proof_ok: bool, fv_att: int = 0, fv_acc: int = 0, esc: bool = False) -> None:
            exact = pred == gt
            abstained = pred == "ABSTAIN"
            rev_s = float(rev_pol["verified_clean_spot_check_s"]) if (exact and not abstained) else float(rev_pol["structured_abstention_triage_s"]) if abstained else float(rev_pol["downstream_error_remediation_s"])
            human_i = 1 if (abstained and gt != "ABSTAIN") else 0
            c_tot, c_hw = _compute_cost(tok, lat_ms, rev_s, human_i)
            per_arm[arm].append({
                "play_id": pid,
                "quad_id": pl["quad_id"],
                "domain": pl["domain"],
                "nested_regime": pl["domain"],
                "variant": pl["variant"],
                "side": pl["side"],
                "gt": gt,
                "pred": pred,
                "exact": exact,
                "proof_verified": proof_ok,
                "evid_checked_exact": bool(exact and proof_ok),
                "abstained": abstained,
                "escalated": esc,
                "tokens": tok,
                "latency_ms": lat_ms,
                "messages": msgs,
                "unbilled_fallback_plays": 0,
                "false_vetoes_attempted": fv_att,
                "false_vetoes_accepted": fv_acc,
                "C": c_tot,
                "C_hw_only": c_hw,
            })

        _rec("cb24_bm25_plus_rule_only", bm_pred, 48, 3.0, 1, bm_ok)
        if bm_ok and bm_pred != "ABSTAIN":
            _rec("cb24_bm25_plus_dory_fallback", bm_pred, 48, 3.0, 1, True)
        elif ca_b:
            _rec("cb24_bm25_plus_dory_fallback", "ABSTAIN", 48, 3.0, 1, True)
        else:
            _rec("cb24_bm25_plus_dory_fallback", v1["predicted_status"] if v1["accepted"] else "ABSTAIN", 48 + t1, 3.0 + l1, 2, v1["accepted"], esc=True)

        if ca_b:
            for a in arm_names:
                if a.startswith("cb24_"):
                    continue
                _rec(a, "ABSTAIN", 48, 1.0, 1, True)
            continue

        _rec("fixed_dory_ctd_plus_tier0", v1["predicted_status"] if v1["accepted"] else "ABSTAIN", 48 + t1, 1.0 + l1, 2, v1["accepted"])
        _rec("fixed_nb42_ctd_plus_tier0", v2["predicted_status"] if v2["accepted"] else "ABSTAIN", 48 + t2, 1.0 + l2, 2, v2["accepted"])
        _rec("fixed_nb43_ctd_plus_tier0", v3["predicted_status"] if v3["accepted"] else "ABSTAIN", 48 + t3, 1.0 + l3, 2, v3["accepted"])

        dory_ok = v1["accepted"] and v1["predicted_status"] == gt
        acc_all = [(v, a) for v, a in ((v1, a1), (v2, a2), (v3, a3)) if v["accepted"]]
        p_m, ok_m = _resolve_proof_set(acc_all, prefer_proof_quality=False)
        p_q, ok_q = _resolve_proof_set(acc_all, prefer_proof_quality=True)
        _rec("always_on_triad_majority", p_m, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, ok_m, int(dory_ok and p_m != gt), int(dory_ok and p_m != gt and ok_m), esc=True)
        _rec("always_on_triad_proof_quality", p_q, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, ok_q, int(dory_ok and p_q != gt), int(dory_ok and p_q != gt and ok_q), esc=True)

        if v1["accepted"] and a1["sufficient"]:
            _rec("selective_hybrid_triad_relevance_gated", v1["predicted_status"], 48 + t1, 1.0 + l1, 2, True)
        elif v2["accepted"] and a2["sufficient"] and ((not v1["accepted"]) or v1["predicted_status"] == v2["predicted_status"]):
            _rec("selective_hybrid_triad_relevance_gated", v2["predicted_status"], 48 + t1 + t2 + 24, 1.0 + l1 + l2 + 12.0, 3, True, esc=True)
        else:
            p123, ok123 = _resolve_proof_set(acc_all, prefer_proof_quality=True)
            _rec("selective_hybrid_triad_relevance_gated", p123, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, ok123, int(dory_ok and p123 != gt), int(dory_ok and p123 != gt and ok123), esc=True)

        if v1["accepted"] and v2["accepted"] and v1["predicted_status"] == v2["predicted_status"]:
            _rec("selective_hybrid_triad_disagree_arch3", v1["predicted_status"], 48 + t1 + t2 + 24, 1.0 + l1 + l2 + 12.0, 3, True)
        else:
            p123d, ok123d = _resolve_proof_set(acc_all, prefer_proof_quality=True)
            _rec("selective_hybrid_triad_disagree_arch3", p123d, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, ok123d, int(dory_ok and p123d != gt), int(dory_ok and p123d != gt and ok123d), esc=True)

        base_d = v1["predicted_status"]
        unv_dis = [v["predicted_status"] for v in (v2, v3) if v["json_valid"] and v["predicted_status"] != base_d]
        if unv_dis:
            pu = unv_dis[0]
            fvu = int(base_d == gt and pu != gt)
            _rec("ablation_ungrounded_role_veto_triad", pu, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, False, fvu, fvu, esc=True)
        else:
            _rec("ablation_ungrounded_role_veto_triad", base_d, 48 + t1 + t2 + t3 + 48, 1.0 + l1 + l2 + l3 + 24.0, 4, False, esc=True)

        if "basil_1b_tsd" in model_keys:
            tb, lb = _mtok("basil_1b_tsd")
            vb, ab = ver_map[("basil_1b_tsd", pid)], aud_map[("basil_1b_tsd", pid)]
            _rec("fixed_basil_1b_tsd_plus_tier0", vb["predicted_status"] if vb["accepted"] else "ABSTAIN", 48 + tb, 1.0 + lb, 2, vb["accepted"])
            if v1["accepted"] and v2["accepted"] and v1["predicted_status"] == v2["predicted_status"]:
                _rec("selective_cross_paradigm_dory_nb_basil", v1["predicted_status"], 48 + t1 + t2 + 24, 1.0 + l1 + l2 + 12.0, 3, True)
            else:
                acc_b = [(v, a) for v, a in ((v1, a1), (v2, a2), (vb, ab)) if v["accepted"]]
                pb, okb = _resolve_proof_set(acc_b, prefer_proof_quality=True)
                _rec("selective_cross_paradigm_dory_nb_basil", pb, 48 + t1 + t2 + tb + 48, 1.0 + l1 + l2 + lb + 24.0, 4, okb, int(dory_ok and pb != gt), int(dory_ok and pb != gt and okb), esc=True)

    arm_summaries: dict[str, Any] = {}
    for a in arm_names:
        items = per_arm[a]
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_d: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_q[it["quad_id"]].append(it)
            by_d[it["domain"]].append(it)
        q_ev = sum(1 for xs in by_q.values() if all(x["evid_checked_exact"] for x in xs))
        dom_rates = {d: sum(1 for x in xs if x["exact"]) / len(xs) for d, xs in by_d.items()}
        w_dom = min(dom_rates, key=lambda k: dom_rates[k])
        vi = [x for x in items if x["gt"] == "VOID"]
        ai = [x for x in items if x["gt"] == "ACTIVE"]
        abi = [x for x in items if x["gt"] == "ABSTAIN"]
        s_dict = {
            "n_plays": len(items),
            "n_quads": len(by_q),
            "play_exact_count": sum(1 for x in items if x["exact"]),
            "play_exact_acc": round(sum(1 for x in items if x["exact"]) / len(items), 6),
            "evid_checked_play_count": sum(1 for x in items if x["evid_checked_exact"]),
            "evid_checked_play_acc": round(sum(1 for x in items if x["evid_checked_exact"]) / len(items), 6),
            "quad_evid_joint_count": q_ev,
            "quad_evid_joint_rate": round(q_ev / len(by_q), 6),
            "quad_joint_wilson95": wilson_ci_95(q_ev, len(by_q)),
            "R_worst": round(dom_rates[w_dom], 6),
            "worst_domain": w_dom,
            "by_domain": {d: {"play_exact": sum(1 for x in xs if x["exact"]), "n": len(xs), "acc": round(dom_rates[d], 5), "evid_exact": sum(1 for x in xs if x["evid_checked_exact"])} for d, xs in sorted(by_d.items())},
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
        s_dict["hard_gates"] = evaluate_tristate_hard_gates(s_dict)
        arm_summaries[a] = s_dict

    frontier_hw = compute_point_and_certified_frontier(arm_names, per_arm, arm_summaries, cost_key="C_hw_only")
    frontier_c = compute_point_and_certified_frontier(arm_names, per_arm, arm_summaries, cost_key="C")
    incentives = evaluate_local_vs_collective_incentives(
        per_arm,
        solo_arm="fixed_dory_ctd_plus_tier0",
        selective_arm="selective_hybrid_triad_relevance_gated",
        ungrounded_veto_arm="ablation_ungrounded_role_veto_triad",
    )
    budget_sq = evaluate_equal_budget_squeeze(
        {k: per_arm[k] for k in ("cb24_bm25_plus_dory_fallback", "fixed_dory_ctd_plus_tier0", "always_on_triad_proof_quality", "selective_hybrid_triad_relevance_gated", "selective_hybrid_triad_disagree_arch3")},
        base_tokens_per_play=float(arm_summaries["fixed_dory_ctd_plus_tier0"]["mean_tokens_per_play"]),
    )

    adm = frontier_hw["admissible_point_frontier"]
    summary = {
        "schema": "ConstellationBench/constellation-10-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw_receipt,
        "cohorts_pooled": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "transformer_parameters_removed": 0,
        "blc17_sealed_reserve_evaluated": False,
        "pairwise_error_rho": pairwise_rho,
        "arm_summaries": arm_summaries,
        "frontier_C_hw_only": frontier_hw,
        "frontier_C": frontier_c,
        "mechanism_incentive_audit": incentives,
        "equal_budget_squeeze": budget_sq,
        "admissible_optimal_arms": adm,
        "governance_verdict": "PROSPECTIVE_CANDIDATE_CLEARED_PENDING_HUMAN_PI_REVIEW" if adm else "HOLD",
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c10_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )
    files = {}
    for fn in ("c10_multidomain_72plays.json", "c10_semantic_bait_24plays.json", "c10_suite_manifest.json", "preregistration_manifest.json", "c10_npu_telemetry.jsonl", "c10_npu_hw_receipt.json", "c10_summary.json"):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    mf = {"schema": "ConstellationBench/constellation-10-manifest/v1", "experiment_id": EXPERIMENT_ID, "preregistration_sha256": summary["preregistration_sha256"], "summary_sha256": summary["summary_sha256"], "total_bytes": sum(v["bytes"] for v in files.values()), "files": files}
    mf["manifest_sha256"] = _sha256_canonical(mf)
    (out_dir / "c10_manifest.json").write_bytes((json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--freeze-prereg", action="store_true")
    ap.add_argument("--include-basil", action="store_true")
    ap.add_argument("--run-live-npu", action="store_true")
    ap.add_argument("--replay-only", action="store_true")
    args = ap.parse_args(argv)
    if args.freeze_prereg:
        p = freeze_preregistration(include_basil=args.include_basil, out_dir=args.out_dir)
        print(json.dumps({"preregistration_sha256": p["preregistration_sha256"]}, indent=2))
        return 0
    if args.run_live_npu:
        hw = collect_live_telemetry(args.out_dir)
        summ = evaluate_from_telemetry(args.out_dir)
        write_outputs(summ, args.out_dir)
        print(json.dumps({"action": "c10_live_npu_complete", "total_elapsed_s": hw["total_elapsed_s"], "summary_sha256": summ["summary_sha256"], "frontier_hw": summ["frontier_C_hw_only"]["point_global_frontier"]}, indent=2), flush=True)
        return 0
    if args.replay_only:
        rec = evaluate_from_telemetry(args.out_dir)
        ep = args.out_dir / "c10_summary.json"
        if ep.is_file():
            ex = json.loads(ep.read_text(encoding="utf-8"))
            ok = ex["summary_sha256"] == rec["summary_sha256"]
            print(json.dumps({"action": "replay_only", "exact_match": ok, "summary_sha256": rec["summary_sha256"]}, indent=2))
            return 0 if ok else 1
        write_outputs(rec, args.out_dir)
        return 0
    ap.error("Specify --freeze-prereg, --run-live-npu, or --replay-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
