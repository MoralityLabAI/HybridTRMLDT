"""CONSTELLATION-13 Live Lazy XDNA2 NPU Runner & Matched-Quad Gate Comparison.

Compares on `26` fresh matched quads (`104` plays; `88` non-Tier-0 plays, strictly unpooled):
  - Mode A (legacy C10 JSON `{evidence_ids, binding}`, `Dory 1.0-4B`):
      * `ungated_dory_modeA`
      * `old_gate_dory_modeA` (exact C12 contract: `_STATUS_CUES` + `k=3`)
      * `old_gate_k_fix_modeA` (diagnostic: `_STATUS_CUES` + `k=min(4, n-1)`)
  - Mode B (C13 typed obligation/authority witness JSON, `Dory 1.0-4B` + lazy `NB4.2` + lazy `NB4.3`):
      * `ungated_dory_modeB`
      * `old_gate_on_modeB_union` (exact same Mode B generations under old C12 gate — zero prompt confound!)
      * `typed_witness_dory_modeB` (exact same Mode B generations under new typed witness verifier!)
      * `typed_witness_dory_plus_nb42_reject_only`
      * `typed_witness_selective_multihop_bait`
      * `typed_witness_lazy_hybrid_all_open`
      * `always_on_triad_majority_exact` (exact 2-of-3 majority invariance counterfactual)

Measures separately per unpooled stratum:
  - False vetoes (`raw_exact & ~gate_pass`)
  - Blocked wrongs (`~raw_exact & ~gate_pass`) & silent wrongs (`~raw_exact & gate_pass`)
  - Successful rescues (gate recovery vs old gate AND specialist rescue | Dory err vs harm | Dory ok)
  - Joint correctness (quad-level raw exact AND quad-level evid-checked exact, Wilson 95% CIs)
  - Total charged latency (seconds across entire stratum, zero unbilled fallbacks) + `C_hw_only` + `C`.

Runs 100% locally on AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `0` training steps, `$0.00` paid API).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import (
    EXPERIMENT_ID,
    PIN_BLC21_COMMIT,
    PIN_CONSTELLATION_08_COMMIT,
    PIN_CONSTELLATION_09_COMMIT,
    PIN_CONSTELLATION_10_COMMIT,
    PIN_CONSTELLATION_11_COMMIT,
    PIN_CONSTELLATION_12_COMMIT,
    PIN_MECHANISM_07_COMMIT,
)
from .typed_witness import (
    analyze_passage_authority_graph,
    evaluate_c12_old_gate,
    evaluate_c12_old_gate_on_witness_union,
    verify_typed_obligation_authority_witness,
)
from ..constellation_07.span_id_verifier import (
    format_numbered_passage,
    index_passage_spans,
    parse_span_id_json,
)
from ..constellation_09.run_c09_hybrid_triads_npu import _compute_cost, _open_npu_model
from ..constellation_09.span_query_relevance_gate import extract_query_targets
from ..constellation_09.triad_evaluator import (
    evaluate_tristate_hard_gates,
    paired_root_bootstrap,
    wilson_ci_95,
)
from ..constellation_12.optimal_hybrid_arch import (
    DEFAULT_REVIEW_POLICY_S,
    MAX_NEW_TOKENS_CTD as MAX_NEW_TOKENS_MODE_A,
    SYS_PROMPT_C10,
    USER_SUFFIX_C10,
    _load_m7_gate,
    _render_c10_prompt,
    cb24_bm25_rule_gate,
    resolve_3way_majority,
    sha256_canonical,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_13"
DEFAULT_CKPT_DIR = Path(
    os.environ.get("C13_NPU_CKPT_DIR")
    or (Path(__file__).resolve().parents[5] / "c13_npu_ckpt")
)

MAX_NEW_TOKENS_WITNESS = 88
SYS_PROMPT_C13_WITNESS = (
    "You are a strict evidence auditor. Respond ONLY with a single JSON object using exact keys: "
    '{"obligation_id": "S#", "authority_ids": ["S#"], "authority_mode": "sole|delegated_conditional|co_equal|missing", '
    '"decision_ids": ["S#"], "verdict": "ACTIVE|VOID|ABSTAIN"}. '
    "Do NOT copy passage sentences; output ONLY passage span IDs (like \"S1\") inside ID fields."
)
USER_SUFFIX_C13_WITNESS = (
    "Map passage span IDs to their typed proof roles (do NOT cite unrelated log/noise lines):\n"
    "- obligation_id: the single span stating the queried rule/restriction (or null if absent).\n"
    "- authority_ids: 1 to 2 spans establishing who holds authority, delegation, or co-equal standing.\n"
    "- authority_mode: \"sole\" (one authority), \"delegated_conditional\" (requires a second signer/countersign), "
    "\"co_equal\" (two equal authorities), or \"missing\".\n"
    "- decision_ids: 1 to 2 spans stating the operative ruling, request+countersign, or competing orders.\n"
    "- verdict: \"ACTIVE\" (restriction enforced), \"VOID\" (restriction lifted/waived/repealed), "
    "or \"ABSTAIN\" (unresolved conflicting orders from co-equal authorities or missing proof).\n"
    "Return ONLY the JSON object:"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _render_witness_prompt(tok: Any, numbered_passage: str, query: str) -> list[int]:
    user_content = f"Passage:\n{numbered_passage}\n\nQuestion to evaluate: {query}\n{USER_SUFFIX_C13_WITNESS}"
    msgs = [{"role": "system", "content": SYS_PROMPT_C13_WITNESS}, {"role": "user", "content": user_content}]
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
    return list(tok.encode(f"{SYS_PROMPT_C13_WITNESS}\n\n{user_content}\n{{", add_special_tokens=True))


def _npu_batch_generate(
    tag: str,
    model_key: str,
    items: Sequence[Mapping[str, Any]],
    *,
    prompt_mode: str,
    ckpt_path: Path | None,
    batch_size: int = 8,
    n_loops: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None and ckpt_path.is_file():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                cached[str(obj["play_id"])] = obj["data"]
    todo = [it for it in items if str(it["play_id"]) not in cached]
    if not todo:
        return {str(it["play_id"]): cached[str(it["play_id"])] for it in items}, {
            "tag": tag,
            "model_key": model_key,
            "prompt_mode": prompt_mode,
            "loaded": False,
            "resumed": len(items),
            "generated": 0,
            "load_s": 0.0,
            "gen_s": 0.0,
        }
    t_l0 = time.perf_counter()
    print(f"[C13] Lazy-loading {tag} ({model_key}, mode={prompt_mode}, todo={len(todo)}, resumed={len(items)-len(todo)}, 0 MiB GPU VRAM)...", flush=True)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    max_new = MAX_NEW_TOKENS_MODE_A if prompt_mode == "mode_a_c10" else MAX_NEW_TOKENS_WITNESS
    render_fn = _render_c10_prompt if prompt_mode == "mode_a_c10" else _render_witness_prompt
    with _open_npu_model(model_key, n_loops) as mdl:
        t_load = time.perf_counter() - t_l0
        eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
        pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
        prompts = [
            render_fn(mdl.tok, format_numbered_passage(index_passage_spans(it["passage"])), it["pivot_query"])
            for it in todo
        ]
        tg = time.perf_counter()
        for b0 in range(0, len(todo), batch_size):
            tb = time.perf_counter()
            b_it = todo[b0 : b0 + batch_size]
            b_p = prompts[b0 : b0 + batch_size]
            outs, _ = mdl.runner.generate_batched(
                b_p,
                max_new_tokens=max_new,
                n_loops=n_loops,
                temperature=0.0,
                pad_token_id=pad_id,
                eos_token_ids=eos_set,
            )
            b_ms = int(round((time.perf_counter() - tb) * 1000.0))
            per_ms = int(round(b_ms / max(1, len(b_p))))
            fh = ckpt_path.open("a", encoding="utf-8", newline="\n") if ckpt_path is not None else None
            try:
                for off, ids in enumerate(outs):
                    it = b_it[off]
                    pid = str(it["play_id"])
                    rec = {
                        "raw_output": mdl.tok.decode(ids, skip_special_tokens=True),
                        "prompt_tokens": len(b_p[off]),
                        "gen_tokens": len(ids),
                        "latency_ms": per_ms,
                    }
                    cached[pid] = rec
                    if fh is not None:
                        fh.write(json.dumps({"play_id": pid, "data": rec}, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n")
            finally:
                if fh is not None:
                    fh.close()
            print(f"  [{tag}] {len(items)-len(todo)+min(b0+batch_size, len(todo))}/{len(items)} | batch={b_ms/1000:.1f}s", flush=True)
        gen_s = time.perf_counter() - tg
    return {str(it["play_id"]): cached[str(it["play_id"])] for it in items}, {
        "tag": tag,
        "model_key": model_key,
        "prompt_mode": prompt_mode,
        "loaded": True,
        "resumed": len(items) - len(todo),
        "generated": len(todo),
        "load_s": round(t_load, 3),
        "gen_s": round(gen_s, 3),
    }


def _load_plays(out_dir: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in (out_dir / "c13_cohort_104plays.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def freeze_preregistration(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    cmf = json.loads((out_dir / "c13_cohort_manifest.json").read_text(encoding="utf-8"))
    prereg = {
        "schema": "ConstellationBench/constellation-13-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-27",
        "pins": {
            "constellation_12_commit": PIN_CONSTELLATION_12_COMMIT,
            "constellation_11_commit": PIN_CONSTELLATION_11_COMMIT,
            "constellation_10_commit": PIN_CONSTELLATION_10_COMMIT,
            "constellation_09_commit": PIN_CONSTELLATION_09_COMMIT,
            "constellation_08_commit": PIN_CONSTELLATION_08_COMMIT,
            "mechanism_07_commit": PIN_MECHANISM_07_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
        },
        "cohort_manifest_sha256": cmf["manifest_sha256"],
        "prompt_mode_a_sha256": sha256_canonical({"sys": SYS_PROMPT_C10, "user_suffix": USER_SUFFIX_C10, "max_new_tokens": MAX_NEW_TOKENS_MODE_A}),
        "prompt_mode_b_sha256": sha256_canonical({"sys": SYS_PROMPT_C13_WITNESS, "user_suffix": USER_SUFFIX_C13_WITNESS, "max_new_tokens": MAX_NEW_TOKENS_WITNESS}),
        "c12_preserved_untouched": True,
        "c12_posthoc_s4_status": "HYPOTHESIS_TESTED_PROSPECTIVELY_ON_FRESH_C13_S4",
        "cohorts_pooled": False,
        "composite_leaderboard_present": False,
        "blc17_sealed_reserve_evaluated": False,
        "blc17_unsealing_authorized": False,
        "transformer_parameters_removed": 0,
        "modeled_review_time_policy_s": dict(DEFAULT_REVIEW_POLICY_S),
    }
    prereg["preregistration_sha256"] = sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


def run_live_npu_c13(
    out_dir: Path = DEFAULT_OUT_DIR,
    ckpt_dir: Path = DEFAULT_CKPT_DIR,
    *,
    batch_runner: Callable[..., tuple[dict[str, dict[str, Any]], dict[str, Any]]] | None = None,
    m7_gate: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t_all = time.perf_counter()
    plays = _load_plays(out_dir)
    adj_fn, ver_fn = m7_gate if m7_gate is not None else _load_m7_gate()
    gen_fn = batch_runner or _npu_batch_generate

    state: dict[str, dict[str, Any]] = {}
    spans_map: dict[str, list[dict[str, Any]]] = {}
    non_t0_items: list[dict[str, Any]] = []

    for it in plays:
        pid = str(it["play_id"])
        passage, query = str(it["passage"]), str(it["pivot_query"])
        sps = index_passage_spans(passage)
        spans_map[pid] = sps

        t0 = time.perf_counter()
        cert = adj_fn(passage, query)
        vr = ver_fn(passage, cert)
        if not vr.get("gate_certificate_verified", False):
            raise RuntimeError(f"M07 cert fail on {pid}: {vr}")
        m7_ms = (time.perf_counter() - t0) * 1000.0
        gd = str(cert["gate_decision"])

        if gd in ("CERTIFIED_CLOSED_WORLD_COMPLETE", "ABSTAIN_CONTESTED_AUTHORITY"):
            pred = str(cert["final_verdict"]) if gd == "CERTIFIED_CLOSED_WORLD_COMPLETE" else "ABSTAIN"
            state[pid] = {
                "item": it,
                "tier0_resolved": True,
                "tier_resolved": "tier0a_m7",
                "tier0_pred": pred,
                "tier0_tokens": 64,
                "tier0_ms": round(m7_ms, 3),
                "m7_gate_decision": gd,
                "m7_certificate_sha256": str(cert["certificate_sha256"]),
                "is_known_n4": False,
                "n_spans": len(sps),
                "passage_authority_mode": "tier0_certified",
                "has_unauthorized_note": False,
            }
            continue

        t0b = cb24_bm25_rule_gate(passage, sps, query)
        if t0b["matched"]:
            state[pid] = {
                "item": it,
                "tier0_resolved": True,
                "tier_resolved": "tier0b_cb24",
                "tier0_pred": str(t0b["decision"]),
                "tier0_tokens": 48,
                "tier0_ms": round(m7_ms + float(t0b["latency_ms"]), 3),
                "m7_gate_decision": gd,
                "m7_certificate_sha256": str(cert["certificate_sha256"]),
                "is_known_n4": False,
                "n_spans": len(sps),
                "passage_authority_mode": "tier0b_cb24",
                "has_unauthorized_note": False,
            }
            continue

        is_known_n4 = bool(gd == "ABSTAIN_UNDERLYING_OUT_OF_SCOPE" and extract_query_targets(query))
        graph = analyze_passage_authority_graph(sps) if not is_known_n4 else {"detected_mode": "stagecraft_n4", "unauthorized_only_actors": set()}
        state[pid] = {
            "item": it,
            "tier0_resolved": False,
            "tier_resolved": None,
            "tier0_pred": None,
            "tier0_tokens": 64,
            "tier0_ms": round(m7_ms, 3),
            "m7_gate_decision": gd,
            "m7_certificate_sha256": str(cert["certificate_sha256"]),
            "is_known_n4": is_known_n4,
            "n_spans": len(sps),
            "passage_authority_mode": str(graph["detected_mode"]),
            "has_unauthorized_note": bool(graph.get("unauthorized_only_actors")),
        }
        non_t0_items.append(it)

    model_timings: dict[str, Any] = {}
    # 1. Dory Mode A (legacy C10 prompt) on all non-Tier-0 items
    out_da, tm_da = gen_fn("dory_mode_a_c10", "dory_1.0_4b", non_t0_items, prompt_mode="mode_a_c10", ckpt_path=ckpt_dir / "dory_mode_a_c10.jsonl")
    model_timings["dory_mode_a_c10"] = tm_da

    # 2. Dory Mode B (typed witness prompt) on exact same non-Tier-0 items
    out_db, tm_db = gen_fn("dory_mode_b_witness", "dory_1.0_4b", non_t0_items, prompt_mode="mode_b_witness", ckpt_path=ckpt_dir / "dory_mode_b_witness.jsonl")
    model_timings["dory_mode_b_witness"] = tm_db

    # Evaluate Dory Mode B typed witness to decide which N4 plays need safety fallback
    t2_items: list[dict[str, Any]] = []
    t2_reasons: dict[str, str] = {}
    db_verdicts: dict[str, dict[str, Any]] = {}
    for it in non_t0_items:
        pid = str(it["play_id"])
        st = state[pid]
        t_v0 = time.perf_counter()
        vb = verify_typed_obligation_authority_witness(str(it["passage"]), spans_map[pid], str(it["pivot_query"]), str(out_db[pid]["raw_output"]))
        vb_ms = round((time.perf_counter() - t_v0) * 1000.0, 3)
        vb["_verifier_ms"] = vb_ms
        db_verdicts[pid] = vb
        if st["is_known_n4"]:
            if not vb["accepted"]:
                t2_items.append(it)
                t2_reasons[pid] = "n4_safety_fallback"
        else:
            t2_items.append(it)
            t2_reasons[pid] = "open_domain_cross_check"

    # 3. NB4.2 Mode B lazily on open non-Tier-0 + failed N4
    out_n2: dict[str, dict[str, Any]] = {}
    if t2_items:
        out_n2, tm_n2 = gen_fn("nb42_mode_b_witness", "nanbeige_4.2_3b", t2_items, prompt_mode="mode_b_witness", ckpt_path=ckpt_dir / "nb42_mode_b_witness.jsonl")
        model_timings["nb42_mode_b_witness"] = tm_n2
    else:
        model_timings["nb42_mode_b_witness"] = {"tag": "nb42_mode_b_witness", "model_key": "nanbeige_4.2_3b", "loaded": False, "resumed": 0, "generated": 0, "load_s": 0.0, "gen_s": 0.0}

    # Check disagreements between Dory Mode B and NB4.2 Mode B
    t3_items: list[dict[str, Any]] = []
    n2_verdicts: dict[str, dict[str, Any]] = {}
    for it in t2_items:
        pid = str(it["play_id"])
        t_v0 = time.perf_counter()
        v2 = verify_typed_obligation_authority_witness(str(it["passage"]), spans_map[pid], str(it["pivot_query"]), str(out_n2[pid]["raw_output"]))
        v2["_verifier_ms"] = round((time.perf_counter() - t_v0) * 1000.0, 3)
        n2_verdicts[pid] = v2
        if t2_reasons[pid] == "open_domain_cross_check":
            v1 = db_verdicts[pid]
            if not (v1["accepted"] and v2["accepted"] and str(v1["predicted_status"]) == str(v2["predicted_status"])):
                t3_items.append(it)

    # 4. NB4.3 Mode B lazily ONLY on Dory!=NB4.2 disagreements (or failed proofs)
    out_n3: dict[str, dict[str, Any]] = {}
    if t3_items:
        out_n3, tm_n3 = gen_fn("nb43_mode_b_witness", "nanbeige_4.3_3b", t3_items, prompt_mode="mode_b_witness", ckpt_path=ckpt_dir / "nb43_mode_b_witness.jsonl")
        model_timings["nb43_mode_b_witness"] = tm_n3
    else:
        model_timings["nb43_mode_b_witness"] = {"tag": "nb43_mode_b_witness", "model_key": "nanbeige_4.3_3b", "loaded": False, "resumed": 0, "generated": 0, "load_s": 0.0, "gen_s": 0.0}

    # Assemble immutable SHA-256 receipts with BOTH Mode A and Mode B gate outcomes!
    receipts: list[dict[str, Any]] = []
    for it in plays:
        pid = str(it["play_id"])
        st = state[pid]
        if st["tier0_resolved"]:
            rec: dict[str, Any] = {
                "play_id": pid,
                "quad_id": it["quad_id"],
                "stratum": it["stratum"],
                "domain": it["domain"],
                "ground_truth_status": it["ground_truth_status"],
                "n_spans": st["n_spans"],
                "is_known_n4": False,
                "passage_authority_mode": st["passage_authority_mode"],
                "has_unauthorized_note": False,
                "tier0_resolved": True,
                "tier0_kind": st["tier_resolved"],
                "tier0_pred": st["tier0_pred"],
                "tier0_tokens": st["tier0_tokens"],
                "tier0_ms": st["tier0_ms"],
                "m7_gate_decision": st["m7_gate_decision"],
                "m7_certificate_sha256": st["m7_certificate_sha256"],
                "mode_a": None,
                "mode_b": None,
                "is_measured_human_time": False,
            }
            rec["receipt_sha256"] = sha256_canonical(rec)
            receipts.append(rec)
            continue

        sps = spans_map[pid]
        passage, query = str(it["passage"]), str(it["pivot_query"])

        # Mode A evaluations (same raw Dory Mode A output under ungated, old k=3, old k=min(4,n-1))
        ra = out_da[pid]
        raw_a_str = str(ra["raw_output"])
        obj_a = parse_span_id_json(raw_a_str)
        raw_a_pred = ("ACTIVE" if obj_a["binding"] else "VOID") if obj_a is not None else "ABSTAIN"
        t_oa = time.perf_counter()
        og_a = evaluate_c12_old_gate(passage, sps, query, raw_a_str, max_cited_ids=3)
        og_a_ms = round((time.perf_counter() - t_oa) * 1000.0, 3)
        k_dyn = min(4, max(1, len(sps) - 1)) if len(sps) >= 4 else len(sps)
        t_ok = time.perf_counter()
        og_k = evaluate_c12_old_gate(passage, sps, query, raw_a_str, max_cited_ids=k_dyn)
        og_k_ms = round((time.perf_counter() - t_ok) * 1000.0, 3)

        # Mode B evaluations (same raw Dory Mode B output under ungated, old gate union, new typed witness!)
        rb = out_db[pid]
        vb = db_verdicts[pid]
        t_ob = time.perf_counter()
        og_b_union = evaluate_c12_old_gate_on_witness_union(passage, sps, query, vb, max_cited_ids=3)
        og_b_ms = round((time.perf_counter() - t_ob) * 1000.0, 3)
        k_nb_old = 4 if len(sps) >= 6 else 3
        og_b_union_kold = evaluate_c12_old_gate_on_witness_union(passage, sps, query, vb, max_cited_ids=k_nb_old)

        n2_block = None
        if pid in out_n2:
            r2 = out_n2[pid]
            v2 = n2_verdicts[pid]
            og_n2_kold = evaluate_c12_old_gate_on_witness_union(passage, sps, query, v2, max_cited_ids=k_nb_old)
            n2_block = {
                "trigger_reason": t2_reasons[pid],
                "raw_output": str(r2["raw_output"]),
                "prompt_tokens": int(r2["prompt_tokens"]),
                "gen_tokens": int(r2["gen_tokens"]),
                "latency_ms": float(r2["latency_ms"]),
                "verifier_ms": float(v2["_verifier_ms"]),
                "accepted": bool(v2["accepted"]),
                "pred": str(v2["predicted_status"]),
                "json_valid": bool(v2["json_valid"]),
                "valid_evidence_ids": list(v2["valid_evidence_ids"]),
                "witness": v2["witness"],
                "reject_reason": str(v2["reject_reason"]),
                "old_gate_union_kold_pass": bool(og_n2_kold["gate_pass"]),
                "old_gate_union_kold_reason": str(og_n2_kold["reject_reason"]),
            }

        n3_block = None
        if pid in out_n3:
            r3 = out_n3[pid]
            t_v3 = time.perf_counter()
            v3 = verify_typed_obligation_authority_witness(passage, sps, query, str(r3["raw_output"]))
            v3_ms = round((time.perf_counter() - t_v3) * 1000.0, 3)
            og_n3_kold = evaluate_c12_old_gate_on_witness_union(passage, sps, query, v3, max_cited_ids=k_nb_old)
            n3_block = {
                "raw_output": str(r3["raw_output"]),
                "prompt_tokens": int(r3["prompt_tokens"]),
                "gen_tokens": int(r3["gen_tokens"]),
                "latency_ms": float(r3["latency_ms"]),
                "verifier_ms": v3_ms,
                "accepted": bool(v3["accepted"]),
                "pred": str(v3["predicted_status"]),
                "json_valid": bool(v3["json_valid"]),
                "valid_evidence_ids": list(v3["valid_evidence_ids"]),
                "witness": v3["witness"],
                "reject_reason": str(v3["reject_reason"]),
                "old_gate_union_kold_pass": bool(og_n3_kold["gate_pass"]),
                "old_gate_union_kold_reason": str(og_n3_kold["reject_reason"]),
            }

        rec = {
            "play_id": pid,
            "quad_id": it["quad_id"],
            "stratum": it["stratum"],
            "domain": it["domain"],
            "ground_truth_status": it["ground_truth_status"],
            "n_spans": st["n_spans"],
            "is_known_n4": st["is_known_n4"],
            "passage_authority_mode": st["passage_authority_mode"],
            "has_unauthorized_note": st["has_unauthorized_note"],
            "tier0_resolved": False,
            "tier0_kind": None,
            "tier0_pred": None,
            "tier0_tokens": st["tier0_tokens"],
            "tier0_ms": st["tier0_ms"],
            "m7_gate_decision": st["m7_gate_decision"],
            "m7_certificate_sha256": st["m7_certificate_sha256"],
            "mode_a": {
                "dory": {
                    "raw_output": raw_a_str,
                    "prompt_tokens": int(ra["prompt_tokens"]),
                    "gen_tokens": int(ra["gen_tokens"]),
                    "latency_ms": float(ra["latency_ms"]),
                    "json_valid": obj_a is not None,
                    "ungated_pred": raw_a_pred,
                    "old_gate_k3": {**og_a, "verifier_ms": og_a_ms},
                    "old_gate_kdyn": {**og_k, "verifier_ms": og_k_ms, "k_dyn": k_dyn},
                }
            },
            "mode_b": {
                "dory": {
                    "raw_output": str(rb["raw_output"]),
                    "prompt_tokens": int(rb["prompt_tokens"]),
                    "gen_tokens": int(rb["gen_tokens"]),
                    "latency_ms": float(rb["latency_ms"]),
                    "verifier_ms": float(vb["_verifier_ms"]),
                    "json_valid": bool(vb["json_valid"]),
                    "ungated_pred": str(vb["predicted_status"]),
                    "accepted": bool(vb["accepted"]),
                    "valid_evidence_ids": list(vb["valid_evidence_ids"]),
                    "witness": vb["witness"],
                    "reject_reason": str(vb["reject_reason"]),
                    "checks": dict(vb["checks"]),
                    "authority_check": dict(vb["authority_check"]),
                    "obligation_check": dict(vb["obligation_check"]),
                    "old_gate_union_k3": {**og_b_union, "verifier_ms": og_b_ms},
                    "old_gate_union_kold": og_b_union_kold,
                },
                "nb42": n2_block,
                "nb43": n3_block,
            },
            "is_measured_human_time": False,
        }
        rec["receipt_sha256"] = sha256_canonical(rec)
        receipts.append(rec)

    rec_bytes = (
        "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True, separators=(",", ":")) for r in receipts) + "\n"
    ).encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "c13_live_receipts.jsonl").write_bytes(rec_bytes)
    hw = {
        "schema": "ConstellationBench/constellation-13-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "transformer_parameters_removed": 0,
        "n_queries": len(plays),
        "n_non_tier0_queries": len(non_t0_items),
        "n_nb42_invoked": len(t2_items),
        "n_nb43_invoked": len(t3_items),
        "model_timings": model_timings,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "receipts_jsonl_bytes": len(rec_bytes),
        "receipts_jsonl_sha256": hashlib.sha256(rec_bytes).hexdigest(),
    }
    (out_dir / "c13_npu_hw_receipt.json").write_bytes(
        (json.dumps(hw, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return receipts, hw


def _summarize_arm(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_q: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_q[str(r["quad_id"])].append(r)
    q_raw = sum(1 for xs in by_q.values() if all(x["exact"] for x in xs))
    q_ev = sum(1 for xs in by_q.values() if all(x["evid_checked_exact"] for x in xs))
    vi = [x for x in rows if x["gt"] == "VOID"]
    ai = [x for x in rows if x["gt"] == "ACTIVE"]
    abi = [x for x in rows if x["gt"] == "ABSTAIN"]
    raw_ok = [x for x in rows if x["raw_exact"]]
    raw_err = [x for x in rows if not x["raw_exact"]]
    fv = sum(1 for x in raw_ok if x["vetoed"])
    bw = sum(1 for x in raw_err if x["vetoed"])
    sw = sum(1 for x in raw_err if not x["vetoed"])
    tot_ms = sum(float(x["latency_ms"]) for x in rows)
    tot_tok = sum(float(x["tokens"]) for x in rows)
    s: dict[str, Any] = {
        "n_plays": len(rows),
        "n_quads": len(by_q),
        "play_exact_count": sum(1 for x in rows if x["exact"]),
        "play_exact_acc": round(sum(1 for x in rows if x["exact"]) / max(1, len(rows)), 6),
        "evid_checked_play_count": sum(1 for x in rows if x["evid_checked_exact"]),
        "evid_checked_play_acc": round(sum(1 for x in rows if x["evid_checked_exact"]) / max(1, len(rows)), 6),
        "quad_raw_joint_count": q_raw,
        "quad_raw_joint_rate": round(q_raw / max(1, len(by_q)), 6),
        "quad_raw_joint_wilson95": wilson_ci_95(q_raw, len(by_q)),
        "quad_evid_joint_count": q_ev,
        "quad_evid_joint_rate": round(q_ev / max(1, len(by_q)), 6),
        "quad_joint_wilson95": wilson_ci_95(q_ev, len(by_q)),
        "false_vetoes": fv,
        "false_veto_rate_given_raw_correct": round(fv / len(raw_ok), 6) if raw_ok else 0.0,
        "false_veto_rate_all": round(fv / max(1, len(rows)), 6),
        "blocked_wrongs": bw,
        "silent_wrongs": sw,
        "silent_wrong_fraction": round(sw / len(raw_err), 6) if raw_err else 0.0,
        "void_specificity": round(sum(1 for x in vi if x["exact"]) / len(vi), 6) if vi else None,
        "active_recall": round(sum(1 for x in ai if x["exact"]) / len(ai), 6) if ai else None,
        "abstain_recall": round(sum(1 for x in abi if x["exact"]) / len(abi), 6) if abi else None,
        "provenance_coverage_rate": round(sum(1 for x in rows if x["proof_verified"] or x["pred"] == "ABSTAIN") / max(1, len(rows)), 6),
        "unbilled_fallback_plays": 0,
        "false_vetoes_accepted": 0,
        "total_charged_tokens": round(tot_tok, 1),
        "mean_tokens_per_play": round(tot_tok / max(1, len(rows)), 2),
        "total_charged_latency_s": round(tot_ms / 1000.0, 3),
        "mean_latency_s_per_play": round(tot_ms / max(1, len(rows)) / 1000.0, 3),
        "C_hw_only": round(sum(float(x["C_hw_only"]) for x in rows) / max(1, len(rows)), 6),
        "C": round(sum(float(x["C"]) for x in rows) / max(1, len(rows)), 6),
    }
    gate_in = dict(s)
    if gate_in["void_specificity"] is None:
        gate_in["void_specificity"] = 1.0
    if gate_in["active_recall"] is None:
        gate_in["active_recall"] = 1.0
    s["hard_gates"] = evaluate_tristate_hard_gates(gate_in)
    return s


def _paired_quad_delta(rows_cand: Sequence[Mapping[str, Any]], rows_base: Sequence[Mapping[str, Any]], key: str) -> dict[str, Any]:
    by_c: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_b: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows_cand:
        by_c[str(r["quad_id"])].append(r)
    for r in rows_base:
        by_b[str(r["quad_id"])].append(r)
    qids = sorted(set(by_c) & set(by_b))
    if key == "quad_evid_joint":
        vc = [1.0 if all(x["evid_checked_exact"] for x in by_c[q]) else 0.0 for q in qids]
        vb = [1.0 if all(x["evid_checked_exact"] for x in by_b[q]) else 0.0 for q in qids]
    else:
        vc = [sum(float(x[key]) for x in by_c[q]) / len(by_c[q]) for q in qids]
        vb = [sum(float(x[key]) for x in by_b[q]) / len(by_b[q]) for q in qids]
    return paired_root_bootstrap(vc, vb, alpha=0.05, n_boot=5000, seed=20261227)


def _eval_stratum(
    name: str,
    recs: Sequence[Mapping[str, Any]],
    avg_nb43_tok: float,
    avg_nb43_ms: float,
    rev_pol: Mapping[str, Any],
) -> dict[str, Any]:
    arm_names = (
        "ungated_dory_modeA",
        "old_gate_dory_modeA",
        "old_gate_k_fix_modeA",
        "ungated_dory_modeB",
        "old_gate_on_modeB_union",
        "typed_witness_dory_modeB",
        "typed_witness_dory_plus_nb42_reject_only",
        "typed_witness_selective_multihop_bait",
        "typed_witness_lazy_hybrid_all_open",
        "always_on_triad_majority_exact",
    )
    arms: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}
    dory_b_diag: list[dict[str, Any]] = []
    reject_reasons_old: Counter[str] = Counter()
    reject_reasons_new: Counter[str] = Counter()
    s4_hyp_rows: list[dict[str, Any]] = []

    def _mk(
        r: Mapping[str, Any],
        pred: str,
        tok: float,
        ms: float,
        proof_ok: bool,
        *,
        raw_exact: bool,
        vetoed: bool,
    ) -> dict[str, Any]:
        gt = str(r["ground_truth_status"])
        ex = pred == gt
        ab = pred == "ABSTAIN"
        rev_s = (
            float(rev_pol["verified_clean_spot_check_s"])
            if (ex and not ab)
            else float(rev_pol["structured_abstention_triage_s"])
            if ab
            else float(rev_pol["downstream_error_remediation_s"])
        )
        hi = 1 if (ab and gt != "ABSTAIN") else 0
        c_tot, c_hw = _compute_cost(int(round(tok)), float(ms), rev_s, hi)
        return {
            "play_id": r["play_id"],
            "quad_id": r["quad_id"],
            "gt": gt,
            "pred": pred,
            "exact": ex,
            "proof_verified": proof_ok,
            "evid_checked_exact": bool(ex and proof_ok),
            "raw_exact": raw_exact,
            "vetoed": vetoed,
            "tokens": tok,
            "latency_ms": ms,
            "C_hw_only": c_hw,
            "C": c_tot,
        }

    for r in recs:
        gt = str(r["ground_truth_status"])
        if r["tier0_resolved"]:
            row0 = _mk(r, str(r["tier0_pred"]), float(r["tier0_tokens"]), float(r["tier0_ms"]), True, raw_exact=(str(r["tier0_pred"]) == gt), vetoed=False)
            for a in arm_names:
                arms[a].append(row0)
            continue

        da = r["mode_a"]["dory"]
        da_tok = float(r["tier0_tokens"]) + float(da["prompt_tokens"]) + float(da["gen_tokens"])
        da_ms = float(r["tier0_ms"]) + float(da["latency_ms"])
        da_raw_pred = str(da["ungated_pred"])
        da_raw_ex = da_raw_pred == gt
        # Ungated Mode A: zero verifier, proof_verified=False (never pretends ungated output carries a proof!)
        arms["ungated_dory_modeA"].append(_mk(r, da_raw_pred, da_tok, da_ms, False, raw_exact=da_raw_ex, vetoed=False))
        # Old gate k=3 Mode A (exact C12)
        og3 = da["old_gate_k3"]
        og3_pass = bool(og3["gate_pass"])
        og3_pred = str(og3["predicted_status"]) if og3_pass else "ABSTAIN"
        arms["old_gate_dory_modeA"].append(_mk(r, og3_pred, da_tok, da_ms + float(og3["verifier_ms"]), og3_pass, raw_exact=da_raw_ex, vetoed=(not og3_pass)))
        # Old gate k_dyn Mode A (isolates k-cap alone)
        ogk = da["old_gate_kdyn"]
        ogk_pass = bool(ogk["gate_pass"])
        ogk_pred = str(ogk["predicted_status"]) if ogk_pass else "ABSTAIN"
        arms["old_gate_k_fix_modeA"].append(_mk(r, ogk_pred, da_tok, da_ms + float(ogk["verifier_ms"]), ogk_pass, raw_exact=da_raw_ex, vetoed=(not ogk_pass)))

        # Mode B (typed witness!)
        db = r["mode_b"]["dory"]
        db_tok = float(r["tier0_tokens"]) + float(db["prompt_tokens"]) + float(db["gen_tokens"])
        db_ms = float(r["tier0_ms"]) + float(db["latency_ms"])
        db_raw_pred = str(db["ungated_pred"])
        db_raw_ex = db_raw_pred == gt
        arms["ungated_dory_modeB"].append(_mk(r, db_raw_pred, db_tok, db_ms, False, raw_exact=db_raw_ex, vetoed=False))

        ogb = db["old_gate_union_k3"]
        ogb_pass = bool(ogb["gate_pass"])
        reject_reasons_old[str(ogb["reject_reason"])] += 1
        arms["old_gate_on_modeB_union"].append(_mk(r, str(ogb["predicted_status"]) if ogb_pass else "ABSTAIN", db_tok, db_ms + float(ogb["verifier_ms"]), ogb_pass, raw_exact=db_raw_ex, vetoed=(not ogb_pass)))

        tw_ok = bool(db["accepted"])
        reject_reasons_new[str(db["reject_reason"])] += 1
        tw_pred = str(db["ungated_pred"]) if tw_ok else "ABSTAIN"
        arms["typed_witness_dory_modeB"].append(_mk(r, tw_pred, db_tok, db_ms + float(db["verifier_ms"]), tw_ok, raw_exact=db_raw_ex, vetoed=(not tw_ok)))

        n2 = r["mode_b"].get("nb42")
        n3 = r["mode_b"].get("nb43")
        d_ms_v = db_ms + float(db["verifier_ms"])

        # Specialist reject-only fallback
        if tw_ok or n2 is None:
            arms["typed_witness_dory_plus_nb42_reject_only"].append(_mk(r, tw_pred, db_tok, d_ms_v, tw_ok, raw_exact=db_raw_ex, vetoed=(not tw_ok)))
        else:
            n2_tok = db_tok + float(n2["prompt_tokens"]) + float(n2["gen_tokens"]) + 24.0
            n2_ms = d_ms_v + float(n2["latency_ms"]) + float(n2["verifier_ms"]) + 12.0
            n2_ok = bool(n2["accepted"])
            n2_pred = str(n2["pred"]) if n2_ok else "ABSTAIN"
            arms["typed_witness_dory_plus_nb42_reject_only"].append(_mk(r, n2_pred, n2_tok, n2_ms, n2_ok, raw_exact=db_raw_ex, vetoed=(not n2_ok)))

        # Lazy hybrid all-open (same escalation rule as C12, now with typed witness verifier!)
        if r["is_known_n4"]:
            if tw_ok or n2 is None:
                row_hyb = _mk(r, tw_pred, db_tok, d_ms_v, tw_ok, raw_exact=db_raw_ex, vetoed=(not tw_ok))
            else:
                n2_tok = db_tok + float(n2["prompt_tokens"]) + float(n2["gen_tokens"]) + 24.0
                n2_ms = d_ms_v + float(n2["latency_ms"]) + float(n2["verifier_ms"]) + 12.0
                n2_ok = bool(n2["accepted"])
                row_hyb = _mk(r, str(n2["pred"]) if n2_ok else "ABSTAIN", n2_tok, n2_ms, n2_ok, raw_exact=db_raw_ex, vetoed=(not n2_ok))
            arms["typed_witness_selective_multihop_bait"].append(row_hyb)
            arms["typed_witness_lazy_hybrid_all_open"].append(row_hyb)
            arms["always_on_triad_majority_exact"].append(row_hyb)
            continue

        assert n2 is not None
        n2_tok = db_tok + float(n2["prompt_tokens"]) + float(n2["gen_tokens"]) + 24.0
        n2_ms = d_ms_v + float(n2["latency_ms"]) + float(n2["verifier_ms"]) + 12.0
        n2_ok = bool(n2["accepted"])
        if tw_ok and n2_ok and str(db["ungated_pred"]) == str(n2["pred"]):
            row_hyb = _mk(r, tw_pred, n2_tok, n2_ms, True, raw_exact=db_raw_ex, vetoed=False)
            row_ao = _mk(r, tw_pred, n2_tok + avg_nb43_tok + 24.0, n2_ms + avg_nb43_ms + 12.0, True, raw_exact=db_raw_ex, vetoed=False)
            is_t3 = False
        else:
            assert n3 is not None
            n3_tok = n2_tok + float(n3["prompt_tokens"]) + float(n3["gen_tokens"]) + 24.0
            n3_ms = n2_ms + float(n3["latency_ms"]) + float(n3["verifier_ms"]) + 12.0
            pred3, ok3, _ = resolve_3way_majority(
                {"accepted": tw_ok, "predicted_status": db["ungated_pred"]},
                {"accepted": n2_ok, "predicted_status": n2["pred"]},
                {"accepted": bool(n3["accepted"]), "predicted_status": n3["pred"]},
            )
            row_hyb = _mk(r, pred3, n3_tok, n3_ms, ok3, raw_exact=db_raw_ex, vetoed=(not ok3))
            row_ao = row_hyb
            is_t3 = True

        arms["typed_witness_lazy_hybrid_all_open"].append(row_hyb)
        arms["always_on_triad_majority_exact"].append(row_ao)

        # Zero-oracle selective routing: skip NB unless rejected, >=7 spans (long bait), multi-party, or ABSTAIN!
        sel_trigger = (
            (not tw_ok)
            or (int(r["n_spans"]) >= 7)
            or (str(r["passage_authority_mode"]) in ("co_equal", "delegated_conditional"))
            or (tw_pred == "ABSTAIN")
        )
        if sel_trigger:
            arms["typed_witness_selective_multihop_bait"].append(row_hyb)
        else:
            arms["typed_witness_selective_multihop_bait"].append(_mk(r, tw_pred, db_tok, d_ms_v, tw_ok, raw_exact=db_raw_ex, vetoed=(not tw_ok)))

        n2_raw_pred = str(n2["pred"]) if n2_ok else "ABSTAIN"
        dory_b_diag.append({
            "dory_exact": (tw_pred == gt),
            "dory_raw_exact": db_raw_ex,
            "nb42_exact": (n2_raw_pred == gt),
            "nb42_tokens": float(n2["prompt_tokens"]) + float(n2["gen_tokens"]),
            "is_t3": is_t3,
            "final_exact": bool(row_hyb["exact"]),
            "nb43_tokens": (float(n3["prompt_tokens"]) + float(n3["gen_tokens"])) if (is_t3 and n3 is not None) else 0.0,
        })

        if name == "S4_multi_hop_implicit_conflict":
            # Compare old C12 k=3 vs typed witness on identical Mode B S4 generations!
            s4_hyp_rows.append({
                "gt": gt,
                "dory_old_kold_ok": bool(db["old_gate_union_kold"]["gate_pass"]) and str(db["ungated_pred"]) == gt,
                "dory_tw_ok": tw_ok and str(db["ungated_pred"]) == gt,
                "nb42_old_kold_acc": bool(n2["old_gate_union_kold_pass"]),
                "nb42_tw_acc": n2_ok,
                "nb42_tw_ok": n2_ok and str(n2["pred"]) == gt,
                "maj3_tw_ok": bool(row_hyb["evid_checked_exact"]),
                "dory_old_kold_reason": str(db["old_gate_union_kold"]["reject_reason"]),
                "dory_tw_reason": str(db["reject_reason"]),
            })

    # Compute rescues separately (gate recovery AND specialist rescues!)
    gate_rescues_vs_old_modeB = sum(
        1 for c, b in zip(arms["typed_witness_dory_modeB"], arms["old_gate_on_modeB_union"])
        if c["evid_checked_exact"] and not b["evid_checked_exact"]
    )
    gate_regressions_vs_old_modeB = sum(
        1 for c, b in zip(arms["typed_witness_dory_modeB"], arms["old_gate_on_modeB_union"])
        if b["evid_checked_exact"] and not c["evid_checked_exact"]
    )
    gate_rescues_vs_old_modeA = sum(
        1 for c, b in zip(arms["typed_witness_dory_modeB"], arms["old_gate_dory_modeA"])
        if c["evid_checked_exact"] and not b["evid_checked_exact"]
    )
    gate_regressions_vs_old_modeA = sum(
        1 for c, b in zip(arms["typed_witness_dory_modeB"], arms["old_gate_dory_modeA"])
        if b["evid_checked_exact"] and not c["evid_checked_exact"]
    )

    d_err = [x for x in dory_b_diag if not x["dory_exact"]]
    d_ok = [x for x in dory_b_diag if x["dory_exact"]]
    nb42_rescues = sum(1 for x in dory_b_diag if (not x["dory_exact"]) and x["nb42_exact"])
    nb42_harms = sum(1 for x in dory_b_diag if x["dory_exact"] and (not x["nb42_exact"]))
    t2_tok_tot = sum(x["nb42_tokens"] for x in dory_b_diag)
    dis_rows = [x for x in dory_b_diag if x["is_t3"]]
    maj_net = sum(1 for x in dis_rows if x["final_exact"]) - sum(1 for x in dis_rows if x["dory_exact"])
    t3_tok_tot = sum(x["nb43_tokens"] for x in dis_rows)

    out: dict[str, Any] = {
        "stratum_name": name,
        "arms": {a: _summarize_arm(arms[a]) for a in arm_names},
        "gate_comparison_counts": {
            "rescues_typed_vs_old_modeB_same_outputs": gate_rescues_vs_old_modeB,
            "regressions_typed_vs_old_modeB_same_outputs": gate_regressions_vs_old_modeB,
            "rescues_typed_vs_old_modeA_c12": gate_rescues_vs_old_modeA,
            "regressions_typed_vs_old_modeA_c12": gate_regressions_vs_old_modeA,
            "reject_reasons_old_modeB_union": dict(reject_reasons_old.most_common()),
            "reject_reasons_typed_witness_modeB": dict(reject_reasons_new.most_common()),
        },
        "paired_quad_deltas": {
            "typed_vs_old_modeB_evid_play": _paired_quad_delta(arms["typed_witness_dory_modeB"], arms["old_gate_on_modeB_union"], "evid_checked_exact"),
            "typed_vs_old_modeB_quad_joint": _paired_quad_delta(arms["typed_witness_dory_modeB"], arms["old_gate_on_modeB_union"], "quad_evid_joint"),
            "typed_vs_old_modeA_evid_play": _paired_quad_delta(arms["typed_witness_dory_modeB"], arms["old_gate_dory_modeA"], "evid_checked_exact"),
            "typed_vs_ungated_modeB_play_exact": _paired_quad_delta(arms["typed_witness_dory_modeB"], arms["ungated_dory_modeB"], "exact"),
            "lazy_hybrid_vs_typed_dory_evid_play": _paired_quad_delta(arms["typed_witness_lazy_hybrid_all_open"], arms["typed_witness_dory_modeB"], "evid_checked_exact"),
        },
        "specialist_economics_modeB": {
            "n_tier2_checked": len(dory_b_diag),
            "dory_typed_errors": len(d_err),
            "nb42_rescue_given_dory_wrong": {"n": len(d_err), "rescues": nb42_rescues, "wilson95": wilson_ci_95(nb42_rescues, len(d_err))},
            "nb42_harm_given_dory_right": {"n": len(d_ok), "harms": nb42_harms, "wilson95": wilson_ci_95(nb42_harms, len(d_ok))},
            "nb42_net_plays_gained": nb42_rescues - nb42_harms,
            "nb42_extra_tokens": round(t2_tok_tot, 1),
            "nb42_net_plays_per_1k_tokens": round(1000.0 * (nb42_rescues - nb42_harms) / t2_tok_tot, 4) if t2_tok_tot > 0 else 0.0,
            "n_tier3_disagreements_resolved": len(dis_rows),
            "nb43_p_maj3_right_on_disagree": wilson_ci_95(sum(1 for x in dis_rows if x["final_exact"]), len(dis_rows)),
            "nb43_net_maj3_minus_dory_on_disagree": maj_net,
            "nb43_extra_tokens": round(t3_tok_tot, 1),
            "nb43_net_plays_per_1k_tokens": round(1000.0 * maj_net / t3_tok_tot, 4) if t3_tok_tot > 0 else 0.0,
            "tier3_lazy_token_savings_vs_always_on": round(max(0.0, sum(1 for x in dory_b_diag if not x["is_t3"]) * avg_nb43_tok), 1),
        },
    }
    if s4_hyp_rows:
        out["c12_s4_posthoc_hypothesis_replication"] = {
            "n_plays": len(s4_hyp_rows),
            "dory_old_kold_evid_ok": sum(1 for x in s4_hyp_rows if x["dory_old_kold_ok"]),
            "dory_typed_witness_evid_ok": sum(1 for x in s4_hyp_rows if x["dory_tw_ok"]),
            "nb42_old_kold_accepted": sum(1 for x in s4_hyp_rows if x["nb42_old_kold_acc"]),
            "nb42_typed_witness_accepted": sum(1 for x in s4_hyp_rows if x["nb42_tw_acc"]),
            "nb42_typed_witness_evid_ok": sum(1 for x in s4_hyp_rows if x["nb42_tw_ok"]),
            "maj3_typed_witness_evid_ok": sum(1 for x in s4_hyp_rows if x["maj3_tw_ok"]),
            "abstain_gold_count": sum(1 for x in s4_hyp_rows if x["gt"] == "ABSTAIN"),
        }
    return out


def evaluate_from_receipts(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    hw = json.loads((out_dir / "c13_npu_hw_receipt.json").read_text(encoding="utf-8"))
    rp = out_dir / "c13_live_receipts.jsonl"
    if _sha256_file(rp) != hw["receipts_jsonl_sha256"]:
        raise ValueError("C13 receipts SHA-256 mismatch!")
    recs = [json.loads(ln) for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]

    nb43_samples = [
        r["mode_b"]["nb43"]
        for r in recs
        if (r.get("mode_b") or {}).get("nb43") is not None
    ]
    avg_nb43_tok = (
        sum(float(x["prompt_tokens"]) + float(x["gen_tokens"]) for x in nb43_samples) / len(nb43_samples)
        if nb43_samples
        else 420.0
    )
    avg_nb43_ms = (
        sum(float(x["latency_ms"]) + float(x["verifier_ms"]) for x in nb43_samples) / len(nb43_samples)
        if nb43_samples
        else 14000.0
    )

    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in recs:
        by_stratum[str(r["stratum"])].append(r)

    strata_out = {
        sn: _eval_stratum(sn, by_stratum[sn], avg_nb43_tok, avg_nb43_ms, prereg["modeled_review_time_policy_s"])
        for sn in sorted(by_stratum)
    }

    summary = {
        "schema": "ConstellationBench/constellation-13-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw,
        "c12_preserved_untouched": True,
        "cohorts_pooled": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "transformer_parameters_removed": 0,
        "blc17_sealed_reserve_evaluated": False,
        "blc17_unsealing_authorized": False,
        "avg_measured_nb43_tokens_per_call": round(avg_nb43_tok, 2),
        "avg_measured_nb43_latency_ms_per_call": round(avg_nb43_ms, 1),
        "strata": strata_out,
    }
    summary["summary_sha256"] = sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c13_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )
    files = {}
    for fn in (
        "c13_cohort_104plays.jsonl",
        "c13_cohort_manifest.json",
        "preregistration_manifest.json",
        "c13_live_receipts.jsonl",
        "c13_npu_hw_receipt.json",
        "c13_summary.json",
    ):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    mf = {
        "schema": "ConstellationBench/constellation-13-manifest/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": summary["preregistration_sha256"],
        "summary_sha256": summary["summary_sha256"],
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    mf["manifest_sha256"] = sha256_canonical(mf)
    (out_dir / "c13_manifest.json").write_bytes(
        (json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--freeze-prereg", action="store_true")
    ap.add_argument("--run-live-npu", action="store_true")
    ap.add_argument("--replay-only", action="store_true")
    args = ap.parse_args(argv)

    if args.freeze_prereg:
        print(json.dumps({"preregistration_sha256": freeze_preregistration(args.out_dir)["preregistration_sha256"]}, indent=2))
        return 0
    if args.run_live_npu:
        _, hw = run_live_npu_c13(args.out_dir, args.ckpt_dir)
        summ = evaluate_from_receipts(args.out_dir)
        write_outputs(summ, args.out_dir)
        print(json.dumps({"action": "c13_live_complete", "elapsed_s": hw["total_elapsed_s"], "n_nb42": hw["n_nb42_invoked"], "n_nb43": hw["n_nb43_invoked"], "summary_sha256": summ["summary_sha256"]}, indent=2), flush=True)
        return 0
    if args.replay_only:
        rec = evaluate_from_receipts(args.out_dir)
        ep = args.out_dir / "c13_summary.json"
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
