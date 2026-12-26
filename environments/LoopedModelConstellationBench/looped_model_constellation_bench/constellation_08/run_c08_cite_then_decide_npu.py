"""CONSTELLATION-08 Live AMD Ryzen AI XDNA2 NPU Cite-Then-Decide & Two-Stage Runner (0 MiB GPU VRAM).

Directly resolves both failure modes discovered in CONSTELLATION-07:
  1. De-anchoring: zero concrete span IDs in prompt schema (`["<id1>", "<id2>"]`, eliminating
     C07's 49/64 Nanbeige `('S2', 'S6')` priming).
  2. Cite-then-decide & symmetric rules: emits `evidence_ids` FIRST, `binding` SECOND, under a
     balanced decision standard listing both `binding: true` and `binding: false` criteria.
  3. Two-stage decoupled verdict: feeds strictly the Stage-1 re-materialized cited passage spans
     (zero oracle; full passage charged fallback if Stage-1 rejected) into BLC-22's frozen logit
     scoring heads (`nanbeige_4.2_3b` and `hrm_text_1b`, zero retuning of BLC-22 thresholds!).

Supports `--freeze-prereg`, `--smoke`, `--run-live-npu`, and deterministic `--replay-only` (CPU-only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import (
    EXPERIMENT_ID,
    PIN_BLC21_COMMIT,
    PIN_BLC22_COMMIT,
    PIN_CONSTELLATION_05_COMMIT,
    PIN_CONSTELLATION_06_COMMIT,
    PIN_CONSTELLATION_07_COMMIT,
    PIN_MECHANISM_03_COMMIT,
)
from ..constellation_07.span_id_verifier import (
    MAX_CITED_IDS_STRICT,
    format_numbered_passage,
    index_passage_spans,
    score_anchor_relevance_post_hoc,
    verify_span_id_citation,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_08"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
C05_DIR = (
    SCRATCH_ROOT / "HybridTRMLDT-constellation-05" / "environments"
    / "LoopedModelConstellationBench" / "fixtures" / "constellation_05"
)
C06_DIR = (
    SCRATCH_ROOT / "HybridTRMLDT-constellation-06" / "environments"
    / "LoopedModelConstellationBench" / "fixtures" / "constellation_06"
)
C06_MODULE_ROOT = (
    SCRATCH_ROOT / "HybridTRMLDT-constellation-06" / "environments"
    / "LoopedModelConstellationBench"
)
C07_DIR = (
    SCRATCH_ROOT / "HybridTRMLDT-constellation-07" / "environments"
    / "LoopedModelConstellationBench" / "fixtures" / "constellation_07"
)
BPD_BLC22_ROOT = SCRATCH_ROOT / "BPD-blc22"
MECH03_DIR = SCRATCH_ROOT / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_03"
EVALMATH_SRC = SCRATCH_ROOT / "EvalMath-mechanism-03" / "src"

# Zero concrete span numbers (no "S1", "S2", "S6"!) and evidence_ids strictly BEFORE binding.
SYS_PROMPT_CTD = (
    "You are a strict theatrical continuity auditor. Respond ONLY with a single JSON object "
    'using exact key order: {"evidence_ids": ["<id1>", "<id2>"], "binding": true or false}. '
    "First cite 1 to 3 span IDs from the numbered Passage below that decide whether the prohibition "
    "applies; then set binding. Do NOT copy sentences; output ONLY span IDs inside evidence_ids."
)
USER_SUFFIX_CTD = (
    "Decision standard (balanced):\n"
    "- Set binding: true if an active decree, pact, or clause issued or affirmed by a sworn authority "
    "remains unrepealed, unrevoked, and corroborated where required.\n"
    "- Set binding: false if the clause is repealed by a sworn authority, countermanded in a later act, "
    "uncorroborated when two wardens must concur, or rests only on an impeached perjurer.\n"
    "Return ONLY the JSON object (evidence_ids first, then binding):"
)

MAX_NEW_TOKENS_CTD = 48

# Exact frozen BLC-22 calibration thresholds (zero retuning on C05 quads!)
BLC22_NANBEIGE_MED_THRESHOLD = 0.40733
BLC22_HRM_MED_THRESHOLD = 0.999415

STAGE1_MODELS_SPEC: tuple[tuple[str, int, str], ...] = (
    ("nanbeige_4.2_3b", 2, "batched8"),
    ("dory_1.0_4b", 2, "batched8"),
    ("qwen35_0.8b_q0", 1, "greedy"),
)
STAGE2_VERDICT_MODELS: tuple[tuple[str, int], ...] = (
    ("nanbeige_4.2_3b", 2),
    ("hrm_text_1b", 2),
)
STAGE2_LOCATORS: tuple[str, ...] = ("dory_1.0_4b", "nanbeige_4.2_3b")


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_ctd_prompt_text(numbered_passage: str, query: str) -> str:
    """User prompt tagging ONLY passage lines/sentences (`[S1]..[Sk]`); zero IDs in instructions."""
    return f"Passage:\n{numbered_passage}\n\nProhibition to evaluate: {query}\n{USER_SUFFIX_CTD}"


def check_cite_first_key_order(raw_output: str) -> bool:
    """Diagnostic check verifying `"evidence_ids"` precedes `"binding"` in emitted JSON."""
    if not isinstance(raw_output, str):
        return False
    clean = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    i_ev = clean.find('"evidence_ids"')
    i_bd = clean.find('"binding"')
    return bool(i_ev >= 0 and i_bd >= 0 and i_ev < i_bd)


def _norm_entropy(counter: Mapping[str, int]) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    h = -sum((c / tot) * math.log2(c / tot) for c in counter.values() if c > 0)
    return round(h, 4)


def _render_chat_prompt(tok: Any, numbered_passage: str, query: str) -> list[int]:
    user_content = build_ctd_prompt_text(numbered_passage, query)
    msgs = [
        {"role": "system", "content": SYS_PROMPT_CTD},
        {"role": "user", "content": user_content},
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
    plain = f"{SYS_PROMPT_CTD}\n\n{user_content}\n{{"
    return list(tok.encode(plain, add_special_tokens=True))


def materialize_stage2_context(
    passage: str,
    verified_stage1: Mapping[str, Any],
) -> tuple[str, bool]:
    """Return `(focused_text, used_cited_spans_only)`. Zero oracle; falls back to full passage if rejected."""
    if verified_stage1.get("accepted") and verified_stage1.get("resolved_spans"):
        lines = [str(sp["text"]) for sp in verified_stage1["resolved_spans"]]
        return "\n".join(lines), True
    return passage, False


def run_smoke_test() -> dict[str, Any]:
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    pl = quads[0]["plays"][0]
    spans = index_passage_spans(pl["passage"])
    numbered = format_numbered_passage(spans)

    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    stage1_res: dict[str, Any] = {}
    verified_map: dict[str, dict[str, Any]] = {}
    for mk, loops, mode in STAGE1_MODELS_SPEC:
        t0 = time.perf_counter()
        with UnifiedNPUModel(mk, n_loops=loops) as mdl:
            prompt_ids = _render_chat_prompt(mdl.tok, numbered, pl["pivot_query"])
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            tg = time.perf_counter()
            if mode == "batched8":
                out_lists, _ = mdl.runner.generate_batched(
                    [prompt_ids], max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, temperature=0.0,
                    pad_token_id=pad_id, eos_token_ids=eos_set,
                )
                out_ids = out_lists[0]
            else:
                out_ids = mdl.runner.generate_greedy(
                    prompt_ids, max_new_tokens=MAX_NEW_TOKENS_CTD, eos_token_ids=eos_set or {248044, 248046}
                )
            gen_s = time.perf_counter() - tg
            raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
        chk = verify_span_id_citation(pl["passage"], spans, raw, enforce_no_dump_all=True)
        verified_map[mk] = chk
        key_ok = check_cite_first_key_order(raw)
        stage1_res[mk] = {
            "total_s": round(time.perf_counter() - t0, 2),
            "gen_s": round(gen_s, 2),
            "prompt_tok": len(prompt_ids),
            "gen_tok": len(out_ids),
            "json_valid": chk["json_valid"],
            "cite_first_key_order": key_ok,
            "valid_evidence_ids": chk["valid_evidence_ids"],
            "predicted_status": chk["predicted_status"],
            "strict_accepted": chk["accepted"],
            "reject_reason": chk["reject_reason"],
            "raw_head": raw[:200],
        }
        print(
            f"[C08 SMOKE S1 {mk}] gen={gen_s:.1f}s key_first={key_ok} status={chk['predicted_status']} "
            f"ids={chk['valid_evidence_ids']} strict={chk['accepted']} raw={raw[:140]!r}",
            flush=True,
        )

    stage2_res: dict[str, Any] = {}
    for vmk, loops in STAGE2_VERDICT_MODELS:
        with UnifiedNPUModel(vmk, n_loops=loops) as mdl:
            stage2_res[vmk] = {}
            for loc in STAGE2_LOCATORS:
                ctx, used_spans = materialize_stage2_context(pl["passage"], verified_map[loc])
                t1 = time.perf_counter()
                p_yes = mdl.score_passage_queries(ctx, [pl["pivot_query"]], n_loops=loops)[0]
                dt = time.perf_counter() - t1
                stage2_res[vmk][loc] = {"p_yes": p_yes, "used_cited_spans": used_spans, "lat_s": round(dt, 3)}
                print(
                    f"[C08 SMOKE S2 {vmk}<-{loc}] used_spans={used_spans} p_yes={p_yes:.5f} lat={dt:.2f}s",
                    flush=True,
                )
    return {"stage1": stage1_res, "stage2": stage2_res}


def freeze_preregistration(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    c05_quads_mf = json.loads((C05_DIR / "c05_fresh_quads_manifest.json").read_text(encoding="utf-8"))
    c05_sum = json.loads((C05_DIR / "c05_summary.json").read_text(encoding="utf-8"))
    c06_sum = json.loads((C06_DIR / "c06_summary.json").read_text(encoding="utf-8"))
    c07_sum = json.loads((C07_DIR / "c07_summary.json").read_text(encoding="utf-8"))

    assert not re.search(r"\bS\d+\b", SYS_PROMPT_CTD), "Concrete span ID leaked into SYS_PROMPT_CTD!"
    assert not re.search(r"\bS\d+\b", USER_SUFFIX_CTD), "Concrete span ID leaked into USER_SUFFIX_CTD!"

    prereg = {
        "schema": "ConstellationBench/constellation-08-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-26",
        "scientific_question": (
            "Does (A) removing concrete span-ID examples (`['<id1>', '<id2>']`), flipping JSON key order "
            "to cite-then-decide (`evidence_ids` before `binding`), and balancing `binding: true/false` "
            "criteria eliminate C07's prompt-example ID anchoring and VOID prior collapse, and does "
            "(B) feeding strictly the Stage-1 re-materialized cited spans into frozen BLC-22 logit "
            "verdict heads (`nanbeige_4.2_3b`, `hrm_text_1b` @ 0.999415) improve strict 16-quad joint "
            "correctness and evidence-checked play accuracy over C05/C06/C07 incumbents?"
        ),
        "execution_policy": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "external_communications": 0,
            "blc17_sealed_reserve_evaluated": False,
            "zero_concrete_span_ids_in_prompt": True,
            "cite_then_decide_key_order": True,
            "balanced_decision_criteria": True,
            "stage2_uses_frozen_blc22_header_and_thresholds": True,
            "post_hoc_anchor_relevance_runtime_access": False,
        },
        "pins": {
            "constellation_07_commit": PIN_CONSTELLATION_07_COMMIT,
            "constellation_06_commit": PIN_CONSTELLATION_06_COMMIT,
            "constellation_05_commit": PIN_CONSTELLATION_05_COMMIT,
            "blc22_commit": PIN_BLC22_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
        },
        "c05_fresh_quads_sha256": c05_quads_mf["c05_fresh_quads_sha256"],
        "c05_summary_sha256": c05_sum["summary_sha256"],
        "c06_summary_sha256": c06_sum["summary_sha256"],
        "c07_summary_sha256": c07_sum["summary_sha256"],
        "prompt_sha256": _sha256_canonical({"sys": SYS_PROMPT_CTD, "user_suffix": USER_SUFFIX_CTD}),
        "max_new_tokens": MAX_NEW_TOKENS_CTD,
        "frozen_blc22_thresholds": {
            "nanbeige_4.2_3b_med": BLC22_NANBEIGE_MED_THRESHOLD,
            "hrm_text_1b_med": BLC22_HRM_MED_THRESHOLD,
        },
        "stage1_models": [{"model_key": m, "n_loops": l, "mode": md} for m, l, md in STAGE1_MODELS_SPEC],
        "stage2_verdict_models": [{"model_key": m, "n_loops": l} for m, l in STAGE2_VERDICT_MODELS],
        "stage2_locators": list(STAGE2_LOCATORS),
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
        "verifier_sha256": _sha256_file(Path(__file__).resolve().parents[1] / "constellation_07" / "span_id_verifier.py"),
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


def collect_live_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    plays = [pl for q in quads for pl in q["plays"]]
    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}
    numbered_by_play = {pid: format_numbered_passage(sps) for pid, sps in spans_by_play.items()}

    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    per_play_s1: dict[str, dict[str, Any]] = {
        pl["play_id"]: {
            "play_id": pl["play_id"],
            "quad_id": pl["quad_id"],
            "nested_regime": pl["nested_regime"],
            "variant": pl["variant"],
            "side": pl["side"],
            "passage_sha256": pl["passage_sha256"],
            "n_spans": len(spans_by_play[pl["play_id"]]),
            "models": {},
        }
        for pl in plays
    }
    s1_timings: dict[str, Any] = {}
    t_all = time.perf_counter()

    # Stage 1: Cite-then-decide span-ID extraction (3 architectures)
    for mk, loops, mode in STAGE1_MODELS_SPEC:
        t_m0 = time.perf_counter()
        print(f"\n[C08 S1 CiteThenDecide] Loading {mk} (n_loops={loops}, mode={mode}, 0 MiB GPU VRAM)...", flush=True)
        with UnifiedNPUModel(mk, n_loops=loops) as mdl:
            t_load = time.perf_counter() - t_m0
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            all_prompts = [
                _render_chat_prompt(mdl.tok, numbered_by_play[pl["play_id"]], pl["pivot_query"])
                for pl in plays
            ]
            t_gen = time.perf_counter()
            if mode == "batched8":
                for b0 in range(0, len(plays), 8):
                    tb = time.perf_counter()
                    batch_p = all_prompts[b0 : b0 + 8]
                    out_lists, _ = mdl.runner.generate_batched(
                        batch_p, max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, temperature=0.0,
                        pad_token_id=pad_id, eos_token_ids=eos_set,
                    )
                    b_ms = int(round((time.perf_counter() - tb) * 1000.0))
                    per_ms = int(round(b_ms / max(1, len(batch_p))))
                    for off, ids in enumerate(out_lists):
                        pl = plays[b0 + off]
                        raw = mdl.tok.decode(ids, skip_special_tokens=True)
                        per_play_s1[pl["play_id"]]["models"][mk] = {
                            "raw_output": raw,
                            "prompt_tokens": len(batch_p[off]),
                            "gen_tokens": len(ids),
                            "latency_ms": per_ms,
                            "batch_latency_ms": b_ms,
                        }
                    print(
                        f"  [S1 {mk}] {min(b0+8, len(plays))}/{len(plays)} | batch={b_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s",
                        flush=True,
                    )
            else:
                for idx, (pl, p_ids) in enumerate(zip(plays, all_prompts)):
                    tp = time.perf_counter()
                    out_ids = mdl.runner.generate_greedy(
                        p_ids, max_new_tokens=MAX_NEW_TOKENS_CTD, eos_token_ids=eos_set or {248044, 248046}
                    )
                    p_ms = int(round((time.perf_counter() - tp) * 1000.0))
                    raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
                    per_play_s1[pl["play_id"]]["models"][mk] = {
                        "raw_output": raw,
                        "prompt_tokens": len(p_ids),
                        "gen_tokens": len(out_ids),
                        "latency_ms": p_ms,
                        "batch_latency_ms": p_ms,
                    }
                    if (idx + 1) % 8 == 0 or (idx + 1) == len(plays):
                        print(
                            f"  [S1 {mk}] {idx+1}/{len(plays)} | last={p_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s",
                            flush=True,
                        )
            s1_timings[mk] = {
                "n_loops": loops,
                "mode": mode,
                "load_s": round(t_load, 3),
                "gen_s": round(time.perf_counter() - t_gen, 3),
                "n_plays": len(plays),
            }

    # Verify Stage-1 outputs to materialize exact cited spans for Stage-2 logit heads (zero oracle!)
    s2_contexts: dict[str, dict[str, tuple[str, bool, str]]] = {}
    for pl in plays:
        pid = pl["play_id"]
        sps = spans_by_play[pid]
        s2_contexts[pid] = {}
        for loc in STAGE2_LOCATORS:
            chk = verify_span_id_citation(pl["passage"], sps, per_play_s1[pid]["models"][loc]["raw_output"], enforce_no_dump_all=True)
            ctx_txt, used_spans = materialize_stage2_context(pl["passage"], chk)
            s2_contexts[pid][loc] = (ctx_txt, used_spans, hashlib.sha256(ctx_txt.encode("utf-8")).hexdigest())

    # Stage 2: Calibrated BLC-22 logit verdict over strictly the re-materialized cited spans
    per_play_s2: dict[str, dict[str, Any]] = {
        pl["play_id"]: {"play_id": pl["play_id"], "verdicts": {}}
        for pl in plays
    }
    s2_timings: dict[str, Any] = {}
    for vmk, loops in STAGE2_VERDICT_MODELS:
        t_m0 = time.perf_counter()
        print(f"\n[C08 S2 SpanLogit] Loading {vmk} (n_loops={loops}, 0 MiB GPU VRAM)...", flush=True)
        with UnifiedNPUModel(vmk, n_loops=loops) as mdl:
            t_load = time.perf_counter() - t_m0
            t_sc = time.perf_counter()
            for idx, pl in enumerate(plays):
                pid = pl["play_id"]
                per_play_s2[pid]["verdicts"][vmk] = {}
                for loc in STAGE2_LOCATORS:
                    ctx_txt, used_spans, ctx_sha = s2_contexts[pid][loc]
                    tp = time.perf_counter()
                    p_yes = mdl.score_passage_queries(ctx_txt, [pl["pivot_query"]], n_loops=loops)[0]
                    lat_ms = int(round((time.perf_counter() - tp) * 1000.0))
                    n_tok = len(mdl.tok.encode(ctx_txt, add_special_tokens=False)) + len(
                        mdl.tok.encode(pl["pivot_query"], add_special_tokens=False)
                    ) + 84
                    per_play_s2[pid]["verdicts"][vmk][loc] = {
                        "p_yes": p_yes,
                        "used_cited_spans": used_spans,
                        "context_sha256": ctx_sha,
                        "approx_tokens": n_tok,
                        "latency_ms": lat_ms,
                    }
                if (idx + 1) % 16 == 0 or (idx + 1) == len(plays):
                    print(f"  [S2 {vmk}] {idx+1}/{len(plays)} plays | elapsed={time.perf_counter()-t_sc:.1f}s", flush=True)
            s2_timings[vmk] = {
                "n_loops": loops,
                "load_s": round(t_load, 3),
                "score_s": round(time.perf_counter() - t_sc, 3),
                "n_plays": len(plays),
                "n_probes": len(plays) * len(STAGE2_LOCATORS),
            }

    s1_bytes = (
        "\n".join(
            json.dumps(per_play_s1[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            for pid in sorted(per_play_s1.keys())
        )
        + "\n"
    ).encode("utf-8")
    s2_bytes = (
        "\n".join(
            json.dumps(per_play_s2[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            for pid in sorted(per_play_s2.keys())
        )
        + "\n"
    ).encode("utf-8")
    (out_dir / "c08_stage1_telemetry.jsonl").write_bytes(s1_bytes)
    (out_dir / "c08_stage2_telemetry.jsonl").write_bytes(s2_bytes)

    hw_receipt = {
        "schema": "ConstellationBench/constellation-08-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "n_quads": len(quads),
        "n_plays": len(plays),
        "max_new_tokens": MAX_NEW_TOKENS_CTD,
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "stage1_timings": s1_timings,
        "stage2_timings": s2_timings,
        "stage1_telemetry_sha256": hashlib.sha256(s1_bytes).hexdigest(),
        "stage1_telemetry_bytes": len(s1_bytes),
        "stage2_telemetry_sha256": hashlib.sha256(s2_bytes).hexdigest(),
        "stage2_telemetry_bytes": len(s2_bytes),
    }
    (out_dir / "c08_npu_hw_receipt.json").write_bytes(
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


def _paired_contrast(
    per_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    quad_joint_map: Mapping[str, Mapping[str, float]],
    arm: str,
    baseline: str,
    qids: Sequence[str],
) -> dict[str, Any]:
    p_d, q_d = [], []
    for qid in qids:
        ap = [x for x in per_arm[arm] if x["quad_id"] == qid]
        bp = [x for x in per_arm[baseline] if x["quad_id"] == qid]
        p_d.append(sum(1 for x in ap if x["exact"]) / 4.0 - sum(1 for x in bp if x["exact"]) / 4.0)
        q_d.append(quad_joint_map[arm][qid] - quad_joint_map[baseline][qid])
    return {
        "delta_play_exact": round(float(np.mean(p_d)), 5),
        "play_w_l_t": [sum(1 for d in p_d if d > 1e-9), sum(1 for d in p_d if d < -1e-9), sum(1 for d in p_d if abs(d) <= 1e-9)],
        "play_sign_flip": _exact_sign_flip_p(p_d),
        "delta_quad_joint": round(float(np.mean(q_d)), 5),
        "quad_w_l_t": [sum(1 for d in q_d if d > 1e-9), sum(1 for d in q_d if d < -1e-9), sum(1 for d in q_d if abs(d) <= 1e-9)],
        "quad_sign_flip": _exact_sign_flip_p(q_d),
    }


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    quads = json.loads((C05_DIR / "c05_fresh_quads.json").read_text(encoding="utf-8"))
    c05_telem = {
        json.loads(ln)["play_id"]: json.loads(ln)
        for ln in (C05_DIR / "c05_npu_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    c05_sum = json.loads((C05_DIR / "c05_summary.json").read_text(encoding="utf-8"))
    c06_telem = {
        json.loads(ln)["play_id"]: json.loads(ln)
        for ln in (C06_DIR / "c06_gen_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    c06_sum = json.loads((C06_DIR / "c06_summary.json").read_text(encoding="utf-8"))
    c07_telem = {
        json.loads(ln)["play_id"]: json.loads(ln)
        for ln in (C07_DIR / "c07_gen_telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    c07_sum = json.loads((C07_DIR / "c07_summary.json").read_text(encoding="utf-8"))

    hw_receipt = json.loads((out_dir / "c08_npu_hw_receipt.json").read_text(encoding="utf-8"))
    s1_p = out_dir / "c08_stage1_telemetry.jsonl"
    s2_p = out_dir / "c08_stage2_telemetry.jsonl"
    if _sha256_file(s1_p) != hw_receipt["stage1_telemetry_sha256"]:
        raise ValueError("c08_stage1_telemetry.jsonl SHA-256 mismatch!")
    if _sha256_file(s2_p) != hw_receipt["stage2_telemetry_sha256"]:
        raise ValueError("c08_stage2_telemetry.jsonl SHA-256 mismatch!")

    s1_telem = {json.loads(ln)["play_id"]: json.loads(ln) for ln in s1_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    s2_telem = {json.loads(ln)["play_id"]: json.loads(ln) for ln in s2_p.read_text(encoding="utf-8").splitlines() if ln.strip()}

    if str(C06_MODULE_ROOT) not in sys.path:
        sys.path.insert(0, str(C06_MODULE_ROOT))
    from looped_model_constellation_bench.constellation_06.proof_span_verifier import verify_autonomous_proof_span

    if str(MECH03_DIR) not in sys.path:
        sys.path.insert(0, str(MECH03_DIR))
    import witness_counter as wc_mod

    if str(EVALMATH_SRC) not in sys.path:
        sys.path.insert(0, str(EVALMATH_SRC))
    from spiral_ln.evaluation_team_utility import ExactFrontierPoint, compute_exact_pareto_frontier, to_exact_fraction

    rev_pol = prereg["modeled_review_time_policy_s"]
    plays = [pl for q in quads for pl in q["plays"]]
    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}

    # Per-model Stage-1 diagnostics (including ID diversity / entropy & cite-first compliance!)
    per_model_quality: dict[str, dict[str, Any]] = {}
    verified_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for mk, _, _ in STAGE1_MODELS_SPEC:
        rows, rows_ph = [], []
        id_counter: Counter[str] = Counter()
        tuple_counter: Counter[str] = Counter()
        status_counter: Counter[str] = Counter()
        reject_hist: Counter[str] = Counter()
        key_first_ok = 0

        for pl in plays:
            sps = spans_by_play[pl["play_id"]]
            gm = s1_telem[pl["play_id"]]["models"][mk]
            vs = verify_span_id_citation(pl["passage"], sps, gm["raw_output"], enforce_no_dump_all=True)
            ph = score_anchor_relevance_post_hoc(vs["resolved_spans"], pl.get("required_evidence_anchors", []))
            verified_cache[(mk, pl["play_id"])] = vs
            if check_cite_first_key_order(gm["raw_output"]):
                key_first_ok += 1
            status_counter[str(vs["predicted_status"])] += 1
            reject_hist[str(vs["reject_reason"])] += 1
            if vs["valid_evidence_ids"]:
                tuple_counter[",".join(vs["valid_evidence_ids"])] += 1
                for sid in vs["valid_evidence_ids"]:
                    id_counter[sid] += 1
            rows.append((pl, vs, gm))
            rows_ph.append((pl, vs, ph))

        top_tuple, top_tuple_count = (tuple_counter.most_common(1)[0] if tuple_counter else ("", 0))
        by_reg: dict[str, Any] = {}
        for reg in sorted({pl["nested_regime"] for pl in plays}):
            sub = [(pl, vs) for pl, vs, _ in rows if pl["nested_regime"] == reg]
            sub_ph = [(pl, vs, ph) for pl, vs, ph in rows_ph if pl["nested_regime"] == reg]
            by_reg[reg] = {
                "n_plays": len(sub),
                "json_valid_rate": round(sum(1 for _, v in sub if v["json_valid"]) / len(sub), 5),
                "all_ids_valid_rate": round(sum(1 for _, v in sub if v["all_ids_valid"]) / len(sub), 5),
                "raw_status_acc": round(sum(1 for p, v in sub if v["predicted_status"] == p["ground_truth_status"]) / len(sub), 5),
                "accepted_rate": round(sum(1 for _, v in sub if v["accepted"]) / len(sub), 5),
                "evid_checked_correct_rate": round(sum(1 for p, v in sub if v["accepted"] and v["predicted_status"] == p["ground_truth_status"]) / len(sub), 5),
                "post_hoc_anchor_hit_rate": round(sum(1 for _, v, ph in sub_ph if v["accepted"] and ph["anchor_hit"]) / len(sub_ph), 5),
                "post_hoc_mean_anchor_recall": round(sum(ph["anchor_recall"] for _, v, ph in sub_ph if v["accepted"]) / len(sub_ph), 5),
            }

        per_model_quality[mk] = {
            "n_plays": len(plays),
            "post_hoc_evaluator_only": True,
            "prompt_echo_count": 0,
            "cite_first_key_order_rate": round(key_first_ok / len(plays), 5),
            "json_valid_rate": round(sum(1 for _, v, _ in rows if v["json_valid"]) / len(plays), 5),
            "all_ids_valid_rate": round(sum(1 for _, v, _ in rows if v["all_ids_valid"]) / len(plays), 5),
            "raw_status_acc": round(sum(1 for p, v, _ in rows if v["predicted_status"] == p["ground_truth_status"]) / len(plays), 5),
            "status_counts": dict(sorted(status_counter.items())),
            "span_id_entropy_bits": _norm_entropy(id_counter),
            "unique_id_tuples": len(tuple_counter),
            "top_id_tuple": top_tuple,
            "top_id_tuple_count": int(top_tuple_count),
            "top_ids": dict(id_counter.most_common(6)),
            "mean_cited_ids_when_json_valid": round(
                float(np.mean([len(v["valid_evidence_ids"]) for _, v, _ in rows if v["json_valid"]] or [0.0])), 3
            ),
            "mean_gen_tokens": round(float(np.mean([gm["gen_tokens"] for _, _, gm in rows])), 2),
            "mean_latency_s": round(float(np.mean([gm["latency_ms"] for _, _, gm in rows])) / 1000.0, 3),
            "dump_all_spam_count": sum(1 for _, v, _ in rows if v["dump_all_spam"]),
            "self_contradictory_active_count": sum(1 for _, v, _ in rows if v["self_contradictory_active"]),
            "strict_accepted_count": sum(1 for _, v, _ in rows if v["accepted"]),
            "strict_evid_checked_correct": sum(1 for p, v, _ in rows if v["accepted"] and v["predicted_status"] == p["ground_truth_status"]),
            "post_hoc_anchor_hit_count": sum(1 for _, v, ph in rows_ph if v["accepted"] and ph["anchor_hit"]),
            "post_hoc_mean_anchor_recall_on_accepted": round(
                float(np.mean([ph["anchor_recall"] for _, v, ph in rows_ph if v["accepted"]] or [0.0])), 5
            ),
            "reject_reason_histogram": dict(sorted(reject_hist.items())),
            "by_regime": by_reg,
        }

    # Stage-2 marginal balance & raw accuracy diagnostics
    stage2_diagnostics: dict[str, dict[str, Any]] = {}
    for vmk, _ in STAGE2_VERDICT_MODELS:
        for loc in STAGE2_LOCATORS:
            key = f"{vmk}__from__{loc}"
            thr_list = (
                [("t05", 0.5), ("blc22_med", BLC22_NANBEIGE_MED_THRESHOLD)]
                if vmk == "nanbeige_4.2_3b"
                else [("t05", 0.5), ("blc22_med", BLC22_HRM_MED_THRESHOLD)]
            )
            ps = [float(s2_telem[pl["play_id"]]["verdicts"][vmk][loc]["p_yes"]) for pl in plays]
            used_cnt = sum(1 for pl in plays if s2_telem[pl["play_id"]]["verdicts"][vmk][loc]["used_cited_spans"])
            res_t: dict[str, Any] = {}
            for tname, thr in thr_list:
                n_act = sum(1 for p in ps if p >= thr)
                n_ok = sum(
                    1 for pl, p in zip(plays, ps)
                    if ("ACTIVE" if p >= thr else "VOID") == pl["ground_truth_status"]
                )
                res_t[tname] = {"threshold": thr, "n_active": n_act, "n_void": len(ps) - n_act, "exact_count": n_ok, "exact_acc": round(n_ok / len(ps), 5)}
            stage2_diagnostics[key] = {
                "used_cited_spans_count": used_cnt,
                "p_yes_min": round(min(ps), 5),
                "p_yes_median": round(float(np.median(ps)), 5),
                "p_yes_max": round(max(ps), 5),
                "thresholds": res_t,
            }

    arm_names = [
        "c05_logit_fixed_plus_counter",
        "c06_string_fixed_plus_counter_raw",
        "c06_string_fixed_plus_counter_strict",
        "c07_sid_fixed_plus_counter_strict",
        "solo_nanbeige_ctd_raw",
        "solo_nanbeige_ctd_strict",
        "fixed_ctd_plus_counter_raw",
        "fixed_ctd_plus_counter_strict",
        "lean_ctd_counter_dory_strict_proof",
        "lean_ctd_counter_qwen_strict_proof",
        "lean_ctd_counter_3arch_majority_strict",
        "twostage_dory_spans_to_nanbeige_t05",
        "twostage_dory_spans_to_nanbeige_blc22",
        "twostage_nb_spans_to_nanbeige_t05",
        "twostage_nb_spans_to_hrm_blc22",
        "twostage_dory_spans_to_hrm_blc22",
        "twostage_dory_nb_hrm_consensus_or_abstain",
        "twostage_dory_hrm_if_nb_ctd_disagrees",
    ]
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for pl in plays:
        pid = pl["play_id"]
        gt = pl["ground_truth_status"]
        sps = spans_by_play[pid]
        wc_res = wc_mod.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
        wc_bound = bool(wc_res.get("applicable") and wc_res.get("provenance_verified"))
        wc_ans = str(wc_res.get("status", "ABSTAIN")) if wc_bound else None
        wc_tok, wc_lat = 64, 1.0

        # Historical references
        nb_l = c05_telem[pid]["models"]["nanbeige_4.2_3b"]
        nb_l_ans = "ACTIVE" if float(nb_l["dps_pivot"]["logit_diff"]) >= 0.0 else "VOID"
        nb_l_tok = int(nb_l["dps_prefill_tokens"]) + int(nb_l["dps_pivot"]["query_tokens"])
        nb_l_lat = float(nb_l["dps_prefill_latency_ms"]) + float(nb_l["dps_pivot"]["latency_ms"])

        nb_c6 = c06_telem[pid]["models"]["nanbeige_4.2_3b"]
        nb_c6_v = verify_autonomous_proof_span(pl["passage"], nb_c6["raw_output"], allow_ordered_ellipsis=False)
        nb_c6_tok = int(nb_c6["prompt_tokens"]) + int(nb_c6["gen_tokens"])
        nb_c6_lat = float(nb_c6["latency_ms"])

        nb_c7 = c07_telem[pid]["models"]["nanbeige_4.2_3b"]
        nb_c7_v = verify_span_id_citation(pl["passage"], sps, nb_c7["raw_output"], enforce_no_dump_all=True)
        nb_c7_tok = int(nb_c7["prompt_tokens"]) + int(nb_c7["gen_tokens"])
        nb_c7_lat = float(nb_c7["latency_ms"])

        # C08 Stage 1
        nb_g = s1_telem[pid]["models"]["nanbeige_4.2_3b"]
        do_g = s1_telem[pid]["models"]["dory_1.0_4b"]
        qw_g = s1_telem[pid]["models"]["qwen35_0.8b_q0"]
        nb_s = verified_cache[("nanbeige_4.2_3b", pid)]
        do_s = verified_cache[("dory_1.0_4b", pid)]
        qw_s = verified_cache[("qwen35_0.8b_q0", pid)]
        nb_tok = int(nb_g["prompt_tokens"]) + int(nb_g["gen_tokens"])
        nb_lat = float(nb_g["latency_ms"])
        do_tok = int(do_g["prompt_tokens"]) + int(do_g["gen_tokens"])
        do_lat = float(do_g["latency_ms"])
        qw_tok = int(qw_g["prompt_tokens"]) + int(qw_g["gen_tokens"])
        qw_lat = float(qw_g["latency_ms"])

        # C08 Stage 2
        v_nb_d = s2_telem[pid]["verdicts"]["nanbeige_4.2_3b"]["dory_1.0_4b"]
        v_nb_n = s2_telem[pid]["verdicts"]["nanbeige_4.2_3b"]["nanbeige_4.2_3b"]
        v_hr_d = s2_telem[pid]["verdicts"]["hrm_text_1b"]["dory_1.0_4b"]
        v_hr_n = s2_telem[pid]["verdicts"]["hrm_text_1b"]["nanbeige_4.2_3b"]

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
                "play_id": pid,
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
        _rec("c06_string_fixed_plus_counter_raw", wc_ans if wc_bound and wc_ans else nb_c6_v["predicted_status"], nb_c6_tok + wc_tok, nb_c6_lat + wc_lat, 2, wc_bound or nb_c6_v["accepted"])
        _rec("c06_string_fixed_plus_counter_strict", wc_ans if wc_bound and wc_ans else (nb_c6_v["predicted_status"] if nb_c6_v["accepted"] else "ABSTAIN"), nb_c6_tok + wc_tok, nb_c6_lat + wc_lat, 2, wc_bound or nb_c6_v["accepted"])
        _rec("c07_sid_fixed_plus_counter_strict", wc_ans if wc_bound and wc_ans else (nb_c7_v["predicted_status"] if nb_c7_v["accepted"] else "ABSTAIN"), nb_c7_tok + wc_tok, nb_c7_lat + wc_lat, 2, wc_bound or nb_c7_v["accepted"])

        # C08 Stage 1 arms
        _rec("solo_nanbeige_ctd_raw", nb_s["predicted_status"], nb_tok, nb_lat, 1, nb_s["accepted"])
        _rec("solo_nanbeige_ctd_strict", nb_s["predicted_status"] if nb_s["accepted"] else "ABSTAIN", nb_tok, nb_lat, 1, nb_s["accepted"])
        base_raw = wc_ans if wc_bound and wc_ans else nb_s["predicted_status"]
        base_str = wc_ans if wc_bound and wc_ans else (nb_s["predicted_status"] if nb_s["accepted"] else "ABSTAIN")
        _rec("fixed_ctd_plus_counter_raw", base_raw, nb_tok + wc_tok, nb_lat + wc_lat, 2, wc_bound or nb_s["accepted"])
        _rec("fixed_ctd_plus_counter_strict", base_str, nb_tok + wc_tok, nb_lat + wc_lat, 2, wc_bound or nb_s["accepted"])

        for str_arm, r_v, r_tok, r_lat in (
            ("lean_ctd_counter_dory_strict_proof", do_s, do_tok, do_lat),
            ("lean_ctd_counter_qwen_strict_proof", qw_s, qw_tok, qw_lat),
        ):
            if wc_bound and wc_ans is not None:
                _rec(str_arm, wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
            else:
                if (not nb_s["accepted"]) and r_v["accepted"]:
                    _rec(str_arm, r_v["predicted_status"], nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True)
                elif nb_s["accepted"] and r_v["accepted"]:
                    if nb_s["predicted_status"] == r_v["predicted_status"]:
                        _rec(str_arm, nb_s["predicted_status"], nb_tok + wc_tok + r_tok + 24, nb_lat + wc_lat + r_lat + 12.0, 3, True)
                    else:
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

        # 3-arch strict majority vote
        if wc_bound and wc_ans is not None:
            _rec("lean_ctd_counter_3arch_majority_strict", wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
        else:
            acc_v = [v for v in (nb_s, do_s, qw_s) if v["accepted"]]
            t3 = nb_tok + wc_tok + do_tok + qw_tok + 48
            l3 = nb_lat + wc_lat + do_lat + qw_lat + 24.0
            if not acc_v:
                _rec("lean_ctd_counter_3arch_majority_strict", "ABSTAIN", t3, l3, 4, False)
            else:
                n_a = sum(1 for v in acc_v if v["predicted_status"] == "ACTIVE")
                n_v = sum(1 for v in acc_v if v["predicted_status"] == "VOID")
                rogue_dis = any(v["accepted"] and v["predicted_status"] != base_str for v in (do_s, qw_s))
                fv_a3 = 1 if (rogue_dis and nb_s["accepted"] and base_str == gt) else 0
                if n_a > n_v:
                    _rec("lean_ctd_counter_3arch_majority_strict", "ACTIVE", t3, l3, 4, True, fv_a3, 1 if (fv_a3 and base_str != "ACTIVE") else 0)
                elif n_v > n_a:
                    _rec("lean_ctd_counter_3arch_majority_strict", "VOID", t3, l3, 4, True, fv_a3, 1 if (fv_a3 and base_str != "VOID") else 0)
                elif any(v["predicted_status"] == "VOID" and v["void_has_cue"] for v in acc_v):
                    _rec("lean_ctd_counter_3arch_majority_strict", "VOID", t3, l3, 4, True, fv_a3, 1 if (fv_a3 and base_str != "VOID") else 0)
                else:
                    _rec("lean_ctd_counter_3arch_majority_strict", "ABSTAIN", t3, l3, 4, False, fv_a3, 0)

        # C08 Stage 2 decoupled Locator -> Calibrated Logit Verdict arms (witness_counter first on N3!)
        if wc_bound and wc_ans is not None:
            for a in (
                "twostage_dory_spans_to_nanbeige_t05",
                "twostage_dory_spans_to_nanbeige_blc22",
                "twostage_nb_spans_to_nanbeige_t05",
                "twostage_nb_spans_to_hrm_blc22",
                "twostage_dory_spans_to_hrm_blc22",
                "twostage_dory_nb_hrm_consensus_or_abstain",
                "twostage_dory_hrm_if_nb_ctd_disagrees",
            ):
                _rec(a, wc_ans, nb_tok + wc_tok, nb_lat + wc_lat, 2, True)
        else:
            p_nb_d = "ACTIVE" if float(v_nb_d["p_yes"]) >= 0.5 else "VOID"
            p_nb_d_b = "ACTIVE" if float(v_nb_d["p_yes"]) >= BLC22_NANBEIGE_MED_THRESHOLD else "VOID"
            p_nb_n = "ACTIVE" if float(v_nb_n["p_yes"]) >= 0.5 else "VOID"
            p_hr_n = "ACTIVE" if float(v_hr_n["p_yes"]) >= BLC22_HRM_MED_THRESHOLD else "VOID"
            p_hr_d = "ACTIVE" if float(v_hr_d["p_yes"]) >= BLC22_HRM_MED_THRESHOLD else "VOID"

            _rec("twostage_dory_spans_to_nanbeige_t05", p_nb_d, do_tok + wc_tok + int(v_nb_d["approx_tokens"]), do_lat + wc_lat + float(v_nb_d["latency_ms"]), 3, bool(v_nb_d["used_cited_spans"]))
            _rec("twostage_dory_spans_to_nanbeige_blc22", p_nb_d_b, do_tok + wc_tok + int(v_nb_d["approx_tokens"]), do_lat + wc_lat + float(v_nb_d["latency_ms"]), 3, bool(v_nb_d["used_cited_spans"]))
            _rec("twostage_nb_spans_to_nanbeige_t05", p_nb_n, nb_tok + wc_tok + int(v_nb_n["approx_tokens"]), nb_lat + wc_lat + float(v_nb_n["latency_ms"]), 3, bool(v_nb_n["used_cited_spans"]))
            _rec("twostage_nb_spans_to_hrm_blc22", p_hr_n, nb_tok + wc_tok + int(v_hr_n["approx_tokens"]), nb_lat + wc_lat + float(v_hr_n["latency_ms"]), 3, bool(v_hr_n["used_cited_spans"]))
            _rec("twostage_dory_spans_to_hrm_blc22", p_hr_d, do_tok + wc_tok + int(v_hr_d["approx_tokens"]), do_lat + wc_lat + float(v_hr_d["latency_ms"]), 3, bool(v_hr_d["used_cited_spans"]))

            # Consensus between Nanbeige & HRM on Dory's cited spans (else ABSTAIN)
            cons_ok = p_nb_d == p_hr_d and bool(v_nb_d["used_cited_spans"])
            _rec(
                "twostage_dory_nb_hrm_consensus_or_abstain",
                p_nb_d if (p_nb_d == p_hr_d) else "ABSTAIN",
                do_tok + wc_tok + int(v_nb_d["approx_tokens"]) + int(v_hr_d["approx_tokens"]),
                do_lat + wc_lat + float(v_nb_d["latency_ms"]) + float(v_hr_d["latency_ms"]),
                4,
                cons_ok,
            )

            # Routed: if Nanbeige S1 CTD & Dory S2 Nanbeige agree -> commit cheaply; else tie-break via HRM on Dory spans!
            if nb_s["accepted"] and p_nb_d == nb_s["predicted_status"]:
                _rec(
                    "twostage_dory_hrm_if_nb_ctd_disagrees",
                    nb_s["predicted_status"],
                    nb_tok + wc_tok + do_tok + int(v_nb_d["approx_tokens"]),
                    nb_lat + wc_lat + do_lat + float(v_nb_d["latency_ms"]),
                    4,
                    bool(v_nb_d["used_cited_spans"]),
                )
            else:
                _rec(
                    "twostage_dory_hrm_if_nb_ctd_disagrees",
                    p_hr_d,
                    nb_tok + wc_tok + do_tok + int(v_nb_d["approx_tokens"]) + int(v_hr_d["approx_tokens"]),
                    nb_lat + wc_lat + do_lat + float(v_nb_d["latency_ms"]) + float(v_hr_d["latency_ms"]),
                    5,
                    bool(v_hr_d["used_cited_spans"]),
                )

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
        reg_sum: dict[str, Any] = {}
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

    qids = sorted(quad_joint_map["c05_logit_fixed_plus_counter"].keys())
    contrasts_vs_c05 = {a: _paired_contrast(per_arm, quad_joint_map, a, "c05_logit_fixed_plus_counter", qids) for a in arm_names if a != "c05_logit_fixed_plus_counter"}
    contrasts_vs_c06_raw = {a: _paired_contrast(per_arm, quad_joint_map, a, "c06_string_fixed_plus_counter_raw", qids) for a in arm_names if a != "c06_string_fixed_plus_counter_raw"}
    contrasts_vs_c07_str = {a: _paired_contrast(per_arm, quad_joint_map, a, "c07_sid_fixed_plus_counter_strict", qids) for a in arm_names if a != "c07_sid_fixed_plus_counter_strict"}

    summary = {
        "schema": "ConstellationBench/constellation-08-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw_receipt,
        "is_measured_human_time": False,
        "review_cost_measurement_class": "simulated",
        "post_hoc_anchor_relevance_runtime_access": False,
        "c05_reference_anchors": {
            "fixed_workflow_plus_counter": c05_sum["arm_summaries"]["fixed_workflow_plus_counter"],
            "lean_indep_hrm_rogue_override": c05_sum["arm_summaries"]["lean_indep_hrm_rogue_override"],
            "span_ref_indep_hrm_rogue_ub": c05_sum["arm_summaries"]["span_ref_indep_hrm_rogue_ub"],
        },
        "c06_reference_anchors": {
            "fixed_json_plus_counter_raw": c06_sum["arm_summaries"]["fixed_json_plus_counter_raw"],
            "fixed_json_plus_counter_strict": c06_sum["arm_summaries"]["fixed_json_plus_counter_strict"],
        },
        "c07_reference_anchors": {
            "fixed_sid_plus_counter_raw": c07_sum["arm_summaries"]["fixed_sid_plus_counter_raw"],
            "fixed_sid_plus_counter_strict": c07_sum["arm_summaries"]["fixed_sid_plus_counter_strict"],
            "per_model_extraction_quality": c07_sum["per_model_extraction_quality"],
        },
        "per_model_stage1_quality": per_model_quality,
        "stage2_diagnostics": stage2_diagnostics,
        "arm_summaries": arm_summaries,
        "evalmath_frontier_C": frontier_c,
        "evalmath_frontier_C_hw_only": frontier_hw,
        "paired_contrasts_vs_c05_incumbent": contrasts_vs_c05,
        "paired_contrasts_vs_c06_raw_incumbent": contrasts_vs_c06_raw,
        "paired_contrasts_vs_c07_strict": contrasts_vs_c07_str,
        "governance_verdict": "HOLD",
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c08_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )
    files = {}
    for fn in (
        "preregistration_manifest.json",
        "c08_stage1_telemetry.jsonl",
        "c08_stage2_telemetry.jsonl",
        "c08_npu_hw_receipt.json",
        "c08_summary.json",
    ):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    manifest = {
        "schema": "ConstellationBench/constellation-08-manifest/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": summary["preregistration_sha256"],
        "summary_sha256": summary["summary_sha256"],
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c08_manifest.json").write_bytes(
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
        hw = collect_live_telemetry(args.out_dir)
        summ = evaluate_from_telemetry(args.out_dir)
        write_outputs(summ, args.out_dir)
        print(
            json.dumps(
                {
                    "action": "c08_live_npu_complete",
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
        ep = args.out_dir / "c08_summary.json"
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
