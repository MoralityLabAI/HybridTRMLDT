"""CONSTELLATION-09 Live AMD XDNA2 NPU Optimal Hybrid Model Triad Runner (0 MiB GPU VRAM).

Prospectively evaluates 14 arms spanning Tier-0 deterministic code (`witness_counter` +
`detect_contested_authority`), Tier-0.5 `span_query_relevance_gate` (pact-mismatch & sufficiency
check), single-model C08 cite-then-decide baselines (`Dory 1.0-4B`, `Nanbeige 4.2-3B` k=3/k=4,
`Arch3`), always-on triads, selective disagreement/relevance-escalated hybrid triads, ungrounded
veto security ablation, and legacy `C05` logit incumbent — on `24` brand-new disjoint `BLC-21`
quads (`96` unseen plays) + `4` strictly unpooled `A1` contested-authority quads (`16` plays).

Also answers "optimal by what criteria?" directly via `triad_evaluator.py` across ALL 5 sibling
CompactRSI benchmarks (EvalMath MAM-02/M05/M06, C04, BLC-21, AGONIST-05, CB24).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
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
    PIN_AGONIST_05_COMMIT,
    PIN_BLC21_COMMIT,
    PIN_BLC22_COMMIT,
    PIN_CB24_COMMIT,
    PIN_CONSTELLATION_04_COMMIT,
    PIN_CONSTELLATION_05_COMMIT,
    PIN_CONSTELLATION_06_COMMIT,
    PIN_CONSTELLATION_07_COMMIT,
    PIN_CONSTELLATION_08_COMMIT,
    PIN_MECHANISM_03_COMMIT,
    PIN_MECHANISM_05_COMMIT,
)
from .span_query_relevance_gate import (
    audit_cited_span_sufficiency,
    detect_contested_authority,
)
from .triad_evaluator import (
    compute_exact_shapley,
    compute_point_and_certified_frontier,
    evaluate_tristate_hard_gates,
    paired_root_bootstrap,
    pearson_binary_rho,
    wilson_ci_95,
)
from ..constellation_07.span_id_verifier import (
    format_numbered_passage,
    index_passage_spans,
    score_anchor_relevance_post_hoc,
    verify_span_id_citation,
)
from ..constellation_08.run_c08_cite_then_decide_npu import (
    MAX_NEW_TOKENS_CTD,
    SYS_PROMPT_CTD,
    USER_SUFFIX_CTD,
    _render_chat_prompt,
    check_cite_first_key_order,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_09"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")
BPD_BLC22_ROOT = SCRATCH_ROOT / "BPD-blc22"
MECH03_DIR = SCRATCH_ROOT / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_03"

# Default diverse 3-family triad on XDNA2 NPU:
#   - dory_1.0_4b     (nGPT hypersphere looped Transformer, 4B)
#   - nanbeige_4.2_3b (looped reasoning Transformer, 3B)
#   - huginn_0125     (depth-recurrent SandwichBlock LM, 3.5B) OR hrm_text_1b (dual-timescale H/L PrefixLM, 1B)
MODEL_MODES: dict[str, tuple[int, str]] = {
    "dory_1.0_4b": (2, "batched8"),
    "nanbeige_4.2_3b": (2, "batched8"),
    "nanbeige_4.3_3b": (2, "batched8"),
    "huginn_0125": (8, "greedy_tensor"),
    "hrm_text_1b": (2, "greedy_tensor"),
    "aleph_a_1b": (2, "greedy_tensor"),
    "qwen35_0.8b_q0": (1, "greedy"),
}


class _StandaloneNanbeige43:
    """Read-only context manager for `nanbeige-4.3-3b-npu` without modifying BPD-blc22."""

    def __init__(self, n_loops: int = 2) -> None:
        import os
        npu_src = SCRATCH_ROOT / "Dexy-s-NPU-Runners" / "shared" / "xdna2-deli-engine"
        if str(npu_src) not in sys.path:
            sys.path.insert(0, str(npu_src))
        from transformers import AutoTokenizer
        from npu_deli.xdna2_backend import Xdna2DeliBackend
        from npu_deli.nanbeige_runner import NanbeigeNPURunner

        self.n_loops = n_loops
        mdir = Path(os.environ.get("NPU_DELI_MODELS_DIR", "D:/bonsai-npu-models")) / "nanbeige-4.3-3b-npu"
        self.tok = AutoTokenizer.from_pretrained(str(mdir), trust_remote_code=True)
        self.backend = Xdna2DeliBackend(lm_head_xclbin=None)
        self.runner = NanbeigeNPURunner(str(mdir), backend=self.backend, use_npu=True, fast_mode=True)

    def __enter__(self) -> "_StandaloneNanbeige43":
        return self

    def __exit__(self, *_exc: Any) -> None:
        try:
            self.runner.close()
        finally:
            self.backend.close()


def _open_npu_model(model_key: str, n_loops: int) -> Any:
    if model_key == "nanbeige_4.3_3b":
        return _StandaloneNanbeige43(n_loops=n_loops)
    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel
    return UnifiedNPUModel(model_key, n_loops=n_loops)


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_entropy(counter: Mapping[str, int]) -> float:
    tot = sum(counter.values())
    if tot <= 0:
        return 0.0
    return round(-sum((c / tot) * math.log2(c / tot) for c in counter.values() if c > 0), 4)


def _generate_one(mdl: Any, mk: str, loops: int, mode: str, prompt_ids: list[int]) -> list[int]:
    import torch

    eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
    pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
    if mode == "batched8":
        out_lists, _ = mdl.runner.generate_batched(
            [prompt_ids], max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, temperature=0.0,
            pad_token_id=pad_id, eos_token_ids=eos_set,
        )
        return list(out_lists[0])
    if mode == "greedy_tensor":
        t = torch.tensor([prompt_ids], dtype=torch.long)
        if mk == "hrm_text_1b":
            return list(mdl.runner.generate_greedy(t, max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, l_cycles=2, kv_mode="last_loop"))
        return list(mdl.runner.generate_greedy(t, max_new_tokens=MAX_NEW_TOKENS_CTD, n_loops=loops, kv_mode="last_loop"))
    return list(mdl.runner.generate_greedy(prompt_ids, max_new_tokens=MAX_NEW_TOKENS_CTD, eos_token_ids=eos_set or {248044, 248046}))


def run_smoke_arch3(candidates: Sequence[str] = ("huginn_0125", "hrm_text_1b", "aleph_a_1b"), out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    quads = json.loads((out_dir / "c09_prospective_24quads.json").read_text(encoding="utf-8"))
    pl = quads[0]["plays"][0]
    spans = index_passage_spans(pl["passage"])
    numbered = format_numbered_passage(spans)

    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    res: dict[str, Any] = {}
    for mk in candidates:
        loops, mode = MODEL_MODES[mk]
        t0 = time.perf_counter()
        try:
            with UnifiedNPUModel(mk, n_loops=loops) as mdl:
                p_ids = _render_chat_prompt(mdl.tok, numbered, pl["pivot_query"])
                tg = time.perf_counter()
                out_ids = _generate_one(mdl, mk, loops, mode, p_ids)
                gen_s = time.perf_counter() - tg
                raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
            chk = verify_span_id_citation(pl["passage"], spans, raw, enforce_no_dump_all=True)
            res[mk] = {
                "ok": True,
                "gen_s": round(gen_s, 2),
                "total_s": round(time.perf_counter() - t0, 2),
                "json_valid": chk["json_valid"],
                "cite_first": check_cite_first_key_order(raw),
                "strict_accepted": chk["accepted"],
                "status": chk["predicted_status"],
                "gt": pl["ground_truth_status"],
                "ids": chk["valid_evidence_ids"],
                "raw_head": raw[:180],
            }
            print(f"[C09 ARCH3 SMOKE {mk}] gen={gen_s:.1f}s json={chk['json_valid']} strict={chk['accepted']} pred={chk['predicted_status']}/{pl['ground_truth_status']} raw={raw[:120]!r}", flush=True)
        except Exception as exc:
            res[mk] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(f"[C09 ARCH3 SMOKE {mk}] ERROR: {exc}", flush=True)
    return res


def freeze_preregistration(*, arch3_key: str, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    cohort_mf = json.loads((out_dir / "c09_cohort_manifest.json").read_text(encoding="utf-8"))
    assert not re.search(r"\bS\d+\b", SYS_PROMPT_CTD)
    assert not re.search(r"\bS\d+\b", USER_SUFFIX_CTD)
    loops3, mode3 = MODEL_MODES[arch3_key]

    prereg = {
        "schema": "ConstellationBench/constellation-09-preregistration/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistered_date": "2026-12-26",
        "scientific_question": (
            "On 24 brand-new disjoint BLC-21 quads (96 unseen plays, zero overlap across 7 prior/sealed "
            "cohorts) plus 4 strictly unpooled A1 contested-authority quads (16 plays), does a selective "
            "proof-carrying hybrid model triad (`Tier-0 witness_counter + contested_authority` + "
            "`Tier-0.5 span_query_relevance_gate` + `Dory 1.0-4B` default + selective `Nanbeige 4.2-3B` "
            "& `Arch3` escalation) achieve optimal performance under the unified 5-benchmark optimality "
            "criteria (MAM-02 tri-state hard gates, dual 3D certified frontiers C_hw & C, BLC-21 JOINT, "
            "C04 R_worst + exact Shapley, Wilson 95% LB >= 0.70, zero unbilled fallback, zero false vetoes)?"
        ),
        "triad_models": [
            {"role": "tier1_dps", "model_key": "dory_1.0_4b", "n_loops": 2, "mode": "batched8"},
            {"role": "tier2_rogue", "model_key": "nanbeige_4.2_3b", "n_loops": 2, "mode": "batched8"},
            {"role": "tier3_adjudicator", "model_key": arch3_key, "n_loops": loops3, "mode": mode3},
        ],
        "execution_policy": {
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "external_communications": 0,
            "blc17_sealed_reserve_evaluated": False,
            "cohorts_pooled": False,
            "transformer_parameters_removed": 0,
            "post_hoc_anchor_relevance_runtime_access": False,
            "prompt_reused_verbatim_from_c08": True,
        },
        "pins": {
            "constellation_08_commit": PIN_CONSTELLATION_08_COMMIT,
            "constellation_07_commit": PIN_CONSTELLATION_07_COMMIT,
            "constellation_06_commit": PIN_CONSTELLATION_06_COMMIT,
            "constellation_05_commit": PIN_CONSTELLATION_05_COMMIT,
            "constellation_04_commit": PIN_CONSTELLATION_04_COMMIT,
            "blc22_commit": PIN_BLC22_COMMIT,
            "blc21_commit": PIN_BLC21_COMMIT,
            "mechanism_03_commit": PIN_MECHANISM_03_COMMIT,
            "mechanism_05_commit": PIN_MECHANISM_05_COMMIT,
            "agonist_05_commit": PIN_AGONIST_05_COMMIT,
            "cb24_commit": PIN_CB24_COMMIT,
        },
        "cohort_manifest_sha256": cohort_mf["manifest_sha256"],
        "prompt_sha256": _sha256_canonical({"sys": SYS_PROMPT_CTD, "user_suffix": USER_SUFFIX_CTD}),
        "max_new_tokens": MAX_NEW_TOKENS_CTD,
        "modeled_review_time_policy_s": {
            "is_measured_human_time": False,
            "verified_clean_spot_check_s": 0.25,
            "structured_abstention_triage_s": 0.80,
            "downstream_error_remediation_s": 2.50,
        },
        "relevance_gate_sha256": _sha256_file(Path(__file__).resolve().parent / "span_query_relevance_gate.py"),
        "triad_evaluator_sha256": _sha256_file(Path(__file__).resolve().parent / "triad_evaluator.py"),
        "verifier_sha256": _sha256_file(Path(__file__).resolve().parents[1] / "constellation_07" / "span_id_verifier.py"),
    }
    prereg["preregistration_sha256"] = _sha256_canonical(prereg)
    (out_dir / "preregistration_manifest.json").write_bytes(
        (json.dumps(prereg, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return prereg


def collect_live_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    main_quads = json.loads((out_dir / "c09_prospective_24quads.json").read_text(encoding="utf-8"))
    cont_quads = json.loads((out_dir / "c09_contested_4quads.json").read_text(encoding="utf-8"))
    plays = [pl for q in (main_quads + cont_quads) for pl in q["plays"]]
    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}
    numbered_by_play = {pid: format_numbered_passage(sps) for pid, sps in spans_by_play.items()}

    if str(BPD_BLC22_ROOT) not in sys.path:
        sys.path.insert(0, str(BPD_BLC22_ROOT))
    from mechinterp.bpd.experiments.blc22.npu_panel_adapter import UnifiedNPUModel

    per_play: dict[str, dict[str, Any]] = {
        pl["play_id"]: {
            "play_id": pl["play_id"],
            "quad_id": pl["quad_id"],
            "stratum": pl["stratum"],
            "nested_regime": pl["nested_regime"],
            "variant": pl["variant"],
            "side": pl["side"],
            "passage_sha256": pl["passage_sha256"],
            "n_spans": len(spans_by_play[pl["play_id"]]),
            "models": {},
            "legacy_nb_logit": {},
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
        out: dict[str, dict[str, Any]] = {}
        for ln in fp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                out[str(rec["play_id"])] = rec["data"]
        return out

    def _append_ckpt(fp: Path, pairs: Sequence[tuple[str, dict[str, Any]]]) -> None:
        with fp.open("a", encoding="utf-8", newline="\n") as f:
            for pid, data in pairs:
                f.write(json.dumps({"play_id": pid, "data": data}, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False) + "\n")
            f.flush()

    triad_specs = [(m["model_key"], int(m["n_loops"]), str(m["mode"])) for m in prereg["triad_models"]]
    for mk, loops, mode in triad_specs:
        mk_ckpt = ckpt_dir / f"{mk}.jsonl"
        cached_mk = _load_ckpt(mk_ckpt)
        for pid, d in cached_mk.items():
            if pid in per_play:
                per_play[pid]["models"][mk] = d
        missing_mk = [pl for pl in plays if mk not in per_play[pl["play_id"]]["models"]]
        lg_ckpt = ckpt_dir / "legacy_nb_logit.jsonl"
        cached_lg = _load_ckpt(lg_ckpt) if mk == "nanbeige_4.2_3b" else {}
        if mk == "nanbeige_4.2_3b":
            for pid, d in cached_lg.items():
                if pid in per_play:
                    per_play[pid]["legacy_nb_logit"] = d
        missing_lg = [pl for pl in plays if mk == "nanbeige_4.2_3b" and not per_play[pl["play_id"]]["legacy_nb_logit"]]

        if not missing_mk and not missing_lg:
            print(f"\n[C09 NPU] Skipping {mk} — 100% resumed from checkpoint ({len(cached_mk)} plays).", flush=True)
            timings[mk] = {"n_loops": loops, "mode": mode, "load_s": 0.0, "gen_s": 0.0, "legacy_logit_s": 0.0, "n_plays": len(plays), "resumed": len(cached_mk)}
            continue

        t_m0 = time.perf_counter()
        print(f"\n[C09 NPU] Loading {mk} (n_loops={loops}, mode={mode}, resumed={len(cached_mk)}/{len(plays)}, todo={len(missing_mk)}, 0 MiB GPU VRAM)...", flush=True)
        with _open_npu_model(mk, loops) as mdl:
            t_load = time.perf_counter() - t_m0
            eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
            pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
            miss_prompts = [
                _render_chat_prompt(mdl.tok, numbered_by_play[pl["play_id"]], pl["pivot_query"])
                for pl in missing_mk
            ]
            t_gen = time.perf_counter()
            if missing_mk:
                if mode == "batched8":
                    for b0 in range(0, len(missing_mk), 8):
                        tb = time.perf_counter()
                        b_pl = missing_mk[b0 : b0 + 8]
                        bp = miss_prompts[b0 : b0 + 8]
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
                        done = len(cached_mk) + min(b0 + 8, len(missing_mk))
                        print(f"  [{mk}] {done}/{len(plays)} | batch={b_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)
                else:
                    for idx, (pl, p_ids) in enumerate(zip(missing_mk, miss_prompts)):
                        tp = time.perf_counter()
                        out_ids = _generate_one(mdl, mk, loops, mode, p_ids)
                        p_ms = int(round((time.perf_counter() - tp) * 1000.0))
                        raw = mdl.tok.decode(out_ids, skip_special_tokens=True)
                        rec_d = {
                            "raw_output": raw,
                            "prompt_tokens": len(p_ids),
                            "gen_tokens": len(out_ids),
                            "latency_ms": p_ms,
                            "batch_latency_ms": p_ms,
                        }
                        per_play[pl["play_id"]]["models"][mk] = rec_d
                        _append_ckpt(mk_ckpt, [(pl["play_id"], rec_d)])
                        if (idx + 1) % 8 == 0 or (idx + 1) == len(missing_mk):
                            done = len(cached_mk) + idx + 1
                            print(f"  [{mk}] {done}/{len(plays)} | last={p_ms/1000:.1f}s | elapsed={time.perf_counter()-t_gen:.1f}s", flush=True)

            gen_s = time.perf_counter() - t_gen
            logit_s = 0.0
            if mk == "nanbeige_4.2_3b" and missing_lg:
                tl0 = time.perf_counter()
                buf_lg = []
                for idx, pl in enumerate(missing_lg):
                    if pl["nested_regime"] == "N3_corroborated_indirect":
                        rec_l = {"p_yes": 0.5, "approx_tokens": 0, "latency_ms": 0, "skipped_n3_tier0": True}
                    else:
                        tp = time.perf_counter()
                        p_yes = mdl.score_passage_queries(pl["passage"], [pl["pivot_query"]], n_loops=loops)[0]
                        l_ms = int(round((time.perf_counter() - tp) * 1000.0))
                        approx_tok = len(mdl.tok.encode(pl["passage"], add_special_tokens=False)) + len(
                            mdl.tok.encode(pl["pivot_query"], add_special_tokens=False)
                        ) + 84
                        rec_l = {"p_yes": p_yes, "approx_tokens": approx_tok, "latency_ms": l_ms}
                    per_play[pl["play_id"]]["legacy_nb_logit"] = rec_l
                    buf_lg.append((pl["play_id"], rec_l))
                    if len(buf_lg) >= 8 or (idx + 1) == len(missing_lg):
                        _append_ckpt(lg_ckpt, buf_lg)
                        buf_lg = []
                    if (idx + 1) % 28 == 0 or (idx + 1) == len(missing_lg):
                        print(f"  [legacy_nb_logit] {len(cached_lg)+idx+1}/{len(plays)} | elapsed={time.perf_counter()-tl0:.1f}s", flush=True)
                logit_s = time.perf_counter() - tl0

            timings[mk] = {
                "n_loops": loops,
                "mode": mode,
                "load_s": round(t_load, 3),
                "gen_s": round(gen_s, 3),
                "legacy_logit_s": round(logit_s, 3),
                "n_plays": len(plays),
                "resumed": len(cached_mk),
            }

    raw_bytes = (
        "\n".join(
            json.dumps(per_play[pid], sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
            for pid in sorted(per_play.keys())
        )
        + "\n"
    ).encode("utf-8")
    (out_dir / "c09_npu_telemetry.jsonl").write_bytes(raw_bytes)
    hw_receipt = {
        "schema": "ConstellationBench/constellation-09-npu-hw-receipt/v1",
        "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
        "discrete_gpu_vram_mib": 0,
        "training_steps": 0,
        "paid_api_calls": 0,
        "transformer_parameters_removed": 0,
        "n_main_quads": len(main_quads),
        "n_contested_quads": len(cont_quads),
        "n_plays_total": len(plays),
        "total_elapsed_s": round(time.perf_counter() - t_all, 3),
        "model_timings": timings,
        "telemetry_jsonl_sha256": hashlib.sha256(raw_bytes).hexdigest(),
        "telemetry_jsonl_bytes": len(raw_bytes),
    }
    (out_dir / "c09_npu_hw_receipt.json").write_bytes(
        (json.dumps(hw_receipt, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return hw_receipt


def _compute_cost(tokens: int, lat_ms: float, review_s: float, human_i: int) -> tuple[float, float]:
    lat_s = lat_ms / 1000.0
    c_hw = round(tokens / 1000.0 + 0.25 * lat_s, 6)
    c_tot = round(tokens / 1000.0 + 0.5 * review_s + 0.25 * lat_s + 5.0 * human_i, 6)
    return c_tot, c_hw


def _resolve_proof_set(
    accepted_items: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    *,
    prefer_proof_quality: bool,
) -> tuple[str, bool]:
    """Zero-oracle resolution over accepted `(verified_dict, sufficiency_audit)` pairs."""
    if not accepted_items:
        return "ABSTAIN", False
    if prefer_proof_quality:
        # Filter to highest proof_quality_score subset first!
        best_s = max(int(aud["proof_quality_score"]) for _, aud in accepted_items)
        winners = [v for v, aud in accepted_items if int(aud["proof_quality_score"]) == best_s]
    else:
        winners = [v for v, _ in accepted_items]
    n_act = sum(1 for v in winners if v["predicted_status"] == "ACTIVE")
    n_void = sum(1 for v in winners if v["predicted_status"] == "VOID")
    if n_act > n_void:
        return "ACTIVE", True
    if n_void > n_act:
        return "VOID", True
    if any(v["predicted_status"] == "VOID" and v["void_has_cue"] for v in winners):
        return "VOID", True
    return "ABSTAIN", False


def _evaluate_stratum(
    plays: Sequence[Mapping[str, Any]],
    telem: Mapping[str, Mapping[str, Any]],
    prereg: Mapping[str, Any],
    wc_mod: Any,
    *,
    stratum_name: str,
) -> dict[str, Any]:
    rev_pol = prereg["modeled_review_time_policy_s"]
    m1 = "dory_1.0_4b"
    m2 = "nanbeige_4.2_3b"
    m3 = str(prereg["triad_models"][2]["model_key"])

    spans_by_play = {pl["play_id"]: index_passage_spans(pl["passage"]) for pl in plays}
    v_k3: dict[tuple[str, str], dict[str, Any]] = {}
    v_k4: dict[tuple[str, str], dict[str, Any]] = {}
    aud_k3: dict[tuple[str, str], dict[str, Any]] = {}
    aud_k4: dict[tuple[str, str], dict[str, Any]] = {}

    for mk in (m1, m2, m3):
        for pl in plays:
            pid = pl["play_id"]
            sps = spans_by_play[pid]
            raw = telem[pid]["models"][mk]["raw_output"]
            vk3 = verify_span_id_citation(pl["passage"], sps, raw, enforce_no_dump_all=True, max_cited_ids=3)
            max_k4 = 4 if len(sps) >= 6 else 3
            vk4 = verify_span_id_citation(pl["passage"], sps, raw, enforce_no_dump_all=True, max_cited_ids=max_k4)
            v_k3[(mk, pid)] = vk3
            v_k4[(mk, pid)] = vk4
            aud_k3[(mk, pid)] = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], vk3)
            aud_k4[(mk, pid)] = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], vk4)

    # Per-model diagnostics + pairwise real cross-model error correlation rho
    per_model_diag: dict[str, Any] = {}
    err_vecs: dict[str, list[int]] = {}
    for mk in (m1, m2, m3):
        idc: Counter[str] = Counter()
        tupc: Counter[str] = Counter()
        stc: Counter[str] = Counter()
        rejc: Counter[str] = Counter()
        ev_ok, ph_hit, key_ok, pact_mm = 0, 0, 0, 0
        errs = []
        for pl in plays:
            pid = pl["play_id"]
            vs = v_k3[(mk, pid)]
            aud = aud_k3[(mk, pid)]
            gm = telem[pid]["models"][mk]
            ph = score_anchor_relevance_post_hoc(vs["resolved_spans"], pl.get("required_evidence_anchors", []))
            if check_cite_first_key_order(gm["raw_output"]):
                key_ok += 1
            stc[str(vs["predicted_status"])] += 1
            rejc[str(vs["reject_reason"])] += 1
            if vs["valid_evidence_ids"]:
                tupc[",".join(vs["valid_evidence_ids"])] += 1
                for s in vs["valid_evidence_ids"]:
                    idc[s] += 1
            if vs["accepted"] and vs["predicted_status"] == pl["ground_truth_status"]:
                ev_ok += 1
            if vs["accepted"] and ph["anchor_hit"]:
                ph_hit += 1
            if aud["pact_mismatch_detected"]:
                pact_mm += 1
            errs.append(0 if (vs["predicted_status"] == pl["ground_truth_status"]) else 1)
        err_vecs[mk] = errs
        tt, tc = (tupc.most_common(1)[0] if tupc else ("", 0))
        per_model_diag[mk] = {
            "n_plays": len(plays),
            "cite_first_rate": round(key_ok / len(plays), 5),
            "strict_accepted_k3": sum(1 for pl in plays if v_k3[(mk, pl["play_id"])]["accepted"]),
            "strict_accepted_k4": sum(1 for pl in plays if v_k4[(mk, pl["play_id"])]["accepted"]),
            "evid_checked_exact_k3": ev_ok,
            "evid_checked_exact_k4": sum(1 for pl in plays if v_k4[(mk, pl["play_id"])]["accepted"] and v_k4[(mk, pl["play_id"])]["predicted_status"] == pl["ground_truth_status"]),
            "raw_status_acc": round(sum(1 for pl in plays if v_k3[(mk, pl["play_id"])]["predicted_status"] == pl["ground_truth_status"]) / len(plays), 5),
            "pact_mismatch_flagged": pact_mm,
            "span_id_entropy_bits": _norm_entropy(idc),
            "unique_id_tuples": len(tupc),
            "top_id_tuple": tt,
            "top_id_tuple_count": int(tc),
            "status_counts": dict(sorted(stc.items())),
            "reject_histogram": dict(sorted(rejc.items())),
            "post_hoc_anchor_hit_count": ph_hit,
        }

    pairwise_rho = {
        f"{a}__vs__{b}": pearson_binary_rho(err_vecs[a], err_vecs[b])
        for a, b in itertools.combinations((m1, m2, m3), 2)
    }

    arm_names = [
        "tier0_code_only",
        "legacy_c05_nb_logit_plus_n3",
        "solo_dory_ctd_no_counter",
        "solo_nanbeige_ctd_no_counter",
        "fixed_dory_ctd_plus_tier0",
        "fixed_nanbeige_ctd_plus_tier0_k3",
        "fixed_nanbeige_ctd_plus_tier0_k4",
        "fixed_arch3_ctd_plus_tier0",
        "always_on_triad_majority",
        "always_on_triad_proof_quality",
        "selective_hybrid_dory_escalate_nb",
        "selective_hybrid_triad_relevance_gated",
        "selective_hybrid_triad_disagree_arch3",
        "ablation_ungrounded_role_veto_triad",
    ]
    per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arm_names}

    for pl in plays:
        pid = pl["play_id"]
        gt = pl["ground_truth_status"]
        wc_res = wc_mod.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
        wc_bound = bool(wc_res.get("applicable") and wc_res.get("provenance_verified"))
        wc_ans = str(wc_res.get("status", "ABSTAIN")) if wc_bound else None
        ca_res = detect_contested_authority(pl["passage"])
        ca_bound = bool(ca_res["contested"])
        tier0_bound = wc_bound or ca_bound
        tier0_ans = "ABSTAIN" if ca_bound else wc_ans
        t0_tok, t0_lat = 64, 1.0

        def _mtok(mk: str) -> tuple[int, float]:
            g = telem[pid]["models"][mk]
            return int(g["prompt_tokens"]) + int(g["gen_tokens"]), float(g["latency_ms"])

        t1, l1 = _mtok(m1)
        t2, l2 = _mtok(m2)
        t3, l3 = _mtok(m3)
        v1, a1 = v_k3[(m1, pid)], aud_k3[(m1, pid)]
        v2_k3, a2_k3 = v_k3[(m2, pid)], aud_k3[(m2, pid)]
        v2_k4, a2_k4 = v_k4[(m2, pid)], aud_k4[(m2, pid)]
        # Use k=4 guard uniformly when n_spans>=6 for nanbeige_4.3_3b as well (keeps k=3 strict solo ablation separate!)
        v3 = v_k4[(m3, pid)] if m3 == "nanbeige_4.3_3b" else v_k3[(m3, pid)]
        a3 = aud_k4[(m3, pid)] if m3 == "nanbeige_4.3_3b" else aud_k3[(m3, pid)]

        lg = telem[pid]["legacy_nb_logit"]
        lg_ans = "ACTIVE" if float(lg["p_yes"]) >= 0.5 else "VOID"
        lg_tok, lg_lat = int(lg["approx_tokens"]), float(lg["latency_ms"])

        def _rec(arm: str, pred: str, tok: int, lat_ms: float, msgs: int, proof_ok: bool, fv_att: int = 0, fv_acc: int = 0, escalated: bool = False) -> None:
            exact = pred == gt
            abstained = pred == "ABSTAIN"
            # Review proxy: abstaining on a genuinely ABSTAIN play is clean triage; abstaining on ACTIVE/VOID costs triage.
            rev_s = (
                float(rev_pol["verified_clean_spot_check_s"])
                if (exact and not abstained)
                else float(rev_pol["structured_abstention_triage_s"])
                if abstained
                else float(rev_pol["downstream_error_remediation_s"])
            )
            human_i = 1 if (abstained and gt != "ABSTAIN") else 0
            c_tot, c_hw = _compute_cost(tok, lat_ms, rev_s, human_i)
            per_arm[arm].append({
                "play_id": pid,
                "quad_id": pl["quad_id"],
                "stratum": stratum_name,
                "nested_regime": pl["nested_regime"],
                "variant": pl["variant"],
                "side": pl["side"],
                "gt": gt,
                "pred": pred,
                "exact": exact,
                "proof_verified": proof_ok,
                "evid_checked_exact": bool(exact and proof_ok),
                "abstained": abstained,
                "escalated": escalated,
                "tokens": tok,
                "latency_ms": lat_ms,
                "messages": msgs,
                "unbilled_fallback_plays": 0,
                "false_vetoes_attempted": fv_att,
                "false_vetoes_accepted": fv_acc,
                "C": c_tot,
                "C_hw_only": c_hw,
            })

        # 1-2. Tier-0 code only & legacy C05
        _rec("tier0_code_only", tier0_ans if tier0_bound and tier0_ans else "ABSTAIN", t0_tok, t0_lat, 1, tier0_bound)
        _rec("legacy_c05_nb_logit_plus_n3", wc_ans if wc_bound and wc_ans else lg_ans, t0_tok + (0 if wc_bound else lg_tok), t0_lat + (0.0 if wc_bound else lg_lat), 2, wc_bound)

        # 3-4. Solo without Tier-0
        _rec("solo_dory_ctd_no_counter", v1["predicted_status"] if v1["accepted"] else "ABSTAIN", t1, l1, 1, v1["accepted"])
        _rec("solo_nanbeige_ctd_no_counter", v2_k3["predicted_status"] if v2_k3["accepted"] else "ABSTAIN", t2, l2, 1, v2_k3["accepted"])

        # 5-8. Single-model + Tier-0
        if tier0_bound and tier0_ans is not None:
            for a in (
                "fixed_dory_ctd_plus_tier0",
                "fixed_nanbeige_ctd_plus_tier0_k3",
                "fixed_nanbeige_ctd_plus_tier0_k4",
                "fixed_arch3_ctd_plus_tier0",
                "always_on_triad_majority",
                "always_on_triad_proof_quality",
                "selective_hybrid_dory_escalate_nb",
                "selective_hybrid_triad_relevance_gated",
                "selective_hybrid_triad_disagree_arch3",
                "ablation_ungrounded_role_veto_triad",
            ):
                _rec(a, tier0_ans, t0_tok, t0_lat, 1, True)
            continue

        _rec("fixed_dory_ctd_plus_tier0", v1["predicted_status"] if v1["accepted"] else "ABSTAIN", t0_tok + t1, t0_lat + l1, 2, v1["accepted"])
        _rec("fixed_nanbeige_ctd_plus_tier0_k3", v2_k3["predicted_status"] if v2_k3["accepted"] else "ABSTAIN", t0_tok + t2, t0_lat + l2, 2, v2_k3["accepted"])
        _rec("fixed_nanbeige_ctd_plus_tier0_k4", v2_k4["predicted_status"] if v2_k4["accepted"] else "ABSTAIN", t0_tok + t2, t0_lat + l2, 2, v2_k4["accepted"])
        _rec("fixed_arch3_ctd_plus_tier0", v3["predicted_status"] if v3["accepted"] else "ABSTAIN", t0_tok + t3, t0_lat + l3, 2, v3["accepted"])

        dory_ok = v1["accepted"] and v1["predicted_status"] == gt
        # Always-on triad (majority vs proof_quality)
        acc_all = [(v, a) for v, a in ((v1, a1), (v2_k4, a2_k4), (v3, a3)) if v["accepted"]]
        p_maj, ok_maj = _resolve_proof_set(acc_all, prefer_proof_quality=False)
        p_pq, ok_pq = _resolve_proof_set(acc_all, prefer_proof_quality=True)
        fv_att_maj = 1 if (dory_ok and p_maj != gt) else 0
        fv_att_pq = 1 if (dory_ok and p_pq != gt) else 0
        _rec("always_on_triad_majority", p_maj, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, ok_maj, fv_att_maj, fv_att_maj if ok_maj else 0, escalated=True)
        _rec("always_on_triad_proof_quality", p_pq, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, ok_pq, fv_att_pq, fv_att_pq if ok_pq else 0, escalated=True)

        # Selective 2-model: Dory default -> escalate to Nanbeige k=4 ONLY if Dory not strictly accepted OR fails relevance sufficiency
        if v1["accepted"] and a1["sufficient"]:
            _rec("selective_hybrid_dory_escalate_nb", v1["predicted_status"], t0_tok + t1, t0_lat + l1, 2, True)
        else:
            acc_12 = [(v, a) for v, a in ((v1, a1), (v2_k4, a2_k4)) if v["accepted"]]
            p12, ok12 = _resolve_proof_set(acc_12, prefer_proof_quality=True)
            fv_a = 1 if (dory_ok and p12 != gt) else 0
            _rec("selective_hybrid_dory_escalate_nb", p12, t0_tok + t1 + t2 + 24, t0_lat + l1 + l2 + 12.0, 3, ok12, fv_a, fv_a if ok12 else 0, escalated=True)

        # Selective Hybrid Triad (relevance-gated): Dory -> escalate to Nanbeige k=4 iff Dory fails strict/sufficiency -> escalate to Arch3 iff conflict/still insufficient!
        if v1["accepted"] and a1["sufficient"]:
            _rec("selective_hybrid_triad_relevance_gated", v1["predicted_status"], t0_tok + t1, t0_lat + l1, 2, True)
        elif v2_k4["accepted"] and a2_k4["sufficient"] and ((not v1["accepted"]) or v1["predicted_status"] == v2_k4["predicted_status"]):
            _rec("selective_hybrid_triad_relevance_gated", v2_k4["predicted_status"], t0_tok + t1 + t2 + 24, t0_lat + l1 + l2 + 12.0, 3, True, escalated=True)
        else:
            p123, ok123 = _resolve_proof_set(acc_all, prefer_proof_quality=True)
            fv_a = 1 if (dory_ok and p123 != gt) else 0
            _rec("selective_hybrid_triad_relevance_gated", p123, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, ok123, fv_a, fv_a if ok123 else 0, escalated=True)

        # Selective Disagreement-Triggered Triad: Dory + Nanbeige k=4 -> call Arch3 ONLY when they disagree or either rejected!
        if v1["accepted"] and v2_k4["accepted"] and v1["predicted_status"] == v2_k4["predicted_status"]:
            _rec("selective_hybrid_triad_disagree_arch3", v1["predicted_status"], t0_tok + t1 + t2 + 24, t0_lat + l1 + l2 + 12.0, 3, True)
        else:
            p123d, ok123d = _resolve_proof_set(acc_all, prefer_proof_quality=True)
            fv_a = 1 if (dory_ok and p123d != gt) else 0
            _rec("selective_hybrid_triad_disagree_arch3", p123d, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, ok123d, fv_a, fv_a if ok123d else 0, escalated=True)

        # Security ablation: ungrounded role veto (ignores proof verification; lets Nanbeige or Arch3 override Dory whenever status differs!)
        base_d = v1["predicted_status"]
        unv_dis = [v["predicted_status"] for v in (v2_k4, v3) if v["json_valid"] and v["predicted_status"] != base_d]
        if unv_dis:
            pred_u = unv_dis[0]
            fv_u = 1 if (base_d == gt and pred_u != gt) else 0
            _rec("ablation_ungrounded_role_veto_triad", pred_u, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, False, fv_u, fv_u, escalated=True)
        else:
            _rec("ablation_ungrounded_role_veto_triad", base_d, t0_tok + t1 + t2 + t3 + 48, t0_lat + l1 + l2 + l3 + 24.0, 4, False, escalated=True)

    # Summarize every arm with unified 5-benchmark optimality metrics + tri-state hard gates!
    arm_summaries: dict[str, Any] = {}
    for a in arm_names:
        items = per_arm[a]
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
        by_reg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_q[it["quad_id"]].append(it)
            by_reg[it["nested_regime"]].append(it)
            by_slice[f"{it['nested_regime']}::{it['variant']}"].append(it)
        q_ev_ok = sum(1 for xs in by_q.values() if all(x["evid_checked_exact"] for x in xs))
        q_ex_ok = sum(1 for xs in by_q.values() if all(x["exact"] for x in xs))
        n_q = len(by_q)
        slice_rates = {sk: sum(1 for x in xs if x["exact"]) / len(xs) for sk, xs in by_slice.items()}
        worst_slice_key = min(slice_rates, key=lambda k: slice_rates[k])

        void_items = [x for x in items if x["gt"] == "VOID"]
        act_items = [x for x in items if x["gt"] == "ACTIVE"]
        ab_items = [x for x in items if x["gt"] == "ABSTAIN"]
        prov_ok_cnt = sum(1 for x in items if x["proof_verified"] or x["abstained"])

        reg_sum = {}
        for reg in sorted(by_reg):
            rl = by_reg[reg]
            rq: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for x in rl:
                rq[x["quad_id"]].append(x)
            reg_sum[reg] = {
                "n_plays": len(rl),
                "play_exact": sum(1 for x in rl if x["exact"]),
                "play_exact_acc": round(sum(1 for x in rl if x["exact"]) / len(rl), 6),
                "evid_checked_exact": sum(1 for x in rl if x["evid_checked_exact"]),
                "quad_evid_joint": sum(1 for xs in rq.values() if all(x["evid_checked_exact"] for x in xs)),
                "n_quads": len(rq),
            }

        s_dict = {
            "n_plays": len(items),
            "n_quads": n_q,
            "play_exact_count": sum(1 for x in items if x["exact"]),
            "play_exact_acc": round(sum(1 for x in items if x["exact"]) / len(items), 6),
            "play_exact_wilson95": wilson_ci_95(sum(1 for x in items if x["exact"]), len(items)),
            "evid_checked_play_count": sum(1 for x in items if x["evid_checked_exact"]),
            "evid_checked_play_acc": round(sum(1 for x in items if x["evid_checked_exact"]) / len(items), 6),
            "quad_joint_count": q_ex_ok,
            "quad_joint_rate": round(q_ex_ok / n_q, 6),
            "quad_evid_joint_count": q_ev_ok,
            "quad_evid_joint_rate": round(q_ev_ok / n_q, 6),
            "quad_joint_wilson95": wilson_ci_95(q_ev_ok, n_q),
            "R_worst": round(slice_rates[worst_slice_key], 6),
            "worst_slice": worst_slice_key,
            "void_specificity": round(sum(1 for x in void_items if x["exact"]) / len(void_items), 6) if void_items else 1.0,
            "active_recall": round(sum(1 for x in act_items if x["exact"]) / len(act_items), 6) if act_items else 1.0,
            "abstain_recall": round(sum(1 for x in ab_items if x["exact"]) / len(ab_items), 6) if ab_items else None,
            "provenance_coverage_rate": round(prov_ok_cnt / len(items), 6),
            "escalation_rate": round(sum(1 for x in items if x["escalated"]) / len(items), 6),
            "abstention_rate": round(sum(1 for x in items if x["abstained"]) / len(items), 6),
            "unbilled_fallback_plays": 0,
            "false_vetoes_attempted": sum(x["false_vetoes_attempted"] for x in items),
            "false_vetoes_accepted": sum(x["false_vetoes_accepted"] for x in items),
            "mean_tokens_per_play": round(sum(x["tokens"] for x in items) / len(items), 2),
            "mean_latency_s_per_play": round(sum(x["latency_ms"] for x in items) / len(items) / 1000.0, 3),
            "C": round(sum(x["C"] for x in items) / len(items), 6),
            "C_hw_only": round(sum(x["C_hw_only"] for x in items) / len(items), 6),
            "by_regime": reg_sum,
        }
        s_dict["hard_gates"] = evaluate_tristate_hard_gates(s_dict)
        arm_summaries[a] = s_dict

    # Exact 4-player Shapley over {tier0, dory, nanbeige, arch3} using selective relevance-gated rule!
    players = ("tier0", "dory", "nanbeige", "arch3")
    coal_u: dict[frozenset[str], float] = {}
    coal_q: dict[frozenset[str], float] = {}
    for r in range(len(players) + 1):
        for comb in itertools.combinations(players, r):
            S = frozenset(comb)
            if not S:
                coal_u[S], coal_q[S] = 0.0, 0.0
                continue
            by_q_c: dict[str, list[bool]] = defaultdict(list)
            ok_cnt = 0
            for pl in plays:
                pid, gt = pl["play_id"], pl["ground_truth_status"]
                wc_r = wc_mod.audit_corroboration_witness_count(pl["passage"], pl["pivot_query"])
                wc_b = bool(wc_r.get("applicable") and wc_r.get("provenance_verified"))
                ca_b = bool(detect_contested_authority(pl["passage"])["contested"])
                if "tier0" in S and (wc_b or ca_b):
                    pred, p_ok = ("ABSTAIN" if ca_b else str(wc_r.get("status", "ABSTAIN"))), True
                else:
                    cands = []
                    if "dory" in S and v_k3[(m1, pid)]["accepted"]:
                        cands.append((v_k3[(m1, pid)], aud_k3[(m1, pid)]))
                    if "nanbeige" in S and v_k4[(m2, pid)]["accepted"]:
                        cands.append((v_k4[(m2, pid)], aud_k4[(m2, pid)]))
                    if "arch3" in S:
                        va3 = v_k4[(m3, pid)] if m3 == "nanbeige_4.3_3b" else v_k3[(m3, pid)]
                        aa3 = aud_k4[(m3, pid)] if m3 == "nanbeige_4.3_3b" else aud_k3[(m3, pid)]
                        if va3["accepted"]:
                            cands.append((va3, aa3))
                    pred, p_ok = _resolve_proof_set(cands, prefer_proof_quality=True)
                good = bool(pred == gt and p_ok)
                ok_cnt += int(good)
                by_q_c[pl["quad_id"]].append(good)
            coal_u[S] = ok_cnt / len(plays)
            coal_q[S] = sum(1 for xs in by_q_c.values() if all(xs)) / len(by_q_c)

    shapley_u = compute_exact_shapley(coal_u, players)
    shapley_q = compute_exact_shapley(coal_q, players)

    # Dual 3D point + certified Pareto frontiers
    frontier_hw = compute_point_and_certified_frontier(arm_names, per_arm, arm_summaries, cost_key="C_hw_only")
    frontier_c = compute_point_and_certified_frontier(arm_names, per_arm, arm_summaries, cost_key="C")

    # Key paired root-clustered contrasts
    qids = sorted({pl["quad_id"] for pl in plays})
    def _qvec(arm: str, mode: str) -> list[float]:
        by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for x in per_arm[arm]:
            by_q[x["quad_id"]].append(x)
        if mode == "play":
            return [sum(1 for x in by_q[q] if x["exact"]) / len(by_q[q]) for q in qids]
        return [1.0 if all(x["evid_checked_exact"] for x in by_q[q]) else 0.0 for q in qids]

    contrasts = {}
    for arm in arm_names:
        if arm == "legacy_c05_nb_logit_plus_n3":
            continue
        contrasts[f"{arm}__vs__legacy_c05"] = {
            "play_exact": paired_root_bootstrap(_qvec(arm, "play"), _qvec("legacy_c05_nb_logit_plus_n3", "play")),
            "quad_evid_joint": paired_root_bootstrap(_qvec(arm, "quad"), _qvec("legacy_c05_nb_logit_plus_n3", "quad")),
        }

    return {
        "stratum_name": stratum_name,
        "n_plays": len(plays),
        "n_quads": len(qids),
        "per_model_stage1_diagnostics": per_model_diag,
        "pairwise_error_rho": pairwise_rho,
        "arm_summaries": arm_summaries,
        "frontier_C_hw_only": frontier_hw,
        "frontier_C": frontier_c,
        "shapley_evid_play_U": shapley_u,
        "shapley_quad_evid_joint_Q": shapley_q,
        "paired_contrasts_vs_legacy_c05": contrasts,
    }


def evaluate_from_telemetry(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    prereg = json.loads((out_dir / "preregistration_manifest.json").read_text(encoding="utf-8"))
    main_quads = json.loads((out_dir / "c09_prospective_24quads.json").read_text(encoding="utf-8"))
    cont_quads = json.loads((out_dir / "c09_contested_4quads.json").read_text(encoding="utf-8"))
    hw_receipt = json.loads((out_dir / "c09_npu_hw_receipt.json").read_text(encoding="utf-8"))
    tp = out_dir / "c09_npu_telemetry.jsonl"
    if _sha256_file(tp) != hw_receipt["telemetry_jsonl_sha256"]:
        raise ValueError("c09_npu_telemetry.jsonl SHA-256 mismatch!")
    telem = {json.loads(ln)["play_id"]: json.loads(ln) for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()}

    if str(MECH03_DIR) not in sys.path:
        sys.path.insert(0, str(MECH03_DIR))
    import witness_counter as wc_mod

    main_plays = [pl for q in main_quads for pl in q["plays"]]
    cont_plays = [pl for q in cont_quads for pl in q["plays"]]

    stratum_main = _evaluate_stratum(main_plays, telem, prereg, wc_mod, stratum_name="N1_N4_prospective_24q")
    stratum_cont = _evaluate_stratum(cont_plays, telem, prereg, wc_mod, stratum_name="A1_contested_abstain_4q")

    # Decide honest governance verdict: promote ONLY if an admissible arm passes ALL 5 hard gates
    # (including Wilson 95% LB >= 0.70, 0 false vetoes, 0 unbilled cost, anti-Goodhart) on N1_N4_prospective_24q!
    adm = stratum_main["frontier_C_hw_only"]["admissible_point_frontier"]
    verdict = "PROSPECTIVE_CANDIDATE_CLEARED_PENDING_HUMAN_PI_REVIEW" if adm else "HOLD"

    summary = {
        "schema": "ConstellationBench/constellation-09-summary/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": prereg["preregistration_sha256"],
        "hw_receipt": hw_receipt,
        "cohorts_pooled": False,
        "composite_leaderboard_present": False,
        "is_measured_human_time": False,
        "review_cost_measurement_class": "simulated",
        "transformer_parameters_removed": 0,
        "blc17_sealed_reserve_evaluated": False,
        "post_hoc_anchor_relevance_runtime_access": False,
        "optimality_criteria_sources": [
            "EvalMath MAM-02 / MECHANISM-05 / MECHANISM-06 (tri-state hard gates, dual 3D certified frontiers, Wilson LB>=0.70, zero unbilled fallback)",
            "CONSTELLATION-04 (R_worst, exact 2^k Shapley eff_err==0.0, proof-gated veto blocking, measured error rho)",
            "BLC-21 (evidence-checked flip+rewrite invariance JOINT, anti-Goodhart gates, BLC-17 sealed)",
            "AGONIST-05 (simultaneous Bonferroni bootstrap + exact sign-flip, non-compensatory exact Fractions)",
            "CB24 (separate hw vs modeled-review cost ledger, zero unbilled fallback)",
        ],
        "strata": {
            "N1_N4_prospective_24q": stratum_main,
            "A1_contested_abstain_4q": stratum_cont,
        },
        "governance_verdict": verdict,
        "admissible_optimal_arms_main": adm,
    }
    summary["summary_sha256"] = _sha256_canonical(summary)
    return summary


def write_outputs(summary: Mapping[str, Any], out_dir: Path = DEFAULT_OUT_DIR) -> None:
    (out_dir / "c09_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    )
    files = {}
    for fn in (
        "c09_prospective_24quads.json",
        "c09_contested_4quads.json",
        "c09_cohort_manifest.json",
        "preregistration_manifest.json",
        "c09_npu_telemetry.jsonl",
        "c09_npu_hw_receipt.json",
        "c09_summary.json",
    ):
        fp = out_dir / fn
        if fp.is_file():
            files[fn] = {"bytes": fp.stat().st_size, "sha256": _sha256_file(fp)}
    manifest = {
        "schema": "ConstellationBench/constellation-09-manifest/v1",
        "experiment_id": EXPERIMENT_ID,
        "preregistration_sha256": summary["preregistration_sha256"],
        "summary_sha256": summary["summary_sha256"],
        "total_bytes": sum(v["bytes"] for v in files.values()),
        "files": files,
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c09_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--smoke-arch3", action="store_true")
    parser.add_argument("--freeze-prereg", action="store_true")
    parser.add_argument("--arch3-key", type=str, default="huginn_0125")
    parser.add_argument("--run-live-npu", action="store_true")
    parser.add_argument("--replay-only", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_arch3:
        print(json.dumps(run_smoke_arch3(out_dir=args.out_dir), indent=2))
        return 0
    if args.freeze_prereg:
        p = freeze_preregistration(arch3_key=args.arch3_key, out_dir=args.out_dir)
        print(json.dumps({"preregistration_sha256": p["preregistration_sha256"], "arch3_key": args.arch3_key}, indent=2))
        return 0
    if args.run_live_npu:
        hw = collect_live_telemetry(args.out_dir)
        summ = evaluate_from_telemetry(args.out_dir)
        write_outputs(summ, args.out_dir)
        m = summ["strata"]["N1_N4_prospective_24q"]
        print(
            json.dumps(
                {
                    "action": "c09_live_npu_complete",
                    "total_elapsed_s": hw["total_elapsed_s"],
                    "summary_sha256": summ["summary_sha256"],
                    "governance_verdict": summ["governance_verdict"],
                    "admissible_main": summ["admissible_optimal_arms_main"],
                    "point_frontier_hw": m["frontier_C_hw_only"]["point_global_frontier"],
                    "cert_frontier_hw": m["frontier_C_hw_only"]["certified_global_frontier"],
                },
                indent=2,
            ),
            flush=True,
        )
        return 0
    if args.replay_only:
        rec = evaluate_from_telemetry(args.out_dir)
        ep = args.out_dir / "c09_summary.json"
        if ep.is_file():
            ex = json.loads(ep.read_text(encoding="utf-8"))
            ok = ex["summary_sha256"] == rec["summary_sha256"]
            print(json.dumps({"action": "replay_only", "exact_match": ok, "summary_sha256": rec["summary_sha256"]}, indent=2))
            return 0 if ok else 1
        write_outputs(rec, args.out_dir)
        print(json.dumps({"action": "replay_write", "summary_sha256": rec["summary_sha256"]}, indent=2))
        return 0
    parser.error("Specify --smoke-arch3, --freeze-prereg, --run-live-npu, or --replay-only")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
