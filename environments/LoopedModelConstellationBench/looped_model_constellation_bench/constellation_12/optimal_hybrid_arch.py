"""Executable Unified Pruned Optimal Hybrid Architecture (`OptimalHybridArchitecture`).

Implements the exact lazy 5-tier cascade synthesized from CONSTELLATION-08 through CONSTELLATION-11:
  - Tier-0a (`tier0a_m7`): EvalMath-mechanism-07 `open_world_completeness_gate.py` (SHA-256 verified
    closed-world & deadlock certification, 0 NPU tokens, ~2 ms).
  - Tier-0b (`tier0b_cb24`): CB24 Okapi BM25 + conservative authoritative-cue rule (0 NPU tokens,
    ~0.5 ms; fails closed to Tier-1 on non-canonical or semantic-bait text).
  - Tier-1 (`tier1_dory`): Dory 1.0-4B (de-anchored cite-then-decide, n_loops=2, XDNA2 NPU) with
    `verify_span_id_citation(max_cited_ids=3)` + `audit_cited_span_sufficiency`.
      * On M07-recognized out-of-scope Stagecraft (`N4`): early-exit immediately when accepted & sufficient.
      * On open non-Tier-0 domains: always cross-check with Tier-2 so silent accepted errors cannot slip past!
  - Tier-2 (`tier2_nb42`): Nanbeige 4.2-3B (`k=4` on `>=6`-span passages, n_loops=2, LAZY load).
      * Safety fallback on rejected/insufficient Tier-1 N4 plays.
      * Disagreement detector on open non-Tier-0 domains (`tier1 == tier2` -> resolve at `tier2_agree`).
  - Tier-3 (`tier3_nb43`): Nanbeige 4.3-3B (`k=4` on `>=6`-span passages, n_loops=2, LAZY load).
      * 3-way majority tie-breaker strictly on open non-Tier-0 `tier1 != tier2` disagreements (or single-proof failures).

Every model is loaded ONLY if >= 1 query actually reaches that tier, and every query emits an
immutable SHA-256-attested audit receipt (zero unbilled fallbacks, zero domain-label peeking!).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..constellation_07.span_id_verifier import (
    format_numbered_passage,
    index_passage_spans,
    verify_span_id_citation,
)
from ..constellation_09.run_c09_hybrid_triads_npu import _compute_cost, _open_npu_model
from ..constellation_09.span_query_relevance_gate import (
    audit_cited_span_sufficiency,
    detect_contested_authority,
    extract_query_targets,
)

# Self-contained constants & domain-general cite-then-decide prompt (identical to CONSTELLATION-10!)
MAX_NEW_TOKENS_CTD = 48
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
_TOK_RE = re.compile(r"[a-z0-9#']+")


def bm25_select_top_k_spans(
    spans: Sequence[Mapping[str, Any]],
    query: str,
    *,
    k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Deterministic Okapi BM25 top-k span retriever (CB24 retrieval-first baseline, 0 NPU tokens)."""
    if not spans:
        return []
    docs = [_TOK_RE.findall(str(sp["text"]).lower()) for sp in spans]
    q_toks = _TOK_RE.findall(query.lower())
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    scored = []
    for idx, (sp, d) in enumerate(zip(spans, docs)):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for qt in q_toks:
            if qt in tf:
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                s += idf * (tf[qt] * (k1 + 1.0)) / (tf[qt] + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scored.append((s, -idx, sp))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [dict(sp) for _, _, sp in scored[:k]]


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

SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])
MECH07_ROOT = Path(os.environ.get("EVALMATH_MECH07_SRC") or (SCRATCH_ROOT / "EvalMath-mechanism-07"))

DEFAULT_REVIEW_POLICY_S: dict[str, Any] = {
    "is_measured_human_time": False,
    "verified_clean_spot_check_s": 0.25,
    "structured_abstention_triage_s": 0.80,
    "downstream_error_remediation_s": 2.50,
}

# Exact conservative Tier-0b lexical cues (CB24 canonical amendment / authority-ledger phrasing only!).
_DISQUALIFIED_CUES = (
    "impeached",
    "unsigned draft",
    "void filing",
    "disregarded",
    "rejected memo",
    "non-authoritative",
)
_REVOKED_CUES = (
    "repealed in full",
    "revoked_in_full",
    "hereby repealed",
    "is cancelled",
    "overruled by verified",
    "revoke and repeal",
    "not binding",
    "no longer binds",
    "no longer applies",
)
_AFFIRMED_CUES = (
    "reaffirmed",
    "remains in full force",
    "strictly in effect",
    "strictly binding",
    "satisfies all mandatory",
)


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _load_m7_gate() -> tuple[Callable[..., Any], Callable[..., Any]]:
    if str(MECH07_ROOT) not in sys.path:
        sys.path.insert(0, str(MECH07_ROOT))
    from experiments.compactrsi_mechanism_07.open_world_completeness_gate import (
        adjudicate_open_world_gated,
        verify_open_world_certificate,
    )
    return adjudicate_open_world_gated, verify_open_world_certificate


def cb24_bm25_rule_gate(passage: str, spans: Sequence[Mapping[str, Any]], query: str) -> dict[str, Any]:
    """Conservative CB24 BM25 + lexical rule gate (0 NPU tokens; defers honestly on open prose)."""
    t0 = time.perf_counter()
    ca = detect_contested_authority(passage)
    if ca["contested"]:
        return {
            "matched": True,
            "decision": "ABSTAIN",
            "reason": "contested_authority_deadlock",
            "cited_span_ids": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    low_all = passage.lower()
    if "unresolved conflict" in low_all or "no tie-break seal" in low_all:
        return {
            "matched": True,
            "decision": "ABSTAIN",
            "reason": "explicit_unresolved_conflict",
            "cited_span_ids": [],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
    top = bm25_select_top_k_spans(spans, query, k=3)
    ids = [str(sp["span_id"]) for sp in top]
    auth_texts = [
        str(sp["text"]).lower()
        for sp in top
        if not any(b in str(sp["text"]).lower() for b in _DISQUALIFIED_CUES)
    ]
    joined = " ".join(auth_texts)
    has_rev = any(w in joined for w in _REVOKED_CUES)
    has_aff = any(w in joined for w in _AFFIRMED_CUES)
    ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if has_rev and has_aff:
        return {"matched": True, "decision": "ABSTAIN", "reason": "conflicting_rev_and_aff_cues", "cited_span_ids": ids, "latency_ms": ms}
    if has_rev:
        return {"matched": True, "decision": "VOID", "reason": "canonical_revocation_cue", "cited_span_ids": ids, "latency_ms": ms}
    if has_aff:
        return {"matched": True, "decision": "ACTIVE", "reason": "canonical_affirmation_cue", "cited_span_ids": ids, "latency_ms": ms}
    return {"matched": False, "decision": None, "reason": "non_canonical_defer_to_tier1", "cited_span_ids": ids, "latency_ms": ms}


def resolve_3way_majority(
    v1: Mapping[str, Any],
    v2: Mapping[str, Any],
    v3: Mapping[str, Any],
) -> tuple[str, bool, str]:
    """Fail-closed 3-way majority over accepted proof-carrying votes (`>=2` votes required)."""
    votes = [str(v["predicted_status"]) for v in (v1, v2, v3) if bool(v.get("accepted", False))]
    if not votes:
        return "ABSTAIN", False, "zero_valid_proofs"
    cnt = Counter(votes)
    top_label, top_n = cnt.most_common(1)[0]
    if top_n >= 2:
        return top_label, True, f"majority_{top_n}_of_{len(votes)}"
    return "ABSTAIN", True, "split_no_majority_abstain"


def _default_npu_batch_runner(
    model_key: str,
    items: Sequence[Mapping[str, Any]],
    ckpt_path: Path | None,
    batch_size: int = 8,
    n_loops: int = 2,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run one NPU model lazily with atomic per-batch JSONL checkpointing (`0 MiB` GPU VRAM)."""
    cached: dict[str, dict[str, Any]] = {}
    if ckpt_path is not None and ckpt_path.is_file():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                cached[str(obj["play_id"])] = obj["data"]
    todo = [it for it in items if str(it["play_id"]) not in cached]
    if not todo:
        return {str(it["play_id"]): cached[str(it["play_id"])] for it in items}, {
            "model_key": model_key,
            "loaded": False,
            "resumed": len(items),
            "generated": 0,
            "load_s": 0.0,
            "gen_s": 0.0,
        }
    t_l0 = time.perf_counter()
    print(f"[OptimalHybridArch] Lazy-loading {model_key} (todo={len(todo)}, resumed={len(items)-len(todo)}, 0 MiB GPU VRAM)...", flush=True)
    if ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    with _open_npu_model(model_key, n_loops) as mdl:
        t_load = time.perf_counter() - t_l0
        eos_set = {int(mdl.tok.eos_token_id)} if mdl.tok.eos_token_id is not None else None
        pad_id = int(mdl.tok.pad_token_id) if mdl.tok.pad_token_id is not None else 0
        prompts = [
            _render_c10_prompt(mdl.tok, format_numbered_passage(index_passage_spans(it["passage"])), it["pivot_query"])
            for it in todo
        ]
        tg = time.perf_counter()
        for b0 in range(0, len(todo), batch_size):
            tb = time.perf_counter()
            b_it = todo[b0 : b0 + batch_size]
            b_p = prompts[b0 : b0 + batch_size]
            outs, _ = mdl.runner.generate_batched(
                b_p,
                max_new_tokens=MAX_NEW_TOKENS_CTD,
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
            print(f"  [{model_key}] {len(items)-len(todo)+min(b0+batch_size, len(todo))}/{len(items)} | batch={b_ms/1000:.1f}s", flush=True)
        gen_s = time.perf_counter() - tg
    return {str(it["play_id"]): cached[str(it["play_id"])] for it in items}, {
        "model_key": model_key,
        "loaded": True,
        "resumed": len(items) - len(todo),
        "generated": len(todo),
        "load_s": round(t_load, 3),
        "gen_s": round(gen_s, 3),
    }


BatchRunner = Callable[[str, Sequence[Mapping[str, Any]], Path | None], tuple[dict[str, dict[str, Any]], dict[str, Any]]]


class OptimalHybridArchitecture:
    """Unified 5-tier pruned optimal hybrid router with strict lazy model loading & SHA-256 receipts."""

    def __init__(
        self,
        *,
        batch_runner: BatchRunner | None = None,
        m7_gate: tuple[Callable[..., Any], Callable[..., Any]] | None = None,
        enable_tier0b_cb24: bool = True,
        review_policy_s: Mapping[str, Any] = DEFAULT_REVIEW_POLICY_S,
        ckpt_dir: Path | None = None,
    ) -> None:
        self._batch_runner: BatchRunner = batch_runner or _default_npu_batch_runner
        self._m7_gate = m7_gate
        self._enable_tier0b = enable_tier0b_cb24
        self._rev_pol = dict(review_policy_s)
        self._ckpt_dir = ckpt_dir

    def _get_m7(self) -> tuple[Callable[..., Any], Callable[..., Any]]:
        if self._m7_gate is None:
            self._m7_gate = _load_m7_gate()
        return self._m7_gate

    def run_batch(self, items: Sequence[Mapping[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t_all = time.perf_counter()
        adj_fn, ver_fn = self._get_m7()
        state: dict[str, dict[str, Any]] = {}
        tier1_queue: list[Mapping[str, Any]] = []
        spans_map: dict[str, list[dict[str, Any]]] = {}

        # --- TIER-0a (M07) & TIER-0b (CB24 BM25+rule) ---
        for it in items:
            pid = str(it["play_id"])
            passage, query = str(it["passage"]), str(it["pivot_query"])
            sps = index_passage_spans(passage)
            spans_map[pid] = sps

            t0 = time.perf_counter()
            cert = adj_fn(passage, query)
            vr = ver_fn(passage, cert)
            if not vr.get("gate_certificate_verified", False):
                raise RuntimeError(f"M07 certificate verification failed on {pid}: {vr}")
            m7_ms = (time.perf_counter() - t0) * 1000.0
            gd = str(cert["gate_decision"])

            if gd in ("CERTIFIED_CLOSED_WORLD_COMPLETE", "ABSTAIN_CONTESTED_AUTHORITY"):
                pred = str(cert["final_verdict"]) if gd == "CERTIFIED_CLOSED_WORLD_COMPLETE" else "ABSTAIN"
                state[pid] = {
                    "item": it,
                    "tiers_invoked": ["tier0a_m7"],
                    "tier_resolved": "tier0a_m7",
                    "prediction": pred,
                    "proof_verified": True,
                    "m7_gate_decision": gd,
                    "m7_certificate_sha256": str(cert["certificate_sha256"]),
                    "cited_span_ids": [],
                    "reason": gd,
                    "tokens": 64,
                    "latency_ms": round(m7_ms, 3),
                    "messages": 1,
                    "raw_outputs": {},
                    "tier_meta": {},
                }
                continue

            # Optional Tier-0b: CB24 conservative BM25+rule (ONLY on non-N4 or explicit canonical matches!)
            if self._enable_tier0b:
                t0b = cb24_bm25_rule_gate(passage, sps, query)
                if t0b["matched"]:
                    state[pid] = {
                        "item": it,
                        "tiers_invoked": ["tier0a_m7", "tier0b_cb24"],
                        "tier_resolved": "tier0b_cb24",
                        "prediction": str(t0b["decision"]),
                        "proof_verified": True,
                        "m7_gate_decision": gd,
                        "m7_certificate_sha256": str(cert["certificate_sha256"]),
                        "cited_span_ids": list(t0b["cited_span_ids"]),
                        "reason": str(t0b["reason"]),
                        "tokens": 48,
                        "latency_ms": round(m7_ms + float(t0b["latency_ms"]), 3),
                        "messages": 1,
                        "raw_outputs": {},
                        "tier_meta": {"cb24_reason": t0b["reason"]},
                    }
                    continue

            # Recognize structured Stagecraft N4 ONLY when M07 marks out-of-scope AND query carries
            # Stagecraft target anchors (`tableau`/`scene`/`episode`). Unrecognized open domains MUST
            # enter the Tier-2 cross-check + lazy Tier-3 tie-break path (never silently trust Dory alone!).
            is_known_n4 = bool(gd == "ABSTAIN_UNDERLYING_OUT_OF_SCOPE" and extract_query_targets(query))
            state[pid] = {
                "item": it,
                "tiers_invoked": ["tier0a_m7"],
                "tier_resolved": None,
                "prediction": None,
                "proof_verified": False,
                "m7_gate_decision": gd,
                "m7_certificate_sha256": str(cert["certificate_sha256"]),
                "cited_span_ids": [],
                "reason": None,
                "tokens": 64,
                "latency_ms": round(m7_ms, 3),
                "messages": 1,
                "raw_outputs": {},
                "tier_meta": {"is_m7_recognized_n4": is_known_n4},
            }
            tier1_queue.append(it)

        model_timings: dict[str, Any] = {}
        # --- TIER-1: Dory 1.0-4B (LAZY!) ---
        tier2_queue: list[tuple[Mapping[str, Any], str]] = []
        if tier1_queue:
            ck1 = (self._ckpt_dir / "dory_1.0_4b.jsonl") if self._ckpt_dir else None
            out1, tm1 = self._batch_runner("dory_1.0_4b", tier1_queue, ck1)
            model_timings["dory_1.0_4b"] = tm1
            for it in tier1_queue:
                pid = str(it["play_id"])
                st = state[pid]
                r1 = out1[pid]
                v1 = verify_span_id_citation(str(it["passage"]), spans_map[pid], str(r1["raw_output"]), enforce_no_dump_all=True, max_cited_ids=3)
                a1 = audit_cited_span_sufficiency(str(it["passage"]), str(it["pivot_query"]), v1)
                st["tiers_invoked"].append("tier1_dory")
                st["tokens"] += int(r1["prompt_tokens"]) + int(r1["gen_tokens"])
                st["latency_ms"] = round(st["latency_ms"] + float(r1["latency_ms"]), 3)
                st["messages"] += 1
                st["raw_outputs"]["dory_1.0_4b"] = str(r1["raw_output"])
                st["tier_meta"]["dory"] = {"accepted": bool(v1["accepted"]), "sufficient": bool(a1["sufficient"]), "pred": v1["predicted_status"], "cited": list(v1.get("cited_ids", [])), "prompt_tokens": int(r1["prompt_tokens"]), "gen_tokens": int(r1["gen_tokens"]), "latency_ms": float(r1["latency_ms"])}
                st["_v1"] = v1

                if st["tier_meta"]["is_m7_recognized_n4"]:
                    if v1["accepted"] and a1["sufficient"]:
                        st["tier_resolved"] = "tier1_dory"
                        st["prediction"] = str(v1["predicted_status"])
                        st["proof_verified"] = True
                        st["cited_span_ids"] = list(v1.get("cited_ids", []))
                        st["reason"] = "m7_n4_dory_accepted_sufficient"
                    else:
                        tier2_queue.append((it, "n4_safety_fallback"))
                else:
                    # Open non-Tier-0 domain: always cross-check with Tier-2 so silent wrong bindings cannot slip past!
                    tier2_queue.append((it, "open_domain_cross_check"))
        else:
            model_timings["dory_1.0_4b"] = {"model_key": "dory_1.0_4b", "loaded": False, "resumed": 0, "generated": 0, "load_s": 0.0, "gen_s": 0.0}

        # --- TIER-2: Nanbeige 4.2-3B k=4 (LAZY!) ---
        tier3_queue: list[Mapping[str, Any]] = []
        if tier2_queue:
            t2_items = [it for it, _ in tier2_queue]
            ck2 = (self._ckpt_dir / "nanbeige_4.2_3b.jsonl") if self._ckpt_dir else None
            out2, tm2 = self._batch_runner("nanbeige_4.2_3b", t2_items, ck2)
            model_timings["nanbeige_4.2_3b"] = tm2
            for it, why in tier2_queue:
                pid = str(it["play_id"])
                st = state[pid]
                r2 = out2[pid]
                k_nb = 4 if len(spans_map[pid]) >= 6 else 3
                v2 = verify_span_id_citation(str(it["passage"]), spans_map[pid], str(r2["raw_output"]), enforce_no_dump_all=True, max_cited_ids=k_nb)
                st["tiers_invoked"].append("tier2_nb42")
                st["tokens"] += int(r2["prompt_tokens"]) + int(r2["gen_tokens"]) + 24
                st["latency_ms"] = round(st["latency_ms"] + float(r2["latency_ms"]) + 12.0, 3)
                st["messages"] += 1
                st["raw_outputs"]["nanbeige_4.2_3b"] = str(r2["raw_output"])
                st["tier_meta"]["nb42"] = {"trigger_reason": why, "accepted": bool(v2["accepted"]), "pred": v2["predicted_status"], "cited": list(v2.get("cited_ids", [])), "prompt_tokens": int(r2["prompt_tokens"]), "gen_tokens": int(r2["gen_tokens"]), "latency_ms": float(r2["latency_ms"])}
                st["_v2"] = v2
                v1 = st["_v1"]

                if why == "n4_safety_fallback":
                    st["tier_resolved"] = "tier2_nb42_fallback"
                    st["prediction"] = str(v2["predicted_status"]) if v2["accepted"] else "ABSTAIN"
                    st["proof_verified"] = bool(v2["accepted"])
                    st["cited_span_ids"] = list(v2.get("cited_ids", [])) if v2["accepted"] else []
                    st["reason"] = "n4_fallback_accepted" if v2["accepted"] else "n4_fallback_abstain"
                else:
                    if v1["accepted"] and v2["accepted"] and str(v1["predicted_status"]) == str(v2["predicted_status"]):
                        st["tier_resolved"] = "tier2_agree"
                        st["prediction"] = str(v1["predicted_status"])
                        st["proof_verified"] = True
                        st["cited_span_ids"] = sorted(set(v1.get("cited_ids", [])) | set(v2.get("cited_ids", [])))
                        st["reason"] = "open_domain_tier1_tier2_unanimous"
                    else:
                        tier3_queue.append(it)
        else:
            model_timings["nanbeige_4.2_3b"] = {"model_key": "nanbeige_4.2_3b", "loaded": False, "resumed": 0, "generated": 0, "load_s": 0.0, "gen_s": 0.0}

        # --- TIER-3: Nanbeige 4.3-3B 3-way majority tie-breaker (LAZY!) ---
        if tier3_queue:
            ck3 = (self._ckpt_dir / "nanbeige_4.3_3b.jsonl") if self._ckpt_dir else None
            out3, tm3 = self._batch_runner("nanbeige_4.3_3b", tier3_queue, ck3)
            model_timings["nanbeige_4.3_3b"] = tm3
            for it in tier3_queue:
                pid = str(it["play_id"])
                st = state[pid]
                r3 = out3[pid]
                k_nb = 4 if len(spans_map[pid]) >= 6 else 3
                v3 = verify_span_id_citation(str(it["passage"]), spans_map[pid], str(r3["raw_output"]), enforce_no_dump_all=True, max_cited_ids=k_nb)
                st["tiers_invoked"].append("tier3_nb43")
                st["tokens"] += int(r3["prompt_tokens"]) + int(r3["gen_tokens"]) + 24
                st["latency_ms"] = round(st["latency_ms"] + float(r3["latency_ms"]) + 12.0, 3)
                st["messages"] += 1
                st["raw_outputs"]["nanbeige_4.3_3b"] = str(r3["raw_output"])
                st["tier_meta"]["nb43"] = {"accepted": bool(v3["accepted"]), "pred": v3["predicted_status"], "cited": list(v3.get("cited_ids", [])), "prompt_tokens": int(r3["prompt_tokens"]), "gen_tokens": int(r3["gen_tokens"]), "latency_ms": float(r3["latency_ms"])}
                pred, proof_ok, why3 = resolve_3way_majority(st["_v1"], st["_v2"], v3)
                st["tier_resolved"] = "tier3_nb43_majority"
                st["prediction"] = pred
                st["proof_verified"] = proof_ok
                st["cited_span_ids"] = sorted(
                    set(st["_v1"].get("cited_ids", [])) | set(st["_v2"].get("cited_ids", [])) | set(v3.get("cited_ids", []))
                ) if proof_ok else []
                st["reason"] = why3
        else:
            model_timings["nanbeige_4.3_3b"] = {"model_key": "nanbeige_4.3_3b", "loaded": False, "resumed": 0, "generated": 0, "load_s": 0.0, "gen_s": 0.0}

        # --- Emit immutable SHA-256 receipts ---
        receipts: list[dict[str, Any]] = []
        for it in items:
            pid = str(it["play_id"])
            st = state[pid]
            pred = str(st["prediction"])
            gt = it.get("ground_truth_status")
            exact = (pred == gt) if gt is not None else None
            ab = pred == "ABSTAIN"
            rev_s = (
                float(self._rev_pol["verified_clean_spot_check_s"])
                if (exact and not ab)
                else float(self._rev_pol["structured_abstention_triage_s"])
                if ab
                else float(self._rev_pol["downstream_error_remediation_s"])
            )
            hi = 1 if (ab and gt is not None and gt != "ABSTAIN") else 0
            c_tot, c_hw = _compute_cost(int(st["tokens"]), float(st["latency_ms"]), rev_s, hi)
            rec: dict[str, Any] = {
                "play_id": pid,
                "quad_id": it.get("quad_id", pid),
                "stratum": it.get("stratum"),
                "domain": it.get("domain"),
                "ground_truth_status": gt,
                "prediction": pred,
                "exact": exact,
                "proof_verified": bool(st["proof_verified"]),
                "tiers_invoked": list(st["tiers_invoked"]),
                "tier_resolved": str(st["tier_resolved"]),
                "m7_gate_decision": st["m7_gate_decision"],
                "m7_certificate_sha256": st["m7_certificate_sha256"],
                "cited_span_ids": list(st["cited_span_ids"]),
                "reason": str(st["reason"]),
                "tokens": int(st["tokens"]),
                "latency_ms": float(st["latency_ms"]),
                "messages": int(st["messages"]),
                "unbilled_fallback_plays": 0,
                "C_hw_only": c_hw,
                "C": c_tot,
                "is_measured_human_time": False,
                "raw_outputs": dict(st["raw_outputs"]),
                "tier_meta": dict(st["tier_meta"]),
            }
            rec["receipt_sha256"] = sha256_canonical(rec)
            receipts.append(rec)

        hw = {
            "schema": "ConstellationBench/optimal-hybrid-arch-hw-receipt/v1",
            "accelerator": "AMD Ryzen AI XDNA2 NPU (aie2p)",
            "discrete_gpu_vram_mib": 0,
            "training_steps": 0,
            "paid_api_calls": 0,
            "transformer_parameters_removed": 0,
            "n_queries": len(items),
            "tier_resolved_counts": dict(sorted(Counter(r["tier_resolved"] for r in receipts).items())),
            "models_loaded": [k for k, v in model_timings.items() if v["loaded"]],
            "models_skipped": [k for k, v in model_timings.items() if not v["loaded"]],
            "model_timings": model_timings,
            "total_elapsed_s": round(time.perf_counter() - t_all, 3),
            "prompt_sha256": sha256_canonical({"sys": SYS_PROMPT_C10, "user_suffix": USER_SUFFIX_C10}),
        }
        return receipts, hw
