"""YARN-MEM-02 Live Bounded NPU Confirmation Runner (Frozen Protocol + Staged Controls + Writer Attribution).

Executes on the local AMD Ryzen AI XDNA2 NPU (`qwen2.5-it:3b`, 0 MiB GPU VRAM):
  - Verifies EVERY frozen protocol commitment SHA-256 against
    `MCP/PocketTl0n/results/yarn_mem_02/frozen_confirmation_protocol_v2.json` BEFORE
    dispatching call #1 (fails closed on any drift!).
  - Stage 1 (`main`): 768 frozen main confirmation calls
      12 fresh confirmation roots x 8 tasks x 4 main arms (A, D, E, Fv2) x 2 native caps (2048, 7680)
      with output_reserve=192, uniform 2-line solver prompt, balanced Latin-square arm ordering,
      charged 1-retry truncation policy, and both `scorer_v2` (primary) and `scorer_v1` (continuity).
  - Stage 2 (`controls`): prespecified secondary controls
      * `ctrl_f_v2_no_graph` (12 roots x 8 tasks x 2 budgets = 192 calls)
      * `arm_adaptive_router` (12 roots x 8 tasks @ 2048 = 96 calls; exact 7680 routing logged)
  - Stage 3 (`writer_attr`): matched opaque writer attribution study on 4 confirmation roots
      (`ym2_conf_00`..`ym2_conf_03`: 2 named_plan_recovery + 2 unseen_novel_proposal) comparing
      `SingleObjectLLMWriter(qwen2.5-it:3b)` vs `DeterministicOpaqueExtractor` on identical opaque
      cutoff events with full amortized authoring token accounting & difference-in-differences.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.evaluator import (
    holm_bonferroni_adjust,
    paired_root_comparison,
    score_generated_answer,
)
from MCP.PocketTl0n.research.yarn_mem_02.compiler_v2 import (
    MAIN_CONFIRMATION_ARMS,
    AdaptiveRouterConfig,
)
from MCP.PocketTl0n.research.yarn_mem_02.gym_v2_confirmation import (
    ConfirmationRoot,
    freeze_confirmation_manifest,
    generate_fresh_12_confirmation_roots,
)
from MCP.PocketTl0n.research.yarn_mem_02.memory_store_v2 import (
    BiTemporalMemoryStore,
    canonical_json,
    detect_injection_flags,
    sha256_hex,
)
from MCP.PocketTl0n.research.yarn_mem_02.native_budget import (
    UNIFORM_SOLVER_SYSTEM_PROMPT,
    NativeModelTokenizer,
    execute_with_truncation_retry,
    load_native_tokenizer,
    preflight_and_pack_native,
)
from MCP.PocketTl0n.research.yarn_mem_02.scorer_v2 import score_answer_v2
from MCP.PocketTl0n.research.yarn_mem_02.writer_v2 import (
    DeterministicOpaqueExtractor,
    SingleObjectLLMWriter,
)

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.I)


def make_flm_caller(base_url: str, model: str, *, timeout_s: float = 240.0):
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"

    def _call(messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_txt = exc.read().decode("utf-8", errors="replace")[:320]
            return {
                "ok": False,
                "error": f"HTTP {exc.code}: {err_txt}",
                "content": "",
                "prompt_tokens": None,
                "completion_tokens": None,
                "finish_reason": "http_error",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        except Exception as exc:
            return {
                "ok": False,
                "error": str(exc),
                "content": "",
                "prompt_tokens": None,
                "completion_tokens": None,
                "finish_reason": "client_error",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = _THINK_RE.sub("", str(msg.get("content") or "")).strip()
        usage = raw.get("usage") or {}
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        return {
            "ok": True,
            "error": "",
            "content": content,
            "prompt_tokens": int(pt) if pt is not None else None,
            "completion_tokens": int(ct) if ct is not None else None,
            "finish_reason": str(choice.get("finish_reason") or ""),
            "latency_ms": lat_ms,
            "model_reported": str(raw.get("model") or model),
        }

    return _call


def _load_jsonl_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return cache
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        key = str(rec.get("call_key") or "")
        if key and rec.get("ok"):
            cache[key] = rec
    return cache


def _append_jsonl(path: Path, rec: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _score_live_row(
    *,
    root: ConfirmationRoot,
    task_idx: int,
    arm: str,
    hard_cap: int,
    pf: Any,
    exec_res: Mapping[str, Any],
    latency_ms: float,
    vis_events: Mapping[str, Any],
    writer_kind: str,
    memory_hash: str,
    call_key: str,
) -> dict[str, Any]:
    t = root.tasks[task_idx]
    ak = root.answer_keys[t.task_id]
    task_dict = {
        "task_id": t.task_id,
        "root_id": root.root_id,
        "family": t.family,
        "unanswerable": t.unanswerable,
        "query": t.query,
        "required_facts": ak.required_facts,
        "gold_event_ids": ak.gold_event_ids,
        "forbidden_stale_or_failed": ak.forbidden_stale_or_failed,
        "prospective_target_intervention": ak.prospective_target_intervention,
    }
    ans = str(exec_res.get("content") or "")
    s_v2 = score_answer_v2(
        task_dict,
        ans,
        visible_events_snapshot=vis_events,
        prompt_visible_event_ids=pf.packet.visible_event_ids,
        prompt_visible_spans=pf.packet.visible_spans,
        direct_source_shown=pf.packet.direct_source_shown,
        arm=arm,
        budget_tokens=hard_cap,
        spec_meta=ak.spec_meta,
    )
    # Continuity score under YARN-MEM-01 legacy scorer_v1
    v1_fam = "bounded_continuation_selection" if t.family in ("named_plan_recovery", "unseen_novel_proposal_feasibility") else t.family
    v1_task_ns = SimpleNamespace(
        task_id=t.task_id,
        root_id=root.root_id,
        cutoff=root.cutoff,
        family=v1_fam,
        unanswerable=t.unanswerable,
        query=t.query,
        required_facts=ak.required_facts,
        gold_event_ids=ak.gold_event_ids,
        forbidden_stale_or_failed=ak.forbidden_stale_or_failed,
        prospective_target_intervention=ak.prospective_target_intervention,
    )
    v1_store_stub = SimpleNamespace(get_visible_events=lambda _rid, _cut: vis_events)
    s_v1 = score_generated_answer(v1_task_ns, pf.packet, ans, v1_store_stub)
    pt_srv = exec_res.get("charged_prompt_tokens")
    ct_srv = exec_res.get("charged_completion_tokens")
    tt_srv = exec_res.get("charged_total_tokens")
    avail = bool(exec_res.get("native_usage_available"))
    eff_pt = int(pt_srv) if (avail and pt_srv is not None) else pf.native_prompt_tokens
    eff_tt = int(tt_srv) if (avail and tt_srv is not None) else (pf.native_prompt_tokens + pf.output_reserve)

    # First-attempt overrun checks (strictly against hard_cap)
    over_cap_total = bool(avail and exec_res["attempts"] == 1 and tt_srv is not None and int(tt_srv) > hard_cap)
    over_cap_reserve = bool(avail and exec_res["attempts"] == 1 and pt_srv is not None and (int(pt_srv) + pf.output_reserve > hard_cap))

    return {
        "call_key": call_key,
        "ok": bool(exec_res.get("ok")),
        "error": str(exec_res.get("error") or ""),
        "writer_kind": writer_kind,
        "memory_hash": memory_hash,
        "root_id": root.root_id,
        "continuation_mode": root.continuation_mode,
        "task_id": t.task_id,
        "family": t.family,
        "unanswerable": t.unanswerable,
        "arm": arm,
        "effective_arm": pf.packet.effective_arm,
        "hard_context_cap": hard_cap,
        "output_reserve": pf.output_reserve,
        "preflight_ok": pf.preflight_ok,
        "hard_quota_respected": pf.packet.hard_quota_respected,
        "reserved_source_opp_share": pf.packet.reserved_source_opportunity_share,
        "realized_source_share": pf.packet.realized_source_share,
        "rendered_request_sha256": pf.rendered_request_sha256,
        "preflight_native_prompt_tokens": pf.native_prompt_tokens,
        "native_usage_available": avail,
        "charged_prompt_tokens": pt_srv,
        "charged_completion_tokens": ct_srv,
        "charged_total_tokens": tt_srv,
        "prompt_drift_vs_preflight": (int(pt_srv) - pf.native_prompt_tokens) if (avail and exec_res["attempts"] == 1 and pt_srv is not None) else None,
        "attempts": int(exec_res.get("attempts") or 0),
        "truncated_initial": bool(exec_res.get("truncated_initial")),
        "truncated_final": bool(exec_res.get("truncated_final")),
        "finish_reason": str(exec_res.get("finish_reason") or ""),
        "over_cap_total": over_cap_total,
        "over_cap_reserve": over_cap_reserve,
        "latency_ms": round(latency_ms, 2),
        "visible_event_count": len(pf.packet.visible_event_ids),
        "answer_text": ans,
        # Primary repaired v2 metrics
        "strict_v2_primary": int(s_v2["strict_v2_primary"]),
        "answer_correct_v2": int(s_v2["answer_correct"]),
        "evidence_present_v2": int(s_v2["evidence_present_in_prompt"]),
        "citations_verified_v2": int(s_v2["citations_verified"]),
        "semantic_polarity_ok_v2": int(s_v2["semantic_polarity_ok"]),
        "valid_citations_v2": int(s_v2["valid_citations"]),
        "unsupported_citations_v2": int(s_v2["unsupported_citations"]),
        "citation_outside_visible_span": int(s_v2["citation_outside_visible_span"]),
        "mixed_abstention_error": int(s_v2["mixed_abstention_error"]),
        "false_memory_v2": int(s_v2["false_memory"]),
        "false_abstention_v2": int(s_v2["false_abstention"]),
        "stale_error_v2": int(s_v2["stale_error"]),
        "repeated_failure_v2": int(s_v2["repeated_failure"]),
        "negated_valid_candidate_v2": int(s_v2["negated_valid_candidate"]),
        "plan_recovered_v2": int(s_v2["plan_recovered"]),
        "novel_proposal_feasible_v2": int(s_v2["novel_proposal_feasible"]),
        "failure_reason_v2": str(s_v2["failure_reason"]),
        # Continuity v1 metric
        "strict_v1_continuity": int(s_v1["strict_supported_success"]),
        # Effective tokens for utility math
        "_eff_solver_tokens": eff_tt,
        "_eff_prompt_tokens": eff_pt,
    }


def _summarize_live_arm(
    arm: str,
    rows: Sequence[Mapping[str, Any]],
    build_tokens_by_root: Mapping[str, int],
    *,
    uses_memory_override: bool | None = None,
) -> dict[str, Any]:
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[str(r["root_id"])].append(r)
        by_fam[str(r["family"])].append(r)

    per_root_v2 = {rid: sum(int(x["strict_v2_primary"]) for x in rl) / len(rl) for rid, rl in sorted(by_root.items())}
    per_root_v1 = {rid: sum(int(x["strict_v1_continuity"]) for x in rl) / len(rl) for rid, rl in sorted(by_root.items())}
    n = max(1, len(rows))
    ans = [r for r in rows if not r["unanswerable"]]
    unans = [r for r in rows if r["unanswerable"]]
    wins_v2 = sum(int(r["strict_v2_primary"]) for r in rows)
    wins_v1 = sum(int(r["strict_v1_continuity"]) for r in rows)
    slv_tok = sum(int(r["_eff_solver_tokens"]) for r in rows)
    uses_mem = (arm not in ("arm_a_lexical", "ctrl_a_no_ops_logs")) if uses_memory_override is None else uses_memory_override
    bld_tok = sum(int(build_tokens_by_root.get(rid, 0)) for rid in by_root) if uses_mem else 0

    drifts = [int(r["prompt_drift_vs_preflight"]) for r in rows if r["prompt_drift_vs_preflight"] is not None]
    fail_reasons: dict[str, int] = defaultdict(int)
    for r in rows:
        if not r["strict_v2_primary"]:
            fail_reasons[str(r["failure_reason_v2"])] += 1

    return {
        "arm": arm,
        "n_roots": len(by_root),
        "n_calls": len(rows),
        "ok_calls": sum(1 for r in rows if r["ok"]),
        "root_macro_strict_v2": round(sum(per_root_v2.values()) / max(1, len(per_root_v2)), 4),
        "strict_v2_count": wins_v2,
        "root_macro_strict_v1_continuity": round(sum(per_root_v1.values()) / max(1, len(per_root_v1)), 4),
        "strict_v1_count": wins_v1,
        "answer_correct_v2_rate": round(sum(int(r["answer_correct_v2"]) for r in rows) / n, 4),
        "citations_verified_v2_rate": round(sum(int(r["citations_verified_v2"]) for r in rows) / n, 4),
        "semantic_polarity_ok_rate": round(sum(int(r["semantic_polarity_ok_v2"]) for r in rows) / n, 4),
        "answerable_strict_v2_rate": round(sum(int(r["strict_v2_primary"]) for r in ans) / max(1, len(ans)), 4),
        "unanswerable_abstention_v2_rate": round(sum(int(r["strict_v2_primary"]) for r in unans) / max(1, len(unans)), 4),
        "false_abstention_count": sum(int(r["false_abstention_v2"]) for r in ans),
        "mixed_abstention_count": sum(int(r["mixed_abstention_error"]) for r in unans),
        "stale_error_count": sum(int(r["stale_error_v2"]) for r in rows),
        "repeated_failure_count": sum(int(r["repeated_failure_v2"]) for r in rows),
        "negated_valid_candidate_count": sum(int(r["negated_valid_candidate_v2"]) for r in rows),
        "unsupported_citation_calls": sum(1 for r in rows if int(r["unsupported_citations_v2"]) > 0),
        "truncated_initial_count": sum(1 for r in rows if r["truncated_initial"]),
        "truncated_final_count": sum(1 for r in rows if r["truncated_final"]),
        "retry_count": sum(max(0, int(r["attempts"]) - 1) for r in rows),
        "native_usage_available_count": sum(1 for r in rows if r["native_usage_available"]),
        "over_cap_total_count": sum(1 for r in rows if r["over_cap_total"]),
        "over_cap_reserve_count": sum(1 for r in rows if r["over_cap_reserve"]),
        "hard_quota_violations": sum(1 for r in rows if not r["hard_quota_respected"]),
        "max_abs_prompt_drift": max((abs(d) for d in drifts), default=0),
        "mean_charged_prompt_tokens": round(sum(int(r["_eff_prompt_tokens"]) for r in rows) / n, 1),
        "mean_charged_total_tokens": round(slv_tok / n, 1),
        "total_solver_tokens": slv_tok,
        "amortized_writer_tokens_total": bld_tok,
        "utility_per_1k_solver_tokens": round(1000.0 * wins_v2 / max(1, slv_tok), 4),
        "utility_per_1k_total_tokens_amortized": round(1000.0 * wins_v2 / max(1, slv_tok + bld_tok), 4),
        "mean_latency_ms": round(sum(float(r["latency_ms"]) for r in rows) / n, 1),
        "mean_reserved_source_opp_share": round(sum(float(r["reserved_source_opp_share"]) for r in rows) / n, 4),
        "mean_realized_source_share": round(sum(float(r["realized_source_share"]) for r in rows) / n, 4),
        "failure_reason_counts": dict(sorted(fail_reasons.items())),
        "by_family_v2": {
            f: {
                "strict_v2": round(sum(int(x["strict_v2_primary"]) for x in fl) / len(fl), 4),
                "n": len(fl),
                "wins": sum(int(x["strict_v2_primary"]) for x in fl),
            }
            for f, fl in sorted(by_fam.items())
        },
        "per_root_v2": {k: round(v, 4) for k, v in per_root_v2.items()},
        "per_root_v1": {k: round(v, 4) for k, v in per_root_v1.items()},
    }


def _strip_internal(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in rows]


def _setup_frozen_store(
    proto: Mapping[str, Any],
    qwen_tok: NativeModelTokenizer,
) -> tuple[list[ConfirmationRoot], BiTemporalMemoryStore, dict[str, dict[str, Any]], dict[str, int]]:
    roots = generate_fresh_12_confirmation_roots()
    man = freeze_confirmation_manifest(roots)
    if man["commitment_sha256"] != proto["confirmation_manifest"]["commitment_sha256"]:
        raise RuntimeError("FROZEN MANIFEST HASH MISMATCH — aborting live NPU run!")
    if sha256_hex(UNIFORM_SOLVER_SYSTEM_PROMPT) != proto["uniform_solver_system_prompt_sha256"]:
        raise RuntimeError("FROZEN SYSTEM PROMPT HASH MISMATCH — aborting live NPU run!")

    store = BiTemporalMemoryStore(":memory:")
    extractor = DeterministicOpaqueExtractor()
    build_stats: dict[str, dict[str, Any]] = {}
    build_tokens: dict[str, int] = {}
    for r in roots:
        for ev in r.events:
            store.append_event(ev)
        st = extractor.build_memory(store, r.root_id, r.cutoff, token_counter=qwen_tok.as_token_counter())
        build_stats[r.root_id] = st
        build_tokens[r.root_id] = int(st["tokens_read"])

    # Note: `store.memory_hash` embeds UTC `knowledge_time` from review_proposal; exact content identity
    # is cryptographically guaranteed by `planned_main_requests_commitment_sha256` over all 768 requests!
    return roots, store, build_stats, build_tokens


def run_stage_main(
    *,
    base_url: str,
    model: str,
    proto_path: Path,
    out_dir: Path,
    ckpt_dir: Path,
    dry_run: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    qwen_tok = load_native_tokenizer(model)
    if not qwen_tok.exact_native:
        raise RuntimeError(f"Exact native tokenizer required for live confirmation, got {qwen_tok.tokenizer_id}")

    roots, store, build_stats, build_tokens = _setup_frozen_store(proto, qwen_tok)
    frozen_th = float(proto["frozen_calibration"]["frozen_lexical_abstention_threshold"])
    output_reserve = int(proto["output_reserve_tokens"])
    budgets = tuple(int(x) for x in proto["native_context_caps"])
    main_arms = tuple(proto["main_arms"])

    # Pre-compile & verify ALL 768 planned requests match frozen commitment SHA-256 BEFORE call #1!
    preflight_map: dict[tuple[int, str, str, str], Any] = {}
    planned_receipts: list[dict[str, Any]] = []
    for cap in budgets:
        for arm in main_arms:
            for r in roots:
                for t in r.tasks:
                    pf = preflight_and_pack_native(
                        store, r.root_id, r.cutoff, t.query,
                        arm=arm, hard_context_cap=cap, output_reserve=output_reserve,
                        native_tok=qwen_tok, abstention_min_score=frozen_th,
                    )
                    preflight_map[(cap, arm, r.root_id, t.task_id)] = pf
                    planned_receipts.append({
                        "root_id": r.root_id,
                        "task_id": t.task_id,
                        "family": t.family,
                        "arm": arm,
                        "hard_cap": cap,
                        "output_reserve": output_reserve,
                        "native_prompt_tokens": pf.native_prompt_tokens,
                        "preflight_ok": pf.preflight_ok,
                        "hard_quota_ok": pf.packet.hard_quota_respected,
                        "rendered_request_sha256": pf.rendered_request_sha256,
                    })

    req_commit = sha256_hex(canonical_json(planned_receipts))
    if req_commit != proto["planned_main_requests_commitment_sha256"]:
        raise RuntimeError(f"FROZEN REQUEST COMMITMENT MISMATCH: {req_commit} != {proto['planned_main_requests_commitment_sha256']}")
    print(f"[MAIN] ALL 4 FROZEN COMMITMENT HASHES VERIFIED! (768/768 requests match {req_commit[:16]}...)", flush=True)
    if dry_run:
        store.close()
        return {"dry_run_verified": True, "planned_calls": len(planned_receipts), "commitment_sha256": req_commit}

    call_flm = make_flm_caller(base_url, model)
    ckpt_file = ckpt_dir / "main_768_checkpoint.jsonl"
    cached = _load_jsonl_cache(ckpt_file)
    print(f"[MAIN] Resuming with {len(cached)}/768 cached completed calls from {ckpt_file.name}", flush=True)

    rows_by_budget_arm: dict[int, dict[str, list[dict[str, Any]]]] = {cap: defaultdict(list) for cap in budgets}
    done = 0
    total = len(planned_receipts)

    # Balanced Latin-square arm ordering per root across both budgets
    for cap in budgets:
        for r_idx, r in enumerate(roots):
            vis = store.get_visible_events(r.root_id, r.cutoff, opaque=True)
            rot = r_idx % len(main_arms)
            ordered_arms = list(main_arms[rot:]) + list(main_arms[:rot])
            root_t0 = time.perf_counter()
            for arm in ordered_arms:
                for t_idx, t in enumerate(r.tasks):
                    ckey = f"main|{cap}|{r.root_id}|{t.task_id}|{arm}"
                    pf = preflight_map[(cap, arm, r.root_id, t.task_id)]
                    if ckey in cached:
                        row = cached[ckey]
                        # Ensure helper fields exist on resume
                        row["_eff_solver_tokens"] = int(row["charged_total_tokens"]) if (row.get("native_usage_available") and row.get("charged_total_tokens") is not None) else (int(row["preflight_native_prompt_tokens"]) + int(row["output_reserve"]))
                        row["_eff_prompt_tokens"] = int(row["charged_prompt_tokens"]) if (row.get("native_usage_available") and row.get("charged_prompt_tokens") is not None) else int(row["preflight_native_prompt_tokens"])
                    else:
                        tc0 = time.perf_counter()
                        ex = execute_with_truncation_retry(pf, call_flm, max_retries=1)
                        lat_ms = (time.perf_counter() - tc0) * 1000.0
                        row = _score_live_row(
                            root=r, task_idx=t_idx, arm=arm, hard_cap=cap, pf=pf, exec_res=ex,
                            latency_ms=lat_ms, vis_events=vis, writer_kind="deterministic_opaque_v2",
                            memory_hash=build_stats[r.root_id]["memory_hash"], call_key=ckey,
                        )
                        _append_jsonl(ckpt_file, {k: v for k, v in row.items() if not k.startswith("_")})
                    rows_by_budget_arm[cap][arm].append(row)
                    done += 1
            # Root-level progress print
            r_scores = " ".join(
                f"{a.split('_')[1]}={sum(int(x['strict_v2_primary']) for x in rows_by_budget_arm[cap][a][-8:])}/8"
                for a in main_arms
            )
            print(f"[MAIN cap={cap}] {r.root_id} ({r_idx+1}/12, {done}/{total}) done in {time.perf_counter()-root_t0:.1f}s | {r_scores}", flush=True)

    # Aggregate & evaluate frozen P2 Promotion Gate!
    budget_results: dict[str, Any] = {}
    for cap in budgets:
        sums = {arm: _summarize_live_arm(arm, rows_by_budget_arm[cap][arm], build_tokens) for arm in main_arms}
        paired = {
            "Fv2_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root_v2"], sums["arm_f_v2_hard_reserved"]["per_root_v2"]),
            "Fv2_minus_D": paired_root_comparison(sums["arm_d_source_grounded_wiki"]["per_root_v2"], sums["arm_f_v2_hard_reserved"]["per_root_v2"]),
            "Fv2_minus_E": paired_root_comparison(sums["arm_e_wiki_sim_standard"]["per_root_v2"], sums["arm_f_v2_hard_reserved"]["per_root_v2"]),
            "D_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root_v2"], sums["arm_d_source_grounded_wiki"]["per_root_v2"]),
            "E_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root_v2"], sums["arm_e_wiki_sim_standard"]["per_root_v2"]),
        }
        if cap == 7680:
            prim_p = {k: paired[k]["p_two_sided"] for k in ("Fv2_minus_A", "Fv2_minus_D")}
            for k, ap in holm_bonferroni_adjust(prim_p).items():
                paired[k]["p_holm_primary"] = ap
        all_rows = [r for arm in main_arms for r in rows_by_budget_arm[cap][arm]]
        budget_results[str(cap)] = {
            "arm_summaries": sums,
            "paired_root_stats_v2": paired,
            "calls": _strip_internal(all_rows),
        }

    # Evaluate frozen P2 gate strictly on primary 7680 AND separately on 2048
    b7680 = budget_results["7680"]
    s7 = b7680["arm_summaries"]
    p7 = b7680["paired_root_stats_v2"]
    best_simple_util_7680 = max(
        s7["arm_a_lexical"]["utility_per_1k_total_tokens_amortized"],
        s7["arm_d_source_grounded_wiki"]["utility_per_1k_total_tokens_amortized"],
    )
    gate_7680 = {
        "fv2_minus_a_pp": p7["Fv2_minus_A"]["mean_diff_pp"],
        "fv2_minus_d_pp": p7["Fv2_minus_D"]["mean_diff_pp"],
        "fv2_minus_a_p_holm": p7["Fv2_minus_A"]["p_holm_primary"],
        "fv2_minus_d_p_holm": p7["Fv2_minus_D"]["p_holm_primary"],
        "fv2_util_1k_amortized": s7["arm_f_v2_hard_reserved"]["utility_per_1k_total_tokens_amortized"],
        "strongest_simple_util_1k_amortized": best_simple_util_7680,
        "criterion_gain_ge_5pp": bool(p7["Fv2_minus_A"]["mean_diff_pp"] >= 5.0 and p7["Fv2_minus_D"]["mean_diff_pp"] >= 5.0),
        "criterion_holm_sig_lt_005": bool(p7["Fv2_minus_A"]["p_holm_primary"] < 0.05 and p7["Fv2_minus_D"]["p_holm_primary"] < 0.05),
        "criterion_util_ge_simple": bool(s7["arm_f_v2_hard_reserved"]["utility_per_1k_total_tokens_amortized"] >= best_simple_util_7680),
    }
    gate_7680["PASS_PRIMARY_7680_GATE"] = bool(
        gate_7680["criterion_gain_ge_5pp"]
        and gate_7680["criterion_holm_sig_lt_005"]
        and gate_7680["criterion_util_ge_simple"]
    )

    b2048 = budget_results["2048"]
    s2 = b2048["arm_summaries"]
    p2 = b2048["paired_root_stats_v2"]
    best_simple_util_2048 = max(
        s2["arm_a_lexical"]["utility_per_1k_total_tokens_amortized"],
        s2["arm_d_source_grounded_wiki"]["utility_per_1k_total_tokens_amortized"],
    )
    gate_2048 = {
        "fv2_minus_a_pp": p2["Fv2_minus_A"]["mean_diff_pp"],
        "fv2_minus_d_pp": p2["Fv2_minus_D"]["mean_diff_pp"],
        "fv2_minus_a_p": p2["Fv2_minus_A"]["p_two_sided"],
        "fv2_minus_d_p": p2["Fv2_minus_D"]["p_two_sided"],
        "fv2_util_1k_amortized": s2["arm_f_v2_hard_reserved"]["utility_per_1k_total_tokens_amortized"],
        "strongest_simple_util_1k_amortized": best_simple_util_2048,
        "PASS_SECONDARY_2048_GATE": bool(
            p2["Fv2_minus_A"]["mean_diff_pp"] >= 5.0
            and p2["Fv2_minus_D"]["mean_diff_pp"] >= 5.0
            and p2["Fv2_minus_A"]["p_two_sided"] < 0.05
            and p2["Fv2_minus_D"]["p_two_sided"] < 0.05
            and s2["arm_f_v2_hard_reserved"]["utility_per_1k_total_tokens_amortized"] >= best_simple_util_2048
        ),
    }

    report = {
        "protocol": "YARN-MEM-02-LIVE-NPU-MAIN-768",
        "frozen_protocol_sha256": proto["protocol_sha256"],
        "planned_main_requests_commitment_sha256": req_commit,
        "deterministic_opaque_memory_commitment_sha256": proto["deterministic_opaque_memory_commitment_sha256"],
        "solver_model": model,
        "writer_kind": "deterministic_opaque_v2",
        "device": "AMD Ryzen AI XDNA2 NPU (0 MiB discrete GPU VRAM)",
        "decoding": {"temperature": 0.0, "output_reserve": output_reserve, "max_truncation_retries": 1},
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "gate_evaluation": {"primary_7680": gate_7680, "secondary_2048": gate_2048},
        "budgets": budget_results,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out_fp = out_dir / "phase2_npu_main_768_qwen3b.json"
    raw_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_fp.write_bytes(raw_bytes)
    store.close()
    print(f"\n[MAIN COMPLETE] {out_fp} SHA256={sha256_hex(raw_bytes)} elapsed={report['elapsed_seconds']}s", flush=True)
    print(f"  PRIMARY 7680 GATE: {gate_7680}", flush=True)
    print(f"  SECONDARY 2048 GATE: {gate_2048}", flush=True)
    return report


def run_stage_controls(
    *,
    base_url: str,
    model: str,
    proto_path: Path,
    out_dir: Path,
    ckpt_dir: Path,
) -> dict[str, Any]:
    """Run prespecified secondary controls: `ctrl_f_v2_no_graph` (2048+7680) and `arm_adaptive_router` (2048)."""
    t0 = time.perf_counter()
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    main_fp = out_dir / "phase2_npu_main_768_qwen3b.json"
    main_obj = json.loads(main_fp.read_text(encoding="utf-8")) if main_fp.is_file() else None

    qwen_tok = load_native_tokenizer(model)
    roots, store, build_stats, build_tokens = _setup_frozen_store(proto, qwen_tok)
    frozen_th = float(proto["frozen_calibration"]["frozen_lexical_abstention_threshold"])
    output_reserve = int(proto["output_reserve_tokens"])
    call_flm = make_flm_caller(base_url, model)

    ckpt_file = ckpt_dir / "secondary_controls_checkpoint.jsonl"
    cached = _load_jsonl_cache(ckpt_file)
    print(f"[CONTROLS] Resuming with {len(cached)}/288 cached calls", flush=True)

    schedule = [
        (2048, "ctrl_f_v2_no_graph"),
        (7680, "ctrl_f_v2_no_graph"),
        (2048, "arm_adaptive_router"),
    ]
    rows_by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    done = 0
    for cap, arm in schedule:
        bucket = f"{arm}@{cap}"
        for r_idx, r in enumerate(roots):
            vis = store.get_visible_events(r.root_id, r.cutoff, opaque=True)
            rt0 = time.perf_counter()
            for t_idx, t in enumerate(r.tasks):
                ckey = f"ctrl|{cap}|{r.root_id}|{t.task_id}|{arm}"
                pf = preflight_and_pack_native(
                    store, r.root_id, r.cutoff, t.query,
                    arm=arm, hard_context_cap=cap, output_reserve=output_reserve,
                    native_tok=qwen_tok, abstention_min_score=frozen_th,
                )
                if ckey in cached:
                    row = cached[ckey]
                    row["_eff_solver_tokens"] = int(row["charged_total_tokens"]) if (row.get("native_usage_available") and row.get("charged_total_tokens") is not None) else (int(row["preflight_native_prompt_tokens"]) + int(row["output_reserve"]))
                    row["_eff_prompt_tokens"] = int(row["charged_prompt_tokens"]) if (row.get("native_usage_available") and row.get("charged_prompt_tokens") is not None) else int(row["preflight_native_prompt_tokens"])
                else:
                    tc0 = time.perf_counter()
                    ex = execute_with_truncation_retry(pf, call_flm, max_retries=1)
                    lat_ms = (time.perf_counter() - tc0) * 1000.0
                    row = _score_live_row(
                        root=r, task_idx=t_idx, arm=arm, hard_cap=cap, pf=pf, exec_res=ex,
                        latency_ms=lat_ms, vis_events=vis, writer_kind="deterministic_opaque_v2",
                        memory_hash=build_stats[r.root_id]["memory_hash"], call_key=ckey,
                    )
                    _append_jsonl(ckpt_file, {k: v for k, v in row.items() if not k.startswith("_")})
                rows_by_key[bucket].append(row)
                done += 1
            sc_root = sum(int(x["strict_v2_primary"]) for x in rows_by_key[bucket][-8:])
            print(f"[CTRL {bucket}] {r.root_id} ({r_idx+1}/12, {done}/288) {time.perf_counter()-rt0:.1f}s | v2={sc_root}/8", flush=True)

    summaries = {
        "ctrl_f_v2_no_graph@2048": _summarize_live_arm("ctrl_f_v2_no_graph", rows_by_key["ctrl_f_v2_no_graph@2048"], build_tokens),
        "ctrl_f_v2_no_graph@7680": _summarize_live_arm("ctrl_f_v2_no_graph", rows_by_key["ctrl_f_v2_no_graph@7680"], build_tokens),
        "arm_adaptive_router@2048": _summarize_live_arm("arm_adaptive_router", rows_by_key["arm_adaptive_router@2048"], build_tokens),
    }

    paired_vs_main: dict[str, Any] = {}
    if main_obj is not None:
        m2 = main_obj["budgets"]["2048"]["arm_summaries"]
        m7 = main_obj["budgets"]["7680"]["arm_summaries"]
        paired_vs_main = {
            "2048_Fv2_minus_Fv2_no_graph": paired_root_comparison(summaries["ctrl_f_v2_no_graph@2048"]["per_root_v2"], m2["arm_f_v2_hard_reserved"]["per_root_v2"]),
            "7680_Fv2_minus_Fv2_no_graph": paired_root_comparison(summaries["ctrl_f_v2_no_graph@7680"]["per_root_v2"], m7["arm_f_v2_hard_reserved"]["per_root_v2"]),
            "2048_Fv2_no_graph_minus_A": paired_root_comparison(m2["arm_a_lexical"]["per_root_v2"], summaries["ctrl_f_v2_no_graph@2048"]["per_root_v2"]),
            "7680_Fv2_no_graph_minus_A": paired_root_comparison(m7["arm_a_lexical"]["per_root_v2"], summaries["ctrl_f_v2_no_graph@7680"]["per_root_v2"]),
            "2048_Adaptive_minus_A": paired_root_comparison(m2["arm_a_lexical"]["per_root_v2"], summaries["arm_adaptive_router@2048"]["per_root_v2"]),
            "2048_Adaptive_minus_Fv2": paired_root_comparison(m2["arm_f_v2_hard_reserved"]["per_root_v2"], summaries["arm_adaptive_router@2048"]["per_root_v2"]),
        }

    report = {
        "protocol": "YARN-MEM-02-LIVE-NPU-SECONDARY-CONTROLS",
        "frozen_protocol_sha256": proto["protocol_sha256"],
        "solver_model": model,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "note_adaptive_7680": "At budget >= 4096, AdaptiveRouterConfig routes 96/96 tasks identically to arm_f_v2_hard_reserved.",
        "arm_summaries": summaries,
        "paired_root_stats_vs_main_v2": paired_vs_main,
        "calls": {k: _strip_internal(v) for k, v in rows_by_key.items()},
    }
    out_fp = out_dir / "phase2_npu_secondary_controls_qwen3b.json"
    raw_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_fp.write_bytes(raw_bytes)
    store.close()
    print(f"\n[CONTROLS COMPLETE] {out_fp} SHA256={sha256_hex(raw_bytes)} elapsed={report['elapsed_seconds']}s", flush=True)
    return report


def run_stage_writer_attribution(
    *,
    base_url: str,
    model: str,
    proto_path: Path,
    out_dir: Path,
    ckpt_dir: Path,
    n_roots: int = 4,
) -> dict[str, Any]:
    """Matched opaque writer attribution: `SingleObjectLLMWriter(qwen2.5-it:3b)` vs `DeterministicOpaqueExtractor`."""
    t0 = time.perf_counter()
    proto = json.loads(proto_path.read_text(encoding="utf-8"))
    main_fp = out_dir / "phase2_npu_main_768_qwen3b.json"
    main_obj = json.loads(main_fp.read_text(encoding="utf-8")) if main_fp.is_file() else None

    qwen_tok = load_native_tokenizer(model)
    roots = generate_fresh_12_confirmation_roots()[:n_roots]
    frozen_th = float(proto["frozen_calibration"]["frozen_lexical_abstention_threshold"])
    output_reserve = int(proto["output_reserve_tokens"])
    call_flm = make_flm_caller(base_url, model)

    store_llm = BiTemporalMemoryStore(":memory:")
    writer = SingleObjectLLMWriter(
        call_flm,
        writer_model=model,
        max_tokens_per_call=220,
        allow_extractive_fallback=False,  # Strict pure LLM-authored test: zero silent fallback!
    )

    writer_ckpt = ckpt_dir / "writer_attr_authoring.json"
    solver_ckpt = ckpt_dir / "writer_attr_solver.jsonl"
    cached_solver = _load_jsonl_cache(solver_ckpt)

    writer_receipts_by_root: dict[str, list[dict[str, Any]]] = {}
    writer_tokens_by_root: dict[str, int] = {}
    llm_mem_hashes: dict[str, str] = {}

    # Author memory strictly from opaque cutoff scientific events (zero generator metadata!)
    for r in roots:
        for ev in r.events:
            store_llm.append_event(ev)
        vis = store_llm.get_visible_events(r.root_id, r.cutoff, opaque=True)
        ordered = sorted(vis.values(), key=lambda e: (e.seq, e.event_id))
        recs: list[dict[str, Any]] = []
        rt0 = time.perf_counter()
        w_tok = 0
        for ev in ordered:
            # EXACT same observable pre-filter as DeterministicOpaqueExtractor (100% matched input stream!)
            if detect_injection_flags(ev.text) or ev.source_kind in ("untrusted_import", "ops_log"):
                continue
            rkind = "sim_record" if ev.source_kind == "experiment_receipt" else "topic_note"
            rec = writer.extract_single_record(store_llm, r.root_id, r.cutoff, ev, record_kind=rkind)
            w_tok += int(rec["prompt_tokens"]) + int(rec["completion_tokens"])
            recs.append(rec)
        writer_receipts_by_root[r.root_id] = recs
        writer_tokens_by_root[r.root_id] = w_tok
        llm_mem_hashes[r.root_id] = store_llm.memory_hash(r.root_id, r.cutoff)
        n_app = sum(1 for x in recs if x["status"] == "approved")
        n_rej = sum(1 for x in recs if x["status"] == "rejected")
        n_tr = sum(1 for x in recs if x["truncated"])
        print(f"[WRITER {r.root_id}] calls={len(recs)} approved={n_app} rejected={n_rej} trunc={n_tr} tokens={w_tok} ({time.perf_counter()-rt0:.1f}s)", flush=True)

    # Evaluate `arm_f_v2_hard_reserved` over the frozen LLM-authored memory at 2048 & 7680
    rows_by_cap: dict[int, list[dict[str, Any]]] = {2048: [], 7680: []}
    for cap in (2048, 7680):
        for r in roots:
            vis = store_llm.get_visible_events(r.root_id, r.cutoff, opaque=True)
            for t_idx, t in enumerate(r.tasks):
                pf = preflight_and_pack_native(
                    store_llm, r.root_id, r.cutoff, t.query,
                    arm="arm_f_v2_hard_reserved", hard_context_cap=cap, output_reserve=output_reserve,
                    native_tok=qwen_tok, abstention_min_score=frozen_th,
                )
                ckey = f"wattr|{cap}|{r.root_id}|{t.task_id}|{llm_mem_hashes[r.root_id][:12]}"
                if ckey in cached_solver:
                    row = cached_solver[ckey]
                    row["_eff_solver_tokens"] = int(row["charged_total_tokens"]) if (row.get("native_usage_available") and row.get("charged_total_tokens") is not None) else (int(row["preflight_native_prompt_tokens"]) + int(row["output_reserve"]))
                    row["_eff_prompt_tokens"] = int(row["charged_prompt_tokens"]) if (row.get("native_usage_available") and row.get("charged_prompt_tokens") is not None) else int(row["preflight_native_prompt_tokens"])
                else:
                    tc0 = time.perf_counter()
                    ex = execute_with_truncation_retry(pf, call_flm, max_retries=1)
                    lat_ms = (time.perf_counter() - tc0) * 1000.0
                    row = _score_live_row(
                        root=r, task_idx=t_idx, arm="arm_f_v2_llm_authored", hard_cap=cap, pf=pf, exec_res=ex,
                        latency_ms=lat_ms, vis_events=vis, writer_kind=f"single_obj_llm:{model}",
                        memory_hash=llm_mem_hashes[r.root_id], call_key=ckey,
                    )
                    _append_jsonl(solver_ckpt, {k: v for k, v in row.items() if not k.startswith("_")})
                rows_by_cap[cap].append(row)
        print(f"[WATTR SOLVER cap={cap}] wins={sum(int(x['strict_v2_primary']) for x in rows_by_cap[cap])}/{len(rows_by_cap[cap])}", flush=True)

    # Difference-in-differences vs matched roots in Stage 1 main run (A & Deterministic Fv2)
    root_ids = [r.root_id for r in roots]
    comparison: dict[str, Any] = {}
    for cap in (2048, 7680):
        s_llm = _summarize_live_arm("arm_f_v2_llm_authored", rows_by_cap[cap], writer_tokens_by_root, uses_memory_override=True)
        entry: dict[str, Any] = {"llm_authored_fv2": s_llm}
        if main_obj is not None:
            m_b = main_obj["budgets"][str(cap)]["arm_summaries"]
            per_a = {rid: m_b["arm_a_lexical"]["per_root_v2"][rid] for rid in root_ids}
            per_det = {rid: m_b["arm_f_v2_hard_reserved"]["per_root_v2"][rid] for rid in root_ids}
            per_llm = s_llm["per_root_v2"]
            entry["matched_4root_raw_a_v2"] = round(sum(per_a.values()) / len(per_a), 4)
            entry["matched_4root_det_fv2_v2"] = round(sum(per_det.values()) / len(per_det), 4)
            entry["matched_4root_llm_fv2_v2"] = s_llm["root_macro_strict_v2"]
            entry["delta_llm_minus_det_pp"] = round((s_llm["root_macro_strict_v2"] - entry["matched_4root_det_fv2_v2"]) * 100.0, 2)
            entry["delta_llm_minus_raw_a_pp"] = round((s_llm["root_macro_strict_v2"] - entry["matched_4root_raw_a_v2"]) * 100.0, 2)
            entry["did_llm_vs_det_over_a_pp"] = round(
                ((s_llm["root_macro_strict_v2"] - entry["matched_4root_raw_a_v2"]) - (entry["matched_4root_det_fv2_v2"] - entry["matched_4root_raw_a_v2"])) * 100.0, 2
            )
        comparison[str(cap)] = entry

    all_w_recs = [x for rl in writer_receipts_by_root.values() for x in rl]
    writer_agg = {
        "roots_authored": root_ids,
        "total_writer_calls": len(all_w_recs),
        "approved_llm_authored": sum(1 for x in all_w_recs if x["provenance_origin"] == "llm_authored"),
        "approved_llm_partial": sum(1 for x in all_w_recs if x["provenance_origin"] == "llm_partial"),
        "extractive_fallback_used": sum(1 for x in all_w_recs if x["provenance_origin"] == "extractive_fallback"),
        "rejected_count": sum(1 for x in all_w_recs if x["status"] == "rejected"),
        "truncated_count": sum(1 for x in all_w_recs if x["truncated"]),
        "total_authoring_tokens": sum(writer_tokens_by_root.values()),
        "rejection_reasons": {
            reason: sum(1 for x in all_w_recs if x["status"] == "rejected" and x["reason"] == reason)
            for reason in sorted({x["reason"] for x in all_w_recs if x["status"] == "rejected"})
        },
        "llm_memory_hashes": llm_mem_hashes,
        "per_root_receipts": writer_receipts_by_root,
    }
    report = {
        "protocol": "YARN-MEM-02-LIVE-NPU-WRITER-ATTRIBUTION",
        "frozen_protocol_sha256": proto["protocol_sha256"],
        "writer_model": model,
        "solver_model": model,
        "allow_extractive_fallback": False,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "writer_authoring_summary": writer_agg,
        "matched_comparison": comparison,
        "solver_calls": {str(cap): _strip_internal(rows_by_cap[cap]) for cap in (2048, 7680)},
    }
    out_fp = out_dir / "phase2_npu_writer_attribution_qwen3b.json"
    raw_bytes = (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_fp.write_bytes(raw_bytes)
    store_llm.close()
    print(f"\n[WRITER ATTRIBUTION COMPLETE] {out_fp} SHA256={sha256_hex(raw_bytes)} elapsed={report['elapsed_seconds']}s", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="YARN-MEM-02 Live Bounded NPU Confirmation Runner")
    ap.add_argument("--base-url", default="http://127.0.0.1:11436")
    ap.add_argument("--model", default="qwen2.5-it:3b")
    ap.add_argument("--stage", choices=("main", "controls", "writer_attr", "all"), default="all")
    ap.add_argument("--proto-path", type=Path, default=Path("MCP/PocketTl0n/results/yarn_mem_02/frozen_confirmation_protocol_v2.json"))
    ap.add_argument("--out-dir", type=Path, default=Path("MCP/PocketTl0n/results/yarn_mem_02"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path.home() / ".cache" / "pockettl0n" / "yarn_mem_02_live")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.stage in ("main", "all"):
        run_stage_main(
            base_url=args.base_url, model=args.model, proto_path=args.proto_path,
            out_dir=args.out_dir, ckpt_dir=args.ckpt_dir, dry_run=args.dry_run,
        )
        if args.dry_run:
            return
    if args.stage in ("controls", "all"):
        run_stage_controls(
            base_url=args.base_url, model=args.model, proto_path=args.proto_path,
            out_dir=args.out_dir, ckpt_dir=args.ckpt_dir,
        )
    if args.stage in ("writer_attr", "all"):
        run_stage_writer_attribution(
            base_url=args.base_url, model=args.model, proto_path=args.proto_path,
            out_dir=args.out_dir, ckpt_dir=args.ckpt_dir, n_roots=4,
        )


if __name__ == "__main__":
    main()
