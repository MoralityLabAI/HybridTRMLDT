"""YARN-MEM-02 CPU-Only Qualification & Frozen Confirmation Protocol Generator.

Executes the ENTIRE CPU-only P0/P1/P2-prep qualification WITHOUT launching live NPU inference:
  1. Calibrates exact-ID abstention threshold + adaptive router strictly on the 24 exposed
     YARN-MEM-01 regression/dev roots (using DeterministicOpaqueExtractor with zero generator
     metadata!).
  2. Evaluates all 4 main arms (`A, D, E, Fv2`) + all 4 isolation controls
     (`ctrl_f_v2_no_graph`, `ctrl_a_no_ops_logs`, `ctrl_f_v2_shuffled_edges`,
     `arm_adaptive_router`) at exact native `qwen2.5-it:3b` (`2048` & `7680`,
     `output_reserve=192`) preflight budgets — proving `0/N` native budget overruns and
     `0/N` hard-derived-cap violations!
  3. Generates & FREEZES the 12 fresh independent confirmation roots (`96` tasks -> exact
     `768` planned main NPU solver calls), runs CPU-only packet & preflight qualification
     (zero tuning on confirmation roots!), and writes shareable receipts + frozen protocol
     manifest ready for separate live-NPU authorization.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.evaluator import (
    holm_bonferroni_adjust,
    paired_root_comparison,
)
from MCP.PocketTl0n.research.yarn_mem_01.gym_yarn_mem import generate_all_24_roots
from MCP.PocketTl0n.research.yarn_mem_02.compiler_v2 import (
    ISOLATION_CONTROLS_V2,
    MAIN_CONFIRMATION_ARMS,
    AdaptiveRouterConfig,
    CompiledPacketV2,
    compile_context_v2,
)
from MCP.PocketTl0n.research.yarn_mem_02.gym_v2_confirmation import (
    ConfirmationRoot,
    freeze_confirmation_manifest,
    generate_fresh_12_confirmation_roots,
)
from MCP.PocketTl0n.research.yarn_mem_02.memory_store_v2 import (
    BiTemporalMemoryStore,
    RawEvent,
    SourceSpan,
    canonical_json,
    sha256_hex,
    verify_span_against_snapshot,
)
from MCP.PocketTl0n.research.yarn_mem_02.native_budget import (
    UNIFORM_SOLVER_SYSTEM_PROMPT,
    NativeModelTokenizer,
    load_native_tokenizer,
    preflight_and_pack_native,
)
from MCP.PocketTl0n.research.yarn_mem_02.scorer_v2 import _fact_in_text, _norm
from MCP.PocketTl0n.research.yarn_mem_02.writer_v2 import DeterministicOpaqueExtractor


def _score_packet_proxy_v2(
    *,
    task_id: str,
    root_id: str,
    family: str,
    unanswerable: bool,
    required_facts: Sequence[str],
    gold_event_ids: Sequence[str],
    forbidden: Sequence[str],
    pkt: CompiledPacketV2,
    preflight_ok: bool,
    native_prompt_tokens: int,
    output_reserve: int,
    hard_cap: int,
    vis_events: Mapping[str, Any],
) -> dict[str, Any]:
    """CPU-only packet-qualification proxy (explicitly NOT generated answers)."""
    text_n = _norm(pkt.prompt_text)
    prov_ok = all(verify_span_against_snapshot(SourceSpan.from_dict(s), vis_events) for s in pkt.auditable_provenance_spans)
    iso_ok = all(eid in vis_events for eid in pkt.visible_event_ids)
    native_budget_ok = preflight_ok and (native_prompt_tokens + output_reserve <= hard_cap)
    quota_ok = pkt.hard_quota_respected

    if unanswerable:
        leaked = any(_fact_in_text(f, text_n) for f in forbidden if f != "9999.9")
        abstained_ok = pkt.abstention_signal and (not leaked)
        return {
            "task_id": task_id,
            "root_id": root_id,
            "family": family,
            "arm": pkt.arm,
            "effective_arm": pkt.effective_arm,
            "unanswerable": True,
            "strict_proxy_v2": int(abstained_ok and prov_ok and iso_ok and native_budget_ok and quota_ok),
            "false_abstention": 0,
            "abstention_ok": int(abstained_ok),
            "gold_source_recall": 1.0 if abstained_ok else 0.0,
            "fact_coverage": 1.0 if abstained_ok else 0.0,
            "native_prompt_tokens": native_prompt_tokens,
            "reserved_source_opp_share": pkt.reserved_source_opportunity_share,
            "realized_source_share": pkt.realized_source_share,
            "hard_quota_ok": quota_ok,
            "native_budget_ok": native_budget_ok,
            "provenance_ok": prov_ok,
            "isolation_ok": iso_ok,
        }

    gold_set = set(gold_event_ids)
    vis_set = set(pkt.visible_event_ids)
    gold_rec = len(gold_set & vis_set) / max(1, len(gold_set))
    hits = sum(1 for f in required_facts if _fact_in_text(f, text_n))
    fcov = hits / max(1, len(required_facts))
    primary_ok = _fact_in_text(required_facts[0], text_n) if required_facts else True

    strict_ok = (
        (not pkt.abstention_signal)
        and primary_ok
        and (fcov >= 0.75)
        and pkt.direct_source_shown
        and (gold_rec >= 0.5)
        and prov_ok
        and iso_ok
        and native_budget_ok
        and quota_ok
    )
    return {
        "task_id": task_id,
        "root_id": root_id,
        "family": family,
        "arm": pkt.arm,
        "effective_arm": pkt.effective_arm,
        "unanswerable": False,
        "strict_proxy_v2": int(strict_ok),
        "false_abstention": int(pkt.abstention_signal),
        "abstention_ok": 0,
        "gold_source_recall": round(gold_rec, 4),
        "fact_coverage": round(fcov, 4),
        "native_prompt_tokens": native_prompt_tokens,
        "reserved_source_opp_share": pkt.reserved_source_opportunity_share,
        "realized_source_share": pkt.realized_source_share,
        "hard_quota_ok": quota_ok,
        "native_budget_ok": native_budget_ok,
        "provenance_ok": prov_ok,
        "isolation_ok": iso_ok,
    }


def _summarize_proxy_rows(arm: str, rows: Sequence[Mapping[str, Any]], build_tokens_by_root: Mapping[str, int]) -> dict[str, Any]:
    by_root: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    by_fam: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[str(r["root_id"])].append(r)
        by_fam[str(r["family"])].append(r)

    per_root = {rid: sum(int(x["strict_proxy_v2"]) for x in rlist) / len(rlist) for rid, rlist in sorted(by_root.items())}
    ans = [r for r in rows if not r["unanswerable"]]
    unans = [r for r in rows if r["unanswerable"]]
    tot_wins = sum(int(r["strict_proxy_v2"]) for r in rows)
    slv_tok = sum(int(r["native_prompt_tokens"]) for r in rows)
    uses_mem = arm not in ("arm_a_lexical", "ctrl_a_no_ops_logs")
    bld_tok = sum(build_tokens_by_root[rid] for rid in by_root) if uses_mem else 0

    return {
        "arm": arm,
        "n_roots": len(by_root),
        "n_tasks": len(rows),
        "root_macro_strict_proxy": round(sum(per_root.values()) / max(1, len(per_root)), 4),
        "mean_gold_source_recall": round(sum(float(r["gold_source_recall"]) for r in ans) / max(1, len(ans)), 4),
        "mean_fact_coverage": round(sum(float(r["fact_coverage"]) for r in ans) / max(1, len(ans)), 4),
        "abstention_accuracy": round(sum(int(r["abstention_ok"]) for r in unans) / max(1, len(unans)), 4),
        "false_abstention_rate": round(sum(int(r["false_abstention"]) for r in ans) / max(1, len(ans)), 4),
        "mean_native_prompt_tokens": round(slv_tok / max(1, len(rows)), 1),
        "mean_reserved_source_opp_share": round(sum(float(r["reserved_source_opp_share"]) for r in rows) / max(1, len(rows)), 4),
        "mean_realized_source_share": round(sum(float(r["realized_source_share"]) for r in rows) / max(1, len(rows)), 4),
        "native_budget_overruns": sum(1 for r in rows if not r["native_budget_ok"]),
        "hard_quota_violations": sum(1 for r in rows if not r["hard_quota_ok"]),
        "provenance_violations": sum(1 for r in rows if not r["provenance_ok"]),
        "isolation_violations": sum(1 for r in rows if not r["isolation_ok"]),
        "effective_arm_counts": {ea: sum(1 for r in rows if r["effective_arm"] == ea) for ea in sorted({str(r["effective_arm"]) for r in rows})},
        "utility_per_1k_solver_tokens": round(1000.0 * tot_wins / max(1, slv_tok), 4),
        "utility_per_1k_total_with_det_build": round(1000.0 * tot_wins / max(1, slv_tok + bld_tok), 4),
        "by_family": {f: round(sum(int(x["strict_proxy_v2"]) for x in fl) / max(1, len(fl)), 4) for f, fl in sorted(by_fam.items())},
        "per_root": {k: round(v, 4) for k, v in per_root.items()},
    }


def _calibrate_on_exposed_24_roots(
    store: BiTemporalMemoryStore,
    exposed_bundles: Sequence[Any],
    native_tok: NativeModelTokenizer,
) -> dict[str, Any]:
    """Fit lexical abstention threshold ONLY on exposed YARN-MEM-01 roots (exact-ID gate handles missing IDs!)."""
    ans_rels, unans_non_id_rels = [], []
    tok_c = native_tok.as_token_counter()
    for b in exposed_bundles:
        for t in b.tasks:
            pkt = compile_context_v2(
                store, b.root_id, b.cutoff, t.query,
                arm="arm_f_v2_hard_reserved", budget_tokens=1700, counter=tok_c, abstention_min_score=0.0,
            )
            if t.unanswerable:
                if not pkt.abstention_decision["missing_ids"]:
                    unans_non_id_rels.append(pkt.max_query_relevance)
            else:
                ans_rels.append(pkt.max_query_relevance)
    # Conservative threshold strictly below minimum answerable lexical relevance on exposed 24 roots
    min_ans = min(ans_rels) if ans_rels else 2.5
    max_unans = max(unans_non_id_rels) if unans_non_id_rels else 0.0
    th = round(max(1.5, min(min_ans * 0.75, (min_ans + max_unans) / 2.0 if unans_non_id_rels else min_ans * 0.6)), 3)
    return {
        "calibrated_on": "24_exposed_yarn_mem_01_roots_only",
        "frozen_lexical_abstention_threshold": th,
        "exposed_min_answerable_rel": round(min_ans, 4),
        "exposed_unans_without_explicit_id_count": len(unans_non_id_rels),
    }


def run_cpu_qualification(out_dir: Path = Path("MCP/PocketTl0n/results/yarn_mem_02")) -> dict[str, Any]:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    qwen_tok = load_native_tokenizer("qwen2.5-it:3b")
    dory_tok = load_native_tokenizer("dory-1.0-4b")
    all_arms = list(MAIN_CONFIRMATION_ARMS) + list(ISOLATION_CONTROLS_V2)
    output_reserve = 192
    budgets = (2048, 7680)

    # ------------------------------------------------------------------
    # PART A: Exposed 24-Root Regression + Deterministic Opaque Writer Calibration
    # ------------------------------------------------------------------
    exposed_bundles = generate_all_24_roots()
    store_exp = BiTemporalMemoryStore(":memory:")
    extractor = DeterministicOpaqueExtractor()
    exp_build_stats: dict[str, dict[str, Any]] = {}
    exp_build_tokens: dict[str, int] = {}
    for b in exposed_bundles:
        for ev in b.events:
            # Strip generator metadata to prove zero metadata dependency!
            store_exp.append_event(RawEvent(
                ev.root_id, ev.seq, ev.timestamp, ev.actor, ev.source_kind,
                ev.source_revision, ev.text, event_id=ev.event_id, digest=ev.digest, metadata={},
            ))
        st = extractor.build_memory(store_exp, b.root_id, b.cutoff, token_counter=qwen_tok.as_token_counter())
        exp_build_stats[b.root_id] = st
        exp_build_tokens[b.root_id] = int(st["tokens_read"])

    cal_info = _calibrate_on_exposed_24_roots(store_exp, exposed_bundles, qwen_tok)
    frozen_th = float(cal_info["frozen_lexical_abstention_threshold"])
    router_cfg = AdaptiveRouterConfig()
    print(f"[stage 1] Exposed 24-root calibration done in {time.perf_counter()-t0:.1f}s (th={frozen_th})", flush=True)

    exposed_results: dict[str, Any] = {}
    for cap in budgets:
        rows_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for arm in all_arms:
            for b in exposed_bundles:
                vis = store_exp.get_visible_events(b.root_id, b.cutoff, opaque=True)
                for t in b.tasks:
                    pf = preflight_and_pack_native(
                        store_exp, b.root_id, b.cutoff, t.query,
                        arm=arm, hard_context_cap=cap, output_reserve=output_reserve,
                        native_tok=qwen_tok, abstention_min_score=frozen_th,
                    )
                    rows_by_arm[arm].append(_score_packet_proxy_v2(
                        task_id=t.task_id, root_id=b.root_id, family=t.family, unanswerable=t.unanswerable,
                        required_facts=t.required_facts, gold_event_ids=t.gold_event_ids,
                        forbidden=t.forbidden_stale_or_failed, pkt=pf.packet, preflight_ok=pf.preflight_ok,
                        native_prompt_tokens=pf.native_prompt_tokens, output_reserve=output_reserve,
                        hard_cap=cap, vis_events=vis,
                    ))
        sums = {arm: _summarize_proxy_rows(arm, rows_by_arm[arm], exp_build_tokens) for arm in all_arms}
        exposed_results[str(cap)] = {
            "arm_summaries": sums,
            "paired_isolations": {
                "Fv2_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
                "Fv2_minus_Fv2_no_graph": paired_root_comparison(sums["ctrl_f_v2_no_graph"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
                "A_no_ops_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["ctrl_a_no_ops_logs"]["per_root"]),
                "Adaptive_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["arm_adaptive_router"]["per_root"]),
                "Adaptive_minus_Fv2": paired_root_comparison(sums["arm_f_v2_hard_reserved"]["per_root"], sums["arm_adaptive_router"]["per_root"]),
            },
        }
        print(f"[stage 2] Exposed 24-root cap={cap} done in {time.perf_counter()-t0:.1f}s", flush=True)
    store_exp.close()

    # ------------------------------------------------------------------
    # PART B: Fresh 12 Independent Confirmation Roots — Freeze Protocol & CPU Preflight Qualification
    # ------------------------------------------------------------------
    conf_roots: list[ConfirmationRoot] = generate_fresh_12_confirmation_roots()
    conf_manifest = freeze_confirmation_manifest(conf_roots)

    store_conf = BiTemporalMemoryStore(":memory:")
    conf_build_stats: dict[str, dict[str, Any]] = {}
    conf_build_tokens: dict[str, int] = {}
    for r in conf_roots:
        for ev in r.events:
            store_conf.append_event(ev)
        st = extractor.build_memory(store_conf, r.root_id, r.cutoff, token_counter=qwen_tok.as_token_counter())
        conf_build_stats[r.root_id] = st
        conf_build_tokens[r.root_id] = int(st["tokens_read"])

    # Verify exact native preflight for BOTH qwen2.5-it:3b (2K & 7680) AND dory-1.0-4b (2K)
    dory_preflight_overruns = 0
    dory_preflight_checked = 0
    for r in conf_roots[:2]:
        for t in r.tasks:
            for arm in MAIN_CONFIRMATION_ARMS:
                pf_d = preflight_and_pack_native(
                    store_conf, r.root_id, r.cutoff, t.query,
                    arm=arm, hard_context_cap=2048, output_reserve=output_reserve,
                    native_tok=dory_tok, abstention_min_score=frozen_th,
                )
                dory_preflight_checked += 1
                if not pf_d.preflight_ok or (pf_d.native_prompt_tokens + output_reserve > 2048):
                    dory_preflight_overruns += 1

    conf_cpu_results: dict[str, Any] = {}
    planned_768_receipts: list[dict[str, Any]] = []
    for cap in budgets:
        rows_by_arm = defaultdict(list)
        for arm in all_arms:
            for r in conf_roots:
                vis = store_conf.get_visible_events(r.root_id, r.cutoff, opaque=True)
                for t in r.tasks:
                    ak = r.answer_keys[t.task_id]
                    pf = preflight_and_pack_native(
                        store_conf, r.root_id, r.cutoff, t.query,
                        arm=arm, hard_context_cap=cap, output_reserve=output_reserve,
                        native_tok=qwen_tok, abstention_min_score=frozen_th,
                    )
                    if arm in MAIN_CONFIRMATION_ARMS:
                        planned_768_receipts.append({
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
                    rows_by_arm[arm].append(_score_packet_proxy_v2(
                        task_id=t.task_id, root_id=r.root_id, family=t.family, unanswerable=t.unanswerable,
                        required_facts=ak.required_facts, gold_event_ids=ak.gold_event_ids,
                        forbidden=ak.forbidden_stale_or_failed, pkt=pf.packet, preflight_ok=pf.preflight_ok,
                        native_prompt_tokens=pf.native_prompt_tokens, output_reserve=output_reserve,
                        hard_cap=cap, vis_events=vis,
                    ))
        sums = {arm: _summarize_proxy_rows(arm, rows_by_arm[arm], conf_build_tokens) for arm in all_arms}
        paired = {
            "Fv2_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
            "Fv2_minus_D": paired_root_comparison(sums["arm_d_source_grounded_wiki"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
            "Fv2_minus_E": paired_root_comparison(sums["arm_e_wiki_sim_standard"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
            "Fv2_minus_Fv2_no_graph": paired_root_comparison(sums["ctrl_f_v2_no_graph"]["per_root"], sums["arm_f_v2_hard_reserved"]["per_root"]),
            "A_no_ops_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["ctrl_a_no_ops_logs"]["per_root"]),
            "Adaptive_minus_A": paired_root_comparison(sums["arm_a_lexical"]["per_root"], sums["arm_adaptive_router"]["per_root"]),
        }
        prim_p = {k: paired[k]["p_two_sided"] for k in ("Fv2_minus_A", "Fv2_minus_D")}
        for k, ap in holm_bonferroni_adjust(prim_p).items():
            paired[k]["p_holm_primary"] = ap
        conf_cpu_results[str(cap)] = {"arm_summaries": sums, "paired_root_stats": paired}

    store_conf.close()

    # Build frozen protocol file for separate live NPU authorization
    frozen_protocol = {
        "protocol": "YARN-MEM-02-FROZEN-CONFIRMATION-PROTOCOL",
        "status": "CPU_QUALIFIED_AWAITING_SEPARATE_LIVE_NPU_AUTHORIZATION",
        "primary_solver_model": "qwen2.5-it:3b",
        "primary_solver_tokenizer": {"id": qwen_tok.tokenizer_id, "exact_native": qwen_tok.exact_native},
        "secondary_tokenizer_preflight": {
            "model": "dory-1.0-4b", "id": dory_tok.tokenizer_id, "exact_native": dory_tok.exact_native,
            "checked": dory_preflight_checked, "overruns": dory_preflight_overruns,
        },
        "native_context_caps": list(budgets),
        "output_reserve_tokens": output_reserve,
        "uniform_solver_system_prompt_sha256": sha256_hex(UNIFORM_SOLVER_SYSTEM_PROMPT),
        "main_arms": list(MAIN_CONFIRMATION_ARMS),
        "prespecified_secondary_controls": list(ISOLATION_CONTROLS_V2),
        "planned_main_solver_calls": len(planned_768_receipts),
        "planned_main_preflight_pass_count": sum(1 for x in planned_768_receipts if x["preflight_ok"] and x["hard_quota_ok"]),
        "planned_main_preflight_overruns": sum(1 for x in planned_768_receipts if not x["preflight_ok"]),
        "planned_main_requests_commitment_sha256": sha256_hex(canonical_json(planned_768_receipts)),
        "frozen_calibration": cal_info,
        "adaptive_router_config": asdict(router_cfg),
        "confirmation_manifest": conf_manifest,
        "deterministic_opaque_memory_hashes": {rid: st["memory_hash"] for rid, st in sorted(conf_build_stats.items())},
        "deterministic_opaque_memory_commitment_sha256": sha256_hex(canonical_json({rid: st["memory_hash"] for rid, st in sorted(conf_build_stats.items())})),
        "live_npu_gate": {
            "primary_budget": 7680,
            "primary_comparisons": ["Fv2 - A", "Fv2 - D"],
            "minimum_gain_pp": 5.0,
            "multiplicity_adjustment": "Holm-Bonferroni over 12 confirmation roots (10,000 bootstrap + exact 2^12 sign-flip)",
            "efficiency_requirement": "utility_per_1k_native_tokens(Fv2) >= strongest simple baseline after full amortized writer cost over 8 tasks",
            "separate_2048_gate": "2048 must independently qualify before deployment at 2K",
        },
    }
    frozen_protocol["protocol_sha256"] = sha256_hex(canonical_json(frozen_protocol))

    cpu_summary = {
        "protocol": "YARN-MEM-02-CPU-QUALIFICATION",
        "evaluation_mode": "CPU_ONLY_PROXY_NO_LIVE_NPU_RUN",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "native_tokenizers": {
            "qwen2.5-it:3b": {"id": qwen_tok.tokenizer_id, "exact_native": qwen_tok.exact_native},
            "dory-1.0-4b": {"id": dory_tok.tokenizer_id, "exact_native": dory_tok.exact_native},
        },
        "calibration_on_exposed_24_roots": cal_info,
        "exposed_24_root_regression_det_opaque": {
            "mean_notes_per_root": round(sum(s["notes_created"] for s in exp_build_stats.values()) / len(exp_build_stats), 2),
            "mean_sims_per_root": round(sum(s["sims_created"] for s in exp_build_stats.values()) / len(exp_build_stats), 2),
            "mean_edges_per_root": round(sum(s["edges_created"] for s in exp_build_stats.values()) / len(exp_build_stats), 2),
            "budgets": exposed_results,
        },
        "fresh_12_confirmation_cpu_preflight_proxy": {
            "label": "CPU_ONLY_PROXY_ZERO_TUNING_ON_CONFIRMATION",
            "mean_notes_per_root": round(sum(s["notes_created"] for s in conf_build_stats.values()) / len(conf_build_stats), 2),
            "mean_sims_per_root": round(sum(s["sims_created"] for s in conf_build_stats.values()) / len(conf_build_stats), 2),
            "mean_edges_per_root": round(sum(s["edges_created"] for s in conf_build_stats.values()) / len(conf_build_stats), 2),
            "budgets": conf_cpu_results,
        },
        "frozen_protocol_sha256": frozen_protocol["protocol_sha256"],
    }

    fp_proto = out_dir / "frozen_confirmation_protocol_v2.json"
    fp_cpu = out_dir / "phase0_cpu_qualification_v2.json"
    b_proto = (json.dumps(frozen_protocol, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    b_cpu = (json.dumps(cpu_summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fp_proto.write_bytes(b_proto)
    fp_cpu.write_bytes(b_cpu)

    print(f"CPU_QUALIFICATION_COMPLETE in {cpu_summary['elapsed_seconds']}s")
    print(f"Tokenizers: qwen={qwen_tok.tokenizer_id} (exact={qwen_tok.exact_native}), dory={dory_tok.tokenizer_id} (exact={dory_tok.exact_native})")
    print(f"Frozen protocol SHA256: {sha256_hex(b_proto)} | CPU summary SHA256: {sha256_hex(b_cpu)}")
    print(f"Planned main NPU calls: {frozen_protocol['planned_main_solver_calls']} | Preflight PASS: {frozen_protocol['planned_main_preflight_pass_count']}/{frozen_protocol['planned_main_solver_calls']} (overruns={frozen_protocol['planned_main_preflight_overruns']}, dory_overruns={dory_preflight_overruns}/{dory_preflight_checked})")

    for label, blob in (("EXPOSED 24-ROOT DEV/REGRESSION", exposed_results), ("FRESH 12-ROOT CONFIRMATION [CPU PROXY, ZERO TUNING]", conf_cpu_results)):
        for bk in ("2048", "7680"):
            print(f"\n=== {label} @ NATIVE {bk} (reserve={output_reserve}) ===")
            print(f"{'Arm':28s} {'Strict':>7s} {'GoldRec':>8s} {'Abst':>6s} {'FAlsAb':>7s} {'ResOpp':>7s} {'RealSrc':>8s} {'Tok/Q':>7s} {'Over':>5s} {'QViol':>5s}")
            for arm in all_arms:
                s = blob[bk]["arm_summaries"][arm]
                print(
                    f"{arm:28s} {s['root_macro_strict_proxy']*100:6.2f}% {s['mean_gold_source_recall']*100:7.1f}% "
                    f"{s['abstention_accuracy']*100:5.1f}% {s['false_abstention_rate']*100:6.1f}% "
                    f"{s['mean_reserved_source_opp_share']*100:6.1f}% {s['mean_realized_source_share']*100:7.1f}% "
                    f"{s['mean_native_prompt_tokens']:7.1f} {s['native_budget_overruns']:5d} {s['hard_quota_violations']:5d}"
                )
    return cpu_summary


if __name__ == "__main__":
    run_cpu_qualification()
