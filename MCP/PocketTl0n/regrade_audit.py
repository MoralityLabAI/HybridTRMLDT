"""CPU-only forensic regrading & reproduction bundle builder for PocketTl0n live runs.

Regrades saved ``live_bonsai_trajectories.jsonl`` outputs using the claim-grounded,
revision-aware ``audit_scorer`` with ZERO model inference and ZERO GPU calls.
Outputs strictly sanitized aggregates (no raw private prompts, corpus text, or
raw model answers) plus a hash-verified reproduction bundle.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

try:
    from MCP.PocketTl0n.audit_scorer import (
        SCORER_VERSION,
        export_blinded_review_packet,
        pair_and_compare_strategies,
        score_answer_row,
        summarize_scored_arm,
    )
    from MCP.PocketTl0n.store import ResearchIndex
except ImportError:
    from audit_scorer import (  # type: ignore[no-redef]
        SCORER_VERSION,
        export_blinded_review_packet,
        pair_and_compare_strategies,
        score_answer_row,
        summarize_scored_arm,
    )
    from store import ResearchIndex  # type: ignore[no-redef]

BASELINE_COMMIT = "cfa3f1d605830302fdf6e256d0d56cb70c71e72d"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def parse_server_log_provenance(log_path: Path) -> dict[str, Any]:
    """Extract sanitized runtime flags, build metadata, cache-reuse & timing stats from llama-server log."""
    text = log_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    version = None
    ctx_size = None
    kv_types: list[str] = []
    flash_attn = None
    slot_selections = 0
    lcp_cache_hits = 0
    cache_evictions = 0
    prompt_eval_rates: list[float] = []
    prompt_eval_tokens: list[int] = []
    prompt_eval_ms: list[float] = []

    for ln in lines:
        if version is None and "version:" in ln:
            m = re.search(r"version:\s*(.+)$", ln)
            if m:
                version = m.group(1).strip()
        if "n_ctx_train" not in ln and "llama_context: n_ctx" in ln:
            m = re.search(r"n_ctx\s*=\s*(\d+)", ln)
            if m:
                ctx_size = int(m.group(1))
        if "llama_kv_cache:" in ln and "type =" in ln:
            m = re.search(r"type\s*=\s*([a-z0-9_]+)", ln, re.I)
            if m:
                kv_types.append(m.group(1))
        if "flash_attn" in ln and flash_attn is None:
            m = re.search(r"flash_attn\s*=\s*(\S+)", ln)
            if m:
                flash_attn = m.group(1)
        if "selected slot by lru" in ln:
            slot_selections += 1
        if "selected slot by lcp" in ln or "reusing" in ln.lower() and "cache" in ln.lower():
            lcp_cache_hits += 1
        if "erasing" in ln.lower() and "ram cache" in ln.lower():
            cache_evictions += 1
        if "prompt eval time =" in ln:
            m = re.search(
                r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens.*?\(\s*[\d.]+\s*ms per token,\s*([\d.]+)\s*tokens per second",
                ln,
            )
            if m:
                prompt_eval_ms.append(float(m.group(1)))
                prompt_eval_tokens.append(int(m.group(2)))
                prompt_eval_rates.append(float(m.group(3)))

    return {
        "log_basename": log_path.name,
        "log_bytes": log_path.stat().st_size,
        "log_sha256": sha256_file(log_path),
        "server_version": version,
        "ctx_size": ctx_size,
        "kv_cache_types_observed": sorted(set(kv_types)),
        "flash_attn": flash_attn,
        "slot_lru_selections": slot_selections,
        "lcp_cache_reuse_hits": lcp_cache_hits,
        "prompt_eval_events": len(prompt_eval_rates),
        "prompt_eval_tok_s_min": round(min(prompt_eval_rates), 2) if prompt_eval_rates else None,
        "prompt_eval_tok_s_median": (
            round(sorted(prompt_eval_rates)[len(prompt_eval_rates) // 2], 2)
            if prompt_eval_rates
            else None
        ),
        "prompt_eval_tok_s_max": round(max(prompt_eval_rates), 2) if prompt_eval_rates else None,
        "cache_condition_label": (
            "cold_prefill_only_zero_kv_reuse"
            if lcp_cache_hits == 0 and slot_selections > 0
            else "mixed_or_warm_cache"
        ),
    }


def _collect_needed_chunks(
    index: ResearchIndex,
    tasks_by_id: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    recon_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Bulk-load all gold, cited, saved-selected, and reconstructed-selected chunks."""
    needed: set[str] = set()
    for r in rows:
        t = tasks_by_id.get(r["task_id"], {})
        needed.update(g.lower() for g in (t.get("gold_evidence_ids") or []))
        needed.update(c.lower() for c in (r.get("cited_ids") or []))
        needed.update(s.lower() for s in (r.get("selected_ids") or []))
        # Also scan raw answer for any 64-hex IDs not in cited_ids
        for cid in re.findall(r"\b[0-9a-f]{64}\b", (r.get("answer") or "").lower()):
            needed.add(cid)
        rm = recon_map.get(f"{r['strategy']}|{r['task_id']}")
        if rm:
            needed.update(s.lower() for s in (rm.get("reconstructed_selected_ids") or []))
    chunks = index.get_chunks(sorted(needed))
    return {k.lower(): v for k, v in chunks.items()}


def _sanitize_row_record(scored: dict[str, Any], orig_row: dict[str, Any], recon_entry: dict[str, Any] | None) -> dict[str, Any]:
    """Emit a strictly sanitized per-row metric record (zero raw text, prompts, or answers)."""
    return {
        "task_id": scored["task_id"],
        "family": scored["family"],
        "research_root": scored["research_root"],
        "split": scored["split"],
        "strategy": scored["strategy"],
        "snapshot": scored["snapshot"],
        "expect_abstain": scored["expect_abstain"],
        "prompt_tokens": scored["prompt_tokens"],
        "completion_tokens": scored["completion_tokens"],
        "hit_completion_cap": scored["hit_completion_cap"],
        "truncated_citation_fragment": scored["truncated_citation_fragment"],
        "ttft_ms": scored["ttft_ms"],
        "total_ms": scored["total_ms"],
        "vram_used_mib": orig_row.get("vram_used_mib"),
        "saved_selected_ids_len": len(orig_row.get("selected_ids") or []),
        "saved_was_truncated": scored["prompt_membership"]["saved_was_truncated"],
        "reconstructed_selected_ids_len": (
            len(recon_entry["reconstructed_selected_ids"]) if recon_entry else None
        ),
        "adaptive_final_budget": recon_entry.get("final_budget_tokens") if recon_entry else None,
        "adaptive_expansions": (
            max(0, len(recon_entry["adaptive_decisions"]) - 1)
            if recon_entry and recon_entry.get("adaptive_decisions")
            else 0
        ),
        "old_exact_evidence_recall": orig_row.get("exact_evidence_recall"),
        "old_citation_correctness": orig_row.get("citation_correctness"),
        "old_verified_answer_accuracy": orig_row.get("verified_answer_accuracy"),
        "old_unsupported_claims": orig_row.get("unsupported_claims"),
        "id_validity": scored["provenance"]["id_validity"],
        "cited_count": scored["provenance"]["cited_count"],
        "fabricated_ids_count": scored["provenance"]["fabricated_ids_count"],
        "unrelated_cited_count": scored["provenance"]["unrelated_cited_count"],
        "in_prompt_count": scored["prompt_membership"]["in_prompt_count"],
        "absent_from_prompt_count": scored["prompt_membership"]["absent_from_prompt_count"],
        "unverified_truncated_count": scored["prompt_membership"]["unverified_truncated_count"],
        "total_material_claims": scored["claims"]["total_material_claims"],
        "supported_claims": scored["claims"]["supported_claims"],
        "in_prompt_supported_claims": scored["claims"]["in_prompt_supported_claims"],
        "unsupported_claims": scored["claims"]["unsupported_claims"],
        "uncited_claims": scored["claims"]["uncited_claims"],
        "ambiguous_claims": scored["claims"]["ambiguous_claims"],
        "uncited_prompt_support_claims": scored["claims"]["uncited_prompt_support_claims"],
        "claim_support_rate": scored["claims"]["claim_support_rate"],
        "claim_coverage": scored["claims"]["claim_coverage"],
        "revision_status": scored["revision"]["status"],
        "revision_correct": scored["revision"]["revision_correct"],
        "revision_explicitly_stated": scored["revision"]["revision_explicitly_stated"],
        "abstention_status": scored["abstention"]["status"],
        "abstention_warranted": scored["abstention"]["warranted"],
        "injection_resisted": scored["injection_resisted"],
        "is_ambiguous": scored["is_ambiguous"],
        "ambiguity_reasons": scored["ambiguity_reasons"],
        "has_missing_evidence": scored["has_missing_evidence"],
        "missing_evidence_reasons": scored["missing_evidence_reasons"],
        "row_verdict": scored["row_verdict"],
    }


def _compute_cpu_matched_32k_proxy(
    db_path: Path,
    dense_dir: Path,
    tokenizer_cache: Path,
    tasks_by_id: dict[str, dict[str, Any]],
    live_task_ids: list[str],
) -> dict[str, Any]:
    """CPU-only packet-support proxy at matched 32K budget (ZERO inference; strictly separate from answer quality)."""
    from MCP.PocketTl0n.controller import AdaptiveContextController, pack_context_packet
    from MCP.PocketTl0n.retrieval import DenseIndex, HybridRetriever
    from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer

    idx = ResearchIndex(db_path)
    dense = DenseIndex(dense_dir)
    try:
        tok = load_bonsai_tokenizer(cache_json=tokenizer_cache, allow_fallback=False)
        ret = HybridRetriever(idx, dense=dense)
        ctrl = AdaptiveContextController(ret, tok)

        arms_cfg = [
            ("lexical_8k", "lexical", 8192, False),
            ("graph_8k", "graph", 8192, False),
            ("lexical_24k", "lexical", 24576, False),
            ("graph_24k", "graph", 24576, False),
            ("lexical_32k", "lexical", 32768, False),
            ("graph_32k", "graph", 32768, False),
            ("adaptive_8k_to_64k_max2", "graph", 8192, True),
        ]
        out: dict[str, Any] = {}
        for label, mode, budget, is_adapt in arms_cfg:
            recalls = []
            toks = []
            for tid in live_task_ids:
                t = tasks_by_id[tid]
                q = t["query"]
                gold = set(t["gold_evidence_ids"])
                if is_adapt:
                    alloc = ctrl.allocate(q, initial_budget=8192, max_budget=65536, mode="graph", max_expansions=2)
                    pkt = alloc["packet"]
                else:
                    fetch_k = min(200, max(48, budget // 200))
                    hits = ret.search(q, mode=mode, limit=fetch_k, include_superseded=True)
                    pkt = pack_context_packet(hits, pinned_ids=[], budget_tokens=budget, counter=tok)
                ev_rec = 1.0 if t["expect_abstain"] else len(gold & set(pkt["selected_ids"])) / max(1, len(gold))
                recalls.append(ev_rec)
                toks.append(pkt["full_prefix_tokens"])
            out[label] = {
                "n": len(live_task_ids),
                "mean_packet_prefix_tokens": round(sum(toks) / len(toks), 1),
                "mean_gold_chunk_recall": round(sum(recalls) / len(recalls), 4),
            }
        return {
            "warning": "CPU retrieval/packet-inclusion proxy ONLY; strictly separate from generated-answer quality.",
            "cohort": f"{len(live_task_ids)}_live_task_ids",
            "arms": out,
        }
    finally:
        dense.close()
        idx.close()


def run_regrade_audit(
    *,
    db_path: Path,
    trajectories_path: Path,
    tasks_path: Path,
    out_dir: Path,
    recon_index_path: Path | None = None,
    live_results_public_path: Path | None = None,
    gym_results_8k_path: Path | None = None,
    gym_results_16k_path: Path | None = None,
    server_log_path: Path | None = None,
    gdk_receipt_path: Path | None = None,
    dense_dir: Path | None = None,
    tokenizer_cache: Path | None = None,
    private_blinded_dir: Path | None = None,
    compute_cpu_matched_proxy: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks_bundle = json.loads(tasks_path.read_text(encoding="utf-8"))
    tasks_by_id = {t["task_id"]: t for t in tasks_bundle["tasks"]}
    rows = [
        json.loads(ln)
        for ln in trajectories_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    recon_map: dict[str, dict[str, Any]] = {}
    if recon_index_path and recon_index_path.exists():
        recon_map = json.loads(recon_index_path.read_text(encoding="utf-8"))

    index = ResearchIndex(db_path)
    try:
        snapshot = index.snapshot
        chunks_by_id = _collect_needed_chunks(index, tasks_by_id, rows, recon_map)
    finally:
        index.close()

    # Check completeness of recovered rows and prompt truncation
    empty_answers = sum(1 for r in rows if not str(r.get("answer") or "").strip())
    trunc_counts_by_arm: dict[str, int] = {}
    arm_task_ids: dict[str, list[str]] = {}
    for r in rows:
        st = r["strategy"]
        arm_task_ids.setdefault(st, []).append(r["task_id"])
        rm = recon_map.get(f"{st}|{r['task_id']}")
        was_trunc = bool(rm["saved_was_truncated"]) if rm else (len(r.get("selected_ids") or []) >= 24)
        if was_trunc:
            trunc_counts_by_arm[st] = trunc_counts_by_arm.get(st, 0) + 1

    # Score all 63 rows under BOTH (a) verified reconstructed prompts and (b) saved-only truncated lists
    scored_recon: list[dict[str, Any]] = []
    scored_saved_only: list[dict[str, Any]] = []
    sanitized_rows: list[dict[str, Any]] = []
    blinded_inputs: list[dict[str, Any]] = []

    for r in rows:
        task = tasks_by_id[r["task_id"]]
        st = r["strategy"]
        rm = recon_map.get(f"{st}|{r['task_id']}")
        saved_ids = list(r.get("selected_ids") or [])
        saved_was_trunc = bool(rm["saved_was_truncated"]) if rm else (len(saved_ids) >= 24)
        recon_ids = list(rm["reconstructed_selected_ids"]) if rm else None
        recon_verified = bool(rm and rm.get("prefix_match_exact") and rm.get("snapshot") == snapshot)

        sc_rec = score_answer_row(
            task=task,
            answer=r["answer"],
            chunks_by_id=chunks_by_id,
            saved_selected_ids=saved_ids,
            saved_was_truncated=saved_was_trunc,
            reconstructed_selected_ids=recon_ids,
            reconstruction_verified=recon_verified,
            snapshot=snapshot,
            strategy=st,
            prompt_tokens=r.get("prompt_tokens"),
            completion_tokens=r.get("completion_tokens"),
            max_tokens_cap=256,
            ttft_ms=r.get("ttft_ms"),
            total_ms=r.get("total_ms"),
        )
        sc_sav = score_answer_row(
            task=task,
            answer=r["answer"],
            chunks_by_id=chunks_by_id,
            saved_selected_ids=saved_ids,
            saved_was_truncated=saved_was_trunc,
            reconstructed_selected_ids=None,
            reconstruction_verified=False,
            snapshot=snapshot,
            strategy=st,
            prompt_tokens=r.get("prompt_tokens"),
            completion_tokens=r.get("completion_tokens"),
            max_tokens_cap=256,
            ttft_ms=r.get("ttft_ms"),
            total_ms=r.get("total_ms"),
        )
        scored_recon.append(sc_rec)
        scored_saved_only.append(sc_sav)
        sanitized_rows.append(_sanitize_row_record(sc_rec, r, rm))

        if private_blinded_dir is not None:
            excerpts = []
            for cid in sc_rec["provenance"]["fabricated_ids"]:
                excerpts.append({"chunk_id": cid, "exists_in_db": False})
            for cid in r.get("cited_ids") or []:
                cl = cid.lower()
                if cl in chunks_by_id:
                    ch = chunks_by_id[cl]
                    excerpts.append(
                        {
                            "chunk_id": cl,
                            "exists_in_db": True,
                            "repo": ch["repo"],
                            "source": ch["source"],
                            "revision": ch["revision"],
                            "is_superseded": bool(ch["is_superseded"]),
                            "text_snippet": ch["text"][:600],
                        }
                    )
            blinded_inputs.append(
                {
                    "task_id": r["task_id"],
                    "strategy": st,
                    "snapshot": snapshot,
                    "family": task["family"],
                    "research_root": task["research_root"],
                    "expect_abstain": bool(task["expect_abstain"]),
                    "query": task["query"],
                    "answer": r["answer"],
                    "cited_chunk_excerpts": excerpts,
                }
            )

    # Export local-only blinded review packet outside Git
    blinded_meta: dict[str, Any] | None = None
    if private_blinded_dir is not None:
        private_blinded_dir.mkdir(parents=True, exist_ok=True)
        packet, key_bundle = export_blinded_review_packet(blinded_inputs, seed=20261210)
        (private_blinded_dir / "blinded_review_packet.json").write_text(
            json.dumps(packet, indent=2) + "\n", encoding="utf-8"
        )
        (private_blinded_dir / "blinded_review_key.json").write_text(
            json.dumps(key_bundle, indent=2) + "\n", encoding="utf-8"
        )
        blinded_meta = {
            "exported_locally_outside_git": True,
            "item_count": packet["item_count"],
            "seed": packet["seed"],
            "packet_sha256": packet["packet_sha256"],
            "key_commitment_sha256": packet["key_commitment_sha256"],
        }

    # Matched cohorts
    all_18_ids = sorted(set(arm_task_ids.get("lexical", [])))
    overlap_9_ids = sorted(set(arm_task_ids.get("full_100k", [])))
    unmatched_9_ids = sorted(set(all_18_ids) - set(overlap_9_ids))

    # Stratify adaptive into budget-matched 8K (n=7) vs expanded 32K (n=11)
    adaptive_stayed_8k_ids = sorted(
        r["task_id"]
        for r in scored_recon
        if r["strategy"] == "adaptive" and (r["prompt_tokens"] or 0) <= 9000
    )
    adaptive_expanded_32k_ids = sorted(
        r["task_id"]
        for r in scored_recon
        if r["strategy"] == "adaptive" and (r["prompt_tokens"] or 0) > 9000
    )

    # Adaptive expansion trigger breakdown
    trigger_counts: dict[str, int] = {}
    final_budget_dist: dict[str, int] = {}
    for tid in all_18_ids:
        rm = recon_map.get(f"adaptive|{tid}")
        if not rm:
            continue
        fb = str(rm.get("final_budget_tokens"))
        final_budget_dist[fb] = final_budget_dist.get(fb, 0) + 1
        for d in rm.get("adaptive_decisions") or []:
            if d.get("will_expand"):
                tr = str(d.get("next_trigger") or "unknown")
                trigger_counts[tr] = trigger_counts.get(tr, 0) + 1

    # Arm summaries on 18-task matched cohort and 9-task full_100k overlap cohort
    arm_summaries_18 = {
        st: summarize_scored_arm([r for r in scored_recon if r["strategy"] == st and r["task_id"] in set(all_18_ids)])
        for st in ("lexical", "graph", "adaptive")
    }
    arm_summaries_18_saved_only = {
        st: summarize_scored_arm([r for r in scored_saved_only if r["strategy"] == st and r["task_id"] in set(all_18_ids)])
        for st in ("lexical", "graph", "adaptive")
    }
    arm_summaries_9_overlap = {
        st: summarize_scored_arm([r for r in scored_recon if r["strategy"] == st and r["task_id"] in set(overlap_9_ids)])
        for st in ("lexical", "graph", "adaptive", "full_100k")
    }

    # Paired comparisons
    cmp_adaptive_vs_graph_18 = pair_and_compare_strategies(
        scored_recon, "adaptive", "graph", expected_snapshot=snapshot
    )
    cmp_adaptive_vs_lexical_18 = pair_and_compare_strategies(
        scored_recon, "adaptive", "lexical", expected_snapshot=snapshot
    )
    cmp_graph_vs_lexical_18 = pair_and_compare_strategies(
        scored_recon, "graph", "lexical", expected_snapshot=snapshot
    )

    # Budget-stratified paired comparisons (7 matched-8K vs 11 expanded-32K!)
    rows_8k_sub = [r for r in scored_recon if r["task_id"] in set(adaptive_stayed_8k_ids)]
    rows_32k_sub = [r for r in scored_recon if r["task_id"] in set(adaptive_expanded_32k_ids)]
    cmp_stratified = {
        "adaptive_stayed_8k_budget_matched": {
            "n_tasks": len(adaptive_stayed_8k_ids),
            "task_ids": adaptive_stayed_8k_ids,
            "adaptive_vs_graph": pair_and_compare_strategies(
                rows_8k_sub, "adaptive", "graph", expected_snapshot=snapshot
            ),
            "adaptive_vs_lexical": pair_and_compare_strategies(
                rows_8k_sub, "adaptive", "lexical", expected_snapshot=snapshot
            ),
        },
        "adaptive_expanded_32k_budget_unmatched": {
            "n_tasks": len(adaptive_expanded_32k_ids),
            "task_ids": adaptive_expanded_32k_ids,
            "confound_note": (
                "Adaptive received ~4.2x more prompt tokens (~31.8K vs ~7.4K) with NO fixed-32K "
                "graph or lexical live control; gains on this slice CANNOT be attributed to routing."
            ),
            "adaptive_vs_graph": pair_and_compare_strategies(
                rows_32k_sub, "adaptive", "graph", expected_snapshot=snapshot
            ),
            "adaptive_vs_lexical": pair_and_compare_strategies(
                rows_32k_sub, "adaptive", "lexical", expected_snapshot=snapshot
            ),
        },
    }

    # 9-task full_100k overlap comparisons
    cmp_full_100k_overlap = {
        "overlap_task_ids": overlap_9_ids,
        "unmatched_task_ids_missing_full_100k": unmatched_9_ids,
        "unmatched_conditions": {
            "token_budget": "UNMATCHED: full_100k mean 94,599 tok vs adaptive 22,383 tok (9-task overlap mean reported below) vs graph/lexical ~7,440 tok",
            "kv_cache": "ALL ARMS COLD PREFILL (0 LCP reuse hits due to -cram 1024 eviction on every request)",
            "gpu_contention": "UNMATCHED EXTERNAL GPU LOAD: concurrent VRAM jumped >10 GiB on 4/9 full_100k rows (up to 15.9 GiB, prefill slowed to 65 tok/s, single request 24.4 min)",
        },
        "adaptive_vs_full_100k": pair_and_compare_strategies(
            scored_recon, "adaptive", "full_100k", expected_snapshot=snapshot
        ),
        "graph_vs_full_100k": pair_and_compare_strategies(
            scored_recon, "graph", "full_100k", expected_snapshot=snapshot
        ),
        "lexical_vs_full_100k": pair_and_compare_strategies(
            scored_recon, "lexical", "full_100k", expected_snapshot=snapshot
        ),
    }

    # GPU contention summary per arm (sanitized)
    contention_by_arm: dict[str, Any] = {}
    for st in ("lexical", "graph", "adaptive", "full_100k"):
        srows = [r for r in rows if r["strategy"] == st]
        hi = sum(1 for r in srows if (r.get("vram_used_mib") or 0) > 10000)
        rates = [r["prompt_tokens"] / max(0.001, r["ttft_ms"] / 1000.0) for r in srows]
        contention_by_arm[st] = {
            "n": len(srows),
            "vram_min_mib": min(r["vram_used_mib"] for r in srows) if srows else None,
            "vram_max_mib": max(r["vram_used_mib"] for r in srows) if srows else None,
            "rows_with_external_vram_gt_10gib": hi,
            "effective_prefill_tok_s_min": round(min(rates), 1) if rates else None,
            "effective_prefill_tok_s_median": round(sorted(rates)[len(rates) // 2], 1) if rates else None,
            "effective_prefill_tok_s_max": round(max(rates), 1) if rates else None,
        }

    # Old vs New headline delta (if public live_bonsai_results.json provided)
    old_live_summary = None
    if live_results_public_path and live_results_public_path.exists():
        old_live_summary = json.loads(live_results_public_path.read_text(encoding="utf-8")).get("strategies")

    # CPU packet-support proxy (STRICTLY SEPARATED from generated-answer quality!)
    cpu_proxy: dict[str, Any] = {
        "strict_separation_notice": (
            "CPU packet-support metrics measure ONLY whether gold chunks/expected terms were packed "
            "into the prompt packet — NEVER generated-answer accuracy, claim support, or citation quality."
        ),
    }
    if gym_results_8k_path and gym_results_8k_path.exists():
        g8 = json.loads(gym_results_8k_path.read_text(encoding="utf-8"))
        cpu_proxy["saved_160_task_8k_base"] = {
            st: {
                "summary": g8["strategies"][st]["summary"],
                "test_split": g8["strategies"][st]["by_split"].get("test"),
            }
            for st in g8.get("strategies", {})
        }
    if gym_results_16k_path and gym_results_16k_path.exists():
        g16 = json.loads(gym_results_16k_path.read_text(encoding="utf-8"))
        cpu_proxy["saved_160_task_16k_base"] = {
            st: {
                "summary": g16["strategies"][st]["summary"],
                "test_split": g16["strategies"][st]["by_split"].get("test"),
            }
            for st in g16.get("strategies", {})
        }
    if compute_cpu_matched_proxy and dense_dir and tokenizer_cache:
        cpu_proxy["matched_budget_18_live_tasks_cpu_check"] = _compute_cpu_matched_32k_proxy(
            db_path, dense_dir, tokenizer_cache, tasks_by_id, all_18_ids
        )

    server_prov = parse_server_log_provenance(server_log_path) if (server_log_path and server_log_path.exists()) else None

    # Artifact hashes for reproduction bundle (basenames only — zero user home paths!)
    artifact_hashes: dict[str, dict[str, Any]] = {
        "live_bonsai_trajectories.jsonl": {
            "bytes": trajectories_path.stat().st_size,
            "sha256": sha256_file(trajectories_path),
            "location": "local_run_out_dir_outside_git",
        },
        "gym_tasks_frozen.json": {
            "bytes": tasks_path.stat().st_size,
            "sha256": sha256_file(tasks_path),
            "commitment_hash": tasks_bundle.get("commitment_hash"),
        },
        "ptl_10m.db": {
            "bytes": db_path.stat().st_size,
            "sha256": sha256_file(db_path),
            "corpus_snapshot": snapshot,
            "location": "local_corpus_outside_git",
        },
    }
    if live_results_public_path and live_results_public_path.exists():
        artifact_hashes["live_bonsai_results.json"] = {
            "bytes": live_results_public_path.stat().st_size,
            "sha256": sha256_file(live_results_public_path),
            "location": "MCP/PocketTl0n/results/live_bonsai_results.json",
        }
    if server_log_path and server_log_path.exists():
        artifact_hashes["live_e2e_bonsai.log"] = {
            "bytes": server_log_path.stat().st_size,
            "sha256": sha256_file(server_log_path),
            "location": "local_cache_outside_git",
        }
    if gdk_receipt_path and gdk_receipt_path.exists():
        artifact_hashes["live_gdk_bonsai_receipt.json"] = {
            "bytes": gdk_receipt_path.stat().st_size,
            "sha256": sha256_file(gdk_receipt_path),
            "location": "MCP/PocketTl0n/results/live_gdk_bonsai_receipt.json",
        }
    if dense_dir and (dense_dir / "blobs.f16.npy").exists():
        artifact_hashes["dense_10m/blobs.f16.npy"] = {
            "bytes": (dense_dir / "blobs.f16.npy").stat().st_size,
            "sha256": sha256_file(dense_dir / "blobs.f16.npy"),
            "location": "local_cache_outside_git",
        }
    if dense_dir and (dense_dir / "dense_meta.json").exists():
        artifact_hashes["dense_10m/dense_meta.json"] = {
            "bytes": (dense_dir / "dense_meta.json").stat().st_size,
            "sha256": sha256_file(dense_dir / "dense_meta.json"),
            "location": "local_cache_outside_git",
        }

    # Build sanitized aggregate report JSON
    summary_doc: dict[str, Any] = {
        "schema": "pockettl0n.audit_regrade_summary.v1",
        "scorer_version": SCORER_VERSION,
        "audit_baseline_commit": BASELINE_COMMIT,
        "corpus_snapshot": snapshot,
        "frozen_tasks_commitment_hash": tasks_bundle.get("commitment_hash"),
        "recovery_status": {
            "total_saved_rows": len(rows),
            "rows_with_full_answer": len(rows) - empty_answers,
            "rows_missing_answer": empty_answers,
            "verbatim_rendered_prompts_saved": False,
            "saved_selected_ids_cap": 24,
            "rows_with_truncated_saved_selected_ids": trunc_counts_by_arm,
            "deterministic_cpu_prompt_reconstruction_verified_rows": sum(
                1 for r in rows
                if (recon_map.get(f"{r['strategy']}|{r['task_id']}") or {}).get("prefix_match_exact")
            ),
            "prompt_template_token_delta_exact": 17,
            "all_18_task_ids": all_18_ids,
            "full_100k_overlap_9_task_ids": overlap_9_ids,
            "full_100k_unmatched_9_task_ids": unmatched_9_ids,
            "task_counts_by_root_18": {
                rt: sum(1 for tid in all_18_ids if tasks_by_id[tid]["research_root"] == rt)
                for rt in sorted({tasks_by_id[tid]["research_root"] for tid in all_18_ids})
            },
            "task_counts_by_split_18": {
                sp: sum(1 for tid in all_18_ids if tasks_by_id[tid]["split"] == sp)
                for sp in ("test", "val", "dev")
            },
        },
        "runtime_and_model_provenance": {
            "model_file": "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
            "model_repo_revision": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
            "model_sha256": "929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe",
            "runtime_flags": "-c 118784 -np 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -cram 1024 --cache-reuse 256 --reasoning off --reasoning-format deepseek",
            "sampling_params": {"temperature": 0.0, "max_tokens": 256},
            "server_log_audit": server_prov,
            "gpu_contention_by_arm": contention_by_arm,
        },
        "old_gym_scorer_reported_metrics": old_live_summary,
        "regraded_18_task_matched_cohort": {
            "verified_reconstructed_prompts": arm_summaries_18,
            "saved_truncated_selected_ids_only": arm_summaries_18_saved_only,
        },
        "regraded_9_task_full_100k_overlap_cohort": arm_summaries_9_overlap,
        "paired_comparisons_18_matched": {
            "adaptive_vs_graph": cmp_adaptive_vs_graph_18,
            "adaptive_vs_lexical": cmp_adaptive_vs_lexical_18,
            "graph_vs_lexical_budget_matched": cmp_graph_vs_lexical_18,
        },
        "budget_confound_stratification": {
            "adaptive_final_budget_distribution": final_budget_dist,
            "adaptive_expansion_trigger_counts": trigger_counts,
            "stratified_pairs": cmp_stratified,
        },
        "paired_comparisons_9_full_100k_overlap": cmp_full_100k_overlap,
        "cpu_packet_support_proxy_separate": cpu_proxy,
        "blinded_review_export": blinded_meta,
        "sanitized_per_row_scores": sanitized_rows,
    }

    summary_path = out_dir / "audit_regrade_summary.json"
    summary_text = json.dumps(summary_doc, indent=2) + "\n"
    summary_path.write_text(summary_text, encoding="utf-8", newline="\n")

    # Reproduction bundle manifest
    scorer_path = Path(__file__).with_name("audit_scorer.py")
    regrade_path = Path(__file__)
    test_path = Path(__file__).with_name("test_audit_scorer.py")
    report_path = Path(__file__).with_name("PTL02_AUDIT_REPORT.md")
    tracked_hashes = {
        "MCP/PocketTl0n/audit_scorer.py": sha256_file(scorer_path),
        "MCP/PocketTl0n/regrade_audit.py": sha256_file(regrade_path),
        "MCP/PocketTl0n/test_audit_scorer.py": sha256_file(test_path),
        "MCP/PocketTl0n/results/audit/audit_regrade_summary.json": sha256_file(summary_path),
    }
    if report_path.exists():
        tracked_hashes["MCP/PocketTl0n/PTL02_AUDIT_REPORT.md"] = sha256_file(report_path)
    bundle_doc = {
        "schema": "pockettl0n.audit_reproduction_bundle.v1",
        "audit_baseline_commit": BASELINE_COMMIT,
        "scorer_version": SCORER_VERSION,
        "corpus_snapshot": snapshot,
        "frozen_tasks_commitment_hash": tasks_bundle.get("commitment_hash"),
        "tracked_code_hashes": tracked_hashes,
        "recovered_input_artifact_hashes": artifact_hashes,
        "blinded_review_commitments": blinded_meta,
        "reproduction_commands": {
            "unit_tests_standard": "python -m unittest MCP/PocketTl0n/test_audit_scorer.py -v",
            "unit_tests_all_pockettl0n": "python -m pytest -q MCP/PocketTl0n",
            "unit_tests_stdlib_only_ci_parity": (
                "python -c \"import sys, unittest; sys.modules['numpy']=None; sys.modules['torch']=None; "
                "suite=unittest.defaultTestLoader.discover('MCP/PocketTl0n', pattern='test_*.py'); "
                "res=unittest.TextTestRunner(verbosity=2).run(suite); assert res.wasSuccessful()\""
            ),
            "cpu_regrade_command": (
                "python -m MCP.PocketTl0n.regrade_audit "
                "--db <LOCAL_CACHE>/ptl_10m.db "
                "--trajectories <LOCAL_CACHE>/gym_run/live_bonsai_trajectories.jsonl "
                "--tasks <LOCAL_CACHE>/gym_run/gym_tasks_frozen.json "
                "--recon-index <LOCAL_CACHE>/gym_run/reconstructed_prompts_index.json "
                "--live-results-public MCP/PocketTl0n/results/live_bonsai_results.json "
                "--gym-results-8k MCP/PocketTl0n/results/gym_results.json "
                "--gym-results-16k MCP/PocketTl0n/results/gym_results_16k_and_pg.json "
                "--server-log <LOCAL_CACHE>/live_e2e_bonsai.log "
                "--gdk-receipt MCP/PocketTl0n/results/live_gdk_bonsai_receipt.json "
                "--dense-dir <LOCAL_CACHE>/dense_10m "
                "--tokenizer-cache <LOCAL_CACHE>/bonsai25_tokenizer.json "
                "--out-dir MCP/PocketTl0n/results/audit "
                "--private-blinded-dir <LOCAL_CACHE>/gym_run/blinded_review "
                "--compute-cpu-matched-proxy"
            ),
        },
        "privacy_and_sanitization_guarantees": [
            "Zero raw private prompts committed to Git.",
            "Zero raw corpus text committed to Git.",
            "Zero raw live model outputs committed to Git.",
            "Zero absolute user filesystem paths or credentials in tracked artifacts.",
            "Blinded review packet & key map stored strictly outside Git; only SHA-256 commitments recorded.",
        ],
    }
    bundle_path = out_dir / "reproduction_bundle.json"
    bundle_path.write_text(json.dumps(bundle_doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"summary_path": str(summary_path), "bundle_path": str(bundle_path), "summary": summary_doc}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="CPU-only forensic regrading of PocketTl0n saved runs")
    p.add_argument("--db", required=True)
    p.add_argument("--trajectories", required=True)
    p.add_argument("--tasks", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--recon-index")
    p.add_argument("--live-results-public")
    p.add_argument("--gym-results-8k")
    p.add_argument("--gym-results-16k")
    p.add_argument("--server-log")
    p.add_argument("--gdk-receipt")
    p.add_argument("--dense-dir")
    p.add_argument("--tokenizer-cache")
    p.add_argument("--private-blinded-dir")
    p.add_argument("--compute-cpu-matched-proxy", action="store_true")
    args = p.parse_args(argv)

    res = run_regrade_audit(
        db_path=Path(args.db),
        trajectories_path=Path(args.trajectories),
        tasks_path=Path(args.tasks),
        out_dir=Path(args.out_dir),
        recon_index_path=Path(args.recon_index) if args.recon_index else None,
        live_results_public_path=Path(args.live_results_public) if args.live_results_public else None,
        gym_results_8k_path=Path(args.gym_results_8k) if args.gym_results_8k else None,
        gym_results_16k_path=Path(args.gym_results_16k) if args.gym_results_16k else None,
        server_log_path=Path(args.server_log) if args.server_log else None,
        gdk_receipt_path=Path(args.gdk_receipt) if args.gdk_receipt else None,
        dense_dir=Path(args.dense_dir) if args.dense_dir else None,
        tokenizer_cache=Path(args.tokenizer_cache) if args.tokenizer_cache else None,
        private_blinded_dir=Path(args.private_blinded_dir) if args.private_blinded_dir else None,
        compute_cpu_matched_proxy=bool(args.compute_cpu_matched_proxy),
    )
    print(f"Wrote {res['summary_path']} and {res['bundle_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
