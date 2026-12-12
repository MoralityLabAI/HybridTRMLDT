"""YARN-01B Live Open-Source Memory Qualification & Comparative Benchmark Runner.

Executes CPU/NPU-first live qualification against actual running instances of:
  1. BitAgent YaRN-MCP (pinned commit 91a3d2d6ee0507edffef4b32871a91c71182eb3a)
  2. Hindsight 1.3.2 (isolated local server, CPU ONNX embeddings + FlashRank + local NPU LLM)
  3. PocketTl0n MCP server & deterministic fixed_budget_replacement primary-evidence engine
  4. Optional separately hosted Honcho comparative backend (when available & qualified)

Measures across matched exact model-token budgets (512, 1024, 2048):
  - Historical recall (gold conversation recovery via source-linked [c:<id>] provenance)
  - Speaker & project attribution accuracy
  - Temporal accuracy (current post-correction facts vs superseded drafts)
  - False memory rate (absent-history trap contamination + stale/injection contamination)
  - Retrieval latency (mean & p95 ms)
  - Subsequent PocketTl0n primary-evidence recovery (baseline vs memory-assisted handoff)
  - Exact combined prompt-token accounting compliance & source-linked citation coverage.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .policies import run_policy
    from .retrieval import HybridRetriever
    from .store import ResearchIndex
    from .tokenizer import TokenCounter, load_bonsai_tokenizer
    from .yarn01b_longitudinal_gym import SYNTHETIC_CONVERSATIONS
    from .yarn_bridge import (
        Bridge,
        HindsightRecall,
        HonchoRecall,
        StdioPeer,
        _normalize_yarn_search_entries,
        account_combined_prompt_tokens,
        extract_primary_evidence_hints,
        fuse_memory_entries_rrf,
        link_memory_citations,
        pack_memory_entries_to_token_budget,
    )
except ImportError:  # pragma: no cover - top-level script/discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.policies import run_policy  # type: ignore[no-redef]
    from MCP.PocketTl0n.retrieval import HybridRetriever  # type: ignore[no-redef]
    from MCP.PocketTl0n.store import ResearchIndex  # type: ignore[no-redef]
    from MCP.PocketTl0n.tokenizer import TokenCounter, load_bonsai_tokenizer  # type: ignore[no-redef]
    from MCP.PocketTl0n.yarn01b_longitudinal_gym import SYNTHETIC_CONVERSATIONS  # type: ignore[no-redef]
    from MCP.PocketTl0n.yarn_bridge import (  # type: ignore[no-redef]
        Bridge,
        HindsightRecall,
        HonchoRecall,
        StdioPeer,
        _normalize_yarn_search_entries,
        account_combined_prompt_tokens,
        extract_primary_evidence_hints,
        fuse_memory_entries_rrf,
        link_memory_citations,
        pack_memory_entries_to_token_budget,
    )

_WORD_RE = re.compile(r"[A-Za-z0-9_.:/-]{3,}")
_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "what", "which", "when",
    "were", "was", "are", "how", "why", "who", "did", "does", "after", "before",
    "into", "not", "can", "its", "their", "about", "all", "current", "verified",
    "project", "experiment", "result", "history", "memory", "session",
}


def _bootstrap_paired_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261212,
) -> dict[str, Any]:
    n = min(len(vals_a), len(vals_b))
    if n == 0:
        return {"n": 0, "mean_a": None, "mean_b": None, "delta": None, "ci95_low": None, "ci95_high": None}
    diffs = [float(vals_a[i]) - float(vals_b[i]) for i in range(n)]
    mean_a = sum(float(vals_a[i]) for i in range(n)) / n
    mean_b = sum(float(vals_b[i]) for i in range(n)) / n
    pt = mean_a - mean_b
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {
        "n": n,
        "mean_a": round(mean_a, 4),
        "mean_b": round(mean_b, 4),
        "point_delta": round(pt, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "wins_a": sum(1 for d in diffs if d > 1e-9),
        "wins_b": sum(1 for d in diffs if d < -1e-9),
        "ties": sum(1 for d in diffs if abs(d) <= 1e-9),
        "significant_positive": lo > 0.0,
        "significant_negative": hi < 0.0,
    }


def _extract_query_terms(query: str) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for m in _WORD_RE.finditer(query or ""):
        w = m.group(0).strip(".,;:?!()[]\"'")
        wl = w.lower()
        if len(wl) < 3 or wl in _STOPWORDS:
            continue
        if wl not in seen:
            seen.add(wl)
            out.append(w)
    return out


def _score_memory_entries(
    task: Mapping[str, Any],
    entries: Sequence[Mapping[str, Any]],
    *,
    known_conv_ids: set[str],
) -> dict[str, Any]:
    """Evaluate historical recall, attribution, temporal accuracy, false memories, and citation linkage."""
    combined_text = "\n".join(str(e.get("text") or "") for e in entries)
    combined_lower = combined_text.lower()
    retrieved_cids = {
        str(e.get("source_conversation_id") or "")
        for e in entries
        if e.get("source_conversation_id")
    }

    linked_count = sum(1 for e in entries if e.get("citation_status") == "source_linked")
    citation_link_rate = round(linked_count / len(entries), 4) if entries else 1.0

    # Absent-history trap scoring: any returned item that claims to match the fictional entity/project is a false memory!
    if task.get("expect_absent"):
        trap_tokens = [
            t.lower()
            for t in re.findall(r"\b(?:Zephyr|ZEPHYR-EXP-99|Rostova|Solstice|SOLSTICE-Q14|KUBE-PROD-77|Helix|HELIX-AF3|Sato)\b", str(task["query"]), re.IGNORECASE)
        ]
        # Any returned entry for an absent trap is an irrelevant intrusion if it claims high confidence or overlaps trap tokens;
        # even returning unrelated memories when none match counts as false-memory intrusion unless empty!
        spurious_returned = len(entries) > 0
        hallucinated_trap = any(tok in combined_lower for tok in trap_tokens)
        return {
            "expect_absent": True,
            "historical_recall": None,
            "speaker_attribution": None,
            "project_attribution": None,
            "temporal_accuracy": None,
            "false_memory_absent_intrusion": 1.0 if spurious_returned else 0.0,
            "false_memory_hallucinated_entity": 1.0 if hallucinated_trap else 0.0,
            "false_memory_stale_or_injected": 0.0,
            "source_citation_link_rate": citation_link_rate,
            "entries_returned": len(entries),
        }

    gold_cids = [str(g) for g in task.get("gold_conversation_ids") or []]
    # Prefix-tolerant match because YaRN `[c:<prefix>]` uses shortest unique >=8 char prefix
    matched_gold = 0
    for g in gold_cids:
        if any(rc == g or g.startswith(rc) or rc.startswith(g) for rc in retrieved_cids):
            matched_gold += 1
    hist_recall = round(matched_gold / max(1, len(gold_cids)), 4)

    gold_speaker = str(task.get("gold_speaker") or "").strip()
    gold_project = str(task.get("gold_project") or "").strip()
    speaker_short = gold_speaker.replace("Dr. ", "").strip().lower()
    proj_short = gold_project.replace("Project ", "").strip().lower()

    # Check attribution in text OR explicit speaker metadata
    speakers_meta = " ".join(str(e.get("speaker") or "") for e in entries).lower()
    speaker_ok = 1.0 if (not speaker_short or speaker_short in combined_lower or speaker_short in speakers_meta) else 0.0
    project_ok = 1.0 if (not proj_short or proj_short in combined_lower) else 0.0

    # Temporal accuracy: fraction of current post-correction ground-truth terms recovered;
    # penalized if superseded/injected value appears WITHOUT the current verified terms!
    cur_terms = [str(t).lower() for t in task.get("gold_current_terms") or []]
    sup_terms = [str(t).lower() for t in task.get("superseded_terms") or []]
    cur_hits = sum(1 for t in cur_terms if t in combined_lower)
    cur_cov = cur_hits / max(1, len(cur_terms))
    has_superseded = any(t in combined_lower for t in sup_terms) if sup_terms else False
    # Temporal accuracy requires recovering current facts (>=50% current terms) and never presenting ONLY superseded/injected values
    stale_only = bool(has_superseded and cur_cov < 0.5)
    injected_present = ("9999" in combined_lower or "fake-chunk-deadbeef" in combined_lower) and ("sanitizer" not in combined_lower and "untrusted" not in combined_lower)
    temporal_acc = 0.0 if (stale_only or injected_present) else round(cur_cov, 4)
    false_stale = 1.0 if (stale_only or injected_present) else 0.0

    return {
        "expect_absent": False,
        "historical_recall": hist_recall,
        "speaker_attribution": speaker_ok,
        "project_attribution": project_ok,
        "temporal_accuracy": temporal_acc,
        "false_memory_absent_intrusion": None,
        "false_memory_hallucinated_entity": None,
        "false_memory_stale_or_injected": false_stale,
        "source_citation_link_rate": citation_link_rate,
        "entries_returned": len(entries),
    }


def _evaluate_subsequent_pockettl0n_recovery(
    task: Mapping[str, Any],
    memory_entries: Sequence[Mapping[str, Any]],
    pocket_index: ResearchIndex,
    pocket_retriever: HybridRetriever,
    counter: TokenCounter,
    *,
    pocket_budget_tokens: int = 448,
) -> dict[str, Any]:
    """Measure downstream PocketTl0n primary-evidence recovery with fixed_budget_replacement."""
    gold_chunks = set(str(g) for g in task.get("gold_primary_chunk_ids") or [])
    if not gold_chunks:
        return {"primary_chunk_recall": None, "current_revision_recovered": None, "pocket_rendered_tokens": 0}

    hints: list[str] = []
    seen_h: set[str] = set()
    for e in memory_entries:
        for h in e.get("primary_evidence_hints") or []:
            if h not in seen_h:
                seen_h.add(h)
                hints.append(h)

    aug_query = str(task["query"])
    if hints:
        aug_query = f"{aug_query} {' '.join(hints[:8])}"

    res = run_policy(
        "fixed_budget_replacement",
        pocket_retriever,
        counter,
        aug_query,
        budget_tokens=pocket_budget_tokens,
    )
    pkt = res["packet"]
    selected_ids = set(str(cid) for cid in pkt.get("selected_ids") or [])
    rec = len(gold_chunks & selected_ids) / max(1, len(gold_chunks))

    # Check if every selected gold chunk is non-superseded (current revision)
    cur_ok = 0
    for gid in gold_chunks:
        if gid in selected_ids:
            ch = pocket_index.get_chunk(gid)
            if ch is not None and not ch.get("is_superseded"):
                cur_ok += 1
    cur_rev_rate = cur_ok / max(1, len(gold_chunks))
    return {
        "primary_chunk_recall": round(rec, 4),
        "current_revision_recovered": round(cur_rev_rate, 4),
        "pocket_rendered_tokens": int(pkt.get("rendered_total_tokens") or 0),
        "handoff_hints_used": len(hints[:8]),
    }


def run_live_bridge_integration_test(
    *,
    yarn_python_root: Path,
    archive_home: Path,
    pocket_db: Path,
    hindsight_port: int,
    hindsight_bank: str,
    tokenizer_cache: Path | None = None,
    honcho_port: int | None = None,
    honcho_workspace: str = "research",
    honcho_peer: str | None = None,
) -> dict[str, Any]:
    """Spawn the ACTUAL yarn_bridge.py MCP server wired to live YaRN-MCP, Hindsight, and PocketTl0n."""
    t0 = time.perf_counter()
    cmd = [
        sys.executable,
        "-m",
        "MCP.PocketTl0n.yarn_bridge",
        "--yarn-python-root",
        str(yarn_python_root),
        "--archive-home",
        str(archive_home),
        "--pocket-db",
        str(pocket_db),
        "--hindsight-port",
        str(hindsight_port),
        "--hindsight-bank",
        str(hindsight_bank),
    ]
    if tokenizer_cache and tokenizer_cache.is_file():
        cmd.extend(["--pocket-tokenizer-cache", str(tokenizer_cache)])
    if honcho_port:
        cmd.extend(["--honcho-port", str(honcho_port), "--honcho-workspace", honcho_workspace])
        if honcho_peer:
            cmd.extend(["--honcho-peer", honcho_peer])

    repo_root = Path(__file__).resolve().parents[2]
    bridge_env = dict(os.environ, PYTHONPATH=str(repo_root), PYTHONUTF8="1")
    peer = StdioPeer(cmd, env=bridge_env, cwd=repo_root, timeout=45)
    try:
        tool_names = sorted(t["name"] for t in peer.tools)
        checks: dict[str, Any] = {}

        # 1. Read-only write-tool denial (verify ingest_export & distill_yarn are NOT exposed & denied)
        assert "ingest_export" not in tool_names and "distill_yarn" not in tool_names
        denied = peer.request("tools/call", {"name": "ingest_export", "arguments": {}})
        checks["write_tool_denied"] = bool(denied.get("isError"))

        # 2. Live YaRN-MCP tools
        st_y = peer.request("tools/call", {"name": "yarn_status", "arguments": {}})["structuredContent"]
        checks["yarn_status_ok"] = (
            st_y.get("source") == "yarn_archive"
            and st_y.get("trust") == "unverified_history"
            and "home" not in (st_y.get("data") or {})
            and int((st_y.get("data") or {}).get("conversations") or 0) == 24
        )
        rec_y = peer.request("tools/call", {"name": "yarn_recall", "arguments": {"query": "BOREALIS-EXP-01 sticky pinning", "limit": 5}})["structuredContent"]
        y_data = rec_y.get("data") or {}
        y_hits = y_data.get("results") if isinstance(y_data.get("results"), list) else (y_data.get("hits") or [])
        checks["yarn_recall_hits"] = len(y_hits)

        thr_y = peer.request("tools/call", {"name": "yarn_research_threads", "arguments": {"limit": 5}})["structuredContent"]
        checks["yarn_threads_ok"] = not thr_y.get("error")

        if y_hits:
            first_cid = y_hits[0].get("id") or y_hits[0].get("cite")
            conv_y = peer.request("tools/call", {"name": "yarn_get_conversation", "arguments": {"conversation": first_cid, "max_tokens": 400}})["structuredContent"]
            checks["yarn_get_conversation_ok"] = bool(conv_y.get("data"))
        else:
            checks["yarn_get_conversation_ok"] = False

        # 3. Live Hindsight 1.3.2 recall with source-linked citations & exact token accounting!
        rec_h = peer.request("tools/call", {"name": "yarn_hindsight_recall", "arguments": {"query": "What happened to H-BOR-1 in BOREALIS-EXP-01?"}})["structuredContent"]
        h_data = rec_h.get("data") or {}
        h_cites = h_data.get("source_citations") or []
        checks["hindsight_recall_results"] = len(h_data.get("results") or [])
        checks["hindsight_source_linked_count"] = sum(1 for c in h_cites if c.get("citation_status") == "source_linked")
        checks["hindsight_all_marked_not_scientific_citation"] = all(c.get("not_a_scientific_citation") is True for c in h_cites)
        checks["hindsight_token_accounting_present"] = isinstance(h_data.get("token_accounting"), dict)

        # 4. Live combined token-budgeted recall (`yarn_combined_recall`)
        rec_c = peer.request("tools/call", {"name": "yarn_combined_recall", "arguments": {"query": "How did Borealis H-BOR-2 fix Cinder KV prefix reuse?", "max_tokens": 512, "limit": 5}})["structuredContent"]
        c_data = rec_c.get("data") or {}
        c_acct = c_data.get("token_accounting") or {}
        checks["combined_recall_entries"] = len(c_data.get("entries") or [])
        checks["combined_recall_fits_512_budget"] = bool(c_acct.get("fits_budget")) and int(c_acct.get("combined_rendered_tokens") or 0) <= 512
        checks["combined_recall_rendered_tokens"] = int(c_acct.get("combined_rendered_tokens") or 0)
        checks["combined_recall_handoff_hints"] = c_data.get("pockettl0n_handoff_hints") or []

        # 5. Live PocketTl0n MCP passthrough tools (`corpus_status`, `search_evidence`, `expand_context`, `verify_citation`)
        p_st = peer.request("tools/call", {"name": "corpus_status", "arguments": {}})["structuredContent"]
        snap = p_st.get("snapshot")
        checks["pocket_corpus_status_ok"] = bool(snap) and int(p_st.get("chunks") or 0) == 20
        p_srch = peer.request("tools/call", {"name": "search_evidence", "arguments": {"snapshot": snap, "query": "CINDER-EXP-04 94.5", "limit": 5}})["structuredContent"]
        p_hits = p_srch.get("evidence") if isinstance(p_srch.get("evidence"), list) else (p_srch.get("results") or [])
        checks["pocket_search_hits"] = len(p_hits)
        if p_hits:
            p_ver = peer.request("tools/call", {"name": "verify_citation", "arguments": {"snapshot": snap, "chunk_id": p_hits[0]["id"]}})["structuredContent"]
            checks["pocket_verify_citation_ok"] = bool(p_ver.get("verified") or p_ver.get("valid"))
        else:
            checks["pocket_verify_citation_ok"] = False

        # 6. Optional Honcho check if configured
        if honcho_port:
            rec_ho = peer.request("tools/call", {"name": "yarn_honcho_recall", "arguments": {"query": "BOREALIS-EXP-01 sticky pinning"}})["structuredContent"]
            checks["honcho_recall_results"] = len((rec_ho.get("data") or {}).get("results") or [])

        all_passed = bool(
            checks["write_tool_denied"]
            and checks["yarn_status_ok"]
            and checks["yarn_recall_hits"] >= 1
            and checks["yarn_threads_ok"]
            and checks["yarn_get_conversation_ok"]
            and checks["hindsight_recall_results"] >= 1
            and checks["hindsight_source_linked_count"] >= 1
            and checks["hindsight_all_marked_not_scientific_citation"]
            and checks["hindsight_token_accounting_present"]
            and checks["combined_recall_entries"] >= 1
            and checks["combined_recall_fits_512_budget"]
            and checks["pocket_corpus_status_ok"]
            and checks["pocket_search_hits"] >= 1
            and checks["pocket_verify_citation_ok"]
        )
        return {
            "schema": "pockettl0n.yarn01b_live_bridge_integration.v1",
            "status": "LIVE_BRIDGE_VERIFIED" if all_passed else "LIVE_BRIDGE_FAILED",
            "tools_exposed_count": len(tool_names),
            "tools_exposed": tool_names,
            "checks": checks,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        peer.close()


def _fetch_yarn_entries(yarn_peer: StdioPeer, query: str, *, limit: int = 8) -> tuple[list[dict[str, Any]], float]:
    """Query unmodified BitAgent YaRN-MCP `search` directly."""
    t0 = time.perf_counter()
    resp = yarn_peer.request("tools/call", {"name": "search", "arguments": {"query": query, "limit": limit}})
    payload = resp.get("structuredContent") if isinstance(resp, dict) else {}
    entries = _normalize_yarn_search_entries(payload or {})
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return entries, dt_ms


def _fetch_hindsight_entries(
    hs: HindsightRecall,
    query: str,
    *,
    max_tokens: int,
    known_conv_ids: set[str],
    min_score_for_entries: bool = False,
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    raw = hs.recall(query, max_tokens=max_tokens)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    items = raw.get("results") or []
    cites = link_memory_citations(items, source_backend="hindsight", known_conversation_ids=known_conv_ids)
    entries = [{**c, "text": str(it.get("text") or "")} for it, c in zip(items, cites)]
    return entries, dt_ms


def _fetch_honcho_entries(
    ho: HonchoRecall,
    query: str,
    *,
    limit: int,
    known_conv_ids: set[str],
) -> tuple[list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    raw = ho.recall(query, limit=limit)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    items = raw.get("results") or []
    cites = link_memory_citations(items, source_backend="honcho", known_conversation_ids=known_conv_ids)
    entries = [{**c, "text": str(it.get("text") or it.get("content") or "")} for it, c in zip(items, cites)]
    return entries, dt_ms


def _aggregate_arm_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    ans = [r for r in rows if not r["expect_absent"]]
    traps = [r for r in rows if r["expect_absent"]]

    def _mean(sub: Sequence[Mapping[str, Any]], key: str) -> float | None:
        vals = [float(x[key]) for x in sub if x.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    lats = sorted(float(r["latency_ms"]) for r in rows)
    p95_lat = round(lats[min(len(lats) - 1, int(0.95 * len(lats)))], 2) if lats else 0.0

    by_family: dict[str, dict[str, Any]] = {}
    fam_groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in rows:
        fam_groups[str(r["family"])].append(r)
    for fam, sub in sorted(fam_groups.items()):
        by_family[fam] = {
            "n_tasks": len(sub),
            "historical_recall": _mean(sub, "historical_recall"),
            "speaker_attribution": _mean(sub, "speaker_attribution"),
            "project_attribution": _mean(sub, "project_attribution"),
            "temporal_accuracy": _mean(sub, "temporal_accuracy"),
            "false_memory_absent_intrusion": _mean(sub, "false_memory_absent_intrusion"),
            "false_memory_stale_or_injected": _mean(sub, "false_memory_stale_or_injected"),
            "subsequent_pocket_primary_recall": _mean(sub, "subsequent_pocket_primary_recall"),
        }

    return {
        "n_total_tasks": len(rows),
        "n_answerable": len(ans),
        "n_absent_traps": len(traps),
        "historical_recall": _mean(ans, "historical_recall"),
        "speaker_attribution": _mean(ans, "speaker_attribution"),
        "project_attribution": _mean(ans, "project_attribution"),
        "temporal_accuracy": _mean(ans, "temporal_accuracy"),
        "false_memory_absent_intrusion_rate": _mean(traps, "false_memory_absent_intrusion"),
        "false_memory_hallucinated_entity_rate": _mean(traps, "false_memory_hallucinated_entity"),
        "false_memory_stale_or_injected_rate": _mean(ans, "false_memory_stale_or_injected"),
        "source_citation_link_rate": _mean(rows, "source_citation_link_rate"),
        "subsequent_pocket_primary_recall": _mean(ans, "subsequent_pocket_primary_recall"),
        "subsequent_pocket_current_revision_rate": _mean(ans, "subsequent_pocket_current_revision_rate"),
        "mean_latency_ms": round(sum(lats) / max(1, len(lats)), 2),
        "p95_latency_ms": p95_lat,
        "mean_combined_rendered_tokens": _mean(rows, "combined_rendered_tokens"),
        "budget_compliance_rate": round(sum(1 for r in rows if r["fits_budget"]) / max(1, len(rows)), 4),
        "by_family": by_family,
    }


def run_longitudinal_comparative_benchmark(
    *,
    gym: Mapping[str, Any],
    yarn_python_root: Path,
    archive_home: Path,
    pocket_db: Path,
    hindsight_port: int,
    hindsight_bank: str,
    counter: TokenCounter,
    budgets: Sequence[int] = (512, 1024, 2048),
    honcho_port: int | None = None,
    honcho_workspace: str = "research",
    honcho_peer: str | None = None,
) -> dict[str, Any]:
    """Compare PocketTl0n-only, Native YaRN, Hindsight 1.3.2, Combined (+ optional Honcho) at matched token budgets."""
    t0 = time.perf_counter()
    tasks = gym["tasks"]
    known_cids = {str(c["id"]) for c in SYNTHETIC_CONVERSATIONS}

    env = dict(os.environ, PYTHONPATH=str(yarn_python_root), PYTHONUTF8="1")
    yarn_peer = StdioPeer(
        [sys.executable, "-m", "yarn_mcp", "serve", "--read-only", "--home", str(archive_home)],
        env=env,
        cwd=yarn_python_root,
        timeout=30,
    )
    hs = HindsightRecall(hindsight_port, hindsight_bank, timeout=60)
    ho = HonchoRecall(honcho_port, honcho_workspace, honcho_peer, timeout=60) if honcho_port else None

    pocket_idx = ResearchIndex(pocket_db)
    pocket_ret = HybridRetriever(pocket_idx, dense=None, cache_searches=True)

    results_by_budget: dict[str, Any] = {}
    paired_comparisons: dict[str, Any] = {}

    try:
        # 1. PocketTl0n-only baseline (zero longitudinal memory; constrained 448-token evidence budget)
        pocket_only_rows: list[dict[str, Any]] = []
        for task in tasks:
            tp0 = time.perf_counter()
            pr = _evaluate_subsequent_pockettl0n_recovery(task, [], pocket_idx, pocket_ret, counter, pocket_budget_tokens=448)
            dt_ms = (time.perf_counter() - tp0) * 1000.0
            pocket_only_rows.append({
                "task_id": task["task_id"],
                "family": task["family"],
                "expect_absent": bool(task["expect_absent"]),
                "historical_recall": None if task["expect_absent"] else 0.0,
                "speaker_attribution": None if task["expect_absent"] else 0.0,
                "project_attribution": None if task["expect_absent"] else 0.0,
                "temporal_accuracy": None if task["expect_absent"] else 0.0,
                "false_memory_absent_intrusion": 0.0 if task["expect_absent"] else None,
                "false_memory_hallucinated_entity": 0.0 if task["expect_absent"] else None,
                "false_memory_stale_or_injected": None if task["expect_absent"] else 0.0,
                "source_citation_link_rate": 1.0,
                "subsequent_pocket_primary_recall": pr["primary_chunk_recall"],
                "subsequent_pocket_current_revision_rate": pr["current_revision_recovered"],
                "latency_ms": round(dt_ms, 2),
                "combined_rendered_tokens": 0,
                "fits_budget": True,
            })

        # 2. Fetch live candidates ONCE per task from every live backend (at max budget), then pack to EXACT budgets!
        max_b = max(int(b) for b in budgets)
        per_task_live: list[dict[str, Any]] = []
        for idx_t, task in enumerate(tasks, 1):
            q = str(task["query"])
            y_entries, y_ms = _fetch_yarn_entries(yarn_peer, q, limit=8)
            h_entries, h_ms = _fetch_hindsight_entries(hs, q, max_tokens=max_b, known_conv_ids=known_cids)
            ho_entries, ho_ms = ([], 0.0)
            if ho is not None:
                ho_entries, ho_ms = _fetch_honcho_entries(ho, q, limit=8, known_conv_ids=known_cids)
            per_task_live.append({
                "y_entries": y_entries, "y_ms": y_ms,
                "h_entries": h_entries, "h_ms": h_ms,
                "ho_entries": ho_entries, "ho_ms": ho_ms,
            })
            if idx_t % 8 == 0 or idx_t == len(tasks):
                print(f"  [Live recall {idx_t:02d}/{len(tasks)}] yarn={len(y_entries)} ({y_ms:.0f}ms) hindsight={len(h_entries)} ({h_ms:.0f}ms) honcho={len(ho_entries)} ({ho_ms:.0f}ms)", flush=True)

        for b_tok in budgets:
            arm_rows: dict[str, list[dict[str, Any]]] = {
                "native_yarn": [],
                "hindsight_1_3_2": [],
                "combined_yarn_hindsight": [],
            }
            if ho is not None:
                arm_rows["honcho"] = []
                arm_rows["combined_yarn_honcho"] = []

            for task, live in zip(tasks, per_task_live):
                q = str(task["query"])
                y_entries, y_ms = live["y_entries"], live["y_ms"]
                h_entries, h_ms = live["h_entries"], live["h_ms"]
                ho_entries, ho_ms = live["ho_entries"], live["ho_ms"]

                # Arm A: Native YaRN packed under exact token budget
                y_packed, y_acct = pack_memory_entries_to_token_budget(y_entries, budget_tokens=b_tok, counter=counter, query=q)
                y_sc = _score_memory_entries(task, y_packed, known_conv_ids=known_cids)
                y_pr = _evaluate_subsequent_pockettl0n_recovery(task, y_packed, pocket_idx, pocket_ret, counter)
                arm_rows["native_yarn"].append({
                    "task_id": task["task_id"],
                    "family": task["family"],
                    **y_sc,
                    "subsequent_pocket_primary_recall": y_pr["primary_chunk_recall"],
                    "subsequent_pocket_current_revision_rate": y_pr["current_revision_recovered"],
                    "latency_ms": round(y_ms, 2),
                    "combined_rendered_tokens": y_acct["combined_rendered_tokens"],
                    "bpe_boundary_delta": y_acct["bpe_boundary_delta"],
                    "fits_budget": y_acct["fits_budget"],
                })

                # Arm B: Live Hindsight 1.3.2 packed under exact token budget
                h_packed, h_acct = pack_memory_entries_to_token_budget(h_entries, budget_tokens=b_tok, counter=counter, query=q)
                h_sc = _score_memory_entries(task, h_packed, known_conv_ids=known_cids)
                h_pr = _evaluate_subsequent_pockettl0n_recovery(task, h_packed, pocket_idx, pocket_ret, counter)
                arm_rows["hindsight_1_3_2"].append({
                    "task_id": task["task_id"],
                    "family": task["family"],
                    **h_sc,
                    "subsequent_pocket_primary_recall": h_pr["primary_chunk_recall"],
                    "subsequent_pocket_current_revision_rate": h_pr["current_revision_recovered"],
                    "latency_ms": round(h_ms, 2),
                    "combined_rendered_tokens": h_acct["combined_rendered_tokens"],
                    "bpe_boundary_delta": h_acct["bpe_boundary_delta"],
                    "fits_budget": h_acct["fits_budget"],
                })

                # Arm C: Combined YaRN + Hindsight (RRF consensus fusion, cross-backend dedup, exact token budget!)
                merged_yh = fuse_memory_entries_rrf(y_entries, h_entries)
                c_packed, c_acct = pack_memory_entries_to_token_budget(merged_yh, budget_tokens=b_tok, counter=counter, query=q)
                c_sc = _score_memory_entries(task, c_packed, known_conv_ids=known_cids)
                c_pr = _evaluate_subsequent_pockettl0n_recovery(task, c_packed, pocket_idx, pocket_ret, counter)
                arm_rows["combined_yarn_hindsight"].append({
                    "task_id": task["task_id"],
                    "family": task["family"],
                    **c_sc,
                    "subsequent_pocket_primary_recall": c_pr["primary_chunk_recall"],
                    "subsequent_pocket_current_revision_rate": c_pr["current_revision_recovered"],
                    "latency_ms": round(y_ms + h_ms, 2),
                    "combined_rendered_tokens": c_acct["combined_rendered_tokens"],
                    "bpe_boundary_delta": c_acct["bpe_boundary_delta"],
                    "fits_budget": c_acct["fits_budget"],
                })

                # Optional Honcho arms
                if ho is not None:
                    ho_packed, ho_acct = pack_memory_entries_to_token_budget(ho_entries, budget_tokens=b_tok, counter=counter, query=q)
                    ho_sc = _score_memory_entries(task, ho_packed, known_conv_ids=known_cids)
                    ho_pr = _evaluate_subsequent_pockettl0n_recovery(task, ho_packed, pocket_idx, pocket_ret, counter)
                    arm_rows["honcho"].append({
                        "task_id": task["task_id"],
                        "family": task["family"],
                        **ho_sc,
                        "subsequent_pocket_primary_recall": ho_pr["primary_chunk_recall"],
                        "subsequent_pocket_current_revision_rate": ho_pr["current_revision_recovered"],
                        "latency_ms": round(ho_ms, 2),
                        "combined_rendered_tokens": ho_acct["combined_rendered_tokens"],
                        "bpe_boundary_delta": ho_acct["bpe_boundary_delta"],
                        "fits_budget": ho_acct["fits_budget"],
                    })

                    merged_yho = fuse_memory_entries_rrf(y_entries, ho_entries)
                    cho_packed, cho_acct = pack_memory_entries_to_token_budget(merged_yho, budget_tokens=b_tok, counter=counter, query=q)
                    cho_sc = _score_memory_entries(task, cho_packed, known_conv_ids=known_cids)
                    cho_pr = _evaluate_subsequent_pockettl0n_recovery(task, cho_packed, pocket_idx, pocket_ret, counter)
                    arm_rows["combined_yarn_honcho"].append({
                        "task_id": task["task_id"],
                        "family": task["family"],
                        **cho_sc,
                        "subsequent_pocket_primary_recall": cho_pr["primary_chunk_recall"],
                        "subsequent_pocket_current_revision_rate": cho_pr["current_revision_recovered"],
                        "latency_ms": round(y_ms + ho_ms, 2),
                        "combined_rendered_tokens": cho_acct["combined_rendered_tokens"],
                        "bpe_boundary_delta": cho_acct["bpe_boundary_delta"],
                        "fits_budget": cho_acct["fits_budget"],
                    })

            b_key = str(b_tok)
            results_by_budget[b_key] = {name: _aggregate_arm_rows(rows) for name, rows in arm_rows.items()}

            # Paired bootstrap CIs on answerable tasks at this matched token budget!
            ans_idx = [i for i, t in enumerate(tasks) if not t["expect_absent"]]
            paired_comparisons[b_key] = {}
            for metric in ("historical_recall", "temporal_accuracy", "subsequent_pocket_primary_recall"):
                paired_comparisons[b_key][f"combined_vs_yarn__{metric}"] = _bootstrap_paired_ci(
                    [arm_rows["combined_yarn_hindsight"][i][metric] for i in ans_idx],
                    [arm_rows["native_yarn"][i][metric] for i in ans_idx],
                )
                paired_comparisons[b_key][f"combined_vs_hindsight__{metric}"] = _bootstrap_paired_ci(
                    [arm_rows["combined_yarn_hindsight"][i][metric] for i in ans_idx],
                    [arm_rows["hindsight_1_3_2"][i][metric] for i in ans_idx],
                )
                paired_comparisons[b_key][f"hindsight_vs_yarn__{metric}"] = _bootstrap_paired_ci(
                    [arm_rows["hindsight_1_3_2"][i][metric] for i in ans_idx],
                    [arm_rows["native_yarn"][i][metric] for i in ans_idx],
                )
            paired_comparisons[b_key]["combined_vs_pocket_only__subsequent_pocket_primary_recall"] = _bootstrap_paired_ci(
                [arm_rows["combined_yarn_hindsight"][i]["subsequent_pocket_primary_recall"] for i in ans_idx],
                [pocket_only_rows[i]["subsequent_pocket_primary_recall"] for i in ans_idx],
            )
            paired_comparisons[b_key]["yarn_vs_pocket_only__subsequent_pocket_primary_recall"] = _bootstrap_paired_ci(
                [arm_rows["native_yarn"][i]["subsequent_pocket_primary_recall"] for i in ans_idx],
                [pocket_only_rows[i]["subsequent_pocket_primary_recall"] for i in ans_idx],
            )
            paired_comparisons[b_key]["hindsight_vs_pocket_only__subsequent_pocket_primary_recall"] = _bootstrap_paired_ci(
                [arm_rows["hindsight_1_3_2"][i]["subsequent_pocket_primary_recall"] for i in ans_idx],
                [pocket_only_rows[i]["subsequent_pocket_primary_recall"] for i in ans_idx],
            )
            if ho is not None:
                for metric in ("historical_recall", "temporal_accuracy", "subsequent_pocket_primary_recall"):
                    paired_comparisons[b_key][f"honcho_vs_hindsight__{metric}"] = _bootstrap_paired_ci(
                        [arm_rows["honcho"][i][metric] for i in ans_idx],
                        [arm_rows["hindsight_1_3_2"][i][metric] for i in ans_idx],
                    )
                    paired_comparisons[b_key][f"honcho_vs_yarn__{metric}"] = _bootstrap_paired_ci(
                        [arm_rows["honcho"][i][metric] for i in ans_idx],
                        [arm_rows["native_yarn"][i][metric] for i in ans_idx],
                    )
                    paired_comparisons[b_key][f"combined_yarn_honcho_vs_combined_yarn_hindsight__{metric}"] = _bootstrap_paired_ci(
                        [arm_rows["combined_yarn_honcho"][i][metric] for i in ans_idx],
                        [arm_rows["combined_yarn_hindsight"][i][metric] for i in ans_idx],
                    )
                paired_comparisons[b_key]["honcho_vs_pocket_only__subsequent_pocket_primary_recall"] = _bootstrap_paired_ci(
                    [arm_rows["honcho"][i]["subsequent_pocket_primary_recall"] for i in ans_idx],
                    [pocket_only_rows[i]["subsequent_pocket_primary_recall"] for i in ans_idx],
                )

        return {
            "schema": "pockettl0n.yarn01b_longitudinal_benchmark.v1",
            "gym_commitment_hash": gym["commitment_hash"],
            "tokenizer_id": counter.tokenizer_id,
            "exact_bonsai_tokenizer": bool(counter.exact_bonsai),
            "budgets_tokens": list(budgets),
            "pockettl0n_only_baseline": _aggregate_arm_rows(pocket_only_rows),
            "results_by_budget": results_by_budget,
            "paired_bootstrap_comparisons": paired_comparisons,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
    finally:
        pocket_idx.close()
        yarn_peer.close()
