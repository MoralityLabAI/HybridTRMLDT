#!/usr/bin/env python3
"""Independent public-safe auditor for PG-VEC-12 external SciFact dev runs.

Reads private evaluation JSON, watchdog receipt, and converted SciFact dev
qrels/corpus inside WORK, recomputes all retrieval/candidate/timing metrics
from scratch, verifies all integrity gates, and emits a public-safe aggregate
JSON (zero corpus/query text, zero raw per-query records, zero private paths).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

ARMS = ("bm25", "graph", "pairwise_17", "pairwise_29")
EXPECTED_ARCHIVE_SHA256 = (
    "11c621288d41ac144d29b13b0f8503b3820b7d6e8b1f6ff24dff335c196d76be"
)
WATCHDOG_LIMIT_MIB = 2048.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus_index_map(corpus_path: Path) -> dict[str, int]:
    mapping: dict[str, int] = {}
    with corpus_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            obj = json.loads(line)
            doc_id = str(obj.get("_id", obj.get("doc_id", obj.get("id"))))
            mapping[doc_id] = idx
    return mapping


def load_qrels(qrels_path: Path, doc_to_idx: dict[str, int]) -> dict[str, set[int]]:
    qrels: dict[str, set[int]] = {}
    with qrels_path.open("r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            qid, did, rel = parts[0], parts[1], float(parts[2])
            if rel > 0 and did in doc_to_idx:
                qrels.setdefault(qid, set()).add(doc_to_idx[did])
    return qrels


def dcg_at_k(ranked: list[int], positives: set[int], k: int = 10) -> float:
    score = 0.0
    for i, doc_idx in enumerate(ranked[:k]):
        if doc_idx in positives:
            score += 1.0 / math.log2(i + 2.0)
    return score


def ideal_dcg_at_k(num_pos: int, k: int = 10) -> float:
    m = min(num_pos, k)
    return sum(1.0 / math.log2(i + 2.0) for i in range(m))


def ndcg_at_k(ranked: list[int], positives: set[int], k: int = 10) -> float:
    idcg = ideal_dcg_at_k(len(positives), k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(ranked, positives, k) / idcg


def recall_at_k(ranked: list[int], positives: set[int], k: int = 10) -> float:
    if not positives:
        return 0.0
    hits = sum(1 for d in ranked[:k] if d in positives)
    return hits / len(positives)


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    idx = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def paired_contrast(a: list[float], b: list[float]) -> dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    if n == 0:
        return {"n": 0}
    diffs = [x - y for x, y in zip(a, b)]
    mean_d = statistics.fmean(diffs)
    med_d = statistics.median(diffs)
    std_d = statistics.stdev(diffs) if n > 1 else 0.0
    wins = sum(1 for d in diffs if d > 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    ties = n - wins - losses
    return {
        "n": n,
        "mean_diff": mean_d,
        "median_diff": med_d,
        "std_diff": std_d,
        "min_diff": min(diffs),
        "max_diff": max(diffs),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def audit_run(
    work_dir: Path,
    eval_path: Path,
    watch_path: Path,
    expected_queries: int,
) -> dict[str, Any]:
    eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
    watch_data = json.loads(watch_path.read_text(encoding="utf-8"))
    ds_dir = work_dir / "datasets" / "neon_scifact_dev"

    # 1. Watchdog & top-level status checks
    assert eval_data["status"] == "EXTERNAL_DEV_ONLY", eval_data["status"]
    assert watch_data["status"] == "COMPLETE", watch_data["status"]
    assert watch_data["exit"] == 0, watch_data["exit"]
    assert watch_data["watchdog_mib"] == int(WATCHDOG_LIMIT_MIB)
    peak_rss_eval = float(eval_data["peak_rss_mib"])
    peak_rss_watch = float(watch_data["peak_rss_mib"])
    peak_rss_max = max(peak_rss_eval, peak_rss_watch)
    assert math.isfinite(peak_rss_eval) and math.isfinite(peak_rss_watch)
    assert peak_rss_max <= WATCHDOG_LIMIT_MIB

    # 2. Digest verification
    prov = eval_data["provenance"]
    assert prov["archive_sha256"] == EXPECTED_ARCHIVE_SHA256
    for rel, expected_h in eval_data["data_sha256"].items():
        actual_h = sha256_file(ds_dir / rel)
        assert actual_h == expected_h, f"data hash mismatch for {rel}"
    pilot12_path = work_dir / "MCP" / "vectorbench_gym" / "pilot12.py"
    if pilot12_path.exists():
        assert sha256_file(pilot12_path) == eval_data["source_sha256"]

    # 3. Cardinalities
    queries = int(eval_data["queries"])
    reps = int(eval_data["reps"])
    docs = int(eval_data["docs"])
    assert queries == expected_queries, f"expected {expected_queries} queries, got {queries}"
    assert reps == 2
    rows = eval_data["rows"]
    timings = eval_data["timings"]
    assert len(rows) == queries * len(ARMS), f"rows={len(rows)}"
    assert len(timings) == queries * len(ARMS) * reps, f"timings={len(timings)}"

    # 4. Load qrels and recompute every metric
    doc_to_idx = load_corpus_index_map(ds_dir / "corpus.jsonl")
    assert len(doc_to_idx) == docs
    qrels = load_qrels(ds_dir / "qrels" / "dev.tsv", doc_to_idx)

    by_arm_q: dict[str, dict[str, dict[str, Any]]] = {a: {} for a in ARMS}
    for r in rows:
        arm = r["arm"]
        qi = str(r["qi"])
        assert arm in by_arm_q
        assert qi not in by_arm_q[arm], f"duplicate ({arm}, {qi})"
        by_arm_q[arm][qi] = r

    qids = sorted(by_arm_q["bm25"].keys())
    assert len(qids) == queries
    for arm in ARMS:
        assert sorted(by_arm_q[arm].keys()) == qids

    max_ndcg_err = 0.0
    max_recall_err = 0.0
    max_cand_rec_err = 0.0
    max_cand_ceil_err = 0.0
    pool_sizes: list[int] = []
    fallback_parity_checked = 0
    pool_parity_checked = 0
    zero_known_queries = 0

    for qi in qids:
        pos = qrels[qi]
        assert len(pos) > 0, f"query {qi} has no positive qrels"
        bm25_row = by_arm_q["bm25"][qi]
        if bm25_row["known_terms"] == 0:
            zero_known_queries += 1

        # Pool parity across pairwise_17 and pairwise_29
        p17 = by_arm_q["pairwise_17"][qi]
        p29 = by_arm_q["pairwise_29"][qi]
        assert p17["mode"] == p29["mode"], f"mode mismatch on {qi}"
        assert p17["pool"] == p29["pool"], f"pool mismatch on {qi}"
        if p17["mode"] == "neural":
            pool_parity_checked += 1

        for arm in ARMS:
            r = by_arm_q[arm][qi]
            rank = r["rank"]
            assert len(rank) == len(set(rank)), f"duplicate docs in rank ({arm}, {qi})"
            assert len(rank) <= 10
            assert all(0 <= d < docs for d in rank)

            re_ndcg = ndcg_at_k(rank, pos, 10)
            re_rec = recall_at_k(rank, pos, 10)
            assert math.isfinite(re_ndcg) and math.isfinite(re_rec)
            max_ndcg_err = max(max_ndcg_err, abs(re_ndcg - float(r["ndcg"])))
            max_recall_err = max(max_recall_err, abs(re_rec - float(r["recall10"])))
            assert abs(re_ndcg - float(r["ndcg"])) < 1e-12
            assert abs(re_rec - float(r["recall10"])) < 1e-12

            if r["mode"] == "neural":
                pool = r["pool"]
                assert isinstance(pool, list) and len(pool) > 0
                assert len(pool) == len(set(pool))
                assert all(0 <= d < docs for d in pool)
                pool_set = set(pool)
                assert all(d in pool_set for d in rank), f"rank outside pool ({arm}, {qi})"
                if arm == "pairwise_17":
                    pool_sizes.append(len(pool))
                in_pool_pos = len(pos & pool_set)
                re_cand_rec = in_pool_pos / len(pos)
                re_cand_ceil = ideal_dcg_at_k(in_pool_pos, 10) / ideal_dcg_at_k(len(pos), 10)
                max_cand_rec_err = max(max_cand_rec_err, abs(re_cand_rec - float(r["candidate_recall"])))
                max_cand_ceil_err = max(max_cand_ceil_err, abs(re_cand_ceil - float(r["candidate_ceiling"])))
                assert abs(re_cand_rec - float(r["candidate_recall"])) < 1e-12
                assert abs(re_cand_ceil - float(r["candidate_ceiling"])) < 1e-12
            else:
                assert r["pool"] is None
                assert r["candidate_recall"] is None
                assert r["candidate_ceiling"] is None
                if arm in ("pairwise_17", "pairwise_29"):
                    assert r["mode"] in ("oov", "length")
                    assert rank == bm25_row["rank"], f"fallback parity failed ({arm}, {qi})"
                    fallback_parity_checked += 1

    # 5. Timings audit
    timings_by_arm_q: dict[str, dict[str, list[float]]] = {a: {} for a in ARMS}
    for t in timings:
        arm = t["arm"]
        qi = str(t["qi"])
        ns = int(t["cpu_ns"])
        assert ns >= 0
        timings_by_arm_q[arm].setdefault(qi, []).append(ns / 1e6)

    for arm in ARMS:
        assert sorted(timings_by_arm_q[arm].keys()) == qids
        for qi in qids:
            assert len(timings_by_arm_q[arm][qi]) == reps

    # 6. Vocabulary coverage (from bm25 rows, identical across arms)
    total_unique_terms = sum(int(by_arm_q["bm25"][qi]["unique_analyzer_terms"]) for qi in qids)
    total_known_terms = sum(int(by_arm_q["bm25"][qi]["known_terms"]) for qi in qids)
    total_oov_terms = sum(int(by_arm_q["bm25"][qi]["oov_terms"]) for qi in qids)
    assert total_known_terms + total_oov_terms == total_unique_terms
    queries_with_any_oov = sum(1 for qi in qids if by_arm_q["bm25"][qi]["oov_terms"] > 0)
    known_term_counts = [int(by_arm_q["bm25"][qi]["known_terms"]) for qi in qids]
    over_neural_cap = sum(1 for c in known_term_counts if c > 16)
    over_graph_cap = sum(1 for c in known_term_counts if c > 32)

    # 7. Per-arm aggregates (total, neural-eligible-only, fallback-only)
    eligible_qids = [qi for qi in qids if by_arm_q["pairwise_17"][qi]["mode"] == "neural"]
    fallback_qids = [qi for qi in qids if by_arm_q["pairwise_17"][qi]["mode"] != "neural"]

    arm_reports: dict[str, Any] = {}
    for arm in ARMS:
        all_ndcg = [float(by_arm_q[arm][qi]["ndcg"]) for qi in qids]
        all_rec = [float(by_arm_q[arm][qi]["recall10"]) for qi in qids]
        elig_ndcg = [float(by_arm_q[arm][qi]["ndcg"]) for qi in eligible_qids]
        elig_rec = [float(by_arm_q[arm][qi]["recall10"]) for qi in eligible_qids]
        fb_ndcg = [float(by_arm_q[arm][qi]["ndcg"]) for qi in fallback_qids]
        fb_rec = [float(by_arm_q[arm][qi]["recall10"]) for qi in fallback_qids]

        modes_count: dict[str, int] = {}
        for qi in qids:
            m = by_arm_q[arm][qi]["mode"]
            modes_count[m] = modes_count.get(m, 0) + 1

        # Match pilot12 summary timing definition (per-query min/mean or all samples)
        all_lat_ms = [ms for qi in qids for ms in timings_by_arm_q[arm][qi]]
        per_q_mean_ms = [statistics.fmean(timings_by_arm_q[arm][qi]) for qi in qids]
        rep0_sum_s = sum(timings_by_arm_q[arm][qi][0] for qi in qids) / 1000.0
        rep1_sum_s = sum(timings_by_arm_q[arm][qi][1] for qi in qids) / 1000.0

        # Verify against eval_data["summary"][arm]
        s_arm = eval_data["summary"][arm]
        assert abs(statistics.fmean(all_ndcg) - float(s_arm["ndcg"])) < 1e-12
        assert abs(statistics.fmean(all_rec) - float(s_arm["recall10"])) < 1e-12

        cand_rec_vals = [
            float(by_arm_q[arm][qi]["candidate_recall"])
            for qi in eligible_qids
            if by_arm_q[arm][qi]["candidate_recall"] is not None
        ]
        cand_ceil_vals = [
            float(by_arm_q[arm][qi]["candidate_ceiling"])
            for qi in eligible_qids
            if by_arm_q[arm][qi]["candidate_ceiling"] is not None
        ]

        arm_reports[arm] = {
            "total_queries": len(qids),
            "eligible_queries": len(eligible_qids) if arm in ("pairwise_17", "pairwise_29") else 0,
            "fallback_queries": len(fallback_qids) if arm in ("pairwise_17", "pairwise_29") else 0,
            "fallback_rate": (len(fallback_qids) / len(qids)) if arm in ("pairwise_17", "pairwise_29") else 0.0,
            "modes": modes_count,
            "ndcg10_all": statistics.fmean(all_ndcg),
            "recall10_all": statistics.fmean(all_rec),
            "ndcg10_on_neural_eligible": statistics.fmean(elig_ndcg) if elig_ndcg else None,
            "recall10_on_neural_eligible": statistics.fmean(elig_rec) if elig_rec else None,
            "ndcg10_on_fallback": statistics.fmean(fb_ndcg) if fb_ndcg else None,
            "recall10_on_fallback": statistics.fmean(fb_rec) if fb_rec else None,
            "candidate_recall_eligible": statistics.fmean(cand_rec_vals) if cand_rec_vals else None,
            "candidate_ceiling_ndcg10_eligible": statistics.fmean(cand_ceil_vals) if cand_ceil_vals else None,
            "ranking_efficiency_eligible": (
                statistics.fmean(elig_ndcg) / statistics.fmean(cand_ceil_vals)
                if (elig_ndcg and cand_ceil_vals and statistics.fmean(cand_ceil_vals) > 0)
                else None
            ),
            "latency_ms_summary_median": float(s_arm["median_cpu_ms"]),
            "latency_ms_summary_p95": float(s_arm["p95_cpu_ms"]),
            "latency_ms_all_samples_median": statistics.median(all_lat_ms),
            "latency_ms_all_samples_p95": percentile(all_lat_ms, 95.0),
            "latency_ms_all_samples_mean": statistics.fmean(all_lat_ms),
            "latency_ms_per_query_mean_median": statistics.median(per_q_mean_ms),
            "aggregate_cpu_s_rep0": rep0_sum_s,
            "aggregate_cpu_s_rep1": rep1_sum_s,
            "aggregate_cpu_s_mean_across_reps": 0.5 * (rep0_sum_s + rep1_sum_s),
        }

    # 8. Paired per-query contrasts (descriptive only)
    pairs = [
        ("graph", "bm25"),
        ("pairwise_17", "bm25"),
        ("pairwise_29", "bm25"),
        ("pairwise_17", "graph"),
        ("pairwise_29", "graph"),
        ("pairwise_17", "pairwise_29"),
    ]
    contrasts_all: dict[str, Any] = {}
    contrasts_eligible: dict[str, Any] = {}
    for a, b in pairs:
        key = f"{a}_minus_{b}"
        contrasts_all[key] = paired_contrast(
            [float(by_arm_q[a][qi]["ndcg"]) for qi in qids],
            [float(by_arm_q[b][qi]["ndcg"]) for qi in qids],
        )
        contrasts_eligible[key] = paired_contrast(
            [float(by_arm_q[a][qi]["ndcg"]) for qi in eligible_qids],
            [float(by_arm_q[b][qi]["ndcg"]) for qi in eligible_qids],
        )

    return {
        "audit_status": "PASS",
        "eval_status": eval_data["status"],
        "watchdog_status": watch_data["status"],
        "watchdog_limit_mib": WATCHDOG_LIMIT_MIB,
        "peak_rss_eval_mib": peak_rss_eval,
        "peak_rss_watch_mib": peak_rss_watch,
        "peak_rss_max_mib": peak_rss_max,
        "peak_rss_pct_of_watchdog": 100.0 * peak_rss_max / WATCHDOG_LIMIT_MIB,
        "within_70pct_gate": peak_rss_max <= 0.7 * WATCHDOG_LIMIT_MIB,
        "wall_s": float(watch_data["wall_s"]),
        "cardinalities": {
            "docs": docs,
            "queries_evaluated": queries,
            "reps": reps,
            "ranking_rows": len(rows),
            "timing_rows": len(timings),
            "neural_eligible_queries": len(eligible_qids),
            "fallback_queries": len(fallback_qids),
            "pool_size_min": min(pool_sizes) if pool_sizes else None,
            "pool_size_median": statistics.median(pool_sizes) if pool_sizes else None,
            "pool_size_max": max(pool_sizes) if pool_sizes else None,
        },
        "recomputation_checks": {
            "max_ndcg10_abs_err": max_ndcg_err,
            "max_recall10_abs_err": max_recall_err,
            "max_candidate_recall_abs_err": max_cand_rec_err,
            "max_candidate_ceiling_abs_err": max_cand_ceil_err,
            "fallback_bm25_parity_rows_verified": fallback_parity_checked,
            "pairwise_pool_parity_queries_verified": pool_parity_checked,
        },
        "vocabulary_coverage": {
            "total_unique_analyzer_terms": total_unique_terms,
            "total_known_terms": total_known_terms,
            "total_oov_terms": total_oov_terms,
            "known_term_fraction": total_known_terms / total_unique_terms if total_unique_terms else 0.0,
            "oov_term_fraction": total_oov_terms / total_unique_terms if total_unique_terms else 0.0,
            "queries_with_any_oov": queries_with_any_oov,
            "queries_all_oov": zero_known_queries,
            "queries_over_neural_cap_16": over_neural_cap,
            "queries_over_graph_cap_32": over_graph_cap,
            "known_terms_min": min(known_term_counts),
            "known_terms_median": statistics.median(known_term_counts),
            "known_terms_max": max(known_term_counts),
        },
        "index": eval_data["index"],
        "index_cpu_s": float(eval_data["index_cpu_s"]),
        "provenance": prov,
        "digests": {
            "source_sha256": eval_data["source_sha256"],
            "checkpoint_sha256": eval_data["checkpoint_sha256"],
            "data_sha256": eval_data["data_sha256"],
            "eval_json_sha256": sha256_file(eval_path),
            "watch_json_sha256": sha256_file(watch_path),
        },
        "arms": arm_reports,
        "paired_ndcg10_contrasts_all": contrasts_all,
        "paired_ndcg10_contrasts_neural_eligible": contrasts_eligible,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--eval-json", required=True, type=Path)
    ap.add_argument("--watch-json", required=True, type=Path)
    ap.add_argument("--expected-queries", required=True, type=int)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    result = audit_run(args.work, args.eval_json, args.watch_json, args.expected_queries)
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
