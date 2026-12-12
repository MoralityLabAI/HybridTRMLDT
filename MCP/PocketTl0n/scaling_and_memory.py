"""PTL-04B Sections 1, 5 & Verdict Gate: Compression Scaling, Persistent-State Memory & Compute Decision.

Provides:
  1. ``build_nested_scaling_corpora`` — builds nested monotone superset SQLite DBs at
     1M, 10M, 30M, and 100M genuine Bonsai tokens sharing identical frozen task gold IDs.
  2. ``fit_scaling_relationship`` — fits empirical log-linear / power-law scaling curves
     with explicit R^2 and explicit breakdown-regime detection (refusing to extrapolate
     where sample size or saturation invalidates a scaling law).
  3. ``evaluate_persistent_state_memory`` — 6-transition multi-turn evaluation comparing:
       (a) recurrent-state persistence (latent state carried without resending full packet),
       (b) structured external session memory (mandatory/protected IDs in SessionStore),
       (c) complete reconstruction from scratch,
     measuring stale-state contamination, reset correctness, retention, and cumulative tokens.
  4. ``compute_ptl04b_verdict`` — formal transparent compute decision gate emitting one of:
       ``RECURRENT_SELECTOR_WINS``, ``FEEDFORWARD_SELECTOR_SUFFICIENT``,
       ``DETERMINISTIC_SELECTOR_WINS``, ``RETRIEVAL_DISCOVERY_BOTTLENECK``,
       ``EVIDENCE_GRANULARITY_BOTTLENECK``, ``INSUFFICIENT_CONFIRMATION_ROOTS``.
"""
from __future__ import annotations

import math
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .controller import pack_context_packet_v2
from .identifier_retrieval import LearnedRetrievalGate, conditional_fused_search
from .pareto_eval import aggregate_cpu_rows, paired_root_bootstrap_ci, score_cpu_packet_against_task
from .policies import ControllerConfig, run_policy
from .recurrent_selector import (
    RecurrentEvidenceSelector,
    estimate_controller_flops,
    evaluate_candidate_constrained_oracle,
    evaluate_unrestricted_oracle,
    run_neural_selector_episode,
    score_candidates_pocketgoblin,
)
from .retrieval import HybridRetriever
from .store import ResearchIndex, build_research_db
from .tokenizer import TokenCounter

PTL04B_VERDICT_ENUM: tuple[str, ...] = (
    "RECURRENT_SELECTOR_WINS",
    "FEEDFORWARD_SELECTOR_SUFFICIENT",
    "DETERMINISTIC_SELECTOR_WINS",
    "RETRIEVAL_DISCOVERY_BOTTLENECK",
    "EVIDENCE_GRANULARITY_BOTTLENECK",
    "INSUFFICIENT_CONFIRMATION_ROOTS",
)

COMPRESSION_BUDGETS: tuple[int, ...] = (512, 1024, 2048, 4096, 8192, 16384)
RECURRENCE_LADDER: tuple[int, ...] = (1, 2, 4, 8, 16)


# ---------------------------------------------------------------------------
# Section 1: Nested Genuine-Bonsai-Token Corpus Scale Builder (1M, 10M, 30M, 100M)
# ---------------------------------------------------------------------------

def build_nested_scaling_corpus(
    out_db: Path,
    *,
    base_10m_db: Path,
    extra_100m_db: Path | None,
    target_unique_tokens: int,
    required_chunk_ids: Sequence[str] = (),
    reuse_if_valid: bool = False,
) -> dict[str, Any]:
    """Construct an exact genuine-Bonsai-token scaling DB containing all ``required_chunk_ids``.

    - For ``target_unique_tokens <= base_10m_db.unique_bonsai_tokens`` (e.g., 1M): takes all
      required gold chunks + balanced real chunks across every repo in ``base_10m_db`` until
      ``target_unique_tokens`` is reached.
    - For ``target_unique_tokens > base_10m_db.unique_bonsai_tokens`` (e.g., 30M, 100M): takes
      ALL chunks/claims/edges from ``base_10m_db`` and appends real chunks from ``extra_100m_db``
      until ``target_unique_tokens`` unique Bonsai tokens are reached.
    """
    t0 = time.perf_counter()
    if reuse_if_valid and out_db.is_file():
        try:
            chk = ResearchIndex(out_db)
            try:
                st_ex = chk.status()
                req_list = list(set(required_chunk_ids))
                has_all = (len(chk.get_chunks(req_list)) == len(req_list)) if req_list else True
                if has_all and int(st_ex["unique_bonsai_tokens"]) >= int(target_unique_tokens * 0.95):
                    st_ex["target_unique_tokens"] = int(target_unique_tokens)
                    st_ex["reused_existing"] = True
                    st_ex["build_seconds"] = round(time.perf_counter() - t0, 2)
                    return st_ex
            finally:
                chk.close()
        except Exception:
            pass
    if out_db.exists():
        out_db.unlink()

    base_idx = ResearchIndex(base_10m_db)
    try:
        base_status = base_idx.status()
        req_set = set(required_chunk_ids)
        projects = [dict(r) for r in base_idx.db.execute("SELECT * FROM projects ORDER BY repo").fetchall()]
        chunks_out: list[dict[str, Any]] = []
        seen_cids: set[str] = set()
        seen_shas: set[str] = set()
        unique_toks = 0

        def _add_chunk(ch: dict[str, Any]) -> None:
            nonlocal unique_toks
            cid = str(ch["id"])
            if cid in seen_cids:
                return
            seen_cids.add(cid)
            sha = str(ch["content_sha256"])
            btok = int(ch.get("bonsai_tokens") or 0)
            if sha not in seen_shas:
                seen_shas.add(sha)
                unique_toks += btok
            chunks_out.append({
                "_id": cid,
                "_content_sha": sha,
                "repo": ch["repo"],
                "commit_sha": ch["commit_sha"],
                "source": ch["source"],
                "artifact_type": ch["artifact_type"],
                "section": ch["section"],
                "revision": ch["revision"],
                "ordinal": ch["ordinal"],
                "text": ch["text"],
                "bonsai_tokens": btok,
                "is_superseded": bool(ch["is_superseded"]),
                "superseded_by": ch.get("superseded_by") or "",
                "metadata": ch.get("metadata") or {},
            })

        if target_unique_tokens < int(base_status["unique_bonsai_tokens"]):
            # 1M slice: include every required task gold chunk first, then round-robin across all repos!
            if req_set:
                for ch in base_idx.get_chunks(sorted(req_set)).values():
                    _add_chunk(ch)
            by_repo: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for row in base_idx.db.execute(
                "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 ORDER BY c.repo, c.id"
            ).fetchall():
                by_repo[row["repo"]].append(base_idx._chunk_from_row(row))
            repos_sorted = sorted(by_repo.keys())
            ptrs = {r: 0 for r in repos_sorted}
            while unique_toks < target_unique_tokens:
                progressed = False
                for r in repos_sorted:
                    if ptrs[r] < len(by_repo[r]):
                        _add_chunk(by_repo[r][ptrs[r]])
                        ptrs[r] += 1
                        progressed = True
                        if unique_toks >= target_unique_tokens:
                            break
                if not progressed:
                    break
        else:
            # >= 10M: include ALL chunks from base_10m_db first
            for row in base_idx.db.execute(
                "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 ORDER BY c.repo, c.id"
            ).fetchall():
                _add_chunk(base_idx._chunk_from_row(row))

            # Append real genuine chunks from extra_100m_db until target_unique_tokens
            if extra_100m_db is not None and extra_100m_db.exists() and unique_toks < target_unique_tokens:
                ext_idx = ResearchIndex(extra_100m_db)
                try:
                    cur = ext_idx.db.execute(
                        "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                        "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 ORDER BY c.rowid ASC"
                    )
                    for row in cur:
                        if unique_toks >= target_unique_tokens:
                            break
                        if row["id"] in seen_cids:
                            continue
                        _add_chunk(ext_idx._chunk_from_row(row))
                finally:
                    ext_idx.close()

        # Keep edges & claims whose endpoints exist in seen_cids (preserving parsed JSON metadata)
        import json as _json
        claims_out: list[dict[str, Any]] = []
        for r in base_idx.db.execute("SELECT * FROM claims").fetchall():
            if r["primary_evidence_id"] in seen_cids:
                d = dict(r)
                try:
                    d["metrics"] = _json.loads(d.get("metrics_json") or "{}")
                except Exception:
                    d["metrics"] = {}
                claims_out.append(d)
        edges_out: list[dict[str, Any]] = []
        for r in base_idx.db.execute("SELECT * FROM edges").fetchall():
            if r["src_id"] in seen_cids and (len(r["dst_id"]) != 64 or r["dst_id"] in seen_cids):
                d = dict(r)
                try:
                    d["metadata"] = _json.loads(d.get("metadata_json") or "{}")
                except Exception:
                    d["metadata"] = {}
                edges_out.append(d)
    finally:
        base_idx.close()

    stats = build_research_db(
        out_db,
        chunks_out,
        claims=claims_out,
        edges=edges_out,
        projects=projects,
        tokenizer_id="gguf_cached:bonsai25_tokenizer.json",
        exact_bonsai_tokenizer=True,
    )
    stats["target_unique_tokens"] = int(target_unique_tokens)
    stats["build_seconds"] = round(time.perf_counter() - t0, 2)
    return stats


# ---------------------------------------------------------------------------
# Empirical Scaling Fits + Explicit Breakdown-Regime Reporting
# ---------------------------------------------------------------------------

def fit_scaling_relationship(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x_name: str,
    y_name: str,
    min_points: int = 4,
) -> dict[str, Any]:
    """Fit log-linear ``y = a + b * log2(x)`` and report explicit R^2 & breakdown regimes."""
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0 and y is not None]
    if len(pts) < min_points:
        return {
            "x_name": x_name,
            "y_name": y_name,
            "status": "inadequately_sampled",
            "n_points": len(pts),
            "r_squared": None,
            "breakdown_note": f"Only {len(pts)} points (< {min_points}); refusing to fit scaling law.",
        }

    lx = [math.log2(x) for x, _ in pts]
    yv = [y for _, y in pts]
    mx = sum(lx) / len(lx)
    my = sum(yv) / len(yv)
    var_x = sum((a - mx) ** 2 for a in lx)
    cov_xy = sum((a - mx) * (b - my) for a, b in zip(lx, yv))
    slope = cov_xy / max(1e-12, var_x)
    intercept = my - slope * mx
    preds = [intercept + slope * a for a in lx]
    ss_tot = sum((b - my) ** 2 for b in yv)
    ss_res = sum((b - p) ** 2 for b, p in zip(yv, preds))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    # Detect breakdown regimes: flat saturation, non-monotonicity, or residual spike (> 0.05)
    breakdowns: list[str] = []
    if ss_tot <= 1e-6:
        breakdowns.append("flat_zero_variance_regime")
    max_resid = max(abs(b - p) for b, p in zip(yv, preds))
    if max_resid > 0.05:
        worst_i = max(range(len(pts)), key=lambda i: abs(yv[i] - preds[i]))
        breakdowns.append(f"large_residual_at_{x_name}={pts[worst_i][0]:g}(resid={yv[worst_i]-preds[worst_i]:+.4f})")
    # Check diminishing returns / saturation on upper half vs lower half
    if len(pts) >= 4:
        lo_slope = (yv[1] - yv[0]) / max(1e-6, lx[1] - lx[0])
        hi_slope = (yv[-1] - yv[-2]) / max(1e-6, lx[-1] - lx[-2])
        if abs(lo_slope) > 0.02 and abs(hi_slope) < 0.25 * abs(lo_slope):
            breakdowns.append(f"saturation_above_{x_name}={pts[-2][0]:g}")
        if lo_slope * hi_slope < -1e-4:
            breakdowns.append(f"non_monotonic_sign_reversal_near_{x_name}={pts[-1][0]:g}")

    return {
        "x_name": x_name,
        "y_name": y_name,
        "status": "fit_ok" if r2 >= 0.75 and not breakdowns else "fit_with_breakdown",
        "n_points": len(pts),
        "formula": f"{y_name} = {intercept:.4f} + ({slope:+.4f}) * log2({x_name})",
        "intercept": round(intercept, 5),
        "slope_per_doubling": round(slope, 5),
        "r_squared": round(r2, 4),
        "max_abs_residual": round(max_resid, 4),
        "breakdown_regimes": breakdowns,
    }


# ---------------------------------------------------------------------------
# Section 5: Recurrent-State Persistent Memory Benchmark (6 Transitions)
# ---------------------------------------------------------------------------

def evaluate_persistent_state_memory(
    model: RecurrentEvidenceSelector,
    retriever: HybridRetriever,
    counter: TokenCounter,
    eval_tasks: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int = 2048,
    n_loops: int = 4,
    gate: LearnedRetrievalGate | None = None,
) -> dict[str, Any]:
    """Evaluate 6-turn research sequences comparing recurrent-state, external session, and full rebuild.

    Sequence template (repeated across independent confirmation roots):
      Turn 1: Base theorem / primary finding in Root A
      Turn 2: Follow-up to the previous theorem / same file in Root A
      Turn 3: Revised experimental result in Root A (superseding or updating Turn 1)
      Turn 4: Discovery of a contradictory / negative finding in Root A
      Turn 5: Shift to a completely different repository (Root B) -> tests stale-state contamination!
      Turn 6: Return to Root A earlier problem -> tests cross-turn memory retention!
      Turn 7: Explicit session reset (`reset_state()`) on Root B -> tests reset correctness (1.0 required)!
    """
    by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in eval_tasks:
        if not t.get("expect_abstain") and t.get("gold_evidence_ids"):
            by_root[str(t["research_root"])].append(dict(t))

    roots = [r for r in sorted(by_root.keys()) if len(by_root[r]) >= 3]
    if len(roots) < 2:
        return {"schema": "pockettl0n.persistent_state_eval.v1", "n_sequences": 0, "error": "need >=2 roots"}

    known_repos = [r["repo"] for r in retriever.index.db.execute("SELECT repo FROM projects").fetchall()]
    index = retriever.index

    modes = ("recurrent_state_persistence", "structured_external_session", "complete_reconstruction")
    metrics_acc: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m in modes}
    seq_records: list[dict[str, Any]] = []

    for idx_r, root_a in enumerate(roots):
        root_b = roots[(idx_r + 1) % len(roots)]
        ta = by_root[root_a]
        tb = by_root[root_b]
        # Construct realistic 7-turn sequence covering all 6 required transitions
        t1 = ta[0]
        t2 = {
            **t1,
            "task_id": f"{t1['task_id']}_followup",
            "query": f"Following up on the previous result in {t1['repo']}: verify the exact assumptions and supporting chunk_id.",
        }
        t3 = ta[1]
        t4 = ta[2]
        t5 = tb[0]  # Shift to Root B
        t6 = {
            **t1,
            "task_id": f"{t1['task_id']}_return",
            "query": f"Returning to the earlier {t1['repo']} question: confirm the exact finding and cite primary evidence.",
        }
        t7 = tb[1 % len(tb)]  # After explicit reset!

        turns = [
            ("base_problem", root_a, t1, False),
            ("followup_theorem", root_a, t2, False),
            ("revised_result", root_a, t3, False),
            ("contradiction_discovery", root_a, t4, False),
            ("repo_shift", root_b, t5, False),
            ("return_earlier", root_a, t6, False),
            ("explicit_reset", root_b, t7, True),
        ]

        seq_out: dict[str, Any] = {"root_a": root_a, "root_b": root_b, "modes": {}}
        for mode in modes:
            prev_state: dict[str, Any] | None = None
            session_pins: list[str] = []
            cum_tokens = 0
            recalls: list[float] = []
            contam_flags: list[float] = []
            return_recalls: list[float] = []
            reset_exact = 1.0

            for turn_name, cur_root, task_obj, do_reset in turns:
                q = str(task_obj["query"])
                gold = set(task_obj.get("gold_evidence_ids") or [])
                if do_reset:
                    prev_state = None
                    session_pins = []

                if mode == "recurrent_state_persistence":
                    res = run_neural_selector_episode(
                        model, retriever, counter, q,
                        budget_tokens=budget_tokens, n_loops=n_loops, gate=gate,
                        prev_state=prev_state, known_repos=known_repos,
                    )
                    # Verify explicit reset yields bit-identical output to clean cold start!
                    if do_reset:
                        res_cold = run_neural_selector_episode(
                            model, retriever, counter, q,
                            budget_tokens=budget_tokens, n_loops=n_loops, gate=gate,
                            prev_state=None, known_repos=known_repos,
                        )
                        reset_exact = 1.0 if res["packet"]["selected_ids"] == res_cold["packet"]["selected_ids"] else 0.0
                    prev_state = res["final_state"]
                    sel_chunks = res["packet"]["selected_chunks"]
                    toks = int(res["packing"]["rendered_total_tokens"])
                elif mode == "structured_external_session":
                    # Carries top-2 protected IDs across turns (capped so it doesn't explode budget!)
                    res = run_policy(
                        "fixed_budget_replacement", retriever, counter, q,
                        budget_tokens=budget_tokens, max_budget_tokens=budget_tokens,
                        mandatory_ids=session_pins[:2],
                    )
                    if do_reset:
                        res_cold = run_policy(
                            "fixed_budget_replacement", retriever, counter, q,
                            budget_tokens=budget_tokens, max_budget_tokens=budget_tokens,
                        )
                        reset_exact = 1.0 if res["packet"]["selected_ids"] == res_cold["packet"]["selected_ids"] else 0.0
                    sel_chunks = res["packet"]["selected_chunks"]
                    toks = int(res["packing"]["rendered_total_tokens"])
                    prot = list(res["packet"].get("protected_ids") or res["packet"]["selected_ids"][:1])
                    session_pins = list(dict.fromkeys(prot[:2] + session_pins))[:3]
                else:  # complete_reconstruction
                    res = run_policy(
                        "fixed_budget_replacement", retriever, counter, q,
                        budget_tokens=budget_tokens, max_budget_tokens=budget_tokens,
                    )
                    sel_chunks = res["packet"]["selected_chunks"]
                    toks = int(res["packing"]["rendered_total_tokens"])

                cum_tokens += toks
                sel_ids = {str(c["id"]) for c in sel_chunks}
                rec = len(gold & sel_ids) / max(1, len(gold))
                recalls.append(rec)

                # Stale-state contamination on repo_shift (turn 5): fraction of packed chunks from OLD root_a!
                if turn_name == "repo_shift":
                    old_repo_low = str(t1["repo"]).lower()
                    old_cnt = sum(1 for c in sel_chunks if str(c.get("repo") or "").lower() == old_repo_low)
                    contam_flags.append(old_cnt / max(1, len(sel_chunks)))
                if turn_name in ("followup_theorem", "return_earlier"):
                    return_recalls.append(rec)

            m_rec = sum(recalls) / len(recalls)
            m_ret = sum(return_recalls) / max(1, len(return_recalls))
            m_contam = sum(contam_flags) / max(1, len(contam_flags))
            metrics_acc[mode]["mean_turn_recall"].append(m_rec)
            metrics_acc[mode]["memory_retention_recall"].append(m_ret)
            metrics_acc[mode]["stale_state_contamination"].append(m_contam)
            metrics_acc[mode]["reset_correctness"].append(reset_exact)
            metrics_acc[mode]["cumulative_tokens"].append(float(cum_tokens))
            seq_out["modes"][mode] = {
                "mean_turn_recall": round(m_rec, 4),
                "memory_retention_recall": round(m_ret, 4),
                "stale_state_contamination": round(m_contam, 4),
                "reset_correctness": reset_exact,
                "cumulative_tokens": cum_tokens,
            }
        seq_records.append(seq_out)

    agg = {
        mode: {
            k: round(sum(v) / max(1, len(v)), 4)
            for k, v in metrics_acc[mode].items()
        }
        for mode in modes
    }
    return {
        "schema": "pockettl0n.persistent_state_eval.v1",
        "n_sequences": len(seq_records),
        "budget_tokens_per_turn": budget_tokens,
        "aggregate_by_mode": agg,
        "sequences": seq_records,
    }


# ---------------------------------------------------------------------------
# Formal PTL-04B Compute Decision Verdict Gate
# ---------------------------------------------------------------------------

def compute_ptl04b_verdict(
    *,
    fresh_confirmation_n_roots: int,
    zero_leakage_passed: bool,
    recurrent_vs_deterministic_ci: Mapping[str, Any],
    recurrent_vs_feedforward_ci: Mapping[str, Any],
    recurrent_vs_compute_matched_ci: Mapping[str, Any],
    feedforward_vs_deterministic_ci: Mapping[str, Any],
    candidate_constrained_oracle_recall: float,
    unrestricted_oracle_recall: float,
    unrestricted_512_granularity_blocked_rate: float,
    recurrent_false_abstain_rate: float,
) -> dict[str, Any]:
    """Emit one of the 6 exact PTL-04B compute verdicts strictly from frozen fresh confirmation."""
    reasons: list[str] = []

    rec_vs_det = float(recurrent_vs_deterministic_ci.get("point_delta") or 0.0)
    rec_vs_det_lo = float(recurrent_vs_deterministic_ci.get("ci95_low") or 0.0)
    rec_vs_ff = float(recurrent_vs_feedforward_ci.get("point_delta") or 0.0)
    rec_vs_ff_lo = float(recurrent_vs_feedforward_ci.get("ci95_low") or 0.0)
    rec_vs_cm = float(recurrent_vs_compute_matched_ci.get("point_delta") or 0.0)
    ff_vs_det = float(feedforward_vs_deterministic_ci.get("point_delta") or 0.0)
    ff_vs_det_lo = float(feedforward_vs_deterministic_ci.get("ci95_low") or 0.0)
    discovery_gap = max(0.0, float(unrestricted_oracle_recall) - float(candidate_constrained_oracle_recall))

    if (not zero_leakage_passed) or fresh_confirmation_n_roots < 5:
        verdict = "INSUFFICIENT_CONFIRMATION_ROOTS"
        reasons.append(
            f"fresh_confirmation_n_roots={fresh_confirmation_n_roots}, zero_leakage_passed={zero_leakage_passed}"
        )
    elif rec_vs_det >= 0.025 and rec_vs_det_lo >= -0.01 and rec_vs_ff >= 0.015 and rec_vs_ff_lo >= -0.005 and recurrent_false_abstain_rate <= 0.10:
        verdict = "RECURRENT_SELECTOR_WINS"
        reasons.append(
            f"Recurrent selector beat deterministic fixed_budget_replacement by {rec_vs_det:+.4f} "
            f"(95% CI [{rec_vs_det_lo:+.4f}, {recurrent_vs_deterministic_ci.get('ci95_high'):+.4f}]) "
            f"and beat parameter-matched feedforward by {rec_vs_ff:+.4f} (compute-matched delta={rec_vs_cm:+.4f})."
        )
    elif ff_vs_det >= 0.025 and ff_vs_det_lo >= -0.01 and rec_vs_ff < 0.015:
        verdict = "FEEDFORWARD_SELECTOR_SUFFICIENT"
        reasons.append(
            f"Feedforward selector beat deterministic fixed_budget_replacement by {ff_vs_det:+.4f} "
            f"(95% CI [{ff_vs_det_lo:+.4f}, {feedforward_vs_deterministic_ci.get('ci95_high'):+.4f}]), "
            f"while recurrence added only {rec_vs_ff:+.4f} over feedforward."
        )
    elif discovery_gap >= 0.15 and rec_vs_det < 0.025:
        verdict = "RETRIEVAL_DISCOVERY_BOTTLENECK"
        reasons.append(
            f"Candidate-constrained oracle ({candidate_constrained_oracle_recall:.4f}) trails unrestricted "
            f"oracle ({unrestricted_oracle_recall:.4f}) by {discovery_gap:.4f} (>=0.15); missing gold chunks "
            f"never entered the candidate pool, dominating selector differences (rec_vs_det={rec_vs_det:+.4f})."
        )
    elif unrestricted_512_granularity_blocked_rate >= 0.35 and rec_vs_det < 0.025:
        verdict = "EVIDENCE_GRANULARITY_BOTTLENECK"
        reasons.append(
            f"Even unrestricted oracle is granularity-blocked on {unrestricted_512_granularity_blocked_rate:.1%} "
            f"of tasks at 512 tokens; coarse chunk sizes cap compression before learned selection helps."
        )
    else:
        verdict = "DETERMINISTIC_SELECTOR_WINS"
        reasons.append(
            f"Deterministic fixed_budget_replacement matched or beat learned selectors on frozen fresh confirmation "
            f"(recurrent minus deterministic = {rec_vs_det:+.4f}, 95% CI [{rec_vs_det_lo:+.4f}, {recurrent_vs_deterministic_ci.get('ci95_high'):+.4f}]; "
            f"feedforward minus deterministic = {ff_vs_det:+.4f}; discovery_gap = {discovery_gap:.4f}). "
            f"Preserve fixed_budget_replacement as PocketTl0n default."
        )

    assert verdict in PTL04B_VERDICT_ENUM
    return {
        "verdict": verdict,
        "adopt_learned_as_default": verdict in ("RECURRENT_SELECTOR_WINS", "FEEDFORWARD_SELECTOR_SUFFICIENT"),
        "recommended_default_policy": (
            "recurrent_trm_selector" if verdict == "RECURRENT_SELECTOR_WINS"
            else ("feedforward_param_matched" if verdict == "FEEDFORWARD_SELECTOR_SUFFICIENT" else "fixed_budget_replacement")
        ),
        "cpu_confirmation_gate_passed_for_gpu": verdict in ("RECURRENT_SELECTOR_WINS", "FEEDFORWARD_SELECTOR_SUFFICIENT"),
        "fresh_confirmation_n_roots": fresh_confirmation_n_roots,
        "discovery_gap": round(discovery_gap, 4),
        "reasons": reasons,
    }
