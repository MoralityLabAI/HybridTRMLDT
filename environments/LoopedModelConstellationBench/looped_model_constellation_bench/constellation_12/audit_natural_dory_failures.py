"""Retrospective diagnostic audit of naturally occurring Dory 1.0-4B failures across C08, C09, C10.

CPU-only, read-only over archived live XDNA2 NPU telemetry (`cohorts_pooled = false` — reports
each cohort separately!). Answers the exact mechanism-design question:
  - How do real Dory 1.0-4B failures break down (`invalid_or_rejected`, `insufficient_proof`,
    `silent_accepted_wrong_binding`, `abstain_miss`)?
  - What fraction of natural Dory failures are caught by the syntactic/sufficiency gate vs
    slip silently past it?
  - What is the empirical conditional rescue rate `P(specialist right | trigger)` and harm rate
    `P(specialist wrong | Dory right & trigger)` for Nanbeige 4.2-3B and Nanbeige 4.3-3B?
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..constellation_07.span_id_verifier import index_passage_spans, verify_span_id_citation
from ..constellation_09.span_query_relevance_gate import audit_cited_span_sufficiency
from ..constellation_09.triad_evaluator import wilson_ci_95

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_12"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])


def _sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _classify_dory_outcome(
    gt: str,
    v1: Mapping[str, Any],
    a1: Mapping[str, Any],
) -> str:
    accepted = bool(v1.get("accepted", False))
    sufficient = bool(a1.get("sufficient", False))
    pred = str(v1.get("predicted_status")) if accepted else "INVALID"
    if not accepted:
        return "invalid_or_rejected_citation"
    if pred == gt and sufficient:
        return "ok_sufficient"
    if pred == gt and not sufficient:
        return "correct_but_gate_insufficient"
    if gt == "ABSTAIN":
        return "abstain_miss_forced_binary"
    if not sufficient:
        return "wrong_caught_by_sufficiency_gate"
    return "silent_accepted_wrong_binding"


def _summarize_cohort(
    cohort_id: str,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(rows)
    cats = Counter(r["dory_category"] for r in rows)
    dory_wrong = [r for r in rows if not r["dory_exact"]]
    dory_right = [r for r in rows if r["dory_exact"]]
    gate_fired = [r for r in rows if not r["dory_gate_pass"]]
    silent_wrong = [r for r in dory_wrong if r["dory_gate_pass"]]

    def _cond_stats(sub: Sequence[Mapping[str, Any]], spec_key: str) -> dict[str, Any]:
        if not sub:
            return {"n": 0, "spec_right": 0, "wilson95": wilson_ci_95(0, 0)}
        k = sum(1 for r in sub if r[spec_key])
        return {"n": len(sub), "spec_right": k, "wilson95": wilson_ci_95(k, len(sub))}

    def _override_economics(trigger_rows: Sequence[Mapping[str, Any]], spec_key: str, tok_key: str) -> dict[str, Any]:
        rescues = sum(1 for r in trigger_rows if (not r["dory_exact"]) and r[spec_key])
        harms = sum(1 for r in trigger_rows if r["dory_exact"] and (not r[spec_key]))
        extra_tok = sum(float(r[tok_key]) for r in trigger_rows)
        net_plays = rescues - harms
        return {
            "n_triggered": len(trigger_rows),
            "trigger_rate": round(len(trigger_rows) / max(1, n), 4),
            "rescues": rescues,
            "harms": harms,
            "net_plays_gained": net_plays,
            "extra_tokens_total": round(extra_tok, 1),
            "net_plays_per_1k_tokens": round(1000.0 * net_plays / extra_tok, 4) if extra_tok > 0 else 0.0,
        }

    # Natural disagreements where NB4.3 (if available) breaks ties
    has_nb43 = all(r.get("nb43_exact") is not None for r in rows)
    disag_rows = [r for r in rows if r["dory_pred"] != r["nb42_pred"]]
    nb43_tie_stats: dict[str, Any] = {"available": has_nb43}
    if has_nb43:
        nb43_beats_dory = sum(1 for r in disag_rows if r["nb43_exact"] and not r["dory_exact"])
        nb43_hurts_dory = sum(1 for r in disag_rows if (not r["nb43_exact"]) and r["dory_exact"])
        maj_ok = sum(1 for r in disag_rows if r["maj3_exact"])
        d_ok = sum(1 for r in disag_rows if r["dory_exact"])
        t3_tok = sum(float(r["nb43_tokens"]) for r in disag_rows)
        nb43_tie_stats.update({
            "n_disagreements": len(disag_rows),
            "disagreement_rate": round(len(disag_rows) / max(1, n), 4),
            "dory_right_on_disagree": d_ok,
            "maj3_right_on_disagree": maj_ok,
            "nb43_rescues_vs_dory": nb43_beats_dory,
            "nb43_harms_vs_dory": nb43_hurts_dory,
            "net_maj3_minus_dory": maj_ok - d_ok,
            "extra_nb43_tokens": round(t3_tok, 1),
            "net_plays_per_1k_nb43_tokens": round(1000.0 * (maj_ok - d_ok) / t3_tok, 4) if t3_tok > 0 else 0.0,
            "p_maj3_right_on_disagree": wilson_ci_95(maj_ok, len(disag_rows)),
        })

    # Breakdown of failure examples (scrubbed IDs & short categories only)
    silent_by_slice = dict(Counter(r["slice"] for r in silent_wrong))
    caught_by_slice = dict(Counter(r["slice"] for r in dory_wrong if not r["dory_gate_pass"]))

    return {
        "cohort_id": cohort_id,
        "n_plays": n,
        "dory_exact_count": len(dory_right),
        "dory_error_count": len(dory_wrong),
        "dory_category_counts": dict(sorted(cats.items())),
        "silent_wrong_fraction_of_errors": round(len(silent_wrong) / max(1, len(dory_wrong)), 4) if dory_wrong else 0.0,
        "silent_wrong_by_slice": dict(sorted(silent_by_slice.items())),
        "gate_caught_wrong_by_slice": dict(sorted(caught_by_slice.items())),
        "nb42_rescue_given_dory_wrong": _cond_stats(dory_wrong, "nb42_exact"),
        "nb42_rescue_given_silent_wrong": _cond_stats(silent_wrong, "nb42_exact"),
        "nb42_harm_given_dory_right": {
            "n": len(dory_right),
            "spec_wrong": sum(1 for r in dory_right if not r["nb42_exact"]),
            "wilson95": wilson_ci_95(sum(1 for r in dory_right if not r["nb42_exact"]), len(dory_right)),
        },
        "gate_only_trigger_economics_nb42": _override_economics(gate_fired, "nb42_exact", "nb42_tokens"),
        "always_override_economics_nb42": _override_economics(rows, "nb42_exact", "nb42_tokens"),
        "nb43_disagreement_tiebreak": nb43_tie_stats,
    }


def _extract_c08_rows() -> list[dict[str, Any]]:
    c05_p = SCRATCH_ROOT / "HybridTRMLDT-constellation-05" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_05" / "c05_fresh_quads.json"
    c08_t = SCRATCH_ROOT / "HybridTRMLDT-constellation-08" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_08" / "c08_stage1_telemetry.jsonl"
    quads = json.loads(c05_p.read_text(encoding="utf-8"))
    plays = {p["play_id"]: p for q in quads for p in q["plays"]}
    tel = {json.loads(ln)["play_id"]: json.loads(ln) for ln in c08_t.read_text(encoding="utf-8").splitlines() if ln.strip()}
    rows = []
    for pid, pl in sorted(plays.items()):
        tr = tel[pid]
        sps = index_passage_spans(pl["passage"])
        dg = tr["models"]["dory_1.0_4b"]
        ng = tr["models"]["nanbeige_4.2_3b"]
        v1 = verify_span_id_citation(pl["passage"], sps, dg["raw_output"], enforce_no_dump_all=True, max_cited_ids=3)
        a1 = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], v1)
        v2 = verify_span_id_citation(pl["passage"], sps, ng["raw_output"], enforce_no_dump_all=True, max_cited_ids=(4 if len(sps) >= 6 else 3))
        gt = pl["ground_truth_status"]
        d_pred = str(v1["predicted_status"]) if v1["accepted"] else "ABSTAIN"
        n_pred = str(v2["predicted_status"]) if v2["accepted"] else "ABSTAIN"
        rows.append({
            "play_id": pid,
            "slice": pl["nested_regime"],
            "dory_category": _classify_dory_outcome(gt, v1, a1),
            "dory_gate_pass": bool(v1["accepted"] and a1["sufficient"]),
            "dory_pred": d_pred,
            "nb42_pred": n_pred,
            "dory_exact": d_pred == gt,
            "nb42_exact": n_pred == gt,
            "nb42_tokens": int(ng.get("prompt_tokens", 0)) + int(ng.get("gen_tokens", 0)),
            "nb43_exact": None,
            "maj3_exact": None,
            "nb43_tokens": 0,
        })
    return rows


def _extract_c09_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    c09_dir = SCRATCH_ROOT / "HybridTRMLDT-constellation-09" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_09"
    main_q = json.loads((c09_dir / "c09_prospective_24quads.json").read_text(encoding="utf-8"))
    cont_q = json.loads((c09_dir / "c09_contested_4quads.json").read_text(encoding="utf-8"))
    tel = {json.loads(ln)["play_id"]: json.loads(ln) for ln in (c09_dir / "c09_npu_telemetry.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}

    def _convert(quads: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = []
        for q in quads:
            for pl in q["plays"]:
                pid, gt = pl["play_id"], pl["ground_truth_status"]
                tr = tel[pid]
                sps = index_passage_spans(pl["passage"])
                dg, n2g, n3g = tr["models"]["dory_1.0_4b"], tr["models"]["nanbeige_4.2_3b"], tr["models"]["nanbeige_4.3_3b"]
                k_nb = 4 if len(sps) >= 6 else 3
                v1 = verify_span_id_citation(pl["passage"], sps, dg["raw_output"], enforce_no_dump_all=True, max_cited_ids=3)
                a1 = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], v1)
                v2 = verify_span_id_citation(pl["passage"], sps, n2g["raw_output"], enforce_no_dump_all=True, max_cited_ids=k_nb)
                v3 = verify_span_id_citation(pl["passage"], sps, n3g["raw_output"], enforce_no_dump_all=True, max_cited_ids=k_nb)
                d_pred = str(v1["predicted_status"]) if v1["accepted"] else "ABSTAIN"
                n2_pred = str(v2["predicted_status"]) if v2["accepted"] else "ABSTAIN"
                n3_pred = str(v3["predicted_status"]) if v3["accepted"] else "ABSTAIN"
                votes = [v["predicted_status"] for v in (v1, v2, v3) if v["accepted"]]
                cnt = Counter(votes)
                maj = cnt.most_common(1)[0][0] if (cnt and cnt.most_common(1)[0][1] >= 2) else "ABSTAIN"
                out.append({
                    "play_id": pid,
                    "slice": pl["nested_regime"],
                    "dory_category": _classify_dory_outcome(gt, v1, a1),
                    "dory_gate_pass": bool(v1["accepted"] and a1["sufficient"]),
                    "dory_pred": d_pred,
                    "nb42_pred": n2_pred,
                    "dory_exact": d_pred == gt,
                    "nb42_exact": n2_pred == gt,
                    "nb42_tokens": int(n2g.get("prompt_tokens", 0)) + int(n2g.get("gen_tokens", 0)),
                    "nb43_exact": n3_pred == gt,
                    "maj3_exact": maj == gt,
                    "nb43_tokens": int(n3g.get("prompt_tokens", 0)) + int(n3g.get("gen_tokens", 0)),
                })
        return out

    return _convert(main_q), _convert(cont_q)


def _extract_c10_rows() -> list[dict[str, Any]]:
    c10_dir = SCRATCH_ROOT / "HybridTRMLDT-constellation-10" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_10"
    plays = json.loads((c10_dir / "c10_multidomain_72plays.json").read_text(encoding="utf-8"))
    plays += json.loads((c10_dir / "c10_semantic_bait_24plays.json").read_text(encoding="utf-8"))
    tel = {json.loads(ln)["play_id"]: json.loads(ln) for ln in (c10_dir / "c10_npu_telemetry.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()}
    rows = []
    for pl in plays:
        pid, gt = pl["play_id"], pl["ground_truth_status"]
        tr = tel[pid]
        sps = index_passage_spans(pl["passage"])
        dg, n2g, n3g = tr["models"]["dory_1.0_4b"], tr["models"]["nanbeige_4.2_3b"], tr["models"]["nanbeige_4.3_3b"]
        k_nb = 4 if len(sps) >= 6 else 3
        v1 = verify_span_id_citation(pl["passage"], sps, dg["raw_output"], enforce_no_dump_all=True, max_cited_ids=3)
        a1 = audit_cited_span_sufficiency(pl["passage"], pl["pivot_query"], v1)
        v2 = verify_span_id_citation(pl["passage"], sps, n2g["raw_output"], enforce_no_dump_all=True, max_cited_ids=k_nb)
        v3 = verify_span_id_citation(pl["passage"], sps, n3g["raw_output"], enforce_no_dump_all=True, max_cited_ids=k_nb)
        d_pred = str(v1["predicted_status"]) if v1["accepted"] else "ABSTAIN"
        n2_pred = str(v2["predicted_status"]) if v2["accepted"] else "ABSTAIN"
        n3_pred = str(v3["predicted_status"]) if v3["accepted"] else "ABSTAIN"
        votes = [v["predicted_status"] for v in (v1, v2, v3) if v["accepted"]]
        cnt = Counter(votes)
        maj = cnt.most_common(1)[0][0] if (cnt and cnt.most_common(1)[0][1] >= 2) else "ABSTAIN"
        rows.append({
            "play_id": pid,
            "slice": pl["domain"],
            "dory_category": _classify_dory_outcome(gt, v1, a1),
            "dory_gate_pass": bool(v1["accepted"] and a1["sufficient"]),
            "dory_pred": d_pred,
            "nb42_pred": n2_pred,
            "dory_exact": d_pred == gt,
            "nb42_exact": n2_pred == gt,
            "nb42_tokens": int(n2g.get("prompt_tokens", 0)) + int(n2g.get("gen_tokens", 0)),
            "nb43_exact": n3_pred == gt,
            "maj3_exact": maj == gt,
            "nb43_tokens": int(n3g.get("prompt_tokens", 0)) + int(n3g.get("gen_tokens", 0)),
        })
    return rows


def run_retrospective_failure_audit(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    c08 = _extract_c08_rows()
    c09_main, c09_cont = _extract_c09_rows()
    c10_all = _extract_c10_rows()
    c10_bait = [r for r in c10_all if r["slice"] == "semantic_bait_paraphrase"]

    report = {
        "schema": "ConstellationBench/constellation-12-natural-dory-failure-audit/v1",
        "evidence_status": "RETROSPECTIVE_FAILURE_MODE_AUDIT",
        "cohorts_pooled": False,
        "blc17_sealed_reserve_evaluated": False,
        "cohorts": {
            "C08_16q_stagecraft_raw_dory": _summarize_cohort("C08_16q_stagecraft_raw_dory", c08),
            "C09_24q_stagecraft_raw_dory": _summarize_cohort("C09_24q_stagecraft_raw_dory", c09_main),
            "C09_4q_contested_raw_dory": _summarize_cohort("C09_4q_contested_raw_dory", c09_cont),
            "C10_96p_multidomain_raw_dory": _summarize_cohort("C10_96p_multidomain_raw_dory", c10_all),
            "C10_24p_semantic_bait_only_raw_dory": _summarize_cohort("C10_24p_semantic_bait_only_raw_dory", c10_bait),
        },
    }
    report["audit_sha256"] = _sha256_canonical(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "c12_natural_dory_failure_audit.json").write_bytes(
        (json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run_retrospective_failure_audit(), indent=2))
