"""Re-score committed YARN-MEM-01 live NPU receipts under repaired YARN-MEM-02 strict v2 scorer.

Preserves original v1 scores side-by-side. Reconstructs exact visible prompt spans ONLY when
the deterministically reconstructed `prompt_sha256` matches the recorded receipt hash bit-for-bit;
never infers absent source receipts (marks any mismatch explicitly `unreconstructable`).
"""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.compiler import compile_context
from MCP.PocketTl0n.research.yarn_mem_01.gym_yarn_mem import generate_all_24_roots
from MCP.PocketTl0n.research.yarn_mem_01.run_phase4_npu import load_frozen_memory_into_store
from MCP.PocketTl0n.research.yarn_mem_02.scorer_v2 import score_answer_v2
from MCP.PocketTl0n.tokenizer import load_bonsai_tokenizer


def _sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def rescore_yarn_mem_01(
    yarn01_results_dir: Path = Path("MCP/PocketTl0n/results/yarn_mem_01"),
    out_path: Path = Path("MCP/PocketTl0n/results/yarn_mem_02/yarn_mem_01_rescored_v2.json"),
) -> dict[str, Any]:
    # 1. Verify parent receipt integrity (canonical LF bytes)
    p5 = json.loads((yarn01_results_dir / "phase5_economics_and_transfer_summary.json").read_text(encoding="utf-8"))
    hash_audit = {}
    for fname, want in p5["receipt_hashes"].items():
        fp = yarn01_results_dir / fname
        got = _sha256_lf(fp)
        hash_audit[fname] = {"expected": want["sha256"], "actual_lf_sha256": got, "match": got == want["sha256"]}

    # 2. Load frozen Dory-4B memory & ym_dev_00 bundle to deterministically verify prompt_sha256
    frozen = json.loads((yarn01_results_dir / "phase4_frozen_memory_dory4b_dev00.json").read_text(encoding="utf-8"))
    bundle = {b.root_id: b for b in generate_all_24_roots()}[frozen["root_id"]]
    store = load_frozen_memory_into_store(bundle, frozen)
    vis_events = store.get_visible_events(bundle.root_id, bundle.cutoff)
    tasks_by_id = {t.task_id: t for t in bundle.tasks}

    cache_p = Path.home() / ".cache" / "pockettl0n" / "bonsai25_tokenizer.json"
    tok = load_bonsai_tokenizer(cache_json=cache_p if cache_p.is_file() else None, allow_fallback=True)
    spec_meta = {
        "exp_win": bundle.numbers["exp_win"],
        "exp_sup": bundle.numbers["exp_sup"],
        "cond_req": bundle.spec["cond_req"],
        "win_int": bundle.spec["win_int"],
        "failed_interventions": [bundle.spec["fail1_int"], bundle.spec["fail2_int"]],
    }

    runs_out: dict[str, Any] = {}
    try:
        for run_file in ("phase4_npu_dory4b_same_model_2k.json", "phase4_npu_dory4b_writer_qwen3b_solver_2k_8k.json"):
            obj = json.loads((yarn01_results_dir / run_file).read_text(encoding="utf-8"))
            reserve = int(obj["decoding"]["max_output_tokens"])
            run_entry: dict[str, Any] = {
                "solver_model": obj["solver_model"],
                "writer_model": obj["writer_model"],
                "max_output_tokens": reserve,
                "budgets": {},
            }
            for bkey, bd in obj["budgets"].items():
                cap = int(bkey)
                pkt_budget = int(bd["packet_budget_tokens"])
                rows = bd["calls"]
                reconstructed = 0
                unreconstructable = 0
                arm_buckets: dict[str, list[dict[str, Any]]] = {}

                for r in rows:
                    task = tasks_by_id[r["task_id"]]
                    pkt = compile_context(
                        store, bundle.root_id, bundle.cutoff, task.query,
                        arm=r["arm"], budget_tokens=pkt_budget, counter=tok, abstention_min_score=4.5,
                    )
                    sha_ok = pkt.prompt_sha256 == r["prompt_sha256"]
                    if sha_ok:
                        reconstructed += 1
                        v2 = score_answer_v2(
                            asdict(task),
                            r["answer_text"],
                            visible_events_snapshot=vis_events,
                            prompt_visible_event_ids=pkt.visible_event_ids,
                            prompt_visible_spans=pkt.visible_spans,
                            direct_source_shown=pkt.direct_source_shown,
                            arm=r["arm"],
                            budget_tokens=cap,
                            spec_meta=spec_meta,
                        )
                    else:
                        unreconstructable += 1
                        v2 = {"reconstructable": False, "strict_v2_primary": None, "failure_reason": "prompt_sha256_mismatch"}

                    merged = {
                        "task_id": r["task_id"],
                        "family": r["family"],
                        "arm": r["arm"],
                        "reconstructed_exact_prompt": sha_ok,
                        "native_total_over_cap": int(r["total_tokens_native"] > cap),
                        "native_reserve_over_cap": int(r["prompt_tokens_native"] + reserve > cap),
                        "v1_answer_correct": r["answer_correct"],
                        "v1_strict_supported": r["strict_supported_success"],
                        "v1_valid_citations": r["valid_citations"],
                        "v1_unsupported_citations": r["unsupported_citations"],
                        "v2_answer_correct": v2.get("answer_correct"),
                        "v2_citations_verified": v2.get("citations_verified"),
                        "v2_polarity_ok": v2.get("semantic_polarity_ok"),
                        "v2_strict_primary": v2.get("strict_v2_primary"),
                        "v2_failure_reason": v2.get("failure_reason"),
                        "v2_negated_valid_candidate": v2.get("negated_valid_candidate", 0),
                        "v2_repeated_failure": v2.get("repeated_failure", 0),
                    }
                    arm_buckets.setdefault(r["arm"], []).append(merged)

                arm_summary = {}
                for arm, alist in arm_buckets.items():
                    n = len(alist)
                    rec_rows = [x for x in alist if x["reconstructed_exact_prompt"]]
                    old_sum = sum(x["v1_strict_supported"] for x in alist)
                    v2_sum = sum(int(x["v2_strict_primary"] or 0) for x in rec_rows)
                    v2_ans = sum(int(x["v2_answer_correct"] or 0) for x in rec_rows)
                    v2_cit = sum(int(x["v2_citations_verified"] or 0) for x in rec_rows)
                    arm_summary[arm] = {
                        "n_tasks": n,
                        "reconstructed_count": len(rec_rows),
                        "v1_strict_count": old_sum,
                        "v1_strict_rate": round(old_sum / max(1, n), 4),
                        "v2_answer_correct_count": v2_ans,
                        "v2_citations_verified_count": v2_cit,
                        "v2_strict_primary_count": v2_sum,
                        "v2_strict_primary_rate": round(v2_sum / max(1, len(rec_rows)), 4) if rec_rows else None,
                        "delta_v2_minus_v1_pp": round((v2_sum - old_sum) / max(1, n) * 100.0, 2),
                        "missing_citation_failures": sum(1 for x in rec_rows if x["v2_failure_reason"] == "missing_citation"),
                        "polarity_failures": sum(1 for x in rec_rows if str(x["v2_failure_reason"]).startswith("polarity:")),
                        "negated_valid_candidates": sum(x["v2_negated_valid_candidate"] for x in rec_rows),
                        "native_total_over_cap": sum(x["native_total_over_cap"] for x in alist),
                        "native_reserve_over_cap": sum(x["native_reserve_over_cap"] for x in alist),
                    }

                run_entry["budgets"][bkey] = {
                    "budget_cap": cap,
                    "n_calls": len(rows),
                    "reconstructed_exact": reconstructed,
                    "unreconstructable": unreconstructable,
                    "total_over_cap": sum(r["total_tokens_native"] > cap for r in rows),
                    "reserve_over_cap": sum(r["prompt_tokens_native"] + reserve > cap for r in rows),
                    "arm_comparison": arm_summary,
                    "rows": [x for alist in arm_buckets.values() for x in alist],
                }
            runs_out[run_file] = run_entry
    finally:
        store.close()

    result = {
        "protocol": "YARN-MEM-02-RESCORE-AUDIT",
        "parent_commit": "855138d63722b1b4ec343a7a3cf7db3522e719f5",
        "parent_hash_audit_lf": hash_audit,
        "runs": runs_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(result, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_path.write_bytes(raw)
    return result


def main() -> int:
    res = rescore_yarn_mem_01()
    print("PARENT_HASHES_ALL_MATCH_LF:", all(v["match"] for v in res["parent_hash_audit_lf"].values()))
    for rname, rd in res["runs"].items():
        for bkey, bd in rd["budgets"].items():
            print(f"\n=== RESCORE {rd['solver_model']} @{bkey} (reconstructed={bd['reconstructed_exact']}/{bd['n_calls']}, total_over={bd['total_over_cap']}, reserve_over={bd['reserve_over_cap']}) ===")
            for arm, s in bd["arm_comparison"].items():
                print(
                    f"  {arm:32s} v1_strict={s['v1_strict_count']}/8 ({s['v1_strict_rate']*100:5.1f}%) -> "
                    f"v2_strict={s['v2_strict_primary_count']}/8 ({s['v2_strict_primary_rate']*100:5.1f}%) "
                    f"[ans={s['v2_answer_correct_count']}/8, cit_ver={s['v2_citations_verified_count']}/8, "
                    f"miss_cit={s['missing_citation_failures']}, pol_err={s['polarity_failures']}, neg_cand={s['negated_valid_candidates']}]"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
