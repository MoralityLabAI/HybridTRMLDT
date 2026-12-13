"""YARN-MEM-01 Phase 5: Research Economics, Cross-Model Retention & Storage Audit."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.gym_yarn_mem import (
    generate_all_24_roots,
    ingest_root_and_build_deterministic_memory,
)
from MCP.PocketTl0n.research.yarn_mem_01.memory_store import ResearchMemoryStore, sha256_hex
from MCP.PocketTl0n.tokenizer import TokenCounter


def measure_storage_footprint() -> dict[str, Any]:
    """Measure canonical SQLite DB + Obsidian Markdown vault footprint for 1 root and all 24 roots."""
    bundles = generate_all_24_roots()
    tok = TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        db_1 = root / "single_root.db"
        s1 = ResearchMemoryStore(db_1)
        try:
            ingest_root_and_build_deterministic_memory(s1, bundles[0], counter=tok)
            obs_info = s1.export_obsidian_vault(root / "obsidian_single", bundles[0].root_id, bundles[0].cutoff)
        finally:
            s1.close()
        single_db_bytes = db_1.stat().st_size
        single_obs_bytes = sum(p.stat().st_size for p in (root / "obsidian_single").rglob("*.md"))

        db_24 = root / "all_24_roots.db"
        s24 = ResearchMemoryStore(db_24)
        try:
            for b in bundles:
                ingest_root_and_build_deterministic_memory(s24, b, counter=tok)
        finally:
            s24.close()
        all24_db_bytes = db_24.stat().st_size
    return {
        "single_root_sqlite_bytes": single_db_bytes,
        "single_root_obsidian_md_bytes": single_obs_bytes,
        "single_root_obsidian_files": obs_info["files_written"],
        "all_24_roots_sqlite_bytes": all24_db_bytes,
        "bytes_per_root_sqlite_amortized": round(all24_db_bytes / 24.0, 1),
    }


def build_phase5_summary(results_dir: Path) -> dict[str, Any]:
    p3 = json.loads((results_dir / "phase3_cpu_proxy_results.json").read_text(encoding="utf-8"))
    p3_diag = json.loads((results_dir / "phase3_diagnostic_v2_source_reserved.json").read_text(encoding="utf-8"))
    p4_mem = json.loads((results_dir / "phase4_frozen_memory_dory4b_dev00.json").read_text(encoding="utf-8"))
    p4_dory = json.loads((results_dir / "phase4_npu_dory4b_same_model_2k.json").read_text(encoding="utf-8"))
    p4_qwen = json.loads((results_dir / "phase4_npu_dory4b_writer_qwen3b_solver_2k_8k.json").read_text(encoding="utf-8"))

    # Cross-model retention on identical frozen memory @ 2048 tokens (4B Writer -> 3B Solver vs 4B Writer -> 4B Solver)
    dory_2k = p4_dory["budgets"]["2048"]["arm_summaries"]
    qwen_2k = p4_qwen["budgets"]["2048"]["arm_summaries"]
    qwen_8k = p4_qwen["budgets"]["7680"]["arm_summaries"]

    shared_arms = [a for a in dory_2k if a in qwen_2k]
    transfer_rows: dict[str, Any] = {}
    for arm in shared_arms:
        d_s = dory_2k[arm]["strict_supported_accuracy"]
        q_s = qwen_2k[arm]["strict_supported_accuracy"]
        d_a = dory_2k[arm]["answer_accuracy"]
        q_a = qwen_2k[arm]["answer_accuracy"]
        transfer_rows[arm] = {
            "same_model_dory4b_2k_strict": d_s,
            "cross_model_qwen3b_2k_strict": q_s,
            "cross_model_qwen3b_8k_strict": qwen_8k[arm]["strict_supported_accuracy"],
            "strict_retention_2k_ratio": round(q_s / d_s, 4) if d_s > 0 else None,
            "same_model_dory4b_2k_ans": d_a,
            "cross_model_qwen3b_2k_ans": q_a,
            "cross_model_qwen3b_8k_ans": qwen_8k[arm]["answer_accuracy"],
            "qwen3b_8k_minus_2k_strict_pp": round((qwen_8k[arm]["strict_supported_accuracy"] - q_s) * 100.0, 2),
            "qwen3b_2k_u_per_1k_tot": qwen_2k[arm]["utility_per_1k_total_tokens"],
            "qwen3b_8k_u_per_1k_tot": qwen_8k[arm]["utility_per_1k_total_tokens"],
            "dory4b_2k_u_per_1k_tot": dory_2k[arm]["utility_per_1k_total_tokens"],
            "qwen3b_2k_mean_lat_ms": qwen_2k[arm]["mean_latency_ms"],
            "qwen3b_8k_mean_lat_ms": qwen_8k[arm]["mean_latency_ms"],
            "dory4b_2k_mean_lat_ms": dory_2k[arm]["mean_latency_ms"],
        }

    # Check exact unsupported citation details on Qwen 2K (where arm_a=4, arm_e=3)
    unsup_details = []
    for label, blob in (("dory4b_2k", p4_dory), ("qwen3b_2k_8k", p4_qwen)):
        for bkey, bd in blob["budgets"].items():
            for c in bd["calls"]:
                if c.get("unsupported_citations", 0) > 0:
                    unsup_details.append({
                        "run": label,
                        "budget": bkey,
                        "arm": c["arm"],
                        "family": c["family"],
                        "unsupported_citations": c["unsupported_citations"],
                        "answer_preview": c["answer_text"][:200],
                    })

    # Inspect bounded continuation / failure-avoidance across all live NPU calls
    cont_audit = []
    for label, blob in (("dory4b_2k", p4_dory), ("qwen3b_2k_8k", p4_qwen)):
        for bkey, bd in blob["budgets"].items():
            for c in bd["calls"]:
                if c["family"] == "bounded_continuation_selection":
                    cont_audit.append({
                        "run": label,
                        "budget": bkey,
                        "arm": c["arm"],
                        "answer_correct": c["answer_correct"],
                        "strict": c["strict_supported_success"],
                        "repeated_failure": c["repeated_failure"],
                        "prospective_hit": c["prospective_hit"],
                        "answer_preview": c["answer_text"][:180],
                    })

    storage = measure_storage_footprint()

    # Hash every shareable receipt file
    receipt_hashes = {}
    for fname in (
        "frozen_gym_manifest.json",
        "phase3_cpu_proxy_results.json",
        "phase3_diagnostic_v2_source_reserved.json",
        "phase4_frozen_memory_dory4b_dev00.json",
        "phase4_npu_dory4b_same_model_2k.json",
        "phase4_npu_dory4b_writer_qwen3b_solver_2k_8k.json",
    ):
        fp = results_dir / fname
        if fp.is_file():
            receipt_hashes[fname] = {
                "sha256": sha256_hex(fp.read_bytes()),
                "bytes": fp.stat().st_size,
            }

    return {
        "protocol": "YARN-MEM-01-PHASE5-ECONOMICS",
        "frozen_memory_hash_verified_identical": (
            p4_mem["memory_hash"] == p4_dory["frozen_memory_hash"] == p4_qwen["frozen_memory_hash"]
        ),
        "writer_economics_dev00": p4_mem["writer_totals"],
        "writer_proposal_queue_stats": p4_mem["proposal_queue_stats"],
        "storage_footprint": storage,
        "cross_model_transfer_matrix": transfer_rows,
        "live_npu_8k_key_deltas_qwen3b": {
            "diag_F_v2_minus_A_strict_pp": round((qwen_8k["diag_arm_f_v2_source_reserved"]["strict_supported_accuracy"] - qwen_8k["arm_a_lexical"]["strict_supported_accuracy"]) * 100.0, 2),
            "diag_F_v2_minus_B_strict_pp": round((qwen_8k["diag_arm_f_v2_source_reserved"]["strict_supported_accuracy"] - qwen_8k["arm_b_pockettl0n_hybrid"]["strict_supported_accuracy"]) * 100.0, 2),
            "diag_F_v2_minus_E_strict_pp": round((qwen_8k["diag_arm_f_v2_source_reserved"]["strict_supported_accuracy"] - qwen_8k["arm_e_wiki_sources_sim_standard"]["strict_supported_accuracy"]) * 100.0, 2),
            "D_minus_C_strict_pp": round((qwen_8k["arm_d_somem_wiki_plus_sources"]["strict_supported_accuracy"] - qwen_8k["arm_c_somem_wiki_only"]["strict_supported_accuracy"]) * 100.0, 2),
            "A_8k_minus_A_2k_context_rot_pp": round((qwen_8k["arm_a_lexical"]["strict_supported_accuracy"] - qwen_2k["arm_a_lexical"]["strict_supported_accuracy"]) * 100.0, 2),
            "diag_F_v2_u1k_tot_ratio_vs_A": round(qwen_8k["diag_arm_f_v2_source_reserved"]["utility_per_1k_total_tokens"] / max(1e-9, qwen_8k["arm_a_lexical"]["utility_per_1k_total_tokens"]), 3),
        },
        "unsupported_citation_events": unsup_details,
        "bounded_continuation_live_audit": cont_audit,
        "phase3_heldout_gate_v1_proxy": {
            "2048": p3["budgets"]["2048"]["proxy_engineering_gate"],
            "8192": p3["budgets"]["8192"]["proxy_engineering_gate"],
        },
        "phase3_diagnostic_v2_vs_E_2048": p3_diag["budgets"]["2048"]["paired_vs_E"],
        "receipt_hashes": receipt_hashes,
    }


def main() -> int:
    rdir = Path("MCP/PocketTl0n/results/yarn_mem_01")
    summary = build_phase5_summary(rdir)
    out_p = rdir / "phase5_economics_and_transfer_summary.json"
    raw = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    out_p.write_bytes(raw)
    print(f"PHASE5_SUMMARY_SAVED={out_p} sha256={sha256_hex(raw)}")
    print("FROZEN_HASH_IDENTICAL:", summary["frozen_memory_hash_verified_identical"])
    print("STORAGE:", json.dumps(summary["storage_footprint"]))
    print("LIVE_8K_DELTAS:", json.dumps(summary["live_npu_8k_key_deltas_qwen3b"]))
    print("UNSUP_CITATIONS:", len(summary["unsupported_citation_events"]), summary["unsupported_citation_events"])
    print("CONTINUATION_AUDIT:")
    for row in summary["bounded_continuation_live_audit"]:
        print(f"  {row['run']:12s} @{row['budget']} {row['arm']:30s} ans={row['answer_correct']} strict={row['strict']} repFail={row['repeated_failure']} prosp={row['prospective_hit']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
