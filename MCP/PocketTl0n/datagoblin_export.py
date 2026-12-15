"""PTL-04B Section 10: DataGoblin Research-Memory Skill Export & Cross-Repo Transfer.

Exports the complete PocketTl0n research-memory controller skill package in strict compliance
with ``DataGoblin/AGENTS.md`` and ``schemas/data_corpus_handoff.schema.json``:
  - Public typed environment contract (observation schema, 6-action space, utility reward)
  - Sanitized ``dev``-only trajectories (zero raw corpus text, zero queries, zero val/test leakage)
  - Trained checkpoint registry carrying SHA-256 hashes and canonical external/HF URIs
    (never committing raw binary weight blobs into Git)
  - Cross-repository transfer audit measuring whether a controller trained strictly on ``dev``
    repositories transfers to unseen ``fresh_confirmation`` repositories/domains
  - Strict ``DataCorpusHandoff v1`` compliance (``sorter_output_is_authority: false``,
    ``evaluation_items_exported_to_training: false``, ``raw_content_in_manifest: false``,
    ``larger_model_training_permitted: false``).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .recurrent_selector import CONTROLLER_ACTIONS, D_CAND_OBS, D_GAP_OBS, D_QUERY_OBS, MAX_CANDIDATES
from .store import digest, wire


def build_datagoblin_skill_contract() -> dict[str, Any]:
    """Return the typed DataGoblin Research-Memory Management Skill contract."""
    return {
        "schema": "datagoblin.research_memory_skill_contract.v1",
        "skill_id": "pockettl0n.research_memory_manager.v1",
        "environment": {
            "name": "PocketTl0nResearchMemoryEnv",
            "version": "0.4.0-ptl04b",
            "immutable_corpus_snapshot_required": True,
            "oracle_access_at_inference": False,
            "default_production_policy": "fixed_budget_replacement",
            "promotion_rule": (
                "Preserve fixed_budget_replacement as default until a learned controller clears "
                "independent fresh_confirmation root-bootstrap gates without unacceptable regression."
            ),
        },
        "observation_space": {
            "query_features_dim": D_QUERY_OBS,
            "gap_and_budget_features_dim": D_GAP_OBS,
            "candidate_features_dim": D_CAND_OBS,
            "max_candidates": MAX_CANDIDATES,
            "slots": ["h_query", "h_cands", "h_mem", "h_req", "h_conf", "h_budget"],
            "raw_text_in_observation_export": False,
        },
        "action_space": {
            "discrete_actions": list(CONTROLLER_ACTIONS),
            "candidate_ranking_head": "continuous_marginal_utility_logits[M]",
            "stopping_head": "scalar_stop_probability",
        },
        "reward_function": {
            "name": "counterfactual_research_evidence_utility",
            "positive_terms": [
                "claim_level_evidence_support (0.40)",
                "gold_evidence_recall (0.30)",
                "complete_evidence_set_recovery (0.20)",
                "current_revision_recovery (0.10)",
                "true_abstention_on_unanswerable (1.0)",
            ],
            "penalties": [
                "false_abstention_on_answerable (-0.25)",
                "rendered_token_cost (-0.06 * tokens / 8192)",
                "external_search_ops (-0.005 * ops)",
                "stale_superseded_candidate_penalty",
                "duplicate_content_redundancy_penalty",
            ],
        },
    }


def export_datagoblin_ptl04b_package(
    out_dir: Path,
    *,
    corpus_snapshot: str,
    gym_commitment_hash: str,
    dev_examples: Sequence[Mapping[str, Any]],
    dev_roots: Sequence[str],
    fresh_confirmation_roots: Sequence[str],
    checkpoint_records: Sequence[Mapping[str, Any]],
    transfer_summary: Mapping[str, Any],
    verdict: Mapping[str, Any],
    hf_repo_uri: str | None = None,
) -> dict[str, Any]:
    """Write strictly sanitized DataGoblin skill bundle & DataCorpusHandoff v1 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # Zero-leakage guard: refuse any non-dev trajectory in training export!
    sanitized_trajs: list[dict[str, Any]] = []
    for ex in dev_examples:
        if str(ex.get("split")) != "dev":
            raise ValueError(f"DATAGOBLIN LEAKAGE GUARD: non-dev split {ex.get('split')!r} in training export")
        sanitized_trajs.append({
            "task_id": str(ex["task_id"]),
            "research_root": str(ex["research_root"]),
            "split": "dev",
            "budget_tokens": int(ex["budget_tokens"]),
            "q_vec": [round(float(x), 4) for x in ex["q_vec"]],
            "gap_vec": [round(float(x), 4) for x in ex["gap_vec"]],
            "n_candidates": len(ex["cand_vecs"]),
            "action_label": CONTROLLER_ACTIONS[int(ex["action_label"])],
            "stop_target": round(float(ex["stop_target"]), 4),
            "expect_abstain": bool(ex["expect_abstain"]),
            "positive_candidate_count": sum(1 for v in ex["cand_targets"] if float(v) >= 0.7),
        })

    traj_path = out_dir / "datagoblin_dev_skill_trajectories.jsonl"
    traj_text = "\n".join(wire(r) for r in sanitized_trajs) + ("\n" if sanitized_trajs else "")
    traj_path.write_text(traj_text, encoding="utf-8", newline="\n")
    traj_sha = hashlib.sha256(traj_path.read_bytes()).hexdigest()

    contract = build_datagoblin_skill_contract()
    contract_path = out_dir / "datagoblin_skill_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8", newline="\n")
    contract_sha = hashlib.sha256(contract_path.read_bytes()).hexdigest()

    policy_hash = digest(wire({"contract_sha": contract_sha, "verdict": verdict["verdict"]}))
    handoff = {
        "schema_version": "1.0",
        "handoff_id": f"ptl04b_research_memory_{corpus_snapshot[:12]}",
        "policy_version": "ptl-04b-v1",
        "policy_hash": policy_hash,
        "source_dataset_manifest_sha256": traj_sha,
        "sorter_evaluation_hash": digest(wire(transfer_summary)),
        "sorter_output_is_authority": False,
        "released_lanes": {
            "research_memory_management": {
                "status": "candidate_skill_evaluated",
                "verdict": verdict["verdict"],
                "default_policy_preserved": verdict["recommended_default_policy"],
                "dev_roots": sorted(set(dev_roots)),
                "fresh_confirmation_roots_held_out": sorted(set(fresh_confirmation_roots)),
                "dev_trajectory_count": len(sanitized_trajs),
                "cross_repo_transfer": dict(transfer_summary),
            }
        },
        "evaluation_item_count": int(transfer_summary.get("fresh_confirmation_task_count", 0)),
        "evaluation_commitment_hash": gym_commitment_hash,
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "dedup_audit": "exact_content_sha256_blob_dedup_and_4way_root_union_find",
        "deletion_audit": "content_policy_secret_and_pii_exclusion_applied",
        "larger_model_training_permitted": False,
        "next_gate": (
            "matched_gpu_answer_pilot"
            if verdict.get("cpu_confirmation_gate_passed_for_gpu")
            else "cpu_discovery_or_granularity_redesign"
        ),
        "checkpoints_external_registry": {
            "weights_committed_to_git": False,
            "hf_repo_uri": hf_repo_uri,
            "checkpoints": [dict(c) for c in checkpoint_records],
        },
        "contract_file": contract_path.name,
        "contract_sha256": contract_sha,
        "trajectories_file": traj_path.name,
        "trajectories_sha256": traj_sha,
    }
    handoff_path = out_dir / "datagoblin_handoff_v1.json"
    handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8", newline="\n")
    handoff_sha = hashlib.sha256(handoff_path.read_bytes()).hexdigest()

    return {
        "contract": contract,
        "handoff": handoff,
        "contract_sha256": contract_sha,
        "trajectories_sha256": traj_sha,
        "handoff_sha256": handoff_sha,
    }
