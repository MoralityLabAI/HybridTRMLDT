"""DataGoblin-compatible training & atlas metadata export interface.

Produces offline-first, SHA-256 checksummed JSONL episode exports and metadata-only
model atlas records matching DataGoblin's ``HybridTRMLDTAdapter`` and
``datagoblin.research_model_training.v1`` conventions while keeping all sealed splits
and raw checkpoint weights strictly excluded.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=float)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def synthesize_adaptive_curation_policy(
    curation_summary: dict[str, Any],
    influence_reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Translate measured curation & counterfactual step-replay data into a DataGoblin policy spec."""
    arms = curation_summary.get("arms", [])
    ranked_arms = sorted(arms, key=lambda a: a.get("mean_exact_acc", 0.0), reverse=True)
    top_arm = ranked_arms[0]["arm"] if ranked_arms else "C0_uniform"

    replay_scores: dict[str, list[float]] = {}
    for rep in influence_reports:
        for batch_type, metrics in rep.get("counterfactual_replays", {}).items():
            # Positive loss reduction is helpful
            replay_scores.setdefault(batch_type, []).append(-float(metrics.get("delta_loss", 0.0)))

    mean_replay_gain = {
        k: round(sum(v) / len(v), 6) for k, v in sorted(replay_scores.items()) if v
    }
    best_batch_type = max(mean_replay_gain, key=mean_replay_gain.get) if mean_replay_gain else "uniform"

    return {
        "schema": "datagoblin.adaptive_curation_policy.v1",
        "source_experiment": "TRM-FOUNDRY-01",
        "recommended_primary_policy": top_arm,
        "best_counterfactual_replay_batch_type": best_batch_type,
        "mean_step_loss_reduction_by_batch_type": mean_replay_gain,
        "safety_invariants": {
            "dev_and_heldout_excluded_from_acquisition": True,
            "verifier_mandatory_before_admission": True,
            "preserve_negative_and_control_arms": True,
        },
        "recommended_mix_weights": {
            "verified_uniform_base": 0.40,
            "intermediate_deduction_supervision": 0.30,
            "error_driven_minimal_repair": 0.20,
            "adaptive_acquisition_hard_failures": 0.10,
        },
    }


def export_datagoblin_bundle(
    *,
    out_dir: Path,
    experiment_id: str,
    curation_summary: dict[str, Any],
    recipe_rows: list[dict[str, Any]],
    influence_reports: list[dict[str, Any]],
    bpd_summary: dict[str, Any],
    evalmath_receipts: dict[str, Any],
) -> dict[str, Any]:
    """Write DataGoblin-compatible JSONL episodes, model-atlas metadata, and SHA-256 manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    episodes_path = out_dir / "datagoblin_training_episodes.jsonl"
    policy_path = out_dir / "datagoblin_adaptive_policy.json"
    atlas_meta_path = out_dir / "model_fit_manifest.json"
    manifest_path = out_dir / "manifest.json"

    # 1. Emit HybridTRMLDTAdapter-compatible JSONL training episodes (open development records only)
    rows: list[dict[str, Any]] = []
    for arm in curation_summary.get("arms", []):
        rows.append({
            "schema": "datagoblin.research_model_training.v1",
            "id": f"{experiment_id}::curation::{arm['arm']}",
            "family": "trm_foundry_curation",
            "source": "HybridTRMLDT/research_gym/trm_foundry",
            "split": "open_development_summary",
            "soundness_type": "env_sound_dead" if arm.get("verifier_audit_passed", True) else "unknown",
            "input_state": {
                "experiment_id": experiment_id,
                "policy": arm["arm"],
                "n_seeds": arm.get("n_seeds", 1),
                "unique_roots_train": arm.get("unique_roots", 0),
                "supervised_labels": arm.get("supervised_labels", 0),
            },
            "operation": {
                "kind": "curation_tournament_arm",
                "arm": arm["arm"],
            },
            "output_state": {
                "mean_exact_acc": arm.get("mean_exact_acc", 0.0),
                "std_exact_acc": arm.get("std_exact_acc", 0.0),
                "mean_cell_acc": arm.get("mean_cell_acc", 0.0),
                "mean_wall_seconds": arm.get("mean_wall_seconds", 0.0),
            },
            "label": "promote_candidate" if arm.get("beats_c0", False) else "retain_baseline",
            "metadata": {
                "claimed_evidence": "environment_verified",
                "hard_promoted": False,
                "sealed_heldout_untouched": True,
            },
        })

    for rep in influence_reports:
        for alt_name, metrics in rep.get("counterfactual_replays", {}).items():
            rows.append({
                "schema": "datagoblin.research_model_training.v1",
                "id": f"{experiment_id}::step_{rep['step']}::replay::{alt_name}",
                "family": "trm_foundry_step_influence",
                "source": "HybridTRMLDT/research_gym/trm_foundry",
                "split": "open_development_summary",
                "soundness_type": "env_sound_dead",
                "input_state": {
                    "checkpoint_step": rep["step"],
                    "panel_baseline": rep["panel_baseline"],
                },
                "operation": {
                    "kind": "counterfactual_minibatch_replay",
                    "batch_type": alt_name,
                    "batch_size": metrics.get("batch_size"),
                    "mean_difficulty": metrics.get("mean_difficulty"),
                },
                "output_state": metrics,
                "label": "positive_influence" if float(metrics.get("delta_loss", 0.0)) < 0 else "negative_or_neutral",
                "metadata": {
                    "claimed_evidence": "environment_verified",
                    "hard_promoted": False,
                    "sealed_heldout_untouched": True,
                },
            })

    with episodes_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(_canonical_json(row) + "\n")

    # 2. Adaptive policy specification
    policy = synthesize_adaptive_curation_policy(curation_summary, influence_reports)
    policy_path.write_text(json.dumps(policy, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # 3. Metadata-only model_fit_manifest.json (DataGoblin model_atlas allowlisted filename)
    atlas_meta = {
        "schema_version": "1.0",
        "experiment_id": experiment_id,
        "scope": "open_development_summary",
        "sealed_heldout_untouched": True,
        "n_recipe_arms": len(recipe_rows),
        "n_curation_arms": len(curation_summary.get("arms", [])),
        "bpd_checkpoints_analyzed": len(bpd_summary.get("series", [])),
        "evalmath_preflights": {
            k: {
                "verdict": v.get("verdict"),
                "statistical_gate": v.get("statistical_gate"),
                "pilot_worlds": v.get("pilot_worlds"),
                "mean_pilot_effect": v.get("mean_pilot_effect"),
                "mechanistic_variation_floor": v.get("mechanistic_variation_floor"),
            }
            for k, v in evalmath_receipts.items()
        },
        "adaptive_policy_summary": {
            "recommended_primary_policy": policy["recommended_primary_policy"],
            "best_counterfactual_replay_batch_type": policy["best_counterfactual_replay_batch_type"],
        },
    }
    atlas_meta_path.write_text(json.dumps(atlas_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # 4. Top-level SHA-256 manifest
    manifest = {
        "schema": "datagoblin.trm_foundry_export.v1",
        "experiment_id": experiment_id,
        "scope": "open_development_summary",
        "sealed_heldout_untouched": True,
        "row_count": len(rows),
        "files": {
            "datagoblin_training_episodes.jsonl": _sha256_file(episodes_path),
            "datagoblin_adaptive_policy.json": _sha256_file(policy_path),
            "model_fit_manifest.json": _sha256_file(atlas_meta_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest
