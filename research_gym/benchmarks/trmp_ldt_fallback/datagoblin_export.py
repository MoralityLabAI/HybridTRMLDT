"""DataGoblin-Compatible Exporter for TRMP-LDT-FALLBACK-GYM-01.

Exports:
  1. verifier_backed_training_candidates.jsonl:
       STRICTLY independently verified SAT certificates ('independent_sat_certificate')
       and independently replayed DRAT UNSAT proofs ('verified_unsat_drat_proof').
       Includes bounded public observations, action traces, repair/counterfactual steps,
       and charged CPU costs.
  2. routing_eval_records.jsonl:
       Separate routing evaluation stream containing trusted UNSAT verdicts without DRAT
       proofs ('trusted_solver_verdict') and explicit UNKNOWN outcomes ('abstained',
       'hard_timeout', 'hard_memory_limit'), with explicit epistemic labels and
       eligible_for_proof_training=false.
  3. verifier_backed_training_manifest.json:
       SHA-256 digests, split-custody audit, root-cap enforcement, and counts.

Split custody:
  - Enforces non-overlap of canonical formula hashes across splits.
  - Enforces per-root presentation cap (`max_per_root`).
  - Strictly excludes reserved seeds 610000..610063 and ARG-03-N.
  - Scrubs local filesystem paths and secrets.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from controller import VOIController, run_direct_exact, run_static_candidate_policy
from families import assert_seed_custody, build_root_suite
from ldt_env import LDTFallbackEpisode
from solver_backends import (
    HardLimitedSubprocessBackend,
    ProofProducingExactBackend,
    Z3NativeExactBackend,
    verify_cnf_sat,
)

MAX_PROOF_LINES_IN_RECORD = 256


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bounded_public_observation(obs: Dict[str, Any]) -> Dict[str, Any]:
    """Bounded, public-only observation (no clauses blob, no oracle truth, no local paths)."""
    return {
        "n": int(obs["n"]),
        "m": int(obs["m"]),
        "density": round(float(obs["density"]), 6),
        "formula_sha256": str(obs["formula_sha256"]),
        "used_flips": int(obs["used_flips"]),
        "remaining_flips": int(obs["remaining_flips"]),
        "remaining_candidates": int(obs["remaining_candidates"]),
        "cpu_ns": int(obs["cpu_ns"]),
        "public_features": [round(float(x), 6) for x in obs["public_features"]],
        "candidates": [
            {
                "id": int(c["id"]),
                "noise": float(c["noise"]),
                "used": int(c["used"]),
                "best_unsatisfied": int(c["best_unsatisfied"]),
                "current_unsatisfied": int(c["current_unsatisfied"]),
                "last_improvement": int(c["last_improvement"]),
                "stall": int(c["stall"]),
            }
            for c in obs.get("candidates", [])[:4]
        ],
    }


def _scrub_check(text: str) -> None:
    """Assert no local user paths or tokens appear in exported JSONL."""
    forbidden = ("C:\\Users\\", "/mnt/c/Users/", "/home/tester/", "hf_", "ghp_")
    for tok in forbidden:
        if tok in text:
            raise ValueError(f"Scrub violation: forbidden token {tok!r} detected in export")


def build_datagoblin_record(
    *,
    split: str,
    root_id: str,
    instance_id: str,
    family: str,
    stratum: str,
    seed: int,
    initial_obs: Dict[str, Any],
    receipt: Dict[str, Any],
    assignment: Optional[List[int]] = None,
    clauses: Optional[Sequence[Sequence[int]]] = None,
    drat_proof_lines: Optional[List[str]] = None,
    repair_trajectory: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Construct a DataGoblin-compatible trajectory record with strict epistemic tagging."""
    assert_seed_custody(seed, f"export_{split}_{root_id}")
    evidence = str(receipt["evidence"])
    status = str(receipt["status"])

    # Independent re-verification guard for SAT before marking training-eligible!
    sat_reverified = False
    assignment_sha256 = None
    if status == "SAT" and evidence == "independent_sat_certificate":
        if assignment is None or clauses is None or not verify_cnf_sat(clauses, assignment, int(receipt["n"])):
            raise RuntimeError(f"Refusing export: SAT certificate failed independent re-check on {instance_id}")
        sat_reverified = True
        assignment_sha256 = _sha256_text(json.dumps(assignment, separators=(",", ":")))

    # Independent DRAT check flag
    drat_reverified = (
        status == "UNSAT"
        and evidence == "verified_unsat_drat_proof"
        and int(receipt.get("proof_meta", {}).get("drat_rc", 0)) == 1
    )

    if sat_reverified:
        epistemic_label = "independent_sat_certificate"
        eligible = True
    elif drat_reverified:
        epistemic_label = "verified_unsat_drat_proof"
        eligible = True
    elif status == "UNSAT" and evidence == "trusted_solver_verdict":
        epistemic_label = "trusted_unsat_verdict_no_proof"
        eligible = False
    else:
        epistemic_label = f"unknown_outcome:{evidence}"
        eligible = False

    record: Dict[str, Any] = {
        "schema": "datagoblin.trmp_ldt_fallback.trajectory.v1",
        "split": split,
        "root_id": root_id,
        "instance_id": instance_id,
        "family": family,
        "stratum": stratum,
        "formula_sha256": str(receipt["formula_sha256"]),
        "public_observation_initial": _bounded_public_observation(initial_obs),
        "actions": [
            {
                "step": int(a["step"]),
                "action": a["action"],
                "cpu_ns": int(a["cpu_ns"]),
                "best_unsat": int(a["best_unsat"]),
                "used_flips": int(a["used_flips"]),
                "done": bool(a["done"]),
                "status": str(a["status"]),
            }
            for a in receipt.get("actions", [])[:32]
        ],
        "costs": {
            "total_cpu_ns": int(receipt["cpu_ns"]),
            "setup_cpu_ns": int(receipt.get("setup_cpu_ns", 0)),
            "search_cpu_ns": int(receipt.get("search_cpu_ns", 0)),
            "controller_cpu_ns": int(receipt.get("controller_cpu_ns", 0)),
            "fallback_cpu_ns": int(receipt.get("fallback_cpu_ns", 0)),
            "verify_cpu_ns": int(receipt.get("verify_cpu_ns", 0)),
            "used_flips": int(receipt["used_flips"]),
            "num_candidates": int(receipt.get("num_candidates", 0)),
        },
        "outcome": {
            "status": status,
            "evidence": evidence,
            "epistemic_label": epistemic_label,
            "completed": int(receipt["completed"]),
            "eligible_for_proof_training": eligible,
            "backend": str(receipt["backend"]),
        },
    }

    if repair_trajectory is not None:
        record["repair_trajectory"] = repair_trajectory[:16]

    if sat_reverified:
        record["certificate"] = {
            "kind": "sat_assignment",
            "n": int(receipt["n"]),
            "assignment_sha256": assignment_sha256,
            "assignment": assignment,
        }
    elif drat_reverified:
        pm = receipt.get("proof_meta", {})
        cert: Dict[str, Any] = {
            "kind": "unsat_drat_proof",
            "proof_sha256": pm.get("proof_sha256"),
            "proof_lines_total": int(pm.get("proof_lines", 0)),
            "additions_checked": int(pm.get("additions_checked", 0)),
            "rup_steps": int(pm.get("rup_steps", 0)),
            "rat_steps": int(pm.get("rat_steps", 0)),
            "deletions_applied": int(pm.get("deletions_applied", 0)),
            "drat_verifier": "native_ext.cpp/drat_verify_v1",
        }
        if drat_proof_lines is not None:
            cert["proof_truncated"] = len(drat_proof_lines) > MAX_PROOF_LINES_IN_RECORD
            cert["proof_excerpt"] = drat_proof_lines[:MAX_PROOF_LINES_IN_RECORD]
        record["certificate"] = cert

    return record


def export_dataset(
    out_dir: Path,
    *,
    train_roots: Sequence[int] = (0, 1, 2, 3),
    eval_roots: Sequence[int] = (0, 1),
    max_per_root: int = 25,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate and verify DataGoblin candidate training records & routing eval records."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path or (HERE / "results" / "frozen_controller_manifest.json")
    voi_ctrl = None
    if m_path.exists():
        fm = json.loads(m_path.read_text(encoding="utf-8"))
        if "voi_controller" in fm:
            voi_ctrl = VOIController.from_dict(fm["voi_controller"])

    # Training candidates come strictly from dev split roots (NEVER confirm!)
    dev_suite = build_root_suite("dev", list(train_roots), include_unseen=False)
    # Routing evaluation records include separate calibration roots with Z3 trusted-UNSAT & UNKNOWN controls
    cal_suite = build_root_suite("calibration", list(eval_roots), include_unseen=False)

    training_candidates: List[Dict[str, Any]] = []
    routing_eval_records: List[Dict[str, Any]] = []
    seen_formula_hashes_by_split: Dict[str, set[str]] = defaultdict(set)
    per_root_counts: Dict[str, int] = Counter()

    # 1. Verifier-backed SAT certificates & independently replayed DRAT UNSAT proofs (dev split only)
    with ProofProducingExactBackend("cadical195", verify_proofs=True, retain_proof_lines=True) as pb:
        for inst in dev_suite:
            if per_root_counts[inst.root_id] >= max_per_root:
                continue
            if inst.formula_sha256 in seen_formula_hashes_by_split["train"]:
                continue
            with LDTFallbackEpisode.from_instance(inst, pb) as ep:
                init_obs = ep.observe()
                if voi_ctrl is not None:
                    rec = voi_ctrl.run_episode(ep)
                else:
                    rec = run_static_candidate_policy(ep, 1024, 0.55, 1)
                # Build compact repair trajectory (best_unsat progression across heuristic steps -> fallback)
                repair_traj = [
                    {
                        "step": a["step"],
                        "action": a["action"].get("action"),
                        "best_unsat": a["best_unsat"],
                        "used_flips": a["used_flips"],
                    }
                    for a in rec["actions"]
                ]
                dg_rec = build_datagoblin_record(
                    split="train",
                    root_id=inst.root_id,
                    instance_id=inst.instance_id,
                    family=inst.family,
                    stratum=inst.stratum,
                    seed=inst.seed,
                    initial_obs=init_obs,
                    receipt=rec,
                    assignment=ep.assignment,
                    clauses=inst.clauses,
                    drat_proof_lines=ep.drat_proof_lines,
                    repair_trajectory=repair_traj,
                )
            if dg_rec["outcome"]["eligible_for_proof_training"]:
                training_candidates.append(dg_rec)
                seen_formula_hashes_by_split["train"].add(inst.formula_sha256)
                per_root_counts[inst.root_id] += 1
            else:
                routing_eval_records.append(dg_rec)

    # 2. Separate routing eval stream with Z3 trusted_solver_verdict (UNSAT without proof) & explicit UNKNOWN
    with Z3NativeExactBackend("qffd_reset") as zb:
        for idx, inst in enumerate(cal_suite[:24]):
            if inst.formula_sha256 in seen_formula_hashes_by_split["train"]:
                continue
            with LDTFallbackEpisode.from_instance(inst, zb) as ep:
                init_obs = ep.observe()
                rec = run_static_candidate_policy(ep, 512, 0.55, 1)
                dg_rec = build_datagoblin_record(
                    split="calibration_routing",
                    root_id=inst.root_id,
                    instance_id=inst.instance_id,
                    family=inst.family,
                    stratum=inst.stratum,
                    seed=inst.seed,
                    initial_obs=init_obs,
                    receipt=rec,
                    assignment=ep.assignment,
                    clauses=inst.clauses,
                )
            seen_formula_hashes_by_split["calibration_routing"].add(inst.formula_sha256)
            routing_eval_records.append(dg_rec)

    # Add explicit UNKNOWN outcomes (abstain + hard_timeout) strictly to routing_eval_records
    if cal_suite:
        sample_inst = cal_suite[0]
        with ProofProducingExactBackend("cadical195", verify_proofs=True) as pb_u:
            with LDTFallbackEpisode.from_instance(sample_inst, pb_u, soft_cpu_ns=1) as ep_abs:
                init_obs = ep_abs.observe()
                ep_abs.step({"action": "abstain"})
                rec_abs = ep_abs.receipt()
                routing_eval_records.append(
                    build_datagoblin_record(
                        split="calibration_routing",
                        root_id=sample_inst.root_id,
                        instance_id=f"{sample_inst.instance_id}_abstain",
                        family=sample_inst.family,
                        stratum=sample_inst.stratum,
                        seed=sample_inst.seed,
                        initial_obs=init_obs,
                        receipt=rec_abs,
                    )
                )
        hard_b = HardLimitedSubprocessBackend("pysat:cadical195", timeout_s=0.0005, max_rss_mb=512)
        unsat_cand = next((x for x in cal_suite if x.family == "random_3sat" and x.n >= 96), sample_inst)
        with LDTFallbackEpisode.from_instance(unsat_cand, hard_b) as ep_to:
            init_obs = ep_to.observe()
            rec_to = run_direct_exact(ep_to)
            routing_eval_records.append(
                build_datagoblin_record(
                    split="calibration_routing",
                    root_id=unsat_cand.root_id,
                    instance_id=f"{unsat_cand.instance_id}_timeout",
                    family=unsat_cand.family,
                    stratum=unsat_cand.stratum,
                    seed=unsat_cand.seed,
                    initial_obs=init_obs,
                    receipt=rec_to,
                )
            )

    # Strict custody assertions before writing
    assert seen_formula_hashes_by_split["train"].isdisjoint(seen_formula_hashes_by_split["calibration_routing"])
    for r in training_candidates:
        assert r["outcome"]["eligible_for_proof_training"] is True
        assert r["outcome"]["epistemic_label"] in ("independent_sat_certificate", "verified_unsat_drat_proof")

    train_path = out_dir / "verifier_backed_training_candidates.jsonl"
    routing_path = out_dir / "routing_eval_records.jsonl"

    train_text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in training_candidates)
    routing_text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in routing_eval_records)
    _scrub_check(train_text)
    _scrub_check(routing_text)

    train_path.write_text(train_text, encoding="utf-8")
    routing_path.write_text(routing_text, encoding="utf-8")

    train_labels = Counter(r["outcome"]["epistemic_label"] for r in training_candidates)
    routing_labels = Counter(r["outcome"]["epistemic_label"] for r in routing_eval_records)
    train_families = Counter(r["family"] for r in training_candidates)

    manifest = {
        "schema": "TRMP-LDT-FALLBACK-GYM-01/verifier_backed_training_manifest/v1",
        "files": {
            "verifier_backed_training_candidates": {
                "filename": train_path.name,
                "records": len(training_candidates),
                "sha256": _sha256_file(train_path),
                "bytes": train_path.stat().st_size,
            },
            "routing_eval_records": {
                "filename": routing_path.name,
                "records": len(routing_eval_records),
                "sha256": _sha256_file(routing_path),
                "bytes": routing_path.stat().st_size,
            },
        },
        "custody": {
            "training_split_source": "dev_only",
            "confirm_roots_excluded": True,
            "reserved_seeds_610000_610063_excluded": True,
            "arg03n_excluded": True,
            "cross_split_formula_overlap": 0,
            "max_per_root": max_per_root,
            "local_paths_and_secrets_scrubbed": True,
            "trusted_unsat_in_training_candidates": 0,
            "unknown_in_training_candidates": 0,
        },
        "training_candidate_breakdown": {
            "by_epistemic_label": dict(sorted(train_labels.items())),
            "by_family": dict(sorted(train_families.items())),
        },
        "routing_eval_breakdown": {
            "by_epistemic_label": dict(sorted(routing_labels.items())),
        },
    }
    manifest_out = out_dir / "verifier_backed_training_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results")
    ap.add_argument("--max-per-root", type=int, default=20)
    args = ap.parse_args()
    m = export_dataset(args.out_dir, max_per_root=args.max_per_root)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
