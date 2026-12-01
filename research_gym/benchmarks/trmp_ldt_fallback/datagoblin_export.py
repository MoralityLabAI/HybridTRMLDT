"""Hardened DataGoblin-Compatible Exporter with Content-Addressed Proof Store & Post-Serialization Replay.

TRMP-LDT-FALLBACK-GYM-02 hardening:
  1. Content-Addressed Artifact Store (`cas/`):
       - `cas/cnf/<formula_sha256>.cnf.gz`: complete canonical DIMACS original CNF.
       - `cas/sat/<assignment_sha256>.sat.json`: complete SAT witness (full bit vector).
       - `cas/drat/<proof_sha256>.drat.gz`: COMPLETE DRAT UNSAT proof (untruncated!).
  2. Strict Excerpt vs Authoritative Proof Separation:
       - JSONL records point to the authoritative content-addressed artifact paths & SHA-256 digests.
       - Any inline preview is stored under `display_excerpt` with `is_excerpt_only: true` and is
         NEVER treated as a verifiable proof artifact.
  3. Independent Post-Serialization Replay (`replay_verify_exported_dataset`):
       - Reads back serialized JSONL + CAS artifacts from disk, verifies every SHA-256 hash,
         re-parses the original DIMACS CNF, and independently replays:
           * `verify_cnf_sat(original_cnf, complete_witness, n)` for EVERY SAT record.
           * C++17 `verify_drat_proof(n, original_cnf, complete_drat_proof)` for EVERY UNSAT record.
       - Fails closed on any hash mismatch, truncation, or verification failure.
  4. Verified Outcome vs Optimal Action Label Separation:
       - Explicitly distinguishes `outcome_verification` (verified terminal SAT/UNSAT certificate)
         from `action_supervision` (`is_optimal_action_label: false`, `executed_trajectory_only_not_optimal_oracle`).
  5. Strict Split Custody & Epistemic Separation:
       - Training candidates contain ONLY verified SAT certificates and independently replayed DRAT UNSAT proofs.
       - Trusted UNSAT verdicts without DRAT proofs (`trusted_solver_verdict`) and `UNKNOWN` outcomes
         go ONLY to `routing_eval_records.jsonl` with `eligible_for_proof_training: false`.
       - Default deployment policy used for generation is `tuned_static` (never experimental unconfirmed policies).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from closeout_guards import validate_export_manifest
from controller import run_direct_exact, run_static_candidate_policy, run_tuned_static
from families import (
    assert_seed_custody,
    build_root_suite,
    canonical_formula_hash,
    clauses_to_dimacs,
    dimacs_to_clauses,
)
from ldt_env import LDTFallbackEpisode
from solver_backends import (
    HardLimitedSubprocessBackend,
    ProofProducingExactBackend,
    Z3NativeExactBackend,
    verify_cnf_sat,
    verify_drat_proof,
)

DISPLAY_EXCERPT_MAX_LINES = 24


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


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
    """Assert no local user paths or secrets appear in exported text."""
    forbidden = ("C:\\Users\\", "/mnt/c/Users/", "/home/tester/", "ghp_", "hf_")
    for tok in forbidden:
        if tok in text:
            raise ValueError(f"Scrub violation: forbidden token {tok!r} detected in export")


# ---------------- Content-Addressed Store Helpers ----------------

def _write_cas_cnf(out_dir: Path, n: int, clauses: Sequence[Sequence[int]]) -> Dict[str, Any]:
    fhash = canonical_formula_hash(n, clauses)
    dimacs = clauses_to_dimacs(n, clauses).encode("ascii")
    dimacs_sha256 = _sha256_bytes(dimacs)
    rel = Path("cas") / "cnf" / f"{fhash}.cnf.gz"
    target = out_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        # Deterministic gzip (mtime=0) for reproducible artifact hashes
        with target.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
                gz.write(dimacs)
    return {
        "kind": "canonical_dimacs_cnf",
        "formula_sha256": fhash,
        "dimacs_sha256": dimacs_sha256,
        "relpath": rel.as_posix(),
        "compressed_sha256": _sha256_file(target),
        "uncompressed_bytes": len(dimacs),
        "compressed_bytes": target.stat().st_size,
    }


def _write_cas_sat_witness(out_dir: Path, formula_sha256: str, n: int, assignment: Sequence[int]) -> Dict[str, Any]:
    bits = [int(x) for x in assignment]
    if len(bits) != n or any(x not in (0, 1) for x in bits):
        raise ValueError("Invalid SAT witness bit vector")
    assignment_sha256 = _sha256_text(json.dumps(bits, separators=(",", ":")))
    payload = {
        "schema": "datagoblin.cas.sat_witness.v1",
        "formula_sha256": formula_sha256,
        "n": int(n),
        "assignment_sha256": assignment_sha256,
        "assignment": bits,
    }
    raw = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
    rel = Path("cas") / "sat" / f"{assignment_sha256}.sat.json"
    target = out_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        target.write_bytes(raw)
    return {
        "kind": "complete_sat_witness",
        "assignment_sha256": assignment_sha256,
        "relpath": rel.as_posix(),
        "artifact_sha256": _sha256_file(target),
        "bytes": target.stat().st_size,
    }


def _write_cas_drat_proof(out_dir: Path, proof_lines: Sequence[str]) -> Dict[str, Any]:
    proof_text = "\n".join(proof_lines) + "\n"
    proof_bytes = proof_text.encode("ascii")
    proof_sha256 = _sha256_bytes(proof_bytes)
    rel = Path("cas") / "drat" / f"{proof_sha256}.drat.gz"
    target = out_dir / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        with target.open("wb") as raw_f:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz:
                gz.write(proof_bytes)
    return {
        "kind": "complete_drat_unsat_proof",
        "proof_sha256": proof_sha256,
        "relpath": rel.as_posix(),
        "compressed_sha256": _sha256_file(target),
        "proof_lines_total": len(proof_lines),
        "uncompressed_bytes": len(proof_bytes),
        "compressed_bytes": target.stat().st_size,
        "complete": True,
    }


def build_datagoblin_record(
    *,
    out_dir: Path,
    split: str,
    root_id: str,
    instance_id: str,
    family: str,
    stratum: str,
    seed: int,
    policy_executed: str,
    initial_obs: Dict[str, Any],
    receipt: Dict[str, Any],
    clauses: Sequence[Sequence[int]],
    assignment: Optional[List[int]] = None,
    drat_proof_lines: Optional[List[str]] = None,
    repair_trajectory: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a hardened DataGoblin record referencing content-addressed CNF & complete proof artifacts."""
    assert_seed_custody(seed, f"export_{split}_{root_id}")
    n = int(receipt["n"])
    evidence = str(receipt["evidence"])
    status = str(receipt["status"])

    # Always store content-addressed original CNF for independent replay!
    cnf_ref = _write_cas_cnf(out_dir, n, clauses)
    fhash = cnf_ref["formula_sha256"]
    if str(receipt["formula_sha256"]) != fhash:
        raise RuntimeError(f"Formula hash mismatch on {instance_id}")

    sat_reverified = False
    drat_reverified = False
    proof_artifact: Optional[Dict[str, Any]] = None
    display_excerpt: Optional[Dict[str, Any]] = None

    if status == "SAT" and evidence == "independent_sat_certificate":
        if assignment is None or not verify_cnf_sat(clauses, assignment, n):
            raise RuntimeError(f"Refusing export: SAT witness failed pre-write check on {instance_id}")
        sat_reverified = True
        proof_artifact = _write_cas_sat_witness(out_dir, fhash, n, assignment)
        display_excerpt = {
            "is_excerpt_only": True,
            "authoritative_artifact_relpath": proof_artifact["relpath"],
            "n_vars": n,
            "first_16_bits": [int(x) for x in assignment[:16]],
        }
    elif status == "UNSAT" and evidence == "verified_unsat_drat_proof":
        if not drat_proof_lines:
            raise RuntimeError(f"Refusing export: missing complete DRAT proof lines on {instance_id}")
        ok, meta = verify_drat_proof(n, clauses, drat_proof_lines)
        if not ok:
            raise RuntimeError(f"Refusing export: DRAT proof failed pre-write check on {instance_id}")
        drat_reverified = True
        proof_artifact = {
            **_write_cas_drat_proof(out_dir, drat_proof_lines),
            "additions_checked": int(meta["additions_checked"]),
            "rup_steps": int(meta["rup_steps"]),
            "rat_steps": int(meta["rat_steps"]),
            "deletions_applied": int(meta["deletions_applied"]),
            "drat_verifier": "native_ext.cpp/drat_verify_v1",
        }
        display_excerpt = {
            "is_excerpt_only": True,
            "authoritative_artifact_relpath": proof_artifact["relpath"],
            "excerpt_lines": list(drat_proof_lines[:DISPLAY_EXCERPT_MAX_LINES]),
            "excerpt_truncated": len(drat_proof_lines) > DISPLAY_EXCERPT_MAX_LINES,
            "total_lines": len(drat_proof_lines),
        }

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
        "schema": "datagoblin.trmp_ldt_fallback.trajectory.v2",
        "split": split,
        "root_id": root_id,
        "instance_id": instance_id,
        "family": family,
        "stratum": stratum,
        "formula_sha256": fhash,
        "cnf_artifact": cnf_ref,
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
        # Explicit separation: verified terminal outcome vs controller action optimality!
        "outcome": {
            "status": status,
            "evidence": evidence,
            "epistemic_label": epistemic_label,
            "completed": int(receipt["completed"]),
            "eligible_for_proof_training": eligible,
            "backend": str(receipt["backend"]),
        },
        "action_supervision": {
            "policy_executed": policy_executed,
            "is_optimal_action_label": False,
            "action_label_status": "executed_trajectory_only_not_optimal_oracle",
            "note": (
                "Terminal SAT/UNSAT outcome is independently verified, but the executed "
                "action sequence is NOT certified optimal for compute minimization."
            ),
        },
    }
    if repair_trajectory is not None:
        record["repair_trajectory"] = repair_trajectory[:16]
    if proof_artifact is not None:
        record["proof_artifact"] = proof_artifact
    if display_excerpt is not None:
        record["display_excerpt"] = display_excerpt
    return record


# ---------------- Mandatory Post-Serialization Independent Replay ----------------

def replay_verify_exported_dataset(export_dir: Path, *, expected_manifest_sha256: Optional[str] = None) -> Dict[str, Any]:
    """Read back serialized JSONL + CAS artifacts from disk and independently replay EVERY certificate.

    Verifies:
      - Original CNF CAS file exists, compressed & uncompressed SHA-256 match, canonical hash matches.
      - For EVERY SAT candidate: complete witness CAS file exists, SHA-256 matches, and
        verify_cnf_sat(original_cnf, complete_witness, n) returns True.
      - For EVERY UNSAT candidate: complete DRAT CAS file exists, SHA-256 matches, complete=True,
        and independent C++17 drat_verify(n, original_cnf, complete_proof) returns 1 (VERIFIED).
      - No trusted UNSAT or UNKNOWN record exists in verifier_backed_training_candidates.jsonl.
      - Every record explicitly distinguishes verified outcome from optimal action label.
      - Display excerpts are kept strictly separate (`is_excerpt_only: true`).
    """
    # Check the envelope before reading any proof or trusting a record count.
    try:
        train_rows, routing_rows, _manifest_digest = validate_export_manifest(
            export_dir, expected_manifest_sha256=expected_manifest_sha256,
        )
    except (ValueError, OSError, KeyError, TypeError, AttributeError) as exc:
        raise RuntimeError(f"Export manifest validation FAILED: {exc}") from exc
    routing_path = export_dir / "routing_eval_records.jsonl"

    sat_replayed = 0
    drat_replayed = 0
    cnf_replayed = 0
    total_drat_lines_replayed = 0
    errors: List[str] = []

    for idx, rec in enumerate(train_rows):
        iid = rec.get("instance_id", f"row_{idx}")
        # 1. Verify action_supervision boundary
        asup = rec.get("action_supervision", {})
        if asup.get("is_optimal_action_label") is not False:
            errors.append(f"{iid}: action_supervision.is_optimal_action_label must be False")
        # 2. Verify epistemic eligibility
        out = rec.get("outcome", {})
        if not out.get("eligible_for_proof_training"):
            errors.append(f"{iid}: ineligible record inside training candidates")
        label = out.get("epistemic_label")
        if label not in ("independent_sat_certificate", "verified_unsat_drat_proof"):
            errors.append(f"{iid}: forbidden epistemic_label {label!r} in training candidates")
        # 3. Verify excerpt separation
        if "display_excerpt" in rec and not rec["display_excerpt"].get("is_excerpt_only"):
            errors.append(f"{iid}: display_excerpt missing is_excerpt_only=True")

        # 4. Reload original CNF from content-addressed store & verify hashes
        cnf_ref = rec["cnf_artifact"]
        cnf_file = export_dir / cnf_ref["relpath"]
        if not cnf_file.exists():
            errors.append(f"{iid}: missing CAS CNF {cnf_ref['relpath']}")
            continue
        if _sha256_file(cnf_file) != cnf_ref["compressed_sha256"]:
            errors.append(f"{iid}: CAS CNF compressed SHA-256 mismatch")
            continue
        dimacs_bytes = gzip.decompress(cnf_file.read_bytes())
        if _sha256_bytes(dimacs_bytes) != cnf_ref["dimacs_sha256"]:
            errors.append(f"{iid}: CAS CNF uncompressed DIMACS SHA-256 mismatch")
            continue
        n_parsed, clauses_parsed = dimacs_to_clauses(dimacs_bytes.decode("ascii"))
        fhash_recomputed = canonical_formula_hash(n_parsed, clauses_parsed)
        if fhash_recomputed != rec["formula_sha256"]:
            errors.append(f"{iid}: recomputed canonical formula hash mismatch")
            continue
        cnf_replayed += 1

        # 5. Replay complete certificate from content-addressed proof store
        pa = rec.get("proof_artifact")
        if not pa:
            errors.append(f"{iid}: missing proof_artifact")
            continue
        if label == "independent_sat_certificate":
            sat_file = export_dir / pa["relpath"]
            if not sat_file.exists():
                errors.append(f"{iid}: missing CAS SAT witness {pa['relpath']}")
                continue
            if _sha256_file(sat_file) != pa["artifact_sha256"]:
                errors.append(f"{iid}: CAS SAT witness file SHA-256 mismatch")
                continue
            wobj = json.loads(sat_file.read_text(encoding="utf-8"))
            bits = wobj["assignment"]
            if _sha256_text(json.dumps(bits, separators=(",", ":"))) != pa["assignment_sha256"]:
                errors.append(f"{iid}: SAT assignment SHA-256 mismatch")
                continue
            if wobj["formula_sha256"] != fhash_recomputed:
                errors.append(f"{iid}: SAT witness formula_sha256 mismatch")
                continue
            if not verify_cnf_sat(clauses_parsed, bits, n_parsed):
                errors.append(f"{iid}: POST-SERIALIZATION SAT REPLAY FAILED")
                continue
            sat_replayed += 1

        elif label == "verified_unsat_drat_proof":
            if not pa.get("complete"):
                errors.append(f"{iid}: DRAT proof artifact not marked complete=True")
                continue
            drat_file = export_dir / pa["relpath"]
            if not drat_file.exists():
                errors.append(f"{iid}: missing CAS DRAT proof {pa['relpath']}")
                continue
            if _sha256_file(drat_file) != pa["compressed_sha256"]:
                errors.append(f"{iid}: CAS DRAT compressed SHA-256 mismatch")
                continue
            proof_bytes = gzip.decompress(drat_file.read_bytes())
            if _sha256_bytes(proof_bytes) != pa["proof_sha256"]:
                errors.append(f"{iid}: CAS DRAT uncompressed SHA-256 mismatch")
                continue
            proof_lines = proof_bytes.decode("ascii").splitlines()
            if len(proof_lines) != int(pa["proof_lines_total"]):
                errors.append(f"{iid}: DRAT line count mismatch ({len(proof_lines)} != {pa['proof_lines_total']})")
                continue
            ok, _meta = verify_drat_proof(n_parsed, clauses_parsed, proof_lines)
            if not ok:
                errors.append(f"{iid}: POST-SERIALIZATION DRAT REPLAY FAILED")
                continue
            drat_replayed += 1
            total_drat_lines_replayed += len(proof_lines)

    # Also verify routing eval records exist and never leak into training candidates
    routing_count = 0
    routing_cnf_checked = 0
    if routing_path.exists():
        routing_count = len(routing_rows)
        train_hashes = {r["formula_sha256"] for r in train_rows}
        for r in routing_rows:
            if r["formula_sha256"] in train_hashes:
                errors.append(f"{r['instance_id']}: formula hash overlaps between training and routing_eval")
            cnf_file = export_dir / r["cnf_artifact"]["relpath"]
            if not cnf_file.exists():
                errors.append(f"{r['instance_id']}: missing CAS CNF for routing record")
            else:
                routing_cnf_checked += 1

    if errors:
        raise RuntimeError(f"Post-serialization replay verification FAILED ({len(errors)} errors): {errors[:5]}")

    return {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/post_serialization_replay_audit/v1",
        "passed": True,
        "training_records_total": len(train_rows),
        "cnf_artifacts_replayed": cnf_replayed,
        "sat_witnesses_replayed": sat_replayed,
        "drat_proofs_replayed": drat_replayed,
        "total_drat_lines_replayed": total_drat_lines_replayed,
        "routing_eval_records_checked": routing_count,
        "routing_cnf_artifacts_present": routing_cnf_checked,
        "errors": [],
    }


def export_dataset(
    out_dir: Path,
    *,
    train_roots: Sequence[int] = (0, 1, 2, 3),
    eval_roots: Sequence[int] = (0, 1),
    max_per_root: int = 25,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate hardened DataGoblin export with CAS artifacts & mandatory post-serialization replay."""
    out_dir.mkdir(parents=True, exist_ok=True)
    m_path = manifest_path or (HERE / "results" / "frozen_controller_manifest.json")
    tuned_baselines = None
    if m_path.exists():
        fm = json.loads(m_path.read_text(encoding="utf-8"))
        tuned_baselines = fm.get("tuned_baselines")

    policy_name = "tuned_static" if tuned_baselines is not None else "static_default_1024"

    # Training candidates strictly from dev split roots (NEVER confirm / confirm_v2!)
    dev_suite = build_root_suite("dev", list(train_roots), include_unseen=False)
    cal_suite = build_root_suite("calibration", list(eval_roots), include_unseen=False)

    training_candidates: List[Dict[str, Any]] = []
    routing_eval_records: List[Dict[str, Any]] = []
    seen_formula_hashes_by_split: Dict[str, set[str]] = defaultdict(set)
    per_root_counts: Dict[str, int] = Counter()

    # 1. Verifier-backed SAT certificates & COMPLETE DRAT UNSAT proofs (dev split only)
    with ProofProducingExactBackend("cadical195", verify_proofs=True, retain_proof_lines=True) as pb:
        for inst in dev_suite:
            if per_root_counts[inst.root_id] >= max_per_root:
                continue
            if inst.formula_sha256 in seen_formula_hashes_by_split["train"]:
                continue
            with LDTFallbackEpisode.from_instance(inst, pb) as ep:
                init_obs = ep.observe()
                if tuned_baselines is not None:
                    rec = run_tuned_static(ep, tuned_baselines)
                else:
                    rec = run_static_candidate_policy(ep, 1024, 0.55, 1)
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
                    out_dir=out_dir,
                    split="train",
                    root_id=inst.root_id,
                    instance_id=inst.instance_id,
                    family=inst.family,
                    stratum=inst.stratum,
                    seed=inst.seed,
                    policy_executed=policy_name,
                    initial_obs=init_obs,
                    receipt=rec,
                    clauses=inst.clauses,
                    assignment=ep.assignment,
                    drat_proof_lines=ep.drat_proof_lines,
                    repair_trajectory=repair_traj,
                )
            if dg_rec["outcome"]["eligible_for_proof_training"]:
                training_candidates.append(dg_rec)
                seen_formula_hashes_by_split["train"].add(inst.formula_sha256)
                per_root_counts[inst.root_id] += 1
            else:
                dg_rec["split"] = "dev_routing"
                routing_eval_records.append(dg_rec)

    # 2. Separate routing eval stream with Z3 trusted_solver_verdict (UNSAT without proof) & explicit UNKNOWN
    with Z3NativeExactBackend("qffd_reset") as zb:
        for inst in cal_suite[:24]:
            if inst.formula_sha256 in seen_formula_hashes_by_split["train"]:
                continue
            with LDTFallbackEpisode.from_instance(inst, zb) as ep:
                init_obs = ep.observe()
                rec = run_static_candidate_policy(ep, 512, 0.55, 1)
                dg_rec = build_datagoblin_record(
                    out_dir=out_dir,
                    split="calibration_routing",
                    root_id=inst.root_id,
                    instance_id=inst.instance_id,
                    family=inst.family,
                    stratum=inst.stratum,
                    seed=inst.seed,
                    policy_executed="static_512_z3_routing",
                    initial_obs=init_obs,
                    receipt=rec,
                    clauses=inst.clauses,
                    assignment=ep.assignment,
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
                        out_dir=out_dir,
                        split="calibration_routing",
                        root_id=sample_inst.root_id,
                        instance_id=f"{sample_inst.instance_id}_abstain",
                        family=sample_inst.family,
                        stratum=sample_inst.stratum,
                        seed=sample_inst.seed,
                        policy_executed="soft_budget_abstain",
                        initial_obs=init_obs,
                        receipt=rec_abs,
                        clauses=sample_inst.clauses,
                    )
                )
        hard_b = HardLimitedSubprocessBackend("pysat:cadical195", timeout_s=0.0005, max_rss_mb=512)
        unsat_cand = next((x for x in cal_suite if x.family == "random_3sat" and x.n >= 96), sample_inst)
        with LDTFallbackEpisode.from_instance(unsat_cand, hard_b) as ep_to:
            init_obs = ep_to.observe()
            rec_to = run_direct_exact(ep_to)
            routing_eval_records.append(
                build_datagoblin_record(
                    out_dir=out_dir,
                    split="calibration_routing",
                    root_id=unsat_cand.root_id,
                    instance_id=f"{unsat_cand.instance_id}_timeout",
                    family=unsat_cand.family,
                    stratum=unsat_cand.stratum,
                    seed=unsat_cand.seed,
                    policy_executed="hard_timeout_probe",
                    initial_obs=init_obs,
                    receipt=rec_to,
                    clauses=unsat_cand.clauses,
                )
            )

    train_path = out_dir / "verifier_backed_training_candidates.jsonl"
    routing_path = out_dir / "routing_eval_records.jsonl"

    train_text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in training_candidates)
    routing_text = "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in routing_eval_records)
    _scrub_check(train_text)
    _scrub_check(routing_text)

    train_path.write_text(train_text, encoding="utf-8")
    routing_path.write_text(routing_text, encoding="utf-8")

    # Write a provisional manifest before mandatory independent replay.
    replay_audit = {"passed": False, "status": "pending_independent_replay"}

    cas_files = list((out_dir / "cas").rglob("*")) if (out_dir / "cas").exists() else []
    cas_file_count = sum(1 for p in cas_files if p.is_file())
    cas_total_bytes = sum(p.stat().st_size for p in cas_files if p.is_file())

    train_labels = Counter(r["outcome"]["epistemic_label"] for r in training_candidates)
    routing_labels = Counter(r["outcome"]["epistemic_label"] for r in routing_eval_records)
    train_families = Counter(r["family"] for r in training_candidates)

    manifest = {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/verifier_backed_training_manifest/v2",
        "deployment_reference_policy": policy_name,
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
            "content_addressed_store": {
                "directory": "cas/",
                "file_count": cas_file_count,
                "total_bytes": cas_total_bytes,
                "stores_original_cnf": True,
                "stores_complete_sat_witnesses": True,
                "stores_complete_drat_proofs": True,
                "excerpts_strictly_separate": True,
            },
        },
        "post_serialization_replay": replay_audit,
        "supervision_semantics": {
            "verified_outcomes_distinguished_from_optimal_actions": True,
            "is_optimal_action_label": False,
            "action_label_status": "executed_trajectory_only_not_optimal_oracle",
        },
        "custody": {
            "training_split_source": "dev_only",
            "confirm_roots_excluded": True,
            "exposed_gym01_confirm_excluded": True,
            "confirm_v2_excluded": True,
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
    # A failed replay leaves the provisional manifest explicitly unqualified.
    manifest["post_serialization_replay"] = replay_verify_exported_dataset(out_dir)
    pending = manifest_out.with_suffix(".json.tmp")
    pending.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pending.replace(manifest_out)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "datagoblin_v2")
    ap.add_argument("--max-per-root", type=int, default=25)
    ap.add_argument("--replay-only", action="store_true", help="Only run independent post-serialization replay on --out-dir")
    ap.add_argument("--expected-manifest-sha256", help="Independently pinned manifest SHA-256 for admission replay")
    args = ap.parse_args()
    if args.replay_only:
        print(json.dumps(replay_verify_exported_dataset(args.out_dir, expected_manifest_sha256=args.expected_manifest_sha256), indent=2))
    else:
        m = export_dataset(args.out_dir, max_per_root=args.max_per_root)
        print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
