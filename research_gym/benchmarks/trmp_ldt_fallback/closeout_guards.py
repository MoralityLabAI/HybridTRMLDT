"""Procedural split custody and content-addressed export checks; no solver dependencies."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
from pathlib import Path
import re

ROOT_STRIDE = 10_000
ROOT_LIMIT = 100
CONFIRM_BASE = 9_000_000
DIAGNOSTIC_BASE = 8_000_000
RETIRED_CONFIRM_V2 = frozenset({0})
_SCOPE = ContextVar("gym02_generation_scope", default=())
MANIFEST_NAME = "verifier_backed_training_manifest.json"
DATASETS = {
    "verifier_backed_training_candidates": "verifier_backed_training_candidates.jsonl",
    "routing_eval_records": "routing_eval_records.jsonl",
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    _require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             "invalid SHA-256 digest")
    return value


def seal_registration(registration):
    result = dict(registration)
    result.pop("registration_sha256", None)
    result["registration_sha256"] = sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
    return result


def assert_confirmation_seed(seed):
    seed = int(seed)
    if CONFIRM_BASE <= seed < CONFIRM_BASE + ROOT_LIMIT * ROOT_STRIDE:
        _require((seed - CONFIRM_BASE) // ROOT_STRIDE not in RETIRED_CONFIRM_V2,
                 "confirm_v2 root 0 retired after historical unit-test generation")
    if DIAGNOSTIC_BASE <= seed < CONFIRM_BASE + ROOT_LIMIT * ROOT_STRIDE:
        _require(any(lo <= seed < hi for lo, hi in _SCOPE.get()),
                 "confirmation/diagnostic seed requires authorized suite scope")


@contextmanager
def generation_scope(split, root_indices, registration=None):
    """Scope permission to the registered root IDs; not a security boundary against code modification."""
    roots = tuple(root_indices)
    _require(bool(roots) and all(type(i) is int and 0 <= i < ROOT_LIMIT for i in roots),
             "root indices must be integers in 0..99 (namespace stride)")
    _require(len(set(roots)) == len(roots), "duplicate root indices")
    ranges = ()
    if split == "confirm":
        raise ValueError("historical confirm namespace retired; use exposed_gym01_diagnostic")
    if split == "exposed_gym01_diagnostic":
        _require(all(i <= 15 for i in roots), "only exposed GYM-01 roots 0..15 are diagnostic")
        ranges = tuple((DIAGNOSTIC_BASE + i * ROOT_STRIDE, DIAGNOSTIC_BASE + (i+1) * ROOT_STRIDE) for i in roots)
    if split == "confirm_v2":
        _require(not RETIRED_CONFIRM_V2.intersection(roots), "confirm_v2 root 0 retired")
        _require(isinstance(registration, dict), "confirmation requires prospective registration")
        _require(registration.get("registration_sha256") == seal_registration(registration)["registration_sha256"],
                 "registration digest mismatch")
        _require(registration.get("confirm_seed_base") == CONFIRM_BASE and registration.get("confirm_split") == split,
                 "registration namespace mismatch")
        _require(registration.get("confirm_root_indices") == list(roots), "registration root mismatch")
        _require(registration.get("evalmath_preflight_summary", {}).get("decision") == "READY_FOR_CONFIRMATION",
                 "EvalMath preflight has not passed")
        _digest(registration.get("frozen_controller_manifest_sha256"))
        ranges = tuple((CONFIRM_BASE + i * ROOT_STRIDE, CONFIRM_BASE + (i+1) * ROOT_STRIDE) for i in roots)
    token = _SCOPE.set(ranges)
    try:
        yield
    finally:
        _SCOPE.reset(token)


def _regular_file(root, relative):
    root = Path(root).resolve(strict=True)
    path = root / relative
    _require(path.resolve(strict=True) == path and path.is_file(), f"non-regular or escaped file: {relative}")
    return path


def checked_cas_file(export_dir, ref, kind, formula_hash=None):
    """Validate the exact CAS name and path before accessing bytes."""
    if kind == "cnf":
        digest = _digest(formula_hash)
        _require(ref.get("formula_sha256") == digest, "CNF reference formula hash mismatch")
        expected = f"cas/cnf/{digest}.cnf.gz"
        hash_key, size_key = "compressed_sha256", "compressed_bytes"
    elif kind == "sat":
        digest = _digest(ref.get("assignment_sha256"))
        expected = f"cas/sat/{digest}.sat.json"
        hash_key, size_key = "artifact_sha256", "bytes"
    elif kind == "drat":
        digest = _digest(ref.get("proof_sha256"))
        expected = f"cas/drat/{digest}.drat.gz"
        hash_key, size_key = "compressed_sha256", "compressed_bytes"
    else:
        raise ValueError("invalid artifact kind")
    _require(ref.get("relpath") == expected, "noncanonical or escaped CAS reference")
    path = _regular_file(export_dir, expected)
    raw = path.read_bytes()
    _require(len(raw) == ref.get(size_key), "CAS byte count mismatch")
    _require(sha256(raw) == _digest(ref.get(hash_key)), "CAS SHA-256 mismatch")
    return path


def validate_export_manifest(export_dir, *, expected_manifest_sha256=None):
    """Check the manifest envelope before semantic certificate replay.

    The optional digest must come from independent custody (e.g. pinned commit
    or admission ledger). Self-reported digests alone do not authenticate provenance.
    """
    root = Path(export_dir).resolve(strict=True)
    raw = _regular_file(root, MANIFEST_NAME).read_bytes()
    manifest_digest = sha256(raw)
    if expected_manifest_sha256 is not None:
        _require(manifest_digest == _digest(expected_manifest_sha256), "pinned manifest SHA-256 mismatch")
    manifest = json.loads(raw)
    _require(manifest.get("schema") == "TRMP-LDT-FALLBACK-GYM-02/verifier_backed_training_manifest/v2",
             "unsupported export manifest schema")
    _require(manifest.get("deployment_reference_policy") == "tuned_static", "unexpected deployment reference")
    rows = {}
    for key, filename in DATASETS.items():
        meta = manifest["files"][key]
        _require(meta.get("filename") == filename, "unexpected dataset filename")
        data = _regular_file(root, filename).read_bytes()
        _require(len(data) == meta.get("bytes"), "dataset byte count mismatch")
        _require(sha256(data) == _digest(meta.get("sha256")), "dataset SHA-256 mismatch")
        records = [json.loads(line) for line in data.splitlines() if line.strip()]
        _require(type(meta.get("records")) is int and meta["records"] > 0 and len(records) == meta["records"],
                 "empty dataset or record count mismatch")
        _require(all(isinstance(row, dict) for row in records), "invalid dataset record")
        rows[key] = records
    train = rows["verifier_backed_training_candidates"]
    routing = rows["routing_eval_records"]
    training_hashes = set()
    routing_hashes = set()
    roots = Counter()
    for rec, is_train in [(x, True) for x in train] + [(x, False) for x in routing]:
        label = rec["outcome"]["epistemic_label"]
        root_id = rec["root_id"]
        fhash = _digest(rec["formula_sha256"])
        _require(rec.get("schema") == "datagoblin.trmp_ldt_fallback.trajectory.v2", "unexpected trajectory schema")
        _require(rec["action_supervision"].get("is_optimal_action_label") is False, "invalid action supervision")
        if is_train:
            _require(rec.get("split") == "train" and re.fullmatch(r"dev_root_\d{3}", root_id), "nondevelopment training root")
            _require(fhash not in training_hashes, "duplicate training formula")
            training_hashes.add(fhash)
            roots[root_id] += 1
            _require(rec["outcome"].get("eligible_for_proof_training") is True and label in
                     ("independent_sat_certificate", "verified_unsat_drat_proof"), "unverified training outcome")
        else:
            _require((rec.get("split") == "calibration_routing" and re.fullmatch(r"calibration_root_\d{3}", root_id)) or
                     (rec.get("split") == "dev_routing" and re.fullmatch(r"dev_root_\d{3}", root_id)), "invalid routing split")
            routing_hashes.add(fhash)
        checked_cas_file(root, rec["cnf_artifact"], "cnf", fhash)
        if label in ("independent_sat_certificate", "verified_unsat_drat_proof"):
            sat = label == "independent_sat_certificate"
            _require(rec["outcome"].get("status") == ("SAT" if sat else "UNSAT"), "certificate/status mismatch")
            checked_cas_file(root, rec["proof_artifact"], "sat" if sat else "drat")
        else:
            _require(not is_train and rec["outcome"].get("eligible_for_proof_training") is False,
                     "unverified outcome marked training eligible")
    _require(training_hashes.isdisjoint(routing_hashes), "cross-split formula overlap")
    cap = manifest["custody"]["max_per_root"]
    _require(type(cap) is int and cap > 0 and max(roots.values()) <= cap, "training root cap exceeded")
    _require(dict(Counter(x["outcome"]["epistemic_label"] for x in train)) == manifest["training_candidate_breakdown"]["by_epistemic_label"], "training evidence counts mismatch")
    _require(dict(Counter(x["family"] for x in train)) == manifest["training_candidate_breakdown"]["by_family"], "training family counts mismatch")
    _require(dict(Counter(x["outcome"]["epistemic_label"] for x in routing)) == manifest["routing_eval_breakdown"]["by_epistemic_label"], "routing evidence counts mismatch")
    store = manifest["files"]["content_addressed_store"]
    _require(store.get("directory") == "cas/", "unexpected CAS directory")
    cas = root / "cas"
    _require(cas.resolve(strict=True) == cas and cas.is_dir(), "escaped CAS directory")
    files = []
    for path in cas.rglob("*"):
        _require(not path.is_symlink(), "symlink in CAS")
        if path.is_file():
            files.append(path)
    _require(len(files) == store.get("file_count") and sum(p.stat().st_size for p in files) == store.get("total_bytes"), "CAS inventory mismatch")
    return train, routing, manifest_digest
