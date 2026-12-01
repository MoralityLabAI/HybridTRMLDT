"""Goose/GDK Callable Research-Gym Recipe & MCP Stdio Server (Protocol 2025-06-18).

TRMP-LDT-FALLBACK-GYM-02 qualification:
  - Preserves `tuned_static` as the default deployment reference policy.
  - Marks `selective_deliberation` (and legacy `voi_metareasoner`) explicitly as
    `experimental_only` unless all registered EvalMath confirmation gates pass.
  - Exposes `trmp_fallback_replay_verify` to independently replay every serialized
    CAS CNF, complete SAT witness, and complete DRAT UNSAT proof in a DataGoblin export.

Evidence boundary:
  Provides a tested GDK/Goose-callable MCP stdio recipe and CLI entrypoint.
  Does NOT claim to modify or replace a globally installed Goose desktop app binary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from controller import (
    run_direct_exact,
    run_portfolio_control,
    run_progress_control,
    run_static_candidate_policy,
    run_tuned_static,
)
from datagoblin_export import replay_verify_exported_dataset
from families import (
    FAMILIES,
    assert_seed_custody,
    build_root_suite,
    canonical_formula_hash,
    generate_circuit_equiv,
    generate_exact_cover,
    generate_graph_coloring,
    generate_planted_3sat,
    generate_random_3sat,
)
from ldt_env import LDTFallbackEpisode
from selective_controller import SelectiveDeliberationController
from solver_backends import HardLimitedSubprocessBackend, ProofProducingExactBackend

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "trmp-ldt-fallback-gym02", "version": "2.0.0"}
DEPLOYMENT_REFERENCE_POLICY = "tuned_static"


def _load_gym02_manifest(manifest_path: Optional[Path] = None) -> Optional[Dict[str, Any]]:
    candidates = [
        manifest_path,
        HERE / "results" / "gym02" / "frozen_selective_manifest.json",
        HERE / "results" / "frozen_controller_manifest.json",
    ]
    for p in candidates:
        if p is not None and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return None


def _generate_single(family: str, seed: int) -> tuple[int, list[tuple[int, ...]]]:
    assert_seed_custody(seed, f"gdk_{family}")
    if family == "random_3sat":
        return generate_random_3sat(seed, 64, 4.25)
    if family == "planted_3sat":
        return generate_planted_3sat(seed, 64, 4.25, plant=(seed % 2 == 0))
    if family == "circuit_equiv":
        return generate_circuit_equiv(seed, 8, 12, inject_fault=(seed % 2 == 1))
    if family == "exact_cover":
        return generate_exact_cover(seed, 14, 30, feasible=(seed % 2 == 0))
    if family == "graph_coloring":
        return generate_graph_coloring(seed, 18, 3, colorable=(seed % 2 == 0))
    raise ValueError(f"Unknown family: {family!r}")


def run_gdk_episode(
    *,
    family: str = "circuit_equiv",
    seed: int = 6_000_100,
    policy: str = DEPLOYMENT_REFERENCE_POLICY,
    timeout_s: float = 2.0,
    max_rss_mb: int = 1024,
    isolated: bool = False,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute one bounded LDT episode and return a scrubbed public receipt."""
    assert_seed_custody(seed, f"gdk_episode_{family}")
    n, clauses = _generate_single(family, seed)
    fhash = canonical_formula_hash(n, clauses)
    meta = {
        "family": family,
        "seed": seed,
        "formula_sha256": fhash,
        "source": "gdk_recipe",
    }

    manifest = _load_gym02_manifest(manifest_path)
    tuned_baselines = manifest.get("tuned_baselines") if manifest else None
    policy_status = "deployment_reference" if policy == DEPLOYMENT_REFERENCE_POLICY else "comparator"
    if policy == "selective_deliberation":
        promoted = bool(manifest.get("experimental_policy_promoted", False)) if manifest else False
        policy_status = "promoted" if promoted else "experimental_only"

    backend: Any = (
        HardLimitedSubprocessBackend("pysat:cadical195", timeout_s=timeout_s, max_rss_mb=max_rss_mb, verify_proofs=True)
        if isolated
        else ProofProducingExactBackend("cadical195", verify_proofs=True)
    )
    try:
        with LDTFallbackEpisode(n, clauses, seed + 50000, backend, instance_meta=meta) as ep:
            if policy == "direct_exact":
                rec = run_direct_exact(ep)
            elif policy == "progress_control":
                rec = run_progress_control(ep)
            elif policy == "portfolio_control":
                rec = run_portfolio_control(ep)
            elif policy == "tuned_static":
                if tuned_baselines is not None:
                    rec = run_tuned_static(ep, tuned_baselines)
                else:
                    rec = run_static_candidate_policy(ep, 1024, 0.55, 1)
            elif policy == "selective_deliberation":
                if manifest and "selective_controller" in manifest and tuned_baselines is not None:
                    ctrl = SelectiveDeliberationController.from_dict(manifest["selective_controller"])
                    rec, _info = ctrl.run_episode(ep, tuned_baselines)
                elif tuned_baselines is not None:
                    rec = run_tuned_static(ep, tuned_baselines)
                else:
                    rec = run_static_candidate_policy(ep, 1024, 0.55, 1)
            else:
                raise ValueError(f"Unknown policy: {policy!r}")
    finally:
        backend.close()

    rec.pop("clauses", None)
    return {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/gdk_episode_receipt/v2",
        "deployment_reference_policy": DEPLOYMENT_REFERENCE_POLICY,
        "policy": policy,
        "policy_status": policy_status,
        "used_frozen_manifest": bool(manifest is not None),
        "isolated_subprocess": bool(isolated),
        "receipt": rec,
    }


def run_gdk_smoke(root_index: int = 0, manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """One-command CPU smoke across all 5 constraint families using deployment reference tuned_static."""
    suite = build_root_suite("dev", [int(root_index)], include_unseen=False)
    picked = []
    counts: Dict[str, int] = {}
    for inst in suite:
        c = counts.get(inst.family, 0)
        if c < 2:
            picked.append(inst)
            counts[inst.family] = c + 1

    manifest = _load_gym02_manifest(manifest_path)
    tuned_baselines = manifest.get("tuned_baselines") if manifest else None

    rows: List[Dict[str, Any]] = []
    with ProofProducingExactBackend("cadical195", verify_proofs=True) as pb:
        for inst in picked:
            with LDTFallbackEpisode.from_instance(inst, pb) as ep:
                if tuned_baselines is not None:
                    rec = run_tuned_static(ep, tuned_baselines)
                else:
                    rec = run_static_candidate_policy(ep, 1024, 0.55, 1)
            rows.append(
                {
                    "instance_id": inst.instance_id,
                    "family": inst.family,
                    "formula_sha256": inst.formula_sha256,
                    "status": rec["status"],
                    "evidence": rec["evidence"],
                    "completed": rec["completed"],
                    "proof_export_eligible": rec["proof_export_eligible"],
                    "cpu_ms": round(rec["cpu_ns"] / 1e6, 4),
                    "used_flips": rec["used_flips"],
                }
            )

    completed = sum(int(r["completed"]) for r in rows)
    eligible = sum(1 for r in rows if r["proof_export_eligible"])
    return {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/gdk_smoke_receipt/v2",
        "deployment_reference_policy": DEPLOYMENT_REFERENCE_POLICY,
        "policy_executed": DEPLOYMENT_REFERENCE_POLICY,
        "root_index": int(root_index),
        "n_episodes": len(rows),
        "families_covered": sorted(counts.keys()),
        "completed": completed,
        "completion_rate": completed / max(1, len(rows)),
        "proof_export_eligible_count": eligible,
        "used_frozen_manifest": bool(manifest is not None),
        "episodes": rows,
    }


# ---------------- MCP Stdio JSON-RPC 2.0 Server ----------------

MCP_TOOLS: List[Dict[str, Any]] = [
    {
        "name": "trmp_fallback_smoke",
        "description": "Run deterministic CPU smoke across all 5 constraint families using deployment reference tuned_static with LDT membrane and independent SAT/DRAT verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "root_index": {"type": "integer", "minimum": 0, "maximum": 999, "default": 0}
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "trmp_fallback_episode",
        "description": "Run one bounded LDT certificate-aware fallback episode on a non-sealed seed. Defaults to deployment reference 'tuned_static'; 'selective_deliberation' is experimental only.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "family": {"type": "string", "enum": list(FAMILIES), "default": "circuit_equiv"},
                "seed": {"type": "integer", "minimum": 5200000, "default": 6000100},
                "policy": {
                    "type": "string",
                    "enum": ["tuned_static", "direct_exact", "progress_control", "portfolio_control", "selective_deliberation"],
                    "default": "tuned_static",
                },
                "timeout_s": {"type": "number", "minimum": 0.05, "maximum": 10.0, "default": 2.0},
                "isolated": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "trmp_fallback_replay_verify",
        "description": "Independently replay every serialized CAS CNF, complete SAT witness, and complete DRAT UNSAT proof in a DataGoblin export directory.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "export_dir": {"type": "string", "default": "results/datagoblin_v2"}
            },
            "additionalProperties": False,
        },
    },
]


def handle_mcp_request(req: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    method = req.get("method")
    req_id = req.get("id")
    params = req.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    if method == "tools/call":
        name = params.get("name")
        args = params.get("arguments") or {}
        try:
            if name == "trmp_fallback_smoke":
                out = run_gdk_smoke(root_index=int(args.get("root_index", 0)))
            elif name == "trmp_fallback_episode":
                out = run_gdk_episode(
                    family=str(args.get("family", "circuit_equiv")),
                    seed=int(args.get("seed", 6_000_100)),
                    policy=str(args.get("policy", DEPLOYMENT_REFERENCE_POLICY)),
                    timeout_s=float(args.get("timeout_s", 2.0)),
                    isolated=bool(args.get("isolated", False)),
                )
            elif name == "trmp_fallback_replay_verify":
                rel = Path(str(args.get("export_dir", "results/datagoblin_v2")))
                target = rel if rel.is_absolute() else (HERE / rel)
                # Restrict replay path inside benchmark directory
                resolved = target.resolve()
                if not str(resolved).startswith(str(HERE.resolve())):
                    raise ValueError("export_dir must stay within benchmark directory")
                out = replay_verify_exported_dataset(resolved)
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name!r}"},
                }
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"error": str(exc), "type": type(exc).__name__})}],
                    "isError": True,
                },
            }
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method!r}"},
    }


def serve_mcp_stdio() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_mcp_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
            sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_smoke = sub.add_parser("smoke")
    p_smoke.add_argument("--root-index", type=int, default=0)
    p_smoke.add_argument("--out", type=Path, default=None)

    p_ep = sub.add_parser("episode")
    p_ep.add_argument("--family", choices=list(FAMILIES), default="circuit_equiv")
    p_ep.add_argument("--seed", type=int, default=6_000_100)
    p_ep.add_argument(
        "--policy",
        choices=["tuned_static", "direct_exact", "progress_control", "portfolio_control", "selective_deliberation"],
        default=DEPLOYMENT_REFERENCE_POLICY,
    )
    p_ep.add_argument("--timeout-s", type=float, default=2.0)
    p_ep.add_argument("--isolated", action="store_true")
    p_ep.add_argument("--out", type=Path, default=None)

    p_rep = sub.add_parser("replay-verify")
    p_rep.add_argument("--export-dir", type=Path, default=HERE / "results" / "datagoblin_v2")
    p_rep.add_argument("--out", type=Path, default=None)

    sub.add_parser("serve-mcp")

    args = ap.parse_args()
    if args.cmd == "serve-mcp":
        serve_mcp_stdio()
        return

    if args.cmd == "smoke":
        res = run_gdk_smoke(root_index=args.root_index)
    elif args.cmd == "replay-verify":
        res = replay_verify_exported_dataset(args.export_dir)
    else:
        res = run_gdk_episode(
            family=args.family,
            seed=args.seed,
            policy=args.policy,
            timeout_s=args.timeout_s,
            isolated=args.isolated,
        )

    text = json.dumps(res, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
