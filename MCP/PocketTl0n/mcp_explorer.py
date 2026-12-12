"""PocketTl0n MCP Explorer: Live Layer, Module, Training Dataset & Text-Parser Introspection.

Provides structured, read-only introspection APIs powering the interactive PocketTl0n
Explorer UI inside `dashboard.py`:
  1. `inspect_architecture_layers`: Live 6-layer telemetry (corpus storage, FTS5/symbols,
     Repo RAG catalog, 6-level hierarchy + typed graph, controllers/selectors, 14-tool MCP surface).
  2. `inspect_modules` & `read_module_preview`: Pure-AST inspection of `MCP/PocketTl0n/*.py`
     and Rust `MCP/goose_gdk_app/src/*.rs` grouped by architectural layer with cross-module
     import dependencies and dataset-to-module training links.
  3. `inspect_training_datasets`: Audits committed controller/selector training trajectory
     datasets (`posttrain`, `ptl03r`, `ptl04a`, `ptl04b`, `ptl05_dual_loop`, `ptl06`),
     local trained checkpoints, and live RAG corpus/sieve sources.
  4. `parse_text_through_mcp`: Executes the real PocketTl0n ingestion & parsing pipeline
     (secret/PII gate, injection scan, artifact/domain classification, chunking, exact
     Bonsai tokenization, symbol + exact-ID extraction, claim/edge extraction, untrusted
     MCP envelope) on arbitrary pasted text or any live corpus chunk.
  5. `sample_corpus_chunks`: Curated/filtered chunk sampler across Git repos, Lean proofs,
     HF sieve lanes, conversations, and negative results.

100% pure Python stdlib (zero third-party imports required).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from .controller import CONTEXT_LADDER, UNTRUSTED_EVIDENCE_PREAMBLE
    from .corpus import (
        chunk_document,
        classify_artifact,
        extract_claims_and_edges,
        has_secret_or_private_content,
        redact_personal_emails,
    )
    from .exact_id_index import extract_exact_identifiers
    from .repo_rag import extract_chunk_symbols, infer_domain
    from .server import DEFAULT_POLICY, PUBLIC_POLICIES, TOOLS, PocketTl0nService
    from .store import detect_injection_flags, digest, wire, wrap_untrusted_evidence
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.controller import CONTEXT_LADDER, UNTRUSTED_EVIDENCE_PREAMBLE  # type: ignore[no-redef]
    from MCP.PocketTl0n.corpus import (  # type: ignore[no-redef]
        chunk_document,
        classify_artifact,
        extract_claims_and_edges,
        has_secret_or_private_content,
        redact_personal_emails,
    )
    from MCP.PocketTl0n.exact_id_index import extract_exact_identifiers  # type: ignore[no-redef]
    from MCP.PocketTl0n.repo_rag import extract_chunk_symbols, infer_domain  # type: ignore[no-redef]
    from MCP.PocketTl0n.server import DEFAULT_POLICY, PUBLIC_POLICIES, TOOLS, PocketTl0nService  # type: ignore[no-redef]
    from MCP.PocketTl0n.store import detect_injection_flags, digest, wire, wrap_untrusted_evidence  # type: ignore[no-redef]


MODULE_LAYER_MAP: dict[str, tuple[str, str]] = {
    # (layer_id, human_label)
    "store": ("L0_storage", "L0 Storage & Tokenization"),
    "tokenizer": ("L0_storage", "L0 Storage & Tokenization"),
    "pockettl0n": ("L0_storage", "L0 Storage & Tokenization"),
    "corpus": ("L1_ingestion", "L1 Corpus & Sieve Ingestion"),
    "unified_corpus": ("L1_ingestion", "L1 Corpus & Sieve Ingestion"),
    "ingest_hf_sieve": ("L1_ingestion", "L1 Corpus & Sieve Ingestion"),
    "evidence_units": ("L1_ingestion", "L1 Corpus & Sieve Ingestion"),
    "repo_rag": ("L2_repo_rag", "L2 Repo RAG & Hierarchy"),
    "hierarchical_discovery": ("L2_repo_rag", "L2 Repo RAG & Hierarchy"),
    "exact_id_index": ("L2_repo_rag", "L2 Repo RAG & Hierarchy"),
    "identifier_retrieval": ("L2_repo_rag", "L2 Repo RAG & Hierarchy"),
    "retrieval": ("L3_retrieval", "L3 Retrieval & Graph"),
    "deterministic_planners": ("L3_retrieval", "L3 Retrieval & Graph"),
    "controller": ("L4_controllers", "L4 Controllers & Policies"),
    "policies": ("L4_controllers", "L4 Controllers & Policies"),
    "relational_packing": ("L4_controllers", "L4 Controllers & Policies"),
    "dual_loop": ("L4_controllers", "L4 Controllers & Policies"),
    "dual_loop_sessions": ("L4_controllers", "L4 Controllers & Policies"),
    "ptl04a_compression": ("L5_learned", "L5 Learned Selectors & Training"),
    "recurrent_selector": ("L5_learned", "L5 Learned Selectors & Training"),
    "ptl05_iterative": ("L5_learned", "L5 Learned Selectors & Training"),
    "query_planner": ("L5_learned", "L5 Learned Selectors & Training"),
    "posttrain": ("L5_learned", "L5 Learned Selectors & Training"),
    "datagoblin_export": ("L5_learned", "L5 Learned Selectors & Training"),
    "bpd_mechinterp": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "bpd_action_control": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "dual_loop_mechinterp": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "audit_scorer": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "regrade_audit": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "gym": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "gym_v2": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "fresh_roots_gym": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "synthesis_gym": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "synthesis_gym_ptl06": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "pareto_eval": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "scaling_and_memory": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "persistent_memory_eval": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "ptl06_audit": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "gpu_harness_v2": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "qualify_bonsai": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "qualify_application_bonsai": ("L6_mechinterp_eval", "L6 BPD MechInterp & Eval Gyms"),
    "server": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "dashboard": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "workspace": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "mcp_explorer": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "acp": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "mcp": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "main": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
    "lib": ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
}

TRAINING_DATASET_CATALOG: list[dict[str, Any]] = [
    {
        "id": "posttrain_offline_v1",
        "title": "PTL-02/03 Offline Context-Routing Trajectories",
        "phase": "PTL-02/03",
        "manifest_rel": "posttrain/datagoblin_handoff_manifest.json",
        "bpd_manifest_rel": "posttrain/bpd_controller_manifest.json",
        "local_jsonl_candidates": ["posttrain/controller_train_dev.jsonl", "posttrain/controller_val.jsonl"],
        "trains_modules": ["posttrain", "controller", "policies"],
        "objective": "Supervised imitation & negative-example filtering (redundant retrieval, stale findings, fabricated cites).",
    },
    {
        "id": "ptl03r_counterfactual_dev",
        "title": "PTL-03R Counterfactual Action-Utility Trajectories (95 Dev Tasks)",
        "phase": "PTL-03R",
        "jsonl_rel": "ptl03r/counterfactual_dev_trajectories.jsonl",
        "manifest_rel": "ptl03r/counterfactual_routing_manifest.json",
        "summary_rel": "ptl03r/ptl03r_summary.json",
        "trains_modules": ["policies", "ptl04a_compression", "recurrent_selector", "datagoblin_export"],
        "objective": "Counterfactual action-ranking targets & regret across 9 retrieval actions (stop, search, reformulate, dependency, revision, counterevidence, evict, expand, abstain).",
    },
    {
        "id": "ptl04a_unit_compression",
        "title": "PTL-04A Fine-Grained Unit Selection Dev Trajectories",
        "phase": "PTL-04A",
        "jsonl_rel": "ptl04a/datagoblin_ptl04a_dev_trajectories.jsonl",
        "manifest_rel": "ptl04a/datagoblin_ptl04a_handoff_v1.json",
        "summary_rel": "ptl04a/ptl04a_summary.json",
        "trains_modules": ["ptl04a_compression", "evidence_units", "dual_loop"],
        "objective": "Trains GRUUnitPolicySelector, MLP, and linear rankers to compress evidence into 512–2K token packets while preserving visible-span provenance.",
    },
    {
        "id": "ptl04b_recurrent_skill",
        "title": "PTL-04B Recurrent Compression & BPD MechInterp Skill Trajectories",
        "phase": "PTL-04B",
        "jsonl_rel": "ptl04b/datagoblin_dev_skill_trajectories.jsonl",
        "manifest_rel": "ptl04b/datagoblin_handoff_v1.json",
        "summary_rel": "ptl04b/ptl04b_summary.json",
        "trains_modules": ["recurrent_selector", "bpd_mechinterp", "scaling_and_memory", "identifier_retrieval"],
        "objective": "Trains shared-weight TRM/GRU/MLP recurrent selectors (1..16 steps) + BPD activation-patching diagnostic probes and Jacobian spectra.",
    },
    {
        "id": "ptl05_dual_loop_discovery",
        "title": "PTL-05 Dual-Loop Outer Discovery + Inner Selection Trajectories",
        "phase": "PTL-05",
        "jsonl_rel": "ptl05_dual_loop/datagoblin_discovery_dev_trajectories.jsonl",
        "manifest_rel": "ptl05_dual_loop/datagoblin_dual_loop_handoff_v1.json",
        "summary_rel": "ptl05_dual_loop/ptl05_dual_loop_summary.json",
        "trains_modules": ["dual_loop", "ptl05_iterative", "dual_loop_mechinterp", "dual_loop_sessions"],
        "objective": "Decouples outer corpus discovery (query reformulation / graph hops / stop) from inner unit packing, with cross-loop state-swap interventions.",
    },
    {
        "id": "ptl06_action_utility_planner",
        "title": "PTL-06 Action-Utility Query Planner & Causal Readout Trajectories",
        "phase": "PTL-06",
        "jsonl_rel": "ptl06/datagoblin_ptl06_action_utility_dev_trajectories.jsonl",
        "manifest_rel": "ptl06/datagoblin_ptl06_handoff_v1.json",
        "summary_rel": "ptl06/ptl06_summary.json",
        "trains_modules": ["query_planner", "bpd_action_control", "hierarchical_discovery", "deterministic_planners"],
        "objective": "Trains 5 loss variants (ordinary CE, class-balanced CE, focal, pairwise ranking, expected gain regression) and tests frozen-representation causal action heads.",
    },
]


def _safe_json_load(path: Path | None) -> Any:
    if path is None or not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _count_jsonl_and_sample(path: Path) -> dict[str, Any]:
    count = 0
    sample_keys: list[str] = []
    sample_preview: dict[str, Any] | None = None
    action_counts: Counter[str] = Counter()
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            count += 1
            if count <= 300:
                try:
                    row = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    if not sample_keys:
                        sample_keys = sorted(row.keys())
                        sample_preview = _compact_preview(row)
                    for k in ("optimal_action", "best_action", "action", "chosen_action", "target_action"):
                        if isinstance(row.get(k), str) and row[k]:
                            action_counts[row[k]] += 1
                            break
    return {
        "rows": count,
        "bytes": path.stat().st_size,
        "keys": sample_keys,
        "action_distribution": dict(action_counts.most_common(12)),
        "sample_row": sample_preview,
    }


def _compact_preview(obj: Any, *, depth: int = 0) -> Any:
    if depth >= 3:
        return "…"
    if isinstance(obj, str):
        return obj[:160] + ("…" if len(obj) > 160 else "")
    if isinstance(obj, list):
        out = [_compact_preview(x, depth=depth + 1) for x in obj[:4]]
        if len(obj) > 4:
            out.append(f"… (+{len(obj) - 4} items)")
        return out
    if isinstance(obj, dict):
        items = list(obj.items())[:10]
        res = {str(k): _compact_preview(v, depth=depth + 1) for k, v in items}
        if len(obj) > 10:
            res["_more_keys"] = len(obj) - 10
        return res
    return obj


def inspect_architecture_layers(
    service: PocketTl0nService,
    *,
    hierarchy_db: str | Path | None = None,
) -> dict[str, Any]:
    """Return live telemetry across all 6 PocketTl0n architectural layers + 14 MCP tools."""
    t0 = time.perf_counter()
    st = service.call_tool("corpus_status", {})
    idx = service.index

    # Claim types & edge types breakdown from primary immutable DB
    claim_types = {
        str(r[0]): int(r[1])
        for r in idx.db.execute("SELECT claim_type, COUNT(*) FROM claims GROUP BY claim_type ORDER BY COUNT(*) DESC").fetchall()
    }
    claim_statuses = {
        str(r[0]): int(r[1])
        for r in idx.db.execute("SELECT status, COUNT(*) FROM claims GROUP BY status ORDER BY COUNT(*) DESC").fetchall()
    }
    edge_types = {
        str(r[0]): int(r[1])
        for r in idx.db.execute("SELECT edge_type, COUNT(*) FROM edges GROUP BY edge_type ORDER BY COUNT(*) DESC").fetchall()
    }
    artifact_types = {
        str(r[0]): int(r[1])
        for r in idx.db.execute("SELECT artifact_type, COUNT(*) FROM chunks GROUP BY artifact_type ORDER BY COUNT(*) DESC").fetchall()
    }

    # Optional corpus_snapshots lineage (present on unified deduplicated corpora)
    snapshots_lineage: list[dict[str, Any]] = []
    tbls = {r[0] for r in idx.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "corpus_snapshots" in tbls:
        for r in idx.db.execute("SELECT * FROM corpus_snapshots ORDER BY created_at ASC").fetchall():
            snapshots_lineage.append(dict(r))

    # Optional Repo RAG symbol breakdown
    symbol_kinds: dict[str, int] = {}
    repo_rag_stat = st.get("repo_rag_status") or {}
    if service.repo_rag is not None:
        symbol_kinds = {
            str(r[0]): int(r[1])
            for r in service.repo_rag.db.execute(
                "SELECT symbol_kind, COUNT(*) FROM repo_symbols GROUP BY symbol_kind ORDER BY COUNT(*) DESC"
            ).fetchall()
        }

    # Optional 6-level hierarchy sidecar stats
    hier_stats: dict[str, Any] | None = None
    hpath = Path(hierarchy_db) if hierarchy_db else idx.path.with_suffix(".hierarchy.db")
    if hpath.is_file():
        hcon = sqlite3.connect(hpath.as_uri() + "?mode=ro&immutable=1", uri=True)
        hcon.row_factory = sqlite3.Row
        try:
            pm = hcon.execute("SELECT * FROM program_manifest LIMIT 1").fetchone()
            if pm:
                hier_stats = dict(pm)
                hier_stats["sidecar_bytes"] = hpath.stat().st_size
                hier_stats["sidecar_name"] = hpath.name
        finally:
            hcon.close()

    dedup_ratio = round(
        st["total_bonsai_tokens"] / max(1, st["unique_bonsai_tokens"]), 4
    )
    layers = [
        {
            "id": "L0_corpus_storage",
            "index": 0,
            "name": "Layer 0 — Immutable Corpus & Exact Bonsai Token Store",
            "role": "SHA-256 content-addressed blobs, chunk provenance (repo/commit/revision/ordinal), secret/PII scrubbing, and exact 248K-vocab Bonsai 2.5 token accounting.",
            "modules": ["store.py", "tokenizer.py", "corpus.py", "unified_corpus.py", "ingest_hf_sieve.py"],
            "metrics": {
                "db_name": idx.path.name,
                "db_mb": round(st["db_bytes"] / (1024 * 1024), 2),
                "unique_bonsai_tokens": st["unique_bonsai_tokens"],
                "total_bonsai_tokens": st["total_bonsai_tokens"],
                "dedup_ratio": dedup_ratio,
                "chunks": st["chunks"],
                "unique_blobs": st["unique_blobs"],
                "exact_bonsai_tokenizer": st["exact_bonsai_tokenizer"],
                "injection_flagged_blobs": st["injection_flagged_blobs"],
            },
            "breakdowns": {
                "artifact_types": artifact_types,
                "source_snapshots": snapshots_lineage,
            },
        },
        {
            "id": "L1_lexical_and_symbols",
            "index": 1,
            "name": "Layer 1 — FTS5 BM25, Symbol Table & Exact-ID Sidecar",
            "role": "Sub-100ms SQLite FTS5 lexical search paired with O(log N) exact lookup over Lean theorems, Python/Rust symbols, experiment IDs, commit hashes, and optional CPU dense embeddings.",
            "modules": ["store.py", "retrieval.py", "repo_rag.py", "exact_id_index.py", "identifier_retrieval.py"],
            "metrics": {
                "fts5_indexed_chunks": st["chunks"],
                "symbols_count": int(repo_rag_stat.get("symbols_count", 0)),
                "exact_id_attached": bool(st.get("exact_id_attached")),
                "dense_attached": bool(st.get("dense_attached")),
                "dense_model": st.get("dense_model", "none (lexical/symbol active)"),
            },
            "breakdowns": {
                "symbol_kinds": symbol_kinds,
            },
        },
        {
            "id": "L2_repo_rag_catalog",
            "index": 2,
            "name": "Layer 2 — Repo RAG Annotation Catalog & Writable Overlay",
            "role": "Structured repository cards (source_kind, domain, README/Cargo/pyproject summary, aliases, entry files, directions) + cross-repo & sieve-to-repo link graph + persistent `annotate_repo` overlay.",
            "modules": ["repo_rag.py"],
            "metrics": {
                "repo_rag_attached": bool(st.get("repo_rag_attached")),
                "repos_count": int(repo_rag_stat.get("repos_count", st["repos_count"])),
                "git_repos_count": int(repo_rag_stat.get("git_repos_count", 0)),
                "directions_count": int(repo_rag_stat.get("directions_count", 0)),
                "links_count": int(repo_rag_stat.get("links_count", 0)),
                "curated_annotations": int(repo_rag_stat.get("curated_annotations_count", 0)),
            },
            "breakdowns": {
                "source_kinds": repo_rag_stat.get("source_kinds") or {},
                "domains": repo_rag_stat.get("domains") or {},
            },
        },
        {
            "id": "L3_hierarchy_and_graph",
            "index": 3,
            "name": "Layer 3 — 6-Level Research Hierarchy & Typed Knowledge Graph",
            "role": "Navigates Program -> Repo -> Direction -> Experiment -> Artifact -> Chunk alongside 6 epistemic claim classes and 9 explicit directed research-graph relations.",
            "modules": ["hierarchical_discovery.py", "corpus.py", "retrieval.py", "store.py"],
            "metrics": {
                "claims_count": st["claims_count"],
                "edges_count": st["edges_count"],
                "hierarchy_attached": hier_stats is not None,
                "hierarchy_experiments": int(hier_stats["experiments_count"]) if hier_stats else 0,
                "hierarchy_artifacts": int(hier_stats["artifacts_count"]) if hier_stats else 0,
            },
            "breakdowns": {
                "claim_types": claim_types,
                "claim_statuses": claim_statuses,
                "edge_types": edge_types,
                "hierarchy_levels": [
                    {"level": 1, "name": "Research Program", "count": 1},
                    {"level": 2, "name": "Repositories & Roots", "count": int(hier_stats["repos_count"]) if hier_stats else st["repos_count"]},
                    {"level": 3, "name": "Directions / Modules", "count": int(hier_stats["directions_count"]) if hier_stats else int(repo_rag_stat.get("directions_count", 0))},
                    {"level": 4, "name": "Experiments", "count": int(hier_stats["experiments_count"]) if hier_stats else 0},
                    {"level": 5, "name": "Artifacts (Files)", "count": int(hier_stats["artifacts_count"]) if hier_stats else 0},
                    {"level": 6, "name": "Evidence Chunks", "count": st["chunks"]},
                ],
            },
        },
        {
            "id": "L4_controllers_and_selectors",
            "index": 4,
            "name": "Layer 4 — Context Packing Controllers, Planners & Learned Selectors",
            "role": "Assembles exact-token working packets (1K..100K) with 3-tier retention (mandatory/protected/replaceable), repo-routed symbol jumping, dual-loop discovery, and DataGoblin/BPD trainable neural selectors.",
            "modules": [
                "policies.py", "controller.py", "dual_loop.py", "deterministic_planners.py",
                "ptl04a_compression.py", "recurrent_selector.py", "query_planner.py",
            ],
            "metrics": {
                "default_policy": DEFAULT_POLICY,
                "public_policies_count": len(PUBLIC_POLICIES),
                "context_ladder": list(CONTEXT_LADDER),
                "sessions_attached": bool(st.get("sessions_attached")),
            },
            "breakdowns": {
                "public_policies": list(PUBLIC_POLICIES),
                "context_modes": {
                    "compact": "1K–4K",
                    "standard": "8K–16K",
                    "deep_research": "32K–64K",
                    "full_synthesis": "up to 100K",
                },
            },
        },
        {
            "id": "L5_mcp_surface",
            "index": 5,
            "name": "Layer 5 — 14-Tool MCP 2025-06-18 Stdio Server, Goose GDK & Workspace",
            "role": "Exposes immutable snapshot-pinned retrieval, repo annotation/lookup, citation verification, and untrusted-evidence isolation to local Bonsai 2.5 27B, Goose GDK (Rust), and MCP clients.",
            "modules": ["server.py", "dashboard.py", "workspace.py", "mcp_explorer.py", "acp.rs", "mcp.rs"],
            "metrics": {
                "mcp_tools_count": len(TOOLS),
                "readonly_tools": sum(1 for t in TOOLS if t.get("annotations", {}).get("readOnlyHint")),
                "stateful_tools": sum(1 for t in TOOLS if not t.get("annotations", {}).get("readOnlyHint")),
                "protocol_version": "2025-06-18",
            },
            "breakdowns": {
                "tools": [
                    {
                        "name": t["name"],
                        "description": t["description"],
                        "read_only": bool(t.get("annotations", {}).get("readOnlyHint", True)),
                        "required": list(t.get("inputSchema", {}).get("required") or []),
                        "properties": sorted((t.get("inputSchema", {}).get("properties") or {}).keys()),
                    }
                    for t in TOOLS
                ],
            },
        },
    ]

    return {
        "snapshot": st["snapshot"],
        "layers": layers,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _module_to_datasets_map() -> dict[str, list[str]]:
    m: dict[str, list[str]] = {}
    for ds in TRAINING_DATASET_CATALOG:
        for mod in ds["trains_modules"]:
            m.setdefault(mod, []).append(ds["id"])
    return m


def inspect_modules(
    package_dir: str | Path,
    *,
    rust_dir: str | Path | None = None,
) -> dict[str, Any]:
    """AST-parse PocketTl0n Python modules (and optional Rust GDK modules) grouped by layer."""
    t0 = time.perf_counter()
    pkg = Path(package_dir).resolve()
    mod_ds = _module_to_datasets_map()

    py_files = sorted(pkg.glob("*.py"))
    known_stems = {p.stem for p in py_files if p.stem != "__init__"}
    modules: list[dict[str, Any]] = []
    dep_edges: list[dict[str, str]] = []
    test_modules: list[dict[str, Any]] = []

    for pf in py_files:
        if pf.stem == "__init__":
            continue
        src = pf.read_text(encoding="utf-8", errors="replace")
        lines = src.splitlines()
        is_test = pf.stem.startswith("test_")
        layer_id, layer_label = (
            ("L8_tests", "Tests & Verification")
            if is_test
            else MODULE_LAYER_MAP.get(pf.stem, ("L6_mechinterp_eval", "L6 Campaigns & Runners"))
        )
        summary = ""
        classes: list[str] = []
        functions: list[str] = []
        internal_imports: list[str] = []
        seen_imp: set[str] = set()
        try:
            tree = ast.parse(src, filename=pf.name)
            doc = ast.get_docstring(tree) or ""
            summary = " ".join(ln.strip() for ln in doc.splitlines()[:3] if ln.strip())[:240]
            for node in tree.body:
                if isinstance(node, ast.ClassDef):
                    classes.append(node.name)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if not node.name.startswith("_"):
                        functions.append(node.name)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    mod_tail = node.module.split(".")[-1]
                    if mod_tail in known_stems and mod_tail != pf.stem and mod_tail not in seen_imp:
                        seen_imp.add(mod_tail)
                        internal_imports.append(mod_tail)
        except SyntaxError:
            summary = "(syntax parse skipped)"

        entry = {
            "name": pf.stem,
            "filename": pf.name,
            "language": "python",
            "layer_id": layer_id,
            "layer_label": layer_label,
            "lines": len(lines),
            "bytes": pf.stat().st_size,
            "summary": summary,
            "classes": classes[:16],
            "classes_count": len(classes),
            "functions": functions[:20],
            "functions_count": len(functions),
            "internal_imports": sorted(internal_imports),
            "trained_by_datasets": mod_ds.get(pf.stem, []),
        }
        if is_test:
            test_modules.append(entry)
        else:
            modules.append(entry)
            for imp in internal_imports:
                dep_edges.append({"src": pf.stem, "dst": imp})

    # Optional Rust Goose GDK modules
    if rust_dir:
        rdir = Path(rust_dir).resolve()
        if rdir.is_dir():
            for rf in sorted(rdir.glob("*.rs")):
                src = rf.read_text(encoding="utf-8", errors="replace")
                lines = src.splitlines()
                structs = re.findall(r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Z][A-Za-z0-9_]+)", src, re.M)
                fns = re.findall(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([a-zA-Z][A-Za-z0-9_]+)", src, re.M)
                doc_lines = [ln.lstrip("/! ").strip() for ln in lines[:6] if ln.strip().startswith("//")]
                modules.append({
                    "name": f"gdk::{rf.stem}",
                    "filename": f"goose_gdk_app/src/{rf.name}",
                    "language": "rust",
                    "layer_id": "L7_mcp_ui",
                    "layer_label": "L7 MCP Server, GDK & UI",
                    "lines": len(lines),
                    "bytes": rf.stat().st_size,
                    "summary": " ".join(doc_lines)[:240] or f"Goose GDK Rust module ({rf.name})",
                    "classes": structs[:16],
                    "classes_count": len(structs),
                    "functions": fns[:20],
                    "functions_count": len(fns),
                    "internal_imports": [],
                    "trained_by_datasets": [],
                })

    by_layer: dict[str, list[dict[str, Any]]] = {}
    for mod in modules:
        by_layer.setdefault(mod["layer_id"], []).append(mod)

    return {
        "modules_count": len(modules),
        "test_modules_count": len(test_modules),
        "total_lines": sum(m["lines"] for m in modules),
        "modules": modules,
        "test_modules": test_modules,
        "dependency_edges": dep_edges,
        "layer_counts": {k: len(v) for k, v in sorted(by_layer.items())},
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def read_module_preview(
    package_dir: str | Path,
    module_name: str,
    *,
    rust_dir: str | Path | None = None,
    max_lines: int = 160,
) -> dict[str, Any]:
    """Read a strictly sandboxed preview of one PocketTl0n or Goose GDK module."""
    pkg = Path(package_dir).resolve()
    target: Path | None = None
    if module_name.startswith("gdk::") and rust_dir:
        stem = re.sub(r"[^A-Za-z0-9_-]", "", module_name.split("::", 1)[1])
        cand = (Path(rust_dir).resolve() / f"{stem}.rs").resolve()
        if cand.parent == Path(rust_dir).resolve() and cand.is_file():
            target = cand
    else:
        stem = re.sub(r"[^A-Za-z0-9_-]", "", module_name)
        cand = (pkg / f"{stem}.py").resolve()
        if cand.parent == pkg and cand.is_file():
            target = cand

    if target is None:
        raise ValueError(f"unknown module: {module_name!r}")

    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    return {
        "module_name": module_name,
        "filename": target.name,
        "total_lines": len(lines),
        "shown_lines": min(len(lines), max_lines),
        "preview": "\n".join(lines[:max_lines]),
    }


def inspect_training_datasets(
    service: PocketTl0nService,
    *,
    results_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Audit both neural controller training datasets/checkpoints AND live RAG corpus datasets."""
    t0 = time.perf_counter()
    rdir = Path(results_dir).resolve() if results_dir else (Path(__file__).resolve().parent / "results")
    cdir = Path(cache_dir).resolve() if cache_dir else service.index.path.parent

    controller_datasets: list[dict[str, Any]] = []
    for spec in TRAINING_DATASET_CATALOG:
        entry: dict[str, Any] = {
            "id": spec["id"],
            "title": spec["title"],
            "phase": spec["phase"],
            "trains_modules": list(spec["trains_modules"]),
            "objective": spec["objective"],
            "files": [],
            "rows": 0,
            "bytes": 0,
            "keys": [],
            "action_distribution": {},
            "sample_row": None,
            "manifest_summary": {},
            "verdict": "",
        }
        # Inspect JSONL trajectories if committed
        jrel = spec.get("jsonl_rel")
        if jrel and (rdir / jrel).is_file():
            jp = rdir / jrel
            info = _count_jsonl_and_sample(jp)
            entry["files"].append({"rel": jrel, "kind": "trajectories_jsonl", "rows": info["rows"], "bytes": info["bytes"]})
            entry["rows"] += info["rows"]
            entry["bytes"] += info["bytes"]
            entry["keys"] = info["keys"]
            entry["action_distribution"] = info["action_distribution"]
            entry["sample_row"] = info["sample_row"]

        # Optional local JSONLs under cache_dir
        for lrel in spec.get("local_jsonl_candidates") or []:
            lp = cdir / lrel
            if lp.is_file():
                info = _count_jsonl_and_sample(lp)
                entry["files"].append({"rel": f"local_cache/{lrel}", "kind": "local_jsonl", "rows": info["rows"], "bytes": info["bytes"]})
                entry["rows"] += info["rows"]
                entry["bytes"] += info["bytes"]
                if not entry["keys"]:
                    entry["keys"] = info["keys"]
                    entry["sample_row"] = info["sample_row"]
                if not entry["action_distribution"]:
                    entry["action_distribution"] = info["action_distribution"]

        # Read manifest & summary JSONs
        mrel = spec.get("manifest_rel")
        if mrel:
            mdata = _safe_json_load(rdir / mrel)
            if isinstance(mdata, dict):
                entry["files"].append({"rel": mrel, "kind": "handoff_manifest", "bytes": (rdir / mrel).stat().st_size})
                keep_keys = [
                    "schema", "schema_version", "task_count", "dev_tasks", "train_tasks",
                    "trajectories_count", "total_steps", "action_space", "observation_dim",
                    "splits", "split_roots", "checkpoints", "hf_checkpoints",
                ]
                entry["manifest_summary"] = {
                    k: _compact_preview(mdata[k]) for k in keep_keys if k in mdata
                }
        srel = spec.get("summary_rel")
        if srel:
            sdata = _safe_json_load(rdir / srel)
            if isinstance(sdata, dict):
                for vk in ("verdict", "compute_verdict", "verdicts", "application_status", "discovery_verdict", "selection_verdict"):
                    if vk in sdata:
                        val = sdata[vk]
                        if isinstance(val, str):
                            entry["verdict"] = val
                        elif isinstance(val, dict):
                            scalars = [f"{k}={v}" for k, v in val.items() if isinstance(v, (str, int, float, bool))]
                            entry["verdict"] = ", ".join(scalars[:4]) or ", ".join(sorted(val.keys())[:4])
                        else:
                            entry["verdict"] = str(val)[:120]
                        break
        controller_datasets.append(entry)

    # Scan local trained checkpoints (*.pt / *.pth) under cache_dir (non-destructive, names & sizes only)
    checkpoints: list[dict[str, Any]] = []
    if cdir.is_dir():
        for ck in sorted(cdir.rglob("*.pt")):
            if len(checkpoints) >= 40:
                break
            rel = str(ck.relative_to(cdir)).replace("\\", "/")
            checkpoints.append({
                "name": ck.name,
                "rel": rel,
                "kb": round(ck.stat().st_size / 1024.0, 1),
                "module_hint": "query_planner" if "query_planner" in ck.name else "recurrent_selector",
            })

    # Live RAG Corpus Datasets (from active ResearchIndex + optional local ingest receipts in cache_dir)
    idx = service.index
    st = idx.status()
    rag_sources: list[dict[str, Any]] = []
    tbls = {r[0] for r in idx.db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if "corpus_snapshots" in tbls:
        for r in idx.db.execute("SELECT * FROM corpus_snapshots ORDER BY unique_bonsai_tokens DESC").fetchall():
            rag_sources.append({
                "label": str(r["source_label"]),
                "snapshot": str(r["snapshot_id"])[:16],
                "repos": int(r["repos_count"]),
                "chunks": int(r["chunks_count"]),
                "unique_blobs": int(r["unique_blobs_count"]),
                "unique_bonsai_tokens": int(r["unique_bonsai_tokens"]),
            })
    else:
        rag_sources.append({
            "label": idx.path.name,
            "snapshot": st["snapshot"][:16],
            "repos": st["repos_count"],
            "chunks": st["chunks"],
            "unique_blobs": st["unique_blobs"],
            "unique_bonsai_tokens": st["unique_bonsai_tokens"],
        })

    # Read local HF sieve ingest receipt if present alongside DB (sanitized aggregate counts only)
    sieve_lanes: list[dict[str, Any]] = []
    sieve_receipt = _safe_json_load(cdir / "bespoke_research_program_v1_receipt.json")
    if isinstance(sieve_receipt, dict):
        docs_map = sieve_receipt.get("docs_by_source") or {}
        chunks_map = sieve_receipt.get("chunks_by_source") or {}
        for src_meta in sieve_receipt.get("sources") or []:
            sid = str(src_meta.get("id") or "")
            sieve_lanes.append({
                "id": sid,
                "bytes_mb": round(int(src_meta.get("bytes") or 0) / (1024 * 1024), 2),
                "docs": int(docs_map.get(sid, 0)),
                "chunks": int(chunks_map.get(sid, 0)),
                "has_attribution": bool(src_meta.get("attribution_bytes")),
            })

    return {
        "controller_datasets": controller_datasets,
        "local_checkpoints": checkpoints,
        "rag_corpus_sources": rag_sources,
        "sieve_lanes": sieve_lanes,
        "active_corpus": {
            "db_name": idx.path.name,
            "unique_bonsai_tokens": st["unique_bonsai_tokens"],
            "total_bonsai_tokens": st["total_bonsai_tokens"],
            "chunks": st["chunks"],
            "repos_count": st["repos_count"],
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def parse_text_through_mcp(
    service: PocketTl0nService,
    text: str,
    *,
    source: str = "interactive_sample.md",
    repo: str = "Interactive",
    artifact_type: str | None = None,
    chunk_id: str | None = None,
    max_chunk_chars: int = 3600,
) -> dict[str, Any]:
    """Run the full real PocketTl0n ingestion/parsing stack on arbitrary text or a live chunk."""
    t0 = time.perf_counter()
    stored_context: dict[str, Any] | None = None
    revision = "interactive-preview"

    if chunk_id:
        rd = service.call_tool("read_evidence", {"snapshot": service.index.snapshot, "id": chunk_id, "include_neighbors": True})
        ev = rd["evidence"]
        text = str(ev["text"])
        source = str(ev["source"])
        repo = str(ev["repo"])
        artifact_type = str(ev["artifact_type"])
        revision = str(ev["revision"])
        repo_card = None
        if service.repo_rag is not None:
            try:
                repo_card = service.repo_rag.lookup_repo_structure(repo, max_directions=6, max_symbols=8)["repo_card"]
            except ValueError:
                repo_card = None
        stored_context = {
            "chunk_id": ev["id"],
            "repo": repo,
            "source": source,
            "revision": revision,
            "ordinal": ev["ordinal"],
            "stored_bonsai_tokens": ev["bonsai_tokens"],
            "is_superseded": ev["is_superseded"],
            "neighbors": ev.get("neighbors") or {},
            "stored_linked_claims": ev.get("linked_claims") or [],
            "stored_edges": ev.get("edges") or [],
            "repo_card": repo_card,
        }

    raw_text = str(text or "")
    if not raw_text.strip():
        raise ValueError("text or chunk_id is required to parse")

    # 1. Security & PII Gate
    secret_hit = has_secret_or_private_content(raw_text)
    redacted_text = redact_personal_emails(raw_text)
    emails_redacted = redacted_text.count("<redacted-email>") - raw_text.count("<redacted-email>")
    inj_flags = detect_injection_flags(redacted_text)

    # 2. Classification & Domain Inference
    eff_art = artifact_type or classify_artifact(source, redacted_text[:2000])
    ext = Path(source).suffix.lower()
    lang_map = {".py": "python", ".rs": "rust", ".lean": "lean", ".md": "markdown", ".tex": "latex", ".json": "json"}
    langs = {lang_map[ext]: 1} if ext in lang_map else {}
    kw = [w.lower() for w in re.findall(r"[A-Za-z0-9_.-]{3,32}", redacted_text[:2000])][:30]
    inferred_domain, inferred_tags = infer_domain(
        repo,
        source_kind="git_repo",
        summary=redacted_text[:300],
        keywords=kw,
        languages=langs,
        artifact_counts={eff_art: 1},
    )

    # 3. Structure-aware Chunking & Exact Bonsai Tokenization
    pieces = chunk_document(redacted_text, source, eff_art, max_chunk_chars=max_chunk_chars)
    if not pieces:
        pieces = [("full", redacted_text)]

    parsed_chunks: list[dict[str, Any]] = []
    chunk_records_for_graph: list[dict[str, Any]] = []
    all_symbols: list[dict[str, Any]] = []
    exact_ids_agg: dict[str, list[str]] = {}
    total_bonsai_tokens = 0

    for ordinal, (section, ctext) in enumerate(pieces[:24]):
        btok = int(service.counter.count(ctext))
        total_bonsai_tokens += btok
        cbytes = ctext.encode("utf-8")
        csha = hashlib.sha256(cbytes).hexdigest()
        cid = chunk_id if (chunk_id and ordinal == 0) else digest(wire([repo, source, revision, ordinal, csha]))

        syms = extract_chunk_symbols(ctext, source=source, artifact_type=eff_art, ordinal=ordinal)
        for sk, sn in syms:
            all_symbols.append({"kind": sk, "name": sn, "ordinal": ordinal})

        ex_ids = extract_exact_identifiers(ctext, repo=repo, source=source, commit_sha=revision)
        for k, vals in ex_ids.items():
            if vals:
                cur_list = exact_ids_agg.setdefault(k, [])
                for v in vals:
                    if v not in cur_list:
                        cur_list.append(v)

        rec = {
            "id": cid,
            "_id": cid,
            "_content_sha": csha,
            "repo": repo,
            "commit_sha": revision,
            "source": source,
            "artifact_type": eff_art,
            "section": section,
            "revision": revision,
            "ordinal": ordinal,
            "text": ctext,
            "bonsai_tokens": btok,
            "is_superseded": False,
            "injection_flags": detect_injection_flags(ctext),
        }
        chunk_records_for_graph.append(rec)
        parsed_chunks.append({
            "ordinal": ordinal,
            "id": cid,
            "content_sha256": csha[:16],
            "section": section,
            "chars": len(ctext),
            "bytes": len(cbytes),
            "bonsai_tokens": btok,
            "chars_per_token": round(len(ctext) / max(1, btok), 2),
            "text_preview": ctext[:1200],
            "symbols_in_chunk": [{"kind": sk, "name": sn} for sk, sn in syms],
        })

    # 4. Live Claim & Research Graph Edge Extraction (using top canonical repos from live index!)
    top_repos = [
        str(r[0])
        for r in service.index.db.execute(
            "SELECT repo FROM projects ORDER BY unique_bonsai_tokens DESC LIMIT 40"
        ).fetchall()
    ]
    if repo not in top_repos:
        top_repos.append(repo)
    extracted_claims, extracted_edges = extract_claims_and_edges(chunk_records_for_graph, top_repos)

    # 5. Exact Untrusted MCP Envelope Preview (what Bonsai/LLM actually receives)
    envelope_preview = wrap_untrusted_evidence(chunk_records_for_graph[0])

    # 6. Cross-check whether extracted symbols/text match existing corpus evidence!
    corpus_links: list[dict[str, Any]] = []
    if service.repo_rag is not None:
        probe_q = " ".join([s["name"] for s in all_symbols[:4]]) or redacted_text[:180]
        routed = service.repo_rag.route_query_to_repos(probe_q, top_k=4)
        corpus_links = routed.get("routed_repos") or []

    return {
        "input_meta": {
            "repo": repo,
            "source": source,
            "revision": revision,
            "raw_chars": len(raw_text),
            "raw_bytes": len(raw_text.encode("utf-8")),
            "tokenizer_id": service.counter.tokenizer_id,
            "exact_bonsai_tokenizer": bool(service.counter.exact_bonsai),
        },
        "security_gate": {
            "secret_detected": secret_hit,
            "would_be_excluded_from_index": bool(secret_hit),
            "emails_redacted": max(0, emails_redacted),
            "injection_flags": inj_flags,
        },
        "classification": {
            "artifact_type": eff_art,
            "inferred_domain": inferred_domain,
            "inferred_tags": inferred_tags,
        },
        "tokenization_and_chunking": {
            "chunks_count": len(pieces),
            "total_bonsai_tokens": total_bonsai_tokens,
            "avg_chars_per_token": round(len(redacted_text) / max(1, total_bonsai_tokens), 2),
            "chunks": parsed_chunks,
        },
        "extracted_symbols": all_symbols[:48],
        "extracted_exact_ids": exact_ids_agg,
        "extracted_claims": extracted_claims[:32],
        "extracted_edges": extracted_edges[:32],
        "untrusted_mcp_envelope": envelope_preview,
        "untrusted_preamble": UNTRUSTED_EVIDENCE_PREAMBLE,
        "related_corpus_repos": corpus_links,
        "stored_context": stored_context,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def sample_corpus_chunks(
    service: PocketTl0nService,
    *,
    query: str = "",
    source_kind: str | None = None,
    artifact_type: str | None = None,
    repo: str | None = None,
    limit: int = 12,
) -> dict[str, Any]:
    """Browse or search real chunks from the live corpus to load into the Text Parser."""
    t0 = time.perf_counter()
    lim = max(1, min(40, int(limit)))
    resolved_repo = service._resolve_repo_arg(repo) if repo else None

    rows: list[dict[str, Any]] = []
    if query.strip():
        se = service.call_tool("search_evidence", {
            "snapshot": service.index.snapshot,
            "query": query.strip(),
            "mode": "repo_routed" if (service.repo_rag is not None and not resolved_repo) else "lexical",
            "repo": resolved_repo,
            "artifact_type": artifact_type or None,
            "limit": lim,
        })
        for h in se.get("evidence") or []:
            rows.append({
                "id": h["id"],
                "repo": h["repo"],
                "source": h["source"],
                "artifact_type": h["artifact_type"],
                "section": h.get("section") or "",
                "revision": h["revision"],
                "bonsai_tokens": h["bonsai_tokens"],
                "snippet": str(h["text"])[:220].replace("\n", " "),
            })
    else:
        where: list[str] = ["c.ordinal = 0"]
        params: list[Any] = []
        if resolved_repo:
            where.append("c.repo = ?")
            params.append(resolved_repo)
        elif source_kind and source_kind != "all" and service.repo_rag is not None:
            krepos = [
                str(r[0])
                for r in service.repo_rag.db.execute(
                    "SELECT repo FROM repo_catalog WHERE source_kind = ? ORDER BY unique_bonsai_tokens DESC LIMIT 40",
                    (source_kind,),
                ).fetchall()
            ]
            if krepos:
                ph = ",".join("?" for _ in krepos)
                where.append(f"c.repo IN ({ph})")
                params.extend(krepos)
        if artifact_type:
            where.append("c.artifact_type = ?")
            params.append(artifact_type)
        params.append(lim)
        sql = f"""
            SELECT c.id, c.repo, c.source, c.artifact_type, c.section, c.revision,
                   b.bonsai_tokens, substr(b.text, 1, 240) AS snippet
            FROM chunks c
            JOIN blobs b ON c.content_sha256 = b.content_sha256
            WHERE {' AND '.join(where)}
            ORDER BY b.bonsai_tokens DESC, c.id ASC
            LIMIT ?
        """
        for r in service.index.db.execute(sql, params).fetchall():
            rows.append({
                "id": str(r["id"]),
                "repo": str(r["repo"]),
                "source": str(r["source"]),
                "artifact_type": str(r["artifact_type"]),
                "section": str(r["section"]),
                "revision": str(r["revision"]),
                "bonsai_tokens": int(r["bonsai_tokens"]),
                "snippet": str(r["snippet"]).replace("\n", " "),
            })

    return {
        "count": len(rows),
        "chunks": rows,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def build_3d_tree_graph(
    service: PocketTl0nService,
    *,
    mode: str = "program",
    package_dir: str | Path | None = None,
    rust_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    max_sieve_nodes: int = 24,
) -> dict[str, Any]:
    """Build a structured hierarchical 3D tree payload for Three.js visualization.

    Supports two rich modes:
      - ``program``: Program Root -> Research Domains -> 49 Git Repos + Top Sieve Roots
        -> Pre-expanded Directions for flagship repos (with lazy expansion for all others)
        + cross-repo/sieve link arcs.
      - ``architecture``: MCP Server Root -> 8 Architectural Layers + 14 Tools Hub ->
        Python/Rust Modules & MCP Tools -> Training Datasets (PTL-02..06) & Checkpoints
        + internal module dependency & training arcs.
    """
    t0 = time.perf_counter()
    nodes: list[dict[str, Any]] = []
    tree_edges: list[dict[str, Any]] = []
    cross_edges: list[dict[str, Any]] = []
    node_ids: set[str] = set()

    def _add_node(n: dict[str, Any]) -> None:
        if n["id"] in node_ids:
            return
        node_ids.add(n["id"])
        nodes.append(n)
        pid = n.get("parent_id")
        if pid:
            tree_edges.append({"src": pid, "dst": n["id"], "kind": "tree"})

    if mode == "architecture":
        pkg = Path(package_dir) if package_dir else Path(__file__).resolve().parent
        rdir = Path(rust_dir) if rust_dir else (pkg.parent / "goose_gdk_app" / "src")
        mod_data = inspect_modules(pkg, rust_dir=rdir if rdir.is_dir() else None)
        ds_data = inspect_training_datasets(service, results_dir=results_dir, cache_dir=cache_dir)

        root_id = "mcp:root"
        _add_node({
            "id": root_id,
            "label": f"PocketTl0n MCP ({len(TOOLS)} Tools)",
            "kind": "program",
            "tier": 0,
            "parent_id": None,
            "size_metric": mod_data["total_lines"],
            "color_group": "root",
            "expandable": False,
            "meta": {
                "summary": f"{mod_data['modules_count']} core modules ({mod_data['total_lines']:,} lines), {len(TOOLS)} MCP tools, {len(ds_data['controller_datasets'])} training trajectory datasets.",
                "modules_count": mod_data["modules_count"],
                "tools_count": len(TOOLS),
            },
        })

        layer_order = [
            ("L0_storage", "L0 Storage & Tokenizer"),
            ("L1_ingestion", "L1 Corpus & Sieve Ingest"),
            ("L2_repo_rag", "L2 Repo RAG & Hierarchy"),
            ("L3_retrieval", "L3 Retrieval & Graph"),
            ("L4_controllers", "L4 Controllers & Policies"),
            ("L5_learned", "L5 Learned Selectors"),
            ("L6_mechinterp_eval", "L6 MechInterp & Eval"),
            ("L7_mcp_ui", "L7 MCP Server, GDK & UI"),
        ]
        for lid, llabel in layer_order:
            _add_node({
                "id": f"layer:{lid}",
                "label": llabel,
                "kind": "layer",
                "tier": 1,
                "parent_id": root_id,
                "size_metric": max(1, mod_data["layer_counts"].get(lid, 1)) * 400,
                "color_group": lid,
                "expandable": False,
                "meta": {"layer_id": lid, "modules_in_layer": mod_data["layer_counts"].get(lid, 0)},
            })

        # Dedicated MCP 14-Tools branch
        tools_hub_id = "layer:mcp_tools"
        _add_node({
            "id": tools_hub_id,
            "label": f"MCP 2025-06-18 Tools ({len(TOOLS)})",
            "kind": "layer",
            "tier": 1,
            "parent_id": root_id,
            "size_metric": len(TOOLS) * 300,
            "color_group": "mcp_tools",
            "expandable": False,
            "meta": {"summary": "14 stdio JSON-RPC research memory & repo-RAG tools."},
        })
        for t in TOOLS:
            _add_node({
                "id": f"tool:{t['name']}",
                "label": t["name"],
                "kind": "mcp_tool",
                "tier": 2,
                "parent_id": tools_hub_id,
                "size_metric": 180,
                "color_group": "mcp_tools",
                "expandable": False,
                "meta": {
                    "tool_name": t["name"],
                    "summary": t["description"],
                    "read_only": bool(t.get("annotations", {}).get("readOnlyHint", True)),
                },
            })

        # Core modules (Tier 2)
        mod_node_map: dict[str, str] = {}
        for m in mod_data["modules"]:
            mid = f"mod:{m['name']}"
            mod_node_map[m["name"]] = mid
            _add_node({
                "id": mid,
                "label": m["name"],
                "kind": "module",
                "tier": 2,
                "parent_id": f"layer:{m['layer_id']}",
                "size_metric": max(60, int(m["lines"])),
                "color_group": m["layer_id"],
                "expandable": False,
                "meta": {
                    "module_name": m["name"],
                    "filename": m["filename"],
                    "language": m["language"],
                    "lines": m["lines"],
                    "classes_count": m["classes_count"],
                    "functions_count": m["functions_count"],
                    "summary": m["summary"],
                    "trained_by_datasets": m["trained_by_datasets"],
                },
            })

        # Training datasets (Tier 3) parented under their primary trained module
        for ds in ds_data["controller_datasets"]:
            primary_mod = next((m for m in ds["trains_modules"] if m in mod_node_map), None)
            pid = mod_node_map[primary_mod] if primary_mod else "layer:L5_learned"
            ds_id = f"dataset:{ds['id']}"
            _add_node({
                "id": ds_id,
                "label": f"{ds['phase']} ({ds['rows']} rows)",
                "kind": "dataset",
                "tier": 3,
                "parent_id": pid,
                "size_metric": max(150, int(ds["rows"]) * 2),
                "color_group": "dataset",
                "expandable": False,
                "meta": {
                    "dataset_id": ds["id"],
                    "title": ds["title"],
                    "phase": ds["phase"],
                    "rows": ds["rows"],
                    "verdict": ds["verdict"],
                    "summary": ds["objective"],
                    "trains_modules": ds["trains_modules"],
                },
            })
            for sec_mod in ds["trains_modules"]:
                if sec_mod in mod_node_map and mod_node_map[sec_mod] != pid:
                    cross_edges.append({"src": ds_id, "dst": mod_node_map[sec_mod], "kind": "trains_module"})

        # Local checkpoints (Tier 3/4)
        for ck in (ds_data.get("local_checkpoints") or [])[:12]:
            mh = ck["module_hint"]
            pid = mod_node_map.get(mh, "layer:L5_learned")
            _add_node({
                "id": f"ckpt:{ck['name']}",
                "label": ck["name"].replace(".pt", ""),
                "kind": "checkpoint",
                "tier": 3,
                "parent_id": pid,
                "size_metric": max(90, int(ck["kb"])),
                "color_group": "checkpoint",
                "expandable": False,
                "meta": {"filename": ck["name"], "rel": ck["rel"], "kb": ck["kb"], "summary": f"Trained PyTorch checkpoint ({ck['kb']} KB) for {mh}.py"},
            })

        # Internal Python import dependency arcs (capped cleanly for visual clarity)
        for dep in mod_data["dependency_edges"][:110]:
            s_id = mod_node_map.get(dep["src"])
            d_id = mod_node_map.get(dep["dst"])
            if s_id and d_id and s_id != d_id:
                cross_edges.append({"src": s_id, "dst": d_id, "kind": "imports"})

        return {
            "mode": "architecture",
            "root_id": root_id,
            "nodes": nodes,
            "tree_edges": tree_edges,
            "cross_edges": cross_edges,
            "stats": {
                "nodes_count": len(nodes),
                "tree_edges_count": len(tree_edges),
                "cross_edges_count": len(cross_edges),
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Default mode: "program" — Unified Research Program 3D Tree
    st = service.call_tool("corpus_status", {})
    root_id = "program:root"
    _add_node({
        "id": root_id,
        "label": f"PocketTl0n ({st['unique_bonsai_tokens'] / 1e6:.1f}M tok)",
        "kind": "program",
        "tier": 0,
        "parent_id": None,
        "size_metric": max(1, int(st["unique_bonsai_tokens"])),
        "color_group": "root",
        "expandable": False,
        "meta": {
            "snapshot": st["snapshot"],
            "unique_bonsai_tokens": st["unique_bonsai_tokens"],
            "chunks": st["chunks"],
            "claims_count": st["claims_count"],
            "edges_count": st["edges_count"],
            "repos_count": st["repos_count"],
            "summary": f"Unified immutable research-program RAG corpus: {st['unique_bonsai_tokens']:,} unique Bonsai tokens across {st['chunks']:,} chunks, {st['claims_count']:,} claims, and {st['edges_count']:,} edges.",
        },
    })

    if service.repo_rag is not None:
        git_res = service.repo_rag.lookup_repos("", source_kind="git_repo", limit=64)
        all_res = service.repo_rag.lookup_repos("", source_kind="all", limit=160)
        git_repos = git_res.get("repos") or []
        sieve_repos = [r for r in (all_res.get("repos") or []) if r["source_kind"] != "git_repo"][: max(0, int(max_sieve_nodes))]
        selected_repos = git_repos + sieve_repos

        # Tier 1: Domains present among selected repos
        dom_tokens: Counter[str] = Counter()
        dom_counts: Counter[str] = Counter()
        for r in selected_repos:
            dom_tokens[r["domain"]] += int(r["unique_bonsai_tokens"])
            dom_counts[r["domain"]] += 1

        for dom, cnt in dom_counts.most_common():
            _add_node({
                "id": f"domain:{dom}",
                "label": dom.replace("_", " "),
                "kind": "domain",
                "tier": 1,
                "parent_id": root_id,
                "size_metric": max(1000, dom_tokens[dom]),
                "color_group": dom,
                "expandable": False,
                "meta": {
                    "domain": dom,
                    "repos_in_domain": cnt,
                    "unique_bonsai_tokens": dom_tokens[dom],
                    "summary": f"Research domain grouping {cnt} repositories/roots ({dom_tokens[dom]:,} unique Bonsai tokens).",
                },
            })

        # Tier 2: Git repos + top HF sieve/archive roots
        repo_node_ids: dict[str, str] = {}
        for r in selected_repos:
            rname = r["repo"]
            nid = f"repo:{rname}"
            repo_node_ids[rname] = nid
            _add_node({
                "id": nid,
                "label": rname,
                "kind": r["source_kind"],
                "tier": 2,
                "parent_id": f"domain:{r['domain']}",
                "size_metric": max(500, int(r["unique_bonsai_tokens"])),
                "color_group": r["domain"],
                "expandable": True,
                "meta": {
                    "repo": rname,
                    "canonical_repo": r["canonical_repo"],
                    "source_kind": r["source_kind"],
                    "domain": r["domain"],
                    "unique_bonsai_tokens": r["unique_bonsai_tokens"],
                    "chunks_count": r["chunks_count"],
                    "claims_count": r["claims_count"],
                    "conflict_claims_count": r["conflict_claims_count"],
                    "aliases": r.get("aliases") or [],
                    "tags": r.get("tags") or [],
                    "annotated": bool(r.get("annotated")),
                    "summary": r.get("summary") or "",
                },
            })

        # Pre-expand top 4 flagship Git repos with their top 4 directions so Tier 3 is immediately rich!
        flagships = [r["repo"] for r in git_repos if r["repo"] in ("HybridTRMLDT", "DataGoblin", "BPD", "TradeLayer-Rust")]
        if len(flagships) < 4:
            for r in git_repos:
                if r["repo"] not in flagships:
                    flagships.append(r["repo"])
                if len(flagships) >= 4:
                    break
        for fr in flagships[:4]:
            exp = expand_3d_tree_node(service, fr, max_directions=4, max_symbols_per_dir=2)
            for cn in exp["nodes"]:
                _add_node(cn)

        # Cross-repo & sieve-to-repo link arcs between visible Tier-2 repos
        visible_names = list(repo_node_ids.keys())
        if visible_names:
            ph = ",".join("?" for _ in visible_names)
            rows = service.repo_rag.db.execute(
                f"""
                SELECT src_repo, dst_repo, link_type, weight
                FROM repo_links
                WHERE src_repo IN ({ph}) AND dst_repo IN ({ph}) AND src_repo < dst_repo
                ORDER BY weight DESC
                LIMIT 85
                """,
                visible_names + visible_names,
            ).fetchall()
            for lr in rows:
                cross_edges.append({
                    "src": repo_node_ids[str(lr["src_repo"])],
                    "dst": repo_node_ids[str(lr["dst_repo"])],
                    "kind": str(lr["link_type"]),
                    "weight": int(lr["weight"]),
                })
    else:
        # Fallback if repo_rag sidecar is not attached
        pstate = service.index.get_project_state()
        for p in (pstate.get("projects") or [])[:48]:
            rname = str(p["repo"])
            _add_node({
                "id": f"repo:{rname}",
                "label": rname,
                "kind": "git_repo",
                "tier": 1,
                "parent_id": root_id,
                "size_metric": max(500, int(p.get("unique_bonsai_tokens") or 500)),
                "color_group": "general_research",
                "expandable": False,
                "meta": p,
            })

    return {
        "mode": "program",
        "root_id": root_id,
        "nodes": nodes,
        "tree_edges": tree_edges,
        "cross_edges": cross_edges,
        "stats": {
            "nodes_count": len(nodes),
            "tree_edges_count": len(tree_edges),
            "cross_edges_count": len(cross_edges),
        },
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def expand_3d_tree_node(
    service: PocketTl0nService,
    repo_name: str,
    *,
    max_directions: int = 8,
    max_symbols_per_dir: int = 3,
) -> dict[str, Any]:
    """Lazily expand a repository node in the 3D tree into live Directions (Tier 3) & Symbols/Chunks (Tier 4)."""
    t0 = time.perf_counter()
    if service.repo_rag is None:
        raise RuntimeError("repo_rag sidecar is required to expand repository branches")
    struct = service.repo_rag.lookup_repo_structure(
        repo_name,
        max_directions=max_directions,
        max_symbols=max_directions * max_symbols_per_dir * 2,
    )
    card = struct["repo_card"]
    resolved = card["repo"]
    parent_repo_id = f"repo:{resolved}"
    dom = card["domain"]

    nodes: list[dict[str, Any]] = []
    tree_edges: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Group repo symbols by direction path so leaves attach cleanly under their directory branch!
    syms_by_dir: dict[str, list[dict[str, Any]]] = {}
    for sym in struct.get("symbols") or []:
        src = str(sym.get("source") or "").replace("\\", "/").strip("/")
        parts = [p for p in src.split("/") if p]
        dpath = "root" if len(parts) <= 1 else (parts[0] if len(parts) == 2 else f"{parts[0]}/{parts[1]}")
        syms_by_dir.setdefault(dpath, []).append(sym)

    for d in (struct.get("directions") or [])[: max(1, int(max_directions))]:
        dpath = str(d["direction_path"])
        did = f"dir:{resolved}:{dpath}"
        if did not in seen_ids:
            seen_ids.add(did)
            nodes.append({
                "id": did,
                "label": dpath,
                "kind": "direction",
                "tier": 3,
                "parent_id": parent_repo_id,
                "size_metric": max(100, int(d["chunks_count"]) * 120),
                "color_group": dom,
                "expandable": False,
                "meta": {
                    "repo": resolved,
                    "direction_path": dpath,
                    "artifacts_count": d["artifacts_count"],
                    "chunks_count": d["chunks_count"],
                    "sample_sources": d.get("sample_sources") or [],
                    "summary": f"Directory/module `{dpath}` in {resolved}: {d['artifacts_count']} files, {d['chunks_count']} chunks.",
                },
            })
            tree_edges.append({"src": parent_repo_id, "dst": did, "kind": "tree"})

        # Attach top symbols/entry files under this direction (Tier 4 leaves with live chunk_id!)
        for sym in (syms_by_dir.get(dpath) or [])[: max(0, int(max_symbols_per_dir))]:
            sid = f"sym:{resolved}:{sym['symbol_kind']}:{sym['symbol_name']}:{sym['chunk_id'][:8]}"
            if sid in seen_ids:
                continue
            seen_ids.add(sid)
            nodes.append({
                "id": sid,
                "label": sym["symbol_name"],
                "kind": "symbol",
                "tier": 4,
                "parent_id": did,
                "size_metric": 120,
                "color_group": sym["symbol_kind"],
                "expandable": False,
                "meta": {
                    "repo": resolved,
                    "symbol_kind": sym["symbol_kind"],
                    "symbol_name": sym["symbol_name"],
                    "source": sym["source"],
                    "revision": sym["revision"],
                    "chunk_id": sym["chunk_id"],
                    "summary": f"{sym['symbol_kind']} `{sym['symbol_name']}` in `{sym['source']}` (click to dissect in MCP Text Parser).",
                },
            })
            tree_edges.append({"src": did, "dst": sid, "kind": "tree"})

    return {
        "repo": resolved,
        "parent_id": parent_repo_id,
        "nodes": nodes,
        "tree_edges": tree_edges,
        "repo_card": card,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
