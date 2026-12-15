"""Toggleable 2025-Era Relational Memory & Context Packing Suite for PocketTl0n.

Implements six independently toggleable mechanisms inspired by 2025 reasoning-era
relational memory and context-packing literature, running 100% on CPU with pure
Python stdlib (0 MiB GPU VRAM, non-destructive over immutable corpus DBs):

  1. `hipporag_ppr`           — HippoRAG 2 (arXiv:2502.14802) sparse Personalized PageRank
                                over (symbol <-> chunk <-> claim <-> typed_edges) plus
                                SubgraphRAG (arXiv:2410.20724) directional hop distances.
  2. `pathrag_pruning`        — PathRAG (arXiv:2502.14902) flow-based relational path
                                pruning + U-shaped boundary ordering (NoLiMa / Context Rot).
  3. `bitemporal_zettelkasten`— Zep/Graphiti (arXiv:2501.13956) 4-timestamp bi-temporal
                                validity + A-MEM (arXiv:2502.12110) retroactive Zettelkasten
                                evolution stored in a writable overlay DB.
  4. `extractive_pruning`     — Provence (arXiv:2501.16214) / EXIT (arXiv:2412.12559)
                                context-aware extractive sentence pruning preserving exact
                                (visible_char_start, visible_char_end) citation spans.
  5. `context_folding`        — Context-Folding / FoldGRPO (arXiv:2510.11967) + ReSum
                                (arXiv:2509.13313) branch-and-fold working-memory compaction.
  6. `canonical_kv_blocks`    — CacheBlend (arXiv:2405.16444) / Block-Attention (2409.15355)
                                canonical SHA-256 prefix-block ordering & KV offset receipts.
"""
from __future__ import annotations

import json
import math
import re
import sqlite3
import sys
import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .controller import UNTRUSTED_EVIDENCE_PREAMBLE
    from .repo_rag import RepoRAGLookup
    from .retrieval import HybridRetriever
    from .store import ResearchIndex, digest, wire, wrap_untrusted_evidence
    from .tokenizer import TokenCounter
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.controller import UNTRUSTED_EVIDENCE_PREAMBLE  # type: ignore[no-redef]
    from MCP.PocketTl0n.repo_rag import RepoRAGLookup  # type: ignore[no-redef]
    from MCP.PocketTl0n.retrieval import HybridRetriever  # type: ignore[no-redef]
    from MCP.PocketTl0n.store import ResearchIndex, digest, wire, wrap_untrusted_evidence  # type: ignore[no-redef]
    from MCP.PocketTl0n.tokenizer import TokenCounter  # type: ignore[no-redef]


TOGGLE_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "hipporag_ppr": {
        "label": "HippoRAG-2 Sparse PPR + DDE",
        "paper": "HippoRAG 2 (2502.14802) + SubgraphRAG (2410.20724)",
        "summary": "Associative multi-hop Personalized PageRank seeded from symbols & lexical anchors, with directional hop distances (d_fwd, d_rev).",
    },
    "pathrag_pruning": {
        "label": "PathRAG Flow Pruning + U-Order",
        "paper": "PathRAG (2502.14902) + NoLiMa (2502.05167)",
        "summary": "Extracts high-reliability relational chains, prunes redundant sibling chunks, and orders primary evidence at prompt boundaries.",
    },
    "bitemporal_zettelkasten": {
        "label": "Bi-Temporal Zettelkasten Overlay",
        "paper": "Zep/Graphiti (2501.13956) + A-MEM (2502.12110)",
        "summary": "Injects active 4-timestamp bi-temporal Zettelkasten notes with retroactive supersession/contradiction backlinks.",
    },
    "extractive_pruning": {
        "label": "Provence/EXIT Span Pruning",
        "paper": "Provence (2501.16214) + EXIT (2412.12559)",
        "summary": "Drops irrelevant sentences while preserving neighboring logical continuity and exact visible_char_span citation offsets.",
    },
    "context_folding": {
        "label": "Context-Folding Sub-Trajectory",
        "paper": "Context-Folding (2510.11967) + ReSum (2509.13313)",
        "summary": "Collapses broad multi-chunk evidence into a citation-pinned folded working brief for compact 4K–16K reasoning.",
    },
    "canonical_kv_blocks": {
        "label": "CacheBlend Canonical KV Blocks",
        "paper": "CacheBlend (2405.16444) + Block-Attention (2409.15355)",
        "summary": "Pins Mandatory/Protected chunks in stable content_sha256 prefix order and emits per-block token offset receipts.",
    },
}

_TOK_RE = re.compile(r"[A-Za-z0-9_.-]{2,48}")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}|\n(?=[#*`-]\s|def\s|class\s|pub\s|theorem\s|lemma\s)")
_METRIC_CUE_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b|(?:\b(?:theorem|lemma|proof|measured|falsified|superseded|contradicts|loss|nll|accuracy|tokens|ms)\b)", re.I)
_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "what", "which", "where", "when", "why", "how", "does", "did", "about", "into", "over",
    "under", "between", "across", "their", "there", "they", "them", "been", "being", "than",
})

_EDGE_RELIABILITY: dict[str, float] = {
    "proves": 0.96,
    "falsifies": 0.95,
    "contradicts": 0.92,
    "supersedes": 0.94,
    "reproduces": 0.90,
    "benchmarks": 0.88,
    "implements": 0.86,
    "depends_on": 0.84,
    "supports": 0.82,
}


@dataclass
class RelationalPackingConfig:
    """Toggleable configuration for 2025-era relational memory & context packing."""

    hipporag_ppr: bool = False
    pathrag_pruning: bool = False
    bitemporal_zettelkasten: bool = False
    extractive_pruning: bool = False
    context_folding: bool = False
    canonical_kv_blocks: bool = False
    ppr_alpha: float = 0.25
    ppr_iters: int = 4
    path_max_hops: int = 2
    path_flow_threshold: float = 0.18
    prune_keep_ratio: float = 0.55
    as_of_ts: float | None = None

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "RelationalPackingConfig":
        if not raw:
            return cls()
        return cls(
            hipporag_ppr=bool(raw.get("hipporag_ppr", False)),
            pathrag_pruning=bool(raw.get("pathrag_pruning", False)),
            bitemporal_zettelkasten=bool(raw.get("bitemporal_zettelkasten", False)),
            extractive_pruning=bool(raw.get("extractive_pruning", False)),
            context_folding=bool(raw.get("context_folding", False)),
            canonical_kv_blocks=bool(raw.get("canonical_kv_blocks", False)),
            ppr_alpha=float(raw.get("ppr_alpha", 0.25)),
            ppr_iters=int(raw.get("ppr_iters", 4)),
            path_max_hops=int(raw.get("path_max_hops", 2)),
            path_flow_threshold=float(raw.get("path_flow_threshold", 0.18)),
            prune_keep_ratio=max(0.2, min(1.0, float(raw.get("prune_keep_ratio", 0.55)))),
            as_of_ts=float(raw["as_of_ts"]) if raw.get("as_of_ts") is not None else None,
        )

    def any_enabled(self) -> bool:
        return any((
            self.hipporag_ppr,
            self.pathrag_pruning,
            self.bitemporal_zettelkasten,
            self.extractive_pruning,
            self.context_folding,
            self.canonical_kv_blocks,
        ))

    def active_flags(self) -> list[str]:
        return [
            k for k in TOGGLE_DESCRIPTIONS
            if getattr(self, k, False)
        ]


def _query_terms(query: str) -> list[str]:
    return [t for t in dict.fromkeys(_TOK_RE.findall(query.lower())) if t not in _STOP and len(t) >= 2][:28]


# ---------------------------------------------------------------------------
# 3. Zep/Graphiti Bi-Temporal + A-MEM Zettelkasten Overlay + Folded Branches
# ---------------------------------------------------------------------------

class ZettelkastenOverlayStore:
    """Writable bi-temporal Zettelkasten & folded-branch memory store (non-destructive overlay)."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS zettel_notes (
                note_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL DEFAULT '',
                title TEXT NOT NULL,
                body TEXT NOT NULL,
                tags_json TEXT NOT NULL DEFAULT '[]',
                linked_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'active',
                superseded_by_note_id TEXT NOT NULL DEFAULT '',
                evolution_log_json TEXT NOT NULL DEFAULT '[]',
                created_at REAL NOT NULL,
                valid_at REAL NOT NULL,
                invalid_at REAL,
                expired_at REAL
            );
            CREATE INDEX IF NOT EXISTS idx_zettel_repo_status ON zettel_notes(repo, status);
            CREATE INDEX IF NOT EXISTS idx_zettel_valid ON zettel_notes(valid_at, invalid_at);

            CREATE TABLE IF NOT EXISTS zettel_links (
                src_note_id TEXT NOT NULL,
                dst_note_id TEXT NOT NULL,
                link_type TEXT NOT NULL,
                rationale TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                PRIMARY KEY (src_note_id, dst_note_id, link_type)
            );

            CREATE TABLE IF NOT EXISTS folded_branches (
                branch_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL DEFAULT '',
                snapshot TEXT NOT NULL DEFAULT '',
                query TEXT NOT NULL,
                folded_brief TEXT NOT NULL,
                pinned_chunk_ids_json TEXT NOT NULL DEFAULT '[]',
                visible_spans_json TEXT NOT NULL DEFAULT '{}',
                relational_paths_json TEXT NOT NULL DEFAULT '[]',
                raw_tokens_scanned INTEGER NOT NULL DEFAULT 0,
                folded_tokens INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_fold_sess ON folded_branches(session_id, created_at DESC);
            """
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def _row_to_note(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "note_id": str(r["note_id"]),
            "repo": str(r["repo"]),
            "title": str(r["title"]),
            "body": str(r["body"]),
            "tags": json.loads(r["tags_json"]),
            "linked_chunk_ids": json.loads(r["linked_chunk_ids_json"]),
            "status": str(r["status"]),
            "superseded_by_note_id": str(r["superseded_by_note_id"]),
            "evolution_log": json.loads(r["evolution_log_json"]),
            "created_at": float(r["created_at"]),
            "valid_at": float(r["valid_at"]),
            "invalid_at": float(r["invalid_at"]) if r["invalid_at"] is not None else None,
            "expired_at": float(r["expired_at"]) if r["expired_at"] is not None else None,
        }

    def add_note(
        self,
        title: str,
        body: str,
        *,
        repo: str = "",
        tags: Sequence[str] = (),
        linked_chunk_ids: Sequence[str] = (),
        valid_at: float | None = None,
        supersedes_note_ids: Sequence[str] = (),
        contradicts_note_ids: Sequence[str] = (),
        related_note_ids: Sequence[str] = (),
        note_id: str | None = None,
    ) -> dict[str, Any]:
        """Insert a bi-temporal Zettelkasten note and retroactively evolve linked historical notes."""
        now = time.time()
        eff_valid = float(valid_at) if valid_at is not None else now
        nid = note_id or f"zn_{digest(wire([repo, title, body[:160], f'{now:.6f}']))[:16]}"
        clean_tags = list(dict.fromkeys(str(t).strip() for t in tags if str(t).strip()))
        clean_chunks = list(dict.fromkeys(str(c).strip() for c in linked_chunk_ids if str(c).strip()))

        self.db.execute(
            """
            INSERT OR REPLACE INTO zettel_notes(
                note_id, repo, title, body, tags_json, linked_chunk_ids_json,
                status, superseded_by_note_id, evolution_log_json,
                created_at, valid_at, invalid_at, expired_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                nid, str(repo), str(title), str(body),
                wire(clean_tags), wire(clean_chunks),
                "active", "", "[]", now, eff_valid, None, None,
            ),
        )

        # A-MEM retroactive memory evolution + Graphiti bi-temporal invalidation!
        evolved_ids: list[str] = []
        for old_id in supersedes_note_ids:
            if self._evolve_target(old_id, nid, "supersedes", now, eff_valid, invalidate=True):
                evolved_ids.append(old_id)
        for old_id in contradicts_note_ids:
            if self._evolve_target(old_id, nid, "contradicts", now, eff_valid, invalidate=False):
                evolved_ids.append(old_id)
        for rel_id in related_note_ids:
            if self._evolve_target(rel_id, nid, "evolves", now, eff_valid, invalidate=False):
                evolved_ids.append(rel_id)

        self.db.commit()
        note = self.get_note(nid) or {}
        note["evolved_note_ids"] = evolved_ids
        return note

    def _evolve_target(
        self,
        target_id: str,
        new_id: str,
        rel_type: str,
        now: float,
        eff_valid: float,
        *,
        invalidate: bool,
    ) -> bool:
        row = self.db.execute("SELECT * FROM zettel_notes WHERE note_id = ?", (target_id,)).fetchone()
        if not row:
            return False
        tags = json.loads(row["tags_json"])
        elog = json.loads(row["evolution_log_json"])
        elog.append({
            "at": round(now, 3),
            "event": f"retroactive_{rel_type}",
            "by_note_id": new_id,
        })
        new_status = str(row["status"])
        sup_by = str(row["superseded_by_note_id"])
        inv_at = row["invalid_at"]
        exp_at = row["expired_at"]
        if invalidate:
            new_status = "superseded"
            sup_by = new_id
            inv_at = eff_valid
            exp_at = now
            if "superseded" not in tags:
                tags.append("superseded")
        elif rel_type == "contradicts":
            new_status = "contradicted"
            if "contested" not in tags:
                tags.append("contested")
        else:
            if "evolved" not in tags:
                tags.append("evolved")

        self.db.execute(
            """
            UPDATE zettel_notes
            SET status = ?, superseded_by_note_id = ?, tags_json = ?,
                evolution_log_json = ?, invalid_at = ?, expired_at = ?
            WHERE note_id = ?
            """,
            (new_status, sup_by, wire(tags), wire(elog), inv_at, exp_at, target_id),
        )
        # Bidirectional Zettelkasten links
        self.db.execute(
            "INSERT OR REPLACE INTO zettel_links VALUES(?,?,?,?,?)",
            (new_id, target_id, rel_type, f"{rel_type} via Zettelkasten evolution", now),
        )
        self.db.execute(
            "INSERT OR REPLACE INTO zettel_links VALUES(?,?,?,?,?)",
            (target_id, new_id, "backlink", f"retroactively linked by {new_id}", now),
        )
        return True

    def get_note(self, note_id: str) -> dict[str, Any] | None:
        r = self.db.execute("SELECT * FROM zettel_notes WHERE note_id = ?", (note_id,)).fetchone()
        if not r:
            return None
        out = self._row_to_note(r)
        out["links"] = [
            dict(lk)
            for lk in self.db.execute(
                "SELECT src_note_id, dst_note_id, link_type, rationale, created_at FROM zettel_links WHERE src_note_id = ? OR dst_note_id = ?",
                (note_id, note_id),
            ).fetchall()
        ]
        return out

    def query_notes(
        self,
        query: str = "",
        *,
        repo: str | None = None,
        as_of_ts: float | None = None,
        include_invalidated: bool = True,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Query bi-temporal Zettelkasten notes (supports point-in-time `as_of_ts` reconstruction)."""
        where: list[str] = []
        params: list[Any] = []
        if repo:
            where.append("lower(repo) = lower(?)")
            params.append(repo)
        if as_of_ts is not None:
            # Graphiti bi-temporal interval check: valid_at <= T AND (invalid_at IS NULL OR invalid_at > T)
            where.append("valid_at <= ? AND (invalid_at IS NULL OR invalid_at > ?)")
            params.extend([float(as_of_ts), float(as_of_ts)])
        elif not include_invalidated:
            where.append("invalid_at IS NULL AND expired_at IS NULL")

        sql = "SELECT * FROM zettel_notes"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY valid_at DESC, created_at DESC LIMIT 200"
        rows = [self._row_to_note(r) for r in self.db.execute(sql, params).fetchall()]

        terms = _query_terms(query)
        if not terms:
            return rows[:limit]
        scored: list[tuple[float, dict[str, Any]]] = []
        for n in rows:
            hay = " ".join([n["repo"], n["title"], n["body"], " ".join(n["tags"])]).lower()
            hits = sum(1 for t in terms if t in hay)
            if hits > 0:
                bonus = 1.2 if n["status"] == "active" else 0.85
                scored.append((hits * bonus, n))
        scored.sort(key=lambda x: (-x[0], -x[1]["valid_at"]))
        return [n for _, n in scored[:limit]]

    def save_folded_branch(self, branch: dict[str, Any]) -> dict[str, Any]:
        now = time.time()
        bid = str(branch.get("branch_id") or f"fold_{digest(wire([branch.get('query', ''), f'{now:.6f}']))[:16]}")
        self.db.execute(
            """
            INSERT OR REPLACE INTO folded_branches(
                branch_id, session_id, snapshot, query, folded_brief,
                pinned_chunk_ids_json, visible_spans_json, relational_paths_json,
                raw_tokens_scanned, folded_tokens, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                bid,
                str(branch.get("session_id") or ""),
                str(branch.get("snapshot") or ""),
                str(branch.get("query") or ""),
                str(branch.get("folded_brief") or ""),
                wire(branch.get("pinned_chunk_ids") or []),
                wire(branch.get("visible_spans") or {}),
                wire(branch.get("relational_paths") or []),
                int(branch.get("raw_tokens_scanned") or 0),
                int(branch.get("folded_tokens") or 0),
                now,
            ),
        )
        self.db.commit()
        out = dict(branch)
        out["branch_id"] = bid
        out["created_at"] = now
        return out

    def list_folded_branches(self, session_id: str = "", limit: int = 8) -> list[dict[str, Any]]:
        if session_id:
            rows = self.db.execute(
                "SELECT * FROM folded_branches WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM folded_branches ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [
            {
                "branch_id": str(r["branch_id"]),
                "session_id": str(r["session_id"]),
                "snapshot": str(r["snapshot"]),
                "query": str(r["query"]),
                "folded_brief": str(r["folded_brief"]),
                "pinned_chunk_ids": json.loads(r["pinned_chunk_ids_json"]),
                "visible_spans": json.loads(r["visible_spans_json"]),
                "relational_paths": json.loads(r["relational_paths_json"]),
                "raw_tokens_scanned": int(r["raw_tokens_scanned"]),
                "folded_tokens": int(r["folded_tokens"]),
                "created_at": float(r["created_at"]),
            }
            for r in rows
        ]


# ---------------------------------------------------------------------------
# 1. HippoRAG 2 Sparse Personalized PageRank + SubgraphRAG Directional Distance
# ---------------------------------------------------------------------------

def hipporag_ppr_expand(
    index: ResearchIndex,
    seed_chunks: Sequence[dict[str, Any]],
    *,
    query: str,
    repo_rag: RepoRAGLookup | None = None,
    alpha: float = 0.25,
    iters: int = 4,
    max_nodes: int = 48,
) -> dict[str, Any]:
    """Run sparse Personalized PageRank over symbols <-> chunks <-> claims <-> typed edges."""
    t0 = time.perf_counter()
    seed_weights: dict[str, float] = {}
    for rank_i, ch in enumerate(seed_chunks[:12]):
        cid = str(ch["id"])
        seed_weights[cid] = max(seed_weights.get(cid, 0.0), 1.0 / (rank_i + 1.0))

    # Add exact symbol jump seeds from repo_rag (phrase-to-passage HippoRAG 2 bridge!)
    symbol_seed_hits: list[dict[str, Any]] = []
    if repo_rag is not None:
        sres = repo_rag.lookup_symbol(query, limit=12)
        for sh in sres.get("symbols") or []:
            cid = str(sh["chunk_id"])
            boost = 1.6 if sh.get("exact_match") else 0.75
            seed_weights[cid] = seed_weights.get(cid, 0.0) + boost
            symbol_seed_hits.append(sh)

    if not seed_weights:
        return {"ranked_chunks": [], "ppr_scores": {}, "dde": {}, "symbol_seeds": [], "latency_ms": 0.0}

    # Normalize restart distribution p0
    z = sum(seed_weights.values())
    p0 = {k: v / z for k, v in seed_weights.items()}

    # Build sparse directed adjacency within 2 hops of seeds from SQLite edges + shared-claim links
    adj_fwd: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    adj_rev: dict[str, list[tuple[str, float, str]]] = defaultdict(list)
    frontier = set(p0.keys())
    visited_edges: set[tuple[str, str, str]] = set()
    all_nodes: set[str] = set(p0.keys())

    for _hop in range(2):
        if not frontier or len(all_nodes) >= 220:
            break
        batch = list(frontier)[:40]
        ph = ",".join("?" for _ in batch)
        rows = index.db.execute(
            f"""
            SELECT src_id, dst_id, edge_type, weight
            FROM edges
            WHERE src_id IN ({ph}) OR dst_id IN ({ph})
            LIMIT 240
            """,
            batch + batch,
        ).fetchall()
        next_f: set[str] = set()
        for r in rows:
            s, d, et, w = str(r["src_id"]), str(r["dst_id"]), str(r["edge_type"]), float(r["weight"] or 1.0)
            if (s, d, et) in visited_edges:
                continue
            visited_edges.add((s, d, et))
            rel_w = max(0.2, w * _EDGE_RELIABILITY.get(et, 0.8))
            adj_fwd[s].append((d, rel_w, et))
            adj_rev[d].append((s, rel_w, et))
            # Bidirectional associative diffusion (stronger forward, attenuated reverse)
            adj_fwd[d].append((s, rel_w * 0.55, f"rev:{et}"))
            all_nodes.add(s)
            all_nodes.add(d)
            if s not in frontier:
                next_f.add(s)
            if d not in frontier:
                next_f.add(d)
        frontier = next_f

    # Compute SubgraphRAG Directional Distance Encoding (d_fwd, d_rev) via BFS from seeds
    def _bfs_dist(graph_map: Mapping[str, list[tuple[str, float, str]]]) -> dict[str, int]:
        dist = {s: 0 for s in p0}
        q = deque(p0.keys())
        while q:
            u = q.popleft()
            du = dist[u]
            if du >= 3:
                continue
            for v, _w, _et in graph_map.get(u, ()):
                if v not in dist:
                    dist[v] = du + 1
                    q.append(v)
        return dist

    d_fwd = _bfs_dist(adj_fwd)
    d_rev = _bfs_dist(adj_rev)

    # Sparse Personalized PageRank power iterations: r_{t+1} = alpha * p0 + (1 - alpha) * P^T r_t
    scores = dict(p0)
    for _ in range(max(1, iters)):
        nxt: dict[str, float] = {k: alpha * v for k, v in p0.items()}
        for u, su in scores.items():
            nbrs = adj_fwd.get(u)
            if not nbrs:
                nxt[u] = nxt.get(u, 0.0) + (1.0 - alpha) * su
                continue
            wsum = sum(w for _, w, _ in nbrs)
            for v, w, _ in nbrs:
                nxt[v] = nxt.get(v, 0.0) + (1.0 - alpha) * su * (w / wsum)
        scores = nxt

    # Resolve top PPR nodes that are actual chunks (claims map back to primary_evidence_id!)
    top_ids = [nid for nid, _ in sorted(scores.items(), key=lambda kv: -kv[1])[: max_nodes * 2]]
    found_chunks = index.get_chunks(top_ids)
    # Map any high-PPR claim IDs back to their primary_evidence_id chunk
    missing = [nid for nid in top_ids if nid not in found_chunks]
    if missing:
        ph = ",".join("?" for _ in missing[:80])
        for r in index.db.execute(
            f"SELECT claim_id, primary_evidence_id FROM claims WHERE claim_id IN ({ph})",
            missing[:80],
        ).fetchall():
            cid_p = str(r["primary_evidence_id"])
            scores[cid_p] = scores.get(cid_p, 0.0) + scores.get(str(r["claim_id"]), 0.0) * 0.9
        found_chunks = index.get_chunks(
            [nid for nid, _ in sorted(scores.items(), key=lambda kv: -kv[1])[: max_nodes]]
        )

    ranked: list[dict[str, Any]] = []
    dde_out: dict[str, dict[str, int]] = {}
    for cid, ch in found_chunks.items():
        sc = float(scores.get(cid, 0.0))
        df = d_fwd.get(cid, 4)
        dr = d_rev.get(cid, 4)
        dde_out[cid] = {"d_fwd": df, "d_rev": dr}
        item = dict(ch)
        item["ppr_score"] = round(sc, 6)
        item["d_fwd"] = df
        item["d_rev"] = dr
        item["score"] = round(sc * 100.0 + (0.4 / (1 + min(df, dr))), 4)
        ranked.append(item)

    ranked.sort(key=lambda x: (-x["ppr_score"], min(x["d_fwd"], x["d_rev"]), x["id"]))
    return {
        "ranked_chunks": ranked[:max_nodes],
        "ppr_scores": {c["id"]: c["ppr_score"] for c in ranked[:max_nodes]},
        "dde": dde_out,
        "symbol_seeds": symbol_seed_hits[:8],
        "graph_edges_traversed": len(visited_edges),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 2. PathRAG Flow-Based Relational Path Pruning + U-Shaped Boundary Ordering
# ---------------------------------------------------------------------------

def pathrag_prune_and_order(
    index: ResearchIndex,
    candidate_chunks: Sequence[dict[str, Any]],
    *,
    max_hops: int = 2,
    flow_threshold: float = 0.18,
    max_paths: int = 12,
) -> dict[str, Any]:
    """Extract flow-pruned multi-hop relational paths and apply U-shaped boundary ordering."""
    t0 = time.perf_counter()
    cand_map = {str(c["id"]): c for c in candidate_chunks}
    cand_ids = list(cand_map.keys())
    if not cand_ids:
        return {"ordered_chunks": [], "relational_paths": [], "pruned_redundant_count": 0, "latency_ms": 0.0}

    ph = ",".join("?" for _ in cand_ids[:64])
    edges = index.db.execute(
        f"""
        SELECT src_id, dst_id, edge_type, weight
        FROM edges
        WHERE src_id IN ({ph}) OR dst_id IN ({ph})
        LIMIT 250
        """,
        cand_ids[:64] + cand_ids[:64],
    ).fetchall()

    adj: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for r in edges:
        et = str(r["edge_type"])
        rel = _EDGE_RELIABILITY.get(et, 0.8) * min(1.2, float(r["weight"] or 1.0))
        adj[str(r["src_id"])].append((str(r["dst_id"]), et, rel))

    # Flow-pruned path search from top seed chunks (PathRAG flow conservation + decay)
    paths: list[dict[str, Any]] = []
    seen_path_keys: set[tuple[str, ...]] = set()
    decay = 0.78

    for src in cand_ids[:10]:
        stack: list[tuple[list[str], list[str], float]] = [([src], [], 1.0)]
        while stack:
            nodes_p, etypes_p, flow = stack.pop()
            if len(etypes_p) >= 1:
                pk = tuple(nodes_p)
                if pk not in seen_path_keys:
                    seen_path_keys.add(pk)
                    src_c = cand_map.get(nodes_p[0])
                    dst_c = cand_map.get(nodes_p[-1])
                    paths.append({
                        "nodes": nodes_p,
                        "edge_types": etypes_p,
                        "reliability": round(flow, 4),
                        "summary": " -> ".join(
                            f"{(cand_map.get(nid, {}).get('repo') or nid[:10])}:{cand_map.get(nid, {}).get('section') or nid[:8]}"
                            + (f" --[{etypes_p[i]}]-->" if i < len(etypes_p) else "")
                            for i, nid in enumerate(nodes_p)
                        ),
                        "cross_repo": bool(src_c and dst_c and src_c["repo"] != dst_c["repo"]),
                    })
            if len(etypes_p) >= max_hops:
                continue
            u = nodes_p[-1]
            nbrs = adj.get(u, ())
            if not nbrs:
                continue
            # Flow splits across outgoing edges (normalized by sqrt(degree) so hubs don't drown reliable paths)
            deg_norm = math.sqrt(max(1, len(nbrs)))
            for v, et, rel in nbrs[:8]:
                if v in nodes_p:
                    continue
                next_flow = (flow * rel * decay) / deg_norm
                if next_flow >= flow_threshold:
                    stack.append((nodes_p + [v], etypes_p + [et], next_flow))

    paths.sort(key=lambda p: (-p["reliability"], -int(p["cross_repo"]), len(p["nodes"])))
    top_paths = paths[:max_paths]

    # Boost chunks lying on top pruned relational paths & prune redundant same-source siblings
    path_bonus: dict[str, float] = defaultdict(float)
    for p in top_paths:
        for nid in p["nodes"]:
            path_bonus[nid] += p["reliability"]

    dedup_chunks: list[dict[str, Any]] = []
    seen_source_counts: dict[tuple[str, str], int] = defaultdict(int)
    pruned_redundant = 0
    for ch in sorted(
        candidate_chunks,
        key=lambda c: -(float(c.get("score", 0.0)) + path_bonus.get(str(c["id"]), 0.0) * 6.0),
    ):
        skey = (str(ch["repo"]), str(ch["source"]))
        # Keep at most 2 chunks per identical source file unless it's on a high-reliability path
        if seen_source_counts[skey] >= 2 and path_bonus.get(str(ch["id"]), 0.0) < 0.35:
            pruned_redundant += 1
            continue
        seen_source_counts[skey] += 1
        item = dict(ch)
        item["path_reliability"] = round(path_bonus.get(str(ch["id"]), 0.0), 4)
        dedup_chunks.append(item)

    # U-shaped boundary ordering (PathRAG / Lost-in-the-Middle mitigation):
    # Highest-reliability items at START (even indices: 0, 2, 4...) and END (odd indices: 1, 3, 5... reversed)
    head: list[dict[str, Any]] = []
    tail: list[dict[str, Any]] = []
    for i, ch in enumerate(dedup_chunks):
        if i % 2 == 0:
            head.append(ch)
        else:
            tail.append(ch)
    u_ordered = head + list(reversed(tail))

    return {
        "ordered_chunks": u_ordered,
        "relational_paths": top_paths,
        "pruned_redundant_count": pruned_redundant,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# ---------------------------------------------------------------------------
# 4. Provence / EXIT Context-Aware Span-Preserving Extractive Sentence Pruner
# ---------------------------------------------------------------------------

def extractive_span_prune(
    text: str,
    query: str,
    *,
    keep_ratio: float = 0.55,
    min_chars: int = 240,
) -> dict[str, Any]:
    """Prune low-relevance sentences while preserving continuity & exact visible_char_span."""
    raw = str(text or "")
    if len(raw) <= min_chars or keep_ratio >= 0.99:
        return {
            "pruned_text": raw,
            "visible_char_spans": [[0, len(raw)]],
            "raw_chars": len(raw),
            "pruned_chars": len(raw),
            "compression_ratio": 1.0,
            "sentences_total": 1,
            "sentences_kept": 1,
        }

    # Build exact (start, end, slice) spans for each sentence/block
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for m in _SENT_SPLIT_RE.finditer(raw):
        seg = raw[cursor : m.start()]
        if seg.strip():
            spans.append((cursor, m.start(), seg))
        cursor = m.end()
    if cursor < len(raw) and raw[cursor:].strip():
        spans.append((cursor, len(raw), raw[cursor:]))

    if len(spans) <= 3:
        return {
            "pruned_text": raw,
            "visible_char_spans": [[0, len(raw)]],
            "raw_chars": len(raw),
            "pruned_chars": len(raw),
            "compression_ratio": 1.0,
            "sentences_total": len(spans),
            "sentences_kept": len(spans),
        }

    qterms = set(_query_terms(query))
    scores: list[float] = []
    for idx, (_s, _e, seg) in enumerate(spans):
        stoks = set(_TOK_RE.findall(seg.lower()))
        overlap = len(qterms & stoks)
        metric_hits = len(_METRIC_CUE_RE.findall(seg))
        # Boundary prior (first heading/declaration carries structural context)
        pos_bonus = 0.6 if idx == 0 else 0.0
        sc = overlap * 2.5 + min(3, metric_hits) * 0.65 + pos_bonus
        scores.append(sc)

    # EXIT context-aware neighbor smoothing: reward sentences adjacent to high-signal matches
    smoothed = [
        scores[i] + 0.35 * (scores[i - 1] if i > 0 else 0.0) + 0.35 * (scores[i + 1] if i + 1 < len(scores) else 0.0)
        for i in range(len(scores))
    ]
    k_keep = max(2, min(len(spans), int(math.ceil(len(spans) * keep_ratio))))
    top_idx = sorted(sorted(range(len(spans)), key=lambda i: (-smoothed[i], i))[:k_keep])

    # Merge contiguous selected spans into clean verbatim character intervals!
    merged_spans: list[list[int]] = []
    for i in top_idx:
        s, e, _ = spans[i]
        if merged_spans and s <= merged_spans[-1][1] + 4:
            merged_spans[-1][1] = e
        else:
            merged_spans.append([s, e])

    pruned_pieces = [raw[s:e].strip() for s, e in merged_spans]
    pruned_text = "\n[...]\n".join(p for p in pruned_pieces if p)
    return {
        "pruned_text": pruned_text,
        "visible_char_spans": merged_spans,
        "raw_chars": len(raw),
        "pruned_chars": len(pruned_text),
        "compression_ratio": round(len(pruned_text) / max(1, len(raw)), 4),
        "sentences_total": len(spans),
        "sentences_kept": len(top_idx),
    }


# ---------------------------------------------------------------------------
# 5 & 6. Unified Toggleable Relational Context Packer + Context-Folding
# ---------------------------------------------------------------------------

def run_relational_context_pack(
    index: ResearchIndex,
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int = 4096,
    mode: str = "lexical",
    repo: str | None = None,
    mandatory_ids: Sequence[str] = (),
    protected_ids: Sequence[str] = (),
    prev_block_shas: Sequence[str] = (),
    config: RelationalPackingConfig | None = None,
    repo_rag: RepoRAGLookup | None = None,
    zettel_store: ZettelkastenOverlayStore | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    """Assemble a working-context packet with all 6 toggleable 2025 relational features."""
    t0 = time.perf_counter()
    cfg = config or RelationalPackingConfig()

    # Stage A: Base candidate discovery
    base_hits = retriever.search(query, mode="lexical" if mode == "repo_routed" else mode, limit=28, repo=repo)
    candidates: list[dict[str, Any]] = [dict(h) for h in base_hits]

    # Toggle 1: HippoRAG-2 Sparse PPR + SubgraphRAG DDE
    ppr_meta: dict[str, Any] | None = None
    if cfg.hipporag_ppr:
        ppr_res = hipporag_ppr_expand(
            index,
            candidates,
            query=query,
            repo_rag=repo_rag,
            alpha=cfg.ppr_alpha,
            iters=cfg.ppr_iters,
            max_nodes=36,
        )
        ppr_meta = {
            "graph_edges_traversed": ppr_res["graph_edges_traversed"],
            "symbol_seeds_count": len(ppr_res["symbol_seeds"]),
            "top_ppr_nodes": [
                {
                    "id": c["id"], "repo": c["repo"], "source": c["source"],
                    "ppr_score": c["ppr_score"], "d_fwd": c["d_fwd"], "d_rev": c["d_rev"],
                }
                for c in ppr_res["ranked_chunks"][:8]
            ],
            "latency_ms": ppr_res["latency_ms"],
        }
        # Merge PPR candidates with base hits
        by_id = {str(c["id"]): c for c in candidates}
        for pc in ppr_res["ranked_chunks"]:
            cid = str(pc["id"])
            if cid in by_id:
                by_id[cid]["ppr_score"] = pc["ppr_score"]
                by_id[cid]["d_fwd"] = pc["d_fwd"]
                by_id[cid]["d_rev"] = pc["d_rev"]
                by_id[cid]["score"] = round(float(by_id[cid].get("score", 0.0)) + pc["ppr_score"] * 40.0, 4)
            else:
                by_id[cid] = pc
        candidates = sorted(by_id.values(), key=lambda c: -float(c.get("score", 0.0)))

    # Toggle 2: PathRAG Flow-Based Path Pruning + U-Shaped Boundary Ordering
    path_meta: dict[str, Any] | None = None
    if cfg.pathrag_pruning:
        pr = pathrag_prune_and_order(
            index,
            candidates,
            max_hops=cfg.path_max_hops,
            flow_threshold=cfg.path_flow_threshold,
        )
        candidates = pr["ordered_chunks"]
        path_meta = {
            "paths_count": len(pr["relational_paths"]),
            "pruned_redundant_count": pr["pruned_redundant_count"],
            "relational_paths": pr["relational_paths"],
            "latency_ms": pr["latency_ms"],
        }

    # Toggle 3: Bi-Temporal Zettelkasten Notes
    zettel_notes: list[dict[str, Any]] = []
    if cfg.bitemporal_zettelkasten and zettel_store is not None:
        zettel_notes = zettel_store.query_notes(
            query, repo=repo, as_of_ts=cfg.as_of_ts, include_invalidated=True, limit=6
        )

    # Fetch explicit mandatory & protected chunks
    mand_set = set(str(x) for x in mandatory_ids)
    prot_set = set(str(x) for x in protected_ids) - mand_set
    pinned_lookup = index.get_chunks(list(mand_set | prot_set))

    mand_chunks = [dict(pinned_lookup[cid]) for cid in mandatory_ids if cid in pinned_lookup]
    prot_chunks = [dict(pinned_lookup[cid]) for cid in protected_ids if cid in pinned_lookup and cid not in mand_set]
    repl_chunks = [c for c in candidates if str(c["id"]) not in mand_set and str(c["id"]) not in prot_set]

    # Toggle 6: CacheBlend / Block-Attention Canonical SHA-256 Prefix Ordering
    if cfg.canonical_kv_blocks:
        mand_chunks.sort(key=lambda c: str(c.get("content_sha256") or c["id"]))
        prot_chunks.sort(key=lambda c: str(c.get("content_sha256") or c["id"]))

    # Pack within exact rendered Bonsai token budget
    preamble_tok = int(counter.count(UNTRUSTED_EVIDENCE_PREAMBLE))
    used_tokens = preamble_tok
    blocks: list[dict[str, Any]] = [{
        "block_id": "preamble",
        "tier": "system_preamble",
        "content_sha256": digest(UNTRUSTED_EVIDENCE_PREAMBLE)[:16],
        "start_token": 0,
        "end_token": preamble_tok,
        "tokens": preamble_tok,
    }]
    rendered_parts: list[str] = [UNTRUSTED_EVIDENCE_PREAMBLE]
    selected_ids: list[str] = []
    visible_spans: dict[str, list[list[int]]] = {}
    pruning_stats = {"raw_tokens": 0, "pruned_tokens": 0, "chunks_pruned": 0}

    # Include compact Zettelkasten synthesis block (after mandatory/protected prefix if canonical KV is ON)
    zettel_block_str = ""
    if zettel_notes:
        z_lines = ["<zettelkasten_bitemporal_memory>"]
        for zn in zettel_notes:
            validity = "ACTIVE" if zn["invalid_at"] is None else f"SUPERSEDED_BY:{zn['superseded_by_note_id']}"
            z_lines.append(f"- [{zn['note_id']} | {zn['repo']} | {validity}] {zn['title']}: {zn['body'][:260]}")
        z_lines.append("</zettelkasten_bitemporal_memory>")
        zettel_block_str = "\n".join(z_lines)

    # Also include PathRAG relational path header when enabled
    path_block_str = ""
    if path_meta and path_meta["relational_paths"]:
        p_lines = ["<pathrag_relational_chains>"]
        for rp in path_meta["relational_paths"][:8]:
            p_lines.append(f"- (rel={rp['reliability']}) {rp['summary']}")
        p_lines.append("</pathrag_relational_chains>")
        path_block_str = "\n".join(p_lines)

    def _try_append_chunk(ch: dict[str, Any], tier: str) -> bool:
        nonlocal used_tokens
        cid = str(ch["id"])
        raw_text = str(ch["text"])
        raw_tok = int(ch.get("bonsai_tokens") or counter.count(raw_text))
        eff_chunk = dict(ch)
        spans = [[0, len(raw_text)]]

        # Toggle 4: Provence/EXIT extractive span pruning (applied to replaceable chunks!)
        if cfg.extractive_pruning and tier == "replaceable":
            prn = extractive_span_prune(raw_text, query, keep_ratio=cfg.prune_keep_ratio)
            eff_chunk["text"] = prn["pruned_text"]
            spans = prn["visible_char_spans"]
            pruned_tok = int(counter.count(prn["pruned_text"]))
            pruning_stats["raw_tokens"] += raw_tok
            pruning_stats["pruned_tokens"] += pruned_tok
            if pruned_tok < raw_tok:
                pruning_stats["chunks_pruned"] += 1

        env = wrap_untrusted_evidence(eff_chunk)
        env_tok = int(counter.count(env))
        if used_tokens + env_tok > budget_tokens and tier == "replaceable":
            return False
        if used_tokens + env_tok > budget_tokens and selected_ids:
            return False
        start_t = used_tokens
        used_tokens += env_tok
        rendered_parts.append(env)
        selected_ids.append(cid)
        visible_spans[cid] = spans
        blocks.append({
            "block_id": cid,
            "tier": tier,
            "repo": ch["repo"],
            "source": ch["source"],
            "content_sha256": str(ch.get("content_sha256") or "")[:16],
            "start_token": start_t,
            "end_token": used_tokens,
            "tokens": env_tok,
        })
        return True

    for ch in mand_chunks:
        _try_append_chunk(ch, "mandatory")
    for ch in prot_chunks:
        _try_append_chunk(ch, "protected")

    # Insert Zettelkasten & PathRAG structural headers cleanly after immutable prefix blocks
    for blk_id, blk_txt in (("zettelkasten", zettel_block_str), ("pathrag_chains", path_block_str)):
        if not blk_txt:
            continue
        bt = int(counter.count(blk_txt))
        if used_tokens + bt <= budget_tokens:
            blocks.append({
                "block_id": blk_id,
                "tier": "relational_header",
                "content_sha256": digest(blk_txt)[:16],
                "start_token": used_tokens,
                "end_token": used_tokens + bt,
                "tokens": bt,
            })
            used_tokens += bt
            rendered_parts.append(blk_txt)

    for ch in repl_chunks:
        if used_tokens >= budget_tokens - 64:
            break
        _try_append_chunk(ch, "replaceable")

    # Toggle 5: Context-Folding compact working brief (FoldGRPO / ReSum style)
    folded_branch: dict[str, Any] | None = None
    if cfg.context_folding:
        folded_branch = fold_investigation_context(
            index,
            counter,
            query=query,
            selected_chunks=[c for c in (mand_chunks + prot_chunks + repl_chunks) if str(c["id"]) in set(selected_ids)],
            visible_spans=visible_spans,
            relational_paths=(path_meta["relational_paths"] if path_meta else []),
            zettel_notes=zettel_notes,
            zettel_store=zettel_store,
            session_id=session_id,
        )

    # CacheBlend KV prefix survival estimate against previous turn's block hashes
    cur_shas = [b["content_sha256"] for b in blocks]
    lcp_blocks = 0
    for a, b in zip(prev_block_shas, cur_shas):
        if a == b:
            lcp_blocks += 1
        else:
            break
    kv_receipt = {
        "canonical_ordering_enabled": cfg.canonical_kv_blocks,
        "blocks_count": len(blocks),
        "total_tokens": used_tokens,
        "prefix_blocks_reused": lcp_blocks,
        "prefix_reuse_ratio": round(lcp_blocks / max(1, len(prev_block_shas)), 4) if prev_block_shas else 0.0,
        "blocks": blocks,
    }

    saved_pct = 0.0
    if pruning_stats["raw_tokens"] > 0:
        saved_pct = round(100.0 * (1.0 - pruning_stats["pruned_tokens"] / pruning_stats["raw_tokens"]), 1)
    pruning_stats["tokens_saved_pct"] = saved_pct

    return {
        "snapshot": index.snapshot,
        "query": query,
        "budget_tokens": budget_tokens,
        "rendered_total_tokens": used_tokens,
        "active_toggles": cfg.active_flags(),
        "toggles": asdict(cfg),
        "selected_ids": selected_ids,
        "selected_count": len(selected_ids),
        "visible_spans": visible_spans,
        "packet_text": "\n\n".join(rendered_parts),
        "hipporag_ppr": ppr_meta,
        "pathrag": path_meta,
        "bitemporal_zettelkasten": {
            "enabled": cfg.bitemporal_zettelkasten,
            "as_of_ts": cfg.as_of_ts,
            "notes_count": len(zettel_notes),
            "notes": zettel_notes,
        },
        "extractive_pruning": pruning_stats,
        "folded_branch": folded_branch,
        "kv_block_receipt": kv_receipt,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def fold_investigation_context(
    index: ResearchIndex,
    counter: TokenCounter,
    *,
    query: str,
    selected_chunks: Sequence[dict[str, Any]],
    visible_spans: Mapping[str, list[list[int]]] | None = None,
    relational_paths: Sequence[dict[str, Any]] = (),
    zettel_notes: Sequence[dict[str, Any]] = (),
    zettel_store: ZettelkastenOverlayStore | None = None,
    session_id: str = "",
) -> dict[str, Any]:
    """Fold a multi-chunk sub-trajectory into a compact, citation-pinned working brief."""
    raw_scanned_tok = sum(int(c.get("bonsai_tokens") or counter.count(str(c["text"]))) for c in selected_chunks)
    lines: list[str] = [f"## Folded Sub-Trajectory Brief: {query}"]

    # Key evidence citations (1-2 highest-signal sentences per chunk with exact chunk ID!)
    pinned_ids: list[str] = []
    for ch in selected_chunks[:10]:
        cid = str(ch["id"])
        pinned_ids.append(cid)
        prn = extractive_span_prune(str(ch["text"]), query, keep_ratio=0.28, min_chars=120)
        snip = re.sub(r"\s+", " ", prn["pruned_text"]).strip()[:220]
        sup_tag = " [SUPERSEDED]" if ch.get("is_superseded") else ""
        lines.append(f"- [{cid[:12]} | {ch['repo']}:{ch['source']}{sup_tag}] {snip}")

    if relational_paths:
        lines.append("### Verified Relational Paths")
        for rp in relational_paths[:5]:
            lines.append(f"- (rel={rp['reliability']}) {rp['summary']}")

    if zettel_notes:
        lines.append("### Active Bi-Temporal Zettelkasten State")
        for zn in zettel_notes[:4]:
            lines.append(f"- [{zn['note_id']} | {zn['status']}] {zn['title']}: {zn['body'][:160]}")

    folded_brief = "\n".join(lines)
    folded_tok = int(counter.count(folded_brief))
    ratio = round(raw_scanned_tok / max(1, folded_tok), 2) if raw_scanned_tok > 0 else 1.0

    branch = {
        "session_id": session_id,
        "snapshot": index.snapshot,
        "query": query,
        "folded_brief": folded_brief,
        "pinned_chunk_ids": pinned_ids,
        "visible_spans": dict(visible_spans or {}),
        "relational_paths": list(relational_paths[:8]),
        "raw_tokens_scanned": raw_scanned_tok,
        "folded_tokens": folded_tok,
        "compression_factor": ratio,
    }
    if zettel_store is not None:
        branch = zettel_store.save_folded_branch(branch)
    return branch
