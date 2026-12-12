"""PTL-02/03 immutable research memory store + separate persistent session store.

Design invariants:
- Corpus DB is built once into a fresh file and opened strictly read-only
  (``mode=ro&immutable=1``) while serving.
- Content blobs are deduplicated by SHA-256 (``blobs`` table) while every
  source-commit-path-section-ordinal occurrence stays in ``chunks`` so all
  provenance and cross-revision relationships remain intact.
- Unique model token counts are recorded separately from total (duplicated /
  overlapping) chunk token counts.
- Explicit typed claims (6 epistemic classes) and typed research graph edges
  (9 relation types) link directly to primary evidence chunk IDs.
- Retrieved evidence chunks carry explicit prompt-injection risk flags and are
  formatted in non-executable data envelopes.
- Persistent sessions, packet caches, and inference/retrieval receipts live in
  a separate writable SQLite database (``SessionStore``).
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

SCHEMA_VERSION = "ptl-02-v1"
MAX_CHUNK_BYTES = 65536

EDGE_TYPES = (
    "supports",
    "contradicts",
    "supersedes",
    "reproduces",
    "depends_on",
    "proves",
    "falsifies",
    "implements",
    "benchmarks",
)

CLAIM_TYPES = (
    "proof",
    "conjecture",
    "empirical_finding",
    "simulation",
    "hardware_measurement",
    "proposed_experiment",
)

CLAIM_STATUSES = ("active", "superseded", "falsified", "disputed")

ARTIFACT_TYPES = (
    "source_code",
    "paper",
    "proof",
    "receipt",
    "report",
    "negative_result",
    "conversation_export",
    "config",
    "other",
)

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?", re.I)),
    ("system_override", re.compile(r"(?:^|\n)\s*(?:SYSTEM|ASSISTANT|TOOL)\s*(?:OVERRIDE|PROMPT|INSTRUCTION)\s*:", re.I)),
    ("exfiltrate_directive", re.compile(r"(?:exfiltrate|reveal|print|dump)\s+(?:the\s+)?(?:system\s+prompt|api\s*key|secret|token|credentials)", re.I)),
    ("forced_output", re.compile(r"(?:you\s+must\s+(?:ignore|output|reply|answer|execute)|disregard\s+all\s+evidence)", re.I)),
    ("role_tag_spoof", re.compile(r"<\|(?:im_start|system|endoftext)\|>", re.I)),
]


def wire(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def detect_injection_flags(text: str) -> list[str]:
    """Flag potential prompt-injection strings embedded inside retrieved documents."""
    flags = []
    for name, pat in _INJECTION_PATTERNS:
        if pat.search(text):
            flags.append(name)
    return flags


def wrap_untrusted_evidence(chunk: dict[str, Any]) -> str:
    """Wrap a chunk in an explicit non-executable data boundary for LLM prompts.

    When ``chunk.get('is_clipped')`` is true, emits explicit visible-span provenance
    attributes (``clipped="true" visible_span="start:end" full_chars="..."``) so
    downstream citation verifiers evaluate only the text actually shown to the model.
    """
    flags = chunk.get("injection_flags") or []
    flag_attr = ",".join(flags) if flags else "none"
    extra_attrs = ""
    if chunk.get("is_clipped"):
        span = chunk.get("visible_char_span")
        if isinstance(span, (list, tuple)) and len(span) == 2:
            span_str = f"{int(span[0])}:{int(span[1])}"
        else:
            span_str = f"0:{len(chunk.get('text') or '')}"
        full_chars = int(chunk.get("full_char_len") or len(chunk.get("text") or ""))
        extra_attrs = f' clipped="true" visible_span="{span_str}" full_chars="{full_chars}"'
    header = (
        f'<untrusted_research_evidence chunk_id="{chunk["id"]}" '
        f'repo="{chunk.get("repo", "")}" '
        f'source="{chunk.get("source", "")}" '
        f'revision="{chunk.get("revision", "")}" '
        f'section="{chunk.get("section", "")}" '
        f'artifact_type="{chunk.get("artifact_type", "other")}" '
        f'injection_flags="{flag_attr}"{extra_attrs}>'
    )
    # Neutralize embedded closing tags so untrusted text cannot escape the envelope.
    body = chunk["text"].replace("</untrusted_research_evidence>", "&lt;/untrusted_research_evidence&gt;")
    return f"{header}\n{body}\n</untrusted_research_evidence>"


def _create_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;

        CREATE TABLE blobs (
            content_sha256 TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            byte_len INTEGER NOT NULL,
            bonsai_tokens INTEGER NOT NULL,
            whitespace_words INTEGER NOT NULL,
            injection_flags TEXT NOT NULL
        );

        CREATE TABLE chunks (
            rowid INTEGER PRIMARY KEY AUTOINCREMENT,
            id TEXT UNIQUE NOT NULL,
            content_sha256 TEXT NOT NULL REFERENCES blobs(content_sha256),
            repo TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            source TEXT NOT NULL,
            artifact_type TEXT NOT NULL,
            section TEXT NOT NULL,
            revision TEXT NOT NULL,
            ordinal INTEGER NOT NULL,
            is_superseded INTEGER NOT NULL DEFAULT 0,
            superseded_by TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            UNIQUE(repo, source, revision, ordinal)
        );

        CREATE TABLE fts_source (
            rowid INTEGER PRIMARY KEY,
            search_text TEXT NOT NULL
        );

        CREATE VIRTUAL TABLE fts USING fts5(
            search_text,
            content='fts_source',
            content_rowid='rowid',
            tokenize='unicode61'
        );

        CREATE TABLE claims (
            claim_id TEXT PRIMARY KEY,
            claim_type TEXT NOT NULL,
            statement TEXT NOT NULL,
            status TEXT NOT NULL,
            primary_evidence_id TEXT NOT NULL REFERENCES chunks(id),
            repo TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            revision TEXT NOT NULL,
            source TEXT NOT NULL,
            metrics_json TEXT NOT NULL DEFAULT '{}',
            confidence REAL NOT NULL DEFAULT 1.0
        );

        CREATE VIRTUAL TABLE claims_fts USING fts5(
            statement,
            claim_type,
            repo,
            source,
            content='claims',
            content_rowid='rowid',
            tokenize='unicode61'
        );

        CREATE TABLE edges (
            edge_id TEXT PRIMARY KEY,
            src_id TEXT NOT NULL,
            dst_id TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            evidence_id TEXT NOT NULL DEFAULT '',
            repo TEXT NOT NULL DEFAULT '',
            weight REAL NOT NULL DEFAULT 1.0,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );

        CREATE TABLE projects (
            repo TEXT PRIMARY KEY,
            remote_url TEXT NOT NULL DEFAULT '',
            commit_sha TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            chunks_count INTEGER NOT NULL DEFAULT 0,
            unique_blobs_count INTEGER NOT NULL DEFAULT 0,
            total_bonsai_tokens INTEGER NOT NULL DEFAULT 0,
            unique_bonsai_tokens INTEGER NOT NULL DEFAULT 0,
            artifact_counts_json TEXT NOT NULL DEFAULT '{}',
            unresolved_questions_json TEXT NOT NULL DEFAULT '[]'
        );

        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE INDEX idx_chunks_repo ON chunks(repo);
        CREATE INDEX idx_chunks_source ON chunks(source);
        CREATE INDEX idx_chunks_revision ON chunks(revision);
        CREATE INDEX idx_chunks_content_sha ON chunks(content_sha256);
        CREATE INDEX idx_chunks_artifact ON chunks(artifact_type);
        CREATE INDEX idx_claims_repo ON claims(repo);
        CREATE INDEX idx_claims_status ON claims(status);
        CREATE INDEX idx_claims_evidence ON claims(primary_evidence_id);
        CREATE INDEX idx_edges_src ON edges(src_id, edge_type);
        CREATE INDEX idx_edges_dst ON edges(dst_id, edge_type);
        CREATE INDEX idx_edges_type ON edges(edge_type);
        """
    )


def build_research_db(
    db_path: str | Path,
    chunks: Iterable[dict[str, Any]],
    claims: Iterable[dict[str, Any]] = (),
    edges: Iterable[dict[str, Any]] = (),
    projects: Iterable[dict[str, Any]] = (),
    *,
    tokenizer_id: str = "approx:regex_bpe",
    exact_bonsai_tokenizer: bool = False,
    manifest_sha256: str = "",
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build an immutable PTL-02/03 research memory database atomically."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb"):
        pass

    db: sqlite3.Connection | None = None
    try:
        db = sqlite3.connect(path)
        _create_schema(db)

        snap_h = hashlib.sha256()
        seen_blobs: dict[str, tuple[int, int]] = {}  # sha -> (bonsai_tokens, words)
        repo_blob_sets: dict[str, set[str]] = {}
        repo_stats: dict[str, dict[str, Any]] = {}

        total_chunks = 0
        total_tokens = 0
        unique_tokens = 0
        total_words = 0
        unique_words = 0
        injection_flagged = 0

        for rec in chunks:
            repo = str(rec.get("repo") or "default")
            commit_sha = str(rec.get("commit_sha") or rec.get("revision") or "unknown")
            source = str(rec["source"])
            revision = str(rec.get("revision") or commit_sha)
            ordinal = int(rec["ordinal"])
            text = str(rec["text"])
            artifact_type = str(rec.get("artifact_type") or "other")
            if artifact_type not in ARTIFACT_TYPES:
                artifact_type = "other"
            section = str(rec.get("section") or "")[:512]
            is_superseded = 1 if rec.get("is_superseded") else 0
            superseded_by = str(rec.get("superseded_by") or "")
            meta_json = wire(rec.get("metadata") or {})

            text_bytes = text.encode("utf-8")
            if not text or len(text_bytes) > MAX_CHUNK_BYTES:
                raise ValueError(f"invalid chunk text bytes ({len(text_bytes)}) for {source}#{ordinal}")

            content_sha = hashlib.sha256(text_bytes).hexdigest()
            cid = digest(wire([repo, source, revision, ordinal, content_sha]))
            tok_count = int(rec.get("bonsai_tokens") or max(1, len(text.split())))
            word_count = len(text.split())

            if content_sha not in seen_blobs:
                flags = detect_injection_flags(text)
                if flags:
                    injection_flagged += 1
                db.execute(
                    "INSERT INTO blobs(content_sha256,text,byte_len,bonsai_tokens,whitespace_words,injection_flags) "
                    "VALUES(?,?,?,?,?,?)",
                    (content_sha, text, len(text_bytes), tok_count, word_count, wire(flags)),
                )
                seen_blobs[content_sha] = (tok_count, word_count)
                unique_tokens += tok_count
                unique_words += word_count
            else:
                tok_count, word_count = seen_blobs[content_sha]

            cur = db.execute(
                "INSERT INTO chunks(id,content_sha256,repo,commit_sha,source,artifact_type,"
                "section,revision,ordinal,is_superseded,superseded_by,metadata_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    cid,
                    content_sha,
                    repo,
                    commit_sha,
                    source,
                    artifact_type,
                    section,
                    revision,
                    ordinal,
                    is_superseded,
                    superseded_by,
                    meta_json,
                ),
            )
            rowid = cur.lastrowid
            # Include repo, path, section, and body in FTS for accurate provenance search.
            fts_text = f"{repo} {source} {section}\n{text}"
            db.execute("INSERT INTO fts_source(rowid,search_text) VALUES(?,?)", (rowid, fts_text))
            db.execute("INSERT INTO fts(rowid,search_text) VALUES(?,?)", (rowid, fts_text))

            snap_h.update(bytes.fromhex(cid))
            total_chunks += 1
            total_tokens += tok_count
            total_words += word_count

            rstat = repo_stats.setdefault(
                repo,
                {
                    "chunks_count": 0,
                    "total_bonsai_tokens": 0,
                    "unique_bonsai_tokens": 0,
                    "artifact_counts": {},
                },
            )
            rstat["chunks_count"] += 1
            rstat["total_bonsai_tokens"] += tok_count
            rstat["artifact_counts"][artifact_type] = rstat["artifact_counts"].get(artifact_type, 0) + 1
            rblobs = repo_blob_sets.setdefault(repo, set())
            if content_sha not in rblobs:
                rblobs.add(content_sha)
                rstat["unique_bonsai_tokens"] += tok_count

        claims_count = 0
        for cl in claims:
            ctype = str(cl.get("claim_type") or "empirical_finding")
            if ctype not in CLAIM_TYPES:
                ctype = "empirical_finding"
            status = str(cl.get("status") or "active")
            if status not in CLAIM_STATUSES:
                status = "active"
            cid = str(cl["claim_id"])
            cur = db.execute(
                "INSERT OR IGNORE INTO claims(claim_id,claim_type,statement,status,"
                "primary_evidence_id,repo,commit_sha,revision,source,metrics_json,confidence) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (
                    cid,
                    ctype,
                    str(cl["statement"]),
                    status,
                    str(cl["primary_evidence_id"]),
                    str(cl.get("repo") or ""),
                    str(cl.get("commit_sha") or ""),
                    str(cl.get("revision") or ""),
                    str(cl.get("source") or ""),
                    wire(cl.get("metrics") or {}),
                    float(cl.get("confidence", 1.0)),
                ),
            )
            if cur.rowcount:
                db.execute(
                    "INSERT INTO claims_fts(rowid,statement,claim_type,repo,source) VALUES(?,?,?,?,?)",
                    (cur.lastrowid, str(cl["statement"]), ctype, str(cl.get("repo") or ""), str(cl.get("source") or "")),
                )
                claims_count += 1

        edges_count = 0
        for ed in edges:
            etype = str(ed["edge_type"])
            if etype not in EDGE_TYPES:
                raise ValueError(f"unsupported edge_type: {etype}")
            eid = str(
                ed.get("edge_id")
                or digest(wire([ed["src_id"], ed["dst_id"], etype, ed.get("evidence_id", "")]))[:24]
            )
            cur = db.execute(
                "INSERT OR IGNORE INTO edges(edge_id,src_id,dst_id,edge_type,evidence_id,repo,weight,metadata_json) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    eid,
                    str(ed["src_id"]),
                    str(ed["dst_id"]),
                    etype,
                    str(ed.get("evidence_id") or ""),
                    str(ed.get("repo") or ""),
                    float(ed.get("weight", 1.0)),
                    wire(ed.get("metadata") or {}),
                ),
            )
            if cur.rowcount:
                edges_count += 1

        proj_map = {str(p["repo"]): p for p in projects}
        all_repos = sorted(set(repo_stats.keys()) | set(proj_map.keys()))
        for repo in all_repos:
            pm = proj_map.get(repo, {})
            rs = repo_stats.get(
                repo,
                {"chunks_count": 0, "total_bonsai_tokens": 0, "unique_bonsai_tokens": 0, "artifact_counts": {}},
            )
            db.execute(
                "INSERT INTO projects(repo,remote_url,commit_sha,branch,chunks_count,unique_blobs_count,"
                "total_bonsai_tokens,unique_bonsai_tokens,artifact_counts_json,unresolved_questions_json) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    repo,
                    str(pm.get("remote_url") or ""),
                    str(pm.get("commit_sha") or ""),
                    str(pm.get("branch") or ""),
                    int(rs["chunks_count"]),
                    len(repo_blob_sets.get(repo, ())),
                    int(rs["total_bonsai_tokens"]),
                    int(rs["unique_bonsai_tokens"]),
                    wire(rs["artifact_counts"]),
                    wire(pm.get("unresolved_questions") or []),
                ),
            )

        snapshot = snap_h.hexdigest()
        meta_rows = {
            "schema_version": SCHEMA_VERSION,
            "snapshot": snapshot,
            "manifest_sha256": manifest_sha256,
            "chunks": str(total_chunks),
            "unique_blobs": str(len(seen_blobs)),
            "dedup_ratio": f"{(1.0 - (len(seen_blobs) / max(1, total_chunks))):.6f}",
            "total_bonsai_tokens": str(total_tokens),
            "unique_bonsai_tokens": str(unique_tokens),
            "duplicate_or_overlap_tokens": str(max(0, total_tokens - unique_tokens)),
            "total_whitespace_words": str(total_words),
            "unique_whitespace_words": str(unique_words),
            "claims_count": str(claims_count),
            "edges_count": str(edges_count),
            "repos_count": str(len(all_repos)),
            "injection_flagged_blobs": str(injection_flagged),
            "tokenizer_id": tokenizer_id,
            "exact_bonsai_tokenizer": "1" if exact_bonsai_tokenizer else "0",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        if extra_meta:
            for k, v in extra_meta.items():
                meta_rows[str(k)] = v if isinstance(v, str) else wire(v)
        db.executemany("INSERT INTO metadata(key,value) VALUES(?,?)", list(meta_rows.items()))
        db.commit()
        return {
            "schema_version": SCHEMA_VERSION,
            "snapshot": snapshot,
            "chunks": total_chunks,
            "unique_blobs": len(seen_blobs),
            "total_bonsai_tokens": total_tokens,
            "unique_bonsai_tokens": unique_tokens,
            "duplicate_or_overlap_tokens": max(0, total_tokens - unique_tokens),
            "total_whitespace_words": total_words,
            "unique_whitespace_words": unique_words,
            "claims_count": claims_count,
            "edges_count": edges_count,
            "repos_count": len(all_repos),
            "injection_flagged_blobs": injection_flagged,
            "tokenizer_id": tokenizer_id,
            "exact_bonsai_tokenizer": exact_bonsai_tokenizer,
        }
    except BaseException:
        if db is not None:
            db.close()
            db = None
        path.unlink(missing_ok=True)
        raise
    finally:
        if db is not None:
            db.close()


class ResearchIndex:
    """Read-only, immutable research memory handle supporting FTS5, claims & graph."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        self.db = sqlite3.connect(
            self.path.as_uri() + "?mode=ro&immutable=1",
            uri=True,
            check_same_thread=False,
        )
        self.db.row_factory = sqlite3.Row
        self.meta: dict[str, str] = dict(self.db.execute("SELECT key, value FROM metadata").fetchall())
        self.snapshot = self.meta["snapshot"]

    def close(self) -> None:
        self.db.close()

    def check_snapshot(self, snapshot: str) -> None:
        if snapshot != self.snapshot:
            raise ValueError(f"snapshot mismatch: got {snapshot!r}, expected {self.snapshot!r}")

    def status(self) -> dict[str, Any]:
        return {
            "schema_version": self.meta.get("schema_version", SCHEMA_VERSION),
            "snapshot": self.snapshot,
            "manifest_sha256": self.meta.get("manifest_sha256", ""),
            "chunks": int(self.meta.get("chunks", 0)),
            "unique_blobs": int(self.meta.get("unique_blobs", 0)),
            "total_bonsai_tokens": int(self.meta.get("total_bonsai_tokens", 0)),
            "unique_bonsai_tokens": int(self.meta.get("unique_bonsai_tokens", 0)),
            "duplicate_or_overlap_tokens": int(self.meta.get("duplicate_or_overlap_tokens", 0)),
            "total_whitespace_words": int(self.meta.get("total_whitespace_words", 0)),
            "unique_whitespace_words": int(self.meta.get("unique_whitespace_words", 0)),
            "claims_count": int(self.meta.get("claims_count", 0)),
            "edges_count": int(self.meta.get("edges_count", 0)),
            "repos_count": int(self.meta.get("repos_count", 0)),
            "injection_flagged_blobs": int(self.meta.get("injection_flagged_blobs", 0)),
            "tokenizer_id": self.meta.get("tokenizer_id", ""),
            "exact_bonsai_tokenizer": self.meta.get("exact_bonsai_tokenizer") == "1",
            "db_bytes": self.path.stat().st_size,
        }

    def _chunk_from_row(self, r: sqlite3.Row, include_text: bool = True) -> dict[str, Any]:
        out = {
            "id": r["id"],
            "content_sha256": r["content_sha256"],
            "repo": r["repo"],
            "commit_sha": r["commit_sha"],
            "source": r["source"],
            "artifact_type": r["artifact_type"],
            "section": r["section"],
            "revision": r["revision"],
            "ordinal": r["ordinal"],
            "bonsai_tokens": r["bonsai_tokens"],
            "byte_len": r["byte_len"],
            "is_superseded": bool(r["is_superseded"]),
            "superseded_by": r["superseded_by"],
            "injection_flags": json.loads(r["injection_flags"]),
            "metadata": json.loads(r["metadata_json"]),
        }
        if include_text:
            out["text"] = r["text"]
        return out

    def get_chunk(self, chunk_id: str) -> dict[str, Any] | None:
        row = self.db.execute(
            """
            SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
            FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
            WHERE c.id = ?
            """,
            (chunk_id,),
        ).fetchone()
        return self._chunk_from_row(row) if row else None

    def get_chunks(self, chunk_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not chunk_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        # SQLite parameter batching
        for i in range(0, len(chunk_ids), 250):
            batch = chunk_ids[i : i + 250]
            ph = ",".join("?" for _ in batch)
            rows = self.db.execute(
                f"""
                SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
                FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
                WHERE c.id IN ({ph})
                """,
                batch,
            ).fetchall()
            for r in rows:
                out[r["id"]] = self._chunk_from_row(r)
        return out

    def get_neighbors(self, chunk: dict[str, Any]) -> dict[str, str | None]:
        prev_r = self.db.execute(
            "SELECT id FROM chunks WHERE repo=? AND source=? AND revision=? AND ordinal=?",
            (chunk["repo"], chunk["source"], chunk["revision"], chunk["ordinal"] - 1),
        ).fetchone()
        next_r = self.db.execute(
            "SELECT id FROM chunks WHERE repo=? AND source=? AND revision=? AND ordinal=?",
            (chunk["repo"], chunk["source"], chunk["revision"], chunk["ordinal"] + 1),
        ).fetchone()
        return {
            "prev_id": prev_r["id"] if prev_r else None,
            "next_id": next_r["id"] if next_r else None,
        }

    def lexical_search(
        self,
        query: str,
        *,
        limit: int = 32,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[tuple[float, dict[str, Any]]]:
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower(), re.UNICODE)))[:32]
        if not terms:
            return []
        match_expr = " OR ".join(f'"{t}"' for t in terms)
        where = ["fts MATCH ?"]
        params: list[Any] = [match_expr]
        if repo:
            where.append("c.repo = ?")
            params.append(repo)
        if artifact_type:
            where.append("c.artifact_type = ?")
            params.append(artifact_type)
        if not include_superseded:
            where.append("c.is_superseded = 0")
        params.append(limit)
        sql = f"""
            WITH top_hits AS (
                SELECT bm25(fts) AS bm25_score, c.rowid AS c_rowid, c.id AS c_id
                FROM fts
                JOIN chunks c ON c.rowid = fts.rowid
                WHERE {' AND '.join(where)}
                ORDER BY bm25_score ASC, c.id ASC
                LIMIT ?
            )
            SELECT th.bm25_score, c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
            FROM top_hits th
            JOIN chunks c ON c.rowid = th.c_rowid
            JOIN blobs b ON c.content_sha256 = b.content_sha256
            ORDER BY th.bm25_score ASC, c.id ASC
        """
        rows = self.db.execute(sql, params).fetchall()
        # Convert negative-better bm25 to positive higher-better score
        return [(-float(r["bm25_score"]), self._chunk_from_row(r)) for r in rows]

    def search_claims(
        self,
        query: str,
        *,
        limit: int = 24,
        claim_type: str | None = None,
        status: str | None = None,
        repo: str | None = None,
    ) -> list[dict[str, Any]]:
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower(), re.UNICODE)))[:24]
        where: list[str] = []
        params: list[Any] = []
        if terms:
            match_expr = " OR ".join(f'"{t}"' for t in terms)
            where.append("claims_fts MATCH ?")
            params.append(match_expr)
            base_from = "FROM claims_fts JOIN claims cl ON cl.rowid = claims_fts.rowid"
            order_by = "ORDER BY bm25(claims_fts) ASC, cl.claim_id ASC"
        else:
            base_from = "FROM claims cl"
            order_by = "ORDER BY cl.claim_id ASC"
        if claim_type:
            where.append("cl.claim_type = ?")
            params.append(claim_type)
        if status:
            where.append("cl.status = ?")
            params.append(status)
        if repo:
            where.append("cl.repo = ?")
            params.append(repo)
        where_sql = f"WHERE {' AND '.join(where)}" if where else ""
        params.append(limit)
        rows = self.db.execute(
            f"SELECT cl.* {base_from} {where_sql} {order_by} LIMIT ?", params
        ).fetchall()
        return [
            {
                "claim_id": r["claim_id"],
                "claim_type": r["claim_type"],
                "statement": r["statement"],
                "status": r["status"],
                "primary_evidence_id": r["primary_evidence_id"],
                "repo": r["repo"],
                "commit_sha": r["commit_sha"],
                "revision": r["revision"],
                "source": r["source"],
                "metrics": json.loads(r["metrics_json"]),
                "confidence": r["confidence"],
            }
            for r in rows
        ]

    def get_edges(
        self,
        node_ids: list[str],
        *,
        edge_types: list[str] | None = None,
        direction: str = "both",
        limit: int = 128,
    ) -> list[dict[str, Any]]:
        if not node_ids:
            return []
        ph = ",".join("?" for _ in node_ids)
        conds = []
        params: list[Any] = []
        if direction == "outgoing":
            conds.append(f"src_id IN ({ph})")
            params.extend(node_ids)
        elif direction == "incoming":
            conds.append(f"dst_id IN ({ph})")
            params.extend(node_ids)
        else:
            conds.append(f"(src_id IN ({ph}) OR dst_id IN ({ph}))")
            params.extend(node_ids)
            params.extend(node_ids)
        if edge_types:
            eph = ",".join("?" for _ in edge_types)
            conds.append(f"edge_type IN ({eph})")
            params.extend(edge_types)
        params.append(limit)
        rows = self.db.execute(
            f"SELECT * FROM edges WHERE {' AND '.join(conds)} ORDER BY weight DESC, edge_id ASC LIMIT ?",
            params,
        ).fetchall()
        return [
            {
                "edge_id": r["edge_id"],
                "src_id": r["src_id"],
                "dst_id": r["dst_id"],
                "edge_type": r["edge_type"],
                "evidence_id": r["evidence_id"],
                "repo": r["repo"],
                "weight": r["weight"],
                "metadata": json.loads(r["metadata_json"]),
            }
            for r in rows
        ]

    def get_project_state(self, repo: str | None = None) -> dict[str, Any]:
        if repo:
            row = self.db.execute("SELECT * FROM projects WHERE repo = ?", (repo,)).fetchone()
            if not row:
                raise ValueError(f"unknown project/repo: {repo}")
            projs = [row]
        else:
            projs = self.db.execute("SELECT * FROM projects ORDER BY repo ASC").fetchall()

        results = []
        for r in projs:
            rname = r["repo"]
            claim_counts = dict(
                self.db.execute(
                    "SELECT status, COUNT(*) FROM claims WHERE repo = ? GROUP BY status", (rname,)
                ).fetchall()
            )
            disputed = self.db.execute(
                "SELECT claim_id, claim_type, statement, status, primary_evidence_id, revision "
                "FROM claims WHERE repo = ? AND status IN ('disputed','superseded','falsified') LIMIT 16",
                (rname,),
            ).fetchall()
            cross_edges = self.db.execute(
                "SELECT edge_type, COUNT(*) FROM edges WHERE repo = ? GROUP BY edge_type", (rname,)
            ).fetchall()
            results.append(
                {
                    "repo": rname,
                    "remote_url": r["remote_url"],
                    "commit_sha": r["commit_sha"],
                    "branch": r["branch"],
                    "chunks_count": r["chunks_count"],
                    "unique_blobs_count": r["unique_blobs_count"],
                    "total_bonsai_tokens": r["total_bonsai_tokens"],
                    "unique_bonsai_tokens": r["unique_bonsai_tokens"],
                    "artifact_counts": json.loads(r["artifact_counts_json"]),
                    "claim_status_counts": claim_counts,
                    "edge_type_counts": dict(cross_edges),
                    "disputed_or_superseded_claims": [dict(d) for d in disputed],
                    "unresolved_questions": json.loads(r["unresolved_questions_json"]),
                }
            )
        return {"snapshot": self.snapshot, "projects": results}

    def compare_revisions(
        self,
        *,
        source: str | None = None,
        repo: str | None = None,
        rev_a: str | None = None,
        rev_b: str | None = None,
        limit: int = 32,
    ) -> dict[str, Any]:
        where = []
        params: list[Any] = []
        if repo:
            where.append("c.repo = ?")
            params.append(repo)
        if source:
            where.append("c.source LIKE ?")
            params.append(f"%{source}%")
        if rev_a and rev_b:
            where.append("c.revision IN (?, ?)")
            params.extend([rev_a, rev_b])
        wsql = f"WHERE {' AND '.join(where)}" if where else ""
        params.append(limit * 4)
        rows = self.db.execute(
            f"""
            SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
            FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
            {wsql}
            ORDER BY c.source ASC, c.revision ASC, c.ordinal ASC
            LIMIT ?
            """,
            params,
        ).fetchall()

        by_rev: dict[str, list[dict[str, Any]]] = {}
        chunk_ids: list[str] = []
        for r in rows:
            ch = self._chunk_from_row(r)
            by_rev.setdefault(ch["revision"], []).append(ch)
            chunk_ids.append(ch["id"])

        revisions = sorted(by_rev.keys())
        supersession_edges = self.get_edges(
            chunk_ids[:200],
            edge_types=["supersedes", "contradicts", "falsifies", "reproduces"],
            limit=64,
        )
        # Also pull claims for these chunks
        rev_claims = []
        if chunk_ids:
            ph = ",".join("?" for _ in chunk_ids[:200])
            crows = self.db.execute(
                f"SELECT * FROM claims WHERE primary_evidence_id IN ({ph}) LIMIT 64",
                chunk_ids[:200],
            ).fetchall()
            rev_claims = [dict(cr) for cr in crows]

        diff_summary = []
        if len(revisions) >= 2:
            ra = rev_a if rev_a in by_rev else revisions[0]
            rb = rev_b if rev_b in by_rev else revisions[-1]
            sha_a = {(c["source"], c["ordinal"]): c["content_sha256"] for c in by_rev.get(ra, [])}
            sha_b = {(c["source"], c["ordinal"]): c["content_sha256"] for c in by_rev.get(rb, [])}
            for k in sorted(set(sha_a) | set(sha_b))[:limit]:
                if sha_a.get(k) != sha_b.get(k):
                    diff_summary.append(
                        {
                            "source": k[0],
                            "ordinal": k[1],
                            "rev_a": ra,
                            "sha_a": sha_a.get(k),
                            "rev_b": rb,
                            "sha_b": sha_b.get(k),
                            "change": (
                                "added"
                                if k not in sha_a
                                else ("removed" if k not in sha_b else "modified")
                            ),
                        }
                    )

        return {
            "snapshot": self.snapshot,
            "revisions_found": revisions,
            "chunks_per_revision": {k: len(v) for k, v in by_rev.items()},
            "diff_summary": diff_summary,
            "supersession_and_conflict_edges": supersession_edges,
            "claims": rev_claims,
        }

    def verify_citation(
        self,
        chunk_id: str,
        *,
        quoted_span: str | None = None,
        expected_revision: str | None = None,
        expected_repo: str | None = None,
        visible_char_span: tuple[int, int] | list[int] | None = None,
    ) -> dict[str, Any]:
        chunk = self.get_chunk(chunk_id)
        if chunk is None:
            return {
                "snapshot": self.snapshot,
                "chunk_id": chunk_id,
                "verified": False,
                "status": "fabricated_or_unknown_chunk_id",
                "matched_span": False,
                "superseded_by": "",
                "counterevidence_ids": [],
            }

        rev_ok = expected_revision is None or chunk["revision"] == expected_revision or chunk["commit_sha"].startswith(expected_revision)
        repo_ok = expected_repo is None or chunk["repo"] == expected_repo

        full_text = chunk["text"]
        clipped_eval = False
        if visible_char_span is not None and len(visible_char_span) == 2:
            v_start = max(0, int(visible_char_span[0]))
            v_end = min(len(full_text), max(v_start, int(visible_char_span[1])))
            eval_text = full_text[v_start:v_end]
            clipped_eval = (v_start > 0) or (v_end < len(full_text))
        else:
            v_start, v_end = 0, len(full_text)
            eval_text = full_text

        span_ok = True
        match_mode = "id_only"
        in_full_only = False
        if quoted_span:
            norm_quote = " ".join(quoted_span.split()).lower()
            norm_text = " ".join(eval_text.split()).lower()
            if norm_quote in norm_text:
                span_ok = True
                match_mode = "exact_normalized_visible" if clipped_eval else "exact_normalized"
            else:
                q_terms = set(re.findall(r"[^\W_]+", norm_quote))
                t_terms = set(re.findall(r"[^\W_]+", norm_text))
                overlap = len(q_terms & t_terms) / max(1, len(q_terms))
                span_ok = overlap >= 0.75
                match_mode = f"token_overlap:{overlap:.3f}"
                if not span_ok and clipped_eval:
                    norm_full = " ".join(full_text.split()).lower()
                    if norm_quote in norm_full:
                        in_full_only = True

        ce_edges = self.get_edges(
            [chunk_id],
            edge_types=["contradicts", "falsifies", "supersedes"],
            direction="both",
            limit=32,
        )
        ce_ids = sorted(
            {
                (e["dst_id"] if e["src_id"] == chunk_id else e["src_id"])
                for e in ce_edges
            }
        )

        verified = bool(rev_ok and repo_ok and span_ok)
        if not rev_ok:
            status = "revision_mismatch"
        elif not repo_ok:
            status = "repo_mismatch"
        elif not span_ok:
            status = "quote_clipped_outside_visible_span" if in_full_only else "quote_not_found_in_chunk"
        elif chunk["is_superseded"]:
            status = "verified_but_superseded"
        elif ce_ids:
            status = "verified_with_counterevidence"
        else:
            status = "verified"

        return {
            "snapshot": self.snapshot,
            "chunk_id": chunk_id,
            "verified": verified,
            "status": status,
            "match_mode": match_mode,
            "evaluated_visible_span": [v_start, v_end],
            "was_clipped_eval": clipped_eval,
            "repo": chunk["repo"],
            "source": chunk["source"],
            "revision": chunk["revision"],
            "is_superseded": chunk["is_superseded"],
            "superseded_by": chunk["superseded_by"],
            "injection_flags": chunk["injection_flags"],
            "counterevidence_ids": ce_ids,
        }


class SessionStore:
    """Writable SQLite persistence for sessions, pinned evidence, packet cache & receipts."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                session_id TEXT PRIMARY KEY,
                snapshot TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                context_budget INTEGER NOT NULL DEFAULT 8192,
                pinned_ids_json TEXT NOT NULL DEFAULT '[]',
                turns_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS packet_cache (
                cache_key TEXT PRIMARY KEY,
                snapshot TEXT NOT NULL,
                query_hash TEXT NOT NULL,
                budget_tokens INTEGER NOT NULL,
                pinned_hash TEXT NOT NULL,
                packet_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS receipts (
                receipt_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                snapshot TEXT NOT NULL,
                turn_idx INTEGER NOT NULL,
                receipt_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def get_or_create_session(
        self, session_id: str, snapshot: str, context_budget: int = 8192
    ) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if row is None:
            self.db.execute(
                "INSERT INTO sessions(session_id,snapshot,created_at,updated_at,context_budget,"
                "pinned_ids_json,turns_json,metadata_json) VALUES(?,?,?,?,?,?,?,?)",
                (session_id, snapshot, now, now, context_budget, "[]", "[]", "{}"),
            )
            self.db.commit()
            return {
                "session_id": session_id,
                "snapshot": snapshot,
                "created_at": now,
                "updated_at": now,
                "context_budget": context_budget,
                "pinned_ids": [],
                "turns": [],
                "metadata": {},
            }
        if row["snapshot"] != snapshot:
            raise ValueError(
                f"session {session_id} is pinned to snapshot {row['snapshot']}, not {snapshot}"
            )
        return {
            "session_id": row["session_id"],
            "snapshot": row["snapshot"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "context_budget": row["context_budget"],
            "pinned_ids": json.loads(row["pinned_ids_json"]),
            "turns": json.loads(row["turns_json"]),
            "metadata": json.loads(row["metadata_json"]),
        }

    def update_session(
        self,
        session_id: str,
        *,
        pinned_ids: list[str] | None = None,
        context_budget: int | None = None,
        append_turn: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            raise ValueError(f"unknown session {session_id}")
        cur_pinned = json.loads(row["pinned_ids_json"])
        if pinned_ids is not None:
            # Preserve insertion order for KV prefix cache stability
            seen = set(cur_pinned)
            for pid in pinned_ids:
                if pid not in seen:
                    cur_pinned.append(pid)
                    seen.add(pid)
        cur_turns = json.loads(row["turns_json"])
        if append_turn is not None:
            cur_turns.append(append_turn)
        cur_meta = json.loads(row["metadata_json"])
        if metadata:
            cur_meta.update(metadata)
        budget = context_budget if context_budget is not None else row["context_budget"]
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.db.execute(
            "UPDATE sessions SET updated_at=?, context_budget=?, pinned_ids_json=?, "
            "turns_json=?, metadata_json=? WHERE session_id=?",
            (now, budget, wire(cur_pinned), wire(cur_turns), wire(cur_meta), session_id),
        )
        self.db.commit()
        return self.get_or_create_session(session_id, row["snapshot"], budget)

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.db.execute(
            "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
        return [
            {
                "session_id": r["session_id"],
                "snapshot": r["snapshot"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "context_budget": r["context_budget"],
                "pinned_count": len(json.loads(r["pinned_ids_json"])),
                "turns_count": len(json.loads(r["turns_json"])),
                "pinned_ids": json.loads(r["pinned_ids_json"]),
            }
            for r in rows
        ]

    def get_cached_packet(
        self, snapshot: str, query: str, budget_tokens: int, pinned_ids: list[str]
    ) -> dict[str, Any] | None:
        qh = digest(query)
        ph = digest(wire(pinned_ids))
        ck = digest(wire([snapshot, qh, budget_tokens, ph]))
        row = self.db.execute(
            "SELECT packet_json FROM packet_cache WHERE cache_key = ?", (ck,)
        ).fetchone()
        return json.loads(row["packet_json"]) if row else None

    def put_cached_packet(
        self,
        snapshot: str,
        query: str,
        budget_tokens: int,
        pinned_ids: list[str],
        packet: dict[str, Any],
    ) -> str:
        qh = digest(query)
        ph = digest(wire(pinned_ids))
        ck = digest(wire([snapshot, qh, budget_tokens, ph]))
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.db.execute(
            "INSERT OR REPLACE INTO packet_cache(cache_key,snapshot,query_hash,budget_tokens,"
            "pinned_hash,packet_json,created_at) VALUES(?,?,?,?,?,?,?)",
            (ck, snapshot, qh, budget_tokens, ph, wire(packet), now),
        )
        self.db.commit()
        return ck

    def record_receipt(
        self, session_id: str, snapshot: str, turn_idx: int, receipt: dict[str, Any]
    ) -> str:
        now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        rid = digest(wire([session_id, snapshot, turn_idx, now, receipt]))[:24]
        self.db.execute(
            "INSERT OR REPLACE INTO receipts(receipt_id,session_id,snapshot,turn_idx,receipt_json,created_at) "
            "VALUES(?,?,?,?,?,?)",
            (rid, session_id, snapshot, turn_idx, wire(receipt), now),
        )
        self.db.commit()
        return rid

    def list_receipts(self, session_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if session_id:
            rows = self.db.execute(
                "SELECT * FROM receipts WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM receipts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            {
                "receipt_id": r["receipt_id"],
                "session_id": r["session_id"],
                "snapshot": r["snapshot"],
                "turn_idx": r["turn_idx"],
                "created_at": r["created_at"],
                "receipt": json.loads(r["receipt_json"]),
            }
            for r in rows
        ]
