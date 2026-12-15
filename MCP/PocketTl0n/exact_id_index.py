"""Production Exact Identifier Index and Unified Dual-Loop Retriever (PTL-05 Section 4).

Builds a lightweight, non-destructive sidecar SQLite index (without rebuilding
existing 10M/101M/182M corpus databases) covering all six exact identifier classes:
  1. lean_theorem      (Lean theorem/lemma/def/structure/inductive/axiom names)
  2. experiment_id     (PTL-04A, NC09, AMM11, FC05, EXP-..., RUN-..., etc.)
  3. commit_hash       (7..40-hex Git SHAs)
  4. repo_path         (repo-qualified and relative file paths)
  5. receipt_key       (PocketTl0n / experiment schema & metric receipt keys)
  6. model_checkpoint  (.pt/.gguf/.safetensors, model & checkpoint identifiers)

Provides O(log N) exact lookup combined with identifier-aware char n-gram retrieval,
BM25 FTS5 lexical search, conditional dense fusion, and typed dependency traversal,
plus cold vs warm latency profiling on the 101M-token index.

100% pure Python stdlib (zero third-party imports required).
"""
from __future__ import annotations

import hashlib
import re
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .identifier_retrieval import (
    LearnedRetrievalGate,
    classify_query_profile,
    conditional_fused_search,
    search_char_ngram,
)
from .retrieval import HybridRetriever
from .store import ResearchIndex

EXACT_ID_TYPES: tuple[str, ...] = (
    "lean_theorem",
    "experiment_id",
    "commit_hash",
    "repo_path",
    "receipt_key",
    "model_checkpoint",
)

_RE_LEAN_DECL = re.compile(
    r"(?:^|\n)\s*(?:private\s+|protected\s+)?(?:theorem|lemma|def|structure|inductive|axiom|abbrev)\s+([A-Za-z_][A-Za-z0-9_'.]{2,64})"
)
_RE_EXP_ID = re.compile(
    r"\b(?:PTL-[0-9A-Za-z_-]{2,16}|NC\d{2}[A-Za-z0-9_-]*|AMM\d{2}[A-Za-z0-9_-]*|FC\d{2}|AGN-\d{2}|EXP[-_][A-Za-z0-9_-]{2,20}|RUN[-_][A-Za-z0-9_-]{2,20}|PR#?\d{2,5})\b"
)
_RE_COMMIT_SHA = re.compile(r"\b([0-9a-f]{7,40})\b")
_RE_REPO_PATH = re.compile(
    r"\b([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)+\.(?:py|rs|lean|md|json|jsonl|toml|ts|js|tex|yaml|yml|txt))\b"
)
_RE_RECEIPT_KEY = re.compile(
    r"(?:pockettl0n\.[a-z0-9_.-]+|\"([a-z][a-z0-9_]{4,48})\"\s*:|\b(?:claim_level_evidence_support|complete_evidence_set_recovery|reproduction_bundle|commitment_hash|content_sha256|irrelevant_evidence_density|visible_fact_coverage|current_revision_recovery)\b)"
)
_RE_MODEL_CKPT = re.compile(
    r"\b([A-Za-z0-9_.-]{3,64}\.(?:pt|pth|gguf|safetensors|onnx|bin)|bonsai[-_0-9.a-zA-Z]{2,32}|bge-[a-z0-9-]{3,24}|(?:gru|mlp|trm|feedforward)_[a-z0-9_]{3,36})\b",
    re.I,
)

_HEX_STOP = {"deadbeef", "cafebabe", "0000000", "1111111", "fffffff", "abcdef0"}


def extract_exact_identifiers(
    text: str,
    *,
    repo: str = "",
    source: str = "",
    commit_sha: str = "",
    max_per_type: int = 24,
) -> dict[str, list[str]]:
    """Extract normalized exact identifiers across all six identifier classes."""
    found: dict[str, list[str]] = {t: [] for t in EXACT_ID_TYPES}
    seen: dict[str, set[str]] = {t: set() for t in EXACT_ID_TYPES}

    def _add(id_type: str, raw: str) -> None:
        val = raw.strip().strip("\"'`()[]{},;:")
        if len(val) < 3 or len(val) > 120:
            return
        norm = val.lower()
        if norm in seen[id_type] or len(found[id_type]) >= max_per_type:
            return
        seen[id_type].add(norm)
        found[id_type].append(val)

    # 1. Lean theorem / declaration names
    if source.lower().endswith(".lean") or "theorem " in text or "lemma " in text:
        for m in _RE_LEAN_DECL.finditer(text):
            _add("lean_theorem", m.group(1))

    # 2. Experiment identifiers
    for m in _RE_EXP_ID.finditer(f"{source} {text}"):
        _add("experiment_id", m.group(0))

    # 3. Commit hashes (both metadata commit_sha and inline hex hashes with digits+letters)
    if commit_sha and len(commit_sha) >= 7:
        _add("commit_hash", commit_sha[:12])
        if len(commit_sha) >= 16:
            _add("commit_hash", commit_sha)
    for m in _RE_COMMIT_SHA.finditer(text):
        h = m.group(1)
        if h in _HEX_STOP:
            continue
        if any(c.isdigit() for c in h) and any(c in "abcdef" for c in h):
            _add("commit_hash", h[:12])
            if len(h) >= 16:
                _add("commit_hash", h)

    # 4. Repository paths (chunk metadata + inline references)
    if source:
        norm_src = source.replace("\\", "/")
        _add("repo_path", norm_src)
        if "/" in norm_src:
            _add("repo_path", norm_src.rsplit("/", 1)[-1])
        if repo:
            _add("repo_path", f"{repo}/{norm_src}")
    for m in _RE_REPO_PATH.finditer(text):
        _add("repo_path", m.group(1))

    # 5. Receipt keys & schema IDs
    for m in _RE_RECEIPT_KEY.finditer(text):
        val = m.group(1) or m.group(0)
        if val and ("_" in val or "." in val):
            _add("receipt_key", val)

    # 6. Model & checkpoint identifiers
    for m in _RE_MODEL_CKPT.finditer(f"{source} {text}"):
        _add("model_checkpoint", m.group(1))

    return found


def extract_query_exact_identifiers(query: str) -> list[tuple[str, str]]:
    """Extract (id_type, norm_key) targets from a user query for O(log N) lookup."""
    ext = extract_exact_identifiers(query, max_per_type=16)
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for t in EXACT_ID_TYPES:
        for v in ext[t]:
            key = (t, v.lower())
            if key not in seen:
                seen.add(key)
                pairs.append(key)
    # Also include backticked or CamelCase/snake_case tokens that might be lean/receipt names
    for m in re.finditer(r"`([^`]{3,80})`", query):
        raw = m.group(1).strip()
        if raw:
            nl = raw.lower()
            for guess_t in ("lean_theorem", "repo_path", "receipt_key", "model_checkpoint"):
                key = (guess_t, nl)
                if key not in seen:
                    seen.add(key)
                    pairs.append(key)
    # Bare filename references like `store.py` or `PTL04A_REPORT.md`
    for m in re.finditer(r"\b([A-Za-z0-9_.-]{2,48}\.(?:py|rs|lean|md|json|jsonl|toml|ts|js|tex))\b", query):
        key = ("repo_path", m.group(1).lower())
        if key not in seen:
            seen.add(key)
            pairs.append(key)
    return pairs


class ExactIdentifierIndex:
    """Non-destructive SQLite sidecar exact-identifier index attached to any ResearchIndex."""

    SCHEMA_SQL = """
    CREATE TABLE IF NOT EXISTS meta (
        k TEXT PRIMARY KEY,
        v TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS exact_identifiers (
        id_type TEXT NOT NULL,
        norm_key TEXT NOT NULL,
        raw_key TEXT NOT NULL,
        chunk_id TEXT NOT NULL,
        repo TEXT NOT NULL,
        source TEXT NOT NULL,
        is_superseded INTEGER NOT NULL DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_exact_norm ON exact_identifiers(norm_key, id_type);
    CREATE INDEX IF NOT EXISTS idx_exact_type_norm ON exact_identifiers(id_type, norm_key);
    CREATE INDEX IF NOT EXISTS idx_exact_chunk ON exact_identifiers(chunk_id);
    """

    def __init__(self, sidecar_db: Path, *, read_only: bool = False) -> None:
        self.path = Path(sidecar_db)
        if read_only:
            self.db = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(self.path))
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=NORMAL")
            self.db.executescript(self.SCHEMA_SQL)
        self.db.row_factory = sqlite3.Row

    def close(self) -> None:
        self.db.close()

    def build_from_research_index(
        self,
        index: ResearchIndex,
        *,
        max_chunks: int | None = None,
        batch_size: int = 2000,
    ) -> dict[str, Any]:
        """Populate exact_identifiers sidecar from an existing ResearchIndex without mutating it."""
        t0 = time.perf_counter()
        self.db.execute("DELETE FROM exact_identifiers")
        self.db.commit()

        sql = (
            "SELECT c.id, c.repo, c.source, c.commit_sha, c.is_superseded, b.text "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256"
        )
        if max_chunks is not None:
            sql += f" LIMIT {int(max_chunks)}"

        counts_by_type: dict[str, int] = {t: 0 for t in EXACT_ID_TYPES}
        chunks_scanned = 0
        rows_buf: list[tuple[str, str, str, str, str, str, int]] = []

        cur = index.db.execute(sql)
        while True:
            batch = cur.fetchmany(batch_size)
            if not batch:
                break
            for r in batch:
                chunks_scanned += 1
                cid = str(r["id"])
                repo = str(r["repo"] or "")
                src = str(r["source"] or "")
                csha = str(r["commit_sha"] or "")
                sup = int(r["is_superseded"] or 0)
                txt = str(r["text"] or "")
                ext = extract_exact_identifiers(txt, repo=repo, source=src, commit_sha=csha)
                for id_type, vals in ext.items():
                    for v in vals:
                        rows_buf.append((id_type, v.lower(), v, cid, repo, src, sup))
                        counts_by_type[id_type] += 1
            if len(rows_buf) >= 20000:
                self.db.executemany(
                    "INSERT INTO exact_identifiers(id_type, norm_key, raw_key, chunk_id, repo, source, is_superseded) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    rows_buf,
                )
                rows_buf.clear()

        if rows_buf:
            self.db.executemany(
                "INSERT INTO exact_identifiers(id_type, norm_key, raw_key, chunk_id, repo, source, is_superseded) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                rows_buf,
            )
            rows_buf.clear()

        self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('corpus_snapshot', ?)", (str(index.snapshot),))
        self.db.execute("INSERT OR REPLACE INTO meta(k, v) VALUES ('chunks_scanned', ?)", (str(chunks_scanned),))
        self.db.commit()
        elapsed = round(time.perf_counter() - t0, 3)
        return {
            "schema": "pockettl0n.exact_identifier_index_build.v1",
            "corpus_snapshot": str(index.snapshot),
            "chunks_scanned": chunks_scanned,
            "total_entries": sum(counts_by_type.values()),
            "counts_by_type": counts_by_type,
            "sidecar_bytes": self.path.stat().st_size if self.path.exists() else 0,
            "build_seconds": elapsed,
        }

    def stats(self) -> dict[str, Any]:
        rows = self.db.execute(
            "SELECT id_type, COUNT(*) AS n, COUNT(DISTINCT norm_key) AS uniq FROM exact_identifiers GROUP BY id_type"
        ).fetchall()
        by_type = {str(r["id_type"]): {"entries": int(r["n"]), "distinct_keys": int(r["uniq"])} for r in rows}
        return {
            "by_type": by_type,
            "total_entries": sum(v["entries"] for v in by_type.values()),
            "sidecar_bytes": self.path.stat().st_size if self.path.exists() else 0,
        }

    def lookup(
        self,
        query: str,
        index: ResearchIndex,
        *,
        limit: int = 16,
        repo: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        """O(log N) exact-identifier lookup returning hydrated chunks ranked by IDF-weighted match count."""
        pairs = extract_query_exact_identifiers(query)
        if not pairs:
            return []
        # Score matching chunk IDs weighted by key specificity (rare keys get much higher weight!)
        scores: dict[str, float] = defaultdict(float)
        matched_types: dict[str, set[str]] = defaultdict(set)
        type_weight = {
            "lean_theorem": 2.4,
            "commit_hash": 2.6,
            "experiment_id": 2.0,
            "repo_path": 1.8,
            "model_checkpoint": 1.9,
            "receipt_key": 1.1,
        }
        for id_type, norm_key in pairs:
            sql = "SELECT chunk_id, is_superseded FROM exact_identifiers WHERE id_type = ? AND norm_key = ?"
            params: list[Any] = [id_type, norm_key]
            if repo:
                sql += " AND lower(repo) = lower(?)"
                params.append(repo)
            if not include_superseded:
                sql += " AND is_superseded = 0"
            sql += " LIMIT 64"
            hits = self.db.execute(sql, params).fetchall()
            if not hits:
                continue
            idf = 1.0 / (1.0 + 0.35 * len(hits))
            w = type_weight.get(id_type, 1.0) * idf
            for h in hits:
                cid = str(h["chunk_id"])
                scores[cid] += w
                matched_types[cid].add(id_type)

        if not scores:
            return []
        top_ids = [cid for cid, _ in sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:limit]]
        out: list[dict[str, Any]] = []
        for rank, cid in enumerate(top_ids, 1):
            ch = index.get_chunk(cid)
            if ch is None:
                continue
            item = dict(ch)
            item["retrieval_score"] = round(scores[cid], 6)
            item["retrieval_source"] = "exact_id_index"
            item["exact_id_matched_types"] = sorted(matched_types[cid])
            item["rank"] = rank
            out.append(item)
        return out


class DualLoopRetriever:
    """Unified production retriever combining exact-ID index, char-ngram, BM25, gated dense & typed graph."""

    def __init__(
        self,
        base_retriever: HybridRetriever,
        *,
        exact_index: ExactIdentifierIndex | None = None,
        gate: LearnedRetrievalGate | None = None,
        known_repos: Sequence[str] = (),
    ) -> None:
        self.base = base_retriever
        self.index = base_retriever.index
        self.exact_index = exact_index
        self.gate = gate
        self.known_repos = list(known_repos) or [
            str(r["repo"]) for r in self.index.db.execute("SELECT repo FROM projects").fetchall()
        ]
        self._unified_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._exact_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self._dl_telemetry: dict[str, int] = {
            "backend_exact_id_searches": 0,
            "dl_graph_traversals": 0,
            "dl_cache_hits": 0,
            "dl_candidate_exposures": 0,
        }

    def reset_telemetry(self) -> None:
        self.base.reset_telemetry()
        for k in self._dl_telemetry:
            self._dl_telemetry[k] = 0

    def telemetry_snapshot(self) -> dict[str, int]:
        bt = self.base.telemetry_snapshot()
        return {
            "backend_lexical_searches": bt["backend_lexical_searches"],
            "backend_dense_searches": bt["backend_dense_searches"],
            "backend_exact_id_searches": self._dl_telemetry["backend_exact_id_searches"],
            "backend_searches": (
                bt["backend_lexical_searches"]
                + bt["backend_dense_searches"]
                + self._dl_telemetry["backend_exact_id_searches"]
            ),
            "graph_traversals": bt["graph_traversals"] + self._dl_telemetry["dl_graph_traversals"],
            "cache_hits": bt["cache_hits"] + self._dl_telemetry["dl_cache_hits"],
            "candidate_exposures": max(bt["candidate_exposures"], self._dl_telemetry["dl_candidate_exposures"]),
        }

    def search_exact_ids(
        self, query: str, *, limit: int = 16, repo: str | None = None, include_superseded: bool = True
    ) -> list[dict[str, Any]]:
        if self.exact_index is None:
            return []
        use_cache = bool(getattr(self.base, "cache_searches", False))
        ck = (query, limit, repo, include_superseded)
        if use_cache and ck in self._exact_cache:
            self._dl_telemetry["dl_cache_hits"] += 1
            cached = [dict(h) for h in self._exact_cache[ck]]
            self._dl_telemetry["dl_candidate_exposures"] += len(cached)
            return cached
        self._dl_telemetry["backend_exact_id_searches"] += 1
        res = self.exact_index.lookup(query, self.index, limit=limit, repo=repo, include_superseded=include_superseded)
        self._dl_telemetry["dl_candidate_exposures"] += len(res)
        if use_cache:
            self._exact_cache[ck] = [dict(h) for h in res]
        return res

    def search_unified(
        self,
        query: str,
        *,
        limit: int = 24,
        repo: str | None = None,
        include_superseded: bool = True,
        use_exact_id: bool = True,
    ) -> dict[str, Any]:
        """Fuse exact-ID O(log N) hits with conditional sparse/dense/graph RRF."""
        use_cache = bool(getattr(self.base, "cache_searches", False))
        ck = (query, limit, repo, include_superseded, use_exact_id)
        if use_cache and ck in self._unified_cache:
            self._dl_telemetry["dl_cache_hits"] += 1
            cached = self._unified_cache[ck]
            self._dl_telemetry["dl_candidate_exposures"] += len(cached["results"])
            return {**cached, "results": [dict(h) for h in cached["results"]]}
        t0 = time.perf_counter()
        exact_hits = (
            self.search_exact_ids(query, limit=min(limit, 16), repo=repo, include_superseded=include_superseded)
            if (use_exact_id and self.exact_index is not None)
            else []
        )
        fused = conditional_fused_search(
            self.base,
            query,
            limit=limit,
            repo=repo,
            gate=self.gate,
            known_repos=self.known_repos,
            include_superseded=include_superseded,
        )
        # Reciprocal rank merge favoring exact-ID hits strongly without losing gated hits
        rrf: dict[str, float] = defaultdict(float)
        by_id: dict[str, dict[str, Any]] = {}
        for rank, ch in enumerate(exact_hits, 1):
            cid = str(ch["id"])
            by_id[cid] = dict(ch)
            rrf[cid] += 1.45 / (25.0 + rank)
        for rank, ch in enumerate(fused["results"], 1):
            cid = str(ch["id"])
            if cid not in by_id:
                by_id[cid] = dict(ch)
            rrf[cid] += 1.0 / (40.0 + rank)

        ordered = sorted(rrf.items(), key=lambda x: (-x[1], x[0]))[:limit]
        results: list[dict[str, Any]] = []
        for rank, (cid, sc) in enumerate(ordered, 1):
            item = dict(by_id[cid])
            item["retrieval_score"] = round(sc, 6)
            item["rank"] = rank
            results.append(item)

        out_dict = {
            "results": results,
            "exact_id_hit_count": len(exact_hits),
            "query_profile": fused.get("profile") or fused.get("query_profile") or {"query_class": fused.get("query_class", "unknown")},
            "channel_weights": fused.get("weights") or fused.get("channel_weights") or {},
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if use_cache:
            self._unified_cache[ck] = {**out_dict, "results": [dict(h) for h in results]}
        return out_dict

    def traverse_typed_dependencies(
        self, seed_chunk_ids: Sequence[str], *, limit: int = 16
    ) -> list[dict[str, Any]]:
        """Expand typed edges (depends_on, supports, contradicts, supersedes, implements, proves, reproduces) & adjacent spans."""
        self._dl_telemetry["dl_graph_traversals"] += 1
        seen = set(seed_chunk_ids)
        out: list[dict[str, Any]] = []
        frontier = list(seed_chunk_ids[:10])
        for _hop in range(2):
            next_frontier: list[str] = []
            for cid in frontier:
                rows = self.index.db.execute(
                    "SELECT src_id, dst_id, edge_type FROM edges WHERE src_id = ? OR dst_id = ? LIMIT 16",
                    (cid, cid),
                ).fetchall()
                for er in rows:
                    nid = str(er["dst_id"] if er["src_id"] == cid else er["src_id"])
                    if not nid or nid in seen:
                        continue
                    ch = self.index.get_chunk(nid)
                    if ch is None:
                        continue
                    seen.add(nid)
                    next_frontier.append(nid)
                    item = dict(ch)
                    item["retrieval_score"] = 0.025
                    item["retrieval_source"] = f"graph:{er['edge_type']}"
                    out.append(item)
                    if len(out) >= limit:
                        return out
                # Also include immediate adjacent section neighbors in same document
                ch_seed = self.index.get_chunk(cid)
                if ch_seed is not None:
                    nbs = self.index.get_neighbors(ch_seed)
                    for nb_key in ("next_id", "prev_id"):
                        nid = nbs.get(nb_key)
                        if nid and nid not in seen:
                            ch = self.index.get_chunk(nid)
                            if ch is not None:
                                seen.add(nid)
                                item = dict(ch)
                                item["retrieval_score"] = 0.018
                                item["retrieval_source"] = f"doc_neighbor:{nb_key}"
                                out.append(item)
                                if len(out) >= limit:
                                    return out
            frontier = next_frontier[:10]
            if not frontier:
                break
        return out

    def retrieve_revisions_and_counterevidence(
        self, seed_chunk_ids: Sequence[str], query: str, *, limit: int = 12
    ) -> list[dict[str, Any]]:
        """Explicitly fetch superseding revisions and contradicting counterevidence chunks."""
        self._dl_telemetry["dl_graph_traversals"] += 1
        seen = set(seed_chunk_ids)
        out: list[dict[str, Any]] = []
        for cid in seed_chunk_ids[:8]:
            ch = self.index.get_chunk(cid)
            if ch is None:
                continue
            sup_by = ch.get("superseded_by")
            if sup_by and str(sup_by) not in seen:
                cur = self.index.get_chunk(str(sup_by))
                if cur is not None:
                    seen.add(str(sup_by))
                    item = dict(cur)
                    item["retrieval_score"] = 0.035
                    item["retrieval_source"] = "revision_current"
                    out.append(item)
            edge_rows = self.index.db.execute(
                "SELECT src_id, dst_id, edge_type FROM edges "
                "WHERE (src_id = ? OR dst_id = ?) AND edge_type IN ('supersedes', 'contradicts', 'falsifies')",
                (cid, cid),
            ).fetchall()
            for er in edge_rows:
                other = str(er["dst_id"] if er["src_id"] == cid else er["src_id"])
                if other in seen:
                    continue
                och = self.index.get_chunk(other)
                if och is not None:
                    seen.add(other)
                    item = dict(och)
                    item["retrieval_score"] = 0.032
                    item["retrieval_source"] = f"edge:{er['edge_type']}"
                    out.append(item)
                    if len(out) >= limit:
                        return out
        # Supplement with falsified/disputed claims lookup
        if len(out) < limit:
            for st_val in ("falsified", "disputed", "superseded"):
                for rec in self.index.search_claims(query, status=st_val, limit=max(1, limit - len(out))):
                    cid = str(rec.get("primary_evidence_id") or "")
                    if cid and cid not in seen:
                        ch = self.index.get_chunk(cid)
                        if ch is not None:
                            seen.add(cid)
                            item = dict(ch)
                            item["retrieval_score"] = 0.022
                            item["retrieval_source"] = f"claim:{st_val}"
                            out.append(item)
                            if len(out) >= limit:
                                return out[:limit]
        return out[:limit]


def profile_cold_vs_warm_retrieval(
    db_path: Path,
    sidecar_path: Path,
    queries: Sequence[str],
    *,
    gold_ids_list: Sequence[Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Measure cold-connection vs warm-cache latency & exact-ID recall on an SSD corpus (e.g. 101M)."""
    # Cold pass: fresh ResearchIndex + fresh ExactIdentifierIndex (no query caching)
    cold_idx = ResearchIndex(db_path)
    cold_exact = ExactIdentifierIndex(sidecar_path, read_only=True)
    cold_ret = HybridRetriever(cold_idx, dense=None, cache_searches=False)
    cold_dl = DualLoopRetriever(cold_ret, exact_index=cold_exact)

    cold_bm25_ms: list[float] = []
    cold_exact_ms: list[float] = []
    cold_unified_ms: list[float] = []
    bm25_recs: list[float] = []
    exact_recs: list[float] = []
    unified_recs: list[float] = []

    try:
        st = cold_idx.status()
        for i, q in enumerate(queries):
            t0 = time.perf_counter()
            h_bm = cold_ret.search_lexical(q, limit=16, include_superseded=True)
            cold_bm25_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            h_ex = cold_dl.search_exact_ids(q, limit=16, include_superseded=True)
            cold_exact_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            h_un = cold_dl.search_unified(q, limit=24, include_superseded=True)["results"]
            cold_unified_ms.append((time.perf_counter() - t0) * 1000.0)

            if gold_ids_list is not None and i < len(gold_ids_list) and gold_ids_list[i]:
                g = set(gold_ids_list[i])
                bm25_recs.append(len(g & {str(h["id"]) for h in h_bm}) / len(g))
                exact_recs.append(len(g & {str(h["id"]) for h in h_ex}) / len(g))
                unified_recs.append(len(g & {str(h["id"]) for h in h_un}) / len(g))

        # Warm pass on same OS page-cached SQLite connection + enabled search cache
        warm_ret = HybridRetriever(cold_idx, dense=None, cache_searches=True)
        warm_dl = DualLoopRetriever(warm_ret, exact_index=cold_exact)
        # Prime cache once, then measure warm pass
        for q in queries:
            warm_dl.search_unified(q, limit=24, include_superseded=True)

        warm_bm25_ms: list[float] = []
        warm_exact_ms: list[float] = []
        warm_unified_ms: list[float] = []
        for q in queries:
            t0 = time.perf_counter()
            warm_ret.search_lexical(q, limit=16, include_superseded=True)
            warm_bm25_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            warm_dl.search_exact_ids(q, limit=16, include_superseded=True)
            warm_exact_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            warm_dl.search_unified(q, limit=24, include_superseded=True)
            warm_unified_ms.append((time.perf_counter() - t0) * 1000.0)

        n = max(1, len(queries))
        return {
            "schema": "pockettl0n.cold_warm_retrieval_profile.v1",
            "corpus_snapshot": str(cold_idx.snapshot),
            "unique_bonsai_tokens": int(st["unique_bonsai_tokens"]),
            "total_bonsai_tokens": int(st["total_bonsai_tokens"]),
            "chunks": int(st["chunks"]),
            "db_mb": round(int(st["db_bytes"]) / 1e6, 2),
            "sidecar_stats": cold_exact.stats(),
            "n_queries": len(queries),
            "cold_ms": {
                "bm25_mean": round(sum(cold_bm25_ms) / n, 2),
                "exact_id_mean": round(sum(cold_exact_ms) / n, 2),
                "unified_mean": round(sum(cold_unified_ms) / n, 2),
            },
            "warm_ms": {
                "bm25_mean": round(sum(warm_bm25_ms) / n, 2),
                "exact_id_mean": round(sum(warm_exact_ms) / n, 2),
                "unified_mean": round(sum(warm_unified_ms) / n, 2),
            },
            "recall": {
                "bm25_at_16": round(sum(bm25_recs) / max(1, len(bm25_recs)), 4) if bm25_recs else None,
                "exact_id_at_16": round(sum(exact_recs) / max(1, len(exact_recs)), 4) if exact_recs else None,
                "unified_at_24": round(sum(unified_recs) / max(1, len(unified_recs)), 4) if unified_recs else None,
            },
        }
    finally:
        cold_exact.close()
        cold_idx.close()
