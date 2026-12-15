"""PTL-06 Phase C — Six-Level Hierarchical Research Discovery Engine.

Builds compact, searchable, non-destructive sidecar manifests spanning all six
levels of the research program without mutating existing immutable corpus DBs:

  Level 1: research_program  (global program manifest & domain clusters)
  Level 2: repository        (49 repositories: topics, artifact counts, tokens)
  Level 3: research_direction (directory/module-level research sub-programs)
  Level 4: experiment        (detected experiment IDs, PTL/NC/AMM/EXP families & runs)
  Level 5: artifact          (file-level manifests: code/paper/proof/receipt/neg_result)
  Level 6: evidence_chunk    (pointers into primary ResearchIndex chunks)

Implements all six specialized query paths:
  1. exact_identifier         -> O(log N) exact-ID sidecar + artifact manifest jump
  2. numerical_result         -> experiment & receipt manifests + measurement-biased BM25
  3. historical_reconstruction -> revision/supersession lineage + chronological ordering
  4. conceptual_question      -> hierarchical repo/direction routing + gated BM25/dense
  5. cross_repo_dependency    -> multi-repo direction routing + typed dependency traversal
  6. conflict_and_supersession -> contradicts/falsifies/supersedes edges + negative results

100% pure Python stdlib (zero third-party imports required).
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .exact_id_index import DualLoopRetriever, extract_exact_identifiers, extract_query_exact_identifiers
from .identifier_retrieval import classify_query_profile
from .store import ResearchIndex, digest, wire

QUERY_PATHS: tuple[str, ...] = (
    "exact_identifier",
    "numerical_result",
    "historical_reconstruction",
    "conceptual_question",
    "cross_repo_dependency",
    "conflict_and_supersession",
)

_TOK_RE = re.compile(r"[A-Za-z0-9_.-]{3,40}")
_STOP = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "what", "which", "where", "when", "why", "how", "does", "did", "show", "find", "give",
    "list", "compare", "explain", "across", "between", "into", "over", "under", "about",
    "result", "results", "file", "code", "data", "using", "used", "based", "test", "tests",
})


def _top_keywords(texts: Sequence[str], *, limit: int = 24) -> list[str]:
    counts: Counter[str] = Counter()
    for txt in texts:
        for tok in _TOK_RE.findall(txt.lower()):
            if tok in _STOP or tok.isdigit() or len(tok) < 3:
                continue
            counts[tok] += 1
    return [w for w, _ in counts.most_common(limit)]


def _direction_of(source: str) -> str:
    norm = source.replace("\\", "/").strip("/")
    parts = norm.split("/")
    if len(parts) <= 1:
        return "root"
    if len(parts) == 2:
        return parts[0]
    return f"{parts[0]}/{parts[1]}"


def build_hierarchy_sidecar(
    corpus_db: str | Path,
    sidecar_path: str | Path,
    *,
    program_name: str = "MoralityLabAI Research Program",
) -> dict[str, Any]:
    """Construct a compact 6-level hierarchical manifest SQLite sidecar over any ResearchIndex."""
    t0 = time.perf_counter()
    src_p = Path(corpus_db)
    dst_p = Path(sidecar_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_suffix(".building.db")
    if tmp_p.exists():
        tmp_p.unlink()

    src = sqlite3.connect(f"file:{src_p}?mode=ro", uri=True)
    src.row_factory = sqlite3.Row
    dst = sqlite3.connect(str(tmp_p))
    try:
        dst.executescript(
            """
            PRAGMA journal_mode = OFF;
            PRAGMA synchronous = OFF;
            PRAGMA temp_store = MEMORY;

            CREATE TABLE program_manifest (
                program_id TEXT PRIMARY KEY,
                program_name TEXT NOT NULL,
                corpus_snapshot TEXT NOT NULL,
                repos_count INTEGER NOT NULL,
                directions_count INTEGER NOT NULL,
                experiments_count INTEGER NOT NULL,
                artifacts_count INTEGER NOT NULL,
                chunks_count INTEGER NOT NULL,
                unique_bonsai_tokens INTEGER NOT NULL
            );

            CREATE TABLE repo_manifests (
                repo TEXT PRIMARY KEY,
                commit_sha TEXT NOT NULL,
                chunks_count INTEGER NOT NULL,
                unique_bonsai_tokens INTEGER NOT NULL,
                artifact_counts_json TEXT NOT NULL,
                keywords_text TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE repo_fts USING fts5(repo, keywords_text, tokenize='unicode61');

            CREATE TABLE direction_manifests (
                direction_id TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                direction_path TEXT NOT NULL,
                artifacts_count INTEGER NOT NULL,
                chunks_count INTEGER NOT NULL,
                keywords_text TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE direction_fts USING fts5(direction_id, repo, direction_path, keywords_text, tokenize='unicode61');

            CREATE TABLE experiment_manifests (
                exp_key TEXT PRIMARY KEY,
                exp_id TEXT NOT NULL,
                repo TEXT NOT NULL,
                chunks_count INTEGER NOT NULL,
                sample_chunk_ids_json TEXT NOT NULL,
                artifact_types_json TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE experiment_fts USING fts5(exp_key, exp_id, repo, tokenize='unicode61');

            CREATE TABLE artifact_manifests (
                artifact_key TEXT PRIMARY KEY,
                repo TEXT NOT NULL,
                direction_path TEXT NOT NULL,
                source TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                chunks_count INTEGER NOT NULL,
                has_superseded INTEGER NOT NULL,
                head_chunk_id TEXT NOT NULL,
                keywords_text TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE artifact_fts USING fts5(artifact_key, repo, source, artifact_type, keywords_text, tokenize='unicode61');

            CREATE INDEX idx_dir_repo ON direction_manifests(repo);
            CREATE INDEX idx_exp_repo ON experiment_manifests(repo);
            CREATE INDEX idx_art_repo_dir ON artifact_manifests(repo, direction_path);
            CREATE INDEX idx_art_type ON artifact_manifests(artifact_type);
            """
        )

        snap_r = src.execute("SELECT value FROM metadata WHERE key='snapshot'").fetchone()
        snapshot = str(snap_r[0]) if snap_r else ""
        uniq_tok_r = src.execute("SELECT value FROM metadata WHERE key='unique_bonsai_tokens'").fetchone()
        unique_tokens = int(uniq_tok_r[0]) if uniq_tok_r else 0

        # Aggregate repositories, directions, artifacts, and detected experiments in one linear streaming pass!
        repo_sources: dict[str, list[str]] = defaultdict(list)
        dir_sources: dict[tuple[str, str], list[str]] = defaultdict(list)
        dir_chunks: Counter[tuple[str, str]] = Counter()
        art_chunks: Counter[tuple[str, str]] = Counter()
        art_meta: dict[tuple[str, str], dict[str, Any]] = {}
        exp_chunks: dict[tuple[str, str], list[str]] = defaultdict(list)
        exp_atypes: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)

        total_chunks = 0
        # Stream lightweight metadata + snippet (first 400 chars) to keep 191M build fast (<25s)!
        cur = src.execute(
            """
            SELECT c.id, c.repo, c.source, c.artifact_type, c.section, c.is_superseded, c.ordinal,
                   substr(b.text, 1, 360) AS snippet
            FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
            """
        )
        for row in cur:
            total_chunks += 1
            cid = str(row["id"])
            repo = str(row["repo"])
            source = str(row["source"])
            atype = str(row["artifact_type"])
            section = str(row["section"])
            is_sup = int(row["is_superseded"] or 0)
            snippet = str(row["snippet"] or "")
            dpath = _direction_of(source)

            dir_chunks[(repo, dpath)] += 1
            ak = (repo, source)
            art_chunks[ak] += 1
            if ak not in art_meta:
                art_meta[ak] = {
                    "direction": dpath,
                    "artifact_type": atype,
                    "has_superseded": is_sup,
                    "head_chunk_id": cid,
                    "snippets": [source, section, snippet[:200]],
                }
                repo_sources[repo].append(f"{source} {section} {snippet[:120]}")
                dir_sources[(repo, dpath)].append(f"{source} {section} {snippet[:120]}")
            else:
                if is_sup:
                    art_meta[ak]["has_superseded"] = 1
                if int(row["ordinal"] or 0) == 0 and not is_sup:
                    art_meta[ak]["head_chunk_id"] = cid

            # Detect experiment IDs from source/snippet
            ids = extract_exact_identifiers(snippet, repo=repo, source=source, max_per_type=6)
            for eid in ids.get("experiment_id", ()):
                ek = (repo, eid.upper())
                if len(exp_chunks[ek]) < 24:
                    exp_chunks[ek].append(cid)
                exp_atypes[ek][atype] += 1

        # 1. Insert Repo Manifests
        proj_rows = {
            str(r["repo"]): dict(r)
            for r in src.execute("SELECT repo, commit_sha, chunks_count, unique_bonsai_tokens, artifact_counts_json FROM projects").fetchall()
        }
        all_repos = sorted(set(proj_rows.keys()) | set(repo_sources.keys()))
        for repo in all_repos:
            pm = proj_rows.get(repo, {})
            kws = " ".join(_top_keywords(repo_sources.get(repo, ()), limit=48))
            dst.execute(
                "INSERT INTO repo_manifests VALUES(?,?,?,?,?,?)",
                (
                    repo,
                    str(pm.get("commit_sha") or ""),
                    int(pm.get("chunks_count") or 0),
                    int(pm.get("unique_bonsai_tokens") or 0),
                    str(pm.get("artifact_counts_json") or "{}"),
                    kws,
                ),
            )
            dst.execute("INSERT INTO repo_fts(repo, keywords_text) VALUES(?, ?)", (repo, kws))

        # 2. Insert Direction Manifests
        for (repo, dpath), srcs in sorted(dir_sources.items()):
            did = f"{repo}::{dpath}"
            kws = " ".join(_top_keywords(srcs, limit=28))
            dst.execute(
                "INSERT INTO direction_manifests VALUES(?,?,?,?,?,?)",
                (did, repo, dpath, len(srcs), int(dir_chunks[(repo, dpath)]), kws),
            )
            dst.execute("INSERT INTO direction_fts(direction_id, repo, direction_path, keywords_text) VALUES(?,?,?,?)", (did, repo, dpath, kws))

        # 3. Insert Experiment Manifests
        for (repo, eid), cids in sorted(exp_chunks.items()):
            ekey = f"{repo}::{eid}"
            dst.execute(
                "INSERT INTO experiment_manifests VALUES(?,?,?,?,?,?)",
                (ekey, eid, repo, len(cids), wire(cids[:16]), wire(dict(exp_atypes[(repo, eid)]))),
            )
            dst.execute("INSERT INTO experiment_fts(exp_key, exp_id, repo) VALUES(?,?,?)", (ekey, eid, repo))

        # 4. Insert Artifact Manifests
        for (repo, source), meta in sorted(art_meta.items()):
            akey = f"{repo}::{source}"
            kws = " ".join(_top_keywords(meta["snippets"], limit=20))
            dst.execute(
                "INSERT INTO artifact_manifests VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    akey,
                    repo,
                    meta["direction"],
                    source,
                    meta["artifact_type"],
                    int(art_chunks[(repo, source)]),
                    int(meta["has_superseded"]),
                    meta["head_chunk_id"],
                    kws,
                ),
            )
            dst.execute(
                "INSERT INTO artifact_fts(artifact_key, repo, source, artifact_type, keywords_text) VALUES(?,?,?,?,?)",
                (akey, repo, source, meta["artifact_type"], kws),
            )

        # 5. Insert Program Manifest
        dst.execute(
            "INSERT INTO program_manifest VALUES(?,?,?,?,?,?,?,?,?)",
            (
                digest(f"{program_name}:{snapshot}")[:16],
                program_name,
                snapshot,
                len(all_repos),
                len(dir_sources),
                len(exp_chunks),
                len(art_meta),
                total_chunks,
                unique_tokens,
            ),
        )
        dst.commit()
    finally:
        src.close()
        dst.close()

    if dst_p.exists():
        dst_p.unlink()
    tmp_p.replace(dst_p)
    elapsed_s = round(time.perf_counter() - t0, 2)
    return {
        "schema": "pockettl0n.hierarchy_sidecar_build.v1",
        "corpus_snapshot": snapshot,
        "repos_count": len(all_repos),
        "directions_count": len(dir_sources),
        "experiments_count": len(exp_chunks),
        "artifacts_count": len(art_meta),
        "chunks_count": total_chunks,
        "unique_bonsai_tokens": unique_tokens,
        "sidecar_bytes": dst_p.stat().st_size,
        "sidecar_mb": round(dst_p.stat().st_size / (1024 * 1024), 2),
        "build_seconds": elapsed_s,
    }


def classify_specialized_query_path(query: str, *, known_repos: Sequence[str] = ()) -> dict[str, Any]:
    """Classify a research query into one of the six specialized PTL-06 query paths."""
    prof = classify_query_profile(query, known_repos=known_repos)
    pq = prof["parsed_query"]
    qlow = query.lower()
    exact_pairs = extract_query_exact_identifiers(query)

    if pq.get("wants_counterevidence") or any(w in qlow for w in ("contradict", "conflict", "falsif", "failed", "negative result", "abandoned", "supersed")):
        path = "conflict_and_supersession"
    elif pq.get("wants_historical_comparison") or any(w in qlow for w in ("history", "evolution", "timeline", "over time", "previous revision", "prior version", "reconstruct")):
        path = "historical_reconstruction"
    elif pq.get("wants_cross_repo") or len(pq.get("named_repos") or []) >= 2 or any(w in qlow for w in ("across repos", "cross-repo", "depends on", "dependency", "downstream")):
        path = "cross_repo_dependency"
    elif exact_pairs or pq.get("wants_lean") or len(pq.get("symbols") or []) >= 1 or len(pq.get("file_paths") or []) >= 1:
        # Distinguish numerical measurement queries vs pure exact IDs
        if pq.get("wants_measurement") and not any(t in ("lean_theorem", "commit_hash") for t, _ in exact_pairs):
            path = "numerical_result"
        else:
            path = "exact_identifier"
    elif pq.get("wants_measurement") or any(w in qlow for w in ("metric", "accuracy", "latency", "throughput", "vram", "tokens", "score", "delta", "benchmark")):
        path = "numerical_result"
    else:
        path = "conceptual_question"

    return {
        "query_path": path,
        "exact_id_pairs": exact_pairs,
        "parsed_query": pq,
        "query_class": prof.get("query_class", "conceptual"),
    }


class HierarchicalResearchRouter:
    """Routes queries through Program -> Repo -> Direction -> Experiment -> Artifact -> Chunk."""

    def __init__(self, retriever: DualLoopRetriever, hierarchy_db_path: str | Path) -> None:
        self.retriever = retriever
        self.index = retriever.index
        self.h_path = Path(hierarchy_db_path)
        self.hdb = sqlite3.connect(f"file:{self.h_path}?mode=ro", uri=True)
        self.hdb.row_factory = sqlite3.Row
        row = self.hdb.execute("SELECT * FROM program_manifest LIMIT 1").fetchone()
        self.program_manifest = dict(row) if row else {}

    def close(self) -> None:
        self.hdb.close()

    @staticmethod
    def _fts_or_query(text: str, *, max_terms: int = 8) -> str:
        toks = [t for t in _TOK_RE.findall(text.lower()) if t not in _STOP and len(t) >= 3]
        uniq = list(dict.fromkeys(toks))[:max_terms]
        if not uniq:
            return ""
        return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in uniq)

    def route_hierarchy(
        self,
        query: str,
        *,
        max_repos: int = 4,
        max_artifacts: int = 12,
    ) -> dict[str, Any]:
        """Select top relevant repos, directions, experiments, and artifacts BEFORE flat retrieval."""
        info = classify_specialized_query_path(query, known_repos=self.retriever.known_repos)
        pq = info["parsed_query"]
        named_repos = list(pq.get("named_repos") or [])
        fts_q = self._fts_or_query(query, max_terms=10)

        # Level 2: Repository routing (explicitly named repos + FTS over repo manifests)
        selected_repos: list[str] = list(dict.fromkeys(named_repos))
        if fts_q and len(selected_repos) < max_repos:
            try:
                rows = self.hdb.execute(
                    "SELECT repo FROM repo_fts WHERE repo_fts MATCH ? ORDER BY bm25(repo_fts) LIMIT ?",
                    (fts_q, max_repos * 2),
                ).fetchall()
                for r in rows:
                    rn = str(r["repo"])
                    if rn not in selected_repos:
                        selected_repos.append(rn)
                        if len(selected_repos) >= max_repos:
                            break
            except sqlite3.OperationalError:
                pass

        # Level 3: Direction routing within candidate repos
        directions: list[dict[str, Any]] = []
        if fts_q:
            try:
                if selected_repos:
                    ph = ",".join("?" for _ in selected_repos)
                    rows = self.hdb.execute(
                        f"SELECT direction_id, repo, direction_path FROM direction_fts "
                        f"WHERE direction_fts MATCH ? AND repo IN ({ph}) ORDER BY bm25(direction_fts) LIMIT 8",
                        [fts_q, *selected_repos],
                    ).fetchall()
                else:
                    rows = self.hdb.execute(
                        "SELECT direction_id, repo, direction_path FROM direction_fts "
                        "WHERE direction_fts MATCH ? ORDER BY bm25(direction_fts) LIMIT 8",
                        (fts_q,),
                    ).fetchall()
                directions = [dict(r) for r in rows]
            except sqlite3.OperationalError:
                pass

        # Level 4: Experiment manifest lookup
        experiments: list[dict[str, Any]] = []
        exp_seed_chunks: list[str] = []
        exp_ids = [val.upper() for t, val in info["exact_id_pairs"] if t == "experiment_id"]
        if exp_ids:
            ph = ",".join("?" for _ in exp_ids)
            rows = self.hdb.execute(
                f"SELECT exp_key, exp_id, repo, sample_chunk_ids_json FROM experiment_manifests WHERE exp_id IN ({ph}) LIMIT 12",
                exp_ids,
            ).fetchall()
            for r in rows:
                experiments.append({"exp_key": r["exp_key"], "exp_id": r["exp_id"], "repo": r["repo"]})
                if r["repo"] not in selected_repos and len(selected_repos) < max_repos + 2:
                    selected_repos.append(str(r["repo"]))
                import json as _json
                exp_seed_chunks.extend(_json.loads(r["sample_chunk_ids_json"])[:4])

        # Level 5: Artifact manifest lookup (filtered by selected repos when available!)
        artifacts: list[dict[str, Any]] = []
        artifact_seed_chunks: list[str] = []
        if fts_q:
            try:
                if selected_repos:
                    ph = ",".join("?" for _ in selected_repos)
                    rows = self.hdb.execute(
                        f"SELECT artifact_key, repo, source, artifact_type FROM artifact_fts "
                        f"WHERE artifact_fts MATCH ? AND repo IN ({ph}) ORDER BY bm25(artifact_fts) LIMIT ?",
                        [fts_q, *selected_repos, max_artifacts],
                    ).fetchall()
                else:
                    rows = self.hdb.execute(
                        "SELECT artifact_key, repo, source, artifact_type FROM artifact_fts "
                        "WHERE artifact_fts MATCH ? ORDER BY bm25(artifact_fts) LIMIT ?",
                        (fts_q, max_artifacts),
                    ).fetchall()
                akeys = [str(r["artifact_key"]) for r in rows]
                if akeys:
                    ph2 = ",".join("?" for _ in akeys)
                    m_rows = self.hdb.execute(
                        f"SELECT artifact_key, repo, direction_path, source, artifact_type, head_chunk_id, has_superseded "
                        f"FROM artifact_manifests WHERE artifact_key IN ({ph2})",
                        akeys,
                    ).fetchall()
                    by_ak = {str(r["artifact_key"]): dict(r) for r in m_rows}
                    for ak in akeys:
                        if ak in by_ak:
                            artifacts.append(by_ak[ak])
                            artifact_seed_chunks.append(str(by_ak[ak]["head_chunk_id"]))
            except sqlite3.OperationalError:
                pass

        # Compute exact corpus search-space reduction ratio!
        total_repos = max(1, int(self.program_manifest.get("repos_count") or len(self.retriever.known_repos) or 1))
        total_chunks = max(1, int(self.program_manifest.get("chunks_count") or 1))
        routed_chunks = total_chunks
        if selected_repos:
            ph = ",".join("?" for _ in selected_repos)
            rc = self.hdb.execute(
                f"SELECT COALESCE(SUM(chunks_count), 0) FROM repo_manifests WHERE repo IN ({ph})",
                selected_repos,
            ).fetchone()
            if rc and int(rc[0]) > 0:
                routed_chunks = int(rc[0])

        return {
            "query_path": info["query_path"],
            "selected_repos": selected_repos,
            "directions": directions,
            "experiments": experiments,
            "artifacts": artifacts,
            "seed_chunk_ids": list(dict.fromkeys(exp_seed_chunks + artifact_seed_chunks)),
            "total_repos": total_repos,
            "total_chunks": total_chunks,
            "routed_chunks": routed_chunks,
            "search_space_reduction_ratio": round(1.0 - (routed_chunks / total_chunks), 4),
        }

    def search_hierarchical(
        self,
        query: str,
        *,
        limit: int = 24,
        max_repos: int = 3,
        include_superseded: bool = True,
    ) -> dict[str, Any]:
        """Execute specialized 6-level hierarchical retrieval with matched candidate budget."""
        t0 = time.perf_counter()
        route = self.route_hierarchy(query, max_repos=max_repos, max_artifacts=12)
        qpath = route["query_path"]
        repos = route["selected_repos"]

        rrf: dict[str, float] = defaultdict(float)
        by_id: dict[str, dict[str, Any]] = {}

        def _absorb(items: Sequence[Mapping[str, Any]], weight: float, k_rrf: float = 35.0) -> None:
            for rank, ch in enumerate(items, 1):
                cid = str(ch["id"])
                if cid not in by_id:
                    by_id[cid] = dict(ch)
                rrf[cid] += weight / (k_rrf + rank)

        # 1. Always inject direct hierarchy manifest seed chunks (experiment & artifact heads)
        if route["seed_chunk_ids"]:
            seed_map = self.index.get_chunks(route["seed_chunk_ids"][:16])
            seed_list = [dict(seed_map[cid], retrieval_source="hierarchy_manifest") for cid in route["seed_chunk_ids"][:16] if cid in seed_map]
            _absorb(seed_list, weight=1.15, k_rrf=25.0)

        # 2. Always check O(log N) exact-ID sidecar when available (fast ~5-14ms even on 191M!)
        if self.retriever.exact_index is not None:
            ex_hits = self.retriever.search_exact_ids(query, limit=min(limit, 16), include_superseded=include_superseded)
            _absorb(ex_hits, weight=1.55 if qpath == "exact_identifier" else 1.25, k_rrf=20.0)

        # 3. Specialized per-path scoped retrieval (pruned to routed repos!)
        per_repo_lim = max(8, limit // max(1, min(len(repos), max_repos)))
        if repos:
            for r_idx, repo_name in enumerate(repos[:max_repos]):
                w_repo = 1.0 / (1.0 + 0.15 * r_idx)
                atype_filter = None
                if qpath == "numerical_result":
                    # Run general + receipt/report boosted search inside repo
                    r_hits = self.retriever.base.search_lexical(query, limit=per_repo_lim, repo=repo_name, include_superseded=include_superseded)
                    _absorb(r_hits, weight=1.0 * w_repo)
                    rec_hits = self.retriever.base.search_lexical(query, limit=max(4, per_repo_lim // 2), repo=repo_name, artifact_type="receipt", include_superseded=include_superseded)
                    _absorb(rec_hits, weight=0.75 * w_repo)
                elif qpath == "conceptual_question" and self.retriever.base.dense is not None:
                    h_hits = self.retriever.base.search_hybrid(query, limit=per_repo_lim, repo=repo_name, include_superseded=include_superseded)
                    _absorb(h_hits, weight=1.1 * w_repo)
                else:
                    r_hits = self.retriever.base.search_lexical(query, limit=per_repo_lim, repo=repo_name, artifact_type=atype_filter, include_superseded=include_superseded)
                    _absorb(r_hits, weight=1.05 * w_repo)
        else:
            # Fallback to global lexical when hierarchy couldn't narrow repos
            g_hits = self.retriever.base.search_lexical(query, limit=limit, include_superseded=include_superseded)
            _absorb(g_hits, weight=1.0)

        # 4. Path-specific structural graph / revision / conflict expansion
        top_seed_ids = [cid for cid, _ in sorted(rrf.items(), key=lambda x: -x[1])[:8]]
        if qpath == "cross_repo_dependency" and top_seed_ids:
            dep_hits = self.retriever.traverse_typed_dependencies(top_seed_ids, limit=12)
            _absorb(dep_hits, weight=1.10, k_rrf=30.0)
        elif qpath in ("conflict_and_supersession", "historical_reconstruction") and top_seed_ids:
            rev_hits = self.retriever.retrieve_revisions_and_counterevidence(top_seed_ids, query, limit=12)
            _absorb(rev_hits, weight=1.20, k_rrf=28.0)

        ordered = sorted(rrf.items(), key=lambda x: (-x[1], x[0]))[:limit]
        results: list[dict[str, Any]] = []
        for rank, (cid, sc) in enumerate(ordered, 1):
            item = dict(by_id[cid])
            item["retrieval_score"] = round(sc, 6)
            item["rank"] = rank
            results.append(item)

        return {
            "results": results,
            "route": route,
            "query_path": qpath,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
