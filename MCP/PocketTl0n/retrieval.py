"""Phase D: Persistent CPU/SSD-backed hybrid retrieval and typed research graph engine.

Compares:
- ``lexical``: SQLite FTS5 / BM25 over chunks + metadata.
- ``dense``: Local CPU dense embeddings (``BAAI/bge-small-en-v1.5`` 384-d float16
  memmapped sidecar, or deterministic ``hash-384`` for zero-model unit tests)
  keeping the RTX 5080 100% free for Bonsai 2.5 27B.
- ``hybrid``: Reciprocal Rank Fusion (RRF, k=60) combining lexical + dense.
- ``graph``: Hybrid RRF expanded over the 9 explicit typed research-graph edges
  (``supports``, ``contradicts``, ``supersedes``, ``reproduces``, ``depends_on``,
  ``proves``, ``falsifies``, ``implements``, ``benchmarks``), surfacing both
  supporting dependencies and counterevidence / superseding revisions.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - stdlib-only CI fallback
    np = None  # type: ignore[assignment]

from .store import EDGE_TYPES, ResearchIndex, wire

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)
DEFAULT_DENSE_MODEL = "BAAI/bge-small-en-v1.5"


class BaseEmbedder:
    model_id: str = "base"
    dim: int = 384

    def encode_docs(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        raise NotImplementedError

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_docs([query], batch_size=1)[0]


class HashEmbedder(BaseEmbedder):
    """Deterministic zero-dependency 384-d signed feature-hash embedder (for unit tests)."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.model_id = f"hash-{dim}"

    def encode_docs(self, texts: list[str], batch_size: int = 64) -> Any:
        if np is None:
            rows: list[list[float]] = []
            for text in texts:
                vec = [0.0] * self.dim
                toks = _TOKEN_RE.findall(text.lower())
                for tok in toks[:512]:
                    h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                    vec[h % self.dim] += 1.0 if ((h >> 16) & 1) else -1.0
                    if len(tok) >= 5:
                        for k in range(0, min(len(tok) - 2, 12), 2):
                            tri = tok[k : k + 3]
                            th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16)
                            vec[th % self.dim] += 0.35 * (1.0 if ((th >> 8) & 1) else -1.0)
                norm = math.sqrt(sum(v * v for v in vec))
                if norm > 0:
                    vec = [v / norm for v in vec]
                rows.append(vec)
            return rows
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            toks = _TOKEN_RE.findall(text.lower())
            if not toks:
                continue
            vec = out[i]
            # Unigrams + character trigrams for subword recall
            for tok in toks[:512]:
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
                idx = h % self.dim
                sign = 1.0 if ((h >> 16) & 1) else -1.0
                vec[idx] += sign
                if len(tok) >= 5:
                    for k in range(0, min(len(tok) - 2, 12), 2):
                        tri = tok[k : k + 3]
                        th = int(hashlib.blake2b(tri.encode("utf-8"), digest_size=4).hexdigest(), 16)
                        vec[th % self.dim] += 0.35 * (1.0 if ((th >> 8) & 1) else -1.0)
            norm = float(np.linalg.norm(vec))
            if norm > 0:
                vec /= norm
        return out


class LocalSentenceEmbedder(BaseEmbedder):
    """CPU-only local dense embedding model (keeps GPU 100% resident for Bonsai)."""

    def __init__(self, model_name: str = DEFAULT_DENSE_MODEL, max_chars: int = 1024, max_seq_length: int = 256):
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(min(10, max(1, (os.cpu_count() or 4) // 2)))
        self.model_id = model_name
        self.max_chars = max_chars
        self._model = SentenceTransformer(model_name, device="cpu")
        self._model.max_seq_length = max_seq_length
        get_dim = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def encode_docs(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        clipped = [t[: self.max_chars] for t in texts]
        vecs = self._model.encode(
            clipped,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        return self.encode_queries([query], batch_size=1)[0]

    def encode_queries(self, queries: list[str], batch_size: int = 64) -> np.ndarray:
        # Standard BGE query instruction prefix for retrieval
        prefix = (
            "Represent this sentence for searching relevant passages: "
            if "bge-" in self.model_id.lower()
            else ""
        )
        prefixed = [prefix + q[: self.max_chars] for q in queries]
        vecs = self._model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vecs, dtype=np.float32)


def make_embedder(model_name: str = DEFAULT_DENSE_MODEL) -> BaseEmbedder:
    if model_name.startswith("hash"):
        parts = model_name.split("-")
        dim = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 384
        return HashEmbedder(dim=dim)
    return LocalSentenceEmbedder(model_name)


class DenseIndex:
    """SSD-backed float16 memmapped dense vector sidecar bound to a corpus snapshot.

    Stores vectors per unique ``content_sha256`` blob (matching blob deduplication)
    so identical text across revisions is only embedded once, then maps back to all
    chunk occurrences in SQLite.
    """

    def __init__(self, sidecar_dir: str | Path, embedder: BaseEmbedder | None = None, *, cache_queries: bool = False):
        self.dir = Path(sidecar_dir).resolve()
        self.meta_path = self.dir / "dense_meta.json"
        self.vec_path = self.dir / "blobs.f16.npy"
        self.json_vec_path = self.dir / "blobs.f32.json"
        self.sha_path = self.dir / "blob_shas.json"
        self.meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.blob_shas: list[str] = json.loads(self.sha_path.read_text(encoding="utf-8"))
        if np is not None and self.vec_path.is_file():
            self.vectors: Any = np.load(self.vec_path, mmap_mode="r")
        else:
            self.vectors = json.loads(self.json_vec_path.read_text(encoding="utf-8"))
        self._embedder = embedder
        self._cache_queries = bool(cache_queries)
        self._query_cache: dict[tuple[str, int], list[tuple[float, str]]] = {}
        self._qvec_cache: dict[str, Any] = {}

    def precompute_query_vectors(self, queries: list[str], batch_size: int = 64) -> int:
        """Batch-encode unique queries into ``_qvec_cache`` to avoid redundant CPU forward passes."""
        unique = [q for q in dict.fromkeys(queries) if q not in self._qvec_cache]
        if not unique:
            return 0
        emb = self._get_embedder()
        if hasattr(emb, "encode_queries") and np is not None:
            mat = emb.encode_queries(unique, batch_size=batch_size)
            for q, v in zip(unique, mat):
                self._qvec_cache[q] = np.asarray(v, dtype=np.float32)
        else:
            for q in unique:
                v = emb.encode_query(q)
                self._qvec_cache[q] = np.asarray(v, dtype=np.float32) if np is not None else v
        return len(unique)

    def close(self) -> None:
        mm = getattr(self.vectors, "_mmap", None)
        if mm is not None:
            mm.close()
        self.vectors = np.zeros((0, 0), dtype=np.float16) if np is not None else []

    @property
    def model_id(self) -> str:
        return str(self.meta["model_id"])

    @property
    def snapshot(self) -> str:
        return str(self.meta["snapshot"])

    def _get_embedder(self) -> BaseEmbedder:
        if self._embedder is None:
            self._embedder = make_embedder(self.model_id)
        return self._embedder

    @classmethod
    def build(
        cls,
        index: ResearchIndex,
        sidecar_dir: str | Path,
        *,
        embedder: BaseEmbedder | None = None,
        model_name: str = DEFAULT_DENSE_MODEL,
        batch_size: int = 128,
        max_blobs: int | None = None,
    ) -> dict[str, Any]:
        """Encode unique blobs on CPU and write float16 memmap sidecar to SSD."""
        out_dir = Path(sidecar_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        emb = embedder or make_embedder(model_name)

        t0 = time.perf_counter()
        sql = "SELECT content_sha256, text FROM blobs ORDER BY content_sha256 ASC"
        if max_blobs is not None:
            sql += f" LIMIT {int(max_blobs)}"
        rows = index.db.execute(sql).fetchall()
        shas = [r["content_sha256"] for r in rows]
        n = len(shas)
        dim = emb.dim

        vec_path = out_dir / "blobs.f16.npy"
        json_vec_path = out_dir / "blobs.f32.json"
        sha_path = out_dir / "blob_shas.json"
        meta_path = out_dir / "dense_meta.json"
        if np is not None:
            vecs = np.zeros((n, dim), dtype=np.float16)
            for start in range(0, n, batch_size):
                batch_texts = [rows[j]["text"] for j in range(start, min(n, start + batch_size))]
                enc = emb.encode_docs(batch_texts, batch_size=batch_size)
                vecs[start : start + len(batch_texts)] = np.asarray(enc, dtype=np.float16)
            np.save(vec_path, vecs)
            vec_bytes = vec_path.stat().st_size
            dtype_name = "float16"
        else:
            all_vecs: list[list[float]] = []
            for start in range(0, n, batch_size):
                batch_texts = [rows[j]["text"] for j in range(start, min(n, start + batch_size))]
                all_vecs.extend(emb.encode_docs(batch_texts, batch_size=batch_size))
            json_vec_path.write_text(wire(all_vecs), encoding="utf-8")
            vec_bytes = json_vec_path.stat().st_size
            dtype_name = "json_f32"
        sha_path.write_text(wire(shas), encoding="utf-8")
        elapsed = time.perf_counter() - t0
        meta = {
            "snapshot": index.snapshot,
            "model_id": emb.model_id,
            "dim": dim,
            "blobs_indexed": n,
            "dtype": dtype_name,
            "build_seconds": round(elapsed, 3),
            "vec_bytes": vec_bytes,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        return meta

    def search_blobs(self, query: str, top_k: int = 64) -> list[tuple[float, str]]:
        if len(self.blob_shas) == 0:
            return []
        cache_key = (query, int(top_k))
        if self._cache_queries and cache_key in self._query_cache:
            return list(self._query_cache[cache_key])
        if np is None or isinstance(self.vectors, list):
            qvec = self._qvec_cache.get(query)
            if qvec is None:
                qvec = self._get_embedder().encode_query(query)
                if self._cache_queries:
                    self._qvec_cache[query] = qvec
            scored = [
                (float(sum(a * b for a, b in zip(row, qvec))), sha)
                for row, sha in zip(self.vectors, self.blob_shas)
            ]
            scored.sort(key=lambda x: (-x[0], x[1]))
            res_list = scored[:top_k]
            if self._cache_queries:
                self._query_cache[cache_key] = list(res_list)
            return res_list
        qvec = self._qvec_cache.get(query)
        if qvec is None:
            qvec = self._get_embedder().encode_query(query).astype(np.float32)
            if self._cache_queries:
                self._qvec_cache[query] = qvec
        # Stream in 4K-row blocks (~6 MiB peak) so RAM stays tiny even alongside 100K LLM servers
        n = len(self.blob_shas)
        k = min(top_k, n)
        best_scores = np.full(0, -1e9, dtype=np.float32)
        best_idx = np.zeros(0, dtype=np.int64)
        block = 4096
        for start in range(0, n, block):
            end = min(n, start + block)
            chunk_mat = np.asarray(self.vectors[start:end], dtype=np.float32)
            scores = chunk_mat @ qvec
            if len(scores) > k:
                part = np.argpartition(scores, -k)[-k:]
                cand_s = scores[part]
                cand_i = part + start
            else:
                cand_s = scores
                cand_i = np.arange(start, end, dtype=np.int64)
            merged_s = np.concatenate([best_scores, cand_s])
            merged_i = np.concatenate([best_idx, cand_i])
            if len(merged_s) > k:
                top_local = np.argpartition(merged_s, -k)[-k:]
                best_scores = merged_s[top_local]
                best_idx = merged_i[top_local]
            else:
                best_scores = merged_s
                best_idx = merged_i

        order = np.argsort(-best_scores)
        res_list = [(float(best_scores[j]), self.blob_shas[int(best_idx[j])]) for j in order]
        if self._cache_queries:
            self._query_cache[cache_key] = list(res_list)
        return res_list


class HybridRetriever:
    """Unified CPU/SSD retrieval engine: lexical, dense, hybrid RRF, and typed graph."""

    def __init__(
        self,
        index: ResearchIndex,
        dense: DenseIndex | None = None,
        *,
        rrf_k: int = 60,
        cache_searches: bool = False,
    ):
        self.index = index
        self.dense = dense
        self.rrf_k = rrf_k
        self._cache_searches = bool(cache_searches)
        self._lex_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self._den_cache: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
        self._telemetry: dict[str, int] = {
            "backend_lexical_searches": 0,
            "backend_dense_searches": 0,
            "graph_traversals": 0,
            "cache_hits": 0,
            "candidate_exposures": 0,
        }
        if dense is not None and dense.snapshot != index.snapshot:
            raise ValueError(
                f"dense sidecar snapshot {dense.snapshot} != corpus snapshot {index.snapshot}"
            )

    @property
    def cache_searches(self) -> bool:
        return self._cache_searches

    def reset_telemetry(self) -> None:
        for k in self._telemetry:
            self._telemetry[k] = 0

    def telemetry_snapshot(self) -> dict[str, int]:
        return dict(self._telemetry)

    def _chunks_for_shas(
        self,
        scored_shas: list[tuple[float, str]],
        *,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
        limit: int = 64,
    ) -> list[tuple[float, dict[str, Any]]]:
        if not scored_shas:
            return []
        sha_score = {sha: sc for sc, sha in scored_shas}
        shas = [sha for _, sha in scored_shas]
        where = [f"c.content_sha256 IN ({','.join('?' for _ in shas)})"]
        params: list[Any] = list(shas)
        if repo:
            where.append("c.repo = ?")
            params.append(repo)
        if artifact_type:
            where.append("c.artifact_type = ?")
            params.append(artifact_type)
        if not include_superseded:
            where.append("c.is_superseded = 0")
        rows = self.index.db.execute(
            f"""
            SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
            FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
            WHERE {' AND '.join(where)}
            """,
            params,
        ).fetchall()
        hits = []
        for r in rows:
            ch = self.index._chunk_from_row(r)
            hits.append((sha_score[ch["content_sha256"]], ch))
        hits.sort(key=lambda x: (-x[0], x[1]["id"]))
        return hits[:limit]

    def search_lexical(
        self,
        query: str,
        *,
        limit: int = 32,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        ckey = (query, int(limit), repo, artifact_type, bool(include_superseded))
        if self._cache_searches and ckey in self._lex_cache:
            self._telemetry["cache_hits"] += 1
            cached = [dict(x) for x in self._lex_cache[ckey]]
            self._telemetry["candidate_exposures"] += len(cached)
            return cached
        self._telemetry["backend_lexical_searches"] += 1
        rows = self.index.lexical_search(
            query,
            limit=limit,
            repo=repo,
            artifact_type=artifact_type,
            include_superseded=include_superseded,
        )
        out = []
        for rank, (score, ch) in enumerate(rows, 1):
            item = dict(ch)
            item["retrieval_score"] = round(score, 6)
            item["retrieval_source"] = "lexical"
            item["rank"] = rank
            out.append(item)
        self._telemetry["candidate_exposures"] += len(out)
        if self._cache_searches:
            self._lex_cache[ckey] = [dict(x) for x in out]
        return out

    def search_dense(
        self,
        query: str,
        *,
        limit: int = 32,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        if self.dense is None:
            raise RuntimeError("dense index is not attached to this retriever")
        ckey = (query, int(limit), repo, artifact_type, bool(include_superseded))
        if self._cache_searches and ckey in self._den_cache:
            self._telemetry["cache_hits"] += 1
            cached = [dict(x) for x in self._den_cache[ckey]]
            self._telemetry["candidate_exposures"] += len(cached)
            return cached
        self._telemetry["backend_dense_searches"] += 1
        blob_hits = self.dense.search_blobs(query, top_k=max(limit * 2, 64))
        rows = self._chunks_for_shas(
            blob_hits,
            repo=repo,
            artifact_type=artifact_type,
            include_superseded=include_superseded,
            limit=limit,
        )
        out = []
        for rank, (score, ch) in enumerate(rows, 1):
            item = dict(ch)
            item["retrieval_score"] = round(score, 6)
            item["retrieval_source"] = "dense"
            item["rank"] = rank
            out.append(item)
        self._telemetry["candidate_exposures"] += len(out)
        if self._cache_searches:
            self._den_cache[ckey] = [dict(x) for x in out]
        return out

    def search_hybrid(
        self,
        query: str,
        *,
        limit: int = 32,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        lex = self.search_lexical(
            query,
            limit=max(limit * 2, 48),
            repo=repo,
            artifact_type=artifact_type,
            include_superseded=include_superseded,
        )
        if self.dense is None:
            return lex[:limit]
        den = self.search_dense(
            query,
            limit=max(limit * 2, 48),
            repo=repo,
            artifact_type=artifact_type,
            include_superseded=include_superseded,
        )
        rrf: dict[str, float] = {}
        chunks: dict[str, dict[str, Any]] = {}
        sources: dict[str, set[str]] = {}
        for rank, item in enumerate(lex, 1):
            cid = item["id"]
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            chunks[cid] = item
            sources.setdefault(cid, set()).add("lexical")
        for rank, item in enumerate(den, 1):
            cid = item["id"]
            rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (self.rrf_k + rank)
            chunks.setdefault(cid, item)
            sources.setdefault(cid, set()).add("dense")

        ranked = sorted(rrf.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
        out = []
        for rank, (cid, sc) in enumerate(ranked, 1):
            item = dict(chunks[cid])
            item["retrieval_score"] = round(sc, 6)
            item["retrieval_source"] = "+".join(sorted(sources[cid]))
            item["rank"] = rank
            out.append(item)
        return out

    def expand_graph(
        self,
        seed_ids: list[str],
        *,
        max_hops: int = 2,
        edge_types: list[str] | None = None,
        max_nodes: int = 64,
    ) -> dict[str, Any]:
        """BFS over the typed research graph, resolving claim/chunk IDs to chunks."""
        self._telemetry["graph_traversals"] += 1
        visited: set[str] = set(seed_ids)
        frontier: list[str] = list(seed_ids)
        collected_edges: list[dict[str, Any]] = []
        seen_edges: set[str] = set()
        hop_of: dict[str, int] = {sid: 0 for sid in seed_ids}

        # Include claims whose primary_evidence_id is in seed_ids so claim edges are traversed!
        if seed_ids:
            ph = ",".join("?" for _ in seed_ids[:200])
            crows = self.index.db.execute(
                f"SELECT claim_id, primary_evidence_id FROM claims WHERE primary_evidence_id IN ({ph})",
                seed_ids[:200],
            ).fetchall()
            for r in crows:
                cid = r["claim_id"]
                if cid not in visited:
                    visited.add(cid)
                    frontier.append(cid)
                    hop_of[cid] = 0

        for hop in range(1, max_hops + 1):
            if not frontier or len(visited) >= max_nodes * 2:
                break
            edges = self.index.get_edges(
                frontier[:128], edge_types=edge_types, direction="both", limit=256
            )
            next_frontier: list[str] = []
            for e in edges:
                if e["edge_id"] not in seen_edges:
                    seen_edges.add(e["edge_id"])
                    collected_edges.append(e)
                for node in (e["src_id"], e["dst_id"], e["evidence_id"]):
                    if node and node not in visited:
                        visited.add(node)
                        hop_of[node] = hop
                        next_frontier.append(node)
            frontier = next_frontier

        # Resolve any claim IDs encountered back to their primary_evidence_id chunks
        non_seed = [nid for nid in visited if nid not in set(seed_ids)]
        resolved_chunk_ids = set(non_seed)
        if non_seed:
            for i in range(0, len(non_seed), 200):
                batch = non_seed[i : i + 200]
                ph = ",".join("?" for _ in batch)
                for r in self.index.db.execute(
                    f"SELECT claim_id, primary_evidence_id FROM claims WHERE claim_id IN ({ph})",
                    batch,
                ).fetchall():
                    resolved_chunk_ids.add(r["primary_evidence_id"])
                    hop_of.setdefault(r["primary_evidence_id"], hop_of.get(r["claim_id"], 1))

        chunks_map = self.index.get_chunks(sorted(resolved_chunk_ids))
        neighbor_chunks = []
        for cid, ch in chunks_map.items():
            if cid in set(seed_ids):
                continue
            item = dict(ch)
            item["graph_hop"] = hop_of.get(cid, 1)
            neighbor_chunks.append(item)
        neighbor_chunks.sort(key=lambda c: (c["graph_hop"], c["id"]))
        return {
            "seed_ids": seed_ids,
            "max_hops": max_hops,
            "edges": collected_edges[: max_nodes * 2],
            "neighbor_chunks": neighbor_chunks[:max_nodes],
        }

    def search_graph(
        self,
        query: str,
        *,
        limit: int = 32,
        seed_k: int = 12,
        max_hops: int = 2,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        seeds = self.search_hybrid(
            query,
            limit=max(seed_k, min(limit, 24)),
            repo=repo,
            artifact_type=artifact_type,
            include_superseded=include_superseded,
        )
        seed_ids = [s["id"] for s in seeds[:seed_k]]
        exp = self.expand_graph(seed_ids, max_hops=max_hops, max_nodes=limit)
        # Also pull matching claims' primary evidence & neighbors
        claim_hits = self.index.search_claims(query, limit=8, repo=repo)
        claim_ev_ids = [c["primary_evidence_id"] for c in claim_hits]
        claim_chunks = self.index.get_chunks(claim_ev_ids)

        merged: dict[str, dict[str, Any]] = {}
        for item in seeds:
            merged[item["id"]] = item

        # Boost/append claim primary evidence
        for cl in claim_hits:
            ev_id = cl["primary_evidence_id"]
            if ev_id in claim_chunks:
                if ev_id in merged:
                    merged[ev_id]["retrieval_score"] = round(merged[ev_id]["retrieval_score"] + 0.015, 6)
                else:
                    ch = dict(claim_chunks[ev_id])
                    ch["retrieval_score"] = 0.018
                    ch["retrieval_source"] = "claim_index"
                    merged[ev_id] = ch

        # Append typed graph neighbors prioritizing contradicts/supersedes/falsifies/depends_on/proves
        edge_bonus = {}
        for e in exp["edges"]:
            etype = e["edge_type"]
            w = 0.014 if etype in ("contradicts", "supersedes", "falsifies", "depends_on", "proves") else 0.009
            for nid in (e["src_id"], e["dst_id"], e["evidence_id"]):
                if nid:
                    edge_bonus[nid] = max(edge_bonus.get(nid, 0.0), w)

        for nch in exp["neighbor_chunks"]:
            cid = nch["id"]
            if repo and nch["repo"] != repo and edge_bonus.get(cid, 0.0) < 0.012:
                # Keep strong cross-repo dependency/contradiction edges even if repo filter was set
                continue
            if not include_superseded and nch["is_superseded"]:
                continue
            hop_decay = 1.0 / max(1, nch.get("graph_hop", 1))
            sc = edge_bonus.get(cid, 0.008) * hop_decay
            if cid in merged:
                merged[cid]["retrieval_score"] = round(merged[cid]["retrieval_score"] + sc, 6)
                if "graph" not in merged[cid]["retrieval_source"]:
                    merged[cid]["retrieval_source"] += "+graph"
            else:
                nch["retrieval_score"] = round(sc, 6)
                nch["retrieval_source"] = f"graph_hop{nch.get('graph_hop', 1)}"
                merged[cid] = nch

        ranked = sorted(merged.values(), key=lambda x: (-x["retrieval_score"], x["id"]))[:limit]
        for rank, item in enumerate(ranked, 1):
            item["rank"] = rank
        return ranked

    def search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        limit: int = 32,
        repo: str | None = None,
        artifact_type: str | None = None,
        include_superseded: bool = True,
    ) -> list[dict[str, Any]]:
        if mode == "lexical":
            return self.search_lexical(
                query, limit=limit, repo=repo, artifact_type=artifact_type, include_superseded=include_superseded
            )
        if mode == "dense":
            return self.search_dense(
                query, limit=limit, repo=repo, artifact_type=artifact_type, include_superseded=include_superseded
            )
        if mode == "hybrid":
            return self.search_hybrid(
                query, limit=limit, repo=repo, artifact_type=artifact_type, include_superseded=include_superseded
            )
        if mode == "graph":
            return self.search_graph(
                query, limit=limit, repo=repo, artifact_type=artifact_type, include_superseded=include_superseded
            )
        raise ValueError(f"unsupported retrieval mode: {mode!r}")

    def get_counterevidence(
        self,
        *,
        chunk_id: str | None = None,
        claim_id: str | None = None,
        query: str | None = None,
        limit: int = 24,
    ) -> dict[str, Any]:
        """Discover contradicting, falsifying, and superseding evidence & claims."""
        seed_ids: list[str] = []
        if chunk_id:
            seed_ids.append(chunk_id)
        if claim_id:
            seed_ids.append(claim_id)
            row = self.index.db.execute(
                "SELECT primary_evidence_id FROM claims WHERE claim_id = ?", (claim_id,)
            ).fetchone()
            if row:
                seed_ids.append(row["primary_evidence_id"])
        if query and not seed_ids:
            for h in self.search_hybrid(query, limit=8):
                seed_ids.append(h["id"])
            for cl in self.index.search_claims(query, limit=8):
                seed_ids.append(cl["claim_id"])
                seed_ids.append(cl["primary_evidence_id"])

        seed_ids = list(dict.fromkeys(seed_ids))
        conflict_types = ["contradicts", "falsifies", "supersedes"]
        exp = self.expand_graph(seed_ids, max_hops=2, edge_types=conflict_types, max_nodes=limit)

        # Also search negative_result artifacts and disputed/falsified/superseded claims for query
        extra_chunks: dict[str, dict[str, Any]] = {c["id"]: c for c in exp["neighbor_chunks"]}
        conflict_claims: list[dict[str, Any]] = []
        if query:
            for neg in self.search_lexical(query, limit=8, artifact_type="negative_result"):
                extra_chunks.setdefault(neg["id"], neg)
            for st in ("contradicted", "disputed", "falsified", "superseded"):
                if st == "contradicted":
                    continue
                for cl in self.index.search_claims(query, limit=8, status=st):
                    conflict_claims.append(cl)
                    ev = self.index.get_chunk(cl["primary_evidence_id"])
                    if ev:
                        extra_chunks.setdefault(ev["id"], ev)

        # Include superseded_by pointers directly on seed chunks
        seed_chunks = self.index.get_chunks(seed_ids)
        for ch in seed_chunks.values():
            if ch.get("superseded_by"):
                sup = self.index.get_chunk(ch["superseded_by"])
                if sup:
                    extra_chunks.setdefault(sup["id"], sup)

        return {
            "snapshot": self.index.snapshot,
            "seed_ids": seed_ids,
            "conflict_edges": exp["edges"],
            "conflict_claims": conflict_claims[:limit],
            "counterevidence": list(extra_chunks.values())[:limit],
        }
