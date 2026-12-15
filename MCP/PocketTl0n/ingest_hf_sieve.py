"""Ingest sieved Hugging Face research datasets into an immutable PocketTl0n MCP database.

Reads an external JSON manifest (kept outside Git for private corpora), downloads approved
sieved JSONL/Lean artifacts using an external token file or HF_TOKEN env var (never printed
or committed), scrubs secrets/personal emails, joins source attribution where available,
chunks documents with exact Bonsai token accounting, extracts typed research claims and
graph edges, and writes an immutable PTL-02/03 SQLite+FTS5 DB ready for
`MCP.PocketTl0n.server`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

try:
    from .corpus import (
        chunk_document,
        classify_artifact,
        extract_claims_and_edges,
        has_secret_or_private_content,
        redact_personal_emails,
    )
    from .store import MAX_CHUNK_BYTES, build_research_db, digest, wire
    from .tokenizer import TokenCounter, load_bonsai_tokenizer
except ImportError:  # pragma: no cover - top-level script/discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.corpus import (  # type: ignore[no-redef]
        chunk_document,
        classify_artifact,
        extract_claims_and_edges,
        has_secret_or_private_content,
        redact_personal_emails,
    )
    from MCP.PocketTl0n.store import MAX_CHUNK_BYTES, build_research_db, digest, wire  # type: ignore[no-redef]
    from MCP.PocketTl0n.tokenizer import TokenCounter, load_bonsai_tokenizer  # type: ignore[no-redef]


REQUIRED_SOURCE_FIELDS = ("id", "repo_id", "filename", "kind", "lane", "default_repo", "default_artifact")


def load_sieve_manifest(
    manifest_path: str | Path,
    *,
    include_optional: bool = False,
) -> list[dict[str, Any]]:
    """Load and validate an external HF sieve manifest JSON (kept outside Git for private corpora)."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        sources = list(data)
        optional: list[dict[str, Any]] = []
    elif isinstance(data, dict):
        sources = list(data.get("sources") or [])
        optional = list(data.get("optional_sources") or [])
    else:
        raise ValueError("manifest must be a JSON object with 'sources' or a JSON list")

    active = list(sources)
    if include_optional:
        seen = {str(s.get("id")) for s in active}
        for opt in optional:
            if str(opt.get("id")) not in seen:
                active.append(opt)
                seen.add(str(opt.get("id")))

    if not active:
        raise ValueError("manifest contains no sources to ingest")
    for i, spec in enumerate(active):
        if not isinstance(spec, dict):
            raise ValueError(f"manifest source[{i}] must be a JSON object")
        missing = [k for k in REQUIRED_SOURCE_FIELDS if not spec.get(k)]
        if missing:
            raise ValueError(f"manifest source[{i}] missing required fields: {missing}")
    return active


_DATE_PREFIX_RE = re.compile(r"^20\d{2}-\d{2}-\d{2}--?")
_SAFE_SLUG_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _load_hf_token(token_file: Path | None) -> str:
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    if env_tok.strip():
        return env_tok.strip()
    if token_file and token_file.is_file():
        return token_file.read_text(encoding="utf-8").strip()
    return ""


def _download_hf_file(repo_id: str, filename: str, dest: Path, token: str) -> Path:
    """Download one dataset file from Hugging Face Hub with atomic temp rename."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{repo_id}/resolve/main/{filename}"
    hdrs = {"User-Agent": "pockettl0n-hf-sieve-ingester/1.0"}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
    tmp.replace(dest)
    return dest


def infer_repo_from_attribution(
    attr: dict[str, Any] | None,
    *,
    default_repo: str,
) -> tuple[str, str, str]:
    """Derive clean (repo, source_path, revision) from a personal-sieve attribution row."""
    if not attr:
        return default_repo, "", "sieve-v1"
    src_path = str(attr.get("source_path") or "").replace("\\", "/").strip("/")
    src_arch = str(attr.get("source_archive") or "").strip()

    # Extract concise project/repo label from top directory of source_path or archive stem
    repo = ""
    if src_path:
        parts = [p for p in src_path.split("/") if p and p not in (".", "work", "workspace", "src", "repo", "repos")]
        if parts:
            head = _DATE_PREFIX_RE.sub("", parts[0])
            repo = _SAFE_SLUG_RE.sub("-", head).strip("-")[:48]
    if not repo and src_arch:
        stem = re.sub(r"\.(?:tar\.gz|tgz|tar|zip|jsonl)$", "", src_arch, flags=re.I)
        stem = _DATE_PREFIX_RE.sub("", stem)
        repo = _SAFE_SLUG_RE.sub("-", stem).strip("-")[:48]
    if not repo:
        repo = default_repo

    rev = src_arch[:64] if src_arch else str(attr.get("family") or "sieve-v1")[:64]
    return repo, src_path, rev


def extract_text_and_meta_from_row(
    row: dict[str, Any],
    *,
    spec: dict[str, Any],
    idx: int,
    attr_map: dict[str, dict[str, Any]] | None = None,
) -> tuple[str, str, str, str, str, dict[str, Any]] | None:
    """Normalize a sieved JSONL row into (repo, source, revision, artifact_type, text, meta)."""
    text = ""
    if isinstance(row.get("text"), str) and row["text"].strip():
        text = row["text"]
    elif isinstance(row.get("content"), str) and row["content"].strip():
        text = row["content"]
    elif isinstance(row.get("messages"), list):
        parts = []
        for m in row["messages"]:
            if isinstance(m, dict):
                role = str(m.get("role") or m.get("author") or "turn")
                body = str(m.get("content") or m.get("text") or "").strip()
                if body:
                    parts.append(f"{role}: {body}")
        text = "\n\n".join(parts)
    if not text or len(text.strip()) < 40:
        return None

    lane = str(spec.get("lane") or row.get("lane") or "research")
    default_repo = str(spec["default_repo"])
    default_art = str(spec["default_artifact"])

    if spec["kind"] == "personal_sieve_jsonl":
        root_id = str(row.get("root") or f"row:{idx}")
        attr = attr_map.get(root_id) if attr_map else None
        repo, src_path, rev = infer_repo_from_attribution(attr, default_repo=default_repo)
        source = src_path or f"{lane}/{root_id}"
        if row.get("is_lean") or lane == "lean_formal" or source.endswith(".lean"):
            art = "proof"
        else:
            art = classify_artifact(source, text[:2000])
            if art == "other":
                art = default_art
        meta = {
            "hf_dataset": spec["repo_id"],
            "lane": lane,
            "root": root_id,
            "family": row.get("family") or (attr.get("family") if attr else ""),
            "sieve_positions": row.get("positions"),
        }
        return repo, source, rev, art, text, meta

    # Generic JSONL (conversation exports, research histories, thread logs)
    title = str(row.get("title") or row.get("name") or row.get("source_path") or row.get("path") or "").strip()
    tid = str(row.get("thread_id") or row.get("conversation_id") or row.get("id") or f"{spec['id']}_{idx:06d}")
    created = str(row.get("created_at") or row.get("created") or row.get("month") or row.get("date") or "v1")[:32]
    safe_title = _SAFE_SLUG_RE.sub("_", title).strip("_")[:80] if title else tid[:64]
    source = f"{lane}/{safe_title}__{tid[:16]}"
    if title and not text.startswith(title):
        text = f"# {title}\n\n{text}"
    art = default_art
    if default_art != "conversation_export":
        inferred = classify_artifact(source, text[:2000])
        if inferred != "other":
            art = inferred
    meta = {
        "hf_dataset": spec["repo_id"],
        "lane": lane,
        "record_id": tid,
        "title": title[:160],
        "created": created,
    }
    return default_repo, source, created, art, text, meta


def ingest_hf_sieve_to_pockettl0n(
    *,
    db_path: Path,
    cache_dir: Path,
    token_file: Path | None = None,
    tokenizer_cache: Path | None = None,
    sources: list[dict[str, Any]] | None = None,
    manifest_path: Path | None = None,
    include_optional: bool = False,
    max_docs_per_source: int | None = None,
    max_chunk_chars: int = 3600,
    overlap_chars: int = 240,
    extract_graph: bool = True,
) -> dict[str, Any]:
    """Download/cache sieved HF research datasets and build an immutable PocketTl0n MCP DB."""
    t0 = time.perf_counter()
    token = _load_hf_token(token_file)
    counter: TokenCounter = load_bonsai_tokenizer(cache_json=tokenizer_cache, allow_fallback=True)

    if sources is not None:
        active_sources = list(sources)
    elif manifest_path is not None:
        active_sources = load_sieve_manifest(manifest_path, include_optional=include_optional)
    else:
        raise ValueError("either 'sources' or 'manifest_path' must be provided")
    if not active_sources:
        raise ValueError("no sources provided for ingestion")

    cache_dir.mkdir(parents=True, exist_ok=True)
    downloaded_meta: list[dict[str, Any]] = []
    for spec in active_sources:
        repo_slug = spec["repo_id"].replace("/", "__")
        local_data = cache_dir / repo_slug / spec["filename"]
        print(f"[HF-Sieve] ensuring {spec['repo_id']} :: {spec['filename']} ...", flush=True)
        _download_hf_file(spec["repo_id"], spec["filename"], local_data, token)
        spec_entry: dict[str, Any] = {
            "id": spec["id"],
            "repo_id": spec["repo_id"],
            "filename": spec["filename"],
            "bytes": local_data.stat().st_size,
        }
        if spec.get("attribution_filename"):
            local_attr = cache_dir / repo_slug / spec["attribution_filename"]
            _download_hf_file(spec["repo_id"], spec["attribution_filename"], local_attr, token)
            spec_entry["attribution_bytes"] = local_attr.stat().st_size
        downloaded_meta.append(spec_entry)

    # Stream docs -> secret scrub -> chunk -> exact Bonsai token count (memoized by content sha)
    chunk_records: list[dict[str, Any]] = []
    tok_cache_by_sha: dict[str, int] = {}
    seen_chunk_keys: set[tuple[str, str, str, int]] = set()
    docs_per_source: Counter[str] = Counter()
    chunks_per_source: Counter[str] = Counter()
    skipped_secret = 0
    skipped_short = 0
    repo_names_set: set[str] = set()

    for spec in active_sources:
        repo_slug = spec["repo_id"].replace("/", "__")
        local_data = cache_dir / repo_slug / spec["filename"]
        attr_map: dict[str, dict[str, Any]] = {}
        if spec.get("attribution_filename"):
            local_attr = cache_dir / repo_slug / spec["attribution_filename"]
            with local_attr.open("r", encoding="utf-8", errors="replace") as af:
                for line in af:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ar = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    root_k = str(ar.get("root") or "")
                    if root_k:
                        attr_map[root_k] = ar
            print(f"[HF-Sieve] loaded {len(attr_map)} attribution rows for {spec['id']}", flush=True)

        src_docs = 0
        src_chunks = 0
        with local_data.open("r", encoding="utf-8", errors="replace") as df:
            for idx, line in enumerate(df):
                if max_docs_per_source is not None and src_docs >= max_docs_per_source:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                parsed = extract_text_and_meta_from_row(row, spec=spec, idx=idx, attr_map=attr_map or None)
                if parsed is None:
                    skipped_short += 1
                    continue
                repo, source, revision, art, raw_text, meta = parsed
                if has_secret_or_private_content(raw_text):
                    skipped_secret += 1
                    continue
                clean_text = redact_personal_emails(raw_text)
                pieces = chunk_document(
                    clean_text,
                    source,
                    art,
                    max_chunk_chars=max_chunk_chars,
                    overlap_chars=overlap_chars,
                )
                if not pieces:
                    skipped_short += 1
                    continue

                src_docs += 1
                repo_names_set.add(repo)
                for ordinal, (section, chunk_text) in enumerate(pieces):
                    cbytes = chunk_text.encode("utf-8")
                    if not cbytes or len(cbytes) > MAX_CHUNK_BYTES:
                        chunk_text = chunk_text[: MAX_CHUNK_BYTES // 2]
                        cbytes = chunk_text.encode("utf-8")
                    key = (repo, source, revision, ordinal)
                    if key in seen_chunk_keys:
                        # Disambiguate colliding revision/source paths cleanly
                        source_u = f"{source}#{idx}"
                        key = (repo, source_u, revision, ordinal)
                        if key in seen_chunk_keys:
                            continue
                    else:
                        source_u = source
                    seen_chunk_keys.add(key)

                    csha = hashlib.sha256(cbytes).hexdigest()
                    btok = tok_cache_by_sha.get(csha)
                    if btok is None:
                        btok = counter.count(chunk_text)
                        tok_cache_by_sha[csha] = btok
                    cid = digest(wire([repo, source_u, revision, ordinal, csha]))
                    chunk_records.append({
                        "id": cid,
                        "_id": cid,
                        "_content_sha": csha,
                        "repo": repo,
                        "commit_sha": revision,
                        "source": source_u,
                        "artifact_type": art,
                        "section": section,
                        "revision": revision,
                        "ordinal": ordinal,
                        "text": chunk_text,
                        "bonsai_tokens": btok,
                        "metadata": meta,
                    })
                    src_chunks += 1
        docs_per_source[spec["id"]] = src_docs
        chunks_per_source[spec["id"]] = src_chunks
        print(
            f"[HF-Sieve] {spec['id']}: docs={src_docs} chunks={src_chunks} "
            f"(cumulative chunks={len(chunk_records)}, unique_blobs={len(tok_cache_by_sha)})",
            flush=True,
        )

    # Extract typed research claims & graph edges (supports, supersedes, proves, depends_on, etc.)
    claims: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    repo_chunk_counts: Counter[str] = Counter(r["repo"] for r in chunk_records)
    top_repos_ordered = [r for r, _ in repo_chunk_counts.most_common(40)]
    if extract_graph and chunk_records:
        t_g = time.perf_counter()
        claims, edges = extract_claims_and_edges(chunk_records, top_repos_ordered)
        print(
            f"[HF-Sieve] extracted {len(claims)} typed claims and {len(edges)} graph edges "
            f"in {time.perf_counter() - t_g:.1f}s",
            flush=True,
        )

    manifest_sha = hashlib.sha256(wire(downloaded_meta).encode("utf-8")).hexdigest()
    if db_path.exists():
        db_path.unlink()

    print(f"[HF-Sieve] writing immutable PocketTl0n SQLite+FTS5 DB -> {db_path.name} ...", flush=True)
    db_meta = build_research_db(
        db_path,
        chunks=chunk_records,
        claims=claims,
        edges=edges,
        tokenizer_id=counter.tokenizer_id,
        exact_bonsai_tokenizer=bool(counter.exact_bonsai),
        manifest_sha256=manifest_sha,
        extra_meta={
            "corpus_origin": "hf_sieved_research_program",
            "hf_sources": [f"{s['repo_id']}::{s['filename']}" for s in active_sources],
            "include_optional": bool(include_optional),
        },
    )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "schema": "pockettl0n.hf_sieve_ingest_receipt.v1",
        "snapshot": db_meta["snapshot"],
        "db_bytes": db_path.stat().st_size,
        "tokenizer_id": counter.tokenizer_id,
        "exact_bonsai_tokenizer": bool(counter.exact_bonsai),
        "sources": downloaded_meta,
        "docs_by_source": dict(docs_per_source),
        "chunks_by_source": dict(chunks_per_source),
        "skipped_secret_docs": skipped_secret,
        "skipped_short_docs": skipped_short,
        "repos_count": len(repo_names_set),
        "top_repos": [{"repo": r, "chunks": c} for r, c in repo_chunk_counts.most_common(25)],
        "chunks_count": db_meta["chunks"],
        "unique_blobs_count": db_meta["unique_blobs"],
        "unique_bonsai_tokens": db_meta["unique_bonsai_tokens"],
        "total_bonsai_tokens": db_meta["total_bonsai_tokens"],
        "duplicate_or_overlap_tokens": db_meta["duplicate_or_overlap_tokens"],
        "claims_count": db_meta["claims_count"],
        "edges_count": db_meta["edges_count"],
        "injection_flagged_blobs": db_meta.get("injection_flagged_blobs", 0),
        "elapsed_seconds": elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True, help="External JSON manifest describing HF sieve sources (keep outside Git for private corpora)")
    p.add_argument("--db", required=True, help="Output immutable PocketTl0n SQLite DB path")
    p.add_argument("--cache-dir", required=True, help="Local cache dir for downloaded HF sieved files (outside Git)")
    p.add_argument("--hf-token-file", help="Path to local Hugging Face token file (or use HF_TOKEN env var)")
    p.add_argument("--tokenizer-cache", help="Path to cached Bonsai tokenizer.json")
    p.add_argument("--include-optional", action="store_true", help="Also ingest manifest optional_sources entries (e.g., code_swe)")
    p.add_argument("--max-docs-per-source", type=int, default=None, help="Optional cap per source for fast smoke builds")
    p.add_argument("--no-graph", action="store_true", help="Skip claim & edge extraction")
    p.add_argument("--receipt-out", help="Optional JSON path to write sanitized ingest receipt")
    args = p.parse_args(argv)

    receipt = ingest_hf_sieve_to_pockettl0n(
        db_path=Path(args.db),
        cache_dir=Path(args.cache_dir),
        token_file=Path(args.hf_token_file) if args.hf_token_file else None,
        tokenizer_cache=Path(args.tokenizer_cache) if args.tokenizer_cache else None,
        manifest_path=Path(args.manifest),
        include_optional=bool(args.include_optional),
        max_docs_per_source=args.max_docs_per_source,
        extract_graph=not args.no_graph,
    )
    if args.receipt_out:
        out_p = Path(args.receipt_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("INGEST_RECEIPT:", json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
