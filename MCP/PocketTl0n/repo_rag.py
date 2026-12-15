"""Repo-level RAG Annotation, Indexing, Symbol Extraction, and Lookup Engine.

Treats repositories (and sieved archive roots) as first-class structured RAG sources
alongside chunk-level retrieval:
  1. Auto-Annotator & Indexer (`build_repo_rag_index`):
     Streams any immutable PocketTl0n SQLite corpus DB into a compact, non-destructive
     sidecar SQLite+FTS5 DB (`*.repo_rag.db`) containing:
       - `repo_catalog` + `repo_catalog_fts`: per-repo domain, source_kind (`git_repo`,
         `hf_sieve_lane`, `conversation_export`, `archive_session`), canonical_repo,
         README/AGENTS architectural summary, aliases, tags, languages, entry files,
         key symbols, experiment IDs, directions/modules, artifact breakdown, tokens,
         and active/conflict claim counts.
       - `repo_directions`: directory/module-level inventory per repo.
       - `repo_symbols` + `repo_symbols_fts`: indexed Lean theorems/defs, Python
         classes/functions, Rust types/functions, experiment IDs, entry files, and
         top doc headings linked directly to `(repo, source, revision, chunk_id)`.
       - `repo_links`: typed cross-repo & sieve-to-repo edges (`references`,
         `discussed_in_sieve`, `shared_experiment`) connecting Git repos with each
         other and with sieved research conversations/archives.
  2. Writable Annotation Overlay (`RepoAnnotationStore`):
     Stores curated human/agent annotations (domain, summary, tags, aliases, status,
     priority, notes, related_repos) in a separate lightweight SQLite DB without
     mutating the immutable corpus DB.
  3. Structured Lookup & Query Router (`RepoRAGLookup`):
     Provides fast `< 5 ms` `lookup_repos`, `lookup_repo_structure`, `lookup_symbol`,
     and `route_query_to_repos` for repo-scoped and symbol-boosted RAG retrieval.

100% pure Python stdlib (zero third-party imports required).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from .exact_id_index import ExactIdentifierIndex, extract_query_exact_identifiers
    from .store import ResearchIndex, digest, wire
except ImportError:  # pragma: no cover - top-level discovery fallback
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)
    from MCP.PocketTl0n.exact_id_index import (  # type: ignore[no-redef]
        ExactIdentifierIndex,
        extract_query_exact_identifiers,
    )
    from MCP.PocketTl0n.store import ResearchIndex, digest, wire  # type: ignore[no-redef]


REPO_RAG_SCHEMA_VERSION = "pockettl0n.repo_rag.v1"

SOURCE_KINDS: tuple[str, ...] = (
    "git_repo",
    "hf_sieve_lane",
    "conversation_export",
    "archive_session",
)

SYMBOL_KINDS: tuple[str, ...] = (
    "lean_theorem",
    "lean_def",
    "python_class",
    "python_fn",
    "rust_type",
    "rust_fn",
    "experiment_id",
    "entry_file",
    "doc_heading",
)

DOMAIN_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("formal_verification_lean", (
        "lean", "mathlib", "theorem", "lakefile", "ontological", "proof", "coq", "formal",
    )),
    ("mechanistic_interpretability", (
        "bpd", "vpd", "loopscope", "mechinterp", "interpretability", "percolation",
        "param-decomp", "param_decomp", "activation", "jacobian", "probe", "ablation",
        "steering", "subspace", "attribution",
    )),
    ("recurrent_reasoning_trm", (
        "trm", "hrm", "looped", "recurrent", "recursive", "adaptive-depth", "ponder",
        "hybridtrm",
    )),
    ("pretraining_and_rl_data", (
        "datagoblin", "muon", "pretrain", "pre-training", "prime-rl", "sieve", "distill",
        "tokenizer", "curriculum", "rlvr", "grpo",
    )),
    ("local_inference_and_mcp", (
        "pockettl0n", "pocketgoblin", "bonsai", "llama.cpp", "mcp", "gdk", "xdna2",
        "npu", "vramorama", "gguf", "ternary", "quantiz",
    )),
    ("bitcoin_cryptography_protocols", (
        "bitcoin", "utxo", "ecdsa", "semaev", "tradelayer", "satshedge", "satoshi",
        "secp256k1", "post-quantum", "pqvm", "klvm", "dlc", "lightning", "taproot",
        "psbt", "cryptograph",
    )),
    ("interactive_storyworlds", (
        "ludojinn", "storyworld", "sweepweave", "spindle", "narrative", "drama",
    )),
    ("alignment_and_decision_theory", (
        "fdt", "ldt", "newcomb", "constitutional", "alignment", "selfmodel", "self-model",
        "morality", "decision-theory", "control-harness", "control_harness",
    )),
    ("math_and_topology", (
        "evalmath", "mathcan", "topology", "rsitopology", "compactification", "furling",
        "category", "calculus", "algebra", "manifold", "combinator",
    )),
]

_EXT_TO_LANG: dict[str, str] = {
    ".py": "python",
    ".rs": "rust",
    ".lean": "lean",
    ".md": "markdown",
    ".tex": "latex",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cu": "cuda",
    ".sh": "shell",
    ".toml": "toml",
    ".yml": "yaml",
    ".yaml": "yaml",
    ".json": "json",
    ".jsonl": "jsonl",
    ".sol": "solidity",
    ".go": "go",
}

_ENTRY_BASENAMES: dict[str, int] = {
    "readme.md": 100,
    "agents.md": 95,
    "claude.md": 90,
    "cargo.toml": 85,
    "pyproject.toml": 85,
    "lakefile.lean": 85,
    "lakefile.toml": 85,
    "package.json": 80,
    "server.py": 78,
    "main.py": 75,
    "lib.rs": 75,
    "main.rs": 75,
    "__init__.py": 60,
}

_RE_LEAN_THM = re.compile(
    r"^(?:private\s+|protected\s+)?(?:theorem|lemma|axiom)\s+([A-Za-z_][A-Za-z0-9_'.]{2,64})",
    re.M,
)
_RE_LEAN_DEF = re.compile(
    r"^(?:private\s+|protected\s+)?(?:def|structure|inductive|class|abbrev)\s+([A-Za-z_][A-Za-z0-9_'.]{2,64})",
    re.M,
)
_RE_PY_CLASS = re.compile(r"^class\s+([A-Z][A-Za-z0-9_]{2,64})\b", re.M)
_RE_PY_FN = re.compile(r"^(?:async\s+)?def\s+([a-zA-Z][A-Za-z0-9_]{2,64})\s*\(", re.M)
_RE_RS_TYPE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait|type)\s+([A-Z][A-Za-z0-9_]{2,64})\b",
    re.M,
)
_RE_RS_FN = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?fn\s+([a-zA-Z][A-Za-z0-9_]{2,64})\b",
    re.M,
)
_RE_EXP_ID = re.compile(
    r"\b(?:PTL-\d{2}[A-Za-z0-9_-]{0,8}|YARN-\d{2}[A-Za-z0-9_-]{0,8}|MUON-\d{2}[A-Za-z0-9_-]{0,8}|"
    r"BOV-\d{2}[A-Za-z0-9_-]{0,8}|SHZ-[A-Z0-9_-]{2,16}|FDT-[A-Z0-9_-]{2,16}|"
    r"BPD-[A-Z0-9_-]{2,14}|VPD-[A-Z0-9_-]{2,14}|NC\d{2}[A-Za-z0-9_-]{0,8}|"
    r"AMM\d{2}[A-Za-z0-9_-]{0,8}|FC\d{2}|AGN-\d{2}|EXP[-_][A-Za-z0-9_-]{2,18})\b"
)
_RE_MD_H12 = re.compile(r"^#{1,2}\s+([^\n#]{4,90})$", re.M)
_RE_PKG_NAME = re.compile(r'^\s*name\s*=\s*["\']([A-Za-z0-9_.-]{2,48})["\']', re.M)
_RE_PKG_DESC = re.compile(r'^\s*description\s*=\s*["\']([^"\']{10,240})["\']', re.M)
_RE_HEX_SHA = re.compile(r"^[0-9a-f]{7,40}$", re.I)
_RE_DATE_SLUG = re.compile(r"^20\d{2}-\d{2}-\d{2}(?:$|--)")
_RE_TOKEN = re.compile(r"[A-Za-z0-9_.-]{3,40}")

_STOP_KW = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has",
    "what", "which", "where", "when", "why", "how", "does", "did", "show", "find", "give",
    "list", "compare", "explain", "across", "between", "into", "over", "under", "about",
    "true", "false", "none", "null", "return", "import", "export", "const", "class", "self",
    "def", "pub", "struct", "impl", "match", "else", "elif", "while", "async", "await",
    "file", "files", "path", "data", "json", "jsonl", "text", "string", "dict", "list",
    "test", "tests", "using", "used", "based", "value", "values", "type", "types", "args",
    "kwargs", "result", "results", "output", "input", "default", "config", "error", "note",
})


def _clean_summary_text(text: str, max_chars: int = 420) -> str:
    """Extract a clean, readable prose summary from README/AGENTS/report text."""
    lines = text.replace("\r\n", "\n").splitlines()
    out: list[str] = []
    in_code = False
    for raw in lines:
        s = raw.strip()
        if s.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not s:
            continue
        # Skip badge lines, HTML tags, horizontal rules, markdown table dividers
        if s.startswith(("![", "[![", "<img", "<div", "<p ", "---", "===", "|---", "<!--")):
            continue
        s = re.sub(r"^#+\s*", "", s)
        s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", s)
        s = re.sub(r"\s+", " ", s).strip()
        if len(s) < 12:
            continue
        out.append(s)
        if sum(len(x) + 1 for x in out) >= max_chars:
            break
    joined = " — ".join(out[:4])
    if len(joined) > max_chars:
        joined = joined[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return joined


def _direction_of(source: str) -> str:
    norm = source.replace("\\", "/").strip("/")
    parts = [p for p in norm.split("/") if p]
    if len(parts) <= 1:
        return "root"
    if len(parts) == 2:
        return parts[0]
    return f"{parts[0]}/{parts[1]}"


def _infer_aliases(repo: str, pkg_names: Sequence[str] = ()) -> list[str]:
    aliases: list[str] = []
    seen: set[str] = set()

    def _add(val: str) -> None:
        v = val.strip()
        if len(v) < 2 or len(v) > 64:
            return
        low = v.lower()
        if low in seen:
            return
        seen.add(low)
        aliases.append(v)

    _add(repo)
    norm_dash = re.sub(r"[_\s]+", "-", repo).lower()
    norm_flat = re.sub(r"[^a-z0-9]+", "", repo.lower())
    _add(norm_dash)
    if len(norm_flat) >= 3:
        _add(norm_flat)
    # CamelCase splits (e.g. HybridTRMLDT -> hybrid, trmldt; LoopedTransformers -> looped-transformers)
    camel_parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|\b)|[A-Z]?[a-z]+|\d+", repo)
    if len(camel_parts) >= 2:
        _add("-".join(p.lower() for p in camel_parts))
        acronym = "".join(p[0].lower() for p in camel_parts if p)
        if len(acronym) >= 3:
            _add(acronym)
    # Hyphenated prefix/stem
    if "-" in repo:
        head = repo.split("-", 1)[0]
        if len(head) >= 3 and not head.isdigit():
            _add(head.lower())
    for p in pkg_names:
        _add(p)
    return aliases[:16]


def infer_source_kind(
    repo: str,
    *,
    commit_sha: str,
    branch: str,
    remote_url: str,
    artifact_counts: Mapping[str, int],
    has_hf_dataset_meta: bool,
    has_git_code_markers: bool,
) -> str:
    """Classify a corpus root as git_repo, hf_sieve_lane, conversation_export, or archive_session."""
    total_chunks = max(1, sum(int(v) for v in artifact_counts.values()))
    conv_ratio = int(artifact_counts.get("conversation_export", 0)) / total_chunks
    if conv_ratio >= 0.65:
        return "conversation_export"
    if has_hf_dataset_meta:
        if _RE_DATE_SLUG.match(repo) or repo.startswith(("files-pasted-", "deadline-", "execute-", "run-a-", "go-")):
            return "archive_session"
        return "hf_sieve_lane"
    if remote_url or branch or (_RE_HEX_SHA.match(commit_sha or "") and len(commit_sha) >= 7) or has_git_code_markers:
        return "git_repo"
    if _RE_DATE_SLUG.match(repo) or repo.startswith(("files-pasted-", "deadline-", "execute-", "run-a-")):
        return "archive_session"
    return "git_repo"


def infer_domain(
    repo: str,
    *,
    source_kind: str,
    summary: str,
    keywords: Sequence[str],
    languages: Mapping[str, int],
    artifact_counts: Mapping[str, int],
) -> tuple[str, list[str]]:
    """Infer primary research domain + descriptive tags from observable repo signals."""
    if source_kind == "conversation_export":
        base_domain = "research_conversations"
    else:
        base_domain = "general_research"

    bag = " ".join([repo.lower(), summary.lower(), " ".join(keywords[:30]).lower()])
    scores: dict[str, float] = {}
    for dom, cues in DOMAIN_RULES:
        sc = 0.0
        for cue in cues:
            if cue in repo.lower():
                sc += 4.0
            if cue in bag:
                sc += 1.5
        if sc > 0:
            scores[dom] = sc

    # Boost formal_verification_lean when Lean files dominate
    total_lang = max(1, sum(languages.values()))
    if languages.get("lean", 0) / total_lang >= 0.35 or artifact_counts.get("proof", 0) >= max(5, sum(artifact_counts.values()) * 0.4):
        scores["formal_verification_lean"] = scores.get("formal_verification_lean", 0.0) + 4.5

    if scores:
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        if source_kind != "conversation_export" or ranked[0][1] >= 4.0:
            base_domain = ranked[0][0]
        matched_domains = [d for d, s in ranked[:3] if s >= 2.5]
    else:
        matched_domains = []

    tags: list[str] = []
    seen: set[str] = set()

    def _add_tag(t: str) -> None:
        tl = t.strip().lower()
        if tl and tl not in seen:
            seen.add(tl)
            tags.append(tl)

    _add_tag(source_kind)
    _add_tag(base_domain)
    for d in matched_domains:
        _add_tag(d)
    for lang, cnt in sorted(languages.items(), key=lambda kv: (-kv[1], kv[0]))[:4]:
        if cnt > 0 and lang not in ("json", "jsonl", "markdown"):
            _add_tag(lang)
    for atype in ("proof", "paper", "receipt", "negative_result", "source_code"):
        if artifact_counts.get(atype, 0) > 0:
            _add_tag(atype)
    return base_domain, tags[:14]


def extract_chunk_symbols(
    text: str,
    *,
    source: str,
    artifact_type: str,
    ordinal: int,
    max_per_kind: int = 8,
) -> list[tuple[str, str]]:
    """Extract structured (symbol_kind, symbol_name) tuples from one chunk."""
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    counts: Counter[str] = Counter()

    def _add(kind: str, name: str) -> None:
        n = name.strip().strip("\"'`()[]{},;:")
        if len(n) < 3 or len(n) > 96:
            return
        if kind in ("lean_theorem", "lean_def", "python_fn", "rust_fn") and n.lower() in _STOP_KW:
            return
        key = (kind, n.lower())
        if key in seen or counts[kind] >= max_per_kind:
            return
        seen.add(key)
        counts[kind] += 1
        out.append((kind, n))

    low_src = source.replace("\\", "/").lower()
    base = low_src.rsplit("/", 1)[-1]
    if ordinal == 0 and base in _ENTRY_BASENAMES:
        _add("entry_file", source.replace("\\", "/"))

    if low_src.endswith(".lean") or artifact_type == "proof":
        for m in _RE_LEAN_THM.finditer(text):
            _add("lean_theorem", m.group(1))
        for m in _RE_LEAN_DEF.finditer(text):
            _add("lean_def", m.group(1))
    elif low_src.endswith(".py"):
        for m in _RE_PY_CLASS.finditer(text):
            _add("python_class", m.group(1))
        for m in _RE_PY_FN.finditer(text):
            fn = m.group(1)
            if not fn.startswith("_"):
                _add("python_fn", fn)
    elif low_src.endswith(".rs"):
        for m in _RE_RS_TYPE.finditer(text):
            _add("rust_type", m.group(1))
        for m in _RE_RS_FN.finditer(text):
            _add("rust_fn", m.group(1))
    elif low_src.endswith((".md", ".tex")) or artifact_type in ("paper", "report", "negative_result"):
        if ordinal <= 2:
            for m in _RE_MD_H12.finditer(text):
                heading = re.sub(r"\s+", " ", m.group(1)).strip()
                if len(heading) >= 5:
                    _add("doc_heading", heading[:84])

    for m in _RE_EXP_ID.finditer(f"{source} {text[:3000]}"):
        _add("experiment_id", m.group(0).upper())

    return out


def _create_repo_rag_schema(db: sqlite3.Connection) -> None:
    db.executescript(
        """
        PRAGMA journal_mode = OFF;
        PRAGMA synchronous = OFF;
        PRAGMA temp_store = MEMORY;

        CREATE TABLE meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE repo_catalog (
            repo TEXT PRIMARY KEY,
            canonical_repo TEXT NOT NULL,
            source_kind TEXT NOT NULL,
            domain TEXT NOT NULL,
            summary TEXT NOT NULL,
            commit_sha TEXT NOT NULL,
            branch TEXT NOT NULL,
            remote_url TEXT NOT NULL,
            aliases_json TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            languages_json TEXT NOT NULL,
            entry_files_json TEXT NOT NULL,
            key_symbols_json TEXT NOT NULL,
            key_experiments_json TEXT NOT NULL,
            related_repos_json TEXT NOT NULL,
            artifact_counts_json TEXT NOT NULL,
            keywords_text TEXT NOT NULL,
            chunks_count INTEGER NOT NULL,
            unique_blobs_count INTEGER NOT NULL,
            unique_bonsai_tokens INTEGER NOT NULL,
            claims_count INTEGER NOT NULL,
            conflict_claims_count INTEGER NOT NULL
        );

        CREATE VIRTUAL TABLE repo_catalog_fts USING fts5(
            repo,
            canonical_repo,
            domain,
            summary,
            aliases_text,
            tags_text,
            symbols_text,
            experiments_text,
            keywords_text,
            tokenize='unicode61'
        );

        CREATE TABLE repo_directions (
            direction_id TEXT PRIMARY KEY,
            repo TEXT NOT NULL,
            direction_path TEXT NOT NULL,
            artifacts_count INTEGER NOT NULL,
            chunks_count INTEGER NOT NULL,
            primary_types_json TEXT NOT NULL,
            sample_sources_json TEXT NOT NULL
        );
        CREATE INDEX idx_rdir_repo ON repo_directions(repo, chunks_count DESC);

        CREATE TABLE repo_symbols (
            symbol_id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol_kind TEXT NOT NULL,
            symbol_name TEXT NOT NULL,
            symbol_norm TEXT NOT NULL,
            repo TEXT NOT NULL,
            source TEXT NOT NULL,
            revision TEXT NOT NULL,
            chunk_id TEXT NOT NULL
        );
        CREATE INDEX idx_rsym_norm ON repo_symbols(symbol_norm, symbol_kind);
        CREATE INDEX idx_rsym_repo ON repo_symbols(repo, symbol_kind);
        CREATE VIRTUAL TABLE repo_symbols_fts USING fts5(
            symbol_name,
            symbol_kind,
            repo,
            source,
            content='repo_symbols',
            content_rowid='symbol_id',
            tokenize='unicode61'
        );

        CREATE TABLE repo_links (
            src_repo TEXT NOT NULL,
            dst_repo TEXT NOT NULL,
            link_type TEXT NOT NULL,
            weight INTEGER NOT NULL,
            sample_evidence_id TEXT NOT NULL,
            PRIMARY KEY (src_repo, dst_repo, link_type)
        );
        CREATE INDEX idx_rlinks_src ON repo_links(src_repo, weight DESC);
        CREATE INDEX idx_rlinks_dst ON repo_links(dst_repo, weight DESC);
        """
    )


def build_repo_rag_index(
    corpus_db: str | Path,
    sidecar_db: str | Path,
    *,
    max_symbols_per_repo: int = 2500,
) -> dict[str, Any]:
    """Build a non-destructive Repo RAG Annotation, Symbol & Cross-Repo Lookup sidecar."""
    t0 = time.perf_counter()
    src_p = Path(corpus_db).resolve()
    dst_p = Path(sidecar_db).resolve()
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dst_p.with_suffix(".building.db")
    if tmp_p.exists():
        tmp_p.unlink()

    src = sqlite3.connect(src_p.as_uri() + "?mode=ro&immutable=1", uri=True)
    src.row_factory = sqlite3.Row
    dst = sqlite3.connect(str(tmp_p))
    try:
        _create_repo_rag_schema(dst)
        corpus_meta = dict(src.execute("SELECT key, value FROM metadata").fetchall())
        snapshot = corpus_meta.get("snapshot", "")

        # Load projects metadata (commit_sha, branch, remote_url, exact deduplicated token counts)
        proj_map: dict[str, dict[str, Any]] = {}
        for r in src.execute("SELECT * FROM projects").fetchall():
            proj_map[str(r["repo"])] = dict(r)

        # Load claims & conflict claim counts per repo
        claim_counts: Counter[str] = Counter()
        conflict_counts: Counter[str] = Counter()
        for r in src.execute("SELECT repo, status, COUNT(*) AS cnt FROM claims GROUP BY repo, status").fetchall():
            rn = str(r["repo"])
            c = int(r["cnt"])
            claim_counts[rn] += c
            if str(r["status"]) in ("contradicted", "falsified", "superseded"):
                conflict_counts[rn] += c

        # Single streaming pass over chunks joined with blobs!
        repo_chunks: Counter[str] = Counter()
        repo_blobs: dict[str, set[str]] = defaultdict(set)
        repo_artifacts: dict[str, Counter[str]] = defaultdict(Counter)
        repo_langs: dict[str, Counter[str]] = defaultdict(Counter)
        repo_dirs: dict[tuple[str, str], dict[str, Any]] = {}
        repo_entries: dict[str, list[tuple[int, str, str]]] = defaultdict(list)  # (prio, source, chunk_id)
        repo_summaries: dict[str, list[tuple[int, str]]] = defaultdict(list)  # (prio, summary_str)
        repo_pkg_names: dict[str, set[str]] = defaultdict(set)
        repo_kw: dict[str, Counter[str]] = defaultdict(Counter)
        repo_has_hf: dict[str, bool] = defaultdict(bool)
        repo_has_git_markers: dict[str, bool] = defaultdict(bool)
        repo_exps: dict[str, Counter[str]] = defaultdict(Counter)
        repo_top_syms: dict[str, Counter[str]] = defaultdict(Counter)
        repo_sym_seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
        repo_sym_count: Counter[str] = Counter()
        exp_to_repos: dict[str, dict[str, str]] = defaultdict(dict)  # exp_id -> {repo: sample_chunk_id}

        sym_batch: list[tuple[str, str, str, str, str, str, str]] = []

        def _flush_syms() -> None:
            if not sym_batch:
                return
            dst.executemany(
                "INSERT INTO repo_symbols(symbol_kind, symbol_name, symbol_norm, repo, source, revision, chunk_id) "
                "VALUES(?,?,?,?,?,?,?)",
                sym_batch,
            )
            sym_batch.clear()

        cur = src.execute(
            """
            SELECT c.id, c.content_sha256, c.repo, c.commit_sha, c.source,
                   c.artifact_type, c.section, c.revision, c.ordinal, c.metadata_json,
                   b.text
            FROM chunks c
            JOIN blobs b ON c.content_sha256 = b.content_sha256
            """
        )
        for row in cur:
            repo = str(row["repo"])
            cid = str(row["id"])
            source = str(row["source"])
            art = str(row["artifact_type"])
            rev = str(row["revision"])
            ordinal = int(row["ordinal"])
            text = str(row["text"])
            meta_json = str(row["metadata_json"] or "{}")

            repo_chunks[repo] += 1
            repo_blobs[repo].add(str(row["content_sha256"]))
            repo_artifacts[repo][art] += 1
            if '"hf_dataset"' in meta_json:
                repo_has_hf[repo] = True

            norm_src = source.replace("\\", "/")
            base_low = norm_src.rsplit("/", 1)[-1].lower()
            ext = Path(norm_src).suffix.lower()
            if ext in _EXT_TO_LANG:
                repo_langs[repo][_EXT_TO_LANG[ext]] += 1

            # Track directions (repo -> top 1-2 path segments)
            dpath = _direction_of(norm_src)
            dkey = (repo, dpath)
            dentry = repo_dirs.get(dkey)
            if dentry is None:
                dentry = {"sources": set(), "chunks": 0, "types": Counter(), "samples": []}
                repo_dirs[dkey] = dentry
            dentry["chunks"] += 1
            dentry["types"][art] += 1
            if norm_src not in dentry["sources"]:
                dentry["sources"].add(norm_src)
                if len(dentry["samples"]) < 8:
                    dentry["samples"].append(norm_src)

            # Entry files & architectural summaries (README / AGENTS / Cargo.toml / pyproject.toml / lakefile)
            if ordinal == 0:
                if base_low in _ENTRY_BASENAMES:
                    prio = _ENTRY_BASENAMES[base_low]
                    depth_penalty = norm_src.count("/") * 12
                    eff_prio = prio - depth_penalty
                    repo_entries[repo].append((eff_prio, norm_src, cid))
                    if base_low in ("cargo.toml", "pyproject.toml", "lakefile.lean", "lakefile.toml", "readme.md", "agents.md"):
                        repo_has_git_markers[repo] = True
                    if base_low in ("readme.md", "agents.md", "claude.md") and len(repo_summaries[repo]) < 6:
                        summ = _clean_summary_text(text)
                        if summ:
                            repo_summaries[repo].append((eff_prio + 20, summ))
                    elif base_low in ("cargo.toml", "pyproject.toml"):
                        pm = _RE_PKG_NAME.search(text[:1200])
                        if pm:
                            repo_pkg_names[repo].add(pm.group(1))
                        dm = _RE_PKG_DESC.search(text[:1200])
                        if dm:
                            repo_summaries[repo].append((eff_prio + 10, dm.group(1).strip()))
                elif art in ("paper", "report") and len(repo_summaries[repo]) < 3:
                    summ = _clean_summary_text(text)
                    if summ:
                        repo_summaries[repo].append((25, summ))

            # Sample high-signal keywords from path + section + text prefix (bounded per repo)
            if repo_chunks[repo] <= 1200 or ordinal == 0:
                sample_str = f"{norm_src} {row['section']} {text[:500]}"
                for tok in _RE_TOKEN.findall(sample_str.lower()):
                    if tok in _STOP_KW or tok.isdigit() or len(tok) < 3:
                        continue
                    repo_kw[repo][tok] += 1

            # Extract structured symbols & experiment IDs
            if repo_sym_count[repo] < max_symbols_per_repo:
                syms = extract_chunk_symbols(text, source=norm_src, artifact_type=art, ordinal=ordinal)
                for skind, sname in syms:
                    snorm = sname.lower()
                    if skind == "experiment_id":
                        repo_exps[repo][sname] += 1
                        if repo not in exp_to_repos[sname]:
                            exp_to_repos[sname][repo] = cid
                    if (skind, snorm) in repo_sym_seen[repo]:
                        continue
                    if repo_sym_count[repo] >= max_symbols_per_repo:
                        break
                    repo_sym_seen[repo].add((skind, snorm))
                    repo_sym_count[repo] += 1
                    if skind not in ("entry_file", "doc_heading"):
                        repo_top_syms[repo][f"{skind}:{sname}"] += 1
                    sym_batch.append((skind, sname, snorm, repo, norm_src, rev, cid))
                    if len(sym_batch) >= 5000:
                        _flush_syms()

        _flush_syms()

        # Pass 2: Classify source_kind per repo so we know canonical git repos for cross-linking
        source_kinds: dict[str, str] = {}
        for repo in repo_chunks:
            pm = proj_map.get(repo) or {}
            source_kinds[repo] = infer_source_kind(
                repo,
                commit_sha=str(pm.get("commit_sha") or ""),
                branch=str(pm.get("branch") or ""),
                remote_url=str(pm.get("remote_url") or ""),
                artifact_counts=repo_artifacts[repo],
                has_hf_dataset_meta=repo_has_hf[repo],
                has_git_code_markers=repo_has_git_markers[repo],
            )

        canonical_git_repos = sorted(
            [r for r, sk in source_kinds.items() if sk == "git_repo" and len(r) >= 3],
            key=lambda s: -len(s),
        )

        # Build fast cross-repo & sieve-to-repo reference links (lightweight scan over keywords + summaries + claims)
        link_weights: dict[tuple[str, str, str], int] = Counter()
        link_evidence: dict[tuple[str, str, str], str] = {}
        canonical_lower_map = {r.lower(): r for r in canonical_git_repos}
        # Also map high-specificity git repo tokens (len >= 4)
        alias_to_git: dict[str, str] = {}
        for gr in canonical_git_repos:
            alias_to_git[gr.lower()] = gr
            for al in _infer_aliases(gr, sorted(repo_pkg_names.get(gr) or ())):
                al_l = al.lower()
                if len(al_l) >= 4 and al_l not in _STOP_KW and al_l not in alias_to_git:
                    alias_to_git[al_l] = gr

        # 2a. Explicit graph edges across repos from primary corpus
        for er in src.execute(
            """
            SELECT c1.repo AS r1, c2.repo AS r2, e.edge_type, e.evidence_id
            FROM edges e
            JOIN chunks c1 ON c1.id = e.src_id
            JOIN chunks c2 ON c2.id = e.dst_id
            WHERE c1.repo != c2.repo
            """
        ).fetchall():
            r1, r2, et, ev_id = str(er["r1"]), str(er["r2"]), str(er["edge_type"]), str(er["evidence_id"])
            ltype = "depends_on" if et in ("depends_on", "implements", "proves") else "references"
            k = (r1, r2, ltype)
            link_weights[k] += 2
            link_evidence.setdefault(k, ev_id)

        # 2b. Shared experiment IDs across repos
        for exp_id, rmap in exp_to_repos.items():
            if len(rmap) < 2 or len(rmap) > 25:
                continue
            rlist = sorted(rmap.keys())
            for i, r1 in enumerate(rlist):
                for r2 in rlist[i + 1 :]:
                    for a, b in ((r1, r2), (r2, r1)):
                        k = (a, b, "shared_experiment")
                        link_weights[k] += 1
                        link_evidence.setdefault(k, rmap[a])

        # 2c. Keyword & repo-name co-references (linking HF sieve/conversations/archives <-> canonical Git repos!)
        for repo, kw_ctr in repo_kw.items():
            sk = source_kinds[repo]
            # Check repo name itself + top 80 keywords for canonical Git repo mentions
            repo_low = repo.lower()
            for gr_low, gr in canonical_lower_map.items():
                if gr == repo:
                    continue
                hit_w = 0
                if len(gr_low) >= 4 and gr_low in repo_low:
                    hit_w += 10
                hit_w += int(kw_ctr.get(gr_low, 0))
                if hit_w >= 3:
                    ltype = "discussed_in_sieve" if sk != "git_repo" else "references"
                    k = (repo, gr, ltype)
                    link_weights[k] += min(hit_w, 50)
                    # Record sample entry chunk if available
                    samp = repo_entries[repo][0][2] if repo_entries.get(repo) else ""
                    link_evidence.setdefault(k, samp)
                    if sk != "git_repo":
                        # Also reverse link from git_repo -> sieve root so lookup_repo_structure surfaces it!
                        kr = (gr, repo, "discussed_in_sieve")
                        link_weights[kr] += min(hit_w, 50)
                        link_evidence.setdefault(kr, samp)

        # Insert repo_links
        dst.executemany(
            "INSERT OR REPLACE INTO repo_links(src_repo, dst_repo, link_type, weight, sample_evidence_id) "
            "VALUES(?,?,?,?,?)",
            [(a, b, lt, int(w), link_evidence.get((a, b, lt), "")) for (a, b, lt), w in link_weights.items()],
        )

        # Insert repo_directions
        dir_rows = []
        for (repo, dpath), info in repo_dirs.items():
            did = digest(wire([repo, dpath]))[:24]
            top_types = dict(info["types"].most_common(6))
            dir_rows.append((
                did,
                repo,
                dpath,
                len(info["sources"]),
                int(info["chunks"]),
                wire(top_types),
                wire(info["samples"]),
            ))
        dst.executemany(
            "INSERT INTO repo_directions(direction_id, repo, direction_path, artifacts_count, chunks_count, "
            "primary_types_json, sample_sources_json) VALUES(?,?,?,?,?,?,?)",
            dir_rows,
        )

        # Compute per-repo catalog rows + FTS5 entries
        related_by_repo: dict[str, list[tuple[int, str]]] = defaultdict(list)
        for (a, b, _lt), w in link_weights.items():
            related_by_repo[a].append((w, b))

        cat_rows = []
        fts_rows = []
        domain_dist: Counter[str] = Counter()
        kind_dist: Counter[str] = Counter()

        for repo in sorted(repo_chunks.keys()):
            pm = proj_map.get(repo) or {}
            sk = source_kinds[repo]
            kind_dist[sk] += 1

            # Determine canonical_repo (git repos stay themselves; sieve/archive roots resolve to strongest git link if dominant)
            canonical = repo
            if sk != "git_repo":
                git_links = sorted(
                    [(w, dst_r) for (src_r, dst_r, _lt), w in link_weights.items() if src_r == repo and source_kinds.get(dst_r) == "git_repo"],
                    reverse=True,
                )
                if git_links and git_links[0][0] >= 10:
                    canonical = git_links[0][1]

            # Best auto-extracted summary
            summs = sorted(repo_summaries.get(repo) or [], key=lambda x: -x[0])
            if summs:
                summary = summs[0][1]
            else:
                top_arts = ", ".join(f"{k}({v})" for k, v in repo_artifacts[repo].most_common(3))
                top_kws = ", ".join(w for w, _ in repo_kw[repo].most_common(6))
                summary = f"{sk.replace('_', ' ')} containing {repo_chunks[repo]} chunks [{top_arts}]; key topics: {top_kws}."

            top_kw_list = [w for w, _ in repo_kw[repo].most_common(36)]
            domain, tags = infer_domain(
                repo,
                source_kind=sk,
                summary=summary,
                keywords=top_kw_list,
                languages=repo_langs[repo],
                artifact_counts=repo_artifacts[repo],
            )
            domain_dist[domain] += 1

            aliases = _infer_aliases(repo, sorted(repo_pkg_names.get(repo) or ()))
            if canonical != repo and canonical not in aliases:
                aliases.append(canonical)

            entries: list[dict[str, str]] = []
            seen_entry_src: set[str] = set()
            for _, src_f, cid in sorted(repo_entries.get(repo) or [], key=lambda x: (-x[0], x[1])):
                if src_f in seen_entry_src:
                    continue
                seen_entry_src.add(src_f)
                entries.append({"source": src_f, "chunk_id": cid})
                if len(entries) >= 12:
                    break
            key_syms = [s for s, _ in repo_top_syms[repo].most_common(24)]
            key_exps = [e for e, _ in repo_exps[repo].most_common(20)]
            rel_seen: set[str] = set()
            related: list[str] = []
            for _, other in sorted(related_by_repo.get(repo) or [], reverse=True):
                if other != repo and other not in rel_seen:
                    rel_seen.add(other)
                    related.append(other)
                if len(related) >= 12:
                    break

            uniq_blobs = int(pm.get("unique_blobs_count") or len(repo_blobs[repo]))
            uniq_toks = int(pm.get("unique_bonsai_tokens") or 0)
            commit_sha = str(pm.get("commit_sha") or "")
            branch = str(pm.get("branch") or "")
            remote_url = str(pm.get("remote_url") or "")
            kw_text = " ".join(top_kw_list)

            cat_rows.append((
                repo,
                canonical,
                sk,
                domain,
                summary,
                commit_sha,
                branch,
                remote_url,
                wire(aliases),
                wire(tags),
                wire(dict(repo_langs[repo].most_common(12))),
                wire(entries),
                wire(key_syms),
                wire(key_exps),
                wire(related),
                wire(dict(repo_artifacts[repo])),
                kw_text,
                int(repo_chunks[repo]),
                uniq_blobs,
                uniq_toks,
                int(claim_counts.get(repo, 0)),
                int(conflict_counts.get(repo, 0)),
            ))
            fts_rows.append((
                repo,
                canonical,
                domain,
                summary,
                " ".join(aliases),
                " ".join(tags),
                " ".join(s.split(":", 1)[-1] for s in key_syms),
                " ".join(key_exps),
                kw_text,
            ))

        dst.executemany(
            """
            INSERT INTO repo_catalog(
                repo, canonical_repo, source_kind, domain, summary, commit_sha, branch, remote_url,
                aliases_json, tags_json, languages_json, entry_files_json, key_symbols_json,
                key_experiments_json, related_repos_json, artifact_counts_json, keywords_text,
                chunks_count, unique_blobs_count, unique_bonsai_tokens, claims_count, conflict_claims_count
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            cat_rows,
        )
        dst.executemany(
            """
            INSERT INTO repo_catalog_fts(
                repo, canonical_repo, domain, summary, aliases_text, tags_text,
                symbols_text, experiments_text, keywords_text
            ) VALUES(?,?,?,?,?,?,?,?,?)
            """,
            fts_rows,
        )
        # Populate external-content FTS5 index for repo_symbols
        dst.execute("INSERT INTO repo_symbols_fts(repo_symbols_fts) VALUES('rebuild')")

        total_syms = int(dst.execute("SELECT COUNT(*) FROM repo_symbols").fetchone()[0])
        total_links = int(dst.execute("SELECT COUNT(*) FROM repo_links").fetchone()[0])
        total_dirs = int(dst.execute("SELECT COUNT(*) FROM repo_directions").fetchone()[0])

        meta_items = {
            "schema_version": REPO_RAG_SCHEMA_VERSION,
            "corpus_snapshot": snapshot,
            "repos_count": str(len(cat_rows)),
            "git_repos_count": str(kind_dist.get("git_repo", 0)),
            "directions_count": str(total_dirs),
            "symbols_count": str(total_syms),
            "links_count": str(total_links),
            "domains_json": wire(dict(domain_dist)),
            "source_kinds_json": wire(dict(kind_dist)),
            "built_at": f"{time.time():.3f}",
        }
        dst.executemany("INSERT INTO meta(key, value) VALUES(?,?)", list(meta_items.items()))
        dst.commit()
    finally:
        dst.close()
        src.close()

    if dst_p.exists():
        dst_p.unlink()
    tmp_p.replace(dst_p)
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "schema_version": REPO_RAG_SCHEMA_VERSION,
        "sidecar_path": str(dst_p),
        "sidecar_bytes": dst_p.stat().st_size,
        "corpus_snapshot": snapshot,
        "repos_count": len(cat_rows),
        "git_repos_count": kind_dist.get("git_repo", 0),
        "source_kinds": dict(kind_dist),
        "domains": dict(domain_dist),
        "directions_count": total_dirs,
        "symbols_count": total_syms,
        "links_count": total_links,
        "elapsed_seconds": elapsed,
    }


class RepoAnnotationStore:
    """Writable SQLite overlay for curated human/agent repository RAG annotations."""

    def __init__(self, db_path: str | Path):
        self.path = Path(db_path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS repo_annotations (
                repo TEXT PRIMARY KEY,
                canonical_repo TEXT NOT NULL DEFAULT '',
                domain TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                priority REAL NOT NULL DEFAULT 1.0,
                tags_json TEXT NOT NULL DEFAULT '[]',
                aliases_json TEXT NOT NULL DEFAULT '[]',
                related_repos_json TEXT NOT NULL DEFAULT '[]',
                notes TEXT NOT NULL DEFAULT '',
                updated_by TEXT NOT NULL DEFAULT 'agent',
                updated_at REAL NOT NULL
            );
            """
        )
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def _row_to_dict(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "repo": str(r["repo"]),
            "canonical_repo": str(r["canonical_repo"]),
            "domain": str(r["domain"]),
            "summary": str(r["summary"]),
            "status": str(r["status"]),
            "priority": float(r["priority"]),
            "tags": json.loads(r["tags_json"]),
            "aliases": json.loads(r["aliases_json"]),
            "related_repos": json.loads(r["related_repos_json"]),
            "notes": str(r["notes"]),
            "updated_by": str(r["updated_by"]),
            "updated_at": float(r["updated_at"]),
        }

    def upsert(
        self,
        repo: str,
        *,
        canonical_repo: str | None = None,
        domain: str | None = None,
        summary: str | None = None,
        status: str | None = None,
        priority: float | None = None,
        tags: Sequence[str] | None = None,
        aliases: Sequence[str] | None = None,
        related_repos: Sequence[str] | None = None,
        notes: str | None = None,
        updated_by: str = "agent",
        merge_lists: bool = True,
    ) -> dict[str, Any]:
        repo_k = str(repo).strip()
        if not repo_k:
            raise ValueError("repo name is required")
        existing = self.get(repo_k) or {}
        eff_canonical = canonical_repo if canonical_repo is not None else str(existing.get("canonical_repo") or "")
        eff_domain = domain if domain is not None else str(existing.get("domain") or "")
        eff_summary = summary if summary is not None else str(existing.get("summary") or "")
        eff_status = status if status is not None else str(existing.get("status") or "active")
        eff_priority = float(priority) if priority is not None else float(existing.get("priority", 1.0))
        eff_notes = notes if notes is not None else str(existing.get("notes") or "")

        def _merge(old_vals: Sequence[str], new_vals: Sequence[str] | None) -> list[str]:
            if new_vals is None:
                return list(old_vals)
            cleaned = [str(v).strip() for v in new_vals if str(v).strip()]
            if not merge_lists:
                return list(dict.fromkeys(cleaned))
            return list(dict.fromkeys(list(old_vals) + cleaned))

        eff_tags = _merge(existing.get("tags") or [], tags)
        eff_aliases = _merge(existing.get("aliases") or [], aliases)
        eff_related = _merge(existing.get("related_repos") or [], related_repos)
        now = time.time()

        self.db.execute(
            """
            INSERT INTO repo_annotations(
                repo, canonical_repo, domain, summary, status, priority,
                tags_json, aliases_json, related_repos_json, notes, updated_by, updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(repo) DO UPDATE SET
                canonical_repo = excluded.canonical_repo,
                domain = excluded.domain,
                summary = excluded.summary,
                status = excluded.status,
                priority = excluded.priority,
                tags_json = excluded.tags_json,
                aliases_json = excluded.aliases_json,
                related_repos_json = excluded.related_repos_json,
                notes = excluded.notes,
                updated_by = excluded.updated_by,
                updated_at = excluded.updated_at
            """,
            (
                repo_k, eff_canonical, eff_domain, eff_summary, eff_status, eff_priority,
                wire(eff_tags), wire(eff_aliases), wire(eff_related), eff_notes,
                str(updated_by or "agent"), now,
            ),
        )
        self.db.commit()
        return self.get(repo_k) or {}

    def get(self, repo: str) -> dict[str, Any] | None:
        r = self.db.execute("SELECT * FROM repo_annotations WHERE repo = ?", (repo,)).fetchone()
        return self._row_to_dict(r) if r else None

    def all_map(self) -> dict[str, dict[str, Any]]:
        rows = self.db.execute("SELECT * FROM repo_annotations").fetchall()
        return {str(r["repo"]): self._row_to_dict(r) for r in rows}


class RepoRAGLookup:
    """Fast structured repository lookup, symbol jump, and query-to-repo routing engine."""

    def __init__(
        self,
        sidecar_db: str | Path,
        *,
        annotations: RepoAnnotationStore | None = None,
        exact_index: ExactIdentifierIndex | None = None,
    ):
        self.path = Path(sidecar_db).resolve()
        self.db = sqlite3.connect(
            self.path.as_uri() + "?mode=ro&immutable=1",
            uri=True,
            check_same_thread=False,
        )
        self.db.row_factory = sqlite3.Row
        self.meta: dict[str, str] = dict(self.db.execute("SELECT key, value FROM meta").fetchall())
        self.annotations = annotations
        self.exact_index = exact_index

    def close(self) -> None:
        self.db.close()

    def status(self) -> dict[str, Any]:
        return {
            "schema_version": self.meta.get("schema_version", REPO_RAG_SCHEMA_VERSION),
            "corpus_snapshot": self.meta.get("corpus_snapshot", ""),
            "repos_count": int(self.meta.get("repos_count", 0)),
            "git_repos_count": int(self.meta.get("git_repos_count", 0)),
            "directions_count": int(self.meta.get("directions_count", 0)),
            "symbols_count": int(self.meta.get("symbols_count", 0)),
            "links_count": int(self.meta.get("links_count", 0)),
            "domains": json.loads(self.meta.get("domains_json", "{}")),
            "source_kinds": json.loads(self.meta.get("source_kinds_json", "{}")),
            "curated_annotations_count": len(self.annotations.all_map()) if self.annotations else 0,
        }

    def _merge_card(self, row: sqlite3.Row, overlay: dict[str, Any] | None) -> dict[str, Any]:
        card = {
            "repo": str(row["repo"]),
            "canonical_repo": str(row["canonical_repo"]),
            "source_kind": str(row["source_kind"]),
            "domain": str(row["domain"]),
            "summary": str(row["summary"]),
            "status": "active",
            "priority": 1.0,
            "commit_sha": str(row["commit_sha"]),
            "branch": str(row["branch"]),
            "remote_url": str(row["remote_url"]),
            "aliases": json.loads(row["aliases_json"]),
            "tags": json.loads(row["tags_json"]),
            "languages": json.loads(row["languages_json"]),
            "entry_files": json.loads(row["entry_files_json"]),
            "key_symbols": json.loads(row["key_symbols_json"]),
            "key_experiments": json.loads(row["key_experiments_json"]),
            "related_repos": json.loads(row["related_repos_json"]),
            "artifact_counts": json.loads(row["artifact_counts_json"]),
            "chunks_count": int(row["chunks_count"]),
            "unique_blobs_count": int(row["unique_blobs_count"]),
            "unique_bonsai_tokens": int(row["unique_bonsai_tokens"]),
            "claims_count": int(row["claims_count"]),
            "conflict_claims_count": int(row["conflict_claims_count"]),
            "notes": "",
            "annotated": False,
        }
        if overlay:
            card["annotated"] = True
            if overlay.get("canonical_repo"):
                card["canonical_repo"] = str(overlay["canonical_repo"])
            if overlay.get("domain"):
                card["domain"] = str(overlay["domain"])
            if overlay.get("summary"):
                card["summary"] = str(overlay["summary"])
            if overlay.get("status"):
                card["status"] = str(overlay["status"])
            card["priority"] = float(overlay.get("priority", 1.0))
            if overlay.get("notes"):
                card["notes"] = str(overlay["notes"])
            card["tags"] = list(dict.fromkeys(card["tags"] + list(overlay.get("tags") or [])))
            card["aliases"] = list(dict.fromkeys(card["aliases"] + list(overlay.get("aliases") or [])))
            card["related_repos"] = list(dict.fromkeys(list(overlay.get("related_repos") or []) + card["related_repos"]))
        return card

    def resolve_repo_name(self, name_or_alias: str) -> str | None:
        """Resolve an exact repo slug or case-insensitive alias to a catalog repo key."""
        target = name_or_alias.strip()
        if not target:
            return None
        row = self.db.execute("SELECT repo FROM repo_catalog WHERE repo = ?", (target,)).fetchone()
        if row:
            return str(row["repo"])
        row = self.db.execute("SELECT repo FROM repo_catalog WHERE lower(repo) = lower(?)", (target,)).fetchone()
        if row:
            return str(row["repo"])
        low = target.lower()
        # Check overlay aliases first
        if self.annotations is not None:
            for rname, ov in self.annotations.all_map().items():
                if low == rname.lower() or any(low == str(a).lower() for a in (ov.get("aliases") or [])):
                    return rname
        # Check catalog aliases
        for r in self.db.execute("SELECT repo, aliases_json FROM repo_catalog").fetchall():
            if any(low == str(a).lower() for a in json.loads(r["aliases_json"])):
                return str(r["repo"])
        return None

    def lookup_repos(
        self,
        query: str = "",
        *,
        domain: str | None = None,
        source_kind: str | None = None,
        tag: str | None = None,
        language: str | None = None,
        limit: int = 15,
    ) -> dict[str, Any]:
        """Search and filter annotated repositories with FTS5 + alias + symbol + overlay ranking."""
        t0 = time.perf_counter()
        ov_map = self.annotations.all_map() if self.annotations else {}
        terms = list(dict.fromkeys(re.findall(r"[^\W_]+", query.lower(), re.UNICODE)))[:24]
        scores: dict[str, float] = {}
        matched_via: dict[str, list[str]] = defaultdict(list)

        if terms:
            match_expr = " OR ".join(f'"{t}"' for t in terms)
            for r in self.db.execute(
                """
                SELECT repo, bm25(repo_catalog_fts) AS bscore
                FROM repo_catalog_fts
                WHERE repo_catalog_fts MATCH ?
                ORDER BY bscore ASC
                LIMIT 120
                """,
                (match_expr,),
            ).fetchall():
                rn = str(r["repo"])
                scores[rn] = scores.get(rn, 0.0) + max(0.2, -float(r["bscore"]))
                matched_via[rn].append("catalog_fts")

            # Symbol & experiment hit boost
            sym_hits = self.lookup_symbol(query, limit=30).get("symbols") or []
            for sh in sym_hits:
                rn = str(sh["repo"])
                scores[rn] = scores.get(rn, 0.0) + (3.5 if sh.get("exact_match") else 1.2)
                if "symbol_hit" not in matched_via[rn]:
                    matched_via[rn].append("symbol_hit")

            # Overlay text/tag/alias match boost (ensures newly added annotate_repo calls immediately rank!)
            for rn, ov in ov_map.items():
                ov_blob = " ".join([
                    rn.lower(),
                    str(ov.get("domain") or "").lower(),
                    str(ov.get("summary") or "").lower(),
                    str(ov.get("notes") or "").lower(),
                    " ".join(str(x).lower() for x in (ov.get("tags") or [])),
                    " ".join(str(x).lower() for x in (ov.get("aliases") or [])),
                ])
                hits_n = sum(1 for t in terms if t in ov_blob)
                if hits_n > 0:
                    scores[rn] = scores.get(rn, 0.0) + 4.0 * hits_n
                    matched_via[rn].append("curated_annotation")

            # Exact repo / alias boost
            q_low = query.strip().lower()
            for t in [q_low] + terms:
                res_r = self.resolve_repo_name(t)
                if res_r:
                    scores[res_r] = scores.get(res_r, 0.0) + 12.0
                    if "exact_alias" not in matched_via[res_r]:
                        matched_via[res_r].append("exact_alias")

            if scores:
                ph = ",".join("?" for _ in scores)
                cand_rows = self.db.execute(
                    f"SELECT * FROM repo_catalog WHERE repo IN ({ph})",
                    list(scores.keys()),
                ).fetchall()
            else:
                cand_rows = []
        else:
            cand_rows = self.db.execute(
                "SELECT * FROM repo_catalog ORDER BY unique_bonsai_tokens DESC, chunks_count DESC LIMIT 250"
            ).fetchall()

        results: list[dict[str, Any]] = []
        dom_low = domain.strip().lower() if domain else None
        sk_low = source_kind.strip().lower() if source_kind else None
        tag_low = tag.strip().lower() if tag else None
        lang_low = language.strip().lower() if language else None

        for row in cand_rows:
            rn = str(row["repo"])
            card = self._merge_card(row, ov_map.get(rn))
            if dom_low and card["domain"].lower() != dom_low:
                continue
            if sk_low and sk_low != "all" and card["source_kind"].lower() != sk_low:
                continue
            if tag_low and not any(tag_low == t.lower() or tag_low in t.lower() for t in card["tags"]):
                continue
            if lang_low and lang_low not in {k.lower() for k in card["languages"].keys()}:
                continue
            base_sc = scores.get(rn, 0.0)
            # Subtle preference for git_repo over raw archive_session when query scores tie
            kind_mult = 1.25 if card["source_kind"] == "git_repo" else 1.0
            final_sc = (base_sc + 0.01 * math.log1p(card["unique_bonsai_tokens"])) * kind_mult * max(0.1, card["priority"])
            card["lookup_score"] = round(final_sc, 4)
            card["matched_via"] = matched_via.get(rn, ["filter_browse"])
            results.append(card)

        results.sort(
            key=lambda c: (
                -c["lookup_score"],
                -c["unique_bonsai_tokens"],
                c["repo"],
            )
        )
        return {
            "query": query,
            "filters": {
                "domain": domain,
                "source_kind": source_kind,
                "tag": tag,
                "language": language,
            },
            "total_matches": len(results),
            "repos": results[: max(1, int(limit))],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def lookup_repo_structure(
        self,
        repo: str,
        *,
        include_sieve_links: bool = True,
        max_directions: int = 24,
        max_symbols: int = 32,
    ) -> dict[str, Any]:
        """Return full RAG annotation card, directions/modules, symbols, and cross-repo/sieve links."""
        t0 = time.perf_counter()
        resolved = self.resolve_repo_name(repo)
        if not resolved:
            raise ValueError(f"unknown repository or alias: {repo!r}")
        row = self.db.execute("SELECT * FROM repo_catalog WHERE repo = ?", (resolved,)).fetchone()
        if not row:
            raise ValueError(f"repository not in catalog: {resolved!r}")
        ov = self.annotations.get(resolved) if self.annotations else None
        card = self._merge_card(row, ov)

        dirs = [
            {
                "direction_path": str(r["direction_path"]),
                "artifacts_count": int(r["artifacts_count"]),
                "chunks_count": int(r["chunks_count"]),
                "primary_types": json.loads(r["primary_types_json"]),
                "sample_sources": json.loads(r["sample_sources_json"]),
            }
            for r in self.db.execute(
                "SELECT * FROM repo_directions WHERE repo = ? ORDER BY chunks_count DESC LIMIT ?",
                (resolved, max(1, int(max_directions))),
            ).fetchall()
        ]

        syms = [
            {
                "symbol_kind": str(r["symbol_kind"]),
                "symbol_name": str(r["symbol_name"]),
                "source": str(r["source"]),
                "revision": str(r["revision"]),
                "chunk_id": str(r["chunk_id"]),
            }
            for r in self.db.execute(
                """
                SELECT symbol_kind, symbol_name, source, revision, chunk_id
                FROM repo_symbols
                WHERE repo = ?
                ORDER BY CASE symbol_kind
                    WHEN 'entry_file' THEN 0
                    WHEN 'experiment_id' THEN 1
                    WHEN 'lean_theorem' THEN 2
                    WHEN 'python_class' THEN 3
                    WHEN 'rust_type' THEN 4
                    WHEN 'lean_def' THEN 5
                    WHEN 'python_fn' THEN 6
                    WHEN 'rust_fn' THEN 7
                    ELSE 8
                END, symbol_id ASC
                LIMIT ?
                """,
                (resolved, max(1, int(max_symbols))),
            ).fetchall()
        ]

        links_sql = (
            "SELECT dst_repo, link_type, weight, sample_evidence_id FROM repo_links "
            "WHERE src_repo = ? ORDER BY weight DESC LIMIT 32"
        )
        raw_links = [dict(r) for r in self.db.execute(links_sql, (resolved,)).fetchall()]
        git_links = [lk for lk in raw_links if lk["link_type"] != "discussed_in_sieve"]
        sieve_links = [lk for lk in raw_links if lk["link_type"] == "discussed_in_sieve"] if include_sieve_links else []

        return {
            "repo_card": card,
            "directions": dirs,
            "symbols": syms,
            "cross_repo_links": git_links,
            "sieve_links": sieve_links,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def lookup_symbol(
        self,
        query: str,
        *,
        kind: str | None = None,
        repo: str | None = None,
        limit: int = 24,
    ) -> dict[str, Any]:
        """Fast exact + FTS5 lookup for Lean theorems, Python/Rust symbols, experiment IDs & files."""
        t0 = time.perf_counter()
        q = query.strip()
        if not q:
            return {"query": query, "symbols": [], "exact_id_hits": [], "latency_ms": 0.0}

        resolved_repo = self.resolve_repo_name(repo) if repo else None
        repo_filter = resolved_repo or repo

        out: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str, str]] = set()

        def _append(row: Mapping[str, Any], exact: bool, score: float) -> None:
            k = (str(row["symbol_kind"]), str(row["symbol_name"]).lower(), str(row["chunk_id"]))
            if k in seen_keys:
                return
            seen_keys.add(k)
            out.append({
                "symbol_kind": str(row["symbol_kind"]),
                "symbol_name": str(row["symbol_name"]),
                "repo": str(row["repo"]),
                "source": str(row["source"]),
                "revision": str(row["revision"]),
                "chunk_id": str(row["chunk_id"]),
                "exact_match": exact,
                "score": round(score, 4),
            })

        # 1. Exact O(log N) B-tree lookup on symbol_norm (for full query and individual identifier tokens)
        exact_tokens = list(dict.fromkeys([q.lower()] + re.findall(r"[A-Za-z0-9_.'/-]{3,80}", q.lower())))[:12]
        for tok in exact_tokens:
            where = ["symbol_norm = ?"]
            params: list[Any] = [tok]
            if kind:
                where.append("symbol_kind = ?")
                params.append(kind)
            if repo_filter:
                where.append("repo = ?")
                params.append(repo_filter)
            params.append(limit)
            for r in self.db.execute(
                f"SELECT * FROM repo_symbols WHERE {' AND '.join(where)} LIMIT ?",
                params,
            ).fetchall():
                _append(r, exact=True, score=10.0 if tok == q.lower() else 7.5)

        # 2. FTS5 match over repo_symbols_fts
        fts_terms = list(dict.fromkeys(re.findall(r"[^\W_]+", q.lower(), re.UNICODE)))[:16]
        if fts_terms and len(out) < limit:
            match_expr = " OR ".join(f'"{t}"' for t in fts_terms)
            where = ["repo_symbols_fts MATCH ?"]
            params = [match_expr]
            if kind:
                where.append("s.symbol_kind = ?")
                params.append(kind)
            if repo_filter:
                where.append("s.repo = ?")
                params.append(repo_filter)
            params.append(limit * 2)
            for r in self.db.execute(
                f"""
                SELECT s.*, bm25(repo_symbols_fts) AS bscore
                FROM repo_symbols_fts
                JOIN repo_symbols s ON s.symbol_id = repo_symbols_fts.rowid
                WHERE {' AND '.join(where)}
                ORDER BY bscore ASC
                LIMIT ?
                """,
                params,
            ).fetchall():
                _append(r, exact=False, score=max(0.5, -float(r["bscore"])))

        # 3. Optional O(log N) ExactIdentifierIndex sidecar hits (commit hashes, receipt keys, checkpoints, etc.)
        exact_id_hits: list[dict[str, Any]] = []
        if self.exact_index is not None:
            pairs = extract_query_exact_identifiers(q)
            if pairs:
                raw_hits = self.exact_index.lookup_pairs(pairs, limit=limit)
                for h in raw_hits:
                    if repo_filter and h.get("repo") != repo_filter:
                        continue
                    exact_id_hits.append(h)

        out.sort(key=lambda x: (-int(x["exact_match"]), -x["score"], x["symbol_name"]))
        return {
            "query": query,
            "kind_filter": kind,
            "repo_filter": repo_filter,
            "symbols": out[: max(1, int(limit))],
            "exact_id_hits": exact_id_hits[: max(1, int(limit))],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def route_query_to_repos(
        self,
        query: str,
        *,
        top_k: int = 5,
        source_kind: str | None = None,
    ) -> dict[str, Any]:
        """Route a research query to top annotated repos + direct symbol/exact-ID seed chunks."""
        t0 = time.perf_counter()
        repo_res = self.lookup_repos(query, source_kind=source_kind, limit=top_k)
        sym_res = self.lookup_symbol(query, limit=12)

        seed_chunk_ids: list[str] = []
        seen_cids: set[str] = set()
        for sh in sym_res["symbols"]:
            if sh["exact_match"] and sh["chunk_id"] not in seen_cids:
                seen_cids.add(sh["chunk_id"])
                seed_chunk_ids.append(sh["chunk_id"])
        for eh in sym_res["exact_id_hits"]:
            cid = str(eh.get("chunk_id") or "")
            if cid and cid not in seen_cids:
                seen_cids.add(cid)
                seed_chunk_ids.append(cid)

        routed_repos = [
            {
                "repo": r["repo"],
                "canonical_repo": r["canonical_repo"],
                "source_kind": r["source_kind"],
                "domain": r["domain"],
                "lookup_score": r["lookup_score"],
                "matched_via": r["matched_via"],
                "summary": r["summary"],
            }
            for r in repo_res["repos"]
        ]
        return {
            "query": query,
            "routed_repos": routed_repos,
            "seed_chunk_ids": seed_chunk_ids[:12],
            "matched_symbols": sym_res["symbols"][:8],
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build or query a PocketTl0n Repo RAG Annotation & Lookup sidecar.")
    p.add_argument("corpus_db", help="Path to immutable PocketTl0n SQLite corpus DB")
    p.add_argument("--sidecar", required=True, help="Output/existing *.repo_rag.db sidecar path")
    p.add_argument("--annotations-db", help="Optional writable annotations overlay DB")
    p.add_argument("--build", action="store_true", help="Build (or rebuild) the repo RAG sidecar from corpus_db")
    p.add_argument("--query", help="Optional repo lookup query to run after build/open")
    p.add_argument("--symbol", help="Optional symbol lookup query to run after build/open")
    args = p.parse_args(argv)

    if args.build:
        receipt = build_repo_rag_index(args.corpus_db, args.sidecar)
        print("REPO_RAG_BUILD_RECEIPT:", json.dumps(receipt, indent=2), flush=True)

    ann = RepoAnnotationStore(args.annotations_db) if args.annotations_db else None
    lkp = RepoRAGLookup(args.sidecar, annotations=ann)
    try:
        if args.query:
            print("LOOKUP_REPOS:", json.dumps(lkp.lookup_repos(args.query, limit=8), indent=2), flush=True)
        if args.symbol:
            print("LOOKUP_SYMBOL:", json.dumps(lkp.lookup_symbol(args.symbol, limit=12), indent=2), flush=True)
    finally:
        lkp.close()
        if ann is not None:
            ann.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
