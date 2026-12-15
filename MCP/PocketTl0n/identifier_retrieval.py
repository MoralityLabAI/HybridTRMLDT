"""PTL-04B Section 6: Identifier-Aware Retrieval, Conditional Gating & Hard-Negative Stress Tests.

Addresses the PTL-03R negative result where unweighted CPU dense RRF degraded exact-identifier
retrieval by -9 to -15 percentage points on Lean theorems, experiment codes, and filenames.

Provides (100% pure Python stdlib compatible; zero numpy/torch required):
  1. ``classify_query_profile`` — extracts observable query features (commit hashes, exact
     Lean/code identifiers, experiment IDs, file paths, numerical intent, cross-project intent).
  2. ``search_char_ngram`` — character 3/4-gram + exact-identifier substring retriever targeting
     commit hashes, near-identical experiment codes, and symbolic names.
  3. ``conditional_fused_search`` — combines BM25, char n-gram, dense, and graph channels with
     either a deterministic query-conditioned gate or a dev-trained ``LearnedRetrievalGate``.
  4. ``evaluate_identifier_hard_negatives`` — controlled stress benchmark comparing all 5 methods
     (BM25, char n-gram, dense, graph, conditional fusion) under near-identical symbols,
     near-identical experiment IDs, and conflicting numerical results.
"""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Mapping, Sequence

from .policies import parse_observable_query
from .retrieval import HybridRetriever
from .store import ResearchIndex

RETRIEVAL_CHANNELS: tuple[str, ...] = ("bm25", "char_ngram", "dense", "graph")
QUERY_CLASSES: tuple[str, ...] = (
    "commit_hash",
    "exact_identifier",
    "numerical_result",
    "cross_project_dependency",
    "conceptual",
)

_HEX_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_EXP_ID_RE = re.compile(r"\b[A-Z]{2,6}[-_]?\d{1,4}[A-Za-z0-9_-]*\b")
_LEAN_IDENT_RE = re.compile(
    r"\b(?:theorem|lemma|axiom|def|lean)\s+['`\"]?([A-Za-z_][A-Za-z0-9_'.]{3,})['`\"]?",
    re.I,
)
_NUM_UNIT_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?(?:\s*(?:ms|mib|gb|mb|tok/s|%|nats|pp|mpa|hz|w))|"
    r"p95|p99|nll|recall|accuracy|f1|latency|throughput|value|metric|score|ratio|delta|count|threshold)\b",
    re.I,
)
_CONCEPTUAL_CUE_RE = re.compile(
    r"\b(?:explain\s+why|how\s+does|mechanism|intuition|design\s+principle|overview|"
    r"architecture|trade[- ]?off|motivation|relationship\s+between|conceptual)\b",
    re.I,
)


def classify_query_profile(query: str, known_repos: Sequence[str] = ()) -> dict[str, Any]:
    """Classify a query using strictly observable surface & corpus-metadata features."""
    q = query or ""
    parsed = parse_observable_query(q, known_repos=known_repos)

    hex_hashes = [
        h for h in _HEX_HASH_RE.findall(q)
        if any(c.isdigit() for c in h) and any(c in "abcdef" for c in h)
    ]
    exp_ids = list(dict.fromkeys(_EXP_ID_RE.findall(q)))
    lean_syms = [m.group(1) for m in _LEAN_IDENT_RE.finditer(q)]
    _UNIT_RATIOS = {"tok/s", "tokens/s", "mb/s", "gb/s", "mib/s", "ms/tok", "it/s", "req/s", "ops/s"}
    file_paths = [fp for fp in parsed["file_paths"] if fp.lower() not in _UNIT_RATIOS]
    named_repos = list(parsed["named_repos"])
    symbols = list(dict.fromkeys(lean_syms + exp_ids + list(parsed["symbols"])))
    dist_syms = list(parsed["distinctive_symbols"])

    words = re.findall(r"[A-Za-z0-9_.-]+", q)
    n_words = max(1, len(words))
    ident_count = len(hex_hashes) + len(exp_ids) + len(lean_syms) + len(file_paths) + len(dist_syms)
    ident_density = min(1.0, ident_count / max(3.0, n_words * 0.35))

    has_commit = bool(hex_hashes)
    has_lean = bool(lean_syms or parsed["wants_lean"])
    has_exp = bool(exp_ids)
    has_path = bool(file_paths)
    has_num = bool(parsed["wants_measurement"] or _NUM_UNIT_RE.search(q))
    has_cross = bool(parsed["wants_cross_repo"] or len(named_repos) >= 2)
    has_concept = bool(_CONCEPTUAL_CUE_RE.search(q))

    # Deterministic primary class assignment (priority order from sharpest symbolic cue to conceptual)
    if has_commit:
        qclass = "commit_hash"
    elif has_lean or has_exp or (len(dist_syms) >= 1 and ident_density >= 0.25) or has_path:
        if has_cross and len(named_repos) >= 2 and not has_lean:
            qclass = "cross_project_dependency"
        elif has_num and not has_lean and not has_exp and not has_path:
            qclass = "numerical_result"
        else:
            qclass = "exact_identifier"
    elif has_cross:
        qclass = "cross_project_dependency"
    elif has_num:
        qclass = "numerical_result"
    else:
        qclass = "conceptual"

    # Fixed 12-d observable feature vector for deterministic or learned conditional gating
    feat = [
        1.0 if has_commit else 0.0,
        1.0 if has_lean else 0.0,
        1.0 if has_exp else 0.0,
        1.0 if has_path else 0.0,
        1.0 if has_num else 0.0,
        1.0 if has_cross else 0.0,
        1.0 if has_concept else 0.0,
        1.0 if parsed["wants_historical_comparison"] else 0.0,
        1.0 if parsed["wants_counterevidence"] else 0.0,
        round(ident_density, 4),
        min(1.0, len(named_repos) / 3.0),
        min(1.0, len(symbols) / 6.0),
    ]

    return {
        "query_class": qclass,
        "hex_hashes": hex_hashes,
        "exp_ids": exp_ids,
        "lean_symbols": lean_syms,
        "file_paths": file_paths,
        "named_repos": named_repos,
        "symbols": symbols,
        "distinctive_symbols": dist_syms,
        "identifier_density": round(ident_density, 4),
        "has_commit_hash": has_commit,
        "has_lean_identifier": has_lean,
        "has_experiment_id": has_exp,
        "has_file_path": has_path,
        "has_numerical_request": has_num,
        "has_cross_project": has_cross,
        "has_conceptual_cue": has_concept,
        "feature_vector": feat,
        "parsed_query": parsed,
    }


def _char_ngrams(text: str, ns: tuple[int, ...] = (3, 4)) -> Counter[str]:
    s = re.sub(r"\s+", " ", (text or "").lower()).strip()
    out: Counter[str] = Counter()
    if not s:
        return out
    for n in ns:
        if len(s) < n:
            out[s] += 1
        else:
            for i in range(len(s) - n + 1):
                out[s[i : i + n]] += 1
    return out


def char_ngram_similarity(query_targets: Sequence[str], doc_text: str) -> float:
    """Exact-boundary + character 3/4-gram containment score robust to BPE splitting."""
    if not query_targets or not doc_text:
        return 0.0
    doc_low = doc_text.lower()
    # Keep fast bounded window for char n-grams while scanning full doc for exact matches
    doc_grams = _char_ngrams(doc_low[:1800])
    if not doc_grams:
        return 0.0

    total = 0.0
    for tgt in query_targets:
        t_low = tgt.lower().strip()
        if len(t_low) < 3:
            continue
        # Exact whole-identifier match receives sharp bonus over near-identical substrings!
        exact_whole = bool(re.search(rf"(?<![a-z0-9_]){re.escape(t_low)}(?![a-z0-9_])", doc_low))
        exact_sub = (t_low in doc_low)
        q_grams = _char_ngrams(t_low)
        if not q_grams:
            continue
        inter = sum(min(c, doc_grams.get(g, 0)) for g, c in q_grams.items())
        containment = inter / max(1, sum(q_grams.values()))
        score = containment
        if exact_whole:
            score += 1.35
        elif exact_sub:
            score += 0.45
        total += score
    return total / max(1, len(query_targets))


def search_char_ngram(
    retriever: HybridRetriever,
    query: str,
    *,
    profile: Mapping[str, Any] | None = None,
    limit: int = 32,
    repo: str | None = None,
    include_superseded: bool = True,
) -> list[dict[str, Any]]:
    """Character-level & exact-identifier retriever over SQLite corpus.

    Combines direct SQLite substring/revision lookups for sharp symbols/hashes/paths
    with character 3/4-gram rescoring over a broadened BM25 pool.
    """
    index: ResearchIndex = retriever.index
    prof = profile or classify_query_profile(query)
    targets = list(
        dict.fromkeys(
            list(prof["hex_hashes"])
            + list(prof["lean_symbols"])
            + list(prof["exp_ids"])
            + list(prof["file_paths"])
            + list(prof["distinctive_symbols"])
        )
    )
    if not targets:
        targets = list(prof["parsed_query"]["terms"][:6])

    pool: dict[str, dict[str, Any]] = {}
    blobs_count = int(index.db.execute("SELECT COUNT(*) FROM blobs").fetchone()[0])
    allow_full_blob_scan = blobs_count <= 2000

    # 1. Exact commit/revision lookup for hex hashes (uses idx_chunks_revision + FTS5!)
    for h in prof["hex_hashes"][:3]:
        sql = (
            "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
            "WHERE (c.revision LIKE ? OR c.commit_sha LIKE ?)"
        )
        params: list[Any] = [f"{h}%", f"{h}%"]
        if repo:
            sql += " AND c.repo = ?"
            params.append(repo)
        if not include_superseded:
            sql += " AND c.is_superseded = 0"
        sql += " LIMIT 24"
        for row in index.db.execute(sql, params).fetchall():
            ch = index._chunk_from_row(row)
            pool[ch["id"]] = ch
        for ch in retriever.search_lexical(h, limit=24, repo=repo, include_superseded=include_superseded):
            pool.setdefault(ch["id"], dict(ch))

    # 2. Direct source-path lookup for named files (uses idx_chunks_source!)
    for fp in prof["file_paths"][:3]:
        fp_clean = fp.lstrip("./")
        sql = (
            "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
            "WHERE (c.source = ? OR c.source LIKE ?)"
        )
        params = [fp_clean, f"%/{fp_clean}"]
        if repo:
            sql += " AND c.repo = ?"
            params.append(repo)
        if not include_superseded:
            sql += " AND c.is_superseded = 0"
        sql += " LIMIT 24"
        for row in index.db.execute(sql, params).fetchall():
            ch = index._chunk_from_row(row)
            pool[ch["id"]] = ch

    # 3. Sharp symbol lookup via FTS5 inverted index (with small-DB substring fallback)
    for sym in (list(prof["lean_symbols"]) + list(prof["exp_ids"]) + list(prof["distinctive_symbols"]))[:4]:
        if len(sym) < 4:
            continue
        fts_hits = retriever.search_lexical(sym, limit=24, repo=repo, include_superseded=include_superseded)
        for ch in fts_hits:
            pool.setdefault(ch["id"], dict(ch))
        if not fts_hits and allow_full_blob_scan:
            sql = (
                "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
                "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
                "WHERE instr(lower(b.text), ?) > 0"
            )
            params = [sym.lower()]
            if repo:
                sql += " AND c.repo = ?"
                params.append(repo)
            if not include_superseded:
                sql += " AND c.is_superseded = 0"
            sql += " LIMIT 24"
            for row in index.db.execute(sql, params).fetchall():
                ch = index._chunk_from_row(row)
                pool[ch["id"]] = ch

    # 4. Broadened BM25 shortlist for character n-gram rescoring
    lex_hits = retriever.search_lexical(
        query, limit=max(limit * 2, 64), repo=repo, include_superseded=include_superseded
    )
    for h in lex_hits:
        pool.setdefault(h["id"], dict(h))

    scored: list[tuple[float, str, dict[str, Any]]] = []
    for cid, ch in pool.items():
        hay = f"{ch.get('repo','')} {ch.get('source','')} {ch.get('revision','')} {ch.get('commit_sha','')} {ch.get('section','')}\n{ch.get('text','')}"
        sc = char_ngram_similarity(targets, hay)
        # Mild tie-break on source/repo match
        if prof["named_repos"] and str(ch.get("repo") or "").lower() in {r.lower() for r in prof["named_repos"]}:
            sc += 0.15
        scored.append((sc, cid, ch))

    scored.sort(key=lambda x: (-x[0], x[1]))
    out: list[dict[str, Any]] = []
    for rank, (sc, _cid, ch) in enumerate(scored[:limit], 1):
        item = dict(ch)
        item["retrieval_score"] = round(sc, 6)
        item["retrieval_source"] = "char_ngram"
        item["rank"] = rank
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Deterministic & Learned Conditional Retrieval Gates
# ---------------------------------------------------------------------------

def deterministic_gate_weights(profile: Mapping[str, Any]) -> dict[str, float]:
    """Query-conditioned channel weights (bm25, char_ngram, dense, graph) summing to 1.0."""
    qclass = str(profile.get("query_class") or "conceptual")
    raw_map: dict[str, dict[str, float]] = {
        "commit_hash": {"bm25": 0.36, "char_ngram": 0.56, "dense": 0.02, "graph": 0.06},
        "exact_identifier": {"bm25": 0.42, "char_ngram": 0.40, "dense": 0.06, "graph": 0.12},
        "numerical_result": {"bm25": 0.44, "char_ngram": 0.34, "dense": 0.10, "graph": 0.12},
        "cross_project_dependency": {"bm25": 0.28, "char_ngram": 0.18, "dense": 0.16, "graph": 0.38},
        "conceptual": {"bm25": 0.26, "char_ngram": 0.10, "dense": 0.42, "graph": 0.22},
    }
    w = dict(raw_map.get(qclass, raw_map["conceptual"]))
    # Boost graph when historical comparison or counterevidence is explicitly requested
    if profile.get("parsed_query", {}).get("wants_historical_comparison") or profile.get("parsed_query", {}).get("wants_counterevidence"):
        w["graph"] += 0.14
    s = sum(w.values())
    return {k: round(v / s, 4) for k, v in w.items()}


class LearnedRetrievalGate:
    """Lightweight pure-Python linear softmax gate mapping 12-d query profile -> 4 channel weights.

    Trained strictly on dev roots using per-channel gold recall targets (zero torch dependency).
    """

    def __init__(self, weights: list[list[float]] | None = None, bias: list[float] | None = None):
        # 4 channels x 12 features
        self.weights: list[list[float]] = (
            [list(row) for row in weights]
            if weights is not None
            else [[0.0] * 12 for _ in range(4)]
        )
        self.bias: list[float] = list(bias) if bias is not None else [0.3, 0.3, -0.2, 0.0]

    def predict_weights(self, feature_vector: Sequence[float]) -> dict[str, float]:
        logits = [
            self.bias[c] + sum(self.weights[c][j] * float(feature_vector[j]) for j in range(min(12, len(feature_vector))))
            for c in range(4)
        ]
        m = max(logits)
        exps = [math.exp(x - m) for x in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        return {ch: round(probs[i], 4) for i, ch in enumerate(RETRIEVAL_CHANNELS)}

    def fit(
        self,
        features: Sequence[Sequence[float]],
        channel_utilities: Sequence[Sequence[float]],
        *,
        lr: float = 0.25,
        l2: float = 1e-2,
        epochs: int = 160,
    ) -> dict[str, Any]:
        """Train gate strictly on dev examples via softmax cross-entropy toward utility targets."""
        n = len(features)
        if n == 0:
            return {"trained_examples": 0, "final_loss": 0.0}
        # Convert per-channel utilities into soft probability targets (temperature=0.25)
        targets: list[list[float]] = []
        for u_vec in channel_utilities:
            mu = max(u_vec)
            ex = [math.exp((float(u) - mu) / 0.25) for u in u_vec]
            sx = sum(ex)
            targets.append([e / sx for e in ex])

        final_loss = 0.0
        for _ in range(epochs):
            grad_w = [[0.0] * 12 for _ in range(4)]
            grad_b = [0.0] * 4
            loss = 0.0
            for x, tgt in zip(features, targets):
                logits = [self.bias[c] + sum(self.weights[c][j] * float(x[j]) for j in range(12)) for c in range(4)]
                m = max(logits)
                ex = [math.exp(v - m) for v in logits]
                sx = sum(ex)
                probs = [e / sx for e in ex]
                for c in range(4):
                    loss -= tgt[c] * math.log(max(1e-9, probs[c]))
                    diff = probs[c] - tgt[c]
                    grad_b[c] += diff / n
                    for j in range(12):
                        grad_w[c][j] += (diff * float(x[j])) / n
            for c in range(4):
                self.bias[c] -= lr * grad_b[c]
                for j in range(12):
                    self.weights[c][j] -= lr * (grad_w[c][j] + l2 * self.weights[c][j])
            final_loss = loss / n
        return {"trained_examples": n, "final_loss": round(final_loss, 6)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "channels": list(RETRIEVAL_CHANNELS),
            "weights": [[round(v, 6) for v in row] for row in self.weights],
            "bias": [round(v, 6) for v in self.bias],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "LearnedRetrievalGate":
        return cls(weights=d["weights"], bias=d["bias"])


def conditional_fused_search(
    retriever: HybridRetriever,
    query: str,
    *,
    limit: int = 32,
    repo: str | None = None,
    include_superseded: bool = True,
    gate: LearnedRetrievalGate | None = None,
    known_repos: Sequence[str] | None = None,
    rrf_k: int = 40,
) -> dict[str, Any]:
    """Query-conditioned retrieval fusing BM25, char n-gram, dense, and typed graph channels."""
    t0 = time.perf_counter()
    if known_repos is None:
        known_repos = [r["repo"] for r in retriever.index.db.execute("SELECT repo FROM projects").fetchall()]
    profile = classify_query_profile(query, known_repos=known_repos)
    weights = (
        gate.predict_weights(profile["feature_vector"])
        if gate is not None
        else deterministic_gate_weights(profile)
    )
    # If dense index is not attached, renormalize over available channels cleanly
    if retriever.dense is None:
        weights = dict(weights)
        weights["dense"] = 0.0
        s = sum(weights.values()) or 1.0
        weights = {k: round(v / s, 4) for k, v in weights.items()}

    per_k = max(limit * 2, 48)
    channel_hits: dict[str, list[dict[str, Any]]] = {}
    if weights["bm25"] > 0.01:
        channel_hits["bm25"] = retriever.search_lexical(
            query, limit=per_k, repo=repo, include_superseded=include_superseded
        )
    if weights["char_ngram"] > 0.01:
        channel_hits["char_ngram"] = search_char_ngram(
            retriever, query, profile=profile, limit=per_k, repo=repo, include_superseded=include_superseded
        )
    if weights["dense"] > 0.04 and retriever.dense is not None:
        channel_hits["dense"] = retriever.search_dense(
            query, limit=per_k, repo=repo, include_superseded=include_superseded
        )
    if weights["graph"] > 0.04:
        # Graph expansion seeded from top BM25 + char_ngram seeds (never unweighted dense!)
        seed_ids: list[str] = []
        for ch_name in ("bm25", "char_ngram"):
            for h in channel_hits.get(ch_name, [])[:6]:
                if h["id"] not in seed_ids:
                    seed_ids.append(h["id"])
        if seed_ids:
            exp = retriever.expand_graph(seed_ids[:8], max_hops=1, max_nodes=limit)
            g_hits = []
            for rnk, nb in enumerate(exp["neighbor_chunks"], 1):
                item = dict(nb)
                item["retrieval_score"] = round(1.0 / (rrf_k + rnk), 6)
                item["retrieval_source"] = "graph"
                g_hits.append(item)
            channel_hits["graph"] = g_hits

    fused_scores: dict[str, float] = {}
    chunks: dict[str, dict[str, Any]] = {}
    sources: dict[str, set[str]] = {}
    for ch_name, hits in channel_hits.items():
        w = float(weights.get(ch_name, 0.0))
        if w <= 0.0:
            continue
        for rank, item in enumerate(hits, 1):
            cid = str(item["id"])
            fused_scores[cid] = fused_scores.get(cid, 0.0) + w / (rrf_k + rank)
            chunks.setdefault(cid, item)
            sources.setdefault(cid, set()).add(ch_name)

    ranked = sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]
    results: list[dict[str, Any]] = []
    for rank, (cid, sc) in enumerate(ranked, 1):
        item = dict(chunks[cid])
        item["retrieval_score"] = round(sc, 6)
        item["retrieval_source"] = "+".join(sorted(sources[cid]))
        item["rank"] = rank
        results.append(item)

    return {
        "query_class": profile["query_class"],
        "weights": weights,
        "gate_type": "learned" if gate is not None else "deterministic",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Controlled Hard-Negative Stress Benchmark (Similar Symbols, Near-IDs, Conflicting Numbers)
# ---------------------------------------------------------------------------

def build_hard_negative_stress_cases(seed: int = 20261210) -> list[dict[str, Any]]:
    """Construct controlled hard-negative cases testing exact symbol/ID/number discrimination.

    Each case contains a gold chunk plus 4 hard negatives with near-identical symbols,
    off-by-one experiment IDs, lookalike commit hashes, or conflicting stale numbers.
    """
    cases = [
        {
            "case_id": "hn_lean_01",
            "query_type": "exact_identifier",
            "query": "Recover the hypotheses of Lean theorem modal_sound_v2 in OntologicalProofs/Modal.lean.",
            "gold_id": "g_lean_01",
            "candidates": [
                {"id": "g_lean_01", "repo": "OntologicalProofs", "source": "Modal.lean", "revision": "r2",
                 "text": "theorem modal_sound_v2 (h_pos : Nat) (h_refl : True) : h_pos >= 1 := by omega"},
                {"id": "d_lean_01a", "repo": "OntologicalProofs", "source": "Modal.lean", "revision": "r1",
                 "text": "theorem modal_sound_v1 (h_old : Nat) : h_old >= 0 := by omega"},
                {"id": "d_lean_01b", "repo": "OntologicalProofs", "source": "Modal.lean", "revision": "r2",
                 "text": "theorem modal_sound_v20 (h_other : Int) : h_other = h_other := rfl"},
                {"id": "d_lean_01c", "repo": "OntologicalProofs", "source": "ModalBase.lean", "revision": "r2",
                 "text": "lemma modal_soundness_helper (x : Nat) : x + 0 = x := by simp"},
            ],
        },
        {
            "case_id": "hn_expid_02",
            "query_type": "exact_identifier",
            "query": "What exact value did experiment FC05 record for sham_minus_dp12_nll?",
            "gold_id": "g_exp_02",
            "candidates": [
                {"id": "g_exp_02", "repo": "BPD", "source": "fc05/RESULTS.md", "revision": "fc05",
                 "text": "NC09 Fixed12 FC05 calibration receipt: sham_minus_dp12_nll=0.008083953, verdict REDESIGN_OR_PILOT_ONLY."},
                {"id": "d_exp_02a", "repo": "BPD", "source": "fc04/RESULTS.md", "revision": "fc04",
                 "text": "NC09 Fixed12 FC04 calibration receipt: sham_minus_dp12_nll=0.014200, preliminary pilot."},
                {"id": "d_exp_02b", "repo": "BPD", "source": "fc06/RESULTS.md", "revision": "fc06",
                 "text": "NC09 Fixed12 FC06 proposed calibration protocol: target sham_minus_dp12_nll >= 0.020."},
                {"id": "d_exp_02c", "repo": "BPD", "source": "fc05b/RESULTS.md", "revision": "fc05b",
                 "text": "NC09 Fixed12 FC050 synthetic dry-run: sham_minus_dp12_nll=0.051000."},
            ],
        },
        {
            "case_id": "hn_commit_03",
            "query_type": "commit_hash",
            "query": "What verdict was recorded at commit 8faba29d6321 in HybridTRMLDT?",
            "gold_id": "g_com_03",
            "candidates": [
                {"id": "g_com_03", "repo": "HybridTRMLDT", "source": "PTL03R_REPORT.md", "revision": "8faba29d6321",
                 "commit_sha": "8faba29d6321878734ecd92b6149f57abc4d3ec5",
                 "text": "PTL-03R commit 8faba29d6321 emitted verdict FIXED_BUDGET_BASELINE_WINS."},
                {"id": "d_com_03a", "repo": "HybridTRMLDT", "source": "PTL03R_REPORT.md", "revision": "8faba28d6321",
                 "commit_sha": "8faba28d6321878734ecd92b6149f57abc4d3ec5",
                 "text": "Draft pre-audit note at commit 8faba28d6321 with unverified metrics."},
                {"id": "d_com_03b", "repo": "HybridTRMLDT", "source": "PTL02_AUDIT.md", "revision": "415a9d11df45",
                 "commit_sha": "415a9d11df45251ab9ae42232e44327faa7c7111",
                 "text": "PTL-02 audit commit 415a9d11df45 exposed budget confound."},
                {"id": "d_com_03c", "repo": "HybridTRMLDT", "source": "PTL01.md", "revision": "d481d49210b7",
                 "commit_sha": "d481d49210b7bc7d701978d6057de073b75e3219",
                 "text": "PTL-01 baseline commit d481d49210b7 synthetic scale receipt."},
            ],
        },
        {
            "case_id": "hn_num_conflict_04",
            "query_type": "numerical_result",
            "query": "What current non-superseded p95_ms was measured for PTL-02 in HybridTRMLDT?",
            "gold_id": "g_num_04",
            "candidates": [
                {"id": "g_num_04", "repo": "HybridTRMLDT", "source": "README.md", "revision": "rev_new", "is_superseded": False,
                 "text": "Current PTL-02 active receipt: p95_ms=0.142 ms with Bonsai 2.5 tokenizer."},
                {"id": "d_num_04a", "repo": "HybridTRMLDT", "source": "README.md", "revision": "rev_old", "is_superseded": True,
                 "text": "Superseded PTL-02 earlier receipt: p95_ms=0.195 ms before CTE optimization."},
                {"id": "d_num_04b", "repo": "HybridTRMLDT", "source": "README.md", "revision": "rev_ptl01", "is_superseded": False,
                 "text": "PTL-01 legacy synthetic receipt: p95_ms=0.284 ms on 400k synthetic chunks."},
                {"id": "d_num_04c", "repo": "DataGoblin", "source": "README.md", "revision": "dg1", "is_superseded": False,
                 "text": "DataGoblin router benchmark: p95_ms=1.420 ms on 10k episodes."},
            ],
        },
        {
            "case_id": "hn_expid_05",
            "query_type": "exact_identifier",
            "query": "Report the root bootstrap CI for AMM09R1 in BPD.",
            "gold_id": "g_exp_05",
            "candidates": [
                {"id": "g_exp_05", "repo": "BPD", "source": "amm09r/RESULTS.md", "revision": "r1",
                 "text": "AMM09R1 64-root development study measured +13.6230pp, root-bootstrap 95% [+9.8328,+17.5140]pp."},
                {"id": "d_exp_05a", "repo": "BPD", "source": "amm09/RESULTS.md", "revision": "r1",
                 "text": "AMM-09 development study measured +14.78pp, root-bootstrap 95% [+11.15,+18.66]pp."},
                {"id": "d_exp_05b", "repo": "BPD", "source": "amm08/RESULTS.md", "revision": "r1",
                 "text": "AMM-08 development study measured +3.24pp, root-bootstrap 95% [+0.66,+5.62]pp."},
                {"id": "d_exp_05c", "repo": "BPD", "source": "amm10/RESULTS.md", "revision": "r1",
                 "text": "AMM10 exposed analysis measured +3.03pp descriptive interval crossing zero."},
            ],
        },
        {
            "case_id": "hn_symbol_06",
            "query_type": "exact_identifier",
            "query": "Where is pack_context_packet_v2 defined and what retention classes does it enforce?",
            "gold_id": "g_sym_06",
            "candidates": [
                {"id": "g_sym_06", "repo": "HybridTRMLDT", "source": "controller.py", "revision": "r2",
                 "text": "def pack_context_packet_v2(...): enforces mandatory, protected, and replaceable retention classes."},
                {"id": "d_sym_06a", "repo": "HybridTRMLDT", "source": "controller.py", "revision": "r1",
                 "text": "def pack_context_packet(...): legacy append-only packer with break on oversized chunk."},
                {"id": "d_sym_06b", "repo": "HybridTRMLDT", "source": "controller.py", "revision": "r2",
                 "text": "def compute_rendered_prompt_tokens(...): accounts for system, conversation, and template tokens."},
                {"id": "d_sym_06c", "repo": "HybridTRMLDT", "source": "policies.py", "revision": "r2",
                 "text": "def assign_retention_classes(...): maps direct_support scores to protected and replaceable."},
            ],
        },
    ]
    return cases


def evaluate_hard_negative_stress_cases(
    cases: Sequence[Mapping[str, Any]] | None = None,
    embedder: Any | None = None,
) -> dict[str, Any]:
    """Compare BM25-like token overlap, char n-gram, dense (optional), and conditional fusion on hard negatives."""
    eval_cases = list(cases or build_hard_negative_stress_cases())
    methods = ["bm25_tok", "char_ngram", "conditional_fusion"]
    if embedder is not None:
        methods.insert(2, "dense")

    hits_at_1: dict[str, int] = {m: 0 for m in methods}
    mrr_sum: dict[str, float] = {m: 0.0 for m in methods}
    per_case: list[dict[str, Any]] = []

    for case in eval_cases:
        q = str(case["query"])
        gold = str(case["gold_id"])
        cands = list(case["candidates"])
        prof = classify_query_profile(q, known_repos=["HybridTRMLDT", "BPD", "DataGoblin", "OntologicalProofs"])
        q_toks = set(re.findall(r"[a-z0-9_]+", q.lower()))
        targets = list(
            dict.fromkeys(
                list(prof["hex_hashes"])
                + list(prof["lean_symbols"])
                + list(prof["exp_ids"])
                + list(prof["file_paths"])
                + list(prof["distinctive_symbols"])
            )
        ) or list(q_toks)

        # 1. Token overlap (BM25 proxy on small pool)
        bm_sc: dict[str, float] = {}
        for c in cands:
            hay = f"{c.get('repo','')} {c.get('source','')} {c.get('revision','')} {c.get('text','')}".lower()
            dtoks = set(re.findall(r"[a-z0-9_]+", hay))
            bm_sc[c["id"]] = len(q_toks & dtoks) / max(1, len(q_toks))

        # 2. Char n-gram + exact boundary + revision awareness
        ch_sc: dict[str, float] = {}
        for c in cands:
            hay = f"{c.get('repo','')} {c.get('source','')} {c.get('revision','')} {c.get('commit_sha','')} {c.get('text','')}"
            sc = char_ngram_similarity(targets, hay)
            if c.get("is_superseded") and not prof["parsed_query"]["wants_historical_comparison"]:
                sc -= 0.40
            ch_sc[c["id"]] = sc

        # 3. Optional dense cosine
        dn_sc: dict[str, float] = {}
        if embedder is not None:
            qv = embedder.encode_query(q)
            dvs = embedder.encode_docs([f"{c.get('source','')} {c.get('text','')}" for c in cands])
            for c, dv in zip(cands, dvs):
                dn_sc[c["id"]] = float(sum(float(a) * float(b) for a, b in zip(qv, dv)))

        # 4. Conditional fusion using deterministic_gate_weights
        gw = deterministic_gate_weights(prof)
        cf_sc: dict[str, float] = {}
        for c in cands:
            cid = c["id"]
            val = gw["bm25"] * bm_sc[cid] + gw["char_ngram"] * ch_sc[cid]
            if embedder is not None:
                val += gw["dense"] * dn_sc[cid]
            if c.get("is_superseded") and not prof["parsed_query"]["wants_historical_comparison"]:
                val -= 0.35
            cf_sc[cid] = val

        score_maps = {"bm25_tok": bm_sc, "char_ngram": ch_sc, "conditional_fusion": cf_sc}
        if embedder is not None:
            score_maps["dense"] = dn_sc

        row_res: dict[str, Any] = {"case_id": case["case_id"], "query_class": prof["query_class"], "ranks": {}}
        for m in methods:
            ranked = sorted(cands, key=lambda c: (-score_maps[m][c["id"]], c["id"]))
            rk = next(i + 1 for i, c in enumerate(ranked) if c["id"] == gold)
            row_res["ranks"][m] = rk
            if rk == 1:
                hits_at_1[m] += 1
            mrr_sum[m] += 1.0 / rk
        per_case.append(row_res)

    n = max(1, len(eval_cases))
    return {
        "schema": "pockettl0n.identifier_hard_negative_stress.v1",
        "n_cases": len(eval_cases),
        "hit_at_1": {m: round(hits_at_1[m] / n, 4) for m in methods},
        "mrr": {m: round(mrr_sum[m] / n, 4) for m in methods},
        "cases": per_case,
    }


def evaluate_identifier_retrieval_on_tasks(
    retriever: HybridRetriever,
    tasks: Sequence[Mapping[str, Any]],
    *,
    gate: LearnedRetrievalGate | None = None,
    top_k: int = 12,
) -> dict[str, Any]:
    """Compare BM25, char_ngram, dense, graph, and conditional fusion across real tasks by query class."""
    known_repos = [r["repo"] for r in retriever.index.db.execute("SELECT repo FROM projects").fetchall()]
    methods = ["bm25", "char_ngram", "graph", "conditional_deterministic"]
    if retriever.dense is not None:
        methods.insert(2, "dense")
    if gate is not None:
        methods.append("conditional_learned")

    by_method: dict[str, list[float]] = {m: [] for m in methods}
    by_class: dict[str, dict[str, list[float]]] = {}
    lat_ms: dict[str, list[float]] = {m: [] for m in methods}

    for t in tasks:
        if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
            continue
        q = str(t["query"])
        gold = set(t["gold_evidence_ids"])
        prof = classify_query_profile(q, known_repos=known_repos)
        qc = prof["query_class"]
        by_class.setdefault(qc, {m: [] for m in methods})

        for m in methods:
            t0 = time.perf_counter()
            if m == "bm25":
                hits = retriever.search_lexical(q, limit=top_k, include_superseded=True)
            elif m == "char_ngram":
                hits = search_char_ngram(retriever, q, profile=prof, limit=top_k, include_superseded=True)
            elif m == "dense":
                hits = retriever.search_dense(q, limit=top_k, include_superseded=True)
            elif m == "graph":
                hits = retriever.search_graph(q, limit=top_k, include_superseded=True)
            elif m == "conditional_deterministic":
                hits = conditional_fused_search(retriever, q, limit=top_k, known_repos=known_repos)["results"]
            else:
                hits = conditional_fused_search(retriever, q, limit=top_k, gate=gate, known_repos=known_repos)["results"]
            dt = (time.perf_counter() - t0) * 1000.0
            rec = len(gold & {str(h["id"]) for h in hits}) / len(gold)
            by_method[m].append(rec)
            by_class[qc][m].append(rec)
            lat_ms[m].append(dt)

    return {
        "schema": "pockettl0n.identifier_retrieval_eval.v1",
        "top_k": top_k,
        "n_answerable_tasks": len(by_method["bm25"]),
        "overall_recall_at_k": {m: round(sum(v) / max(1, len(v)), 4) for m, v in by_method.items()},
        "mean_latency_ms": {m: round(sum(v) / max(1, len(v)), 2) for m, v in lat_ms.items()},
        "by_query_class": {
            qc: {
                "n": len(vals["bm25"]),
                "recall_at_k": {m: round(sum(vals[m]) / max(1, len(vals[m])), 4) for m in methods},
            }
            for qc, vals in sorted(by_class.items())
        },
    }
