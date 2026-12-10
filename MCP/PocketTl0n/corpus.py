"""Phase C: Opt-in research memory corpus builder with provenance, dedup & graph extraction.

Ingests authorized research repositories (source code, papers, Lean proofs, experimental
receipts, research reports, negative results, and approved exports), preserves provenance at
commit/document/section/chunk levels, deduplicates identical content while keeping all source
relationships, enforces strict secret/credential/PII exclusion, counts actual model tokens
with the Bonsai tokenizer (separating unique vs duplicated/overlapping tokens), and extracts
typed research claims (6 epistemic classes) and graph edges (9 relation types).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .store import (
    ARTIFACT_TYPES,
    CLAIM_TYPES,
    EDGE_TYPES,
    build_research_db,
    digest,
    wire,
)
from .tokenizer import TokenCounter, load_bonsai_tokenizer

def _default_repo_registry() -> list[dict[str, Any]]:
    """Build portable opt-in repository candidates relative to $HOME / env overrides."""
    home = Path.home()
    gh = Path(os.environ.get("POCKETTL0N_GITHUB_ROOT", str(home / "Documents" / "GitHub")))
    ml = gh / "MoralityLabAI"
    wt = Path(os.environ.get("POCKETTL0N_WORKTREE_ROOT", str(home / "wt")))
    extra_root = Path(os.environ.get("POCKETTL0N_EXTRA_ROOT", str(home)))
    this_repo = Path(__file__).resolve().parents[2]
    return [
        {"repo": "HybridTRMLDT", "root": "HybridTRMLDT", "tier": 1, "paths": [str(this_repo), str(ml / "HybridTRMLDT")]},
        {"repo": "LoopedTransformers", "root": "LoopedTransformers", "tier": 1, "paths": [str(home / "LoopedTransformers"), str(ml / "LoopedTransformers")]},
        {"repo": "BPD", "root": "BPD", "tier": 1, "paths": [str(ml / "BPD")]},
        {"repo": "DataGoblin", "root": "DataGoblin", "tier": 1, "paths": [str(ml / "DataGoblin")]},
        {"repo": "EvalMath", "root": "EvalMath", "tier": 1, "paths": [str(ml / "EvalMath")]},
        {"repo": "LudoJinn", "root": "LudoJinn", "tier": 1, "paths": [str(ml / "jinn-or-beast-paper")]},
        {"repo": "GPTStoryworld", "root": "LudoJinn", "tier": 2, "paths": [str(ml / "GPTStoryworld")]},
        {"repo": "TRMStoryworld", "root": "LudoJinn", "tier": 2, "paths": [str(ml / "TRMStoryworld")]},
        {"repo": "sweepweave-ts", "root": "LudoJinn", "tier": 2, "paths": [str(ml / "sweepweave-ts")]},
        {"repo": "SatsHedgeZero", "root": "SatsHedgeZero", "tier": 1, "paths": [str(wt / "SatsHedgeZero"), str(gh / "SatsHedgeZero")]},
        {"repo": "TradeLayer-Rust", "root": "TradeLayer-Rust", "tier": 1, "paths": [str(extra_root / "TradeLayer-Rust"), str(gh / "TradeLayer-Rust"), "/mnt/d/tlsr", "D:/tlsr"]},
        {"repo": "JurassicBitcoin", "root": "JurassicBitcoin", "tier": 1, "paths": [str(wt / "jb-pqvm-05"), str(wt / "jb-klvm-01"), str(gh / "jurassic-bitcoin")]},
        {"repo": "UTXO-Ref", "root": "JurassicBitcoin", "tier": 1, "paths": [str(extra_root / "UTXO-Ref"), str(gh / "UTXO-Ref"), "/mnt/d/utxoref-formal", "D:/utxoref-formal"]},
        {"repo": "semaev-index-calculus", "root": "ECDSA_Lean", "tier": 1, "paths": [str(home / "semaev-scale"), str(home / "semaev-d7"), str(gh / "semaev-index-calculus")]},
        {"repo": "OntologicalProofs", "root": "ECDSA_Lean", "tier": 1, "paths": [str(home / "neoplatonic_lean_repo"), str(gh / "OntologicalProofs")]},
        {"repo": "MathCan", "root": "ECDSA_Lean", "tier": 1, "paths": [str(gh / "MathCan-sccg10"), str(wt / "mathcan-lts05"), str(gh / "MathCan")]},
        {"repo": "Compactification-Theory", "root": "Compactification", "tier": 3, "paths": [str(ml / "Compactification-Theory")]},
        {"repo": "Control-Harness", "root": "ControlHarness", "tier": 3, "paths": [str(ml / "Control-Harness")]},
        {"repo": "FurlingExperiments", "root": "FurlingExperiments", "tier": 3, "paths": [str(ml / "FurlingExperiments")]},
        {"repo": "RSITopology", "root": "RSITopology", "tier": 3, "paths": [str(ml / "RSITopology")]},
        {"repo": "param-decomp", "root": "ParamDecomp", "tier": 3, "paths": [str(ml / "param-decomp")]},
        {"repo": "SelfModels", "root": "SelfModels", "tier": 3, "paths": [str(ml / "SelfModels")]},
        {"repo": "percolation-interp", "root": "PercolationInterp", "tier": 3, "paths": [str(ml / "percolation-interp")]},
        {"repo": "ConstitutionalAlignment", "root": "ConstitutionalAlignment", "tier": 3, "paths": [str(ml / "ConstitutionalAlignment")]},
        {"repo": "trm_observability_harness", "root": "HybridTRMLDT", "tier": 3, "paths": [str(ml / "trm_observability_harness")]},
    ]


DEFAULT_REPO_REGISTRY: list[dict[str, Any]] = _default_repo_registry()

ALLOWED_EXTS = {
    ".py", ".rs", ".lean", ".md", ".txt", ".tex", ".json", ".jsonl",
    ".toml", ".yml", ".yaml", ".ts", ".js", ".c", ".h", ".cpp", ".cu", ".sh",
}

SKIP_DIRS = {
    ".git", "node_modules", "target", "__pycache__", ".venv", "venv", ".lake",
    "build", "dist", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".tox",
    "_kept-secrets", "private-canaries", "private", "secrets", "credentials",
    "embargoed", "sealed", ".cargo", ".elan",
}

DENY_PATH_PATTERNS = [
    re.compile(r"(?:^|[/\\])(?:\.env|.*secret.*|.*credential.*|.*apikey.*|.*private[_-]?key.*|hug\.txt|wandb\.txt|claude\.txt|tinker\.txt|vercel\.txt)", re.I),
    re.compile(r"\.(?:pem|key|p12|pfx|kdbx|wallet|dat|bin|pt|pth|safetensors|gguf|onnx|whl|zip|tar|gz|mp4|wav|png|jpg|jpeg|webp|gif|pdf)$", re.I),
    re.compile(r"(?:^|[/\\])(?:private[-_]?blinding|private[-_]?canaries|private[-_]?export|embargoed|sealed[_-]?test)", re.I),
]

# Content-level secret & sensitive credential scanners (never log matched values!)
SECRET_CONTENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openai_or_anthropic_key", re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b")),
    ("huggingface_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |PGP )?PRIVATE KEY-----")),
    ("bip32_xprv", re.compile(r"\b(?:xprv|tprv|zprv)[1-9A-HJ-NP-Za-km-z]{80,}\b")),
    ("inline_bearer_secret", re.compile(r"Authorization\s*:\s*Bearer\s+[A-Za-z0-9._-]{24,}", re.I)),
]

PII_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@(?:gmail|yahoo|hotmail|proton|outlook|icloud)\.[A-Za-z]{2,}\b", re.I)

_LEAN_DECL_RE = re.compile(
    r"^(?:private\s+|protected\s+)?(theorem|lemma|axiom|def|structure|inductive|class)\s+([A-Za-z0-9_'.]+)(.*)",
    re.M,
)
_LEAN_IMPORT_RE = re.compile(r"^import\s+([A-Za-z0-9_.]+)", re.M)
_MD_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.M)
_PY_DEF_RE = re.compile(r"^(?:async\s+)?(def|class)\s+([A-Za-z0-9_]+)\s*\(", re.M)
_RS_DEF_RE = re.compile(r"^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(fn|struct|enum|trait|impl)\s+([A-Za-z0-9_<>]+)", re.M)
_NEG_RESULT_RE = re.compile(
    r"\b(?:negative\s+result|falsified|refuted|failed\s+to|did\s+not\s+beat|null\s+result|pilot_only|"
    r"redesign_or_pilot_only|below\s+threshold|reverted|superseded\s+by|contradicts|regression)\b",
    re.I,
)
_METRIC_RE = re.compile(
    r"\b([A-Za-z][A-Za-z0-9_/%-]{2,32})\s*(?:=|:)\s*(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?%?)",
)
_SUPERSEDE_RE = re.compile(r"\b(?:superseded\s+by|replaced\s+by|obsoletes|supersedes)\s+[`'\"]?([A-Za-z0-9_./:-]{3,80})", re.I)
_REPRODUCE_RE = re.compile(r"\b(?:reproduces?|replicated?|verified\s+against)\s+[`'\"]?([A-Za-z0-9_./:-]{3,80})", re.I)
_CONTRADICT_RE = re.compile(r"\b(?:contradicts?|conflicts?\s+with|falsifies?|refutes?)\s+[`'\"]?([A-Za-z0-9_./:-]{3,80})", re.I)


def _git_info(repo_dir: Path) -> dict[str, str]:
    def _run(args: list[str]) -> str:
        try:
            r = subprocess.run(
                ["git", "-C", str(repo_dir), *args],
                capture_output=True, text=True, timeout=5, check=False,
            )
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            return ""

    return {
        "commit_sha": _run(["rev-parse", "HEAD"]) or "local-uncommitted",
        "branch": _run(["rev-parse", "--abbrev-ref", "HEAD"]) or "unknown",
        "remote_url": _run(["remote", "get-url", "origin"]),
    }


def _git_prior_revisions(repo_dir: Path, rel_paths: list[str], max_commits: int = 2) -> list[tuple[str, str, str]]:
    """Fetch up to ``max_commits`` earlier historical snapshots of key reports/READMEs."""
    out: list[tuple[str, str, str]] = []
    for rel in rel_paths:
        try:
            log = subprocess.run(
                ["git", "-C", str(repo_dir), "log", "--skip=1", f"-n{max_commits}", "--format=%H", "--", rel],
                capture_output=True, text=True, timeout=5, check=False,
            )
            if log.returncode != 0:
                continue
            for sha in [s.strip() for s in log.stdout.splitlines() if s.strip()]:
                show = subprocess.run(
                    ["git", "-C", str(repo_dir), "show", f"{sha}:{rel}"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5, check=False,
                )
                if show.returncode == 0 and show.stdout.strip():
                    out.append((rel, sha, show.stdout))
        except Exception:
            continue
    return out


def classify_artifact(rel_path: str, text: str) -> str:
    low = rel_path.lower()
    ext = Path(low).suffix
    if ext == ".lean":
        return "proof"
    if any(k in low for k in ("receipt", "scale_receipt", "summary.json", "metrics.json", "results/", "scores/", "eval_")):
        return "receipt"
    if ext in (".tex",) or "paper" in low or "whitepaper" in low:
        return "paper"
    if any(k in low for k in ("conversation", "transcript", "chat_export", "threads")):
        return "conversation_export"
    if ext in (".md", ".txt"):
        if _NEG_RESULT_RE.search(text[:2000]):
            return "negative_result"
        if any(k in low for k in ("report", "audit", "protocol", "results", "synthesis", "review", "readme")):
            return "report"
        return "report"
    if ext in (".py", ".rs", ".ts", ".js", ".c", ".h", ".cpp", ".cu", ".sh"):
        return "source_code"
    if ext in (".toml", ".yml", ".yaml"):
        return "config"
    if ext in (".json", ".jsonl"):
        if _NEG_RESULT_RE.search(text[:2000]):
            return "negative_result"
        return "receipt"
    return "other"


def has_secret_or_private_content(text: str) -> str | None:
    for name, pat in SECRET_CONTENT_PATTERNS:
        if pat.search(text):
            return name
    return None


def redact_personal_emails(text: str) -> str:
    return PII_EMAIL_RE.sub("<redacted-email>", text)


def _is_denied_path(rel_path: str) -> bool:
    for pat in DENY_PATH_PATTERNS:
        if pat.search(rel_path):
            return True
    return False


def chunk_document(
    text: str,
    rel_path: str,
    artifact_type: str,
    *,
    max_chunk_chars: int = 3600,
    overlap_chars: int = 240,
) -> list[tuple[str, str]]:
    """Structure-aware chunking returning ``[(section_label, chunk_text), ...]``."""
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    ext = Path(rel_path).suffix.lower()

    sections: list[tuple[str, str]] = []
    if ext == ".md":
        matches = list(_MD_HEADING_RE.finditer(text))
        if matches:
            if matches[0].start() > 0:
                preamble = text[: matches[0].start()].strip()
                if preamble:
                    sections.append(("preamble", preamble))
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                sec = m.group(2).strip()[:120]
                sections.append((sec, text[start:end].strip()))
        else:
            sections.append(("document", text))
    elif ext == ".lean":
        matches = list(_LEAN_DECL_RE.finditer(text))
        if matches:
            if matches[0].start() > 0:
                hdr = text[: matches[0].start()].strip()
                if hdr:
                    sections.append(("imports_header", hdr))
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                sec = f"{m.group(1)} {m.group(2)}"
                sections.append((sec, text[start:end].strip()))
        else:
            sections.append(("lean_file", text))
    elif ext in (".py", ".rs"):
        pat = _PY_DEF_RE if ext == ".py" else _RS_DEF_RE
        matches = list(pat.finditer(text))
        if matches and len(text) > max_chunk_chars:
            if matches[0].start() > 0:
                hdr = text[: matches[0].start()].strip()
                if hdr:
                    sections.append(("module_header", hdr))
            for i, m in enumerate(matches):
                start = m.start()
                end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
                sec = f"{m.group(1)} {m.group(2)}"
                sections.append((sec, text[start:end].strip()))
        else:
            sections.append((Path(rel_path).name, text))
    else:
        sections.append((Path(rel_path).name, text))

    # Merge tiny adjacent sections and split oversized ones with bounded overlap
    chunks: list[tuple[str, str]] = []
    cur_sec = ""
    cur_buf = ""
    for sec, body in sections:
        if not body:
            continue
        if len(body) <= max_chunk_chars:
            if cur_buf and len(cur_buf) + len(body) + 2 <= max_chunk_chars and ext not in (".lean", ".md"):
                cur_buf = cur_buf + "\n\n" + body
            else:
                if cur_buf:
                    chunks.append((cur_sec, cur_buf))
                cur_sec, cur_buf = sec, body
        else:
            if cur_buf:
                chunks.append((cur_sec, cur_buf))
                cur_sec, cur_buf = "", ""
            step = max(400, max_chunk_chars - overlap_chars)
            part = 0
            for pos in range(0, len(body), step):
                sub = body[pos : pos + max_chunk_chars].strip()
                if sub:
                    label = sec if part == 0 else f"{sec}#p{part}"
                    chunks.append((label, sub))
                    part += 1
                if pos + max_chunk_chars >= len(body):
                    break
    if cur_buf:
        chunks.append((cur_sec, cur_buf))

    # Hard byte cap safeguard (32 KB UTF-8)
    safe: list[tuple[str, str]] = []
    for sec, body in chunks:
        b = body.encode("utf-8")
        if len(b) > 30000:
            body = b[:30000].decode("utf-8", errors="ignore")
        if body.strip():
            safe.append((sec, body))
    return safe


def extract_claims_and_edges(
    chunk_records: list[dict[str, Any]],
    repo_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically extract typed claims (6 classes) and research edges (9 types)."""
    claims: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []

    # Indexes for linking
    by_repo_source_rev: dict[tuple[str, str], list[dict[str, Any]]] = {}
    repo_anchor_chunk: dict[str, str] = {}
    lean_theorem_chunk: dict[str, str] = {}
    file_first_chunk: dict[tuple[str, str], str] = {}

    for rec in chunk_records:
        cid = rec["_id"]
        repo = rec["repo"]
        src = rec["source"]
        if repo not in repo_anchor_chunk or src.lower() in ("readme.md", "agents.md"):
            repo_anchor_chunk[repo] = cid
        if (repo, src) not in file_first_chunk:
            file_first_chunk[(repo, src)] = cid
        by_repo_source_rev.setdefault((repo, src), []).append(rec)

    known_repo_pats = [
        (rn, re.compile(rf"\b{re.escape(rn)}\b", re.I))
        for rn in sorted(set(repo_names), key=len, reverse=True)
        if len(rn) >= 3
    ]

    for rec in chunk_records:
        cid = rec["_id"]
        repo = rec["repo"]
        src = rec["source"]
        rev = rec["revision"]
        commit = rec["commit_sha"]
        atype = rec["artifact_type"]
        sec = rec["section"]
        text = rec["text"]

        # 1. Lean formal proofs & axioms
        if atype == "proof" and src.lower().endswith(".lean"):
            for m in _LEAN_DECL_RE.finditer(text):
                kind, name, sig = m.group(1), m.group(2), m.group(3).strip()[:200]
                if kind in ("theorem", "lemma", "axiom"):
                    lean_theorem_chunk[name] = cid
                    ctype = "proof" if kind in ("theorem", "lemma") and "sorry" not in text else "conjecture"
                    stmt = f"Lean {kind} {name} in {repo}/{src}: {sig}"
                    cl_id = "cl_" + digest(wire([repo, src, rev, kind, name]))[:16]
                    claims.append(
                        {
                            "claim_id": cl_id,
                            "claim_type": ctype,
                            "statement": stmt,
                            "status": "active",
                            "primary_evidence_id": cid,
                            "repo": repo,
                            "commit_sha": commit,
                            "revision": rev,
                            "source": src,
                            "metrics": {"lean_kind": kind, "has_sorry": "sorry" in text},
                        }
                    )
                    if kind in ("theorem", "lemma"):
                        edges.append(
                            {
                                "src_id": cid,
                                "dst_id": cl_id,
                                "edge_type": "proves",
                                "evidence_id": cid,
                                "repo": repo,
                                "metadata": {"theorem": name},
                            }
                        )
            for im in _LEAN_IMPORT_RE.finditer(text):
                mod = im.group(1)
                edges.append(
                    {
                        "src_id": cid,
                        "dst_id": f"lean_module:{mod}",
                        "edge_type": "depends_on",
                        "evidence_id": cid,
                        "repo": repo,
                        "metadata": {"import": mod},
                    }
                )

        # 2. Receipts, hardware measurements, simulations, empirical & negative findings
        elif atype in ("receipt", "report", "paper", "negative_result"):
            first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")[:220]
            metrics = {m.group(1): m.group(2) for m in list(_METRIC_RE.finditer(text))[:8]}
            low = text.lower()
            is_neg = atype == "negative_result" or bool(_NEG_RESULT_RE.search(text[:1500]))
            if any(k in low for k in ("rtx 5080", "vram", "tok/s", "latency", "ms ", "mib", "gib", "gpu")):
                ctype = "hardware_measurement"
            elif any(k in low for k in ("simulation", "synthetic", "monte carlo", "gym")):
                ctype = "simulation"
            elif any(k in low for k in ("proposed", "plan", "todo", "future experiment", "ptl-04")):
                ctype = "proposed_experiment"
            elif any(k in low for k in ("conjecture", "hypothesis")):
                ctype = "conjecture"
            else:
                ctype = "empirical_finding"

            status = "falsified" if ("falsified" in low or "refuted" in low) else (
                "superseded" if rec.get("is_superseded") else (
                    "disputed" if ("contradict" in low or "conflict" in low) else "active"
                )
            )
            if metrics or is_neg or atype in ("receipt", "paper") or rec["ordinal"] == 0:
                cl_id = "cl_" + digest(wire([cid, ctype]))[:16]
                stmt = f"[{repo}/{src} :: {sec}] {first_line}"
                claims.append(
                    {
                        "claim_id": cl_id,
                        "claim_type": ctype,
                        "statement": stmt[:420],
                        "status": status,
                        "primary_evidence_id": cid,
                        "repo": repo,
                        "commit_sha": commit,
                        "revision": rev,
                        "source": src,
                        "metrics": metrics,
                    }
                )
                if is_neg:
                    edges.append(
                        {
                            "src_id": cid,
                            "dst_id": cl_id,
                            "edge_type": "falsifies" if status == "falsified" else "contradicts",
                            "evidence_id": cid,
                            "repo": repo,
                            "metadata": {"reason": "negative_result_or_disputed"},
                        }
                    )
                elif atype == "receipt":
                    edges.append(
                        {
                            "src_id": cid,
                            "dst_id": cl_id,
                            "edge_type": "benchmarks" if "bench" in low or "tok/s" in low else "supports",
                            "evidence_id": cid,
                            "repo": repo,
                            "metadata": {"metrics_count": len(metrics)},
                        }
                    )
                elif _REPRODUCE_RE.search(text):
                    edges.append(
                        {
                            "src_id": cid,
                            "dst_id": cl_id,
                            "edge_type": "reproduces",
                            "evidence_id": cid,
                            "repo": repo,
                            "metadata": {},
                        }
                    )

        # 3. Source code implementing/benchmarking its repo's specs/papers
        elif atype == "source_code" and rec["ordinal"] == 0:
            anchor = repo_anchor_chunk.get(repo)
            if anchor and anchor != cid:
                etype = "benchmarks" if ("bench" in src.lower() or "eval" in src.lower()) else "implements"
                edges.append(
                    {
                        "src_id": cid,
                        "dst_id": anchor,
                        "edge_type": etype,
                        "evidence_id": cid,
                        "repo": repo,
                        "metadata": {"source": src},
                    }
                )

        # 4. Cross-repository dependency & reference edges (limit to first chunks to avoid noise)
        if rec["ordinal"] <= 1:
            for other_repo, pat in known_repo_pats:
                if other_repo == repo:
                    continue
                if pat.search(text[:2400]):
                    dst = repo_anchor_chunk.get(other_repo)
                    if dst:
                        etype = "depends_on"
                        if "benchmark" in text[:800].lower():
                            etype = "benchmarks"
                        elif "reproduc" in text[:800].lower():
                            etype = "reproduces"
                        elif "contradict" in text[:800].lower() or "falsif" in text[:800].lower():
                            etype = "contradicts"
                        edges.append(
                            {
                                "src_id": cid,
                                "dst_id": dst,
                                "edge_type": etype,
                                "evidence_id": cid,
                                "repo": repo,
                                "metadata": {"cross_repo": f"{repo}->{other_repo}"},
                            }
                        )

    # 5. Multi-revision supersession & contradiction chains for identical (repo, source)
    for (repo, src), recs in by_repo_source_rev.items():
        revs = {}
        for r in recs:
            if r["ordinal"] == 0:
                revs[r["revision"]] = r
        if len(revs) >= 2:
            # Order: historical revisions first, HEAD last (marked via metadata.is_head)
            ordered = sorted(
                revs.values(),
                key=lambda x: (1 if x.get("metadata", {}).get("is_head") else 0, x["revision"]),
            )
            for older, newer in zip(ordered, ordered[1:]):
                if older["_content_sha"] != newer["_content_sha"]:
                    older["is_superseded"] = True
                    older["superseded_by"] = newer["_id"]
                    edges.append(
                        {
                            "src_id": newer["_id"],
                            "dst_id": older["_id"],
                            "edge_type": "supersedes",
                            "evidence_id": newer["_id"],
                            "repo": repo,
                            "weight": 1.5,
                            "metadata": {"source": src, "old_rev": older["revision"], "new_rev": newer["revision"]},
                        }
                    )
                    # If numbers changed between revisions, add a revision-conflict edge
                    m_old = {m.group(1): m.group(2) for m in _METRIC_RE.finditer(older["text"])}
                    m_new = {m.group(1): m.group(2) for m in _METRIC_RE.finditer(newer["text"])}
                    changed = [k for k in (set(m_old) & set(m_new)) if m_old[k] != m_new[k]]
                    if changed:
                        edges.append(
                            {
                                "src_id": newer["_id"],
                                "dst_id": older["_id"],
                                "edge_type": "contradicts",
                                "evidence_id": newer["_id"],
                                "repo": repo,
                                "weight": 1.3,
                                "metadata": {"changed_metrics": changed[:8]},
                            }
                        )

    return claims, edges


def discover_repositories(
    registry: list[dict[str, Any]] | None = None,
    *,
    max_tier: int = 3,
) -> list[dict[str, Any]]:
    """Resolve existing authorized local repositories and attach pinned Git provenance."""
    found = []
    for entry in (registry or DEFAULT_REPO_REGISTRY):
        if int(entry.get("tier", 1)) > max_tier:
            continue
        chosen = None
        for p in entry["paths"]:
            if Path(p).is_dir():
                chosen = Path(p).resolve()
                break
        if chosen is None:
            continue
        gi = _git_info(chosen)
        found.append(
            {
                "repo": entry["repo"],
                "root": entry.get("root", entry["repo"]),
                "tier": int(entry.get("tier", 1)),
                "local_path": str(chosen),
                "commit_sha": gi["commit_sha"],
                "branch": gi["branch"],
                "remote_url": gi["remote_url"],
            }
        )
    return found


def build_research_corpus(
    db_path: str | Path,
    *,
    manifest_out: str | Path | None = None,
    target_tokens: int | None = None,
    max_per_repo_tokens: int | None = None,
    max_tier: int = 3,
    max_file_bytes: int = 2_000_000,
    include_history: bool = True,
    counter: TokenCounter | None = None,
    registry: list[dict[str, Any]] | None = None,
    extract_graph: bool = True,
) -> dict[str, Any]:
    """Build an immutable PocketTl0n corpus DB up to ``target_tokens`` real Bonsai tokens."""
    t0 = time.perf_counter()
    tok = counter or load_bonsai_tokenizer(allow_fallback=True)
    repos = discover_repositories(registry, max_tier=max_tier)

    chunk_records: list[dict[str, Any]] = []
    projects: list[dict[str, Any]] = []
    exclusions: dict[str, int] = {
        "denied_path": 0,
        "oversized_file": 0,
        "content_policy_excluded": 0,
        "decode_error": 0,
    }
    per_repo_manifest: list[dict[str, Any]] = []

    running_unique_tokens = 0
    running_total_tokens = 0
    seen_blob_tokens: dict[str, int] = {}

    for rinfo in repos:
        rpath = Path(rinfo["local_path"])
        repo_name = rinfo["repo"]
        commit = rinfo["commit_sha"]
        rev_short = commit[:12] if len(commit) >= 12 else commit

        files: list[Path] = []
        for dp, dns, fns in os.walk(rpath):
            dns[:] = sorted(d for d in dns if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(fns):
                ext = os.path.splitext(fn)[1].lower()
                if ext not in ALLOWED_EXTS:
                    continue
                p = Path(dp) / fn
                rel = p.relative_to(rpath).as_posix()
                if _is_denied_path(rel):
                    exclusions["denied_path"] += 1
                    continue
                try:
                    sz = p.stat().st_size
                except OSError:
                    continue
                if sz == 0 or sz > max_file_bytes:
                    exclusions["oversized_file"] += 1
                    continue
                files.append(p)

        # Prioritize high-signal docs, proofs, receipts, reports first so smaller tiers (1M/10M)
        # get balanced coverage across every research root!
        def _priority(p: Path) -> tuple[int, str]:
            rel = p.relative_to(rpath).as_posix().lower()
            ext = p.suffix.lower()
            if rel in ("readme.md", "agents.md") or "report" in rel or "paper" in rel:
                return (0, rel)
            if ext == ".lean":
                return (1, rel)
            if "receipt" in rel or "result" in rel or ext == ".md":
                return (2, rel)
            if ext in (".py", ".rs"):
                return (3, rel)
            return (4, rel)

        files.sort(key=_priority)

        # Fair per-repo token quota so every authorized research root receives balanced coverage.
        repo_token_cap = max_per_repo_tokens
        if repo_token_cap is None and target_tokens is not None and target_tokens <= 25_000_000:
            repo_token_cap = max(50_000, int(target_tokens / max(1, len(repos))))

        repo_files_ingested = 0
        repo_chunks = 0
        repo_total_toks = 0
        repo_unique_toks = 0
        history_candidates: list[str] = []

        for fpath in files:
            if repo_token_cap is None and target_tokens is not None and running_unique_tokens >= target_tokens:
                break
            if repo_token_cap is not None and repo_unique_toks >= repo_token_cap:
                break
            rel = fpath.relative_to(rpath).as_posix()
            try:
                raw_text = fpath.read_text(encoding="utf-8", errors="strict")
            except (UnicodeDecodeError, OSError):
                exclusions["decode_error"] += 1
                continue

            if has_secret_or_private_content(raw_text) is not None:
                exclusions["content_policy_excluded"] += 1
                continue

            clean_text = redact_personal_emails(raw_text)
            atype = classify_artifact(rel, clean_text)
            pieces = chunk_document(clean_text, rel, atype)
            if not pieces:
                continue

            tok_counts = tok.count_batch([p[1] for p in pieces])
            repo_files_ingested += 1
            if rel.lower().endswith(".md") and len(history_candidates) < 6:
                history_candidates.append(rel)

            for ordinal, ((sec_lbl, body), tcnt) in enumerate(zip(pieces, tok_counts)):
                csha = hashlib.sha256(body.encode("utf-8")).hexdigest()
                cid = digest(wire([repo_name, rel, rev_short, ordinal, csha]))
                rec = {
                    "_id": cid,
                    "_content_sha": csha,
                    "repo": repo_name,
                    "commit_sha": commit,
                    "source": rel,
                    "artifact_type": atype,
                    "section": sec_lbl,
                    "revision": rev_short,
                    "ordinal": ordinal,
                    "text": body,
                    "bonsai_tokens": tcnt,
                    "is_superseded": False,
                    "superseded_by": "",
                    "metadata": {"root": rinfo["root"], "is_head": True},
                }
                chunk_records.append(rec)
                repo_chunks += 1
                repo_total_toks += tcnt
                running_total_tokens += tcnt
                if csha not in seen_blob_tokens:
                    seen_blob_tokens[csha] = tcnt
                    repo_unique_toks += tcnt
                    running_unique_tokens += tcnt

        # Ingest selected earlier Git revisions so compare_revisions / supersedes are grounded in real git history!
        if include_history and history_candidates and (target_tokens is None or running_unique_tokens < target_tokens * 1.05):
            for rel, old_sha, old_text in _git_prior_revisions(rpath, history_candidates, max_commits=1):
                if has_secret_or_private_content(old_text):
                    continue
                old_text = redact_personal_emails(old_text)
                old_rev = old_sha[:12]
                if old_rev == rev_short:
                    continue
                atype = classify_artifact(rel, old_text)
                pieces = chunk_document(old_text, rel, atype)[:4]
                tok_counts = tok.count_batch([p[1] for p in pieces])
                for ordinal, ((sec_lbl, body), tcnt) in enumerate(zip(pieces, tok_counts)):
                    csha = hashlib.sha256(body.encode("utf-8")).hexdigest()
                    cid = digest(wire([repo_name, rel, old_rev, ordinal, csha]))
                    rec = {
                        "_id": cid,
                        "_content_sha": csha,
                        "repo": repo_name,
                        "commit_sha": old_sha,
                        "source": rel,
                        "artifact_type": atype,
                        "section": sec_lbl,
                        "revision": old_rev,
                        "ordinal": ordinal,
                        "text": body,
                        "bonsai_tokens": tcnt,
                        "is_superseded": False,
                        "superseded_by": "",
                        "metadata": {"root": rinfo["root"], "is_head": False},
                    }
                    chunk_records.append(rec)
                    repo_chunks += 1
                    repo_total_toks += tcnt
                    running_total_tokens += tcnt
                    if csha not in seen_blob_tokens:
                        seen_blob_tokens[csha] = tcnt
                        repo_unique_toks += tcnt
                        running_unique_tokens += tcnt

        projects.append(
            {
                "repo": repo_name,
                "remote_url": rinfo["remote_url"],
                "commit_sha": commit,
                "branch": rinfo["branch"],
                "unresolved_questions": [],
            }
        )
        per_repo_manifest.append(
            {
                "repo": repo_name,
                "root": rinfo["root"],
                "tier": rinfo["tier"],
                "remote_url": rinfo["remote_url"],
                "commit_sha": commit,
                "branch": rinfo["branch"],
                "files_ingested": repo_files_ingested,
                "chunks": repo_chunks,
                "total_bonsai_tokens": repo_total_toks,
                "unique_bonsai_tokens": repo_unique_toks,
            }
        )
        if repo_token_cap is None and target_tokens is not None and running_unique_tokens >= target_tokens:
            break

    claims, edges = ([], [])
    if extract_graph:
        claims, edges = extract_claims_and_edges(chunk_records, [r["repo"] for r in repos])

    # Manifest is strictly scrubbed of local filesystem paths so it is safe to commit to Git.
    manifest = {
        "schema": "pockettl0n.corpus_manifest.v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target_tokens": target_tokens,
        "tokenizer_id": tok.tokenizer_id,
        "exact_bonsai_tokenizer": tok.exact_bonsai,
        "repos": per_repo_manifest,
        "exclusions": exclusions,
    }
    manifest_sha = digest(wire(manifest))

    stats = build_research_db(
        db_path,
        chunk_records,
        claims=claims,
        edges=edges,
        projects=projects,
        tokenizer_id=tok.tokenizer_id,
        exact_bonsai_tokenizer=tok.exact_bonsai,
        manifest_sha256=manifest_sha,
        extra_meta={"exclusions": exclusions},
    )
    elapsed = round(time.perf_counter() - t0, 3)
    stats["build_seconds"] = elapsed
    stats["db_bytes"] = Path(db_path).stat().st_size
    stats["manifest_sha256"] = manifest_sha
    stats["excluded_files_total"] = sum(exclusions.values())
    manifest["build_receipt"] = stats

    if manifest_out:
        out_p = Path(manifest_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    return manifest


def _public_cli_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    """Select only aggregate numeric/hash build stats safe for clear-text CLI output."""
    safe_keys = (
        "snapshot",
        "chunks",
        "unique_blobs",
        "total_bonsai_tokens",
        "unique_bonsai_tokens",
        "claims",
        "edges",
        "build_seconds",
        "db_bytes",
        "manifest_sha256",
        "excluded_files_total",
    )
    return {k: receipt[k] for k in safe_keys if k in receipt}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build PocketTl0n opt-in multi-repo research corpus")
    p.add_argument("db", help="Output path for new immutable SQLite corpus DB (outside Git)")
    p.add_argument("--manifest-out", help="Path to write scrubbed shareable corpus manifest JSON")
    p.add_argument("--target-tokens", type=int, default=None, help="Target unique model tokens (e.g. 1000000, 10000000, 100000000)")
    p.add_argument("--max-per-repo-tokens", type=int, default=None, help="Optional per-repo unique token cap for multi-repo balance")
    p.add_argument("--max-tier", type=int, default=3, help="Max repository tier (1=core 10 roots, 2=+LudoJinn, 3=+all authorized)")
    p.add_argument("--gguf", help="Optional Bonsai 2.5 GGUF path for exact tokenizer")
    p.add_argument("--tokenizer-cache", help="Optional tokenizer JSON cache path")
    p.add_argument("--no-history", action="store_true", help="Skip prior git commit snapshots")
    p.add_argument("--no-graph", action="store_true", help="Skip claim & graph extraction (fastest for 100M build)")
    args = p.parse_args(argv)

    tok = load_bonsai_tokenizer(args.gguf, cache_json=args.tokenizer_cache, allow_fallback=True)
    res = build_research_corpus(
        args.db,
        manifest_out=args.manifest_out,
        target_tokens=args.target_tokens,
        max_per_repo_tokens=args.max_per_repo_tokens,
        max_tier=args.max_tier,
        include_history=not args.no_history,
        counter=tok,
        extract_graph=not args.no_graph,
    )
    print(json.dumps(_public_cli_receipt(res["build_receipt"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
