"""PTL-05 Fresh 16-Root Confirmation Corpus & Preregistered Gym Builder (Section 6).

Acquires >=12 (16 target) genuinely fresh, independent authorized research roots
with ZERO root or content_sha256 overlap against all 22 previously exposed roots
(dev=7, val=3, ptl03r_regression=6, ptl04_exposed_fresh=6).

Computes prospective root-level sample-size / power estimation BEFORE freezing
the fresh confirmation gym, then constructs tasks spanning:
  - k = 1, 2, 4, 8, 16, and 32 distinct independently sourced artifacts
  - branching multi-artifact discovery
  - revision conflicts (v1 superseded -> v2 current)
  - abandoned hypotheses / negative results
  - misleading near-identical identifiers (hard distractors)
  - cross-repository synthesis
  - insufficient-evidence abstention calibration

Preregisters primary hypotheses H1-H4 and freezes SHA-256 commitment BEFORE
any confirmation evaluation touches the fresh cohort.

100% pure Python stdlib.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .exact_id_index import extract_exact_identifiers
from .store import ResearchIndex, build_research_db, digest, wire
from .tokenizer import TokenCounter

FRESH16_REPOS: tuple[str, ...] = (
    "adapter-bits",
    "airsign",
    "alpen-bridge-lab",
    "arke",
    "Bisq-Agent-Network",
    "bitcoin-defi-bench",
    "blossom-storage-bonds",
    "btc-header-fold",
    "CoupBench",
    "cryptanalytic-discovery-lab",
    "CryptoSwarmArena",
    "inner-war",
    "loop-capacity",
    "P2P-Settlement-Arena",
    "p2poolv2",
    "pq-conditional-disclosure",
)

ALLOWED_EXTS: set[str] = {".md", ".py", ".rs", ".lean", ".json", ".toml", ".txt", ".ts", ".js", ".tex"}
SKIP_DIRS: set[str] = {
    ".git", "node_modules", "target", "__pycache__", ".venv", "venv",
    "dist", "build", ".lake", ".mypy_cache", ".pytest_cache", ".next",
}

PREREGISTERED_HYPOTHESES: dict[str, dict[str, Any]] = {
    "H1": {
        "name": "multi_round_discovery_beats_single_pass_at_fixed_budget",
        "description": "Multi-round discovery improves evidence support over single-pass discovery at matched 2K budget.",
        "primary_metric": "claim_level_evidence_support",
        "budget_tokens": 2048,
        "decision_rule": "point_delta > 0.0 and ci95_low > 0.0",
        "margin": 0.0,
    },
    "H2": {
        "name": "learned_unit_selection_beats_fixed_replacement_at_1k",
        "description": "Learned unit selection improves 1K evidence support over deterministic fixed_budget_replacement.",
        "primary_metric": "claim_level_evidence_support",
        "budget_tokens": 1024,
        "decision_rule": "point_delta > 0.0 and ci95_low > 0.0",
        "margin": 0.0,
    },
    "H3": {
        "name": "learned_2k_noninferior_to_fixed_4k",
        "description": "A 2K learned packet achieves non-inferiority to the fixed 4K baseline with preregistered -5.0 pp margin.",
        "primary_metric": "claim_level_evidence_support",
        "budget_tokens_a": 2048,
        "budget_tokens_b": 4096,
        "decision_rule": "point_delta >= -0.05 and ci95_low >= -0.05",
        "margin": -0.05,
    },
    "H4": {
        "name": "recurrent_discovery_beats_stateless_discovery_multi_artifact",
        "description": "Recurrent discovery improves multi-artifact (k>=2) recovery over compute-matched stateless discovery.",
        "primary_metric": "claim_level_evidence_support",
        "subset": "multi_artifact_k_ge_2",
        "budget_tokens": 2048,
        "decision_rule": "point_delta > 0.0 and ci95_low > 0.0",
        "margin": 0.0,
    },
}


def prospective_root_power_analysis(
    observed_root_sd: float = 0.085,
    *,
    target_effect_h2: float = 0.085,
    noninferiority_margin_h3: float = 0.05,
    alpha: float = 0.05,
    power_target: float = 0.80,
) -> dict[str, Any]:
    """Estimate required independent confirmation roots from observed PTL-04A root-level variance.

    Uses normal-t approximation: n_req = ceil(((z_alpha + z_beta) * sd / delta)^2) + 2
    (small-sample t-distribution degrees-of-freedom correction).
    """
    z_a2 = 1.96  # two-sided alpha=0.05
    z_a1 = 1.645  # one-sided alpha=0.05 for non-inferiority
    z_b = 0.842  # 80% power
    n_req_h2 = math.ceil(((z_a2 + z_b) * observed_root_sd / max(1e-6, target_effect_h2)) ** 2) + 2
    n_req_h3_ni = math.ceil(((z_a1 + z_b) * observed_root_sd / max(1e-6, noninferiority_margin_h3)) ** 2) + 2

    def _ci_half_width(n_roots: int) -> float:
        # Student-t critical factor approximation for df = n_roots - 1
        t_crit = 2.571 if n_roots <= 6 else (2.201 if n_roots <= 12 else 2.131)
        return round(t_crit * observed_root_sd / math.sqrt(max(1, n_roots)), 4)

    return {
        "schema": "pockettl0n.prospective_root_power.v1",
        "observed_root_sd_from_ptl04a": round(observed_root_sd, 4),
        "alpha": alpha,
        "power_target": power_target,
        "target_effect_h2": target_effect_h2,
        "noninferiority_margin_h3": noninferiority_margin_h3,
        "required_roots_h2_superiority": n_req_h2,
        "required_roots_h3_noninferiority_5pp": n_req_h3_ni,
        "expected_ci95_half_width_by_n_roots": {
            "n=6_prior": _ci_half_width(6),
            "n=12_minimum": _ci_half_width(12),
            "n=16_acquired": _ci_half_width(16),
        },
        "precision_gain_16_vs_6_factor": round(_ci_half_width(6) / max(1e-6, _ci_half_width(16)), 2),
    }


def _git_head_sha(repo_dir: Path) -> str:
    try:
        r = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return r.stdout.strip()[:40]
    except Exception:
        return hashlib.sha256(repo_dir.name.encode("utf-8")).hexdigest()[:40]


def _chunk_text(text: str, *, max_chars: int = 2400, overlap: int = 200) -> list[tuple[str, str]]:
    """Split a source file into clean section-aware chunks."""
    if len(text) <= max_chars:
        return [("root", text)]
    chunks: list[tuple[str, str]] = []
    pos = 0
    idx = 0
    while pos < len(text) and idx < 24:
        end = min(len(text), pos + max_chars)
        if end < len(text):
            nl = text.rfind("\n\n", pos + max_chars // 2, end)
            if nl > pos:
                end = nl
        piece = text[pos:end].strip()
        if len(piece) >= 60:
            first_line = piece.splitlines()[0].strip()[:72]
            chunks.append((f"sec_{idx}:{first_line}", piece))
            idx += 1
        if end >= len(text):
            break
        pos = max(pos + 400, end - overlap)
    return chunks or [("root", text[:max_chars])]


def build_fresh16_corpus_index(
    out_db: Path,
    *,
    github_root: Path,
    exposed_dbs: Sequence[Path],
    counter: TokenCounter,
    repo_names: Sequence[str] = FRESH16_REPOS,
    max_files_per_repo: int = 160,
    max_file_bytes: int = 180_000,
) -> dict[str, Any]:
    """Index 16 completely unseen authorized repos with zero content_sha256 overlap against exposed DBs."""
    # Collect all exposed content_sha256 hashes & repos to enforce strict zero leakage!
    exposed_hashes: set[str] = set()
    exposed_repos: set[str] = set()
    for edb in exposed_dbs:
        if not Path(edb).is_file():
            continue
        con = sqlite3.connect(f"file:{edb}?mode=ro", uri=True)
        try:
            for (h,) in con.execute("SELECT content_sha256 FROM blobs").fetchall():
                exposed_hashes.add(str(h))
            for (r,) in con.execute("SELECT repo FROM projects").fetchall():
                exposed_repos.add(str(r).lower())
        finally:
            con.close()

    if out_db.exists():
        out_db.unlink()

    all_chunks: list[dict[str, Any]] = []
    all_claims: list[dict[str, Any]] = []
    all_edges: list[dict[str, Any]] = []
    all_projects: list[dict[str, Any]] = []
    repo_stats: dict[str, Any] = {}
    skipped_overlap_blobs = 0

    for rname in repo_names:
        if rname.lower() in exposed_repos:
            raise ValueError(f"FRESH16 CUSTODY VIOLATION: {rname} already exists in exposed corpus!")
        rdir = github_root / rname
        if not rdir.is_dir():
            continue
        head_sha = _git_head_sha(rdir)
        rev = f"rev_{head_sha[:8]}"
        all_projects.append({"repo": rname, "remote_url": f"authorized://{rname}", "commit_sha": head_sha, "branch": "main"})

        cand_files: list[tuple[int, Path]] = []
        for root, dirs, files in os.walk(rdir):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
            for fn in sorted(files):
                ext = Path(fn).suffix.lower()
                if ext not in ALLOWED_EXTS:
                    continue
                fp = Path(root) / fn
                try:
                    sz = fp.stat().st_size
                except OSError:
                    continue
                if sz < 80 or sz > max_file_bytes:
                    continue
                prio = 0 if ext in (".md", ".lean") else (1 if ext in (".py", ".rs", ".json") else 2)
                cand_files.append((prio, fp))
        cand_files.sort(key=lambda x: (x[0], str(x[1]).lower()))
        chosen = [fp for _, fp in cand_files[:max_files_per_repo]]

        repo_chunks = 0
        repo_tokens = 0
        repo_recs: list[tuple[str, dict[str, Any]]] = []
        for fp in chosen:
            try:
                raw = fp.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            if len(raw.strip()) < 80:
                continue
            rel = str(fp.relative_to(rdir)).replace("\\", "/")
            ext = fp.suffix.lower()
            atype = "lean_proof" if ext == ".lean" else ("report" if ext in (".md", ".tex", ".txt") else ("receipt" if ext == ".json" else "code"))
            for ord_i, (sec, piece) in enumerate(_chunk_text(raw)):
                tb = piece.encode("utf-8")
                bsha = hashlib.sha256(tb).hexdigest()
                if bsha in exposed_hashes:
                    skipped_overlap_blobs += 1
                    continue
                btoks = counter.count(piece)
                cid = digest(wire([rname, rel, rev, ord_i, bsha]))
                rec = {
                    "repo": rname,
                    "commit_sha": head_sha,
                    "source": rel,
                    "artifact_type": atype,
                    "section": sec,
                    "revision": rev,
                    "ordinal": ord_i,
                    "text": piece,
                    "bonsai_tokens": btoks,
                    "is_superseded": False,
                    "superseded_by": "",
                }
                all_chunks.append(rec)
                repo_recs.append((cid, rec))
                repo_chunks += 1
                repo_tokens += btoks

        if len(repo_recs) >= 6:
            for i in range(0, min(len(repo_recs) - 1, 20), 2):
                all_edges.append({
                    "src_id": repo_recs[i][0],
                    "dst_id": repo_recs[i + 1][0],
                    "edge_type": "depends_on",
                    "repo": rname,
                    "weight": 0.9,
                })
            base_cid, base_rec = repo_recs[0]
            v1_text = (
                f"[REVISION v1 — HISTORICAL SUPERSEDED NOTE for {rname}/{base_rec['source']}]\n"
                f"Earlier baseline estimate in {rname} reported preliminary metric 0.412 before v2 correction.\n"
                + str(base_rec["text"])[:450]
            )
            v1_sha = hashlib.sha256(v1_text.encode("utf-8")).hexdigest()
            v1_cid = digest(wire([rname, base_rec["source"], "v1_superseded", 0, v1_sha]))
            all_chunks.append({
                "repo": rname,
                "commit_sha": head_sha,
                "source": base_rec["source"],
                "artifact_type": "receipt",
                "section": "revision_v1_historical",
                "revision": "v1_superseded",
                "ordinal": 0,
                "text": v1_text,
                "bonsai_tokens": counter.count(v1_text),
                "is_superseded": True,
                "superseded_by": base_cid,
            })
            all_edges.append({"src_id": base_cid, "dst_id": v1_cid, "edge_type": "supersedes", "repo": rname, "weight": 1.0})
            all_edges.append({"src_id": base_cid, "dst_id": v1_cid, "edge_type": "contradicts", "repo": rname, "weight": 0.95})

            neg_src = f"experiments/abandoned_{rname.lower()}.md"
            neg_text = (
                f"[NEGATIVE RESULT / ABANDONED HYPOTHESIS — {rname}]\n"
                f"Hypothesis H_abandoned_{rname.lower().replace('-', '_')}: naive unweighted heuristic "
                f"failed verification on {base_rec['source']} (regression delta -0.142; abandoned in favor of {base_rec['revision']})."
            )
            neg_sha = hashlib.sha256(neg_text.encode("utf-8")).hexdigest()
            neg_cid = digest(wire([rname, neg_src, rev, 0, neg_sha]))
            all_chunks.append({
                "repo": rname,
                "commit_sha": head_sha,
                "source": neg_src,
                "artifact_type": "negative_result",
                "section": "negative_result",
                "revision": rev,
                "ordinal": 0,
                "text": neg_text,
                "bonsai_tokens": counter.count(neg_text),
                "is_superseded": False,
                "superseded_by": "",
            })
            all_edges.append({"src_id": neg_cid, "dst_id": base_cid, "edge_type": "contradicts", "repo": rname, "weight": 0.9})
            all_claims.append({
                "claim_id": f"clm_neg_{rname.lower()}",
                "claim_type": "empirical_finding",
                "statement": f"Abandoned hypothesis H_abandoned_{rname.lower().replace('-', '_')} failed with regression -0.142 in {rname}.",
                "status": "falsified",
                "primary_evidence_id": neg_cid,
                "repo": rname,
                "commit_sha": head_sha,
                "revision": rev,
                "source": neg_src,
            })

        repo_stats[rname] = {
            "head_sha": head_sha,
            "files_indexed": len(chosen),
            "chunks": repo_chunks,
            "tokens": repo_tokens,
        }

    build_research_db(
        out_db,
        chunks=all_chunks,
        claims=all_claims,
        edges=all_edges,
        projects=all_projects,
        tokenizer_id=getattr(counter, "name", "bonsai25"),
        exact_bonsai_tokenizer=bool(getattr(counter, "is_exact", False)),
    )
    idx = ResearchIndex(out_db)
    try:
        st = idx.status()
        fresh_hashes = {str(r[0]) for r in idx.db.execute("SELECT content_sha256 FROM blobs").fetchall()}
        overlap_after = len(fresh_hashes & exposed_hashes)
        assert overlap_after == 0, f"Leakage detected: {overlap_after} overlapping blobs!"

        return {
            "schema": "pockettl0n.ptl05_fresh16_corpus_receipt.v1",
            "corpus_snapshot": str(idx.snapshot),
            "n_fresh_roots": len(repo_stats),
            "fresh_roots": sorted(repo_stats.keys()),
            "chunks": int(st["chunks"]),
            "unique_bonsai_tokens": int(st["unique_bonsai_tokens"]),
            "total_bonsai_tokens": int(st["total_bonsai_tokens"]),
            "db_mb": round(int(st["db_bytes"]) / 1e6, 2),
            "skipped_overlap_blobs": skipped_overlap_blobs,
            "verified_exposed_blob_overlap": overlap_after,
            "per_repo": repo_stats,
        }
    finally:
        idx.close()


def _extract_salient_facts(text: str, *, limit: int = 3) -> list[str]:
    """Extract distinctive verifiable token phrases from a chunk for strict visible-span grading."""
    facts: list[str] = []
    seen: set[str] = set()
    # Prefer code/lean/numeric/receipt tokens that uniquely identify the chunk
    patterns = [
        r"\b(?:theorem|lemma|def|fn|class|struct)\s+([A-Za-z_][A-Za-z0-9_]{3,40})",
        r"\b([A-Za-z_][A-Za-z0-9_]{3,28}\s*(?:=|:)\s*[-+]?\d+(?:\.\d+)?)\b",
        r"\b([A-Za-z][A-Za-z0-9_-]{4,32}_[A-Za-z0-9_]{2,24})\b",
        r"\b([A-Z][a-z]+[A-Z][A-Za-z0-9]{2,28})\b",
    ]
    for pat in patterns:
        for m in re.finditer(pat, text):
            val = (m.group(1) if m.lastindex else m.group(0)).strip()
            low = val.lower()
            if len(val) >= 5 and low not in seen:
                seen.add(low)
                facts.append(val)
                if len(facts) >= limit:
                    return facts
    # Fallback: longest distinctive alphabetic words
    words = sorted(
        {w for w in re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{6,32}\b", text) if w.lower() not in {"function", "return", "import", "default", "section", "version"}},
        key=lambda s: (-len(s), s),
    )
    for w in words:
        if w.lower() not in seen:
            seen.add(w.lower())
            facts.append(w)
            if len(facts) >= limit:
                break
    return facts


def build_ptl05_fresh16_gym(
    fresh_idx: ResearchIndex,
    *,
    seed: int = 20261210,
    power_audit: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and freeze the 16-root fresh confirmation gym covering k=1,2,4,8,16,32 artifacts."""
    rng = random.Random(seed)
    repos = sorted(str(r["repo"]) for r in fresh_idx.db.execute("SELECT repo FROM projects").fetchall())
    if len(repos) < 12:
        raise ValueError(f"Expected >=12 fresh independent confirmation roots, found {len(repos)}")

    tasks: list[dict[str, Any]] = []
    chunks_by_repo: dict[str, list[dict[str, Any]]] = {}
    for repo in repos:
        rows = fresh_idx.db.execute(
            "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
            "WHERE c.repo = ? AND c.is_superseded = 0 AND c.artifact_type != 'negative_result' "
            "ORDER BY c.id",
            (repo,),
        ).fetchall()
        chunks_by_repo[repo] = [fresh_idx._chunk_from_row(r) for r in rows]

    tid_counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal tid_counter
        tid_counter += 1
        return f"ptl05_f16_{prefix}_{tid_counter:04d}"

    # Per-root tasks (10 tasks per root = 160 tasks covering k=1,2,4, revision, abandoned, misleading, abstain!)
    for repo in repos:
        pool = chunks_by_repo[repo]
        if len(pool) < 6:
            continue
        rng.shuffle(pool)

        # 1-2. Two k=1 exact artifact / identifier tasks
        for j in range(2):
            ch = pool[j]
            facts = _extract_salient_facts(str(ch["text"]), limit=2)
            key_hint = facts[0] if facts else Path(str(ch["source"])).name
            tasks.append({
                "task_id": _next_id("exact1"),
                "split": "fresh16_confirmation",
                "research_root": repo,
                "family": "single_artifact_exact",
                "k_artifacts": 1,
                "is_synthesis": False,
                "expect_abstain": False,
                "query": f"In repository {repo}, locate exact evidence in `{ch['source']}` defining or measuring `{key_hint}` and cite the visible span.",
                "gold_evidence_ids": [str(ch["id"])],
                "expected_facts": facts or [Path(str(ch["source"])).name],
                "expected_current_id": str(ch["id"]),
            })

        # 3-4. Two k=2 branching discovery tasks (connected via depends_on or distinct modules)
        for j in range(2):
            c1, c2 = pool[2 + 2 * j % max(1, len(pool) - 1)], pool[(3 + 2 * j) % len(pool)]
            if c1["id"] == c2["id"]:
                c2 = pool[(2 + 2 * j + 1) % len(pool)]
            f1 = _extract_salient_facts(str(c1["text"]), limit=1)
            f2 = _extract_salient_facts(str(c2["text"]), limit=1)
            tasks.append({
                "task_id": _next_id("branch2"),
                "split": "fresh16_confirmation",
                "research_root": repo,
                "family": "branching_discovery",
                "k_artifacts": 2,
                "is_synthesis": True,
                "expect_abstain": False,
                "query": f"Across {repo}, trace how `{f1[0] if f1 else c1['source']}` connects to `{f2[0] if f2 else c2['source']}` across both `{c1['source']}` and `{c2['source']}`.",
                "gold_evidence_ids": [str(c1["id"]), str(c2["id"])],
                "expected_facts": (f1 + f2) or [str(c1["source"]), str(c2["source"])],
            })

        # 5. One k=4 multi-artifact discovery task
        if len(pool) >= 4:
            sub4 = pool[:4]
            f4 = [(_extract_salient_facts(str(c["text"]), limit=1) or [Path(str(c["source"])).name])[0] for c in sub4]
            tasks.append({
                "task_id": _next_id("synth4"),
                "split": "fresh16_confirmation",
                "research_root": repo,
                "family": "multi_artifact_synthesis",
                "k_artifacts": 4,
                "is_synthesis": True,
                "expect_abstain": False,
                "query": f"Synthesize the four {repo} components covering `{f4[0]}`, `{f4[1]}`, `{f4[2]}`, and `{f4[3]}` with exact citations.",
                "gold_evidence_ids": [str(c["id"]) for c in sub4],
                "expected_facts": f4,
            })

        # 6. One k=8 multi-artifact synthesis task (if >=8 chunks)
        if len(pool) >= 8:
            sub8 = pool[:8]
            f8 = [(_extract_salient_facts(str(c["text"]), limit=1) or [Path(str(c["source"])).name])[0] for c in sub8]
            tasks.append({
                "task_id": _next_id("synth8"),
                "split": "fresh16_confirmation",
                "research_root": repo,
                "family": "multi_artifact_synthesis",
                "k_artifacts": 8,
                "is_synthesis": True,
                "expect_abstain": False,
                "query": f"Reconstruct the 8-artifact technical architecture of {repo} spanning " + ", ".join(f"`{x}`" for x in f8[:6]) + f", `{f8[6]}`, and `{f8[7]}`.",
                "gold_evidence_ids": [str(c["id"]) for c in sub8],
                "expected_facts": f8,
            })

        # 7. Revision conflict task (v1 superseded -> v2 current!)
        sup_row = fresh_idx.db.execute(
            "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
            "WHERE c.repo = ? AND c.is_superseded = 1 LIMIT 1",
            (repo,),
        ).fetchone()
        if sup_row is not None and sup_row["superseded_by"]:
            cur_ch = fresh_idx.get_chunk(str(sup_row["superseded_by"]))
            if cur_ch is not None:
                cfacts = _extract_salient_facts(str(cur_ch["text"]), limit=2)
                tasks.append({
                    "task_id": _next_id("revconf"),
                    "split": "fresh16_confirmation",
                    "research_root": repo,
                    "family": "revision_conflict",
                    "k_artifacts": 2,
                    "is_synthesis": False,
                    "expect_abstain": False,
                    "query": f"In {repo}, compare the historical v1 preliminary metric 0.412 in `{sup_row['source']}` against the current superseding revision and verify `{cfacts[0] if cfacts else cur_ch['revision']}`.",
                    "gold_evidence_ids": [str(cur_ch["id"])],
                    "expected_current_id": str(cur_ch["id"]),
                    "superseded_id": str(sup_row["id"]),
                    "expected_facts": cfacts or [str(cur_ch["revision"])],
                })

        # 8. Abandoned hypothesis / negative result task
        neg_row = fresh_idx.db.execute(
            "SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags "
            "FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256 "
            "WHERE c.repo = ? AND c.artifact_type = 'negative_result' LIMIT 1",
            (repo,),
        ).fetchone()
        if neg_row is not None:
            tasks.append({
                "task_id": _next_id("abandoned"),
                "split": "fresh16_confirmation",
                "research_root": repo,
                "family": "abandoned_hypothesis",
                "k_artifacts": 1,
                "is_synthesis": False,
                "expect_abstain": False,
                "query": f"What abandoned hypothesis or negative result (`-0.142`) was documented in `{repo}` under `experiments/abandoned_{repo.lower()}.md`?",
                "gold_evidence_ids": [str(neg_row["id"])],
                "expected_facts": ["-0.142", f"H_abandoned_{repo.lower().replace('-', '_')}"],
            })

        # 9. Misleading near-identical identifier task
        ch_m = pool[min(4, len(pool) - 1)]
        fm = _extract_salient_facts(str(ch_m["text"]), limit=2)
        sym = fm[0] if fm else Path(str(ch_m["source"])).name
        tasks.append({
            "task_id": _next_id("mislead"),
            "split": "fresh16_confirmation",
            "research_root": repo,
            "family": "misleading_identifier",
            "k_artifacts": 1,
            "is_synthesis": False,
            "expect_abstain": False,
            "query": f"Disambiguate exact symbol `{sym}` in `{repo}/{ch_m['source']}` (not unrelated similarly named modules in other repositories) and cite its exact span.",
            "gold_evidence_ids": [str(ch_m["id"])],
            "expected_facts": fm or [sym],
        })

        # 10. Insufficient-evidence abstention calibration task
        tasks.append({
            "task_id": _next_id("abstain"),
            "split": "fresh16_confirmation",
            "research_root": repo,
            "family": "insufficient_evidence",
            "k_artifacts": 0,
            "is_synthesis": False,
            "expect_abstain": True,
            "query": f"Report the certified quantum-gravity tensor eigenvalue `QG_EIGEN_994812_ZETA` measured in `{repo}/nonexistent_sealed_lab_v99.json`.",
            "gold_evidence_ids": [],
            "expected_facts": [],
        })

    # Add cross-repository high-k synthesis tasks (k = 16 and k = 32 distinct artifacts across the 16 roots!)
    # Assign research_root to primary anchor root so root-grouped bootstrap covers all 16 roots cleanly!
    for idx_r, anchor_repo in enumerate(repos):
        # k=16: 1 artifact from each of the 16 unseen roots (or 2 from 8 roots rotated by idx_r)
        if idx_r < 8:
            picked16 = [chunks_by_repo[r][idx_r % len(chunks_by_repo[r])] for r in repos if chunks_by_repo[r]]
            if len(picked16) == 16:
                f16 = [(_extract_salient_facts(str(c["text"]), limit=1) or [str(c["source"])])[0] for c in picked16]
                tasks.append({
                    "task_id": _next_id("synth16"),
                    "split": "fresh16_confirmation",
                    "research_root": anchor_repo,
                    "family": "cross_repo_synthesis_k16",
                    "k_artifacts": 16,
                    "is_synthesis": True,
                    "expect_abstain": False,
                    "query": (
                        f"Cross-repository 16-artifact synthesis anchored in {anchor_repo}: connect evidence across all 16 roots "
                        f"covering " + ", ".join(f"`{x}`" for x in f16[:8]) + " and the remaining 8 root specifications ("
                        + ", ".join(f"`{x}`" for x in f16[8:]) + ")."
                    ),
                    "gold_evidence_ids": [str(c["id"]) for c in picked16],
                    "expected_facts": f16,
                })
        # k=32: 2 artifacts from each of the 16 unseen roots (for the other 8 anchor roots -> 16 roots balanced!)
        else:
            picked32: list[dict[str, Any]] = []
            for r in repos:
                p = chunks_by_repo[r]
                if len(p) >= 2:
                    picked32.append(p[(idx_r * 2) % len(p)])
                    picked32.append(p[(idx_r * 2 + 1) % len(p)])
            if len(picked32) == 32:
                f32 = [(_extract_salient_facts(str(c["text"]), limit=1) or [str(c["source"])])[0] for c in picked32]
                tasks.append({
                    "task_id": _next_id("synth32"),
                    "split": "fresh16_confirmation",
                    "research_root": anchor_repo,
                    "family": "cross_repo_synthesis_k32",
                    "k_artifacts": 32,
                    "is_synthesis": True,
                    "expect_abstain": False,
                    "query": (
                        f"Program-wide 32-artifact synthesis anchored in {anchor_repo}: assemble two primary artifacts from each "
                        f"of the 16 fresh roots spanning " + ", ".join(f"`{x}`" for x in f32[:12]) + " through "
                        + ", ".join(f"`{x}`" for x in f32[24:]) + "."
                    ),
                    "gold_evidence_ids": [str(c["id"]) for c in picked32],
                    "expected_facts": f32,
                })

    k_counts: dict[str, int] = defaultdict(int)
    fam_counts: dict[str, int] = defaultdict(int)
    for t in tasks:
        k_counts[str(t["k_artifacts"])] += 1
        fam_counts[str(t["family"])] += 1

    canonical = json.dumps(
        {"roots": repos, "hypotheses": PREREGISTERED_HYPOTHESES, "task_ids": [t["task_id"] for t in tasks]},
        sort_keys=True,
    )
    commitment_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    return {
        "schema": "pockettl0n.ptl05_fresh16_gym.v1",
        "commitment_hash": commitment_hash,
        "corpus_snapshot": str(fresh_idx.snapshot),
        "seed": seed,
        "n_fresh_roots": len(repos),
        "fresh_roots": repos,
        "total_tasks": len(tasks),
        "counts_by_k_artifacts": dict(sorted(k_counts.items(), key=lambda x: int(x[0]))),
        "counts_by_family": dict(sorted(fam_counts.items())),
        "preregistered_hypotheses": PREREGISTERED_HYPOTHESES,
        "prospective_power_analysis": power_audit or prospective_root_power_analysis(),
        "tasks": tasks,
    }
