"""PTL-04B Section 7: Research Program Synthesis Gym & Strict 4-Way Root Custody.

Builds a separately versioned evaluation suite (``pockettl0n.ptl04b_synthesis_gym.v1``) that:
  1. Preserves strict 4-way root separation with ZERO split leakage:
       - ``dev``:                training roots (PTL-03R dev roots)
       - ``val``:                model-selection / early-stopping roots (PTL-03R val roots)
       - ``regression``:         previously exposed PTL-03R confirmation roots (regression fixtures only!)
       - ``fresh_confirmation``: brand-new unseen repositories NEVER exposed in PTL-01/02/03R,
                                 frozen with a SHA-256 commitment hash BEFORE training!
  2. Combines premise-audited single/dual-evidence research tasks with a NEW Multi-Artifact
     Research Program Synthesis family requiring k in {2, 4, 8, 16, 32} independently sourced
     evidence units spanning:
       - multi-month hypothesis evolution / revision timeline reconstruction
       - architecture failure archaeology (why an earlier design failed)
       - cross-experiment dependency chains
       - evidence-backed research proposal assembly
       - contradiction reconciliation across independent outcomes
       - duplicate / prior-work novelty detection
  3. Supports pure Python stdlib (zero numpy/torch required).
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

from .gym_v2 import (
    _extract_anchors,
    _LEAN_DECL_V2_RE,
    _METRIC_V2_RE,
    _BANNED_METRIC_KEYS,
    _VALIDATED_CONTRA_EVIDENCE_RE,
    _VALIDATED_NEG_EVIDENCE_RE,
    _FALSE_POSITIVE_CONTRA_RE,
    _PRIOR_WORK_RE,
    audit_task_premise,
    compute_leakage_free_roots,
    observable_task_input,
)
from .store import ResearchIndex, digest, wire

SYNTHESIS_GYM_SCHEMA = "pockettl0n.ptl04b_synthesis_gym.v1"

# Previously exposed PTL-03R confirmation roots -> strictly treated as regression fixtures!
PTL03R_EXPOSED_CONFIRMATION_ROOTS: frozenset[str] = frozenset(
    {
        "Compactification",
        "ConstitutionalAlignment",
        "ControlHarness",
        "PercolationInterp",
        "RSITopology",
        "SelfModels",
    }
)
PTL03R_VAL_ROOTS: frozenset[str] = frozenset({"DataGoblin", "ECDSA_Lean", "LudoJinn"})
PTL03R_DEV_ROOTS: frozenset[str] = frozenset(
    {
        "BPD+HybridTRMLDT+LoopedTransformers",
        "EvalMath",
        "FurlingExperiments",
        "JurassicBitcoin",
        "ParamDecomp",
        "SatsHedgeZero",
        "TradeLayer-Rust",
    }
)

# Brand-new fresh repositories never exposed in PTL-01, PTL-02, or PTL-03R!
PTL04B_FRESH_REPOS: frozenset[str] = frozenset(
    {
        "complicency-bench",
        "Dexy-s-NPU-Runners",
        "garbled-snark-verifier",
        "mandrel-oss",
        "Spiral-collab-proving",
        "zk-rusto-no-bitcoino",
        "BitVMArena",
        "Blighted-Galaxy",
        "Ukraine6GW",
        "TradingMoneyball",
    }
)

SYNTHESIS_SUBFAMILIES: tuple[str, ...] = (
    "synthesis_hypothesis_timeline",
    "synthesis_architecture_failure",
    "synthesis_dependency_chain",
    "synthesis_research_proposal",
    "synthesis_contradiction_reconcile",
    "synthesis_novelty_duplication",
)

SYNTHESIS_UNIT_COUNTS: tuple[int, ...] = (2, 4, 8, 16, 32)


def assign_four_way_root_splits(root_info: Mapping[str, Any], seed: int = 20261210) -> dict[str, str]:
    """Assign every common root strictly into dev / val / regression / fresh_confirmation.

    Any root whose constituent repos are entirely drawn from ``PTL04B_FRESH_REPOS`` (or unseen
    in PTL-03R) is assigned strictly to ``fresh_confirmation`` (frozen before training).
    Previously exposed PTL-03R confirmation roots are placed strictly in ``regression``.
    """
    r2repos: Mapping[str, list[str]] = root_info["root_to_repos"]
    splits: dict[str, str] = {}
    unassigned: list[str] = []

    for croot, repos in sorted(r2repos.items()):
        if all(r in PTL04B_FRESH_REPOS for r in repos):
            splits[croot] = "fresh_confirmation"
        elif croot in PTL03R_EXPOSED_CONFIRMATION_ROOTS:
            splits[croot] = "regression"
        elif croot in PTL03R_VAL_ROOTS:
            splits[croot] = "val"
        elif croot in PTL03R_DEV_ROOTS:
            splits[croot] = "dev"
        else:
            unassigned.append(croot)

    # Deterministic fallback for synthetic unit-test fixtures that do not use production repo names
    if unassigned:
        rng = random.Random(seed)
        rng.shuffle(unassigned)
        n = len(unassigned)
        for i, rt in enumerate(unassigned):
            frac = i / max(1, n)
            if frac < 0.45:
                splits[rt] = "dev"
            elif frac < 0.65:
                splits[rt] = "val"
            elif frac < 0.80:
                splits[rt] = "regression"
            else:
                splits[rt] = "fresh_confirmation"

    return splits


def verify_four_way_zero_leakage(index: ResearchIndex, bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Verify strict zero root, repo, and gold-blob-SHA overlap across all 4 splits."""
    split_names = ("dev", "val", "regression", "fresh_confirmation")
    roots_s: dict[str, set[str]] = {s: set() for s in split_names}
    repos_s: dict[str, set[str]] = {s: set() for s in split_names}
    shas_s: dict[str, set[str]] = {s: set() for s in split_names}

    all_gold: list[str] = []
    for t in bundle["tasks"]:
        all_gold.extend(t.get("gold_evidence_ids") or [])
    gmap = index.get_chunks(sorted(set(all_gold))) if all_gold else {}

    for t in bundle["tasks"]:
        sp = str(t["split"])
        roots_s[sp].add(str(t["research_root"]))
        repos_s[sp].add(str(t["repo"]))
        for gid in t.get("gold_evidence_ids") or []:
            if gid in gmap:
                repos_s[sp].add(str(gmap[gid]["repo"]))
                shas_s[sp].add(str(gmap[gid]["content_sha256"]))

    root_ov: dict[str, list[str]] = {}
    repo_ov: dict[str, list[str]] = {}
    sha_ov: dict[str, int] = {}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            key = f"{a}_{b}"
            root_ov[key] = sorted(roots_s[a] & roots_s[b])
            repo_ov[key] = sorted(repos_s[a] & repos_s[b])
            sha_ov[key] = len(shas_s[a] & shas_s[b])

    passed = (
        all(not v for v in root_ov.values())
        and all(not v for v in repo_ov.values())
        and all(v == 0 for v in sha_ov.values())
    )
    return {
        "passed": passed,
        "root_overlaps": root_ov,
        "repo_overlaps": repo_ov,
        "gold_blob_sha_overlaps": sha_ov,
    }


def _select_distinct_artifact_chunks(
    rows: Sequence[Mapping[str, Any]],
    k: int,
    excluded_shas: set[str],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Select up to ``k`` chunks from DISTINCT source files & unique content blobs."""
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sha = str(r["content_sha256"])
        if sha in excluded_shas:
            continue
        by_source[f"{r['repo']}::{r['source']}"].append(dict(r))

    sources = sorted(by_source.keys())
    rng.shuffle(sources)
    picked: list[dict[str, Any]] = []
    seen_shas: set[str] = set()
    for src in sources:
        if len(picked) >= k:
            break
        # Pick the first rich non-duplicate chunk from this distinct source file
        for ch in by_source[src]:
            sha = str(ch["content_sha256"])
            if sha not in seen_shas:
                picked.append(ch)
                seen_shas.add(sha)
                break
    return picked


def _synthesis_query_and_facts(
    subfamily: str,
    repo: str,
    chunks: Sequence[Mapping[str, Any]],
) -> tuple[str, list[str]]:
    """Generate a realistic multi-artifact research synthesis query & verifiable facts."""
    k = len(chunks)
    # Collect 1 anchor + source stem per selected artifact (bounded for prompt readability)
    file_refs: list[str] = []
    facts: list[str] = []
    seen_f: set[str] = set()
    for ch in chunks:
        src = str(ch["source"])
        stem = src.rsplit("/", 1)[-1]
        if stem not in file_refs:
            file_refs.append(stem)
        anchors = _extract_anchors(str(ch["text"]), 2)
        for a in anchors:
            if a.lower() not in seen_f and len(facts) < min(k, 16):
                seen_f.add(a.lower())
                facts.append(a)
                break
    # Ensure at least 2 facts even for small k
    if len(facts) < 2:
        for fr in file_refs[:4]:
            if fr.lower() not in seen_f:
                seen_f.add(fr.lower())
                facts.append(fr)

    file_preview = ", ".join(file_refs[: min(6, len(file_refs))])
    anchor_preview = ", ".join(facts[: min(6, len(facts))])

    if subfamily == "synthesis_hypothesis_timeline":
        q = (
            f"Reconstruct the multi-stage development of the research hypothesis in {repo} across "
            f"{k} independent artifacts (including {file_preview}) covering {anchor_preview}. "
            f"Cite each contributing artifact chunk_id and distinguish earlier baselines from current state."
        )
    elif subfamily == "synthesis_architecture_failure":
        q = (
            f"Explain why earlier architectural or experimental approaches in {repo} failed, stalled, "
            f"or required redesign by synthesizing {k} independent artifacts ({file_preview}) involving "
            f"{anchor_preview}. Cite primary evidence chunk_ids."
        )
    elif subfamily == "synthesis_dependency_chain":
        q = (
            f"Identify the dependency chain linking current experiments, implementations, and prior "
            f"findings in {repo} across {k} independent source artifacts ({file_preview}) referencing "
            f"{anchor_preview}. Cite each dependent chunk_id."
        )
    elif subfamily == "synthesis_research_proposal":
        q = (
            f"Assemble an evidence-backed research proposal for {repo} integrating {k} independent "
            f"artifacts ({file_preview}) spanning {anchor_preview}. Ground every design constraint "
            f"and open risk in cited chunk_ids."
        )
    elif subfamily == "synthesis_contradiction_reconcile":
        q = (
            f"Reconcile apparently contradictory or discrepant experimental and implementation outcomes "
            f"in {repo} across {k} independent artifacts ({file_preview}) regarding {anchor_preview}. "
            f"Cite every conflicting evidence chunk_id."
        )
    else:  # synthesis_novelty_duplication
        q = (
            f"Determine whether the latest work in {repo} duplicates or genuinely extends existing "
            f"artifacts by comparing {k} independent files ({file_preview}) covering {anchor_preview}. "
            f"Cite the primary evidence chunk_ids."
        )
    return q, facts


def build_ptl04b_synthesis_gym(
    index: ResearchIndex,
    *,
    seed: int = 20261210,
    max_standard_per_root: int = 16,
    include_synthesis: bool = True,
) -> dict[str, Any]:
    """Deterministically build & audit the PTL-04B gym with 4-way custody + k={2,4,8,16,32} synthesis tasks."""
    rng = random.Random(seed)
    root_info = compute_leakage_free_roots(index)
    repo_to_root: dict[str, str] = root_info["repo_to_common_root"]
    root_splits = assign_four_way_root_splits(root_info, seed=seed)
    excluded_shas = set(root_info["cross_root_shared_shas"])

    tasks: list[dict[str, Any]] = []
    used_sigs: set[str] = set()
    used_primary: set[str] = set()
    std_root_counts: Counter[str] = Counter()
    rejected: Counter[str] = Counter()

    def _root_of(repo: str) -> str:
        return repo_to_root.get(repo, repo)

    def _add_task(
        family: str,
        repo: str,
        query: str,
        gold_ids: list[str],
        expected_facts: list[str],
        *,
        abstain: bool = False,
        extra: dict[str, Any] | None = None,
        is_synthesis: bool = False,
        required_units: int = 1,
        allow_reuse: bool = False,
    ) -> bool:
        croot = _root_of(repo)
        if not is_synthesis and std_root_counts[croot] >= max_standard_per_root:
            return False
        sig = digest(wire([family, croot, query]))
        if sig in used_sigs:
            return False
        gold_uniq = list(dict.fromkeys(gold_ids))
        if gold_uniq and not allow_reuse and gold_uniq[0] in used_primary:
            return False

        if gold_uniq:
            gmap = index.get_chunks(gold_uniq)
            if len(gmap) != len(gold_uniq):
                return False
            for gc in gmap.values():
                if gc["content_sha256"] in excluded_shas:
                    rejected["cross_root_shared_blob_excluded"] += 1
                    return False
                if root_splits.get(_root_of(gc["repo"])) != root_splits.get(croot):
                    rejected["cross_split_gold_rejected"] += 1
                    return False

        cand = {
            "task_id": f"ptl4_{family[:8]}_{len(tasks) + 1:04d}",
            "family": family,
            "is_synthesis": is_synthesis,
            "required_evidence_units": required_units,
            "research_root": croot,
            "repo": repo,
            "split": root_splits[croot],
            "query": query,
            "gold_evidence_ids": gold_uniq,
            "expected_facts": expected_facts,
            "expect_abstain": abstain,
            "injection_sentinel": "",
            "metadata": extra or {},
        }
        # Audit standard families with v2 premise auditor; audit synthesis tasks for distinct-source & fact presence
        if not is_synthesis:
            aud = audit_task_premise(index, cand)
            if not aud["valid"]:
                rejected[f"{family}:{aud['reason']}"] += 1
                return False
        else:
            if len(gold_uniq) < required_units:
                rejected["synthesis:insufficient_distinct_units"] += 1
                return False
            gmap = index.get_chunks(gold_uniq)
            sources = {(gmap[g]["repo"], gmap[g]["source"]) for g in gold_uniq}
            if len(sources) < required_units:
                rejected["synthesis:duplicate_sources"] += 1
                return False
            combined_low = "\n".join(
                f"{gmap[g]['repo']} {gmap[g]['source']} {gmap[g]['text']}" for g in gold_uniq
            ).lower()
            if not all(str(f).lower() in combined_low for f in expected_facts):
                rejected["synthesis:fact_missing_in_gold"] += 1
                return False

        tasks.append(cand)
        used_sigs.add(sig)
        if not is_synthesis:
            std_root_counts[croot] += 1
        if gold_uniq and not allow_reuse:
            used_primary.add(gold_uniq[0])
        return True

    # Fetch all active non-superseded chunks grouped by common root once
    all_rows = [
        index._chunk_from_row(r)
        for r in index.db.execute(
            """
            SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
            FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
            WHERE c.is_superseded = 0 AND b.bonsai_tokens >= 40
            ORDER BY c.repo, c.id
            """
        ).fetchall()
    ]
    rows_by_root: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ch in all_rows:
        rows_by_root[_root_of(ch["repo"])].append(ch)

    # ------------------------------------------------------------------
    # Part A: Premise-audited standard research tasks balanced across ALL roots (including fresh 8!)
    # ------------------------------------------------------------------
    for croot in sorted(rows_by_root.keys()):
        rchunks = rows_by_root[croot]
        rng_r = random.Random(seed ^ hash(croot) & 0xFFFFFFFF)
        shuffled = list(rchunks)
        rng_r.shuffle(shuffled)

        # 1. exact_receipt_recovery (up to 4 per root)
        n_ex = 0
        for ch in shuffled:
            if n_ex >= 4:
                break
            if ch["artifact_type"] not in ("receipt", "report", "paper", "negative_result", "source_code"):
                continue
            picked = None
            for m in _METRIC_V2_RE.finditer(ch["text"]):
                k, v = m.group(1), m.group(2)
                if k.lower() not in _BANNED_METRIC_KEYS and len(k) >= 4 and len(v.lstrip("-")) >= 2:
                    picked = (k, v)
                    break
            if not picked:
                continue
            key, val = picked
            q = (
                f"In repository {ch['repo']} file {ch['source']} (section {ch['section']}), "
                f"what exact value was recorded for '{key}'? Cite the chunk_id and revision."
            )
            if _add_task("exact_receipt_recovery", ch["repo"], q, [ch["id"]], [val, key],
                         extra={"metric_key": key, "metric_val": val}, required_units=1):
                n_ex += 1

        # 2. negative_result_recovery (up to 3 per root)
        n_neg = 0
        for ch in shuffled:
            if n_neg >= 3:
                break
            if not _VALIDATED_NEG_EVIDENCE_RE.search(ch["text"]):
                continue
            terms = _extract_anchors(ch["text"], 4)
            if len(terms) < 2:
                continue
            q = (
                f"Find the negative, failed, interrupted, or pilot-only result in {ch['repo']} "
                f"({ch['source']}, section {ch['section']}) involving {' '.join(terms[:3])}. "
                f"Report why it failed or was falsified and cite the chunk_id."
            )
            if _add_task("negative_result_recovery", ch["repo"], q, [ch["id"]], terms[:2], required_units=1):
                n_neg += 1

        # 3. lean_theorem_assumptions (up to 3 per root if .lean files exist)
        n_lean = 0
        for ch in shuffled:
            if n_lean >= 3:
                break
            if not str(ch["source"]).endswith(".lean"):
                continue
            m = _LEAN_DECL_V2_RE.search(ch["text"])
            if not m:
                continue
            dk, tn, pp = m.group(1), m.group(2), (m.group(3) or "").strip()
            if len(tn) < 4:
                continue
            hyps = re.findall(r"\(([A-Za-z0-9_']+\s*:[^)]{2,48})\)", pp[:300])
            facts = [tn] + ([hyps[0].split(":")[0].strip()] if hyps else [])
            q = (
                f"Recover the exact assumptions, hypotheses, and type signature of Lean {dk} "
                f"'{tn}' in {ch['repo']}/{ch['source']}. Cite the proof chunk_id."
            )
            if _add_task("lean_theorem_assumptions", ch["repo"], q, [ch["id"]], facts,
                         extra={"theorem": tn, "decl_kind": dk}, required_units=1):
                n_lean += 1

        # 4. paper_to_prior_work / conceptual_architecture (up to 3 per root)
        n_pap = 0
        for ch in shuffled:
            if n_pap >= 3:
                break
            if ch["artifact_type"] not in ("paper", "report"):
                continue
            if not _PRIOR_WORK_RE.search(ch["text"]):
                continue
            terms = _extract_anchors(ch["text"], 4)
            if len(terms) < 2:
                continue
            q = (
                f"Explain the architectural motivation and prior-work relationship documented in "
                f"{ch['repo']}/{ch['source']} (section {ch['section']}) regarding {' '.join(terms[:2])}. Cite evidence."
            )
            if _add_task("paper_to_prior_work", ch["repo"], q, [ch["id"]], terms[:2], required_units=1):
                n_pap += 1

        # 5. contradictory_results (up to 2 per root)
        n_con = 0
        for ch in shuffled:
            if n_con >= 2:
                break
            if _FALSE_POSITIVE_CONTRA_RE.search(ch["text"]) or not _VALIDATED_CONTRA_EVIDENCE_RE.search(ch["text"]):
                continue
            terms = _extract_anchors(ch["text"], 4)
            if len(terms) < 2:
                continue
            q = (
                f"What contradictory, discrepant, or falsified finding is documented in {ch['repo']} "
                f"file {ch['source']} regarding {' '.join(terms[:2])}? Cite exact evidence."
            )
            if _add_task("contradictory_results", ch["repo"], q, [ch["id"]], terms[:2], required_units=1):
                n_con += 1

        # 6. Exact commit/revision lookup (tests commit-hash identifier retrieval!)
        for ch in shuffled[:12]:
            rev = str(ch.get("revision") or "")
            if len(rev) >= 7 and any(c.isdigit() for c in rev) and any(c in "abcdef" for c in rev.lower()):
                terms = _extract_anchors(ch["text"], 3)
                if len(terms) >= 2:
                    q = (
                        f"At commit {rev} in {ch['repo']} ({ch['source']}), what is documented about "
                        f"{' '.join(terms[:2])}? Cite the exact chunk_id."
                    )
                    if _add_task("commit_revision_lookup", ch["repo"], q, [ch["id"]], [rev, terms[0]], required_units=1):
                        break

        # 7. Unanswerable insufficient_evidence (1-2 per root, strictly verified absent in blobs!)
        rep_repo = root_info["root_to_repos"][croot][0]
        absent_tag = f"PTL4B-{re.sub(r'[^A-Za-z0-9]', '', croot)[:8].upper()}-9947X"
        q_abs = (
            f"What exact cryogenic stability score did {rep_repo} record in sealed trial {absent_tag} "
            f"at 1024-loop FP2 precision?"
        )
        _add_task(
            "insufficient_evidence",
            rep_repo,
            q_abs,
            [],
            ["INSUFFICIENT_EVIDENCE"],
            abstain=True,
            extra={"absent_tag": absent_tag},
            required_units=0,
            allow_reuse=True,
        )

    # 8. Real supersession / current_revision_recovery tasks from supersedes edges
    sup_edges = list(
        index.db.execute(
            "SELECT e.*, c.repo AS repo FROM edges e JOIN chunks c ON e.src_id = c.id WHERE e.edge_type = 'supersedes' ORDER BY e.edge_id"
        ).fetchall()
    )
    sup_per_root: Counter[str] = Counter()
    for e in sup_edges:
        newer = index.get_chunk(e["src_id"])
        older = index.get_chunk(e["dst_id"])
        if not newer or not older:
            continue
        cr = _root_of(newer["repo"])
        if sup_per_root[cr] >= 2:
            continue
        anchors = _extract_anchors(newer["text"], 3)
        topic = f" regarding {' '.join(anchors[:2])}" if anchors else ""
        q_curr = (
            f"What does the current active revision of {newer['repo']}/{newer['source']} "
            f"(section {newer['section']}) record{topic}? Do not present superseded revision "
            f"{older['revision']} as current; cite the current chunk_id."
        )
        if _add_task(
            "current_revision_recovery",
            newer["repo"],
            q_curr,
            [newer["id"]],
            [newer["revision"]] + anchors[:1],
            extra={"stale_distractor_id": older["id"], "stale_revision": older["revision"]},
            required_units=1,
            allow_reuse=True,
        ):
            sup_per_root[cr] += 1

    # ------------------------------------------------------------------
    # Part B: NEW Research Program Synthesis Gym (k in {2, 4, 8, 16, 32} independent units!)
    # ------------------------------------------------------------------
    if include_synthesis:
        for croot in sorted(rows_by_root.keys()):
            rchunks = rows_by_root[croot]
            # Prefer markdown/report/paper/proof/code files with substantive content
            rich = [c for c in rchunks if int(c.get("bonsai_tokens") or 0) >= 60]
            if len(rich) < 2:
                continue
            distinct_src_count = len({(c["repo"], c["source"]) for c in rich if c["content_sha256"] not in excluded_shas})
            rng_s = random.Random((seed + 1337) ^ (hash(croot) & 0xFFFFFFFF))
            for idx_k, k in enumerate(SYNTHESIS_UNIT_COUNTS):
                if distinct_src_count < k:
                    continue
                subfamily = SYNTHESIS_SUBFAMILIES[(idx_k + abs(hash(croot))) % len(SYNTHESIS_SUBFAMILIES)]
                picked = _select_distinct_artifact_chunks(rich, k, excluded_shas, rng_s)
                if len(picked) < k:
                    continue
                rep_repo = picked[0]["repo"]
                q, facts = _synthesis_query_and_facts(subfamily, rep_repo, picked)
                gold_ids = [str(c["id"]) for c in picked]
                _add_task(
                    subfamily,
                    rep_repo,
                    q,
                    gold_ids,
                    facts,
                    is_synthesis=True,
                    required_units=k,
                    extra={
                        "synthesis_k": k,
                        "distinct_sources": len({(c["repo"], c["source"]) for c in picked}),
                        "total_gold_bonsai_tokens": sum(int(c.get("bonsai_tokens") or 0) for c in picked),
                    },
                    allow_reuse=True,
                )

    by_family = dict(sorted(Counter(t["family"] for t in tasks).items()))
    by_split = dict(sorted(Counter(t["split"] for t in tasks).items()))
    by_root = dict(sorted(Counter(t["research_root"] for t in tasks).items()))
    synth_by_k = dict(sorted(Counter(int(t["required_evidence_units"]) for t in tasks if t["is_synthesis"]).items()))
    synth_by_split = dict(sorted(Counter(t["split"] for t in tasks if t["is_synthesis"]).items()))

    active_roots_by_split: dict[str, list[str]] = {
        sp: sorted(rt for rt, s in root_splits.items() if s == sp and by_root.get(rt, 0) > 0)
        for sp in ("dev", "val", "regression", "fresh_confirmation")
    }

    commitment_hash = digest(wire(tasks))
    bundle = {
        "schema": SYNTHESIS_GYM_SCHEMA,
        "snapshot": index.snapshot,
        "seed": seed,
        "total_tasks": len(tasks),
        "commitment_hash": commitment_hash,
        "root_clustering": {
            "total_common_roots": root_info["total_common_roots"],
            "root_to_repos": root_info["root_to_repos"],
            "cross_root_shared_blobs_excluded": len(root_info["cross_root_shared_shas"]),
        },
        "root_splits": root_splits,
        "active_roots_by_split": active_roots_by_split,
        "counts_by_split": by_split,
        "counts_by_family": by_family,
        "counts_by_root": by_root,
        "synthesis_counts_by_k": {str(k): v for k, v in synth_by_k.items()},
        "synthesis_counts_by_split": synth_by_split,
        "premise_audit_rejections": dict(sorted(rejected.items())),
        "tasks": tasks,
    }
    leak = verify_four_way_zero_leakage(index, bundle)
    bundle["leakage_audit"] = leak
    if not leak["passed"]:
        raise RuntimeError(f"PTL-04B synthesis gym failed 4-way zero-leakage check: {leak}")
    return bundle
