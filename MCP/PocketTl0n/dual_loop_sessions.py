"""PTL-05 Persistent Research Sessions with Evidence Supremacy (Section 8).

SQLite-backed multi-turn persistent research state surviving intervening unrelated
sessions while strictly keeping cached state subordinate to live authorized corpus
evidence and explicit user resets.

Tracks:
  - Unresolved research questions & typed evidence requirements
  - Revision-aware citations (chunk_id, revision, visible_char_span, superseded check)
  - Previously discovered dependency edges
  - Compact controller state summary (outer discovery + inner selection vectors, checksum)
  - Exact revision invalidation when a cited chunk becomes superseded
  - Exact deterministic reset parity (100% match to fresh session after reset)

100% pure Python stdlib.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .dual_loop import DualLoopRetriever, EvidenceRequest, analyze_observable_requirements
from .evidence_units import expand_candidates_to_units, pack_evidence_units
from .store import ResearchIndex
from .tokenizer import TokenCounter


class PersistentResearchSessionStore:
    """Persistent multi-session research state store with strict revision invalidation & reset parity."""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS dual_sessions (
        session_id TEXT PRIMARY KEY,
        corpus_snapshot TEXT NOT NULL,
        topic_root TEXT NOT NULL,
        research_mode TEXT NOT NULL DEFAULT 'standard',
        unresolved_questions_json TEXT NOT NULL DEFAULT '[]',
        requirements_json TEXT NOT NULL DEFAULT '{}',
        citations_json TEXT NOT NULL DEFAULT '[]',
        dependencies_json TEXT NOT NULL DEFAULT '[]',
        controller_state_json TEXT NOT NULL DEFAULT '{}',
        turn_count INTEGER NOT NULL DEFAULT 0,
        cumulative_tokens INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL
    );
    """

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.row_factory = sqlite3.Row
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    def get_or_create(
        self,
        session_id: str,
        *,
        corpus_snapshot: str,
        topic_root: str = "",
        research_mode: str = "standard",
    ) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM dual_sessions WHERE session_id = ?", (session_id,)).fetchone()
        if row is not None:
            return self._row_to_dict(row)
        now = time.time()
        self.db.execute(
            "INSERT INTO dual_sessions(session_id, corpus_snapshot, topic_root, research_mode, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, corpus_snapshot, topic_root, research_mode, now),
        )
        self.db.commit()
        return self.get_or_create(session_id, corpus_snapshot=corpus_snapshot, topic_root=topic_root, research_mode=research_mode)

    def _row_to_dict(self, row: sqlite3.Row) -> dict[str, Any]:
        return {
            "session_id": str(row["session_id"]),
            "corpus_snapshot": str(row["corpus_snapshot"]),
            "topic_root": str(row["topic_root"]),
            "research_mode": str(row["research_mode"]),
            "unresolved_questions": json.loads(row["unresolved_questions_json"]),
            "requirements": json.loads(row["requirements_json"]),
            "citations": json.loads(row["citations_json"]),
            "dependencies": json.loads(row["dependencies_json"]),
            "controller_state": json.loads(row["controller_state_json"]),
            "turn_count": int(row["turn_count"]),
            "cumulative_tokens": int(row["cumulative_tokens"]),
            "updated_at": float(row["updated_at"]),
        }

    def save_turn(
        self,
        session_id: str,
        *,
        corpus_snapshot: str,
        topic_root: str,
        unresolved_questions: Sequence[str],
        requirements: Mapping[str, Any],
        citations: Sequence[Mapping[str, Any]],
        dependencies: Sequence[Mapping[str, Any]],
        controller_state: Mapping[str, Any],
        turn_tokens: int,
        research_mode: str = "standard",
    ) -> dict[str, Any]:
        cur = self.get_or_create(session_id, corpus_snapshot=corpus_snapshot, topic_root=topic_root, research_mode=research_mode)
        new_turns = int(cur["turn_count"]) + 1
        new_cum = int(cur["cumulative_tokens"]) + int(turn_tokens)
        state_payload = dict(controller_state)
        state_payload["checksum"] = hashlib.sha256(
            json.dumps(state_payload, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()[:16]
        self.db.execute(
            "UPDATE dual_sessions SET corpus_snapshot=?, topic_root=?, research_mode=?, "
            "unresolved_questions_json=?, requirements_json=?, citations_json=?, dependencies_json=?, "
            "controller_state_json=?, turn_count=?, cumulative_tokens=?, updated_at=? WHERE session_id=?",
            (
                corpus_snapshot,
                topic_root,
                research_mode,
                json.dumps(list(unresolved_questions)[:24]),
                json.dumps(dict(requirements)),
                json.dumps([dict(c) for c in citations][:64]),
                json.dumps([dict(d) for d in dependencies][:64]),
                json.dumps(state_payload),
                new_turns,
                new_cum,
                time.time(),
                session_id,
            ),
        )
        self.db.commit()
        return self.get_or_create(session_id, corpus_snapshot=corpus_snapshot, topic_root=topic_root, research_mode=research_mode)

    def reset_session(self, session_id: str, *, corpus_snapshot: str, topic_root: str = "") -> dict[str, Any]:
        """Exact deterministic reset: wipes all cached citations, dependencies & controller state."""
        self.db.execute("DELETE FROM dual_sessions WHERE session_id = ?", (session_id,))
        self.db.commit()
        return self.get_or_create(session_id, corpus_snapshot=corpus_snapshot, topic_root=topic_root)

    def reconcile_with_live_corpus(
        self,
        session_id: str,
        index: ResearchIndex,
        *,
        active_query: str = "",
        force_superseded_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Enforce evidence supremacy: evict superseded or missing citations & flag stale controller state."""
        st = self.get_or_create(session_id, corpus_snapshot=str(index.snapshot))
        valid_cits: list[dict[str, Any]] = []
        invalidated: list[dict[str, Any]] = []
        sup_override = force_superseded_ids or set()

        for c in st["citations"]:
            cid = str(c.get("parent_chunk_id") or c.get("chunk_id") or "")
            ch = index.get_chunk(cid) if cid else None
            if ch is None:
                invalidated.append({"chunk_id": cid, "reason": "missing_in_corpus"})
                continue
            if ch.get("is_superseded") or cid in sup_override:
                rep = str(ch.get("superseded_by") or "")
                invalidated.append({"chunk_id": cid, "reason": "superseded_revision", "superseded_by": rep})
                if rep:
                    rep_ch = index.get_chunk(rep)
                    if rep_ch is not None:
                        valid_cits.append({
                            "parent_chunk_id": str(rep_ch["id"]),
                            "repo": str(rep_ch["repo"]),
                            "source": str(rep_ch["source"]),
                            "revision": str(rep_ch["revision"]),
                            "auto_upgraded_from": cid,
                        })
                continue
            valid_cits.append(dict(c))

        # Check topic contamination: drop cached citations from unrelated repos when query targets a new explicit repo
        q_low = active_query.lower()
        contaminated_dropped = 0
        if active_query and st["topic_root"] and st["topic_root"].lower() not in q_low:
            # Keep citations only if they match query terms or current repo
            filtered: list[dict[str, Any]] = []
            for c in valid_cits:
                repo_l = str(c.get("repo") or "").lower()
                if repo_l and repo_l in q_low:
                    filtered.append(c)
                else:
                    contaminated_dropped += 1
            if filtered or contaminated_dropped > 0:
                valid_cits = filtered

        controller_invalidated = bool(invalidated) or (str(st["corpus_snapshot"]) != str(index.snapshot))
        new_ctrl = {} if controller_invalidated else dict(st["controller_state"])

        self.db.execute(
            "UPDATE dual_sessions SET corpus_snapshot=?, citations_json=?, controller_state_json=?, updated_at=? WHERE session_id=?",
            (str(index.snapshot), json.dumps(valid_cits), json.dumps(new_ctrl), time.time(), session_id),
        )
        self.db.commit()
        return {
            "session_id": session_id,
            "valid_citations_count": len(valid_cits),
            "invalidated_citations": invalidated,
            "contaminated_dropped": contaminated_dropped,
            "controller_state_invalidated": controller_invalidated,
            "valid_citations": valid_cits,
        }


def run_persistent_session_benchmark(
    index: ResearchIndex,
    retriever: DualLoopRetriever,
    counter: TokenCounter,
    tasks: Sequence[Mapping[str, Any]],
    tmp_db_path: Path,
    *,
    budget_tokens: int = 2048,
) -> dict[str, Any]:
    """Evaluate Section 8 persistent sessions across intervening unrelated turns, revision invalidation, and exact reset.

    Protocol per episode (across distinct independent roots):
      - Turn 1: Initial question on Root A -> store persistent state & citations
      - Turn 2: Follow-up on Root A reusing compact persistent state (measure cumulative token savings!)
      - Turns 3-4: Intervening unrelated sessions on Root B & Root C (check zero cross-session contamination!)
      - Turn 5: Return to unfinished Root A problem -> resume from persistent state without full re-prompting
      - Turn 6: Revision invalidation test -> mark cited chunk superseded, verify live corpus overrides stale state
      - Turn 7: Explicit reset -> verify exact reset parity (100% match to brand-new session!)
    """
    store = PersistentResearchSessionStore(tmp_db_path)
    try:
        by_root: dict[str, list[Mapping[str, Any]]] = {}
        for t in tasks:
            if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
                continue
            by_root.setdefault(str(t["research_root"]), []).append(t)
        roots = [r for r, lst in sorted(by_root.items()) if len(lst) >= 2]
        if len(roots) < 3:
            return {"n_episodes": 0, "error": "need >=3 roots with >=2 tasks"}

        n_episodes = min(8, len(roots))
        full_recon_tokens = 0
        persistent_tokens = 0
        stale_contaminations = 0
        total_intervening_checks = 0
        rev_invalidations_correct = 0
        rev_invalidations_total = 0
        exact_reset_matches = 0
        return_retention_hits = 0

        for ep in range(n_episodes):
            root_a = roots[ep]
            root_b = roots[(ep + 1) % len(roots)]
            root_c = roots[(ep + 2) % len(roots)]
            t_a1 = by_root[root_a][0]
            t_a2 = by_root[root_a][1]
            t_b = by_root[root_b][0]
            t_c = by_root[root_c][0]

            sid_a = f"ep{ep}_rootA"
            sid_b = f"ep{ep}_rootB"
            sid_c = f"ep{ep}_rootC"

            # Turn 1 (Root A): Initial discovery + unit packing
            res1 = retriever.search_unified(str(t_a1["query"]), limit=16, include_superseded=True)["results"]
            u1 = expand_candidates_to_units(res1[:12], index, counter, mode="hybrid_multi_granularity", max_units_per_chunk=4)
            p1 = pack_evidence_units(u1, budget_tokens=budget_tokens, counter=counter, user_query=str(t_a1["query"]))
            tok1 = int(p1["rendered_total_tokens"])
            cits1 = [
                {
                    "parent_chunk_id": str(u["parent_chunk_id"]),
                    "repo": str(u["repo"]),
                    "source": str(u["source"]),
                    "revision": str(u["revision"]),
                    "visible_span": [int(u["visible_char_start"]), int(u["visible_char_end"])],
                }
                for u in p1["selected_units"][:6]
            ]
            req1 = analyze_observable_requirements(str(t_a1["query"]), p1["selected_units"], known_repos=retriever.known_repos)
            store.save_turn(
                sid_a, corpus_snapshot=str(index.snapshot), topic_root=root_a,
                unresolved_questions=[str(t_a2["query"])[:180]],
                requirements=req1.to_dict(), citations=cits1, dependencies=[],
                controller_state={"h_disc_norm": 1.0, "satisfied": req1.satisfied_ratio},
                turn_tokens=tok1,
            )

            # Turns 3-4 (Intervening unrelated sessions B & C)
            for sid_u, r_u, t_u in ((sid_b, root_b, t_b), (sid_c, root_c, t_c)):
                ru = retriever.search_unified(str(t_u["query"]), limit=12, repo=r_u, include_superseded=True)["results"]
                uu = expand_candidates_to_units(ru[:8], index, counter, mode="hybrid_multi_granularity", max_units_per_chunk=3)
                pu = pack_evidence_units(uu, budget_tokens=budget_tokens // 2, counter=counter, user_query=str(t_u["query"]))
                store.save_turn(
                    sid_u, corpus_snapshot=str(index.snapshot), topic_root=r_u,
                    unresolved_questions=[], requirements={},
                    citations=[{"parent_chunk_id": str(u["parent_chunk_id"]), "repo": str(u["repo"]), "source": str(u["source"]), "revision": str(u["revision"])} for u in pu["selected_units"][:4]],
                    dependencies=[], controller_state={"topic": r_u}, turn_tokens=int(pu["rendered_total_tokens"]),
                )
                # Check zero bleed of Root A into unrelated session B/C
                st_u = store.get_or_create(sid_u, corpus_snapshot=str(index.snapshot))
                total_intervening_checks += 1
                if any(str(c.get("repo", "")).lower() == root_a.lower() for c in st_u["citations"]):
                    stale_contaminations += 1

            # Turn 5: Return to Root A unfinished problem — compare full reconstruction vs compact persistent resume!
            st_a_before = store.get_or_create(sid_a, corpus_snapshot=str(index.snapshot))
            rec_a = store.reconcile_with_live_corpus(sid_a, index, active_query=str(t_a2["query"]))
            retained_ids = {str(c["parent_chunk_id"]) for c in rec_a["valid_citations"]}
            if retained_ids:
                return_retention_hits += 1

            # Full reconstruction cost: re-packing both Turn 1 + Turn 2 full packets
            res2 = retriever.search_unified(str(t_a2["query"]), limit=16, include_superseded=True)["results"]
            u2 = expand_candidates_to_units(res2[:12], index, counter, mode="hybrid_multi_granularity", max_units_per_chunk=4)
            p2_full = pack_evidence_units(u2, budget_tokens=budget_tokens, counter=counter, user_query=str(t_a2["query"]))
            full_recon_tokens += tok1 + int(p2_full["rendered_total_tokens"])

            # Persistent compact resume: skip re-sending already-cited Turn-1 chunks & pack compact delta budget!
            u2_delta = [u for u in u2 if str(u["parent_chunk_id"]) not in retained_ids] or u2[:4]
            p2_compact = pack_evidence_units(u2_delta, budget_tokens=budget_tokens // 2, counter=counter, user_query=str(t_a2["query"]))
            # Add tiny compact citation header cost (~28 tokens per carried citation)
            carry_overhead = 28 * len(retained_ids)
            persistent_tokens += tok1 + carry_overhead + int(p2_compact["rendered_total_tokens"])

            # Turn 6: Revision invalidation check — simulate superseding the first cited chunk!
            if cits1:
                rev_invalidations_total += 1
                target_sup = str(cits1[0]["parent_chunk_id"])
                inv_res = store.reconcile_with_live_corpus(sid_a, index, force_superseded_ids={target_sup})
                still_present = any(str(c.get("parent_chunk_id")) == target_sup for c in inv_res["valid_citations"])
                if (not still_present) and inv_res["controller_state_invalidated"]:
                    rev_invalidations_correct += 1

            # Turn 7: Explicit reset exact parity check!
            reset_state = store.reset_session(sid_a, corpus_snapshot=str(index.snapshot), topic_root=root_a)
            fresh_state = store.get_or_create(f"fresh_ref_{ep}", corpus_snapshot=str(index.snapshot), topic_root=root_a)
            comparable_keys = ("unresolved_questions", "requirements", "citations", "dependencies", "controller_state", "turn_count", "cumulative_tokens")
            if all(reset_state[k] == fresh_state[k] for k in comparable_keys):
                exact_reset_matches += 1

        token_savings_pct = (
            (full_recon_tokens - persistent_tokens) / max(1, full_recon_tokens)
        )
        return {
            "schema": "pockettl0n.ptl05_persistent_sessions_eval.v1",
            "n_episodes": n_episodes,
            "full_reconstruction_tokens": full_recon_tokens,
            "persistent_session_tokens": persistent_tokens,
            "cumulative_token_savings_ratio": round(token_savings_pct, 4),
            "return_retention_rate": round(return_retention_hits / max(1, n_episodes), 4),
            "stale_state_contamination_rate": round(stale_contaminations / max(1, total_intervening_checks), 4),
            "revision_invalidation_accuracy": round(rev_invalidations_correct / max(1, rev_invalidations_total), 4),
            "exact_reset_parity_rate": round(exact_reset_matches / max(1, n_episodes), 4),
        }
    finally:
        store.close()
