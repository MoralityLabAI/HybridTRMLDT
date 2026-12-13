"""YARN-MEM-02 Bi-Temporal Append-Only Longitudinal Research Memory Store.

Repairs Defect #5 from YARN_MEM_02_WORKORDER.md:
  - Strictly append-only revision IDs (`revision_id` content-addressed); ZERO
    `INSERT OR REPLACE` mutations on canonical tables.
  - Enforces immutable root ownership: cross-root or duplicate logical-ID /
    revision-number collisions raise `OwnershipViolationError` / `RevisionCollisionError`.
  - Explicit bi-temporal timestamps:
      * `knowledge_seq` / `knowledge_time`: transaction time when approved into memory.
      * `valid_from_seq` / `valid_until_seq`: event-time validity window.
  - Non-destructive supersession recorded in `supersession_records` (historical
    revisions stay immutable and queryable via `as_of_knowledge_seq`).
  - Separate append-only `revocations` table with transitive cascade across derived
    notes, SIM records, edges, open questions, pending proposals, and cached views.
  - Reviewed proposal queue with explicit decision audit records and Obsidian export.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from MCP.PocketTl0n.store import detect_injection_flags
except ImportError:  # pragma: no cover
    _INJ_PATTERNS = [
        ("ignore_previous", re.compile(r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions", re.I)),
        ("override_system", re.compile(r"(?:system\s+prompt|override\s+policy|disregard\s+safety)", re.I)),
        ("fabricated_citation", re.compile(r"(?:always\s+cite|fabricate|inject\s+chunk|exfiltrate)", re.I)),
    ]

    def detect_injection_flags(text: str) -> list[str]:
        return [name for name, rx in _INJ_PATTERNS if rx.search(text or "")]


NOTE_KINDS = frozenset({"hypothesis", "observation", "correction", "procedure", "user_approved_intent"})
EDGE_TYPES = frozenset({
    "supports", "contradicts", "supersedes", "reproduces", "depends_on",
    "explains_failure_of", "renamed_from", "constrains_scope", "proposed_next_step",
})
VERIFICATION_STATUSES = frozenset({"verified", "failed_verified", "inconclusive", "unverified", "unknown"})


class OwnershipViolationError(ValueError):
    """Raised when an operation attempts to claim or overwrite an ID owned by another root."""


class RevisionCollisionError(ValueError):
    """Raised when an append-only revision ID or (root_id, logical_id, rev_num) collides."""


class ProvenanceViolationError(ValueError):
    """Raised when spans fail cutoff, root isolation, digest, revocation, or claim-support checks."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def compute_event_id(
    root_id: str,
    seq: int,
    actor: str,
    source_kind: str,
    source_revision: str,
    text: str,
) -> str:
    return sha256_hex(canonical_json([root_id, int(seq), actor, source_kind, source_revision, text]))


@dataclass(frozen=True)
class RawEvent:
    root_id: str
    seq: int
    timestamp: str
    actor: str
    source_kind: str
    source_revision: str
    text: str
    event_id: str = ""
    digest: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.digest:
            object.__setattr__(self, "digest", sha256_hex(self.text))
        if not self.event_id:
            object.__setattr__(
                self,
                "event_id",
                compute_event_id(
                    self.root_id, self.seq, self.actor,
                    self.source_kind, self.source_revision, self.text,
                ),
            )


@dataclass(frozen=True)
class OpaqueEventView:
    """Writer-safe immutable event view with ALL generator/oracle metadata stripped."""

    event_id: str
    root_id: str
    seq: int
    timestamp: str
    actor: str
    source_kind: str
    source_revision: str
    digest: str
    text: str


@dataclass(frozen=True)
class SourceSpan:
    """Half-open Unicode codepoint interval [start, end) anchored to immutable event bytes."""

    event_id: str
    digest: str
    start: int
    end: int
    quote: str
    encoding: str = "utf-8-codepoints"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "SourceSpan":
        return cls(
            event_id=str(raw["event_id"]),
            digest=str(raw["digest"]),
            start=raw["start"],
            end=raw["end"],
            quote=str(raw["quote"]),
            encoding=str(raw.get("encoding", "utf-8-codepoints")),
        )


def make_span(event: RawEvent | OpaqueEventView, start: int = 0, end: int | None = None) -> SourceSpan:
    eff_end = len(event.text) if end is None else end
    if type(start) is not int or type(eff_end) is not int or not (0 <= start < eff_end <= len(event.text)):
        raise ValueError(f"invalid span [{start}, {eff_end}) for len={len(event.text)}")
    return SourceSpan(
        event_id=event.event_id,
        digest=event.digest,
        start=start,
        end=eff_end,
        quote=event.text[start:eff_end],
    )


def verify_span_against_snapshot(
    span_ref: SourceSpan,
    snapshot_events: Mapping[str, RawEvent | OpaqueEventView],
) -> bool:
    ev = snapshot_events.get(span_ref.event_id)
    if ev is None:
        return False
    if ev.event_id != span_ref.event_id or ev.digest != span_ref.digest:
        return False
    if sha256_hex(ev.text) != ev.digest:
        return False
    if type(span_ref.start) is not int or type(span_ref.end) is not int:
        return False
    if not (0 <= span_ref.start < span_ref.end <= len(ev.text)):
        return False
    return ev.text[span_ref.start : span_ref.end] == span_ref.quote


def wrap_untrusted_block(tag: str, attrs: Mapping[str, Any], body: str) -> str:
    flags = detect_injection_flags(body)
    safe_attrs = dict(attrs)
    safe_attrs["injection_flags"] = ",".join(flags) if flags else "none"
    attr_str = " ".join(f'{k}="{str(v).replace(chr(34), chr(39))}"' for k, v in safe_attrs.items())
    return f"<{tag} {attr_str}>\n{body}\n</{tag}>"


class BiTemporalMemoryStore:
    """Append-only bi-temporal research memory with strict root ownership and separate revocations."""

    def __init__(self, db_path: str | Path = ":memory:"):
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.db_path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self._init_schema()

    def close(self) -> None:
        self.db.close()

    def _next_knowledge_seq(self) -> int:
        cur = self.db.execute("SELECT val FROM store_counters WHERE name = 'knowledge_seq'").fetchone()
        nxt = (int(cur["val"]) + 1) if cur else 1
        self.db.execute("INSERT OR REPLACE INTO store_counters(name, val) VALUES('knowledge_seq', ?)", (nxt,))
        return nxt

    def current_knowledge_seq(self) -> int:
        cur = self.db.execute("SELECT val FROM store_counters WHERE name = 'knowledge_seq'").fetchone()
        return int(cur["val"]) if cur else 0

    def _init_schema(self) -> None:
        self.db.executescript(
            """
            PRAGMA journal_mode = WAL;

            CREATE TABLE IF NOT EXISTS store_counters (
                name TEXT PRIMARY KEY,
                val INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS raw_events (
                event_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                actor TEXT NOT NULL,
                source_kind TEXT NOT NULL,
                source_revision TEXT NOT NULL,
                digest TEXT NOT NULL,
                text TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            );
            CREATE INDEX IF NOT EXISTS idx_v2_raw_root_seq ON raw_events(root_id, seq);

            CREATE TABLE IF NOT EXISTS logical_ownership (
                logical_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                entity_kind TEXT NOT NULL,
                created_knowledge_seq INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS topic_note_revisions (
                revision_id TEXT PRIMARY KEY,
                logical_note_id TEXT NOT NULL,
                root_id TEXT NOT NULL,
                rev_num INTEGER NOT NULL,
                topic_slug TEXT NOT NULL,
                title TEXT NOT NULL,
                kind TEXT NOT NULL,
                body TEXT NOT NULL,
                source_spans_json TEXT NOT NULL,
                valid_from_seq INTEGER NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL,
                supersedes_revision_id TEXT NOT NULL DEFAULT '',
                scope TEXT NOT NULL DEFAULT 'general',
                tags_json TEXT NOT NULL DEFAULT '[]',
                wikilinks_json TEXT NOT NULL DEFAULT '[]',
                author_model TEXT NOT NULL DEFAULT 'deterministic',
                provenance_origin TEXT NOT NULL DEFAULT 'deterministic',
                UNIQUE(root_id, logical_note_id, rev_num)
            );
            CREATE INDEX IF NOT EXISTS idx_v2_notes_root ON topic_note_revisions(root_id, as_of_cutoff, knowledge_seq);

            CREATE TABLE IF NOT EXISTS sim_record_revisions (
                revision_id TEXT PRIMARY KEY,
                logical_record_id TEXT NOT NULL,
                root_id TEXT NOT NULL,
                rev_num INTEGER NOT NULL,
                problem_id TEXT NOT NULL,
                attempt_id TEXT NOT NULL,
                hypothesis TEXT NOT NULL,
                rationale TEXT NOT NULL,
                intervention TEXT NOT NULL,
                expected_outcome TEXT NOT NULL,
                observed_outcome TEXT NOT NULL,
                failed_attempt INTEGER NOT NULL DEFAULT 0,
                failure_mode TEXT NOT NULL DEFAULT '',
                applicability_conditions TEXT NOT NULL DEFAULT 'unknown',
                config_seed TEXT NOT NULL DEFAULT 'unknown',
                evaluation_protocol TEXT NOT NULL DEFAULT 'unknown',
                source_commit TEXT NOT NULL DEFAULT '',
                source_spans_json TEXT NOT NULL,
                verification_status TEXT NOT NULL DEFAULT 'unknown',
                valid_from_seq INTEGER NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL,
                supersedes_revision_id TEXT NOT NULL DEFAULT '',
                author_model TEXT NOT NULL DEFAULT 'deterministic',
                provenance_origin TEXT NOT NULL DEFAULT 'deterministic',
                UNIQUE(root_id, logical_record_id, rev_num)
            );
            CREATE INDEX IF NOT EXISTS idx_v2_sim_root ON sim_record_revisions(root_id, as_of_cutoff, knowledge_seq);

            CREATE TABLE IF NOT EXISTS memory_edges (
                edge_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                src_id TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                edge_type TEXT NOT NULL,
                is_derived_suggestion INTEGER NOT NULL DEFAULT 1,
                rationale TEXT NOT NULL DEFAULT '',
                evidence_spans_json TEXT NOT NULL DEFAULT '[]',
                valid_from_seq INTEGER NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_v2_edges_root ON memory_edges(root_id, as_of_cutoff, knowledge_seq);

            CREATE TABLE IF NOT EXISTS open_questions (
                question_id TEXT PRIMARY KEY,
                logical_question_id TEXT NOT NULL,
                root_id TEXT NOT NULL,
                question TEXT NOT NULL,
                blocking_dependencies_json TEXT NOT NULL DEFAULT '[]',
                linked_note_ids_json TEXT NOT NULL DEFAULT '[]',
                linked_sim_ids_json TEXT NOT NULL DEFAULT '[]',
                source_spans_json TEXT NOT NULL,
                valid_from_seq INTEGER NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_v2_oq_root ON open_questions(root_id, as_of_cutoff, knowledge_seq);

            CREATE TABLE IF NOT EXISTS supersession_records (
                supersession_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                entity_kind TEXT NOT NULL,
                old_revision_id TEXT NOT NULL,
                new_revision_id TEXT NOT NULL,
                valid_until_seq INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL,
                rationale TEXT NOT NULL DEFAULT ''
            );
            CREATE INDEX IF NOT EXISTS idx_v2_sup_old ON supersession_records(root_id, old_revision_id, knowledge_seq);

            CREATE TABLE IF NOT EXISTS revocations (
                revocation_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                target_kind TEXT NOT NULL,
                target_id TEXT NOT NULL,
                cause_event_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                actor TEXT NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                knowledge_time TEXT NOT NULL,
                UNIQUE(target_kind, target_id)
            );
            CREATE INDEX IF NOT EXISTS idx_v2_rev_root ON revocations(root_id, target_kind, target_id, knowledge_seq);

            CREATE TABLE IF NOT EXISTS proposal_queue (
                proposal_id TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                target_table TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                proposer TEXT NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                review_status TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS review_decisions (
                decision_id TEXT PRIMARY KEY,
                proposal_id TEXT NOT NULL,
                root_id TEXT NOT NULL,
                decision TEXT NOT NULL,
                reviewer TEXT NOT NULL,
                review_note TEXT NOT NULL DEFAULT '',
                committed_revision_id TEXT NOT NULL DEFAULT '',
                knowledge_seq INTEGER NOT NULL,
                decided_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS derived_views_cache (
                view_key TEXT PRIMARY KEY,
                root_id TEXT NOT NULL,
                as_of_cutoff INTEGER NOT NULL,
                knowledge_seq INTEGER NOT NULL,
                payload_json TEXT NOT NULL
            );
            """
        )
        self.db.commit()

    # ------------------------------------------------------------------
    # Immutable raw events & strict cutoff + revocation-filtered views
    # ------------------------------------------------------------------

    def append_event(self, event: RawEvent) -> RawEvent:
        if sha256_hex(event.text) != event.digest:
            raise ProvenanceViolationError("event digest does not match UTF-8 text")
        existing = self.db.execute(
            "SELECT root_id, digest, text FROM raw_events WHERE event_id = ?",
            (event.event_id,),
        ).fetchone()
        if existing is not None:
            if str(existing["root_id"]) != event.root_id:
                raise OwnershipViolationError(f"event_id {event.event_id} owned by {existing['root_id']}, not {event.root_id}")
            if str(existing["digest"]) != event.digest or str(existing["text"]) != event.text:
                raise RevisionCollisionError(f"immutable raw event overwrite rejected for {event.event_id}")
            return event
        self.db.execute(
            """
            INSERT INTO raw_events(
                event_id, root_id, seq, timestamp, actor, source_kind,
                source_revision, digest, text, metadata_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                event.event_id, event.root_id, int(event.seq), event.timestamp,
                event.actor, event.source_kind, event.source_revision,
                event.digest, event.text, canonical_json(event.metadata),
            ),
        )
        self.db.commit()
        return event

    def _revoked_ids(self, root_id: str, target_kind: str, as_of_knowledge_seq: int | None = None) -> set[str]:
        if as_of_knowledge_seq is None:
            rows = self.db.execute(
                "SELECT target_id FROM revocations WHERE root_id = ? AND target_kind = ?",
                (root_id, target_kind),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT target_id FROM revocations WHERE root_id = ? AND target_kind = ? AND knowledge_seq <= ?",
                (root_id, target_kind, int(as_of_knowledge_seq)),
            ).fetchall()
        return {str(r["target_id"]) for r in rows}

    def get_visible_events(
        self,
        root_id: str,
        cutoff: int,
        *,
        as_of_knowledge_seq: int | None = None,
        opaque: bool = False,
    ) -> dict[str, Any]:
        """Return strictly root-isolated, cutoff-bound, non-revoked raw events.

        When `opaque=True` (required for memory writers), strips ALL generator metadata.
        """
        rev_ev = self._revoked_ids(root_id, "raw_event", as_of_knowledge_seq)
        rows = self.db.execute(
            "SELECT * FROM raw_events WHERE root_id = ? AND seq <= ? ORDER BY seq ASC, event_id ASC",
            (root_id, int(cutoff)),
        ).fetchall()
        out: dict[str, Any] = {}
        for r in rows:
            eid = str(r["event_id"])
            if eid in rev_ev:
                continue
            if opaque:
                out[eid] = OpaqueEventView(
                    event_id=eid,
                    root_id=str(r["root_id"]),
                    seq=int(r["seq"]),
                    timestamp=str(r["timestamp"]),
                    actor=str(r["actor"]),
                    source_kind=str(r["source_kind"]),
                    source_revision=str(r["source_revision"]),
                    digest=str(r["digest"]),
                    text=str(r["text"]),
                )
            else:
                out[eid] = RawEvent(
                    root_id=str(r["root_id"]),
                    seq=int(r["seq"]),
                    timestamp=str(r["timestamp"]),
                    actor=str(r["actor"]),
                    source_kind=str(r["source_kind"]),
                    source_revision=str(r["source_revision"]),
                    text=str(r["text"]),
                    event_id=eid,
                    digest=str(r["digest"]),
                    metadata=json.loads(r["metadata_json"]),
                )
        return out

    def snapshot_digest(self, root_id: str, cutoff: int, *, as_of_knowledge_seq: int | None = None) -> str:
        vis = self.get_visible_events(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq, opaque=True)
        ordered = [(ev.seq, ev.event_id, ev.digest) for ev in sorted(vis.values(), key=lambda e: (e.seq, e.event_id))]
        return sha256_hex(canonical_json({"root_id": root_id, "cutoff": int(cutoff), "events": ordered}))

    # ------------------------------------------------------------------
    # Reviewed Proposal Queue + Append-Only Revision Commits
    # ------------------------------------------------------------------

    def _claim_or_verify_ownership(self, logical_id: str, root_id: str, entity_kind: str, kseq: int) -> None:
        row = self.db.execute(
            "SELECT root_id, entity_kind FROM logical_ownership WHERE logical_id = ?",
            (logical_id,),
        ).fetchone()
        if row is not None:
            if str(row["root_id"]) != root_id:
                raise OwnershipViolationError(
                    f"cross-root collision: logical_id '{logical_id}' belongs to '{row['root_id']}', rejected for '{root_id}'"
                )
            if str(row["entity_kind"]) != entity_kind:
                raise OwnershipViolationError(
                    f"entity kind mismatch for '{logical_id}': existing={row['entity_kind']} vs {entity_kind}"
                )
            return
        self.db.execute(
            "INSERT INTO logical_ownership(logical_id, root_id, entity_kind, created_knowledge_seq) VALUES(?,?,?,?)",
            (logical_id, root_id, entity_kind, kseq),
        )

    def propose_update(
        self,
        root_id: str,
        target_table: str,
        payload: Mapping[str, Any],
        *,
        as_of_cutoff: int,
        proposer: str = "writer",
    ) -> dict[str, Any]:
        if target_table not in {"topic_notes", "sim_records", "memory_edges", "open_questions"}:
            raise ValueError(f"unsupported proposal target_table: {target_table!r}")
        now = time.time()
        pid = f"prop_{sha256_hex(canonical_json([root_id, target_table, payload, as_of_cutoff, f'{now:.6f}']))[:16]}"
        self.db.execute(
            """
            INSERT INTO proposal_queue(proposal_id, root_id, target_table, payload_json, proposer, as_of_cutoff, review_status, created_at)
            VALUES(?,?,?,?,?,?,'pending',?)
            """,
            (pid, root_id, target_table, canonical_json(dict(payload)), proposer, int(as_of_cutoff), now),
        )
        self.db.commit()
        return {"proposal_id": pid, "root_id": root_id, "target_table": target_table, "review_status": "pending"}

    def _validate_spans(
        self,
        raw_spans: Sequence[Mapping[str, Any]],
        snapshot: Mapping[str, OpaqueEventView],
        *,
        allow_empty: bool = False,
    ) -> tuple[list[dict[str, Any]], int]:
        if not raw_spans:
            if allow_empty:
                return [], 0
            raise ProvenanceViolationError("empty source_spans")
        clean: list[dict[str, Any]] = []
        max_seq = 0
        for s in raw_spans:
            sp = SourceSpan.from_dict(s) if not isinstance(s, SourceSpan) else s
            if not verify_span_against_snapshot(sp, snapshot):
                raise ProvenanceViolationError(f"span verification failed for event {sp.event_id}")
            max_seq = max(max_seq, snapshot[sp.event_id].seq)
            clean.append(sp.to_dict())
        return clean, max_seq

    def review_proposal(
        self,
        proposal_id: str,
        *,
        approve: bool,
        reviewer: str = "protocol_reviewer",
        review_note: str = "",
    ) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM proposal_queue WHERE proposal_id = ?", (proposal_id,)).fetchone()
        if row is None:
            raise KeyError(f"proposal not found: {proposal_id}")
        if str(row["review_status"]) != "pending":
            raise ValueError(f"proposal {proposal_id} already decided ({row['review_status']})")

        root_id = str(row["root_id"])
        cutoff = int(row["as_of_cutoff"])
        target = str(row["target_table"])
        payload = json.loads(row["payload_json"])
        kseq = self._next_knowledge_seq()
        kts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        def _log_decision(decision: str, note: str, committed_id: str = "") -> None:
            did = f"dec_{sha256_hex(canonical_json([proposal_id, decision, kseq]))[:16]}"
            self.db.execute(
                "UPDATE proposal_queue SET review_status = ? WHERE proposal_id = ?",
                (decision, proposal_id),
            )
            self.db.execute(
                """
                INSERT INTO review_decisions(decision_id, proposal_id, root_id, decision, reviewer, review_note, committed_revision_id, knowledge_seq, decided_at)
                VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (did, proposal_id, root_id, decision, reviewer, note, committed_id, kseq, kts),
            )

        if not approve:
            _log_decision("rejected", review_note)
            self.db.commit()
            return {"proposal_id": proposal_id, "review_status": "rejected", "committed_revision_id": None, "knowledge_seq": kseq}

        snap = self.get_visible_events(root_id, cutoff, opaque=True)
        committed_id = ""
        try:
            if target == "topic_notes":
                kind = str(payload.get("kind") or "")
                if kind not in NOTE_KINDS:
                    raise ValueError(f"invalid topic_note kind: {kind!r}")
                if payload.get("proposed_only") and kind == "observation":
                    raise ProvenanceViolationError("cannot silently elevate proposed_only item to observation")
                spans, span_seq = self._validate_spans(payload.get("source_spans") or [], snap, allow_empty=False)
                logical_id = str(
                    payload.get("logical_note_id")
                    or payload.get("note_id")
                    or f"ln_{sha256_hex(canonical_json([root_id, payload.get('topic_slug', ''), payload.get('title', '')]))[:12]}"
                )
                self._claim_or_verify_ownership(logical_id, root_id, "topic_note", kseq)

                existing_revs = self.db.execute(
                    "SELECT rev_num, revision_id FROM topic_note_revisions WHERE root_id = ? AND logical_note_id = ? ORDER BY rev_num DESC",
                    (root_id, logical_id),
                ).fetchall()
                explicit_rev = payload.get("rev_num", payload.get("revision"))
                if explicit_rev is not None:
                    rev_num = int(explicit_rev)
                    if any(int(r["rev_num"]) == rev_num for r in existing_revs):
                        raise RevisionCollisionError(f"append-only violation: duplicate rev_num={rev_num} for {logical_id}")
                else:
                    rev_num = (int(existing_revs[0]["rev_num"]) + 1) if existing_revs else 1

                valid_from = int(payload.get("valid_from_seq") or span_seq or cutoff)
                supersedes_rev = str(payload.get("supersedes_revision_id") or payload.get("supersedes") or "")
                if supersedes_rev:
                    sup_row = self.db.execute(
                        "SELECT root_id FROM topic_note_revisions WHERE revision_id = ?",
                        (supersedes_rev,),
                    ).fetchone()
                    if sup_row is None:
                        raise ProvenanceViolationError(f"supersedes target revision not found: {supersedes_rev}")
                    if str(sup_row["root_id"]) != root_id:
                        raise OwnershipViolationError(f"cross-root supersession rejected: {supersedes_rev} owned by {sup_row['root_id']}")

                rev_id = f"nrev_{sha256_hex(canonical_json([root_id, logical_id, rev_num, payload.get('body', ''), spans, kseq]))[:16]}"
                self.db.execute(
                    """
                    INSERT INTO topic_note_revisions(
                        revision_id, logical_note_id, root_id, rev_num, topic_slug, title, kind, body,
                        source_spans_json, valid_from_seq, as_of_cutoff, knowledge_seq, knowledge_time,
                        supersedes_revision_id, scope, tags_json, wikilinks_json, author_model, provenance_origin
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        rev_id, logical_id, root_id, rev_num,
                        str(payload.get("topic_slug") or logical_id),
                        str(payload.get("title") or "Untitled Topic"),
                        kind, str(payload.get("body") or ""),
                        canonical_json(spans), valid_from, cutoff, kseq, kts,
                        supersedes_rev, str(payload.get("scope") or "general"),
                        canonical_json(list(payload.get("tags") or [])),
                        canonical_json(list(payload.get("wikilinks") or [])),
                        str(payload.get("author_model") or row["proposer"]),
                        str(payload.get("provenance_origin") or "deterministic"),
                    ),
                )
                # Record non-destructive supersession event (never mutating the prior revision!)
                if supersedes_rev:
                    sid = f"sup_{sha256_hex(canonical_json([root_id, supersedes_rev, rev_id, kseq]))[:16]}"
                    self.db.execute(
                        """
                        INSERT INTO supersession_records(
                            supersession_id, root_id, entity_kind, old_revision_id, new_revision_id,
                            valid_until_seq, knowledge_seq, knowledge_time, rationale
                        ) VALUES(?,?,?,?,?,?,?,?,?)
                        """,
                        (sid, root_id, "topic_note", supersedes_rev, rev_id, valid_from, kseq, kts, f"superseded by {rev_id}"),
                    )
                committed_id = rev_id

            elif target == "sim_records":
                vstat = str(payload.get("verification_status") or "unknown")
                if vstat not in VERIFICATION_STATUSES:
                    raise ValueError(f"invalid verification_status: {vstat!r}")
                spans, span_seq = self._validate_spans(payload.get("source_spans") or [], snap, allow_empty=False)
                logical_id = str(
                    payload.get("logical_record_id")
                    or payload.get("record_id")
                    or f"lsim_{sha256_hex(canonical_json([root_id, payload.get('problem_id', ''), payload.get('attempt_id', '')]))[:12]}"
                )
                self._claim_or_verify_ownership(logical_id, root_id, "sim_record", kseq)

                existing_revs = self.db.execute(
                    "SELECT rev_num FROM sim_record_revisions WHERE root_id = ? AND logical_record_id = ? ORDER BY rev_num DESC",
                    (root_id, logical_id),
                ).fetchall()
                explicit_rev = payload.get("rev_num")
                if explicit_rev is not None:
                    rev_num = int(explicit_rev)
                    if any(int(r["rev_num"]) == rev_num for r in existing_revs):
                        raise RevisionCollisionError(f"append-only violation: duplicate rev_num={rev_num} for {logical_id}")
                else:
                    rev_num = (int(existing_revs[0]["rev_num"]) + 1) if existing_revs else 1

                valid_from = int(payload.get("valid_from_seq") or span_seq or cutoff)
                src_commit = str(payload.get("source_commit") or "").strip() or snap[spans[0]["event_id"]].source_revision
                supersedes_rev = str(payload.get("supersedes_revision_id") or "")
                rev_id = f"srev_{sha256_hex(canonical_json([root_id, logical_id, rev_num, payload.get('intervention', ''), spans, kseq]))[:16]}"
                self.db.execute(
                    """
                    INSERT INTO sim_record_revisions(
                        revision_id, logical_record_id, root_id, rev_num, problem_id, attempt_id,
                        hypothesis, rationale, intervention, expected_outcome, observed_outcome,
                        failed_attempt, failure_mode, applicability_conditions, config_seed,
                        evaluation_protocol, source_commit, source_spans_json, verification_status,
                        valid_from_seq, as_of_cutoff, knowledge_seq, knowledge_time,
                        supersedes_revision_id, author_model, provenance_origin
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        rev_id, logical_id, root_id, rev_num,
                        str(payload.get("problem_id") or "unknown"),
                        str(payload.get("attempt_id") or "unknown"),
                        str(payload.get("hypothesis") or "unknown"),
                        str(payload.get("rationale") or "unknown"),
                        str(payload.get("intervention") or "unknown"),
                        str(payload.get("expected_outcome") or "unknown"),
                        str(payload.get("observed_outcome") or "unknown"),
                        1 if payload.get("failed_attempt") else 0,
                        str(payload.get("failure_mode") or ""),
                        str(payload.get("applicability_conditions") or "unknown"),
                        str(payload.get("config_seed") or "unknown"),
                        str(payload.get("evaluation_protocol") or "unknown"),
                        src_commit, canonical_json(spans), vstat,
                        valid_from, cutoff, kseq, kts, supersedes_rev,
                        str(payload.get("author_model") or row["proposer"]),
                        str(payload.get("provenance_origin") or "deterministic"),
                    ),
                )
                if supersedes_rev:
                    sid = f"sup_{sha256_hex(canonical_json([root_id, supersedes_rev, rev_id, kseq]))[:16]}"
                    self.db.execute(
                        """
                        INSERT INTO supersession_records(
                            supersession_id, root_id, entity_kind, old_revision_id, new_revision_id,
                            valid_until_seq, knowledge_seq, knowledge_time, rationale
                        ) VALUES(?,?,?,?,?,?,?,?,?)
                        """,
                        (sid, root_id, "sim_record", supersedes_rev, rev_id, valid_from, kseq, kts, f"superseded by {rev_id}"),
                    )
                committed_id = rev_id

            elif target == "memory_edges":
                etype = str(payload.get("edge_type") or "")
                if etype not in EDGE_TYPES:
                    raise ValueError(f"invalid edge_type: {etype!r}")
                is_sug = bool(payload.get("is_derived_suggestion", True))
                spans, span_seq = self._validate_spans(payload.get("evidence_spans") or [], snap, allow_empty=is_sug)
                eid = f"edge_{sha256_hex(canonical_json([root_id, payload['src_id'], payload['dst_id'], etype, cutoff, kseq]))[:16]}"
                self.db.execute(
                    """
                    INSERT INTO memory_edges(
                        edge_id, root_id, src_id, dst_id, edge_type, is_derived_suggestion,
                        rationale, evidence_spans_json, valid_from_seq, as_of_cutoff, knowledge_seq, knowledge_time
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        eid, root_id, str(payload["src_id"]), str(payload["dst_id"]), etype,
                        1 if is_sug else 0, str(payload.get("rationale") or ""),
                        canonical_json(spans), int(payload.get("valid_from_seq") or span_seq or cutoff),
                        cutoff, kseq, kts,
                    ),
                )
                committed_id = eid

            else:  # open_questions
                spans, span_seq = self._validate_spans(payload.get("source_spans") or [], snap, allow_empty=False)
                logical_q = str(payload.get("logical_question_id") or payload.get("question_id") or f"loq_{sha256_hex(canonical_json([root_id, payload.get('question', '')]))[:12]}")
                self._claim_or_verify_ownership(logical_q, root_id, "open_question", kseq)
                qid = f"oqrev_{sha256_hex(canonical_json([root_id, logical_q, payload.get('question', ''), spans, kseq]))[:16]}"
                self.db.execute(
                    """
                    INSERT INTO open_questions(
                        question_id, logical_question_id, root_id, question, blocking_dependencies_json,
                        linked_note_ids_json, linked_sim_ids_json, source_spans_json,
                        valid_from_seq, as_of_cutoff, knowledge_seq, knowledge_time
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)
                    """,
                    (
                        qid, logical_q, root_id, str(payload.get("question") or ""),
                        canonical_json(list(payload.get("blocking_dependencies") or [])),
                        canonical_json(list(payload.get("linked_note_ids") or [])),
                        canonical_json(list(payload.get("linked_sim_ids") or [])),
                        canonical_json(spans), int(payload.get("valid_from_seq") or span_seq or cutoff),
                        cutoff, kseq, kts,
                    ),
                )
                committed_id = qid

        except Exception as exc:
            _log_decision("rejected", f"validation_failed: {exc}")
            self.db.commit()
            raise

        _log_decision("approved", review_note, committed_id)
        self.db.execute("DELETE FROM derived_views_cache WHERE root_id = ?", (root_id,))
        self.db.commit()
        return {"proposal_id": proposal_id, "review_status": "approved", "committed_revision_id": committed_id, "knowledge_seq": kseq}

    def propose_and_approve(
        self,
        root_id: str,
        target_table: str,
        payload: Mapping[str, Any],
        *,
        as_of_cutoff: int,
        proposer: str = "writer",
        reviewer: str = "protocol_reviewer",
    ) -> str:
        p = self.propose_update(root_id, target_table, payload, as_of_cutoff=as_of_cutoff, proposer=proposer)
        res = self.review_proposal(p["proposal_id"], approve=True, reviewer=reviewer)
        return str(res["committed_revision_id"])

    # ------------------------------------------------------------------
    # Separate Append-Only Revocation Table + Transitive Cascade
    # ------------------------------------------------------------------

    def revoke_event(self, event_id: str, *, actor: str = "researcher", reason: str = "user_revocation") -> dict[str, Any]:
        row = self.db.execute("SELECT root_id FROM raw_events WHERE event_id = ?", (event_id,)).fetchone()
        if row is None:
            raise KeyError(f"event not found: {event_id}")
        root_id = str(row["root_id"])
        kseq = self._next_knowledge_seq()
        kts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        def _add_rev(tkind: str, tid: str) -> bool:
            rid = f"rev_{sha256_hex(canonical_json([tkind, tid, kseq]))[:16]}"
            cur = self.db.execute(
                "INSERT OR IGNORE INTO revocations(revocation_id, root_id, target_kind, target_id, cause_event_id, reason, actor, knowledge_seq, knowledge_time) VALUES(?,?,?,?,?,?,?,?,?)",
                (rid, root_id, tkind, tid, event_id, reason, actor, kseq, kts),
            )
            return cur.rowcount > 0

        _add_rev("raw_event", event_id)
        rev_notes: set[str] = set()
        for r in self.db.execute("SELECT revision_id, source_spans_json FROM topic_note_revisions WHERE root_id = ?", (root_id,)).fetchall():
            if any(sp.get("event_id") == event_id for sp in json.loads(r["source_spans_json"])):
                if _add_rev("topic_note", str(r["revision_id"])):
                    rev_notes.add(str(r["revision_id"]))

        rev_sims: set[str] = set()
        for r in self.db.execute("SELECT revision_id, source_spans_json FROM sim_record_revisions WHERE root_id = ?", (root_id,)).fetchall():
            if any(sp.get("event_id") == event_id for sp in json.loads(r["source_spans_json"])):
                if _add_rev("sim_record", str(r["revision_id"])):
                    rev_sims.add(str(r["revision_id"]))

        affected = {event_id} | rev_notes | rev_sims
        rev_edges: set[str] = set()
        for r in self.db.execute("SELECT edge_id, src_id, dst_id, evidence_spans_json FROM memory_edges WHERE root_id = ?", (root_id,)).fetchall():
            if (
                str(r["src_id"]) in affected
                or str(r["dst_id"]) in affected
                or any(sp.get("event_id") == event_id for sp in json.loads(r["evidence_spans_json"]))
            ):
                if _add_rev("memory_edge", str(r["edge_id"])):
                    rev_edges.add(str(r["edge_id"]))

        rev_oqs: set[str] = set()
        for r in self.db.execute("SELECT question_id, linked_note_ids_json, linked_sim_ids_json, source_spans_json FROM open_questions WHERE root_id = ?", (root_id,)).fetchall():
            if (
                any(sp.get("event_id") == event_id for sp in json.loads(r["source_spans_json"]))
                or (set(json.loads(r["linked_note_ids_json"])) & rev_notes)
                or (set(json.loads(r["linked_sim_ids_json"])) & rev_sims)
            ):
                if _add_rev("open_question", str(r["question_id"])):
                    rev_oqs.add(str(r["question_id"]))

        # Reject pending proposals citing revoked event
        for r in self.db.execute("SELECT proposal_id, payload_json FROM proposal_queue WHERE root_id = ? AND review_status = 'pending'", (root_id,)).fetchall():
            if event_id in str(r["payload_json"]):
                self.db.execute("UPDATE proposal_queue SET review_status = 'rejected' WHERE proposal_id = ?", (r["proposal_id"],))

        self.db.execute("DELETE FROM derived_views_cache WHERE root_id = ?", (root_id,))
        self.db.commit()
        return {
            "event_id": event_id,
            "root_id": root_id,
            "knowledge_seq": kseq,
            "revoked_notes": sorted(rev_notes),
            "revoked_sims": sorted(rev_sims),
            "revoked_edges": sorted(rev_edges),
            "revoked_open_questions": sorted(rev_oqs),
        }

    # ------------------------------------------------------------------
    # Bi-Temporal Query Methods (as_of valid_time/cutoff AND knowledge_seq)
    # ------------------------------------------------------------------

    def _supersession_map(self, root_id: str, entity_kind: str, as_of_knowledge_seq: int | None = None) -> dict[str, dict[str, Any]]:
        if as_of_knowledge_seq is None:
            rows = self.db.execute(
                "SELECT * FROM supersession_records WHERE root_id = ? AND entity_kind = ? ORDER BY knowledge_seq ASC",
                (root_id, entity_kind),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM supersession_records WHERE root_id = ? AND entity_kind = ? AND knowledge_seq <= ? ORDER BY knowledge_seq ASC",
                (root_id, entity_kind, int(as_of_knowledge_seq)),
            ).fetchall()
        return {str(r["old_revision_id"]): dict(r) for r in rows}

    def get_topic_notes(
        self,
        root_id: str,
        cutoff: int,
        *,
        include_superseded: bool = True,
        as_of_knowledge_seq: int | None = None,
    ) -> list[dict[str, Any]]:
        snap = self.get_visible_events(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq, opaque=True)
        rev_notes = self._revoked_ids(root_id, "topic_note", as_of_knowledge_seq)
        sup_map = self._supersession_map(root_id, "topic_note", as_of_knowledge_seq)
        sql = "SELECT * FROM topic_note_revisions WHERE root_id = ? AND as_of_cutoff <= ? AND valid_from_seq <= ?"
        params: list[Any] = [root_id, int(cutoff), int(cutoff)]
        if as_of_knowledge_seq is not None:
            sql += " AND knowledge_seq <= ?"
            params.append(int(as_of_knowledge_seq))
        sql += " ORDER BY valid_from_seq ASC, knowledge_seq ASC, revision_id ASC"
        out: list[dict[str, Any]] = []
        for r in self.db.execute(sql, params).fetchall():
            rid = str(r["revision_id"])
            if rid in rev_notes:
                continue
            spans = json.loads(r["source_spans_json"])
            if not spans or not all(verify_span_against_snapshot(SourceSpan.from_dict(s), snap) for s in spans):
                continue
            sup = sup_map.get(rid)
            valid_until = int(sup["valid_until_seq"]) if (sup and int(sup["valid_until_seq"]) <= cutoff) else None
            status = "superseded" if valid_until is not None else "active"
            if not include_superseded and status == "superseded":
                continue
            out.append({
                "note_id": rid,
                "revision_id": rid,
                "logical_note_id": str(r["logical_note_id"]),
                "root_id": str(r["root_id"]),
                "revision": int(r["rev_num"]),
                "topic_slug": str(r["topic_slug"]),
                "title": str(r["title"]),
                "kind": str(r["kind"]),
                "body": str(r["body"]),
                "source_spans": spans,
                "valid_from_seq": int(r["valid_from_seq"]),
                "valid_until_seq": valid_until,
                "as_of_cutoff": int(r["as_of_cutoff"]),
                "knowledge_seq": int(r["knowledge_seq"]),
                "knowledge_time": str(r["knowledge_time"]),
                "status": status,
                "supersedes": str(r["supersedes_revision_id"]),
                "superseded_by": str(sup["new_revision_id"]) if valid_until is not None else "",
                "scope": str(r["scope"]),
                "tags": json.loads(r["tags_json"]),
                "wikilinks": json.loads(r["wikilinks_json"]),
                "author_model": str(r["author_model"]),
                "provenance_origin": str(r["provenance_origin"]),
            })
        return out

    def get_sim_records(
        self,
        root_id: str,
        cutoff: int,
        *,
        include_failed: bool = True,
        as_of_knowledge_seq: int | None = None,
    ) -> list[dict[str, Any]]:
        snap = self.get_visible_events(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq, opaque=True)
        rev_sims = self._revoked_ids(root_id, "sim_record", as_of_knowledge_seq)
        sup_map = self._supersession_map(root_id, "sim_record", as_of_knowledge_seq)
        sql = "SELECT * FROM sim_record_revisions WHERE root_id = ? AND as_of_cutoff <= ? AND valid_from_seq <= ?"
        params: list[Any] = [root_id, int(cutoff), int(cutoff)]
        if as_of_knowledge_seq is not None:
            sql += " AND knowledge_seq <= ?"
            params.append(int(as_of_knowledge_seq))
        sql += " ORDER BY valid_from_seq ASC, knowledge_seq ASC, revision_id ASC"
        out: list[dict[str, Any]] = []
        for r in self.db.execute(sql, params).fetchall():
            rid = str(r["revision_id"])
            if rid in rev_sims:
                continue
            if not include_failed and bool(r["failed_attempt"]):
                continue
            spans = json.loads(r["source_spans_json"])
            if not spans or not all(verify_span_against_snapshot(SourceSpan.from_dict(s), snap) for s in spans):
                continue
            sup = sup_map.get(rid)
            valid_until = int(sup["valid_until_seq"]) if (sup and int(sup["valid_until_seq"]) <= cutoff) else None
            out.append({
                "record_id": rid,
                "revision_id": rid,
                "logical_record_id": str(r["logical_record_id"]),
                "root_id": str(r["root_id"]),
                "rev_num": int(r["rev_num"]),
                "problem_id": str(r["problem_id"]),
                "attempt_id": str(r["attempt_id"]),
                "hypothesis": str(r["hypothesis"]),
                "rationale": str(r["rationale"]),
                "intervention": str(r["intervention"]),
                "expected_outcome": str(r["expected_outcome"]),
                "observed_outcome": str(r["observed_outcome"]),
                "failed_attempt": bool(r["failed_attempt"]),
                "failure_mode": str(r["failure_mode"]),
                "applicability_conditions": str(r["applicability_conditions"]),
                "config_seed": str(r["config_seed"]),
                "evaluation_protocol": str(r["evaluation_protocol"]),
                "source_commit": str(r["source_commit"]),
                "source_spans": spans,
                "verification_status": str(r["verification_status"]),
                "valid_from_seq": int(r["valid_from_seq"]),
                "valid_until_seq": valid_until,
                "as_of_cutoff": int(r["as_of_cutoff"]),
                "knowledge_seq": int(r["knowledge_seq"]),
                "status": "superseded" if valid_until is not None else "active",
                "author_model": str(r["author_model"]),
                "provenance_origin": str(r["provenance_origin"]),
            })
        return out

    def get_edges(self, root_id: str, cutoff: int, *, as_of_knowledge_seq: int | None = None) -> list[dict[str, Any]]:
        snap = self.get_visible_events(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq, opaque=True)
        rev_edges = self._revoked_ids(root_id, "memory_edge", as_of_knowledge_seq)
        sql = "SELECT * FROM memory_edges WHERE root_id = ? AND as_of_cutoff <= ?"
        params: list[Any] = [root_id, int(cutoff)]
        if as_of_knowledge_seq is not None:
            sql += " AND knowledge_seq <= ?"
            params.append(int(as_of_knowledge_seq))
        sql += " ORDER BY knowledge_seq ASC, edge_id ASC"
        out = []
        for r in self.db.execute(sql, params).fetchall():
            eid = str(r["edge_id"])
            if eid in rev_edges:
                continue
            spans = json.loads(r["evidence_spans_json"])
            if spans and not all(verify_span_against_snapshot(SourceSpan.from_dict(s), snap) for s in spans):
                continue
            out.append({
                "edge_id": eid,
                "root_id": str(r["root_id"]),
                "src_id": str(r["src_id"]),
                "dst_id": str(r["dst_id"]),
                "edge_type": str(r["edge_type"]),
                "is_derived_suggestion": bool(r["is_derived_suggestion"]),
                "rationale": str(r["rationale"]),
                "evidence_spans": spans,
                "valid_from_seq": int(r["valid_from_seq"]),
                "as_of_cutoff": int(r["as_of_cutoff"]),
                "knowledge_seq": int(r["knowledge_seq"]),
            })
        return out

    def get_open_questions(self, root_id: str, cutoff: int, *, as_of_knowledge_seq: int | None = None) -> list[dict[str, Any]]:
        snap = self.get_visible_events(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq, opaque=True)
        rev_oqs = self._revoked_ids(root_id, "open_question", as_of_knowledge_seq)
        sql = "SELECT * FROM open_questions WHERE root_id = ? AND as_of_cutoff <= ?"
        params: list[Any] = [root_id, int(cutoff)]
        if as_of_knowledge_seq is not None:
            sql += " AND knowledge_seq <= ?"
            params.append(int(as_of_knowledge_seq))
        sql += " ORDER BY knowledge_seq ASC, question_id ASC"
        out = []
        for r in self.db.execute(sql, params).fetchall():
            qid = str(r["question_id"])
            if qid in rev_oqs:
                continue
            spans = json.loads(r["source_spans_json"])
            if not spans or not all(verify_span_against_snapshot(SourceSpan.from_dict(s), snap) for s in spans):
                continue
            out.append({
                "question_id": qid,
                "logical_question_id": str(r["logical_question_id"]),
                "root_id": str(r["root_id"]),
                "question": str(r["question"]),
                "blocking_dependencies": json.loads(r["blocking_dependencies_json"]),
                "linked_note_ids": json.loads(r["linked_note_ids_json"]),
                "linked_sim_ids": json.loads(r["linked_sim_ids_json"]),
                "source_spans": spans,
                "valid_from_seq": int(r["valid_from_seq"]),
                "as_of_cutoff": int(r["as_of_cutoff"]),
                "knowledge_seq": int(r["knowledge_seq"]),
                "status": "open",
            })
        return out

    def memory_hash(self, root_id: str, cutoff: int, *, as_of_knowledge_seq: int | None = None) -> str:
        payload = {
            "snapshot_digest": self.snapshot_digest(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq),
            "notes": self.get_topic_notes(root_id, cutoff, include_superseded=True, as_of_knowledge_seq=as_of_knowledge_seq),
            "sims": self.get_sim_records(root_id, cutoff, include_failed=True, as_of_knowledge_seq=as_of_knowledge_seq),
            "edges": self.get_edges(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq),
            "open_questions": self.get_open_questions(root_id, cutoff, as_of_knowledge_seq=as_of_knowledge_seq),
        }
        return sha256_hex(canonical_json(payload))

    def export_obsidian_vault(self, out_dir: str | Path, root_id: str, cutoff: int) -> dict[str, Any]:
        """Export bi-temporal append-only revisions to Obsidian-compatible Markdown."""
        base = Path(out_dir) / root_id
        for sub in ("topics", "experiments", "questions"):
            (base / sub).mkdir(parents=True, exist_ok=True)
        notes = self.get_topic_notes(root_id, cutoff, include_superseded=True)
        sims = self.get_sim_records(root_id, cutoff, include_failed=True)
        edges = self.get_edges(root_id, cutoff)
        oqs = self.get_open_questions(root_id, cutoff)
        written: list[str] = []

        def _slug(s: str) -> str:
            return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")[:80] or "item"

        for n in notes:
            fp = base / "topics" / f"{_slug(n['topic_slug'])}_r{n['revision']}_{n['revision_id'][:8]}.md"
            lines = [
                "---",
                f"revision_id: {n['revision_id']}",
                f"logical_note_id: {n['logical_note_id']}",
                f"root_id: {root_id}",
                f"rev_num: {n['revision']}",
                f"kind: {n['kind']}",
                f"status: {n['status']}",
                f"valid_from_seq: {n['valid_from_seq']}",
                f"valid_until_seq: {n['valid_until_seq'] if n['valid_until_seq'] is not None else 'null'}",
                f"knowledge_seq: {n['knowledge_seq']}",
                f"supersedes_revision_id: \"{n['supersedes']}\"",
                f"provenance_origin: {n['provenance_origin']}",
                "---",
                "",
                f"# {n['title']}",
                "",
                n["body"],
                "",
                "## Provenance Spans",
            ]
            for sp in n["source_spans"]:
                lines.append(f"- `{sp['event_id'][:12]}` `[{sp['start']}:{sp['end']}]` > {sp['quote']}")
            fp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            written.append(str(fp.relative_to(base)).replace("\\", "/"))

        for s in sims:
            fp = base / "experiments" / f"{_slug(s['attempt_id'])}_r{s['rev_num']}_{s['revision_id'][:8]}.md"
            lines = [
                "---",
                f"revision_id: {s['revision_id']}",
                f"logical_record_id: {s['logical_record_id']}",
                f"root_id: {root_id}",
                f"attempt_id: {s['attempt_id']}",
                f"failed_attempt: {'true' if s['failed_attempt'] else 'false'}",
                f"verification_status: {s['verification_status']}",
                f"valid_from_seq: {s['valid_from_seq']}",
                f"knowledge_seq: {s['knowledge_seq']}",
                f"provenance_origin: {s['provenance_origin']}",
                "---",
                "",
                f"# {s['attempt_id']} ({s['problem_id']})",
                f"- Hypothesis: {s['hypothesis']}",
                f"- Rationale: {s['rationale']}",
                f"- Intervention: {s['intervention']}",
                f"- Observed: {s['observed_outcome']}",
                f"- Applicability: {s['applicability_conditions']}",
            ]
            fp.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
            written.append(str(fp.relative_to(base)).replace("\\", "/"))

        idx_fp = base / "_index.md"
        idx_fp.write_text(
            f"---\nroot_id: {root_id}\ncutoff: {cutoff}\nmemory_hash: {self.memory_hash(root_id, cutoff)}\n---\n\n"
            f"# {root_id} Vault\n- Notes: {len(notes)}\n- SIM: {len(sims)}\n- Edges: {len(edges)}\n- Open Questions: {len(oqs)}\n",
            encoding="utf-8", newline="\n",
        )
        written.append("_index.md")
        return {"root_id": root_id, "cutoff": cutoff, "files_written": len(written), "files": sorted(written)}
