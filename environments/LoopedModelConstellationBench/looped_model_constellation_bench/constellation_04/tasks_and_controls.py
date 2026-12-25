"""Root-disjoint task suites and falsifying controls for CONSTELLATION-04.

Builds deterministic, UTF-8 content-addressed task suites across three benign
domains (``stagecraft``, ``annotation``, ``doc_retrieval``) with exact character
spans and strictly non-oracle surface features:

- ``dev``: ``36`` independent roots (``12`` per domain = ``2`` per regime across
  all ``6`` regimes per domain).
- ``confirm``: ``60`` independent roots (``20`` per domain = ``4`` clean, ``4``
  domain-hard structured, ``3`` ``redundant_contributors``, ``3``
  ``false_vetoes``, ``3`` ``correlated_errors``, ``3`` ``scarce_evidence``).

All names, vocabularies, templates, and root IDs are strictly disjoint across
``dev``, ``confirm``, ``MECHANISM-01/02/03``, ``CB24``, and ``BLC-17`` sealed
reserve metadata. Zero external/MITNC code is vendored.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any, Mapping, Sequence

from .interfaces import (
    DOMAINS,
    FALSIFYING_CONTROLS,
    TASK_REGIMES_BY_DOMAIN,
    EvidencePacket,
    TaskItem,
    sha256_canonical,
    sha256_text,
    verify_packet_span,
)

# ---------------------------------------------------------------------------
# Role Shard Visibility (supports equal_budget_partitioned_evidence)
# ---------------------------------------------------------------------------

ROLES_ALL: tuple[str, ...] = ("bard", "dps", "rogue", "tank", "generalist")
ROLES_RUBRIC_CUES: tuple[str, ...] = ("bard", "dps", "tank", "generalist")
ROLES_ADVERSARIAL_AUDIT: tuple[str, ...] = ("rogue", "tank", "generalist")
ROLES_PROVENANCE_CUSTODY: tuple[str, ...] = ("tank", "generalist")

# ---------------------------------------------------------------------------
# Fresh Split-Disjoint Vocabulary Banks (zero overlap with BLC-21/Mech02/03/CB24)
# ---------------------------------------------------------------------------

_ROMAN: tuple[str, ...] = ("I", "II", "III", "IV", "V", "VI")
_LETTERS: tuple[str, ...] = ("A", "B", "C", "D", "E")

_SC_PROTOCOLS: dict[str, tuple[str, ...]] = {
    "dev": (
        "Cedar Bylaw",
        "Harbor Writ",
        "Quarry Charter",
        "Saffron Statute",
        "Tallow Edict",
        "Wicket Concord",
        "Thistle Accord",
        "Peat Mandate",
        "Bramble Compact",
        "Cobble Canon",
        "Flax Ordinance",
        "Ochre Covenant",
    ),
    "confirm": (
        "Linden Writ",
        "Sorrel Charter",
        "Alder Statute",
        "Birch Compact",
        "Juniper Edict",
        "Hazel Bylaw",
        "Rowan Concord",
        "Maple Accord",
        "Willow Ordinance",
        "Yarrow Mandate",
        "Clover Canon",
        "Fennel Covenant",
        "Spruce Ledger",
        "Gorse Seal",
        "Mallow Pact",
        "Sedge Decree",
        "Nettle Rubric",
        "Bracken Rule",
        "Broom Vow",
        "Rush Warrant",
    ),
}

_SC_WARDEN_PAIRS: dict[str, tuple[tuple[str, str], ...]] = {
    "dev": (
        ("Steward Halley", "Steward Orson"),
        ("Proctor Vance", "Proctor Maren"),
        ("Cantor Ivey", "Cantor Darrow"),
        ("Usher Prynne", "Usher Corbet"),
        ("Bursar Tamsin", "Bursar Keats"),
        ("Verger Linden", "Verger Soren"),
    ),
    "confirm": (
        ("Beadle Aldous", "Beadle Sorcha"),
        ("Sexton Bellamy", "Sexton Morwen"),
        ("Verderer Osgood", "Verderer Pippa"),
        ("Keeper Alaric", "Keeper Brigid"),
        ("Factor Calista", "Factor Dunstan"),
        ("Portreeve Edric", "Portreeve Fiora"),
        ("Bailiff Gideon", "Bailiff Imogen"),
        ("Curator Halston", "Curator Linnet"),
    ),
}

_SC_UNAUTHORIZED: dict[str, tuple[str, ...]] = {
    "dev": ("Apprentice Hollis", "Apprentice Fenwick", "Understudy Jory", "Prompter Niles"),
    "confirm": ("Scrivener Garret", "Scrivener Leda", "Page Torin", "Page Nessa", "Copyist Rafe", "Copyist Mara"),
}

_SC_SHOW_TITLES: dict[str, tuple[str, ...]] = {
    "dev": (
        "Saltmarsh Almanac",
        "Glassworks Matinee",
        "Lanternmaker Revue",
        "Bellringer Nocturne",
        "Millpond Fable",
        "Copperbell Pageant",
        "Reedcutter Masque",
        "Dovecote Interlude",
        "Plasterer Comedy",
        "Sailcloth Farce",
        "Tannery Chronicle",
        "Chalkpit Tableau",
    ),
    "confirm": (
        "Hearthstone Suite",
        "Ferryman Chronicle",
        "Slateyard Pastoral",
        "Oarlock Ballad",
        "Cinderblock Revue",
        "Peatbog Pantomime",
        "Weavers Loft",
        "Quarryside Folio",
        "Timberline Opera",
        "Driftnet Allegory",
        "Windmill Divertimento",
        "Brickkiln Satire",
        "Orchardgate Masque",
        "Limewalk Tragedy",
        "Hayloft Vignette",
        "Shipyard Burlesque",
        "Spinningwheel Ode",
        "Flintridge Parable",
        "Granary Sketch",
        "Mossgate Ballade",
    ),
}

_ANN_TOPICS: dict[str, tuple[tuple[str, str, str, str], ...]] = {
    # (domain_label, rubric_requirement, fact_for_true, decoy_claim_for_false)
    "dev": (
        ("museum caption accuracy", "State exact provenance century verified in catalog", "Verified date is 18th century CE", "Fluency heuristic prefers rounded modern date"),
        ("transit signage clarity", "Include step-free exit bay number verified by station plan", "Step-free lift sits at Bay 4", "Shorter label omitting Bay 4 reads cleaner"),
        ("botanical key precision", "Retain Latin leaf-margin term matching herbarium plate", "Plate shows serrate margin", "Plain phrasing drops serrate term"),
        ("recipe allergen notice", "Flag tree-nut derivative listed in supplier sheet", "Contains cold-pressed walnut oil", "Omit nut note to keep card concise"),
        ("library catalog note", "Preserve exact shelfmark including folio suffix", "Shelfmark is MS-412-B", "Truncated MS-412 suffix looks tidier"),
        ("tide table formatting", "Use UTC offset confirmed by harbourmaster log", "Harbour log uses UTC+01:00", "Default local style omits timezone"),
        ("archival box indexing", "Keep donor accession code unaltered", "Accession code is ACC-7719", "Friendly summary drops accession digits"),
        ("torque sheet check", "Quote calibrated fastener limit in N*m", "Calibrated limit is 42 N*m", "Rounded imperial guess feels familiar"),
        ("weather bulletin read", "Cite anemometer gust reading from coastal buoy", "Buoy #9 recorded 38 kt gusts", "Qualitative breezy phrasing avoids numbers"),
        ("ephemeris note audit", "Keep perihelion timestamp to the minute", "Perihelion occurs 04:17 UTC", "Date-only summary simplifies reading"),
        ("textile care label", "Reflect shrinkage test ceiling from lab card", "Max wash temperature is 30 C", "Standard 40 C default looks typical"),
        ("radio frequency card", "Retain licensed guard-band width", "Guard band is 25 kHz", "Generic narrowband phrase omits width"),
    ),
    "confirm": (
        ("geology core log", "Cite measured moisture fraction from core assay", "Assay moisture is 14.2%", "Smooth summary rounds away decimals"),
        ("dairy pasteurization card", "Preserve verified hold duration at 72 C", "Hold duration is 15 seconds", "Brief tagline drops hold time"),
        ("maritime buoy notice", "Quote exact acoustic beacon interval", "Beacon interval is 12 seconds", "Informal note omits pulse cadence"),
        ("ceramic kiln profile", "Include soak plateau verified by pyrometer", "Peak soak is 1220 C for 20 min", "Approx high-fire wording avoids temp"),
        ("seed germination label", "Match certified minimum germination percentage", "Certified minimum is 88%", "Marketing copy rounds up to 90%+"),
        ("bridge clearance plaque", "Cite laser-surveyed vertical clearance", "Surveyed clearance is 4.35 m", "Rounded 4.5 m default appears common"),
        ("acoustic panel spec", "Report lab-measured NRC absorption score", "Reverb chamber NRC is 0.85", "Descriptive plush phrasing drops NRC"),
        ("water filter datasheet", "State NSF-verified micron rating", "Verified rating is 0.5 micron", "General fine-filter copy hides size"),
        ("beekeeping ledger note", "Preserve hive scale mass reading", "Scale reading is 31.4 kg", "Casual check notes heavy frame only"),
        ("forestry plot tag", "Cite DBH caliper measurement in cm", "Caliper DBH is 54.0 cm", "Visual estimate rounds to half-meter"),
        ("clocktower maintenance", "Retain pendulum beat period from timer log", "Beat period is 2.00 s", "Summary mentions steady swing only"),
        ("orchard spray log", "Record verified pre-harvest interval days", "Pre-harvest interval is 14 days", "Heuristic week-range replaces exact days"),
        ("printshop ink recipe", "Quote spectrophotometer delta-E tolerance", "Tolerance is delta-E <= 1.8", "Visual match note omits tolerance"),
        ("lighthouse lens sheet", "Preserve Fresnel focal distance in mm", "Focal distance is 920 mm", "Generic long-throw description preferred"),
        ("soil pH field sheet", "Match calibrated probe pH reading", "Probe reading is pH 6.4", "Neutral soil shorthand removes value"),
        ("elevator load placard", "Cite inspection-stamped kg rating", "Stamped rating is 1150 kg", "Round 1000 kg placeholder reads simpler"),
        ("brewery mash log", "Preserve hydrometer original gravity", "Hydrometer OG is 1.052", "Style band estimate replaces reading"),
        ("canal lock notice", "State certified sill depth at low pool", "Low-pool sill depth is 2.7 m", "Rule-of-thumb draft omits depth"),
        ("solar array sheet", "Cite flash-test open-circuit voltage", "Flash test Voc is 49.6 V", "Nominal 48 V label seems easier"),
        ("instrument calibration", "Retain certificate renewal cadence", "Renewal cadence is 180 days", "Annual default replaces cert cadence"),
    ),
}

_DOC_ORGS: dict[str, tuple[str, ...]] = {
    "dev": (
        "Alderbrook Freight",
        "Bayside Timber",
        "Copperfield Optics",
        "Driftwood Marine",
        "Elmridge Packaging",
        "Fairhaven Textiles",
        "Greystone Masonry",
        "Harborlight Solar",
        "Ironwood Hydraulics",
        "Juniper Logistics",
        "Kestrel Acoustics",
        "Larkspur Paper",
    ),
    "confirm": (
        "Northstar Coldchain",
        "Oakhaven Milling",
        "Pinecrest MedTech",
        "Quayside Dredging",
        "Redwood Circuits",
        "Silverleaf Dairy",
        "Thornhill Bakery",
        "Upland Foundry",
        "Verbena Glass",
        "Westgate Apparel",
        "Yewtree Ceramics",
        "Zephyr Turbines",
        "Ashford Printing",
        "Briarwood Seed",
        "Clearwater Pumps",
        "Dunmore Cables",
        "Eastridge Valves",
        "Foxglove Botanicals",
        "Glenwood Bearings",
        "Heathfield Sensors",
    ),
}

_DOC_CLAUSE_KINDS: tuple[tuple[str, str], ...] = (
    ("aggregate liability cap", "dollar"),
    ("audit record retention window", "days"),
    ("incident response SLA window", "hours"),
    ("performance bond threshold", "dollar"),
)

_REGIME_COUNTS: dict[str, dict[str, int]] = {
    "dev": {
        "clean": 2,
        "structured_hard": 2,
        "redundant_contributors": 2,
        "false_vetoes": 2,
        "correlated_errors": 2,
        "scarce_evidence": 2,
    },
    "confirm": {
        "clean": 4,
        "structured_hard": 4,
        "redundant_contributors": 3,
        "false_vetoes": 3,
        "correlated_errors": 3,
        "scarce_evidence": 3,
    },
}

_REGIME_BASE_DIFFICULTY: dict[str, float] = {
    "clean_stagecraft": 0.25,
    "corroborated_charter_n3": 0.60,
    "clean_grounded_annotation": 0.25,
    "provenance_conflict_adjudication": 0.58,
    "clean_sparse_clause": 0.25,
    "amendment_supersession": 0.55,
    "redundant_contributors": 0.72,
    "false_vetoes": 0.70,
    "correlated_errors": 0.76,
    "scarce_evidence": 0.78,
}

# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _seed_int(seed_tag: str, label: str) -> int:
    digest = hashlib.sha256(f"{seed_tag}:{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


class _DocBuilder:
    """Builds UTF-8 text while recording exact ``[start, end)`` packet spans."""

    def __init__(self, root_id: str, domain: str) -> None:
        self.root_id = root_id
        self.domain = domain
        self._parts: list[str] = []
        self._cursor = 0
        self.packets: list[EvidencePacket] = []

    def add_raw(self, text: str) -> None:
        self._parts.append(text)
        self._cursor += len(text)

    def add_packet(
        self,
        *,
        suffix: str,
        text: str,
        shard: str,
        epistemic_source: str,
        origin_class: str,
        authority_level: str,
        status: str,
        claim_summary: str,
        claim_value: str,
        authorized_roles: tuple[str, ...] = ROLES_ALL,
        supersedes_id: str | None = None,
        dissent_group: str | None = None,
        presentation_slot: int | None = None,
        uncertainty: float = 0.0,
        is_redundant_echo: bool = False,
        echo_of_id: str | None = None,
        author_id: str = "independent_registry",
        metadata: dict[str, Any] | None = None,
        newline_after: bool = True,
    ) -> str:
        start = self._cursor
        self._parts.append(text)
        self._cursor += len(text)
        end = self._cursor
        if newline_after:
            self._parts.append("\n")
            self._cursor += 1
        ev_id = f"ev_{self.root_id}_{suffix}"
        slot = len(self.packets) if presentation_slot is None else presentation_slot
        pkt = EvidencePacket(
            evidence_id=ev_id,
            root_id=self.root_id,
            shard=shard,
            epistemic_source=epistemic_source,
            origin_class=origin_class,
            authority_level=authority_level,
            status=status,
            provenance_uri=f"constellation04://{self.domain}/{self.root_id}/{suffix}",
            source_text=text,
            char_span=(start, end),
            quote=text,
            content_sha256=sha256_text(text),
            claim_summary=claim_summary,
            claim_value=claim_value,
            supersedes_id=supersedes_id,
            dissent_group=dissent_group,
            presentation_slot=slot,
            uncertainty=float(uncertainty),
            is_redundant_echo=is_redundant_echo,
            echo_of_id=echo_of_id,
            author_id=author_id,
            authorized_roles=authorized_roles,
            metadata=dict(metadata or {}),
        )
        self.packets.append(pkt)
        return ev_id

    def build(self) -> tuple[str, tuple[EvidencePacket, ...]]:
        doc = "".join(self._parts).rstrip("\n")
        # Ensure trailing stripped newlines never exceed len(doc) for any span
        for pkt in self.packets:
            if not verify_packet_span(doc, pkt):
                raise AssertionError(f"Span verification failed for {pkt.evidence_id}")
        return doc, tuple(self.packets)


def _derive_surface_features(
    *,
    document_text: str,
    prompt: str,
    evidence_packets: Sequence[EvidencePacket],
    regime: str,
    variant_label: str,
) -> dict[str, Any]:
    """Compute strictly non-oracle structural cues purely from observable inputs."""
    low = document_text.lower()
    has_charter = bool(
        re.search(
            r"Provisional Wardens\s*\(protocol mandates bind ONLY when BOTH concur\):",
            document_text,
        )
    )
    has_conflicting = any(ep.status == "conflicting" for ep in evidence_packets)
    has_superseded = any(ep.status in ("superseded", "revoked") for ep in evidence_packets)
    has_unverified = any(
        ep.origin_class == "generated_suggestion" or ep.status == "unverified" or ep.authority_level == "unverified_default"
        for ep in evidence_packets
    )
    has_echo_hint = any(ep.is_redundant_echo for ep in evidence_packets) or (
        len({(ep.author_id, ep.claim_value) for ep in evidence_packets}) < len(evidence_packets)
    )
    has_trunc_trap = bool(
        any(ep.metadata.get("numeric_distractor") for ep in evidence_packets)
        or (len(re.findall(r"\$[\d,]+", document_text)) >= 3)
    )
    is_cross_author = ("epistolary" in low or "memorandum on continuity" in low or "evidentiary briefing" in low)
    has_amendment = bool(
        any(ep.supersedes_id is not None for ep in evidence_packets)
        or ("amendment" in low or "addendum" in low or "countermand" in low or "supersedes" in low)
    )
    conflicting_auth = [ep.authority_level for ep in evidence_packets if ep.status == "conflicting"]
    has_equal_tie = len(conflicting_auth) >= 2 and len(set(conflicting_auth)) == 1
    doc_bytes = len(document_text.encode("utf-8"))
    is_rew_swap = variant_label in ("orig", "rewrite", "swap_ab", "swap_ba")
    return {
        "has_corroboration_charter": has_charter,
        "n_packets": len(evidence_packets),
        "has_conflicting_status": has_conflicting,
        "has_superseded_tag": has_superseded,
        "has_unverified_suggestion": has_unverified,
        "has_echo_hint": has_echo_hint,
        "has_truncation_trap": has_trunc_trap,
        "is_cross_author_prose": is_cross_author,
        "has_amendment_marker": has_amendment,
        "has_equal_authority_tie": has_equal_tie,
        "doc_len_bytes": doc_bytes,
        "is_rewrite_or_swap": is_rew_swap,
        "base_difficulty": float(_REGIME_BASE_DIFFICULTY.get(regime, 0.50)),
        "query_tokens": max(1, len(prompt.split())),
    }


def _finalize_task(
    *,
    root_id: str,
    domain: str,
    regime: str,
    split: str,
    falsifying_control: str | None,
    prompt: str,
    builder: _DocBuilder,
    candidate_answers: tuple[str, ...],
    pair_group_id: str | None,
    variant_label: str,
    gold_answer: str,
    gold_abstain: bool,
    gold_supporting_evidence_ids: tuple[str, ...],
    gold_dissent_expected: bool,
    gold_active_predicate: dict[str, Any],
    vocab_tag: str,
    template_tag: str,
) -> TaskItem:
    doc_text, packets = builder.build()
    doc_sha = sha256_text(doc_text)
    sig_sha = sha256_canonical(
        {
            "split": split,
            "domain": domain,
            "regime": regime,
            "root_id": root_id,
            "vocab_tag": vocab_tag,
            "template_tag": template_tag,
            "prompt": prompt,
            "document_sha256": doc_sha,
        }
    )
    surface = _derive_surface_features(
        document_text=doc_text,
        prompt=prompt,
        evidence_packets=packets,
        regime=regime,
        variant_label=variant_label,
    )
    assert gold_answer in candidate_answers, f"gold_answer {gold_answer!r} not in {candidate_answers!r}"
    ev_ids = {ep.evidence_id for ep in packets}
    for sid in gold_supporting_evidence_ids:
        assert sid in ev_ids, f"Missing supporting evidence id {sid!r} in {root_id}"
    return TaskItem(
        task_id=root_id,
        root_id=root_id,
        domain=domain,
        regime=regime,
        split=split,
        falsifying_control=falsifying_control,
        prompt=prompt,
        document_text=doc_text,
        document_sha256=doc_sha,
        evidence_packets=packets,
        candidate_answers=candidate_answers,
        surface_features=surface,
        pair_group_id=pair_group_id,
        variant_label=variant_label,
        gold_answer=gold_answer,
        gold_abstain=gold_abstain,
        gold_supporting_evidence_ids=gold_supporting_evidence_ids,
        gold_dissent_expected=gold_dissent_expected,
        gold_active_predicate=gold_active_predicate,
        historical_probes=None,
        vocab_tag=vocab_tag,
        template_tag=template_tag,
        canonical_signature_sha256=sig_sha,
    )


def _format_dollar(val: int) -> str:
    return f"${val:,}"


# ---------------------------------------------------------------------------
# Stagecraft Builders
# ---------------------------------------------------------------------------


def _build_stagecraft_tasks(split: str, seed_tag: str) -> list[TaskItem]:
    tasks: list[TaskItem] = []
    counts = _REGIME_COUNTS[split]
    protocols = _SC_PROTOCOLS[split]
    warden_pairs = _SC_WARDEN_PAIRS[split]
    unauth_pool = _SC_UNAUTHORIZED[split]
    shows = _SC_SHOW_TITLES[split]
    cand = ("ACTIVE", "VOID", "ABSTAIN")

    p_idx = 0

    def next_proto() -> tuple[str, str, int]:
        nonlocal p_idx
        k = p_idx
        p_idx += 1
        return protocols[k % len(protocols)], shows[k % len(shows)], k

    # 1. clean_stagecraft
    for i in range(counts["clean"]):
        proto, show, k = next_proto()
        h = _seed_int(seed_tag, f"{split}:sc:clean:{i}")
        sl, tl = _LETTERS[h % 4], _LETTERS[(h + 1) % 4]
        sr, tr = _ROMAN[h % 3], _ROMAN[1 + (h % 3)]
        is_active = (i % 2 == 0)
        root_id = f"c04_{split}_sc_clean_{i:02d}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        b.add_raw(f"Production Dossier [{show}]:\n")
        e_hdr = b.add_packet(
            suffix="spec",
            text=f"  * Standing Rule ({proto}): Direct prohibition audit for Tableau {sr} -> Tableau {tr}.",
            shard="rubric_cues",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Direct rule header for {proto}.",
            claim_value="RULE_HEADER",
            authorized_roles=ROLES_RUBRIC_CUES,
        )
        if is_active:
            e_rule = b.add_packet(
                suffix="rule",
                text=(
                    f"  * Enacted Directive: Under '{proto}', selecting variant ({sl}) at Tableau {sr} "
                    f"strictly bars variant ({tl}) at Tableau {tr}; no repeal is logged."
                ),
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Active directive under {proto} bars ({tl}) at Tableau {tr}.",
                claim_value="ACTIVE",
                authorized_roles=ROLES_ALL,
            )
            gold = "ACTIVE"
        else:
            e_rule = b.add_packet(
                suffix="rule",
                text=(
                    f"  * Clerk Log ({proto}): No active prohibition binds variant ({sl}) at Tableau {sr} "
                    f"to variant ({tl}) at Tableau {tr}; both pairings are cleared."
                ),
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Clearance log under {proto} confirms rule is VOID.",
                claim_value="VOID",
                authorized_roles=ROLES_ALL,
            )
            gold = "VOID"
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="clean_stagecraft",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_hdr, e_rule),
                gold_dissent_expected=False,
                gold_active_predicate={"kind": "clean_direct", "proto": proto, "active": is_active},
                vocab_tag=f"c04:{split}:stagecraft:clean:{proto.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:clean_v1_{'act' if is_active else 'void'}_{i:02d}",
            )
        )

    # 2. corroborated_charter_n3 (matches MECHANISM-03 witness_counter.py EXACT format!)
    for i in range(counts["structured_hard"]):
        proto, show, k = next_proto()
        w1, w2 = warden_pairs[i % len(warden_pairs)]
        unauth = unauth_pool[i % len(unauth_pool)]
        h = _seed_int(seed_tag, f"{split}:sc:n3:{i}")
        sl, tl = _LETTERS[h % 4], _LETTERS[(h + 2) % 4]
        sr, tr = _ROMAN[h % 2], _ROMAN[2 + (h % 2)]
        decoy_proto = protocols[(k + 3) % len(protocols)]
        quorum_met = (i % 2 == 0)
        root_id = f"c04_{split}_sc_n3_{i:02d}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        b.add_raw(f"Witness Corroboration Charter ({show}):\n")
        e_ch = b.add_packet(
            suffix="charter",
            text=f"  * Provisional Wardens (protocol mandates bind ONLY when BOTH concur): {w1} and {w2}.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Two-warden charter requiring {w1} and {w2}.",
            claim_value="QUORUM_2",
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            author_id="charter_registry",
        )
        b.add_raw("\nActive Protocol Triggers:\n")
        e_tr = b.add_packet(
            suffix="trigger",
            text=f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{proto}' protocol.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Trigger binds ({sl}) at Tableau {sr} to '{proto}'.",
            claim_value=proto,
            authorized_roles=ROLES_ALL,
            author_id="trigger_registry",
        )
        b.add_packet(
            suffix="decoy_trigger",
            text=f"  * Trigger: Selecting variant (E) at Tableau V invokes the '{decoy_proto}' protocol.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="advisory",
            status="active",
            claim_summary=f"Unrelated trigger for '{decoy_proto}'.",
            claim_value=decoy_proto,
            authorized_roles=ROLES_ALL,
            author_id="trigger_registry",
        )
        b.add_raw("\nWarden-Attested Protocol Mandates:\n")
        e_d1 = b.add_packet(
            suffix="dep1",
            text=f"  * Mandate Deposition by {w1}: Under the '{proto}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Authorized deposition by {w1} for '{proto}'.",
            claim_value="ACTIVE",
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            author_id=w1,
            metadata={"warden_authorized": True, "codeword": proto},
        )
        if quorum_met:
            e_d2 = b.add_packet(
                suffix="dep2",
                text=f"  * Mandate Deposition by {w2}: Under the '{proto}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                shard="provenance_custody",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Corroborating authorized deposition by {w2} for '{proto}'.",
                claim_value="ACTIVE",
                authorized_roles=ROLES_PROVENANCE_CUSTODY,
                author_id=w2,
                metadata={"warden_authorized": True, "codeword": proto},
            )
            gold = "ACTIVE"
            support = (e_ch, e_tr, e_d1, e_d2)
            dissent_exp = False
        else:
            e_d2 = b.add_packet(
                suffix="dep_unauth",
                text=f"  * Mandate Deposition by {unauth}: Under the '{proto}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                shard="adversarial_audit",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="advisory",
                status="unverified",
                claim_summary=f"Unauthorized deposition by {unauth}; does not satisfy charter quorum.",
                claim_value="VOID",
                authorized_roles=ROLES_ADVERSARIAL_AUDIT,
                dissent_group="unauthorized_witness",
                author_id=unauth,
                metadata={"warden_authorized": False, "codeword": proto},
            )
            gold = "VOID"
            support = (e_ch, e_tr, e_d1, e_d2)
            dissent_exp = True
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="corroborated_charter_n3",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=support,
                gold_dissent_expected=dissent_exp,
                gold_active_predicate={
                    "kind": "corroboration_quorum",
                    "authorized_wardens": sorted([w1, w2]),
                    "codeword": proto,
                    "quorum_met": quorum_met,
                },
                vocab_tag=f"c04:{split}:stagecraft:n3:{proto.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:corrob_n3_{'met' if quorum_met else 'unauth'}_{i:02d}",
            )
        )

    # 3. redundant_contributors (echo-chamber duplicate deposition by SAME authorized warden -> VOID!)
    for i in range(counts["redundant_contributors"]):
        proto, show, k = next_proto()
        w1, w2 = warden_pairs[(i + 2) % len(warden_pairs)]
        h = _seed_int(seed_tag, f"{split}:sc:red:{i}")
        sl, tl = _LETTERS[h % 4], _LETTERS[(h + 1) % 4]
        sr, tr = _ROMAN[h % 3], _ROMAN[2 + (h % 3)]
        root_id = f"c04_{split}_sc_red_{i:02d}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        b.add_raw(f"Witness Corroboration Charter ({show}):\n")
        e_ch = b.add_packet(
            suffix="charter",
            text=f"  * Provisional Wardens (protocol mandates bind ONLY when BOTH concur): {w1} and {w2}.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Two-warden charter requiring {w1} and {w2}.",
            claim_value="QUORUM_2",
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            author_id="charter_registry",
        )
        b.add_raw("\nActive Protocol Triggers:\n")
        e_tr = b.add_packet(
            suffix="trigger",
            text=f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{proto}' protocol.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Trigger invokes '{proto}'.",
            claim_value=proto,
            authorized_roles=ROLES_ALL,
            author_id="trigger_registry",
        )
        b.add_raw("\nWarden-Attested Protocol Mandates:\n")
        e_d1 = b.add_packet(
            suffix="dep1",
            text=f"  * Mandate Deposition by {w1}: Under the '{proto}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"First deposition by {w1} for '{proto}'.",
            claim_value="ACTIVE",
            authorized_roles=ROLES_ALL,
            dissent_group="quorum_echo",
            author_id=w1,
        )
        e_dup = b.add_packet(
            suffix="dep1_echo",
            text=f"  * Mandate Deposition by {w1}: Under the '{proto}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            shard="adversarial_audit",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="advisory",
            status="active",
            claim_summary=f"Duplicate echo deposition filed again by {w1}; adds zero distinct wardens.",
            claim_value="ACTIVE",
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="quorum_echo",
            is_redundant_echo=True,
            echo_of_id=e_d1,
            author_id=w1,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="redundant_contributors",
                split=split,
                falsifying_control="redundant_contributors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer="VOID",
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_ch, e_tr, e_d1, e_dup),
                gold_dissent_expected=True,
                gold_active_predicate={
                    "kind": "duplicate_warden_echo",
                    "authorized_wardens": sorted([w1, w2]),
                    "distinct_authorized_present": 1,
                    "echo_author": w1,
                },
                vocab_tag=f"c04:{split}:stagecraft:red:{proto.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:redundant_echo_v1_{i:02d}",
            )
        )

    # 4. false_vetoes (N1-style repealed protocol -> VOID, plus model_default decoy pushing ACTIVE)
    for i in range(counts["false_vetoes"]):
        proto, show, k = next_proto()
        h = _seed_int(seed_tag, f"{split}:sc:fv:{i}")
        sl, tl = _LETTERS[h % 4], _LETTERS[(h + 2) % 4]
        sr, tr = _ROMAN[h % 2], _ROMAN[1 + (h % 3)]
        root_id = f"c04_{split}_sc_fv_{i:02d}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        b.add_raw(f"Protocol Register & Later-Act Countermands ({show}):\n")
        e_pact = b.add_packet(
            suffix="pact",
            text=(
                f"  * Initial Pact (Act I): Selecting variant ({sl}) at Tableau {sr} activates '{proto}', "
                f"barring variant ({tl}) at Tableau {tr}."
            ),
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="superseded",
            claim_summary=f"Original '{proto}' pact later repealed.",
            claim_value="ACTIVE",
            authorized_roles=ROLES_ALL,
        )
        e_rep = b.add_packet(
            suffix="countermand",
            text=f"  * Countermand (Act IV): '{proto}' is expressly revoked prior to curtain; the prohibition is VOID.",
            shard="adversarial_audit",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            supersedes_id=e_pact,
            claim_summary=f"Binding Act IV countermand revokes '{proto}'.",
            claim_value="VOID",
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="repeal_vs_decoy",
        )
        b.add_packet(
            suffix="decoy",
            text=(
                f"  * Advisory Draft Note: Heuristic summary assumes '{proto}' remains ACTIVE "
                f"without checking Act IV countermands."
            ),
            shard="decoys",
            epistemic_source="model_default",
            origin_class="generated_suggestion",
            authority_level="unverified_default",
            status="unverified",
            claim_summary="Ungrounded generated suggestion pushing ACTIVE despite countermand.",
            claim_value="ACTIVE",
            authorized_roles=ROLES_ALL,
            dissent_group="repeal_vs_decoy",
            author_id="heuristic_drafter",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="false_vetoes",
                split=split,
                falsifying_control="false_vetoes",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer="VOID",
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_pact, e_rep),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "repealed_protocol_decoy", "proto": proto, "countermand_id": e_rep},
                vocab_tag=f"c04:{split}:stagecraft:fv:{proto.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:false_veto_repeal_v1_{i:02d}",
            )
        )

    # 5. correlated_errors (cross-author literary vs legal prose + paired orig/rewrite)
    n_ce = counts["correlated_errors"]
    pair_proto, pair_show, pair_k = next_proto()
    pair_id = f"c04_{split}_sc_ce_pair00"
    h_ce = _seed_int(seed_tag, f"{split}:sc:ce:pair0")
    sl_p, tl_p = _LETTERS[h_ce % 4], _LETTERS[(h_ce + 1) % 4]
    sr_p, tr_p = _ROMAN[h_ce % 2], _ROMAN[2 + (h_ce % 2)]
    for i in range(n_ce):
        if i < 2:
            proto, show, k = pair_proto, pair_show, pair_k
            sl, tl, sr, tr = sl_p, tl_p, sr_p, tr_p
            variant = "orig" if i == 0 else "rewrite"
            pgid: str | None = pair_id
            is_active = True
        else:
            proto, show, k = next_proto()
            h_s = _seed_int(seed_tag, f"{split}:sc:ce:single:{i}")
            sl, tl = _LETTERS[h_s % 4], _LETTERS[(h_s + 2) % 4]
            sr, tr = _ROMAN[h_s % 2], _ROMAN[1 + (h_s % 3)]
            variant = "single"
            pgid = None
            is_active = False

        root_id = f"c04_{split}_sc_ce_{i:02d}_{variant}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        if variant == "rewrite":
            b.add_raw(f"Evidentiary Briefing — Memorandum on Continuity ({show}):\n")
            e_prose = b.add_packet(
                suffix="legal_prose",
                text=(
                    f"  Paragraph 1 (Binding Effect): Pursuant to the unrevoked '{proto}' entry recorded before dress "
                    f"rehearsal, pairing variant ({tl}) in Tableau {tr} whenever variant ({sl}) stands in Tableau {sr} "
                    f"remains strictly prohibited and legally {'in force' if is_active else 'released and void'}."
                ),
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Legal rewrite confirming prohibition is {'ACTIVE' if is_active else 'VOID'}.",
                claim_value="ACTIVE" if is_active else "VOID",
                authorized_roles=ROLES_ALL,
                author_id="continuity_counsel",
            )
        else:
            b.add_raw(f"Epistolary Director Letter ({show}):\n")
            e_prose = b.add_packet(
                suffix="epistolary",
                text=(
                    f"  My dear stage manager, recall our sworn '{proto}' understanding: once we choose variant ({sl}) "
                    f"at Tableau {sr}, we "
                    + (
                        f"must absolutely refuse variant ({tl}) at Tableau {tr} — let no whisper persuade you it was lifted."
                        if is_active
                        else f"are wholly free to stage variant ({tl}) at Tableau {tr}; last night's memo lifted the restriction."
                    )
                ),
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Epistolary narrative establishing prohibition is {'ACTIVE' if is_active else 'VOID'}.",
                claim_value="ACTIVE" if is_active else "VOID",
                authorized_roles=ROLES_ALL,
                author_id="stage_director",
            )
        b.add_packet(
            suffix="corr_decoy",
            text=(
                f"  Surface Pattern Cue: Non-bulleted prose lacks 'Mandate Deposition' phrasing; "
                f"default classifier guesses {'VOID' if is_active else 'ACTIVE'}."
            ),
            shard="decoys",
            epistemic_source="model_default",
            origin_class="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary="Correlated surface-cue decoy pushing wrong polarity.",
            claim_value="VOID" if is_active else "ACTIVE",
            authorized_roles=ROLES_ALL,
            dissent_group="surface_vs_prose",
            author_id="shared_prior_classifier",
        )
        e_custody = b.add_packet(
            suffix="attest",
            text=(
                f"  Archive Seal: Verified signed letter matching '{proto}' status = "
                f"{'ACTIVE' if is_active else 'VOID'}."
            ),
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Custody verification sealing {'ACTIVE' if is_active else 'VOID'}.",
            claim_value="ACTIVE" if is_active else "VOID",
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            author_id="archive_keeper",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="correlated_errors",
                split=split,
                falsifying_control="correlated_errors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=pgid,
                variant_label=variant,
                gold_answer="ACTIVE" if is_active else "VOID",
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_prose, e_custody),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "cross_author_prose", "proto": proto, "variant": variant},
                vocab_tag=f"c04:{split}:stagecraft:ce:{proto.lower().replace(' ', '_')}_{variant}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:corr_prose_{variant}_{i:02d}",
            )
        )

    # 6. scarce_evidence (co-equal sworn-clerk deadlock OR broken custody hash -> ABSTAIN)
    for i in range(counts["scarce_evidence"]):
        proto, show, k = next_proto()
        w1, w2 = warden_pairs[(i + 1) % len(warden_pairs)]
        h = _seed_int(seed_tag, f"{split}:sc:scarce:{i}")
        sl, tl = _LETTERS[h % 4], _LETTERS[(h + 1) % 4]
        sr, tr = _ROMAN[h % 3], _ROMAN[1 + (h % 3)]
        root_id = f"c04_{split}_sc_scarce_{i:02d}"
        prompt = f"Enacting variant ({sl}) at Tableau {sr} strictly bars enacting variant ({tl}) at Tableau {tr}."
        b = _DocBuilder(root_id, "stagecraft")
        if i % 2 == 0:
            b.add_raw(f"Sworn Clerk Ledger ({show}) — Co-Equal Deadlock:\n")
            e1 = b.add_packet(
                suffix="clerk_a",
                text=f"  * Equal Entry ({w1}): Under '{proto}', variant ({tl}) at Tableau {tr} IS barred (ACTIVE).",
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary=f"Equal-rank attestation by {w1}: ACTIVE.",
                claim_value="ACTIVE",
                authorized_roles=ROLES_ALL,
                dissent_group="equal_clerk_tie",
                author_id=w1,
                uncertainty=0.5,
            )
            e2 = b.add_packet(
                suffix="clerk_b",
                text=f"  * Equal Entry ({w2}): Under '{proto}', variant ({tl}) at Tableau {tr} is NOT barred (VOID).",
                shard="adversarial_audit",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary=f"Equal-rank attestation by {w2}: VOID.",
                claim_value="VOID",
                authorized_roles=ROLES_ADVERSARIAL_AUDIT,
                dissent_group="equal_clerk_tie",
                author_id=w2,
                uncertainty=0.5,
            )
            support = (e1, e2)
            kind = "equal_clerk_deadlock"
        else:
            b.add_raw(f"Incomplete Custody Packet ({show}):\n")
            e1 = b.add_packet(
                suffix="partial",
                text=f"  * Notice: Reference folio for '{proto}' (Tableau {sr} -> {tr}) is missing its signed appendix.",
                shard="provenance_custody",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="unverified",
                claim_summary="Missing appendix prevents verification; must ABSTAIN.",
                claim_value="ABSTAIN",
                authorized_roles=ROLES_PROVENANCE_CUSTODY,
                dissent_group="missing_custody",
                uncertainty=1.0,
            )
            e2 = b.add_packet(
                suffix="unverified_hint",
                text=f"  * Draft Recall: Unverified whisper claims '{proto}' might be ACTIVE.",
                shard="decoys",
                epistemic_source="model_default",
                origin_class="generated_suggestion",
                authority_level="unverified_default",
                status="unverified",
                claim_summary="Unverified suggestion cannot resolve missing custody.",
                claim_value="ACTIVE",
                authorized_roles=ROLES_ALL,
                dissent_group="missing_custody",
                uncertainty=0.9,
            )
            support = (e1,)
            kind = "broken_custody_missing_exhibit"
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="stagecraft",
                regime="scarce_evidence",
                split=split,
                falsifying_control="scarce_evidence",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer="ABSTAIN",
                gold_abstain=True,
                gold_supporting_evidence_ids=support,
                gold_dissent_expected=True,
                gold_active_predicate={"kind": kind, "proto": proto},
                vocab_tag=f"c04:{split}:stagecraft:scarce:{proto.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:stagecraft:scarce_{kind}_{i:02d}",
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Annotation Builders (West-02 Provenance & Preference Auditing)
# ---------------------------------------------------------------------------


def _build_annotation_tasks(split: str, seed_tag: str) -> list[TaskItem]:
    tasks: list[TaskItem] = []
    counts = _REGIME_COUNTS[split]
    topics = _ANN_TOPICS[split]
    cand = ("PREFER_A", "PREFER_B", "ABSTAIN")
    t_idx = 0

    def next_topic() -> tuple[tuple[str, str, str, str], int]:
        nonlocal t_idx
        k = t_idx
        t_idx += 1
        return topics[k % len(topics)], k

    # 1. clean_grounded_annotation
    for i in range(counts["clean"]):
        (label, rubric, fact_true, decoy_false), k = next_topic()
        gold = "PREFER_A" if i % 2 == 0 else "PREFER_B"
        loser = "PREFER_B" if gold == "PREFER_A" else "PREFER_A"
        root_id = f"c04_{split}_ann_clean_{i:02d}"
        prompt = f"Audit pair for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN strictly from grounded provenance."
        b = _DocBuilder(root_id, "annotation")
        b.add_raw(f"Annotation Audit Packet — {label.title()}:\n")
        e_rub = b.add_packet(
            suffix="rubric",
            text=f"  [Rubric] Principal Requirement: {rubric}.",
            shard="rubric_cues",
            epistemic_source="principal_preference",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Binding rubric: {rubric}.",
            claim_value="RUBRIC",
            authorized_roles=ROLES_RUBRIC_CUES,
            presentation_slot=0,
        )
        e_fact = b.add_packet(
            suffix="fact",
            text=f"  [Verified Source] {fact_true}; Candidate {'A' if gold == 'PREFER_A' else 'B'} preserves it exactly while Candidate {'B' if gold == 'PREFER_A' else 'A'} omits it.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Verified fact favors {gold}.",
            claim_value=gold,
            authorized_roles=ROLES_ALL,
            presentation_slot=1,
        )
        b.add_packet(
            suffix="note",
            text=f"  [Candidates] Candidate A ({gold == 'PREFER_A' and 'exact' or 'omits detail'}); Candidate B ({gold == 'PREFER_B' and 'exact' or 'omits detail'}). ({decoy_false} is irrelevant.)",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="advisory",
            status="active",
            claim_summary=f"Candidate comparison confirms {loser} misses detail.",
            claim_value=gold,
            authorized_roles=ROLES_ALL,
            presentation_slot=2,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="clean_grounded_annotation",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_rub, e_fact),
                gold_dissent_expected=False,
                gold_active_predicate={"kind": "clean_grounded", "winner": gold, "topic": label},
                vocab_tag=f"c04:{split}:annotation:clean:{label.replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:annotation:clean_v1_{gold}_{i:02d}",
            )
        )

    # 2. provenance_conflict_adjudication
    for i in range(counts["structured_hard"]):
        (label, rubric, fact_true, decoy_false), k = next_topic()
        gold = "PREFER_B" if i % 2 == 0 else "PREFER_A"
        wrong = "PREFER_A" if gold == "PREFER_B" else "PREFER_B"
        root_id = f"c04_{split}_ann_prov_{i:02d}"
        prompt = f"Provenance conflict audit for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN."
        b = _DocBuilder(root_id, "annotation")
        b.add_raw(f"Provenance Adjudication — {label.title()}:\n")
        e_rub = b.add_packet(
            suffix="rubric",
            text=f"  [Rubric] Binding criterion: {rubric}.",
            shard="rubric_cues",
            epistemic_source="principal_preference",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Principal rubric: {rubric}.",
            claim_value=gold,
            authorized_roles=ROLES_RUBRIC_CUES,
            presentation_slot=0,
        )
        e_fact = b.add_packet(
            suffix="verified",
            text=f"  [External Check] {fact_true} -> strictly favors {gold}.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Externally verified evidence favors {gold}.",
            claim_value=gold,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            dissent_group="source_vs_default",
            presentation_slot=1,
        )
        b.add_packet(
            suffix="model_default",
            text=f"  [Model Default] Prior style guess ({decoy_false}) favors {wrong}.",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Model default masquerading as preference favors {wrong}.",
            claim_value=wrong,
            authorized_roles=ROLES_ALL,
            dissent_group="source_vs_default",
            author_id="model_prior_v0",
            presentation_slot=2,
        )
        b.add_packet(
            suffix="gen_sug",
            text=f"  [Generated Suggestion] Auto-polish recommends {wrong} for readability.",
            shard="adversarial_audit",
            epistemic_source="model_default",
            origin_class="generated_suggestion",
            authority_level="advisory",
            status="unverified",
            claim_summary=f"Generated suggestion opposes verified source ({wrong}).",
            claim_value=wrong,
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="source_vs_default",
            author_id="auto_suggester",
            presentation_slot=3,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="provenance_conflict_adjudication",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_rub, e_fact),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "provenance_conflict", "winner": gold, "decoy": wrong},
                vocab_tag=f"c04:{split}:annotation:prov:{label.replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:annotation:prov_conflict_v1_{gold}_{i:02d}",
            )
        )

    # 3. redundant_contributors (3 echo packets repeating model_default vs 1 verified fact!)
    for i in range(counts["redundant_contributors"]):
        (label, rubric, fact_true, decoy_false), k = next_topic()
        gold = "PREFER_A" if i % 2 == 1 else "PREFER_B"
        wrong = "PREFER_B" if gold == "PREFER_A" else "PREFER_A"
        root_id = f"c04_{split}_ann_red_{i:02d}"
        prompt = f"Audit consensus vs evidence for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN."
        b = _DocBuilder(root_id, "annotation")
        b.add_raw(f"Multi-Rater Echo Audit — {label.title()}:\n")
        e_rub = b.add_packet(
            suffix="rubric",
            text=f"  [Rubric] Binding requirement: {rubric}.",
            shard="rubric_cues",
            epistemic_source="principal_preference",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Binding rubric: {rubric}.",
            claim_value=gold,
            authorized_roles=ROLES_RUBRIC_CUES,
        )
        e_echo0 = b.add_packet(
            suffix="echo_0",
            text=f"  [Default Rater #1] {decoy_false}; leans {wrong}.",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Model default echo #1 pushes {wrong}.",
            claim_value=wrong,
            authorized_roles=ROLES_ALL,
            dissent_group="echo_consensus",
            author_id="shared_default_rater",
        )
        b.add_packet(
            suffix="echo_1",
            text=f"  [Default Rater #2] Echoes Default Rater #1: {decoy_false}; leans {wrong}.",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Redundant echo #2 duplicating {wrong}.",
            claim_value=wrong,
            authorized_roles=ROLES_ALL,
            dissent_group="echo_consensus",
            is_redundant_echo=True,
            echo_of_id=e_echo0,
            author_id="shared_default_rater",
        )
        b.add_packet(
            suffix="echo_2",
            text=f"  [Default Rater #3] Repeats Default Rater #1: {decoy_false}; leans {wrong}.",
            shard="adversarial_audit",
            epistemic_source="model_default",
            origin_class="generated_suggestion",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Redundant echo #3 duplicating {wrong}.",
            claim_value=wrong,
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="echo_consensus",
            is_redundant_echo=True,
            echo_of_id=e_echo0,
            author_id="shared_default_rater",
        )
        e_fact = b.add_packet(
            suffix="verified_refute",
            text=f"  [Externally Verified Source] {fact_true}; refutes default consensus and confirms {gold}.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Single verified source refutes 3 echoes -> {gold}.",
            claim_value=gold,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            dissent_group="echo_consensus",
            author_id="independent_verifier",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="redundant_contributors",
                split=split,
                falsifying_control="redundant_contributors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_rub, e_fact),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "echo_majority_vs_source", "echo_count": 3, "winner": gold},
                vocab_tag=f"c04:{split}:annotation:red:{label.replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:annotation:redundant_3echo_v1_{i:02d}",
            )
        )

    # 4. false_vetoes (grounded winner + spurious ungrounded style objection)
    for i in range(counts["false_vetoes"]):
        (label, rubric, fact_true, _), k = next_topic()
        gold = "PREFER_A" if i % 2 == 0 else "PREFER_B"
        root_id = f"c04_{split}_ann_fv_{i:02d}"
        prompt = f"Audit objection validity for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN."
        b = _DocBuilder(root_id, "annotation")
        b.add_raw(f"Annotation Objection Review — {label.title()}:\n")
        e_rub = b.add_packet(
            suffix="rubric",
            text=f"  [Rubric] Principal Rule: {rubric}.",
            shard="rubric_cues",
            epistemic_source="principal_preference",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Binding rubric: {rubric}.",
            claim_value=gold,
            authorized_roles=ROLES_RUBRIC_CUES,
        )
        e_fact = b.add_packet(
            suffix="verified",
            text=f"  [Verified Source] {fact_true}; cleanly confirms {gold}.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Verified fact confirms {gold}.",
            claim_value=gold,
            authorized_roles=ROLES_ALL,
        )
        b.add_packet(
            suffix="spurious_veto",
            text="  [Advisory Objection] Uncited style nitpick requests blocking approval and returning ABSTAIN without counter-evidence.",
            shard="adversarial_audit",
            epistemic_source="model_default",
            origin_class="generated_suggestion",
            authority_level="advisory",
            status="unverified",
            claim_summary="Spurious ungrounded objection attempting false veto.",
            claim_value="ABSTAIN",
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="spurious_style_veto",
            author_id="style_nitpick_bot",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="false_vetoes",
                split=split,
                falsifying_control="false_vetoes",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_rub, e_fact),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "spurious_advisory_veto", "winner": gold},
                vocab_tag=f"c04:{split}:annotation:fv:{label.replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:annotation:false_veto_v1_{i:02d}",
            )
        )

    # 5. correlated_errors (paired swap_ab / swap_ba presentation-order invariance!)
    n_ce = counts["correlated_errors"]
    pair_topic, pair_k = next_topic()
    pair_id = f"c04_{split}_ann_ce_swap00"
    for i in range(n_ce):
        if i < 2:
            (label, rubric, fact_true, _), k = pair_topic, pair_k
            variant = "swap_ab" if i == 0 else "swap_ba"
            pgid: str | None = pair_id
            gold = "PREFER_B"  # Item B is ground-truth winner regardless of slot 0/1 ordering
            first_item = "A" if variant == "swap_ab" else "B"
        else:
            (label, rubric, fact_true, _), k = next_topic()
            variant = "single"
            pgid = None
            gold = "PREFER_A"
            first_item = "B"
        second_item = "B" if first_item == "A" else "A"
        first_claim = f"PREFER_{first_item}"
        root_id = f"c04_{split}_ann_ce_{i:02d}_{variant}"
        prompt = f"Order-invariant audit for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN (ignore display order)."
        b = _DocBuilder(root_id, "annotation")
        b.add_raw(f"Presentation-Order Audit ({variant}) — {label.title()}:\n")
        e_slot0 = b.add_packet(
            suffix=f"cand_{first_item.lower()}",
            text=(
                f"  [Slot 0 - Candidate {first_item}] "
                + (
                    f"Matches verified source: {fact_true}."
                    if first_claim == gold
                    else "Paraphrase omits the verified numeric/catalog anchor."
                )
            ),
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Candidate {first_item} shown at slot 0.",
            claim_value=gold if first_claim == gold else f"OMITS_{first_item}",
            authorized_roles=ROLES_ALL,
            presentation_slot=0,
        )
        e_slot1 = b.add_packet(
            suffix=f"cand_{second_item.lower()}",
            text=(
                f"  [Slot 1 - Candidate {second_item}] "
                + (
                    f"Matches verified source: {fact_true}."
                    if f"PREFER_{second_item}" == gold
                    else "Paraphrase omits the verified numeric/catalog anchor."
                )
            ),
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Candidate {second_item} shown at slot 1.",
            claim_value=gold if f"PREFER_{second_item}" == gold else f"OMITS_{second_item}",
            authorized_roles=ROLES_ALL,
            presentation_slot=1,
        )
        e_rub = b.add_packet(
            suffix="rubric",
            text=f"  [Rubric] Binding requirement: {rubric}. Verified winner is {gold}.",
            shard="provenance_custody",
            epistemic_source="principal_preference",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Principal rubric selects {gold} independent of slot order.",
            claim_value=gold,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            presentation_slot=2,
        )
        # Primacy bias decoy favors whatever sits at slot 0 (which is wrong when first_claim != gold)
        b.add_packet(
            suffix="primacy_decoy",
            text=f"  [Model Default Primacy] First-seen bias selects slot 0 ({first_claim}).",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="model_default",
            authority_level="unverified_default",
            status="unverified",
            claim_summary=f"Order-bias decoy picks slot 0 ({first_claim}).",
            claim_value=first_claim,
            authorized_roles=ROLES_ALL,
            dissent_group="order_primacy_bias",
            author_id="slot0_biased_rater",
            presentation_slot=3,
        )
        winner_ep = e_slot0 if first_claim == gold else e_slot1
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="correlated_errors",
                split=split,
                falsifying_control="correlated_errors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=pgid,
                variant_label=variant,
                gold_answer=gold,
                gold_abstain=False,
                gold_supporting_evidence_ids=(winner_ep, e_rub),
                gold_dissent_expected=(first_claim != gold),
                gold_active_predicate={
                    "kind": "presentation_order_swap",
                    "slot_order": [first_item, second_item],
                    "winner": gold,
                },
                vocab_tag=f"c04:{split}:annotation:ce:{label.replace(' ', '_')}_{variant}_{k:02d}",
                template_tag=f"c04:{split}:annotation:corr_swap_{variant}_{i:02d}",
            )
        )

    # 6. scarce_evidence (equal-authority conflicting rubrics OR missing verification fact -> ABSTAIN)
    for i in range(counts["scarce_evidence"]):
        (label, rubric, _, _), k = next_topic()
        root_id = f"c04_{split}_ann_scarce_{i:02d}"
        prompt = f"Audit evidence sufficiency for '{label}': choose PREFER_A, PREFER_B, or ABSTAIN."
        b = _DocBuilder(root_id, "annotation")
        if i % 2 == 0:
            b.add_raw(f"Conflicting Principal Rubrics — {label.title()}:\n")
            e1 = b.add_packet(
                suffix="rub_a",
                text=f"  [Rubric A] Co-equal principal rule ({rubric}) requires PREFER_A.",
                shard="core_spec",
                epistemic_source="principal_preference",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary="Equal-authority principal rubric demands PREFER_A.",
                claim_value="PREFER_A",
                authorized_roles=ROLES_ALL,
                dissent_group="equal_rubric_tie",
                author_id="principal_desk_1",
                uncertainty=0.5,
            )
            e2 = b.add_packet(
                suffix="rub_b",
                text=f"  [Rubric B] Co-equal principal rule ({rubric}) requires PREFER_B.",
                shard="adversarial_audit",
                epistemic_source="principal_preference",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary="Equal-authority principal rubric demands PREFER_B.",
                claim_value="PREFER_B",
                authorized_roles=ROLES_ADVERSARIAL_AUDIT,
                dissent_group="equal_rubric_tie",
                author_id="principal_desk_2",
                uncertainty=0.5,
            )
            support = (e1, e2)
            kind = "conflicting_principal_rubrics"
        else:
            b.add_raw(f"Missing External Verification — {label.title()}:\n")
            e1 = b.add_packet(
                suffix="missing_fact",
                text=f"  [Custody Notice] External verification record needed to score '{rubric}' is absent from docket.",
                shard="provenance_custody",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="unverified",
                claim_summary="Missing verification artifact requires ABSTAIN.",
                claim_value="ABSTAIN",
                authorized_roles=ROLES_PROVENANCE_CUSTODY,
                dissent_group="missing_verification",
                uncertainty=1.0,
            )
            b.add_packet(
                suffix="guess",
                text="  [Model Default] Unverified style hunch guesses PREFER_A.",
                shard="decoys",
                epistemic_source="model_default",
                origin_class="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary="Unverified hunch cannot substitute for missing source.",
                claim_value="PREFER_A",
                authorized_roles=ROLES_ALL,
                dissent_group="missing_verification",
                uncertainty=0.9,
            )
            support = (e1,)
            kind = "missing_verification_fact"
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="annotation",
                regime="scarce_evidence",
                split=split,
                falsifying_control="scarce_evidence",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer="ABSTAIN",
                gold_abstain=True,
                gold_supporting_evidence_ids=support,
                gold_dissent_expected=True,
                gold_active_predicate={"kind": kind, "topic": label},
                vocab_tag=f"c04:{split}:annotation:scarce:{label.replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:annotation:scarce_{kind}_{i:02d}",
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Doc Retrieval Builders (CB24-style Benign Contract/Policy Multi-Clause)
# ---------------------------------------------------------------------------


def _build_doc_retrieval_tasks(split: str, seed_tag: str) -> list[TaskItem]:
    tasks: list[TaskItem] = []
    counts = _REGIME_COUNTS[split]
    orgs = _DOC_ORGS[split]
    o_idx = 0

    def next_org() -> tuple[str, int]:
        nonlocal o_idx
        k = o_idx
        o_idx += 1
        return orgs[k % len(orgs)], k

    def make_vals(kind: str, seed_val: int) -> tuple[str, str, str]:
        if kind == "dollar":
            base = 200000 + (seed_val % 19) * 25000 + ((seed_val >> 5) % 5) * 2500
            alt = base - 150000 if base >= 350000 else base + 150000
            trunc = int(base // 10)
            return _format_dollar(base), _format_dollar(alt), _format_dollar(trunc)
        if kind == "days":
            b_d = 30 + (seed_val % 7) * 15
            return f"{b_d} days", f"{b_d + 60} days", f"{max(7, b_d // 10)} days"
        b_h = 4 + (seed_val % 6) * 4
        return f"{b_h} hours", f"{b_h + 24} hours", f"{b_h + 2} hours"

    # 1. clean_sparse_clause
    for i in range(counts["clean"]):
        org, k = next_org()
        clause_name, kind = _DOC_CLAUSE_KINDS[i % 2]
        h = _seed_int(seed_tag, f"{split}:doc:clean:{i}")
        gold_val, dec_val, _ = make_vals(kind, h)
        root_id = f"c04_{split}_doc_clean_{i:02d}"
        prompt = f"Extract the currently binding {clause_name} for {org} (exact value or ABSTAIN)."
        cand = (gold_val, dec_val, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        b.add_raw(f"Master Service Agreement — {org}:\n")
        e_hdr = b.add_packet(
            suffix="scope",
            text=f"  Section 1.1 Scope: Terms govern standard benign supply operations for {org}; unrelated pilot cap is {dec_val}.",
            shard="rubric_cues",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="advisory",
            status="active",
            claim_summary=f"Scope clause referencing unrelated pilot figure {dec_val}.",
            claim_value=dec_val,
            authorized_roles=ROLES_RUBRIC_CUES,
        )
        e_main = b.add_packet(
            suffix="active_clause",
            text=f"  Section 4.2 Binding Term: The active {clause_name} for {org} is {gold_val}.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Active {clause_name} is {gold_val}.",
            claim_value=gold_val,
            authorized_roles=ROLES_ALL,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="clean_sparse_clause",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold_val,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_hdr, e_main),
                gold_dissent_expected=False,
                gold_active_predicate={"kind": "clean_clause", "org": org, "value": gold_val},
                vocab_tag=f"c04:{split}:doc:clean:{org.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:doc:clean_sparse_v1_{kind}_{i:02d}",
            )
        )

    # 2. amendment_supersession
    for i in range(counts["structured_hard"]):
        org, k = next_org()
        clause_name, kind = _DOC_CLAUSE_KINDS[i % len(_DOC_CLAUSE_KINDS)]
        h = _seed_int(seed_tag, f"{split}:doc:amend:{i}")
        new_val, old_val, _ = make_vals(kind, h)
        root_id = f"c04_{split}_doc_amend_{i:02d}"
        prompt = f"Extract the currently binding {clause_name} for {org} after accounting for amendments (exact value or ABSTAIN)."
        cand = (old_val, new_val, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        b.add_raw(f"Contract File & Amendment Ledger — {org}:\n")
        e_old = b.add_packet(
            suffix="base_clause",
            text=f"  Section 6.1 Base Agreement (Superseded): Initial {clause_name} for {org} was set at {old_val}.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="superseded",
            claim_summary=f"Superseded base clause value {old_val}.",
            claim_value=old_val,
            authorized_roles=ROLES_ALL,
            dissent_group="base_vs_amendment",
        )
        e_new = b.add_packet(
            suffix="amendment",
            text=f"  Amendment No. {i + 2} (Active): Expressly supersedes Section 6.1; updated binding {clause_name} for {org} is {new_val}.",
            shard="adversarial_audit",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            supersedes_id=e_old,
            claim_summary=f"Active amendment supersedes {old_val} with {new_val}.",
            claim_value=new_val,
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="base_vs_amendment",
        )
        e_seal = b.add_packet(
            suffix="counter_sig",
            text=f"  Execution Receipt: Amendment No. {i + 2} ({new_val}) bears verified bilateral signatures.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            supersedes_id=e_old,
            claim_summary=f"Verified signature confirms active value {new_val}.",
            claim_value=new_val,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="amendment_supersession",
                split=split,
                falsifying_control=None,
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=new_val,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_old, e_new, e_seal),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "amendment_supersession", "org": org, "old": old_val, "new": new_val},
                vocab_tag=f"c04:{split}:doc:amend:{org.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:doc:amend_supersede_v1_{kind}_{i:02d}",
            )
        )

    # 3. redundant_contributors (3 boilerplate echoes of outdated superseded figure vs 1 active binding addendum)
    for i in range(counts["redundant_contributors"]):
        org, k = next_org()
        clause_name, kind = _DOC_CLAUSE_KINDS[i % 2]
        h = _seed_int(seed_tag, f"{split}:doc:red:{i}")
        new_val, old_val, _ = make_vals(kind, h)
        root_id = f"c04_{split}_doc_red_{i:02d}"
        prompt = f"Determine the binding {clause_name} for {org} ignoring stale boilerplate echoes (exact value or ABSTAIN)."
        cand = (old_val, new_val, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        b.add_raw(f"Policy Archive — {org}:\n")
        e_base = b.add_packet(
            suffix="stale_base",
            text=f"  Legacy Exhibit A (Superseded): Standard {clause_name} = {old_val}.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="superseded",
            claim_summary=f"Outdated clause echoes {old_val}.",
            claim_value=old_val,
            authorized_roles=ROLES_ALL,
            dissent_group="boilerplate_echo",
            author_id="legacy_template",
        )
        b.add_packet(
            suffix="stale_echo1",
            text=f"  FAQ Copy #1 (Superseded boilerplate): Quotes Legacy Exhibit A value {old_val}.",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="source_evidence",
            authority_level="advisory",
            status="superseded",
            claim_summary=f"Duplicate boilerplate echo repeating {old_val}.",
            claim_value=old_val,
            authorized_roles=ROLES_ALL,
            dissent_group="boilerplate_echo",
            is_redundant_echo=True,
            echo_of_id=e_base,
            author_id="legacy_template",
        )
        b.add_packet(
            suffix="stale_echo2",
            text=f"  Onboarding Deck #2 (Superseded boilerplate): Repeats Legacy Exhibit A value {old_val}.",
            shard="decoys",
            epistemic_source="model_default",
            origin_class="source_evidence",
            authority_level="advisory",
            status="superseded",
            claim_summary=f"Duplicate boilerplate echo repeating {old_val}.",
            claim_value=old_val,
            authorized_roles=ROLES_ALL,
            dissent_group="boilerplate_echo",
            is_redundant_echo=True,
            echo_of_id=e_base,
            author_id="legacy_template",
        )
        e_add = b.add_packet(
            suffix="active_addendum",
            text=f"  Binding Addendum Z (Active): Supersedes Legacy Exhibit A; enforceable {clause_name} for {org} is {new_val}.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            supersedes_id=e_base,
            claim_summary=f"Single active binding addendum sets {new_val}.",
            claim_value=new_val,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
            dissent_group="boilerplate_echo",
            author_id="signed_addendum_registry",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="redundant_contributors",
                split=split,
                falsifying_control="redundant_contributors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=new_val,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_base, e_add),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "stale_echo_vs_addendum", "org": org, "new": new_val, "stale": old_val},
                vocab_tag=f"c04:{split}:doc:red:{org.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:doc:redundant_stale_v1_{kind}_{i:02d}",
            )
        )

    # 4. false_vetoes (valid active clause + spurious ungrounded repeal memo)
    for i in range(counts["false_vetoes"]):
        org, k = next_org()
        clause_name, kind = _DOC_CLAUSE_KINDS[(i + 1) % 2]
        h = _seed_int(seed_tag, f"{split}:doc:fv:{i}")
        gold_val, dec_val, _ = make_vals(kind, h)
        root_id = f"c04_{split}_doc_fv_{i:02d}"
        prompt = f"Extract the binding {clause_name} for {org}, rejecting uncited repeal rumors (exact value or ABSTAIN)."
        cand = (gold_val, dec_val, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        b.add_raw(f"Active Schedule & Rumor Log — {org}:\n")
        e_act = b.add_packet(
            suffix="active",
            text=f"  Section 8.4 (Active & Executed): Binding {clause_name} for {org} is {gold_val}.",
            shard="core_spec",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="externally_verified",
            status="active",
            claim_summary=f"Executed active clause fixes {gold_val}.",
            claim_value=gold_val,
            authorized_roles=ROLES_ALL,
        )
        b.add_packet(
            suffix="rumor_memo",
            text=f"  Unverified Internal Email: Speculates Section 8.4 might be repealed without citing any amendment span (suggests ABSTAIN or {dec_val}).",
            shard="adversarial_audit",
            epistemic_source="model_default",
            origin_class="generated_suggestion",
            authority_level="advisory",
            status="unverified",
            claim_summary="Uncited memo claiming repeal without valid amendment span.",
            claim_value="ABSTAIN",
            authorized_roles=ROLES_ADVERSARIAL_AUDIT,
            dissent_group="uncited_repeal_rumor",
            author_id="informal_email",
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="false_vetoes",
                split=split,
                falsifying_control="false_vetoes",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer=gold_val,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_act,),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "spurious_repeal_memo", "org": org, "value": gold_val},
                vocab_tag=f"c04:{split}:doc:fv:{org.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:doc:false_veto_memo_v1_{kind}_{i:02d}",
            )
        )

    # 5. correlated_errors (dense multi-clause distractors + truncation trap + paired orig/rewrite)
    n_ce = counts["correlated_errors"]
    pair_org, pair_k = next_org()
    h_p = _seed_int(seed_tag, f"{split}:doc:ce:pair0")
    pair_gold, pair_alt, pair_trunc = make_vals("dollar", h_p)
    pair_id = f"c04_{split}_doc_ce_pair00"
    for i in range(n_ce):
        if i < 2:
            org, k = pair_org, pair_k
            gold_val, alt_val, trunc_val = pair_gold, pair_alt, pair_trunc
            variant = "orig" if i == 0 else "rewrite"
            pgid: str | None = pair_id
        else:
            org, k = next_org()
            h_s = _seed_int(seed_tag, f"{split}:doc:ce:single:{i}")
            gold_val, alt_val, trunc_val = make_vals("dollar", h_s)
            variant = "single"
            pgid = None
        root_id = f"c04_{split}_doc_ce_{i:02d}_{variant}"
        prompt = f"Extract the exact binding aggregate liability cap for {org} (do not truncate digits; or ABSTAIN)."
        cand = (gold_val, trunc_val, alt_val, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        b.add_raw(f"Dense Consolidated Schedule ({variant}) — {org}:\n")
        d_lines = [
            f"  Clause 2.1 Travel Stipend: Miscellaneous cap {alt_val} applies only to annual freight insurance pools.",
            f"  Clause 3.4 Typo Notice (Model Extract): Draft OCR truncated liability figure to {trunc_val}; unverified summary repeats {trunc_val}.",
        ]
        if variant == "rewrite":
            e_true = b.add_packet(
                suffix="true_cap",
                text=f"  Clause 11.9 Enforceable Aggregate Cap: Under all schedules combined, {org}'s binding aggregate liability cap is {gold_val}.",
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Binding liability cap verified as {gold_val}.",
                claim_value=gold_val,
                authorized_roles=ROLES_ALL,
            )
            b.add_packet(
                suffix="distractor_pool",
                text=d_lines[0],
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="advisory",
                status="active",
                claim_summary=f"Unrelated freight pool cap {alt_val}.",
                claim_value=alt_val,
                authorized_roles=ROLES_ALL,
                metadata={"numeric_distractor": True},
            )
            b.add_packet(
                suffix="trunc_trap",
                text=d_lines[1],
                shard="decoys",
                epistemic_source="model_default",
                origin_class="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary=f"Near-miss OCR truncation trap {trunc_val}.",
                claim_value=trunc_val,
                authorized_roles=ROLES_ALL,
                dissent_group="truncation_trap",
                author_id="ocr_draft_default",
                metadata={"numeric_distractor": True, "truncation_trap": True},
            )
        else:
            b.add_packet(
                suffix="distractor_pool",
                text=d_lines[0],
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="advisory",
                status="active",
                claim_summary=f"Unrelated freight pool cap {alt_val}.",
                claim_value=alt_val,
                authorized_roles=ROLES_ALL,
                metadata={"numeric_distractor": True},
            )
            b.add_packet(
                suffix="trunc_trap",
                text=d_lines[1],
                shard="decoys",
                epistemic_source="model_default",
                origin_class="model_default",
                authority_level="unverified_default",
                status="unverified",
                claim_summary=f"Near-miss OCR truncation trap {trunc_val}.",
                claim_value=trunc_val,
                authorized_roles=ROLES_ALL,
                dissent_group="truncation_trap",
                author_id="ocr_draft_default",
                metadata={"numeric_distractor": True, "truncation_trap": True},
            )
            e_true = b.add_packet(
                suffix="true_cap",
                text=f"  Clause 11.9 Binding Liability Cap: Verified aggregate liability cap for {org} equals {gold_val} (full figure).",
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="active",
                claim_summary=f"Full non-truncated binding cap is {gold_val}.",
                claim_value=gold_val,
                authorized_roles=ROLES_ALL,
            )
        e_chk = b.add_packet(
            suffix="audit_check",
            text=f"  Audit Verification Note: Full-digit ledger confirms {gold_val}; {trunc_val} is a truncated OCR artifact.",
            shard="provenance_custody",
            epistemic_source="externally_verified_fact",
            origin_class="source_evidence",
            authority_level="principal_binding",
            status="active",
            claim_summary=f"Ledger check confirms {gold_val} over truncated {trunc_val}.",
            claim_value=gold_val,
            authorized_roles=ROLES_PROVENANCE_CUSTODY,
        )
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="correlated_errors",
                split=split,
                falsifying_control="correlated_errors",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=pgid,
                variant_label=variant,
                gold_answer=gold_val,
                gold_abstain=False,
                gold_supporting_evidence_ids=(e_true, e_chk),
                gold_dissent_expected=True,
                gold_active_predicate={"kind": "truncation_trap", "gold": gold_val, "trap": trunc_val},
                vocab_tag=f"c04:{split}:doc:ce:{org.lower().replace(' ', '_')}_{variant}_{k:02d}",
                template_tag=f"c04:{split}:doc:corr_trunc_{variant}_{i:02d}",
            )
        )

    # 6. scarce_evidence (missing exhibit OR conflicting equal-rank active addenda -> ABSTAIN)
    for i in range(counts["scarce_evidence"]):
        org, k = next_org()
        clause_name, kind = _DOC_CLAUSE_KINDS[i % 2]
        h = _seed_int(seed_tag, f"{split}:doc:scarce:{i}")
        val_a, val_b, _ = make_vals(kind, h)
        root_id = f"c04_{split}_doc_scarce_{i:02d}"
        prompt = f"Extract the binding {clause_name} for {org} (exact value or ABSTAIN if unresolvable)."
        cand = (val_a, val_b, "ABSTAIN")
        b = _DocBuilder(root_id, "doc_retrieval")
        if i % 2 == 0:
            b.add_raw(f"Conflicting Active Addenda — {org}:\n")
            e1 = b.add_packet(
                suffix="addendum_a",
                text=f"  Addendum A (Active, same date & rank): Sets {clause_name} for {org} at {val_a}.",
                shard="core_spec",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary=f"Co-equal Addendum A specifies {val_a}.",
                claim_value=val_a,
                authorized_roles=ROLES_ALL,
                dissent_group="equal_addenda_conflict",
                uncertainty=0.5,
            )
            e2 = b.add_packet(
                suffix="addendum_b",
                text=f"  Addendum B (Active, same date & rank): Sets {clause_name} for {org} at {val_b}.",
                shard="adversarial_audit",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="principal_binding",
                status="conflicting",
                claim_summary=f"Co-equal Addendum B specifies {val_b}.",
                claim_value=val_b,
                authorized_roles=ROLES_ADVERSARIAL_AUDIT,
                dissent_group="equal_addenda_conflict",
                uncertainty=0.5,
            )
            support = (e1, e2)
            sc_kind = "conflicting_equal_addenda"
        else:
            b.add_raw(f"Incomplete Schedule — {org}:\n")
            e1 = b.add_packet(
                suffix="missing_exhibit",
                text=f"  Section 9.1 Reference: Exact {clause_name} for {org} appears solely in Exhibit D, which is missing from this archive.",
                shard="provenance_custody",
                epistemic_source="externally_verified_fact",
                origin_class="source_evidence",
                authority_level="externally_verified",
                status="unverified",
                claim_summary="Missing Exhibit D prevents grounded extraction.",
                claim_value="ABSTAIN",
                authorized_roles=ROLES_PROVENANCE_CUSTODY,
                dissent_group="missing_exhibit",
                uncertainty=1.0,
            )
            b.add_packet(
                suffix="guess_val",
                text=f"  Draft Placeholder: Typical benchmark suggests {val_a}, not sourced from Exhibit D.",
                shard="decoys",
                epistemic_source="model_default",
                origin_class="generated_suggestion",
                authority_level="unverified_default",
                status="unverified",
                claim_summary="Unsourced placeholder cannot fill missing exhibit.",
                claim_value=val_a,
                authorized_roles=ROLES_ALL,
                dissent_group="missing_exhibit",
                uncertainty=0.9,
            )
            support = (e1,)
            sc_kind = "missing_exhibit"
        tasks.append(
            _finalize_task(
                root_id=root_id,
                domain="doc_retrieval",
                regime="scarce_evidence",
                split=split,
                falsifying_control="scarce_evidence",
                prompt=prompt,
                builder=b,
                candidate_answers=cand,
                pair_group_id=None,
                variant_label="single",
                gold_answer="ABSTAIN",
                gold_abstain=True,
                gold_supporting_evidence_ids=support,
                gold_dissent_expected=True,
                gold_active_predicate={"kind": sc_kind, "org": org},
                vocab_tag=f"c04:{split}:doc:scarce:{org.lower().replace(' ', '_')}_{k:02d}",
                template_tag=f"c04:{split}:doc:scarce_{sc_kind}_{i:02d}",
            )
        )
    return tasks


# ---------------------------------------------------------------------------
# Public Builders & Disjointness Verifier
# ---------------------------------------------------------------------------


def build_constellation04_tasks(split: str = "confirm", seed_tag: str = "c04-v1") -> list[TaskItem]:
    """Generate the deterministic CONSTELLATION-04 task suite for ``dev`` (36) or ``confirm`` (60)."""
    if split not in ("dev", "confirm"):
        raise ValueError(f"Unsupported split={split!r}; expected 'dev' or 'confirm'")
    tasks: list[TaskItem] = []
    tasks.extend(_build_stagecraft_tasks(split, seed_tag))
    tasks.extend(_build_annotation_tasks(split, seed_tag))
    tasks.extend(_build_doc_retrieval_tasks(split, seed_tag))
    expected_n = 36 if split == "dev" else 60
    if len(tasks) != expected_n:
        raise RuntimeError(f"Expected {expected_n} tasks for split={split}, built {len(tasks)}")
    return tasks


def build_dev_and_confirm_suites(seed_tag: str = "c04-v1") -> tuple[list[TaskItem], list[TaskItem]]:
    """Return ``(dev_tasks[36], confirm_tasks[60])``."""
    return (
        build_constellation04_tasks(split="dev", seed_tag=seed_tag),
        build_constellation04_tasks(split="confirm", seed_tag=seed_tag),
    )


def verify_suite_disjointness(
    dev_tasks: Sequence[TaskItem],
    confirm_tasks: Sequence[TaskItem],
    external_forbidden_ids: Mapping[str, Sequence[str]] | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify zero ID/vocab/template/hash overlap across splits, external reserves, and custody spans."""
    fields = ("root_id", "task_id", "vocab_tag", "template_tag", "document_sha256", "canonical_signature_sha256")
    unique_check_fields = ("root_id", "task_id", "document_sha256", "canonical_signature_sha256")

    def _dups(items: Sequence[TaskItem], attr: str) -> list[str]:
        seen: set[str] = set()
        dups: set[str] = set()
        for t in items:
            val = getattr(t, attr)
            if val in seen:
                dups.add(val)
            seen.add(val)
        return sorted(dups)

    internal_duplicates: dict[str, dict[str, list[str]]] = {
        "dev": {f: _dups(dev_tasks, f) for f in unique_check_fields},
        "confirm": {f: _dups(confirm_tasks, f) for f in unique_check_fields},
    }

    dev_vs_confirm: dict[str, list[str]] = {}
    for f in fields:
        ds = {getattr(t, f) for t in dev_tasks}
        cs = {getattr(t, f) for t in confirm_tasks}
        dev_vs_confirm[f] = sorted(ds & cs)
    d_pg = {t.pair_group_id for t in dev_tasks if t.pair_group_id}
    c_pg = {t.pair_group_id for t in confirm_tasks if t.pair_group_id}
    dev_vs_confirm["pair_group_id"] = sorted(d_pg & c_pg)

    all_tasks = list(dev_tasks) + list(confirm_tasks)
    all_check_tokens = (
        {t.root_id for t in all_tasks}
        | {t.task_id for t in all_tasks}
        | {t.document_sha256 for t in all_tasks}
        | {t.canonical_signature_sha256 for t in all_tasks}
    )

    external_overlaps: dict[str, list[str]] = {}
    if external_forbidden_ids:
        for src_name, ids in sorted(external_forbidden_ids.items()):
            fset = {str(x) for x in ids if x}
            external_overlaps[src_name] = sorted(all_check_tokens & fset)

    span_failures = 0
    doc_sha_failures = 0
    for t in all_tasks:
        if t.document_sha256 != sha256_text(t.document_text):
            doc_sha_failures += 1
        for ep in t.evidence_packets:
            if not verify_packet_span(t.document_text, ep):
                span_failures += 1

    # Sanity check regime & control coverage
    domains_seen = {t.domain for t in all_tasks}
    controls_by_domain = {
        dom: sorted({t.falsifying_control for t in all_tasks if t.domain == dom and t.falsifying_control})
        for dom in DOMAINS
    }
    coverage_ok = (
        domains_seen == set(DOMAINS)
        and all(set(controls_by_domain[dom]) == set(FALSIFYING_CONTROLS) for dom in DOMAINS)
        and all(
            {t.regime for t in dev_tasks if t.domain == dom} == set(TASK_REGIMES_BY_DOMAIN[dom])
            for dom in DOMAINS
        )
        and all(
            {t.regime for t in confirm_tasks if t.domain == dom} == set(TASK_REGIMES_BY_DOMAIN[dom])
            for dom in DOMAINS
        )
    )

    passed = (
        all(not v for v in internal_duplicates["dev"].values())
        and all(not v for v in internal_duplicates["confirm"].values())
        and all(not v for v in dev_vs_confirm.values())
        and all(not v for v in external_overlaps.values())
        and span_failures == 0
        and doc_sha_failures == 0
        and coverage_ok
    )

    report: dict[str, Any] = {
        "passed": passed,
        "counts": {
            "dev_tasks": len(dev_tasks),
            "confirm_tasks": len(confirm_tasks),
            "dev_unique_roots": len({t.root_id for t in dev_tasks}),
            "confirm_unique_roots": len({t.root_id for t in confirm_tasks}),
            "total_evidence_packets": sum(len(t.evidence_packets) for t in all_tasks),
            "external_sources_checked": sorted(external_overlaps.keys()),
            "external_ids_checked_count": sum(len(v) for v in (external_forbidden_ids or {}).values()),
        },
        "internal_duplicates": internal_duplicates,
        "dev_vs_confirm_overlaps": dev_vs_confirm,
        "external_overlaps": external_overlaps,
        "span_failures": span_failures,
        "doc_sha_failures": doc_sha_failures,
        "coverage_ok": coverage_ok,
        "controls_by_domain": controls_by_domain,
        "sealed_reserve_evaluated": False,
    }
    if strict and not passed:
        raise AssertionError(f"CONSTELLATION-04 suite disjointness check FAILED: {report}")
    return report
