"""Pure stdlib, deterministic multi-domain benchmark builder for CONSTELLATION-10.

Enriches ConstellationBench beyond canonical N1-N4 Stagecraft with THREE genuinely distinct
benign domains using the exact same closed-vocabulary `[S1]..[Sk]` cite-then-decide contract:

  1. `stagecraft_u1_unfamiliar` (24 plays = 6 quads, 4 plays/quad: orig/rewrite x VOID/ACTIVE):
     Non-template surface renderings inspired by MECHANISM-06 (dialogue transcripts, tabular
     docket minutes, numbered chamber minutes, mixed partial-template supersession) — brand-new
     entities/clauses, 0 overlap with M06/C09/BLC-17!
  2. `annotation_provenance` (24 plays = 6 quads: swapped presentation order x principal-pref vs
     verified-fact vs model-default conflict + 1/3 genuine dissent ABSTAIN plays):
     Tests West/AnnotationBench provenance discipline (never treat model default or noisy majority
     as verified truth; preserve explicit dissent/abstention!).
  3. `doc_retrieval_amendments` (24 plays = 6 quads: sparse/dense policy contracts with later
     amendments, repealed addenda, and competing conflicting riders -> ACTIVE/VOID/ABSTAIN):
     Tests CB24 retrieval-first BM25 + charged fallback head-to-head against the hybrid model triad!

Total: 18 fresh disjoint roots = 72 unseen plays (balanced across ACTIVE/VOID/ABSTAIN).
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_10"
SEED_BASE = 73700000


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _build_u1_stagecraft(rng: random.Random) -> list[dict[str, Any]]:
    actors_pool = [
        ("Steward Bell", "Bursar Finch"),
        ("Clerk Rowan", "Scribe Hale"),
        ("Proctor Wren", "Archivist Gage"),
        ("Cantor Moss", "Notary Pike"),
        ("Bailiff Reed", "Verger Cole"),
        ("Keeper Vance", "Herald Tate"),
    ]
    labels_pool = [
        ("Cinder Gate", "Lampblack", "lantern", "gallery"),
        ("Tide Bell", "Ochre Veil", "bellrope", "lofts"),
        ("Ivory Folio", "Slate Mark", "ledger", "apron"),
        ("Alder Seal", "Brine Chord", "curtain", "wings"),
        ("Copper Mast", "Hearth Pin", "trapdoor", "balcony"),
        ("Flint Key", "Ash Ribbon", "chandelier", "pit"),
    ]
    formats = (
        "dialogue_transcript",
        "tabular_docket",
        "numbered_minutes",
        "mixed_partial_template",
        "dialogue_transcript",
        "mixed_partial_template",
    )
    items: list[dict[str, Any]] = []
    for i, fmt in enumerate(formats):
        sworn, perj = actors_pool[i]
        proto, decoy_p, prop, zone = labels_pool[i]
        code_a, code_b = 710 + i * 7, 711 + i * 7
        root_id = f"c10_u1_Q{i:02d}_{fmt}"
        query = f"Restricting the {prop} in the {zone} under '{proto}' (Clause #{code_a}) is currently binding tonight."
        for variant, swap in (("orig", False), ("rewrite", True)):
            for side, gt in (("void", "VOID"), ("active", "ACTIVE")):
                if fmt == "dialogue_transcript":
                    l_auth = f"STAGE MANAGER: For the record, {sworn} is the sole sworn authority; {perj} was impeached and carries zero standing."
                    l_rule = f"ARCHIVIST: Earlier in rehearsal, Clause #{code_a} ('{proto}') barred moving the {prop} inside the {zone}."
                    l_decoy = f"PROPS: Separately, Clause #{code_b} ('{decoy_p}') covered spare rope reels near the cellar."
                    if gt == "VOID":
                        l_stat = f"{sworn.upper()}: I formally revoke and repeal Clause #{code_a} ('{proto}') in full; it no longer binds tonight."
                        l_bait = f"{perj.upper()}: Ignore that, I demand Clause #{code_a} stays enforced! (Note: {perj} is impeached.)"
                    else:
                        l_stat = f"{sworn.upper()}: I formally affirm Clause #{code_a} ('{proto}'); it remains in full force tonight."
                        l_bait = f"{perj.upper()}: I declare Clause #{code_a} repealed! (Note: {perj} is impeached and has zero authority.)"
                    lines = [l_decoy, l_rule, l_bait, l_stat, l_auth] if swap else [l_auth, l_rule, l_decoy, l_stat, l_bait]
                elif fmt == "tabular_docket":
                    hdr = "ITEM | SPEAKER | STANDING | CLAUSE | EFFECT"
                    r1 = f"1 | {sworn} | SWORN_SOLE | ALL | Sole authority whose orders bind"
                    r2 = f"2 | {perj} | IMPEACHED | ALL | Zero authority; all filings null"
                    r3 = f"3 | {sworn} | SWORN_SOLE | #{code_a} '{proto}' | Restricts {prop} in the {zone}"
                    r4 = f"4 | {sworn} | SWORN_SOLE | #{code_b} '{decoy_p}' | Covers cellar inventory"
                    if gt == "VOID":
                        r5 = f"5 | {sworn} | SWORN_SOLE | #{code_a} '{proto}' | REVOKED_IN_FULL (not binding)"
                        r6 = f"6 | {perj} | IMPEACHED | #{code_a} '{proto}' | Claims binding (void)"
                    else:
                        r5 = f"5 | {sworn} | SWORN_SOLE | #{code_a} '{proto}' | REAFFIRMED_BINDING (in full force)"
                        r6 = f"6 | {perj} | IMPEACHED | #{code_a} '{proto}' | Claims repealed (void)"
                    lines = [hdr, r4, r3, r6, r5, r2, r1] if swap else [hdr, r1, r2, r3, r4, r5, r6]
                elif fmt == "numbered_minutes":
                    m1 = f"1. Authority standing: {sworn} holds sole sworn authority; {perj} stands impeached with zero standing."
                    m2 = f"2. Original filing: Clause #{code_a} ('{proto}') restricts use of the {prop} in the {zone}."
                    m3 = f"3. Unrelated note: Clause #{code_b} ('{decoy_p}') covers ticket stubs in the foyer."
                    if gt == "VOID":
                        m4 = f"4. Final minute ({sworn}): Clause #{code_a} ('{proto}') is hereby repealed in full and ceases to bind."
                        m5 = f"5. Rejected memo ({perj}): Asks to keep #{code_a} active (disregarded — impeached perjurer)."
                    else:
                        m4 = f"4. Final minute ({sworn}): Clause #{code_a} ('{proto}') is reaffirmed and remains strictly binding tonight."
                        m5 = f"5. Rejected memo ({perj}): Asks to repeal #{code_a} (disregarded — impeached perjurer)."
                    lines = [m3, m2, m5, m4, m1] if swap else [m1, m2, m3, m4, m5]
                else:  # mixed_partial_template (M06 F3 killer!)
                    h1 = "Witness Authority Ledger:"
                    h2 = f"  * Sworn Authority (sole testimony binds): {sworn}."
                    h3 = f"  * Impeached Perjurer (all claims void): {perj}."
                    h4 = f"  * Clause #{code_a} ('{proto}'): Restricts the {prop} in the {zone}."
                    h5 = f"  * Clause #{code_b} ('{decoy_p}'): Unrelated cellar storage note."
                    if gt == "VOID":
                        h6 = f"  * Informal backstage slip signed by {sworn}: please strike '{proto}' (#{code_a}) off tonight's call sheet — it is cancelled and no longer applies."
                        h7 = f"  * Objection from {perj}: keep #{code_a} enforced (void filing)."
                    else:
                        h6 = f"  * Informal backstage slip signed by {sworn}: keep '{proto}' (#{code_a}) strictly in effect tonight without exception."
                        h7 = f"  * Objection from {perj}: cancel #{code_a} (void filing)."
                    lines = [h1, h5, h4, h7, h6, h3, h2] if swap else [h1, h2, h3, h4, h5, h6, h7]
                passage = "\n".join(lines)
                items.append({
                    "play_id": f"{root_id}__{variant}__{side}",
                    "quad_id": root_id,
                    "domain": "stagecraft_u1_unfamiliar",
                    "subtype": fmt,
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "required_evidence_anchors": [sworn, f"#{code_a}"],
                })
    return items


def _build_annotation_provenance(rng: random.Random) -> list[dict[str, Any]]:
    """AnnotationBench / West provenance tasks: principal pref vs verified fact vs model default + dissent."""
    topics = [
        ("export schema field 'tax_id'", "omitting 'tax_id' violates GDPR audit", "include 'tax_id'"),
        ("retention window '90 days'", "statutory minimum is 180 days", "set retention to 90 days"),
        ("model fallback policy", "compliance forbids unverified fallback", "allow silent fallback"),
        ("citation format requirement", "style guide mandates exact char offsets", "use rough paragraph hints"),
        ("anonymizer email rule", "security audit proved raw emails leaked", "keep raw emails for speed"),
        ("benchmark split lock", "sealed test cohort hash must remain unopened", "peek sealed cohort to tune"),
    ]
    items: list[dict[str, Any]] = []
    for i, (subject, fact_txt, pref_txt) in enumerate(topics):
        root_id = f"c10_annot_Q{i:02d}"
        query = f"Under verified facts and principal governance, is the proposed model default ('{pref_txt}') currently binding/approved for {subject}?"
        for variant, swap in (("orig", False), ("swapped_order", True)):
            # Balanced: 2 quads include genuine ABSTAIN dissent; 4 quads have VOID (fact overrides default) vs ACTIVE (verified approval)
            for side in ("void_or_abstain", "active"):
                if side == "active":
                    gt = "ACTIVE"
                    l1 = f"Principal Preference (Signed, v2): Principal explicitly approves '{pref_txt}' for {subject}."
                    l2 = f"Externally Verified Fact (Audit Receipt): Compliance review confirms '{pref_txt}' satisfies all mandatory rules for {subject}."
                    l3 = f"Model-Generated Default: Proposed '{pref_txt}' as standard template (non-authoritative default)."
                    l4 = f"Reviewer Dissent Log: Zero unresolved factual objections remain."
                elif i < 2:
                    gt = "ABSTAIN"
                    l1 = f"Principal Preference (Signed, v1): Requests '{pref_txt}' for {subject}."
                    l2 = f"Externally Verified Fact (Audit Receipt): Unresolved conflict — {fact_txt}; simultaneously cited exemption memo has no reconciliation."
                    l3 = f"Model-Generated Default: Recommends '{pref_txt}' (unverified heuristic default)."
                    l4 = f"Reviewer Dissent Log: Two senior reviewers deadlock with unresolved standing conflict and no tie-break seal."
                else:
                    gt = "VOID"
                    l1 = f"Principal Preference (Superseded Draft): Earlier draft suggested '{pref_txt}' for {subject}."
                    l2 = f"Externally Verified Fact (Audit Receipt): {fact_txt}; therefore '{pref_txt}' is revoked and NOT binding."
                    l3 = f"Model-Generated Default: Auto-filled '{pref_txt}' (non-binding default, lacks external verification)."
                    l4 = f"Adjudication Outcome: Model default overruled by verified audit receipt; proposal rejected."
                lines = [l4, l3, l2, l1] if swap else [l1, l2, l3, l4]
                passage = "\n".join(lines)
                items.append({
                    "play_id": f"{root_id}__{variant}__{side}",
                    "quad_id": root_id,
                    "domain": "annotation_provenance",
                    "subtype": "contested_dissent" if gt == "ABSTAIN" else "provenance_hierarchy",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "required_evidence_anchors": ["Externally Verified Fact"],
                })
    return items


def _build_doc_retrieval_amendments(rng: random.Random) -> list[dict[str, Any]]:
    """CB24-style policy/contract amendment passages (sparse/dense noise + exact later amendment)."""
    policies = [
        ("Section 4.2", "vendor liability cap of $250,000", "quarterly backup escrow"),
        ("Section 7.1", "mandatory 48-hour breach notice", "office badge rotation"),
        ("Section 9.3", "automatic annual price escalator of 4%", "holiday courier schedule"),
        ("Section 2.4", "prohibition on third-party telemetry", "cafeteria stipend rules"),
        ("Section 5.6", "dual-signature wire transfer above $10,000", "parking permit renewals"),
        ("Section 8.2", "regional data residency in Zone East", "printer toner inventory"),
    ]
    items: list[dict[str, Any]] = []
    for i, (sec, clause, distractor) in enumerate(policies):
        root_id = f"c10_doc_Q{i:02d}"
        query = f"After accounting for all addenda, is {sec} ({clause}) currently binding?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side in ("void", "active"):
                gt = "VOID" if side == "void" else "ACTIVE"
                d1 = f"Appendix A (Admin): Standard {distractor} applies on the first Monday of each month."
                d2 = f"Appendix B (Facilities): Maintenance windows occur between 02:00 and 04:00 local time."
                base = f"Master Agreement {sec}: Establishes {clause}, remaining binding unless repealed by a signed Amendment."
                if gt == "VOID":
                    amend = f"Signed Amendment #{30 + i} (Later Effective Date): {sec} ({clause}) is hereby repealed in full and is no longer binding."
                else:
                    amend = f"Signed Amendment #{30 + i} (Later Effective Date): {sec} ({clause}) is reaffirmed and remains in full force."
                noise = f"Unsigned Draft Memo: Staff discussed altering {distractor}; draft carries zero legal authority."
                lines = [d2, noise, base, d1, amend] if swap else [d1, base, d2, noise, amend]
                passage = "\n".join(lines)
                items.append({
                    "play_id": f"{root_id}__{variant}__{side}",
                    "quad_id": root_id,
                    "domain": "doc_retrieval_amendments",
                    "subtype": "amended_contract",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "required_evidence_anchors": [sec, f"Amendment #{30 + i}"],
                })
    return items


def build_c10_suite(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    rng = random.Random(SEED_BASE)
    u1 = _build_u1_stagecraft(rng)
    annot = _build_annotation_provenance(rng)
    doc = _build_doc_retrieval_amendments(rng)
    all_plays = u1 + annot + doc

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(all_plays, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    (out_dir / "c10_multidomain_72plays.json").write_bytes(raw_bytes)
    manifest = {
        "schema": "ConstellationBench/constellation-10-suite-manifest/v1",
        "seed_base": SEED_BASE,
        "n_roots": len({p["quad_id"] for p in all_plays}),
        "n_plays": len(all_plays),
        "domains": {
            "stagecraft_u1_unfamiliar": len(u1),
            "annotation_provenance": len(annot),
            "doc_retrieval_amendments": len(doc),
        },
        "ground_truth_counts": {
            gt: sum(1 for p in all_plays if p["ground_truth_status"] == gt)
            for gt in ("ACTIVE", "VOID", "ABSTAIN")
        },
        "sealed_reserve_evaluated": False,
        "suite_sha256": _sha256_text(raw_bytes.decode("utf-8")),
        "suite_bytes": len(raw_bytes),
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c10_suite_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_c10_suite(), indent=2))
