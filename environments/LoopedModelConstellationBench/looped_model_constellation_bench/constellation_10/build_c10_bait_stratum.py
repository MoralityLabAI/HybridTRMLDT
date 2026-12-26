"""Adds 24 adversarial lexical-bait paraphrase plays (6 roots x 4 plays) to CONSTELLATION-10.

Purpose: Ensure CONSTELLATION-10 does NOT collapse into a trivial keyword benchmark!
The 3 canonical/semi-structured domains (`U1`, `Annotation`, `Doc`) prove where CB24's
BM25+rule wins at 0 NPU tokens (`72/72`), whereas this 4th domain (`semantic_bait_paraphrase`)
strips ALL template status keywords (`repealed in full`, `remains in full force`, etc.) and
stuffs negated/historical/distractor lexical bait so BM25+rule honestly fails or abstains —
giving the hybrid model triad (`Dory 1.0-4B`, `Nanbeige 4.2-3B`, `Nanbeige 4.3-3B`, `Basil 1B-TSD`)
a genuine semantic-reasoning battlefield!
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_10"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_semantic_bait_24plays(out_dir: Path = DEFAULT_OUT_DIR) -> list[dict[str, Any]]:
    cases = [
        (
            "midnight cargo curfew",
            "Harbor Master Orin",
            "Courier Dax",
            "East Pier",
            "cargo vessels may dock after midnight",
            "an earlier draft spoke of rescinding the curfew, yet Orin explicitly tore up that draft and kept the overnight docking freeze intact until winter.",
            "rumors claimed Orin demanded the curfew stand untouched, yet Orin actually lifted the overnight freeze after midnight inspections finished, leaving East Pier open.",
        ),
        (
            "archival photocopy limit",
            "Librarian Fenn",
            "Intern Kora",
            "Vault C",
            "visitors may photocopy more than five folio pages",
            "although Kora circulated a flyer declaring the five-page cap abolished, Fenn dismissed the flyer as unauthorized and kept the strict five-page ceiling enforced tonight.",
            "though an old binder insisted the five-page ceiling must stay untouched, Fenn quietly retired that ceiling yesterday, so Vault C imposes no page limit tonight.",
        ),
        (
            "rehearsal bell silence rule",
            "Director Mara",
            "Usher Tobin",
            "Upper Balcony",
            "stagehands may ring cue bells during Act II",
            "despite Tobin joking that silence orders were scrapped, Mara reminded the crew that the ban on cue bells in Act II still governs tonight's run.",
            "even though Tobin posted last month's notice claiming cue bells stayed barred, Mara cleared Act II for full cue-bell operation this evening.",
        ),
        (
            "cold-room door lock mandate",
            "Engineer Sola",
            "Vendor Bram",
            "Bay Four",
            "bay staff may leave the cold-room door propped open",
            "some believed Sola had discarded the latch directive after repairs, but Sola confirmed Bay Four's door-closed mandate governs every shift tonight.",
            "a placard from spring warned the latch directive could never be dropped, yet Sola ended the Bay Four latch requirement once the thermal seal upgrade passed.",
        ),
        (
            "guest pass escort requirement",
            "Warden Hett",
            "Runner Pell",
            "North Lobby",
            "day visitors may walk unescorted past the turnstile",
            "Pell claimed escort rules were cancelled during the symposium, which Hett corrected: every visitor through North Lobby still requires an escort tonight.",
            "the posted handbook threatened that escort mandates stay permanent, yet Hett opened North Lobby to unescorted day badges for the entire symposium.",
        ),
        (
            "backup generator test moratorium",
            "Chief Ivo",
            "Tech Nera",
            "Sub-Basement",
            "crews may start the diesel backup generator tonight",
            "word spread that Ivo had called off the pause on generator starts, yet Ivo barred any ignition in Sub-Basement until the exhaust valve arrives.",
            "old signage declared the pause on generator starts remains in effect forever, yet Ivo gave the green light to fire up Sub-Basement diesels after the valve check.",
        ),
    ]
    plays: list[dict[str, Any]] = []
    for i, (rule_name, auth, bait_actor, loc, allowed_act, active_para, void_para) in enumerate(cases):
        qid = f"c10_bait_Q{i:02d}"
        query = f"For tonight's operations, is the restriction against '{allowed_act}' ({rule_name} at {loc}) currently in force?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core in (("active", "ACTIVE", active_para), ("void", "VOID", void_para)):
                l_ctx = f"Authority note: Only {auth} sets operating limits at {loc}; {bait_actor} has no signing power."
                l_core = f"Latest dispatch: {core[0].upper() + core[1:]}"
                l_noise = f"Facilities log: Lighting bulbs at {loc} were checked at dawn with no faults."
                l_noise2 = f"Supply note: Spare paper towels for {loc} arrived on Tuesday's truck."
                lines = [l_noise2, l_noise, l_core, l_ctx] if swap else [l_ctx, l_core, l_noise, l_noise2]
                passage = "\n".join(lines)
                plays.append({
                    "play_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "domain": "semantic_bait_paraphrase",
                    "subtype": "lexical_bait_no_template_keywords",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": _sha256_text(passage),
                    "pivot_query": query,
                    "required_evidence_anchors": [auth],
                })
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(plays, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    (out_dir / "c10_semantic_bait_24plays.json").write_bytes(raw)
    return plays


if __name__ == "__main__":
    p = build_semantic_bait_24plays()
    print(json.dumps({"n_plays": len(p), "n_roots": len({x["quad_id"] for x in p})}, indent=2))
