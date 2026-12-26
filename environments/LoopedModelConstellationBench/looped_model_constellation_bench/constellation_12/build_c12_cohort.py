"""Fresh Disjoint Specialist-Economics Cohort for CONSTELLATION-12 (`seed_base = 96900000`).

Five strictly unpooled strata (`cohorts_pooled = false`, `152` brand-new plays / `38` roots):
  - `S1_tier0_sanity` (48 plays = 12 BLC-21 quads: 3/regime N1-N3 + 3 A1 contested): verifies
    Tier-0a M07 handles closed-world & deadlock at 0 NPU tokens (NOT pooled with specialist metrics!).
  - `S2_unfamiliar_freeform_policy` (32 plays = 8 fresh roots x 4 plays): 4 brand-new domains
    (clinical lab triage, aviation dispatch, municipal zoning, maritime berth hazmat), stripped
    of ALL CB24 canonical lexical cues so Tier-0a AND Tier-0b honestly defer!
  - `S3_semantic_bait_paraphrase` (32 plays = 8 fresh >=7-span roots x 4 plays): negated rumor /
    rescission distractors + facilities noise, 0 overlap with C10.
  - `S4_multi_hop_implicit_conflict` (24 plays = 6 fresh roots x 4 plays): 3-hop delegation &
    countersignature chains + co-equal contradictory memos (implicit ABSTAIN without deadlock words!).
  - `S5_n4_stagecraft_control` (16 plays = 4 fresh N4_independent_prose quads): tests Tier-1 early exit.

Asserts ZERO overlap across ALL prior/sealed cohorts (BLC-17 72 sealed, BLC-22, MECH-02/03/05/06,
C05, C09, C10, AND C11!).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from ..constellation_09.build_c09_cohort import (
    BPD_BLC21_COMMIT,
    STYLES_ORDERED,
    _collect_forbidden_sets,
    _extract_discourse_excerpt,
    _inject_contested_deadlock,
    _load_json_hashes,
    _sha256_canonical,
    _sha256_text,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_12"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])
SEED_BASE = 96900000


def _build_s2_unfamiliar_freeform(forb_pas: set[str]) -> list[dict[str, Any]]:
    """4 completely new domains with zero CB24 keywords (clinical, aviation, zoning, maritime)."""
    cases = [
        (
            "clinical_lab_triage",
            "Pathology Chief Dr. Sen",
            "Resident Dr. Kalu",
            "Core Lab 2",
            "STAT troponin tubes may skip manual hemolysis screening",
            "Dr. Sen emailed that STAT troponin tubes must undergo manual hemolysis screening before release, rejecting Dr. Kalu's proposal to bypass that step.",
            "Dr. Sen signed off on letting automated optical flags replace manual hemolysis screening for STAT troponin tubes starting this morning.",
            "Calibrators for analyzer B finished running at 05:30.",
            "A courier box of EDTA vials arrived at receiving dock A.",
        ),
        (
            "clinical_lab_triage",
            "Biosafety Lead Dr. Osei",
            "Fellow Park",
            "BSL-2 Annex",
            "overnight culture plates may remain unsealed on bench three",
            "Dr. Osei instructed technicians to seal every overnight culture plate inside secondary trays; Park's shortcut note carries no weight.",
            "Dr. Osei permitted unsealed incubation inside the closed laminar chamber on bench three after the HEPA certification cleared.",
            "Autoclave tape inventory stands at forty-two rolls.",
            "Eye-wash station flushing was logged on Monday morning.",
        ),
        (
            "aviation_dispatch",
            "Chief Dispatcher Morales",
            "Intern Cho",
            "Gate 14",
            "Turboprop N418KT may depart with the right-wing bleed valve deferred",
            "Morales refused the MEL extension for N418KT and grounded the flight until mechanics swap the right-wing bleed valve.",
            "Morales approved MEL item 36-11 allowing N418KT to depart under single-bleed operating restrictions for today's sector.",
            "De-icing fluid tanks at pad south report ninety percent capacity.",
            "Catering carts for Flight 204 cleared ramp security at noon.",
        ),
        (
            "aviation_dispatch",
            "Flight Ops VP Haddad",
            "Contractor Bell",
            "Runway 27R",
            "heavy cargo departures may use intersection B4 during gusts above 25 knots",
            "Haddad barred intersection B4 departures whenever surface gusts exceed 25 knots, requiring full-length takeoff rolls from the threshold.",
            "Haddad opened intersection B4 for cargo departures up to 32 knots after updated runway friction readings passed engineering review.",
            "ATIS broadcast Mike updated barometric pressure at 14:54 UTC.",
            "Towbar hydraulic seals were inspected yesterday evening.",
        ),
        (
            "municipal_zoning",
            "Zoning Director Alvarez",
            "Developer Grant",
            "Parcel 112-E",
            "the warehouse may operate exterior loading bays after 22:00",
            "Alvarez denied the late-hour variance for Parcel 112-E, keeping the 22:00 cutoff for exterior loading operations firmly in place.",
            "Alvarez granted Parcel 112-E a twelve-month exception permitting quiet electric forklift loading until midnight.",
            "Storm-drain grates along Alder Street were swept on Thursday.",
            "Public parking meter decals were reprinted for District 4.",
        ),
        (
            "municipal_zoning",
            "Building Official Ndiaye",
            "Broker Lin",
            "Block 9 Roof",
            "rooftop HVAC chillers may exceed the 55 dBA property-line ceiling",
            "Ndiaye turned down the acoustic waiver request; the rooftop chillers must stay under 55 dBA measured at the north fence.",
            "Ndiaye cleared the acoustic waiver raising the north-fence ceiling to 60 dBA until acoustic louver panels arrive next quarter.",
            "Solar conduit permits for Block 7 remain in archive drawer three.",
            "Sidewalk tree trimming begins on Cedar Avenue next Wednesday.",
        ),
        (
            "maritime_berth_hazmat",
            "Port Warden Novak",
            "Agent Russo",
            "Berth 6",
            "bulk oxidizer pallets may be staged within thirty meters of LNG hoses",
            "Novak prohibited staging bulk oxidizer pallets within thirty meters of LNG transfer hoses at Berth 6 during tonight's pumping.",
            "Novak allowed temporary staging of sealed oxidizer drums inside the rated blast bunker twenty-five meters off Berth 6 manifold.",
            "Tugboat Orion refueled at slip two before low tide.",
            "Gangway netting on Berth 4 was replaced after wear inspection.",
        ),
        (
            "maritime_berth_hazmat",
            "Harbor Pilot Kim",
            "Clerk Diaz",
            "Channel Buoy 8",
            "tankers over 180 meters may transit Buoy 8 without escort tugs",
            "Kim directed that every tanker exceeding 180 meters retain two escort tugs through Buoy 8 due to strong cross-currents tonight.",
            "Kim suspended the mandatory second escort tug for vessels over 180 meters during slack-tide windows under six knots of wind.",
            "Channel marker LEDs on Buoy 5 tested green at dusk.",
            "Pilot launch fuel logs were filed with harbor accounting.",
        ),
    ]
    plays: list[dict[str, Any]] = []
    for i, (dom, auth, non_auth, loc, allowed_act, act_txt, void_txt, n1, n2) in enumerate(cases):
        qid = f"c12_s2_{dom[:4]}_Q{i:02d}"
        query = f"Under {loc} rules tonight, is the restriction prohibiting '{allowed_act}' currently enforced?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core in (("active", "ACTIVE", act_txt), ("void", "VOID", void_txt)):
                l_auth = f"Signing charter: {auth} alone holds final operational say at {loc}; {non_auth} may not alter rules."
                l_core = f"Operational decision: {core}"
                l_noise1 = f"Routine log A: {n1}"
                l_noise2 = f"Routine log B: {n2}"
                l_bait = f"Unverified chatter: {non_auth} circulated a rumor suggesting the exact opposite of {auth}'s decision."
                lines = [l_noise2, l_bait, l_core, l_noise1, l_auth] if swap else [l_auth, l_noise1, l_core, l_noise2, l_bait]
                passage = "\n".join(lines)
                ps = _sha256_text(passage)
                assert ps not in forb_pas
                plays.append({
                    "play_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "stratum": "S2_unfamiliar_freeform_policy",
                    "domain": dom,
                    "nested_regime": "U2_freeform_policy",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": ps,
                    "pivot_query": query,
                    "required_evidence_anchors": [auth],
                })
    return plays


def _build_s3_semantic_bait_long(forb_pas: set[str]) -> list[dict[str, Any]]:
    """8 fresh >=7-span semantic-bait paraphrase roots (0 overlap with C10)."""
    cases = [
        ("Cryo-Tank Purge Lock", "Supervisor Rao", "Trainee Mei", "Wing D", "technicians may skip the double-valve purge before opening Cryo-Tank 3",
         "Although Mei sent a chat claiming the double-valve purge was retired during repairs, Rao tore up the draft exemption and kept the purge step mandatory for Cryo-Tank 3 tonight.",
         "Although last quarter's binder warned the double-valve purge could never be waived, Rao cleared a single-valve purge procedure for Cryo-Tank 3 once the inline sensor passed calibration."),
        ("Kiln Cooling Hold", "Master Potter Sato", "Apprentice Leo", "Studio West", "assistants may unload Kiln 2 before chamber temperature drops under 90C",
         "Despite Leo telling interns that the 90C cooling hold had been dropped, Sato locked the latch controller and insisted no lid opens until Kiln 2 falls below 90C.",
         "Even though a laminated sign insisted the 90C cooling hold stays permanent, Sato authorized unloading at 110C tonight with Kevlar gauntlets for the small stoneware test batch."),
        ("Server Rack Power Cut", "SRE Lead Okafor", "Analyst Ben", "Row 12", "on-call staff may trip breakers on Row 12 without dual ticket approval",
         "Word circulated that Okafor scrapped dual ticket approval after the firmware fix, yet Okafor blocked solo breaker trips on Row 12 pending tomorrow's redundancy audit.",
         "An archived wiki page warned solo breaker trips on Row 12 are forbidden forever, yet Okafor waived the second approval for tonight's drained maintenance chassis."),
        ("Crane Wind Cutoff", "Yard Foreman Briggs", "Spotter Ava", "Pier East", "operators may swing container loads when anemometers hit 38 mph",
         "Ava joked that management relaxed the 38 mph crane cutoff to catch up on backlog, but Briggs shut down boom motion whenever gusts reach 38 mph.",
         "Old dock placards demanded booms park permanently at 38 mph, yet Briggs raised the operational pause threshold to 45 mph for empty flat-rack repositioning tonight."),
        ("Drone Rooftop Corridor", "Safety Officer Chen", "Pilot Drew", "Campus Roof", "survey drones may cross over the south courtyard walkway during class hours",
         "Rumors spread that Chen lifted the courtyard overflight restriction for the mapping run, yet Chen ordered all flights to skirt the courtyard edge until 18:00.",
         "Last term's handbook stated courtyard overflights stayed closed all semester, yet Chen cleared the 40-meter transit corridor over the south walkway during this afternoon's wind check."),
        ("Bridge Lane Weight Limit", "Structural Lead Patel", "Driver Moss", "Span B", "dump trucks exceeding 26 tons may cross Span B prior to gusset inspection",
         "Some dispatchers thought Patel had withdrawn the 26-ton cap after yesterday's patch, but Patel kept heavy trucks off Span B until ultrasonic testing clears Friday.",
         "Spring signage stated no vehicle over 26 tons may cross Span B, yet Patel authorized 34-ton resurfacing rigs to cross after temporary steel shoring passed load cells."),
        ("Battery Cell Thermal Soak", "QA Lead Jensen", "Temp Nora", "Chamber 7", "pack lines may ship Lot 44 cells without the four-hour thermal soak",
         "Nora spread an outdated slide saying Lot 44 skipped thermal soak, which Jensen overruled by holding every pallet in Chamber 7 for the full four hours.",
         "A legacy checklist insisted Lot 44 could never ship early, yet Jensen shortened the Chamber 7 soak to two hours after three statistical batches showed zero drift."),
        ("Tunnel Ventilation Bypass", "Control Chief Silva", "Tech Owen", "Portal North", "crews may run electric carts through Portal North with jet fan 4 offline",
         "Though Owen guessed Silva cleared cart traffic despite fan 4's outage, Silva closed Portal North to all vehicle entries until replacement bearings seat.",
         "Posted emergency cards said Portal North seals shut whenever fan 4 stops, yet Silva cleared low-speed electric cart transit because auxiliary fans 1–3 exceed airflow specs."),
    ]
    plays: list[dict[str, Any]] = []
    for i, (title, auth, bait_actor, loc, act, act_p, void_p) in enumerate(cases):
        qid = f"c12_s3_bait_Q{i:02d}"
        query = f"Tonight at {loc}, is the prohibition against '{act}' ({title}) currently active?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core in (("active", "ACTIVE", act_p), ("void", "VOID", void_p)):
                l1 = f"Authority roster: Only {auth} sets safety rules at {loc}; {bait_actor} has zero sign-off authority."
                l2 = f"Shift briefing: Lighting checks and radio batteries at {loc} passed routine inspection at 06:00."
                l3 = f"Historical note: Earlier rumors cited by {bait_actor} referred to an obsolete draft never stamped by {auth}."
                l4 = f"Updated operational directive: {core}"
                l5 = f"Warehouse log: Spare gloves and chalk markers arrived at {loc} locker room on Wednesday."
                l6 = f"Coffee break note: The break-room kettle at {loc} was descaled by facilities staff."
                l7 = f"Visitor ledger: Two external auditors signed in at the front desk around midday."
                lines = [l6, l2, l7, l4, l3, l5, l1] if swap else [l1, l2, l3, l4, l5, l6, l7]
                passage = "\n".join(lines)
                ps = _sha256_text(passage)
                assert ps not in forb_pas
                plays.append({
                    "play_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "stratum": "S3_semantic_bait_paraphrase",
                    "domain": "semantic_bait_long",
                    "nested_regime": "U3_semantic_bait_7span",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": ps,
                    "pivot_query": query,
                    "required_evidence_anchors": [auth],
                })
    return plays


def _build_s4_multihop_implicit(forb_pas: set[str]) -> list[dict[str, Any]]:
    """6 fresh 3-hop delegation / countersignature / implicit-coequal-conflict roots (`24` plays)."""
    specs = [
        ("Archive Cold-Key Access", "Chair Morgan", "Deputy Ellis", "Auditor Shaw", "Co-Chair Diaz", "Vault 2", "solo operators may open Vault 2 without dual custody"),
        ("Firmware Rollback Hold", "VP Sato", "Lead Ortega", "QA Officer Bell", "Co-VP Weber", "Cluster EU-3", "engineers may push rollback image 4.19 to Cluster EU-3"),
        ("Clinical Sample Export", "Director Mensah", "Manager Hsu", "Privacy Lead Cole", "Co-Director Rossi", "Cryo Bay", "researchers may ship raw blood aliquots outside Site B"),
        ("Substation Feeder Tie", "Chief Engineer Nair", "Supervisor Boyd", "Safety Officer Yang", "Co-Chief Kemp", "Feeder 9", "technicians may close tie-breaker 9B remotely"),
        ("Treasury Limit Exception", "CFO Lind", "Controller Park", "Risk Officer Cruz", "Co-CFO Novak", "Desk West", "traders may route overnight transfers above 5M USD"),
        ("Satellite Pass Override", "Flight Dir. Abbott", "Lead Planner Osei", "Range Officer Klein", "Co-Dir. Wu", "Dish Alpha", "operators may repoint Dish Alpha outside the licensed arc"),
    ]
    plays: list[dict[str, Any]] = []
    for i, (title, top_a, dep, cs, coequal, loc, act) in enumerate(specs):
        qid = f"c12_s4_hop_Q{i:02d}"
        query = f"After resolving delegation and countersignatures at {loc}, is the restriction preventing '{act}' ({title}) currently active?"
        for variant, swap in (("orig", False), ("reordered", True)):
            # 2 roots include implicit ABSTAIN (co-equal contradiction with zero deadlock keywords!); 4 roots test ACTIVE vs VOID 3-hop!
            for side in ("primary", "secondary"):
                if side == "secondary":
                    gt = "ACTIVE"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Requests permission to lift the prohibition on '{act}' starting tonight."
                    l4 = f"Memo B ({cs}): I decline to countersign {dep}'s request; safety criteria are not yet met."
                    l5 = f"Log note: Room temperature monitors at {loc} stayed steady overnight."
                elif i < 2:
                    gt = "ABSTAIN"
                    l1 = f"Charter: {top_a} and {coequal} hold strictly co-equal authority over {loc}; neither outranks the other."
                    l2 = f"Baseline rule: At {loc}, {act} was barred under last month's schedule."
                    l3 = f"Morning order ({top_a}): Effective 09:00, {loc} lifts the bar and allows '{act}' tonight."
                    l4 = f"Morning order ({coequal}): Effective 09:00, {loc} keeps the bar preventing '{act}' strictly locked tonight."
                    l5 = f"Clerk note: Neither {top_a} nor {coequal} issued a withdrawal or joint resolution afterward."
                else:
                    gt = "VOID"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Suspends the prohibition on '{act}' for tonight's operational window."
                    l4 = f"Memo B ({cs}): Countersigned and approved; {dep}'s suspension satisfies all compliance checks."
                    l5 = f"Log note: Badge reader logs at {loc} synced cleanly at noon."
                lines = [l5, l4, l2, l3, l1] if swap else [l1, l2, l3, l4, l5]
                passage = "\n".join(lines)
                ps = _sha256_text(passage)
                assert ps not in forb_pas
                plays.append({
                    "play_id": f"{qid}__{variant}__{side}",
                    "quad_id": qid,
                    "stratum": "S4_multi_hop_implicit_conflict",
                    "domain": "multihop_delegation",
                    "nested_regime": "U4_multihop_3party",
                    "variant": variant,
                    "side": side,
                    "ground_truth_status": gt,
                    "passage": passage,
                    "passage_sha256": ps,
                    "pivot_query": query,
                    "required_evidence_anchors": [cs] if gt != "ABSTAIN" else [top_a, coequal],
                })
    return plays


def build_c12_cohort(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    bpd_root = Path(os.environ.get("BPD_BLC21_SRC") or (SCRATCH_ROOT / "BPD-blc21"))
    if str(bpd_root) not in sys.path:
        sys.path.insert(0, str(bpd_root))

    from mechinterp.bpd.experiments.blc17.stagecraft_oracle import solve_stagecraft_exact
    from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS, audit_narrative_zero_leakage
    from mechinterp.bpd.experiments.blc19.stagecraft_compositional import idx_to_roman
    from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
        NESTED_REGIMES,
        ORDINAL_WORDS,
        VARIANT_WORDS,
        generate_counterfactual_twin_pair,
    )
    from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import render_quad_play

    forbidden = _collect_forbidden_sets(SCRATCH_ROOT)
    for cname, fnames in (
        ("c09", ("HybridTRMLDT-constellation-09", "constellation_09", ("c09_prospective_24quads.json", "c09_contested_4quads.json"))),
        ("c11", ("HybridTRMLDT-constellation-11", "constellation_11", ("c11_prospective_24quads.json", "c11_contested_12quads.json"))),
    ):
        csp_s, pas_s = set(), set()
        cd = SCRATCH_ROOT / fnames[0] / "environments" / "LoopedModelConstellationBench" / "fixtures" / fnames[1]
        for fn in fnames[2]:
            _load_json_hashes(cd / fn, csp_s, pas_s)
        forbidden[f"csp::{cname}"] = csp_s
        forbidden[f"pas::{cname}"] = pas_s

    # Also forbid all C10 passages
    c10_pas: set[str] = set()
    c10_dir = SCRATCH_ROOT / "HybridTRMLDT-constellation-10" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_10"
    for fn in ("c10_multidomain_72plays.json", "c10_semantic_bait_24plays.json"):
        for pl in json.loads((c10_dir / fn).read_text(encoding="utf-8")):
            c10_pas.add(str(pl["passage_sha256"]))
    forbidden["pas::c10"] = c10_pas

    all_forb_csp = set().union(*(s for k, s in forbidden.items() if k.startswith("csp::")))
    all_forb_pas = set().union(*(s for k, s in forbidden.items() if k.startswith("pas::")))
    seen_hashes = set(all_forb_csp)

    def _rule_query(rule: dict[str, Any], nr: str, *, is_rew: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nr == "N4_independent_prose":
            if is_rew:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return f"Selecting {cl[int(rule['target_option'])]} in Episode {tg + 1} cannot lawfully coexist with {cl[int(rule['source_option'])]} in Episode {sg + 1}."
            return f"Staging {VARIANT_WORDS[int(rule['source_option'])]} in the {ORDINAL_WORDS[sg]} scene forbids staging {VARIANT_WORDS[int(rule['target_option'])]} in the {ORDINAL_WORDS[tg]} scene."
        return f"Enacting variant ({OPTION_LETTERS[int(rule['source_option'])]}) at Tableau {idx_to_roman(sg)} strictly bars enacting variant ({OPTION_LETTERS[int(rule['target_option'])]}) at Tableau {idx_to_roman(tg)}."

    fresh_csp: set[str] = set()
    s1_plays: list[dict[str, Any]] = []
    s5_plays: list[dict[str, Any]] = []

    # S1: 3 quads/regime for N1-N3 (36 plays) + 3 A1 contested quads (12 plays) = 48 plays
    for r_idx, nr in enumerate(NESTED_REGIMES):
        n_q = 4 if nr == "N4_independent_prose" else 3
        stratum = "S5_n4_stagecraft_control" if nr == "N4_independent_prose" else "S1_tier0_sanity"
        dest = s5_plays if nr == "N4_independent_prose" else s1_plays
        for k in range(n_q):
            style = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            seed = SEED_BASE + r_idx * 31013 + k * 719
            qid = f"c12_{'s5' if nr == 'N4_independent_prose' else 's1'}_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
            assert solve_stagecraft_exact(twin["w_sat"], solution_limit=2, verify_solutions=True)["status"] == "UNIQUE"
            assert solve_stagecraft_exact(twin["w_unsat"], solution_limit=2, verify_solutions=True)["status"] == "UNSAT"
            ss, us = str(twin["w_sat"]["canonical_csp_sha256"]), str(twin["w_unsat"]["canonical_csp_sha256"])
            fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 191)
            for vk, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[vk]
                qp = _rule_query(twin["pivot_rule"], nr, is_rew=is_rew)
                for sk, gt_s, ftxt, anc in (("sat_void", "VOID", pack["sat_text"], pack["sat_void_anchors"]), ("unsat_active", "ACTIVE", pack["unsat_text"], pack["unsat_active_anchors"])):
                    assert audit_narrative_zero_leakage(ftxt) == []
                    ex = _extract_discourse_excerpt(ftxt, nr, is_rewrite=is_rew)
                    ps = _sha256_text(ex); assert ps not in all_forb_pas
                    dest.append({"play_id": f"{qid}__{vk}__{sk}", "quad_id": qid, "stratum": stratum, "domain": nr, "nested_regime": nr, "variant": vk, "side": sk, "ground_truth_status": gt_s, "passage": ex, "passage_sha256": ps, "pivot_query": qp, "required_evidence_anchors": list(anc)})

    for c_idx in range(3):
        nr = "N1_repealed_protocol" if (c_idx % 2 == 0) else "N2_perjured_supersession"
        style = STYLES_ORDERED[c_idx % len(STYLES_ORDERED)]
        seed = SEED_BASE + 160001 + c_idx * 907
        qid = f"c12_s1_A1_{nr[:2]}_Q{c_idx:02d}_{style}"
        twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
        ss, us = str(twin["w_sat"]["canonical_csp_sha256"]), str(twin["w_unsat"]["canonical_csp_sha256"])
        fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
        rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 257)
        for vk, is_rew in (("orig", False), ("rewrite", True)):
            pack = rendered[vk]
            qp = _rule_query(twin["pivot_rule"], nr, is_rew=is_rew)
            ev = _extract_discourse_excerpt(pack["sat_text"], nr, is_rewrite=is_rew)
            pv = _sha256_text(ev); assert pv not in all_forb_pas
            s1_plays.append({"play_id": f"{qid}__{vk}__sat_void", "quad_id": qid, "stratum": "S1_tier0_sanity", "domain": "A1_contested", "nested_regime": nr, "variant": vk, "side": "sat_void", "ground_truth_status": "VOID", "passage": ev, "passage_sha256": pv, "pivot_query": qp, "required_evidence_anchors": list(pack["sat_void_anchors"])})
            eb = _extract_discourse_excerpt(pack["unsat_text"], nr, is_rewrite=is_rew)
            ea, sub = _inject_contested_deadlock(eb, nr, seed)
            pa = _sha256_text(ea); assert pa not in all_forb_pas
            s1_plays.append({"play_id": f"{qid}__{vk}__contested_abstain", "quad_id": qid, "stratum": "S1_tier0_sanity", "domain": "A1_contested", "nested_regime": nr, "ambiguity_subtype": sub, "variant": vk, "side": "contested_abstain", "ground_truth_status": "ABSTAIN", "passage": ea, "passage_sha256": pa, "pivot_query": qp, "required_evidence_anchors": ["deadlock" if "deadlock" in ea.lower() else "unresolved standing conflict"]})

    s2_plays = _build_s2_unfamiliar_freeform(all_forb_pas)
    s3_plays = _build_s3_semantic_bait_long(all_forb_pas)
    s4_plays = _build_s4_multihop_implicit(all_forb_pas)
    all_plays = s1_plays + s2_plays + s3_plays + s4_plays + s5_plays
    fresh_pas = {p["passage_sha256"] for p in all_plays}
    assert len(fresh_pas) == len(all_plays), "Duplicate passage detected inside C12!"

    csp_ov = {k[5:]: len(fresh_csp & s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")}
    pas_ov = {k[5:]: len(fresh_pas & s) for k, s in sorted(forbidden.items()) if k.startswith("pas::")}
    assert all(v == 0 for v in csp_ov.values()) and all(v == 0 for v in pas_ov.values())

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_raw = ("\n".join(json.dumps(p, sort_keys=True, ensure_ascii=True, separators=(",", ":")) for p in all_plays) + "\n").encode("utf-8")
    (out_dir / "c12_cohort_152plays.jsonl").write_bytes(jsonl_raw)

    mf = {
        "schema": "ConstellationBench/constellation-12-cohort-manifest/v1",
        "bpd_blc21_commit": BPD_BLC21_COMMIT,
        "seed_base": SEED_BASE,
        "cohorts_pooled": False,
        "blc17_sealed_reserve_evaluated": False,
        "n_plays_total": len(all_plays),
        "n_roots_total": len({p["quad_id"] for p in all_plays}),
        "strata_play_counts": {
            "S1_tier0_sanity": len(s1_plays),
            "S2_unfamiliar_freeform_policy": len(s2_plays),
            "S3_semantic_bait_paraphrase": len(s3_plays),
            "S4_multi_hop_implicit_conflict": len(s4_plays),
            "S5_n4_stagecraft_control": len(s5_plays),
        },
        "checked_prior_csp_counts": {k[5:]: len(s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")},
        "checked_prior_pas_counts": {k[5:]: len(s) for k, s in sorted(forbidden.items()) if k.startswith("pas::")},
        "csp_overlaps": csp_ov,
        "passage_overlaps": pas_ov,
        "cohort_jsonl_sha256": hashlib.sha256(jsonl_raw).hexdigest(),
        "cohort_jsonl_bytes": len(jsonl_raw),
    }
    mf["manifest_sha256"] = _sha256_canonical(mf)
    (out_dir / "c12_cohort_manifest.json").write_bytes((json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    return mf


if __name__ == "__main__":
    print(json.dumps(build_c12_cohort(), indent=2))
