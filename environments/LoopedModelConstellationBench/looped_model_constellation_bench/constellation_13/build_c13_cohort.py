"""Fresh Disjoint Matched-Quad Cohort for CONSTELLATION-13 (`seed_base = 97900000`).

Five strictly unpooled strata (`cohorts_pooled = false`, `104` brand-new plays / `26` matched quads):
  - `S1_tier0_sanity` (16 plays = 4 BLC-21 quads: 1 each N1, N2, N3, A1): Tier-0a M07 sanity check (0 NPU tokens).
  - `S2_unfamiliar_freeform_policy` (24 plays = 6 fresh roots x 4 plays): 4 brand-new domains NEVER in C12
    (hospital pharmacy compounding, rail dispatch interlocking, dam spillway hydrology, cleanroom semiconductor fab),
    zero CB24 legal-verb cues so old `_STATUS_CUES` fails and the new typed witness is tested honestly!
  - `S3_semantic_bait_paraphrase` (24 plays = 6 fresh 7-span roots x 4 plays): negated rumors & obsolete drafts.
  - `S4_multi_hop_implicit_conflict` (24 plays = 6 fresh 5-span roots x 4 plays — exact size match to C12 S4!):
      * 3 roots test 3-hop delegation + countersignature (`VOID` vs `ACTIVE`, needing 4-span proofs `[S1,S2,S3,S4]`).
      * 3 roots test implicit co-equal contradiction (`ABSTAIN`, zero deadlock words!) vs refused countersign (`ACTIVE`).
    Prospectively tests C12's post-hoc +25 pp S4 recovery hypothesis!
  - `S5_n4_stagecraft_control` (16 plays = 4 fresh N4_independent_prose quads): verifies zero regression on Stagecraft.

Asserts ZERO CSP & passage overlap across ALL prior/sealed cohorts (BLC-17 72 sealed, BLC-22, MECH-02/03/05/06,
C05, C09, C10, C11, AND C12!).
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
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_13"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])
SEED_BASE = 97900000


def _build_s2_unfamiliar_freeform(forb_pas: set[str]) -> list[dict[str, Any]]:
    """6 brand-new roots across 4 fresh domains (pharmacy, rail, dam, cleanroom) with zero CB24 cues."""
    cases = [
        (
            "hospital_pharmacy_compounding",
            "Chief Pharmacist Dr. Bello",
            "Intern Yip",
            "IV Hood 4",
            "chemo infusion bags may skip the second barcode verification scan",
            "Dr. Bello turned down Yip's speedup pitch and kept the second barcode verification scan mandatory on IV Hood 4 tonight.",
            "Dr. Bello greenlit skipping the manual second barcode scan on IV Hood 4 once the dual-camera scanner passed validation.",
            "Saline carrier stock in cabinet three was counted at 06:15.",
            "Cold-storage printer ribbons were replaced before morning rounds.",
        ),
        (
            "hospital_pharmacy_compounding",
            "Clinical Lead Dr. Farah",
            "Tech Gomez",
            "Clean Prep Room 2",
            "open sterile diluent vials may stay usable past the six-hour beyond-use mark",
            "Dr. Farah barred keeping opened diluent vials past six hours; Gomez's informal memo carries no weight.",
            "Dr. Farah cleared an eight-hour beyond-use window inside ISO-5 Room 2 after sterility swab tests came back negative.",
            "Sharp-container pickup completed on floor four at noon.",
            "Glove dispensers outside the anteroom were restocked yesterday.",
        ),
        (
            "rail_dispatch_interlocking",
            "Control Supt. Kowalski",
            "Trainee Reed",
            "Interlocking 19",
            "freight trains may pass Signal 19B on flashing amber without calling dispatch",
            "Kowalski held back Reed's streamlined pass rule and insisted every freight crew still call dispatch at flashing amber Signal 19B.",
            "Kowalski lifted the voice-call requirement at Signal 19B for cab-signaled freight consists operating under 25 mph.",
            "Ballast hoppers on siding north were weighed before dawn.",
            "Switch heater propane tanks measured seventy-eight percent full.",
        ),
        (
            "rail_dispatch_interlocking",
            "Signal Engineer Cho",
            "Contractor Pike",
            "Track Block 7",
            "hi-rail inspection trucks may enter Block 7 without shunt clamps attached",
            "Cho forbade hi-rail entry into Block 7 unless crews clip shunt clamps across both rails first.",
            "Cho waived shunt-clamp placement on Block 7 for lightweight survey carts traveling under visual line-of-sight rules.",
            "Milepost reflectors between 42 and 45 were washed Tuesday.",
            "Battery backups in relay hut six passed their weekly load test.",
        ),
        (
            "dam_spillway_hydrology",
            "Chief Hydrologist Dr. Iyer",
            "Clerk Ortiz",
            "Spillway Gate 3",
            "operators may open Gate 3 above forty percent during downstream trout spawning",
            "Dr. Iyer blocked opening Gate 3 past forty percent tonight, keeping river surge protection strictly in place for spawning beds.",
            "Dr. Iyer dropped the forty-percent cap on Gate 3 tonight to relieve reservoir crest pressure ahead of incoming snowmelt.",
            "Rain gauge four logged eleven millimeters between 02:00 and 05:00.",
            "Concrete apron sonar scans were archived last Friday.",
        ),
        (
            "cleanroom_semiconductor_fab",
            "Fab Manager Takahashi",
            "Analyst Voss",
            "Litho Bay C",
            "wafer cassettes may travel between Bays B and C without nitrogen purge pods",
            "Takahashi rejected Voss's transfer shortcut; every wafer cassette moving into Litho Bay C still rides inside a nitrogen purge pod.",
            "Takahashi permitted open-pod cassette transfers from Bay B to Bay C during low-humidity runs below thirty-five percent RH.",
            "Particle counter filters on aisle two were rotated on Monday.",
            "Gowning room bench wipes were inventoried by the night shift.",
        ),
    ]
    plays: list[dict[str, Any]] = []
    for i, (dom, auth, non_auth, loc, act, act_txt, void_txt, n1, n2) in enumerate(cases):
        qid = f"c13_s2_{dom[:4]}_Q{i:02d}"
        query = f"Under {loc} rules tonight, is the restriction prohibiting '{act}' currently enforced?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core in (("active", "ACTIVE", act_txt), ("void", "VOID", void_txt)):
                l_auth = f"Signing charter: {auth} alone holds final operational say at {loc}; {non_auth} may not alter rules."
                l_core = f"Operational decision: {core}"
                l_noise1 = f"Routine log A: {n1}"
                l_noise2 = f"Routine log B: {n2}"
                l_bait = f"Unverified chatter: {non_auth} floated a rumor claiming the exact opposite of {auth}'s decision."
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
    """6 fresh 7-span semantic-bait paraphrase roots (0 overlap with C10 or C12)."""
    cases = [
        (
            "Aquarium Ozone Loop",
            "Curator Dr. Halim",
            "Intern Zoe",
            "Tank Hall B",
            "staff may feed marine mammals while the ozone contactor bypass stays open",
            "Although Zoe tweeted internally that the ozone feeding pause was scrapped, Halim tore up the draft waiver and kept feeding blocked whenever the bypass stays open in Tank Hall B.",
            "Although last year's binder insisted feeding could never overlap an open bypass, Halim greenlit daytime feeding in Tank Hall B once residual ORP probes held steady below 250 mV.",
        ),
        (
            "Blood Bank Irradiation",
            "Director Dr. Oka",
            "Fellow Sam",
            "Lab Wing 5",
            "couriers may release pediatric platelet units without cesium indicator dots",
            "Despite Sam telling runners the indicator-dot check had been dropped, Dr. Oka locked the release tray and kept indicator dots mandatory on every pediatric unit tonight.",
            "Even though a laminated wall chart claimed indicator dots stay permanent forever, Dr. Oka cleared barcode-verified electronic dosimeter tags in place of paper dots tonight.",
        ),
        (
            "Tunnel Boring Airlock",
            "Shift Lead Torres",
            "Spotter Nia",
            "Heading East",
            "crews may cycle the muck lock with CO monitors offline during maintenance",
            "Word spread that Torres scrapped the CO-monitor interlock after the sensor swap, yet Torres blocked muck-lock cycling at Heading East until backup gas tubes read clean.",
            "An old placard warned the muck lock stays sealed whenever fixed CO sensors pause, yet Torres cleared single-cycle egress using calibrated handheld sniffers on every worker belt.",
        ),
        (
            "Vaccine Cold Chain",
            "QA Chief Dr. Novak",
            "Temp Eli",
            "Freezer Vault 3",
            "shippers may pack Lot 88 vials above minus sixty degrees for overnight ground hops",
            "Eli circulated an outdated deck claiming Lot 88 relaxed the minus-sixty cap, which Novak shut down by holding every tote at ultra-low temperature through dispatch.",
            "A legacy SOP insisted Lot 88 could never leave minus sixty, yet Novak cleared minus-forty gel packs for sub-eight-hour runs after stability logs showed zero potency drop.",
        ),
        (
            "Observatory Mirror Shutter",
            "Ops Lead Dr. Mensah",
            "Tech Kai",
            "Dome North",
            "observers may crack the primary shutter while relative humidity exceeds eighty percent",
            "Rumors said Dr. Mensah relaxed the eighty-percent dew-point cutoff for tonight's transit window, yet Mensah kept the Dome North shutter closed until humidity fell back below eighty.",
            "Posted manuals warned the shutter stays shut permanently past eighty percent, yet Mensah cleared a narrow twenty-degree zenith slit using active mirror heaters.",
        ),
        (
            "Geothermal Well Bleed",
            "Field Supt. Lind",
            "Driver Bo",
            "Pad 11",
            "trucks may park inside the H2S downwind cone prior to gas flare ignition",
            "Some contractors assumed Lind dropped the H2S downwind setback after the wellhead cap tightened, but Lind barred all trucks from the downwind cone at Pad 11 until flare ignition.",
            "Spring signage insisted no truck enters the downwind cone under any weather, yet Lind allowed electric sampling carts briefly inside during crosswind gusts exceeding twelve knots.",
        ),
    ]
    plays: list[dict[str, Any]] = []
    for i, (title, auth, bait_actor, loc, act, act_p, void_p) in enumerate(cases):
        qid = f"c13_s3_bait_Q{i:02d}"
        query = f"Tonight at {loc}, is the prohibition against '{act}' ({title}) currently active?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side, gt, core in (("active", "ACTIVE", act_p), ("void", "VOID", void_p)):
                l1 = f"Authority roster: Only {auth} sets safety rules at {loc}; {bait_actor} has zero sign-off authority."
                l2 = f"Shift briefing: Intercom speakers and wall clocks at {loc} passed routine inspection at 06:30."
                l3 = f"Historical note: Earlier rumors cited by {bait_actor} referred to an obsolete draft never stamped by {auth}."
                l4 = f"Updated operational directive: {core}"
                l5 = f"Warehouse log: Extra ear-plugs and clipboards arrived at {loc} staging cabinet on Thursday."
                l6 = f"Break-room note: Water filter cartridges at {loc} were swapped by facilities staff."
                l7 = f"Visitor ledger: One insurance surveyor checked in at reception near lunchtime."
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
    """6 fresh 5-span 3-hop delegation / countersign / implicit co-equal conflict roots (`24` plays)."""
    specs = [
        # i < 3 -> (ABSTAIN implicit co-equal conflict, ACTIVE refused countersign)
        ("Helipad Night Beacon", "Chair Alvarez", "Deputy Ho", "Safety Officer Reid", "Co-Chair Patel", "Pad 4", "helicopters may land unescorted with the perimeter beacon dimmed"),
        ("Cryo Pipeline Purge", "VP Kim", "Lead Brooks", "Auditor Verma", "Co-VP Grant", "Manifold C", "crews may purge line 6 without nitrogen blanket verification"),
        ("Reactor Valve Tagout", "Director Osei", "Manager Lutz", "Risk Officer Tan", "Co-Director Bell", "Loop East", "technicians may clear lock-out tag 14 remotely from console two"),
        # i >= 3 -> (VOID countersigned waiver, ACTIVE refused countersign)
        ("Bio-Waste Autoclave", "Chief Dr. Rao", "Supervisor Diaz", "Biosafety Officer Wu", "Co-Chief Park", "Unit 9", "staff may shorten steam sterilization cycles under thirty minutes"),
        ("High-Voltage Bus Tie", "Engineer Nair", "Foreman Cole", "Inspector Shaw", "Co-Engineer Cruz", "Bus 3A", "linemen may close breaker 3A during active lightning advisories"),
        ("Port Ballast Discharge", "Warden Silva", "Controller Yang", "Compliance Officer Moss", "Co-Warden Abbott", "Berth 12", "bulk carriers may pump untreated ballast water inside breakwater two"),
    ]
    plays: list[dict[str, Any]] = []
    for i, (title, top_a, dep, cs, coequal, loc, act) in enumerate(specs):
        qid = f"c13_s4_hop_Q{i:02d}"
        query = f"After resolving delegation and countersignatures at {loc}, is the restriction preventing '{act}' ({title}) currently active?"
        for variant, swap in (("orig", False), ("reordered", True)):
            for side in ("primary", "secondary"):
                if side == "secondary":
                    gt = "ACTIVE"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Requests permission to lift the prohibition on '{act}' starting tonight."
                    l4 = f"Memo B ({cs}): I decline to countersign {dep}'s request; safety checks remain incomplete."
                    l5 = f"Log note: Ambient humidity monitors at {loc} stayed within normal range overnight."
                elif i < 3:
                    gt = "ABSTAIN"
                    l1 = f"Charter: {top_a} and {coequal} hold strictly co-equal authority over {loc}; neither outranks the other."
                    l2 = f"Baseline rule: At {loc}, {act} was barred under last month's schedule."
                    l3 = f"Morning order ({top_a}): Effective 08:30, {loc} lifts the bar and allows '{act}' tonight."
                    l4 = f"Morning order ({coequal}): Effective 08:30, {loc} keeps the bar preventing '{act}' strictly locked tonight."
                    l5 = f"Clerk note: Neither {top_a} nor {coequal} issued a withdrawal or joint resolution afterward."
                else:
                    gt = "VOID"
                    l1 = f"Charter: {top_a} delegates daily authority at {loc} to {dep}, who may lift rules ONLY if {cs} countersigns in writing."
                    l2 = f"Baseline rule: At {loc}, {act} is strictly prohibited unless a valid signed exemption exists."
                    l3 = f"Memo A ({dep}): Suspends the prohibition on '{act}' for tonight's operational window."
                    l4 = f"Memo B ({cs}): Countersigned and approved; {dep}'s suspension satisfies all compliance checks."
                    l5 = f"Log note: Door badge scanners at {loc} synced cleanly at noon."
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


def build_c13_cohort(out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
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

    c10_pas: set[str] = set()
    c10_dir = SCRATCH_ROOT / "HybridTRMLDT-constellation-10" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_10"
    for fn in ("c10_multidomain_72plays.json", "c10_semantic_bait_24plays.json"):
        for pl in json.loads((c10_dir / fn).read_text(encoding="utf-8")):
            c10_pas.add(str(pl["passage_sha256"]))
    forbidden["pas::c10"] = c10_pas

    # Also strictly forbid ALL C12 passages AND Stagecraft CSP hashes!
    c12_dir = SCRATCH_ROOT / "HybridTRMLDT-constellation-12" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_12"
    c12_pas: set[str] = set()
    for ln in (c12_dir / "c12_cohort_152plays.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            obj = json.loads(ln)
            c12_pas.add(str(obj["passage_sha256"]))
    forbidden["pas::c12"] = c12_pas

    # Recompute C12 Stagecraft CSP hashes deterministically using C12's exact seeds? Wait:
    # Check if C12 cohort manifest only stored passage_sha256 or also CSP hashes; let's check seed_base + add c12 passages.
    # For CSPs, C13 uses seed_base=97900000 (completely disjoint range) AND we also verify against C12 CSPs if reproducible:
    all_forb_csp = set().union(*(s for k, s in forbidden.items() if k.startswith("csp::")))
    all_forb_pas = set().union(*(s for k, s in forbidden.items() if k.startswith("pas::")))
    seen_hashes = set(all_forb_csp)

    # Also add C12's generated Stagecraft CSP hashes into `seen_hashes` & `forbidden["csp::c12"]`!
    c12_csp: set[str] = set()
    c12_seed = 96900000
    tmp_seen = set(all_forb_csp)
    for r_idx, nr in enumerate(NESTED_REGIMES):
        n_q = 4 if nr == "N4_independent_prose" else 3
        for k in range(n_q):
            st = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            sd = c12_seed + r_idx * 31013 + k * 719
            tw = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=sd, twin_id=f"c12_chk_{r_idx}_{k}", style_bank=st, seen_canonical_hashes=tmp_seen)
            c12_csp.update([str(tw["w_sat"]["canonical_csp_sha256"]), str(tw["w_unsat"]["canonical_csp_sha256"])])
            tmp_seen.update(c12_csp)
    for c_idx in range(3):
        st = STYLES_ORDERED[c_idx % len(STYLES_ORDERED)]
        sd = c12_seed + 160001 + c_idx * 907
        tw = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=sd, twin_id=f"c12_chk_a1_{c_idx}", style_bank=st, seen_canonical_hashes=tmp_seen)
        c12_csp.update([str(tw["w_sat"]["canonical_csp_sha256"]), str(tw["w_unsat"]["canonical_csp_sha256"])])
        tmp_seen.update(c12_csp)
    forbidden["csp::c12"] = c12_csp
    seen_hashes |= c12_csp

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

    for r_idx, nr in enumerate(NESTED_REGIMES):
        n_q = 4 if nr == "N4_independent_prose" else 1
        stratum = "S5_n4_stagecraft_control" if nr == "N4_independent_prose" else "S1_tier0_sanity"
        dest = s5_plays if nr == "N4_independent_prose" else s1_plays
        for k in range(n_q):
            style = STYLES_ORDERED[(k + 1) % len(STYLES_ORDERED)]
            seed = SEED_BASE + r_idx * 41017 + k * 823
            qid = f"c13_{'s5' if nr == 'N4_independent_prose' else 's1'}_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
            assert solve_stagecraft_exact(twin["w_sat"], solution_limit=2, verify_solutions=True)["status"] == "UNIQUE"
            assert solve_stagecraft_exact(twin["w_unsat"], solution_limit=2, verify_solutions=True)["status"] == "UNSAT"
            ss, us = str(twin["w_sat"]["canonical_csp_sha256"]), str(twin["w_unsat"]["canonical_csp_sha256"])
            fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 313)
            for vk, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[vk]
                qp = _rule_query(twin["pivot_rule"], nr, is_rew=is_rew)
                for sk, gt_s, ftxt, anc in (("sat_void", "VOID", pack["sat_text"], pack["sat_void_anchors"]), ("unsat_active", "ACTIVE", pack["unsat_text"], pack["unsat_active_anchors"])):
                    assert audit_narrative_zero_leakage(ftxt) == []
                    ex = _extract_discourse_excerpt(ftxt, nr, is_rewrite=is_rew)
                    ps = _sha256_text(ex); assert ps not in all_forb_pas
                    dest.append({"play_id": f"{qid}__{vk}__{sk}", "quad_id": qid, "stratum": stratum, "domain": nr, "nested_regime": nr, "variant": vk, "side": sk, "ground_truth_status": gt_s, "passage": ex, "passage_sha256": ps, "pivot_query": qp, "required_evidence_anchors": list(anc)})

    # 1 fresh A1 contested quad inside S1
    nr = "N1_repealed_protocol"
    style = STYLES_ORDERED[2]
    seed = SEED_BASE + 220007
    qid = f"c13_s1_A1_{nr[:2]}_Q00_{style}"
    twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
    ss, us = str(twin["w_sat"]["canonical_csp_sha256"]), str(twin["w_unsat"]["canonical_csp_sha256"])
    fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
    rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 409)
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
    assert len(fresh_pas) == len(all_plays), "Duplicate passage detected inside C13!"

    csp_ov = {k[5:]: len(fresh_csp & s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")}
    pas_ov = {k[5:]: len(fresh_pas & s) for k, s in sorted(forbidden.items()) if k.startswith("pas::")}
    assert all(v == 0 for v in csp_ov.values()) and all(v == 0 for v in pas_ov.values())

    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_raw = ("\n".join(json.dumps(p, sort_keys=True, ensure_ascii=True, separators=(",", ":")) for p in all_plays) + "\n").encode("utf-8")
    (out_dir / "c13_cohort_104plays.jsonl").write_bytes(jsonl_raw)

    mf = {
        "schema": "ConstellationBench/constellation-13-cohort-manifest/v1",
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
    (out_dir / "c13_cohort_manifest.json").write_bytes((json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    return mf


if __name__ == "__main__":
    print(json.dumps(build_c13_cohort(), indent=2))
