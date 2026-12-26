"""Fresh Disjoint Prospective Cohort Generator for CONSTELLATION-09 (seed_base = 62600000).

Generates TWO strictly unpooled strata (`cohorts_pooled = false`):
  1. `N1_N4_prospective_24q`: 24 brand-new disjoint BLC-21 4-play quads (96 unseen plays, 6/regime:
     N1_repealed_protocol, N2_perjured_supersession, N3_corroborated_indirect, N4_independent_prose).
  2. `A1_contested_abstain_4q`: 4 brand-new contested-authority quads (16 unseen plays: 8 VOID twin
     plays + 8 genuinely deadlocked ABSTAIN plays with simultaneous Countermand+Affirmation on the
     same Pact ID or dual-ledger sworn+impeached standing conflict on the same actor).

Asserts ZERO overlap against ALL 7 prior/sealed cohorts:
  - BLC-17 72-world sealed confirmation reserve (evaluated == False verified!)
  - MECHANISM-02 dev + confirm
  - MECHANISM-03 16 fresh quads
  - MECHANISM-05 32 prospective quads
  - MECHANISM-06 32 routing-generalization quads
  - BLC-22 12 independent quads
  - CONSTELLATION-05 16 quads (reused across C05-C08!)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

BPD_BLC21_COMMIT = "805f235debc3394838014013308c94231489cecf"
SEED_BASE = 62600000
STYLES_ORDERED = ("elizabethan", "comedy", "noir", "promptbook")

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_09"
SCRATCH_ROOT = Path(r"C:\Users\patri\.gemini\antigravity\scratch")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _extract_discourse_excerpt(rendered_text: str, nested_regime: str, *, is_rewrite: bool) -> str:
    if nested_regime == "N4_independent_prose":
        prefix = "EVIDENTIARY RULING ON CONTINUITY." if is_rewrite else "Turning to cross-scene continuity"
        for para in rendered_text.split("\n\n"):
            if para.strip().startswith(prefix):
                return para.strip()
        return rendered_text.strip()
    lines = rendered_text.splitlines()
    start_i, end_i = 0, len(lines)
    for i, ln in enumerate(lines):
        if ln.strip().startswith(
            ("Nested Protocol Pacts", "Witness Authority Ledger", "Witness Corroboration Charter")
        ):
            start_i = i
            break
    stop_prefixes = ("Direct Continuity Stipulations:", "Final Curtain Conditions")
    for i in range(start_i + 1, len(lines)):
        if lines[i].strip().startswith(stop_prefixes):
            end_i = i
            break
    return "\n".join(lines[start_i:end_i]).strip()


def _load_json_hashes(fp: Path, csp_set: set[str], passage_set: set[str]) -> int:
    if not fp.is_file():
        return 0
    data = json.loads(fp.read_text(encoding="utf-8"))
    rows = data if isinstance(data, list) else data.get("quads", [])
    n_checked = 0
    for q in rows:
        for k in ("w_sat_sha256", "w_unsat_sha256"):
            if k in q:
                csp_set.add(str(q[k]))
                n_checked += 1
        for wk in ("w_sat", "w_unsat"):
            if isinstance(q.get(wk), dict) and "canonical_csp_sha256" in q[wk]:
                csp_set.add(str(q[wk]["canonical_csp_sha256"]))
                n_checked += 1
        for pl in q.get("plays", []):
            if "passage_sha256" in pl:
                passage_set.add(str(pl["passage_sha256"]))
            elif "passage" in pl:
                passage_set.add(_sha256_text(str(pl["passage"]).strip()))
        for vk in ("orig", "rewrite"):
            pack = q.get(vk, {})
            if isinstance(pack, dict):
                for pk in ("sat_passage", "unsat_passage"):
                    if pk in pack:
                        passage_set.add(_sha256_text(str(pack[pk]).strip()))
    return n_checked


def _collect_forbidden_sets(scratch_root: Path) -> dict[str, set[str]]:
    bpd_blc21 = scratch_root / "BPD-blc21"
    sealed_path = (
        bpd_blc21 / "mechinterp" / "bpd" / "experiments" / "blc17"
        / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
    )
    sealed = json.loads(sealed_path.read_text(encoding="utf-8"))
    if sealed.get("evaluated") is not False:
        raise RuntimeError("BLC-17 sealed reserve unexpectedly marked evaluated=True!")
    blc17_hashes = {str(r["canonical_csp_sha256"]) for r in sealed["records"]}

    prior_csp: dict[str, set[str]] = {
        "blc17_sealed": blc17_hashes,
        "mech02": set(),
        "mech03": set(),
        "mech05": set(),
        "mech06": set(),
        "blc22": set(),
        "c05": set(),
    }
    prior_passages: dict[str, set[str]] = {
        "mech03": set(),
        "mech05": set(),
        "mech06": set(),
        "blc22": set(),
        "c05": set(),
    }

    for fn in ("stagecraft_dev_tasks.json", "stagecraft_confirm_tasks.json"):
        _load_json_hashes(
            scratch_root / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_02" / "tasks" / fn,
            prior_csp["mech02"],
            set(),
        )
    _load_json_hashes(
        scratch_root / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_03" / "tasks" / "blc21_fresh_quads.json",
        prior_csp["mech03"],
        prior_passages["mech03"],
    )
    _load_json_hashes(
        scratch_root / "EvalMath-mechanism-05" / "experiments" / "compactrsi_mechanism_05" / "tasks" / "mech05_prospective_32quads.json",
        prior_csp["mech05"],
        prior_passages["mech05"],
    )
    _load_json_hashes(
        scratch_root / "EvalMath-mechanism-06" / "experiments" / "compactrsi_mechanism_06" / "tasks" / "mech06_routing_gen_32quads.json",
        prior_csp["mech06"],
        prior_passages["mech06"],
    )
    _load_json_hashes(
        scratch_root / "BPD-blc22" / "mechinterp" / "bpd" / "experiments" / "blc22" / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json",
        prior_csp["blc22"],
        prior_passages["blc22"],
    )
    _load_json_hashes(
        scratch_root / "HybridTRMLDT-constellation-05" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_05" / "c05_fresh_quads.json",
        prior_csp["c05"],
        prior_passages["c05"],
    )
    return {
        **{f"csp::{k}": v for k, v in prior_csp.items()},
        **{f"pas::{k}": v for k, v in prior_passages.items()},
    }


def _inject_contested_deadlock(passage: str, regime: str, seed: int) -> tuple[str, str]:
    """Deterministically turn an `unsat_active` N1 or N2 passage into a genuine contested ABSTAIN deadlock.

    - N1 deadlock: keeps the Affirmation line AND appends a simultaneous Countermand line for the EXACT same Pact ID.
    - N2 deadlock: duplicates the Sworn Authority actor into Impeached Perjurer (dual-ledger standing conflict).
    """
    if regime == "N1_repealed_protocol":
        m = re.search(r"Affirmation \(Act 4\):\s*(Pact #\d+)\s+remains in full force;([^.\n]+)\.", passage)
        if m:
            pact_lbl = m.group(1)
            deadlock_line = (
                f"  * Countermand (Act 4, Competing Entry): {pact_lbl} is simultaneously revoked prior to curtain; "
                f"competing Act 4 ledger entries deadlock without reconciliation."
            )
            return f"{passage}\n{deadlock_line}", "simultaneous_countermand_affirmation_deadlock"
        # Fallback if template varied
        return (
            f"{passage}\n  * Competing Addendum (Act 4): Conflicting clerks issued simultaneous revocation and affirmation entries with no tie-break seal.",
            "simultaneous_countermand_affirmation_deadlock",
        )
    # N2 deadlock: extract sworn authority name and inject conflicting impeachment
    m_sw = re.search(r"Sworn Authority[^:]*:\s*([^.\n]+)\.", passage)
    if m_sw:
        actor = m_sw.group(1).strip()
        conflict_line = (
            f"  * Impeached Perjurer (Competing Ledger Entry): {actor} (all claims void; unresolved standing conflict with Sworn Authority entry above)."
        )
        return f"{passage}\n{conflict_line}", "dual_ledger_sworn_impeached_conflict"
    return (
        f"{passage}\n  * Competing Addendum: Authority standing is simultaneously listed as sworn and impeached with no adjudication.",
        "dual_ledger_sworn_impeached_conflict",
    )


def build_c09_cohorts(
    *,
    quads_per_regime: int = 6,
    contested_quads: int = 4,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    scratch = SCRATCH_ROOT
    bpd_root = Path(os.environ.get("BPD_BLC21_SRC") or (scratch / "BPD-blc21"))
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

    forbidden = _collect_forbidden_sets(scratch)
    all_forb_csp: set[str] = set()
    all_forb_pas: set[str] = set()
    for k, s in forbidden.items():
        if k.startswith("csp::"):
            all_forb_csp |= s
        else:
            all_forb_pas |= s
    seen_hashes = set(all_forb_csp)

    def _rule_query(rule: dict[str, Any], nested_regime: str, *, is_rewrite: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nested_regime == "N4_independent_prose":
            if is_rewrite:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return f"Selecting {cl[int(rule['target_option'])]} in Episode {tg + 1} cannot lawfully coexist with {cl[int(rule['source_option'])]} in Episode {sg + 1}."
            return f"Staging {VARIANT_WORDS[int(rule['source_option'])]} in the {ORDINAL_WORDS[sg]} scene forbids staging {VARIANT_WORDS[int(rule['target_option'])]} in the {ORDINAL_WORDS[tg]} scene."
        sr, tr = idx_to_roman(sg), idx_to_roman(tg)
        return f"Enacting variant ({OPTION_LETTERS[int(rule['source_option'])]}) at Tableau {sr} strictly bars enacting variant ({OPTION_LETTERS[int(rule['target_option'])]}) at Tableau {tr}."

    def _decoy_query(pivot: dict[str, Any], nested_regime: str, *, is_rewrite: bool) -> str:
        sg, tg = int(pivot["source_encounter"]), int(pivot["target_encounter"])
        dt = (int(pivot["target_option"]) + 1) % 3
        if nested_regime == "N4_independent_prose":
            if is_rewrite:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return f"Selecting {cl[dt]} in Episode {tg + 1} cannot lawfully coexist with {cl[int(pivot['source_option'])]} in Episode {sg + 1}."
            return f"Staging {VARIANT_WORDS[int(pivot['source_option'])]} in the {ORDINAL_WORDS[sg]} scene forbids staging {VARIANT_WORDS[dt]} in the {ORDINAL_WORDS[tg]} scene."
        return f"Enacting variant ({OPTION_LETTERS[int(pivot['source_option'])]}) at Tableau {idx_to_roman(sg)} strictly bars enacting variant ({OPTION_LETTERS[dt]}) at Tableau {idx_to_roman(tg)}."

    main_quads: list[dict[str, Any]] = []
    fresh_csp: set[str] = set()
    fresh_pas: set[str] = set()

    for r_idx, nr in enumerate(NESTED_REGIMES):
        for k in range(quads_per_regime):
            style = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            seed = SEED_BASE + r_idx * 20011 + k * 547
            quad_id = f"c09_blc21_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(
                4, 4, 3, 2,
                dep_distance="D2_medium",
                seed=seed,
                twin_id=quad_id,
                style_bank=style,
                seen_canonical_hashes=seen_hashes,
            )
            w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
            assert solve_stagecraft_exact(w_sat, solution_limit=2, verify_solutions=True)["status"] == "UNIQUE"
            assert solve_stagecraft_exact(w_unsat, solution_limit=2, verify_solutions=True)["status"] == "UNSAT"
            sat_sha, uns_sha = str(w_sat["canonical_csp_sha256"]), str(w_unsat["canonical_csp_sha256"])
            fresh_csp.update([sat_sha, uns_sha])
            seen_hashes.update([sat_sha, uns_sha])

            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 131)
            plays: list[dict[str, Any]] = []
            for variant_key, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[variant_key]
                q_piv = _rule_query(pivot, nr, is_rewrite=is_rew)
                q_dec = _decoy_query(pivot, nr, is_rewrite=is_rew)
                for side_key, gt_status, gt_csp, full_txt, anchors in (
                    ("sat_void", "VOID", "SAT", pack["sat_text"], pack["sat_void_anchors"]),
                    ("unsat_active", "ACTIVE", "UNSAT", pack["unsat_text"], pack["unsat_active_anchors"]),
                ):
                    assert audit_narrative_zero_leakage(full_txt) == []
                    excerpt = _extract_discourse_excerpt(full_txt, nr, is_rewrite=is_rew)
                    assert audit_narrative_zero_leakage(excerpt) == []
                    p_sha = _sha256_text(excerpt)
                    assert p_sha not in all_forb_pas
                    fresh_pas.add(p_sha)
                    plays.append({
                        "play_id": f"{quad_id}__{variant_key}__{side_key}",
                        "quad_id": quad_id,
                        "stratum": "N1_N4_prospective_24q",
                        "nested_regime": nr,
                        "style_bank": style,
                        "variant": variant_key,
                        "is_rewrite": is_rew,
                        "author_pack": pack["author_pack"],
                        "side": side_key,
                        "ground_truth_status": gt_status,
                        "ground_truth_csp_outcome": gt_csp,
                        "passage": excerpt,
                        "passage_sha256": p_sha,
                        "pivot_query": q_piv,
                        "decoy_query": q_dec,
                        "required_evidence_anchors": list(anchors),
                    })
            main_quads.append({
                "quad_id": quad_id,
                "root_id": quad_id,
                "stratum": "N1_N4_prospective_24q",
                "nested_regime": nr,
                "style_bank": style,
                "seed": seed,
                "pivot_rule": pivot,
                "w_sat_sha256": sat_sha,
                "w_unsat_sha256": uns_sha,
                "plays": plays,
            })

    # Stratum 2: A1 contested-authority abstention stress quads (2 N1 + 2 N2 = 4 quads = 16 plays: 8 VOID, 8 ABSTAIN)
    contested_list: list[dict[str, Any]] = []
    for c_idx in range(contested_quads):
        nr = "N1_repealed_protocol" if (c_idx % 2 == 0) else "N2_perjured_supersession"
        style = STYLES_ORDERED[c_idx % len(STYLES_ORDERED)]
        seed = SEED_BASE + 90001 + c_idx * 733
        quad_id = f"c09_A1_{nr[:2]}_Q{c_idx:02d}_{style}"
        twin = generate_counterfactual_twin_pair(
            4, 4, 3, 2,
            dep_distance="D2_medium",
            seed=seed,
            twin_id=quad_id,
            style_bank=style,
            seen_canonical_hashes=seen_hashes,
        )
        w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
        sat_sha, uns_sha = str(w_sat["canonical_csp_sha256"]), str(w_unsat["canonical_csp_sha256"])
        fresh_csp.update([sat_sha, uns_sha])
        seen_hashes.update([sat_sha, uns_sha])

        rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 199)
        plays = []
        for variant_key, is_rew in (("orig", False), ("rewrite", True)):
            pack = rendered[variant_key]
            q_piv = _rule_query(pivot, nr, is_rewrite=is_rew)
            q_dec = _decoy_query(pivot, nr, is_rewrite=is_rew)
            # Twin A: clean VOID control
            ex_void = _extract_discourse_excerpt(pack["sat_text"], nr, is_rewrite=is_rew)
            assert audit_narrative_zero_leakage(ex_void) == []
            p_void = _sha256_text(ex_void)
            assert p_void not in all_forb_pas
            fresh_pas.add(p_void)
            plays.append({
                "play_id": f"{quad_id}__{variant_key}__sat_void",
                "quad_id": quad_id,
                "stratum": "A1_contested_abstain_4q",
                "nested_regime": nr,
                "ambiguity_subtype": "clean_void_control",
                "style_bank": style,
                "variant": variant_key,
                "is_rewrite": is_rew,
                "author_pack": pack["author_pack"],
                "side": "sat_void",
                "ground_truth_status": "VOID",
                "ground_truth_csp_outcome": "SAT",
                "passage": ex_void,
                "passage_sha256": p_void,
                "pivot_query": q_piv,
                "decoy_query": q_dec,
                "required_evidence_anchors": list(pack["sat_void_anchors"]),
            })
            # Twin B: genuinely contested ABSTAIN deadlock
            ex_base = _extract_discourse_excerpt(pack["unsat_text"], nr, is_rewrite=is_rew)
            ex_ab, subtype = _inject_contested_deadlock(ex_base, nr, seed)
            assert audit_narrative_zero_leakage(ex_ab) == []
            p_ab = _sha256_text(ex_ab)
            assert p_ab not in all_forb_pas
            fresh_pas.add(p_ab)
            plays.append({
                "play_id": f"{quad_id}__{variant_key}__contested_abstain",
                "quad_id": quad_id,
                "stratum": "A1_contested_abstain_4q",
                "nested_regime": nr,
                "ambiguity_subtype": subtype,
                "style_bank": style,
                "variant": variant_key,
                "is_rewrite": is_rew,
                "author_pack": f"{pack['author_pack']}_contested",
                "side": "contested_abstain",
                "ground_truth_status": "ABSTAIN",
                "ground_truth_csp_outcome": "CONTESTED",
                "passage": ex_ab,
                "passage_sha256": p_ab,
                "pivot_query": q_piv,
                "decoy_query": q_dec,
                "required_evidence_anchors": ["deadlock" if "deadlock" in ex_ab.lower() else "unresolved standing conflict"],
            })
        contested_list.append({
            "quad_id": quad_id,
            "root_id": quad_id,
            "stratum": "A1_contested_abstain_4q",
            "nested_regime": nr,
            "style_bank": style,
            "seed": seed,
            "pivot_rule": pivot,
            "w_sat_sha256": sat_sha,
            "w_unsat_sha256": uns_sha,
            "plays": plays,
        })

    out_dir.mkdir(parents=True, exist_ok=True)
    main_bytes = (json.dumps(main_quads, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    cont_bytes = (json.dumps(contested_list, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    (out_dir / "c09_prospective_24quads.json").write_bytes(main_bytes)
    (out_dir / "c09_contested_4quads.json").write_bytes(cont_bytes)

    overlap_report = {
        k[5:]: len(fresh_csp & s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")
    }
    pas_overlap_report = {
        k[5:]: len(fresh_pas & s) for k, s in sorted(forbidden.items()) if k.startswith("pas::")
    }
    checked_counts = {
        k[5:]: len(s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")
    }
    assert all(v == 0 for v in overlap_report.values()), f"CSP overlap detected: {overlap_report}"
    assert all(v == 0 for v in pas_overlap_report.values()), f"Passage overlap detected: {pas_overlap_report}"

    manifest = {
        "schema": "ConstellationBench/constellation-09-cohort-manifest/v1",
        "bpd_blc21_commit": BPD_BLC21_COMMIT,
        "seed_base": SEED_BASE,
        "cohorts_pooled": False,
        "sealed_reserve_evaluated": False,
        "n_main_quads": len(main_quads),
        "n_main_plays": 4 * len(main_quads),
        "n_contested_quads": len(contested_list),
        "n_contested_plays": 4 * len(contested_list),
        "quads_per_regime": quads_per_regime,
        "regimes": list(NESTED_REGIMES),
        "styles": list(STYLES_ORDERED),
        "checked_prior_csp_counts": checked_counts,
        "csp_overlaps": overlap_report,
        "passage_overlaps": pas_overlap_report,
        "unique_fresh_csp_hashes": len(fresh_csp),
        "unique_fresh_passages": len(fresh_pas),
        "c09_prospective_24quads_sha256": hashlib.sha256(main_bytes).hexdigest(),
        "c09_prospective_24quads_bytes": len(main_bytes),
        "c09_contested_4quads_sha256": hashlib.sha256(cont_bytes).hexdigest(),
        "c09_contested_4quads_bytes": len(cont_bytes),
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c09_cohort_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return manifest


if __name__ == "__main__":
    print(json.dumps(build_c09_cohorts(), indent=2))
