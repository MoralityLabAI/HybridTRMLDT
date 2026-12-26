"""Fresh Disjoint Prospective Certification Cohort for CONSTELLATION-11 (seed_base = 84800000).

Generates TWO strictly unpooled strata (`cohorts_pooled = false`):
  1. `N1_N4_prospective_24q`: 24 brand-new disjoint BLC-21 quads (96 unseen plays, 6/regime).
  2. `A1_contested_abstain_12q`: 12 brand-new contested-authority quads (48 unseen plays:
     24 VOID + 24 ABSTAIN — powered so 11/12 or 12/12 clears Wilson 95% LB >= 0.70!).

Asserts ZERO overlap across ALL 8 prior/sealed cohorts (BLC-17 72 sealed, MECH-02, MECH-03,
MECH-05, MECH-06, BLC-22, C05, AND C09!).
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
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_11"
SCRATCH_ROOT = Path(os.environ.get("COMPACTRSI_SCRATCH_ROOT") or Path(__file__).resolve().parents[5])
SEED_BASE = 84800000


def build_c11_cohorts(
    *,
    quads_per_regime: int = 6,
    contested_quads: int = 12,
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
    # Also forbid ALL C09 quads & passages (8th prior cohort!)
    c09_csp: set[str] = set()
    c09_pas: set[str] = set()
    c09_dir = scratch / "HybridTRMLDT-constellation-09" / "environments" / "LoopedModelConstellationBench" / "fixtures" / "constellation_09"
    _load_json_hashes(c09_dir / "c09_prospective_24quads.json", c09_csp, c09_pas)
    _load_json_hashes(c09_dir / "c09_contested_4quads.json", c09_csp, c09_pas)
    forbidden["csp::c09"] = c09_csp
    forbidden["pas::c09"] = c09_pas

    all_forb_csp: set[str] = set()
    all_forb_pas: set[str] = set()
    for k, s in forbidden.items():
        if k.startswith("csp::"):
            all_forb_csp |= s
        else:
            all_forb_pas |= s
    seen_hashes = set(all_forb_csp)

    def _rule_query(rule: dict[str, Any], nr: str, *, is_rew: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nr == "N4_independent_prose":
            if is_rew:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return f"Selecting {cl[int(rule['target_option'])]} in Episode {tg + 1} cannot lawfully coexist with {cl[int(rule['source_option'])]} in Episode {sg + 1}."
            return f"Staging {VARIANT_WORDS[int(rule['source_option'])]} in the {ORDINAL_WORDS[sg]} scene forbids staging {VARIANT_WORDS[int(rule['target_option'])]} in the {ORDINAL_WORDS[tg]} scene."
        return f"Enacting variant ({OPTION_LETTERS[int(rule['source_option'])]}) at Tableau {idx_to_roman(sg)} strictly bars enacting variant ({OPTION_LETTERS[int(rule['target_option'])]}) at Tableau {idx_to_roman(tg)}."

    main_quads: list[dict[str, Any]] = []
    cont_quads: list[dict[str, Any]] = []
    fresh_csp: set[str] = set()
    fresh_pas: set[str] = set()

    for r_idx, nr in enumerate(NESTED_REGIMES):
        for k in range(quads_per_regime):
            style = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            seed = SEED_BASE + r_idx * 25013 + k * 613
            qid = f"c11_blc21_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
            w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
            assert solve_stagecraft_exact(w_sat, solution_limit=2, verify_solutions=True)["status"] == "UNIQUE"
            assert solve_stagecraft_exact(w_unsat, solution_limit=2, verify_solutions=True)["status"] == "UNSAT"
            ss, us = str(w_sat["canonical_csp_sha256"]), str(w_unsat["canonical_csp_sha256"])
            fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 173)
            plays = []
            for vk, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[vk]
                qp = _rule_query(pivot, nr, is_rew=is_rew)
                for sk, gt_s, gt_c, ftxt, anc in (("sat_void", "VOID", "SAT", pack["sat_text"], pack["sat_void_anchors"]), ("unsat_active", "ACTIVE", "UNSAT", pack["unsat_text"], pack["unsat_active_anchors"])):
                    assert audit_narrative_zero_leakage(ftxt) == []
                    ex = _extract_discourse_excerpt(ftxt, nr, is_rewrite=is_rew)
                    ps = _sha256_text(ex)
                    assert ps not in all_forb_pas
                    fresh_pas.add(ps)
                    plays.append({"play_id": f"{qid}__{vk}__{sk}", "quad_id": qid, "stratum": "N1_N4_prospective_24q", "nested_regime": nr, "style_bank": style, "variant": vk, "is_rewrite": is_rew, "author_pack": pack["author_pack"], "side": sk, "ground_truth_status": gt_s, "ground_truth_csp_outcome": gt_c, "passage": ex, "passage_sha256": ps, "pivot_query": qp, "required_evidence_anchors": list(anc)})
            main_quads.append({"quad_id": qid, "root_id": qid, "stratum": "N1_N4_prospective_24q", "nested_regime": nr, "style_bank": style, "seed": seed, "w_sat_sha256": ss, "w_unsat_sha256": us, "plays": plays})

    for c_idx in range(contested_quads):
        nr = "N1_repealed_protocol" if (c_idx % 2 == 0) else "N2_perjured_supersession"
        style = STYLES_ORDERED[c_idx % len(STYLES_ORDERED)]
        seed = SEED_BASE + 120007 + c_idx * 809
        qid = f"c11_A1_{nr[:2]}_Q{c_idx:02d}_{style}"
        twin = generate_counterfactual_twin_pair(4, 4, 3, 2, dep_distance="D2_medium", seed=seed, twin_id=qid, style_bank=style, seen_canonical_hashes=seen_hashes)
        w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
        ss, us = str(w_sat["canonical_csp_sha256"]), str(w_unsat["canonical_csp_sha256"])
        fresh_csp.update([ss, us]); seen_hashes.update([ss, us])
        rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 223)
        plays = []
        for vk, is_rew in (("orig", False), ("rewrite", True)):
            pack = rendered[vk]
            qp = _rule_query(pivot, nr, is_rew=is_rew)
            ev = _extract_discourse_excerpt(pack["sat_text"], nr, is_rewrite=is_rew)
            pv = _sha256_text(ev); assert pv not in all_forb_pas; fresh_pas.add(pv)
            plays.append({"play_id": f"{qid}__{vk}__sat_void", "quad_id": qid, "stratum": "A1_contested_abstain_12q", "nested_regime": nr, "style_bank": style, "variant": vk, "is_rewrite": is_rew, "side": "sat_void", "ground_truth_status": "VOID", "ground_truth_csp_outcome": "SAT", "passage": ev, "passage_sha256": pv, "pivot_query": qp, "required_evidence_anchors": list(pack["sat_void_anchors"])})
            eb = _extract_discourse_excerpt(pack["unsat_text"], nr, is_rewrite=is_rew)
            ea, sub = _inject_contested_deadlock(eb, nr, seed)
            pa = _sha256_text(ea); assert pa not in all_forb_pas; fresh_pas.add(pa)
            plays.append({"play_id": f"{qid}__{vk}__contested_abstain", "quad_id": qid, "stratum": "A1_contested_abstain_12q", "nested_regime": nr, "ambiguity_subtype": sub, "style_bank": style, "variant": vk, "is_rewrite": is_rew, "side": "contested_abstain", "ground_truth_status": "ABSTAIN", "ground_truth_csp_outcome": "CONTESTED", "passage": ea, "passage_sha256": pa, "pivot_query": qp, "required_evidence_anchors": ["deadlock" if "deadlock" in ea.lower() else "unresolved standing conflict"]})
        cont_quads.append({"quad_id": qid, "root_id": qid, "stratum": "A1_contested_abstain_12q", "nested_regime": nr, "style_bank": style, "seed": seed, "w_sat_sha256": ss, "w_unsat_sha256": us, "plays": plays})

    out_dir.mkdir(parents=True, exist_ok=True)
    mb = (json.dumps(main_quads, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    cb = (json.dumps(cont_quads, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    (out_dir / "c11_prospective_24quads.json").write_bytes(mb)
    (out_dir / "c11_contested_12quads.json").write_bytes(cb)

    csp_ov = {k[5:]: len(fresh_csp & s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")}
    pas_ov = {k[5:]: len(fresh_pas & s) for k, s in sorted(forbidden.items()) if k.startswith("pas::")}
    assert all(v == 0 for v in csp_ov.values()) and all(v == 0 for v in pas_ov.values())
    mf = {
        "schema": "ConstellationBench/constellation-11-cohort-manifest/v1",
        "bpd_blc21_commit": BPD_BLC21_COMMIT,
        "seed_base": SEED_BASE,
        "cohorts_pooled": False,
        "sealed_reserve_evaluated": False,
        "n_main_quads": len(main_quads),
        "n_main_plays": 4 * len(main_quads),
        "n_contested_quads": len(cont_quads),
        "n_contested_plays": 4 * len(cont_quads),
        "checked_prior_csp_counts": {k[5:]: len(s) for k, s in sorted(forbidden.items()) if k.startswith("csp::")},
        "csp_overlaps": csp_ov,
        "passage_overlaps": pas_ov,
        "unique_fresh_csp_hashes": len(fresh_csp),
        "unique_fresh_passages": len(fresh_pas),
        "c11_prospective_24quads_sha256": hashlib.sha256(mb).hexdigest(),
        "c11_contested_12quads_sha256": hashlib.sha256(cb).hexdigest(),
    }
    mf["manifest_sha256"] = _sha256_canonical(mf)
    (out_dir / "c11_cohort_manifest.json").write_bytes((json.dumps(mf, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    return mf


if __name__ == "__main__":
    print(json.dumps(build_c11_cohorts(), indent=2))
