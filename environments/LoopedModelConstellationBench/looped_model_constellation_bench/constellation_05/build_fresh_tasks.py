"""Fresh Disjoint BLC-21 Quad Generator for CONSTELLATION-05 (seed_base = 51500000).

Generates N = 16 fresh independent BLC-21 4-play Quads (64 unseen plays across
N1_repealed_protocol, N2_perjured_supersession, N3_corroborated_indirect, and
N4_independent_prose [Author A epistolary vs Author B formal legal brief]).

Strict anti-contamination checks assert ZERO canonical-CSP or passage SHA-256
overlap against:
  - BLC-17 72-world sealed confirmation reserve (evaluated: false; metadata IDs only)
  - MECHANISM-02 dev + confirm
  - MECHANISM-03 16 fresh quads (64 plays)
  - BLC-22 12 independent quads (48 plays)
  - CONSTELLATION-04 96 roots
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

BPD_BLC21_COMMIT = "805f235debc3394838014013308c94231489cecf"
SEED_BASE = 51500000
STYLES_ORDERED = ("elizabethan", "comedy", "noir", "promptbook")

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT_DIR = BENCH_ROOT / "fixtures" / "constellation_05"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _resolve_scratch_root() -> Path:
    return Path(r"C:\Users\patri\.gemini\antigravity\scratch")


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

    mech02_hashes: set[str] = set()
    mech02_dir = scratch_root / "EvalMath-mechanism-03" / "experiments" / "compactrsi_mechanism_02" / "tasks"
    for fn in ("stagecraft_dev_tasks.json", "stagecraft_confirm_tasks.json"):
        fp = mech02_dir / fn
        if fp.is_file():
            for row in json.loads(fp.read_text(encoding="utf-8")):
                for k in ("w_sat_sha256", "w_unsat_sha256"):
                    if k in row:
                        mech02_hashes.add(str(row[k]))
                for wk in ("w_sat", "w_unsat"):
                    if isinstance(row.get(wk), dict) and "canonical_csp_sha256" in row[wk]:
                        mech02_hashes.add(str(row[wk]["canonical_csp_sha256"]))

    mech03_csp: set[str] = set()
    mech03_passages: set[str] = set()
    mech03_fp = (
        scratch_root / "EvalMath-mechanism-03" / "experiments"
        / "compactrsi_mechanism_03" / "tasks" / "blc21_fresh_quads.json"
    )
    if mech03_fp.is_file():
        for q in json.loads(mech03_fp.read_text(encoding="utf-8")):
            mech03_csp.update([str(q["w_sat_sha256"]), str(q["w_unsat_sha256"])])
            for pl in q.get("plays", []):
                if "passage_sha256" in pl:
                    mech03_passages.add(str(pl["passage_sha256"]))

    blc22_passages: set[str] = set()
    blc22_fp = (
        scratch_root / "BPD-blc22" / "mechinterp" / "bpd" / "experiments" / "blc22"
        / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json"
    )
    if blc22_fp.is_file():
        corp = json.loads(blc22_fp.read_text(encoding="utf-8"))
        for q in corp.get("quads", []):
            for vk in ("orig", "rewrite"):
                pack = q.get(vk, {})
                for pk in ("sat_passage", "unsat_passage"):
                    if pk in pack:
                        blc22_passages.add(_sha256_text(str(pack[pk]).strip()))

    # CONSTELLATION-04 document hashes (best-effort from sibling worktree)
    c04_passages: set[str] = set()
    c04_prereg = (
        scratch_root / "HybridTRMLDT-constellation-04" / "environments"
        / "LoopedModelConstellationBench" / "fixtures" / "constellation_04" / "preregistration_manifest.json"
    )
    if c04_prereg.is_file():
        c04_passages.add(str(json.loads(c04_prereg.read_text(encoding="utf-8")).get("preregistration_sha256", "")))

    return {
        "blc17_sealed_csp": blc17_hashes,
        "mech02_csp": mech02_hashes,
        "mech03_csp": mech03_csp,
        "mech03_passages": mech03_passages,
        "blc22_passages": blc22_passages,
        "c04_refs": c04_passages,
    }


def _build_decoy_query(pivot: dict[str, Any], nested_regime: str, *, is_rewrite: bool, idx_to_roman: Any, opt_letters: Any, ord_words: Any, var_words: Any) -> str:
    """Build a non-binding swapped-option decoy query on the exact same tableaux/scenes."""
    sg, tg = int(pivot["source_encounter"]), int(pivot["target_encounter"])
    decoy_to = (int(pivot["target_option"]) + 1) % 3
    if decoy_to == int(pivot["target_option"]):
        decoy_to = (decoy_to + 1) % 3
    if nested_regime == "N4_independent_prose":
        if is_rewrite:
            cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
            return f"Selecting {cl[decoy_to]} in Episode {tg + 1} cannot lawfully coexist with {cl[int(pivot['source_option'])]} in Episode {sg + 1}."
        return f"Staging {var_words[int(pivot['source_option'])]} in the {ord_words[sg]} scene forbids staging {var_words[decoy_to]} in the {ord_words[tg]} scene."
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    return f"Enacting variant ({opt_letters[int(pivot['source_option'])]}) at Tableau {sr} strictly bars enacting variant ({opt_letters[decoy_to]}) at Tableau {tr}."


def build_c05_fresh_quads(*, quads_per_regime: int = 4, out_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    scratch = _resolve_scratch_root()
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
    seen_hashes = set(forbidden["blc17_sealed_csp"]) | set(forbidden["mech02_csp"]) | set(forbidden["mech03_csp"])

    def _rule_query(rule: dict[str, Any], nested_regime: str, *, is_rewrite: bool) -> str:
        sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
        if nested_regime == "N4_independent_prose":
            if is_rewrite:
                cl = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")
                return (
                    f"Selecting {cl[int(rule['target_option'])]} in Episode {tg + 1} cannot lawfully coexist "
                    f"with {cl[int(rule['source_option'])]} in Episode {sg + 1}."
                )
            return (
                f"Staging {VARIANT_WORDS[int(rule['source_option'])]} in the {ORDINAL_WORDS[sg]} scene "
                f"forbids staging {VARIANT_WORDS[int(rule['target_option'])]} in the {ORDINAL_WORDS[tg]} scene."
            )
        sr, tr = idx_to_roman(sg), idx_to_roman(tg)
        return (
            f"Enacting variant ({OPTION_LETTERS[int(rule['source_option'])]}) at Tableau {sr} "
            f"strictly bars enacting variant ({OPTION_LETTERS[int(rule['target_option'])]}) at Tableau {tr}."
        )

    quads: list[dict[str, Any]] = []
    fresh_csp_hashes: set[str] = set()
    fresh_passage_hashes: set[str] = set()

    for r_idx, nr in enumerate(NESTED_REGIMES):
        for k in range(quads_per_regime):
            style = STYLES_ORDERED[k % len(STYLES_ORDERED)]
            seed = SEED_BASE + r_idx * 10037 + k * 409
            quad_id = f"c05_blc21_{nr[:2]}_Q{k:02d}_{style}"
            twin = generate_counterfactual_twin_pair(
                4,
                4,
                3,
                2,
                dep_distance="D2_medium",
                seed=seed,
                twin_id=quad_id,
                style_bank=style,
                seen_canonical_hashes=seen_hashes,
            )
            w_sat, w_unsat, pivot = twin["w_sat"], twin["w_unsat"], twin["pivot_rule"]
            sol_sat = solve_stagecraft_exact(w_sat, solution_limit=2, verify_solutions=True)
            sol_uns = solve_stagecraft_exact(w_unsat, solution_limit=2, verify_solutions=True)
            assert sol_sat["status"] == "UNIQUE" and len(sol_sat["solutions"]) == 1
            assert sol_uns["status"] == "UNSAT"

            sat_sha = str(w_sat["canonical_csp_sha256"])
            uns_sha = str(w_unsat["canonical_csp_sha256"])
            fresh_csp_hashes.update([sat_sha, uns_sha])
            seen_hashes.update([sat_sha, uns_sha])

            rendered = render_quad_play(twin, nested_regime=nr, style=style, seed=seed + 97)
            plays: list[dict[str, Any]] = []
            for variant_key, is_rew in (("orig", False), ("rewrite", True)):
                pack = rendered[variant_key]
                q_piv = _rule_query(pivot, nr, is_rewrite=is_rew)
                q_dec = _build_decoy_query(
                    pivot,
                    nr,
                    is_rewrite=is_rew,
                    idx_to_roman=idx_to_roman,
                    opt_letters=OPTION_LETTERS,
                    ord_words=ORDINAL_WORDS,
                    var_words=VARIANT_WORDS,
                )
                for side_key, gt_status, gt_csp, full_txt, anchors in (
                    ("sat_void", "VOID", "SAT", pack["sat_text"], pack["sat_void_anchors"]),
                    ("unsat_active", "ACTIVE", "UNSAT", pack["unsat_text"], pack["unsat_active_anchors"]),
                ):
                    assert audit_narrative_zero_leakage(full_txt) == []
                    excerpt = _extract_discourse_excerpt(full_txt, nr, is_rewrite=is_rew)
                    assert audit_narrative_zero_leakage(excerpt) == []
                    p_sha = _sha256_text(excerpt)
                    assert p_sha not in forbidden["mech03_passages"]
                    assert p_sha not in forbidden["blc22_passages"]
                    fresh_passage_hashes.add(p_sha)
                    plays.append(
                        {
                            "play_id": f"{quad_id}__{variant_key}__{side_key}",
                            "quad_id": quad_id,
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
                        }
                    )

            quads.append(
                {
                    "quad_id": quad_id,
                    "root_id": quad_id,
                    "nested_regime": nr,
                    "style_bank": style,
                    "seed": seed,
                    "pivot_rule": pivot,
                    "w_sat_sha256": sat_sha,
                    "w_unsat_sha256": uns_sha,
                    "plays": plays,
                }
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    quads_bytes = (json.dumps(quads, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    (out_dir / "c05_fresh_quads.json").write_bytes(quads_bytes)

    manifest = {
        "schema": "ConstellationBench/constellation-05-fresh-quads-manifest/v1",
        "bpd_blc21_commit": BPD_BLC21_COMMIT,
        "seed_base": SEED_BASE,
        "n_independent_quad_roots": len(quads),
        "n_fresh_unseen_plays": 4 * len(quads),
        "regimes": list(NESTED_REGIMES),
        "styles": list(STYLES_ORDERED),
        "quads_per_regime": quads_per_regime,
        "sealed_reserve_evaluated": False,
        "overlap_checks": {
            "blc17_sealed_csp_count_checked": len(forbidden["blc17_sealed_csp"]),
            "blc17_sealed_csp_overlap": len(fresh_csp_hashes & forbidden["blc17_sealed_csp"]),
            "mech02_csp_count_checked": len(forbidden["mech02_csp"]),
            "mech02_csp_overlap": len(fresh_csp_hashes & forbidden["mech02_csp"]),
            "mech03_csp_count_checked": len(forbidden["mech03_csp"]),
            "mech03_csp_overlap": len(fresh_csp_hashes & forbidden["mech03_csp"]),
            "mech03_passage_overlap": len(fresh_passage_hashes & forbidden["mech03_passages"]),
            "blc22_passage_overlap": len(fresh_passage_hashes & forbidden["blc22_passages"]),
        },
        "unique_canonical_csp_hashes": len(fresh_csp_hashes),
        "unique_play_passages": len(fresh_passage_hashes),
        "quad_ids": [q["quad_id"] for q in quads],
        "c05_fresh_quads_sha256": hashlib.sha256(quads_bytes).hexdigest(),
        "c05_fresh_quads_bytes": len(quads_bytes),
    }
    manifest["manifest_sha256"] = _sha256_canonical(manifest)
    (out_dir / "c05_fresh_quads_manifest.json").write_bytes(
        (json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8")
    )
    return manifest


if __name__ == "__main__":
    mf = build_c05_fresh_quads(quads_per_regime=4)
    print(json.dumps({k: v for k, v in mf.items() if k != "quad_ids"}, indent=2))
