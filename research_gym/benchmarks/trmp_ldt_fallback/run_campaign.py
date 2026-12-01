"""TRMP-LDT-FALLBACK-GYM-02 Hardened Campaign Runner (Selective Deliberation & Hard EvalMath Gate).

Hardened guarantees:
  1. Failed EvalMath preflight (`decision != 'READY_FOR_CONFIRMATION'`) HARD-BLOCKS
     confirmation execution — fresh `confirm_v2` roots are NEVER touched when preflight fails.
  2. GYM-01's 16 previously evaluated confirmation roots (`confirm_root_000..015`) are
     permanently reclassified as `exposed_frozen_policy_diagnostics` and blocked from reuse.
  3. Zero compute spent on phase hints or the previous unrestricted ridge VOI controller.
  4. Variance reduction via fixed solver configuration (`cadical195` + independent C++17 DRAT,
     single-threaded BLAS/OMP), counterbalanced repeated measurements (`--pilot-reps 3`),
     and root-paired aggregation (mean over reps per formula -> root mean).
  5. Full comparator matrix: `tuned_static` (deployment reference), `family_routed_static`,
     `direct_exact`, `progress_control`, `matched_random_intervention`, `selective_deliberation`,
     and `sham_static_twin` (for calibrated EvalMath sham floor).
  6. Preserves all GYM-01 results, ARG-03-N, and reserved seeds 610000..610063 untouched.

Resource caps: CPU only, max 3 workers (`--workers <= 3`), < 6 GiB aggregate RAM.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import platform
import random
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from closeout_guards import seal_registration
from controller import run_direct_exact, run_progress_control, run_tuned_static
from evalmath_protocol import (
    evalmath_preflight,
    holm_bonferroni,
    make_prospective_registration,
    paired_root_analysis,
    summarize_policy_records,
)
from families import CNFInstance, FAMILIES, build_root_suite
from ldt_env import LDTFallbackEpisode
from selective_controller import (
    SelectiveDeliberationController,
    calibrate_gym02_policies,
    collect_selective_dev_counterfactuals,
    fit_selective_controller,
    is_eligible_for_deliberation,
    run_family_routed_static,
    run_matched_random_intervention,
)
from solver_backends import ProofProducingExactBackend

GYM02_POLICIES: Tuple[str, ...] = (
    "tuned_static",
    "sham_static_twin",
    "family_routed_static",
    "direct_exact",
    "progress_control",
    "matched_random_intervention",
    "selective_deliberation",
)


class EvalMathPreflightBlockedError(RuntimeError):
    """Raised when confirmation execution is attempted after a failed EvalMath preflight."""


def enforce_evalmath_preflight_gate(preflight_result: Dict[str, Any]) -> None:
    """Hard gate: confirmation execution is strictly forbidden unless preflight == READY_FOR_CONFIRMATION."""
    decision = preflight_result.get("decision")
    if decision != "READY_FOR_CONFIRMATION":
        reasons = preflight_result.get("reasons", [])
        raise EvalMathPreflightBlockedError(
            f"Confirmation execution BLOCKED by EvalMath preflight: decision={decision!r}, reasons={reasons!r}"
        )


def _fmt_frac(val: float) -> str:
    v = max(-0.999999, min(0.999999, float(val)))
    return f"{v:.6f}"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_one_policy(
    policy_name: str,
    inst: CNFInstance,
    ep: LDTFallbackEpisode,
    *,
    tuned_baselines: Dict[str, Any],
    sel_ctrl: SelectiveDeliberationController,
    matched_rates: Dict[str, float],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    if policy_name in ("tuned_static", "sham_static_twin"):
        return run_tuned_static(ep, tuned_baselines), {"intervention": "none_static"}
    if policy_name == "family_routed_static":
        return run_family_routed_static(ep, inst.family, tuned_baselines["family_routed_static"]), {"intervention": "none_family_static"}
    if policy_name == "direct_exact":
        return run_direct_exact(ep), {"intervention": "none_direct"}
    if policy_name == "progress_control":
        cfg = tuned_baselines["progress_control"]
        rec = run_progress_control(
            ep,
            noise=cfg["noise"],
            max_stall=cfg["max_stall"],
            max_unsat_ratio=cfg["max_unsat_ratio"],
            max_chunks=cfg["max_chunks"],
        )
        return rec, {"intervention": "progress_heuristic"}
    if policy_name == "matched_random_intervention":
        return run_matched_random_intervention(
            ep,
            tuned_baselines,
            p_abort=float(matched_rates["p_abort"]),
            p_extend=float(matched_rates["p_extend"]),
        )
    if policy_name == "selective_deliberation":
        return sel_ctrl.run_episode(ep, tuned_baselines)
    raise ValueError(f"Unsupported GYM-02 policy: {policy_name!r}")


def _eval_root_repeated_worker(
    payload: Tuple[List[CNFInstance], int, Dict[str, Any], Dict[str, Any], Dict[str, float], bool]
) -> Tuple[str, List[Dict[str, Any]], Dict[str, int], int, int]:
    """Worker evaluating one independent root across all GYM-02 policies with counterbalanced repeated timing."""
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    root_insts, reps, tuned_baselines, sel_dict, matched_rates, keep_full_receipts = payload
    sel_ctrl = SelectiveDeliberationController.from_dict(sel_dict)

    records: List[Dict[str, Any]] = []
    interv_counts: Counter[str] = Counter()
    verdict_oracle: Dict[str, str] = {}
    mismatches = 0

    with ProofProducingExactBackend("cadical195", verify_proofs=True, retain_proof_lines=False) as pb:
        for rep in range(reps):
            for inst in root_insts:
                # Counterbalance policy execution order across both formulas and repetitions!
                order = list(GYM02_POLICIES)
                random.Random(inst.seed + 200003 * (rep + 1)).shuffle(order)
                for pol in order:
                    with LDTFallbackEpisode.from_instance(inst, pb) as ep:
                        rec, info = _run_one_policy(
                            pol,
                            inst,
                            ep,
                            tuned_baselines=tuned_baselines,
                            sel_ctrl=sel_ctrl,
                            matched_rates=matched_rates,
                        )
                    if rec["status"] in ("SAT", "UNSAT"):
                        prev = verdict_oracle.get(inst.instance_id)
                        if prev is None:
                            verdict_oracle[inst.instance_id] = rec["status"]
                        elif prev != rec["status"]:
                            mismatches += 1
                    if pol == "selective_deliberation":
                        interv_counts[str(info.get("intervention", "none"))] += 1
                    compact = {
                        "policy": pol,
                        "rep": rep,
                        "root_id": inst.root_id,
                        "family": inst.family,
                        "stratum": inst.stratum,
                        "is_unseen_structure": inst.is_unseen_structure,
                        "instance_id": inst.instance_id,
                        "formula_sha256": inst.formula_sha256,
                        "n": rec["n"],
                        "m": rec["m"],
                        "status": rec["status"],
                        "evidence": rec["evidence"],
                        "completed": rec["completed"],
                        "verified_sat": rec["verified_sat"],
                        "verified_unsat_drat": rec["verified_unsat_drat"],
                        "trusted_unsat_verdict": rec["trusted_unsat_verdict"],
                        "proof_export_eligible": rec["proof_export_eligible"],
                        "cpu_ns": rec["cpu_ns"],
                        "controller_cpu_ns": rec["controller_cpu_ns"],
                        "verify_cpu_ns": rec["verify_cpu_ns"],
                        "used_flips": rec["used_flips"],
                        "used_fallback": rec["used_fallback"],
                        "abstained": rec["abstained"],
                        "timed_out": rec["timed_out"],
                        "oom_killed": rec["oom_killed"],
                        "reward": rec["reward"],
                        "peak_rss_kib": rec["peak_rss_kib"],
                        "intervention": info.get("intervention", "none"),
                    }
                    if keep_full_receipts:
                        compact["actions"] = rec["actions"]
                    records.append(compact)

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return root_insts[0].root_id, records, dict(interv_counts), mismatches, rss_kib


def _root_paired_means_from_repeated(records: Sequence[Dict[str, Any]], policy: str, fam_filter: Optional[str] = None) -> Dict[str, float]:
    """Variance-reduced root aggregation: average repeated measurements per formula FIRST, then average across root."""
    by_root_inst: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        if r["policy"] != policy:
            continue
        if fam_filter is not None and r["family"] != fam_filter:
            continue
        by_root_inst[r["root_id"]][r["instance_id"]].append(r["cpu_ns"] / 1e6)
    return {
        rid: float(np.mean([float(np.mean(vs)) for vs in inst_map.values()]))
        for rid, inst_map in sorted(by_root_inst.items())
    }


def _evaluate_split_repeated(
    instances: Sequence[CNFInstance],
    *,
    reps: int,
    workers: int,
    tuned_baselines: Dict[str, Any],
    sel_ctrl: SelectiveDeliberationController,
    matched_rates: Dict[str, float],
    keep_full_receipts: bool,
    label: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, int], int, int]:
    groups: Dict[str, List[CNFInstance]] = defaultdict(list)
    for inst in instances:
        groups[inst.root_id].append(inst)
    payloads = [
        (groups[rid], reps, tuned_baselines, sel_ctrl.to_dict(), matched_rates, keep_full_receipts)
        for rid in sorted(groups)
    ]
    all_records: List[Dict[str, Any]] = []
    agg_interv: Counter[str] = Counter()
    total_mismatches = 0
    worker_rss = 0

    if workers == 1:
        for idx, pl in enumerate(payloads):
            _rid, recs, ic, mm, wrss = _eval_root_repeated_worker(pl)
            all_records.extend(recs)
            agg_interv.update(ic)
            total_mismatches += mm
            worker_rss = max(worker_rss, wrss)
            if (idx + 1) % 10 == 0 or (idx + 1) == len(payloads):
                print(f"[{label}] progress: {idx + 1}/{len(payloads)} roots...", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, (_rid, recs, ic, mm, wrss) in enumerate(ex.map(_eval_root_repeated_worker, payloads)):
                all_records.extend(recs)
                agg_interv.update(ic)
                total_mismatches += mm
                worker_rss = max(worker_rss, wrss)
                if (idx + 1) % 10 == 0 or (idx + 1) == len(payloads):
                    print(f"[{label}] progress: {idx + 1}/{len(payloads)} roots...", flush=True)

    return all_records, dict(agg_interv), total_mismatches, worker_rss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=HERE / "results" / "gym02")
    ap.add_argument("--dev-roots", type=int, default=12)
    ap.add_argument("--cal-roots", type=int, default=8)
    ap.add_argument("--pilot-roots", type=int, default=60)
    ap.add_argument("--pilot-reps", type=int, default=3)
    ap.add_argument("--confirm-roots", type=int, default=16)
    ap.add_argument("--confirm-reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--force-active-pilot-diagnostic",
        action="store_true",
        help="If calibration chose no_intervention_mode, still evaluate the best active selective candidate in pilot alongside static.",
    )
    args = ap.parse_args()
    if args.workers < 1 or args.workers > 3:
        raise ValueError("Resource cap violation: --workers must be between 1 and 3")

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    w0 = time.perf_counter()
    c0 = time.process_time()

    # Strictly disjoint fresh GYM-02 dev & pilot splits (confirm_v2 untouched unless preflight passes!)
    dev_suite = build_root_suite("dev_v2", list(range(args.dev_roots)), include_unseen=False)
    cal_suite = build_root_suite("dev_v2", list(range(args.dev_roots, args.dev_roots + args.cal_roots)), include_unseen=False)
    pilot_suite = build_root_suite("pilot_v2", list(range(args.pilot_roots)), include_unseen=False)

    dev_hashes = {x.formula_sha256 for x in dev_suite}
    cal_hashes = {x.formula_sha256 for x in cal_suite}
    pilot_hashes = {x.formula_sha256 for x in pilot_suite}
    assert dev_hashes.isdisjoint(cal_hashes)
    assert dev_hashes.isdisjoint(pilot_hashes)
    assert cal_hashes.isdisjoint(pilot_hashes)

    with ProofProducingExactBackend("cadical195", verify_proofs=True, retain_proof_lines=False) as pb:
        print(f"[GYM-02 Dev] Collecting selective-regime dev counterfactuals on {len(dev_suite)} formulas ({args.dev_roots} roots)...", flush=True)
        dev_data = collect_selective_dev_counterfactuals(dev_suite, pb)
        sel_ctrl = fit_selective_controller(dev_data)
        print(
            f"[GYM-02 Dev] Fitted 3-head SelectiveDeliberationController: eligible_insts={dev_data['n_eligible_instances']}/{dev_data['n_total_dev_instances']}, "
            f"rows={len(dev_data['rows'])}, fit_cpu={sel_ctrl.fit_cpu_ns/1e9:.2f}s",
            flush=True,
        )

        print(f"[GYM-02 Cal] Calibrating tuned_static, family_routed_static, progress, and selective thresholds on {len(cal_suite)} formulas ({args.cal_roots} roots)...", flush=True)
        tuned_baselines = calibrate_gym02_policies(cal_suite, pb, sel_ctrl)
        sel_cal = tuned_baselines["selective_calibration"]
        print(
            f"[GYM-02 Cal] Done in {tuned_baselines['total_calibration_cpu_ns']/1e9:.2f}s | "
            f"no_intervention_selected={sel_ctrl.no_intervention_mode} | "
            f"no_iv_obj={sel_cal['cal_no_intervention_obj_ms']}ms vs sel_obj={sel_cal['cal_selected_obj_ms']}ms | "
            f"rates={sel_cal['matched_random_rates']}",
            flush=True,
        )

    matched_rates = dict(sel_cal["matched_random_rates"])

    # Freeze GYM-02 policy manifest BEFORE running EvalMath pilot!
    frozen_manifest = {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/frozen_selective_manifest/v1",
        "deployment_reference_policy": "tuned_static",
        "experimental_policy": "selective_deliberation",
        "experimental_policy_promoted": False,
        "phase_hints_excluded": True,
        "unrestricted_ridge_voi_excluded": True,
        "dev_v2_roots": args.dev_roots,
        "cal_v2_roots": args.cal_roots,
        "primary_exact_backend": "pysat_cadical195_drat",
        "selective_controller": sel_ctrl.to_dict(),
        "selective_controller_sha256": sel_ctrl.manifest_sha256(),
        "tuned_baselines": tuned_baselines,
    }
    fm_blob = json.dumps(frozen_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    frozen_manifest["manifest_sha256"] = hashlib.sha256(fm_blob).hexdigest()
    (out_dir / "frozen_selective_manifest.json").write_text(
        json.dumps(frozen_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # ---- Variance-Reduced EvalMath Pilot (60 disjoint independent pilot_v2 roots x 3 counterbalanced reps) ----
    print(
        f"[GYM-02 Pilot] Running variance-reduced pilot on {args.pilot_roots} disjoint roots "
        f"({len(pilot_suite)} formulas x {args.pilot_reps} counterbalanced reps, workers={args.workers})...",
        flush=True,
    )
    pilot_records, pilot_interv, pilot_mismatches, worker_rss = _evaluate_split_repeated(
        pilot_suite,
        reps=args.pilot_reps,
        workers=args.workers,
        tuned_baselines=tuned_baselines,
        sel_ctrl=sel_ctrl,
        matched_rates=matched_rates,
        keep_full_receipts=False,
        label="GYM-02 Pilot",
    )
    assert pilot_mismatches == 0, f"Verdict mismatch detected in pilot: {pilot_mismatches}"

    # Root-paired aggregation over formula-averaged repeated timings
    root_tuned = _root_paired_means_from_repeated(pilot_records, "tuned_static")
    root_sham = _root_paired_means_from_repeated(pilot_records, "sham_static_twin")
    root_sel = _root_paired_means_from_repeated(pilot_records, "selective_deliberation")
    root_fam_static = _root_paired_means_from_repeated(pilot_records, "family_routed_static")
    root_direct = _root_paired_means_from_repeated(pilot_records, "direct_exact")
    root_prog = _root_paired_means_from_repeated(pilot_records, "progress_control")
    root_rand_iv = _root_paired_means_from_repeated(pilot_records, "matched_random_intervention")

    pilot_rows = []
    for rid in sorted(root_tuned):
        b = root_tuned[rid]
        s = root_sel[rid]
        tw = root_sham[rid]
        eff = (b - s) / max(b, 1e-9)
        sham_eff = (b - tw) / max(b, 1e-9)
        pilot_rows.append(
            {
                "unit_id": rid,
                "paired_effect": _fmt_frac(eff),
                "sham_effects": [_fmt_frac(sham_eff)],
                "tuned_static_ms": b,
                "selective_ms": s,
                "sham_twin_ms": tw,
            }
        )

    mean_pilot_eff = float(np.mean([float(r["paired_effect"]) for r in pilot_rows]))
    target_eff_str = _fmt_frac(max(0.05, mean_pilot_eff))

    evalmath_spec = {
        "schema_version": 1,
        "experiment_id": "TRMP-LDT-FALLBACK-GYM-02-SELECTIVE",
        "independent_unit": "generator_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": target_eff_str,
        "measurement_resolution": "0.005",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 5,
        "confirm_units_planned": args.confirm_roots,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": [
            {"unit_id": r["unit_id"], "paired_effect": r["paired_effect"], "sham_effects": r["sham_effects"]}
            for r in pilot_rows
        ],
    }
    preflight_res = evalmath_preflight(evalmath_spec)
    (out_dir / "evalmath_preflight_gym02.json").write_text(
        json.dumps(
            {
                "spec_summary": {k: v for k, v in evalmath_spec.items() if k != "pilot"},
                "variance_reduction": {
                    "pilot_reps_per_formula": args.pilot_reps,
                    "counterbalanced_policy_order": True,
                    "fixed_solver_config": "pysat_cadical195_drat_single_thread",
                    "root_paired_aggregation": "mean_over_reps_per_formula_then_root_mean",
                },
                "preflight": preflight_res,
                "pilot_root_means": pilot_rows,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[GYM-02 EvalMath Preflight] decision={preflight_res['decision']}, "
        f"reasons={preflight_res['reasons']}, mean_pilot_eff={preflight_res['mean_pilot_effect']*100:+.2f}%, "
        f"sham_floor={preflight_res['upper_sham_quantile']}, req_worlds={preflight_res['approx_worlds_for_80pct_power']}",
        flush=True,
    )

    # Summarize all 7 pilot comparators
    by_pol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in pilot_records:
        by_pol[r["policy"]].append(r)
    pilot_policy_summaries = {pol: summarize_policy_records(recs) for pol, recs in sorted(by_pol.items())}

    pilot_paired = {
        "selective_vs_tuned_static": paired_root_analysis(root_tuned, root_sel, min_relative_saving=0.05),
        "selective_vs_family_routed_static": paired_root_analysis(root_fam_static, root_sel, min_relative_saving=0.05),
        "selective_vs_direct_exact": paired_root_analysis(root_direct, root_sel, min_relative_saving=0.05),
        "selective_vs_progress_control": paired_root_analysis(root_prog, root_sel, min_relative_saving=0.05),
        "selective_vs_matched_random": paired_root_analysis(root_rand_iv, root_sel, min_relative_saving=0.05),
        "tuned_static_vs_direct_exact": paired_root_analysis(root_direct, root_tuned, min_relative_saving=0.05),
        "family_routed_static_vs_tuned_static": paired_root_analysis(root_tuned, root_fam_static, min_relative_saving=0.05),
        "sham_twin_vs_tuned_static": paired_root_analysis(root_tuned, root_sham, min_relative_saving=0.05),
    }

    # HARD EVALMATH PREFLIGHT GATE BEFORE ANY NEW CONFIRMATION!
    confirmation_executed = False
    confirmation_blocked = False
    block_reason = None
    confirm_summary: Optional[Dict[str, Any]] = None
    registration: Optional[Dict[str, Any]] = None

    try:
        enforce_evalmath_preflight_gate(preflight_res)
    except EvalMathPreflightBlockedError as exc:
        confirmation_blocked = True
        block_reason = str(exc)
        print(f"[GYM-02 HARD GATE] {block_reason}", flush=True)
        print("[GYM-02 HARD GATE] Stopping campaign cleanly; confirm_v2 roots remain 100% SEALED UNTOUCHED.", flush=True)

    if not confirmation_blocked:
        # Preflight PASSED -> lock prospective registration and evaluate fresh confirm_v2 roots!
        # Root 0 was generated by historical tests; never reuse it as confirmation.
        confirm_root_indices = list(range(1, args.confirm_roots + 1))
        registration = make_prospective_registration(
            frozen_manifest_sha256=frozen_manifest["manifest_sha256"],
            preflight_result=preflight_res,
            confirm_roots=confirm_root_indices,
            families=FAMILIES,
        )
        registration["confirm_seed_base"] = 9_000_000
        registration["confirm_split"] = "confirm_v2"
        registration["experiment_id"] = "TRMP-LDT-FALLBACK-GYM-02-SELECTIVE"
        registration["secondary_comparators"] = [p for p in GYM02_POLICIES if p not in ("tuned_static", "selective_deliberation")]
        registration = seal_registration(registration)
        (out_dir / "prospective_registration_gym02.json").write_text(
            json.dumps(registration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        confirm_suite = build_root_suite("confirm_v2", confirm_root_indices, include_unseen=True, confirmation_registration=registration)
        confirm_hashes = {x.formula_sha256 for x in confirm_suite}
        assert confirm_hashes.isdisjoint(dev_hashes | cal_hashes | pilot_hashes)

        print(f"[GYM-02 Confirm] Preflight PASSED! Running confirm_v2 on {len(confirm_suite)} fresh formulas...", flush=True)
        conf_recs, conf_interv, conf_mm, wrss_c = _evaluate_split_repeated(
            confirm_suite,
            reps=args.confirm_reps,
            workers=args.workers,
            tuned_baselines=tuned_baselines,
            sel_ctrl=sel_ctrl,
            matched_rates=matched_rates,
            keep_full_receipts=False,
            label="GYM-02 Confirm",
        )
        worker_rss = max(worker_rss, wrss_c)
        confirmation_executed = True
        c_by_pol: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in conf_recs:
            c_by_pol[r["policy"]].append(r)
        c_summaries = {pol: summarize_policy_records(recs) for pol, recs in sorted(c_by_pol.items())}
        c_root_tuned = _root_paired_means_from_repeated(conf_recs, "tuned_static")
        c_root_sel = _root_paired_means_from_repeated(conf_recs, "selective_deliberation")
        c_paired = paired_root_analysis(c_root_tuned, c_root_sel, min_relative_saving=0.05)
        confirm_summary = {
            "n_formulas": len(confirm_suite),
            "reps": args.confirm_reps,
            "mismatches": conf_mm,
            "interventions": conf_interv,
            "policy_summaries": c_summaries,
            "paired_selective_vs_tuned_static": c_paired,
        }

    # Save pilot summary & compact paired-root pilot receipts
    peak_rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    total_wall_s = time.perf_counter() - w0
    total_cpu_s = time.process_time() - c0

    # Save compact root-level pilot table
    (out_dir / "pilot_root_receipts_gym02.jsonl").write_text(
        "".join(
            json.dumps(
                {
                    "root_id": rid,
                    "tuned_static_ms": root_tuned[rid],
                    "sham_static_twin_ms": root_sham[rid],
                    "family_routed_static_ms": root_fam_static[rid],
                    "direct_exact_ms": root_direct[rid],
                    "progress_control_ms": root_prog[rid],
                    "matched_random_intervention_ms": root_rand_iv[rid],
                    "selective_deliberation_ms": root_sel[rid],
                },
                separators=(",", ":"),
            )
            + "\n"
            for rid in sorted(root_tuned)
        ),
        encoding="utf-8",
    )

    final_verdict = "REDESIGN_OR_PILOT_ONLY"
    if confirmation_executed and confirm_summary is not None:
        cp = confirm_summary["paired_selective_vs_tuned_static"]
        sel_p95 = confirm_summary["policy_summaries"]["selective_deliberation"]["p95_cpu_ms"]
        st_p95 = confirm_summary["policy_summaries"]["tuned_static"]["p95_cpu_ms"]
        if (
            cp["aggregate_rel_saving"] >= 0.05
            and cp["ci95_t_rel_saving"][0] > 0.0
            and (sel_p95 / max(st_p95, 1e-9)) <= 1.05
            and confirm_summary["mismatches"] == 0
        ):
            final_verdict = "PROSPECTIVE_CONFIRMATION_PASSED"

    summary = {
        "schema": "TRMP-LDT-FALLBACK-GYM-02/campaign_summary/v1",
        "deployment_reference_policy": "tuned_static",
        "learned_policy_status": "promoted" if final_verdict == "PROSPECTIVE_CONFIRMATION_PASSED" else "experimental_only",
        "final_gate_verdict": final_verdict,
        "confirmation_blocked_by_evalmath_preflight": confirmation_blocked,
        "confirmation_block_reason": block_reason,
        "confirmation_executed": confirmation_executed,
        "confirm_v2_roots_touched": args.confirm_roots if confirmation_executed else 0,
        "environment": {
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "workers": args.workers,
            "max_workers_cap": 3,
            "ram_cap_gib": 6.0,
            "peak_rss_kib": peak_rss_kib,
            "peak_rss_mib": round(peak_rss_kib / 1024.0, 2),
            "worker_peak_rss_kib": worker_rss,
            "aggregate_estimated_peak_rss_mib": round((peak_rss_kib + args.workers * worker_rss) / 1024.0, 2),
            "wall_s": round(total_wall_s, 3),
            "coordinator_cpu_s": round(total_cpu_s, 3),
        },
        "custody": {
            "gym01_confirm_reclassified_exposed": True,
            "confirm_v2_sealed_untouched": not confirmation_executed,
            "reserved_seeds_610000_610063_untouched": True,
            "arg03n_seal_untouched": True,
            "phase_hints_compute_spent": 0,
            "unrestricted_ridge_voi_compute_spent": 0,
            "cross_split_hash_overlap": 0,
            "pilot_verdict_mismatches": pilot_mismatches,
        },
        "controller_overhead": {
            "fit_cpu_ms": round(sel_ctrl.fit_cpu_ns / 1e6, 3),
            "calibration_cpu_ms": round(sel_ctrl.calibration_cpu_ns / 1e6, 3),
            "selected_no_intervention_mode": sel_ctrl.no_intervention_mode,
            "pilot_intervention_counts": pilot_interv,
            "matched_random_rates": matched_rates,
        },
        "frozen_manifest_sha256": frozen_manifest["manifest_sha256"],
        "evalmath_preflight": preflight_res,
        "pilot_policy_summaries": pilot_policy_summaries,
        "pilot_paired_root_comparisons": pilot_paired,
        "confirm_v2_summary": confirm_summary,
    }
    (out_dir / "gym02_campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print("\n=== GYM-02 SUMMARY ===", flush=True)
    print(f"Final Gate Verdict: {final_verdict} (confirmation_blocked={confirmation_blocked}, confirm_v2_touched={summary['confirm_v2_roots_touched']})", flush=True)
    print(f"EvalMath Preflight: {preflight_res['decision']} | mean_pilot_eff={preflight_res['mean_pilot_effect']*100:+.2f}% | sham_floor={preflight_res['upper_sham_quantile']}", flush=True)
    for pol in GYM02_POLICIES:
        s = pilot_policy_summaries[pol]
        print(f"  {pol:28s} mean={s['mean_cpu_ms']:7.3f}ms p50={s['p50_cpu_ms']:6.3f}ms p95={s['p95_cpu_ms']:7.3f}ms flips={s['mean_flips']:6.1f}", flush=True)
    print(f"Wall={total_wall_s:.1f}s | Peak RSS={peak_rss_kib/1024:.1f} MiB (est agg {summary['environment']['aggregate_estimated_peak_rss_mib']:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
