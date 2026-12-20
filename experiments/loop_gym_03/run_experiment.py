"""Reproducible CPU-only runner for Loop Gym 03 (7 arms x 4 seeds, Lean 4.19.0 certified)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import shutil
from statistics import mean
import subprocess
import threading
import time
from typing import Any

import torch

from research_gym.loop_gym import horn, report
from research_gym.loop_gym.__main__ import sample_rss
from research_gym.skill_infusion import loop03, probe
from research_gym.skill_infusion.__main__ import replay_rows


def _resolve_lean(requested: str | None) -> str:
    if requested:
        if Path(requested).exists() or shutil.which(requested):
            return requested
        raise FileNotFoundError(f"Lean executable not found: {requested}")
    on_path = shutil.which("lean")
    if on_path:
        return on_path
    # Check standard elan toolchain installation without leaking path into outputs
    home = Path.home()
    candidates = [
        home / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0" / "bin" / "lean.exe",
        home / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0" / "bin" / "lean",
        Path("D:/lean_cgrt/toolchains/lean-4.19.0-windows/bin/lean.exe"),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    raise FileNotFoundError("Lean 4.19.0 not found on PATH or in standard elan toolchain locations")


def _paired_root_counts(results: list[dict[str, Any]], arm: str, ref: str, depth: int) -> dict[str, int]:
    """Paired outcomes: (1) seed-averaged per root (matching loop_gym_02), and (2) per (seed, root) pairs."""
    n_rows = len(results[0]["evaluations"][arm])
    root_better = root_worse = root_tied = 0
    obs_rescued = obs_regressed = obs_tied = 0
    for i in range(n_rows):
        if results[0]["evaluations"][arm][i]["depth"] != depth:
            continue
        a_vals = [int(bool(r["evaluations"][arm][i]["path"])) for r in results]
        b_vals = [int(bool(r["evaluations"][ref][i]["path"])) for r in results]
        ma, mb = mean(a_vals), mean(b_vals)
        if ma > mb:
            root_better += 1
        elif ma < mb:
            root_worse += 1
        else:
            root_tied += 1
        for x, y in zip(a_vals, b_vals):
            if x > y:
                obs_rescued += 1
            elif x < y:
                obs_regressed += 1
            else:
                obs_tied += 1
    return {
        "roots_improved": root_better,
        "roots_regressed": root_worse,
        "roots_tied": root_tied,
        "obs_rescued": obs_rescued,
        "obs_regressed": obs_regressed,
        "obs_tied": obs_tied,
    }


def write_metrics_csv(results: list[dict[str, Any]], path: Path) -> None:
    fields = [
        "seed", "arm", "depth", "roots", "solved", "solved_pct", "live",
        "rescued_vs_frozen", "lost_vs_frozen", "rescued_vs_scores", "lost_vs_scores",
        "expansions", "mean_expansions",
        "admitted_r1", "admitted_r2", "pairs_r1", "pairs_r2",
        "search_rescues_r1", "search_rescues_r2",
        "checks_total", "extra_fallback_checks", "curation_expansions",
        "keep_leak_subspace_f64", "keep_leak_full_f64", "keep_leak_subspace_f32",
        "relative_write", "early_invariant",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for r in results:
            frozen_rows = r["evaluations"]["frozen"]
            scores_rows = r["evaluations"]["scores"]
            for arm in loop03.ARMS_03:
                rows = r["evaluations"][arm]
                logs = [e for e in r["rounds"] if e["arm"] == arm]
                checks_total = sum(e["checks_total"] for e in logs)
                extra_fb = sum(e["extra_fallback_checks"] for e in logs)
                cur_exp = sum(e["curation_expansions"] for e in logs)
                admitted = [e["eligible"] for e in logs] or [0, 0]
                pairs_used = [e["pairs_used"] for e in logs] or [0, 0]
                rescues_sel = [e["search_rescues_selected"] for e in logs] or [0, 0]
                last_u = logs[-1]["update"] if logs else {}
                early_inv = all(e["early_invariant"] for e in logs) if logs else True
                for d in (4, 7):
                    outcomes = [x for x in rows if x["depth"] == d]
                    f_out = [x for x in frozen_rows if x["depth"] == d]
                    s_out = [x for x in scores_rows if x["depth"] == d]
                    hits = [bool(x["path"]) for x in outcomes]
                    df = [int(a) - int(bool(b["path"])) for a, b in zip(hits, f_out, strict=True)]
                    ds = [int(a) - int(bool(b["path"])) for a, b in zip(hits, s_out, strict=True)]
                    exp_sum = sum(x["expansions"] for x in outcomes)
                    writer.writerow([
                        r["seed"], arm, d, len(hits), sum(hits), f"{100.0 * sum(hits) / len(hits):.4f}",
                        sum(x["live"] for x in outcomes),
                        df.count(1), df.count(-1), ds.count(1), ds.count(-1),
                        exp_sum, f"{exp_sum / len(hits):.4f}",
                        admitted[0], admitted[1], pairs_used[0], pairs_used[1],
                        rescues_sel[0], rescues_sel[1],
                        checks_total, extra_fb, cur_exp,
                        f"{last_u.get('keep_leak_subspace_f64', 0.0):.3e}",
                        f"{last_u.get('keep_leak_full_f64', 0.0):.3e}",
                        f"{last_u.get('keep_leak_subspace_f32', 0.0):.3e}",
                        f"{last_u.get('relative_write', 0.0):.6f}",
                        int(early_inv),
                    ])


def build_summary(
    cfg: loop03.Settings03,
    results: list[dict[str, Any]],
    disjoint_receipt: dict[str, int],
    eval_lean: dict[str, Any] | None,
    lean_version: str,
    wall_s: float,
    peak_rss: int,
    records_sha256: str,
) -> dict[str, Any]:
    arm_summaries: dict[str, Any] = {}
    for arm in loop03.ARMS_03:
        d4_solved_by_seed = []
        d7_solved_by_seed = []
        d4_exp_by_seed = []
        d7_exp_by_seed = []
        d7_live_by_seed = []
        keep_leaks_sub64 = []
        keep_leaks_full64 = []
        keep_leaks_sub32 = []
        rel_writes = []
        early_invs = []
        eligible_total = 0
        pairs_total = 0
        checks_total = 0
        extra_fb_total = 0
        search_rescues_total = 0

        for r in results:
            d4 = [x for x in r["evaluations"][arm] if x["depth"] == 4]
            d7 = [x for x in r["evaluations"][arm] if x["depth"] == 7]
            d4_solved_by_seed.append(sum(bool(x["path"]) for x in d4))
            d7_solved_by_seed.append(sum(bool(x["path"]) for x in d7))
            d4_exp_by_seed.append(mean(x["expansions"] for x in d4))
            d7_exp_by_seed.append(mean(x["expansions"] for x in d7))
            d7_live_by_seed.append(sum(x["live"] for x in d7))
            logs = [e for e in r["rounds"] if e["arm"] == arm]
            if logs:
                eligible_total += sum(e["eligible"] for e in logs)
                pairs_total += sum(e["pairs_used"] for e in logs)
                checks_total += sum(e["checks_total"] for e in logs)
                extra_fb_total += sum(e["extra_fallback_checks"] for e in logs)
                search_rescues_total += sum(e["search_rescues_selected"] for e in logs)
                keep_leaks_sub64.append(max(e["update"]["keep_leak_subspace_f64"] for e in logs))
                keep_leaks_full64.append(max(e["update"]["keep_leak_full_f64"] for e in logs))
                keep_leaks_sub32.append(max(e["update"]["keep_leak_subspace_f32"] for e in logs))
                rel_writes.append(logs[-1]["update"]["relative_write"])
                early_invs.append(all(e["early_invariant"] for e in logs))

        n_eval = cfg.evaluation
        n_seeds = len(results)
        d4_pct = 100.0 * sum(d4_solved_by_seed) / (n_eval * n_seeds)
        d7_pct = 100.0 * sum(d7_solved_by_seed) / (n_eval * n_seeds)
        d7_live_pct = 100.0 * sum(d7_live_by_seed) / (n_eval * n_seeds)

        arm_summaries[arm] = {
            "label": loop03.ARM_LABELS[arm],
            "depth4_solved_pct": round(d4_pct, 4),
            "depth4_solved_by_seed": d4_solved_by_seed,
            "depth4_mean_expansions": round(mean(d4_exp_by_seed), 4),
            "depth4_vs_frozen": _paired_root_counts(results, arm, "frozen", 4),
            "depth7_solved_pct": round(d7_pct, 4),
            "depth7_solved_by_seed": d7_solved_by_seed,
            "depth7_live_top1_pct": round(d7_live_pct, 4),
            "depth7_mean_expansions": round(mean(d7_exp_by_seed), 4),
            "depth7_vs_frozen": _paired_root_counts(results, arm, "frozen", 7),
            "depth7_vs_scores": _paired_root_counts(results, arm, "scores", 7),
            "qualified_pairs_total": eligible_total,
            "certified_pairs_used_total": pairs_total,
            "search_rescues_selected_total": search_rescues_total,
            "checks_total": checks_total,
            "extra_fallback_checks_total": extra_fb_total,
            "max_keep_leak_subspace_f64": max(keep_leaks_sub64) if keep_leaks_sub64 else 0.0,
            "max_keep_leak_full_f64": max(keep_leaks_full64) if keep_leaks_full64 else 0.0,
            "max_keep_leak_subspace_f32": max(keep_leaks_sub32) if keep_leaks_sub32 else 0.0,
            "mean_relative_write": round(mean(rel_writes), 6) if rel_writes else 0.0,
            "early_visit_invariant": all(early_invs) if early_invs else True,
        }

    # Add relative deltas in percentage points
    frozen_d4 = arm_summaries["frozen"]["depth4_solved_pct"]
    frozen_d7 = arm_summaries["frozen"]["depth7_solved_pct"]
    scores_d7 = arm_summaries["scores"]["depth7_solved_pct"]
    sham_d7 = arm_summaries["correctable_sham"]["depth7_solved_pct"]
    for arm, s in arm_summaries.items():
        s["depth4_delta_vs_frozen_pp"] = round(s["depth4_solved_pct"] - frozen_d4, 4)
        s["depth7_delta_vs_frozen_pp"] = round(s["depth7_solved_pct"] - frozen_d7, 4)
        s["depth7_delta_vs_scores_pp"] = round(s["depth7_solved_pct"] - scores_d7, 4)

    # Aggregate Lean 4.19.0 training certification counts across all seeds
    train_lean: dict[str, int] = {}
    for r in results:
        for k, v in r["lean_training_theorems"].items():
            train_lean[k] = train_lean.get(k, 0) + int(v)

    # Honest exploratory decision gate (no auto-promotion without sealed confirmation)
    gate_candidates = {}
    for arm in ("correctable_tied", "correctable_bpd", "correctable_late_bpd"):
        s = arm_summaries[arm]
        d7_beats_frozen_5pp = s["depth7_delta_vs_frozen_pp"] >= 5.0
        d7_beats_scores = s["depth7_solved_pct"] > scores_d7
        d7_beats_sham = s["depth7_solved_pct"] > sham_d7
        d4_retained = s["depth4_delta_vs_frozen_pp"] >= -2.0
        bpd_ok = (s["max_keep_leak_subspace_f64"] <= 1e-12) if "bpd" in arm else True
        early_ok = s["early_visit_invariant"] if "late" in arm else True
        gate_candidates[arm] = {
            "depth7_gain_ge_5pp_vs_frozen": d7_beats_frozen_5pp,
            "depth7_beats_scores": d7_beats_scores,
            "depth7_beats_sham": d7_beats_sham,
            "depth4_retention_loss_le_2pp": d4_retained,
            "bpd_keep_leak_le_1e12": bpd_ok,
            "early_visit_invariant": early_ok,
            "all_exploratory_criteria_met": all([
                d7_beats_frozen_5pp, d7_beats_scores, d7_beats_sham, d4_retained, bpd_ok, early_ok
            ]),
        }

    return {
        "experiment": "loop_gym_03",
        "config": asdict(cfg),
        "disjointness": disjoint_receipt,
        "arms": arm_summaries,
        "lean": {
            "version": lean_version,
            "training_theorems": train_lean,
            "evaluation": eval_lean,
        },
        "decision_gate": {
            "criteria": {
                "depth7_min_gain_vs_frozen_pp": 5.0,
                "depth7_must_beat_scores": True,
                "depth7_must_beat_sham": True,
                "depth4_max_retention_loss_pp": 2.0,
                "bpd_max_keep_leak_subspace_f64": 1e-12,
                "late_only_early_visit_invariant": True,
                "lean_zero_failures": True,
            },
            "per_arm": gate_candidates,
            "any_arm_passed_exploratory_gate": any(v["all_exploratory_criteria_met"] for v in gate_candidates.values()),
            "promotion_authorized": False,
            "note": "Development pilot without sealed confirmation cohort; bundles remain opt-in (enable=False default).",
        },
        "runtime": {
            "wall_s": round(wall_s, 3),
            "peak_tree_rss_bytes": peak_rss,
            "records_sha256": records_sha256,
            "torch": torch.__version__,
            "python": platform.python_version(),
        },
    }


def _worker_run(args_tuple):
    cfg, seed, lean, out, data = args_tuple
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    return loop03.run_seed03(cfg, seed, lean, out, data=data)


def run_study(cfg: loop03.Settings03, out: Path, workers: int, lean: str | None) -> dict[str, Any]:
    if not 1 <= workers <= len(cfg.seeds):
        raise ValueError("choose between 1 and len(seeds) workers")
    lean_bin = _resolve_lean(lean) if lean != "none" else None
    lean_version = (
        subprocess.check_output([lean_bin, "--version"], text=True).strip()
        if lean_bin else "disabled"
    )
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    data, disjoint_receipt = loop03.dataset03(cfg, check_prior_disjoint=True)

    pkg_dir = Path(loop03.__file__).parent
    source_files = [p for p in pkg_dir.iterdir() if p.suffix in (".py", ".lean")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source_files)}
    plan = {
        "config": asdict(cfg),
        "workers": workers,
        "disjointness": disjoint_receipt,
        "hashes": hashes,
        "lean": lean_version,
        "torch": torch.__version__,
        "python": platform.python_version(),
    }
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8", newline="\n")

    stats: dict[str, Any] = {}
    stop = threading.Event()
    monitor = threading.Thread(target=sample_rss, args=(stop, stats), daemon=True)
    monitor.start()
    try:
        if workers == 1:
            results = [_worker_run((cfg, seed, lean_bin, out, data)) for seed in cfg.seeds]
        else:
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                jobs = [pool.submit(_worker_run, (cfg, seed, lean_bin, out, data)) for seed in cfg.seeds]
                results = [job.result() for job in jobs]
        raw = json.dumps(results, separators=(",", ":"), allow_nan=False).encode("utf-8")
        (out / "records.json.gz").write_bytes(gzip.compress(raw, mtime=0))
        records_sha256 = hashlib.sha256(raw).hexdigest()
        eval_lean = report.certify(replay_rows(results), lean_bin) if lean_bin else None
    finally:
        stop.set()
        monitor.join()

    wall_s = time.perf_counter() - start
    write_metrics_csv(results, out / "metrics.csv")
    summary = build_summary(
        cfg, results, disjoint_receipt, eval_lean, lean_version,
        wall_s, int(stats.get("peak_tree_rss_bytes", 0)), records_sha256,
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path(__file__).parent)
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--lean", default=None, help="Lean 4.19.0 executable (auto-detected if omitted; 'none' to skip)")
    cli.add_argument("--seeds", type=int, nargs="+", default=list(loop03.Settings03.seeds))
    cli.add_argument("--namespace", default=loop03.Settings03.namespace)
    cli.add_argument("--proposals", type=int, default=loop03.Settings03.proposals)
    cli.add_argument("--pairs", type=int, default=loop03.Settings03.pairs)
    cli.add_argument("--evaluation", type=int, default=loop03.Settings03.evaluation)
    cli.add_argument("--smoke", action="store_true", help="fast 1-seed check")
    args = cli.parse_args()
    if args.smoke:
        cfg = loop03.Settings03(
            namespace=args.namespace + "-smoke",
            seeds=(17,),
            evaluation=64,
            proposals=args.proposals,
            pairs=args.pairs,
        )
        workers = 1
    else:
        cfg = loop03.Settings03(
            namespace=args.namespace,
            seeds=tuple(args.seeds),
            proposals=args.proposals,
            pairs=args.pairs,
            evaluation=args.evaluation,
        )
        workers = min(args.workers, len(cfg.seeds))
    summary = run_study(cfg, args.out, workers, args.lean)
    print(json.dumps(summary["arms"], indent=2))
    print("Lean:", json.dumps(summary["lean"], indent=2))
    print("Gate:", json.dumps(summary["decision_gate"], indent=2))
    print(f"Total wall_s: {summary['runtime']['wall_s']}s")


if __name__ == "__main__":
    main()
