"""GPU/CPU Campaign Runner & Statistical Audit for TRM + LDT BPD Steering Benches.

Supports:
- ``calibrate``: Fast baseline calibration on TRM and LDT across tasks to verify GPU speed
  and non-trivial accuracy/extrapolation headroom.
- ``campaign1``: Multi-seed 11-arm BPD Mechinterp-Steering Tournament on BOTH TRM Bench and
  LDT Bench across multiple tasks with paired initializations, matched shams, depth
  extrapolation (S=1,2,4,6,8,12), and full post-training BPD mechanistic diagnostics.
- ``campaign2_64root``: High-power 64-independent-root showdown of top mechanisms vs
  baseline & matched shams with strict EvalMath preflight execution (``--strict --report``)
  and bootstrap/sign-flip statistics.
- ``campaign3_adaptive_scale``: Closed-loop BPD-triggered adaptive curriculum (TF-02E test),
  orthogonal mechanism composition (``S7_combo_steer``), and 2M-5M parameter scale check.

All runs are strictly development-only (``sealed_heldout_accessed = False``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch

from .batched import train_batched_roots_arm
from .bpd_engine import build_evalmath_pilot_spec
from .models import BenchModelSpec, build_bench_model
from .steering import ALL_STEERING_ARMS, SteeringTrainConfig, train_and_evaluate_arm
from .tasks import build_task_bundle


EVALMATH_PREFLIGHT_SCRIPT = Path(
    os.environ.get(
        "EVALMATH_PREFLIGHT",
        str(Path.home() / ".gemini" / "antigravity" / "scratch" / "EvalMath-pinned" / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"),
    )
)


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = sum(vals) / len(vals)
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return m, sd


def paired_sign_flip_pvalue(diffs: list[float], n_perm: int = 4096, seed: int = 2026) -> float:
    """Two-sided exact/Monte Carlo paired sign-flip p-value over independent roots."""
    n = len(diffs)
    if n == 0:
        return 1.0
    obs = abs(sum(diffs) / n)
    if obs <= 1e-12:
        return 1.0
    if n <= 12:
        # Exact enumeration of all 2^n sign assignments
        total = 1 << n
        ge = 0
        for mask in range(total):
            s = 0.0
            for i, d in enumerate(diffs):
                s += d if ((mask >> i) & 1) else -d
            if abs(s / n) >= obs - 1e-12:
                ge += 1
        return ge / total
    gen = torch.Generator().manual_seed(seed)
    t = torch.tensor(diffs, dtype=torch.float64)
    signs = torch.where(torch.randint(0, 2, (n_perm, n), generator=gen) == 1, 1.0, -1.0).double()
    perm_means = (signs * t.unsqueeze(0)).mean(dim=1).abs()
    ge = int((perm_means >= obs - 1e-12).sum().item())
    return (ge + 1) / (n_perm + 1)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 4000, seed: int = 2026) -> tuple[float, float]:
    n = len(diffs)
    if n < 2:
        v = diffs[0] if diffs else 0.0
        return v, v
    gen = torch.Generator().manual_seed(seed)
    t = torch.tensor(diffs, dtype=torch.float64)
    idx = torch.randint(0, n, (n_boot, n), generator=gen)
    means = t[idx].mean(dim=1).sort().values
    lo = float(means[int(0.025 * n_boot)].item())
    hi = float(means[int(0.975 * n_boot)].item())
    return lo, hi


def _make_base_spec(arch: str, d_model: int = 128, n_layers: int = 2, n_heads: int = 4, ffn_dim: int = 352, n_inner: int = 2) -> BenchModelSpec:
    return BenchModelSpec(
        name=f"{arch}_d{d_model}_l{n_layers}",
        arch_family=arch,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        ffn_dim=ffn_dim,
        n_inner=n_inner,
        t_cycles=1,
        supervision_steps=4,
        grad_schedule="full_bptt",
        v2c_components=32,
        v2c_max_passes=16,
        lattice_mode="gated_revision",
        use_initial_lattice=True,
    )


def _paired_init_state(spec: BenchModelSpec, seed: int, device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    m = build_bench_model(spec).to(device)
    return {k: v.detach().clone() for k, v in m.state_dict().items()}


def summarize_arm_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    def _collect(fn) -> tuple[float, float]:
        vals = [float(fn(r)) for r in runs]
        return _mean_sd(vals)

    ex4_m, ex4_s = _collect(lambda r: r["metrics"]["final_exact_train_depth"])
    ex8_m, ex8_s = _collect(lambda r: r["metrics"]["final_exact_d8"])
    ex12_m, ex12_s = _collect(lambda r: r["metrics"]["final_exact_d12"])
    drop8_m, drop8_s = _collect(lambda r: r["metrics"]["extrap_drop_4_to_8"])
    drop12_m, drop12_s = _collect(lambda r: r["metrics"]["extrap_drop_4_to_12"])
    auc_m, auc_s = _collect(lambda r: r["metrics"]["exact_auc"])
    wall_m, _ = _collect(lambda r: r["compute"]["train_wall_s"])
    fwd_m, _ = _collect(lambda r: r["compute"]["total_fwd_passes"])

    out: dict[str, Any] = {
        "n_seeds": len(runs),
        "param_count": runs[0]["param_count"] if runs else 0,
        "exact_d4_mean": round(ex4_m, 5),
        "exact_d4_sd": round(ex4_s, 5),
        "exact_d8_mean": round(ex8_m, 5),
        "exact_d8_sd": round(ex8_s, 5),
        "exact_d12_mean": round(ex12_m, 5),
        "exact_d12_sd": round(ex12_s, 5),
        "extrap_drop_4_to_8_mean": round(drop8_m, 5),
        "extrap_drop_4_to_12_mean": round(drop12_m, 5),
        "exact_auc_mean": round(auc_m, 5),
        "exact_auc_sd": round(auc_s, 5),
        "mean_wall_s": round(wall_m, 3),
        "mean_fwd_passes": round(fwd_m, 1),
    }

    if runs and runs[0].get("bpd_diagnostics"):
        z_ex_m, z_ex_s = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["z_excess"])
        z_sh_m, _ = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["mean_sham_shift"])
        z_d8_m, _ = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["mean_donor_shift_d8"])
        u_cor_m, u_cor_s = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["unaffected_corruption"])
        u_kl_m, _ = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["unaffected_kl"])
        sel_m, sel_s = _collect(lambda r: r["bpd_diagnostics"]["z_channel"]["selectivity_score"])
        sec_ex_m, _ = _collect(lambda r: r["bpd_diagnostics"]["secondary_channel"]["excess"])
        cos13_m, _ = _collect(lambda r: r["bpd_diagnostics"]["cross_depth"]["z_cos_p1_p3"])
        cos37_m, _ = _collect(lambda r: r["bpd_diagnostics"]["cross_depth"]["z_cos_p3_p7"])
        wsr_m, _ = _collect(lambda r: r["bpd_diagnostics"]["weights"]["mean_stable_rank"])
        all_geom = all(r["bpd_diagnostics"]["z_channel"]["geometry_admitted"] for r in runs)
        out["bpd"] = {
            "z_excess_mean": round(z_ex_m, 5),
            "z_excess_sd": round(z_ex_s, 5),
            "z_sham_mean": round(z_sh_m, 5),
            "z_donor_shift_d8_mean": round(z_d8_m, 5),
            "unaffected_corruption_mean": round(u_cor_m, 5),
            "unaffected_corruption_sd": round(u_cor_s, 5),
            "unaffected_kl_mean": round(u_kl_m, 5),
            "selectivity_mean": round(sel_m, 5),
            "selectivity_sd": round(sel_s, 5),
            "secondary_excess_mean": round(sec_ex_m, 5),
            "z_cos_p1_p3_mean": round(cos13_m, 5),
            "z_cos_p3_p7_mean": round(cos37_m, 5),
            "weight_stable_rank_mean": round(wsr_m, 3),
            "all_geometry_admitted": all_geom,
        }
        if runs[0]["bpd_diagnostics"].get("weight_ablation"):
            ab_gap_m, _ = _collect(lambda r: r["bpd_diagnostics"]["weight_ablation"]["svd_vs_random_necessity_gap"])
            ab_top4_m, _ = _collect(lambda r: r["bpd_diagnostics"]["weight_ablation"]["top4_svd_ablation_drop"])
            out["bpd"]["top4_ablation_drop_mean"] = round(ab_top4_m, 5)
            out["bpd"]["svd_vs_rand_gap_mean"] = round(ab_gap_m, 5)
    return out


def run_evalmath_preflight(pilot_spec: dict[str, Any], pilot_path: Path, report_path: Path) -> dict[str, Any]:
    pilot_path.parent.mkdir(parents=True, exist_ok=True)
    pilot_path.write_text(json.dumps(pilot_spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not EVALMATH_PREFLIGHT_SCRIPT.exists():
        return {"error": f"EvalMath preflight script missing at {EVALMATH_PREFLIGHT_SCRIPT}"}
    proc = subprocess.run(
        [
            sys.executable,
            str(EVALMATH_PREFLIGHT_SCRIPT),
            "--pilot",
            str(pilot_path),
            "--out",
            str(report_path),
            "--strict",
            "--report",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return {"exit_code": proc.returncode, "stderr": proc.stderr.strip(), "report": report}


def cmd_calibrate(args: argparse.Namespace) -> None:
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = args.tasks.split(",")
    cache_dir = out_dir / ".bundle_cache"
    results: dict[str, Any] = {
        "device": str(dev),
        "cuda_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "runs": {},
    }
    for task in tasks:
        bundle = build_task_bundle(task, n_train=512, n_dev_diag=64, n_dev_eval=64, seed_offset=0, cache_dir=cache_dir)
        results["runs"][task] = {}
        for arch in ("trm", "ldt"):
            spec = _make_base_spec(arch, d_model=args.d_model, n_layers=args.n_layers, ffn_dim=args.ffn_dim, n_inner=args.n_inner)
            cfg = SteeringTrainConfig(
                arm="S0_baseline",
                steps=args.steps,
                batch_size=args.batch_size,
                lr=args.lr,
                eval_steps=tuple(range(0, args.steps + 1, max(1, args.steps // 4))),
                run_post_bpd=True,
                run_weight_ablation=True,
            )
            res = train_and_evaluate_arm(spec, bundle, cfg, seed=101, device=dev)
            results["runs"][task][arch] = {
                "params": res["param_count"],
                "wall_s": res["compute"]["train_wall_s"],
                "depth_curve": res["depth_curve"],
                "trajectory": res["trajectory"],
                "z_excess": res["bpd_diagnostics"]["z_channel"]["z_excess"],
                "unaffected_corruption": res["bpd_diagnostics"]["z_channel"]["unaffected_corruption"],
                "sec_channel": res["bpd_diagnostics"]["secondary_channel"],
                "weight_ablation": res["bpd_diagnostics"]["weight_ablation"],
                "lattice_diag": res["metrics"]["lattice_diag"],
            }
            print(
                f"[CAL] {task:20s} {arch:3s} params={res['param_count']:,} "
                f"wall={res['compute']['train_wall_s']:.2f}s "
                f"d4={res['metrics']['final_exact_train_depth']:.3f} "
                f"d8={res['metrics']['final_exact_d8']:.3f} "
                f"d12={res['metrics']['final_exact_d12']:.3f} "
                f"z_ex={res['bpd_diagnostics']['z_channel']['z_excess']:.3f} "
                f"corrupt={res['bpd_diagnostics']['z_channel']['unaffected_corruption']:.3f}",
                flush=True,
            )

    (out_dir / "calibration.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


def cmd_campaign1(args: argparse.Namespace) -> None:
    """Campaign 1: Multi-seed 11-arm BPD Mechinterp-Steering Tournament across TRM & LDT benches."""
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "campaign1_raw_runs.jsonl"

    tasks = args.tasks.split(",")
    archs = args.archs.split(",")
    arms = list(ALL_STEERING_ARMS) if args.arms == "all" else args.arms.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    # Resume support: load already-finished (task, arch, arm, seed) keys if raw file exists
    done_keys: set[tuple[str, str, str, int]] = set()
    all_runs: list[dict[str, Any]] = []
    if raw_path.exists() and not args.overwrite:
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done_keys.add((rec["task_family"], rec["arch_family"], rec["arm"], int(rec["seed"])))
                all_runs.append(rec)

    task_steps_map = {
        "sudoku_4x4": args.steps_sudoku,
        "horn_lattice": args.steps_deduction,
        "formal_deduction": args.steps_deduction,
        "boolean_world_repair": args.steps_bool,
        "pointer_chasing": args.steps_bool,
    }

    cache_dir = out_dir / ".bundle_cache"
    bundles = {
        t: build_task_bundle(t, n_train=args.n_train, n_dev_diag=64, n_dev_eval=64, seed_offset=0, cache_dir=cache_dir)
        for t in tasks
    }

    t_start = time.perf_counter()
    for task in tasks:
        bundle = bundles[task]
        steps = int(task_steps_map.get(task, args.steps_sudoku))
        eval_steps = tuple(sorted(set([0, steps // 4, steps // 2, (3 * steps) // 4, steps])))

        for arch in archs:
            base_spec = _make_base_spec(
                arch, d_model=args.d_model, n_layers=args.n_layers, ffn_dim=args.ffn_dim, n_inner=args.n_inner
            )
            # Chunk seeds into batched groups of size `args.batched_k` for 10x+ GPU throughput
            chunk_sz = max(1, int(args.batched_k))
            for chunk_start in range(0, len(seeds), chunk_sz):
                seed_chunk = seeds[chunk_start : chunk_start + chunk_sz]
                init_sds = [_paired_init_state(base_spec, s, dev) for s in seed_chunk]
                for arm in arms:
                    pending_pairs = [
                        (s, sd) for s, sd in zip(seed_chunk, init_sds) if (task, arch, arm, s) not in done_keys
                    ]
                    if not pending_pairs:
                        continue
                    p_seeds = [x[0] for x in pending_pairs]
                    p_sds = [x[1] for x in pending_pairs]
                    cfg = SteeringTrainConfig(
                        arm=arm,
                        steps=steps,
                        batch_size=args.batch_size,
                        lr=args.lr,
                        aux_gamma=args.aux_gamma,
                        svd_rank=args.svd_rank,
                        eval_steps=eval_steps,
                        run_post_bpd=True,
                        run_weight_ablation=True,
                    )
                    if len(p_seeds) > 1:
                        recs = train_batched_roots_arm(
                            base_spec,
                            bundle,
                            cfg,
                            seeds=p_seeds,
                            device=dev,
                            init_state_dicts=p_sds,
                        )
                    else:
                        r1 = train_and_evaluate_arm(
                            base_spec, bundle, cfg, seed=p_seeds[0], device=dev, init_state_dict=p_sds[0]
                        )
                        if r1.get("bpd_diagnostics") and "z_channel" in r1["bpd_diagnostics"]:
                            r1["bpd_diagnostics"]["z_channel"].pop("per_root_shift", None)
                            r1["bpd_diagnostics"]["z_channel"].pop("per_root_sham_shifts", None)
                            r1["bpd_diagnostics"]["z_channel"].pop("per_root_excess", None)
                        recs = [r1]

                    with raw_path.open("a", encoding="utf-8") as f:
                        for compact in recs:
                            f.write(json.dumps(compact, sort_keys=True) + "\n")
                            all_runs.append(compact)
                            done_keys.add((task, arch, arm, int(compact["seed"])))

                # Print compact per-chunk progress summary across arms
                chunk_runs = {
                    a: [
                        r for r in all_runs
                        if r["task_family"] == task and r["arch_family"] == arch and r["arm"] == a and int(r["seed"]) in seed_chunk
                    ]
                    for a in arms
                }
                def _m(a_name: str, k: str) -> float:
                    rs = chunk_runs.get(a_name, [])
                    return sum(r["metrics"][k] for r in rs) / max(1, len(rs)) if rs else -1.0

                print(
                    f"[C1] {task:16s} {arch:3s} chunk={seed_chunk[0]}..{seed_chunk[-1]} (K={len(seed_chunk)}) | "
                    f"d4: S0={_m('S0_baseline','final_exact_train_depth'):.3f} "
                    f"S2={_m('S2_protected_bpd_steer','final_exact_train_depth'):.3f} "
                    f"S3a={_m('S3a_svd_denoise_update','final_exact_train_depth'):.3f} "
                    f"S4={_m('S4_transported_stability','final_exact_train_depth'):.3f} "
                    f"S5={_m('S5_v2c_sparse_dict','final_exact_train_depth'):.3f} | "
                    f"d8: S0={_m('S0_baseline','final_exact_d8'):.3f} "
                    f"S4={_m('S4_transported_stability','final_exact_d8'):.3f} | "
                    f"elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )

    # Also run LDT membrane architectural controls on S0_baseline (no_proj & uninformed_init)
    ablation_summary: dict[str, Any] = {}
    if "ldt" in archs:
        for task in tasks:
            bundle = bundles[task]
            steps = int(task_steps_map.get(task, args.steps_sudoku))
            eval_steps = tuple(sorted(set([0, steps // 2, steps])))
            ablation_summary[task] = {}
            for variant_name, lmode, use_init in [
                ("ldt_gated_revision", "gated_revision", True),
                ("ldt_monotone_soft", "monotone_soft", True),
                ("ldt_identity_no_proj", "identity_no_proj", True),
                ("ldt_uninformed_init", "gated_revision", False),
            ]:
                spec = BenchModelSpec(
                    name=variant_name,
                    arch_family="ldt",
                    d_model=args.d_model,
                    n_layers=args.n_layers,
                    n_heads=4,
                    ffn_dim=args.ffn_dim,
                    n_inner=args.n_inner,
                    t_cycles=1,
                    supervision_steps=4,
                    lattice_mode=lmode,
                    use_initial_lattice=use_init,
                )
                cfg = SteeringTrainConfig(
                    arm="S0_baseline",
                    steps=steps,
                    batch_size=args.batch_size,
                    lr=args.lr,
                    eval_steps=eval_steps,
                    run_post_bpd=True,
                    run_weight_ablation=False,
                )
                v_runs = train_batched_roots_arm(spec, bundle, cfg, seeds=seeds[:4], device=dev)
                ablation_summary[task][variant_name] = summarize_arm_runs(v_runs)
                print(
                    f"[C1-LDT-Abl] {task:12s} {variant_name:22s} | "
                    f"d4={ablation_summary[task][variant_name]['exact_d4_mean']:.3f} "
                    f"d8={ablation_summary[task][variant_name]['exact_d8_mean']:.3f} "
                    f"z={ablation_summary[task][variant_name]['bpd']['z_excess_mean']:+.3f}",
                    flush=True,
                )

    # Aggregate full summary + paired statistics against S0_baseline and matched shams
    summary: dict[str, Any] = {
        "campaign": "campaign1_tournament",
        "device": str(dev),
        "cuda_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "seeds": seeds,
        "sealed_heldout_accessed": False,
        "datasets": {t: b.to_summary() for t, b in bundles.items()},
        "table": {},
        "paired_contrasts": {},
        "ldt_membrane_ablations": ablation_summary,
    }

    for task in tasks:
        summary["table"][task] = {}
        summary["paired_contrasts"][task] = {}
        for arch in archs:
            summary["table"][task][arch] = {}
            summary["paired_contrasts"][task][arch] = {}
            by_arm: dict[str, dict[int, dict[str, Any]]] = {}
            for r in all_runs:
                if r["task_family"] == task and r["arch_family"] == arch:
                    by_arm.setdefault(r["arm"], {})[int(r["seed"])] = r
            for arm in arms:
                arm_runs = [by_arm[arm][s] for s in seeds if s in by_arm.get(arm, {})]
                summary["table"][task][arch][arm] = summarize_arm_runs(arm_runs)

            # Paired contrasts vs S0_baseline AND vs matched controls
            contrast_pairs = [
                ("S1_naive_donor_steer", "S0_baseline"),
                ("S2_protected_bpd_steer", "S0_baseline"),
                ("S2_protected_bpd_steer", "S2_ctrl_rotated_sham"),
                ("S2_protected_bpd_steer", "S1_naive_donor_steer"),
                ("S3a_svd_denoise_update", "S0_baseline"),
                ("S3a_svd_denoise_update", "S3_ctrl_random_lowrank"),
                ("S3b_svd_dose_matched", "S0_baseline"),
                ("S3b_svd_dose_matched", "S3_ctrl_random_lowrank"),
                ("S4_transported_stability", "S0_baseline"),
                ("S4_transported_stability", "S4_ctrl_visit_local"),
                ("S5_v2c_sparse_dict", "S0_baseline"),
                ("S5_v2c_sparse_dict", "S5_ctrl_v2c_unpenalized"),
            ]
            for a_treat, a_ctrl in contrast_pairs:
                if a_treat not in by_arm or a_ctrl not in by_arm:
                    continue
                common_seeds = [s for s in seeds if s in by_arm[a_treat] and s in by_arm[a_ctrl]]
                if not common_seeds:
                    continue
                c_res: dict[str, Any] = {"n_roots": len(common_seeds)}
                for metric_name, fn in [
                    ("exact_d4", lambda r: r["metrics"]["final_exact_train_depth"]),
                    ("exact_d8", lambda r: r["metrics"]["final_exact_d8"]),
                    ("exact_d12", lambda r: r["metrics"]["final_exact_d12"]),
                    ("exact_auc", lambda r: r["metrics"]["exact_auc"]),
                    ("z_excess", lambda r: r["bpd_diagnostics"]["z_channel"]["z_excess"]),
                    ("unaffected_corruption", lambda r: r["bpd_diagnostics"]["z_channel"]["unaffected_corruption"]),
                    ("selectivity", lambda r: r["bpd_diagnostics"]["z_channel"]["selectivity_score"]),
                ]:
                    diffs = [float(fn(by_arm[a_treat][s]) - fn(by_arm[a_ctrl][s])) for s in common_seeds]
                    m, sd = _mean_sd(diffs)
                    ci_lo, ci_hi = paired_bootstrap_ci(diffs)
                    p_val = paired_sign_flip_pvalue(diffs)
                    c_res[metric_name] = {
                        "mean_diff": round(m, 5),
                        "sd_diff": round(sd, 5),
                        "ci95": [round(ci_lo, 5), round(ci_hi, 5)],
                        "sign_flip_p": round(p_val, 5),
                        "pos_neg_tie": [
                            sum(1 for d in diffs if d > 1e-9),
                            sum(1 for d in diffs if d < -1e-9),
                            sum(1 for d in diffs if abs(d) <= 1e-9),
                        ],
                    }
                summary["paired_contrasts"][task][arch][f"{a_treat}_vs_{a_ctrl}"] = c_res

    (out_dir / "campaign1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[C1] Complete! Saved {out_dir / 'campaign1_summary.json'} ({len(all_runs)} runs)", flush=True)


def cmd_campaign2_64root(args: argparse.Namespace) -> None:
    """Campaign 2: 64-independent-training-root showdown with strict EvalMath preflight.

    Each root ``i in 0..63`` has its own disjoint model initialization AND its own training
    stream + 3 matched sham seeds (or paired matched-sham arm), enabling a genuine
    95%-confidence 95th-percentile sham tolerance bound (order statistic rank = 64)
    in ``EvalMath/preflight.py --strict --report``!
    """
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir = out_dir / "evalmath"
    evalmath_dir.mkdir(parents=True, exist_ok=True)

    task = args.task
    archs = args.archs.split(",")
    treat_arm = args.treat_arm
    sham_arm = args.sham_arm
    n_roots = int(args.n_roots)
    steps = int(args.steps)
    bundle = build_task_bundle(task, n_train=args.n_train, n_dev_diag=64, n_dev_eval=64, seed_offset=10, cache_dir=out_dir / ".bundle_cache")

    summary: dict[str, Any] = {
        "campaign": "campaign2_64root_evalmath",
        "task_family": task,
        "treat_arm": treat_arm,
        "sham_arm": sham_arm,
        "n_roots": n_roots,
        "steps": steps,
        "sealed_heldout_accessed": False,
        "by_arch": {},
    }

    for arch in archs:
        base_spec = _make_base_spec(
            arch, d_model=args.d_model, n_layers=args.n_layers, ffn_dim=args.ffn_dim, n_inner=args.n_inner
        )
        if arch == "ldt" and args.ldt_uninformed:
            sd = base_spec.to_dict()
            sd["use_initial_lattice"] = False
            sd["name"] = f"{base_spec.name}_uninformed"
            base_spec = BenchModelSpec(**sd)
        unit_ids: list[str] = []
        rows: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        chunk_sz = max(1, int(args.batched_k))
        for c_start in range(0, n_roots, chunk_sz):
            c_indices = list(range(c_start, min(n_roots, c_start + chunk_sz)))
            c_seeds = [5000 + ri * 17 for ri in c_indices]
            init_sds = [_paired_init_state(base_spec, s, dev) for s in c_seeds]
            common_kw = dict(
                steps=steps,
                batch_size=args.batch_size,
                lr=args.lr,
                aux_gamma=args.aux_gamma,
                svd_rank=args.svd_rank,
                eval_steps=(0, steps // 2, steps),
                eval_depths=(4, 8, 12),
                run_post_bpd=True,
                run_weight_ablation=False,
            )
            r_bases = train_batched_roots_arm(
                base_spec, bundle, SteeringTrainConfig(arm="S0_baseline", **common_kw),
                seeds=c_seeds, device=dev, init_state_dicts=init_sds,
            )
            r_treats = train_batched_roots_arm(
                base_spec, bundle, SteeringTrainConfig(arm=treat_arm, **common_kw),
                seeds=c_seeds, device=dev, init_state_dicts=init_sds,
            )
            r_shams = train_batched_roots_arm(
                base_spec, bundle, SteeringTrainConfig(arm=sham_arm, **common_kw),
                seeds=c_seeds, device=dev, init_state_dicts=init_sds,
            )
            for ri, r_seed, r_base, r_treat, r_sham in zip(c_indices, c_seeds, r_bases, r_treats, r_shams):
                uid = f"{arch}_root_{ri:03d}"
                unit_ids.append(uid)
                rows.append(
                    {
                        "unit_id": uid,
                        "root_seed": r_seed,
                        "base_d4": r_base["metrics"]["final_exact_train_depth"],
                        "treat_d4": r_treat["metrics"]["final_exact_train_depth"],
                        "sham_d4": r_sham["metrics"]["final_exact_train_depth"],
                        "base_d8": r_base["metrics"]["final_exact_d8"],
                        "treat_d8": r_treat["metrics"]["final_exact_d8"],
                        "sham_d8": r_sham["metrics"]["final_exact_d8"],
                        "base_d12": r_base["metrics"]["final_exact_d12"],
                        "treat_d12": r_treat["metrics"]["final_exact_d12"],
                        "sham_d12": r_sham["metrics"]["final_exact_d12"],
                        "base_auc": r_base["metrics"]["exact_auc"],
                        "treat_auc": r_treat["metrics"]["exact_auc"],
                        "sham_auc": r_sham["metrics"]["exact_auc"],
                        "base_z_ex": r_base["bpd_diagnostics"]["z_channel"]["z_excess"],
                        "treat_z_ex": r_treat["bpd_diagnostics"]["z_channel"]["z_excess"],
                        "sham_z_ex": r_sham["bpd_diagnostics"]["z_channel"]["z_excess"],
                        "base_sec_ex": r_base["bpd_diagnostics"]["secondary_channel"]["excess"],
                        "treat_sec_ex": r_treat["bpd_diagnostics"]["secondary_channel"]["excess"],
                        "sham_sec_ex": r_sham["bpd_diagnostics"]["secondary_channel"]["excess"],
                        "base_corrupt": r_base["bpd_diagnostics"]["z_channel"]["unaffected_corruption"],
                        "treat_corrupt": r_treat["bpd_diagnostics"]["z_channel"]["unaffected_corruption"],
                        "sham_corrupt": r_sham["bpd_diagnostics"]["z_channel"]["unaffected_corruption"],
                    }
                )
            m_d4 = sum(x["treat_d4"] - x["base_d4"] for x in rows) / len(rows)
            m_d8 = sum(x["treat_d8"] - x["base_d8"] for x in rows) / len(rows)
            m_sh8 = sum(x["sham_d8"] - x["base_d8"] for x in rows) / len(rows)
            print(
                f"[C2] {arch:3s} {len(rows):2d}/{n_roots} | "
                f"treat-base d4={m_d4:+.4f} d8={m_d8:+.4f} | sham-base d8={m_sh8:+.4f} | "
                f"elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        # Build EvalMath preflight specs for key primary contrasts (d4, d8, d12, z_excess, corrupt-reduction)
        em_results: dict[str, Any] = {}
        for metric_key, label, sign in [
            ("d4", "exact_d4_gain", 1.0),
            ("d8", "exact_d8_gain", 1.0),
            ("d12", "exact_d12_gain", 1.0),
            ("z_ex", "z_excess_gain", 1.0),
            ("sec_ex", "secondary_excess_gain", 1.0),
            ("corrupt", "corruption_reduction", -1.0),
        ]:
            treat_effs = [sign * (x[f"treat_{metric_key}"] - x[f"base_{metric_key}"]) for x in rows]
            sham_effs = [[sign * (x[f"sham_{metric_key}"] - x[f"base_{metric_key}"])] for x in rows]
            treat_vs_sham = [sign * (x[f"treat_{metric_key}"] - x[f"sham_{metric_key}"]) for x in rows]

            m_tb, sd_tb = _mean_sd(treat_effs)
            m_ts, sd_ts = _mean_sd(treat_vs_sham)
            ci_tb = paired_bootstrap_ci(treat_effs)
            ci_ts = paired_bootstrap_ci(treat_vs_sham)
            p_tb = paired_sign_flip_pvalue(treat_effs)
            p_ts = paired_sign_flip_pvalue(treat_vs_sham)

            pilot_spec = build_evalmath_pilot_spec(
                experiment_id=f"c2_{task}_{arch}_{treat_arm}_{label}",
                independent_unit="independent_training_root",
                unit_ids=unit_ids,
                paired_effects=treat_effs,
                sham_effects_per_unit=sham_effs,
                scientific_min_effect="0.03",
                target_effect="0.08",
                planned_comparisons=2,
                confirm_units_planned=64,
            )
            p_path = evalmath_dir / f"{task}_{arch}_{treat_arm}_{label}_pilot.json"
            r_path = evalmath_dir / f"{task}_{arch}_{treat_arm}_{label}_preflight.json"
            em_out = run_evalmath_preflight(pilot_spec, p_path, r_path)
            em_results[label] = {
                "treat_vs_base_mean": round(m_tb, 5),
                "treat_vs_base_sd": round(sd_tb, 5),
                "treat_vs_base_ci95": [round(ci_tb[0], 5), round(ci_tb[1], 5)],
                "treat_vs_base_p": round(p_tb, 5),
                "treat_vs_sham_mean": round(m_ts, 5),
                "treat_vs_sham_sd": round(sd_ts, 5),
                "treat_vs_sham_ci95": [round(ci_ts[0], 5), round(ci_ts[1], 5)],
                "treat_vs_sham_p": round(p_ts, 5),
                "evalmath_exit": em_out.get("exit_code"),
                "evalmath_verdict": em_out.get("report", {}).get("verdict"),
                "evalmath_gate": em_out.get("report", {}).get("statistical_gate"),
                "evalmath_sham_floor": em_out.get("report", {}).get("mechanistic_variation_floor"),
                "evalmath_pilot_obs": em_out.get("report", {}).get("pilot_observation"),
            }

        summary["by_arch"][arch] = {
            "rows": rows,
            "evalmath_contrasts": em_results,
        }

    (out_dir / f"campaign2_{task}_{treat_arm}_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[C2] Complete! Saved {out_dir / f'campaign2_{task}_{treat_arm}_summary.json'}", flush=True)


def cmd_campaign3(args: argparse.Namespace) -> None:
    """Campaign 3: Closed-loop BPD adaptive curriculum + mechanism composition + 2M-5M scale check."""
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    task = args.task
    bundle = build_task_bundle(task, n_train=512, n_dev_diag=64, n_dev_eval=64, seed_offset=20, cache_dir=out_dir / ".bundle_cache")

    results: dict[str, Any] = {
        "campaign": "campaign3_adaptive_combo_scale",
        "task_family": task,
        "seeds": seeds,
        "sealed_heldout_accessed": False,
        "adaptive_curriculum": {},
        "composition": {},
        "scale_check_5m": {},
    }

    # Part A: Closed-loop BPD adaptive curriculum (TF-02E) vs loss-only vs exact-multiset shuffled vs uniform
    # Use LDT-Clean (use_initial_lattice=False) on sudoku_4x4 so BOTH TRM and LDT have active z_excess > 0.4!
    def _spec_for_c3(arch_name: str, d_m: int = 128, n_h: int = 4, ffn: int = 352) -> BenchModelSpec:
        sp = _make_base_spec(arch_name, d_model=d_m, n_layers=2, n_heads=n_h, ffn_dim=ffn, n_inner=args.n_inner)
        if arch_name == "ldt" and task == "sudoku_4x4":
            sd = sp.to_dict()
            sd["use_initial_lattice"] = False
            sd["name"] = f"{sp.name}_clean"
            sp = BenchModelSpec(**sd)
        return sp

    for arch in ("trm", "ldt"):
        spec = _spec_for_c3(arch, 128, 4, 352)
        arm_runs: dict[str, list[dict[str, Any]]] = {
            "S0_baseline": [],
            "S6_bpd_adaptive_curr": [],
            "S6_ctrl_loss_adaptive": [],
            "S6_ctrl_shuffled_sched": [],
        }
        for seed in seeds:
            init_sd = _paired_init_state(spec, seed, dev)
            base_kw = dict(
                steps=args.steps,
                batch_size=64,
                lr=1.5e-3,
                eval_steps=(0, args.steps // 4, args.steps // 2, (3 * args.steps) // 4, args.steps),
                run_post_bpd=True,
                run_weight_ablation=False,
            )
            r0 = train_and_evaluate_arm(spec, bundle, SteeringTrainConfig(arm="S0_baseline", **base_kw), seed=seed, device=dev, init_state_dict=init_sd)
            rbpd = train_and_evaluate_arm(spec, bundle, SteeringTrainConfig(arm="S6_bpd_adaptive_curr", **base_kw), seed=seed, device=dev, init_state_dict=init_sd)
            rloss = train_and_evaluate_arm(spec, bundle, SteeringTrainConfig(arm="S6_ctrl_loss_adaptive", **base_kw), seed=seed, device=dev, init_state_dict=init_sd)
            # Exact-multiset shuffled schedule matching rbpd's phase counts
            shuf_phases = list(rbpd["phase_history"])
            import random as _rnd
            _rnd.Random(seed + 999).shuffle(shuf_phases)
            rshuf = train_and_evaluate_arm(
                spec, bundle, SteeringTrainConfig(arm="S6_ctrl_shuffled_sched", **base_kw),
                seed=seed, device=dev, init_state_dict=init_sd, curriculum_schedule_override=shuf_phases,
            )
            arm_runs["S0_baseline"].append(r0)
            arm_runs["S6_bpd_adaptive_curr"].append(rbpd)
            arm_runs["S6_ctrl_loss_adaptive"].append(rloss)
            arm_runs["S6_ctrl_shuffled_sched"].append(rshuf)
            print(
                f"[C3-Adapt] {arch:3s} seed={seed} | d4: S0={r0['metrics']['final_exact_train_depth']:.3f} "
                f"BPD={rbpd['metrics']['final_exact_train_depth']:.3f}(sw@{rbpd['compute']['curriculum_switch_step']}) "
                f"Loss={rloss['metrics']['final_exact_train_depth']:.3f}(sw@{rloss['compute']['curriculum_switch_step']}) "
                f"Shuf={rshuf['metrics']['final_exact_train_depth']:.3f}",
                flush=True,
            )
        results["adaptive_curriculum"][arch] = {
            arm: {
                **summarize_arm_runs(rs),
                "switch_steps": [r["compute"]["curriculum_switch_step"] for r in rs],
                "mean_probe_wall_s": round(sum(r["compute"]["probe_wall_s"] for r in rs) / max(1, len(rs)), 3),
            }
            for arm, rs in arm_runs.items()
        }

    # Part B: Phase-Gated Steering (early step-15 vs late post-crystallization step-100!) + Orthogonal Composition
    combo_configs = {
        "S0_baseline": dict(arm="S0_baseline"),
        "S1_naive_early15": dict(arm="S1_naive_donor_steer", aux_start_step=15),
        "S2_protected_early15": dict(arm="S2_protected_bpd_steer", aux_start_step=15),
        "S2_protected_late100": dict(arm="S2_protected_bpd_steer", aux_start_step=100),
        "S2_ctrl_rot_late100": dict(arm="S2_ctrl_rotated_sham", aux_start_step=100),
        "S2_protected_late100_lowg": dict(arm="S2_protected_bpd_steer", aux_start_step=100, aux_gamma=0.10),
        "S3a_svd_late100": dict(arm="S3a_svd_denoise_update", svd_start_step=100),
        "S7_late_svd_plus_protected": dict(arm="S7_combo_steer", aux_start_step=100, svd_start_step=100, combo_svd_denoise=True, combo_transport_stab=False, combo_protected_state=True, combo_v2c_dict=False),
        "S7_late_protected_plus_v2c": dict(arm="S7_combo_steer", aux_start_step=100, combo_svd_denoise=False, combo_transport_stab=False, combo_protected_state=True, combo_v2c_dict=True),
    }
    for arch in ("trm", "ldt"):
        spec = _spec_for_c3(arch, 128, 4, 352)
        init_sds = [_paired_init_state(spec, s, dev) for s in seeds]
        c_runs: dict[str, list[dict[str, Any]]] = {}
        for cname, overrides in combo_configs.items():
            cfg = SteeringTrainConfig(
                steps=args.steps,
                batch_size=64,
                lr=1.5e-3,
                svd_rank=args.svd_rank,
                eval_steps=(0, args.steps // 2, args.steps),
                run_post_bpd=True,
                run_weight_ablation=False,
                **overrides,
            )
            c_runs[cname] = train_batched_roots_arm(spec, bundle, cfg, seeds=seeds, device=dev, init_state_dicts=init_sds)
        results["composition"][arch] = {k: summarize_arm_runs(v) for k, v in c_runs.items()}
        print(
            f"[C3-PhaseCombo] {arch:3s} summary:",
            {k: (v["exact_d4_mean"], v["exact_d8_mean"], v["exact_d12_mean"], v["bpd"]["secondary_excess_mean"]) for k, v in results["composition"][arch].items()},
            flush=True,
        )

    # Part C: 5M-parameter GPU scale check (TRM-5M vs LDT-Clean-5M: baseline vs naive S1 vs early/late S2 vs late SVD)
    for arch in ("trm", "ldt"):
        spec_5m = _spec_for_c3(arch, 448, 8, 1216)
        s5_runs: dict[str, list[dict[str, Any]]] = {}
        for seed in seeds[:3]:
            init_sd = _paired_init_state(spec_5m, seed, dev)
            for cname, overrides in [
                ("S0_baseline", dict(arm="S0_baseline")),
                ("S1_naive_early15", dict(arm="S1_naive_donor_steer", aux_start_step=15)),
                ("S2_protected_early15", dict(arm="S2_protected_bpd_steer", aux_start_step=15)),
                ("S2_protected_late100", dict(arm="S2_protected_bpd_steer", aux_start_step=100)),
                ("S3a_svd_late100_r16", dict(arm="S3a_svd_denoise_update", svd_rank=16, svd_start_step=100)),
            ]:
                cfg = SteeringTrainConfig(
                    steps=args.scale_steps,
                    batch_size=64,
                    lr=8e-4,  # width-scaled LR per TRM-FOUNDRY-01!
                    eval_steps=(0, args.scale_steps // 2, args.scale_steps),
                    run_post_bpd=True,
                    run_weight_ablation=True,
                    **overrides,
                )
                r = train_and_evaluate_arm(spec_5m, bundle, cfg, seed=seed, device=dev, init_state_dict=init_sd)
                s5_runs.setdefault(cname, []).append(r)
                print(
                    f"[C3-5M] {arch:3s} ({r['param_count']:,}p) {cname:24s} seed={seed} | "
                    f"d4={r['metrics']['final_exact_train_depth']:.3f} d8={r['metrics']['final_exact_d8']:.3f} "
                    f"d12={r['metrics']['final_exact_d12']:.3f} z={r['bpd_diagnostics']['z_channel']['z_excess']:+.3f} "
                    f"sec={r['bpd_diagnostics']['secondary_channel']['excess']:+.3f} wall={r['compute']['train_wall_s']:.1f}s",
                    flush=True,
                )
        results["scale_check_5m"][arch] = {k: summarize_arm_runs(v) for k, v in s5_runs.items()}

    (out_dir / f"campaign3_{task}_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[C3] Complete! Saved {out_dir / f'campaign3_{task}_summary.json'}", flush=True)


def cmd_campaign3d_membrane_invariance(args: argparse.Namespace) -> None:
    """Campaign 3D: Surgical causal ablation proving LDT Membrane-Invariance Law.

    Directly compares LDT-Clean under late protected steering WITH vs WITHOUT direct
    additive perturbations to log_a (steer_ldt_lattice=True vs False) at both 445K (n=6)
    and 5.03M (n=3) parameter scales.
    """
    dev = torch.device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]
    task = args.task
    bundle = build_task_bundle(task, n_train=512, n_dev_diag=64, n_dev_eval=64, seed_offset=20, cache_dir=out_dir / ".bundle_cache")

    def _ldt_clean(d_m: int, n_h: int, ffn: int) -> BenchModelSpec:
        sp = _make_base_spec("ldt", d_model=d_m, n_layers=2, n_heads=n_h, ffn_dim=ffn, n_inner=args.n_inner)
        sd = sp.to_dict()
        sd["use_initial_lattice"] = False
        sd["name"] = f"{sp.name}_clean"
        return BenchModelSpec(**sd)

    arms_cfg = {
        "S0_baseline": dict(arm="S0_baseline"),
        "S2_late100_z_plus_loga": dict(arm="S2_protected_bpd_steer", aux_start_step=100, aux_gamma=0.25, steer_ldt_lattice=True),
        "S2_late100_z_only": dict(arm="S2_protected_bpd_steer", aux_start_step=100, aux_gamma=0.25, steer_ldt_lattice=False),
        "S2_late100_z_only_lowg": dict(arm="S2_protected_bpd_steer", aux_start_step=100, aux_gamma=0.10, steer_ldt_lattice=False),
    }

    out: dict[str, Any] = {
        "campaign": "campaign3d_ldt_membrane_invariance",
        "task_family": task,
        "seeds_445k": seeds,
        "seeds_5m": seeds[:3],
        "sealed_heldout_accessed": False,
        "scale_445k": {},
        "scale_5m": {},
    }

    # 445K batched (n=6)
    spec_small = _ldt_clean(128, 4, 352)
    init_small = [_paired_init_state(spec_small, s, dev) for s in seeds]
    small_runs: dict[str, list[dict[str, Any]]] = {}
    for cname, ov in arms_cfg.items():
        cfg = SteeringTrainConfig(
            steps=args.steps,
            batch_size=64,
            lr=1.5e-3,
            eval_steps=(0, args.steps // 2, args.steps),
            run_post_bpd=True,
            run_weight_ablation=False,
            **ov,
        )
        small_runs[cname] = train_batched_roots_arm(spec_small, bundle, cfg, seeds=seeds, device=dev, init_state_dicts=init_small)
        s = summarize_arm_runs(small_runs[cname])
        out["scale_445k"][cname] = s
        print(
            f"[C3D-445K] {cname:26s} | d4={s['exact_d4_mean']:.4f} d8={s['exact_d8_mean']:.4f} d12={s['exact_d12_mean']:.4f} "
            f"z={s['bpd']['z_excess_mean']:+.4f} a={s['bpd']['secondary_excess_mean']:+.4f} c37={s['bpd']['z_cos_p3_p7_mean']:.4f}",
            flush=True,
        )

    # 5.03M single-root paired (n=3)
    spec_5m = _ldt_clean(448, 8, 1216)
    big_runs: dict[str, list[dict[str, Any]]] = {}
    for seed in seeds[:3]:
        init_sd = _paired_init_state(spec_5m, seed, dev)
        for cname, ov in arms_cfg.items():
            cfg = SteeringTrainConfig(
                steps=args.steps,
                batch_size=64,
                lr=8e-4,
                eval_steps=(0, args.steps // 2, args.steps),
                run_post_bpd=True,
                run_weight_ablation=False,
                **ov,
            )
            r = train_and_evaluate_arm(spec_5m, bundle, cfg, seed=seed, device=dev, init_state_dict=init_sd)
            big_runs.setdefault(cname, []).append(r)
            print(
                f"[C3D-5M] {cname:26s} seed={seed} | d4={r['metrics']['final_exact_train_depth']:.3f} "
                f"d8={r['metrics']['final_exact_d8']:.3f} d12={r['metrics']['final_exact_d12']:.3f} "
                f"z={r['bpd_diagnostics']['z_channel']['z_excess']:+.3f} a={r['bpd_diagnostics']['secondary_channel']['excess']:+.3f} "
                f"c37={r['bpd_diagnostics']['cross_depth']['z_cos_p3_p7']:.4f}",
                flush=True,
            )
    out["scale_5m"] = {k: summarize_arm_runs(v) for k, v in big_runs.items()}

    out_path = out_dir / "campaign3d_ldt_membrane_invariance.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[C3D] Complete! Saved {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_cal = sub.add_parser("calibrate")
    p_cal.add_argument("--tasks", default="sudoku_4x4,horn_lattice,boolean_world_repair")
    p_cal.add_argument("--steps", type=int, default=200)
    p_cal.add_argument("--batch-size", type=int, default=64)
    p_cal.add_argument("--lr", type=float, default=1.5e-3)
    p_cal.add_argument("--d-model", type=int, default=128)
    p_cal.add_argument("--n-layers", type=int, default=2)
    p_cal.add_argument("--ffn-dim", type=int, default=352)
    p_cal.add_argument("--n-inner", type=int, default=1)
    p_cal.add_argument("--device", default="cuda")
    p_cal.add_argument("--out-dir", default="experiments/bpd_steering_bench_01")

    p_c1 = sub.add_parser("campaign1")
    p_c1.add_argument("--tasks", default="sudoku_4x4,horn_lattice")
    p_c1.add_argument("--archs", default="trm,ldt")
    p_c1.add_argument("--arms", default="all")
    p_c1.add_argument("--seeds", default="101,103,107,109,211,223,227,229")
    p_c1.add_argument("--n-train", type=int, default=512)
    p_c1.add_argument("--steps-sudoku", type=int, default=200)
    p_c1.add_argument("--steps-deduction", type=int, default=240)
    p_c1.add_argument("--steps-bool", type=int, default=240)
    p_c1.add_argument("--batch-size", type=int, default=64)
    p_c1.add_argument("--lr", type=float, default=1.5e-3)
    p_c1.add_argument("--aux-gamma", type=float, default=0.25)
    p_c1.add_argument("--svd-rank", type=int, default=8)
    p_c1.add_argument("--d-model", type=int, default=128)
    p_c1.add_argument("--n-layers", type=int, default=2)
    p_c1.add_argument("--ffn-dim", type=int, default=352)
    p_c1.add_argument("--n-inner", type=int, default=1)
    p_c1.add_argument("--batched-k", type=int, default=8)
    p_c1.add_argument("--device", default="cuda")
    p_c1.add_argument("--out-dir", default="experiments/bpd_steering_bench_01")
    p_c1.add_argument("--overwrite", action="store_true")

    p_c2 = sub.add_parser("campaign2")
    p_c2.add_argument("--task", default="sudoku_4x4")
    p_c2.add_argument("--archs", default="trm,ldt")
    p_c2.add_argument("--treat-arm", required=True)
    p_c2.add_argument("--sham-arm", required=True)
    p_c2.add_argument("--n-roots", type=int, default=64)
    p_c2.add_argument("--n-train", type=int, default=512)
    p_c2.add_argument("--steps", type=int, default=180)
    p_c2.add_argument("--batch-size", type=int, default=64)
    p_c2.add_argument("--lr", type=float, default=1.5e-3)
    p_c2.add_argument("--aux-gamma", type=float, default=0.25)
    p_c2.add_argument("--svd-rank", type=int, default=8)
    p_c2.add_argument("--d-model", type=int, default=96)
    p_c2.add_argument("--n-layers", type=int, default=2)
    p_c2.add_argument("--ffn-dim", type=int, default=256)
    p_c2.add_argument("--n-inner", type=int, default=1)
    p_c2.add_argument("--batched-k", type=int, default=16)
    p_c2.add_argument("--ldt-uninformed", action="store_true")
    p_c2.add_argument("--device", default="cuda")
    p_c2.add_argument("--out-dir", default="experiments/bpd_steering_bench_01")

    p_c3 = sub.add_parser("campaign3")
    p_c3.add_argument("--task", default="sudoku_4x4")
    p_c3.add_argument("--seeds", default="301,307,311,313,317,331")
    p_c3.add_argument("--steps", type=int, default=200)
    p_c3.add_argument("--scale-steps", type=int, default=200)
    p_c3.add_argument("--svd-rank", type=int, default=8)
    p_c3.add_argument("--n-inner", type=int, default=1)
    p_c3.add_argument("--device", default="cuda")
    p_c3.add_argument("--out-dir", default="experiments/bpd_steering_bench_01")

    p_c3d = sub.add_parser("campaign3d")
    p_c3d.add_argument("--task", default="sudoku_4x4")
    p_c3d.add_argument("--seeds", default="301,307,311,313,317,331")
    p_c3d.add_argument("--steps", type=int, default=200)
    p_c3d.add_argument("--n-inner", type=int, default=1)
    p_c3d.add_argument("--device", default="cuda")
    p_c3d.add_argument("--out-dir", default="experiments/bpd_steering_bench_01")

    args = p.parse_args()
    if args.cmd == "calibrate":
        cmd_calibrate(args)
    elif args.cmd == "campaign1":
        cmd_campaign1(args)
    elif args.cmd == "campaign2":
        cmd_campaign2_64root(args)
    elif args.cmd == "campaign3":
        cmd_campaign3(args)
    elif args.cmd == "campaign3d":
        cmd_campaign3d_membrane_invariance(args)


if __name__ == "__main__":
    main()
