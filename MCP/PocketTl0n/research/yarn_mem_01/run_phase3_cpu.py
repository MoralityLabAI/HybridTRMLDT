"""Offline reproducible CLI runner for YARN-MEM-01 Phase 3 (24-root CPU proxy gym)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[4])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from MCP.PocketTl0n.research.yarn_mem_01.compiler import PHASE2_STRATEGIES, PRIMARY_ARMS, SECONDARY_CONTROLS
from MCP.PocketTl0n.research.yarn_mem_01.evaluator import run_phase3_cpu_gym
from MCP.PocketTl0n.research.yarn_mem_01.memory_store import sha256_hex
from MCP.PocketTl0n.tokenizer import TokenCounter, load_bonsai_tokenizer


def _resolve_tokenizer(cache_json: Path | None) -> TokenCounter:
    if cache_json and cache_json.is_file():
        return load_bonsai_tokenizer(cache_json=cache_json, allow_fallback=True)
    default_cache = Path.home() / ".cache" / "pockettl0n" / "bonsai25_tokenizer.json"
    if default_cache.is_file():
        return load_bonsai_tokenizer(cache_json=default_cache, allow_fallback=True)
    return load_bonsai_tokenizer(allow_fallback=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run YARN-MEM-01 Phase 3 (24-root CPU proxy benchmark)")
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("MCP/PocketTl0n/results/yarn_mem_01"),
        help="Output directory for shareable JSON receipts",
    )
    p.add_argument("--tokenizer-cache", type=Path, default=None, help="Optional cached Bonsai tokenizer.json")
    p.add_argument("--approx-only", action="store_true", help="Force pure-stdlib regex approximate tokenizer")
    args = p.parse_args(argv)

    t0 = time.perf_counter()
    tok = (
        TokenCounter(tokenizer_id="approx:regex_bpe", exact_bonsai=False, vocab_size=0)
        if args.approx_only
        else _resolve_tokenizer(args.tokenizer_cache)
    )
    res = run_phase3_cpu_gym(budgets=(2048, 8192), counter=tok)
    res["elapsed_seconds"] = round(time.perf_counter() - t0, 3)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "phase3_cpu_proxy_results.json"
    manifest_path = args.out_dir / "frozen_gym_manifest.json"
    summary_bytes = (json.dumps(res, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    manifest_bytes = (json.dumps(res["manifest"], indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    summary_path.write_bytes(summary_bytes)
    manifest_path.write_bytes(manifest_bytes)

    print(f"YARN-MEM-01 Phase 3 CPU Proxy complete in {res['elapsed_seconds']}s")
    print(f"Tokenizer: {res['tokenizer_id']} (exact_bonsai={res['exact_bonsai_tokenizer']})")
    print(f"Manifest commitment: {res['manifest']['commitment_sha256']}")
    print(f"Memory hashes commitment: {res['build_summary']['memory_hashes_commitment']}")
    print(f"Frozen abstention threshold (dev+cal): {res['calibration']['frozen_abstention_min_score']} "
          f"(dev/cal bal_acc={res['calibration']['dev_cal_stats']['balanced_acc']})")
    print(f"Summary SHA-256: {sha256_hex(summary_bytes)}")

    for bkey in ("2048", "8192"):
        bd = res["budgets"][bkey]
        print(f"\n=== HELD-OUT (12 roots, 96 tasks) @ {bkey} TOKENS [CPU PROXY] ===")
        print(f"{'Arm':32s} {'Strict':>8s} {'NoteOnly':>9s} {'DirSrc':>7s} {'Abst':>6s} {'RepFail':>8s} {'Prosp':>6s} {'Tok/Q':>7s} {'U/1kTot':>8s} {'U/1kSlv':>8s}")
        for arm in list(PRIMARY_ARMS) + list(SECONDARY_CONTROLS) + [s for s in PHASE2_STRATEGIES if s not in PRIMARY_ARMS]:
            s = bd["held_out_arms"][arm]
            no = f"{s['root_macro_note_only_success']*100:6.2f}%" if s["root_macro_note_only_success"] is not None else "    n/a"
            print(
                f"{arm:32s} {s['root_macro_strict_success']*100:7.2f}% {no:>9s} "
                f"{s['direct_source_exposure_rate']*100:6.1f}% {s['abstention_accuracy']*100:5.1f}% "
                f"{s['repeated_failure_risk_rate']*100:7.1f}% {s['prospective_continuation_rate']*100:5.1f}% "
                f"{s['mean_rendered_tokens']:7.1f} {s['utility_per_1k_total_tokens']:8.4f} {s['utility_per_1k_solver_tokens']:8.4f}"
            )
        print("-- Paired Root Increments (12 held-out roots, 10k bootstrap, exact 2^12 sign-flip):")
        for k, v in bd["held_out_paired_stats"].items():
            ph = f" p_holm={v['p_holm_primary']:.4f}" if "p_holm_primary" in v else ""
            print(
                f"  {k:34s}: {v['mean_diff_pp']:+6.2f} pp  95% CI [{v['ci95_low_pp']:+6.2f}, {v['ci95_high_pp']:+6.2f}]  "
                f"p={v['p_two_sided']:.4f}{ph}  ({v['wins']}W/{v['losses']}L/{v['ties']}T)"
            )
        print("  Proxy Gate:", bd["proxy_engineering_gate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
