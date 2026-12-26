"""CLI entrypoint for the pruned OptimalHybridArchitecture (lazy XDNA2 NPU + SHA-256 receipts)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .optimal_hybrid_arch import OptimalHybridArchitecture, sha256_canonical


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "\n".join(json.dumps(r, sort_keys=True, ensure_ascii=True, separators=(",", ":")) for r in rows) + "\n"
    path.write_bytes(raw.encode("utf-8"))


def _make_replay_runner(telemetry_path: Path):
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    for row in _load_jsonl(telemetry_path):
        mk = str(row["model_key"])
        by_model.setdefault(mk, {})[str(row["play_id"])] = dict(row["data"])

    def _runner(model_key: str, items: Sequence[Mapping[str, Any]], _ckpt: Path | None) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        src = by_model.get(model_key, {})
        out = {str(it["play_id"]): src[str(it["play_id"])] for it in items}
        return out, {"model_key": model_key, "loaded": False, "resumed": len(items), "generated": 0, "load_s": 0.0, "gen_s": 0.0}

    return _runner


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute the pruned OptimalHybridArchitecture on a JSONL batch.")
    ap.add_argument("--input", type=Path, required=True, help="Input JSONL (play_id, passage, pivot_query, optional ground_truth_status).")
    ap.add_argument("--output", type=Path, required=True, help="Output receipts JSONL.")
    ap.add_argument("--hw-receipt", type=Path, default=None, help="Optional HW receipt JSON output path.")
    ap.add_argument("--ckpt-dir", type=Path, default=None, help="Optional per-model JSONL checkpoint directory.")
    ap.add_argument("--no-tier0b", action="store_true", help="Disable CB24 Tier-0b lexical retrieval-first gate.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--live-npu", action="store_true", help="Run lazy live AMD XDNA2 NPU inference (0 MiB GPU VRAM).")
    mode.add_argument("--replay-telemetry", type=Path, help="Replay deterministically from an archived telemetry JSONL.")
    args = ap.parse_args(argv)

    items = _load_jsonl(args.input)
    runner = _make_replay_runner(args.replay_telemetry) if args.replay_telemetry else None
    arch = OptimalHybridArchitecture(
        batch_runner=runner,
        enable_tier0b_cb24=(not args.no_tier0b),
        ckpt_dir=args.ckpt_dir,
    )
    receipts, hw = arch.run_batch(items)
    _write_jsonl(args.output, receipts)
    if args.hw_receipt is not None:
        args.hw_receipt.parent.mkdir(parents=True, exist_ok=True)
        hw["receipts_sha256"] = sha256_canonical([r["receipt_sha256"] for r in receipts])
        args.hw_receipt.write_bytes((json.dumps(hw, indent=2, sort_keys=True, ensure_ascii=True) + "\n").encode("utf-8"))
    print(json.dumps({"n_queries": len(receipts), "tier_resolved_counts": hw["tier_resolved_counts"], "models_loaded": hw["models_loaded"], "models_skipped": hw["models_skipped"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
