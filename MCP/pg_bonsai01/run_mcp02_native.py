"""Run PG-BONSAI-01 native MCP-02 dataset, fit (CPU, 4 threads, <=3 GiB RSS), evaluate, summarize, replay."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PG_DIR = Path(__file__).resolve().parent
CFG = PG_DIR / "mcp02_native_cfg.json"
WORK = PG_DIR / "runs" / "mcp02_native"
CKPTS = WORK / "checkpoints"
EVAL_DIR = WORK / "eval"


def run_step(args: list[str], env: dict[str, str]) -> tuple[float, str]:
    t0 = time.perf_counter()
    p = subprocess.run([sys.executable, *args], cwd=ROOT, env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(args)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return dt, p.stdout


def main() -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    CKPTS.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(CFG.read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "4"
    env["MKL_NUM_THREADS"] = "4"
    env["CUDA_VISIBLE_DEVICES"] = ""

    receipts: dict = {"config": str(CFG.relative_to(ROOT)), "device": "cpu", "threads": 4, "rss_cap_gib": 3.0, "fits": {}}

    train_pt = WORK / "train.pt"
    dev_pt = WORK / "dev.pt"
    if not train_pt.exists():
        dt, out = run_step(["-m", "MCP.mcp02.train", "dataset", "--config", str(CFG), "--split", "train", "--out", str(train_pt)], env)
        receipts["train_dataset_s"] = round(dt, 2)
    if not dev_pt.exists():
        dt, out = run_step(["-m", "MCP.mcp02.train", "dataset", "--config", str(CFG), "--split", "dev", "--out", str(dev_pt)], env)
        receipts["dev_dataset_s"] = round(dt, 2)

    for model_name in cfg["models"]:
        ckpt = CKPTS / f"{model_name}.pt"
        dt, out = run_step(
            ["-m", "MCP.mcp02.train", "fit", "--config", str(CFG), "--model", model_name,
             "--train", str(train_pt), "--dev", str(dev_pt), "--out", str(ckpt), "--device", "cpu"],
            env,
        )
        # Also run memprobe to record peak RSS and params
        _, mp_out = run_step(["-m", "MCP.mcp02.run", "memprobe", "--checkpoint", str(ckpt)], env)
        mp = json.loads(mp_out)
        receipts["fits"][model_name] = {"wall_s": round(dt, 2), "memprobe": mp, "fit_tail": out.strip().splitlines()[-1] if out.strip() else ""}
        print(f"[fit] {model_name}: {dt:.1f}s rss={mp.get('rss_mib')} MiB", flush=True)

    dt_eval, _ = run_step(
        ["-m", "MCP.mcp02.run", "evaluate", "--config", str(CFG), "--checkpoints", str(CKPTS), "--out", str(EVAL_DIR)],
        env,
    )
    receipts["evaluate_s"] = round(dt_eval, 2)

    _, sum_out = run_step(["-m", "MCP.mcp02.run", "summarize", "--run", str(EVAL_DIR)], env)
    _, rep_out = run_step(["-m", "MCP.mcp02.run", "replay", "--run", str(EVAL_DIR), "--every", "1"], env)
    receipts["replay"] = rep_out.strip()
    (WORK / "receipts.json").write_text(json.dumps(receipts, indent=2) + "\n", encoding="utf-8")
    print(sum_out)
    print(rep_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
