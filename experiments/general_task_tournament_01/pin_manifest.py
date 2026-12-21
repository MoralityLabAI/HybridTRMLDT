"""Emit reproducible runtime/checkpoint/gap manifest (`config.json`)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("TOURNEY_MODELS_DIR", "models"))
SERVER_EXE = Path(os.environ.get("TOURNEY_LLAMA_SERVER", "llama-server"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> None:
    git_head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    git_branch = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip()
    srv_ver = subprocess.check_output([str(SERVER_EXE), "--version"], text=True, stderr=subprocess.STDOUT).strip()

    ckpts = {}
    for p in sorted((OUT_DIR / "checkpoints").glob("*.pt")):
        ckpts[p.name] = {"bytes": p.stat().st_size, "sha256": sha256_file(p)}

    ggufs = {}
    for repo, fname, rev in [
        ("Akahsizrr/voltron-1.4-mini-GGUF", "voltron-1.4-mini-Q4_K_M.gguf", "4b4c07641a69"),
        ("Edge-Quant/Nanbeige4.1-3B-Q4_K_M-GGUF", "nanbeige4.1-3b-q4_k_m.gguf", "e43eda3d0c71"),
    ]:
        p = MODELS_DIR / fname
        if p.exists():
            ggufs[fname] = {
                "hf_repo": repo,
                "hf_revision": rev,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }

    manifest = json.loads((OUT_DIR / "data" / "sealed_confirm_manifest.json").read_text(encoding="utf-8"))

    cfg = {
        "experiment": "general_task_tournament_01",
        "base_commit_hard_evals": "5ccf479fb84d6c0c8cd58ab6572a554040db279e",
        "reference_commit_loop_gym_03": "e2f670058d6b944d65e2b57f4a62af40181d23f3",
        "current_branch": git_branch,
        "current_head": git_head,
        "runtime": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "os": platform.platform(),
            "device": "CPU (-ngl 0 -t 8, 0 MiB own GPU VRAM)",
            "llama_server_version": srv_ver.splitlines()[0] if srv_ver else "unknown",
            "llama_server_endpoint_mode": "completion (cache_prompt=False, temp=0, --no-jinja --no-warmup)",
        },
        "shared_budgets": {
            "max_total_tokens": 1024,
            "first_call_tokens": 180,
            "check_call_tokens": 80,
            "repair_call_tokens": 180,
            "max_loop_visits": 12,
            "max_tool_calls": 2,
            "escalate_margin_tau": 0.25,
            "json_system_msg": "Output a single JSON object only. Do not include prose, tags, or reasoning. Keep reason under 8 words.",
        },
        "llm_checkpoints": ggufs,
        "neural_checkpoints": ckpts,
        "panel_manifest": manifest,
        "recorded_module_gaps": [
            "Voltron 1.4 Mini transmute_m85/ memory sidecar requires vLLM + Linux/SM80 Triton kernels (vllm and triton absent on this Windows host); standalone Q4_K_M GGUF tested.",
            "Nanbeige 4.1 3B is a 32-layer LlamaForCausalLM (incompatible with Dexy-s-NPU-Runners 22-layer looped Nanbeige 4.2/4.3 XDNA2 runner); run via llama-b12686 CPU (-ngl 0 -t 8).",
            "Black-box llama-server exposes text completion only; MoLT/RLT do not inject into internal LLM transformer weights (applied natively to the SkillModule trm_stab stack).",
            "SkillModule lacks a native built-in molt flag (RuleLoop has molt=True/False); MoLTDepthHead provides an explicit strict-prefix visit-depth mixing head over SkillModule visit logits.",
            "hard_evals_01 did not commit .pt weights; trm_stab checkpoints were freshly trained on strictly disjoint synthetic train templates using the exact hard_evals_01 SkillModule code.",
        ],
    }
    (OUT_DIR / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR / 'config.json'}")


if __name__ == "__main__":
    main()
