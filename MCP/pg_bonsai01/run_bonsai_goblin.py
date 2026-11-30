"""Evaluate local Bonsai checkpoints with Pocket Goblin across packet budgets (256/512/1024/2048)
and arms (raw, bm25, learned), verify edits with repo unit tests, and collect native SFT/DPO trajectories.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from MCP.mcp03.goblin_server import GoblinService  # noqa: E402
from MCP.mcp03.repo import SnapshotStore, load_instances  # noqa: E402
from MCP.mcp03.swebench_e2e import INSTRUCTIONS, edits_to_diff, export_tree  # noqa: E402

LLAMA_SERVER = Path(r"C:\Users\patri\tools\llama-prism-b12178\bin\llama-server.exe")
VRAMORAMA = Path(r"C:\Users\patri\AppData\Local\Programs\vramorama\vramorama.exe")

LOCAL_MODELS = [
    {"id": "bonsai-2-2b", "gguf": Path(r"C:\Users\patri\models\ternary-bonsai-2-2b\Ternary-Bonsai-2-2B-PTQ1_0.gguf"), "vram": "4G", "ctx": 8192},
    {"id": "bonsai-2-4b", "gguf": Path(r"C:\Users\patri\models\ternary-bonsai-2-4b\Ternary-Bonsai-2-4B-PTQ1_0.gguf"), "vram": "5G", "ctx": 8192},
    {"id": "bonsai-8b", "gguf": Path(r"C:\Users\patri\models\bonsai-8b\Bonsai-8B-Q1_0.gguf"), "vram": "6G", "ctx": 8192},
    {"id": "bonsai-2-9b", "gguf": Path(r"C:\Users\patri\models\ternary-bonsai-2-9b\Ternary-Bonsai-2-9B-PTQ1_0.gguf"), "vram": "7G", "ctx": 8192},
]
INKY_TEACHER = {"id": "inky-2-mini", "gguf": Path(r"C:\Users\patri\models\inkling-2-mini\Inkling-2-Mini-UD-Q4_K_M.gguf"), "vram": "15G", "ctx": 8192}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def chat_complete(base_url: str, model: str, messages: list[dict], max_tokens: int = 512, timeout: int = 120) -> dict:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(f"{base_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server(base_url: str, proc: subprocess.Popen, timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base_url}/v1/models", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError("llama-server did not become ready in time")


def start_server(gguf: Path, model_id: str, port: int, ctx: int, vram: str, log_path: Path) -> subprocess.Popen:
    if model_id == "inky-2-mini":
        inner = ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--",
                 "/opt/squid5080/bin/squid5090", "serve", "/opt/squid5080/model", "--host", "127.0.0.1", "--port", str(port)]
    else:
        inner = [str(LLAMA_SERVER), "-m", str(gguf), "--alias", model_id, "--host", "127.0.0.1",
                 "--port", str(port), "-c", str(ctx), "-np", "1", "-ngl", "99"]
    cmd = [str(VRAMORAMA), "run", "--vram", vram, "--owner", f"pg-bonsai01-{model_id}", "--", *inner]
    log_f = open(log_path, "w", encoding="utf-8")
    return subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)


def flush_outputs(out_dir: Path, model_manifest: list[dict], all_rows: list[dict], all_traces: list[dict]) -> None:
    summary = {}
    for r in all_rows:
        key = f"{r['model']}|{r['arm']}|{r['budget']}"
        s = summary.setdefault(key, {"model": r["model"], "arm": r["arm"], "budget": r["budget"], "n": 0, "accepted": 0, "total_tokens": 0, "packet_tokens": 0})
        s["n"] += 1
        s["accepted"] += int(r["accepted"])
        s["total_tokens"] += r["total_tokens"]
        s["packet_tokens"] += r["packet_tokens"]
    for s in summary.values():
        s["success_rate"] = round(s["accepted"] / s["n"], 4) if s["n"] else 0.0
        s["cost_per_accept"] = round(s["total_tokens"] / s["accepted"], 1) if s["accepted"] else None

    sft_rows = [t for t in all_traces if t["accepted"]]
    by_root: dict[str, list[dict]] = {}
    for t in all_traces:
        by_root.setdefault(t["root"], []).append(t)
    dpo_rows = []
    for root, group in by_root.items():
        wins = sorted([g for g in group if g["accepted"]], key=lambda x: x["total_tokens"])
        losses = [g for g in group if not g["accepted"]]
        if wins and losses:
            dpo_rows.append({"root": root, "prompt": wins[0]["messages"][:-1], "chosen": [wins[0]["messages"][-1]], "rejected": [losses[0]["messages"][-1]]})
        elif len(wins) >= 2 and wins[0]["total_tokens"] < wins[-1]["total_tokens"]:
            dpo_rows.append({"root": root, "prompt": wins[0]["messages"][:-1], "chosen": [wins[0]["messages"][-1]], "rejected": [wins[-1]["messages"][-1]]})

    (out_dir / "models_manifest.json").write_text(json.dumps(model_manifest, indent=2) + "\n", encoding="utf-8")
    (out_dir / "receipts.json").write_text(json.dumps(all_rows, indent=2) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(list(summary.values()), indent=2) + "\n", encoding="utf-8")
    with (out_dir / "bonsai_native_sft.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row) + "\n")
    with (out_dir / "bonsai_native_dpo.jsonl").open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row) + "\n")


def verify_patch(tree: Path, patch_text: str) -> tuple[bool, str]:
    if not patch_text.strip():
        return False, "empty_patch"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(tree, work)
        p_apply = subprocess.run(["git", "apply", "--whitespace=nowarn", "-"], input=patch_text, cwd=work, capture_output=True, text=True)
        if p_apply.returncode != 0:
            return False, f"git_apply_failed: {p_apply.stderr.strip()[:200]}"
        p_test = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=work, capture_output=True, text=True, timeout=30)
        if p_test.returncode == 0:
            return True, "ok"
        return False, f"unittest_failed: {(p_test.stderr or p_test.stdout).strip()[-200:]}"


def eval_condition(
    base_url: str,
    model_id: str,
    instances: list[dict],
    store: SnapshotStore,
    trees_dir: Path,
    arm: str,
    budget: int,
    router_ckpt: Path | None,
) -> tuple[list[dict], list[dict]]:
    if arm == "learned" and router_ckpt is not None:
        os.environ["MCP03_ROUTER_CHECKPOINT"] = str(router_ckpt)
    else:
        os.environ.pop("MCP03_ROUTER_CHECKPOINT", None)
    service = GoblinService() if arm in ("bm25", "learned") else None

    rows, traces = [], []
    for inst in instances:
        bare = store.bare(inst["repo"])
        tree = trees_dir / inst["instance_id"]
        export_tree(bare, inst["base_commit"], tree)

        packet_info = {"packet": "", "packet_tokens": 0, "tool_calls": 0, "local_result_tokens": 0, "router": arm}
        t_ret = 0.0
        if service is not None:
            t0 = time.perf_counter()
            res = service.call("compact_context", {
                "task": inst["problem_statement"],
                "repo_path": str(tree),
                "budget_tokens": budget,
                "max_tool_calls": 24,
                "arm": "hybrid",
                "compose": True,
            })
            t_ret = time.perf_counter() - t0
            packet_info = res["structuredContent"]

        user_prompt = f"{INSTRUCTIONS}\nISSUE:\n{inst['problem_statement']}\n"
        if packet_info.get("packet"):
            user_prompt += f"\nCONTEXT PACKET ({packet_info.get('packet_tokens', 0)} tokens):\n{packet_info['packet']}\n"
        messages = [
            {"role": "system", "content": "You are a concise, accurate code repair assistant. Output only the requested SEARCH/REPLACE block(s)."},
            {"role": "user", "content": user_prompt},
        ]

        t1 = time.perf_counter()
        err = None
        answer = ""
        in_tok, out_tok = 0, 0
        try:
            resp = chat_complete(base_url, model_id, messages, max_tokens=512)
            answer = resp["choices"][0]["message"]["content"] or ""
            usage = resp.get("usage", {})
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
        except Exception as e:
            err = str(e)
        t_inf = time.perf_counter() - t1

        patch_text, edit_stats = edits_to_diff(answer, tree) if answer else ("", {"edits_parsed": 0, "edits_applied": 0, "edits_failed": 0})
        accepted, verify_msg = verify_patch(tree, patch_text) if patch_text else (False, err or "no_edits")

        rec = {
            "instance_id": inst["instance_id"],
            "model": model_id,
            "arm": arm,
            "budget": budget,
            "accepted": accepted,
            "verify_msg": verify_msg,
            "provider_input_tokens": in_tok,
            "provider_output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "packet_tokens": packet_info.get("packet_tokens", 0),
            "tool_calls": packet_info.get("tool_calls", 0),
            "local_result_tokens": packet_info.get("local_result_tokens", 0),
            "router": packet_info.get("router", arm),
            "retrieval_s": round(t_ret, 3),
            "inference_s": round(t_inf, 3),
            **edit_stats,
        }
        rows.append(rec)
        traces.append({
            "root": inst["instance_id"],
            "model": model_id,
            "arm": arm,
            "budget": budget,
            "accepted": accepted,
            "messages": messages + [{"role": "assistant", "content": answer}],
            "packet_tokens": packet_info.get("packet_tokens", 0),
            "total_tokens": in_tok + out_tok,
        })
    return rows, traces


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=ROOT / "MCP" / "pg_bonsai01" / "runs" / "platformer")
    ap.add_argument("--out", type=Path, default=ROOT / "MCP" / "pg_bonsai01" / "runs" / "bonsai_goblin")
    ap.add_argument("--router-ckpt", type=Path, default=ROOT / "MCP" / "pg_bonsai01" / "runs" / "mcp02_native" / "checkpoints" / "trm_ldt_c2i1_d48.pt")
    ap.add_argument("--port", type=int, default=18191)
    ap.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--arms", nargs="+", default=["raw", "bm25", "learned"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--server-timeout", type=int, default=300)
    ap.add_argument("--include-inky", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    trees_dir = args.out / "trees"
    store = SnapshotStore(args.work / "repos", args.work / "cache")
    instances = load_instances(args.work / "data" / "test.jsonl")

    models_to_run = [m for m in LOCAL_MODELS if m["gguf"].exists()]
    if args.include_inky and INKY_TEACHER["gguf"].exists():
        models_to_run.append(INKY_TEACHER)
    if args.models:
        models_to_run = [m for m in models_to_run if m["id"] in args.models]

    all_rows, all_traces = [], []
    model_manifest = []
    base_url = f"http://127.0.0.1:{args.port}"

    for m in models_to_run:
        m_sha = sha256_file(m["gguf"])
        model_manifest.append({"id": m["id"], "gguf_name": m["gguf"].name, "bytes": m["gguf"].stat().st_size, "sha256": m_sha})
        print(f"[server] starting {m['id']} ({m['gguf'].name})", flush=True)
        proc = start_server(m["gguf"], m["id"], args.port, m["ctx"], m["vram"], args.out / f"{m['id']}.server.log")
        try:
            wait_server(base_url, proc, timeout_s=args.server_timeout)
            if "raw" in args.arms:
                rows_raw, tr_raw = eval_condition(base_url, m["id"], instances, store, trees_dir, "raw", 0, None)
                all_rows.extend(rows_raw)
                all_traces.extend(tr_raw)
                print(f"  [{m['id']}] raw: {sum(r['accepted'] for r in rows_raw)}/{len(rows_raw)}", flush=True)

            # Packet sweep: bm25 and learned across 256/512/1024/2048
            arms = [a for a in args.arms if a != "raw" and (a != "learned" or args.router_ckpt.exists())]
            for budget in args.budgets:
                for arm in arms:
                    rows, tr = eval_condition(base_url, m["id"], instances, store, trees_dir, arm, budget, args.router_ckpt)
                    all_rows.extend(rows)
                    all_traces.extend(tr)
                    acc = sum(r["accepted"] for r in rows)
                    tot_tok = sum(r["total_tokens"] for r in rows)
                    cpa = round(tot_tok / acc, 1) if acc else None
                    print(f"  [{m['id']}] {arm}@{budget}: {acc}/{len(rows)} cost/acc={cpa}", flush=True)
            flush_outputs(args.out, model_manifest, all_rows, all_traces)
        except Exception as e:
            print(f"[server] {m['id']} failed: {e}", flush=True)
        finally:
            if m["id"] == "inky-2-mini":
                subprocess.run(["wsl.exe", "-u", "root", "--", "pkill", "-f", "squid5090"], capture_output=True)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    flush_outputs(args.out, model_manifest, all_rows, all_traces)
    print(f"Done: {len(all_rows)} runs", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
