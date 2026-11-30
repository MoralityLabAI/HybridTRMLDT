"""Run Inky Mini teacher rollouts against a live OpenAI-compatible server."""
from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from MCP.mcp03.goblin_server import GoblinService
from MCP.mcp03.repo import SnapshotStore, load_instances
from MCP.mcp03.swebench_e2e import INSTRUCTIONS, edits_to_diff, export_tree
from MCP.pg_bonsai01.run_bonsai_goblin import verify_patch

WORK = ROOT / "MCP" / "pg_bonsai01" / "runs" / "platformer"
OUT = ROOT / "MCP" / "pg_bonsai01" / "runs" / "inky_teacher"
CKPT = ROOT / "MCP" / "pg_bonsai01" / "runs" / "mcp02_native" / "checkpoints" / "trm_ldt_c2i1_d48.pt"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    store = SnapshotStore(WORK / "repos", WORK / "cache")
    instances = load_instances(WORK / "data" / "test.jsonl")

    rows, traces = [], []
    for arm in ("bm25", "learned"):
        if arm == "learned" and CKPT.exists():
            os.environ["MCP03_ROUTER_CHECKPOINT"] = str(CKPT)
        else:
            os.environ.pop("MCP03_ROUTER_CHECKPOINT", None)
        svc = GoblinService()
        for inst in instances:
            tree = OUT / "trees" / inst["instance_id"]
            export_tree(store.bare(inst["repo"]), inst["base_commit"], tree)
            pinfo = svc.call("compact_context", {
                "task": inst["problem_statement"],
                "repo_path": str(tree),
                "budget_tokens": 1024,
                "max_tool_calls": 24,
                "arm": "hybrid",
                "compose": True,
            })["structuredContent"]
            msgs = [
                {"role": "system", "content": "Output only the requested SEARCH/REPLACE block(s)."},
                {"role": "user", "content": f"{INSTRUCTIONS}\nISSUE:\n{inst['problem_statement']}\n\nCONTEXT PACKET ({pinfo['packet_tokens']} tokens):\n{pinfo['packet']}\n"},
            ]
            body = json.dumps({"model": "inkling-2-mini", "messages": msgs, "temperature": 0.0, "max_tokens": 1536}).encode()
            req = urllib.request.Request("http://127.0.0.1:18191/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            resp = json.loads(urllib.request.urlopen(req, timeout=120).read().decode())
            ans = resp["choices"][0]["message"].get("content") or ""
            u = resp.get("usage", {})
            patch, estats = edits_to_diff(ans, tree) if ans else ("", {"edits_parsed": 0, "edits_applied": 0, "edits_failed": 0})
            acc, vmsg = verify_patch(tree, patch) if patch else (False, "no_edits")
            rows.append({
                "instance_id": inst["instance_id"],
                "model": "inky-2-mini",
                "arm": arm,
                "budget": 1024,
                "accepted": acc,
                "verify_msg": vmsg,
                "provider_input_tokens": u.get("prompt_tokens", 0),
                "provider_output_tokens": u.get("completion_tokens", 0),
                "total_tokens": u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
                "packet_tokens": pinfo["packet_tokens"],
                **estats,
            })
            traces.append({
                "root": inst["instance_id"],
                "model": "inky-2-mini",
                "arm": arm,
                "budget": 1024,
                "accepted": acc,
                "messages": msgs + [{"role": "assistant", "content": ans}],
                "packet_tokens": pinfo["packet_tokens"],
                "total_tokens": u.get("prompt_tokens", 0) + u.get("completion_tokens", 0),
            })
        acc_n = sum(r["accepted"] for r in rows if r["arm"] == arm)
        print(f"inky-2-mini {arm}@1024: {acc_n}/8", flush=True)

    (OUT / "receipts.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    with (OUT / "traces.jsonl").open("w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
