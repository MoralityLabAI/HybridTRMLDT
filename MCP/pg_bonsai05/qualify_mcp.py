"""Stage 8: Qualify native MCP stdio server (MCP/mcp03/goblin_server.py).

Tests:
- initialize & capability negotiation (MCP 2025-06-18)
- progressive schema discovery (tools/list)
- structured results (compact_context, read_symbol)
- revision binding & cache invalidation on file edit
- idempotency, error handling on unknown tool, and process restart
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def rpc(proc: subprocess.Popen, req_id: int, method: str, params: dict | None = None) -> dict:
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
    proc.stdin.flush()
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("EOF from goblin_server")
    return json.loads(line.decode("utf-8"))


def notify(proc: subprocess.Popen, method: str, params: dict | None = None) -> None:
    msg: dict = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    assert proc.stdin is not None
    proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
    proc.stdin.flush()


def start_goblin() -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "MCP.mcp03.goblin_server"],
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def main() -> int:
    out_path = Path(__file__).resolve().parent / "runs" / "mcp_qualification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    checks: dict[str, dict] = {}

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "sample_repo"
        repo.mkdir()
        (repo / "mod.py").write_text("def add_one(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

        proc = start_goblin()
        try:
            init = rpc(proc, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pg05-qual", "version": "1.0"}})
            notify(proc, "notifications/initialized", {})
            checks["initialize"] = {"ok": "result" in init and "serverInfo" in init["result"], "protocol": init.get("result", {}).get("protocolVersion")}

            tools = rpc(proc, 2, "tools/list", {})
            tool_names = [t["name"] for t in tools.get("result", {}).get("tools", [])]
            checks["tools_list"] = {"ok": set(["compact_context", "read_symbol"]).issubset(tool_names), "tools": tool_names}

            c1 = rpc(proc, 3, "tools/call", {"name": "compact_context", "arguments": {"task": "fix add_one", "repo_path": str(repo), "budget_tokens": 512}})
            sc1 = c1.get("result", {}).get("structuredContent", {})
            rev1 = sc1.get("worktree_revision")
            checks["compact_context"] = {"ok": bool(rev1) and sc1.get("packet_tokens", 0) <= 512, "packet_tokens": sc1.get("packet_tokens"), "rev": rev1}

            # Idempotency check
            c2 = rpc(proc, 4, "tools/call", {"name": "compact_context", "arguments": {"task": "fix add_one", "repo_path": str(repo), "budget_tokens": 512}})
            sc2 = c2.get("result", {}).get("structuredContent", {})
            checks["idempotency"] = {"ok": sc2.get("worktree_revision") == rev1 and sc2.get("packet") == sc1.get("packet")}

            # Revision binding: modify file and verify worktree_revision changes
            time.sleep(0.05)
            (repo / "mod.py").write_text("def add_one(x: int) -> int:\n    return x + 2\n", encoding="utf-8")
            c3 = rpc(proc, 5, "tools/call", {"name": "compact_context", "arguments": {"task": "fix add_one", "repo_path": str(repo), "budget_tokens": 512}})
            rev3 = c3.get("result", {}).get("structuredContent", {}).get("worktree_revision")
            checks["revision_binding"] = {"ok": bool(rev3) and rev3 != rev1, "rev_before": rev1, "rev_after": rev3}

            rs = rpc(proc, 6, "tools/call", {"name": "read_symbol", "arguments": {"repo_path": str(repo), "uri": "mod.py::add_one"}})
            checks["read_symbol"] = {"ok": "return x + 2" in json.dumps(rs)}

            err = rpc(proc, 7, "tools/call", {"name": "nonexistent_tool", "arguments": {}})
            checks["unknown_tool_error"] = {"ok": err.get("result", {}).get("isError") is True or "error" in err}
        finally:
            proc.terminate()
            proc.wait(timeout=5)

        # Process restart check
        proc2 = start_goblin()
        try:
            init2 = rpc(proc2, 1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "pg05-qual", "version": "1.0"}})
            notify(proc2, "notifications/initialized", {})
            c4 = rpc(proc2, 2, "tools/call", {"name": "compact_context", "arguments": {"task": "fix add_one", "repo_path": str(repo), "budget_tokens": 512}})
            checks["process_restart"] = {"ok": "result" in init2 and c4.get("result", {}).get("structuredContent", {}).get("worktree_revision") == rev3}
        finally:
            proc2.terminate()
            proc2.wait(timeout=5)

    all_ok = all(v["ok"] for v in checks.values())
    report = {"all_ok": all_ok, "checks": checks}
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
