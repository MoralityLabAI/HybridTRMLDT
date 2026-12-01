"""Stage I: Official MCP SDK interoperability qualification against MCP/mcp03/goblin_server.py."""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[2]


async def run_checks() -> dict:
    checks: dict[str, dict] = {}
    sdk_ver = version("mcp")

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "sdk_repo"
        repo.mkdir()
        (repo / "calc.py").write_text("def mul(a: int, b: int) -> int:\n    return a * b\n", encoding="utf-8")

        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "MCP.mcp03.goblin_server"],
            cwd=str(ROOT),
        )
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await session.initialize()
                s_name = getattr(getattr(init, "server_info", None), "name", None) or getattr(getattr(init, "serverInfo", None), "name", "")
                checks["sdk_initialize"] = {"ok": bool(s_name), "server": s_name, "mcp_sdk": sdk_ver}

                tools_res = await session.list_tools()
                names = [t.name for t in tools_res.tools]
                checks["sdk_list_tools"] = {"ok": {"compact_context", "read_symbol"}.issubset(names), "tools": names}

                r1 = await session.call_tool("compact_context", {"task": "fix mul", "repo_path": str(repo), "budget_tokens": 512})
                sc1 = getattr(r1, "structured_content", None) or getattr(r1, "structuredContent", None) or json.loads(r1.content[0].text)
                rev1 = sc1.get("worktree_revision")
                checks["sdk_compact_context"] = {"ok": bool(rev1) and sc1.get("packet_tokens", 0) <= 512, "packet_tokens": sc1.get("packet_tokens")}

                # Concurrent calls
                c_a, c_b = await asyncio.gather(
                    session.call_tool("compact_context", {"task": "fix mul", "repo_path": str(repo), "budget_tokens": 256}),
                    session.call_tool("read_symbol", {"repo_path": str(repo), "uri": "calc.py::mul"}),
                )
                is_err_a = getattr(c_a, "is_error", getattr(c_a, "isError", False))
                checks["sdk_concurrent_calls"] = {
                    "ok": (not is_err_a) and ("return a * b" in c_b.content[0].text),
                }

                # Revision binding after edit
                time.sleep(0.05)
                (repo / "calc.py").write_text("def mul(a: int, b: int) -> int:\n    return a * b + 1\n", encoding="utf-8")
                r2 = await session.call_tool("compact_context", {"task": "fix mul", "repo_path": str(repo), "budget_tokens": 512})
                sc2 = getattr(r2, "structured_content", None) or getattr(r2, "structuredContent", None) or json.loads(r2.content[0].text)
                rev2 = sc2.get("worktree_revision")
                checks["sdk_revision_binding"] = {"ok": bool(rev2) and rev2 != rev1}

        # Durable process restart
        async with stdio_client(params) as (read2, write2):
            async with ClientSession(read2, write2) as session2:
                await session2.initialize()
                r3 = await session2.call_tool("compact_context", {"task": "fix mul", "repo_path": str(repo), "budget_tokens": 512})
                sc3 = getattr(r3, "structured_content", None) or getattr(r3, "structuredContent", None) or json.loads(r3.content[0].text)
                checks["sdk_process_restart"] = {"ok": sc3.get("worktree_revision") == rev2}

    return {"mcp_sdk_version": sdk_ver, "all_ok": all(v["ok"] for v in checks.values()), "checks": checks}


def main() -> int:
    out_path = Path(__file__).resolve().parent / "runs" / "mcp_sdk_qualification.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(run_checks())
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
