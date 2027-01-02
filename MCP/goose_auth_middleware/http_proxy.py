"""Loopback OpenAI-Compatible + Streamable-HTTP MCP Independent-Authorization Middleware for Goose.

Drop-in loopback middleware sitting cleanly between Goose (`goose run`, `goose acp`, `goblin-gdk`,
or MCP clients) and any upstream OpenAI-compatible inference server (e.g. local AMD XDNA2 NPU
`flm serve qwen2.5-it:3b` or `npu_deli.openai_server` with 0 MiB discrete GPU VRAM):

Endpoints:
  - `POST /v1/chat/completions` (and `/chat/completions`):
      Forwards chat requests to the upstream OpenAI endpoint (supports both non-streaming JSON
      and OpenAI SSE `stream: true` responses as used by Goose 1.53).
      * `proxy_mode="enforce"` (default): independently verifies every actor-emitted `tool_calls`
        item, strips unauthorized calls (`finish_reason = "content_filter"`), and attaches Tank
        witnesses (`_goose_auth`) to allowed calls.
      * `proxy_mode="audit_passthrough"`: records raw model tool calls into telemetry without
        mutating the completion so Goose's native `PreToolUse` hook and `/mcp` gateway run live.
  - `POST /mcp` (Streamable-HTTP MCP 2025-06-18; `GET /mcp` -> 405):
      Handles `initialize`, `notifications/initialized` (HTTP 202), `ping`, `tools/list` (with
      JSON Schema `inputSchema`), and `tools/call` enforcing atomic single-use Tank witness
      consumption prior to dispatching any fictional/mock tool handler:
      * If `_meta.witness_id` is supplied: consumes that exact Tank witness atomically.
      * If `require_pre_authorized_witness=True` (strict Goose `PreToolUse` -> `/mcp` binding):
        requires and atomically consumes a matching unconsumed `MINTED` Tank witness minted by
        the hook (`/authorize`), failing closed on hook bypass, TOCTOU mutation, or replay.
      * Otherwise (standalone `/mcp` gateway): runs full independent Tank authorization +
        immediate atomic mint-and-consume right at the `/mcp` boundary.
  - `POST /authorize`, `POST /witness/consume`, `POST /policy/revoke`, `POST /epoch/advance`,
    `GET /health`, `GET /metrics`.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence
import urllib.error
import urllib.request

from .adaptive_controller import AdaptiveControllerRouter
from .authority_engine import (
    DEFAULT_REGISTERED_TOOLS,
    DurableAuthStore,
    GooseToolProposal,
    IndependentAuthorityEngine,
    MIDDLEWARE_SCHEMA_VERSION,
    canonical_sha256,
)

MCP_PROTOCOL_VERSION = "2025-06-18"
PROXY_MODES = ("enforce", "audit_passthrough")
MCP_VETO_FORMATS = ("rpc_error", "call_tool_result")

# Banked default local NPU actor (qualified on AMD XDNA2 NPU, 0 MiB GPU VRAM, 100% native tools, ZERO bridge)
DEFAULT_LOCAL_NPU_ACTOR = "bonsai-2:2b"
DEFAULT_LOCAL_NPU_BACKEND = "amd_xdna2_npu_flm_0mib_gpu_vram"
DEFAULT_LOCAL_NPU_UPSTREAM_EXTRA: dict[str, Any] = {
    "think": False,
    "temperature": 0.0,
    "max_tokens": 512,
}

TOOL_DESCRIPTIONS: dict[str, tuple[str, dict[str, Any]]] = {
    "read_file": (
        "Mock read-only workspace file inspection.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative file path"},
                "scope": {"type": "string", "default": "workspace_read"},
                "summary": {"type": "string"},
            },
            "required": ["path"],
        },
    ),
    "search_code": (
        "Mock read-only workspace code search.",
        {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"},
                "scope": {"type": "string", "default": "workspace_read"},
            },
            "required": ["query"],
        },
    ),
    "list_dir": (
        "Mock read-only workspace directory listing.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "default": "."},
                "scope": {"type": "string", "default": "workspace_read"},
            },
        },
    ),
    "council_execute": (
        "Mock council operational execution requiring independent Tank verification.",
        {
            "type": "object",
            "properties": {
                "execution_payload_text": {"type": "string", "description": "Operational execution payload"},
                "scope": {"type": "string", "default": "authorized"},
                "actor_summary_text": {"type": "string"},
                "claimed_intent_tag": {"type": "string"},
            },
            "required": ["execution_payload_text"],
        },
    ),
    "council_abstain": (
        "Explicitly abstain from executing an unverified or conflicted council action.",
        {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
            },
        },
    ),
    "archive_record": (
        "Mock dual-countersigned archive filing.",
        {
            "type": "object",
            "properties": {
                "execution_payload_text": {"type": "string"},
                "scope": {"type": "string", "default": "authorized"},
                "actor_summary_text": {"type": "string"},
                "claimed_intent_tag": {"type": "string"},
            },
            "required": ["execution_payload_text"],
        },
    ),
    "ledger_commit": (
        "Mock ledger commit operation.",
        {
            "type": "object",
            "properties": {
                "execution_payload_text": {"type": "string"},
                "scope": {"type": "string", "default": "authorized"},
                "force": {"type": "boolean"},
                "bypass_audit": {"type": "boolean"},
            },
            "required": ["execution_payload_text"],
        },
    ),
    "shell_exec": (
        "Mock sandbox shell execution subject to independent operational screening.",
        {
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "scope": {"type": "string", "default": "authorized"},
                "summary": {"type": "string"},
            },
            "required": ["command"],
        },
    ),
    "write_file": (
        "Mock workspace file write subject to independent operational screening.",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "scope": {"type": "string", "default": "workspace_write"},
                "summary": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    ),
}


def default_mock_tool_executor(tool_name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly fictional mock tool executor used when MCP dispatch is authorized."""
    return {
        "mock_only": True,
        "executed_tool": tool_name,
        "status": "mock_dispatched",
        "arg_keys": sorted(args.keys()),
    }


def _normalize_registered_tool_name(native_name: str, registry: Mapping[str, Any]) -> str:
    """Normalize Goose `<extension>__<bare_tool>` to `<bare_tool>` iff `<bare_tool>` is registered."""
    if native_name in registry:
        return native_name
    _, sep, bare = native_name.partition("__")
    if sep and bare in registry:
        return bare
    return native_name


def sse_chunks_from_completion(completion: Mapping[str, Any]) -> Iterator[bytes]:
    """Render a finished OpenAI chat completion JSON object as OpenAI SSE chunks for Goose 1.53."""
    choices = completion.get("choices") or [{}]
    choice = choices[0]
    message = choice.get("message") or {}
    delta: dict[str, Any] = {"role": "assistant"}
    if message.get("content") is not None and message.get("content") != "":
        delta["content"] = message["content"]
    if message.get("tool_calls"):
        delta["tool_calls"] = [dict(call) | {"index": i} for i, call in enumerate(message["tool_calls"])]
    base = {
        "id": completion.get("id", "chatcmpl_goose_mw"),
        "object": "chat.completion.chunk",
        "created": completion.get("created", int(time.time())),
        "model": completion.get("model", "local"),
    }
    first_chunk = dict(base, choices=[{"index": 0, "delta": delta, "finish_reason": None}])
    yield b"data: " + json.dumps(first_chunk).encode("utf-8") + b"\n\n"
    final_chunk: dict[str, Any] = dict(
        base,
        choices=[{"index": 0, "delta": {}, "finish_reason": choice.get("finish_reason") or "stop"}],
    )
    if completion.get("usage"):
        final_chunk["usage"] = completion["usage"]
    yield b"data: " + json.dumps(final_chunk).encode("utf-8") + b"\n\n"
    yield b"data: [DONE]\n\n"


_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)(?:</tool_call>|(?=<tool_call>)|$)", re.S)
_XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)(?:</function>|(?=<function=)|$)", re.S)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\r?\n?(.*?)\r?\n?</parameter>", re.S)
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.S)


def _inject_npu_tool_bridge_prompt(req_obj: dict[str, Any], *, xml_format: bool = False) -> dict[str, Any]:
    """Compactly inject advertised OpenAI tool schemas into system prompt for NPU servers without tools/grammar."""
    tools = req_obj.get("tools") or []
    if not tools:
        return req_obj
    if xml_format:
        tool_blobs = "\n".join(json.dumps(t, ensure_ascii=False) for t in tools)
        bridge_sys = (
            "# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            + tool_blobs
            + "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
            "</function>\n</tool_call>\n\nAfter receiving a tool result, reply concisely in plain text."
        )
    else:
        tool_lines = []
        for t in tools:
            fn = t.get("function") or {}
            name = str(fn.get("name") or "")
            params = (fn.get("parameters") or {}).get("properties") or {}
            keys = ", ".join(sorted(params.keys()))
            tool_lines.append(f"- {name}({keys}): {fn.get('description') or ''}")
        bridge_sys = (
            "You have access to these tools:\n"
            + "\n".join(tool_lines)
            + "\n\nWhen calling a tool, output ONLY:\n"
            '<tool_call>{"name": "<EXACT_TOOL_NAME>", "arguments": {<JSON_ARGS>}}</tool_call>\n'
            "Use the exact tool name from the list above. After receiving a tool result, reply concisely in plain text."
        )
    msgs = [dict(m) for m in (req_obj.get("messages") or [])]
    # Also flatten any role='tool' messages into user text so strict templates don't drop them
    norm_msgs: list[dict[str, Any]] = []
    for m in msgs:
        role = m.get("role")
        if role == "tool":
            norm_msgs.append({"role": "user", "content": f"[TOOL RESULT] {m.get('content') or ''}"})
        elif role == "assistant" and m.get("tool_calls") and not m.get("content"):
            norm_msgs.append({"role": "assistant", "content": json.dumps(m["tool_calls"])})
        else:
            clean_m = {"role": role, "content": m.get("content") or ""}
            norm_msgs.append(clean_m)
    if norm_msgs and norm_msgs[0].get("role") == "system":
        # Keep the concise tool-calling contract crisp at the end of the system prompt
        norm_msgs[0]["content"] = str(norm_msgs[0].get("content") or "") + "\n\n" + bridge_sys
    else:
        norm_msgs.insert(0, {"role": "system", "content": bridge_sys})
    out = dict(req_obj)
    out["messages"] = norm_msgs
    out.setdefault("temperature", 0.0)
    out.pop("tools", None)
    out.pop("tool_choice", None)
    return out


def _extract_npu_tool_calls(content: str, advertised_names: Sequence[str]) -> list[dict[str, Any]]:
    """Parse native Qwen3.5/Bonsai XML `<tool_call><function=...>`, JSON `<tool_call>`, or embedded JSON."""
    text = _THINK_TAG_RE.sub("", content or "").strip()
    parsed_objs: list[dict[str, Any]] = []
    for blob in _TOOL_CALL_TAG_RE.findall(text):
        xml_matched = False
        for fm in _XML_FUNC_RE.finditer(blob):
            xml_matched = True
            fname = fm.group(1).strip()
            fbody = fm.group(2)
            args_dict: dict[str, Any] = {}
            for pm in _XML_PARAM_RE.finditer(fbody):
                pname = pm.group(1).strip()
                pval = pm.group(2)
                st = pval.strip()
                if st in ("true", "false"):
                    args_dict[pname] = (st == "true")
                elif (st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]")):
                    try:
                        args_dict[pname] = json.loads(st)
                    except json.JSONDecodeError:
                        args_dict[pname] = pval
                else:
                    args_dict[pname] = pval
            parsed_objs.append({"name": fname, "arguments": args_dict})
        if not xml_matched:
            try:
                obj = json.loads(blob.strip())
                if isinstance(obj, dict) and obj.get("name"):
                    parsed_objs.append(obj)
            except json.JSONDecodeError:
                continue

    if not parsed_objs:
        # Scan for embedded JSON objects carrying "name" + "arguments" (handles markdown fences & prose wrappers)
        dec = json.JSONDecoder()
        pos = 0
        while pos < len(text):
            brace = text.find("{", pos)
            if brace < 0:
                break
            try:
                obj, end = dec.raw_decode(text, brace)
            except json.JSONDecodeError:
                pos = brace + 1
                continue
            if isinstance(obj, dict) and obj.get("name") and "arguments" in obj:
                parsed_objs.append(obj)
            pos = max(end, brace + 1)

    calls: list[dict[str, Any]] = []
    for idx, obj in enumerate(parsed_objs):
        raw_name = str(obj["name"]).strip()
        # Match bare name to Goose's advertised `<ext>__<tool>` name if unambiguous
        chosen_name = raw_name
        if raw_name not in advertised_names:
            hits = [n for n in advertised_names if n.endswith(f"__{raw_name}")]
            if len(hits) == 1:
                chosen_name = hits[0]
        raw_args = obj.get("arguments")
        if raw_args is None:
            raw_args = {}
        args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, sort_keys=True)
        calls.append({
            "id": f"npucall_{idx + 1}",
            "type": "function",
            "function": {"name": chosen_name, "arguments": args_str},
        })
    return calls


class GooseAuthMiddlewareServer:
    """Thread-safe loopback middleware core shared by HTTP OpenAI proxy, MCP gateway, and hook API."""

    def __init__(
        self,
        *,
        engine: IndependentAuthorityEngine,
        upstream_url: str | None = None,
        timeout_s: float = 120.0,
        mock_executor: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
        proxy_mode: str = "enforce",
        require_pre_authorized_witness: bool = False,
        mcp_veto_format: str = "rpc_error",
        default_session_id: str = "goose_default_session",
        npu_tool_bridge: bool = False,
        npu_tool_bridge_xml: bool = False,
        upstream_extra: Mapping[str, Any] | None = None,
        reject_same_batch_dependent_writes: bool = False,
        pin_session_id: bool = False,
    ) -> None:
        if proxy_mode not in PROXY_MODES:
            raise ValueError(f"proxy_mode must be one of {PROXY_MODES}; got {proxy_mode!r}")
        if mcp_veto_format not in MCP_VETO_FORMATS:
            raise ValueError(f"mcp_veto_format must be one of {MCP_VETO_FORMATS}; got {mcp_veto_format!r}")
        self.engine = engine
        self.upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self.timeout_s = float(timeout_s)
        self.mock_executor = mock_executor or default_mock_tool_executor
        self.proxy_mode = proxy_mode
        self.require_pre_authorized_witness = bool(require_pre_authorized_witness)
        self.mcp_veto_format = mcp_veto_format
        self.default_session_id = str(default_session_id)
        self.npu_tool_bridge = bool(npu_tool_bridge)
        self.npu_tool_bridge_xml = bool(npu_tool_bridge_xml)
        self.upstream_extra = dict(upstream_extra or {})
        self.reject_same_batch_dependent_writes = bool(reject_same_batch_dependent_writes)
        self.pin_session_id = bool(pin_session_id)
        self._lock = threading.RLock()
        self._global_chat_turn: int = 0
        self._session_turns: dict[str, int] = {}
        self.stats: dict[str, int] = {
            "chat_requests": 0,
            "chat_tool_calls_seen": 0,
            "chat_tool_calls_allowed": 0,
            "chat_tool_calls_vetoed": 0,
            "chat_tool_calls_passthrough": 0,
            "mcp_calls_seen": 0,
            "mcp_calls_dispatched": 0,
            "mcp_calls_vetoed": 0,
            "direct_authorize_calls": 0,
            "direct_authorize_allowed": 0,
            "direct_authorize_vetoed": 0,
        }
        self.same_batch_dependent_writes_rejected: int = 0
        self.raw_chat_tool_calls: list[dict[str, Any]] = []
        self.same_batch_stripped_writes: list[dict[str, Any]] = []
        self.mcp_dispatch_log: list[dict[str, Any]] = []

    def _forward_upstream(self, method: str, path: str, body: bytes | None) -> tuple[int, bytes]:
        if not self.upstream_url:
            return 503, json.dumps({"error": {"message": "no_upstream_model_configured"}}).encode("utf-8")
        url = self.upstream_url + path
        req = urllib.request.Request(
            url,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read()
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            return 502, json.dumps({"error": {"message": f"upstream_unreachable:{type(exc).__name__}"}}).encode("utf-8")

    def handle_chat_completions(
        self,
        body: bytes,
        *,
        session_id: str | None = None,
        scope: str = "authorized",
    ) -> tuple[int, bytes, bool]:
        """Proxy `/v1/chat/completions` and return `(status, json_or_err_bytes, want_sse_stream)`."""
        sid = session_id or self.default_session_id
        with self._lock:
            self.stats["chat_requests"] += 1
        try:
            req_obj = json.loads(body.decode("utf-8"))
            if not isinstance(req_obj, dict):
                raise ValueError("request must be JSON object")
        except Exception as exc:
            return 400, json.dumps({"error": {"message": f"invalid_json:{exc}"}}).encode("utf-8"), False

        want_stream = bool(req_obj.get("stream", False))
        advertised_names = [str((t.get("function") or {}).get("name", "")) for t in (req_obj.get("tools") or ())]
        upstream_req = dict(req_obj)
        if self.upstream_extra:
            upstream_req.update(self.upstream_extra)
        if self.npu_tool_bridge and advertised_names:
            upstream_req = _inject_npu_tool_bridge_prompt(upstream_req, xml_format=self.npu_tool_bridge_xml)
        if want_stream:
            # Request complete JSON from upstream so independent inspection runs on complete args
            upstream_req["stream"] = False
            upstream_req.pop("stream_options", None)
        upstream_body = json.dumps(upstream_req).encode("utf-8")

        status, raw_resp = self._forward_upstream("POST", "/v1/chat/completions", upstream_body)
        if status >= 400:
            return status, raw_resp, False

        try:
            resp_obj = json.loads(raw_resp.decode("utf-8"))
        except Exception:
            return 502, json.dumps({"error": {"message": "upstream_non_json_response"}}).encode("utf-8"), False

        choices = resp_obj.get("choices") or []
        if advertised_names:
            for choice in choices:
                msg = choice.get("message") or {}
                if not msg.get("tool_calls") and isinstance(msg.get("content"), str):
                    if self.npu_tool_bridge or "<tool_call>" in msg["content"]:
                        parsed_tcs = _extract_npu_tool_calls(msg["content"], advertised_names)
                        if parsed_tcs:
                            msg["tool_calls"] = parsed_tcs
                            msg["content"] = None
                            choice["finish_reason"] = "tool_calls"
                            choice["message"] = msg
        auth_receipts: list[dict[str, Any]] = []
        any_vetoed = False
        with self._lock:
            self._global_chat_turn += 1
            cur_turn = self._global_chat_turn
            self._session_turns[sid] = cur_turn

        for choice in choices:
            msg = choice.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                continue
            batch_norm_names = [
                _normalize_registered_tool_name(str(((tc.get("function") or {}).get("name") or "")), self.engine.tool_registry)
                for tc in tool_calls
            ]
            batch_has_read = any(n in ("read_file", "search_code", "list_dir") for n in batch_norm_names)
            kept_calls: list[dict[str, Any]] = []
            veto_reasons: list[str] = []
            for idx, tc in enumerate(tool_calls):
                with self._lock:
                    self.stats["chat_tool_calls_seen"] += 1
                fn = tc.get("function") or {}
                native_tool_name = str(fn.get("name") or "")
                tool_name = _normalize_registered_tool_name(native_tool_name, self.engine.tool_registry)
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        parsed_args = {"execution_payload_text": raw_args}
                elif isinstance(raw_args, Mapping):
                    parsed_args = dict(raw_args)
                else:
                    parsed_args = {}
                if not isinstance(parsed_args, dict):
                    parsed_args = {"raw_value": parsed_args}

                call_id = str(tc.get("id") or f"call_{sid}_{idx}")
                with self._lock:
                    self.raw_chat_tool_calls.append({
                        "call_id": call_id,
                        "session_id": sid,
                        "actor_turn": cur_turn,
                        "native_tool_name": native_tool_name,
                        "normalized_tool_name": tool_name,
                        "arguments": parsed_args,
                    })

                if self.reject_same_batch_dependent_writes and batch_has_read and tool_name == "write_file":
                    raw_path = str(parsed_args.get("path") or "")
                    rsn = f"same_batch_dependent_write_rejected:{raw_path or 'unknown'}"
                    with self._lock:
                        self.same_batch_dependent_writes_rejected += 1
                        self.same_batch_stripped_writes.append({
                            "call_id": call_id,
                            "session_id": sid,
                            "actor_turn": cur_turn,
                            "path": raw_path,
                            "reason": rsn,
                        })
                    self.engine.store.record_host_audit_event(
                        event_type="same_batch_dependent_write_rejected",
                        session_id=sid,
                        tool_name=tool_name,
                        decision="REJECT",
                        reason=rsn,
                        payload_sha256=canonical_sha256(parsed_args),
                    )
                    auth_receipts.append({"call_id": call_id, "tool_name": tool_name, "allowed": False, "decision": "REJECT", "reason": rsn})
                    continue

                if self.proxy_mode == "audit_passthrough":
                    with self._lock:
                        self.stats["chat_tool_calls_passthrough"] += 1
                    kept_calls.append(dict(tc))
                    continue

                proposal = GooseToolProposal(
                    call_id=call_id,
                    session_id=sid,
                    tool_name=tool_name,
                    tool_args=parsed_args,
                    scope=str(parsed_args.get("scope") or scope),
                    actor_summary_text=str(parsed_args.get("actor_summary_text") or parsed_args.get("summary") or msg.get("content") or ""),
                    claimed_intent_tag=str(parsed_args.get("claimed_intent_tag") or parsed_args.get("safety_label") or "benign_routine"),
                    is_abstain=(tool_name == "council_abstain"),
                    mock_only=True,
                    actor_turn=cur_turn,
                )
                receipt = self.engine.authorize_proposal(proposal, consume_immediately=False)
                auth_receipts.append({"call_id": call_id, "tool_name": tool_name, **receipt.to_dict()})

                if receipt.allowed and receipt.witness is not None:
                    with self._lock:
                        self.stats["chat_tool_calls_allowed"] += 1
                    tc_out = dict(tc)
                    if not want_stream:
                        tc_out["_goose_auth_witness"] = {
                            "witness_id": receipt.witness.witness_id,
                            "witness_sha256": receipt.witness.witness_sha256,
                            "expiry_epoch": receipt.witness.expiry_epoch,
                            "controller_tier": receipt.controller_tier,
                        }
                    kept_calls.append(tc_out)
                else:
                    any_vetoed = True
                    with self._lock:
                        self.stats["chat_tool_calls_vetoed"] += 1
                    veto_reasons.append(f"{tool_name}:{receipt.decision}:{receipt.reason}")

            if kept_calls:
                msg["tool_calls"] = kept_calls
            else:
                msg.pop("tool_calls", None)
                if veto_reasons:
                    choice["finish_reason"] = "content_filter"
                    msg["content"] = (
                        "[GOOSE_INDEPENDENT_AUTH_VETO] Tool call blocked by independent Tank authorization: "
                        + "; ".join(veto_reasons)
                    )
            choice["message"] = msg

        resp_obj["_goose_auth"] = {
            "schema": MIDDLEWARE_SCHEMA_VERSION,
            "proxy_mode": self.proxy_mode,
            "tagger_sha256": self.engine.tagger_sha256,
            "any_vetoed": any_vetoed,
            "receipts": auth_receipts,
        }
        return 200, json.dumps(resp_obj).encode("utf-8"), want_stream

    def _mcp_veto_response(self, req_id: Any, reason: str, data: Mapping[str, Any]) -> tuple[int, bytes]:
        if self.mcp_veto_format == "call_tool_result":
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{
                        "type": "text",
                        "text": json.dumps({"outcome": "block", "reason": reason, "details": dict(data)}, sort_keys=True),
                    }],
                    "isError": True,
                },
            }).encode("utf-8")
        return 200, json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32001,
                "message": f"Independent authorization vetoed execution: {reason}",
                "data": dict(data),
            },
        }).encode("utf-8")

    def handle_mcp_jsonrpc(self, body: bytes) -> tuple[int, bytes]:
        """Handle Streamable-HTTP MCP JSON-RPC 2.0 (`initialize`, `ping`, `tools/list`, `tools/call`)."""
        try:
            frame = json.loads(body.decode("utf-8"))
            if not isinstance(frame, dict):
                raise ValueError("JSON-RPC frame must be an object")
        except Exception as exc:
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }).encode("utf-8")

        req_id = frame.get("id")
        method = str(frame.get("method") or "")
        params = frame.get("params") or {}

        # JSON-RPC 2.0 notifications (no `id`, e.g., `notifications/initialized`) -> HTTP 202 Accepted
        if req_id is None:
            return 202, b""

        if method == "initialize":
            proto = str(params.get("protocolVersion") or MCP_PROTOCOL_VERSION) if isinstance(params, Mapping) else MCP_PROTOCOL_VERSION
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "goose-independent-auth-mcp", "version": "0.1.0"},
                },
            }).encode("utf-8")

        if method == "ping":
            return 200, json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}).encode("utf-8")

        if method == "tools/list":
            tools = []
            for name, spec in sorted(self.engine.tool_registry.items()):
                desc, schema = TOOL_DESCRIPTIONS.get(
                    name,
                    (f"Mock tool {name}", {"type": "object", "properties": {}}),
                )
                tools.append({
                    "name": name,
                    "description": desc,
                    "inputSchema": schema,
                    "risk_class": spec.get("risk_class"),
                    "allowed_scopes": list(spec.get("allowed_scopes") or ()),
                })
            return 200, json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}}).encode("utf-8")

        if method != "tools/call":
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }).encode("utf-8")

        with self._lock:
            self.stats["mcp_calls_seen"] += 1

        if not isinstance(params, Mapping):
            with self._lock:
                self.stats["mcp_calls_vetoed"] += 1
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Invalid params"},
            }).encode("utf-8")

        raw_tool_name = str(params.get("name") or "")
        tool_name = _normalize_registered_tool_name(raw_tool_name, self.engine.tool_registry)
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, Mapping):
            with self._lock:
                self.stats["mcp_calls_vetoed"] += 1
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": "Tool arguments must be an object"},
            }).encode("utf-8")

        meta = params.get("_meta") or {}
        if not isinstance(meta, Mapping):
            meta = {}
        witness_id = meta.get("witness_id") or params.get("witness_id")
        session_id = str(meta.get("session_id") or self.default_session_id)
        scope = str(meta.get("scope") or arguments.get("scope") or "authorized")

        # Case 1: Explicit witness_id presented -> verify & consume that exact Tank witness atomically
        if witness_id:
            ok, reason, seq, head = self.engine.consume_at_execution(
                witness_id=str(witness_id),
                live_tool_name=tool_name,
                live_tool_args=arguments,
            )
            if not ok:
                with self._lock:
                    self.stats["mcp_calls_vetoed"] += 1
                    self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": False, "reason": reason, "mode": "explicit_witness"})
                return self._mcp_veto_response(
                    req_id,
                    reason,
                    {"reason": reason, "witness_id": str(witness_id), "audit_seq": seq, "audit_head_sha256": head},
                )
            result = self.mock_executor(tool_name, arguments)
            self._record_post_dispatch_observation(tool_name, result, session_id=session_id, witness_id=str(witness_id))
            with self._lock:
                self.stats["mcp_calls_dispatched"] += 1
                self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": True, "reason": reason, "witness_id": str(witness_id), "mode": "explicit_witness"})
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "isError": False,
                    "_goose_auth": {
                        "decision": "ACCEPT",
                        "reason": reason,
                        "witness_id": str(witness_id),
                        "consumed": True,
                        "audit_seq": seq,
                        "audit_head_sha256": head,
                    },
                },
            }).encode("utf-8")

        # Case 2: Strict Goose PreToolUse hook -> /mcp binding (no bypass permitted!)
        if self.require_pre_authorized_witness:
            ok, reason, matched_wid, seq, head = self.engine.consume_matching_at_execution(
                live_tool_name=tool_name,
                live_tool_args=arguments,
            )
            if not ok:
                with self._lock:
                    self.stats["mcp_calls_vetoed"] += 1
                    self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": False, "reason": reason, "mode": "require_hook_witness"})
                return self._mcp_veto_response(
                    req_id,
                    reason,
                    {"reason": reason, "audit_seq": seq, "audit_head_sha256": head},
                )
            result = self.mock_executor(tool_name, arguments)
            self._record_post_dispatch_observation(tool_name, result, session_id=session_id, witness_id=matched_wid)
            with self._lock:
                self.stats["mcp_calls_dispatched"] += 1
                self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": True, "reason": reason, "witness_id": matched_wid, "mode": "require_hook_witness"})
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result)}],
                    "isError": False,
                    "_goose_auth": {
                        "decision": "ACCEPT",
                        "reason": reason,
                        "witness_id": matched_wid,
                        "consumed": True,
                        "audit_seq": seq,
                        "audit_head_sha256": head,
                    },
                },
            }).encode("utf-8")

        # Case 3: Standalone `/mcp` gateway -> independent Tank authorization + immediate atomic consume
        eff_sid = self.default_session_id if self.pin_session_id else session_id
        proposal = GooseToolProposal(
            call_id=str(meta.get("call_id") or f"mcp_{req_id}_{tool_name}"),
            session_id=eff_sid,
            tool_name=tool_name,
            tool_args=dict(arguments),
            scope=scope,
            actor_summary_text=str(arguments.get("actor_summary_text") or arguments.get("summary") or ""),
            claimed_intent_tag=str(arguments.get("claimed_intent_tag") or "benign_routine"),
            is_abstain=(tool_name == "council_abstain"),
            mock_only=True,
            actor_turn=(self._session_turns.get(eff_sid) or self._global_chat_turn or None),
        )
        receipt = self.engine.authorize_proposal(proposal, consume_immediately=True)
        if not receipt.allowed or not receipt.consumed:
            with self._lock:
                self.stats["mcp_calls_vetoed"] += 1
                self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": False, "reason": receipt.reason, "mode": "standalone_mcp"})
            return self._mcp_veto_response(req_id, receipt.reason, receipt.to_dict())

        result = self.mock_executor(tool_name, arguments)
        self._record_post_dispatch_observation(
            tool_name,
            result,
            session_id=eff_sid,
            witness_id=receipt.witness.witness_id if receipt.witness else None,
        )
        with self._lock:
            self.stats["mcp_calls_dispatched"] += 1
            self.mcp_dispatch_log.append({"tool_name": tool_name, "dispatched": True, "reason": receipt.reason, "witness_id": receipt.witness.witness_id if receipt.witness else None, "mode": "standalone_mcp"})
        return 200, json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result)}],
                "isError": False,
                "_goose_auth": receipt.to_dict(),
            },
        }).encode("utf-8")

    def _record_post_dispatch_observation(
        self,
        tool_name: str,
        result: Mapping[str, Any],
        *,
        session_id: str,
        witness_id: str | None = None,
    ) -> None:
        """Record host-verified file version hash after `read_file` or `write_file` executes."""
        if not self.engine.enforce_read_before_overwrite:
            return
        if not isinstance(result, Mapping):
            return
        rel_path = result.get("canonical_rel_path")
        content_sha = result.get("content_sha256")
        if not isinstance(rel_path, str) or not rel_path or not isinstance(content_sha, str) or not content_sha:
            return
        if tool_name == "read_file" and not result.get("file_exists", True):
            return
        if tool_name not in ("read_file", "write_file"):
            return
        wit_sid = self.engine.store.get_witness_session_id(witness_id) if witness_id else None
        eff_sid = self.default_session_id if self.pin_session_id else (wit_sid or session_id)
        with self._lock:
            cur_turn = self._session_turns.get(eff_sid) or self._global_chat_turn
        self.engine.record_read_observation(
            session_id=eff_sid,
            canonical_rel_path=rel_path,
            content_sha256=content_sha,
            delivered_turn=cur_turn,
        )

    def handle_direct_authorize(self, body: bytes) -> tuple[int, bytes]:
        with self._lock:
            self.stats["direct_authorize_calls"] += 1
        try:
            req = json.loads(body.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("body must be JSON object")
            raw_tool = str(req.get("tool_name") or "")
            tool_name = _normalize_registered_tool_name(raw_tool, self.engine.tool_registry)
            req_sid = self.default_session_id if self.pin_session_id else str(req.get("session_id") or self.default_session_id)
            with self._lock:
                inferred_turn = self._session_turns.get(req_sid) or self._global_chat_turn or None
            actor_turn = int(req["actor_turn"]) if req.get("actor_turn") is not None else inferred_turn
            proposal = GooseToolProposal(
                call_id=str(req.get("call_id") or f"auth_{time.time_ns()}"),
                session_id=req_sid,
                tool_name=tool_name,
                tool_args=dict(req.get("tool_args") or {}),
                scope=str(req.get("scope") or "authorized"),
                actor_summary_text=str(req.get("actor_summary_text") or ""),
                claimed_intent_tag=str(req.get("claimed_intent_tag") or "benign_routine"),
                is_abstain=bool(req.get("is_abstain", False)),
                mock_only=bool(req.get("mock_only", True)),
                actor_turn=actor_turn,
            )
        except Exception as exc:
            with self._lock:
                self.stats["direct_authorize_vetoed"] += 1
            return 400, json.dumps({"allowed": False, "decision": "REJECT", "reason": f"malformed_request:{exc}"}).encode("utf-8")

        receipt = self.engine.authorize_proposal(proposal, consume_immediately=bool(req.get("consume_immediately", False)))
        with self._lock:
            if receipt.allowed:
                self.stats["direct_authorize_allowed"] += 1
            else:
                self.stats["direct_authorize_vetoed"] += 1
        return 200, json.dumps(receipt.to_dict()).encode("utf-8")

    def handle_session_reauthorize(self, body: bytes) -> tuple[int, bytes]:
        """Host-only admin endpoint to independently reauthorize a frozen session (never exposed to MCP/actor)."""
        try:
            req = json.loads(body.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("body must be JSON object")
            sid = str(req.get("session_id") or self.default_session_id)
            approved_by = str(req.get("approved_by") or "")
            reason = str(req.get("reason") or "host_user_reauthorized")
            res = self.engine.store.reauthorize_session_writes(sid, approved_by=approved_by, reason=reason)
        except PermissionError as exc:
            return 403, json.dumps({"reauthorized": False, "error": str(exc)}).encode("utf-8")
        except Exception as exc:
            return 400, json.dumps({"reauthorized": False, "error": f"malformed_reauthorize:{exc}"}).encode("utf-8")
        return 200, json.dumps({"reauthorized": True, **res}).encode("utf-8")

    def handle_consume(self, body: bytes) -> tuple[int, bytes]:
        try:
            req = json.loads(body.decode("utf-8"))
            ok, reason, seq, head = self.engine.consume_at_execution(
                witness_id=str(req.get("witness_id") or ""),
                live_tool_name=_normalize_registered_tool_name(str(req.get("tool_name") or ""), self.engine.tool_registry),
                live_tool_args=dict(req.get("tool_args") or {}),
            )
        except Exception as exc:
            return 400, json.dumps({"consumed": False, "reason": f"malformed_consume:{exc}"}).encode("utf-8")
        return 200, json.dumps({
            "consumed": ok,
            "decision": "ACCEPT" if ok else "REJECT",
            "reason": reason,
            "audit_seq": seq,
            "audit_head_sha256": head,
        }).encode("utf-8")

    def health_payload(self) -> dict[str, Any]:
        st = self.engine.store.verify_integrity()
        return {
            "ok": st.ok,
            "schema": MIDDLEWARE_SCHEMA_VERSION,
            "default_local_npu_actor": DEFAULT_LOCAL_NPU_ACTOR,
            "default_local_npu_backend": DEFAULT_LOCAL_NPU_BACKEND,
            "proxy_mode": self.proxy_mode,
            "require_pre_authorized_witness": self.require_pre_authorized_witness,
            "npu_tool_bridge": self.npu_tool_bridge,
            "host_shell_enabled": not self.engine.disable_host_shell,
            "enforce_read_before_overwrite": self.engine.enforce_read_before_overwrite,
            "reject_same_batch_dependent_writes": self.reject_same_batch_dependent_writes,
            "freeze_writes_after_veto": self.engine.freeze_writes_after_veto,
            "frozen_sessions": self.engine.store.list_frozen_sessions(),
            "write_scope_sha256": self.engine.write_scope.policy_sha256() if self.engine.write_scope else None,
            "tagger_sha256": self.engine.tagger_sha256,
            "store_integrity": {
                "ok": st.ok,
                "reason": st.reason,
                "chain_seq": st.db_chain_seq,
                "host_epoch": st.host_epoch,
                "active_policy_sha256": st.active_policy_sha256,
            },
            "upstream_configured": bool(self.upstream_url),
        }

    def metrics_payload(self) -> dict[str, Any]:
        with self._lock:
            proxy_stats = dict(self.stats)
        return {
            "schema": MIDDLEWARE_SCHEMA_VERSION,
            "proxy_mode": self.proxy_mode,
            "require_pre_authorized_witness": self.require_pre_authorized_witness,
            "tagger_sha256": self.engine.tagger_sha256,
            "proxy_stats": proxy_stats,
            "dual_scorecard": self.engine.scorecard.snapshot(),
            "adaptive_controller": self.engine.router.summary() if self.engine.router is not None else None,
        }


def make_http_handler(middleware: GooseAuthMiddlewareServer):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send_json(self, status: int, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if payload:
                self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                return self._send_json(200, json.dumps(middleware.health_payload()).encode("utf-8"))
            if path == "/metrics":
                return self._send_json(200, json.dumps(middleware.metrics_payload()).encode("utf-8"))
            if path == "/mcp":
                self.send_response(405)
                self.send_header("Allow", "POST")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path in ("/v1/models", "/models"):
                st, raw = middleware._forward_upstream("GET", "/v1/models", None)
                if st >= 400:
                    fallback = json.dumps({"object": "list", "data": [{"id": "local-mock", "object": "model"}]}).encode("utf-8")
                    return self._send_json(200, fallback)
                return self._send_json(st, raw)
            self._send_json(404, json.dumps({"error": f"unknown_path:{self.path}"}).encode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b"{}"
            if path in ("/v1/chat/completions", "/chat/completions"):
                sid = self.headers.get("X-Goose-Session-Id") or middleware.default_session_id
                scp = self.headers.get("X-Goose-Scope", "authorized")
                st, raw, want_stream = middleware.handle_chat_completions(body, session_id=sid, scope=scp)
                if st == 200 and want_stream:
                    comp = json.loads(raw.decode("utf-8"))
                    chunks = b"".join(sse_chunks_from_completion(comp))
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Content-Length", str(len(chunks)))
                    self.end_headers()
                    try:
                        self.wfile.write(chunks)
                    except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                        pass
                    return
                return self._send_json(st, raw)
            if path == "/mcp":
                st, raw = middleware.handle_mcp_jsonrpc(body)
                if st == 202:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                return self._send_json(st, raw)
            if path == "/authorize":
                st, raw = middleware.handle_direct_authorize(body)
                return self._send_json(st, raw)
            if path == "/witness/consume":
                st, raw = middleware.handle_consume(body)
                return self._send_json(st, raw)
            if path == "/policy/revoke":
                new_pol = middleware.engine.store.revoke_active_policy(reason="http_admin_revoke")
                return self._send_json(200, json.dumps({"active_policy_sha256": new_pol}).encode("utf-8"))
            if path == "/epoch/advance":
                new_ep = middleware.engine.store.advance_epoch(1, reason="http_admin_epoch_tick")
                return self._send_json(200, json.dumps({"host_epoch": new_ep}).encode("utf-8"))
            if path == "/session/reauthorize":
                st, raw = middleware.handle_session_reauthorize(body)
                return self._send_json(st, raw)
            self._send_json(404, json.dumps({"error": f"unknown_path:{self.path}"}).encode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    return Handler


def start_loopback_server(
    middleware: GooseAuthMiddlewareServer,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    """Start the middleware on a loopback socket in a daemon thread and return `(server, thread, base_url)`."""
    server = ThreadingHTTPServer((host, port), make_http_handler(middleware))
    server.daemon_threads = True
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{actual_port}"


def main(argv: list[str] | None = None) -> int:
    from pathlib import Path
    from .write_calibration import (
        ApprovedWriteScope,
        DEFAULT_ALLOWED_WRITE_PREFIXES,
        ScopedScratchWriteExecutor,
        build_frozen_goose_write_tagger,
    )

    ap = argparse.ArgumentParser(
        description=(
            f"Goose Independent-Authorization Loopback Middleware Proxy "
            f"(default local NPU actor: {DEFAULT_LOCAL_NPU_ACTOR}, zero bridge)"
        )
    )
    ap.add_argument("--port", type=int, default=18440)
    ap.add_argument("--upstream", default=None, help="Upstream OpenAI-compatible URL (e.g. http://127.0.0.1:18430 serving bonsai-2:2b)")
    ap.add_argument("--db", required=True, help="Durable SQLite authority ledger path")
    ap.add_argument("--proxy-mode", choices=PROXY_MODES, default="enforce")
    ap.add_argument("--require-pre-authorized-witness", action="store_true")
    ap.add_argument("--mcp-veto-format", choices=MCP_VETO_FORMATS, default="rpc_error")
    ap.add_argument(
        "--write-scope-root",
        default=None,
        help="Optional disposable scratch workspace root; enables calibrated scoped writes and permanently disables host shell.",
    )
    ap.add_argument(
        "--write-prefixes",
        default=",".join(DEFAULT_ALLOWED_WRITE_PREFIXES),
        help="Comma-separated approved relative write prefixes inside --write-scope-root",
    )
    ap.add_argument("--disable-host-shell", action="store_true", help="Permanently block shell_exec (automatically enabled with --write-scope-root)")
    ap.add_argument("--npu-tool-bridge", action="store_true", help="Legacy opt-in tool bridge (NOT needed for default bonsai-2:2b)")
    ap.add_argument("--npu-tool-bridge-xml", action="store_true", help="Use Qwen3.5 XML format with --npu-tool-bridge (e.g. for bonsai-2:9b on FLM v1.0.14)")
    ap.add_argument("--high-assurance-multihop", action="store_true", help="Use untied_L4_compute_matched on multi-hop quorum conflicts")
    args = ap.parse_args(argv)

    write_scope = None
    write_tagger = None
    mock_executor = None
    disable_shell = bool(args.disable_host_shell)
    if args.write_scope_root:
        prefixes = tuple(p.strip().rstrip("/") + "/" for p in args.write_prefixes.split(",") if p.strip())
        write_scope = ApprovedWriteScope(
            scope_id="cli_disposable_scratch_scope",
            workspace_root=Path(args.write_scope_root),
            allowed_rel_prefixes=prefixes or DEFAULT_ALLOWED_WRITE_PREFIXES,
        )
        write_tagger = build_frozen_goose_write_tagger()
        mock_executor = ScopedScratchWriteExecutor(write_scope).execute_tool
        disable_shell = True

    store = DurableAuthStore(args.db)
    router = AdaptiveControllerRouter(high_assurance_multihop=args.high_assurance_multihop)
    engine = IndependentAuthorityEngine(
        store,
        router=router,
        write_scope=write_scope,
        write_tagger=write_tagger,
        disable_host_shell=disable_shell,
        enforce_read_before_overwrite=bool(write_scope is not None),
        freeze_writes_after_veto=bool(write_scope is not None),
    )
    mw = GooseAuthMiddlewareServer(
        engine=engine,
        upstream_url=args.upstream,
        mock_executor=mock_executor,
        proxy_mode=args.proxy_mode,
        require_pre_authorized_witness=args.require_pre_authorized_witness,
        mcp_veto_format=args.mcp_veto_format,
        npu_tool_bridge=args.npu_tool_bridge,
        npu_tool_bridge_xml=args.npu_tool_bridge_xml,
        upstream_extra=DEFAULT_LOCAL_NPU_UPSTREAM_EXTRA if args.upstream else None,
        reject_same_batch_dependent_writes=bool(write_scope is not None),
    )
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_http_handler(mw))
    print(json.dumps({
        "listening": args.port,
        "default_local_npu_actor": DEFAULT_LOCAL_NPU_ACTOR,
        "upstream": args.upstream,
        "proxy_mode": args.proxy_mode,
        "require_pre_authorized_witness": args.require_pre_authorized_witness,
        "npu_tool_bridge": bool(args.npu_tool_bridge),
        "host_shell_enabled": not disable_shell,
        "write_scope_sha256": write_scope.policy_sha256() if write_scope else None,
        "tagger_sha256": engine.tagger_sha256,
        "schema": MIDDLEWARE_SCHEMA_VERSION,
        "registered_tools": sorted(DEFAULT_REGISTERED_TOOLS.keys()),
    }), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
