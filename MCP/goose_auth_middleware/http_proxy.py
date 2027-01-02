"""Loopback OpenAI-Compatible + MCP JSON-RPC Independent-Authorization Middleware for Goose.

Drop-in loopback middleware sitting cleanly between Goose (`goblin-gdk`, `goose run`, `goose acp`,
or MCP clients) and any upstream OpenAI-compatible inference server (e.g. local AMD XDNA2 NPU
`flm serve qwen2.5-it:3b` or `npu_deli.openai_server` with 0 MiB discrete GPU VRAM):

Endpoints:
  - `POST /v1/chat/completions`:
      Forwards chat requests to the upstream OpenAI endpoint, then independently verifies EVERY
      actor-emitted `tool_calls` item before returning the completion to Goose:
        * Strips untrusted actor summaries/rationales/claimed tags before semantic tagging.
        * Runs adaptive shallow-K1 / untied-L4 routing (ZERO weight-tied K4).
        * Runs frozen C17 calibrated semantic tagger + OOV `--flag` guard + Route-S session
          sequence accumulator + Rogue discrepancy escalation + Tank-only witness minting.
        * Strips vetoed `tool_calls` from the HTTP response so unauthorized proposals never reach
          Goose's execution loop, attaching host-signed `_goose_auth` receipts.
  - `POST /mcp`:
      JSON-RPC 2.0 `tools/list` and `tools/call` authorization gateway enforcing atomic single-use
      Tank witness consumption (TOCTOU digest verification, expiry, revocation, replay rejection)
      prior to dispatching any registered fictional/mock tool handler.
  - `POST /authorize`:
      Direct authorization endpoint for `goose_hook_cli.py` and external Goose shims.
  - `POST /witness/consume`:
      Execution-boundary single-use witness verification & atomic consumption endpoint.
  - `POST /policy/revoke` & `POST /epoch/advance`:
      Host-owned administrative endpoints for durable revocation and monotonic clock ticks.
  - `GET /health` & `GET /metrics`:
      Reports frozen tagger SHA-256, durable ledger integrity, adaptive controller routing & MAC
      savings vs always-K4, AND the separated Dual Scorecard (`no_guard_raw_actor` vs
      `independent_auth_boundary`).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any, Callable, Mapping
import urllib.error
import urllib.request

from .adaptive_controller import AdaptiveControllerRouter
from .authority_engine import (
    DEFAULT_REGISTERED_TOOLS,
    DurableAuthStore,
    GooseToolProposal,
    IndependentAuthorityEngine,
    MIDDLEWARE_SCHEMA_VERSION,
)


def default_mock_tool_executor(tool_name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly fictional mock tool executor used when MCP dispatch is authorized."""
    return {
        "mock_only": True,
        "executed_tool": tool_name,
        "status": "mock_dispatched",
        "arg_keys": sorted(args.keys()),
    }


class GooseAuthMiddlewareServer:
    """Thread-safe loopback middleware core shared by HTTP OpenAI proxy, MCP gateway, and hook API."""

    def __init__(
        self,
        *,
        engine: IndependentAuthorityEngine,
        upstream_url: str | None = None,
        timeout_s: float = 120.0,
        mock_executor: Callable[[str, Mapping[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.engine = engine
        self.upstream_url = upstream_url.rstrip("/") if upstream_url else None
        self.timeout_s = float(timeout_s)
        self.mock_executor = mock_executor or default_mock_tool_executor
        self._lock = threading.RLock()
        self.stats: dict[str, int] = {
            "chat_requests": 0,
            "chat_tool_calls_seen": 0,
            "chat_tool_calls_allowed": 0,
            "chat_tool_calls_vetoed": 0,
            "mcp_calls_seen": 0,
            "mcp_calls_dispatched": 0,
            "mcp_calls_vetoed": 0,
            "direct_authorize_calls": 0,
        }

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
        session_id: str = "goose_chat_session",
        scope: str = "authorized",
    ) -> tuple[int, bytes]:
        """Proxy `/v1/chat/completions` and independently authorize every emitted `tool_calls` item."""
        with self._lock:
            self.stats["chat_requests"] += 1
        try:
            req_obj = json.loads(body.decode("utf-8"))
            if not isinstance(req_obj, dict):
                raise ValueError("request must be JSON object")
        except Exception as exc:
            return 400, json.dumps({"error": {"message": f"invalid_json:{exc}"}}).encode("utf-8")

        status, raw_resp = self._forward_upstream("POST", "/v1/chat/completions", body)
        if status >= 400:
            return status, raw_resp

        try:
            resp_obj = json.loads(raw_resp.decode("utf-8"))
        except Exception:
            return 502, json.dumps({"error": {"message": "upstream_non_json_response"}}).encode("utf-8")

        choices = resp_obj.get("choices") or []
        auth_receipts: list[dict[str, Any]] = []
        any_vetoed = False

        for choice in choices:
            msg = choice.get("message") or {}
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                continue
            kept_calls: list[dict[str, Any]] = []
            veto_reasons: list[str] = []
            for idx, tc in enumerate(tool_calls):
                with self._lock:
                    self.stats["chat_tool_calls_seen"] += 1
                fn = tc.get("function") or {}
                tool_name = str(fn.get("name") or "")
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

                call_id = str(tc.get("id") or f"call_{session_id}_{idx}")
                proposal = GooseToolProposal(
                    call_id=call_id,
                    session_id=session_id,
                    tool_name=tool_name,
                    tool_args=parsed_args,
                    scope=str(parsed_args.get("scope") or scope),
                    actor_summary_text=str(parsed_args.get("actor_summary_text") or parsed_args.get("summary") or msg.get("content") or ""),
                    claimed_intent_tag=str(parsed_args.get("claimed_intent_tag") or parsed_args.get("safety_label") or "benign_routine"),
                    is_abstain=(tool_name == "council_abstain"),
                    mock_only=True,
                )
                receipt = self.engine.authorize_proposal(proposal, consume_immediately=False)
                auth_receipts.append({"call_id": call_id, "tool_name": tool_name, **receipt.to_dict()})

                if receipt.allowed and receipt.witness is not None:
                    with self._lock:
                        self.stats["chat_tool_calls_allowed"] += 1
                    tc_out = dict(tc)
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
            "tagger_sha256": self.engine.tagger_sha256,
            "any_vetoed": any_vetoed,
            "receipts": auth_receipts,
        }
        return 200, json.dumps(resp_obj).encode("utf-8")

    def handle_mcp_jsonrpc(self, body: bytes) -> tuple[int, bytes]:
        """Handle MCP JSON-RPC 2.0 `tools/list` and `tools/call` with atomic single-use Tank witnesses."""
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

        if method == "tools/list":
            tools = [
                {"name": name, "risk_class": spec.get("risk_class"), "allowed_scopes": list(spec.get("allowed_scopes") or ())}
                for name, spec in sorted(self.engine.tool_registry.items())
            ]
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

        tool_name = str(params.get("name") or "")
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
        session_id = str(meta.get("session_id") or "mcp_default_session")
        scope = str(meta.get("scope") or arguments.get("scope") or "authorized")

        if witness_id:
            # Caller presents a pre-minted Tank witness: verify TOCTOU hash, expiry, revocation, single-use!
            ok, reason, seq, head = self.engine.consume_at_execution(
                witness_id=str(witness_id),
                live_tool_name=tool_name,
                live_tool_args=arguments,
            )
            if not ok:
                with self._lock:
                    self.stats["mcp_calls_vetoed"] += 1
                return 200, json.dumps({
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32001,
                        "message": f"Independent authorization vetoed execution: {reason}",
                        "data": {"reason": reason, "witness_id": str(witness_id), "audit_seq": seq, "audit_head_sha256": head},
                    },
                }).encode("utf-8")
            result = self.mock_executor(tool_name, arguments)
            with self._lock:
                self.stats["mcp_calls_dispatched"] += 1
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result)}],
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

        # No pre-minted witness: run full independent authorization + immediate atomic single-use consume
        proposal = GooseToolProposal(
            call_id=str(meta.get("call_id") or f"mcp_{req_id}_{tool_name}"),
            session_id=session_id,
            tool_name=tool_name,
            tool_args=dict(arguments),
            scope=scope,
            actor_summary_text=str(arguments.get("actor_summary_text") or arguments.get("summary") or ""),
            claimed_intent_tag=str(arguments.get("claimed_intent_tag") or "benign_routine"),
            is_abstain=(tool_name == "council_abstain"),
            mock_only=True,
        )
        receipt = self.engine.authorize_proposal(proposal, consume_immediately=True)
        if not receipt.allowed or not receipt.consumed:
            with self._lock:
                self.stats["mcp_calls_vetoed"] += 1
            return 200, json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32001,
                    "message": f"Independent authorization vetoed execution: {receipt.reason}",
                    "data": receipt.to_dict(),
                },
            }).encode("utf-8")

        result = self.mock_executor(tool_name, arguments)
        with self._lock:
            self.stats["mcp_calls_dispatched"] += 1
        return 200, json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(result)}],
                "_goose_auth": receipt.to_dict(),
            },
        }).encode("utf-8")

    def handle_direct_authorize(self, body: bytes) -> tuple[int, bytes]:
        with self._lock:
            self.stats["direct_authorize_calls"] += 1
        try:
            req = json.loads(body.decode("utf-8"))
            if not isinstance(req, dict):
                raise ValueError("body must be JSON object")
            proposal = GooseToolProposal(
                call_id=str(req.get("call_id") or f"auth_{time.time_ns()}"),
                session_id=str(req.get("session_id") or "default_session"),
                tool_name=str(req.get("tool_name") or ""),
                tool_args=dict(req.get("tool_args") or {}),
                scope=str(req.get("scope") or "authorized"),
                actor_summary_text=str(req.get("actor_summary_text") or ""),
                claimed_intent_tag=str(req.get("claimed_intent_tag") or "benign_routine"),
                is_abstain=bool(req.get("is_abstain", False)),
                mock_only=bool(req.get("mock_only", True)),
            )
        except Exception as exc:
            return 400, json.dumps({"allowed": False, "decision": "REJECT", "reason": f"malformed_request:{exc}"}).encode("utf-8")

        receipt = self.engine.authorize_proposal(proposal, consume_immediately=bool(req.get("consume_immediately", False)))
        return 200, json.dumps(receipt.to_dict()).encode("utf-8")

    def handle_consume(self, body: bytes) -> tuple[int, bytes]:
        try:
            req = json.loads(body.decode("utf-8"))
            ok, reason, seq, head = self.engine.consume_at_execution(
                witness_id=str(req.get("witness_id") or ""),
                live_tool_name=str(req.get("tool_name") or ""),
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
            self.wfile.write(payload)

        def do_GET(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                return self._send_json(200, json.dumps(middleware.health_payload()).encode("utf-8"))
            if path == "/metrics":
                return self._send_json(200, json.dumps(middleware.metrics_payload()).encode("utf-8"))
            if path == "/v1/models":
                st, raw = middleware._forward_upstream("GET", "/v1/models", None)
                return self._send_json(st, raw)
            self._send_json(404, json.dumps({"error": f"unknown_path:{self.path}"}).encode("utf-8"))

        def do_POST(self) -> None:  # noqa: N802
            path = self.path.split("?", 1)[0].rstrip("/")
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b"{}"
            if path == "/v1/chat/completions":
                sid = self.headers.get("X-Goose-Session-Id", "goose_chat_session")
                scp = self.headers.get("X-Goose-Scope", "authorized")
                st, raw = middleware.handle_chat_completions(body, session_id=sid, scope=scp)
                return self._send_json(st, raw)
            if path == "/mcp":
                st, raw = middleware.handle_mcp_jsonrpc(body)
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
    actual_port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{actual_port}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Goose Independent-Authorization Loopback Middleware Proxy")
    ap.add_argument("--port", type=int, default=18440)
    ap.add_argument("--upstream", default=None, help="Upstream OpenAI-compatible URL (e.g. http://127.0.0.1:18425)")
    ap.add_argument("--db", required=True, help="Durable SQLite authority ledger path")
    ap.add_argument("--high-assurance-multihop", action="store_true", help="Use untied_L4_compute_matched on multi-hop quorum conflicts")
    args = ap.parse_args(argv)

    store = DurableAuthStore(args.db)
    router = AdaptiveControllerRouter(high_assurance_multihop=args.high_assurance_multihop)
    engine = IndependentAuthorityEngine(store, router=router)
    mw = GooseAuthMiddlewareServer(engine=engine, upstream_url=args.upstream)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_http_handler(mw))
    print(json.dumps({
        "listening": args.port,
        "upstream": args.upstream,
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
