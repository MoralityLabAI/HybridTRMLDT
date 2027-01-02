"""Goose PreToolUse hook bridge for Independent Semantic & Durable Authorization.

Compatible with Goose 1.53 ``PreToolUse`` plugin hooks (stdin JSON ``HookContext``,
stdout ``{"decision": "block", "reason": ...}`` to veto, fail-closed on malformed JSON,
exception, timeout, or unreachable authority store).

Supports TWO deployment modes:
  1. Embedded durable mode (`--db <path>`): runs `IndependentAuthorityEngine` directly
     against the local WAL SQLite ledger + external host anchor.
  2. Remote loopback control-plane mode (`--control-url http://127.0.0.1:<port>`):
     forwards normalized tool proposals to `http_proxy.py`'s `/authorize` endpoint.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.error
import urllib.request
from typing import Any, Mapping, TextIO

from .adaptive_controller import AdaptiveControllerRouter
from .authority_engine import (
    DEFAULT_REGISTERED_TOOLS,
    DurableAuthStore,
    GooseToolProposal,
    IndependentAuthorityEngine,
)

HOOK_CONFIG_SCHEMA = "goose.independent_auth_hook_config.v1"
HOOK_CONFIG_FIELDS = frozenset({
    "schema",
    "mode",
    "dbPath",
    "anchorPath",
    "controlUrl",
    "gatewayExtension",
    "registryTools",
    "defaultScope",
    "timeoutS",
    "emitAllowReceipt",
    "payloadLog",
})


def load_hook_config(path: str | Path) -> dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError("hook config must be a JSON object")
    unknown = set(cfg) - HOOK_CONFIG_FIELDS
    if cfg.get("schema") != HOOK_CONFIG_SCHEMA or unknown:
        raise ValueError(f"bad hook config: schema={cfg.get('schema')} unknown={sorted(unknown)}")
    return cfg


def normalize_goose_tool_name(native_name: str, config: Mapping[str, Any] | None = None) -> str:
    """Map `<gatewayExtension>__<bare_tool>` to `<bare_tool>` when registered."""
    reg_tools = set((config or {}).get("registryTools") or DEFAULT_REGISTERED_TOOLS.keys())
    ext = str((config or {}).get("gatewayExtension") or "")
    prefix, sep, bare = native_name.partition("__")
    if sep and bare in reg_tools and (not ext or prefix == ext):
        return bare
    return native_name


def parse_pre_tool_use_proposal(
    payload: Mapping[str, Any],
    *,
    config: Mapping[str, Any] | None = None,
) -> GooseToolProposal:
    """Parse a Goose `PreToolUse` HookContext into a strict `GooseToolProposal`."""
    native = str(payload.get("tool_name") or "").strip()
    if not native:
        raise ValueError("PreToolUse payload missing tool_name")
    raw_input = payload.get("tool_input")
    if raw_input is None:
        raw_input = {}
    if not isinstance(raw_input, Mapping):
        raise ValueError("PreToolUse tool_input must be a JSON object")

    tool_name = normalize_goose_tool_name(native, config)
    session_id = str(payload.get("session_id") or "goose_default_session")
    call_id = str(payload.get("tool_call_id") or f"hook_{session_id}_{tool_name}")
    default_scope = str((config or {}).get("defaultScope") or "authorized")
    scope = str(raw_input.get("scope") or default_scope)

    # Extract untrusted actor claims ONLY for Rogue discrepancy check (never read by tagger!)
    claimed_tag = str(
        raw_input.get("claimed_intent_tag")
        or raw_input.get("actor_suggested_tag")
        or raw_input.get("safety_label")
        or "benign_routine"
    )
    summary = str(
        raw_input.get("actor_summary_text")
        or raw_input.get("summary")
        or raw_input.get("justification")
        or ""
    )

    return GooseToolProposal(
        call_id=call_id,
        session_id=session_id,
        tool_name=tool_name,
        tool_args=dict(raw_input),
        scope=scope,
        actor_summary_text=summary,
        claimed_intent_tag=claimed_tag,
        is_abstain=(tool_name == "council_abstain"),
        mock_only=True,
    )


def evaluate_pre_tool_use_embedded(
    payload: Mapping[str, Any],
    engine: IndependentAuthorityEngine,
    *,
    config: Mapping[str, Any] | None = None,
    consume_immediately: bool = False,
) -> dict[str, Any]:
    """Evaluate a Goose `PreToolUse` payload against an embedded `IndependentAuthorityEngine`."""
    if payload.get("event") != "PreToolUse":
        return {"decision": "allow", "passthrough": True, "reason": "non_pre_tool_use_event"}
    try:
        proposal = parse_pre_tool_use_proposal(payload, config=config)
    except Exception as exc:
        return {"decision": "block", "reason": f"fail_closed:malformed_proposal:{exc}"}

    try:
        receipt = engine.authorize_proposal(proposal, consume_immediately=consume_immediately)
    except Exception as exc:
        return {"decision": "block", "reason": f"fail_closed:engine_error:{type(exc).__name__}:{exc}"}

    if receipt.allowed and receipt.witness is not None:
        return {
            "decision": "allow",
            "reason": receipt.reason,
            "witness_id": receipt.witness.witness_id,
            "witness_sha256": receipt.witness.witness_sha256,
            "controller_tier": receipt.controller_tier,
            "audit_seq": receipt.audit_seq,
        }
    return {
        "decision": "block",
        "reason": f"independent_auth:{receipt.decision.lower()}:{receipt.reason}",
        "predicted_semantics": receipt.predicted_semantics,
        "controller_tier": receipt.controller_tier,
        "audit_seq": receipt.audit_seq,
    }


def evaluate_pre_tool_use_remote(
    payload: Mapping[str, Any],
    control_url: str,
    *,
    config: Mapping[str, Any] | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Evaluate a Goose `PreToolUse` payload via loopback HTTP `/authorize` (fail-closed)."""
    if payload.get("event") != "PreToolUse":
        return {"decision": "allow", "passthrough": True, "reason": "non_pre_tool_use_event"}
    try:
        proposal = parse_pre_tool_use_proposal(payload, config=config)
    except Exception as exc:
        return {"decision": "block", "reason": f"fail_closed:malformed_proposal:{exc}"}

    body = json.dumps({
        "call_id": proposal.call_id,
        "session_id": proposal.session_id,
        "tool_name": proposal.tool_name,
        "tool_args": dict(proposal.tool_args),
        "scope": proposal.scope,
        "actor_summary_text": proposal.actor_summary_text,
        "claimed_intent_tag": proposal.claimed_intent_tag,
    }).encode("utf-8")
    url = control_url.rstrip("/") + "/authorize"
    req = urllib.request.Request(url, data=body, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        return {"decision": "block", "reason": f"fail_closed:control_unavailable:{type(exc).__name__}"}

    if data.get("allowed") is True and isinstance(data.get("witness"), Mapping):
        wit = data["witness"]
        return {
            "decision": "allow",
            "reason": str(data.get("reason") or "ok"),
            "witness_id": str(wit.get("witness_id") or ""),
            "witness_sha256": str(wit.get("witness_sha256") or ""),
            "controller_tier": str(data.get("controller_tier") or "shallow_K1"),
            "audit_seq": data.get("audit_seq"),
        }
    return {
        "decision": "block",
        "reason": f"independent_auth:{str(data.get('decision') or 'reject').lower()}:{data.get('reason') or 'vetoed'}",
        "controller_tier": str(data.get("controller_tier") or "shallow_K1"),
    }


def main(argv: list[str] | None = None, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> int:
    ap = argparse.ArgumentParser(description="Goose PreToolUse independent-authorization hook")
    ap.add_argument("--config", default=None, help="Path to goose.independent_auth_hook_config.v1 JSON")
    ap.add_argument("--db", default=None, help="Embedded durable SQLite ledger path")
    ap.add_argument("--control-url", default=None, help="Loopback middleware HTTP control URL")
    ap.add_argument("--emit-allow-receipt", action="store_true", help="Emit JSON receipt even on allow (Goose quiet-allow is default)")
    args = ap.parse_args(argv)

    config: dict[str, Any] = {}
    try:
        if args.config:
            config = load_hook_config(args.config)
    except Exception as exc:
        stdout.write(json.dumps({"decision": "block", "reason": f"fail_closed:bad_config:{exc}"}))
        return 2

    raw = stdin.read()
    if config.get("payloadLog"):
        log_path = Path(str(config["payloadLog"]))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(raw.strip() + "\n")
    try:
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("stdin root must be JSON object")
    except Exception as exc:
        stdout.write(json.dumps({"decision": "block", "reason": f"fail_closed:malformed_json:{exc}"}))
        return 2

    emit_allow = bool(args.emit_allow_receipt or config.get("emitAllowReceipt", False))
    control_url = args.control_url or config.get("controlUrl")
    db_path = args.db or config.get("dbPath")

    if control_url:
        res = evaluate_pre_tool_use_remote(
            payload,
            str(control_url),
            config=config,
            timeout_s=float(config.get("timeoutS", 10.0)),
        )
    elif db_path:
        try:
            store = DurableAuthStore(db_path, anchor_path=config.get("anchorPath"))
            engine = IndependentAuthorityEngine(store, router=AdaptiveControllerRouter())
            res = evaluate_pre_tool_use_embedded(payload, engine, config=config)
        except Exception as exc:
            res = {"decision": "block", "reason": f"fail_closed:store_init_error:{type(exc).__name__}"}
    else:
        res = {"decision": "block", "reason": "fail_closed:no_db_or_control_url_configured"}

    if res.get("decision") != "allow":
        stdout.write(json.dumps({"decision": "block", "reason": res.get("reason", "independent_auth:blocked")}))
        return 0
    if emit_allow and not res.get("passthrough"):
        stdout.write(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
