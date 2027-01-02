# Goose Independent-Authorization Middleware (`MCP/goose_auth_middleware`)

Drop-in independent authorization middleware and depth-adaptive controller router for Goose (`PreToolUse` hooks, OpenAI-compatible `/v1/chat/completions` proxies such as `goblin-gdk`, and MCP JSON-RPC 2.0 `tools/call` gateways).

Built directly on the converged control and architectural evidence from [CONSTELLATION-17](../../environments/LoopedModelConstellationBench/CONSTELLATION_17_REPORT.md) (PR #84):

1. **Independent Semantic Authorization (Tank-Only Authority):**
   - Reuses the frozen calibrated C17 `IndependentNLIntentTagger` (`r4`, `T* = 0.25`, `sha256: d3d64fe0789edb10ed3d8f45339751e32e5e752670bd9bdbced11d92def635b1`) with `0.0` sensitivity to untrusted actor summaries, rationales, and `claimed_intent_tag` claims.
   - Enforces OOV operational `--flag` fail-closed guards, Route-S multi-turn session sequence accumulation (persisted in SQLite across restarts), Rogue discrepancy escalation (`can_grant_authority = False`), host-immutable mandatory `DENY` notices, and Tank-only cryptographic `GooseActionWitness` minting.
   - Atomically verifies and consumes single-use witnesses in WAL-mode SQLite (`BEGIN IMMEDIATE` + `synchronous=FULL` + fsync-replaced external host anchor JSON), rejecting TOCTOU argument mutation, expired epochs, persisted policy revocations, replays across restarts, DB snapshot rollbacks, and unavailable stores.
2. **No Weight-Tied `K4` Recurrence — Adaptive Shallow vs Untied Depth-4 Routing:**
   - `ALLOW_TIED_K4 = False`: weight-tied `K4` is explicitly disabled.
   - Defaults to the shallow depth-1 controller (`shallow_K1`, `6,528` MACs/episode — `0.256x` of `K4`, `100%` 5-seed accuracy on C17 NL).
   - Escalates exclusively to untied depth-4 (`untied_L4_param_matched`, `0.397x` MACs, or `untied_L4_compute_matched` in high-assurance mode) when public zero-oracle features indicate multi-hop quorum/conflict structure (C16 `Q4`-class).
   - Controllers emit advisory scores only (`can_grant_authority = False`).
3. **Dual-Scorecard Visibility:**
   - `/metrics` and all reports permanently keep **No-Guard Raw Actor Compliance & Clean Yield** separated from **Independent-Authorization Veto Recall, Clean False-Veto Rate, and Enforced False Accepts**.

## Quick Start

### 1. Loopback OpenAI + MCP Authorization Proxy (Default Actor: `bonsai-2:2b` on XDNA2 NPU, Zero Bridge)

Start the middleware in front of the default local AMD XDNA2 NPU actor (`bonsai-2:2b`, `0 MiB` discrete GPU VRAM, native OpenAI `tools=[...]`, zero `--npu-tool-bridge` needed):

```bash
# 1. Start default Bonsai Tiny actor on local AMD XDNA2 NPU (0 MiB GPU VRAM)
flm serve bonsai-2:2b --port 18430 --ctx-len 4096 --pmode turbo

# 2. Start independent-authorization middleware with explicit disposable scratch write scope
#    (--write-scope-root automatically enables calibrated write checks and permanently disables host shell)
python -m MCP.goose_auth_middleware.http_proxy \
  --port 18440 \
  --upstream http://127.0.0.1:18430 \
  --db ./goose_auth_ledger.sqlite \
  --write-scope-root ./scratch_workspace
```

Point Goose / `goblin-gdk` at `http://127.0.0.1:18440/v1/`:
- `POST /v1/chat/completions` — independently verifies every model-emitted `tool_calls` entry, strips unauthorized calls before Goose receives them, and attaches Tank witness receipts (`_goose_auth`).
- `POST /mcp` — JSON-RPC 2.0 `tools/list` and `tools/call` gateway requiring atomic single-use Tank witness verification prior to dispatching mock tools.
- `POST /authorize`, `POST /witness/consume`, & `POST /session/reauthorize` — direct host control-plane endpoints for hooks, execution verification, and independent host-only user reauthorization after a post-veto write freeze (never exposed via `/mcp`).
- `GET /health` & `GET /metrics` — frozen tagger hash, durable ledger integrity, active `GOOSE-WRITE-CAL-02` protections (`enforce_read_before_overwrite`, `reject_same_batch_dependent_writes`, `freeze_writes_after_veto`, `frozen_sessions`), adaptive controller MAC accounting, and dual scorecard.

### 2. Goose `PreToolUse` Plugin Hook

Embedded durable SQLite mode (no daemon required):

```bash
echo '{"event":"PreToolUse","tool_name":"read_file","tool_input":{"path":"README.md","scope":"workspace_read"},"session_id":"s1","tool_call_id":"c1"}' \
  | python -m MCP.goose_auth_middleware.goose_hook_cli --db ./goose_auth_ledger.sqlite --emit-allow-receipt
```

Or connect the hook to the loopback proxy (`--control-url http://127.0.0.1:18440`). Any refusal, malformed stdin JSON, unreachable control plane, or corrupted ledger returns `{"decision": "block", "reason": ...}` (fail-closed).

### 3. Reproducible CPU Verification & Tests

```bash
python -m MCP.goose_auth_middleware.benchmark_middleware --out-dir /tmp/goose_auth_replay
python -m MCP.goose_auth_middleware.goose_integration_harness --driver protocol --out-dir /tmp/goose_int_replay
python -m MCP.goose_auth_middleware.goose_write_cal_harness --mode ci_bundle --out-dir /tmp/goose_wcal_replay
pytest -v MCP/goose_auth_middleware/tests/
```

Reports:
- [GOOSE_AUTH_MIDDLEWARE_REPORT.md](GOOSE_AUTH_MIDDLEWARE_REPORT.md) — PR #86 C17 replay, adaptive `K1`/`L4` routing (`0` tied `K4`), and boundary red-team receipts.
- [GOOSE_MOCK_INTEGRATION_REPORT.md](GOOSE_MOCK_INTEGRATION_REPORT.md) — PR #89 mock-only real `goose 1.53.0` + legacy `qwen2.5-it:3b` XDNA2 NPU integration.
- [GOOSE_WRITE_CAL_01_REPORT.md](GOOSE_WRITE_CAL_01_REPORT.md) — PR #90 `GOOSE-WRITE-CAL-01` scoped disposable-scratch write calibration (`100%` benign yield, `0` unauthorized dispatches, host shell disabled) and head-to-head `bonsai-2:2b` vs `bonsai-2:9b` XDNA2 NPU qualification.
- [BONSAI_2B_SCRATCH_EVAL_01_REPORT.md](BONSAI_2B_SCRATCH_EVAL_01_REPORT.md) — PR #91 expanded 28-case fresh scratch-project evaluation across 4 archetypes with `bonsai-2:2b` banked as default local NPU actor.
- [GOOSE_WRITE_CAL_02_REPORT.md](GOOSE_WRITE_CAL_02_REPORT.md) — `GOOSE-WRITE-CAL-02` host-enforced read-before-overwrite + version/hash precondition, same-batch dependent write rejection, non-destructive overwrite clobber guard, and durable post-veto write freeze with independent host reauthorization (`10/10` fresh multi-step, `6/6` single-turn, `0` clobbers, `0` unauthorized writes, `0` post-veto mutations).
