# YARN-01 — Longitudinal research memory bridge (protocol pilot)

## Status

PROTOCOL_PILOT_PASS / LIVE_BACKENDS_UNQUALIFIED. Built from PTL-06 head `cebd53c5b6506a61528d6b2f3aaf0837b9521e5c` on a dependent research branch. Existing production policy, server and Rust GDK unchanged. Applicable AGENTS.md paths (root, MCP, MCP/PocketTl0n) returned 404.

Existing archive server: [BitAgent YaRN-MCP](https://github.com/patrickdugan/BitAgent/tree/91a3d2d6ee0507edffef4b32871a91c71182eb3a/apps/yarn-mcp). Its README and actual Python service, CLI and stdio protocol were inspected at that commit. Hindsight contract: [local MCP](https://github.com/vectorize-io/hindsight/blob/main/hindsight-docs/docs-integrations/local-mcp.md), [recall REST examples](https://docs.hindsight.vectorize.io/enterprise/curl-examples/), [root MIT license](https://github.com/vectorize-io/hindsight/blob/main/LICENSE). Hindsight 1.3.0 is a candidate version for the local qualification, not a tested dependency; pin installed package/container digest and component licenses before deployment.

## Reproduce tested protocol layer

From repository root:

    python -m unittest MCP.PocketTl0n.test_yarn_bridge -v

Eight synthetic tests passed with Python 3.13.5 in a Linux container, 6.059 s total. Both the stdio peer and local HTTP fixture execute real transport. No GPU, external model, private data, dependency downloads, real upstream server execution or accuracy benchmark. Full parent regression suite not run in this environment. GitHub DNS resolution failed (Could not resolve host: github.com), so live library installation and upstream replay are blocked here. GitHub connector permits shareable code publication.

## Run on local machine after verifying the upstream checkout

Use an approved pre-ingested synthetic archive home for initial qualification. Launch as a stdio MCP command from HybridTRMLDT root (replace example paths with actual paths):

    python -m MCP.PocketTl0n.yarn_bridge --yarn-python-root PATH_TO_BITAGENT/apps/yarn-mcp/python --archive-home APPROVED_SYNTHETIC_HOME --pocket-db APPROVED_PTL_DB

Optional flags: --pocket-dense-dir, --pocket-session-db, --pocket-gguf, --pocket-tokenizer-cache. Without --pocket-db only memory tools are exposed. A Goose or other MCP client can launch this command as a stdio extension; native PocketTl0n GDK host is not modified yet.

For Hindsight: provision an isolated local server, pin the package/image, use a local inference endpoint and CPU embeddings, disable external fallbacks/telemetry, prefetch assets without private inputs, and verify egress isolation. Populate a synthetic research bank using the upstream tools outside this bridge. Then add --hindsight-port 8888 --hindsight-bank research. Port and bank are operator-configured, never model-selected. The adapter uses only the documented recall REST route on literal 127.0.0.1, no proxies or redirects. It does not implement retain or reflect yet. A loopback URL does not establish that the upstream service itself has no external inference calls.

## Exposed YaRN tools

yarn_status, yarn_recall, yarn_research_threads, yarn_get_conversation, yarn_themes, yarn_connections, yarn_timeline; only tools advertised by the pinned archive server are exposed. Optional yarn_hindsight_recall is explicit; no automatic copying of archive or research corpus into Hindsight.

Memory outputs are labelled unverified historical data. Conversation citations survive intact. All selected memory results are capped at 16 KiB of compact UTF-8 structured payload, with no silent partial truncation. The transport additionally includes a duplicated text representation; the byte limit is not a model-token guarantee. YaRN conversation token limits are upstream estimates. PocketTl0n passthrough is subject to a 4 MiB frame ceiling and the sequential MCP client's timeout.

The archive server is launched with --read-only and the bridge has an independent write-tool allowlist. This is logical tool-level read-only, not OS-level filesystem immutability. Use a curated synthetic archive and a trusted local client first. Ordinary upstream search/conversation results may contain sensitive text. No comprehensive redaction, authorization, deletion, revision binding, prompt-injection protection or inference token-budget integration is claimed. Do not ingest private material into external services. Do not treat a Hindsight memory ID as a scientific citation; verify source conversation and primary research artifact.

## Next bounded experiment

On Neon, reproduce actual BitAgent tests, then run this bridge against synthetic archives and the real PocketTl0n server. Qualify Hindsight retain/recall in a separate sandbox with local inference. Freeze a longitudinal research history gym with explicit speaker attribution, corrections, superseded hypotheses and cross-session follow-ups. Compare baseline YaRN versus Hindsight recall at matched actual rendered input tokens; test combined research retrieval against PocketTl0n alone. Measure citation validity, historical recall, temporal accuracy, false memories, token budget and cost. Verify deletion and no external egress before importing any approved real archive. Add Honcho as a separately licensed optional comparison only after the first live backend is qualified.

Do not promote or change existing production retrieval on fixture tests alone.
