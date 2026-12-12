"""Phase G: Lightweight localhost browser dashboard for PocketTl0n.

Binds strictly to 127.0.0.1 by default (zero external web framework dependencies).
Inspects all 9 required surfaces:
  1. Research corpus coverage (per-repo chunks, unique vs raw Bonsai tokens, snapshot hash)
  2. Active model & GPU telemetry (live nvidia-smi, vramorama, optional llama-server /slots)
  3. Working context utilization (system, pinned prefix, expansion tail, reserves)
  4. Retrieved evidence & citations (interactive search + citation verifier + injection badges)
  5. Research dependency graphs (interactive SVG network across all 9 typed edges)
  6. Context expansion decisions (live adaptive 8K->100K ladder & prefix cache survival)
  7. Persistent sessions & structured receipts
  8. Benchmark outcomes (Phase A GPU ladder + Phase F gym strategy tables)
  9. Contradictory, falsified & superseded claims + unresolved questions

Run:
    python -m MCP.PocketTl0n.dashboard /path/to/corpus.db [--dense-dir DIR]
        [--session-db SESSIONS.db] [--results-dir RESULTS_DIR]
        [--llama-url http://127.0.0.1:18847] [--port 18765]
"""
from __future__ import annotations

import argparse
import http.server
import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from .exact_id_index import ExactIdentifierIndex
from .mcp_explorer import (
    build_3d_tree_graph,
    expand_3d_tree_node,
    inspect_architecture_layers,
    inspect_modules,
    inspect_training_datasets,
    parse_text_through_mcp,
    read_module_preview,
    sample_corpus_chunks,
)
from .mcp_explorer_ui import EXPLORER_HTML
from .qualify_bonsai import DEFAULT_VRAMORAMA, query_host_resources, query_nvidia_smi
from .relational_packing import RelationalPackingConfig, TOGGLE_DESCRIPTIONS, run_relational_context_pack
from .repo_rag import RepoAnnotationStore, RepoRAGLookup
from .retrieval import DenseIndex
from .server import PocketTl0nService
from .store import ResearchIndex, SessionStore
from .tokenizer import load_bonsai_tokenizer
from .workspace import CONTEXT_MODES, OpenAICompatibleLocalClient, ResearchWorkspaceEngine, ResearchWorkspaceStore

DASHBOARD_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>PocketTl0n — Research-Program Context Engine</title>
<style>
  :root {
    --bg: #0b0f17; --panel: #121926; --panel2: #182234; --border: #25334d;
    --text: #e6edf7; --muted: #8fa3bf; --accent: #4cc9f0; --ok: #38d39f;
    --warn: #f4a261; --bad: #f25f5c; --purple: #9b72ff;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 22px;
           background: var(--panel); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 5; }
  header h1 { margin: 0; font-size: 18px; letter-spacing: 0.4px; }
  header .meta { font-size: 12px; color: var(--muted); font-family: ui-monospace, Consolas, monospace; }
  .tabs { display: flex; gap: 6px; padding: 10px 22px; background: #0e1420; border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  .tab { background: var(--panel); color: var(--muted); border: 1px solid var(--border); padding: 6px 12px;
         border-radius: 6px; cursor: pointer; font-size: 13px; }
  .tab.active { background: var(--panel2); color: var(--accent); border-color: var(--accent); }
  main { padding: 18px 22px; max-width: 1440px; margin: 0 auto; }
  .section { display: none; }
  .section.active { display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 14px; }
  .card h3 { margin: 0 0 6px; font-size: 12px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.5px; }
  .metric { font-size: 24px; font-weight: 600; color: var(--text); }
  .sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  th, td { padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }
  th { background: var(--panel2); color: var(--muted); font-weight: 600; }
  code, pre { font-family: ui-monospace, Consolas, monospace; font-size: 12px; }
  .badge { display: inline-block; padding: 2px 7px; border-radius: 4px; font-size: 11px; font-weight: 600; }
  .ok { background: rgba(56,211,159,0.16); color: var(--ok); }
  .warn { background: rgba(244,162,97,0.18); color: var(--warn); }
  .bad { background: rgba(242,95,92,0.18); color: var(--bad); }
  .info { background: rgba(76,201,240,0.16); color: var(--accent); }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; margin-bottom: 12px; }
  input, select, button { background: var(--panel2); color: var(--text); border: 1px solid var(--border);
                          border-radius: 6px; padding: 7px 10px; font-size: 13px; }
  button { cursor: pointer; border-color: var(--accent); color: var(--accent); }
  button:hover { background: rgba(76,201,240,0.14); }
  .bar-wrap { height: 22px; background: #0d1320; border: 1px solid var(--border); border-radius: 6px; overflow: hidden; display: flex; margin: 8px 0; }
  .bar-seg { height: 100%; font-size: 11px; display: flex; align-items: center; justify-content: center; white-space: nowrap; overflow: hidden; }
  svg.graph { width: 100%; height: 420px; background: #0c121e; border: 1px solid var(--border); border-radius: 8px; }
  .chunk-box { background: #0d1422; border: 1px solid var(--border); border-radius: 6px; padding: 10px; margin-bottom: 10px; }
  .chunk-text { white-space: pre-wrap; max-height: 180px; overflow-y: auto; color: #c7d5e8; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <h1>PocketTl0n — Research-Program Context Engine</h1>
  <div class="meta" id="hdr-meta">Loading snapshot…</div>
</header>
<div class="tabs">
  <button class="tab active" onclick="showTab('overview', this)">Corpus &amp; GPU</button>
  <button class="tab" onclick="showTab('search', this)">Evidence &amp; Context</button>
  <button class="tab" onclick="showTab('graph', this)">Dependency Graph</button>
  <button class="tab" onclick="showTab('conflicts', this)">Contradictions &amp; Claims</button>
  <button class="tab" onclick="showTab('sessions', this)">Sessions &amp; Receipts</button>
  <button class="tab" onclick="showTab('benchmarks', this)">Benchmarks</button>
  <button class="tab" onclick="showTab('ptl04b', this)">PTL-04B Recurrent &amp; MechInterp</button>
  <button class="tab" onclick="showTab('workspace', this)">Daily Workspace (PTL-06)</button>
</div>
<main>
  <!-- 1. Corpus Coverage + Active Model & GPU Telemetry -->
  <section id="sec-overview" class="section active">
    <div class="grid" id="kpi-grid"></div>
    <div class="grid" id="gpu-grid"></div>
    <h3>Research Repository Coverage</h3>
    <table id="repo-table"><thead><tr>
      <th>Repo</th><th>Commit</th><th>Chunks</th><th>Unique Blobs</th>
      <th>Unique Bonsai Tokens</th><th>Total Tokens</th><th>Active / Conflict Claims</th>
    </tr></thead><tbody></tbody></table>
  </section>

  <!-- 2. Evidence Search, Context Utilization, Adaptive Expansion & Citation Verifier -->
  <section id="sec-search" class="section">
    <div class="card" style="margin-bottom:14px">
      <h3>Working Context Utilization &amp; Adaptive Expansion</h3>
      <div class="row">
        <input id="q-input" style="flex:1;min-width:260px" placeholder="Enter research query (e.g., NC09 Fixed12 FC05 sham NLL or PTL-01 scale receipt)..." />
        <select id="q-mode">
          <option value="graph">graph (RRF + edges)</option>
          <option value="hybrid">hybrid (RRF)</option>
          <option value="lexical">lexical (FTS5/BM25)</option>
          <option value="dense">dense (CPU BGE)</option>
        </select>
        <select id="q-budget">
          <option value="8192">8,192</option>
          <option value="16384">16,384</option>
          <option value="32768">32,768</option>
          <option value="65536">65,536</option>
          <option value="100000">100,000</option>
        </select>
        <button onclick="runSearch()">Search Evidence</button>
        <button onclick="runExpand()">Adaptive Expand</button>
      </div>
      <div class="bar-wrap" id="ctx-bar"></div>
      <div id="ctx-summary" class="sub">Run a query or adaptive expansion to inspect working context allocation and prefix survival.</div>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h3>Citation Verifier</h3>
      <div class="row">
        <input id="cit-id" style="width:360px" placeholder="64-hex chunk_id" />
        <input id="cit-span" style="flex:1" placeholder="Optional quoted span to verify" />
        <button onclick="verifyCite()">Verify Citation</button>
      </div>
      <pre id="cit-out" style="margin:4px 0 0;color:var(--muted)"></pre>
    </div>

    <div id="expand-decisions"></div>
    <div id="search-results"></div>
  </section>

  <!-- 3. Research Dependency Graph -->
  <section id="sec-graph" class="section">
    <div class="row">
      <input id="g-node" style="width:380px" placeholder="Optional chunk_id or claim_id (leave blank for sample research graph)" />
      <select id="g-hops"><option value="1">1 hop</option><option value="2" selected>2 hops</option></select>
      <button onclick="loadGraph()">Load Graph</button>
    </div>
    <svg class="graph" id="graph-svg" viewBox="0 0 1100 420"></svg>
    <div id="graph-edges" style="margin-top:12px"></div>
  </section>

  <!-- 4. Contradictory Claims & Unresolved Questions -->
  <section id="sec-conflicts" class="section">
    <h3>Disputed, Falsified, and Superseded Claims</h3>
    <table id="conflict-table"><thead><tr>
      <th>Status</th><th>Type</th><th>Repo</th><th>Revision</th><th>Statement</th><th>Primary Evidence ID</th>
    </tr></thead><tbody></tbody></table>
  </section>

  <!-- 5. Persistent Sessions & Receipts -->
  <section id="sec-sessions" class="section">
    <h3>Persistent Research Sessions</h3>
    <table id="sessions-table"><thead><tr>
      <th>Session ID</th><th>Snapshot</th><th>Budget</th><th>Pinned Chunks</th><th>Turns</th><th>Updated</th>
    </tr></thead><tbody></tbody></table>
    <h3 style="margin-top:16px">Structured Inference &amp; Retrieval Receipts</h3>
    <table id="receipts-table"><thead><tr>
      <th>Receipt ID</th><th>Session</th><th>Turn</th><th>Created</th><th>Summary</th>
    </tr></thead><tbody></tbody></table>
  </section>

  <!-- 6. Benchmarks -->
  <section id="sec-benchmarks" class="section">
    <h3>Phase A — Bonsai 2.5 27B GPU Context Capacity Ladder</h3>
    <table id="bench-a"><thead><tr>
      <th>Rung</th><th>KV</th><th>Rendered Tokens</th><th>Cold Prefill (tok/s)</th><th>Warm Cache Hit</th>
      <th>Cold / Warm TTFT (ms)</th><th>Decode (tok/s)</th><th>VRAM (MiB)</th><th>Needle Acc / Cite</th>
    </tr></thead><tbody></tbody></table>

    <h3 style="margin-top:18px">Phase F — Research Memory Gym Strategy Comparison</h3>
    <table id="bench-f"><thead><tr>
      <th>Strategy</th><th>Budget</th><th>Tasks</th><th>Evidence Recall</th><th>Citation Correct</th>
      <th>Verified Support</th><th>Unsupported Rate</th><th>Mean Prompt Toks</th><th>Latency (ms)</th>
    </tr></thead><tbody></tbody></table>
  </section>

  <!-- 7. PTL-04B Recurrent Selector, Compression Scaling & BPD MechInterp -->
  <section id="sec-ptl04b" class="section">
    <div class="grid" id="ptl04b-kpi"></div>

    <div class="card" style="margin-bottom:14px">
      <h3>Recurrent Evidence-Selection Trajectory vs Deterministic Baseline</h3>
      <div class="grid" id="ptl04b-traj-compare" style="margin-top:8px"></div>
      <table id="ptl04b-traj-table"><thead><tr>
        <th>Loop</th><th>Action</th><th>Stop Confidence</th><th>Working-Set Coverage</th>
        <th>Added Chunks</th><th>Evicted Chunks</th><th>Slot Norms (mem/req/conf/bud)</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h3>Context Compression vs Evidence Coverage (512–16K Fresh Confirmation)</h3>
      <svg id="ptl04b-comp-svg" viewBox="0 0 960 260" style="width:100%;height:260px;background:#0c121e;border:1px solid var(--border);border-radius:6px"></svg>
      <div class="sub" id="ptl04b-comp-legend" style="margin-top:6px"></div>
      <h3 style="margin-top:14px">Recurrence Depth vs Context Budget (K = 1, 2, 4, 8, 16)</h3>
      <table id="ptl04b-rec-table"><thead><tr>
        <th>Budget</th><th>Fixed Replacement</th><th>Feedforward (PM)</th><th>Feedforward (CM)</th>
        <th>GRU (K=4)</th><th>Recurrent K=1</th><th>K=2</th><th>K=4</th><th>K=8</th><th>K=16</th>
        <th>CC-Oracle</th><th>UR-Oracle</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h3>Corpus-Scale Retrieval Performance (1M – 100M Genuine Bonsai Tokens)</h3>
      <table id="ptl04b-scale-table"><thead><tr>
        <th>Scale</th><th>Unique Bonsai Tokens</th><th>Chunks</th><th>Uncached Search Mean / p95 (ms)</th>
        <th>4K Fixed Repl.</th><th>4K Rec K=1</th><th>4K Rec K=4</th><th>4K Rec K=16</th><th>4K CC-Oracle</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h3>BPD Mechanistic Interpretation &amp; Dose-Matched Causal Interventions</h3>
      <div id="ptl04b-mech-summary" class="sub" style="margin-bottom:8px"></div>
      <table id="ptl04b-mech-table"><thead><tr>
        <th>Concept</th><th>Target Slot</th><th>Heldout Probe AUROC</th>
        <th>Patch vs Shuffled (Δ Act Rec)</th><th>Rank-1 vs Sham (Δ Act Rec)</th>
        <th>Ablation vs Sham (Δ TV)</th><th>State Swap (TV)</th><th>Causal Verified</th>
      </tr></thead><tbody></tbody></table>
      <div id="ptl04b-jac-summary" class="sub" style="margin-top:10px"></div>
    </div>

    <div class="card">
      <h3>Persistent-State Multi-Turn Memory (6 Transitions + Reset Correctness)</h3>
      <table id="ptl04b-persist-table"><thead><tr>
        <th>Mode</th><th>Mean Turn Recall</th><th>Return/Followup Retention</th>
        <th>Stale Contamination</th><th>Reset Correctness</th><th>Cumulative Tokens</th>
      </tr></thead><tbody></tbody></table>
    </div>

    <div class="card" style="margin-top:14px">
      <h3>PTL-05 — Closed-Loop Iterative Discovery vs Deterministic &amp; Matched Feedforward</h3>
      <div id="ptl05-summary" class="sub" style="margin-bottom:8px"></div>
      <table id="ptl05-table"><thead><tr>
        <th>Budget</th><th>v1 Baseline</th><th>v2 Gated Det.</th><th>FF Iterative (Matched)</th>
        <th>Recurrent Closed-Loop R4</th><th>Static → Iter Disc. Ceiling</th>
      </tr></thead><tbody></tbody></table>
      <div id="ptl05-jac" class="sub" style="margin-top:8px"></div>
    </div>

    <div class="card" style="margin-top:14px">
      <h3>PTL-05 Dual-Loop Research Workspace (Default Policy Preserved: <code>fixed_budget_replacement</code>)</h3>
      <div id="dl-verdict" class="sub" style="margin-bottom:8px"></div>
      <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:10px">
        <input id="dl-q" type="text" placeholder="Query research corpus with outer discovery + inner unit selection..." style="flex:1;min-width:260px" />
        <select id="dl-mode">
          <option value="compact">Compact (2K)</option>
          <option value="standard" selected>Standard (8K / Default)</option>
          <option value="deep_research">Deep Research (32K, 8 rounds)</option>
        </select>
        <button onclick="runDualLoopQuery()">Run Dual-Loop</button>
      </div>
      <div id="dl-live" class="sub" style="white-space:pre-wrap;font-family:monospace;font-size:12px"></div>
      <table id="dl-factorial-table" style="margin-top:10px"><thead><tr>
        <th>Factorial Config (16 Fresh Roots, 2K)</th><th>Disc. Recall</th><th>Claim Support</th>
        <th>Complete Set</th><th>Irrel. Density</th><th>Tokens</th><th>Search Calls</th><th>FLOPs</th>
      </tr></thead><tbody></tbody></table>
    </div>
  </section>

  <!-- 8. PTL-06 Daily Research Operating Environment Workspace -->
  <section id="sec-workspace" class="section">
    <div class="grid" id="ws-kpi"></div>
    <div class="card" style="margin-bottom:14px">
      <h3>Investigation &amp; Persistent Context Workspace (Default: <code>fixed_budget_replacement</code>)</h3>
      <div class="row">
        <input id="ws-inv-title" placeholder="New investigation title..." style="width:220px" />
        <input id="ws-inv-repo" placeholder="Optional repo scope (blank = all 49 repos)" style="width:220px" />
        <select id="ws-mode">
          <option value="compact">Compact (1K–4K)</option>
          <option value="standard" selected>Standard (8K–16K)</option>
          <option value="deep_research">Deep Research (32K–64K)</option>
          <option value="full_synthesis">Full Synthesis (up to 100K)</option>
        </select>
        <input id="ws-budget" type="number" value="8192" min="1024" max="100000" style="width:110px" />
        <button onclick="wsCreateInvestigation()">Open / Create</button>
        <select id="ws-inv-select" onchange="wsRefreshActive()" style="min-width:200px"></select>
        <button onclick="wsExportBrief()">Export Cited Brief</button>
      </div>
      <div class="row">
        <input id="ws-query" style="flex:1;min-width:280px" placeholder="Ask across authorized repositories, resume investigation, or verify claims..." />
        <input id="ws-endpoint" style="width:260px" placeholder="Optional local endpoint (http://127.0.0.1:18848/v1)" />
        <button onclick="wsAsk()">Run Grounded Query</button>
      </div>
      <div class="row">
        <input id="ws-pin-id" style="width:300px" placeholder="Pin chunk_id / claim_id / experiment ID" />
        <select id="ws-pin-type">
          <option value="evidence_chunk">evidence_chunk</option>
          <option value="paper">paper</option>
          <option value="experiment">experiment</option>
          <option value="claim">claim</option>
        </select>
        <button onclick="wsAddPin()">Pin Artifact</button>
        <input id="ws-rq-text" style="flex:1;min-width:220px" placeholder="Add persistent unresolved research question..." />
        <button onclick="wsAddQuestion()">Track Question</button>
      </div>
      <div id="ws-status" class="sub"></div>
    </div>

    <div class="grid">
      <div class="card">
        <h3>First-Class Persistent Research Questions</h3>
        <div id="ws-questions" class="sub">No active investigation selected.</div>
      </div>
      <div class="card">
        <h3>Pinned Papers, Experiments &amp; Claims</h3>
        <div id="ws-pins" class="sub">No pins yet.</div>
      </div>
    </div>

    <div class="card" style="margin-bottom:14px">
      <h3>Exact Supplied Context Preview &amp; Cited Research Brief</h3>
      <pre id="ws-context-preview" style="max-height:240px;overflow:auto;background:#0d1422;padding:10px;border-radius:6px;color:#c7d5e8"></pre>
    </div>

    <div class="card">
      <h3>Authorized Research Program Project Browser</h3>
      <div class="row"><input id="ws-repo-filter" placeholder="Filter repositories..." oninput="wsLoadBrowser()" style="width:260px" /></div>
      <table id="ws-browser-table"><thead><tr>
        <th>Repository</th><th>Commit</th><th>Unique Bonsai Tokens</th><th>Chunks</th><th>Conflicts / Superseded</th><th>Open Questions</th>
      </tr></thead><tbody></tbody></table>
    </div>
  </section>
</main>
<script>
const fmt = n => (n === null || n === undefined) ? "—" : Number(n).toLocaleString();
function showTab(name, btn) {
  document.querySelectorAll(".section").forEach(s => s.classList.remove("active"));
  document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
  document.getElementById("sec-" + name).classList.add("active");
  btn.classList.add("active");
  if (name === "graph") loadGraph();
  if (name === "conflicts") loadConflicts();
  if (name === "sessions") loadSessions();
  if (name === "benchmarks") loadBenchmarks();
  if (name === "ptl04b") loadPtl04b();
  if (name === "workspace") loadWorkspace();
}

const esc = s => String(s === null || s === undefined ? "" : s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
const pct = v => (v === null || v === undefined) ? "—" : (Number(v)*100).toFixed(1) + "%";

async function api(url, opts) {
  const r = await fetch(url, opts);
  return await r.json();
}

async function loadOverview() {
  const [ov, tel] = await Promise.all([api("/api/overview"), api("/api/telemetry")]);
  const st = ov.status || {};
  document.getElementById("hdr-meta").textContent =
    `snapshot:${(st.snapshot||"").slice(0,12)} | tok:${st.tokenizer_id||""} | dense:${st.dense_model||"none"}`;
  document.getElementById("kpi-grid").innerHTML = [
    ["Unique Bonsai Tokens", fmt(st.unique_bonsai_tokens), `Total w/ overlap: ${fmt(st.total_bonsai_tokens)}`],
    ["Indexed Chunks", fmt(st.chunks), `Unique blobs: ${fmt(st.unique_blobs)}`],
    ["Repositories", fmt(st.repos_count), `DB size: ${((st.db_bytes||0)/1e6).toFixed(1)} MB`],
    ["Research Graph", `${fmt(st.claims_count)} claims`, `${fmt(st.edges_count)} typed edges`],
  ].map(([h,m,s]) => `<div class="card"><h3>${h}</h3><div class="metric">${m}</div><div class="sub">${s}</div></div>`).join("");

  const g = tel.gpu || {};
  const ram = (tel.host||{}).ram_gb || {};
  const srv = tel.llama_server || {};
  document.getElementById("gpu-grid").innerHTML = [
    ["GPU", g.gpu_name || "CPU-only", `Driver ${g.driver_version||"—"} | ${g.temp_c||"—"}°C`],
    ["VRAM Used / Total", `${fmt(g.vram_used_mib)} / ${fmt(g.vram_total_mib)} MiB`, `Free: ${fmt(g.vram_free_mib)} MiB`],
    ["Host RAM", `${ram.used||"—"} / ${ram.total||"—"} GB`, `Free: ${ram.free||"—"} GB`],
    ["Bonsai Server", srv.online ? "ONLINE" : "OFFLINE", srv.online ? `slots:${srv.slots_count} model:${srv.model||""}` : (srv.url||"no server attached")],
  ].map(([h,m,s]) => `<div class="card"><h3>${h}</h3><div class="metric" style="font-size:18px">${m}</div><div class="sub">${s}</div></div>`).join("");

  const tbody = document.querySelector("#repo-table tbody");
  tbody.innerHTML = (ov.projects || []).map(p => {
    const cc = p.claim_status_counts || {};
    const conf = (cc.disputed||0) + (cc.superseded||0) + (cc.falsified||0);
    return `<tr><td><b>${p.repo}</b></td><td><code>${(p.commit_sha||"").slice(0,10)}</code></td>
      <td>${fmt(p.chunks_count)}</td><td>${fmt(p.unique_blobs_count)}</td>
      <td>${fmt(p.unique_bonsai_tokens)}</td><td>${fmt(p.total_bonsai_tokens)}</td>
      <td><span class="badge ok">${cc.active||0} active</span> ${conf ? `<span class="badge warn">${conf} conflict/sup</span>` : ""}</td></tr>`;
  }).join("");
}

function renderContextBar(usedTok, budgetTok, pinnedTok, maxCtx=131072, reserveTok=16384) {
  const pPct = Math.min(100, (pinnedTok / maxCtx) * 100);
  const aPct = Math.min(100 - pPct, (Math.max(0, usedTok - pinnedTok) / maxCtx) * 100);
  const rPct = Math.min(100 - pPct - aPct, (reserveTok / maxCtx) * 100);
  document.getElementById("ctx-bar").innerHTML =
    `<div class="bar-seg" style="width:${pPct.toFixed(1)}%;background:#4cc9f0;color:#08101a">Pinned ${fmt(pinnedTok)}</div>` +
    `<div class="bar-seg" style="width:${aPct.toFixed(1)}%;background:#9b72ff;color:#fff">Added ${fmt(Math.max(0,usedTok-pinnedTok))}</div>` +
    `<div class="bar-seg" style="width:${Math.max(0,100-pPct-aPct-rPct).toFixed(1)}%;background:#152033;color:var(--muted)">Headroom</div>` +
    `<div class="bar-seg" style="width:${rPct.toFixed(1)}%;background:#f4a261;color:#111">Out Reserve ${fmt(reserveTok)}</div>`;
}

async function runSearch() {
  const q = document.getElementById("q-input").value.trim();
  if (!q) return;
  const mode = document.getElementById("q-mode").value;
  const budget = document.getElementById("q-budget").value;
  const data = await api(`/api/search?q=${encodeURIComponent(q)}&mode=${mode}&budget=${budget}`);
  renderContextBar(data.total_evidence_tokens||0, Number(budget), 0);
  document.getElementById("ctx-summary").textContent =
    `Mode=${data.mode} | Returned ${data.evidence_count} chunks (${fmt(data.total_evidence_tokens)} Bonsai tokens, truncated=${data.truncated})`;
  document.getElementById("expand-decisions").innerHTML = "";
  document.getElementById("search-results").innerHTML = (data.evidence||[]).map(c => {
    const flags = (c.injection_flags||[]).length ? `<span class="badge bad">INJECTION: ${c.injection_flags.join(",")}</span>` : `<span class="badge ok">clean</span>`;
    const sup = c.is_superseded ? `<span class="badge warn">SUPERSEDED</span>` : "";
    return `<div class="chunk-box">
      <div><b>${c.repo}</b> / <code>${c.source}</code> [${c.section}] &nbsp;
        <span class="badge info">${c.artifact_type}</span> ${flags} ${sup}
        <span class="sub">score=${c.retrieval_score} (${c.retrieval_source}) | rev=${c.revision} | ${c.bonsai_tokens} toks</span></div>
      <div class="sub">chunk_id: <code>${c.id}</code></div>
      <div class="chunk-text">${c.text.replace(/</g,"&lt;")}</div>
    </div>`;
  }).join("");
}

async function runExpand() {
  const q = document.getElementById("q-input").value.trim();
  if (!q) return;
  const mode = document.getElementById("q-mode").value;
  const maxB = Number(document.getElementById("q-budget").value);
  const data = await api("/api/expand", {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify({query: q, mode, initial_budget_tokens: 8192, max_budget_tokens: Math.max(8192, maxB)})
  });
  const decs = data.decisions || [];
  const last = decs[decs.length-1] || {};
  renderContextBar(data.full_prefix_tokens||0, data.final_budget_tokens||8192, last.prefix_preserved_tokens||0);
  document.getElementById("ctx-summary").textContent =
    `Adaptive Router=${data.router} | Final budget=${fmt(data.final_budget_tokens)} | Expansions=${data.expansions} | Full prefix=${fmt(data.full_prefix_tokens)} toks`;
  document.getElementById("expand-decisions").innerHTML = `<h3>Context Expansion Decisions</h3><table><thead><tr>
    <th>Step</th><th>Budget</th><th>Trigger</th><th>Selected</th><th>Pinned</th><th>Packet Toks</th>
    <th>Prefix Survival</th><th>Unresolved Deps</th><th>Conflicts</th><th>Latency (ms)</th></tr></thead><tbody>` +
    decs.map(d => `<tr><td>${d.step}</td><td>${fmt(d.budget_tokens)}</td><td><code>${d.next_trigger||d.reason}</code></td>
      <td>${d.selected_count}</td><td>${d.pinned_count}</td><td>${fmt(d.packet_tokens)}</td>
      <td>${((d.prefix_survival_ratio||0)*100).toFixed(1)}%</td><td>${d.unresolved_dependencies}</td>
      <td>${d.unrepresented_contradictions}</td><td>${d.latency_ms}</td></tr>`).join("") + `</tbody></table>`;
}

async function verifyCite() {
  const cid = document.getElementById("cit-id").value.trim();
  const span = document.getElementById("cit-span").value.trim();
  const res = await api("/api/verify", {
    method: "POST", headers: {"Content-Type":"application/json"},
    body: JSON.stringify({chunk_id: cid, quoted_span: span || null})
  });
  document.getElementById("cit-out").textContent = JSON.stringify(res, null, 2);
}

async function loadGraph() {
  const nid = document.getElementById("g-node").value.trim();
  const hops = document.getElementById("g-hops").value;
  const data = await api(`/api/graph?node_id=${encodeURIComponent(nid)}&hops=${hops}`);
  const edges = (data.edges || []).slice(0, 45);
  const nodesMap = new Map();
  edges.forEach(e => { nodesMap.set(e.src_id, {id:e.src_id}); nodesMap.set(e.dst_id, {id:e.dst_id}); });
  const nodes = Array.from(nodesMap.values()).slice(0, 32);
  const idxMap = new Map(nodes.map((n,i) => [n.id, i]));
  const cx = 550, cy = 210, R = 165;
  nodes.forEach((n, i) => {
    const a = (2 * Math.PI * i) / Math.max(1, nodes.length);
    n.x = cx + R * 2.1 * Math.cos(a);
    n.y = cy + R * Math.sin(a);
  });
  const colors = {contradicts:"#f25f5c", falsifies:"#f25f5c", supersedes:"#f4a261",
                  proves:"#38d39f", supports:"#38d39f", depends_on:"#4cc9f0", implements:"#9b72ff",
                  benchmarks:"#4cc9f0", reproduces:"#38d39f"};
  let svg = "";
  edges.forEach(e => {
    const a = nodes[idxMap.get(e.src_id)], b = nodes[idxMap.get(e.dst_id)];
    if (!a || !b) return;
    const col = colors[e.edge_type] || "#6c7a96";
    svg += `<line x1="${a.x.toFixed(1)}" y1="${a.y.toFixed(1)}" x2="${b.x.toFixed(1)}" y2="${b.y.toFixed(1)}" stroke="${col}" stroke-opacity="0.7" stroke-width="1.6" />`;
  });
  nodes.forEach(n => {
    svg += `<circle cx="${n.x.toFixed(1)}" cy="${n.y.toFixed(1)}" r="7" fill="#182234" stroke="#4cc9f0" stroke-width="1.5" />` +
           `<text x="${(n.x+10).toFixed(1)}" y="${(n.y+4).toFixed(1)}" fill="#c7d5e8" font-size="10">${n.id.slice(0,14)}</text>`;
  });
  document.getElementById("graph-svg").innerHTML = svg;
  document.getElementById("graph-edges").innerHTML = `<table><thead><tr><th>Type</th><th>Repo</th><th>Source</th><th>Target</th></tr></thead><tbody>` +
    edges.map(e => `<tr><td><span class="badge info">${e.edge_type}</span></td><td>${e.repo}</td><td><code>${e.src_id.slice(0,22)}</code></td><td><code>${e.dst_id.slice(0,22)}</code></td></tr>`).join("") + `</tbody></table>`;
}

async function loadConflicts() {
  const data = await api("/api/conflicts");
  document.querySelector("#conflict-table tbody").innerHTML = (data.claims||[]).map(c =>
    `<tr><td><span class="badge ${c.status==='falsified'?'bad':'warn'}">${c.status}</span></td>
     <td>${c.claim_type}</td><td>${c.repo}</td><td><code>${c.revision}</code></td>
     <td>${c.statement.replace(/</g,"&lt;")}</td><td><code>${c.primary_evidence_id.slice(0,16)}…</code></td></tr>`
  ).join("");
}

async function loadSessions() {
  const data = await api("/api/sessions");
  document.querySelector("#sessions-table tbody").innerHTML = (data.sessions||[]).map(s =>
    `<tr><td><code>${s.session_id}</code></td><td><code>${s.snapshot.slice(0,12)}</code></td>
     <td>${fmt(s.context_budget)}</td><td>${s.pinned_count}</td><td>${s.turns_count}</td><td>${s.updated_at}</td></tr>`
  ).join("");
  document.querySelector("#receipts-table tbody").innerHTML = (data.receipts||[]).map(r =>
    `<tr><td><code>${r.receipt_id}</code></td><td><code>${r.session_id}</code></td><td>${r.turn_idx}</td>
     <td>${r.created_at}</td><td><code>${JSON.stringify(r.receipt).slice(0,140)}</code></td></tr>`
  ).join("");
}

async function loadBenchmarks() {
  const data = await api("/api/benchmarks");
  const pa = (data.phase_a || {}).context_ladder || [];
  document.querySelector("#bench-a tbody").innerHTML = pa.map(r => `<tr>
    <td><b>${r.rung}</b></td><td>${r.kv_precision||"—"}</td><td>${fmt(r.actual_rendered_prompt_tokens)}</td>
    <td>${r.cold_prefill_tok_s||"—"}</td><td>${r.warm_cache_hit_ratio!==undefined ? (r.warm_cache_hit_ratio*100).toFixed(1)+"%" : "—"}</td>
    <td>${r.cold_ttft_ms||"—"} / ${r.warm_ttft_ms||"—"}</td><td>${r.cold_decode_tok_s||"—"}</td>
    <td>${fmt((r.gpu_peak_after_cold||{}).vram_used_mib)}</td>
    <td>${r.needle_cold ? `${(r.needle_cold.answer_accuracy*100).toFixed(0)}% / ${(r.needle_cold.citation_fidelity*100).toFixed(0)}%` : r.status}</td>
  </tr>`).join("");

  const pf = (data.phase_f || {}).strategies || {};
  document.querySelector("#bench-f tbody").innerHTML = Object.entries(pf).map(([k,v]) => {
    const s = v.summary || {};
    return `<tr><td><b>${k}</b></td><td>${fmt(v.budget_tokens)}</td><td>${fmt(s.n)}</td>
      <td>${((s.exact_evidence_recall||0)*100).toFixed(1)}%</td><td>${((s.citation_correctness||0)*100).toFixed(1)}%</td>
      <td>${((s.verified_answer_support||0)*100).toFixed(1)}%</td><td>${((s.unsupported_claim_rate||0)*100).toFixed(1)}%</td>
      <td>${fmt(s.mean_prompt_tokens)}</td><td>${s.mean_latency_ms||"—"}</td></tr>`;
  }).join("");
}

async function loadPtl04b() {
  const [ov, traj, sc, mech] = await Promise.all([
    api("/api/ptl04b/overview"),
    api("/api/ptl04b/trajectory"),
    api("/api/ptl04b/scaling"),
    api("/api/ptl04b/mechinterp"),
  ]);
  const sum = ov.summary || {};
  const verd = sum.verdict || {};
  const gpu = sum.gpu_qualification_decision || {};
  document.getElementById("ptl04b-kpi").innerHTML = [
    ["PTL-04B Verdict", esc(verd.verdict || "PENDING"), `Default policy: ${esc(verd.recommended_default_policy || "fixed_budget_replacement")}`],
    ["Fresh Confirmation", `${(sum.fresh_confirmation_roots||[]).length} roots`, `Commit hash: ${esc((sum.gym_commitment_hash||"").slice(0,12))}`],
    ["GPU Gate", gpu.cpu_confirmation_gate_passed ? "CPU PASS" : "CPU BLOCKED", esc(gpu.reason || "No GPU run launched")],
    ["CPU Runtime", `${sum.elapsed_seconds || "—"} s`, `Models trained: ${(sum.models_trained||[]).length}`],
  ].map(([h,m,s]) => `<div class="card"><h3>${h}</h3><div class="metric" style="font-size:18px">${m}</div><div class="sub">${s}</div></div>`).join("");

  // 1. Recurrent trajectory inspector + side-by-side comparison vs deterministic baseline
  const t = traj.trajectory || {};
  const rs = t.recurrent_summary || {};
  const ds = t.deterministic_baseline_summary || {};
  document.getElementById("ptl04b-traj-compare").innerHTML = [
    ["Task & Root", `${esc(t.family||"—")} (${esc(t.research_root||"—")})`, `Budget: ${fmt(t.budget_tokens)} | Loops: ${t.n_loops||"—"}`],
    ["Recurrent Selector", `Support ${pct(rs.claim_support)}`, `Recall ${pct(rs.gold_recall)} | ${fmt(rs.rendered_tokens)} tok | act=${esc(rs.predicted_action)} (p_stop=${rs.stop_prob ?? "—"})`],
    ["Deterministic Baseline", `Support ${pct(ds.claim_support)}`, `Recall ${pct(ds.gold_recall)} | ${fmt(ds.rendered_tokens)} tok | repl=${ds.replacements ?? "—"}`],
  ].map(([h,m,s]) => `<div class="card"><h3>${h}</h3><div class="metric" style="font-size:17px">${m}</div><div class="sub">${s}</div></div>`).join("");

  document.querySelector("#ptl04b-traj-table tbody").innerHTML = (t.loop_steps || []).map(st => `<tr>
    <td><b>Loop ${st.loop}</b></td>
    <td><span class="badge info">${esc(st.action)}</span></td>
    <td>${pct(st.stop_prob)}</td>
    <td>${pct(st.gold_covered_in_top8)}</td>
    <td><code>${esc((st.added_ids||[]).join(", ") || "—")}</code></td>
    <td><code>${esc((st.evicted_ids||[]).join(", ") || "—")}</code></td>
    <td><code>${st.h_mem_norm} / ${st.h_req_norm} / ${st.h_conf_norm} / ${st.h_budget_norm}</code></td>
  </tr>`).join("");

  // 2. Compression vs coverage SVG chart & recurrence table
  const scaling = sc.scaling || {};
  const bl = scaling.budget_ladder_fresh_confirmation || {};
  const orac = scaling.oracle_gap_by_budget || {};
  const budgets = [512, 1024, 2048, 4096, 8192, 16384].filter(b => bl[String(b)]);
  const series = [
    {label:"Unrestricted Oracle", color:"#38d39f", get:b => (orac[b]?.unrestricted_oracle?.gold_recall)},
    {label:"Cand-Constrained Oracle", color:"#f4a261", get:b => (orac[b]?.candidate_constrained_oracle?.gold_recall)},
    {label:"Fixed Replacement", color:"#4cc9f0", get:b => (bl[b]?.fixed_budget_replacement?.root_grouped?.claim_level_evidence_support)},
    {label:"Recurrent TRM K=4", color:"#9b72ff", get:b => (bl[b]?.recurrent_trm_k4?.root_grouped?.claim_level_evidence_support)},
    {label:"Feedforward PM", color:"#f25f5c", get:b => (bl[b]?.feedforward_param_matched?.root_grouped?.claim_level_evidence_support)},
  ];
  let svg = "";
  for (let g = 0; g <= 4; g++) {
    const y = 220 - g * 48;
    svg += `<line x1="60" y1="${y}" x2="920" y2="${y}" stroke="#25334d" stroke-dasharray="3,3"/>` +
           `<text x="14" y="${y+4}" fill="#8fa3bf" font-size="11">${g*25}%</text>`;
  }
  budgets.forEach((b, i) => {
    const x = 90 + (i * 800) / Math.max(1, budgets.length - 1);
    svg += `<text x="${x-14}" y="246" fill="#8fa3bf" font-size="11">${b}</text>`;
  });
  series.forEach(s => {
    const pts = [];
    budgets.forEach((b, i) => {
      const v = s.get(String(b));
      if (v === null || v === undefined) return;
      const x = 90 + (i * 800) / Math.max(1, budgets.length - 1);
      const y = 220 - Number(v) * 192;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      svg += `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${s.color}"/>`;
    });
    if (pts.length >= 2) svg += `<polyline fill="none" stroke="${s.color}" stroke-width="2.2" points="${pts.join(" ")}"/>`;
  });
  document.getElementById("ptl04b-comp-svg").innerHTML = svg;
  document.getElementById("ptl04b-comp-legend").innerHTML = series.map(s =>
    `<span style="display:inline-block;margin-right:14px"><span style="color:${s.color}">●</span> ${esc(s.label)}</span>`
  ).join("");

  document.querySelector("#ptl04b-rec-table tbody").innerHTML = budgets.map(b => {
    const row = bl[String(b)] || {};
    const g = k => pct(row[k]?.root_grouped?.claim_level_evidence_support);
    const o = orac[String(b)] || {};
    return `<tr><td><b>${fmt(b)}</b></td><td>${g("fixed_budget_replacement")}</td><td>${g("feedforward_param_matched")}</td>
      <td>${g("feedforward_compute_matched")}</td><td>${g("gru_k4")}</td><td>${g("recurrent_trm_k1")}</td>
      <td>${g("recurrent_trm_k2")}</td><td>${g("recurrent_trm_k4")}</td><td>${g("recurrent_trm_k8")}</td><td>${g("recurrent_trm_k16")}</td>
      <td>${pct(o.candidate_constrained_oracle?.gold_recall)}</td><td>${pct(o.unrestricted_oracle?.gold_recall)}</td></tr>`;
  }).join("");

  // 3. Corpus-scale retrieval performance
  const csf = scaling.corpus_scale_factorial || {};
  document.querySelector("#ptl04b-scale-table tbody").innerHTML = ["1M","10M","30M","100M"].filter(k => csf[k]).map(k => {
    const s = csf[k];
    const b4 = (s.by_budget || {})["4096"] || {};
    return `<tr><td><b>${esc(k)}</b></td><td>${fmt(s.unique_bonsai_tokens)}</td><td>${fmt(s.chunks)}</td>
      <td>${s.mean_uncached_search_latency_ms} / ${s.p95_uncached_search_latency_ms}</td>
      <td>${pct(b4.fixed_budget_replacement)}</td><td>${pct(b4.recurrent_k1)}</td><td>${pct(b4.recurrent_k4)}</td>
      <td>${pct(b4.recurrent_k16)}</td><td>${pct(b4.oracle?.candidate_constrained_oracle?.gold_recall)}</td></tr>`;
  }).join("");

  // 4. BPD Mechanistic Interventions
  const m = mech.mechinterp || {};
  const corr = m.probe_to_causal_correspondence || {};
  document.getElementById("ptl04b-mech-summary").textContent =
    `Probe-to-Causal Pearson r = ${corr.pearson_r_auroc_vs_net_patch_recovery ?? "—"} | Verified Causal Control: ${corr.concepts_with_verified_causal_control ?? "—"} / ${corr.total_concepts ?? 6} | Probes trained strictly on dev, evaluated on fresh_confirmation.`;
  const byC = (m.native_model_causal_interventions || {}).by_concept || {};
  const ptsMap = Object.fromEntries((corr.points || []).map(p => [p.concept, p]));
  document.querySelector("#ptl04b-mech-table tbody").innerHTML = Object.entries(byC).map(([c, v]) => {
    const p = ptsMap[c] || {};
    const bci = v.paired_root_bootstrap_vs_sham || {};
    const pat = bci.activation_patching_minus_shuffled_action_recovery || {};
    const rk1 = bci.rank_one_probe_minus_random_sham_action_recovery || {};
    const abl = bci.subspace_ablation_probe_minus_random_sham_action_tv || {};
    const swp = (v.interventions || {}).recurrent_state_swap || {};
    return `<tr><td><b>${esc(c)}</b></td><td><code>${esc(v.target_slot)}</code></td><td>${p.heldout_probe_auroc ?? "—"}</td>
      <td>${pat.point_delta ?? "—"} [${pat.ci95_low ?? "—"}, ${pat.ci95_high ?? "—"}]</td>
      <td>${rk1.point_delta ?? "—"}</td><td>${abl.point_delta ?? "—"}</td><td>${swp.mean_action_tv_shift ?? "—"}</td>
      <td><span class="badge ${p.causal_verified ? "ok" : "warn"}">${p.causal_verified ? "VERIFIED" : "WEAK/NULL"}</span></td></tr>`;
  }).join("");
  const jacs = (m.spectral_and_jacobian_witnesses || {}).effective_recurrent_jacobians || {};
  document.getElementById("ptl04b-jac-summary").textContent = "Effective Recurrent Jacobian Spectral Radius by Loop: " +
    Object.entries(jacs).map(([k, v]) => `${k}: ρ=${v.mean_spectral_radius} (σ_max=${v.mean_top_singular_value})`).join(" | ");

  // 5. Persistent-state evaluation
  const per = (ov.persistent_state || {}).aggregate_by_mode || {};
  document.querySelector("#ptl04b-persist-table tbody").innerHTML = Object.entries(per).map(([mode, v]) => `<tr>
    <td><b>${esc(mode)}</b></td><td>${pct(v.mean_turn_recall)}</td><td>${pct(v.memory_retention_recall)}</td>
    <td>${pct(v.stale_state_contamination)}</td><td>${pct(v.reset_correctness)}</td><td>${fmt(v.cumulative_tokens)}</td>
  </tr>`).join("");

  // 6. PTL-05 Closed-Loop Iterative Discovery summary
  const p5 = (await api("/api/ptl05/summary")).summary || {};
  const pv = p5.primary_verdict || {};
  const pgpu = p5.gpu_qualification_decision || {};
  document.getElementById("ptl05-summary").textContent =
    `Verdict: ${pv.verdict || "—"} | Recommended Default: ${pv.recommended_default_policy || "—"} | CPU Gate: ${pgpu.cpu_confirmation_gate_passed ? "PASSED" : "BLOCKED"} | GPU Lease: ${pgpu.gpu_lease_uncontended_at_check ? "UNCONTENDED" : "CONTENDED"}`;
  const p5bl = p5.budget_ladder_fresh_confirmation || {};
  const p5or = p5.oracle_discovery_comparison || {};
  document.querySelector("#ptl05-table tbody").innerHTML = [512,1024,2048,4096,8192,16384].filter(b => p5bl[String(b)]).map(b => {
    const r = p5bl[String(b)];
    const o = p5or[String(b)] || {};
    const g = k => pct(r[k]?.root_grouped?.claim_level_evidence_support);
    return `<tr><td><b>${fmt(b)}</b></td><td>${g("fixed_budget_replacement_v1")}</td><td>${g("fixed_budget_replacement_v2_gated")}</td>
      <td>${g("feedforward_iterative_matched_R4")}</td><td>${g("iterative_recurrent_R4")}</td>
      <td>${pct(o.static_pool_oracle?.discovery_ceiling)} → ${pct(o.iterative_recurrent_R4_pool_oracle?.discovery_ceiling)}</td></tr>`;
  }).join("");
  const p5j = p5.dynamic_closed_loop_jacobians || {};
  document.getElementById("ptl05-jac").textContent = "PTL-05 Dynamic Closed-Loop Jacobians: " +
    Object.entries(p5j).map(([k, v]) => `${k}: ρ=${v.mean_spectral_radius} (||Δs||=${v.mean_activation_displacement})`).join(" | ");

  // 7. PTL-05 Dual-Loop Research Workspace summary & 16-root factorial
  const dl = await api("/api/ptl05/dual_loop");
  const dls = dl.summary || {};
  const dlv = dls.verdicts || {};
  document.getElementById("dl-verdict").textContent =
    `Discovery: ${dlv.discovery_verdict || "—"} | Selection: ${dlv.selection_verdict || "—"} | Synergy: ${dlv.dual_loop_synergy_flag || "none"} | Fresh Roots: ${dls.n_fresh_roots || "—"} | Corpus: ${fmt(dls.exact_dedup_authorized_unique_bonsai_tokens)} unique Bonsai tok | Default: ${dl.default_policy || "fixed_budget_replacement"}`;
  const fac2k = ((dl.factorial || {}).factorial_by_budget || {})["2048"] || {};
  document.querySelector("#dl-factorial-table tbody").innerHTML = Object.entries(fac2k).map(([name, d]) => {
    const rg = d.root_grouped || {};
    return `<tr><td><b>${esc(name)}</b></td><td>${pct(rg.discovery_gold_recall)}</td><td>${pct(rg.claim_level_evidence_support)}</td>
      <td>${pct(rg.complete_evidence_set_recovery)}</td><td>${pct(rg.irrelevant_evidence_density)}</td>
      <td>${fmt(rg.rendered_prompt_tokens)}</td><td>${rg.search_calls ?? "—"}</td><td>${fmt(rg.controller_flops)}</td></tr>`;
  }).join("");
}

async function runDualLoopQuery() {
  const q = document.getElementById("dl-q").value.trim();
  const rm = document.getElementById("dl-mode").value;
  if (!q) return;
  const out = document.getElementById("dl-live");
  out.textContent = "Running dual-loop outer discovery + inner unit selection...";
  const r = await api("/api/dual_loop/query", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({query: q, research_mode: rm, dual_loop: true}),
  });
  out.textContent = JSON.stringify({
    research_mode: r.research_mode, policy: r.policy, rendered_total_tokens: r.rendered_total_tokens,
    search_calls: r.search_calls, controller_flops: r.controller_flops, latency_ms: r.latency_ms,
    evidence_requirements: r.evidence_requirements, outer_trace: r.outer_trace,
    selected_spans: Object.keys(r.visible_spans || {}).slice(0, 6),
  }, null, 2);
}

async function loadWorkspace() {
  await Promise.all([wsLoadBrowser(), wsLoadInvestigations()]);
}
async function wsLoadBrowser() {
  const f = encodeURIComponent(document.getElementById("ws-repo-filter").value || "");
  const d = await api(`/api/workspace/browser?search=${f}`);
  document.getElementById("ws-kpi").innerHTML = [
    ["Authorized Repos", fmt(d.total_repos), "Full program coverage"],
    ["Unique Bonsai Tokens", fmt(d.unique_bonsai_tokens), `Total: ${fmt(d.total_bonsai_tokens)}`],
    ["Default Controller", esc(d.default_policy), "Local-first loopback policy"],
  ].map(([h,m,s]) => `<div class="card"><h3>${h}</h3><div class="metric">${m}</div><div class="sub">${s}</div></div>`).join("");
  document.querySelector("#ws-browser-table tbody").innerHTML = (d.projects||[]).map(p =>
    `<tr><td><b>${esc(p.repo)}</b></td><td><code>${esc((p.commit_sha||"").slice(0,12))}</code></td><td>${fmt(p.unique_bonsai_tokens)}</td><td>${fmt(p.chunks_count)}</td><td>${fmt(p.conflict_or_superseded_claims)}</td><td>${fmt(p.open_research_questions)}</td></tr>`
  ).join("");
}
async function wsLoadInvestigations() {
  const d = await api("/api/workspace/investigations");
  const sel = document.getElementById("ws-inv-select");
  sel.innerHTML = (d.investigations||[]).map(i => `<option value="${esc(i.investigation_id)}">${esc(i.title)} (${esc(i.context_mode)})</option>`).join("");
  if (sel.value) await wsRefreshActive();
}
async function wsCreateInvestigation() {
  const r = await api("/api/workspace/investigations", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
    title: document.getElementById("ws-inv-title").value || "Research Investigation",
    repo_scope: document.getElementById("ws-inv-repo").value || "",
    context_mode: document.getElementById("ws-mode").value,
    budget_tokens: Number(document.getElementById("ws-budget").value || 8192),
  })});
  document.getElementById("ws-status").textContent = `Opened ${r.investigation_id} (${r.context_mode}, ${r.budget_tokens} tok)`;
  await wsLoadInvestigations();
}
async function wsRefreshActive() {
  const iid = document.getElementById("ws-inv-select").value;
  if (!iid) return;
  const inv = await api(`/api/workspace/investigations?id=${encodeURIComponent(iid)}`);
  document.getElementById("ws-questions").innerHTML = (inv.questions||[]).map(q => `<div><span class="badge info">${esc(q.status)}</span> <code>${esc(q.question_id)}</code> ${esc(q.question_text)}</div>`).join("") || "No tracked questions.";
  document.getElementById("ws-pins").innerHTML = (inv.pins||[]).map(p => `<div><span class="badge ok">${esc(p.pin_type)}</span> <code>${esc(p.target_id.slice(0,16))}</code> ${esc(p.label)}</div>`).join("") || "No pins.";
}
async function wsAddPin() {
  const iid = document.getElementById("ws-inv-select").value;
  if (!iid) return;
  await api("/api/workspace/pins", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
    investigation_id: iid, pin_type: document.getElementById("ws-pin-type").value, target_id: document.getElementById("ws-pin-id").value,
  })});
  await wsRefreshActive();
}
async function wsAddQuestion() {
  const iid = document.getElementById("ws-inv-select").value;
  if (!iid) return;
  await api("/api/workspace/questions", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
    investigation_id: iid, question_text: document.getElementById("ws-rq-text").value,
  })});
  await wsRefreshActive();
}
async function wsAsk() {
  const iid = document.getElementById("ws-inv-select").value;
  if (!iid) { await wsCreateInvestigation(); }
  const activeId = document.getElementById("ws-inv-select").value;
  const r = await api("/api/workspace/ask", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({
    investigation_id: activeId,
    query: document.getElementById("ws-query").value,
    context_mode: document.getElementById("ws-mode").value,
    budget_tokens: Number(document.getElementById("ws-budget").value || 8192),
    endpoint_url: document.getElementById("ws-endpoint").value || "",
  })});
  document.getElementById("ws-status").textContent = r.error ? `Error: ${r.error}` : `Rendered ${r.rendered_total_tokens}/${r.budget_tokens} tok | citations=${(r.citations||[]).length} | policy=${r.policy_used}`;
  document.getElementById("ws-context-preview").textContent = (r.answer_text ? ("=== MODEL ANSWER ===\n" + r.answer_text + "\n\n") : "") + "=== SUPPLIED CONTEXT PREVIEW ===\n" + (r.supplied_context_preview || "");
  await wsRefreshActive();
}
async function wsExportBrief() {
  const iid = document.getElementById("ws-inv-select").value;
  if (!iid) return;
  const r = await api("/api/workspace/export_brief", {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify({investigation_id: iid})});
  document.getElementById("ws-context-preview").textContent = r.markdown || JSON.stringify(r, null, 2);
}

loadOverview();
</script>
</body>
</html>
"""


def _query_llama_server(llama_url: str | None) -> dict[str, Any]:
    if not llama_url:
        return {"online": False, "url": None}
    root = llama_url.rstrip("/")
    try:
        with urllib.request.urlopen(f"{root}/slots", timeout=2) as r:
            slots = json.loads(r.read().decode("utf-8"))
        with urllib.request.urlopen(f"{root}/v1/models", timeout=2) as r:
            models = json.loads(r.read().decode("utf-8"))
        mid = (models.get("data") or [{}])[0].get("id", "unknown")
        return {"online": True, "url": root, "model": mid, "slots_count": len(slots), "slots": slots[:4]}
    except Exception as exc:
        return {"online": False, "url": root, "error": str(exc)}


def create_dashboard_server(
    service: PocketTl0nService,
    *,
    host: str = "127.0.0.1",
    port: int = 18765,
    results_dir: Path | None = None,
    llama_url: str | None = None,
    workspace_db: Path | None = None,
    hierarchy_db: Path | None = None,
) -> http.server.ThreadingHTTPServer:
    """Create a localhost-bound PocketTl0n MCP Explorer & telemetry dashboard server."""
    import tempfile as _tempfile
    ws_path = workspace_db or (Path(_tempfile.gettempdir()) / f"pockettl0n_ws_{service.index.snapshot[:12]}.db")
    ws_store = ResearchWorkspaceStore(ws_path)
    ws_engine = ResearchWorkspaceEngine(service.index, service.retriever, service.counter, ws_store)
    pkg_dir = Path(__file__).resolve().parent
    rust_dir = pkg_dir.parent / "goose_gdk_app" / "src"
    eff_hier_db = hierarchy_db if hierarchy_db else service.index.path.with_suffix(".hierarchy.db")

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code: int, obj: Any):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str):
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html", "/explorer"):
                return self._send_html(EXPLORER_HTML)
            if parsed.path in ("/classic", "/dashboard"):
                return self._send_html(DASHBOARD_HTML)
            if parsed.path == "/static/three.min.js":
                for cand in (
                    service.index.path.parent / "static" / "three.min.js",
                    pkg_dir / "static" / "three.min.js",
                ):
                    if cand.is_file():
                        raw_js = cand.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/javascript; charset=utf-8")
                        self.send_header("Content-Length", str(len(raw_js)))
                        self.send_header("Cache-Control", "public, max-age=86400")
                        self.end_headers()
                        self.wfile.write(raw_js)
                        return
                self.send_response(404)
                self.end_headers()
                return
            if parsed.path == "/api/overview":
                st = service.call_tool("corpus_status", {})
                ps = service.call_tool("get_project_state", {"snapshot": service.index.snapshot})
                return self._send_json(200, {"status": st, "projects": ps["projects"]})
            if parsed.path == "/api/telemetry":
                vramorama = ""
                if DEFAULT_VRAMORAMA.is_file():
                    try:
                        r = subprocess.run([str(DEFAULT_VRAMORAMA), "leases"], capture_output=True, text=True, timeout=3)
                        vramorama = r.stdout.strip()
                    except Exception:
                        pass
                return self._send_json(200, {
                    "gpu": query_nvidia_smi(),
                    "host": query_host_resources(),
                    "vramorama_leases": vramorama,
                    "llama_server": _query_llama_server(llama_url),
                })
            if parsed.path == "/api/search":
                q = (qs.get("q") or [""])[0]
                mode = (qs.get("mode") or ["hybrid" if service.dense else "lexical"])[0]
                budget = int((qs.get("budget") or ["8192"])[0])
                try:
                    res = service.call_tool("search_evidence", {
                        "snapshot": service.index.snapshot, "query": q, "mode": mode,
                        "budget_tokens": budget, "limit": 24,
                    })
                    return self._send_json(200, res)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/graph":
                nid = (qs.get("node_id") or [""])[0]
                hops = int((qs.get("hops") or ["2"])[0])
                if nid:
                    res = service.call_tool("get_dependencies", {
                        "snapshot": service.index.snapshot, "node_id": nid, "max_hops": hops, "limit": 48,
                    })
                    return self._send_json(200, res)
                rows = service.index.db.execute(
                    "SELECT * FROM edges ORDER BY weight DESC, edge_id ASC LIMIT 64"
                ).fetchall()
                return self._send_json(200, {"snapshot": service.index.snapshot, "edges": [dict(r) for r in rows]})
            if parsed.path == "/api/conflicts":
                rows = service.index.db.execute(
                    "SELECT * FROM claims WHERE status IN ('disputed','falsified','superseded') "
                    "ORDER BY status, repo, claim_id LIMIT 100"
                ).fetchall()
                return self._send_json(200, {"snapshot": service.index.snapshot, "claims": [dict(r) for r in rows]})
            if parsed.path == "/api/sessions":
                if service.sessions is None:
                    return self._send_json(200, {"sessions": [], "receipts": []})
                return self._send_json(200, {
                    "sessions": service.sessions.list_sessions(50),
                    "receipts": service.sessions.list_receipts(limit=50),
                })
            if parsed.path == "/api/benchmarks":
                out: dict[str, Any] = {"phase_a": None, "phase_f": None}
                if results_dir and results_dir.is_dir():
                    for key, fname in (("phase_a", "phase_a_qualification.json"), ("phase_f", "gym_results.json")):
                        fp = results_dir / fname
                        if fp.is_file():
                            out[key] = json.loads(fp.read_text(encoding="utf-8"))
                return self._send_json(200, out)
            if parsed.path.startswith("/api/ptl04b/"):
                base_dir = results_dir if (results_dir and results_dir.is_dir()) else (Path(__file__).resolve().parent / "results")
                p4_dir = (base_dir / "ptl04b") if (base_dir / "ptl04b").is_dir() else base_dir
                def _load_opt(fname: str) -> Any:
                    fp = p4_dir / fname
                    return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else None
                if parsed.path == "/api/ptl04b/overview":
                    return self._send_json(200, {
                        "summary": _load_opt("ptl04b_summary.json"),
                        "identifier_retrieval": _load_opt("identifier_retrieval_eval.json"),
                        "persistent_state": _load_opt("persistent_state_eval.json"),
                    })
                if parsed.path == "/api/ptl04b/trajectory":
                    return self._send_json(200, {"trajectory": _load_opt("dashboard_trajectory_sample.json")})
                if parsed.path == "/api/ptl04b/scaling":
                    return self._send_json(200, {"scaling": _load_opt("compression_scaling_results.json")})
                if parsed.path == "/api/ptl04b/mechinterp":
                    return self._send_json(200, {"mechinterp": _load_opt("bpd_mechinterp_receipt.json")})
                return self._send_json(404, {"error": "unknown ptl04b endpoint"})
            if parsed.path.startswith("/api/ptl05/"):
                base_dir = results_dir if (results_dir and results_dir.is_dir()) else (Path(__file__).resolve().parent / "results")
                p5_dir = (base_dir / "ptl05") if (base_dir / "ptl05").is_dir() else base_dir
                dl_dir = (base_dir / "ptl05_dual_loop") if (base_dir / "ptl05_dual_loop").is_dir() else base_dir
                def _load_p5(d: Path, fname: str) -> Any:
                    fp = d / fname
                    return json.loads(fp.read_text(encoding="utf-8")) if fp.is_file() else None
                if parsed.path == "/api/ptl05/summary":
                    return self._send_json(200, {"summary": _load_p5(p5_dir, "ptl05_summary.json")})
                if parsed.path == "/api/ptl05/trajectory":
                    return self._send_json(200, {"trajectory": _load_p5(p5_dir, "ptl05_closed_loop_trajectory.json")})
                if parsed.path == "/api/ptl05/dual_loop":
                    return self._send_json(200, {
                        "default_policy": "fixed_budget_replacement",
                        "available_research_modes": ["compact", "standard", "deep_research", "full_synthesis"],
                        "summary": _load_p5(dl_dir, "ptl05_dual_loop_summary.json"),
                        "factorial": _load_p5(dl_dir, "factorial_comparison_fresh16.json"),
                        "reconciliation": _load_p5(dl_dir, "ptl04_reconciliation.json"),
                        "corpus_audit": _load_p5(dl_dir, "corpus_and_exact_id_audit.json"),
                        "mechinterp": _load_p5(dl_dir, "bpd_dual_loop_mechinterp.json"),
                        "persistent_sessions": _load_p5(dl_dir, "persistent_sessions_eval.json"),
                    })
                return self._send_json(404, {"error": "unknown ptl05 endpoint"})
            if parsed.path == "/api/workspace/browser":
                search_q = (qs.get("search") or [""])[0]
                return self._send_json(200, ws_engine.project_browser(search=search_q))
            if parsed.path == "/api/workspace/investigations":
                iid = (qs.get("id") or [""])[0]
                if iid:
                    try:
                        return self._send_json(200, ws_store.get_investigation(iid))
                    except KeyError as exc:
                        return self._send_json(404, {"error": str(exc)})
                return self._send_json(200, {"investigations": ws_store.list_investigations(), "context_modes": CONTEXT_MODES})
            if parsed.path == "/api/ptl06/summary":
                base_dir = results_dir if (results_dir and results_dir.is_dir()) else (Path(__file__).resolve().parent / "results")
                p6_dir = (base_dir / "ptl06") if (base_dir / "ptl06").is_dir() else base_dir
                fp6 = p6_dir / "ptl06_summary.json"
                return self._send_json(200, {"summary": json.loads(fp6.read_text(encoding="utf-8")) if fp6.is_file() else None})
            if parsed.path == "/api/repo_rag/lookup":
                try:
                    return self._send_json(200, service.call_tool("lookup_repos", {
                        "snapshot": service.index.snapshot,
                        "query": (qs.get("q") or [""])[0],
                        "domain": (qs.get("domain") or [None])[0] or None,
                        "source_kind": (qs.get("source_kind") or [None])[0] or None,
                        "tag": (qs.get("tag") or [None])[0] or None,
                        "language": (qs.get("language") or [None])[0] or None,
                        "limit": int((qs.get("limit") or ["20"])[0]),
                    }))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/repo_rag/structure":
                try:
                    return self._send_json(200, service.call_tool("lookup_repo_structure", {
                        "snapshot": service.index.snapshot,
                        "repo": (qs.get("repo") or [""])[0],
                    }))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/repo_rag/symbol":
                try:
                    return self._send_json(200, service.call_tool("lookup_symbol", {
                        "snapshot": service.index.snapshot,
                        "query": (qs.get("q") or [""])[0],
                        "kind": (qs.get("kind") or [None])[0] or None,
                        "repo": (qs.get("repo") or [None])[0] or None,
                        "limit": int((qs.get("limit") or ["24"])[0]),
                    }))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/layers":
                try:
                    return self._send_json(200, inspect_architecture_layers(service, hierarchy_db=eff_hier_db))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/modules":
                try:
                    return self._send_json(200, inspect_modules(pkg_dir, rust_dir=rust_dir if rust_dir.is_dir() else None))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/module_preview":
                try:
                    return self._send_json(200, read_module_preview(
                        pkg_dir,
                        (qs.get("name") or [""])[0],
                        rust_dir=rust_dir if rust_dir.is_dir() else None,
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/datasets":
                try:
                    return self._send_json(200, inspect_training_datasets(
                        service, results_dir=results_dir, cache_dir=service.index.path.parent,
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/sample_chunks":
                try:
                    return self._send_json(200, sample_corpus_chunks(
                        service,
                        query=(qs.get("q") or [""])[0],
                        source_kind=(qs.get("source_kind") or [None])[0] or None,
                        artifact_type=(qs.get("artifact_type") or [None])[0] or None,
                        repo=(qs.get("repo") or [None])[0] or None,
                        limit=int((qs.get("limit") or ["12"])[0]),
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/tree":
                try:
                    return self._send_json(200, build_3d_tree_graph(
                        service,
                        mode=(qs.get("mode") or ["program"])[0],
                        package_dir=pkg_dir,
                        rust_dir=rust_dir if rust_dir.is_dir() else None,
                        results_dir=results_dir,
                        cache_dir=service.index.path.parent,
                        max_sieve_nodes=int((qs.get("max_sieve") or ["24"])[0]),
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/tree_expand":
                try:
                    return self._send_json(200, expand_3d_tree_node(
                        service,
                        (qs.get("repo") or [""])[0],
                        max_directions=int((qs.get("max_dirs") or ["8"])[0]),
                        max_symbols_per_dir=int((qs.get("max_syms") or ["3"])[0]),
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if parsed.path == "/api/explorer/relational_toggles":
                notes = service.zettel_store.query_notes("", limit=16) if service.zettel_store else []
                folds = service.zettel_store.list_folded_branches(limit=10) if service.zettel_store else []
                return self._send_json(200, {
                    "toggles": TOGGLE_DESCRIPTIONS,
                    "zettel_attached": service.zettel_store is not None,
                    "notes": notes,
                    "folded_branches": folds,
                })
            return self._send_json(404, {"error": "not found"})

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8")) if ln else {}
            if self.path == "/api/expand":
                body["snapshot"] = service.index.snapshot
                try:
                    return self._send_json(200, service.call_tool("expand_context", body))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/dual_loop/query":
                body["snapshot"] = service.index.snapshot
                body.setdefault("dual_loop", True)
                body.setdefault("research_mode", "standard")
                try:
                    return self._send_json(200, service.call_tool("expand_context", body))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/verify":
                body["snapshot"] = service.index.snapshot
                try:
                    return self._send_json(200, service.call_tool("verify_citation", body))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/workspace/investigations":
                try:
                    inv = ws_store.create_or_open_investigation(
                        str(body.get("title") or "Research Investigation"),
                        investigation_id=body.get("investigation_id"),
                        repo_scope=str(body.get("repo_scope") or ""),
                        context_mode=str(body.get("context_mode") or "standard"),
                        budget_tokens=body.get("budget_tokens"),
                        corpus_snapshot=service.index.snapshot,
                    )
                    return self._send_json(200, inv)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/workspace/pins":
                try:
                    pin = ws_store.add_pin(
                        str(body["investigation_id"]),
                        str(body.get("pin_type") or "evidence_chunk"),
                        str(body["target_id"]),
                        label=str(body.get("label") or ""),
                        repo=str(body.get("repo") or ""),
                        revision=str(body.get("revision") or ""),
                    )
                    return self._send_json(200, pin)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/workspace/questions":
                try:
                    rq = ws_store.add_question(
                        str(body["investigation_id"]),
                        str(body["question_text"]),
                        repo=str(body.get("repo") or ""),
                    )
                    return self._send_json(200, rq)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/workspace/ask":
                try:
                    ep_url = str(body.get("endpoint_url") or "").strip()
                    client = (
                        OpenAICompatibleLocalClient(
                            endpoint_url=ep_url,
                            model=str(body.get("model") or "bonsai-2.5-27b"),
                            allow_remote=bool(body.get("allow_remote", False)),
                        )
                        if ep_url
                        else None
                    )
                    ans = ws_engine.ask_workspace(
                        str(body["investigation_id"]),
                        str(body["query"]),
                        context_mode=body.get("context_mode"),
                        budget_tokens=body.get("budget_tokens"),
                        question_id=str(body.get("question_id") or ""),
                        client=client,
                    )
                    return self._send_json(200, ans)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/workspace/export_brief":
                try:
                    return self._send_json(200, ws_engine.export_cited_research_brief(str(body["investigation_id"])))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/repo_rag/annotate":
                body["snapshot"] = service.index.snapshot
                try:
                    return self._send_json(200, service.call_tool("annotate_repo", body))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/explorer/parse":
                try:
                    return self._send_json(200, parse_text_through_mcp(
                        service,
                        str(body.get("text") or ""),
                        source=str(body.get("source") or "interactive_sample.md"),
                        repo=str(body.get("repo") or "Interactive"),
                        artifact_type=body.get("artifact_type"),
                        chunk_id=body.get("chunk_id"),
                    ))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/explorer/call_tool":
                try:
                    tname = str(body.get("name") or "")
                    targs = dict(body.get("arguments") or {})
                    if tname != "corpus_status" and "snapshot" not in targs:
                        targs["snapshot"] = service.index.snapshot
                    return self._send_json(200, service.call_tool(tname, targs))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/explorer/relational_pack":
                try:
                    cfg = RelationalPackingConfig.from_mapping(body.get("toggles"))
                    res = run_relational_context_pack(
                        service.index,
                        service.retriever,
                        service.counter,
                        str(body.get("query") or ""),
                        budget_tokens=int(body.get("budget_tokens", 4096)),
                        repo=service._resolve_repo_arg(body.get("repo")),
                        prev_block_shas=body.get("prev_block_shas") or (),
                        config=cfg,
                        repo_rag=service.repo_rag,
                        zettel_store=service.zettel_store,
                        session_id=str(body.get("session_id") or "library-3d"),
                    )
                    return self._send_json(200, res)
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            if self.path == "/api/explorer/zettel":
                try:
                    zargs = dict(body)
                    zargs["snapshot"] = service.index.snapshot
                    return self._send_json(200, service.call_tool("manage_zettel_memory", zargs))
                except Exception as exc:
                    return self._send_json(400, {"error": str(exc)})
            return self._send_json(404, {"error": "not found"})

    srv = http.server.ThreadingHTTPServer((host, port), Handler)
    srv._ws_store = ws_store  # type: ignore[attr-defined]
    return srv


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PocketTl0n localhost research dashboard")
    p.add_argument("db", help="Immutable PocketTl0n SQLite corpus DB")
    p.add_argument("--dense-dir", help="Optional dense sidecar directory")
    p.add_argument("--session-db", help="Optional session SQLite DB")
    p.add_argument("--repo-rag-db", help="Optional *.repo_rag.db sidecar (auto-discovered if sibling exists)")
    p.add_argument("--annotations-db", help="Optional writable repo annotations overlay SQLite DB")
    p.add_argument("--exact-id-db", help="Optional *.exact_id.db sidecar (auto-discovered if sibling exists)")
    p.add_argument("--hierarchy-db", help="Optional *.hierarchy.db sidecar (auto-discovered if sibling exists)")
    p.add_argument("--tokenizer-cache", help="Optional cached Bonsai tokenizer.json (auto-discovered in DB dir)")
    p.add_argument("--workspace-db", type=Path, help="Optional persistent workspace SQLite DB")
    p.add_argument("--results-dir", type=Path, help="Optional directory containing phase_a / gym JSON receipts")
    p.add_argument("--llama-url", help="Optional local llama-server URL")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=18765)
    args = p.parse_args(argv)

    db_path = Path(args.db)
    idx = ResearchIndex(db_path)
    dense = DenseIndex(args.dense_dir) if args.dense_dir else None
    sessions = SessionStore(args.session_db) if args.session_db else None
    repo_rag_path = Path(args.repo_rag_db) if args.repo_rag_db else db_path.with_suffix(".repo_rag.db")
    exact_id_path = Path(args.exact_id_db) if args.exact_id_db else db_path.with_suffix(".exact_id.db")
    hier_path = Path(args.hierarchy_db) if args.hierarchy_db else db_path.with_suffix(".hierarchy.db")
    ann_path = Path(args.annotations_db) if args.annotations_db else db_path.with_name(f"{db_path.stem}_annotations.db")
    tok_cache_p = Path(args.tokenizer_cache) if args.tokenizer_cache else (db_path.parent / "bonsai25_tokenizer.json")
    exact_idx = ExactIdentifierIndex(exact_id_path) if exact_id_path.is_file() else None
    annotations = RepoAnnotationStore(ann_path) if (args.annotations_db or ann_path.is_file()) else None
    repo_rag = RepoRAGLookup(repo_rag_path, annotations=annotations, exact_index=exact_idx) if repo_rag_path.is_file() else None
    tok = load_bonsai_tokenizer(cache_json=tok_cache_p if tok_cache_p.is_file() else None, allow_fallback=True)
    svc = PocketTl0nService(
        idx, dense=dense, sessions=sessions, counter=tok,
        repo_rag=repo_rag, annotations=annotations, exact_index=exact_idx,
    )
    srv = create_dashboard_server(
        svc, host=args.host, port=args.port, results_dir=args.results_dir,
        llama_url=args.llama_url, workspace_db=args.workspace_db,
        hierarchy_db=hier_path if hier_path.is_file() else None,
    )
    print(f"PocketTl0n dashboard serving on http://{args.host}:{args.port}/ (snapshot={idx.snapshot[:12]})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        idx.close()
        if repo_rag:
            repo_rag.close()
        if exact_idx:
            exact_idx.close()
        if svc.zettel_store:
            svc.zettel_store.close()
        if annotations:
            annotations.close()
        if sessions:
            sessions.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
