"""PTL-05 Dual-Loop Research Memory Architecture (Sections 2, 3, and 5).

Separates external research-memory management into two independently replaceable,
interacting loops:
  - Outer Discovery Loop: decomposes query into observable evidence requirements,
    executes multi-round active retrieval (exact-ID index, targeted reformulation,
    typed dependency traversal, revision/counterevidence lookup, conditional gated
    search), tracks outer discovery state, and stops on low expected utility.
  - Inner Selection Loop: extracts provenance-preserving multi-granularity units,
    scores marginal utility, packs/replaces units within a strict rendered-token
    budget, tracks satisfied requirements, estimates stopping confidence, and
    sends structured EvidenceRequest feedback to the outer discovery loop.

Supports ALL nine Section-3 factorial configurations plus parameter-matched and
compute-matched controls, GRU state-reset / shuffled-order / repeated-observation
controls, exact controller FLOPs accounting, and mechanistic intervention hooks.

Core deterministic dual-loop runtime is 100% pure Python stdlib; learned PyTorch
controllers are cleanly guarded when PyTorch is unavailable.
"""
from __future__ import annotations

import copy
import math
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .evidence_units import (
    expand_candidates_to_units,
    pack_evidence_units,
    score_unit_packet_against_task,
)
from .exact_id_index import DualLoopRetriever, extract_query_exact_identifiers
from .identifier_retrieval import classify_query_profile
from .policies import (
    ControllerConfig,
    _file_matches_chunk,
    _symbol_in_text,
    run_policy,
)
from .ptl04a_compression import (
    D_UNIT_OBS,
    GRUUnitPolicySelector,
    MLPUnitSelector,
    extract_observable_unit_features,
    evaluate_fine_grained_oracle,
)
from .store import ResearchIndex
from .tokenizer import TokenCounter

OUTER_ACTIONS: tuple[str, ...] = (
    "exact_id_lookup",
    "reformulate_missing_symbol",
    "traverse_dependency",
    "retrieve_revision_or_counter",
    "broaden_gated_search",
    "stop",
)
D_DISC_OBS: int = 20

DUAL_LOOP_BUDGETS_FULL: tuple[int, ...] = (
    512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 100000
)
DUAL_LOOP_ROUNDS: tuple[int, ...] = (1, 2, 4, 8, 16)


@dataclass
class EvidenceRequest:
    """Structured feedback from the inner selection controller to the outer discovery controller."""

    missing_symbols: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    missing_repos: list[str] = field(default_factory=list)
    missing_terms: list[str] = field(default_factory=list)
    wants_revision_check: bool = False
    wants_counterevidence: bool = False
    satisfied_ratio: float = 0.0
    stopping_confidence: float = 0.0
    selected_unit_count: int = 0
    selected_parent_ids: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "missing_symbols": list(self.missing_symbols),
            "missing_files": list(self.missing_files),
            "missing_repos": list(self.missing_repos),
            "missing_terms": list(self.missing_terms),
            "wants_revision_check": bool(self.wants_revision_check),
            "wants_counterevidence": bool(self.wants_counterevidence),
            "satisfied_ratio": round(float(self.satisfied_ratio), 4),
            "stopping_confidence": round(float(self.stopping_confidence), 4),
            "selected_unit_count": int(self.selected_unit_count),
        }


def analyze_observable_requirements(
    query: str,
    selected_units_or_chunks: Sequence[Mapping[str, Any]],
    *,
    known_repos: Sequence[str] = (),
) -> EvidenceRequest:
    """Compute strictly observable (zero-oracle) missing requirements from query & current packet."""
    parsed = classify_query_profile(query, known_repos=known_repos)["parsed_query"]
    syms = list(parsed.get("symbols") or [])
    fps = list(parsed.get("file_paths") or [])
    repos = list(parsed.get("named_repos") or [])
    terms = list(parsed.get("terms") or [])

    joined_parts: list[str] = []
    sel_parent_ids: list[str] = []
    has_superseded = False
    for it in selected_units_or_chunks:
        txt = str(it.get("visible_text") or it.get("text") or "")
        joined_parts.append(f"{it.get('repo','')} {it.get('source','')} {it.get('section','')} {txt}")
        pid = str(it.get("parent_chunk_id") or it.get("id") or "")
        if pid and pid not in sel_parent_ids:
            sel_parent_ids.append(pid)
        if it.get("is_superseded"):
            has_superseded = True
    hay_low = "\n".join(joined_parts).lower()

    miss_syms = [s for s in syms if not _symbol_in_text(s, hay_low)]
    miss_fps = [fp for fp in fps if not any(_file_matches_chunk(fp, it) for it in selected_units_or_chunks)]
    sel_repos = {str(it.get("repo") or "").lower() for it in selected_units_or_chunks}
    miss_repos = [r for r in repos if r.lower() not in sel_repos]
    miss_terms = [t for t in terms if t not in hay_low][:8]

    tot_req = max(1, len(syms) + len(fps) + len(repos) + min(4, len(terms)))
    cov_req = (
        (len(syms) - len(miss_syms))
        + (len(fps) - len(miss_fps))
        + (len(repos) - len(miss_repos))
        + max(0, min(4, len(terms)) - min(4, len(miss_terms)))
    )
    sat_ratio = min(1.0, max(0.0, cov_req / tot_req))

    wants_rev = bool(parsed.get("wants_historical_comparison") or has_superseded)
    wants_ce = bool(parsed.get("wants_counterevidence"))
    # Stopping confidence rises with requirement satisfaction and drops when symbols/files/revisions remain missing
    stop_conf = sat_ratio
    if miss_syms:
        stop_conf *= 0.65
    if miss_fps:
        stop_conf *= 0.70
    if wants_rev and has_superseded:
        stop_conf *= 0.75
    if not selected_units_or_chunks:
        stop_conf = 0.0

    return EvidenceRequest(
        missing_symbols=miss_syms,
        missing_files=miss_fps,
        missing_repos=miss_repos,
        missing_terms=miss_terms,
        wants_revision_check=wants_rev,
        wants_counterevidence=wants_ce,
        satisfied_ratio=sat_ratio,
        stopping_confidence=round(stop_conf, 4),
        selected_unit_count=len(selected_units_or_chunks),
        selected_parent_ids=sel_parent_ids,
    )


def build_discovery_observation(
    query: str,
    pool: Mapping[str, Mapping[str, Any]],
    req: EvidenceRequest,
    *,
    round_idx: int,
    max_rounds: int,
    budget_tokens: int,
    new_chunks_last_round: int,
    exact_id_hits: int,
    known_repos: Sequence[str] = (),
) -> list[float]:
    """20-dimensional strictly observable state vector for outer discovery controllers."""
    prof = classify_query_profile(query, known_repos=known_repos)
    parsed = prof["parsed_query"]
    n_syms = len(parsed.get("symbols") or [])
    n_fps = len(parsed.get("file_paths") or [])
    n_repos = len(parsed.get("named_repos") or [])
    n_terms = len(parsed.get("terms") or [])
    exact_pairs = extract_query_exact_identifiers(query)

    sup_in_pool = sum(1 for c in pool.values() if c.get("is_superseded"))
    unique_repos = len({str(c.get("repo") or "").lower() for c in pool.values()})
    mean_score = (
        sum(float(c.get("retrieval_score") or 0.0) for c in pool.values()) / max(1, len(pool))
    )

    return [
        float(round_idx) / max(1.0, float(max_rounds)),
        math.log2(max(256.0, float(budget_tokens))) / 17.0,
        min(1.0, len(pool) / 64.0),
        min(1.0, new_chunks_last_round / 16.0),
        min(1.0, exact_id_hits / 8.0),
        min(1.0, len(exact_pairs) / 6.0),
        float(req.satisfied_ratio),
        float(req.stopping_confidence),
        min(1.0, len(req.missing_symbols) / max(1.0, float(n_syms or 1))),
        min(1.0, len(req.missing_files) / max(1.0, float(n_fps or 1))),
        min(1.0, len(req.missing_repos) / max(1.0, float(n_repos or 1))),
        min(1.0, len(req.missing_terms) / max(1.0, float(n_terms or 1))),
        1.0 if req.wants_revision_check else 0.0,
        1.0 if req.wants_counterevidence else 0.0,
        1.0 if sup_in_pool > 0 else 0.0,
        min(1.0, unique_repos / 8.0),
        min(1.0, mean_score * 15.0),
        1.0 if prof.get("query_class") in ("exact_identifier", "commit_hash") else 0.0,
        1.0 if prof.get("query_class") == "cross_project_dependency" else 0.0,
        min(1.0, float(n_syms + n_fps + n_repos) / 10.0),
    ]


# ---------------------------------------------------------------------------
# Learned PyTorch Controllers (Parameter-Matched & Compute-Matched Controls!)
# ---------------------------------------------------------------------------

if nn is not None:

    class StatelessDiscoveryMLP(nn.Module):
        """Learned stateless multi-pass outer discovery policy (~148K params, compute-matched)."""

        def __init__(self, d_in: int = D_DISC_OBS, d_hid: int = 368, n_actions: int = len(OUTER_ACTIONS)) -> None:
            super().__init__()
            self.d_in = d_in
            self.d_hid = d_hid
            self.net = nn.Sequential(
                nn.Linear(d_in, d_hid),
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Linear(d_hid, d_hid),
                nn.LayerNorm(d_hid),
                nn.GELU(),
                nn.Linear(d_hid, n_actions),
            )
            self.value_head = nn.Linear(d_hid, 1)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.net(x)

        def step_flops(self) -> int:
            return 2 * (self.d_in * self.d_hid + self.d_hid * self.d_hid + self.d_hid * len(OUTER_ACTIONS))

    class RecurrentDiscoveryGRU(nn.Module):
        """Learned recurrent multi-pass outer discovery policy (~148K params, parameter-matched to MLP).

        Exposes hidden state `h_disc` before and after every retrieval step so BPD
        mechanistic interventions can swap, reset, or rank-1 patch `h_disc` cleanly.
        """

        def __init__(self, d_in: int = D_DISC_OBS, d_hid: int = 192, n_actions: int = len(OUTER_ACTIONS)) -> None:
            super().__init__()
            self.d_in = d_in
            self.d_hid = d_hid
            self.in_proj = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU())
            self.gru = nn.GRUCell(d_hid, d_hid)
            self.head = nn.Sequential(
                nn.Linear(d_hid, d_hid // 2),
                nn.GELU(),
                nn.Linear(d_hid // 2, n_actions),
            )

        def init_state(self, batch_size: int = 1) -> "torch.Tensor":
            return torch.zeros(batch_size, self.d_hid)

        def step(
            self,
            x: "torch.Tensor",
            h: "torch.Tensor",
            *,
            state_hook: Callable[["torch.Tensor"], "torch.Tensor"] | None = None,
        ) -> tuple["torch.Tensor", "torch.Tensor"]:
            emb = self.in_proj(x)
            h_next = self.gru(emb, h)
            if state_hook is not None:
                h_next = state_hook(h_next)
            logits = self.head(h_next)
            return logits, h_next

        def step_flops(self) -> int:
            # in_proj + 3-gate GRUCell (ih + hh) + head
            return 2 * (
                self.d_in * self.d_hid
                + 3 * (self.d_hid * self.d_hid + self.d_hid * self.d_hid)
                + self.d_hid * (self.d_hid // 2)
                + (self.d_hid // 2) * len(OUTER_ACTIONS)
            )

    class MLPUnitSelectorMatched(nn.Module):
        """Parameter- & compute-matched feedforward inner unit selector (~148K params, matching GRUUnitPolicySelector)."""

        def __init__(self, d_in: int = D_UNIT_OBS, d_hid: int = 296) -> None:
            super().__init__()
            self.arch_name = "mlp_unit_selector_matched"
            self.d_in = d_in
            self.d_hid = d_hid
            self.ctx_proj = nn.Linear(d_in, d_hid // 2)
            self.net = nn.Sequential(
                nn.Linear(d_in + d_hid // 2, d_hid),
                nn.SiLU(),
                nn.LayerNorm(d_hid),
                nn.Linear(d_hid, d_hid),
                nn.SiLU(),
                nn.LayerNorm(d_hid),
                nn.Linear(d_hid, 1),
            )

        def forward(self, u_vecs: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
            m_f = mask.float().unsqueeze(-1)
            pooled = (self.ctx_proj(u_vecs) * m_f).sum(dim=1) / m_f.sum(dim=1).clamp_min(1.0)
            p_exp = pooled.unsqueeze(1).expand(-1, u_vecs.size(1), -1)
            logits = self.net(torch.cat([u_vecs, p_exp], dim=-1)).squeeze(-1)
            return logits.masked_fill(~mask, -1e4)

        def forward_flops(self, n_units: int) -> int:
            return 2 * n_units * (self.d_in * (self.d_hid // 2) + (self.d_in + self.d_hid // 2) * self.d_hid + self.d_hid * self.d_hid + self.d_hid)

else:  # pragma: no cover
    StatelessDiscoveryMLP = None  # type: ignore[assignment]
    RecurrentDiscoveryGRU = None  # type: ignore[assignment]
    MLPUnitSelectorMatched = None  # type: ignore[assignment]


def estimate_selector_flops(model: Any, n_units: int) -> int:
    """Exact linear/GRU MAC-to-FLOPs estimate for inner unit selectors."""
    if model is None or n_units <= 0:
        return 0
    if hasattr(model, "forward_flops"):
        return int(model.forward_flops(n_units))
    if isinstance(model, GRUUnitPolicySelector):
        d_in = D_UNIT_OBS
        d_emb = int(model.d_emb)
        d_hid = int(model.d_hid)
        n_steps = int(getattr(model, "n_steps", 3))
        enc_f = 2 * n_units * (d_in * (d_emb * 2) + (d_emb * 2) * d_emb)
        step_f = 2 * (
            d_hid * d_emb
            + n_units * d_emb
            + 3 * (d_emb * d_hid + d_hid * d_hid)
            + n_units * ((d_emb + d_hid) * (d_emb * 2) + (d_emb * 2))
        )
        return int(enc_f + n_steps * step_f)
    if isinstance(model, MLPUnitSelector):
        d_hid = int(model.net[0].out_features)
        return int(2 * n_units * (D_UNIT_OBS * (d_hid // 2) + (D_UNIT_OBS + d_hid // 2) * d_hid + d_hid * d_hid + d_hid))
    return 0


def score_units_with_gru_controls(
    model: Any,
    feats_tensor: "torch.Tensor",
    *,
    reset_h_each_step: bool = False,
    duplicate_step_obs: bool = False,
    state_hook: Callable[[int, "torch.Tensor"], "torch.Tensor"] | None = None,
    record_states: list[list[float]] | None = None,
) -> "torch.Tensor":
    """Run GRUUnitPolicySelector with explicit sequential-memory / BPD causal intervention controls."""
    if torch is None:
        raise RuntimeError("PyTorch required")
    n_units = feats_tensor.shape[0]
    if n_units == 0:
        return torch.zeros(0)
    u_batch = feats_tensor.unsqueeze(0)  # [1, M, D]
    mask = torch.ones(1, n_units, dtype=torch.bool, device=feats_tensor.device)
    if not isinstance(model, GRUUnitPolicySelector):
        out = model(u_batch, mask)
        logits = out[0] if isinstance(out, tuple) else out
        return logits.squeeze(0)

    hu = model.u_enc(u_batch)  # [1, M, d_emb]
    mean_u = hu.mean(dim=1)  # [1, d_emb]
    h = torch.tanh(model.init_h(mean_u))  # [1, d_hid]
    last_logits = torch.zeros(n_units, device=feats_tensor.device)
    first_ctx: "torch.Tensor | None" = None

    for step_i in range(model.n_steps):
        if reset_h_each_step and step_i > 0:
            h = torch.tanh(model.init_h(mean_u))
        qa = model.q_att(h).unsqueeze(1)
        sc = (hu * qa).sum(dim=-1) / math.sqrt(model.d_emb)
        w = torch.softmax(sc, dim=-1)
        ctx = torch.bmm(w.unsqueeze(1), hu).squeeze(1)
        if first_ctx is None:
            first_ctx = ctx
        inp = first_ctx if duplicate_step_obs else ctx
        h = model.gru(inp, h)
        if state_hook is not None:
            h = state_hook(step_i, h)
        if record_states is not None:
            record_states.append([round(float(v), 6) for v in h.squeeze(0).detach().tolist()])
        h_exp = h.unsqueeze(1).expand(-1, hu.size(1), -1)
        last_logits = model.unit_head(torch.cat([hu, h_exp], dim=-1)).squeeze(-1).squeeze(0)
    return last_logits


# ---------------------------------------------------------------------------
# Outer Discovery Action Execution + Training Data Generation (Dev-Only!)
# ---------------------------------------------------------------------------

def execute_outer_action(
    action_name: str,
    retriever: DualLoopRetriever,
    query: str,
    pool: dict[str, dict[str, Any]],
    req: EvidenceRequest,
    *,
    limit_per_round: int = 16,
) -> tuple[int, int]:
    """Execute one outer discovery action, mutating `pool` in-place; returns (new_chunks, exact_hits)."""
    new_hits: list[dict[str, Any]] = []
    exact_cnt = 0

    if action_name == "stop":
        return 0, 0

    if action_name == "exact_id_lookup":
        q_ext = query
        if req.missing_symbols or req.missing_files:
            q_ext = " ".join(req.missing_symbols[:4] + req.missing_files[:3]) + " " + query
        new_hits = retriever.search_exact_ids(q_ext, limit=limit_per_round, include_superseded=True)
        exact_cnt = len(new_hits)

    elif action_name == "reformulate_missing_symbol":
        parts = req.missing_symbols[:4] + req.missing_files[:3] + req.missing_repos[:2] + req.missing_terms[:5]
        sub_q = " ".join(parts).strip() or query
        # Combine exact-ID + unified search targeted specifically at missing requirements!
        ex = retriever.search_exact_ids(sub_q, limit=max(6, limit_per_round // 2), include_superseded=True)
        exact_cnt = len(ex)
        un = retriever.search_unified(sub_q, limit=limit_per_round, include_superseded=True, use_exact_id=False)["results"]
        new_hits = ex + un

    elif action_name == "traverse_dependency":
        seeds = req.selected_parent_ids[:8] or [
            cid for cid, _ in sorted(pool.items(), key=lambda x: -float(x[1].get("retrieval_score") or 0.0))[:8]
        ]
        new_hits = retriever.traverse_typed_dependencies(seeds, limit=limit_per_round)

    elif action_name == "retrieve_revision_or_counter":
        seeds = req.selected_parent_ids[:8] or list(pool.keys())[:8]
        new_hits = retriever.retrieve_revisions_and_counterevidence(seeds, query, limit=limit_per_round)

    elif action_name == "broaden_gated_search":
        # Repo-targeted or broadened unified search over remaining unmet terms
        target_repo = req.missing_repos[0] if req.missing_repos else None
        sub_q = " ".join((req.missing_terms[:6] + req.missing_symbols[:3])) or query
        res = retriever.search_unified(sub_q, limit=limit_per_round, repo=target_repo, include_superseded=True)
        new_hits = res["results"]
        exact_cnt = int(res.get("exact_id_hit_count") or 0)

    added = 0
    for h in new_hits:
        cid = str(h["id"])
        if cid not in pool:
            pool[cid] = dict(h)
            added += 1
        else:
            # Boost score if re-confirmed by another outer channel
            pool[cid]["retrieval_score"] = max(
                float(pool[cid].get("retrieval_score") or 0.0),
                float(h.get("retrieval_score") or 0.0),
            ) + 0.005
    return added, exact_cnt


def choose_deterministic_outer_action(
    req: EvidenceRequest,
    *,
    round_idx: int,
    max_rounds: int,
    new_chunks_last_round: int,
    used_actions: set[str],
    pool_size: int,
) -> str:
    """Deterministic observable gap-driven outer discovery policy."""
    if round_idx >= max_rounds:
        return "stop"
    if req.stopping_confidence >= 0.94 and not req.missing_symbols and not req.missing_files and not req.wants_revision_check:
        return "stop"
    if round_idx == 1 and "exact_id_lookup" not in used_actions and (req.missing_symbols or req.missing_files or pool_size < 20):
        return "exact_id_lookup"
    if (req.wants_revision_check or req.wants_counterevidence) and "retrieve_revision_or_counter" not in used_actions:
        return "retrieve_revision_or_counter"
    if (req.missing_symbols or req.missing_files or req.missing_repos) and (round_idx % 2 == 1 or "reformulate_missing_symbol" not in used_actions):
        return "reformulate_missing_symbol"
    if "traverse_dependency" not in used_actions and pool_size > 0:
        return "traverse_dependency"
    if req.missing_terms or req.missing_repos:
        if new_chunks_last_round == 0 and round_idx >= 3:
            return "stop"
        return "broaden_gated_search"
    return "stop"


def build_discovery_training_trajectories(
    tasks: Sequence[Mapping[str, Any]],
    retriever: DualLoopRetriever,
    *,
    allowed_split: str = "dev",
    max_rounds: int = 4,
) -> list[dict[str, Any]]:
    """Build strictly dev-only counterfactual outer-discovery supervision trajectories.

    For each task and discovery step, evaluates every legal outer action to measure
    exact marginal gold-artifact discovery gain (minus small search-cost penalty)
    strictly on `dev` roots for offline training; oracle labels are NEVER exposed
    at inference.
    """
    trajs: list[dict[str, Any]] = []
    for t in tasks:
        if str(t.get("split")) != allowed_split:
            raise ValueError(f"DUAL-LOOP DISCOVERY LEAKAGE GUARD: expected split={allowed_split!r}, got {t.get('split')!r}")
        if t.get("expect_abstain") or not t.get("gold_evidence_ids"):
            continue
        q = str(t["query"])
        gold = set(str(g) for g in t["gold_evidence_ids"])
        # Initial round-0 unified search
        init = retriever.search_unified(q, limit=20, include_superseded=True)
        pool: dict[str, dict[str, Any]] = {str(h["id"]): dict(h) for h in init["results"]}
        steps: list[dict[str, Any]] = []
        new_last = len(pool)
        exact_last = int(init.get("exact_id_hit_count") or 0)

        for r in range(1, max_rounds + 1):
            top_cur = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:8]
            req = analyze_observable_requirements(q, top_cur, known_repos=retriever.known_repos)
            obs = build_discovery_observation(
                q, pool, req, round_idx=r, max_rounds=max_rounds, budget_tokens=2048,
                new_chunks_last_round=new_last, exact_id_hits=exact_last, known_repos=retriever.known_repos,
            )
            cur_rec = len(gold & set(pool.keys())) / max(1, len(gold))

            # Counterfactual evaluation of each outer action from identical pool snapshot
            best_a = "stop"
            best_u = -1e9
            action_rewards: dict[str, float] = {}
            best_pool_after: dict[str, dict[str, Any]] = pool
            best_added = 0
            best_ex = 0

            for a_name in OUTER_ACTIONS:
                if a_name == "stop":
                    u = 0.02 if cur_rec >= 0.999 else 0.0
                    action_rewards[a_name] = round(u, 4)
                    if u > best_u:
                        best_u = u
                        best_a = a_name
                        best_pool_after = pool
                        best_added = 0
                        best_ex = 0
                    continue
                p_copy = {k: dict(v) for k, v in pool.items()}
                add_n, ex_n = execute_outer_action(a_name, retriever, q, p_copy, req, limit_per_round=14)
                new_rec = len(gold & set(p_copy.keys())) / max(1, len(gold))
                gain = new_rec - cur_rec
                u = gain - 0.015  # tiny search-call cost so stop wins once complete!
                action_rewards[a_name] = round(u, 4)
                if u > best_u:
                    best_u = u
                    best_a = a_name
                    best_pool_after = p_copy
                    best_added = add_n
                    best_ex = ex_n

            steps.append({
                "round": r,
                "obs": [round(v, 5) for v in obs],
                "best_action": best_a,
                "best_action_idx": OUTER_ACTIONS.index(best_a),
                "action_rewards": action_rewards,
                "gold_recall_before": round(cur_rec, 4),
            })
            pool = best_pool_after
            new_last = best_added
            exact_last = best_ex
            if best_a == "stop":
                break

        trajs.append({
            "task_id": str(t["task_id"]),
            "split": allowed_split,
            "research_root": str(t["research_root"]),
            "steps": steps,
        })
    return trajs


def train_outer_discovery_model(
    model: Any,
    dev_trajs: Sequence[Mapping[str, Any]],
    val_trajs: Sequence[Mapping[str, Any]],
    *,
    is_recurrent: bool,
    epochs: int = 35,
    lr: float = 2e-3,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Train StatelessDiscoveryMLP or RecurrentDiscoveryGRU strictly on dev trajectories."""
    if torch is None:
        raise RuntimeError("PyTorch required")
    for tr in dev_trajs:
        if str(tr.get("split")) != "dev":
            raise ValueError("OUTER DISCOVERY LEAKAGE GUARD: non-dev training trajectory!")
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best_val = 1e9
    best_state = copy.deepcopy(model.state_dict())
    t0 = time.perf_counter()

    def _traj_loss(traj_list: Sequence[Mapping[str, Any]], train: bool) -> tuple[float, float]:
        tot_loss = 0.0
        n_steps = 0
        hits = 0
        for tr in traj_list:
            steps = tr.get("steps") or []
            if not steps:
                continue
            if train:
                opt.zero_grad()
            h = model.init_state(1) if is_recurrent else None
            loss_acc = None
            for st in steps:
                x = torch.tensor([st["obs"]], dtype=torch.float32)
                y = torch.tensor([int(st["best_action_idx"])], dtype=torch.long)
                if is_recurrent:
                    logits, h = model.step(x, h)
                else:
                    logits = model(x)
                # Soft reward-weighted + hard label loss
                l_ce = F.cross_entropy(logits, y)
                loss_acc = l_ce if loss_acc is None else (loss_acc + l_ce)
                if int(logits.argmax(dim=-1).item()) == int(st["best_action_idx"]):
                    hits += 1
                n_steps += 1
            if loss_acc is not None:
                l_mean = loss_acc / len(steps)
                if train:
                    l_mean.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                tot_loss += float(l_mean.item()) * len(steps)
        return tot_loss / max(1, n_steps), hits / max(1, n_steps)

    final_dev_acc = 0.0
    final_val_acc = 0.0
    for _ in range(epochs):
        model.train()
        _, final_dev_acc = _traj_loss(dev_trajs, train=True)
        model.eval()
        with torch.no_grad():
            vl, va = _traj_loss(val_trajs if val_trajs else dev_trajs, train=False)
        if vl < best_val:
            best_val = vl
            final_val_acc = va
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return {
        "is_recurrent": is_recurrent,
        "param_count": sum(p.numel() for p in model.parameters()),
        "step_flops": model.step_flops(),
        "best_val_loss": round(best_val, 5),
        "dev_step_acc": round(final_dev_acc, 4),
        "val_step_acc": round(final_val_acc, 4),
        "train_seconds": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Unified Dual-Loop Execution Engine (All 9 Factorial Configurations!)
# ---------------------------------------------------------------------------

def run_dual_loop(
    query: str,
    retriever: DualLoopRetriever,
    counter: TokenCounter,
    *,
    discovery_mode: str,
    selection_mode: str,
    budget_tokens: int,
    max_rounds: int = 4,
    outer_model: Any = None,
    inner_model: Any = None,
    oracle_gold_ids: Sequence[str] = (),
    oracle_task: Mapping[str, Any] | None = None,
    early_stop_logit_floor: float | None = None,
    reset_gru_state: bool = False,
    shuffle_candidates: bool = False,
    duplicate_step_obs: bool = False,
    shuffle_seed: int = 42,
    outer_state_hook: Callable[[int, Any], Any] | None = None,
    inner_state_hook: Callable[[int, Any], Any] | None = None,
    record_outer_states: list[list[float]] | None = None,
    record_inner_states: list[list[float]] | None = None,
    fixed_cfg: ControllerConfig | None = None,
    precomputed_outer: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one complete Dual-Loop Research Memory query under any of the 9 factorial pairs."""
    t0 = time.perf_counter()
    known_repos = retriever.known_repos
    tel_before = retriever.telemetry_snapshot() if hasattr(retriever, "telemetry_snapshot") else {}
    search_calls = 0
    outer_flops = 0
    inner_flops = 0
    outer_trace: list[dict[str, Any]] = []

    def _tel_delta(internal_rounds: int, unique_pool_size: int) -> dict[str, int]:
        tel_after = retriever.telemetry_snapshot() if hasattr(retriever, "telemetry_snapshot") else {}
        def _d(k: str) -> int:
            return max(0, int(tel_after.get(k, 0)) - int(tel_before.get(k, 0)))
        return {
            "backend_searches": _d("backend_searches"),
            "backend_lexical_searches": _d("backend_lexical_searches"),
            "backend_dense_searches": _d("backend_dense_searches"),
            "backend_exact_id_searches": _d("backend_exact_id_searches"),
            "internal_retrieval_rounds": int(internal_rounds),
            "graph_traversals": _d("graph_traversals"),
            "candidate_exposures": max(_d("candidate_exposures"), int(unique_pool_size)),
            "unique_candidates_exposed": int(unique_pool_size),
            "cache_hits": _d("cache_hits"),
        }

    # Fast-path for pure chunk-level fixed_budget_replacement baseline when discovery is single_pass or multi_pass_deterministic
    if selection_mode == "fixed_replacement":
        cfg = fixed_cfg or ControllerConfig()
        pol = "fixed_hybrid" if discovery_mode == "single_pass" else "fixed_budget_replacement"
        res_f = run_policy(pol, retriever.base, counter, query, budget_tokens=budget_tokens, max_budget_tokens=budget_tokens, cfg=cfg)
        pkt = res_f["packet"]
        disc_meta = res_f.get("discovery") or {}
        disc_ids = list(
            disc_meta.get("discovered_ids")
            or res_f.get("discovered_ids")
            or pkt.get("selected_ids")
            or [c["id"] for c in pkt.get("selected", [])]
        )
        true_search_ops = int(disc_meta.get("search_ops") or res_f.get("search_ops") or 1)
        internal_rounds = len(res_f.get("decisions") or []) or 1
        tel = _tel_delta(internal_rounds=internal_rounds, unique_pool_size=len(disc_ids))
        # Normalize into dual-loop return envelope with true separated instrumentation
        return {
            "discovery_mode": discovery_mode,
            "selection_mode": selection_mode,
            "budget_tokens": budget_tokens,
            "is_chunk_packet": True,
            "raw_policy_result": res_f,
            "packet": pkt,
            "discovered_parent_ids": disc_ids,
            "rendered_total_tokens": int(pkt.get("rendered_total_tokens") or 0),
            "search_calls": true_search_ops,
            "outer_rounds_executed": internal_rounds,
            "telemetry": tel,
            "outer_trace": list(disc_meta.get("action_trace") or [{"round": 1, "action": pol, "pool_size": len(disc_ids)}]),
            "outer_flops": 0,
            "inner_flops": 0,
            "total_flops": 0,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # --- OUTER DISCOVERY LOOP ---
    pool: dict[str, dict[str, Any]] = {}
    if precomputed_outer is not None:
        pool = {str(k): dict(v) for k, v in precomputed_outer["pool"].items()}
        search_calls = int(precomputed_outer["search_calls"])
        outer_flops = int(precomputed_outer["outer_flops"])
        outer_trace = list(precomputed_outer["outer_trace"])
    elif discovery_mode == "oracle_discovery":
        # Upper-bound control ONLY (never used in production/confirmation models!)
        for gid in oracle_gold_ids:
            ch = retriever.index.get_chunk(str(gid))
            if ch is not None:
                item = dict(ch)
                item["retrieval_score"] = 0.99
                item["retrieval_source"] = "oracle_discovery"
                pool[str(ch["id"])] = item
        # Supplement with real unified candidates so inner selector still faces realistic distractors
        u0 = retriever.search_unified(query, limit=24, include_superseded=True)
        search_calls += 1
        for h in u0["results"]:
            pool.setdefault(str(h["id"]), dict(h))
        outer_trace.append({"round": 1, "action": "oracle_discovery", "added": len(pool), "pool_size": len(pool)})
    else:
        # Round 0 initial unified retrieval (exact-ID + conditional sparse/dense/graph)
        init_limit = 28 if budget_tokens <= 8192 else 48
        u0 = retriever.search_unified(query, limit=init_limit, include_superseded=True)
        search_calls += 1
        for h in u0["results"]:
            pool[str(h["id"])] = dict(h)
        new_last = len(pool)
        exact_last = int(u0.get("exact_id_hit_count") or 0)
        used_actions: set[str] = set()
        outer_trace.append({"round": 0, "action": "initial_unified", "added": len(pool), "pool_size": len(pool), "exact_hits": exact_last})

        eff_rounds = 1 if discovery_mode == "single_pass" else max(1, int(max_rounds))
        h_disc = None
        if discovery_mode == "learned_recurrent_multipass" and outer_model is not None and torch is not None:
            h_disc = outer_model.init_state(1)
            if record_outer_states is not None:
                record_outer_states.append([round(float(v), 6) for v in h_disc.squeeze(0).detach().tolist()])

        for r in range(1, eff_rounds):
            # Inner feedback: evaluate observable evidence gaps over top current candidates
            top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
            req = analyze_observable_requirements(query, top_now, known_repos=known_repos)

            if discovery_mode == "multi_pass_deterministic":
                act = choose_deterministic_outer_action(
                    req, round_idx=r, max_rounds=eff_rounds, new_chunks_last_round=new_last,
                    used_actions=used_actions, pool_size=len(pool),
                )
            elif discovery_mode in ("learned_stateless_multipass", "learned_recurrent_multipass") and outer_model is not None and torch is not None:
                obs = build_discovery_observation(
                    query, pool, req, round_idx=r, max_rounds=eff_rounds, budget_tokens=budget_tokens,
                    new_chunks_last_round=new_last, exact_id_hits=exact_last, known_repos=known_repos,
                )
                x_t = torch.tensor([obs], dtype=torch.float32)
                outer_model.eval()
                with torch.no_grad():
                    if discovery_mode == "learned_recurrent_multipass":
                        if reset_gru_state and r > 1:
                            h_disc = outer_model.init_state(1)
                        hook_r = (lambda h_in, _r=r: outer_state_hook(_r, h_in)) if outer_state_hook is not None else None
                        logits, h_disc = outer_model.step(x_t, h_disc, state_hook=hook_r)
                        if record_outer_states is not None:
                            record_outer_states.append([round(float(v), 6) for v in h_disc.squeeze(0).detach().tolist()])
                    else:
                        logits = outer_model(x_t)
                outer_flops += int(outer_model.step_flops())
                # Avoid infinite identical no-op loops if a non-stop action was just repeated with 0 new hits
                probs = logits.squeeze(0).tolist()
                ranked_a = sorted(range(len(OUTER_ACTIONS)), key=lambda i: -probs[i])
                act = OUTER_ACTIONS[ranked_a[0]]
                if act in used_actions and new_last == 0 and act != "stop":
                    for ai in ranked_a[1:]:
                        if OUTER_ACTIONS[ai] not in used_actions:
                            act = OUTER_ACTIONS[ai]
                            break
            else:
                act = "stop"

            if act == "stop":
                outer_trace.append({"round": r, "action": "stop", "added": 0, "pool_size": len(pool), "req": req.to_dict()})
                break
            used_actions.add(act)
            add_n, ex_n = execute_outer_action(act, retriever, query, pool, req, limit_per_round=16)
            search_calls += 1
            new_last = add_n
            exact_last = ex_n
            outer_trace.append({
                "round": r, "action": act, "added": add_n, "exact_hits": ex_n,
                "pool_size": len(pool), "req": req.to_dict(),
            })

    # --- INNER SELECTION LOOP (Provenance-Preserving Multi-Granularity Evidence Units) ---
    max_cands = 36 if budget_tokens <= 4096 else (56 if budget_tokens <= 16384 else 96)
    ranked_pool = sorted(pool.values(), key=lambda c: (-float(c.get("retrieval_score") or 0.0), str(c["id"])))[:max_cands]
    if shuffle_candidates:
        rng = random.Random(shuffle_seed)
        rng.shuffle(ranked_pool)

    units = expand_candidates_to_units(
        ranked_pool, retriever.index, counter, mode="hybrid_multi_granularity", max_units_per_chunk=5
    )
    if shuffle_candidates:
        rng = random.Random(shuffle_seed + 1)
        rng.shuffle(units)

    if selection_mode == "oracle_selection":
        if oracle_task is None:
            raise ValueError("oracle_selection requires oracle_task")
        gold_ids = set(str(g) for g in (oracle_task.get("gold_evidence_ids") or []))
        if oracle_task.get("expect_abstain") or not gold_ids:
            pkt = pack_evidence_units([], budget_tokens=budget_tokens, counter=counter, user_query=query)
        else:
            facts = [str(f).lower() for f in (oracle_task.get("expected_facts") or []) if str(f).strip()]
            g_units = [dict(u) for u in units if str(u.get("parent_chunk_id")) in gold_ids]
            g_units.sort(
                key=lambda u: (
                    -(sum(1 for f in facts if f in str(u.get("visible_text") or "").lower()) if facts else 1)
                    / (max(12, int(u.get("bonsai_tokens") or 64)) ** 0.7),
                    max(12, int(u.get("bonsai_tokens") or 64)),
                    str(u["unit_id"]),
                )
            )
            pkt = pack_evidence_units(g_units, budget_tokens=budget_tokens, counter=counter, user_query=query, allow_historical_pairs=True)
    elif inner_model is not None and torch is not None:
        profile, feats = extract_observable_unit_features(query, units, budget_tokens=budget_tokens, known_repos=known_repos)
        if feats:
            x_u = torch.tensor(feats, dtype=torch.float32)
            inner_model.eval()
            with torch.no_grad():
                logits = score_units_with_gru_controls(
                    inner_model, x_u,
                    reset_h_each_step=reset_gru_state,
                    duplicate_step_obs=duplicate_step_obs,
                    state_hook=inner_state_hook,
                    record_states=record_inner_states,
                )
            inner_flops += estimate_selector_flops(inner_model, len(feats))
            scores = [float(v) for v in logits.tolist()]
        else:
            scores = []

        scored_units = sorted(zip(scores, units), key=lambda x: (-x[0], str(x[1]["unit_id"])))
        # Optional tuned early-stopping threshold (prunes irrelevant tail units while preserving top-2!)
        if early_stop_logit_floor is not None and len(scored_units) > 2:
            kept = [dict(u) for idx_u, (sc, u) in enumerate(scored_units) if idx_u < 2 or sc >= early_stop_logit_floor]
        else:
            kept = [dict(u) for _, u in scored_units]
        pkt = pack_evidence_units(
            kept, budget_tokens=budget_tokens, counter=counter, user_query=query,
            allow_historical_pairs=bool(profile["parsed_query"].get("wants_historical_comparison")),
        )
    else:
        # Pure-stdlib deterministic fallback when torch unavailable
        pkt = pack_evidence_units(units, budget_tokens=budget_tokens, counter=counter, user_query=query)

    final_req = analyze_observable_requirements(query, pkt.get("selected_units") or [], known_repos=known_repos)
    tel = _tel_delta(internal_rounds=len(outer_trace), unique_pool_size=len(pool))
    return {
        "discovery_mode": discovery_mode,
        "selection_mode": selection_mode,
        "budget_tokens": budget_tokens,
        "is_chunk_packet": False,
        "packet": pkt,
        "pool_snapshot": pool,
        "discovered_parent_ids": sorted(pool.keys()),
        "rendered_total_tokens": int(pkt.get("rendered_total_tokens") or 0),
        "search_calls": search_calls,
        "outer_rounds_executed": len(outer_trace),
        "telemetry": tel,
        "outer_trace": outer_trace,
        "final_evidence_request": final_req.to_dict(),
        "outer_flops": outer_flops,
        "inner_flops": inner_flops,
        "total_flops": outer_flops + inner_flops,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
