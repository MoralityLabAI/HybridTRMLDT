"""PTL-04B Sections 2 & 3: Recurrent Research-Memory Selector, Matched Baselines & Counterfactual Training.

Implements CPU-trainable small controllers (100K-5M parameters) with graceful pure-stdlib
fallback when PyTorch is unavailable (keeping torch-free/numpy-free CI green):

  1. ``RecurrentEvidenceSelector`` — shared-weight TRM / looped-transformer controller with
     six explicitly factored representations (``h_query``, ``h_cands``, ``h_mem``, ``h_req``,
     ``h_conf``, ``h_budget``) iterated over ``K in {1, 2, 4, 8, 16}`` recurrences, with
     hookable mechanistic intervention sites and optional cross-turn persistent state.
  2. ``FeedforwardSelector`` — parameter-matched single-pass (K=1) feedforward selector.
  3. ``ComputeMatchedFeedforwardSelector`` — compute-matched unshared deep feedforward control
     (identical FLOPs to K=4 recurrence, testing weight-sharing vs raw compute).
  4. ``GRUEvidenceSelector`` — parameter-matched GRU recurrent controller.
  5. ``PocketGoblinRouterBaseline`` — adapter wrapping existing ``MCP.mcp03`` lexical router.
  6. ``evaluate_candidate_constrained_oracle`` vs ``evaluate_unrestricted_oracle`` — strictly
     offline headroom diagnostics separating discovery bottleneck from selection/granularity.

Zero oracle leakage invariant:
  ``extract_observable_episode`` observes ONLY query, retrieved candidate metadata/text,
  current working-memory state, and token budget — NEVER gold chunk IDs or labels.
  ``train_selector_model`` rejects any training example whose split != ``"dev"``.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - stdlib-only CI fallback
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .controller import (
    RETENTION_MANDATORY,
    RETENTION_PROTECTED,
    RETENTION_REPLACEABLE,
    pack_context_packet_v2,
)
from .identifier_retrieval import classify_query_profile, conditional_fused_search, LearnedRetrievalGate
from .policies import ControllerConfig, diagnose_query_gaps, parse_observable_query, run_policy
from .retrieval import HybridRetriever
from .store import ResearchIndex
from .tokenizer import TokenCounter

CONTROLLER_ACTIONS: tuple[str, ...] = (
    "retrieve",
    "retain",
    "replace",
    "refine",
    "stop",
    "abstain",
)
ACTION_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(CONTROLLER_ACTIONS)}

D_QUERY_OBS = 20
D_CAND_OBS = 24
D_GAP_OBS = 14
MAX_CANDIDATES = 48

_NUM_RE_STR = r"(?<![A-Za-z0-9_-])[-+]?\d+(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_-])"


# ---------------------------------------------------------------------------
# Strictly Observable Feature Extraction (Pure Python, Zero Oracle Leakage!)
# ---------------------------------------------------------------------------

def extract_observable_episode(
    query: str,
    candidates: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    index: ResearchIndex,
    known_repos: Sequence[str] = (),
    current_mem_ids: Sequence[str] = (),
    max_candidates: int = MAX_CANDIDATES,
) -> dict[str, Any]:
    """Extract strictly observable numeric features for query, candidates, and memory gaps."""
    import re

    prof = classify_query_profile(query, known_repos=known_repos)
    parsed = prof["parsed_query"]
    cands = [dict(c) for c in candidates[:max_candidates]]
    mem_set = set(current_mem_ids)
    cur_mem_chunks = [c for c in cands if str(c["id"]) in mem_set]
    gaps = diagnose_query_gaps(parsed, cur_mem_chunks, index)

    syms = list(parsed["symbols"])
    n_syms = max(1, len(syms))
    terms = list(parsed["terms"])
    n_terms = max(1, len(terms))
    file_paths = list(parsed["file_paths"])
    named_repos_low = {r.lower() for r in parsed["named_repos"]}
    rev_gap_set = set(gaps["revision_gap_ids"])
    ce_gap_set = set(gaps["counterevidence_gap_ids"])
    dep_gap_set = set(gaps["dependency_gap_ids"])

    # Precompute already-covered terms/symbols/shas in working memory
    mem_shas = {str(c.get("content_sha256") or c["id"]) for c in cur_mem_chunks}
    mem_sources = {(str(c.get("repo") or ""), str(c.get("source") or "")) for c in cur_mem_chunks}
    mem_joined = "\n".join(
        f"{c.get('repo','')} {c.get('source','')} {c.get('text','')}".lower() for c in cur_mem_chunks
    )
    mem_toks = sum(int(c.get("bonsai_tokens") or 128) + 42 for c in cur_mem_chunks)
    rem_frac = max(0.0, min(1.0, (budget_tokens - mem_toks) / max(1.0, float(budget_tokens))))

    max_ret = max((float(c.get("retrieval_score") or 0.0) for c in cands), default=1.0)
    if max_ret <= 0:
        max_ret = 1.0

    # Query 20-d observable vector
    top1_sc = float(cands[0].get("retrieval_score") or 0.0) / max_ret if cands else 0.0
    src_counts = {ch: 0 for ch in ("lexical", "bm25", "char_ngram", "dense", "graph")}
    for c in cands[:12]:
        rs = str(c.get("retrieval_source") or "")
        for k in src_counts:
            if k in rs:
                src_counts[k] += 1
    q_vec = list(prof["feature_vector"]) + [
        min(1.0, math.log2(max(256, budget_tokens) / 256.0) / 7.0),
        rem_frac,
        min(1.0, len(cands) / float(max_candidates)),
        top1_sc,
        min(1.0, (src_counts["lexical"] + src_counts["bm25"]) / 12.0),
        min(1.0, src_counts["char_ngram"] / 12.0),
        min(1.0, src_counts["dense"] / 12.0),
        float(gaps["distinctive_symbol_miss_ratio"]),
    ]

    # Memory / gap 14-d observable state vector
    gap_vec = [
        min(1.0, mem_toks / max(1.0, float(budget_tokens))),
        rem_frac,
        min(1.0, len(gaps["missing_symbols"]) / n_syms),
        min(1.0, len(gaps["missing_repos"]) / max(1, len(parsed["named_repos"]))),
        min(1.0, len(gaps["missing_files"]) / max(1, len(file_paths))),
        1.0 if gaps["missing_measurement"] else 0.0,
        min(1.0, len(rev_gap_set) / 4.0),
        min(1.0, len(ce_gap_set) / 4.0),
        min(1.0, len(dep_gap_set) / 6.0),
        float(gaps["redundancy_ratio"]),
        float(gaps["evidence_sufficiency_score"]),
        float(gaps["distinctive_symbol_miss_ratio"]),
        min(1.0, len(cur_mem_chunks) / 24.0),
        1.0 if gaps["has_observable_gap"] else 0.0,
    ]

    # Per-candidate 24-d observable feature matrix
    cand_vecs: list[list[float]] = []
    num_re = re.compile(_NUM_RE_STR)
    for rank_idx, c in enumerate(cands):
        cid = str(c["id"])
        bl = f"{c.get('repo','')} {c.get('source','')} {c.get('revision','')} {c.get('section','')}\n{c.get('text','')}".lower()
        rsrc = str(c.get("retrieval_source") or "")
        atype = str(c.get("artifact_type") or "other")
        toks = max(16, int(c.get("bonsai_tokens") or 160))
        ret_norm = float(c.get("retrieval_score") or 0.0) / max_ret
        inv_rank = 1.0 / (1.0 + rank_idx * 0.25)

        sym_hits = sum(1 for s in syms if s.lower() in bl) / n_syms if syms else 0.0
        new_sym_hits = sum(1 for s in gaps["missing_symbols"] if s.lower() in bl) / n_syms if syms else 0.0
        term_hits = sum(1 for t in terms if t in bl) / n_terms
        new_term_hits = sum(1 for t in terms if t in bl and t not in mem_joined) / n_terms
        src_low = str(c.get("source") or "").lower()
        file_hit = 1.0 if any(fp.lower().lstrip("./") in src_low for fp in file_paths) else 0.0
        repo_hit = 1.0 if str(c.get("repo") or "").lower() in named_repos_low else 0.0
        has_num = 1.0 if num_re.search(str(c.get("text") or "")) else 0.0

        csha = str(c.get("content_sha256") or cid)
        dup_sha = 1.0 if (csha in mem_shas and cid not in mem_set) else 0.0
        dup_src = 1.0 if ((str(c.get("repo") or ""), str(c.get("source") or "")) in mem_sources and cid not in mem_set) else 0.0

        cand_vecs.append([
            ret_norm,
            inv_rank,
            1.0 if ("bm25" in rsrc or "lexical" in rsrc) else 0.0,
            1.0 if "char_ngram" in rsrc else 0.0,
            1.0 if "dense" in rsrc else 0.0,
            1.0 if "graph" in rsrc else 0.0,
            sym_hits,
            new_sym_hits,
            term_hits,
            new_term_hits,
            file_hit,
            repo_hit,
            has_num,
            1.0 if c.get("is_superseded") else 0.0,
            1.0 if cid in rev_gap_set else 0.0,
            1.0 if cid in ce_gap_set else 0.0,
            1.0 if cid in dep_gap_set else 0.0,
            1.0 if c.get("injection_flags") else 0.0,
            1.0 if atype in ("proof", "receipt", "negative_result") else 0.0,
            1.0 if atype in ("paper", "report") else 0.0,
            min(1.0, math.log1p(toks) / 9.0),
            min(1.5, toks / max(64.0, float(budget_tokens))),
            max(dup_sha, 0.5 * dup_src),
            1.0 if cid in mem_set else 0.0,
        ])

    return {
        "query_vec": q_vec,
        "gap_vec": gap_vec,
        "cand_vecs": cand_vecs,
        "candidates": cands,
        "candidate_ids": [str(c["id"]) for c in cands],
        "profile": prof,
        "gaps": gaps,
    }


# ---------------------------------------------------------------------------
# Candidate-Constrained Oracle vs Unrestricted Oracle (Strictly Offline!)
# ---------------------------------------------------------------------------

def evaluate_candidate_constrained_oracle(
    task: Mapping[str, Any],
    candidates: Sequence[Mapping[str, Any]],
    *,
    budget_tokens: int,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Offline headroom strictly reachable from ``candidates`` within ``budget_tokens``."""
    gold_ids = list(task.get("gold_evidence_ids") or [])
    gold_set = set(gold_ids)
    if task.get("expect_abstain") or not gold_set:
        return {
            "oracle_type": "candidate_constrained",
            "gold_in_pool": 0,
            "gold_packed": 0,
            "gold_recall": None,
            "complete_recovery": None,
            "rendered_tokens": counter.count(str(task.get("query") or "")) + 80,
        }
    in_pool = [dict(c) for c in candidates if str(c["id"]) in gold_set]
    # Pack smallest gold chunks first to maximize recall within strict rendered budget
    in_pool.sort(key=lambda c: (int(c.get("bonsai_tokens") or 128), str(c["id"])))
    pkt = pack_context_packet_v2(
        in_pool,
        budget_tokens=budget_tokens,
        counter=counter,
        user_query=str(task.get("query") or ""),
        allow_historical_pairs=True,
    )
    packed_gold = set(pkt["selected_ids"]) & gold_set
    return {
        "oracle_type": "candidate_constrained",
        "gold_total": len(gold_set),
        "gold_in_pool": len({str(c["id"]) for c in in_pool}),
        "gold_packed": len(packed_gold),
        "discovery_ceiling": round(len({str(c["id"]) for c in in_pool}) / len(gold_set), 4),
        "gold_recall": round(len(packed_gold) / len(gold_set), 4),
        "complete_recovery": 1.0 if packed_gold == gold_set else 0.0,
        "rendered_tokens": int(pkt["rendered_total_tokens"]),
    }


def evaluate_unrestricted_oracle(
    task: Mapping[str, Any],
    index: ResearchIndex,
    *,
    budget_tokens: int,
    counter: TokenCounter,
) -> dict[str, Any]:
    """Offline theoretical headroom pulling gold chunks directly from SQLite within ``budget_tokens``."""
    gold_ids = list(task.get("gold_evidence_ids") or [])
    gold_set = set(gold_ids)
    if task.get("expect_abstain") or not gold_set:
        return {
            "oracle_type": "unrestricted",
            "gold_packed": 0,
            "gold_recall": None,
            "complete_recovery": None,
            "rendered_tokens": counter.count(str(task.get("query") or "")) + 80,
        }
    gmap = index.get_chunks(gold_ids)
    gchunks = sorted(gmap.values(), key=lambda c: (int(c.get("bonsai_tokens") or 128), str(c["id"])))
    pkt = pack_context_packet_v2(
        gchunks,
        budget_tokens=budget_tokens,
        counter=counter,
        user_query=str(task.get("query") or ""),
        allow_historical_pairs=True,
    )
    packed_gold = set(pkt["selected_ids"]) & gold_set
    return {
        "oracle_type": "unrestricted",
        "gold_total": len(gold_set),
        "gold_packed": len(packed_gold),
        "gold_recall": round(len(packed_gold) / len(gold_set), 4),
        "complete_recovery": 1.0 if packed_gold == gold_set else 0.0,
        "rendered_tokens": int(pkt["rendered_total_tokens"]),
        "granularity_blocked": len(packed_gold) < len(gold_set),
    }


# ---------------------------------------------------------------------------
# Existing PocketGoblin Router Baseline (MCP.mcp03)
# ---------------------------------------------------------------------------

def score_candidates_pocketgoblin(query: str, candidates: Sequence[Mapping[str, Any]]) -> list[float]:
    """Deterministic PocketGoblin lexical router baseline (reusing MCP.mcp03.agent.salient_terms)."""
    try:
        from MCP.mcp03.agent import salient_terms

        terms = [t.lower() for t in salient_terms(query, limit=24)]
    except Exception:
        import re

        terms = list(dict.fromkeys(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", query.lower())))[:24]
    scores: list[float] = []
    for c in candidates:
        hay = f"{c.get('repo','')} {c.get('source','')} {c.get('section','')}\n{c.get('text','')}".lower()
        hits = sum(1 for t in terms if t in hay) / max(1, len(terms))
        base = float(c.get("retrieval_score") or 0.0)
        toks = max(32, int(c.get("bonsai_tokens") or 160))
        scores.append(round((hits * 1.2 + min(1.0, base * 10.0) * 0.4) / ((toks / 256.0) ** 0.3), 6))
    return scores


# ---------------------------------------------------------------------------
# PyTorch CPU-Trainable Controllers (100K-5M Params, Matched Controls)
# ---------------------------------------------------------------------------

if torch is not None and nn is not None:

    class _SharedFactoredLoopBlock(nn.Module):
        """One shared-weight TRM/looped-transformer recurrence updating 4 latent slots + candidate states."""

        def __init__(self, d_slot: int = 64, n_heads: int = 4):
            super().__init__()
            self.d_slot = d_slot
            self.d_state = d_slot * 4
            # Cross-attention: 4 slots attend over candidate memory representations
            self.slot_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.slot_ln1 = nn.LayerNorm(d_slot)
            # Slot-to-slot self-interaction across [h_mem, h_req, h_conf, h_budget, h_query]
            self.self_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.slot_ln2 = nn.LayerNorm(d_slot)
            # Shared slot FFN + residual update gate
            self.slot_ffn = nn.Sequential(
                nn.Linear(d_slot, d_slot * 3),
                nn.SiLU(),
                nn.Linear(d_slot * 3, d_slot),
            )
            self.slot_gate = nn.Linear(d_slot * 2, d_slot)
            self.slot_ln3 = nn.LayerNorm(d_slot)

            # Candidate refinement conditioned on current [h_query, h_mem, h_req, h_budget]
            self.cand_ctx_proj = nn.Linear(d_slot * 4, d_slot)
            self.cand_ffn = nn.Sequential(
                nn.Linear(d_slot * 2, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
            )
            self.cand_ln = nn.LayerNorm(d_slot)
            self.cand_score_head = nn.Linear(d_slot * 2, 1)

        def forward(
            self,
            h_query: torch.Tensor,      # [B, d]
            h_cands: torch.Tensor,      # [B, M, d]
            h_mem: torch.Tensor,        # [B, d]
            h_req: torch.Tensor,        # [B, d]
            h_conf: torch.Tensor,       # [B, d]
            h_budget: torch.Tensor,     # [B, d]
            cand_mask: torch.Tensor,    # [B, M] bool (True = valid)
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            # Stack the 4 dynamic slots [B, 4, d]
            slots = torch.stack([h_mem, h_req, h_conf, h_budget], dim=1)
            key_pad = ~cand_mask
            # Avoid all-masked NaN rows
            safe_key_pad = key_pad.clone()
            all_pad = safe_key_pad.all(dim=1)
            if all_pad.any():
                safe_key_pad[all_pad, 0] = False

            attn_out, _ = self.slot_attn(slots, h_cands, h_cands, key_padding_mask=safe_key_pad, need_weights=False)
            slots_1 = self.slot_ln1(slots + attn_out)

            # Couple dynamic slots with fixed query representation
            q_and_slots = torch.cat([h_query.unsqueeze(1), slots_1], dim=1)  # [B, 5, d]
            sa_out, _ = self.self_attn(q_and_slots, q_and_slots, q_and_slots, need_weights=False)
            slots_2 = self.slot_ln2(slots_1 + sa_out[:, 1:, :])

            ffn_delta = self.slot_ffn(slots_2)
            gate = torch.sigmoid(self.slot_gate(torch.cat([slots, slots_2], dim=-1)))
            new_slots = self.slot_ln3(slots + gate * ffn_delta)

            new_mem = new_slots[:, 0, :]
            new_req = new_slots[:, 1, :]
            new_conf = new_slots[:, 2, :]
            new_budget = new_slots[:, 3, :]

            # Refine candidate states conditioned on updated [h_query, new_mem, new_req, new_budget]
            ctx = self.cand_ctx_proj(torch.cat([h_query, new_mem, new_req, new_budget], dim=-1))  # [B, d]
            ctx_exp = ctx.unsqueeze(1).expand_as(h_cands)
            c_delta = self.cand_ffn(torch.cat([h_cands, ctx_exp], dim=-1))
            new_cands = self.cand_ln(h_cands + 0.5 * c_delta)

            # Candidate marginal utility logits
            cand_logits = self.cand_score_head(torch.cat([new_cands, ctx_exp], dim=-1)).squeeze(-1)
            cand_logits = cand_logits.masked_fill(~cand_mask, -1e4)

            return new_cands, new_mem, new_req, new_conf, new_budget, cand_logits


    class RecurrentEvidenceSelector(nn.Module):
        """Shared-weight TRM/Looped-Transformer Research-Memory Controller (~215K params).

        Maintains 6 explicitly factored representations:
          ``h_query``, ``h_cands``, ``h_mem``, ``h_req``, ``h_conf``, ``h_budget``
        and iterates one shared transition block for ``n_loops in {1, 2, 4, 8, 16}``.
        """

        def __init__(self, d_slot: int = 64, n_heads: int = 4, default_loops: int = 4):
            super().__init__()
            self.arch_name = "recurrent_trm_selector"
            self.d_slot = d_slot
            self.default_loops = default_loops

            self.query_enc = nn.Sequential(
                nn.Linear(D_QUERY_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.cand_enc = nn.Sequential(
                nn.Linear(D_CAND_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.gap_to_slots = nn.Sequential(
                nn.Linear(D_GAP_OBS + D_QUERY_OBS, d_slot * 4),
                nn.SiLU(),
                nn.Linear(d_slot * 4, d_slot * 4),
            )
            # Persistent cross-turn carry gate (subordinate to current query & evidence!)
            self.persist_gate = nn.Linear(d_slot * 2, d_slot)

            # ONE shared-weight transition core iterated K times!
            self.shared_loop = _SharedFactoredLoopBlock(d_slot=d_slot, n_heads=n_heads)

            # Action & stopping readouts from factored slots
            self.action_head = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, len(CONTROLLER_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_slot * 2, 1)  # reads [h_conf, h_budget]

        def forward(
            self,
            q_vec: torch.Tensor,          # [B, D_QUERY_OBS]
            gap_vec: torch.Tensor,        # [B, D_GAP_OBS]
            cand_vecs: torch.Tensor,      # [B, M, D_CAND_OBS]
            cand_mask: torch.Tensor,      # [B, M] bool
            *,
            n_loops: int | None = None,
            prev_state: dict[str, torch.Tensor] | None = None,
            record_states: bool = False,
            intervention_fn: Callable[[int, dict[str, torch.Tensor]], dict[str, torch.Tensor]] | None = None,
        ) -> dict[str, Any]:
            k_loops = int(n_loops or self.default_loops)
            h_query = self.query_enc(q_vec)
            h_cands = self.cand_enc(cand_vecs)

            init_slots = self.gap_to_slots(torch.cat([gap_vec, q_vec], dim=-1))
            h_mem, h_req, h_conf, h_budget = init_slots.chunk(4, dim=-1)

            # Optional persistent cross-turn state carry (explicitly gated by current query/evidence!)
            if prev_state is not None:
                def _blend(cur: torch.Tensor, key: str) -> torch.Tensor:
                    if key not in prev_state or prev_state[key] is None:
                        return cur
                    pr = prev_state[key].to(cur.device, cur.dtype)
                    g = torch.sigmoid(self.persist_gate(torch.cat([cur, pr], dim=-1))) * 0.5
                    return cur + g * (pr - cur)

                h_mem = _blend(h_mem, "h_mem")
                h_req = _blend(h_req, "h_req")
                h_conf = _blend(h_conf, "h_conf")
                h_budget = _blend(h_budget, "h_budget")

            trace: list[dict[str, Any]] = []
            cand_logits_per_loop: list[torch.Tensor] = []
            action_logits_per_loop: list[torch.Tensor] = []
            stop_probs_per_loop: list[torch.Tensor] = []

            for t in range(k_loops):
                if intervention_fn is not None:
                    slot_dict = {
                        "h_query": h_query,
                        "h_cands": h_cands,
                        "h_mem": h_mem,
                        "h_req": h_req,
                        "h_conf": h_conf,
                        "h_budget": h_budget,
                    }
                    patched = intervention_fn(t, slot_dict)
                    h_query = patched["h_query"]
                    h_cands = patched["h_cands"]
                    h_mem = patched["h_mem"]
                    h_req = patched["h_req"]
                    h_conf = patched["h_conf"]
                    h_budget = patched["h_budget"]

                h_cands, h_mem, h_req, h_conf, h_budget, cand_logits = self.shared_loop(
                    h_query, h_cands, h_mem, h_req, h_conf, h_budget, cand_mask
                )
                act_logits = self.action_head(torch.cat([h_mem, h_req, h_conf, h_budget], dim=-1))
                stop_prob = torch.sigmoid(self.stop_head(torch.cat([h_conf, h_budget], dim=-1))).squeeze(-1)

                cand_logits_per_loop.append(cand_logits)
                action_logits_per_loop.append(act_logits)
                stop_probs_per_loop.append(stop_prob)

                if record_states:
                    trace.append({
                        "loop": t + 1,
                        "h_mem": h_mem.detach().clone(),
                        "h_req": h_req.detach().clone(),
                        "h_conf": h_conf.detach().clone(),
                        "h_budget": h_budget.detach().clone(),
                        "cand_logits": cand_logits.detach().clone(),
                        "action_logits": act_logits.detach().clone(),
                        "stop_prob": stop_prob.detach().clone(),
                    })

            return {
                "cand_logits": cand_logits_per_loop[-1],
                "action_logits": action_logits_per_loop[-1],
                "stop_prob": stop_probs_per_loop[-1],
                "cand_logits_per_loop": cand_logits_per_loop,
                "action_logits_per_loop": action_logits_per_loop,
                "stop_probs_per_loop": stop_probs_per_loop,
                "final_state": {
                    "h_mem": h_mem.detach(),
                    "h_req": h_req.detach(),
                    "h_conf": h_conf.detach(),
                    "h_budget": h_budget.detach(),
                },
                "trace": trace,
            }


    class FeedforwardSelector(nn.Module):
        """Parameter-matched single-pass (K=1) feedforward selector (~215K params)."""

        def __init__(self, d_slot: int = 80, n_heads: int = 4):
            super().__init__()
            self.arch_name = "feedforward_param_matched"
            self.d_slot = d_slot
            self.query_enc = nn.Sequential(
                nn.Linear(D_QUERY_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.cand_enc = nn.Sequential(
                nn.Linear(D_CAND_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.gap_enc = nn.Sequential(
                nn.Linear(D_GAP_OBS + D_QUERY_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot * 2),
                nn.LayerNorm(d_slot * 2),
            )
            self.cross_attn = nn.MultiheadAttention(d_slot, n_heads, batch_first=True)
            self.cand_mlp = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 3),
                nn.SiLU(),
                nn.Linear(d_slot * 3, d_slot),
                nn.LayerNorm(d_slot),
                nn.SiLU(),
                nn.Linear(d_slot, 1),
            )
            self.action_head = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, len(CONTROLLER_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_slot * 4, 1)

        def forward(
            self,
            q_vec: torch.Tensor,
            gap_vec: torch.Tensor,
            cand_vecs: torch.Tensor,
            cand_mask: torch.Tensor,
            *,
            n_loops: int | None = None,
            prev_state: dict[str, torch.Tensor] | None = None,
            record_states: bool = False,
            intervention_fn: Any = None,
        ) -> dict[str, Any]:
            hq = self.query_enc(q_vec)
            hc = self.cand_enc(cand_vecs)
            hg = self.gap_enc(torch.cat([gap_vec, q_vec], dim=-1))  # [B, 2*d]
            safe_pad = (~cand_mask).clone()
            all_pad = safe_pad.all(dim=1)
            if all_pad.any():
                safe_pad[all_pad, 0] = False
            pooled, _ = self.cross_attn(hq.unsqueeze(1), hc, hc, key_padding_mask=safe_pad, need_weights=False)
            pooled = pooled.squeeze(1)
            glob = torch.cat([hq, pooled, hg], dim=-1)  # [B, 4*d]
            c_in = torch.cat([hc, hq.unsqueeze(1).expand_as(hc), hg.unsqueeze(1).expand(-1, hc.size(1), -1)], dim=-1)
            cand_logits = self.cand_mlp(c_in).squeeze(-1).masked_fill(~cand_mask, -1e4)
            act_logits = self.action_head(glob)
            stop_prob = torch.sigmoid(self.stop_head(glob)).squeeze(-1)
            return {
                "cand_logits": cand_logits,
                "action_logits": act_logits,
                "stop_prob": stop_prob,
                "cand_logits_per_loop": [cand_logits],
                "action_logits_per_loop": [act_logits],
                "stop_probs_per_loop": [stop_prob],
                "final_state": {},
                "trace": [],
            }


    class ComputeMatchedFeedforwardSelector(nn.Module):
        """Compute-matched non-recurrent control: 4 UNSHARED loop blocks (identical FLOPs to K=4 recurrence)."""

        def __init__(self, d_slot: int = 64, n_heads: int = 4, n_layers: int = 4):
            super().__init__()
            self.arch_name = "feedforward_compute_matched"
            self.d_slot = d_slot
            self.n_layers = n_layers
            self.query_enc = nn.Sequential(
                nn.Linear(D_QUERY_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.cand_enc = nn.Sequential(
                nn.Linear(D_CAND_OBS, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, d_slot),
                nn.LayerNorm(d_slot),
            )
            self.gap_to_slots = nn.Sequential(
                nn.Linear(D_GAP_OBS + D_QUERY_OBS, d_slot * 4),
                nn.SiLU(),
                nn.Linear(d_slot * 4, d_slot * 4),
            )
            # Independent unshared blocks -> same FLOPs as K=4 recurrence, NO weight tying!
            self.layers = nn.ModuleList([_SharedFactoredLoopBlock(d_slot=d_slot, n_heads=n_heads) for _ in range(n_layers)])
            self.action_head = nn.Sequential(
                nn.Linear(d_slot * 4, d_slot * 2),
                nn.SiLU(),
                nn.Linear(d_slot * 2, len(CONTROLLER_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_slot * 2, 1)

        def forward(
            self,
            q_vec: torch.Tensor,
            gap_vec: torch.Tensor,
            cand_vecs: torch.Tensor,
            cand_mask: torch.Tensor,
            *,
            n_loops: int | None = None,
            prev_state: dict[str, torch.Tensor] | None = None,
            record_states: bool = False,
            intervention_fn: Any = None,
        ) -> dict[str, Any]:
            h_query = self.query_enc(q_vec)
            h_cands = self.cand_enc(cand_vecs)
            h_mem, h_req, h_conf, h_budget = self.gap_to_slots(torch.cat([gap_vec, q_vec], dim=-1)).chunk(4, dim=-1)
            cand_logits_list: list[torch.Tensor] = []
            act_logits_list: list[torch.Tensor] = []
            stop_list: list[torch.Tensor] = []
            for blk in self.layers:
                h_cands, h_mem, h_req, h_conf, h_budget, cl = blk(
                    h_query, h_cands, h_mem, h_req, h_conf, h_budget, cand_mask
                )
                al = self.action_head(torch.cat([h_mem, h_req, h_conf, h_budget], dim=-1))
                sp = torch.sigmoid(self.stop_head(torch.cat([h_conf, h_budget], dim=-1))).squeeze(-1)
                cand_logits_list.append(cl)
                act_logits_list.append(al)
                stop_list.append(sp)
            return {
                "cand_logits": cand_logits_list[-1],
                "action_logits": act_logits_list[-1],
                "stop_prob": stop_list[-1],
                "cand_logits_per_loop": cand_logits_list,
                "action_logits_per_loop": act_logits_list,
                "stop_probs_per_loop": stop_list,
                "final_state": {},
                "trace": [],
            }


    class GRUEvidenceSelector(nn.Module):
        """Parameter-matched GRU recurrent baseline (~244K params) supporting K in {1, 2, 4, 8, 16}."""

        def __init__(self, d_hid: int = 180, d_cand: int = 64, default_loops: int = 4):
            super().__init__()
            self.arch_name = "gru_param_matched"
            self.d_hid = d_hid
            self.d_cand = d_cand
            self.default_loops = default_loops
            self.query_enc = nn.Sequential(nn.Linear(D_QUERY_OBS, d_cand), nn.SiLU(), nn.LayerNorm(d_cand))
            self.cand_enc = nn.Sequential(nn.Linear(D_CAND_OBS, d_cand), nn.SiLU(), nn.LayerNorm(d_cand))
            self.init_h = nn.Linear(D_GAP_OBS + D_QUERY_OBS, d_hid)
            self.q_proj = nn.Linear(d_hid, d_cand)
            self.gru = nn.GRUCell(d_cand * 2, d_hid)
            self.cand_head = nn.Sequential(
                nn.Linear(d_cand + d_hid, d_cand * 2),
                nn.SiLU(),
                nn.Linear(d_cand * 2, 1),
            )
            self.action_head = nn.Sequential(
                nn.Linear(d_hid, d_cand * 2),
                nn.SiLU(),
                nn.Linear(d_cand * 2, len(CONTROLLER_ACTIONS)),
            )
            self.stop_head = nn.Linear(d_hid, 1)

        def forward(
            self,
            q_vec: torch.Tensor,
            gap_vec: torch.Tensor,
            cand_vecs: torch.Tensor,
            cand_mask: torch.Tensor,
            *,
            n_loops: int | None = None,
            prev_state: dict[str, torch.Tensor] | None = None,
            record_states: bool = False,
            intervention_fn: Any = None,
        ) -> dict[str, Any]:
            k_loops = int(n_loops or self.default_loops)
            hq = self.query_enc(q_vec)
            hc = self.cand_enc(cand_vecs)  # [B, M, d_cand]
            h = torch.tanh(self.init_h(torch.cat([gap_vec, q_vec], dim=-1)))
            if prev_state is not None and prev_state.get("h_gru") is not None:
                h = 0.7 * h + 0.3 * prev_state["h_gru"].to(h.device, h.dtype)

            cand_logits_list: list[torch.Tensor] = []
            act_logits_list: list[torch.Tensor] = []
            stop_list: list[torch.Tensor] = []
            for _ in range(k_loops):
                q_att = self.q_proj(h).unsqueeze(1)  # [B, 1, d_cand]
                att_sc = (hc * q_att).sum(dim=-1) / math.sqrt(self.d_cand)
                att_sc = att_sc.masked_fill(~cand_mask, -1e4)
                att_w = torch.softmax(att_sc, dim=-1)
                pooled = torch.bmm(att_w.unsqueeze(1), hc).squeeze(1)
                h = self.gru(torch.cat([hq, pooled], dim=-1), h)
                h_exp = h.unsqueeze(1).expand(-1, hc.size(1), -1)
                cl = self.cand_head(torch.cat([hc, h_exp], dim=-1)).squeeze(-1).masked_fill(~cand_mask, -1e4)
                al = self.action_head(h)
                sp = torch.sigmoid(self.stop_head(h)).squeeze(-1)
                cand_logits_list.append(cl)
                act_logits_list.append(al)
                stop_list.append(sp)
            return {
                "cand_logits": cand_logits_list[-1],
                "action_logits": act_logits_list[-1],
                "stop_prob": stop_list[-1],
                "cand_logits_per_loop": cand_logits_list,
                "action_logits_per_loop": act_logits_list,
                "stop_probs_per_loop": stop_list,
                "final_state": {"h_gru": h.detach()},
                "trace": [],
            }

else:  # pragma: no cover — pure stdlib CI fallback when PyTorch is absent
    RecurrentEvidenceSelector = None  # type: ignore[assignment,misc]
    FeedforwardSelector = None  # type: ignore[assignment,misc]
    ComputeMatchedFeedforwardSelector = None  # type: ignore[assignment,misc]
    GRUEvidenceSelector = None  # type: ignore[assignment,misc]


def count_parameters(model: Any) -> int:
    if torch is None or model is None:
        return 0
    return int(sum(p.numel() for p in model.parameters()))


def estimate_controller_flops(arch_name: str, n_cands: int = 32, n_loops: int = 4, d_slot: int = 64) -> int:
    """Analytical multiply-add FLOP count per single-task controller forward pass."""
    m = max(1, int(n_cands))
    k = max(1, int(n_loops))
    if arch_name == "recurrent_trm_selector":
        enc = (D_QUERY_OBS * 2 * d_slot + 2 * d_slot * d_slot) + m * (D_CAND_OBS * 2 * d_slot + 2 * d_slot * d_slot)
        per_loop = (4 * m * d_slot * 4 + 4 * (d_slot * d_slot * 10) + m * (d_slot * d_slot * 8))
        return 2 * (enc + k * per_loop)
    if arch_name == "feedforward_compute_matched":
        return estimate_controller_flops("recurrent_trm_selector", n_cands=m, n_loops=4, d_slot=d_slot)
    if arch_name == "feedforward_param_matched":
        d = 80
        return 2 * (m * (D_CAND_OBS * 2 * d + 4 * d * 3 * d + 3 * d * d) + m * d * 4)
    if arch_name == "gru_param_matched":
        dh, dc = 180, 64
        per_loop = m * dc * 2 + 3 * (2 * dc + dh) * dh + m * (dc + dh) * 2 * dc
        return 2 * (m * D_CAND_OBS * dc + k * per_loop)
    return 0


# ---------------------------------------------------------------------------
# Counterfactual Training Dataset Construction & CPU Training (dev ONLY!)
# ---------------------------------------------------------------------------

def build_counterfactual_training_examples(
    dev_tasks: Sequence[Mapping[str, Any]],
    retriever: HybridRetriever,
    counter: TokenCounter,
    *,
    budgets: Sequence[int] = (1024, 2048, 4096, 8192),
    gate: LearnedRetrievalGate | None = None,
    max_candidates: int = MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """Build supervised candidate-ranking + counterfactual action targets STRICTLY on dev roots."""
    for t in dev_tasks:
        if str(t.get("split")) != "dev":
            raise ValueError(f"SPLIT LEAKAGE GUARD: refusing to build training example from split={t.get('split')!r}")

    index = retriever.index
    known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]
    examples: list[dict[str, Any]] = []

    for task in dev_tasks:
        q = str(task["query"])
        gold_ids = set(task.get("gold_evidence_ids") or [])
        expect_abstain = bool(task.get("expect_abstain"))
        facts = [str(f).lower() for f in (task.get("expected_facts") or [])]

        # Retrieve candidate pool using identifier-aware conditional fusion
        ret_res = conditional_fused_search(retriever, q, limit=max_candidates, gate=gate, known_repos=known_repos)
        cands = ret_res["results"]
        if not cands:
            continue

        # Precompute per-candidate offline utility targets (used ONLY as supervision during dev training!)
        gold_chunks = index.get_chunks(sorted(gold_ids)) if gold_ids else {}
        gold_sources = {(g["repo"], g["source"]) for g in gold_chunks.values()}

        for b in budgets:
            ep = extract_observable_episode(
                q, cands, budget_tokens=b, index=index, known_repos=known_repos, max_candidates=max_candidates
            )
            targets: list[float] = []
            gold_in_pool = 0
            for c in ep["candidates"]:
                cid = str(c["id"])
                toks = max(32, int(c.get("bonsai_tokens") or 160))
                tok_eff = 1.0 / ((toks / 256.0) ** 0.25)
                if expect_abstain:
                    targets.append(0.0)
                    continue
                if cid in gold_ids:
                    gold_in_pool += 1
                    # Sharp positive reward for genuine gold evidence, boosted for token compactness
                    targets.append(round(min(1.0, 0.85 + 0.15 * min(1.0, tok_eff)), 4))
                elif (c.get("repo"), c.get("source")) in gold_sources and not c.get("is_superseded"):
                    hay = str(c.get("text") or "").lower()
                    fhit = sum(1 for f in facts if f in hay) / max(1, len(facts)) if facts else 0.0
                    targets.append(round(0.25 + 0.35 * fhit, 4))
                elif c.get("is_superseded") and not ep["profile"]["parsed_query"]["wants_historical_comparison"]:
                    targets.append(0.0)
                else:
                    targets.append(0.05)

            # Determine optimal counterfactual action label from evidence recovery & budget state
            if expect_abstain:
                act_label = ACTION_TO_IDX["abstain"]
                stop_target = 1.0
            elif gold_in_pool == 0:
                act_label = ACTION_TO_IDX["retrieve"]
                stop_target = 0.0
            elif gold_in_pool < len(gold_ids):
                act_label = ACTION_TO_IDX["refine"]
                stop_target = 0.0
            else:
                # Check if top-ranked candidates already fit gold within budget vs needing replacement
                top_prefix = ep["candidates"][: max(1, b // 300)]
                top_gold = sum(1 for c in top_prefix if str(c["id"]) in gold_ids)
                if top_gold >= len(gold_ids):
                    act_label = ACTION_TO_IDX["stop"]
                    stop_target = 1.0
                else:
                    act_label = ACTION_TO_IDX["replace"]
                    stop_target = 0.25

            examples.append({
                "task_id": str(task["task_id"]),
                "research_root": str(task["research_root"]),
                "split": "dev",
                "budget_tokens": int(b),
                "q_vec": ep["query_vec"],
                "gap_vec": ep["gap_vec"],
                "cand_vecs": ep["cand_vecs"],
                "cand_targets": targets,
                "action_label": act_label,
                "stop_target": stop_target,
                "expect_abstain": expect_abstain,
            })

    return examples


def _collate_examples(examples: Sequence[Mapping[str, Any]], max_m: int = MAX_CANDIDATES) -> dict[str, Any]:
    assert torch is not None
    bsz = len(examples)
    q_t = torch.tensor([e["q_vec"] for e in examples], dtype=torch.float32)
    g_t = torch.tensor([e["gap_vec"] for e in examples], dtype=torch.float32)
    c_t = torch.zeros((bsz, max_m, D_CAND_OBS), dtype=torch.float32)
    m_t = torch.zeros((bsz, max_m), dtype=torch.bool)
    y_c = torch.zeros((bsz, max_m), dtype=torch.float32)
    y_a = torch.tensor([int(e["action_label"]) for e in examples], dtype=torch.long)
    y_s = torch.tensor([float(e["stop_target"]) for e in examples], dtype=torch.float32)
    for i, e in enumerate(examples):
        cv = e["cand_vecs"][:max_m]
        ct = e["cand_targets"][:max_m]
        k = len(cv)
        if k > 0:
            c_t[i, :k] = torch.tensor(cv, dtype=torch.float32)
            m_t[i, :k] = True
            y_c[i, :k] = torch.tensor(ct, dtype=torch.float32)
    return {"q": q_t, "g": g_t, "c": c_t, "m": m_t, "y_c": y_c, "y_a": y_a, "y_s": y_s}


def train_selector_model(
    model: Any,
    dev_examples: Sequence[Mapping[str, Any]],
    val_examples: Sequence[Mapping[str, Any]] | None = None,
    *,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 2.5e-3,
    weight_decay: float = 1e-4,
    train_loops: int = 4,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Train a CPU selector strictly on dev examples with optional val early-selection."""
    if torch is None:
        raise RuntimeError("PyTorch is required to train neural selectors")
    if not dev_examples:
        raise ValueError("dev_examples is empty")
    for e in dev_examples:
        if str(e.get("split")) != "dev":
            raise ValueError(f"SPLIT LEAKAGE GUARD: refusing non-dev example in training ({e.get('split')})")

    torch.manual_seed(seed)
    t0 = time.perf_counter()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    n = len(dev_examples)
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: list[dict[str, float]] = []

    def _compute_loss(out: dict[str, Any], batch: dict[str, Any]) -> torch.Tensor:
        y_c = batch["y_c"]
        mask = batch["m"]
        y_a = batch["y_a"]
        y_s = batch["y_s"]

        # Deep supervision across loops so recurrent refinement genuinely improves step-by-step
        loop_logits = out["cand_logits_per_loop"]
        loop_acts = out["action_logits_per_loop"]
        loop_stops = out["stop_probs_per_loop"]
        n_l = len(loop_logits)
        tot_loss = torch.tensor(0.0)
        w_sum = 0.0
        for li in range(n_l):
            lw = (li + 1.0) / n_l  # Higher weight on later recurrences
            cl = loop_logits[li]
            # Masked BCE against utility targets + ListNet ranking loss on positive examples
            bce = F.binary_cross_entropy_with_logits(cl, y_c, reduction="none")
            bce_masked = (bce * mask.float()).sum() / mask.float().sum().clamp_min(1.0)

            has_pos = (y_c.max(dim=-1).values > 0.3)
            rank_loss = torch.tensor(0.0)
            if has_pos.any():
                log_p = F.log_softmax(cl[has_pos], dim=-1)
                tgt_p = y_c[has_pos]
                tgt_p = tgt_p / tgt_p.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                rank_loss = -(tgt_p * log_p).sum(dim=-1).mean()

            act_loss = F.cross_entropy(loop_acts[li], y_a)
            stop_loss = F.binary_cross_entropy(loop_stops[li].clamp(1e-5, 1.0 - 1e-5), y_s)
            tot_loss = tot_loss + lw * (bce_masked + 0.65 * rank_loss + 0.35 * act_loss + 0.20 * stop_loss)
            w_sum += lw
        return tot_loss / max(1e-6, w_sum)

    val_batch = _collate_examples(val_examples) if val_examples else None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n).tolist()
        ep_loss = 0.0
        n_steps = 0
        for s in range(0, n, batch_size):
            idx_b = perm[s : s + batch_size]
            batch = _collate_examples([dev_examples[i] for i in idx_b])
            opt.zero_grad()
            out = model(batch["q"], batch["g"], batch["c"], batch["m"], n_loops=train_loops)
            loss = _compute_loss(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            n_steps += 1
        sched.step()
        tr_l = ep_loss / max(1, n_steps)

        if val_batch is not None:
            model.eval()
            with torch.no_grad():
                vout = model(val_batch["q"], val_batch["g"], val_batch["c"], val_batch["m"], n_loops=train_loops)
                vl = float(_compute_loss(vout, val_batch).item())
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            vl = tr_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if ep in (0, epochs // 2, epochs - 1):
            history.append({"epoch": ep + 1, "train_loss": round(tr_l, 5), "val_loss": round(vl, 5)})

    model.load_state_dict(best_state)
    model.eval()
    return {
        "arch_name": getattr(model, "arch_name", type(model).__name__),
        "param_count": count_parameters(model),
        "train_examples": n,
        "val_examples": len(val_examples) if val_examples else 0,
        "epochs": epochs,
        "train_loops": train_loops,
        "seed": seed,
        "best_val_loss": round(best_val_loss if val_batch is not None else history[-1]["train_loss"], 5),
        "train_seconds": round(time.perf_counter() - t0, 2),
        "history": history,
    }


def run_neural_selector_episode(
    model: Any,
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    budget_tokens: int,
    n_loops: int = 4,
    gate: LearnedRetrievalGate | None = None,
    prev_state: dict[str, Any] | None = None,
    known_repos: Sequence[str] | None = None,
    record_states: bool = False,
    intervention_fn: Any = None,
    precomputed_candidates: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one inference episode of a neural selector (ZERO oracle access!)."""
    if torch is None:
        raise RuntimeError("PyTorch required for neural selector inference")
    t0 = time.perf_counter()
    index = retriever.index
    if known_repos is None:
        known_repos = [r["repo"] for r in index.db.execute("SELECT repo FROM projects").fetchall()]

    t_d0 = time.perf_counter()
    if precomputed_candidates is not None:
        cands = [dict(c) for c in precomputed_candidates[:MAX_CANDIDATES]]
    else:
        ret_res = conditional_fused_search(retriever, query, limit=MAX_CANDIDATES, gate=gate, known_repos=known_repos)
        cands = ret_res["results"]
    disc_ms = (time.perf_counter() - t_d0) * 1000.0

    ep = extract_observable_episode(
        query, cands, budget_tokens=budget_tokens, index=index, known_repos=known_repos, max_candidates=MAX_CANDIDATES
    )
    n_c = len(ep["candidates"])
    if n_c == 0:
        pkt = pack_context_packet_v2([], budget_tokens=budget_tokens, counter=counter, user_query=query)
        return {
            "policy": getattr(model, "arch_name", "neural"),
            "n_loops": n_loops,
            "initial_budget_tokens": budget_tokens,
            "final_budget_tokens": budget_tokens,
            "expansions": 0,
            "provisional_abstain": True,
            "predicted_action": "abstain",
            "stop_prob": 1.0,
            "final_state": prev_state or {},
            "trace": [],
            "discovery": {"search_ops": 1, "chunks_searched": 0, "discovered_ids": [], "discovery_latency_ms": round(disc_ms, 2)},
            "packing": {
                "packing_latency_ms": 0.0,
                "rendered_total_tokens": pkt["rendered_total_tokens"],
                "fits_budget": pkt["fits_budget"],
                "selected_count": 0,
                "replacement_count": 0,
                "evicted_count": 0,
                "skipped_oversized_count": 0,
                "clipped_count": 0,
                "exact_prefix_survival_ratio": 1.0,
            },
            "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "controller_flops": 0,
            "packet": pkt,
        }

    t_p0 = time.perf_counter()
    q_t = torch.tensor([ep["query_vec"]], dtype=torch.float32)
    g_t = torch.tensor([ep["gap_vec"]], dtype=torch.float32)
    c_t = torch.zeros((1, MAX_CANDIDATES, D_CAND_OBS), dtype=torch.float32)
    m_t = torch.zeros((1, MAX_CANDIDATES), dtype=torch.bool)
    c_t[0, :n_c] = torch.tensor(ep["cand_vecs"], dtype=torch.float32)
    m_t[0, :n_c] = True

    model.eval()
    with torch.no_grad():
        out = model(
            q_t, g_t, c_t, m_t,
            n_loops=n_loops,
            prev_state=prev_state,
            record_states=record_states,
            intervention_fn=intervention_fn,
        )

    scores = out["cand_logits"][0, :n_c].tolist()
    act_idx = int(out["action_logits"][0].argmax().item())
    pred_action = CONTROLLER_ACTIONS[act_idx]
    stop_prob = float(out["stop_prob"][0].item())

    # Rank candidates strictly by learned score / token compactness (zero oracle access!)
    ranked_pairs = sorted(
        zip(scores, ep["candidates"]),
        key=lambda sc_c: (
            -(sc_c[0] / ((max(32, int(sc_c[1].get("bonsai_tokens") or 160)) / 256.0) ** 0.2)),
            str(sc_c[1]["id"]),
        ),
    )
    ordered = [c for _, c in ranked_pairs]
    util_map = {str(c["id"]): round(float(sc), 5) for sc, c in ranked_pairs}
    allow_hist = bool(ep["profile"]["parsed_query"]["wants_historical_comparison"])

    pkt = pack_context_packet_v2(
        ordered,
        budget_tokens=budget_tokens,
        counter=counter,
        utilities=util_map,
        user_query=query,
        allow_historical_pairs=allow_hist,
    )
    pack_ms = (time.perf_counter() - t_p0) * 1000.0

    # Observable abstention check: combine model's abstain prediction with observable symbol-absence guard
    gaps_final = diagnose_query_gaps(ep["profile"]["parsed_query"], pkt["selected_chunks"], index)
    provisional_abstain = bool(
        pred_action == "abstain"
        and (
            float(gaps_final["distinctive_symbol_miss_ratio"]) >= 0.75
            or float(gaps_final["evidence_sufficiency_score"]) <= 0.25
        )
    )
    # Also allow clear observable absence if distinctive symbols are 100% absent from pool
    if not provisional_abstain and ep["profile"]["distinctive_symbols"]:
        pool_txt = "\n".join(str(c.get("text") or "").lower() for c in ep["candidates"])
        miss = sum(1 for s in ep["profile"]["distinctive_symbols"] if s.lower() not in pool_txt)
        if miss == len(ep["profile"]["distinctive_symbols"]) and float(gaps_final["evidence_sufficiency_score"]) < 0.35:
            provisional_abstain = True

    arch_name = getattr(model, "arch_name", "neural")
    flops = estimate_controller_flops(arch_name, n_cands=n_c, n_loops=n_loops)

    return {
        "policy": f"{arch_name}:k{n_loops}",
        "arch_name": arch_name,
        "n_loops": n_loops,
        "initial_budget_tokens": budget_tokens,
        "final_budget_tokens": budget_tokens,
        "expansions": 0,
        "provisional_abstain": provisional_abstain,
        "predicted_action": pred_action,
        "action_probs": [round(float(x), 4) for x in torch.softmax(out["action_logits"][0], dim=-1).tolist()],
        "stop_prob": round(stop_prob, 4),
        "final_state": out["final_state"],
        "trace": out["trace"],
        "candidate_scores": {str(c["id"]): round(float(sc), 4) for sc, c in ranked_pairs},
        "discovery": {
            "search_ops": 1,
            "chunks_searched": n_c,
            "discovered_ids": [str(c["id"]) for c in ep["candidates"]],
            "discovery_latency_ms": round(disc_ms, 2),
        },
        "packing": {
            "packing_latency_ms": round(pack_ms, 2),
            "rendered_total_tokens": pkt["rendered_total_tokens"],
            "fits_budget": pkt["fits_budget"],
            "selected_count": len(pkt["selected_ids"]),
            "replacement_count": 0,
            "evicted_count": 0,
            "skipped_oversized_count": len(pkt.get("skipped_oversized_ids") or []),
            "clipped_count": len(pkt.get("clipped_ids") or []),
            "exact_prefix_survival_ratio": 1.0,
        },
        "total_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "controller_flops": flops,
        "packet": pkt,
    }
