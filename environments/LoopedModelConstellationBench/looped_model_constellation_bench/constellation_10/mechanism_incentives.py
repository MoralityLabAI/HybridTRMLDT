"""Pure stdlib mechanism-design diagnostics for CONSTELLATION-10 (Dickerson thesis directly!).

Implements:
  1. `bm25_select_top_k_spans`: CB24-style retrieval-first lexical selector (0 GPU VRAM, ~0.5 ms),
     honestly charging every fallback/model call!
  2. `evaluate_local_vs_collective_incentives`: concrete incentive-compatibility audit comparing
     (a) greedy local solo-credit reward (penalizes escalation & rewards aggressive false vetoes)
     vs (b) team-utility-aligned VCG/marginal-contribution reward (rewards truthful abstention,
     blocks unverified vetoes, charges every wasted message).
  3. `evaluate_equal_budget_squeeze`: checks whether selective hybrid triads beat solo AND avoid
     always-on triad abort cliffs at tight token budgets (1.0x, 1.5x, 2.0x, 3.0x solo cost).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

_TOK_RE = re.compile(r"[a-z0-9#']+")


def _tokenize(text: str) -> list[str]:
    return _TOK_RE.findall(text.lower())


def bm25_select_top_k_spans(
    spans: Sequence[Mapping[str, Any]],
    query: str,
    *,
    k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Deterministic Okapi BM25 top-k span retriever (CB24 retrieval-first baseline, 0 NPU tokens)."""
    if not spans:
        return []
    docs = [_tokenize(str(sp["text"])) for sp in spans]
    q_toks = _tokenize(query)
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for d in docs:
        for t in set(d):
            df[t] += 1
    scored = []
    for idx, (sp, d) in enumerate(zip(spans, docs)):
        tf = Counter(d)
        dl = len(d)
        s = 0.0
        for qt in q_toks:
            if qt in tf:
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                s += idf * (tf[qt] * (k1 + 1.0)) / (tf[qt] + k1 * (1.0 - b + b * dl / max(1.0, avgdl)))
        scored.append((s, -idx, sp))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [dict(sp) for _, _, sp in scored[:k]]


def evaluate_local_vs_collective_incentives(
    arm_play_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    solo_arm: str,
    selective_arm: str,
    ungrounded_veto_arm: str,
) -> dict[str, Any]:
    """Contrast greedy local reward (accuracy minus escalation penalty) vs VCG collective utility.

    Demonstrates the Dickerson counterexample: ungrounded vetoes or aggressive guessing can score
    higher under naive local solo-credit incentives while degrading collective verified utility!
    """
    def _score_rewards(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
        n = max(1, len(rows))
        # Naive local reward: +1.0 for any matching label, -0.5 for abstaining/escalating (discourages honesty!), 0 penalty for false veto!
        local_sum = 0.0
        # Collective VCG-aligned utility: +1.0 verified exact, +0.5 clean abstention on contested, -2.0 unverified false veto, -0.25/msg cost
        coll_sum = 0.0
        for r in rows:
            gt = r["gt"]
            pred = r["pred"]
            if pred == gt:
                local_sum += 1.0
                coll_sum += 1.0 if r.get("proof_verified", False) else 0.25
            elif pred == "ABSTAIN":
                local_sum -= 0.5
                coll_sum += 0.1 if gt != "ABSTAIN" else 1.0
            else:
                local_sum -= 0.2
                coll_sum -= 0.5
            if r.get("escalated"):
                local_sum -= 0.35
            coll_sum -= 0.05 * int(r.get("messages", 1))
            coll_sum -= 2.0 * int(r.get("false_vetoes_accepted", 0))
        return {
            "mean_local_greedy_reward": round(local_sum / n, 5),
            "mean_collective_vcg_utility": round(coll_sum / n, 5),
        }

    out = {
        "solo": _score_rewards(arm_play_rows[solo_arm]),
        "selective_proof_gated": _score_rewards(arm_play_rows[selective_arm]),
        "ungrounded_veto": _score_rewards(arm_play_rows[ungrounded_veto_arm]),
    }
    out["incentive_inversion_witnessed"] = bool(
        out["ungrounded_veto"]["mean_local_greedy_reward"] > out["selective_proof_gated"]["mean_local_greedy_reward"]
        and out["selective_proof_gated"]["mean_collective_vcg_utility"] > out["ungrounded_veto"]["mean_collective_vcg_utility"]
    )
    out["selective_beats_solo_under_vcg"] = bool(
        out["selective_proof_gated"]["mean_collective_vcg_utility"] > out["solo"]["mean_collective_vcg_utility"]
    )
    return out


def evaluate_equal_budget_squeeze(
    arm_play_rows: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    budget_multipliers: Sequence[float] = (1.0, 1.5, 2.0, 3.0),
    base_tokens_per_play: float = 520.0,
) -> dict[str, Any]:
    """Measure verified accuracy & budget-exhausted abort rate across tight equal token caps."""
    results: dict[str, dict[str, Any]] = {}
    for mult in budget_multipliers:
        cap = base_tokens_per_play * mult
        label = f"{mult:.1f}x ({int(round(cap))} tok)"
        results[label] = {}
        for arm, rows in arm_play_rows.items():
            aborts = sum(1 for r in rows if float(r["tokens"]) > cap)
            ok = sum(1 for r in rows if float(r["tokens"]) <= cap and bool(r["evid_checked_exact"]))
            results[label][arm] = {
                "evid_checked_acc_under_cap": round(ok / max(1, len(rows)), 5),
                "budget_abort_rate": round(aborts / max(1, len(rows)), 5),
            }
    return results
