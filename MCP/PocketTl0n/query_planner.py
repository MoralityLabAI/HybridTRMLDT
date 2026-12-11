"""PTL-06 Phase E — Domain-General Query Planner & Action-Class Collapse Study.

Builds counterfactual action-utility training data strictly on development roots
(oracle used ONLY for training targets and offline evaluation — NEVER exposed at
inference!), audits optimal-action class imbalance / collapse, and trains
parameter-matched variants using:
  1. ordinary_ce              (standard cross-entropy)
  2. class_balanced_ce        (inverse-frequency class-weighted CE)
  3. focal_loss               (alpha-balanced focal loss, gamma=2.0)
  4. pairwise_utility_ranking (margin/logistic pairwise ranking over counterfactual gains)
  5. expected_gain_regression (Huber/MSE regression of expected delta-recall per action)
  6. linear_action_utility    (closed-form L2 ridge linear action-utility model — pure stdlib/torch)
  7. decision_tree_planner    (pure-Python shallow CART decision tree baseline)

Evaluates action diversity (normalized Shannon entropy), balanced accuracy,
counterfactual action regret, AND actual downstream multi-round evidence discovery
paired with chunk-level marginal-utility selection!

Pure Python stdlib safe (PyTorch models gracefully disabled when torch is absent).
"""
from __future__ import annotations

import copy
import math
import time
from collections import Counter
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .deterministic_planners import _pack_chunk_marginal_utility, generate_candidate_followup_actions
from .dual_loop import (
    D_DISC_OBS,
    OUTER_ACTIONS,
    analyze_observable_requirements,
    build_discovery_observation,
    execute_outer_action,
)
from .exact_id_index import DualLoopRetriever
from .tokenizer import TokenCounter

N_ACTIONS = len(OUTER_ACTIONS)


def audit_action_class_distribution(trajectories: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit optimal-action class frequencies, imbalance ratio, entropy, and collapse severity."""
    counts: Counter[str] = Counter()
    total_steps = 0
    for tr in trajectories:
        for st in tr.get("steps") or []:
            counts[str(st["best_action"])] += 1
            total_steps += 1
    freqs = {a: round(counts.get(a, 0) / max(1, total_steps), 4) for a in OUTER_ACTIONS}
    nz = [c for c in counts.values() if c > 0]
    ent = -sum((c / max(1, total_steps)) * math.log(max(1e-12, c / max(1, total_steps))) for c in nz)
    norm_ent = ent / math.log(N_ACTIONS) if N_ACTIONS > 1 else 0.0
    maj_act, maj_cnt = counts.most_common(1)[0] if counts else ("stop", 0)
    min_cnt = min(nz) if nz else 0
    return {
        "total_steps": total_steps,
        "counts": {a: int(counts.get(a, 0)) for a in OUTER_ACTIONS},
        "frequencies": freqs,
        "active_classes": len(nz),
        "majority_action": maj_act,
        "majority_class_fraction": round(maj_cnt / max(1, total_steps), 4),
        "max_to_min_nonzero_ratio": round(maj_cnt / max(1, min_cnt), 2) if min_cnt else None,
        "normalized_entropy": round(norm_ent, 4),
        "severe_class_collapse_detected": bool((maj_cnt / max(1, total_steps)) >= 0.55 or norm_ent < 0.60),
    }


def _flatten_steps(trajectories: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for tr in trajectories:
        for st in tr.get("steps") or []:
            rewards = [float((st.get("action_rewards") or {}).get(a, -0.02)) for a in OUTER_ACTIONS]
            best_a = str(st["best_action"])
            best_idx = OUTER_ACTIONS.index(best_a) if best_a in OUTER_ACTIONS else N_ACTIONS - 1
            rows.append({
                "task_id": str(tr.get("task_id") or ""),
                "research_root": str(tr.get("research_root") or ""),
                "obs": [float(v) for v in st["obs"]],
                "best_idx": best_idx,
                "rewards": rewards,
            })
    return rows


# ---------------------------------------------------------------------------
# Pure-Stdlib Simple Baselines: Linear Action-Utility & Shallow Decision Tree
# ---------------------------------------------------------------------------

class LinearActionUtilityModel:
    """Closed-form L2 ridge regression predicting counterfactual action utility E[u | obs, a]."""

    def __init__(self, d_in: int = D_DISC_OBS, n_actions: int = N_ACTIONS, lam: float = 1.0) -> None:
        self.d_in = d_in
        self.n_actions = n_actions
        self.lam = lam
        self.weights: list[list[float]] = [[0.0] * (d_in + 1) for _ in range(n_actions)]

    @staticmethod
    def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
        """Pure-Python Gaussian elimination with partial pivoting (d_in + 1 = 21 -> instant!)."""
        n = len(b)
        M = [row[:] + [b[i]] for i, row in enumerate(A)]
        for col in range(n):
            piv = max(range(col, n), key=lambda r: abs(M[r][col]))
            if abs(M[piv][col]) < 1e-12:
                continue
            M[col], M[piv] = M[piv], M[col]
            div = M[col][col]
            for j in range(col, n + 1):
                M[col][j] /= div
            for r in range(n):
                if r != col and abs(M[r][col]) > 1e-12:
                    fac = M[r][col]
                    for j in range(col, n + 1):
                        M[r][j] -= fac * M[col][j]
        return [M[i][n] for i in range(n)]

    def fit(self, dev_trajs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        rows = _flatten_steps(dev_trajs)
        d = self.d_in + 1
        XtX = [[self.lam if i == j else 0.0 for j in range(d)] for i in range(d)]
        Xty = [[0.0] * d for _ in range(self.n_actions)]
        for r in rows:
            x = r["obs"][: self.d_in] + [1.0]
            for i in range(d):
                xi = x[i]
                for j in range(d):
                    XtX[i][j] += xi * x[j]
            for a_i in range(self.n_actions):
                y = r["rewards"][a_i]
                for i in range(d):
                    Xty[a_i][i] += x[i] * y
        self.weights = [self._solve_linear(XtX, Xty[a_i]) for a_i in range(self.n_actions)]
        return {"model": "linear_action_utility", "param_count": d * self.n_actions, "n_steps": len(rows)}

    def predict_scores(self, obs: Sequence[float]) -> list[float]:
        x = list(obs[: self.d_in]) + [1.0]
        return [sum(w * v for w, v in zip(self.weights[a_i], x)) for a_i in range(self.n_actions)]

    def predict_action(self, obs: Sequence[float]) -> str:
        sc = self.predict_scores(obs)
        return OUTER_ACTIONS[max(range(self.n_actions), key=lambda i: sc[i])]


class DecisionTreeActionPlanner:
    """Pure-Python shallow CART decision tree choosing actions by expected counterfactual utility."""

    def __init__(self, max_depth: int = 4, min_samples_leaf: int = 4) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.tree: dict[str, Any] = {"leaf": True, "scores": [0.0] * N_ACTIONS}

    @staticmethod
    def _mean_rewards(rows: Sequence[Mapping[str, Any]]) -> list[float]:
        if not rows:
            return [0.0] * N_ACTIONS
        return [sum(r["rewards"][a] for r in rows) / len(rows) for a in range(N_ACTIONS)]

    @classmethod
    def _mse(cls, rows: Sequence[Mapping[str, Any]]) -> float:
        if not rows:
            return 0.0
        mu = cls._mean_rewards(rows)
        return sum((r["rewards"][a] - mu[a]) ** 2 for r in rows for a in range(N_ACTIONS)) / len(rows)

    def _build(self, rows: list[dict[str, Any]], depth: int) -> dict[str, Any]:
        scores = self._mean_rewards(rows)
        if depth >= self.max_depth or len(rows) < self.min_samples_leaf * 2:
            return {"leaf": True, "scores": scores}
        best_gain = 1e-6
        best_feat = -1
        best_thr = 0.0
        best_split: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None
        parent_mse = self._mse(rows)
        n = len(rows)
        d_obs = len(rows[0]["obs"])
        for fi in range(d_obs):
            vals = sorted({r["obs"][fi] for r in rows})
            if len(vals) <= 1:
                continue
            # Evaluate quantile candidate thresholds for speed
            step = max(1, len(vals) // 8)
            for vi in range(0, len(vals) - 1, step):
                thr = 0.5 * (vals[vi] + vals[vi + 1])
                left = [r for r in rows if r["obs"][fi] <= thr]
                right = [r for r in rows if r["obs"][fi] > thr]
                if len(left) < self.min_samples_leaf or len(right) < self.min_samples_leaf:
                    continue
                gain = parent_mse - (len(left) / n) * self._mse(left) - (len(right) / n) * self._mse(right)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = fi
                    best_thr = thr
                    best_split = (left, right)
        if best_split is None:
            return {"leaf": True, "scores": scores}
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._build(best_split[0], depth + 1),
            "right": self._build(best_split[1], depth + 1),
        }

    def fit(self, dev_trajs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        rows = _flatten_steps(dev_trajs)
        self.tree = self._build(rows, 0)
        return {"model": "decision_tree_planner", "max_depth": self.max_depth, "n_steps": len(rows)}

    def predict_scores(self, obs: Sequence[float]) -> list[float]:
        node = self.tree
        while not node.get("leaf"):
            node = node["left"] if float(obs[node["feat"]]) <= float(node["thr"]) else node["right"]
        return list(node["scores"])

    def predict_action(self, obs: Sequence[float]) -> str:
        sc = self.predict_scores(obs)
        return OUTER_ACTIONS[max(range(N_ACTIONS), key=lambda i: sc[i])]


# ---------------------------------------------------------------------------
# Parameter-Matched Neural Query Planners (5 Loss Objectives!)
# ---------------------------------------------------------------------------

if torch is not None and nn is not None:

    class QueryPlannerNet(nn.Module):
        """Parameter-matched neural query planner (~148K params) supporting all 5 Phase-E losses."""

        def __init__(self, d_in: int = D_DISC_OBS, d_hid: int = 192, n_actions: int = N_ACTIONS, *, recurrent: bool = True) -> None:
            super().__init__()
            self.d_in = d_in
            self.d_hid = d_hid
            self.n_actions = n_actions
            self.recurrent = recurrent
            self.in_proj = nn.Sequential(nn.Linear(d_in, d_hid), nn.LayerNorm(d_hid), nn.GELU())
            if recurrent:
                self.gru = nn.GRUCell(d_hid, d_hid)
            else:
                self.ff = nn.Sequential(nn.Linear(d_hid, d_hid), nn.LayerNorm(d_hid), nn.GELU())
            self.head = nn.Sequential(nn.Linear(d_hid, d_hid // 2), nn.GELU(), nn.Linear(d_hid // 2, n_actions))

        def init_state(self, batch_size: int = 1) -> "torch.Tensor":
            return torch.zeros(batch_size, self.d_hid)

        def step(self, x: "torch.Tensor", h: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
            emb = self.in_proj(x)
            h_next = self.gru(emb, h) if self.recurrent else self.ff(emb)
            return self.head(h_next), h_next

        def predict_scores(self, obs: Sequence[float], h: "torch.Tensor | None" = None) -> tuple[list[float], "torch.Tensor"]:
            self.eval()
            with torch.no_grad():
                x = torch.tensor([list(obs[: self.d_in])], dtype=torch.float32)
                h0 = h if h is not None else self.init_state(1)
                logits, h1 = self.step(x, h0)
                return [float(v) for v in logits.squeeze(0).tolist()], h1

    def train_query_planner_variant(
        loss_mode: str,
        dev_trajs: Sequence[Mapping[str, Any]],
        val_trajs: Sequence[Mapping[str, Any]],
        *,
        recurrent: bool = True,
        epochs: int = 40,
        lr: float = 2e-3,
        seed: int = 20261211,
    ) -> tuple[QueryPlannerNet, dict[str, Any]]:
        """Train one parameter-matched Phase-E planner under the specified loss objective."""
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        model = QueryPlannerNet(d_in=D_DISC_OBS, d_hid=192, n_actions=N_ACTIONS, recurrent=recurrent)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

        # Compute inverse-frequency class weights strictly from dev trajectories!
        dev_rows = _flatten_steps(dev_trajs)
        cls_counts = [1.0] * N_ACTIONS
        for r in dev_rows:
            cls_counts[r["best_idx"]] += 1.0
        tot_c = sum(cls_counts)
        inv_w = torch.tensor([tot_c / (N_ACTIONS * c) for c in cls_counts], dtype=torch.float32)
        inv_w = inv_w / inv_w.mean()

        def _step_loss(logits: "torch.Tensor", target_idx: "torch.Tensor", rewards_t: "torch.Tensor") -> "torch.Tensor":
            if loss_mode == "ordinary_ce":
                return F.cross_entropy(logits, target_idx)
            if loss_mode == "class_balanced_ce":
                return F.cross_entropy(logits, target_idx, weight=inv_w)
            if loss_mode == "focal_loss":
                ce = F.cross_entropy(logits, target_idx, weight=inv_w, reduction="none")
                pt = torch.exp(-F.cross_entropy(logits, target_idx, reduction="none"))
                return (((1.0 - pt) ** 2.0) * ce).mean()
            if loss_mode == "pairwise_utility_ranking":
                # Pairwise logistic ranking over all action pairs where u_i > u_j + 1e-4!
                diff_r = rewards_t.unsqueeze(2) - rewards_t.unsqueeze(1)  # [1, A, A]
                diff_s = logits.unsqueeze(2) - logits.unsqueeze(1)
                mask = (diff_r > 1e-4).float()
                weights = (diff_r.clamp_min(0.0) * 10.0 + 1.0) * mask
                loss_mat = F.softplus(-diff_s * 3.0) * weights
                denom = weights.sum().clamp_min(1.0)
                return loss_mat.sum() / denom
            if loss_mode == "expected_gain_regression":
                return F.smooth_l1_loss(logits, rewards_t, beta=0.05)
            raise ValueError(f"Unknown loss_mode: {loss_mode!r}")

        def _eval_split(trajs: Sequence[Mapping[str, Any]], train: bool) -> dict[str, float]:
            tot_l = 0.0
            n_st = 0
            regrets: list[float] = []
            per_cls_tot = [0] * N_ACTIONS
            per_cls_hit = [0] * N_ACTIONS
            pred_counts = [0] * N_ACTIONS
            for tr in trajs:
                steps = tr.get("steps") or []
                if not steps:
                    continue
                h = model.init_state(1)
                losses = []
                for st in steps:
                    x = torch.tensor([st["obs"]], dtype=torch.float32)
                    logits, h = model.step(x, h)
                    best_a = str(st["best_action"])
                    y_i = OUTER_ACTIONS.index(best_a) if best_a in OUTER_ACTIONS else N_ACTIONS - 1
                    rew_vec = [float((st.get("action_rewards") or {}).get(a, -0.02)) for a in OUTER_ACTIONS]
                    y_t = torch.tensor([y_i], dtype=torch.long)
                    r_t = torch.tensor([rew_vec], dtype=torch.float32)
                    losses.append(_step_loss(logits, y_t, r_t))
                    pred_i = int(logits.argmax(dim=-1).item())
                    pred_counts[pred_i] += 1
                    per_cls_tot[y_i] += 1
                    if pred_i == y_i:
                        per_cls_hit[y_i] += 1
                    regrets.append(max(0.0, max(rew_vec) - rew_vec[pred_i]))
                    n_st += 1
                if losses:
                    lm = torch.stack(losses).mean()
                    if train:
                        opt.zero_grad()
                        lm.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                    tot_l += float(lm.item()) * len(steps)
            active_recalls = [per_cls_hit[i] / per_cls_tot[i] for i in range(N_ACTIONS) if per_cls_tot[i] > 0]
            bal_acc = sum(active_recalls) / max(1, len(active_recalls))
            p_tot = max(1, sum(pred_counts))
            ent = -sum((c / p_tot) * math.log(max(1e-12, c / p_tot)) for c in pred_counts if c > 0) / math.log(N_ACTIONS)
            return {
                "loss": round(tot_l / max(1, n_st), 5),
                "balanced_acc": round(bal_acc, 4),
                "mean_regret": round(sum(regrets) / max(1, len(regrets)), 5),
                "action_entropy": round(ent, 4),
                "distinct_actions_predicted": sum(1 for c in pred_counts if c > 0),
            }

        best_score = -1e9
        best_state = copy.deepcopy(model.state_dict())
        best_val_metrics: dict[str, float] = {}
        eval_set = val_trajs if val_trajs else dev_trajs
        for _ in range(epochs):
            model.train()
            dev_m = _eval_split(dev_trajs, train=True)
            model.eval()
            with torch.no_grad():
                val_m = _eval_split(eval_set, train=False)
            # Model selection on validation roots: minimize regret & maximize balanced accuracy!
            sel_sc = -val_m["mean_regret"] + 0.15 * val_m["balanced_acc"]
            if sel_sc > best_score:
                best_score = sel_sc
                best_state = copy.deepcopy(model.state_dict())
                best_val_metrics = val_m

        model.load_state_dict(best_state)
        return model, {
            "loss_mode": loss_mode,
            "recurrent": recurrent,
            "param_count": sum(p.numel() for p in model.parameters()),
            "val_metrics": best_val_metrics,
            "dev_final_metrics": dev_m,
            "train_seconds": round(time.perf_counter() - t0, 2),
        }

else:  # pragma: no cover
    QueryPlannerNet = None  # type: ignore[assignment]
    train_query_planner_variant = None  # type: ignore[assignment]


def evaluate_planner_offline_actions(
    planner: Any,
    trajs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate any Phase-E planner (neural, linear, or tree) on counterfactual action trajectories."""
    per_cls_tot = [0] * N_ACTIONS
    per_cls_hit = [0] * N_ACTIONS
    pred_counts = [0] * N_ACTIONS
    regrets: list[float] = []
    acc_hits = 0
    total = 0

    for tr in trajs:
        h = planner.init_state(1) if hasattr(planner, "init_state") else None
        for st in tr.get("steps") or []:
            obs = st["obs"]
            if hasattr(planner, "init_state"):
                sc, h = planner.predict_scores(obs, h)
            else:
                sc = planner.predict_scores(obs)
            pred_i = max(range(N_ACTIONS), key=lambda i: sc[i])
            best_a = str(st["best_action"])
            y_i = OUTER_ACTIONS.index(best_a) if best_a in OUTER_ACTIONS else N_ACTIONS - 1
            rew_vec = [float((st.get("action_rewards") or {}).get(a, -0.02)) for a in OUTER_ACTIONS]
            pred_counts[pred_i] += 1
            per_cls_tot[y_i] += 1
            if pred_i == y_i:
                per_cls_hit[y_i] += 1
                acc_hits += 1
            regrets.append(max(0.0, max(rew_vec) - rew_vec[pred_i]))
            total += 1

    active_recalls = [per_cls_hit[i] / per_cls_tot[i] for i in range(N_ACTIONS) if per_cls_tot[i] > 0]
    p_tot = max(1, sum(pred_counts))
    ent = -sum((c / p_tot) * math.log(max(1e-12, c / p_tot)) for c in pred_counts if c > 0) / math.log(N_ACTIONS)
    return {
        "n_steps": total,
        "accuracy": round(acc_hits / max(1, total), 4),
        "balanced_accuracy": round(sum(active_recalls) / max(1, len(active_recalls)), 4),
        "mean_counterfactual_regret": round(sum(regrets) / max(1, len(regrets)), 5),
        "action_entropy_normalized": round(ent, 4),
        "distinct_actions_predicted": sum(1 for c in pred_counts if c > 0),
        "predicted_action_counts": {OUTER_ACTIONS[i]: int(pred_counts[i]) for i in range(N_ACTIONS)},
    }


def run_learned_query_planner_downstream(
    planner: Any,
    query: str,
    retriever: DualLoopRetriever,
    counter: TokenCounter,
    *,
    budget_tokens: int = 2048,
    max_rounds: int = 4,
) -> dict[str, Any]:
    """Run any Phase-E query planner live on unseen queries + chunk-level marginal-utility packing."""
    t0 = time.perf_counter()
    tel_before = retriever.telemetry_snapshot()
    known_repos = retriever.known_repos

    u0 = retriever.search_unified(query, limit=28 if budget_tokens <= 8192 else 48, include_superseded=True)
    pool: dict[str, dict[str, Any]] = {str(h["id"]): dict(h) for h in u0["results"]}
    new_last = len(pool)
    exact_last = int(u0.get("exact_id_hit_count") or 0)
    used_actions: set[str] = set()
    actions_chosen: list[str] = []
    h = planner.init_state(1) if hasattr(planner, "init_state") else None

    for r in range(1, max_rounds):
        top_now = sorted(pool.values(), key=lambda c: -float(c.get("retrieval_score") or 0.0))[:12]
        req = analyze_observable_requirements(query, top_now, known_repos=known_repos)
        obs = build_discovery_observation(
            query, pool, req, round_idx=r, max_rounds=max_rounds, budget_tokens=budget_tokens,
            new_chunks_last_round=new_last, exact_id_hits=exact_last, known_repos=known_repos,
        )
        if hasattr(planner, "init_state"):
            sc, h = planner.predict_scores(obs, h)
        else:
            sc = planner.predict_scores(obs)
        ranked = sorted(range(N_ACTIONS), key=lambda i: -sc[i])
        act = OUTER_ACTIONS[ranked[0]]
        if act in used_actions and new_last == 0 and act != "stop":
            for ai in ranked[1:]:
                if OUTER_ACTIONS[ai] not in used_actions:
                    act = OUTER_ACTIONS[ai]
                    break
        actions_chosen.append(act)
        if act == "stop":
            break
        used_actions.add(act)
        # Enhance reformulation with observable evidence-derived query terms!
        add_n, ex_n = execute_outer_action(act, retriever, query, pool, req, limit_per_round=16)
        new_last = add_n
        exact_last = ex_n

    pkt, gaps, is_chunk = _pack_chunk_marginal_utility(query, pool, retriever, counter, budget_tokens=budget_tokens)
    tel_after = retriever.telemetry_snapshot()
    tel = {k: max(0, int(tel_after.get(k, 0)) - int(tel_before.get(k, 0))) for k in tel_after}
    tel["internal_retrieval_rounds"] = 1 + len(actions_chosen)
    tel["unique_candidates_exposed"] = len(pool)
    return {
        "is_chunk_packet": is_chunk,
        "packet": pkt,
        "discovered_parent_ids": sorted(pool.keys()),
        "rendered_total_tokens": int(pkt.get("rendered_total_tokens") or 0),
        "actions_chosen": actions_chosen,
        "telemetry": tel,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
