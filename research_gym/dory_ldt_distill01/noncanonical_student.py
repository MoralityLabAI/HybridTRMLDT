"""Phase E: Matched-root, matched-budget two-state recurrent student for noncanonical traces.

Compares analytical reference programs, live Dory noncanonical programs, random valid
alternative paths, answer-only supervision, and shuffled-trace controls under paired
initialization, matched world roots, and matched compute/supervision budgets.
Measures certificate validity, program length, generalization, and emergence of
reusable recurrent operations.
"""
from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "2"

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch
from torch import nn
from torch.nn import functional as F

try:
    from . import gym, noncanonical_gym as ng
except ImportError:
    import gym
    import noncanonical_gym as ng

SLOTS = 12
SLOT_FEAT = 16
GLOB_FEAT = 8
MAX_STEPS = 6
STOP_ACTION = SLOTS  # action 12 = STOP
WEIGHT_BINS = 8      # integer weights 1..8 (indices 0..7)


def encode_world(row: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    """Encode a noncanonical world into slot-equivariant features [SLOTS, SLOT_FEAT], mask [SLOTS], and slot op tags."""
    feat = np.zeros((SLOTS, SLOT_FEAT + GLOB_FEAT), dtype=np.float32)
    mask = np.zeros(SLOTS, dtype=np.float32)
    op_tags: list[str] = ["pad"] * SLOTS

    if row["family"] == "capspike_coda":
        cands = row["candidates"]
        aucs = [c["cal_auc"] for c in cands]
        g = np.array(
            [
                1.0,
                0.0,
                float(row["p"]) / 7.0,
                float(np.mean(aucs)),
                float(np.max(aucs)),
                float(sum(a >= 0.60 for a in aucs)) / len(cands),
                float(sum(c["cal_gap"] > 0.05 for c in cands)) / len(cands),
                float(sum(c["sup_gap"] - c["cal_gap"] > 0.25 for c in cands)) / len(cands),
            ],
            dtype=np.float32,
        )
        for i, c in enumerate(cands):
            mask[i] = 1.0
            op = c["feature"]["op"]
            op_tags[i] = op
            op_idx = ng.CAPSPIKE_OPS.index(op)
            sf = np.zeros(SLOT_FEAT, dtype=np.float32)
            sf[op_idx] = 1.0
            sf[6] = float(c["node_cost"]) / 4.0
            sf[7] = float(c["sup_gap"])
            sf[8] = float(c["cal_gap"])
            sf[9] = float(c["cal_auc"])
            sf[10] = float(c["cal_auc"] - 0.5)
            sf[11] = float(c["sup_gap"] - c["cal_gap"])  # distractor-shift gap
            sf[12] = 1.0 if c["cal_gap"] > 0.05 else 0.0
            sf[13] = 1.0 if c["cal_auc"] >= 0.60 else 0.0
            sf[14] = 1.0 if c["cal_auc"] >= 0.72 else 0.0
            sf[15] = 1.0 if (c["sup_gap"] > 0.25 and c["cal_gap"] <= 0.05) else 0.0
            feat[i, :SLOT_FEAT] = sf
            feat[i, SLOT_FEAT:] = g
    else:
        rules = row["rules"]
        init_set = set(row["init"])
        goal = int(row["goal"])
        # Compute simple structural graph degrees (how many rules consume each fact, distance-1 reachability)
        consumers = Counter()
        producers = Counter()
        for r in rules:
            for pf in r["pre"]:
                consumers[pf] += 1
            producers[r["add"]] += 1
        # Identify facts reachable in 1 step from init
        reach1 = set(init_set)
        for r in rules:
            if all(pf in init_set for pf in r["pre"]):
                reach1.add(r["add"])
        g = np.array(
            [
                0.0,
                1.0,
                len(init_set) / float(ng.N_FACTS),
                len(reach1) / float(ng.N_FACTS),
                float(sum(r["kind"] == "macro_shortcut" for r in rules)) / len(rules),
                float(sum(r["kind"] == "prune_lift" for r in rules)) / len(rules),
                float(sum(r["add"] == goal for r in rules)) / len(rules),
                float(sum(all(pf in init_set for pf in r["pre"]) for r in rules)) / len(rules),
            ],
            dtype=np.float32,
        )
        for i, r in enumerate(rules):
            mask[i] = 1.0
            kind = r["kind"]
            op_tags[i] = kind
            k_idx = ng.DEDUCTION_KINDS.index(kind)
            pre = r["pre"]
            add = int(r["add"])
            sf = np.zeros(SLOT_FEAT, dtype=np.float32)
            sf[k_idx] = 1.0
            sf[4] = len(pre) / 2.0
            sf[5] = sum(pf in init_set for pf in pre) / max(1.0, float(len(pre)))
            sf[6] = 1.0 if all(pf in init_set for pf in pre) else 0.0
            sf[7] = 1.0 if all(pf in reach1 for pf in pre) else 0.0
            sf[8] = 1.0 if add == goal else 0.0
            sf[9] = 1.0 if add in init_set else 0.0
            sf[10] = float(consumers[add]) / 4.0
            sf[11] = float(producers[add]) / 4.0
            sf[12] = 1.0 if kind in ("macro_shortcut", "prune_lift") else 0.0
            sf[13] = 1.0 if any(pf in init_set for pf in pre) and not all(pf in init_set for pf in pre) else 0.0
            sf[14] = float(sum(consumers[pf] for pf in pre)) / 6.0
            sf[15] = 1.0 if (add == goal and all(pf in reach1 for pf in pre)) else 0.0
            feat[i, :SLOT_FEAT] = sf
            feat[i, SLOT_FEAT:] = g

    return torch.from_numpy(feat), torch.from_numpy(mask), op_tags


def encode_targets(rows: list[dict[str, Any]], certs: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Convert certificates into (step_actions [B, MAX_STEPS], step_weights [B, MAX_STEPS], answer_membership [B, SLOTS])."""
    B = len(rows)
    act = torch.full((B, MAX_STEPS), -100, dtype=torch.long)
    wts = torch.full((B, MAX_STEPS), -100, dtype=torch.long)
    memb = torch.zeros((B, SLOTS), dtype=torch.float32)
    step_counts = []
    for i, (r, c) in enumerate(zip(rows, certs)):
        if r["family"] == "capspike_coda":
            prog = c["program"][:MAX_STEPS]
            for t, (cid, wt) in enumerate(prog):
                act[i, t] = int(cid)
                wts[i, t] = max(0, min(WEIGHT_BINS - 1, abs(int(wt)) - 1))
                memb[i, int(cid)] = 1.0
            if len(prog) < MAX_STEPS:
                act[i, len(prog)] = STOP_ACTION
            step_counts.append(len(prog))
        else:
            steps = c["steps"][:MAX_STEPS]
            for t, rid in enumerate(steps):
                act[i, t] = int(rid)
                memb[i, int(rid)] = 1.0
            if len(steps) < MAX_STEPS:
                act[i, len(steps)] = STOP_ACTION
            step_counts.append(len(steps))
    return {"actions": act, "weights": wts, "membership": memb, "lengths": torch.tensor(step_counts, dtype=torch.long)}


class NoncanonicalStudent(nn.Module):
    """Slot-equivariant two-state (y, z) shared-weight recurrent student for multi-path reasoning."""

    def __init__(self, width: int = 48):
        super().__init__()
        self.width = width
        self.embed = nn.Linear(SLOT_FEAT + GLOB_FEAT + 2, width)  # +2: picked_so_far, step_progress
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )
        self.pool_proj = nn.Linear(width, width)
        self.z_slot_head = nn.Linear(width, 1)
        self.z_stop_head = nn.Linear(width, 1)
        self.z_wt_head = nn.Linear(width, WEIGHT_BINS)
        self.y_memb_head = nn.Linear(width, 1)

    def visit(
        self,
        base_feat: torch.Tensor,
        mask: torch.Tensor,
        picked: torch.Tensor,
        step_frac: float,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, _ = base_feat.shape
        sf = torch.full((B, S, 1), step_frac, dtype=base_feat.dtype, device=base_feat.device)
        x = self.embed(torch.cat([base_feat, picked.unsqueeze(-1), sf], dim=-1)) * mask.unsqueeze(-1)
        m = mask.unsqueeze(-1)
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        for _ in range(2):
            pooled = self.pool_proj((z * m).sum(dim=1, keepdim=True) / denom)
            z = (z + self.net(x + y + z + pooled)) * m
        pooled_y = self.pool_proj((y * m).sum(dim=1, keepdim=True) / denom)
        y = (y + self.net(y + z + pooled_y)) * m

        slot_logits = self.z_slot_head(z).squeeze(-1)
        slot_logits = slot_logits.masked_fill(mask < 0.5, -1e4)
        stop_logit = self.z_stop_head((z * m).sum(dim=1) / denom.squeeze(1))  # [B, 1]
        action_logits = torch.cat([slot_logits, stop_logit], dim=-1)  # [B, SLOTS + 1]
        weight_logits = self.z_wt_head(z)  # [B, SLOTS, WEIGHT_BINS]
        memb_logits = self.y_memb_head(y).squeeze(-1)  # [B, SLOTS]
        return y, z, action_logits, weight_logits, memb_logits


def _dynamic_deduction_mask(row: dict[str, Any], chosen_steps: list[int]) -> list[bool]:
    """Return legal next-rule mask for typed_deduction (used ONLY for diagnostic prefix audit, never during unconstrained decode)."""
    state = set(row["init"])
    for rid in chosen_steps:
        if 0 <= rid < len(row["rules"]):
            state.add(row["rules"][rid]["add"])
    out = [False] * SLOTS
    for r in row["rules"]:
        rid = r["id"]
        if rid not in chosen_steps and r["add"] not in state and all(pf in state for pf in r["pre"]):
            out[rid] = True
    return out


@torch.no_grad()
def evaluate_student(
    model: NoncanonicalStudent,
    rows: list[dict[str, Any]],
    *,
    capture_z_ops: bool = True,
) -> dict[str, Any]:
    """Decode unconstrained greedy programs from student and verify strictly with host verifier."""
    model.eval()
    feats, masks, tags_list = [], [], []
    for r in rows:
        f, m, tags = encode_world(r)
        feats.append(f)
        masks.append(m)
        tags_list.append(tags)
    X = torch.stack(feats, dim=0)
    M = torch.stack(masks, dim=0)
    B = len(rows)

    y = torch.zeros(B, SLOTS, model.width)
    z = torch.zeros(B, SLOTS, model.width)
    picked = torch.zeros(B, SLOTS)
    chosen_actions: list[list[int]] = [[] for _ in range(B)]
    chosen_weights: list[list[int]] = [[] for _ in range(B)]
    stopped = [False] * B
    z_by_op: dict[str, list[np.ndarray]] = {}
    z_drifts: list[float] = []

    for t in range(MAX_STEPS):
        old_z = z
        y, z, act_logits, wt_logits, memb_logits = model.visit(X, M, picked, t / float(MAX_STEPS), y, z)
        z_drifts.append(float((z - old_z).norm(dim=-1).mean().item()))
        for i in range(B):
            if stopped[i]:
                continue
            logits_i = act_logits[i].clone()
            # Prevent re-picking already picked slots (and prevent empty 0-step STOP at t=0)
            for prev in chosen_actions[i]:
                logits_i[prev] = -1e9
            if t == 0:
                logits_i[STOP_ACTION] = -1e9
            act_id = int(logits_i.argmax().item())
            if act_id == STOP_ACTION:
                stopped[i] = True
            else:
                chosen_actions[i].append(act_id)
                wt_bin = int(wt_logits[i, act_id].argmax().item()) + 1
                chosen_weights[i].append(wt_bin)
                picked[i, act_id] = 1.0
                if capture_z_ops:
                    tag = tags_list[i][act_id]
                    z_by_op.setdefault(tag, []).append(z[i, act_id].numpy().copy())

    # Also evaluate answer-head (y) membership predictions for comparison!
    y_probs = torch.sigmoid(memb_logits)
    cases = []
    op_counter: Counter[str] = Counter()
    valid_count = 0
    cap_qaucs = []
    cap_ana_qaucs = []
    ded_valid = 0
    ded_total = 0
    ded_macro = 0
    lengths = []
    valid_lengths = []
    noncanon_valid = 0
    memb_f1s = []

    for i, r in enumerate(rows):
        ana = ng.solve_analytical(r)
        if r["family"] == "capspike_coda":
            prog = [[cid, wt] for cid, wt in zip(chosen_actions[i], chosen_weights[i])]
            # Fallback-free raw z-sequence decoding
            pred_obj = {"program": prog}
            v = ng.verify(r, json.dumps(pred_obj))
            ana_v = ng.verify(r, json.dumps(ana))
            cap_ana_qaucs.append(ana_v["query_auc"])
            # Always measure query AUROC if program is syntactically valid even if cal_auc < thresh
            q_auc = v.get("query_auc")
            if q_auc is None and prog:
                q_auc = ng._eval_capspike_program(r, prog, "query")["auc"]
            cap_qaucs.append(q_auc if q_auc is not None else 0.5)
            ana_ids = {x[0] for x in ana["program"]}
            pred_memb = {j for j in range(len(r["candidates"])) if y_probs[i, j].item() >= 0.5}
        else:
            ded_total += 1
            pred_obj = {"steps": chosen_actions[i]}
            v = ng.verify(r, json.dumps(pred_obj))
            if v["valid"]:
                ded_valid += 1
                if v.get("used_macro"):
                    ded_macro += 1
            ana_ids = set(ana["steps"])
            pred_memb = {j for j in range(len(r["rules"])) if y_probs[i, j].item() >= 0.5}

        tp = len(pred_memb & ana_ids)
        f1 = (2 * tp) / float(len(pred_memb) + len(ana_ids)) if (pred_memb or ana_ids) else 0.0
        memb_f1s.append(f1)

        seq_len = len(chosen_actions[i])
        lengths.append(seq_len)
        for aid in chosen_actions[i]:
            op_counter[tags_list[i][aid]] += 1
        is_valid = bool(v["valid"])
        if is_valid:
            valid_count += 1
            valid_lengths.append(seq_len)
            if ng.canonical(pred_obj) != ng.canonical(ana):
                noncanon_valid += 1

        cases.append(
            {
                "id": r["id"],
                "world": r["world"],
                "family": r["family"],
                "subfamily": r["subfamily"],
                "split": r["split"],
                "valid": is_valid,
                "reason": v["reason"],
                "length": seq_len,
                "ast_nodes": v.get("ast_nodes", seq_len),
                "noncanonical": ng.canonical(pred_obj) != ng.canonical(ana),
                "pred": pred_obj,
                "query_auc": v.get("query_auc"),
                "used_macro": v.get("used_macro"),
                "y_memb_f1": round(f1, 4),
            }
        )

    # Measure reusable recurrent operation emergence:
    # 1. Cross-world z-state cosine similarity within same operator class vs across different classes!
    within_cos, between_cos = [], []
    op_keys = [k for k, vecs in z_by_op.items() if len(vecs) >= 2]
    op_means = {}
    for k in op_keys:
        arr = np.stack(z_by_op[k], axis=0)
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-8
        unit = arr / norms
        op_means[k] = unit.mean(axis=0)
        sim = unit @ unit.T
        n = len(unit)
        for a in range(n):
            for b in range(a + 1, n):
                within_cos.append(float(sim[a, b]))
    for a_idx in range(len(op_keys)):
        for b_idx in range(a_idx + 1, len(op_keys)):
            ua = op_means[op_keys[a_idx]]
            ub = op_means[op_keys[b_idx]]
            na, nb = np.linalg.norm(ua) + 1e-8, np.linalg.norm(ub) + 1e-8
            between_cos.append(float(np.dot(ua, ub) / (na * nb)))

    total_ops = sum(op_counter.values()) or 1
    probs = [cnt / total_ops for cnt in op_counter.values()]
    op_entropy = float(-sum(p * math.log(p + 1e-12) for p in probs))

    return {
        "n_worlds": B,
        "certificate_validity": round(valid_count / max(1, B), 4),
        "valid_count": valid_count,
        "noncanonical_valid_count": noncanon_valid,
        "noncanonical_valid_rate": round(noncanon_valid / max(1, valid_count), 4) if valid_count else 0.0,
        "mean_program_length": round(float(np.mean(lengths)), 3) if lengths else 0.0,
        "mean_valid_program_length": round(float(np.mean(valid_lengths)), 3) if valid_lengths else None,
        "capspike_mean_query_auc": round(float(np.mean(cap_qaucs)), 4) if cap_qaucs else None,
        "capspike_analytical_query_auc": round(float(np.mean(cap_ana_qaucs)), 4) if cap_ana_qaucs else None,
        "deduction_validity": round(ded_valid / max(1, ded_total), 4) if ded_total else None,
        "deduction_macro_reuse_rate": round(ded_macro / max(1, ded_valid), 4) if ded_valid else 0.0,
        "y_membership_f1": round(float(np.mean(memb_f1s)), 4),
        "reusable_op_emergence": {
            "op_usage_counts": dict(op_counter),
            "op_entropy_nats": round(op_entropy, 4),
            "within_op_z_cosine": round(float(np.mean(within_cos)), 4) if within_cos else None,
            "between_op_z_cosine": round(float(np.mean(between_cos)), 4) if between_cos else None,
            "op_cluster_separation": round(float(np.mean(within_cos) - np.mean(between_cos)), 4)
            if (within_cos and between_cos)
            else None,
            "mean_z_drift_by_step": [round(x, 4) for x in z_drifts],
        },
        "cases": cases,
    }


def train_arm(
    name: str,
    train_rows: list[dict[str, Any]],
    train_certs: list[dict[str, Any]],
    dev_rows: list[dict[str, Any]],
    transfer_rows: list[dict[str, Any]],
    *,
    supervision_mode: str,  # "trace", "answer_only", "shuffle"
    width: int,
    updates: int,
    batch_size: int,
    seed: int,
    target_step_budget: int | None,
    out_dir: Path,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model = NoncanonicalStudent(width=width)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    gen = torch.Generator().manual_seed(seed + 1)

    feats, masks = [], []
    for r in train_rows:
        f, m, _ = encode_world(r)
        feats.append(f)
        masks.append(m)
    X = torch.stack(feats, dim=0)
    M = torch.stack(masks, dim=0)
    tgts = encode_targets(train_rows, train_certs)
    act = tgts["actions"].clone()
    wts = tgts["weights"].clone()
    memb = tgts["membership"].clone()

    if supervision_mode == "shuffle":
        # Family-matched circular shift of step sequences (destroying world-specific path alignment!)
        for fam in ("capspike_coda", "typed_deduction"):
            idx = [i for i, r in enumerate(train_rows) if r["family"] == fam]
            if len(idx) > 1:
                ix = torch.tensor(idx, dtype=torch.long)
                act[ix] = act[ix.roll(1)].clone()
                wts[ix] = wts[ix.roll(1)].clone()
                memb[ix] = memb[ix.roll(1)].clone()

    arm_dir = out_dir / name
    arm_dir.mkdir(parents=True, exist_ok=False)
    n_params = sum(p.numel() for p in model.parameters())
    t0 = time.monotonic()
    total_op_labels = 0
    total_visits = 0
    losses_hist = []

    with (arm_dir / "training.jsonl").open("x", encoding="utf-8") as log:
        for step in range(1, updates + 1):
            ix = torch.randint(len(train_rows), (batch_size,), generator=gen)
            xb = X[ix]
            mb = M[ix]
            ab = act[ix]
            wb = wts[ix]
            m_tgt = memb[ix]

            y = torch.zeros(batch_size, SLOTS, width)
            z = torch.zeros(batch_size, SLOTS, width)
            picked = torch.zeros(batch_size, SLOTS)
            opt.zero_grad()
            step_losses = []
            step_sup = 0

            for t in range(MAX_STEPS):
                y, z, act_logits, wt_logits, memb_logits = model.visit(xb, mb, picked, t / float(MAX_STEPS), y, z)
                # Always supervise y answer-set membership on active slots
                bce = F.binary_cross_entropy_with_logits(memb_logits, m_tgt, reduction="none")
                loss = (bce * mb).sum() / mb.sum().clamp_min(1.0)

                if supervision_mode != "answer_only":
                    a_t = ab[:, t]
                    valid_a = a_t != -100
                    # Enforce equal supervision budget if cap set
                    if target_step_budget is not None and total_op_labels >= target_step_budget:
                        valid_a = torch.zeros_like(valid_a)
                    if valid_a.any():
                        loss = loss + 1.5 * F.cross_entropy(act_logits[valid_a], a_t[valid_a])
                        step_sup += int(valid_a.sum().item())
                        total_op_labels += int(valid_a.sum().item())
                    # Supervise weight bin for capspike_coda slots
                    w_t = wb[:, t]
                    valid_w = (w_t != -100) & (a_t >= 0) & (a_t < SLOTS)
                    if valid_w.any():
                        idx_b = torch.nonzero(valid_w, as_tuple=False).squeeze(-1)
                        slot_sel = a_t[idx_b]
                        loss = loss + 0.5 * F.cross_entropy(wt_logits[idx_b, slot_sel], w_t[idx_b])

                (loss / MAX_STEPS).backward()
                step_losses.append(float(loss.detach().item()))
                y, z = y.detach(), z.detach()
                total_visits += batch_size

                # Teacher-force picked mask during training (or greedy when answer_only)
                for bi in range(batch_size):
                    if supervision_mode != "answer_only":
                        aid = int(ab[bi, t].item())
                    else:
                        aid = int(act_logits[bi, :SLOTS].argmax().item())
                    if 0 <= aid < SLOTS:
                        picked[bi, aid] = 1.0

            gnorm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            mean_loss = sum(step_losses) / len(step_losses)
            losses_hist.append(mean_loss)
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "loss": round(mean_loss, 5),
                        "grad_norm": round(gnorm, 5),
                        "ids": [train_rows[int(i)]["id"] for i in ix.tolist()],
                        "op_labels": step_sup,
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }
                )
                + "\n"
            )

    dev_eval = evaluate_student(model, dev_rows)
    transfer_eval = evaluate_student(model, transfer_rows) if transfer_rows else None
    w_hash = hashlib.sha256(
        b"".join(v.detach().cpu().numpy().tobytes() for _, v in sorted(model.state_dict().items()))
    ).hexdigest()

    result = {
        "name": name,
        "supervision_mode": supervision_mode,
        "params": n_params,
        "train_worlds": len(train_rows),
        "updates": updates,
        "total_op_labels_supervised": total_op_labels,
        "total_recursive_visits": total_visits,
        "final_loss": round(losses_hist[-1], 5) if losses_hist else None,
        "wall_s": round(time.monotonic() - t0, 3),
        "weight_hash": w_hash,
        "dev": {k: v for k, v in dev_eval.items() if k != "cases"},
        "transfer_mod": {k: v for k, v in transfer_eval.items() if k != "cases"} if transfer_eval else None,
        "dev_cases": dev_eval["cases"],
        "transfer_cases": transfer_eval["cases"] if transfer_eval else [],
    }
    gym.dump(arm_dir / "result.json", result)
    return result


def run_tournament(
    roster_path: Path,
    harvest_path: Path,
    out_dir: Path,
    *,
    width: int = 48,
    updates: int = 60,
    batch_size: int = 6,
    seed: int = 17,
) -> dict[str, Any]:
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    proc = psutil.Process()
    t0 = time.monotonic()

    rows = json.loads(Path(roster_path).read_text(encoding="utf-8"))
    ng.audit_roster(rows)
    harvest_audit = ng.audit_harvest(rows, Path(harvest_path))

    train_all = [r for r in rows if r["split"] == "train"]
    dev_rows = [r for r in rows if r["split"] == "dev"]
    transfer_rows = [r for r in rows if r["split"] == "transfer_mod"]

    # Collect accepted teacher certificates
    by_id = {r["id"]: r for r in train_all}
    teacher_certs_by_id: dict[str, dict[str, Any]] = {}
    for line in Path(harvest_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        rid = rec["id"]
        if rid in by_id and rid not in teacher_certs_by_id:
            v = ng.verify(by_id[rid], rec["raw"])
            if rec.get("finish") != "length" and v["valid"]:
                teacher_certs_by_id[rid] = ng._extract_json_strict(rec["raw"])

    matched_rows = [r for r in train_all if r["id"] in teacher_certs_by_id]
    if not matched_rows:
        raise ValueError("No accepted teacher worlds in noncanonical harvest")

    certs_ana_full = [ng.solve_analytical(r) for r in train_all]
    certs_ana_matched = [ng.solve_analytical(r) for r in matched_rows]
    certs_teacher_matched = [teacher_certs_by_id[r["id"]] for r in matched_rows]
    certs_rand_valid = [ng.sample_random_valid(r, seed=seed) for r in matched_rows]

    # Matched supervision budget: compute exact step budget from the teacher-matched arm!
    # First measure how many op labels teacher_matched consumes in `updates` steps so analytic_matched_budgeted
    # receives the EXACT same op-label budget in addition to the full-update matched-root comparison!
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    arm_specs = [
        ("analytic_full", train_all, certs_ana_full, "trace", None),
        ("analytic_matched", matched_rows, certs_ana_matched, "trace", None),
        ("teacher_matched", matched_rows, certs_teacher_matched, "trace", None),
        ("random_valid_matched", matched_rows, certs_rand_valid, "trace", None),
        ("teacher_answer_only", matched_rows, certs_teacher_matched, "answer_only", None),
        ("shuffled_trace", matched_rows, certs_teacher_matched, "shuffle", None),
    ]

    results: dict[str, dict[str, Any]] = {}
    for name, tr, tc, mode, cap in arm_specs:
        results[name] = train_arm(
            name,
            tr,
            tc,
            dev_rows,
            transfer_rows,
            supervision_mode=mode,
            width=width,
            updates=updates,
            batch_size=batch_size,
            seed=seed,
            target_step_budget=cap,
            out_dir=out_dir,
        )

    # Add strict op-label-budget-matched analytical control (capped to exact teacher_matched op labels!)
    t_budget = results["teacher_matched"]["total_op_labels_supervised"]
    results["analytic_matched_equal_labels"] = train_arm(
        "analytic_matched_equal_labels",
        matched_rows,
        certs_ana_matched,
        dev_rows,
        transfer_rows,
        supervision_mode="trace",
        width=width,
        updates=updates,
        batch_size=batch_size,
        seed=seed,
        target_step_budget=t_budget,
        out_dir=out_dir,
    )

    paired = {}
    for a, b in (
        ("teacher_matched", "analytic_matched"),
        ("teacher_matched", "analytic_matched_equal_labels"),
        ("teacher_matched", "random_valid_matched"),
        ("teacher_matched", "teacher_answer_only"),
        ("teacher_matched", "shuffled_trace"),
        ("analytic_matched", "analytic_full"),
    ):
        ca, cb = results[a]["dev_cases"], results[b]["dev_cases"]
        root_diff = {x["world"]: int(x["valid"]) - int(y["valid"]) for x, y in zip(ca, cb)}
        len_diff = [x["length"] - y["length"] for x, y in zip(ca, cb)]
        paired[f"{a}-vs-{b}"] = {
            "validity_delta": round(sum(root_diff.values()) / max(1, len(root_diff)), 4),
            "mean_length_delta": round(sum(len_diff) / max(1, len(len_diff)), 3),
            "weight_hash_equal": results[a]["weight_hash"] == results[b]["weight_hash"],
            "root_validity_effects": root_diff,
        }

    summary = {
        "schema": "DORY-LDT-DISTILL-01-NONCANON-TOURNAMENT-v1",
        "evidence": "engineering_only" if harvest_audit["fixture"] else "development_only",
        "scientific_units_dev": len({r["world"] for r in dev_rows}),
        "scientific_units_transfer_mod": len({r["world"] for r in transfer_rows}),
        "confirmation_authorized": False,
        "harvest_audit": harvest_audit,
        "width": width,
        "updates": updates,
        "batch_size": batch_size,
        "seed": seed,
        "wall_s": round(time.monotonic() - t0, 3),
        "peak_rss_bytes": proc.memory_info().rss,
        "arms": {k: {ak: av for ak, av in v.items() if ak not in ("dev_cases", "transfer_cases")} for k, v in results.items()},
        "paired": paired,
    }
    gym.dump(out_dir / "summary.json", summary)
    print(json.dumps({k: v["dev"]["certificate_validity"] for k, v in results.items()}, indent=2))
    return summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--harvest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--updates", type=int, default=60)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--seed", type=int, default=17)
    a = p.parse_args()
    run_tournament(a.roster, a.harvest, a.out, width=a.width, updates=a.updates, batch_size=a.batch, seed=a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
