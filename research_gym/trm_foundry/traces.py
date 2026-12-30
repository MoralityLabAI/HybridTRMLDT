"""Per-recursion reasoning trace collector and 2D (checkpoint x recursion) learning atlas."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .datasets import ReasoningExample, collate_examples, verify_prediction


@torch.no_grad()
def collect_reasoning_traces(
    model: torch.nn.Module,
    panel: list[ReasoningExample],
    *,
    checkpoint_step: int,
    supervision_steps: int | None = None,
    t_cycles: int | None = None,
    record_inner_traces: bool = False,
    full_activation_count: int = 8,
    activation_save_path: Path | None = None,
) -> dict[str, Any]:
    """Record y and z dynamics, verifier progress, recovery/corruption, and halting at every step."""
    model.eval()
    batch = collate_examples(panel)
    out = model(
        batch["input_ids"],
        task_ids=batch["task_ids"],
        attn_mask=batch["attn_mask"],
        constraint_mask=batch.get("constraint_mask"),
        supervision_steps=supervision_steps,
        t_cycles=t_cycles,
        record_trace=True,
        record_inner_traces=record_inner_traces,
        capture_states=True,
    )

    B = len(panel)
    traces = out.traces
    R = len(traces)
    if R == 0:
        raise RuntimeError("Model produced zero recursion traces")

    # Optionally persist full (y, z) activations for the small preregistered sample outside Git
    act_path_str: str | None = None
    if activation_save_path is not None and full_activation_count > 0:
        k = min(B, full_activation_count)
        act_path = Path(activation_save_path)
        act_path.parent.mkdir(parents=True, exist_ok=True)
        y_stack = torch.stack([t.y_state[:k].cpu() for t in traces if t.y_state is not None], dim=0)
        z_stack = torch.stack([t.z_state[:k].cpu() for t in traces if t.z_state is not None], dim=0)
        torch.save(
            {
                "checkpoint_step": checkpoint_step,
                "example_ids": [ex.example_id for ex in panel[:k]],
                "root_ids": [ex.root_id for ex in panel[:k]],
                "y_states": y_stack,  # [R, k, L, D]
                "z_states": z_stack,  # [R, k, L, D]
            },
            act_path,
        )
        act_path_str = str(act_path)

    per_step_summary: list[dict[str, Any]] = []
    # Track per-example history across recursion steps
    first_correct_step: list[int | None] = [None] * B
    lost_correctness_after_solve: list[bool] = [False] * B
    prev_cell_correct: list[list[bool]] | None = None
    prev_y: torch.Tensor | None = None
    prev_z: torch.Tensor | None = None

    for r_idx, tr in enumerate(traces):
        logits = tr.logits  # [B, L, V]
        assert logits is not None
        probs = F.softmax(logits.float(), dim=-1)
        preds = logits.argmax(dim=-1)  # [B, L]
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)  # [B, L]
        conf = probs.max(dim=-1).values  # [B, L]
        halt_prob = torch.sigmoid(tr.halt_logit.float()) if tr.halt_logit is not None else torch.zeros(B)

        solved_flags: list[int] = []
        violations_list: list[int] = []
        cell_accs: list[float] = []
        inter_aligns: list[float] = []
        cur_cell_correct: list[list[bool]] = []
        rec_num = 0
        rec_den = 0
        cor_num = 0
        cor_den = 0
        ent_vals: list[float] = []
        conf_vals: list[float] = []

        for i, ex in enumerate(panel):
            L = len(ex.target_ids)
            pred_seq = preds[i, :L].tolist()
            ver = verify_prediction(ex, pred_seq)
            is_solved = bool(ver["solved"])
            solved_flags.append(1 if is_solved else 0)
            violations_list.append(int(ver.get("total_violations", 0)))

            if is_solved and first_correct_step[i] is None:
                first_correct_step[i] = r_idx
            elif (not is_solved) and first_correct_step[i] is not None:
                lost_correctness_after_solve[i] = True

            # Cell-level accuracy, recovery, and corruption on supervised mask positions
            scored_pos = [p for p, m in enumerate(ex.loss_mask) if m > 0]
            if not scored_pos:
                scored_pos = list(range(L))
            flags = [pred_seq[p] == ex.target_ids[p] for p in scored_pos]
            cur_cell_correct.append(flags)
            cell_accs.append(sum(flags) / len(flags))

            # Alignment with exact intermediate solver state at corresponding stage
            n_stages = len(ex.intermediate_targets)
            stage_idx = min(n_stages - 1, int(r_idx * n_stages / max(R, 1)))
            stage_tgt = ex.intermediate_targets[stage_idx]
            inter_aligns.append(sum(pred_seq[p] == stage_tgt[p] for p in scored_pos) / len(scored_pos))

            ent_vals.append(float(ent[i, scored_pos].mean().item()))
            conf_vals.append(float(conf[i, scored_pos].mean().item()))

            if prev_cell_correct is not None:
                for prev_ok, cur_ok in zip(prev_cell_correct[i], flags):
                    if not prev_ok:
                        rec_den += 1
                        if cur_ok:
                            rec_num += 1
                    else:
                        cor_den += 1
                        if not cur_ok:
                            cor_num += 1

        # State displacement & cosine similarity (distinguishing genuine reasoning vs contraction/drift)
        y_cur = tr.y_state.float() if tr.y_state is not None else None
        z_cur = tr.z_state.float() if tr.z_state is not None else None
        y_disp = z_disp = y_rel_disp = z_rel_disp = 0.0
        y_cos = z_cos = 1.0
        y_norm = float(y_cur.norm(dim=-1).mean().item()) if y_cur is not None else 0.0
        z_norm = float(z_cur.norm(dim=-1).mean().item()) if z_cur is not None else 0.0
        if prev_y is not None and y_cur is not None:
            dy = (y_cur - prev_y).norm(dim=-1)
            py = prev_y.norm(dim=-1).clamp_min(1e-8)
            y_disp = float(dy.mean().item())
            y_rel_disp = float((dy / py).mean().item())
            y_cos = float(F.cosine_similarity(y_cur, prev_y, dim=-1).mean().item())
        if prev_z is not None and z_cur is not None:
            dz = (z_cur - prev_z).norm(dim=-1)
            pz = prev_z.norm(dim=-1).clamp_min(1e-8)
            z_disp = float(dz.mean().item())
            z_rel_disp = float((dz / pz).mean().item())
            z_cos = float(F.cosine_similarity(z_cur, prev_z, dim=-1).mean().item())

        per_step_summary.append({
            "recursion_step": r_idx,
            "raw_step_idx": tr.step_idx,
            "sup_step": tr.sup_step,
            "cycle_idx": tr.cycle_idx,
            "kind": tr.kind,
            "exact_acc": round(sum(solved_flags) / B, 5),
            "cell_acc": round(sum(cell_accs) / B, 5),
            "mean_violations": round(sum(violations_list) / B, 4),
            "intermediate_verifier_align": round(sum(inter_aligns) / B, 5),
            "correct_cell_recovery_rate": round(rec_num / rec_den, 5) if rec_den > 0 else 0.0,
            "correct_cell_corruption_rate": round(cor_num / cor_den, 5) if cor_den > 0 else 0.0,
            "mean_entropy": round(sum(ent_vals) / B, 5),
            "mean_confidence": round(sum(conf_vals) / B, 5),
            "mean_halt_prob": round(float(halt_prob.mean().item()), 5),
            "y_norm": round(y_norm, 4),
            "z_norm": round(z_norm, 4),
            "y_displacement": round(y_disp, 5),
            "z_displacement": round(z_disp, 5),
            "y_rel_displacement": round(y_rel_disp, 5),
            "z_rel_displacement": round(z_rel_disp, 5),
            "y_cosine_prev": round(y_cos, 5),
            "z_cosine_prev": round(z_cos, 5),
        })

        prev_cell_correct = cur_cell_correct
        prev_y = y_cur
        prev_z = z_cur

    # Distinguish genuine reasoning progress from generic contraction/saturation/drift
    acc_gain = per_step_summary[-1]["exact_acc"] - per_step_summary[0]["exact_acc"]
    cell_gain = per_step_summary[-1]["cell_acc"] - per_step_summary[0]["cell_acc"]
    viol_drop = per_step_summary[0]["mean_violations"] - per_step_summary[-1]["mean_violations"]
    mean_y_rel = sum(s["y_rel_displacement"] for s in per_step_summary[1:]) / max(R - 1, 1)
    if acc_gain >= 0.03 or (cell_gain >= 0.03 and viol_drop > 0.0):
        dynamics_regime = "genuine_reasoning_progress"
    elif mean_y_rel < 0.03:
        dynamics_regime = "contraction_or_saturation"
    elif acc_gain < -0.02 or cell_gain < -0.02:
        dynamics_regime = "destructive_drift"
    else:
        dynamics_regime = "neutral_or_pre_emergence_drift"

    ever_solved = sum(1 for x in first_correct_step if x is not None)
    regressed = sum(1 for x in lost_correctness_after_solve if x)
    mean_first = (
        sum(x for x in first_correct_step if x is not None) / ever_solved if ever_solved > 0 else None
    )

    return {
        "checkpoint_step": int(checkpoint_step),
        "panel_size": B,
        "splits_in_panel": sorted({ex.split for ex in panel}),
        "n_recursion_steps": R,
        "activation_sample_path": act_path_str,
        "ever_solved_rate": round(ever_solved / B, 5),
        "regression_after_solve_rate": round(regressed / B, 5),
        "mean_first_correct_step": round(mean_first, 3) if mean_first is not None else None,
        "recursion_exact_gain": round(acc_gain, 5),
        "recursion_cell_gain": round(cell_gain, 5),
        "violation_reduction": round(viol_drop, 4),
        "dynamics_regime": dynamics_regime,
        "steps": per_step_summary,
    }


def build_2d_learning_atlas(checkpoint_traces: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble the 2D (checkpoint x recursion_step) learning atlas matrices."""
    ordered = sorted(checkpoint_traces, key=lambda d: d["checkpoint_step"])
    ckpts = [int(d["checkpoint_step"]) for d in ordered]
    n_rec = max((len(d["steps"]) for d in ordered), default=0)

    def _matrix(metric: str) -> list[list[float]]:
        mat = []
        for d in ordered:
            row = [float(s.get(metric, 0.0)) for s in d["steps"]]
            while len(row) < n_rec:
                row.append(row[-1] if row else 0.0)
            mat.append(row)
        return mat

    onset_step: int | None = None
    for d in ordered:
        if d.get("recursion_exact_gain", 0.0) >= 0.05 or d.get("recursion_cell_gain", 0.0) >= 0.05:
            onset_step = int(d["checkpoint_step"])
            break

    return {
        "schema": "trm_foundry.learning_atlas_2d.v1",
        "checkpoint_steps": ckpts,
        "recursion_steps": list(range(n_rec)),
        "recursion_benefit_onset_step": onset_step,
        "dynamics_regimes": [d.get("dynamics_regime") for d in ordered],
        "matrices": {
            "exact_acc": _matrix("exact_acc"),
            "cell_acc": _matrix("cell_acc"),
            "mean_violations": _matrix("mean_violations"),
            "correct_cell_recovery_rate": _matrix("correct_cell_recovery_rate"),
            "correct_cell_corruption_rate": _matrix("correct_cell_corruption_rate"),
            "y_rel_displacement": _matrix("y_rel_displacement"),
            "z_rel_displacement": _matrix("z_rel_displacement"),
            "y_cosine_prev": _matrix("y_cosine_prev"),
            "z_cosine_prev": _matrix("z_cosine_prev"),
            "mean_entropy": _matrix("mean_entropy"),
            "mean_halt_prob": _matrix("mean_halt_prob"),
            "intermediate_verifier_align": _matrix("intermediate_verifier_align"),
        },
        "per_checkpoint_summaries": [
            {
                "checkpoint_step": int(d["checkpoint_step"]),
                "step0_exact": d["steps"][0]["exact_acc"],
                "final_exact": d["steps"][-1]["exact_acc"],
                "recursion_exact_gain": d["recursion_exact_gain"],
                "ever_solved_rate": d["ever_solved_rate"],
                "regression_after_solve_rate": d["regression_after_solve_rate"],
                "dynamics_regime": d["dynamics_regime"],
            }
            for d in ordered
        ],
    }
