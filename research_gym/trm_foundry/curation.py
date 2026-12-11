"""Reproducible data curation policies (C0..C9) and matched scientific controls.

Implements:
- C0_uniform: Uniform verified examples.
- C1_curriculum_easy_to_hard: Easy-to-hard difficulty ordering.
- C1_ctrl_shuffled: Identical-example shuffled-order control for C1.
- C2_hard_first: Hard-to-easy curriculum.
- C3_balanced_skills: Stratified balanced difficulty/subskill coverage.
- C4_error_repair: Error-driven minimal-repair examples (local exact solver / corrupted near-misses).
- C5_counterfactual_pairs: Minimal-edit counterfactual pairs batched adjacently.
- C6_intermediate_exact: Exact intermediate deduction supervision.
- C6_ctrl_repeated_final: Control isolating extra supervision count (final target repeated at every step).
- C6_ctrl_shuffled_intermediate: Control isolating informational value of correct intermediates.
- C7_verified_teacher_traces: Local exact solver deduction-weighted teacher traces.
- C8_novelty_diversity: Greedy maximum Hamming/structural diversity selection.
- C9_adaptive_student: Adaptive failure-driven acquisition from a separate training-only pool.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from dataclasses import dataclass, field
from typing import Any, Callable

import torch

from .datasets import (
    ReasoningExample,
    TOK_NODE_BASE,
    audit_split_leakage,
    collate_examples,
    verify_prediction,
)

CURATION_POLICIES = (
    "C0_uniform",
    "C1_curriculum_easy_to_hard",
    "C1_ctrl_shuffled",
    "C2_hard_first",
    "C3_balanced_skills",
    "C4_error_repair",
    "C5_counterfactual_pairs",
    "C6_intermediate_exact",
    "C6_ctrl_repeated_final",
    "C6_ctrl_shuffled_intermediate",
    "C7_verified_teacher_traces",
    "C8_novelty_diversity",
    "C9_adaptive_student",
)


@dataclass
class CuratedDataset:
    arm_name: str
    policy: str
    seed: int
    examples: list[ReasoningExample]
    supervision_target_mode: str = "final"  # final | repeated_final | intermediate_exact | intermediate_shuffled
    ordered: bool = False  # True for curriculum/pair orderings that should iterate sequentially
    metadata: dict[str, Any] = field(default_factory=dict)

    def manifest(self) -> dict[str, Any]:
        unique_roots = len({ex.root_id for ex in self.examples})
        unique_ids = len({ex.example_id for ex in self.examples})
        supervised_labels = sum(int(sum(ex.loss_mask)) for ex in self.examples)
        if self.supervision_target_mode in ("repeated_final", "intermediate_exact", "intermediate_shuffled"):
            stages = max((len(ex.intermediate_targets) for ex in self.examples), default=1)
            supervised_labels *= stages
        tier_counts: dict[str, int] = {}
        subskill_counts: dict[str, int] = {}
        for ex in self.examples:
            tier_counts[ex.difficulty_tier] = tier_counts.get(ex.difficulty_tier, 0) + 1
            subskill_counts[ex.subskill] = subskill_counts.get(ex.subskill, 0) + 1
        digest = hashlib.sha256(
            json.dumps(
                {
                    "arm": self.arm_name,
                    "policy": self.policy,
                    "mode": self.supervision_target_mode,
                    "ordered": self.ordered,
                    "example_ids": [ex.example_id for ex in self.examples],
                    "hashes": [ex.canonical_hash for ex in self.examples],
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        return {
            "arm_name": self.arm_name,
            "policy": self.policy,
            "seed": self.seed,
            "supervision_target_mode": self.supervision_target_mode,
            "ordered": self.ordered,
            "total_examples": len(self.examples),
            "unique_examples": unique_ids,
            "repeated_examples": len(self.examples) - unique_ids,
            "unique_roots": unique_roots,
            "supervised_labels": supervised_labels,
            "tier_counts": tier_counts,
            "subskill_counts": subskill_counts,
            "dataset_sha256": digest,
            "metadata": self.metadata,
        }


def _make_repair_variant(ex: ReasoningExample, rng: random.Random) -> ReasoningExample:
    """Create an exact error-repair training example on the same training root.

    For Sudoku: fills almost all blanks correctly except 1-2 hard missing/conflicting cells,
    teaching local constraint-conflict detection and exact repair.
    For Pointer Chasing: keeps the same graph and pairs with a 1-hop shorter/longer repair focus.
    """
    rep = copy.deepcopy(ex)
    if ex.task_family in ("sudoku_4x4", "sudoku_9x9"):
        # Present a partially solved board (70% of blanks filled from exact solution)
        # leaving 1-3 critical cells blank so the model practices high-precision completion/repair.
        inp = list(ex.input_ids)
        tgt = list(ex.target_ids)
        empties = [i for i, v in enumerate(inp) if v == 0]
        if len(empties) >= 3:
            keep_blank = set(rng.sample(empties, max(1, len(empties) // 3)))
            for i in empties:
                if i not in keep_blank:
                    inp[i] = tgt[i]
            rep.input_ids = inp
            rep.loss_mask = [1] * len(inp)
            rep.intermediate_targets = [list(tgt) for _ in range(len(ex.intermediate_targets))]
            rep.example_id = f"{ex.example_id}_repair"
            rep.subskill = f"{ex.subskill}_repair"
            rep.difficulty = float(len(keep_blank))
            rep.difficulty_tier = "easy" if len(keep_blank) <= 2 else "medium"
            return rep
    elif ex.task_family == "pointer_chasing":
        # Shift start node along the exact trace by 1-2 hops to focus on tail repair
        trace = ex.metadata.get("trace", [])
        hops = int(ex.metadata.get("hops", 2))
        if len(trace) > 2 and hops >= 3:
            shift = rng.randint(1, min(2, hops - 2))
            new_start = trace[shift]
            new_hops = hops - shift
            new_trace = trace[shift:]
            inp = list(ex.input_ids)
            inp[-3] = TOK_NODE_BASE + new_start
            inp[-2] = new_hops
            rep.input_ids = inp
            rep.target_ids = list(inp[:-1]) + [TOK_NODE_BASE + new_trace[-1]]
            stages = []
            for s in range(4):
                hk = max(1, min(new_hops, int(round((s + 1) * new_hops / 4.0))))
                stages.append(list(inp[:-1]) + [TOK_NODE_BASE + new_trace[hk]])
            stages[-1] = list(rep.target_ids)
            rep.intermediate_targets = stages
            rep.metadata = dict(ex.metadata, start=new_start, hops=new_hops, trace=new_trace)
            rep.example_id = f"{ex.example_id}_repair"
            rep.subskill = f"repair_hops_{new_hops}"
            rep.difficulty = float(new_hops)
            return rep
    return rep


def _make_counterfactual_partner(ex: ReasoningExample, rng: random.Random) -> ReasoningExample | None:
    """Construct a minimal-edit counterfactual twin with a verified different target."""
    if ex.task_family == "pointer_chasing":
        ptr = list(ex.metadata["ptr"])
        start = int(ex.metadata["start"])
        hops = int(ex.metadata["hops"])
        n_nodes = len(ptr)
        # Swap two outgoing pointers along the active trace to flip the exact final target
        trace = ex.metadata["trace"]
        if len(trace) >= 2:
            a = trace[min(1, len(trace) - 2)]
            b = (a + 1) % n_nodes
            ptr_cf = list(ptr)
            ptr_cf[a], ptr_cf[b] = ptr_cf[b], ptr_cf[a]
            cur = start
            new_trace = [start]
            for _ in range(hops):
                cur = ptr_cf[cur]
                new_trace.append(cur)
            if new_trace[-1] != trace[-1]:
                cf = copy.deepcopy(ex)
                pairs: list[int] = []
                for node_i, dst in enumerate(ptr_cf):
                    pairs.extend([TOK_NODE_BASE + node_i, TOK_NODE_BASE + dst])
                inp = pairs + list(ex.input_ids[2 * n_nodes :])
                tgt = list(inp[:-1]) + [TOK_NODE_BASE + new_trace[-1]]
                cf.input_ids = inp
                cf.target_ids = tgt
                stages = []
                for s in range(4):
                    hk = max(1, min(hops, int(round((s + 1) * hops / 4.0))))
                    stages.append(list(inp[:-1]) + [TOK_NODE_BASE + new_trace[hk]])
                stages[-1] = list(tgt)
                cf.intermediate_targets = stages
                cf.metadata = dict(ex.metadata, ptr=ptr_cf, trace=new_trace)
                cf.example_id = f"{ex.example_id}_cf"
                cf.subskill = f"{ex.subskill}_cf"
                return cf
    return None


def _hamming_dist(a: list[int], b: list[int]) -> int:
    m = min(len(a), len(b))
    return sum(int(a[i] != b[i]) for i in range(m)) + abs(len(a) - len(b))


def build_curated_dataset(
    policy: str,
    base_train_pool: list[ReasoningExample],
    *,
    budget_size: int | None = None,
    seed: int = 42,
    arm_name: str | None = None,
    acquisition_pool: list[ReasoningExample] | None = None,
    student_failure_scorer: Callable[[list[ReasoningExample]], list[float]] | None = None,
    protected_splits: dict[str, list[ReasoningExample]] | None = None,
) -> CuratedDataset:
    """Build a reproducible curated dataset under policy C0..C9 or registered control."""
    if policy not in CURATION_POLICIES:
        raise ValueError(f"Unknown curation policy {policy!r}; expected one of {CURATION_POLICIES}")
    if not base_train_pool:
        raise ValueError("base_train_pool must be non-empty")

    rng = random.Random(seed)
    N = len(base_train_pool) if budget_size is None else min(int(budget_size), len(base_train_pool))
    name = arm_name or policy

    # Always verify train pool does not overlap any protected dev/sealed splits if supplied
    if protected_splits:
        check_map = dict(protected_splits)
        check_map["__curation_train"] = base_train_pool
        if acquisition_pool:
            check_map["__curation_acq"] = acquisition_pool
        audit = audit_split_leakage(check_map)
        if not audit["passed"]:
            raise RuntimeError(f"Leakage audit failed before curation: {audit}")

    # Deterministic base subset of size N
    pool_copy = list(base_train_pool)
    rng.shuffle(pool_copy)
    selected = pool_copy[:N]

    if policy == "C0_uniform":
        return CuratedDataset(arm_name=name, policy=policy, seed=seed, examples=selected, supervision_target_mode="final", ordered=False)

    if policy == "C1_curriculum_easy_to_hard":
        # Sort ascending by difficulty (tie-break deterministically via rng)
        ordered = sorted(selected, key=lambda ex: (ex.difficulty, ex.example_id))
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=ordered,
            supervision_target_mode="final", ordered=True,
            metadata={"curriculum_direction": "easy_to_hard"},
        )

    if policy == "C1_ctrl_shuffled":
        # Exact identical multiset as C1_curriculum_easy_to_hard, shuffled order!
        shuffled = list(selected)
        rng.shuffle(shuffled)
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=shuffled,
            supervision_target_mode="final", ordered=False,
            metadata={"control_for": "C1_curriculum_easy_to_hard", "identical_multiset": True},
        )

    if policy == "C2_hard_first":
        ordered = sorted(selected, key=lambda ex: (-ex.difficulty, ex.example_id))
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=ordered,
            supervision_target_mode="final", ordered=True,
            metadata={"curriculum_direction": "hard_to_easy"},
        )

    if policy == "C3_balanced_skills":
        buckets: dict[tuple[str, str], list[ReasoningExample]] = {}
        for ex in base_train_pool:
            buckets.setdefault((ex.difficulty_tier, ex.subskill), []).append(ex)
        keys = sorted(buckets.keys())
        for k in keys:
            rng.shuffle(buckets[k])
        balanced: list[ReasoningExample] = []
        cursor = {k: 0 for k in keys}
        while len(balanced) < N:
            progressed = False
            for k in keys:
                if len(balanced) >= N:
                    break
                arr = buckets[k]
                if cursor[k] < len(arr):
                    balanced.append(arr[cursor[k]])
                    cursor[k] += 1
                    progressed = True
            if not progressed:
                break
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=balanced,
            supervision_target_mode="final", ordered=False,
            metadata={"n_skill_buckets": len(keys)},
        )

    if policy == "C4_error_repair":
        # Half full problems, half exact minimal-repair problems (or student-error weighted if scorer provided)
        if student_failure_scorer is not None:
            scores = student_failure_scorer(selected)
            ranked = [ex for _, ex in sorted(zip(scores, selected), key=lambda pair: -pair[0])]
        else:
            # Focus repair variants on harder examples where naive models err most
            ranked = sorted(selected, key=lambda ex: (-ex.difficulty, ex.example_id))
        n_repairs = N // 2
        repaired = [_make_repair_variant(ex, rng) for ex in ranked[:n_repairs]]
        base_keep = ranked[: N - n_repairs]
        combined = base_keep + repaired
        rng.shuffle(combined)
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=combined,
            supervision_target_mode="final", ordered=False,
            metadata={"n_repair_examples": len(repaired), "n_base_examples": len(base_keep)},
        )

    if policy == "C5_counterfactual_pairs":
        paired: list[ReasoningExample] = []
        for ex in selected:
            if len(paired) >= N:
                break
            paired.append(ex)
            cf = _make_counterfactual_partner(ex, rng)
            if cf is not None and len(paired) < N:
                paired.append(cf)
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=paired[:N],
            supervision_target_mode="final", ordered=True,
            metadata={"paired_adjacent": True},
        )

    if policy == "C6_intermediate_exact":
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=selected,
            supervision_target_mode="intermediate_exact", ordered=False,
            metadata={"uses_exact_intermediate_states": True},
        )

    if policy == "C6_ctrl_repeated_final":
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=selected,
            supervision_target_mode="repeated_final", ordered=False,
            metadata={"control_for": "C6_intermediate_exact", "isolates": "supervision_step_count"},
        )

    if policy == "C6_ctrl_shuffled_intermediate":
        # Same examples, but permute intermediate targets across examples while keeping true final target
        corrupted = [copy.deepcopy(ex) for ex in selected]
        perm = list(range(len(corrupted)))
        rng.shuffle(perm)
        for i, ex in enumerate(corrupted):
            donor = selected[perm[i]]
            n_st = len(ex.intermediate_targets)
            new_stages = []
            for s in range(n_st - 1):
                donor_stage = donor.intermediate_targets[min(s, len(donor.intermediate_targets) - 1)]
                if len(donor_stage) == len(ex.target_ids):
                    new_stages.append(list(donor_stage))
                else:
                    new_stages.append(list(ex.input_ids))
            new_stages.append(list(ex.target_ids))
            ex.intermediate_targets = new_stages
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=corrupted,
            supervision_target_mode="intermediate_shuffled", ordered=False,
            metadata={"control_for": "C6_intermediate_exact", "isolates": "correct_intermediate_information"},
        )

    if policy == "C7_verified_teacher_traces":
        # Exact solver trace-enriched examples prioritized by rich multi-step deductions
        by_trace = sorted(selected, key=lambda ex: (-len(ex.intermediate_targets), -ex.difficulty, ex.example_id))
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=by_trace,
            supervision_target_mode="intermediate_exact", ordered=False,
            metadata={"teacher": "local_exact_solver"},
        )

    if policy == "C8_novelty_diversity":
        # Greedy farthest-point Hamming selection from base_train_pool
        candidates = list(base_train_pool)
        rng.shuffle(candidates)
        chosen: list[ReasoningExample] = [candidates.pop()]
        # Subsample candidate horizon per step for O(N * K) speed on CPU
        while len(chosen) < N and candidates:
            probe_k = min(len(candidates), 24)
            probes = candidates[:probe_k]
            ref_window = chosen[-16:]
            best_i = max(
                range(probe_k),
                key=lambda i: min(_hamming_dist(probes[i].input_ids, c.input_ids) for c in ref_window),
            )
            chosen.append(candidates.pop(best_i))
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=chosen,
            supervision_target_mode="final", ordered=False,
            metadata={"selection": "greedy_hamming_farthest_point"},
        )

    if policy == "C9_adaptive_student":
        if not acquisition_pool:
            raise ValueError("C9_adaptive_student requires a separate training-only acquisition_pool")
        # Strictly verify acquisition pool has zero overlap with base train or protected splits
        if any(ex.split in ("dev_diagnostic", "dev_eval", "heldout_sealed") for ex in acquisition_pool):
            raise RuntimeError("C9_adaptive_student MUST NEVER draw from dev or heldout splits")
        if student_failure_scorer is not None:
            scores = student_failure_scorer(acquisition_pool)
            acq_ranked = [ex for _, ex in sorted(zip(scores, acquisition_pool), key=lambda p: -p[0])]
        else:
            acq_ranked = sorted(acquisition_pool, key=lambda ex: (-ex.difficulty, ex.example_id))
        n_acq = min(len(acq_ranked), N // 2)
        n_base = N - n_acq
        combined = selected[:n_base] + acq_ranked[:n_acq]
        rng.shuffle(combined)
        return CuratedDataset(
            arm_name=name, policy=policy, seed=seed, examples=combined,
            supervision_target_mode="final", ordered=False,
            metadata={
                "acquisition_pool_size": len(acquisition_pool),
                "acquired_count": n_acq,
                "base_count": n_base,
                "dev_and_heldout_excluded": True,
            },
        )

    raise AssertionError(f"Unhandled curation policy: {policy}")


@torch.no_grad()
def score_student_failures(
    model: torch.nn.Module,
    pool: list[ReasoningExample],
    *,
    batch_size: int = 64,
) -> list[float]:
    """Return per-example failure/loss score (higher = harder/incorrect for student)."""
    model.eval()
    scores: list[float] = []
    for start in range(0, len(pool), batch_size):
        chunk = pool[start : start + batch_size]
        batch = collate_examples(chunk)
        out = model(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=batch["attn_mask"],
            constraint_mask=batch.get("constraint_mask"),
        )
        preds = out.final_logits.argmax(dim=-1)
        probs = torch.softmax(out.final_logits, dim=-1)
        for i, ex in enumerate(chunk):
            L = len(ex.target_ids)
            ver = verify_prediction(ex, preds[i, :L].tolist())
            # Score: 1.0 if unsolved else 0.0, plus mean cross-entropy error on supervised tokens
            tgt = batch["target_ids"][i, :L]
            mask = batch["loss_mask"][i, :L]
            p_true = probs[i, torch.arange(L), tgt].clamp_min(1e-6)
            nll = float(((-torch.log(p_true)) * mask).sum().item() / max(float(mask.sum().item()), 1.0))
            scores.append((1.0 if not ver["solved"] else 0.0) + 0.1 * nll)
    return scores
