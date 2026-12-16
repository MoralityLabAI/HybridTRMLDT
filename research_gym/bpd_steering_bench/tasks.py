"""Verified task bundles, sound initial lattices, and counterfactual donor-pair builders.

Strictly respects TRM-FOUNDRY-01/02 split isolation and NEVER reads or generates
``heldout_sealed`` examples.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from research_gym.trm_foundry.datasets import (
    SPLIT_ROOT_OFFSETS,
    TASK_ID_MAP,
    TOK_FALSE,
    TOK_NODE_BASE,
    TOK_QUERY,
    TOK_SEP,
    TOK_TRUE,
    VOCAB_SIZE,
    ReasoningExample,
    _horn_closure_rounds,
    audit_split_leakage,
    collate_examples,
    generate_dataset,
    verify_formal_deduction,
    verify_prediction,
)

SUPPORTED_TASKS = ("sudoku_4x4", "horn_lattice", "formal_deduction", "boolean_world_repair", "pointer_chasing")

_HORN_SPLIT_BUCKETS = {
    "train": (0, 50),
    "acquisition_pool": (50, 65),
    "dev_diagnostic": (65, 75),
    "dev_eval": (75, 88),
    "heldout_sealed": (88, 100),
}


def generate_horn_lattice(
    split: str,
    count: int,
    *,
    n_atoms: int = 8,
    n_rules: int = 8,
    min_depth: int = 2,
    seed_offset: int = 0,
) -> list[ReasoningExample]:
    """Generate non-trivial multi-hop Horn-clause lattice closure problems (``depth >= min_depth``).

    Guarantees:
    - 0% trivial depth-0 examples (predicting initial facts alone scores 0.000).
    - Balanced difficulty across depths 2, 3, and 4+ via explicit chained rule construction + distractors.
    - Disjoint canonical-hash modulo buckets + disjoint root offsets across splits.
    """
    b_lo, b_hi = _HORN_SPLIT_BUCKETS[split]
    offset = SPLIT_ROOT_OFFSETS[split] + seed_offset * 100_000
    examples: list[ReasoningExample] = []
    seen_hashes: set[str] = set()

    for idx in range(count):
        root_num = offset + idx
        target_depth = [2, 3, 4][idx % 3]
        if target_depth < min_depth:
            target_depth = min_depth
        seed_hex = _sha256_str(f"horn_lattice|{split}|{root_num}|{seed_offset}")
        rng = random.Random(int(seed_hex[:16], 16))

        for _attempt in range(512):
            # Pick a random permutation of atoms to build a genuine multi-hop chain of length `target_depth`
            perm = list(range(n_atoms))
            rng.shuffle(perm)
            # 2 initial facts trigger the chain
            facts = sorted(perm[:2])
            rules: list[tuple[int, int, int]] = []
            known = list(facts)
            # Build exact chain of `target_depth` sequential Horn firings
            chain_heads: list[int] = []
            prev_head = known[-1]
            next_ptr = 2
            for step_d in range(target_depth):
                if next_ptr >= n_atoms:
                    break
                head = perm[next_ptr]
                next_ptr += 1
                partner = rng.choice(known[:-1] if len(known) > 1 else known)
                a, b = (prev_head, partner) if rng.random() < 0.5 else (partner, prev_head)
                rules.append((a, b, head))
                chain_heads.append(head)
                known.append(head)
                prev_head = head

            # Fill remaining rules with realistic distractor / non-firing or parallel rules
            # (never short-circuiting the chain depth below target_depth!)
            unused = [u for u in perm if u not in known]
            while len(rules) < n_rules:
                if unused and rng.random() < 0.70:
                    # Unfired rule requiring an unprovable atom in its premise
                    u_atom = rng.choice(unused)
                    other = rng.choice([x for x in range(n_atoms) if x != u_atom])
                    head_pool = [x for x in range(n_atoms) if x not in (u_atom, other)]
                    h = rng.choice(head_pool)
                    a, b = (u_atom, other) if rng.random() < 0.5 else (other, u_atom)
                else:
                    a, b, h = rng.sample(range(n_atoms), 3)
                cand = (a, b, h)
                if cand not in rules:
                    rules.append(cand)

            rng.shuffle(rules)
            rounds = _horn_closure_rounds(set(facts), rules)
            depth = len(rounds) - 1
            if depth < min_depth or len(rounds[-1]) == len(facts):
                continue

            chash = _sha256_str(json.dumps({"facts": facts, "rules": sorted(rules)}, separators=(",", ":")))[:24]
            bucket = int(chash[:8], 16) % 100
            if not (b_lo <= bucket < b_hi) or chash in seen_hashes:
                continue

            seen_hashes.add(chash)
            fact_toks = [TOK_TRUE if a in facts else TOK_FALSE for a in range(n_atoms)]
            rule_toks: list[int] = []
            for a, b, h in rules:
                rule_toks.extend([TOK_NODE_BASE + a, TOK_NODE_BASE + b, TOK_NODE_BASE + h])
            prefix = fact_toks + [TOK_SEP] + rule_toks + [TOK_SEP]
            final_closure = rounds[-1]
            tgt_tail = [TOK_TRUE if a in final_closure else TOK_FALSE for a in range(n_atoms)]
            inp = prefix + [TOK_QUERY] * n_atoms
            tgt = prefix + tgt_tail
            lmask = [0] * len(prefix) + [1] * n_atoms

            stages: list[list[int]] = []
            for s in range(4):
                r_idx = min(len(rounds) - 1, int(round((s + 1) * len(rounds) / 4.0)) - 1)
                r_set = rounds[max(0, r_idx)]
                stages.append(prefix + [TOK_TRUE if a in r_set else TOK_FALSE for a in range(n_atoms)])
            stages[-1] = list(tgt)

            meta = {"n_atoms": n_atoms, "facts": facts, "rules": [list(r) for r in rules], "depth": depth}
            ver = verify_formal_deduction(meta, tgt)
            assert ver["solved"]
            tier = "easy" if depth == 2 else ("medium" if depth == 3 else "hard")
            examples.append(
                ReasoningExample(
                    example_id=f"hl_{split}_{idx:05d}_{chash[:8]}",
                    root_id=f"hl_root_{root_num}",
                    task_family="formal_deduction",  # exact verifier compatibility!
                    task_id=TASK_ID_MAP["formal_deduction"],
                    split=split,
                    difficulty=float(depth),
                    difficulty_tier=tier,
                    input_ids=inp,
                    target_ids=tgt,
                    loss_mask=lmask,
                    intermediate_targets=stages,
                    constraint_mask=None,
                    verifier_passed=True,
                    canonical_hash=chash,
                    subskill=f"horn_depth_{depth}",
                    metadata=meta,
                )
            )
            break
        else:
            raise RuntimeError(f"Failed to sample horn_lattice example {idx} for split {split}")
    return examples


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def compute_sound_initial_lattice(example: ReasoningExample) -> list[list[bool]]:
    """Compute a strictly sound initial candidate lattice from INPUT tokens/clauses only.

    Guarantees:
    1. Depends exclusively on observable inputs (never inspects ``target_ids``).
    2. For every supervised position, the gold target token is allowed (verified in tests).
    """
    L = len(example.input_ids)
    if example.task_family == "sudoku_4x4" and example.constraint_mask is not None:
        return [list(row) for row in example.constraint_mask]

    masks: list[list[bool]] = []
    if example.task_family == "formal_deduction":
        n_atoms = int(example.metadata["n_atoms"])
        facts = set(int(f) for f in example.metadata["facts"])
        q_start = L - n_atoms
        for pos in range(L):
            row = [False] * VOCAB_SIZE
            if pos < q_start:
                row[example.input_ids[pos]] = True
            else:
                atom = pos - q_start
                if atom in facts:
                    # Monotone upward Horn closure: initial facts remain true.
                    row[TOK_TRUE] = True
                else:
                    row[TOK_FALSE] = True
                    row[TOK_TRUE] = True
            masks.append(row)
        return masks

    if example.task_family == "boolean_world_repair":
        n_vars = int(example.metadata["n_vars"])
        q_start = L - n_vars
        anchors: dict[int, int] = {}
        for clause in example.metadata["clauses"]:
            kind, a, _b, rhs = clause
            if kind == "anchor":
                anchors[int(a)] = int(rhs)
        for pos in range(L):
            row = [False] * VOCAB_SIZE
            if pos < q_start:
                row[example.input_ids[pos]] = True
            else:
                v_idx = pos - q_start
                if v_idx in anchors:
                    row[TOK_TRUE if anchors[v_idx] else TOK_FALSE] = True
                else:
                    row[TOK_FALSE] = True
                    row[TOK_TRUE] = True
            masks.append(row)
        return masks

    if example.task_family == "pointer_chasing":
        n_nodes = len(example.metadata["ptr"])
        for pos in range(L):
            row = [False] * VOCAB_SIZE
            if example.loss_mask[pos] == 0:
                row[example.input_ids[pos]] = True
            else:
                for node in range(n_nodes):
                    row[TOK_NODE_BASE + node] = True
            masks.append(row)
        return masks

    # Generic fallback: allow all vocabulary tokens on supervised positions.
    for pos in range(L):
        if example.loss_mask[pos] == 0:
            row = [False] * VOCAB_SIZE
            row[example.input_ids[pos]] = True
        else:
            row = [True] * VOCAB_SIZE
        masks.append(row)
    return masks


def attach_sound_lattices(examples: list[ReasoningExample]) -> list[ReasoningExample]:
    """Return shallow copies with sound initial ``constraint_mask`` populated."""
    out: list[ReasoningExample] = []
    for ex in examples:
        lat = compute_sound_initial_lattice(ex)
        # Verify soundness strictly on supervised positions
        for pos, (m, tgt) in enumerate(zip(ex.loss_mask, ex.target_ids)):
            if m and not lat[pos][tgt]:
                raise RuntimeError(
                    f"Soundness violation in initial lattice for {ex.example_id} pos {pos}: target {tgt}"
                )
        out.append(
            ReasoningExample(
                example_id=ex.example_id,
                root_id=ex.root_id,
                task_family=ex.task_family,
                task_id=ex.task_id,
                split=ex.split,
                difficulty=ex.difficulty,
                difficulty_tier=ex.difficulty_tier,
                input_ids=list(ex.input_ids),
                target_ids=list(ex.target_ids),
                loss_mask=list(ex.loss_mask),
                intermediate_targets=[list(st) for st in ex.intermediate_targets],
                constraint_mask=lat,
                verifier_passed=ex.verifier_passed,
                canonical_hash=ex.canonical_hash,
                subskill=ex.subskill,
                metadata=dict(ex.metadata),
            )
        )
    return out


def collate_to_device(examples: list[ReasoningExample], device: torch.device) -> dict[str, torch.Tensor]:
    batch = collate_examples(examples)
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@dataclass
class BenchDatasetBundle:
    task_family: str
    train: list[ReasoningExample]
    dev_diagnostic: list[ReasoningExample]
    dev_eval: list[ReasoningExample]
    leakage_audit: dict[str, Any]
    manifest_sha256: str
    sealed_heldout_accessed: bool = False

    def to_summary(self) -> dict[str, Any]:
        return {
            "task_family": self.task_family,
            "n_train": len(self.train),
            "n_dev_diagnostic": len(self.dev_diagnostic),
            "n_dev_eval": len(self.dev_eval),
            "leakage_audit": self.leakage_audit,
            "manifest_sha256": self.manifest_sha256,
            "sealed_heldout_accessed": self.sealed_heldout_accessed,
        }


def build_task_bundle(
    task_family: str,
    *,
    n_train: int = 512,
    n_dev_diag: int = 64,
    n_dev_eval: int = 64,
    seed_offset: int = 0,
    task_kwargs: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
) -> BenchDatasetBundle:
    """Build strictly disjoint development-only train/diag/eval splits with sound lattices."""
    if task_family not in SUPPORTED_TASKS:
        raise ValueError(f"Unsupported task family: {task_family}; expected one of {SUPPORTED_TASKS}")
    kw = dict(task_kwargs or {})

    cache_path: Path | None = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        cdir.mkdir(parents=True, exist_ok=True)
        cache_path = cdir / f"{task_family}_tr{n_train}_dd{n_dev_diag}_de{n_dev_eval}_off{seed_offset}.json"
        if cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            return BenchDatasetBundle(
                task_family=raw["task_family"],
                train=[ReasoningExample(**r) for r in raw["train"]],
                dev_diagnostic=[ReasoningExample(**r) for r in raw["dev_diagnostic"]],
                dev_eval=[ReasoningExample(**r) for r in raw["dev_eval"]],
                leakage_audit=raw["leakage_audit"],
                manifest_sha256=raw["manifest_sha256"],
                sealed_heldout_accessed=False,
            )

    if task_family == "horn_lattice":
        train = attach_sound_lattices(generate_horn_lattice("train", n_train, seed_offset=seed_offset, **kw))
        dev_diag = attach_sound_lattices(generate_horn_lattice("dev_diagnostic", n_dev_diag, seed_offset=seed_offset, **kw))
        dev_eval = attach_sound_lattices(generate_horn_lattice("dev_eval", n_dev_eval, seed_offset=seed_offset, **kw))
    else:
        train = attach_sound_lattices(generate_dataset(task_family, "train", n_train, seed_offset=seed_offset, **kw))
        dev_diag = attach_sound_lattices(
            generate_dataset(task_family, "dev_diagnostic", n_dev_diag, seed_offset=seed_offset, **kw)
        )
        dev_eval = attach_sound_lattices(
            generate_dataset(task_family, "dev_eval", n_dev_eval, seed_offset=seed_offset, **kw)
        )

    audit = audit_split_leakage(
        {"train": train, "dev_diagnostic": dev_diag, "dev_eval": dev_eval}
    )
    if not audit["passed"]:
        raise RuntimeError(f"Leakage audit failed for {task_family}: {audit}")

    manifest_payload = {
        "task_family": task_family,
        "seed_offset": seed_offset,
        "train_ids": [e.example_id for e in train],
        "dev_diag_ids": [e.example_id for e in dev_diag],
        "dev_eval_ids": [e.example_id for e in dev_eval],
    }
    digest = _sha256_str(json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")))
    bundle = BenchDatasetBundle(
        task_family=task_family,
        train=train,
        dev_diagnostic=dev_diag,
        dev_eval=dev_eval,
        leakage_audit=audit,
        manifest_sha256=digest,
        sealed_heldout_accessed=False,
    )
    if cache_path is not None:
        cache_path.write_text(
            json.dumps(
                {
                    "task_family": bundle.task_family,
                    "train": [asdict(e) for e in bundle.train],
                    "dev_diagnostic": [asdict(e) for e in bundle.dev_diagnostic],
                    "dev_eval": [asdict(e) for e in bundle.dev_eval],
                    "leakage_audit": bundle.leakage_audit,
                    "manifest_sha256": bundle.manifest_sha256,
                }
            ),
            encoding="utf-8",
        )
    return bundle


@dataclass
class DonorPairBatch:
    """Paired (recipient, donor) tensors with exact target-changed vs unaffected masks.

    Directly operationalizes the RP04 / Goodfire INK-BPD-06 selectivity test:
    - ``target_mask``: supervised positions where ``donor_target != recipient_target``
    - ``unaffected_mask``: supervised positions where ``donor_target == recipient_target``
    """

    recipient_indices: list[int]
    donor_indices: list[int]
    recipient_batch: dict[str, torch.Tensor]
    donor_batch: dict[str, torch.Tensor]
    target_mask: torch.Tensor      # [P, L] float (1 where donor != recip & supervised)
    unaffected_mask: torch.Tensor  # [P, L] float (1 where donor == recip & supervised)


def build_targeted_donor_pairs(
    examples: list[ReasoningExample],
    *,
    n_pairs: int | None = None,
    device: torch.device | str = "cpu",
    prefer_partial_overlap: bool = True,
) -> DonorPairBatch:
    """Pair each recipient with a distinct donor having both changed & unaffected cells.

    Deterministic and label-overlap-aware (never picks identical-target donors).
    For ``prefer_partial_overlap=True``, prefers donors sharing at least 1 supervised
    position identically (``unaffected_mask``) while differing on at least 1 position
    (``target_mask``), maximizing statistical resolution on collateral corruption.
    """
    n = len(examples)
    if n < 2:
        raise ValueError("Need at least 2 examples to construct donor pairs")
    P = n if n_pairs is None else min(int(n_pairs), n)
    dev = torch.device(device)

    rec_idx: list[int] = []
    don_idx: list[int] = []
    for i in range(P):
        ex_r = examples[i]
        best_j = (i + 1) % n
        best_score = -1e9
        for offset in range(1, n):
            j = (i + offset) % n
            ex_d = examples[j]
            if ex_d.root_id == ex_r.root_id:
                continue
            sup_total = 0
            diff_cnt = 0
            same_cnt = 0
            for m, tr, td in zip(ex_r.loss_mask, ex_r.target_ids, ex_d.target_ids):
                if m:
                    sup_total += 1
                    if tr != td:
                        diff_cnt += 1
                    else:
                        same_cnt += 1
            if diff_cnt == 0:
                continue
            if prefer_partial_overlap:
                # Favor donors with roughly balanced changed & unaffected cells (both > 0)
                if same_cnt > 0 and diff_cnt > 0:
                    balance = min(diff_cnt, same_cnt) / max(1, sup_total)
                    score = 10.0 + balance
                else:
                    score = diff_cnt / max(1, sup_total)
            else:
                score = diff_cnt / max(1, sup_total)
            if score > best_score:
                best_score = score
                best_j = j
                if prefer_partial_overlap and score >= 10.35:
                    break
        rec_idx.append(i)
        don_idx.append(best_j)

    rec_batch = collate_to_device([examples[i] for i in rec_idx], dev)
    don_batch = collate_to_device([examples[j] for j in don_idx], dev)

    sup = (rec_batch["loss_mask"] > 0.5) & (don_batch["loss_mask"] > 0.5)
    diff = sup & (rec_batch["target_ids"] != don_batch["target_ids"])
    same = sup & (rec_batch["target_ids"] == don_batch["target_ids"])
    return DonorPairBatch(
        recipient_indices=rec_idx,
        donor_indices=don_idx,
        recipient_batch=rec_batch,
        donor_batch=don_batch,
        target_mask=diff.float(),
        unaffected_mask=same.float(),
    )


def evaluate_predictions_exact(
    examples: list[ReasoningExample],
    pred_ids: torch.Tensor,
) -> dict[str, Any]:
    """Run exact independent verifier across a batch of predictions."""
    pred_list = pred_ids.detach().cpu().tolist()
    n = len(examples)
    exact_list: list[int] = []
    cell_list: list[float] = []
    per_tier: dict[str, list[int]] = {}
    for ex, pred in zip(examples, pred_list):
        ver = verify_prediction(ex, pred)
        solved = int(bool(ver["solved"]))
        exact_list.append(solved)
        if "cell_acc" in ver:
            c_acc = float(ver["cell_acc"])
        else:
            sup_pos = [i for i, m in enumerate(ex.loss_mask) if m]
            hits = sum(int(pred[i] == ex.target_ids[i]) for i in sup_pos)
            c_acc = hits / max(1, len(sup_pos))
        cell_list.append(c_acc)
        per_tier.setdefault(ex.difficulty_tier, []).append(solved)
    return {
        "exact_acc": sum(exact_list) / max(1, n),
        "cell_acc": sum(cell_list) / max(1, n),
        "n_solved": sum(exact_list),
        "n_total": n,
        "per_example_exact": exact_list,
        "tier_exact": {k: sum(v) / max(1, len(v)) for k, v in sorted(per_tier.items())},
    }
