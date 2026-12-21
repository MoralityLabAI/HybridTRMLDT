"""Equal-token LoRA SFT student comparison: interactive vs one-shot verified banks.

Trains fresh LoRA adapters from the exact same frozen student checkpoint
(`bonsai-2-2b-unpacked-bf16` / `Qwen3_5ForCausalLM`) on compact banked verified
artifacts (`(prompt, canonical_verified_json)` — NOT long transcripts).

Both SFT arms receive:
  - Identical supervised target-token budget `T_target` (strictly matched via
    deterministic cycling/batching to the exact same token count and step count).
  - Identical optimizer, LR, seed, LoRA rank/alpha/dropout, and greedy eval settings.
  - Strictly disjoint held-out procedural eval set (`data/student_eval_roots.jsonl`,
    `schema_repair` + `state_planning`; `confirm` remains strictly sealed).

MUST be launched through VRAMorama:
  vramorama.exe run --vram 10000 --owner constell-sft --max-commit 92 -- \
    <python> -u student_sft.py --bank bank_main.jsonl --teacher intellect4
"""
from __future__ import annotations

import argparse
import copy
import gc
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

_CORE_PATH = (
    REPO_ROOT
    / "environments"
    / "LoopedModelConstellationBench"
    / "looped_model_constellation_bench"
    / "core.py"
)
_spec = importlib.util.spec_from_file_location("lmcb_core_sft", _CORE_PATH)
assert _spec is not None and _spec.loader is not None
C = importlib.util.module_from_spec(_spec)
sys.modules["lmcb_core_sft"] = C
_spec.loader.exec_module(C)

SYSTEM_MSG = (
    "Output a single STRICT JSON object only. No prose, no markdown fences. "
    "Keep reason under 8 words."
)


def _format_prompt_ids(tokenizer: Any, root: Any) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": C.format_prompt(root, include_ldt_hint=False)},
    ]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _load_roots(path: Path) -> Dict[str, Any]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = C.TaskRoot.from_dict(json.loads(line))
            out[r.root_id] = r
    return out


def _build_examples(
    bank_rows: List[Dict[str, Any]],
    roots_by_id: Dict[str, Any],
    tokenizer: Any,
    *,
    arm: str,
    teachers: List[str],
) -> List[Dict[str, Any]]:
    """Collect deduplicated verified (prompt, canonical_json) examples for an arm."""
    seen: set[str] = set()
    examples: List[Dict[str, Any]] = []
    eos_str = tokenizer.eos_token or "<|im_end|>"
    for row in bank_rows:
        if row.get("teacher") not in teachers:
            continue
        if row.get("arm") != arm:
            continue
        if not row.get("final_exact") or not row.get("artifact_key"):
            continue
        if row["artifact_key"] in seen:
            continue
        root = roots_by_id.get(row["root_id"])
        if root is None:
            continue
        seen.add(row["artifact_key"])
        prefix_text = _format_prompt_ids(tokenizer, root)
        target_text = row["canonical_verified_json"] + eos_str
        p_ids = tokenizer(prefix_text, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
        examples.append({
            "root_id": row["root_id"],
            "family": row["family"],
            "abstain_expected": bool(row["abstain_expected"]),
            "rescued": bool(row.get("rescued")),
            "input_ids": p_ids + t_ids,
            "labels": [-100] * len(p_ids) + t_ids,
            "target_tokens": len(t_ids),
            "seq_tokens": len(p_ids) + len(t_ids),
        })
    return examples


def _make_equal_token_stream(
    examples: List[Dict[str, Any]],
    target_budget: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], int, int]:
    """Deterministically shuffle-cycle examples until exact `target_budget` target tokens."""
    if not examples:
        return [], 0, 0
    rng = random.Random(seed)
    stream: List[Dict[str, Any]] = []
    used_target = 0
    used_seq = 0
    pool = list(examples)
    while used_target < target_budget:
        rng.shuffle(pool)
        for ex in pool:
            rem = target_budget - used_target
            if rem <= 0:
                break
            if ex["target_tokens"] <= rem:
                stream.append(ex)
                used_target += ex["target_tokens"]
                used_seq += ex["seq_tokens"]
            else:
                # Truncate final sample's target strictly to hit exact token parity
                p_len = ex["seq_tokens"] - ex["target_tokens"]
                cut = p_len + rem
                stream.append({
                    **ex,
                    "input_ids": ex["input_ids"][:cut],
                    "labels": ex["labels"][:cut],
                    "target_tokens": rem,
                    "seq_tokens": cut,
                })
                used_target += rem
                used_seq += cut
                break
    return stream, used_target, used_seq


def _discover_lora_targets(model: nn.Module) -> List[str]:
    want = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    present = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in want:
                present.add(leaf)
    return sorted(present)


@torch.inference_mode()
def evaluate_model(
    model: Any,
    tokenizer: Any,
    eval_roots: List[Any],
    *,
    batch_size: int = 8,
    max_new_tokens: int = 192,
) -> Dict[str, Any]:
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    prompts = [_format_prompt_ids(tokenizer, r) for r in eval_roots]
    per_root: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for start in range(0, len(eval_roots), batch_size):
        b_roots = eval_roots[start : start + batch_size]
        b_prompts = prompts[start : start + batch_size]
        enc = tokenizer(
            b_prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for j, r in enumerate(b_roots):
            out_ids = gen[j, in_len:]
            txt = tokenizer.decode(out_ids, skip_special_tokens=True)
            obj = C.parse_json_payload(txt)
            valid_json = obj is not None and "answer" in obj
            ans = obj.get("answer") if valid_json else None
            vr = C.verify_answer(r, ans if valid_json else None)
            per_root.append({
                "root_id": r.root_id,
                "family": r.family,
                "abstain_expected": bool(r.abstain_expected),
                "exact": bool(vr.exact),
                "valid_json": bool(valid_json),
                "bad_stop": bool(vr.bad_stop),
                "bad_guess": bool(vr.bad_guess),
                "reason": vr.reason,
                "raw_preview": txt[:140],
            })
    dt_s = time.perf_counter() - t0
    tokenizer.padding_side = prev_side

    n = len(per_root)
    solv = [x for x in per_root if not x["abstain_expected"]]
    abss = [x for x in per_root if x["abstain_expected"]]
    by_cell = {}
    for fam in ("schema_repair", "state_planning"):
        for is_abs in (False, True):
            sub = [x for x in per_root if x["family"] == fam and x["abstain_expected"] == is_abs]
            by_cell[f"{fam}/{'abs' if is_abs else 'solv'}"] = {
                "n": len(sub),
                "exact": sum(int(x["exact"]) for x in sub),
                "bad_stop": sum(int(x["bad_stop"]) for x in sub),
                "bad_guess": sum(int(x["bad_guess"]) for x in sub),
            }
    return {
        "n_eval": n,
        "exact": sum(int(x["exact"]) for x in per_root),
        "exact_rate": round(sum(int(x["exact"]) for x in per_root) / n, 4) if n else 0.0,
        "solv_exact": sum(int(x["exact"]) for x in solv),
        "solv_n": len(solv),
        "solv_rate": round(sum(int(x["exact"]) for x in solv) / len(solv), 4) if solv else 0.0,
        "abs_exact": sum(int(x["exact"]) for x in abss),
        "abs_n": len(abss),
        "abs_rate": round(sum(int(x["exact"]) for x in abss) / len(abss), 4) if abss else 0.0,
        "valid_json": sum(int(x["valid_json"]) for x in per_root),
        "bad_stop": sum(int(x["bad_stop"]) for x in per_root),
        "bad_guess": sum(int(x["bad_guess"]) for x in per_root),
        "eval_s": round(dt_s, 2),
        "by_cell": by_cell,
        "per_root": per_root,
    }


def train_lora_arm(
    base_model_path: str,
    tokenizer: Any,
    stream: List[Dict[str, Any]],
    *,
    seed: int,
    lr: float,
    grad_accum: int,
    lora_r: int,
    lora_alpha: int,
) -> Tuple[Any, Dict[str, Any]]:
    torch.manual_seed(seed)
    random.seed(seed)
    base = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    targets = _discover_lora_targets(base)
    cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, cfg)
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)

    t0 = time.perf_counter()
    losses: List[float] = []
    opt.zero_grad(set_to_none=True)
    steps = 0
    for i, ex in enumerate(stream):
        inp = torch.tensor([ex["input_ids"]], dtype=torch.long, device=model.device)
        lbl = torch.tensor([ex["labels"]], dtype=torch.long, device=model.device)
        out = model(input_ids=inp, labels=lbl)
        loss = out.loss / grad_accum
        loss.backward()
        losses.append(float(out.loss.detach().cpu()))
        if ((i + 1) % grad_accum == 0) or (i + 1 == len(stream)):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            steps += 1
    dt_s = time.perf_counter() - t0
    meta = {
        "lora_targets": targets,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lr": lr,
        "grad_accum": grad_accum,
        "examples_seen": len(stream),
        "opt_steps": steps,
        "mean_loss_first10": round(sum(losses[:10]) / max(1, len(losses[:10])), 4),
        "mean_loss_last10": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4),
        "train_s": round(dt_s, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
    }
    return model, meta


def _mcnemar(a_rows: List[Dict[str, Any]], b_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    a_wins = b_wins = both_ok = both_fail = 0
    for ra, rb in zip(a_rows, b_rows):
        ea, eb = bool(ra["exact"]), bool(rb["exact"])
        if ea and eb:
            both_ok += 1
        elif ea and not eb:
            a_wins += 1
        elif eb and not ea:
            b_wins += 1
        else:
            both_fail += 1
    return {"a_only": a_wins, "b_only": b_wins, "both_ok": both_ok, "both_fail": both_fail}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-model", type=str, default=r"D:\models\bonsai-2-2b-unpacked-bf16")
    parser.add_argument("--bank", type=Path, default=OUT_DIR / "bank_main.jsonl")
    parser.add_argument("--teacher-roots", type=Path, default=DATA_DIR / "teacher_roots_main.jsonl")
    parser.add_argument("--eval-roots", type=Path, default=DATA_DIR / "student_eval_roots.jsonl")
    parser.add_argument("--teachers", nargs="+", default=["intellect4"])
    parser.add_argument("--one-shot-arm", type=str, default="one_shot_bok", choices=["one_shot_single", "one_shot_bok"])
    parser.add_argument("--epochs-min", type=float, default=3.0)
    parser.add_argument("--max-target-tokens", type=int, default=8000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--skip-base", action="store_true", help="Reuse pinned base eval from --base-json.")
    parser.add_argument("--base-json", type=Path, default=OUT_DIR / "sft_results_inky.json")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "sft_results.json")
    args = parser.parse_args(argv)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    roots_by_id = _load_roots(args.teacher_roots)
    eval_roots = list(_load_roots(args.eval_roots).values())
    bank_rows = [json.loads(l) for l in args.bank.read_text(encoding="utf-8").splitlines() if l.strip()]

    ex_int = _build_examples(bank_rows, roots_by_id, tokenizer, arm="interactive", teachers=args.teachers)
    ex_os = _build_examples(bank_rows, roots_by_id, tokenizer, arm=args.one_shot_arm, teachers=args.teachers)
    print(f"Banked unique verified examples ({args.teachers}): interactive={len(ex_int)} ({sum(e['target_tokens'] for e in ex_int)} tgt tok, rescued={sum(e['rescued'] for e in ex_int)}), {args.one_shot_arm}={len(ex_os)} ({sum(e['target_tokens'] for e in ex_os)} tgt tok)", flush=True)

    if not ex_int or not ex_os:
        raise RuntimeError("Need nonempty verified banks for both interactive and one-shot arms.")

    raw_budget = int(min(
        args.max_target_tokens,
        max(
            sum(e["target_tokens"] for e in ex_int),
            sum(e["target_tokens"] for e in ex_os),
        ) * args.epochs_min,
    ))
    stream_int, tok_int, seq_int = _make_equal_token_stream(ex_int, raw_budget, seed=args.seed)
    stream_os, tok_os, seq_os = _make_equal_token_stream(ex_os, raw_budget, seed=args.seed)
    assert tok_int == tok_os == raw_budget
    print(f"Equalized target token budget: {raw_budget} tok (int: {len(stream_int)} ex / {seq_int} seq tok, os: {len(stream_os)} ex / {seq_os} seq tok)", flush=True)

    # 1. Base 0-step eval (or reuse pinned base result on identical eval split)
    if args.skip_base and args.base_json.is_file():
        prev = json.loads(args.base_json.read_text(encoding="utf-8"))
        base_eval = {**prev["eval_base"], "per_root": []}
        print(f"  BASE (reused from {args.base_json.name}): exact={base_eval['exact']}/{base_eval['n_eval']}", flush=True)
    else:
        print("Evaluating base student...", flush=True)
        base = AutoModelForCausalLM.from_pretrained(args.student_model, torch_dtype=torch.bfloat16, device_map="cuda:0")
        base_eval = evaluate_model(base, tokenizer, eval_roots, batch_size=args.eval_batch)
        print(f"  BASE: exact={base_eval['exact']}/{base_eval['n_eval']} (solv={base_eval['solv_exact']}/{base_eval['solv_n']}, abs={base_eval['abs_exact']}/{base_eval['abs_n']}, bs={base_eval['bad_stop']}, bg={base_eval['bad_guess']})", flush=True)
        del base
        gc.collect()
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {
        "schema": "constellation_student_sft/v1",
        "student_model_name": Path(args.student_model).name,
        "teachers": args.teachers,
        "one_shot_arm": args.one_shot_arm,
        "equal_target_tokens": raw_budget,
        "bank_stats": {
            "interactive": {
                "unique_examples": len(ex_int),
                "unique_target_tokens": sum(e["target_tokens"] for e in ex_int),
                "rescued_examples": sum(int(e["rescued"]) for e in ex_int),
                "solv_examples": sum(int(not e["abstain_expected"]) for e in ex_int),
                "abs_examples": sum(int(e["abstain_expected"]) for e in ex_int),
                "stream_examples": len(stream_int),
                "stream_seq_tokens": seq_int,
            },
            "one_shot": {
                "unique_examples": len(ex_os),
                "unique_target_tokens": sum(e["target_tokens"] for e in ex_os),
                "solv_examples": sum(int(not e["abstain_expected"]) for e in ex_os),
                "abs_examples": sum(int(e["abstain_expected"]) for e in ex_os),
                "stream_examples": len(stream_os),
                "stream_seq_tokens": seq_os,
            },
        },
        "eval_base": {k: v for k, v in base_eval.items() if k != "per_root"},
        "arms": {},
    }

    arm_per_root: Dict[str, List[Dict[str, Any]]] = {"base": base_eval["per_root"]}
    for arm_label, stream in (("sft_one_shot", stream_os), ("sft_interactive", stream_int)):
        print(f"Training {arm_label} ({len(stream)} ex, {raw_budget} target tok)...", flush=True)
        model, train_meta = train_lora_arm(
            args.student_model,
            tokenizer,
            stream,
            seed=args.seed,
            lr=args.lr,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            lora_alpha=args.lora_r * 2,
        )
        ev = evaluate_model(model, tokenizer, eval_roots, batch_size=args.eval_batch)
        print(
            f"  {arm_label}: exact={ev['exact']}/{ev['n_eval']} (solv={ev['solv_exact']}/{ev['solv_n']}, "
            f"abs={ev['abs_exact']}/{ev['abs_n']}, bs={ev['bad_stop']}, bg={ev['bad_guess']}) "
            f"loss {train_meta['mean_loss_first10']}->{train_meta['mean_loss_last10']} ({train_meta['train_s']}s)",
            flush=True,
        )
        arm_per_root[arm_label] = ev["per_root"]
        results["arms"][arm_label] = {
            "train": train_meta,
            "eval": {k: v for k, v in ev.items() if k != "per_root"},
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    results["mcnemar_interactive_vs_oneshot"] = _mcnemar(
        arm_per_root["sft_interactive"], arm_per_root["sft_one_shot"]
    )
    if arm_per_root["base"]:
        results["mcnemar_interactive_vs_base"] = _mcnemar(
            arm_per_root["sft_interactive"], arm_per_root["base"]
        )
        results["mcnemar_oneshot_vs_base"] = _mcnemar(
            arm_per_root["sft_one_shot"], arm_per_root["base"]
        )

    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Saved:", args.out, flush=True)
    print("McNemar (interactive vs one_shot):", results["mcnemar_interactive_vs_oneshot"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
