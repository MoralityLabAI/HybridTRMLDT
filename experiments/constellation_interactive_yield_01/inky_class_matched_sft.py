"""Local-only, class-loss-matched 3-arm SFT test on banked Inky verified artifacts.

HARD OFFLINE GUARANTEE:
  - Zero API imports, zero HTTP clients, zero paid fallback.
  - Reads ONLY already-banked `inky` rows from `bank_main.jsonl` and local
    procedural roots (`data/teacher_roots_main.jsonl`, `data/student_eval_roots.jsonl`).
  - `confirm` split stays strictly sealed (never loaded or referenced).

Three arms on the exact same frozen `bonsai-2-2b-unpacked-bf16` checkpoint
(`Qwen3_5ForCausalLM`, BF16, LoRA r=16, alpha=32, seed=17, 48 opt steps,
grad_accum=4 -> 192 example draws per arm):
  1. `one_shot_matched`: 50 unique `one_shot_bok` roots (`21 sr_solv, 22 sp_solv,
     7 sp_abs, 0 sr_abs`).
  2. `interactive_matched`: 50 unique `interactive` roots with IDENTICAL
     `(family, solv/abs)` counts (`21 sr_solv, 22 sp_solv, 7 sp_abs, 0 sr_abs`).
  3. `one_shot_plus_rescues`: `one_shot_matched` (50) + FIXED rescue quota of
     8 interactive-only rescues (`3 sr_solv + 1 sp_solv + 2 sr_abs + 2 sp_abs`).

EXACT LOSS-WEIGHT MATCHING (every optimizer step AND full run):
  - Every step sums `grad_accum=4` microbatches with fixed per-class weights:
      * Even steps: [sr_solv: 0.375, sp_solv: 0.1875, sp_solv: 0.1875, abs: 0.25]
      * Odd steps : [sr_solv: 0.1875, sr_solv: 0.1875, sp_solv: 0.375, abs: 0.25]
  - Across 48 steps (192 draws), total loss weight is asserted EXACTLY equal across
    all 3 arms: `sr_solv=18.0 (37.5%)`, `sp_solv=18.0 (37.5%)`, `abs=12.0 (25.0%)`.
  - Reports solves, correct abstains, false stops (`bad_stop`), and `bad_guess`
    separately, plus per-cell breakdown and paired McNemar tests.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Hard-disable accidental Hugging Face hub fetches
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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
_spec = importlib.util.spec_from_file_location("lmcb_core_ctrl", _CORE_PATH)
assert _spec is not None and _spec.loader is not None
C = importlib.util.module_from_spec(_spec)
sys.modules["lmcb_core_ctrl"] = C
_spec.loader.exec_module(C)

SYSTEM_MSG = (
    "Output a single STRICT JSON object only. No prose, no markdown fences. "
    "Keep reason under 8 words."
)


def _load_roots(path: Path) -> Dict[str, Any]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = C.TaskRoot.from_dict(json.loads(line))
            out[r.root_id] = r
    return out


def _cell_key(row: Dict[str, Any]) -> str:
    return f"{row['family']}/{'abs' if row['abstain_expected'] else 'solv'}"


def build_arm_pools(bank_path: Path, seed: int = 17) -> Dict[str, Dict[str, List[Dict[str, Any]]]]:
    """Build deterministic matched pools strictly from already-banked `inky` rows."""
    rows = [json.loads(l) for l in bank_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    int_ok = {
        r["root_id"]: r
        for r in rows
        if r.get("teacher") == "inky" and r.get("arm") == "interactive" and r.get("final_exact")
    }
    bok_ok = {
        r["root_id"]: r
        for r in rows
        if r.get("teacher") == "inky" and r.get("arm") == "one_shot_bok" and r.get("final_exact")
    }
    assert int_ok and bok_ok, "Missing banked inky rows"

    shared = sorted(set(int_ok) & set(bok_ok))
    int_only_resc = sorted(
        k for k in set(int_ok) - set(bok_ok) if bool(int_ok[k].get("rescued"))
    )
    bok_only = sorted(set(bok_ok) - set(int_ok))

    def _split_by_cell(ids: List[str], src: Dict[str, Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {
            "schema_repair/solv": [],
            "state_planning/solv": [],
            "schema_repair/abs": [],
            "state_planning/abs": [],
        }
        for rid in sorted(ids):
            out[_cell_key(src[rid])].append(src[rid])
        return out

    sh_int = _split_by_cell(shared, int_ok)
    sh_bok = _split_by_cell(shared, bok_ok)
    resc_by_cell = _split_by_cell(int_only_resc, int_ok)
    bok_only_by_cell = _split_by_cell(bok_only, bok_ok)

    # Exact shared cell counts: 21 sr_solv, 22 sp_solv (21 shared + 1 unique each), 7 sp_abs, 0 sr_abs
    assert len(sh_bok["schema_repair/solv"]) == 21
    assert len(sh_bok["state_planning/solv"]) == 21
    assert len(sh_bok["state_planning/abs"]) == 7
    assert len(bok_only_by_cell["state_planning/solv"]) >= 1
    assert len(resc_by_cell["state_planning/solv"]) >= 1

    arm_os = {
        "schema_repair/solv": list(sh_bok["schema_repair/solv"]),
        "state_planning/solv": list(sh_bok["state_planning/solv"]) + [bok_only_by_cell["state_planning/solv"][0]],
        "state_planning/abs": list(sh_bok["state_planning/abs"]),
        "schema_repair/abs": [],
    }
    arm_int = {
        "schema_repair/solv": list(sh_int["schema_repair/solv"]),
        "state_planning/solv": list(sh_int["state_planning/solv"]) + [resc_by_cell["state_planning/solv"][0]],
        "state_planning/abs": list(sh_int["state_planning/abs"]),
        "schema_repair/abs": [],
    }

    # Verify exact family x solv/abs count parity between Arm 1 and Arm 2
    for ck in arm_os:
        assert len(arm_os[ck]) == len(arm_int[ck]), f"Mismatch on {ck}"

    # Arm 3: Arm 1 + fixed quota of 8 interactive-only rescues (all 4 solv + 2 sr_abs + 2 sp_abs)
    rng = random.Random(seed)
    sr_abs_resc = list(resc_by_cell["schema_repair/abs"])
    sp_abs_resc = list(resc_by_cell["state_planning/abs"])
    rng.shuffle(sr_abs_resc)
    assert len(resc_by_cell["schema_repair/solv"]) == 3
    assert len(resc_by_cell["state_planning/solv"]) == 1
    assert len(sr_abs_resc) >= 2
    assert len(sp_abs_resc) >= 2

    arm_plus = {
        "schema_repair/solv": list(arm_os["schema_repair/solv"]) + list(resc_by_cell["schema_repair/solv"]),
        "state_planning/solv": list(arm_os["state_planning/solv"]) + list(resc_by_cell["state_planning/solv"]),
        "schema_repair/abs": sorted(sr_abs_resc[:2], key=lambda r: r["root_id"]),
        "state_planning/abs": list(arm_os["state_planning/abs"]) + list(sp_abs_resc[:2]),
    }

    return {
        "one_shot_matched": arm_os,
        "interactive_matched": arm_int,
        "one_shot_plus_rescues": arm_plus,
    }


def build_weighted_schedule(
    pool_by_cell: Dict[str, List[Dict[str, Any]]],
    *,
    num_steps: int = 48,
    seed: int = 17,
) -> List[Tuple[Dict[str, Any], float]]:
    """Build exact per-step and full-run class-weight-matched microbatch schedule.

    Every optimizer step has 4 microbatches summing to weight 1.0:
      - Even step: sr_solv (0.375), sp_solv (0.1875), sp_solv (0.1875), abs (0.25)
      - Odd step : sr_solv (0.1875), sr_solv (0.1875), sp_solv (0.375), abs (0.25)
    """
    rng = random.Random(seed)

    def _cycler(items: List[Dict[str, Any]]) -> Any:
        assert items, "Empty class pool"
        buf: List[Dict[str, Any]] = []
        while True:
            if not buf:
                buf = list(items)
                rng.shuffle(buf)
            yield buf.pop()

    c_sr_solv = _cycler(pool_by_cell["schema_repair/solv"])
    c_sp_solv = _cycler(pool_by_cell["state_planning/solv"])
    abs_all = list(pool_by_cell["schema_repair/abs"]) + list(pool_by_cell["state_planning/abs"])
    c_abs = _cycler(abs_all)

    schedule: List[Tuple[Dict[str, Any], float]] = []
    for step in range(num_steps):
        if step % 2 == 0:
            schedule.extend([
                (next(c_sr_solv), 0.375),
                (next(c_sp_solv), 0.1875),
                (next(c_sp_solv), 0.1875),
                (next(c_abs), 0.25),
            ])
        else:
            schedule.extend([
                (next(c_sr_solv), 0.1875),
                (next(c_sr_solv), 0.1875),
                (next(c_sp_solv), 0.375),
                (next(c_abs), 0.25),
            ])

    # Strict invariant check on total class loss weights
    w_sr_solv = sum(w for r, w in schedule if r["family"] == "schema_repair" and not r["abstain_expected"])
    w_sp_solv = sum(w for r, w in schedule if r["family"] == "state_planning" and not r["abstain_expected"])
    w_abs = sum(w for r, w in schedule if r["abstain_expected"])
    assert abs(w_sr_solv - num_steps * 0.375) < 1e-9
    assert abs(w_sp_solv - num_steps * 0.375) < 1e-9
    assert abs(w_abs - num_steps * 0.25) < 1e-9
    return schedule


def _schedule_summary(schedule: List[Tuple[Dict[str, Any], float]]) -> Dict[str, Any]:
    draws = Counter(_cell_key(r) for r, _ in schedule)
    weights: Dict[str, float] = {}
    for r, w in schedule:
        ck = _cell_key(r)
        weights[ck] = round(weights.get(ck, 0.0) + w, 6)
    resc_draws = sum(1 for r, _ in schedule if r.get("rescued") and r.get("arm") == "interactive")
    resc_w = round(sum(w for r, w in schedule if r.get("rescued") and r.get("arm") == "interactive"), 6)
    return {
        "total_draws": len(schedule),
        "total_weight": round(sum(w for _, w in schedule), 6),
        "draws_by_cell": dict(sorted(draws.items())),
        "weight_by_cell": dict(sorted(weights.items())),
        "weight_solv_total": round(sum(w for r, w in schedule if not r["abstain_expected"]), 6),
        "weight_abs_total": round(sum(w for r, w in schedule if r["abstain_expected"]), 6),
        "interactive_rescued_draws": resc_draws,
        "interactive_rescued_weight": resc_w,
    }


def _format_prompt_text(tokenizer: Any, root: Any) -> str:
    msgs = [
        {"role": "system", "content": SYSTEM_MSG},
        {"role": "user", "content": C.format_prompt(root, include_ldt_hint=False)},
    ]
    return tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def _discover_lora_targets(model: Any) -> List[str]:
    import torch.nn as nn

    want = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    present = set()
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.rsplit(".", 1)[-1]
            if leaf in want:
                present.add(leaf)
    return sorted(present)


def _mcnemar(a_rows: List[Dict[str, Any]], b_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    a_only = b_only = both_ok = both_fail = 0
    for ra, rb in zip(a_rows, b_rows):
        ea, eb = bool(ra["exact"]), bool(rb["exact"])
        if ea and eb:
            both_ok += 1
        elif ea:
            a_only += 1
        elif eb:
            b_only += 1
        else:
            both_fail += 1
    return {"a_only": a_only, "b_only": b_only, "both_ok": both_ok, "both_fail": both_fail}


def run_dry_check(bank_path: Path, num_steps: int, seed: int) -> int:
    pools = build_arm_pools(bank_path, seed=seed)
    print("=== DRY CHECK (CPU ONLY, $0.00, NO API) ===")
    for name, p in pools.items():
        sched = build_weighted_schedule(p, num_steps=num_steps, seed=seed)
        ss = _schedule_summary(sched)
        pool_counts = {k: len(v) for k, v in sorted(p.items())}
        print(f"  {name:24s} pool={pool_counts}")
        print(f"    weight_solv={ss['weight_solv_total']} weight_abs={ss['weight_abs_total']} by_cell={ss['weight_by_cell']} draws={ss['draws_by_cell']} int_resc_draws={ss['interactive_rescued_draws']} int_resc_w={ss['interactive_rescued_weight']}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student-model", type=str, default=r"D:\models\bonsai-2-2b-unpacked-bf16")
    parser.add_argument("--bank", type=Path, default=OUT_DIR / "bank_main.jsonl")
    parser.add_argument("--teacher-roots", type=Path, default=DATA_DIR / "teacher_roots_main.jsonl")
    parser.add_argument("--eval-roots", type=Path, default=DATA_DIR / "student_eval_roots.jsonl")
    parser.add_argument("--base-json", type=Path, default=OUT_DIR / "sft_results_inky.json")
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--num-steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "sft_results_inky_controlled.json")
    args = parser.parse_args(argv)

    if args.dry_run:
        return run_dry_check(args.bank, args.num_steps, args.seed)

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student_model, local_files_only=True)
    roots_by_id = _load_roots(args.teacher_roots)
    eval_roots = list(_load_roots(args.eval_roots).values())
    eos_str = tokenizer.eos_token or "<|im_end|>"

    pools = build_arm_pools(args.bank, seed=args.seed)

    def _encode(row: Dict[str, Any]) -> Tuple[List[int], List[int], int]:
        root = roots_by_id[row["root_id"]]
        p_ids = tokenizer(_format_prompt_text(tokenizer, root), add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(row["canonical_verified_json"] + eos_str, add_special_tokens=False)["input_ids"]
        return p_ids + t_ids, [-100] * len(p_ids) + t_ids, len(t_ids)

    @torch.inference_mode()
    def evaluate(model: Any) -> Dict[str, Any]:
        model.eval()
        prev_side = tokenizer.padding_side
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        prompts = [_format_prompt_text(tokenizer, r) for r in eval_roots]
        per_root: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        for start in range(0, len(eval_roots), args.eval_batch):
            br = eval_roots[start : start + args.eval_batch]
            bp = prompts[start : start + args.eval_batch]
            enc = tokenizer(bp, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=192,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for j, r in enumerate(br):
                txt = tokenizer.decode(gen[j, in_len:], skip_special_tokens=True)
                obj = C.parse_json_payload(txt)
                vj = obj is not None and "answer" in obj
                ans = obj.get("answer") if vj else None
                vr = C.verify_answer(r, ans if vj else None)
                per_root.append({
                    "root_id": r.root_id,
                    "family": r.family,
                    "abstain_expected": bool(r.abstain_expected),
                    "exact": bool(vr.exact),
                    "valid_json": bool(vj),
                    "bad_stop": bool(vr.bad_stop),
                    "bad_guess": bool(vr.bad_guess),
                    "reason": vr.reason,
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
            "exact_rate": round(sum(int(x["exact"]) for x in per_root) / n, 4),
            "solves": sum(int(x["exact"]) for x in solv),
            "solv_n": len(solv),
            "correct_abstains": sum(int(x["exact"]) for x in abss),
            "abs_n": len(abss),
            "false_stops": sum(int(x["bad_stop"]) for x in per_root),
            "bad_guess": sum(int(x["bad_guess"]) for x in per_root),
            "valid_json": sum(int(x["valid_json"]) for x in per_root),
            "eval_s": round(dt_s, 2),
            "by_cell": by_cell,
            "per_root": per_root,
        }

    # Base evaluation (or reuse pinned result on identical eval split)
    if args.skip_base and args.base_json.is_file():
        prev = json.loads(args.base_json.read_text(encoding="utf-8"))
        eb = prev["eval_base"]
        base_summary = {
            "n_eval": eb["n_eval"],
            "exact": eb["exact"],
            "solves": eb["solv_exact"],
            "solv_n": eb["solv_n"],
            "correct_abstains": eb["abs_exact"],
            "abs_n": eb["abs_n"],
            "false_stops": eb["bad_stop"],
            "bad_guess": eb["bad_guess"],
            "valid_json": eb["valid_json"],
            "by_cell": eb["by_cell"],
            "reused_from": args.base_json.name,
        }
        print(f"BASE (reused {args.base_json.name}): exact={base_summary['exact']}/96 solves={base_summary['solves']}/72 abstains={base_summary['correct_abstains']}/24 false_stops={base_summary['false_stops']}", flush=True)
    else:
        base_m = AutoModelForCausalLM.from_pretrained(args.student_model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        ev_b = evaluate(base_m)
        base_summary = {k: v for k, v in ev_b.items() if k != "per_root"}
        print(f"BASE: exact={base_summary['exact']}/96 solves={base_summary['solves']}/72 abstains={base_summary['correct_abstains']}/24 false_stops={base_summary['false_stops']}", flush=True)
        del base_m
        gc.collect()
        torch.cuda.empty_cache()

    results: Dict[str, Any] = {
        "schema": "constellation_inky_class_matched_sft/v1",
        "offline_only": True,
        "api_calls": 0,
        "api_cost_usd": 0.0,
        "confirm_sealed": True,
        "student_model_name": Path(args.student_model).name,
        "num_steps": args.num_steps,
        "grad_accum": 4,
        "class_weight_targets": {"schema_repair/solv": 0.375, "state_planning/solv": 0.375, "abstain_total": 0.25},
        "eval_base": base_summary,
        "arms": {},
    }

    per_root_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm_name in ("one_shot_matched", "interactive_matched", "one_shot_plus_rescues"):
        pool = pools[arm_name]
        sched = build_weighted_schedule(pool, num_steps=args.num_steps, seed=args.seed)
        ss = _schedule_summary(sched)
        enc_cache: Dict[str, Tuple[List[int], List[int], int]] = {}
        tgt_tok_by_cell: Dict[str, int] = {}
        for r, _ in sched:
            k = f"{r['arm']}:{r['root_id']}"
            if k not in enc_cache:
                enc_cache[k] = _encode(r)
            ck = _cell_key(r)
            tgt_tok_by_cell[ck] = tgt_tok_by_cell.get(ck, 0) + enc_cache[k][2]

        print(f"\nTraining {arm_name}: pool={ {k: len(v) for k, v in pool.items()} } steps={args.num_steps} weights={ss['weight_by_cell']}", flush=True)
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        base_m = AutoModelForCausalLM.from_pretrained(args.student_model, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
        targets = _discover_lora_targets(base_m)
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules=targets,
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(base_m, lcfg)
        model.train()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

        t0 = time.perf_counter()
        raw_losses: List[float] = []
        opt.zero_grad(set_to_none=True)
        steps_done = 0
        for idx, (row, weight) in enumerate(sched):
            inp_list, lbl_list, _ = enc_cache[f"{row['arm']}:{row['root_id']}"]
            inp = torch.tensor([inp_list], dtype=torch.long, device=model.device)
            lbl = torch.tensor([lbl_list], dtype=torch.long, device=model.device)
            out = model(input_ids=inp, labels=lbl)
            # Explicit class-weight multiplier (already normalized so 4 microbatches sum to 1.0)
            (out.loss * weight).backward()
            raw_losses.append(float(out.loss.detach().cpu()))
            if (idx + 1) % 4 == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                steps_done += 1
        train_s = time.perf_counter() - t0
        assert steps_done == args.num_steps

        ev = evaluate(model)
        per_root_by_arm[arm_name] = ev["per_root"]
        print(
            f"  {arm_name:22s}: exact={ev['exact']:2d}/96 | solves={ev['solves']:2d}/72 "
            f"| abstains={ev['correct_abstains']:2d}/24 | false_stops={ev['false_stops']:2d} "
            f"| bad_guess={ev['bad_guess']:2d} | loss {sum(raw_losses[:12])/12:.4f}->{sum(raw_losses[-12:])/12:.4f} "
            f"({train_s:.1f}s train, {ev['eval_s']:.1f}s eval)",
            flush=True,
        )
        results["arms"][arm_name] = {
            "pool_counts": {k: len(v) for k, v in sorted(pool.items())},
            "schedule": ss,
            "target_tokens_by_cell": dict(sorted(tgt_tok_by_cell.items())),
            "train": {
                "lora_r": args.lora_r,
                "lora_alpha": args.lora_r * 2,
                "lr": args.lr,
                "opt_steps": steps_done,
                "mean_loss_first12": round(sum(raw_losses[:12]) / 12, 4),
                "mean_loss_last12": round(sum(raw_losses[-12:]) / 12, 4),
                "train_s": round(train_s, 2),
                "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1),
            },
            "eval": {k: v for k, v in ev.items() if k != "per_root"},
        }
        del model, base_m
        gc.collect()
        torch.cuda.empty_cache()

    results["mcnemar"] = {
        "interactive_vs_one_shot": _mcnemar(per_root_by_arm["interactive_matched"], per_root_by_arm["one_shot_matched"]),
        "plus_rescues_vs_one_shot": _mcnemar(per_root_by_arm["one_shot_plus_rescues"], per_root_by_arm["one_shot_matched"]),
        "plus_rescues_vs_interactive": _mcnemar(per_root_by_arm["one_shot_plus_rescues"], per_root_by_arm["interactive_matched"]),
    }
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nSaved:", args.out, flush=True)
    print("McNemar:", results["mcnemar"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
