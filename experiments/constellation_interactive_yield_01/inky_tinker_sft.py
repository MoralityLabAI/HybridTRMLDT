"""3-arm class-loss-matched LoRA SFT on Thinking Machines Tinker API (`:free`).

HARD FREE / NO-GPU GUARANTEE:
  - Uses ONLY `thinkingmachines/Inkling-2-Mini:peft:65536:free` on Tinker
    (hard-asserted `BASE_MODEL.endswith(":free")`).
  - Zero Prime Inference calls, zero paid endpoints, 0 MiB local GPU VRAM.
  - Reads ONLY already-banked `inky` rows from `bank_main.jsonl` and local
    procedural splits (`teacher_roots_main.jsonl`, `student_eval_roots.jsonl`).
  - `confirm` stays strictly sealed (never loaded or referenced).

Three arms (exact same frozen base, LoRA r=16, seed=17, 48 opt steps,
grad_accum=4 -> 192 microbatch draws per arm):
  1. `one_shot_matched`     : 50 unique `one_shot_bok` roots (`21 sr_s, 22 sp_s, 7 sp_a, 0 sr_a`).
  2. `interactive_matched`  : 50 unique `interactive` roots with IDENTICAL cell counts.
  3. `one_shot_plus_rescues`: `one_shot_matched` (50) + fixed quota of 8 interactive-only
                              rescues (`3 sr_s + 1 sp_s + 2 sr_a + 2 sp_a`).

EXACT CLASS LOSS-WEIGHT MATCHING (every optimizer step AND full run):
  - Per-example token weights sum to `w_class` (independent of target token length `T`),
    so a 7-token `ABSTAIN` gets exact weight `0.25` and never overwhelms `35-45`-token repairs.
  - Even steps: `[sr_solv: 0.375, sp_solv: 0.1875, sp_solv: 0.1875, abs: 0.25]`
  - Odd steps : `[sr_solv: 0.1875, sr_solv: 0.1875, sp_solv: 0.375, abs: 0.25]`
  - Full run (48 steps): `sr_solv=18.0 (37.5%)`, `sp_solv=18.0 (37.5%)`, `abs=12.0 (25.0%)`.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"

BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
assert BASE_MODEL.endswith(":free"), "Refusing non-free Tinker base model"

# Reuse pure-Python pool & schedule builders from inky_class_matched_sft.py
_CTRL_PATH = OUT_DIR / "inky_class_matched_sft.py"
_cspec = importlib.util.spec_from_file_location("inky_ctrl", _CTRL_PATH)
assert _cspec is not None and _cspec.loader is not None
CTRL = importlib.util.module_from_spec(_cspec)
sys.modules["inky_ctrl"] = CTRL
_cspec.loader.exec_module(CTRL)
C = CTRL.C

SYSTEM_MSG = CTRL.SYSTEM_MSG
STOP_STRINGS = ["<|content_model_end_sampling|>", "<|end_message|>"]
LOCAL_INKY_TOK_DIR = Path(
    os.environ.get(
        "INKY_TOKENIZER_DIR",
        str(
            Path.home()
            / ".cache"
            / "huggingface"
            / "hub"
            / "models--thinkingmachines--Inkling-2-Mini"
            / "snapshots"
            / "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
        ),
    )
)


class _TokWrapper:
    """Thin wrapper over HF AutoTokenizer or raw `tokenizers.Tokenizer`."""

    def __init__(self, tok_dir: Path) -> None:
        try:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(str(tok_dir), local_files_only=True)
            self._mode = "hf"
        except Exception:
            from tokenizers import Tokenizer
            self._tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
            self._mode = "raw"

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if self._mode == "hf":
            return list(self._tok.encode(text, add_special_tokens=add_special_tokens))
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)


def _load_inky_tokenizer() -> _TokWrapper:
    if not LOCAL_INKY_TOK_DIR.is_dir():
        raise RuntimeError(f"Missing cached Inkling-2-Mini tokenizer dir: {LOCAL_INKY_TOK_DIR}")
    return _TokWrapper(LOCAL_INKY_TOK_DIR)


def _load_tinker_key() -> str:
    env_k = os.environ.get("TINKER_API_KEY", "").strip()
    if env_k:
        return env_k
    key_file = os.environ.get("TINKER_KEY_FILE", "").strip()
    if key_file and Path(key_file).is_file():
        return Path(key_file).read_text(encoding="utf-8").strip()
    default_p = Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"
    if default_p.is_file():
        return default_p.read_text(encoding="utf-8").strip()
    raise RuntimeError("Set TINKER_API_KEY or TINKER_KEY_FILE")


def _format_inky_prompt(root: Any) -> str:
    """Exact Inkling-2-Mini chat template with reasoning_effort='none' (0)."""
    user_txt = C.format_prompt(root, include_ldt_hint=False)
    return (
        f"<|message_system|><|content_text|>{SYSTEM_MSG}<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{user_txt}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def _format_inky_target(canonical_json: str) -> str:
    return f"{canonical_json}<|end_message|><|content_model_end_sampling|>"


def _evaluate_sampling_client(
    sampling_client: Any,
    tokenizer: Any,
    eval_roots: List[Any],
    types_mod: Any,
    *,
    max_tokens: int = 192,
    concurrency: int = 16,
) -> Dict[str, Any]:
    """Evaluate all 96 held-out procedural roots via batched Tinker sampling."""
    sp = types_mod.SamplingParams(
        max_tokens=max_tokens,
        temperature=0.0,
        stop=STOP_STRINGS,
    )
    t0 = time.perf_counter()
    per_root: List[Dict[str, Any]] = []
    for start in range(0, len(eval_roots), concurrency):
        chunk = eval_roots[start : start + concurrency]
        futs = []
        for r in chunk:
            p_ids = tokenizer.encode(_format_inky_prompt(r), add_special_tokens=False)
            mi = types_mod.ModelInput.from_ints(p_ids)
            futs.append(sampling_client.sample(prompt=mi, num_samples=1, sampling_params=sp))
        for r, fut in zip(chunk, futs):
            resp = fut.result()
            seq = resp.sequences[0]
            txt = tokenizer.decode(seq.tokens, skip_special_tokens=True)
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
                "raw_preview": txt[:140],
            })
    dt_s = time.perf_counter() - t0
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
        "solv_rate": round(sum(int(x["exact"]) for x in solv) / len(solv), 4),
        "correct_abstains": sum(int(x["exact"]) for x in abss),
        "abs_n": len(abss),
        "abs_rate": round(sum(int(x["exact"]) for x in abss) / len(abss), 4),
        "false_stops": sum(int(x["bad_stop"]) for x in per_root),
        "bad_guess": sum(int(x["bad_guess"]) for x in per_root),
        "valid_json": sum(int(x["valid_json"]) for x in per_root),
        "eval_s": round(dt_s, 2),
        "by_cell": by_cell,
        "per_root": per_root,
    }


def _extract_loss_val(fb_res: Any) -> float:
    metrics = getattr(fb_res, "metrics", None) or {}
    for k in ("loss:sum", "loss", "nll", "cross_entropy"):
        if k in metrics:
            return float(metrics[k])
    return float("nan")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank", type=Path, default=OUT_DIR / "bank_main.jsonl")
    parser.add_argument("--teacher-roots", type=Path, default=DATA_DIR / "teacher_roots_main.jsonl")
    parser.add_argument("--eval-roots", type=Path, default=DATA_DIR / "student_eval_roots.jsonl")
    parser.add_argument("--num-steps", type=int, default=48)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--arms", nargs="+", default=["one_shot_matched", "interactive_matched", "one_shot_plus_rescues"])
    parser.add_argument("--skip-base", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT_DIR / "sft_results_inky_tinker.json")
    parser.add_argument("--smoke", action="store_true", help="Only verify tokenizer, 1 base sample, and dry schedule.")
    args = parser.parse_args(argv)

    os.environ["TINKER_API_KEY"] = _load_tinker_key()
    import tinker
    from tinker import types

    roots_by_id = CTRL._load_roots(args.teacher_roots)
    eval_roots = list(CTRL._load_roots(args.eval_roots).values())
    pools = CTRL.build_arm_pools(args.bank, seed=args.seed)

    sc = tinker.ServiceClient()
    tokenizer = _load_inky_tokenizer()
    if args.smoke:
        print(f"Creating smoke sampling client for {BASE_MODEL}...", flush=True)
        samp = sc.create_sampling_client(base_model=BASE_MODEL).result()
        tok = tokenizer
        p_txt = _format_inky_prompt(eval_roots[0])
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        res = samp.sample(
            prompt=types.ModelInput.from_ints(p_ids),
            num_samples=1,
            sampling_params=types.SamplingParams(max_tokens=128, temperature=0.0, stop=STOP_STRINGS),
        ).result()
        dec = tok.decode(res.sequences[0].tokens, skip_special_tokens=True)
        print("SMOKE p_len:", len(p_ids), "out_len:", len(res.sequences[0].tokens), "decoded:", repr(dec[:200]), flush=True)
        print("SMOKE special check:", tok.encode("<|content_model_end_sampling|>", add_special_tokens=False), tok.encode("<|end_message|>", add_special_tokens=False), flush=True)
        return 0

    if args.skip_base:
        base_ev = {"n_eval": 96, "exact": 52, "solves": 44, "correct_abstains": 8, "false_stops": 4, "bad_guess": 16, "reused": True, "per_root": []}
        print("  BASE (reused): exact=52/96 | solves=44/72 | abstains= 8/24 | false_stops= 4 | bad_guess=16", flush=True)
    else:
        print(f"Evaluating 0-step BASE ({BASE_MODEL}) on {len(eval_roots)} held-out procedural roots...", flush=True)
        base_samp = sc.create_sampling_client(base_model=BASE_MODEL).result()
        base_ev = _evaluate_sampling_client(
            base_samp, tokenizer, eval_roots, types, max_tokens=192, concurrency=args.concurrency
        )
        print(
            f"  BASE: exact={base_ev['exact']:2d}/96 | solves={base_ev['solves']:2d}/72 "
            f"| abstains={base_ev['correct_abstains']:2d}/24 | false_stops={base_ev['false_stops']:2d} "
            f"| bad_guess={base_ev['bad_guess']:2d} ({base_ev['eval_s']}s)",
            flush=True,
        )

    results: Dict[str, Any] = {
        "schema": "constellation_inky_class_matched_tinker_sft/v1",
        "backend": "tinker_free_api",
        "base_model": BASE_MODEL,
        "billed_api_cost_usd": 0.0,
        "local_gpu_vram_mib": 0,
        "confirm_sealed": True,
        "num_steps": args.num_steps,
        "grad_accum": 4,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "seed": args.seed,
        "class_weight_targets": {"schema_repair/solv": 0.375, "state_planning/solv": 0.375, "abstain_total": 0.25},
        "eval_base": {k: v for k, v in base_ev.items() if k != "per_root"},
        "arms": {},
    }
    per_root_by_arm: Dict[str, List[Dict[str, Any]]] = {"base": base_ev["per_root"]}

    def _encode_datum(row: Dict[str, Any], weight: float) -> Tuple[Any, int, int]:
        root = roots_by_id[row["root_id"]]
        p_ids = tokenizer.encode(_format_inky_prompt(root), add_special_tokens=False)
        t_ids = tokenizer.encode(_format_inky_target(row["canonical_verified_json"]), add_special_tokens=False)
        toks = p_ids + t_ids
        # Shifted next-token targets + per-token weights summing strictly to `weight`
        w_tok = [0.0] * (len(p_ids) - 1) + [float(weight) / len(t_ids)] * len(t_ids)
        assert len(w_tok) == len(toks) - 1
        assert abs(sum(w_tok) - weight) < 1e-5
        datum = types.Datum(
            model_input=types.ModelInput.from_ints(toks[:-1]),
            loss_fn_inputs={
                "target_tokens": types.TensorData(data=toks[1:], dtype="int64", shape=[len(toks) - 1]),
                "weights": types.TensorData(data=w_tok, dtype="float32", shape=[len(toks) - 1]),
            },
        )
        return datum, len(t_ids), len(toks)

    for arm_name in args.arms:
        pool = pools[arm_name]
        sched = CTRL.build_weighted_schedule(pool, num_steps=args.num_steps, seed=args.seed)
        ss = CTRL._schedule_summary(sched)
        print(
            f"\nTraining {arm_name} on Tinker ({BASE_MODEL}): "
            f"pool={ {k: len(v) for k, v in sorted(pool.items())} } "
            f"weights={ss['weight_by_cell']} steps={args.num_steps}",
            flush=True,
        )
        tc = sc.create_lora_training_client(base_model=BASE_MODEL, rank=args.lora_r, seed=args.seed).result()
        adam = types.AdamParams(learning_rate=args.lr, beta1=0.9, beta2=0.95, weight_decay=0.01, grad_clip_norm=1.0)

        t0 = time.perf_counter()
        step_losses: List[float] = []
        tgt_tok_by_cell: Dict[str, int] = {}
        seq_tok_total = 0

        for step in range(args.num_steps):
            batch_items = sched[step * 4 : (step + 1) * 4]
            datums = []
            for row, w in batch_items:
                d, nt, ns = _encode_datum(row, w)
                datums.append(d)
                ck = CTRL._cell_key(row)
                tgt_tok_by_cell[ck] = tgt_tok_by_cell.get(ck, 0) + nt
                seq_tok_total += ns
            fb_fut = tc.forward_backward(datums, loss_fn="cross_entropy")
            opt_fut = tc.optim_step(adam_params=adam)
            fb_res = fb_fut.result(timeout=180)
            opt_fut.result(timeout=180)
            step_losses.append(_extract_loss_val(fb_res))
            if (step + 1) % 6 == 0 or step == 0 or (step + 1) == args.num_steps:
                print(f"  step {step+1:2d}/{args.num_steps} loss={step_losses[-1]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)

        train_s = time.perf_counter() - t0
        rc_cleanup = tinker.RestClient()
        samp_future = tc.save_weights_and_get_sampling_client(name=f"lmcb_{arm_name}_s{args.seed}")
        samp = samp_future.result()
        ckpt_path = getattr(samp, "model_path", None) or getattr(samp, "_model_path", None)
        try:
            ev = _evaluate_sampling_client(
                samp, tokenizer, eval_roots, types, max_tokens=192, concurrency=args.concurrency
            )
        finally:
            if ckpt_path and isinstance(ckpt_path, str) and ckpt_path.startswith("tinker://"):
                try:
                    rc_cleanup.delete_checkpoint_from_tinker_path(ckpt_path).result()
                    print(f"  cleaned temp checkpoint: {ckpt_path}", flush=True)
                except Exception as ce:
                    print(f"  warn: temp cleanup failed for {ckpt_path}: {ce}", flush=True)
        per_root_by_arm[arm_name] = ev["per_root"]
        print(
            f"  {arm_name:22s}: exact={ev['exact']:2d}/96 | solves={ev['solves']:2d}/72 "
            f"| abstains={ev['correct_abstains']:2d}/24 | false_stops={ev['false_stops']:2d} "
            f"| bad_guess={ev['bad_guess']:2d} | ({train_s:.1f}s train, {ev['eval_s']:.1f}s eval)",
            flush=True,
        )
        results["arms"][arm_name] = {
            "pool_counts": {k: len(v) for k, v in sorted(pool.items())},
            "schedule": ss,
            "target_tokens_by_cell": dict(sorted(tgt_tok_by_cell.items())),
            "seq_tokens_total": seq_tok_total,
            "train": {
                "opt_steps": args.num_steps,
                "loss_first6": round(sum(x for x in step_losses[:6] if x == x) / max(1, sum(x == x for x in step_losses[:6])), 4),
                "loss_last6": round(sum(x for x in step_losses[-6:] if x == x) / max(1, sum(x == x for x in step_losses[-6:])), 4),
                "step_losses": [round(x, 4) if x == x else None for x in step_losses],
                "train_s": round(train_s, 2),
            },
            "eval": {k: v for k, v in ev.items() if k != "per_root"},
        }

    results["mcnemar"] = {}
    if "interactive_matched" in per_root_by_arm and "one_shot_matched" in per_root_by_arm:
        results["mcnemar"]["interactive_vs_one_shot"] = CTRL._mcnemar(per_root_by_arm["interactive_matched"], per_root_by_arm["one_shot_matched"])
    if "one_shot_plus_rescues" in per_root_by_arm and "one_shot_matched" in per_root_by_arm:
        results["mcnemar"]["plus_rescues_vs_one_shot"] = CTRL._mcnemar(per_root_by_arm["one_shot_plus_rescues"], per_root_by_arm["one_shot_matched"])
    if "one_shot_plus_rescues" in per_root_by_arm and "interactive_matched" in per_root_by_arm:
        results["mcnemar"]["plus_rescues_vs_interactive"] = CTRL._mcnemar(per_root_by_arm["one_shot_plus_rescues"], per_root_by_arm["interactive_matched"])
    if per_root_by_arm.get("base"):
        for arm_name in args.arms:
            results["mcnemar"][f"{arm_name}_vs_base"] = CTRL._mcnemar(per_root_by_arm[arm_name], per_root_by_arm["base"])
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("\nSaved:", args.out, flush=True)
    print("McNemar:", results["mcnemar"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
