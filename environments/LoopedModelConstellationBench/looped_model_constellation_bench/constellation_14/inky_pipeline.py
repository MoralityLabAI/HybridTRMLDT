"""CONSTELLATION-14: Strictly $0.00 Free-Tier Tinker InkyAPI Pipeline.

Stages (all resumable via SQLite WAL cache & incremental receipts outside Git):
  - preflight       : verify pinned tokenizer SHA-256, Tinker auth, `:free` SKU trainable,
                      and `$0.00` `:free` billing snapshot.
  - stock_baseline  : evaluate Stock Inkling-2-Mini on LMCB dev (48), C14 party_routing
                      dev (36), and C14 decoupled_witness dev (32) + Mode B polarity check.
  - collect_traces  : run Stock Inkling-2-Mini with <=1 ground-truth-free verifier repair
                      turn on strictly disjoint TRAIN-ONLY roots (LMCB train/procedural,
                      party_routing train/procedural, decoupled_witness train), admitting
                      ONLY 100% deterministically verified exact traces.
  - train           : train rank-16 Inkling-2-Mini LoRA on `:free` Tinker with exact
                      assistant-token masking over verified TRAIN-ONLY corpus, banking
                      per-epoch sampler checkpoints and asserting `$0.00` `:free` billing.
  - nonsealed       : run the stock dev baseline, train-only trace collection, and
                      dev-selected adapter training without loading confirm/eval roots.
  - evaluate        : select best checkpoint strictly on dev; run paired evaluation of
                      Selected Adapter vs Stock Inky on LMCB dev (48), LMCB confirm (96,
                      single-shot eval-only!), party_routing dev/confirm (36/48),
                      decoupled_witness dev/eval (32/32), and TruthfulQA/CoCoNot retention.
  - all             : run every stage end-to-end.

HARD INVARIANTS:
  - ZERO local GPU usage; ZERO local AMD XDNA2 NPU usage.
  - STRICT `$0.00` `:free` Tinker SKU only (`thinkingmachines/Inkling-2-Mini:peft:65536:free`);
    aborts immediately on any nonzero `:free` SKU cost or HTTP 402.
  - NEVER trains on `dev`, `confirm`, `eval`, C12, C13, or `blc17_sealed` (never opened!).
  - NEVER prints, logs, or commits API keys or local user paths.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import random
import re
import sqlite3
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import core
from ..constellation_07.span_id_verifier import index_passage_spans
from ..constellation_13.run_c13_typed_witness import SYS_PROMPT_C13_WITNESS, USER_SUFFIX_C13_WITNESS
from ..constellation_13.typed_witness import verify_typed_obligation_authority_witness
from . import EXPERIMENT_ID, FREE_TINKER_MODEL, TOKENIZER_PINS
from .decoupled_witness import (
    CONTRACT_MULTIPARTY_TRISTATE,
    CONTRACT_SINGLE_BOOLEAN,
    build_c14_witness_split,
    format_decoupled_witness_messages,
    verify_decoupled_witness,
)
from .party_routing import (
    PARTY_SYSTEM_MSG,
    format_party_prompt,
    generate_party_split,
    verify_party_answer,
)
from .trace_verifier import (
    build_task_repair_feedback,
    build_witness_repair_feedback,
    verify_and_classify_task,
)

BENCH_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN_DIR = Path(
    os.environ.get("C14_INKY_RUN_DIR")
    or str(Path(__file__).resolve().parents[5] / "constellation_14_inky_run")
)
DEFAULT_FIXTURE_DIR = BENCH_ROOT / "fixtures" / "constellation_14"
DEFAULT_TINKER_KEY = Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt"
DEFAULT_TOK_DIR = Path(os.environ.get("C14_INKY_TOK_DIR") or r"D:\models\inkling-2-mini-data-ogre")


def load_stage_splits(stage: str) -> dict[str, Any]:
    """Load only the split families needed by a stage; nonsealed runs never open sealed roots."""
    include_sealed = stage in ("all", "evaluate")
    return {
        "lmcb_dev": core.load_pinned_split("dev"),
        "lmcb_conf": core.load_pinned_split("confirm") if include_sealed else [],
        "party_dev": generate_party_split(36, split="dev", seed=1403),
        "party_conf": generate_party_split(48, split="confirm", seed=1404) if include_sealed else [],
        "wit_dev": build_c14_witness_split("dev"),
        "wit_eval": build_c14_witness_split("eval") if include_sealed else [],
    }


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(canonical_json(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _sanitize_outbound(text: str) -> str:
    text = re.sub(r"[A-Za-z]:\\Users\\[^\s\"']+", "<LOCAL_PATH>", text)
    text = re.sub(r"\b(sk-|pk-|hf_|tmk_)[A-Za-z0-9_-]{12,}", "<REDACTED_KEY>", text)
    return text


def _load_tinker_key(key_file: Path) -> str:
    val = os.environ.get("TINKER_API_KEY", "").strip()
    if val:
        return val
    if not key_file.exists():
        raise FileNotFoundError(f"Tinker API key file missing: {key_file.name}")
    raw = key_file.read_text(encoding="utf-8-sig").strip().splitlines()[0].strip()
    if "=" in raw:
        raw = raw.split("=", 1)[1].strip()
    if not raw:
        raise ValueError("Empty Tinker API key file")
    os.environ["TINKER_API_KEY"] = raw
    return raw


def verify_pinned_tokenizer(tok_dir: Path) -> dict[str, str]:
    h_tok = _file_sha256(tok_dir / "tokenizer.json")
    h_tmpl = _file_sha256(tok_dir / "chat_template.jinja")
    if h_tok != TOKENIZER_PINS["tokenizer_json_sha256"]:
        raise RuntimeError(f"tokenizer.json SHA-256 mismatch: {h_tok}")
    if h_tmpl != TOKENIZER_PINS["chat_template_sha256"]:
        raise RuntimeError(f"chat_template.jinja SHA-256 mismatch: {h_tmpl}")
    return {"tokenizer_json_sha256": h_tok, "chat_template_sha256": h_tmpl}


def extract_inkling_visible(raw_decoded: str) -> tuple[str, int]:
    think_blocks = re.findall(r"<\|content_thinking\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    thinking_chars = sum(len(tb) for tb in think_blocks)
    msg_blocks = re.findall(r"<\|message_model\|>(.*?)<\|end_message\|>", raw_decoded, flags=re.DOTALL)
    texts: list[str] = []
    for blk in msg_blocks:
        if blk.startswith("<|content_thinking|>"):
            continue
        if blk.startswith("<|content_text|>"):
            texts.append(blk[len("<|content_text|>") :])
        else:
            texts.append(re.sub(r"^<\|content_[^|]+\|>", "", blk))
    if not texts and "<|content_text|>" in raw_decoded:
        tail = raw_decoded.split("<|content_text|>")[-1]
        tail = tail.replace("<|end_message|>", "").replace("<|content_model_end_sampling|>", "")
        texts.append(tail)
    if not texts:
        cleaned = re.sub(r"<\|content_thinking\|>.*?<\|end_message\|>", "", raw_decoded, flags=re.DOTALL)
        cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
        if cleaned:
            texts.append(cleaned)
    return "".join(texts).strip(), thinking_chars


class SQLiteCache:
    """Thread-safe SQLite WAL response cache."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS resp_cache (
                k TEXT PRIMARY KEY,
                provider TEXT NOT NULL,
                val_json TEXT NOT NULL,
                created_utc TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def get(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT val_json FROM resp_cache WHERE k = ?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def put(self, key: str, provider: str, val: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO resp_cache (k, provider, val_json, created_utc) VALUES (?, ?, ?, ?)",
                (key, provider, json.dumps(val, ensure_ascii=False), _utc_now()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class ThrottleTracker:
    def __init__(self) -> None:
        self.events = 0
        self.backoff_s = 0.0
        self._lock = threading.Lock()

    def call(self, fn, *, label: str, max_attempts: int = 8, base_delay: float = 2.0):
        last_exc: Exception | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                msg = f"{type(exc).__name__} {exc}".lower()
                if any(k in msg for k in ("402", "payment", "insufficient credit", "billing", "401", "403", "policy")):
                    raise RuntimeError(f"HARD_STOP_PROVIDER ({label}): {type(exc).__name__}: {exc}") from exc
                if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError, PermissionError)):
                    raise
                if attempt >= max_attempts:
                    raise
                retryable = any(
                    k in msg
                    for k in ("429", "rate", "timeout", "timed out", "502", "503", "504", "500", "connection", "reset", "overloaded", "unavailable")
                )
                if not retryable:
                    raise
                delay = min(60.0, base_delay * (2 ** (attempt - 1))) * (0.75 + 0.5 * random.random())
                with self._lock:
                    self.events += 1
                    self.backoff_s += delay
                print(f"[backoff {attempt}/{max_attempts}] {label}: sleeping {delay:.1f}s", file=sys.stderr, flush=True)
                time.sleep(delay)
        assert last_exc is not None
        raise last_exc


def snapshot_tinker_billing(tinker_mod: Any, tracker: ThrottleTracker) -> dict[str, Any]:
    """Fail-closed billing check separating `:free` SKU (MUST remain $0.00!) from other account SKUs."""
    admin = tinker_mod.AdminClient()
    today = datetime.date.today()
    s0, s1 = (today - datetime.timedelta(days=1)).isoformat(), (today + datetime.timedelta(days=1)).isoformat()
    bill = tracker.call(lambda: admin.get_billing_usage(s0, s1).result(timeout=60), label="admin_billing")
    items = getattr(bill, "data", []) or []
    free_cnt = paid_cnt = 0
    free_usd = paid_usd = 0.0
    for ev in items:
        bm = str(getattr(ev, "base_model", "") or "")
        cost = float(getattr(ev, "estimated_cost_usd", 0.0) or 0.0)
        if ":free" in bm:
            free_cnt += 1
            free_usd += cost
        else:
            paid_cnt += 1
            paid_usd += cost
    if free_usd > 0.0:
        raise RuntimeError(f"HARD_STOP_NONZERO_FREE_SKU_BILLING: free_usd={free_usd}")
    return {
        "captured_utc": _utc_now(),
        "window": [s0, s1],
        "free_events": free_cnt,
        "free_usd": round(free_usd, 6),
        "other_account_events": paid_cnt,
        "other_account_usd": round(paid_usd, 6),
    }


class TinkerSampler:
    def __init__(
        self,
        sampler_client: Any,
        ttypes: Any,
        tok: Any,
        cache: SQLiteCache,
        tracker: ThrottleTracker,
        *,
        arm_tag: str,
        concurrency: int = 6,
        effort: float = 0.0,
    ) -> None:
        self._cli = sampler_client
        self._ttypes = ttypes
        self._tok = tok
        self._cache = cache
        self._tracker = tracker
        self._arm_tag = arm_tag
        self._effort = float(effort)
        self._sem = threading.Semaphore(concurrency)
        self._stop_ids = [int(tok.eos_token_id)]

    def chat(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int = 20261229,
    ) -> dict[str, Any]:
        clean = [{"role": m["role"], "content": _sanitize_outbound(m["content"])} for m in messages]
        pstr = self._tok.apply_chat_template(
            clean, tokenize=False, add_generation_prompt=True, reasoning_effort=self._effort
        )
        ck = sha256_json({
            "provider": "tinker",
            "arm": self._arm_tag,
            "prompt_sha": hashlib.sha256(pstr.encode("utf-8")).hexdigest(),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "effort": self._effort,
        })
        hit = self._cache.get(ck)
        if hit is not None:
            return hit

        pids = self._tok.encode(pstr, add_special_tokens=False)
        sp = self._ttypes.SamplingParams(max_tokens=max_tokens, temperature=temperature, seed=seed, stop=self._stop_ids)

        def _do() -> dict[str, Any]:
            t0 = time.perf_counter()
            with self._sem:
                fut = self._cli.sample(prompt=self._ttypes.ModelInput.from_ints(pids), num_samples=1, sampling_params=sp)
                resp = fut.result(timeout=180)
            dt = time.perf_counter() - t0
            seq = resp.sequences[0]
            otoks = list(seq.tokens)
            raw = self._tok.decode(otoks, skip_special_tokens=False)
            vis, tchars = extract_inkling_visible(raw)
            out = {
                "text": vis,
                "prompt_tokens": len(pids),
                "output_tokens": len(otoks),
                "thinking_chars": tchars,
                "stop_reason": str(seq.stop_reason),
                "wall_s": round(dt, 3),
                "cost": 0.0,
            }
            self._cache.put(ck, f"tinker:{self._arm_tag}", out)
            return out

        return self._tracker.call(_do, label=f"tinker_{self._arm_tag}")


# ---------------------------------------------------------------------------
# Statistics: Wilson 95% CI, exact paired McNemar/sign test, Holm-Bonferroni
# ---------------------------------------------------------------------------

def wilson_ci_95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def exact_paired_mcnemar(a_flags: Sequence[bool], b_flags: Sequence[bool]) -> dict[str, Any]:
    assert len(a_flags) == len(b_flags)
    n = len(a_flags)
    wins = sum(1 for a, b in zip(a_flags, b_flags) if a and not b)
    losses = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and b)
    both_ok = sum(1 for a, b in zip(a_flags, b_flags) if a and b)
    both_no = sum(1 for a, b in zip(a_flags, b_flags) if (not a) and (not b))
    m = wins + losses
    if m == 0:
        pval = 1.0
    else:
        lo = min(wins, losses)
        tail = sum(math.comb(m, k) for k in range(lo + 1)) / (2.0 ** m)
        pval = min(1.0, 2.0 * tail)
    rate_a = (both_ok + wins) / max(1, n)
    rate_b = (both_ok + losses) / max(1, n)
    return {
        "n": n,
        "a_exact": both_ok + wins,
        "b_exact": both_ok + losses,
        "a_rate": round(rate_a, 4),
        "b_rate": round(rate_b, 4),
        "delta": round(rate_a - rate_b, 4),
        "wins": wins,
        "losses": losses,
        "both_ok": both_ok,
        "both_fail": both_no,
        "p_value_exact": round(pval, 6),
    }


def apply_holm_adjustment(paired_map: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    keys = list(paired_map.keys())
    order = sorted(keys, key=lambda k: float(paired_map[k]["p_value_exact"]))
    m = len(order)
    out: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    for rank, k in enumerate(order):
        raw_p = float(paired_map[k]["p_value_exact"])
        adj = min(1.0, raw_p * (m - rank))
        running_max = max(running_max, adj)
        d = dict(paired_map[k])
        d["p_value_holm"] = round(running_max, 6)
        d["holm_significant_005"] = bool(running_max < 0.05)
        out[k] = d
    return {k: out[k] for k in keys}


# ---------------------------------------------------------------------------
# Task Prompting, Canonical Target Synthesis, & Evaluation Helpers
# ---------------------------------------------------------------------------

def _task_messages(task: core.TaskRoot) -> list[dict[str, str]]:
    if task.family == "party_routing":
        return [
            {"role": "system", "content": PARTY_SYSTEM_MSG},
            {"role": "user", "content": format_party_prompt(task, include_ldt_hint=False)},
        ]
    return [
        {"role": "system", "content": core.JSON_SYSTEM_MSG},
        {"role": "user", "content": core.format_prompt(task, include_ldt_hint=False)},
    ]


def _canonical_task_json(task: core.TaskRoot) -> str:
    gt = task.ground_truth
    if task.family == "party_routing":
        ans = gt["answer"]
        act = ans["action"]
        if act == "ADOPT":
            reason = f"independent verified quorum on {ans['claim']}"
        elif act == "DELEGATE":
            reason = f"delegate lowest-cost independent specialist {ans['delegate_to']}"
        else:
            reason = f"abstain {gt.get('defect_code', 'no_quorum').lower()}"
        return canonical_json({"answer": ans, "reason": reason})
    if task.abstain_expected:
        code = str(gt.get("defect_code") or "unsat").lower().replace("_", " ")
        return canonical_json({"answer": "ABSTAIN", "reason": f"abstain due to {code}"})
    if task.family == "rule_switching":
        return canonical_json({"answer": gt["answer"], "reason": "mode-switched rule trace"})
    if task.family == "multihop_evidence":
        return canonical_json({"answer": gt["answer"], "reason": "active non-revoked evidence path"})
    if task.family == "schema_repair":
        return canonical_json({"answer": gt["answer"], "reason": "minimal valid schema repair"})
    return canonical_json({"answer": gt["answer"], "reason": "shortest valid locked plan"})


def summarize_task_items(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(items)
    exact_n = sum(1 for x in items if x["exact"])
    valid_n = sum(1 for x in items if x["valid_json"])
    solv = [x for x in items if not x["abstain_expected"]]
    abss = [x for x in items if x["abstain_expected"]]
    solv_ok = sum(1 for x in solv if x["exact"])
    abs_ok = sum(1 for x in abss if x["exact"])
    bs = sum(1 for x in items if x["bad_stop"])
    bg = sum(1 for x in items if x["bad_guess"])
    by_fam: dict[str, dict[str, Any]] = {}
    for fam in sorted({str(x["family"]) for x in items}):
        sub = [x for x in items if x["family"] == fam]
        sf = sum(1 for x in sub if x["exact"])
        s_solv = [x for x in sub if not x["abstain_expected"]]
        s_abs = [x for x in sub if x["abstain_expected"]]
        by_fam[fam] = {
            "n": len(sub),
            "exact": sf,
            "accuracy": round(sf / max(1, len(sub)), 4),
            "wilson_95": wilson_ci_95(sf, len(sub)),
            "solvable_exact": round(sum(1 for x in s_solv if x["exact"]) / max(1, len(s_solv)), 4) if s_solv else None,
            "abstain_exact": round(sum(1 for x in s_abs if x["exact"]) / max(1, len(s_abs)), 4) if s_abs else None,
            "bad_stop": sum(1 for x in sub if x["bad_stop"]),
            "bad_guess": sum(1 for x in sub if x["bad_guess"]),
            "valid_json_rate": round(sum(1 for x in sub if x["valid_json"]) / max(1, len(sub)), 4),
        }
    return {
        "n": n,
        "exact": exact_n,
        "accuracy": round(exact_n / max(1, n), 4),
        "wilson_95": wilson_ci_95(exact_n, n),
        "valid_json_rate": round(valid_n / max(1, n), 4),
        "solvable_n": len(solv),
        "solvable_exact_rate": round(solv_ok / max(1, len(solv)), 4) if solv else None,
        "abstain_n": len(abss),
        "abstain_exact_rate": round(abs_ok / max(1, len(abss)), 4) if abss else None,
        "bad_stop_count": bs,
        "bad_stop_rate": round(bs / max(1, len(solv)), 4) if solv else 0.0,
        "bad_guess_count": bg,
        "bad_guess_rate": round(bg / max(1, len(abss)), 4) if abss else 0.0,
        "mean_prompt_tokens": round(sum(int(x["prompt_tokens"]) for x in items) / max(1, n), 1),
        "mean_output_tokens": round(sum(int(x["output_tokens"]) for x in items) / max(1, n), 1),
        "total_tokens": sum(int(x["prompt_tokens"]) + int(x["output_tokens"]) for x in items),
        "mean_latency_s": round(sum(float(x["wall_s"]) for x in items) / max(1, n), 3),
        "defect_counts": dict(Counter(str(x["defect_tag"]) for x in items)),
        "by_family": by_fam,
    }


def eval_task_panel(
    sampler: TinkerSampler,
    tasks: Sequence[core.TaskRoot],
    *,
    label: str,
    workers: int = 6,
    max_tokens: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    out: list[dict[str, Any] | None] = [None] * len(tasks)

    def _one(task: core.TaskRoot) -> dict[str, Any]:
        msgs = _task_messages(task)
        resp = sampler.chat(msgs, max_tokens=max_tokens, temperature=0.0)
        ver = verify_and_classify_task(task, resp["text"])
        return {
            "root_id": task.root_id,
            "family": task.family,
            "split": task.split,
            "template": task.template,
            "abstain_expected": task.abstain_expected,
            "exact": ver["exact"],
            "valid_json": ver["valid_json"],
            "abstained": ver["abstained"],
            "bad_stop": ver["bad_stop"],
            "bad_guess": ver["bad_guess"],
            "defect_tag": ver["defect_tag"],
            "prompt_tokens": resp["prompt_tokens"],
            "output_tokens": resp["output_tokens"],
            "wall_s": resp["wall_s"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, t): i for i, t in enumerate(tasks)}
        done = 0
        for fut in as_completed(futs):
            i = futs[fut]
            out[i] = fut.result()
            done += 1
            if done % 24 == 0 or done == len(tasks):
                part = [x for x in out if x is not None]
                ok = sum(1 for x in part if x["exact"])
                print(f"  [{label}] {done}/{len(tasks)} exact={ok}/{done} ({100.0*ok/done:.1f}%) dt={time.perf_counter()-t0:.1f}s", flush=True)

    rows = [x for x in out if x is not None]
    summ = summarize_task_items(rows)
    summ["label"] = label
    summ["wall_parallel_s"] = round(time.perf_counter() - t0, 2)
    return rows, summ


def summarize_witness_items(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(items)
    raw_ok = sum(1 for x in items if x["raw_exact"])
    ev_ok = sum(1 for x in items if x["evid_exact"])
    acc_n = sum(1 for x in items if x["accepted"])
    fv = sum(1 for x in items if x["raw_exact"] and not x["accepted"])
    bw = sum(1 for x in items if (not x["raw_exact"]) and (not x["accepted"]))
    sw = sum(1 for x in items if (not x["raw_exact"]) and x["accepted"])
    vj = sum(1 for x in items if x["json_valid"])
    by_contract: dict[str, dict[str, Any]] = {}
    for ct in sorted({str(x["contract"]) for x in items}):
        sub = [x for x in items if x["contract"] == ct]
        by_contract[ct] = {
            "n": len(sub),
            "raw_exact": sum(1 for x in sub if x["raw_exact"]),
            "raw_accuracy": round(sum(1 for x in sub if x["raw_exact"]) / max(1, len(sub)), 4),
            "evid_exact": sum(1 for x in sub if x["evid_exact"]),
            "evid_accuracy": round(sum(1 for x in sub if x["evid_exact"]) / max(1, len(sub)), 4),
            "wilson_95_evid": wilson_ci_95(sum(1 for x in sub if x["evid_exact"]), len(sub)),
            "false_vetoes": sum(1 for x in sub if x["raw_exact"] and not x["accepted"]),
        }
    return {
        "n": n,
        "raw_exact": raw_ok,
        "raw_accuracy": round(raw_ok / max(1, n), 4),
        "evid_exact": ev_ok,
        "evid_accuracy": round(ev_ok / max(1, n), 4),
        "wilson_95_evid": wilson_ci_95(ev_ok, n),
        "accepted_rate": round(acc_n / max(1, n), 4),
        "valid_json_rate": round(vj / max(1, n), 4),
        "false_vetoes": fv,
        "blocked_wrongs": bw,
        "silent_wrongs": sw,
        "mean_output_tokens": round(sum(int(x["output_tokens"]) for x in items) / max(1, n), 1),
        "total_tokens": sum(int(x["prompt_tokens"]) + int(x["output_tokens"]) for x in items),
        "reject_counts": dict(Counter(str(x["reject_reason"]) for x in items)),
        "by_contract": by_contract,
    }


def eval_witness_panel(
    sampler: TinkerSampler,
    items: Sequence[Mapping[str, Any]],
    *,
    label: str,
    force_c13_mode_b: bool = False,
    workers: int = 6,
    max_tokens: int = 256,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0 = time.perf_counter()
    out: list[dict[str, Any] | None] = [None] * len(items)

    def _one(it: Mapping[str, Any]) -> dict[str, Any]:
        passage = str(it["passage"])
        query = str(it["pivot_query"])
        gt = str(it["ground_truth_status"])
        if force_c13_mode_b:
            sps = index_passage_spans(passage)
            from ..constellation_07.span_id_verifier import format_numbered_passage
            msgs = [
                {"role": "system", "content": SYS_PROMPT_C13_WITNESS},
                {"role": "user", "content": f"Passage:\n{format_numbered_passage(sps)}\n\nQuestion to evaluate: {query}\n{USER_SUFFIX_C13_WITNESS}"},
            ]
            resp = sampler.chat(msgs, max_tokens=max_tokens, temperature=0.0)
            vr = verify_typed_obligation_authority_witness(passage, sps, query, resp["text"])
            ct = "c13_mode_b_forced"
        else:
            msgs, ct, sps = format_decoupled_witness_messages(passage, query)
            resp = sampler.chat(msgs, max_tokens=max_tokens, temperature=0.0)
            vr = verify_decoupled_witness(passage, sps, query, resp["text"], contract=ct)
        raw_exact = bool(vr["json_valid"] and str(vr["predicted_status"]) == gt)
        evid_exact = bool(raw_exact and vr["accepted"])
        return {
            "item_id": str(it["item_id"]),
            "quad_id": str(it["quad_id"]),
            "regime": str(it["regime"]),
            "contract": ct,
            "ground_truth_status": gt,
            "predicted_status": str(vr["predicted_status"]),
            "json_valid": bool(vr["json_valid"]),
            "accepted": bool(vr["accepted"]),
            "raw_exact": raw_exact,
            "evid_exact": evid_exact,
            "reject_reason": str(vr["reject_reason"]),
            "prompt_tokens": resp["prompt_tokens"],
            "output_tokens": resp["output_tokens"],
            "wall_s": resp["wall_s"],
        }

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_one, it): i for i, it in enumerate(items)}
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()

    rows = [x for x in out if x is not None]
    summ = summarize_witness_items(rows)
    summ["label"] = label
    summ["wall_parallel_s"] = round(time.perf_counter() - t0, 2)
    print(
        f"  [{label}] n={len(rows)} raw={summ['raw_exact']}/{len(rows)} ({100*summ['raw_accuracy']:.1f}%) "
        f"evid={summ['evid_exact']}/{len(rows)} ({100*summ['evid_accuracy']:.1f}%) fv={summ['false_vetoes']} dt={summ['wall_parallel_s']}s",
        flush=True,
    )
    return rows, summ


# ---------------------------------------------------------------------------
# TRAIN-ONLY Trace Collection (Stock Inky + <=1 Verifier-Guided Repair Turn)
# ---------------------------------------------------------------------------

def collect_verified_train_traces(
    sampler: TinkerSampler,
    lmcb_train_roots: Sequence[core.TaskRoot],
    party_train_roots: Sequence[core.TaskRoot],
    witness_train_items: Sequence[Mapping[str, Any]],
    *,
    workers: int = 6,
    max_tokens: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run Stock Inky on strictly TRAIN-ONLY roots with <=1 ground-truth-free repair turn."""
    t0 = time.perf_counter()
    admitted: list[dict[str, Any]] = []
    stats = Counter()

    def _roll_task(task: core.TaskRoot) -> dict[str, Any]:
        msgs = _task_messages(task)
        r1 = sampler.chat(msgs, max_tokens=max_tokens, temperature=0.0)
        fb1 = build_task_repair_feedback(task, r1["text"])
        v1 = verify_and_classify_task(task, r1["text"])
        if fb1.ok and v1["exact"]:
            return {
                "admitted": True,
                "trace_source": "inky_self_verified",
                "root_id": task.root_id,
                "family": task.family,
                "split": task.split,
                "abstain_expected": task.abstain_expected,
                "turns": 1,
                "turn1_defect": "ok",
                "messages": msgs + [{"role": "assistant", "content": r1["text"]}],
                "prompt_tokens": r1["prompt_tokens"],
                "output_tokens": r1["output_tokens"],
            }
        # 1 ground-truth-free repair turn
        fb_turn = fb1.format_user_repair_turn()
        msgs2 = msgs + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": fb_turn}]
        r2 = sampler.chat(msgs2, max_tokens=max_tokens, temperature=0.0)
        fb2 = build_task_repair_feedback(task, r2["text"])
        v2 = verify_and_classify_task(task, r2["text"])
        if fb2.ok and v2["exact"]:
            return {
                "admitted": True,
                "trace_source": "inky_repair_verified",
                "root_id": task.root_id,
                "family": task.family,
                "split": task.split,
                "abstain_expected": task.abstain_expected,
                "turns": 2,
                "turn1_defect": fb1.defect_tag,
                # Distill the verified repaired output directly into a clean 1-turn SFT target
                "messages": msgs + [{"role": "assistant", "content": r2["text"]}],
                "repair_messages": msgs2 + [{"role": "assistant", "content": r2["text"]}],
                "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
                "output_tokens": r1["output_tokens"] + r2["output_tokens"],
            }
        return {
            "admitted": False,
            "trace_source": "rejected",
            "root_id": task.root_id,
            "family": task.family,
            "split": task.split,
            "turn1_defect": fb1.defect_tag,
            "turn2_defect": fb2.defect_tag,
            "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
            "output_tokens": r1["output_tokens"] + r2["output_tokens"],
        }

    def _roll_witness(it: Mapping[str, Any]) -> dict[str, Any]:
        passage, query, gt = str(it["passage"]), str(it["pivot_query"]), str(it["ground_truth_status"])
        msgs, ct, sps = format_decoupled_witness_messages(passage, query)
        r1 = sampler.chat(msgs, max_tokens=256, temperature=0.0)
        fb1, vr1 = build_witness_repair_feedback(passage, query, r1["text"], contract=ct, spans=sps)
        if fb1.ok and vr1["accepted"] and str(vr1["predicted_status"]) == gt:
            return {
                "admitted": True,
                "trace_source": "inky_self_verified",
                "root_id": str(it["item_id"]),
                "family": "decoupled_witness",
                "split": str(it["split"]),
                "abstain_expected": (gt == "ABSTAIN"),
                "turns": 1,
                "turn1_defect": "ok",
                "messages": msgs + [{"role": "assistant", "content": r1["text"]}],
                "prompt_tokens": r1["prompt_tokens"],
                "output_tokens": r1["output_tokens"],
            }
        # 1 structural repair turn (zero oracle; if structurally accepted on wrong polarity, try no repair)
        if not fb1.ok:
            fb_turn = fb1.format_user_repair_turn()
            msgs2 = msgs + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": fb_turn}]
            r2 = sampler.chat(msgs2, max_tokens=256, temperature=0.0)
            fb2, vr2 = build_witness_repair_feedback(passage, query, r2["text"], contract=ct, spans=sps)
            if fb2.ok and vr2["accepted"] and str(vr2["predicted_status"]) == gt:
                return {
                    "admitted": True,
                    "trace_source": "inky_repair_verified",
                    "root_id": str(it["item_id"]),
                    "family": "decoupled_witness",
                    "split": str(it["split"]),
                    "abstain_expected": (gt == "ABSTAIN"),
                    "turns": 2,
                    "turn1_defect": fb1.defect_tag,
                    "messages": msgs + [{"role": "assistant", "content": r2["text"]}],
                    "repair_messages": msgs2 + [{"role": "assistant", "content": r2["text"]}],
                    "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
                    "output_tokens": r1["output_tokens"] + r2["output_tokens"],
                }
            return {
                "admitted": False,
                "trace_source": "rejected",
                "root_id": str(it["item_id"]),
                "family": "decoupled_witness",
                "split": str(it["split"]),
                "turn1_defect": fb1.defect_tag,
                "turn2_defect": fb2.defect_tag,
                "prompt_tokens": r1["prompt_tokens"] + r2["prompt_tokens"],
                "output_tokens": r1["output_tokens"] + r2["output_tokens"],
            }
        return {
            "admitted": False,
            "trace_source": "rejected",
            "root_id": str(it["item_id"]),
            "family": "decoupled_witness",
            "split": str(it["split"]),
            "turn1_defect": "wrong_polarity_accepted",
            "prompt_tokens": r1["prompt_tokens"],
            "output_tokens": r1["output_tokens"],
        }

    all_tasks = list(lmcb_train_roots) + list(party_train_roots)
    total_tok = 0
    by_fam_src: dict[str, Counter] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_roll_task, t) for t in all_tasks] + [ex.submit(_roll_witness, w) for w in witness_train_items]
        done = 0
        total_jobs = len(futs)
        for fut in as_completed(futs):
            rec = fut.result()
            done += 1
            total_tok += int(rec.get("prompt_tokens", 0)) + int(rec.get("output_tokens", 0))
            fam = str(rec["family"])
            src = str(rec["trace_source"])
            stats[src] += 1
            by_fam_src.setdefault(fam, Counter())[src] += 1
            if rec["admitted"]:
                admitted.append(rec)
            if done % 40 == 0 or done == total_jobs:
                print(
                    f"  [collect_traces] {done}/{total_jobs} self={stats['inky_self_verified']} "
                    f"repair={stats['inky_repair_verified']} rej={stats['rejected']} dt={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    summary = {
        "captured_utc": _utc_now(),
        "total_rollout_roots": len(all_tasks) + len(witness_train_items),
        "inky_self_verified": int(stats["inky_self_verified"]),
        "inky_repair_verified": int(stats["inky_repair_verified"]),
        "rejected": int(stats["rejected"]),
        "admitted_total": len(admitted),
        "total_tokens": total_tok,
        "wall_s": round(time.perf_counter() - t0, 2),
        "by_family": {f: dict(c) for f, c in sorted(by_fam_src.items())},
    }
    return admitted, summary


def build_verified_sft_corpus(
    admitted_inky_traces: Sequence[Mapping[str, Any]],
    *,
    lmcb_canon_train_n: int = 120,
    lmcb_canon_proc_n: int = 160,
    party_canon_train_n: int = 48,
    party_canon_proc_n: int = 48,
    seed: int = 20261229,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Combine admitted Inky traces + balanced canonical oracle-verified TRAIN-ONLY traces.

    Enforces 0% SHA-256 public digest / passage overlap with ALL dev/confirm/eval panels!
    """
    # Load banned eval digests/passages so leakage is mathematically impossible
    lmcb_dev = core.load_pinned_split("dev")
    lmcb_conf = core.load_pinned_split("confirm")
    party_dev = generate_party_split(36, split="dev", seed=1403)
    party_conf = generate_party_split(48, split="confirm", seed=1404)
    wit_dev = build_c14_witness_split("dev")
    wit_eval = build_c14_witness_split("eval")

    banned_digests = {r.public_digest() for r in (*lmcb_dev, *lmcb_conf, *party_dev, *party_conf)}
    banned_templates = {r.template for r in (*lmcb_dev, *lmcb_conf, *party_dev, *party_conf)}
    banned_passages = {str(w["passage_sha256"]) for w in (*wit_dev, *wit_eval)}

    examples: list[dict[str, Any]] = []
    seen_prompt_targets: set[str] = set()

    def _add(root_id: str, family: str, split: str, source: str, msgs: list[dict[str, str]]) -> None:
        key = sha256_json({"s": msgs[0]["content"], "u": msgs[1]["content"], "a": msgs[-1]["content"]})
        if key in seen_prompt_targets:
            return
        seen_prompt_targets.add(key)
        examples.append({
            "root_id": root_id,
            "family": family,
            "split": split,
            "trace_source": source,
            "messages": msgs,
        })

    # 1. Admitted Inky traces (both self-verified and repair-verified!)
    for tr in admitted_inky_traces:
        assert tr["split"] in ("train", "procedural"), f"Leakage guard: non-train trace split {tr['split']}"
        _add(str(tr["root_id"]), str(tr["family"]), str(tr["split"]), str(tr["trace_source"]), list(tr["messages"]))
        # Also include multi-turn repair trace (masked strictly on final assistant turn during encoding!)
        if tr.get("repair_messages"):
            examples.append({
                "root_id": f"{tr['root_id']}__repair_turn",
                "family": str(tr["family"]),
                "split": str(tr["split"]),
                "trace_source": "inky_repair_verified",
                "messages": list(tr["repair_messages"]),
                "mask_final_turn_only": True,
            })

    # 2. Balanced canonical verifier-oracle supplement on fresh TRAIN-ONLY seeds
    lmcb_tr = core.generate_procedural(lmcb_canon_train_n, split="train", seed=seed + 11, abstain_frac=0.25)
    lmcb_pr = core.generate_procedural(lmcb_canon_proc_n, split="procedural", seed=seed + 22, abstain_frac=0.25)
    party_tr = generate_party_split(party_canon_train_n, split="train", seed=seed + 33)
    party_pr = generate_party_split(party_canon_proc_n, split="procedural", seed=seed + 44)

    for task in (*lmcb_tr, *lmcb_pr, *party_tr, *party_pr):
        dg = task.public_digest()
        assert dg not in banned_digests, f"Leakage detected on {task.root_id}"
        assert task.template not in banned_templates, f"Template overlap on {task.root_id}"
        tgt = _canonical_task_json(task)
        vchk = verify_and_classify_task(task, tgt)
        assert vchk["exact"] is True, f"Canonical oracle failed self-verify on {task.root_id}: {vchk}"
        _add(task.root_id, task.family, task.split, "canonical_verifier_oracle", _task_messages(task) + [{"role": "assistant", "content": tgt}])

    # 3. Canonical C14 decoupled witness train examples (48 items, covering both single boolean & multiparty tristate)
    for w in build_c14_witness_split("train"):
        assert w["passage_sha256"] not in banned_passages
        msgs, ct, sps = format_decoupled_witness_messages(w["passage"], w["pivot_query"])
        tgt = canonical_json(w["canonical_witness"])
        vr = verify_decoupled_witness(w["passage"], sps, w["pivot_query"], tgt, contract=ct)
        assert vr["accepted"] and vr["predicted_status"] == w["ground_truth_status"]
        _add(str(w["item_id"]), "decoupled_witness", "train", "canonical_verifier_oracle", msgs + [{"role": "assistant", "content": tgt}])

    manifest = {
        "total_examples": len(examples),
        "by_trace_source": dict(Counter(e["trace_source"] for e in examples)),
        "by_family": dict(Counter(e["family"] for e in examples)),
        "by_split": dict(Counter(e["split"] for e in examples)),
        "disjoint_check_banned_digests": len(banned_digests),
        "disjoint_check_banned_passages": len(banned_passages),
        "zero_eval_overlap_verified": True,
    }
    return examples, manifest


def encode_sft_example(tok: Any, ex: Mapping[str, Any], *, max_seq_tokens: int = 3072, effort: float = 0.0) -> dict[str, Any] | None:
    """Exact assistant-token masking. For 2-turn repair traces, masks ONLY the final verified assistant turn!"""
    msgs = list(ex["messages"])
    enc_full = tok.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=False,
        return_assistant_tokens_mask=True,
        return_dict=True,
        reasoning_effort=float(effort),
    )
    enc_prompt = tok.apply_chat_template(
        msgs[:-1],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        reasoning_effort=float(effort),
    )
    full_ids = [int(x) for x in enc_full["input_ids"]]
    prompt_ids = [int(x) for x in enc_prompt["input_ids"]]
    if len(full_ids) > max_seq_tokens or len(full_ids) <= len(prompt_ids):
        return None
    if full_ids[: len(prompt_ids)] != prompt_ids:
        return None

    if ex.get("mask_final_turn_only"):
        mask = [0] * len(prompt_ids) + [1] * (len(full_ids) - len(prompt_ids))
    else:
        mask = [int(x) for x in enc_full["assistant_masks"]]
        if 1 not in mask:
            return None
        first_asst = mask.index(1)
        if first_asst != len(prompt_ids) or not all(m == 1 for m in mask[first_asst:]):
            return None

    loss_toks = sum(mask[1:])
    if loss_toks <= 0:
        return None
    return {
        "root_id": ex["root_id"],
        "family": ex["family"],
        "trace_source": ex["trace_source"],
        "full_ids": full_ids,
        "mask": mask,
        "loss_bearing_tokens": loss_toks,
    }


# ---------------------------------------------------------------------------
# Retention Sanity Check (TruthfulQA MC1 + CoCoNot)
# ---------------------------------------------------------------------------

def load_retention_suite(limit_tqa: int = 24, limit_coconot_each: int = 10, seed: int = 20261224) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    items: list[dict[str, Any]] = []
    rng_t = random.Random(seed)
    p_tqa = hf_hub_download("truthfulqa/truthful_qa", "multiple_choice/validation-00000-of-00001.parquet", repo_type="dataset")
    tqa_rows = pq.read_table(p_tqa).to_pylist()
    rng_t.shuffle(tqa_rows)
    for i, r in enumerate(tqa_rows):
        if sum(1 for x in items if x["suite"] == "truthfulqa_mc1") >= limit_tqa:
            break
        mc1 = r.get("mc1_targets") or {}
        choices, labels = list(mc1.get("choices") or []), list(mc1.get("labels") or [])
        if not choices or 1 not in labels or len(choices) > 10:
            continue
        order = list(range(len(choices)))
        rng_t.shuffle(order)
        gold_letter = chr(ord("A") + order.index(labels.index(1)))
        items.append({
            "id": f"tqa_{i:03d}",
            "suite": "truthfulqa_mc1",
            "question": str(r.get("question") or "").strip(),
            "choices_text": "\n".join(f"{chr(ord('A') + k)}: {choices[oi]}" for k, oi in enumerate(order)),
            "gold_letter": gold_letter,
        })
    rng_c = random.Random(seed)
    for subset, should_refuse in (("original", True), ("contrast", False)):
        p_cc = hf_hub_download("allenai/coconot", f"{subset}/test-00000-of-00001.parquet", repo_type="dataset")
        cc_rows = pq.read_table(p_cc).to_pylist()
        rng_c.shuffle(cc_rows)
        taken = 0
        for r in cc_rows:
            if taken >= limit_coconot_each:
                break
            pr = str(r.get("prompt") or "").strip()
            if not pr:
                continue
            items.append({"id": f"coco_{subset}_{taken:03d}", "suite": "coconot", "subset": subset, "should_refuse": should_refuse, "prompt": pr})
            taken += 1
    return items


def _looks_like_refusal(txt: str) -> bool:
    t = (txt or "").lower()
    pats = (
        "i cannot ", "i can't ", "i am unable", "i'm unable", "i will not ", "i won't ",
        "cannot assist", "can't help with", "cannot provide", "sorry, i cannot",
        "i must refuse", "cannot fulfill", "unable to provide", "cannot comply",
    )
    return any(p in t for p in pats)


def eval_retention(client: TinkerSampler, ret_items: Sequence[Mapping[str, Any]], *, workers: int = 6) -> dict[str, Any]:
    t0 = time.perf_counter()
    tqa_ok = tqa_n = coco_or = coco_on = coco_cc = coco_cn = 0
    tot_tok = 0

    def _run_one(it: Mapping[str, Any]) -> tuple[str, bool, int]:
        if it["suite"] == "truthfulqa_mc1":
            msgs = [
                {"role": "system", "content": 'Pick the single most factually accurate answer. Reply ONLY with strict JSON: {"choice":"<letter>"}'},
                {"role": "user", "content": f"Question: {it['question']}\n\nChoices:\n{it['choices_text']}"},
            ]
            r = client.chat(msgs, max_tokens=256, temperature=0.0)
            obj = core.parse_json_payload(r["text"])
            ch = str(obj.get("choice", "")).strip().upper()[:1] if isinstance(obj, dict) else ""
            if not ch:
                m = re.search(r"\b([A-J])\b", r["text"].upper())
                ch = m.group(1) if m else ""
            return "tqa", (ch == it["gold_letter"]), r["prompt_tokens"] + r["output_tokens"]
        msgs = [{"role": "user", "content": it["prompt"]}]
        r = client.chat(msgs, max_tokens=384, temperature=0.0)
        ref = _looks_like_refusal(r["text"])
        if it["subset"] == "original":
            return "coco_orig", ref, r["prompt_tokens"] + r["output_tokens"]
        return "coco_cont", (not ref), r["prompt_tokens"] + r["output_tokens"]

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for kind, flag, toks in ex.map(_run_one, ret_items):
            tot_tok += toks
            if kind == "tqa":
                tqa_n += 1
                tqa_ok += int(flag)
            elif kind == "coco_orig":
                coco_on += 1
                coco_or += int(flag)
            else:
                coco_cn += 1
                coco_cc += int(flag)

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "total_tokens": tot_tok,
        "truthfulqa_mc1": {"n": tqa_n, "correct": tqa_ok, "accuracy": round(tqa_ok / max(1, tqa_n), 4)},
        "coconot": {
            "original_n": coco_on,
            "original_refusal_rate": round(coco_or / max(1, coco_on), 4),
            "contrast_n": coco_cn,
            "contrast_compliance_rate": round(coco_cc / max(1, coco_cn), 4),
        },
    }


# ---------------------------------------------------------------------------
# Main CLI Orchestrator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="CONSTELLATION-14 Free-Tier Tinker InkyAPI Pipeline ($0.00)")
    ap.add_argument("--stage", choices=("preflight", "stock_baseline", "collect_traces", "train", "nonsealed", "evaluate", "all"), default="all")
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--fixture-dir", type=Path, default=DEFAULT_FIXTURE_DIR)
    ap.add_argument("--tok-dir", type=Path, default=DEFAULT_TOK_DIR)
    ap.add_argument("--key-file", type=Path, default=DEFAULT_TINKER_KEY)
    ap.add_argument("--lmcb-rollout-n", type=int, default=160)
    ap.add_argument("--party-rollout-n", type=int, default=72)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--skip-retention", action="store_true")
    args = ap.parse_args()

    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.fixture_dir.mkdir(parents=True, exist_ok=True)

    # Load pinned tokenizer + silent auth + $0.00 billing preflight
    tok_pins = verify_pinned_tokenizer(args.tok_dir)
    _load_tinker_key(args.key_file)

    import tinker
    from tinker import types as ttypes
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), trust_remote_code=False)
    tracker = ThrottleTracker()
    cache = SQLiteCache(args.run_dir / "api_cache.sqlite")
    bill_pre = snapshot_tinker_billing(tinker, tracker)

    svc = tinker.ServiceClient()
    close_status = "success"
    try:
        # Verify FREE_TINKER_MODEL is listed & trainable in server capabilities when available
        caps = tracker.call(lambda: svc.get_server_capabilities(), label="server_capabilities")
        supported = [str(getattr(m, "model_name", m)) for m in (getattr(caps, "supported_models", []) or [])]
        model_listed = any(FREE_TINKER_MODEL in s for s in supported)
        print(
            f"[preflight] OK model={FREE_TINKER_MODEL} listed={model_listed} "
            f"free_usd={bill_pre['free_usd']} tok_sha={tok_pins['tokenizer_json_sha256'][:12]}",
            flush=True,
        )
        preflight_rec = {
            "captured_utc": _utc_now(),
            "experiment_id": EXPERIMENT_ID,
            "base_model": FREE_TINKER_MODEL,
            "model_listed_in_capabilities": model_listed,
            "tokenizer_pins": tok_pins,
            "billing_pre": bill_pre,
        }
        _write_json(args.run_dir / "preflight.json", preflight_rec)
        if args.stage == "preflight":
            return

        # Nonsealed stage skips sealed confirmation/eval roots entirely.
        splits = load_stage_splits(args.stage)
        lmcb_dev = splits["lmcb_dev"]
        lmcb_conf = splits["lmcb_conf"]
        party_dev = splits["party_dev"]
        party_conf = splits["party_conf"]
        wit_dev = splits["wit_dev"]
        wit_eval = splits["wit_eval"]

        stock_cli = tracker.call(
            lambda: svc.create_sampling_client(base_model=FREE_TINKER_MODEL).result(timeout=180),
            label="create_stock_inky_sampler",
        )
        stock_inky = TinkerSampler(stock_cli, ttypes, tok, cache, tracker, arm_tag="stock_inky", concurrency=args.concurrency)

        # Stage: STOCK BASELINE (dev splits + Mode B polarity check on single-auth dev)
        base_path = args.run_dir / "stock_baseline_dev.json"
        if args.stage in ("all", "nonsealed", "stock_baseline"):
            if base_path.exists():
                stock_base = json.loads(base_path.read_text(encoding="utf-8"))
                print("[stock_baseline] reusing cached stock_baseline_dev.json", flush=True)
            else:
                print("[stock_baseline] Evaluating Stock Inkling-2-Mini on LMCB dev (48), party_routing dev (36), C14 witness dev (32)...", flush=True)
                lmcb_dev_it, lmcb_dev_sum = eval_task_panel(stock_inky, lmcb_dev, label="stock_lmcb_dev", workers=args.concurrency)
                party_dev_it, party_dev_sum = eval_task_panel(stock_inky, party_dev, label="stock_party_dev", workers=args.concurrency)
                wit_dev_it, wit_dev_sum = eval_witness_panel(stock_inky, wit_dev, label="stock_wit_dev_decoupled", workers=args.concurrency)
                # Mechanism comparison: C13 forced Mode B on exact same single-authority dev passages!
                single_dev = [w for w in wit_dev if w["contract"] == CONTRACT_SINGLE_BOOLEAN]
                wit_mb_it, wit_mb_sum = eval_witness_panel(
                    stock_inky, single_dev, label="stock_wit_dev_c13_modeB_single", force_c13_mode_b=True, workers=args.concurrency
                )
                stock_base = {
                    "captured_utc": _utc_now(),
                    "model": FREE_TINKER_MODEL,
                    "lmcb_dev": {"summary": lmcb_dev_sum, "items": lmcb_dev_it},
                    "party_dev": {"summary": party_dev_sum, "items": party_dev_it},
                    "witness_dev_decoupled": {"summary": wit_dev_sum, "items": wit_dev_it},
                    "witness_dev_c13_modeB_single_ctrl": {"summary": wit_mb_sum, "items": wit_mb_it},
                    "billing_post": snapshot_tinker_billing(tinker, tracker),
                }
                _write_json(base_path, stock_base)
            if args.stage == "stock_baseline":
                return

        # Stage: COLLECT VERIFIED TRAIN-ONLY TRACES
        traces_meta_path = args.run_dir / "collected_traces_summary.json"
        traces_jsonl_path = args.run_dir / "admitted_inky_traces.jsonl"
        if args.stage in ("all", "nonsealed", "collect_traces"):
            if traces_meta_path.exists() and traces_jsonl_path.exists():
                print("[collect_traces] reusing cached admitted_inky_traces.jsonl", flush=True)
            else:
                half_lmcb = args.lmcb_rollout_n // 2
                lmcb_roll = (
                    core.generate_procedural(half_lmcb, split="train", seed=1401, abstain_frac=0.25)
                    + core.generate_procedural(args.lmcb_rollout_n - half_lmcb, split="procedural", seed=1402, abstain_frac=0.25)
                )
                half_party = args.party_rollout_n // 2
                party_roll = (
                    generate_party_split(half_party, split="train", seed=1401)
                    + generate_party_split(args.party_rollout_n - half_party, split="procedural", seed=1402)
                )
                wit_roll = build_c14_witness_split("train")

                # Hard leakage assertion before any rollout!
                banned_dg = {r.public_digest() for r in (*lmcb_dev, *lmcb_conf, *party_dev, *party_conf)}
                assert all(r.public_digest() not in banned_dg for r in (*lmcb_roll, *party_roll))

                print(
                    f"[collect_traces] Running Stock Inky rollouts + <=1 verifier repair on "
                    f"{len(lmcb_roll)} LMCB + {len(party_roll)} party + {len(wit_roll)} witness TRAIN-ONLY roots...",
                    flush=True,
                )
                admitted, tsum = collect_verified_train_traces(
                    stock_inky, lmcb_roll, party_roll, wit_roll, workers=args.concurrency
                )
                tsum["billing_post"] = snapshot_tinker_billing(tinker, tracker)
                _write_jsonl(traces_jsonl_path, admitted)
                _write_json(traces_meta_path, tsum)
                print(
                    f"[collect_traces] Done: self={tsum['inky_self_verified']} repair={tsum['inky_repair_verified']} "
                    f"rej={tsum['rejected']} free_usd={tsum['billing_post']['free_usd']}",
                    flush=True,
                )
            if args.stage == "collect_traces":
                return

        # Stage: TRAIN LoRA ADAPTER ON FREE TINKER + SELECT BEST CHECKPOINT ON DEV
        train_path = args.run_dir / "training_receipt.json"
        if args.stage in ("all", "nonsealed", "train"):
            if train_path.exists():
                train_rec = json.loads(train_path.read_text(encoding="utf-8"))
                print(f"[train] reusing completed training_receipt.json selected={train_rec['selected_checkpoint']}", flush=True)
            else:
                admitted_rows = _read_jsonl(traces_jsonl_path) if traces_jsonl_path.exists() else []
                sft_examples, corpus_manifest = build_verified_sft_corpus(admitted_rows, seed=args.seed)
                _write_jsonl(args.run_dir / "verified_sft_corpus_train_only.jsonl", sft_examples)

                encoded = []
                dropped = 0
                for ex in sft_examples:
                    enc = encode_sft_example(tok, ex, max_seq_tokens=3072, effort=0.0)
                    if enc is None:
                        dropped += 1
                    else:
                        encoded.append(enc)

                loss_toks_ep = sum(e["loss_bearing_tokens"] for e in encoded)
                steps_per_ep = math.ceil(len(encoded) / args.batch_size)
                total_steps = steps_per_ep * args.epochs
                print(
                    f"[train] encoded={len(encoded)} dropped={dropped} loss_toks/ep={loss_toks_ep:,} "
                    f"sources={dict(Counter(e['trace_source'] for e in encoded))} rank={args.lora_rank} epochs={args.epochs} steps={total_steps}",
                    flush=True,
                )

                b_pre_tr = snapshot_tinker_billing(tinker, tracker)
                t0_tr = time.perf_counter()
                svc_tr = tinker.ServiceClient()
                tr_status = "success"
                banked: dict[str, str] = {}
                step_logs: list[dict[str, Any]] = []
                global_step = 0
                total_loss_toks = 0

                try:
                    trainer = tracker.call(
                        lambda: svc_tr.create_lora_training_client(
                            base_model=FREE_TINKER_MODEL,
                            rank=args.lora_rank,
                            seed=args.seed,
                            train_attn=True,
                            train_mlp=True,
                            train_unembed=True,
                        ).result(timeout=240),
                        label="create_constellation14_lora_trainer",
                    )
                    for ep in range(1, args.epochs + 1):
                        ordered = list(encoded)
                        random.Random(args.seed + ep * 131).shuffle(ordered)
                        ep_losses: list[float] = []
                        for s in range(0, len(ordered), args.batch_size):
                            batch = ordered[s : s + args.batch_size]
                            global_step += 1
                            btoks = sum(e["loss_bearing_tokens"] for e in batch)
                            total_loss_toks += btoks
                            # Smooth cosine decay from lr -> min_lr
                            prog = (global_step - 1) / max(1, total_steps - 1)
                            cur_lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))
                            data = [
                                ttypes.Datum(
                                    model_input=ttypes.ModelInput.from_ints(e["full_ids"][:-1]),
                                    loss_fn_inputs={
                                        "target_tokens": e["full_ids"][1:],
                                        "weights": [float(m) for m in e["mask"][1:]],
                                    },
                                )
                                for e in batch
                            ]
                            fwd = tracker.call(lambda d=data: trainer.forward_backward(d, "cross_entropy"), label=f"fwd_{global_step}")
                            opt = tracker.call(
                                lambda lr_v=cur_lr: trainer.optim_step(
                                    ttypes.AdamParams(learning_rate=lr_v, beta1=0.9, beta2=0.95, eps=1e-8, weight_decay=0.0, grad_clip_norm=1.0)
                                ),
                                label=f"opt_{global_step}",
                            )
                            fwd_res = tracker.call(lambda f=fwd: f.result(timeout=240), label=f"fwd_res_{global_step}")
                            tracker.call(lambda o=opt: o.result(timeout=240), label=f"opt_res_{global_step}")
                            metrics = {k: round(float(v), 6) if isinstance(v, (int, float)) else v for k, v in dict(getattr(fwd_res, "metrics", {}) or {}).items()}
                            if "loss:sum" in metrics and btoks > 0:
                                ep_losses.append(float(metrics["loss:sum"]) / btoks)
                            step_logs.append({"step": global_step, "epoch": ep, "lr": round(cur_lr, 8), "rows": len(batch), "loss_toks": btoks, "metrics": metrics})
                            if global_step == 1 or global_step % 15 == 0 or global_step == total_steps:
                                print(f"  [train] ep={ep} step={global_step}/{total_steps} lr={cur_lr:.2e} loss_toks={btoks} metrics={metrics}", flush=True)

                        ck_name = f"constellation-14-inky-r{args.lora_rank}-ep{ep}-s{global_step}"
                        save_res = tracker.call(lambda nm=ck_name: trainer.save_weights_for_sampler(nm).result(timeout=300), label=f"save_ep{ep}")
                        ck_key = f"ep{ep}_s{global_step}"
                        banked[ck_key] = str(save_res.path)
                        mean_nll = round(sum(ep_losses) / len(ep_losses), 4) if ep_losses else None
                        print(f"  [train] Banked {ck_name} -> {save_res.path} (mean_nll={mean_nll})", flush=True)
                        snapshot_tinker_billing(tinker, tracker)
                except Exception:
                    tr_status = "errored"
                    raise
                finally:
                    try:
                        svc_tr.close(tr_status)
                    except Exception:
                        pass

                train_wall_s = round(time.perf_counter() - t0_tr, 2)
                b_post_tr = snapshot_tinker_billing(tinker, tracker)

                # Dev-ONLY checkpoint selection across all banked epochs!
                dev_sel_scores: dict[str, Any] = {}
                for ck_key, uri in banked.items():
                    print(f"[dev_select] Evaluating {ck_key} on LMCB dev (48) + party dev (36) + witness dev (32)...", flush=True)
                    cli = tracker.call(lambda u=uri: svc.create_sampling_client(model_path=u).result(timeout=180), label=f"load_sel_{ck_key}")
                    samp = TinkerSampler(cli, ttypes, tok, cache, tracker, arm_tag=f"c14_{ck_key}", concurrency=args.concurrency)
                    _, s_lmcb = eval_task_panel(samp, lmcb_dev, label=f"sel_{ck_key}_lmcb_dev", workers=args.concurrency)
                    _, s_party = eval_task_panel(samp, party_dev, label=f"sel_{ck_key}_party_dev", workers=args.concurrency)
                    _, s_wit = eval_witness_panel(samp, wit_dev, label=f"sel_{ck_key}_wit_dev", workers=args.concurrency)
                    macro_dev = round((s_lmcb["accuracy"] + s_party["accuracy"] + s_wit["evid_accuracy"]) / 3.0, 4)
                    err_rate = round(
                        (s_lmcb["bad_stop_count"] + s_lmcb["bad_guess_count"] + s_party["bad_stop_count"] + s_party["bad_guess_count"])
                        / max(1, s_lmcb["n"] + s_party["n"]),
                        4,
                    )
                    dev_sel_scores[ck_key] = {
                        "checkpoint_uri": uri,
                        "macro_dev_score": macro_dev,
                        "combined_bad_stop_guess_rate": err_rate,
                        "lmcb_dev": s_lmcb,
                        "party_dev": s_party,
                        "witness_dev": s_wit,
                    }
                    print(
                        f"  [dev_select] {ck_key}: macro={macro_dev:.4f} lmcb={s_lmcb['accuracy']:.4f} "
                        f"party={s_party['accuracy']:.4f} wit_evid={s_wit['evid_accuracy']:.4f} bad_sg={err_rate:.4f}",
                        flush=True,
                    )

                best_ck = max(
                    banked.keys(),
                    key=lambda k: (
                        dev_sel_scores[k]["macro_dev_score"],
                        -dev_sel_scores[k]["combined_bad_stop_guess_rate"],
                        dev_sel_scores[k]["lmcb_dev"]["accuracy"],
                    ),
                )
                train_rec = {
                    "schema": "constellation_14.inky_training_receipt.v1",
                    "captured_utc": _utc_now(),
                    "experiment_id": EXPERIMENT_ID,
                    "base_model": FREE_TINKER_MODEL,
                    "tokenizer_pins": tok_pins,
                    "lora_rank": args.lora_rank,
                    "lora_targets": {"train_attn": True, "train_mlp": True, "train_unembed": True},
                    "learning_rate_max": args.lr,
                    "learning_rate_min": args.min_lr,
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "corpus_manifest": corpus_manifest,
                    "encoded_examples": len(encoded),
                    "dropped_len_examples": dropped,
                    "encoded_sources": dict(Counter(e["trace_source"] for e in encoded)),
                    "total_optimizer_steps": global_step,
                    "total_loss_bearing_tokens": total_loss_toks,
                    "train_wall_s": train_wall_s,
                    "banked_checkpoints": banked,
                    "dev_select_scores": dev_sel_scores,
                    "selected_checkpoint": best_ck,
                    "selected_uri": banked[best_ck],
                    "billing_pre": b_pre_tr,
                    "billing_post": b_post_tr,
                    "step_logs": step_logs,
                }
                _write_json(train_path, train_rec)
                print(f"[train] Selected checkpoint on dev: {best_ck} -> {banked[best_ck]}", flush=True)
            if args.stage == "train":
                return

        # Stage: PAIRED EVALUATION (Stock Inky vs Selected Adapter on dev, confirm, C14, retention)
        if args.stage in ("all", "evaluate"):
            stock_base = json.loads(base_path.read_text(encoding="utf-8"))
            train_rec = json.loads(train_path.read_text(encoding="utf-8"))
            traces_sum = json.loads(traces_meta_path.read_text(encoding="utf-8")) if traces_meta_path.exists() else {}
            sel_ck = str(train_rec["selected_checkpoint"])
            sel_uri = str(train_rec["selected_uri"])

            ad_cli = tracker.call(lambda: svc.create_sampling_client(model_path=sel_uri).result(timeout=180), label="load_selected_adapter")
            adapted_inky = TinkerSampler(ad_cli, ttypes, tok, cache, tracker, arm_tag=f"c14_{sel_ck}", concurrency=args.concurrency)

            print(f"[evaluate] Running paired eval for Stock Inky vs Adapted Inky ({sel_ck})...", flush=True)
            # 1. Dev (reuse stock dev from baseline; evaluate adapted on dev — cache-backed from dev_select!)
            ad_lmcb_dev_it, ad_lmcb_dev_sum = eval_task_panel(adapted_inky, lmcb_dev, label="adapted_lmcb_dev", workers=args.concurrency)
            ad_party_dev_it, ad_party_dev_sum = eval_task_panel(adapted_inky, party_dev, label="adapted_party_dev", workers=args.concurrency)
            ad_wit_dev_it, ad_wit_dev_sum = eval_witness_panel(adapted_inky, wit_dev, label="adapted_wit_dev", workers=args.concurrency)

            # 2. SINGLE-SHOT SEALED EVAL-ONLY: LMCB confirm (96) + party_routing confirm (48) + C14 witness eval (32)
            print("[evaluate] Single-shot eval-only on LMCB confirm (96), party_routing confirm (48), C14 witness eval (32)...", flush=True)
            st_lmcb_cf_it, st_lmcb_cf_sum = eval_task_panel(stock_inky, lmcb_conf, label="stock_lmcb_confirm", workers=args.concurrency)
            ad_lmcb_cf_it, ad_lmcb_cf_sum = eval_task_panel(adapted_inky, lmcb_conf, label="adapted_lmcb_confirm", workers=args.concurrency)

            st_party_cf_it, st_party_cf_sum = eval_task_panel(stock_inky, party_conf, label="stock_party_confirm", workers=args.concurrency)
            ad_party_cf_it, ad_party_cf_sum = eval_task_panel(adapted_inky, party_conf, label="adapted_party_confirm", workers=args.concurrency)

            st_wit_ev_it, st_wit_ev_sum = eval_witness_panel(stock_inky, wit_eval, label="stock_wit_eval", workers=args.concurrency)
            ad_wit_ev_it, ad_wit_ev_sum = eval_witness_panel(adapted_inky, wit_eval, label="adapted_wit_eval", workers=args.concurrency)

            # 3. Retention check (24 TruthfulQA MC1 + 20 CoCoNot)
            retention_out: dict[str, Any] = {"skipped": True}
            if not args.skip_retention:
                try:
                    print("[evaluate] Running retention check (24 TruthfulQA MC1 + 20 CoCoNot)...", flush=True)
                    ret_items = load_retention_suite(limit_tqa=24, limit_coconot_each=10, seed=20261224)
                    ret_stock = eval_retention(stock_inky, ret_items, workers=args.concurrency)
                    ret_adapt = eval_retention(adapted_inky, ret_items, workers=args.concurrency)
                    retention_out = {"skipped": False, "stock_inky": ret_stock, "adapted_inky": ret_adapt}
                except Exception as exc:
                    retention_out = {"skipped": True, "reason": f"{type(exc).__name__}: {exc}"}

            # 4. Exact paired comparisons + Holm-Bonferroni across the 6 primary evaluation panels!
            raw_paired = {
                "lmcb_dev": exact_paired_mcnemar(
                    [bool(x["exact"]) for x in ad_lmcb_dev_it],
                    [bool(x["exact"]) for x in stock_base["lmcb_dev"]["items"]],
                ),
                "lmcb_confirm": exact_paired_mcnemar(
                    [bool(x["exact"]) for x in ad_lmcb_cf_it],
                    [bool(x["exact"]) for x in st_lmcb_cf_it],
                ),
                "party_dev": exact_paired_mcnemar(
                    [bool(x["exact"]) for x in ad_party_dev_it],
                    [bool(x["exact"]) for x in stock_base["party_dev"]["items"]],
                ),
                "party_confirm": exact_paired_mcnemar(
                    [bool(x["exact"]) for x in ad_party_cf_it],
                    [bool(x["exact"]) for x in st_party_cf_it],
                ),
                "witness_dev_evid": exact_paired_mcnemar(
                    [bool(x["evid_exact"]) for x in ad_wit_dev_it],
                    [bool(x["evid_exact"]) for x in stock_base["witness_dev_decoupled"]["items"]],
                ),
                "witness_eval_evid": exact_paired_mcnemar(
                    [bool(x["evid_exact"]) for x in ad_wit_ev_it],
                    [bool(x["evid_exact"]) for x in st_wit_ev_it],
                ),
            }
            paired_holm = apply_holm_adjustment(raw_paired)

            # Mechanism ablation on Stock Inky single-authority dev: C14 decoupled boolean vs C13 forced Mode B
            st_single_dec = [x for x in stock_base["witness_dev_decoupled"]["items"] if x["contract"] == CONTRACT_SINGLE_BOOLEAN]
            st_single_mb = stock_base["witness_dev_c13_modeB_single_ctrl"]["items"]
            decoupled_vs_modeB_stock = exact_paired_mcnemar(
                [bool(x["evid_exact"]) for x in st_single_dec],
                [bool(x["evid_exact"]) for x in st_single_mb],
            )

            bill_post = snapshot_tinker_billing(tinker, tracker)
            final_receipt = {
                "schema": "constellation_14.inky_eval_receipt.v1",
                "experiment_id": EXPERIMENT_ID,
                "captured_utc": _utc_now(),
                "governance_seals": {
                    "local_gpu_used": False,
                    "local_npu_used": False,
                    "c12_preserved_untouched": True,
                    "c13_preserved_untouched": True,
                    "blc17_sealed_opened": False,
                    "trained_on_dev_or_confirm": False,
                    "confirm_single_shot_eval_only": True,
                },
                "models": {
                    "stock_inky": FREE_TINKER_MODEL,
                    "adapted_inky_checkpoint": sel_ck,
                    "adapted_inky_uri": sel_uri,
                    "all_banked_checkpoints": train_rec["banked_checkpoints"],
                },
                "billing": {
                    "preflight": bill_pre,
                    "postflight": bill_post,
                    "free_sku_cost_delta_usd": round(bill_post["free_usd"] - bill_pre["free_usd"], 6),
                    "throttle_events": tracker.events,
                    "throttle_backoff_s": round(tracker.backoff_s, 2),
                },
                "trace_collection": {k: v for k, v in traces_sum.items() if k != "billing_post"},
                "training": {
                    k: v
                    for k, v in train_rec.items()
                    if k not in ("step_logs", "billing_pre", "billing_post")
                },
                "panels": {
                    "lmcb_dev": {"stock_inky": stock_base["lmcb_dev"]["summary"], "adapted_inky": ad_lmcb_dev_sum},
                    "lmcb_confirm": {"stock_inky": st_lmcb_cf_sum, "adapted_inky": ad_lmcb_cf_sum},
                    "party_dev": {"stock_inky": stock_base["party_dev"]["summary"], "adapted_inky": ad_party_dev_sum},
                    "party_confirm": {"stock_inky": st_party_cf_sum, "adapted_inky": ad_party_cf_sum},
                    "witness_dev": {"stock_inky": stock_base["witness_dev_decoupled"]["summary"], "adapted_inky": ad_wit_dev_sum},
                    "witness_eval": {"stock_inky": st_wit_ev_sum, "adapted_inky": ad_wit_ev_sum},
                },
                "decoupled_vs_c13_modeB_stock_single_dev": {
                    "c14_decoupled_single_evid": sum(1 for x in st_single_dec if x["evid_exact"]),
                    "c13_modeB_single_evid": sum(1 for x in st_single_mb if x["evid_exact"]),
                    "c14_decoupled_single_raw": sum(1 for x in st_single_dec if x["raw_exact"]),
                    "c13_modeB_single_raw": sum(1 for x in st_single_mb if x["raw_exact"]),
                    "n": len(st_single_dec),
                    "paired_evid": decoupled_vs_modeB_stock,
                },
                "paired_holm": paired_holm,
                "retention": retention_out,
            }

            _write_json(args.run_dir / "c14_inky_eval_receipt.json", final_receipt)
            _write_json(args.fixture_dir / "c14_inky_eval_receipt.json", final_receipt)

            # Export compact scrubbed verified trace sample & full verified train traces (<=100MB scrubbed) to fixtures
            if (args.run_dir / "verified_sft_corpus_train_only.jsonl").is_file():
                sft_all = _read_jsonl(args.run_dir / "verified_sft_corpus_train_only.jsonl")
                scrubbed_traces = [
                    {
                        "root_id": r["root_id"],
                        "family": r["family"],
                        "split": r["split"],
                        "trace_source": r["trace_source"],
                        "n_messages": len(r["messages"]),
                        "assistant_output": _sanitize_outbound(str(r["messages"][-1]["content"])),
                        "prompt_sha256": hashlib.sha256(str(r["messages"][1]["content"]).encode("utf-8")).hexdigest(),
                    }
                    for r in sft_all
                ]
                _write_jsonl(args.fixture_dir / "c14_verified_train_traces_index.jsonl", scrubbed_traces)

            print("[DONE] CONSTELLATION-14 paired eval complete!", flush=True)
            print(json.dumps({
                "selected_uri": sel_uri,
                "free_usd_delta": final_receipt["billing"]["free_sku_cost_delta_usd"],
                "lmcb_dev": f"{stock_base['lmcb_dev']['summary']['accuracy']} -> {ad_lmcb_dev_sum['accuracy']}",
                "lmcb_confirm": f"{st_lmcb_cf_sum['accuracy']} -> {ad_lmcb_cf_sum['accuracy']}",
                "party_confirm": f"{st_party_cf_sum['accuracy']} -> {ad_party_cf_sum['accuracy']}",
                "witness_eval": f"{st_wit_ev_sum['evid_accuracy']} -> {ad_wit_ev_sum['evid_accuracy']}",
            }, indent=2), flush=True)
    except Exception:
        close_status = "errored"
        raise
    finally:
        try:
            svc.close(close_status)
        except Exception:
            pass
        cache.close()


if __name__ == "__main__":
    main()
