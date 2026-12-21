"""General-task hybrid tournament runner (dev ladder + locked sealed confirm).

Strict contracts:
  - Every arm receives identical public evidence, caps (`max_total_tokens`,
    `max_loop_visits`, `max_tool_calls`), and exact deterministic verifier.
  - Short per-root decision receipts record: state, action, evidence,
    correction, verifier_result, and cost.
  - Verified corrections are saved to `verified_corrections_dg.jsonl` for
    potential future DG training (no DG training is performed here).
  - Confirmation roots (`sealed_confirm_roots.jsonl`) are opened ONLY when
    `--mode confirm` is passed with a valid lock file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.general_task_tournament_01 import neural_hybrids as NH
from experiments.general_task_tournament_01 import tasks as T
from experiments.general_task_tournament_01.llm_client import LLMCallResult, LlamaServerHandle

OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"
CKPT_DIR = OUT_DIR / "checkpoints"

DEFAULT_SERVER_EXE = Path(os.environ.get("TOURNEY_LLAMA_SERVER", "llama-server"))
DEFAULT_NANBEIGE_CPU_SERVER_EXE = Path(os.environ.get("TOURNEY_NANBEIGE_CPU_SERVER", str(DEFAULT_SERVER_EXE)))
DEFAULT_MODELS_DIR = Path(os.environ.get("TOURNEY_MODELS_DIR", "models"))
VOLTRON_GGUF = "voltron-1.4-mini-Q4_K_M.gguf"
NANBEIGE_GGUF = "nanbeige4.1-3b-q4_k_m.gguf"

# Shared hard budgets across ALL arms
MAX_TOTAL_TOKENS = 1024
MAX_LOOP_VISITS = 12
MAX_TOOL_CALLS = 2
FIRST_CALL_TOKENS = 180
CHECK_CALL_TOKENS = 80
REPAIR_CALL_TOKENS = 180
ESCALATE_MARGIN_TAU = 0.25
JSON_SYSTEM_MSG = "Output a single JSON object only. Do not include prose, tags, or reasoning. Keep reason under 8 words."


class CachedLLMProxy:
    """Exact-prompt deterministic (`temp=0`) call memoizer preserving measured latency."""

    def __init__(self, inner: LlamaServerHandle, cache_path: Optional[Path] = None) -> None:
        self.inner = inner
        self.name = inner.name
        self.cache_path = cache_path
        self._cache: Dict[str, LLMCallResult] = {}
        self.hits = 0
        self.misses = 0

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 180,
        temperature: float = 0.0,
        seed: int = 17,
        timeout_s: float = 120.0,
    ) -> LLMCallResult:
        key_blob = json.dumps(
            {"m": self.name, "msgs": messages, "mt": int(max_tokens), "t": float(temperature)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        key = hashlib.sha256(key_blob).hexdigest()
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        res = self.inner.chat(messages, max_tokens=max_tokens, temperature=temperature, seed=seed, timeout_s=timeout_s)
        if not res.error:
            self._cache[key] = res
            if self.cache_path is not None:
                self._append_one(self.cache_path, key, res)
        return res

    @staticmethod
    def _append_one(path: Path, key: str, v: LLMCallResult) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "key": key,
            "model_id": v.model_id,
            "content": v.content,
            "reasoning_content": v.reasoning_content,
            "prompt_tokens": v.prompt_tokens,
            "completion_tokens": v.completion_tokens,
            "elapsed_ms": v.elapsed_ms,
            "finish_reason": v.finish_reason,
        }
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")

    def load_cache(self, path: Path) -> None:
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("model_id") != self.name:
                continue
            self._cache[row["key"]] = LLMCallResult(
                model_id=row["model_id"],
                content=row["content"],
                reasoning_content=row.get("reasoning_content", ""),
                prompt_tokens=int(row["prompt_tokens"]),
                completion_tokens=int(row["completion_tokens"]),
                elapsed_ms=float(row["elapsed_ms"]),
                finish_reason=row.get("finish_reason", "stop"),
            )

    def save_cache(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Merge on disk so both servers share one cache file safely
        existing: Dict[str, Dict[str, Any]] = {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    existing[r["key"]] = r
        for k, v in self._cache.items():
            existing[k] = {
                "key": k,
                "model_id": v.model_id,
                "content": v.content,
                "reasoning_content": v.reasoning_content,
                "prompt_tokens": v.prompt_tokens,
                "completion_tokens": v.completion_tokens,
                "elapsed_ms": v.elapsed_ms,
                "finish_reason": v.finish_reason,
            }
        with open(path, "w", encoding="utf-8") as f:
            for r in existing.values():
                f.write(json.dumps(r, sort_keys=True) + "\n")


def _query_gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).decode("utf-8", "ignore").strip().splitlines()
        return int(out[0].strip()) if out else 0
    except Exception:
        return 0


class ResourceMonitor:
    def __init__(self) -> None:
        self.peak_rss_mb = 0.0
        self.peak_gpu_mib = 0
        self._stop = threading.Event()
        self._proc = psutil.Process(os.getpid())
        self._thread: Optional[threading.Thread] = None

    def _sample(self) -> None:
        rss = self._proc.memory_info().rss
        for ch in self._proc.children(recursive=True):
            try:
                rss += ch.memory_info().rss
            except Exception:
                pass
        self.peak_rss_mb = max(self.peak_rss_mb, rss / (1024.0 * 1024.0))
        self.peak_gpu_mib = max(self.peak_gpu_mib, _query_gpu_used_mib())

    def start(self) -> None:
        self._sample()
        def run() -> None:
            while not self._stop.is_set():
                self._sample()
                self._stop.wait(0.25)
        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, float]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()
        return {
            "peak_rss_mb": round(self.peak_rss_mb, 1),
            "peak_gpu_total_mib": int(self.peak_gpu_mib),
        }


def _extract_answer(raw_content: str, task: T.TaskRoot) -> Tuple[Any, str]:
    obj = T.parse_json_payload(raw_content)
    if obj is None:
        return None, "unparseable_json"
    ans = obj.get("answer")
    reason = str(obj.get("reason") or "")[:160]
    if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
        return "ABSTAIN", reason
    return ans, reason


def _extract_checker_defect(raw_content: str) -> Tuple[str, str]:
    obj = T.parse_json_payload(raw_content)
    if obj is None:
        return "UNKNOWN", "checker output unparseable"
    verdict = str(obj.get("verdict") or "UNKNOWN").upper()
    defect = str(obj.get("defect") or "")[:180]
    return verdict, defect


def _call_llm_budgeted(
    srv: Any,
    user_prompt: str,
    *,
    remaining_tokens: int,
    cap: int,
) -> LLMCallResult:
    budget = max(0, min(int(remaining_tokens), int(cap)))
    msgs = [
        {"role": "system", "content": JSON_SYSTEM_MSG},
        {"role": "user", "content": user_prompt},
    ]
    return srv.chat(msgs, max_tokens=budget, temperature=0.0, seed=17, timeout_s=120.0)


def _run_neural_only(
    arm: str,
    roots: Sequence[T.TaskRoot],
    model: Any,
    molt_head: Any,
    *,
    use_cgrt: bool,
    use_ldt: bool,
    visit_budget: int = MAX_LOOP_VISITS,
) -> List[Dict[str, Any]]:
    receipts: List[Dict[str, Any]] = []
    for task in roots:
        pred = NH.predict_trm_root(
            model, molt_head, task,
            visit_budget=visit_budget,
            use_cgrt=use_cgrt,
            use_ldt=use_ldt,
        )
        tok = pred["pred_tok"]
        # Neural candidate-only module cannot construct JSON objects or action plans
        if task.family in ("schema_repair", "state_planning") and tok != "ABSTAIN":
            action: Any = None
            note = f"neural_selected_{tok}_no_generator"
        else:
            action = tok
            note = f"neural_top1={tok} p={pred['top_prob']:.3f} margin={pred['margin']:.3f}"
        vr = T.verify_answer(task, action)
        receipts.append({
            "arm": arm,
            "root_id": task.root_id,
            "family": task.family,
            "abstain_expected": task.abstain_expected,
            "state": f"digest={task.public_digest()[:12]};ldt_elim={pred['ldt_eliminated']}",
            "action": action,
            "evidence": note,
            "correction": pred["ldt_hint"] or "",
            "verifier_result": vr.reason,
            "exact": vr.exact,
            "bad_stop": vr.bad_stop,
            "bad_guess": vr.bad_guess,
            "abstained": vr.abstained,
            "cost": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "loop_visits": pred["visits"],
                "tool_calls": pred["ldt_checks"],
                "wall_ms": round(pred["elapsed_ms"], 3),
                "models_called": [],
            },
            "trace": {"ldt_eliminated": pred["ldt_eliminated"], "contexts": pred["contexts"]},
        })
    return receipts


def _run_llm_standalone(
    arm: str,
    roots: Sequence[T.TaskRoot],
    srv: LlamaServerHandle,
    *,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    receipts: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    for task in roots:
        t0 = time.perf_counter()
        p_tok = 0
        c_tok = 0
        llm_ms = 0.0
        tool_calls = 0
        models_called: List[str] = []
        prompt = T.format_prompt(task)
        r1 = _call_llm_budgeted(
            srv, prompt,
            remaining_tokens=max_total_tokens - c_tok, cap=FIRST_CALL_TOKENS,
        )
        p_tok += r1.prompt_tokens
        c_tok += r1.completion_tokens
        llm_ms += r1.elapsed_ms
        models_called.append(srv.name)
        ans, reason = _extract_answer(r1.content, task)
        correction_text = ""
        first_ans = ans
        repaired_by = ""

        # Shared tool-call verifier loop (same 2-call cap as hybrids)
        ok_pub, pub_defect = (False, "")
        if tool_calls < max_tool_calls:
            ok_pub, pub_defect = T.verify_answer_public_feedback(task, ans)
            tool_calls += 1
        if not ok_pub and (max_total_tokens - c_tok) >= 64 and tool_calls <= max_tool_calls:
            correction_text = pub_defect or "invalid JSON or incorrect answer"
            r2 = _call_llm_budgeted(
                srv,
                T.format_prompt(task, defect_feedback=correction_text, prev_answer=ans),
                remaining_tokens=max_total_tokens - c_tok,
                cap=REPAIR_CALL_TOKENS,
            )
            p_tok += r2.prompt_tokens
            c_tok += r2.completion_tokens
            llm_ms += r2.elapsed_ms
            models_called.append(srv.name)
            ans2, reason2 = _extract_answer(r2.content, task)
            if tool_calls < max_tool_calls:
                ok_pub2, _ = T.verify_answer_public_feedback(task, ans2)
                tool_calls += 1
                if ok_pub2:
                    ans, reason = ans2, reason2
                    repaired_by = srv.name
            else:
                ans, reason = ans2, reason2

        vr = T.verify_answer(task, ans)
        wall_ms = max((time.perf_counter() - t0) * 1000.0, llm_ms)
        if repaired_by and vr.exact and not T.verify_answer(task, first_ans).exact:
            corrections.append({
                "root_id": task.root_id, "family": task.family, "arm": arm,
                "bad_answer": first_ans, "defect": correction_text,
                "verified_answer": ans, "repaired_by": repaired_by,
                "checker": "public_verifier",
            })
        receipts.append({
            "arm": arm,
            "root_id": task.root_id,
            "family": task.family,
            "abstain_expected": task.abstain_expected,
            "state": f"digest={task.public_digest()[:12]}",
            "action": ans,
            "evidence": reason,
            "correction": correction_text,
            "verifier_result": vr.reason,
            "exact": vr.exact,
            "bad_stop": vr.bad_stop,
            "bad_guess": vr.bad_guess,
            "abstained": vr.abstained,
            "cost": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "loop_visits": 0,
                "tool_calls": tool_calls,
                "wall_ms": round(wall_ms, 3),
                "models_called": models_called,
            },
            "trace": {"first_exact": T.verify_answer(task, first_ans).exact, "repaired_by": repaired_by},
        })
    return receipts, corrections


def _run_dyad(
    arm: str,
    roots: Sequence[T.TaskRoot],
    proposer: LlamaServerHandle,
    checker: LlamaServerHandle,
    *,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Bounded proposer -> one-defect checker -> optional single recovery pass."""
    receipts: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []
    for task in roots:
        t0 = time.perf_counter()
        p_tok = 0
        c_tok = 0
        llm_ms = 0.0
        tool_calls = 0
        models_called: List[str] = []
        # Step 1: Proposer
        r1 = _call_llm_budgeted(
            proposer, T.format_prompt(task),
            remaining_tokens=max_total_tokens - c_tok, cap=FIRST_CALL_TOKENS,
        )
        p_tok += r1.prompt_tokens
        c_tok += r1.completion_tokens
        llm_ms += r1.elapsed_ms
        models_called.append(proposer.name)
        first_ans, reason = _extract_answer(r1.content, task)
        ans = first_ans
        correction_text = ""
        repaired_by = ""
        checker_caught = False

        # Step 2: Bounded checker returns ONE actionable defect (only if budget permits)
        chk_verdict = "SKIP"
        chk_defect = ""
        if (max_total_tokens - c_tok) >= 48:
            rc = _call_llm_budgeted(
                checker, T.format_checker_prompt(task, first_ans),
                remaining_tokens=max_total_tokens - c_tok, cap=CHECK_CALL_TOKENS,
            )
            p_tok += rc.prompt_tokens
            c_tok += rc.completion_tokens
            llm_ms += rc.elapsed_ms
            models_called.append(checker.name)
            chk_verdict, chk_defect = _extract_checker_defect(rc.content)

        # Tool check 1 (same budget as standalone)
        ok_pub = False
        pub_defect = ""
        if tool_calls < max_tool_calls:
            ok_pub, pub_defect = T.verify_answer_public_feedback(task, first_ans)
            tool_calls += 1

        need_repair = (not ok_pub) or (chk_verdict == "FAIL")
        if need_repair and (max_total_tokens - c_tok) >= 64:
            # Prefer checker defect when tool didn't reject, else combine
            if chk_verdict == "FAIL" and chk_defect and not ok_pub:
                correction_text = f"{chk_defect} (verifier: {pub_defect})"
                checker_caught = True
            elif chk_verdict == "FAIL" and chk_defect:
                correction_text = chk_defect
            else:
                correction_text = pub_defect or "answer failed verification"
            r2 = _call_llm_budgeted(
                proposer,
                T.format_prompt(task, defect_feedback=correction_text, prev_answer=first_ans),
                remaining_tokens=max_total_tokens - c_tok,
                cap=REPAIR_CALL_TOKENS,
            )
            p_tok += r2.prompt_tokens
            c_tok += r2.completion_tokens
            llm_ms += r2.elapsed_ms
            models_called.append(proposer.name)
            ans2, reason2 = _extract_answer(r2.content, task)
            # Only overwrite if tool confirms improvement (or first was already invalid)
            if tool_calls < max_tool_calls:
                ok_pub2, _ = T.verify_answer_public_feedback(task, ans2)
                tool_calls += 1
                if ok_pub2 or not ok_pub:
                    ans, reason = ans2, reason2
                    if ok_pub2 and not ok_pub:
                        repaired_by = proposer.name
            elif not ok_pub:
                ans, reason = ans2, reason2

        vr = T.verify_answer(task, ans)
        first_vr = T.verify_answer(task, first_ans)
        wall_ms = max((time.perf_counter() - t0) * 1000.0, llm_ms)
        if repaired_by and vr.exact and not first_vr.exact:
            corrections.append({
                "root_id": task.root_id, "family": task.family, "arm": arm,
                "bad_answer": first_ans, "defect": correction_text,
                "verified_answer": ans, "repaired_by": repaired_by,
                "checker": checker.name if checker_caught else "public_verifier",
            })
        receipts.append({
            "arm": arm,
            "root_id": task.root_id,
            "family": task.family,
            "abstain_expected": task.abstain_expected,
            "state": f"digest={task.public_digest()[:12]}",
            "action": ans,
            "evidence": reason,
            "correction": correction_text,
            "verifier_result": vr.reason,
            "exact": vr.exact,
            "bad_stop": vr.bad_stop,
            "bad_guess": vr.bad_guess,
            "abstained": vr.abstained,
            "cost": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "loop_visits": 0,
                "tool_calls": tool_calls,
                "wall_ms": round(wall_ms, 3),
                "models_called": models_called,
            },
            "trace": {
                "first_exact": first_vr.exact,
                "checker_verdict": chk_verdict,
                "repaired_by": repaired_by,
                "checker_caught": checker_caught,
            },
        })
    return receipts, corrections


def _run_hybrid_delegating(
    arm: str,
    roots: Sequence[T.TaskRoot],
    model: Any,
    molt_head: Any,
    *,
    use_cgrt: bool,
    use_ldt: bool,
    proposer: Optional[LlamaServerHandle],
    checker: Optional[LlamaServerHandle],
    margin_tau: float = ESCALATE_MARGIN_TAU,
    visit_budget: int = MAX_LOOP_VISITS,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Hybrid loop stack that escalates ONLY unresolved decisions to LLMs."""
    receipts: List[Dict[str, Any]] = []
    corrections: List[Dict[str, Any]] = []

    for task in roots:
        t0 = time.perf_counter()
        pred = NH.predict_trm_root(
            model, molt_head, task,
            visit_budget=visit_budget,
            use_cgrt=use_cgrt,
            use_ldt=use_ldt,
        )
        p_tok = 0
        c_tok = 0
        llm_ms = 0.0
        tool_calls = pred["ldt_checks"]
        models_called: List[str] = []
        correction_text = pred["ldt_hint"] or ""
        repaired_by = ""
        escalated = False
        chk_verdict = "SKIP"

        tok = pred["pred_tok"]
        ldt_forced_abstain = use_ldt and (pred["ldt_eliminated"] and tok == "ABSTAIN" and
                                          len(task.candidates) - len(pred["ldt_eliminated"]) == 1)

        # Decide whether the fast neural/LDT stack already resolved the decision
        if ldt_forced_abstain:
            ans: Any = "ABSTAIN"
            reason = f"ldt_certified_abstain: {pred['ldt_hint']}"
        elif (not pred["needs_constructive"]) and pred["margin"] >= margin_tau and pred["top_prob"] >= 0.55:
            ans = tok
            reason = f"local_resolved={tok} p={pred['top_prob']:.3f} margin={pred['margin']:.3f}"
        else:
            escalated = True
            ans = tok if not pred["needs_constructive"] else None
            reason = f"escalated(constructive={pred['needs_constructive']},margin={pred['margin']:.3f})"

        first_ans = ans
        if escalated and proposer is not None:
            # Give proposer identical public evidence (plus optional LDT hint if LDT enabled)
            prompt = T.format_prompt(task)
            if use_ldt and pred["ldt_hint"]:
                prompt += f"\nNote (LDT certified constraint check): {pred['ldt_hint']}"
            r1 = _call_llm_budgeted(
                proposer, prompt,
                remaining_tokens=max_total_tokens - c_tok, cap=FIRST_CALL_TOKENS,
            )
            p_tok += r1.prompt_tokens
            c_tok += r1.completion_tokens
            llm_ms += r1.elapsed_ms
            models_called.append(proposer.name)
            ans1, reason1 = _extract_answer(r1.content, task)
            ans, reason = ans1, reason1
            first_ans = ans1

            # Check with public verifier (staying within max_tool_calls)
            ok_pub = False
            pub_defect = ""
            if tool_calls < max_tool_calls:
                ok_pub, pub_defect = T.verify_answer_public_feedback(task, ans1)
                tool_calls += 1

            # Bounded 2nd-model checker ONLY if unresolved OR checker configured & tool says FAIL/inconclusive
            chk_defect = ""
            if checker is not None and (not ok_pub) and (max_total_tokens - c_tok) >= 48:
                rc = _call_llm_budgeted(
                    checker, T.format_checker_prompt(task, ans1),
                    remaining_tokens=max_total_tokens - c_tok, cap=CHECK_CALL_TOKENS,
                )
                p_tok += rc.prompt_tokens
                c_tok += rc.completion_tokens
                llm_ms += rc.elapsed_ms
                models_called.append(checker.name)
                chk_verdict, chk_defect = _extract_checker_defect(rc.content)

            if (not ok_pub) and (max_total_tokens - c_tok) >= 64:
                if chk_defect:
                    correction_text = f"{chk_defect} (verifier: {pub_defect})"
                else:
                    correction_text = pub_defect or "answer failed verification"
                r2 = _call_llm_budgeted(
                    proposer,
                    T.format_prompt(task, defect_feedback=correction_text, prev_answer=ans1),
                    remaining_tokens=max_total_tokens - c_tok,
                    cap=REPAIR_CALL_TOKENS,
                )
                p_tok += r2.prompt_tokens
                c_tok += r2.completion_tokens
                llm_ms += r2.elapsed_ms
                models_called.append(proposer.name)
                ans2, reason2 = _extract_answer(r2.content, task)
                if tool_calls < max_tool_calls:
                    ok_pub2, _ = T.verify_answer_public_feedback(task, ans2)
                    tool_calls += 1
                    if ok_pub2:
                        ans, reason = ans2, reason2
                        repaired_by = proposer.name
                else:
                    ans, reason = ans2, reason2

        vr = T.verify_answer(task, ans)
        wall_ms = max((time.perf_counter() - t0) * 1000.0, pred["elapsed_ms"] + llm_ms)
        if repaired_by and vr.exact and not T.verify_answer(task, first_ans).exact:
            corrections.append({
                "root_id": task.root_id, "family": task.family, "arm": arm,
                "bad_answer": first_ans, "defect": correction_text,
                "verified_answer": ans, "repaired_by": repaired_by,
                "checker": checker.name if (checker and chk_verdict == "FAIL") else "public_verifier",
            })
        receipts.append({
            "arm": arm,
            "root_id": task.root_id,
            "family": task.family,
            "abstain_expected": task.abstain_expected,
            "state": f"digest={task.public_digest()[:12]};ldt_elim={pred['ldt_eliminated']};esc={int(escalated)}",
            "action": ans,
            "evidence": reason,
            "correction": correction_text,
            "verifier_result": vr.reason,
            "exact": vr.exact,
            "bad_stop": vr.bad_stop,
            "bad_guess": vr.bad_guess,
            "abstained": vr.abstained,
            "cost": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
                "loop_visits": pred["visits"],
                "tool_calls": tool_calls,
                "wall_ms": round(wall_ms, 3),
                "models_called": models_called,
            },
            "trace": {
                "escalated": escalated,
                "ldt_forced_abstain": bool(ldt_forced_abstain),
                "ldt_eliminated": pred["ldt_eliminated"],
                "checker_verdict": chk_verdict,
                "repaired_by": repaired_by,
            },
        })
    return receipts, corrections


def summarize_arm(receipts: Sequence[Dict[str, Any]], ref_receipts: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    n = len(receipts)
    exact_n = sum(1 for r in receipts if r["exact"])
    bad_stops = sum(1 for r in receipts if r["bad_stop"])
    bad_guesses = sum(1 for r in receipts if r["bad_guess"])
    solv = [r for r in receipts if not r["abstain_expected"]]
    abss = [r for r in receipts if r["abstain_expected"]]
    wall_ms = [float(r["cost"]["wall_ms"]) for r in receipts]
    total_s = sum(wall_ms) / 1000.0
    p50 = float(statistics.median(wall_ms)) if wall_ms else 0.0
    p95 = float(np.percentile(wall_ms, 95)) if wall_ms else 0.0
    comp_tok = sum(int(r["cost"]["completion_tokens"]) for r in receipts)
    visits = sum(int(r["cost"]["loop_visits"]) for r in receipts)
    tools = sum(int(r["cost"]["tool_calls"]) for r in receipts)
    esc_n = sum(1 for r in receipts if r.get("trace", {}).get("escalated"))
    succ_per_hr = (exact_n / (total_s / 3600.0)) if total_s > 0 else 0.0

    by_family: Dict[str, float] = {}
    for fam in T.FAMILIES:
        sub = [r for r in receipts if r["family"] == fam]
        by_family[fam] = round(100.0 * sum(1 for r in sub if r["exact"]) / max(1, len(sub)), 2)

    regressions = 0
    improvements = 0
    if ref_receipts is not None:
        rmap = {r["root_id"]: r["exact"] for r in ref_receipts}
        for r in receipts:
            prev = rmap.get(r["root_id"], False)
            if prev and not r["exact"]:
                regressions += 1
            elif (not prev) and r["exact"]:
                improvements += 1

    return {
        "n": n,
        "exact_count": exact_n,
        "exact_pct": round(100.0 * exact_n / max(1, n), 2),
        "solvable_pct": round(100.0 * sum(1 for r in solv if r["exact"]) / max(1, len(solv)), 2),
        "abstain_pct": round(100.0 * sum(1 for r in abss if r["exact"]) / max(1, len(abss)), 2),
        "bad_stops": bad_stops,
        "bad_guesses": bad_guesses,
        "total_wall_s": round(total_s, 3),
        "verified_per_hour": round(succ_per_hr, 1),
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "mean_completion_tokens": round(comp_tok / max(1, n), 1),
        "mean_visits": round(visits / max(1, n), 2),
        "mean_tool_calls": round(tools / max(1, n), 2),
        "escalated_count": esc_n,
        "by_family_pct": by_family,
        "improvements_vs_ref": improvements,
        "regressions_vs_ref": regressions,
    }


def unique_repairs_matrix(all_receipts: Dict[str, List[Dict[str, Any]]], arms: Sequence[str]) -> Dict[str, int]:
    """Count roots solved uniquely by each arm among `arms`."""
    present = [a for a in arms if a in all_receipts]
    if not present:
        return {}
    by_root: Dict[str, Dict[str, bool]] = {}
    for a in present:
        for r in all_receipts[a]:
            by_root.setdefault(r["root_id"], {})[a] = bool(r["exact"])
    out = {a: 0 for a in present}
    for rid, m in by_root.items():
        winners = [a for a in present if m.get(a)]
        if len(winners) == 1:
            out[winners[0]] += 1
    return out


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ensure_neural_checkpoints(seed: int = 17) -> Dict[str, Tuple[Any, Any, Dict[str, Any]]]:
    """Train or load the 4 parameter-matched `trm_stab` configs on train templates only."""
    combos = {
        "direct_nomolt": ("direct", False),
        "rlt_nomolt": ("rlt", False),
        "direct_molt": ("direct", True),
        "rlt_molt": ("rlt", True),
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    loaded: Dict[str, Tuple[Any, Any, Dict[str, Any]]] = {}
    for key, (fb, use_molt) in combos.items():
        p = CKPT_DIR / f"trm_stab_{key}_s{seed}.pt"
        if p.exists():
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
            from research_gym.trm_skill_gym import modules as M
            model = M.SkillModule(ckpt["cfg"])
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            molt_head = None
            if ckpt["molt_state_dict"] is not None:
                molt_head = NH.MoLTDepthHead()
                molt_head.load_state_dict(ckpt["molt_state_dict"])
                molt_head.eval()
            meta = dict(ckpt["meta"])
            meta["ckpt_sha256"] = _file_sha256(p)
            loaded[key] = (model, molt_head, meta)
        else:
            model, molt_head, meta = NH.train_trm_bundle(
                feedback=fb, use_molt=use_molt, seed=seed, ckpt_path=p
            )
            loaded[key] = (model, molt_head, meta)
    return loaded


def _make_servers(
    srv_exe: Path,
    mdir: Path,
    *,
    vol_port: int,
    nan_port: int,
    tag: str,
    n_gpu_layers: int = 99,
) -> Tuple[LlamaServerHandle, LlamaServerHandle]:
    vol = LlamaServerHandle(
        name="voltron-1.4-mini",
        server_exe=srv_exe,
        model_path=mdir / VOLTRON_GGUF,
        port=vol_port,
        ctx_size=4096,
        n_gpu_layers=n_gpu_layers,
        threads=10 if n_gpu_layers == 0 else 8,
        endpoint_mode="completion",
        flash_attn="off",
        reasoning="off",
        log_path=mdir / f"voltron_{tag}.log",
    )
    nan = LlamaServerHandle(
        name="nanbeige-4.1-3b",
        server_exe=srv_exe if n_gpu_layers > 0 else DEFAULT_NANBEIGE_CPU_SERVER_EXE,
        model_path=mdir / NANBEIGE_GGUF,
        port=nan_port,
        ctx_size=4096,
        n_gpu_layers=n_gpu_layers,
        threads=10 if n_gpu_layers == 0 else 8,
        endpoint_mode="completion",
        flash_attn="on" if n_gpu_layers > 0 else "default",
        reasoning="off",
        log_path=mdir / f"nanbeige_{tag}.log",
    )
    return vol, nan


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")


def run_dev(args: argparse.Namespace) -> None:
    # Note: remove --no-warmup/flash flags for llama-prism-b12178-cpu? No, it supports them;
    # run quick dev tournament with per-call cache flush.
    mon = ResourceMonitor()
    mon.start()
    dev_roots = T.load_roots(DATA_DIR / "dev_roots.jsonl")
    assert len(dev_roots) == 48, f"expected 48 dev roots, got {len(dev_roots)}"

    neural = ensure_neural_checkpoints(seed=17)
    print("Neural checkpoints ready:", {k: (v[2]["params"], v[2]["losses"]) for k, v in neural.items()}, flush=True)

    all_receipts: Dict[str, List[Dict[str, Any]]] = {}
    all_corrections: List[Dict[str, Any]] = []

    # Stage B: One-change-at-a-time neural/hybrid ladder (0 LLM tokens!)
    neural_arms = [
        ("trm_stab", "direct_nomolt", False, False),
        ("trm_stab_rlt", "rlt_nomolt", False, False),
        ("trm_stab_molt", "direct_molt", False, False),
        ("trm_stab_cgrt", "direct_nomolt", True, False),
        ("trm_stab_ldt", "direct_nomolt", False, True),
        ("trm_stab_molt_cgrt", "direct_molt", True, False),
        ("trm_stab_molt_ldt", "direct_molt", False, True),
        ("trm_stab_molt_cgrt_ldt", "direct_molt", True, True),
        ("trm_stab_molt_cgrt_ldt_rlt", "rlt_molt", True, True),
    ]
    for arm_name, nkey, cgrt, ldt in neural_arms:
        m, mh, _ = neural[nkey]
        rs = _run_neural_only(arm_name, dev_roots, m, mh, use_cgrt=cgrt, use_ldt=ldt)
        all_receipts[arm_name] = rs
        s = summarize_arm(rs, ref_receipts=all_receipts["trm_stab"])
        print(f"DEV {arm_name:28s} exact={s['exact_pct']:5.1f}% solv={s['solvable_pct']:5.1f}% abs={s['abstain_pct']:5.1f}% ms_p95={s['p95_ms']:6.2f}", flush=True)

    if not args.skip_llm:
        srv_exe = Path(args.server_exe)
        mdir = Path(args.models_dir)
        vol, nan = _make_servers(
            srv_exe, mdir, vol_port=18411, nan_port=18412, tag="dev", n_gpu_layers=args.ngl
        )
        try:
            print("Starting Voltron 1.4 Mini + Nanbeige 4.1 3B servers...", flush=True)
            vol.start(90)
            nan.start(90)
            cache_path = mdir / "llm_cache_dev_v2.jsonl"
            vol_p = CachedLLMProxy(vol, cache_path=cache_path)
            nan_p = CachedLLMProxy(nan, cache_path=cache_path)
            vol_p.load_cache(cache_path)
            nan_p.load_cache(cache_path)

            # Stage A: Standalone LLM baselines + plain dyad + role swap
            for arm_name, srv in [
                ("voltron_standalone", vol_p),
                ("nanbeige_standalone", nan_p),
            ]:
                rs, corr = _run_llm_standalone(arm_name, dev_roots, srv)
                all_receipts[arm_name] = rs
                all_corrections.extend(corr)
                s = summarize_arm(rs, ref_receipts=all_receipts["trm_stab"])
                print(f"DEV {arm_name:28s} exact={s['exact_pct']:5.1f}% solv={s['solvable_pct']:5.1f}% abs={s['abstain_pct']:5.1f}% v/hr={s['verified_per_hour']:6.1f} p95={s['p95_ms']:7.1f}ms tok={s['mean_completion_tokens']:.1f}", flush=True)
                vol_p.save_cache(cache_path)
                nan_p.save_cache(cache_path)

            for arm_name, prop, chk in [
                ("dyad_nan_to_vol", nan_p, vol_p),
                ("dyad_vol_to_nan", vol_p, nan_p),
            ]:
                rs, corr = _run_dyad(arm_name, dev_roots, prop, chk)
                all_receipts[arm_name] = rs
                all_corrections.extend(corr)
                s = summarize_arm(rs, ref_receipts=all_receipts["nanbeige_standalone"])
                print(f"DEV {arm_name:28s} exact={s['exact_pct']:5.1f}% solv={s['solvable_pct']:5.1f}% abs={s['abstain_pct']:5.1f}% v/hr={s['verified_per_hour']:6.1f} p95={s['p95_ms']:7.1f}ms tok={s['mean_completion_tokens']:.1f}", flush=True)
                vol_p.save_cache(cache_path)
                nan_p.save_cache(cache_path)

            # Pick best neural base on dev (strictly from neural ladder)
            best_neural_arm = max(
                [a[0] for a in neural_arms],
                key=lambda name: (
                    summarize_arm(all_receipts[name])["exact_count"],
                    -summarize_arm(all_receipts[name])["bad_stops"],
                ),
            )
            _, best_nkey, best_cgrt, best_ldt = [a for a in neural_arms if a[0] == best_neural_arm][0]
            bm, bmh, _ = neural[best_nkey]
            print(f"Best neural stack on dev: {best_neural_arm} (nkey={best_nkey}, cgrt={best_cgrt}, ldt={best_ldt})", flush=True)

            # Stage C: Bounded escalating hybrids + single-LLM controls
            for arm_name, prop, chk in [
                ("hybrid_single_nan", nan_p, None),
                ("hybrid_single_vol", vol_p, None),
                ("hybrid_nan_to_vol", nan_p, vol_p),
                ("hybrid_vol_to_nan", vol_p, nan_p),
            ]:
                rs, corr = _run_hybrid_delegating(
                    arm_name, dev_roots, bm, bmh,
                    use_cgrt=best_cgrt, use_ldt=best_ldt,
                    proposer=prop, checker=chk,
                )
                all_receipts[arm_name] = rs
                all_corrections.extend(corr)
                s = summarize_arm(rs, ref_receipts=all_receipts["nanbeige_standalone"])
                print(f"DEV {arm_name:28s} exact={s['exact_pct']:5.1f}% solv={s['solvable_pct']:5.1f}% abs={s['abstain_pct']:5.1f}% v/hr={s['verified_per_hour']:6.1f} p95={s['p95_ms']:7.1f}ms esc={s['escalated_count']}/48 tok={s['mean_completion_tokens']:.1f}", flush=True)
                vol_p.save_cache(cache_path)
                nan_p.save_cache(cache_path)
            print(f"Cache stats: vol(hits={vol_p.hits},misses={vol_p.misses}) nan(hits={nan_p.hits},misses={nan_p.misses})", flush=True)
        finally:
            vol.stop()
            nan.stop()

    res_usage = mon.stop()
    summaries = {
        arm: summarize_arm(rs, ref_receipts=all_receipts.get("nanbeige_standalone") or all_receipts.get("trm_stab"))
        for arm, rs in all_receipts.items()
    }
    flat_receipts = [r for rs in all_receipts.values() for r in rs]
    write_jsonl(OUT_DIR / "receipts_dev.jsonl", flat_receipts)
    write_jsonl(OUT_DIR / "verified_corrections_dev_dg.jsonl", all_corrections)

    uniq = unique_repairs_matrix(
        all_receipts,
        ["trm_stab", "voltron_standalone", "nanbeige_standalone", "hybrid_single_nan", "hybrid_single_vol", "hybrid_nan_to_vol"],
    )
    out = {
        "mode": "dev",
        "dev_roots": len(dev_roots),
        "budgets": {
            "max_total_tokens": MAX_TOTAL_TOKENS,
            "max_loop_visits": MAX_LOOP_VISITS,
            "max_tool_calls": MAX_TOOL_CALLS,
            "escalate_margin_tau": ESCALATE_MARGIN_TAU,
        },
        "resources": res_usage,
        "neural_checkpoints": {k: v[2] for k, v in neural.items()},
        "summaries": summaries,
        "unique_repairs_core": uniq,
        "verified_corrections_count": len(all_corrections),
    }
    (OUT_DIR / "summary_dev.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved DEV summary ({res_usage}) with {len(flat_receipts)} receipts & {len(all_corrections)} DG corrections.", flush=True)


def run_confirm(args: argparse.Namespace) -> None:
    lock_path = Path(args.lock_file)
    if not lock_path.exists():
        raise FileNotFoundError(f"Lock file required for sealed confirmation: {lock_path}")
    lock = json.loads(lock_path.read_text(encoding="utf-8"))

    manifest_path = DATA_DIR / "sealed_confirm_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    confirm_path = DATA_DIR / "sealed_confirm_roots.jsonl"
    got_sha = _file_sha256(confirm_path)
    if got_sha != manifest["confirm_sha256"]:
        raise RuntimeError(f"SEAL BROKEN! confirm sha mismatch: {got_sha} != {manifest['confirm_sha256']}")

    # Note: remove --no-warmup/flash flags for llama-prism-b12178-cpu? No, it supports them;
    # run quick dev tournament with per-call cache flush.
    mon = ResourceMonitor()
    mon.start()
    roots = T.load_roots(confirm_path)
    assert len(roots) >= 96, f"expected >= 96 confirm roots, got {len(roots)}"

    neural = ensure_neural_checkpoints(seed=17)
    nkey = lock["neural_key"]
    use_cgrt = bool(lock["use_cgrt"])
    use_ldt = bool(lock["use_ldt"])
    prop_name = lock["proposer"]
    chk_name = lock.get("checker")
    margin_tau = float(lock["escalate_margin_tau"])
    bm, bmh, _ = neural[nkey]

    all_receipts: Dict[str, List[Dict[str, Any]]] = {}
    all_corrections: List[Dict[str, Any]] = []

    srv_exe = Path(args.server_exe)
    mdir = Path(args.models_dir)
    vol, nan = _make_servers(
        srv_exe, mdir, vol_port=18421, nan_port=18422, tag="confirm", n_gpu_layers=args.ngl
    )
    srv_map = {"voltron-1.4-mini": vol, "nanbeige-4.1-3b": nan}

    try:
        print("Starting Voltron 1.4 Mini + Nanbeige 4.1 3B for ONCE-ONLY sealed confirmation...", flush=True)
        vol.start(90)
        nan.start(90)
        cache_path = mdir / "llm_cache_confirm_v2.jsonl"
        vol_p = CachedLLMProxy(vol, cache_path=cache_path)
        nan_p = CachedLLMProxy(nan, cache_path=cache_path)
        vol_p.load_cache(cache_path)
        nan_p.load_cache(cache_path)
        srv_map = {"voltron-1.4-mini": vol_p, "nanbeige-4.1-3b": nan_p}

        # Baselines (including 0-LLM trm_stab_molt_ldt control from dev!)
        all_receipts["trm_stab"] = _run_neural_only(
            "trm_stab", roots, neural["direct_nomolt"][0], None, use_cgrt=False, use_ldt=False
        )
        all_receipts["trm_stab_molt_ldt"] = _run_neural_only(
            "trm_stab_molt_ldt", roots, bm, bmh, use_cgrt=use_cgrt, use_ldt=use_ldt
        )
        for arm_name, srv in [("voltron_standalone", vol_p), ("nanbeige_standalone", nan_p)]:
            rs, corr = _run_llm_standalone(arm_name, roots, srv)
            all_receipts[arm_name] = rs
            all_corrections.extend(corr)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        for arm_name, prop, chk in [("dyad_nan_to_vol", nan_p, vol_p), ("dyad_vol_to_nan", vol_p, nan_p)]:
            rs, corr = _run_dyad(arm_name, roots, prop, chk)
            all_receipts[arm_name] = rs
            all_corrections.extend(corr)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)

        # Locked best hybrid
        locked_name = lock["locked_arm"]
        rs, corr = _run_hybrid_delegating(
            locked_name, roots, bm, bmh,
            use_cgrt=use_cgrt, use_ldt=use_ldt,
            proposer=srv_map[prop_name],
            checker=srv_map.get(chk_name) if chk_name else None,
            margin_tau=margin_tau,
        )
        all_receipts[locked_name] = rs
        all_corrections.extend(corr)
        vol_p.save_cache(cache_path)
        nan_p.save_cache(cache_path)

        # Leave-one-out ablations on the EXACT same 96 sealed roots
        # 1. drop LDT
        if use_ldt:
            rs_a, c_a = _run_hybrid_delegating(
                f"{locked_name}__no_ldt", roots, bm, bmh,
                use_cgrt=use_cgrt, use_ldt=False,
                proposer=srv_map[prop_name],
                checker=srv_map.get(chk_name) if chk_name else None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__no_ldt"] = rs_a
            all_corrections.extend(c_a)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        # 2. drop CGRT
        if use_cgrt:
            rs_a, c_a = _run_hybrid_delegating(
                f"{locked_name}__no_cgrt", roots, bm, bmh,
                use_cgrt=False, use_ldt=use_ldt,
                proposer=srv_map[prop_name],
                checker=srv_map.get(chk_name) if chk_name else None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__no_cgrt"] = rs_a
            all_corrections.extend(c_a)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        # 3. drop MoLT
        if "molt" in nkey and not nkey.endswith("nomolt"):
            base_fb = nkey.split("_")[0]
            nm, nmh, _ = neural[f"{base_fb}_nomolt"]
            rs_a, c_a = _run_hybrid_delegating(
                f"{locked_name}__no_molt", roots, nm, nmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[prop_name],
                checker=srv_map.get(chk_name) if chk_name else None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__no_molt"] = rs_a
            all_corrections.extend(c_a)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        # 4. drop RLT (switch to direct)
        if nkey.startswith("rlt_"):
            alt_key = nkey.replace("rlt_", "direct_")
            nm, nmh, _ = neural[alt_key]
            rs_a, c_a = _run_hybrid_delegating(
                f"{locked_name}__no_rlt", roots, nm, nmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[prop_name],
                checker=srv_map.get(chk_name) if chk_name else None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__no_rlt"] = rs_a
            all_corrections.extend(c_a)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        # 5. drop 2nd LLM checker (if present)
        if chk_name:
            rs_a, c_a = _run_hybrid_delegating(
                f"{locked_name}__no_checker", roots, bm, bmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[prop_name], checker=None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__no_checker"] = rs_a
            all_corrections.extend(c_a)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        # 6. role-swap test on same sealed roots
        if chk_name:
            rs_sw, c_sw = _run_hybrid_delegating(
                f"{locked_name}__swapped_roles", roots, bm, bmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[chk_name], checker=srv_map[prop_name],
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__swapped_roles"] = rs_sw
            all_corrections.extend(c_sw)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        else:
            other = "voltron-1.4-mini" if prop_name == "nanbeige-4.1-3b" else "nanbeige-4.1-3b"
            rs_o, c_o = _run_hybrid_delegating(
                f"{locked_name}__with_checker", roots, bm, bmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[prop_name], checker=srv_map[other],
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__with_checker"] = rs_o
            all_corrections.extend(c_o)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
            # Role swap control: swap proposer to the other model on the exact same 96 roots
            rs_swp, c_swp = _run_hybrid_delegating(
                f"{locked_name}__swapped_proposer", roots, bm, bmh,
                use_cgrt=use_cgrt, use_ldt=use_ldt,
                proposer=srv_map[other], checker=None,
                margin_tau=margin_tau,
            )
            all_receipts[f"{locked_name}__swapped_proposer"] = rs_swp
            all_corrections.extend(c_swp)
            vol_p.save_cache(cache_path)
            nan_p.save_cache(cache_path)
        print(f"Confirm cache stats: vol(hits={vol_p.hits},misses={vol_p.misses}) nan(hits={nan_p.hits},misses={nan_p.misses})", flush=True)
    finally:
        vol.stop()
        nan.stop()

    res_usage = mon.stop()
    # Identify strongest simple arm
    simple_arms = ["trm_stab", "voltron_standalone", "nanbeige_standalone", "dyad_nan_to_vol", "dyad_vol_to_nan"]
    best_simple = max(simple_arms, key=lambda a: (summarize_arm(all_receipts[a])["exact_count"], summarize_arm(all_receipts[a])["verified_per_hour"]))

    summaries = {
        arm: summarize_arm(rs, ref_receipts=all_receipts[best_simple])
        for arm, rs in all_receipts.items()
    }
    for arm, s in summaries.items():
        print(f"CONFIRM {arm:34s} exact={s['exact_pct']:5.1f}% solv={s['solvable_pct']:5.1f}% abs={s['abstain_pct']:5.1f}% v/hr={s['verified_per_hour']:6.1f} p95={s['p95_ms']:7.1f}ms reg={s['regressions_vs_ref']} bs={s['bad_stops']} bg={s['bad_guesses']}", flush=True)

    # Mark manifest opened ONCE
    manifest["opened"] = True
    manifest["opened_with_lock_sha256"] = _file_sha256(lock_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    write_jsonl(OUT_DIR / "receipts_confirm.jsonl", [r for rs in all_receipts.values() for r in rs])
    write_jsonl(OUT_DIR / "verified_corrections_dg.jsonl", all_corrections)

    uniq = unique_repairs_matrix(
        all_receipts,
        ["trm_stab", "voltron_standalone", "nanbeige_standalone", locked_name],
    )
    out = {
        "mode": "confirm",
        "confirm_roots": len(roots),
        "confirm_sha256": got_sha,
        "lock": lock,
        "best_simple_arm": best_simple,
        "resources": res_usage,
        "budgets": {
            "max_total_tokens": MAX_TOTAL_TOKENS,
            "max_loop_visits": MAX_LOOP_VISITS,
            "max_tool_calls": MAX_TOOL_CALLS,
            "escalate_margin_tau": margin_tau,
        },
        "summaries": summaries,
        "unique_repairs_core": uniq,
        "verified_corrections_count": len(all_corrections),
    }
    (OUT_DIR / "summary_confirm.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved CONFIRM summary ({res_usage}). Best simple={best_simple}. DG corrections={len(all_corrections)}.", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("dev", "confirm"), required=True)
    ap.add_argument("--skip-llm", action="store_true")
    ap.add_argument("--lock-file", default=str(OUT_DIR / "locked_config.json"))
    ap.add_argument("--server-exe", default=str(DEFAULT_SERVER_EXE))
    ap.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
    ap.add_argument("--ngl", type=int, default=99)
    args = ap.parse_args()
    if args.mode == "dev":
        run_dev(args)
    else:
        run_confirm(args)


if __name__ == "__main__":
    main()
