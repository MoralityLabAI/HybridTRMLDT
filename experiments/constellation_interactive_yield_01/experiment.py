"""Procedural interactive vs one-shot verified-yield experiment (Inky vs INTELLECT-4).

Strict experimental contracts:
  - Fresh procedural roots only (`schema_repair` + `state_planning`); `dev` and
    `confirm` stay strictly sealed (verified disjoint by `public_digest()`).
  - Non-leaking typed verifier feedback ONLY:
      * schema_repair: typed invariant failure without target values / fixes.
      * state_planning: first invalid transition without next action / key name.
      * ABSTAIN (on ANY root, solvable or impossible): neutral uncertified-ABSTAIN
        message so the verifier never leaks solvability.
  - Concrete PASS stops immediately on Turn 1; concrete FAIL or ABSTAIN gets at
    most ONE revision turn followed by explicit STOP.
  - Exact equal-total-token budget per root WITHIN each teacher:
      * `interactive` runs first and records total tokens B_int(r) = sum(prompt + completion)
        across Turn 1 (+ full re-sent Turn 2 prompt & completion if Turn 2 ran).
      * `one_shot` receives the SAME Turn-1 prompt with max_tokens matched to B_int(r) - P1
        (reported both as `one_shot_single` and budget-filling `one_shot_bok` with temp=0.6
        independent samples strictly capped <= B_int(r)).
  - Hard API USD spend guard (`--max-cost-usd`, default 0.35).
  - Banks compact verified artifacts only (first proposal, verifier feedback,
    revised artifact, terminal verdict) — not raw transcripts.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
DATA_DIR = OUT_DIR / "data"
CACHE_PATH = OUT_DIR / "api_cache.jsonl"

# Load pure-Python LoopedModelConstellationBench core without importing verifiers.v1
_CORE_PATH = (
    REPO_ROOT
    / "environments"
    / "LoopedModelConstellationBench"
    / "looped_model_constellation_bench"
    / "core.py"
)
_spec = importlib.util.spec_from_file_location("lmcb_core_exp", _CORE_PATH)
assert _spec is not None and _spec.loader is not None
C = importlib.util.module_from_spec(_spec)
sys.modules["lmcb_core_exp"] = C
_spec.loader.exec_module(C)

TEACHERS: Dict[str, Dict[str, Any]] = {
    "inky": {
        "model_id": "thinkingmachines/inkling-2-mini",
        "extra_params": {"reasoning": {"enabled": False}},
        "t1_cap": 384,
        "t2_cap": 384,
    },
    "intellect4": {
        "model_id": "PrimeIntellect/INTELLECT-4",
        "extra_params": {"reasoning": {"effort": "low"}},
        "t1_cap": 1024,
        "t2_cap": 1024,
    },
}

SYSTEM_MSG = (
    "Output a single STRICT JSON object only. No prose, no markdown fences. "
    "Keep reason under 8 words."
)


def _load_prime_config() -> Tuple[str, str]:
    base = os.environ.get("PRIME_INFERENCE_URL")
    key = os.environ.get("PRIME_API_KEY")
    if base and key:
        return base.rstrip("/"), key
    cfg_path = Path.home() / ".prime" / "config.json"
    if not cfg_path.is_file():
        raise RuntimeError("Missing ~/.prime/config.json and PRIME_API_KEY/PRIME_INFERENCE_URL")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    return cfg["inference_url"].rstrip("/"), cfg["api_key"]


class PrimeInferenceClient:
    """Deterministic disk-cached OpenAI-compatible client with hard USD spend cap."""

    def __init__(self, cache_path: Path, max_cost_usd: float = 0.35) -> None:
        self.base_url, self.api_key = _load_prime_config()
        self.cache_path = cache_path
        self.max_cost_usd = float(max_cost_usd)
        self.spent_usd = 0.0
        self.new_calls = 0
        self.cache_hits = 0
        self._cache: Dict[str, Dict[str, Any]] = {}
        if cache_path.is_file():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                self._cache[row["key"]] = row
                self.spent_usd += float(row.get("cost_usd") or 0.0)

    def chat(
        self,
        *,
        model_id: str,
        messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float = 0.0,
        seed: int = 17,
        extra_params: Optional[Dict[str, Any]] = None,
        timeout_s: float = 90.0,
    ) -> Dict[str, Any]:
        max_tokens = max(16, int(max_tokens))
        extra = dict(extra_params or {})
        key_blob = json.dumps(
            {
                "m": model_id,
                "msgs": messages,
                "mt": max_tokens,
                "t": round(float(temperature), 4),
                "s": int(seed),
                "ex": extra,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        key = hashlib.sha256(key_blob).hexdigest()
        if key in self._cache:
            self.cache_hits += 1
            return self._cache[key]
        if self.spent_usd >= self.max_cost_usd:
            raise RuntimeError(
                f"Hard API spend cap reached: spent=${self.spent_usd:.5f} >= ${self.max_cost_usd:.5f}"
            )
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": float(temperature),
            "seed": int(seed),
            **extra,
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        last_err = ""
        for attempt in range(4):
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                ch = (raw.get("choices") or [{}])[0]
                msg = ch.get("message") or {}
                usage = raw.get("usage") or {}
                comp_det = usage.get("completion_tokens_details") or {}
                prompt_tok = int(usage.get("prompt_tokens") or 0)
                comp_tok = int(usage.get("completion_tokens") or 0)
                total_tok = int(usage.get("total_tokens") or (prompt_tok + comp_tok))
                reas_tok = int(comp_det.get("reasoning_tokens") or 0)
                cost = float(usage.get("cost") or 0.0)
                rec = {
                    "key": key,
                    "model_id": model_id,
                    "content": str(msg.get("content") or ""),
                    "finish_reason": str(ch.get("finish_reason") or ""),
                    "prompt_tokens": prompt_tok,
                    "completion_tokens": comp_tok,
                    "reasoning_tokens": reas_tok,
                    "total_tokens": total_tok,
                    "cost_usd": cost,
                    "elapsed_ms": round(dt_ms, 2),
                }
                self._cache[key] = rec
                self.spent_usd += cost
                self.new_calls += 1
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, sort_keys=True) + "\n")
                return rec
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="ignore")[:240]
                last_err = f"HTTP {e.code}: {body}"
                if e.code in (429, 500, 502, 503, 504):
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise RuntimeError(last_err) from e
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                if attempt < 3:
                    time.sleep(1.5 * (2 ** attempt))
                    continue
                raise RuntimeError(last_err) from e
        raise RuntimeError(f"Exhausted retries: {last_err}")


def generate_balanced_procedural(
    *,
    seed: int,
    per_family_solv: int,
    per_family_abs: int,
    exclude_digests: set[str],
    split_tag: str,
) -> List[Any]:
    """Generate fresh balanced procedural roots strictly for schema_repair & state_planning."""
    roots: List[Any] = []
    seen = set(exclude_digests)
    gens = {
        "schema_repair": C._gen_schema_repair,
        "state_planning": C._gen_state_planning,
    }
    for fam in ("schema_repair", "state_planning"):
        for abstain, count in ((False, per_family_solv), (True, per_family_abs)):
            made = 0
            idx = 0
            while made < count:
                tag = "abs" if abstain else "solv"
                rid = f"{split_tag}_{seed}_{fam}_{tag}_{idx:04d}"
                r = gens[fam](rid, "procedural", abstain, seed=seed)
                idx += 1
                dg = r.public_digest()
                if dg in seen:
                    continue
                seen.add(dg)
                roots.append(r)
                made += 1
    return roots


def parse_answer(raw_content: str) -> Tuple[bool, Any, str]:
    obj = C.parse_json_payload(raw_content)
    if obj is None or "answer" not in obj:
        return False, None, ""
    ans = obj.get("answer")
    reason = str(obj.get("reason") or "")
    if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
        return True, "ABSTAIN", reason
    return True, ans, reason


def typed_verifier_feedback(root: Any, valid_json: bool, ans: Any) -> Tuple[bool, str, str]:
    """Sound non-oracle verifier feedback.

    Returns `(is_concrete_pass, code, message)`.
    NEVER leaks ground-truth solvability, fix values, or next actions.
    """
    if not valid_json:
        return (
            False,
            "BAD_FORMAT",
            'FAIL [BAD_FORMAT]: Output must be a single JSON object containing keys "answer" and "reason".',
        )
    if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
        return (
            False,
            "UNCERTIFIED_ABSTAIN",
            "UNCERTIFIED [ABSTAIN]: Verifier cannot certify ABSTAIN without a proof. "
            "Confirm ABSTAIN if unsatisfiable, or submit a concrete solution, then STOP.",
        )
    pv = root.public_view
    if root.family == "schema_repair":
        if not isinstance(ans, dict):
            return False, "BAD_FORMAT", 'FAIL [BAD_FORMAT]: "answer" must be a JSON object or "ABSTAIN".'
        ok, code, msg = C._validate_schema(pv, ans)
        if ok:
            return True, "PASS", ""
        # Strip target numbers / allowed values so feedback gives ONLY typed invariant failure!
        if code == "MISSING_FIELD":
            return False, code, f"FAIL [{code}]: {msg}."
        if code == "EXTRA_FIELD":
            return False, code, f"FAIL [{code}]: {msg}."
        if code == "BAD_TYPE":
            fld = msg.split(" ", 1)[0]
            return False, code, f"FAIL [{code}]: field '{fld}' has wrong JSON type."
        if code == "OUT_OF_RANGE":
            fld = msg.split("=", 1)[0]
            return False, code, f"FAIL [{code}]: field '{fld}' violates its numeric range."
        if code == "BAD_ENUM":
            fld = msg.split("=", 1)[0]
            return False, code, f"FAIL [{code}]: field '{fld}' is not a valid enum value."
        if code == "INVARIANT_LE":
            return False, code, f"FAIL [{code}]: ordering invariant violated ({msg})."
        if code == "INVARIANT_COND_MIN":
            m = re.search(r"requires\s+([A-Za-z0-9_]+)", msg)
            fld = m.group(1) if m else "constrained field"
            return False, code, f"FAIL [{code}]: conditional minimum invariant on '{fld}' violated."
        if code == "INVARIANT_COND_EQ":
            m = re.search(r"requires\s+([A-Za-z0-9_]+)", msg)
            fld = m.group(1) if m else "constrained field"
            return False, code, f"FAIL [{code}]: conditional equality invariant on '{fld}' violated."
        if code == "INVARIANT_SUM":
            return False, code, f"FAIL [{code}]: sum invariant violated ({msg})."
        if code == "LOCKED_FIELD_CHANGED":
            m = re.search(r"locked field\s+([A-Za-z0-9_]+)", msg)
            fld = m.group(1) if m else "unknown"
            return False, code, f"FAIL [{code}]: locked field '{fld}' was modified."
        return False, code, f"FAIL [{code}]: schema invariant violated."

    # state_planning: return ONLY first invalid transition without next action or key name
    if not isinstance(ans, list) or not all(isinstance(a, str) for a in ans):
        return False, "BAD_FORMAT", 'FAIL [BAD_FORMAT]: "answer" must be a list of action strings or "ABSTAIN".'
    ok, code, msg = C._replay_plan(pv, ans)
    if ok:
        return True, "PASS", ""
    m_step = re.match(r"(step \d+):", msg)
    prefix = f"{m_step.group(1)} " if m_step else ""
    if code == "LOCKED_EDGE":
        m_edge = re.search(r"([A-Za-z0-9_]+->[A-Za-z0-9_]+)", msg)
        edge = m_edge.group(1) if m_edge else "edge"
        return False, code, f"FAIL [{code}]: {prefix}locked transition {edge} failed precondition (required item not held)."
    if code == "HAZARD":
        m_n = re.search(r"step \d+:\s*([A-Za-z0-9_]+)", msg)
        node = m_n.group(1) if m_n else "node"
        return False, code, f"FAIL [{code}]: {prefix}transition enters hazard '{node}'."
    if code == "NO_EDGE":
        m_e = re.search(r"no edge\s+([A-Za-z0-9_]+->[A-Za-z0-9_]+)", msg)
        edge = m_e.group(1) if m_e else "edge"
        return False, code, f"FAIL [{code}]: {prefix}no transition {edge}."
    if code == "BAD_ORIGIN":
        m_cur = re.search(r"at\s+([A-Za-z0-9_]+)", msg)
        cur = m_cur.group(1) if m_cur else "current node"
        return False, code, f"FAIL [{code}]: {prefix}transition origin does not match current node '{cur}'."
    if code == "BAD_TAKE":
        return False, code, f"FAIL [{code}]: {prefix}requested item is not present at current node."
    if code == "BUDGET_EXCEEDED":
        return False, code, f"FAIL [{code}]: action sequence exceeds step_budget."
    if code == "GOAL_NOT_REACHED":
        m_end = re.search(r"ended at\s+([A-Za-z0-9_]+)", msg)
        end_n = m_end.group(1) if m_end else "non-goal"
        return False, code, f"FAIL [{code}]: sequence ended at '{end_n}' instead of goal."
    return False, code, f"FAIL [{code}]: {prefix}invalid action syntax."


def _canonical_artifact(root: Any, ans: Any) -> str:
    if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
        return json.dumps({"answer": "ABSTAIN"}, sort_keys=True, separators=(",", ":"))
    return json.dumps({"answer": ans}, sort_keys=True, separators=(",", ":"))


def _compact_proposal(valid_json: bool, ans: Any, raw_content: str) -> Any:
    if valid_json:
        return ans
    return (raw_content or "")[:240]


def run_interactive_root(
    client: PrimeInferenceClient,
    teacher_name: str,
    root: Any,
    seed: int = 17,
) -> Dict[str, Any]:
    spec = TEACHERS[teacher_name]
    model_id = spec["model_id"]
    extra = spec["extra_params"]
    prompt_1 = C.format_prompt(root, include_ldt_hint=False)
    msgs_1 = [{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": prompt_1}]
    r1 = client.chat(
        model_id=model_id,
        messages=msgs_1,
        max_tokens=spec["t1_cap"],
        temperature=0.0,
        seed=seed,
        extra_params=extra,
    )
    ok1_json, ans1, reason1 = parse_answer(r1["content"])
    vr1 = C.verify_answer(root, ans1 if ok1_json else None)
    pass_concrete, fb_code, fb_msg = typed_verifier_feedback(root, ok1_json, ans1)

    p_tok = r1["prompt_tokens"]
    c_tok = r1["completion_tokens"]
    reas_tok = r1["reasoning_tokens"]
    tot_tok = r1["total_tokens"]
    cost = r1["cost_usd"]
    wall_ms = r1["elapsed_ms"]

    turn2_used = False
    first_prop = _compact_proposal(ok1_json, ans1, r1["content"])
    final_ok_json, final_ans, final_vr = ok1_json, ans1, vr1
    final_raw = r1["content"]

    if not pass_concrete:
        turn2_used = True
        prev_str = json.dumps({"answer": ans1, "reason": reason1}, separators=(",", ":")) if ok1_json else (r1["content"] or "")[:240]
        msgs_2 = [
            {"role": "system", "content": SYSTEM_MSG},
            {"role": "user", "content": prompt_1},
            {"role": "assistant", "content": prev_str},
            {
                "role": "user",
                "content": (
                    f"Verifier feedback: {fb_msg}\n"
                    "Revise once and STOP. Return STRICT JSON only."
                ),
            },
        ]
        r2 = client.chat(
            model_id=model_id,
            messages=msgs_2,
            max_tokens=spec["t2_cap"],
            temperature=0.0,
            seed=seed + 1,
            extra_params=extra,
        )
        p_tok += r2["prompt_tokens"]
        c_tok += r2["completion_tokens"]
        reas_tok += r2["reasoning_tokens"]
        tot_tok += r2["total_tokens"]
        cost += r2["cost_usd"]
        wall_ms += r2["elapsed_ms"]
        final_ok_json, final_ans, _ = parse_answer(r2["content"])
        final_vr = C.verify_answer(root, final_ans if final_ok_json else None)
        final_raw = r2["content"]

    artifact_str = _canonical_artifact(root, final_ans) if final_vr.exact else ""
    artifact_key = hashlib.sha256(
        f"{root.family}|{root.public_digest()}|{artifact_str}".encode("utf-8")
    ).hexdigest()[:16] if final_vr.exact else ""

    return {
        "root_id": root.root_id,
        "public_digest": root.public_digest()[:16],
        "teacher": teacher_name,
        "model_id": model_id,
        "arm": "interactive",
        "family": root.family,
        "abstain_expected": bool(root.abstain_expected),
        "turn2_used": turn2_used,
        "first_proposal": first_prop,
        "verifier_feedback": fb_msg if turn2_used else "PASS",
        "verifier_code": fb_code,
        "revised_artifact": _compact_proposal(final_ok_json, final_ans, final_raw) if turn2_used else first_prop,
        "canonical_verified_json": artifact_str,
        "artifact_key": artifact_key,
        "terminal_verdict": final_vr.reason,
        "initial_exact": bool(vr1.exact),
        "final_exact": bool(final_vr.exact),
        "rescued": bool((not vr1.exact) and final_vr.exact),
        "broken": bool(vr1.exact and (not final_vr.exact)),
        "bad_stop": bool(final_vr.bad_stop),
        "bad_guess": bool(final_vr.bad_guess),
        "valid_json": bool(final_ok_json),
        "turn1_finish_reason": r1["finish_reason"],
        "prompt_tokens_total": p_tok,
        "completion_tokens_total": c_tok,
        "reasoning_tokens_total": reas_tok,
        "total_tokens": tot_tok,
        "cost_usd": round(cost, 8),
        "wall_ms": round(wall_ms, 2),
        "target_budget_tokens": tot_tok,
    }


def run_one_shot_root(
    client: PrimeInferenceClient,
    teacher_name: str,
    root: Any,
    target_budget_tokens: int,
    seed: int = 17,
) -> Dict[str, Any]:
    """Matched total-token one-shot arm.

    Primary call uses the exact same Turn-1 prompt with completion cap matched to
    `target_budget_tokens - prompt_tokens_est`. If it stops early AND enough budget
    remains for another independent sample (`temp=0.6`), additional one-shot draws
    are taken strictly inside `target_budget_tokens` (`one_shot_bok`) so one-shot
    gets to spend the same total tokens as interactive!
    """
    spec = TEACHERS[teacher_name]
    model_id = spec["model_id"]
    extra = spec["extra_params"]
    prompt_1 = C.format_prompt(root, include_ldt_hint=False)
    msgs_1 = [{"role": "system", "content": SYSTEM_MSG}, {"role": "user", "content": prompt_1}]

    # Conservative prompt token estimate from chars only for first call cap; actual usage tracked strictly.
    est_p1 = max(64, len(SYSTEM_MSG + prompt_1) // 3)
    cap_1 = max(spec["t1_cap"], min(2048, target_budget_tokens - est_p1))
    r1 = client.chat(
        model_id=model_id,
        messages=msgs_1,
        max_tokens=cap_1,
        temperature=0.0,
        seed=seed,
        extra_params=extra,
    )
    ok1_json, ans1, _ = parse_answer(r1["content"])
    vr1 = C.verify_answer(root, ans1 if ok1_json else None)
    pass1_concrete, fb1_code, fb1_msg = typed_verifier_feedback(root, ok1_json, ans1)

    p_tok = r1["prompt_tokens"]
    c_tok = r1["completion_tokens"]
    reas_tok = r1["reasoning_tokens"]
    tot_tok = r1["total_tokens"]
    cost = r1["cost_usd"]
    wall_ms = r1["elapsed_ms"]

    # Track both strict single-call one-shot and budget-matched independent BoK one-shot
    best_ok_json, best_ans, best_vr, best_raw = ok1_json, ans1, vr1, r1["content"]
    bok_samples = 1
    bok_p_tok, bok_c_tok, bok_reas_tok, bok_tot_tok, bok_cost, bok_wall = p_tok, c_tok, reas_tok, tot_tok, cost, wall_ms
    # Same stopping rule as interactive: stop once concrete PASS; otherwise sample within remaining budget
    cur_pass = pass1_concrete
    while (not cur_pass) and bok_samples < 4:
        rem = target_budget_tokens - bok_tot_tok
        # Only draw another sample if remaining budget covers prompt + at least 96 completion tokens
        if rem < r1["prompt_tokens"] + 96:
            break
        cap_k = min(spec["t1_cap"], rem - r1["prompt_tokens"])
        if cap_k < 96:
            break
        rk = client.chat(
            model_id=model_id,
            messages=msgs_1,
            max_tokens=cap_k,
            temperature=0.6,
            seed=seed + 100 + bok_samples,
            extra_params=extra,
        )
        bok_samples += 1
        bok_p_tok += rk["prompt_tokens"]
        bok_c_tok += rk["completion_tokens"]
        bok_reas_tok += rk["reasoning_tokens"]
        bok_tot_tok += rk["total_tokens"]
        bok_cost += rk["cost_usd"]
        bok_wall += rk["elapsed_ms"]
        okk, ansk, _ = parse_answer(rk["content"])
        vrk = C.verify_answer(root, ansk if okk else None)
        pk_concrete, _, _ = typed_verifier_feedback(root, okk, ansk)
        if pk_concrete or (not best_vr.exact and vrk.exact):
            best_ok_json, best_ans, best_vr, best_raw = okk, ansk, vrk, rk["content"]
            cur_pass = pk_concrete
        elif bok_samples == 2 and not best_ok_json and okk:
            best_ok_json, best_ans, best_vr, best_raw = okk, ansk, vrk, rk["content"]

    def _pack(arm_name: str, okj: bool, ans: Any, raw: str, vr: Any, pt: int, ct: int, rt: int, tt: int, cs: float, wm: float, n_samp: int) -> Dict[str, Any]:
        art = _canonical_artifact(root, ans) if vr.exact else ""
        akey = hashlib.sha256(f"{root.family}|{root.public_digest()}|{art}".encode("utf-8")).hexdigest()[:16] if vr.exact else ""
        return {
            "root_id": root.root_id,
            "public_digest": root.public_digest()[:16],
            "teacher": teacher_name,
            "model_id": model_id,
            "arm": arm_name,
            "family": root.family,
            "abstain_expected": bool(root.abstain_expected),
            "turn2_used": n_samp > 1,
            "samples_used": n_samp,
            "first_proposal": _compact_proposal(ok1_json, ans1, r1["content"]),
            "verifier_feedback": fb1_msg if not pass1_concrete else "PASS",
            "verifier_code": fb1_code,
            "revised_artifact": _compact_proposal(okj, ans, raw),
            "canonical_verified_json": art,
            "artifact_key": akey,
            "terminal_verdict": vr.reason,
            "initial_exact": bool(vr1.exact),
            "final_exact": bool(vr.exact),
            "rescued": bool((not vr1.exact) and vr.exact),
            "broken": bool(vr1.exact and (not vr.exact)),
            "bad_stop": bool(vr.bad_stop),
            "bad_guess": bool(vr.bad_guess),
            "valid_json": bool(okj),
            "prompt_tokens_total": pt,
            "completion_tokens_total": ct,
            "reasoning_tokens_total": rt,
            "total_tokens": tt,
            "cost_usd": round(cs, 8),
            "wall_ms": round(wm, 2),
            "target_budget_tokens": target_budget_tokens,
        }

    single_rec = _pack("one_shot_single", ok1_json, ans1, r1["content"], vr1, p_tok, c_tok, reas_tok, tot_tok, cost, wall_ms, 1)
    bok_rec = _pack("one_shot_bok", best_ok_json, best_ans, best_raw, best_vr, bok_p_tok, bok_c_tok, bok_reas_tok, bok_tot_tok, bok_cost, bok_wall, bok_samples)
    return {"single": single_rec, "bok": bok_rec}


def summarize_group(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    tot_tok = sum(r["total_tokens"] for r in rows)
    uniq_art = len({r["artifact_key"] for r in rows if r["artifact_key"]})
    uniq_solv = len({r["artifact_key"] for r in rows if r["artifact_key"] and not r["abstain_expected"]})
    uniq_abs = len({r["artifact_key"] for r in rows if r["artifact_key"] and r["abstain_expected"]})
    cost = sum(r["cost_usd"] for r in rows)

    by_cell: Dict[str, Dict[str, int]] = {}
    for fam in ("schema_repair", "state_planning"):
        for is_abs in (False, True):
            sub = [r for r in rows if r["family"] == fam and r["abstain_expected"] == is_abs]
            label = f"{fam}/{'abs' if is_abs else 'solv'}"
            by_cell[label] = {
                "n": len(sub),
                "initial_exact": sum(int(r["initial_exact"]) for r in sub),
                "rescued": sum(int(r["rescued"]) for r in sub),
                "broken": sum(int(r["broken"]) for r in sub),
                "final_exact": sum(int(r["final_exact"]) for r in sub),
                "bad_stop": sum(int(r["bad_stop"]) for r in sub),
                "bad_guess": sum(int(r["bad_guess"]) for r in sub),
                "turn2_used": sum(int(r["turn2_used"]) for r in sub),
                "total_tokens": sum(r["total_tokens"] for r in sub),
            }

    return {
        "n_roots": n,
        "initial_exact": sum(int(r["initial_exact"]) for r in rows),
        "rescued": sum(int(r["rescued"]) for r in rows),
        "broken": sum(int(r["broken"]) for r in rows),
        "final_exact": sum(int(r["final_exact"]) for r in rows),
        "unique_verified": uniq_art,
        "unique_verified_solv": uniq_solv,
        "unique_verified_abs": uniq_abs,
        "bad_stop": sum(int(r["bad_stop"]) for r in rows),
        "bad_guess": sum(int(r["bad_guess"]) for r in rows),
        "valid_json": sum(int(r["valid_json"]) for r in rows),
        "turn1_truncated": sum(int(r.get("turn1_finish_reason") == "length") for r in rows),
        "prompt_tokens_total": sum(r["prompt_tokens_total"] for r in rows),
        "completion_tokens_total": sum(r["completion_tokens_total"] for r in rows),
        "reasoning_tokens_total": sum(r["reasoning_tokens_total"] for r in rows),
        "total_tokens": tot_tok,
        "mean_tokens_per_root": round(tot_tok / n, 1),
        "unique_verified_per_mtok": round(uniq_art / (tot_tok / 1e6), 2) if tot_tok else 0.0,
        "unique_solv_per_mtok": round(uniq_solv / (tot_tok / 1e6), 2) if tot_tok else 0.0,
        "cost_usd": round(cost, 6),
        "cost_per_verified_usd": round(cost / uniq_art, 6) if uniq_art else None,
        "wall_s_total": round(sum(r["wall_ms"] for r in rows) / 1000.0, 2),
        "by_cell": by_cell,
    }


def _save_roots_jsonl(path: Path, roots: List[Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(
        json.dumps(
            {
                "root_id": r.root_id,
                "family": r.family,
                "split": r.split,
                "template": r.template,
                "abstain_expected": r.abstain_expected,
                "public_view": r.public_view,
                "candidates": list(r.candidates),
                "ground_truth": r.ground_truth,
            },
            sort_keys=True,
        )
        + "\n"
        for r in roots
    )
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-family-solv", type=int, default=30)
    parser.add_argument("--per-family-abs", type=int, default=10)
    parser.add_argument("--eval-per-family-solv", type=int, default=36)
    parser.add_argument("--eval-per-family-abs", type=int, default=12)
    parser.add_argument("--teacher-seed", type=int, default=4242)
    parser.add_argument("--eval-seed", type=int, default=9090)
    parser.add_argument("--teachers", nargs="+", default=["inky", "intellect4"])
    parser.add_argument("--max-cost-usd", type=float, default=0.35)
    parser.add_argument("--tag", type=str, default="", help="Optional output tag override.")
    parser.add_argument("--pilot", action="store_true", help="Run tiny 8-root pilot (3 solv + 1 abs per family).")
    args = parser.parse_args(argv)

    if args.pilot:
        args.per_family_solv = 3
        args.per_family_abs = 1

    # Exclude dev & confirm digests strictly (never open confirm for model calls!)
    dev_roots = C.load_pinned_split("dev")
    conf_roots = C.load_pinned_split("confirm")
    exclude = {r.public_digest() for r in (*dev_roots, *conf_roots)}

    teacher_roots = generate_balanced_procedural(
        seed=args.teacher_seed,
        per_family_solv=args.per_family_solv,
        per_family_abs=args.per_family_abs,
        exclude_digests=exclude,
        split_tag="proc_teacher",
    )
    eval_exclude = exclude | {r.public_digest() for r in teacher_roots}
    eval_roots = generate_balanced_procedural(
        seed=args.eval_seed,
        per_family_solv=args.eval_per_family_solv,
        per_family_abs=args.eval_per_family_abs,
        exclude_digests=eval_exclude,
        split_tag="proc_eval",
    )

    tag = args.tag or ("pilot" if args.pilot else "main")
    t_sha = _save_roots_jsonl(DATA_DIR / f"teacher_roots_{tag}.jsonl", teacher_roots)
    e_sha = _save_roots_jsonl(DATA_DIR / "student_eval_roots.jsonl", eval_roots)

    client = PrimeInferenceClient(CACHE_PATH, max_cost_usd=args.max_cost_usd)
    all_rows: List[Dict[str, Any]] = []
    summary: Dict[str, Any] = {
        "schema": "constellation_interactive_yield/v1",
        "tag": tag,
        "teacher_roots_sha256": t_sha,
        "student_eval_roots_sha256": e_sha,
        "num_teacher_roots": len(teacher_roots),
        "num_student_eval_roots": len(eval_roots),
        "confirm_sealed": True,
        "teachers": {},
    }

    for teacher in args.teachers:
        rows_int: List[Dict[str, Any]] = []
        rows_os1: List[Dict[str, Any]] = []
        rows_bok: List[Dict[str, Any]] = []
        for idx, r in enumerate(teacher_roots):
            ri = run_interactive_root(client, teacher, r, seed=17 + idx)
            ros = run_one_shot_root(client, teacher, r, target_budget_tokens=ri["total_tokens"], seed=17 + idx)
            rows_int.append(ri)
            rows_os1.append(ros["single"])
            rows_bok.append(ros["bok"])
            all_rows.extend([ri, ros["single"], ros["bok"]])
            if (idx + 1) % 10 == 0 or idx + 1 == len(teacher_roots):
                print(
                    f"[{teacher}] {idx+1}/{len(teacher_roots)} "
                    f"int_ok={sum(x['final_exact'] for x in rows_int)} "
                    f"os1_ok={sum(x['final_exact'] for x in rows_os1)} "
                    f"bok_ok={sum(x['final_exact'] for x in rows_bok)} "
                    f"spent=${client.spent_usd:.5f}",
                    flush=True,
                )
        summary["teachers"][teacher] = {
            "model_id": TEACHERS[teacher]["model_id"],
            "interactive": summarize_group(rows_int),
            "one_shot_single": summarize_group(rows_os1),
            "one_shot_bok": summarize_group(rows_bok),
        }

    summary["api_spend_total_usd"] = round(client.spent_usd, 6)
    summary["api_new_calls"] = client.new_calls
    summary["api_cache_hits"] = client.cache_hits

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bank_path = OUT_DIR / f"bank_{tag}.jsonl"
    bank_path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in all_rows), encoding="utf-8")
    (OUT_DIR / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== SUMMARY ({tag}) total_usd=${client.spent_usd:.5f} ===")
    for teacher, td in summary["teachers"].items():
        for arm in ("interactive", "one_shot_single", "one_shot_bok"):
            s = td[arm]
            print(
                f"  {teacher:10s} {arm:15s} | init={s['initial_exact']:2d} resc={s['rescued']:2d} brk={s['broken']:2d} "
                f"final={s['final_exact']:2d}/{s['n_roots']} | uniq/MTok={s['unique_verified_per_mtok']:7.1f} "
                f"(solv={s['unique_solv_per_mtok']:7.1f}) | tok/root={s['mean_tokens_per_root']:6.1f} "
                f"| bs={s['bad_stop']} bg={s['bad_guess']} | ${s['cost_usd']:.5f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
