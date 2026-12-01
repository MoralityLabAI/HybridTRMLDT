"""Stage I: Native Bonsai & Inkling-2-Mini outer-controller rollouts on PG06 (Levels 1-8).

Respects actual tokenizer counts and enforces 12K default / 16K hard context limits for Inkling-2-Mini.
Compares raw prompt vs deterministic ledger packet vs persistent TRM/LDT advisor hints, plus
Ternary-Bonsai-2-2B base vs 1-bit binary_ste LoRA adapter (GGUF).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06 = Path(__file__).resolve().parent
sys.path.insert(0, str(PG06))
from gym import ACTIONS, OUTCOMES, PgBonsai06Env, make_world  # noqa: E402
from models import Pg06Controller  # noqa: E402

HOME = Path.home()
LLAMA_SERVER = Path(os.environ.get("PG06_LLAMA_SERVER", str(HOME / "tools" / "llama-prism-b12178" / "bin" / "llama-server.exe"))).expanduser()
VRAMORAMA = Path(os.environ.get("PG06_VRAMORAMA", str(HOME / "AppData" / "Local" / "Programs" / "vramorama" / "vramorama.exe"))).expanduser()
TOK_BONSAI = Tokenizer.from_file(os.environ.get("PG06_QWEN35_TOK", str(HOME / "models" / "Qwen3.5-4B" / "tokenizer.json")))
TOK_INKY = Tokenizer.from_file(os.environ.get("PG06_INKY_TOK", str(HOME / "Documents" / "Codex" / "inky-tinker" / "inkling-2-mini-config" / "tokenizer.json")))
BONSAI_2B_LORA = PG06 / "runs" / "adapter_training_bonsai2b" / "adapter.gguf"

MODELS = [
    {
        "id": "bonsai-2-2b-base",
        "gguf": HOME / "models" / "ternary-bonsai-2-2b" / "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        "vram": "5G",
        "ctx": 8192,
        "max_in": 8192,
        "tok": TOK_BONSAI,
        "modes": ("raw", "ledger", "trm_advisor", "json_sft"),
    },
    {
        "id": "bonsai-2-2b-lora",
        "gguf": HOME / "models" / "ternary-bonsai-2-2b" / "Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        "lora": BONSAI_2B_LORA,
        "vram": "5G",
        "ctx": 8192,
        "max_in": 8192,
        "tok": TOK_BONSAI,
        "modes": ("json_sft", "trm_advisor"),
    },
    {
        "id": "bonsai-2-4b",
        "gguf": HOME / "models" / "ternary-bonsai-2-4b" / "Ternary-Bonsai-2-4B-PTQ1_0.gguf",
        "vram": "5G",
        "ctx": 8192,
        "max_in": 8192,
        "tok": TOK_BONSAI,
        "modes": ("raw", "ledger", "trm_advisor"),
    },
    {
        "id": "bonsai-8b",
        "gguf": HOME / "models" / "bonsai-8b" / "Bonsai-8B-Q1_0.gguf",
        "vram": "8G",
        "ctx": 8192,
        "max_in": 8192,
        "tok": TOK_BONSAI,
        "modes": ("raw", "ledger", "trm_advisor"),
    },
    {
        "id": "inky-2-mini",
        "gguf": HOME / "models" / "inkling-2-mini" / "Inkling-2-Mini-UD-Q4_K_M.gguf",
        "vram": "15G",
        "ctx": 16384,
        "max_in": 12288,
        "tok": TOK_INKY,
        "modes": ("raw", "ledger", "trm_advisor"),
    },
]


def start_srv(m: dict, port: int, log_p: Path) -> subprocess.Popen:
    if m["id"] == "inky-2-mini":
        inner = [
            "wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--",
            "/opt/squid5080/bin/squid5090", "serve", "/opt/squid5080/model",
            "--host", "127.0.0.1", "--port", str(port), "--ctx", str(m["ctx"]), "--effort", "none",
        ]
    else:
        inner = [
            str(LLAMA_SERVER), "-m", str(m["gguf"]), "--alias", m["id"],
            "--host", "127.0.0.1", "--port", str(port), "-c", str(m["ctx"]), "-np", "1", "-ngl", "99",
            "--reasoning", "off",
        ]
        if m.get("lora"):
            inner.extend(["--lora", str(m["lora"])])
    cmd = [str(VRAMORAMA), "run", "--vram", m["vram"], "--owner", f"pg06-{m['id']}", "--guard-power", "120", "--", *inner]
    return subprocess.Popen(cmd, stdout=open(log_p, "w", encoding="utf-8"), stderr=subprocess.STDOUT)


def wait_ready(url: str, proc: subprocess.Popen, timeout: int = 360) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server died rc={proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/v1/models", timeout=2) as r:
                data = json.loads(r.read().decode("utf-8"))
                return data["data"][0]["id"]
        except Exception:
            time.sleep(1.0)
    raise TimeoutError("server readiness timeout")


def parse_action(text: str) -> int:
    for act_name in reversed(re.findall(r'"action"\s*:\s*"([a-z_]+)"', text)):
        if act_name in ACTIONS:
            return ACTIONS.index(act_name)
    best_pos, best_idx = -1, ACTIONS.index("abstain")
    for i, a in enumerate(ACTIONS):
        p = text.rfind(a)
        if p > best_pos:
            best_pos, best_idx = p, i
    return best_idx


def _json_obs(env: PgBonsai06Env, world: dict, history_short: list[str]) -> str:
    return json.dumps({
        "step": env.s.step,
        "ext_used": env.s.ext_used,
        "ext_budget": world["ext_budget"],
        "comp_used": env.s.comp_used,
        "catalog_size": world["catalog_size"],
        "level": world["level"],
        "last_action": ACTIONS[env.s.last_action],
        "last_outcome": OUTCOMES[env.s.last_outcome],
        "history": history_short[-6:],
    }, separators=(",", ":"))


def run_episode_llm(url: str, api_model: str, model_label: str, tok: Tokenizer, max_in: int, world: dict, mode: str, advisor: Pg06Controller | None) -> dict:
    env = PgBonsai06Env(world)
    h = hm = em = None
    if advisor is not None:
        h, hm, em = advisor.init_state(1)

    history_lines: list[str] = []
    history_short: list[str] = []
    in_tok = out_tok = 0
    preflight_violations = 0
    parse_failures = 0
    msgs_last = []
    ans_last = ""

    while not env.s.done and env.s.step < 24:
        obs_vec = env.obs_vector()
        hint = ""
        if advisor is not None and h is not None:
            with torch.no_grad():
                out = advisor.step_forward(torch.tensor([obs_vec], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                top3 = torch.topk(out["action_logits"][0], 3).indices.tolist()
                hint = f"TRM_LDT top3={[ACTIONS[i] for i in top3]}"

        if mode == "raw":
            sys_p = f"Select next JSON action {{\"action\":\"<name>\"}} from: {', '.join(ACTIONS)}. Output JSON only."
            ctx_str = f"step={env.s.step} last_outcome={OUTCOMES[env.s.last_outcome]}"
        elif mode == "ledger":
            sys_p = f"Select next JSON action {{\"action\":\"<name>\"}} from: {', '.join(ACTIONS)}. Output JSON only."
            ctx_str = f"step={env.s.step} ext={env.s.ext_used}/{world['ext_budget']} outcome={OUTCOMES[env.s.last_outcome]} history={' | '.join(history_lines[-6:])}"
        elif mode == "json_sft":
            sys_p = f"PG-BONSAI-06 epistemic controller. Choose next JSON action from: {', '.join(ACTIONS)}."
            ctx_str = _json_obs(env, world, history_short)
        else:
            sys_p = f"Select next JSON action {{\"action\":\"<name>\"}} from: {', '.join(ACTIONS)}. Output JSON only."
            ctx_str = f"step={env.s.step} ext={env.s.ext_used}/{world['ext_budget']} outcome={OUTCOMES[env.s.last_outcome]} {hint} history={' | '.join(history_lines[-6:])}"

        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": ctx_str}]
        rendered_toks = len(tok.encode(sys_p + "\n" + ctx_str).ids)
        if rendered_toks > max_in or rendered_toks > 16384:
            preflight_violations += 1
            break

        max_toks = 128 if model_label != "inky-2-mini" else 256
        body = json.dumps({"model": api_model, "messages": msgs, "temperature": 0.0, "max_tokens": max_toks}).encode("utf-8")
        try:
            req = urllib.request.Request(f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            resp = json.loads(urllib.request.urlopen(req, timeout=90).read().decode("utf-8"))
            msg = resp["choices"][0]["message"]
            ans = msg.get("content") or msg.get("reasoning_content") or ""
            u = resp.get("usage", {})
            in_tok += int(u.get("prompt_tokens", rendered_toks))
            out_tok += int(u.get("completion_tokens", 0))
            if not re.search(r'"action"\s*:\s*"([a-z_]+)"', ans):
                parse_failures += 1
            act = parse_action(ans)
        except Exception as exc:
            ans = f"ERROR: {exc}"
            parse_failures += 1
            in_tok += rendered_toks
            act = ACTIONS.index("abstain")

        _, rew, _ = env.step(act)
        history_lines.append(f"t{env.s.step}:{ACTIONS[act]}->{OUTCOMES[env.s.last_outcome]}(r={rew:.2f})")
        history_short.append(f"t{env.s.step}:{ACTIONS[act]}->{rew:.2f}")
        msgs_last, ans_last = msgs, ans

    return {
        "root_id": world["root_id"],
        "level": world["level"],
        "catalog_size": world["catalog_size"],
        "model": model_label,
        "api_model": api_model,
        "mode": mode,
        "accepted": env.s.accepted,
        "false_auth": env.s.false_auth,
        "steps": env.s.step,
        "ext_used": env.s.ext_used,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "preflight_violations": preflight_violations,
        "parse_failures": parse_failures,
        "messages": msgs_last + ([{"role": "assistant", "content": ans_last}] if ans_last else []),
    }


def main() -> int:
    out_dir = PG06 / "runs" / "outer_rollouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = PG06 / "runs" / "pg06_campaign" / "checkpoints" / "persistent_trm_ldt_mem_d48.pt"
    advisor = None
    if ckpt.exists():
        advisor = Pg06Controller(d=48, loops=4, persistent=True, use_ldt=True, use_clocks=True, use_episodic_mem=True)
        advisor.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        advisor.eval()

    worlds = [make_world("test_locked", i) for i in range(8)]  # 1 per level 1..8
    all_rows = []
    errors = []
    port = 18193
    url = f"http://127.0.0.1:{port}"

    for m in MODELS:
        if not m["gguf"].exists() or (m.get("lora") and not Path(m["lora"]).exists()):
            errors.append({"model": m["id"], "error": "missing_artifact"})
            continue
        print(f"[outer] starting {m['id']}", flush=True)
        proc = start_srv(m, port, out_dir / f"{m['id']}.log")
        try:
            api_id = wait_ready(url, proc, timeout=360)
            for mode in m["modes"]:
                adv = advisor if mode == "trm_advisor" else None
                rows = [run_episode_llm(url, api_id, m["id"], m["tok"], m["max_in"], w, mode, adv) for w in worlds]
                all_rows.extend(rows)
                acc = sum(r["accepted"] for r in rows)
                fa = sum(r["false_auth"] for r in rows)
                tok = sum(r["total_tokens"] for r in rows)
                print(f"  [{m['id']}] {mode:11s}: {acc}/{len(rows)} fa={fa} tokens={tok}", flush=True)
        except Exception as e:
            print(f"[outer] {m['id']} failed: {e}", flush=True)
            errors.append({"model": m["id"], "error": str(e)})
        finally:
            if m["id"] == "inky-2-mini":
                subprocess.run(["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--", "pkill", "-f", "squid5090"], capture_output=True)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    summary = {}
    for r in all_rows:
        k = f"{r['model']}|{r['mode']}"
        s = summary.setdefault(k, {
            "model": r["model"],
            "mode": r["mode"],
            "n": 0,
            "accepted": 0,
            "false_auth": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "preflight_violations": 0,
            "parse_failures": 0,
        })
        s["n"] += 1
        s["accepted"] += int(r["accepted"])
        s["false_auth"] += int(r["false_auth"])
        s["input_tokens"] += r["input_tokens"]
        s["output_tokens"] += r["output_tokens"]
        s["total_tokens"] += r["total_tokens"]
        s["preflight_violations"] += r["preflight_violations"]
        s["parse_failures"] += r["parse_failures"]

    report = {"summary": list(summary.values()), "errors": errors}
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "receipts.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "messages"} for r in all_rows], indent=2) + "\n", encoding="utf-8")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
