"""Stage I: Native Bonsai & Inkling-2-Mini outer-controller rollouts on PG06 (Levels 1-8).

Respects actual tokenizer counts and enforces 12K default / 16K hard context limits for Inkling-2-Mini.
Compares raw prompt vs deterministic ledger packet vs persistent TRM/LDT advisor hints.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import torch
from tokenizers import Tokenizer

PG06 = Path(__file__).resolve().parent
sys.path.insert(0, str(PG06))
from gym import ACTIONS, PgBonsai06Env, make_world  # noqa: E402
from models import Pg06Controller  # noqa: E402

LLAMA_SERVER = Path(r"C:\Users\patri\tools\llama-prism-b12178\bin\llama-server.exe")
VRAMORAMA = Path(r"C:\Users\patri\AppData\Local\Programs\vramorama\vramorama.exe")
TOK_BONSAI = Tokenizer.from_file(r"C:\Users\patri\models\Qwen3.5-4B\tokenizer.json")
TOK_INKY = Tokenizer.from_file(r"C:\Users\patri\Documents\Codex\inky-tinker\inkling-2-mini-config\tokenizer.json")

MODELS = [
    {"id": "bonsai-2-4b", "gguf": Path(r"C:\Users\patri\models\ternary-bonsai-2-4b\Ternary-Bonsai-2-4B-PTQ1_0.gguf"), "vram": "5G", "ctx": 8192, "max_in": 8192, "tok": TOK_BONSAI},
    {"id": "bonsai-8b", "gguf": Path(r"C:\Users\patri\models\bonsai-8b\Bonsai-8B-Q1_0.gguf"), "vram": "6G", "ctx": 8192, "max_in": 8192, "tok": TOK_BONSAI},
    {"id": "inky-2-mini", "gguf": Path(r"C:\Users\patri\models\inkling-2-mini\Inkling-2-Mini-UD-Q4_K_M.gguf"), "vram": "15G", "ctx": 16384, "max_in": 12288, "tok": TOK_INKY},
]


def start_srv(m: dict, port: int, log_p: Path) -> subprocess.Popen:
    if m["id"] == "inky-2-mini":
        inner = ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--",
                 "/opt/squid5080/bin/squid5090", "serve", "/opt/squid5080/model", "--host", "127.0.0.1", "--port", str(port)]
    else:
        inner = [str(LLAMA_SERVER), "-m", str(m["gguf"]), "--alias", m["id"], "--host", "127.0.0.1",
                 "--port", str(port), "-c", str(m["ctx"]), "-np", "1", "-ngl", "99"]
    cmd = [str(VRAMORAMA), "run", "--vram", m["vram"], "--owner", f"pg06-{m['id']}", "--", *inner]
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
    m = re.search(r'"action"\s*:\s*"([a-z_]+)"', text)
    if m and m.group(1) in ACTIONS:
        return ACTIONS.index(m.group(1))
    for i, a in enumerate(ACTIONS):
        if a in text:
            return i
    return ACTIONS.index("abstain")


def run_episode_llm(url: str, api_model: str, tok: Tokenizer, max_in: int, world: dict, mode: str, advisor: Pg06Controller | None) -> dict:
    env = PgBonsai06Env(world)
    h = hm = em = None
    if advisor is not None:
        h, hm, em = advisor.init_state(1)

    history_lines: list[str] = []
    in_tok = out_tok = 0
    preflight_violations = 0
    msgs_last = []
    ans_last = ""

    while not env.s.done and env.s.step < 18:
        obs_vec = env.obs_vector()
        hint = ""
        if advisor is not None and h is not None:
            with torch.no_grad():
                out = advisor.step_forward(torch.tensor([obs_vec], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                top3 = torch.topk(out["action_logits"][0], 3).indices.tolist()
                hint = f"TRM_LDT top3={[ACTIONS[i] for i in top3]}"

        if mode == "raw":
            ctx_str = f"step={env.s.step} last_outcome={obs_vec[10:20]}"
        elif mode == "ledger":
            ctx_str = f"step={env.s.step} ext={env.s.ext_used}/{world['ext_budget']} history={' | '.join(history_lines[-6:])}"
        else:
            ctx_str = f"step={env.s.step} ext={env.s.ext_used}/{world['ext_budget']} {hint} history={' | '.join(history_lines[-6:])}"

        sys_p = f"Select next JSON action {{\"action\": \"<name>\"}} from: {', '.join(ACTIONS)}. Output JSON only."
        msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": ctx_str}]
        rendered_toks = len(tok.encode(sys_p + "\n" + ctx_str).ids)
        if rendered_toks > max_in or rendered_toks > 16384:
            preflight_violations += 1
            break

        max_toks = 128 if api_model != "inkling-2-mini" else 768
        body = json.dumps({"model": api_model, "messages": msgs, "temperature": 0.0, "max_tokens": max_toks}).encode("utf-8")
        req = urllib.request.Request(f"{url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
        resp = json.loads(urllib.request.urlopen(req, timeout=90).read().decode("utf-8"))
        msg = resp["choices"][0]["message"]
        ans = msg.get("content") or msg.get("reasoning_content") or ""
        u = resp.get("usage", {})
        in_tok += int(u.get("prompt_tokens", rendered_toks))
        out_tok += int(u.get("completion_tokens", 0))
        act = parse_action(ans)
        _, rew, _ = env.step(act)
        history_lines.append(f"t{env.s.step}:{ACTIONS[act]}->r={rew:.2f}")
        msgs_last, ans_last = msgs, ans

    return {
        "root_id": world["root_id"],
        "level": world["level"],
        "model": api_model,
        "mode": mode,
        "accepted": env.s.accepted,
        "false_auth": env.s.false_auth,
        "steps": env.s.step,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "total_tokens": in_tok + out_tok,
        "preflight_violations": preflight_violations,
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
    port = 18193
    url = f"http://127.0.0.1:{port}"

    for m in MODELS:
        if not m["gguf"].exists():
            continue
        print(f"[outer] starting {m['id']}", flush=True)
        proc = start_srv(m, port, out_dir / f"{m['id']}.log")
        try:
            api_id = wait_ready(url, proc, timeout=360)
            for mode in ("raw", "ledger", "trm_advisor"):
                adv = advisor if mode == "trm_advisor" else None
                rows = [run_episode_llm(url, api_id, m["tok"], m["max_in"], w, mode, adv) for w in worlds]
                all_rows.extend(rows)
                acc = sum(r["accepted"] for r in rows)
                fa = sum(r["false_auth"] for r in rows)
                tok = sum(r["total_tokens"] for r in rows)
                print(f"  [{m['id']}] {mode:11s}: {acc}/{len(rows)} fa={fa} tokens={tok}", flush=True)
        except Exception as e:
            print(f"[outer] {m['id']} failed: {e}", flush=True)
        finally:
            if m["id"] == "inky-2-mini":
                subprocess.run(["wsl.exe", "-u", "root", "--", "pkill", "-f", "squid5090"], capture_output=True)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            time.sleep(2)

    summary = {}
    for r in all_rows:
        k = f"{r['model']}|{r['mode']}"
        s = summary.setdefault(k, {"model": r["model"], "mode": r["mode"], "n": 0, "accepted": 0, "false_auth": 0, "total_tokens": 0, "preflight_violations": 0})
        s["n"] += 1
        s["accepted"] += int(r["accepted"])
        s["false_auth"] += int(r["false_auth"])
        s["total_tokens"] += r["total_tokens"]
        s["preflight_violations"] += r["preflight_violations"]

    (out_dir / "summary.json").write_text(json.dumps(list(summary.values()), indent=2) + "\n", encoding="utf-8")
    (out_dir / "receipts.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "messages"} for r in all_rows], indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
