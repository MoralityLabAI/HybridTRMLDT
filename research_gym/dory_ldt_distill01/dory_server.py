"""Localhost-only OpenAI /v1/chat/completions adapter over the pinned local Dory llama.cpp runtime.

Wraps the existing local Dory-compatible llama.cpp native runner
(brianchmielNV/llama.cpp@98a74c97ea09ac72f6ceda1559808fc0a2f447ce) with strict
localhost binding, verbatim startup log capture, native Dory ChatML rendering,
and optional thermal pacing between requests.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from uuid import uuid4

PINNED_REVISION = "98a74c97ea09ac72f6ceda1559808fc0a2f447ce"
DEFAULT_SCRATCH = f"/var/tmp/codex-dory-q4-1000-{PINNED_REVISION}"
DEFAULT_RUNNER = f"{DEFAULT_SCRATCH}/build-q8-context/bin/dory_q8_context"
DEFAULT_WSL_MODEL = f"{DEFAULT_SCRATCH}/storyworld/sprite-dory-Q4_K_M.gguf"
EXPECTED_TEMPLATE_SHA256 = "82753bef5cedc4932c1ed509b5c9a12be680fd86d1adb65bc3f7398d11c8eebc"
MODEL_ALIAS = "dory"


def default_gpu_layers(loops: int) -> int:
    """Full Dory layer count for native loop depth L: 16 input + 40*L recurrent + 16 output + 1 head."""
    if loops not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported Dory loop count: {loops}")
    return 33 + 40 * loops


def query_gpu_telemetry() -> dict[str, float] | None:
    """Sample nvidia-smi memory, temperature, utilization, and power draw."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0",
                "--query-gpu=memory.used,memory.free,memory.total,temperature.gpu,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=8,
        ).strip()
        used, free, total, temp, util, power = [float(x.strip()) for x in out.split(",")]
        return {
            "gpu_used_mib": used,
            "gpu_free_mib": free,
            "gpu_total_mib": total,
            "temp_c": temp,
            "gpu_util_pct": util,
            "power_w": power,
        }
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def render_chatml(messages: list[dict[str, Any]], *, reasoning: str = "off") -> str:
    """Render messages using Dory's exact native ChatML template."""
    if reasoning not in ("off", "on", "efficient"):
        raise ValueError(f"Invalid reasoning mode: {reasoning}")
    if not messages:
        raise ValueError("Empty messages list")
    system_msg = ""
    loop_msgs = list(messages)
    if loop_msgs[0].get("role") == "system":
        system_msg = str(loop_msgs[0].get("content") or "")
        loop_msgs = loop_msgs[1:]
    last_user_idx = max((i for i, m in enumerate(loop_msgs) if m.get("role") == "user"), default=-1)
    parts = [f"<|im_start|>system\n{system_msg}<|im_end|>\n"]
    for idx, msg in enumerate(loop_msgs):
        role = msg.get("role")
        content = str(msg.get("content") or "")
        if role not in ("user", "assistant", "system"):
            raise ValueError(f"Unsupported role: {role!r}")
        escaped = content.replace("<|im_start|>", "[im_start]").replace("<|im_end|>", "[im_end]")
        if role == "assistant":
            if "<think>" not in escaped and "</think>" not in escaped:
                escaped = "<think></think>" + escaped
            parts.append(f"<|im_start|>assistant\n{escaped.strip()}<|im_end|>\n")
        elif role == "user":
            suffix = "\n\n{reasoning effort: efficient}" if (reasoning == "efficient" and idx == last_user_idx) else ""
            parts.append(f"<|im_start|>user\n{escaped}{suffix}<|im_end|>\n")
        else:
            parts.append(f"<|im_start|>{role}\n{escaped}<|im_end|>\n")
    if reasoning in ("on", "efficient"):
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think></think>")
    return "".join(parts)


def split_reasoning(raw_completion: str, *, reasoning: str) -> tuple[str, str | None]:
    """Split <think>...</think> reasoning from final content when reasoning is enabled."""
    if reasoning == "off":
        text = raw_completion.strip()
        if text.startswith("<think>") and "</think>" in text:
            pre, post = text.split("</think>", 1)
            return post.strip(), pre[len("<think>") :].strip()
        return text, None
    if "</think>" in raw_completion:
        thought, content = raw_completion.split("</think>", 1)
        return content.strip(), thought.strip()
    return "", raw_completion.strip()


def parse_startup_log(log_text: str) -> dict[str, Any]:
    """Extract verified offload, KV cache, loop override, and memory buffer metrics from llama.cpp stderr."""
    clean = log_text.replace("\x00", "")
    offload = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", clean)
    model_cuda = re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s*MiB", clean)
    model_cpu = re.search(r"CPU_Mapped model buffer size\s*=\s*([\d.]+)\s*MiB", clean)
    kv_cuda = [float(x) for x in re.findall(r"CUDA0 KV buffer size\s*=\s*([\d.]+)\s*MiB", clean)]
    compute_cuda = re.search(r"sched_reserve:\s+CUDA0 compute buffer size\s*=\s*([\d.]+)\s*MiB", clean)
    n_ctx = re.search(r"llama_context:\s+n_ctx\s*=\s*(\d+)", clean)
    flash = re.search(r"llama_context:\s+flash_attn\s*=\s*(\S+)", clean)
    loops_override = re.search(r"Using metadata override\s*\(\s*int\)\s*'dory\.num_loops'\s*=\s*(\d+)", clean)
    kv_mode = re.search(r"dory\.recurrent_kv_cache_mode\s+str\s*=\s*(\S+)", clean)
    return {
        "offloaded_layers": int(offload.group(1)) if offload else None,
        "total_layers": int(offload.group(2)) if offload else None,
        "cuda_model_mib": float(model_cuda.group(1)) if model_cuda else None,
        "cpu_mapped_mib": float(model_cpu.group(1)) if model_cpu else None,
        "cuda_kv_mib": round(sum(kv_cuda), 3) if kv_cuda else None,
        "cuda_kv_buffers_mib": kv_cuda,
        "cuda_compute_mib": float(compute_cuda.group(1)) if compute_cuda else None,
        "n_ctx": int(n_ctx.group(1)) if n_ctx else None,
        "flash_attn": flash.group(1) if flash else None,
        "loops_override": int(loops_override.group(1)) if loops_override else None,
        "recurrent_kv_cache_mode": kv_mode.group(1) if kv_mode else None,
    }


class NativeDoryWorker:
    """Manages one pinned native Dory llama.cpp worker process via stdin/stdout JSONL RPC."""

    def __init__(
        self,
        *,
        loops: int,
        ctx_size: int = 1024,
        gpu_layers: int | None = None,
        reasoning: str = "off",
        system_prompt: str = "",
        runner_path: str = DEFAULT_RUNNER,
        wsl_model_path: str = DEFAULT_WSL_MODEL,
        scratch_dir: str = DEFAULT_SCRATCH,
        server_log: Path | None = None,
        use_wsl: bool | None = None,
        allow_cuda_graphs: bool = False,
        thermal_pause_c: float = 89.0,
        thermal_resume_c: float = 85.0,
        thermal_max_wait_s: float = 15.0,
    ) -> None:
        self.loops = loops
        self.ctx_size = ctx_size
        self.gpu_layers = default_gpu_layers(loops) if gpu_layers is None else gpu_layers
        self.reasoning = reasoning
        self.system_prompt = system_prompt
        self.runner_path = runner_path
        self.wsl_model_path = wsl_model_path
        self.scratch_dir = scratch_dir
        self.server_log = server_log
        self.use_wsl = (sys.platform == "win32") if use_wsl is None else use_wsl
        self.allow_cuda_graphs = allow_cuda_graphs
        self.thermal_pause_c = thermal_pause_c
        self.thermal_resume_c = thermal_resume_c
        self.thermal_max_wait_s = thermal_max_wait_s
        self.lock = threading.Lock()
        self.proc: subprocess.Popen[str] | None = None
        self.log_file = None
        self.model_info: dict[str, Any] = {}
        self.stats = {
            "requests": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_inference_s": 0.0,
            "thermal_pauses": 0,
            "thermal_pause_s": 0.0,
            "peak_gpu_used_mib": 0.0,
            "peak_temp_c": 0.0,
        }

    def start(self) -> dict[str, Any]:
        env_pairs = [
            f"LD_LIBRARY_PATH={self.scratch_dir}/cuda/lib:/usr/lib/wsl/lib",
            "OMP_NUM_THREADS=1",
            "MKL_NUM_THREADS=1",
            "OPENBLAS_NUM_THREADS=1",
        ]
        if not self.allow_cuda_graphs:
            env_pairs.append("GGML_CUDA_DISABLE_GRAPHS=1")
        worker_cmd = [
            self.runner_path,
            self.wsl_model_path,
            str(self.loops),
            str(self.gpu_layers),
            "-",
            str(self.ctx_size),
        ]
        if self.use_wsl:
            cmd = ["wsl", "--exec", "env", *env_pairs, *worker_cmd]
            env = None
        else:
            cmd = worker_cmd
            env = dict(os.environ)
            for pair in env_pairs:
                k, v = pair.split("=", 1)
                env[k] = v
        if self.server_log is not None:
            self.server_log.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = self.server_log.open("wb")
            stderr_target = self.log_file
        else:
            stderr_target = subprocess.DEVNULL
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=stderr_target,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )
        info = self._rpc({"op": "model_info"})
        if info.get("loops") != self.loops or info.get("context_limit") != self.ctx_size:
            raise RuntimeError(f"Native Dory identity mismatch: {info}")
        tmpl_sha = hashlib.sha256(info["template"].encode("utf-8")).hexdigest()
        self.model_info = {
            "loops": info["loops"],
            "context_limit": info["context_limit"],
            "batch_limit": info["batch_limit"],
            "template_sha256": tmpl_sha,
            "template_matches_pinned": tmpl_sha == EXPECTED_TEMPLATE_SHA256,
            "gpu_layers": self.gpu_layers,
            "reasoning": self.reasoning,
            "system_prompt": self.system_prompt,
            "system_prompt_sha256": hashlib.sha256(self.system_prompt.encode("utf-8")).hexdigest() if self.system_prompt else None,
            "runtime_revision": PINNED_REVISION,
        }
        if self.log_file is not None:
            self.log_file.flush()
        telem = query_gpu_telemetry()
        if telem:
            self.stats["peak_gpu_used_mib"] = max(self.stats["peak_gpu_used_mib"], telem["gpu_used_mib"])
            self.stats["peak_temp_c"] = max(self.stats["peak_temp_c"], telem["temp_c"])
            self.model_info["startup_telemetry"] = telem
        return self.model_info

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("Native worker is not running")
        self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            code = self.proc.poll()
            raise RuntimeError(f"Native Dory worker exited unexpectedly (code={code})")
        resp = json.loads(line)
        if "error" in resp:
            raise RuntimeError(str(resp["error"]))
        return resp

    def _thermal_pace(self) -> None:
        if self.thermal_pause_c <= 0:
            return
        telem = query_gpu_telemetry()
        if not telem:
            return
        self.stats["peak_gpu_used_mib"] = max(self.stats["peak_gpu_used_mib"], telem["gpu_used_mib"])
        self.stats["peak_temp_c"] = max(self.stats["peak_temp_c"], telem["temp_c"])
        if telem["temp_c"] < self.thermal_pause_c:
            return
        self.stats["thermal_pauses"] += 1
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.thermal_max_wait_s:
            time.sleep(2.0)
            telem = query_gpu_telemetry()
            if not telem or telem["temp_c"] <= self.thermal_resume_c:
                break
        self.stats["thermal_pause_s"] += time.monotonic() - t0

    def chat_completion(self, payload: dict[str, Any]) -> dict[str, Any]:
        model = payload.get("model")
        if model != MODEL_ALIAS:
            raise ValueError(f"Unknown model {model!r}; expected {MODEL_ALIAS!r}")
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Missing messages")
        if self.system_prompt and messages[0].get("role") != "system":
            messages = [{"role": "system", "content": self.system_prompt}] + list(messages)
        max_tokens = int(payload.get("max_tokens", 256))
        if max_tokens < 1 or max_tokens >= self.ctx_size:
            raise ValueError(f"Invalid max_tokens={max_tokens} for ctx_size={self.ctx_size}")
        rendered = render_chatml(messages, reasoning=self.reasoning)
        req_id = uuid4().hex
        with self.lock:
            self._thermal_pace()
            t0 = time.monotonic()
            native = self._rpc({"id": req_id, "rendered": rendered, "generate": max_tokens})
            elapsed = max(time.monotonic() - t0, 1e-6)
            telem = query_gpu_telemetry()
            if telem:
                self.stats["peak_gpu_used_mib"] = max(self.stats["peak_gpu_used_mib"], telem["gpu_used_mib"])
                self.stats["peak_temp_c"] = max(self.stats["peak_temp_c"], telem["temp_c"])
        if native.get("id") != req_id or native.get("loops") != self.loops:
            raise RuntimeError("Native Dory completion failed identity verification")
        prompt_ids = native.get("prompt_ids", [])
        gen_ids = native.get("generated_ids", [])
        raw_text = native.get("completion", "")
        content, reasoning_content = split_reasoning(raw_text, reasoning=self.reasoning)
        finish_reason = "length" if len(gen_ids) >= max_tokens else "stop"
        self.stats["requests"] += 1
        self.stats["prompt_tokens"] += len(prompt_ids)
        self.stats["completion_tokens"] += len(gen_ids)
        self.stats["total_inference_s"] += elapsed
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if reasoning_content is not None:
            msg["reasoning_content"] = reasoning_content
        return {
            "id": f"chatcmpl-{req_id[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": MODEL_ALIAS,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "total_tokens": len(prompt_ids) + len(gen_ids),
            },
            "timings": {
                "prompt_n": len(prompt_ids),
                "predicted_n": len(gen_ids),
                "total_ms": round(elapsed * 1000.0, 2),
                "predicted_per_second": round(len(gen_ids) / elapsed, 3),
                "loops": self.loops,
                "gpu_used_mib": telem["gpu_used_mib"] if telem else None,
                "temp_c": telem["temp_c"] if telem else None,
            },
        }

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
            except OSError:
                pass
            self.proc = None
        if self.log_file is not None:
            try:
                self.log_file.flush()
                self.log_file.close()
            except OSError:
                pass
            self.log_file = None


def build_http_server(host: str, port: int, worker: NativeDoryWorker) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Server is strictly localhost-only")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _send_json(self, obj: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.rstrip("/")
            if path == "/health":
                self._send_json({"status": "ok", "model_info": worker.model_info, "stats": worker.stats})
            elif path == "/v1/models":
                self._send_json({"object": "list", "data": [{"id": MODEL_ALIAS, "object": "model"}]})
            else:
                self._send_json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json({"error": "not found"}, 404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 2 * 1024 * 1024:
                    raise ValueError("Invalid request body length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                self._send_json(worker.chat_completion(payload), 200)
            except Exception as exc:
                self._send_json({"error": {"message": str(exc), "type": type(exc).__name__}}, 500)

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--loops", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--ctx-size", type=int, default=1024)
    p.add_argument("--gpu-layers", type=int, default=None)
    p.add_argument("--reasoning", choices=("off", "on", "efficient"), default="off")
    p.add_argument("--system-prompt", default="")
    p.add_argument("--server-log", type=Path, required=True)
    p.add_argument("--runner", default=DEFAULT_RUNNER)
    p.add_argument("--wsl-model", default=DEFAULT_WSL_MODEL)
    p.add_argument("--thermal-pause-c", type=float, default=89.0)
    p.add_argument("--thermal-resume-c", type=float, default=85.0)
    p.add_argument("--thermal-max-wait-s", type=float, default=15.0)
    p.add_argument("--ready-file", type=Path, default=None)
    p.add_argument("--benchmark-only", action="store_true")
    p.add_argument("--benchmark-out", type=Path, default=None)
    a = p.parse_args()

    pre = query_gpu_telemetry()
    worker = NativeDoryWorker(
        loops=a.loops,
        ctx_size=a.ctx_size,
        gpu_layers=a.gpu_layers,
        reasoning=a.reasoning,
        system_prompt=a.system_prompt,
        runner_path=a.runner,
        wsl_model_path=a.wsl_model,
        server_log=a.server_log,
        thermal_pause_c=a.thermal_pause_c,
        thermal_resume_c=a.thermal_resume_c,
        thermal_max_wait_s=a.thermal_max_wait_s,
    )
    t_start = time.monotonic()
    try:
        info = worker.start()
        load_s = time.monotonic() - t_start
        post = query_gpu_telemetry()
        parsed_log = parse_startup_log(a.server_log.read_text(encoding="utf-8", errors="replace"))
        if a.benchmark_only:
            smoke_prompt = (
                "Rule: table indexed from 0: [3, 5, 1, 8, 2, 7, 0, 9, 4, 6, 10]. "
                "Start s=0. Apply rule exactly 2 times. Return only JSON with keys states "
                "(integer list after each step, excluding start) and answer (final integer)."
            )
            resp = worker.chat_completion(
                {"model": MODEL_ALIAS, "messages": [{"role": "user", "content": smoke_prompt}], "max_tokens": 128}
            )
            after_gen = query_gpu_telemetry()
            report = {
                "loops": a.loops,
                "ctx_size": a.ctx_size,
                "gpu_layers": worker.gpu_layers,
                "reasoning": a.reasoning,
                "load_seconds": round(load_s, 3),
                "pre_telemetry": pre,
                "post_load_telemetry": post,
                "post_gen_telemetry": after_gen,
                "model_info": info,
                "parsed_startup_log": parsed_log,
                "smoke_response": resp,
                "stats": worker.stats,
            }
            if a.benchmark_out:
                a.benchmark_out.parent.mkdir(parents=True, exist_ok=True)
                a.benchmark_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(report, indent=2), flush=True)
            return 0
        server = build_http_server(a.host, a.port, worker)
        if a.ready_file is not None:
            a.ready_file.parent.mkdir(parents=True, exist_ok=True)
            a.ready_file.write_text(
                json.dumps(
                    {
                        "host": a.host,
                        "port": a.port,
                        "load_seconds": round(load_s, 3),
                        "model_info": info,
                        "parsed_startup_log": parsed_log,
                        "pre_telemetry": pre,
                        "post_load_telemetry": post,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        print(
            json.dumps({"event": "ready", "url": f"http://{a.host}:{a.port}", "loops": a.loops, "load_s": round(load_s, 3)}),
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        worker.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
