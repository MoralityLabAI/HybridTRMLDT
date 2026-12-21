"""Loopback llama-server.exe client for Voltron 1.4 Mini & Nanbeige 4.1 3B.

Verified runtime notes (llama-server build 13132, commit 756aea708):
  - Voltron 1.4 Mini (`Lfm3ForCausalLM`): use `/v1/chat/completions` with
    `-fa off --no-warmup --jinja --reasoning off` (NO `--seed`, which caused
    stalls on Blackwell WDDM; `-fa on` stalled during prompt processing).
  - Nanbeige 4.1 3B (`LlamaForCausalLM`): use raw `/completion` with
    `--no-jinja --no-warmup` and explicit ChatML tags (`<|im_start|>user...`)
    because `--jinja`'s token-piece matcher hung on its special tokens.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class LLMCallResult:
    model_id: str
    content: str
    reasoning_content: str
    prompt_tokens: int
    completion_tokens: int
    elapsed_ms: float
    finish_reason: str
    error: str = ""


class LlamaServerHandle:
    """Manages a local loopback llama-server.exe process."""

    def __init__(
        self,
        *,
        name: str,
        server_exe: Path,
        model_path: Path,
        port: int,
        ctx_size: int = 4096,
        n_gpu_layers: int = 99,
        threads: int = 10,
        endpoint_mode: str = "chat",
        flash_attn: str = "off",
        reasoning: str = "off",
        log_path: Optional[Path] = None,
    ) -> None:
        self.name = name
        self.server_exe = Path(server_exe)
        self.model_path = Path(model_path)
        self.port = int(port)
        self.ctx_size = int(ctx_size)
        self.n_gpu_layers = int(n_gpu_layers)
        self.threads = int(threads)
        self.endpoint_mode = str(endpoint_mode)
        self.flash_attn = str(flash_attn)
        self.reasoning = str(reasoning)
        self.log_path = log_path
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.proc: Optional[subprocess.Popen[bytes]] = None
        self._log_fh = None

    def start(self, timeout_s: float = 90.0) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        cmd = [
            str(self.server_exe),
            "-m", str(self.model_path),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "-np", "1",
            "--no-warmup",
            "--temp", "0",
        ]
        if self.n_gpu_layers > 0:
            cmd += ["-ngl", str(self.n_gpu_layers)]
        if self.flash_attn != "default":
            cmd += ["-fa", self.flash_attn]
        if self.endpoint_mode == "chat":
            cmd += ["--jinja", "--reasoning", self.reasoning, "--reasoning-format", "deepseek"]
        else:
            cmd += ["--no-jinja"]
        env = os.environ.copy()
        bin_dir = str(self.server_exe.parent)
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
        if self.n_gpu_layers == 0:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
            env["GGML_CUDA_ENABLE"] = "0"
        stdout_target = subprocess.DEVNULL
        stderr_target = subprocess.DEVNULL
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = open(self.log_path, "wb")
            stdout_target = self._log_fh
            stderr_target = self._log_fh
        self.proc = subprocess.Popen(
            cmd,
            cwd=bin_dir,
            env=env,
            stdout=stdout_target,
            stderr=stderr_target,
        )
        deadline = time.time() + timeout_s
        last_err = ""
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} llama-server exited early rc={self.proc.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception as e:
                last_err = str(e)
            time.sleep(0.3)
        self.stop()
        raise TimeoutError(f"{self.name} llama-server failed to become ready in {timeout_s}s: {last_err}")

    def _build_raw_prompt(self, messages: List[Dict[str, str]]) -> str:
        parts: List[str] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if self.reasoning == "off":
            parts.append("<|im_start|>assistant\n<think>\n</think>\n")
        else:
            parts.append("<|im_start|>assistant\n<think>\n")
        return "".join(parts)

    def chat(
        self,
        messages: List[Dict[str, str]],
        *,
        max_tokens: int = 384,
        temperature: float = 0.0,
        seed: int = 17,
        timeout_s: float = 120.0,
    ) -> LLMCallResult:
        if max_tokens < 1:
            return LLMCallResult(self.name, "", "", 0, 0, 0.0, "budget_exhausted", "max_tokens<=0")
        t0 = time.perf_counter()
        if self.endpoint_mode == "completion":
            payload = {
                "prompt": self._build_raw_prompt(messages),
                "n_predict": int(max_tokens),
                "temperature": float(temperature),
                "top_p": 1.0,
                "cache_prompt": False,
                "stop": ["<|im_end|>", "</s>"],
                "stream": False,
            }
            req = urllib.request.Request(
                f"{self.base_url}/completion",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_s) as r:
                    raw = json.loads(r.read().decode("utf-8"))
            except Exception as e:
                return LLMCallResult(self.name, "", "", 0, 0, (time.perf_counter() - t0) * 1000.0, "error", str(e))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            content = str(raw.get("content") or "")
            is_stop = bool(
                raw.get("stopped_eos")
                or raw.get("stopped_word")
                or raw.get("stop_type") in ("eos", "word")
            )
            return LLMCallResult(
                model_id=self.name,
                content=content,
                reasoning_content="",
                prompt_tokens=int(raw.get("tokens_evaluated") or 0),
                completion_tokens=int(raw.get("tokens_predicted") or 0),
                elapsed_ms=dt_ms,
                finish_reason="stop" if is_stop else "length",
            )

        payload = {
            "model": self.name,
            "messages": messages,
            "temperature": float(temperature),
            "top_p": 1.0,
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                raw = json.loads(r.read().decode("utf-8"))
        except Exception as e:
            return LLMCallResult(self.name, "", "", 0, 0, (time.perf_counter() - t0) * 1000.0, "error", str(e))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        usage = raw.get("usage") or {}
        return LLMCallResult(
            model_id=self.name,
            content=str(msg.get("content") or ""),
            reasoning_content=str(msg.get("reasoning_content") or ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            elapsed_ms=dt_ms,
            finish_reason=str(choice.get("finish_reason") or ""),
        )

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        self.proc = None
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None
