"""Bonsai 2.5 27B tokenizer loader and exact rendered-prompt token preflight.

Supports three exactness tiers, always explicitly labeled in receipts:
1. ``server:/apply-template+/tokenize`` — exact live llama-server chat template
   + tool schema + token ID count (required for GPU context-safety preflight).
2. ``gguf:exact_bpe`` — fast Rust-backed ``tokenizers.Tokenizer`` reconstructed
   directly from the GGUF file's embedded ``tokenizer.ggml.tokens`` and
   ``tokenizer.ggml.merges`` (verified against ``llama-server /tokenize``).
3. ``hf:qwen3`` or ``approx:regex_bpe`` — fallback for offline CI environments
   where the 6 GB GGUF weights are not present (never mislabeled as exact Bonsai).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_BONSAI_GGUF = Path(
    os.environ.get(
        "POCKETTL0N_BONSAI_GGUF",
        str(Path.home() / "models" / "ternary-bonsai-2.5-27b" / "Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"),
    )
)
DEFAULT_QWEN3_TOK_JSON = Path(
    os.environ.get(
        "POCKETTL0N_FALLBACK_TOKENIZER_JSON",
        str(Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-4B" / "snapshots" / "1cfa9a7208912126459214e8b04321603b3df60c" / "tokenizer.json"),
    )
)

# GGUF metadata value type constants
_GGUF_TYPE_UINT8 = 0
_GGUF_TYPE_INT8 = 1
_GGUF_TYPE_UINT16 = 2
_GGUF_TYPE_INT16 = 3
_GGUF_TYPE_UINT32 = 4
_GGUF_TYPE_INT32 = 5
_GGUF_TYPE_FLOAT32 = 6
_GGUF_TYPE_BOOL = 7
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9
_GGUF_TYPE_UINT64 = 10
_GGUF_TYPE_INT64 = 11
_GGUF_TYPE_FLOAT64 = 12

_SCALAR_FMTS = {
    _GGUF_TYPE_UINT8: "<B",
    _GGUF_TYPE_INT8: "<b",
    _GGUF_TYPE_UINT16: "<H",
    _GGUF_TYPE_INT16: "<h",
    _GGUF_TYPE_UINT32: "<I",
    _GGUF_TYPE_INT32: "<i",
    _GGUF_TYPE_FLOAT32: "<f",
    _GGUF_TYPE_BOOL: "<?",
    _GGUF_TYPE_UINT64: "<Q",
    _GGUF_TYPE_INT64: "<q",
    _GGUF_TYPE_FLOAT64: "<d",
}

_APPROX_TOK_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]{1,3}| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)


def _read_gguf_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", errors="replace")


def _skip_or_read_gguf_val(f, vtype: int, keep: bool) -> Any:
    if vtype == _GGUF_TYPE_STRING:
        (n,) = struct.unpack("<Q", f.read(8))
        if keep:
            return f.read(n).decode("utf-8", errors="replace")
        f.seek(n, os.SEEK_CUR)
        return None
    if vtype in _SCALAR_FMTS:
        fmt = _SCALAR_FMTS[vtype]
        sz = struct.calcsize(fmt)
        if keep:
            return struct.unpack(fmt, f.read(sz))[0]
        f.seek(sz, os.SEEK_CUR)
        return None
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", f.read(12))
        if keep:
            if elem_type in _SCALAR_FMTS:
                fmt = _SCALAR_FMTS[elem_type]
                sz = struct.calcsize(fmt)
                raw = f.read(sz * count)
                return list(struct.unpack("<" + fmt[1:] * count, raw))
            return [_skip_or_read_gguf_val(f, elem_type, True) for _ in range(count)]
        if elem_type in _SCALAR_FMTS:
            f.seek(struct.calcsize(_SCALAR_FMTS[elem_type]) * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_or_read_gguf_val(f, elem_type, False)
        return None
    raise ValueError(f"unsupported GGUF metadata type {vtype}")


def read_gguf_metadata(
    gguf_path: str | Path,
    keep_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Read selected metadata keys from a GGUF v2/v3 header without loading tensors."""
    meta: dict[str, Any] = {}
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"not a GGUF file: {gguf_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        meta["_gguf_version"] = version
        meta["_tensor_count"] = tensor_count
        meta["_kv_count"] = kv_count
        for _ in range(kv_count):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            want = keep_keys is None or key in keep_keys
            val = _skip_or_read_gguf_val(f, vtype, want)
            if want:
                meta[key] = val
    return meta


def build_tokenizer_from_gguf(gguf_path: str | Path):
    """Reconstruct a fast Rust ``tokenizers.Tokenizer`` directly from GGUF vocab+merges."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    keys = {
        "general.architecture",
        "general.name",
        "tokenizer.ggml.model",
        "tokenizer.ggml.pre",
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.chat_template",
    }
    meta = read_gguf_metadata(gguf_path, keep_keys=keys)
    tokens: list[str] = meta["tokenizer.ggml.tokens"]
    raw_merges: list[str] = meta.get("tokenizer.ggml.merges", [])
    token_types: list[int] = meta.get("tokenizer.ggml.token_type", [])

    vocab = {tok: idx for idx, tok in enumerate(tokens)}
    merges: list[tuple[str, str]] = []
    for m in raw_merges:
        parts = m.split(" ")
        if len(parts) == 2:
            merges.append((parts[0], parts[1]))

    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, byte_fallback=False))
    # Qwen2/3/3.5/3.8 GPT-2 byte-level BPE pre-tokenizer pattern
    qwen_pattern = (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|"
        r" ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    from tokenizers import Regex

    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(
                pattern=Regex(qwen_pattern), behavior="isolated", invert=False
            ),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    tok.decoder = decoders.ByteLevel()

    special_tokens = []
    for idx, ttype in enumerate(token_types):
        # GGUF LLAMA_TOKEN_TYPE_CONTROL = 3, USER_DEFINED = 4
        if ttype in (3, 4) and idx < len(tokens):
            special_tokens.append(tokens[idx])
    if special_tokens:
        tok.add_special_tokens(special_tokens)

    info = {
        "architecture": meta.get("general.architecture", ""),
        "name": meta.get("general.name", ""),
        "model_type": meta.get("tokenizer.ggml.model", ""),
        "pre": meta.get("tokenizer.ggml.pre", ""),
        "vocab_size": len(tokens),
        "merges_count": len(merges),
        "has_chat_template": bool(meta.get("tokenizer.chat_template")),
    }
    return tok, info


@dataclass
class TokenCounter:
    """Fast local tokenizer with explicit provenance & exactness label."""

    tokenizer_id: str
    exact_bonsai: bool
    vocab_size: int
    _hf_tok: Any = None
    _count_cache: dict[str, int] | None = None

    def count(self, text: str) -> int:
        if not text:
            return 0
        cache = self._count_cache
        if cache is None:
            cache = {}
            self._count_cache = cache
        key = text if len(text) <= 4096 else hashlib.sha256(text.encode("utf-8")).hexdigest()
        hit = cache.get(key)
        if hit is not None:
            return hit
        if self._hf_tok is not None:
            val = len(self._hf_tok.encode(text, add_special_tokens=False).ids)
        else:
            val = len(_APPROX_TOK_RE.findall(text))
        if len(cache) >= 16384:
            cache.clear()
        cache[key] = val
        return val

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        if self._hf_tok is not None:
            return list(self._hf_tok.encode(text, add_special_tokens=False).ids)
        return [
            int(hashlib.blake2b(t.encode("utf-8"), digest_size=4).hexdigest(), 16)
            for t in _APPROX_TOK_RE.findall(text)
        ]

    def count_batch(self, texts: list[str]) -> list[int]:
        if not texts:
            return []
        if self._hf_tok is not None:
            encs = self._hf_tok.encode_batch(texts, add_special_tokens=False)
            return [len(e.ids) for e in encs]
        return [len(_APPROX_TOK_RE.findall(t)) if t else 0 for t in texts]

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        if self._hf_tok is not None:
            enc = self._hf_tok.encode(text, add_special_tokens=False)
            if len(enc.ids) <= max_tokens:
                return text
            return self._hf_tok.decode(enc.ids[:max_tokens], skip_special_tokens=False)
        toks = _APPROX_TOK_RE.findall(text)
        if len(toks) <= max_tokens:
            return text
        return "".join(toks[:max_tokens])


def load_bonsai_tokenizer(
    gguf_path: str | Path | None = None,
    cache_json: str | Path | None = None,
    allow_fallback: bool = True,
) -> TokenCounter:
    """Load the exact Bonsai 2.5 27B tokenizer from GGUF (with optional JSON cache)."""
    if cache_json and Path(cache_json).is_file():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(cache_json))
            return TokenCounter(
                tokenizer_id=f"gguf_cached:{Path(cache_json).name}",
                exact_bonsai=True,
                vocab_size=tok.get_vocab_size(),
                _hf_tok=tok,
            )
        except Exception:
            pass

    cand = Path(gguf_path) if gguf_path else DEFAULT_BONSAI_GGUF
    if cand.is_file() and cand.stat().st_size > 1_000_000:
        try:
            tok, info = build_tokenizer_from_gguf(cand)
            if cache_json:
                Path(cache_json).parent.mkdir(parents=True, exist_ok=True)
                tok.save(str(cache_json))
            return TokenCounter(
                tokenizer_id=f"bonsai25_gguf:{info.get('pre') or info.get('model_type')}:{info['vocab_size']}",
                exact_bonsai=True,
                vocab_size=info["vocab_size"],
                _hf_tok=tok,
            )
        except Exception:
            if not allow_fallback:
                raise

    if allow_fallback and DEFAULT_QWEN3_TOK_JSON.is_file():
        try:
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(DEFAULT_QWEN3_TOK_JSON))
            return TokenCounter(
                tokenizer_id="hf_fallback:Qwen3-4B",
                exact_bonsai=False,
                vocab_size=tok.get_vocab_size(),
                _hf_tok=tok,
            )
        except Exception:
            pass

    if not allow_fallback:
        raise FileNotFoundError(f"Bonsai GGUF tokenizer unavailable at {cand}")
    return TokenCounter(
        tokenizer_id="approx:regex_bpe",
        exact_bonsai=False,
        vocab_size=0,
        _hf_tok=None,
    )


def server_apply_and_tokenize(
    base_url: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    """Exact rendered-prompt token count via llama-server /apply-template + /tokenize."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]

    def _post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{root}{path}",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    tpl_req: dict[str, Any] = {
        "messages": messages,
        "add_generation_prompt": True,
    }
    if tools:
        tpl_req["tools"] = tools

    tpl = _post("/apply-template", tpl_req)
    prompt = tpl.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise RuntimeError("/apply-template returned empty prompt")

    tool_schema_tokens = 0
    if tools:
        base_tpl = _post(
            "/apply-template", {"messages": messages, "add_generation_prompt": True}
        )
        base_prompt = base_tpl.get("prompt", "")
        base_toks = _post("/tokenize", {"content": base_prompt, "add_special": False}).get(
            "tokens", []
        )
        full_toks = _post("/tokenize", {"content": prompt, "add_special": False}).get(
            "tokens", []
        )
        tool_schema_tokens = max(0, len(full_toks) - len(base_toks))
        tokens = full_toks
    else:
        tokens = _post("/tokenize", {"content": prompt, "add_special": False}).get(
            "tokens", []
        )

    return {
        "method": "server:/apply-template+/tokenize",
        "rendered_prompt_tokens": len(tokens),
        "tool_schema_tokens": tool_schema_tokens,
        "formatted_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "prompt_chars": len(prompt),
        "tokens": tokens,
    }


def verify_tokenizer_parity(
    base_url: str,
    counter: TokenCounter,
    samples: list[str],
    timeout: int = 30,
) -> dict[str, Any]:
    """Cross-check local GGUF tokenizer counts & IDs against live llama-server /tokenize."""
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    exact_id_matches = 0
    exact_len_matches = 0
    max_abs_diff = 0
    details = []
    for text in samples:
        req = urllib.request.Request(
            f"{root}/tokenize",
            data=json.dumps({"content": text, "add_special": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            srv_toks = json.loads(resp.read().decode("utf-8")).get("tokens", [])
        loc_toks = counter.encode(text)
        id_eq = loc_toks == srv_toks
        len_eq = len(loc_toks) == len(srv_toks)
        diff = abs(len(loc_toks) - len(srv_toks))
        exact_id_matches += int(id_eq)
        exact_len_matches += int(len_eq)
        max_abs_diff = max(max_abs_diff, diff)
        details.append(
            {
                "chars": len(text),
                "server_tokens": len(srv_toks),
                "local_tokens": len(loc_toks),
                "exact_ids": id_eq,
                "abs_diff": diff,
            }
        )
    return {
        "tokenizer_id": counter.tokenizer_id,
        "samples": len(samples),
        "exact_id_matches": exact_id_matches,
        "exact_len_matches": exact_len_matches,
        "max_abs_diff": max_abs_diff,
        "details": details,
    }
