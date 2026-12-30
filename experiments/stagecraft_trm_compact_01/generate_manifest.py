"""Scrub local absolute paths from receipts, verify hygiene/LF/size, and write SHA256SUMS.txt."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
PKG_DIR = ROOT / "research_gym" / "stagecraft_trm_compact"

FORBIDDEN_PATTERNS = [
    r"C:\\Users\\",
    r"C:/Users/",
    r"Users\\patri",
    r"Users/patri",
    r"hf_[A-Za-z0-9]{12,}",
    r"pit_[A-Za-z0-9]{12,}",
    r"sk-[A-Za-z0-9]{16,}",
    r"edilmedeiros",
]
FORBIDDEN_EXTS = {".pt", ".pth", ".npz", ".npy", ".safetensors", ".bin", ".gguf", ".ckpt"}
TEXT_EXTS = {".py", ".md", ".json", ".jsonl", ".txt", ".log"}


def _scrub_obj(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub_obj(v) for v in obj]
    if isinstance(obj, str):
        s = obj.replace("\\", "/")
        marker = "experiments/stagecraft_trm_compact_01/"
        if marker in s and (":/" in s or s.startswith("/")):
            return s[s.index(marker) :]
        return obj
    return obj


def _reseal_receipt(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    cleaned = _scrub_obj(data)
    body = {k: v for k, v in cleaned.items() if k != "receipt_sha256"}
    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), default=float).encode("utf-8")
    body["receipt_sha256"] = hashlib.sha256(canon).hexdigest()
    path.write_text(json.dumps(body, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    # 1. Scrub local paths from receipts & re-seal SHA-256
    for rp in sorted((EXP_DIR / "receipts").glob("*.json")):
        _reseal_receipt(rp)

    # 2. Collect all tracked candidate files under package & experiment (excluding checkpoints_local & __pycache__)
    files: list[Path] = []
    for base in (PKG_DIR, EXP_DIR):
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            parts = set(p.parts)
            if "__pycache__" in parts or "checkpoints_local" in parts:
                continue
            if p.name == "SHA256SUMS.txt":
                continue
            if p.suffix.lower() in FORBIDDEN_EXTS:
                raise AssertionError(f"Forbidden raw binary found outside checkpoints_local: {p}")
            files.append(p)

    # 3. LF-normalize text files & audit hygiene
    total_bytes = 0
    crlf_count = 0
    violations: list[str] = []
    lines: list[str] = []

    for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_bytes()
        is_text = (p.suffix.lower() in TEXT_EXTS) or (p.name == ".gitignore")
        if is_text and b"\r\n" in raw:
            raw = raw.replace(b"\r\n", b"\n")
            p.write_bytes(raw)
        if is_text and b"\r\n" in raw:
            crlf_count += 1
        if is_text and p.name != "generate_manifest.py":
            txt = raw.decode("utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, txt, flags=re.IGNORECASE):
                    violations.append(f"{rel} matched /{pat}/")
        total_bytes += len(raw)
        sha = hashlib.sha256(raw).hexdigest()
        lines.append(f"{sha}  {rel}")

    if violations:
        raise AssertionError(f"Hygiene violations found: {violations}")
    if crlf_count > 0:
        raise AssertionError(f"CRLF files remaining: {crlf_count}")
    if total_bytes > 100 * 1024 * 1024:
        raise AssertionError(f"Committed footprint exceeds 100 MB: {total_bytes}")

    manifest_path = EXP_DIR / "SHA256SUMS.txt"
    manifest_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(
        f"[STAGECRAFT-TRM-COMPACT-01 Manifest] {len(lines)} files hashed "
        f"({total_bytes / 1024:.1f} KiB, 0 hygiene violations, 0 CRLF, 0 raw binaries) -> {manifest_path.name}"
    )


if __name__ == "__main__":
    main()
