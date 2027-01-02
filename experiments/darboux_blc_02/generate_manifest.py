"""Hygiene audit, LF normalization, and SHA256SUMS.txt generator for DARBOUX-BLC-02."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
PKG_DIR = ROOT / "research_gym" / "darboux_blc_02"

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


def main() -> None:
    files: list[Path] = []
    for base in (PKG_DIR, EXP_DIR):
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            if "__pycache__" in set(p.parts) or p.name == "SHA256SUMS.txt":
                continue
            if p.suffix.lower() in FORBIDDEN_EXTS:
                raise AssertionError(f"Forbidden raw binary found: {p}")
            files.append(p)

    total_bytes = 0
    violations: list[str] = []
    lines: list[str] = []
    for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix()):
        rel = p.relative_to(ROOT).as_posix()
        raw = p.read_bytes()
        is_text = p.suffix.lower() in TEXT_EXTS
        if is_text and b"\r\n" in raw:
            raw = raw.replace(b"\r\n", b"\n")
            p.write_bytes(raw)
        if is_text and p.name != "generate_manifest.py":
            txt = raw.decode("utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                if re.search(pat, txt, flags=re.IGNORECASE):
                    violations.append(f"{rel} matched /{pat}/")
        total_bytes += len(raw)
        lines.append(f"{hashlib.sha256(raw).hexdigest()}  {rel}")

    if violations:
        raise AssertionError(f"Hygiene violations: {violations}")
    if total_bytes > 100 * 1024 * 1024:
        raise AssertionError(f"Footprint exceeds 100 MB: {total_bytes}")

    out = EXP_DIR / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"[DARBOUX-BLC-02 Manifest] {len(lines)} files hashed ({total_bytes/1024:.1f} KiB, 0 hygiene violations, 0 CRLF, 0 raw binaries) -> {out.name}")


if __name__ == "__main__":
    main()
