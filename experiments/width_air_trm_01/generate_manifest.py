"""Generate SHA256SUMS.txt and verify repo hygiene for WIDTH-AIR-TRM-01."""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP_DIR = Path(__file__).resolve().parent
MOD_DIR = ROOT / "research_gym" / "width_air_trm"

FORBIDDEN_PATTERNS = (
    re.compile(r"[A-Za-z]:\\Users\\"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"ghp_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
)

TEXT_SUFFIXES = {".py", ".md", ".json", ".txt"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    files: list[Path] = []
    for base in (MOD_DIR, EXP_DIR):
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if "__pycache__" in p.parts or "checkpoints_local" in p.parts:
                continue
            if p.name == "SHA256SUMS.txt":
                continue
            if p.suffix in (".pt", ".pth", ".bin", ".safetensors"):
                raise RuntimeError(f"HYGIENE VIOLATION: raw binary checkpoint inside tracked tree: {rel}")
            files.append(p)

    # Hygiene scan: zero local paths, zero secrets, zero CRLF in text files
    violations: list[str] = []
    for p in files:
        if p.suffix in TEXT_SUFFIXES:
            raw = p.read_bytes()
            if b"\r\n" in raw:
                # Normalize LF cleanly
                p.write_bytes(raw.replace(b"\r\n", b"\n"))
                raw = p.read_bytes()
            txt = raw.decode("utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                if pat.search(txt):
                    violations.append(f"{p.relative_to(ROOT).as_posix()}: matched {pat.pattern}")

    if violations:
        for v in violations:
            print("HYGIENE VIOLATION:", v, file=sys.stderr)
        sys.exit(1)

    lines = [f"{sha256_file(p)}  {p.relative_to(ROOT).as_posix()}" for p in sorted(files, key=lambda x: x.relative_to(ROOT).as_posix())]
    manifest_path = EXP_DIR / "SHA256SUMS.txt"
    manifest_path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"Wrote {len(lines)} SHA-256 entries to {manifest_path.name} (0 hygiene violations, 0 CRLF, 0 raw binaries).")


if __name__ == "__main__":
    main()
