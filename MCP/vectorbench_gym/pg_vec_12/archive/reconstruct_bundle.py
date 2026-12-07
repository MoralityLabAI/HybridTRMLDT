"""Reconstruct the exact original PG12 ZIP from versioned binary chunks."""
import argparse
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    m = json.loads((ROOT / "manifest.json").read_text())
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    size = 0
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=args.out.parent, delete=False) as f:
            tmp = Path(f.name)
            for item in m["parts"]:
                b = (ROOT / item["file"]).read_bytes()
                if len(b) != item["size"] or hashlib.sha256(b).hexdigest() != item["sha256"]:
                    raise ValueError("Part digest mismatch: " + item["file"])
                git_header = ("blob %d" % len(b)).encode() + bytes([0])
                if hashlib.sha1(git_header + b).hexdigest() != item["git_blob_sha1"]:
                    raise ValueError("Git blob mismatch: " + item["file"])
                f.write(b)
                h.update(b)
                size += len(b)
        if size != m["size"] or h.hexdigest() != m["sha256"]:
            raise ValueError("Archive digest mismatch")
        with zipfile.ZipFile(tmp) as z:
            if len(z.infolist()) != m["entries"] or z.testzip() is not None:
                raise ValueError("Archive integrity check failed")
        os.link(tmp, args.out)
        print("Verified", size, "bytes", h.hexdigest(), args.out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
if __name__ == "__main__":
    main()
