"""Verify mirrored papers or explicitly download missing PDFs for local reading."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 40 * 1024 * 1024


def git_blob(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def verify(records):
    failures = []
    for row in records:
        if row["availability"] != "mirrored_pdf":
            continue
        path = ROOT / row["local_path"]
        try:
            data = path.read_bytes()
            if not data.startswith(b"%PDF-") or git_blob(data) != row["git_blob_sha1"]:
                raise ValueError("PDF header or blob mismatch")
            print("PASS", row["id"], hashlib.sha256(data).hexdigest())
        except (OSError, ValueError) as exc:
            failures.append(row["id"])
            print("FAIL", row["id"], exc)
    return failures


def fetch(records):
    out = ROOT / "local"
    out.mkdir(exist_ok=True)
    receipts = []
    failures = []
    for row in records:
        url = row.get("pdf_url")
        if row["availability"] == "mirrored_pdf" or not url:
            continue
        path = out / (row["id"] + ".pdf")
        try:
            if path.exists():
                data = path.read_bytes()
                final = None
                status = "existing_unverified_origin"
            else:
                if not url.startswith("https://"):
                    raise ValueError("HTTPS required")
                req = Request(url, headers={"User-Agent": "PocketTl0n-literature-local/1.0"})
                with urlopen(req, timeout=45) as response:
                    final = response.geturl()
                    if not final.startswith("https://"):
                        raise ValueError("HTTPS final URL required")
                    data = response.read(MAX_BYTES + 1)
                status = "downloaded"
            if len(data) > MAX_BYTES or not data.startswith(b"%PDF-") or b"%%EOF" not in data[-4096:]:
                raise ValueError("not a complete PDF or over size cap")
            if status == "downloaded":
                with path.open("xb") as target:
                    target.write(data)
            receipts.append({"id": row["id"], "status": status, "requested_url": url,
                             "final_url": final, "sha256": hashlib.sha256(data).hexdigest(),
                             "bytes": len(data)})
            print("LOCAL", row["id"], status)
        except (OSError, ValueError) as exc:
            failures.append(row["id"])
            print("FAIL", row["id"], exc)
    (out / "download_receipt.json").write_text(
        json.dumps({"files": receipts, "failed": failures}, indent=2) + "\n", encoding="utf-8"
    )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true")
    group.add_argument("--verify", action="store_true")
    group.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    records = json.loads((ROOT / "catalog.json").read_text(encoding="utf-8"))["records"]
    if args.list:
        for row in records:
            print(row["id"], row["availability"], row["source"])
        return 0
    return int(bool(verify(records) if args.verify else fetch(records)))


if __name__ == "__main__":
    raise SystemExit(main())
