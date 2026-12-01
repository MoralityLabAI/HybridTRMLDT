"""Stage A: Admit available PG corpora (PG01, PG02, PG03, PG05; PG04 archive missing/blocked)
with actual DataGoblin SmolLM2 tokenizer, cross-corpus deduplication, and split quarantine.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent / "corpus"
_DEFAULT_SMOL_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "models--HuggingFaceTB--SmolLM2-135M"
SMOL_TOK = Path(os.environ["PG06_SMOL_TOK"]) if "PG06_SMOL_TOK" in os.environ else next(_DEFAULT_SMOL_DIR.rglob("tokenizer.json"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_messages(msgs: list[dict]) -> tuple[str, list[tuple[int, int]]]:
    parts = []
    spans = []
    pos = 0
    for m in msgs:
        role = m.get("role", "user")
        content = m.get("content") or ""
        if m.get("tool_calls"):
            content += json.dumps(m["tool_calls"], separators=(",", ":"))
        seg = f"<|{role}|>\n{content}\n"
        start = pos + len(f"<|{role}|>\n")
        end = start + len(content)
        if role == "assistant":
            spans.append((start, end))
        parts.append(seg)
        pos += len(seg)
    return "".join(parts), spans


def count_sup_tokens(tok: Tokenizer, text: str, spans: list[tuple[int, int]]) -> tuple[int, int]:
    enc = tok.encode(text)
    total = len(enc.ids)
    sup = 0
    if spans and enc.offsets:
        for a, b in enc.offsets:
            if any(a < e and b > s for s, e in spans):
                sup += 1
    return total, sup


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok_bytes = SMOL_TOK.read_bytes()
    tok_sha = sha256_bytes(tok_bytes)
    tok = Tokenizer.from_file(str(SMOL_TOK))

    sources = [
        ("pg01_outer", ROOT / "MCP" / "pg_bonsai01" / "smoke" / "bonsai_outer_sft.jsonl"),
        ("pg02", ROOT / "MCP" / "pg_bonsai02" / "data" / "train-000.jsonl"),
        *[(f"pg03_{p.stem}", p) for p in sorted((ROOT / "MCP" / "pg_bonsai03" / "pretrain").glob("train-*.jsonl"))],
        ("pg05", ROOT / "MCP" / "pg_bonsai05" / "runs" / "pg05_campaign" / "pg05_train_corpus.jsonl"),
    ]
    # Also note PG01 native SFT is from test split -> must be quarantined!
    pg01_native_test = ROOT / "MCP" / "pg_bonsai01" / "runs" / "bonsai_goblin" / "bonsai_native_sft.jsonl"
    if pg01_native_test.exists():
        sources.append(("pg01_native_test_eval", pg01_native_test))

    seen_hashes: set[str] = set()
    seen_roots: set[str] = set()
    admitted = []
    stats = {
        "pg04_archive_status": "BLOCKED_MISSING_ARCHIVE (pg_bonsai04_complete.zip not present on disk or attached; 28,896 candidates unrecovered)",
        "tokenizer_name": "SmolLM2",
        "tokenizer_sha256": tok_sha,
        "tokenizer_vocab": tok.get_vocab_size(),
        "candidates_total": 0,
        "admitted_examples": 0,
        "rejected_quarantine": 0,
        "rejected_dedup": 0,
        "admitted_tokens": 0,
        "supervised_tokens": 0,
        "rejected_tokens": 0,
        "by_source": {},
    }

    for src_name, path in sources:
        if not path.exists():
            continue
        s_stat = stats["by_source"].setdefault(src_name, {"candidates": 0, "admitted": 0, "quarantined": 0, "dedup": 0, "admitted_tokens": 0, "supervised_tokens": 0})
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["candidates_total"] += 1
            s_stat["candidates"] += 1

            split = row.get("split", "train")
            root = str(row.get("root_id") or row.get("root") or f"{src_name}-{idx}")
            group = str(row.get("group_id") or row.get("group") or root)

            if "text" in row:
                text = row["text"]
                spans = row.get("assistant_spans") or []
            elif "messages" in row:
                text, spans = render_messages(row["messages"])
            else:
                text = json.dumps(row, sort_keys=True)
                spans = [(0, len(text))]

            n_tok, n_sup = count_sup_tokens(tok, text, spans)

            # Quarantine eval/test/dev splits and pg01_native_test_eval
            if split != "train" or src_name == "pg01_native_test_eval":
                stats["rejected_quarantine"] += 1
                stats["rejected_tokens"] += n_tok
                s_stat["quarantined"] += 1
                continue

            norm_sha = sha256_bytes(" ".join(text.split()).encode("utf-8"))
            if norm_sha in seen_hashes or (src_name.startswith("pg05") and f"{root}:{idx}" in seen_roots):
                stats["rejected_dedup"] += 1
                stats["rejected_tokens"] += n_tok
                s_stat["dedup"] += 1
                continue

            seen_hashes.add(norm_sha)
            seen_roots.add(f"{root}:{idx}")
            rec = {
                "source": src_name,
                "root": root,
                "group": group,
                "family": row.get("family", src_name),
                "split": "train",
                "text": text,
                "assistant_spans": spans,
                "source_sha256": norm_sha,
                "tokens": n_tok,
                "supervised_tokens": n_sup,
            }
            admitted.append(rec)
            stats["admitted_examples"] += 1
            stats["admitted_tokens"] += n_tok
            stats["supervised_tokens"] += n_sup
            s_stat["admitted"] += 1
            s_stat["admitted_tokens"] += n_tok
            s_stat["supervised_tokens"] += n_sup

    # Shard by ~2MB chunks
    shards = []
    shard_size = 2000
    for i in range(0, len(admitted), shard_size):
        chunk = admitted[i : i + shard_size]
        sname = f"train-{len(shards):03d}.jsonl"
        sp = OUT_DIR / sname
        raw_bytes = ("\n".join(json.dumps(x) for x in chunk) + "\n").encode("utf-8")
        sp.write_bytes(raw_bytes)
        shards.append({
            "path": sname,
            "examples": len(chunk),
            "utf8_bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
            "tokens": sum(x["tokens"] for x in chunk),
            "supervised_tokens": sum(x["supervised_tokens"] for x in chunk),
        })

    manifest = {
        "schema": "datagoblin-pg-corpus-admission-v1",
        "stats": stats,
        "shards": shards,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"tokenizer_sha256": tok_sha, "candidates": stats["candidates_total"], "admitted": stats["admitted_examples"], "admitted_tokens": stats["admitted_tokens"], "supervised_tokens": stats["supervised_tokens"], "quarantined": stats["rejected_quarantine"], "dedup": stats["rejected_dedup"], "shards": len(shards)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
