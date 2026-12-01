"""DataGoblin Corpus Admission, SmolLM2 Tokenization, Cross-Corpus Dedup, and Quarantine Audit for PG-BONSAI-07."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06_DIR = REPO_ROOT / "MCP" / "pg_bonsai06"
PG07_DIR = Path(__file__).resolve().parent
OUT_DIR = PG07_DIR / "corpus"

_DEFAULT_SMOL_DIR = Path.home() / ".cache" / "huggingface" / "hub" / "models--HuggingFaceTB--SmolLM2-135M"
SMOL_TOK = Path(os.environ["PG06_SMOL_TOK"]) if "PG06_SMOL_TOK" in os.environ else (
    next(_DEFAULT_SMOL_DIR.rglob("tokenizer.json"), None) if _DEFAULT_SMOL_DIR.exists() else None
)
_DEFAULT_DG_STAGED_DIR = Path.home() / "Downloads" / "dg_research_taste_100m" / "staged"
DG_STAGED_DIR = Path(os.environ["PG07_DG_STAGED_DIR"]) if "PG07_DG_STAGED_DIR" in os.environ else _DEFAULT_DG_STAGED_DIR

QUARANTINE_SPLITS = {
    "dev",
    "val",
    "test",
    "test_locked",
    "transfer_ood",
    "confirm_sealed",
    "confirm_router_512",
    "restricted_test",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def norm_hash(text: str) -> str:
    return sha256_bytes(" ".join(text.split()).encode("utf-8"))


def render_row(row: dict) -> tuple[str, list[tuple[int, int]]]:
    if "text" in row:
        text = str(row["text"])
        spans = [tuple(s) for s in (row.get("assistant_spans") or [])]
        return text, spans

    if "messages" in row:
        msgs = list(row["messages"])
        if "target" in row and row["target"] is not None:
            msgs.append({"role": "assistant", "content": str(row["target"])})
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

    text = json.dumps(row, sort_keys=True)
    return text, [(0, len(text))]


def count_tokens(tok: Tokenizer | None, text: str, spans: list[tuple[int, int]]) -> tuple[int, int]:
    if tok is None:
        n_tok = max(1, len(text.split()))
        return n_tok, n_tok
    enc = tok.encode(text, add_special_tokens=False)
    total = len(enc.ids)
    sup = 0
    if spans and enc.offsets:
        for a, b in enc.offsets:
            if any(a < e and b > s for s, e in spans):
                sup += 1
    return total, sup


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if SMOL_TOK is None or not SMOL_TOK.exists():
        raise FileNotFoundError("SmolLM2 tokenizer.json not found; set PG06_SMOL_TOK.")

    tok_bytes = SMOL_TOK.read_bytes()
    tok_sha = sha256_bytes(tok_bytes)
    tok = Tokenizer.from_file(str(SMOL_TOK))

    # 1) Load DataGoblin research-taste staged references & quarantine sets (no raw payload copying)
    quarantined_hashes: set[str] = set()
    quarantined_roots: set[str] = set()
    quarantined_groups: set[str] = set()
    seen_hashes: set[str] = set()

    dg_pilot_summary: dict = {"present": DG_STAGED_DIR.exists(), "stages": {}}
    if DG_STAGED_DIR.exists():
        for st_name in ("stage_pilot", "stage_1m", "stage_10m", "stage_100m"):
            st_dir = DG_STAGED_DIR / st_name
            if not st_dir.exists():
                continue
            st_info: dict = {}
            acc_m_p = st_dir / "accepted_manifest.json"
            if acc_m_p.exists():
                acc_m = json.loads(acc_m_p.read_text(encoding="utf-8"))
                st_info["tokenizer_sha256"] = acc_m.get("tokenizer", {}).get("sha256")
                st_info["tokenizer_matches_pg07"] = (acc_m.get("tokenizer", {}).get("sha256") == tok_sha)
                st_info["train_unique_tokens"] = acc_m.get("accepted_train_unique_tokens")
                st_info["train_decision_target_tokens"] = acc_m.get("accepted_train_decision_target_tokens")
                st_info["dev_unique_tokens"] = acc_m.get("accepted_dev_unique_tokens")
                st_info["test_unique_tokens"] = acc_m.get("accepted_test_unique_tokens")
                st_info["raw_payload_commit"] = acc_m.get("raw_payload_commit", False)
            dg_pilot_summary["stages"][st_name] = st_info

            for fname, is_quarantine in (("train.jsonl", False), ("dev.jsonl", True), ("restricted_test.jsonl", True)):
                fp = st_dir / fname
                if not fp.exists():
                    continue
                with fp.open("r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        h = norm_hash(str(row.get("text", "")))
                        ident = row.get("identity", {})
                        c_sha = str(ident.get("content_sha256") or "")
                        r_id = str(ident.get("canonical_root") or row.get("episode_id") or "")
                        g_id = str(ident.get("split_group") or ident.get("component_id") or "")
                        if is_quarantine:
                            quarantined_hashes.add(h)
                            if c_sha:
                                quarantined_hashes.add(c_sha)
                            if r_id:
                                quarantined_roots.add(r_id)
                            if g_id:
                                quarantined_groups.add(g_id)
                        else:
                            seen_hashes.add(h)
                            if c_sha:
                                seen_hashes.add(c_sha)

    # 2) Seed seen_hashes from already-committed PG06 corpus shards (to admit net-new shards without duplicating PG06 bytes)
    pg06_prior = {"shards": [], "examples": 0, "tokens": 0, "supervised_tokens": 0}
    pg06_manifest_p = PG06_DIR / "corpus" / "manifest.json"
    if pg06_manifest_p.exists():
        pg06_m = json.loads(pg06_manifest_p.read_text(encoding="utf-8"))
        pg06_prior["manifest_stats"] = pg06_m.get("stats", {})
        for s in pg06_m.get("shards", []):
            sp = PG06_DIR / "corpus" / s["path"]
            pg06_prior["shards"].append({
                "repo_path": f"MCP/pg_bonsai06/corpus/{s['path']}",
                "examples": s["examples"],
                "utf8_bytes": s["utf8_bytes"],
                "sha256": s["sha256"],
                "tokens": s["tokens"],
                "supervised_tokens": s["supervised_tokens"],
            })
            pg06_prior["examples"] += s["examples"]
            pg06_prior["tokens"] += s["tokens"]
            pg06_prior["supervised_tokens"] += s["supervised_tokens"]
            if sp.exists():
                for line in sp.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    seen_hashes.add(row.get("source_sha256") or norm_hash(row.get("text", "")))

    # 3) Candidate PG corpora (including additional PG02 shards, PG06 traces/adapters, and PG07 distill v2)
    sources: list[tuple[str, Path, bool]] = [
        ("pg01_outer", REPO_ROOT / "MCP" / "pg_bonsai01" / "smoke" / "bonsai_outer_sft.jsonl", False),
        ("pg01_native_test_eval", REPO_ROOT / "MCP" / "pg_bonsai01" / "runs" / "bonsai_goblin" / "bonsai_native_sft.jsonl", True),
        *[(f"pg02_data_{p.stem}", p, False) for p in sorted((REPO_ROOT / "MCP" / "pg_bonsai02" / "data").glob("train-*.jsonl"))],
        *[(f"pg02_pretrain_{p.stem}", p, False) for p in sorted((REPO_ROOT / "MCP" / "pg_bonsai02" / "pretrain").glob("train-*.jsonl"))],
        *[(f"pg03_{p.stem}", p, False) for p in sorted((REPO_ROOT / "MCP" / "pg_bonsai03" / "pretrain").glob("train-*.jsonl"))],
        ("pg05_gym", REPO_ROOT / "MCP" / "pg_bonsai05" / "runs" / "pg05_campaign" / "pg05_train_corpus.jsonl", False),
        ("pg06_gym", PG06_DIR / "runs" / "pg06_campaign" / "pg06_train_corpus.jsonl", False),
        ("pg06_adapter_bonsai_train", PG06_DIR / "runs" / "adapter_data" / "bonsai_sft_train.jsonl", False),
        ("pg06_adapter_ctrl_train", PG06_DIR / "runs" / "adapter_data" / "controller_sft_train.jsonl", False),
        ("pg06_adapter_bonsai_dev", PG06_DIR / "runs" / "adapter_data" / "bonsai_sft_dev.jsonl", True),
        ("pg06_adapter_ctrl_dev", PG06_DIR / "runs" / "adapter_data" / "controller_sft_dev.jsonl", True),
        ("pg07_distill_v2_train", PG07_DIR / "runs" / "bonsai_distill_v2" / "train.jsonl", False),
        ("pg07_distill_v2_dev", PG07_DIR / "runs" / "bonsai_distill_v2" / "dev.jsonl", True),
    ]

    seen_step_keys: set[str] = set()
    admitted: list[dict] = []
    stats = {
        "pg04_archive_status": (
            "BLOCKED_MISSING_ARCHIVE (pg_bonsai04_complete.zip absent from Downloads, Desktop, workspace, "
            "artifacts, and git history; 28,896 candidates [B/C=7,867, D=5,321, E-J=15,708] unrecovered)"
        ),
        "tokenizer_name": "SmolLM2",
        "tokenizer_sha256": tok_sha,
        "tokenizer_vocab": tok.get_vocab_size(),
        "candidates_scanned": 0,
        "net_new_admitted_examples": 0,
        "net_new_admitted_tokens": 0,
        "net_new_supervised_tokens": 0,
        "rejected_quarantine": 0,
        "rejected_dedup": 0,
        "rejected_tokens": 0,
        "by_source": {},
    }

    # First pass: collect quarantine roots/groups/hashes from explicit quarantine sources & dev/test splits
    parsed_rows: list[tuple[str, int, dict, str, str, str, str, list[tuple[int, int]], int, int, str, bool]] = []
    for src_name, path, force_q in sources:
        if not path.exists():
            continue
        s_stat = stats["by_source"].setdefault(
            src_name,
            {"candidates": 0, "admitted": 0, "quarantined": 0, "dedup": 0, "admitted_tokens": 0, "supervised_tokens": 0},
        )
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            row = json.loads(line)
            stats["candidates_scanned"] += 1
            s_stat["candidates"] += 1
            split = str(row.get("split", "train"))
            root = str(row.get("root_id") or row.get("root") or f"{src_name}-{idx}")
            group = str(row.get("group_id") or row.get("group") or root)
            text, spans = render_row(row)
            n_tok, n_sup = count_tokens(tok, text, spans)
            n_sha = norm_hash(text)
            is_q = force_q or (split in QUARANTINE_SPLITS) or (n_sha in quarantined_hashes) or (root in quarantined_roots) or (group in quarantined_groups)
            if is_q:
                quarantined_hashes.add(n_sha)
                if "root_id" in row or "root" in row:
                    quarantined_roots.add(root)
                if "group_id" in row or "group" in row:
                    quarantined_groups.add(group)
            parsed_rows.append((src_name, idx, row, split, root, group, text, spans, n_tok, n_sup, n_sha, is_q))

    for src_name, idx, row, split, root, group, text, spans, n_tok, n_sup, n_sha, is_q in parsed_rows:
        s_stat = stats["by_source"][src_name]
        if is_q or (n_sha in quarantined_hashes) or (root in quarantined_roots) or (group in quarantined_groups):
            stats["rejected_quarantine"] += 1
            stats["rejected_tokens"] += n_tok
            s_stat["quarantined"] += 1
            continue

        step_key = f"{src_name}:{root}:{idx}"
        if n_sha in seen_hashes or step_key in seen_step_keys:
            stats["rejected_dedup"] += 1
            stats["rejected_tokens"] += n_tok
            s_stat["dedup"] += 1
            continue

        seen_hashes.add(n_sha)
        seen_step_keys.add(step_key)
        admitted.append({
            "source": src_name,
            "root": root,
            "group": group,
            "family": row.get("family", src_name),
            "split": "train",
            "text": text,
            "assistant_spans": spans,
            "source_sha256": n_sha,
            "tokens": n_tok,
            "supervised_tokens": n_sup,
        })
        stats["net_new_admitted_examples"] += 1
        stats["net_new_admitted_tokens"] += n_tok
        stats["net_new_supervised_tokens"] += n_sup
        s_stat["admitted"] += 1
        s_stat["admitted_tokens"] += n_tok
        s_stat["supervised_tokens"] += n_sup

    # Clear old shards before writing new LF shards (< 10 MB each, well under 100 MB cap)
    for old_s in OUT_DIR.glob("train-*.jsonl"):
        old_s.unlink()

    shards = []
    cur: list[dict] = []
    cur_bytes = 0
    max_shard_bytes = 8_000_000
    for rec in admitted:
        line_b = len((json.dumps(rec) + "\n").encode("utf-8"))
        if cur and (cur_bytes + line_b > max_shard_bytes or len(cur) >= 4000):
            sname = f"train-{len(shards):03d}.jsonl"
            raw_bytes = ("\n".join(json.dumps(x) for x in cur) + "\n").encode("utf-8")
            (OUT_DIR / sname).write_bytes(raw_bytes)
            shards.append({
                "repo_path": f"MCP/pg_bonsai07/corpus/{sname}",
                "path": sname,
                "examples": len(cur),
                "utf8_bytes": len(raw_bytes),
                "sha256": sha256_bytes(raw_bytes),
                "tokens": sum(x["tokens"] for x in cur),
                "supervised_tokens": sum(x["supervised_tokens"] for x in cur),
            })
            cur = []
            cur_bytes = 0
        cur.append(rec)
        cur_bytes += line_b
    if cur:
        sname = f"train-{len(shards):03d}.jsonl"
        raw_bytes = ("\n".join(json.dumps(x) for x in cur) + "\n").encode("utf-8")
        (OUT_DIR / sname).write_bytes(raw_bytes)
        shards.append({
            "repo_path": f"MCP/pg_bonsai07/corpus/{sname}",
            "path": sname,
            "examples": len(cur),
            "utf8_bytes": len(raw_bytes),
            "sha256": sha256_bytes(raw_bytes),
            "tokens": sum(x["tokens"] for x in cur),
            "supervised_tokens": sum(x["supervised_tokens"] for x in cur),
        })

    # Verify 0 contamination between newly admitted rows and quarantined hashes/roots/groups
    overlap_violations = sum(
        1 for x in admitted
        if x["source_sha256"] in quarantined_hashes or x["root"] in quarantined_roots or x["group"] in quarantined_groups
    )

    cumulative_pg = {
        "pg_prior_committed_examples": pg06_prior["examples"],
        "pg_prior_committed_tokens": pg06_prior["tokens"],
        "pg_prior_committed_supervised_tokens": pg06_prior["supervised_tokens"],
        "pg07_net_new_examples": stats["net_new_admitted_examples"],
        "pg07_net_new_tokens": stats["net_new_admitted_tokens"],
        "pg07_net_new_supervised_tokens": stats["net_new_supervised_tokens"],
        "total_pg_dedup_examples": pg06_prior["examples"] + stats["net_new_admitted_examples"],
        "total_pg_dedup_tokens": pg06_prior["tokens"] + stats["net_new_admitted_tokens"],
        "total_pg_dedup_supervised_tokens": pg06_prior["supervised_tokens"] + stats["net_new_supervised_tokens"],
    }

    manifest = {
        "schema": "datagoblin-pg-corpus-admission-v2",
        "stats": stats,
        "prior_pg06_committed_corpus": pg06_prior,
        "cumulative_pg_totals": cumulative_pg,
        "dg_research_taste_pilot": dg_pilot_summary,
        "quarantine_audit": {
            "quarantined_hashes_tracked": len(quarantined_hashes),
            "quarantined_roots_tracked": len(quarantined_roots),
            "quarantined_groups_tracked": len(quarantined_groups),
            "admitted_quarantine_overlaps": overlap_violations,
        },
        "shards": shards,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "tokenizer_sha256": tok_sha,
        "candidates_scanned": stats["candidates_scanned"],
        "net_new_admitted": stats["net_new_admitted_examples"],
        "net_new_tokens": stats["net_new_admitted_tokens"],
        "cumulative_pg_tokens": cumulative_pg["total_pg_dedup_tokens"],
        "quarantined": stats["rejected_quarantine"],
        "dedup": stats["rejected_dedup"],
        "overlap_violations": overlap_violations,
        "shards": len(shards),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
