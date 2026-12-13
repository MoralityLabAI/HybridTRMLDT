# YARN-MEM-02 — independent receipt review and proposed qualification

2026-12-13. Parent: 855138d63722b1b4ec343a7a3cf7db3522e719f5. Review scope: source inspection and read-only aggregation of committed receipts. All 7 JSON SHA-256 hashes independently matched the published registry. Both parent pull_request workflows returned success (MCP retrieval gym, Goose GDK app). Parent local tests 37/37 are author-reported; no independent full Python or NPU rerun. Production code untouched.

## Parent findings and interpretation

- Preregistered v1 gate failed: 2K proxy F-E -14.58 pp; 8K 0 pp. At 2K raw BM25 92.71%, fixed replacement 93.75%, diagnostic Fv2 83.33%. Derived-first context can starve primary evidence; source-first packing is worth testing. The diagnostic is post-hoc.
- Live Qwen3B on a single development root at nominal 7680: v2 7/8, D 6/8, E/B 5/8, A 4/8, Fv1 3/8. The old metric yields 1.451x token utility versus A; it is provisional. 2K A 6/8, v2 5/8. Cross-model compatibility is demonstrated with a shared frozen artifact. Model capability, writer quality and memory effect remain confounded by the current comparison.
- Live v2 at 7680: all eight rows have valid_citations=0, unsupported_citations=0. Six answerable successes and one abstention under the old scorer. D: four of its five answerable successes contain at least one recognized valid citation. A: two of three. Presence of any recognized citation is itself only a diagnostic, not proof of entailment. Zero unsupported citations is uninformative about coverage when no citations are recognized.
- Native budget audit: at 2048, Dory 29/48 realized prompt+completion totals exceeded budget (max 2219), Qwen 11/56 (max 2093). Qwen 24/56 and Dory 29/48 prompt+reserved 192 output tokens exceeded 2048. At nominal 7680 Qwen 0/56 exceeded either limit. These are reported usage fields, not independent runtime tokenization. The old budget was applied to a Bonsai-token packet minus fixed headroom, not the entire native model request.
- The recorded continuation target is explicitly named in pre-cutoff event 21; event 24 reports the synthetic outcome. Current score measures plan recovery. Add a separate novel proposal task with the target withheld and independently check feasibility; no retrospective outcome claims from simple recall.
- The writer had two truncated calls and six fallback bodies out of eight. Its prompts select hard-coded event positions and the adapter uses generator role mappings, spec and numbers for fallback fields and relations. These are template-assisted records, useful as an oracle/structured baseline. They do not establish general autonomous extraction. The frozen artifact is real; attribution of its utility to model-written memory is unisolated.

### Source-level contracts to repair (before live expansion)

1. evaluator.py:213–333: valid citation prefix matching is detached from the required facts; zero recognized citations may pass. Continuation polarity checks accept mentions and document-wide avoidance cues. Temporal polarity and mixed abstention likewise need relation-specific checks. Unanswerable branch computes fabricated but only checks fixed numeric literals. Make positive support an explicit requirement, distinguish answer correctness and evidence presence from verified citations and semantic support.
2. compiler.py:976–1031: derived_cap is checked before additions, while helpers at 620–665 enforce only total packet budget. The 42% limit can be crossed by a single insertion (and backfill changes composition). Make source reservation a hard invariant using exact rendered cost; define whether it refers to reserved opportunity or realized source share, report both. No guaranteed 58% realized evidence without direct accounting.
3. run_phase4_npu.py:549–610: use each native solver tokenizer/chat template, preflight total input plus explicit output reserve, record actual usage/finish reason, reject or repack before sending. Detect truncation; allow fixed retry policy charged to budget. Preserve prompt/token receipts and identify unavailable native usage rather than silently substituting another tokenizer.
4. run_phase4_npu.py:156–471 and gym_yarn_mem.py:771–817: writer gets only immutable authorized cutoff events with opaque IDs; avoid generator metadata, role/sequence-specific extraction and fallback gold values. Parse schema, cap one object/call, reject incomplete/unsupported fields, label partial output and extractive fallback separately. Require each claimed value and relation to resolve to supporting spans; structural pointer validation is insufficient. Compare a deterministic extractor to the writer on the same roots and accounting.
5. memory_store.py:510–555: INSERT OR REPLACE with caller-supplied note IDs and in-place supersession can destroy historical status or cross-root ownership. Append-only revision IDs, root ownership, knowledge time and valid time, separate revocation semantics, reviewed authorizations and independent tests required before mutable production integration.
6. Historical held-out Beta roots were inspected in the post-hoc diagnostic. Keep all 24 existing roots as exposed regression/development data. Seal fresh independent confirmation roots with alternate templates, distractor patterns, no fixed event roles/positions, unknown IDs and aliases. Use an independent evaluator/manifest before tuning; protect held-out generation keys and answer keys from writers, retrieval, logs and solver.

## Receipt replay

From repository root (Python stdlib only; inspect parent receipts, does not rerun inference):

    python - <<'PY'
    import json, hashlib
    from pathlib import Path
    p=Path("MCP/PocketTl0n/results/yarn_mem_01")
    summary=json.loads((p/"phase5_economics_and_transfer_summary.json").read_text(encoding="utf-8"))
    for name,want in summary["receipt_hashes"].items():
        print(name, hashlib.sha256((p/name).read_bytes()).hexdigest(), want)
    for name in ("phase4_npu_dory4b_same_model_2k.json",
                 "phase4_npu_dory4b_writer_qwen3b_solver_2k_8k.json"):
        obj=json.loads((p/name).read_text(encoding="utf-8"))
        for key,b in obj["budgets"].items():
            cap=int(key); rows=b["calls"]; reserve=obj["decoding"]["max_output_tokens"]
            print(obj["solver_model"],cap,len(rows),
                  "total_over",sum(r["total_tokens_native"]>cap for r in rows),
                  "reserve_over",sum(r["prompt_tokens_native"]+reserve>cap for r in rows))
            for arm in b["arm_summaries"]:
                rr=[r for r in rows if r["arm"]==arm]
                print(arm,sum(r["strict_supported_success"] for r in rr),
                      sum(r["strict_supported_success"] and r["valid_citations"]>0 and
                          r["family"]!="insufficient_evidence_abstention" for r in rr))
    PY

The above reproduction snippet was not independently executed in Python; equivalent calculations were run directly over the remotely retrieved JSON. Parent receipt hashes were independently recomputed over UTF-8 file bytes.

## Proposed next campaign

P0 CPU-only: fix scorer, hard quotas, exact native preflight and writer boundary; test missing/wrong/partial citations, quote outside visible span, swapped numbers, wrong author, negated valid candidate, recommendation of prior failure, mixed abstention, conflicting note revisions, malformed writer output, same-ID collision, future and foreign root, and revoked-source cascade. For exact identifier abstention, require the target ID when a question explicitly requires it; allow legitimate aliases and conceptual questions; include partial-match and alias adversaries. Freeze protocol and code before collecting fresh roots.

P1 use old roots for regression and development only. Re-score existing live outputs with a blinded independent judge where reconstructable; don't infer absent source receipts. Preserve original score and mark unsupported/missing citations separately. Test source-first selection under matched candidate count and prompt budgets; include no-graph source-reserved control. Isolate query-specific retrieval versus simply excluding ops logs, and match memory writer access/fallback across arms.

P2 new confirmation: 12+ independent roots, 8 tasks/root; no future answer keys visible. Separate recovery of previously named plan from unseen proposal feasibility. Primary model Qwen2.5-3B on existing idle NPU. Preflight on dev, then freeze. Compare raw BM25 A, source-grounded wiki D, standard wiki+SIM E, hard-reserved Fv2. Include Fv2 without graph as a prespecified secondary control, and deterministic memory vs model-written memory on matched input as a separate attribution study. Pick native full-context caps 2048 and 7680, output reserve 192 or a dev-calibrated fixed reserve; equal solver instructions across arms. Primary 7680 comparisons Fv2-A and Fv2-D; Holm-adjust paired root inference. Secondary 2048, Fv2-E, and graph-specific comparisons. Four main arms x 96 tasks x two budgets = 768 solver calls for 12 roots, plus writers. Stage further controls separately. Use one writer/model pairing and freeze its outputs per root. Keep all authoring costs, retries, native input/output, latency and memory receipts.

Primary success: correct structured answer, exact authorized citations to visible original spans covering all material claims (independent polarity/entailment check), or designated correct abstention with no fabricated facts. Report old score for continuity. Candidate gate: both Fv2-A and Fv2-D >= +5 pp at 7680 and multiplicity-adjusted evidence of improvement; paired root confidence intervals; utility/1000 native tokens >= strongest simple baseline after full amortized writer cost over eight tasks, plus latency and cost. 2048 should separately qualify before deployment there. With 12 roots, inconclusive intervals are possible; do not tune on confirmation results. For cross-model attribution compare within each solver against its own raw and deterministic-memory controls; report deltas and difference-in-differences rather than dividing small accuracies.

No paid API, new downloads, GPU interruption, training or production change. NPU runs are a proposed separate bounded authorization; CPU P0 is independent of NPU capacity. Commit shareable artifacts and receipts with exact hashes and test status; retain negative results. Parent PR #73 and Neon relational-packing branch stay separate until its correctness audit and this qualification pass.
