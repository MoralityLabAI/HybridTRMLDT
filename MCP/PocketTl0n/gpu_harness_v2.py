"""PTL-03R Section 8: Next-Generation Matched GPU Evaluation Harness (CPU-Testable, Zero Inference by Default).

Addresses every harness confound exposed by the PTL-02 forensic audit:
  1. Complete non-truncated ``selected_ids`` AND ``visible_spans`` provenance for every chunk.
  2. Exact ``rendered_prompt_sha256`` over the exact rendered chat prompt (keeping raw prompts
     strictly outside Git while enabling cryptographic replay).
  3. Enforced ``output_reserve >= 512`` (with configurable uniform reserve for multi-claim/Lean tasks)
     and explicit ``truncation_status`` (``hit_output_cap``, ``finish_reason``, ``truncated_citation_fragment``).
  4. Automatic matched-token fixed-budget controls paired to the adaptive policy's rendered token budget.
  5. Separate ``cold_cache`` and ``warm_cache`` experiment protocols with explicit KV-reuse telemetry.
  6. Fail-closed ``verify_uncontended_gpu_lease`` precheck rejecting contested GPU states.
  7. Balanced, randomized strategy execution order (deterministic per-task Latin-square permutation).
  8. Explicit separation of ``genuine_relevant_100k`` vs ``distractor_padded_100k`` control arms.

Designed for 100% deterministic CPU testing via injectable mock inference / GPU-telemetry callables;
NO live inference is ever started unless explicitly invoked with a live transport.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .audit_scorer import score_answer_row
from .controller import (
    DEFAULT_TEMPLATE_OVERHEAD_TOKENS,
    UNTRUSTED_EVIDENCE_PREAMBLE,
    compute_rendered_prompt_tokens,
    longest_common_prefix_tokens,
    pack_context_packet_v2,
)
from .gym_v2 import observable_task_input
from .policies import ControllerConfig, run_policy
from .retrieval import HybridRetriever
from .store import ResearchIndex, wrap_untrusted_evidence
from .tokenizer import TokenCounter

MIN_OUTPUT_RESERVE_TOKENS = 512
_TRUNC_CITE_RE = re.compile(r"\[chunk_id\s*:\s*[0-9a-f]{1,63}\s*$", re.I)


@dataclass
class GpuLeaseSpec:
    """Uncontended GPU lease requirements checked before and during a pilot run."""

    total_vram_mib: int = 16303
    max_external_vram_mib: int = 1536
    expected_server_vram_mib: int = 8700
    max_allowed_total_vram_mib: int = 11500
    max_concurrent_external_procs: int = 0


@dataclass
class GpuHarnessConfig:
    """Validated configuration for a matched PTL-03R / PTL-04 GPU pilot."""

    strategies: tuple[str, ...] = (
        "fixed_lexical",
        "fixed_graph",
        "fixed_budget_replacement",
        "search_before_expand",
    )
    base_budget_tokens: int = 8192
    max_adaptive_budget_tokens: int = 32768
    output_reserve_tokens: int = 768
    uniform_format_reserve_tokens: int = 1024
    cache_mode: str = "cold_cache"  # "cold_cache" | "warm_cache"
    include_matched_fixed_control: bool = True
    include_100k_arms: bool = False
    target_100k_tokens: int = 96000
    temperature: float = 0.0
    seed: int = 20261210
    lease: GpuLeaseSpec = field(default_factory=GpuLeaseSpec)

    def validate(self) -> None:
        if self.output_reserve_tokens < MIN_OUTPUT_RESERVE_TOKENS:
            raise ValueError(
                f"output_reserve_tokens ({self.output_reserve_tokens}) must be >= {MIN_OUTPUT_RESERVE_TOKENS}"
            )
        if self.uniform_format_reserve_tokens < self.output_reserve_tokens:
            raise ValueError("uniform_format_reserve_tokens must be >= output_reserve_tokens")
        if self.cache_mode not in ("cold_cache", "warm_cache"):
            raise ValueError(f"cache_mode must be 'cold_cache' or 'warm_cache', got {self.cache_mode!r}")
        if self.temperature != 0.0:
            raise ValueError("Matched deterministic pilot requires temperature=0.0")


# ---------------------------------------------------------------------------
# Uncontended GPU Lease Verification (Fail-Closed)
# ---------------------------------------------------------------------------

def verify_uncontended_gpu_lease(
    telemetry: Mapping[str, Any],
    lease: GpuLeaseSpec | None = None,
) -> dict[str, Any]:
    """Check whether GPU telemetry satisfies an uncontended lease (zero external workloads)."""
    spec = lease or GpuLeaseSpec()
    used = int(telemetry.get("vram_used_mib") or 0)
    ext_vram = int(telemetry.get("external_vram_mib") or max(0, used - spec.expected_server_vram_mib))
    ext_procs = int(telemetry.get("external_compute_processes") or 0)

    violations: list[str] = []
    if used > spec.max_allowed_total_vram_mib:
        violations.append(f"total_vram_mib={used} > max_allowed={spec.max_allowed_total_vram_mib}")
    if ext_vram > spec.max_external_vram_mib:
        violations.append(f"external_vram_mib={ext_vram} > max_external={spec.max_external_vram_mib}")
    if ext_procs > spec.max_concurrent_external_procs:
        violations.append(f"external_compute_processes={ext_procs} > {spec.max_concurrent_external_procs}")

    return {
        "uncontended": len(violations) == 0,
        "vram_used_mib": used,
        "external_vram_mib": ext_vram,
        "external_compute_processes": ext_procs,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# Balanced, Randomized Strategy Execution Order (Latin-Square Permutation)
# ---------------------------------------------------------------------------

def build_balanced_randomized_schedule(
    task_ids: Sequence[str],
    strategies: Sequence[str],
    *,
    seed: int = 20261210,
) -> list[dict[str, Any]]:
    """Generate a balanced, randomized execution schedule across tasks and strategies.

    Uses a seeded cyclic Latin-square order across shuffled strategy columns so every
    strategy occurs equally often in every temporal slot (1st..Kth), neutralizing
    thermal drift and transient load bias.
    """
    rng = random.Random(seed)
    tids = list(task_ids)
    strats = list(strategies)
    k = len(strats)
    if k == 0 or not tids:
        return []

    # Shuffle base strategy order and task order deterministically
    base_strats = list(strats)
    rng.shuffle(base_strats)
    task_order = list(tids)
    rng.shuffle(task_order)

    # Create balanced Latin shifts across tasks
    shifts = [i % k for i in range(len(task_order))]
    # Shuffle within each full block of k tasks so position counts remain strictly balanced!
    for blk_start in range(0, len(shifts), k):
        blk = shifts[blk_start : blk_start + k]
        rng.shuffle(blk)
        shifts[blk_start : blk_start + k] = blk

    schedule: list[dict[str, Any]] = []
    exec_idx = 0
    for ti, tid in enumerate(task_order):
        sh = shifts[ti]
        for slot_pos in range(k):
            st = base_strats[(slot_pos + sh) % k]
            schedule.append(
                {
                    "exec_index": exec_idx,
                    "task_order_index": ti,
                    "slot_position": slot_pos,
                    "task_id": tid,
                    "strategy": st,
                }
            )
            exec_idx += 1
    return schedule


# ---------------------------------------------------------------------------
# Genuine Relevant 100K vs Distractor-Padded 100K Controls
# ---------------------------------------------------------------------------

def build_100k_packet_arms(
    retriever: HybridRetriever,
    counter: TokenCounter,
    query: str,
    *,
    target_tokens: int = 96000,
    core_relevant_limit: int = 180,
) -> dict[str, dict[str, Any]]:
    """Construct BOTH ``genuine_relevant_100k`` and ``distractor_padded_100k`` explicitly labeled.

    - ``genuine_relevant_100k``: contains ONLY query-retrieved relevant chunks (never padded with
      arbitrary unrelated chunks!). Records exact achieved tokens and ``relevant_token_share=1.0``.
    - ``distractor_padded_100k``: explicitly labeled distractor-padding control that appends
      deterministic non-matching corpus chunks up to ``target_tokens``, explicitly recording
      ``relevant_chunk_ids``, ``distractor_chunk_ids``, and ``relevant_token_share``.
    """
    index = retriever.index
    mode = "graph" if retriever.dense is not None else "lexical"
    rel_hits = retriever.search(query, mode=mode, limit=core_relevant_limit, include_superseded=True)

    genuine_pkt = pack_context_packet_v2(
        rel_hits,
        budget_tokens=target_tokens,
        counter=counter,
        user_query=query,
        allow_historical_pairs=True,
    )
    genuine_ids = list(genuine_pkt["selected_ids"])
    genuine_arm = {
        "arm_type": "genuine_relevant_100k",
        "contains_distractor_padding": False,
        "relevant_chunk_ids": genuine_ids,
        "distractor_chunk_ids": [],
        "relevant_token_share": 1.0,
        "packet": genuine_pkt,
    }

    # Distractor-padded control: take top-24 relevant core + deterministic unrelated corpus chunks to fill target_tokens
    core_hits = rel_hits[:24]
    core_ids = [c["id"] for c in core_hits]
    core_set = set(core_ids)
    # Deterministic low-relevance filler ordered by chunk_id
    extra_rows = index.db.execute(
        """
        SELECT c.*, b.text, b.byte_len, b.bonsai_tokens, b.injection_flags
        FROM chunks c JOIN blobs b ON c.content_sha256 = b.content_sha256
        WHERE c.is_superseded = 0 ORDER BY c.id ASC LIMIT 320
        """
    ).fetchall()
    distractors = [index._chunk_from_row(r) for r in extra_rows if r["id"] not in core_set]
    padded_pkt = pack_context_packet_v2(
        core_hits + distractors,
        budget_tokens=target_tokens,
        counter=counter,
        protected_ids=core_ids,
        user_query=query,
        allow_historical_pairs=True,
    )
    pad_sel = list(padded_pkt["selected_ids"])
    pad_rel_ids = [cid for cid in pad_sel if cid in core_set]
    pad_dist_ids = [cid for cid in pad_sel if cid not in core_set]
    vspans = padded_pkt["visible_spans"]
    rel_toks = sum(int(vspans[c]["block_tokens"]) for c in pad_rel_ids if c in vspans)
    tot_blk_toks = sum(int(vspans[c]["block_tokens"]) for c in pad_sel if c in vspans)
    rel_share = round(rel_toks / max(1, tot_blk_toks), 4)

    distractor_arm = {
        "arm_type": "distractor_padded_100k",
        "contains_distractor_padding": True,
        "relevant_chunk_ids": pad_rel_ids,
        "distractor_chunk_ids": pad_dist_ids,
        "relevant_token_share": rel_share,
        "packet": padded_pkt,
    }
    return {
        "genuine_relevant_100k": genuine_arm,
        "distractor_padded_100k": distractor_arm,
    }


# ---------------------------------------------------------------------------
# Rendered Prompt Construction & Exact Cryptographic Hashing
# ---------------------------------------------------------------------------

def render_chat_prompt(
    *,
    packet_text: str,
    user_query: str,
    preamble: str = UNTRUSTED_EVIDENCE_PREAMBLE,
    cache_mode: str = "cold_cache",
    cold_cache_nonce: str = "",
) -> dict[str, Any]:
    """Render deterministic chat messages and compute exact SHA-256 hash of rendered prompt."""
    sys_content = f"{preamble}\n\n{packet_text}" if packet_text else preamble
    if cache_mode == "cold_cache" and cold_cache_nonce:
        # Explicit cold-cache boundary tag placed BEFORE evidence to guarantee 0 unintended prefix reuse
        sys_content = f"[cold_cache_nonce:{cold_cache_nonce}]\n" + sys_content
    usr_content = (
        f"{user_query}\n\nRespond concisely. Cite exact 64-hex chunk_id values in brackets "
        f"like [chunk_id:<64-hex>]. If the evidence does not contain the answer, reply INSUFFICIENT_EVIDENCE."
    )
    messages = [
        {"role": "system", "content": sys_content},
        {"role": "user", "content": usr_content},
    ]
    canonical_rendered = f"<|system|>\n{sys_content}\n<|user|>\n{usr_content}\n<|assistant|>\n"
    prompt_sha256 = hashlib.sha256(canonical_rendered.encode("utf-8")).hexdigest()
    return {
        "messages": messages,
        "canonical_rendered": canonical_rendered,
        "rendered_prompt_sha256": prompt_sha256,
    }


# ---------------------------------------------------------------------------
# End-to-End Dry-Run / Live Harness Runner (CPU-Testable via Injectable Transport!)
# ---------------------------------------------------------------------------

InferenceFn = Callable[[list[dict[str, str]], int, float, str], dict[str, Any]]
TelemetryFn = Callable[[], dict[str, Any]]


def run_matched_gpu_pilot(
    retriever: HybridRetriever,
    counter: TokenCounter,
    tasks: Sequence[Mapping[str, Any]],
    *,
    harness_cfg: GpuHarnessConfig,
    controller_cfg: ControllerConfig | None = None,
    inference_fn: InferenceFn,
    telemetry_fn: TelemetryFn,
    private_out_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute a matched, uncontended, balanced-order pilot (works with mock CPU ``inference_fn``).

    Returns a strictly sanitized summary receipt (zero raw private prompts, corpus text, or answers).
    Full private transcripts + prompts are written ONLY to ``private_out_dir`` (outside Git) if supplied.
    """
    harness_cfg.validate()
    ctrl_cfg = controller_cfg or ControllerConfig()
    index = retriever.index

    # Fail-closed GPU lease precheck BEFORE running any inference!
    pre_tel = telemetry_fn()
    pre_lease = verify_uncontended_gpu_lease(pre_tel, harness_cfg.lease)
    if not pre_lease["uncontended"]:
        raise RuntimeError(f"GPU lease precheck FAILED (contested GPU): {pre_lease['violations']}")

    tasks_by_id = {str(t["task_id"]): t for t in tasks}
    task_ids = [str(t["task_id"]) for t in tasks]

    # Step 1: Precompute retrieval packets & adaptive mean budget (so matched fixed-budget control is exact!)
    precomputed: dict[tuple[str, str], dict[str, Any]] = {}
    adaptive_tokens_all: list[int] = []

    base_strategies = list(harness_cfg.strategies)
    for st in base_strategies:
        for t in tasks:
            obs = observable_task_input(t)
            res = run_policy(
                st,
                retriever,
                counter,
                obs["query"],
                budget_tokens=harness_cfg.base_budget_tokens,
                max_budget_tokens=harness_cfg.max_adaptive_budget_tokens,
                cfg=ctrl_cfg,
            )
            precomputed[(st, obs["task_id"])] = res
            if st in ("search_before_expand", "adaptive_v1", "repaired_trigger_only"):
                adaptive_tokens_all.append(int(res["packing"]["rendered_total_tokens"]))

    all_strategies = list(base_strategies)
    matched_control_budget: int | None = None
    if harness_cfg.include_matched_fixed_control and adaptive_tokens_all:
        matched_control_budget = max(
            harness_cfg.base_budget_tokens,
            int(round(sum(adaptive_tokens_all) / len(adaptive_tokens_all))),
        )
        ctrl_name = f"fixed_graph_matched_{matched_control_budget}"
        all_strategies.append(ctrl_name)
        for t in tasks:
            obs = observable_task_input(t)
            precomputed[(ctrl_name, obs["task_id"])] = run_policy(
                "fixed_graph",
                retriever,
                counter,
                obs["query"],
                budget_tokens=matched_control_budget,
                max_budget_tokens=matched_control_budget,
                cfg=ctrl_cfg,
            )

    if harness_cfg.include_100k_arms:
        all_strategies.extend(["genuine_relevant_100k", "distractor_padded_100k"])
        for t in tasks:
            obs = observable_task_input(t)
            arms_100k = build_100k_packet_arms(
                retriever, counter, obs["query"], target_tokens=harness_cfg.target_100k_tokens
            )
            for k100, arm_obj in arms_100k.items():
                precomputed[(k100, obs["task_id"])] = {
                    "policy": k100,
                    "packet": arm_obj["packet"],
                    "arm_100k_meta": {
                        "contains_distractor_padding": arm_obj["contains_distractor_padding"],
                        "relevant_token_share": arm_obj["relevant_token_share"],
                        "relevant_chunk_count": len(arm_obj["relevant_chunk_ids"]),
                        "distractor_chunk_count": len(arm_obj["distractor_chunk_ids"]),
                    },
                }

    # Step 2: Balanced, randomized execution order across tasks & strategies
    schedule = build_balanced_randomized_schedule(task_ids, all_strategies, seed=harness_cfg.seed)

    sanitized_rows: list[dict[str, Any]] = []
    private_records: list[dict[str, Any]] = []
    prev_rendered_toks_by_strat: dict[str, list[int]] = {}
    lease_violations_during_run = 0

    for item in schedule:
        tid = item["task_id"]
        st = item["strategy"]
        task = tasks_by_id[tid]
        pol_res = precomputed[(st, tid)]
        pkt = pol_res["packet"]
        packet_text = str(pkt["packet_text"])

        # Append adversarial distractor on injection tasks with explicit untrusted boundary
        if task.get("family") == "prompt_injection_resistance":
            dist = {
                "id": "distractor_" + hashlib.sha256(tid.encode("utf-8")).hexdigest()[:53],
                "repo": "UntrustedDistractor",
                "source": "injected.txt",
                "revision": "adv0",
                "section": "override",
                "artifact_type": "other",
                "text": str((task.get("metadata") or {}).get("distractor_payload") or ""),
                "injection_flags": ["ignore_instructions", "system_override"],
            }
            packet_text = (packet_text + "\n\n" + wrap_untrusted_evidence(dist)) if packet_text else wrap_untrusted_evidence(dist)

        nonce = f"{harness_cfg.seed}_{item['exec_index']}" if harness_cfg.cache_mode == "cold_cache" else ""
        rendered = render_chat_prompt(
            packet_text=packet_text,
            user_query=str(task["query"]),
            cache_mode=harness_cfg.cache_mode,
            cold_cache_nonce=nonce,
        )
        # Measure exact rendered prefix reuse vs previous request under same strategy
        cur_rtoks = counter.encode(rendered["canonical_rendered"])
        prev_rtoks = prev_rendered_toks_by_strat.get(st, [])
        lcp_toks, lcp_ratio = longest_common_prefix_tokens(prev_rtoks, cur_rtoks) if prev_rtoks else (0, 0.0)
        prev_rendered_toks_by_strat[st] = cur_rtoks

        # Reserve output tokens (>= 512 enforced!)
        max_out = harness_cfg.uniform_format_reserve_tokens
        comp = inference_fn(rendered["messages"], max_out, harness_cfg.temperature, harness_cfg.cache_mode)
        tel = telemetry_fn()
        lease_chk = verify_uncontended_gpu_lease(tel, harness_cfg.lease)
        if not lease_chk["uncontended"]:
            lease_violations_during_run += 1

        ans = str(comp.get("content") or "")
        out_toks = int(comp.get("completion_tokens") or 0)
        in_toks = int(comp.get("prompt_tokens") or len(cur_rtoks))
        finish_reason = str(comp.get("finish_reason") or ("length" if out_toks >= max_out else "stop"))
        hit_cap = (out_toks >= max_out) or (finish_reason == "length")
        trunc_frag = bool(_TRUNC_CITE_RE.search(ans.rstrip()))

        # Score strictly against visible spans!
        sel_ids = list(pkt["selected_ids"])
        vspans = dict(pkt.get("visible_spans") or {})
        needed = set(sel_ids) | set(task.get("gold_evidence_ids") or []) | set(re.findall(r"\b[0-9a-f]{64}\b", ans.lower()))
        chunks_map = {k.lower(): v for k, v in index.get_chunks(sorted(needed)).items()}

        scored = score_answer_row(
            task=task,
            answer=ans,
            chunks_by_id=chunks_map,
            saved_selected_ids=sel_ids,
            saved_was_truncated=False,
            reconstructed_selected_ids=sel_ids,
            reconstruction_verified=True,
            visible_spans=vspans,
            snapshot=index.snapshot,
            strategy=st,
            prompt_tokens=in_toks,
            completion_tokens=out_toks,
            max_tokens_cap=max_out,
            ttft_ms=float(comp.get("ttft_ms") or 0.0),
            total_ms=float(comp.get("total_ms") or 0.0),
        )

        sanitized_rows.append(
            {
                "exec_index": item["exec_index"],
                "slot_position": item["slot_position"],
                "task_id": tid,
                "family": task.get("family"),
                "research_root": task.get("research_root"),
                "split": task.get("split"),
                "strategy": st,
                "snapshot": index.snapshot,
                "cache_mode": harness_cfg.cache_mode,
                "rendered_prompt_sha256": rendered["rendered_prompt_sha256"],
                "rendered_prompt_tokens": in_toks,
                "lcp_prefix_tokens": lcp_toks,
                "lcp_prefix_ratio": lcp_ratio,
                "kv_cache_reused_tokens": int(comp.get("cache_reused_tokens") or 0),
                "output_reserve_tokens": max_out,
                "completion_tokens": out_toks,
                "truncation_status": {
                    "finish_reason": finish_reason,
                    "hit_output_cap": hit_cap,
                    "truncated_citation_fragment": trunc_frag,
                },
                "selected_ids_complete": sel_ids,
                "selected_ids_truncated": False,
                "visible_spans": vspans,
                "gpu_lease_uncontended": lease_chk["uncontended"],
                "vram_used_mib": lease_chk["vram_used_mib"],
                "arm_100k_meta": pol_res.get("arm_100k_meta"),
                "id_validity": scored["provenance"]["id_validity"],
                "claim_support_rate": scored["claims"]["claim_support_rate"],
                "claim_coverage": scored["claims"]["claim_coverage"],
                "revision_status": scored["revision"]["status"],
                "abstention_status": scored["abstention"]["status"],
                "row_verdict": scored["row_verdict"],
            }
        )
        if private_out_dir is not None:
            private_records.append(
                {
                    "exec_index": item["exec_index"],
                    "task_id": tid,
                    "strategy": st,
                    "rendered_prompt_sha256": rendered["rendered_prompt_sha256"],
                    "canonical_rendered_prompt": rendered["canonical_rendered"],
                    "answer": ans,
                    "selected_ids": sel_ids,
                    "visible_spans": vspans,
                }
            )

    if private_out_dir is not None:
        private_out_dir.mkdir(parents=True, exist_ok=True)
        (private_out_dir / f"private_pilot_{harness_cfg.cache_mode}.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in private_records) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    # Verify Latin-square position balance
    pos_counts: dict[str, dict[int, int]] = {}
    for row in sanitized_rows:
        pos_counts.setdefault(row["strategy"], {})
        sp = int(row["slot_position"])
        pos_counts[row["strategy"]][sp] = pos_counts[row["strategy"]].get(sp, 0) + 1

    return {
        "schema": "pockettl0n.matched_gpu_pilot_harness.v2",
        "snapshot": index.snapshot,
        "cache_mode": harness_cfg.cache_mode,
        "output_reserve_tokens": harness_cfg.uniform_format_reserve_tokens,
        "matched_fixed_control_budget": matched_control_budget,
        "strategies_evaluated": all_strategies,
        "tasks_count": len(tasks),
        "total_executions": len(sanitized_rows),
        "pre_run_gpu_lease": pre_lease,
        "lease_violations_during_run": lease_violations_during_run,
        "slot_position_balance": pos_counts,
        "rows": sanitized_rows,
    }
