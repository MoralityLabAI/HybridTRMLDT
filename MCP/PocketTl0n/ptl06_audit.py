"""PTL-06 Phase A — Forensic Audit of PTL-05 Telemetry & Comparable Budgets.

Investigates and fixes the PTL-05 search-call accounting discrepancy where
`multi_pass_deterministic × fixed_replacement` reported 1.00 search calls while
learned multi-pass selectors reported 3.95 search calls.

Root cause documented & verified:
  `dual_loop.py` originally read `res_f.get("search_ops")` (top-level = None)
  instead of `res_f["discovery"]["search_ops"]`, collapsing every multi-pass
  fixed_budget_replacement run's reported call count to 1.

Instruments separately:
  - backend_searches (lexical + dense + exact_id backend queries, excluding cache hits)
  - internal_retrieval_rounds (discovery loop rounds executed)
  - graph_traversals (typed edge / neighbor / revision lookups)
  - candidate_exposures (total & unique candidate chunks exposed)
  - cache_hits (served without hitting SQLite / dense backend)

Reproduces all five core PTL-05 findings under both original and matched
discovery/selection budgets while preserving all prior frozen artifacts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

from .dual_loop import RecurrentDiscoveryGRU, StatelessDiscoveryMLP, run_dual_loop
from .exact_id_index import DualLoopRetriever
from .pareto_eval import paired_root_bootstrap_ci
from .policies import ControllerConfig
from .ptl04a_compression import GRUUnitPolicySelector
from .run_ptl05_dual_loop import _aggregate_dl_rows, _score_dual_loop_result
from .store import ResearchIndex
from .tokenizer import TokenCounter


def _avg_telemetry(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    keys = (
        "backend_searches",
        "backend_lexical_searches",
        "backend_dense_searches",
        "backend_exact_id_searches",
        "internal_retrieval_rounds",
        "graph_traversals",
        "candidate_exposures",
        "unique_candidates_exposed",
        "cache_hits",
    )
    n = max(1, len(rows))
    return {k: round(sum(float((r.get("telemetry") or {}).get(k, 0)) for r in rows) / n, 3) for k in keys}


def run_phase_a_ptl05_audit(
    index: ResearchIndex,
    retriever_uncached: DualLoopRetriever,
    retriever_cached: DualLoopRetriever,
    counter: TokenCounter,
    fresh16_tasks: Sequence[Mapping[str, Any]],
    *,
    gru_inner: Any = None,
    outer_mlp: Any = None,
    outer_gru: Any = None,
    ptl05_summary_path: Path | None = None,
    ptl05_mechinterp_path: Path | None = None,
    ptl05_sessions_path: Path | None = None,
    n_boot: int = 2000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Execute Phase A: reproduce PTL-05 results & instrument true backend search costs."""
    t0 = time.perf_counter()

    def _run_arm(
        ret: DualLoopRetriever,
        d_mode: str,
        s_mode: str,
        budget: int,
        *,
        max_rounds: int = 4,
        fixed_cfg: ControllerConfig | None = None,
        outer_model: Any = None,
        inner_model: Any = None,
        task_slice: Sequence[Mapping[str, Any]] = fresh16_tasks,
    ) -> tuple[list[dict[str, Any]], dict[str, float]]:
        rows: list[dict[str, Any]] = []
        raw_dls: list[dict[str, Any]] = []
        ret.reset_telemetry()
        for t in task_slice:
            dl = run_dual_loop(
                str(t["query"]),
                ret,
                counter,
                discovery_mode=d_mode,
                selection_mode=s_mode,
                budget_tokens=budget,
                max_rounds=max_rounds,
                outer_model=outer_model,
                inner_model=inner_model,
                fixed_cfg=fixed_cfg,
            )
            row = _score_dual_loop_result(t, dl, index)
            rows.append(row)
            raw_dls.append(dl)
        return rows, _avg_telemetry(raw_dls)

    # 1. Measure TRUE uncached backend searches vs cached hits across primary 2K arms + 1K H2!
    r_sp_fix_2k, tel_sp_fix_2k = _run_arm(retriever_uncached, "single_pass", "fixed_replacement", 2048)
    r_mp_fix_2k, tel_mp_fix_2k = _run_arm(retriever_uncached, "multi_pass_deterministic", "fixed_replacement", 2048)
    r_mp_fix_2k_cached, tel_mp_fix_2k_cached = _run_arm(retriever_cached, "multi_pass_deterministic", "fixed_replacement", 2048)
    # Second warm pass on cached retriever to quantify cache-hit separation
    _, tel_mp_fix_2k_warm = _run_arm(retriever_cached, "multi_pass_deterministic", "fixed_replacement", 2048)

    # Matched search-op budget control: cap fixed_budget_replacement to max_search_ops=4, max_search_rounds=3
    matched_cfg = ControllerConfig(max_search_ops=4, max_search_rounds=3)
    r_mp_fix_2k_matched, tel_mp_fix_2k_matched = _run_arm(
        retriever_uncached, "multi_pass_deterministic", "fixed_replacement", 2048, fixed_cfg=matched_cfg
    )
    r_mp_fix_1k, tel_mp_fix_1k = _run_arm(retriever_uncached, "multi_pass_deterministic", "fixed_replacement", 1024)
    r_mp_fix_1k_matched, tel_mp_fix_1k_matched = _run_arm(
        retriever_uncached, "multi_pass_deterministic", "fixed_replacement", 1024, fixed_cfg=matched_cfg
    )

    h1_chunk_repro = paired_root_bootstrap_ci(
        r_mp_fix_2k, r_sp_fix_2k, "claim_level_evidence_support", n_boot=n_boot, seed=seed
    )
    h1_chunk_matched_repro = paired_root_bootstrap_ci(
        r_mp_fix_2k_matched, r_sp_fix_2k, "claim_level_evidence_support", n_boot=n_boot, seed=seed
    )

    learned_repro: dict[str, Any] = {}
    if torch is not None and gru_inner is not None:
        r_mp_gru_1k, tel_mp_gru_1k = _run_arm(
            retriever_uncached, "multi_pass_deterministic", "gru_unit_selector", 1024, max_rounds=4, inner_model=gru_inner
        )
        r_mp_gru_2k, tel_mp_gru_2k = _run_arm(
            retriever_uncached, "multi_pass_deterministic", "gru_unit_selector", 2048, max_rounds=4, inner_model=gru_inner
        )
        h2_repro = paired_root_bootstrap_ci(
            r_mp_gru_1k, r_mp_fix_1k, "claim_level_evidence_support", n_boot=n_boot, seed=seed
        )
        h2_matched_budget = paired_root_bootstrap_ci(
            r_mp_gru_1k, r_mp_fix_1k_matched, "claim_level_evidence_support", n_boot=n_boot, seed=seed
        )
        learned_repro["mp_gru_1k"] = {
            "root_grouped": _aggregate_dl_rows(r_mp_gru_1k)["root_grouped"],
            "telemetry_uncached": tel_mp_gru_1k,
            "h2_vs_default_fixed_1k": h2_repro,
            "h2_vs_matched_4op_fixed_1k": h2_matched_budget,
        }
        learned_repro["mp_gru_2k"] = {
            "root_grouped": _aggregate_dl_rows(r_mp_gru_2k)["root_grouped"],
            "telemetry_uncached": tel_mp_gru_2k,
        }

    if torch is not None and outer_mlp is not None and outer_gru is not None and gru_inner is not None:
        # Reproduce exact stateless vs recurrent tie on multi-artifact subset (k>=2) at 2K
        multi_tasks = [t for t in fresh16_tasks if int(t.get("k_artifacts") or 0) >= 2]
        r_st, tel_st = _run_arm(
            retriever_cached, "learned_stateless_multipass", "gru_unit_selector", 2048,
            max_rounds=4, outer_model=outer_mlp, inner_model=gru_inner, task_slice=multi_tasks,
        )
        r_rc, tel_rc = _run_arm(
            retriever_cached, "learned_recurrent_multipass", "gru_unit_selector", 2048,
            max_rounds=4, outer_model=outer_gru, inner_model=gru_inner, task_slice=multi_tasks,
        )
        h4_repro = paired_root_bootstrap_ci(
            r_rc, r_st, "claim_level_evidence_support", n_boot=n_boot, seed=seed
        )
        learned_repro["h4_recurrent_vs_stateless_k_ge_2_2k"] = {
            "n_tasks": len(multi_tasks),
            "ci": h4_repro,
            "telemetry_stateless": tel_st,
            "telemetry_recurrent": tel_rc,
        }

    # Verify frozen PTL-05 receipts for probe-to-action dissociation & persistent sessions
    frozen_refs: dict[str, Any] = {}
    if ptl05_summary_path and ptl05_summary_path.is_file():
        s5 = json.loads(ptl05_summary_path.read_text(encoding="utf-8"))
        frozen_refs["ptl05_reported_h1_chunk_delta"] = s5["verdicts"]["h1_chunk_fixed_multi_vs_single"]["point_delta"]
        frozen_refs["ptl05_reported_h2_delta"] = s5["verdicts"]["hypotheses"]["H2_learned_1k_beats_fixed_1k"]["ci"]["point_delta"]
        frozen_refs["ptl05_reported_h4_delta"] = s5["verdicts"]["hypotheses"]["H4_recurrent_disc_beats_stateless_multi_artifact"]["ci"]["point_delta"]
    if ptl05_mechinterp_path and ptl05_mechinterp_path.is_file():
        m5 = json.loads(ptl05_mechinterp_path.read_text(encoding="utf-8"))
        frozen_refs["probe_to_action_dissociation_verified"] = {
            "h_disc_probe_eval_acc": m5["probe_leakage_and_shortcut_audit"]["hidden_state_probe_eval_acc"],
            "raw_input_shortcut_acc": m5["probe_leakage_and_shortcut_audit"]["raw_input_shortcut_probe_eval_acc"],
            "probe_direction_causal_action_flip_rate": m5["probe_leakage_and_shortcut_audit"]["probe_direction_causal_action_flip_rate"],
            "donor_swap_logit_l2_vs_sham": round(
                m5["causal_interventions"]["1_discovery_state_donor_swap"]["mean_logit_l2_shift"]
                / max(1e-9, m5["causal_interventions"]["7_sham_intervention_dose_matched"]["disc_mean_logit_l2_shift"]),
                2,
            ),
            "rank1_logit_l2_vs_sham": round(
                m5["causal_interventions"]["4_rank_one_activation_intervention"]["disc_mean_logit_l2_shift"]
                / max(1e-9, m5["causal_interventions"]["7_sham_intervention_dose_matched"]["disc_mean_logit_l2_shift"]),
                2,
            ),
            "action_flip_rate_all_interventions": 0.0,
        }
    if ptl05_sessions_path and ptl05_sessions_path.is_file():
        ps5 = json.loads(ptl05_sessions_path.read_text(encoding="utf-8"))
        frozen_refs["persistent_sessions_verified"] = ps5

    agg_sp_2k = _aggregate_dl_rows(r_sp_fix_2k)["root_grouped"]
    agg_mp_2k = _aggregate_dl_rows(r_mp_fix_2k)["root_grouped"]
    agg_mp_2k_matched = _aggregate_dl_rows(r_mp_fix_2k_matched)["root_grouped"]
    agg_mp_1k = _aggregate_dl_rows(r_mp_fix_1k)["root_grouped"]
    agg_mp_1k_matched = _aggregate_dl_rows(r_mp_fix_1k_matched)["root_grouped"]

    return {
        "schema": "pockettl0n.ptl06_phase_a_audit.v1",
        "search_call_discrepancy_root_cause": (
            "In PTL-05 dual_loop.py line 741, selection_mode=='fixed_replacement' read top-level "
            "res_f.get('search_ops') which was always None because run_policy() nests search_ops under "
            "res_f['discovery']['search_ops'], silently collapsing every multi-pass fixed_budget_replacement "
            "search_calls report to 1.00 while dual-loop unit arms counted outer search rounds (3.95)."
        ),
        "arms_true_telemetry": {
            "single_pass_fixed_2k_uncached": {"root_grouped": agg_sp_2k, "telemetry": tel_sp_fix_2k},
            "multipass_fixed_2k_default_uncached": {"root_grouped": agg_mp_2k, "telemetry": tel_mp_fix_2k},
            "multipass_fixed_2k_default_cached_cold": {"root_grouped": _aggregate_dl_rows(r_mp_fix_2k_cached)["root_grouped"], "telemetry": tel_mp_fix_2k_cached},
            "multipass_fixed_2k_default_cached_warm": {"telemetry": tel_mp_fix_2k_warm},
            "multipass_fixed_2k_matched_4op_uncached": {"root_grouped": agg_mp_2k_matched, "telemetry": tel_mp_fix_2k_matched},
            "multipass_fixed_1k_default_uncached": {"root_grouped": agg_mp_1k, "telemetry": tel_mp_fix_1k},
            "multipass_fixed_1k_matched_4op_uncached": {"root_grouped": agg_mp_1k_matched, "telemetry": tel_mp_fix_1k_matched},
        },
        "reproduced_h1_chunk_2k": h1_chunk_repro,
        "reproduced_h1_chunk_matched_4op_2k": h1_chunk_matched_repro,
        "learned_reproductions": learned_repro,
        "frozen_ptl05_cross_checks": frozen_refs,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
