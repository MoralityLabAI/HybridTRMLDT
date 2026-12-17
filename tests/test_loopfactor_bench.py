"""Unit tests for LoopFactor-Bench v1 (public aggregator + 2x2 Utilization vs Meta-Learning factorization)."""

from __future__ import annotations

import torch

from research_gym.bpd_steering_bench.models import BenchModelSpec
from research_gym.loopfactor_bench.factored_bench import (
    CELL_NAMES,
    LOOPFACTOR_SEQ_LEN,
    build_loopfactor_bundle,
    build_text_latin_probe_cases,
    enumerate_color_rules,
    evaluate_corridor_reachability,
    partition_color_rules,
    verify_loopfactor_example,
)
from research_gym.loopfactor_bench.models_and_metrics import (
    build_loopfactor_model,
    compute_factor_decomposition,
    evaluate_ttt_meta_adaptation,
)
from research_gym.loopfactor_bench.public_suite import (
    PUBLIC_SUITE_FAMILIES,
    audit_public_suite,
    generate_public_family,
    verify_public_example,
)
from research_gym.trm_foundry.datasets import (
    TOK_EMPTY,
    TOK_GOAL,
    TOK_NODE_BASE,
    TOK_START,
    VOCAB_SIZE,
    collate_examples,
)


def test_public_suite_all_8_families_zero_leakage_and_oracle_parity() -> None:
    audit = audit_public_suite(train_count=48, dev_count=24)
    assert set(audit.keys()) == set(PUBLIC_SUITE_FAMILIES)
    for fam, info in audit.items():
        assert info["oracle_parity"] == 1.0, f"Oracle parity failed for {fam}: {info}"
        assert info["leakage_clean"], f"Split leakage detected for {fam}: {info}"
        assert info["train_n"] > 0 and info["dev_n"] > 0
        # Strict negative control: all-zero dummy sequence MUST fail exact verifier for every family!
        sample_dv = generate_public_family(fam, "dev_eval", 4)
        assert not any(verify_public_example(ex, [0] * len(ex.target_ids)) for ex in sample_dv), (
            f"Dummy all-zero sequence falsely passed verifier for {fam}!"
        )

    cd = generate_public_family("countdown_arith", "dev_eval", 16)
    for ex in cd:
        assert verify_public_example(ex, ex.target_ids)
        bad = list(ex.target_ids)
        bad[7] = 0
        assert not verify_public_example(ex, bad)

    arc_tr = generate_public_family("arc_fewshot_grid", "train", 32)
    arc_dv = generate_public_family("arc_fewshot_grid", "dev_eval", 32)
    assert {e.metadata["rule_name"] for e in arc_tr}.isdisjoint({e.metadata["rule_name"] for e in arc_dv})


def test_color_rule_partition_balance_and_complementary_csp_invariant() -> None:
    rules = enumerate_color_rules()
    assert len(rules) == 256
    parts = partition_color_rules()
    assert len({parts["fixed"], *parts["train"], *parts["dev"], *parts["ood"]}) == 256

    for r in (parts["fixed"], parts["train"][0], parts["ood"][0]):
        assert len(r) == 16 and sum(r) == 8
        for k in range(8):
            assert r[2 * k] + r[2 * k + 1] == 1

    # Verify corridor reachability stops strictly at first blocked color
    rule = parts["fixed"]
    pass_c = [c for c in range(16) if rule[c] == 1]
    blk_c = [c for c in range(16) if rule[c] == 0]
    corr = [TOK_START, TOK_NODE_BASE + pass_c[0], TOK_NODE_BASE + blk_c[0], TOK_GOAL]
    assert evaluate_corridor_reachability(corr, rule, 0) == [1, 1, 0, 0]
    corr[2] = TOK_NODE_BASE + pass_c[1]
    assert evaluate_corridor_reachability(corr, rule, 0) == [1, 1, 1, 1]


def test_loopfactor_bundle_strict_2x2_isolation_and_text_probe() -> None:
    bundle = build_loopfactor_bundle(train_size=160, eval_per_cell=24, n_ttt_rules=3, ttt_support_n=8, ttt_query_n=4)
    assert bundle.audit["clean"]
    assert bundle.audit["train_eval_hash_overlap"] == 0
    assert bundle.audit["train_novel_rule_overlap"] == 0
    assert bundle.audit["oracle_parity"]

    for c_name in CELL_NAMES:
        for ex in bundle.eval_cells[c_name]:
            assert ex.task_id == 0
            assert len(ex.input_ids) == LOOPFACTOR_SEQ_LEN
            ver = verify_loopfactor_example(ex, ex.target_ids)
            assert ver["final_hop_exact"] and ver["trace_exact"]

    # Depths strictly separated: train in {2,4,6,8}, deep in {12,13,14,15}
    assert {ex.metadata["depth"] for ex in bundle.train}.issubset({2, 4, 6, 8})
    assert {ex.metadata["depth"] for ex in bundle.eval_cells["fixed_deep"]}.issubset({12, 13, 14, 15})
    assert {ex.metadata["depth"] for ex in bundle.eval_cells["novel_deep"]}.issubset({12, 13, 14, 15})

    # Partial support masks exactly 4 complementary pair-bits (1 per chosen pair!)
    p_ex = bundle.partial_support_controls["novel_shallow_partial"][0]
    assert sum(1 for tok in p_ex.input_ids[:16] if tok == TOK_EMPTY) == 4
    for k in range(8):
        assert not (p_ex.input_ids[2 * k] == TOK_EMPTY and p_ex.input_ids[2 * k + 1] == TOK_EMPTY)

    txt_cases = build_text_latin_probe_cases(per_cell=4)
    assert set(txt_cases.keys()) == set(CELL_NAMES)
    assert "Transition table" in txt_cases["novel_deep"][0][0]


def test_factor_decomposition_identities_and_model_parity() -> None:
    scores = {
        "fixed_shallow": {1: {"final_hop_exact": 0.95}, 12: {"final_hop_exact": 0.95}},
        "fixed_deep": {1: {"final_hop_exact": 0.50}, 8: {"final_hop_exact": 0.92}, 12: {"final_hop_exact": 0.90}},
        "novel_shallow": {1: {"final_hop_exact": 0.85}, 12: {"final_hop_exact": 0.85}},
        "novel_deep": {1: {"final_hop_exact": 0.50}, 8: {"final_hop_exact": 0.55}, 12: {"final_hop_exact": 0.55}},
    }
    fac = compute_factor_decomposition(
        cell_scores_by_s=scores,
        zero_support_scores={"novel_shallow_k0": {"final_hop_exact": 0.50}, "fixed_deep_k0": {"final_hop_exact": 0.75}},
    )
    assert fac["utilization"]["U_loop_fixed"] == 0.4
    assert fac["utilization"]["U_loop_peak_fixed"] == 0.42
    assert fac["utilization"]["drift_s_max_fixed"] == -0.02
    assert fac["utilization"]["U_loop_novel"] == 0.05
    assert fac["meta_learning"]["M_icl"] == 0.35
    assert fac["coupling"]["I_UxM"] < -0.2

    bundle = build_loopfactor_bundle(train_size=16, eval_per_cell=8, n_ttt_rules=1, ttt_support_n=4, ttt_query_n=4)
    batch = collate_examples(bundle.train[:4])
    for arch, n_layers, ffn in (("non_looped", 3, 96), ("trm", 2, 160), ("ldt", 2, 160)):
        spec = BenchModelSpec(
            name=arch,
            arch_family=arch,
            vocab_size=VOCAB_SIZE,
            max_seq_len=LOOPFACTOR_SEQ_LEN,
            num_tasks=2,
            d_model=64,
            n_layers=n_layers,
            n_heads=4,
            ffn_dim=ffn,
            n_inner=1,
            supervision_steps=2,
        )
        mod = build_loopfactor_model(spec)
        out = mod(
            batch["input_ids"],
            task_ids=batch["task_ids"],
            attn_mask=batch["attn_mask"],
            constraint_mask=batch["constraint_mask"],
            supervision_steps=4,
            capture_states=True,
        )
        assert out.final_logits.shape == (4, LOOPFACTOR_SEQ_LEN, VOCAB_SIZE)

    ttt = evaluate_ttt_meta_adaptation(
        mod,
        bundle.ttt_episodes,
        bundle.eval_cells["fixed_shallow"],
        collate_fn=lambda exs, dev: collate_examples(exs),
        device=torch.device("cpu"),
        eval_s=2,
        ttt_steps=2,
    )
    assert ttt["n_episodes"] == 1
