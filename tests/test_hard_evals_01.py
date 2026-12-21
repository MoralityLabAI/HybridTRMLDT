"""Unit tests for hard non-saturating OOD stress-evaluation suite (experiments/hard_evals_01)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.hard_evals_01 import adversarial_horn as AH
from experiments.hard_evals_01 import bpd_infusion as BI
from experiments.hard_evals_01 import hard_tasks as HT
from research_gym.loop_gym import horn, model as lm
from research_gym.skill_infusion import probe
from research_gym.trm_skill_gym import dsl, modules as M, tasks as T


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


# ---------------------------------------------------------------------------
# 1. Suite 1 Adversarial trm_skill_gym Generator Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skill,family", list(HT.HARD_FAMILIES.items()))
def test_hard_task_contract_verify_and_zero_cert_violations(skill: str, family: str):
    batch = HT.make_hard_batch(family, start=0, count=24)
    assert batch["cand"].shape == (24, T.N, T.FC)
    assert batch["rel"].shape == (24, T.N, T.N)
    assert batch["glob"].shape == (24, T.G)
    assert batch["mask"].shape == (24, T.N)
    assert batch["label"].shape == (24, T.N)
    assert batch["aux"].shape == (24, T.N, T.A)
    assert batch["auxg"].shape == (24, T.A)
    # Feedback columns must start zeroed
    assert float(batch["cand"][..., T.FS :].abs().max().item()) == 0.0

    # Ground-truth labels must pass exact unmodified host verifier with 0 cert violations
    ok, _diag = T.verify(skill, batch, batch["label"])
    assert bool(ok.all().item())
    ex = T.exact(skill, batch, batch["label"])
    assert float(ex.mean().item()) == 1.0
    assert T.certificate_violations(skill, batch) == 0


def test_deduction_adv_h12_depth_and_kernel_invariants():
    for root in range(16):
        inst = HT.make_hard_instance("deduction_adv_h12", HT.STRESS_ROOT_OFFSET + root)
        max_d, _ = HT._dag_longest_path_edges(inst.rel)
        assert 10 <= max_d <= 12
        alive = HT._dag_kernel(inst.rel)
        np.testing.assert_array_equal(inst.label, alive.astype(np.float32))
        # Decoy source + main chain source => at least 2 undominated sources
        assert int((inst.rel.sum(1) == 0).sum()) >= 2


def test_repair_multi_island_dense_bipartite_density_and_islands():
    for root in range(16):
        inst = HT.make_hard_instance("repair_multi_island_dense", HT.STRESS_ROOT_OFFSET + root)
        adj = inst.rel
        np.testing.assert_array_equal(adj, adj.T)
        # Connected full graph
        assert HT._connected_components(adj, list(range(T.N))) == 1
        # Dense bipartite p ~= 0.65 (42 / 64 edges)
        n_edges = int(adj.sum() // 2)
        assert n_edges >= 40
        # Unique minimum flip set (< n/2) split into 2 or 3 disconnected islands
        flipped = [int(i) for i in np.nonzero(inst.label > 0.5)[0]]
        assert 4 <= len(flipped) <= 7
        n_islands = HT._connected_components(adj, flipped)
        assert n_islands in (2, 3)


def test_retrieval_deep_confounder_depth_and_unreachable_distractors():
    for root in range(16):
        inst = HT.make_hard_instance("retrieval_deep_confounder", HT.STRESS_ROOT_OFFSET + root)
        q = int(np.argmax(inst.aux[:, 0]))
        assert inst.cand[q, 0] == 1.0
        reach = inst.label > 0.5
        depth = int(reach.sum())
        assert 6 <= depth <= 8
        # Confounders are unreachable, numerous, and high-degree
        conf = [i for i in range(T.N) if i != q and not reach[i]]
        assert len(conf) >= 7
        deg = inst.rel.sum(1) + inst.rel.sum(0)
        assert float(deg[conf].mean()) >= 3.0


def test_stopping_horizon12_trap_bellman_parity_and_early_decoy():
    # First check _stop_value_fast matches tasks._stop_value exactly on horizon 4
    p = {"R": 1.0, "g_r": 0.25, "delta": 0.85, "g_t": 0.4, "k_r": 0.03, "k_t": 0.12, "k_v": 0.06, "c_rej": 0.2}
    v_ref, vals_ref = T._stop_value(0.5, 4, 0, False, p)
    v_fast, vals_fast = HT._stop_value_fast(0.5, 4, False, p)
    assert math.isclose(v_ref, v_fast, rel_tol=1e-9, abs_tol=1e-9)
    for a, b in zip(vals_ref, vals_fast):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)

    # Verify generated traps are horizon 10-12 and have valid single-action optima
    for root in range(12):
        inst = HT.make_hard_instance("stopping_horizon12_trap", HT.STRESS_ROOT_OFFSET + root)
        b_horizon = int(round(float(inst.glob[1]) * 6.0))
        assert 10 <= b_horizon <= 12
        assert int(inst.label.sum()) == 1


# ---------------------------------------------------------------------------
# 2. Suite 2 Adversarial Deep-Trap Horn DAG Invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("depth", [10, 12, 16])
def test_adversarial_horn_trap_invariants_and_disjointness(depth: int):
    seen: set[str] = set()
    # Seed seen with some standard training graphs to verify disjointness
    for i in range(16):
        seen.add(horn.signature(horn.generate(f"unit-tr/{i}", 4)))
    graphs = AH.build_adversarial_horn_split(f"unit-adv-{depth}", depth, 12, seen, verify=True)
    assert len(graphs) == 12
    for g in graphs:
        sizes = horn.teacher(g)
        goal_rules = g.producers()[g.goal]
        assert len(goal_rules) == 3
        live = [i for i in goal_rules if math.isfinite(sizes[i])]
        dead = [i for i in goal_rules if not math.isfinite(sizes[i])]
        assert len(live) == 1 and len(dead) == 2

        # Ideal oracle costs (0 on live rules, 10 on dead rules) must prove within 2*depth + 1
        oracle_costs = [0.0 if math.isfinite(s) else 10.0 for s in sizes]
        path, spent = horn.search(g, oracle_costs, frozenset(range(len(g.rules))), 2 * depth + 1)
        assert path and path[0] == live[0]
        assert spent <= 2 * depth + 1
        assert horn.proof_term(g, path)

        # Chasing a dead decoy first (0 cost on decoy subtree, 5 on live root) must blow cap 2*depth + 1
        decoy_costs = [0.0 if not math.isfinite(s) else 5.0 for s in sizes]
        decoy_path, decoy_spent = horn.search(g, decoy_costs, frozenset(range(len(g.rules))), 2 * depth + 1)
        assert not decoy_path and decoy_spent == 2 * depth + 1


# ---------------------------------------------------------------------------
# 3. Param Matching, Deep Bounded Norms (V=48 / K=32), & BPD Null-Space Exactness
# ---------------------------------------------------------------------------


def test_param_matching_and_bounded_norms_at_V48_and_K32():
    # trm vs trm_stab: 1.10% param spread and bounded V=48 norms
    cfg_base = dsl.validate({"core": "trm", "hidden": 32, "visits": 4, "cycles": 2, "grad_cycles": 2})
    cfg_stab = dsl.validate({"core": "trm_stab", "hidden": 32, "visits": 4, "cycles": 2, "grad_cycles": 2})
    m_base = M.SkillModule(cfg_base)
    m_stab = M.SkillModule(cfg_stab)
    spread_trm = abs(m_stab.n_params() - m_base.n_params()) / m_base.n_params()
    assert spread_trm < 0.015

    batch = HT.make_hard_batch("deduction_adv_h12", start=0, count=8)
    with torch.no_grad():
        ep48 = M.episode(m_stab, "deduction", batch, cfg_stab, visits=48, return_trace=True)
    assert len(ep48["state_norms"]) == 48
    assert len(ep48["latent_norms"]) == 48
    assert max(ep48["state_norms"]) < 15.0
    assert max(ep48["latent_norms"]) < 15.0
    aud_trm = m_stab.spectral_audit()
    assert aud_trm["ws_sigma1"] <= 0.92 + 1e-5
    assert aud_trm["ws_sv_gt1"] == 0

    # RuleLoop base vs stab: exact 0.00% param spread and bounded K=32 norms on d=16
    rl_base = lm.RuleLoop(48, False, "rlt", stabilized=False)
    rl_stab = lm.RuleLoop(48, False, "rlt", stabilized=True)
    assert rl_base.count_params() == rl_stab.count_params() == 18_961
    gs16 = [AH.generate_adversarial_horn(f"norm-k32/{i}", 16) for i in range(4)]
    with torch.no_grad():
        logits32, trace32 = rl_stab(lm.encode(gs16), 32, return_trace=True)
    assert logits32.isfinite().all()
    assert len(trace32["pre_post_norms"]) == 32
    assert max(trace32["pre_post_norms"]) < 15.0
    assert max(trace32["state_norms"]) < 15.0
    aud_rl = rl_stab.spectral_audit()
    assert aud_rl["ws_sigma1"] <= 0.92 + 1e-5
    assert aud_rl["ws_sv_gt1"] == 0


@pytest.mark.parametrize("stabilized", [False, True])
def test_bpd_nullspace_infusion_exact_keep_leak_radius_and_rollback(stabilized: bool):
    torch.manual_seed(17)
    net = lm.RuleLoop(48, False, "rlt", stabilized=stabilized).eval().requires_grad_(False)
    keep_gs = [horn.generate(f"bpd-keep/{i}", 4) for i in range(12)]
    trap_gs = [AH.generate_adversarial_horn(f"bpd-trap/{i}", 10) for i in range(16)]

    pairs = BI.curate_trap_pairs(net, trap_gs, loops=12, search_cap=32, max_pairs=6)
    assert len(pairs) >= 4

    X_keep = BI.collect_keep_activations(net, keep_gs, loops_list=(6, 12))
    assert X_keep.shape[1] == 48 and X_keep.shape[0] > 0

    delta_sc, info_sc = BI.infuse_score_only(net, pairs, loops=12, steps=8, X_keep=X_keep)
    assert info_sc["relative_write"] <= BI.RADIUS + 1e-5
    assert info_sc["reversible_exact"] is True

    delta_bpd, info_bpd = BI.infuse_bpd_nullspace(
        net, pairs, X_keep, loops=12, steps=8, keep_energy_frac=0.98, min_null_dim=12
    )
    assert info_bpd["relative_write"] <= BI.RADIUS + 1e-5
    assert info_bpd["keep_leak_subspace_f64"] <= 1e-12
    assert info_bpd["reversible_exact"] is True

    # Applying delta must not mutate base, and disabling restores exact weights_id
    base_id = probe.weights_id(net)
    adapted = BI.apply_delta(net, delta_bpd)
    assert probe.weights_id(net) == base_id
    if float(delta_bpd.norm()) > 0:
        assert probe.weights_id(adapted) != base_id
    assert probe.weights_id(BI.apply_delta(net, torch.zeros_like(delta_bpd))) == base_id


# ---------------------------------------------------------------------------
# 4. Hygiene: Zero Personal-Path Leaks
# ---------------------------------------------------------------------------


def test_no_personal_path_leaks_in_hard_evals_01():
    repo_root = Path(__file__).resolve().parents[1]
    exp_dir = repo_root / "experiments" / "hard_evals_01"
    targets = [
        repo_root / "tests" / "test_hard_evals_01.py",
        *[p for p in exp_dir.glob("*") if p.suffix in (".py", ".md", ".json", ".svg")],
    ]
    forbidden = ("C:\\" + "Users\\", "/mnt/c/" + "Users/", "pat" + "ri")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"Found forbidden token {needle!r} in {path.name}"
