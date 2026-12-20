"""Unit tests for Loop Gym 03: four-signal correctability, BPD null-space retention, late_only invariance, and Lean 4.19.0 receipts."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from research_gym.loop_gym import horn, model
from research_gym.skill_infusion import correctable, curate, loop03, probe, retention


def _find_lean() -> str | None:
    found = shutil.which("lean")
    if found:
        return found
    for cand in (
        Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0" / "bin" / "lean.exe",
        Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.19.0" / "bin" / "lean",
    ):
        if cand.exists():
            return str(cand)
    return None


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def net():
    torch.manual_seed(31)
    return model.RuleLoop(12, False, "rlt").eval().requires_grad_(False)


@pytest.fixture
def graph():
    r = horn.Rule
    return horn.Graph((r(1), r(2, (0,)), r(3, (2,)), r(4, (1,)), r(4, (3,)), r(4, (1,))), 4)


def test_bpd_nullspace_update_rank_deficient_exact_leak():
    rng = np.random.default_rng(42)
    # Rank-8 X_keep in R^24 -> exact null space of dimension 16
    basis_keep = rng.standard_normal((8, 24))
    X_keep = rng.standard_normal((40, 8)) @ basis_keep
    X_new = rng.standard_normal((16, 24))
    R = rng.standard_normal((16, 24))
    D, info = retention.bpd_nullspace_update(X_keep, X_new, R, ridge_rel=1e-2, rank=4)
    assert D.shape == (24, 24)
    assert info["keep_rank"] == 8
    assert info["null_dim"] == 16
    assert info["keep_leak"] <= 1e-12
    assert info["keep_leak_subspace"] <= 1e-12
    assert retention.keep_leak(X_keep, D) <= 1e-12
    assert info["target_resid_rel"] < 1.0


def test_bpd_nullspace_infusion_and_keep_leak_bound(net, graph):
    ret_graphs = [horn.generate(f"ret-test/{i}", 4) for i in range(6)]
    X_keep = retention.collect_keep_activations(net, ret_graphs, late_only=False)
    assert X_keep.shape == (sum(len(g.rules) for g in ret_graphs) * probe.K, 12)
    X_keep_late = retention.collect_keep_activations(net, ret_graphs, late_only=True)
    assert X_keep_late.shape == (sum(len(g.rules) for g in ret_graphs) * (probe.K - probe.K // 2), 12)

    pair = curate.attempt(graph, [0.1] * 6, 4, [(100, 118, 104), (100, 110, 101)], 5)[0]
    zero = torch.zeros_like(net.out.weight)
    delta_bpd, info = retention.infuse_protected(
        net, zero, [(graph, pair)], mode="bpd_nullspace", X_keep=X_keep, steps=6, min_null_dim=4, rank=4
    )
    assert info["use_bpd"] is True
    assert info["keep_leak_subspace_f64"] <= 1e-12
    assert 0.0 < info["relative_write"] <= probe.RADIUS + 1e-6
    assert torch.linalg.matrix_rank(delta_bpd) <= 4

    delta_late, info_late = retention.infuse_protected(
        net, zero, [(graph, pair)], mode="late_only_bpd", X_keep=X_keep_late, steps=6, min_null_dim=4, rank=4
    )
    assert info_late["late_only"] is True
    assert info_late["keep_leak_subspace_f64"] <= 1e-12
    assert 0.0 < info_late["relative_write"] <= probe.RADIUS + 1e-6


def test_late_only_exact_early_visit_invariance_and_probe_compatibility(net, graph):
    x = model.encode([graph])
    base_out = net(x, probe.K)
    zero = torch.zeros_like(net.out.weight)
    zero_late = retention.apply_protected(net, zero, mode="late_only_bpd")
    assert retention.protected_weights_id(zero_late) == probe.weights_id(net)
    assert torch.equal(zero_late(x, probe.K), base_out)

    # Nonzero bounded delta: visits 0..2 (1-based 1..3) MUST be bit-for-bit identical; visits 3..5 move
    delta = retention.matched_random_sham_delta(net, 0.04 * float(net.out.weight.norm()), seed=7, rank=4)
    late_net = retention.apply_protected(net, delta, mode="late_only_bpd")
    late_out = late_net(x, probe.K)
    split = probe.K // 2
    assert torch.equal(late_out[:split], base_out[:split])
    assert not torch.allclose(late_out[split:], base_out[split:])

    # probe.observe must still satisfy token isolation and terminal-clamp restoration on LateOnlyRuleLoop
    obs = probe.observe(late_net, x, 13)
    assert torch.equal(obs.logits, late_out[-1, :, -3:])
    assert obs.changes["mode"].isfinite().all()


def test_reversible_bundle_rollback_and_tamper_rejection(net, graph, tmp_path):
    base_id = probe.weights_id(net)
    delta = retention.matched_random_sham_delta(net, 0.03 * float(net.out.weight.norm()), seed=99, rank=4)

    for mode in ("bpd_nullspace", "late_only_bpd"):
        path = tmp_path / f"{mode}.npz"
        digests = retention.save_protected(path, net, delta, mode=mode, metadata={"mode": mode})
        assert digests["base_id"] == base_id
        assert digests["net_id"] != base_id

        # Default enable=False MUST return exact frozen base
        off = retention.load_protected(path)
        assert probe.weights_id(off) == base_id
        assert isinstance(off, model.RuleLoop)

        # Explicit enable=True MUST match net_id
        on = retention.load_protected(path, enable=True)
        assert retention.protected_weights_id(on) == digests["net_id"]

        # Tampering with delta or mode MUST fail closed
        with np.load(path, allow_pickle=False) as raw:
            tampered_delta = dict(raw)
            tampered_mode = dict(raw)
        tampered_delta["delta"] = tampered_delta["delta"] * 0.5
        t_path1 = tmp_path / f"{mode}_tamper_delta.npz"
        np.savez(t_path1, **tampered_delta)
        with pytest.raises(ValueError):
            retention.load_protected(t_path1, enable=True)

        tampered_mode["mode"] = np.array("tied" if mode == "late_only_bpd" else "late_only_bpd")
        t_path2 = tmp_path / f"{mode}_tamper_mode.npz"
        np.savez(t_path2, **tampered_mode)
        with pytest.raises(ValueError):
            retention.load_protected(t_path2, enable=True)

    # Excessive write rejected
    too_big = torch.ones_like(net.out.weight)
    with pytest.raises(ValueError, match="excessive write"):
        retention.apply_protected(net, too_big, mode="late_only_bpd")


def test_four_signal_counterfactual_rescue_leaves_model_unchanged(net, graph):
    before = probe.weights_id(net)
    x = model.encode([graph])
    obs = probe.observe(net, x, 17)
    early_t, late_t = correctable.visit_triples(obs)
    cgrt_costs = model.score(net, x, (2, 4))[0].tolist()

    # Unrefuted live action (rule 3) rejected
    pair_live, log_live = correctable.attempt_correctable(
        net, graph, cgrt_costs, 3, early_t[0, 0].tolist(), late_t[0, 0].tolist(),
        cap=6, depth=4, seed=101,
    )
    assert pair_live is None and log_live["status"] == "unrefuted"

    # Refuted dead rival (rule 4) evaluated cleanly with norm-matched sham
    cf = correctable.counterfactual_rescue(net, graph, 3, 4, depth=4, seed=101)
    assert cf["cf_norm"] == pytest.approx(cf["sham_norm"], rel=1e-5, abs=1e-6)
    assert probe.weights_id(net) == before

    # Priority ordering puts strict search rescues ahead of margin-only rescues
    p_margin = correctable.CorrectablePair(
        path=(3, 0), bad=4, world=(1, 4), head=0, visit=6,
        readings=(100, 140, 102), early_readings=(100, 115, 101), late_readings=(100, 140, 102),
        late_dominates=True, competitive=True, base_solved=True, base_expansions=4, base_margin_q=500,
        cf_solved=True, cf_expansions=4, cf_gain_q=900, sham_solved=True, sham_expansions=4, sham_gain_q=100,
        search_rescued=False, rescue_passed=True,
    )
    p_rescue = replace(p_margin, base_solved=False, search_rescued=True, cf_gain_q=600)
    assert correctable.priority_key(p_rescue) > correctable.priority_key(p_margin)


def test_dataset03_disjoint_from_prior_studies():
    cfg = loop03.Settings03(
        namespace="unit-test-lg03",
        seeds=(17,),
        train=12,
        steps=4,
        calibration=4,
        retention_short=4,
        retention_deep=4,
        proposals=8,
        pairs=2,
        evaluation=6,
    )
    data, receipt = loop03.dataset03(cfg, check_prior_disjoint=True)
    assert receipt["overlap_with_loop_gym_02"] == 0
    assert receipt["overlap_with_infusion_gate01"] == 0
    assert receipt["unique_signatures"] == receipt["total_graphs"]
    assert set(data) == {
        "train", "calibration", "retention_short", "retention_deep", "round1", "round2", "short", "deep"
    }


def test_certificates03_zero_sorry_zero_custom_axioms():
    lean_src = Path(correctable.__file__).with_name("Certificates03.lean").read_text(encoding="utf-8")
    assert "sorry" not in lean_src
    assert not re.search(r"^\s*axiom\b", lean_src, flags=re.MULTILINE)


@pytest.mark.skipif(_find_lean() is None, reason="Lean 4.19.0 not installed")
def test_lean_kernel_certifies_signals_and_rejects_forgeries(graph):
    lean = _find_lean()
    assert lean is not None
    valid_pair = correctable.CorrectablePair(
        path=(3, 0),
        bad=4,
        world=(1, 4),
        head=0,
        visit=6,
        readings=(100, 150, 102),
        early_readings=(100, 118, 104),
        late_readings=(100, 150, 102),
        late_dominates=True,
        competitive=True,
        base_solved=False,
        base_expansions=9,
        base_margin_q=-200,
        cf_solved=True,
        cf_expansions=4,
        cf_gain_q=800,
        sham_solved=False,
        sham_expansions=9,
        sham_gain_q=50,
        search_rescued=True,
        rescue_passed=True,
    )
    digest, counts = correctable.certify_03(
        [([(graph, valid_pair)], True, True, True)],
        lean,
        retention_receipts=[("bpd_test", 1.2e-16)],
    )
    assert len(digest) == 64
    assert counts["proof"] == 1
    assert counts["reject"] == 1
    assert counts["probe"] == 1
    assert counts["late"] == 1
    assert counts["rescue"] == 1
    assert counts["retention"] == 1

    # Forged rescue margin (cf_gain_q - sham_gain_q = 13 < 14) MUST be rejected by Lean
    forged_rescue = replace(valid_pair, cf_gain_q=63, sham_gain_q=50)
    with pytest.raises(subprocess.CalledProcessError):
        correctable.certify_03([([(graph, forged_rescue)], True, True, True)], lean)

    # Forged retention leak (2e-12 > 1e-12) MUST be rejected by Lean
    with pytest.raises(subprocess.CalledProcessError):
        correctable.certify_03(
            [([(graph, valid_pair)], True, True, True)],
            lean,
            retention_receipts=[("bad_leak", 2.0e-12)],
        )


def test_checked_in_loop_gym_03_artifacts_and_bundles():
    import gzip
    import hashlib
    import json

    repo = Path(__file__).resolve().parents[1]
    exp = repo / "experiments" / "loop_gym_03"
    summary = json.loads((exp / "summary.json").read_text(encoding="utf-8"))
    plan = json.loads((exp / "plan.json").read_text(encoding="utf-8"))
    assert summary["disjointness"]["overlap_with_loop_gym_02"] == 0
    assert summary["disjointness"]["overlap_with_infusion_gate01"] == 0
    assert summary["decision_gate"]["promotion_authorized"] is False
    assert summary["arms"]["correctable_bpd"]["max_keep_leak_subspace_f64"] <= 1e-12
    assert summary["arms"]["correctable_late_bpd"]["max_keep_leak_subspace_f64"] <= 1e-12
    assert summary["arms"]["correctable_late_bpd"]["early_visit_invariant"] is True
    assert summary["lean"]["training_theorems"]["total_theorems"] > 0
    assert summary["lean"]["evaluation"]["unique_proofs"] > 0

    raw = gzip.decompress((exp / "records.json.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == summary["runtime"]["records_sha256"]
    assert plan["disjointness"] == summary["disjointness"]

    # Verify rollback and opt-in activation on committed reversible bundles
    for arm in ("correctable_bpd", "correctable_late_bpd", "correctable_tied"):
        bpath = exp / "bundles" / f"{arm}-seed17.npz"
        off = retention.load_protected(bpath, enable=False)
        on = retention.load_protected(bpath, enable=True)
        assert isinstance(off, model.RuleLoop)
        assert retention.protected_weights_id(on) != probe.weights_id(off)


def test_zero_personal_path_leaks():
    repo = Path(__file__).resolve().parents[1]
    targets = [
        repo / "research_gym" / "skill_infusion",
        repo / "experiments" / "loop_gym_03",
    ]
    bad_patterns = [
        re.compile("C:" + r"\\Users\\", re.IGNORECASE),
        re.compile("/mnt/" + "c/Users/", re.IGNORECASE),
        re.compile(r"\bpat" + r"ri\b", re.IGNORECASE),
    ]
    leaks = []
    for root in targets:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and p.suffix in {".py", ".md", ".json", ".csv", ".lean"}:
                text = p.read_text(encoding="utf-8", errors="ignore")
                for pat in bad_patterns:
                    if pat.search(text):
                        leaks.append((str(p.relative_to(repo)), pat.pattern))
    assert leaks == [], f"Personal path leaks detected: {leaks}"
