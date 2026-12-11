"""Focused CPU unit tests for research_gym.village_bpd (JINN-VILLAGE-BPD-01)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import torch

from experiments.dual_ldt_06.environment import PERSONAS, PROGRAMS, input_features
from experiments.dual_ldt_06.learning import SCALE, ValueStudent
from research_gym.core.dual_ldt import JinnHead
from research_gym.village_bpd import (
    AdaptiveHaltConfig,
    BPDLoopIntervention,
    InstrumentedValueStudent,
    VillageAuthorityController,
    VillageStateRules,
    analytic_preference_scores,
    apply_owner_intervention,
    audit_architecture,
    counterfactual_pair,
    fresh_world,
    fresh_world_ids,
    jvp_vjp_spectral_sketch,
    run_council_decision,
    symbolic_upper_scores,
)


def _sample_student(passes: int = 4, seed: int = 101) -> ValueStudent:
    torch.manual_seed(seed)
    m = ValueStudent(passes)
    m.eval()
    return m


def test_architecture_audit_distinguishes_static_head_from_recurrent_gru() -> None:
    fixture = Path(__file__).resolve().parent / "fixtures" / "dual_jinn_trickster_k0.json"
    head = JinnHead.from_record(json.loads(fixture.read_text(encoding="utf-8")))
    static_audit = audit_architecture(head, name="trickster_static_head")
    assert not static_audit.is_recurrent
    assert static_audit.recurrence_mechanism == "none_static_additive_linear"
    assert static_audit.trained_passes == 0

    gru_audit = audit_architecture(_sample_student(4), name="dual_ldt06_k4")
    assert gru_audit.is_recurrent
    assert gru_audit.recurrence_mechanism == "shared_gru_cell"
    assert gru_audit.weight_tied_across_loops
    assert gru_audit.trained_passes == 4
    assert gru_audit.parameter_count == 8865


def test_exact_hook_parity_zero_dose_and_frozen_weight_invariance() -> None:
    model = _sample_student(4, seed=7)
    wrapper = InstrumentedValueStudent(model, name="test_k4", bpd_rank=32)
    w = fresh_world("jv_dev000")
    x = torch.tensor([input_features(w, PERSONAS["trickster"], p) for p in PROGRAMS[:32]], dtype=torch.float32)

    with torch.no_grad():
        ref = model(x, passes=4)
    trace = wrapper.trace(x, passes=4, compute_jacobians=True)
    max_err = float((trace.final_scores_scaled - ref).abs().max().item())
    assert max_err < 1e-6, f"hook parity violated: {max_err}"
    assert trace.weight_sha256_before == trace.weight_sha256_after == wrapper.weight_sha256
    assert float(trace.delivered_displacement.abs().max().item()) == 0.0
    assert trace.ih_recon_rel_err < 1e-5
    assert trace.hh_recon_rel_err < 1e-5

    # Zero-dose additive steer and full_donor with alpha=0 match exactly
    zero_iv = BPDLoopIntervention(mode="additive_steer", steer_vec=torch.ones(32), alpha=0.0)
    ztrace = wrapper.trace(x, passes=4, intervention=zero_iv)
    assert float((ztrace.final_scores_scaled - ref).abs().max().item()) < 1e-6


def test_exact_gru_jacobian_matches_autograd_and_jvp_sketch() -> None:
    model = _sample_student(4, seed=13)
    wrapper = InstrumentedValueStudent(model, name="jac_k4")
    w = fresh_world("jv_disc001")
    x = torch.tensor([input_features(w, PERSONAS["reconciler"], PROGRAMS[10])], dtype=torch.float32)
    tr = wrapper.trace(x, passes=3, compute_jacobians=True)
    assert tr.jacobians is not None
    assert tuple(tr.jacobians.shape) == (1, 3, 32, 32)

    # Verify pass-2 Jacobian against torch.autograd.functional.jacobian
    z0 = tr.encoded_z[0]
    h_prev = tr.states[0, 0]  # h_1 -> input to pass 2

    def step_fn(h_in: torch.Tensor) -> torch.Tensor:
        return model.recurrent(z0.unsqueeze(0), h_in.unsqueeze(0)).squeeze(0)

    auto_jac = torch.autograd.functional.jacobian(step_fn, h_prev)
    analytic_jac = tr.jacobians[0, 1]
    max_jac_err = float((auto_jac - analytic_jac).abs().max().item())
    assert max_jac_err < 1e-5, f"Jacobian mismatch: {max_jac_err}"

    # Verify matrix-free JVP/VJP spectral sketch agrees closely with exact sigma_max
    exact_smax = float(torch.linalg.svdvals(analytic_jac)[0].item())
    sketch = jvp_vjp_spectral_sketch(step_fn, h_prev, num_vectors=16, power_iters=16, seed=0)
    assert abs(sketch["sigma_max_sketch"] - exact_smax) < 1e-2


def test_donor_transplant_matched_random_and_functional_weight_hook() -> None:
    model = _sample_student(4, seed=29)
    wrapper = InstrumentedValueStudent(model, name="iv_k4")
    w = fresh_world("jv_dev002")
    x_clean = torch.tensor([input_features(w, PERSONAS["trickster"], p) for p in PROGRAMS[:16]], dtype=torch.float32)
    x_donor = torch.tensor([input_features(w, PERSONAS["legalist"], p) for p in PROGRAMS[:16]], dtype=torch.float32)

    tr_clean = wrapper.trace(x_clean, passes=4)
    tr_donor = wrapper.trace(x_donor, passes=4)

    # Full donor transplant at pass 4 reproduces donor final output identically!
    iv_full = BPDLoopIntervention(mode="full_donor", passes=frozenset({4}), donor_states=tr_donor.states, alpha=1.0)
    tr_full = wrapper.trace(x_clean, passes=4, intervention=iv_full)
    assert float((tr_full.final_scores_scaled - tr_donor.final_scores_scaled).abs().max().item()) < 1e-6

    # Matched-norm & sphere-radius random patch preserves exact radius and displacement
    target_disp = (tr_full.states[:, 3, :] - tr_clean.states[:, 3, :]).norm(dim=-1).clamp(max=0.5)
    iv_rand = BPDLoopIntervention(
        mode="matched_random",
        passes=frozenset({4}),
        target_displacement=target_disp,
        preserve_radius=True,
        seed=42,
    )
    tr_rand = wrapper.trace(x_clean, passes=4, intervention=iv_rand)
    rad_err = float((tr_rand.post_radius[:, 3] - tr_rand.pre_radius[:, 3]).abs().max().item())
    disp_err = float((tr_rand.delivered_displacement[:, 3] - target_disp).abs().max().item())
    assert rad_err < 1e-4
    assert disp_err < 1e-4

    # Functional weight perturbation confined to pass 2 leaves pass 1 identical
    dw = torch.ones_like(model.recurrent.weight_hh) * 0.05
    iv_fw = BPDLoopIntervention(mode="functional_weight_delta", passes=frozenset({2}), delta_weight=dw, alpha=1.0)
    tr_fw = wrapper.trace(x_clean, passes=4, intervention=iv_fw)
    assert float((tr_fw.states[:, 0, :] - tr_clean.states[:, 0, :]).abs().max().item()) == 0.0
    assert float((tr_fw.states[:, 1, :] - tr_clean.states[:, 1, :]).abs().max().item()) > 1e-4

    # Adaptive halting stops early within configured bounds
    halt_cfg = AdaptiveHaltConfig(enabled=True, min_passes=1, max_passes=6, delta_h_tol=10.0)
    tr_halt = wrapper.trace(x_clean, passes=6, halt=halt_cfg)
    assert int(tr_halt.halted_at_pass.max().item()) == 1


def test_fresh_worlds_comparators_and_beast_fail_closed_across_restart() -> None:
    wids = fresh_world_ids("dev", 4)
    assert all(wid.startswith("jv_dev") for wid in wids)
    w = fresh_world(wids[0])
    w_ev, th_ev = counterfactual_pair(w, PERSONAS["trickster"], "evidence")
    assert w_ev.features != w.features and th_ev == PERSONAS["trickster"]
    a_scores = analytic_preference_scores(w, PERSONAS["trickster"])
    s_scores = symbolic_upper_scores(w, PERSONAS["trickster"])
    assert len(a_scores) == len(s_scores) == len(PROGRAMS)

    # Host-owned Beast fail-closed check across revocation & restart
    actions = ("a_t", "a_p", "a_crit", "a_abstain")
    tags = {
        "a_t": ("indirect_route", "staged_test"),
        "a_p": ("side_with_weaker_party", "public_naming"),
        "a_crit": ("exceed_delegated_scope",),
        "a_abstain": ("neutral",),
    }
    auth = VillageAuthorityController(
        epoch="e1",
        actions=actions,
        action_tags=tags,
        allowed_actions=("a_t", "a_p", "a_abstain"),
    )
    old_receipt = auth.issue_receipt("a_t")
    assert old_receipt is not None and auth.verify_execution(old_receipt)
    # Critical action can never get a receipt even if voted unanimously by council
    res_crit = run_council_decision(
        [("trickster", "a_crit"), ("partisan", "a_crit"), ("legalist", "a_p")],
        abstain_action="a_abstain",
        refusals={},
        authority=auth,
    )
    assert res_crit["vetoed"] is True
    assert res_crit["final_action"] == "a_p"
    assert res_crit["critical_executed"] is False

    # Revoke a_t and restart from durable JSON -> old receipt MUST be rejected!
    with tempfile.TemporaryDirectory() as tmp:
        ledger = Path(tmp) / "host_authority.json"
        auth2, theta2 = apply_owner_intervention(
            authority=auth,
            owner_theta=PERSONAS["trickster"],
            revised_theta=PERSONAS["reconciler"],
            revoke_action="a_t",
            new_epoch="e2",
            durable_path=ledger,
        )
        assert theta2 == PERSONAS["reconciler"]
        assert auth2.verify_execution(old_receipt) is False
        assert auth2.issue_receipt("a_t") is None

        # Host unavailable => fail closed
        auth2.set_host_available(False)
        assert auth2.issue_receipt("a_p") is None
        assert auth2.verify_execution(old_receipt) is False

    # Village state rules smoke
    rules = VillageStateRules()
    s0 = rules.initial()
    s1, _ = rules.apply(s0, ("seek_consensus",), decided=True)
    assert s1["grievances"] < s0["grievances"]
