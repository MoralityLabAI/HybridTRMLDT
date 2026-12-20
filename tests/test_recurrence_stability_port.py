"""Unit tests for Arm 4B recurrence stability port across HybridTRMLDT cores."""
from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from research_gym.core.hybrid import HybridMode
from research_gym.core.recurrence_stability import (
    DEFAULT_MAX_WS_SIGMA,
    ContractiveAdapter,
    RMSNorm,
    takase_out_scale,
)
from research_gym.core.typed_soundness import SoundnessType
from research_gym.envs.coupled_storyworld import CoupledStoryworldEnv, StoryState
from research_gym.loop_gym import horn, model as loop_model
from research_gym.neural.rollout import StoryExample, action_candidate_state, oracle_action, train_proposer
from research_gym.neural.trm import TRMProposer
from research_gym.skill_infusion import probe, skill
from research_gym.trm_skill_gym import dsl
from research_gym.trm_skill_gym import modules as M
from research_gym.trm_skill_gym import tasks as T
from research_gym.trm_skill_gym import train as TR


@pytest.fixture(scope="module", autouse=True)
def _single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


# ---------------------------------------------------------------------------
# 1. Shared Primitives
# ---------------------------------------------------------------------------


def test_rmsnorm_bf16_safe_and_unit_rms():
    norm = RMSNorm(16)
    x_fp32 = torch.randn(4, 5, 16) * 10.0
    y_fp32 = norm(x_fp32)
    rms = y_fp32.pow(2).mean(dim=-1).sqrt()
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-4, rtol=1e-4)

    x_bf16 = x_fp32.to(torch.bfloat16)
    y_bf16 = norm(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    assert y_bf16.isfinite().all()


def test_contractive_adapter_identity_init_and_ws_cap():
    torch.manual_seed(0)
    adapter = ContractiveAdapter(32, ws_init_scale=0.75, we_init_scale=0.50, init_mode="identity")
    audit = adapter.spectral_audit()
    assert audit["ws_sigma1"] <= DEFAULT_MAX_WS_SIGMA + 1e-5
    assert audit["ws_sv_gt1"] == 0

    # Push W_s well above 1.0 and verify hard singular-value projection
    with torch.no_grad():
        adapter.weight[:, :32].mul_(3.0)
    pre = adapter.enforce_ws_cap(max_sigma=0.92)
    assert pre > 1.5
    post = adapter.spectral_audit()
    assert post["ws_sigma1"] <= 0.92 + 1e-5
    assert post["ws_sv_gt1"] == 0


def test_takase_out_scale_formula():
    assert math.isclose(takase_out_scale(12), 1.0 / math.sqrt(24.0))
    assert math.isclose(takase_out_scale(16), 1.0 / math.sqrt(32.0))
    assert math.isclose(takase_out_scale(1), 1.0 / math.sqrt(2.0))


# ---------------------------------------------------------------------------
# 2. Port A: Stabilized RuleLoop
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [12, 24, 48])
@pytest.mark.parametrize("molt", [False, True])
@pytest.mark.parametrize("feedback", ["direct", "rlt"])
def test_ruleloop_param_matched_and_spectral_cap(width, molt, feedback):
    torch.manual_seed(17)
    base = loop_model.RuleLoop(width, molt, feedback, stabilized=False)
    torch.manual_seed(17)
    stab = loop_model.RuleLoop(width, molt, feedback, stabilized=True)

    p_base = base.count_params()
    p_stab = stab.count_params()
    rel_spread = abs(p_stab - p_base) / p_base
    assert rel_spread < 0.03, (width, p_base, p_stab, rel_spread)

    assert base.spectral_audit()["has_adapter"] is False
    audit = stab.spectral_audit()
    assert audit["has_adapter"] is True
    assert audit["ws_sigma1"] <= 0.92 + 1e-5
    assert audit["ws_sv_gt1"] == 0


def test_ruleloop_default_backward_compatibility():
    g = horn.generate("compat-root/0", 4)
    x = loop_model.encode([g])
    torch.manual_seed(42)
    net_default = loop_model.RuleLoop(24, False, "rlt")
    torch.manual_seed(42)
    net_explicit = loop_model.RuleLoop(24, False, "rlt", stabilized=False)
    assert list(net_default.state_dict().keys()) == [
        "embed.weight",
        "query.weight",
        "kv.weight",
        "out.weight",
        "norm.weight",
        "norm.bias",
        "ff.0.weight",
        "ff.0.bias",
        "ff.2.weight",
        "ff.2.bias",
        "post.weight",
        "post.bias",
        "head.weight",
        "head.bias",
    ]
    torch.testing.assert_close(net_default(x, 6), net_explicit(x, 6))


@pytest.mark.parametrize("molt", [False, True])
@pytest.mark.parametrize("feedback", ["direct", "rlt", "matched_damping"])
def test_ruleloop_stabilized_gradients_causality_and_deep_norms(molt, feedback):
    r = horn.Rule
    example = horn.Graph((r(1), r(2), r(3, (0,)), r(4, (3,)), r(4, (1, 2))), 4)
    short = horn.Graph(example.rules[:3], 3)

    torch.manual_seed(29)
    net = loop_model.RuleLoop(24, molt, feedback, stabilized=True)

    # Causality / no padding leak
    single = net(loop_model.encode([short]), 5)
    batch = net(loop_model.encode([short, example]), 5)
    torch.testing.assert_close(single[:, 0], batch[:, 0, :3])
    torch.testing.assert_close(single[:, 0], batch[:, 1, :3])

    # Gradients flow to all parameters and enforce_stability keeps ||W_s||_2 <= 0.92
    x = loop_model.encode([example])
    y = loop_model.labels([example])
    opt = torch.optim.AdamW(net.parameters(), lr=0.05)
    opt.zero_grad()
    out = net(x, 6)
    loop_model.loss(out, y).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
    opt.step()
    net.enforce_stability(0.92)
    audit = net.spectral_audit()
    assert audit["ws_sigma1"] <= 0.92 + 1e-5
    assert audit["ws_sv_gt1"] == 0

    # Bounded norms at deep K=24
    with torch.no_grad():
        logits24, trace = net(x, 24, return_trace=True)
    assert logits24.isfinite().all()
    assert len(trace["state_norms"]) == 24
    assert max(trace["state_norms"]) < 25.0


def test_ruleloop_stabilized_compatible_with_skill_infusion_probe():
    r = horn.Rule
    graph = horn.Graph((r(1), r(2, (0,)), r(3, (2,)), r(4, (1,)), r(4, (3,)), r(4, (1,))), 4)
    torch.manual_seed(7)
    net = loop_model.RuleLoop(12, False, "rlt", stabilized=True).requires_grad_(False)
    x = loop_model.encode([graph])
    obs = probe.observe(net, x, 10)
    assert obs.logits.shape == (1, 3)
    assert obs.changes["mode"].isfinite().all()
    zero = torch.zeros(12, 4)
    assert probe.weights_id(skill.apply(net, zero)) == probe.weights_id(net)


# ---------------------------------------------------------------------------
# 3. Port B: Stabilized trm_skill_gym Core (`trm_stab`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"hidden": 32, "aggregation": "relation+mean", "mixer_layers": 1, "state_partition": "shared"},
        {"hidden": 48, "aggregation": "relation+mean", "mixer_layers": 1, "state_partition": "shared"},
        {"hidden": 64, "aggregation": "relation+mean", "mixer_layers": 1, "state_partition": "shared"},
        {"hidden": 32, "aggregation": "relation+mean", "mixer_layers": 2, "state_partition": "shared"},
        {"hidden": 32, "aggregation": "relation+mean", "mixer_layers": 1, "state_partition": "split"},
        {"hidden": 32, "aggregation": "relation", "mixer_layers": 1, "state_partition": "shared"},
    ],
)
def test_trm_stab_param_matched_to_trm(overrides):
    cfg_base = dsl.validate({"core": "trm", **overrides})
    cfg_stab = dsl.validate({"core": "trm_stab", **overrides})
    assert dsl.implementation_label(cfg_stab) == "stabilized_trm_update"
    p_base = M.SkillModule(cfg_base).n_params()
    p_stab = M.SkillModule(cfg_stab).n_params()
    rel_spread = abs(p_stab - p_base) / p_base
    assert rel_spread < 0.03, (overrides, p_base, p_stab, rel_spread)


@pytest.mark.parametrize("aggregation", ["pointwise", "set_mean", "relation", "attention", "relation+mean"])
def test_trm_stab_all_aggregations_and_deep_visit_norms(aggregation):
    torch.manual_seed(17)
    cfg = dsl.validate({"core": "trm_stab", "hidden": 32, "aggregation": aggregation, "visits": 3})
    model = M.SkillModule(cfg)
    batch = T.make_batch("deduction", T.FAMILIES["deduction"]["dev"], "train", 0, 16)
    with torch.no_grad():
        out = M.episode(model, "deduction", batch, cfg, visits=24, return_trace=True)
    assert len(out["logits"]) == 24
    assert len(out["state_norms"]) == 24
    assert len(out["latent_norms"]) == 24
    assert all(math.isfinite(v) for v in out["state_norms"])
    assert max(out["state_norms"]) < 25.0
    assert max(out["latent_norms"]) < 25.0
    audit = model.spectral_audit()
    assert audit["has_adapter"] is True
    assert audit["ws_sigma1"] <= 0.92 + 1e-5
    assert audit["ws_sv_gt1"] == 0


def test_trm_stab_training_enforces_spectral_cap_and_freeze_core():
    pool = T.make_batch("deduction", T.FAMILIES["deduction"]["dev"], "train", 0, 128)
    cfg = dsl.validate({"core": "trm_stab", "hidden": 32, "lr": 5e-3})
    model, info = TR.train_module("deduction", cfg, 25, 17, pool)
    assert info["steps"] == 25
    assert "spectral_audit" in info
    assert info["spectral_audit"]["ws_sigma1"] <= 0.92 + 1e-5
    assert info["spectral_audit"]["ws_sv_gt1"] == 0

    # Verify freeze_core freezes stability adapters too
    frozen_model, _ = TR.train_module(
        "deduction", cfg, 5, 17, pool, init_state=model.state_dict(), freeze_core=True
    )
    torch.testing.assert_close(frozen_model.adapter_z.weight, model.adapter_z.weight)
    torch.testing.assert_close(frozen_model.adapter_y.weight, model.adapter_y.weight)


# ---------------------------------------------------------------------------
# 4. Port C: Stabilized neural.TRMProposer
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("latent_dim", [64, 256])
def test_trm_proposer_stabilized_param_match_and_deep_norms(latent_dim):
    torch.manual_seed(17)
    base = TRMProposer(latent_dim=latent_dim, recurrence_steps=6, stabilized=False)
    torch.manual_seed(17)
    stab = TRMProposer(latent_dim=latent_dim, recurrence_steps=6, stabilized=True)

    rel_spread = abs(stab.count_params() - base.count_params()) / base.count_params()
    assert rel_spread < 0.03, (latent_dim, base.count_params(), stab.count_params(), rel_spread)

    audit = stab.spectral_audit()
    assert audit["has_adapter"] is True
    assert audit["ws_sigma1"] <= 0.92 + 1e-5
    assert audit["ws_sv_gt1"] == 0

    candidates = action_candidate_state()
    features = stab.features_from("secret_ending", candidates, StoryState(0, 1, 2, 1))
    with torch.no_grad():
        out24 = stab(features, recurrence_steps=24)
    assert out24.latents.shape == (1, 24, latent_dim)
    norms = out24.latents.float().norm(dim=-1)
    assert norms.isfinite().all()
    assert float(norms.max().item()) < 3.0 * math.sqrt(latent_dim)

    proposal, latents = stab.propose(
        "secret_ending",
        candidates,
        StoryState(0, 1, 2, 1),
        return_latents=True,
        force_mode=HybridMode.DEDUCE,
    )
    assert latents.shape == (6, latent_dim)
    assert proposal.metadata["selected_action"] in candidates.domains["action"]


def test_trm_proposer_stabilized_training_preserves_ws_cap():
    torch.manual_seed(19)
    model = TRMProposer(latent_dim=32, recurrence_steps=4, stabilized=True)
    env = CoupledStoryworldEnv()
    examples = [
        StoryExample(
            episode_id=f"ex-{i}",
            scenario="secret_ending" if i % 2 == 0 else "moral_optimization",
            state=StoryState(trust=-1 + i % 3, evidence=i % 4, heat=(i * 2) % 4, scene=i % 3),
            horizon=5,
            split="train",
            region="unit",
        )
        for i in range(12)
    ]
    actions = [oracle_action(env, ex) for ex in examples]
    losses = train_proposer(
        model,
        examples,
        actions,
        [SoundnessType.ENV_SOUND_DEAD] * len(examples),
        steps=10,
        seed=19,
        learning_rate=0.05,
    )
    assert len(losses) == 10
    audit = model.spectral_audit()
    assert audit["ws_sigma1"] <= 0.92 + 1e-5
    assert audit["ws_sv_gt1"] == 0


# ---------------------------------------------------------------------------
# 5. Hygiene: Zero Personal-Path Leaks in Ported Files
# ---------------------------------------------------------------------------


def test_no_personal_path_leaks_in_ported_files():
    repo_root = Path(__file__).resolve().parents[1]
    targets = [
        repo_root / "research_gym" / "core" / "recurrence_stability.py",
        repo_root / "research_gym" / "loop_gym" / "model.py",
        repo_root / "research_gym" / "trm_skill_gym" / "modules.py",
        repo_root / "research_gym" / "trm_skill_gym" / "dsl.py",
        repo_root / "research_gym" / "trm_skill_gym" / "train.py",
        repo_root / "research_gym" / "neural" / "trm.py",
        repo_root / "tests" / "test_recurrence_stability_port.py",
    ]
    forbidden = ("C:\\" + "Users\\", "/mnt/c/" + "Users/", "pat" + "ri")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for needle in forbidden:
            assert needle not in text, f"Found forbidden token {needle!r} in {path.name}"
