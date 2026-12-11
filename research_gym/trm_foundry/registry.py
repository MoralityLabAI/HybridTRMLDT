"""Architecture and training recipe registry for TRM-FOUNDRY-01.

Maintains separately labeled configurations for:
- Engineering lightweight models (rapid sweeps & tests)
- Foundry-5M, Foundry-7M, Foundry-12M, Foundry-20M target parameter budgets
- Faithful TRM, LDT-Hybrid, Tied Transformer, and GRU Recurrent baselines
- Training recipes for the Section 4 tournament
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any

from .models import ModelSpec, build_model


@dataclass(frozen=True)
class TrainingRecipe:
    name: str
    lr: float = 1e-3
    weight_decay: float = 0.01
    warmup_fraction: float = 0.1
    min_lr_ratio: float = 0.1
    microbatch_size: int = 32
    grad_accum_steps: int = 1
    dtype: str = "fp32"  # fp32 | bf16
    grad_clip: float = 1.0  # <=0 disables clipping
    n_inner: int = 3
    t_cycles: int = 2
    supervision_steps: int = 4
    grad_schedule: str = "trm_1step_grad"  # trm_1step_grad | truncated_k | full_bptt
    grad_cycles: int = 1
    ema_decay: float = 0.0  # 0.0 disables EMA; e.g. 0.99
    use_halting_loss: bool = True
    halting_loss_weight: float = 0.2
    deep_supervision_mode: str = "uniform"  # final | uniform | linear_ramp
    feedback_mode: str = "direct"

    @property
    def effective_batch_size(self) -> int:
        return self.microbatch_size * self.grad_accum_steps

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["effective_batch_size"] = self.effective_batch_size
        return d


# ------------------------------------------------------------------ model specs
MODEL_REGISTRY: dict[str, ModelSpec] = {
    # Lightweight engineering models for rapid tests and sweeps
    "eng_micro": ModelSpec(
        name="eng_micro",
        arch_family="faithful_trm",
        d_model=64,
        n_layers=2,
        n_heads=4,
        ffn_dim=192,
        n_inner=2,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=120_000,
    ),
    "eng_small": ModelSpec(
        name="eng_small",
        arch_family="faithful_trm",
        d_model=128,
        n_layers=2,
        n_heads=4,
        ffn_dim=352,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=430_000,
    ),
    "eng_small_ldt": ModelSpec(
        name="eng_small_ldt",
        arch_family="ldt_hybrid",
        d_model=128,
        n_layers=2,
        n_heads=4,
        ffn_dim=352,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=430_000,
    ),
    "eng_small_tied": ModelSpec(
        name="eng_small_tied",
        arch_family="tied_transformer",
        d_model=128,
        n_layers=2,
        n_heads=4,
        ffn_dim=352,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=430_000,
    ),
    "eng_small_gru": ModelSpec(
        name="eng_small_gru",
        arch_family="gru_recurrent",
        d_model=128,
        n_layers=2,
        n_heads=4,
        ffn_dim=640,  # tuned so GRU matches eng_small parameter count closely
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=430_000,
    ),
    # 5M - 20M Foundry family (2-layer shared recursive TRM)
    "foundry_5m": ModelSpec(
        name="foundry_5m",
        arch_family="faithful_trm",
        d_model=448,
        n_layers=2,
        n_heads=8,
        ffn_dim=1240,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=5_000_000,
    ),
    "foundry_5m_ldt": ModelSpec(
        name="foundry_5m_ldt",
        arch_family="ldt_hybrid",
        d_model=448,
        n_layers=2,
        n_heads=8,
        ffn_dim=1240,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=5_000_000,
    ),
    "foundry_5m_tied": ModelSpec(
        name="foundry_5m_tied",
        arch_family="tied_transformer",
        d_model=448,
        n_layers=2,
        n_heads=8,
        ffn_dim=1240,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=5_000_000,
    ),
    "foundry_5m_gru": ModelSpec(
        name="foundry_5m_gru",
        arch_family="gru_recurrent",
        d_model=448,
        n_layers=2,
        n_heads=8,
        ffn_dim=2176,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=5_000_000,
    ),
    "foundry_7m": ModelSpec(
        name="foundry_7m",
        arch_family="faithful_trm",
        d_model=544,
        n_layers=2,
        n_heads=8,
        ffn_dim=1392,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=7_000_000,
    ),
    "foundry_12m": ModelSpec(
        name="foundry_12m",
        arch_family="faithful_trm",
        d_model=704,
        n_layers=2,
        n_heads=8,
        ffn_dim=1880,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=12_000_000,
    ),
    "foundry_20m": ModelSpec(
        name="foundry_20m",
        arch_family="faithful_trm",
        d_model=896,
        n_layers=2,
        n_heads=14,
        ffn_dim=2488,
        n_inner=3,
        t_cycles=2,
        supervision_steps=4,
        target_param_budget=20_000_000,
    ),
}


def get_model_spec(name: str, **overrides: Any) -> ModelSpec:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model spec {name!r}; available: {sorted(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[name]
    return replace(spec, **overrides) if overrides else spec


def audit_parameter_counts(names: list[str] | None = None) -> list[dict[str, Any]]:
    """Instantiate each registered architecture and report exact trainable parameter counts."""
    keys = names or list(MODEL_REGISTRY.keys())
    rows: list[dict[str, Any]] = []
    for k in keys:
        spec = MODEL_REGISTRY[k]
        m = build_model(spec)
        trainable = m.count_trainable_parameters()
        total = m.count_total_parameters()
        budget = spec.target_param_budget
        pct_err = round(100.0 * (trainable - budget) / budget, 2) if budget else None
        rows.append({
            "name": spec.name,
            "arch_family": spec.arch_family,
            "d_model": spec.d_model,
            "n_layers": spec.n_layers,
            "n_heads": spec.n_heads,
            "ffn_dim": spec.ffn_dim,
            "target_param_budget": budget,
            "actual_trainable_params": trainable,
            "actual_total_params": total,
            "budget_delta_pct": pct_err,
        })
    return rows


# ------------------------------------------------------------ recipe tournament
def default_recipe_tournament() -> list[TrainingRecipe]:
    """Structured Section 4 recipe sweep covering LR/warmup, batch/accum, dtype,
    clipping, inner recurrence, supervision steps, truncated vs no-grad burn-in vs full BPTT,
    EMA, fixed vs learned halting, and RLT feedback."""
    base = TrainingRecipe(
        name="R00_baseline_tc1_trunc",
        lr=2.0e-3,
        weight_decay=0.01,
        warmup_fraction=0.10,
        microbatch_size=32,
        grad_accum_steps=1,
        dtype="fp32",
        grad_clip=1.0,
        n_inner=2,
        t_cycles=1,
        supervision_steps=4,
        grad_schedule="trm_1step_grad",
        ema_decay=0.0,
        use_halting_loss=True,
    )
    return [
        base,
        replace(base, name="R01_lr_low_5e4", lr=5e-4),
        replace(base, name="R02_lr_high_4e3", lr=4e-3),
        replace(base, name="R03_warmup_0", warmup_fraction=0.0),
        replace(base, name="R04_microbatch16_accum2", microbatch_size=16, grad_accum_steps=2),
        replace(base, name="R05_microbatch64_accum1", microbatch_size=64, grad_accum_steps=1),
        replace(base, name="R06_bf16_autocast", dtype="bf16"),
        replace(base, name="R07_grad_clip_05", grad_clip=0.5),
        replace(base, name="R08_grad_clip_none", grad_clip=0.0),
        replace(base, name="R09_inner_n1", n_inner=1),
        replace(base, name="R10_inner_n4", n_inner=4),
        replace(base, name="R11_sup_steps_2", supervision_steps=2),
        replace(base, name="R12_sup_steps_6", supervision_steps=6),
        replace(base, name="R13_trm_nograd_burnin_tc2", t_cycles=2, grad_schedule="trm_1step_grad"),
        replace(base, name="R14_full_bptt", grad_schedule="full_bptt"),
        replace(base, name="R15_ema_098", ema_decay=0.98),
        replace(base, name="R16_fixed_halting", use_halting_loss=False),
        replace(base, name="R17_rlt_feedback", feedback_mode="rlt"),
    ]
