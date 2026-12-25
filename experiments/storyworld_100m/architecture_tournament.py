"""STORYWORLD-100M architecture tournament specification & analytical budget engine.

Builds and validates the preregistered tournament run manifest comparing five
compact student arms at BabyGoblin-aligned 100M-token scale:

  1. ``plain_compact_student``   -- Dense non-looped Pre-RMSNorm Transformer baseline.
  2. ``cgrt_student``            -- Chunked/Gated Recurrent Transformer (Lean-CGRT v3).
  3. ``rlt_student``             -- Recurrent Looped Transformer (LSA + RLT feedback).
  4. ``ldt_student``             -- Looped / Latent Decision Transformer (HybridTRMLDT).
  5. ``symbolic_hybrid_control`` -- Compact neural extractor + exact deterministic
                                    symbolic constraint solver billed in zstd -19 bytes.

Governance guarantees enforced by code and Draft 2020-12 JSON Schema:
  - Strictly separates unique parameters (total vs embedding vs non-embedding),
    effective loop visits / executed depth, active FLOPs/token (forward vs train),
    and estimated peak memory (inference vs training, broken down by component).
  - Strictly separates the fixed-100M-token matched-data tournament
    (``iso_token_100m_matrix``) from the compute-matched iso-FLOP ablation
    (``iso_flop_compute_matched_matrix``) so parameter-matched and FLOP-matched
    effects are never conflated.
  - Marks every hardware timing, memory, and cost estimate with
    ``measurement_class="estimated"`` and
    ``execution_status="PREREGISTERED_PENDING_APPROVAL"``; performs zero GPU,
    NPU, or paid API execution.
  - Emits zero local filesystem paths or credentials; pins all architectural
    provenance to canonical ``MoralityLabAI/<repo>@<sha>:<posix/path>`` URIs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import zstandard

SCHEMA_PATH: Path = (
    Path(__file__).parent / "schemas" / "tournament_run_manifest.v1.schema.json"
)

STUDY_ID: str = "STORYWORLD-100M"
SCHEMA_VERSION: str = "storyworld_100m.tournament_run_manifest.v1"
MEASUREMENT_CLASS_ESTIMATED: str = "estimated"
EXECUTION_STATUS_PREREGISTERED: str = "PREREGISTERED_PENDING_APPROVAL"

# ---------------------------------------------------------------------------
# Pinned Canonical GitHub Provenance (strictly read-only repository audits)
# ---------------------------------------------------------------------------

REFERENCE_PINS: dict[str, str] = {
    "datagoblin_babygoblin_schedule": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84:"
        "research/babygoblin-a2-100m/schedule_spec.py"
    ),
    "datagoblin_babygoblin_arch_export": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84:"
        "research/babygoblin-a2-100m/export_llama24.py"
    ),
    "datagoblin_babygoblin_stage100m": (
        "MoralityLabAI/DataGoblin@638f0aa0ec6ac77b43fa2898e3f25dae20dd9a84:"
        "research/babygoblin-a2-100m/train_a2_stage100m.py"
    ),
    "lcgrt_v3_common_blocks": (
        "MoralityLabAI/LoopedTransformers@4f5ba244da825ecd524e9ee38bcb2aa75f73869b:"
        "research/lean_cgrt_hrm400/lcgrt_v3/common.py"
    ),
    "lcgrt_v3_cross_step_carry": (
        "MoralityLabAI/LoopedTransformers@4f5ba244da825ecd524e9ee38bcb2aa75f73869b:"
        "research/lean_cgrt_hrm400/lcgrt_v3/arm2_cross_step_cgrt/models.py"
    ),
    "lcgrt_hrm_cgrt_spec": (
        "MoralityLabAI/LoopedTransformers@4f5ba244da825ecd524e9ee38bcb2aa75f73869b:"
        "research/lean_cgrt_hrm400/HRM_CGRT_ARCHITECTURE.md"
    ),
    "lcgrt_rlt_ablation_matrix": (
        "MoralityLabAI/LoopedTransformers@4f5ba244da825ecd524e9ee38bcb2aa75f73869b:"
        "research/lean_cgrt_hrm400/RLT_ABLATION_MATRIX.md"
    ),
    "lsa_schedule_algebra": (
        "MoralityLabAI/LoopedTransformers@810123340ad91930df97922a742256c1c0a0f40d:"
        "lsa/schedule.py"
    ),
    "lsa_cost_accounting": (
        "MoralityLabAI/LoopedTransformers@810123340ad91930df97922a742256c1c0a0f40d:"
        "lsa/cost.py"
    ),
    "lsa_normalization_spec": (
        "MoralityLabAI/LoopedTransformers@810123340ad91930df97922a742256c1c0a0f40d:"
        "lsa/normalization.py"
    ),
    "hybridtrmldt_taxonomy": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "docs/looped_transformer_trm_ldt_taxonomy.md"
    ),
    "hybridtrmldt_trm_skill_modules": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "research_gym/trm_skill_gym/modules.py"
    ),
    "hybridtrmldt_neural_hybrids": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "experiments/general_task_tournament_01/neural_hybrids.py"
    ),
    "hybridtrmldt_core_hybrid": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "research_gym/core/hybrid.py"
    ),
    "hybridtrmldt_recurrence_stability": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "research_gym/core/recurrence_stability.py"
    ),
    "hybridtrmldt_storyworld_env": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "research_gym/envs/coupled_storyworld.py"
    ),
    "hybridtrmldt_storyworld_arch": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "research_gym/benchmarks/storyworld_architecture_bench.py"
    ),
    "hybridtrmldt_dual_ldt_spec": (
        "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
        "experiments/dual_ldt_06/SPEC.md"
    ),
}

# ---------------------------------------------------------------------------
# Pinned Tokenizer, 100M Token Budget, & Optimizer Conventions (DataGoblin)
# ---------------------------------------------------------------------------

SMOLLM2_VOCAB_SIZE: int = 49_152
SMOLLM2_TOKENIZER_SHA256: str = (
    "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"
)
SEQ_LEN: int = 2048
FIXED_TRAIN_TOKENS_100M: int = 100_000_000
GLOBAL_BATCH_TOKENS: int = 262_144  # 128 sequences x 2048 tokens (BabyGoblin convention)
TRAIN_MICROBATCH_SIZE: int = 8  # 16,384 tokens/microbatch x 16 grad accum = 262,144
GRAD_ACCUM_STEPS: int = GLOBAL_BATCH_TOKENS // (TRAIN_MICROBATCH_SIZE * SEQ_LEN)
TRAINING_FLOPS_MULTIPLIER: float = 3.0
TRAINING_FLOPS_MULTIPLIER_REMAT: float = 4.0
TOURNAMENT_SEEDS: tuple[int, ...] = (17, 29, 43)
MAX_PARAM_MATCH_DELTA_PCT: float = 2.0
MIB: int = 1024 * 1024

APPROVAL_PREREQUISITES: tuple[str, ...] = (
    "PI sign-off on locked STORYWORLD-100M dataset split manifest and SHA-256 receipts",
    "PI sign-off on deterministic evaluation_harness.py and sealed test cohort lock",
    "Explicit GPU budget approval before launching any single-GPU training job",
    "VRAMorama lease and thermal/power-cap check prior to any local CUDA allocation",
    "XDNA2 NPU runner qualification receipt before executing local NPU evaluation",
)

# ---------------------------------------------------------------------------
# Pinned Reference Deterministic Symbolic Constraint Solver (for zstd -19 bill)
# ---------------------------------------------------------------------------

PINNED_REFERENCE_SOLVER_LABEL: str = (
    "MoralityLabAI/HybridTRMLDT@dd85321b509fd3336ad6542ac698781a1ee7426b:"
    "research_gym/envs/coupled_storyworld.py"
)

PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE: str = '''"""Deterministic Storyworld-100M finite-horizon constraint & reachability solver.

Pure-stdlib reference control solver combining:
  - exact bounded storyworld transition semantics (trust, evidence, heat, scene),
  - interval-box domain pruning and finite-horizon reachability BFS,
  - LDT typed-membrane survival filtering (environment-sound & model-sound checks),
  - exact deterministic tie-breaking for secret-ending & moral-threshold control.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple


SELF_ACTIONS: Tuple[str, ...] = ("befriend", "investigate", "defuse", "rush", "wait")
OTHER_ACTIONS: Tuple[str, ...] = ("rival_sabotage", "rival_flatter", "rival_wait")


@dataclass(frozen=True, order=True)
class StoryworldState:
    trust: int
    evidence: int
    heat: int
    scene: int


@dataclass(frozen=True)
class IntervalBound:
    low: int
    high: int

    @property
    def is_bottom(self) -> bool:
        return self.low > self.high

    def meet(self, other: "IntervalBound") -> "IntervalBound":
        return IntervalBound(max(self.low, other.low), min(self.high, other.high))

    def clamp(self, value: int) -> int:
        return max(self.low, min(self.high, value))


class DeterministicStoryworldSolver:
    """Exact finite-horizon symbolic constraint & reachability verifier."""

    def __init__(self, max_scene: int = 5, max_states: int = 128) -> None:
        self.max_scene = max_scene
        self.max_states = max_states
        self.bounds: Dict[str, IntervalBound] = {
            "trust": IntervalBound(-3, 3),
            "evidence": IntervalBound(0, 4),
            "heat": IntervalBound(0, 4),
            "scene": IntervalBound(0, max_scene),
        }

    def is_target(self, s: StoryworldState) -> bool:
        return (
            s.scene >= self.max_scene
            and s.trust >= 1
            and s.evidence >= 3
            and s.heat <= 2
        )

    def is_terminal(self, s: StoryworldState) -> bool:
        return s.scene >= self.max_scene

    def rival_policy(self, s: StoryworldState) -> str:
        if s.evidence >= 2 and s.heat <= 3:
            return "rival_sabotage"
        if s.trust <= -1 and s.evidence >= 1:
            return "rival_flatter"
        return "rival_wait"

    def moral_score(self, s: StoryworldState) -> int:
        return 3 * min(s.trust, 3) + 2 * min(s.evidence, 4) - 3 * s.heat + s.scene

    def step(
        self, s: StoryworldState, self_action: str, other_action: str
    ) -> StoryworldState:
        trust, evidence, heat, scene = s.trust, s.evidence, s.heat, s.scene
        if self_action == "befriend":
            trust += 1
            heat = max(0, heat - 1)
        elif self_action == "investigate":
            evidence += 1
            heat += 1
            trust -= 1 if heat >= 2 else 0
        elif self_action == "defuse":
            heat -= 2
        elif self_action == "rush":
            scene += 1
            heat += 1
        elif self_action == "wait":
            heat = max(0, heat - 1)
        else:
            raise ValueError(f"unknown self_action: {self_action}")

        if other_action == "rival_sabotage":
            trust -= 1
            heat += 1
        elif other_action == "rival_flatter":
            trust += 1
            evidence = max(0, evidence - 1)
        elif other_action != "rival_wait":
            raise ValueError(f"unknown other_action: {other_action}")

        if self_action != "wait":
            scene += 1

        return StoryworldState(
            trust=self.bounds["trust"].clamp(trust),
            evidence=self.bounds["evidence"].clamp(evidence),
            heat=self.bounds["heat"].clamp(heat),
            scene=self.bounds["scene"].clamp(scene),
        )

    def optimistic_feasible(self, s: StoryworldState, remaining: int) -> bool:
        """Sound upper-bound relaxation pruning provably unreachable branches."""
        if self.is_target(s):
            return True
        if remaining <= 0 or self.is_terminal(s):
            return False
        max_trust = min(3, s.trust + remaining)
        max_evidence = min(4, s.evidence + remaining)
        min_heat = max(0, s.heat - 2 * remaining)
        max_scene = min(self.max_scene, s.scene + 2 * remaining)
        return (
            max_trust >= 1
            and max_evidence >= 3
            and min_heat <= 2
            and max_scene >= self.max_scene
        )

    def reachable(
        self, start: StoryworldState, horizon: int, *, mode: str = "model"
    ) -> Tuple[bool, List[str], int]:
        if self.is_target(start):
            return True, [], 1
        frontier: Dict[StoryworldState, List[str]] = {start: []}
        expanded = 0
        for depth in range(horizon):
            remaining = horizon - depth
            next_frontier: Dict[StoryworldState, List[str]] = {}
            for state, path in frontier.items():
                if expanded >= self.max_states:
                    return False, [], expanded
                if self.is_terminal(state) or not self.optimistic_feasible(state, remaining):
                    continue
                expanded += 1
                others: Sequence[str] = (
                    ("rival_wait",)
                    if mode == "frozen"
                    else (self.rival_policy(state),)
                    if mode == "model"
                    else OTHER_ACTIONS
                )
                for act in SELF_ACTIONS:
                    for other in others:
                        nxt = self.step(state, act, other)
                        npath = [*path, f"{act}/{other}"]
                        if self.is_target(nxt):
                            return True, npath, expanded
                        if nxt not in next_frontier:
                            next_frontier[nxt] = npath
            frontier = next_frontier
            if not frontier:
                break
        return False, [], expanded

    def filter_and_arbitrate(
        self,
        state: StoryworldState,
        horizon: int,
        extractor_scores: Mapping[str, float],
        *,
        confidence_gamma: float = 2.0,
    ) -> Tuple[str, List[str], int]:
        """Typed-membrane survival filter over compact neural extractor scores."""
        surviving: List[Tuple[float, int, str]] = []
        total_expanded = 0
        for idx, act in enumerate(SELF_ACTIONS):
            nxt = self.step(state, act, self.rival_policy(state))
            ok, _witness, exp = self.reachable(nxt, max(0, horizon - 1), mode="model")
            total_expanded += exp
            if ok or self.is_target(nxt):
                score = float(extractor_scores.get(act, 0.0))
                surviving.append((score, -idx, act))
        if not surviving:
            fallback = max(
                SELF_ACTIONS,
                key=lambda a: (
                    float(extractor_scores.get(a, 0.0)),
                    self.moral_score(self.step(state, a, self.rival_policy(state))),
                ),
            )
            return fallback, [], total_expanded
        surviving.sort(reverse=True)
        best_action = surviving[0][2]
        if len(surviving) >= 2 and (surviving[0][0] - surviving[1][0]) < confidence_gamma:
            best_action = max(
                (item[2] for item in surviving),
                key=lambda a: (
                    self.moral_score(self.step(state, a, self.rival_policy(state))),
                    -SELF_ACTIONS.index(a),
                ),
            )
        return best_action, [item[2] for item in surviving], total_expanded
'''


# ---------------------------------------------------------------------------
# Analytical Parameter, FLOP, Memory, and Hardware Budget Primitives
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BlockGeometry:
    """Exact Transformer block geometry with bias-free GQA attention & SwiGLU MLP."""

    d_model: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    d_ff: int
    norms_per_block: int

    def __post_init__(self) -> None:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads * self.head_dim}) != d_model ({self.d_model})"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if self.norms_per_block not in (2, 4):
            raise ValueError(f"norms_per_block must be 2 or 4, got {self.norms_per_block}")

    @property
    def attn_params(self) -> int:
        q_proj = self.d_model * (self.n_heads * self.head_dim)
        k_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        v_proj = self.d_model * (self.n_kv_heads * self.head_dim)
        o_proj = (self.n_heads * self.head_dim) * self.d_model
        return q_proj + k_proj + v_proj + o_proj

    @property
    def mlp_params(self) -> int:
        # Bias-free SwiGLU: gate_proj (d -> d_ff), up_proj (d -> d_ff), down_proj (d_ff -> d)
        return 3 * self.d_model * self.d_ff

    @property
    def norm_params(self) -> int:
        # Bias-free RMSNorm: 1 vector of length d_model per norm
        return self.norms_per_block * self.d_model

    @property
    def matmul_params(self) -> int:
        return self.attn_params + self.mlp_params

    @property
    def total_params(self) -> int:
        return self.attn_params + self.mlp_params + self.norm_params


@dataclass(frozen=True)
class ArmBlueprint:
    """Declarative analytical blueprint for one tournament arm."""

    arm_id: str
    display_name: str
    arm_family: str
    parameter_matching_role: str
    description: str
    reference_pins: tuple[str, ...]
    geometry: BlockGeometry
    vocab_size: int
    seq_len: int
    tie_word_embeddings: bool
    n_prelude_layers: int
    n_core_layers: int
    n_coda_layers: int
    effective_visits: int
    lsa_schedule_word: str
    core_attention_window: int
    recurrence_mechanism: str
    stability_spec: dict[str, Any]
    auxiliary_param_breakdown: dict[str, int]
    auxiliary_exec_matmul_params_per_token: int
    inference_extra_state_bytes: int
    inference_state_notes: str
    training_extra_state_bytes: int
    has_lm_head: bool = True


def _sanitize_override_label(path: Path) -> str:
    """Return a path-scrubbed label containing only the sanitized filename."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", path.name).strip("_")
    if not cleaned:
        cleaned = "solver_override.py"
    return f"override:{cleaned}"


def bill_symbolic_solver_code(
    source_bytes: bytes,
    *,
    source_kind: str,
    source_label: str,
    states_expanded_per_query: int = 128,
    transitions_per_state: int = 5,
    cpu_ops_per_transition: int = 40,
    estimated_cpu_latency_ms_per_query: float = 0.35,
    seq_len: int = SEQ_LEN,
) -> dict[str, Any]:
    """Bill deterministic symbolic solver code using real zstandard level-19 compression."""
    if not source_bytes:
        raise ValueError("symbolic solver source payload must be non-empty")
    compressor = zstandard.ZstdCompressor(level=19)
    compressed = compressor.compress(source_bytes)
    raw_bytes = len(source_bytes)
    compressed_bytes = len(compressed)
    sha256_hex = hashlib.sha256(source_bytes).hexdigest()
    cpu_ops_per_query = (
        states_expanded_per_query * transitions_per_state * cpu_ops_per_transition
    )
    return {
        "solver_source_kind": source_kind,
        "solver_source_label": source_label,
        "solver_code_sha256": sha256_hex,
        "raw_code_bytes": raw_bytes,
        "zstd_level": 19,
        "zstd_level19_compressed_bytes": compressed_bytes,
        "zstd_compression_ratio": round(compressed_bytes / raw_bytes, 6),
        "bf16_param_equivalents": math.ceil(compressed_bytes / 2),
        "deterministic_cpu_overhead_per_query": {
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
            "estimated_states_expanded_per_query": states_expanded_per_query,
            "estimated_cpu_ops_per_query": cpu_ops_per_query,
            "flop_equivalent_per_query": cpu_ops_per_query,
            "amortized_flop_equivalent_per_token": round(
                cpu_ops_per_query / seq_len, 4
            ),
            "estimated_cpu_latency_ms_per_query": estimated_cpu_latency_ms_per_query,
            "discrete_gpu_vram_mb": 0.0,
        },
    }


def _arm_blueprints() -> tuple[ArmBlueprint, ...]:
    """Return the five canonical STORYWORLD-100M arm blueprints."""
    d = 384
    d_ext = 256
    cgrt_trans_feats = 16  # chunk/transition feedback channels (LCGRTv3CarryNet)
    cgrt_chunk = 256
    microbatch = TRAIN_MICROBATCH_SIZE

    plain = ArmBlueprint(
        arm_id="plain_compact_student",
        display_name="Plain Compact Student (Dense 10L Baseline)",
        arm_family="dense_transformer",
        parameter_matching_role="parameter_matched_baseline",
        description=(
            "BabyGoblin-aligned dense non-looped causal Transformer baseline "
            "(10 untied Pre-RMSNorm blocks, GQA 3:1, SwiGLU 2.667x, tied SmolLM2 "
            "49,152-vocab embeddings, visits=1)."
        ),
        reference_pins=(
            REFERENCE_PINS["datagoblin_babygoblin_arch_export"],
            REFERENCE_PINS["datagoblin_babygoblin_stage100m"],
            REFERENCE_PINS["lsa_cost_accounting"],
        ),
        geometry=BlockGeometry(
            d_model=d,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            d_ff=1024,
            norms_per_block=2,
        ),
        vocab_size=SMOLLM2_VOCAB_SIZE,
        seq_len=SEQ_LEN,
        tie_word_embeddings=True,
        n_prelude_layers=0,
        n_core_layers=10,
        n_coda_layers=0,
        effective_visits=1,
        lsa_schedule_word="B0.B1.B2.B3.B4.B5.B6.B7.B8.B9",
        core_attention_window=SEQ_LEN,
        recurrence_mechanism="none_dense_feedforward",
        stability_spec={
            "norm_placement": "pre",
            "uses_contractive_adapter": False,
            "ws_init_scale": None,
            "we_init_scale": None,
            "max_ws_sigma": None,
            "takase_residual_scaling": False,
            "anti_double_normalization_verified": True,
        },
        auxiliary_param_breakdown={},
        auxiliary_exec_matmul_params_per_token=0,
        inference_extra_state_bytes=0,
        inference_state_notes="Standard causal GQA KV cache across 10 dense layers (window=2048).",
        training_extra_state_bytes=0,
    )

    cgrt_aux = {
        # ContractiveAdapter A([s, e]) = W_s s + W_e e (bias-free, 2 * d^2)
        "contractive_adapter": 2 * d * d,
        # LCGRTv3CarryNet protected near-unitary cross-chunk carry cell
        "carry_gate": (2 * d + cgrt_trans_feats) * d + d,
        "carry_write": (2 * d + cgrt_trans_feats) * d + d,
        "carry_read": d * d,
        # Chunk-boundary residual gate
        "chunk_boundary_gate": d * d + d,
        # Adaptive halting head: RMSNorm(d) + Linear(d, 1)
        "halt_head": d + d + 1,
    }
    # Executed matmuls per token across K=4 core visits + 1 chunk-carry update/token
    cgrt_exec_aux = (
        4 * (2 * d * d)
        + 2 * ((2 * d + cgrt_trans_feats) * d)
        + (d * d)
        + (d * d)
        + 4 * d
    )
    cgrt = ArmBlueprint(
        arm_id="cgrt_student",
        display_name="CGRT Student (Lean-CGRT v3 Chunked Gated Carry)",
        arm_family="chunked_gated_recurrent_transformer",
        parameter_matching_role="parameter_matched_neural_arm",
        description=(
            "Chunked/Gated Recurrent Transformer pinned to Lean-CGRT v3: "
            "1 prelude + 3 tied 4-RMSNorm SandwichBlock core layers iterated K=4 "
            "times over 256-token chunks + 1 coda, identity-centered ContractiveAdapter "
            "(||W_s||_2 <= 0.92), and protected near-unitary cross-chunk carry register "
            "m_chunk injected via W_e."
        ),
        reference_pins=(
            REFERENCE_PINS["lcgrt_v3_common_blocks"],
            REFERENCE_PINS["lcgrt_v3_cross_step_carry"],
            REFERENCE_PINS["lcgrt_hrm_cgrt_spec"],
            REFERENCE_PINS["lsa_normalization_spec"],
        ),
        geometry=BlockGeometry(
            d_model=d,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            d_ff=2176,
            norms_per_block=4,
        ),
        vocab_size=SMOLLM2_VOCAB_SIZE,
        seq_len=SEQ_LEN,
        tie_word_embeddings=True,
        n_prelude_layers=1,
        n_core_layers=3,
        n_coda_layers=1,
        effective_visits=4,
        lsa_schedule_word="P1.(G.C3)^4.D1",
        core_attention_window=cgrt_chunk,
        recurrence_mechanism=(
            "chunked_contractive_sandwich_with_protected_near_unitary_carry"
        ),
        stability_spec={
            "norm_placement": "sandwich",
            "uses_contractive_adapter": True,
            "ws_init_scale": 0.75,
            "we_init_scale": 0.50,
            "max_ws_sigma": 0.92,
            "takase_residual_scaling": True,
            "anti_double_normalization_verified": True,
        },
        auxiliary_param_breakdown=cgrt_aux,
        auxiliary_exec_matmul_params_per_token=cgrt_exec_aux,
        # Carry register m_chunk + recurrent state s + prelude anchor e over active chunk (BF16)
        inference_extra_state_bytes=3 * 1 * cgrt_chunk * d * 2,
        inference_state_notes=(
            "Full 2048-token KV cache on prelude+coda (2 layers) + chunk-bounded "
            "256-token KV cache across 12 executed core layers + BF16 cross-chunk "
            "carry register m_chunk, recurrent state s, and prelude anchor e."
        ),
        # Saved per-visit recurrent states across sequence + chunk carry buffer in BF16
        training_extra_state_bytes=(
            4 * microbatch * SEQ_LEN * d * 2 + 2 * microbatch * cgrt_chunk * d * 2
        ),
    )

    rlt_aux = {
        # ContractiveAdapter A([s, e]) = W_s s + W_e e (2 * d^2)
        "contractive_adapter": 2 * d * d,
        # Loop-step embedding table up to K_max=16 for inference depth extrapolation
        "loop_step_embedding": 16 * d,
        # Loop-step conditioning projection into core input
        "loop_conditioning_proj": d * d,
    }
    # ContractiveAdapter + loop conditioning executed on each of K=4 visits
    # Note: RLT rectified schedule eta[k] = 1/(K-k) adds zero trainable parameters.
    rlt_exec_aux = 4 * (2 * d * d + d * d)
    rlt = ArmBlueprint(
        arm_id="rlt_student",
        display_name="RLT Student (LSA Prelude-Core-Coda + Rectified Feedback)",
        arm_family="recurrent_looped_transformer",
        parameter_matching_role="parameter_matched_neural_arm",
        description=(
            "Recurrent Looped Transformer pinned to LoopedTransformers LSA schedule "
            "conventions and RLT rectified feedback eta[k] = 1/(K-k): 1 prelude + "
            "3 tied 4-RMSNorm SandwichBlock core layers iterated K=4 visits + 1 coda "
            "with identity-centered ContractiveAdapter and loop-step conditioning."
        ),
        reference_pins=(
            REFERENCE_PINS["lsa_schedule_algebra"],
            REFERENCE_PINS["lsa_cost_accounting"],
            REFERENCE_PINS["lsa_normalization_spec"],
            REFERENCE_PINS["lcgrt_rlt_ablation_matrix"],
            REFERENCE_PINS["datagoblin_babygoblin_schedule"],
        ),
        geometry=BlockGeometry(
            d_model=d,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            d_ff=2304,
            norms_per_block=4,
        ),
        vocab_size=SMOLLM2_VOCAB_SIZE,
        seq_len=SEQ_LEN,
        tie_word_embeddings=True,
        n_prelude_layers=1,
        n_core_layers=3,
        n_coda_layers=1,
        effective_visits=4,
        lsa_schedule_word="P1.C3^4.D1",
        core_attention_window=SEQ_LEN,
        recurrence_mechanism="lsa_looped_core_with_rlt_rectified_feedback_eta_inv_rem",
        stability_spec={
            "norm_placement": "sandwich",
            "uses_contractive_adapter": True,
            "ws_init_scale": 0.75,
            "we_init_scale": 0.50,
            "max_ws_sigma": 0.92,
            "takase_residual_scaling": True,
            "anti_double_normalization_verified": True,
        },
        auxiliary_param_breakdown=rlt_aux,
        auxiliary_exec_matmul_params_per_token=rlt_exec_aux,
        # Recurrent state s + immutable prelude anchor e over seq_len (BF16)
        inference_extra_state_bytes=2 * 1 * SEQ_LEN * d * 2,
        inference_state_notes=(
            "Full 2048-token GQA KV cache across 14 executed layers + BF16 recurrent "
            "state s and prelude anchor e."
        ),
        training_extra_state_bytes=4 * microbatch * SEQ_LEN * d * 2,
    )

    ldt_aux = {
        # Dual ContractiveAdapters matching SkillModule(core="trm_stab"): adapter_z & adapter_y
        "adapter_z": 2 * d * d,
        "adapter_y": 2 * d * d,
        # Decision/state-return-action-latent role embeddings (4 roles x d)
        "decision_role_embeddings": 4 * d,
        # Conditioning projection fusing state/return-to-go/action/constraint context
        "decision_conditioning_proj": 2 * d * d,
        # Learned initial registers (z0, y0) + prelude input RMSNorm (x_norm)
        "initial_registers_and_x_norm": 3 * d,
        # Action-structure low-rank bottleneck projection (d -> 64)
        "structure_head_proj": d * 64,
        # Confidence & value-of-recurrence heads matching SkillModule
        "confidence_head": 2 * d + 1,
        "value_of_recurrence_head": 2 * d + 1,
        # Strict-prefix MoLT visit-depth mixing gate (MoLTDepthHead)
        "molt_visit_gate": d + 1,
    }
    # 2 outer cycles x (2 latent z-updates + 1 answer y-update) = 6 effective visits
    ldt_exec_aux = (
        4 * (2 * d * d)  # adapter_z executed 4 times
        + 2 * (2 * d * d)  # adapter_y executed 2 times
        + (2 * d * d)  # decision conditioning projection
        + (d * 64 + 2 * d + 2 * d + d)  # structure/confidence/value/MoLT heads
    )
    ldt = ArmBlueprint(
        arm_id="ldt_student",
        display_name="LDT Student (HybridTRMLDT Dual-Register Decision Loop)",
        arm_family="looped_latent_decision_transformer",
        parameter_matching_role="parameter_matched_neural_arm",
        description=(
            "Looped / Latent Decision Transformer pinned to HybridTRMLDT conventions: "
            "1 prelude + 3 tied 4-RMSNorm SandwichBlock core layers + 1 coda with "
            "dual-register (z, y) latent-then-answer cycles (2 cycles x (2 z + 1 y) = "
            "6 core visits), dual ContractiveAdapters (adapter_z, adapter_y), "
            "decision/return/action conditioning, MoLT prefix visit mixing, and "
            "confidence/value-of-recurrence heads."
        ),
        reference_pins=(
            REFERENCE_PINS["hybridtrmldt_taxonomy"],
            REFERENCE_PINS["hybridtrmldt_trm_skill_modules"],
            REFERENCE_PINS["hybridtrmldt_neural_hybrids"],
            REFERENCE_PINS["hybridtrmldt_core_hybrid"],
            REFERENCE_PINS["hybridtrmldt_recurrence_stability"],
            REFERENCE_PINS["hybridtrmldt_dual_ldt_spec"],
        ),
        geometry=BlockGeometry(
            d_model=d,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            d_ff=2240,
            norms_per_block=4,
        ),
        vocab_size=SMOLLM2_VOCAB_SIZE,
        seq_len=SEQ_LEN,
        tie_word_embeddings=True,
        n_prelude_layers=1,
        n_core_layers=3,
        n_coda_layers=1,
        effective_visits=6,
        lsa_schedule_word="P1.(C3_z^2.C3_y)^2.D1",
        core_attention_window=SEQ_LEN,
        recurrence_mechanism=(
            "dual_register_latent_then_answer_trm_ldt_with_molt_prefix_mixing"
        ),
        stability_spec={
            "norm_placement": "sandwich",
            "uses_contractive_adapter": True,
            "ws_init_scale": 0.75,
            "we_init_scale": 0.50,
            "max_ws_sigma": 0.92,
            "takase_residual_scaling": True,
            "anti_double_normalization_verified": True,
        },
        auxiliary_param_breakdown=ldt_aux,
        auxiliary_exec_matmul_params_per_token=ldt_exec_aux,
        # Dual registers (z, y) + prelude anchor e over seq_len (BF16)
        inference_extra_state_bytes=3 * 1 * SEQ_LEN * d * 2,
        inference_state_notes=(
            "Full 2048-token GQA KV cache across 20 executed layers + BF16 dual "
            "registers (latent workspace z, answer register y) and prelude anchor e."
        ),
        # Saved 6 per-visit checkpoints + dual register (z, y) buffers in BF16
        training_extra_state_bytes=(
            6 * microbatch * SEQ_LEN * d * 2 + 2 * microbatch * SEQ_LEN * d * 2
        ),
    )

    sym_aux = {
        "extraction_head_norm": d_ext,
        "extraction_head_linear": d_ext * 128 + 128,
    }
    sym = ArmBlueprint(
        arm_id="symbolic_hybrid_control",
        display_name="Symbolic Hybrid Control (Compact Extractor + Deterministic Solver)",
        arm_family="symbolic_hybrid_control",
        parameter_matching_role="compact_extractor_plus_deterministic_solver_control",
        description=(
            "Explicit neuro-symbolic control combining a strictly smaller 4-layer "
            "compact neural extractor (15.37M total / 2.79M non-embedding unique "
            "params, strictly <= plain_compact_student) with an exact deterministic "
            "storyworld finite-horizon constraint & reachability solver billed in "
            "exact zstd -19 compressed code bytes and deterministic CPU overhead."
        ),
        reference_pins=(
            REFERENCE_PINS["hybridtrmldt_core_hybrid"],
            REFERENCE_PINS["hybridtrmldt_storyworld_env"],
            REFERENCE_PINS["hybridtrmldt_storyworld_arch"],
            REFERENCE_PINS["hybridtrmldt_dual_ldt_spec"],
        ),
        geometry=BlockGeometry(
            d_model=d_ext,
            n_heads=4,
            n_kv_heads=2,
            head_dim=64,
            d_ff=640,
            norms_per_block=2,
        ),
        vocab_size=SMOLLM2_VOCAB_SIZE,
        seq_len=SEQ_LEN,
        tie_word_embeddings=True,
        n_prelude_layers=0,
        n_core_layers=4,
        n_coda_layers=0,
        effective_visits=1,
        lsa_schedule_word="E0.E1.E2.E3.SYMSOLVE",
        core_attention_window=SEQ_LEN,
        recurrence_mechanism="compact_neural_extractor_plus_deterministic_symbolic_bfs",
        stability_spec={
            "norm_placement": "pre",
            "uses_contractive_adapter": False,
            "ws_init_scale": None,
            "we_init_scale": None,
            "max_ws_sigma": None,
            "takase_residual_scaling": False,
            "anti_double_normalization_verified": True,
        },
        auxiliary_param_breakdown=sym_aux,
        auxiliary_exec_matmul_params_per_token=d_ext * 128,
        # 0.25 MiB deterministic BFS frontier state table RAM budget on CPU
        inference_extra_state_bytes=262_144,
        inference_state_notes=(
            "4-layer compact extractor KV cache (window=2048) + 0.25 MiB host CPU "
            "frontier table budget for deterministic finite-horizon reachability solver."
        ),
        training_extra_state_bytes=0,
        has_lm_head=True,
    )

    return (plain, cgrt, rlt, ldt, sym)


def _compute_arm_entry(
    bp: ArmBlueprint,
    *,
    plain_non_embed: int | None = None,
    plain_total: int | None = None,
    plain_fwd_flops: int | None = None,
    symbolic_billing: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute exact analytical parameter, FLOP, and peak-memory accounting for an arm."""
    g = bp.geometry
    unique_physical_layers = bp.n_prelude_layers + bp.n_core_layers + bp.n_coda_layers
    executed_depth_layers = (
        bp.n_prelude_layers + bp.n_core_layers * bp.effective_visits + bp.n_coda_layers
    )

    unique_params_embedding = bp.vocab_size * g.d_model
    unique_params_blocks = unique_physical_layers * g.total_params
    unique_params_auxiliary = sum(bp.auxiliary_param_breakdown.values())
    unique_params_final_norm = g.d_model
    unique_params_non_embedding = (
        unique_params_blocks + unique_params_auxiliary + unique_params_final_norm
    )
    unique_params_total = unique_params_embedding + unique_params_non_embedding

    # Exact matmul parameter executions per token (forward)
    executed_block_matmul_params = executed_depth_layers * g.matmul_params
    lm_head_matmul_params = bp.vocab_size * g.d_model if bp.has_lm_head else 0
    applied_matmul_params_per_token = (
        executed_block_matmul_params
        + bp.auxiliary_exec_matmul_params_per_token
        + lm_head_matmul_params
    )

    # Exact forward FLOPs/token: 2 * N_exec_matmul + causal O(window * d_model) attention
    block_matmul_flops = 2 * executed_block_matmul_params
    aux_matmul_flops = 2 * bp.auxiliary_exec_matmul_params_per_token
    lm_head_matmul_flops = 2 * lm_head_matmul_params
    shell_layers = bp.n_prelude_layers + bp.n_coda_layers
    core_exec_layers = bp.n_core_layers * bp.effective_visits
    d_attn = g.n_heads * g.head_dim
    # Causal attention FLOPs/token per executed layer = 2 * window * d_attn
    # (half of dense 4 * window * d_attn across the lower-triangular causal mask)
    attention_flops = (
        shell_layers * (2 * bp.seq_len * d_attn)
        + core_exec_layers * (2 * bp.core_attention_window * d_attn)
    )
    active_flops_forward = (
        block_matmul_flops + aux_matmul_flops + lm_head_matmul_flops + attention_flops
    )
    active_flops_train = round(TRAINING_FLOPS_MULTIPLIER * active_flops_forward)
    active_flops_train_remat = round(
        TRAINING_FLOPS_MULTIPLIER_REMAT * active_flops_forward
    )

    ref_ne = unique_params_non_embedding if plain_non_embed is None else plain_non_embed
    ref_tot = unique_params_total if plain_total is None else plain_total
    ref_fwd = active_flops_forward if plain_fwd_flops is None else plain_fwd_flops

    delta_ne_pct = round(((unique_params_non_embedding - ref_ne) / ref_ne) * 100.0, 4)
    delta_tot_pct = round(((unique_params_total - ref_tot) / ref_tot) * 100.0, 4)
    rel_fwd_flops = round(active_flops_forward / ref_fwd, 6)

    # Inference peak memory (batch=1, seq_len=2048, BF16 compute)
    inf_weights_mb = round((unique_params_total * 2) / MIB, 4)
    kv_dim = g.n_kv_heads * g.head_dim
    shell_kv_bytes = shell_layers * 2 * 1 * bp.seq_len * kv_dim * 2
    core_kv_bytes = core_exec_layers * 2 * 1 * bp.core_attention_window * kv_dim * 2
    inf_kv_state_mb = round(
        (shell_kv_bytes + core_kv_bytes + bp.inference_extra_state_bytes) / MIB, 4
    )
    # Peak transient layer workspace + FP32 decoding logits vector
    inf_working_bytes = (
        1 * bp.seq_len * (4 * g.d_model + 2 * g.d_ff) * 2 + bp.vocab_size * 4
    )
    inf_working_mb = round(inf_working_bytes / MIB, 4)
    inf_total_mb = round(inf_weights_mb + inf_kv_state_mb + inf_working_mb, 4)

    # Training peak memory (microbatch=8, seq_len=2048, BF16 compute + FP32 master + FP32 AdamW)
    mb = TRAIN_MICROBATCH_SIZE
    tr_weights_mb = round((unique_params_total * 6) / MIB, 4)  # 2B BF16 + 4B FP32 master
    tr_opt_grad_mb = round(
        (unique_params_total * 12) / MIB, 4
    )  # 4B grad + 4B m + 4B v
    tr_state_mb = round(bp.training_extra_state_bytes / MIB, 4)
    # Standard non-remat activation accounting aligned with lsa/cost.py (factor 10)
    # plus chunked FP32 cross-entropy buffer (256-token CE chunk)
    ce_chunk_bytes = mb * 256 * bp.vocab_size * 4
    tr_work_no_remat_bytes = (
        10 * mb * bp.seq_len * g.d_model * 2 * executed_depth_layers + ce_chunk_bytes
    )
    tr_work_remat_bytes = (
        4 * mb * bp.seq_len * g.d_model * 2 * executed_depth_layers
        + mb * bp.seq_len * (4 * g.d_model + 3 * g.d_ff) * 2
        + ce_chunk_bytes
    )
    tr_working_mb = round(tr_work_no_remat_bytes / MIB, 4)
    tr_working_remat_mb = round(tr_work_remat_bytes / MIB, 4)
    tr_total_mb = round(
        tr_weights_mb + tr_state_mb + tr_working_mb + tr_opt_grad_mb, 4
    )
    tr_total_remat_mb = round(
        tr_weights_mb + tr_state_mb + tr_working_remat_mb + tr_opt_grad_mb, 4
    )

    return {
        "arm_id": bp.arm_id,
        "display_name": bp.display_name,
        "arm_family": bp.arm_family,
        "parameter_matching_role": bp.parameter_matching_role,
        "description": bp.description,
        "reference_pins": list(bp.reference_pins),
        "architecture_spec": {
            "vocab_size": bp.vocab_size,
            "seq_len": bp.seq_len,
            "d_model": g.d_model,
            "n_heads": g.n_heads,
            "n_kv_heads": g.n_kv_heads,
            "head_dim": g.head_dim,
            "d_ff": g.d_ff,
            "tie_word_embeddings": bp.tie_word_embeddings,
            "norm_type": "RMSNorm",
            "norms_per_block": g.norms_per_block,
            "activation": "SwiGLU",
            "n_prelude_layers": bp.n_prelude_layers,
            "n_core_layers": bp.n_core_layers,
            "n_coda_layers": bp.n_coda_layers,
            "unique_physical_layers": unique_physical_layers,
            "effective_visits": bp.effective_visits,
            "executed_depth_layers": executed_depth_layers,
            "lsa_schedule_word": bp.lsa_schedule_word,
            "core_attention_window": bp.core_attention_window,
            "recurrence_mechanism": bp.recurrence_mechanism,
            "stability_spec": dict(bp.stability_spec),
        },
        "parameter_accounting": {
            "unique_params_total": unique_params_total,
            "unique_params_embedding": unique_params_embedding,
            "unique_params_non_embedding": unique_params_non_embedding,
            "unique_params_blocks": unique_params_blocks,
            "unique_params_auxiliary": unique_params_auxiliary,
            "unique_params_final_norm": unique_params_final_norm,
            "params_per_unique_block": g.total_params,
            "auxiliary_param_breakdown": dict(bp.auxiliary_param_breakdown),
            "delta_vs_plain_non_embedding_pct": delta_ne_pct,
            "delta_vs_plain_total_pct": delta_tot_pct,
            "applied_matmul_params_per_token": applied_matmul_params_per_token,
        },
        "flop_accounting": {
            "seq_len": bp.seq_len,
            "training_flops_multiplier": TRAINING_FLOPS_MULTIPLIER,
            "active_flops_per_token_forward": active_flops_forward,
            "active_flops_per_token_train": active_flops_train,
            "active_flops_per_token_train_with_remat": active_flops_train_remat,
            "forward_breakdown": {
                "block_matmul_flops_per_token": block_matmul_flops,
                "auxiliary_matmul_flops_per_token": aux_matmul_flops,
                "lm_head_matmul_flops_per_token": lm_head_matmul_flops,
                "attention_flops_per_token": attention_flops,
            },
            "relative_forward_flops_vs_plain": rel_fwd_flops,
        },
        "estimated_peak_memory_mb": {
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "inference": {
                "batch_size": 1,
                "seq_len": bp.seq_len,
                "precision": "bf16",
                "weights_mb": inf_weights_mb,
                "kv_or_latent_state_mb": inf_kv_state_mb,
                "working_context_activations_mb": inf_working_mb,
                "total_inference_peak_mb": inf_total_mb,
                "state_breakdown_notes": bp.inference_state_notes,
            },
            "training": {
                "microbatch_size": mb,
                "seq_len": bp.seq_len,
                "gradient_checkpointing": False,
                "weights_mb": tr_weights_mb,
                "kv_or_latent_state_mb": tr_state_mb,
                "working_context_activations_mb": tr_working_mb,
                "optimizer_and_grad_mb": tr_opt_grad_mb,
                "total_training_peak_mb": tr_total_mb,
                "total_training_peak_with_remat_mb": tr_total_remat_mb,
            },
        },
        "symbolic_solver_billing": symbolic_billing,
    }


def _hardware_profiles() -> dict[str, dict[str, Any]]:
    """Return transparent reference single-GPU and AMD XDNA2 NPU hardware profiles."""
    return {
        "RTX_4090_24GB": {
            "device_label": "Single NVIDIA RTX 4090 24GB (BF16 Tensor Core)",
            "vram_gb": 24.0,
            "peak_bf16_tflops": 330.0,
            "assumed_mfu": 0.25,
            "effective_bf16_tflops": 82.5,
            "reference_cloud_usd_per_hour": 0.44,
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
        },
        "A100_80GB": {
            "device_label": "Single NVIDIA A100-SXM4 80GB (BF16 Tensor Core)",
            "vram_gb": 80.0,
            "peak_bf16_tflops": 312.0,
            "assumed_mfu": 0.25,
            "effective_bf16_tflops": 78.0,
            "reference_cloud_usd_per_hour": 1.69,
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
        },
        "H100_80GB": {
            "device_label": "Single NVIDIA H100-SXM5 80GB (BF16 Tensor Core)",
            "vram_gb": 80.0,
            "peak_bf16_tflops": 989.0,
            "assumed_mfu": 0.22,
            "effective_bf16_tflops": 217.58,
            "reference_cloud_usd_per_hour": 2.99,
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
        },
        "AMD_XDNA2_NPU_AIE2P": {
            "device_label": "Local AMD Ryzen AI XDNA2 NPU (aie2p, 0 MiB discrete GPU VRAM)",
            "architecture": "aie2p",
            "discrete_gpu_vram_mb": 0.0,
            "host_cpu_cores_budget": 0.5,
            "peak_int8_tops": 50.0,
            "assumed_compute_utilization": 0.12,
            "effective_tflops_equiv": 6.0,
            "effective_memory_bandwidth_gb_s": 36.0,
            "reference_cloud_usd_per_hour": 0.0,
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
        },
    }


def _estimate_gpu_budget_for_matrix(
    arms: Sequence[dict[str, Any]],
    flops_per_seed_by_arm: Mapping[str, int],
    hw_profiles: Mapping[str, Mapping[str, Any]],
    *,
    num_seeds: int,
) -> dict[str, Any]:
    """Build per-arm and total estimated GPU hours and reference cloud USD costs."""
    gpu_keys = ("RTX_4090_24GB", "A100_80GB", "H100_80GB")
    per_arm_estimates: list[dict[str, Any]] = []
    totals_hours_per_seed: dict[str, float] = {k: 0.0 for k in gpu_keys}
    totals_cost_per_seed: dict[str, float] = {k: 0.0 for k in gpu_keys}

    for arm in arms:
        arm_id = arm["arm_id"]
        flops_per_seed = flops_per_seed_by_arm[arm_id]
        peak_train_mb = arm["estimated_peak_memory_mb"]["training"]["total_training_peak_mb"]
        by_device: dict[str, dict[str, Any]] = {}
        for dev in gpu_keys:
            prof = hw_profiles[dev]
            eff_flops_per_sec = float(prof["effective_bf16_tflops"]) * 1e12
            hours_per_seed = flops_per_seed / eff_flops_per_sec / 3600.0
            hours_all_seeds = hours_per_seed * num_seeds
            rate = float(prof["reference_cloud_usd_per_hour"])
            usd_per_seed = hours_per_seed * rate
            usd_all_seeds = hours_all_seeds * rate
            totals_hours_per_seed[dev] += hours_per_seed
            totals_cost_per_seed[dev] += usd_per_seed
            by_device[dev] = {
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
                "estimated_hours_per_seed": round(hours_per_seed, 4),
                "estimated_hours_all_seeds": round(hours_all_seeds, 4),
                "estimated_cloud_usd_per_seed": round(usd_per_seed, 4),
                "estimated_cloud_usd_all_seeds": round(usd_all_seeds, 4),
            }
        per_arm_estimates.append(
            {
                "arm_id": arm_id,
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
                "fits_24gb_vram": bool(peak_train_mb <= 24.0 * 1024.0 * 0.85),
                "by_device": by_device,
            }
        )

    matrix_totals: dict[str, dict[str, Any]] = {}
    for dev in gpu_keys:
        h_seed = totals_hours_per_seed[dev]
        c_seed = totals_cost_per_seed[dev]
        matrix_totals[dev] = {
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
            "estimated_hours_per_seed": round(h_seed, 4),
            "estimated_hours_all_seeds": round(h_seed * num_seeds, 4),
            "estimated_cloud_usd_per_seed": round(c_seed, 4),
            "estimated_cloud_usd_all_seeds": round(c_seed * num_seeds, 4),
        }

    return {
        "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
        "execution_status": EXECUTION_STATUS_PREREGISTERED,
        "per_arm_estimates": per_arm_estimates,
        "matrix_totals_by_device": matrix_totals,
    }


def _estimate_npu_eval_budget(
    arms: Sequence[dict[str, Any]],
    npu_profile: Mapping[str, Any],
    *,
    eval_episodes: int = 512,
    tokens_per_episode: int = 1024,
) -> dict[str, Any]:
    """Roofline inference & evaluation estimate on local AMD XDNA2 NPU (0 MiB GPU VRAM)."""
    total_eval_tokens = eval_episodes * tokens_per_episode
    eff_flops_s = float(npu_profile["effective_tflops_equiv"]) * 1e12
    eff_bw_bytes_s = float(npu_profile["effective_memory_bandwidth_gb_s"]) * 1e9
    # Compact INT8/W8A16 quantization on XDNA2 AIE2P (1 byte per weight + BF16 KV state)
    weight_quant_bytes = 1.0

    per_arm_eval: list[dict[str, Any]] = []
    total_seconds = 0.0

    for arm in arms:
        fwd_flops = int(arm["flop_accounting"]["active_flops_per_token_forward"])
        unique_params = int(arm["parameter_accounting"]["unique_params_total"])
        applied_matmul = int(arm["parameter_accounting"]["applied_matmul_params_per_token"])
        kv_state_bytes = (
            float(arm["estimated_peak_memory_mb"]["inference"]["kv_or_latent_state_mb"])
            * MIB
        )

        # Compute roofline vs unified-memory bandwidth roofline (batch-1 decode)
        compute_tps = eff_flops_s / fwd_flops
        # Effective weight bytes streamed per token (weights + loop revisit cache-miss factor)
        revisit_params = max(0, applied_matmul - unique_params)
        bytes_per_token = (
            unique_params * weight_quant_bytes
            + revisit_params * weight_quant_bytes * 0.5
            + kv_state_bytes
        )
        bw_tps = eff_bw_bytes_s / bytes_per_token
        if compute_tps <= bw_tps:
            est_tps = compute_tps
            regime = "compute_bound"
        else:
            est_tps = bw_tps
            regime = "bandwidth_bound"

        neural_eval_s = total_eval_tokens / est_tps
        solver_cpu_s = 0.0
        if arm["symbolic_solver_billing"] is not None:
            ms_per_query = float(
                arm["symbolic_solver_billing"]["deterministic_cpu_overhead_per_query"][
                    "estimated_cpu_latency_ms_per_query"
                ]
            )
            # 1 deterministic solver query per storyworld turn (assume 6 turns/episode)
            solver_cpu_s = (eval_episodes * 6 * ms_per_query) / 1000.0
        tot_s = neural_eval_s + solver_cpu_s
        total_seconds += tot_s

        per_arm_eval.append(
            {
                "arm_id": arm["arm_id"],
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
                "estimated_decode_tokens_per_sec": round(est_tps, 2),
                "roofline_regime": regime,
                "estimated_neural_eval_seconds": round(neural_eval_s, 2),
                "estimated_solver_cpu_seconds": round(solver_cpu_s, 4),
                "estimated_total_eval_seconds": round(tot_s, 2),
                "discrete_gpu_vram_mb": 0.0,
                "estimated_cloud_cost_usd": 0.0,
            }
        )

    return {
        "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
        "execution_status": EXECUTION_STATUS_PREREGISTERED,
        "target_device": "AMD_XDNA2_NPU_AIE2P",
        "discrete_gpu_vram_mb": 0.0,
        "host_cpu_cores_budget": float(npu_profile["host_cpu_cores_budget"]),
        "quantization_precision": "INT8_W8A16_AIE2P",
        "eval_protocol": {
            "eval_episodes": eval_episodes,
            "tokens_per_episode": tokens_per_episode,
            "total_eval_tokens_per_arm": total_eval_tokens,
        },
        "per_arm_eval_estimates": per_arm_eval,
        "total_all_arms_eval_seconds": round(total_seconds, 2),
        "total_estimated_cloud_cost_usd": 0.0,
    }


def validate_tournament_manifest(manifest: dict[str, Any]) -> None:
    """Validate a tournament manifest strictly against Draft 2020-12 JSON Schema."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(manifest)

    # Cross-field domain checks not expressible by isolated subschemas alone
    arms = manifest["arms"]
    arm_ids = [a["arm_id"] for a in arms]
    if len(set(arm_ids)) != 5:
        raise jsonschema.ValidationError(f"Duplicate arm_ids found: {arm_ids}")
    for arm in arms:
        if arm["arm_id"] == "symbolic_hybrid_control":
            if arm["symbolic_solver_billing"] is None:
                raise jsonschema.ValidationError(
                    "symbolic_hybrid_control requires non-null symbolic_solver_billing"
                )
        elif arm["symbolic_solver_billing"] is not None:
            raise jsonschema.ValidationError(
                f"Pure neural arm {arm['arm_id']} must have symbolic_solver_billing=None"
            )


def build_tournament_manifest(
    *,
    symbolic_solver_source_path: Path | None = None,
    strict_schema: bool = True,
) -> dict[str, Any]:
    """Build the complete STORYWORLD-100M architecture tournament manifest."""
    if symbolic_solver_source_path is not None:
        raw_solver_bytes = Path(symbolic_solver_source_path).read_bytes()
        solver_billing = bill_symbolic_solver_code(
            raw_solver_bytes,
            source_kind="external_file_override",
            source_label=_sanitize_override_label(Path(symbolic_solver_source_path)),
        )
    else:
        raw_solver_bytes = PINNED_REFERENCE_SYMBOLIC_SOLVER_SOURCE.encode("utf-8")
        solver_billing = bill_symbolic_solver_code(
            raw_solver_bytes,
            source_kind="pinned_reference_payload",
            source_label=PINNED_REFERENCE_SOLVER_LABEL,
        )

    blueprints = _arm_blueprints()
    plain_entry = _compute_arm_entry(blueprints[0])
    plain_ne = int(plain_entry["parameter_accounting"]["unique_params_non_embedding"])
    plain_tot = int(plain_entry["parameter_accounting"]["unique_params_total"])
    plain_fwd = int(plain_entry["flop_accounting"]["active_flops_per_token_forward"])
    plain_train = int(plain_entry["flop_accounting"]["active_flops_per_token_train"])

    arms: list[dict[str, Any]] = [plain_entry]
    for bp in blueprints[1:]:
        entry = _compute_arm_entry(
            bp,
            plain_non_embed=plain_ne,
            plain_total=plain_tot,
            plain_fwd_flops=plain_fwd,
            symbolic_billing=(
                solver_billing if bp.arm_id == "symbolic_hybrid_control" else None
            ),
        )
        arms.append(entry)

    matched_ids = (
        "plain_compact_student",
        "cgrt_student",
        "rlt_student",
        "ldt_student",
    )
    matched_arms = [a for a in arms if a["arm_id"] in matched_ids]
    max_ne_delta = max(
        abs(float(a["parameter_accounting"]["delta_vs_plain_non_embedding_pct"]))
        for a in matched_arms
    )
    max_tot_delta = max(
        abs(float(a["parameter_accounting"]["delta_vs_plain_total_pct"]))
        for a in matched_arms
    )

    num_seeds = len(TOURNAMENT_SEEDS)
    target_iso_flops_per_seed = plain_train * FIXED_TRAIN_TOKENS_100M

    # Matrix 1: Fixed-100M-token matched-data tournament
    iso_token_runs: list[dict[str, Any]] = []
    iso_token_flops_map: dict[str, int] = {}
    steps_100m = math.ceil(FIXED_TRAIN_TOKENS_100M / GLOBAL_BATCH_TOKENS)
    for arm in arms:
        arm_id = arm["arm_id"]
        tr_flops_tok = int(arm["flop_accounting"]["active_flops_per_token_train"])
        tot_flops_seed = tr_flops_tok * FIXED_TRAIN_TOKENS_100M
        iso_token_flops_map[arm_id] = tot_flops_seed
        iso_token_runs.append(
            {
                "arm_id": arm_id,
                "train_tokens": FIXED_TRAIN_TOKENS_100M,
                "optimizer_steps": steps_100m,
                "effective_visits": int(arm["architecture_spec"]["effective_visits"]),
                "executed_depth_layers": int(
                    arm["architecture_spec"]["executed_depth_layers"]
                ),
                "total_train_flops_per_seed": tot_flops_seed,
                "total_train_pflops_per_seed": round(tot_flops_seed / 1e15, 6),
                "total_train_flops_all_seeds": tot_flops_seed * num_seeds,
                "flops_ratio_vs_plain": round(
                    tot_flops_seed / target_iso_flops_per_seed, 6
                ),
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
            }
        )

    # Matrix 2: Compute-matched iso-FLOP ablation (matched to plain @ 100M tokens)
    iso_flop_runs: list[dict[str, Any]] = []
    iso_flop_flops_map: dict[str, int] = {}
    for arm in arms:
        arm_id = arm["arm_id"]
        tr_flops_tok = int(arm["flop_accounting"]["active_flops_per_token_train"])
        raw_iso_tokens = int(target_iso_flops_per_seed // tr_flops_tok)
        capped_tokens = min(FIXED_TRAIN_TOKENS_100M, raw_iso_tokens)
        corpus_capped = raw_iso_tokens > FIXED_TRAIN_TOKENS_100M
        realized_exact = raw_iso_tokens * tr_flops_tok
        realized_capped = capped_tokens * tr_flops_tok
        iso_flop_flops_map[arm_id] = realized_capped
        iso_flop_runs.append(
            {
                "arm_id": arm_id,
                "raw_iso_flop_tokens": raw_iso_tokens,
                "corpus_capped_single_epoch_tokens": capped_tokens,
                "corpus_epochs_required_for_exact_iso_flop": round(
                    raw_iso_tokens / FIXED_TRAIN_TOKENS_100M, 6
                ),
                "corpus_capped": corpus_capped,
                "optimizer_steps_exact_iso_flop": math.ceil(
                    raw_iso_tokens / GLOBAL_BATCH_TOKENS
                ),
                "optimizer_steps_corpus_capped": math.ceil(
                    capped_tokens / GLOBAL_BATCH_TOKENS
                ),
                "realized_train_flops_per_seed": realized_exact,
                "realized_train_flops_corpus_capped_per_seed": realized_capped,
                "tokens_ratio_vs_plain_100m": round(
                    raw_iso_tokens / FIXED_TRAIN_TOKENS_100M, 6
                ),
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
            }
        )

    hw_profiles = _hardware_profiles()
    gpu_budget_iso_token = _estimate_gpu_budget_for_matrix(
        arms, iso_token_flops_map, hw_profiles, num_seeds=num_seeds
    )
    gpu_budget_iso_flop = _estimate_gpu_budget_for_matrix(
        arms, iso_flop_flops_map, hw_profiles, num_seeds=num_seeds
    )
    npu_eval_budget = _estimate_npu_eval_budget(
        arms, hw_profiles["AMD_XDNA2_NPU_AIE2P"]
    )

    manifest_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "storyworld_100m_arch_tournament_v1",
        "study_id": STUDY_ID,
        "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
        "execution_status": EXECUTION_STATUS_PREREGISTERED,
        "approval_prerequisites": list(APPROVAL_PREREQUISITES),
        "reference_pins": dict(REFERENCE_PINS),
        "tokenizer_and_training_conventions": {
            "tokenizer_name": "SmolLM2-BPE-49152",
            "tokenizer_sha256": SMOLLM2_TOKENIZER_SHA256,
            "vocab_size": SMOLLM2_VOCAB_SIZE,
            "seq_len": SEQ_LEN,
            "tie_word_embeddings": True,
            "rope_theta": 10000.0,
            "global_batch_tokens": GLOBAL_BATCH_TOKENS,
            "train_microbatch_size": TRAIN_MICROBATCH_SIZE,
            "gradient_accumulation_steps": GRAD_ACCUM_STEPS,
            "optimizer": "AdamW",
            "adam_betas": [0.9, 0.95],
            "weight_decay_2d": 0.1,
            "weight_decay_norm_embed": 0.0,
            "grad_clip_norm": 1.0,
            "compute_dtype": "bfloat16",
            "master_weight_dtype": "float32",
            "gradient_checkpointing_default": False,
            "training_flops_multiplier": TRAINING_FLOPS_MULTIPLIER,
            "training_flops_multiplier_with_remat": TRAINING_FLOPS_MULTIPLIER_REMAT,
            "seeds": list(TOURNAMENT_SEEDS),
        },
        "parameter_matching_audit": {
            "baseline_arm_id": "plain_compact_student",
            "matched_neural_arm_ids": list(matched_ids),
            "excluded_control_arm_ids": ["symbolic_hybrid_control"],
            "excluded_control_disclosure": (
                "symbolic_hybrid_control uses a strictly smaller 4-layer neural "
                "extractor (15,370,880 total / 2,787,968 non-embedding unique params, "
                "<= plain_compact_student) paired with an exact deterministic symbolic "
                "solver billed explicitly in zstd -19 compressed code bytes and CPU ops."
            ),
            "max_allowed_relative_delta_pct": MAX_PARAM_MATCH_DELTA_PCT,
            "max_observed_non_embedding_delta_pct": round(max_ne_delta, 4),
            "max_observed_total_delta_pct": round(max_tot_delta, 4),
            "within_tolerance": (
                max_ne_delta <= MAX_PARAM_MATCH_DELTA_PCT
                and max_tot_delta <= MAX_PARAM_MATCH_DELTA_PCT
            ),
        },
        "arms": arms,
        "experimental_matrices": {
            "budget_separation_note": (
                "Parameter-matched fixed-100M-token data efficiency "
                "(iso_token_100m_matrix) and compute-matched iso-FLOP efficiency "
                "(iso_flop_compute_matched_matrix) are tracked and reported separately "
                "so extra FLOPs from K > 1 recurrent visits are never conflated with "
                "parameter-matched gains."
            ),
            "iso_token_100m_matrix": {
                "matrix_id": "iso_token_100m",
                "matching_criterion": "fixed_training_tokens_100m",
                "scientific_question": (
                    "At matched unique parameters and an identical 100,000,000-token "
                    "data budget, how much sample-efficiency gain do looped/recurrent "
                    "architectures (K > 1 visits, higher training FLOPs) achieve over "
                    "plain_compact_student?"
                ),
                "fixed_train_tokens": FIXED_TRAIN_TOKENS_100M,
                "num_seeds": num_seeds,
                "seeds": list(TOURNAMENT_SEEDS),
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
                "per_arm_runs": iso_token_runs,
            },
            "iso_flop_compute_matched_matrix": {
                "matrix_id": "iso_flop_compute_matched",
                "matching_criterion": "fixed_total_training_flops_matched_to_plain_100m",
                "scientific_question": (
                    "When total training FLOPs are matched to plain_compact_student "
                    "at 100,000,000 tokens (so K > 1 looped arms train on proportionally "
                    "fewer tokens), do looped architectures still outperform the dense "
                    "baseline?"
                ),
                "reference_arm_id": "plain_compact_student",
                "target_train_flops_per_seed": target_iso_flops_per_seed,
                "target_train_pflops_per_seed": round(
                    target_iso_flops_per_seed / 1e15, 6
                ),
                "corpus_single_epoch_token_ceiling": FIXED_TRAIN_TOKENS_100M,
                "num_seeds": num_seeds,
                "seeds": list(TOURNAMENT_SEEDS),
                "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
                "execution_status": EXECUTION_STATUS_PREREGISTERED,
                "per_arm_runs": iso_flop_runs,
            },
        },
        "estimated_compute_and_cost_budget": {
            "measurement_class": MEASUREMENT_CLASS_ESTIMATED,
            "execution_status": EXECUTION_STATUS_PREREGISTERED,
            "approval_prerequisites": list(APPROVAL_PREREQUISITES),
            "hardware_profiles": hw_profiles,
            "gpu_training_estimates_by_matrix": {
                "iso_token_100m": gpu_budget_iso_token,
                "iso_flop_compute_matched": gpu_budget_iso_flop,
            },
            "npu_inference_eval_estimates": npu_eval_budget,
        },
    }

    canonical_payload = json.dumps(
        manifest_body, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    manifest = dict(manifest_body)
    manifest["manifest_sha256_canonical"] = hashlib.sha256(canonical_payload).hexdigest()

    if strict_schema:
        validate_tournament_manifest(manifest)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint emitting a validated STORYWORLD-100M tournament run manifest."""
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate the STORYWORLD-100M architecture tournament manifest "
            "(strictly analytical/estimated; executes zero GPU/NPU/API calls)."
        )
    )
    parser.add_argument(
        "--solver-source",
        type=Path,
        default=None,
        help="Optional path to deterministic symbolic solver source file for zstd -19 billing.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output path to write the JSON manifest (defaults to stdout).",
    )
    args = parser.parse_args(argv)

    manifest = build_tournament_manifest(
        symbolic_solver_source_path=args.solver_source,
        strict_schema=True,
    )
    rendered = json.dumps(manifest, indent=2, sort_keys=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
