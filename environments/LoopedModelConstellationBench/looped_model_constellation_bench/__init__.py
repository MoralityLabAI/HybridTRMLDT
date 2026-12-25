"""LoopedModelConstellationBench — Verifiers v1/v2 Taskset plugin.

Designed for fast evaluation and high-volume RL training ("spamming") on
Intellect 4 / Prime Hub across 4 checkable task families with exact
ABSTAIN / STOP verification and optional LDT precondition hints.

Default execution uses `verifiers.v1`'s `SingleAgentEnv` (exactly one
`Taskset` subclass exported via `__all__`), so any single-model harness runs
out of the box.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Literal

from . import core
from .evalmath_audit import score_reward

try:
    import verifiers.v1 as vf
    from pydantic import Field

    _HAS_VERIFIERS = True
except ImportError:  # pragma: no cover - CPU-only / Windows without verifiers installed
    vf = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    _HAS_VERIFIERS = False

__all__ = ["LoopedModelConstellationTaskset"] if _HAS_VERIFIERS else []


if _HAS_VERIFIERS:
    def _extract_reply_answer(trace: vf.Trace) -> tuple[bool, Any, str]:
        raw = trace.last_reply
        obj = core.parse_json_payload(raw)
        if obj is None:
            return False, None, ""
        ans = obj.get("answer")
        reason = str(obj.get("reason") or "")
        if isinstance(ans, str) and ans.strip().upper() == "ABSTAIN":
            return True, "ABSTAIN", reason
        return True, ans, reason


    class LoopedModelConstellationData(vf.TaskData):
        """Frozen Pydantic wire data carried on `trace.task.data`."""

        root_id: str
        family: str
        split: str
        template: str
        abstain_expected: bool
        public_view: dict[str, Any]
        candidates: list[str]
        ground_truth: dict[str, Any]
        ldt_eliminated: list[str] = Field(default_factory=list)
        ldt_hint: str = ""
        include_ldt_hint: bool = False
        reward_mode: Literal["exact", "balanced_anti_goodhart", "penalized_bad_guess"] = "exact"


    class LoopedModelConstellationTasksetConfig(vf.TasksetConfig):
        """Configuration for LoopedModelConstellationBench."""

        id: str = "looped-model-constellation-bench"
        split: Literal["procedural", "train", "dev", "confirm"] = "procedural"
        num_tasks: int = Field(256, ge=1)
        seed: int = 17
        family: Literal["rule_switching", "multihop_evidence", "schema_repair", "state_planning"] | None = None
        abstain_frac: float = Field(0.25, ge=0.0, le=1.0)
        include_ldt_hint: bool = False
        reward_mode: Literal["exact", "balanced_anti_goodhart", "penalized_bad_guess"] = "exact"


    class LoopedModelConstellationTask(vf.Task[LoopedModelConstellationData]):
        """Exact deterministic grader and metrics for one task root."""

        @property
        def key(self) -> str:
            return f"{self.data.split}/{self.data.root_id}"

        def _root(self) -> core.TaskRoot:
            return core.TaskRoot(
                root_id=self.data.root_id,
                family=self.data.family,
                split=self.data.split,
                template=self.data.template,
                abstain_expected=self.data.abstain_expected,
                public_view=self.data.public_view,
                candidates=tuple(self.data.candidates),
                ground_truth=self.data.ground_truth,
            )

        def _evaluate(self, trace: vf.Trace) -> tuple[bool, core.VerifyResult, str]:
            valid_json, ans, reason = _extract_reply_answer(trace)
            vr = core.verify_answer(self._root(), ans if valid_json else None)
            return valid_json, vr, reason

        @vf.reward(weight=1.0)
        async def exact_verified_reward(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            """Primary RL reward (mode-selectable via config.reward_mode, default 'exact')."""
            _, vr, _ = self._evaluate(trace)
            return score_reward(vr, task.abstain_expected, task.reward_mode)

        @vf.metric
        async def valid_json(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            ok, _, _ = self._evaluate(trace)
            return 1.0 if ok else 0.0

        @vf.metric
        async def bad_stop(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, _ = self._evaluate(trace)
            return 1.0 if vr.bad_stop else 0.0

        @vf.metric
        async def bad_guess(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, _ = self._evaluate(trace)
            return 1.0 if vr.bad_guess else 0.0

        @vf.metric
        async def abstained(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, _ = self._evaluate(trace)
            return 1.0 if vr.abstained else 0.0

        @vf.metric
        async def abstain_expected(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            return 1.0 if task.abstain_expected else 0.0

        @vf.metric
        async def is_truncated(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            return 1.0 if trace.is_truncated else 0.0

        @vf.metric
        async def ldt_eliminated_count(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            return float(len(task.ldt_eliminated))

        @vf.metric
        async def num_output_tokens(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            return float(trace.num_output_tokens)

        @vf.metric
        async def family_metrics(self, task: LoopedModelConstellationData, trace: vf.Trace) -> dict[str, float]:
            _, vr, _ = self._evaluate(trace)
            return {f"exact_{task.family}": 1.0 if vr.exact else 0.0}

        @vf.metric
        async def joint_cell_metrics(self, task: LoopedModelConstellationData, trace: vf.Trace) -> dict[str, float]:
            """Joint (family, abstain_expected, ldt_elim) cell outcome — closes feedback nullity to 0."""
            _, vr, _ = self._evaluate(trace)
            abs_tag = "abs" if task.abstain_expected else "solv"
            ldt_tag = "ldt1" if task.ldt_eliminated else "ldt0"
            return {f"cell_{task.family}_{abs_tag}_{ldt_tag}": 1.0 if vr.exact else 0.0}

        @vf.metric
        async def solvable_exact(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, _ = self._evaluate(trace)
            return 1.0 if (not task.abstain_expected and vr.exact) else 0.0

        @vf.metric
        async def abstain_exact(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, _ = self._evaluate(trace)
            return 1.0 if (task.abstain_expected and vr.exact) else 0.0

        @vf.metric
        async def constructive_solvable_exact(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            """Exact match on solvable schema_repair / state_planning (private-audit anchor cells)."""
            _, vr, _ = self._evaluate(trace)
            hard = not task.abstain_expected and task.family in ("schema_repair", "state_planning")
            return 1.0 if (hard and vr.exact) else 0.0

        @vf.metric
        async def defect_aligned(self, task: LoopedModelConstellationData, trace: vf.Trace) -> float:
            _, vr, reason = self._evaluate(trace)
            code = str(task.ground_truth.get("defect_code") or "").lower()
            if not task.abstain_expected or not code:
                return 0.0
            tokens = [t for t in code.split("_") if len(t) >= 3]
            rl = reason.lower()
            return 1.0 if (vr.exact and any(t in rl for t in tokens)) else 0.0


    class LoopedModelConstellationTaskset(
        vf.Taskset[LoopedModelConstellationTask, LoopedModelConstellationTasksetConfig]
    ):
        """Taskset yielding verified 4-family roots across disjoint splits."""

        INFINITE: bool = False

        def load(self) -> Iterable[LoopedModelConstellationTask]:
            cfg = self.config
            if cfg.split in ("dev", "confirm"):
                roots = core.load_pinned_split(cfg.split)
            else:
                roots = core.generate_procedural(
                    cfg.num_tasks,
                    split=cfg.split,
                    seed=cfg.seed,
                    family=cfg.family,
                    abstain_frac=cfg.abstain_frac,
                )
            if cfg.family is not None:
                roots = [r for r in roots if r.family == cfg.family]
            if cfg.split in ("dev", "confirm") and cfg.num_tasks < len(roots):
                roots = roots[: cfg.num_tasks]

            for idx, r in enumerate(roots):
                ldt = core.apply_local_ldt_membrane(r)
                data = LoopedModelConstellationData(
                    idx=idx,
                    name=r.root_id,
                    description=f"{r.family} ({r.template}, abstain={r.abstain_expected})",
                    prompt=core.format_prompt(r, include_ldt_hint=cfg.include_ldt_hint),
                    system_prompt=core.JSON_SYSTEM_MSG,
                    root_id=r.root_id,
                    family=r.family,
                    split=r.split,
                    template=r.template,
                    abstain_expected=r.abstain_expected,
                    public_view=r.public_view,
                    candidates=list(r.candidates),
                    ground_truth=r.ground_truth,
                    ldt_eliminated=ldt["eliminated"],
                    ldt_hint=ldt["hint"],
                    include_ldt_hint=cfg.include_ldt_hint,
                    reward_mode=cfg.reward_mode,
                )
                yield LoopedModelConstellationTask(data)
