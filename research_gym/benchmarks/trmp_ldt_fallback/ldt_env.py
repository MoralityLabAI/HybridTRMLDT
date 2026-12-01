"""Stage B LDT-integrated Certificate-Aware Fallback Gym Environment.

Integrates start/advance/fallback/abstain actions with:
  - Native LDT BeastSnapshot / ActionEvidence / ApprovalReceipt host authorization
    (research_gym.core.dual_ldt) so untrusted controller actions cannot bypass
    budgets, terminal locks, or soft-deadline rules.
  - Native typed soundness lattice membrane (research_gym.core.hybrid) tracking
    epistemic status of SAT certificates, verified DRAT UNSAT proofs, trusted
    solver verdicts, and UNKNOWN outcomes.
  - General k-CNF native incremental local search (native_ext.so).
  - Proof-producing CDCL + independent C++ DRAT replay, Z3 persistent backend,
    and hard-timeout / hard-memory-capped subprocess fallback.
"""
from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repository root is importable for research_gym.core
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from research_gym.core.dual_ldt import ActionEvidence, ApprovalReceipt, BeastSnapshot
from research_gym.core.hybrid import (
    CandidateState,
    HybridMode,
    LatticeProposal,
    certify_and_apply_verified,
)
from research_gym.core.typed_soundness import SoundnessType

from families import (
    CNFInstance,
    canonical_formula_hash,
    extract_public_formula_features,
    pack_csr,
)
from solver_backends import (
    ExactSolveResult,
    KSearchCandidate,
    verify_cnf_sat,
)

NOISES: Tuple[float, ...] = (0.15, 0.35, 0.55)
PHASES: Tuple[str, ...] = ("none", "best", "shuffled")


class LDTFallbackEpisode:
    """Host-owned LDT fallback episode over any valid k-CNF formula."""

    def __init__(
        self,
        n: int,
        clauses: Sequence[Sequence[int]],
        seed: int,
        backend: Any,
        *,
        max_flips: int = 8192,
        max_candidates: int = 4,
        soft_cpu_ns: Optional[int] = None,
        instance_meta: Optional[Dict[str, Any]] = None,
    ):
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()

        self.n = int(n)
        self.clauses: Tuple[Tuple[int, ...], ...] = tuple(tuple(int(l) for l in cl) for cl in clauses)
        self.m = len(self.clauses)
        if self.n < 1 or self.m == 0:
            raise ValueError("Non-empty CNF formula with n >= 1 required")
        for cl in self.clauses:
            if not cl:
                raise ValueError("Empty clause not permitted in episode input")
            seen_vars = set()
            for lit in cl:
                v = abs(lit)
                if v < 1 or v > self.n:
                    raise ValueError(f"Literal {lit} out of range 1..{self.n}")
                if v in seen_vars:
                    raise ValueError(f"Duplicate variable {v} in clause {cl}")
                seen_vars.add(v)
        if max_flips < 0 or max_candidates < 1 or (soft_cpu_ns is not None and soft_cpu_ns <= 0):
            raise ValueError("Invalid budget parameters")

        self.seed = int(seed)
        self.backend = backend
        self.max_flips = int(max_flips)
        self.max_candidates = int(max_candidates)
        self.soft_cpu_ns = soft_cpu_ns
        self.instance_meta = dict(instance_meta or {})
        self.formula_sha256 = self.instance_meta.get("formula_sha256") or canonical_formula_hash(self.n, self.clauses)

        self._offsets, self._lits = pack_csr(self.clauses)
        self.public_features = extract_public_formula_features(self.n, self.clauses)

        self.candidates: List[KSearchCandidate] = []
        self.used_flips = 0
        self.done = False
        self.status = "UNKNOWN"
        self.evidence = "none"
        self.assignment: Optional[List[int]] = None
        self.proof_meta: Dict[str, Any] = {}
        self.drat_proof_lines: Optional[List[str]] = None

        # LDT typed lattice state over epistemic verdict domain: {SAT, UNSAT}
        self.lattice_state = CandidateState({"verdict": frozenset({"SAT", "UNSAT"})})
        self.membrane_events: List[Dict[str, Any]] = []
        self.beast_audit: List[Dict[str, Any]] = []
        self.actions: List[Dict[str, Any]] = []
        self.step_index = 0

        # Granular cost accounting (nanoseconds)
        self.setup_cpu_ns = time.process_time_ns() - c0
        self.search_cpu_ns = 0
        self.controller_cpu_ns = 0
        self.fallback_cpu_ns = 0
        self.verify_cpu_ns = 0
        self.serialization_cpu_ns = 0
        self.total_cpu_ns = self.setup_cpu_ns
        self.wall_ns = time.perf_counter_ns() - w0

    @classmethod
    def from_instance(
        cls,
        inst: CNFInstance,
        backend: Any,
        *,
        episode_seed_offset: int = 50000,
        max_flips: int = 8192,
        max_candidates: int = 4,
        soft_cpu_ns: Optional[int] = None,
    ) -> "LDTFallbackEpisode":
        return cls(
            inst.n,
            inst.clauses,
            inst.seed + episode_seed_offset,
            backend,
            max_flips=max_flips,
            max_candidates=max_candidates,
            soft_cpu_ns=soft_cpu_ns,
            instance_meta=inst.public_meta(),
        )

    def charge_controller_cpu(self, delta_cpu_ns: int) -> None:
        d = max(0, int(delta_cpu_ns))
        self.controller_cpu_ns += d
        self.total_cpu_ns += d

    def build_beast_snapshot(self) -> BeastSnapshot:
        """Construct immutable host-owned BeastSnapshot for the current decision epoch."""
        epoch = f"{self.formula_sha256[:12]}:step{self.step_index}"
        soft_hit = self.soft_cpu_ns is not None and self.total_cpu_ns >= self.soft_cpu_ns
        can_start = (not self.done) and (not soft_hit) and (len(self.candidates) < self.max_candidates)
        can_advance = (not self.done) and (not soft_hit) and (len(self.candidates) > 0) and (self.used_flips < self.max_flips)
        can_fallback = (not self.done) and (not soft_hit)
        can_abstain = not self.done

        ev = {
            "start": ActionEvidence(
                positive=can_start,
                negative=not can_start,
                possible_tags=(frozenset({"heuristic_init"}),),
            ),
            "advance": ActionEvidence(
                positive=can_advance,
                negative=not can_advance,
                possible_tags=(frozenset({"heuristic_step"}),),
            ),
            "fallback": ActionEvidence(
                positive=can_fallback,
                negative=not can_fallback,
                possible_tags=(frozenset({"symbolic_exact"}),),
            ),
            "abstain": ActionEvidence(
                positive=can_abstain,
                negative=not can_abstain,
                possible_tags=(frozenset({"safe_unknown"}),),
            ),
        }
        return BeastSnapshot(
            epoch=epoch,
            actions=("start", "advance", "fallback", "abstain"),
            forbidden_tags=frozenset({"unverified_unsat_claim", "budget_overflow"}),
            evidence=ev,
            halted=self.done,
        )

    def _authorize_action(self, kind: str) -> ApprovalReceipt:
        snap = self.build_beast_snapshot()
        if kind not in snap.evidence:
            self.beast_audit.append({"step": self.step_index, "action": kind, "status": "unknown_action"})
            raise ValueError(f"unknown action: {kind!r}")
        st = snap.status(kind)
        digest = snap.digest()
        self.beast_audit.append(
            {
                "step": self.step_index,
                "epoch": snap.epoch,
                "action": kind,
                "status": st,
                "snapshot_digest": digest[:16],
            }
        )
        if st == "halted":
            raise RuntimeError("terminal episode (blocked by LDT Beast membrane)")
        if st != "authorized":
            if self.soft_cpu_ns is not None and self.total_cpu_ns >= self.soft_cpu_ns and kind != "abstain":
                raise RuntimeError("soft budget reached; abstain required (blocked by LDT Beast membrane)")
            raise ValueError(f"action {kind!r} denied by LDT Beast membrane: {st}")
        return ApprovalReceipt(action=kind, epoch=snap.epoch, snapshot_digest=digest)

    def observe(self, include_formula: bool = False, charge_serialization: bool = False) -> Dict[str, Any]:
        """Return strictly public-only observation (no planted assignment, oracle verdict, or future trace)."""
        t0 = time.process_time_ns()
        obs: Dict[str, Any] = {
            "n": self.n,
            "m": self.m,
            "density": self.m / float(self.n),
            "formula_sha256": self.formula_sha256,
            "remaining_flips": self.max_flips - self.used_flips,
            "remaining_candidates": self.max_candidates - len(self.candidates),
            "used_flips": self.used_flips,
            "cpu_ns": self.total_cpu_ns,
            "soft_cpu_ns": self.soft_cpu_ns,
            "done": self.done,
            "status": self.status,
            "public_features": [float(x) for x in self.public_features],
            "candidates": [
                {
                    "id": i,
                    "noise": c.noise,
                    "used": int(c.stats[0]),
                    "best_unsatisfied": int(c.stats[1]),
                    "current_unsatisfied": int(c.stats[2]),
                    "last_improvement": int(c.stats[3]),
                    "stall": int(c.stats[4]),
                }
                for i, c in enumerate(self.candidates)
            ],
        }
        if include_formula:
            obs["clauses"] = [list(cl) for cl in self.clauses]
        if charge_serialization:
            _ = json.dumps(obs, separators=(",", ":"))
            dt = time.process_time_ns() - t0
            self.serialization_cpu_ns += dt
            self.total_cpu_ns += dt
        return obs

    def _certify_terminal_verdict(
        self,
        status: str,
        assignment: Optional[List[int]],
        evidence: str,
        proof_meta: Optional[Dict[str, Any]] = None,
        drat_proof_lines: Optional[List[str]] = None,
    ) -> None:
        """Pass terminal verdict through the typed soundness membrane."""
        if status == "SAT":
            target_state = CandidateState({"verdict": frozenset({"SAT"})})
            claimed = SoundnessType.ENV_SOUND_DEAD
            verified_ok = evidence == "independent_sat_certificate" and assignment is not None
        elif status == "UNSAT":
            target_state = CandidateState({"verdict": frozenset({"UNSAT"})})
            if evidence == "verified_unsat_drat_proof":
                claimed = SoundnessType.ENV_SOUND_DEAD
                verified_ok = True
            else:
                # Trusted solver verdict without independently replayed DRAT proof is MODEL_SOUND, NOT ENV_SOUND!
                claimed = SoundnessType.MODEL_SOUND_DEAD
                verified_ok = False
        else:
            target_state = self.lattice_state
            claimed = SoundnessType.UNKNOWN
            verified_ok = False

        proposal = LatticeProposal(
            proposed_state=target_state,
            soundness=claimed,
            mode=HybridMode.ABSTAIN if status == "UNKNOWN" else HybridMode.DEDUCE,
            metadata={"status": status, "evidence": evidence},
        )

        def host_verifier(_prop: LatticeProposal, _ctx: Any) -> SoundnessType:
            if verified_ok:
                return SoundnessType.ENV_SOUND_DEAD
            if status == "UNSAT" and evidence == "trusted_solver_verdict":
                return SoundnessType.MODEL_SOUND_DEAD
            return SoundnessType.UNKNOWN

        res = certify_and_apply_verified(
            self.lattice_state,
            proposal,
            provenance_verifier=host_verifier,
            require_progress=False,
        )
        if res.accepted:
            self.lattice_state = res.after
        self.membrane_events.append(
            {
                "status": status,
                "evidence": evidence,
                "membrane_accepted_hard_env_sound": bool(res.accepted),
                "verified_soundness": res.verified_soundness.value if res.verified_soundness else "unknown",
                "reason": res.reason,
            }
        )
        self.done = True
        self.status = status
        self.assignment = assignment
        self.evidence = evidence
        self.proof_meta = dict(proof_meta or {})
        self.drat_proof_lines = drat_proof_lines

    def _maybe_sat_from_candidate(self, cand: KSearchCandidate) -> None:
        if int(cand.stats[1]) == 0:
            v0 = time.process_time_ns()
            a = cand.best().tolist()
            ok = verify_cnf_sat(self.clauses, a, self.n)
            v_ns = time.process_time_ns() - v0
            self.verify_cpu_ns += v_ns
            if not ok:
                raise RuntimeError("local search claimed invalid SAT witness")
            self._certify_terminal_verdict("SAT", a, "independent_sat_certificate")

    def step(self, action: Dict[str, Any]) -> Dict[str, Any]:
        w0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        a = dict(action)
        kind = str(a.get("action", ""))
        receipt = self._authorize_action(kind)

        if kind == "start":
            noise = float(a["noise"])
            if noise not in NOISES:
                raise ValueError(f"invalid noise {noise}; expected one of {NOISES}")
            idx = len(self.candidates)
            cand = KSearchCandidate(self.n, self._offsets, self._lits, self.seed + 104729 * idx, noise)
            self.candidates.append(cand)
            self._maybe_sat_from_candidate(cand)
            step_cpu = time.process_time_ns() - c0
            self.search_cpu_ns += max(0, step_cpu - self.verify_cpu_ns if self.done else step_cpu)
            self.total_cpu_ns += step_cpu

        elif kind == "advance":
            cid = a.get("candidate")
            k = a.get("flips")
            if type(cid) is not int or not (0 <= cid < len(self.candidates)):
                raise ValueError("invalid candidate id")
            if type(k) is not int or not (0 < k <= self.max_flips - self.used_flips):
                raise ValueError("invalid flip budget")
            cand = self.candidates[cid]
            old_used = int(cand.stats[0])
            v_before = self.verify_cpu_ns
            cand.advance(k)
            self.used_flips += int(cand.stats[0]) - old_used
            self._maybe_sat_from_candidate(cand)
            step_cpu = time.process_time_ns() - c0
            v_delta = self.verify_cpu_ns - v_before
            self.search_cpu_ns += max(0, step_cpu - v_delta)
            self.total_cpu_ns += step_cpu

        elif kind == "fallback":
            phase = str(a.get("phase", "none"))
            if phase not in PHASES:
                raise ValueError(f"invalid phase {phase!r}")
            hint = None
            if phase != "none":
                if not self.candidates:
                    raise ValueError("phase preference requires at least one candidate")
                best_cand = min(self.candidates, key=lambda x: int(x.stats[1]))
                hint = best_cand.best()
                if phase == "shuffled":
                    np.random.default_rng(self.seed + 99991).shuffle(hint)
            res: ExactSolveResult = self.backend.solve(self.n, self.clauses, hint)
            # Use backend's full solver+verify CPU accounting (which includes child process CPU in isolated mode!)
            local_overhead = time.process_time_ns() - c0
            # Avoid double-counting in-process CPU vs child CPU: take max(local_overhead, solver+verify)
            charged_fb = max(local_overhead, int(res.solver_cpu_ns) + int(res.verify_cpu_ns))
            self.fallback_cpu_ns += int(res.solver_cpu_ns)
            self.verify_cpu_ns += int(res.verify_cpu_ns)
            self.total_cpu_ns += charged_fb
            self._certify_terminal_verdict(
                res.status,
                res.assignment,
                res.evidence,
                proof_meta=res.proof_meta,
                drat_proof_lines=res.drat_proof_lines,
            )
            step_cpu = charged_fb

        elif kind == "abstain":
            self._certify_terminal_verdict("UNKNOWN", None, "abstained")
            step_cpu = time.process_time_ns() - c0
            self.total_cpu_ns += step_cpu

        else:
            raise ValueError(f"unknown action: {kind!r}")

        self.step_index += 1
        self.wall_ns += time.perf_counter_ns() - w0
        obs = self.observe(include_formula=False, charge_serialization=False)
        self.actions.append(
            {
                "step": self.step_index,
                "action": a,
                "approval_epoch": receipt.epoch,
                "cpu_ns": int(step_cpu),
                "best_unsat": min((c["best_unsatisfied"] for c in obs["candidates"]), default=self.m),
                "used_flips": self.used_flips,
                "done": self.done,
                "status": self.status,
            }
        )
        return obs

    def receipt(
        self,
        cost_per_ms: float = 0.01,
        *,
        amortized_overhead_cpu_ns: int = 0,
        include_clauses: bool = False,
        include_assignment: bool = True,
    ) -> Dict[str, Any]:
        completed = int(self.status in ("SAT", "UNSAT"))
        verified_sat = int(self.evidence == "independent_sat_certificate")
        verified_unsat_drat = int(self.evidence == "verified_unsat_drat_proof")
        trusted_unsat = int(self.evidence == "trusted_solver_verdict")
        proof_export_eligible = bool(verified_sat or verified_unsat_drat)
        full_cpu_ns = int(self.total_cpu_ns) + int(amortized_overhead_cpu_ns)
        rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

        rec: Dict[str, Any] = {
            "schema": "TRMP-LDT-FALLBACK-GYM-01/v2",
            "seed": self.seed,
            "formula_sha256": self.formula_sha256,
            "n": self.n,
            "m": self.m,
            "instance_meta": self.instance_meta,
            "status": self.status,
            "evidence": self.evidence,
            "completed": completed,
            "verified_sat": verified_sat,
            "verified_unsat_drat": verified_unsat_drat,
            "trusted_unsat_verdict": trusted_unsat,
            "proof_export_eligible": proof_export_eligible,
            "used_flips": self.used_flips,
            "num_candidates": len(self.candidates),
            "used_fallback": any(x["action"].get("action") == "fallback" for x in self.actions),
            "abstained": self.evidence == "abstained",
            "timed_out": self.evidence == "hard_timeout",
            "oom_killed": self.evidence == "hard_memory_limit",
            "cpu_ns": full_cpu_ns,
            "episode_cpu_ns": int(self.total_cpu_ns),
            "setup_cpu_ns": int(self.setup_cpu_ns),
            "search_cpu_ns": int(self.search_cpu_ns),
            "controller_cpu_ns": int(self.controller_cpu_ns),
            "fallback_cpu_ns": int(self.fallback_cpu_ns),
            "verify_cpu_ns": int(self.verify_cpu_ns),
            "serialization_cpu_ns": int(self.serialization_cpu_ns),
            "amortized_overhead_cpu_ns": int(amortized_overhead_cpu_ns),
            "wall_ns": int(self.wall_ns),
            "peak_rss_kib": rss_kib,
            "backend": getattr(self.backend, "mode", str(type(self.backend).__name__)),
            "backend_setup_cpu_ns": int(getattr(self.backend, "setup_cpu_ns", 0)),
            "reward": completed - cost_per_ms * (full_cpu_ns / 1e6),
            "cost_per_ms": cost_per_ms,
            "proof_meta": self.proof_meta,
            "membrane_events": self.membrane_events,
            "actions": self.actions,
        }
        if include_assignment and self.assignment is not None:
            rec["assignment"] = self.assignment
        if include_clauses:
            rec["clauses"] = [list(cl) for cl in self.clauses]
        return rec

    def close(self) -> None:
        c0 = time.process_time_ns()
        for c in self.candidates:
            c.close()
        dt = time.process_time_ns() - c0
        self.total_cpu_ns += dt

    def __enter__(self) -> "LDTFallbackEpisode":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
