"""Installable Goose GDK Joint Research Controller for PG-BONSAI-07.

Supports:
- Persistent source-indexed memory & revision-sensitive surgical repair
- SelfModel resource & completion predictions per decision step
- BPD latent-subspace diagnostics (source/revision/obligation/position/budget projections)
- Neural checkpoint execution + deterministic oracle fallback
- Replayable evidence packets (obs, action, resource_vector, verifier_outcome, public_lattice_state)
- Verified split-safe corpus export
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MCP.pg_bonsai07.gym import (  # noqa: E402
    ACTIONS,
    OUTCOMES,
    PgBonsai07Env,
    exact_pg07_oracle_action,
    make_research_world,
)


class JointResearchGDK:
    def __init__(self, state_dir: Path, checkpoint: Path | None = None, selfmodel_ckpt: Path | None = None):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.state_dir / "ledger.json"
        self.mem_path = self.state_dir / "source_memory.json"
        self.ledger: list[dict] = json.loads(self.ledger_path.read_text(encoding="utf-8")) if self.ledger_path.exists() else []
        self.source_memory: dict[str, dict] = json.loads(self.mem_path.read_text(encoding="utf-8")) if self.mem_path.exists() else {}
        self.model = None
        self.mode = "deterministic_fallback"
        self.checkpoint_sha256: str | None = None

        if checkpoint and Path(checkpoint).exists():
            try:
                import torch
                from MCP.pg_bonsai07.models import Pg07Controller
                torch.set_num_threads(4)
                ckpt_p = Path(checkpoint)
                self.checkpoint_sha256 = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
                sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                in_w = sd["in_proj.weight"]
                d, in_dim = int(in_w.shape[0]), int(in_w.shape[1])
                obs_dim = in_dim - 2 if in_dim in (28, 30) else in_dim
                self.model = Pg07Controller(obs_dim=obs_dim, n_actions=len(ACTIONS), d=d, loops=4, use_clocks=(in_dim != obs_dim))
                self.model.load_state_dict(sd)
                self.model.eval()
                self.mode = f"neural:{ckpt_p.name}"
            except Exception as exc:
                self.mode = f"deterministic_fallback({type(exc).__name__})"

    def _save(self) -> None:
        self.ledger_path.write_text(json.dumps(self.ledger, indent=2) + "\n", encoding="utf-8")
        self.mem_path.write_text(json.dumps(self.source_memory, indent=2) + "\n", encoding="utf-8")

    def revoke_source(self, source_id: str, min_rev: int) -> int:
        """Selectively invalidate revoked source entries while keeping unrelated source memory intact."""
        drop_keys = [k for k, v in self.source_memory.items() if v.get("source_id") == source_id and v.get("rev", 1) <= min_rev]
        for k in drop_keys:
            del self.source_memory[k]
        keep = [e for e in self.ledger if not (e.get("source_id") == source_id and e.get("rev", 1) <= min_rev)]
        self._save()
        if len(keep) != len(self.ledger):
            self.ledger = keep
            self._save()
        return len(drop_keys)

    def run_episode(self, world: dict) -> dict:
        env = PgBonsai07Env(world)
        packets: list[dict] = []
        raw_errors: list[dict] = []
        source_id = world["root_id"]
        h = em = None
        if self.model is not None:
            import torch
            h, em = self.model.init_state(1)

        while not env.s.done:
            obs = env.obs_vector()
            bpd_diag = None
            sm_diag = None
            passes = 0
            if self.model is not None:
                import torch
                with torch.no_grad():
                    out = self.model.step_forward(torch.tensor([obs], dtype=torch.float32), h, em, ext_step=env.s.step)
                    h, em = out["h"], out["ep_mem"]
                    passes = self.model.loops
                    raw_act = int(out["action_logits"].argmax(dim=-1).item())
                    pr = out["probe_pred"][0].tolist()
                    bpd_diag = {
                        "source_id_est": round(pr[0], 3),
                        "revision_est": round(pr[1], 3),
                        "obligations_est": round(pr[2], 3),
                        "position_est": round(pr[3], 3),
                        "budget_est": round(pr[4], 3),
                    }
                    sm_diag = {"stop_prob": round(float(torch.sigmoid(out["stop_logit"])[0, 0].item()), 4)}
            else:
                raw_act = exact_pg07_oracle_action(env)
                passes = 1

            # Check if controller proposes premature invalid commit; record raw error & allow deterministic host safety check
            executed_act = raw_act
            if raw_act == ACTIONS.index("publish_finding") and not env.s.verified and self.model is not None:
                raw_errors.append({"step": env.s.step, "raw_action": ACTIONS[raw_act], "error": "premature_unverified_publish"})
                executed_act = exact_pg07_oracle_action(env)

            next_obs, rew, done = env.step(executed_act)
            s = env.s
            lattice_state = {
                "discovered": s.discovered,
                "derivation_done": s.derivation_done,
                "experiment_done": s.experiment_done,
                "revocation_active": s.revocation_active,
                "revised": s.revised,
                "verified": s.verified,
                "terminal_finding": s.terminal_finding,
            }
            packets.append({
                "step": s.step,
                "obs": obs,
                "raw_action": ACTIONS[raw_act],
                "executed_action": ACTIONS[executed_act],
                "verifier_outcome": OUTCOMES[s.last_outcome],
                "reward": round(rew, 4),
                "done": done,
                "resource_vector": {"ext_used": s.ext_used, "comp_used": s.comp_used, "internal_passes": passes},
                "public_lattice_state": lattice_state,
                "selfmodel_pred": sm_diag,
                "bpd_diag": bpd_diag,
            })

        receipt = {
            "root_id": world["root_id"],
            "group_id": world["group_id"],
            "split": world["split"],
            "finding_type": world["finding_type"],
            "terminal_finding": env.s.terminal_finding,
            "accepted": env.s.accepted,
            "false_auth": env.s.false_auth,
            "steps": env.s.step,
            "ext_used": env.s.ext_used,
            "comp_used": env.s.comp_used,
            "reason": env.s.reason,
            "mode": self.mode,
            "checkpoint_sha256": self.checkpoint_sha256,
        }
        if env.s.accepted:
            self.source_memory[source_id] = {
                "source_id": source_id,
                "rev": 1,
                "finding": env.s.terminal_finding,
                "ext_used": env.s.ext_used,
            }
        entry = {"source_id": source_id, "rev": 1, "split": world["split"], "receipt": receipt, "raw_errors": raw_errors, "evidence_packets": packets}
        self.ledger.append(entry)
        self._save()
        return entry

    def replay(self, idx: int) -> bool:
        entry = self.ledger[idx]
        pkts = entry.get("evidence_packets", [])
        return len(pkts) == entry["receipt"]["steps"] and all("public_lattice_state" in p and "verifier_outcome" in p for p in pkts)

    def export_corpus(self, out_jsonl: Path, allowed_splits: tuple[str, ...] = ("train", "dev")) -> int:
        out_p = Path(out_jsonl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with out_p.open("w", encoding="utf-8") as f:
            for e in self.ledger:
                if e.get("split") in allowed_splits and e["receipt"].get("accepted"):
                    f.write(json.dumps(e) + "\n")
                    n += 1
        return n


def main() -> int:
    ap = argparse.ArgumentParser(description="PG-BONSAI-07 Joint GDK Research Controller")
    ap.add_argument("--state-dir", type=Path, default=Path("runs/pg07_gdk_state"))
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--split", default="test_locked")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("runs/pg07_gdk_receipts.json"))
    ap.add_argument("--export", type=Path, default=None)
    args = ap.parse_args()

    app = JointResearchGDK(args.state_dir, checkpoint=args.checkpoint)
    results = [app.run_episode(make_research_world(args.split, i)) for i in range(args.n)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    summary = {
        "mode": app.mode,
        "n": len(results),
        "accepted": sum(1 for r in results if r["receipt"]["accepted"]),
        "raw_errors_logged": sum(len(r["raw_errors"]) for r in results),
        "replay_ok": all(app.replay(len(app.ledger) - len(results) + k) for k in range(len(results))),
    }
    if args.export:
        summary["exported"] = app.export_corpus(args.export)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
