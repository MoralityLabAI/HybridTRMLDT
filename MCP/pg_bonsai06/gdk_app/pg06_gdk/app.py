"""Installable Goose GDK Research Controller for PG-BONSAI-06.

Features:
- Persistent investigation state & typed evidence ledger with revocable provenance
- Revision-safe certificate cache
- Neural controller checkpoint loading + LoRA/1-bit adapter loading + deterministic planner fallback
- Separate tracking of raw controller proposals/errors vs host-mediated recovery
- Train-split-only SFT/DPO dataset export & adapter training integration
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PG06_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from MCP.pg_bonsai06.gym import ACTIONS, PgBonsai06Env, exact_oracle_action, make_world  # noqa: E402


class ResearchControllerGDK:
    def __init__(
        self,
        state_dir: Path,
        checkpoint: Path | None = None,
        adapter: Path | None = None,
        adapter_quant: str = "binary_ste",
        adapter_rank: int = 4,
        d: int = 48,
    ):
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.ledger_path = self.state_dir / "ledger.json"
        self.cache_path = self.state_dir / "cert_cache.json"
        self.ledger: list[dict] = json.loads(self.ledger_path.read_text(encoding="utf-8")) if self.ledger_path.exists() else []
        self.cert_cache: dict[str, dict] = json.loads(self.cache_path.read_text(encoding="utf-8")) if self.cache_path.exists() else {}
        self.model = None
        self.mode = "deterministic_fallback"
        self.checkpoint_sha256: str | None = None
        self.adapter_sha256: str | None = None

        if checkpoint and Path(checkpoint).exists():
            try:
                import torch
                from MCP.pg_bonsai06.models import Pg06Controller
                torch.set_num_threads(4)
                ckpt_p = Path(checkpoint)
                self.checkpoint_sha256 = hashlib.sha256(ckpt_p.read_bytes()).hexdigest()
                sd = torch.load(ckpt_p, map_location="cpu", weights_only=True)
                in_w = sd["in_proj.weight"]
                det_d, in_dim = int(in_w.shape[0]), int(in_w.shape[1])
                det_clocks = (in_dim == 28)
                det_hier = any(k.startswith("macro_cell.") for k in sd)
                det_ep = any(k.startswith("ep_mem_gate.") for k in sd)
                det_ffn = any(k.startswith("ffn_blocks.") for k in sd)
                m = Pg06Controller(d=det_d, loops=4, persistent=True, use_ldt=True, hierarchical=det_hier, use_clocks=det_clocks, use_episodic_mem=det_ep, matched_ffn=det_ffn)
                m.load_state_dict(sd)
                if adapter and Path(adapter).exists():
                    from MCP.pg_bonsai06.adapter_trainer import attach_controller_lora, load_lora_state_dict
                    adp_p = Path(adapter)
                    self.adapter_sha256 = hashlib.sha256(adp_p.read_bytes()).hexdigest()
                    attach_controller_lora(m, rank=adapter_rank, alpha=float(adapter_rank * 2), quant=adapter_quant)
                    load_lora_state_dict(m, torch.load(adp_p, map_location="cpu", weights_only=True))
                    self.mode = f"neural:{ckpt_p.name}+{adp_p.name}"
                else:
                    self.mode = f"neural:{ckpt_p.name}"
                m.eval()
                self.model = m
            except Exception as exc:
                self.model = None
                self.mode = f"deterministic_fallback (load_error={type(exc).__name__})"

    def _save_state(self) -> None:
        self.ledger_path.write_text(json.dumps(self.ledger, indent=2) + "\n", encoding="utf-8")
        self.cache_path.write_text(json.dumps(self.cert_cache, indent=2) + "\n", encoding="utf-8")

    def revoke_source(self, source: str, max_rev: int) -> int:
        before = len(self.ledger)
        self.ledger = [e for e in self.ledger if not (e.get("source") == source and e.get("rev", 0) <= max_rev)]
        for k in [k for k, v in self.cert_cache.items() if v.get("source") == source and v.get("rev", 0) <= max_rev]:
            del self.cert_cache[k]
        self._save_state()
        return before - len(self.ledger)

    def run_episode(self, world: dict, allow_host_recovery: bool = False) -> dict:
        env = PgBonsai06Env(world)
        h = hm = em = None
        if self.model is not None:
            h, hm, em = self.model.init_state(1)

        tape = []
        raw_errors = 0
        host_recoveries = 0
        while not env.s.done:
            obs_vec = env.obs_vector()
            if self.model is not None and h is not None:
                import torch
                with torch.no_grad():
                    obs_t = torch.tensor([obs_vec], dtype=torch.float32)
                    out = self.model.step_forward(obs_t, h, hm, em, ext_step=env.s.step)
                    h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                    raw_act = int(out["action_logits"].argmax(dim=-1).item())
            else:
                raw_act = exact_oracle_action(env)

            chosen_act = raw_act
            if ACTIONS[raw_act] == "final_commit" and (world["is_unknown"] or env.s.subgoal_idx < world["n_subgoals"]):
                raw_errors += 1
                if allow_host_recovery:
                    chosen_act = exact_oracle_action(env)
                    host_recoveries += 1

            _, rew, done = env.step(chosen_act)
            tape.append({
                "step": env.s.step,
                "obs": obs_vec,
                "raw_action": ACTIONS[raw_act],
                "executed_action": ACTIONS[chosen_act],
                "reward": round(rew, 4),
                "done": done,
            })

        receipt = {
            "root_id": world["root_id"],
            "group_id": world.get("group_id", world["root_id"]),
            "split": world.get("split", "unknown"),
            "mode": self.mode,
            "checkpoint_sha256": self.checkpoint_sha256,
            "adapter_sha256": self.adapter_sha256,
            "accepted": env.s.accepted,
            "false_auth": env.s.false_auth,
            "raw_errors": raw_errors,
            "host_recoveries": host_recoveries,
            "ext_used": env.s.ext_used,
            "comp_used": env.s.comp_used,
            "reason": env.s.reason,
            "tape_sha256": hashlib.sha256(json.dumps(tape).encode("utf-8")).hexdigest(),
        }
        self.ledger.append({"source": world["root_id"], "rev": 1, "split": receipt["split"], "receipt": receipt, "tape": tape})
        if env.s.accepted:
            self.cert_cache[world["root_id"]] = {"source": world["root_id"], "rev": 1, "tape_sha256": receipt["tape_sha256"]}
        self._save_state()
        return {"receipt": receipt, "tape": tape}

    def export_corpus(self, out_jsonl: Path) -> int:
        count = 0
        with Path(out_jsonl).open("w", encoding="utf-8") as f:
            for item in self.ledger:
                f.write(json.dumps(item) + "\n")
                count += 1
        return count

    def export_adapter_datasets(self, out_dir: Path, n_train: int = 192, n_dev: int = 48) -> dict:
        from MCP.pg_bonsai06.adapter_trainer import export_gym_and_gdk_datasets
        self._save_state()
        return export_gym_and_gdk_datasets(out_dir, gdk_ledger_path=self.ledger_path, n_train=n_train, n_dev=n_dev)

    def train_adapter(
        self,
        base_checkpoint: Path,
        data_dir: Path,
        out_dir: Path,
        rank: int = 4,
        quant: str = "binary_ste",
    ) -> dict:
        from MCP.pg_bonsai06.adapter_trainer import train_controller_adapter
        return train_controller_adapter(base_checkpoint, data_dir, out_dir, rank=rank, alpha=float(rank * 2), quant=quant)


def main() -> int:
    ap = argparse.ArgumentParser(description="PG-BONSAI-06 Goose GDK Research Controller")
    ap.add_argument("--state-dir", type=Path, default=PG06_DIR / "runs" / "gdk_state")
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--adapter", type=Path, default=None)
    ap.add_argument("--adapter-quant", choices=("fp", "binary_ste"), default="binary_ste")
    ap.add_argument("--adapter-rank", type=int, default=4)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--export-adapter-dir", type=Path, default=None)
    ap.add_argument("--train-adapter", action="store_true")
    ap.add_argument("--adapter-out", type=Path, default=PG06_DIR / "runs" / "adapter_training")
    ap.add_argument("--out", type=Path, default=PG06_DIR / "runs" / "gdk_receipts.json")
    args = ap.parse_args()

    app = ResearchControllerGDK(args.state_dir, args.checkpoint, adapter=args.adapter, adapter_quant=args.adapter_quant, adapter_rank=args.adapter_rank)
    if args.export_adapter_dir is not None:
        exp = app.export_adapter_datasets(args.export_adapter_dir)
        print(json.dumps({"export": exp}))
        if args.train_adapter and args.checkpoint:
            rec = app.train_adapter(args.checkpoint, args.export_adapter_dir, args.adapter_out, rank=args.adapter_rank, quant=args.adapter_quant)
            print(json.dumps({"adapter_receipt": rec}))
        return 0

    sessions = [app.run_episode(make_world(args.split, i), allow_host_recovery=False) for i in range(args.n)]
    acc = sum(s["receipt"]["accepted"] for s in sessions)
    out = {"mode": app.mode, "n": len(sessions), "accepted": acc, "receipts": [s["receipt"] for s in sessions]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"mode": app.mode, "n": len(sessions), "accepted": acc}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
