"""PG-BONSAI-06 Adapter Training from Gym Trajectories and Goose GDK Ledger.

Supports:
1. Exporting train/dev-only SFT and same-root DPO datasets from PgBonsai06Env and ResearchControllerGDK
   (in exact bonsai-gym canary.py JSONL format, with strict quarantine of test/confirm/ood splits).
2. Attaching and training rank-r LoRA (FP32 or 1-bit binary_ste) + SFT + DPO (beta=0.1) adapters
   on frozen Pg06Controller checkpoints, with zero-init parity and reload parity checks.
3. Launching bonsai-gym/scripts/canary.py for Ternary-Bonsai-2-2B-PTQ1_0.gguf when GPU power permits.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06_DIR = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    torch.set_num_threads(4)
    from MCP.pg_bonsai06.models import Pg06Controller  # noqa: E402
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Pg06Controller = Any  # type: ignore[assignment,misc]

from MCP.pg_bonsai06.gym import ACTIONS, N_ACTIONS, OUTCOMES, PgBonsai06Env, exact_oracle_action, make_world  # noqa: E402

ALLOWED_TRAIN_SPLITS = {"train", "dev"}
QUARANTINED_SPLITS = {"test_locked", "transfer_ood", "confirm_sealed", "test"}


def _portable_path(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.name


def _binary_ste(w):
    scale = w.abs().mean().clamp_min(1e-8)
    q = w.sign() * scale
    return w + (q - w).detach()


if nn is not None:
    class LoRALinear(nn.Module):
        """Rank-r LoRA wrapper (FP or 1-bit binary_ste) over a frozen nn.Linear."""

        def __init__(self, base: nn.Linear, rank: int = 4, alpha: float = 8.0, quant: str = "binary_ste"):
            super().__init__()
            self.base = base
            for p in self.base.parameters():
                p.requires_grad = False
            self.rank = rank
            self.scale = alpha / float(rank)
            self.quant = quant
            self.lora_A = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
            self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = _binary_ste(self.lora_A) if self.quant == "binary_ste" else self.lora_A
            b = _binary_ste(self.lora_B) if self.quant == "binary_ste" else self.lora_B
            return self.base(x) + (F.linear(F.linear(x, a), b)) * self.scale
else:
    LoRALinear = Any  # type: ignore[assignment,misc]


def attach_controller_lora(model: Pg06Controller, rank: int = 4, alpha: float = 8.0, quant: str = "binary_ste") -> list:
    """Freeze base controller and wrap linear projections with trainable LoRA adapters."""
    if torch is None:
        raise RuntimeError("torch is required for neural adapter attachment")
    for p in model.parameters():
        p.requires_grad = False

    def wrap_attr(parent: nn.Module, attr: str) -> None:
        mod = getattr(parent, attr, None)
        if isinstance(mod, nn.Linear):
            setattr(parent, attr, LoRALinear(mod, rank=rank, alpha=alpha, quant=quant))

    wrap_attr(model, "in_proj")
    wrap_attr(model, "action_head")
    wrap_attr(model, "adv_head")
    wrap_attr(model, "cert_head")
    wrap_attr(model, "mem_recon_head")
    for blk_name in ("cell", "macro_cell"):
        blk = getattr(model, blk_name, None)
        if blk is not None:
            wrap_attr(blk, "fc1")
            wrap_attr(blk, "fc2")
    if getattr(model, "ffn_blocks", None) is not None:
        for blk in model.ffn_blocks:
            wrap_attr(blk, "fc1")
            wrap_attr(blk, "fc2")
    if getattr(model, "ep_mem_gate", None) is not None:
        wrap_attr(model, "ep_mem_gate")

    return [p for p in model.parameters() if p.requires_grad]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k}


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    cur = model.state_dict()
    for k, v in state.items():
        if k not in cur:
            raise KeyError(f"Adapter key missing from model: {k}")
        cur[k].copy_(v)


def _format_step_prompt(world: dict, env: PgBonsai06Env, history: list[str]) -> str:
    obs = env.obs_vector()
    last_act = ACTIONS[int(max(range(N_ACTIONS), key=lambda i: obs[i]))]
    last_out = OUTCOMES[int(max(range(len(OUTCOMES)), key=lambda i: obs[N_ACTIONS + i]))]
    return json.dumps({
        "step": env.s.step,
        "ext_used": env.s.ext_used,
        "ext_budget": world["ext_budget"],
        "comp_used": env.s.comp_used,
        "catalog_size": world["catalog_size"],
        "level": world["level"],
        "last_action": last_act,
        "last_outcome": last_out,
        "history": history[-6:],
    }, separators=(",", ":"))


def export_gym_and_gdk_datasets(
    out_dir: Path,
    gdk_ledger_path: Path | None = None,
    n_train: int = 192,
    n_dev: int = 48,
    tokenize_check: bool = True,
) -> dict:
    """Export train/dev-only SFT and DPO datasets from PG06 gym + GDK ledger (quarantining test/confirm/ood)."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sys_msg = f"PG-BONSAI-06 epistemic controller. Choose next JSON action from: {', '.join(ACTIONS)}."

    tok = None
    if tokenize_check:
        tok_path = Path(os.environ.get("PG06_QWEN35_TOK", str(Path.home() / "models" / "Qwen3.5-4B" / "tokenizer.json"))).expanduser()
        if tok_path.exists():
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(tok_path))

    sft_rows = {"train": [], "dev": []}
    dpo_rows = {"train": [], "dev": []}
    quarantined_gdk = 0
    admitted_gdk = 0

    for split, count in (("train", n_train), ("dev", n_dev)):
        for i in range(count):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            hist: list[str] = []
            while not env.s.done:
                prompt_str = _format_step_prompt(w, env, hist)
                opt = exact_oracle_action(env)
                chosen_str = json.dumps({"action": ACTIONS[opt]}, separators=(",", ":"))
                # Negative / rejected action: premature commit or wrong channel
                bad_act = ACTIONS.index("final_commit") if opt != ACTIONS.index("final_commit") else ACTIONS.index("abstain")
                rejected_str = json.dumps({"action": ACTIONS[bad_act]}, separators=(",", ":"))

                row_id = f"{w['root_id']}_t{env.s.step}"
                msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt_str}]
                sft_rows[split].append({
                    "id": row_id,
                    "root_id": w["root_id"],
                    "group_id": w["group_id"],
                    "split": split,
                    "source": "pg06_gym",
                    "obs": env.obs_vector(),
                    "opt_action": opt,
                    "step": env.s.step,
                    "messages": msgs,
                    "target": chosen_str,
                })
                dpo_rows[split].append({
                    "id": f"dpo_{row_id}",
                    "root_id": w["root_id"],
                    "group_id": w["group_id"],
                    "split": split,
                    "source": "pg06_gym",
                    "obs": env.obs_vector(),
                    "chosen_action": opt,
                    "rejected_action": bad_act,
                    "step": env.s.step,
                    "prompt": msgs,
                    "chosen": chosen_str,
                    "rejected": rejected_str,
                })
                _, rew, _ = env.step(opt)
                hist.append(f"t{env.s.step}:{ACTIONS[opt]}->{rew:.2f}")

    # Also ingest train/dev-only GDK ledger sessions, strictly quarantining test_locked/confirm_sealed/ood
    if gdk_ledger_path and gdk_ledger_path.exists():
        ledger = json.loads(gdk_ledger_path.read_text(encoding="utf-8"))
        for entry in ledger:
            rec = entry.get("receipt", {})
            sp = entry.get("split") or rec.get("split") or ""
            if not sp:
                rid = str(rec.get("root_id", ""))
                sp = rid.split("-")[0] if "-" in rid else ""
            if sp not in ALLOWED_TRAIN_SPLITS or sp in QUARANTINED_SPLITS:
                quarantined_gdk += 1
                continue
            if not rec.get("accepted"):
                continue
            admitted_gdk += 1
            for st in entry.get("tape", []):
                msgs = [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": json.dumps({"root_id": rec["root_id"], "step": st["step"], "source": "pg06_gdk"}, separators=(",", ":"))},
                ]
                act_name = st.get("executed_action") or st.get("raw_action")
                if act_name not in ACTIONS:
                    continue
                act_id = ACTIONS.index(act_name)
                bad_id = ACTIONS.index("final_commit") if act_id != ACTIONS.index("final_commit") else ACTIONS.index("abstain")
                sft_rows[sp].append({
                    "id": f"gdk_{rec['root_id']}_t{st['step']}",
                    "root_id": rec["root_id"],
                    "group_id": rec.get("group_id", rec["root_id"]),
                    "split": sp,
                    "source": "pg06_gdk",
                    "obs": st.get("obs"),
                    "opt_action": act_id,
                    "step": st["step"],
                    "messages": msgs,
                    "target": json.dumps({"action": act_name}, separators=(",", ":")),
                })
                if st.get("obs") is not None:
                    dpo_rows[sp].append({
                        "id": f"gdk_dpo_{rec['root_id']}_t{st['step']}",
                        "root_id": rec["root_id"],
                        "group_id": rec.get("group_id", rec["root_id"]),
                        "split": sp,
                        "source": "pg06_gdk",
                        "obs": st["obs"],
                        "chosen_action": act_id,
                        "rejected_action": bad_id,
                        "step": st["step"],
                        "prompt": msgs,
                        "chosen": json.dumps({"action": act_name}, separators=(",", ":")),
                        "rejected": json.dumps({"action": ACTIONS[bad_id]}, separators=(",", ":")),
                    })

    # Write canary.py-compatible JSONL (messages + target) and controller JSONL
    tok_stats = {}
    for sp in ("train", "dev"):
        p_bonsai = out_dir / f"bonsai_sft_{sp}.jsonl"
        p_ctrl = out_dir / f"controller_sft_{sp}.jsonl"
        p_dpo = out_dir / f"bonsai_dpo_{sp}.jsonl"
        n_tok = 0
        with p_bonsai.open("w", encoding="utf-8") as fb, p_ctrl.open("w", encoding="utf-8") as fc:
            for r in sft_rows[sp]:
                b_row = {"id": r["id"], "root_id": r["root_id"], "split": sp, "source": r["source"], "messages": r["messages"], "target": r["target"]}
                fb.write(json.dumps(b_row) + "\n")
                if r.get("obs") is not None:
                    fc.write(json.dumps(r) + "\n")
                if tok is not None:
                    txt = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in r["messages"]) + r["target"]
                    n_tok += len(tok.encode(txt, add_special_tokens=False).ids)
        with p_dpo.open("w", encoding="utf-8") as fd:
            for r in dpo_rows[sp]:
                fd.write(json.dumps(r) + "\n")
        tok_stats[sp] = {"sft_rows": len(sft_rows[sp]), "dpo_rows": len(dpo_rows[sp]), "qwen35_tokens": n_tok}

    # Write ready-to-run adapter-bits canary.py config for Ternary Bonsai 2 2B (portable paths)
    bonsai_cfg = {
        "name": "pg06_onebit_b2_2b",
        "description": "1-bit (binary_ste) rank-8 LoRA on Ternary Bonsai 2 2B trained on PG06 gym + GDK SFT traces.",
        "gguf": "~/models/ternary-bonsai-2-2b/Ternary-Bonsai-2-2B-PTQ1_0.gguf",
        "tokenizer": "~/models/Qwen3.5-4B/tokenizer.json",
        "train": _portable_path(out_dir / "bonsai_sft_train.jsonl"),
        "val": _portable_path(out_dir / "bonsai_sft_dev.jsonl"),
        "n_val": len(sft_rows["dev"]),
        "max_len": 2048,
        "out_dir": _portable_path(out_dir / "bonsai_2b_adapter"),
        "seed": 0,
        "rank": 8,
        "alpha": 16,
        "adapter_quant": "binary_ste",
        "targets": ["attn_qkv", "attn_gate", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"],
        "lr": 0.0005,
        "warmup_steps": 5,
        "min_lr_frac": 0.1,
        "weight_decay": 0.0,
        "clip": 1.0,
        "microbatch": 1,
        "grad_accum": 8,
        "steps": 60,
        "eval_every": 20,
        "eval_batch": 1,
        "ckpt_every": 20,
        "cuda_memory_fraction": 0.90,
        "loss_chunk": 64,
        "cap_watch_w": 60,
    }
    (out_dir / "pg06_bonsai2b_lora_cfg.json").write_text(json.dumps(bonsai_cfg, indent=2) + "\n", encoding="utf-8")

    summary = {
        "admitted_gdk_sessions": admitted_gdk,
        "quarantined_gdk_sessions": quarantined_gdk,
        "splits": tok_stats,
        "bonsai_config": _portable_path(out_dir / "pg06_bonsai2b_lora_cfg.json"),
    }
    (out_dir / "export_manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _load_controller(ckpt_path: Path) -> Pg06Controller:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    in_w = sd["in_proj.weight"]
    det_d, in_dim = int(in_w.shape[0]), int(in_w.shape[1])
    det_clocks = (in_dim == 28)
    det_hier = any(k.startswith("macro_cell.") for k in sd)
    det_ep = any(k.startswith("ep_mem_gate.") for k in sd)
    det_ffn = any(k.startswith("ffn_blocks.") for k in sd)
    m = Pg06Controller(d=det_d, loops=4, persistent=True, use_ldt=True, hierarchical=det_hier, use_clocks=det_clocks, use_episodic_mem=det_ep, matched_ffn=det_ffn)
    m.load_state_dict(sd)
    return m


def eval_controller_split(model: Pg06Controller, split: str, n_worlds: int = 64) -> dict:
    if torch is None:
        raise RuntimeError("torch is required for neural controller evaluation")
    model.eval()
    acc = fa = ext = 0
    with torch.no_grad():
        for i in range(n_worlds):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            h, hm, em = model.init_state(1)
            while not env.s.done:
                out = model.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                env.step(int(out["action_logits"].argmax(dim=-1).item()))
            acc += int(env.s.accepted)
            fa += int(env.s.false_auth)
            ext += env.s.ext_used
    return {
        "n": n_worlds,
        "accepted": acc,
        "success_rate": round(acc / n_worlds, 4),
        "false_auth": fa,
        "ext_cost_per_accept": round(ext / acc, 2) if acc else None,
    }


def train_controller_adapter(
    base_ckpt: Path,
    data_dir: Path,
    out_dir: Path,
    rank: int = 4,
    alpha: float = 8.0,
    quant: str = "binary_ste",
    sft_epochs: int = 4,
    dpo_epochs: int = 2,
    beta: float = 0.1,
    lr: float = 1e-3,
    n_eval: int = 64,
) -> dict:
    """Attach LoRA/1-bit adapter to frozen Pg06Controller, verify zero-init parity, train SFT+DPO, verify reload parity."""
    out_dir = out_dir.resolve()
    base_ckpt = base_ckpt.resolve()
    data_dir = data_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_model = _load_controller(base_ckpt)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    model = _load_controller(base_ckpt)
    base_eval_test = eval_controller_split(model, "test_locked", n_eval)
    base_eval_ood = eval_controller_split(model, "transfer_ood", n_eval)

    trainable = attach_controller_lora(model, rank=rank, alpha=alpha, quant=quant)
    zero_eval_test = eval_controller_split(model, "test_locked", n_eval)
    assert zero_eval_test["accepted"] == base_eval_test["accepted"], "Zero-init LoRA changed base predictions!"

    # Group step rows into sequential trajectories by root_id
    sft_rows = [json.loads(l) for l in (data_dir / "controller_sft_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_root: dict[str, list[dict]] = {}
    for r in sft_rows:
        by_root.setdefault(r["root_id"], []).append(r)
    trajs = list(by_root.values())

    dpo_rows = [json.loads(l) for l in (data_dir / "bonsai_dpo_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip() and json.loads(l).get("obs") is not None]
    dpo_by_root: dict[str, list[dict]] = {}
    for r in dpo_rows:
        dpo_by_root.setdefault(r["root_id"], []).append(r)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    sft_losses = []
    model.train()
    for _ in range(sft_epochs):
        tot = 0.0
        for tr in trajs:
            h, hm, em = model.init_state(1)
            loss = torch.tensor(0.0)
            for st in tr:
                out = model.step_forward(torch.tensor([st["obs"]], dtype=torch.float32), h, hm, em, ext_step=st["step"])
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                loss = loss + F.cross_entropy(out["action_logits"], torch.tensor([st["opt_action"]]))
            loss = loss / max(1, len(tr))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            tot += float(loss.item())
        sft_losses.append(round(tot / max(1, len(trajs)), 4))

    sft_eval_test = eval_controller_split(model, "test_locked", n_eval)

    # SFT-anchored DPO (RPO) refinement with frozen post-SFT reference policy
    attach_controller_lora(ref_model, rank=rank, alpha=alpha, quant=quant)
    load_lora_state_dict(ref_model, lora_state_dict(model))
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad = False

    dpo_losses = []
    dpo_opt = torch.optim.AdamW(trainable, lr=lr * 0.1)
    for _ in range(dpo_epochs):
        tot = 0.0
        n_pairs = 0
        model.train()
        for rid, group in dpo_by_root.items():
            h, hm, em = model.init_state(1)
            hr, hmr, emr = ref_model.init_state(1)
            loss = torch.tensor(0.0)
            for st in group:
                obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                out = model.step_forward(obs_t, h, hm, em, ext_step=st["step"])
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                with torch.no_grad():
                    outr = ref_model.step_forward(obs_t, hr, hmr, emr, ext_step=st["step"])
                    hr, hmr, emr = outr["h"], outr["h_macro"], outr["ep_mem"]
                lp = F.log_softmax(out["action_logits"], dim=-1)
                lr_ref = F.log_softmax(outr["action_logits"], dim=-1)
                pi_diff = lp[0, st["chosen_action"]] - lp[0, st["rejected_action"]]
                ref_diff = lr_ref[0, st["chosen_action"]] - lr_ref[0, st["rejected_action"]]
                dpo_term = -F.logsigmoid(beta * (pi_diff - ref_diff))
                sft_anchor = -lp[0, st["chosen_action"]]
                loss = loss + dpo_term + 0.5 * sft_anchor
                n_pairs += 1
            if len(group) > 0:
                loss = loss / len(group)
                dpo_opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                dpo_opt.step()
                tot += float(loss.item())
        dpo_losses.append(round(tot / max(1, len(dpo_by_root)), 4))

    final_eval_test = eval_controller_split(model, "test_locked", n_eval)
    final_eval_ood = eval_controller_split(model, "transfer_ood", n_eval)
    final_eval_conf = eval_controller_split(model, "confirm_sealed", n_eval)

    adapter_path = out_dir / f"{base_ckpt.stem}_lora_{quant}.pt"
    sd = lora_state_dict(model)
    torch.save(sd, adapter_path)
    adapter_sha = hashlib.sha256(adapter_path.read_bytes()).hexdigest()

    # Reload parity verification on fresh instance
    reloaded = _load_controller(base_ckpt)
    attach_controller_lora(reloaded, rank=rank, alpha=alpha, quant=quant)
    load_lora_state_dict(reloaded, torch.load(adapter_path, map_location="cpu", weights_only=True))
    reload_eval_test = eval_controller_split(reloaded, "test_locked", n_eval)

    adapter_rel = _portable_path(adapter_path)

    receipt = {
        "base_checkpoint": base_ckpt.name,
        "adapter_path": adapter_rel,
        "adapter_sha256": adapter_sha,
        "adapter_params": sum(p.numel() for p in trainable),
        "rank": rank,
        "alpha": alpha,
        "quant": quant,
        "wall_s": round(time.perf_counter() - t0, 2),
        "sft_losses": sft_losses,
        "dpo_losses": dpo_losses,
        "zero_init_parity": zero_eval_test["accepted"] == base_eval_test["accepted"],
        "reload_parity": reload_eval_test["accepted"] == final_eval_test["accepted"],
        "evals": {
            "base_test_locked": base_eval_test,
            "base_transfer_ood": base_eval_ood,
            "after_sft_test_locked": sft_eval_test,
            "final_test_locked": final_eval_test,
            "final_transfer_ood": final_eval_ood,
            "final_confirm_sealed": final_eval_conf,
        },
    }
    (out_dir / "adapter_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def check_gpu_power_ready() -> tuple[bool, float | None]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=enforced.power.limit", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
        w = float(out[0])
        return w >= 40.0, w
    except Exception:
        return False, None


def main() -> int:
    ap = argparse.ArgumentParser(description="Train adapters from PG06 gym and GDK ledger")
    ap.add_argument("--checkpoint", type=Path, default=PG06_DIR / "runs" / "pg06_campaign" / "checkpoints" / "persistent_trm_ldt_mem_d48.pt")
    ap.add_argument("--gdk-ledger", type=Path, default=PG06_DIR / "runs" / "gdk_state" / "ledger.json")
    ap.add_argument("--data-dir", type=Path, default=PG06_DIR / "runs" / "adapter_data")
    ap.add_argument("--out-dir", type=Path, default=PG06_DIR / "runs" / "adapter_training")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--quant", choices=("fp", "binary_ste"), default="binary_ste")
    ap.add_argument("--train-bonsai", action="store_true")
    args = ap.parse_args()

    exp = export_gym_and_gdk_datasets(args.data_dir, args.gdk_ledger)
    print("EXPORT:", json.dumps(exp), flush=True)
    receipt = train_controller_adapter(args.checkpoint, args.data_dir, args.out_dir, rank=args.rank, alpha=float(args.rank * 2), quant=args.quant)
    print("CONTROLLER_ADAPTER:", json.dumps(receipt, indent=2), flush=True)

    if args.train_bonsai:
        ok_pwr, w = check_gpu_power_ready()
        if not ok_pwr:
            print(json.dumps({"bonsai_adapter_status": "BLOCKED_GPU_POWER_CAP", "enforced_power_w": w, "config": exp["bonsai_config"]}), flush=True)
        else:
            bluebeam_py = Path(os.environ.get("PG06_BLUEBEAM_PY", str(Path.home() / ".venvs" / "bluebeam" / "Scripts" / "python.exe"))).expanduser()
            canary = Path(os.environ.get("PG06_BONSAI_CANARY", str(REPO_ROOT.parent / "adapter-bits" / "experiments" / "bonsai-gym" / "scripts" / "canary.py"))).expanduser()
            cfg_path = args.data_dir.resolve() / "pg06_bonsai2b_lora_cfg.json"
            cfg_resolved = json.loads(cfg_path.read_text(encoding="utf-8"))
            for k in ("gguf", "tokenizer"):
                cfg_resolved[k] = str(Path(cfg_resolved[k]).expanduser())
            for k in ("train", "val", "out_dir"):
                p = Path(cfg_resolved[k])
                cfg_resolved[k] = str(p if p.is_absolute() else (REPO_ROOT / p).resolve())
            runtime_cfg = args.out_dir.resolve() / "pg06_bonsai2b_lora_runtime_cfg.json"
            runtime_cfg.write_text(json.dumps(cfg_resolved, indent=2) + "\n", encoding="utf-8")
            subprocess.run([str(bluebeam_py), "-u", str(canary), "--config", str(runtime_cfg)], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
