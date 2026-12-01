"""PG-BONSAI-05: Persistent TRM/LDT training, BPD causal interventions, SelfModel,
joint resource router, and paired confirmation evaluation (CPU-only, 4 threads, <=3 GiB RSS).
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn.functional as F

torch.set_num_threads(4)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gym import ACTIONS, N_ACTIONS, PgBonsai05Env, bellman_action_values, exact_planner_action, rollout_episode, split_root
from models import PersistentTRMController, SelfModel


def peak_rss_mib() -> float:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        pass
    return 0.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(
        sum(a[j] - b[j] for j in (rng.randrange(n) for _ in range(n))) / n
        for _ in range(n_boot)
    )
    return [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot)], 4)]


def collect_trajectories(split: str, n_worlds: int, eps: float = 0.25, seed: int = 7) -> list[list[dict]]:
    rng = random.Random(seed)
    episodes = []
    for i in range(n_worlds):
        w = split_root(split, i)
        env = PgBonsai05Env(w)
        ep_steps = []
        while not env.s.done:
            obs = env.obs_vector()
            opt = exact_planner_action(env)
            adv = bellman_action_values(env)
            mem_tgt = [
                1.0 if env.s.discovered else 0.0,
                1.0 if env.s.has_evidence else 0.0,
                1.0 if env.s.conflict_active else 0.0,
                1.0 if env.s.obligations_verified else 0.0,
            ]
            cert_tgt = 1.0 if (env.s.cache_checked and not w["cache_valid"]) else 0.0
            stop_tgt = 1.0 if opt in (ACTIONS.index("final_commit"), ACTIONS.index("abstain")) else 0.0
            oblig_tgt = 1 if w["correlated_ob"] else (2 if w["has_poison"] else 0)
            act = rng.randrange(N_ACTIONS) if rng.random() < eps else opt
            ep_steps.append({
                "obs": obs, "opt": opt, "adv": adv, "mem": mem_tgt,
                "cert": cert_tgt, "stop": stop_tgt, "oblig": oblig_tgt, "act": act,
                "family": w["family"], "root_id": w["root_id"],
            })
            env.step(act)
        episodes.append(ep_steps)
    return episodes


def train_model(cfg: dict, train_eps: list[list[dict]], epochs: int = 8, lr: float = 1e-3) -> tuple[PersistentTRMController, dict]:
    torch.manual_seed(cfg.get("seed", 7))
    model = PersistentTRMController(**cfg["kwargs"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    losses = []
    for ep in range(epochs):
        total_loss = 0.0
        n_ep = 0
        for traj in train_eps:
            h, h_macro = model.init_state(1)
            loss = torch.tensor(0.0)
            for st in traj:
                obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                out = model.step_forward(obs_t, h, h_macro)
                h, h_macro = out["h"], out["h_macro"]

                ce = F.cross_entropy(out["action_logits"], torch.tensor([st["opt"]]))
                adv_loss = F.mse_loss(out["adv_pred"], torch.tensor([st["adv"]], dtype=torch.float32))
                stop_loss = F.binary_cross_entropy_with_logits(out["stop_logit"], torch.tensor([[st["stop"]]]))
                cert_loss = F.binary_cross_entropy_with_logits(out["cert_logit"], torch.tensor([[st["cert"]]]))
                mem_loss = F.binary_cross_entropy_with_logits(out["mem_logits"], torch.tensor([st["mem"]]))
                oblig_loss = F.cross_entropy(out["oblig_logits"], torch.tensor([st["oblig"]]))
                loss = loss + ce + 0.25 * adv_loss + 0.2 * stop_loss + 0.2 * cert_loss + 0.2 * mem_loss + 0.1 * oblig_loss

            loss = loss / max(1, len(traj))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item())
            n_ep += 1
        losses.append(round(total_loss / max(1, n_ep), 4))
    wall_s = round(time.perf_counter() - t0, 2)
    params = sum(p.numel() for p in model.parameters())
    return model, {"wall_s": wall_s, "params": params, "losses": losses, "rss_mib": peak_rss_mib()}


@torch.no_grad()
def eval_model(model: PersistentTRMController, split: str, n_worlds: int, intervention: str | None = None) -> tuple[dict, list[dict]]:
    model.eval()
    rows = []
    total_passes = 0
    total_steps = 0
    for i in range(n_worlds):
        w = split_root(split, i)
        env = PgBonsai05Env(w)
        h, h_macro = model.init_state(1)
        donor_h = torch.randn_like(h) * 0.5
        while not env.s.done:
            if intervention == "swap_h" and env.s.step == 2:
                h = donor_h.clone()
            elif intervention == "reset_mid_h" and env.s.step == 2:
                h = torch.zeros_like(h)
            elif intervention == "matched_sham_h":
                norm = h.norm()
                h = torch.randn_like(h)
                if h.norm() > 0:
                    h = h * (norm / h.norm())
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            k_ov = 1 if intervention == "truncate_k1" else None
            out = model.step_forward(obs_t, h, h_macro, k_override=k_ov)
            h, h_macro = out["h"], out["h_macro"]
            total_passes += int(out["passes_used"].item())
            total_steps += 1
            if model.use_ldt:
                prop = float(torch.sigmoid(out["cert_logit"]).item()) > 0.5
                env.certify_ldt_proposal(prop)
            act = int(out["action_logits"].argmax(dim=-1).item())
            env.step(act)
        s = env.s
        rows.append({
            "root_id": w["root_id"], "family": w["family"], "accepted": s.accepted,
            "false_auth": s.false_auth, "abstained": s.abstained,
            "ext_used": s.ext_used, "comp_used": s.comp_used, "steps": s.step,
            "ldt_certified": s.ldt_certified, "ldt_rejected": s.ldt_rejected,
        })
    n = len(rows)
    acc = sum(r["accepted"] for r in rows)
    fa = sum(r["false_auth"] for r in rows)
    unk_rows = [r for r in rows if r["family"] == "unknown"]
    unk_cov = sum(r["abstained"] for r in unk_rows) / len(unk_rows) if unk_rows else 0.0
    ext_tot = sum(r["ext_used"] for r in rows)
    summary = {
        "n": n,
        "accepted": acc,
        "success_rate": round(acc / n, 4),
        "wilson_95": wilson_ci(acc, n),
        "false_auth": fa,
        "false_auth_rate": round(fa / n, 4),
        "abstain_cov_unknown": round(unk_cov, 4),
        "mean_ext": round(ext_tot / n, 2),
        "cost_per_accept": round(ext_tot / acc, 2) if acc else None,
        "mean_passes_per_step": round(total_passes / max(1, total_steps), 2),
    }
    return summary, rows


def train_and_eval_self_model(controller: PersistentTRMController, train_eps: list[list[dict]], test_split: str, n_test: int) -> dict:
    sm = SelfModel(controller.d)
    opt = torch.optim.AdamW(sm.parameters(), lr=1e-3)
    controller.eval()
    for _ in range(5):
        for traj in train_eps[:120]:
            h, h_macro = controller.init_state(1)
            for idx, st in enumerate(traj):
                obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                with torch.no_grad():
                    out1 = controller.step_forward(obs_t, h, h_macro, k_override=1)
                    out4 = controller.step_forward(obs_t, h, h_macro, k_override=4)
                    h, h_macro = out4["h"], out4["h_macro"]
                    p1 = F.softmax(out1["action_logits"], dim=-1)[0, st["opt"]].item()
                    p4 = F.softmax(out4["action_logits"], dim=-1)[0, st["opt"]].item()
                deficit = max(0.0, 1.0 - idx / max(1, len(traj)))
                repair = 1.0 if st["obs"][11] > 0.5 else 0.0
                marg = max(-1.0, min(1.0, p4 - p1))
                tgt = torch.tensor([[deficit, repair, marg]], dtype=torch.float32)
                pred = sm(h, obs_t)
                loss = F.mse_loss(pred, tgt)
                opt.zero_grad()
                loss.backward()
                opt.step()

    # Evaluate SelfModel calibration on test_locked
    sm.eval()
    errs = []
    with torch.no_grad():
        for i in range(n_test):
            w = split_root(test_split, i)
            env = PgBonsai05Env(w)
            h, h_macro = controller.init_state(1)
            while not env.s.done:
                obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
                out = controller.step_forward(obs_t, h, h_macro)
                h, h_macro = out["h"], out["h_macro"]
                pred = sm(h, obs_t)
                errs.append(float(abs(pred[0, 1].item() - (1.0 if env.s.conflict_active else 0.0))))
                env.step(int(out["action_logits"].argmax(dim=-1).item()))
    return {"self_model_repairability_mae": round(sum(errs) / max(1, len(errs)), 4)}


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "runs" / "pg05_campaign"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Seal fresh confirmation roots BEFORE fitting
    sealed_manifest = [split_root("confirm_sealed", i)["root_id"] for i in range(80)]
    sealed_sha = hashlib.sha256(json.dumps(sealed_manifest).encode("utf-8")).hexdigest()

    train_eps = collect_trajectories("train", 240, eps=0.25, seed=7)

    # Export fresh train-only procedural dataset with verified decisions & accounting
    corpus_path = out_dir / "pg05_train_corpus.jsonl"
    with corpus_path.open("w", encoding="utf-8") as f:
        for traj in train_eps:
            for st in traj:
                f.write(json.dumps({
                    "root_id": st["root_id"],
                    "family": st["family"],
                    "split": "train",
                    "action": ACTIONS[st["opt"]],
                    "bellman_values": st["adv"],
                }) + "\n")

    configs = [
        {"name": "reset_trm_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": False, "use_ldt": False}},
        {"name": "persistent_trm_k1_d48", "kwargs": {"d": 48, "loops": 1, "persistent": True, "use_ldt": False}},
        {"name": "persistent_trm_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "use_ldt": False}},
        {"name": "persistent_trm_k8_d48", "kwargs": {"d": 48, "loops": 8, "persistent": True, "use_ldt": False}},
        {"name": "persistent_trm_adaptive_d48", "kwargs": {"d": 48, "loops": 8, "persistent": True, "adaptive": True}},
        {"name": "persistent_trm_ldt_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "use_ldt": True}},
        {"name": "persistent_trm_ldt_d96", "kwargs": {"d": 96, "loops": 4, "persistent": True, "use_ldt": True}},
        {"name": "hierarchical_trm_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "hierarchical": True, "use_ldt": True}},
        {"name": "matched_ffn_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "matched_ffn": True}},
    ]

    results = {
        "device": "cpu",
        "threads": 4,
        "rss_cap_gib": 3.0,
        "sealed_confirm_sha256": sealed_sha,
        "models": {},
        "interventions": {},
        "checkpoints": {},
    }

    # Exact planner reference on test_locked (n=80) & confirm_sealed (n=80)
    ref_test = [rollout_episode(split_root("test_locked", i), exact_planner_action) for i in range(80)]
    ref_conf = [rollout_episode(split_root("confirm_sealed", i), exact_planner_action) for i in range(80)]
    results["models"]["exact_planner"] = {
        "test_locked": {"n": 80, "accepted": sum(r["accepted"] for r in ref_test), "success_rate": round(sum(r["accepted"] for r in ref_test) / 80, 4), "false_auth": 0},
        "confirm_sealed": {"n": 80, "accepted": sum(r["accepted"] for r in ref_conf), "success_rate": round(sum(r["accepted"] for r in ref_conf) / 80, 4), "false_auth": 0},
    }

    trained_models: dict[str, PersistentTRMController] = {}
    per_root_test: dict[str, list[float]] = {}
    for cfg in configs:
        name = cfg["name"]
        m, train_meta = train_model(cfg, train_eps, epochs=8, lr=1e-3)
        trained_models[name] = m
        dev_sum, _ = eval_model(m, "dev", 40)
        test_sum, test_rows = eval_model(m, "test_locked", 80)
        conf_sum, _ = eval_model(m, "confirm_sealed", 80)
        per_root_test[name] = [1.0 if r["accepted"] else 0.0 for r in test_rows]

        ckpt_path = ckpt_dir / f"{name}.pt"
        torch.save(m.state_dict(), ckpt_path)
        ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        results["checkpoints"][name] = {"bytes": ckpt_path.stat().st_size, "sha256": ckpt_sha}
        results["models"][name] = {"train": train_meta, "dev": dev_sum, "test_locked": test_sum, "confirm_sealed": conf_sum}
        print(f"[{name}] test={test_sum['accepted']}/80 ({test_sum['success_rate']:.3f}) conf={conf_sum['accepted']}/80 rss={train_meta['rss_mib']} MiB", flush=True)

    # Paired bootstrap vs reset_trm_k4_d48
    base_vec = per_root_test["reset_trm_k4_d48"]
    for name, vec in per_root_test.items():
        if name != "reset_trm_k4_d48":
            results["models"][name]["paired_diff_vs_reset_95ci"] = paired_bootstrap_diff(vec, base_vec)

    # Stage 6: BPD causal interventions + SelfModel on persistent_trm_ldt_d48
    target = trained_models["persistent_trm_ldt_d48"]
    for iv in ("swap_h", "truncate_k1", "reset_mid_h", "matched_sham_h"):
        iv_sum, _ = eval_model(target, "test_locked", 80, intervention=iv)
        results["interventions"][iv] = iv_sum
        print(f"[intervention:{iv}] test={iv_sum['accepted']}/80 ({iv_sum['success_rate']:.3f})", flush=True)

    results["self_model"] = train_and_eval_self_model(target, train_eps, "test_locked", 80)
    results["peak_rss_mib"] = peak_rss_mib()
    assert results["peak_rss_mib"] < 3072.0, f"RSS exceeded 3 GiB cap: {results['peak_rss_mib']}"

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Peak RSS MiB:", results["peak_rss_mib"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
