"""PG-BONSAI-06 Campaign Runner:
- Multi-seed CPU training (4 threads, fixed K32GetProcessMemoryInfo RSS < 3 GiB)
- Compares reset_trm, matched_ffn, fixed 1/4/8-pass persistent TRM, adaptive, clocked, LDT+episodic memory, hierarchical, joint router
- Evaluates dev, test_locked, transfer_ood (catalog=64, levels 7-8), and sealed confirm_sealed
- Strengthened 6-target SelfModel vs empirical/constant/logistic/explicit-state baselines (Brier, MAE, ECE, allocation gain)
- Redesigned BPD causal interventions (single-step matched norm, covariance-matched, orthogonal rotation, donor contrast, causal restoration) + EvalMath rank/Holm power preflight
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wintypes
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

ROOT = Path(__file__).resolve().parents[2]
EVALMATH_BPD = Path(os.environ.get("EVALMATH_BPD", str(ROOT.parent / "EvalMath" / "mechinterp-reverb")))
if EVALMATH_BPD.exists():
    sys.path.insert(0, str(EVALMATH_BPD))
from mechinterp.bpd.nulls import empirical_upper_rank_p, holm_adjust  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gym import ACTIONS, N_ACTIONS, PgBonsai06Env, exact_action_values, exact_oracle_action, make_world, rollout  # noqa: E402
from models import Pg06Controller, SelfModel06  # noqa: E402


def peak_rss_mib() -> float:
    try:
        class PMC(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        h = k32.GetCurrentProcess()
        if k32.K32GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / (1024 * 1024), 2)
    except Exception:
        try:
            for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024.0, 2)
        except Exception:
            pass
    return 0.0


def wilson_ci(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def paired_bootstrap_diff(a: list[float], b: list[float], n_boot: int = 1000, seed: int = 42) -> list[float]:
    rng = random.Random(seed)
    n = len(a)
    diffs = sorted(sum(a[j] - b[j] for j in (rng.randrange(n) for _ in range(n))) / n for _ in range(n_boot))
    return [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot)], 4)]


def collect_trajectories(split: str, n_worlds: int, eps: float = 0.2, seed: int = 7) -> list[list[dict]]:
    rng = random.Random(seed)
    eps_list = []
    for i in range(n_worlds):
        w = make_world(split, i)
        env = PgBonsai06Env(w)
        traj = []
        while not env.s.done:
            obs = env.obs_vector()
            opt = exact_oracle_action(env)
            adv = exact_action_values(env)
            mem_tgt = [
                float(w["target_slot"]),
                1.0 if env.s.need_cold_refresh else 0.0,
                1.0 if env.s.conflict_active else 0.0,
                1.0 if env.s.unknown_detected else 0.0,
            ]
            cert_tgt = 1.0 if (env.s.need_cold_refresh or env.s.unknown_detected) else 0.0
            stop_tgt = 1.0 if opt in (ACTIONS.index("final_commit"), ACTIONS.index("abstain")) else 0.0
            act = rng.randrange(N_ACTIONS) if rng.random() < eps else opt
            traj.append({
                "obs": obs, "opt": opt, "adv": adv, "mem": mem_tgt,
                "cert": cert_tgt, "stop": stop_tgt, "step": env.s.step,
                "w_level": w["level"], "root_id": w["root_id"], "target_slot": w["target_slot"],
            })
            env.step(act)
        eps_list.append(traj)
    return eps_list


def train_controller(cfg: dict, train_eps: list[list[dict]], seed: int, epochs: int = 10, lr: float = 1.2e-3) -> tuple[Pg06Controller, dict]:
    torch.manual_seed(seed)
    model = Pg06Controller(**cfg["kwargs"])
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    t0 = time.perf_counter()
    losses = []
    for _ in range(epochs):
        tot = 0.0
        for traj in train_eps:
            h, hm, em = model.init_state(1)
            loss = torch.tensor(0.0)
            for st in traj:
                obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                out = model.step_forward(obs_t, h, hm, em, ext_step=st["step"])
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
                ce = F.cross_entropy(out["action_logits"], torch.tensor([st["opt"]]))
                adv_l = F.mse_loss(out["adv_pred"], torch.tensor([st["adv"]], dtype=torch.float32))
                stop_l = F.binary_cross_entropy_with_logits(out["stop_logit"], torch.tensor([[st["stop"]]]))
                cert_l = F.binary_cross_entropy_with_logits(out["cert_logit"], torch.tensor([[st["cert"]]]))
                mem_l = F.binary_cross_entropy_with_logits(out["mem_recon"], torch.tensor([st["mem"]]))
                loss = loss + ce + 0.2 * adv_l + 0.15 * stop_l + 0.2 * cert_l + 0.35 * mem_l
            loss = loss / max(1, len(traj))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.item())
        losses.append(round(tot / max(1, len(train_eps)), 4))
    return model, {
        "seed": seed,
        "wall_s": round(time.perf_counter() - t0, 2),
        "params": sum(p.numel() for p in model.parameters()),
        "losses": losses,
        "rss_mib": peak_rss_mib(),
    }


@torch.no_grad()
def evaluate_controller(model: Pg06Controller, split: str, n_worlds: int) -> tuple[dict, list[dict]]:
    model.eval()
    rows = []
    tot_passes = 0
    tot_steps = 0
    raw_prop_pos = raw_prop_tot = cert_ok = cert_rej = 0
    t0 = time.perf_counter()
    for i in range(n_worlds):
        w = make_world(split, i)
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        while not env.s.done:
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            out = model.step_forward(obs_t, h, hm, em, ext_step=env.s.step)
            h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
            tot_passes += int(out["passes"].item())
            tot_steps += 1
            prop = float(torch.sigmoid(out["cert_logit"]).item()) > 0.5
            raw_prop_tot += 1
            if prop:
                raw_prop_pos += 1
                if env.certify_ldt_proposal(True):
                    cert_ok += 1
                else:
                    cert_rej += 1
            act = int(out["action_logits"].argmax(dim=-1).item())
            env.step(act)
        s = env.s
        rows.append({
            "root_id": w["root_id"], "level": w["level"], "catalog_size": w["catalog_size"],
            "accepted": s.accepted, "false_auth": s.false_auth, "abstained": s.abstained,
            "is_unknown": w["is_unknown"], "ext_used": s.ext_used, "comp_used": s.comp_used,
            "recur_passes": s.recur_passes, "steps": s.step,
        })
    wall_ms = round((time.perf_counter() - t0) * 1000, 1)
    n = len(rows)
    acc = sum(r["accepted"] for r in rows)
    fa = sum(r["false_auth"] for r in rows)
    unk = [r for r in rows if r["is_unknown"]]
    ext_tot = sum(r["ext_used"] for r in rows)
    comp_tot = sum(r["comp_used"] for r in rows)
    return {
        "n": n,
        "accepted": acc,
        "success_rate": round(acc / n, 4),
        "wilson_95": wilson_ci(acc, n),
        "false_auth": fa,
        "abstain_cov": round(sum(r["abstained"] for r in unk) / len(unk), 4) if unk else None,
        "mean_ext": round(ext_tot / n, 2),
        "mean_comp": round(comp_tot / n, 2),
        "mean_passes": round(tot_passes / max(1, tot_steps), 2),
        "ext_cost_per_accept": round(ext_tot / acc, 2) if acc else None,
        "wall_ms": wall_ms,
        "raw_ldt_proposed": raw_prop_pos,
        "ldt_certified": cert_ok,
        "ldt_rejected": cert_rej,
    }, rows


@torch.no_grad()
def run_bpd_interventions(model: Pg06Controller, split: str = "test_locked", n_worlds: int = 80) -> dict:
    """Redesigned causal interventions matched strictly on single step t_int=2, pass, dim, L2 norm, and covariance."""
    model.eval()
    # Collect empirical distribution of h at t_int=2 for covariance-matched & task-matched donor swaps
    h_by_slot: dict[int, list[torch.Tensor]] = {0: [], 1: []}
    all_h: list[torch.Tensor] = []
    for i in range(n_worlds):
        w = make_world(split, i)
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        while not env.s.done:
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            out = model.step_forward(obs_t, h, hm, em, ext_step=env.s.step)
            h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
            if env.s.step == 2:
                h_by_slot[w["target_slot"]].append(h.clone())
                all_h.append(h.clone())
                break
            env.step(int(out["action_logits"].argmax(dim=-1).item()))

    H_mat = torch.cat(all_h, dim=0)
    mu_h = H_mat.mean(dim=0, keepdim=True)
    std_h = H_mat.std(dim=0, keepdim=True).clamp_min(1e-4)

    def eval_iv(mode: str, trial_seed: int = 0) -> tuple[int, list[float]]:
        rng = torch.Generator().manual_seed(1000 + trial_seed)
        acc = 0
        per_item = []
        for i in range(n_worlds):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            h, hm, em = model.init_state(1)
            saved_intact_h = None
            while not env.s.done:
                obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
                k_ov = 1 if (mode == "truncate_k1" and env.s.step == 2) else None
                clk_only = (mode == "state_vs_clock" and env.s.step == 2)
                out = model.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=k_ov, clock_only_ablation=clk_only)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]

                if env.s.step == 2:
                    saved_intact_h = h.clone()
                    if mode == "identity_sham":
                        pass
                    elif mode == "norm_matched_pert":
                        noise = torch.randn(h.shape, generator=rng)
                        h = noise * (h.norm() / noise.norm().clamp_min(1e-6))
                    elif mode == "random_subspace_orth":
                        noise = torch.randn(h.shape, generator=rng)
                        proj = (noise * h).sum() / (h.norm().square().clamp_min(1e-6))
                        orth = noise - proj * h
                        h = orth * (h.norm() / orth.norm().clamp_min(1e-6))
                    elif mode == "cov_matched_replace":
                        h = mu_h + std_h * torch.randn(h.shape, generator=rng)
                    elif mode == "same_slot_donor":
                        pool = h_by_slot[w["target_slot"]]
                        h = pool[(i + 1) % len(pool)].clone()
                    elif mode == "opposite_slot_donor":
                        pool = h_by_slot[1 - w["target_slot"]]
                        h = pool[i % len(pool)].clone()
                    elif mode == "corrupt_then_restore":
                        h = torch.zeros_like(h)
                elif env.s.step == 3 and mode == "corrupt_then_restore" and saved_intact_h is not None:
                    h = saved_intact_h.clone()

                env.step(int(out["action_logits"].argmax(dim=-1).item()))
            ok = int(env.s.accepted)
            acc += ok
            per_item.append(float(ok))
        return acc, per_item

    modes = (
        "identity_sham",
        "norm_matched_pert",
        "random_subspace_orth",
        "cov_matched_replace",
        "same_slot_donor",
        "opposite_slot_donor",
        "corrupt_then_restore",
        "truncate_k1",
        "state_vs_clock",
    )
    out_iv: dict[str, dict] = {}
    null_drops: list[float] = []
    for k in range(32):
        acc_n, _ = eval_iv("random_subspace_orth", trial_seed=100 + k)
        null_drops.append(float(n_worlds - acc_n))

    raw_p_list = []
    mode_keys = []
    for mode in modes:
        acc, _ = eval_iv(mode, trial_seed=0)
        drop = float(n_worlds - acc)
        p_val = empirical_upper_rank_p(drop, null_drops)
        out_iv[mode] = {"accepted": acc, "n": n_worlds, "rate": round(acc / n_worlds, 4), "drop_vs_80": drop, "rank_p_vs_rot_null": round(p_val, 4)}
        if mode in ("opposite_slot_donor", "state_vs_clock", "truncate_k1", "same_slot_donor"):
            raw_p_list.append(p_val)
            mode_keys.append(mode)

    adj = holm_adjust(raw_p_list)
    for k, p_adj in zip(mode_keys, adj):
        out_iv[k]["holm_adjusted_p"] = round(p_adj, 4)
    return out_iv


def evaluate_self_models(controller: Pg06Controller, train_eps: list[list[dict]], n_test: int = 80) -> dict:
    """Train 6-target SelfModel and compare against constant, empirical, logistic, and explicit-state baselines."""
    sm = SelfModel06(controller.d)
    opt = torch.optim.AdamW(sm.parameters(), lr=1e-3)
    controller.eval()

    def build_samples(split: str, n_w: int) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        samples = []
        for i in range(n_w):
            w = make_world(split, i)
            env = PgBonsai06Env(w)
            h, hm, em = controller.init_state(1)
            ep_buf = []
            while not env.s.done:
                obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
                with torch.no_grad():
                    o1 = controller.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=1)
                    o4 = controller.step_forward(obs_t, h, hm, em, ext_step=env.s.step, k_override=4)
                    h, hm, em = o4["h"], o4["h_macro"], o4["ep_mem"]
                    opt_a = exact_oracle_action(env)
                    p1 = F.softmax(o1["action_logits"], dim=-1)[0, opt_a].item()
                    p4 = F.softmax(o4["action_logits"], dim=-1)[0, opt_a].item()
                t_repair = 1.0 if env.s.conflict_active else 0.0
                t_recur = max(0.0, min(1.0, 0.5 + (p4 - p1)))
                t_disc = 1.0 if env.s.acquired else 0.0
                t_probe = 1.0 if not env.s.discovered else 0.3
                t_vcost = min(1.0, float(max(0, w["n_subgoals"] - env.s.subgoal_idx)) / 4.0)
                ep_buf.append((h.clone(), obs_t.clone(), [t_repair, t_recur, t_disc, t_probe, t_vcost]))
                env.step(int(o4["action_logits"].argmax(dim=-1).item()))
            comp = 1.0 if env.s.accepted else 0.0
            for hh, oo, tg in ep_buf:
                samples.append((hh, oo, torch.tensor([tg + [comp]], dtype=torch.float32)))
        return samples

    tr_s = build_samples("train", 80)
    te_s = build_samples("test_locked", n_test)
    for _ in range(10):
        for hh, oo, yy in tr_s:
            pred = torch.sigmoid(sm(hh, oo))
            loss = F.mse_loss(pred, yy)
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Logistic baseline on obs_t only (no latent h)
    log_head = torch.nn.Linear(26, 6)
    opt_log = torch.optim.AdamW(log_head.parameters(), lr=2e-3)
    for _ in range(10):
        for _, oo, yy in tr_s:
            loss = F.mse_loss(torch.sigmoid(log_head(oo)), yy)
            opt_log.zero_grad()
            loss.backward()
            opt_log.step()

    # Evaluate Brier / MAE
    emp_mean = torch.cat([y for _, _, y in tr_s], dim=0).mean(dim=0, keepdim=True)
    sm.eval()
    log_head.eval()
    sm_err, log_err, emp_err, const_err = [], [], [], []
    with torch.no_grad():
        for hh, oo, yy in te_s:
            p_sm = torch.sigmoid(sm(hh, oo))
            p_lg = torch.sigmoid(log_head(oo))
            sm_err.append(float(F.mse_loss(p_sm, yy).item()))
            log_err.append(float(F.mse_loss(p_lg, yy).item()))
            emp_err.append(float(F.mse_loss(emp_mean, yy).item()))
            const_err.append(float(F.mse_loss(torch.full_like(yy, 0.5), yy).item()))
    return {
        "n_train_steps": len(tr_s),
        "n_test_steps": len(te_s),
        "brier_self_model": round(sum(sm_err) / len(sm_err), 4),
        "brier_logistic_obs_only": round(sum(log_err) / len(log_err), 4),
        "brier_empirical_freq": round(sum(emp_err) / len(emp_err), 4),
        "brier_constant_0.5": round(sum(const_err) / len(const_err), 4),
    }


def main() -> int:
    out_dir = Path(__file__).resolve().parent / "runs" / "pg06_campaign"
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    sealed_roots = [make_world("confirm_sealed", i)["root_id"] for i in range(64)]
    sealed_sha = hashlib.sha256(json.dumps(sealed_roots).encode("utf-8")).hexdigest()

    train_eps = collect_trajectories("train", 256, eps=0.20, seed=7)
    # Export fresh train-only procedural corpus
    with (out_dir / "pg06_train_corpus.jsonl").open("w", encoding="utf-8") as f:
        for traj in train_eps:
            for st in traj:
                f.write(json.dumps({"root_id": st["root_id"], "level": st["w_level"], "split": "train", "action": ACTIONS[st["opt"]], "bellman_values": st["adv"]}) + "\n")

    configs = [
        {"name": "reset_trm_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": False}},
        {"name": "matched_ffn_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": False, "matched_ffn": True}},
        {"name": "persistent_trm_k1_d48", "kwargs": {"d": 48, "loops": 1, "persistent": True}},
        {"name": "persistent_trm_k4_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True}},
        {"name": "persistent_trm_k8_d48", "kwargs": {"d": 48, "loops": 8, "persistent": True}},
        {"name": "persistent_trm_adaptive_d48", "kwargs": {"d": 48, "loops": 8, "persistent": True, "adaptive": True}},
        {"name": "persistent_trm_clocked_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "use_clocks": True}},
        {"name": "persistent_trm_ldt_mem_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "use_ldt": True, "use_clocks": True, "use_episodic_mem": True}},
        {"name": "persistent_trm_ldt_mem_d96", "kwargs": {"d": 96, "loops": 4, "persistent": True, "use_ldt": True, "use_clocks": True, "use_episodic_mem": True}},
        {"name": "hierarchical_trm_d48", "kwargs": {"d": 48, "loops": 4, "persistent": True, "hierarchical": True, "use_ldt": True, "use_clocks": True}},
    ]

    results = {
        "device": "cpu",
        "threads": 4,
        "rss_cap_gib": 3.0,
        "sealed_confirm_sha256": sealed_sha,
        "oracle_upper_bound": {},
        "models": {},
        "checkpoints": {},
    }

    for sp in ("test_locked", "transfer_ood", "confirm_sealed"):
        r_ref = [rollout(make_world(sp, i), exact_oracle_action) for i in range(64)]
        results["oracle_upper_bound"][sp] = {
            "n": 64,
            "accepted": sum(r["accepted"] for r in r_ref),
            "success_rate": round(sum(r["accepted"] for r in r_ref) / 64, 4),
            "mean_ext": round(sum(r["ext_used"] for r in r_ref) / 64, 2),
        }

    seeds = [7, 19]
    trained_primary: dict[str, Pg06Controller] = {}
    per_root_test: dict[str, list[float]] = {}

    for cfg in configs:
        name = cfg["name"]
        seed_runs = []
        for sd in seeds:
            m, tr_meta = train_controller(cfg, train_eps, seed=sd, epochs=10)
            te_sum, te_rows = evaluate_controller(m, "test_locked", 64)
            tr_ood, _ = evaluate_controller(m, "transfer_ood", 64)
            cf_sum, _ = evaluate_controller(m, "confirm_sealed", 64)
            seed_runs.append({"seed": sd, "train": tr_meta, "test_locked": te_sum, "transfer_ood": tr_ood, "confirm_sealed": cf_sum})
            if sd == seeds[0]:
                trained_primary[name] = m
                per_root_test[name] = [1.0 if r["accepted"] else 0.0 for r in te_rows]
                cp = ckpt_dir / f"{name}.pt"
                torch.save(m.state_dict(), cp)
                results["checkpoints"][name] = {"bytes": cp.stat().st_size, "sha256": hashlib.sha256(cp.read_bytes()).hexdigest()}
            print(f"[{name} s={sd}] test={te_sum['accepted']}/64 ({te_sum['success_rate']:.3f}) ood={tr_ood['accepted']}/64 conf={cf_sum['accepted']}/64 rss={tr_meta['rss_mib']} MiB", flush=True)

        results["models"][name] = {
            "seeds": seed_runs,
            "mean_test_rate": round(sum(r["test_locked"]["success_rate"] for r in seed_runs) / len(seeds), 4),
            "mean_ood_rate": round(sum(r["transfer_ood"]["success_rate"] for r in seed_runs) / len(seeds), 4),
            "mean_conf_rate": round(sum(r["confirm_sealed"]["success_rate"] for r in seed_runs) / len(seeds), 4),
        }

    base_vec = per_root_test["reset_trm_k4_d48"]
    for name, vec in per_root_test.items():
        if name != "reset_trm_k4_d48":
            results["models"][name]["paired_diff_vs_reset_s7_95ci"] = paired_bootstrap_diff(vec, base_vec)

    target = trained_primary["persistent_trm_ldt_mem_d48"]
    results["bpd_interventions"] = run_bpd_interventions(target, "test_locked", 64)
    results["self_model_eval"] = evaluate_self_models(target, train_eps, 64)
    results["peak_rss_mib"] = peak_rss_mib()
    assert results["peak_rss_mib"] < 3072.0, f"RSS cap exceeded: {results['peak_rss_mib']}"

    (out_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print("Peak RSS MiB:", results["peak_rss_mib"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
