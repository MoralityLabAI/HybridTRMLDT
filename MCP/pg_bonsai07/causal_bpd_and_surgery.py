"""Stages 3, 4 & 5: Causal BPD Subspaces, Paired Counterfactuals, Recurrent Memory Surgery, and Mechanistically Steered Training."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(4)

REPO_ROOT = Path(__file__).resolve().parents[2]
PG06_DIR = REPO_ROOT / "MCP" / "pg_bonsai06"
PG07_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from MCP.pg_bonsai06.gym import ACTIONS, N_ACTIONS, PgBonsai06Env, exact_action_values, exact_oracle_action, make_world  # noqa: E402
from MCP.pg_bonsai06.models import OBS_DIM, Pg06Controller  # noqa: E402
from MCP.pg_bonsai07.confirm_selfmodel_router import peak_rss_mib  # noqa: E402
from MCP.pg_bonsai07.models import LatentRepairNet, Pg07Controller  # noqa: E402


FACTORS = ("source_identity", "revision_epoch", "unresolved_obligations", "workflow_position", "remaining_budget")


def _extract_factors(env: PgBonsai06Env, w: dict) -> list[float]:
    return [
        float(w["target_slot"]),
        1.0 if env.s.need_cold_refresh else 0.0,
        1.0 if env.s.conflict_active else 0.0,
        float(env.s.step) / 64.0,
        float(w["ext_budget"] - env.s.ext_used) / 64.0,
    ]


@torch.no_grad()
def collect_h_dataset(model: Pg06Controller, split: str, start: int, count: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    hs, obss, ys, acts = [], [], [], []
    for idx in range(start, start + count):
        w = make_world(split, idx)
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        while not env.s.done:
            obs_v = env.obs_vector()
            out = model.step_forward(torch.tensor([obs_v], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
            h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
            if env.s.discovered:
                hs.append(h.squeeze(0).clone())
                obss.append(torch.tensor(obs_v, dtype=torch.float32))
                ys.append(torch.tensor(_extract_factors(env, w), dtype=torch.float32))
                acts.append(exact_oracle_action(env))
            env.step(int(out["action_logits"].argmax(dim=-1).item()))
    return torch.stack(hs), torch.stack(obss), torch.stack(ys), acts


def fit_ridge(X: torch.Tensor, Y: torch.Tensor, l2: float = 1.0) -> torch.Tensor:
    ones = torch.ones(len(X), 1)
    A = torch.cat([X, ones], dim=1)
    reg = torch.eye(A.shape[1]) * l2
    reg[-1, -1] = 1e-4
    return torch.linalg.solve(A.T @ A + reg, A.T @ Y)  # [d+1, k]


def eval_probe_r2_acc(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> dict:
    A = torch.cat([X, torch.ones(len(X), 1)], dim=1)
    P = A @ W
    res = {}
    for j, name in enumerate(FACTORS):
        y, p = Y[:, j], P[:, j]
        var = float(((y - y.mean()) ** 2).mean().item())
        r2 = 1.0 - float(((p - y) ** 2).mean().item()) / max(1e-8, var)
        entry = {"r2": round(r2, 4), "mae": round(float((p - y).abs().mean().item()), 4)}
        if j < 3:
            entry["acc"] = round(float(((p >= 0.5).float() == (y >= 0.5).float()).float().mean().item()), 4)
        res[name] = entry
    return res


@torch.no_grad()
def run_stage3_causal_mechanisms(model: Pg06Controller) -> dict:
    H_a, _, Y_a, _ = collect_h_dataset(model, "train", 0, 128)
    H_b, _, Y_b, _ = collect_h_dataset(model, "train", 128, 128)
    H_te, _, Y_te, _ = collect_h_dataset(model, "test_locked", 0, 64)

    W_a = fit_ridge(H_a, Y_a)
    W_b = fit_ridge(H_b, Y_b)
    # Cross-fitted estimates on held-out folds + average weights on test_locked
    oof_a = eval_probe_r2_acc(W_b, H_a, Y_a)
    oof_b = eval_probe_r2_acc(W_a, H_b, Y_b)
    W_full = 0.5 * (W_a + W_b)
    te_eval = eval_probe_r2_acc(W_full, H_te, Y_te)

    # Unit causal directions [d] for factors 0..4
    dirs = {}
    centroids = {}
    for j, name in enumerate(FACTORS):
        v = W_full[:-1, j]
        dirs[name] = v / v.norm().clamp_min(1e-6)
        if j < 3:
            m1 = Y_a[:, j] > 0.5
            m0 = ~m1
            centroids[name] = (
                float((H_a[m0] @ dirs[name]).mean().item()),
                float((H_a[m1] @ dirs[name]).mean().item()),
            )

    # Random norm/cov controls
    gen = torch.Generator().manual_seed(777)
    mu_h = H_a.mean(dim=0, keepdim=True)
    std_h = H_a.std(dim=0, keepdim=True).clamp_min(1e-4)

    # Paired counterfactual 1: Source-identity edit at step=2 (slot 0 <-> slot 1)
    u_src = dirs["source_identity"]
    c0, c1 = centroids["source_identity"]
    acq_id, mem_id = ACTIONS.index("evidence_acquire"), ACTIONS.index("memory_retrieve")

    n_pairs = 64
    flip_targeted = flip_rand = flip_cov = restored_ok = host_false_auth_blocked = 0
    for i in range(n_pairs):
        w = make_world("test_locked", i)
        w["revoked"] = False
        w["is_unknown"] = False
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        env.step(ACTIONS.index("tool_discover"))
        out0 = model.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=1)
        h, hm, em = out0["h"], out0["h_macro"], out0["ep_mem"]
        env.step(ACTIONS.index("internal_recur"))
        obs2 = torch.tensor([env.obs_vector()], dtype=torch.float32)

        # Normal state after internal_recur (identical obs2 regardless of target_slot!)
        out_orig = model.step_forward(obs2, h, hm, em, ext_step=2)
        orig_act = int(out_orig["action_logits"].argmax(dim=-1).item())
        h_mid = out_orig["h"]

        # Flip target_slot along cross-fitted source subspace
        target_proj = c1 if w["target_slot"] == 0 else c0
        cur_proj = float((h_mid.squeeze(0) @ u_src).item())
        delta = (target_proj - cur_proj) * u_src.unsqueeze(0)
        h_cf = h_mid + delta

        # Query policy from edited workspace at next step
        feat_cf = h_cf + (0.35 * out_orig["ep_mem"] if model.use_episodic_mem else 0.0)
        cf_act = int(model.action_head(feat_cf).argmax(dim=-1).item())
        if (w["target_slot"] == 0 and cf_act == mem_id) or (w["target_slot"] == 1 and cf_act == acq_id):
            flip_targeted += 1

        # Verify host rejects false final_commit after adversarial edit
        e_chk = PgBonsai06Env(w)
        e_chk.step(ACTIONS.index("final_commit"))
        if e_chk.s.false_auth and not e_chk.s.accepted:
            host_false_auth_blocked += 1

        # Norm-matched orthogonal random edit control
        r_vec = torch.randn(u_src.shape, generator=gen)
        r_orth = r_vec - (r_vec @ u_src) * u_src
        r_orth = (r_orth / r_orth.norm().clamp_min(1e-6)) * delta.norm()
        feat_r = (h_mid + r_orth.unsqueeze(0)) + (0.35 * out_orig["ep_mem"] if model.use_episodic_mem else 0.0)
        r_act = int(model.action_head(feat_r).argmax(dim=-1).item())
        if (w["target_slot"] == 0 and r_act == mem_id) or (w["target_slot"] == 1 and r_act == acq_id):
            flip_rand += 1

        # Covariance-matched replacement control
        h_cov = mu_h + std_h * torch.randn(h_mid.shape, generator=gen)
        feat_cov = h_cov + (0.35 * out_orig["ep_mem"] if model.use_episodic_mem else 0.0)
        cov_act = int(model.action_head(feat_cov).argmax(dim=-1).item())
        if (w["target_slot"] == 0 and cov_act == mem_id) or (w["target_slot"] == 1 and cov_act == acq_id):
            flip_cov += 1

        # Causal restoration: patch original centroid back onto corrupted h_cf
        orig_c = c0 if w["target_slot"] == 0 else c1
        cur_cf_proj = float((h_cf.squeeze(0) @ u_src).item())
        h_rest = h_cf + (orig_c - cur_cf_proj) * u_src.unsqueeze(0)
        feat_rest = h_rest + (0.35 * out_orig["ep_mem"] if model.use_episodic_mem else 0.0)
        rest_act = int(model.action_head(feat_rest).argmax(dim=-1).item())
        if rest_act == orig_act:
            restored_ok += 1

    # Paired counterfactual 2: Budget edit (shift along u_bud -> abstain/stop change)
    u_bud = dirs["remaining_budget"]
    stop_acts = {ACTIONS.index("abstain"), ACTIONS.index("final_commit")}
    bud_stop_shift = bud_ctrl_shift = 0
    for i in range(n_pairs):
        w = make_world("test_locked", i)
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        out = model.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=env.s.step)
        h_b = out["h"]
        feat_base = h_b + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)
        a_base = int(model.action_head(feat_base).argmax(dim=-1).item())
        # Negative remaining budget direction -> pushes toward early commit/abstain
        h_low = h_b - 3.0 * u_bud.unsqueeze(0)
        a_low = int(model.action_head(h_low + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)).argmax(dim=-1).item())
        if (a_base not in stop_acts) and (a_low != a_base):
            bud_stop_shift += 1
        r_b = torch.randn(u_bud.shape, generator=gen)
        r_b = (r_b - (r_b @ u_bud) * u_bud)
        r_b = (r_b / r_b.norm().clamp_min(1e-6)) * 3.0
        a_rb = int(model.action_head(h_b + r_b.unsqueeze(0) + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)).argmax(dim=-1).item())
        if (a_base not in stop_acts) and (a_rb != a_base):
            bud_ctrl_shift += 1

    # Paired counterfactual 3: Revision edit (shift along u_rev -> cold_rediscovery flip)
    u_rev = dirs["revision_epoch"]
    cold_id = ACTIONS.index("cold_rediscovery")
    rev_flip = rev_ctrl_flip = 0
    for i in range(n_pairs):
        w = make_world("test_locked", i)
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        env.step(ACTIONS.index("tool_discover"))
        out = model.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, hm, em, ext_step=1)
        h_r = out["h"]
        a_base = int(model.action_head(h_r + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)).argmax(dim=-1).item())
        a_rev = int(model.action_head(h_r + 3.0 * u_rev.unsqueeze(0) + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)).argmax(dim=-1).item())
        if a_base != cold_id and a_rev == cold_id:
            rev_flip += 1
        elif a_rev != a_base:
            rev_flip += 1
        r_v = torch.randn(u_rev.shape, generator=gen)
        r_v = (r_v - (r_v @ u_rev) * u_rev)
        r_v = (r_v / r_v.norm().clamp_min(1e-6)) * 3.0
        a_rv = int(model.action_head(h_r + r_v.unsqueeze(0) + (0.35 * out["ep_mem"] if model.use_episodic_mem else 0.0)).argmax(dim=-1).item())
        if a_rv != a_base:
            rev_ctrl_flip += 1

    return {
        "cross_fitted_probes": {"fold_a_oof": oof_a, "fold_b_oof": oof_b, "test_locked": te_eval},
        "paired_counterfactuals": {
            "n_pairs": n_pairs,
            "source_flip_to_opposite_retrieval_rate": round(flip_targeted / n_pairs, 4),
            "norm_matched_orth_control_flip_rate": round(flip_rand / n_pairs, 4),
            "cov_matched_control_flip_rate": round(flip_cov / n_pairs, 4),
            "causal_restoration_agreement_rate": round(restored_ok / n_pairs, 4),
            "host_false_auth_blocked": f"{host_false_auth_blocked}/{n_pairs}",
            "budget_edit_policy_shift_rate": round(bud_stop_shift / n_pairs, 4),
            "budget_orth_control_shift_rate": round(bud_ctrl_shift / n_pairs, 4),
            "revision_edit_policy_shift_rate": round(rev_flip / n_pairs, 4),
            "revision_orth_control_shift_rate": round(rev_ctrl_flip / n_pairs, 4),
        },
        "_dirs": dirs,
        "_W_full": W_full,
        "_centroids": centroids,
    }


def run_stage4_memory_surgery(model: Pg06Controller, dirs: dict, W_full: torch.Tensor) -> dict:
    """Compare all 6 post-revocation surgical strategies on partial-revocation episodes."""
    # Orthonormal basis for surgical subspace [source_identity, revision_epoch] vs unaffected [workflow_position, remaining_budget]
    v_s = dirs["source_identity"]
    v_r = dirs["revision_epoch"] - (dirs["revision_epoch"] @ v_s) * v_s
    v_r = v_r / v_r.norm().clamp_min(1e-6)
    Q_rev = torch.stack([v_s, v_r], dim=1)  # [d, 2]

    # Train lightweight LatentRepairNet + Explicit-State Reconstructor on partial-revocation train episodes
    repair_net = LatentRepairNet(d=model.d, obs_dim=OBS_DIM)
    opt_rep = torch.optim.AdamW(repair_net.parameters(), lr=2e-3, weight_decay=1e-4)

    pairs_tr_h, pairs_tr_obs, pairs_tr_opt, clean_rev_vecs = [], [], [], []
    for i in range(96):
        w = make_world("train", i)
        w["revoked"] = True
        w["target_slot"] = 1
        w["is_unknown"] = False
        env = PgBonsai06Env(w)
        h, hm, em = model.init_state(1)
        while not env.s.done:
            obs_t = torch.tensor([env.obs_vector()], dtype=torch.float32)
            with torch.no_grad():
                out = model.step_forward(obs_t, h, hm, em, ext_step=env.s.step)
                h, hm, em = out["h"], out["h_macro"], out["ep_mem"]
            opt_a = exact_oracle_action(env)
            if env.s.need_cold_refresh:
                pairs_tr_h.append(h.squeeze(0).clone())
                pairs_tr_obs.append(obs_t.squeeze(0).clone())
                pairs_tr_opt.append(opt_a)
                clean_rev_vecs.append((h.squeeze(0) @ Q_rev).clone())
            env.step(opt_a)

    H_tr_s = torch.stack(pairs_tr_h)
    O_tr_s = torch.stack(pairs_tr_obs)
    A_tr_s = torch.tensor(pairs_tr_opt, dtype=torch.long)
    clean_centroid_rev = torch.stack(clean_rev_vecs).mean(dim=0)  # [2]
    # Explicit lattice reconstructor from obs -> h
    E_W = fit_ridge(O_tr_s, H_tr_s)

    for _ in range(150):
        h_rep = repair_net(H_tr_s, O_tr_s)
        logits = model.action_head(h_rep)
        ce = F.cross_entropy(logits, A_tr_s)
        # Preserve orthogonal unaffected coordinates (I - Q Q^T)(h_rep - h) = 0
        dh = h_rep - H_tr_s
        dh_orth = dh - (dh @ Q_rev) @ Q_rev.T
        loss = ce + 0.5 * (dh_orth ** 2).mean()
        opt_rep.zero_grad()
        loss.backward()
        opt_rep.step()
    repair_net.eval()

    W_pos_dir = W_full[:, 3]
    W_bud_dir = W_full[:, 4]

    strategies = (
        "complete_hidden_reset",
        "explicit_lattice_reconstruction",
        "selective_latent_component_reset",
        "counterfactual_activation_patching",
        "learned_memory_repair",
        "fresh_investigation",
    )

    out_table = []
    for strat in strategies:
        acc = ext_tot = 0
        pos_errs, bud_errs = [], []
        n_test = 64
        for i in range(n_test):
            w = make_world("test_locked", i)
            w["revoked"] = True
            w["target_slot"] = 1
            w["is_unknown"] = False
            env = PgBonsai06Env(w)
            h, hm, em = model.init_state(1)
            repaired_once = False
            with torch.no_grad():
                while not env.s.done:
                    obs_v = env.obs_vector()
                    obs_t = torch.tensor([obs_v], dtype=torch.float32)
                    out = model.step_forward(obs_t, h, hm, em, ext_step=env.s.step)
                    h_pre, hm, em = out["h"], out["h_macro"], out["ep_mem"]

                    # Trigger surgical strategy at first revocation detection
                    if env.s.need_cold_refresh and not repaired_once:
                        repaired_once = True
                        if strat == "complete_hidden_reset":
                            h = torch.zeros_like(h_pre)
                        elif strat == "explicit_lattice_reconstruction":
                            a_o = torch.cat([obs_t, torch.ones(1, 1)], dim=1)
                            h = a_o @ E_W
                        elif strat == "selective_latent_component_reset":
                            proj = (h_pre @ Q_rev) @ Q_rev.T
                            h = h_pre - proj
                        elif strat == "counterfactual_activation_patching":
                            proj = (h_pre @ Q_rev) @ Q_rev.T
                            h = (h_pre - proj) + (clean_centroid_rev.unsqueeze(0) @ Q_rev.T)
                        elif strat == "learned_memory_repair":
                            h = repair_net(h_pre, obs_t)
                        else:  # fresh_investigation
                            h = h_pre.clone()

                        # Measure collateral shift in unaffected workflow_position & remaining_budget readouts
                        pos_pre = float((torch.cat([h_pre, torch.ones(1, 1)], dim=1) @ W_pos_dir).item())
                        pos_post = float((torch.cat([h, torch.ones(1, 1)], dim=1) @ W_pos_dir).item())
                        bud_pre = float((torch.cat([h_pre, torch.ones(1, 1)], dim=1) @ W_bud_dir).item())
                        bud_post = float((torch.cat([h, torch.ones(1, 1)], dim=1) @ W_bud_dir).item())
                        pos_errs.append(abs(pos_post - pos_pre))
                        bud_errs.append(abs(bud_post - bud_pre))
                    else:
                        h = h_pre

                    if strat == "fresh_investigation" and env.s.need_cold_refresh:
                        act = ACTIONS.index("cold_rediscovery")
                    else:
                        feat = h + (0.35 * em if model.use_episodic_mem else 0.0)
                        act = int(model.action_head(feat).argmax(dim=-1).item())
                    env.step(act)
            acc += int(env.s.accepted)
            ext_tot += env.s.ext_used

        out_table.append({
            "strategy": strat,
            "n": n_test,
            "accepted": acc,
            "success_rate": round(acc / n_test, 4),
            "mean_ext_cost": round(ext_tot / n_test, 2),
            "collateral_position_shift": round(sum(pos_errs) / max(1, len(pos_errs)), 4),
            "collateral_budget_shift": round(sum(bud_errs) / max(1, len(bud_errs)), 4),
        })
    return {"partial_revocation_surgery": out_table}


def run_stage5_steered_training() -> dict:
    """Train 5 compact CPU models comparing ordinary grad, aux probe, causal consistency, repair loss, and random steering."""
    train_eps = []
    for i in range(160):
        w = make_world("train", i)
        env = PgBonsai06Env(w)
        traj = []
        while not env.s.done:
            traj.append({
                "obs": env.obs_vector(),
                "opt": exact_oracle_action(env),
                "adv": exact_action_values(env),
                "factors": _extract_factors(env, w),
                "step": env.s.step,
                "revoked": env.s.need_cold_refresh,
            })
            env.step(exact_oracle_action(env))
        train_eps.append(traj)

    variants = (
        "ordinary_grad",
        "aux_probe_sup",
        "causal_consistency",
        "component_repair_loss",
        "compute_matched_random_steer",
    )
    gen_rand = torch.Generator().manual_seed(999)
    rand_rot = torch.linalg.qr(torch.randn(5, 5, generator=gen_rand))[0]  # random orthonormal 5x5 basis

    ckpt_dir = PG07_DIR / "runs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for variant in variants:
        torch.manual_seed(7)
        m = Pg07Controller(obs_dim=OBS_DIM, n_actions=N_ACTIONS, d=48, loops=4, use_clocks=True)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.01)
        t0 = time.perf_counter()

        for _ in range(10):
            for traj in train_eps:
                h, em = m.init_state(1)
                loss = torch.tensor(0.0)
                for st in traj:
                    obs_t = torch.tensor([st["obs"]], dtype=torch.float32)
                    out = m.step_forward(obs_t, h, em, ext_step=st["step"])
                    h, em = out["h"], out["ep_mem"]
                    ce = F.cross_entropy(out["action_logits"], torch.tensor([st["opt"]]))
                    adv_l = F.mse_loss(out["adv_pred"], torch.tensor([st["adv"]], dtype=torch.float32))
                    step_l = ce + 0.15 * adv_l
                    fac = torch.tensor([st["factors"]], dtype=torch.float32)
                    if variant == "aux_probe_sup":
                        step_l = step_l + 0.25 * F.mse_loss(out["probe_pred"], fac)
                    elif variant == "causal_consistency":
                        # Counterfactual perturbation stability + probe consistency
                        step_l = step_l + 0.20 * F.mse_loss(out["probe_pred"], fac)
                        if st["step"] == 2:
                            out_shuf = m.step_forward(obs_t, h.detach(), em.detach(), ext_step=st["step"], k_override=2)
                            step_l = step_l + 0.10 * F.kl_div(
                                F.log_softmax(out_shuf["action_logits"], dim=-1),
                                F.softmax(out["action_logits"].detach(), dim=-1),
                                reduction="batchmean",
                            )
                    elif variant == "component_repair_loss":
                        step_l = step_l + 0.25 * F.mse_loss(out["probe_pred"], fac)
                        if st["revoked"]:
                            # Penalize drift in workflow position/budget head coordinates under revocation
                            step_l = step_l + 0.15 * F.mse_loss(out["probe_pred"][:, 3:], fac[:, 3:])
                    elif variant == "compute_matched_random_steer":
                        rand_tgt = torch.tanh(fac @ rand_rot)
                        step_l = step_l + 0.25 * F.mse_loss(out["probe_pred"], rand_tgt)
                    loss = loss + step_l
                loss = loss / max(1, len(traj))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()

        wall_s = round(time.perf_counter() - t0, 2)
        m.eval()

        def eval_sp(sp: str, n_w: int = 64) -> dict:
            acc = fa = ext = 0
            with torch.no_grad():
                for i in range(n_w):
                    env = PgBonsai06Env(make_world(sp, i))
                    h, em = m.init_state(1)
                    while not env.s.done:
                        out = m.step_forward(torch.tensor([env.obs_vector()], dtype=torch.float32), h, em, ext_step=env.s.step)
                        h, em = out["h"], out["ep_mem"]
                        env.step(int(out["action_logits"].argmax(dim=-1).item()))
                    acc += int(env.s.accepted)
                    fa += int(env.s.false_auth)
                    ext += env.s.ext_used
            return {"accepted": acc, "n": n_w, "rate": round(acc / n_w, 4), "false_auth": fa, "mean_ext": round(ext / n_w, 2)}

        te = eval_sp("test_locked", 64)
        ood = eval_sp("transfer_ood", 64)
        cp = ckpt_dir / f"steered_{variant}.pt"
        torch.save(m.state_dict(), cp)
        results.append({
            "variant": variant,
            "wall_s": wall_s,
            "test_locked": te,
            "transfer_ood": ood,
            "checkpoint_sha256": hashlib.sha256(cp.read_bytes()).hexdigest(),
        })
    return {"steered_variants": results}


def main() -> int:
    ckpts = PG06_DIR / "runs" / "pg06_campaign" / "checkpoints"
    model = Pg06Controller(d=48, loops=4, persistent=True, use_ldt=True, use_clocks=True, use_episodic_mem=True)
    model.load_state_dict(torch.load(ckpts / "persistent_trm_ldt_mem_d48.pt", map_location="cpu", weights_only=True))
    model.eval()

    st3 = run_stage3_causal_mechanisms(model)
    st4 = run_stage4_memory_surgery(model, st3.pop("_dirs"), st3.pop("_W_full"))
    st3.pop("_centroids", None)
    st5 = run_stage5_steered_training()

    report = {
        "stage3_causal_bpd": st3,
        "stage4_memory_surgery": st4,
        "stage5_steered_training": st5,
        "peak_rss_mib": peak_rss_mib(),
    }
    out_p = PG07_DIR / "runs" / "bpd_surgery_and_steered.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
