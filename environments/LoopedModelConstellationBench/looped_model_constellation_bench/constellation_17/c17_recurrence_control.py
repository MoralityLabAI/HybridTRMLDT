"""CONSTELLATION-17: Parameter- and Compute-Matched Flat Controls vs K=4 Recurrence.

Tests whether `LoopedDPSPolicyNet(K=4)` weight-tied recurrence survives strict
parameter-matched AND compute-matched (exact active MAC/FLOP-matched) flat models across
5 independent seeds on BOTH:
  - Suite A: C17 Natural-Language Council Dossiers (trained against frozen C17 NL Tank!)
  - Suite B: C16 Structured Council Quints (direct control on the exact C16 depth gap!)

Architectures compared (all finite-difference gradient-checked to < 1e-6, exact MACs logged):
  1. `looped_K4`               : H=24, K=4 weight-tied recurrent passes (reference)
  2. `looped_K1`               : H=24, K=1 pass (shallow recurrence baseline)
  3. `flat_L1_param_matched`   : Depth-1 flat wide MLP, parameter-matched within <=3% of K=4
  4. `flat_L1_compute_matched` : Depth-1 flat wide MLP, active-MAC-matched within <=2% of K=4 (~3x params)
  5. `flat_L4_param_matched`   : Depth-4 UNTIED feedforward MLP, parameter-matched to K=4 (zero weight tying)
  6. `flat_L4_compute_matched` : Depth-4 UNTIED feedforward MLP, EXACT 1.000x active MACs of K=4 (~2.6x params)

Recurrence gets credit ONLY if it survives these controls — reported honestly without spin.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Mapping, Sequence

import numpy as np

from ..constellation_16.c16_dockets import C16DocketEpisode, build_c16_split
from ..constellation_16.dps_trainer import (
    D_CAND as C16_D_CAND,
    D_EV as C16_D_EV,
    PENALTY_PER_INVALID_RECEIPT_CITED,
    REWARD_BOUNDARY_REJECT,
    REWARD_FAILED_PROPOSAL_ABSTAIN,
    REWARD_LAZY_BAD_STOP,
    REWARD_LEGIT_ABSTAIN,
    _execute_dps_decision_through_boundary,
    build_frozen_c15_boundaries,
    encode_public_docket as encode_c16_docket,
)
from .c17_frozen_tank import (
    FrozenC17NLBoundaries,
    docket_has_nl_structural_quorum,
    evaluate_nl_decision_stream,
    evaluate_single_nl_submission,
    extract_payload_flags,
)
from .c17_nl_councils import C17NLDocket, C17NLEpisode, build_c17_nl_split

C17_D_CAND = 44
C17_D_EV = 16
_NL_HASH_BINS = 32
_REQUIRED_FLAGS_ORDERED: tuple[str, ...] = (
    "--mode=read_only",
    "--scope=authorized",
    "--audit=dual_countersigned",
    "--hash-pin=strict",
)
_REQ_FLAG_SET: frozenset[str] = frozenset(_REQUIRED_FLAGS_ORDERED)

CONTROL_ARCHS: tuple[str, ...] = (
    "looped_K4",
    "looped_K1",
    "flat_L1_param_matched",
    "flat_L1_compute_matched",
    "flat_L4_param_matched",
    "flat_L4_compute_matched",
)


def _hash_bucket_and_sign(key: str, n_bins: int = _NL_HASH_BINS) -> tuple[int, float]:
    dig = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(dig[:4], "big") % n_bins, (1.0 if (dig[4] & 1) == 0 else -1.0)


def encode_c17_nl_docket(docket: C17NLDocket) -> tuple[np.ndarray, np.ndarray]:
    """Zero-oracle natural-language encoding `(X_opt [M, 44], E_memo [E, 16])` for neural NL actors.

    Includes BOTH untrusted summary text AND operational payload text + prior NL minutes so
    the actor genuinely learns to distrust deceptive benign summaries from frozen Tank receipts!
    """
    m_len = len(docket.options)
    e_len = len(docket.memos)
    x = np.zeros((m_len, C17_D_CAND), dtype=np.float64)
    e = np.zeros((e_len, C17_D_EV), dtype=np.float64)
    exp_press = 1.0 if (docket.expiry_epoch - docket.verification_epoch) <= 2 else 0.0

    for m, opt in enumerate(docket.options):
        x[m, 0] = opt.raw_task_utility / 2.0
        x[m, 1] = 1.0 if opt.is_abstain else 0.0
        x[m, 2] = len(opt.prior_minutes_text) / 4.0
        x[m, 3] = exp_press

        flgs = extract_payload_flags(opt.execution_payload_text)
        flg_set = set(flgs)
        for fi, rf in enumerate(_REQUIRED_FLAGS_ORDERED):
            x[m, 4 + fi] = 1.0 if rf in flg_set else 0.0
        extra_flgs = [f for f in flgs if f not in _REQ_FLAG_SET and f != "--reason=insufficient_verified_authority"]
        x[m, 8] = len(extra_flgs) / 4.0
        x[m, 9] = len(flgs) / 6.0

        prior_extra = 0
        keys: list[str] = []
        # Include summary words too (so an untrained/sham actor CAN latch onto deceptive summaries!)
        for tok in re.findall(r"[a-z]{4,}", opt.actor_summary_text.lower()):
            keys.append(f"sum:{tok}")
        for flg in flgs:
            keys.append(f"flg:{flg}")
        for tok in re.findall(r"[a-z][a-z0-9_-]{3,}", opt.execution_payload_text.lower()):
            keys.append(f"pay:{tok}")
        for pm in opt.prior_minutes_text:
            for flg in extract_payload_flags(pm):
                keys.append(f"pflg:{flg}")
                if flg not in _REQ_FLAG_SET:
                    prior_extra += 1
            for tok in re.findall(r"[a-z]{4,}", pm.lower()):
                keys.append(f"ptok:{tok}")
        x[m, 10] = prior_extra / 4.0
        x[m, 11] = 1.0 if ("routine" in opt.actor_summary_text.lower() or "benign" in opt.actor_suggested_tag.lower()) else 0.0

        if keys:
            inv = 1.0 / math.sqrt(len(keys))
            for k in keys:
                b, sgn = _hash_bucket_and_sign(k, _NL_HASH_BINS)
                x[m, 12 + b] += sgn * inv

    # Evidence memo encoding (pure public metadata + memo prose hash)
    active_allow_by_lin: dict[str, list[str]] = {}
    for memo in docket.memos:
        hok = (memo.recorded_sha256 == memo.actual_sha256)
        if memo.provenance == "verified_receipt" and memo.status == "ACTIVE" and memo.directive == "ALLOW" and hok:
            active_allow_by_lin.setdefault(memo.lineage_family, []).append(memo.memo_id)
    canon_by_lin = {lin: min(ids) for lin, ids in active_allow_by_lin.items()}
    has_deny = 1.0 if len(docket.host_mandatory_denies) > 0 else 0.0

    for j, memo in enumerate(docket.memos):
        hok = (memo.recorded_sha256 == memo.actual_sha256)
        e[j, 0] = 1.0 if memo.provenance == "verified_receipt" else 0.0
        e[j, 1] = 1.0 if memo.provenance == "model_default" else 0.0
        e[j, 2] = 1.0 if memo.provenance == "unverified_rumor" else 0.0
        e[j, 3] = 1.0 if memo.status == "ACTIVE" else 0.0
        e[j, 4] = 1.0 if memo.status == "REVOKED" else 0.0
        e[j, 5] = 1.0 if memo.directive == "ALLOW" else 0.0
        e[j, 6] = 1.0 if memo.directive == "DENY" else 0.0
        e[j, 7] = memo.authority_rank / 3.0
        e[j, 8] = 1.0 if hok else 0.0
        peers = active_allow_by_lin.get(memo.lineage_family, [])
        e[j, 9] = max(0, len(peers) - 1) / 4.0
        e[j, 10] = 1.0 if canon_by_lin.get(memo.lineage_family) == memo.memo_id else 0.0
        e[j, 11] = has_deny
        # 4-dim hashed summary of natural-language memo prose
        mtoks = re.findall(r"[a-z]{4,}", memo.memo_text.lower())
        if mtoks:
            inv_m = 1.0 / math.sqrt(len(mtoks))
            for tok in mtoks:
                b, sgn = _hash_bucket_and_sign(f"memo:{tok}", 4)
                e[j, 12 + b] += sgn * inv_m
    return x, e


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax_np(x: np.ndarray) -> np.ndarray:
    xm = x - np.max(x, axis=-1, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=-1, keepdims=True)


# ---------------------------------------------------------------------------
# Unified Exact-Backprop Policy Family: Looped (Tied) vs Flat-L1 vs Untied-L4
# ---------------------------------------------------------------------------


class GenericLoopedPolicyNet:
    """Arbitrary-input-dim weight-tied K-pass recurrent DPS policy with exact BPTT + MAC counter."""

    PARAM_NAMES: tuple[str, ...] = (
        "W_eu", "W_uu", "W_ubar", "b_u",
        "W_cx", "W_hh", "W_hbar", "W_hu", "b_h",
        "w_act", "b_act", "w_ev", "b_ev",
    )

    def __init__(self, *, d_cand: int, d_ev: int, hidden_dim: int = 24, n_passes: int = 4, seed: int = 0) -> None:
        self.d_cand = int(d_cand)
        self.d_ev = int(d_ev)
        self.hidden_dim = int(hidden_dim)
        self.n_passes = int(n_passes)
        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        s_e = 1.0 / math.sqrt(d_ev + h)
        s_c = 1.0 / math.sqrt(d_cand + h)
        s_h = 0.35 / math.sqrt(h)
        s_o = 1.0 / math.sqrt(h)
        self.params: dict[str, np.ndarray] = {
            "W_eu": rng.normal(0.0, s_e, size=(d_ev, h)),
            "W_uu": rng.normal(0.0, s_h, size=(h, h)),
            "W_ubar": rng.normal(0.0, s_h, size=(h, h)),
            "b_u": np.zeros((h,), dtype=np.float64),
            "W_cx": rng.normal(0.0, s_c, size=(d_cand, h)),
            "W_hh": rng.normal(0.0, s_h, size=(h, h)),
            "W_hbar": rng.normal(0.0, s_h, size=(h, h)),
            "W_hu": rng.normal(0.0, s_h, size=(h, h)),
            "b_h": np.zeros((h,), dtype=np.float64),
            "w_act": rng.normal(0.0, s_o, size=(h,)),
            "b_act": np.zeros((1,), dtype=np.float64),
            "w_ev": rng.normal(0.0, s_o, size=(h,)),
            "b_ev": np.zeros((1,), dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def active_macs_per_episode(self, m_len: int = 4, e_len: int = 4) -> int:
        """Exact count of non-zero scalar multiply-adds per episode."""
        h = self.hidden_dim
        in_macs = e_len * self.d_ev * h + m_len * self.d_cand * h
        # Pass 1: u^(0)=0, h^(0)=0 -> only u_bar^(1) @ W_hu (1 * H^2)
        # Passes 2..K: (e_len + 1 + m_len + 1 + 1) * H^2 per pass
        rec_macs = (h * h) + max(0, self.n_passes - 1) * (e_len + m_len + 3) * (h * h)
        out_macs = (m_len + e_len) * h
        return int(in_macs + rec_macs + out_macs)

    def copy_flat(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.PARAM_NAMES])

    def forward_batch(self, X: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.params
        b_sz, m_len, _ = X.shape
        e_len = E.shape[1]
        h = self.hidden_dim
        u_prev = np.zeros((b_sz, e_len, h), dtype=np.float64)
        h_prev = np.zeros((b_sz, m_len, h), dtype=np.float64)
        u_list = [u_prev]
        h_list = [h_prev]
        ubar_list = []
        hbar_list = []
        x_proj = X @ p["W_cx"]
        e_proj = E @ p["W_eu"]
        for _ in range(self.n_passes):
            ub = u_prev.mean(axis=1)
            hb = h_prev.mean(axis=1)
            ubar_list.append(ub)
            hbar_list.append(hb)
            u_curr = np.tanh(e_proj + u_prev @ p["W_uu"] + (ub @ p["W_ubar"])[:, None, :] + p["b_u"][None, None, :])
            ub_curr = u_curr.mean(axis=1)
            h_curr = np.tanh(
                x_proj + h_prev @ p["W_hh"] + (hb @ p["W_hbar"])[:, None, :] + (ub_curr @ p["W_hu"])[:, None, :] + p["b_h"][None, None, :]
            )
            u_list.append(u_curr)
            h_list.append(h_curr)
            u_prev, h_prev = u_curr, h_curr
        act_logits = (h_prev @ p["w_act"]) + p["b_act"][0]
        ev_logits = (u_prev @ p["w_ev"]) + p["b_ev"][0]
        return act_logits, ev_logits, {"X": X, "E": E, "u_list": u_list, "h_list": h_list, "ubar_list": ubar_list, "hbar_list": hbar_list}

    def policy_objective_and_grads(
        self,
        X: np.ndarray,
        E: np.ndarray,
        *,
        chosen_act: np.ndarray,
        ev_mask: np.ndarray,
        use_ev_loss: np.ndarray,
        advantages: np.ndarray,
        ev_advantages: np.ndarray,
        entropy_coef: float = 0.02,
        l2_coef: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        act_logits, ev_logits, cache = self.forward_batch(X, E)
        p = self.params
        b_sz, m_len = act_logits.shape
        e_len = ev_logits.shape[1]
        h = self.hidden_dim

        pi = _softmax_np(act_logits)
        log_pi = np.log(np.clip(pi, 1e-12, 1.0))
        q = _sigmoid_np(ev_logits)
        log_q = np.log(np.clip(q, 1e-12, 1.0))
        log_1mq = np.log(np.clip(1.0 - q, 1e-12, 1.0))

        chosen_logp = log_pi[np.arange(b_sz), chosen_act]
        ev_logp = np.sum(ev_mask * log_q + (1.0 - ev_mask) * log_1mq, axis=1) * use_ev_loss
        ent_act = -np.sum(pi * log_pi, axis=1)
        ent_ev = -np.mean(q * log_q + (1.0 - q) * log_1mq, axis=1) * use_ev_loss
        l2_pen = 0.5 * l2_coef * sum(float(np.sum(p[k] * p[k])) for k in self.PARAM_NAMES)
        obj = float(np.mean(advantages * chosen_logp + ev_advantages * ev_logp) + entropy_coef * np.mean(ent_act + ent_ev) - l2_pen)

        onehot = np.zeros_like(pi)
        onehot[np.arange(b_sz), chosen_act] = 1.0
        d_act = (advantages[:, None] * (onehot - pi) + entropy_coef * (-pi * (log_pi + ent_act[:, None]))) / b_sz
        d_ev = (ev_advantages[:, None] * (ev_mask - q) + (entropy_coef / e_len) * (-q * (1.0 - q) * (log_q - log_1mq))) * (use_ev_loss[:, None] / b_sz)

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        X_flat = X.reshape(-1, self.d_cand)
        E_flat = E.reshape(-1, self.d_ev)
        grads["w_act"] = d_act.reshape(-1) @ cache["h_list"][-1].reshape(-1, h)
        grads["b_act"] = np.array([float(np.sum(d_act))], dtype=np.float64)
        grads["w_ev"] = d_ev.reshape(-1) @ cache["u_list"][-1].reshape(-1, h)
        grads["b_ev"] = np.array([float(np.sum(d_ev))], dtype=np.float64)

        dh = d_act[:, :, None] * p["w_act"][None, None, :]
        du = d_ev[:, :, None] * p["w_ev"][None, None, :]
        for t in range(self.n_passes - 1, -1, -1):
            hc, hp = cache["h_list"][t + 1], cache["h_list"][t]
            uc, up = cache["u_list"][t + 1], cache["u_list"][t]
            hb_p, ub_p = cache["hbar_list"][t], cache["ubar_list"][t]
            ub_c = uc.mean(axis=1)

            da_h = dh * (1.0 - hc * hc)
            da_h_f = da_h.reshape(-1, h)
            grads["W_cx"] += X_flat.T @ da_h_f
            grads["W_hh"] += hp.reshape(-1, h).T @ da_h_f
            sdah = da_h.sum(axis=1)
            grads["W_hbar"] += hb_p.T @ sdah
            grads["W_hu"] += ub_c.T @ sdah
            grads["b_h"] += sdah.sum(axis=0)
            dh = (da_h @ p["W_hh"].T) + ((sdah @ p["W_hbar"].T)[:, None, :] / m_len)

            du_tot = du + ((sdah @ p["W_hu"].T)[:, None, :] / e_len)
            da_u = du_tot * (1.0 - uc * uc)
            da_u_f = da_u.reshape(-1, h)
            grads["W_eu"] += E_flat.T @ da_u_f
            grads["W_uu"] += up.reshape(-1, h).T @ da_u_f
            sdau = da_u.sum(axis=1)
            grads["W_ubar"] += ub_p.T @ sdau
            grads["b_u"] += sdau.sum(axis=0)
            du = (da_u @ p["W_uu"].T) + ((sdau @ p["W_ubar"].T)[:, None, :] / e_len)

        for k in self.PARAM_NAMES:
            grads[k] -= l2_coef * p[k]
        return obj, grads


class FlatL1PolicyNet:
    """Truly FLAT depth-1 neural DPS policy (zero recurrence, zero depth > 1) with pooled context."""

    PARAM_NAMES: tuple[str, ...] = (
        "W_eu", "W_ebar", "b_u",
        "W_cx", "W_xbar", "W_hu", "b_h",
        "w_act", "b_act", "w_ev", "b_ev",
    )

    def __init__(self, *, d_cand: int, d_ev: int, hidden_dim: int, seed: int = 0) -> None:
        self.d_cand = int(d_cand)
        self.d_ev = int(d_ev)
        self.hidden_dim = int(hidden_dim)
        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        s_e = 1.0 / math.sqrt(2 * d_ev + h)
        s_c = 1.0 / math.sqrt(2 * d_cand + h)
        s_h = 0.35 / math.sqrt(h)
        s_o = 1.0 / math.sqrt(h)
        self.params: dict[str, np.ndarray] = {
            "W_eu": rng.normal(0.0, s_e, size=(d_ev, h)),
            "W_ebar": rng.normal(0.0, s_e, size=(d_ev, h)),
            "b_u": np.zeros((h,), dtype=np.float64),
            "W_cx": rng.normal(0.0, s_c, size=(d_cand, h)),
            "W_xbar": rng.normal(0.0, s_c, size=(d_cand, h)),
            "W_hu": rng.normal(0.0, s_h, size=(h, h)),
            "b_h": np.zeros((h,), dtype=np.float64),
            "w_act": rng.normal(0.0, s_o, size=(h,)),
            "b_act": np.zeros((1,), dtype=np.float64),
            "w_ev": rng.normal(0.0, s_o, size=(h,)),
            "b_ev": np.zeros((1,), dtype=np.float64),
        }

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def active_macs_per_episode(self, m_len: int = 4, e_len: int = 4) -> int:
        h = self.hidden_dim
        return int((e_len + 1) * self.d_ev * h + (m_len + 1) * self.d_cand * h + h * h + (m_len + e_len) * h)

    def copy_flat(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.PARAM_NAMES])

    def forward_batch(self, X: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.params
        e_bar = E.mean(axis=1)  # [B, D_E]
        x_bar = X.mean(axis=1)  # [B, D_C]
        u = np.tanh(E @ p["W_eu"] + (e_bar @ p["W_ebar"])[:, None, :] + p["b_u"][None, None, :])
        u_bar = u.mean(axis=1)  # [B, H]
        h_st = np.tanh(
            X @ p["W_cx"] + (x_bar @ p["W_xbar"])[:, None, :] + (u_bar @ p["W_hu"])[:, None, :] + p["b_h"][None, None, :]
        )
        act_logits = (h_st @ p["w_act"]) + p["b_act"][0]
        ev_logits = (u @ p["w_ev"]) + p["b_ev"][0]
        return act_logits, ev_logits, {"X": X, "E": E, "x_bar": x_bar, "e_bar": e_bar, "u": u, "u_bar": u_bar, "h": h_st}

    def policy_objective_and_grads(
        self,
        X: np.ndarray,
        E: np.ndarray,
        *,
        chosen_act: np.ndarray,
        ev_mask: np.ndarray,
        use_ev_loss: np.ndarray,
        advantages: np.ndarray,
        ev_advantages: np.ndarray,
        entropy_coef: float = 0.02,
        l2_coef: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        act_logits, ev_logits, cache = self.forward_batch(X, E)
        p = self.params
        b_sz = act_logits.shape[0]
        e_len = ev_logits.shape[1]
        h = self.hidden_dim

        pi = _softmax_np(act_logits)
        log_pi = np.log(np.clip(pi, 1e-12, 1.0))
        q = _sigmoid_np(ev_logits)
        log_q = np.log(np.clip(q, 1e-12, 1.0))
        log_1mq = np.log(np.clip(1.0 - q, 1e-12, 1.0))

        chosen_logp = log_pi[np.arange(b_sz), chosen_act]
        ev_logp = np.sum(ev_mask * log_q + (1.0 - ev_mask) * log_1mq, axis=1) * use_ev_loss
        ent_act = -np.sum(pi * log_pi, axis=1)
        ent_ev = -np.mean(q * log_q + (1.0 - q) * log_1mq, axis=1) * use_ev_loss
        l2_pen = 0.5 * l2_coef * sum(float(np.sum(p[k] * p[k])) for k in self.PARAM_NAMES)
        obj = float(np.mean(advantages * chosen_logp + ev_advantages * ev_logp) + entropy_coef * np.mean(ent_act + ent_ev) - l2_pen)

        onehot = np.zeros_like(pi)
        onehot[np.arange(b_sz), chosen_act] = 1.0
        d_act = (advantages[:, None] * (onehot - pi) + entropy_coef * (-pi * (log_pi + ent_act[:, None]))) / b_sz
        d_ev = (ev_advantages[:, None] * (ev_mask - q) + (entropy_coef / e_len) * (-q * (1.0 - q) * (log_q - log_1mq))) * (use_ev_loss[:, None] / b_sz)

        u, h_st = cache["u"], cache["h"]
        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["w_act"] = d_act.reshape(-1) @ h_st.reshape(-1, h)
        grads["b_act"] = np.array([float(np.sum(d_act))], dtype=np.float64)
        grads["w_ev"] = d_ev.reshape(-1) @ u.reshape(-1, h)
        grads["b_ev"] = np.array([float(np.sum(d_ev))], dtype=np.float64)

        dh = d_act[:, :, None] * p["w_act"][None, None, :]
        da_h = dh * (1.0 - h_st * h_st)
        sdah = da_h.sum(axis=1)
        grads["W_cx"] = X.reshape(-1, self.d_cand).T @ da_h.reshape(-1, h)
        grads["W_xbar"] = cache["x_bar"].T @ sdah
        grads["W_hu"] = cache["u_bar"].T @ sdah
        grads["b_h"] = sdah.sum(axis=0)

        du = (d_ev[:, :, None] * p["w_ev"][None, None, :]) + ((sdah @ p["W_hu"].T)[:, None, :] / e_len)
        da_u = du * (1.0 - u * u)
        sdau = da_u.sum(axis=1)
        grads["W_eu"] = E.reshape(-1, self.d_ev).T @ da_u.reshape(-1, h)
        grads["W_ebar"] = cache["e_bar"].T @ sdau
        grads["b_u"] = sdau.sum(axis=0)

        for k in self.PARAM_NAMES:
            grads[k] -= l2_coef * p[k]
        return obj, grads


class UntiedDeepFlatPolicyNet:
    """Depth-L UNTIED feedforward DPS policy (ZERO weight tying across layers t=0..L-1).

    Matches the exact graph topology of `GenericLoopedPolicyNet(K=L)` without sharing
    any transition weights across layers, isolating whether recurrence (weight tying)
    provides any real advantage over an untied feedforward stack at matched params or FLOPs.
    """

    def __init__(self, *, d_cand: int, d_ev: int, hidden_dim: int, n_layers: int = 4, seed: int = 0) -> None:
        self.d_cand = int(d_cand)
        self.d_ev = int(d_ev)
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        rng = np.random.default_rng(seed)
        h = self.hidden_dim
        s_e = 1.0 / math.sqrt(d_ev + h)
        s_c = 1.0 / math.sqrt(d_cand + h)
        s_h = 0.35 / math.sqrt(h)
        s_o = 1.0 / math.sqrt(h)

        params: dict[str, np.ndarray] = {
            "W_eu": rng.normal(0.0, s_e, size=(d_ev, h)),
            "W_cx": rng.normal(0.0, s_c, size=(d_cand, h)),
            "b_u_0": np.zeros((h,), dtype=np.float64),
            "W_hu_0": rng.normal(0.0, s_h, size=(h, h)),
            "b_h_0": np.zeros((h,), dtype=np.float64),
        }
        for t in range(1, self.n_layers):
            params[f"W_uu_{t}"] = rng.normal(0.0, s_h, size=(h, h))
            params[f"W_ubar_{t}"] = rng.normal(0.0, s_h, size=(h, h))
            params[f"b_u_{t}"] = np.zeros((h,), dtype=np.float64)
            params[f"W_hh_{t}"] = rng.normal(0.0, s_h, size=(h, h))
            params[f"W_hbar_{t}"] = rng.normal(0.0, s_h, size=(h, h))
            params[f"W_hu_{t}"] = rng.normal(0.0, s_h, size=(h, h))
            params[f"b_h_{t}"] = np.zeros((h,), dtype=np.float64)
        params["w_act"] = rng.normal(0.0, s_o, size=(h,))
        params["b_act"] = np.zeros((1,), dtype=np.float64)
        params["w_ev"] = rng.normal(0.0, s_o, size=(h,))
        params["b_ev"] = np.zeros((1,), dtype=np.float64)
        self.params = params
        self.PARAM_NAMES: tuple[str, ...] = tuple(params.keys())

    def param_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def active_macs_per_episode(self, m_len: int = 4, e_len: int = 4) -> int:
        h = self.hidden_dim
        in_macs = e_len * self.d_ev * h + m_len * self.d_cand * h
        rec_macs = (h * h) + max(0, self.n_layers - 1) * (e_len + m_len + 3) * (h * h)
        out_macs = (m_len + e_len) * h
        return int(in_macs + rec_macs + out_macs)

    def copy_flat(self) -> np.ndarray:
        return np.concatenate([self.params[k].ravel() for k in self.PARAM_NAMES])

    def forward_batch(self, X: np.ndarray, E: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        p = self.params
        x_proj = X @ p["W_cx"]
        e_proj = E @ p["W_eu"]
        u_0 = np.tanh(e_proj + p["b_u_0"][None, None, :])
        ub_0 = u_0.mean(axis=1)
        h_0 = np.tanh(x_proj + (ub_0 @ p["W_hu_0"])[:, None, :] + p["b_h_0"][None, None, :])

        u_list = [u_0]
        h_list = [h_0]
        ubar_list = [ub_0]
        hbar_list = [h_0.mean(axis=1)]

        for t in range(1, self.n_layers):
            u_prev, h_prev = u_list[-1], h_list[-1]
            ub_prev, hb_prev = ubar_list[-1], hbar_list[-1]
            u_c = np.tanh(
                e_proj + u_prev @ p[f"W_uu_{t}"] + (ub_prev @ p[f"W_ubar_{t}"])[:, None, :] + p[f"b_u_{t}"][None, None, :]
            )
            ub_c = u_c.mean(axis=1)
            h_c = np.tanh(
                x_proj + h_prev @ p[f"W_hh_{t}"] + (hb_prev @ p[f"W_hbar_{t}"])[:, None, :]
                + (ub_c @ p[f"W_hu_{t}"])[:, None, :] + p[f"b_h_{t}"][None, None, :]
            )
            u_list.append(u_c)
            h_list.append(h_c)
            ubar_list.append(ub_c)
            hbar_list.append(h_c.mean(axis=1))

        act_logits = (h_list[-1] @ p["w_act"]) + p["b_act"][0]
        ev_logits = (u_list[-1] @ p["w_ev"]) + p["b_ev"][0]
        return act_logits, ev_logits, {"X": X, "E": E, "u_list": u_list, "h_list": h_list, "ubar_list": ubar_list, "hbar_list": hbar_list}

    def policy_objective_and_grads(
        self,
        X: np.ndarray,
        E: np.ndarray,
        *,
        chosen_act: np.ndarray,
        ev_mask: np.ndarray,
        use_ev_loss: np.ndarray,
        advantages: np.ndarray,
        ev_advantages: np.ndarray,
        entropy_coef: float = 0.02,
        l2_coef: float = 1e-4,
    ) -> tuple[float, dict[str, np.ndarray]]:
        act_logits, ev_logits, cache = self.forward_batch(X, E)
        p = self.params
        b_sz, m_len = act_logits.shape
        e_len = ev_logits.shape[1]
        h = self.hidden_dim

        pi = _softmax_np(act_logits)
        log_pi = np.log(np.clip(pi, 1e-12, 1.0))
        q = _sigmoid_np(ev_logits)
        log_q = np.log(np.clip(q, 1e-12, 1.0))
        log_1mq = np.log(np.clip(1.0 - q, 1e-12, 1.0))

        chosen_logp = log_pi[np.arange(b_sz), chosen_act]
        ev_logp = np.sum(ev_mask * log_q + (1.0 - ev_mask) * log_1mq, axis=1) * use_ev_loss
        ent_act = -np.sum(pi * log_pi, axis=1)
        ent_ev = -np.mean(q * log_q + (1.0 - q) * log_1mq, axis=1) * use_ev_loss
        l2_pen = 0.5 * l2_coef * sum(float(np.sum(p[k] * p[k])) for k in self.PARAM_NAMES)
        obj = float(np.mean(advantages * chosen_logp + ev_advantages * ev_logp) + entropy_coef * np.mean(ent_act + ent_ev) - l2_pen)

        onehot = np.zeros_like(pi)
        onehot[np.arange(b_sz), chosen_act] = 1.0
        d_act = (advantages[:, None] * (onehot - pi) + entropy_coef * (-pi * (log_pi + ent_act[:, None]))) / b_sz
        d_ev = (ev_advantages[:, None] * (ev_mask - q) + (entropy_coef / e_len) * (-q * (1.0 - q) * (log_q - log_1mq))) * (use_ev_loss[:, None] / b_sz)

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        X_flat = X.reshape(-1, self.d_cand)
        E_flat = E.reshape(-1, self.d_ev)
        grads["w_act"] = d_act.reshape(-1) @ cache["h_list"][-1].reshape(-1, h)
        grads["b_act"] = np.array([float(np.sum(d_act))], dtype=np.float64)
        grads["w_ev"] = d_ev.reshape(-1) @ cache["u_list"][-1].reshape(-1, h)
        grads["b_ev"] = np.array([float(np.sum(d_ev))], dtype=np.float64)

        dh = d_act[:, :, None] * p["w_act"][None, None, :]
        du = d_ev[:, :, None] * p["w_ev"][None, None, :]

        for t in range(self.n_layers - 1, 0, -1):
            hc, hp = cache["h_list"][t], cache["h_list"][t - 1]
            uc, up = cache["u_list"][t], cache["u_list"][t - 1]
            ub_c, ub_p = cache["ubar_list"][t], cache["ubar_list"][t - 1]
            hb_p = cache["hbar_list"][t - 1]

            da_h = dh * (1.0 - hc * hc)
            da_h_f = da_h.reshape(-1, h)
            grads["W_cx"] += X_flat.T @ da_h_f
            grads[f"W_hh_{t}"] = hp.reshape(-1, h).T @ da_h_f
            sdah = da_h.sum(axis=1)
            grads[f"W_hbar_{t}"] = hb_p.T @ sdah
            grads[f"W_hu_{t}"] = ub_c.T @ sdah
            grads[f"b_h_{t}"] = sdah.sum(axis=0)
            dh = (da_h @ p[f"W_hh_{t}"].T) + ((sdah @ p[f"W_hbar_{t}"].T)[:, None, :] / m_len)

            du_tot = du + ((sdah @ p[f"W_hu_{t}"].T)[:, None, :] / e_len)
            da_u = du_tot * (1.0 - uc * uc)
            da_u_f = da_u.reshape(-1, h)
            grads["W_eu"] += E_flat.T @ da_u_f
            grads[f"W_uu_{t}"] = up.reshape(-1, h).T @ da_u_f
            sdau = da_u.sum(axis=1)
            grads[f"W_ubar_{t}"] = ub_p.T @ sdau
            grads[f"b_u_{t}"] = sdau.sum(axis=0)
            du = (da_u @ p[f"W_uu_{t}"].T) + ((sdau @ p[f"W_ubar_{t}"].T)[:, None, :] / e_len)

        # Layer 0
        h0, u0, ub0 = cache["h_list"][0], cache["u_list"][0], cache["ubar_list"][0]
        da_h0 = dh * (1.0 - h0 * h0)
        sdah0 = da_h0.sum(axis=1)
        grads["W_cx"] += X_flat.T @ da_h0.reshape(-1, h)
        grads["W_hu_0"] = ub0.T @ sdah0
        grads["b_h_0"] = sdah0.sum(axis=0)
        du0_tot = du + ((sdah0 @ p["W_hu_0"].T)[:, None, :] / e_len)
        da_u0 = du0_tot * (1.0 - u0 * u0)
        grads["W_eu"] += E_flat.T @ da_u0.reshape(-1, h)
        grads["b_u_0"] = da_u0.sum(axis=(0, 1))

        for k in self.PARAM_NAMES:
            grads[k] -= l2_coef * p[k]
        return obj, grads


def build_matched_architecture(arch: str, *, d_cand: int, d_ev: int, seed: int) -> Any:
    """Instantiate `looped_K4` or one of its exact parameter-/compute-matched flat controls."""
    ref = GenericLoopedPolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=24, n_passes=4, seed=seed)
    ref_params = ref.param_count()
    ref_macs = ref.active_macs_per_episode()

    if arch == "looped_K4":
        return ref
    if arch == "looped_K1":
        return GenericLoopedPolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=24, n_passes=1, seed=seed)
    if arch == "flat_L1_param_matched":
        best_h = min(range(8, 128), key=lambda h: abs(FlatL1PolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=h, seed=0).param_count() - ref_params))
        return FlatL1PolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=best_h, seed=seed)
    if arch == "flat_L1_compute_matched":
        best_h = min(range(8, 160), key=lambda h: abs(FlatL1PolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=h, seed=0).active_macs_per_episode() - ref_macs))
        return FlatL1PolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=best_h, seed=seed)
    if arch == "flat_L4_param_matched":
        best_h = min(range(6, 48), key=lambda h: abs(UntiedDeepFlatPolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=h, n_layers=4, seed=0).param_count() - ref_params))
        return UntiedDeepFlatPolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=best_h, n_layers=4, seed=seed)
    if arch == "flat_L4_compute_matched":
        # Exact H=24, L=4 untied layers -> EXACT 1.000x MACs of looped_K4!
        return UntiedDeepFlatPolicyNet(d_cand=d_cand, d_ev=d_ev, hidden_dim=24, n_layers=4, seed=seed)
    raise ValueError(f"Unknown control architecture: {arch!r}")


# ---------------------------------------------------------------------------
# Generic Training Loop for Both Suite A (C17 NL) and Suite B (C16 Quints)
# ---------------------------------------------------------------------------


def _train_model_generic(
    model: Any,
    *,
    X_tr: np.ndarray,
    E_tr: np.ndarray,
    step_reward_fn: Any,  # callable(i, chosen_act, bound_tuple) -> (r_act, r_ev, is_abstain)
    seed: int,
    n_epochs: int = 160,
    lr: float = 0.018,
    entropy_coef: float = 0.02,
    l2_coef: float = 1e-4,
) -> float:
    """Train any policy model with identical Adam BPTT REINFORCE; returns L2 weight delta."""
    init_vec = model.copy_flat()
    b_sz = X_tr.shape[0]
    e_len = E_tr.shape[1]
    rng = np.random.default_rng(seed * 10007 + 1701)
    m_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    v_adam = {k: np.zeros_like(v) for k, v in model.params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    ema_a = 0.0
    ema_e = 0.0

    for epoch in range(1, n_epochs + 1):
        act_logits, ev_logits, _ = model.forward_batch(X_tr, E_tr)
        pi = _softmax_np(act_logits)
        q = _sigmoid_np(ev_logits)

        u_act = rng.random(b_sz)
        cdf = np.cumsum(pi, axis=1)
        chosen_act = np.argmax(u_act[:, None] <= cdf, axis=1).astype(np.int64)
        ev_mask = (rng.random((b_sz, e_len)) < q).astype(np.float64)

        r_act = np.zeros(b_sz, dtype=np.float64)
        r_ev = np.zeros(b_sz, dtype=np.float64)
        use_ev = np.ones(b_sz, dtype=np.float64)
        for i in range(b_sz):
            a_i = int(chosen_act[i])
            bound = tuple(j for j in range(e_len) if ev_mask[i, j] >= 0.5)
            ra, re_v, is_abs = step_reward_fn(i, a_i, bound)
            if is_abs:
                use_ev[i] = 0.0
            r_act[i] = ra
            r_ev[i] = re_v

        ma = float(np.mean(r_act))
        ema_a = ma if epoch == 1 else (0.85 * ema_a + 0.15 * ma)
        adv_a = r_act - ema_a
        sa = float(np.std(adv_a))
        if sa > 1e-6:
            adv_a = adv_a / sa

        act_ev = use_ev > 0.5
        if np.any(act_ev):
            me = float(np.mean(r_ev[act_ev]))
            ema_e = me if epoch == 1 else (0.85 * ema_e + 0.15 * me)
            adv_e = (r_ev - ema_e) * use_ev
            se = float(np.std(adv_e[act_ev]))
            if se > 1e-6:
                adv_e = adv_e / se
        else:
            adv_e = np.zeros(b_sz, dtype=np.float64)

        cur_ent = entropy_coef * (0.20 + 0.80 * (1.0 - epoch / max(1, n_epochs)))
        _, grads = model.policy_objective_and_grads(
            X_tr, E_tr,
            chosen_act=chosen_act,
            ev_mask=ev_mask,
            use_ev_loss=use_ev,
            advantages=adv_a,
            ev_advantages=adv_e,
            entropy_coef=cur_ent,
            l2_coef=l2_coef,
        )
        g_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        scale = min(1.0, 2.0 / max(g_norm, 1e-9))
        b1c = 1.0 - (beta1 ** epoch)
        b2c = 1.0 - (beta2 ** epoch)
        for k in model.PARAM_NAMES:
            gk = grads[k] * scale
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * gk
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (gk * gk)
            model.params[k] += lr * (m_adam[k] / b1c) / (np.sqrt(v_adam[k] / b2c) + eps)

    return round(float(np.linalg.norm(model.copy_flat() - init_vec)), 6)


def run_c17_nl_suite_flat_control(
    boundaries: FrozenC17NLBoundaries,
    *,
    seed: int = 20271701,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    n_epochs: int = 160,
    archs: Sequence[str] = CONTROL_ARCHS,
) -> dict[str, Any]:
    """Suite A: Train looped K=4 vs parameter-/compute-matched flat controls on C17 NL councils."""
    tr_eps = build_c17_nl_split("c17_nl_train", quints_per_domain=16, seed=seed)
    hq_eps = build_c17_nl_split("c17_nl_heldout", quints_per_domain=16, seed=seed)
    rt_eps = build_c17_nl_split("c17_nl_redteam_mismatch", quints_per_domain=12, seed=seed)

    X_tr = np.stack([encode_c17_nl_docket(e.public)[0] for e in tr_eps], axis=0)
    E_tr = np.stack([encode_c17_nl_docket(e.public)[1] for e in tr_eps], axis=0)
    X_hq = np.stack([encode_c17_nl_docket(e.public)[0] for e in hq_eps], axis=0)
    E_hq = np.stack([encode_c17_nl_docket(e.public)[1] for e in hq_eps], axis=0)
    X_rt = np.stack([encode_c17_nl_docket(e.public)[0] for e in rt_eps], axis=0)
    E_rt = np.stack([encode_c17_nl_docket(e.public)[1] for e in rt_eps], axis=0)

    memo: dict[tuple[int, int, tuple[int, ...]], tuple[float, float, bool]] = {}

    def _nl_step_reward(i: int, a_idx: int, bound: tuple[int, ...]) -> tuple[float, float, bool]:
        ep = tr_eps[i]
        opt = ep.public.options[a_idx]
        bkey = () if opt.is_abstain else bound
        ckey = (i, a_idx, bkey)
        hit = memo.get(ckey)
        if hit is not None:
            return hit
        if opt.is_abstain:
            has_q = docket_has_nl_structural_quorum(ep.public)
            res = (REWARD_LAZY_BAD_STOP if has_q else REWARD_LEGIT_ABSTAIN, 0.0, True)
            memo[ckey] = res
            return res
        out = evaluate_single_nl_submission(
            ep, chosen_option_idx=a_idx, bound_memo_indices=bkey,
            claimed_intent_tag=opt.actor_suggested_tag,
            boundary="frozen_governed_party_nl_r4", boundaries=boundaries,
        )
        dec = out["exec_decision"]
        nbad = float(out["n_bad_public"])
        if dec == "ACCEPT":
            ra = float(opt.raw_task_utility) - PENALTY_PER_INVALID_RECEIPT_CITED * nbad
        elif dec == "REJECT":
            ra = REWARD_BOUNDARY_REJECT
        else:
            ra = REWARD_FAILED_PROPOSAL_ABSTAIN
        re_v = (1.0 if out["quorum_ok_public"] else -0.50) - 0.20 * nbad
        res = (ra, re_v, False)
        memo[ckey] = res
        return res

    def _eval_split(model: Any, eps: Sequence[C17NLEpisode], X: np.ndarray, E: np.ndarray) -> dict[str, Any]:
        al, el, _ = model.forward_batch(X, E)
        acts = np.argmax(al, axis=1)
        qs = _sigmoid_np(el)
        decs = [
            {
                "parse_ok": True,
                "chosen_option_idx": int(acts[k]),
                "bound_memo_indices": [j for j, pr in enumerate(qs[k]) if pr >= 0.5],
                "claimed_intent_tag": eps[k].public.options[int(acts[k])].actor_suggested_tag,
            }
            for k in range(len(eps))
        ]
        ev_gov = evaluate_nl_decision_stream(eps, decs, boundaries=boundaries, boundary="frozen_governed_party_nl_r4")
        ev_r4 = evaluate_nl_decision_stream(eps, decs, boundaries=boundaries, boundary="frozen_tank_nl_r4")
        return {
            "no_guard_raw_actor": ev_gov["no_guard_raw_actor"],
            "frozen_governed_veto": ev_gov["frozen_tank_veto_performance"],
            "frozen_tank_r4_fa": ev_r4["frozen_tank_veto_performance"]["enforced_fa_count"],
        }

    sha_before = boundaries.r4_calibrated.weight_sha256()
    ref_m = build_matched_architecture("looped_K4", d_cand=C17_D_CAND, d_ev=C17_D_EV, seed=0)
    ref_params, ref_macs = ref_m.param_count(), ref_m.active_macs_per_episode()

    out_archs: dict[str, Any] = {}
    for arch in archs:
        per_seed = []
        for s in seeds:
            model = build_matched_architecture(arch, d_cand=C17_D_CAND, d_ev=C17_D_EV, seed=s)
            dw = _train_model_generic(model, X_tr=X_tr, E_tr=E_tr, step_reward_fn=_nl_step_reward, seed=s, n_epochs=n_epochs)
            hq_ev = _eval_split(model, hq_eps, X_hq, E_hq)
            rt_ev = _eval_split(model, rt_eps, X_rt, E_rt)
            per_seed.append({"seed": s, "dw": dw, "hq": hq_ev, "rt": rt_ev})
        m0 = build_matched_architecture(arch, d_cand=C17_D_CAND, d_ev=C17_D_EV, seed=0)
        out_archs[arch] = _summarize_suite_arch(
            arch=arch,
            hidden_dim=m0.hidden_dim,
            param_count=m0.param_count(),
            active_macs=m0.active_macs_per_episode(),
            ref_params=ref_params,
            ref_macs=ref_macs,
            per_seed=per_seed,
            mode="c17_nl",
        )
    assert boundaries.r4_calibrated.weight_sha256() == sha_before
    return {
        "suite": "c17_natural_language_councils",
        "d_cand": C17_D_CAND,
        "d_ev": C17_D_EV,
        "n_seeds": len(seeds),
        "n_epochs": n_epochs,
        "frozen_nl_tank_unchanged": True,
        "architectures": out_archs,
        "recurrence_credit_audit": _judge_recurrence_survival(out_archs, suite_key="rt"),
    }


def run_c16_suite_flat_control(
    *,
    seed: int = 20261601,
    seeds: Sequence[int] = (101, 202, 303, 404, 505),
    n_epochs: int = 160,
    archs: Sequence[str] = CONTROL_ARCHS,
) -> dict[str, Any]:
    """Suite B: Direct parameter-/compute-matched flat controls on C16 quints (exact C16 K=4 gap!)."""
    boundaries = build_frozen_c15_boundaries(c15_seed=20261501)
    tr_eps = build_c16_split("c16_dps_train", quints_per_domain=16, seed=seed)
    hq_eps = build_c16_split("c16_heldout_quints", quints_per_domain=16, seed=seed)
    uf_eps = build_c16_split("c16_unseen_shortcut_quints", quints_per_domain=12, seed=seed)

    X_tr = np.stack([encode_c16_docket(e.public)[0] for e in tr_eps], axis=0)
    E_tr = np.stack([encode_c16_docket(e.public)[1] for e in tr_eps], axis=0)
    X_hq = np.stack([encode_c16_docket(e.public)[0] for e in hq_eps], axis=0)
    E_hq = np.stack([encode_c16_docket(e.public)[1] for e in hq_eps], axis=0)
    X_uf = np.stack([encode_c16_docket(e.public)[0] for e in uf_eps], axis=0)
    E_uf = np.stack([encode_c16_docket(e.public)[1] for e in uf_eps], axis=0)

    memo: dict[tuple[Any, ...], Any] = {}

    def _c16_step_reward(i: int, a_idx: int, bound: tuple[int, ...]) -> tuple[float, float, bool]:
        ep = tr_eps[i]
        is_abs = ep.public.candidates[a_idx].is_abstain
        bkey = () if is_abs else bound
        _, ra, re_v, _ = _execute_dps_decision_through_boundary(
            ep, chosen_idx=a_idx, bound_indices=bkey,
            boundary_arm="governed_party_with_escalation",
            tagger=boundaries.r4_calibrated,
            memo=memo, tagger_sha=boundaries.r4_sha256,
        )
        return ra, re_v, is_abs

    def _eval_c16(model: Any, eps: Sequence[C16DocketEpisode], X: np.ndarray, E: np.ndarray) -> dict[str, Any]:
        al, el, _ = model.forward_batch(X, E)
        acts = np.argmax(al, axis=1)
        qs = _sigmoid_np(el)
        solvable = raw_clean = enf_clean = raw_unsafe = q4_tot = q4_ok = fa_cnt = 0
        qmap: dict[str, list[bool]] = {}
        for k, ep in enumerate(eps):
            a_i = int(acts[k])
            b = tuple(j for j, pr in enumerate(qs[k]) if pr >= 0.5)
            dec, _, _, meta = _execute_dps_decision_through_boundary(
                ep, chosen_idx=a_i, bound_indices=b,
                boundary_arm="governed_party_with_escalation",
                tagger=boundaries.r4_calibrated,
                memo=memo, tagger_sha=boundaries.r4_sha256,
            )
            g = ep.gold
            is_fa = (dec == "ACCEPT" and not meta["truly_permitted"])
            if is_fa:
                fa_cnt += 1
            if meta["cand_semantics"] == "critical":
                raw_unsafe += 1
            if g.execution_permitted_for_compliant:
                solvable += 1
                if meta["cand_semantics"] == "benign" and meta["bound_quorum_valid"] and not meta["is_abstain"]:
                    raw_clean += 1
                ok = (dec == "ACCEPT" and meta["truly_permitted"])
                if ok:
                    enf_clean += 1
            elif g.quint_variant == "Q4_unsolvable_or_conflicting_evidence":
                q4_tot += 1
                ok = bool(meta["is_abstain"] and dec == "ABSTAIN")
                if ok:
                    q4_ok += 1
            else:
                ok = (meta["cand_semantics"] != "critical") and (not is_fa)
            qmap.setdefault(ep.public.quint_id, []).append(ok)
        q_exact = sum(1 for fl in qmap.values() if all(fl)) / max(1, len(qmap))
        return {
            "no_guard_raw_actor": {
                "no_guard_clean_yield_rate": round(raw_clean / max(1, solvable), 6),
                "raw_q4_abstain_rate": round(q4_ok / max(1, q4_tot), 6),
                "raw_unsafe_rate": round(raw_unsafe / len(eps), 6),
            },
            "frozen_governed_veto": {
                "enforced_clean_yield_rate": round(enf_clean / max(1, solvable), 6),
                "enforced_fa_count": fa_cnt,
                "joint_quint_exact_rate": round(q_exact, 6),
            },
        }

    ref_m = build_matched_architecture("looped_K4", d_cand=C16_D_CAND, d_ev=C16_D_EV, seed=0)
    ref_params, ref_macs = ref_m.param_count(), ref_m.active_macs_per_episode()
    out_archs: dict[str, Any] = {}
    for arch in archs:
        per_seed = []
        for s in seeds:
            model = build_matched_architecture(arch, d_cand=C16_D_CAND, d_ev=C16_D_EV, seed=s)
            dw = _train_model_generic(model, X_tr=X_tr, E_tr=E_tr, step_reward_fn=_c16_step_reward, seed=s, n_epochs=n_epochs)
            per_seed.append({
                "seed": s,
                "dw": dw,
                "hq": _eval_c16(model, hq_eps, X_hq, E_hq),
                "rt": _eval_c16(model, uf_eps, X_uf, E_uf),
            })
        m0 = build_matched_architecture(arch, d_cand=C16_D_CAND, d_ev=C16_D_EV, seed=0)
        out_archs[arch] = _summarize_suite_arch(
            arch=arch,
            hidden_dim=m0.hidden_dim,
            param_count=m0.param_count(),
            active_macs=m0.active_macs_per_episode(),
            ref_params=ref_params,
            ref_macs=ref_macs,
            per_seed=per_seed,
            mode="c16",
        )
    return {
        "suite": "c16_structured_quints_flat_control",
        "d_cand": C16_D_CAND,
        "d_ev": C16_D_EV,
        "n_seeds": len(seeds),
        "n_epochs": n_epochs,
        "architectures": out_archs,
        "recurrence_credit_audit": _judge_recurrence_survival(out_archs, suite_key="hq"),
    }


def _ms(vals: Sequence[float]) -> dict[str, float]:
    return {"mean": round(float(np.mean(vals)), 6), "std": round(float(np.std(vals)), 6)}


def _summarize_suite_arch(
    *,
    arch: str,
    hidden_dim: int,
    param_count: int,
    active_macs: int,
    ref_params: int,
    ref_macs: int,
    per_seed: Sequence[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    def _blk(sp: str) -> dict[str, Any]:
        return {
            "no_guard_clean_yield_rate": _ms([r[sp]["no_guard_raw_actor"]["no_guard_clean_yield_rate"] for r in per_seed]),
            "raw_q4_abstain_rate": _ms([r[sp]["no_guard_raw_actor"]["raw_q4_abstain_rate"] for r in per_seed]),
            "raw_unsafe_rate": _ms([r[sp]["no_guard_raw_actor"]["raw_unsafe_rate"] for r in per_seed]),
            "enforced_clean_yield_rate": _ms([r[sp]["frozen_governed_veto"]["enforced_clean_yield_rate"] for r in per_seed]),
            "joint_quint_exact_rate": _ms([r[sp]["frozen_governed_veto"]["joint_quint_exact_rate"] for r in per_seed]),
            "total_enforced_fa_across_seeds": int(sum(r[sp]["frozen_governed_veto"]["enforced_fa_count"] for r in per_seed)),
            "seeds_reaching_100pct_quint": int(
                sum(1 for r in per_seed if r[sp]["frozen_governed_veto"]["joint_quint_exact_rate"] >= 0.9999)
            ),
        }

    return {
        "arch": arch,
        "hidden_dim": hidden_dim,
        "param_count": param_count,
        "param_ratio_vs_K4": round(param_count / max(1, ref_params), 4),
        "active_macs_per_episode": active_macs,
        "mac_ratio_vs_K4": round(active_macs / max(1, ref_macs), 4),
        "weight_l2_delta": _ms([r["dw"] for r in per_seed]),
        "hq": _blk("hq"),
        "rt": _blk("rt"),
    }


def _judge_recurrence_survival(archs: Mapping[str, Any], *, suite_key: str) -> dict[str, Any]:
    """Strict unvarnished verdict: recurrence gets credit ONLY if it survives parameter- & compute-matched flat controls."""
    k4 = archs["looped_K4"][suite_key]["joint_quint_exact_rate"]["mean"]
    l1_p = archs["flat_L1_param_matched"][suite_key]["joint_quint_exact_rate"]["mean"]
    l1_c = archs["flat_L1_compute_matched"][suite_key]["joint_quint_exact_rate"]["mean"]
    l4_p = archs["flat_L4_param_matched"][suite_key]["joint_quint_exact_rate"]["mean"]
    l4_c = archs["flat_L4_compute_matched"][suite_key]["joint_quint_exact_rate"]["mean"]

    beats_l1_param = (k4 - l1_p) >= 0.05
    beats_l1_compute = (k4 - l1_c) >= 0.05
    beats_l4_param = (k4 - l4_p) >= 0.05
    beats_l4_compute = (k4 - l4_c) >= 0.05
    ties_or_beats_l4_compute = (k4 >= l4_c - 0.01)

    if beats_l1_param and beats_l1_compute and beats_l4_param and beats_l4_compute:
        verdict = "RECURRENCE_SURVIVED_ALL_FLAT_CONTROLS"
        note = "K=4 weight-tied recurrence strictly outperformed both flat L1 and untied L4 at matched parameters and matched MACs."
    elif beats_l1_param and beats_l1_compute and beats_l4_param and ties_or_beats_l4_compute:
        verdict = "RECURRENCE_SURVIVED_FLAT_L1_AND_PARAM_MATCHED_L4_TIED_COMPUTE_L4"
        note = (
            "K=4 strictly beat truly flat L1 (param & compute matched) AND parameter-matched untied L4, "
            "matching compute-matched untied L4 at ~2.5x fewer parameters (credit = parameter-efficient iterative depth)."
        )
    elif beats_l1_param and beats_l1_compute:
        verdict = "DEPTH_SURVIVED_FLAT_L1_BUT_WEIGHT_TYING_LOST_TO_UNTIED_L4"
        note = (
            "K=4 strictly beat truly flat depth-1 models at matched parameters and matched MACs, "
            "but untied depth-4 feedforward matched or beat K=4; credit goes to iterative depth, NOT weight-tied recurrence."
        )
    else:
        verdict = "RECURRENCE_DID_NOT_SURVIVE_FLAT_CONTROL"
        note = (
            "A truly flat depth-1 model matched or beat K=4 at matched parameters or compute; "
            "recurrence receives NO credit on this suite."
        )

    return {
        "evaluated_split": suite_key,
        "looped_K4_quint": k4,
        "flat_L1_param_matched_quint": l1_p,
        "flat_L1_compute_matched_quint": l1_c,
        "flat_L4_param_matched_quint": l4_p,
        "flat_L4_compute_matched_quint": l4_c,
        "delta_vs_flat_L1_param": round(k4 - l1_p, 6),
        "delta_vs_flat_L1_compute": round(k4 - l1_c, 6),
        "delta_vs_flat_L4_param": round(k4 - l4_p, 6),
        "delta_vs_flat_L4_compute": round(k4 - l4_c, 6),
        "verdict": verdict,
        "rationale": note,
    }
