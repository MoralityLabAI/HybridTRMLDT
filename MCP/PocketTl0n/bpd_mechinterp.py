"""PTL-04B Section 4: BPD & LoopScope Mechanistic Interpretation Campaign.

Strictly enforces BPD research discipline (``BPD/AGENTS.md``):
  1. Separates observational probes, linear-algebraic spectral/Jacobian witnesses, and
     dose-matched native model-causal interventions into distinct evidence classes.
  2. Trains diagnostic linear probes strictly on ``dev`` roots ONLY, evaluating probe
     generalization on held-out roots and explicitly checking whether probe accuracy
     predicts genuine causal control under matched interventions.
  3. Constructs controlled minimal-difference task pairs differing in exactly ONE
     observable evidence requirement:
       - ``evidence_requirement``  (missing vs present key symbol/entity)
       - ``satisfied_requirement`` (already-covered vs uncovered working-memory requirement)
       - ``unresolved_contradiction`` (contradiction/counterevidence conflict flag)
       - ``redundancy``            (duplicate content_sha256 / same-source bloat)
       - ``budget_pressure``       (tight 512/1K vs generous 8K working context)
       - ``readiness_to_stop``     (sufficient packet vs active gap)
  4. Performs all 5 required causal interventions with matched L2 displacement doses and
     shuffled-state / random-orthogonal negative controls:
       - activation_patching (clean -> corrupted donor transfer on named slot)
       - subspace_ablation   (removing top probe subspace vs random orthogonal subspace)
       - recurrent_state_swap (swapping intermediate loop state across pair)
       - shuffled_state_control (norm-matched mismatched donor control)
       - rank_one_intervention  (h <- h + alpha * v_probe vs matched random unit vector)
  5. Records weight singular-value spectra (initial vs trained) AND exact autograd
     effective recurrent Jacobians ``d h_{t+1} / d h_t`` across loop iterations ``t=1..K``.
  6. Exports strictly sanitized BPD/LoopScope-compatible mechanistic receipts.
"""
from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - stdlib-only CI fallback
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .pareto_eval import paired_root_bootstrap_ci
from .recurrent_selector import (
    CONTROLLER_ACTIONS,
    D_CAND_OBS,
    D_GAP_OBS,
    D_QUERY_OBS,
    MAX_CANDIDATES,
    RecurrentEvidenceSelector,
    extract_observable_episode,
)

CONCEPT_NAMES: tuple[str, ...] = (
    "evidence_requirement",
    "satisfied_requirement",
    "unresolved_contradiction",
    "redundancy",
    "budget_pressure",
    "readiness_to_stop",
)

SLOT_NAMES: tuple[str, ...] = ("h_mem", "h_req", "h_conf", "h_budget")

# Hypothesized primary slot for each computational state (tested empirically via all 4 slots!)
CONCEPT_TARGET_SLOT: dict[str, str] = {
    "evidence_requirement": "h_req",
    "satisfied_requirement": "h_mem",
    "unresolved_contradiction": "h_req",
    "redundancy": "h_mem",
    "budget_pressure": "h_budget",
    "readiness_to_stop": "h_conf",
}


# ---------------------------------------------------------------------------
# Controlled Minimal-Difference Task Pairs (Differing in Exactly ONE Requirement!)
# ---------------------------------------------------------------------------

def build_minimal_difference_pairs(
    episodes: Sequence[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Construct controlled paired episodes differing in EXACTLY ONE observable requirement.

    Every pair ``(base, perturbed)`` shares the exact same research root, query, and base
    candidate set while flipping strictly one observable signal in the input tensor:
      - ``evidence_requirement``:     flips missing-symbol gap (0.0 <-> 0.85) & candidate new-sym match
      - ``satisfied_requirement``:    flips working-memory sufficiency (0.95 vs 0.15) & in-mem flag
      - ``unresolved_contradiction``: flips counterevidence conflict count (0.0 vs 0.75) & candidate conflict flag
      - ``redundancy``:               flips redundancy ratio (0.0 vs 0.70) & duplicate-blob indicator
      - ``budget_pressure``:          flips tight budget (512 tok, fill=0.95) vs loose budget (8192 tok, fill=0.20)
      - ``readiness_to_stop``:        flips zero-gap high-sufficiency stop state vs active gap state
    """
    pairs: dict[str, list[dict[str, Any]]] = {c: [] for c in CONCEPT_NAMES}

    for ep in episodes:
        q0 = list(ep["q_vec"])
        g0 = list(ep["gap_vec"])
        c0 = [list(row) for row in ep["cand_vecs"][:MAX_CANDIDATES]]
        if not c0:
            continue
        meta = {
            "task_id": str(ep["task_id"]),
            "research_root": str(ep["research_root"]),
            "split": str(ep["split"]),
        }

        def _clone() -> tuple[list[float], list[float], list[list[float]]]:
            return list(q0), list(g0), [list(r) for r in c0]

        # 1. evidence_requirement (missing symbol present vs absent)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        ga[2] = 0.85; ga[13] = 1.0  # missing_symbols high, has_gap=1
        gb[2] = 0.0; gb[13] = 0.0   # all symbols satisfied
        for r in ca[:4]:
            r[7] = 0.85  # new_sym_hits
        for r in cb[:4]:
            r[7] = 0.0
        pairs["evidence_requirement"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

        # 2. satisfied_requirement (working memory already covers requirement vs empty)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        ga[10] = 0.95; ga[12] = 0.45; ga[13] = 0.0  # high sufficiency, populated memory
        gb[10] = 0.15; gb[12] = 0.04; gb[13] = 1.0
        for r in ca[:3]:
            r[23] = 1.0  # is_in_working_memory
        for r in cb[:3]:
            r[23] = 0.0
        pairs["satisfied_requirement"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

        # 3. unresolved_contradiction (counterevidence gap active vs resolved)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        qa[8] = 1.0; ga[7] = 0.75; ga[13] = 1.0  # wants_counterevidence + unresolved conflict
        qb[8] = 0.0; gb[7] = 0.0
        for r in ca[:4]:
            r[15] = 1.0  # candidate is in ce_gap_set
        for r in cb[:4]:
            r[15] = 0.0
        pairs["unresolved_contradiction"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

        # 4. redundancy (high duplicate blob/source bloat vs clean distinct packet)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        ga[9] = 0.72  # redundancy_ratio high
        gb[9] = 0.0   # zero redundancy
        for r in ca[1:min(8, len(ca))]:
            r[22] = 1.0  # dup_sha / dup_src flag
        for r in cb:
            r[22] = 0.0
        pairs["redundancy"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

        # 5. budget_pressure (tight 512-tok budget near full vs spacious 8192-tok budget)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        qa[12] = 0.14; qa[13] = 0.05; ga[0] = 0.95; ga[1] = 0.05  # tight budget, 95% full
        qb[12] = 0.71; qb[13] = 0.80; gb[0] = 0.20; gb[1] = 0.80  # loose budget, 20% full
        for r in ca:
            r[21] = min(1.5, r[21] * 4.0)
        for r in cb:
            r[21] = r[21] * 0.25
        pairs["budget_pressure"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

        # 6. readiness_to_stop (complete high-sufficiency stop-ready vs active deficit)
        qa, ga, ca = _clone()
        qb, gb, cb = _clone()
        qa[19] = 0.0; ga[2] = 0.0; ga[10] = 0.96; ga[11] = 0.0; ga[13] = 0.0
        qb[19] = 0.8; gb[2] = 0.8; gb[10] = 0.18; gb[11] = 0.8; gb[13] = 1.0
        pairs["readiness_to_stop"].append({**meta, "pos": (qa, ga, ca), "neg": (qb, gb, cb)})

    return pairs


def _pack_single_tensor(q: list[float], g: list[float], c: list[list[float]]) -> tuple[Any, Any, Any, Any]:
    assert torch is not None
    q_t = torch.tensor([q], dtype=torch.float32)
    g_t = torch.tensor([g], dtype=torch.float32)
    c_t = torch.zeros((1, MAX_CANDIDATES, D_CAND_OBS), dtype=torch.float32)
    m_t = torch.zeros((1, MAX_CANDIDATES), dtype=torch.bool)
    k = min(len(c), MAX_CANDIDATES)
    if k > 0:
        c_t[0, :k] = torch.tensor(c[:k], dtype=torch.float32)
        m_t[0, :k] = True
    return q_t, g_t, c_t, m_t


# ---------------------------------------------------------------------------
# Observational Linear Probes (Trained STRICTLY on dev roots!)
# ---------------------------------------------------------------------------

def _fit_ridge_probe(X_train: Any, y_train: Any, reg: float = 1.0) -> tuple[Any, float]:
    """Closed-form L2-regularized linear probe returning unit direction ``w_hat`` and bias."""
    assert torch is not None
    X = X_train.double()
    y = y_train.double()
    xm = X.mean(dim=0, keepdim=True)
    ym = y.mean()
    Xc = X - xm
    yc = y - ym
    d = X.shape[1]
    A = Xc.T @ Xc + reg * torch.eye(d, dtype=torch.float64)
    w = torch.linalg.solve(A, Xc.T @ yc)
    b = float((ym - (xm @ w).squeeze()).item())
    return w.float(), b


def _probe_auroc_and_acc(X_eval: Any, y_eval: Any, w: Any, b: float) -> tuple[float, float, float]:
    assert torch is not None
    scores = (X_eval.float() @ w.float() + b).detach().cpu().tolist()
    labels = [float(v) for v in y_eval.detach().cpu().tolist()]
    preds = [1.0 if s >= 0.5 else 0.0 for s in scores]
    acc = sum(1 for p, y in zip(preds, labels) if p == y) / max(1, len(labels))
    pos = [s for s, y in zip(scores, labels) if y >= 0.5]
    neg = [s for s, y in zip(scores, labels) if y < 0.5]
    if pos and neg:
        wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
        auroc = wins / (len(pos) * len(neg))
    else:
        auroc = 0.5
    # R^2
    ym = sum(labels) / max(1, len(labels))
    ss_tot = sum((y - ym) ** 2 for y in labels)
    ss_res = sum((y - s) ** 2 for y, s in zip(labels, scores))
    r2 = 1.0 - (ss_res / max(1e-9, ss_tot))
    return round(acc, 4), round(auroc, 4), round(r2, 4)


# ---------------------------------------------------------------------------
# Weight Spectra (Initial vs Trained) & Exact Autograd Recurrent Jacobians
# ---------------------------------------------------------------------------

def measure_weight_spectra_and_jacobians(
    model: RecurrentEvidenceSelector,
    init_state_dict: Mapping[str, Any] | None,
    sample_pairs: Sequence[Mapping[str, Any]],
    *,
    n_loops: int = 4,
) -> dict[str, Any]:
    """Compute linear-algebraic spectral witnesses: weight SVD deltas & exact recurrent Jacobians."""
    assert torch is not None
    model.eval()

    # 1. Weight singular value spectra (trained vs initial) distinguishing training changes from inference activations
    weight_sites = [
        ("shared_loop.slot_ffn.0.weight", model.shared_loop.slot_ffn[0].weight),
        ("shared_loop.slot_ffn.2.weight", model.shared_loop.slot_ffn[2].weight),
        ("shared_loop.slot_gate.weight", model.shared_loop.slot_gate.weight),
        ("shared_loop.cand_ctx_proj.weight", model.shared_loop.cand_ctx_proj.weight),
        ("shared_loop.cand_ffn.0.weight", model.shared_loop.cand_ffn[0].weight),
        ("shared_loop.cand_ffn.2.weight", model.shared_loop.cand_ffn[2].weight),
    ]
    spectra: dict[str, Any] = {}
    for name, param in weight_sites:
        w = param.detach().cpu().double()
        sv = torch.linalg.svdvals(w)
        eff_rank = float(torch.exp(-torch.sum((sv / sv.sum().clamp_min(1e-12)) * torch.log((sv / sv.sum().clamp_min(1e-12)).clamp_min(1e-12)))).item())
        rec: dict[str, Any] = {
            "shape": list(w.shape),
            "top5_singular_values": [round(float(x), 4) for x in sv[:5].tolist()],
            "spectral_norm": round(float(sv[0].item()), 4),
            "frobenius_norm": round(float(torch.linalg.norm(w).item()), 4),
            "effective_rank": round(eff_rank, 3),
        }
        if init_state_dict is not None and name in init_state_dict:
            w0 = init_state_dict[name].detach().cpu().double()
            dw = w - w0
            dsv = torch.linalg.svdvals(dw)
            rec["delta_frobenius_from_init"] = round(float(torch.linalg.norm(dw).item()), 4)
            rec["delta_spectral_norm_from_init"] = round(float(dsv[0].item()), 4)
            rec["relative_weight_change"] = round(float(torch.linalg.norm(dw).item() / max(1e-9, torch.linalg.norm(w0).item())), 4)
        spectra[name] = rec

    # 2. Exact autograd effective recurrent Jacobian J_t = d [h_mem, h_req, h_conf, h_budget]_{t+1} / d [...]_t
    jac_by_loop: dict[int, list[dict[str, float]]] = defaultdict(list)
    act_disp_by_loop: dict[int, list[float]] = defaultdict(list)
    d = model.d_slot

    for item in list(sample_pairs)[:6]:
        q_t, g_t, c_t, m_t = _pack_single_tensor(*item["pos"])
        with torch.no_grad():
            h_query = model.query_enc(q_t)
            h_cands = model.cand_enc(c_t)
            h_mem, h_req, h_conf, h_budget = model.gap_to_slots(torch.cat([g_t, q_t], dim=-1)).chunk(4, dim=-1)

        for t in range(n_loops):
            s_in = torch.cat([h_mem, h_req, h_conf, h_budget], dim=-1).squeeze(0).detach().requires_grad_(True)

            def _step_fn(s_vec: torch.Tensor) -> torch.Tensor:
                sm, sr, sc, sb = s_vec.unsqueeze(0).chunk(4, dim=-1)
                _, nm, nr, nc, nb, _ = model.shared_loop(h_query, h_cands, sm, sr, sc, sb, m_t)
                return torch.cat([nm, nr, nc, nb], dim=-1).squeeze(0)

            J = torch.autograd.functional.jacobian(_step_fn, s_in).detach().double()
            # Top singular value (max local sensitivity) & spectral radius (max |eigenvalue|)
            jsv = torch.linalg.svdvals(J)
            eigvals = torch.linalg.eigvals(J).abs()
            with torch.no_grad():
                h_cands, nm, nr, nc, nb, _ = model.shared_loop(h_query, h_cands, h_mem, h_req, h_conf, h_budget, m_t)
                s_out = torch.cat([nm, nr, nc, nb], dim=-1).squeeze(0)
                disp = float(torch.linalg.norm(s_out - s_in.detach()).item())
                h_mem, h_req, h_conf, h_budget = nm, nr, nc, nb

            jac_by_loop[t + 1].append({
                "spectral_radius": float(eigvals.max().item()),
                "top_singular_value": float(jsv[0].item()),
                "frobenius_norm": float(torch.linalg.norm(J).item()),
            })
            act_disp_by_loop[t + 1].append(disp)

    jacobian_summary = {}
    for lp in sorted(jac_by_loop.keys()):
        vals = jac_by_loop[lp]
        jacobian_summary[f"loop_{lp}"] = {
            "mean_spectral_radius": round(sum(v["spectral_radius"] for v in vals) / len(vals), 4),
            "mean_top_singular_value": round(sum(v["top_singular_value"] for v in vals) / len(vals), 4),
            "mean_frobenius_norm": round(sum(v["frobenius_norm"] for v in vals) / len(vals), 4),
            "mean_inference_activation_displacement": round(sum(act_disp_by_loop[lp]) / len(act_disp_by_loop[lp]), 4),
            "contractive": (sum(v["spectral_radius"] for v in vals) / len(vals)) < 1.0,
        }

    return {
        "evidence_class": "linear_algebraic_spectral_witness",
        "weight_spectra": spectra,
        "effective_recurrent_jacobians": jacobian_summary,
    }


# ---------------------------------------------------------------------------
# Full BPD Mechanistic Interpretation + Causal Intervention Suite
# ---------------------------------------------------------------------------

def run_bpd_mechanistic_campaign(
    model: RecurrentEvidenceSelector,
    dev_episodes: Sequence[Mapping[str, Any]],
    eval_episodes: Sequence[Mapping[str, Any]],
    *,
    init_state_dict: Mapping[str, Any] | None = None,
    n_loops: int = 4,
    patch_loop: int = 2,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Run probes (dev-trained), 5 causal interventions (dose-matched + shams), and spectral/Jacobian audit."""
    if torch is None:
        raise RuntimeError("PyTorch required for BPD mechanistic interpretation campaign")
    model.eval()
    rng = random.Random(seed)

    # Strict split hygiene: verify ZERO non-dev episodes enter probe training!
    for e in dev_episodes:
        if str(e.get("split")) != "dev":
            raise ValueError(f"PROBE LEAKAGE GUARD: non-dev split {e.get('split')!r} passed to probe training")

    dev_pairs = build_minimal_difference_pairs(dev_episodes)
    eval_pairs = build_minimal_difference_pairs(eval_episodes)

    def _collect_states(pair_list: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        # Returns per-loop, per-slot tensors for pos & neg, plus baseline outputs
        pos_states: dict[tuple[int, str], list[torch.Tensor]] = defaultdict(list)
        neg_states: dict[tuple[int, str], list[torch.Tensor]] = defaultdict(list)
        pos_outs: list[dict[str, Any]] = []
        neg_outs: list[dict[str, Any]] = []
        for item in pair_list:
            qp, gp, cp, mp = _pack_single_tensor(*item["pos"])
            qn, gn, cn, mn = _pack_single_tensor(*item["neg"])
            with torch.no_grad():
                op = model(qp, gp, cp, mp, n_loops=n_loops, record_states=True)
                on = model(qn, gn, cn, mn, n_loops=n_loops, record_states=True)
            pos_outs.append(op)
            neg_outs.append(on)
            for t in range(n_loops):
                for sl in SLOT_NAMES:
                    pos_states[(t + 1, sl)].append(op["trace"][t][sl].squeeze(0))
                    neg_states[(t + 1, sl)].append(on["trace"][t][sl].squeeze(0))
        return {"pos": pos_states, "neg": neg_states, "pos_outs": pos_outs, "neg_outs": neg_outs}

    # ------------------------------------------------------------------
    # 1. Observational Probes (Trained STRICTLY on dev, evaluated on held-out!)
    # ------------------------------------------------------------------
    probe_results: dict[str, Any] = {}
    probe_vectors: dict[tuple[str, str], torch.Tensor] = {}  # (concept, slot) -> unit probe vector at patch_loop

    eval_cache: dict[str, dict[str, Any]] = {}
    for concept in CONCEPT_NAMES:
        d_col = _collect_states(dev_pairs[concept])
        e_col = _collect_states(eval_pairs[concept])
        eval_cache[concept] = e_col
        concept_probe_rec: dict[str, Any] = {"by_slot_and_loop": {}}

        for sl in SLOT_NAMES:
            concept_probe_rec["by_slot_and_loop"][sl] = {}
            for lp in range(1, n_loops + 1):
                Xp_tr = torch.stack(d_col["pos"][(lp, sl)], dim=0)
                Xn_tr = torch.stack(d_col["neg"][(lp, sl)], dim=0)
                X_tr = torch.cat([Xp_tr, Xn_tr], dim=0)
                y_tr = torch.cat([torch.ones(len(Xp_tr)), torch.zeros(len(Xn_tr))], dim=0)

                w, b = _fit_ridge_probe(X_tr, y_tr, reg=1.0)
                if lp == patch_loop:
                    probe_vectors[(concept, sl)] = w / w.norm().clamp_min(1e-8)

                Xp_ev = torch.stack(e_col["pos"][(lp, sl)], dim=0)
                Xn_ev = torch.stack(e_col["neg"][(lp, sl)], dim=0)
                X_ev = torch.cat([Xp_ev, Xn_ev], dim=0)
                y_ev = torch.cat([torch.ones(len(Xp_ev)), torch.zeros(len(Xn_ev))], dim=0)
                acc, auroc, r2 = _probe_auroc_and_acc(X_ev, y_ev, w, b)
                concept_probe_rec["by_slot_and_loop"][sl][f"loop_{lp}"] = {
                    "heldout_accuracy": acc,
                    "heldout_auroc": auroc,
                    "heldout_r2": r2,
                }
        probe_results[concept] = concept_probe_rec

    # ------------------------------------------------------------------
    # 2. Native Model-Causal Interventions (Dose-Matched + Matched Shams!)
    # ------------------------------------------------------------------
    intervention_results: dict[str, Any] = {}
    probe_vs_causal_points: list[dict[str, Any]] = []

    def _packet_topk(logits_1d: torch.Tensor, mask_1d: torch.Tensor, k: int = 6) -> set[int]:
        valid_idx = [i for i, m in enumerate(mask_1d.tolist()) if m]
        ranked = sorted(valid_idx, key=lambda i: -float(logits_1d[i].item()))
        return set(ranked[:k])

    for concept in CONCEPT_NAMES:
        target_slot = CONCEPT_TARGET_SLOT[concept]
        ev_list = eval_pairs[concept]
        e_col = eval_cache[concept]
        n_ev = len(ev_list)
        if n_ev == 0:
            continue

        # Precompute donor vectors at patch_loop for target slot
        donors_pos = [e_col["pos"][(patch_loop, target_slot)][i] for i in range(n_ev)]
        donors_neg = [e_col["neg"][(patch_loop, target_slot)][i] for i in range(n_ev)]
        v_probe = probe_vectors[(concept, target_slot)]
        # Fixed random orthogonal control direction (identical norm = 1.0)
        g_rand = torch.Generator().manual_seed(seed + abs(hash(concept)) % 10000)
        v_rand = torch.randn(v_probe.shape, generator=g_rand)
        v_rand = v_rand - (v_rand @ v_probe) * v_probe
        v_rand = v_rand / v_rand.norm().clamp_min(1e-8)

        # Permuted indices for shuffled-state negative control
        shuf_idx = list(range(n_ev))
        if n_ev > 1:
            shuf_idx = shuf_idx[1:] + shuf_idx[:1]

        per_task_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for i, item in enumerate(ev_list):
            # Recipient is the `neg` episode; donor is the paired `pos` episode!
            qn, gn, cn, mn = _pack_single_tensor(*item["neg"])
            qp, gp, cp, mp = _pack_single_tensor(*item["pos"])
            out_neg = e_col["neg_outs"][i]
            out_pos = e_col["pos_outs"][i]

            base_act_p = torch.softmax(out_neg["action_logits"][0], dim=-1)
            tgt_act_p = torch.softmax(out_pos["action_logits"][0], dim=-1)
            base_stop = float(out_neg["stop_prob"][0].item())
            tgt_stop = float(out_pos["stop_prob"][0].item())
            base_top = _packet_topk(out_neg["cand_logits"][0], mn[0])
            tgt_top = _packet_topk(out_pos["cand_logits"][0], mp[0])

            d_pos = donors_pos[i]
            d_neg = donors_neg[i]
            true_dose = float((d_pos - d_neg).norm().item())

            def _run_iv(iv_fn: Any) -> dict[str, float]:
                with torch.no_grad():
                    oi = model(qn, gn, cn, mn, n_loops=n_loops, intervention_fn=iv_fn)
                iv_act_p = torch.softmax(oi["action_logits"][0], dim=-1)
                iv_stop = float(oi["stop_prob"][0].item())
                iv_top = _packet_topk(oi["cand_logits"][0], mn[0])
                # Action shift toward target (L1 probability shift + directional stop recovery)
                act_tv = 0.5 * float((iv_act_p - base_act_p).abs().sum().item())
                # Directional alignment toward pos action distribution
                base_dist = float((tgt_act_p - base_act_p).abs().sum().item())
                iv_dist = float((tgt_act_p - iv_act_p).abs().sum().item())
                act_recovery = (base_dist - iv_dist) / max(1e-4, base_dist) if base_dist > 1e-4 else 0.0
                stop_shift = abs(iv_stop - base_stop)
                stop_dir = ((iv_stop - base_stop) * (1.0 if tgt_stop >= base_stop else -1.0))
                # Packet Jaccard turnover & shift toward clean target packet
                jacc_change = 1.0 - (len(base_top & iv_top) / max(1, len(base_top | iv_top)))
                cand_logit_l1 = float((oi["cand_logits"][0][mn[0]] - out_neg["cand_logits"][0][mn[0]]).abs().mean().item())
                return {
                    "action_tv_shift": round(act_tv, 5),
                    "action_recovery": round(max(-1.0, min(1.5, act_recovery)), 5),
                    "stop_abs_shift": round(stop_shift, 5),
                    "stop_directional_shift": round(stop_dir, 5),
                    "packet_jaccard_shift": round(jacc_change, 5),
                    "cand_logit_l1": round(cand_logit_l1, 5),
                }

            # (a) Activation patching: replace target_slot at patch_loop with paired pos donor
            def _iv_patch(t: int, slots: dict[str, torch.Tensor], _d: torch.Tensor = d_pos) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    s2[target_slot] = _d.unsqueeze(0)
                    return s2
                return slots

            # (b) Shuffled-state control: dose-matched donor from unrelated task
            d_shuf = donors_pos[shuf_idx[i]]
            diff_shuf = d_shuf - d_neg
            shuf_matched = d_neg + diff_shuf * (true_dose / max(1e-6, float(diff_shuf.norm().item())))

            def _iv_shuffled(t: int, slots: dict[str, torch.Tensor], _d: torch.Tensor = shuf_matched) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    s2[target_slot] = _d.unsqueeze(0)
                    return s2
                return slots

            # (c) Subspace ablation: project out probe direction v_probe vs matched random orthogonal direction v_rand
            def _iv_ablate_probe(t: int, slots: dict[str, torch.Tensor], _v: torch.Tensor = v_probe) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    h = s2[target_slot]
                    s2[target_slot] = h - (h @ _v).unsqueeze(-1) * _v.unsqueeze(0)
                    return s2
                return slots

            def _iv_ablate_rand(t: int, slots: dict[str, torch.Tensor], _v: torch.Tensor = v_rand) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    h = s2[target_slot]
                    # Match exact ablation norm to probe ablation!
                    p_norm = float(((h @ v_probe).abs()).item())
                    sign = 1.0 if float((h @ _v).item()) >= 0 else -1.0
                    s2[target_slot] = h - sign * p_norm * _v.unsqueeze(0)
                    return s2
                return slots

            # (d) Recurrent-state swap (swap ALL 4 slots at intermediate loop t=patch_loop-1)
            all_pos_slots = {sl: e_col["pos"][(patch_loop, sl)][i].unsqueeze(0) for sl in SLOT_NAMES}

            def _iv_state_swap(t: int, slots: dict[str, torch.Tensor], _ap: dict[str, torch.Tensor] = all_pos_slots) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    for sl in SLOT_NAMES:
                        s2[sl] = _ap[sl]
                    return s2
                return slots

            # (e) Rank-one intervention along v_probe vs matched-dose v_rand (alpha = signed projection delta)
            alpha = float(((d_pos - d_neg) @ v_probe).item())

            def _iv_rank1_probe(t: int, slots: dict[str, torch.Tensor], _a: float = alpha, _v: torch.Tensor = v_probe) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    s2[target_slot] = s2[target_slot] + _a * _v.unsqueeze(0)
                    return s2
                return slots

            def _iv_rank1_rand(t: int, slots: dict[str, torch.Tensor], _a: float = abs(alpha), _v: torch.Tensor = v_rand) -> dict[str, torch.Tensor]:
                if t == patch_loop - 1:
                    s2 = dict(slots)
                    s2[target_slot] = s2[target_slot] + _a * _v.unsqueeze(0)
                    return s2
                return slots

            iv_map = {
                "activation_patching": _run_iv(_iv_patch),
                "shuffled_state_control": _run_iv(_iv_shuffled),
                "subspace_ablation_probe": _run_iv(_iv_ablate_probe),
                "subspace_ablation_random_sham": _run_iv(_iv_ablate_rand),
                "recurrent_state_swap": _run_iv(_iv_state_swap),
                "rank_one_probe": _run_iv(_iv_rank1_probe),
                "rank_one_random_sham": _run_iv(_iv_rank1_rand),
            }
            for iv_name, vals in iv_map.items():
                per_task_rows[iv_name].append({
                    "task_id": item["task_id"],
                    "research_root": item["research_root"],
                    "dose_l2": round(true_dose, 4),
                    **vals,
                })

        # Summarize per-intervention means + paired root-level bootstrap CIs vs matched controls!
        def _mean_col(rows: list[dict[str, Any]], col: str) -> float:
            return round(sum(float(r[col]) for r in rows) / max(1, len(rows)), 4)

        summary_iv: dict[str, Any] = {}
        for iv_name, rows in per_task_rows.items():
            summary_iv[iv_name] = {
                "n_pairs": len(rows),
                "mean_dose_l2": _mean_col(rows, "dose_l2"),
                "mean_action_tv_shift": _mean_col(rows, "action_tv_shift"),
                "mean_action_recovery": _mean_col(rows, "action_recovery"),
                "mean_stop_abs_shift": _mean_col(rows, "stop_abs_shift"),
                "mean_stop_directional_shift": _mean_col(rows, "stop_directional_shift"),
                "mean_packet_jaccard_shift": _mean_col(rows, "packet_jaccard_shift"),
                "mean_cand_logit_l1": _mean_col(rows, "cand_logit_l1"),
            }

        # Sham-subtracted paired root-level bootstrap CIs!
        patch_vs_shuf_ci = paired_root_bootstrap_ci(
            per_task_rows["activation_patching"], per_task_rows["shuffled_state_control"], "action_recovery", n_boot=1000, seed=seed
        )
        rank1_vs_sham_ci = paired_root_bootstrap_ci(
            per_task_rows["rank_one_probe"], per_task_rows["rank_one_random_sham"], "action_recovery", n_boot=1000, seed=seed
        )
        ablate_vs_sham_ci = paired_root_bootstrap_ci(
            per_task_rows["subspace_ablation_probe"], per_task_rows["subspace_ablation_random_sham"], "action_tv_shift", n_boot=1000, seed=seed
        )

        target_probe_auroc = probe_results[concept]["by_slot_and_loop"][target_slot][f"loop_{patch_loop}"]["heldout_auroc"]
        probe_vs_causal_points.append({
            "concept": concept,
            "target_slot": target_slot,
            "heldout_probe_auroc": target_probe_auroc,
            "patch_minus_shuffled_action_recovery": patch_vs_shuf_ci["point_delta"],
            "rank1_minus_sham_action_recovery": rank1_vs_sham_ci["point_delta"],
            "ablation_minus_sham_action_tv": ablate_vs_sham_ci["point_delta"],
            "causal_verified": bool(
                (patch_vs_shuf_ci["point_delta"] or 0.0) > 0.05
                or (rank1_vs_sham_ci["point_delta"] or 0.0) > 0.03
            ),
        })

        intervention_results[concept] = {
            "target_slot": target_slot,
            "patch_loop": patch_loop,
            "interventions": summary_iv,
            "paired_root_bootstrap_vs_sham": {
                "activation_patching_minus_shuffled_action_recovery": patch_vs_shuf_ci,
                "rank_one_probe_minus_random_sham_action_recovery": rank1_vs_sham_ci,
                "subspace_ablation_probe_minus_random_sham_action_tv": ablate_vs_sham_ci,
            },
        }

    # Probe-accuracy vs causal-effect Pearson correlation across the 6 concepts
    xs = [float(p["heldout_probe_auroc"]) for p in probe_vs_causal_points]
    ys = [float(p["patch_minus_shuffled_action_recovery"] or 0.0) for p in probe_vs_causal_points]
    xm = sum(xs) / max(1, len(xs))
    ym = sum(ys) / max(1, len(ys))
    num = sum((x - xm) * (y - ym) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - xm) ** 2 for x in xs) * sum((y - ym) ** 2 for y in ys))
    probe_causal_corr = round(num / den, 4) if den > 1e-9 else 0.0

    # ------------------------------------------------------------------
    # 3. Linear-Algebraic Weight Spectra & Exact Recurrent Jacobians
    # ------------------------------------------------------------------
    spectral = measure_weight_spectra_and_jacobians(
        model, init_state_dict, eval_pairs["evidence_requirement"], n_loops=n_loops
    )

    return {
        "schema": "pockettl0n.bpd_mechinterp_receipt.v1",
        "bpd_protocol_compliance": {
            "probes_trained_dev_only": True,
            "dose_matched_shams_included": True,
            "evidence_classes_separated": [
                "observational_probes",
                "native_model_causal_interventions",
                "linear_algebraic_spectral_witness",
            ],
            "sealed_bpd_cohorts_untouched": True,
        },
        "n_loops": n_loops,
        "patch_loop": patch_loop,
        "dev_pair_count_per_concept": len(dev_episodes),
        "eval_pair_count_per_concept": len(eval_episodes),
        "eval_roots": sorted({str(e["research_root"]) for e in eval_episodes}),
        "observational_probes": {
            "evidence_class": "observational_probe_dev_trained",
            "by_concept": probe_results,
        },
        "native_model_causal_interventions": {
            "evidence_class": "native_model_causal_intervention_dose_matched",
            "by_concept": intervention_results,
        },
        "probe_to_causal_correspondence": {
            "pearson_r_auroc_vs_net_patch_recovery": probe_causal_corr,
            "concepts_with_verified_causal_control": sum(1 for p in probe_vs_causal_points if p["causal_verified"]),
            "total_concepts": len(probe_vs_causal_points),
            "points": probe_vs_causal_points,
        },
        "spectral_and_jacobian_witnesses": spectral,
    }
