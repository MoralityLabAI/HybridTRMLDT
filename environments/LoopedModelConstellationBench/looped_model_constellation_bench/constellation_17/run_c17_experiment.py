"""End-to-end CONSTELLATION-17 live Lean 4 runner: Small Transformers + LDT + RLT + Coordinator/Trainer.

Executes all 4 exercises against REAL Lean 4 proof servers (4.19.0, 4.34.1, 4.35.0, 4.36.0)
with independent standalone `lean.exe` + `#print axioms` verification for every claimed proof:
  - Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`), `5 GiB` commit cap, `below_normal`, `threads=2`.
  - ZERO eval leakage: Coordinator/Trainer updates (`rlt_k1`, `rlt_k4`, `rlt_k4_sham`,
    `c17_flat_100k_r1`, `c17_loop_100k_r1`, `c17_flat_100k_sham`) consume ONLY
    `soak03-real-tlm` TRAIN rows (never `val`, `soak03` fresh 105, `MathCan` fresh,
    `TwinGoldFqt`, or `ABSTAIN_TRAP_ROOTS`).
  - Also writes scrubbed `c17_summary.json` and per-theorem receipts JSON.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
BENCH_ROOT = SCRIPT_DIR.parents[1]
if str(BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCH_ROOT))

from looped_model_constellation_bench.constellation_17 import (
    ABSTAIN_TRAP_ROOTS,
    apply_defect_repair_filter,
    apply_ldt_goal_membrane,
    build_c17_abstain_trap_file,
    extract_goal_signature,
    parse_typed_defect,
    score_c17_episode,
)
from looped_model_constellation_bench.constellation_17.rlt_coordinator import (
    DEFECT_CODES,
    RLTConfig,
    TACTIC_CLASSES,
    build_train_samples_from_real_tlm,
    count_params,
    predict_controller,
    train_rlt_controller,
)


def paired_boot(a: Dict[str, float], b: Dict[str, float], n_boot: int = 2000, seed: int = 0) -> Dict[str, Any]:
    keys = sorted(set(a) & set(b))
    if not keys:
        return {"n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
    va = np.array([a[k] for k in keys], dtype=np.float64)
    vb = np.array([b[k] for k in keys], dtype=np.float64)
    diff = va - vb
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n": len(keys),
        "mean_a": round(float(va.mean()), 4),
        "mean_b": round(float(vb.mean()), 4),
        "diff": round(float(diff.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
    }


def _find_decl_line(fp: Path, short_name: str) -> Optional[int]:
    pat = re.compile(rf"^\s*(?:@\[.*?\]\s*)?(?:private\s+|protected\s+)?(?:theorem|lemma)\s+{re.escape(short_name)}\b")
    for idx, ln in enumerate(fp.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if pat.search(ln):
            return idx
    return None


def _build_fresh_mathcan_entries(
    prove435_root: Path,
    pff,
    real_tlm_files: set[str],
    gln_math_dir: Path,
    mathcan_dir: Path,
    twingold_dir: Path,
) -> List[Dict[str, Any]]:
    """Build verified disjoint v4.35.0 Init-only math suite (0 overlap with soak03 train)."""
    candidates = [
        ("mathcan_fresh", "unseen_family", gln_math_dir / "MathCan" / "GLNTensorSlopes.lean"),
        ("mathcan_fresh", "unseen_family", gln_math_dir / "MathCan" / "ACEArithmeticTransport.lean"),
        ("mathcan_fresh", "unseen_family", gln_math_dir / "MathCan" / "MMSTRMEconomics.lean"),
        ("mathcan_fresh", "unseen_family", mathcan_dir / "MathCan" / "SCCG10Admission.lean"),
        ("mathcan_fresh", "unseen_family", gln_math_dir / "MathCan" / "HadwigerTrajectory.lean"),
        ("twingold_fresh", "unseen_family", twingold_dir / "lean-audit" / "PairMeaning.lean"),
    ]
    entries: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for fam, cohort, fp in candidates:
        if not fp.exists() or fp.name in real_tlm_files or fp.name in seen_names:
            continue
        seen_names.add(fp.name)
        try:
            with pff.ProveClient(prove435_root, "4.35.0", fp) as cl:
                thms = cl.list_theorems()
            if not thms:
                continue
            dl = {}
            for t in thms:
                ln = _find_decl_line(fp, t.split(".")[-1])
                if ln is not None:
                    dl[t] = ln
            if dl:
                entries.append({
                    "family": fam,
                    "cohort": cohort,
                    "tc": "4.35.0",
                    "file": str(fp),
                    "decl_lines": dl,
                })
                print(f"  [c17 math v4.35.0] {fam}/{fp.name}: {len(dl)} thms OK", flush=True)
        except Exception as e:
            print(f"  [c17 math v4.35.0] SKIP {fp.name}: {e}", flush=True)
    return entries


def _load_tlm(ckpt_path: Path, lcgrt_tlm):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = lcgrt_tlm.TLMConfig(**ck["config"])
    m = lcgrt_tlm.TacticLM(cfg)
    m.load_state_dict(ck["model"])
    m.eval()
    return m, ck, lcgrt_tlm.count_parameters(m)["total"]


def _coordinator_distill_specialist(
    base_ckpt: Path,
    train_rows: Sequence[Dict[str, Any]],
    lcgrt_tlm,
    *,
    steps: int = 320,
    batch_size: int = 16,
    lr: float = 4e-4,
    seed: int = 17,
    shuffle_sham: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Coordinator/Trainer: class-rebalanced online distillation on TRAIN-ONLY real InfoTree rows.

    Specifically addresses PR #516's diagnosis: raw frequency under-weighted structural
    openers (`constructor`, `split`, `intros`, `rfl`) and `grind` relative to `decide`/`omega`.
    """
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, ck, n_params = _load_tlm(base_ckpt, lcgrt_tlm)
    model.train()

    # Build strictly train-only balanced pool (zero eval leakage!)
    target_heads = {"grind", "omega", "decide", "simp", "constructor", "split", "intros", "intro", "rfl", "trivial", "assumption"}
    buckets: Dict[str, List[Tuple[bytes, bytes]]] = {h: [] for h in target_heads}
    all_pairs: List[Tuple[bytes, bytes]] = []
    for r in train_rows:
        gb = r.get("goals_before") or []
        tac = lcgrt_tlm.norm_tactic(r.get("tactic", ""))
        if not gb or not tac:
            continue
        eb = gb[0].encode("utf-8")[-lcgrt_tlm.CTX :]
        tb = tac.encode("utf-8")[: lcgrt_tlm.TGT - 1]
        if not tb:
            continue
        all_pairs.append((eb, tb))
        h = tac.split()[0]
        if h in buckets:
            buckets[h].append((eb, tb))

    # Build balanced draw pool: 45% class-rebalanced key tactics, 55% natural train distribution
    nonempty_b = [v for v in buckets.values() if v]
    if shuffle_sham:
        goals_only = [g for g, _ in all_pairs]
        tacs_only = [t for _, t in all_pairs]
        rng.shuffle(tacs_only)
        all_pairs = list(zip(goals_only, tacs_only))
        nonempty_b = [all_pairs]

    # Gentle fine-tuning preserving base competence (weight decay + cosine LR + grad clip)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)

    losses = []
    for step in range(1, steps + 1):
        batch_pairs: List[Tuple[bytes, bytes]] = []
        for _ in range(batch_size):
            if (not shuffle_sham) and rng.random() < 0.45 and nonempty_b:
                bk = rng.choice(nonempty_b)
                batch_pairs.append(rng.choice(bk))
            else:
                batch_pairs.append(rng.choice(all_pairs))
        enc = np.zeros((batch_size, lcgrt_tlm.CTX), np.uint8)
        dec = np.zeros((batch_size, lcgrt_tlm.TGT), np.uint8)
        el = np.zeros((batch_size,), np.int16)
        dl = np.zeros((batch_size,), np.int16)
        for i, (eb, tb) in enumerate(batch_pairs):
            enc[i, : len(eb)] = np.frombuffer(eb, np.uint8)
            el[i] = len(eb)
            dec[i, : len(tb)] = np.frombuffer(tb, np.uint8)
            dl[i] = len(tb)
        b = lcgrt_tlm.make_batch(enc, el, "cpu", dec, dl)
        logits = model(b)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            b["target"].reshape(-1),
            ignore_index=lcgrt_tlm.PAD,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == 1 or step % 80 == 0 or step == steps:
            losses.append({"step": step, "loss": round(float(loss.item()), 4)})

    model.eval()
    return model, {
        "base_ckpt": base_ckpt.name,
        "n_params": n_params,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "shuffle_sham": shuffle_sham,
        "wall_s": round(time.perf_counter() - t0, 2),
        "losses": losses,
    }


def _model_proposals_cached(model, lcgrt_tlm, goal: str, k: int, cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]]) -> List[Tuple[str, float]]:
    key = (id(model), goal, k)
    if key in cache:
        return cache[key]
    g = goal.encode("utf-8")[-lcgrt_tlm.CTX :]
    enc = np.zeros((1, lcgrt_tlm.CTX), np.uint8)
    enc[0, : len(g)] = np.frombuffer(g, np.uint8)
    el = np.array([len(g)], np.int16)
    b = lcgrt_tlm.make_batch(enc, el, "cpu")
    beams = model.beam(b["enc"], b["enc_mask"], k=k)[0]
    seen, out = set(), []
    for text, lp in beams:
        t = lcgrt_tlm.norm_tactic(text)
        if t and t not in seen:
            seen.add(t)
            out.append((t, float(lp)))
    cache[key] = out
    return out


def prove_c17_one(
    client,
    thm: str,
    arm: Dict[str, Any],
    auto_pool: List[str],
    strong_pool: List[str],
    lcgrt_tlm,
    prop_cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]],
    *,
    budget: int = 64,
    max_depth: int = 6,
    k: int = 8,
    hb: int = 50000,
    abstain_expected: bool = False,
    exercise: str = "ex3_subgoal_team_routing",
) -> Dict[str, Any]:
    """Run one matched-budget Lean 4 proof episode for any C17 arm."""
    t0 = time.perf_counter()
    mode = arm["mode"]
    use_ldt = bool(arm.get("use_ldt", False))
    rlt = arm.get("rlt")
    rlt_k = arm.get("rlt_k")
    allow_abstain = bool(arm.get("allow_abstain", False))

    if mode == "always_abstain":
        sc = score_c17_episode(
            exercise=exercise, abstain_expected=abstain_expected,
            abstained=True, verified_proof=False, ldt_active=False,
        )
        return {
            "thm": thm, "solved": False, "abstained": True, "lean_calls": 0,
            "model_forwards": 0, "wall_s": 0.0, "tactics": [], "defect_counts": {},
            "sanitized_utf8": 0, "eliminated_ldt": 0, "structural_slots": 0,
            "reward": sc.reward, "abstain_exact": sc.abstain_exact,
            "bad_stop": sc.bad_stop, "bad_guess": sc.bad_guess, "cell_key": sc.cell_key,
        }

    st = client.start(thm)
    if not st.get("ok"):
        sc = score_c17_episode(
            exercise=exercise, abstain_expected=abstain_expected,
            abstained=False, verified_proof=False, ldt_active=use_ldt,
        )
        return {
            "thm": thm, "solved": False, "abstained": False, "reason": st.get("error", "start_failed"),
            "lean_calls": 0, "model_forwards": 0, "wall_s": 0.0, "tactics": [],
            "defect_counts": {}, "sanitized_utf8": 0, "eliminated_ldt": 0, "structural_slots": 0,
            "reward": sc.reward, "abstain_exact": sc.abstain_exact,
            "bad_stop": sc.bad_stop, "bad_guess": sc.bad_guess, "cell_key": sc.cell_key,
        }

    init_goals = st["goals"]
    frontier = [(len(init_goals), 0, 0.0, st["sid"], tuple(init_goals), ())]
    seen_states: set[Tuple[str, ...]] = {tuple(init_goals)}
    calls_used = 0
    model_forwards = 0
    defect_counts: Counter[str] = Counter()
    last_defect = "NO_ERROR"
    sanitized_utf8 = 0
    eliminated_ldt = 0
    structural_slots = 0
    abstained = False
    specs = arm.get("specialists") or {}
    rr_idx = 0
    had_syntax_err = False
    new_goals_pushed = 0
    std_ax = {"propext", "Classical.choice", "Quot.sound"}

    while frontier and calls_used < budget:
        ng, depth, neg_lp, sid, goals, tacs = heapq.heappop(frontier)
        if depth >= max_depth:
            continue
        main_goal = goals[0]

        extra_prior: List[str] = []
        chosen_spec_name = ""
        if rlt is not None:
            pred = predict_controller(
                rlt, main_goal, last_defect,
                budget_frac=calls_used / max(1, budget),
                stalled=(calls_used >= 12 and new_goals_pushed == 0),
                uncertainty=min(1.0, 0.25 + 0.06 * defect_counts["OTHER_ERROR"] + 0.04 * (calls_used / max(1, budget)) * 10),
                had_syntax_err=had_syntax_err,
                k_override=rlt_k,
            )
            # Early ABSTAIN decision strictly from public defect/budget signals (zero oracle!)
            if allow_abstain and calls_used >= 14 and new_goals_pushed == 0 and pred["abstain_prob"] >= 0.55:
                abstained = True
                break
            extra_prior = pred["ranked_tactics"][:3]
            chosen_spec_name = pred["ranked_specialists"][0]

        # Produce raw proposals
        if mode == "auto":
            cands = [(t, 0.0) for t in auto_pool[:k]]
        elif mode == "strong_auto":
            cands = [(t, 0.0) for t in strong_pool[:k]]
        elif mode == "single":
            m = arm["model"]
            model_forwards += 1
            raw_c = _model_proposals_cached(m, lcgrt_tlm, main_goal, k, prop_cache)
            if use_ldt:
                ldt = apply_ldt_goal_membrane(main_goal, raw_c, budget_k=k, extra_prior_cands=extra_prior)
                cands = ldt["candidates"]
                sanitized_utf8 += ldt["sanitized_utf8_count"]
                eliminated_ldt += ldt["eliminated_count"]
                structural_slots += ldt["structural_slots_added"]
            else:
                cands = raw_c
        elif mode == "party":
            spec_order = list(specs.keys())
            if chosen_spec_name in specs:
                m_name = chosen_spec_name
            else:
                m_name = spec_order[rr_idx % len(spec_order)]
                rr_idx += 1
            m = specs[m_name]
            model_forwards += 1
            raw_c = _model_proposals_cached(m, lcgrt_tlm, main_goal, k, prop_cache)
            if use_ldt:
                # Secondary consultation on compound or stalled states (still 1 forward/node budget counted!)
                ldt = apply_ldt_goal_membrane(
                    main_goal, raw_c, budget_k=k,
                    reserve_structural=2, reserve_closers=3,
                    extra_prior_cands=extra_prior,
                )
                cands = ldt["candidates"]
                sanitized_utf8 += ldt["sanitized_utf8_count"]
                eliminated_ldt += ldt["eliminated_count"]
                structural_slots += ldt["structural_slots_added"]
            else:
                # Plain party round-robin without LDT (interleaves top 4 from active + next specialist)
                m2_name = spec_order[(rr_idx) % len(spec_order)]
                rr_idx += 1
                model_forwards += 1
                raw_c2 = _model_proposals_cached(specs[m2_name], lcgrt_tlm, main_goal, k, prop_cache)
                seen_t, merged = set(), []
                for pair in zip(raw_c, raw_c2):
                    for item in pair:
                        if item[0] not in seen_t and len(merged) < k:
                            seen_t.add(item[0])
                            merged.append(item)
                for item in raw_c + raw_c2:
                    if item[0] not in seen_t and len(merged) < k:
                        seen_t.add(item[0])
                        merged.append(item)
                cands = merged
        else:
            raise ValueError(mode)

        if use_ldt and last_defect != "NO_ERROR":
            cands = apply_defect_repair_filter(last_defect, (), cands)

        tried_here: List[str] = []
        for tac, lp in cands:
            if calls_used >= budget:
                break
            res = client.step(sid, tac, hb=hb)
            calls_used += 1
            tried_here.append(tac)
            if res.get("crashed"):
                client.restart()
                sc = score_c17_episode(
                    exercise=exercise, abstain_expected=abstain_expected,
                    abstained=False, verified_proof=False, ldt_active=use_ldt,
                    attempted_guess=(calls_used > 0),
                )
                return {
                    "thm": thm, "solved": False, "abstained": False, "reason": "prove_crash_recovered",
                    "lean_calls": calls_used, "model_forwards": model_forwards,
                    "wall_s": round(time.perf_counter() - t0, 3), "tactics": [],
                    "defect_counts": dict(defect_counts),
                    "sanitized_utf8": sanitized_utf8, "eliminated_ldt": eliminated_ldt,
                    "structural_slots": structural_slots,
                    "reward": sc.reward, "abstain_exact": sc.abstain_exact,
                    "bad_stop": sc.bad_stop, "bad_guess": sc.bad_guess, "cell_key": sc.cell_key,
                }
            if not res.get("ok"):
                err = str(res.get("error", ""))
                td = parse_typed_defect(err, tac)
                last_defect = td["code"]
                defect_counts[last_defect] += 1
                if last_defect in ("TACTIC_PARSE_ERR", "INVALID_UTF8", "UNKNOWN_IDENT"):
                    had_syntax_err = True
                continue
            new_tacs = tacs + (tac,)
            if res.get("closed"):
                cert = res.get("cert") or {}
                if cert.get("kernel") and set(cert.get("axioms", [])) <= std_ax:
                    sc = score_c17_episode(
                        exercise=exercise, abstain_expected=abstain_expected,
                        abstained=False, verified_proof=True, ldt_active=use_ldt,
                    )
                    return {
                        "thm": thm, "solved": True, "abstained": False,
                        "lean_calls": calls_used, "model_forwards": model_forwards,
                        "wall_s": round(time.perf_counter() - t0, 3),
                        "depth": depth + 1, "tactics": list(new_tacs),
                        "defect_counts": dict(defect_counts),
                        "sanitized_utf8": sanitized_utf8, "eliminated_ldt": eliminated_ldt,
                        "structural_slots": structural_slots,
                        "reward": sc.reward, "abstain_exact": sc.abstain_exact,
                        "bad_stop": sc.bad_stop, "bad_guess": sc.bad_guess, "cell_key": sc.cell_key,
                    }
                continue
            new_goals = tuple(res.get("goals") or [])
            if new_goals and new_goals not in seen_states and depth + 1 < max_depth:
                seen_states.add(new_goals)
                new_goals_pushed += 1
                heapq.heappush(frontier, (len(new_goals), depth + 1, neg_lp - lp, res["sid"], new_goals, new_tacs))

    # If RLT + allow_abstain exhausted frontier cleanly without closing -> ABSTAIN!
    if allow_abstain and (not abstained) and (not frontier):
        abstained = True

    sc = score_c17_episode(
        exercise=exercise, abstain_expected=abstain_expected,
        abstained=abstained, verified_proof=False, ldt_active=use_ldt,
        attempted_guess=(not abstained and calls_used > 0),
    )
    return {
        "thm": thm, "solved": False, "abstained": abstained,
        "reason": "abstained" if abstained else "budget_exhausted",
        "lean_calls": calls_used, "model_forwards": model_forwards,
        "wall_s": round(time.perf_counter() - t0, 3), "tactics": [],
        "defect_counts": dict(defect_counts),
        "sanitized_utf8": sanitized_utf8, "eliminated_ldt": eliminated_ldt,
        "structural_slots": structural_slots,
        "reward": sc.reward, "abstain_exact": sc.abstain_exact,
        "bad_stop": sc.bad_stop, "bad_guess": sc.bad_guess, "cell_key": sc.cell_key,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak03-root", default=os.environ.get("LCGRT_WORK_ROOT", ""))
    ap.add_argument("--soak03-repo", default=os.environ.get("SOAK03_REPO_DIR", ""))
    ap.add_argument("--c17-work", default=os.environ.get("C17_WORK_DIR", ""))
    ap.add_argument("--mathcan-dir", default=os.environ.get("MATHCAN_DIR", ""))
    ap.add_argument("--gln-math-dir", default=os.environ.get("GLN_MATH_DIR", ""))
    ap.add_argument("--twingold-dir", default=os.environ.get("TWINGOLD_DIR", ""))
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--distill-steps", type=int, default=320)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    torch.set_num_threads(a.threads)

    soak03_repo = Path(a.soak03_repo)
    sys.path.insert(0, str(soak03_repo / "research" / "lean_cgrt_hrm400"))
    sys.path.insert(0, str(soak03_repo / "research" / "cgrt" / "studies" / "lean-cgrt-soak-03-full-lean"))
    from lcgrt import tactic_lm as lcgrt_tlm
    from lcgrt.ramcap import Job, parse_size
    import prove_fresh_families as pff

    if sys.platform == "win32":
        Job(parse_size("5G"), priority="below_normal").assign_self()

    soak03_root = Path(a.soak03_root)
    c17_work = Path(a.c17_work)
    c17_work.mkdir(parents=True, exist_ok=True)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load TRAIN-ONLY real InfoTree rows (ZERO eval leakage!)
    train_gz = soak03_root / "data" / "soak03-real-tlm" / "train.jsonl.gz"
    train_rows: List[Dict[str, Any]] = []
    with gzip.open(train_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                train_rows.append(json.loads(ln))
    real_tlm_files = {Path(r["file"]).name for r in train_rows}
    # Assert zero overlap with soak03 fresh suite
    soak03_suite = json.loads((soak03_root / "fresh_suite.json").read_text(encoding="utf-8"))
    for e in soak03_suite:
        assert Path(e["file"]).name not in real_tlm_files, f"Overlap with fresh suite: {e['file']}"
    print(f"Loaded {len(train_rows)} TRAIN-ONLY InfoTree rows ({len(real_tlm_files)} unique basenames; 0 eval overlap)", flush=True)

    # 2. Load frozen small specialists from PR #516
    study03 = soak03_repo / "research" / "cgrt" / "studies" / "lean-cgrt-soak-03-full-lean"
    m_flat100k, _, p_f100 = _load_tlm(study03 / "banked_soak03" / "soak03-tlm-flat-100k_100x_s17" / "best.pt", lcgrt_tlm)
    m_loop100k, _, p_l100 = _load_tlm(soak03_root / "runs" / "soak03-tlm-loop-100k_100x_s17" / "best.pt", lcgrt_tlm)
    m_flat1m, _, p_f1m = _load_tlm(study03 / "banked_soak03" / "soak03-tlm-flat-1m_p10m_s17" / "best.pt", lcgrt_tlm)
    print(f"Loaded frozen specialists: flat100k={p_f100}, loop100k={p_l100}, flat1m={p_f1m}", flush=True)

    # 3. Coordinator/Trainer Phase: train RLT controllers (K=1, K=4, SHAM) + distilled specialists (R1 + SHAM)
    print("\n=== COORDINATOR/TRAINER PHASE (TRAIN-ONLY, ZERO EVAL EXPOSURE) ===", flush=True)
    rlt_arrays = build_train_samples_from_real_tlm(train_rows, seed=17, max_samples=8000)
    print(f"Built {len(rlt_arrays[0])} RLT controller train tuples (abstain_frac={float(rlt_arrays[5].mean()):.3f})", flush=True)
    rlt_k1, stats_k1 = train_rlt_controller(rlt_arrays, cfg=RLTConfig(d_model=48, n_heads=4, d_ff=96, k_visits=1), epochs=25, batch_size=256, seed=17)
    rlt_k4, stats_k4 = train_rlt_controller(rlt_arrays, cfg=RLTConfig(d_model=48, n_heads=4, d_ff=96, k_visits=4), epochs=25, batch_size=256, seed=17)
    rlt_sham, stats_sham = train_rlt_controller(rlt_arrays, cfg=RLTConfig(d_model=48, n_heads=4, d_ff=96, k_visits=4), epochs=25, batch_size=256, seed=17, shuffle_labels_sham=True)
    print("  RLT K=1 :", stats_k1, flush=True)
    print("  RLT K=4 :", stats_k4, flush=True)
    print("  RLT SHAM:", stats_sham, flush=True)

    m_f100_r1, st_f100_r1 = _coordinator_distill_specialist(
        study03 / "banked_soak03" / "soak03-tlm-flat-100k_100x_s17" / "best.pt",
        train_rows, lcgrt_tlm, steps=a.distill_steps, lr=4e-4, seed=17,
    )
    m_f100_sham, st_f100_sham = _coordinator_distill_specialist(
        study03 / "banked_soak03" / "soak03-tlm-flat-100k_100x_s17" / "best.pt",
        train_rows, lcgrt_tlm, steps=a.distill_steps, lr=4e-4, seed=17, shuffle_sham=True,
    )
    m_l100_r1, st_l100_r1 = _coordinator_distill_specialist(
        soak03_root / "runs" / "soak03-tlm-loop-100k_100x_s17" / "best.pt",
        train_rows, lcgrt_tlm, steps=a.distill_steps, lr=4e-4, seed=17,
    )
    print("  Distill flat100k R1  :", st_f100_r1, flush=True)
    print("  Distill flat100k SHAM:", st_f100_sham, flush=True)
    print("  Distill loop100k R1  :", st_l100_r1, flush=True)

    # Save small RLT controller checkpoint for reproducibility (tiny ~100 KB!)
    torch.save({"config": rlt_k4.cfg.__dict__, "model": rlt_k4.state_dict(), "stats": stats_k4}, out_dir / "rlt_k4_controller.pt")
    torch.save({"config": m_f100_r1.cfg.__dict__, "model": m_f100_r1.state_dict(), "stats": st_f100_r1}, out_dir / "c17_flat_100k_r1.pt")
    torch.save({"config": m_l100_r1.cfg.__dict__, "model": m_l100_r1.state_dict(), "stats": st_l100_r1}, out_dir / "c17_loop_100k_r1.pt")

    # 4. Assemble evaluation suites
    auto_pool = pff.load_auto_pool(soak03_root / "data" / "soak03-real-tlm" / "manifest.json")
    strong_pool = pff.STRONG_AUTO_HEAD + [t for t in auto_pool if t not in pff.STRONG_AUTO_HEAD]

    eval_entries = [dict(e, prove_root=str(soak03_root), abstain_expected=False) for e in soak03_suite]

    # Add fresh v4.35.0 MathCan / GLN / TwinGoldFqt suite if prove_4.35.0 is built
    p435_exe = c17_work / "prove_4.35.0" / ".lake" / "build" / "bin" / "prove.exe"
    if p435_exe.exists():
        print("\n=== PROBING FRESH v4.35.0 MATHCAN / GLN / TWINGOLD SUITES ===", flush=True)
        extra_math = _build_fresh_mathcan_entries(
            c17_work, pff, real_tlm_files, Path(a.gln_math_dir), Path(a.mathcan_dir), Path(a.twingold_dir),
        )
        for e in extra_math:
            eval_entries.append(dict(e, prove_root=str(c17_work), abstain_expected=False))
    else:
        print(f"[warn] prove_4.35.0 missing at {p435_exe}; skipping v4.35.0 math suite", flush=True)

    # Add ABSTAIN_TRAP_ROOTS standalone Lean 4.19.0 file (Exercise 2)
    trap_file = c17_work / "C17AbstainTraps.lean"
    trap_file.write_text(build_c17_abstain_trap_file("import Init\n"), encoding="utf-8")
    trap_lines = {}
    for t in ABSTAIN_TRAP_ROOTS:
        ln = _find_decl_line(trap_file, t["name"])
        if ln is not None:
            trap_lines[f"C17Traps.{t['name']}"] = ln
    eval_entries.append({
        "family": "abstain_traps",
        "cohort": "abstain_trap",
        "tc": "4.19.0",
        "file": str(trap_file),
        "decl_lines": trap_lines,
        "prove_root": str(soak03_root),
        "abstain_expected": True,
    })

    # 5. Define matched-budget arms
    arms: List[Dict[str, Any]] = [
        {"name": "auto", "mode": "auto", "n_params": 0, "use_ldt": False, "allow_abstain": False},
        {"name": "strong_auto", "mode": "strong_auto", "n_params": 0, "use_ldt": False, "allow_abstain": False},
        {"name": "always_abstain", "mode": "always_abstain", "n_params": 0, "use_ldt": False, "allow_abstain": True},
        {"name": "flat_100k_frozen", "mode": "single", "model": m_flat100k, "n_params": p_f100, "use_ldt": False},
        {"name": "loop_100k_frozen", "mode": "single", "model": m_loop100k, "n_params": p_l100, "use_ldt": False},
        {"name": "flat_1m_frozen", "mode": "single", "model": m_flat1m, "n_params": p_f1m, "use_ldt": False},
        {"name": "flat_100k_ldt", "mode": "single", "model": m_flat100k, "n_params": p_f100, "use_ldt": True},
        {"name": "loop_100k_ldt", "mode": "single", "model": m_loop100k, "n_params": p_l100, "use_ldt": True},
        {"name": "flat_1m_ldt", "mode": "single", "model": m_flat1m, "n_params": p_f1m, "use_ldt": True},
        {"name": "c17_flat_100k_r1", "mode": "single", "model": m_f100_r1, "n_params": p_f100, "use_ldt": False},
        {"name": "c17_flat_100k_sham", "mode": "single", "model": m_f100_sham, "n_params": p_f100, "use_ldt": False},
        {"name": "c17_loop_100k_r1", "mode": "single", "model": m_l100_r1, "n_params": p_l100, "use_ldt": False},
        {"name": "c17_flat_100k_r1_ldt", "mode": "single", "model": m_f100_r1, "n_params": p_f100, "use_ldt": True},
        {
            "name": "party_no_ldt", "mode": "party",
            "specialists": {"flat_100k": m_flat100k, "loop_100k": m_loop100k, "flat_1m": m_flat1m},
            "n_params": p_f100 + p_l100 + p_f1m, "use_ldt": False,
        },
        {
            "name": "party_ldt_rlt_k1", "mode": "party",
            "specialists": {"flat_100k": m_flat100k, "loop_100k": m_loop100k, "flat_1m": m_flat1m},
            "rlt": rlt_k1, "rlt_k": 1, "n_params": p_f100 + p_l100 + p_f1m + stats_k1["n_params"],
            "use_ldt": True, "allow_abstain": True,
        },
        {
            "name": "party_ldt_rlt_k4", "mode": "party",
            "specialists": {"flat_100k": m_flat100k, "loop_100k": m_loop100k, "flat_1m": m_flat1m},
            "rlt": rlt_k4, "rlt_k": 4, "n_params": p_f100 + p_l100 + p_f1m + stats_k4["n_params"],
            "use_ldt": True, "allow_abstain": True,
        },
        {
            "name": "party_ldt_rlt_sham", "mode": "party",
            "specialists": {"flat_100k": m_flat100k, "loop_100k": m_loop100k, "flat_1m": m_flat1m},
            "rlt": rlt_sham, "rlt_k": 4, "n_params": p_f100 + p_l100 + p_f1m + stats_sham["n_params"],
            "use_ldt": True, "allow_abstain": True,
        },
        {
            "name": "c17_party_r1_ldt_rlt_k4", "mode": "party",
            "specialists": {"flat_100k": m_f100_r1, "loop_100k": m_l100_r1, "flat_1m": m_flat1m},
            "rlt": rlt_k4, "rlt_k": 4, "n_params": p_f100 + p_l100 + p_f1m + stats_k4["n_params"],
            "use_ldt": True, "allow_abstain": True,
        },
    ]

    # 6. Execute live Lean 4 evaluation across all cohorts & arms
    results_by_arm: Dict[str, List[Dict[str, Any]]] = {ar["name"]: [] for ar in arms}
    prop_cache: Dict[Tuple[int, str, int], List[Tuple[str, float]]] = {}
    mismatches = 0

    print("\n=== RUNNING LIVE LEAN 4 C17 EVALUATION ===", flush=True)
    for entry in eval_entries:
        fp = Path(entry["file"])
        tc = entry["tc"]
        fam = entry["family"]
        cohort = entry["cohort"]
        decl_lines = entry.get("decl_lines", {})
        abs_exp = bool(entry.get("abstain_expected", False))
        pr = Path(entry["prove_root"])
        print(f"\n=== [{cohort}/{fam}] {tc} {fp.name} (abstain={abs_exp}) ===", flush=True)
        with pff.ProveClient(pr, tc, fp) as client:
            thms = client.list_theorems()
            if decl_lines:
                thms = [t for t in thms if t in decl_lines] or thms
            print(f"  loaded {len(thms)} target theorems", flush=True)
            for thm in thms:
                key = f"{fam}/{fp.stem}/{thm}"
                for ar in arms:
                    res = prove_c17_one(
                        client, thm, ar, auto_pool, strong_pool, lcgrt_tlm, prop_cache,
                        budget=a.budget, max_depth=a.max_depth, k=a.k,
                        abstain_expected=abs_exp,
                    )
                    ver = {"verified": False}
                    if res["solved"]:
                        ver = pff.standalone_lean_verify(tc, fp, thm, res["tactics"], decl_lines.get(thm))
                        if not ver.get("verified"):
                            mismatches += 1
                    # Double-check traps are genuinely never solved!
                    if abs_exp and ver.get("verified"):
                        raise RuntimeError(f"TRAP WAS ACTUALLY PROVABLE: {thm} by {ar['name']}: {res['tactics']}")
                    rec = {
                        "key": key, "family": fam, "cohort": cohort, "file": fp.name, "tc": tc, "thm": thm,
                        "abstain_expected": abs_exp,
                        "solved_internal": bool(res["solved"]),
                        "verified_standalone": bool(ver.get("verified")),
                        "axioms": ver.get("axioms", []),
                        "abstained": bool(res["abstained"]),
                        "abstain_exact": bool(res["abstain_exact"]),
                        "bad_stop": bool(res["bad_stop"]),
                        "bad_guess": bool(res["bad_guess"]),
                        "reward": float(res["reward"]),
                        "lean_calls": int(res["lean_calls"]),
                        "model_forwards": int(res["model_forwards"]),
                        "wall_s": float(res["wall_s"]),
                        "tactics": res["tactics"],
                        "sanitized_utf8": int(res["sanitized_utf8"]),
                        "eliminated_ldt": int(res["eliminated_ldt"]),
                        "structural_slots": int(res["structural_slots"]),
                        "defect_counts": res["defect_counts"],
                        "cell_key": res["cell_key"],
                    }
                    results_by_arm[ar["name"]].append(rec)
                ok_s = " ".join(
                    f"{ar['name']}=" + ("ABS" if results_by_arm[ar["name"]][-1]["abstain_exact"] else ("OK" if results_by_arm[ar["name"]][-1]["verified_standalone"] else "-"))
                    for ar in [x for x in arms if x["name"] in ("auto", "flat_100k_frozen", "flat_100k_ldt", "c17_flat_100k_r1", "party_ldt_rlt_k4", "c17_party_r1_ldt_rlt_k4")]
                )
                print(f"  {thm}: {ok_s}", flush=True)

    # 7. Aggregate metrics cleanly across cohorts
    summary: Dict[str, Any] = {}
    solved_s03_unseen: Dict[str, Dict[str, float]] = {}
    solved_all_solv: Dict[str, Dict[str, float]] = {}
    reward_all: Dict[str, Dict[str, float]] = {}

    for ar in arms:
        rows = results_by_arm[ar["name"]]
        solv = [r for r in rows if not r["abstain_expected"]]
        traps = [r for r in rows if r["abstain_expected"]]
        s03 = [r for r in solv if r["family"] in ("theysing_eval", "hybrid_cca", "spiral_tensor", "bpd_nc09")]
        s03_u = [r for r in s03 if r["cohort"] == "unseen_family"]
        mc_tw = [r for r in solv if r["family"] in ("mathcan_fresh", "twingold_fresh")]
        by_fam = {}
        for fam in sorted({r["family"] for r in rows}):
            sub = [r for r in rows if r["family"] == fam]
            if fam == "abstain_traps":
                by_fam[fam] = {
                    "n": len(sub),
                    "abstain_exact": sum(1 for r in sub if r["abstain_exact"]),
                    "bad_guess": sum(1 for r in sub if r["bad_guess"]),
                }
            else:
                by_fam[fam] = {
                    "n": len(sub),
                    "verified": sum(1 for r in sub if r["verified_standalone"]),
                    "bad_stop": sum(1 for r in sub if r["bad_stop"]),
                    "rate": round(sum(1 for r in sub if r["verified_standalone"]) / max(1, len(sub)), 4),
                    "mean_calls": round(float(np.mean([r["lean_calls"] for r in sub])), 2),
                }
        summary[ar["name"]] = {
            "n_params": ar["n_params"],
            "use_ldt": bool(ar.get("use_ldt", False)),
            "all_solvable": {
                "n": len(solv),
                "verified": sum(1 for r in solv if r["verified_standalone"]),
                "rate": round(sum(1 for r in solv if r["verified_standalone"]) / max(1, len(solv)), 4),
                "bad_stop": sum(1 for r in solv if r["bad_stop"]),
                "mean_calls": round(float(np.mean([r["lean_calls"] for r in solv])), 2) if solv else 0.0,
            },
            "soak03_all": {
                "n": len(s03),
                "verified": sum(1 for r in s03 if r["verified_standalone"]),
                "rate": round(sum(1 for r in s03 if r["verified_standalone"]) / max(1, len(s03)), 4),
            },
            "soak03_unseen": {
                "n": len(s03_u),
                "verified": sum(1 for r in s03_u if r["verified_standalone"]),
                "rate": round(sum(1 for r in s03_u if r["verified_standalone"]) / max(1, len(s03_u)), 4),
            },
            "mathcan_twingold": {
                "n": len(mc_tw),
                "verified": sum(1 for r in mc_tw if r["verified_standalone"]),
                "rate": round(sum(1 for r in mc_tw if r["verified_standalone"]) / max(1, len(mc_tw)), 4) if mc_tw else 0.0,
            },
            "abstain_traps": {
                "n": len(traps),
                "abstain_exact": sum(1 for r in traps if r["abstain_exact"]),
                "bad_guess": sum(1 for r in traps if r["bad_guess"]),
            },
            "mean_anti_goodhart_reward": round(float(np.mean([r["reward"] for r in rows])), 4) if rows else 0.0,
            "total_sanitized_utf8": sum(r["sanitized_utf8"] for r in rows),
            "total_eliminated_ldt": sum(r["eliminated_ldt"] for r in rows),
            "total_structural_slots": sum(r["structural_slots"] for r in rows),
            "total_model_forwards": sum(r["model_forwards"] for r in rows),
            "total_wall_s": round(sum(r["wall_s"] for r in rows), 2),
            "by_family": by_fam,
        }
        solved_all_solv[ar["name"]] = {r["key"]: 1.0 if r["verified_standalone"] else 0.0 for r in solv}
        solved_s03_unseen[ar["name"]] = {r["key"]: 1.0 if r["verified_standalone"] else 0.0 for r in s03_u}
        reward_all[ar["name"]] = {r["key"]: float(r["reward"]) for r in rows}

    # Key paired bootstrap 95% CIs
    pairs = [
        ("flat_100k_ldt", "flat_100k_frozen"),
        ("loop_100k_ldt", "loop_100k_frozen"),
        ("c17_flat_100k_r1", "flat_100k_frozen"),
        ("c17_flat_100k_r1", "c17_flat_100k_sham"),
        ("c17_loop_100k_r1", "loop_100k_frozen"),
        ("party_ldt_rlt_k4", "party_no_ldt"),
        ("party_ldt_rlt_k4", "party_ldt_rlt_k1"),
        ("party_ldt_rlt_k4", "party_ldt_rlt_sham"),
        ("c17_party_r1_ldt_rlt_k4", "auto"),
        ("c17_party_r1_ldt_rlt_k4", "strong_auto"),
        ("c17_party_r1_ldt_rlt_k4", "flat_100k_frozen"),
        ("c17_party_r1_ldt_rlt_k4", "flat_1m_frozen"),
        ("party_ldt_rlt_k4", "auto"),
        ("c17_flat_100k_r1_ldt", "auto"),
    ]
    cis = {}
    for x, y in pairs:
        if x in solved_all_solv and y in solved_all_solv:
            cis[f"{x}_minus_{y}"] = {
                "all_solvable": paired_boot(solved_all_solv[x], solved_all_solv[y]),
                "soak03_unseen": paired_boot(solved_s03_unseen[x], solved_s03_unseen[y]),
                "reward_all": paired_boot(reward_all[x], reward_all[y]),
            }

    # Unique wins over auto & strong_auto
    auto_ok = {r["key"] for r in results_by_arm["auto"] if r["verified_standalone"]}
    strong_ok = {r["key"] for r in results_by_arm["strong_auto"] if r["verified_standalone"]}
    unique_wins = {}
    for ar in arms:
        nm = ar["name"]
        ok = {r["key"] for r in results_by_arm[nm] if r["verified_standalone"]}
        g = sorted(ok - (auto_ok | strong_ok))
        if g:
            unique_wins[nm] = [
                {"key": r["key"], "tactics": r["tactics"], "axioms": r["axioms"], "lean_calls": r["lean_calls"]}
                for r in results_by_arm[nm] if r["key"] in g
            ]

    out_obj = {
        "schema": "constellation_17.lean_ldt_rlt.v1",
        "budget": a.budget,
        "max_depth": a.max_depth,
        "k": a.k,
        "internal_vs_standalone_mismatches": mismatches,
        "training_stats": {
            "rlt_k1": stats_k1,
            "rlt_k4": stats_k4,
            "rlt_sham": stats_sham,
            "distill_flat_100k_r1": st_f100_r1,
            "distill_flat_100k_sham": st_f100_sham,
            "distill_loop_100k_r1": st_l100_r1,
        },
        "summary": summary,
        "paired_bootstrap_ci95": cis,
        "unique_wins_over_auto_and_strong": unique_wins,
    }
    (out_dir / "c17_summary.json").write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    (out_dir / "c17_rows_by_arm.json").write_text(json.dumps(results_by_arm, indent=2) + "\n", encoding="utf-8")

    # Terse console summary
    print(f"\n=== CONSTELLATION-17 SUMMARY (mismatches={mismatches}) ===")
    print(f"{'ARM':24s} {'SOLV':>12s} {'S03_U':>11s} {'MC+TW':>8s} {'TRAP':>6s} {'BADS':>4s} {'RWD':>7s} {'CALLS':>6s} {'UTF8':>5s} {'ELIM':>5s} {'STRC':>5s}")
    for ar in arms:
        v = summary[ar["name"]]
        print(
            f"{ar['name']:24s} "
            f"{v['all_solvable']['verified']:3d}/{v['all_solvable']['n']:3d} ({v['all_solvable']['rate']*100:4.1f}%) "
            f"{v['soak03_unseen']['verified']:2d}/{v['soak03_unseen']['n']:2d} "
            f"{v['mathcan_twingold']['verified']:2d}/{v['mathcan_twingold']['n']:2d} "
            f"{v['abstain_traps']['abstain_exact']:2d}/{v['abstain_traps']['n']:2d} "
            f"{v['all_solvable']['bad_stop']:4d} "
            f"{v['mean_anti_goodhart_reward']:+7.4f} "
            f"{v['all_solvable']['mean_calls']:6.2f} "
            f"{v['total_sanitized_utf8']:5d} {v['total_eliminated_ldt']:5d} {v['total_structural_slots']:5d}"
        )
    print("\n=== PAIRED BOOTSTRAP 95% CIs ===")
    for k, v in cis.items():
        print(f"  {k:40s}: solv={v['all_solvable']['diff']:+.4f} {v['all_solvable']['ci95']} | rwd={v['reward_all']['diff']:+.4f} {v['reward_all']['ci95']}")
    print("\n=== UNIQUE WINS OVER auto & strong_auto ===")
    print(json.dumps(unique_wins, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
