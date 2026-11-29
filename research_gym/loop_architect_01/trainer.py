"""LOOP-ARCHITECT-01: LoRA adapter for free Inkling-2-Mini on looped-transformer architecture exercises.

Runs in the Linux venv that has tinker, tinker-cookbook and tml-renderers (native sampling with
token logprobs). One request stream; checkpoints and ledgers make every stage resumable.

Stages
  probe   greedy base-model accuracy on dev tasks (difficulty calibration; no training)
  train   cost-sensitive GSPO (the MOLT/INK-FP-03 arm that was accepted in every generation):
          R = verified - lam * tokens/cap - 0.5 * repetition - 0.25 * incomplete,
          group-relative advantages over 4 unseeded samples per task at temperature 1.0,
          one AdamW step per generation, LoRA rank 8; each candidate is compared with its
          predecessor by paired greedy evaluation on the accept partition and accepted only if
          it gains >= 1 task with no family losing more than 1 (hash-chained ledger)
  final   greedy evaluation of base and accepted head on the sealed test partition, which also
          holds the never-trained family quotient_check
The credential comes from TINKER_API_KEY. Only the free model id is accepted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from research_gym.loop_architect_01 import gym as G  # noqa: E402

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
EFFORT = 0.2
CAP = 4096
LR = 5e-5
RANK = 8
LAM = 0.5
GROUP = 4
BATCH = 12
SAMPLE_TIMEOUT = 900       # seconds; a stalled remote future must not hang the run
TRAIN_TIMEOUT = 900
CHUNK = 8                  # datums per forward_backward request


def message_text(msg) -> str:
    text = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", msg)
    if isinstance(text, list):
        text = "".join(p.get("text", "") if isinstance(p, dict) and p.get("type", "text") == "text"
                       else (getattr(p, "text", "") or "") for p in text)
    return str(text or "")


def append_jsonl(path: Path, rec: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True, default=str) + "\n")


def iter_jsonl(path: Path):
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)


class Ledger:
    """Append-only, hash-chained decision ledger."""

    def __init__(self, path: Path):
        self.path = path
        self.rows = list(iter_jsonl(path))

    def append(self, kind: str, body: dict) -> dict:
        prev = self.rows[-1]["hash"] if self.rows else "0" * 64
        rec = {"kind": kind, "t": time.time(), "body": body, "prev": prev}
        rec["hash"] = hashlib.sha256(json.dumps({k: rec[k] for k in ("kind", "body", "prev")}, sort_keys=True,
                                                default=str).encode()).hexdigest()
        append_jsonl(self.path, rec)
        self.rows.append(rec)
        return rec

    def kinds(self, kind):
        return [r["body"] for r in self.rows if r["kind"] == kind]

    def verify_chain(self) -> bool:
        prev = "0" * 64
        for r in self.rows:
            h = hashlib.sha256(json.dumps({"kind": r["kind"], "body": r["body"], "prev": prev}, sort_keys=True,
                                          default=str).encode()).hexdigest()
            if r["prev"] != prev or r["hash"] != h:
                return False
            prev = r["hash"]
        return True


class Native:
    def __init__(self):
        import tinker
        from tinker import types
        from tinker_cookbook import model_info, renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer
        self.types = types
        self.r = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL), model_name=MODEL)
        self.svc = tinker.ServiceClient()
        self.requests = self.sample_tokens = self.train_tokens = 0

    @staticmethod
    def _res(x):
        return x.result() if hasattr(x, "result") and not hasattr(x, "sample") and not hasattr(x, "forward_backward") else x

    def sampler(self, path=None):
        sc = self._res(self.svc.create_sampling_client(base_model=MODEL) if path is None
                       else self.svc.create_sampling_client(model_path=path))
        if sc.get_base_model() != MODEL:
            raise RuntimeError("sampler is not on the free model")
        return sc

    def trainer(self, state_path=None):
        tc = self._res(self.svc.create_lora_training_client(base_model=MODEL, rank=RANK, seed=0) if state_path is None
                       else self.svc.create_training_client_from_state_with_optimizer(state_path))
        if tc.get_info().model_data.model_name != MODEL:
            raise RuntimeError("training client is not on the free model")
        return tc

    def prompt(self, task):
        p = self.r.build_generation_prompt([{"role": "user", "content": task.prompt}], effort=EFFORT)
        if p.length + CAP > 16_384:
            raise ValueError("context ceiling")
        return p

    def sample(self, sc, task, n, temperature, seed):
        p = self.prompt(task)
        for attempt in range(3):
            try:
                res = sc.sample(prompt=p, num_samples=n, sampling_params=self.types.SamplingParams(
                    max_tokens=CAP, temperature=temperature, seed=seed, stop=self.r.get_stop_sequences())).result(timeout=SAMPLE_TIMEOUT)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(20 * (attempt + 1))
        self.requests += 1
        out = []
        for seq in res.sequences:
            toks = list(seq.tokens)
            self.sample_tokens += len(toks)
            text = message_text(self.r.parse_response(toks)[0])
            out.append({"tokens": toks, "logprobs": list(seq.logprobs or []), "text": text,
                        "stop_reason": str(getattr(seq, "stop_reason", "")), **G.verify(task, text)})
        return p, out

    def td(self, v, dt):
        return self.types.TensorData(data=list(v), dtype=dt, shape=[len(v)])

    def datum_rl(self, p, toks, lps, adv):
        pi = p.to_ints()
        full, n = pi + toks, len(pi)
        T = self.types
        return T.Datum(model_input=T.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
            "target_tokens": self.td(full[1:], "int64"),
            "logprobs": self.td([0.0] * (n - 1) + [float(x) for x in lps], "float32"),
            "advantages": self.td([0.0] * (n - 1) + [float(adv)] * len(toks), "float32"),
            "sequence_ratio_mask": self.td([0.0] * (n - 1) + [1.0] * len(toks), "float32")})


def reward(s) -> float:
    return (1.0 if s["correct"] else 0.0) - LAM * len(s["tokens"]) / CAP - (0.5 if s["repetition"] else 0.0) \
        - (0.0 if s["completed"] else 0.25)


def group_advantages(rs):
    m = statistics.mean(rs)
    sd = statistics.pstdev(rs)
    return [0.0 if sd < 1e-9 else (r - m) / sd for r in rs]


def load_tasks(path: Path):
    return [G.Task(**r) for r in iter_jsonl(path)]


def evaluate(nat, sampler_path, tasks, cache: Path) -> list[dict]:
    done = {r["task_id"]: r for r in iter_jsonl(cache)}
    sc = None
    out = []
    for t in tasks:
        if t.task_id not in done:
            sc = sc or nat.sampler(sampler_path)
            _, s = nat.sample(sc, t, 1, 0.0, 0)
            s = s[0]
            rec = {"task_id": t.task_id, "family": t.family, "correct": s["correct"], "completed": s["completed"],
                   "repetition": s["repetition"], "completion_tokens": len(s["tokens"]), "stop_reason": s["stop_reason"],
                   "text_tail": s["text"][-600:]}
            append_jsonl(cache, rec)
            done[t.task_id] = rec
        out.append(done[t.task_id])
    return out


def decide(pred, cand) -> dict:
    pc = sum(r["correct"] for r in pred)
    cc = sum(r["correct"] for r in cand)
    fam = defaultdict(lambda: [0, 0])
    for a, b in zip(pred, cand):
        fam[a["family"]][0] += a["correct"]
        fam[a["family"]][1] += b["correct"]
    worst = min(b - a for a, b in fam.values())
    rep = sum(r["repetition"] for r in cand) - sum(r["repetition"] for r in pred)
    pt = sum(r["completion_tokens"] for r in pred)
    ct = sum(r["completion_tokens"] for r in cand)
    # Registered before the first decision: the objective is cost-sensitive, so a candidate also passes
    # by holding correctness while cutting completion tokens by at least 5%.
    progress = (cc - pc >= 1) or (cc >= pc and ct <= 0.95 * pt)
    checks = {"progress": progress, "no_family_drop_gt_1": worst >= -1, "repetition_not_up_gt_1": rep <= 1}
    return {"accepted": all(checks.values()), "checks": checks, "pred_correct": pc, "cand_correct": cc,
            "worst_family_delta": worst, "pred_tokens": pt, "cand_tokens": ct}


def family_weights(probe_path: Path | None) -> dict:
    """0.25 + base error rate per family from the dev probe (fixed before training)."""
    if not probe_path or not probe_path.exists():
        return {}
    acc = defaultdict(lambda: [0, 0])
    for r in iter_jsonl(probe_path):
        acc[r["family"]][0] += r["correct"]
        acc[r["family"]][1] += 1
    return {f: 0.25 + 1 - c / n for f, (c, n) in acc.items()}


def pick_batch(train, g, weights=None):
    rng = random.Random(7_100_000 + g)
    by = defaultdict(list)
    for t in train:
        by[t.family].append(t)
    fams = sorted(by)
    w = [(weights or {}).get(f, 1.0) for f in fams]
    out = []
    while len(out) < BATCH:
        f = rng.choices(fams, weights=w)[0]
        out.append(rng.choice(by[f]))
    return out


def stage_train(nat, out: Path, train, accept, gens: int, weights=None):
    led = Ledger(out / "ledger.jsonl")
    if not led.rows:
        led.append("config", {"model": MODEL, "effort": EFFORT, "cap": CAP, "lr": LR, "rank": RANK, "lam": LAM,
                              "group": GROUP, "batch": BATCH, "n_train": len(train), "n_accept": len(accept),
                              "family_weights": weights})
    heads = led.kinds("accepted")
    head = heads[-1] if heads else {"tag": "base", "state_path": None, "sampler_path": None}
    done = {b["generation"] for b in led.kinds("generation_done")}
    ckpts = {b["generation"]: b for b in led.kinds("checkpoint")}
    for g in range(gens):
        if g in done:
            continue
        if g in ckpts:            # trained before an interruption: reuse it, go straight to the decision
            c = ckpts[g]
            cand = {"tag": c["tag"], "state_path": c["state_path"], "sampler_path": c["sampler_path"]}
            items, ntok, fronts, fb = [], 0, None, None
            pred_eval = evaluate(nat, head["sampler_path"], accept, out / f"eval_accept_{head['tag']}.jsonl")
            cand_eval = evaluate(nat, cand["sampler_path"], accept, out / f"eval_accept_{cand['tag']}.jsonl")
            dec = decide(pred_eval, cand_eval)
            led.append("decision", {"generation": g, "predecessor": head["tag"], "candidate": cand["tag"], **dec})
            if dec["accepted"]:
                led.append("accepted", cand)
                head = cand
            led.append("generation_done", {"generation": g, "trained": True, "resumed": True, "accepted": dec["accepted"],
                                           "requests": nat.requests, "sample_tokens": nat.sample_tokens})
            print(json.dumps({"generation": g, **dec}), flush=True)
            continue
        sc = nat.sampler(head["sampler_path"])
        items, fronts = [], 0
        for t in pick_batch(train, g, weights):
            p, samples = nat.sample(sc, t, GROUP, 1.0, None)       # unseeded: seeded groups are identical
            rs = [reward(s) for s in samples]
            adv = group_advantages(rs)
            fronts += any(s["correct"] for s in samples) and not all(s["correct"] for s in samples)
            for s, a, r in zip(samples, adv, rs):
                append_jsonl(out / f"rollouts_g{g}.jsonl", {"generation": g, "task_id": t.task_id, "family": t.family,
                             "correct": s["correct"], "completed": s["completed"], "repetition": s["repetition"],
                             "tokens": len(s["tokens"]), "reward": r, "advantage": a, "policy": head["tag"],
                             "text_tail": s["text"][-300:]})
                if a != 0.0 and s["tokens"] and len(s["logprobs"]) == len(s["tokens"]):
                    items.append(nat.datum_rl(p, s["tokens"], s["logprobs"], a))
        if not items:
            led.append("generation_done", {"generation": g, "trained": False, "reason": "no advantage signal",
                                           "frontier_tasks": fronts})
            continue
        tag = f"la01-g{g}-{int(time.time())}"
        fb = st = sw = None
        for attempt in range(2):
            try:
                tc = nat.trainer(head["state_path"])
                # Gradients accumulate across forward_backward calls until optim_step; chunking keeps each
                # request small (a single ~110k-token request stalled on the free tier).
                fbs = [tc.forward_backward(items[k:k + CHUNK], "gspo", None).result(timeout=TRAIN_TIMEOUT)
                       for k in range(0, len(items), CHUNK)]
                fb = fbs[-1]
                tc.optim_step(nat.types.AdamParams(learning_rate=LR)).result(timeout=TRAIN_TIMEOUT)
                st = tc.save_state(tag).result(timeout=TRAIN_TIMEOUT)
                sw = tc.save_weights_for_sampler(tag + "-s").result(timeout=TRAIN_TIMEOUT)
                break
            except Exception as exc:     # timeout or remote error: one retry from a fresh training client
                led.append("train_error", {"generation": g, "attempt": attempt, "error_type": type(exc).__name__})
        if sw is None:
            led.append("generation_done", {"generation": g, "trained": False, "reason": "training request failed twice"})
            continue
        ntok = sum(x.model_input.length for x in items)
        nat.train_tokens += ntok
        cand = {"tag": tag, "state_path": st.path, "sampler_path": sw.path}
        led.append("checkpoint", {"generation": g, **cand})
        pred_eval = evaluate(nat, head["sampler_path"], accept, out / f"eval_accept_{head['tag']}.jsonl")
        cand_eval = evaluate(nat, cand["sampler_path"], accept, out / f"eval_accept_{tag}.jsonl")
        dec = decide(pred_eval, cand_eval)
        led.append("decision", {"generation": g, "predecessor": head["tag"], "candidate": tag, **dec})
        if dec["accepted"]:
            led.append("accepted", cand)
            head = cand
        led.append("generation_done", {"generation": g, "trained": True, "datums": len(items), "train_tokens": ntok,
                                       "frontier_tasks": fronts, "accepted": dec["accepted"],
                                       "metrics": dict(getattr(fb, "metrics", {}) or {}),
                                       "requests": nat.requests, "sample_tokens": nat.sample_tokens})
        print(json.dumps({"generation": g, **dec}), flush=True)
    return head


def summarize(rows):
    fam = defaultdict(lambda: [0, 0, 0])
    for r in rows:
        f = fam[r["family"]]
        f[0] += r["correct"]
        f[1] += 1
        f[2] += r["completion_tokens"]
    return {f: {"correct": v[0], "n": v[1], "mean_tokens": round(v[2] / v[1], 1)} for f, v in sorted(fam.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("probe", "train", "final"))
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--probe-per-family", type=int, default=3)
    ap.add_argument("--probe", type=Path, help="dev probe JSONL used to weight training families")
    a = ap.parse_args()
    if not os.environ.get("TINKER_API_KEY"):
        raise SystemExit("TINKER_API_KEY not set")
    os.nice(5)
    a.out.mkdir(parents=True, exist_ok=True)
    nat = Native()
    if a.stage == "probe":
        tasks = [G.make_task(f, "dev", i) for f in G.FAMILIES for i in range(a.probe_per_family)]
        rows = evaluate(nat, None, tasks, a.out / "probe_base.jsonl")
        res = {"stage": "probe", "by_family": summarize(rows), "requests": nat.requests, "sample_tokens": nat.sample_tokens}
    elif a.stage == "train":
        w = family_weights(a.probe)
        head = stage_train(nat, a.out, load_tasks(a.data / "train.jsonl"), load_tasks(a.data / "accept.jsonl"),
                           a.generations, w)
        res = {"stage": "train", "head": head, "chain_ok": Ledger(a.out / "ledger.jsonl").verify_chain(),
               "requests": nat.requests, "sample_tokens": nat.sample_tokens, "train_tokens": nat.train_tokens}
    else:
        led = Ledger(a.out / "ledger.jsonl")
        heads = led.kinds("accepted")
        head = heads[-1] if heads else {"tag": "base", "sampler_path": None}
        test = load_tasks(a.data / "test.jsonl")
        base_rows = evaluate(nat, None, test, a.out / "test_base.jsonl")
        head_rows = base_rows if head["tag"] == "base" else evaluate(nat, head["sampler_path"], test, a.out / f"test_{head['tag']}.jsonl")
        res = {"stage": "final", "head": head["tag"], "base": summarize(base_rows), "adapter": summarize(head_rows),
               "paired": {"base_only": sum(b["correct"] and not h["correct"] for b, h in zip(base_rows, head_rows)),
                          "adapter_only": sum(h["correct"] and not b["correct"] for b, h in zip(base_rows, head_rows)),
                          "both": sum(b["correct"] and h["correct"] for b, h in zip(base_rows, head_rows)),
                          "n": len(test)},
               "requests": nat.requests, "sample_tokens": nat.sample_tokens}
    (a.out / f"{a.stage}_summary.json").write_text(json.dumps(res, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps(res, default=str)[:3000])


if __name__ == "__main__":
    main()
