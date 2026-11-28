"""LOOP-ARCHITECT-01: exactly verifiable exercises for architecting looped transformers.

Families draw on the MOLT-GOBLIN factory and results (HybridTRMLDT), the looped-transformer
accounting identities (LoopedTransformers experiments/molt_goblin_v1), the strict-prefix and
AND/OR depth bounds and the exact-quotient contract (Compactification-Theory), and the
dense/low-rank work crossover (DCF01). Every answer is the final line `ANSWER: <json>` and is
checked exactly; design answers are compiled through `molt_goblin_03.factory3`.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import asdict, dataclass, field

FAMILIES = ("param_count", "visit_accounting", "prefix_depth", "invalidation", "proof_depth", "causality_audit",
            "design_budget", "matched_control", "attribution", "quotient_check", "lowrank_crossover",
            "contraction_certificate", "frontier_select")
HELDOUT_FAMILIES = ("quotient_check",)          # never trained; transfer check
SUFFIX = ("\n\nReason briefly. End with exactly one final line of the form\nANSWER: <json>\n"
          "where <json> is the requested JSON value and nothing follows it.")


@dataclass
class Task:
    task_id: str
    family: str
    split: str
    prompt: str
    answer: object
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ------------------------------------------------------------------ answer parsing / verification
_ANS = re.compile(r"ANSWER:\s*(.+?)\s*$", re.S)
MISSING = object()


def parse_answer(text: str):
    """JSON value on the final `ANSWER:` line, or MISSING (JSON null parses to None)."""
    lines = [l for l in (text or "").strip().splitlines() if l.strip()]
    if not lines:
        return MISSING
    m = _ANS.search(lines[-1])
    if not m:
        return MISSING
    raw = m.group(1).strip().strip("`")
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return MISSING


def repetition(text: str, n: int = 40, k: int = 4) -> bool:
    t = (text or "")[-4000:]
    if len(t) < n * k:
        return False
    seen = {}
    for i in range(0, len(t) - n, 10):
        s = t[i:i + n]
        seen[s] = seen.get(s, 0) + 1
        if seen[s] >= k:
            return True
    return False


def verify(task: Task, text: str) -> dict:
    ans = parse_answer(text)
    completed = ans is not MISSING
    ok = False
    if completed:
        try:
            ok = bool(CHECKERS[task.family](task, ans))
        except Exception:
            ok = False
    return {"correct": ok, "completed": completed, "repetition": repetition(text)}


def _eq_int(task, ans):
    return isinstance(ans, (int, float)) and not isinstance(ans, bool) and int(ans) == ans and int(ans) == task.answer


def _eq_json(task, ans):
    return json.dumps(ans, sort_keys=True) == json.dumps(task.answer, sort_keys=True)


# ------------------------------------------------------------------ architecture helpers
def _factory():
    from research_gym.molt_goblin_03.factory3 import Config, Net, count_params, logical_visits
    return Config, Net, count_params, logical_visits


CONFIG_KEYS = ("width", "heads", "loops", "memory", "routing", "n_types", "tie_modules")


def params_of(cfg_d: dict, vocab: int, n_out: int) -> int:
    Config, Net, count_params, _ = _factory()
    return count_params(Net(Config.from_dict(cfg_d), vocab, n_out))


def _rand_config(rng):
    routing = rng.choice(["single", "single", "mix", "hrm", "sequential", "cycle", "sparse_st"])
    n = 1 if routing == "single" else rng.choice([2, 3, 4])
    heads = rng.choice([1, 2, 4])
    width = rng.choice([w for w in (8, 12, 16, 20, 24, 32, 40, 48, 64) if w % heads == 0])
    cfg = {"width": width, "heads": heads, "loops": rng.choice([2, 3, 4, 6, 8]), "memory": rng.choice(["prefix", "prev", "tied"]),
           "routing": routing, "n_types": n, "tie_modules": bool(n > 1 and rng.random() < 0.25)}
    return cfg


ARCH_DOC = (
    "Architecture reference (MOLT-GOBLIN factory). A model has an embedding (vocab x width), n_blocks blocks and a "
    "linear head (width x n_out, with bias). Each block (width d, h heads): q, k, v, o linear maps d x d without bias "
    "(4d^2), a LayerNorm (2d), a feed-forward d->2d->d with biases (4d^2 + 3d), and a learned relative-position bias "
    "of h x 16. n_blocks = 1 if routing is single or tie_modules is true, else n_types. If n_types > 1 there is a "
    "type embedding n_types x d. Routings hrm and sparse_st add a manager: GRUCell(2d->d) with 3(2d*d + d*d) "
    "weights + 6d biases, GRUCell(d->d) with 3(2d^2) + 6d, and a router linear d -> n_types with bias. "
    "Module visits per position at inference: single, cycle, sparse_st: loops; mix, hrm, sequential: loops * n_types.")


def _block_params(d, h):
    return 4 * d * d + 2 * d + (2 * d * d + 2 * d) + (2 * d * d + d) + h * 16


def params_formula(cfg, vocab, n_out):
    d, h = cfg["width"], cfg["heads"]
    nb = 1 if (cfg["routing"] == "single" or cfg["tie_modules"]) else cfg["n_types"]
    p = vocab * d + nb * _block_params(d, h) + d * n_out + n_out
    if cfg["n_types"] > 1:
        p += cfg["n_types"] * d
    if cfg["routing"] in ("hrm", "sparse_st", "anneal"):
        p += 3 * (2 * d * d + d * d) + 6 * d + 3 * (2 * d * d) + 6 * d + d * cfg["n_types"] + cfg["n_types"]
    return p


def visits_of(cfg):
    return cfg["loops"] * (cfg["n_types"] if cfg["routing"] in ("mix", "hrm", "sequential") else 1)


# ------------------------------------------------------------------ families
def gen_param_count(rng, i):
    cfg = _rand_config(rng)
    vocab, n_out = rng.choice([8, 16, 32, 64]), rng.choice([2, 5, 7, 16])
    ans = params_of(cfg, vocab, n_out)
    prompt = (f"{ARCH_DOC}\n\nConfiguration: {json.dumps(cfg)}; vocab = {vocab}; n_out = {n_out}.\n"
              "How many trainable parameters does this model have? Answer with an integer." + SUFFIX)
    return prompt, ans, {"config": cfg, "vocab": vocab, "n_out": n_out}


def gen_visit_accounting(rng, i):
    cfg = _rand_config(rng)
    S, B, T = rng.choice([100, 300, 500]), rng.choice([16, 32]), rng.choice([6, 8, 12, 16])
    v = visits_of(cfg)
    d = cfg["width"]
    allv = {"inference_visits": v, "train_token_block_visits": S * B * T * v, "train_block_calls": S * v,
            "prefix_kv_sequential": T * (T - 1) // 2, "prefix_kv_append": T - 1,
            "loop_flops": 24 * T * d * d + 4 * T * T * d}
    asks = rng.sample(sorted(allv), 4)        # difficulty v3: four quantities in one answer
    ans = {k: allv[k] for k in asks}
    q = {"inference_visits": f"module visits per position at inference",
         "train_token_block_visits": f"training token-block visits (updates S = {S}, batch B = {B}, sequence length T = {T}; "
                                     "token-block visits = S * B * T * module visits per position)",
         "train_block_calls": f"forward block calls over training (S = {S} updates; one call per module visit per update)",
         "prefix_kv_sequential": f"number of prefix K (or V) projections per sequence of length T = {T} when the sequential "
                                 "reference recomputes the projections of all earlier positions for every position",
         "prefix_kv_append": f"number of prefix K (or V) projections per sequence of length T = {T} for the append-only "
                             "cache, which projects each position that some later position reads exactly once",
         "loop_flops": f"analytic FLOPs of one loop of a dense block of width d = {d} over T = {T} tokens, using "
                       "loop_flops = 24*T*d^2 + 4*T^2*d"}
    qs = "\n".join(f"- {k}: the {q[k]}" for k in asks)
    prompt = (f"{ARCH_DOC}\n\nConfiguration: {json.dumps(cfg)}.\nCompute:\n{qs}\nAnswer with a JSON object mapping "
              f"each of {asks} to an integer." + SUFFIX)
    return prompt, ans, {"config": cfg, "asks": asks}


def _rand_dag(rng, n, maxp=3, maxback=4):
    parents = []
    for i in range(n):
        k = rng.randint(0, min(i, maxp))
        parents.append(sorted(rng.sample(range(max(0, i - maxback), i), min(k, i - max(0, i - maxback)))) if i else [])
    return parents


def dag_depth(parents):
    d = []
    for row in parents:
        d.append(1 + max((d[j] for j in row), default=0))
    return max(d)


def gen_prefix_depth(rng, i):
    n = rng.randint(40, 64)
    parents = _rand_dag(rng, n, maxp=4, maxback=12)
    prompt = ("A strict-prefix recurrence updates every event i synchronously from its own fixed input and the previous "
              "values of its parents (all parents are earlier events). Its depth bound is D = max_i d[i] with "
              "d[i] = 1 + max(d[j] for j in parents[i]) and the empty maximum 0; synchronous updates from any start reach "
              "the exact topological fixed point after D updates and not, in general, fewer.\n"
              f"parents = {json.dumps(parents)}\nHow many synchronous updates are needed? Answer with an integer." + SUFFIX)
    return prompt, dag_depth(parents), {"parents": parents}


def descendants(parents, changed):
    aff = set(changed)
    for i, row in enumerate(parents):
        if any(j in aff for j in row):
            aff.add(i)
    return sorted(aff)


def gen_invalidation(rng, i):
    n = rng.randint(40, 64)
    parents = _rand_dag(rng, n, maxp=2, maxback=12)
    changed = sorted(rng.sample(range(n // 2), rng.randint(2, 4)))
    prompt = ("A cache stores the state of every event of a strict-prefix recurrence (parents are earlier events). "
              "When the inputs of some events change, those events and every event that depends on them through any "
              f"chain of parents must be recomputed; every other entry stays valid.\nparents = {json.dumps(parents)}\n"
              f"changed = {json.dumps(changed)}\nWhich events must be recomputed? Answer with the sorted JSON list of "
              "event indices." + SUFFIX)
    return prompt, descendants(parents, changed), {"parents": parents, "changed": changed}


def andor_cost(nodes):
    cost = []
    for n in nodes:
        if not n["deps"]:
            cost.append(1 if n["ok"] else None)
            continue
        cs = [cost[j] for j in n["deps"]]
        if n["mode"] == "and":
            v = None if (not n["ok"] or any(c is None for c in cs)) else 1 + max(cs)
        else:
            good = [c for c in cs if c is not None]
            v = None if (not n["ok"] or not good) else 1 + min(good)
        cost.append(v)
    return cost


def gen_proof_depth(rng, i):
    n = rng.randint(36, 56)
    nodes = []
    for k in range(n):
        deps = sorted(rng.sample(range(max(0, k - 8), k), min(k, rng.randint(1, 3)))) if k else []
        nodes.append({"ok": rng.random() < 0.9, "mode": rng.choice(["and", "or"]), "deps": deps})
    cost = andor_cost(nodes)
    head = n - 1
    while head > 0 and not nodes[head]["deps"]:
        head -= 1
    prompt = ("Lemmas form an AND/OR dependency DAG (deps are earlier lemmas). A lemma with ok=false can never be proven. "
              "A lemma with no deps costs 1 if ok. An AND lemma needs all deps proven and costs 1 + max(dep costs); an OR "
              "lemma needs at least one proven dep and costs 1 + min(proven dep costs). This is the recursive depth bound "
              f"cost(head) = 1 + max/min cost(premises).\nlemmas = {json.dumps(nodes)}\nWhat is the cost of lemma {head}? "
              "Answer with an integer, or null if it cannot be proven." + SUFFIX)
    return prompt, cost[head], {"nodes": nodes, "head": head}


COMPONENTS = [
    ("strict prefix memory: event i reads states of events j < i", True),
    ("causal self-attention over the current state at j <= i", True),
    ("router input is the running mean of states over positions 0..i", True),
    ("router input is the mean of states over all positions of the sequence", False),
    ("halting head reads the confidence of positions 0..i", True),
    ("halting head reads the confidence averaged over the whole sequence", False),
    ("error feedback adds the previous loop's answer distribution at the same position", True),
    ("relative position bias indexed by i - j for allowed j", True),
    ("memory bank includes the next position's previous-loop state", False),
    ("loss-free LayerNorm over the width of each position", True),
    ("batch-level normalisation of states across all positions before the readout", False),
    ("loop-index embedding added to stored keys", True),
]


def gen_causality_audit(rng, i):
    k = rng.randint(8, 12)
    comps = rng.sample(COMPONENTS, k)
    if rng.random() < 0.5:   # half the designs are causal
        comps = [c for c in comps if c[1]] or [COMPONENTS[0]]
        while len(comps) < 3:
            c = rng.choice([c for c in COMPONENTS if c[1]])
            if c not in comps:
                comps.append(c)
    leaks = sorted(idx for idx, c in enumerate(comps) if not c[1])
    prompt = ("A looped transformer predicts the label of position i from tokens 0..i only (causal labels). "
              "A design is causal if no component lets the output at position i depend on tokens after i.\n"
              "Components:\n" + "\n".join(f"{n}. {c[0]}" for n, c in enumerate(comps)) +
              "\nList the indices of the components that break causality (empty list if the design is causal). "
              "Answer with the sorted JSON list." + SUFFIX)
    return prompt, leaks, {"components": [c[0] for c in comps]}


DESIGN_TARGETS = [("mix", "parallel soft mixture with no manager"), ("sequential", "modules applied in series within each loop"),
                  ("hrm", "slow/fast GRU manager over a soft mixture"), ("single", "one recurrent block"),
                  ("sparse_st", "straight-through top-1 routing with a manager")]


def gen_design_budget(rng, i):
    routing, desc = rng.choice(DESIGN_TARGETS)
    vocab, n_out = rng.choice([16, 32, 64]), rng.choice([2, 7])
    probe = _rand_config(rng)
    probe.update({"routing": routing, "n_types": 1 if routing == "single" else rng.choice([2, 3, 4]), "tie_modules": False,
                  "memory": "prefix"})
    p = params_of(probe, vocab, n_out)
    lo, hi = int(p * 0.985), int(p * 1.015)        # difficulty v3: +-1.5% window, exact visit cap
    vmax = visits_of(probe)
    meta = {"routing": routing, "vocab": vocab, "n_out": n_out, "lo": lo, "hi": hi, "vmax": vmax, "reference": probe}
    prompt = (f"{ARCH_DOC}\n\nDesign a causal looped transformer for vocab = {vocab}, n_out = {n_out} that uses routing "
              f"'{routing}' ({desc}), memory 'prefix', has between {lo} and {hi} trainable parameters, and at most {vmax} "
              "module visits per position at inference. width must be divisible by heads, heads in 1..4, loops in 1..16, "
              "n_types in 2..4 unless routing is single (then 1). Answer with a JSON object with exactly the keys "
              f"{list(CONFIG_KEYS)}." + SUFFIX)
    return prompt, None, meta


def _check_design(task, ans):
    m = task.meta
    if not isinstance(ans, dict) or set(ans) != set(CONFIG_KEYS):
        return False
    if ans["routing"] != m["routing"] or ans["memory"] != "prefix":
        return False
    Config, *_ = _factory()
    cfg = Config.from_dict({k: ans[k] for k in CONFIG_KEYS})
    p = params_of(ans, m["vocab"], m["n_out"])
    return m["lo"] <= p <= m["hi"] and visits_of(ans) <= m["vmax"] and cfg.memory == "prefix"


MECHANISMS = {"manager": ("routing", "hrm", "mix"), "separate_weights": ("tie_modules", False, True),
              "composition": ("routing", "mix", "sequential"), "module_count": ("n_types", None, None)}


def gen_matched_control(rng, i):
    mech = rng.choice(["manager", "separate_weights", "composition", "params", "params", "params"])
    vocab, n_out = rng.choice([16, 32, 64]), rng.choice([2, 5, 7])
    heads = rng.choice([1, 2, 4])
    base = {"width": rng.choice([w for w in (16, 20, 24, 32, 40, 48) if w % heads == 0]), "heads": heads,
            "loops": rng.randint(2, 6), "memory": rng.choice(["prefix", "prev", "tied"]), "n_types": rng.randint(2, 4),
            "tie_modules": False}
    if mech == "manager":
        cand = {**base, "routing": "hrm"}
        rule = "differs from the candidate only in routing, which must be 'mix'"
    elif mech == "separate_weights":
        cand = {**base, "routing": rng.choice(["hrm", "mix", "sequential"])}
        rule = "differs from the candidate only in tie_modules"
    elif mech == "composition":
        cand = {**base, "routing": "mix"}
        rule = "differs from the candidate only in routing, which must be 'sequential'"
    else:
        cand = {**base, "routing": rng.choice(["hrm", "mix", "sequential"])}
        rule = ("is a single-block model (routing 'single', n_types 1, tie_modules false) with the same heads, loops and memory, "
                "whose parameter count is within 2% of the candidate's")
    p = params_of(cand, vocab, n_out)
    ref = dict(cand)
    if mech == "manager":
        ref["routing"] = "mix"
    elif mech == "separate_weights":
        ref["tie_modules"] = True
    elif mech == "composition":
        ref["routing"] = "sequential"
    else:
        best = None
        for w in range(max(8, cand["heads"] * 2), 129, cand["heads"]):
            c = {**cand, "routing": "single", "n_types": 1, "tie_modules": False, "width": w}
            gap = abs(params_formula(c, vocab, n_out) - p)
            if best is None or gap < best[0]:
                best = (gap, c)
        if best[0] > 0.02 * p:          # no single-block width lands within 2%: draw another candidate
            return gen_matched_control(rng, i)
        ref = best[1]
    prompt = (f"{ARCH_DOC}\n\nCandidate (vocab {vocab}, n_out {n_out}; {p} parameters): {json.dumps(cand)}.\n"
              f"Give the discriminating control configuration that {rule}. Answer with a JSON object with exactly the keys "
              f"{list(CONFIG_KEYS)}." + SUFFIX)
    return prompt, None, {"mech": mech, "cand": cand, "vocab": vocab, "n_out": n_out, "cand_params": p, "reference": ref}


def _check_control(task, ans):
    m = task.meta
    if not isinstance(ans, dict) or set(ans) != set(CONFIG_KEYS):
        return False
    Config, *_ = _factory()
    Config.from_dict({k: ans[k] for k in CONFIG_KEYS})
    cand = m["cand"]
    diff = {k for k in CONFIG_KEYS if ans[k] != cand[k]}
    if m["mech"] == "manager":
        return diff == {"routing"} and ans["routing"] == "mix"
    if m["mech"] == "separate_weights":
        return diff == {"tie_modules"} and ans["tie_modules"] is True
    if m["mech"] == "composition":
        return diff == {"routing"} and ans["routing"] == "sequential"
    same = all(ans[k] == cand[k] for k in ("heads", "loops", "memory"))
    single = ans["routing"] == "single" and ans["n_types"] == 1 and ans["tie_modules"] is False
    p = params_of(ans, m["vocab"], m["n_out"])
    return same and single and abs(p - m["cand_params"]) <= 0.02 * m["cand_params"]


ATTR_RULES = ("Registered interpretation rules (effect floor 0.05; a difference 'holds' when its 95% CI excludes 0 and its "
              "mean magnitude is at least the floor): a matched control within the floor of the mixture B explains the gain "
              "by its resource; if several do, report the first in this order: updates (A_cpu), params (E), flops (G), "
              "visits (F). If none does, check structure: if B - C (no manager) is within the floor, the manager is not "
              "needed; if B - D (tied weights) holds and is positive, separate module weights are required. Answer 'updates', "
              "'params', 'flops', 'visits' if a resource explains the gain, otherwise 'separate_weights' if required, "
              "otherwise 'manager' if B - C holds and is positive, otherwise 'unexplained'.")
ATTR_CONTROLS = (("A_cpu", "updates"), ("E", "params"), ("G", "flops"), ("F", "visits"))


def _ci(rng, mean, w):
    return [round(mean - w, 3), round(mean + w, 3)]


def gen_attribution(rng, i):
    truth = rng.choice(["updates", "params", "flops", "visits", "separate_weights", "manager", "unexplained"])
    rows = {}
    gain = round(rng.uniform(0.08, 0.3), 3)
    for ctl, res in ATTR_CONTROLS:
        explains = truth == res or (truth in [r for _, r in ATTR_CONTROLS] and
                                    [r for _, r in ATTR_CONTROLS].index(res) > [r for _, r in ATTR_CONTROLS].index(truth)
                                    and rng.random() < 0.3)
        m = round(rng.uniform(-0.03, 0.03), 3) if explains else round(gain * rng.uniform(0.5, 1.0), 3)
        if ctl == "A_cpu" and truth == "updates":
            m = round(-rng.uniform(0.06, 0.2), 3)   # control beats B: within/below floor of B
        rows[f"B - {ctl}"] = {"mean": m, "ci95": _ci(rng, m, round(rng.uniform(0.01, 0.03), 3))}
    resource_truth = truth in [r for _, r in ATTR_CONTROLS]
    c = round(rng.uniform(0.07, 0.15), 3) if truth == "manager" else round(rng.uniform(-0.03, 0.03), 3)
    dval = round(rng.uniform(0.08, 0.25), 3) if truth == "separate_weights" else round(rng.uniform(-0.03, 0.03), 3)
    if truth == "unexplained":
        c, dval = round(rng.uniform(-0.03, 0.03), 3), round(rng.uniform(-0.03, 0.03), 3)
    rows["B - C"] = {"mean": c, "ci95": _ci(rng, c, 0.02)}
    rows["B - D"] = {"mean": dval, "ci95": _ci(rng, dval, 0.02)}
    ans = attribution_answer(rows)
    prompt = (f"{ATTR_RULES}\nB beats the single-block reference A by {gain}. Paired seed-level contrasts:\n"
              f"{json.dumps(rows, indent=0)}\nWhat explains the mixture gain? Answer with a JSON string." + SUFFIX)
    return prompt, ans, {"rows": rows, "planted": truth}


def _holds(r):
    lo, hi = r["ci95"]
    return (lo > 0 or hi < 0) and abs(r["mean"]) >= 0.05


def attribution_answer(rows):
    for ctl, res in ATTR_CONTROLS:
        r = rows[f"B - {ctl}"]
        if r["mean"] < 0.05:          # within the floor of B, or the control is better
            return res
    if _holds(rows["B - D"]) and rows["B - D"]["mean"] > 0:
        return "separate_weights"
    if _holds(rows["B - C"]) and rows["B - C"]["mean"] > 0:
        return "manager"
    return "unexplained"


def quotient_ok(F, out, part):
    """F[a][s] transition, out[s] readout, part[s] block id: exact quotient iff blocks respect out and F."""
    n = len(out)
    for s in range(n):
        for t in range(n):
            if part[s] == part[t]:
                if out[s] != out[t]:
                    return False
                for a in range(len(F)):
                    if part[F[a][s]] != part[F[a][t]]:
                        return False
    return True


def gen_quotient_check(rng, i):
    n = rng.randint(14, 20)
    na = rng.randint(2, 3)
    k = rng.randint(4, n - 4)
    if rng.random() < 0.5:     # construct a genuine quotient, then maybe perturb
        part = [rng.randrange(k) for _ in range(n)]
        cls_out = [rng.randrange(2) for _ in range(k)]
        cls_next = [[rng.randrange(k) for _ in range(k)] for _ in range(na)]
        members = {c: [s for s in range(n) if part[s] == c] or [0] for c in range(k)}
        F = [[rng.choice(members[cls_next[a][part[s]]]) for s in range(n)] for a in range(na)]
        out = [cls_out[part[s]] for s in range(n)]
        if rng.random() < 0.4:
            s = rng.randrange(n)
            F[0][s] = rng.randrange(n)
    else:
        part = [rng.randrange(k) for _ in range(n)]
        F = [[rng.randrange(n) for _ in range(n)] for _ in range(na)]
        out = [rng.randrange(2) for _ in range(n)]
    ans = quotient_ok(F, out, part)
    prompt = ("Exact compaction contract: a map q from states to classes is an exact quotient of a finite machine when "
              "q(x) = q(y) implies o(x) = o(y) and q(F_a(x)) = q(F_a(y)) for every input a.\n"
              f"F = {json.dumps(F)} (F[a][s] is the next state)\no = {json.dumps(out)}\nq = {json.dumps(part)}\n"
              "Is q an exact quotient? Answer with a JSON boolean." + SUFFIX)
    return prompt, ans, {"F": F, "o": out, "q": part}


def gen_lowrank_crossover(rng, i):
    B, d = rng.randint(1, 96), rng.choice(range(16, 513, 16))
    r = rng.randint(1, 160)
    c = rng.choice([1, 2, 3])
    dense, low = B * d * d, 2 * B * d * r + c * B * d
    # difficulty v2: an extra c*B*d term for the rank-r path, and the crossover rank
    r_star = max(rr for rr in range(0, d + 1) if 2 * B * d * rr + c * B * d < dense) if 2 * B * d * 0 + c * B * d < dense else -1
    ans = {"saving": dense - low, "max_cheaper_rank": r_star}
    q = ("Give (a) saving = dense cost minus rank-r cost (negative if the rank-r form costs more) and (b) "
         "max_cheaper_rank = the largest integer rank (0..d) whose rank-r cost is strictly below the dense cost. Answer "
         "with a JSON object with keys saving and max_cheaper_rank.")
    prompt = (f"A d x d dense projection applied to B vectors costs B*d^2 multiply-accumulates; replacing it by a rank-r "
              f"factorisation (d x r then r x d) plus a per-vector correction costs 2*B*d*r + {c}*B*d.\n"
              f"B = {B}, d = {d}, r = {r}.\n{q}" + SUFFIX)
    return prompt, ans, {"B": B, "d": d, "r": r, "c": c}


def nrf_certificate(eta, a, u, res):
    from fractions import Fraction as Fr
    gamma = Fr(1)
    for e, coeffs, ui in zip(eta, a, u):
        q = sum(abs(Fr(c)) * (Fr(ui) / 2) ** (k + 1) for k, c in enumerate(coeffs))
        gamma *= 1 - Fr(e) + 2 * Fr(e) * q
    if gamma >= 1:
        return None
    return round(float(Fr(res) / (1 - gamma)), 4)


def gen_contraction_certificate(rng, i):
    from fractions import Fraction as Fr
    n = rng.randint(5, 6)
    eta = [str(Fr(rng.choice([1, 1, 2, 3]), 4)) for _ in range(n)]
    a = [[rng.randint(-3, 3) for _ in range(rng.randint(2, 3))] for _ in range(n)]
    u = [str(Fr(rng.choice([1, 1, 2, 3]), 2)) for _ in range(n)]
    res = str(Fr(rng.randint(1, 9), 100))
    prompt = ("Numerical-range fixed-point certificate for a loop update. For each coordinate i, "
              "q_i = sum_k |a_ik| (|u_i|/2)^k (k = 1, 2, ...), r_i = 1 - eta_i + 2 eta_i q_i, and Gamma = prod_i r_i. "
              "If Gamma < 1 the loop is a certified contraction and the distance to the fixed point is at most "
              "||Q(y) - y|| / (1 - Gamma); otherwise no certificate is issued.\n"
              f"eta = {json.dumps(eta)}\na = {json.dumps(a)} (a[i][k-1] is a_ik)\nu = {json.dumps(u)}\n||Q(y) - y|| = {res}\n"
              "Give the certified error bound rounded to 4 decimals, or null if Gamma >= 1. Answer with a JSON number or null." + SUFFIX)
    return prompt, nrf_certificate(eta, a, u, res), {"eta": eta, "a": a, "u": u, "res": res}


def gen_frontier_select(rng, i):
    """Budget-constrained choice among arm receipts (as in a tournament readout)."""
    n = rng.randint(7, 10)
    arms = []
    for k in range(n):
        arms.append({"arm": f"X{k}", "mean_exact": round(rng.uniform(0.3, 0.8), 3), "ci_half_width": round(rng.uniform(0.01, 0.06), 3),
                     "params": rng.choice(range(8_000, 170_000, 500)), "visits": rng.choice([4, 8, 12, 16]),
                     "train_cpu_s": round(rng.uniform(4, 40), 1)})
    pmax = rng.choice([30_000, 50_000, 80_000, 120_000])
    vmax = rng.choice([4, 8, 12, 16])
    cmax = round(rng.uniform(10, 35), 1)
    ok = [a for a in arms if a["params"] <= pmax and a["visits"] <= vmax and a["train_cpu_s"] <= cmax]
    if not ok:
        return gen_frontier_select(rng, i)
    best = max(ok, key=lambda a: a["mean_exact"])
    # arms statistically indistinguishable from the best (CI overlap) are tied; break ties by fewer visits, then params
    tied = [a for a in ok if a["mean_exact"] + a["ci_half_width"] >= best["mean_exact"] - best["ci_half_width"]]
    pick = min(tied, key=lambda a: (a["visits"], a["params"], a["arm"]))
    prompt = ("Choose the architecture for deployment from these tournament receipts. Constraints: params <= "
              f"{pmax}, inference visits <= {vmax}, train_cpu_s <= {cmax}. Among feasible arms, every arm whose interval "
              "[mean - h, mean + h] overlaps the best feasible arm's interval counts as tied with it; pick the tied arm with "
              "the fewest visits, then the fewest params, then the smallest name.\n"
              f"{json.dumps(arms, indent=0)}\nAnswer with the arm name as a JSON string." + SUFFIX)
    return prompt, pick["arm"], {"arms": arms, "pmax": pmax, "vmax": vmax, "cmax": cmax}


GENERATORS = {"frontier_select": gen_frontier_select, "contraction_certificate": gen_contraction_certificate, "param_count": gen_param_count, "visit_accounting": gen_visit_accounting, "prefix_depth": gen_prefix_depth,
              "invalidation": gen_invalidation, "proof_depth": gen_proof_depth, "causality_audit": gen_causality_audit,
              "design_budget": gen_design_budget, "matched_control": gen_matched_control, "attribution": gen_attribution,
              "quotient_check": gen_quotient_check, "lowrank_crossover": gen_lowrank_crossover}
CHECKERS = {"param_count": _eq_int, "visit_accounting": _eq_json, "prefix_depth": _eq_int, "invalidation": _eq_json,
            "proof_depth": lambda t, a: (a is None and t.answer is None) or (t.answer is not None and _eq_int(t, a)),
            "causality_audit": _eq_json, "design_budget": _check_design, "matched_control": _check_control,
            "attribution": lambda t, a: a == t.answer, "quotient_check": lambda t, a: a is t.answer,
            "lowrank_crossover": _eq_json, "frontier_select": lambda t, a: a == t.answer,
            "contraction_certificate": lambda t, a: (a is None and t.answer is None) or
            (t.answer is not None and isinstance(a, (int, float)) and not isinstance(a, bool) and abs(a - t.answer) <= 1e-4)}

SPLIT_BASE = {"train": 1_000_000, "accept": 2_000_000, "test": 3_000_000, "dev": 4_000_000}


def make_task(family: str, split: str, index: int) -> Task:
    seed = SPLIT_BASE[split] + FAMILIES.index(family) * 10_000 + index
    rng = random.Random(seed)
    prompt, ans, meta = GENERATORS[family](rng, index)
    tid = hashlib.sha256(f"{family}|{split}|{index}|{prompt}".encode()).hexdigest()[:16]
    return Task(tid, family, split, prompt, ans, {**meta, "seed": seed})


def build(split: str, per_family: int, families=FAMILIES, exclude: set | None = None) -> list[Task]:
    """per_family tasks per family whose prompts are not in `exclude` (cross-split deduplication)."""
    out = []
    exclude = exclude or set()
    for f in families:
        i = got = 0
        seen = set()
        while got < per_family and i < per_family * 50:
            t = make_task(f, split, i)
            i += 1
            if t.prompt in exclude or t.prompt in seen:
                continue
            seen.add(t.prompt)
            out.append(t)
            got += 1
    return out


def build_partitions(n_train: int, n_accept: int, n_test: int, train_families=None) -> dict[str, list[Task]]:
    """Disjoint partitions; held-out families appear only in test."""
    train_families = train_families or tuple(f for f in FAMILIES if f not in HELDOUT_FAMILIES)
    test = build("test", n_test, FAMILIES)
    used = {t.prompt for t in test}
    accept = build("accept", n_accept, train_families, exclude=used)
    used |= {t.prompt for t in accept}
    train = build("train", n_train, train_families, exclude=used)
    return {"train": train, "accept": accept, "test": test}
