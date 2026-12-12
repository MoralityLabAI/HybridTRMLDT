"""Frozen TF-02A seed-disjoint forecasting scorer (NumPy only).

One JSONL per task/model stratum; raw probes and roster locks are separate receipts.
Run: python -m research_gym.trm_foundry.prospective rows.jsonl --out forecast.json
Self-test: python -m research_gym.trm_foundry.prospective --self-test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

FIT = (101, 103, 107, 109)
AUDIT = (211, 223, 227, 229)
GRID = tuple(range(0, 176, 5))
BASE = ('step', 'diag_exact', 'diag_cell', 'diag_loss', 'grad_norm', 'stable_rank')
AUG = BASE + ('z_excess',)


def z_feature(receipt):
    """Root-mean bounded z-margin gain minus the same roots' mean sham gain."""
    if not receipt['arms']['patch_z_only']['geometry_all_admitted'] or not receipt['shams']['sham_z']['geometry_all_admitted']:
        raise ValueError('unadmitted geometry')
    raw = receipt['raw_per_root']
    roots = raw['root_ids']
    z = np.asarray(raw['patch_z_margin'], dtype=float)
    sham = np.asarray(raw['sham_z_margins'], dtype=float)
    n = len(roots)
    if n < 4 or len(set(roots)) != n or receipt['n_pairs'] != n or z.shape != (n,) or sham.ndim != 2 or sham.shape[0] < 3 or sham.shape[1] != n:
        raise ValueError('invalid root/sham panel')
    if not np.isfinite(z).all() or not np.isfinite(sham).all() or np.any(abs(z) > 1) or np.any(abs(sham) > 1):
        raise ValueError('invalid bounded margin')
    return float(np.mean(z - sham.mean(axis=0)))


def build_examples(rows, horizon):
    if horizon not in (10, 25, 50):
        raise ValueError('unregistered horizon')
    index = {}
    for row in rows:
        key = (row['seed'], row['step'])
        if key[0] not in FIT + AUDIT or key[1] not in GRID or key in index:
            raise ValueError(f'unregistered or duplicate row {key}')
        if row['geometry_admitted'] is not True:
            raise ValueError(f'unadmitted probe {key}')
        vals = np.array([row[f] for f in AUG + ('eval_exact',)], dtype=float)
        if not np.isfinite(vals).all():
            raise ValueError(f'nonfinite row {key}')
        if any(not 0 <= row[f] <= 1 for f in ('diag_exact', 'diag_cell', 'eval_exact')) or not -2 <= row['z_excess'] <= 2:
            raise ValueError(f'out-of-range row {key}')
        if any(row[f] < 0 for f in ('diag_loss', 'grad_norm', 'stable_rank')):
            raise ValueError(f'negative observable {key}')
        index[key] = row
    expected = {(s, t) for s in FIT + AUDIT for t in GRID}
    if set(index) != expected:
        raise ValueError('incomplete frozen seed/checkpoint grid; report partial separately')
    examples = []
    for s, t in sorted(index):
        row = index[s, t]
        if (s, t + horizon) in index and row['diag_exact'] < .75:
            examples.append((s, row, int(index[s, t + horizon]['eval_exact'] >= .75)))
    return examples


def sigmoid(v):
    return 1 / (1 + np.exp(-np.clip(v, -35, 35)))


def fit_predict(train, test, fields):
    x = np.array([[r[f] for f in fields] for _, r, _ in train], dtype=float)
    y = np.array([v for _, _, v in train], dtype=float)
    xt = np.array([[r[f] for f in fields] for _, r, _ in test], dtype=float)
    if len(set(y)) < 2:
        raise ValueError('fit labels have one class')
    seeds = [s for s, _, _ in train]
    w = np.array([1 / seeds.count(s) for s in seeds]); w /= w.sum()
    mu = w @ x
    sd = np.sqrt(w @ ((x - mu) ** 2)); sd[sd < 1e-10] = 1
    x = np.column_stack((np.ones(len(x)), (x - mu) / sd))
    xt = np.column_stack((np.ones(len(xt)), (xt - mu) / sd))
    penalty = np.diag([1e-6] + [.1] * len(fields))
    beta = np.zeros(x.shape[1])
    # Fixed ridge-logistic objective; damped Newton with objective line search.
    def objective(b):
        v = x @ b
        return float(w @ (np.logaddexp(0, v) - y * v) + .5 * b @ penalty @ b)
    for _ in range(60):
        p = sigmoid(x @ beta)
        g = x.T @ (w * (p - y)) + penalty @ beta
        if np.max(abs(g)) < 1e-9:
            break
        h = x.T @ ((w * p * (1 - p))[:, None] * x) + penalty
        d = np.linalg.solve(h, g)
        rate = 1.
        while rate > 1e-8 and objective(beta - rate * d) > objective(beta):
            rate *= .5
        beta -= rate * d
    return sigmoid(xt @ beta)


def score(rows, horizon):
    examples = build_examples(rows, horizon)
    train = [e for e in examples if e[0] in FIT]
    test = [e for e in examples if e[0] in AUDIT]
    if {e[0] for e in train} != set(FIT) or {e[0] for e in test} != set(AUDIT):
        return {'horizon': horizon, 'status': 'NOT_ESTIMABLE', 'reason': 'no at-risk rows for a registered seed'}
    if len({e[2] for e in train}) < 2 or len({e[2] for e in test}) < 2:
        return {'horizon': horizon, 'status': 'NOT_ESTIMABLE', 'reason': 'one-class fit or audit'}
    p0 = fit_predict(train, test, BASE)
    p1 = fit_predict(train, test, AUG)
    by_seed = []
    predictions = []
    for s in AUDIT:
        ids = [i for i, e in enumerate(test) if e[0] == s]
        y = np.array([test[i][2] for i in ids])
        a, b = p0[ids], p1[ids]
        def ll(p):
            p = np.clip(p, 1e-12, 1-1e-12)
            return float(np.mean(-y*np.log(p)-(1-y)*np.log1p(-p)))
        b0, b1 = float(np.mean((a-y)**2)), float(np.mean((b-y)**2))
        by_seed.append({'seed': s, 'n': len(ids), 'events': int(y.sum()), 'brier_base': b0, 'brier_aug': b1, 'brier_gain': b0-b1, 'logloss_base': ll(a), 'logloss_aug': ll(b)})
        predictions.extend({'seed': s, 'step': test[i][1]['step'], 'label': test[i][2], 'p_base': float(p0[i]), 'p_aug': float(p1[i])} for i in ids)
    gain = float(np.mean([r['brier_gain'] for r in by_seed]))
    return {'horizon': horizon, 'status': 'DEVELOPMENT_PILOT_ONLY', 'fit_rows': len(train), 'audit_rows': len(test), 'fit_events': sum(e[2] for e in train), 'audit_events': sum(e[2] for e in test), 'seed_macro_brier_gain': gain, 'positive_seeds': sum(r['brier_gain'] > 0 for r in by_seed), 'by_seed': by_seed, 'predictions': predictions}


def self_test():
    rows = []
    for s in FIT + AUDIT:
        for t in GRID:
            rows.append(dict(seed=s, step=t, diag_exact=min(t/200, 1), diag_cell=.5+t/400, diag_loss=2-t/100, grad_norm=1., stable_rank=10., z_excess=(s % 3)/3, eval_exact=float(t >= 65+10*(s%3)), geometry_admitted=True))
    assert score(rows, 25)['status'] == 'DEVELOPMENT_PILOT_ONLY'
    assert score(rows, 25) == score(list(reversed(rows)), 25)
    assert len(score(rows, 25)['by_seed']) == 4
    for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], geometry_admitted=False)] + rows[1:]):
        try:
            score(bad, 25)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid grid accepted')
    receipt = {'n_pairs': 4, 'arms': {'patch_z_only': {'geometry_all_admitted': True}}, 'shams': {'sham_z': {'geometry_all_admitted': True}}, 'raw_per_root': {'root_ids': list(range(4)), 'patch_z_margin': [.5]*4, 'sham_z_margins': [[.1]*4]*3}}
    assert abs(z_feature(receipt)-.4) < 1e-10
    print('TF-02A self-test PASS (synthetic only)')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('rows', nargs='?', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--self-test', action='store_true')
    a = p.parse_args()
    if a.self_test:
        self_test(); return
    if a.rows is None or a.out is None:
        p.error('rows and --out required')
    rows = [json.loads(line) for line in a.rows.read_text(encoding='utf-8').splitlines() if line.strip()]
    result = {'schema': 'trm_foundry.prospective.v1', 'fit_seeds': FIT, 'audit_seeds': AUDIT, 'primary_horizon': 25, 'results': [score(rows, h) for h in (25, 10, 50)]}
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
