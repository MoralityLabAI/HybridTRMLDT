"""PG-VEC-13 frozen score audit. No fitting, threshold search, or test access.
Run against the verified PG12 extraction, not an installed package of the same name.
Outputs aggregate-only statistics; no text, term names, qids, ranks, or checkpoints.
"""
import argparse
import hashlib
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

PARENT = 'b0d1f991536561a3eceb8588971702c4f393e503'
DATA = {
    'corpus.jsonl': 'a9139fa5a407c9593ff23acf27681fabcdb2f9892b2c6709a414ef712e08e219',
    'queries.jsonl': '5b1e3348341d1357bff4e94b4cb819113c577a738b2a22a88f6711ec267e5be5',
    'qrels/dev.tsv': 'e9f98b8e0bcbcf9c5d2f9d2a2ab113bb86bf7006a9f66256660375aa1d2e7232',
}
RECEIPT = 'e8461388166512ac9d7054b824a69e086bb8e66c948b78bb1d193530df181afe'
EXPERTS = ('pairwise_17', 'pairwise_29')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def spread(x):
    x = np.asarray(x, dtype=float)
    return float(np.ptp(x))


def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


@torch.inference_mode()
def components(model, x, mask, z):
    """Capture actual final readout, then reconstruct the exact mask-safe prior."""
    q = int(mask.sum())
    xx = torch.from_numpy(x[None, :, :, :q])
    mm = torch.from_numpy(mask[None, :q])
    zz = torch.from_numpy(z[None, :q])
    got = []
    hook = model.read.register_forward_hook(lambda _m, _i, o: got.append(o.detach()))
    try:
        score, logits = model(xx, mm, zz)
    finally:
        hook.remove()
    assert len(got) == 1
    read = got[0].squeeze(-1)
    w = logits.sigmoid() * mm
    channel = xx[:, -1, :, :, 0] * w[:, None, :]
    top = channel.topk(min(2, q), dim=-1).values
    bm = xx[:, -1, :, :, 3].masked_fill(~mm[:, None, :], 0).amax(-1)
    raw = torch.where(mm.sum(-1, keepdim=True)>1,
                      top.prod(-1)+.05*top.mean(-1), 1.05*top[..., 0]) + .01*bm
    prior = (raw-raw.amin(-1, keepdim=True))/(raw.amax(-1, keepdim=True)-raw.amin(-1, keepdim=True)).clamp_min(1e-8)
    err = float((score - (4*prior + read)).abs().max())
    assert err == 0., err
    return tuple(v[0].numpy() for v in (score, 4*prior, read, w, raw))


def query_probe(ix, text, grades, models, expected=None):
    from MCP.vectorbench_gym.pilot04 import topk
    from MCP.vectorbench_gym.pilot05 import lexical05
    from MCP.vectorbench_gym.pilot06 import compact
    from MCP.vectorbench_gym.pilot08 import query, candidates, rank_inputs
    from MCP.vectorbench_gym.gym import ndcg, recall

    terms, bfull, _, brank = lexical05(ix, text, False)
    q = len(terms)
    features = {'known_terms': q}
    scores = {'bm25': ndcg(brank, grades)}
    ranks = {'bm25': brank.tolist()}
    pools = {}
    comparisons = {}
    if 0 < q <= 32:
        ids, b, direct, bi, c, s = compact(ix, terms)
        assert np.allclose(b, bfull[ids], rtol=0, atol=1e-14)
        assert np.array_equal(ids[bi], brank)
        g = ids[topk(s[2])]
        ranks['graph'] = g.tolist()
        scores['graph'] = ndcg(g, grades)
        scores['graph_no_expansion'] = ndcg(ids[topk(s[0])], grades)
        saturated = direct >= 2
        # Two direct matches make both best channels exactly one at every pass.
        if q >= 2:
            best = np.sort(c[2], axis=0)[-2:]
            assert np.array_equal(np.all(best == 1., axis=0), saturated)
            assert np.all(best[:, saturated] == 1.)
            # Check analytic ordering consequence, without masking floating-point ties.
            features['all_bm_top10_saturated'] = float(np.all(saturated[bi]))
            features['saturated_doc_fraction'] = float(saturated.sum()/len(ix.docs))
        features.update(support_fraction=len(ids)/len(ix.docs),
                        direct_density=float(c[0].sum()/(q*len(ix.docs))),
                        expanded_density=float(np.count_nonzero(c[2])/(q*len(ix.docs))),
                        mean_idf=float(np.log1p(len(ix.docs)/ix.df[terms]).mean()),
                        mean_edge_degree=float(np.mean([len(ix.edges[t][0]) for t in terms])),
                        bm_top10_spread=spread(b[bi]),
                        graph_bm_top10_overlap=len(set(g)&set(brank))/10,
                        graph_bm_exact_order=float(np.array_equal(g,brank)),
                        graph_stage0_stage2_exact_order=float(np.array_equal(topk(s[0]),topk(s[2]))))
        if q >= 2 and features['all_bm_top10_saturated']:
            features['saturated_condition_rank_match'] = float(np.array_equal(g,brank))
    else:
        ranks['graph'] = ranks['bm25']
        scores['graph'] = scores['bm25']
    if 0 < q <= 16:
        d = query(ix,text)
        a = candidates(d,d['z'][:q,0]**2)
        cand = d['ids'][a]
        x, mask, z = rank_inputs(d,a)
        bpool = d['b'][a]
        features['bm_top10_in_pool'] = len(set(brank)&set(cand))/10
        scores['pool_bm25'] = ndcg(cand[topk(bpool)], grades)
        scores['pool_graph'] = ndcg(cand[topk(d['s'][2,a])], grades)
        features['candidate_recall'] = recall(cand,grades)
        features['candidate_ceiling'] = ndcg(sorted(cand,key=lambda i:-grades.get(int(i),0))[:10],grades)
        features['bm_pool_spread'] = spread(bpool)
        for arm,model in models.items():
            full,prior,read,w,raw=components(model,x,mask,z)
            ranks[arm]=cand[topk(full)].tolist()
            pools[arm]=cand.tolist()
            for suffix,values in [('full',full),('prior',prior),('read',read)]:
                scores[arm+'_'+suffix]=ndcg(cand[topk(values)],grades)
            features.update({arm+'_gate_mean':float(w.mean()),arm+'_gate_std':float(w.std()),
                             arm+'_raw_prior_spread':spread(raw),arm+'_prior_spread':spread(prior),
                             arm+'_read_spread':spread(read),arm+'_read_bm_corr':corr(read,bpool),
                             arm+'_prior_bm_corr':corr(prior,bpool),arm+'_full_bm_corr':corr(full,bpool)})
    else:
        for arm in models:
            ranks[arm]=ranks['bm25']
    if expected is not None:
        for arm,rank in ranks.items():
            comparisons[arm+'_rank_match']=float(rank==expected[arm]['rank'])
            if arm in models:
                comparisons[arm+'_pool_match']=float(pools.get(arm)==expected[arm]['pool'])
    return {'eligible':0<q<=16,'features':features,'scores':scores,'parity':comparisons}


def summarize(rows):
    def metrics(key):
        out={}
        for name in sorted(set().union(*(set(r[key]) for r in rows))):
            v=np.array([r[key][name] for r in rows if r[key].get(name) is not None],dtype=float)
            assert np.all(np.isfinite(v))
            if len(v):
                out[name]=dict(n=len(v),mean=float(v.mean()),p10=float(np.quantile(v,.1)),median=float(np.median(v)),p90=float(np.quantile(v,.9)))
        return out
    return dict(queries=len(rows),features=metrics('features'),scores=metrics('scores'),parity=metrics('parity'))


def synthetic(models, root_limit):
    from MCP.vectorbench_gym.gym import world
    from MCP.vectorbench_gym.pilot06 import Index06
    from MCP.vectorbench_gym.pilot10 import TRAIN
    rows=[]
    for root in TRAIN[:root_limit or None]:
        w=world(root);ix=Index06(w.docs);rng=np.random.default_rng(root+908000)
        vocab=ix.vectorizer.get_feature_names_out(); allterms=np.arange(len(vocab))
        for query in w.queries:
            orig=ix.vectorizer.transform([query.text]).indices
            extra=rng.choice(np.setdiff1d(allterms,orig),6,replace=False)
            for noise in (0,3,6):
                text=query.text+' '+' '.join(vocab[extra[:noise]]) if noise else query.text
                row=query_probe(ix,text,query.grades,models);row['noise']=noise;rows.append(row)
    return dict(all=summarize(rows),by_noise={str(n):summarize([r for r in rows if r['noise']==n]) for n in (0,3,6)})


def external(work, models, dataset, receipt):
    from MCP.vectorbench_gym.pilot04 import load_beir
    from MCP.vectorbench_gym.pilot06 import Index06
    assert all(sha(dataset/k)==v for k,v in DATA.items()), 'data digest drift'
    assert sha(receipt)==RECEIPT, 'original PG12 private receipt digest drift'
    parent=json.loads(receipt.read_text()); assert parent['queries']==188
    assert parent['data_sha256']==DATA
    docs,qs=load_beir(dataset,'dev',100000,5000); assert len(docs)==5183 and len(qs)==188
    expected={(str(r['qi']),r['arm']):r for r in parent['rows']}; assert len(expected)==752
    ix=Index06(docs);rows=[]
    for qi,text,grades,_ in qs:
        ref={a:expected[str(qi),a] for a in ('bm25','graph',*EXPERTS)}
        rows.append(query_probe(ix,text,grades,models,ref))
    eligible=[r for r in rows if r['eligible']];assert len(eligible)==159
    return dict(all=summarize(rows),eligible=summarize(eligible),fallback=summarize([r for r in rows if not r['eligible']]),data_sha256=DATA,parent_receipt_sha256=RECEIPT)


def main():
    p=argparse.ArgumentParser();p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--dataset',type=Path);p.add_argument('--parent-receipt',type=Path);p.add_argument('--root-limit',type=int,default=0)
    a=p.parse_args();assert not a.out.exists() and 0<=a.root_limit<=8;assert bool(a.dataset)==bool(a.parent_receipt)
    sys.path.insert(0,str(a.work.resolve()));from MCP.vectorbench_gym.pilot11 import experts,hashes
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);t=time.process_time()
    models={k:v for k,v in experts().items() if k in EXPERTS};assert set(models)==set(EXPERTS)
    syn=synthetic(models,a.root_limit); ext=external(a.work,models,a.dataset,a.parent_receipt) if a.dataset else None
    parity=ext['all']['parity'] if ext else {}; passed=all(x['mean']==1. for x in parity.values())
    status='DIAGNOSTIC_EXTERNAL_COMPLETE' if ext and passed else 'PARENT_RANK_DRIFT' if ext else 'SYNTHETIC_PREFLIGHT_ONLY'
    r=dict(status=status,parent_commit=PARENT,source_sha256=sha(__file__),checkpoint_sha256={k:v for k,v in hashes().items() if k in EXPERTS},synthetic=syn,external=ext,process_cpu_s=time.process_time()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n');print(status,flush=True);return int(not passed)

if __name__=='__main__':raise SystemExit(main())
