"""Public CPU crossover: frozen dense/compact operators; learned threshold dispatch."""
import argparse, gc, itertools, json, resource, time
from pathlib import Path
import numpy as np
import torch
from .gym import world, ndcg
from .pilot04 import fixture, config, atomic_json
from .pilot05 import run05
from .pilot06 import Index06, run06, states
from .pilot07 import digest

DEV=(2701,2702); AUDIT=(2801,2802,2803); SIZES=(1008,10000,32000); REPS=2

def corpus(root,n,overlap):
    docs,qs=fixture(root,n)
    if overlap:
        rng=np.random.default_rng(root+1234567); vocab=sorted({w for d in docs[:1008] for w in d.split() if w.startswith('w')})
        for i in range(1008,n):
            docs[i]='archive additional '+ ' '.join(rng.choice(vocab,12,replace=False))
    return docs,[qs[i] for i in (0,4,8,16,24,28)]

def estimate(ix,text):
    terms=ix.vectorizer.transform([text]).indices
    reach=set().union(*(states(ix,int(t))[-1] for t in terms))
    upper=min(len(ix.docs),sum(int(ix.df[t]) for t in reach)+96)
    return upper/len(ix.docs)

def choose(rule,n,density=None):
    kind,threshold,cap=rule
    if kind=='dense':return 'dense'
    if kind=='compact':return 'compact'
    if n<threshold:return 'dense'
    return 'compact' if kind=='size' or density<=cap else 'dense'

def measure(root,n,overlap,base,gate,p,rule=None):
    docs,qs=corpus(root,n,overlap); t=time.process_time();ix=Index06(docs);build=time.process_time()-t; rng=np.random.default_rng(root+n+int(overlap));raw=[];parity=[]
    for qi,text,grades,fam in qs:
        dr,da,dt=run05(ix,text,base,gate,p);cr,ca,ct,support=run06(ix,text,base,gate,p);ok=np.array_equal(dr,cr) and (da,dt)==(ca,ct)
        density=estimate(ix,text); parity.append(dict(qi=qi,match=bool(ok),dense_rank=dr.tolist(),compact_rank=cr.tolist(),dense_action=da,compact_action=ca,dense_ndcg=ndcg(dr,grades),compact_ndcg=ndcg(cr,grades),support=support,density_bound=density))
        for rep in range(REPS):
            arms=['dense','compact','estimate']+(['dispatch'] if rule is not None else [])
            for arm in rng.permutation(arms):
                t=time.process_time_ns();actual=arm
                if arm=='estimate': d=estimate(ix,text);r=None
                else:
                    if arm=='dispatch':
                        d=estimate(ix,text) if rule[0]=='density' and n>=rule[1] else None
                        actual=choose(rule,n,d)
                    if actual=='dense':r,a,k=run05(ix,text,base,gate,p)
                    else:r,a,k,_=run06(ix,text,base,gate,p)
                elapsed=time.process_time_ns()-t
                if r is not None:
                    expected=(dr,da,dt) if actual=='dense' else (cr,ca,ct)
                    assert np.array_equal(r,expected[0]) and (a,k)==expected[1:]
                raw.append(dict(qi=qi,rep=rep,arm=str(arm),actual=actual,cpu_ns=elapsed))
    result=dict(root=root,docs=n,overlap=overlap,index_cpu_s=build,parity=parity,timings=raw,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    del ix,docs;gc.collect();return result

def policy_cost(rows,rule):
    total=0
    for row in rows:
        n=row['docs'];d={p['qi']:p['density_bound'] for p in row['parity']}; t={(r['qi'],r['rep'],r['arm']):r['cpu_ns'] for r in row['timings']}
        for qi in d:
            for rep in range(REPS):
                arm=choose(rule,n,d[qi]);total+=t[qi,rep,arm]
                if rule[0]=='density' and n>=rule[1]:total+=t[qi,rep,'estimate']
    return total

def stage(out,mode):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);out=Path(out);out.mkdir(parents=True,exist_ok=True);f,base,_,g=config();p=f['selection']['penalty']
    if mode=='dev':roots=DEV;rule=None
    else:
        freeze=json.loads((out/'freeze.json').read_text());assert freeze['source_sha256']==digest(__file__) and freeze['base_sha256']==f['checkpoint_sha256'];roots=AUDIT;rule=freeze['selected']
    rows=[]
    for root,n in itertools.product(roots,SIZES):
        for overlap in ((False,) if n==1008 else (False,True)):
            result=measure(root,n,overlap,base,g,p,rule);rows.append(result);print(root,n,overlap,'parity',sum(x['match'] for x in result['parity']),flush=True)
            atomic_json(out/f'{mode}_partial.json',rows)
    atomic_json(out/f'{mode}.json',rows)
    if mode=='dev':
        rules=[('dense',0,0),('compact',0,0)]+[('size',n,1.) for n in SIZES]+[('density',n,cap) for n in SIZES for cap in (.1,.25,.5,.75,1.)]
        costs=[dict(rule=r,cpu_ns=policy_cost(rows,r)) for r in rules];best=min(costs,key=lambda r:r['cpu_ns'])
        atomic_json(out/'freeze.json',dict(source_sha256=digest(__file__),base_sha256=f['checkpoint_sha256'],dev=DEV,audit=AUDIT,reps=REPS,selected=best['rule'],costs=costs,criterion='minimum estimated dev CPU including density estimation; ties first'))
        print('selected',best,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=('dev','audit'),required=True);a=p.parse_args();stage(a.out,a.stage)
