"""PG11: single-expert routing using only pre-rerank query features."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .gym import ranking,ndcg,recall
from .pilot04 import atomic_json,topk
from .pilot08 import ROOT,records,candidates,rank_inputs,SEEDS,NOISE,digest
from .maskfix07 import MaskSafeRanker
TRAIN=list(range(4101,4109)); DEV=list(range(4201,4205)); AUDIT=list(range(4301,4309))
ARMS=('pairwise','hard','length','learned'); REPS=2
LENGTHS=(3,5,6,8,9,11,12,17); THRESHOLDS=(0.,.01,.02,.03,.04,.06,.08,.1,1.)

def hashes():
    f=json.loads((ROOT/'pg10/run/freeze.json').read_text())
    return {f'{a}_{s}':f['fits'][f'{a}_{s}']['checkpoint_sha256'] for a in ARMS[:2] for s in SEEDS}

def protocol():
    return dict(train=TRAIN,dev=DEV,audit=AUDIT,seeds=list(SEEDS),noise=list(NOISE),pool='idf',candidate_budget=96,reps=REPS,parents=hashes(),source_sha256=digest(__file__),parent_freeze_sha256=digest(ROOT/'pg10/run/freeze.json'),primary='learned minus pairwise at +6 terms; clean floor -0.02; length control; all arms; single expert per seed per execution',ridge_alpha=10.,lengths=list(LENGTHS),thresholds=list(THRESHOLDS),selection='maximize dev +6 delta subject to clean delta >= -.02; ties choose more conservative threshold',timing='warm shared index/query features/IDF pool excluded; include gate feature extraction, decision, tensor input assembly, single forward, top10; randomized arms per seed and repetition')

def experts():
    result={}
    for name,h in hashes().items():
        p=ROOT/'pg10/run'/f'{name}.pt'; assert digest(p)==h
        m=MaskSafeRanker().eval();m.load_state_dict(torch.load(p,weights_only=True));result[name]=m
    return result

def features(d):
    q=len(d['terms']); z=d['z'][:q].astype(float); b=d['b']; g=d['s'][2]; bi=topk(b); gi=topk(g)
    return np.r_[q,z.mean(0),z.max(0),z.std(0),b[bi[0]]-b[bi[1]],b[bi[0]]-b[bi[-1]],g[gi[0]]-g[gi[1]],g[gi[0]]-g[gi[-1]],len(set(bi)&set(gi))/10]

def predicted(x,f):
    return float(((x-np.array(f['mean']))/np.array(f['scale']))@np.array(f['coef'])+f['intercept'])

def choose(arm,d,policy):
    if arm in ARMS[:2]:return arm
    if arm=='length':return 'hard' if len(d['terms'])>=policy['length'] else 'pairwise'
    if arm=='learned':return 'hard' if predicted(features(d),policy)>=policy['threshold'] else 'pairwise'
    raise ValueError(arm)

@torch.inference_mode()
def rank(model,d,a):
    x,m,z=rank_inputs(d,a); q=int(m.sum())
    x=torch.from_numpy(x[None,:,:,:q]); m=torch.from_numpy(m[None,:q]); z=torch.from_numpy(z[None,:q]); scores,_=model(x,m,z)
    return d['ids'][a][ranking(scores[0].numpy())]

def live(models,seed,arm,d,a,policy):
    selected=choose(arm,d,policy)
    return selected,rank(models[f'{selected}_{seed}'],d,a)

def offline(roots,models):
    rows=[]
    for root in roots:
        for qi,q,n,d,_ in records(root):
            a=candidates(d,d['z'][:len(d['terms']),0]**2); row=dict(root=root,qi=qi,noise=n,family=q.family,x=features(d).tolist(),terms=len(d['terms']),ndcg={})
            for arm in ARMS[:2]:row['ndcg'][arm]=float(np.mean([ndcg(rank(models[f'{arm}_{s}'],d,a),q.grades) for s in SEEDS]))
            rows.append(row)
        print('offline',root,len(rows),flush=True)
    return rows

def select(rows,policy,kind,options):
    stats=[]
    for v in options:
        delta={n:[] for n in NOISE}; count=0
        for r in rows:
            hard=(r['terms']>=v) if kind=='length' else (predicted(np.array(r['x']),policy)>=v)
            delta[r['noise']].append((r['ndcg']['hard']-r['ndcg']['pairwise']) if hard else 0.);count+=int(hard)
        stats.append(dict(threshold=v,delta={str(n):float(np.mean(delta[n])) for n in NOISE},hard_count=count))
    admitted=[r for r in stats if r['delta']['0']>=-.02]; assert admitted
    best=max(admitted,key=lambda r:(r['delta']['6'],r['threshold']));return best['threshold'],stats

def fit(out):
    t=time.process_time();out.mkdir(parents=True,exist_ok=False);atomic_json(out/'protocol.json',protocol());models=experts();train=offline(TRAIN,models);dev=offline(DEV,models)
    x=np.array([r['x'] for r in train]); y=np.array([r['ndcg']['hard']-r['ndcg']['pairwise'] for r in train]);sc=StandardScaler().fit(x);lr=Ridge(alpha=10.).fit(sc.transform(x),y)
    policy=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_.tolist(),intercept=float(lr.intercept_));policy['length'],ls=select(dev,policy,'length',LENGTHS);policy['threshold'],gs=select(dev,policy,'learned',THRESHOLDS)
    atomic_json(out/'train.json',train);atomic_json(out/'dev.json',dev);atomic_json(out/'freeze.json',dict(protocol_sha256=digest(out/'protocol.json'),train_sha256=digest(out/'train.json'),dev_sha256=digest(out/'dev.json'),policy=policy,length_stats=ls,learned_stats=gs,fit_cpu_s=time.process_time()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024));print('freeze',policy['length'],policy['threshold'],flush=True)

def evaluate(out,root):
    assert root in AUDIT and json.loads((out/'protocol.json').read_text())==protocol(); f=json.loads((out/'freeze.json').read_text());assert f['protocol_sha256']==digest(out/'protocol.json');policy=f['policy'];models=experts();rng=np.random.default_rng(root);t=time.process_time();raw=[];timings=[];pools=[]
    for qi,q,n,d,_ in records(root):
        a=candidates(d,d['z'][:len(d['terms']),0]**2);ids=d['ids'][a];pools.append(dict(qi=qi,noise=n,family=q.family,ids=ids.tolist(),coverage=recall(ids,q.grades),ceiling=ndcg(sorted(ids,key=lambda i:-q.grades.get(int(i),0))[:10],q.grades),terms=len(d['terms']),x=features(d).tolist()))
        for s in SEEDS:
            expected={}
            for rep in range(REPS):
                for arm in rng.permutation(ARMS):
                    start=time.process_time_ns();selected,r=live(models,s,arm,d,a,policy);elapsed=time.process_time_ns()-start;v=dict(selected=selected,rank=r.tolist())
                    if rep==0:expected[arm]=v
                    else:assert v==expected[arm]
                    timings.append(dict(qi=qi,noise=n,seed=s,arm=str(arm),rep=rep,cpu_ns=elapsed,selected=selected))
            for arm,v in expected.items():
                assert v==expected[v['selected']]
                raw.append(dict(qi=qi,noise=n,family=q.family,seed=s,arm=str(arm),**v,ndcg=ndcg(v['rank'],q.grades),recall=recall(v['rank'],q.grades)))
    atomic_json(out/f'{root}.json',dict(root=root,freeze_sha256=digest(out/'freeze.json'),raw=raw,timings=timings,pools=pools,cpu_s=time.process_time()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024));print(root,len(raw),len(timings),flush=True)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);p=argparse.ArgumentParser();p.add_argument('stage',choices=('fit','audit'));p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=int);a=p.parse_args()
    if a.stage=='fit':fit(a.out)
    else:assert not (a.out/f'{a.root}.json').exists();evaluate(a.out,a.root)
if __name__=='__main__':main()
