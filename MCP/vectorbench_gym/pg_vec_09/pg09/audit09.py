"""Independent receipt replay for PG09, using regenerated relevance judgments."""
import hashlib, itertools, json
from pathlib import Path
import numpy as np
from MCP.vectorbench_gym.gym import world, ndcg, recall
from MCP.vectorbench_gym.pilot09 import TRAIN, DEV, AUDIT, ARMS, POOLS, SEEDS, NOISE, EPOCHS, BATCH, protocol
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'pg09/run'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def main():
    p=load(P/'protocol.json'); assert p==protocol(); f=load(P/'freeze.json'); assert f['protocol_sha256']==sha(P/'protocol.json')
    assert not (set(TRAIN)&set(DEV+AUDIT) or set(DEV)&set(AUDIT))
    expected_models={f'{a}_{s}' for a in ('frozen',*ARMS) for s in SEEDS}; assert set(f['fits'])=={f'{a}_{s}' for a in ARMS for s in SEEDS}
    for seed in SEEDS:
        assert len({f['fits'][f'{a}_{seed}']['schedule_sha256'] for a in ARMS})==1
        for arm in ARMS:
            name=f'{arm}_{seed}'; r=f['fits'][name]; assert r==load(P/f'{name}.json'); assert r['checkpoint_sha256']==sha(P/f'{name}.pt') and r['protocol_sha256']==sha(P/'protocol.json')
            assert r['steps']==EPOCHS*len(TRAIN)*32*3//BATCH and r['pool_counts']==dict(uniform=768 if arm=='uniform' else 384 if arm=='mixed' else 0,idf=768 if arm=='idf' else 384 if arm=='mixed' else 0)
    rows=[]; candidates=[]; controls=[]; hashes={}; watch=[]
    for name in f['fits']:watch.append(load(ROOT/'pg09/logs'/f'{name}.watch.json'))
    for root in DEV+AUDIT:
        path=P/f'root_{root}.json'; r=load(path); hashes[str(root)]=sha(path);watch.append(load(ROOT/'pg09/logs'/f'root_{root}.watch.json'));assert r['root']==root and r['freeze_sha256']==sha(P/'freeze.json'); w=world(root)
        cr=r['candidates']; c={(x['qi'],x['noise'],x['pool']):x for x in cr}; expected=set(itertools.product(range(32),NOISE,POOLS));assert len(cr)==len(c) and set(c)==expected
        for x in cr:
            q=w.queries[x['qi']]; ids=x['ids'];assert len(ids)==len(set(ids))==96 and all(0<=i<len(w.docs) for i in ids);assert x['family']==q.family and abs(x['coverage']-recall(ids,q.grades))<1e-12 and abs(x['ceiling']-ndcg(sorted(ids,key=lambda i:-q.grades.get(i,0))[:10],q.grades))<1e-12
            if x['pool']=='uniform':
                for a in ('bm25','graph'):
                    rank=x[a];assert len(rank)==len(set(rank))==10 and all(0<=i<len(w.docs) for i in rank);controls.append(dict(root=root,qi=x['qi'],noise=x['noise'],family=q.family,arm=a,ndcg=ndcg(rank,q.grades),recall=recall(rank,q.grades)))
            candidates.append(dict(root=root,**x))
        raw=r['raw']; keys={(x['qi'],x['noise'],x['pool'],x['model']) for x in raw};assert len(raw)==len(keys) and keys=={(*k,m) for k in expected for m in expected_models}
        for x in raw:
            q=w.queries[x['qi']]; pool=c[x['qi'],x['noise'],x['pool']]; rank=x['rank'];assert x['root']==root and x['family']==q.family and len(rank)==len(set(rank))==10 and set(rank)<=set(pool['ids']);assert abs(x['ndcg']-ndcg(rank,q.grades))<1e-12 and abs(x['recall']-recall(rank,q.grades))<1e-12 and x['ndcg']<=pool['ceiling']+1e-12
        rows.extend(raw)
    assert len(watch)==18 and all(w['status']=='COMPLETE' and w['peak_rss_mib']<=w['watchdog_mib']==2048 for w in watch)
    def summarize(roots):
        rr=[x for x in rows if x['root'] in roots]; cc=[x for x in candidates if x['root'] in roots]; ct=[x for x in controls if x['root'] in roots]; out={}
        for pool in POOLS:
            out[pool]={}
            for n in NOISE:
                r=[x for x in rr if x['pool']==pool and x['noise']==n]; c=[x for x in cc if x['pool']==pool and x['noise']==n]; out[pool][str(n)]=dict(coverage=float(np.mean([x['coverage'] for x in c])),ceiling=float(np.mean([x['ceiling'] for x in c])),models={})
                for a in ('frozen',*ARMS):
                    v=[x for x in r if x['model'].startswith(a+'_')];out[pool][str(n)]['models'][a]={k:float(np.mean([x[k] for x in v])) for k in ('ndcg','recall')};out[pool][str(n)]['models'][a]['by_family']={fam:float(np.mean([x['ndcg'] for x in v if x['family']==fam])) for fam in ('exact','alias','twohop','noisy')}
        out['controls']={str(n):{a:float(np.mean([x['ndcg'] for x in ct if x['noise']==n and x['arm']==a])) for a in ('bm25','graph')} for n in NOISE}
        return out
    rng=np.random.default_rng(9009); draws=rng.integers(0,len(AUDIT),(10000,len(AUDIT))); contrasts={}
    for pool,n,a,b in itertools.product(POOLS,NOISE,ARMS,('frozen','uniform')):
        if a==b:continue
        d=[]
        for root in AUDIT:
            r=[x for x in rows if x['root']==root and x['pool']==pool and x['noise']==n];d.append(float(np.mean([x['ndcg'] for x in r if x['model'].startswith(a+'_')])-np.mean([x['ndcg'] for x in r if x['model'].startswith(b+'_')])))
        boot=np.array(d)[draws].mean(1);contrasts[f'{pool}/{n}/{a}_minus_{b}']=dict(delta=float(np.mean(d)),ci95=np.quantile(boot,[.025,.975]).tolist(),root_deltas=d)
    result=dict(status='PUBLIC_PILOT_ONLY',protocol_sha256=sha(P/'protocol.json'),freeze_sha256=sha(P/'freeze.json'),fit=f['fits'],dev=summarize(DEV),audit=summarize(AUDIT),contrasts=contrasts,raw_audit_rows=sum(x['root'] in AUDIT for x in rows),candidate_audit_rows=sum(x['root'] in AUDIT for x in candidates),raw_total_rows=len(rows),candidate_total_rows=len(candidates),workers=len(watch),peak_watchdog_rss_mib=max(w['peak_rss_mib'] for w in watch),receipt_hashes=hashes)
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
