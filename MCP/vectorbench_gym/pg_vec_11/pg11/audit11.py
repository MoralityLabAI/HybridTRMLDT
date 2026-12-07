"""Audit PG11 archived scores, expert choice, timing coverage and freeze."""
import itertools,json
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from MCP.vectorbench_gym.gym import world,ndcg,recall
from MCP.vectorbench_gym.pilot11 import TRAIN,DEV,AUDIT,ARMS,SEEDS,NOISE,REPS,LENGTHS,THRESHOLDS,protocol,select,predicted,digest
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'pg11/run'
def load(p):return json.loads(p.read_text())
def main():
    p=load(P/'protocol.json'); f=load(P/'freeze.json');policy=f['policy']; assert p==protocol() and f['protocol_sha256']==digest(P/'protocol.json')
    assert not(set(TRAIN)&set(DEV+AUDIT) or set(DEV)&set(AUDIT))
    train=load(P/'train.json');dev=load(P/'dev.json')
    for rr,roots,name in ((train,TRAIN,'train'),(dev,DEV,'dev')):
        assert f[name+'_sha256']==digest(P/(name+'.json')); assert len(rr)==len(roots)*32*3 and {(r['root'],r['qi'],r['noise']) for r in rr}==set(itertools.product(roots,range(32),NOISE));assert all(len(r['x'])==30 and all(0<=v<=1+1e-12 for v in r['ndcg'].values()) for r in rr)
    x=np.array([r['x'] for r in train]);y=np.array([r['ndcg']['hard']-r['ndcg']['pairwise'] for r in train]);sc=StandardScaler().fit(x);lr=Ridge(alpha=10.).fit(sc.transform(x),y)
    for a,b in ((sc.mean_,policy['mean']),(sc.scale_,policy['scale']),(lr.coef_,policy['coef']),(lr.intercept_,policy['intercept'])):np.testing.assert_allclose(a,b,rtol=0,atol=1e-12)
    for k,opts in (('length',LENGTHS),('learned',THRESHOLDS)):
        v,stats=select(dev,policy,k,opts);assert stats==f[k+'_stats'] and v==policy['length' if k=='length' else 'threshold']
    rows=[];times=[];pools=[];hashes={};watches=[load(ROOT/'pg11/logs/fit.watch.json')]
    for root in AUDIT:
        path=P/f'{root}.json'; r=load(path);hashes[str(root)]=digest(path);watches.append(load(ROOT/f'pg11/logs/{root}.watch.json'));assert r['root']==root and r['freeze_sha256']==digest(P/'freeze.json');w=world(root)
        c={(v['qi'],v['noise']):v for v in r['pools']};assert len(c)==len(r['pools'])==96 and set(c)==set(itertools.product(range(32),NOISE))
        for k,v in c.items():
            q=w.queries[k[0]];ids=v['ids'];assert len(ids)==len(set(ids))==96 and all(0<=i<len(w.docs) for i in ids);assert v['family']==q.family and abs(v['coverage']-recall(ids,q.grades))<1e-12 and abs(v['ceiling']-ndcg(sorted(ids,key=lambda i:-q.grades.get(i,0))[:10],q.grades))<1e-12
        a={(v['qi'],v['noise'],v['seed'],v['arm']):v for v in r['raw']};assert len(a)==len(r['raw'])==768 and set(a)=={(*k,s,h) for k in c for s in SEEDS for h in ARMS}
        for (qi,n,s,h),v in a.items():
            q=w.queries[qi];v0=c[qi,n];selected=h if h in ARMS[:2] else ('hard' if (v0['terms']>=policy['length'] if h=='length' else predicted(np.array(v0['x']),policy)>=policy['threshold']) else 'pairwise');assert v['selected']==selected and v['rank']==a[qi,n,s,selected]['rank'] and len(v['rank'])==len(set(v['rank']))==10 and set(v['rank'])<=set(v0['ids']);assert v['family']==q.family and abs(v['ndcg']-ndcg(v['rank'],q.grades))<1e-12 and abs(v['recall']-recall(v['rank'],q.grades))<1e-12 and v['ndcg']<=v0['ceiling']+1e-12
        t={(v['qi'],v['noise'],v['seed'],v['arm'],v['rep']):v for v in r['timings']};assert len(t)==len(r['timings'])==1536 and set(t)=={(*k,j) for k in a for j in range(REPS)};assert all(v['cpu_ns']>0 and v['selected']==a[k[:-1]]['selected'] for k,v in t.items())
        rows.extend(dict(root=root,**v) for v in a.values());times.extend(dict(root=root,**v) for v in t.values());pools.extend(dict(root=root,**v) for v in c.values())
    assert len(watches)==9 and all(w['status']=='COMPLETE' and w['peak_rss_mib']<=w['watchdog_mib']==2048 for w in watches)
    summary={};contrasts={};rng=np.random.default_rng(1111);draws=rng.integers(0,len(AUDIT),(10000,len(AUDIT)))
    for n in NOISE:
        rr=[v for v in rows if v['noise']==n];summary[str(n)]={}
        keys={(v['root'],v['qi'],v['seed'],v['arm']):v for v in rr};oracle={k[:3]:max(v['ndcg'],keys[(*k[:3],'hard')]['ndcg']) for k,v in keys.items() if k[3]=='pairwise'}
        for h in ARMS:
            v=[r for r in rr if r['arm']==h];summary[str(n)][h]=dict(ndcg=float(np.mean([r['ndcg'] for r in v])),recall=float(np.mean([r['recall'] for r in v])),hard_fraction=float(np.mean([r['selected']=='hard' for r in v])),regret=float(np.mean([oracle[r['root'],r['qi'],r['seed']]-r['ndcg'] for r in v])),by_family={fam:float(np.mean([r['ndcg'] for r in v if r['family']==fam])) for fam in ('exact','alias','twohop','noisy')})
            if h!='pairwise':
                d=np.array([np.mean([r['ndcg']-keys[r['root'],r['qi'],r['seed'],'pairwise']['ndcg'] for r in v if r['root']==root]) for root in AUDIT]);contrasts[f'{n}/{h}_minus_pairwise']=dict(delta=float(d.mean()),ci95=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),root_deltas=d.tolist())
        summary[str(n)]['oracle_ndcg']=float(np.mean(list(oracle.values())));summary[str(n)]['coverage']=float(np.mean([v['coverage'] for v in pools if v['noise']==n]));summary[str(n)]['ceiling']=float(np.mean([v['ceiling'] for v in pools if v['noise']==n]))
    timing={}
    for h in ARMS:
        t=np.array([v['cpu_ns'] for v in times if v['arm']==h]);timing[h]=dict(median_ms=float(np.median(t)/1e6),p95_ms=float(np.quantile(t,.95)/1e6),total_cpu_s=float(t.sum()/1e9))
    result=dict(status='PUBLIC_PILOT_ONLY',freeze_sha256=digest(P/'freeze.json'),fit_cpu_s=f['fit_cpu_s'],length=policy['length'],threshold=policy['threshold'],audit_variants=len(pools),ranking_rows=len(rows),timing_rows=len(times),summary=summary,contrasts=contrasts,timing=timing,workers=len(watches),peak_watchdog_rss_mib=max(w['peak_rss_mib'] for w in watches),receipt_hashes=hashes)
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
