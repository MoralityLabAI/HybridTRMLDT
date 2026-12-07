"""Recompute candidate and reranking metrics from archived public audit rows."""
import hashlib,json,itertools
from pathlib import Path
import numpy as np
from MCP.vectorbench_gym.gym import world,recall,ndcg
from MCP.vectorbench_gym.pilot08 import TRAIN,DEV,AUDIT,NOISE,SEEDS,POWERS
ROOT=Path(__file__).resolve().parents[1]; P=ROOT/'pg08/coverage'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text())
def main():
    f=load(P/'freeze.json'); assert f['source_sha256']==sha(ROOT/'MCP/vectorbench_gym/pilot08.py');assert (f['train'],f['dev'],f['audit'])==(TRAIN,DEV,AUDIT)
    assert not (set(TRAIN)&set(DEV+AUDIT) or set(DEV)&set(AUDIT))
    for a,h in f['parent_checkpoints'].items():assert sha(ROOT/'pg07/variable'/f'{a}.pt')==h
    dev=load(P/'dev.json'); assert {(r['root'],r['qi'],r['noise']) for r in dev}==set(itertools.product(DEV,range(32),NOISE)) and len(dev)==len(DEV)*32*3
    def dm(k,noise):return float(np.mean([r[k] for r in dev if r['noise'] in noise]))
    for k,s in f['dev_stats'].items():assert s==dict(clean=dm(k,(0,)),noisy=dm(k,(3,6)))
    s=f['dev_stats'];v=[p for p in POWERS if s[str(p)]['clean']>=s['base']['clean']-.02];power=max(v,key=lambda p:s[str(p)]['noisy']) if v else 0
    if power and s[str(power)]['noisy']<s['base']['noisy']:power=0
    assert power==f['selected_power']
    rows=[];hashes={};watches=[load(ROOT/'pg08/fit.watch.json')]; arms=['uniform','idf','old_gate','learned','oracle']
    for root in AUDIT:
        p=P/f'{root}.json';r=load(p);hashes[str(root)]=sha(p);w=load(P/f'{root}.watch.json');watches.append(w);assert r['root']==root and r['freeze_sha256']==sha(P/'freeze.json');raw=r['rows'];keys={(z['qi'],z['noise'],z['arm']) for z in raw};assert len(raw)==len(keys) and keys==set(itertools.product(range(32),NOISE,arms));wr=world(root)
        for z in raw:
            q=wr.queries[z['qi']];a=z['candidates'];assert len(a)==len(set(a))==96 and all(0<=i<len(wr.docs) for i in a) and z['root']==root and z['family']==q.family
            assert abs(z['recall96']-recall(a,q.grades))<1e-12 and z['any_hit']==bool(set(a)&set(q.grades));assert abs(z['ceiling']-ndcg(sorted(a,key=lambda i:-q.grades.get(i,0))[:10],q.grades))<1e-12
            assert set(z['ranks'])==set(map(str,SEEDS)); assert all(len(v)==len(set(v))==10 and set(v)<=set(a) for v in z['ranks'].values());assert abs(z['ndcg']-np.mean([ndcg(v,q.grades) for v in z['ranks'].values()]))<1e-12 and z['ndcg']<=z['ceiling']+1e-12
            assert z['candidate_cpu_ns']>0 and len(z['rerank_cpu_ns'])==len(SEEDS) and all(v>0 for v in z['rerank_cpu_ns']);assert sum(v==0 for v in z['term_member'])==z['noise'] and len(z['term_member'])==len(z['term_prob']) and all(0<=v<=1 for v in z['term_prob'])
        rows.extend(raw)
    assert all(w['status']=='COMPLETE' and w['peak_rss_mib']<=w['watchdog_mib']==2048 for w in watches)
    summary={}; contrasts={}; rng=np.random.default_rng(8008); draws=rng.integers(0,len(AUDIT),(10000,len(AUDIT)))
    for n in NOISE:
        rr=[r for r in rows if r['noise']==n]; summary[str(n)]={}
        for a in arms:
            arows=[r for r in rr if r['arm']==a]; summary[str(n)][a]={k:float(np.mean([r[k] for r in arows])) for k in ('recall96','any_hit','ceiling','ndcg')};summary[str(n)][a]['median_candidate_cpu_ms']=float(np.median([r['candidate_cpu_ns'] for r in arows])/1e6)
        for metric in ('recall96','ndcg'):
            for a,b in [('learned','uniform'),('idf','uniform'),('learned','idf'),('oracle','uniform')]:
                d=np.array([np.mean([r[metric] for r in rr if r['root']==root and r['arm']==a])-np.mean([r[metric] for r in rr if r['root']==root and r['arm']==b]) for root in AUDIT]);boot=d[draws].mean(1);contrasts[f'{n}/{metric}/{a}_minus_{b}']=dict(delta=float(d.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),root_deltas=d.tolist())
    result=dict(status='PUBLIC_PILOT_ONLY',freeze_sha256=sha(P/'freeze.json'),dev_sha256=sha(P/'dev.json'),audit_variants=len(AUDIT)*32*3,raw_rows=len(rows),rerank_executions=len(rows)*len(SEEDS),summary=summary,contrasts=contrasts,peak_watchdog_rss_mib=max(w['peak_rss_mib'] for w in watches),worker_count=len(watches),receipt_hashes=hashes)
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
