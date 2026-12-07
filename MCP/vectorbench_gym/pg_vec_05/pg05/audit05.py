"""Independent receipt consistency and paired-root timing audit."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(folder):
    folder=Path(folder); f=json.loads((folder/'freeze.json').read_text()); roots=f['audit_roots']; rs=[]; arms=('neural04','router04','neural05','cold05','cache05'); hashes={}
    for root in roots:
        p=folder/'audit'/f'{root}.json'; d=json.loads(p.read_text()); hashes[str(root)]=digest(p); assert d['root']==root and d['source_sha256']==f['source_sha256'] and d['reps']==f['reps'] and d['cache_mib']==f['cache_mib']
        rows={(q['qi'],q['arm']):q for q in d['quality']}; qids={q['qi'] for q in d['quality']}; assert len(rows)==len(d['quality'])==d['queries']*len(arms) and len(qids)==d['queries']==32
        times={(x['qi'],x['arm'],x['rep']):x['cpu_ns'] for x in d['timings']}; assert len(times)==len(d['timings'])==len(rows)*d['reps'] and all(v>0 for v in times.values())
        for q in qids:
            for a in arms:
                assert all((q,a,i) in times for i in range(d['reps']))
            for a,b in [('neural05','neural04'),('cold05','router04'),('cache05','router04')]:
                assert all(rows[q,a][k]==rows[q,b][k] for k in ('rank','action','terms','ndcg','recall'))
        assert all(c['cache_bytes']<=d['cache_mib']*2**20 for c in d['cache']); rs.append(d)
    out={}
    for a in arms:
        q=[v for d in rs for v in d['quality'] if v['arm']==a]; t=np.array([v['cpu_ns'] for d in rs for v in d['timings'] if v['arm']==a]); out[a]=dict(ndcg=float(np.mean([v['ndcg'] for v in q])),recall=float(np.mean([v['recall'] for v in q])),exact=float(np.mean([v['ndcg'] for v in q if v['family']=='exact'])),median_ms=float(np.median(t)/1e6),p95_ms=float(np.quantile(t,.95)/1e6),total_cpu_s=float(t.sum()/1e9),actions={str(i):sum(v['action']==i for v in q) for i in range(3)})
    contrasts={}; rng=np.random.default_rng(5505); draws=rng.integers(0,len(rs),size=(10000,len(rs)))
    for a,b in [('cold05','router04'),('cache05','router04'),('cold05','neural04'),('cache05','neural04'),('cold05','neural05'),('cache05','neural05'),('cache05','cold05'),('neural05','neural04')]:
        x=np.array([sum(t['cpu_ns'] for t in d['timings'] if t['arm']==a) for d in rs]); y=np.array([sum(t['cpu_ns'] for t in d['timings'] if t['arm']==b) for d in rs]); boot=1-x[draws].sum(1)/y[draws].sum(1); contrasts[f'{a}_vs_{b}']=dict(saving=float(1-x.sum()/y.sum()),ci95=list(map(float,np.quantile(boot,[.025,.975]))))
    hits=sum(c['hits'] for d in rs for c in d['cache']); misses=sum(c['misses'] for d in rs for c in d['cache']); return dict(status='PUBLIC_PILOT_ONLY',roots=roots,queries=sum(d['queries'] for d in rs),timing_records=sum(len(d['timings']) for d in rs),parity_checks=sum(d['queries']*3 for d in rs),peak_rss_mib=max(d['peak_rss_mib'] for d in rs),index_cpu_s=sum(d['index_cpu_s'] for d in rs),cache=dict(hits=hits,misses=misses,hit_rate=hits/(hits+misses),max_bytes=max(c['cache_bytes'] for d in rs for c in d['cache'])),arms=out,contrasts=contrasts,receipt_hashes=hashes)
if __name__=='__main__':print(json.dumps(audit(sys.argv[1]),indent=2,sort_keys=True))
