"""Audit saved PG06 receipts without loading model weights."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(root=ROOT):
    f=json.loads((root/'freeze.json').read_text()); result={'status':'PUBLIC_PILOT_ONLY','freeze_sha256':sha(root/'freeze.json'),'lanes':{},'receipt_hashes':{}}
    for lane,stems in [('audit',f['audit_roots']),('long',f['long_roots']),('scale',f['scale_docs'])]:
        arms=('router05','long_graph','long_neural','idf5') if lane=='long' else ('router05','compact','neural05','compact_neural');rs=[];parity=0
        for stem in stems:
            p=root/lane/f'{stem}.json';d=json.loads(p.read_text());w=json.loads((root/lane/f'{stem}.watchdog.json').read_text());h=sha(p);assert w['status']=='COMPLETE' and w['receipt_sha256']==h and d['source_sha256']==f['source_sha256'];assert max(w['peak_sampled_mib'],d['peak_rss_mib'])<=f['watchdog_mib'];result['receipt_hashes'][f'{lane}/{stem}.json']=h
            assert d['root']==(f['scale_root'] if lane=='scale' else stem) and d['docs']==(stem if lane=='scale' else 1008) and d['long']==(lane=='long');assert d['reps']==(f['scale_reps'] if lane=='scale' else f['long_reps'] if lane=='long' else f['reps'])
            qids={q['qi'] for q in d['quality']};q={(x['qi'],x['arm']):x for x in d['quality']};t={(x['qi'],x['arm'],x['rep']):x['cpu_ns'] for x in d['timings']};assert len(qids)==d['queries']==(f['scale_limit'] if lane=='scale' else 32) and len(q)==len(d['quality'])==len(qids)*len(arms) and len(t)==len(d['timings'])==len(q)*d['reps']
            for i in qids:
                for a in arms:assert len(q[i,a]['rank'])==10 and len(set(q[i,a]['rank']))==10 and all(0<=v<d['docs'] for v in q[i,a]['rank']) and all(t[i,a,k]>0 for k in range(d['reps']))
                if lane!='long':
                    for a,b in [('compact','router05'),('compact_neural','neural05')]:
                        assert all(q[i,a][k]==q[i,b][k] for k in ('rank','action','terms','ndcg','recall'));parity+=1
                else:assert q[i,'router05']['action']==0 and q[i,'long_graph']['action']==1 and q[i,'long_neural']['action']==2 and q[i,'idf5']['terms']==5 and q[i,'long_neural']['terms'] in (8,11)
            rs.append((d,w))
        def summarize(rr):
            m={}
            for a in arms:
                q=[x for d,w in rr for x in d['quality'] if x['arm']==a];t=np.array([x['cpu_ns'] for d,w in rr for x in d['timings'] if x['arm']==a]);m[a]=dict(ndcg=float(np.mean([x['ndcg'] for x in q])),recall=float(np.mean([x['recall'] for x in q])),median_ms=float(np.median(t)/1e6),p95_ms=float(np.quantile(t,.95)/1e6),total_cpu_s=float(t.sum()/1e9),mean_support=float(np.mean([x['support'] for x in q])),actions={str(i):sum(x['action']==i for x in q) for i in range(3)})
            return dict(arms=m,queries=sum(d['queries'] for d,w in rr),timing_records=sum(len(d['timings']) for d,w in rr),peak_rss_mib=max(max(d['peak_rss_mib'],w['peak_sampled_mib']) for d,w in rr),index_cpu_s=sum(d['index_cpu_s'] for d,w in rr))
        if lane=='scale':result['lanes'][lane]={str(d['docs']):summarize([(d,w)]) for d,w in rs}
        else:result['lanes'][lane]=summarize(rs)
        result['lanes'][lane]['parity_checks']=parity
    return result
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT),indent=2,sort_keys=True))
