"""Recompute quality, timing, and parity summaries from the archived PG07 rows."""
import json, hashlib, itertools
from pathlib import Path
import numpy as np
from MCP.vectorbench_gym.gym import world,ndcg,recall
from MCP.vectorbench_gym.dispatch07 import choose,policy_cost
from MCP.vectorbench_gym.pilot07 import summary
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'pg07'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())

def main():
    v=P/'variable';f=load(v/'freeze.json');a=load(v/'audit.json');d=load(v/'dev.json');m=load(v/'maskfix_replay.json');df=load(P/'dispatch/freeze.json');dd=load(P/'dispatch/dev.json');da=load(P/'dispatch/audit.json')
    assert f['source_sha256']==sha(ROOT/'MCP/vectorbench_gym/pilot07.py') and df['source_sha256']==sha(ROOT/'MCP/vectorbench_gym/dispatch07.py')
    assert a['freeze_sha256']==sha(v/'freeze.json') and m['original_freeze_sha256']==sha(v/'freeze.json') and m['original_audit_sha256']==sha(v/'audit.json') and m['source_sha256']==sha(ROOT/'MCP/vectorbench_gym/maskfix07.py')
    assert set(f['train']).isdisjoint(f['dev']+f['audit']) and set(f['dev']).isdisjoint(f['audit']) and set(df['dev']).isdisjoint(df['audit'])
    assert f['base_sha256']==df['base_sha256']==sha(ROOT/'checkpoints/loop_17.pt')
    assert all(sha(v/(k+'.pt'))==h for k,h in f['checkpoint_sha256'].items())
    arms={'bm25','graph','frozen_router','frozen_neural',*f['checkpoint_sha256']}; worlds={r:world(r) for r in f['dev']+f['audit']}
    for rec,roots in ((d,f['dev']),(a,f['audit'])):
        raw=rec['raw'];keys={(r['root'],r['qi'],r['noise'],r['arm']) for r in raw};expected=set(itertools.product(roots,range(32),(0,3,6),arms));assert len(raw)==len(keys) and keys==expected
        for r in raw:
            q=worlds[r['root']].queries[r['qi']];rank=r['rank'];assert len(rank)==len(set(rank))==10 and all(0<=i<len(worlds[r['root']].docs) for i in rank)
            assert r['family']==q.family and abs(r['ndcg']-ndcg(rank,q.grades))<1e-12 and abs(r['recall']-recall(rank,q.grades))<1e-12
            if r['arm'] in f['checkpoint_sha256']:
                p=np.array(r['term_prob']);y=np.array(r['term_member']);assert len(p)==len(y) and np.all((p>=0)&(p<=1)) and set(y)<=set((0,1)) and int((y==0).sum())==r['noise']
                assert abs(r['member_accuracy']-np.mean((p>=.5)==y))<1e-12
        assert rec['summary']==summary(raw)
    assert m['rank_matches']==len(f['audit'])*32*3*len(f['checkpoint_sha256']) and m['max_original_score_delta']==0
    root_deltas={};rng=np.random.default_rng(4707);s=a['summary'];paired={};raw=a['raw']
    for n in (0,3,6):
        rr=[]
        for root in f['audit']:
            val={k:np.mean([r['ndcg'] for r in raw if r['root']==root and r['noise']==n and r['arm']==k]) for k in f['checkpoint_sha256']}
            rr.append(float(np.mean([val[f'aux_{i}']-val[f'rank_{i}'] for i in f['seeds']])))
        boot=np.array(rr)[rng.integers(0,len(rr),(10000,len(rr)))].mean(1);paired[str(n)]=dict(delta=float(np.mean(rr)),ci95=np.quantile(boot,[.025,.975]).tolist(),root_deltas=rr)
    mean_arms={k:{str(n):float(np.mean([s[f'{k}_{i}'][str(n)]['ndcg'] for i in f['seeds']])) for n in (0,3,6)} for k in ('aux','rank')}
    for records,roots,is_audit in ((dd,df['dev'],False),(da,df['audit'],True)):
        expected={(r,n,o) for r in roots for n in (1008,10000,32000) for o in ((False,) if n==1008 else (False,True))};assert {(r['root'],r['docs'],r['overlap']) for r in records}==expected and len(records)==len(expected)
        for r in records:
            qids={x['qi'] for x in r['parity']};assert len(qids)==len(r['parity'])==6
            for x in r['parity']:
                assert x['match']==(x['dense_rank']==x['compact_rank'] and x['dense_action']==x['compact_action']) and x['match'];assert 0<=x['support']<=r['docs'] and 0<=x['density_bound']<=1
            ta=['dense','compact','estimate']+(['dispatch'] if is_audit else []);keys={(x['qi'],x['rep'],x['arm']) for x in r['timings']};assert keys==set(itertools.product(qids,range(df['reps']),ta)) and len(keys)==len(r['timings'])
            for x in r['timings']:
                assert x['cpu_ns']>0
                if x['arm']=='dispatch':
                    z=next(y for y in r['parity'] if y['qi']==x['qi']);assert x['actual']==choose(df['selected'],r['docs'],z['density_bound'])
    assert all(x['cpu_ns']==policy_cost(dd,x['rule']) for x in df['costs']) and df['selected']==min(df['costs'],key=lambda x:x['cpu_ns'])['rule']
    def agg(rr):
        t={a:np.array([v['cpu_ns'] for r in rr for v in r['timings'] if v['arm']==a]) for a in ('dense','compact','dispatch')};s={a:dict(median_ms=float(np.median(v)/1e6),p95_ms=float(np.quantile(v,.95)/1e6),total_cpu_s=float(v.sum()/1e9)) for a,v in t.items()};return dict(arms=s,vs_dense=float(1-t['dispatch'].sum()/t['dense'].sum()),vs_compact=float(1-t['dispatch'].sum()/t['compact'].sum()),mean_support=float(np.mean([v['support'] for r in rr for v in r['parity']])),queries=sum(len(r['parity']) for r in rr))
    groups={f'{n}_{"overlap" if o else "sparse"}':agg([r for r in da if r['docs']==n and r['overlap']==o]) for n in (1008,10000,32000) for o in ((False,) if n==1008 else (False,True))}
    watches={p.stem:load(p) for p in sorted(P.glob('*.watch.json'))};assert len(watches)==5 and all(v['status']=='COMPLETE' and v['peak_rss_mib']<=v['watchdog_mib']==2048 for v in watches.values())
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (v/'freeze.json',v/'dev.json',v/'audit.json',v/'maskfix_replay.json',P/'dispatch/freeze.json',P/'dispatch/dev.json',P/'dispatch/audit.json')}
    out=dict(status='PUBLIC_PILOT_ONLY',variable=dict(train_variants=32*2*len(f['train']),audit_variants=32*3*len(f['audit']),raw_audit_rows=len(a['raw']),audit_summary=s,mean_seed_ndcg=mean_arms,aux_minus_rank=paired,fit=f['fit'],maskfix=m),dispatch=dict(rule=df['selected'],dev_comparisons=sum(len(r['parity']) for r in dd),audit_comparisons=sum(len(r['parity']) for r in da),audit_timing_rows=sum(len(r['timings']) for r in da),aggregate=agg(da),groups=groups),watchdogs=watches,receipt_sha256=hashes)
    print(json.dumps(out,indent=2,sort_keys=True))
if __name__=='__main__':main()
