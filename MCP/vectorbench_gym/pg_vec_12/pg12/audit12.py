"""Recompute fixture metrics and check archived MCP accounting; no external-data claims."""
import itertools,json
from pathlib import Path
import numpy as np
from MCP.vectorbench_gym.pilot04 import load_beir
from MCP.vectorbench_gym.gym import ndcg,recall
from MCP.vectorbench_gym.pilot12 import ARMS,sha
from MCP.vectorbench_gym.pilot11 import hashes
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'pg12'
def load(p):return json.loads(p.read_text())
def main():
    f=load(P/'fixture.json');w=load(P/'fixture.watch.json');d=ROOT/'smoke/natural_fixture';docs,qs=load_beir(d,'test',100000,5000);qrels={i:g for i,_,g,_ in qs}
    assert f['status']=='FIXTURE_ONLY' and f['docs']==len(docs) and f['queries']==len(qs) and f['provenance'] is None
    assert f['source_sha256']==sha(ROOT/'MCP/vectorbench_gym/pilot12.py') and f['checkpoint_sha256']=={k:v for k,v in hashes().items() if k in ARMS}
    assert all(sha(d/k)==v for k,v in f['data_sha256'].items())
    r={(x['qi'],x['arm']):x for x in f['rows']};t={(x['qi'],x['arm'],x['rep']):x['cpu_ns'] for x in f['timings']}
    assert len(r)==len(f['rows']) and set(r)==set(itertools.product(qrels,ARMS));assert len(t)==len(f['timings']) and set(t)==set(itertools.product(qrels,ARMS,range(f['reps']))) and min(t.values())>0
    for (qi,a),x in r.items():
        g=qrels[qi];rank=x['rank'];pool=x['pool'];assert len(rank)==len(set(rank))==10 and all(0<=v<len(docs) for v in rank);assert x['ndcg']==ndcg(rank,g) and x['recall10']==recall(rank,g)
        if pool is not None:assert len(pool)==len(set(pool))==96 and set(rank)<=set(pool) and x['candidate_recall']==recall(pool,g) and x['candidate_ceiling']==ndcg(sorted(pool,key=lambda i:-g.get(i,0))[:10],g)
        if x['mode'] in ('length','oov'):assert rank==r[qi,'bm25']['rank'] and pool is None
    for a in ARMS:
        rr=[v for k,v in r.items() if k[1]==a];tt=np.array([v for k,v in t.items() if k[1]==a]);s=f['summary'][a];assert s['ndcg']==float(np.mean([v['ndcg'] for v in rr])) and s['recall10']==float(np.mean([v['recall10'] for v in rr])) and s['median_cpu_ms']==float(np.median(tt)/1e6) and s['p95_cpu_ms']==float(np.quantile(tt,.95)/1e6)
    e=load(P/'mcp_smoke/episode.json');m=load(P/'mcp_smoke/watchdog.json');tr=load(P/'mcp_smoke/transcript.json');assert e['status']=='SUBMITTED' and e['closed'] and e['spent']==e['budget']==384 and e['remaining']==0
    assert [(v['kind'],v['charged']) for v in e['events']]==[('fit',192),('evaluate',64),('fit',64),('submit',64)] and sum(v['charged'] for v in e['events'])==e['spent']
    calls=[(v['request']['params']['name'],v['response']['result']) for v in tr if v['request']['method']=='tools/call'];assert sum(a=='submit' and not v['isError'] for a,v in calls)==1 and sum(a=='submit' and v['isError'] for a,v in calls)==2
    assert [a for a,v in calls if a=='fit' and v['isError']]==['fit'];assert all('roots' not in v['content'][0]['text'] for a,v in calls if not v['isError'])
    assert all(z['status']=='COMPLETE' and z['peak_rss_mib']<=z['watchdog_mib']==2048 for z in (w,m))
    print(json.dumps(dict(status='EXTERNAL_CORPUS_BLOCKED_MCP_SMOKE_PASS',fixture_queries=len(qs),fixture_ranks=len(r),fixture_timings=len(t),fixture=f['summary'],fixture_peak_sampled_mib=w['peak_rss_mib'],mcp_budget=e['budget'],mcp_spent=e['spent'],mcp_train=e['candidates'][0]['train_ndcg'],mcp_dev=e['development'][0]['dev_ndcg'],mcp_submit=e['submission']['score'],mcp_rpc_calls=len(tr),mcp_peak_sampled_mib=m['peak_rss_mib'],parent_replay_sha256=sha(P/'parent_replay.json'),source_sha256={p:sha(ROOT/p) for p in ('MCP/vectorbench_gym/pilot12.py','MCP/vectorbench_gym/test_pilot12.py','pg12/episode.py','pg12/smoke_mcp.py','pg12/audit12.py')},receipt_sha256={p:sha(P/p) for p in ('fixture.json','fixture.watch.json','mcp_smoke/episode.json','mcp_smoke/transcript.json','mcp_smoke/watchdog.json','tests.log','download_probe.log')}),indent=2,sort_keys=True))
if __name__=='__main__':main()
