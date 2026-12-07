"""PG12: frozen external-corpus admission, development split only."""
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np
import torch
from .gym import ndcg, recall, ranking
from .pilot04 import load_beir, topk, atomic_json
from .pilot05 import lexical05
from .pilot06 import Index06, compact
from .pilot08 import query, candidates, rank_inputs
from .pilot11 import experts, hashes

ARMS=('bm25','graph','pairwise_17','pairwise_29')
MAX_GRAPH=32
MAX_NEURAL=16
SOURCE='https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz'

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def convert_scifact(source,out):
    """Original SciFact dev claims only; positive evidence abstracts (both labels)."""
    source=Path(source);out=Path(out)
    corpus=source/'corpus.jsonl';dev=source/'claims_dev.jsonl'
    docs=[];ids=set();queries=[];qids=set();rels=[];unjudged=0
    for line in corpus.open(encoding='utf8'):
        d=json.loads(line);i=str(d['doc_id'])
        if i in ids:raise ValueError('duplicate source doc')
        ids.add(i);docs.append(dict(_id=i,title=d['title'],text=' '.join(d['abstract'])))
    for line in dev.open(encoding='utf8'):
        d=json.loads(line);i=str(d['id'])
        if i in qids:raise ValueError('duplicate claim')
        qids.add(i);positive=[]
        for doc,evidence in d['evidence'].items():
            if not evidence:continue
            if doc not in ids:raise ValueError('evidence document absent')
            if any(e['label'] not in ('SUPPORT','CONTRADICT') or not e['sentences'] for e in evidence):raise ValueError('invalid evidence')
            positive.append(doc)
        if not positive:unjudged+=1;continue
        queries.append(dict(_id=i,text=d['claim']));rels.extend((i,j,1) for j in positive)
    if len(docs)<96 or not queries:raise ValueError('insufficient judged corpus')
    out.mkdir(parents=True,exist_ok=False);(out/'qrels').mkdir()
    for p,rows in ((out/'corpus.jsonl',docs),(out/'queries.jsonl',queries)):
        with p.open('w',encoding='utf8') as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    (out/'qrels/dev.tsv').write_text('query-id\tcorpus-id\tscore\n'+''.join(f'{i}\t{j}\t{g}\n' for i,j,g in rels))
    atomic_json(out/'provenance.json',dict(kind='scifact_original_dev',source_url=SOURCE,license='CC BY-NC 2.0 (original SciFact data; review terms)',source_sha256={p.name:sha(p) for p in (corpus,dev)},converted_sha256={p:sha(out/p) for p in ('corpus.jsonl','queries.jsonl','qrels/dev.tsv')},docs=len(docs),judged_queries=len(queries),excluded_no_positive=unjudged,positive_pairs=len(rels),rule='positive nonempty SUPPORT/CONTRADICT evidence; cited-only IDs excluded; test file never read'))

def invoke(ix,text,arm,models):
    """Entire warm query path; no relevance labels. Stable fallback is explicit."""
    terms=ix.vectorizer.transform([text]).indices;q=len(terms)
    if arm=='bm25' or q==0 or q>(MAX_GRAPH if arm=='graph' else MAX_NEURAL):
        _,_,_,r=lexical05(ix,text,False)
        return r,None,'bm25' if arm=='bm25' else ('oov' if q==0 else 'length')
    if arm=='graph':
        ids,_,_,_,_,s=compact(ix,terms);return ids[topk(s[2])],None,'graph'
    d=query(ix,text);a=candidates(d,d['z'][:q,0]**2);ids=d['ids'][a];x,m,z=rank_inputs(d,a)
    with torch.inference_mode():
        s,_=models[arm](torch.from_numpy(x[None,:,:,:q]),torch.from_numpy(m[None,:q]),torch.from_numpy(z[None,:q]))
    return ids[ranking(s[0].numpy())],ids,'neural'

def evaluate(folder,out,limit=8,reps=2,fixture=False):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    folder=Path(folder);split='test' if fixture else 'dev';files=('corpus.jsonl','queries.jsonl',f'qrels/{split}.tsv');digests={p:sha(folder/p) for p in files}
    prov=None
    if not fixture:
        prov=json.loads((folder/'provenance.json').read_text())
        if prov['kind']!='scifact_original_dev' or prov['converted_sha256']!=digests:raise ValueError('unverified development corpus provenance')
    docs,qs=load_beir(folder,split,100000,5000)
    if limit:qs=qs[:limit]
    start=time.process_time();ix=Index06(docs);build=time.process_time()-start
    models=experts();models={k:v for k,v in models.items() if k in ARMS};analyzer=ix.vectorizer.build_analyzer();rng=np.random.default_rng(1212);rows=[];times=[]
    for qi,text,grades,_ in qs:
        known=len(ix.vectorizer.transform([text]).indices);tokens=len(set(analyzer(text)));expected={}
        for rep in range(reps):
            for arm in rng.permutation(ARMS):
                t=time.process_time_ns();r,pool,mode=invoke(ix,text,arm,models);dt=time.process_time_ns()-t
                rank=list(map(int,r));pool=None if pool is None else list(map(int,pool));v=(rank,pool,mode)
                if rep==0:expected[arm]=v
                else:assert expected[arm]==v
                times.append(dict(qi=qi,arm=str(arm),rep=rep,cpu_ns=dt))
        for arm,(rank,pool,mode) in expected.items():
            rows.append(dict(qi=qi,arm=str(arm),mode=mode,known_terms=known,unique_analyzer_terms=tokens,oov_terms=tokens-known,rank=rank,pool=pool,ndcg=ndcg(rank,grades),recall10=recall(rank,grades),candidate_recall=None if pool is None else recall(pool,grades),candidate_ceiling=None if pool is None else ndcg(sorted(pool,key=lambda i:-grades.get(i,0))[:10],grades)))
    summary={}
    for arm in ARMS:
        rr=[r for r in rows if r['arm']==arm];tt=np.array([r['cpu_ns'] for r in times if r['arm']==arm]);pp=[r for r in rr if r['pool'] is not None]
        summary[arm]=dict(ndcg=float(np.mean([r['ndcg'] for r in rr])),recall10=float(np.mean([r['recall10'] for r in rr])),median_cpu_ms=float(np.median(tt)/1e6),p95_cpu_ms=float(np.quantile(tt,.95)/1e6),fallbacks=sum(r['mode'] in ('oov','length') for r in rr),modes={k:sum(r['mode']==k for r in rr) for k in ('bm25','graph','neural','oov','length')},candidate_recall=float(np.mean([r['candidate_recall'] for r in pp])) if pp else None,candidate_ceiling=float(np.mean([r['candidate_ceiling'] for r in pp])) if pp else None,neural_eligible=len(pp))
    atomic_json(out,dict(status='FIXTURE_ONLY' if fixture else 'EXTERNAL_DEV_ONLY',provenance=prov,data_sha256=digests,source_sha256=sha(__file__),checkpoint_sha256={k:v for k,v in hashes().items() if k in ARMS},docs=len(docs),queries=len(qs),query_limit=limit,reps=reps,index=ix.build,index_cpu_s=build,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,summary=summary,rows=rows,timings=times))

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);c=s.add_parser('convert');c.add_argument('--source',required=True);c.add_argument('--out',required=True);e=s.add_parser('eval');e.add_argument('--folder',required=True);e.add_argument('--out',type=Path,required=True);e.add_argument('--limit',type=int,default=8);e.add_argument('--reps',type=int,default=2);e.add_argument('--fixture',action='store_true');a=p.parse_args()
    if a.cmd=='convert':convert_scifact(a.source,a.out)
    else:
        assert not a.out.exists() and a.limit>=0 and a.reps>0;evaluate(a.folder,a.out,a.limit,a.reps,a.fixture)
if __name__=='__main__':main()
