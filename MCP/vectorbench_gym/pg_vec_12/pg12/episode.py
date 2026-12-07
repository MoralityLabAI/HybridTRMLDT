"""Trusted evaluator for a small budgeted retrieval MCP episode (synthetic only)."""
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
import torch
from MCP.vectorbench_gym.gym import world,ndcg
from MCP.vectorbench_gym.pilot04 import topk,atomic_json
from MCP.vectorbench_gym.pilot06 import Index06,compact
from MCP.vectorbench_gym.pilot12 import invoke,ARMS,MAX_GRAPH
from MCP.vectorbench_gym.pilot11 import experts

GRID=(0.,.25,.5,.75,1.)
FAMILIES=(*ARMS,'blend')
N=32
PROTOCOL='2025-06-18'

def options(family):
    if family not in FAMILIES:raise ValueError('unknown family')
    return [dict(family=family,alpha=a) for a in GRID] if family=='blend' else [dict(family=family)]

def cost(nroots,noptions=1):return nroots*N*(1+noptions)

def score_policy(ix,text,p,models):
    if p['family']!='blend':return invoke(ix,text,p['family'],models)[0]
    terms=ix.vectorizer.transform([text]).indices
    if not 0<len(terms)<=MAX_GRAPH:return invoke(ix,text,'bm25',models)[0]
    ids,b,_,_,_,s=compact(ix,terms);a=p['alpha'];return ids[topk((1-a)*b+a*s[2])]

class Episode:
    def __init__(self,config):
        if set(config)!={'train','dev','hidden','budget'}:raise ValueError('invalid evaluator config')
        self.roots={k:tuple(config[k]) for k in ('train','dev','hidden')};flat=[v for a in self.roots.values() for v in a]
        if any(not 1<=len(a)<=16 for a in self.roots.values()) or len(flat)!=len(set(flat)) or any(type(v)!=int or v<0 for v in flat):raise ValueError('invalid/disjoint roots required')
        self.budget=config['budget']
        if type(self.budget)!=int or not 1<=self.budget<=100000:raise ValueError('invalid budget')
        self.spent=0;self.fits={};self.dev={};self.submission=None;self.closed=False;self.events=[];self.models={};self.started=time.process_time()
    def charge(self,units,kind):
        if self.closed:raise ValueError('episode closed')
        reserve=0 if kind=='submit' else cost(len(self.roots['hidden']))
        if kind=='fit' and not self.dev:reserve+=cost(len(self.roots['dev']))
        if units+reserve>self.budget-self.spent:raise ValueError('budget exceeded (submission reserve)')
        self.spent+=units;self.events.append(dict(kind=kind,charged=units))
    def evaluate_many(self,lane,policies):
        # Called for hidden only after the one-shot submit has been consumed.
        if lane=='hidden' and not self.closed:raise RuntimeError('hidden access outside submit')
        if any(p['family'].startswith('pairwise_') for p in policies) and not self.models:self.models={k:v for k,v in experts().items() if k.startswith('pairwise_')}
        totals=[[] for _ in policies];start=time.process_time();index_cpu=0.
        for root in self.roots[lane]:
            w=world(root);assert len(w.queries)==N;t=time.process_time();ix=Index06(w.docs);index_cpu+=time.process_time()-t
            for q in w.queries:
                for j,p in enumerate(policies):totals[j].append(ndcg(score_policy(ix,q.text,p,self.models),q.grades))
        self.events[-1].update(cpu_s=time.process_time()-start,index_cpu_s=index_cpu,queries=len(self.roots[lane])*N,policies=len(policies))
        return [float(np.mean(v)) for v in totals]
    def describe(self):
        return dict(version='pg-vec-12-synthetic-mcp',families=list(FAMILIES),blend_grid=list(GRID),metric='mean nDCG@10',queries={k:N*len(v) for k,v in self.roots.items()},budget=self.budget,fit_units={a:cost(len(self.roots['train']),len(options(a))) for a in FAMILIES},evaluate_units=cost(len(self.roots['dev'])),submit_units=cost(len(self.roots['hidden'])),note='Fixed families or train-selected scalar blend. One hidden aggregate; no arbitrary code or dataset access. Units count index-root setup and query-policy evaluations; submission units reserved before fit/evaluate and first dev evaluation reserved before fit; CPU and RSS separately recorded.')
    def fit(self,family):
        ps=options(family)
        if self.closed:raise ValueError('episode closed')
        if family in self.fits:return self.fits[family]
        self.charge(cost(len(self.roots['train']),len(ps)),'fit');v=self.evaluate_many('train',ps);i=max(range(len(v)),key=lambda j:(v[j],-j));r=dict(candidate_id=family,policy=ps[i],train_ndcg=v[i]);self.fits[family]=r;return r
    def evaluate(self,candidate_id):
        if self.closed:raise ValueError('episode closed')
        if candidate_id not in self.fits:raise ValueError('unknown candidate')
        if candidate_id in self.dev:return self.dev[candidate_id]
        self.charge(cost(len(self.roots['dev'])),'evaluate');r=dict(candidate_id=candidate_id,dev_ndcg=self.evaluate_many('dev',[self.fits[candidate_id]['policy']])[0]);self.dev[candidate_id]=r;return r
    def submit(self,candidate_id):
        if candidate_id not in self.dev:raise ValueError('evaluate before submit')
        self.charge(cost(len(self.roots['hidden'])),'submit');self.closed=True
        self.submission=dict(candidate_id=candidate_id,score=self.evaluate_many('hidden',[self.fits[candidate_id]['policy']])[0]);return self.submission
    def status(self):
        return dict(budget=self.budget,spent=self.spent,remaining=self.budget-self.spent,closed=self.closed,fits=list(self.fits),evaluated=list(self.dev),submission=self.submission)
    def receipt(self):
        return dict(status='SUBMITTED' if self.submission is not None else 'NO_SUBMISSION',**self.status(),candidates=list(self.fits.values()),development=list(self.dev.values()),events=self.events,process_cpu_s=time.process_time()-self.started,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,scope='public synthetic episode, hidden only relative to RPC surface')

TOOLS=[dict(name=n,description=d,inputSchema=dict(type='object',properties=props,required=list(props),additionalProperties=False)) for n,d,props in [('describe','Describe costs and allowed families',{}),('status','Budget and episode state',{}),('fit','Fit one family on training roots',{'family':dict(type='string',enum=list(FAMILIES))}),('evaluate','Score fitted candidate on development roots',{'candidate_id':dict(type='string')}),('submit','One-time hidden aggregate score for an evaluated candidate',{'candidate_id':dict(type='string')})]]

def dispatch(e,method,params):
    if method=='initialize':return dict(protocolVersion=PROTOCOL,capabilities=dict(tools={}),serverInfo=dict(name='pg-vector-gym',version='0.12'))
    if method=='ping':return {}
    if method=='tools/list':return dict(tools=TOOLS)
    if method!='tools/call':raise ValueError('unknown method')
    if set(params)-{'name','arguments'}:raise ValueError('unexpected params')
    name=params.get('name');args=params.get('arguments',{});spec=next((v for v in TOOLS if v['name']==name),None)
    if spec is None or not isinstance(args,dict) or set(args)!=set(spec['inputSchema']['required']) or any(not isinstance(v,str) for v in args.values()):raise ValueError('invalid tool or arguments')
    try:r=getattr(e,name)(**args);return dict(content=[dict(type='text',text=json.dumps(r,sort_keys=True))],isError=False)
    except ValueError as ex:return dict(content=[dict(type='text',text=str(ex))],isError=True)

def serve(e,receipt):
    # Trusted server only. Agent must not have filesystem access to evaluator config.
    try:
        for _ in range(128):
            line=sys.stdin.buffer.readline(65537)
            if not line:break
            if len(line)>65536:break
            rid=None
            try:
                req=json.loads(line);rid=req.get('id');method=req['method'];params=req.get('params',{})
                if req.get('jsonrpc')!='2.0' or not isinstance(params,dict):raise ValueError('invalid request')
                if 'id' not in req:continue
                result=dispatch(e,method,params);response=dict(jsonrpc='2.0',id=rid,result=result)
            except (ValueError,KeyError,TypeError,AttributeError):response=dict(jsonrpc='2.0',id=rid,error=dict(code=-32602,message='invalid request or parameters'))
            except Exception:response=dict(jsonrpc='2.0',id=rid,error=dict(code=-32603,message='evaluator error'))
            print(json.dumps(response),flush=True)
    finally:atomic_json(receipt,e.receipt())

def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluator-config',type=Path,required=True);p.add_argument('--receipt',type=Path,required=True);a=p.parse_args();assert not a.receipt.exists();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);serve(Episode(json.loads(a.evaluator_config.read_text())),a.receipt)
if __name__=='__main__':main()
