"""PG-VEC-05: frozen exact-rank optimization, CPU public pilot."""
from collections import OrderedDict
import argparse, json, math, resource, time
from pathlib import Path
import numpy as np
import torch
from .pilot04 import LeanIndex, config, fixture, load_beir, run04, topk, fast_graph_features, atomic_json
from .router import sha, stats, lexical, graph
from .gym import scaled, ranking, ndcg, recall
from .neural import K,Q,D

class Index05(LeanIndex):
    def __init__(self,docs,block_size=64,cache_mib=32):
        super().__init__(docs,block_size); self.bm_post=self.bm.tocsc(); self.cache=OrderedDict(); self.limit=int(cache_mib*2**20); self.used=self.hits=self.misses=0
    def clear(self):
        self.cache.clear(); self.used=self.hits=self.misses=0
    def channel_trace(self,term,memo):
        if memo and term in self.cache:
            self.hits+=1; self.cache.move_to_end(term); return self.cache[term]
        if memo:self.misses+=1
        h={term:1.}; changed=h.copy(); x=np.zeros(len(self.docs)); rows=[]; c=self.docs_by_term
        for step in range(3):
            for u,val in sorted(changed.items()):
                ids=c.indices[c.indptr[u]:c.indptr[u+1]]; x[ids]=np.maximum(x[ids],val)
            rows.append(x.copy())
            if step<2:
                updates={}
                for u,val in sorted(changed.items()):
                    j,v=self.edges[u]
                    for dst,value in zip(j,.85*val*v):
                        dst=int(dst)
                        if value>max(h.get(dst,0.),updates.get(dst,0.)): updates[dst]=value
                h.update(updates); changed=updates
        r=np.stack(rows)
        if memo and r.nbytes<=self.limit:
            while self.used+r.nbytes>self.limit:
                _,old=self.cache.popitem(last=False); self.used-=old.nbytes
            self.cache[term]=r; self.used+=r.nbytes
        return r

def lexical05(ix,text,features):
    terms=ix.vectorizer.transform([text]).indices; b=np.zeros(len(ix.docs)); direct=np.zeros(len(ix.docs),np.int32) if features else None
    for u in terms:
        c=ix.bm_post; z=slice(c.indptr[u],c.indptr[u+1]); b[c.indices[z]]+=c.data[z]
        if features:
            c=ix.docs_by_term; direct[c.indices[c.indptr[u]:c.indptr[u+1]]]+=1
    b=scaled(b); bi=topk(b)
    if not features:return terms,b,None,bi
    top=b[bi]; f=np.array([len(terms),float(direct.max()),float(np.mean(direct>=2)),*stats(np.log1p(len(ix.docs)/ix.df[terms])),*stats([len(ix.edges[t][0]) for t in terms]),float(top[0]),float(top[0]-top[1]),float(top[0]-top[-1]),float(top.mean()),float(b.std()),float((b>0).mean())])
    return terms,b,f,bi

def graph05(ix,terms,b,memo=False):
    c=np.stack([ix.channel_trace(int(t),memo) for t in terms],axis=1); bases=[]
    for x in c:
        best=np.sort(x,axis=0)[-min(2,len(terms)):]; bases.append(scaled(np.prod(best,axis=0)+.05*best.mean(axis=0)+.01*b))
    return c,np.stack(bases)

@torch.inference_mode()
def final_read(model,x,mask,prior):
    h=None; m=mask[:,None,:,None]
    for t in range(x.shape[1]):
        e=model.enc(x[:,t]); z=e if h is None or not model.recurrent else e+.5*h
        q,k,v=model.qkv(z).chunk(3,-1)
        a=((q@k.transpose(-1,-2))/math.sqrt(D)).masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
        h=model.norm(z+model.proj(a@v)); h=model.norm2(h+model.ff(h))*m
    mean=h.sum(-2)/m.sum(-2).clamp_min(1); mx=h.masked_fill(~m,-1e4).amax(-2)
    return 4*prior[:,-1]+model.read(torch.cat([mean,mx],-1)).squeeze(-1)

def neural05(model,ix,terms,b,c,s,bi,gi):
    priority=np.maximum(b,s.max(axis=0)); selected=set(map(int,bi)); selected.update(map(int,gi))
    for v in s[:2]:selected.update(map(int,topk(v)))
    for i in topk(priority,K):
        if len(selected)>=K:break
        selected.add(int(i))
    ids=np.array(sorted(selected)); assert len(ids)==K
    v=c[:,:,ids].transpose(0,2,1); x=np.zeros((3,K,Q,4),np.float32); m=np.arange(Q)<len(terms)
    x[:,:,:len(terms),0]=v; x[:,:,:len(terms),1]=v[0]; x[:,:,:len(terms),2]=np.log1p(len(ix.docs)/ix.df[terms])/np.log1p(len(ix.docs)); x[:,:,:len(terms),3]=b[ids][None,:,None]
    z=final_read(model,torch.from_numpy(x[None]),torch.from_numpy(m[None]),torch.from_numpy(s[:,ids].astype(np.float32)[None]))[0].numpy()
    return ids[ranking(z)]

def run05(ix,text,model,gate,p,memo=False,neural_only=False):
    terms,b,f,bi=lexical05(ix,text,not neural_only)
    if not 0<len(terms)<=Q:return bi,0,len(terms)
    c,s=graph05(ix,terms,b,memo); gi=topk(s[2])
    if not neural_only:
        gf,gi=fast_graph_features(b,c,s,bi)
        if gate.predict(np.r_[f,gf])<=p:return gi,1,len(terms)
    return neural05(model,ix,terms,b,c,s,bi,gi),2,len(terms)

def worker(root,out,reps,docs,cache_mib,beir=None,limit=0):
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    f,model,_,gate=config(); p=f['selection']['penalty']; cp=time.process_time(); rawdocs,queries=load_beir(beir,'test',100000,5000) if beir else fixture(root,docs)
    if limit:queries=queries[:limit]
    start=time.process_time(); ix=Index05(rawdocs,cache_mib=cache_mib); build=time.process_time()-start
    arms=('neural04','router04','neural05','cold05','cache05'); expected={}; quality=[]; timings=[]; cache=[]; rng=np.random.default_rng(root)
    def invoke(text,a):
        if a in ('neural04','router04'):return run04(ix,text,model,gate,p,'neural2' if a=='neural04' else 'router04')
        return run05(ix,text,model,gate,p,memo=a=='cache05',neural_only=a=='neural05')
    for qi,text,grades,fam in queries:
        for a in arms:
            r,act,n=invoke(text,a); expected[qi,a]=(r,act,n); quality.append(dict(qi=qi,family=fam,arm=a,ndcg=ndcg(r,grades),recall=recall(r,grades),action=act,terms=n,rank=r.tolist()))
        for a,ref in [('neural05','neural04'),('cold05','router04'),('cache05','router04')]:
            r,act,n=expected[qi,a]; x,y,z=expected[qi,ref]; assert np.array_equal(r,x) and (act,n)==(y,z),(root,qi,a,ref,r,x)
    # Repetitions are entire query streams; cache starts empty each stream.
    # Query order is fixed across arms within a stream, with arm order randomized.
    for rep in range(reps):
        ix.clear(); order=rng.permutation(len(queries))
        for j in order:
            qi,text,_,_=queries[j]
            for a in rng.permutation(arms):
                t=time.process_time_ns(); r,act,n=invoke(text,a); dt=time.process_time_ns()-t; ref,ac,nt=expected[qi,a]
                assert np.array_equal(r,ref) and (act,n)==(ac,nt); timings.append(dict(qi=qi,arm=a,rep=rep,cpu_ns=dt))
        cache.append(dict(rep=rep,hits=ix.hits,misses=ix.misses,cache_bytes=ix.used))
    result=dict(root=root,docs=len(rawdocs),queries=len(queries),reps=reps,cache_mib=cache_mib,index_cpu_s=build,process_cpu_s=time.process_time()-cp,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,quality=quality,timings=timings,cache=cache,source_sha256=sha(__file__),checkpoint_sha256=f['checkpoint_sha256'],unsupported=sum(r['action']==0 for r in quality if r['arm']=='router04'))
    atomic_json(out,result)
    print(root,len(queries),round(result['peak_rss_mib'],2),{a:round(sum(r['cpu_ns'] for r in timings if r['arm']==a)/1e6,2) for a in arms},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=int,required=True); p.add_argument('--out',required=True); p.add_argument('--reps',type=int,default=3); p.add_argument('--docs',type=int,default=1008); p.add_argument('--cache-mib',type=int,default=32); p.add_argument('--beir',type=Path); p.add_argument('--limit',type=int,default=0); a=p.parse_args(); assert a.reps>0 and a.cache_mib>=0 and a.limit>=0; assert not Path(a.out).exists(); worker(a.root,a.out,a.reps,a.docs,a.cache_mib,a.beir,a.limit)
