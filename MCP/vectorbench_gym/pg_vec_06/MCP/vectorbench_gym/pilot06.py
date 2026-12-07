"""Compact graph scores over a posting union; omitted coordinates are zero.
Long-query graph and variable-channel neural arms are OOD, not frozen routing.
"""
import argparse, resource, time
from pathlib import Path
import numpy as np
import torch
from .pilot04 import config, fixture, load_beir, topk, atomic_json
from .pilot05 import Index05, run05, final_read
from .router import stats, sha
from .gym import ndcg, recall, ranking
from .neural import K,Q

class Index06(Index05):
    def __init__(self,docs):
        super().__init__(docs,cache_mib=0)
        self.local=np.empty(len(docs),dtype=np.int32)
    def postings(self,u):
        c=self.docs_by_term;return c.indices[c.indptr[u]:c.indptr[u+1]]

def states(ix,term):
    h={int(term):1.}; changed=h.copy(); path=[h.copy()]
    for _ in range(2):
        updates={}
        for u,val in sorted(changed.items()):
            j,v=ix.edges[u]
            for dst,value in zip(j,.85*val*v):
                dst=int(dst)
                if value>max(h.get(dst,0.),updates.get(dst,0.)):updates[dst]=value
        h.update(updates);changed=updates;path.append(h.copy())
    return path

def compact_scale(a,n):
    lo=float(a.min()) if len(a)==n else 0.;hi=float(a.max())
    return (a-lo)/(hi-lo) if hi>lo else np.zeros_like(a)

def score_stats(a,n,ids):
    z=a[ids];mu=a.sum()/n;var=(np.sum((a-mu)**2)+(n-len(a))*mu**2)/n
    return [float(z[0]),float(z[0]-z[1]),float(z[0]-z[-1]),float(z.mean()),float(np.sqrt(var)),float(np.count_nonzero(a>0)/n)]

def compact(ix,terms):
    n=len(ix.docs);paths=[states(ix,t) for t in terms]
    postings={u:ix.postings(u) for u in sorted(set().union(*(set(p[-1]) for p in paths)))}
    ids=np.unique(np.concatenate([np.arange(K,dtype=np.int32),*postings.values()]))
    ix.local[ids]=np.arange(len(ids),dtype=np.int32)
    local={u:ix.local[v] for u,v in postings.items()};b=np.zeros(len(ids));direct=np.zeros(len(ids),np.int32)
    for u in terms:
        c=ix.bm_post;z=slice(c.indptr[u],c.indptr[u+1]);b[ix.local[c.indices[z]]]+=c.data[z];direct[local[u]]+=1
    b=compact_scale(b,n);bi=topk(b);c=np.zeros((3,len(terms),len(ids)))
    for j,path in enumerate(paths):
        prev={}
        for k,state in enumerate(path):
            if k:c[k,j]=c[k-1,j]
            for u,v in sorted(state.items()):
                if v>prev.get(u,0.):
                    p=local[u];c[k,j,p]=np.maximum(c[k,j,p],v)
            prev=state
    bases=[]
    for x in c:
        best=np.sort(x,axis=0)[-min(2,len(terms)):]
        bases.append(compact_scale(np.prod(best,axis=0)+.05*best.mean(axis=0)+.01*b,n))
    return ids,b,direct,bi,c,np.stack(bases)

def gate_features(ix,terms,b,direct,bi,c,s):
    n=len(ix.docs);gi=topk(s[2]);prev=topk(s[1])
    f=[len(terms),float(direct.max()),float(np.count_nonzero(direct>=2)/n),*stats(np.log1p(n/ix.df[terms])),*stats([len(ix.edges[t][0]) for t in terms]),*score_stats(b,n,bi)]
    g=[*score_stats(s[2],n,gi),*score_stats(s[1],n,prev),len(set(gi)&set(prev))/10,len(set(gi)&set(bi))/10,float(np.abs(s[2]-s[1]).sum()/n),*stats(c[2].sum(axis=1)/n),*stats(c[2][:,gi].max(axis=0))]
    return np.array(f+g),gi

def neural06(model,ix,terms,b,c,s,bi,gi):
    priority=np.maximum(b,s.max(axis=0));selected=set(map(int,bi));selected.update(map(int,gi))
    for v in s[:2]:selected.update(map(int,topk(v)))
    for i in topk(priority,K):
        if len(selected)>=K:break
        selected.add(int(i))
    a=np.array(sorted(selected));assert len(a)==K
    q=max(Q,len(terms));v=c[:,:,a].transpose(0,2,1);x=np.zeros((3,K,q,4),np.float32);m=np.arange(q)<len(terms)
    x[:,:,:len(terms),0]=v;x[:,:,:len(terms),1]=v[0];x[:,:,:len(terms),2]=np.log1p(len(ix.docs)/ix.df[terms])/np.log1p(len(ix.docs));x[:,:,:len(terms),3]=b[a][None,:,None]
    z=final_read(model,torch.from_numpy(x[None]),torch.from_numpy(m[None]),torch.from_numpy(s[:,a].astype(np.float32)[None]))[0].numpy()
    return a[ranking(z)]

def run06(ix,text,model,gate,p,arm='compact'):
    terms=ix.vectorizer.transform([text]).indices
    if not 0<len(terms)<=Q:
        if arm not in ('long_graph','long_neural','idf5') or not Q<len(terms)<=16:
            r,a,t=run05(ix,text,model,gate,p);return r,a,t,0
        if arm=='idf5':terms=np.sort(terms[np.argsort(ix.df[terms],kind='stable')[:Q]])
    ids,b,direct,bi,c,s=compact(ix,terms);gi=topk(s[2]);nt=len(terms)
    if arm=='long_graph':return ids[gi],1,nt,len(ids)
    if arm=='compact':
        f,gi=gate_features(ix,terms,b,direct,bi,c,s)
        if gate.predict(f)<=p:return ids[gi],1,nt,len(ids)
    return ids[neural06(model,ix,terms,b,c,s,bi,gi)],2,nt,len(ids)

def evaluate(root,docs,reps,out,limit=0,long=False,beir=None):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);f,m,_,g=config();p=f['selection']['penalty'];cp=time.process_time();raw,qs=load_beir(beir,'test',100000,5000) if beir else fixture(root,docs)
    if limit:qs=qs[:limit]
    t=time.process_time();ix=Index06(raw);build=time.process_time()-t;rng=np.random.default_rng(root)
    if long and not beir:
        vocab=np.array(ix.vectorizer.get_feature_names_out());qs=[(i,text+' '+' '.join(vocab[rng.choice(np.setdiff1d(np.arange(len(vocab)),ix.vectorizer.transform([text]).indices),6,replace=False)]),gr,fam) for i,text,gr,fam in qs]
    arms=('router05','long_graph','long_neural','idf5') if long else ('router05','compact','neural05','compact_neural');rows=[];times=[];expected={}
    def invoke(text,a):
        if a in ('router05','neural05'):
            r,act,n=run05(ix,text,m,g,p,neural_only=a=='neural05');return r,act,n,0
        return run06(ix,text,m,g,p,a)
    for qi,text,gr,fam in qs:
        for a in arms:
            r,act,n,s=invoke(text,a);expected[qi,a]=(r,act,n);rows.append(dict(qi=qi,family=fam,arm=a,rank=r.tolist(),action=act,terms=n,support=s,ndcg=ndcg(r,gr),recall=recall(r,gr)))
        if not long:
            for a,b in [('compact','router05'),('compact_neural','neural05')]:
                x,y=expected[qi,a],expected[qi,b];assert np.array_equal(x[0],y[0]) and x[1:]==y[1:],(root,qi,a,x,y)
    for rep in range(reps):
        for j in rng.permutation(len(qs)):
            qi,text,_,_=qs[j]
            for a in rng.permutation(arms):
                t=time.process_time_ns();r,act,n,_=invoke(text,a);dt=time.process_time_ns()-t;x=expected[qi,a];assert np.array_equal(r,x[0]) and (act,n)==x[1:];times.append(dict(qi=qi,arm=a,rep=rep,cpu_ns=dt))
    atomic_json(out,dict(root=root,docs=len(raw),queries=len(qs),reps=reps,long=long,index_cpu_s=build,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,process_cpu_s=time.process_time()-cp,source_sha256=sha(__file__),checkpoint_sha256=f['checkpoint_sha256'],quality=rows,timings=times));print(root,len(raw),len(qs),round(time.process_time()-cp,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=int,required=True);p.add_argument('--docs',type=int,default=1008);p.add_argument('--reps',type=int,default=3);p.add_argument('--limit',type=int,default=0);p.add_argument('--out',required=True);p.add_argument('--long',action='store_true');p.add_argument('--beir',type=Path);a=p.parse_args();assert not Path(a.out).exists();evaluate(a.root,a.docs,a.reps,a.out,a.limit,a.long,a.beir)
