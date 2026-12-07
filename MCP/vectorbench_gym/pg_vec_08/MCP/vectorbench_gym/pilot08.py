"""PG08 candidate coverage with fixed PG07 mask-safe rankers; synthetic public pilot."""
import argparse, json, resource, time
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .gym import world, ndcg, recall, ranking
from .pilot04 import topk, atomic_json
from .pilot06 import Index06, compact, compact_scale
from .pilot07 import MAXQ, K, digest
from .maskfix07 import MaskSafeRanker

ROOT=Path(__file__).resolve().parents[2]
TRAIN=list(range(3001,3009)); DEV=list(range(3101,3105)); AUDIT=list(range(3201,3209))
NOISE=(0,3,6); SEEDS=(17,29); POWERS=(1,2,4,8)

def query(ix,text):
    terms=ix.vectorizer.transform([text]).indices; q=len(terms); assert 0<q<=MAXQ
    ids,b,_,bi,c,s=compact(ix,terms); n=len(ix.docs)
    z=np.zeros((MAXQ,8),np.float32); z[:q,0]=np.log1p(n/ix.df[terms])/np.log1p(n)
    z[:q,1]=np.log1p([len(ix.edges[t][0]) for t in terms])/5
    z[:q,2]=c[0].mean(1)*len(ids)/n; z[:q,3]=c[2].mean(1)*len(ids)/n
    extra=[]
    for j,t in enumerate((0,2)):
        v=c[t]; norm=np.linalg.norm(v,axis=1).clip(1e-12); sim=(v@v.T)/norm[:,None]/norm[None,:]
        np.fill_diagonal(sim,0); z[:q,4+2*j]=sim.max(1); z[:q,5+2*j]=sim.sum(1)/max(q-1,1)
        binary=(v>0).astype(float); df=binary.sum(1); co=binary@binary.T
        lift=np.log1p(n*co/np.maximum(df[:,None]*df[None,:],1));np.fill_diagonal(lift,0)
        extra.extend([lift.max(1),lift.sum(1)/max(q-1,1)])
    a=z[:q].astype(float); rel=(a-a.mean(0))/np.maximum(a.std(0),1e-6)
    f=np.column_stack([a,rel,*extra,np.full(q,q/MAXQ)])
    # Individual raw BM25 postings, in compact document coordinates.
    lex=np.zeros((q,len(ids)))
    for j,u in enumerate(terms):
        p=ix.bm_post; sl=slice(p.indptr[u],p.indptr[u+1]); lex[j,ix.local[p.indices[sl]]]=p.data[sl]
    return dict(terms=terms,ids=ids,b=b,c=c,s=s,z=z,f=f,lex=lex,n=n)

def candidates(d,weight=None,k=K):
    b,c,s=d['b'],d['c'],d['s']; n=d['n']
    if weight is not None:
        w=np.asarray(weight,dtype=float); assert len(w)==len(d['terms']) and np.all(np.isfinite(w)) and np.all(w>=0) and w.max()>0
        w=w/w.max(); b=compact_scale(w@d['lex'],n); rows=[]
        for v in c:
            best=np.sort(v*w[:,None],axis=0)[-min(2,np.count_nonzero(w)):]; rows.append(compact_scale(np.prod(best,axis=0)+.05*best.mean(axis=0)+.01*b,n))
        s=np.stack(rows)
    selected=set(map(int,topk(b)))
    for v in s: selected.update(map(int,topk(v)))
    for i in topk(np.maximum(b,s.max(axis=0)),k):
        if len(selected)>=k: break
        selected.add(int(i))
    a=np.array(sorted(selected)); assert len(a)==k
    return a

def rank_inputs(d,a):
    q=len(d['terms']); x=np.zeros((3,len(a),MAXQ,4),np.float32); v=d['c'][:,:,a].transpose(0,2,1)
    x[:,:,:q,0]=v; x[:,:,:q,1]=v[0]; x[:,:,:q,2]=d['z'][:q,0]; x[:,:,:q,3]=d['b'][a][None,:,None]
    return x,np.arange(MAXQ)<q,d['z']

def records(root):
    w=world(root); ix=Index06(w.docs); rng=np.random.default_rng(root+908000); vocab=ix.vectorizer.get_feature_names_out(); allterms=np.arange(len(vocab))
    for qi,q in enumerate(w.queries):
        orig=ix.vectorizer.transform([q.text]).indices; extra=rng.choice(np.setdiff1d(allterms,orig),6,replace=False)
        for n in NOISE:
            text=q.text+' '+' '.join(vocab[extra[:n]]) if n else q.text
            d=query(ix,text); y=np.isin(d['terms'],orig).astype(int)
            yield qi,q,n,d,y

def predict(f,params):
    v=((f-np.array(params['mean']))/np.array(params['scale']))@np.array(params['coef'])+params['intercept']
    return 1/(1+np.exp(-np.clip(v,-60,60)))

def rankers():
    folder=ROOT/'pg07/variable'; f=json.loads((folder/'freeze.json').read_text()); models=[]; hashes={}
    for seed in SEEDS:
        a=f'aux_{seed}'; p=folder/f'{a}.pt'; assert digest(p)==f['checkpoint_sha256'][a]; m=MaskSafeRanker().eval();m.load_state_dict(torch.load(p,weights_only=True));models.append(m);hashes[a]=digest(p)
    return models,hashes

def fit(out):
    x=[]; y=[]; start=time.process_time()
    for r in TRAIN:
        for _,_,_,d,lab in records(r): x.append(d['f']);y.append(lab)
    x=np.concatenate(x);y=np.concatenate(y);sc=StandardScaler().fit(x);lr=LogisticRegression(C=1,max_iter=500,random_state=0).fit(sc.transform(x),y)
    params=dict(mean=sc.mean_.tolist(),scale=sc.scale_.tolist(),coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0]))
    dev=[]
    for root in DEV:
        for qi,q,n,d,lab in records(root):
            p=predict(d['f'],params); base=candidates(d); row=dict(root=root,qi=qi,noise=n,base=recall(d['ids'][base],q.grades))
            for v in POWERS:row[str(v)]=recall(d['ids'][candidates(d,p**v)],q.grades)
            dev.append(row)
    def mean(key,noise):return float(np.mean([r[key] for r in dev if r['noise'] in noise]))
    stats={str(v):dict(clean=mean(str(v),(0,)),noisy=mean(str(v),(3,6))) for v in POWERS}
    stats['base']=dict(clean=mean('base',(0,)),noisy=mean('base',(3,6)))
    valid=[v for v in POWERS if stats[str(v)]['clean']>=stats['base']['clean']-.02]; power=max(valid,key=lambda v:stats[str(v)]['noisy']) if valid else 0
    # A zero power is the uniform-weight fallback. Freeze even if dev shows a null.
    if power and stats[str(power)]['noisy']<stats['base']['noisy']:power=0
    _,hashes=rankers(); out.mkdir(parents=True,exist_ok=False);atomic_json(out/'dev.json',dev)
    f=dict(status='FROZEN_PUBLIC_PILOT',source_sha256=digest(__file__),parent_checkpoints=hashes,train=TRAIN,dev=DEV,audit=AUDIT,noise=list(NOISE),train_terms=len(y),params=params,dev_stats=stats,selected_power=power,fit_cpu_s=time.process_time()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,primary='candidate recall@96, learned minus uniform at +6 terms; clean dev floor -0.02; fixed frozen rerankers')
    atomic_json(out/'freeze.json',f);print(json.dumps({k:f[k] for k in ('selected_power','dev_stats','fit_cpu_s','peak_rss_mib')},indent=2),flush=True)

@torch.inference_mode()
def evaluate(out,root):
    f=json.loads((out/'freeze.json').read_text());assert f['source_sha256']==digest(__file__) and root in f['audit'];models,hashes=rankers();assert hashes==f['parent_checkpoints'];start=time.process_time();rows=[]
    for qi,q,n,d,y in records(root):
        t=time.process_time_ns();p=predict(d['f'],f['params']); learned_ns=time.process_time_ns()-t
        # Frozen gate is a separately measured term-weight heuristic. Oracle uses only original membership.
        t=time.process_time_ns();z=torch.from_numpy(d['z']);old=np.mean([m.term_gate(z).sigmoid().detach().numpy()[:len(y),0] for m in models],axis=0);old_ns=time.process_time_ns()-t
        arms={'uniform':(None,0),'idf':(d['z'][:len(y),0]**2,0),'old_gate':(old**2,old_ns),'learned':(p**f['selected_power'] if f['selected_power'] else None,learned_ns),'oracle':(y,0)}
        for name,(weight,overhead) in arms.items():
            t=time.process_time_ns();a=candidates(d,weight);ns=time.process_time_ns()-t+overhead;ids=d['ids'][a]
            x,m,z=rank_inputs(d,a); inputs=[torch.from_numpy(v[None]) for v in (x,m,z)];scores=[];ranks={};times=[]
            for seed,model in zip(SEEDS,models):
                t=time.process_time_ns();s,_=model(*inputs);rank=ids[ranking(s[0].numpy())];times.append(time.process_time_ns()-t);ranks[str(seed)]=rank.tolist();scores.append(ndcg(rank,q.grades))
            ideal=sorted(ids,key=lambda i:-q.grades.get(int(i),0))[:10]
            rows.append(dict(root=root,qi=qi,noise=n,family=q.family,arm=name,candidates=ids.tolist(),recall96=recall(ids,q.grades),any_hit=bool(set(ids)&set(q.grades)),ceiling=ndcg(ideal,q.grades),ndcg=float(np.mean(scores)),ranks=ranks,candidate_cpu_ns=ns,rerank_cpu_ns=times,term_prob=p.tolist(),term_member=y.tolist()))
    atomic_json(out/f'{root}.json',dict(root=root,freeze_sha256=digest(out/'freeze.json'),rows=rows,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,cpu_s=time.process_time()-start));print(root,len(rows),flush=True)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=('fit','audit'),required=True);p.add_argument('--root',type=int);a=p.parse_args()
    if a.stage=='fit':fit(a.out)
    else:assert not (a.out/f'{a.root}.json').exists();evaluate(a.out,a.root)
if __name__=='__main__':main()
