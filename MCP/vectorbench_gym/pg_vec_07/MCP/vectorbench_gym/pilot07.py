"""PG07: query-level term gating with optional synthetic membership supervision."""
import argparse, hashlib, json, math, resource, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .gym import world, ranking, ndcg, recall
from .neural import LoopRanker, K, D
from .pilot04 import config, topk, atomic_json
from .pilot06 import Index06, compact, run06

TRAIN=tuple(range(2401,2405)); DEV=tuple(range(2501,2504)); AUDIT=tuple(range(2601,2607))
SEEDS=(17,29); MAXQ=16; EPOCHS=3; BATCH=8; AUX=.5

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def features(ix,text):
    terms=ix.vectorizer.transform([text]).indices; q=len(terms); assert 0<q<=MAXQ
    ids,b,_,bi,c,s=compact(ix,terms); gi=topk(s[2]); n=len(ix.docs)
    selected=set(map(int,bi))|set(map(int,gi))
    for v in s[:2]: selected.update(map(int,topk(v)))
    for i in topk(np.maximum(b,s.max(axis=0)),K):
        if len(selected)>=K: break
        selected.add(int(i))
    a=np.array(sorted(selected)); assert len(a)==K
    mask=np.arange(MAXQ)<q; z=np.zeros((MAXQ,8),np.float32)
    z[:q,0]=np.log1p(n/ix.df[terms])/np.log1p(n)
    z[:q,1]=np.log1p([len(ix.edges[t][0]) for t in terms])/5
    z[:q,2]=c[0].mean(1)*len(ids)/n; z[:q,3]=c[2].mean(1)*len(ids)/n
    for j,t in enumerate((0,2)):
        v=c[t]; norm=np.linalg.norm(v,axis=1).clip(1e-12); sim=(v@v.T)/norm[:,None]/norm[None,:]
        np.fill_diagonal(sim,0); z[:q,4+2*j]=sim.max(1); z[:q,5+2*j]=sim.sum(1)/max(q-1,1)
    x=np.zeros((3,K,MAXQ,4),np.float32); v=c[:,:,a].transpose(0,2,1)
    x[:,:,:q,0]=v; x[:,:,:q,1]=v[0]; x[:,:,:q,2]=z[:q,0]; x[:,:,:q,3]=b[a][None,:,None]
    return terms,x,mask,z,ids[a],ids[bi],ids[gi]

class VariableRanker(LoopRanker):
    def __init__(self):
        super().__init__(True)
        self.term_gate=nn.Sequential(nn.Linear(8,12),nn.GELU(),nn.Linear(12,1))
        nn.init.zeros_(self.term_gate[-1].weight); nn.init.zeros_(self.term_gate[-1].bias)
    def forward(self,x,mask,z):
        logits=self.term_gate(z).squeeze(-1); w=logits.sigmoid()*mask
        weight=w[:,None,:,None]; m=mask[:,None,:,None]; h=None
        for t in range(x.shape[1]):
            e=self.enc(x[:,t]); v=e if h is None else e+.5*h
            q,k,val=self.qkv(v).chunk(3,-1)
            a=((q@k.transpose(-1,-2))/math.sqrt(D)+w.clamp_min(1e-6).log()[:,None,None,:]).masked_fill(~mask[:,None,None,:],-1e4).softmax(-1)
            h=self.norm(v+self.proj(a@val)); h=self.norm2(h+self.ff(h))*m
        mean=(h*weight).sum(-2)/weight.sum(-2).clamp_min(1e-6)
        mx=(h*weight).masked_fill(~m,-1e4).amax(-2)
        channel=x[:,-1,:,:,0]*w[:,None,:]; top=channel.topk(2,dim=-1).values
        prior=torch.where(mask.sum(-1,keepdim=True)>1,top.prod(-1)+.05*top.mean(-1),1.05*top[...,0])+.01*x[:,-1,:,0,3]
        prior=(prior-prior.amin(-1,keepdim=True))/(prior.amax(-1,keepdim=True)-prior.amin(-1,keepdim=True)).clamp_min(1e-8)
        return 4*prior+self.read(torch.cat([mean,mx],-1)).squeeze(-1),logits

def collect(roots,noise_levels,base,gate,p):
    rows=[]
    for root in roots:
        w=world(root); ix=Index06(w.docs); rng=np.random.default_rng(root+900000); vocab=ix.vectorizer.get_feature_names_out(); allterms=np.arange(len(vocab))
        for qi,q in enumerate(w.queries):
            orig=ix.vectorizer.transform([q.text]).indices; pool=np.setdiff1d(allterms,orig); distract=rng.choice(pool,max(noise_levels),replace=False)
            for n in noise_levels:
                text=q.text+' '+' '.join(vocab[distract[:n]]) if n else q.text
                terms,x,m,z,ids,b,g=features(ix,text); y=np.zeros(MAXQ,np.float32); y[:len(terms)]=np.isin(terms,orig)
                r0=run06(ix,text,base,gate,p,'compact')[0]; v0=run06(ix,text,base,gate,p,'long_neural')[0]
                gr=np.array([q.grades.get(int(i),0) for i in ids],np.float32)
                rows.append(dict(root=root,qi=qi,noise=n,family=q.family,x=x,mask=m,z=z,y=y,ids=ids,grades=gr,qrels=q.grades,refs={'bm25':b,'graph':g,'frozen_router':r0,'frozen_neural':v0},coverage=float((gr>0).sum()/len(q.grades))))
        print('collected',root,len(rows),flush=True)
    return rows

def tensors(rows): return [torch.from_numpy(np.stack([r[k] for r in rows])) for k in ('x','mask','z','y','grades')]

def fit(rows,seed,aux,base):
    torch.manual_seed(seed); model=VariableRanker(); missing,unexpected=model.load_state_dict(base.state_dict(),strict=False); assert not unexpected and all(k.startswith('term_gate.') for k in missing)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    x,m,z,y,g=tensors(rows); weights=2**g-1; target=weights/weights.sum(-1,keepdim=True).clamp_min(1); valid=weights.sum(-1)>0
    rng=torch.Generator().manual_seed(seed+1000); losses=[]; start=time.process_time()
    for epoch in range(EPOCHS):
        rec=[]
        for ix in torch.randperm(len(rows),generator=rng).split(BATCH):
            # Trim padding for the current batch. Labels never enter the model.
            q=int(m[ix].sum(-1).max()); s,l=model(x[ix,:,:,:q],m[ix,:q],z[ix,:q]); rl=-(s.log_softmax(-1)*target[ix]).sum(-1); rankloss=(rl*valid[ix]).sum()/valid[ix].sum().clamp_min(1)
            bce=nn.functional.binary_cross_entropy_with_logits(l,y[ix,:q],reduction='none'); termloss=(bce*m[ix,:q]).sum()/m[ix,:q].sum()
            loss=rankloss+aux*termloss; opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); rec.append([float(rankloss.detach()),float(termloss.detach())])
        losses.append(np.mean(rec,axis=0).tolist())
    return model.eval(),dict(seed=seed,aux=aux,losses=losses,fit_cpu_s=time.process_time()-start,rank_valid=int(valid.sum()),params=sum(p.numel() for p in model.parameters()))

def score(r,arm,ids,term=None):
    out=dict(root=r['root'],qi=r['qi'],noise=r['noise'],family=r['family'],arm=arm,rank=list(map(int,ids)),ndcg=ndcg(ids,r['qrels']),recall=recall(ids,r['qrels']),coverage=r['coverage'])
    if term is not None:
        p=term[r['mask']]; y=r['y'][r['mask']]; out.update(member_mean=float(p[y==1].mean()),distractor_mean=float(p[y==0].mean()) if np.any(y==0) else None,member_accuracy=float(np.mean((p>=.5)==y)),term_prob=p.tolist(),term_member=y.tolist())
    return out

@torch.inference_mode()
def evaluate(rows,models):
    raw=[score(r,a,ids) for r in rows for a,ids in r['refs'].items()]; x,m,z,_,_=tensors(rows)
    for a,model in models.items():
        for i in range(0,len(rows),BATCH):
            s,l=model(x[i:i+BATCH],m[i:i+BATCH],z[i:i+BATCH]); p=l.sigmoid().numpy()
            raw.extend(score(r,a,r['ids'][ranking(v)],t) for r,v,t in zip(rows[i:i+BATCH],s.numpy(),p))
    return raw

def summary(raw):
    out={}
    for a in sorted({r['arm'] for r in raw}):
        out[a]={}
        for n in sorted({r['noise'] for r in raw}):
            rr=[r for r in raw if r['arm']==a and r['noise']==n]
            d={k:float(np.mean([r[k] for r in rr])) for k in ('ndcg','recall','coverage')}
            if 'member_accuracy' in rr[0]:
                d.update(member_accuracy=float(np.mean([r['member_accuracy'] for r in rr])),member_mean=float(np.mean([r['member_mean'] for r in rr])),distractor_mean=float(np.mean([r['distractor_mean'] for r in rr])) if n else None)
            out[a][str(n)]=d
    return out

def main(out,stage):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);out=Path(out);start=time.process_time(); f,base,_,gate=config();p=f['selection']['penalty']
    if stage=='fit':
        out.mkdir(parents=True,exist_ok=False);train=collect(TRAIN,(0,6),base,gate,p);dev=collect(DEV,(0,3,6),base,gate,p);models={};fits={};ck={}
        for seed in SEEDS:
            for aux in (0.,AUX):
                a=f'{"aux" if aux else "rank"}_{seed}'; model,receipt=fit(train,seed,aux,base);fits[a]=receipt;models[a]=model;path=out/f'{a}.pt';torch.save(model.state_dict(),path);ck[a]=digest(path); print(a,receipt,flush=True)
        rawdev=evaluate(dev,models);atomic_json(out/'dev.json',dict(raw=rawdev,summary=summary(rawdev)))
        freeze=dict(train=TRAIN,dev=DEV,audit=AUDIT,seeds=SEEDS,epochs=EPOCHS,aux=AUX,train_noise=[0,6],audit_noise=[0,3,6],source_sha256=digest(__file__),checkpoint_sha256=ck,base_sha256=f['checkpoint_sha256'],fit=fits,primary='mean paired auxiliary vs rank-only at six added terms; fixed seeds and epochs, no dev selection',fit_cpu_s=time.process_time()-start,fit_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
        atomic_json(out/'freeze.json',freeze); print('frozen',flush=True)
    else:
        freeze=json.loads((out/'freeze.json').read_text()); assert freeze['source_sha256']==digest(__file__) and freeze['base_sha256']==f['checkpoint_sha256'];models={}
        for a,h in freeze['checkpoint_sha256'].items():
            path=out/f'{a}.pt';assert digest(path)==h;m=VariableRanker();m.load_state_dict(torch.load(path,weights_only=True));models[a]=m.eval()
        audit=collect(AUDIT,(0,3,6),base,gate,p);raw=evaluate(audit,models);atomic_json(out/'audit.json',dict(raw=raw,summary=summary(raw),cpu_s=time.process_time()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,freeze_sha256=digest(out/'freeze.json')));print('audit complete',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--stage',choices=('fit','audit'),required=True);a=p.parse_args();main(a.out,a.stage)
