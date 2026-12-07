"""Matched candidate-distribution training; PG09 public synthetic pilot."""
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np
import torch
from .gym import ranking, ndcg, recall
from .pilot04 import atomic_json, topk
from .pilot07 import digest
from .pilot08 import records, candidates, rank_inputs, predict, rankers, ROOT, NOISE, SEEDS
from .maskfix07 import MaskSafeRanker
TRAIN=list(range(3401,3409)); DEV=list(range(3501,3505)); AUDIT=list(range(3601,3609))
ARMS=('uniform','idf','mixed'); POOLS=('uniform','idf','learned'); EPOCHS=2; BATCH=16

def protocol():
    parent=ROOT/'pg08/coverage/freeze.json'; _,hashes=rankers()
    return dict(train=TRAIN,dev=DEV,audit=AUDIT,seeds=list(SEEDS),arms=list(ARMS),pools=list(POOLS),noise=list(NOISE),epochs=EPOCHS,batch=BATCH,lr=.003,source_sha256=digest(__file__),parent_freeze_sha256=digest(parent),parent_checkpoints=hashes,primary='IDF-trained minus uniform-trained on IDF pool at +6 terms; clean floor -0.02 vs frozen same-pool ranker; no selection; mixed secondary',mixed='idf if (root+qi+noise//3)%2 else uniform')

def mix(root,qi,n): return 'idf' if (root+qi+n//3)%2 else 'uniform'

def pools(d,f):
    p=predict(d['f'],f['params']); q=len(d['terms'])
    return dict(uniform=candidates(d),idf=candidates(d,d['z'][:q,0]**2),learned=candidates(d,p**f['selected_power'] if f['selected_power'] else None))

def collect(roots,arm=None):
    f=json.loads((ROOT/'pg08/coverage/freeze.json').read_text()); rows=[]
    for root in roots:
        for qi,q,n,d,_ in records(root):
            ps=pools(d,f); active=POOLS if arm is None else (mix(root,qi,n) if arm=='mixed' else arm,)
            for a in active:
                ids=d['ids'][ps[a]]; x,m,z=rank_inputs(d,ps[a]); gr=np.array([q.grades.get(int(i),0) for i in ids],np.float32)
                rows.append(dict(root=root,qi=qi,noise=n,family=q.family,pool=a,ids=ids,x=x,m=m,z=z,g=gr,qrels=q.grades,ceiling=ndcg(sorted(ids,key=lambda i:-q.grades.get(int(i),0))[:10],q.grades),coverage=recall(ids,q.grades),bm25=d['ids'][topk(d['b'])],graph=d['ids'][topk(d['s'][2])]))
    return rows

def tensors(rows): return [torch.from_numpy(np.stack([r[k] for r in rows])) for k in ('x','m','z','g')]

def train(out,arm,seed):
    assert json.loads((out/'protocol.json').read_text())==protocol(); start=time.process_time(); rows=collect(TRAIN,arm); x,m,z,g=tensors(rows); assert len(rows)==len(TRAIN)*32*3
    models,_=rankers(); model=models[list(SEEDS).index(seed)].train(); torch.manual_seed(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01); rng=torch.Generator().manual_seed(seed+1000)
    gains=2**g-1; valid=gains.sum(-1)>0; target=gains/gains.sum(-1,keepdim=True).clamp_min(1); losses=[]; steps=0; schedule=[]
    for epoch in range(EPOCHS):
        log=[]
        for i in torch.randperm(len(rows),generator=rng).split(BATCH):
            schedule.extend(i.tolist()); q=int(m[i].sum(-1).max()); s,_=model(x[i,:,:,:q],m[i,:q],z[i,:q]); loss=(-(s.log_softmax(-1)*target[i]).sum(-1)*valid[i]).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); steps+=1; log.append(float(loss.detach()))
        losses.append(float(np.mean(log)))
    name=f'{arm}_{seed}'; ck=out/f'{name}.pt'; assert not ck.exists(); torch.save(model.state_dict(),ck)
    r=dict(arm=arm,seed=seed,checkpoint_sha256=digest(ck),protocol_sha256=digest(out/'protocol.json'),steps=steps,valid_queries=int(valid.sum()),pool_counts={a:sum(r['pool']==a for r in rows) for a in ('uniform','idf')},losses=losses,train_cpu_s=time.process_time()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,schedule_sha256=hashlib.sha256(np.array(schedule,dtype='<i4').tobytes()).hexdigest())
    atomic_json(out/f'{name}.json',r); print(name,r,flush=True)

def freeze(out):
    p=json.loads((out/'protocol.json').read_text()); assert p==protocol(); fits={}
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}_{seed}';r=json.loads((out/f'{name}.json').read_text());assert r['checkpoint_sha256']==digest(out/f'{name}.pt') and r['protocol_sha256']==digest(out/'protocol.json');fits[name]=r
        assert len({fits[f'{a}_{seed}']['schedule_sha256'] for a in ARMS})==1
    assert len({r['steps'] for r in fits.values()})==1
    atomic_json(out/'freeze.json',dict(protocol_sha256=digest(out/'protocol.json'),fits=fits,selection='none; all fits evaluated on all pools'))

@torch.inference_mode()
def evaluate(out,root):
    p=json.loads((out/'protocol.json').read_text()); assert p==protocol() and root in DEV+AUDIT; f=json.loads((out/'freeze.json').read_text());assert f['protocol_sha256']==digest(out/'protocol.json'); start=time.process_time(); rows=collect([root]); x,m,z,_=tensors(rows); base,_=rankers(); models={f'frozen_{s}':v for s,v in zip(SEEDS,base)}
    for name,r in f['fits'].items():
        ck=out/f'{name}.pt'; assert digest(ck)==r['checkpoint_sha256']; model=MaskSafeRanker().eval(); model.load_state_dict(torch.load(ck,weights_only=True)); models[name]=model
    raw=[]
    for name,model in models.items():
        for i in range(0,len(rows),BATCH):
            t=min(i+BATCH,len(rows));q=int(m[i:t].sum(-1).max()); scores,_=model(x[i:t,:,:,:q],m[i:t,:q],z[i:t,:q])
            for r,s in zip(rows[i:t],scores.numpy()):
                ids=r['ids'][ranking(s)];raw.append(dict(root=root,qi=r['qi'],noise=r['noise'],family=r['family'],pool=r['pool'],model=name,rank=ids.tolist(),ndcg=ndcg(ids,r['qrels']),recall=recall(ids,r['qrels'])))
    candidates_raw=[]
    for r in rows:
        candidates_raw.append(dict(qi=r['qi'],noise=r['noise'],family=r['family'],pool=r['pool'],ids=r['ids'].tolist(),coverage=r['coverage'],ceiling=r['ceiling'],bm25=r['bm25'].tolist(),graph=r['graph'].tolist()))
    atomic_json(out/f'root_{root}.json',dict(root=root,freeze_sha256=digest(out/'freeze.json'),candidates=candidates_raw,raw=raw,cpu_s=time.process_time()-start,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)); print(root,len(raw),flush=True)

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);p=argparse.ArgumentParser();p.add_argument('stage',choices=('protocol','fit','freeze','eval'));p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS);p.add_argument('--seed',type=int,choices=SEEDS);p.add_argument('--root',type=int);a=p.parse_args()
    if a.stage=='protocol':a.out.mkdir(parents=True,exist_ok=False);atomic_json(a.out/'protocol.json',protocol())
    elif a.stage=='fit':train(a.out,a.arm,a.seed)
    elif a.stage=='freeze':freeze(a.out)
    else:assert not (a.out/f'root_{a.root}.json').exists();evaluate(a.out,a.root)
if __name__=='__main__':main()
