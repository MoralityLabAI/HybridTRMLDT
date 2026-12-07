"""PG10 matched listwise/pairwise/hard-weighted loss comparison."""
import argparse, hashlib, json, resource, time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .gym import ranking, ndcg, recall
from .pilot04 import atomic_json
from .pilot09 import collect, tensors, POOLS, NOISE, SEEDS, ROOT, digest
from .maskfix07 import MaskSafeRanker

TRAIN=list(range(3801,3809)); DEV=list(range(3901,3905)); AUDIT=list(range(4001,4009))
ARMS=('listwise','pairwise','hard'); EPOCHS=2; BATCH=16; LR=.003

def parents():
    folder=ROOT/'pg09/run'; f=json.loads((folder/'freeze.json').read_text())
    return {str(s):f['fits'][f'uniform_{s}']['checkpoint_sha256'] for s in SEEDS}

def protocol():
    return dict(train=TRAIN,dev=DEV,audit=AUDIT,seeds=list(SEEDS),arms=list(ARMS),pools=list(POOLS),noise=list(NOISE),train_pool='idf',epochs=EPOCHS,batch=BATCH,lr=LR,source_sha256=digest(__file__),pg09_freeze_sha256=digest(ROOT/'pg09/run/freeze.json'),pg08_freeze_sha256=digest(ROOT/'pg08/coverage/freeze.json'),parents=parents(),primary='hard minus listwise on IDF pool at +6 terms; clean floor -0.02 vs listwise; pairwise secondary; all arms reported; no selection',hard_weight='1+3*sigmoid(detached lower-grade score minus higher-grade score); per-query normalized')

def parent(seed):
    p=ROOT/'pg09/run'/f'uniform_{seed}.pt'; assert digest(p)==parents()[str(seed)]
    m=MaskSafeRanker(); m.load_state_dict(torch.load(p,weights_only=True)); return m

def objective(s,g,arm):
    if arm=='listwise':
        gains=2**g-1; total=gains.sum(-1,keepdim=True)
        return (-(s.log_softmax(-1)*gains/total.clamp_min(1)).sum(-1)).mean()
    pairs=g[:,:,None]>g[:,None,:]; diff=s[:,None,:]-s[:,:,None]
    w=pairs.to(s.dtype)
    if arm=='hard': w=w*(1+3*diff.detach().sigmoid())
    elif arm!='pairwise': raise ValueError(arm)
    return ((F.softplus(diff)*w).sum((1,2))/w.sum((1,2)).clamp_min(1)).mean()

def fit(out,arm,seed):
    assert json.loads((out/'protocol.json').read_text())==protocol(); t=time.process_time(); rows=collect(TRAIN,'idf'); x,m,z,g=tensors(rows)
    assert len(rows)==768 and all(r['pool']=='idf' for r in rows)
    model=parent(seed).train(); torch.manual_seed(seed); opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=.01); rng=torch.Generator().manual_seed(seed+1000); schedule=[]; losses=[]; steps=0
    for _ in range(EPOCHS):
        log=[]
        for i in torch.randperm(len(rows),generator=rng).split(BATCH):
            schedule.extend(i.tolist()); q=int(m[i].sum(-1).max()); s,_=model(x[i,:,:,:q],m[i,:q],z[i,:q]); loss=objective(s,g[i],arm)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); steps+=1; log.append(float(loss.detach()))
        losses.append(float(np.mean(log)))
    name=f'{arm}_{seed}'; p=out/f'{name}.pt'; assert not p.exists(); torch.save(model.state_dict(),p)
    r=dict(arm=arm,seed=seed,steps=steps,valid_queries=int((g.max(-1).values>0).sum()),pair_count=int((g[:,:,None]>g[:,None,:]).sum()),schedule_sha256=hashlib.sha256(np.array(schedule,dtype='<i4').tobytes()).hexdigest(),checkpoint_sha256=digest(p),parent_sha256=parents()[str(seed)],protocol_sha256=digest(out/'protocol.json'),losses=losses,cpu_s=time.process_time()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    atomic_json(out/f'{name}.json',r); print(name,r,flush=True)

def freeze(out):
    assert json.loads((out/'protocol.json').read_text())==protocol(); fits={}
    for seed in SEEDS:
        for arm in ARMS:
            name=f'{arm}_{seed}'; r=json.loads((out/f'{name}.json').read_text()); assert r['checkpoint_sha256']==digest(out/f'{name}.pt') and r['protocol_sha256']==digest(out/'protocol.json') and r['parent_sha256']==parents()[str(seed)]; fits[name]=r
        for key in ('steps','schedule_sha256','valid_queries','pair_count'): assert len({fits[f'{a}_{seed}'][key] for a in ARMS})==1
    atomic_json(out/'freeze.json',dict(protocol_sha256=digest(out/'protocol.json'),fits=fits,selection='none'))

@torch.inference_mode()
def evaluate(out,root):
    assert root in DEV+AUDIT and json.loads((out/'protocol.json').read_text())==protocol(); f=json.loads((out/'freeze.json').read_text()); assert f['protocol_sha256']==digest(out/'protocol.json'); t=time.process_time(); rows=collect([root]); x,m,z,_=tensors(rows); models={f'frozen_{s}':parent(s).eval() for s in SEEDS}
    for name,r in f['fits'].items():
        p=out/f'{name}.pt'; assert digest(p)==r['checkpoint_sha256']; model=MaskSafeRanker().eval(); model.load_state_dict(torch.load(p,weights_only=True)); models[name]=model
    raw=[]
    for name,model in models.items():
        for i in range(0,len(rows),BATCH):
            j=min(i+BATCH,len(rows)); q=int(m[i:j].sum(-1).max()); scores,_=model(x[i:j,:,:,:q],m[i:j,:q],z[i:j,:q])
            for r,s in zip(rows[i:j],scores.numpy()):
                ids=r['ids'][ranking(s)]; raw.append(dict(root=root,qi=r['qi'],noise=r['noise'],family=r['family'],pool=r['pool'],model=name,rank=ids.tolist(),ndcg=ndcg(ids,r['qrels']),recall=recall(ids,r['qrels'])))
    candidates=[dict(qi=r['qi'],noise=r['noise'],family=r['family'],pool=r['pool'],ids=r['ids'].tolist(),coverage=r['coverage'],ceiling=r['ceiling'],bm25=r['bm25'].tolist(),graph=r['graph'].tolist()) for r in rows]
    atomic_json(out/f'root_{root}.json',dict(root=root,freeze_sha256=digest(out/'freeze.json'),candidates=candidates,raw=raw,cpu_s=time.process_time()-t,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)); print(root,len(raw),flush=True)

def main():
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True); p=argparse.ArgumentParser(); p.add_argument('stage',choices=('protocol','fit','freeze','eval')); p.add_argument('--out',type=Path,required=True); p.add_argument('--arm',choices=ARMS); p.add_argument('--seed',type=int,choices=SEEDS); p.add_argument('--root',type=int); a=p.parse_args()
    if a.stage=='protocol': a.out.mkdir(parents=True,exist_ok=False); atomic_json(a.out/'protocol.json',protocol())
    elif a.stage=='fit': fit(a.out,a.arm,a.seed)
    elif a.stage=='freeze': freeze(a.out)
    else: assert not (a.out/f'root_{a.root}.json').exists(); evaluate(a.out,a.root)
if __name__=='__main__':main()
